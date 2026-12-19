// irodori: テキスト側 (本文 / 説明文のエンコードと、長さ予測器の本体) の CUDA 版。fp32 のみ。
//   encode(kind, ids)  … ModernBERT (bert_cuda.hpp) → 射影 (PretrainedConditionProjector) → RMSNorm。
//                         kind: 0 = 本文、1 = voice の説明文、2 = style の説明文
//   duration_hidden()  … 長さ予測器のトークンごとの隠れ状態 (入力の射影 + 変調つき SwiGLU ブロック)。
//                         変調の係数 (条件のベクトルだけで決まる) と、そのあとの小さな後段 (括弧・スコープの
//                         扱い、softplus、合計) はホスト側で計算する。
// CPU 版と同じ計算。Context は自前で持つか、DiT などと共用する
// (共用するときは、同じ Context を使う呼び出しを同時に行わないこと)。
#pragma once
#include <cstdio>
#include <memory>
#include <mutex>
#include "irn/cuda/bert_cuda.hpp"

namespace irn::cuda {

struct TextCudaOptions {
  BertShape bert;
  float eps = 1e-5f;      // ModelConfig.norm_eps (射影と長さ予測器の RMSNorm)
  int max_text = 1024;    // 本文の最大トークン数
  int max_caption = 256;  // 説明文の最大トークン数
  bool caption = true;    // 説明文用のバックボーンと射影も読み込む
  bool duration = true;   // 長さ予測器も読み込む
  bool warmup = true;     // 作成時に何通りかの長さで 1 回ずつ実行しておく
  bool profile = false;   // 調査用 (自前の Context のときだけ効く)
};

class TextCuda {
 public:
  static constexpr int kKinds = 3;  // 本文, voice, style
  TextCudaOptions opt;
  int hidden = 0, text_dim = 0, caption_dim = 0, dur_dim = 0, dur_blocks = 0;
  double create_ms = 0, upload_ms = 0, warm_ms = 0;
  size_t device_bytes = 0;

  // shared: 共用する Context (nullptr なら自前で作る)。この TextCuda より長く生きていること。
  TextCuda(const Weights& w, const TextCudaOptions& o, Context* shared = nullptr) : opt(o) {
    const double t0 = wall_ms();
    if (shared) cx_ = shared;
    else {
      own_ = std::make_unique<Context>();
      own_->prof.on = o.profile;
      cx_ = own_.get();
    }
    Context& cx = *cx_;
    hidden = o.bert.hidden;
    ws_.init(cx, o.bert, std::max(o.max_text, o.caption ? o.max_caption : 1));
    text_.load(cx, w, "pretrained_text_backbone.backbone.", o.bert);
    proj_[0].load(cx, w, "text_encoder.", "text_norm.weight", hidden);
    text_dim = proj_[0].proj.out;
    if (o.caption) {
      caption_.load(cx, w, "pretrained_caption_backbone.backbone.", o.bert);
      proj_[1].load(cx, w, "caption_encoder.", "caption_norm.weight", hidden);
      proj_[2].load(cx, w, "style_encoder.", "style_norm.weight", hidden);
      caption_dim = proj_[1].proj.out;
      if (proj_[2].proj.out != caption_dim) throw std::runtime_error("text: voice / style dims differ");
    }
    if (o.duration) load_duration(cx, w);
    // 作業用の配列
    const size_t S = size_t(ws_.max_tokens);
    int pd = text_dim, up = proj_[0].up.out;
    if (o.caption) pd = std::max(pd, caption_dim), up = std::max(up, std::max(proj_[1].up.out, proj_[2].up.out));
    p_r_.ensure(S * hidden);
    p_u_.ensure(S * up);
    p_p_.ensure(S * pd);
    for (int k = 0; k < kKinds; ++k)
      if (k == 0 || o.caption) state_[k].ensure(size_t(k == 0 ? o.max_text : o.max_caption) * proj_[k].proj.out);
    outh_.ensure(S * std::max(pd, std::max(hidden, dur_dim)));
    if (o.duration) {
      const size_t T = size_t(o.max_text), D = size_t(dur_dim);
      d_in_.ensure(T * text_dim);
      d_h_.ensure(T * D);
      d_y_.ensure(T * D);
      d_m_.ensure(T * 2 * dur_hidden_);
      d_a_.ensure(T * dur_hidden_);
      d_o_.ensure(T * D);
      d_coef_.ensure(size_t(dur_blocks) * 3 * D);
      inh_.ensure(T * text_dim + size_t(dur_blocks) * 3 * D);
    }
    cx.sync();
    upload_ms = wall_ms() - t0;
    size_t n = ws_.device_elems() + text_.device_elems() + caption_.device_elems() + p_r_.n + p_u_.n + p_p_.n + d_in_.n + d_h_.n +
               d_y_.n + d_m_.n + d_a_.n + d_o_.n + d_coef_.n + d_bias_.n;
    for (int k = 0; k < kKinds; ++k) n += state_[k].n + proj_[k].elems();
    for (const DurBlock& b : dur_) n += b.w13.w.n + b.w2.w.n;
    n += d_token_in_.w.n;
    device_bytes = n * sizeof(float);
    if (o.warmup) {
      const double t1 = wall_ms();
      warm();
      warm_ms = wall_ms() - t1;
    }
    cx.prof.t.clear();
    create_ms = wall_ms() - t0;
  }

  Context& context() { return *cx_; }
  void* stream() const { return cx_->stream; }
  int state_dim(int kind) const { return proj_[kind].proj.out; }
  int max_tokens(int kind) const { return kind == 0 ? opt.max_text : opt.max_caption; }

  // バックボーンの出力 [n][hidden] (調査・照合用)
  void backbone(int kind, const int64_t* ids, int n, float* out) {
    std::lock_guard<std::mutex> lock(mu_);
    check_kind(kind, n);
    Context& cx = *cx_;
    (kind == 0 ? text_ : caption_).forward(cx, ws_, ids, n);
    download(ws_.n.p, size_t(n) * hidden, out);
  }

  // ids [n] → 状態 [n][state_dim(kind)]。out が nullptr なら結果はデバイスにだけ残す (state_device)。
  void encode(int kind, const int64_t* ids, int n, float* out) {
    std::lock_guard<std::mutex> lock(mu_);
    check_kind(kind, n);
    Context& cx = *cx_;
    state_n_[kind] = 0;
    (kind == 0 ? text_ : caption_).forward(cx, ws_, ids, n);
    const Projector& P = proj_[kind];
    const int H = hidden, O = P.proj.out, U = P.up.out;
    // 射影 = proj(state) + down(silu(up(RMSNorm(state)))) (+ バイアス)、そのあと RMSNorm
    P.proj.forward(cx, ws_.n.p, H, n, p_p_.p, O);
    cx.mark("dense");
    k::add_rms_affine(cx.stream, ws_.n.p, nullptr, nullptr, n, H, opt.eps, P.vec.p, nullptr, p_r_.p);
    cx.mark("norm");
    P.up.forward(cx, p_r_.p, H, n, p_u_.p, U);
    cx.mark("dense");
    k::bias_act(cx.stream, p_u_.p, P.vec.p + H, n, U, true);
    cx.mark("act");
    P.down.forward(cx, p_u_.p, U, n, p_p_.p, O, 1.0f);
    cx.mark("dense");
    k::add_rms_affine(cx.stream, p_p_.p, nullptr, P.vec.p + H + U, n, O, opt.eps, P.vec.p + H + U + O, nullptr, state_[kind].p);
    cx.mark("norm");
    if (out) download(state_[kind].p, size_t(n) * O, out);
    else cx.sync();
    state_n_[kind] = n;
  }

  // 直近の encode(kind) の結果 (デバイス上の [n][state_dim(kind)])。次の encode(kind) まで有効。
  void* state_device(int kind, int* n) const {
    if (n) *n = state_n_[kind];
    return state_n_[kind] > 0 ? state_[kind].p : nullptr;
  }

  // 長さ予測器の隠れ状態 [n][dur_dim]。state: 本文の状態 [n][text_dim] (nullptr なら直近の encode(0) の結果を
  // デバイス上でそのまま使う)。coef: [dur_blocks][3][dur_dim] = ブロックごとの
  //   (shift | norm の重み × (1 + scale) | tanh(gate))。
  void duration_hidden(const float* state, int n, const float* coef, float* out) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!opt.duration) throw std::runtime_error("text: no duration predictor loaded");
    if (n < 1 || n > opt.max_text) throw std::runtime_error("text: token count out of range");
    Context& cx = *cx_;
    const int D = dur_dim, Hd = int(dur_hidden_), B = dur_blocks;
    const size_t nc = size_t(B) * 3 * D;
    const float* in = state_[0].p;
    std::memcpy(inh_.p, coef, nc * sizeof(float));
    cx.profile_begin();
    if (state) {
      std::memcpy(inh_.p + nc, state, size_t(n) * text_dim * sizeof(float));
      cu(cudaMemcpyAsync(d_in_.p, inh_.p + nc, size_t(n) * text_dim * sizeof(float), cudaMemcpyHostToDevice, cx.stream), "upload");
      in = d_in_.p;
    } else if (state_n_[0] != n) {
      throw std::runtime_error("text: no matching text state on the device");
    }
    cu(cudaMemcpyAsync(d_coef_.p, inh_.p, nc * sizeof(float), cudaMemcpyHostToDevice, cx.stream), "upload");
    auto c = [&](int b, int which) { return d_coef_.p + (size_t(b) * 3 + which) * D; };
    d_token_in_.forward(cx, in, text_dim, n, d_h_.p, D);
    cx.mark("dense");
    k::add_rms_affine(cx.stream, d_h_.p, nullptr, d_bias_.p, n, D, opt.eps, c(0, 1), c(0, 0), d_y_.p);
    cx.mark("norm");
    for (int b = 0; b < B; ++b) {
      const DurBlock& L = dur_[size_t(b)];
      L.w13.forward(cx, d_y_.p, D, n, d_m_.p, 2 * Hd);
      cx.mark("dense");
      k::swiglu(cx.stream, d_m_.p, 2 * Hd, n, Hd, d_a_.p);
      cx.mark("act");
      L.w2.forward(cx, d_a_.p, Hd, n, d_o_.p, D);
      cx.mark("dense");
      const bool last = b + 1 == B;
      k::add_rms_affine(cx.stream, d_h_.p, d_o_.p, c(b, 2), n, D, opt.eps, last ? nullptr : c(b + 1, 1),
                        last ? nullptr : c(b + 1, 0), last ? nullptr : d_y_.p);
      cx.mark("norm");
    }
    download(d_h_.p, size_t(n) * D, out);
  }

  std::string report() const {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "create %.0f ms (weights to device %.0f ms, warmup %.0f ms), device buffers %.0f MiB\n",
                  create_ms, upload_ms, warm_ms, double(device_bytes) / 1048576.0);
    std::string s = buf;
    double total = 0;
    for (const auto& [kind, e] : cx_->prof.t) total += e.first;
    for (const auto& [kind, e] : cx_->prof.t) {
      std::snprintf(buf, sizeof(buf), "  %-12s %9.3f ms %5.1f %% (%ld calls, %.1f us/call)\n", kind.c_str(), e.first,
                    100.0 * e.first / std::max(total, 1e-9), e.second, 1000.0 * e.first / double(std::max(e.second, 1L)));
      s += buf;
    }
    return s;
  }
  void profile_reset() { cx_->prof.t.clear(); }

 private:
  struct Projector {
    Dense proj, up, down;
    DevBuf vec;  // [residual_norm (hidden) | up のバイアス | proj と down のバイアスの和 | 出力の norm]
    void load(Context& cx, const Weights& w, const std::string& prefix, const std::string& norm_name, int hidden) {
      proj.load(cx, {&tensor(w, prefix + "projector.weight")});
      up.load(cx, {&tensor(w, prefix + "residual_up.weight")});
      down.load(cx, {&tensor(w, prefix + "residual_down.weight")});
      const int O = proj.out, U = up.out;
      if (proj.in != hidden || up.in != hidden || down.in != U || down.out != O) throw std::runtime_error("projector: bad shapes");
      std::vector<float> v(size_t(hidden) + U + 2 * size_t(O));
      auto put = [&](size_t off, const std::string& name, int n) {
        std::memcpy(v.data() + off, tensor(w, name, {n}).data, size_t(n) * sizeof(float));
      };
      put(0, prefix + "residual_norm.weight", hidden);
      put(size_t(hidden), prefix + "residual_up.bias", U);
      const float* bp = tensor(w, prefix + "projector.bias", {O}).data;
      const float* bd = tensor(w, prefix + "residual_down.bias", {O}).data;
      for (int i = 0; i < O; ++i) v[size_t(hidden) + U + i] = bp[i] + bd[i];
      put(size_t(hidden) + U + O, norm_name, O);
      vec.upload(v.data(), v.size());
    }
    size_t elems() const { return proj.w.n + up.w.n + down.w.n + vec.n; }
  };
  struct DurBlock {
    Dense w13, w2;
  };

  void load_duration(Context& cx, const Weights& w) {
    const std::string p = "duration_predictor.";
    d_token_in_.load(cx, {&tensor(w, p + "token_input_proj.weight")});
    if (d_token_in_.in != text_dim) throw std::runtime_error("duration: bad input dim");
    dur_dim = d_token_in_.out;
    d_bias_.upload(tensor(w, p + "token_input_proj.bias", {dur_dim}).data, size_t(dur_dim));
    int B = 0;
    while (w.count(p + "token_blocks." + std::to_string(B) + ".mlp.w1.weight")) ++B;
    if (B < 1) throw std::runtime_error("duration: no blocks");
    dur_blocks = B;
    dur_ = std::vector<DurBlock>(size_t(B));
    for (int b = 0; b < B; ++b) {
      const std::string q = p + "token_blocks." + std::to_string(b) + ".mlp.";
      dur_[size_t(b)].w13.load(cx, {&tensor(w, q + "w1.weight"), &tensor(w, q + "w3.weight")});
      dur_[size_t(b)].w2.load(cx, {&tensor(w, q + "w2.weight")});
      if (dur_[size_t(b)].w13.in != dur_dim || dur_[size_t(b)].w2.out != dur_dim || dur_[size_t(b)].w13.out != 2 * dur_[size_t(b)].w2.in)
        throw std::runtime_error("duration: bad block shapes");
    }
    dur_hidden_ = size_t(dur_[0].w2.in);
  }

  void check_kind(int kind, int n) const {
    if (kind < 0 || kind >= kKinds || (kind > 0 && !opt.caption)) throw std::runtime_error("text: bad kind");
    if (n < 1 || n > max_tokens(kind)) throw std::runtime_error("text: token count out of range");
  }

  // デバイス → ページ固定メモリ → out。終わるまで待つ。
  void download(const float* dev, size_t elems, float* out) {
    Context& cx = *cx_;
    cu(cudaMemcpyAsync(outh_.p, dev, elems * sizeof(float), cudaMemcpyDeviceToHost, cx.stream), "download");
    cx.sync();
    cx.mark("download");
    std::memcpy(out, outh_.p, elems * sizeof(float));
  }

  // cuBLAS とカーネルの初回の準備を済ませる (cuBLAS は行列の大きさで実装を選ぶので、何通りかの長さで)
  void warm() {
    std::vector<int64_t> ids(size_t(ws_.max_tokens), 0);
    std::vector<float> out(size_t(ws_.max_tokens) * size_t(std::max(std::max(text_dim, caption_dim), dur_dim)));
    std::vector<float> coef(size_t(dur_blocks) * 3 * size_t(dur_dim), 0.5f);
    for (int s : {1, 8, 32, 128, 512, opt.max_text}) {
      if (s > opt.max_text) continue;
      encode(0, ids.data(), s, out.data());
      if (opt.duration) duration_hidden(nullptr, s, coef.data(), out.data());
    }
    if (opt.caption)
      for (int s : {1, 32, opt.max_caption}) {
        if (s > opt.max_caption) continue;
        encode(1, ids.data(), s, out.data());
        encode(2, ids.data(), s, out.data());
      }
    for (int k = 0; k < kKinds; ++k) state_n_[k] = 0;
  }

  std::unique_ptr<Context> own_;
  Context* cx_ = nullptr;
  std::mutex mu_;
  BertScratch ws_;
  BertCuda text_, caption_;
  Projector proj_[kKinds];
  DevBuf p_r_, p_u_, p_p_;
  DevBuf state_[kKinds];
  int state_n_[kKinds] = {0, 0, 0};
  PinBuf outh_, inh_;
  // 長さ予測器
  Dense d_token_in_;
  DevBuf d_bias_;
  std::vector<DurBlock> dur_;
  size_t dur_hidden_ = 0;
  DevBuf d_in_, d_h_, d_y_, d_m_, d_a_, d_o_, d_coef_;
};

}  // namespace irn::cuda
