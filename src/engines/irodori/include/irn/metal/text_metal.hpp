// irodori: テキスト側 (本文 / 説明文のエンコードと、長さ予測器の本体) の Metal 版。fp32 のみ。
//   encode(kind, ids)  … ModernBERT (bert_metal.hpp) → 射影 (PretrainedConditionProjector) → RMSNorm。
//                         kind: 0 = 本文、1 = voice の説明文、2 = style の説明文
//   duration_hidden()  … 長さ予測器のトークンごとの隠れ状態 (入力の射影 + 変調つき SwiGLU ブロック)。
//                         変調の係数 (条件のベクトルだけで決まる) と、そのあとの小さな後段 (括弧・スコープの
//                         扱い、softplus、合計) はホスト側で計算する。
// CPU 版 / CUDA 版 (cuda/text_cuda.hpp) と同じ計算。
// デバイスとシェーダーは同じプロセスの DiT・復号と共用する (shared.hpp。呼び出しは Shared::mu で直列になる)。
#pragma once
#include <cstdio>
#include <memory>
#include <mutex>
#include "irn/metal/bert_metal.hpp"

namespace irn::metal {

struct TextMetalOptions {
  BertShape bert;
  float eps = 1e-5f;      // ModelConfig.norm_eps (射影と長さ予測器の RMSNorm)
  int max_text = 1024;    // 本文の最大トークン数
  int max_caption = 256;  // 説明文の最大トークン数
  bool caption = true;    // 説明文用のバックボーンと射影も読み込む
  bool duration = true;   // 長さ予測器も読み込む
  bool warmup = true;     // 作成時に小さな形で 1 回ずつ実行しておく
  bool profile = false;   // 調査用: 演算の種類ごとの GPU 上の時間を測る
  int adapter = -1;       // 使わない (Direct3D 12 版と引数をそろえるため)
};

class TextMetal {
 public:
  static constexpr int kKinds = 3;  // 本文, voice, style
  TextMetalOptions opt;
  int hidden = 0, text_dim = 0, caption_dim = 0, dur_dim = 0, dur_blocks = 0;
  double create_ms = 0, upload_ms = 0, warm_ms = 0;
  size_t device_bytes = 0;

  TextMetal(const Weights& w, const TextMetalOptions& o) : opt(o) {
    const double t0 = wall_ms();
    sh_ = Shared::get(o.adapter);
    std::lock_guard<std::recursive_mutex> lock(sh_->mu);
    cx_ = &sh_->cx;
    ts_ = &sh_->kernels<tk::Set>("text");
    if (o.profile) cx_->prof.on = true;
    Context& cx = *cx_;
    hidden = o.bert.hidden;
    ws_.init(cx, o.bert, std::max(o.max_text, o.caption ? o.max_caption : 1));
    text_.load(cx, sh_->gemm, w, "pretrained_text_backbone.backbone.", o.bert);
    proj_[0].load(cx, sh_->gemm, w, "text_encoder.", "text_norm.weight", hidden);
    text_dim = proj_[0].proj.out;
    if (o.caption) {
      caption_.load(cx, sh_->gemm, w, "pretrained_caption_backbone.backbone.", o.bert);
      proj_[1].load(cx, sh_->gemm, w, "caption_encoder.", "caption_norm.weight", hidden);
      proj_[2].load(cx, sh_->gemm, w, "style_encoder.", "style_norm.weight", hidden);
      caption_dim = proj_[1].proj.out;
      if (proj_[2].proj.out != caption_dim) throw std::runtime_error("text: voice / style dims differ");
    }
    if (o.duration) load_duration(cx, sh_->gemm, w);
    // 作業用の配列
    const size_t S = size_t(ws_.max_tokens);
    int pd = text_dim, up = proj_[0].up.out;
    if (o.caption) pd = std::max(pd, caption_dim), up = std::max(up, std::max(proj_[1].up.out, proj_[2].up.out));
    p_r_.ensure(cx, S * hidden);
    p_u_.ensure(cx, S * up);
    p_p_.ensure(cx, S * pd);
    p_d_.ensure(cx, S * pd);
    for (int k = 0; k < kKinds; ++k)
      if (k == 0 || o.caption) state_[k].ensure(cx, size_t(k == 0 ? o.max_text : o.max_caption) * proj_[k].proj.out);
    if (o.duration) {
      const size_t T = size_t(o.max_text), D = size_t(dur_dim);
      d_in_.ensure(cx, T * text_dim);
      d_h_.ensure(cx, T * D);
      d_y_.ensure(cx, T * D);
      d_m_.ensure(cx, T * 2 * dur_hidden_);
      d_a_.ensure(cx, T * dur_hidden_);
      d_o_.ensure(cx, T * D);
      d_coef_.ensure(cx, size_t(dur_blocks) * 3 * D);
    }
    cx.flush();
    upload_ms = wall_ms() - t0;
    size_t n = ws_.device_elems() + text_.device_elems() + caption_.device_elems() + p_r_.n + p_u_.n + p_p_.n + p_d_.n + d_in_.n + d_h_.n +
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
    create_ms = wall_ms() - t0;
  }

  Context& context() { return *cx_; }
  const std::shared_ptr<Shared>& shared() const { return sh_; }
  int state_dim(int kind) const { return proj_[kind].proj.out; }
  int max_tokens(int kind) const { return kind == 0 ? opt.max_text : opt.max_caption; }

  // バックボーンの出力 [n][hidden] (調査・照合用)
  void backbone(int kind, const int64_t* ids, int n, float* out) {
    std::lock_guard<std::recursive_mutex> lock(sh_->mu);
    check_kind(kind, n);
    Context& cx = *cx_;
    for (int attempt = 0;; ++attempt) {
      (kind == 0 ? text_ : caption_).forward(*sh_, *ts_, ws_, ids, n);
      cx.download(Ref(ws_.n), out, size_t(n) * hidden);
      cx.flush();
      if (attempt || !mps_went_wrong(out, size_t(n) * hidden)) break;
    }
  }

  // ids [n] → 状態 [n][state_dim(kind)]。out が nullptr なら結果はデバイスにだけ残す (state_device)。
  void encode(int kind, const int64_t* ids, int n, float* out) {
    std::lock_guard<std::recursive_mutex> lock(sh_->mu);
    check_kind(kind, n);
    Context& cx = *cx_;
    state_n_[kind] = 0;
    Projector& P = proj_[kind];
    const GemmSet& g = sh_->gemm;
    const k::Set& ks = sh_->ks;
    const int H = hidden, O = P.proj.out, U = P.up.out;
    for (int attempt = 0;; ++attempt) {
      (kind == 0 ? text_ : caption_).forward(*sh_, *ts_, ws_, ids, n);
      // 射影 = proj(state) + down(silu(up(RMSNorm(state)))) (+ バイアス)、そのあと RMSNorm
      P.proj.forward(cx, g, Ref(ws_.n), H, n, Ref(p_p_), O);
      k::add_rms_affine(cx, ks, Ref(ws_.n), Ref(), Ref(), n, H, opt.eps, Ref(P.vec), Ref(), Ref(p_r_));
      P.up.forward(cx, g, Ref(p_r_), H, n, Ref(p_u_), U);
      tk::bias_act(cx, *ts_, Ref(p_u_), Ref(P.vec, size_t(H)), n, U, true);
      P.down.forward(cx, g, Ref(p_u_), U, n, Ref(p_d_), O);
      tk::add_rows(cx, *ts_, Ref(p_p_), Ref(p_d_), O, n, O);
      k::add_rms_affine(cx, ks, Ref(p_p_), Ref(), Ref(P.vec, size_t(H) + U), n, O, opt.eps, Ref(P.vec, size_t(H) + U + O), Ref(),
                        Ref(state_[kind]));
      if (out) cx.download(Ref(state_[kind]), out, size_t(n) * O);
      cx.flush();
      // 結果はデバイスのバッファに残っている (共有メモリーなのでホストからそのまま読める)
      if (attempt || !mps_went_wrong(state_[kind].ptr, size_t(n) * O)) break;
    }
    state_n_[kind] = n;
  }

  // 直近の encode(kind) の結果 (デバイス上の [n][state_dim(kind)]、バッファの先頭から)。次の encode(kind) まで有効。
  DevBuf* state_device(int kind, int* n) {
    if (n) *n = state_n_[kind];
    return state_n_[kind] > 0 ? &state_[kind] : nullptr;
  }

  // 長さ予測器の隠れ状態 [n][dur_dim]。state: 本文の状態 [n][text_dim] (nullptr なら直近の encode(0) の結果を
  // デバイス上でそのまま使う)。coef: [dur_blocks][3][dur_dim] = ブロックごとの
  //   (shift | norm の重み × (1 + scale) | tanh(gate))。
  void duration_hidden(const float* state, int n, const float* coef, float* out) {
    std::lock_guard<std::recursive_mutex> lock(sh_->mu);
    if (!opt.duration) throw std::runtime_error("text: no duration predictor loaded");
    if (n < 1 || n > opt.max_text) throw std::runtime_error("text: token count out of range");
    Context& cx = *cx_;
    const int D = dur_dim, Hd = int(dur_hidden_), B = dur_blocks;
    const size_t nc = size_t(B) * 3 * D;
    const GemmSet& g = sh_->gemm;
    const k::Set& ks = sh_->ks;
    Ref in = Ref(state_[0]);
    if (state) {
      cx.upload(Ref(d_in_), state, size_t(n) * text_dim);
      in = Ref(d_in_);
    } else if (state_n_[0] != n) {
      throw std::runtime_error("text: no matching text state on the device");
    }
    cx.upload(Ref(d_coef_), coef, nc);
    auto c = [&](int b, int which) { return Ref(d_coef_, (size_t(b) * 3 + which) * D); };
    for (int attempt = 0;; ++attempt) {
      d_token_in_.forward(cx, g, in, text_dim, n, Ref(d_h_), D);
      k::add_rms_affine(cx, ks, Ref(d_h_), Ref(), Ref(d_bias_), n, D, opt.eps, c(0, 1), c(0, 0), Ref(d_y_));
      for (int b = 0; b < B; ++b) {
        const DurBlock& L = dur_[size_t(b)];
        L.w13.forward(cx, g, Ref(d_y_), D, n, Ref(d_m_), 2 * Hd);
        k::swiglu(cx, ks, Ref(d_m_), 2 * Hd, n, Hd, Ref(d_a_));
        L.w2.forward(cx, g, Ref(d_a_), Hd, n, Ref(d_o_), D);
        const bool last = b + 1 == B;
        k::add_rms_affine(cx, ks, Ref(d_h_), Ref(d_o_), c(b, 2), n, D, opt.eps, last ? Ref() : c(b + 1, 1), last ? Ref() : c(b + 1, 0),
                          last ? Ref() : Ref(d_y_));
      }
      cx.download(Ref(d_h_), out, size_t(n) * D);
      cx.flush();
      if (attempt || !mps_went_wrong(out, size_t(n) * D, coef, nc, state, state ? size_t(n) * text_dim : 0)) break;
    }
  }

  // MPS の行列積が NaN を返す現象 (gemm.hpp の mps_fallback の説明) への備え: 入力が有限なのに結果に NaN があれば、
  // 以後は MPS を使わない経路に切り替える。true なら呼び出し側が計算し直す。
  bool mps_went_wrong(const float* result, size_t n, const float* in0 = nullptr, size_t n0 = 0, const float* in1 = nullptr, size_t n1 = 0) {
    if (!sh_->gemm.mps_enabled() || sh_->gemm.mps_fallback()) return false;
    if (!sh_->test_fallback && all_finite(result, n)) return false;
    if ((in0 && !all_finite(in0, n0)) || (in1 && !all_finite(in1, n1))) return false;
    sh_->switch_to_fallback("text");
    return true;
  }

  std::string report() const {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "device: %s\ncreate %.0f ms (weights to device %.0f ms, warmup %.0f ms), device buffers %.0f MiB\n",
                  cx_->adapter_name.c_str(), create_ms, upload_ms, warm_ms, double(device_bytes) / 1048576.0);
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
    void load(Context& cx, const GemmSet& g, const Weights& w, const std::string& prefix, const std::string& norm_name, int hidden) {
      proj.load(cx, g, {&tensor(w, prefix + "projector.weight")});
      up.load(cx, g, {&tensor(w, prefix + "residual_up.weight")});
      down.load(cx, g, {&tensor(w, prefix + "residual_down.weight")});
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
      vec.upload(cx, v.data(), v.size());
    }
    size_t elems() const { return proj.w.n + up.w.n + down.w.n + vec.n; }
  };
  struct DurBlock {
    Dense w13, w2;
  };

  void load_duration(Context& cx, const GemmSet& g, const Weights& w) {
    const std::string p = "duration_predictor.";
    d_token_in_.load(cx, g, {&tensor(w, p + "token_input_proj.weight")});
    if (d_token_in_.in != text_dim) throw std::runtime_error("duration: bad input dim");
    dur_dim = d_token_in_.out;
    d_bias_.upload(cx, tensor(w, p + "token_input_proj.bias", {dur_dim}).data, size_t(dur_dim));
    int B = 0;
    while (w.count(p + "token_blocks." + std::to_string(B) + ".mlp.w1.weight")) ++B;
    if (B < 1) throw std::runtime_error("duration: no blocks");
    dur_blocks = B;
    dur_ = std::vector<DurBlock>(size_t(B));
    for (int b = 0; b < B; ++b) {
      const std::string q = p + "token_blocks." + std::to_string(b) + ".mlp.";
      dur_[size_t(b)].w13.load(cx, g, {&tensor(w, q + "w1.weight"), &tensor(w, q + "w3.weight")});
      dur_[size_t(b)].w2.load(cx, g, {&tensor(w, q + "w2.weight")});
      if (dur_[size_t(b)].w13.in != dur_dim || dur_[size_t(b)].w2.out != dur_dim || dur_[size_t(b)].w13.out != 2 * dur_[size_t(b)].w2.in)
        throw std::runtime_error("duration: bad block shapes");
    }
    dur_hidden_ = size_t(dur_[0].w2.in);
  }

  void check_kind(int kind, int n) const {
    if (kind < 0 || kind >= kKinds || (kind > 0 && !opt.caption)) throw std::runtime_error("text: bad kind");
    if (n < 1 || n > max_tokens(kind)) throw std::runtime_error("text: token count out of range");
  }

  // シェーダーも MPS の行列積も、初めて使う種類のときに準備をすることがあるので、小さな形と、帯つきの softmax を使う長さで 1 回ずつ動かす
  void warm() {
    // 最後に最長でも 1 回動かす: 作業用のバッファは初めて触る範囲が遅い (新しいトークン数の 1 回目が数倍かかる) ので、
    // 全体を先に触っておく
    const int big = std::min(ws_.max_tokens, opt.bert.window + 8);
    std::vector<int64_t> ids(size_t(opt.max_text), 0);
    std::vector<float> out(size_t(opt.max_text) * size_t(std::max(std::max(text_dim, caption_dim), dur_dim)));
    std::vector<float> coef(size_t(dur_blocks) * 3 * size_t(dur_dim), 0.5f);
    for (int s : {4, big, opt.max_text}) {
      if (s > opt.max_text) continue;
      encode(0, ids.data(), s, out.data());
      if (opt.duration) duration_hidden(nullptr, s, coef.data(), out.data());
    }
    if (opt.caption) {
      encode(1, ids.data(), std::min(4, opt.max_caption), out.data());
      encode(2, ids.data(), std::min(4, opt.max_caption), out.data());
    }
    for (int k = 0; k < kKinds; ++k) state_n_[k] = 0;
  }

  std::shared_ptr<Shared> sh_;
  Context* cx_ = nullptr;
  tk::Set* ts_ = nullptr;
  BertScratch ws_;
  BertMetal text_, caption_;
  Projector proj_[kKinds];
  DevBuf p_r_, p_u_, p_p_, p_d_;
  DevBuf state_[kKinds];
  int state_n_[kKinds] = {0, 0, 0};
  // 長さ予測器
  Dense d_token_in_;
  DevBuf d_bias_;
  std::vector<DurBlock> dur_;
  size_t dur_hidden_ = 0;
  DevBuf d_in_, d_h_, d_y_, d_m_, d_a_, d_o_, d_coef_;
};

}  // namespace irn::metal
