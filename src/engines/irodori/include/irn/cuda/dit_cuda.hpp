// irodori: Irodori-TTS の DiT (`TextToLatentRFDiT.velocity`) の CUDA 版 (cuBLAS + 自前のカーネル)。
// CPU 版 (irn/dit.hpp) と同じ計算を fp32 で行う。TensorRT は使わない。重みは CPU 版と同じ「名前 → float32 配列」。
//
// 1 ブロックの流れ (h は RMSNorm + AdaLN を通した入力 [S][dim]):
//   [q | k | v | gate] = h W^T          cuBLAS (4 つの全結合を 1 回の行列積に)
//   q, k を head ごとに RMSNorm + RoPE、v を写す   カーネル 1 回 (k, v はブロックごとの文脈の後ろに書く)
//   scores = q k^T、softmax、o = P v     cuBLAS (head ごとの行列をまとめて 1 回) + カーネル + cuBLAS
//   o *= sigmoid(gate)                  カーネル
//   y = o Wo^T                          cuBLAS
//   x += tanh(gate) * y、h = AdaLN(RMSNorm(x))   カーネル 1 回
//   [m1 | m3] = h W^T、u = silu(m1) * m3、y = u W2^T、x += ..., h = ...   cuBLAS、カーネル、cuBLAS、カーネル
// LowRankAdaLN の係数 (shift、1 + scale、tanh(gate)) は時刻だけで決まる小さな計算なので、ホストで作って覚えておき
// (サンプラーは毎回同じ時刻を使う)、適用だけをカーネルで行う。
//
// 形: フレーム数 S も文脈のトークン数 N も、呼び出しごとに自由に変えてよい (1 <= S <= max_frames、0 <= N)。
// エンジンやプランのような形ごとに作るものは無く、作業用のバッファは作成時に最大の形で確保する
// (preallocate。切ると必要になったときに広げる)。切り上げもマスクも使わない。
// 文脈のキー・値は発話ごとに 1 回射影し (内容が変わった条件だけ)、ブロックごとのバッファ [cap][dim] の先頭 N 行に
// 置く。自己注意のキー・値は各ステップでその後ろの S 行に書くので、連結のための写しは要らない。
// サンプリングはデバイス上でループし、ホストとの往復は最初のノイズと最後の潜在表現だけ。
#pragma once
#include <immintrin.h>
#include <cmath>
#include <cstdio>
#include <memory>
#include "irn/cuda/core.hpp"
#include "irn/cuda/kernels.hpp"
#include "irn/cuda/ops.hpp"

namespace irn::cuda {

struct DitCudaOptions {
  int max_frames = 1500;  // 音声フレーム数の上限
  int max_ctx = 2304;     // 文脈のトークン数 (全条件の合計) の上限
  float eps = 1e-5f;      // ModelConfig.norm_eps
  bool preallocate = true;  // 作業用のバッファを最大の形で先に確保する
  bool warmup = true;       // 作成時に何通りかの形で 1 回ずつ実行しておく (cuBLAS とカーネルの初回の準備を済ませる)
  bool profile = false;     // 調査用: 演算の種類ごとの時間を測る (演算ごとに同期するので遅い)
};

class DitCuda {
 public:
  static constexpr int kCtx = 5;  // text, speaker, voice, style, prefix (latent)
  int dim = 0, heads = 0, hd = 0, latent = 0, out_dim = 0, layers = 0, rank = 0, hidden = 0, mix_n = 0;
  int ctx_dim[kCtx] = {};
  DitCudaOptions opt;
  double create_ms = 0, upload_ms = 0, warm_ms = 0;
  int ctx_reused = 0;  // 直近の set_context で使い回した条件の数
  size_t device_bytes = 0;

  DitCuda(const Weights& w, const DitCudaOptions& o) : opt(o) {
    const double t0 = wall_ms();
    read_layout(w);
    copy_adaln(w);
    cx_ = std::make_unique<Context>();
    upload(w);
    upload_ms = wall_ms() - t0;
    allocate();
    if (opt.warmup) {
      const double t1 = wall_ms();
      warm();
      warm_ms = wall_ms() - t1;
    }
    cx_->prof.on = opt.profile;
    create_ms = wall_ms() - t0;
  }
  ~DitCuda() {
    try {
      if (cx_) cx_->sync();
    } catch (...) {
    }
  }

  int ctx_tokens() const { return nctx_; }
  Context& context() { return *cx_; }

  // states[c]: [n[c]][ctx_dim[c]] 有効なトークンだけ (0 個でもよい)。prefix_pos: [n[4]]。target_start: フレーム 0 の位置。
  // 内容が前回と同じ条件は射影し直さない。戻る時点で GPU 側の処理は終わっている。
  void set_context(const float* const states[kCtx], const int n[kCtx], const float* prefix_pos, float target_start) {
    int total = 0;
    for (int c = 0; c < kCtx; ++c) {
      if (n[c] < 0) throw std::runtime_error("set_context: negative token count");
      total += n[c];
    }
    if (total > opt.max_ctx) throw std::runtime_error("set_context: too many context tokens");
    const int D = dim, B = layers;
    bool changed = !have_ctx_ || total != nctx_;
    int reused = 0;
    for (int c = 0; c < kCtx; ++c) {
      Cond& cd = cond_[c];
      const size_t elems = size_t(n[c]) * size_t(ctx_dim[c]);
      const bool same = cd.n == n[c] && (n[c] == 0 || std::memcmp(cd.host.p, states[c], elems * 4) == 0) &&
                        (c != kCtx - 1 || n[c] == 0 || std::memcmp(cd.pos.data(), prefix_pos, size_t(n[c]) * 4) == 0);
      if (same) {
        ++reused;
        continue;
      }
      changed = true;
      cd.n = -1;
      if (n[c] > 0) {
        cd.host.ensure(elems);
        std::memcpy(cd.host.p, states[c], elems * 4);
        cd.s.ensure(elems);
        cd.proj.ensure(size_t(n[c]) * 2 * B * D);
        cu(cudaMemcpyAsync(cd.s.p, cd.host.p, elems * 4, cudaMemcpyHostToDevice, cx_->stream), "upload context");
        // 全ブロックの [キー | 値] の射影を 1 回の行列積で
        ctx_w_[c].forward(*cx_, cd.s.p, ctx_dim[c], n[c], cd.proj.p, 2 * B * D);
        if (c == kCtx - 1) {
          cd.pos.assign(prefix_pos, prefix_pos + n[c]);
          const size_t tn = size_t(n[c]) * size_t(hd / 2);
          cd.roth.ensure(2 * tn);
          fill_rot(cd.roth.p, cd.roth.p + tn, cd.pos.data(), n[c]);
          cd.rot.ensure(2 * tn);
          cu(cudaMemcpyAsync(cd.rot.p, cd.roth.p, 2 * tn * 4, cudaMemcpyHostToDevice, cx_->stream), "upload prefix rotation");
        }
      }
      cd.n = n[c];
    }
    ctx_reused = reused;
    if (changed) {
      // ブロックごとのキー・値のバッファの先頭に、CPU 版と同じ並び (text が最後) で置く
      static constexpr int order[kCtx] = {1, 2, 3, 4, 0};
      size_t off = 0;
      for (int i = 0; i < kCtx; ++i) {
        const int c = order[i];
        const Cond& cd = cond_[c];
        if (cd.n <= 0) continue;
        const bool rot = c == kCtx - 1;
        k::ctx_scatter(cx_->stream, cd.proj.p, cd.n, B, heads, hd, kw_.p, rot ? cd.rot.p : nullptr,
                       rot ? cd.rot.p + size_t(cd.n) * size_t(hd / 2) : nullptr, opt.eps, kbuf_.p + off * D, vbuf_.p + off * D,
                       size_t(cap_) * D);
        off += size_t(cd.n);
      }
      nctx_ = total;
    }
    if (!have_ctx_ || target_start_ != target_start) {
      target_start_ = target_start;
      std::vector<float> pos(static_cast<size_t>(opt.max_frames));
      for (int t = 0; t < opt.max_frames; ++t) pos[size_t(t)] = target_start + float(t);
      const size_t tn = size_t(opt.max_frames) * size_t(hd / 2);
      fill_rot(roth_.p, roth_.p + tn, pos.data(), opt.max_frames);
      cu(cudaMemcpyAsync(rot_.p, roth_.p, 2 * tn * 4, cudaMemcpyHostToDevice, cx_->stream), "upload rotation");
    }
    have_ctx_ = true;
    cx_->sync();
  }

  // x: [S][latent]、cond: [3 * dim]、out: [S][out_dim]
  void velocity(const float* x, int S, const float* cond, float* out) {
    check_run(S);
    std::memcpy(xh_.p, x, size_t(S) * size_t(latent) * 4);
    std::memcpy(modh_.p, modulation(cond), mod_elems() * 4);
    std::memset(mixh_.p, 0, size_t(mix_n) * 4);
    upload_inputs(S, 1);
    cx_->profile_begin();
    step(x_[0].p, mod_.p, mix_.p, x_[1].p, S);
    cu(cudaMemcpyAsync(velh_.p, vel_.p, size_t(S) * size_t(out_dim) * 4, cudaMemcpyDeviceToHost, cx_->stream), "download");
    cx_->sync();
    std::memcpy(out, velh_.p, size_t(S) * size_t(out_dim) * 4);
    last_S_ = 0;
  }

  // サンプリング全体。x_0 = noise、x_{i+1} = x_i + Σ_j mix[i][j] * vel_i[:, j*latent:(j+1)*latent]。
  // conds: [steps][3 * dim]、mix: [steps][mix_n]、out: [S][latent] (nullptr なら読み戻さない。結果は latent_device())
  void sample(const float* noise, int S, const float* conds, const float* mix, int steps, float* out) {
    check_run(S);
    if (steps < 1 || steps > kMaxSteps) throw std::runtime_error("sample: step count out of range");
    std::memcpy(xh_.p, noise, size_t(S) * size_t(latent) * 4);
    for (int i = 0; i < steps; ++i)
      std::memcpy(modh_.p + size_t(i) * mod_elems(), modulation(conds + size_t(i) * 3 * size_t(dim)), mod_elems() * 4);
    std::memcpy(mixh_.p, mix, size_t(steps) * size_t(mix_n) * 4);
    upload_inputs(S, steps);
    cx_->profile_begin();
    int cur = 0;
    for (int i = 0; i < steps; ++i) {
      step(x_[cur].p, mod_.p + size_t(i) * mod_elems(), mix_.p + size_t(i) * size_t(mix_n), x_[cur ^ 1].p, S);
      cur ^= 1;
    }
    last_ = cur;
    last_S_ = S;
    if (out) cu(cudaMemcpyAsync(xh_.p, x_[cur].p, size_t(S) * size_t(latent) * 4, cudaMemcpyDeviceToHost, cx_->stream), "download");
    cx_->sync();
    if (out) std::memcpy(out, xh_.p, size_t(S) * size_t(latent) * 4);
  }
  // 直近の sample の結果 [frames][latent] (fp32) があるデバイス上の場所。次の sample / velocity まで有効。
  void* latent_device(int* frames) const {
    if (frames) *frames = last_S_;
    return last_S_ > 0 ? x_[last_].p : nullptr;
  }
  cudaStream_t stream() const { return cx_->stream; }

  std::string report() const {
    std::string s;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "create %.0f ms (weights to device %.0f ms, warmup %.0f ms), device buffers %.0f MiB\n",
                  create_ms, upload_ms, warm_ms, double(device_bytes) / 1048576.0);
    s += buf;
    double total = 0;
    for (const auto& [name, e] : cx_->prof.t) total += e.first;
    for (const auto& [name, e] : cx_->prof.t) {
      std::snprintf(buf, sizeof(buf), "  %-14s %9.3f ms  %5.1f %%  (%ld calls, %.1f us each)\n", name.c_str(), e.first,
                    100.0 * e.first / total, e.second, 1e3 * e.first / double(e.second));
      s += buf;
    }
    return s;
  }
  void profile_reset() { cx_->prof.t.clear(); }

 private:
  static constexpr int kMaxSteps = 64;
  struct Cond {  // 条件 1 つぶんの状態
    int n = -1;
    PinBuf host, roth;       // 直近のトークン (比較用・転送元)、prefix の回転表
    std::vector<float> pos;  // prefix の位置
    DevBuf s, proj, rot;     // トークン、全ブロックの [キー | 値] の射影 [n][2 * layers * dim]、回転表
  };
  struct Block {
    Dense qkvg, wo, w13, w2;
  };

  static const char* cname(int c) {
    static const char* const names[kCtx] = {"text", "speaker", "voice", "style", "latent"};
    return names[c];
  }
  void read_layout(const Weights& w) {
    const TensorView& ip = tensor(w, "in_proj.weight");
    const TensorView& qn = tensor(w, "blocks.0.attention.q_norm.weight");
    if (ip.shape.size() != 2 || qn.shape.size() != 2) throw std::runtime_error("unexpected DiT layout");
    dim = int(ip.shape[0]);
    latent = int(ip.shape[1]);
    heads = int(qn.shape[0]);
    hd = int(qn.shape[1]);
    out_dim = int(tensor(w, "out_proj.weight").shape[0]);
    hidden = int(tensor(w, "blocks.0.mlp.w1.weight").shape[0]);
    rank = int(tensor(w, "blocks.0.attention_adaln.shift_down.weight").shape[0]);
    if (heads * hd != dim || hd % 4 || heads % 2 || out_dim % latent) throw std::runtime_error("unsupported DiT dimensions");
    mix_n = out_dim / latent;
    while (w.count("blocks." + std::to_string(layers) + ".mlp.w1.weight")) ++layers;
    for (int c = 0; c < kCtx; ++c)
      ctx_dim[c] = int(tensor(w, std::string("blocks.0.attention.wk_") + cname(c) + ".weight").shape[1]);
  }
  void upload(const Weights& w) {
    const int D = dim, B = layers;
    in_proj_.load(*cx_, {&tensor(w, "in_proj.weight", {D, latent})});
    out_proj_.load(*cx_, {&tensor(w, "out_proj.weight", {out_dim, D})});
    in_bias_.upload(tensor(w, "in_proj.bias", {D}).data, size_t(D));
    out_bias_.upload(tensor(w, "out_proj.bias", {out_dim}).data, size_t(out_dim));
    out_norm_.upload(tensor(w, "out_norm.weight", {D}).data, size_t(D));
    blocks_ = std::vector<Block>(static_cast<size_t>(B));
    std::vector<float> qw(size_t(B) * D), kw(size_t(B) * D);
    const float qs = 1.0f / std::sqrt(float(hd));  // スコアの 1 / sqrt(hd) を q の重みに掛けておく
    for (int b = 0; b < B; ++b) {
      const std::string p = "blocks." + std::to_string(b) + ".";
      const std::string a = p + "attention.";
      Block& bl = blocks_[size_t(b)];
      bl.qkvg.load(*cx_, {&tensor(w, a + "wq.weight", {D, D}), &tensor(w, a + "wk.weight", {D, D}), &tensor(w, a + "wv.weight", {D, D}),
                    &tensor(w, a + "gate.weight", {D, D})});
      bl.wo.load(*cx_, {&tensor(w, a + "wo.weight", {D, D})});
      bl.w13.load(*cx_, {&tensor(w, p + "mlp.w1.weight", {hidden, D}), &tensor(w, p + "mlp.w3.weight", {hidden, D})});
      bl.w2.load(*cx_, {&tensor(w, p + "mlp.w2.weight", {D, hidden})});
      const float* qn = tensor(w, a + "q_norm.weight", {heads, hd}).data;
      const float* kn = tensor(w, a + "k_norm.weight", {heads, hd}).data;
      for (int i = 0; i < D; ++i) {
        qw[size_t(b) * D + i] = qn[i] * qs;
        kw[size_t(b) * D + i] = kn[i];
      }
    }
    qw_.upload(qw.data(), qw.size());
    kw_.upload(kw.data(), kw.size());
    // 文脈の射影: 条件ごとに、全ブロックの [wk ; wv] を縦につなげた重み [2 * layers * dim][ctx_dim]
    for (int c = 0; c < kCtx; ++c) {
      std::vector<const TensorView*> parts;
      for (int b = 0; b < B; ++b) {
        const std::string a = "blocks." + std::to_string(b) + ".attention.";
        parts.push_back(&tensor(w, a + "wk_" + cname(c) + ".weight", {D, ctx_dim[c]}));
        parts.push_back(&tensor(w, a + "wv_" + cname(c) + ".weight", {D, ctx_dim[c]}));
      }
      ctx_w_[c].load(*cx_, parts);
    }
  }
  void allocate() {
    const size_t D = size_t(dim), B = size_t(layers), mf = size_t(opt.max_frames);
    cap_ = opt.max_ctx + opt.max_frames;
    kbuf_.ensure(B * size_t(cap_) * D);
    vbuf_.ensure(B * size_t(cap_) * D);
    for (auto& b : x_) b.ensure(mf * size_t(latent));
    vel_.ensure(mf * size_t(out_dim));
    mod_.ensure(size_t(kMaxSteps) * mod_elems());
    mix_.ensure(size_t(kMaxSteps) * size_t(mix_n));
    rot_.ensure(2 * mf * size_t(hd / 2));
    xh_.ensure(mf * size_t(latent));
    velh_.ensure(mf * size_t(out_dim));
    modh_.ensure(size_t(kMaxSteps) * mod_elems());
    mixh_.ensure(size_t(kMaxSteps) * size_t(mix_n));
    roth_.ensure(2 * mf * size_t(hd / 2));
    inv_.resize(size_t(hd / 2));
    for (int i = 0; i < hd / 2; ++i) inv_[size_t(i)] = std::pow(10000.0f, -float(2 * i) / float(hd));
    if (opt.preallocate) work(opt.max_frames, opt.max_ctx);
    size_t n = kbuf_.n + vbuf_.n + x_[0].n + x_[1].n + vel_.n + mod_.n + mix_.n + rot_.n + in_bias_.n + out_bias_.n + out_norm_.n +
               qw_.n + kw_.n + in_proj_.w.n + out_proj_.w.n + xd_.n + h_.n + t4_.n + q_.n + o_.n + y_.n + t2_.n + u_.n + sc_.n;
    for (const Block& b : blocks_) n += b.qkvg.w.n + b.wo.w.n + b.w13.w.n + b.w2.w.n;
    for (const Dense& d : ctx_w_) n += d.w.n;
    device_bytes = n * 4;
  }
  // S フレーム・N トークンに要る作業用のバッファを用意する (足りなければ広げる)
  void work(int S, int N) {
    const size_t s = size_t(S), D = size_t(dim);
    xd_.ensure(s * D);
    h_.ensure(s * D);
    t4_.ensure(s * 4 * D);
    q_.ensure(s * D);
    o_.ensure(s * D);
    y_.ensure(s * D);
    t2_.ensure(s * 2 * size_t(hidden));
    u_.ensure(s * size_t(hidden));
    sc_.ensure(size_t(heads) * s * (s + size_t(N)));
  }
  // cuBLAS は行列の大きさで中の処理を選び、初めて使うものは準備に時間がかかるので、何通りかの形で 1 回ずつ動かす
  void warm() {
    std::vector<float> x(size_t(opt.max_frames) * size_t(latent), 0.0f), cond(3 * size_t(dim), 0.0f), mix(size_t(mix_n), 0.0f);
    const float* st[kCtx];
    int n[kCtx];
    for (int pass = 0; pass < 2; ++pass) {
      // 文脈なしと、各条件に何トークンかある場合
      for (int c = 0; c < kCtx; ++c) n[c] = pass == 0 ? 0 : std::min(16, opt.max_ctx / kCtx);
      std::vector<std::vector<float>> toks(kCtx);
      std::vector<float> pos(static_cast<size_t>(n[kCtx - 1]), 1.0f);
      for (int c = 0; c < kCtx; ++c) {
        toks[size_t(c)].assign(size_t(n[c]) * size_t(ctx_dim[c]) + 1, 0.01f * float(c + 1));
        st[c] = toks[size_t(c)].data();
      }
      set_context(st, n, pos.data(), 0.0f);
      for (int S : {1, 8, 32, 128, 512, opt.max_frames})
        if (S <= opt.max_frames) sample(x.data(), S, cond.data(), mix.data(), 1, x.data());
    }
    for (Cond& c : cond_) c.n = -1;
    have_ctx_ = false;
    nctx_ = 0;
    last_S_ = 0;
    mods_.clear();
  }

  // ---- LowRankAdaLN (ホスト側) ----
  // 時刻の条件 cond [3][dim] から、全ブロックの (shift | 1 + scale | tanh(gate)) [3][2 * layers][dim] を作る。
  size_t mod_elems() const { return size_t(3) * 2 * size_t(layers) * size_t(dim); }
  void copy_adaln(const Weights& w) {
    static const char* const part[3] = {"shift", "scale", "gate"};
    const size_t D = size_t(dim), R = size_t(rank), W = 2 * size_t(layers);
    ad_down_.resize(3 * W * R * D);
    ad_up_.resize(3 * W * D * R);
    ad_bias_.resize(3 * W * D);
    for (size_t p = 0; p < 3; ++p)
      for (size_t wch = 0; wch < W; ++wch) {
        const std::string pre = "blocks." + std::to_string(wch / 2) + (wch % 2 ? ".mlp_adaln." : ".attention_adaln.") + part[p];
        const size_t i = p * W + wch;
        std::memcpy(ad_down_.data() + i * R * D, tensor(w, pre + "_down.weight", {rank, dim}).data, R * D * 4);
        std::memcpy(ad_up_.data() + i * D * R, tensor(w, pre + "_up.weight", {dim, rank}).data, D * R * 4);
        std::memcpy(ad_bias_.data() + i * D, tensor(w, pre + "_up.bias", {dim}).data, D * 4);
      }
  }
  static float dot(const float* a, const float* b, size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
      s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
      s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    alignas(32) float t[8];
    _mm256_store_ps(t, _mm256_add_ps(s0, s1));
    float r = ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]));
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
  }
  const float* modulation(const float* cond) {
    const size_t D = size_t(dim), R = size_t(rank), W = 2 * size_t(layers);
    for (auto& m : mods_)
      if (m.valid && std::memcmp(m.cond.data(), cond, 3 * D * 4) == 0) return m.buf.data();
    if (mods_.empty()) mods_.resize(16);
    Mod& m = mods_[size_t(mod_next_)];
    mod_next_ = (mod_next_ + 1) % int(mods_.size());
    m.valid = false;
    m.cond.assign(cond, cond + 3 * D);
    m.buf.resize(mod_elems());
    std::vector<float> silu(3 * D), tmp(R);
    for (size_t i = 0; i < 3 * D; ++i) silu[i] = cond[i] / (1.0f + std::exp(-cond[i]));
    for (size_t p = 0; p < 3; ++p)
      for (size_t wch = 0; wch < W; ++wch) {
        const size_t i = p * W + wch;
        const float* down = ad_down_.data() + i * R * D;
        const float* up = ad_up_.data() + i * D * R;
        float* dst = m.buf.data() + i * D;
        for (size_t r = 0; r < R; ++r) tmp[r] = dot(down + r * D, silu.data() + p * D, D);
        for (size_t d = 0; d < D; ++d) {
          const float v = dot(up + d * R, tmp.data(), R) + ad_bias_[i * D + d] + cond[p * D + d];
          dst[d] = p == 0 ? v : p == 1 ? v + 1.0f : std::tanh(v);
        }
      }
    m.valid = true;
    return m.buf.data();
  }

  // ---- 実行 ----
  // 回転表 [n][hd/2]: 位置 pos[t] の角度 pos * inv[i] の cos と sin
  void fill_rot(float* cs, float* sn, const float* pos, int n) const {
    const int half = hd / 2;
    for (int t = 0; t < n; ++t)
      for (int i = 0; i < half; ++i) {
        const float ang = pos[t] * inv_[size_t(i)];
        cs[size_t(t) * half + i] = std::cos(ang);
        sn[size_t(t) * half + i] = std::sin(ang);
      }
  }
  void check_run(int S) {
    if (!have_ctx_) throw std::runtime_error("set_context was not called");
    if (S < 1 || S > opt.max_frames) throw std::runtime_error("frame count out of range");
    work(S, nctx_);
  }
  void upload_inputs(int S, int steps) {
    cu(cudaMemcpyAsync(x_[0].p, xh_.p, size_t(S) * size_t(latent) * 4, cudaMemcpyHostToDevice, cx_->stream), "upload x");
    cu(cudaMemcpyAsync(mod_.p, modh_.p, size_t(steps) * mod_elems() * 4, cudaMemcpyHostToDevice, cx_->stream), "upload modulation");
    cu(cudaMemcpyAsync(mix_.p, mixh_.p, size_t(steps) * size_t(mix_n) * 4, cudaMemcpyHostToDevice, cx_->stream), "upload mix");
  }
  // velocity 1 回 (vel_ に書く) と Euler 更新 1 回 (xn に書く)。mod: [3][2 * layers][dim]、mix: [mix_n]
  void step(const float* x, const float* mod, const float* mix, float* xn, int S) {
    Context& cx = *cx_;
    const cudaStream_t st = cx.stream;
    const int D = dim, B = layers, N = nctx_, T = S + N;
    const size_t W = 2 * size_t(B);
    auto shift = [&](size_t w) { return mod + (0 * W + w) * D; };
    auto scale = [&](size_t w) { return mod + (1 * W + w) * D; };
    auto gate = [&](size_t w) { return mod + (2 * W + w) * D; };
    const size_t half = size_t(hd / 2);
    in_proj_.forward(cx, x, latent, S, xd_.p, D);
    cx.mark("dense");
    k::add_rms_affine(st, xd_.p, nullptr, in_bias_.p, S, D, opt.eps, scale(0), shift(0), h_.p);
    cx.mark("norm");
    for (int b = 0; b < B; ++b) {
      const Block& bl = blocks_[size_t(b)];
      float* kb = kbuf_.p + size_t(b) * size_t(cap_) * D;
      float* vb = vbuf_.p + size_t(b) * size_t(cap_) * D;
      // ---- attention ----
      bl.qkvg.forward(cx, h_.p, D, S, t4_.p, 4 * D);
      cx.mark("dense");
      k::qkv(st, {t4_.p, 4 * D, 0, qw_.p + size_t(b) * D, rot_.p, rot_.p + size_t(opt.max_frames) * half, q_.p, D},
             {t4_.p, 4 * D, D, kw_.p + size_t(b) * D, rot_.p, rot_.p + size_t(opt.max_frames) * half, kb + size_t(N) * D, D},
             {t4_.p, 4 * D, 2 * D, D, vb + size_t(N) * D, D}, S, heads, hd, opt.eps);
      cx.mark("qkv");
      attention(cx, q_.p, kb, vb, S, T, heads, hd, sc_.p, o_.p);
      k::mul_sigmoid(st, o_.p, t4_.p + 3 * D, 4 * D, S, D);
      cx.mark("gate");
      bl.wo.forward(cx, o_.p, D, S, y_.p, D);
      cx.mark("dense");
      k::add_rms_affine(st, xd_.p, y_.p, gate(size_t(2 * b)), S, D, opt.eps, scale(size_t(2 * b + 1)), shift(size_t(2 * b + 1)), h_.p);
      cx.mark("norm");
      // ---- SwiGLU ----
      bl.w13.forward(cx, h_.p, D, S, t2_.p, 2 * hidden);
      cx.mark("dense");
      k::swiglu(st, t2_.p, 2 * hidden, S, hidden, u_.p);
      cx.mark("swiglu");
      bl.w2.forward(cx, u_.p, hidden, S, y_.p, D);
      cx.mark("dense");
      const bool last = b == B - 1;
      k::add_rms_affine(st, xd_.p, y_.p, gate(size_t(2 * b + 1)), S, D, opt.eps, last ? out_norm_.p : scale(size_t(2 * b + 2)),
                        last ? nullptr : shift(size_t(2 * b + 2)), h_.p);
      cx.mark("norm");
    }
    out_proj_.forward(cx, h_.p, D, S, vel_.p, out_dim);
    cx.mark("dense");
    k::bias_euler(st, vel_.p, out_bias_.p, x, mix, xn, S, latent, mix_n);
    cx.mark("euler");
  }

  struct Mod {
    std::vector<float> cond, buf;
    bool valid = false;
  };
  std::vector<Mod> mods_;
  int mod_next_ = 0;
  std::vector<float> ad_down_, ad_up_, ad_bias_;
  std::unique_ptr<Context> cx_;
  Dense in_proj_, out_proj_, ctx_w_[kCtx];
  std::vector<Block> blocks_;
  DevBuf in_bias_, out_bias_, out_norm_, qw_, kw_;
  Cond cond_[kCtx];
  DevBuf kbuf_, vbuf_;  // [layers][cap][dim]: 先頭 N 行が文脈、その後ろに自己注意のぶん
  DevBuf x_[2], vel_, mod_, mix_, rot_;
  DevBuf xd_, h_, t4_, q_, o_, y_, t2_, u_, sc_;
  PinBuf xh_, velh_, modh_, mixh_, roth_;
  std::vector<float> inv_;
  int cap_ = 0, nctx_ = 0, last_ = 0, last_S_ = 0;
  float target_start_ = 0;
  bool have_ctx_ = false;
};

}  // namespace irn::cuda
