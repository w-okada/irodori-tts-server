// irodori: Irodori-TTS の DiT (`TextToLatentRFDiT.velocity`) の Direct3D 12 版 (コンピュートシェーダーのみ)。
// CPU 版 (irn/dit.hpp)・CUDA 版 (irn/cuda/dit_cuda.hpp) と同じ計算を fp32 で行う。DirectML・ONNX は使わない。
// 重みは CPU 版と同じ「名前 → float32 配列」。GPU のメーカーを問わない (D3D12 の機能レベル 11_0 と cs_5_0)。
//
// 1 ブロックの流れ (h は RMSNorm + AdaLN を通した入力 [S][dim]):
//   [q | k | v | gate] = h W^T          行列積 (4 つの全結合を 1 回に)
//   q, k を head ごとに RMSNorm + RoPE、v を写す   シェーダー 1 回 (k, v はブロックごとの文脈の後ろに、行列積が読む並びで書く)
//   scores = q k^T、softmax、o = P v     行列積 (head ごとの行列をまとめて 1 回) + シェーダー + 行列積
//   o *= sigmoid(gate)                  シェーダー
//   y = o Wo^T                          行列積
//   x += tanh(gate) * y、h = AdaLN(RMSNorm(x))   シェーダー 1 回
//   [m1 | m3] = h W^T、u = silu(m1) * m3、y = u W2^T、x += ..., h = ...   行列積、シェーダー、行列積、シェーダー
// LowRankAdaLN の係数 (shift、1 + scale、tanh(gate)) は時刻だけで決まる小さな計算なので、ホストで作って覚えておき
// (サンプラーは毎回同じ時刻を使う)、適用だけをシェーダーで行う。
//
// 形: フレーム数 S も文脈のトークン数 N も、呼び出しごとに自由に変えてよい (1 <= S <= max_frames、0 <= N)。
// 形ごとに作るもの (コンパイルし直すシェーダーなど) は無く、作業用のバッファは作成時に最大の形で確保する。
// サンプリングは全ステップを 1 本のコマンドリストに積んで 1 回で実行する。ホストとの往復は最初のノイズと
// 最後の潜在表現だけ。
#pragma once
#include <immintrin.h>
#include <cmath>
#include <cstdio>
#include <memory>
#include "irn/dx/core.hpp"
#include "irn/dx/gemm.hpp"
#include "irn/dx/kernels.hpp"
#include "irn/dx/shared.hpp"

namespace irn::dx {

struct DitDxOptions {
  int max_frames = 1500;    // 音声フレーム数の上限
  int max_ctx = 2304;       // 文脈のトークン数 (全条件の合計) の上限
  float eps = 1e-5f;        // ModelConfig.norm_eps
  bool preallocate = true;  // 作業用のバッファを pre_frames・pre_ctx の形で先に確保する (それより大きい形は初めて来たときに広げる)
  int pre_frames = 768;     // 先に確保する形 (30 秒ぶん)。上限 (max_frames・max_ctx) いっぱいで確保すると 0.7 GiB ほど増える
  int pre_ctx = 768;
  bool warmup = true;       // 作成時に小さな形で 1 回実行しておく (ドライバーの初回の準備を済ませる)
  bool profile = false;     // 調査用: 演算の種類ごとの GPU 上の時間を測る (タイムスタンプの問い合わせを挟む)
  int adapter = -1;         // 使うアダプタの番号 (負なら高性能な GPU を優先)
};

class DitDx {
 public:
  static constexpr int kCtx = 5;  // text, speaker, voice, style, prefix (latent)
  int dim = 0, heads = 0, hd = 0, latent = 0, out_dim = 0, layers = 0, rank = 0, hidden = 0, mix_n = 0;
  int ctx_dim[kCtx] = {};
  DitDxOptions opt;
  double create_ms = 0, device_ms = 0, shader_ms = 0, upload_ms = 0, warm_ms = 0;
  int ctx_reused = 0;  // 直近の set_context で使い回した条件の数
  size_t device_bytes = 0;

  DitDx(const Weights& w, const DitDxOptions& o) : opt(o) {
    const double t0 = wall_ms();
    read_layout(w);
    copy_adaln(w);
    // デバイスと共通のシェーダーは、同じプロセスのテキスト側・復号と共用する (先に作られていればそれを使う)
    sh_ = Shared::get(opt.adapter);
    std::lock_guard<std::recursive_mutex> lock(sh_->mu);
    cx_ = &sh_->cx;
    gemm_ = &sh_->gemm;
    ks_ = &sh_->ks;
    device_ms = wall_ms() - t0;
    shader_ms = cx_->compile_ms;
    const double t1 = wall_ms();
    upload(w);
    allocate();
    cx_->flush();
    upload_ms = wall_ms() - t1;
    if (opt.warmup) {
      const double t2 = wall_ms();
      warm();
      warm_ms = wall_ms() - t2;
    }
    if (opt.profile) cx_->prof.on = true;
    create_ms = wall_ms() - t0;
  }
  ~DitDx() {
    try {
      if (cx_) {
        std::lock_guard<std::recursive_mutex> lock(sh_->mu);
        cx_->flush();
      }
    } catch (...) {
    }
  }

  int ctx_tokens() const { return nctx_; }
  Context& context() { return *cx_; }
  const std::shared_ptr<Shared>& shared() const { return sh_; }
  const GemmSet& gemm() const { return *gemm_; }

  // states[c]: [n[c]][ctx_dim[c]] 有効なトークンだけ (0 個でもよい)。prefix_pos: [n[4]]。target_start: フレーム 0 の位置。
  // 内容が前回と同じ条件は射影し直さない。戻る時点で GPU 側の処理は終わっている。
  void set_context(const float* const states[kCtx], const int n[kCtx], const float* prefix_pos, float target_start) {
    std::lock_guard<std::recursive_mutex> lock(sh_->mu);
    int total = 0;
    for (int c = 0; c < kCtx; ++c) {
      if (n[c] < 0) throw std::runtime_error("set_context: negative token count");
      total += n[c];
    }
    if (total > opt.max_ctx) throw std::runtime_error("set_context: too many context tokens");
    Context& cx = *cx_;
    const int D = dim, B = layers;
    const size_t half = size_t(hd / 2);
    bool changed = !have_ctx_ || total != nctx_;
    int reused = 0;
    for (int c = 0; c < kCtx; ++c) {
      Cond& cd = cond_[c];
      const size_t elems = size_t(n[c]) * size_t(ctx_dim[c]);
      const bool same = cd.n == n[c] && (n[c] == 0 || std::memcmp(cd.host.data(), states[c], elems * 4) == 0) &&
                        (c != kCtx - 1 || n[c] == 0 || std::memcmp(cd.pos.data(), prefix_pos, size_t(n[c]) * 4) == 0);
      if (same) {
        ++reused;
        continue;
      }
      changed = true;
      cd.n = -1;
      if (n[c] > 0) {
        cd.host.assign(states[c], states[c] + elems);
        // 1 行の要素数を 4 の倍数にそろえて送る
        const int ld = (ctx_dim[c] + 3) / 4 * 4;
        const float* src = states[c];
        if (ld != ctx_dim[c]) {
          pad_.assign(size_t(n[c]) * size_t(ld), 0.0f);
          for (int r = 0; r < n[c]; ++r)
            std::memcpy(pad_.data() + size_t(r) * ld, states[c] + size_t(r) * ctx_dim[c], size_t(ctx_dim[c]) * 4);
          src = pad_.data();
        }
        cd.s.ensure(cx, size_t(n[c]) * size_t(ld));
        cd.proj.ensure(cx, size_t(n[c]) * 2 * B * D);
        cx.upload(Ref(cd.s), src, size_t(n[c]) * size_t(ld));
        // 全ブロックの [キー | 値] の射影を 1 回の行列積で
        ctx_w_[c].forward(cx, *gemm_, Ref(cd.s), ld, n[c], Ref(cd.proj), 2 * B * D, "ctx dense");
        if (c == kCtx - 1) {
          cd.pos.assign(prefix_pos, prefix_pos + n[c]);
          const size_t tn = size_t(n[c]) * half;
          roth_.resize(2 * tn);
          fill_rot(roth_.data(), roth_.data() + tn, cd.pos.data(), n[c]);
          cd.rot.ensure(cx, 2 * tn);
          cx.upload(Ref(cd.rot), roth_.data(), 2 * tn);
        }
      }
      cd.n = n[c];
    }
    ctx_reused = reused;
    if (changed) {
      // ブロックごとのキー・値のバッファの先頭に、CPU 版と同じ並び (text が最後) で置く
      static constexpr int order[kCtx] = {1, 2, 3, 4, 0};
      int off = 0;
      for (int i = 0; i < kCtx; ++i) {
        const int c = order[i];
        Cond& cd = cond_[c];
        if (cd.n <= 0) continue;
        const bool rot = c == kCtx - 1;
        for (int b = 0; b < B; ++b) {
          k::QkvArgs a;
          a.src = Ref(cd.proj);
          a.sld = 2 * B * D;
          a.koff = b * 2 * D;
          a.voff = b * 2 * D + D;
          a.kw = Ref(kw_, size_t(b) * D);
          if (rot) {
            a.qcs = Ref(cd.rot);
            a.qsn = Ref(cd.rot, size_t(cd.n) * half);
            a.rope_k = true;
          }
          a.kp = Ref(kp_, size_t(b) * block_elems());
          a.vp = Ref(vp_, size_t(b) * block_elems());
          a.t0 = off;
          a.cap = cap_;
          k::qkv(cx, *ks_, a, cd.n, heads, hd, opt.eps);
        }
        off += cd.n;
      }
      nctx_ = total;
    }
    if (!have_ctx_ || target_start_ != target_start) {
      target_start_ = target_start;
      std::vector<float> pos(static_cast<size_t>(opt.max_frames));
      for (int t = 0; t < opt.max_frames; ++t) pos[size_t(t)] = target_start + float(t);
      const size_t tn = size_t(opt.max_frames) * half;
      roth_.resize(2 * tn);
      fill_rot(roth_.data(), roth_.data() + tn, pos.data(), opt.max_frames);
      cx.upload(Ref(rot_), roth_.data(), 2 * tn);
    }
    have_ctx_ = true;
    cx.flush();
  }

  // x: [S][latent]、cond: [3 * dim]、out: [S][out_dim]
  void velocity(const float* x, int S, const float* cond, float* out) {
    std::lock_guard<std::recursive_mutex> lock(sh_->mu);
    check_run(S);
    Context& cx = *cx_;
    cx.upload(Ref(x_[0]), x, size_t(S) * size_t(latent));
    cx.upload(Ref(mod_), modulation(cond), mod_elems());
    const float zero[8] = {};
    step(Ref(x_[0]), 0, zero, Ref(x_[1]), S);
    cx.download(Ref(vel_), out, size_t(S) * size_t(out_dim));
    cx.flush();
    last_S_ = 0;
  }

  // サンプリング全体。x_0 = noise、x_{i+1} = x_i + Σ_j mix[i][j] * vel_i[:, j*latent:(j+1)*latent]。
  // conds: [steps][3 * dim]、mix: [steps][mix_n]、out: [S][latent] (nullptr なら読み戻さない。結果は latent_device())
  void sample(const float* noise, int S, const float* conds, const float* mix, int steps, float* out) {
    std::lock_guard<std::recursive_mutex> lock(sh_->mu);
    check_run(S);
    if (steps < 1 || steps > kMaxSteps) throw std::runtime_error("sample: step count out of range");
    Context& cx = *cx_;
    cx.upload(Ref(x_[0]), noise, size_t(S) * size_t(latent));
    for (int i = 0; i < steps; ++i)
      cx.upload(Ref(mod_, size_t(i) * mod_elems()), modulation(conds + size_t(i) * 3 * size_t(dim)), mod_elems());
    int cur = 0;
    for (int i = 0; i < steps; ++i) {
      step(Ref(x_[cur]), size_t(i) * mod_elems(), mix + size_t(i) * size_t(mix_n), Ref(x_[cur ^ 1]), S);
      cur ^= 1;
    }
    last_ = cur;
    last_S_ = S;
    if (out) cx.download(Ref(x_[cur]), out, size_t(S) * size_t(latent));
    cx.flush();
  }
  // 直近の sample の結果 [frames][latent] (fp32) があるバッファ。次の sample / velocity まで有効。
  DevBuf* latent_device(int* frames) {
    if (frames) *frames = last_S_;
    return last_S_ > 0 ? &x_[last_] : nullptr;
  }

  std::string report() const {
    std::string s;
    char buf[320];
    // デバッグレイヤーの出力 (IRN_DX_DEBUG)。読むたびに消えるので、ためておく
    if (cx_->debug_layer) {
      const std::string m = cx_->debug_messages();
      for (char ch : m) debug_count_ += ch == '\n';
      debug_log_ += m;
    }
    std::snprintf(buf, sizeof(buf),
                  "adapter: %s\ncreate %.0f ms (device %.0f ms, shaders %.0f ms [%d of %d from cache], weights and buffers %.0f ms, "
                  "warmup %.0f ms), device buffers %.0f MiB\n",
                  cx_->adapter_name.c_str(), create_ms, device_ms, shader_ms, cx_->kernels_cached, cx_->kernels_made, upload_ms,
                  warm_ms, double(device_bytes) / 1048576.0);
    s += buf;
    std::snprintf(buf, sizeof(buf), "debug layer: %s%s, %d messages\n", cx_->debug_layer ? "on" : "off",
                  cx_->gpu_validation ? " (with GPU-based validation)" : "", debug_count_);
    s += buf;
    s += debug_log_;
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
    std::vector<float> host, pos;  // 直近のトークン (比較用)、prefix の位置
    DevBuf s, proj, rot;           // トークン、全ブロックの [キー | 値] の射影 [n][2 * layers * dim]、回転表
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
    if (heads * hd != dim || hd % 16 || heads % 2 || out_dim % latent || latent % 4 || hidden % 4)
      throw std::runtime_error("unsupported DiT dimensions");
    mix_n = out_dim / latent;
    if (mix_n > 8) throw std::runtime_error("unsupported DiT dimensions (too many output heads)");
    while (w.count("blocks." + std::to_string(layers) + ".mlp.w1.weight")) ++layers;
    for (int c = 0; c < kCtx; ++c)
      ctx_dim[c] = int(tensor(w, std::string("blocks.0.attention.wk_") + cname(c) + ".weight").shape[1]);
  }
  void upload(const Weights& w) {
    Context& cx = *cx_;
    const int D = dim, B = layers;
    in_proj_.load(cx, {&tensor(w, "in_proj.weight", {D, latent})});
    out_proj_.load(cx, {&tensor(w, "out_proj.weight", {out_dim, D})});
    in_bias_.upload(cx, tensor(w, "in_proj.bias", {D}).data, size_t(D));
    out_bias_.upload(cx, tensor(w, "out_proj.bias", {out_dim}).data, size_t(out_dim));
    out_norm_.upload(cx, tensor(w, "out_norm.weight", {D}).data, size_t(D));
    blocks_ = std::vector<Block>(static_cast<size_t>(B));
    std::vector<float> qw(size_t(B) * D), kw(size_t(B) * D);
    const float qs = 1.0f / std::sqrt(float(hd));  // スコアの 1 / sqrt(hd) を q の重みに掛けておく
    for (int b = 0; b < B; ++b) {
      const std::string p = "blocks." + std::to_string(b) + ".";
      const std::string a = p + "attention.";
      Block& bl = blocks_[size_t(b)];
      bl.qkvg.load(cx, {&tensor(w, a + "wq.weight", {D, D}), &tensor(w, a + "wk.weight", {D, D}), &tensor(w, a + "wv.weight", {D, D}),
                        &tensor(w, a + "gate.weight", {D, D})});
      bl.wo.load(cx, {&tensor(w, a + "wo.weight", {D, D})});
      bl.w13.load(cx, {&tensor(w, p + "mlp.w1.weight", {hidden, D}), &tensor(w, p + "mlp.w3.weight", {hidden, D})});
      bl.w2.load(cx, {&tensor(w, p + "mlp.w2.weight", {D, hidden})});
      const float* qn = tensor(w, a + "q_norm.weight", {heads, hd}).data;
      const float* kn = tensor(w, a + "k_norm.weight", {heads, hd}).data;
      for (int i = 0; i < D; ++i) {
        qw[size_t(b) * D + i] = qn[i] * qs;
        kw[size_t(b) * D + i] = kn[i];
      }
    }
    qw_.upload(cx, qw.data(), qw.size());
    kw_.upload(cx, kw.data(), kw.size());
    // 文脈の射影: 条件ごとに、全ブロックの [wk ; wv] を縦につなげた重み [2 * layers * dim][ctx_dim]
    for (int c = 0; c < kCtx; ++c) {
      std::vector<const TensorView*> parts;
      for (int b = 0; b < B; ++b) {
        const std::string a = "blocks." + std::to_string(b) + ".attention.";
        parts.push_back(&tensor(w, a + "wk_" + cname(c) + ".weight", {D, ctx_dim[c]}));
        parts.push_back(&tensor(w, a + "wv_" + cname(c) + ".weight", {D, ctx_dim[c]}));
      }
      ctx_w_[c].load(cx, parts);
    }
  }
  size_t block_elems() const { return size_t(cap_) * size_t(dim); }
  void allocate() {
    Context& cx = *cx_;
    const size_t B = size_t(layers), mf = size_t(opt.max_frames);
    cap_ = (opt.max_ctx + opt.max_frames + 15) / 16 * 16;
    kp_.ensure(cx, B * block_elems());
    vp_.ensure(cx, B * block_elems());
    for (auto& b : x_) b.ensure(cx, mf * size_t(latent));
    vel_.ensure(cx, mf * size_t(out_dim));
    mod_.ensure(cx, size_t(kMaxSteps) * mod_elems());
    rot_.ensure(cx, 2 * mf * size_t(hd / 2));
    inv_.resize(size_t(hd / 2));
    for (int i = 0; i < hd / 2; ++i) inv_[size_t(i)] = std::pow(10000.0f, -float(2 * i) / float(hd));
    if (opt.preallocate) work(std::min(opt.max_frames, opt.pre_frames), std::min(opt.max_ctx, opt.pre_ctx));
    recount();
  }
  void recount() {
    size_t n = kp_.n + vp_.n + x_[0].n + x_[1].n + vel_.n + mod_.n + rot_.n + in_bias_.n + out_bias_.n + out_norm_.n + qw_.n + kw_.n +
               in_proj_.w.n + out_proj_.w.n + xd_.n + h_.n + t4_.n + q_.n + o_.n + y_.n + t2_.n + u_.n + sc_.n;
    for (const Block& b : blocks_) n += b.qkvg.w.n + b.wo.w.n + b.w13.w.n + b.w2.w.n;
    for (const Dense& d : ctx_w_) n += d.w.n;
    device_bytes = n * 4;
  }
  // S フレーム・N トークンに要る作業用のバッファを用意する (足りなければ広げる)。
  // 広げるときは 256 刻みに切り上げる (少しずつ長くなる入力で毎回確保し直さないように)
  void work(int S, int N) {
    Context& cx = *cx_;
    const size_t D = size_t(dim);
    if (size_t(S) * D > xd_.n) S = std::min(opt.max_frames, (S + 255) / 256 * 256);
    if (size_t(heads) * size_t(S) * size_t((S + N + 3) / 4 * 4) > sc_.n) {
      S = std::min(opt.max_frames, (S + 255) / 256 * 256);
      N = std::min(opt.max_ctx, (N + 255) / 256 * 256);
    }
    const size_t s = size_t(S), before = sc_.n + xd_.n;
    xd_.ensure(cx, s * D);
    h_.ensure(cx, s * D);
    t4_.ensure(cx, s * 4 * D);
    q_.ensure(cx, s * D);
    o_.ensure(cx, s * D);
    y_.ensure(cx, s * D);
    t2_.ensure(cx, s * 2 * size_t(hidden));
    u_.ensure(cx, s * size_t(hidden));
    sc_.ensure(cx, size_t(heads) * s * size_t((S + N + 3) / 4 * 4));
    if (sc_.n + xd_.n != before && device_bytes) recount();
  }
  // ドライバーは PSO を初めて使うときに準備をすることがあるので、小さな形で 1 回ずつ動かす
  void warm() {
    std::vector<float> x(size_t(8) * size_t(latent), 0.0f), cond(3 * size_t(dim), 0.0f), mix(size_t(mix_n), 0.0f);
    const float* st[kCtx];
    int n[kCtx];
    std::vector<std::vector<float>> toks(kCtx);
    for (int c = 0; c < kCtx; ++c) {
      n[c] = std::min(4, opt.max_ctx / kCtx);
      toks[size_t(c)].assign(size_t(n[c]) * size_t(ctx_dim[c]) + 1, 0.01f * float(c + 1));
      st[c] = toks[size_t(c)].data();
    }
    std::vector<float> pos(static_cast<size_t>(n[kCtx - 1]), 1.0f);
    set_context(st, n, pos.data(), 0.0f);
    const int ws = std::min(8, opt.max_frames);
    sample(x.data(), ws, cond.data(), mix.data(), 1, x.data());
    // 小さな形では使われない行列積の版も 1 回ずつ動かす (入力層の重みで、ごく小さな行列積)
    for (size_t i = 0; i < gemm_->count(); ++i)
      gemm_->run_variant(*cx_, int(i), Ref(in_proj_.w), latent, 16, Ref(x_[0]), latent, std::min(4, ws), Ref(xd_), dim, "warm", {});
    cx_->flush();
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
    // 整列していないスタックでも安全なように loadu / storeu を使う
    float t[8];
    _mm256_storeu_ps(t, _mm256_add_ps(s0, s1));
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
  // 注意 (head ごとの行列をまとめて 1 回の行列積で)。q [S][dim]、キー・値はこのブロックのバッファ (T 行ぶん)。
  void attention(int b, int S, int T) {
    Context& cx = *cx_;
    const int ldt = (T + 3) / 4 * 4;
    const uint32_t per_head = uint32_t(size_t(S) * size_t(ldt) / 4);
    GemmBatch sb;  // scores_h [S][T] = Q_h [S][hd] K_h^T
    sb.count = uint32_t(heads);
    sb.xz = uint32_t(hd / 4);
    sb.yz = per_head;
    sb.wz = uint32_t(cap_ / 16) * uint32_t(hd) * 4;
    gemm_->run_variant(cx, gemm_->pick_short(double(heads) * S * T), Ref(kp_, size_t(b) * block_elems()), hd, ldt, Ref(q_), dim, S,
                       Ref(sc_), ldt, "attn scores", sb);
    k::softmax_rows(cx, *ks_, Ref(sc_), heads, S, T, ldt);
    GemmBatch vb;  // O_h [S][hd] = P_h [S][T] V_h
    vb.count = uint32_t(heads);
    vb.xz = per_head;
    vb.yz = uint32_t(hd / 4);
    vb.ps = uint32_t(cap_) * 4;
    vb.wz = uint32_t(hd / 16) * vb.ps;
    gemm_->run_variant(cx, gemm_->pick_cells(double(heads) * S * hd), Ref(vp_, size_t(b) * block_elems()), T, hd, Ref(sc_), ldt, S,
                       Ref(o_), dim, "attn values", vb);
  }
  // velocity 1 回 (vel_ に書く) と Euler 更新 1 回 (xn に書く)。mod_off: mod_ の中の [3][2 * layers][dim] の位置、mix: [mix_n]
  void step(Ref x, size_t mod_off, const float* mix, Ref xn, int S) {
    Context& cx = *cx_;
    const GemmSet& g = *gemm_;
    const k::Set& ks = *ks_;
    const int D = dim, B = layers, N = nctx_, T = S + N;
    const size_t W = 2 * size_t(B);
    auto shift = [&](size_t w) { return Ref(mod_, mod_off + (0 * W + w) * D); };
    auto scale = [&](size_t w) { return Ref(mod_, mod_off + (1 * W + w) * D); };
    auto gate = [&](size_t w) { return Ref(mod_, mod_off + (2 * W + w) * D); };
    const size_t half = size_t(hd / 2);
    in_proj_.forward(cx, g, x, latent, S, Ref(xd_), D);
    k::add_rms_affine(cx, ks, Ref(xd_), Ref(), Ref(in_bias_), S, D, opt.eps, scale(0), shift(0), Ref(h_));
    for (int b = 0; b < B; ++b) {
      const Block& bl = blocks_[size_t(b)];
      // ---- attention ----
      bl.qkvg.forward(cx, g, Ref(h_), D, S, Ref(t4_), 4 * D);
      k::QkvArgs a;
      a.src = Ref(t4_);
      a.sld = 4 * D;
      a.qoff = 0;
      a.koff = D;
      a.voff = 2 * D;
      a.qw = Ref(qw_, size_t(b) * D);
      a.kw = Ref(kw_, size_t(b) * D);
      a.qcs = Ref(rot_);
      a.qsn = Ref(rot_, size_t(opt.max_frames) * half);
      a.rope_q = a.rope_k = true;
      a.qdst = Ref(q_);
      a.qld = D;
      a.kp = Ref(kp_, size_t(b) * block_elems());
      a.vp = Ref(vp_, size_t(b) * block_elems());
      a.t0 = N;
      a.cap = cap_;
      k::qkv(cx, ks, a, S, heads, hd, opt.eps);
      attention(b, S, T);
      k::mul_sigmoid(cx, ks, Ref(o_), Ref(t4_), 4 * D, 3 * D, S, D);
      bl.wo.forward(cx, g, Ref(o_), D, S, Ref(y_), D);
      k::add_rms_affine(cx, ks, Ref(xd_), Ref(y_), gate(size_t(2 * b)), S, D, opt.eps, scale(size_t(2 * b + 1)),
                        shift(size_t(2 * b + 1)), Ref(h_));
      // ---- SwiGLU ----
      bl.w13.forward(cx, g, Ref(h_), D, S, Ref(t2_), 2 * hidden);
      k::swiglu(cx, ks, Ref(t2_), 2 * hidden, S, hidden, Ref(u_));
      bl.w2.forward(cx, g, Ref(u_), hidden, S, Ref(y_), D);
      const bool last = b == B - 1;
      k::add_rms_affine(cx, ks, Ref(xd_), Ref(y_), gate(size_t(2 * b + 1)), S, D, opt.eps,
                        last ? Ref(out_norm_) : scale(size_t(2 * b + 2)), last ? Ref() : shift(size_t(2 * b + 2)), Ref(h_));
    }
    out_proj_.forward(cx, g, Ref(h_), D, S, Ref(vel_), out_dim);
    k::bias_euler(cx, ks, Ref(vel_), Ref(out_bias_), x, mix, xn, S, latent, mix_n);
  }

  struct Mod {
    std::vector<float> cond, buf;
    bool valid = false;
  };
  mutable std::string debug_log_;
  mutable int debug_count_ = 0;
  std::vector<Mod> mods_;
  int mod_next_ = 0;
  std::vector<float> ad_down_, ad_up_, ad_bias_;
  std::shared_ptr<Shared> sh_;
  Context* cx_ = nullptr;
  GemmSet* gemm_ = nullptr;
  k::Set* ks_ = nullptr;
  Dense in_proj_, out_proj_, ctx_w_[kCtx];
  std::vector<Block> blocks_;
  DevBuf in_bias_, out_bias_, out_norm_, qw_, kw_;
  Cond cond_[kCtx];
  DevBuf kp_, vp_;  // [layers] × キー・値 (cap 行ぶん。先頭 N 行が文脈、その後ろに自己注意のぶん)。並びは kernels.hpp の qkv を参照
  DevBuf x_[2], vel_, mod_, rot_;
  DevBuf xd_, h_, t4_, q_, o_, y_, t2_, u_, sc_;
  std::vector<float> inv_, roth_, pad_;
  int cap_ = 0, nctx_ = 0, last_ = 0, last_S_ = 0;
  float target_start_ = 0;
  bool have_ctx_ = false;
};

}  // namespace irn::dx
