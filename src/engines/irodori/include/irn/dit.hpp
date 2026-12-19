// irodori: the diffusion Transformer of Irodori-TTS (`TextToLatentRFDiT.velocity`).
// Clean-room implementation of the velocity prediction for one row (batch size 1, every target
// frame valid):
//
//   x = in_proj(x_t)
//   12 x { h, g = LowRankAdaLN(x, cond);  x += g * JointAttention(h)
//          h, g = LowRankAdaLN(x, cond);  x += g * SwiGLU(h) }
//   out = out_proj(RMSNorm(x))
//
// JointAttention attends over the target frames and the projected condition contexts (text,
// speaker, voice, style, preceding audio).  The contexts depend on the conditions only, so
// `set_context` projects them once per utterance and every sampling step reuses them.
//
// The condition encoders (text backbone, speaker / prefix encoders), the Duration Predictor and
// the timestep MLP are not part of this file: the caller passes their outputs.
// Nothing is allocated during `set_context` / `velocity`.
#pragma once
#include <cmath>
#include <map>
#include <string>
#include <vector>
#include "conv.hpp"
#include "core.hpp"
#include "nn.hpp"

namespace irn {

struct DitTensor {
  const float* data = nullptr;
  std::vector<int64_t> shape;
#ifdef __EMSCRIPTEN__
  const int8_t* q8 = nullptr;
  const float* scale = nullptr;
#endif
};
using DitWeights = std::map<std::string, DitTensor>;

#ifdef __EMSCRIPTEN__
// Concatenate projections by pointing at their original tiles in the Wasm heap.
inline PackedConv q8_linear(Arena& ar, const std::vector<const DitTensor*>& parts, int rows, int cols) {
  if (rows <= 0 || rows % 16 || cols <= 0) throw std::runtime_error("bad Q8 dimensions");
  PackedConv pc;
  pc.ic = cols;
  pc.oc = rows * int(parts.size());
  pc.nob = pc.oc / 16;
  pc.nsub = pc.sub[0].K = 1;
  pc.macs_per_t = uint64_t(pc.ic) * pc.oc;
  pc.bias = ar.floats(pc.oc);
  pc.q8 = static_cast<const int8_t**>(ar.raw(pc.nob * sizeof(const int8_t*)));
  float* scales = ar.floats(pc.oc);
  pc.scale = scales;
  int row = 0;
  for (const auto* p : parts) {
    if (!p->q8 || !p->scale) throw std::runtime_error("missing Q8 matrix");
    std::memcpy(scales + row, p->scale, rows * sizeof(float));
    for (int r = 0; r < rows; r += 16) pc.q8[(row + r) / 16] = p->q8 + size_t(r) * cols;
    row += rows;
  }
  return pc;
}
#endif

struct DitOptions {
  int max_frames = 1500;  // longest target in latent frames
  int max_ctx = 1024;     // most context tokens (all conditions together)
  float eps = 1e-5f;      // ModelConfig.norm_eps
};

constexpr int kDitCtx = 5;  // text, speaker, voice, style, prefix (order of JointAttention.project_context)

class Dit {
 public:
  int dim = 0, heads = 0, hd = 0, latent = 0, out_dim = 0, layers = 0, rank = 0, hidden = 0;
  int ctx_dim[kDitCtx] = {};
  DitOptions opt;
  double load_ms = 0;
  uint64_t macs_per_frame = 0;
  // accumulated wall time [ms]: 0 adaln+norm, 1 qkv+gate projections, 2 attention, 3 wo, 4 mlp in, 5 mlp out, 6 rest
  double prof[7] = {};
  int ctx_reused = 0;  // how many conditions the last set_context kept (0..5, in stored order)

  Dit(const DitWeights& w, const DitOptions& o, irn::ThreadPool& pool) : opt(o), pool_(pool) {
    const double t0 = irn::now_ms();
    ex_.pool = &pool;
    scratch_.resize(size_t(pool.threads()));
    for (auto& p : scratch_) p = ar_.floats(irn::kScratchFloats);
    ex_.scratch = scratch_.data();
#if defined(IRN_ACCEL)  // macOS + Accelerate: the dense layers as [oc][ic] rows for cblas_sgemm (accel.hpp)
    irn::accel::PackScope accel_scope(irn::accel::enabled(irn::accel::Part::Dit) ? irn::accel::dense_layout(irn::accel::kDense) : irn::accel::kNeon);
#endif
    build(w);
    ar_.prefault();
    load_ms = irn::now_ms() - t0;
  }

  size_t arena_bytes() const { return ar_.bytes(); }
  int ctx_tokens() const { return nctx_; }

  // states[c]: [n[c]][ctx_dim[c]] valid tokens only (tokens whose mask is False are left out).
  // prefix_pos: [n[4]] frame position of each prefix patch; target_start: position of frame 0.
  void set_context(const float* const states[kDitCtx], const int n[kDitCtx], const float* prefix_pos,
                   float target_start) {
    int total = 0;
    for (int c = 0; c < kDitCtx; ++c) {
      if (n[c] < 0) throw std::runtime_error("set_context: negative token count");
      total += n[c];
    }
    if (total > opt.max_ctx) throw std::runtime_error("set_context: too many context tokens");
    irn::ScopedDenormalsOff dn;
    // Stored order: the conditions that rarely change between utterances first, the text last.
    // A condition whose tokens are the same as last time, and all those stored before it, keep
    // their keys and values.
    static constexpr int order[kDitCtx] = {1, 2, 3, 4, 0};
    int first = 0, off0 = 0;
    for (; first < kDitCtx; ++first) {
      const int c = order[first];
      const Seen& sn = seen_[c];
      const size_t bytes = sizeof(float) * size_t(n[c]) * size_t(ctx_dim[c]);
      const bool same = sn.n == n[c] && (n[c] == 0 || std::memcmp(sn.state, states[c], bytes) == 0) &&
                        (c != kDitCtx - 1 || n[c] == 0 ||
                         std::memcmp(sn.pos, prefix_pos, sizeof(float) * size_t(n[c])) == 0);
      if (!same) break;
      off0 += n[c];
    }
    ctx_reused = first;
    for (int i = first; i < kDitCtx; ++i) {
      const int c = order[i];
      Seen& sn = seen_[c];
      sn.n = -1;  // invalid while it is being rewritten
      if (n[c]) std::memcpy(sn.state, states[c], sizeof(float) * size_t(n[c]) * size_t(ctx_dim[c]));
      if (c == kDitCtx - 1 && n[c]) {
        std::memcpy(sn.pos, prefix_pos, sizeof(float) * size_t(n[c]));
        fill_rot(ctx_cos_, ctx_sin_, prefix_pos, n[c]);
      }
    }
    for (int b = 0; b < layers; ++b) {
      Block& bl = bl_[size_t(b)];
      int off = off0;
      for (int i = first; i < kDitCtx; ++i) {
        const int c = order[i];
        if (n[c] == 0) continue;
        irn::ConvIO io;
        io.src = states[c];
        io.src_C = ctx_dim[c];
        io.dst = T2_;
        io.dst_C = 2 * dim;
        io.T = n[c];
        irn::conv_run(ex_, bl.ctx[c], io);
        const bool rot = c == kDitCtx - 1;
        for (int t = 0; t < n[c]; ++t) {
          const float* r = T2_ + size_t(t) * 2 * dim;
          for (int h = 0; h < heads; ++h) {
            float kd[kMaxHd];
            norm_head(kd, r + h * hd, bl.k_norm + h * hd);
            if (rot && h < heads / 2) rotate(kd, ctx_cos_ + size_t(t) * (hd / 2), ctx_sin_ + size_t(t) * (hd / 2));
            put_key(bl.ck + size_t(h) * cblk_ * hd * kKB, off + t, kd);
            std::memcpy(bl.cv + (size_t(h) * opt.max_ctx + off + t) * hd, r + dim + h * hd, sizeof(float) * size_t(hd));
          }
        }
        off += n[c];
      }
    }
    for (int i = first; i < kDitCtx; ++i) seen_[order[i]].n = n[order[i]];
    nctx_ = total;
    if (!have_ctx_ || target_start_ != target_start) rot_S_ = 0;
    target_start_ = target_start;
    have_ctx_ = true;
  }

  // x: [S][latent], cond: [3 * dim] (output of the timestep MLP), out: [S][out_dim].
  void velocity(const float* x, int S, const float* cond, float* out) {
    if (!have_ctx_) throw std::runtime_error("velocity: set_context was not called");
    if (S < 1 || S > opt.max_frames) throw std::runtime_error("velocity: frame count out of range");
    irn::ScopedDenormalsOff dn;
    if (rot_S_ < S) {
      for (int t = rot_S_; t < S; ++t) pos_[t] = target_start_ + float(t);
      fill_rot(rot_cos_ + size_t(rot_S_) * (hd / 2), rot_sin_ + size_t(rot_S_) * (hd / 2), pos_ + rot_S_, S - rot_S_);
      rot_S_ = S;
    }
    double t0 = irn::now_ms();
    auto lap = [&](int i) {
      const double t1 = irn::now_ms();
      prof[i] += t1 - t0;
      t0 = t1;
    };
    const float* mod = modulation(cond);
    lap(0);
    run(in_proj_, x, latent, X_, dim, S);
    lap(6);
    for (int b = 0; b < layers; ++b) {
      Block& bl = bl_[size_t(b)];
      use_mod(mod + size_t(2 * b) * 3 * dim);
      modulate(S);
      lap(0);
      run(bl.qkvg, H_, dim, Q4_, 4 * dim, S);
      lap(1);
      split_heads(bl, S);
      attention(bl, S);
      lap(2);
      run(bl.wo, Y_, dim, O_, dim, S);
      residual(S);
      lap(3);
      use_mod(mod + size_t(2 * b + 1) * 3 * dim);
      modulate(S);
      lap(0);
      run(bl.w13, H_, dim, M_, 2 * hidden, S);
      swiglu(S);
      lap(4);
      run(bl.w2, U_, hidden, O_, dim, S);
      residual(S);
      lap(5);
    }
    // out_norm (RMSNorm with a learned scale) + out_proj
    const int D = dim;
    const float eps = opt.eps;
    irn::par_range(pool_, S, 16, [&](int lo, int hi) {
      for (int t = lo; t < hi; ++t) {
        const float* r = X_ + size_t(t) * D;
        float* h = H_ + size_t(t) * D;
        const __m256 f = _mm256_set1_ps(1.0f / std::sqrt(sumsq(r, D) / float(D) + eps));
        for (int c = 0; c < D; c += 8)
          _mm256_store_ps(h + c, _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(r + c), f), _mm256_load_ps(out_norm_ + c)));
      }
    });
    run(out_proj_, H_, dim, OUT_, out_pad_, S);
    for (int t = 0; t < S; ++t)
      std::memcpy(out + size_t(t) * out_dim, OUT_ + size_t(t) * out_pad_, sizeof(float) * size_t(out_dim));
    lap(6);
  }

 private:
  struct AdaLN {
    const float *down[3] = {}, *up[3] = {}, *bias[3] = {};  // shift, scale, gate
  };
  struct Block {
    irn::PackedConv qkvg, wo, w13, w2, ctx[kDitCtx];
    const float *q_norm = nullptr, *k_norm = nullptr;
    AdaLN att, mlp;
    float *ck = nullptr, *cv = nullptr;  // context keys / values [heads][max_ctx][hd]
  };

  // ---- weights ----
  static const DitTensor& tensor(const DitWeights& w, const std::string& name, std::vector<int64_t> shape = {}) {
    auto it = w.find(name);
    if (it == w.end()) throw std::runtime_error("missing tensor: " + name);
    if (!shape.empty() && it->second.shape != shape) throw std::runtime_error("unexpected shape: " + name);
    return it->second;
  }
  const float* copy(const DitWeights& w, const std::string& name, std::vector<int64_t> shape) {
    const DitTensor& t = tensor(w, name, shape);
    size_t n = 1;
    for (int64_t d : shape) n *= size_t(d);
    float* p = ar_.floats((n + 15) / 16 * 16);
    std::memcpy(p, t.data, n * sizeof(float));
    return p;
  }
  // Several nn.Linear (no bias) with the same input, stacked into one packed convolution.
  irn::PackedConv linear(const DitWeights& w, const std::vector<std::string>& names, int oc_each, int ic,
                          const float* bias = nullptr) {
    const int oc = oc_each * int(names.size());
#ifdef __EMSCRIPTEN__
    if (!bias && tensor(w, names.front()).q8) {
      std::vector<const DitTensor*> parts;
      for (const auto& name : names) parts.push_back(&tensor(w, name, {oc_each, ic}));
      macs_ += uint64_t(oc) * ic;
      return q8_linear(ar_, parts, oc_each, ic);
    }
#endif
    const int ocp = (oc + 15) / 16 * 16;
    std::vector<float> cat(size_t(ocp) * size_t(ic), 0.0f);
    for (size_t i = 0; i < names.size(); ++i) {
      const DitTensor& t = tensor(w, names[i], {oc_each, ic});
      std::memcpy(cat.data() + i * size_t(oc_each) * size_t(ic), t.data, sizeof(float) * size_t(oc_each) * size_t(ic));
    }
    std::vector<float> b(size_t(ocp), 0.0f);
    if (bias) std::memcpy(b.data(), bias, sizeof(float) * size_t(oc));
    macs_ += uint64_t(oc) * uint64_t(ic);
    return irn::pack_conv(ar_, cat.data(), b.data(), nullptr, ocp, ic, 1, 1, 1, 0, false);
  }
  AdaLN adaln_weights(const DitWeights& w, const std::string& p) {
    AdaLN a;
    static const char* const part[3] = {"shift", "scale", "gate"};
    for (int i = 0; i < 3; ++i) {
      a.down[i] = copy(w, p + part[i] + "_down.weight", {rank, dim});
      a.up[i] = copy(w, p + part[i] + "_up.weight", {dim, rank});
      a.bias[i] = copy(w, p + part[i] + "_up.bias", {dim});
    }
    return a;
  }

  void build(const DitWeights& w) {
    const DitTensor& ip = tensor(w, "in_proj.weight");
    const DitTensor& qn = tensor(w, "blocks.0.attention.q_norm.weight");
    if (ip.shape.size() != 2 || qn.shape.size() != 2) throw std::runtime_error("unexpected DiT layout");
    dim = int(ip.shape[0]);
    latent = int(ip.shape[1]);
    heads = int(qn.shape[0]);
    hd = int(qn.shape[1]);
    out_dim = int(tensor(w, "out_proj.weight").shape[0]);
    hidden = int(tensor(w, "blocks.0.mlp.w1.weight").shape[0]);
    rank = int(tensor(w, "blocks.0.attention_adaln.shift_down.weight").shape[0]);
    if (heads * hd != dim || dim % 16 || hidden % 16 || rank % 16 || hd % 16 || heads % 2)
      throw std::runtime_error("unsupported DiT dimensions");
    while (w.count("blocks." + std::to_string(layers) + ".mlp.w1.weight")) ++layers;
    static const char* const cname[kDitCtx] = {"text", "speaker", "voice", "style", "latent"};
    for (int c = 0; c < kDitCtx; ++c)
      ctx_dim[c] = int(tensor(w, std::string("blocks.0.attention.wk_") + cname[c] + ".weight").shape[1]);

    in_proj_ = linear(w, {"in_proj.weight"}, dim, latent, tensor(w, "in_proj.bias", {dim}).data);
    out_pad_ = (out_dim + 15) / 16 * 16;
    out_proj_ = linear(w, {"out_proj.weight"}, out_dim, dim, tensor(w, "out_proj.bias", {out_dim}).data);
    out_norm_ = copy(w, "out_norm.weight", {dim});
    macs_ = 0;
    if (hd > kMaxHd || rank > kMaxRank) throw std::runtime_error("unsupported DiT dimensions");
    sblk_ = (opt.max_frames + kKB - 1) / kKB;
    cblk_ = (opt.max_ctx + kKB - 1) / kKB;
    bl_.resize(size_t(layers));
    for (int b = 0; b < layers; ++b) {
      Block& bl = bl_[size_t(b)];
      const std::string p = "blocks." + std::to_string(b) + ".";
      const std::string a = p + "attention.";
      bl.qkvg = linear(w, {a + "wq.weight", a + "wk.weight", a + "wv.weight", a + "gate.weight"}, dim, dim);
      bl.wo = linear(w, {a + "wo.weight"}, dim, dim);
      bl.w13 = linear(w, {p + "mlp.w1.weight", p + "mlp.w3.weight"}, hidden, dim);
      bl.w2 = linear(w, {p + "mlp.w2.weight"}, dim, hidden);
      bl.q_norm = copy(w, a + "q_norm.weight", {heads, hd});
      bl.k_norm = copy(w, a + "k_norm.weight", {heads, hd});
      bl.att = adaln_weights(w, p + "attention_adaln.");
      bl.mlp = adaln_weights(w, p + "mlp_adaln.");
    }
    macs_per_frame = macs_;
    for (int b = 0; b < layers; ++b) {
      Block& bl = bl_[size_t(b)];
      const std::string a = "blocks." + std::to_string(b) + ".attention.";
      for (int c = 0; c < kDitCtx; ++c)
        bl.ctx[c] = linear(w, {a + "wk_" + cname[c] + ".weight", a + "wv_" + cname[c] + ".weight"}, dim, ctx_dim[c]);
      bl.ck = ar_.floats(size_t(heads) * size_t(cblk_) * size_t(hd) * kKB);
      bl.cv = ar_.floats(size_t(heads) * size_t(opt.max_ctx) * size_t(hd));
    }
    const size_t S = size_t(opt.max_frames), D = size_t(dim);
    X_ = ar_.floats(S * D);
    H_ = ar_.floats(S * D);
    Y_ = ar_.floats(S * D);
    O_ = ar_.floats(S * D);
    Q4_ = ar_.floats(S * 4 * D);
    M_ = ar_.floats(S * 2 * size_t(hidden));
    U_ = ar_.floats(S * size_t(hidden));
    OUT_ = ar_.floats(S * size_t(out_pad_));
    T2_ = ar_.floats(size_t(opt.max_ctx) * 2 * D);
    qh_ = ar_.floats(size_t(heads) * S * size_t(hd));
    kh_ = ar_.floats(size_t(heads) * size_t(sblk_) * size_t(hd) * kKB);
    vh_ = ar_.floats(size_t(heads) * S * size_t(hd));
    rot_cos_ = ar_.floats(S * size_t(hd / 2));
    rot_sin_ = ar_.floats(S * size_t(hd / 2));
    ctx_cos_ = ar_.floats(size_t(opt.max_ctx) * size_t(hd / 2));
    ctx_sin_ = ar_.floats(size_t(opt.max_ctx) * size_t(hd / 2));
    pos_ = ar_.floats(S);
    for (int c = 0; c < kDitCtx; ++c) {
      seen_[c].state = ar_.floats(size_t(opt.max_ctx) * size_t(ctx_dim[c]));
      seen_[c].pos = ar_.floats(size_t(opt.max_ctx));
    }
    silu_ = ar_.floats(3 * D);
    for (auto& m : mod_) {
      m.cond = ar_.floats(3 * D);
      m.buf = ar_.floats(size_t(layers) * 2 * 3 * D);
    }
    score_.resize(size_t(pool_.threads()));
    for (auto& p : score_) p = ar_.floats(S + size_t(opt.max_ctx) + 2 * kKB + 16);
    inv_ = ar_.floats(size_t(hd / 2));
    for (int i = 0; i < hd / 2; ++i) inv_[i] = std::pow(10000.0f, -float(2 * i) / float(hd));
  }

  // ---- small pieces ----
  void run(const irn::PackedConv& pc, const float* src, int src_C, float* dst, int dst_C, int T) {
    irn::ConvIO io;
    io.src = src;
    io.src_C = src_C;
    io.dst = dst;
    io.dst_C = dst_C;
    io.T = T;
    irn::conv_run(ex_, pc, io);
  }
  static float sumsq(const float* r, int n) {  // n multiple of 16
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int c = 0; c < n; c += 16) {
      const __m256 a = _mm256_loadu_ps(r + c), b = _mm256_loadu_ps(r + c + 8);
      s0 = _mm256_fmadd_ps(a, a, s0);
      s1 = _mm256_fmadd_ps(b, b, s1);
    }
    return irn::simd::hsum(_mm256_add_ps(s0, s1));
  }
  // RMSNorm over one head with its learned scale
  void norm_head(float* dst, const float* src, const float* weight) const {
    const __m256 f = _mm256_set1_ps(1.0f / std::sqrt(sumsq(src, hd) / float(hd) + opt.eps));
    for (int c = 0; c < hd; c += 8)
      _mm256_storeu_ps(dst + c, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(src + c), f), _mm256_loadu_ps(weight + c)));
  }
  // (a, b) pairs -> (a cos - b sin, a sin + b cos)
  void rotate(float* v, const float* cs, const float* sn) const {
    for (int i = 0; i < hd / 2; ++i) {
      const float a = v[2 * i], b = v[2 * i + 1];
      v[2 * i] = a * cs[i] - b * sn[i];
      v[2 * i + 1] = a * sn[i] + b * cs[i];
    }
  }
  void fill_rot(float* cs, float* sn, const float* pos, int n) const {
    for (int t = 0; t < n; ++t)
      for (int i = 0; i < hd / 2; ++i) {
        const float ang = pos[t] * inv_[i];
        cs[size_t(t) * (hd / 2) + i] = std::cos(ang);
        sn[size_t(t) * (hd / 2) + i] = std::sin(ang);
      }
  }

  // LowRankAdaLN of every block for one timestep condition: [layers][attention, mlp][shift | 1 + scale |
  // tanh(gate)][dim].  Samplers use the same few timesteps for every utterance, so the result is kept.
  const float* modulation(const float* cond) {
    const int D = dim;
    for (auto& m : mod_)
      if (m.valid && std::memcmp(m.cond, cond, sizeof(float) * 3 * size_t(D)) == 0) return m.buf;
    Mod& m = mod_[size_t(mod_next_)];
    mod_next_ = (mod_next_ + 1) % int(mod_.size());
    m.valid = false;
    std::memcpy(m.cond, cond, sizeof(float) * 3 * size_t(D));
    for (int i = 0; i < 3 * D; i += 8) {
      const __m256 c = _mm256_loadu_ps(cond + i);
      _mm256_store_ps(silu_ + i, _mm256_mul_ps(c, irn::simd::sigmoid(c)));
    }
    pool_.parallel(layers * 2 * 3, [&](int task, int) {
      const int p = task % 3, which = task / 3;
      const Block& bl = bl_[size_t(which / 2)];
      const AdaLN& a = which % 2 ? bl.mlp : bl.att;
      float* dst = m.buf + (size_t(which) * 3 + p) * D;
      alignas(32) float tmp[kMaxRank];
      for (int r = 0; r < rank; ++r) tmp[r] = irn::dot16(a.down[p] + size_t(r) * D, silu_ + size_t(p) * D, D);
      for (int d = 0; d < D; ++d)
        dst[d] = irn::dot16(a.up[p] + size_t(d) * rank, tmp, rank) + a.bias[p][d] + cond[size_t(p) * D + d];
      if (p == 1)
        for (int d = 0; d < D; d += 8) _mm256_store_ps(dst + d, _mm256_add_ps(_mm256_load_ps(dst + d), _mm256_set1_ps(1.0f)));
      if (p == 2)
        for (int d = 0; d < D; d += 8) _mm256_store_ps(dst + d, irn::simd::tanh(_mm256_load_ps(dst + d)));
    });
    m.valid = true;
    return m.buf;
  }
  void use_mod(const float* p) {
    shift_ = p;
    scale1_ = p + dim;
    gate_ = p + 2 * dim;
  }
  // key t of one head -> transposed blocks [t / kKB][hd][kKB]
  void put_key(float* base, int t, const float* k) const {
    float* blk = base + size_t(t / kKB) * hd * kKB + (t % kKB);
    for (int d = 0; d < hd; ++d) blk[size_t(d) * kKB] = k[d];
  }
  // H = X * rsqrt(mean(X^2) + eps) * (1 + scale) + shift
  void modulate(int S) {
    const int D = dim;
    const float eps = opt.eps;
    irn::par_range(pool_, S, 16, [&](int lo, int hi) {
      for (int t = lo; t < hi; ++t) {
        const float* r = X_ + size_t(t) * D;
        float* h = H_ + size_t(t) * D;
        const __m256 f = _mm256_set1_ps(1.0f / std::sqrt(sumsq(r, D) / float(D) + eps));
        for (int c = 0; c < D; c += 8)
          _mm256_store_ps(h + c, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_load_ps(r + c), f), _mm256_load_ps(scale1_ + c),
                                                 _mm256_load_ps(shift_ + c)));
      }
    });
  }
  // X += gate * O
  void residual(int S) {
    const int D = dim;
    irn::par_range(pool_, S, 32, [&](int lo, int hi) {
      for (int t = lo; t < hi; ++t) {
        float* r = X_ + size_t(t) * D;
        const float* o = O_ + size_t(t) * D;
        for (int c = 0; c < D; c += 8)
          _mm256_store_ps(r + c, _mm256_fmadd_ps(_mm256_load_ps(gate_ + c), _mm256_load_ps(o + c), _mm256_load_ps(r + c)));
      }
    });
  }
  // U = silu(w1 h) * (w3 h)
  void swiglu(int S) {
    const int Hd = hidden;
    irn::par_range(pool_, S, 8, [&](int lo, int hi) {
      for (int t = lo; t < hi; ++t) {
        const float* m = M_ + size_t(t) * 2 * Hd;
        float* u = U_ + size_t(t) * Hd;
        for (int c = 0; c < Hd; c += 8) {
          const __m256 a = _mm256_load_ps(m + c);
          _mm256_store_ps(u + c, _mm256_mul_ps(_mm256_mul_ps(a, irn::simd::sigmoid(a)), _mm256_load_ps(m + Hd + c)));
        }
      }
    });
  }
  // Q4 rows [q | k | v | gate] -> head-major q (normalised, rotated), k (same), v; gate -> sigmoid in place
  void split_heads(const Block& bl, int S) {
    const int D = dim, half = hd / 2, mf = opt.max_frames;
    irn::par_range(pool_, S, 8, [&](int lo, int hi) {
      for (int t = lo; t < hi; ++t) {
        float* r = Q4_ + size_t(t) * 4 * D;
        const float* cs = rot_cos_ + size_t(t) * half;
        const float* sn = rot_sin_ + size_t(t) * half;
        for (int h = 0; h < heads; ++h) {
          float* q = qh_ + (size_t(h) * mf + t) * hd;
          float k[kMaxHd];
          norm_head(q, r + h * hd, bl.q_norm + h * hd);
          norm_head(k, r + D + h * hd, bl.k_norm + h * hd);
          if (h < heads / 2) {
            rotate(q, cs, sn);
            rotate(k, cs, sn);
          }
          put_key(kh_ + size_t(h) * sblk_ * hd * kKB, t, k);
          std::memcpy(vh_ + (size_t(h) * mf + t) * hd, r + 2 * D + h * hd, sizeof(float) * size_t(hd));
        }
        float* g = r + 3 * D;
        for (int c = 0; c < D; c += 8) _mm256_store_ps(g + c, irn::simd::sigmoid(_mm256_load_ps(g + c)));
      }
    });
  }
  // scores of one query against n keys stored as transposed blocks; writes n rounded up to kKB
  IRN_INLINE void scores(const float* q, const float* kt, int n, float scale, float* dst) const {
    const __m256 vs = _mm256_set1_ps(scale);
    for (int b = 0; b < n; b += kKB, kt += size_t(hd) * kKB) {
      __m256 a[kKB / 8];
      for (int i = 0; i < kKB / 8; ++i) a[i] = _mm256_setzero_ps();
      for (int d = 0; d < hd; ++d) {
        const __m256 qd = _mm256_set1_ps(q[d]);
        const float* k = kt + size_t(d) * kKB;
        for (int i = 0; i < kKB / 8; ++i) a[i] = _mm256_fmadd_ps(qd, _mm256_loadu_ps(k + 8 * i), a[i]);
      }
      for (int i = 0; i < kKB / 8; ++i) _mm256_storeu_ps(dst + b + 8 * i, _mm256_mul_ps(a[i], vs));
    }
  }
  // Y[t][h] = softmax(q . K / sqrt(hd)) V  over the target frames and the contexts, times the gate
  void attention(const Block& bl, int S) {
    const int D = dim, mf = opt.max_frames, mc = opt.max_ctx, nc = nctx_, nk = S + nc;
    const int split = (S + 47) / 48;
    const float scale = 1.0f / std::sqrt(float(hd));
    pool_.parallel(heads * split, [&](int task, int tid) {
      const int h = task / split, sp = task % split;
      const int lo = int(int64_t(S) * sp / split), hi = int(int64_t(S) * (sp + 1) / split);
      float* sc = score_[size_t(tid)];
      const float* ks = kh_ + size_t(h) * sblk_ * hd * kKB;
      const float* vs = vh_ + size_t(h) * mf * hd;
      const float* kc = bl.ck + size_t(h) * cblk_ * hd * kKB;
      const float* vc = bl.cv + size_t(h) * mc * hd;
      for (int t = lo; t < hi; ++t) {
        const float* q = qh_ + (size_t(h) * mf + t) * hd;
        scores(q, ks, S, scale, sc);
        scores(q, kc, nc, scale, sc + S);
        for (int j = nk; j < nk + 8; ++j) sc[j] = -1e30f;
        __m256 vmax = _mm256_set1_ps(-1e30f);
        for (int j = 0; j < nk; j += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(sc + j));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const __m256 vmx = _mm256_set1_ps(_mm_cvtss_f32(m4));
        __m256 sum = _mm256_setzero_ps();
        for (int j = 0; j < nk; j += 8) {
          const __m256 e = irn::simd::exp(_mm256_sub_ps(_mm256_loadu_ps(sc + j), vmx));
          _mm256_storeu_ps(sc + j, e);
          sum = _mm256_add_ps(sum, e);
        }
        const float inv = 1.0f / irn::simd::hsum(sum);
        __m256 acc[kMaxHd / 8];
        for (int c = 0; c < hd / 8; ++c) acc[c] = _mm256_setzero_ps();
        for (int j = 0; j < nk; ++j) {
          const float* v = j < S ? vs + size_t(j) * hd : vc + size_t(j - S) * hd;
          const __m256 p = _mm256_set1_ps(sc[j]);
          for (int c = 0; c < hd / 8; ++c) acc[c] = _mm256_fmadd_ps(p, _mm256_loadu_ps(v + 8 * c), acc[c]);
        }
        float* y = Y_ + size_t(t) * D + h * hd;
        const float* g = Q4_ + size_t(t) * 4 * D + 3 * D + h * hd;
        const __m256 vi = _mm256_set1_ps(inv);
        for (int c = 0; c < hd / 8; ++c)
          _mm256_storeu_ps(y + 8 * c, _mm256_mul_ps(_mm256_mul_ps(acc[c], vi), _mm256_loadu_ps(g + 8 * c)));
      }
    });
  }

  static constexpr int kKB = 64;       // keys per transposed block
  static constexpr int kMaxHd = 128;   // largest head dimension
  static constexpr int kMaxRank = 512; // largest AdaLN rank
  struct Seen {  // the tokens of one condition as of the last set_context
    float *state = nullptr, *pos = nullptr;
    int n = -1;
  };
  Seen seen_[kDitCtx];
  struct Mod {
    float *cond = nullptr, *buf = nullptr;
    bool valid = false;
  };
  std::vector<Mod> mod_ = std::vector<Mod>(8);
  int mod_next_ = 0, sblk_ = 0, cblk_ = 0;
  const float *shift_ = nullptr, *scale1_ = nullptr, *gate_ = nullptr;
  irn::ThreadPool& pool_;
  irn::Arena ar_{size_t(8) << 30, std::getenv("IRN_NO_HUGEPAGE") == nullptr};
  irn::Exec ex_;
  std::vector<float*> scratch_, score_;
  irn::PackedConv in_proj_, out_proj_;
  const float* out_norm_ = nullptr;
  int out_pad_ = 0;
  uint64_t macs_ = 0;
  std::vector<Block> bl_;
  float *X_ = nullptr, *H_ = nullptr, *Y_ = nullptr, *O_ = nullptr, *Q4_ = nullptr, *M_ = nullptr, *U_ = nullptr;
  float *OUT_ = nullptr, *T2_ = nullptr, *qh_ = nullptr, *kh_ = nullptr, *vh_ = nullptr;
  float *rot_cos_ = nullptr, *rot_sin_ = nullptr, *ctx_cos_ = nullptr, *ctx_sin_ = nullptr, *pos_ = nullptr;
  float *silu_ = nullptr, *inv_ = nullptr;
  int nctx_ = 0, rot_S_ = 0;
  float target_start_ = 0;
  bool have_ctx_ = false;
};

}  // namespace irn
