// irodori: ModernBERT, the text / caption backbone of Irodori-TTS.
// Clean-room implementation of `ModernBertModel` for one sequence without padding, from the
// LayerNorm that follows the token embedding to `final_norm`:
//
//   x = LayerNorm(embedding rows)
//   L x { h = LayerNorm(x)  (identity in a layer without attn_norm, i.e. layer 0)
//         q, k, v = Wqkv h;  RoPE on q, k;  x += Wo softmax(q k^T / sqrt(hd)) v
//         a, g = Wi LayerNorm(x);  x += Wo (GELU(a) * g) }
//   out = LayerNorm(x)
//
// Every `global_every`-th layer attends over the whole sequence; the others only over
// |i - j| <= local_window.  RoPE is the "first half / second half" form (rotate_half) and its
// theta differs between the two kinds of layer.  No tensor has a bias.
//
// The token embedding table stays with the caller (it is large and only a few rows are used):
// `encode` takes the embedding rows.  Nothing is allocated during `encode`.
#pragma once
#include <cmath>
#include <string>
#include <vector>
#include "conv.hpp"
#include "core.hpp"
#include "nn.hpp"
#include "dit.hpp"
#include "linear.hpp"

namespace irn {

struct BertOptions {
  int max_tokens = 1024;
  int heads = 12;                // num_attention_heads
  int global_every = 3;          // global_attn_every_n_layers
  int local_window = 64;         // local_attention / 2
  float theta_global = 160000;   // rope_theta of the global layers
  float theta_local = 10000;     // rope_theta of the local layers
  float eps = 1e-5f;             // norm_eps
};

constexpr int kBertProf = 7;

class Bert {
 public:
  int dim = 0, heads = 0, hd = 0, inter = 0, layers = 0;
  BertOptions opt;
  double load_ms = 0;
  // accumulated wall time [ms]: 0 LayerNorm, 1 Wqkv, 2 RoPE + attention, 3 attention Wo, 4 Wi, 5 GELU * gate, 6 MLP Wo
  double prof[kBertProf] = {};

  // Tensor names are those of the backbone's state_dict ("embeddings.norm.weight",
  // "layers.0.attn.Wqkv.weight", ..., "final_norm.weight").  The data is copied.
  Bert(const DitWeights& w, const BertOptions& o, irn::ThreadPool& pool) : opt(o), pool_(pool) {
    const double t0 = irn::now_ms();
    ex_.pool = &pool;
    scratch_.resize(size_t(pool.threads()));
    for (auto& p : scratch_) p = ar_.floats(irn::kScratchFloats);
    ex_.scratch = scratch_.data();
    // Partial sums over 128 input channels at a time: one pass then covers 66 rows, so a short
    // text reads each weight slice once (measured 5 - 14% faster than the default 256 at 56 tokens).
    ex_.ic_chunk = 128;
#if defined(IRN_ACCEL)  // macOS + Accelerate: the dense layers as [oc][ic] rows for cblas_sgemm (accel.hpp)
    irn::accel::PackScope accel_scope(irn::accel::enabled(irn::accel::Part::Text) ? irn::accel::dense_layout(irn::accel::kDense) : irn::accel::kNeon);
#endif
    build(w);
    ar_.prefault();
    load_ms = irn::now_ms() - t0;
  }

  size_t arena_bytes() const { return ar_.bytes(); }

  // emb: [S][dim] rows of the token embedding table (any alignment), out: [S][dim].
  void encode(const float* emb, int S, float* out) {
    if (S < 1 || S > opt.max_tokens) throw std::runtime_error("encode: token count out of range");
    irn::ScopedDenormalsOff dn;
    double t0 = irn::now_ms();
    auto lap = [&](int i) {
      const double t1 = irn::now_ms();
      prof[i] += t1 - t0;
      t0 = t1;
    };
    norm(emb, X_, emb_norm_, S);
    lap(0);
    for (int l = 0; l < layers; ++l) {
      const Layer& ly = ly_[size_t(l)];
      const bool global = l % opt.global_every == 0;
      const float* h = X_;
      if (ly.attn_norm) {
        norm(X_, H_, ly.attn_norm, S);
        h = H_;
      }
      lap(0);
      run(ly.qkv, h, dim, QKV_, 3 * dim, S, nullptr);
      lap(1);
      split_heads(global, S);
      attention(global, S);
      lap(2);
      run(ly.wo, Y_, dim, X_, dim, S, X_);
      lap(3);
      norm(X_, H_, ly.mlp_norm, S);
      lap(0);
      run(ly.wi, H_, dim, M_, 2 * inter, S, nullptr);
      lap(4);
      gelu_gate(S);
      lap(5);
      run(ly.mlp_wo, U_, inter, X_, dim, S, X_);
      lap(6);
    }
    norm(X_, out, final_norm_, S);
    lap(0);
  }

 private:
  struct Layer {
    irn::PackedConv qkv, wo, wi, mlp_wo;
    const float *attn_norm = nullptr, *mlp_norm = nullptr;
  };

  // ---- weights ----
  static const DitTensor* tensor(const DitWeights& w, const std::string& name, const std::vector<int64_t>& shape = {}) {
    auto it = w.find(name);
    if (it == w.end()) throw std::runtime_error("missing tensor: " + name);
    if (!shape.empty() && it->second.shape != shape) throw std::runtime_error("unexpected shape: " + name);
    return &it->second;
  }
  const float* copy(const DitWeights& w, const std::string& name, std::vector<int64_t> shape) {
    const DitTensor* t = tensor(w, name, shape);
    size_t n = 1;
    for (int64_t d : shape) n *= size_t(d);
    float* p = ar_.floats((n + 15) / 16 * 16);
    std::memcpy(p, t->data, n * sizeof(float));
    return p;
  }
  // nn.Linear without bias
  irn::PackedConv linear(const DitWeights& w, const std::string& name, int oc, int ic) {
    const auto* t = tensor(w, name, {oc, ic});
#ifdef __EMSCRIPTEN__
    if (t->q8) return q8_linear(ar_, {t}, oc, ic);
#endif
    return pack_linear(ar_, pool_, t->data, nullptr, oc, ic);
  }

  void build(const DitWeights& w) {
    for (const auto& kv : w)
      if (kv.first.size() >= 5 && kv.first.compare(kv.first.size() - 5, 5, ".bias") == 0)
        throw std::runtime_error("ModernBERT with biases is not supported: " + kv.first);
    const DitTensor* en = tensor(w, "embeddings.norm.weight");
    const DitTensor* wi = tensor(w, "layers.0.mlp.Wi.weight");
    if (en->shape.size() != 1 || wi->shape.size() != 2) throw std::runtime_error("unexpected ModernBERT layout");
    dim = int(en->shape[0]);
    inter = int(wi->shape[0] / 2);
    heads = opt.heads;
    if (heads < 1 || dim % heads) throw std::runtime_error("unsupported ModernBERT dimensions");
    hd = dim / heads;
    if (dim % 16 || inter % 16 || hd % 16 || hd > kMaxHd) throw std::runtime_error("unsupported ModernBERT dimensions");
    if (opt.max_tokens < 1 || opt.global_every < 1 || opt.local_window < 0)
      throw std::runtime_error("bad ModernBERT options");
    while (w.count("layers." + std::to_string(layers) + ".mlp.Wi.weight")) ++layers;

    emb_norm_ = copy(w, "embeddings.norm.weight", {dim});
    final_norm_ = copy(w, "final_norm.weight", {dim});
    ly_.resize(size_t(layers));
    for (int l = 0; l < layers; ++l) {
      Layer& ly = ly_[size_t(l)];
      const std::string p = "layers." + std::to_string(l) + ".";
      if (w.count(p + "attn_norm.weight")) ly.attn_norm = copy(w, p + "attn_norm.weight", {dim});
      ly.mlp_norm = copy(w, p + "mlp_norm.weight", {dim});
      ly.qkv = linear(w, p + "attn.Wqkv.weight", 3 * dim, dim);
      ly.wo = linear(w, p + "attn.Wo.weight", dim, dim);
      ly.wi = linear(w, p + "mlp.Wi.weight", 2 * inter, dim);
      ly.mlp_wo = linear(w, p + "mlp.Wo.weight", dim, inter);
    }
    const size_t S = size_t(opt.max_tokens), D = size_t(dim), half = size_t(hd / 2);
    kblk_ = (opt.max_tokens + kKB - 1) / kKB;
    X_ = ar_.floats(S * D);
    H_ = ar_.floats(S * D);
    Y_ = ar_.floats(S * D);
    QKV_ = ar_.floats(S * 3 * D);
    M_ = ar_.floats(S * 2 * size_t(inter));
    U_ = ar_.floats(S * size_t(inter));
    qh_ = ar_.floats(size_t(heads) * S * size_t(hd));
    vh_ = ar_.floats(size_t(heads) * S * size_t(hd));
    kh_ = ar_.floats(size_t(heads) * size_t(kblk_) * size_t(hd) * kKB);
    score_.resize(size_t(pool_.threads()));
    for (auto& p : score_) p = ar_.floats(S + 2 * kKB + 16);
    // RoPE tables [token][hd / 2] in single precision, as transformers computes them
    for (int g = 0; g < 2; ++g) {
      cos_[g] = ar_.floats(S * half);
      sin_[g] = ar_.floats(S * half);
      const float theta = g ? opt.theta_global : opt.theta_local;
      for (size_t i = 0; i < half; ++i) {
        const float inv = 1.0f / std::pow(theta, float(2 * i) / float(hd));
        for (size_t t = 0; t < S; ++t) {
          const float ang = float(t) * inv;
          cos_[g][t * half + i] = std::cos(ang);
          sin_[g][t * half + i] = std::sin(ang);
        }
      }
    }
  }

  // ---- pieces ----
  void run(const irn::PackedConv& pc, const float* src, int src_C, float* dst, int dst_C, int T, const float* add) {
    irn::ConvIO io;
    io.src = src;
    io.src_C = src_C;
    io.dst = dst;
    io.dst_C = dst_C;
    io.add = add;
    io.T = T;
    irn::conv_run(ex_, pc, io);
  }
  // LayerNorm without bias: dst = (src - mean) / sqrt(var + eps) * weight (statistics in double precision)
  void norm(const float* src, float* dst, const float* weight, int S) {
    const int D = dim;
    const double eps = double(opt.eps);
    irn::par_range(pool_, S, 8, [&](int lo, int hi) {
      for (int t = lo; t < hi; ++t) {
        const float* r = src + size_t(t) * D;
        float* o = dst + size_t(t) * D;
        __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
        for (int c = 0; c < D; c += 8) {
          s0 = _mm256_add_pd(s0, _mm256_cvtps_pd(_mm_loadu_ps(r + c)));
          s1 = _mm256_add_pd(s1, _mm256_cvtps_pd(_mm_loadu_ps(r + c + 4)));
        }
        alignas(32) double tmp[4];
        _mm256_store_pd(tmp, _mm256_add_pd(s0, s1));
        const double mean = (tmp[0] + tmp[1] + tmp[2] + tmp[3]) / D;
        const __m256d md = _mm256_set1_pd(mean);
        s0 = _mm256_setzero_pd();
        s1 = _mm256_setzero_pd();
        for (int c = 0; c < D; c += 8) {
          const __m256d d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(r + c)), md);
          const __m256d d1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(r + c + 4)), md);
          s0 = _mm256_fmadd_pd(d0, d0, s0);
          s1 = _mm256_fmadd_pd(d1, d1, s1);
        }
        _mm256_store_pd(tmp, _mm256_add_pd(s0, s1));
        const double var = (tmp[0] + tmp[1] + tmp[2] + tmp[3]) / D;
        const __m256 inv = _mm256_set1_ps(float(1.0 / std::sqrt(var + eps)));
        const __m256 mf = _mm256_set1_ps(float(mean));
        for (int c = 0; c < D; c += 8) {
          const __m256 d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(r + c), mf), inv);
          _mm256_storeu_ps(o + c, _mm256_mul_ps(d, _mm256_load_ps(weight + c)));
        }
      }
    });
  }
  // (a | b) halves -> (a cos - b sin | b cos + a sin)
  IRN_INLINE void rotate(float* dst, const float* src, const float* cs, const float* sn) const {
    const int half = hd / 2;
    for (int i = 0; i < half; i += 8) {
      const __m256 a = _mm256_loadu_ps(src + i), b = _mm256_loadu_ps(src + half + i);
      const __m256 c = _mm256_loadu_ps(cs + i), s = _mm256_loadu_ps(sn + i);
      _mm256_storeu_ps(dst + i, _mm256_fnmadd_ps(b, s, _mm256_mul_ps(a, c)));
      _mm256_storeu_ps(dst + half + i, _mm256_fmadd_ps(a, s, _mm256_mul_ps(b, c)));
    }
  }
  // QKV rows [q | k | v] -> head-major q (rotated), k (rotated, transposed blocks [t / kKB][hd][kKB]), v
  void split_heads(bool global, int S) {
    const int D = dim, half = hd / 2, mt = opt.max_tokens;
    const float* cs0 = cos_[global ? 1 : 0];
    const float* sn0 = sin_[global ? 1 : 0];
    irn::par_range(pool_, S, 8, [&](int lo, int hi) {
      for (int t = lo; t < hi; ++t) {
        const float* r = QKV_ + size_t(t) * 3 * D;
        const float* cs = cs0 + size_t(t) * half;
        const float* sn = sn0 + size_t(t) * half;
        for (int h = 0; h < heads; ++h) {
          float k[kMaxHd];
          rotate(qh_ + (size_t(h) * mt + t) * hd, r + h * hd, cs, sn);
          rotate(k, r + D + h * hd, cs, sn);
          float* blk = kh_ + (size_t(h) * kblk_ + size_t(t / kKB)) * hd * kKB + (t % kKB);
          for (int d = 0; d < hd; ++d) blk[size_t(d) * kKB] = k[d];
          std::memcpy(vh_ + (size_t(h) * mt + t) * hd, r + 2 * D + h * hd, sizeof(float) * size_t(hd));
        }
      }
    });
  }
  // scores of one query against n keys (n multiple of kKB) stored as transposed blocks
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
  // Y[t][h] = softmax(q . K / sqrt(hd)) V over the keys the layer may see
  void attention(bool global, int S) {
    const int D = dim, mt = opt.max_tokens, win = opt.local_window;
    const int split = (S + 47) / 48;
    const float scale = 1.0f / std::sqrt(float(hd));
    pool_.parallel(heads * split, [&](int task, int tid) {
      const int h = task / split, sp = task % split;
      const int t0 = int(int64_t(S) * sp / split), t1 = int(int64_t(S) * (sp + 1) / split);
      float* sc = score_[size_t(tid)];
      const float* ks = kh_ + size_t(h) * kblk_ * hd * kKB;
      const float* vs = vh_ + size_t(h) * mt * hd;
      for (int t = t0; t < t1; ++t) {
        // keys [lo, hi); the blocks that hold them start at key b0
        const int lo = global || t < win ? 0 : t - win;
        const int hi = global || t + win + 1 > S ? S : t + win + 1;
        const int b0 = lo / kKB * kKB;
        const int n = (hi - b0 + kKB - 1) / kKB * kKB;
        scores(qh_ + (size_t(h) * mt + t) * hd, ks + size_t(b0 / kKB) * hd * kKB, n, scale, sc);
        const int a = lo - b0, b = hi - b0;  // valid range in sc
        const int a8 = a / 8 * 8, b8 = (b + 7) / 8 * 8;
        for (int j = a8; j < a; ++j) sc[j] = -1e30f;
        for (int j = b; j < b8; ++j) sc[j] = -1e30f;
        __m256 vmax = _mm256_set1_ps(-1e30f);
        for (int j = a8; j < b8; j += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(sc + j));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const __m256 vmx = _mm256_set1_ps(_mm_cvtss_f32(m4));
        for (int j = a8; j < b8; j += 8)
          _mm256_storeu_ps(sc + j, irn::simd::exp(_mm256_sub_ps(_mm256_loadu_ps(sc + j), vmx)));
        // masked entries are exactly zero (simd::exp clamps its argument, so it would leave 1e-38)
        for (int j = a8; j < a; ++j) sc[j] = 0.0f;
        for (int j = b; j < b8; ++j) sc[j] = 0.0f;
        __m256 sum = _mm256_setzero_ps();
        for (int j = a8; j < b8; j += 8) sum = _mm256_add_ps(sum, _mm256_loadu_ps(sc + j));
        const float inv = 1.0f / irn::simd::hsum(sum);
        __m256 acc[kMaxHd / 8];
        for (int c = 0; c < hd / 8; ++c) acc[c] = _mm256_setzero_ps();
        const float* v = vs + size_t(lo) * hd;
        for (int j = a; j < b; ++j, v += hd) {
          const __m256 p = _mm256_set1_ps(sc[j]);
          for (int c = 0; c < hd / 8; ++c) acc[c] = _mm256_fmadd_ps(p, _mm256_loadu_ps(v + 8 * c), acc[c]);
        }
        float* y = Y_ + size_t(t) * D + h * hd;
        const __m256 vi = _mm256_set1_ps(inv);
        for (int c = 0; c < hd / 8; ++c) _mm256_storeu_ps(y + 8 * c, _mm256_mul_ps(acc[c], vi));
      }
    });
  }
  // U = GELU(first half of M) * second half of M   (GELU with erf, see irn::simd::gelu)
  void gelu_gate(int S) {
    const int I = inter;
    irn::par_range(pool_, S, 2, [&](int lo, int hi) {
      for (int t = lo; t < hi; ++t) {
        const float* m = M_ + size_t(t) * 2 * I;
        float* u = U_ + size_t(t) * I;
        for (int c = 0; c < I; c += 8)
          _mm256_store_ps(u + c, _mm256_mul_ps(irn::simd::gelu(_mm256_load_ps(m + c)), _mm256_load_ps(m + I + c)));
      }
    });
  }

  static constexpr int kKB = 64;      // keys per transposed block
  static constexpr int kMaxHd = 128;  // largest head dimension
  irn::ThreadPool& pool_;
  irn::Arena ar_{size_t(4) << 30, std::getenv("IRN_NO_HUGEPAGE") == nullptr};
  irn::Exec ex_;
  std::vector<float*> scratch_, score_;
  std::vector<Layer> ly_;
  const float *emb_norm_ = nullptr, *final_norm_ = nullptr;
  int kblk_ = 0;
  float *X_ = nullptr, *H_ = nullptr, *Y_ = nullptr, *QKV_ = nullptr, *M_ = nullptr, *U_ = nullptr;
  float *qh_ = nullptr, *kh_ = nullptr, *vh_ = nullptr;
  float *cos_[2] = {}, *sin_[2] = {};  // 0 local, 1 global
};

}  // namespace irn
