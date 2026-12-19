// irodori: cache-aware 1-D convolution / transposed convolution.
// Clean-room implementation. No third-party code.
//
// Layout
//   activations : channels-last [T][C], rows 64-byte aligned, zero margins (see Seq)
//   weights     : packed [oc/16][tap][ic][16]  (fp32 or fp16), i.e. for one block of 16
//                 output channels the kernel walks the weights strictly sequentially.
// Micro-kernel
//   NT(<=6) time steps x 16 output channels are held in 12 ymm accumulators; for every
//   (tap, input channel) two weight vectors are loaded and NT input scalars are broadcast
//   (12 FMA per 8 loads).  This is the BLIS "6x16" shape applied directly to the
//   convolution without im2col: channels-last input makes the NT scalars addressable as
//   base + j * row_stride.
// Blocking
//   task       = (sub-convolution, 16-channel output block, time block of TB rows)
//   TileOuter  : for tile { for tap { for ic } }   accumulators stay in registers,
//                weights for the block are streamed (good when they fit L1)
//   TapOuter   : for tap { for tile { for ic } }   one tap's weights (ic*64 B) stay in L1,
//                partial sums live in a per-thread L1 scratch [TB][16]
// A transposed convolution is decomposed into `stride` phase sub-convolutions that write
// to interleaved output rows, so it shares the same kernel.
// AArch64 (NEON)
//   The same kernel runs with every ymm replaced by two 128-bit registers (simd.hpp): NT time steps x 16
//   output channels = 4*NT accumulators (NT = 6: 24 accumulators + 4 weight registers + 1 broadcast = 29 of the
//   32 registers).  Two forms of the inner step can be selected (Exec::lane):
//     broadcast (default) : per input channel, NT load-and-duplicate (LD1R) + 4*NT FMA      -- as on x86,
//                           same products in the same order, so the result equals the x86 one bit for bit
//     lane                : per 4 input channels, NT plain loads of 4 inputs and 16*NT FMA-by-element
//                           (FMLA by lane), i.e. no duplicate step; needs NT more registers, so NT <= 5.
//                           Narrow tiles (NT <= 3) then use one accumulator chain instead of 2 or 4, so the
//                           order of the additions (and the last bits of the result) differs from x86.
//   On an Apple M1 all of NT = 3..6 (broadcast) and 4..5 (lane) run within 2 % of each other
//   (the kernel runs at about 90 % of the FMA throughput of the core), so the default stays broadcast, NT = 6.
//   Both are run-time choices; the engine objects take them from the environment when they are created
//   (AArch64 only): IRN_KERNEL=broadcast|lane, IRN_NT=1..6.
#pragma once
#include <algorithm>
#include "core.hpp"

// macOS only: matrix products through Accelerate (accel.hpp).  Compiled only when the build asks for it
// (the build defines IRN_USE_ACCELERATE); every other build is unchanged.
#if defined(IRN_USE_ACCELERATE) && defined(__APPLE__) && defined(IRN_NEON)
#define IRN_ACCEL 1
#endif

namespace irn {

#if defined(IRN_ACCEL)
// Dense layers with fewer rows than this use the NEON dot-product kernel of accel.hpp instead of sgemm
// (IRN_ACCELERATE_SMALL; read once per process).
inline int accel_env_small_rows() {
  static const int v = [] {
    const char* e = std::getenv("IRN_ACCELERATE_SMALL");
    return e ? std::atoi(e) : 32;
  }();
  return v;
}
#endif

#if defined(IRN_NEON)
// Experiment knobs of the AArch64 build (read once per process).  Not compiled on x86.
inline bool neon_env_lane() {
  static const bool v = [] {
    const char* e = std::getenv("IRN_KERNEL");
    return e && std::strcmp(e, "lane") == 0;
  }();
  return v;
}
inline int neon_env_nt() {
  static const int v = [] {
    const char* e = std::getenv("IRN_NT");
    const int n = e ? std::atoi(e) : 6;
    return n >= 1 && n <= 6 ? n : 6;
  }();
  return v;
}
#endif

enum class Post : uint8_t { None, Relu, LRelu, Snake };
enum class Order : uint8_t { Auto, TileOuter, TapOuter };

constexpr int kMaxTB = 384;  // rows per task (partial sums: kMaxTB * 64 B per thread)
constexpr int kWDec = 512 * 16;  // floats of decoded-weight scratch per thread (fp16 slices -> fp32 once)
constexpr size_t kScratchFloats = size_t(kMaxTB) * 16 + kWDec;  // per-thread scratch size

struct Exec {
  ThreadPool* pool = nullptr;
  float** scratch = nullptr;  // [threads] -> kScratchFloats floats
  Order order = Order::Auto;
  size_t tap_outer_bytes = 32 * 1024;  // Auto: TapOuter when per-block weights exceed this
  int tb_bytes = 32 * 1024;            // target input bytes per time block
  bool prefetch = true;                // software prefetch of the next weight slice
  int tasks_per_thread = 3;            // parallel granularity target
#if defined(IRN_NEON)
  int nt = neon_env_nt();              // micro-kernel time width (IRN_NT, default 6)
  bool lane = neon_env_lane();         // FMA-by-element inner step (IRN_KERNEL=lane); nt is capped at 5
#else
  int nt = 6;                          // micro-kernel time width (experiments: 6 or 4/3/2/1)
#endif
  int ic_chunk = 256;                  // TapOuter: input channels per partial-sum pass (0 = all)
  bool decode = true;                  // fp16 weights: convert a slice to fp32 once when it is reused by >= 2 tiles
#if defined(IRN_ACCEL)
  int accel_small_rows = accel_env_small_rows();
#endif
};

struct PackedConv {
  struct Sub {
    const void* w = nullptr;  // [nob][K][ic][16]
    int K = 0;
    int x_t = 1, x_k = 1, x_0 = 0;  // input row for (t, k) = x_0 + t*x_t + k*x_k
    int d_t = 1, d_0 = 0;           // output row for t = d_0 + t*d_t
    const int* koff = nullptr;      // optional per-tap input row offsets (replaces k*x_k; 2-D kernels)
    int c_off = 0;                  // first input channel (grouped convolutions)
    int ob_off = 0;                 // first 16-channel output block (grouped convolutions)
  };
  int ic = 0, oc = 0, nob = 0, nsub = 0;
  bool half = false;
#ifdef __EMSCRIPTEN__
  const int8_t** q8 = nullptr;  // one pointer per 16 output rows of a prepacked linear layer
#endif
  Sub sub[16];
  const float* bias = nullptr;   // [oc]
  const float* scale = nullptr;  // [oc] or null (weight-norm scale kept separate for fp16 storage)
  uint64_t macs_per_t = 0;       // multiply-accumulates per unit of T (for reporting)
#if defined(IRN_ACCEL)
  uint8_t blas = 0;              // 0: the layout above; 1 / 2: sub[].w in a BLAS layout (accel.hpp), run by sgemm
  bool bias_zero = false;        // blas != 0: the bias is all zero (nothing to add)
#endif
};

struct ConvIO {
  const float* src = nullptr;  // logical input row 0
  int src_C = 0;               // floats per input row (>= ic; the first ic channels are used)
  float* dst = nullptr;        // logical output row 0 (channel offset already applied)
  int dst_C = 0;               // floats per output row
  const float* add = nullptr;  // optional residual with dst geometry (may alias dst)
  int T = 0;                   // number of time steps per sub-convolution
  Post post = Post::None;
  float slope = 0.f;
  bool post_first = false;     // true: dst = act(conv) + add   (default: act(conv + add))
  // Post::Snake: y = x + sn_ia[c] * sin(sn_a[c] * x)^2, per output channel ([oc], 32-byte aligned)
  const float* sn_a = nullptr;
  const float* sn_ia = nullptr;
};

}  // namespace irn
#if defined(IRN_ACCEL)
#include "accel.hpp"
#endif
namespace irn {

namespace detail {

struct WF {
  using T = float;
#if defined(IRN_NEON)
  static constexpr bool lane = false;
#endif
  static IRN_INLINE __m256 ld(const T* p) { return _mm256_load_ps(p); }
};
struct WH {
  using T = uint16_t;
#if defined(IRN_NEON)
  static constexpr bool lane = false;
#endif
  static IRN_INLINE __m256 ld(const T* p) {
    return _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(p)));
  }
};

#if defined(IRN_NEON)
// Weight types that select the FMA-by-element inner step.
template <class W>
struct Lane : W {
  static constexpr bool lane = true;
};
// acc[j] += w * x[j][U] for one input channel (U = element of the 4 loaded inputs).
template <int NT, int U>
IRN_INLINE void lane_step(__m256* a, __m256 w0, __m256 w1, const float32x4_t* xv) {
#pragma GCC unroll 8
  for (int j = 0; j < NT; ++j) {
    a[2 * j].lo = vfmaq_laneq_f32(a[2 * j].lo, w0.lo, xv[j], U);
    a[2 * j].hi = vfmaq_laneq_f32(a[2 * j].hi, w0.hi, xv[j], U);
    a[2 * j + 1].lo = vfmaq_laneq_f32(a[2 * j + 1].lo, w1.lo, xv[j], U);
    a[2 * j + 1].hi = vfmaq_laneq_f32(a[2 * j + 1].hi, w1.hi, xv[j], U);
  }
}
// Four input channels at a time; returns the number of channels consumed (a multiple of 4).  Each accumulator
// receives the same products in the same order as in the broadcast form with one chain.
template <int NT, class W>
IRN_INLINE int accum_lane(__m256* a, const typename W::T* w, const float* x, ptrdiff_t xs, int ic) {
  int c = 0;
  for (; c + 4 <= ic; c += 4) {
    float32x4_t xv[NT];
#pragma GCC unroll 8
    for (int j = 0; j < NT; ++j) xv[j] = vld1q_f32(x + j * xs + c);
    lane_step<NT, 0>(a, W::ld(w), W::ld(w + 8), xv);
    lane_step<NT, 1>(a, W::ld(w + 16), W::ld(w + 24), xv);
    lane_step<NT, 2>(a, W::ld(w + 32), W::ld(w + 40), xv);
    lane_step<NT, 3>(a, W::ld(w + 48), W::ld(w + 56), xv);
    w += 64;
  }
  return c;
}
#endif

// Narrow tiles (NT <= 3) would be bound by the FMA latency of their few accumulators, so they
// run CH independent accumulator chains over interleaved input channels (CH * NT * 2 >= 8).
template <int NT, class W>
IRN_INLINE void accum(__m256* a, const typename W::T* w, const float* x, ptrdiff_t xs, int ic) {
  constexpr int CH = NT >= 4 ? 1 : NT >= 2 ? 2 : 4;
  int c = 0;
#if defined(IRN_NEON)
  if (W::lane) {
    c = accum_lane<NT, W>(a, w, x, xs, ic);
    w += size_t(c) * 16;
  } else
#endif
  if (CH > 1 && ic >= CH) {
    __m256 e[CH - 1 > 0 ? (CH - 1) * 2 * NT : 1];
#pragma GCC unroll 16
    for (int i = 0; i < (CH - 1) * 2 * NT; ++i) e[i] = _mm256_setzero_ps();
    for (; c + CH <= ic; c += CH) {
#pragma GCC unroll 4
      for (int u = 0; u < CH; ++u) {
        __m256* acc = u == 0 ? a : e + (u - 1) * 2 * NT;
        const __m256 w0 = W::ld(w + 16 * u), w1 = W::ld(w + 16 * u + 8);
#pragma GCC unroll 4
        for (int j = 0; j < NT; ++j) {
          const __m256 b = _mm256_broadcast_ss(x + j * xs + c + u);
          acc[2 * j] = _mm256_fmadd_ps(b, w0, acc[2 * j]);
          acc[2 * j + 1] = _mm256_fmadd_ps(b, w1, acc[2 * j + 1]);
        }
      }
      w += 16 * CH;
    }
#pragma GCC unroll 4
    for (int u = 1; u < CH; ++u)
#pragma GCC unroll 8
      for (int i = 0; i < 2 * NT; ++i) a[i] = _mm256_add_ps(a[i], e[(u - 1) * 2 * NT + i]);
  }
  for (; c < ic; ++c) {
    const __m256 w0 = W::ld(w), w1 = W::ld(w + 8);
    w += 16;
#pragma GCC unroll 8
    for (int j = 0; j < NT; ++j) {
      const __m256 b = _mm256_broadcast_ss(x + j * xs + c);
      a[2 * j] = _mm256_fmadd_ps(b, w0, a[2 * j]);
      a[2 * j + 1] = _mm256_fmadd_ps(b, w1, a[2 * j + 1]);
    }
  }
}

struct Job {
  const PackedConv* pc;
  ConvIO io;
  Exec* ex;
  int tb, nsplit;
  bool tap_outer;
  int ob_step = 0;  // distance to the output block this thread is likely to take next (0: pool threads)
};

// One tile of NT time steps for output block `ob`, taps [k0,k1).
//   init : true -> start from zero, false -> load partial sums from tmp
//   fin  : true -> finalize (scale, bias, residual, activation) and store to dst,
//          false -> store partial sums to tmp
template <int NT, class W>
IRN_INLINE void tile(const Job& j, const PackedConv::Sub& s, int ob, int t, int k0, int k1, int c0, int c1,
                      bool init, bool fin, float* tmp, const typename W::T* wo) {
  const PackedConv& pc = *j.pc;
  const ConvIO& io = j.io;
  __m256 a[2 * NT];
  if (init) {
#pragma GCC unroll 16
    for (int i = 0; i < 2 * NT; ++i) a[i] = _mm256_setzero_ps();
  } else {
#pragma GCC unroll 16
    for (int i = 0; i < 2 * NT; ++i) a[i] = _mm256_load_ps(tmp + 8 * i);
  }
  const int ic = pc.ic;
  const ptrdiff_t xs = ptrdiff_t(s.x_t) * io.src_C;
  const typename W::T* w =
      wo ? wo : static_cast<const typename W::T*>(s.w) + ((size_t(ob) * s.K + k0) * size_t(ic) + size_t(c0)) * 16;
  const float* xb = io.src + ptrdiff_t(s.x_0 + t * s.x_t) * io.src_C + s.c_off;
  for (int k = k0; k < k1; ++k) {
    const ptrdiff_t ko = s.koff ? s.koff[k] : k * s.x_k;
    accum<NT, W>(a, w, xb + ko * io.src_C + c0, xs, c1 - c0);
    w += size_t(ic) * 16;
  }
  if (!fin) {
#pragma GCC unroll 16
    for (int i = 0; i < 2 * NT; ++i) _mm256_store_ps(tmp + 8 * i, a[i]);
    return;
  }
  ob += s.ob_off;
  const __m256 b0 = _mm256_load_ps(pc.bias + ob * 16), b1 = _mm256_load_ps(pc.bias + ob * 16 + 8);
  if (pc.scale) {
    const __m256 s0 = _mm256_load_ps(pc.scale + ob * 16), s1 = _mm256_load_ps(pc.scale + ob * 16 + 8);
#pragma GCC unroll 8
    for (int i = 0; i < NT; ++i) {
      a[2 * i] = _mm256_fmadd_ps(a[2 * i], s0, b0);
      a[2 * i + 1] = _mm256_fmadd_ps(a[2 * i + 1], s1, b1);
    }
  } else {
#pragma GCC unroll 8
    for (int i = 0; i < NT; ++i) {
      a[2 * i] = _mm256_add_ps(a[2 * i], b0);
      a[2 * i + 1] = _mm256_add_ps(a[2 * i + 1], b1);
    }
  }
  const ptrdiff_t ds = ptrdiff_t(s.d_t) * io.dst_C;
  const ptrdiff_t d0 = ptrdiff_t(s.d_0 + t * s.d_t) * io.dst_C + ob * 16;
  if (io.add && !io.post_first) {
    const float* r = io.add + d0;
#pragma GCC unroll 8
    for (int i = 0; i < NT; ++i) {
      a[2 * i] = _mm256_add_ps(a[2 * i], _mm256_load_ps(r + i * ds));
      a[2 * i + 1] = _mm256_add_ps(a[2 * i + 1], _mm256_load_ps(r + i * ds + 8));
    }
  }
  if (io.post == Post::LRelu) {
    const __m256 sl = _mm256_set1_ps(io.slope);
#pragma GCC unroll 16
    for (int i = 0; i < 2 * NT; ++i) a[i] = simd::lrelu(a[i], sl);
  } else if (io.post == Post::Relu) {
    const __m256 z = _mm256_setzero_ps();
#pragma GCC unroll 16
    for (int i = 0; i < 2 * NT; ++i) a[i] = _mm256_max_ps(a[i], z);
  } else if (io.post == Post::Snake) {
    const __m256 al0 = _mm256_load_ps(io.sn_a + ob * 16), al1 = _mm256_load_ps(io.sn_a + ob * 16 + 8);
    const __m256 ia0 = _mm256_load_ps(io.sn_ia + ob * 16), ia1 = _mm256_load_ps(io.sn_ia + ob * 16 + 8);
#pragma GCC unroll 8
    for (int i = 0; i < NT; ++i) {
      const __m256 s0 = simd::sin(_mm256_mul_ps(a[2 * i], al0));
      const __m256 s1 = simd::sin(_mm256_mul_ps(a[2 * i + 1], al1));
      a[2 * i] = _mm256_fmadd_ps(ia0, _mm256_mul_ps(s0, s0), a[2 * i]);
      a[2 * i + 1] = _mm256_fmadd_ps(ia1, _mm256_mul_ps(s1, s1), a[2 * i + 1]);
    }
  }
  if (io.add && io.post_first) {
    const float* r = io.add + d0;
#pragma GCC unroll 8
    for (int i = 0; i < NT; ++i) {
      a[2 * i] = _mm256_add_ps(a[2 * i], _mm256_load_ps(r + i * ds));
      a[2 * i + 1] = _mm256_add_ps(a[2 * i + 1], _mm256_load_ps(r + i * ds + 8));
    }
  }
  float* d = io.dst + d0;
#pragma GCC unroll 8
  for (int i = 0; i < NT; ++i) {
    _mm256_store_ps(d + i * ds, a[2 * i]);
    _mm256_store_ps(d + i * ds + 8, a[2 * i + 1]);
  }
}

// Prefetch plan: `bytes` of weights starting at `p` are requested while a range of tiles is
// computed (spread evenly over the tiles), so that the DRAM stream of the *next* weight
// slice overlaps with the arithmetic on the current one.
struct Pf {
  const char* p = nullptr;
  size_t bytes = 0;
};

template <int NT, class W>
IRN_NOINLINE void tiles(const Job& j, const PackedConv::Sub& s, int ob, int ta, int tb, int k0, int k1, int c0,
                         int c1, bool init, bool fin, float* tmp, Pf pf, const typename W::T* wo) {
  int t = ta;
  const size_t n = size_t((tb - ta + NT - 1) / NT);
  size_t q = 0, done = 0;
  for (; t + NT <= tb; t += NT) {
    if (pf.p) {
      const size_t upto = pf.bytes * ++q / n;
      for (; done < upto; done += 64) _mm_prefetch(pf.p + done, _MM_HINT_T0);
    }
    tile<NT, W>(j, s, ob, t, k0, k1, c0, c1, init, fin, tmp + (t - ta) * 16, wo);
  }
  // remainder (< NT rows) in one narrower tile instead of single rows
  float* tm = tmp + (t - ta) * 16;
  switch (tb - t) {
    case 5: if (NT > 5) tile<5, W>(j, s, ob, t, k0, k1, c0, c1, init, fin, tm, wo); break;
    case 4: if (NT > 4) tile<4, W>(j, s, ob, t, k0, k1, c0, c1, init, fin, tm, wo); break;
    case 3: if (NT > 3) tile<3, W>(j, s, ob, t, k0, k1, c0, c1, init, fin, tm, wo); break;
    case 2: if (NT > 2) tile<2, W>(j, s, ob, t, k0, k1, c0, c1, init, fin, tm, wo); break;
    case 1: tile<1, W>(j, s, ob, t, k0, k1, c0, c1, init, fin, tm, wo); break;
    default: break;
  }
}

template <class W>
inline void range(const Job& j, const PackedConv::Sub& s, int ob, int ta, int tb, int k0, int k1, int c0, int c1,
                  bool init, bool fin, float* tmp, Pf pf, const typename W::T* wo = nullptr) {
#if defined(IRN_NEON)
  if (j.ex->lane) {
    using L = Lane<W>;
    switch (j.ex->nt) {
      case 6:  // 6 would need 34 registers
      case 5: tiles<5, L>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
      case 4: tiles<4, L>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
      case 3: tiles<3, L>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
      case 2: tiles<2, L>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
      default: tiles<1, L>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
    }
    return;
  }
#endif
  switch (j.ex->nt) {
    case 6: tiles<6, W>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
    case 5: tiles<5, W>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
    case 4: tiles<4, W>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
    case 3: tiles<3, W>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
    case 2: tiles<2, W>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
    default: tiles<1, W>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
  }
}

template <class W>
inline void task(const Job& j, int task, int tid) {
  const PackedConv& pc = *j.pc;
  const int per_sub = pc.nob * j.nsplit;
  const PackedConv::Sub& s = pc.sub[task / per_sub];
  const int r = task % per_sub;
  const int ob = r / j.nsplit, sp = r % j.nsplit;
  const int Ta = int(int64_t(j.io.T) * sp / j.nsplit / 6 * 6);
  const int Tb = sp + 1 == j.nsplit ? j.io.T : int(int64_t(j.io.T) * (sp + 1) / j.nsplit / 6 * 6);
  float* tmp = j.ex->scratch[tid];
  const size_t unit = size_t(pc.ic) * 16 * sizeof(typename W::T);  // bytes of one tap slice
  const char* wb = static_cast<const char*>(s.w);
  const bool pfon = j.ex->prefetch;
  const int ob_next = ob + (j.ob_step ? j.ob_step : j.ex->pool->threads());  // block this thread is likely to take next
  const char* next_ob = pfon && ob_next < pc.nob ? wb + size_t(ob_next) * s.K * unit : nullptr;
  for (int ta = Ta; ta < Tb; ta += j.tb) {
    const int tb = ta + j.tb < Tb ? ta + j.tb : Tb;
    const bool first = ta == Ta && pfon;
    const int cc = j.ex->ic_chunk > 0 ? j.ex->ic_chunk : pc.ic;
    // fp16 weights reused by several tiles are converted to fp32 once into an L1 scratch
    const bool dec = sizeof(typename W::T) == 2 && j.ex->decode && tb - ta > j.ex->nt;
    float* wdec = tmp + size_t(kMaxTB) * 16;
    const typename W::T* wsub = static_cast<const typename W::T*>(s.w);
    if (!j.tap_outer || (s.K == 1 && pc.ic <= cc)) {
      const Pf pf = first ? Pf{next_ob, s.K * unit} : Pf{};
      const size_t nf = size_t(s.K) * size_t(pc.ic) * 16;
      if (dec && nf <= size_t(kWDec)) {
        simd::half_to_float(reinterpret_cast<const uint16_t*>(wsub + size_t(ob) * nf), wdec, nf);
        range<WF>(j, s, ob, ta, tb, 0, s.K, 0, pc.ic, true, true, tmp, pf, wdec);
      } else {
        range<W>(j, s, ob, ta, tb, 0, s.K, 0, pc.ic, true, true, tmp, pf);
      }
    } else {
      for (int k = 0; k < s.K; ++k)
        for (int c0 = 0; c0 < pc.ic; c0 += cc) {
          const int c1 = c0 + cc < pc.ic ? c0 + cc : pc.ic;
          const size_t nf = size_t(c1 - c0) * 16;
          const typename W::T* ws = wsub + ((size_t(ob) * s.K + k) * size_t(pc.ic) + size_t(c0)) * 16;
          Pf pf;
          if (first) {  // next slice in memory order (weights are [ob][k][ic][16])
            pf.p = (k + 1 < s.K || c1 < pc.ic) ? reinterpret_cast<const char*>(ws + nf) : next_ob;
            pf.bytes = nf * sizeof(typename W::T);
          }
          const bool init = k == 0 && c0 == 0, fin = k == s.K - 1 && c1 == pc.ic;
          if (dec && nf <= size_t(kWDec)) {
            simd::half_to_float(reinterpret_cast<const uint16_t*>(ws), wdec, nf);
            range<WF>(j, s, ob, ta, tb, k, k + 1, c0, c1, init, fin, tmp, pf, wdec);
          } else {
            range<W>(j, s, ob, ta, tb, k, k + 1, c0, c1, init, fin, tmp, pf);
          }
        }
    }
  }
}

#ifdef __EMSCRIPTEN__
// Expand at most 512 columns into per-thread scratch, reusing the existing SIMD fp32
// kernel across time steps. The last tile applies the per-output scale before the bias.
inline void entry_q8(void* c, int task, int tid) {
  const Job& j = *static_cast<const Job*>(c);
  const PackedConv& pc = *j.pc;
  const int ob = task / j.nsplit, sp = task % j.nsplit;
  const int begin = j.io.T * sp / j.nsplit, end = j.io.T * (sp + 1) / j.nsplit;
  float* tmp = j.ex->scratch[tid];
  float* decoded = tmp + kMaxTB * 16;
  for (int t = begin; t < end; t += kMaxTB) {
    for (int i = 0; i < pc.ic; i += kWDec / 16) {
      const int last = std::min(pc.ic, i + kWDec / 16);
      const int8_t* src = pc.q8[ob] + i * 16;
      for (int k = 0; k < (last - i) * 16; k += 16) {
        const auto bytes = wasm_v128_load(src + k);
        const auto lo = wasm_i16x8_extend_low_i8x16(bytes), hi = wasm_i16x8_extend_high_i8x16(bytes);
        wasm_v128_store(decoded + k, wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(lo)));
        wasm_v128_store(decoded + k + 4, wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(lo)));
        wasm_v128_store(decoded + k + 8, wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(hi)));
        wasm_v128_store(decoded + k + 12, wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(hi)));
      }
      range<WF>(j, pc.sub[0], ob, t, std::min(end, t + kMaxTB), 0, 1, i, last,
                i == 0, last == pc.ic, tmp, {}, decoded);
    }
  }
}
#endif

inline void entry_f(void* c, int t, int tid) { task<WF>(*static_cast<const Job*>(c), t, tid); }
inline void entry_h(void* c, int t, int tid) { task<WH>(*static_cast<const Job*>(c), t, tid); }

}  // namespace detail

inline void conv_run(Exec& ex, const PackedConv& pc, const ConvIO& io) {
#if defined(IRN_ACCEL)
  if (pc.blas) {
    accel::run(ex, pc, io, true);
    return;
  }
#endif
  detail::Job j;
  j.pc = &pc;
  j.io = io;
  j.ex = &ex;
  const size_t esz = pc.half ? 2 : 4;
  int maxK = 0;
  for (int i = 0; i < pc.nsub; ++i) maxK = pc.sub[i].K > maxK ? pc.sub[i].K : maxK;
  const size_t wbytes = size_t(maxK) * size_t(pc.ic) * 16 * esz;
  j.tap_outer = ex.order == Order::TapOuter || (ex.order == Order::Auto && wbytes > ex.tap_outer_bytes);
  // cache block (rows) inside a task
  const int icb = j.tap_outer && ex.ic_chunk > 0 && pc.ic > ex.ic_chunk ? ex.ic_chunk : pc.ic;
  int tb = (ex.tb_bytes / (icb * 4) + 5) / 6 * 6;
  if (tb < 6) tb = 6;
  if (tb > kMaxTB) tb = kMaxTB;
  j.tb = tb;
  // coarse time split: only as much as needed to feed the threads, so that one block of
  // 16 output channels (= one contiguous weight range) is touched by as few cores as possible
  const int threads = ex.pool->threads();
  int nsplit = 1;
  if (threads > 1) {
    const int per = pc.nsub * pc.nob;
    nsplit = (ex.tasks_per_thread * threads + per - 1) / per;
    const int max_split = (io.T + 11) / 12;
    if (nsplit > max_split) nsplit = max_split;
    if (nsplit < 1) nsplit = 1;
  }
  j.nsplit = nsplit;
#ifdef __EMSCRIPTEN__
  if (pc.q8) {
    ex.pool->run(detail::entry_q8, &j, pc.nob * nsplit);
    return;
  }
#endif
  ex.pool->run(pc.half ? detail::entry_h : detail::entry_f, &j, pc.nsub * pc.nob * nsplit);
}

// Same convolution on the calling thread only (`tid` selects the scratch).  Used when the
// caller parallelises at a coarser level (one time chunk per thread).
inline void conv_run_serial(Exec& ex, const PackedConv& pc, const ConvIO& io, int tid) {
#if defined(IRN_ACCEL)
  if (pc.blas) {
    accel::run(ex, pc, io, false);
    return;
  }
#endif
  detail::Job j;
  j.pc = &pc;
  j.io = io;
  j.ex = &ex;
  const size_t esz = pc.half ? 2 : 4;
  int maxK = 0;
  for (int i = 0; i < pc.nsub; ++i) maxK = pc.sub[i].K > maxK ? pc.sub[i].K : maxK;
  const size_t wbytes = size_t(maxK) * size_t(pc.ic) * 16 * esz;
  j.tap_outer = ex.order == Order::TapOuter || (ex.order == Order::Auto && wbytes > ex.tap_outer_bytes);
  const int icb = j.tap_outer && ex.ic_chunk > 0 && pc.ic > ex.ic_chunk ? ex.ic_chunk : pc.ic;
  int tb = (ex.tb_bytes / (icb * 4) + 5) / 6 * 6;
  if (tb < 6) tb = 6;
  if (tb > kMaxTB) tb = kMaxTB;
  j.tb = tb;
  j.nsplit = 1;
  j.ob_step = 1;
  const int n = pc.nsub * pc.nob;
  if (pc.half)
    for (int t = 0; t < n; ++t) detail::task<detail::WH>(j, t, tid);
  else
    for (int t = 0; t < n; ++t) detail::task<detail::WF>(j, t, tid);
}

// ---------------------------------------------------------------------------
// Packing (construction time; allocates from the arena)
// ---------------------------------------------------------------------------

// w: torch Conv1d layout [oc][ic][k].  scale: optional per-output-channel factor that is
// applied after accumulation (used to keep weight-norm `v` bit-exact in fp16 storage).
inline PackedConv pack_conv(Arena& ar, const float* w, const float* bias, const float* scale, int oc, int ic,
                            int k, int stride, int dil, int pad, bool half) {
#if defined(IRN_ACCEL)
  if (accel::pack_layout() != accel::kNeon && !half) return accel::pack_conv(ar, w, bias, scale, oc, ic, k, stride, dil, pad);
#endif
  if (oc % 16 != 0) throw std::runtime_error("pack_conv: oc must be a multiple of 16");
  PackedConv pc;
  pc.ic = ic;
  pc.oc = oc;
  pc.nob = oc / 16;
  pc.nsub = 1;
  pc.half = half;
  const size_t n = size_t(oc) * ic * k;
  float* f = nullptr;
  uint16_t* h = nullptr;
  if (half)
    h = static_cast<uint16_t*>(ar.raw(n * 2));
  else
    f = ar.floats(n);
  for (int o = 0; o < oc; ++o)
    for (int c = 0; c < ic; ++c)
      for (int kk = 0; kk < k; ++kk) {
        const float v = w[(size_t(o) * ic + c) * k + kk];
        const size_t idx = ((size_t(o / 16) * k + kk) * ic + c) * 16 + (o % 16);
        if (half)
          simd::float_to_half(&v, h + idx, 1);
        else
          f[idx] = v;
      }
  pc.sub[0].w = half ? static_cast<const void*>(h) : static_cast<const void*>(f);
  pc.sub[0].K = k;
  pc.sub[0].x_t = stride;
  pc.sub[0].x_k = dil;
  pc.sub[0].x_0 = -pad;
  float* b = ar.floats(size_t(oc));
  if (bias) std::memcpy(b, bias, sizeof(float) * size_t(oc));
  pc.bias = b;
  if (scale) {
    float* s = ar.floats(size_t(oc));
    std::memcpy(s, scale, sizeof(float) * size_t(oc));
    pc.scale = s;
  }
  pc.macs_per_t = uint64_t(oc) * ic * k;
  return pc;
}

// Generic packer: weight(o, c, k) accessor, any tap count; oc is padded up to a multiple of 16
// with zero weights.  Geometry fields of sub[0] are left at defaults for the caller to set.
template <class F>
inline PackedConv pack_generic(Arena& ar, F&& weight, const float* bias, const float* scale, int oc, int ic, int K,
                               bool half) {
  const int ocp = (oc + 15) / 16 * 16;
  PackedConv pc;
  pc.ic = ic;
  pc.oc = ocp;
  pc.nob = ocp / 16;
  pc.nsub = 1;
  pc.half = half;
  const size_t n = size_t(ocp) * ic * K;
  float* f = half ? nullptr : ar.floats(n);
  uint16_t* h = half ? static_cast<uint16_t*>(ar.raw(n * 2)) : nullptr;
  for (int o = 0; o < oc; ++o)
    for (int k = 0; k < K; ++k)
      for (int c = 0; c < ic; ++c) {
        const float v = weight(o, c, k);
        const size_t idx = ((size_t(o / 16) * K + k) * ic + c) * 16 + (o % 16);
        if (half) simd::float_to_half(&v, h + idx, 1);
        else f[idx] = v;
      }
  pc.sub[0].w = half ? static_cast<const void*>(h) : static_cast<const void*>(f);
  pc.sub[0].K = K;
  float* b = ar.floats(size_t(ocp));
  if (bias) std::memcpy(b, bias, sizeof(float) * size_t(oc));
  pc.bias = b;
  if (scale) {
    float* sc = ar.floats(size_t(ocp));
    std::memcpy(sc, scale, sizeof(float) * size_t(oc));
    pc.scale = sc;
  }
  pc.macs_per_t = uint64_t(oc) * ic * K;
  return pc;
}

// w: torch ConvTranspose1d layout [ic][oc][k]; output length = T_in * stride
// (requires k - stride == 2 * pad).  ConvIO::T is the INPUT length.
inline PackedConv pack_conv_transpose(Arena& ar, const float* w, const float* bias, int ic, int oc, int k,
                                      int stride, int pad) {
#if defined(IRN_ACCEL)
  if (accel::pack_layout() != accel::kNeon) return accel::pack_conv_transpose(ar, w, bias, ic, oc, k, stride, pad);
#endif
  if (oc % 16 != 0) throw std::runtime_error("pack_conv_transpose: oc must be a multiple of 16");
  if (stride > 16 || k - stride != 2 * pad) throw std::runtime_error("pack_conv_transpose: unsupported geometry");
  PackedConv pc;
  pc.ic = ic;
  pc.oc = oc;
  pc.nob = oc / 16;
  pc.nsub = stride;
  for (int r = 0; r < stride; ++r) {
    const int taps = (k - r + stride - 1) / stride;  // kk = r + m*stride < k
    float* f = ar.floats(size_t(oc) * ic * taps);
    for (int o = 0; o < oc; ++o)
      for (int c = 0; c < ic; ++c)
        for (int m = 0; m < taps; ++m)
          f[((size_t(o / 16) * taps + m) * ic + c) * 16 + (o % 16)] = w[(size_t(c) * oc + o) * k + r + m * stride];
    auto& s = pc.sub[r];
    const int q0 = r < pad ? 1 : 0;
    s.w = f;
    s.K = taps;
    s.x_t = 1;
    s.x_k = -1;
    s.x_0 = q0;
    s.d_t = stride;
    s.d_0 = q0 * stride + r - pad;
    pc.macs_per_t += uint64_t(oc) * ic * taps;
  }
  float* b = ar.floats(size_t(oc));
  if (bias) std::memcpy(b, bias, sizeof(float) * size_t(oc));
  pc.bias = b;
  return pc;
}

}  // namespace irn
