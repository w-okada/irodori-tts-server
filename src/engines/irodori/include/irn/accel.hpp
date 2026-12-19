// irodori: macOS only -- the matrix products of the CPU engine through Accelerate (cblas_sgemm).
// Included by conv.hpp when the build defines IRN_USE_ACCELERATE on an Apple-silicon Mac;
// no other build sees this file, so the x86 and AArch64-Linux builds are unchanged.
//
// Why: on an Apple M1 cblas_sgemm runs on the matrix coprocessor (AMX) at 0.9 .. 1.4 TFLOPS from ONE calling
// thread, while the NEON kernel of conv.hpp reaches about 0.2 .. 0.4 TFLOPS with 8 threads.  Measured
// (M1, macOS 14.7.4):
//   - The speed does not grow with the number of calling threads (4 callers: the same or a lower total; the
//     P cores share one coprocessor), and VECLIB_MAXIMUM_THREADS=1 changes nothing for these shapes.  So the
//     products are issued from one thread, one after another, and the engine's thread pool does everything else
//     (bias, residual, Snake, attention, ...).  The two never run at the same time: no oversubscription.
//   - 16-column slices of the NEON weight layout ([oc/16][k][ic][16]) are slow through sgemm (0.37 TFLOPS), so
//     a convolution that takes this path keeps its weights in a BLAS layout instead (one copy, not two).
//   - k = 7 convolutions: one product per tap accumulated with beta = 1 (any dilation or stride; the input rows
//     are addressed with lda = stride * row width, the interleaved output rows of a transposed convolution with
//     ldc = stride * row width).
//   - Few rows and a weight matrix larger than the caches (DiT: 13 rows x 26 MB): sgemm is bound by one
//     thread reading the weights (0.1 TFLOPS).  Dense layers therefore keep the weights as [oc][ic] rows and
//     run a small NEON dot-product kernel on all threads below `small_rows` rows.
// Layouts (PackedConv::blas):
//   kConv  : sub.w = [K][ic][oc]   y = x * W_k            (decoder)
//   kDense : sub.w = [K][oc][ic]   y = x * W_k^T          (DiT, text encoder, linear layers; small-row kernel)
// Run-time choice (read when an engine object is created):
//   IRN_ACCELERATE=0|1            all parts
//   IRN_ACCELERATE_DEC / _DIT / _TEXT = 0|1   one part (wins over IRN_ACCELERATE)
//   IRN_ACCELERATE_SMALL=<rows>   dense layers with fewer rows use the NEON dot-product kernel
// Accuracy: fp32 like the NEON kernel; only the order of the additions differs.
#pragma once
#include <arm_neon.h>
#include <dlfcn.h>
#include <mutex>

// The declaration of <Accelerate/Accelerate.h> without the rest of that header.  The $NEWLAPACK symbol is the
// current interface (macOS 13.3+); the enum arguments are ints.
extern "C" void irn_cblas_sgemm(int order, int trans_a, int trans_b, int m, int n, int k, float alpha, const float* a,
                                int lda, const float* b, int ldb, float beta, float* c,
                                int ldc) __asm("_cblas_sgemm$NEWLAPACK");

namespace irn::accel {

enum Layout : uint8_t { kNeon = 0, kConv = 1, kDense = 2 };
enum class Part { Dec, Dit, Text };

// Defaults per part (measured on an M1)
constexpr bool kDefaultDec = true, kDefaultDit = true, kDefaultText = false;

// Layout of the dense layers of a part (IRN_ACCELERATE_DENSE=trans|notrans overrides; for measurements).
inline Layout dense_layout(Layout dflt) {
  if (const char* e = std::getenv("IRN_ACCELERATE_DENSE")) return std::strcmp(e, "notrans") == 0 ? kConv : kDense;
  return dflt;
}
inline bool enabled(Part p) {
  const char* name = p == Part::Dec ? "IRN_ACCELERATE_DEC" : p == Part::Dit ? "IRN_ACCELERATE_DIT" : "IRN_ACCELERATE_TEXT";
  if (const char* e = std::getenv(name)) return std::atoi(e) != 0;
  if (const char* e = std::getenv("IRN_ACCELERATE")) return std::atoi(e) != 0;
  return p == Part::Dec ? kDefaultDec : p == Part::Dit ? kDefaultDit : kDefaultText;
}

// Threads inside Accelerate.  On the M1 / macOS 14.7.4 this was written on, sgemm does not use more than one
// thread for these shapes (VECLIB_MAXIMUM_THREADS=1 changes nothing) and BLASSetThreading does not exist
// (macOS 15+).  On a system that has it, IRN_ACCELERATE_BLAS=single asks Accelerate for one thread so that its
// threads cannot compete with the engine's pool; that affects the whole process (numpy too) and has NOT been
// tried on such a system, so it is not done unless asked.  Returns 1 if set, 0 if not asked, -1 if unavailable.
inline int blas_threading() {
  static const int state = [] {
    const char* e = std::getenv("IRN_ACCELERATE_BLAS");
    if (!e || std::strcmp(e, "single") != 0) return 0;
    using Fn = int (*)(unsigned int);
    const Fn set = reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "BLASSetThreading"));
    if (!set) return -1;
    return set(1u /* BLAS_THREADING_SINGLE_THREADED */) == 0 ? 1 : -1;
  }();
  return state;
}

// Layout that pack_conv / pack_conv_transpose / pack_linear produce on this thread (set by the constructor of
// the engine object around its packing).
inline Layout& pack_layout() {
  static thread_local Layout l = kNeon;
  return l;
}
struct PackScope {
  Layout before;
  explicit PackScope(Layout l) : before(pack_layout()) {
    pack_layout() = l;
    if (l != kNeon) blas_threading();
  }
  ~PackScope() { pack_layout() = before; }
  PackScope(const PackScope&) = delete;
  PackScope& operator=(const PackScope&) = delete;
};

inline bool all_zero(const float* p, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (p[i] != 0.0f) return false;
  return true;
}

inline void finish_pack(Arena& ar, PackedConv& pc, const float* bias, const float* scale, int oc_given) {
  float* b = ar.floats(size_t(pc.oc));
  if (bias) std::memcpy(b, bias, sizeof(float) * size_t(oc_given));
  pc.bias = b;
  pc.bias_zero = all_zero(b, size_t(pc.oc));
  (void)scale;  // folded into the weights by the caller
}

// w: [oc][ic][k] (torch Conv1d).  Same geometry fields as irn::pack_conv.
inline PackedConv pack_conv(Arena& ar, const float* w, const float* bias, const float* scale, int oc, int ic, int k,
                            int stride, int dil, int pad) {
  if (oc % 16 != 0) throw std::runtime_error("pack_conv: oc must be a multiple of 16");
  const Layout l = pack_layout();
  PackedConv pc;
  pc.ic = ic;
  pc.oc = oc;
  pc.nob = oc / 16;
  pc.nsub = 1;
  pc.blas = l;
  float* f = ar.floats(size_t(oc) * size_t(ic) * size_t(k));
  const bool same = l == kDense && k == 1 && !scale;  // the source already has this layout
  if (same) std::memcpy(f, w, sizeof(float) * size_t(oc) * size_t(ic));
  for (int o = 0; o < oc && !same; ++o) {
    const float sc = scale ? scale[o] : 1.0f;
    for (int c = 0; c < ic; ++c)
      for (int kk = 0; kk < k; ++kk) {
        const float v = w[(size_t(o) * ic + c) * k + kk] * sc;
        if (l == kConv)
          f[(size_t(kk) * ic + c) * oc + o] = v;
        else
          f[(size_t(kk) * oc + o) * ic + c] = v;
      }
  }
  pc.sub[0].w = f;
  pc.sub[0].K = k;
  pc.sub[0].x_t = stride;
  pc.sub[0].x_k = dil;
  pc.sub[0].x_0 = -pad;
  finish_pack(ar, pc, bias, scale, oc);
  pc.macs_per_t = uint64_t(oc) * ic * k;
  return pc;
}

// w: [ic][oc][k] (torch ConvTranspose1d).  Same decomposition into `stride` phases as irn::pack_conv_transpose.
inline PackedConv pack_conv_transpose(Arena& ar, const float* w, const float* bias, int ic, int oc, int k, int stride,
                                      int pad) {
  if (oc % 16 != 0) throw std::runtime_error("pack_conv_transpose: oc must be a multiple of 16");
  if (stride > 16 || k - stride != 2 * pad) throw std::runtime_error("pack_conv_transpose: unsupported geometry");
  const Layout l = pack_layout();
  PackedConv pc;
  pc.ic = ic;
  pc.oc = oc;
  pc.nob = oc / 16;
  pc.nsub = stride;
  pc.blas = l;
  for (int r = 0; r < stride; ++r) {
    const int taps = (k - r + stride - 1) / stride;
    float* f = ar.floats(size_t(oc) * size_t(ic) * size_t(taps));
    for (int o = 0; o < oc; ++o)
      for (int c = 0; c < ic; ++c)
        for (int m = 0; m < taps; ++m) {
          const float v = w[(size_t(c) * oc + o) * k + r + m * stride];
          if (l == kConv)
            f[(size_t(m) * ic + c) * oc + o] = v;
          else
            f[(size_t(m) * oc + o) * ic + c] = v;
        }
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
  finish_pack(ar, pc, bias, nullptr, oc);
  return pc;
}

// weight: [oc][ic] (any alignment).  oc is padded to a multiple of 16 like irn::pack_linear (extra rows zero).
inline PackedConv pack_linear(Arena& ar, const float* weight, const float* bias, int oc, int ic) {
  const Layout l = pack_layout();
  PackedConv pc;
  pc.ic = ic;
  pc.oc = (oc + 15) / 16 * 16;
  pc.nob = pc.oc / 16;
  pc.nsub = 1;
  pc.blas = l;
  float* f = ar.floats(size_t(pc.oc) * size_t(ic));  // zero-filled
  const char* src = reinterpret_cast<const char*>(weight);
  if (l == kDense) {
    std::memcpy(f, src, sizeof(float) * size_t(oc) * size_t(ic));
  } else {
    for (int o = 0; o < oc; ++o)
      for (int c = 0; c < ic; ++c)
        std::memcpy(f + size_t(c) * pc.oc + o, src + (size_t(o) * ic + c) * sizeof(float), sizeof(float));
  }
  pc.sub[0].w = f;
  pc.sub[0].K = 1;
  finish_pack(ar, pc, bias, nullptr, oc);
  pc.macs_per_t = uint64_t(oc) * uint64_t(ic);
  return pc;
}

// Investigation aid (IRN_ACCEL_PROF=1): wall time spent in the products and in the element-wise pass, printed
// when the process ends.  Only the thread that issues the products updates it.
struct Prof {
  bool on = std::getenv("IRN_ACCEL_PROF") != nullptr;
  double gemm_ms = 0, dot_ms = 0, post_ms = 0, gflop = 0;
  long calls = 0;
  ~Prof() {
    if (on)
      std::fprintf(stderr, "irn accel: sgemm %.1f ms (%.1f GFLOP, %ld calls), small-row kernel %.1f ms, bias/activation %.1f ms\n",
                   gemm_ms, gflop, calls, dot_ms, post_ms);
  }
};
inline Prof& prof() {
  static Prof p;
  return p;
}

// One product at a time in the whole process: more callers do not make the coprocessor faster, and a thread that
// waits here sleeps instead of competing for it.  The decoder runs a few chunks side by side so that the
// element-wise work of one chunk overlaps the products of another (dacvae.hpp, wave()).
inline std::mutex& gemm_mutex() {
  static std::mutex m;
  return m;
}

namespace detail {

// y[m][n] (+)= dot(x[m], w[n]) for MT rows of x and two rows of w at a time.  U = 2 splits every sum into two
// (even / odd groups of 4 input channels) so that few rows still fill the multiply-add units: 2 * MT * U chains.
template <int MT, int U>
IRN_INLINE void dot_tile(const float* x, ptrdiff_t xs, const float* w0, const float* w1, int ic, float* y,
                          ptrdiff_t ys, int n, bool two, bool acc) {
  float32x4_t a0[MT * U], a1[MT * U];
#pragma GCC unroll 16
  for (int m = 0; m < MT * U; ++m) a0[m] = a1[m] = vdupq_n_f32(0.0f);
  int c = 0;
  for (; c + 4 * U <= ic; c += 4 * U) {
#pragma GCC unroll 2
    for (int u = 0; u < U; ++u) {
      const float32x4_t v0 = vld1q_f32(w0 + c + 4 * u), v1 = vld1q_f32(w1 + c + 4 * u);
#pragma GCC unroll 16
      for (int m = 0; m < MT; ++m) {
        const float32x4_t xv = vld1q_f32(x + m * xs + c + 4 * u);
        a0[m * U + u] = vfmaq_f32(a0[m * U + u], xv, v0);
        a1[m * U + u] = vfmaq_f32(a1[m * U + u], xv, v1);
      }
    }
  }
#pragma GCC unroll 16
  for (int m = 0; m < MT; ++m) {
    float32x4_t t0 = a0[m * U], t1 = a1[m * U];
#pragma GCC unroll 2
    for (int u = 1; u < U; ++u) {
      t0 = vaddq_f32(t0, a0[m * U + u]);
      t1 = vaddq_f32(t1, a1[m * U + u]);
    }
    float s0 = vaddvq_f32(t0), s1 = vaddvq_f32(t1);
    for (int q = c; q < ic; ++q) {
      s0 += x[m * xs + q] * w0[q];
      s1 += x[m * xs + q] * w1[q];
    }
    float* d = y + m * ys + n;
    d[0] = acc ? d[0] + s0 : s0;
    if (two) d[1] = acc ? d[1] + s1 : s1;
  }
}

// Rows [n0,n1) of w (a strip that fits the core's L2 cache, chosen by the caller) against all M rows of x.
// Tile outer: one tile of x rows (L1) is combined with the whole strip, so each weight row is used while it is
// in the cache and x is not swept once per weight row.  The next weight rows are requested ahead (the strip is
// read from DRAM once, on the first tile).
inline void dot_rows(const float* x, ptrdiff_t xs, const float* w, int ic, float* y, ptrdiff_t ys, int M, int n0,
                     int n1, bool acc) {
  constexpr int kMax = 12;                      // 24 accumulators + 2 weight registers + 1 input
  const int tiles = (M + kMax - 1) / kMax;      // rows per tile as even as possible (13 rows: 7 + 6, not 12 + 1)
  const int per = (M + tiles - 1) / tiles;
  const size_t row_bytes = size_t(ic) * sizeof(float);
  for (int m = 0; m < M; m += per) {
    const float* xm = x + m * xs;
    float* ym = y + m * ys;
    const int mt = M - m < per ? M - m : per;
    for (int n = n0; n < n1; n += 2) {
      const bool two = n + 1 < n1;
      const float* w0 = w + size_t(n) * ic;
      const float* w1 = two ? w0 + ic : w0;
      if (m == 0 && n + 4 < n1) {
        const char* ahead = reinterpret_cast<const char*>(w0 + size_t(4) * ic);
        for (size_t o = 0; o < 2 * row_bytes; o += 64) __builtin_prefetch(ahead + o, 0, 3);
      }
      switch (mt) {
        case 12: dot_tile<12, 1>(xm, xs, w0, w1, ic, ym, ys, n, two, acc); break;
        case 11: dot_tile<11, 1>(xm, xs, w0, w1, ic, ym, ys, n, two, acc); break;
        case 10: dot_tile<10, 1>(xm, xs, w0, w1, ic, ym, ys, n, two, acc); break;
        case 9: dot_tile<9, 1>(xm, xs, w0, w1, ic, ym, ys, n, two, acc); break;
        case 8: dot_tile<8, 1>(xm, xs, w0, w1, ic, ym, ys, n, two, acc); break;
        case 7: dot_tile<7, 1>(xm, xs, w0, w1, ic, ym, ys, n, two, acc); break;
        case 6: dot_tile<6, 2>(xm, xs, w0, w1, ic, ym, ys, n, two, acc); break;
        case 5: dot_tile<5, 2>(xm, xs, w0, w1, ic, ym, ys, n, two, acc); break;
        case 4: dot_tile<4, 2>(xm, xs, w0, w1, ic, ym, ys, n, two, acc); break;
        case 3: dot_tile<3, 2>(xm, xs, w0, w1, ic, ym, ys, n, two, acc); break;
        case 2: dot_tile<2, 2>(xm, xs, w0, w1, ic, ym, ys, n, two, acc); break;
        case 1: dot_tile<1, 2>(xm, xs, w0, w1, ic, ym, ys, n, two, acc); break;
        default: break;
      }
    }
  }
}

// bias, residual and activation of rows [ta,tb) of one sub-convolution (the same operations in the same order
// as the end of detail::tile in conv.hpp).  `acc`: the residual is already in dst (the product was accumulated
// onto it).
inline void post_rows(const PackedConv& pc, const PackedConv::Sub& s, const ConvIO& io, int ta, int tb, bool acc) {
  const int N = pc.oc;
  const ptrdiff_t ds = ptrdiff_t(s.d_t) * io.dst_C;
  const bool add_before = io.add && !io.post_first && !acc, add_after = io.add && io.post_first;
  const __m256 sl = _mm256_set1_ps(io.slope), z = _mm256_setzero_ps();
  for (int t = ta; t < tb; ++t) {
    const ptrdiff_t d0 = ptrdiff_t(s.d_0) * io.dst_C + t * ds;
    float* d = io.dst + d0;
    const float* r = io.add ? io.add + d0 : nullptr;
    for (int c = 0; c < N; c += 8) {
      __m256 a = _mm256_add_ps(_mm256_loadu_ps(d + c), _mm256_load_ps(pc.bias + c));
      if (add_before) a = _mm256_add_ps(a, _mm256_loadu_ps(r + c));
      if (io.post == Post::LRelu) {
        a = simd::lrelu(a, sl);
      } else if (io.post == Post::Relu) {
        a = _mm256_max_ps(a, z);
      } else if (io.post == Post::Snake) {
        const __m256 sn = simd::sin(_mm256_mul_ps(a, _mm256_load_ps(io.sn_a + c)));
        a = _mm256_fmadd_ps(_mm256_load_ps(io.sn_ia + c), _mm256_mul_ps(sn, sn), a);
      }
      if (add_after) a = _mm256_add_ps(a, _mm256_loadu_ps(r + c));
      _mm256_storeu_ps(d + c, a);
    }
  }
}

}  // namespace detail

// The convolution `pc` (packed by the functions above) on `io`.  parallel: use the pool for the element-wise
// part and the small-row kernel (the caller is the only thread that is working); otherwise everything runs on
// the calling thread.
inline void run(Exec& ex, const PackedConv& pc, const ConvIO& io, bool parallel) {
  const int M = io.T, N = pc.oc, ic = pc.ic;
  if (M < 1) return;
  if (io.src_C < ic || io.dst_C < N) throw std::runtime_error("accel::run: row width smaller than the layer");
  if (reinterpret_cast<uintptr_t>(io.dst) & 3) throw std::runtime_error("accel::run: unaligned output");
  const bool acc = io.add != nullptr && io.add == io.dst && !io.post_first;  // residual already in place
  const bool post = !pc.bias_zero || io.post != Post::None || (io.add != nullptr && !acc);
  ThreadPool& pool = *ex.pool;
  const int threads = parallel ? pool.threads() : 1;
  Prof& pf = prof();
  const bool timed = pf.on && parallel;
  for (int si = 0; si < pc.nsub; ++si) {
    const PackedConv::Sub& s = pc.sub[si];
    if (s.c_off != 0 || s.ob_off != 0 || s.x_t < 1 || s.d_t < 1)
      throw std::runtime_error("accel::run: unsupported convolution geometry");
    const ptrdiff_t xs = ptrdiff_t(s.x_t) * io.src_C, ys = ptrdiff_t(s.d_t) * io.dst_C;
    float* C = io.dst + ptrdiff_t(s.d_0) * io.dst_C;
    const float* W = static_cast<const float*>(s.w);
    const size_t wk = size_t(ic) * size_t(N);  // floats of one tap
    for (int k = 0; k < s.K; ++k) {
      const ptrdiff_t ko = s.koff ? s.koff[k] : ptrdiff_t(k) * s.x_k;
      const float* A = io.src + (ptrdiff_t(s.x_0) + ko) * io.src_C;
      const bool accumulate = acc || k > 0;
      const double t0 = timed ? now_ms() : 0;
      if (pc.blas == kDense && M < ex.accel_small_rows) {
        const float* Wk = W + size_t(k) * wk;
        // strips of weight rows: about 192 KB each (L2 of one core), at least 4 per thread, 2 rows or more
        int tasks = int((size_t(N) * size_t(ic) * sizeof(float) + (size_t(192) << 10) - 1) / (size_t(192) << 10));
        if (tasks < threads * 4) tasks = threads * 4;
        if (tasks > N / 2) tasks = N / 2;
        if (tasks < 1) tasks = 1;
        if (threads <= 1) {
          for (int task = 0; task < tasks; ++task)
            detail::dot_rows(A, xs, Wk, ic, C, ys, M, int(int64_t(N) * task / tasks / 2 * 2),
                             task + 1 == tasks ? N : int(int64_t(N) * (task + 1) / tasks / 2 * 2), accumulate);
        } else {
          pool.parallel(tasks, [&](int task, int) {
            const int n0 = int(int64_t(N) * task / tasks / 2 * 2), n1 = task + 1 == tasks ? N : int(int64_t(N) * (task + 1) / tasks / 2 * 2);
            detail::dot_rows(A, xs, Wk, ic, C, ys, M, n0, n1, accumulate);
          });
        }
      } else {
        // 101 = CblasRowMajor, 111 = CblasNoTrans, 112 = CblasTrans
        const int tb = pc.blas == kConv ? 111 : 112, ldb = pc.blas == kConv ? N : ic;
        const float beta = accumulate ? 1.0f : 0.0f;
        std::lock_guard<std::mutex> one_at_a_time(gemm_mutex());
        if ((reinterpret_cast<uintptr_t>(A) & 3) == 0) {
          irn_cblas_sgemm(101, 111, tb, M, N, ic, 1.0f, A, int(xs), W + size_t(k) * wk, ldb, beta, C, int(ys));
        } else {
          // The engine accepts inputs at any byte address (rows of a mapped file); sgemm needs float alignment
          // (measured: wrong values in some rows otherwise).  Such inputs are small, so copy them in blocks.
          constexpr int kTmp = 16384;
          alignas(64) float tmp[kTmp];
          if (ic > kTmp) throw std::runtime_error("accel::run: unaligned input row too wide");
          const int rows = kTmp / ic;
          const char* a = reinterpret_cast<const char*>(A);
          for (int r0 = 0; r0 < M; r0 += rows) {
            const int mb = r0 + rows < M ? rows : M - r0;
            for (int r = 0; r < mb; ++r)
              std::memcpy(tmp + size_t(r) * ic, a + ptrdiff_t(r0 + r) * xs * ptrdiff_t(sizeof(float)), sizeof(float) * size_t(ic));
            irn_cblas_sgemm(101, 111, tb, mb, N, ic, 1.0f, tmp, ic, W + size_t(k) * wk, ldb, beta, C + ptrdiff_t(r0) * ys, int(ys));
          }
        }
        if (timed) {
          pf.gemm_ms += now_ms() - t0;
          pf.gflop += 2e-9 * M * double(N) * ic;
          ++pf.calls;
        }
        continue;
      }
      if (timed) pf.dot_ms += now_ms() - t0;
    }
    if (!post) continue;
    const double t1 = timed ? now_ms() : 0;
    int nt = threads;
    const int64_t cells = int64_t(M) * N;
    const int64_t grain = io.post == Post::Snake ? 4096 : 32768;  // elements per task worth a hand-off
    if (int64_t(nt) > cells / grain) nt = int(cells / grain);
    if (nt <= 1) {
      detail::post_rows(pc, s, io, 0, M, acc);
    } else {
      const int tasks = nt * 2 < M ? nt * 2 : (nt < M ? nt : M);
      pool.parallel(tasks, [&](int task, int) {
        detail::post_rows(pc, s, io, int(int64_t(M) * task / tasks), int(int64_t(M) * (task + 1) / tasks), acc);
      });
    }
    if (timed) pf.post_ms += now_ms() - t1;
  }
}

}  // namespace irn::accel
