// irodori: DACVAE デコーダ (CUDA 版) 用の自前カーネル (宣言と説明は include/irn/cuda/dec_kernels.hpp)。fp32 のみ。
#include "irn/cuda/dec_kernels.hpp"
#include <stdexcept>
#include <string>

namespace irn::cuda::k {
namespace {

inline void check_launch() {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("cuda: kernel launch: ") + cudaGetErrorString(e));
}
inline void check_total(size_t total) {
  if (total > size_t(0xffffff00u)) throw std::runtime_error("decoder kernel: too many elements for one launch");
}
inline unsigned blocks_for(size_t n, unsigned per) { return unsigned((n + per - 1) / per); }

__device__ inline float snake(float v, float a, float ia) {
  const float s = sinf(a * v);
  return v + ia * (s * s);
}

struct Lay {
  int d, P, n0, T;
};

__global__ void dec_res_snake_k(float* x, const float* z, Lay zl, const float* bias, bool store, const float* a,
                                const float* ia, float* dst, Lay o, int C, unsigned total) {
  // 添字は 32 ビットで足りる (呼び出し側で確かめる)。64 ビットの割り算は GPU では遅い
  const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int j = int(idx / unsigned(C)), c = int(idx - unsigned(j) * unsigned(C));
  const int jj = j - o.P;
  int t = -1;
  if (jj >= 0) {
    if (o.d == 1) {
      if (jj < o.T) t = jj;
    } else {
      const int span = o.n0 + o.P, r = jj / span, q = jj - r * span;
      if (q < o.n0) {
        const int tt = q * o.d + r;
        if (tt < o.T) t = tt;
      }
    }
  }
  if (t < 0) {
    dst[idx] = 0.0f;
    return;
  }
  const size_t xi = size_t(t) * C + c;
  float v = x[xi];
  if (z) {
    const size_t zc = zl.d == 1 ? size_t(t) : size_t(t % zl.d) * size_t(zl.n0 + zl.P) + size_t(t / zl.d);
    v += z[zc * C + c];
  }
  if (bias) v += bias[c];
  if (store) x[xi] = v;
  dst[idx] = a ? snake(v, a[c], ia[c]) : v;
}

__global__ void dec_bias_snake_k(float* y, const float* bias, const float* a, const float* ia, int C, unsigned total) {
  const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % unsigned(C));
  y[idx] = snake(y[idx] + bias[c], a[c], ia[c]);
}

// 1 スレッド = 1 サンプル。和は 4 本に分けて丸め誤差を抑える。
__global__ void dec_final_k(const float* src, const float* w, float bias, int T, int C, int n, float* out) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  const float* p = src + size_t(t) * C;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  int i = 0;
  for (; i + 3 < n; i += 4) {
    s0 = fmaf(w[i], p[i], s0);
    s1 = fmaf(w[i + 1], p[i + 1], s1);
    s2 = fmaf(w[i + 2], p[i + 2], s2);
    s3 = fmaf(w[i + 3], p[i + 3], s3);
  }
  for (; i < n; ++i) s0 = fmaf(w[i], p[i], s0);
  out[t] = tanhf(((s0 + s1) + (s2 + s3)) + bias);
}

// 最後の Snake・畳み込み (C → 1)・tanh を 1 回で。1 ブロック = 連続する kFinOut サンプル。
// まず必要な (kFinOut + K - 1) 列ぶんの Snake の出力を共有メモリに作り (グローバルメモリは 1 回ずつしか読まない)、
// 各サンプルの積和を 4 スレッドに分けて計算する。
constexpr int kFinOut = 64, kFinThreads = 256;
__global__ void dec_snake_final_k(const float* x, const float* z, Lay zl, const float* bias, const float* a, const float* ia,
                                  const float* w, float wb, int T, int C, int K, float* out) {
  extern __shared__ float sh[];
  const int n = C * K, tile = (kFinOut + K - 1) * C;
  float* ts = sh;            // [kFinOut + K - 1][C]
  float* ws = sh + tile;     // [K][C]
  float* ps = ws + n;        // [kFinThreads]
  const int t0 = blockIdx.x * kFinOut, tid = threadIdx.x;
  for (int i = tid; i < n; i += kFinThreads) ws[i] = w[i];
  for (int i = tid; i < tile; i += kFinThreads) {
    const int col = i / C, c = i - col * C, t = t0 + col - K / 2;
    float v = 0.0f;
    if (t >= 0 && t < T) {
      v = x[size_t(t) * C + c];
      if (z) {
        const size_t zc = zl.d == 1 ? size_t(t) : size_t(t % zl.d) * size_t(zl.n0 + zl.P) + size_t(t / zl.d);
        v += z[zc * C + c];
      }
      if (bias) v += bias[c];
      v = snake(v, a[c], ia[c]);
    }
    ts[i] = v;
  }
  __syncthreads();
  const int o = tid >> 2, q = tid & 3;
  const int lo = (n * q) / 4, hi = (n * (q + 1)) / 4;
  const float* p = ts + o * C;
  float s0 = 0.0f, s1 = 0.0f;
  int i = lo;
  for (; i + 1 < hi; i += 2) {
    s0 = fmaf(ws[i], p[i], s0);
    s1 = fmaf(ws[i + 1], p[i + 1], s1);
  }
  if (i < hi) s0 = fmaf(ws[i], p[i], s0);
  ps[tid] = s0 + s1;
  __syncthreads();
  if (q == 0 && t0 + o < T) out[t0 + o] = tanhf(((ps[tid] + ps[tid + 1]) + (ps[tid + 2] + ps[tid + 3])) + wb);
}

}  // namespace

bool dec_snake_final(cudaStream_t s, const float* x, const float* z, const DecLayout& zl, const float* bias, const float* a,
                     const float* ia, const float* w, float wb, int T, int C, int K, float* out) {
  const size_t shared = (size_t(kFinOut + K - 1) * C + size_t(C) * K + kFinThreads) * sizeof(float);
  if (shared > 40 * 1024) return false;  // 共有メモリに載らない形 (呼び出し側は dec_res_snake + dec_final を使う)
  if (T <= 0) return true;
  const Lay z2{zl.d, zl.P, zl.n0, zl.T};
  dec_snake_final_k<<<blocks_for(size_t(T), kFinOut), kFinThreads, shared, s>>>(x, z, z2, bias, a, ia, w, wb, T, C, K, out);
  check_launch();
  return true;
}

void dec_res_snake(cudaStream_t s, float* x, const float* z, const DecLayout& zl, const float* bias, bool store,
                   const float* a, const float* ia, float* dst, const DecLayout& out, int C) {
  const size_t total = size_t(out.cols()) * size_t(C);
  if (!total) return;
  check_total(total);
  const Lay z2{zl.d, zl.P, zl.n0, zl.T}, o2{out.d, out.P, out.n0, out.T};
  dec_res_snake_k<<<blocks_for(total, 256), 256, 0, s>>>(x, z, z2, bias, store, a, ia, dst, o2, C, unsigned(total));
  check_launch();
}

void dec_bias_snake(cudaStream_t s, float* y, const float* bias, const float* a, const float* ia, size_t cols, int C) {
  const size_t total = cols * size_t(C);
  if (!total) return;
  check_total(total);
  dec_bias_snake_k<<<blocks_for(total, 256), 256, 0, s>>>(y, bias, a, ia, C, unsigned(total));
  check_launch();
}

void dec_final(cudaStream_t s, const float* src, const float* w, float bias, int T, int C, int K, float* out) {
  if (T <= 0) return;
  dec_final_k<<<blocks_for(size_t(T), 128), 128, 0, s>>>(src, w, bias, T, C, C * K, out);
  check_launch();
}

}  // namespace irn::cuda::k
