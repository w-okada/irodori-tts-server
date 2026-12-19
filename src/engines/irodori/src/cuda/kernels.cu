// irodori: 自前の CUDA カーネル (宣言と説明は include/irn/cuda/kernels.hpp)。fp32 のみ。
// 和は「スレッドごとの部分和 → 木の形で合計」なので、逐次の和より丸め誤差が小さい。
#include "irn/cuda/kernels.hpp"
#include <stdexcept>
#include <string>

namespace irn::cuda::k {
namespace {

constexpr int kRowThreads = 128;

inline void check_launch() {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("cuda: kernel launch: ") + cudaGetErrorString(e));
}

// ブロック内の合計 (v は各スレッドの値)。blockDim は 2 のべき。
__device__ inline float block_sum(float v, float* sh) {
  const int t = threadIdx.x;
  sh[t] = v;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s) sh[t] += sh[t + s];
    __syncthreads();
  }
  return sh[0];
}
__device__ inline float block_max(float v, float* sh) {
  const int t = threadIdx.x;
  sh[t] = v;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s) sh[t] = fmaxf(sh[t], sh[t + s]);
    __syncthreads();
  }
  return sh[0];
}

__global__ void add_rms_affine_k(float* x, const float* y, const float* a, int n, float eps, const float* scale,
                                 const float* shift, float* out) {
  __shared__ float sh[kRowThreads];
  float* xr = x + size_t(blockIdx.x) * n;
  const float* yr = y ? y + size_t(blockIdx.x) * n : nullptr;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float v = xr[i];
    if (a) {
      v += yr ? a[i] * yr[i] : a[i];
      xr[i] = v;
    }
    acc += v * v;
  }
  if (!out) return;
  const float f = 1.0f / sqrtf(block_sum(acc, sh) / float(n) + eps);
  float* o = out + size_t(blockIdx.x) * n;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float v = xr[i] * f;
    if (scale) v *= scale[i];
    if (shift) v += shift[i];
    o[i] = v;
  }
}

// 1 スレッドが 1 つの (行, head) を受け持つ。hd は小さい (64) ので、和は 4 本に分けて足す。
__device__ inline void head_norm(const HeadNorm& p, int r, int h, int heads, int hd, float eps) {
  const float* s = p.src + size_t(r) * p.ld + p.off + h * hd;
  float* d = p.dst + size_t(r) * p.dld + h * hd;
  const float* w = p.w + h * hd;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (int i = 0; i < hd; i += 4) {
    a0 += s[i] * s[i];
    a1 += s[i + 1] * s[i + 1];
    a2 += s[i + 2] * s[i + 2];
    a3 += s[i + 3] * s[i + 3];
  }
  const float f = 1.0f / sqrtf(((a0 + a1) + (a2 + a3)) / float(hd) + eps);
  if (p.cs && h < heads / 2) {
    const float* cs = p.cs + size_t(r) * (hd / 2);
    const float* sn = p.sn + size_t(r) * (hd / 2);
    for (int i = 0; i < hd; i += 2) {
      const float x = s[i] * f * w[i], y = s[i + 1] * f * w[i + 1];
      const float c = cs[i / 2], sv = sn[i / 2];
      d[i] = x * c - y * sv;
      d[i + 1] = x * sv + y * c;
    }
  } else {
    for (int i = 0; i < hd; ++i) d[i] = s[i] * f * w[i];
  }
}

__global__ void qkv_k(HeadNorm q, HeadNorm k, ColCopy v, int rows, int heads, int hd, float eps) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t per = size_t(rows) * heads;
  if (idx >= 3 * per) return;
  const int kind = int(idx / per);
  const int r = int((idx % per) / heads), h = int(idx % heads);
  if (kind == 0) {
    if (q.dst) head_norm(q, r, h, heads, hd, eps);
  } else if (kind == 1) {
    if (k.dst) head_norm(k, r, h, heads, hd, eps);
  } else if (v.dst) {
    const float* s = v.src + size_t(r) * v.ld + v.off + h * hd;
    float* d = v.dst + size_t(r) * v.dld + h * hd;
    for (int i = 0; i < hd; ++i) d[i] = s[i];
  }
}

__global__ void ctx_scatter_k(const float* src, int rows, int blocks, int heads, int hd, const float* w, const float* cs,
                              const float* sn, float eps, float* kdst, float* vdst, size_t bstride) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t per = size_t(rows) * blocks * heads;
  if (idx >= 2 * per) return;
  const int kind = int(idx / per);
  const size_t j = idx % per;
  const int h = int(j % heads), b = int((j / heads) % blocks), r = int(j / (size_t(heads) * blocks));
  const int dim = heads * hd;
  if (kind == 0) {
    HeadNorm p;
    p.src = src;
    p.ld = blocks * 2 * dim;
    p.off = b * 2 * dim;
    p.w = w + size_t(b) * dim;
    p.cs = cs;
    p.sn = sn;
    p.dst = kdst + size_t(b) * bstride;
    p.dld = dim;
    head_norm(p, r, h, heads, hd, eps);
  } else {
    const float* s = src + size_t(r) * blocks * 2 * dim + b * 2 * dim + dim + h * hd;
    float* d = vdst + size_t(b) * bstride + size_t(r) * dim + h * hd;
    for (int i = 0; i < hd; ++i) d[i] = s[i];
  }
}

__global__ void softmax_rows_k(float* x, int n) {
  __shared__ float sh[kRowThreads];
  float* r = x + size_t(blockIdx.x) * n;
  float m = -INFINITY;
  for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, r[i]);
  m = block_max(m, sh);
  __syncthreads();
  float acc = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float e = expf(r[i] - m);
    r[i] = e;
    acc += e;
  }
  const float inv = 1.0f / block_sum(acc, sh);
  for (int i = threadIdx.x; i < n; i += blockDim.x) r[i] *= inv;
}

__global__ void mul_sigmoid_k(float* x, const float* g, int ldg, int rows, int n) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size_t(rows) * n) return;
  const size_t r = idx / n, i = idx % n;
  x[idx] *= 1.0f / (1.0f + expf(-g[r * ldg + i]));
}

__global__ void swiglu_k(const float* m, int ld, int rows, int n, float* out) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size_t(rows) * n) return;
  const size_t r = idx / n, i = idx % n;
  const float a = m[r * ld + i];
  out[idx] = a / (1.0f + expf(-a)) * m[r * ld + n + i];
}

__global__ void bias_euler_k(float* vel, const float* bias, const float* x, const float* mix, float* xn, int rows, int latent,
                             int heads) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size_t(rows) * latent) return;
  const size_t r = idx / latent, l = idx % latent;
  float* v = vel + r * size_t(latent) * heads;
  float acc = x[idx];
  for (int j = 0; j < heads; ++j) {
    const float t = v[j * latent + l] + bias[j * latent + l];
    v[j * latent + l] = t;
    acc += mix[j] * t;
  }
  xn[idx] = acc;
}

__global__ void add_layer_norm_k(float* x, const float* y, int n, float eps, const float* w, float* out) {
  __shared__ float sh[kRowThreads];
  float* xr = x + size_t(blockIdx.x) * n;
  const float* yr = y ? y + size_t(blockIdx.x) * n : nullptr;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float v = xr[i];
    if (yr) {
      v += yr[i];
      xr[i] = v;
    }
    acc += v;
  }
  if (!out) return;
  const float mean = block_sum(acc, sh) / float(n);
  __syncthreads();
  acc = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float d = xr[i] - mean;
    acc += d * d;
  }
  const float f = 1.0f / sqrtf(block_sum(acc, sh) / float(n) + eps);
  float* o = out + size_t(blockIdx.x) * n;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float v = (xr[i] - mean) * f;
    if (w) v *= w[i];
    o[i] = v;
  }
}

// 1 スレッドが 1 つの (行, q か k, head, i < hd/2) の組を回す
__global__ void rope_half_k(float* x, int ld, int rows, int heads, int hd, const float* cs, const float* sn, float qscale) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int half = hd / 2;
  const size_t per_row = size_t(2) * heads * half;
  if (idx >= per_row * rows) return;
  const size_t r = idx / per_row;
  const int j = int(idx % per_row);
  const int i = j % half, hh = j / half;  // hh: 0 .. 2*heads-1 (前半が q、後半が k)
  float* p = x + r * ld + size_t(hh) * hd + i;
  const float c = cs[r * half + i], sv = sn[r * half + i];
  const float a = p[0], b = p[half];
  float u = a * c - b * sv, v = b * c + a * sv;
  if (hh < heads) {
    u *= qscale;
    v *= qscale;
  }
  p[0] = u;
  p[half] = v;
}

__global__ void softmax_rows_band_k(float* x, int n, int period, int window) {
  __shared__ float sh[kRowThreads];
  float* r = x + size_t(blockIdx.x) * n;
  const int c = int(blockIdx.x % unsigned(period));
  const int lo = max(0, c - window), hi = min(n - 1, c + window);
  float m = -INFINITY;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    if (i >= lo && i <= hi) m = fmaxf(m, r[i]);
  m = block_max(m, sh);
  __syncthreads();
  float acc = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float e = (i >= lo && i <= hi) ? expf(r[i] - m) : 0.0f;
    r[i] = e;
    acc += e;
  }
  const float inv = 1.0f / block_sum(acc, sh);
  for (int i = threadIdx.x; i < n; i += blockDim.x) r[i] *= inv;
}

__global__ void gelu_gate_k(const float* m, int ld, int rows, int n, float* out) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size_t(rows) * n) return;
  const size_t r = idx / n, i = idx % n;
  const float a = m[r * ld + i];
  // Φ(a) = erfc(-a / sqrt(2)) / 2  (負の大きな a でも桁落ちしない)
  out[idx] = a * (0.5f * erfcf(-a * 0.70710678118654752440f)) * m[r * ld + n + i];
}

__global__ void bias_act_k(float* x, const float* bias, int rows, int n, bool silu) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size_t(rows) * n) return;
  float v = x[idx];
  if (bias) v += bias[idx % n];
  if (silu) v = v / (1.0f + expf(-v));
  x[idx] = v;
}

inline unsigned blocks_for(size_t n, unsigned per) { return unsigned((n + per - 1) / per); }

}  // namespace

void add_rms_affine(cudaStream_t s, float* x, const float* y, const float* a, int rows, int n, float eps, const float* scale,
                    const float* shift, float* out) {
  if (rows <= 0) return;
  add_rms_affine_k<<<rows, kRowThreads, 0, s>>>(x, y, a, n, eps, scale, shift, out);
  check_launch();
}
void qkv(cudaStream_t s, const HeadNorm& q, const HeadNorm& k, const ColCopy& v, int rows, int heads, int hd, float eps) {
  if (rows <= 0) return;
  qkv_k<<<blocks_for(size_t(rows) * heads * 3, 128), 128, 0, s>>>(q, k, v, rows, heads, hd, eps);
  check_launch();
}
void ctx_scatter(cudaStream_t s, const float* src, int rows, int blocks, int heads, int hd, const float* w, const float* cs,
                 const float* sn, float eps, float* kdst, float* vdst, size_t bstride) {
  if (rows <= 0) return;
  ctx_scatter_k<<<blocks_for(size_t(rows) * blocks * heads * 2, 128), 128, 0, s>>>(src, rows, blocks, heads, hd, w, cs, sn, eps,
                                                                                    kdst, vdst, bstride);
  check_launch();
}
void softmax_rows(cudaStream_t s, float* x, size_t rows, int n) {
  if (rows == 0 || n <= 0) return;
  softmax_rows_k<<<unsigned(rows), kRowThreads, 0, s>>>(x, n);
  check_launch();
}
void mul_sigmoid(cudaStream_t s, float* x, const float* g, int ldg, int rows, int n) {
  if (rows <= 0) return;
  mul_sigmoid_k<<<blocks_for(size_t(rows) * n, 256), 256, 0, s>>>(x, g, ldg, rows, n);
  check_launch();
}
void swiglu(cudaStream_t s, const float* m, int ld, int rows, int n, float* out) {
  if (rows <= 0) return;
  swiglu_k<<<blocks_for(size_t(rows) * n, 256), 256, 0, s>>>(m, ld, rows, n, out);
  check_launch();
}
void bias_euler(cudaStream_t s, float* vel, const float* bias, const float* x, const float* mix, float* xn, int rows, int latent,
                int heads) {
  if (rows <= 0) return;
  bias_euler_k<<<blocks_for(size_t(rows) * latent, 256), 256, 0, s>>>(vel, bias, x, mix, xn, rows, latent, heads);
  check_launch();
}

void add_layer_norm(cudaStream_t s, float* x, const float* y, int rows, int n, float eps, const float* w, float* out) {
  if (rows <= 0) return;
  add_layer_norm_k<<<rows, kRowThreads, 0, s>>>(x, y, n, eps, w, out);
  check_launch();
}
void rope_half(cudaStream_t s, float* x, int ld, int rows, int heads, int hd, const float* cs, const float* sn, float qscale) {
  if (rows <= 0) return;
  rope_half_k<<<blocks_for(size_t(rows) * heads * hd, 256), 256, 0, s>>>(x, ld, rows, heads, hd, cs, sn, qscale);
  check_launch();
}
void softmax_rows_band(cudaStream_t s, float* x, size_t rows, int n, int period, int window) {
  if (rows == 0 || n <= 0) return;
  softmax_rows_band_k<<<unsigned(rows), kRowThreads, 0, s>>>(x, n, period, window);
  check_launch();
}
void gelu_gate(cudaStream_t s, const float* m, int ld, int rows, int n, float* out) {
  if (rows <= 0) return;
  gelu_gate_k<<<blocks_for(size_t(rows) * n, 256), 256, 0, s>>>(m, ld, rows, n, out);
  check_launch();
}
void bias_act(cudaStream_t s, float* x, const float* bias, int rows, int n, bool silu) {
  if (rows <= 0) return;
  bias_act_k<<<blocks_for(size_t(rows) * n, 256), 256, 0, s>>>(x, bias, rows, n, silu);
  check_launch();
}

}  // namespace irn::cuda::k
