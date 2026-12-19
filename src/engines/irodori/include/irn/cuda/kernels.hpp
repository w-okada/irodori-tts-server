// irodori: 自前の CUDA カーネルの呼び出し口 (実装は src/cuda/kernels.cu、nvcc でコンパイルする)。
// どれもストリームに積むだけで、終わるのを待たない。行列は行優先 (row-major) で、`ld` は 1 行の要素数
// (幅より大きくてよい。広いバッファの一部の列を読み書きできる)。
#pragma once
#include <cuda_runtime_api.h>

namespace irn::cuda::k {

// x[r][i] += a[i] * (y ? y[r][i] : 1) のあと、out[r][i] = x[r][i] * rsqrt(mean_i x[r]^2 + eps) * scale[i] + shift[i]。
// a が nullptr なら足さない。scale / shift が nullptr なら 1 / 0。out が nullptr なら正規化しない。
// (残差の加算と次の RMSNorm + AdaLN の適用、バイアスの加算と RMSNorm をまとめたもの)
void add_rms_affine(cudaStream_t s, float* x, const float* y, const float* a, int rows, int n, float eps, const float* scale,
                    const float* shift, float* out);

// head ごとの RMSNorm と回転位置符号 (RoPE)。src[r][off + h*hd + d] → dst[r][h*hd + d]。
//   t = src * rsqrt(mean_d src^2 + eps) * w[h][d]。cs / sn (各 [rows][hd/2]) があれば、前半の head だけ
//   (t[2i], t[2i+1]) を角度 pos[r] * inv[i] だけ回す。
struct HeadNorm {
  const float* src;
  int ld, off;
  const float* w;  // [heads][hd]
  const float *cs, *sn;
  float* dst;
  int dld;
};
// 列の写し: src[r][off + i] → dst[r][i] (i < n)
struct ColCopy {
  const float* src;
  int ld, off, n;
  float* dst;
  int dld;
};
// 自己注意の q / k の正規化と v の写しを 1 回で (q、k、v のどれも dst が nullptr なら飛ばす)
void qkv(cudaStream_t s, const HeadNorm& q, const HeadNorm& k, const ColCopy& v, int rows, int heads, int hd, float eps);

// 文脈の射影を全ブロックぶん並べ替える: src[r][b*2*dim + (k: 0 | v: dim) + j] →
//   kdst[b*bstride + r*dim + j] (head ごとに RMSNorm * w[b][h][d]、cs / sn があれば RoPE)、vdst[同] (写し)
void ctx_scatter(cudaStream_t s, const float* src, int rows, int blocks, int heads, int hd, const float* w, const float* cs,
                 const float* sn, float eps, float* kdst, float* vdst, size_t bstride);

// 行ごとの softmax (その場で)。x: [rows][n]
void softmax_rows(cudaStream_t s, float* x, size_t rows, int n);

// x[r][i] *= sigmoid(g[r*ldg + i])
void mul_sigmoid(cudaStream_t s, float* x, const float* g, int ldg, int rows, int n);

// SwiGLU の中身: out[r][i] = silu(m[r*ld + i]) * m[r*ld + n + i]
void swiglu(cudaStream_t s, const float* m, int ld, int rows, int n, float* out);

// vel[r][o] += bias[o]、xn[r][l] = x[r][l] + sum_j mix[j] * vel[r][j*latent + l]  (j < heads。out_dim = heads * latent)
void bias_euler(cudaStream_t s, float* vel, const float* bias, const float* x, const float* mix, float* xn, int rows, int latent,
                int heads);

// ---- 本文エンコーダ (ModernBERT) と後段で使うもの ----

// x[r][i] += y[r][i] (y があれば) のあと、バイアスなしの LayerNorm:
//   out[r][i] = (x[r][i] - mean_r) * rsqrt(var_r + eps) * w[i]  (w が nullptr なら 1)。out は x と同じでもよい。
void add_layer_norm(cudaStream_t s, float* x, const float* y, int rows, int n, float eps, const float* w, float* out);

// 「前半 / 後半」型の RoPE をその場で掛ける。x[r] の先頭 heads*hd 個が q、次の heads*hd 個が k (1 行は ld 個)。
// head ごとに (t[i], t[i + hd/2]) を角度 pos[r] * inv[i] だけ回す。cs / sn: [rows][hd/2]。q には qscale も掛ける。
void rope_half(cudaStream_t s, float* x, int ld, int rows, int heads, int hd, const float* cs, const float* sn, float qscale);

// 行ごとの softmax (その場で)。行 r は「r % period 番目の問い合わせ」で、相手 j は |j - r % period| <= window の
// ものだけを見る (それ以外の確率は 0)。局所注意用。
void softmax_rows_band(cudaStream_t s, float* x, size_t rows, int n, int period, int window);

// out[r][i] = gelu(m[r*ld + i]) * m[r*ld + n + i]  (gelu は erf 版: x * Φ(x))
void gelu_gate(cudaStream_t s, const float* m, int ld, int rows, int n, float* out);

// x[r][i] += bias[i] (bias があれば)。silu なら続けて x = x * sigmoid(x)。
void bias_act(cudaStream_t s, float* x, const float* bias, int rows, int n, bool silu);

}  // namespace irn::cuda::k
