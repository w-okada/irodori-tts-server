// irodori: cuBLAS で行う演算 (全結合、注意の内積と重みつき和)。行列は行優先で持つ。
// cuBLAS は列優先なので、行優先の [rows][cols] を「列優先の [cols][rows] (転置)」として渡す。
#pragma once
#include "irn/cuda/core.hpp"
#include "irn/cuda/kernels.hpp"

namespace irn::cuda {

// 全結合 y = x W^T。重み [out][in] (行優先) は、読み込むときに転置してデバイスに置く (cuBLAS に転置を頼むより
// 行列積が 1〜2 割速い)。複数の層を行方向につなげて 1 回の行列積にできる (同じ入力を使う層どうし)。
struct Dense {
  DevBuf w;  // [in][out] (行優先) = 列優先の [out][in]
  int in = 0, out = 0;
  // parts: つなげる重み (どれも [out_i][in])
  void load(Context& cx, const std::vector<const TensorView*>& parts) {
    in = int(parts.at(0)->shape.at(1));
    out = 0;
    for (const TensorView* t : parts) {
      if (t->shape.size() != 2 || int(t->shape[1]) != in) throw std::runtime_error("Dense: shape mismatch");
      out += int(t->shape[0]);
    }
    DevBuf raw;
    raw.ensure(size_t(out) * in);
    w.ensure(size_t(out) * in);
    size_t off = 0;
    for (const TensorView* t : parts) {
      cu(cudaMemcpyAsync(raw.p + off, t->data, t->size() * sizeof(float), cudaMemcpyHostToDevice, cx.stream), "upload weight");
      off += t->size();
    }
    const float one = 1.0f, zero = 0.0f;
    cb(cublasSgeam(cx.blas, CUBLAS_OP_T, CUBLAS_OP_N, out, in, &one, raw.p, in, &zero, w.p, out, w.p, out), "sgeam");
    cx.sync();  // raw を解放する前に終わらせる (ページ固定でないメモリからの転送は呼び出し中に済んでいる)
  }
  // y[r][0..out) = x[r][0..in) W^T。ldx / ldy は x / y の 1 行の要素数 (in / out 以上)。
  // beta = 1 にすると y に足し込む (y += x W^T)。
  void forward(Context& cx, const float* x, int ldx, int rows, float* y, int ldy, float beta = 0.0f) const {
    if (rows <= 0) return;
    const float one = 1.0f;
    // 列優先で Y' [out][rows] = W' [out][in] * X' [in][rows]
    cb(cublasSgemm(cx.blas, CUBLAS_OP_N, CUBLAS_OP_N, out, rows, in, &one, w.p, out, x, ldx, &beta, y, ldy), "sgemm");
  }
};

// 注意 (head ごと、まとめて 1 回の呼び出し)。q [S][heads*hd]、k / v [T][heads*hd] (どれも 1 行が heads*hd 個、
// head h は列 h*hd から)。scores [heads][S][T] は作業用、o [S][heads*hd] が softmax(q k^T) v。
// head ごとの行列は「先頭が h*hd だけずれ、1 列の間隔が heads*hd」の形でそのまま cuBLAS に渡す (並べ替えない)。
inline void attention(Context& cx, const float* q, const float* k, const float* v, int S, int T, int heads, int hd, float* scores,
                      float* o) {
  if (S <= 0 || T <= 0) return;
  const float one = 1.0f, zero = 0.0f;
  const int dim = heads * hd;
  // scores_h' [T][S] = K_h' [hd][T]^T * Q_h' [hd][S]
  cb(cublasSgemmStridedBatched(cx.blas, CUBLAS_OP_T, CUBLAS_OP_N, T, S, hd, &one, k, dim, hd, q, dim, hd, &zero, scores, T,
                               (long long)S * T, heads),
     "sgemmStridedBatched (scores)");
  cx.mark("attn scores");
  k::softmax_rows(cx.stream, scores, size_t(heads) * S, T);
  cx.mark("softmax");
  // O_h' [hd][S] = V_h' [hd][T] * P_h' [T][S]
  cb(cublasSgemmStridedBatched(cx.blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, S, T, &one, v, dim, hd, scores, T, (long long)S * T, &zero,
                               o, dim, hd, heads),
     "sgemmStridedBatched (values)");
  cx.mark("attn values");
}

// 同じ注意を、q / k / v / o の 1 行の要素数 (ld) を別々に取れる形で (広いバッファの一部の列をそのまま使う)。
// S 個の問い合わせと S 個の相手 (自己注意)。window >= 0 なら |i - j| <= window の相手だけを見る。
inline void self_attention(Context& cx, const float* q, int ldq, const float* k, int ldk, const float* v, int ldv, int S, int heads,
                           int hd, int window, float* scores, float* o, int ldo) {
  if (S <= 0) return;
  const float one = 1.0f, zero = 0.0f;
  cb(cublasSgemmStridedBatched(cx.blas, CUBLAS_OP_T, CUBLAS_OP_N, S, S, hd, &one, k, ldk, hd, q, ldq, hd, &zero, scores, S,
                               (long long)S * S, heads),
     "sgemmStridedBatched (scores)");
  cx.mark("attn scores");
  if (window >= 0 && S > window + 1) k::softmax_rows_band(cx.stream, scores, size_t(heads) * S, S, S, window);
  else k::softmax_rows(cx.stream, scores, size_t(heads) * S, S);
  cx.mark("softmax");
  cb(cublasSgemmStridedBatched(cx.blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, S, S, &one, v, ldv, hd, scores, S, (long long)S * S, &zero, o,
                               ldo, hd, heads),
     "sgemmStridedBatched (values)");
  cx.mark("attn values");
}

}  // namespace irn::cuda
