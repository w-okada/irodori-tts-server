// irodori: DACVAE デコーダ (CUDA 版) 用の自前カーネルの呼び出し口 (実装は src/cuda/dec_kernels.cu)。
// どれもストリームに積むだけで、終わるのを待たない。fp32 のみ。
//
// 活性は「1 列 = 1 時刻、C チャネル」(列優先の [C][列数] = 行優先の [列数][C]) で持つ。畳み込みの入力は
// 「並べ替えた列」に置く (Layout): 膨張 d の畳み込みを膨張 1 として計算できるよう、時刻 t を d で割った余りごとに
// まとめ、まとまりの前後に P 列の 0 を挟む。
//   時刻 t の列 = P + (t % d) * (n0 + P) + t / d      (n0 = ceil(T / d)、全体で P + d * (n0 + P) 列)
// 畳み込みの出力は、同じ並びから先頭の P 列を除いたもの (列 = (t % d) * (n0 + P) + t / d)。
#pragma once
#include <cuda_runtime_api.h>

namespace irn::cuda::k {

struct DecLayout {
  int d = 1, P = 0, n0 = 0, T = 0;
  static DecLayout make(int T, int d, int P) {
    DecLayout l;
    l.d = d;
    l.P = P;
    l.T = T;
    l.n0 = (T + d - 1) / d;
    return l;
  }
  int cols() const { return P + d * (n0 + P); }  // 入力側 (0 の列を含む)
  int out_cols() const { return cols() - 2 * P; }  // 畳み込みの出力側 (k = 2P + 1)
};

// 残差の加算・バイアス・Snake・並べ替えを 1 回で。時刻 t (< out.T)、チャネル c について
//   v = x[t][c] + (z ? z[zcol(t)][c] : 0) + (bias ? bias[c] : 0)
//   store なら x[t][c] = v
//   dst[col(t)][c] = a ? v + ia[c] * sin(a[c] * v)^2 : v        (0 の列には 0 を書く)
// x は時刻順の [T][C]。z は zl の「出力側」の並び (zcol(t) = (t % d) * (n0 + P) + t / d)。dst は out の入力側の並び。
void dec_res_snake(cudaStream_t s, float* x, const float* z, const DecLayout& zl, const float* bias, bool store,
                   const float* a, const float* ia, float* dst, const DecLayout& out, int C);

// その場で y[j][c] = snake(y[j][c] + bias[c]) (j < cols)
void dec_bias_snake(cudaStream_t s, float* y, const float* bias, const float* a, const float* ia, size_t cols, int C);

// 最後の畳み込み (C → 1、k = K) と tanh: out[t] = tanh(bias + sum_{k, c} w[k * C + c] * src[(t + k) * C + c])  (t < T)
// src は前後に K/2 列の 0 を置いた [T + K - 1][C]。
void dec_final(cudaStream_t s, const float* src, const float* w, float bias, int T, int C, int K, float* out);

// 最後の Snake (dec_res_snake と同じ v に掛ける。store はしない)・畳み込み・tanh をまとめたもの。
//   out[t] = tanh(wb + sum_{k, c} w[k * C + c] * snake(v[t + k - K/2][c]))   (範囲外の時刻は 0)
// 共有メモリに載らない形 (C が大きい) では何もせず false を返す。
bool dec_snake_final(cudaStream_t s, const float* x, const float* z, const DecLayout& zl, const float* bias, const float* a,
                     const float* ia, const float* w, float wb, int T, int C, int K, float* out);

}  // namespace irn::cuda::k
