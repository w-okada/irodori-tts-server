// irodori: DACVAE デコーダ (Direct3D 12 版) 用のコンピュートシェーダーと、その呼び出し口。fp32 のみ。
//
// 活性は「1 行 = 1 時刻、C チャネル」の行優先の [列数][C] で持つ (CUDA 版 cuda/dec_kernels.hpp と同じ考え方)。
// 畳み込みの入力は「並べ替えた列」に置く (DecLayout): 膨張 d の畳み込みを膨張 1 として計算できるよう、時刻 t を
// d で割った余りごとにまとめ、まとまりの前後に P 列の 0 を挟む。
//   時刻 t の列 = P + (t % d) * (n0 + P) + t / d      (n0 = ceil(T / d)、全体で P + d * (n0 + P) 列)
// 畳み込みの出力は、同じ並びから先頭の P 列を除いたもの (列 = (t % d) * (n0 + P) + t / d)。
// C は 4 の倍数。シェーダーは float4 単位で読み書きする。要素の通し番号は 32 ビット (呼び出し口で確かめる)。
// 添字の決まり (kernels.hpp と同じ): 通し番号は範囲に丸めてから使い、条件つきの読み出しは添字も条件つきにする。
#pragma once
#include "irn/dx/core.hpp"

namespace irn::dx::dk {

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
  int cols() const { return P + d * (n0 + P); }    // 入力側 (0 の列を含む)
  int out_cols() const { return cols() - 2 * P; }  // 畳み込みの出力側 (k = 2P + 1)
};

// sin(u)^2。HLSL の sin は精度の決まりがゆるく GPU ごとに違うので、既定では自前で計算する:
// u を pi/2 の整数倍 k と余り r (|r| <= pi/4) に分け (pi/2 は 3 つに分けて引く)、sin(r) を多項式で求めて、
// k が偶数なら sin(r)^2、奇数なら 1 - sin(r)^2。|u| が 1 万程度までは float32 の丸め程度の誤差に収まる。
// native なら HLSL の sin をそのまま使う (調査用)。
inline std::string sin2_source(bool native) {
  if (native) return "float4 sin2(float4 u) { const float4 s = sin(u); return s * s; }\n";
  return R"(
float4 sin2(float4 u) {
  precise float4 k = floor(u * 0.63661977236758134 + 0.5);
  precise float4 r = u - k * 1.5703125;
  r = r - k * 4.837512969970703125e-4;
  r = r - k * 7.54978995489188216e-8;
  const float4 q = r * r;
  const float4 p = r + r * q * (-0.16666666666666666 + q * (8.3333333333333332e-3 + q * (-1.9841269841269841e-4 + q * 2.7557319223985893e-6)));
  const float4 s2 = p * p;
  const float4 odd = abs(k - 2.0 * floor(k * 0.5));
  return odd > 0.5 ? 1.0 - s2 : s2;
}
)";
}

// 残差の加算・バイアス・Snake・並べ替えを 1 回で。時刻 t (< OT)、チャネル c について
//   v = x[t][c] + (FLAGS 1: z[zcol(t)][c]) + (FLAGS 2: bias[c])
//   FLAGS 4 なら x[t][c] = v
//   dst[col(t)][c] = FLAGS 8 ? v + ia[c] * sin(a[c] * v)^2 : v        (0 の列には 0 を書く)
// 1 スレッド = float4 1 個。通し番号 = id.y * ROWLEN + id.x。
inline std::string res_snake_source(bool native_sin) {
  return R"(
cbuffer C : register(b0) {
  uint C4, COLS, OD, OP;
  uint ON0, OT, ZD, ZSPAN;
  uint FLAGS, ROWLEN;
}
StructuredBuffer<float4> BIAS : register(t0);
StructuredBuffer<float4> A : register(t1);
StructuredBuffer<float4> IA : register(t2);
RWStructuredBuffer<float4> X : register(u0);
RWStructuredBuffer<float4> Z : register(u1);
RWStructuredBuffer<float4> DST : register(u2);
)" + sin2_source(native_sin) + R"([numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  const uint total = COLS * C4;
  const uint raw = id.y * ROWLEN + id.x;
  const bool valid = raw < total;
  const uint idx = min(raw, total - 1);
  const uint j = idx / C4, c = idx - j * C4;
  // 列 j → 時刻 t (0 の列なら has = false)
  bool has = false;
  uint t = 0;
  if (j >= OP) {
    const uint jj = j - OP;
    if (OD == 1) {
      has = jj < OT;
      t = jj;
    } else {
      const uint span = ON0 + OP, r = jj / span, q = jj - r * span;
      t = q * OD + r;
      has = q < ON0 && t < OT;
    }
  }
  t = has ? t : 0;
  const uint xi = t * C4 + c;
  float4 v = X[xi];
  const bool hz = has && (FLAGS & 1) != 0;
  const uint zc = ZD == 1 ? t : (t % ZD) * ZSPAN + t / ZD;
  const float4 zv = Z[hz ? zc * C4 + c : 0];
  if (FLAGS & 1) v += zv;
  const float4 bv = BIAS[(FLAGS & 2) ? c : 0];
  if (FLAGS & 2) v += bv;
  if (valid && has && (FLAGS & 4)) X[xi] = v;
  const float4 av = A[(FLAGS & 8) ? c : 0], iv = IA[(FLAGS & 8) ? c : 0];
  const float4 o = (FLAGS & 8) ? v + iv * sin2(av * v) : v;
  if (valid) DST[idx] = has ? o : float4(0, 0, 0, 0);
}
)";
}

// その場で y[j][c] = snake(y[j][c] + bias[c])。通し番号 = id.y * ROWLEN + id.x (< TOTAL)。
inline std::string bias_snake_source(bool native_sin) {
  return R"(
cbuffer C : register(b0) { uint C4, TOTAL, ROWLEN; }
StructuredBuffer<float4> BIAS : register(t0);
StructuredBuffer<float4> A : register(t1);
StructuredBuffer<float4> IA : register(t2);
RWStructuredBuffer<float4> Y : register(u0);
)" + sin2_source(native_sin) + R"(
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  const uint raw = id.y * ROWLEN + id.x;
  const uint idx = min(raw, TOTAL - 1);
  if (raw >= TOTAL) return;
  const uint c = idx % C4;
  const float4 v = Y[idx] + BIAS[c];
  Y[idx] = v + IA[c] * sin2(A[c] * v);
}
)";
}

// 最後の畳み込み (C → 1、k = K) と tanh: out[t] = tanh(bias + sum_i w[i] * src[t * C + i])  (i < N = K * C、t < T)
// src は前後に K/2 列の 0 を置いた [T + K - 1][C]。1 スレッド = 1 サンプル。和は float4 2 本 (8 本ぶん) に分ける。
inline std::string final_source() {
  return R"(
cbuffer C : register(b0) { uint T, C4, N4, ROWLEN; float WB; }
StructuredBuffer<float4> W : register(t0);
RWStructuredBuffer<float> OUT : register(u0);
RWStructuredBuffer<float4> SRC : register(u1);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  const uint raw = id.y * ROWLEN + id.x;
  const uint t = min(raw, T - 1);
  if (raw >= T) return;
  const uint p = t * C4;
  float4 s0 = 0, s1 = 0;
  uint i = 0;
  [loop] for (; i + 1 < N4; i += 2) {
    s0 += W[i] * SRC[p + i];
    s1 += W[i + 1] * SRC[p + i + 1];
  }
  if (i < N4) s0 += W[min(i, N4 - 1)] * SRC[p + min(i, N4 - 1)];
  const float4 s = s0 + s1;
  // tanh: HLSL の tanh は (e^x - e^-x) / (e^x + e^-x) に展開され、小さい x で桁落ちする (静かな区間の精度が落ちる) ので、
  // |x| < 0.25 は級数、それ以外は 1 - 2 / (e^2|x| + 1) で求める
  const float y = ((s.x + s.y) + (s.z + s.w)) + WB;
  const float ay = abs(y), q = y * y;
  const float small = y * (1.0f + q * (-0.33333333333f + q * (0.13333333333f + q * (-0.053968253968f + q * (0.021869488536f + q * -0.0088632355299f)))));
  const float large = sign(y) * (1.0f - 2.0f / (exp(2.0f * min(ay, 20.0f)) + 1.0f));
  OUT[t] = ay < 0.25f ? small : large;
}
)";
}

struct Set {
  Kernel res_snake, bias_snake, fin;
  bool native_sin = false;
  explicit Set(Context& cx) {
    if (const char* e = std::getenv("IRN_DX_DEC_SIN")) native_sin = std::string(e) == "native";  // 調査用
    std::vector<Kernel> k = cx.make_kernels({
        {"d_res_snake", res_snake_source(native_sin), 3, 3, 10},
        {"d_bias_snake", bias_snake_source(native_sin), 3, 1, 3},
        {"d_final", final_source(), 1, 2, 5},
    });
    res_snake = std::move(k[0]);
    bias_snake = std::move(k[1]);
    fin = std::move(k[2]);
  }
};

// 通し番号 total 個を (gx, gy) のグループに割る。1 グループ 64 スレッド、1 行は rowlen 個。
struct Grid {
  UINT gx = 1, gy = 1;
  uint32_t rowlen = 64;
  explicit Grid(size_t total) {
    const size_t groups = (total + 63) / 64;
    gx = UINT(std::min<size_t>(groups, 1024));
    rowlen = uint32_t(gx) * 64;
    gy = UINT((total + rowlen - 1) / rowlen);
  }
};
inline void check_total(size_t total) {
  if (total == 0 || total > size_t(0x7fffff00u) / 4) throw std::runtime_error("decoder kernel: too many elements for one dispatch");
}

// x: 時刻順の [T][C]。z (あれば): zl の「出力側」の並び。dst: out の入力側の並び [out.cols()][C]。
// bias / a + ia は空なら使わない。store なら x に v を書き戻す。
inline void res_snake(Context& cx, const Set& s, Ref x, Ref z, const DecLayout& zl, Ref bias, bool store, Ref a, Ref ia, Ref dst,
                      const DecLayout& out, int C, const char* kind) {
  if (C < 4 || (C & 3) || out.T < 1 || out.d < 1 || out.P < 0) throw std::runtime_error("res_snake: unsupported shape");
  if (!x.buf || !dst.buf || dst.buf == x.buf || dst.buf == z.buf || (a.buf != nullptr) != (ia.buf != nullptr))
    throw std::runtime_error("res_snake: bad buffers");
  const size_t total = size_t(out.cols()) * size_t(C / 4);
  check_total(total);
  if (z.buf && (zl.T != out.T || zl.d < 1)) throw std::runtime_error("res_snake: layouts do not match");
  const Grid g(total);
  const uint32_t flags = (z.buf ? 1u : 0u) | (bias.buf ? 2u : 0u) | (store ? 4u : 0u) | (a.buf ? 8u : 0u);
  const uint32_t c[10] = {uint32_t(C / 4), uint32_t(out.cols()), uint32_t(out.d), uint32_t(out.P), uint32_t(out.n0),
                          uint32_t(out.T), uint32_t(z.buf ? zl.d : 1), uint32_t(z.buf ? zl.n0 + zl.P : 0), flags, g.rowlen};
  cx.need(x, size_t(out.T) * size_t(C), "res_snake x");
  if (z.buf) cx.need(z, size_t(zl.out_cols()) * size_t(C), "res_snake z");
  cx.need(dst, size_t(out.cols()) * size_t(C), "res_snake dst");
  cx.need(bias, size_t(C), "res_snake bias");
  cx.need(a, size_t(C), "res_snake a");
  cx.need(ia, size_t(C), "res_snake ia");
  cx.run(s.res_snake, {bias, a, ia}, {x, z, dst}, c, g.gx, g.gy, 1, kind);
}

// その場で y[j][c] = snake(y[j][c] + bias[c]) (j < cols)
inline void bias_snake(Context& cx, const Set& s, Ref y, Ref bias, Ref a, Ref ia, size_t cols, int C, const char* kind) {
  if (C < 4 || (C & 3) || !y.buf || !bias.buf || !a.buf || !ia.buf) throw std::runtime_error("bias_snake: bad arguments");
  const size_t total = cols * size_t(C / 4);
  check_total(total);
  const Grid g(total);
  const uint32_t c[3] = {uint32_t(C / 4), uint32_t(total), g.rowlen};
  cx.need(y, cols * size_t(C), "bias_snake y");
  cx.need(bias, size_t(C), "bias_snake bias");
  cx.need(a, size_t(C), "bias_snake a");
  cx.need(ia, size_t(C), "bias_snake ia");
  cx.run(s.bias_snake, {bias, a, ia}, {y}, c, g.gx, g.gy, 1, kind);
}

// out[t] = tanh(wb + sum_{k, c} w[k * C + c] * src[(t + k) * C + c])  (t < T)。src: [T + K - 1][C]、w: [K][C]。
inline void final_conv(Context& cx, const Set& s, Ref src, Ref w, float wb, int T, int C, int K, Ref out, const char* kind) {
  if (C < 4 || (C & 3) || T < 1 || K < 1 || !src.buf || !w.buf || !out.buf || out.buf == src.buf)
    throw std::runtime_error("final_conv: bad arguments");
  check_total(size_t(T));
  const Grid g{size_t(T)};
  struct {
    uint32_t t, c4, n4, rowlen;
    float wb;
  } c{uint32_t(T), uint32_t(C / 4), uint32_t(K * C / 4), g.rowlen, wb};
  cx.need(src, size_t(T + K - 1) * size_t(C), "final src");
  cx.need(w, size_t(K) * size_t(C), "final w");
  cx.need(out, size_t(T), "final out");
  cx.run(s.fin, {w}, {out, src}, &c, g.gx, g.gy, 1, kind);
}

}  // namespace irn::dx::dk
