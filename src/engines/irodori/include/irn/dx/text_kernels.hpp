// irodori: テキスト側 (ModernBERT と後段) で使うコンピュートシェーダーと、その呼び出し口。fp32 のみ。
// 行列は行優先で、1 行の要素数 (ld) とバッファ内の位置はどれも 4 の倍数 (シェーダーは float4 単位で読む)。
// 添字の決まり (kernels.hpp と同じ): スレッド番号は範囲に丸めてから使い、条件つきの読み出しは添字も条件つきに
// する。呼び出し口は、シェーダーが触る範囲がバッファに収まることを Context::need で確かめてから積む。
#pragma once
#include "irn/dx/core.hpp"
#include "irn/dx/kernels.hpp"

namespace irn::dx::tk {

// x [rows][n] に y を足し込み (FLAGS 1)、バイアスなしの LayerNorm を掛けて out に書く:
//   out = (x - mean) * rsqrt(var + eps) (* w: FLAGS 4)。1 グループ = 1 行。Dispatch(rows, 1, 1)。
inline std::string layer_norm_source() {
  return std::string(R"(
cbuffer C : register(b0) { uint ROWS, N4, FLAGS; float EPS; }
StructuredBuffer<float4> W : register(t0);
RWStructuredBuffer<float4> X : register(u0);
RWStructuredBuffer<float4> O : register(u1);
RWStructuredBuffer<float4> Yb : register(u2);
groupshared float part[64];
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint ti : SV_GroupIndex) {
  const uint base = gid.x * N4;
  float4 acc = 0;
  uint i;
  [loop] for (i = ti; i < N4; i += 64) {
    float4 v = X[base + i];
    if (FLAGS & 1) {
      v += Yb[(FLAGS & 1) ? base + i : 0];
      X[base + i] = v;
    }
    acc += v;
  }
  part[ti] = (acc.x + acc.y) + (acc.z + acc.w);
  GroupMemoryBarrierWithGroupSync();
)") + k::tree("part", false) +
         R"(
  const float mean = part[0] / float(N4 * 4);
  GroupMemoryBarrierWithGroupSync();
  acc = 0;
  [loop] for (i = ti; i < N4; i += 64) {
    const float4 d = X[base + i] - mean;
    acc += d * d;
  }
  part[ti] = (acc.x + acc.y) + (acc.z + acc.w);
  GroupMemoryBarrierWithGroupSync();
)" + k::tree("part", false) +
         R"(
  const float f = 1.0f / sqrt(part[0] / float(N4 * 4) + EPS);
  [loop] for (i = ti; i < N4; i += 64) {
    float4 v = (X[base + i] - mean) * f;
    if (FLAGS & 4) v *= W[(FLAGS & 4) ? i : 0];
    O[base + i] = v;
  }
}
)";
}

// ModernBERT の Wqkv の出力 [rows][SLD] (q | k | v、各 heads*hd 列) から、注意の行列積が読める並びを作る。
// q と k には「前半 / 後半」型の RoPE ((t[i], t[i + hd/2]) を回す) を掛け、q には QSCALE も掛ける。
//   q → QD [rows][QLD] (行優先)、k → KP [head][t / 16][d][t % 16]、v → VP [head * hd/16 + d / 16][t][d % 16]
// CS / SN: [rows][hd/2]。Dispatch(ceil(heads / 4), ceil(rows / 16), 3)。
inline std::string qkv_source() {
  return R"(
cbuffer C : register(b0) {
  uint ROWS, HEADS, HD4, SLD4;
  uint QLD4, KHS, VCAP, H4;
  float QSCALE;
}
StructuredBuffer<float4> CS : register(t0);
StructuredBuffer<float4> SN : register(t1);
RWStructuredBuffer<float4> SRC : register(u0);
RWStructuredBuffer<float4> QD : register(u1);
RWStructuredBuffer<float> KP : register(u2);
RWStructuredBuffer<float4> VP : register(u3);
[numthreads(4, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  const uint h = min(id.x, HEADS - 1), r = min(id.y, ROWS - 1), kind = id.z;
  if (id.x >= HEADS || id.y >= ROWS) return;
  uint i;
  if (kind == 2) {
    const uint s = r * SLD4 + 2 * H4 + h * HD4;
    [loop] for (i = 0; i < HD4; ++i) VP[((h * (HD4 / 4) + i / 4) * VCAP + r) * 4 + (i & 3)] = SRC[s + i];
    return;
  }
  const uint half4 = HD4 / 2;
  const uint s = r * SLD4 + (kind == 0 ? 0 : H4) + h * HD4;
  const uint kbase = h * KHS + (r / 16) * (HD4 * 64) + (r & 15);
  const float scale = kind == 0 ? QSCALE : 1.0f;
  [loop] for (i = 0; i < half4; ++i) {
    const float4 a = SRC[s + i], b = SRC[s + half4 + i];
    const float4 c = CS[r * half4 + i], sn = SN[r * half4 + i];
    const float4 u = (a * c - b * sn) * scale, v = (b * c + a * sn) * scale;
    if (kind == 0) {
      QD[r * QLD4 + h * HD4 + i] = u;
      QD[r * QLD4 + h * HD4 + half4 + i] = v;
    } else {
      const uint o = kbase + i * 64, p = kbase + (half4 + i) * 64;
      KP[o] = u.x;
      KP[o + 16] = u.y;
      KP[o + 32] = u.z;
      KP[o + 48] = u.w;
      KP[p] = v.x;
      KP[p + 16] = v.y;
      KP[p + 32] = v.z;
      KP[p + 48] = v.w;
    }
  }
}
)";
}

// 行ごとの softmax (その場で)、相手を帯の中に限る版 (局所注意)。x [Z][S][LDT]。行 (gid.x) を c として、
// |j - c| <= WINDOW かつ j < T の相手だけを見て、それ以外 (LDT まで) には 0 を書く。Dispatch(S, Z, 1)。
inline std::string softmax_band_source() {
  return std::string(R"(
cbuffer C : register(b0) { uint T, LDT4, S, WINDOW; }
RWStructuredBuffer<float4> X : register(u0);
groupshared float pmax[64];
groupshared float psum[64];
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint ti : SV_GroupIndex) {
  const uint base = (gid.y * S + gid.x) * LDT4;
  const uint c = gid.x;
  const uint lo = c > WINDOW ? c - WINDOW : 0, hi = min(c + WINDOW, T - 1);
  const float ninf = -3.0e38f;
  float m = ninf;
  uint i;
  [loop] for (i = ti; i < LDT4; i += 64) {
    const uint4 j = i * 4 + uint4(0, 1, 2, 3);
    const float4 x = X[base + i];
    const float4 v = float4(j.x >= lo && j.x <= hi ? x.x : ninf, j.y >= lo && j.y <= hi ? x.y : ninf,
                            j.z >= lo && j.z <= hi ? x.z : ninf, j.w >= lo && j.w <= hi ? x.w : ninf);
    m = max(m, max(max(v.x, v.y), max(v.z, v.w)));
  }
  pmax[ti] = m;
  GroupMemoryBarrierWithGroupSync();
)") + k::tree("pmax", true) +
         R"(
  m = pmax[0];
  float4 acc = 0;
  [loop] for (i = ti; i < LDT4; i += 64) {
    const uint4 j = i * 4 + uint4(0, 1, 2, 3);
    const float4 x = exp(X[base + i] - m);
    const float4 e = float4(j.x >= lo && j.x <= hi ? x.x : 0.0f, j.y >= lo && j.y <= hi ? x.y : 0.0f,
                            j.z >= lo && j.z <= hi ? x.z : 0.0f, j.w >= lo && j.w <= hi ? x.w : 0.0f);
    X[base + i] = e;
    acc += e;
  }
  psum[ti] = (acc.x + acc.y) + (acc.z + acc.w);
  GroupMemoryBarrierWithGroupSync();
)" + k::tree("psum", false) +
         R"(
  const float inv = 1.0f / psum[0];
  [loop] for (i = ti; i < LDT4; i += 64) X[base + i] *= inv;
}
)";
}

// 要素ごとの演算。dst [rows][N]、src [rows][SLD]、bias [N]。
//   MODE 0: dst = gelu(src[r][i]) * src[r][N + i]      (GELU は erf 版: x * Φ(x))
//   MODE 1: dst += bias                                MODE 2: dst = silu(dst + bias)
//   MODE 3: dst += src[r][i]
// Φ(a) = erfc(-a / sqrt(2)) / 2。HLSL には erf が無いので、|t| < 2 は正の項だけの級数
//   erf(t) = 2/sqrt(pi) * exp(-t^2) * Σ t (2 t^2)^n / (2n+1)!!、それ以外は erfc の連分数で求める (どちらも桁落ちしない)。
// Dispatch(ceil(N4 / 64), rows, 1)。
inline std::string act_source() {
  return R"(
cbuffer C : register(b0) { uint ROWS, N4, SLD4, MODE; }
StructuredBuffer<float4> BIAS : register(t0);
RWStructuredBuffer<float4> D : register(u0);
RWStructuredBuffer<float4> SRC : register(u1);
float4 phi(float4 a) {
  const float4 s = a * 0.70710678118654752f;
  const float4 t = abs(s), t2 = t * t;
  const float4 ex = exp(-t2);
  // 級数 (t < 2 で使う。t が大きいと項があふれるので 2 で止めて計算する)
  const float4 ts = min(t, 2.0f), ts2 = 2.0f * ts * ts;
  float4 term = ts, sum = ts;
  for (uint n = 1; n < 40; ++n) {
    term *= ts2 / float(2 * n + 1);
    sum += term;
  }
  const float4 e = sum * 1.1283791670955126f * ex;
  // 連分数 (t >= 2 で使う): erfc(t) = exp(-t^2) / (sqrt(pi) * (t + (1/2) / (t + 1 / (t + (3/2) / ...))))
  const float4 tc = max(t, 2.0f);
  float4 f = tc;
  for (uint k = 30; k >= 1; --k) f = tc + (0.5f * float(k)) / f;
  const float4 c = ex / (1.7724538509055159f * f);
  const float4 small = 0.5f + 0.5f * sign(s) * e;                  // (1 + erf(s)) / 2
  const float4 large = float4(s.x < 0 ? 0.5f * c.x : 1.0f - 0.5f * c.x, s.y < 0 ? 0.5f * c.y : 1.0f - 0.5f * c.y,
                              s.z < 0 ? 0.5f * c.z : 1.0f - 0.5f * c.z, s.w < 0 ? 0.5f * c.w : 1.0f - 0.5f * c.w);
  return float4(t.x < 2.0f ? small.x : large.x, t.y < 2.0f ? small.y : large.y, t.z < 2.0f ? small.z : large.z,
                t.w < 2.0f ? small.w : large.w);
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  const uint i = min(id.x, N4 - 1), r = min(id.y, ROWS - 1);
  if (id.x >= N4 || id.y >= ROWS) return;
  const bool gate = MODE == 0, add = MODE == 3;
  const float4 a = SRC[(gate || add) ? r * SLD4 + i : 0];
  const float4 g = SRC[gate ? r * SLD4 + N4 + i : 0];
  const float4 b = BIAS[(gate || add) ? 0 : i];
  const float4 d = D[r * N4 + i];
  float4 v;
  if (gate) v = a * phi(a) * g;
  else if (add) v = d + a;
  else {
    v = d + b;
    if (MODE == 2) v = v / (1.0f + exp(-v));
  }
  D[r * N4 + i] = v;
}
)";
}

struct Set {
  Kernel layer_norm, qkv, softmax_band, act;
  explicit Set(Context& cx) {
    std::vector<Kernel> k = cx.make_kernels({
        {"t_layernorm", layer_norm_source(), 1, 3, 4},
        {"t_qkv", qkv_source(), 2, 4, 9},
        {"t_softmax_band", softmax_band_source(), 0, 1, 4},
        {"t_act", act_source(), 1, 2, 4},
    });
    layer_norm = std::move(k[0]);
    qkv = std::move(k[1]);
    softmax_band = std::move(k[2]);
    act = std::move(k[3]);
  }
};

// x [rows][n] (y があれば x += y)。out = LayerNorm(x) (* w)。out は x と別のバッファにすること。
inline void add_layer_norm(Context& cx, const Set& s, Ref x, Ref y, int rows, int n, float eps, Ref w, Ref out) {
  if (rows <= 0) return;
  if (n < 4 || (n & 3)) throw std::runtime_error("add_layer_norm: width must be a multiple of 4");
  if (!x.buf || !out.buf || out.buf == x.buf) throw std::runtime_error("add_layer_norm: bad buffers");
  struct {
    uint32_t rows, n4, flags;
    float eps;
  } c{uint32_t(rows), uint32_t(n / 4), uint32_t((y.buf ? 1 : 0) | (w.buf ? 4 : 0)), eps};
  const size_t all = size_t(rows) * size_t(n);
  cx.need(x, all, "layer_norm x");
  cx.need(y, all, "layer_norm y");
  cx.need(out, all, "layer_norm out");
  cx.need(w, size_t(n), "layer_norm w");
  cx.run(s.layer_norm, {w}, {x, out, y}, &c, UINT(rows), 1, 1, "norm");
}

struct QkvArgs {
  Ref src;       // [rows][sld] = [q | k | v] (各 heads*hd 列)
  int sld = 0;
  Ref cs, sn;    // 回転表 [rows][hd / 2]
  float qscale = 1.0f;
  Ref qdst;      // [rows][qld]
  int qld = 0;
  Ref kp, vp;    // キー・値のバッファ (各 cap * heads * hd 要素)
  int cap = 0;   // キー・値のバッファの行数の上限 (16 の倍数)
};
inline void qkv(Context& cx, const Set& s, const QkvArgs& a, int rows, int heads, int hd) {
  if (rows <= 0) return;
  const size_t dim = size_t(heads) * size_t(hd), last = size_t(rows - 1);
  if (heads < 1 || hd % 16 || a.sld % 4 || a.qld % 4 || a.cap % 16 || rows > a.cap) throw std::runtime_error("bert qkv: unsupported shape");
  if (!a.src.buf || !a.cs.buf || !a.sn.buf || !a.qdst.buf || !a.kp.buf || !a.vp.buf) throw std::runtime_error("bert qkv: missing buffer");
  if (size_t(a.sld) < 3 * dim || size_t(a.qld) < dim) throw std::runtime_error("bert qkv: rows are too narrow");
  struct {
    uint32_t rows, heads, hd4, sld4, qld4, khs, vcap, h4;
    float qscale;
  } c{uint32_t(rows), uint32_t(heads), uint32_t(hd / 4), uint32_t(a.sld / 4), uint32_t(a.qld / 4),
      uint32_t(a.cap) * uint32_t(hd), uint32_t(a.cap), uint32_t(dim / 4), a.qscale};
  cx.need(a.src, last * size_t(a.sld) + 3 * dim, "bert qkv src");
  cx.need(a.cs, size_t(rows) * size_t(hd / 2), "bert qkv cos");
  cx.need(a.sn, size_t(rows) * size_t(hd / 2), "bert qkv sin");
  cx.need(a.qdst, last * size_t(a.qld) + dim, "bert qkv q");
  cx.need(a.kp, size_t(a.cap) * dim, "bert qkv kp");
  cx.need(a.vp, size_t(a.cap) * dim, "bert qkv vp");
  cx.run(s.qkv, {a.cs, a.sn}, {a.src, a.qdst, a.kp, a.vp}, &c, UINT((heads + 3) / 4), UINT((rows + 15) / 16), 3, "rope");
}

// x [batches][rows][ldt]。行 r は |j - r| <= window かつ j < T の相手だけを見る。
inline void softmax_band(Context& cx, const Set& s, Ref x, int batches, int rows, int T, int ldt, int window) {
  if (rows <= 0 || T <= 0) return;
  if (ldt % 4 || T > ldt || window < 0 || rows > T || !x.buf) throw std::runtime_error("softmax_band: unsupported shape");
  const uint32_t c[4] = {uint32_t(T), uint32_t(ldt / 4), uint32_t(rows), uint32_t(window)};
  cx.need(x, size_t(batches) * size_t(rows) * size_t(ldt), "softmax_band x");
  cx.run(s.softmax_band, {}, {x}, c, UINT(rows), UINT(batches), 1, "softmax");
}

inline void act_run(Context& cx, const Set& s, uint32_t mode, Ref dst, Ref src, int sld, Ref bias, int rows, int n, const char* kind) {
  if (rows <= 0) return;
  if (n < 4 || ((n | sld) & 3) || !dst.buf) throw std::runtime_error("act: unsupported shape");
  const uint32_t c[4] = {uint32_t(rows), uint32_t(n / 4), uint32_t(sld / 4), mode};
  cx.need(dst, size_t(rows) * size_t(n), "act dst");
  if (mode == 0 || mode == 3) {
    if (!src.buf || src.buf == dst.buf) throw std::runtime_error("act: bad source");
    cx.need(src, size_t(rows - 1) * size_t(sld) + size_t(mode == 0 ? 2 : 1) * size_t(n), "act src");
  } else {
    if (!bias.buf) throw std::runtime_error("act: missing bias");
    cx.need(bias, size_t(n), "act bias");
  }
  cx.run(s.act, {bias}, {dst, src}, c, UINT((n / 4 + 63) / 64), UINT(rows), 1, kind);
}
// out[r][i] = gelu(m[r][i]) * m[r][n + i]
inline void gelu_gate(Context& cx, const Set& s, Ref m, int ld, int rows, int n, Ref out) { act_run(cx, s, 0, out, m, ld, Ref(), rows, n, "gelu"); }
// x[r][i] += bias[i]。silu なら続けて x = x * sigmoid(x)。
inline void bias_act(Context& cx, const Set& s, Ref x, Ref bias, int rows, int n, bool silu) {
  act_run(cx, s, silu ? 2 : 1, x, Ref(), 4, bias, rows, n, "act");
}
// x[r][i] += y[r][i]
inline void add_rows(Context& cx, const Set& s, Ref x, Ref y, int ldy, int rows, int n) { act_run(cx, s, 3, x, y, ldy, Ref(), rows, n, "act"); }

}  // namespace irn::dx::tk
