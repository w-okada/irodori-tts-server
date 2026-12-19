// irodori: D3D12 版の、行列積以外のコンピュートシェーダー (HLSL)。fp32 のみ。CUDA 版 (src/cuda/kernels.cu) と同じ計算。
// 和は「スレッドごとの部分和 → 木の形で合計」なので、逐次の和より丸め誤差が小さい。
// バッファは float4 の並びとして読む (1 行の要素数は 4 の倍数)。作業用のバッファは読むだけのものも u (読み書き) で
// 受ける: 状態の切り替え (読み取り専用 ↔ 読み書き) を演算のたびに積まずに済む。重みなど書かないものは t。
#pragma once
#include "irn/dx/core.hpp"

namespace irn::dx::k {

// 64 スレッドの部分和 part[0..63] を木の形で合計して part[0] に置く (op は += か、max)
inline std::string tree(const char* arr, bool is_max) {
  std::string o;
  char b[160];
  for (int s = 32; s > 0; s >>= 1) {
    if (is_max) std::snprintf(b, sizeof(b), "  if (ti < %d) %s[ti] = max(%s[ti], %s[(ti + %d) & 63]);\n", s, arr, arr, arr, s);
    else std::snprintf(b, sizeof(b), "  if (ti < %d) %s[ti] += %s[(ti + %d) & 63];\n", s, arr, arr, s);
    o += b;
    o += "  GroupMemoryBarrierWithGroupSync();\n";
  }
  return o;
}

// x [rows][n] に a (と y) を足し込み、RMSNorm して scale・shift を掛けて out に書く:
//   FLAGS 1: x += a (FLAGS 2 があれば x += a * y)、16: out = x / rms(x) (4: * scale、8: + shift)
// 1 グループ = 1 行。Dispatch(rows, 1, 1)。定数 {ROWS, N4, FLAGS, EPS}。
inline std::string norm_source() {
  return std::string(R"(
cbuffer C : register(b0) { uint ROWS, N4, FLAGS; float EPS; }
StructuredBuffer<float4> A : register(t0);
StructuredBuffer<float4> SC : register(t1);
StructuredBuffer<float4> SH : register(t2);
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
      float4 a = A[(FLAGS & 1) ? i : 0];
      if (FLAGS & 2) a *= Yb[(FLAGS & 2) ? base + i : 0];
      v += a;
      X[base + i] = v;
    }
    acc += v * v;
  }
  if (!(FLAGS & 16)) return;
  part[ti] = (acc.x + acc.y) + (acc.z + acc.w);
  GroupMemoryBarrierWithGroupSync();
)") + tree("part", false) +
         R"(
  const float f = 1.0f / sqrt(part[0] / float(N4 * 4) + EPS);
  [loop] for (i = ti; i < N4; i += 64) {
    float4 v = X[base + i] * f;
    if (FLAGS & 4) v *= SC[(FLAGS & 4) ? i : 0];
    if (FLAGS & 8) v += SH[(FLAGS & 8) ? i : 0];
    O[base + i] = v;
  }
}
)";
}

// 注意: FXC は単純な if を「両方読んで選ぶ」形に直すことがある。使わないバッファ (呼び出し側が空の Ref を渡したもの。
// 小さな空のバッファがつながる) を範囲外で読まないよう、条件つきの読み出しは添字も条件つきにする (使わないときは 0)。
// ルート記述子で渡したバッファには範囲の検査が無く、範囲外を読むとデバイスが止まることがある。

// 全結合の出力 [rows][SLD] から q・k・v を取り出す。q と k は head ごとに RMSNorm して重みを掛け、前半の head には
// 回転 (RoPE) を掛ける。書き先は注意の行列積がそのまま読める並び:
//   q  → QD [rows][QLD] (行優先)
//   k  → KP [head][t / 16][d][t % 16]   (行列積の「幅 16 のパネル」。t = KT0 + 行)
//   v  → VP [head * hd/16 + d / 16][t][d % 16]
// FLAGS 1: q、2: k、4: v、8: q に回転、16: k に回転。Dispatch(ceil(heads / 4), ceil(rows / 16), 3)。
inline std::string qkv_source() {
  return R"(
cbuffer C : register(b0) {
  uint ROWS, HEADS, HD4, FLAGS;
  uint SLD4, QOFF4, KOFF4, VOFF4;
  uint QLD4, KT0, KHS, VCAP;
  float EPS; uint RHEADS;
}
StructuredBuffer<float4> QW : register(t0);
StructuredBuffer<float4> KW : register(t1);
StructuredBuffer<float4> CS : register(t2);
StructuredBuffer<float4> SN : register(t3);
RWStructuredBuffer<float4> SRC : register(u0);
RWStructuredBuffer<float4> QD : register(u1);
RWStructuredBuffer<float> KP : register(u2);
RWStructuredBuffer<float4> VP : register(u3);
[numthreads(4, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  // 添字は範囲に収めてから使う (下の return より前に読み出しが移されても、範囲外を読まない)
  const uint h = min(id.x, HEADS - 1), r = min(id.y, ROWS - 1), kind = id.z;
  if (id.x >= HEADS || id.y >= ROWS || !(FLAGS & (1u << kind))) return;
  const uint t = KT0 + r;
  uint i;
  if (kind == 2) {
    const uint s = r * SLD4 + VOFF4 + h * HD4;
    [loop] for (i = 0; i < HD4; ++i) VP[((h * (HD4 / 4) + i / 4) * VCAP + t) * 4 + (i & 3)] = SRC[s + i];
    return;
  }
  const uint s = r * SLD4 + (kind == 0 ? QOFF4 : KOFF4) + h * HD4;
  float4 acc = 0;
  [loop] for (i = 0; i < HD4; ++i) {
    const float4 v = SRC[s + i];
    acc += v * v;
  }
  const float f = 1.0f / sqrt(((acc.x + acc.y) + (acc.z + acc.w)) / float(HD4 * 4) + EPS);
  const bool rope = (FLAGS & (kind == 0 ? 8u : 16u)) != 0 && h < RHEADS;
  const uint kbase = h * KHS + (t / 16) * (HD4 * 64) + (t & 15);
  [loop] for (i = 0; i < HD4; ++i) {
    float4 v = SRC[s + i] * f;
    v *= (kind == 0) ? QW[(kind == 0) ? h * HD4 + i : 0] : KW[(kind == 0) ? 0 : h * HD4 + i];
    if (rope) {
      const uint ri = rope ? r * (HD4 / 2) + i / 2 : 0;
      const float4 c4 = CS[ri], s4 = SN[ri];
      const float2 c = (i & 1) ? c4.zw : c4.xy, sn = (i & 1) ? s4.zw : s4.xy;
      v = float4(v.x * c.x - v.y * sn.x, v.x * sn.x + v.y * c.x, v.z * c.y - v.w * sn.y, v.z * sn.y + v.w * c.y);
    }
    if (kind == 0) {
      QD[r * QLD4 + h * HD4 + i] = v;
    } else {
      const uint o = kbase + i * 64;
      KP[o] = v.x;
      KP[o + 16] = v.y;
      KP[o + 32] = v.z;
      KP[o + 48] = v.w;
    }
  }
}
)";
}

// 行ごとの softmax (その場で)。x [Z][S][LDT]、各行の先頭 T 個が対象で、残り (LDT まで) には 0 を書く。
// 1 グループ = 1 行。Dispatch(S, Z, 1)。定数 {T, LDT4, S}。
inline std::string softmax_source() {
  return std::string(R"(
cbuffer C : register(b0) { uint T, LDT4, S; }
RWStructuredBuffer<float4> X : register(u0);
groupshared float pmax[64];
groupshared float psum[64];
float4 masked(float4 v, uint i, float fill) {
  const uint rem = T & 3;
  if (rem == 0 || i != (T + 3) / 4 - 1) return v;
  return float4(v.x, rem > 1 ? v.y : fill, rem > 2 ? v.z : fill, fill);
}
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint ti : SV_GroupIndex) {
  const uint base = (gid.y * S + gid.x) * LDT4;
  const uint T4 = (T + 3) / 4;
  const float ninf = -3.0e38f;
  float m = ninf;
  uint i;
  [loop] for (i = ti; i < T4; i += 64) {
    const float4 v = masked(X[base + i], i, ninf);
    m = max(m, max(max(v.x, v.y), max(v.z, v.w)));
  }
  pmax[ti] = m;
  GroupMemoryBarrierWithGroupSync();
)") + tree("pmax", true) +
         R"(
  m = pmax[0];
  float4 acc = 0;
  [loop] for (i = ti; i < T4; i += 64) {
    const float4 e = masked(exp(X[base + i] - m), i, 0.0f);
    X[base + i] = e;
    acc += e;
  }
  psum[ti] = (acc.x + acc.y) + (acc.z + acc.w);
  GroupMemoryBarrierWithGroupSync();
)" + tree("psum", false) +
         R"(
  const float inv = 1.0f / psum[0];
  [loop] for (i = ti; i < T4; i += 64) X[base + i] *= inv;
}
)";
}

// 要素ごとの演算。dst [rows][N]、src [rows][SLD]。
//   MODE 0: dst *= sigmoid(src[r][OFF + i])                    (注意の出力のゲート)
//   MODE 1: dst = silu(src[r][i]) * src[r][OFF + i]            (SwiGLU)
// Dispatch(ceil(N4 / 64), rows, 1)。定数 {ROWS, N4, SLD4, OFF4, MODE}。
inline std::string ew_source() {
  return R"(
cbuffer C : register(b0) { uint ROWS, N4, SLD4, OFF4, MODE; }
RWStructuredBuffer<float4> D : register(u0);
RWStructuredBuffer<float4> SRC : register(u1);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  const uint i = min(id.x, N4 - 1), r = min(id.y, ROWS - 1);
  if (id.x >= N4 || id.y >= ROWS) return;
  const float4 g = SRC[r * SLD4 + OFF4 + i];
  if (MODE == 0) {
    D[r * N4 + i] *= 1.0f / (1.0f + exp(-g));
  } else {
    const float4 a = SRC[r * SLD4 + i];
    D[r * N4 + i] = a / (1.0f + exp(-a)) * g;
  }
}
)";
}

// vel [rows][MIXN * L] にバイアスを足し、Euler 更新 xn = x + Σ_j mix[j] * vel[:, j] を行う。
// Dispatch(ceil(L4 / 8), ceil(rows / 8), 1)。定数 {ROWS, L4, MIXN, 0, mix[0..7]}。
inline std::string euler_source() {
  return R"(
cbuffer C : register(b0) { uint ROWS, L4, MIXN, pad0; float4 MA, MB; }
StructuredBuffer<float4> BIAS : register(t0);
RWStructuredBuffer<float4> VEL : register(u0);
RWStructuredBuffer<float4> X : register(u1);
RWStructuredBuffer<float4> XN : register(u2);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  const uint l = min(id.x, L4 - 1), r = min(id.y, ROWS - 1);
  if (id.x >= L4 || id.y >= ROWS) return;
  float4 acc = X[r * L4 + l];
  [loop] for (uint j = 0; j < MIXN; ++j) {
    const uint o = r * L4 * MIXN + j * L4 + l;
    const float4 t = VEL[o] + BIAS[j * L4 + l];
    VEL[o] = t;
    acc += (j < 4 ? MA[j & 3] : MB[j & 3]) * t;
  }
  XN[r * L4 + l] = acc;
}
)";
}

struct Set {
  Kernel norm, qkv, softmax, ew, euler;
  explicit Set(Context& cx) {
    std::vector<Kernel> k = cx.make_kernels({
        {"norm", norm_source(), 3, 3, 4},
        {"qkv", qkv_source(), 4, 4, 14},
        {"softmax", softmax_source(), 0, 1, 3},
        {"ew", ew_source(), 0, 2, 5},
        {"euler", euler_source(), 1, 3, 12},
    });
    norm = std::move(k[0]);
    qkv = std::move(k[1]);
    softmax = std::move(k[2]);
    ew = std::move(k[3]);
    euler = std::move(k[4]);
  }
};

// x [rows][n] (a があれば x += a、y もあれば x += a * y)。out があれば out = x / rms(x) (* scale) (+ shift)。
inline void add_rms_affine(Context& cx, const Set& s, Ref x, Ref y, Ref a, int rows, int n, float eps, Ref scale, Ref shift, Ref out) {
  if (rows <= 0) return;
  if (n & 3) throw std::runtime_error("add_rms_affine: width must be a multiple of 4");
  struct {
    uint32_t rows, n4, flags;
    float eps;
  } c{uint32_t(rows), uint32_t(n / 4),
      uint32_t((a.buf ? 1 : 0) | (y.buf ? 2 : 0) | (scale.buf ? 4 : 0) | (shift.buf ? 8 : 0) | (out.buf ? 16 : 0)), eps};
  const size_t all = size_t(rows) * size_t(n);
  cx.need(x, all, "norm x");
  cx.need(y, all, "norm y");
  cx.need(out, all, "norm out");
  cx.need(a, size_t(n), "norm a");
  cx.need(scale, size_t(n), "norm scale");
  cx.need(shift, size_t(n), "norm shift");
  cx.run(s.norm, {a, scale, shift}, {x, out, y}, &c, UINT(rows), 1, 1, "norm");
}

struct QkvArgs {
  Ref src;                 // [rows][sld]
  int sld = 0;             // src の 1 行の要素数
  int qoff = -1, koff = -1, voff = -1;  // src の中の列の位置 (負なら扱わない)
  Ref qw, kw;              // head ごとの RMSNorm の重み [heads][hd]
  Ref qcs, qsn;            // q と k に掛ける回転表 [rows][hd / 2] (空なら回転しない)
  bool rope_q = false, rope_k = false;
  Ref qdst;                // [rows][qld]
  int qld = 0;
  Ref kp, vp;              // このブロックのキー・値のバッファの先頭
  int t0 = 0;              // 書き始める行 (トークンの位置)
  int cap = 0;             // キー・値のバッファの行数の上限 (16 の倍数)
};
inline void qkv(Context& cx, const Set& s, const QkvArgs& a, int rows, int heads, int hd, float eps) {
  if (rows <= 0) return;
  struct {
    uint32_t rows, heads, hd4, flags, sld4, qoff4, koff4, voff4, qld4, kt0, khs, vcap;
    float eps;
    uint32_t rheads;
  } c{};
  c.rows = uint32_t(rows);
  c.heads = uint32_t(heads);
  c.hd4 = uint32_t(hd / 4);
  c.flags = uint32_t((a.qoff >= 0 ? 1 : 0) | (a.koff >= 0 ? 2 : 0) | (a.voff >= 0 ? 4 : 0) | (a.rope_q ? 8 : 0) | (a.rope_k ? 16 : 0));
  c.sld4 = uint32_t(a.sld / 4);
  c.qoff4 = uint32_t(std::max(a.qoff, 0) / 4);
  c.koff4 = uint32_t(std::max(a.koff, 0) / 4);
  c.voff4 = uint32_t(std::max(a.voff, 0) / 4);
  c.qld4 = uint32_t(a.qld / 4);
  c.kt0 = uint32_t(a.t0);
  c.khs = uint32_t(a.cap) * uint32_t(hd);
  c.vcap = uint32_t(a.cap);
  c.eps = eps;
  c.rheads = uint32_t(heads / 2);
  const size_t dim = size_t(heads) * size_t(hd), last = size_t(rows - 1);
  if (hd % 16 || a.sld % 4 || a.qld % 4 || a.cap % 16 || a.t0 < 0) throw std::runtime_error("qkv: unsupported shape");
  if ((c.flags & 6) && a.t0 + rows > a.cap) throw std::runtime_error("qkv: key / value rows exceed the buffer");
  cx.need(a.src, last * size_t(a.sld) + size_t(std::max({a.qoff, a.koff, a.voff, 0})) + dim, "qkv src");
  if (c.flags & 1) {
    if (!a.qw.buf || !a.qdst.buf) throw std::runtime_error("qkv: q needs its weight and destination");
    cx.need(a.qw, dim, "qkv qw");
    cx.need(a.qdst, last * size_t(a.qld) + dim, "qkv q");
  }
  if (c.flags & 2) {
    if (!a.kw.buf || !a.kp.buf) throw std::runtime_error("qkv: k needs its weight and destination");
    cx.need(a.kw, dim, "qkv kw");
    cx.need(a.kp, size_t(a.cap) * dim, "qkv kp");
  }
  if (c.flags & 4) {
    if (!a.vp.buf) throw std::runtime_error("qkv: v needs its destination");
    cx.need(a.vp, size_t(a.cap) * dim, "qkv vp");
  }
  if (c.flags & 24) {
    if (!a.qcs.buf || !a.qsn.buf) throw std::runtime_error("qkv: rotation tables are missing");
    cx.need(a.qcs, size_t(rows) * size_t(hd / 2), "qkv cos");
    cx.need(a.qsn, size_t(rows) * size_t(hd / 2), "qkv sin");
  }
  cx.run(s.qkv, {a.qw, a.kw, a.qcs, a.qsn}, {a.src, a.qdst, a.kp, a.vp}, &c, UINT((heads + 3) / 4), UINT((rows + 15) / 16), 3, "qkv");
}

inline void softmax_rows(Context& cx, const Set& s, Ref x, int batches, int rows, int T, int ldt) {
  if (rows <= 0 || T <= 0) return;
  const uint32_t c[3] = {uint32_t(T), uint32_t(ldt / 4), uint32_t(rows)};
  if (ldt % 4 || T > ldt) throw std::runtime_error("softmax: unsupported shape");
  cx.need(x, size_t(batches) * size_t(rows) * size_t(ldt), "softmax x");
  cx.run(s.softmax, {}, {x}, c, UINT(rows), UINT(batches), 1, "softmax");
}
inline void mul_sigmoid(Context& cx, const Set& s, Ref x, Ref g, int ldg, int goff, int rows, int n) {
  if (rows <= 0) return;
  const uint32_t c[5] = {uint32_t(rows), uint32_t(n / 4), uint32_t(ldg / 4), uint32_t(goff / 4), 0};
  if ((n | ldg | goff) & 3) throw std::runtime_error("mul_sigmoid: widths must be multiples of 4");
  cx.need(x, size_t(rows) * size_t(n), "gate x");
  cx.need(g, size_t(rows - 1) * size_t(ldg) + size_t(goff) + size_t(n), "gate g");
  cx.run(s.ew, {}, {x, g}, c, UINT((n / 4 + 63) / 64), UINT(rows), 1, "gate");
}
inline void swiglu(Context& cx, const Set& s, Ref m, int ld, int rows, int n, Ref out) {
  if (rows <= 0) return;
  const uint32_t c[5] = {uint32_t(rows), uint32_t(n / 4), uint32_t(ld / 4), uint32_t(n / 4), 1};
  if ((n | ld) & 3) throw std::runtime_error("swiglu: widths must be multiples of 4");
  cx.need(out, size_t(rows) * size_t(n), "swiglu out");
  cx.need(m, size_t(rows - 1) * size_t(ld) + 2 * size_t(n), "swiglu in");
  cx.run(s.ew, {}, {out, m}, c, UINT((n / 4 + 63) / 64), UINT(rows), 1, "swiglu");
}
inline void bias_euler(Context& cx, const Set& s, Ref vel, Ref bias, Ref x, const float* mix, Ref xn, int rows, int latent, int mix_n) {
  if (rows <= 0) return;
  if (mix_n > 8 || (latent & 3)) throw std::runtime_error("bias_euler: unsupported shape");
  struct {
    uint32_t rows, l4, mixn, pad;
    float mix[8];
  } c{uint32_t(rows), uint32_t(latent / 4), uint32_t(mix_n), 0, {}};
  for (int j = 0; j < mix_n; ++j) c.mix[j] = mix[j];
  cx.need(vel, size_t(rows) * size_t(latent) * size_t(mix_n), "euler vel");
  cx.need(bias, size_t(latent) * size_t(mix_n), "euler bias");
  cx.need(x, size_t(rows) * size_t(latent), "euler x");
  cx.need(xn, size_t(rows) * size_t(latent), "euler xn");
  if (!vel.buf || !bias.buf || !x.buf || !xn.buf) throw std::runtime_error("bias_euler: missing buffer");
  cx.run(s.euler, {bias}, {vel, x, xn}, &c, UINT((latent / 4 + 7) / 8), UINT((rows + 7) / 8), 1, "euler");
}

}  // namespace irn::dx::k
