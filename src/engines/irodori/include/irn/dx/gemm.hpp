// irodori: D3D12 版の行列積 (全結合 y = x W^T) のコンピュートシェーダー。fp32 のみ。
//
// 1 スレッドが出力の TR 行 × 4*TCV 列のタイルを受け持ち、積和をレジスタ上で行う (k を 4*KU 個ずつ読んでから足す)。
// 重みは読み込み時に「幅 16 列のパネル」に並べ替える: Wp[(p * K4 * 4 + k) * 16 + j] = W[p * 16 + j][k]
// (K4 = ceil(K / 4)。足りない k と列は 0)。スレッドは自分の列の重みを k の順に続けて読むことになる。
// 行数が少ないときは積和の量より「1 スレッドが k を順に回る時間」で決まるので、k の範囲を KS 個のスレッドに
// 分けて部分和を共有メモリ経由で合計する (KS > 1 の版)。部分和に分けるぶん丸め誤差も小さくなる。
// どの版を使うかは行数と列数から選ぶ (GemmSet::pick)。形ごとに作るものは無い。
//
// HLSL は配列を使わずに全部を名前つきの変数に展開して生成する (FXC は配列をレジスタに置かないことがあり、
// 配列で書くと数倍遅かった)。
#pragma once
#include <algorithm>
#include <cmath>
#include "irn/dx/core.hpp"

namespace irn::dx {

struct GemmVariant {
  int tr = 4, tcv = 2, ku = 4;  // タイル: tr 行 × 4*tcv 列、1 回の繰り返しで k を 4*ku 個
  int ks = 1;                   // k の分割数 (1 なら分割しない)
  int gx = 8, gy = 8;           // グループは gx 列タイル × gy 行タイル × ks 分割 (numthreads(gx, gy, ks))
};

inline std::string gemm_source(const GemmVariant& v) {
  std::string o;
  char b[512];
  auto add = [&](const char* fmt, auto... a) {
    std::snprintf(b, sizeof(b), fmt, a...);
    o += b;
    o += '\n';
  };
  const int TR = v.tr, TCV = v.tcv, KU = v.ku, KS = v.ks;
  const int nacc = TR * TCV;
  add("cbuffer C : register(b0) { uint S, K, N, LDX4, LDY4, K4, PS, XZ, YZ, WZ; }");
  add("StructuredBuffer<float4> W : register(t0);");
  add("RWStructuredBuffer<float4> Y : register(u0);");
  add("RWStructuredBuffer<float4> X : register(u1);");
  if (KS > 1) add("groupshared float4 part[%d];", v.gx * v.gy * KS * nacc);
  add("[numthreads(%d, %d, %d)]", v.gx, v.gy, KS);
  add("void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {");
  add("  const uint ct = gid.x * %d + tid.x, rt = gid.y * %d + tid.y, slice = tid.z;", v.gx, v.gy);
  add("  const uint c4 = ct * %d, r0 = rt * %d;", TCV, TR);
  add("  const bool live = c4 * 4 < N && r0 < S;");
  for (int i = 0; i < TR; ++i)
    for (int j = 0; j < TCV; ++j) add("  float4 a%d_%d = 0;", i, j);
  add("  if (live) {");
  for (int i = 0; i < TR; ++i) add("    const uint xr%d = gid.z * XZ + min(r0 + %d, S - 1) * LDX4;", i, i);
  add("    const uint nit = K4 / %d;", KU);
  add("    const uint it0 = slice * nit / %d, it1 = (slice + 1) * nit / %d;", KS, KS);
  add("    uint k4 = it0 * %d;", KU);
  add("    uint wo = gid.z * WZ + (c4 / 4) * PS + (c4 %% 4) + k4 * 16;");  // live なので c4 * 4 < N
  add("    [loop] for (uint it = it0; it < it1; ++it) {");
  for (int u = 0; u < KU; ++u)
    for (int i = 0; i < TR; ++i) add("      const float4 x%d_%d = X[xr%d + k4 + %d];", u, i, i, u);
  for (int u = 0; u < KU * 4; ++u)
    for (int j = 0; j < TCV; ++j) add("      const float4 w%d_%d = W[wo + %d];", u, j, u * 4 + j);
  for (int u = 0; u < KU * 4; ++u)
    for (int j = 0; j < TCV; ++j)
      for (int i = 0; i < TR; ++i) add("      a%d_%d += x%d_%d.%c * w%d_%d;", i, j, u / 4, i, "xyzw"[u % 4], u, j);
  add("      k4 += %d;", KU);
  add("      wo += %d;", KU * 16);
  add("    }");
  // 端数: 4*KU の倍数に満たない k (最後の分割だけが回る)。K が 4 の倍数でなければ最後の 1 組をマスクする。
  add("    if (slice == %d) {", KS - 1);
  add("      [loop] for (; k4 < K4; ++k4) {");
  add("        const bool m = k4 == K4 - 1;");
  add("        const uint rem = K & 3;");
  add("        const float4 mask = (m && rem) ? float4(1, rem > 1 ? 1 : 0, rem > 2 ? 1 : 0, 0) : float4(1, 1, 1, 1);");
  for (int i = 0; i < TR; ++i) add("        const float4 x%d = X[xr%d + k4] * mask;", i, i);
  for (int u = 0; u < 4; ++u)
    for (int j = 0; j < TCV; ++j) {
      add("        const float4 w%d_%d = W[wo + %d];", u, j, u * 4 + j);
      for (int i = 0; i < TR; ++i) add("        a%d_%d += x%d.%c * w%d_%d;", i, j, i, "xyzw"[u], u, j);
    }
  add("        wo += 16;");
  add("      }");
  add("    }");
  add("  }");
  if (KS > 1) {
    add("  const uint me = ((tid.y * %d + tid.x) * %d + tid.z) * %d;", v.gx, KS, nacc);
    for (int i = 0; i < TR; ++i)
      for (int j = 0; j < TCV; ++j) add("  part[me + %d] = a%d_%d;", i * TCV + j, i, j);
    add("  GroupMemoryBarrierWithGroupSync();");
    add("  if (tid.z != 0 || !live) return;");
    add("  const uint yb = gid.z * YZ;");
    // 部分和を 2 つずつ組にして足す (木の形)
    for (int q = 0; q < nacc; ++q) {
      for (int s = 0; s < KS; ++s) add("  float4 p%d_%d = part[me + %d];", q, s, s * nacc + q);
      for (int step = 1; step < KS; step *= 2)
        for (int s = 0; s + step < KS; s += 2 * step) add("  p%d_%d += p%d_%d;", q, s, q, s + step);
    }
    for (int i = 0; i < TR; ++i) {
      add("  if (r0 + %d < S) {", i);
      for (int j = 0; j < TCV; ++j)
        add("    if ((c4 + %d) * 4 < N) Y[yb + (r0 + %d) * LDY4 + c4 + %d] = p%d_0;", j, i, j, i * TCV + j);
      add("  }");
    }
  } else {
    add("  if (!live) return;");
    add("  const uint yb = gid.z * YZ;");
    for (int i = 0; i < TR; ++i) {
      add("  if (r0 + %d < S) {", i);
      for (int j = 0; j < TCV; ++j) add("    if ((c4 + %d) * 4 < N) Y[yb + (r0 + %d) * LDY4 + c4 + %d] = a%d_%d;", j, i, j, i, j);
      add("  }");
    }
  }
  add("}");
  return o;
}

// まとめて行う行列積 (注意の head ごとの行列積) のための、z 方向 (gid.z = 何番目の行列か) の間隔。すべて float4 単位。
struct GemmBatch {
  uint32_t count = 1;  // 行列の数
  uint32_t xz = 0, yz = 0, wz = 0;  // x / y / w の、行列 1 つぶんの間隔
  uint32_t ps = 0;     // w のパネル 1 つぶんの間隔 (0 なら K4 * 16 = 詰めて並べたもの)
};

// 行列積 1 回ぶんのコマンドを積む。w: パネルに並べ替えた重み、x: [S][ldx] (先頭 K 列を使う)、y: [S][ldy] (先頭 N 列に書く)。
// ldx、ldy、N は 4 の倍数。x と y のバッファ内の位置も 4 要素の倍数。
inline void gemm_run(Context& cx, const Kernel& k, const GemmVariant& v, Ref w, int K, int N, Ref x, int ldx, int S, Ref y, int ldy,
                     const char* kind = "dense", const GemmBatch& bt = {}) {
  if (S <= 0 || N <= 0 || K <= 0 || bt.count == 0) return;
  if ((ldx | ldy | N) & 3 || (x.off | y.off | w.off) & 3) throw std::runtime_error("gemm: widths and offsets must be multiples of 4");
  const uint32_t k4 = uint32_t((K + 3) / 4);
  const uint32_t c[10] = {uint32_t(S), uint32_t(K), uint32_t(N),     uint32_t(ldx / 4), uint32_t(ldy / 4),
                          k4,          bt.ps ? bt.ps : k4 * 16, bt.xz, bt.yz,             bt.wz};
  // シェーダーが触る範囲がバッファに収まっていることを確かめる (ルート記述子で渡したバッファには範囲の検査が無い)
  if (!w.buf || !x.buf || !y.buf) throw std::runtime_error("gemm: missing buffer");
  const size_t zlast = size_t(bt.count - 1), rlast = size_t(S - 1);
  if (size_t(c[6]) < size_t(k4) * 16) throw std::runtime_error("gemm: panel stride is smaller than a panel");
  cx.need(x, (zlast * bt.xz + size_t(k4)) * 4 + rlast * size_t(ldx), "gemm x");
  cx.need(y, zlast * bt.yz * 4 + rlast * size_t(ldy) + size_t(N), "gemm y");
  cx.need(w, (zlast * bt.wz + size_t((N - 1) / 16) * c[6] + size_t(k4) * 16) * 4, "gemm w");
  const int ctiles = (N / 4 + v.tcv - 1) / v.tcv, rtiles = (S + v.tr - 1) / v.tr;
  cx.run(k, {w}, {y, x}, c, UINT((ctiles + v.gx - 1) / v.gx), UINT((rtiles + v.gy - 1) / v.gy), bt.count, kind);
}

// 重み [N][K] (行優先。複数の部分を行方向につなげたもの) をパネルに並べ替える。戻り値の要素数は packed_size(N, K)。
inline size_t gemm_packed_size(int N, int K) { return size_t((N + 15) / 16) * size_t((K + 3) / 4) * 4 * 16; }
inline void gemm_pack(const float* w, int N, int K, float* out) {
  const size_t kp = size_t((K + 3) / 4) * 4;
  const int P = (N + 15) / 16;
  std::memset(out, 0, gemm_packed_size(N, K) * 4);
  for (int p = 0; p < P; ++p) {
    float* dst = out + size_t(p) * kp * 16;
    const int cols = std::min(16, N - p * 16);
    for (int j = 0; j < cols; ++j) {
      const float* src = w + size_t(p * 16 + j) * size_t(K);
      for (int k = 0; k < K; ++k) dst[size_t(k) * 16 + size_t(j)] = src[k];
    }
  }
}

// 行数に応じて使い分ける版の組。Context ごとに 1 つ作る (シェーダーのコンパイルはここで行う)。
class GemmSet {
 public:
  explicit GemmSet(Context& cx) {
    // 計測 (RX 7900 XTX) で決めた組。small → 行数が少ないとき、large → 多いとき。
    variants_ = {
        {2, 1, 4, 16, 4, 1},  // 出力がごく少ない: 小さいタイル、k を 16 分割
        {2, 1, 4, 4, 4, 4},   // 少ない: 小さいタイル、k を 4 分割
        {4, 2, 4, 4, 4, 4},   // 中くらい: 4 行 × 8 列のタイル、k を 4 分割
        {4, 2, 4, 2, 4, 8},   // 多い: k を 2 分割
        {4, 2, 4, 1, 8, 8},   // k が短い行列積 (注意のスコア) 用: 分割なし
        {2, 1, 4, 1, 8, 8},   // 同上、出力が少ないとき
    };
    std::vector<Context::KernelSpec> specs;
    for (size_t i = 0; i < variants_.size(); ++i)
      specs.push_back({"gemm" + std::to_string(i), gemm_source(variants_[i]), 1, 2, 10});
    kernels_ = cx.make_kernels(specs);
    // 調査用: 使う版を固定する
    if (const char* e = std::getenv("IRN_DX_GEMM")) force_ = std::atoi(e);
    if (const char* e = std::getenv("IRN_DX_GEMM_SHORT")) force_short_ = std::atoi(e);
  }
  // 出力の要素数 (S * N) で選ぶ: 仕事が少ないほど細かく分ける
  int pick(int S, int N) const { return pick_cells(double(S) * double(N)); }
  int pick_cells(double cells) const {
    if (force_ >= 0 && force_ < int(variants_.size())) return force_;
    if (cells <= t0_) return 0;
    if (cells <= t1_) return 1;
    if (cells <= t2_) return 2;
    return 3;
  }
  // k が短い (分割しても意味がない) 行列積のとき
  int pick_short(double cells) const {
    if (force_short_ >= 0 && force_short_ < int(variants_.size())) return force_short_;
    return cells <= ts_ ? 5 : 4;
  }
  void run(Context& cx, Ref w, int K, int N, Ref x, int ldx, int S, Ref y, int ldy, const char* kind = "dense") const {
    const int i = pick(S, N);
    gemm_run(cx, kernels_[size_t(i)], variants_[size_t(i)], w, K, N, x, ldx, S, y, ldy, kind);
  }
  void run_variant(Context& cx, int i, Ref w, int K, int N, Ref x, int ldx, int S, Ref y, int ldy, const char* kind,
                   const GemmBatch& bt) const {
    gemm_run(cx, kernels_[size_t(i)], variants_[size_t(i)], w, K, N, x, ldx, S, y, ldy, kind, bt);
  }
  void set_thresholds(double a, double b, double c) {
    t0_ = a;
    t1_ = b;
    t2_ = c;
  }
  size_t count() const { return variants_.size(); }
  const GemmVariant& variant(size_t i) const { return variants_[i]; }
  const Kernel& kernel(size_t i) const { return kernels_[i]; }

 private:
  std::vector<GemmVariant> variants_;
  std::vector<Kernel> kernels_;
  double t0_ = 24e3, t1_ = 130e3, t2_ = 1.5e6, ts_ = 100e3;
  int force_ = -1, force_short_ = -1;
};

// 全結合 y = x W^T。重み [out][in] (行優先)。同じ入力を使う層は行方向につなげて 1 回の行列積にできる。
struct Dense {
  DevBuf w;  // パネルに並べ替えた重み
  int in = 0, out = 0;
  void load(Context& cx, const std::vector<const TensorView*>& parts) {
    in = int(parts.at(0)->shape.at(1));
    out = 0;
    for (const TensorView* t : parts) {
      if (t->shape.size() != 2 || int(t->shape[1]) != in) throw std::runtime_error("Dense: shape mismatch");
      out += int(t->shape[0]);
    }
    std::vector<float> packed(gemm_packed_size(out, in));
    if (parts.size() == 1) {
      gemm_pack(parts[0]->data, out, in, packed.data());
    } else {
      std::vector<float> cat(size_t(out) * size_t(in));
      size_t off = 0;
      for (const TensorView* t : parts) {
        std::memcpy(cat.data() + off, t->data, t->size() * 4);
        off += t->size();
      }
      gemm_pack(cat.data(), out, in, packed.data());
    }
    w.upload(cx, packed.data(), packed.size());
  }
  // y[r][0..out) = x[r][0..in) W^T。ldx / ldy は x / y の 1 行の要素数。
  void forward(Context& cx, const GemmSet& g, Ref x, int ldx, int rows, Ref y, int ldy, const char* kind = "dense") const {
    g.run(cx, Ref(const_cast<DevBuf*>(&w)), in, out, x, ldx, rows, y, ldy, kind);
  }
};

}  // namespace irn::dx
