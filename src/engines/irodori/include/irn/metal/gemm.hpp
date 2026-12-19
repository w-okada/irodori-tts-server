// irodori: Metal 版の行列積 (全結合 y = x W^T)。fp32 のみ。既定は自作のコンピュートシェーダー
// (MSL。Direct3D 12 版 irn/dx/gemm.hpp と同じ作り) だけで計算する。OS の MPSMatrixMultiplication は、明示的に有効にしたとき
// (環境変数 IRN_METAL_MPS=1、または set_mps_request) だけ、形で使い分ける。
// 既定で使わない理由: MPS は速い (下の計測) が、M1 / macOS 14.7.4 でまれに結果の一部が NaN になる現象があり (下の注意)、
// 原因を特定できていないため。
//
// M1 での計測:
//   - 出力の列が多い行列積は MPS が速い (1.5〜2.0 TFLOPS。自作は 1.0〜1.2 TFLOPS で頭打ち)。精度は同じ (k の順に 1 本で足す fp32)。
//   - 行数が少ない行列積は、どちらの方式でも重みを全部読む時間 (メモリーの帯域、約 50〜60 GB/s) で決まる。
//   - MPS の時間は行数の 64 行きざみで階段になる (129〜192 行は同じ時間)。
// MPS を有効にしたときの使い分け:
//   - 出力が 64 の倍数で 128 列以上の全結合 (GemmSet::use_mps) → MPS (mps_run)。重みは転置した [K][N] の行優先で置く。
//     畳み込み (行が重なる入力) は MPS が受け付けないので、タップごとの行列積に分けて足し込む (beta = 1) か、
//     「taps 行おきの出力行」ごとの行列積に分ける (dec_metal.hpp)。
//   - それ以外 (注意の head ごとの行列積、出力の列が少ない行列積、復号の最後の段) → 自作のシェーダー (run / run_variant)
// MPS を使わないとき (既定) は、全部の行列積が下の「幅 16 列のパネル」に並べた重みと自作のシェーダー (run / run_variant) になる。
// MPS の注意 (どれも mps_run の中で対処している):
//   - 引数がおかしいと例外ではなく assert でプロセスを止めるので、渡す前に全部確かめる。
//   - 行数 8〜39・出力 512 列以上の行列積を 1 回でも実行すると、そのプロセスでは以後、出力の列が多い行列積が 4 割遅くなる
//     → その範囲の行数は 40 行にふくらませて計算する (mps_padded)。
//   - 行数が 3 万を超えると急に遅くなる → 16384 行以下に分ける。
//   - シェーダーの検証 (MTL_SHADER_VALIDATION=1) の下では MPS の結果が壊れる (自作のシェーダーは通る)。検証は MPS を使わない設定 (既定) で行う。
//   - まれに、結果の一部 (64 行のタイルの偶数列) が NaN になる (下の mps_fallback の説明。原因は不明)。これは mps_run では防げないので、
//     各部品 (DiT・テキスト側・復号) がホストに戻した結果の NaN を見て、MPS 用に並べた重みのまま自作のシェーダー (gemm_run_kmajor) で
//     計算し直し、以後そのプロセスでは MPS を使わない。IRN_METAL_MPS_FALLBACK=1 で最初からその経路、
//     IRN_METAL_TEST_FALLBACK=1 で「最初の結果に NaN があった」ことにして切り替えを試せる。
//
// 1 スレッドが出力の TR 行 × 4*TCV 列のタイルを受け持ち、積和をレジスタ上で行う (k を 4*KU 個ずつ読んでから足す)。
// 重みは読み込み時に「幅 16 列のパネル」に並べ替える: Wp[(p * K4 * 4 + k) * 16 + j] = W[p * 16 + j][k]
// (K4 = ceil(K / 4)。足りない k と列は 0)。スレッドは自分の列の重みを k の順に続けて読むことになる。
// 行数が少ないときは積和の量より「1 スレッドが k を順に回る時間」で決まるので、k の範囲を KS 個のスレッドに
// 分けて部分和を共有メモリ経由で合計する (KS > 1 の版)。部分和に分けるぶん丸め誤差も小さくなる。
// どの版を使うかは行数と列数から選ぶ (GemmSet::pick)。形ごとに作るものは無い。
//
// MSL は配列を使わずに全部を名前つきの変数に展開して生成する (D3D12 版と同じ)。
#pragma once
#include <algorithm>
#include <cmath>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "irn/metal/core.hpp"

namespace irn::metal {

struct GemmVariant {
  int tr = 4, tcv = 2, ku = 4;  // タイル: tr 行 × 4*tcv 列、1 回の繰り返しで k を 4*ku 個
  int ks = 1;                   // k の分割数 (1 なら分割しない)
  int gx = 8, gy = 8;           // グループは gx 列タイル × gy 行タイル × ks 分割 (1 グループのスレッド数 = (gx, gy, ks))
};

// kmajor: 重みが MPS 用の並び ([K][N] の行優先) のまま読む版 (GemmSet::mps_run の予備の経路)。定数に WK4 (k を 1 つ進めたときの
// 間隔、float4 単位) と ACC (0 でなければ y に足し込む) が増える。K は 4 の倍数に限る。
inline std::string gemm_source(const GemmVariant& v, bool kmajor = false) {
  std::string o;
  char b[512];
  auto add = [&](const char* fmt, auto... a) {
    std::snprintf(b, sizeof(b), fmt, a...);
    o += b;
    o += '\n';
  };
  const int TR = v.tr, TCV = v.tcv, KU = v.ku, KS = v.ks;
  const int nacc = TR * TCV;
  int mode = 0;
  if (const char* e = std::getenv("IRN_METAL_GEMM_MODE")) mode = std::atoi(e);
  add("#include <metal_stdlib>");
  add("using namespace metal;");
  add("struct C { uint S, K, N, LDX4, LDY4, K4, PS, XZ, YZ, WZ%s; };", kmajor ? ", WK4, ACC" : "");
  add("kernel void k_main(device const float4* W [[buffer(0)]], device float4* Y [[buffer(1)]], device const float4* X [[buffer(2)]],");
  add("                   constant C& c [[buffer(3)]], uint3 gid [[threadgroup_position_in_grid]],");
  add("                   uint3 tid [[thread_position_in_threadgroup]]) {");
  add("  const uint S = c.S, K = c.K, N = c.N, LDX4 = c.LDX4, LDY4 = c.LDY4, K4 = c.K4;");
  if (KS > 1) add("  threadgroup float4 part[%d];", v.gx * v.gy * KS * nacc);
  add("  const uint ct = gid.x * %d + tid.x, rt = gid.y * %d + tid.y, slice = tid.z;", v.gx, v.gy);
  add("  const uint c4 = ct * %d, r0 = rt * %d;", TCV, TR);
  add("  const bool live = c4 * 4 < N && r0 < S;");
  for (int i = 0; i < TR; ++i)
    for (int j = 0; j < TCV; ++j) add("  float4 a%d_%d = float4(0.0f);", i, j);
  add("  if (live) {");
  for (int i = 0; i < TR; ++i) add("    const uint xr%d = gid.z * c.XZ + min(r0 + %d, S - 1) * LDX4;", i, i);
  add("    const uint nit = K4 / %d;", KU);
  add("    const uint it0 = slice * nit / %d, it1 = (slice + 1) * nit / %d;", KS, KS);
  add("    uint k4 = it0 * %d;", KU);
  if (kmajor) add("    const uint WK4 = c.WK4;");
  if (kmajor) add("    uint wo = c4 + k4 * 4 * WK4;");
  else add("    uint wo = gid.z * c.WZ + (c4 / 4) * c.PS + (c4 %% 4) + k4 * 16;");  // live なので c4 * 4 < N
  add("    for (uint it = it0; it < it1; ++it) {");
  for (int u = 0; u < KU; ++u)
    for (int i = 0; i < TR; ++i) add("      const float4 x%d_%d = X[xr%d + k4 + %d];", u, i, i, u);
  for (int u = 0; u < KU * 4; ++u)
    for (int j = 0; j < TCV; ++j) {
      if (kmajor) add("      const float4 w%d_%d = W[wo + %d * WK4 + %d];", u, j, u, j);
      else add("      const float4 w%d_%d = W[wo + %d];", u, j, u * 4 + j);
    }
  for (int u = 0; u < KU * 4; ++u)
    for (int j = 0; j < TCV; ++j)
      for (int i = 0; i < TR; ++i) {
        if (mode == 1) add("      a%d_%d = fma(float4(x%d_%d.%c), w%d_%d, a%d_%d);", i, j, u / 4, i, "xyzw"[u % 4], u, j, i, j);
        else add("      a%d_%d += x%d_%d.%c * w%d_%d;", i, j, u / 4, i, "xyzw"[u % 4], u, j);
      }
  add("      k4 += %d;", KU);
  if (kmajor) add("      wo += %d * WK4;", KU * 4);
  else add("      wo += %d;", KU * 16);
  add("    }");
  // 端数: 4*KU の倍数に満たない k (最後の分割だけが回る)。K が 4 の倍数でなければ最後の 1 組をマスクする。
  add("    if (slice == %d) {", KS - 1);
  add("      for (; k4 < K4; ++k4) {");
  add("        const bool m = k4 == K4 - 1;");
  add("        const uint rem = K & 3;");
  add("        const float4 mask = (m && rem != 0) ? float4(1.0f, rem > 1 ? 1.0f : 0.0f, rem > 2 ? 1.0f : 0.0f, 0.0f) : float4(1.0f);");
  for (int i = 0; i < TR; ++i) add("        const float4 x%d = X[xr%d + k4] * mask;", i, i);
  for (int u = 0; u < 4; ++u)
    for (int j = 0; j < TCV; ++j) {
      if (kmajor) add("        const float4 w%d_%d = W[wo + %d * WK4 + %d];", u, j, u, j);
      else add("        const float4 w%d_%d = W[wo + %d];", u, j, u * 4 + j);
      for (int i = 0; i < TR; ++i) add("        a%d_%d += x%d.%c * w%d_%d;", i, j, i, "xyzw"[u], u, j);
    }
  if (kmajor) add("        wo += 4 * WK4;");
  else add("        wo += 16;");
  add("      }");
  add("    }");
  add("  }");
  if (KS > 1) {
    add("  const uint me = ((tid.y * %d + tid.x) * %d + tid.z) * %d;", v.gx, KS, nacc);
    for (int i = 0; i < TR; ++i)
      for (int j = 0; j < TCV; ++j) add("  part[me + %d] = a%d_%d;", i * TCV + j, i, j);
    add("  threadgroup_barrier(mem_flags::mem_threadgroup);");
    add("  if (tid.z != 0 || !live) return;");
    add("  const uint yb = gid.z * c.YZ;");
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
    add("  const uint yb = gid.z * c.YZ;");
    for (int i = 0; i < TR; ++i) {
      add("  if (r0 + %d < S) {", i);
      for (int j = 0; j < TCV; ++j) {
        if (kmajor) {
          add("    if ((c4 + %d) * 4 < N) {", j);
          add("      const uint yi = yb + (r0 + %d) * LDY4 + c4 + %d;", i, j);
          add("      Y[yi] = c.ACC != 0 ? Y[yi] + a%d_%d : a%d_%d;", i, j, i, j);
          add("    }");
        } else {
          add("    if ((c4 + %d) * 4 < N) Y[yb + (r0 + %d) * LDY4 + c4 + %d] = a%d_%d;", j, i, j, i, j);
        }
      }
      add("  }");
    }
  }
  add("}");
  return o;
}

inline Context::KernelSpec gemm_spec(const std::string& name, const GemmVariant& v, bool fast_math = false, bool kmajor = false) {
  if (kmajor && v.ks != 1) throw std::runtime_error("gemm: the k-major kernel does not split k");
  Context::KernelSpec sp;
  sp.name = name;
  sp.source = gemm_source(v, kmajor);
  sp.nsrv = 1;
  sp.nuav = 2;
  sp.nconst = kmajor ? 12 : 10;
  sp.tx = v.gx;
  sp.ty = v.gy;
  sp.tz = v.ks;
  sp.fast_math = fast_math;
  return sp;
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
  // シェーダーが触る範囲がバッファに収まっていることを確かめる (Metal のバッファには範囲の検査が無い)
  if (!w.buf || !x.buf || !y.buf) throw std::runtime_error("gemm: missing buffer");
  const size_t zlast = size_t(bt.count - 1), rlast = size_t(S - 1);
  if (size_t(c[6]) < size_t(k4) * 16) throw std::runtime_error("gemm: panel stride is smaller than a panel");
  cx.need(x, (zlast * bt.xz + size_t(k4)) * 4 + rlast * size_t(ldx), "gemm x");
  cx.need(y, zlast * bt.yz * 4 + rlast * size_t(ldy) + size_t(N), "gemm y");
  cx.need(w, (zlast * bt.wz + size_t((N - 1) / 16) * c[6] + size_t(k4) * 16) * 4, "gemm w");
  const int ctiles = (N / 4 + v.tcv - 1) / v.tcv, rtiles = (S + v.tr - 1) / v.tr;
  cx.add_cost(double(S) * double(K) * double(N) * double(bt.count));
  cx.run(k, {w}, {y, x}, c, UINT((ctiles + v.gx - 1) / v.gx), UINT((rtiles + v.gy - 1) / v.gy), bt.count, kind);
}

// 重みが [K][N] の行優先 (MPS 用の並び) のままの行列積。y の先頭 N 列 = (acc ? y : 0) + x の先頭 K 列 · W。
inline void gemm_run_kmajor(Context& cx, const Kernel& k, const GemmVariant& v, Ref w, int K, int N, Ref x, int ldx, int S, Ref y, int ldy,
                            bool acc, const char* kind) {
  if (S <= 0 || N <= 0 || K <= 0) return;
  if ((ldx | ldy | N | K) & 3 || (x.off | y.off | w.off) & 3) throw std::runtime_error("gemm (k-major): widths and offsets must be multiples of 4");
  if (!w.buf || !x.buf || !y.buf) throw std::runtime_error("gemm (k-major): missing buffer");
  if (ldx < K || ldy < N) throw std::runtime_error("gemm (k-major): rows are narrower than the matrix");
  const uint32_t c[12] = {uint32_t(S), uint32_t(K), uint32_t(N), uint32_t(ldx / 4), uint32_t(ldy / 4), uint32_t(K / 4),
                          0,           0,           0,           0,                 uint32_t(N / 4),   acc ? 1u : 0u};
  cx.need(x, size_t(S - 1) * size_t(ldx) + size_t(K), "gemm x");
  cx.need(y, size_t(S - 1) * size_t(ldy) + size_t(N), "gemm y");
  cx.need(w, size_t(K) * size_t(N), "gemm w");
  const int ctiles = (N / 4 + v.tcv - 1) / v.tcv, rtiles = (S + v.tr - 1) / v.tr;
  cx.add_cost(double(S) * double(K) * double(N));
  cx.run(k, {w}, {y, x}, c, UINT((ctiles + v.gx - 1) / v.gx), UINT((rtiles + v.gy - 1) / v.gy), 1, kind);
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
// MPS を使うかどうかのプログラムからの指定 (-1: 指定なし = 環境変数 IRN_METAL_MPS、無ければ使わない。0: 使わない。1: 使う)。
// GemmSet (プロセスに 1 つ。Shared) を作るときに読むので、最初の部品を作る前に設定する。
inline int& mps_request() {
  static int v = -1;
  return v;
}

class GemmSet {
 public:
  explicit GemmSet(Context& cx) {
    // 計測 (M1) で決めた組。Apple の GPU では 1 回の繰り返しで読む k を少なくする (ku = 1) ほうが速く、
    // k の分割は出力の列が少ないとき (と、出力がごく少ないとき) にしか効かない (細かく分けた版は 20〜60 GFLOPS まで落ちる)。
    // 行数が少ない行列積は、どの版でも MPS でも「重みを全部読む時間」(メモリーの帯域、約 50〜60 GB/s) で決まる。
    variants_ = {
        {2, 1, 1, 1, 8, 8},   // 出力がごく少ない: 小さいタイル
        {4, 2, 1, 4, 4, 4},   // 少ない、または出力の列が少ない: k を 4 分割
        {4, 2, 1, 1, 4, 16},  // 中くらい (多いときと同じ)
        {4, 2, 1, 1, 4, 16},  // 多い: 4 行 × 8 列のタイル、分割なし
        {4, 2, 1, 1, 4, 16},  // k が短い行列積 (注意のスコア) 用
        {2, 1, 1, 1, 8, 8},   // 同上、出力が少ないとき
    };
    std::vector<Context::KernelSpec> specs;
    for (size_t i = 0; i < variants_.size(); ++i) specs.push_back(gemm_spec("gemm" + std::to_string(i), variants_[i]));
    specs.push_back(gemm_spec("gemm_kmajor", kmajor_variant_, false, true));
    kernels_ = cx.make_kernels(specs);
    kmajor_ = std::move(kernels_.back());
    kernels_.pop_back();
    // 調査用: 使う版を固定する
    if (const char* e = std::getenv("IRN_METAL_GEMM")) force_ = std::atoi(e);
    if (const char* e = std::getenv("IRN_METAL_GEMM_SHORT")) force_short_ = std::atoi(e);
    if (const char* e = std::getenv("IRN_METAL_MPS")) mps_ = std::atoi(e) != 0;
    if (mps_request() >= 0) mps_ = mps_request() != 0;  // プログラムからの指定が環境変数より優先
    if (const char* e = std::getenv("IRN_METAL_MPS_FALLBACK")) mps_fallback_ = std::atoi(e) != 0;
    if (const char* e = std::getenv("IRN_METAL_MPS_MIN_N")) mps_min_n_ = std::atoi(e);
    if (const char* e = std::getenv("IRN_METAL_GEMM_T")) std::sscanf(e, "%lf,%lf,%lf,%lf", &t0_, &t1_, &t2_, &ts_);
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

  // ---- MPS ----
  // 重み [N][K] (K = 入力の幅) の行列積を MPS に任せるか。M1 の計測では、出力の列が 64 の倍数で 128 以上のときに
  // MPS が速い (96・160 列などは自作のほうが速い)。
  // (K が 4 の倍数であることは、予備の経路 (下の mps_fallback) のシェーダーが求める)
  bool use_mps(int N, int K) const { return mps_ && N >= mps_min_n_ && N % 64 == 0 && K >= 16 && K % 4 == 0; }
  bool mps_enabled() const { return mps_; }
  // 予備の経路: MPS 用に並べた重みのまま、自作のシェーダーで計算する (MPS より 3〜4 割遅い)。
  // M1 (macOS 14.7) で、MPSMatrixMultiplication が「特定の出力バッファの、先頭から数 MiB の範囲にかかる 64 行のタイルの偶数列」に
  // NaN を書く現象を確認している (入力・重み・出力の元の中身は正常。同じバッファへ自作のシェーダーで書けば正しい。別の新しい
  // バッファへ MPS で書けば正しい。単体のプログラムでは再現できず、起きる条件はわかっていない)。そこで、各部品はホストに戻した
  // 結果に NaN があれば (入力が有限なのに) mps_fallback(true) にして計算し直す。一度切り替えたら、そのプロセスでは戻さない。
  bool mps_fallback() const { return mps_fallback_; }
  void set_mps_fallback(bool on) const { mps_fallback_ = on; }
  // y[S][ldy] の先頭 N 列 = (acc ? y : 0) + x[S][ldx] の先頭 K 列 · W。w: [K][N] の行優先 (mps_pack の並び)。
  // x の行は重なってはいけない (ldx >= K)。x・y・w は別のバッファ。
  void mps_run(Context& cx, Ref w, int K, int N, Ref x, int ldx, int S, Ref y, int ldy, bool acc, const char* kind = "dense") const {
    if (S <= 0 || N <= 0 || K <= 0) return;
    if (!w.buf || !x.buf || !y.buf) throw std::runtime_error("mps gemm: missing buffer");
    if (ldx < K || ldy < N) throw std::runtime_error("mps gemm: rows are narrower than the matrix");
    if (x.buf == y.buf || w.buf == y.buf) throw std::runtime_error("mps gemm: output aliases an input");
    // MPSMatrix は「行数 × 1 行のバイト数」がバッファに収まることを求める。DevBuf の末尾の余白 (64 要素) までは使ってよい。
    auto fits = [](const Ref& r, size_t rows, size_t ld, size_t cols) {
      return r.buf->res && r.off + (rows - 1) * ld + cols <= r.buf->n && r.off + rows * ld <= r.buf->n + 64;
    };
    if (!fits(x, size_t(S), size_t(ldx), size_t(K))) throw std::runtime_error(std::string("mps gemm: x does not fit its buffer (") + kind + ")");
    if (!fits(y, size_t(S), size_t(ldy), size_t(N))) throw std::runtime_error(std::string("mps gemm: y does not fit its buffer (") + kind + ")");
    if (!fits(w, size_t(K), size_t(N), size_t(N))) throw std::runtime_error(std::string("mps gemm: w does not fit its buffer (") + kind + ")");
    if (mps_fallback_) {
      gemm_run_kmajor(cx, kmajor_, kmajor_variant_, w, K, N, x, ldx, S, y, ldy, acc, kind);
      return;
    }
    // 行数が 8〜39 で出力の列が多い行列積は、自前の作業用バッファで 40 行にふくらませて計算する (下の mps_padded の説明)
    if (S >= kMpsBadLo && S < kMpsBadHi && N > kMpsBadCols) {
      mps_padded(cx, w, K, N, x, ldx, S, y, ldy, acc, kind);
      return;
    }
    mps_encode(cx, w, K, N, x, ldx, S, y, ldy, acc, kind);
  }

 private:
  // M1 (macOS 14) の MPSMatrixMultiplication は、行数が 8〜39 で出力が 512 列以上の行列積を 1 回でも実行すると、そのプロセスでは
  // それ以後ずっと、出力の列が多い行列積 (4608 列以上) が 1.5〜1.7 TFLOPS から 0.85〜0.95 TFLOPS に落ちる
  // (行数 1〜7 と 40 以上では起きない。256 列以下でも起きない)。そこで、その範囲の行数では 40 行ぶんを
  // 計算して要る行だけを写す。行数が少ない行列積の時間は重みを読む時間で決まるので、40 行にしても時間はほとんど変わらない。
  //   x: 40 行ぶんがバッファに収まっていればそのまま読む (余分な行の中身は何でもよい)。収まらなければ作業用に写す。
  //   y: 余分な行を呼び出し側のバッファに書くわけにいかないので、作業用 [40][N] に書いてから S 行を写す。
  void mps_padded(Context& cx, Ref w, int K, int N, Ref x, int ldx, int S, Ref y, int ldy, bool acc, const char* kind) const {
    const int P = kMpsBadHi;
    Ref xin = x;
    int ldin = ldx;
    if (!(x.off + size_t(P - 1) * size_t(ldx) + size_t(K) <= x.buf->n && x.off + size_t(P) * size_t(ldx) <= x.buf->n + 64)) {
      if (mps_sx_.n < size_t(P) * size_t(K)) mps_sx_.ensure(cx, size_t(P) * size_t(K));
      if (ldx == K) {
        cx.copy(Ref(mps_sx_), x, size_t(S) * size_t(K));
      } else {
        for (int r = 0; r < S; ++r) cx.copy(Ref(mps_sx_, size_t(r) * size_t(K)), x + size_t(r) * size_t(ldx), size_t(K));
      }
      xin = Ref(mps_sx_);
      ldin = K;
    }
    if (mps_sy_.n < size_t(P) * size_t(N)) mps_sy_.ensure(cx, size_t(P) * size_t(N));
    auto rows_copy = [&](Ref dst, int ldd, Ref src, int lds) {
      if (ldd == N && lds == N) {
        cx.copy(dst, src, size_t(S) * size_t(N));
        return;
      }
      for (int r = 0; r < S; ++r) cx.copy(dst + size_t(r) * size_t(ldd), src + size_t(r) * size_t(lds), size_t(N));
    };
    if (acc) rows_copy(Ref(mps_sy_), N, y, ldy);
    mps_encode(cx, w, K, N, xin, ldin, P, Ref(mps_sy_), N, acc, kind);
    rows_copy(y, ldy, Ref(mps_sy_), N);
  }
  void mps_encode(Context& cx, Ref w, int K, int N, Ref x, int ldx, int S, Ref y, int ldy, bool acc, const char* kind) const {
    // MPS は行数が 3 万を超えたあたりから急に遅くなる (M1 で 1.8 → 0.5 TFLOPS) ので、行を kMpsRows 以下の同じくらいの
    // 大きさに分けて積む。分けた 1 つが 1 つの演算として数えられる (コマンドバッファの区切りもその単位)。
    const int chunks = (S + kMpsRows - 1) / kMpsRows;
    for (int ci = 0; ci < chunks; ++ci) {
      const int r0 = int(int64_t(S) * ci / chunks), r1 = int(int64_t(S) * (ci + 1) / chunks);
      const int rows = r1 - r0;
      const size_t xo = x.off + size_t(r0) * size_t(ldx), yo = y.off + size_t(r0) * size_t(ldy);
      @autoreleasepool {
        id<MTLCommandBuffer> cb = cx.external();
        MPSMatrix* mx = [[MPSMatrix alloc] initWithBuffer:x.buf->res
                                                   offset:xo * 4
                                               descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:NSUInteger(rows) columns:NSUInteger(K) rowBytes:NSUInteger(ldx) * 4 dataType:MPSDataTypeFloat32]];
        MPSMatrix* mw = [[MPSMatrix alloc] initWithBuffer:w.buf->res
                                                   offset:w.off * 4
                                               descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:NSUInteger(K) columns:NSUInteger(N) rowBytes:NSUInteger(N) * 4 dataType:MPSDataTypeFloat32]];
        MPSMatrix* my = [[MPSMatrix alloc] initWithBuffer:y.buf->res
                                                   offset:yo * 4
                                               descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:NSUInteger(rows) columns:NSUInteger(N) rowBytes:NSUInteger(ldy) * 4 dataType:MPSDataTypeFloat32]];
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:cx.dev
                                                                        transposeLeft:NO
                                                                       transposeRight:NO
                                                                           resultRows:NSUInteger(rows)
                                                                        resultColumns:NSUInteger(N)
                                                                      interiorColumns:NSUInteger(K)
                                                                                alpha:1.0
                                                                                 beta:acc ? 1.0 : 0.0];
        [mm encodeToCommandBuffer:cb leftMatrix:mx rightMatrix:mw resultMatrix:my];
      }
      cx.add_cost(double(rows) * double(K) * double(N));
      cx.external_done(kind);
    }
  }
  static constexpr int kMpsRows = 16384;
  static constexpr int kMpsBadLo = 8, kMpsBadHi = 40, kMpsBadCols = 256;
  mutable DevBuf mps_sx_, mps_sy_;  // mps_padded の作業用
  mutable bool mps_fallback_ = false;
  GemmVariant kmajor_variant_{4, 2, 1, 1, 4, 16};
  Kernel kmajor_;


 private:
  std::vector<GemmVariant> variants_;
  std::vector<Kernel> kernels_;
  double t0_ = 6e3, t1_ = 40e3, t2_ = 1.5e6, ts_ = 100e3;
  int force_ = -1, force_short_ = -1;
  bool mps_ = false;  // 既定は使わない (IRN_METAL_MPS=1 か set_mps_request(1) で使う)
  int mps_min_n_ = 128;
};

// 重み [N][K] (行優先) を MPS 用の [K][N] に置き直す (転置)。out は N * K 要素。
inline void mps_pack(const float* w, int N, int K, float* out) {
  constexpr int B = 32;  // 小さな区画ごとに写す (どちらの配列も飛び飛びに触らないように)
  for (int n0 = 0; n0 < N; n0 += B)
    for (int k0 = 0; k0 < K; k0 += B) {
      const int n1 = std::min(N, n0 + B), k1 = std::min(K, k0 + B);
      for (int n = n0; n < n1; ++n) {
        const float* src = w + size_t(n) * size_t(K);
        for (int k = k0; k < k1; ++k) out[size_t(k) * size_t(N) + size_t(n)] = src[k];
      }
    }
}

// 全結合 y = x W^T。重み [out][in] (行優先)。同じ入力を使う層は行方向につなげて 1 回の行列積にできる。
struct Dense {
  DevBuf w;  // mps なら [in][out] の行優先、そうでなければパネルに並べ替えた重み
  int in = 0, out = 0;
  bool mps = false;
  void load(Context& cx, const GemmSet& g, const std::vector<const TensorView*>& parts) {
    in = int(parts.at(0)->shape.at(1));
    out = 0;
    for (const TensorView* t : parts) {
      if (t->shape.size() != 2 || int(t->shape[1]) != in) throw std::runtime_error("Dense: shape mismatch");
      out += int(t->shape[0]);
    }
    mps = g.use_mps(out, in);
    // 統合メモリなので、並べ替えた結果をデバイスのバッファに直接書く
    cx.flush();
    if (mps) {
      w.ensure(cx, size_t(out) * size_t(in));
      int row = 0;
      for (const TensorView* t : parts) {
        const int n = int(t->shape[0]);
        // 部分ごとに、出力の列 row.. に写す
        constexpr int B = 32;
        for (int n0 = 0; n0 < n; n0 += B)
          for (int k0 = 0; k0 < in; k0 += B) {
            const int n1 = std::min(n, n0 + B), k1 = std::min(in, k0 + B);
            for (int nn = n0; nn < n1; ++nn) {
              const float* src = t->data + size_t(nn) * size_t(in);
              for (int k = k0; k < k1; ++k) w.ptr[size_t(k) * size_t(out) + size_t(row + nn)] = src[k];
            }
          }
        row += n;
      }
      return;
    }
    w.ensure(cx, gemm_packed_size(out, in));
    if (parts.size() == 1) {
      gemm_pack(parts[0]->data, out, in, w.ptr);
    } else {
      std::vector<float> cat(size_t(out) * size_t(in));
      size_t off = 0;
      for (const TensorView* t : parts) {
        std::memcpy(cat.data() + off, t->data, t->size() * 4);
        off += t->size();
      }
      gemm_pack(cat.data(), out, in, w.ptr);
    }
  }
  // y[r][0..out) = x[r][0..in) W^T。ldx / ldy は x / y の 1 行の要素数。
  void forward(Context& cx, const GemmSet& g, Ref x, int ldx, int rows, Ref y, int ldy, const char* kind = "dense") const {
    if (mps) g.mps_run(cx, Ref(const_cast<DevBuf*>(&w)), in, out, x, ldx, rows, y, ldy, false, kind);
    else g.run(cx, Ref(const_cast<DevBuf*>(&w)), in, out, x, ldx, rows, y, ldy, kind);
  }
};

}  // namespace irn::metal
