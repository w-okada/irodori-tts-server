// irodori: DACVAE デコーダ (潜在表現 [T][D] → 波形 [T * hop]) の CUDA 版。TensorRT も cuDNN も使わない。
// 行列積は cuBLAS の sgemm、それ以外 (Snake、残差、バイアス、並べ替え、最後の畳み込みと tanh) は自前のカーネル
// (src/cuda/dec_kernels.cu)。fp32 のみで、TF32 も使わない (core.hpp の Context が明示する)。
// CPU 版 (irn/dacvae.hpp) と同じ計算: 透かしの経路は通さず、weight norm は読み込み時にたたむ。
//
// 計算のしかた (im2col を作らない):
//   活性は「1 列 = 1 時刻」の列優先の行列 [C][列数] で持つ。k = 7 の畳み込みは、連続する 7 列 (7C 個) が
//   そのまま im2col の 1 列になるので、lda = 7C として 7 列おきに読む sgemm を位相 0..6 の 7 回呼ぶ
//   ([Cout][7 Cin] x [7 Cin][列数 / 7])。膨張 d の畳み込みは、直前の Snake が「t % d ごとにまとめた並び」
//   (dec_kernels.hpp の DecLayout) に書き出すので膨張 1 と同じ形になる。1x1 は並びに関係なく sgemm 1 回。
//   残差を足すカーネルが並びを時刻順に戻す。列数が少ないときはタップごとの sgemm (7 回、足し込み) の方が速い。
//   転置畳み込み (k = 2u、stride = u、pad = u/2) は、出力の位相の前半 (x[t-1], x[t] を使う) と後半
//   (x[t], x[t+1]) の 2 つの行列 [u/2 * Cout][2 Cin] に分け、同じく lda = 2 Cin で偶数 / 奇数の t を 1 回ずつ。
//   出力は時刻順の [T * u][Cout] に直接書かれる。
// 長さごとに作り直すものは無い (どの長さでも同じカーネルと sgemm)。長い発話は window フレームごとに分け、
// 継ぎ目は受容野 (片側 halo フレーム) だけ重ねて計算する (結果は一括と同じ)。
#pragma once
#include <cmath>
#include <cstdio>
#include <memory>
#include "irn/cuda/core.hpp"
#include "irn/cuda/dec_kernels.hpp"
#include "irn/nn.hpp"
#include "irn/pth.hpp"

namespace irn::cuda {

struct DecOptions {
  int max_frames = 1500;   // 1 発話の最長フレーム数
  int window = 768;        // 1 回の計算で扱う最長フレーム数 (作業用メモリはこれで決まる: 約 2.1 MiB / フレーム)。長い発話は分ける
  int stream_first = 25;   // ストリーミングの最初のブロックのフレーム数 (以後は倍々)
  float tap_ratio = 9.0f;  // k = 7 の畳み込み: 列数 < tap_ratio * Cout ならタップごとの sgemm、それ以外は位相ごと
  float up_ratio = 1.0f;   // 転置畳み込み: 入力の列数 < up_ratio * Cin なら入力 1 列ずつの sgemm、それ以外は 2 列ずつ
  bool preallocate = true; // 作業用のバッファを window の大きさで先に確保する
  bool warmup = true;      // 作成時に短い入力を 1 回流す (cuBLAS の初回の準備を済ませる)
  bool profile = false;    // 調査用: 層の種類ごとの時間 (演算ごとに同期するので遅くなる)
};

constexpr int kDecStages = 4;

// weights.pth から読んでたたんだ重み (ホスト)。並びは PyTorch のまま。
struct DecFolded {
  int latent_dim = 0, emb = 0, sample_rate = 48000, hop = 1;
  int ch[kDecStages + 1] = {}, rate[kDecStages + 1] = {1, 1, 1, 1, 1};
  std::vector<float> op_w, op_b, c0_w, c0_b;
  struct RU {
    std::vector<float> a1, ia1, w7, b7, a2, ia2, w1, b1;
    int d = 1;
  };
  struct Stage {
    std::vector<float> a, ia, up_w, up_b;
    RU ru[3];
  } st[kDecStages + 1];
  std::vector<float> fin_a, fin_ia, fin_w, fin_b;

  explicit DecFolded(const irn::pth::Checkpoint& ck) {
    irn::Weights w{&ck, ck.get(ck.root, "state_dict")};
    if (w.dict < 0) throw std::runtime_error("checkpoint has no state_dict");
    const auto& op = w.tensor("quantizer.out_proj.weight_v");
    const auto& c0 = w.tensor("decoder.model.0.weight_v");
    if (op.shape.size() != 3 || c0.shape.size() != 3) throw std::runtime_error("unexpected decoder layout");
    latent_dim = int(op.shape[1]);
    emb = int(op.shape[0]);
    ch[0] = int(c0.shape[0]);
    if (int(c0.shape[1]) != emb || c0.shape[2] != 7) throw std::runtime_error("unexpected decoder.model.0");
    op_w = wn_conv(w, "quantizer.out_proj", emb, latent_dim, 1);
    op_b = w.get("quantizer.out_proj.bias", {emb});
    c0_w = wn_conv(w, "decoder.model.0", ch[0], emb, 7);
    c0_b = w.get("decoder.model.0.bias", {ch[0]});
    hop = 1;
    for (int s = 1; s <= kDecStages; ++s) {
      Stage& t = st[s];
      const std::string p = "decoder.model." + std::to_string(s) + ".block.";
      const auto& tv = w.tensor(p + "1.weight_v");
      const int cin = ch[s - 1], c = ch[s] = int(tv.shape[1]), k = int(tv.shape[2]), u = rate[s] = k / 2;
      if (int(tv.shape[0]) != cin || k != 2 * u || u % 2 != 0)
        throw std::runtime_error("unsupported upsampling geometry in stage " + std::to_string(s));
      hop *= u;
      snake(w, p + "0.alpha", cin, t.a, t.ia);
      t.up_w = wn_convt(w, p + "1", cin, c, k);
      t.up_b = w.get(p + "1.bias", {c});
      static const int idx[3] = {4, 5, 8}, dil[3] = {1, 3, 9};
      for (int j = 0; j < 3; ++j) {
        RU& r = t.ru[j];
        const std::string q = p + std::to_string(idx[j]) + ".block.";
        r.d = dil[j];
        snake(w, q + "0.alpha", c, r.a1, r.ia1);
        r.w7 = wn_conv(w, q + "1", c, c, 7);
        r.b7 = w.get(q + "1.bias", {c});
        snake(w, q + "2.alpha", c, r.a2, r.ia2);
        r.w1 = wn_conv(w, q + "3", c, c, 1);
        r.b1 = w.get(q + "3.bias", {c});
      }
    }
    {
      const int c = ch[kDecStages];
      const std::string p = "decoder.wm_model.encoder_block.pre.";
      snake(w, p + "0.alpha", c, fin_a, fin_ia);
      fin_w = wn_conv(w, p + "1", 1, c, 7);
      fin_b = w.get(p + "1.bias", {1});
    }
    const int md = ck.get(ck.root, "metadata");
    if (md >= 0 && ck.at(md).kind == irn::pth::Kind::Dict) {
      const int kw = ck.get(md, "kwargs");
      if (kw >= 0 && ck.at(kw).kind == irn::pth::Kind::Dict) {
        const int h = ck.get(kw, "sample_rate");
        if (h >= 0 && ck.at(h).kind == irn::pth::Kind::Int && ck.at(h).i > 0) sample_rate = int(ck.at(h).i);
      }
    }
  }

  // 出力 1 サンプルを決めるのに必要な入力フレームの片側の広がり (受容野)。CPU 版の in_need / down_need と同じ。
  int halo_frames() const {
    int h = 3;  // 最後の畳み込み (k=7)
    for (int s = kDecStages; s >= 1; --s) {
      h += 3 * (1 + 3 + 9);                  // 残差ユニット 3 つ (k=7、膨張 1 / 3 / 9)
      h = (h + rate[s] - 1) / rate[s] + 1;  // 転置畳み込み (k=2u、stride=u)
    }
    return h + 3;  // model.0 (k=7)
  }

 private:
  static std::vector<float> wn_conv(const irn::Weights& w, const std::string& p, int oc, int ic, int k) {
    if (w.has(p + ".weight")) return w.get(p + ".weight", {oc, ic, k});
    std::vector<float> v = w.get(p + ".weight_v", {oc, ic, k}), g = w.get(p + ".weight_g", {oc, 1, 1});
    const size_t n = size_t(ic) * size_t(k);
    for (int o = 0; o < oc; ++o) {
      double s = 0;
      for (size_t i = 0; i < n; ++i) s += double(v[size_t(o) * n + i]) * double(v[size_t(o) * n + i]);
      const float f = g[size_t(o)] / float(std::sqrt(s));
      for (size_t i = 0; i < n; ++i) v[size_t(o) * n + i] *= f;
    }
    return v;
  }
  // ConvTranspose1d の weight norm は dim 0 = 入力チャネル。並びは [ic][oc][k] のまま
  static std::vector<float> wn_convt(const irn::Weights& w, const std::string& p, int ic, int oc, int k) {
    std::vector<float> v = w.get(p + ".weight_v", {ic, oc, k}), g = w.get(p + ".weight_g", {ic, 1, 1});
    const size_t n = size_t(oc) * size_t(k);
    for (int c = 0; c < ic; ++c) {
      double s = 0;
      for (size_t i = 0; i < n; ++i) s += double(v[size_t(c) * n + i]) * double(v[size_t(c) * n + i]);
      const float f = g[size_t(c)] / float(std::sqrt(s));
      for (size_t i = 0; i < n; ++i) v[size_t(c) * n + i] *= f;
    }
    return v;
  }
  static void snake(const irn::Weights& w, const std::string& name, int c, std::vector<float>& a,
                    std::vector<float>& ia) {
    a = w.get(name, {1, c, 1});
    ia.resize(a.size());
    for (size_t i = 0; i < a.size(); ++i) ia[i] = 1.0f / (a[i] + 1e-9f);
  }
};

struct DecPiece {
  int in_lo, in_hi;    // 計算に使う入力フレーム (発話の端を越えない)
  int out_lo, out_hi;  // このうち採用する出力フレーム
};

class DecCuda {
 public:
  DecOptions opt;
  int latent_dim = 0, sample_rate = 0, hop = 1, halo = 0;
  double weights_ms = 0, upload_ms = 0, warm_ms = 0, total_ms = 0;  // 作成時の内訳
  size_t weight_bytes = 0, work_bytes = 0;                          // デバイス上の重みと作業用バッファ
  double t_upload = 0, t_enqueue = 0, t_sync = 0, t_copy = 0;       // 直近の decode の内訳 [ms]
  int last_runs = 0;

  DecCuda(const std::string& weights_path, const DecOptions& o) : opt(o) {
    const double t0 = wall_ms();
    if (opt.max_frames < 1) throw std::runtime_error("max_frames must be positive");
    {
      irn::pth::Limits lim;
      lim.allow_opaque = true;
      irn::pth::Checkpoint ck(weights_path, lim);
      const DecFolded f(ck);
      const double t1 = wall_ms();
      weights_ms = t1 - t0;
      load(f);
      cx_.sync();
      upload_ms = wall_ms() - t1;
    }
    if (opt.window > opt.max_frames) opt.window = opt.max_frames;
    if (opt.window < 4 * halo + 8) throw std::runtime_error("window is too small (needs at least 4 * halo + 8 frames)");
    cx_.prof.on = false;
    cu(cudaEventCreateWithFlags(&ev_[0], cudaEventDisableTiming), "cudaEventCreate");
    cu(cudaEventCreateWithFlags(&ev_[1], cudaEventDisableTiming), "cudaEventCreate");
    z_dev_.ensure(size_t(opt.max_frames) * size_t(latent_dim));
    host_.ensure(size_t(opt.max_frames) * size_t(hop));
    if (opt.preallocate) reserve(opt.window);
    const double t2 = wall_ms();
    if (opt.warmup) {
      // タップごと・位相ごとの両方の経路を通す
      for (int n : {8, opt.window < 128 ? opt.window : 128}) {
        std::vector<float> z(size_t(n) * size_t(latent_dim), 0.0f), a(size_t(n) * size_t(hop));
        decode(z.data(), n, a.data());
      }
    }
    warm_ms = wall_ms() - t2;
    cx_.prof.on = opt.profile;
    total_ms = wall_ms() - t0;
  }
  ~DecCuda() {
    if (cx_.stream) cudaStreamSynchronize(cx_.stream);
    for (cudaEvent_t e : ev_)
      if (e) cudaEventDestroy(e);
  }
  DecCuda(const DecCuda&) = delete;
  DecCuda& operator=(const DecCuda&) = delete;

  Context& context() { return cx_; }
  void* stream() const { return cx_.stream; }

  // 発話 T フレームの分け方。first > 0 はストリーミング用 (最初は first フレーム、以後は倍々で窓まで)。
  std::vector<DecPiece> plan(int T, int first = 0) const {
    std::vector<DecPiece> ps;
    const int W = opt.window;
    auto add = [&](int lo, int hi) {
      DecPiece p;
      p.out_lo = lo;
      p.out_hi = hi;
      p.in_lo = lo - halo > 0 ? lo - halo : 0;
      p.in_hi = hi + halo < T ? hi + halo : T;
      ps.push_back(p);
    };
    if (first <= 0) {
      if (T <= W) {
        add(0, T);
        return ps;
      }
      // 同じくらいの大きさに分ける (小さい端切れを作らない)。採用ぶんは core 以下なので、余白を足しても窓に収まる
      const int core = W - 2 * halo;
      const int n = (T + core - 1) / core;
      int lo = 0;
      for (int i = 0; i < n; ++i) {
        const int hi = i == n - 1 ? T : int((int64_t(T) * (i + 1)) / n);
        add(lo, hi);
        lo = hi;
      }
      return ps;
    }
    int lo = 0, size = first;
    while (lo < T) {
      const int left = lo < halo ? lo : halo, rem = T - lo;
      const int cap = W - left - halo;
      const int step = size < cap ? size : cap;
      const int hi = (rem <= W - left && rem <= step + halo) ? T : lo + step;
      add(lo, hi);
      lo = hi;
      if (size < W) size *= 2;  // 窓より大きくしても同じ (倍々を続けると int があふれる)
    }
    return ps;
  }

  // z: ホストの [T][latent_dim] (行優先)。audio: T * hop サンプル。GPU の完了を待って返る。
  void decode(const float* z, int T, float* audio) {
    check_T(T);
    const double t0 = wall_ms();
    cu(cudaMemcpyAsync(z_dev_.p, z, size_t(T) * size_t(latent_dim) * 4, cudaMemcpyHostToDevice, cx_.stream), "upload z");
    t_upload = wall_ms() - t0;
    run_all(z_dev_.p, T, audio);
  }
  // z_dev: デバイス上の [T][latent_dim] float32 (同じ CUDA コンテキスト。内容は確定済みであること)。コピーせずに読む。
  void decode_device(const void* z_dev, int T, float* audio) {
    check_T(T);
    t_upload = 0;
    run_all(static_cast<const float*>(z_dev), T, audio);
  }

  // ---- ストリーミング: decode と同じ波形を先頭から順に返す ----
  void stream_begin(const float* z, int T) {
    check_T(T);
    cx_.sync();
    cu(cudaMemcpyAsync(z_dev_.p, z, size_t(T) * size_t(latent_dim) * 4, cudaMemcpyHostToDevice, cx_.stream), "upload z");
    s_plan_ = plan(T, opt.stream_first > 0 ? opt.stream_first : 25);
    int big = 0;
    for (const DecPiece& p : s_plan_) big = std::max(big, p.in_hi - p.in_lo);
    reserve(big);
    s_next_ = 0;
    s_queued_ = 0;
    s_open_ = true;
    queue_stream_piece();
  }
  int64_t stream_next_samples() const {
    if (!s_open_ || s_next_ >= int(s_plan_.size())) return 0;
    const DecPiece& p = s_plan_[size_t(s_next_)];
    return int64_t(p.out_hi - p.out_lo) * hop;
  }
  int64_t stream_read(float* audio, int64_t cap) {
    if (!s_open_) throw std::runtime_error("stream_read: no stream");
    if (s_next_ >= int(s_plan_.size())) return 0;
    const DecPiece& p = s_plan_[size_t(s_next_)];
    const int64_t n = int64_t(p.out_hi - p.out_lo) * hop;
    if (cap < n) throw std::runtime_error("stream_read: audio buffer too small");
    // このブロックの完了を待つ前に、次のブロックを積む (GPU を空けない)
    cudaEvent_t ev = ev_[size_t(s_next_ % 2)];
    if (s_queued_ == s_next_ + 1 && s_queued_ < int(s_plan_.size())) queue_stream_piece();
    cu(cudaEventSynchronize(ev), "cudaEventSynchronize");
    std::memcpy(audio, host_.p + size_t(p.out_lo) * size_t(hop), size_t(n) * 4);
    ++s_next_;
    return n;
  }

  // frames フレームを 1 回で計算するのに要る作業用バッファ 1 本の要素数
  size_t work_elems(int frames) const {
    size_t m = size_t(std::max(emb_, ch_[0])) * size_t(frames + 8);
    int64_t T = frames;
    for (int s = 1; s <= kDecStages; ++s) {
      m = std::max(m, size_t(ch_[s - 1]) * size_t(T + 2));
      T *= rate_[s];
      m = std::max(m, size_t(ch_[s]) * size_t(T + 48));  // 並べ替えと 0 の列: 高々 T + 3 + 9 * 4 列
    }
    return m;
  }
  // 作業用のバッファを frames フレームぶん確保する (足りているときは何もしない)
  void reserve(int frames) {
    const size_t n = work_elems(frames);
    if (n <= buf_[0].n && size_t(frames) * size_t(hop) <= wave_.n) return;
    cx_.sync();
    for (DevBuf& b : buf_) b.ensure(n);
    wave_.ensure(size_t(frames) * size_t(hop));
    work_bytes = (buf_[0].n * 3 + wave_.n + z_dev_.n) * sizeof(float);
  }

  // 調査用: 層の種類ごとの時間と積和の数 (profile のとき)
  std::string report() const {
    std::string s;
    char line[200];
    double tot = 0, mac = 0;
    for (const auto& [k, v] : cx_.prof.t) {
      const auto it = mac_.find(k);
      const double m = it == mac_.end() ? 0.0 : it->second;
      std::snprintf(line, sizeof line, "%-16s %10.3f ms %6ld calls %12.3f Gmac %8.2f Tmac/s\n", k.c_str(), v.first, v.second,
                    m * 1e-9, v.first > 0 ? m / v.first * 1e-9 : 0.0);
      s += line;
      tot += v.first;
      mac += m;
    }
    std::snprintf(line, sizeof line, "%-16s %10.3f ms %6s       %12.3f Gmac %8.2f Tmac/s\n", "total", tot, "", mac * 1e-9,
                  tot > 0 ? mac / tot * 1e-9 : 0.0);
    s += line;
    return s;
  }
  void profile_reset() {
    cx_.prof.t.clear();
    mac_.clear();
  }

 private:
  struct Conv {  // k 個のタップを持つ畳み込み: w は列優先の [cout][k * cin] (列 = タップ * cin + 入力チャネル)
    DevBuf w, b;
    int cin = 0, cout = 0, k = 1;
  };
  struct Up {  // 転置畳み込み: wa / wb は列優先の [u/2 * cout][2 * cin]
    DevBuf wa, wb, b;
    int cin = 0, cout = 0, u = 1;
  };
  struct Snake {
    DevBuf a, ia;
  };
  struct RU {
    Snake s1, s2;
    Conv c7, c1;
    int d = 1;
  };
  struct Stage {
    Snake sn;
    Up up;
    RU ru[3];
  };

  Context cx_;
  Conv op_, c0_;
  Stage st_[kDecStages + 1];
  Snake fin_s_;
  DevBuf fin_w_;  // [7][C]
  float fin_b_ = 0;
  int emb_ = 0, ch_[kDecStages + 1] = {}, rate_[kDecStages + 1] = {1, 1, 1, 1, 1};
  DevBuf buf_[3], wave_, z_dev_;
  PinBuf host_;
  std::map<std::string, double> mac_;
  cudaEvent_t ev_[2] = {nullptr, nullptr};
  std::vector<DecPiece> s_plan_;
  int s_next_ = 0, s_queued_ = 0;
  bool s_open_ = false;

  void put(DevBuf& d, const std::vector<float>& v) {
    d.upload(v.data(), v.size());
    weight_bytes += v.size() * sizeof(float);
  }
  // PyTorch の Conv1d の重み [oc][ic][k] → 列優先の [oc][k * ic]
  void load_conv(Conv& c, const std::vector<float>& w, const std::vector<float>& b, int oc, int ic, int k) {
    c.cin = ic;
    c.cout = oc;
    c.k = k;
    std::vector<float> m(w.size());
    for (int o = 0; o < oc; ++o)
      for (int i = 0; i < ic; ++i)
        for (int t = 0; t < k; ++t) m[(size_t(t) * ic + i) * oc + o] = w[(size_t(o) * ic + i) * k + t];
    put(c.w, m);
    put(c.b, b);
  }
  // ConvTranspose1d の重み [ic][oc][2u] → 位相の前半用 wa と後半用 wb。h = u/2 として
  //   y[t*u + p]     = x[t-1] w[p + 3h] + x[t] w[p + h]      (p < h)
  //   y[t*u + h + p] = x[t] w[p + 2h] + x[t+1] w[p]          (p < h)
  void load_up(Up& up, const std::vector<float>& w, const std::vector<float>& b, int ic, int oc, int u) {
    up.cin = ic;
    up.cout = oc;
    up.u = u;
    const int h = u / 2, k = 2 * u;
    const size_t rows = size_t(h) * oc;
    std::vector<float> wa(rows * 2 * ic), wb(rows * 2 * ic);
    for (int i = 0; i < ic; ++i)
      for (int o = 0; o < oc; ++o)
        for (int p = 0; p < h; ++p) {
          const float* src = &w[(size_t(i) * oc + o) * k];
          const size_t r = size_t(p) * oc + o;
          wa[(size_t(0) * ic + i) * rows + r] = src[p + 3 * h];
          wa[(size_t(1) * ic + i) * rows + r] = src[p + h];
          wb[(size_t(0) * ic + i) * rows + r] = src[p + 2 * h];
          wb[(size_t(1) * ic + i) * rows + r] = src[p];
        }
    put(up.wa, wa);
    put(up.wb, wb);
    put(up.b, b);
  }
  void load_snake(Snake& s, const std::vector<float>& a, const std::vector<float>& ia) {
    put(s.a, a);
    put(s.ia, ia);
  }
  void load(const DecFolded& f) {
    latent_dim = f.latent_dim;
    sample_rate = f.sample_rate;
    hop = f.hop;
    halo = f.halo_frames();
    emb_ = f.emb;
    for (int s = 0; s <= kDecStages; ++s) ch_[s] = f.ch[s], rate_[s] = f.rate[s];
    load_conv(op_, f.op_w, f.op_b, f.emb, f.latent_dim, 1);
    load_conv(c0_, f.c0_w, f.c0_b, f.ch[0], f.emb, 7);
    for (int s = 1; s <= kDecStages; ++s) {
      load_snake(st_[s].sn, f.st[s].a, f.st[s].ia);
      load_up(st_[s].up, f.st[s].up_w, f.st[s].up_b, f.ch[s - 1], f.ch[s], f.rate[s]);
      for (int j = 0; j < 3; ++j) {
        const DecFolded::RU& r = f.st[s].ru[j];
        RU& d = st_[s].ru[j];
        d.d = r.d;
        load_snake(d.s1, r.a1, r.ia1);
        load_conv(d.c7, r.w7, r.b7, f.ch[s], f.ch[s], 7);
        load_snake(d.s2, r.a2, r.ia2);
        load_conv(d.c1, r.w1, r.b1, f.ch[s], f.ch[s], 1);
      }
    }
    load_snake(fin_s_, f.fin_a, f.fin_ia);
    // 最後の畳み込み [1][C][7] → [7][C]
    const int c = f.ch[kDecStages];
    std::vector<float> fw(size_t(7) * c);
    for (int i = 0; i < c; ++i)
      for (int t = 0; t < 7; ++t) fw[size_t(t) * c + i] = f.fin_w[size_t(i) * 7 + t];
    put(fin_w_, fw);
    fin_b_ = f.fin_b.at(0);
  }

  void check_T(int T) const {
    if (T < 1 || T > opt.max_frames) throw std::runtime_error("decode: frame count out of range");
  }
  void mark(const char* kind, double mac = 0) {
    if (!cx_.prof.on) return;
    cx_.mark(kind);
    mac_[kind] += mac;
  }
  void gemm(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float beta, float* c, int ldc) {
    if (n <= 0) return;
    const float one = 1.0f;
    cb(cublasSgemm(cx_.blas, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, a, lda, b, ldb, &beta, c, ldc), "sgemm");
  }
  // k タップの畳み込み (膨張 1 の形)。in: [cols + k - 1][cin] (前後に 0 の列)、out: [cols][cout]。バイアスは足さない。
  void conv(const Conv& c, const float* in, int cols, float* out) {
    if (c.k == 1) {
      gemm(c.cout, cols, c.cin, c.w.p, c.cout, in, c.cin, 0.0f, out, c.cout);
      return;
    }
    if (float(cols) < opt.tap_ratio * float(c.cout)) {
      for (int t = 0; t < c.k; ++t)
        gemm(c.cout, cols, c.cin, c.w.p + size_t(t) * c.cin * c.cout, c.cout, in + size_t(t) * c.cin, c.cin, t ? 1.0f : 0.0f, out,
             c.cout);
      return;
    }
    for (int p = 0; p < c.k; ++p)
      gemm(c.cout, (cols - p + c.k - 1) / c.k, c.k * c.cin, c.w.p, c.cout, in + size_t(p) * c.cin, c.k * c.cin, 0.0f,
           out + size_t(p) * c.cout, c.k * c.cout);
  }
  // 転置畳み込み。in: [T + 2][cin] (列 t + 1 が x[t]、両端は 0)、out: [T * u][cout]。バイアスは足さない。
  void upsample(const Up& up, const float* in, int T, float* out) {
    const int h = up.u / 2, m = h * up.cout;
    if (float(T) < opt.up_ratio * float(up.cin)) {
      // 列が少ないとき: 入力 1 列ずつの sgemm を 2 回ずつ (足し込み)
      const int ld = up.u * up.cout;
      for (int j = 0; j < 2; ++j) {
        gemm(m, T, up.cin, up.wa.p + size_t(j) * up.cin * m, m, in + size_t(j) * up.cin, up.cin, j ? 1.0f : 0.0f, out, ld);
        gemm(m, T, up.cin, up.wb.p + size_t(j) * up.cin * m, m, in + size_t(j + 1) * up.cin, up.cin, j ? 1.0f : 0.0f,
             out + size_t(m), ld);
      }
      return;
    }
    const int ld = 2 * up.u * up.cout;
    for (int q = 0; q < 2; ++q) {
      const int n = (T - q + 1) / 2;
      float* o = out + size_t(q) * up.u * up.cout;
      gemm(m, n, 2 * up.cin, up.wa.p, m, in + size_t(q) * up.cin, 2 * up.cin, 0.0f, o, ld);
      gemm(m, n, 2 * up.cin, up.wb.p, m, in + size_t(q + 1) * up.cin, 2 * up.cin, 0.0f, o + size_t(m), ld);
    }
  }

  // 入力フレーム [in_lo, in_hi) を計算して wave_ に書き、採用するぶんをホスト (host_) へ写す。積むだけで待たない。
  void enqueue_piece(const float* zsrc, const DecPiece& pc) {
    using k::DecLayout;
    const int F = pc.in_hi - pc.in_lo;
    cudaStream_t st = cx_.stream;
    float *x = buf_[0].p, *f1 = buf_[1].p, *f2 = buf_[2].p;
    char name[32];
    cx_.profile_begin();
    // quantizer.out_proj (1x1) → x [F][emb]
    conv(op_, zsrc + size_t(pc.in_lo) * size_t(latent_dim), F, x);
    mark("in.proj", double(F) * emb_ * latent_dim);
    // decoder.model.0 (k=7): バイアスを足して前後に 0 の列を置き、畳み込む
    DecLayout lay = DecLayout::make(F, 1, 3);
    k::dec_res_snake(st, x, nullptr, lay, op_.b.p, false, nullptr, nullptr, f1, lay, emb_);
    mark("in.elem");
    conv(c0_, f1, F, x);
    mark("in.conv7", double(F) * 7 * emb_ * ch_[0]);
    // ここから: x = 残差の幹 (時刻順)、z = まだ足していない枝 (zl の並び)、bias = まだ足していないバイアス
    const float* z = nullptr;
    DecLayout zl = lay;
    const float* bias = c0_.b.p;
    int T = F;
    for (int s = 1; s <= kDecStages; ++s) {
      const Stage& g = st_[s];
      const int cin = ch_[s - 1], c = ch_[s];
      {
        float* dst = z == f1 ? f2 : f1;
        lay = DecLayout::make(T, 1, 1);
        k::dec_res_snake(st, x, z, zl, bias, false, g.sn.a.p, g.sn.ia.p, dst, lay, cin);
        std::snprintf(name, sizeof name, "s%d.up.elem", s);
        mark(name);
        upsample(g.up, dst, T, x);
        std::snprintf(name, sizeof name, "s%d.up", s);
        mark(name, double(T) * 2.0 * g.up.u * cin * c);
        T *= g.up.u;
        z = nullptr;
        bias = g.up.b.p;
      }
      for (int j = 0; j < 3; ++j) {
        const RU& r = g.ru[j];
        float* in = z == f1 ? f2 : f1;
        float* y = in == f1 ? f2 : f1;
        lay = DecLayout::make(T, r.d, 3);
        k::dec_res_snake(st, x, z, zl, bias, true, r.s1.a.p, r.s1.ia.p, in, lay, c);
        std::snprintf(name, sizeof name, "s%d.elem", s);
        mark(name);
        const int cols = lay.out_cols();
        conv(r.c7, in, cols, y);
        std::snprintf(name, sizeof name, "s%d.conv7", s);
        mark(name, double(cols) * 7 * c * c);
        k::dec_bias_snake(st, y, r.c7.b.p, r.s2.a.p, r.s2.ia.p, size_t(cols), c);
        std::snprintf(name, sizeof name, "s%d.elem", s);
        mark(name);
        conv(r.c1, y, cols, in);
        std::snprintf(name, sizeof name, "s%d.conv1", s);
        mark(name, double(cols) * c * c);
        z = in;
        zl = lay;
        bias = r.c1.b.p;
      }
    }
    // 最後: Snake → 畳み込み (C → 1、k=7) → tanh
    {
      const int c = ch_[kDecStages];
      if (!k::dec_snake_final(st, x, z, zl, bias, fin_s_.a.p, fin_s_.ia.p, fin_w_.p, fin_b_, T, c, 7, wave_.p)) {
        float* dst = z == f1 ? f2 : f1;
        lay = DecLayout::make(T, 1, 3);
        k::dec_res_snake(st, x, z, zl, bias, false, fin_s_.a.p, fin_s_.ia.p, dst, lay, c);
        k::dec_final(st, dst, fin_w_.p, fin_b_, T, c, 7, wave_.p);
      }
      mark("out.conv7", double(T) * 7 * c);
    }
    const size_t n = size_t(pc.out_hi - pc.out_lo) * size_t(hop);
    cu(cudaMemcpyAsync(host_.p + size_t(pc.out_lo) * size_t(hop), wave_.p + size_t(pc.out_lo - pc.in_lo) * size_t(hop), n * 4,
                       cudaMemcpyDeviceToHost, st),
       "download");
    mark("download");
  }
  void run_all(const float* zsrc, int T, float* audio) {
    const double t1 = wall_ms();
    s_open_ = false;
    const std::vector<DecPiece> ps = plan(T);
    int big = 0;
    for (const DecPiece& p : ps) big = std::max(big, p.in_hi - p.in_lo);
    reserve(big);
    for (const DecPiece& p : ps) enqueue_piece(zsrc, p);
    const double t2 = wall_ms();
    cx_.sync();
    const double t3 = wall_ms();
    std::memcpy(audio, host_.p, size_t(T) * size_t(hop) * 4);
    t_enqueue = t2 - t1;
    t_sync = t3 - t2;
    t_copy = wall_ms() - t3;
    last_runs = int(ps.size());
  }
  void queue_stream_piece() {
    enqueue_piece(z_dev_.p, s_plan_[size_t(s_queued_)]);
    cu(cudaEventRecord(ev_[size_t(s_queued_ % 2)], cx_.stream), "cudaEventRecord");
    ++s_queued_;
  }
};

}  // namespace irn::cuda
