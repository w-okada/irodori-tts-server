// irodori: DACVAE デコーダ (潜在表現 [T][D] → 波形 [T * hop]) の Metal 版。fp32 のみ。Direct3D 12 版 (dx/dec_dx.hpp) と同じ組み立て。
// CPU 版 (irn/dacvae.hpp) / CUDA 版 (cuda/dec_cuda.hpp) と同じ計算: 透かしの経路は通さず、weight norm は読み込み時にたたむ。
//
// 計算のしかた (im2col を作らない):
//   活性は「1 行 = 1 時刻」の行優先の行列 [列数][C] で持つ。k = 7 の畳み込みは、連続する 7 行 (7C 個) がそのまま
//   im2col の 1 行になるので、「1 行の間隔が C、幅が 7C」の入力として行列積 1 回で計算する ([列数][7 Cin] x [7 Cin][Cout]。
//   gemm.hpp の行列積は入力の行の間隔と幅を別々に取れる)。膨張 d の畳み込みは、直前の Snake が「t % d ごとに
//   まとめた並び」(dec_kernels.hpp の DecLayout) に書き出すので膨張 1 と同じ形になる。1x1 は並びに関係なく行列積 1 回。
//   残差を足すカーネルが並びを時刻順に戻す。
//   転置畳み込み (k = 2u、stride = u、pad = u/2) は、出力の位相の前半 (x[t-1], x[t] を使う) と後半 (x[t], x[t+1]) の
//   2 つの行列 [u/2 * Cout][2 Cin] に分け、幅 2 Cin の入力として行列積 2 回。出力は時刻順の [T * u][Cout] に直接書かれる。
// 行列積の方式 (gemm.hpp): 出力の列が 64 の倍数で 128 以上の層 (C = 768 / 384 / 192 の段と入口) は、MPS を有効にしたとき (既定は無効) MPS の行列積。MPS は行が
//   重なる入力を受け付けないので、畳み込みはタップごとの行列積 (入力 [列数][Cin]、重み [Cin][Cout]) に分けて足し込む
//   (k = 7 なら 7 回、転置畳み込みは半分ごとに 2 回)。C = 192 の段だけは「7 行おきの出力行」ごとの行列積 7 回にする (mat_run)。
//   最後の段 (C = 96) は自作のシェーダーで、上の「幅 7C の入力」の形のまま。
// 長さごとに作り直すものは無い。長い発話は window フレームごとに分け、継ぎ目は受容野 (片側 halo フレーム) だけ重ねて
// 計算する (結果は一括と同じ)。分けた 1 つごとに完了を待つ (コマンドバッファは積和の量でさらに細かく区切られる。core.hpp)。
// デバイスとシェーダーは同じプロセスの DiT・テキスト側と共用する (shared.hpp)。
#pragma once
#include <cmath>
#include <cstdio>
#include <memory>
#include "irn/metal/dec_kernels.hpp"
#include "irn/metal/shared.hpp"
#include "irn/nn.hpp"
#include "irn/pth.hpp"

namespace irn::metal {

struct DecOptions {
  int max_frames = 1500;   // 1 発話の最長フレーム数
  int window = 160;        // 1 回の計算で扱う最長フレーム数 (6.4 秒)。長い発話は分ける。作業用メモリはこれに比例する (160 で約 340 MiB)。
                           // 分けると継ぎ目の重なり (片側 8 フレーム) のぶんだけ遅くなるので、5〜6 秒の文が 1 回で済む大きさにしてある
  int stream_first = 8;    // ストリーミングの最初のブロックのフレーム数 (以後は倍々)。M1 では 8 フレーム (+ 余白 8) の計算が約 65 ms で、
                           // 出てくる音 (0.32 秒) のあいだに次のブロック (16 フレーム、約 130 ms) が間に合う
  bool preallocate = true; // 作業用のバッファを window の大きさで先に確保する
  bool warmup = true;      // 作成時に短い入力を 1 回流す
  bool profile = false;    // 調査用: 層の種類ごとの GPU 上の時間
  int adapter = -1;        // 使わない (Direct3D 12 版と引数をそろえるため)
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

class DecMetal {
 public:
  DecOptions opt;
  int latent_dim = 0, sample_rate = 0, hop = 1, halo = 0;
  double weights_ms = 0, upload_ms = 0, warm_ms = 0, total_ms = 0;  // 作成時の内訳
  size_t weight_bytes = 0, work_bytes = 0;                          // デバイス上の重みと作業用バッファ
  double t_upload = 0, t_enqueue = 0, t_sync = 0, t_copy = 0;       // 直近の decode の内訳 [ms]
  int last_runs = 0;
  double device_ms = 0;        // デバイスとシェーダーの用意 (共用なら 0 に近い)
  bool shared_device = false;  // 同じプロセスの他のエンジンがすでに作ったデバイスを使っている

  DecMetal(const std::string& weights_path, const DecOptions& o) : opt(o) {
    const double t0 = wall_ms();
    if (opt.max_frames < 1) throw std::runtime_error("max_frames must be positive");
    sh_ = Shared::get(opt.adapter);
    shared_device = sh_.use_count() > 1;
    std::lock_guard<std::recursive_mutex> lock(sh_->mu);
    cx_ = &sh_->cx;
    ds_ = &sh_->kernels<dk::Set>("dec");
    device_ms = wall_ms() - t0;
    {
      irn::pth::Limits lim;
      lim.allow_opaque = true;
      irn::pth::Checkpoint ck(weights_path, lim);
      const DecFolded f(ck);
      const double t1 = wall_ms();
      weights_ms = t1 - t0;
      load(f);
      cx_->flush();
      upload_ms = wall_ms() - t1;
    }
    if (opt.window > opt.max_frames) opt.window = opt.max_frames;
    if (opt.window < 4 * halo + 8) throw std::runtime_error("window is too small (needs at least 4 * halo + 8 frames)");
    z_dev_.ensure(*cx_, size_t(opt.max_frames) * size_t(latent_dim));
    host_.resize(size_t(opt.max_frames) * size_t(hop));
    if (opt.preallocate) reserve(opt.window);
    const double t2 = wall_ms();
    if (opt.warmup) {
      // 行列積の版 (行数で変わる) と MPS の行列積の準備をひととおり通す
      for (int n : {2, opt.window < 24 ? opt.window : 24}) {
        std::vector<float> z(size_t(n) * size_t(latent_dim), 0.0f), a(size_t(n) * size_t(hop));
        decode(z.data(), n, a.data());
      }
    }
    warm_ms = wall_ms() - t2;
    if (opt.profile) cx_->prof.on = true;
    total_ms = wall_ms() - t0;
  }
  ~DecMetal() {
    try {
      if (cx_) {
        std::lock_guard<std::recursive_mutex> lock(sh_->mu);
        cx_->flush();
      }
    } catch (...) {
    }
  }
  DecMetal(const DecMetal&) = delete;
  DecMetal& operator=(const DecMetal&) = delete;

  Context& context() { return *cx_; }
  const std::shared_ptr<Shared>& shared() const { return sh_; }
  std::string adapter_name() const { return cx_->adapter_name; }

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
    std::lock_guard<std::recursive_mutex> lock(sh_->mu);
    check_T(T);
    const double t0 = wall_ms();
    cx_->upload(Ref(z_dev_), z, size_t(T) * size_t(latent_dim));
    t_upload = wall_ms() - t0;
    run_all(Ref(z_dev_), T, audio);
  }
  // z: 同じデバイス上のバッファ (float32 [T][latent_dim] が off 要素目から。DitMetal::latent_device など)。コピーせずに読む。
  void decode_device(DevBuf* z, size_t off, int T, float* audio) {
    std::lock_guard<std::recursive_mutex> lock(sh_->mu);
    check_T(T);
    if (!z || !z->res) throw std::runtime_error("decode_device: no buffer");
    cx_->need(Ref(z, off), size_t(T) * size_t(latent_dim), "decode_device z");
    t_upload = 0;
    run_all(Ref(z, off), T, audio);
  }

  // ---- ストリーミング: decode と同じ波形を先頭から順に返す ----
  // (CUDA 版と違い、次のブロックを先に積んでおくことはしない。stream_read のたびに 1 ブロックを計算して待つ)
  void stream_begin(const float* z, int T) {
    std::lock_guard<std::recursive_mutex> lock(sh_->mu);
    check_T(T);
    cx_->upload(Ref(z_dev_), z, size_t(T) * size_t(latent_dim));
    s_plan_ = plan(T, opt.stream_first > 0 ? opt.stream_first : 8);
    int big = 0;
    for (const DecPiece& p : s_plan_) big = std::max(big, p.in_hi - p.in_lo);
    reserve(big);
    s_next_ = 0;
    s_open_ = true;
  }
  int64_t stream_next_samples() const {
    if (!s_open_ || s_next_ >= int(s_plan_.size())) return 0;
    const DecPiece& p = s_plan_[size_t(s_next_)];
    return int64_t(p.out_hi - p.out_lo) * hop;
  }
  int64_t stream_read(float* audio, int64_t cap) {
    std::lock_guard<std::recursive_mutex> lock(sh_->mu);
    if (!s_open_) throw std::runtime_error("stream_read: no stream");
    if (s_next_ >= int(s_plan_.size())) return 0;
    const DecPiece& p = s_plan_[size_t(s_next_)];
    const int64_t n = int64_t(p.out_hi - p.out_lo) * hop;
    if (cap < n) throw std::runtime_error("stream_read: audio buffer too small");
    enqueue_piece(Ref(z_dev_), p, audio);
    cx_->flush();
    if (mps_went_wrong(Ref(z_dev_), p, audio)) {
      enqueue_piece(Ref(z_dev_), p, audio);
      cx_->flush();
    }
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
    cx_->flush();
    for (DevBuf& b : buf_) b.ensure(*cx_, n);
    wave_.ensure(*cx_, size_t(frames) * size_t(hop));
    work_bytes = (buf_[0].n * 3 + wave_.n + z_dev_.n) * sizeof(float);
  }

  // 調査用: 層の種類ごとの GPU 上の時間と積和の数 (profile のとき)
  std::string report() const {
    std::string s;
    char line[200];
    double tot = 0, mac = 0;
    for (const auto& [k, v] : cx_->prof.t) {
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
    cx_->prof.t.clear();
    mac_.clear();
  }

 private:
  struct Mat {  // 行列積の重み [n][taps * kt]。mps なら [taps][kt][n] (タップごとに転置)、そうでなければパネルに並べ替えたもの
    DevBuf w;
    int n = 0, k = 0, taps = 1;
    bool mps = false;
  };
  struct Conv {  // k 個のタップを持つ畳み込み: w は [cout][k * cin] (列 = タップ * cin + 入力チャネル)
    Mat w;
    DevBuf b;
    int cin = 0, cout = 0, k = 1;
  };
  struct Up {  // 転置畳み込み: wa / wb は [u/2 * cout][2 * cin]
    Mat wa, wb;
    DevBuf b;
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

  static constexpr int kStrideMaxN = 256, kStrideMinRows = 64;
  static constexpr double kShaderMacs = 8e9;  // 自作シェーダーの行列積 1 回ぶんの積和の上限 (M1 で約 14 ms)
  std::shared_ptr<Shared> sh_;
  Context* cx_ = nullptr;
  dk::Set* ds_ = nullptr;
  Conv op_, c0_;
  Stage st_[kDecStages + 1];
  Snake fin_s_;
  DevBuf fin_w_;  // [7][C]
  float fin_b_ = 0;
  int emb_ = 0, ch_[kDecStages + 1] = {}, rate_[kDecStages + 1] = {1, 1, 1, 1, 1};
  DevBuf buf_[3], wave_, z_dev_;
  std::vector<float> host_;
  std::map<std::string, double> mac_;
  std::vector<DecPiece> s_plan_;
  int s_next_ = 0;
  bool s_open_ = false;

  void put(DevBuf& d, const std::vector<float>& v) {
    d.upload(*cx_, v.data(), v.size());
    weight_bytes += v.size() * sizeof(float);
  }
  // 行優先の [n][k] (k = taps * kt。列 = タップ * kt + 入力チャネル) を、行列積の方式に合わせた並びで置く
  void put_mat(Mat& m, const std::vector<float>& w, int n, int k, int taps) {
    if ((n & 3) || (k & 3) || taps < 1 || k % taps) throw std::runtime_error("decoder: channel counts must be multiples of 4");
    m.n = n;
    m.k = k;
    m.taps = taps;
    const int kt = k / taps;
    m.mps = sh_->gemm.use_mps(n, kt);
    if (m.mps) {
      std::vector<float> tr(size_t(n) * size_t(k));
      for (int t = 0; t < taps; ++t) {
        float* dst = tr.data() + size_t(t) * size_t(kt) * size_t(n);
        for (int o = 0; o < n; ++o) {
          const float* src = w.data() + size_t(o) * size_t(k) + size_t(t) * size_t(kt);
          for (int i = 0; i < kt; ++i) dst[size_t(i) * size_t(n) + size_t(o)] = src[i];
        }
      }
      put(m.w, tr);
      return;
    }
    std::vector<float> packed(gemm_packed_size(n, k));
    gemm_pack(w.data(), n, k, packed.data());
    put(m.w, packed);
  }
  // y [rows][ldy] の先頭 n 列 = x (1 行の間隔 ldx、幅 k) · W^T。mps ならタップごとに分けて足し込む
  void mat_run(Mat& m, Ref x, int ldx, int rows, Ref y, int ldy, const char* kind) {
    if (!m.mps) {
      // 1 回のディスパッチが長くなりすぎないよう、行を分けて積む (C = 96 の段は 160 フレームで 20 G 積和 = 約 35 ms になる)
      const double total = double(rows) * double(m.k) * double(m.n);
      const int parts = int(std::min(64.0, std::ceil(total / kShaderMacs)));
      for (int i = 0; i < parts; ++i) {
        const int r0 = int(int64_t(rows) * i / parts) / 4 * 4, r1 = i + 1 == parts ? rows : int(int64_t(rows) * (i + 1) / parts) / 4 * 4;
        if (r1 > r0) sh_->gemm.run(*cx_, Ref(m.w), m.k, m.n, x + size_t(r0) * size_t(ldx), ldx, r1 - r0, y + size_t(r0) * size_t(ldy), ldy, kind);
      }
      return;
    }
    const int kt = m.k / m.taps;
    if (m.taps > 1 && ldx != kt) throw std::runtime_error("decoder: tap width does not match the row stride");
    if (m.taps > 1 && m.n <= kStrideMaxN && rows >= kStrideMinRows * m.taps) {
      // 出力の列が少ない層 (C = 192) はタップごとに足し込むと y の読み書きが taps 倍になり、メモリーの帯域で頭打ちになる。
      // 「taps 行おきの出力行」は入力を「1 行の間隔 taps * kt、幅 taps * kt」(行が重ならない) と見た行列積 1 回で求まるので、
      // 出力行を taps で割った余りごとに taps 回の行列積にする (y は 1 回ずつしか書かない)。M1 で 0.77 → 0.96 T 積和/秒。
      for (int j = 0; j < m.taps; ++j) {
        const int rj = (rows - j + m.taps - 1) / m.taps;
        sh_->gemm.mps_run(*cx_, Ref(m.w), m.k, m.n, x + size_t(j) * size_t(kt), m.taps * kt, rj, y + size_t(j) * size_t(ldy), m.taps * ldy,
                          false, kind);
      }
      return;
    }
    for (int t = 0; t < m.taps; ++t)
      sh_->gemm.mps_run(*cx_, Ref(m.w, size_t(t) * size_t(kt) * size_t(m.n)), kt, m.n, x + size_t(t) * size_t(kt), ldx, rows, y, ldy, t > 0,
                        kind);
  }
  // PyTorch の Conv1d の重み [oc][ic][k] → [oc][k * ic]
  void load_conv(Conv& c, const std::vector<float>& w, const std::vector<float>& b, int oc, int ic, int k) {
    c.cin = ic;
    c.cout = oc;
    c.k = k;
    std::vector<float> m(w.size());
    for (int o = 0; o < oc; ++o)
      for (int i = 0; i < ic; ++i)
        for (int t = 0; t < k; ++t) m[size_t(o) * k * ic + size_t(t) * ic + i] = w[(size_t(o) * ic + i) * k + t];
    put_mat(c.w, m, oc, k * ic, k);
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
    const size_t rows = size_t(h) * oc, kk = size_t(2) * ic;
    std::vector<float> wa(rows * kk), wb(rows * kk);
    for (int i = 0; i < ic; ++i)
      for (int o = 0; o < oc; ++o)
        for (int p = 0; p < h; ++p) {
          const float* src = &w[(size_t(i) * oc + o) * k];
          const size_t r = size_t(p) * oc + o;
          wa[r * kk + size_t(0) * ic + i] = src[p + 3 * h];
          wa[r * kk + size_t(1) * ic + i] = src[p + h];
          wb[r * kk + size_t(0) * ic + i] = src[p + 2 * h];
          wb[r * kk + size_t(1) * ic + i] = src[p];
        }
    put_mat(up.wa, wa, int(rows), int(kk), 2);
    put_mat(up.wb, wb, int(rows), int(kk), 2);
    // バイアスは出力の 1 行 (cout 個) ぶん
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
  void mac(const char* kind, double n) {
    if (cx_->prof.on) mac_[kind] += n;
  }
  // k タップの畳み込み (膨張 1 の形)。in: [cols + k - 1][cin] (前後に 0 の列)、out: [cols][cout]。バイアスは足さない。
  void conv(Conv& c, Ref in, int cols, Ref out, const char* kind) {
    mat_run(c.w, in, c.cin, cols, out, c.cout, kind);
    mac(kind, double(cols) * c.k * c.cin * c.cout);
  }
  // 転置畳み込み。in: [T + 2][cin] (行 t + 1 が x[t]、両端は 0)、out: [T * u][cout]。バイアスは足さない。
  void upsample(Up& up, Ref in, int T, Ref out, const char* kind) {
    const int h = up.u / 2, m = h * up.cout, ld = up.u * up.cout;
    mat_run(up.wa, in, up.cin, T, out, ld, kind);
    mat_run(up.wb, in + size_t(up.cin), up.cin, T, out + size_t(m), ld, kind);
    mac(kind, double(T) * 2.0 * up.u * up.cin * up.cout);
  }

  // 入力フレーム [in_lo, in_hi) を計算して wave_ に書き、採用するぶんを audio (この 1 つぶんの先頭) へ読み戻す。積むだけ。
  void enqueue_piece(Ref zsrc, const DecPiece& pc, float* audio) {
    using dk::DecLayout;
    Context& cx = *cx_;
    const dk::Set& ds = *ds_;
    const int F = pc.in_hi - pc.in_lo;
    DevBuf *x = &buf_[0], *f1 = &buf_[1], *f2 = &buf_[2];
    char name[32], name2[32];
    // quantizer.out_proj (1x1) → x [F][emb]
    conv(op_, zsrc + size_t(pc.in_lo) * size_t(latent_dim), F, Ref(x), "in.proj");
    // decoder.model.0 (k=7): バイアスを足して前後に 0 の列を置き、畳み込む
    DecLayout lay = DecLayout::make(F, 1, 3);
    dk::res_snake(cx, ds, Ref(x), Ref(), lay, Ref(op_.b), false, Ref(), Ref(), Ref(f1), lay, emb_, "in.elem");
    conv(c0_, Ref(f1), F, Ref(x), "in.conv7");
    // ここから: x = 残差の幹 (時刻順)、z = まだ足していない枝 (zl の並び)、bias = まだ足していないバイアス
    DevBuf* z = nullptr;
    DecLayout zl = lay;
    DevBuf* bias = &c0_.b;
    int T = F;
    for (int s = 1; s <= kDecStages; ++s) {
      Stage& g = st_[s];
      const int cin = ch_[s - 1], c = ch_[s];
      {
        DevBuf* dst = z == f1 ? f2 : f1;
        lay = DecLayout::make(T, 1, 1);
        std::snprintf(name, sizeof name, "s%d.up.elem", s);
        dk::res_snake(cx, ds, Ref(x), z ? Ref(z) : Ref(), zl, Ref(bias), false, Ref(g.sn.a), Ref(g.sn.ia), Ref(dst), lay, cin, name);
        // 出力は幹 (x) に書く。入力は dst なので、x をそのまま使える
        std::snprintf(name, sizeof name, "s%d.up", s);
        upsample(g.up, Ref(dst), T, Ref(x), name);
        T *= g.up.u;
        z = nullptr;
        bias = &g.up.b;
      }
      std::snprintf(name, sizeof name, "s%d.elem", s);
      for (int j = 0; j < 3; ++j) {
        RU& r = g.ru[j];
        DevBuf* in = z == f1 ? f2 : f1;
        DevBuf* y = in == f1 ? f2 : f1;
        lay = DecLayout::make(T, r.d, 3);
        dk::res_snake(cx, ds, Ref(x), z ? Ref(z) : Ref(), zl, Ref(bias), true, Ref(r.s1.a), Ref(r.s1.ia), Ref(in), lay, c, name);
        const int cols = lay.out_cols();
        std::snprintf(name2, sizeof name2, "s%d.conv7", s);
        conv(r.c7, Ref(in), cols, Ref(y), name2);
        dk::bias_snake(cx, ds, Ref(y), Ref(r.c7.b), Ref(r.s2.a), Ref(r.s2.ia), size_t(cols), c, name);
        std::snprintf(name2, sizeof name2, "s%d.conv1", s);
        conv(r.c1, Ref(y), cols, Ref(in), name2);
        z = in;
        zl = lay;
        bias = &r.c1.b;
      }
    }
    // 最後: Snake → 畳み込み (C → 1、k=7) → tanh
    {
      const int c = ch_[kDecStages];
      DevBuf* dst = z == f1 ? f2 : f1;
      lay = DecLayout::make(T, 1, 3);
      dk::res_snake(cx, ds, Ref(x), z ? Ref(z) : Ref(), zl, Ref(bias), false, Ref(fin_s_.a), Ref(fin_s_.ia), Ref(dst), lay, c, "out.elem");
      dk::final_conv(cx, ds, Ref(dst), Ref(fin_w_), fin_b_, T, c, 7, Ref(wave_), "out.conv7");
      mac("out.conv7", double(T) * 7 * c);
    }
    const size_t n = size_t(pc.out_hi - pc.out_lo) * size_t(hop);
    cx.download(Ref(wave_, size_t(pc.out_lo - pc.in_lo) * size_t(hop)), audio, n);
  }
  // MPS の行列積が NaN を返す現象 (gemm.hpp の mps_fallback の説明) への備え: 入力が有限なのに波形に NaN があれば、
  // 以後は MPS を使わない経路に切り替える。true なら呼び出し側がそのブロックを計算し直す。
  bool mps_went_wrong(Ref zsrc, const DecPiece& p, const float* audio) {
    if (!sh_->gemm.mps_enabled() || sh_->gemm.mps_fallback()) return false;
    if (!sh_->test_fallback && all_finite(audio, size_t(p.out_hi - p.out_lo) * size_t(hop))) return false;
    // 入力はデバイスのバッファにある (共有メモリーなのでホストからそのまま読める)
    if (!all_finite(zsrc.buf->ptr + zsrc.off + size_t(p.in_lo) * size_t(latent_dim), size_t(p.in_hi - p.in_lo) * size_t(latent_dim))) return false;
    sh_->switch_to_fallback("decoder");
    return true;
  }
  void run_all(Ref zsrc, int T, float* audio) {
    const double t1 = wall_ms();
    s_open_ = false;
    const std::vector<DecPiece> ps = plan(T);
    int big = 0;
    for (const DecPiece& p : ps) big = std::max(big, p.in_hi - p.in_lo);
    reserve(big);
    double enq = 0;
    for (const DecPiece& p : ps) {
      const double a = wall_ms();
      enqueue_piece(zsrc, p, audio + size_t(p.out_lo) * size_t(hop));
      enq += wall_ms() - a;
      cx_->flush();  // 1 つごとに完了を待つ
      if (mps_went_wrong(zsrc, p, audio + size_t(p.out_lo) * size_t(hop))) {
        enqueue_piece(zsrc, p, audio + size_t(p.out_lo) * size_t(hop));
        cx_->flush();
      }
    }
    t_enqueue = enq;
    t_sync = wall_ms() - t1 - enq;
    t_copy = 0;
    last_runs = int(ps.size());
  }
};

}  // namespace irn::metal
