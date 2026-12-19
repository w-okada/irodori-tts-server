// irodori: DACVAE decoder (latent frames -> waveform) for Irodori-TTS.
// Clean-room implementation of the decode path of the `dacvae` package as Irodori-TTS uses it
// (watermark branch disabled, i.e. `decoder.alpha == 0`):
//
//   z [T][D] -> quantizer.out_proj (1x1) -> decoder.model.0 (k=7)
//     -> 4 x { Snake, ConvTranspose1d(k=2u, stride=u), ResidualUnit(d=1), (d=3), (d=9) }
//     -> wm_model.encoder_block.pre: Snake, Conv1d(C->1, k=7), Tanh
//
// Execution model
//   The network is fully convolutional with a finite receptive field, so every stage can be
//   evaluated on a time range.  Stages below `par_stage` run once over the whole utterance with
//   the convolution kernels parallelised internally.  From `par_stage` on, the utterance is cut
//   into time chunks; each chunk is one task on one thread, uses thread-private buffers that fit
//   the core's L2 cache, and recurses into sub-chunks for the later (higher-rate) stages.
//   Each chunk computes exactly the halo that the layers above it need (ranges shrink layer by
//   layer), so the output is identical to evaluating every layer over the full utterance.
//   Nothing is allocated during `decode`.
#pragma once
#include <cmath>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>
#if defined(IRN_USE_ACCELERATE) && defined(__APPLE__)
#include <atomic>
#endif
#include "conv.hpp"
#include "core.hpp"
#include "nn.hpp"
#include "pth.hpp"

namespace irn {

constexpr int kStages = 4;

struct Options {
  int max_frames = 750;  // longest utterance in latent frames (25 frames / s)
  // First stage (1..4) that is evaluated in per-thread time chunks.
  int par_stage = 2;
  // chunk[s]: rows of the input of stage s per chunk (0 = take the parent's range whole).
  // Must be > 0 for s == par_stage.
  int chunk[kStages + 1] = {0, 8, 32, 160, 0};
  bool calibrate = true;  // measure per-thread speed once at construction (a short dummy decode)
};

struct Range {
  int lo = 0, hi = 0;
};
inline int fdiv(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
inline int cdiv(int a, int b) { return -fdiv(-a, b); }
inline Range clampr(int lo, int hi, int L) { return {lo < 0 ? 0 : lo, hi > L ? L : hi}; }

// Channels-last rows addressed by absolute time; `base` is the absolute index of the first row.
struct Buf {
  float* mem = nullptr;
  int C = 0, cap = 0, base = 0;
  float* row(int t) const { return mem + ptrdiff_t(t - base) * C; }
  void check(int lo, int hi) const {
    if (lo < base || hi > base + cap) {
      std::fprintf(stderr, "irn: buffer range [%d,%d) outside [%d,%d)\n", lo, hi, base, base + cap);
      std::abort();
    }
  }
  void zero(int lo, int hi) const {
    if (hi <= lo) return;
    check(lo, hi);
    std::memset(row(lo), 0, sizeof(float) * size_t(hi - lo) * size_t(C));
  }
  static Buf make(Arena& ar, int rows, int C) {
    Buf b;
    b.C = C;
    b.cap = rows;
    b.mem = ar.floats(size_t(rows) * size_t(C));
    return b;
  }
};

class Decoder {
 public:
  int latent_dim = 0, sample_rate = 0, hop = 1;
  int rate[kStages + 1] = {1, 1, 1, 1, 1};  // upsampling factor of stage s
  int ch[kStages + 1] = {};                 // channels of the output of stage s (ch[0]: after model.0)
  Options opt;
  double load_ms = 0;
  uint64_t macs_per_frame = 0;

  // prof[tid][s]: s = 0 -> out_proj + model.0, 1..4 -> stage s, 5 -> final conv
  struct alignas(64) Prof {
    double ms[kStages + 2] = {};
  };
  std::vector<Prof> prof;

  Decoder(const irn::pth::Checkpoint& ck, const Options& o, ThreadPool& pool) : opt(o), pool_(pool) {
    const double t0 = irn::now_ms();
    Weights w{&ck, ck.get(ck.root, "state_dict")};
    if (w.dict < 0) throw std::runtime_error("checkpoint has no state_dict");
    if (opt.par_stage < 1 || opt.par_stage > kStages) throw std::runtime_error("par_stage must be 1..4");
    if (opt.chunk[opt.par_stage] <= 0) throw std::runtime_error("chunk[par_stage] must be > 0");
    ex_.pool = &pool;
    const int nt = pool.threads();
    scratch_.resize(size_t(nt));
    for (auto& p : scratch_) p = ar_.floats(irn::kScratchFloats);
    ex_.scratch = scratch_.data();
    prof.resize(size_t(nt));
#if defined(IRN_ACCEL)  // macOS + Accelerate: the convolutions as [k][ic][oc] matrices for cblas_sgemm (accel.hpp)
    accel_ = irn::accel::enabled(irn::accel::Part::Dec);
    irn::accel::PackScope accel_scope(accel_ ? irn::accel::kConv : irn::accel::kNeon);
#endif
    build(w);
    plan();
    ar_.prefault();
    if (opt.calibrate) calibrate();
    load_ms = irn::now_ms() - t0;
  }

  size_t arena_bytes() const { return ar_.bytes(); }
  // One short dummy decode: measures the speed of every thread (the scheduler needs it to tell
  // fast from slow cores) and warms the caches.
  void calibrate() {
    int T = (3 * pool_.threads() * opt.chunk[opt.par_stage]) / (opt.par_stage == 2 ? rate[1] : 1) + 1;
    if (T > opt.max_frames) T = opt.max_frames;
    std::vector<float> z(size_t(T) * size_t(latent_dim), 0.0f), a(size_t(T) * size_t(hop));
    decode(z.data(), T, a.data());
    reset_prof();
  }
  int samples(int frames) const { return frames * hop; }
  void reset_prof() {
    for (auto& p : prof) p = Prof();
  }

  // z: [T][latent_dim] (row-major, any alignment); audio: T * hop samples.
  void decode(const float* z, int T, float* audio) {
    if (T < 1 || T > opt.max_frames) throw std::runtime_error("decode: frame count out of range");
    irn::ScopedDenormalsOff dn;
    double t0 = irn::now_ms();
    front(z, T);
    double t1 = irn::now_ms();
    prof[0].ms[0] += t1 - t0;
    t0 = t1;
    for (int s = 1; s < opt.par_stage; ++s) {
      stage(s, Run{this, 0, false}, g_[s - 1].X, g_[s], 0, len_[s]);
      t1 = irn::now_ms();
      prof[0].ms[s] += t1 - t0;
      t0 = t1;
    }
    const int ps = opt.par_stage, n = opt.chunk[ps];
    wave(ps, g_[ps - 1].X, 0, (len_[ps - 1] + n - 1) / n, audio);
  }

  // ---- streaming: the same computation, delivered in time order ----
  // stream_begin runs only the cheap front (out_proj + model.0); every stream_read then decodes
  // the next block of whole chunks (chunk_samples() samples each, the last one may be shorter;
  // at most `max_chunks`) and returns the number of samples written (0 at the end).
  // Block sizes are chosen here: the first block is what the fast cores finish in one chunk
  // time (one chunk per fast thread), later blocks double up to 4 chunks per thread.
  // `z` is not referenced after begin.
  int chunk_samples() const { return opt.chunk[2] * (hop / rate[1]); }
  void stream_begin(const float* z, int T) {
    if (opt.par_stage != 2) throw std::runtime_error("streaming requires par_stage == 2");
    if (T < 1 || T > opt.max_frames) throw std::runtime_error("stream_begin: frame count out of range");
    irn::ScopedDenormalsOff dn;
    const double t0 = irn::now_ms();
    front(z, T);
    prof[0].ms[0] += irn::now_ms() - t0;
    s_chunk_ = 0;
    s_y1_ = 0;
    s_block_ = 0;
    s_open_ = true;
  }
  int stream_read(float* audio, int max_chunks) {
    if (!s_open_) throw std::runtime_error("stream_read: no stream");
    irn::ScopedDenormalsOff dn;
    const int n = opt.chunk[2], L1 = len_[1], per = hop / rate[1];
    const int total = (L1 + n - 1) / n;
    if (max_chunks < 1) throw std::runtime_error("stream_read: max_chunks must be >= 1");
    const int nthr = pool_.threads();
    int want = s_block_ == 0 ? fast_threads() : s_block_ * 2;
#if defined(IRN_ACCEL)
    // the chunks of a block are computed one after another, so the first block is kept short
    if (accel_ && s_block_ == 0) want = kAccelFirstChunks;
#endif
    if (want > 4 * nthr) want = 4 * nthr;
    if (want > max_chunks) want = max_chunks;
    const int c0 = s_chunk_, c1 = c0 + want < total ? c0 + want : total;
    if (c0 >= c1) return 0;
    s_block_ = want;
    const int a = c0 * n, b = c1 * n < L1 ? c1 * n : L1;
    // stage 1 only as far as these chunks read it (in segments, through a private work buffer:
    // the stage overwrites its buffer in place, so finished rows are copied out)
    const Range need = in_need(2, down_need(2, a * rate[2], b * rate[2], len_), len_);
    const double t0 = irn::now_ms();
    while (s_y1_ < need.hi) {
      const int lo = s_y1_;
      int hi = need.hi > lo + kSeg1Min ? need.hi : lo + kSeg1Min;  // read a little ahead: fewer halos
      if (hi > lo + kSeg1Max) hi = lo + kSeg1Max;
      if (hi > L1) hi = L1;
      w1_.X.base = w1_.A.base = w1_.B.base = lo - kSeg1Margin;
      stage(1, Run{this, 0, false}, g_[0].X, w1_, lo, hi);
      std::memcpy(g_[1].X.row(lo), w1_.X.row(lo), sizeof(float) * size_t(hi - lo) * size_t(ch[1]));
      if (lo == 0) g_[1].X.zero(-kOutMargin, 0);
      if (hi == L1) g_[1].X.zero(L1, L1 + kOutMargin);
      s_y1_ = hi;
    }
    prof[0].ms[1] += irn::now_ms() - t0;
    float* shifted = audio - ptrdiff_t(a) * per;  // chunk() indexes audio by absolute sample
    wave(2, g_[1].X, c0, c1, shifted);
    s_chunk_ = c1;
    return (b - a) * per;
  }

 private:
  static constexpr int kSeg1Min = 128, kSeg1Max = 1024;  // rows of stage 1 per streaming segment
  static constexpr int kSeg1Margin = 39 + 16 + 27 + 8;

  // Threads whose recent chunk time is within 1.6x of the fastest (all of them before any
  // measurement).  On a P/E hybrid CPU these are the P cores.
 public:
  int fast_threads() const {
    float mn = 0;
    for (const auto& c : ctx_)
      if (c.ew > 0 && (mn == 0 || c.ew < mn)) mn = c.ew;
    int n = 0;
    for (const auto& c : ctx_) n += (c.ew == 0 || c.ew <= 1.6f * mn) ? 1 : 0;
    return n;
  }

 private:

  // Chunks [c0,c1) of stage `ps` on all threads.  Fast threads take chunks from the front (so
  // the audio becomes available in time order); a thread that is r times slower takes one from
  // the back, and only while enough chunks are left that the fast threads stay busy until it
  // is done, so that the block does not wait for a slow thread at its end.
  void wave(int ps, const Buf& in, int c0, int c1, float* audio) {
    const int n = opt.chunk[ps], L = len_[ps - 1], nthr = pool_.threads();
#if defined(IRN_ACCEL)
    if (accel_) {
      // The matrix products go to cblas_sgemm, which does not get faster with more callers (accel.hpp), so
      // only a few threads ("lanes") take chunks: while one of them is inside a product, the others do the
      // element-wise work (Snake, bias, residual) of their own chunks.  With one lane the element-wise work of
      // each layer is spread over the pool instead.
      int lanes = accel_lanes_ < nthr ? accel_lanes_ : nthr;
      if (lanes > c1 - c0) lanes = c1 - c0;
      accel_par_ = lanes <= 1;
      if (accel_par_) {
        for (int c = c0; c < c1; ++c) chunk(ps, 0, in, c * n, c * n + n < L ? c * n + n : L, audio);
      } else {
        std::atomic<int> next{c0};
        pool_.parallel(lanes, [&](int, int tid) {
          for (;;) {
            const int c = next.fetch_add(1);
            if (c >= c1) break;
            chunk(ps, tid, in, c * n, c * n + n < L ? c * n + n : L, audio);
          }
        });
      }
      return;
    }
#endif
    float mn = 0;
    for (const auto& c : ctx_)
      if (c.ew > 0 && (mn == 0 || c.ew < mn)) mn = c.ew;
    const int nfast = fast_threads();
    struct {
      std::mutex m;
      int lo, hi;
    } q;
    q.lo = c0;
    q.hi = c1;
    pool_.parallel(nthr, [&](int, int tid) {
      Ctx& cx = ctx_[size_t(tid)];
      const float ratio = (cx.ew > 0 && mn > 0) ? cx.ew / mn : 1.0f;
      const bool slow = ratio > 1.6f;
      // a slow chunk started now ends ceil(ratio) fast-chunk times later; the fast threads need
      // (left / nfast) of them for the rest, so leave them (ceil(ratio) - 1) rounds of work
      const int keep = slow ? (int(std::ceil(ratio)) - 1) * nfast : 0;
      for (;;) {
        int c = -1;
        bool empty;
        {
          std::lock_guard<std::mutex> g(q.m);
          empty = q.lo >= q.hi;
          if (!empty && q.hi - q.lo > keep) c = slow ? --q.hi : q.lo++;
        }
        if (empty) break;
        if (c < 0) {  // slow thread, nothing left for it: stay until the block is done
          for (int i = 0; i < 2000; ++i) _mm_pause();
          continue;
        }
        const int a = c * n, b = a + n < L ? a + n : L;
        const double t0 = irn::now_ms();
        chunk(ps, tid, in, a, b, audio);
        const float v = float((irn::now_ms() - t0) / double(b - a));
        cx.ew = cx.ew > 0 ? 0.7f * cx.ew + 0.3f * v : v;
      }
    });
  }

  void front(const float* z, int T) {
    len_[0] = T;
    for (int s = 1; s <= kStages; ++s) len_[s] = len_[s - 1] * rate[s];
    {
      ConvIO io;
      io.src = z;
      io.src_C = latent_dim;
      io.dst = E_.row(0);
      io.dst_C = E_.C;
      io.T = T;
      irn::conv_run(ex_, out_proj_, io);
      E_.zero(-3, 0);
      E_.zero(T, T + 3);
      ConvIO i2;
      i2.src = E_.row(0);
      i2.src_C = E_.C;
      i2.dst = g_[0].X.row(0);
      i2.dst_C = ch[0];
      i2.T = T;
      i2.post = Post::Snake;
      i2.sn_a = st_[1].a_in;
      i2.sn_ia = st_[1].ia_in;
      irn::conv_run(ex_, conv0_, i2);
      g_[0].X.zero(-kOutMargin, 0);
      g_[0].X.zero(T, T + kOutMargin);
    }
  }

  static constexpr int kOutMargin = 3;  // zero rows kept around a stage output at the sequence ends
  static constexpr int kRuHalo = 39;    // 3 * (1 + 3 + 9): rows of ConvTranspose output a stage needs per side

  struct RU {
    PackedConv c7, c1;
    const float *a1 = nullptr, *ia1 = nullptr, *a2 = nullptr, *ia2 = nullptr;
    int d = 1;
  };
  struct Stage {
    int Cin = 0, C = 0, u = 1;
    PackedConv up;
    RU ru[3];
    const float *a_in = nullptr, *ia_in = nullptr;  // Snake applied to the stage input
  };
  struct Bufs {
    Buf X, A, B;
  };
  struct Run {
    Decoder* d;
    int tid;
    bool serial;
    void conv(const PackedConv& pc, const ConvIO& io) const {
      if (serial)
        irn::conv_run_serial(d->ex_, pc, io, tid);
      else
        irn::conv_run(d->ex_, pc, io);
    }
    void snake(float* dst, const float* src, int rows, int C, const float* a, const float* ia) const {
      if (serial)
        snake_rows(dst, src, rows, C, a, ia);
      else
        irn::par_range(d->pool_, rows, 64, [&](int lo, int hi) {
          snake_rows(dst + ptrdiff_t(lo) * C, src + ptrdiff_t(lo) * C, hi - lo, C, a, ia);
        });
    }
  };

  static void snake_rows(float* dst, const float* src, int rows, int C, const float* a, const float* ia) {
    for (int t = 0; t < rows; ++t) {
      const float* s = src + ptrdiff_t(t) * C;
      float* d = dst + ptrdiff_t(t) * C;
      for (int c = 0; c < C; c += 8) {
        const __m256 x = _mm256_load_ps(s + c);
        const __m256 sn = simd::sin(_mm256_mul_ps(x, _mm256_load_ps(a + c)));
        _mm256_store_ps(d + c, _mm256_fmadd_ps(_mm256_load_ps(ia + c), _mm256_mul_ps(sn, sn), x));
      }
    }
  }

  // ---- weights ----
  std::vector<float> wn_conv(const Weights& w, const std::string& p, int oc, int ic, int k) const {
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
  // weight_norm on ConvTranspose1d: dim 0 is the INPUT channel
  std::vector<float> wn_convt(const Weights& w, const std::string& p, int ic, int oc, int k) const {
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
  PackedConv conv(const Weights& w, const std::string& p, int oc, int ic, int k, int dil) {
    std::vector<float> wt = wn_conv(w, p, oc, ic, k), b = w.get(p + ".bias", {oc});
    return irn::pack_conv(ar_, wt.data(), b.data(), nullptr, oc, ic, k, 1, dil, (k - 1) * dil / 2, false);
  }
  void snake_param(const Weights& w, const std::string& name, int C, const float*& a, const float*& ia) {
    std::vector<float> al = w.get(name, {1, C, 1}), inv(al.size());
    for (size_t i = 0; i < al.size(); ++i) inv[i] = 1.0f / (al[i] + 1e-9f);
    a = irn::arena_copy(ar_, al);
    ia = irn::arena_copy(ar_, inv);
  }

  void build(const Weights& w) {
    const auto& op = w.tensor("quantizer.out_proj.weight_v");
    const auto& c0 = w.tensor("decoder.model.0.weight_v");
    if (op.shape.size() != 3 || c0.shape.size() != 3) throw std::runtime_error("unexpected decoder layout");
    latent_dim = int(op.shape[1]);
    const int emb = int(op.shape[0]);
    ch[0] = int(c0.shape[0]);
    if (int(c0.shape[1]) != emb || c0.shape[2] != 7) throw std::runtime_error("unexpected decoder.model.0");
    {
      std::vector<float> wt = wn_conv(w, "quantizer.out_proj", emb, latent_dim, 1);
      std::vector<float> b = w.get("quantizer.out_proj.bias", {emb});
      out_proj_ = irn::pack_conv(ar_, wt.data(), b.data(), nullptr, emb, latent_dim, 1, 1, 1, 0, false);
    }
    conv0_ = conv(w, "decoder.model.0", ch[0], emb, 7, 1);
    macs_per_frame = out_proj_.macs_per_t + conv0_.macs_per_t;
    emb_ = emb;
    hop = 1;
    uint64_t rows = 1;
    for (int s = 1; s <= kStages; ++s) {
      Stage& st = st_[s];
      const std::string p = "decoder.model." + std::to_string(s) + ".block.";
      const auto& tv = w.tensor(p + "1.weight_v");
      st.Cin = ch[s - 1];
      st.C = ch[s] = int(tv.shape[1]);
      const int k = int(tv.shape[2]);
      st.u = rate[s] = k / 2;
      if (int(tv.shape[0]) != st.Cin || k != 2 * st.u || st.u % 2 != 0 || st.C % 16 != 0)
        throw std::runtime_error("unsupported upsampling geometry in stage " + std::to_string(s));
      hop *= st.u;
      rows *= uint64_t(st.u);
      snake_param(w, p + "0.alpha", st.Cin, st.a_in, st.ia_in);
      {
        std::vector<float> wt = wn_convt(w, p + "1", st.Cin, st.C, k), b = w.get(p + "1.bias", {st.C});
        st.up = irn::pack_conv_transpose(ar_, wt.data(), b.data(), st.Cin, st.C, k, st.u, st.u / 2);
      }
      macs_per_frame += st.up.macs_per_t * (rows / uint64_t(st.u));
      static const int idx[3] = {4, 5, 8}, dil[3] = {1, 3, 9};
      for (int j = 0; j < 3; ++j) {
        RU& r = st.ru[j];
        const std::string q = p + std::to_string(idx[j]) + ".block.";
        r.d = dil[j];
        snake_param(w, q + "0.alpha", st.C, r.a1, r.ia1);
        r.c7 = conv(w, q + "1", st.C, st.C, 7, r.d);
        snake_param(w, q + "2.alpha", st.C, r.a2, r.ia2);
        r.c1 = conv(w, q + "3", st.C, st.C, 1, 1);
        macs_per_frame += (r.c7.macs_per_t + r.c1.macs_per_t) * rows;
      }
    }
    {
      const int C = ch[kStages];
      const std::string p = "decoder.wm_model.encoder_block.pre.";
      snake_param(w, p + "0.alpha", C, fin_a_, fin_ia_);
      std::vector<float> wt = wn_conv(w, p + "1", 1, C, 7), b = w.get(p + "1.bias", {1});
      float* f = ar_.floats(size_t(7) * size_t(C));
      for (int c = 0; c < C; ++c)
        for (int k = 0; k < 7; ++k) f[size_t(k) * C + c] = wt[size_t(c) * 7 + k];
      fin_w_ = f;
      fin_b_ = b[0];
      macs_per_frame += uint64_t(7) * C * rows;
    }
    sample_rate = 0;
    const int md = ck_int(w, "sample_rate");
    sample_rate = md > 0 ? md : 48000;
  }

  // metadata.kwargs.<key> if present (the checkpoint stores the constructor arguments there)
  static int ck_int(const Weights& w, const std::string& key) {
    const auto& ck = *w.ck;
    const int md = ck.get(ck.root, "metadata");
    if (md < 0 || ck.at(md).kind != irn::pth::Kind::Dict) return -1;
    const int kw = ck.get(md, "kwargs");
    if (kw < 0 || ck.at(kw).kind != irn::pth::Kind::Dict) return -1;
    const int h = ck.get(kw, key);
    if (h < 0 || ck.at(h).kind != irn::pth::Kind::Int) return -1;
    return int(ck.at(h).i);
  }

  // ---- range planning ----
  // Rows of the input of stage s that are read to produce rows [lo,hi) of its output.
  Range in_need(int s, Range r, const int* len) const {
    const int u = st_[s].u;
    const Range r0 = clampr(r.lo - kRuHalo, r.hi + kRuHalo, len[s]);
    return clampr(fdiv(r0.lo, u) - 1, cdiv(r0.hi, u) + 1, len[s - 1]);
  }
  // Rows of the output of stage s needed to produce the audio of its rows [lo,hi).
  Range down_need(int s, int lo, int hi, const int* len) const {
    if (s == kStages) return clampr(lo - 3, hi + 3, len[s]);
    const int u = st_[s + 1].u;
    return in_need(s + 1, down_need(s + 1, lo * u, hi * u, len), len);
  }

  void plan() {
    // halo of down_need per side, measured far away from the sequence ends
    int big[kStages + 1];
    big[0] = 1 << 12;
    for (int s = 1; s <= kStages; ++s) big[s] = big[s - 1] * rate[s];
    for (int s = kStages; s >= 1; --s) {
      const int mid = big[s] / 2;
      const Range r = down_need(s, mid, mid + 1, big);
      halo_[s] = mid - r.lo > r.hi - (mid + 1) ? mid - r.lo : r.hi - (mid + 1);
    }
    const int T = opt.max_frames;
    int maxlen[kStages + 1];
    maxlen[0] = T;
    for (int s = 1; s <= kStages; ++s) maxlen[s] = maxlen[s - 1] * rate[s];
    // whole-utterance buffers
    E_ = Buf::make(ar_, T + 6, emb_);
    E_.base = -3;
    g_.resize(size_t(opt.par_stage));
    g_[0].X = Buf::make(ar_, T + 2 * kOutMargin, ch[0]);
    g_[0].X.base = -kOutMargin;
    for (int s = 1; s < opt.par_stage; ++s) {
      const int m = 27 + 8;
      for (Buf* b : {&g_[size_t(s)].X, &g_[size_t(s)].A, &g_[size_t(s)].B}) {
        *b = Buf::make(ar_, maxlen[s] + 2 * m, ch[s]);
        b->base = -m;
      }
    }
    if (opt.par_stage == 2) {
      if (rate[1] > 16) throw std::runtime_error("unsupported stage 1 rate for streaming");
      for (Buf* b : {&w1_.X, &w1_.A, &w1_.B}) *b = Buf::make(ar_, kSeg1Max + 2 * kSeg1Margin, ch[1]);
    }
    // per-thread chunk buffers
    int core = 0;  // rows of the input of stage s per call
    ctx_.resize(size_t(pool_.threads()));
    for (int s = opt.par_stage; s <= kStages; ++s) {
      core = opt.chunk[s] > 0 ? opt.chunk[s] : core * rate[s - 1];
      if (opt.chunk[s] > 0 && s > opt.par_stage) {
        const int parent = core_[s - 1] * rate[s - 1];
        if (core > parent) core = parent;
      }
      core_[s] = core;
      margin_[s] = halo_[s] + kRuHalo + rate[s] + 27 + 8;
      const int rows = core * rate[s] + 2 * margin_[s];
      for (auto& c : ctx_)
        for (Buf* b : {&c.b[s].X, &c.b[s].A, &c.b[s].B}) *b = Buf::make(ar_, rows, ch[s]);
    }
  }

  // ---- evaluation ----
  // Computes the output of stage s (with the Snake of the consumer already applied) on rows
  // [lo,hi) into bf.X.  `in` holds the stage input (Snake applied) with zero rows outside the
  // sequence.
  void stage(int s, const Run& r, const Buf& in, Bufs& bf, int lo, int hi) {
    const Stage& st = st_[s];
    const int L = len_[s], u = st.u, C = st.C;
    Range rr[4];
    rr[3] = {lo, hi};
    rr[2] = clampr(lo - 27, hi + 27, L);
    rr[1] = clampr(rr[2].lo - 9, rr[2].hi + 9, L);
    rr[0] = clampr(rr[1].lo - 3, rr[1].hi + 3, L);
    const int ta = fdiv(rr[0].lo, u), tb = cdiv(rr[0].hi, u);
    in.check(ta - 1, tb + 1);
    bf.X.check(ta * u, tb * u);
    {
      ConvIO io;
      io.src = in.row(ta);
      io.src_C = in.C;
      io.dst = bf.X.row(ta * u);
      io.dst_C = C;
      io.T = tb - ta;
      r.conv(st.up, io);
    }
    for (int j = 0; j < 3; ++j) {
      const RU& ru = st.ru[j];
      const Range R = rr[j + 1];
      const int pad = 3 * ru.d;
      const Range Rc = clampr(R.lo - pad, R.hi + pad, L);
      bf.A.check(R.lo - pad, R.hi + pad);
      bf.B.check(R.lo, R.hi);
      r.snake(bf.A.row(Rc.lo), bf.X.row(Rc.lo), Rc.hi - Rc.lo, C, ru.a1, ru.ia1);
      if (R.lo - pad < 0) bf.A.zero(R.lo - pad, 0);
      if (R.hi + pad > L) bf.A.zero(L, R.hi + pad);
      ConvIO io;
      io.src = bf.A.row(R.lo);
      io.src_C = C;
      io.dst = bf.B.row(R.lo);
      io.dst_C = C;
      io.T = R.hi - R.lo;
      io.post = Post::Snake;
      io.sn_a = ru.a2;
      io.sn_ia = ru.ia2;
      r.conv(ru.c7, io);
      ConvIO i2;
      i2.src = bf.B.row(R.lo);
      i2.src_C = C;
      i2.dst = bf.X.row(R.lo);
      i2.dst_C = C;
      i2.add = bf.X.row(R.lo);
      i2.T = R.hi - R.lo;
      if (j == 2) {
        i2.post = Post::Snake;
        i2.sn_a = s < kStages ? st_[s + 1].a_in : fin_a_;
        i2.sn_ia = s < kStages ? st_[s + 1].ia_in : fin_ia_;
      }
      r.conv(ru.c1, i2);
    }
    if (lo == 0) bf.X.zero(-kOutMargin, 0);
    if (hi == L) bf.X.zero(L, L + kOutMargin);
  }

  void final_conv(const Buf& S, int lo, int hi, float* audio) const {
    const int n = 7 * S.C;
    const __m256 vb = _mm256_set1_ps(fin_b_);
    alignas(32) float tmp[8];
    int t = lo;
    for (; t + 8 <= hi; t += 8) {
      for (int q = 0; q < 8; ++q) tmp[q] = irn::dot16(S.row(t + q - 3), fin_w_, n);
      _mm256_storeu_ps(audio + t, simd::tanh(_mm256_add_ps(_mm256_load_ps(tmp), vb)));
    }
    for (; t < hi; ++t) audio[t] = std::tanh(irn::dot16(S.row(t - 3), fin_w_, n) + fin_b_);
  }

  // One chunk [a,b) of the input rows of stage s (thread `tid`).
  void chunk(int s, int tid, const Buf& in, int a, int b, float* audio) {
    Bufs& bf = ctx_[size_t(tid)].b[s];
    const int u = st_[s].u;
    const Range need = down_need(s, a * u, b * u, len_);
    const int base = a * u - margin_[s];
    bf.X.base = bf.A.base = bf.B.base = base;
    double t0 = irn::now_ms();
#if defined(IRN_ACCEL)
    stage(s, Run{this, tid, !(accel_ && accel_par_)}, in, bf, need.lo, need.hi);
#else
    stage(s, Run{this, tid, true}, in, bf, need.lo, need.hi);
#endif
    double t1 = irn::now_ms();
    prof[size_t(tid)].ms[s] += t1 - t0;
    if (s == kStages) {
#if defined(IRN_ACCEL)
      if (accel_ && accel_par_) {
        const int lo = a * u, hi = b * u;
        irn::par_range(pool_, (hi - lo + 7) / 8, 64, [&](int p, int q) {
          final_conv(bf.X, lo + p * 8, lo + q * 8 < hi ? lo + q * 8 : hi, audio);
        });
      } else
#endif
      final_conv(bf.X, a * u, b * u, audio);
      prof[size_t(tid)].ms[kStages + 1] += irn::now_ms() - t1;
      return;
    }
    const int lo = a * u, hi = b * u;
    const int n = opt.chunk[s + 1] > 0 ? opt.chunk[s + 1] : hi - lo;
    for (int x = lo; x < hi; x += n) chunk(s + 1, tid, bf.X, x, x + n < hi ? x + n : hi, audio);
  }

  struct alignas(64) Ctx {
    Bufs b[kStages + 1];
    float ew = 0;  // moving average of this thread's chunk time [ms per input row]; 0 = unknown
  };

  ThreadPool& pool_;
  Arena ar_{size_t(8) << 30, std::getenv("IRN_NO_HUGEPAGE") == nullptr};
  Exec ex_;
  std::vector<float*> scratch_;
  PackedConv out_proj_, conv0_;
  Stage st_[kStages + 1];
  const float *fin_a_ = nullptr, *fin_ia_ = nullptr, *fin_w_ = nullptr;
  float fin_b_ = 0;
  int emb_ = 0;
  int len_[kStages + 1] = {};
  int halo_[kStages + 1] = {}, margin_[kStages + 1] = {}, core_[kStages + 1] = {};
  Buf E_;
  std::vector<Bufs> g_;  // [0].X: output of model.0; [s]: whole-utterance stage s (s < par_stage)
  std::vector<Ctx> ctx_;
  Bufs w1_;  // streaming: work buffers of one stage-1 segment
  int s_chunk_ = 0, s_y1_ = 0, s_block_ = 0;
  bool s_open_ = false;
#if defined(IRN_ACCEL)
  static constexpr int kAccelFirstChunks = 2;  // first streaming block: 2 chunks (0.32 s of audio)
  bool accel_ = false;
  bool accel_par_ = true;  // the chunks run one at a time, with the element-wise work on the pool
  int accel_lanes_ = accel_env_lanes();
  static int accel_env_lanes() {
    const char* e = std::getenv("IRN_ACCELERATE_LANES");
    const int n = e ? std::atoi(e) : 2;
    return n < 1 ? 1 : n;
  }
#endif
};

}  // namespace irn
