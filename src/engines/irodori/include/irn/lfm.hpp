// irodori: the "fast decoder" of Semantic-DACVAE-Japanese-32dim (latent frames -> 24 kHz waveform).
// A clean implementation of the network described by Irodori-TTS (irodori_tts/lfm_decoder.py, which follows the
// decoder of Liquid Codec in a non-causal form):
//   latent [T][32] -> Linear -> each row repeated `upsample` times (N = T * upsample rows)
//   -> blocks: short convolution (gated, depthwise, centred) or attention over a symmetric window (grouped
//      queries, rotary positions, RMS-normalized q / k, one sigmoid gate per head), then a SwiGLU feed-forward;
//      each of the two between a pre-norm and a post-norm (RMSNorm)
//   -> RMSNorm -> Linear -> log-magnitude and phase of n_fft / 2 + 1 bins -> inverse STFT (Hann window,
//      overlap-add, divided by the window envelope, "same" framing: N frames give N * hop samples) -> gain.
// fp32 throughout.  The dense layers run on the engine's kernels (conv.hpp); nothing is allocated while decoding.
// The file holds the DACVAE encoder next to this decoder: {"format": "semantic-dacvae-fast-decoder", "version": 1,
// "encoder": {"kwargs", "state_dict"}, "decoder": {"type": "lfm", "config", "state_dict"}}.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "conv.hpp"
#include "core.hpp"
#include "linear.hpp"
#include "nn.hpp"
#include "pth.hpp"

namespace irn {

constexpr const char* kFastDecoderFormat = "semantic-dacvae-fast-decoder";

// True if the checkpoint is a fast-decoder file (false: a DACVAE weights file, or something else).
inline bool is_fast_decoder_file(const pth::Checkpoint& ck) {
  if (ck.root < 0 || ck.at(ck.root).kind != pth::Kind::Dict) return false;
  const int f = ck.get(ck.root, "format");
  return f >= 0 && ck.at(f).kind == pth::Kind::Str && ck.at(f).s == kFastDecoderFormat;
}

struct LfmConfig {
  int latent_dim = 32, dim = 256, ffn_dim = 1152, num_layers = 8;
  std::vector<int> attention_layers;
  int num_heads = 8, num_kv_heads = 2, window = 30, kernel_size = 7, upsample = 3;
  int n_fft = 1280, hop_length = 320, sample_rate = 24000;
  double rope_theta = 1e6;
  float max_log_magnitude = 8.f, output_gain = 1.f;
  int samples_per_frame() const { return upsample * hop_length; }
};

// Inverse real FFT of length n = 5^a * 2^b (a = 0 or 1), unnormalized sum x[j] = sum_k X[k] e^{+2 pi i jk / n} over
// the Hermitian extension of the n / 2 + 1 given bins (the imaginary parts of bin 0 and bin n / 2 are ignored, as
// in torch.fft.irfft).  The caller scales by 1 / n.
class InverseRfft {
 public:
  explicit InverseRfft(int n) : n_(n) {
    m_ = n;
    r_ = 1;
    if (m_ % 5 == 0) {
      r_ = 5;
      m_ /= 5;
    }
    if (m_ < 2 || (m_ & (m_ - 1)) != 0 || n % 2) throw std::runtime_error("lfm: n_fft must be 2^b or 5 * 2^b");
    const double two_pi = 6.283185307179586476925286766559;
    tw_.resize(size_t(m_));
    for (int k = 0; k < m_ / 2; ++k) {
      tw_[size_t(2 * k)] = float(std::cos(two_pi * k / m_));
      tw_[size_t(2 * k + 1)] = float(std::sin(two_pi * k / m_));
    }
    rev_.resize(size_t(m_));
    int bits = 0;
    while ((1 << bits) < m_) ++bits;
    for (int i = 0; i < m_; ++i) {
      int v = 0;
      for (int b = 0; b < bits; ++b) v |= ((i >> b) & 1) << (bits - 1 - b);
      rev_[size_t(i)] = v;
    }
    if (r_ > 1) {
      rot_.resize(size_t(n) * 2);
      for (int j = 0; j < n; ++j) {
        rot_[size_t(2 * j)] = float(std::cos(two_pi * j / n));
        rot_[size_t(2 * j + 1)] = float(std::sin(two_pi * j / n));
      }
    }
  }
  int n() const { return n_; }
  size_t work_floats() const { return size_t(r_) * size_t(m_) * 2; }

  // re, im: [n / 2 + 1].  out: [n].  work: work_floats() floats.
  void run(const float* re, const float* im, float* out, float* work) const {
    const int half = n_ / 2;
    // sub-sequence s holds the bins k = r * q + s, bit-reversed in q
    for (int s = 0; s < r_; ++s) {
      float* w = work + size_t(s) * size_t(m_) * 2;
      for (int q = 0; q < m_; ++q) {
        const int k = r_ * q + s;
        float a, b;
        if (k <= half) {
          a = re[k];
          b = (k == 0 || k == half) ? 0.f : im[k];
        } else {
          a = re[n_ - k];
          b = -im[n_ - k];
        }
        const int d = rev_[size_t(q)];
        w[2 * d] = a;
        w[2 * d + 1] = b;
      }
      // radix-2, e^{+i ...}
      for (int len = 2; len <= m_; len <<= 1) {
        const int h = len / 2, step = m_ / len;
        for (int i = 0; i < m_; i += len) {
          for (int j = 0; j < h; ++j) {
            const float c = tw_[size_t(2 * j * step)], sn = tw_[size_t(2 * j * step + 1)];
            float* u = w + 2 * (i + j);
            float* v = w + 2 * (i + j + h);
            const float tr = v[0] * c - v[1] * sn, ti = v[0] * sn + v[1] * c;
            v[0] = u[0] - tr;
            v[1] = u[1] - ti;
            u[0] += tr;
            u[1] += ti;
          }
        }
      }
    }
    if (r_ == 1) {
      for (int j = 0; j < n_; ++j) out[j] = work[2 * j];
      return;
    }
    // x[j] = sum_s e^{2 pi i s j / n} Y_s[j mod m]  (real part)
    for (int j = 0; j < n_; ++j) {
      const int jm = j & (m_ - 1);
      float acc = work[2 * jm];
      for (int s = 1; s < r_; ++s) {
        const int a = int((int64_t(s) * j) % n_);
        const float* y = work + (size_t(s) * size_t(m_) + size_t(jm)) * 2;
        acc += y[0] * rot_[size_t(2 * a)] - y[1] * rot_[size_t(2 * a + 1)];
      }
      out[j] = acc;
    }
  }

 private:
  int n_ = 0, m_ = 0, r_ = 1;
  std::vector<float> tw_, rot_;
  std::vector<int> rev_;
};

class LfmDecoder {
 public:
  LfmConfig cfg;
  double load_ms = 0;
  // accumulated wall time [ms]: 0 input, 1 conv blocks (operator), 2 attention blocks (operator), 3 feed-forward,
  // 4 head, 5 inverse STFT
  double prof[6] = {};

  // `decoder`: the "decoder" dict of a fast-decoder file.  max_frames: the longest latent one pass takes
  // (longer inputs are decoded in pieces with context, which gives the same result).  plus_context: one pass
  // takes max_frames + 2 * receptive_field() frames (for a caller that cuts the pieces itself).
  LfmDecoder(const pth::Checkpoint& ck, int decoder, ThreadPool& pool, int max_frames = 1500, bool plus_context = false)
      : pool_(pool), max_T_(max_frames) {
    const double t0 = now_ms();
    read_config(ck, decoder);
    if (max_frames < 1) throw std::runtime_error("lfm: bad max_frames");
    if (plus_context) {
      int n = 0;
      for (int i = 0; i < cfg.num_layers; ++i)
        n += std::find(cfg.attention_layers.begin(), cfg.attention_layers.end(), i) != cfg.attention_layers.end()
                 ? cfg.window : cfg.kernel_size / 2;
      max_frames += 2 * ((n + cfg.n_fft / cfg.hop_length + cfg.upsample - 1) / cfg.upsample);
      max_T_ = max_frames;
    }
    const LfmConfig& c = cfg;
    D_ = c.dim;
    F_ = c.ffn_dim;
    hd_ = D_ / c.num_heads;
    nbin_ = c.n_fft / 2 + 1;
    if (D_ % 16 || F_ % 16 || hd_ % 16 || c.num_heads % c.num_kv_heads || (c.n_fft - c.hop_length) % 2 ||
        c.kernel_size % 2 == 0 || c.latent_dim < 1 || c.upsample < 1 || max_frames < 1)
      throw std::runtime_error("lfm: unsupported configuration");
    kvd_ = c.num_kv_heads * hd_;
    qkvg_ = D_ + 2 * kvd_ + (c.num_heads + 15) / 16 * 16;
    headC_ = (2 * nbin_ + 15) / 16 * 16;
    maxN_ = max_frames * c.upsample;
    fft_ = std::make_unique<InverseRfft>(c.n_fft);

    const size_t weights = size_t(9) * size_t(D_) * F_ * c.num_layers / 2 + size_t(headC_) * D_ * 2 + (size_t(1) << 22);
    const size_t rowf = size_t(D_) * 4 + size_t(3 * D_) + size_t(qkvg_) + size_t(kvd_) * 2 + 2 * size_t(hd_);
    const size_t work = rowf * size_t(maxN_ + 8) + size_t(kBlock) * (size_t(3) * F_ + D_ + headC_ + c.n_fft) +
                        size_t(pool.threads()) * (kScratchFloats + fft_->work_floats() + size_t(4) * nbin_ + 4096);
    ar_ = std::make_unique<Arena>((weights + work) * sizeof(float) * 2 + (size_t(1) << 24), false);
    Arena& ar = *ar_;
    ex_.pool = &pool;
    scratch_.resize(size_t(pool.threads()));
    for (auto& p : scratch_) p = ar.floats(kScratchFloats);
    ex_.scratch = scratch_.data();

    const int sd = ck.get(decoder, "state_dict");
    if (sd < 0) throw std::runtime_error("lfm: no state_dict");
    Weights w{&ck, sd};
    in_proj_ = lin(w, "in_proj.weight", "in_proj.bias", D_, c.latent_dim);
    layers_.resize(size_t(c.num_layers));
    for (int i = 0; i < c.num_layers; ++i) {
      Layer& L = layers_[size_t(i)];
      const std::string p = "layers." + std::to_string(i) + ".";
      L.attention = std::find(c.attention_layers.begin(), c.attention_layers.end(), i) != c.attention_layers.end();
      if (L.attention) {
        // one product for q | k | v | gate
        std::vector<float> cat(size_t(qkvg_) * D_, 0.f);
        const auto q = w.get(p + "self_attn.q_proj.weight", {D_, D_});
        const auto k = w.get(p + "self_attn.k_proj.weight", {kvd_, D_});
        const auto v = w.get(p + "self_attn.v_proj.weight", {kvd_, D_});
        const auto g = w.get(p + "self_attn.g_proj.weight", {c.num_heads, D_});
        std::memcpy(cat.data(), q.data(), q.size() * 4);
        std::memcpy(cat.data() + q.size(), k.data(), k.size() * 4);
        std::memcpy(cat.data() + q.size() + k.size(), v.data(), v.size() * 4);
        std::memcpy(cat.data() + q.size() + k.size() + v.size(), g.data(), g.size() * 4);
        L.a = pack_linear(ar, pool, cat.data(), nullptr, qkvg_, D_);
        L.b = lin(w, p + "self_attn.o_proj.weight", "", D_, D_);
        L.qn = arena_copy(ar, w.get(p + "self_attn.q_norm.weight", {hd_}));
        L.kn = arena_copy(ar, w.get(p + "self_attn.k_norm.weight", {hd_}));
      } else {
        L.a = lin(w, p + "conv.in_proj.weight", "", 3 * D_, D_);
        L.b = lin(w, p + "conv.out_proj.weight", "", D_, D_);
        // depthwise kernel [D][1][k] -> [k][D]
        const auto dw = w.get(p + "conv.conv.weight", {D_, 1, c.kernel_size});
        L.dw = ar.floats(size_t(c.kernel_size) * D_);
        for (int ch = 0; ch < D_; ++ch)
          for (int j = 0; j < c.kernel_size; ++j) L.dw[size_t(j) * D_ + ch] = dw[size_t(ch) * c.kernel_size + j];
      }
      {  // w1 | w3 in one product
        std::vector<float> cat(size_t(2) * F_ * D_);
        const auto w1 = w.get(p + "feed_forward.w1.weight", {F_, D_});
        const auto w3 = w.get(p + "feed_forward.w3.weight", {F_, D_});
        std::memcpy(cat.data(), w1.data(), w1.size() * 4);
        std::memcpy(cat.data() + w1.size(), w3.data(), w3.size() * 4);
        L.f13 = pack_linear(ar, pool, cat.data(), nullptr, 2 * F_, D_);
      }
      L.f2 = lin(w, p + "feed_forward.w2.weight", "", D_, F_);
      L.n_op = arena_copy(ar, w.get(p + "operator_norm.weight", {D_}));
      L.n_post = arena_copy(ar, w.get(p + "post_operator_norm.weight", {D_}));
      L.n_ffn = arena_copy(ar, w.get(p + "ffn_norm.weight", {D_}));
      L.n_postffn = arena_copy(ar, w.get(p + "post_ffn_norm.weight", {D_}));
    }
    norm_ = arena_copy(ar, w.get("norm.weight", {D_}));
    head_ = lin(w, "head.weight", "head.bias", 2 * nbin_, D_);

    // work buffers
    X_ = ar.floats(size_t(maxN_) * D_);
    H_ = ar.floats(size_t(maxN_) * D_);
    A_ = ar.floats(size_t(maxN_) * std::max(3 * D_, qkvg_));
    Y_ = ar.floats(size_t(maxN_) * D_);
    Qr_ = ar.floats(size_t(maxN_) * D_);
    Kr_ = ar.floats(size_t(maxN_) * kvd_);
    rope_ = ar.floats(size_t(maxN_) * hd_);  // [N][hd / 2] cos, [hd / 2] sin
    M_ = ar.floats(size_t(kBlock) * 2 * F_);
    U_ = ar.floats(size_t(kBlock) * F_);
    B_ = ar.floats(size_t(kBlock) * D_);
    S_ = ar.floats(size_t(kBlock) * headC_);
    Fr_ = ar.floats(size_t(kBlock) * c.n_fft);
    tw_.resize(size_t(pool.threads()));
    for (auto& p : tw_) p = ar.floats(fft_->work_floats() + size_t(2) * nbin_ + 64);
    score_.resize(size_t(pool.threads()));
    for (auto& p : score_) p = ar.floats(size_t(2 * c.window + 1) + 16);
    win_ = ar.floats(size_t(c.n_fft));
    const double two_pi = 6.283185307179586476925286766559;
    for (int i = 0; i < c.n_fft; ++i) win_[i] = float(0.5 - 0.5 * std::cos(two_pi * i / c.n_fft));  // periodic Hann
    const size_t ola = size_t(maxN_ - 1) * c.hop_length + c.n_fft;
    ola_ = ar.floats(ola);
    env_ = ar.floats(ola);
    // rotary table: angle = float(pos) * inv_freq (float32 product, as in the reference)
    for (int t = 0; t < maxN_; ++t) {
      float* r = rope_ + size_t(t) * hd_;
      for (int i = 0; i < hd_ / 2; ++i) {
        const float inv = float(1.0 / std::pow(c.rope_theta, double(2 * i) / hd_));
        const float ang = float(t) * inv;
        r[i] = float(std::cos(double(ang)));
        r[hd_ / 2 + i] = float(std::sin(double(ang)));
      }
    }
    ar.prefault();
    load_ms = now_ms() - t0;
  }

  int max_frames() const { return max_T_; }
  size_t arena_bytes() const { return ar_->bytes(); }

  // Latent frames on each side that can influence an output frame.
  int receptive_field() const {
    int n = 0;
    for (const Layer& L : layers_) n += L.attention ? cfg.window : cfg.kernel_size / 2;
    return (n + cfg.n_fft / cfg.hop_length + cfg.upsample - 1) / cfg.upsample;
  }

  // z: [T][latent_dim] row-major.  audio: [T * samples_per_frame()].
  void decode(const float* z, int T, float* audio) {
    if (T < 1) return;
    const int spf = cfg.samples_per_frame();
    if (T <= max_T_) {
      decode_pass(z, T, 0, T, audio);
      return;
    }
    const int ctx = receptive_field();
    const int body = std::max(1, max_T_ - 2 * ctx);
    for (int start = 0; start < T; start += body) {
      const int stop = std::min(T, start + body);
      const int left = std::max(0, start - ctx), right = std::min(T, stop + ctx);
      decode_pass(z + size_t(left) * cfg.latent_dim, right - left, start - left, stop - left,
                  audio + size_t(start) * spf);
    }
  }

  // Decodes the latent frames [0, T) and writes the samples of the frames [f0, f1) to `audio`.
  void decode_pass(const float* z, int T, int f0, int f1, float* audio) {
    if (T < 1 || T > max_T_ || f0 < 0 || f1 > T || f0 >= f1) throw std::runtime_error("lfm: bad frame range");
    ScopedDenormalsOff dn;
    const LfmConfig& c = cfg;
    const int N = T * c.upsample, D = D_;
    double t0 = now_ms(), t1;
    // in_proj on the T latent rows, then repeat
    run(in_proj_, z, c.latent_dim, H_, D, T);
    par_range(pool_, T, 64, [&](int a, int b) {
      for (int t = a; t < b; ++t)
        for (int u = 0; u < c.upsample; ++u)
          std::memcpy(X_ + (size_t(t) * c.upsample + u) * D, H_ + size_t(t) * D, sizeof(float) * size_t(D));
    });
    t1 = now_ms(), prof[0] += t1 - t0, t0 = t1;
    for (const Layer& L : layers_) {
      rms_rows(X_, H_, L.n_op, N, D);
      if (L.attention)
        attention(L, N);
      else
        short_conv(L, N);
      // X += post_norm(Y)
      par_range(pool_, N, 64, [&](int a, int b) {
        for (int t = a; t < b; ++t) add_normed(X_ + size_t(t) * D, Y_ + size_t(t) * D, L.n_post, D);
      });
      t1 = now_ms(), prof[L.attention ? 2 : 1] += t1 - t0, t0 = t1;
      for (int r0 = 0; r0 < N; r0 += kBlock) {
        const int R = std::min(kBlock, N - r0);
        float* x = X_ + size_t(r0) * D;
        rms_rows(x, B_, L.n_ffn, R, D);
        run(L.f13, B_, D, M_, 2 * F_, R);
        par_range(pool_, R, 8, [&](int a, int b) {
          for (int t = a; t < b; ++t) {
            const float* m = M_ + size_t(t) * 2 * F_;
            float* u = U_ + size_t(t) * F_;
            for (int i = 0; i < F_; i += 8) {
              const __m256 v = _mm256_load_ps(m + i);
              _mm256_store_ps(u + i, _mm256_mul_ps(_mm256_mul_ps(v, simd::sigmoid(v)), _mm256_load_ps(m + F_ + i)));
            }
          }
        });
        run(L.f2, U_, F_, B_, D, R);
        par_range(pool_, R, 64, [&](int a, int b) {
          for (int t = a; t < b; ++t) add_normed(x + size_t(t) * D, B_ + size_t(t) * D, L.n_postffn, D);
        });
      }
      t1 = now_ms(), prof[3] += t1 - t0, t0 = t1;
    }
    istft(N, f0 * c.upsample, f1 * c.upsample, audio);
  }

 private:
  static constexpr int kBlock = 128;  // rows per pass of the feed-forward and of the head

  struct Layer {
    bool attention = false;
    PackedConv a, b, f13, f2;  // conv: in_proj, out_proj.  attention: q | k | v | gate, o_proj
    float *dw = nullptr, *qn = nullptr, *kn = nullptr;
    float *n_op = nullptr, *n_post = nullptr, *n_ffn = nullptr, *n_postffn = nullptr;
  };

  static int64_t cfg_int(const pth::Checkpoint& ck, int dict, const char* key, int64_t def) {
    const int h = ck.get(dict, key);
    if (h < 0) return def;
    const pth::Obj& o = ck.at(h);
    if (o.kind == pth::Kind::Int || o.kind == pth::Kind::Bool) return o.i;
    if (o.kind == pth::Kind::Float) return int64_t(o.f);
    if (o.kind == pth::Kind::None) return def;
    throw std::runtime_error(std::string("lfm: bad config value: ") + key);
  }
  static double cfg_float(const pth::Checkpoint& ck, int dict, const char* key, double def) {
    const int h = ck.get(dict, key);
    if (h < 0) return def;
    const pth::Obj& o = ck.at(h);
    if (o.kind == pth::Kind::Float) return o.f;
    if (o.kind == pth::Kind::Int) return double(o.i);
    throw std::runtime_error(std::string("lfm: bad config value: ") + key);
  }

  void read_config(const pth::Checkpoint& ck, int decoder) {
    if (decoder < 0 || ck.at(decoder).kind != pth::Kind::Dict) throw std::runtime_error("lfm: no decoder entry");
    const int ty = ck.get(decoder, "type");
    if (ty < 0 || ck.at(ty).kind != pth::Kind::Str || ck.at(ty).s != "lfm")
      throw std::runtime_error("lfm: unsupported decoder type");
    const int cf = ck.get(decoder, "config");
    if (cf < 0 || ck.at(cf).kind != pth::Kind::Dict) throw std::runtime_error("lfm: no decoder config");
    LfmConfig c;
    c.latent_dim = int(cfg_int(ck, cf, "latent_dim", 32));
    c.dim = int(cfg_int(ck, cf, "dim", 256));
    c.ffn_dim = int(cfg_int(ck, cf, "ffn_dim", 0));
    if (c.ffn_dim <= 0) c.ffn_dim = int(c.dim * 4.5);
    c.num_layers = int(cfg_int(ck, cf, "num_layers", 8));
    c.num_heads = int(cfg_int(ck, cf, "num_heads", 8));
    c.num_kv_heads = int(cfg_int(ck, cf, "num_kv_heads", 2));
    c.window = int(cfg_int(ck, cf, "window", 30));
    c.kernel_size = int(cfg_int(ck, cf, "kernel_size", 7));
    c.upsample = int(cfg_int(ck, cf, "upsample", 3));
    c.n_fft = int(cfg_int(ck, cf, "n_fft", 1280));
    c.hop_length = int(cfg_int(ck, cf, "hop_length", 320));
    c.sample_rate = int(cfg_int(ck, cf, "sample_rate", 24000));
    c.rope_theta = cfg_float(ck, cf, "rope_theta", 1e6);
    c.max_log_magnitude = float(cfg_float(ck, cf, "max_log_magnitude", 8.0));
    c.output_gain = float(cfg_float(ck, cf, "output_gain", 1.0));
    const int al = ck.get(cf, "attention_layers");
    if (al < 0) {
      c.attention_layers = {2, 4, 6};
    } else {
      const pth::Obj& o = ck.at(al);
      if (o.kind != pth::Kind::List && o.kind != pth::Kind::Tuple) throw std::runtime_error("lfm: bad attention_layers");
      for (int h : o.items) {
        if (ck.at(h).kind != pth::Kind::Int) throw std::runtime_error("lfm: bad attention_layers");
        c.attention_layers.push_back(int(ck.at(h).i));
      }
    }
    if (c.dim < 16 || c.dim > 4096 || c.ffn_dim < 16 || c.ffn_dim > 65536 || c.num_layers < 1 || c.num_layers > 64 ||
        c.num_heads < 1 || c.num_kv_heads < 1 || c.window < 0 || c.window > 4096 || c.kernel_size < 1 ||
        c.kernel_size > 255 || c.upsample > 64 || c.n_fft < 16 || c.n_fft > 65536 || c.hop_length < 1 ||
        c.hop_length > c.n_fft || c.latent_dim > 4096 || c.sample_rate < 1 || c.dim % c.num_heads)
      throw std::runtime_error("lfm: configuration out of range");
    cfg = c;
  }

  PackedConv lin(const Weights& w, const std::string& weight, const std::string& bias, int oc, int ic) {
    const auto wt = w.get(weight, {oc, ic});
    std::vector<float> b;
    if (!bias.empty()) b = w.get(bias, {oc});
    return pack_linear(*ar_, pool_, wt.data(), bias.empty() ? nullptr : b.data(), oc, ic);
  }

  void run(const PackedConv& pc, const float* src, int src_C, float* dst, int dst_C, int T) {
    ConvIO io;
    io.src = src;
    io.src_C = src_C;
    io.dst = dst;
    io.dst_C = dst_C;
    io.T = T;
    conv_run(ex_, pc, io);
  }

  static IRN_INLINE float rms_scale(const float* x, int n, float eps) {
    return 1.f / std::sqrt(dot16(x, x, n) / float(n) + eps);
  }
  // dst = weight * src / sqrt(mean(src^2) + eps), row by row
  void rms_rows(const float* src, float* dst, const float* weight, int rows, int n) {
    par_range(pool_, rows, 64, [&](int a, int b) {
      for (int t = a; t < b; ++t) {
        const float* s = src + size_t(t) * n;
        float* d = dst + size_t(t) * n;
        const __m256 k = _mm256_set1_ps(rms_scale(s, n, kEps));
        for (int i = 0; i < n; i += 8)
          _mm256_storeu_ps(d + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(s + i), k), _mm256_loadu_ps(weight + i)));
      }
    });
  }
  // x += weight * y / sqrt(mean(y^2) + eps)
  static IRN_INLINE void add_normed(float* x, const float* y, const float* weight, int n) {
    const __m256 k = _mm256_set1_ps(rms_scale(y, n, kEps));
    for (int i = 0; i < n; i += 8)
      _mm256_storeu_ps(x + i, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(y + i), k), _mm256_loadu_ps(weight + i),
                                               _mm256_loadu_ps(x + i)));
  }

  // Y = out_proj(c * depthwise(b * h)), [b | c | h] = in_proj(H)
  void short_conv(const Layer& L, int N) {
    const int D = D_, K = cfg.kernel_size, half = K / 2, C3 = 3 * D;
    run(L.a, H_, D, A_, C3, N);
    // b * h -> H (the normed input is no longer needed)
    par_range(pool_, N, 64, [&](int a, int b) {
      for (int t = a; t < b; ++t) {
        const float* r = A_ + size_t(t) * C3;
        float* d = H_ + size_t(t) * D;
        for (int i = 0; i < D; i += 8)
          _mm256_storeu_ps(d + i, _mm256_mul_ps(_mm256_loadu_ps(r + i), _mm256_loadu_ps(r + 2 * D + i)));
      }
    });
    // depthwise (zero padding), times c -> Qr (used as a scratch of [N][D])
    par_range(pool_, N, 32, [&](int a, int b) {
      for (int t = a; t < b; ++t) {
        float* d = Qr_ + size_t(t) * D;
        const float* cg = A_ + size_t(t) * C3 + D;
        const int j0 = std::max(0, half - t), j1 = std::min(K, N - t + half);
        for (int i = 0; i < D; i += 8) {
          __m256 acc = _mm256_setzero_ps();
          for (int j = j0; j < j1; ++j)
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(L.dw + size_t(j) * D + i),
                                  _mm256_loadu_ps(H_ + size_t(t + j - half) * D + i), acc);
          _mm256_storeu_ps(d + i, _mm256_mul_ps(acc, _mm256_loadu_ps(cg + i)));
        }
      }
    });
    run(L.b, Qr_, D, Y_, D, N);
  }

  // Y = o_proj(gate * attention(q, k, v)) over the window [t - window, t + window]
  void attention(const Layer& L, int N) {
    const LfmConfig& c = cfg;
    const int D = D_, hd = hd_, half = hd / 2, nh = c.num_heads, nkv = c.num_kv_heads, groups = nh / nkv;
    const int W = c.window, AC = qkvg_;
    run(L.a, H_, D, A_, AC, N);
    // q, k: RMS norm per head, then the rotation of the position
    par_range(pool_, N, 32, [&](int a, int b) {
      for (int t = a; t < b; ++t) {
        const float* row = A_ + size_t(t) * AC;
        const float* rc = rope_ + size_t(t) * hd;
        const float* rs = rc + half;
        auto rot = [&](const float* src, const float* w, float* dst) {
          const float k = rms_scale(src, hd, kEps);
          for (int i = 0; i < half; ++i) {
            const float x1 = src[i] * k * w[i], x2 = src[half + i] * k * w[half + i];
            dst[i] = x1 * rc[i] - x2 * rs[i];
            dst[half + i] = x2 * rc[i] + x1 * rs[i];
          }
        };
        for (int h = 0; h < nh; ++h) rot(row + h * hd, L.qn, Qr_ + size_t(t) * D + h * hd);
        for (int h = 0; h < nkv; ++h) rot(row + D + h * hd, L.kn, Kr_ + size_t(t) * kvd_ + h * hd);
      }
    });
    const float scale = 1.f / std::sqrt(float(hd));
    pool_.parallel(std::min(N, pool_.threads() * 4), [&](int task, int tid) {
      const int ntask = std::min(N, pool_.threads() * 4);
      const int a = int(int64_t(N) * task / ntask), b = int(int64_t(N) * (task + 1) / ntask);
      float* sc = score_[size_t(tid)];
      for (int t = a; t < b; ++t) {
        const int s0 = std::max(0, t - W), s1 = std::min(N - 1, t + W), n = s1 - s0 + 1;
        const float* row = A_ + size_t(t) * AC;
        const float* gate = row + D + 2 * kvd_;
        float* out = H_ + size_t(t) * D;  // the normed input is no longer needed
        for (int h = 0; h < nh; ++h) {
          const int kv = h / groups;
          const float* q = Qr_ + size_t(t) * D + h * hd;
          float mx = -INFINITY;
          for (int s = 0; s < n; ++s) {
            sc[s] = dot16(q, Kr_ + size_t(s0 + s) * kvd_ + kv * hd, hd) * scale;
            mx = std::max(mx, sc[s]);
          }
          float sum = 0.f;
          for (int s = 0; s < n; ++s) {
            sc[s] = std::exp(sc[s] - mx);
            sum += sc[s];
          }
          const float g = 1.f / (1.f + std::exp(-gate[h]));
          const float k = g / sum;
          float* o = out + h * hd;
          for (int i = 0; i < hd; i += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int s = 0; s < n; ++s)
              acc = _mm256_fmadd_ps(_mm256_set1_ps(sc[s]),
                                    _mm256_loadu_ps(A_ + size_t(s0 + s) * AC + D + kvd_ + kv * hd + i), acc);
            _mm256_storeu_ps(o + i, _mm256_mul_ps(acc, _mm256_set1_ps(k)));
          }
        }
      }
    });
    run(L.b, H_, D, Y_, D, N);
  }

  // Head and inverse STFT of the N rows of X; the samples of the STFT frames [n0, n1) go to `audio`.
  void istft(int N, int n0, int n1, float* audio) {
    const LfmConfig& c = cfg;
    const int D = D_, nf = c.n_fft, hop = c.hop_length, nb = nbin_;
    const size_t size = size_t(N - 1) * hop + nf;
    double t0 = now_ms(), t1;
    std::memset(ola_, 0, sizeof(float) * size);
    std::memset(env_, 0, sizeof(float) * size);
    const float inv_n = 1.f / float(nf);
    const __m256 cap = _mm256_set1_ps(c.max_log_magnitude), hp = _mm256_set1_ps(1.57079632679489661923f);
    for (int r0 = 0; r0 < N; r0 += kBlock) {
      const int R = std::min(kBlock, N - r0);
      rms_rows(X_ + size_t(r0) * D, B_, norm_, R, D);
      run(head_, B_, D, S_, headC_, R);
      t1 = now_ms(), prof[4] += t1 - t0, t0 = t1;
      pool_.parallel(std::min(R, pool_.threads() * 2), [&](int task, int tid) {
        const int ntask = std::min(R, pool_.threads() * 2);
        const int a = int(int64_t(R) * task / ntask), b = int(int64_t(R) * (task + 1) / ntask);
        float* work = tw_[size_t(tid)];
        float* re = work + fft_->work_floats();
        float* im = re + nb + 8;
        for (int t = a; t < b; ++t) {
          const float* s = S_ + size_t(t) * headC_;  // [nb] log-magnitude, [nb] phase
          for (int i = 0; i < nb; i += 8) {
            float lm[8] = {}, ph[8] = {};
            const int m = std::min(8, nb - i);
            std::memcpy(lm, s + i, sizeof(float) * size_t(m));
            std::memcpy(ph, s + nb + i, sizeof(float) * size_t(m));
            const __m256 mag = simd::exp(_mm256_min_ps(_mm256_loadu_ps(lm), cap));
            const __m256 p = _mm256_loadu_ps(ph);
            float a8[8], b8[8];
            _mm256_storeu_ps(a8, _mm256_mul_ps(mag, simd::sin(_mm256_add_ps(p, hp))));
            _mm256_storeu_ps(b8, _mm256_mul_ps(mag, simd::sin(p)));
            std::memcpy(re + i, a8, sizeof(float) * size_t(m));
            std::memcpy(im + i, b8, sizeof(float) * size_t(m));
          }
          float* fr = Fr_ + size_t(t) * nf;
          fft_->run(re, im, fr, work);
          for (int i = 0; i < nf; i += 8)
            _mm256_storeu_ps(fr + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(fr + i), _mm256_set1_ps(inv_n)),
                                                   _mm256_loadu_ps(win_ + i)));
        }
      });
      for (int t = 0; t < R; ++t) {
        float* o = ola_ + size_t(r0 + t) * hop;
        float* e = env_ + size_t(r0 + t) * hop;
        const float* fr = Fr_ + size_t(t) * nf;
        for (int i = 0; i < nf; i += 8) {
          _mm256_storeu_ps(o + i, _mm256_add_ps(_mm256_loadu_ps(o + i), _mm256_loadu_ps(fr + i)));
          const __m256 w = _mm256_loadu_ps(win_ + i);
          _mm256_storeu_ps(e + i, _mm256_fmadd_ps(w, w, _mm256_loadu_ps(e + i)));
        }
      }
      t1 = now_ms(), prof[5] += t1 - t0, t0 = t1;
    }
    const size_t trim = size_t(nf - hop) / 2;
    const size_t first = size_t(n0) * hop, count = size_t(n1 - n0) * hop;
    for (size_t i = 0; i < count; ++i)
      audio[i] = ola_[trim + first + i] / env_[trim + first + i] * c.output_gain;
    prof[5] += now_ms() - t0;
  }

  static constexpr float kEps = 1e-5f;
  ThreadPool& pool_;
  int max_T_ = 0, maxN_ = 0, D_ = 0, F_ = 0, hd_ = 0, kvd_ = 0, qkvg_ = 0, nbin_ = 0, headC_ = 0;
  std::unique_ptr<Arena> ar_;
  std::unique_ptr<InverseRfft> fft_;
  Exec ex_;
  std::vector<float*> scratch_, tw_, score_;
  PackedConv in_proj_, head_;
  std::vector<Layer> layers_;
  float *norm_ = nullptr, *win_ = nullptr, *rope_ = nullptr;
  float *X_ = nullptr, *H_ = nullptr, *A_ = nullptr, *Y_ = nullptr, *Qr_ = nullptr, *Kr_ = nullptr;
  float *M_ = nullptr, *U_ = nullptr, *B_ = nullptr, *S_ = nullptr, *Fr_ = nullptr, *ola_ = nullptr, *env_ = nullptr;
};

}  // namespace irn
