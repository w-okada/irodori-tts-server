// irodori: reference audio -> latent frames -> speaker condition (mirrors the default path of
// the Irodori-TTS runtime).
//
//   PCM (any rate, any channel count)
//     -> cut at max_ref_seconds (at the original rate) -> mono (channel mean)
//     -> sinc resampling to the codec rate (torchaudio's default: Hann window, width 6, rolloff 0.99)
//     -> loudness -16 LUFS (BS.1770-4 as audiotools measures it), then peak <= 1
//     -> reflect padding to a multiple of the hop -> DACVAE encoder -> mean of the VAE (no noise)
//     -> at most max_reference_frames frames                                   [the "voice latent"]
//   voice latent -> LatentEncoder (speaker_encoder) -> RMSNorm -> mean token in front [the speaker condition]
//
// The matrix products run on the engine's own kernels (conv.hpp) and threads; nothing depends on an
// external BLAS.  Nothing here is on the real-time path, so buffers are allocated per call.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <vector>
#include "../lfm.hpp"
#include "../conv.hpp"
#include "../core.hpp"
#include "../nn.hpp"
#include "../pth.hpp"
#include "common.hpp"
#include "safetensors.hpp"

namespace irn::tts {

inline constexpr double kPi = 3.14159265358979323846;

// ----------------------------------------------------------------------------------------------- resampling

// torchaudio.functional.resample with its defaults; the kernel is computed in float32 in the same order.
inline std::vector<float> resample(const std::vector<float>& wave, int orig_freq, int new_freq, irn::ThreadPool& pool) {
  if (orig_freq == new_freq) return wave;
  const int g = std::gcd(orig_freq, new_freq);
  const int orig = orig_freq / g, fresh = new_freq / g;
  const int lowpass = 6;
  const double base_freq = double(orig < fresh ? orig : fresh) * 0.99;
  const int width = int(std::ceil(double(lowpass) * double(orig) / base_freq));
  const int taps = 2 * width + orig;
  // kernel_t[k][p]: tap k of output phase p
  std::vector<float> kernel_t(size_t(taps) * size_t(fresh));
  const float base = float(base_freq), pi = float(kPi), scale = float(base_freq / double(orig));
  for (int p = 0; p < fresh; ++p)
    for (int k = 0; k < taps; ++k) {
      float t = float(-p) / float(fresh) + float(k - width) / float(orig);
      t *= base;
      t = t < float(-lowpass) ? float(-lowpass) : t > float(lowpass) ? float(lowpass) : t;
      const float c = std::cos(t * pi / float(lowpass) / 2.0f);
      const float window = c * c;
      t *= pi;
      const float sinc = t == 0.0f ? 1.0f : std::sin(t) / t;
      kernel_t[size_t(k) * size_t(fresh) + size_t(p)] = sinc * (window * scale);
    }
  const size_t length = wave.size();
  std::vector<float> padded(length + size_t(taps), 0.0f);
  std::copy(wave.begin(), wave.end(), padded.begin() + width);
  const size_t rows = length / size_t(orig) + 1;
  std::vector<float> out(rows * size_t(fresh), 0.0f);
  // out[i * fresh + p] = sum_k kernel[p][k] * padded[i * orig + k]
  irn::par_range(pool, int(rows), 256, [&](int lo, int hi) {
    for (int i = lo; i < hi; ++i) {
      float* o = out.data() + size_t(i) * size_t(fresh);
      const float* x = padded.data() + size_t(i) * size_t(orig);
      for (int k = 0; k < taps; ++k) {
        const float v = x[k];
        const float* kt = kernel_t.data() + size_t(k) * size_t(fresh);
        for (int p = 0; p < fresh; ++p) o[p] += kt[p] * v;
      }
    }
  });
  // torchaudio rounds the target length up after converting it to float32
  const size_t target = size_t(std::ceil(double(float(double(fresh) * double(length) / double(orig)))));
  out.resize(target < out.size() ? target : out.size());
  return out;
}

// ------------------------------------------------------------------------------------------------- loudness

// Integrated loudness as audiotools' AudioSignal.loudness computes it (K-weighting with float32-rounded
// coefficients, 400 ms blocks with 75 % overlap, absolute and relative gates), in double precision.
class LoudnessMeter {
 public:
  explicit LoudnessMeter(int rate) : rate_(rate) {
    stage(0, 4.0, 1.0 / std::sqrt(2.0), 1500.0, true);
    stage(1, 0.0, 0.5, 38.0, false);
  }

  double lufs(const std::vector<float>& wave) const {
    const double rate = double(rate_);
    std::vector<double> data(wave.begin(), wave.end());
    if (double(data.size()) / rate < 0.5)  // too short: extended with silence to 0.5 s
      data.resize(data.size() + size_t(int((0.5 - double(data.size()) / rate) * rate)), 0.0);
    for (int s = 0; s < 2; ++s) {
      const double b0 = b_[s][0], b1 = b_[s][1], b2 = b_[s][2], a1 = a_[s][1], a2 = a_[s][2];
      double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
      for (double& v : data) {
        const double x0 = v;
        const double y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
        v = y0;
      }
    }
    const size_t kernel = size_t(int(0.4 * rate)), stride = size_t(int(0.4 * rate * 0.25));
    const size_t length = data.size();
    const size_t span = (length > kernel ? length : kernel) - kernel;
    const size_t blocks = (span + stride - 1) / stride + 1;
    data.resize((blocks - 1) * stride + kernel, 0.0);
    std::vector<double> z(blocks);
    for (size_t b = 0; b < blocks; ++b) {
      double e = 0;
      const double* p = data.data() + b * stride;
      for (size_t i = 0; i < kernel; ++i) e += p[i] * p[i];
      z[b] = e / (0.4 * rate);
    }
    std::vector<double> loud(blocks);
    double sum = 0;
    size_t count = 0;
    for (size_t b = 0; b < blocks; ++b) {
      loud[b] = -0.691 + 10.0 * std::log10(z[b]);
      if (loud[b] > -70.0) {  // absolute gate
        sum += z[b];
        ++count;
      }
    }
    double mean = 0;
    if (count) {
      const double relative = -0.691 + 10.0 * std::log10(sum / double(count)) - 10.0;
      sum = 0;
      count = 0;
      for (size_t b = 0; b < blocks; ++b)
        if (loud[b] > -70.0 && loud[b] > relative) {  // relative gate
          sum += z[b];
          ++count;
        }
      if (count) mean = sum / double(count);
    }
    if (std::isnan(mean)) mean = 0;
    const double fmax = double(std::numeric_limits<float>::max());
    if (mean > fmax) mean = fmax;
    const double value = double(float(-0.691 + 10.0 * std::log10(mean)));
    return value > -70.0 ? value : -70.0;
  }

 private:
  // pyloudnorm's K-weighting stage; audiotools rounds the coefficients to float32
  void stage(int s, double gain_db, double q, double fc, bool shelf) {
    const double a_lin = std::pow(10.0, gain_db / 40.0);
    const double w0 = 2.0 * kPi * (fc / double(rate_));
    const double alpha = std::sin(w0) / (2.0 * q), c = std::cos(w0);
    double b0, b1, b2, a0, a1, a2;
    if (shelf) {
      const double root = 2 * std::sqrt(a_lin) * alpha;
      b0 = a_lin * ((a_lin + 1) + (a_lin - 1) * c + root);
      b1 = -2 * a_lin * ((a_lin - 1) + (a_lin + 1) * c);
      b2 = a_lin * ((a_lin + 1) + (a_lin - 1) * c - root);
      a0 = (a_lin + 1) - (a_lin - 1) * c + root;
      a1 = 2 * ((a_lin - 1) - (a_lin + 1) * c);
      a2 = (a_lin + 1) - (a_lin - 1) * c - root;
    } else {
      b0 = (1 + c) / 2;
      b1 = -(1 + c);
      b2 = (1 + c) / 2;
      a0 = 1 + alpha;
      a1 = -2 * c;
      a2 = 1 - alpha;
    }
    const double b[3] = {double(float(b0 / a0)), double(float(b1 / a0)), double(float(b2 / a0))};
    const double a[3] = {double(float(a0 / a0)), double(float(a1 / a0)), double(float(a2 / a0))};
    for (int i = 0; i < 3; ++i) {
      b_[s][i] = b[i] / a[0];
      a_[s][i] = a[i] / a[0];
    }
  }
  int rate_;
  double b_[2][3], a_[2][3];
};

// audiotools' normalize(target_db) followed by ensure_max_of_audio(), in float32.
inline void normalize_loudness(std::vector<float>& wave, const LoudnessMeter& meter, float target_db) {
  const float gain = std::exp((target_db - float(meter.lufs(wave))) * float(std::log(10.0) / 20.0));
  float peak = 0;
  for (float& v : wave) {
    v *= gain;
    const float a = std::fabs(v);
    if (a > peak) peak = a;
  }
  if (peak > 1.0f) {
    const float inv = 1.0f / peak;
    for (float& v : wave) v *= inv;
  }
}

// ------------------------------------------------------------------------------------------ DACVAE encoder

// Encoder of the DACVAE and the mean of its VAE: waveform at the codec rate -> latent frames.
//   Conv(1 -> C, k 7) -> 4 x { 3 x ResidualUnit(dilation 1, 3, 9), Snake, Conv(k 2s, stride s) }
//   -> Snake -> Conv(k 3) -> quantizer.in_proj (1x1; the first half of its outputs is the mean)
// Long audio is processed in pieces with a margin of the receptive field on both sides, so the memory in
// use does not grow with the length and the result equals the single pass up to rounding.
class DacvaeEncoder {
 public:
  int sample_rate = 0, hop = 1, latent_dim = 0;
  int margin_frames = 0, chunk_frames = 64;

  DacvaeEncoder(const irn::pth::Checkpoint& ck, Threads& th) : th_(th), ar_(size_t(1) << 30, false) {
    irn::Weights w{&ck, state_dict_of(ck)};
    if (w.dict < 0) throw std::runtime_error("the codec file has no state_dict");
    ex_.pool = &th.pool;
    ex_.scratch = th.scratch.data();
    sample_rate = codec_sample_rate(ck);
    first_ = conv(w, "encoder.block.0", 1, 1);
    int index = 1;
    for (;; ++index) {
      const std::string base = "encoder.block." + std::to_string(index) + ".block";
      if (!w.has(base + ".0.block.0.alpha")) break;
      Stage st;
      static const int dil[3] = {1, 3, 9};
      for (int u = 0; u < 3; ++u) {
        const std::string ub = base + "." + std::to_string(u) + ".block";
        Unit& unit = st.units[u];
        snake(w, ub + ".0.alpha", unit.a0, unit.ia0, unit.ch);
        unit.conv_a = conv(w, ub + ".1", 1, dil[u]);
        int ch_b = 0;
        snake(w, ub + ".2.alpha", unit.a1, unit.ia1, ch_b);
        unit.conv_b = conv(w, ub + ".3", 1, 1);
        if (unit.conv_a.k != 7 || unit.conv_b.k != 1 || unit.conv_a.ic != unit.ch || ch_b != unit.ch)
          throw std::runtime_error("codec encoder: unexpected residual unit");
      }
      int ch = 0;
      snake(w, base + ".3.alpha", st.a, st.ia, ch);
      const int k = int(conv_shape(w, base + ".4")[2]);
      st.down = conv(w, base + ".4", k / 2, 1);
      if (k != 2 * st.down.stride) throw std::runtime_error("codec encoder: the downsampling kernel is not 2 * stride");
      stages_.push_back(st);
    }
    if (stages_.empty()) throw std::runtime_error("codec encoder: no stages");
    int ch = 0;
    snake(w, "encoder.block." + std::to_string(index) + ".alpha", last_a_, last_ia_, ch);
    last_ = conv(w, "encoder.block." + std::to_string(index + 1), 1, 1);
    const auto full = conv_shape(w, "quantizer.in_proj");
    latent_dim = int(full[0]) / 2;
    mean_ = conv(w, "quantizer.in_proj", 1, 1, latent_dim);
    hop = 1;
    for (const Stage& st : stages_) hop *= st.down.stride;
    // samples one frame sees on each side (upper bound)
    int rate = 1, field = first_.pad;
    for (const Stage& st : stages_) {
      int pads = 0;
      for (const Unit& u : st.units) pads += u.conv_a.pad;
      field += rate * pads;
      rate *= st.down.stride;
      field += rate * 3 / 2;
    }
    field += rate * last_.pad;
    margin_frames = (field + hop - 1) / hop + 1;
    ar_.prefault();
  }

  // A stable fingerprint of the tensors the encoder reads (names, shapes and bytes): two codec files with the
  // same value give the same latent for the same audio.
  static uint64_t fingerprint(const irn::pth::Checkpoint& ck) {
    const int dict = state_dict_of(ck);
    if (dict < 0) throw std::runtime_error("the codec file has no state_dict");
    const irn::pth::Obj& d = ck.at(dict);
    uint64_t h = 0x9E3779B97F4A7C15ull;
    auto mix = [&h](const uint8_t* p, size_t n) {
      size_t i = 0;
      for (; i + 8 <= n; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        h = (h ^ v) * 0x100000001B3ull;
        h ^= h >> 29;
      }
      uint64_t tail = 0;
      for (int s = 0; i < n; ++i, s += 8) tail |= uint64_t(p[i]) << s;
      h = (h ^ tail ^ (uint64_t(n) << 56)) * 0x100000001B3ull;
      h ^= h >> 32;
    };
    for (size_t k = 0; k + 1 < d.items.size(); k += 2) {
      const irn::pth::Obj& key = ck.at(d.items[k]);
      const irn::pth::Obj& val = ck.at(d.items[k + 1]);
      if (key.kind != irn::pth::Kind::Str || val.kind != irn::pth::Kind::Tensor) continue;
      if (key.s.compare(0, 8, "encoder.") != 0 && key.s.compare(0, 18, "quantizer.in_proj.") != 0) continue;
      mix(reinterpret_cast<const uint8_t*>(key.s.data()), key.s.size());
      for (int64_t s : val.tensor.shape) mix(reinterpret_cast<const uint8_t*>(&s), sizeof(s));
      mix(val.tensor.data, val.tensor.numel * irn::pth::dtype_size(val.tensor.dtype));
    }
    return h;
  }

  // The dict with the encoder's tensors: "state_dict" of a DACVAE weights file, "encoder" / "state_dict" of a
  // fast-decoder file (the same DACVAE encoder next to another decoder, see lfm.hpp).  -1 if absent.
  static int state_dict_of(const irn::pth::Checkpoint& ck) {
    using irn::pth::Kind;
    if (ck.root < 0 || ck.at(ck.root).kind != Kind::Dict) return -1;
    if (!irn::is_fast_decoder_file(ck)) return ck.get(ck.root, "state_dict");
    const int enc = ck.get(ck.root, "encoder");
    return enc >= 0 && ck.at(enc).kind == Kind::Dict ? ck.get(enc, "state_dict") : -1;
  }

  static int codec_sample_rate(const irn::pth::Checkpoint& ck) {
    using irn::pth::Kind;
    const int md = ck.get(ck.root, irn::is_fast_decoder_file(ck) ? "encoder" : "metadata");
    if (md >= 0 && ck.at(md).kind == Kind::Dict) {
      const int kw = ck.get(md, "kwargs");
      if (kw >= 0 && ck.at(kw).kind == Kind::Dict) {
        const int h = ck.get(kw, "sample_rate");
        if (h >= 0 && ck.at(h).kind == Kind::Int) return int(ck.at(h).i);
      }
    }
    return 44100;
  }

  // wave: mono at sample_rate -> [frames][latent_dim], frames = ceil(samples / hop)
  std::vector<float> encode(std::vector<float> wave, int& frames) {
    irn::ScopedDenormalsOff dn;
    if (wave.empty()) {
      frames = 0;
      return {};
    }
    if (const size_t rem = wave.size() % size_t(hop)) {  // reflect padding to a multiple of the hop
      const size_t n = wave.size(), pad = size_t(hop) - rem;
      wave.resize(n + pad);
      const size_t period = n > 1 ? 2 * (n - 1) : 1;
      for (size_t i = 0; i < pad; ++i) {
        const size_t r = n > 1 ? (n + i) % period : 0;
        wave[n + i] = wave[r < n ? r : period - r];
      }
    }
    frames = int(wave.size() / size_t(hop));
    std::vector<float> out(size_t(frames) * size_t(latent_dim));
    const int chunk = chunk_frames, margin = margin_frames;
    const int most = frames <= chunk + 2 * margin ? frames : chunk + 2 * margin;
    Work wk(*this, most);
    if (frames <= chunk + 2 * margin) {
      run(wk, wave.data(), frames, out.data(), 0, frames);
      return out;
    }
    for (int begin = 0; begin < frames; begin += chunk) {
      const int end = begin + chunk < frames ? begin + chunk : frames;
      const int lo = begin - margin > 0 ? begin - margin : 0, hi = end + margin < frames ? end + margin : frames;
      run(wk, wave.data() + size_t(lo) * size_t(hop), hi - lo, out.data() + size_t(begin) * size_t(latent_dim), begin - lo,
          end - begin);
    }
    return out;
  }

 private:
  struct Conv {
    irn::PackedConv pc;
    int oc = 0, ic = 0, k = 0, stride = 1, pad = 0;
  };
  struct Unit {
    const float *a0 = nullptr, *ia0 = nullptr, *a1 = nullptr, *ia1 = nullptr;
    Conv conv_a, conv_b;
    int ch = 0;
  };
  struct Stage {
    Unit units[3];
    const float *a = nullptr, *ia = nullptr;
    Conv down;
  };
  static constexpr int kMargin = 32;  // zero rows kept before and after every activation buffer (>= any padding)

  // Activation buffers of one piece.  X / A / B per sampling rate; all rows 64-byte aligned.
  struct Work {
    irn::Arena ar;
    std::vector<float*> x, a, b;  // [level] row 0 of [rows][channels]
    float* wave = nullptr;
    float* tail = nullptr;  // [frames][last channels]
    float* mean = nullptr;  // [frames][latent_dim rounded up to 16]
    Work(const DacvaeEncoder& e, int frames) : ar(bytes(e, frames), false) {
      size_t rows = size_t(frames) * size_t(e.hop);
      wave = ar.floats(rows + 2 * kMargin) + size_t(kMargin);  // one channel
      int ch = e.first_.oc;
      for (const Stage& st : e.stages_) {
        x.push_back(buffer(rows, ch));
        a.push_back(buffer(rows, ch));
        b.push_back(buffer(rows, ch));
        rows /= size_t(st.down.stride);
        ch = st.down.oc;
      }
      x.push_back(buffer(rows, ch));
      a.push_back(buffer(rows, ch));
      tail = buffer(rows, e.last_.oc);
      mean = buffer(rows, e.mean_.pc.oc);
    }
    float* buffer(size_t rows, int ch) { return ar.floats((rows + 2 * kMargin) * size_t(ch)) + size_t(kMargin) * size_t(ch); }
    static size_t bytes(const DacvaeEncoder& e, int frames) {
      size_t rows = size_t(frames) * size_t(e.hop), total = (rows + 2 * kMargin) * sizeof(float) + 128;
      int ch = e.first_.oc;
      auto one = [](size_t r, int c) { return ((r + 2 * kMargin) * size_t(c) * sizeof(float) + 127) & ~size_t(63); };
      for (const Stage& st : e.stages_) {
        total += 3 * one(rows, ch);
        rows /= size_t(st.down.stride);
        ch = st.down.oc;
      }
      total += 2 * one(rows, ch) + one(rows, e.last_.oc) + one(rows, e.mean_.pc.oc);
      return total + (size_t(1) << 16);
    }
  };

  static std::vector<int64_t> conv_shape(const irn::Weights& w, const std::string& p) {
    for (const char* name : {".weight_v", ".parametrizations.weight.original1", ".weight"})
      if (w.has(p + name)) return w.tensor(p + name).shape;
    throw std::runtime_error("codec encoder: no weight for " + p);
  }
  // Conv1d weight [oc][ic][k] with weight normalization folded in (computed in double).
  static std::vector<float> conv_weight(const irn::Weights& w, const std::string& p) {
    if (w.has(p + ".weight")) return w.get(p + ".weight");
    const bool old = w.has(p + ".weight_v");
    std::vector<float> v = w.get(p + (old ? ".weight_v" : ".parametrizations.weight.original1"));
    const std::vector<float> g = w.get(p + (old ? ".weight_g" : ".parametrizations.weight.original0"));
    const size_t oc = g.size(), n = oc ? v.size() / oc : 0;
    for (size_t o = 0; o < oc; ++o) {
      double s = 0;
      for (size_t i = 0; i < n; ++i) s += double(v[o * n + i]) * double(v[o * n + i]);
      const double f = double(g[o]) / std::sqrt(s);
      for (size_t i = 0; i < n; ++i) v[o * n + i] = float(double(v[o * n + i]) * f);
    }
    return v;
  }
  // keep > 0: only the first `keep` output channels
  Conv conv(const irn::Weights& w, const std::string& p, int stride, int dilation, int keep = 0) {
    const std::vector<int64_t> shape = conv_shape(w, p);
    if (shape.size() != 3) throw std::runtime_error("codec encoder: bad weight shape of " + p);
    const std::vector<float> wt = conv_weight(w, p), bias = w.get(p + ".bias", {shape[0]});
    Conv c;
    c.oc = keep > 0 ? keep : int(shape[0]);
    c.ic = int(shape[1]);
    c.k = int(shape[2]);
    c.stride = stride;
    c.pad = (c.k - stride) * dilation / 2;
    if (c.oc % 16 != 0 || c.pad > kMargin) throw std::runtime_error("codec encoder: unsupported layer " + p);
    c.pc = irn::pack_conv(ar_, wt.data(), bias.data(), nullptr, c.oc, c.ic, c.k, stride, dilation, c.pad, false);
    return c;
  }
  void snake(const irn::Weights& w, const std::string& name, const float*& a, const float*& ia, int& ch) {
    const std::vector<float> al = w.get(name);
    std::vector<float> inv(al.size());
    for (size_t i = 0; i < al.size(); ++i) inv[i] = 1.0f / (al[i] + 1e-9f);
    ch = int(al.size());
    if (ch % 16 != 0) throw std::runtime_error("codec encoder: channel count is not a multiple of 16");
    a = irn::arena_copy(ar_, al);
    ia = irn::arena_copy(ar_, inv);
  }

  // The margins of a buffer hold zeros while a convolution reads it (a shorter piece leaves old rows behind).
  static void clear_margins(float* p, size_t rows, int ch) {
    std::memset(p - ptrdiff_t(kMargin) * ch, 0, sizeof(float) * size_t(kMargin) * size_t(ch));
    std::memset(p + rows * size_t(ch), 0, sizeof(float) * size_t(kMargin) * size_t(ch));
  }
  void run_conv(const Conv& c, const float* src, int src_c, float* dst, int rows_out, const float* add = nullptr,
                const float* sn_a = nullptr, const float* sn_ia = nullptr) {
    irn::ConvIO io;
    io.src = src;
    io.src_C = src_c;
    io.dst = dst;
    io.dst_C = c.pc.oc;
    io.T = rows_out;
    io.add = add;
    if (sn_a) {
      io.post = irn::Post::Snake;
      io.sn_a = sn_a;
      io.sn_ia = sn_ia;
    }
    irn::conv_run(ex_, c.pc, io);
  }
  // dst = src + ia * sin(a * src)^2
  void run_snake(float* dst, const float* src, size_t rows, int ch, const float* a, const float* ia) {
    irn::par_range(th_.pool, int(rows), 64, [&](int lo, int hi) {
      for (int t = lo; t < hi; ++t) {
        const float* s = src + ptrdiff_t(t) * ch;
        float* d = dst + ptrdiff_t(t) * ch;
        for (int c = 0; c < ch; c += 8) {
          const __m256 x = _mm256_load_ps(s + c);
          const __m256 sn = irn::simd::sin(_mm256_mul_ps(x, _mm256_load_ps(a + c)));
          _mm256_store_ps(d + c, _mm256_add_ps(_mm256_mul_ps(_mm256_load_ps(ia + c), _mm256_mul_ps(sn, sn)), x));
        }
      }
    });
  }

  // wave: frames * hop samples -> rows [first, first + count) of the latent into out.
  void run(Work& wk, const float* wave, int frames, float* out, int first, int count) {
    size_t rows = size_t(frames) * size_t(hop);
    std::memcpy(wk.wave, wave, sizeof(float) * rows);
    clear_margins(wk.wave, rows, 1);
    run_conv(first_, wk.wave, 1, wk.x[0], int(rows));
    int ch = first_.oc;
    for (size_t s = 0; s < stages_.size(); ++s) {
      const Stage& st = stages_[s];
      float *x = wk.x[s], *a = wk.a[s], *b = wk.b[s];
      for (const Unit& u : st.units) {  // x += conv1(snake(conv7(snake(x))))
        run_snake(a, x, rows, ch, u.a0, u.ia0);
        clear_margins(a, rows, ch);
        run_conv(u.conv_a, a, ch, b, int(rows), nullptr, u.a1, u.ia1);
        run_conv(u.conv_b, b, ch, x, int(rows), x);
      }
      run_snake(a, x, rows, ch, st.a, st.ia);
      clear_margins(a, rows, ch);
      rows /= size_t(st.down.stride);
      run_conv(st.down, a, ch, wk.x[s + 1], int(rows));
      ch = st.down.oc;
    }
    const size_t top = stages_.size();
    run_snake(wk.a[top], wk.x[top], rows, ch, last_a_, last_ia_);
    clear_margins(wk.a[top], rows, ch);
    run_conv(last_, wk.a[top], ch, wk.tail, int(rows));
    run_conv(mean_, wk.tail, last_.oc, wk.mean, int(rows));
    for (int t = 0; t < count; ++t)
      std::memcpy(out + size_t(t) * size_t(latent_dim), wk.mean + size_t(first + t) * size_t(mean_.pc.oc),
                  sizeof(float) * size_t(latent_dim));
  }

  Threads& th_;
  irn::Arena ar_;
  irn::Exec ex_;
  Conv first_, last_, mean_;
  std::vector<Stage> stages_;
  const float *last_a_ = nullptr, *last_ia_ = nullptr;
};

// ------------------------------------------------------------------------- latent encoder (speaker)

// Irodori's LatentEncoder followed by its RMSNorm, for one row whose tokens are all valid.
//   x = in_proj(patches) / 6
//   L x { q, k, v, g = W RMSNorm(x); RMSNorm + RoPE on q, k per head; x += Wo (softmax(q k^T / sqrt(hd)) v * sigmoid(g))
//         x += W2 (silu(W1 h) * W3 h), h = RMSNorm(x) }
//   out = RMSNorm(x)
class LatentEncoder {
 public:
  int dim = 0, heads = 0, head_dim = 0, patch = 1, latent_dim = 0, hidden = 0;

  LatentEncoder(const SafeTensors& w, Threads& th, const std::string& name, const std::string& norm, int heads_, int patch_,
                float eps)
      : heads(heads_), patch(patch_), th_(th), eps_(eps) {
    const DitTensor in_w = w.f32(name + ".in_proj.weight"), in_b = w.f32(name + ".in_proj.bias");
    in_ = Dense(th, in_w, &in_b);
    dim = in_.out_dim;
    latent_dim = in_.in_dim / patch;
    if (heads < 1 || dim % heads != 0 || (dim / heads) % 2 != 0 || latent_dim * patch != in_.in_dim)
      throw std::runtime_error(name + ": unexpected dimensions");
    head_dim = dim / heads;
    out_norm_ = w.floats(norm + ".weight");
    for (int i = 0;; ++i) {
      const std::string base = name + ".blocks." + std::to_string(i);
      if (!w.has(base + ".attention.wq.weight")) break;
      Block b;
      b.attention_norm = w.floats(base + ".attention_norm.weight");
      b.qkvg = stacked_dense(th, {w.f32(base + ".attention.wq.weight"), w.f32(base + ".attention.wk.weight"),
                                  w.f32(base + ".attention.wv.weight"), w.f32(base + ".attention.gate.weight")});
      b.q_norm = w.floats(base + ".attention.q_norm.weight");
      b.k_norm = w.floats(base + ".attention.k_norm.weight");
      b.wo = Dense(th, w.f32(base + ".attention.wo.weight"));
      b.mlp_norm = w.floats(base + ".mlp_norm.weight");
      b.w13 = stacked_dense(th, {w.f32(base + ".mlp.w1.weight"), w.f32(base + ".mlp.w3.weight")});
      b.w2 = Dense(th, w.f32(base + ".mlp.w2.weight"));
      if (b.qkvg.out_dim != 4 * dim || int(b.q_norm.size()) != dim || int(b.k_norm.size()) != dim || b.w13.out_dim % 2 ||
          b.w2.in_dim != b.w13.out_dim / 2)
        throw std::runtime_error(base + ": unexpected dimensions");
      hidden = b.w2.in_dim;
      blocks_.push_back(std::move(b));
    }
    if (blocks_.empty()) throw std::runtime_error(name + ": no blocks");
  }

  // latent: [frames][latent_dim] -> [ceil(frames / patch)][dim]; tokens receives the row count.
  std::vector<float> encode(const float* latent, int frames, int& tokens) {
    irn::ScopedDenormalsOff dn;
    tokens = (frames + patch - 1) / patch;
    const int T = tokens, hd = head_dim, half = hd / 2;
    std::vector<float> patches(size_t(T) * size_t(in_.in_dim), 0.0f);  // the last patch is zero padded
    std::memcpy(patches.data(), latent, sizeof(float) * size_t(frames) * size_t(latent_dim));
    std::vector<float> x = in_(patches, T);
    for (float& v : x) v /= 6.0f;
    // RoPE factors of precompute_freqs_cis (float32)
    std::vector<float> rot_cos(size_t(T) * size_t(half)), rot_sin(rot_cos.size());
    for (int i = 0; i < half; ++i) {
      const float freq = 1.0f / std::pow(10000.0f, float(2 * i) / float(hd));
      for (int t = 0; t < T; ++t) {
        const float angle = float(t) * freq;
        rot_cos[size_t(t) * size_t(half) + size_t(i)] = std::cos(angle);
        rot_sin[size_t(t) * size_t(half) + size_t(i)] = std::sin(angle);
      }
    }
    const float scale = float(1.0 / std::sqrt(double(hd)));
    std::vector<float> normed(x.size()), h(size_t(T) * size_t(4 * dim)), mixed(x.size()), update(x.size());
    std::vector<float> h2(size_t(T) * size_t(2 * hidden)), gated(size_t(T) * size_t(hidden));
    for (const Block& b : blocks_) {
      rms_norm(x.data(), normed.data(), T, dim, b.attention_norm.data());
      b.qkvg.run(normed.data(), T, h.data());
      th_.pool.parallel(heads, [&](int head, int) {
        // q[t][d], kt[d][t] (transposed so that the products below are plain vector updates), scores[t][t]
        std::vector<float> q(size_t(T) * size_t(hd)), kt(q.size()), scores(size_t(T) * size_t(T)), row(static_cast<size_t>(hd));
        const float* qn = b.q_norm.data() + size_t(head) * size_t(hd);
        const float* kn = b.k_norm.data() + size_t(head) * size_t(hd);
        for (int t = 0; t < T; ++t) {
          const float* base = h.data() + size_t(t) * size_t(4 * dim) + size_t(head) * size_t(hd);
          const float* c = rot_cos.data() + size_t(t) * size_t(half);
          const float* s = rot_sin.data() + size_t(t) * size_t(half);
          rms_norm(base, row.data(), 1, hd, qn);
          float* qr = q.data() + size_t(t) * size_t(hd);
          for (int i = 0; i < half; ++i) {
            const float a0 = row[size_t(2 * i)], a1 = row[size_t(2 * i + 1)];
            qr[2 * i] = a0 * c[i] - a1 * s[i];
            qr[2 * i + 1] = a0 * s[i] + a1 * c[i];
          }
          rms_norm(base + dim, row.data(), 1, hd, kn);
          for (int i = 0; i < half; ++i) {
            const float a0 = row[size_t(2 * i)], a1 = row[size_t(2 * i + 1)];
            kt[size_t(2 * i) * size_t(T) + size_t(t)] = a0 * c[i] - a1 * s[i];
            kt[size_t(2 * i + 1) * size_t(T) + size_t(t)] = a0 * s[i] + a1 * c[i];
          }
        }
        for (int t = 0; t < T; ++t) {
          float* sc = scores.data() + size_t(t) * size_t(T);
          const float* qr = q.data() + size_t(t) * size_t(hd);
          for (int j = 0; j < T; ++j) sc[j] = 0;
          for (int d = 0; d < hd; ++d) {
            const float qv = qr[d];
            const float* kr = kt.data() + size_t(d) * size_t(T);
            for (int j = 0; j < T; ++j) sc[j] += qv * kr[j];
          }
          float mx = -std::numeric_limits<float>::infinity();
          for (int j = 0; j < T; ++j) {
            sc[j] *= scale;
            if (sc[j] > mx) mx = sc[j];
          }
          float sum = 0;
          for (int j = 0; j < T; ++j) {
            sc[j] = std::exp(sc[j] - mx);
            sum += sc[j];
          }
          float* y = row.data();
          for (int d = 0; d < hd; ++d) y[d] = 0;
          for (int j = 0; j < T; ++j) {
            const float p = sc[j] / sum;
            const float* v = h.data() + size_t(j) * size_t(4 * dim) + size_t(2 * dim) + size_t(head) * size_t(hd);
            for (int d = 0; d < hd; ++d) y[d] += p * v[d];
          }
          const float* g = h.data() + size_t(t) * size_t(4 * dim) + size_t(3 * dim) + size_t(head) * size_t(hd);
          float* m = mixed.data() + size_t(t) * size_t(dim) + size_t(head) * size_t(hd);
          for (int d = 0; d < hd; ++d) m[d] = y[d] * (1.0f / (1.0f + std::exp(-g[d])));
        }
      });
      b.wo.run(mixed.data(), T, update.data());
      for (size_t i = 0; i < x.size(); ++i) x[i] += update[i];
      rms_norm(x.data(), normed.data(), T, dim, b.mlp_norm.data());
      b.w13.run(normed.data(), T, h2.data());
      for (int t = 0; t < T; ++t) {
        const float* a = h2.data() + size_t(t) * size_t(2 * hidden);
        float* o = gated.data() + size_t(t) * size_t(hidden);
        for (int i = 0; i < hidden; ++i) o[i] = silu(a[i]) * a[hidden + i];
      }
      b.w2.run(gated.data(), T, update.data());
      for (size_t i = 0; i < x.size(); ++i) x[i] += update[i];
    }
    std::vector<float> out(x.size());
    rms_norm(x.data(), out.data(), T, dim, out_norm_.data());
    return out;
  }

 private:
  struct Block {
    std::vector<float> attention_norm, q_norm, k_norm, mlp_norm;
    Dense qkvg, wo, w13, w2;
  };
  // x / sqrt(mean(x^2) + eps) * weight per row
  void rms_norm(const float* src, float* dst, int rows, int n, const float* weight) const {
    for (int r = 0; r < rows; ++r) {
      const float* s = src + size_t(r) * size_t(n);
      float* d = dst + size_t(r) * size_t(n);
      double sum = 0;
      for (int i = 0; i < n; ++i) sum += double(s[i]) * double(s[i]);
      const float sc = std::sqrt(float(sum / double(n)) + eps_);
      for (int i = 0; i < n; ++i) d[i] = s[i] / sc * weight[i];
    }
  }

  Threads& th_;
  float eps_;
  Dense in_;
  std::vector<float> out_norm_;
  std::vector<Block> blocks_;
};

}  // namespace irn::tts
