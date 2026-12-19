// irodori: the host-side parts of the text conditions that every backend shares:
//   DurationHead  the modulation, the token layout and the output heads of the duration predictor
//                 (duration_predictor.py / duration_units.py of Irodori-TTS, one row)
//   TimeMlp       timestep (and MeanFlow interval) -> the condition vector of the DiT's AdaLN
//   torch_randn   the initial noise, identical to torch.randn with the same seed
//   find_flattening_point  where the generated latent goes flat (the end of the speech)
#pragma once
#include <cmath>
#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include "backend.hpp"
#include "common.hpp"
#include "cpu_backend.hpp"
#include "safetensors.hpp"

namespace irn::tts {

class DurationHead {
 public:
  int dim = 0, speaker_dim = 0, caption_dim = 0, blocks = 0;

  // special: the text_special_tokens of the model configuration, ids base_vocab, base_vocab + 1, ...
  DurationHead(const SafeTensors& w, Threads& th, float eps, const std::vector<std::string>& special, int base_vocab)
      : eps_(eps) {
    const std::string p = "duration_predictor.";
    null_speaker_ = w.floats(p + "null_speaker");
    speaker_dim = int(null_speaker_.size());
    for (int i = 0;; ++i) {
      const std::string base = p + "token_blocks." + std::to_string(i) + ".";
      if (!w.has(base + "modulation.weight")) break;
      Mod m;
      const DitTensor mw = w.f32(base + "modulation.weight"), mb = w.f32(base + "modulation.bias");
      m.speaker = Dense(th, mw, &mb);
      m.voice = Dense(th, w.f32(base + "voice_modulation.weight"));
      m.style = Dense(th, w.f32(base + "style_modulation.weight"));
      mods_.push_back(std::move(m));
    }
    if (mods_.empty()) throw std::runtime_error("duration predictor: no blocks");
    blocks = int(mods_.size());
    dim = mods_[0].speaker.out_dim / 3;
    caption_dim = mods_[0].voice.in_dim;
    token_ = head(w, p + "token_out");
    scope_ = head(w, p + "scope_rate", "scope_rate_norm.weight", "scope_rate_out_proj");
    unit_ = head(w, p + "unit_out");
    codes_ = w.integers(p + "bracket_codes");
    bool any = false;
    for (int64_t c : codes_) any = any || c != 0;
    if (!any) throw std::runtime_error("duration predictor: bracket_codes is empty");
    // (open id, close id) of the special tokens that come as <name> and </name>
    for (size_t i = 0; i < special.size(); ++i) {
      const std::string& t = special[i];
      if (t.size() < 3 || t[0] != '<' || t[1] == '/' || t.back() != '>') continue;
      const std::string close = "</" + t.substr(1);
      for (size_t j = 0; j < special.size(); ++j)
        if (special[j] == close) pairs_.push_back({base_vocab + int(i), base_vocab + int(j)});
    }
    if (pairs_.empty()) throw std::runtime_error("duration predictor: no scope tag pairs");
  }

  // Frames the predictor gives the text (before the caller's scale, rounding and limits).
  // ids: [n]; text_state: [n][text_dim]; speaker: first row of the speaker condition or nullptr;
  // voice / style: mean of the caption states ([caption_dim], all zero when there is no caption).
  float frames(TextBackend& text, const int32_t* ids, int n, const float* text_state, const float* speaker,
               const std::vector<float>& voice, const std::vector<float>& style) {
    const std::vector<float>& mod = modulation(speaker ? speaker : null_speaker_.data(), voice, style);
    std::vector<float> h(size_t(n) * size_t(dim));
    text.duration_hidden(text_state, n, mod.data(), h.data());

    // ---- token layout (duration_units.build_duration_token_layout)
    std::vector<int> code(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      const int64_t id = ids[i] < 0 ? 0 : ids[i] >= int64_t(codes_.size()) ? int64_t(codes_.size()) - 1 : ids[i];
      code[size_t(i)] = int(codes_[size_t(id)]);
    }
    enum { kOpen = 1, kCloseFirst = 2, kInsideAfter = 4, kSelfClosed = 8 };
    std::vector<char> silent(static_cast<size_t>(n), 0), member(static_cast<size_t>(n), 0);
    std::vector<int> unit(static_cast<size_t>(n), -1);
    {
      std::vector<int> next_bracket(static_cast<size_t>(n), n);  // first bracket token after position i
      for (int i = n - 2, nb = n; i >= 0; --i) {
        if (code[size_t(i + 1)] != 0) nb = i + 1;
        next_bracket[size_t(i)] = nb;
      }
      bool inside = false;      // state after the last bracket token so far
      bool unit_closed = false; // the last opening token starts a bracket that is closed
      int units = 0;
      for (int i = 0; i < n; ++i) {
        const int c = code[size_t(i)];
        const bool inside_before = inside;
        if (c != 0) inside = (c & kInsideAfter) != 0;
        if (c & kOpen) {
          const int nb = next_bracket[size_t(i)];
          const bool next_closes = nb < n && (code[size_t(nb)] & kCloseFirst) != 0;
          unit_closed = (c & kInsideAfter) ? next_closes : (c & kSelfClosed) != 0;
        }
        const bool is_member = (inside_before || (c & kOpen)) && unit_closed;
        if (is_member && (c & kOpen)) ++units;
        member[size_t(i)] = is_member;
        silent[size_t(i)] = is_member;
        unit[size_t(i)] = is_member ? units - 1 : -1;
      }
    }
    // scope tags: for every pair, the opening tag that encloses each token (innermost), or -1
    std::vector<std::vector<int>> sources;
    for (const auto& pr : pairs_) {
      bool present = false;
      for (int i = 0; i < n; ++i) present = present || ids[i] == pr.first || ids[i] == pr.second;
      if (!present) continue;
      std::vector<int> source(static_cast<size_t>(n), -1), raw(static_cast<size_t>(n)), depth(static_cast<size_t>(n));
      int run = 0, low = 0, deepest = 0;
      for (int i = 0; i < n; ++i) {  // depth that ignores closing tags without an opening one
        const bool open = ids[i] == pr.first, close = ids[i] == pr.second;
        if (open || close) silent[size_t(i)] = 1;
        run += int(open) - int(close);
        if (run < low) low = run;
        depth[size_t(i)] = run - low;
        if (depth[size_t(i)] > deepest) deepest = depth[size_t(i)];
      }
      for (int level = 1; level <= deepest; ++level) {
        int last = -1;
        for (int i = 0; i < n; ++i) {
          const bool open = ids[i] == pr.first, close = ids[i] == pr.second;
          if (open && depth[size_t(i)] == level) last = i;
          if (!open && !close && depth[size_t(i)] == level && last >= 0) source[size_t(i)] = last;
        }
      }
      sources.push_back(std::move(source));
    }

    // ---- output heads
    std::vector<float> frames(static_cast<size_t>(n)), normed(static_cast<size_t>(dim));
    for (int i = 0; i < n; ++i) frames[size_t(i)] = softplus(project(token_, h.data() + size_t(i) * size_t(dim), normed));
    if (!sources.empty()) {
      std::vector<float> alpha(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) alpha[size_t(i)] = project(scope_, h.data() + size_t(i) * size_t(dim), normed);
      for (int i = 0; i < n; ++i) {
        float log_rate = 0;
        for (const auto& source : sources)
          if (source[size_t(i)] >= 0) log_rate += alpha[size_t(source[size_t(i)])];
        log_rate = log_rate < -kMaxLogRate ? -kMaxLogRate : log_rate > kMaxLogRate ? kMaxLogRate : log_rate;
        frames[size_t(i)] *= std::exp(log_rate);
      }
    }
    int units = 0;
    for (int i = 0; i < n; ++i) {
      if (silent[size_t(i)]) frames[size_t(i)] = 0;
      if (unit[size_t(i)] + 1 > units) units = unit[size_t(i)] + 1;
    }
    if (units > 0) {  // a closed [...] is pooled and gets one length, spread over its tokens
      std::vector<float> pooled(size_t(units) * size_t(dim), 0.0f), count(static_cast<size_t>(units), 0.0f);
      for (int i = 0; i < n; ++i) {
        if (!member[size_t(i)]) continue;
        float* p = pooled.data() + size_t(unit[size_t(i)]) * size_t(dim);
        const float* r = h.data() + size_t(i) * size_t(dim);
        for (int d = 0; d < dim; ++d) p[d] += r[d];
        count[size_t(unit[size_t(i)])] += 1.0f;
      }
      std::vector<float> unit_frames(static_cast<size_t>(units));
      for (int u = 0; u < units; ++u) {
        float* p = pooled.data() + size_t(u) * size_t(dim);
        const float c = count[size_t(u)] > 1.0f ? count[size_t(u)] : 1.0f;
        for (int d = 0; d < dim; ++d) p[d] /= c;
        unit_frames[size_t(u)] = softplus(project(unit_, p, normed));
      }
      for (int i = 0; i < n; ++i)
        if (member[size_t(i)]) frames[size_t(i)] += unit_frames[size_t(unit[size_t(i)])] / count[size_t(unit[size_t(i)])];
    }
    double total = 0;
    for (int i = 0; i < n; ++i) total += double(frames[size_t(i)]);
    const float sum = float(total);
    return sum > 0.0f ? sum : 0.0f;
  }

 private:
  static constexpr float kMaxLogRate = 3.0f;
  struct Mod {
    Dense speaker, voice, style;
  };
  struct Head {
    std::vector<float> norm, weight;
    float bias = 0;
  };
  struct Cached {
    std::vector<float> key, value;
  };

  Head head(const SafeTensors& w, const std::string& stem, const char* norm = nullptr, const char* proj = nullptr) const {
    const std::string p = "duration_predictor.";
    Head hd;
    hd.norm = w.floats(norm ? p + norm : stem + "_norm.weight");
    const std::string pj = proj ? p + proj : stem + "_proj";
    hd.weight = w.floats(pj + ".weight");
    hd.bias = w.floats(pj + ".bias").at(0);
    if (int(hd.norm.size()) != dim || int(hd.weight.size()) != dim) throw std::runtime_error(pj + ": unexpected dimensions");
    return hd;
  }
  // dot(RMSNorm(row), weight) + bias
  float project(const Head& hd, const float* row, std::vector<float>& normed) const {
    Projector::rms_norm_rows(row, normed.data(), 1, dim, hd.norm.data(), eps_);
    double s = 0;
    for (int i = 0; i < dim; ++i) s += double(normed[size_t(i)]) * double(hd.weight[size_t(i)]);
    return float(s) + hd.bias;
  }
  // Per block (shift | scale | gate); depends on the condition vectors only, so the last few are kept.
  const std::vector<float>& modulation(const float* speaker, const std::vector<float>& voice, const std::vector<float>& style) {
    std::vector<float> key(speaker, speaker + speaker_dim);
    key.insert(key.end(), voice.begin(), voice.end());
    key.insert(key.end(), style.begin(), style.end());
    for (const Cached& c : cache_)
      if (c.key == key) return c.value;
    std::vector<float> acts[3] = {std::vector<float>(speaker, speaker + speaker_dim), voice, style};
    bool nonzero[3] = {true, false, false};
    for (int k = 0; k < 3; ++k)
      for (float& v : acts[k]) {
        v = silu(v);
        if (v != 0.0f) nonzero[k] = true;
      }
    Cached c;
    c.key = std::move(key);
    c.value.resize(size_t(blocks) * size_t(3 * dim));
    std::vector<float> extra(size_t(3 * dim));
    for (int b = 0; b < blocks; ++b) {
      float* out = c.value.data() + size_t(b) * size_t(3 * dim);
      mods_[size_t(b)].speaker.run(acts[0].data(), 1, out);
      for (int k = 1; k < 3; ++k) {  // a missing caption is the zero vector and adds nothing
        if (!nonzero[k]) continue;
        (k == 1 ? mods_[size_t(b)].voice : mods_[size_t(b)].style).run(acts[k].data(), 1, extra.data());
        for (int i = 0; i < 3 * dim; ++i) out[i] += extra[size_t(i)];
      }
    }
    if (cache_.size() >= 16) cache_.erase(cache_.begin());
    cache_.push_back(std::move(c));
    return cache_.back().value;
  }

  float eps_;
  std::vector<float> null_speaker_;
  std::vector<Mod> mods_;
  Head token_, scope_, unit_;
  std::vector<int64_t> codes_;
  std::vector<std::pair<int, int>> pairs_;
  std::vector<Cached> cache_;
};

// cond_module (and delta_cond_module of MeanFlow): sinusoidal embedding of the time -> three linear layers
// with SiLU between them.  The result per (t, delta) is kept: the sampler uses the same few times every time.
class TimeMlp {
 public:
  int out_dim = 0;
  TimeMlp(const SafeTensors& w, Threads& th, int embed_dim, bool meanflow) : half_(embed_dim / 2) {
    for (int i : {0, 2, 4}) cond_.emplace_back(th, w.f32("cond_module." + std::to_string(i) + ".weight"));
    if (meanflow)
      for (int i : {0, 2, 4}) delta_.emplace_back(th, w.f32("delta_cond_module." + std::to_string(i) + ".weight"));
    out_dim = cond_.back().out_dim;
    if (cond_[0].in_dim != 2 * half_) throw std::runtime_error("cond_module: timestep_embed_dim does not match the weights");
    freqs_.resize(static_cast<size_t>(half_));
    const float k = float(-std::log(10000.0));
    for (int i = 0; i < half_; ++i) freqs_[size_t(i)] = 1000.0f * std::exp(k * float(i) / float(half_));
  }
  bool meanflow() const { return !delta_.empty(); }
  // delta is used by MeanFlow models only.
  const std::vector<float>& condition(float t, float delta) {
    const std::pair<float, float> key(t, meanflow() ? delta : 0.0f);
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;
    std::vector<float> cond = mlp(cond_, t);
    if (meanflow()) {
      const std::vector<float> d = mlp(delta_, delta);
      for (size_t i = 0; i < cond.size(); ++i) cond[i] += d[i];
    }
    if (cache_.size() >= 256) cache_.clear();
    return cache_[key] = std::move(cond);
  }

 private:
  std::vector<float> mlp(const std::vector<Dense>& layers, float value) const {
    std::vector<float> x(size_t(2 * half_));
    for (int i = 0; i < half_; ++i) {
      const float arg = value * freqs_[size_t(i)];
      x[size_t(i)] = std::cos(arg);
      x[size_t(half_ + i)] = std::sin(arg);
    }
    std::vector<float> h = layers[0](x, 1);
    for (float& v : h) v = silu(v);
    h = layers[1](h, 1);
    for (float& v : h) v = silu(v);
    return layers[2](h, 1);
  }
  int half_;
  std::vector<Dense> cond_, delta_;
  std::vector<float> freqs_;
  std::map<std::pair<float, float>, std::vector<float>> cache_;
};

// torch.randn(count, generator=torch.Generator().manual_seed(seed)) on the CPU in float32: MT19937, 24 bits
// per uniform, Box-Muller over groups of 16 (8 radii, 8 angles); with a remainder the last 16 values are
// redone from fresh uniforms.  The rounding of log / sin / cos differs from PyTorch by a few 1e-7.
inline void torch_randn(uint64_t seed, float* out, size_t count) {
  if (count < 16) throw std::runtime_error("torch_randn: fewer than 16 values");
  std::mt19937 gen(uint32_t(seed & 0xFFFFFFFFull));
  auto uniform = [&gen](float* p, size_t n) {
    for (size_t i = 0; i < n; ++i) p[i] = float(gen() & 0xFFFFFFu) * (1.0f / float(1 << 24));
  };
  auto box_muller = [](float* p) {
    const float two_pi = float(2.0 * 3.14159265358979323846);
    for (int i = 0; i < 8; ++i) {
      const float radius = std::sqrt(-2.0f * std::log(1.0f - p[i]));
      const float theta = two_pi * p[8 + i];
      p[i] = radius * std::cos(theta);
      p[8 + i] = radius * std::sin(theta);
    }
  };
  uniform(out, count);
  const size_t whole = count - count % 16;
  for (size_t i = 0; i < whole; i += 16) box_muller(out + i);
  if (count % 16) {
    uniform(out + count - 16, 16);
    box_muller(out + count - 16);
  }
}

// First frame from which the latent stays flat (window mean and deviation near zero), or `frames`.
inline int find_flattening_point(const float* latent, int frames, int dim, int window = 20, double std_threshold = 0.05,
                                 double mean_threshold = 0.1) {
  if (frames <= 0 || window <= 0) return frames;
  std::vector<double> csum(size_t(frames + window) + 1, 0.0), csq(csum.size(), 0.0);
  for (int t = 0; t < frames + window; ++t) {
    double s = 0, q = 0;
    if (t < frames) {
      const float* r = latent + size_t(t) * size_t(dim);
      for (int d = 0; d < dim; ++d) {
        s += double(r[d]);
        q += double(r[d]) * double(r[d]);
      }
    }
    csum[size_t(t) + 1] = csum[size_t(t)] + s;
    csq[size_t(t) + 1] = csq[size_t(t)] + q;
  }
  const double n = double(window) * double(dim);
  for (int t = 0; t < frames; ++t) {
    const double mean = (csum[size_t(t + window)] - csum[size_t(t)]) / n;
    const double var = (csq[size_t(t + window)] - csq[size_t(t)]) / n - mean * mean;
    if (std::sqrt(var > 0 ? var : 0.0) < std_threshold && std::fabs(mean) < mean_threshold) return t;
  }
  return frames;
}

}  // namespace irn::tts
