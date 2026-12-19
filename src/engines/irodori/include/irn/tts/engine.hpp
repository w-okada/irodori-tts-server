// irodori: the text-to-speech core, text -> 48 kHz waveform, without Python.
// src/irn_tts_c.cpp wraps it into the C API of include/irn/irn_tts.h.
//
//   text ── normalize ── tokenize ── ModernBERT + projector ──▶ text condition      (kept per text, LRU)
//   voice / style caption ── tokenize ── ModernBERT + projector ──▶ caption conditions (kept per caption, LRU)
//   reference audio ── codec encoder ──▶ voice latent ── speaker encoder ──▶ speaker condition (kept in the Voice)
//   conditions ── duration predictor ──▶ frames ── initial noise ── DiT sampling ──▶ latent
//   latent ── tail trimming ── decoder ──▶ waveform, block by block
//
// One engine does one thing at a time: every entry point takes the engine's mutex, and only `cancel` may be
// called while another call is running.
#pragma once
#include <atomic>
#include <cmath>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "../core.hpp"
#include "../pth.hpp"
#include "backend.hpp"
#include "common.hpp"
#include "cpu_backend.hpp"
#ifndef __EMSCRIPTEN__
#include "gpu_backend.hpp"
#endif
#include "json.hpp"
#include "ref.hpp"
#include "safetensors.hpp"
#include "text.hpp"
#include "tokenizer.hpp"
#include "unicode.hpp"

namespace irn::tts {

constexpr int kFramesPerSecond = 25;
constexpr int kMaxClipFrames = 1500;  // longest utterance of one generation (the clip length of the training)
constexpr int kMeanflowSteps = 4;
constexpr float kNormalizeDb = -16.0f;
constexpr float kDefaultMaxRefSeconds = 30.0f;
constexpr uint32_t kVoicePreprocessVersion = 1;

enum : int { kModelPdd = 1, kModelMeanflow = 2, kModelTeacher = 3 };

struct ModelInfo {
  int kind = 0;
  int steps = 0;           // sampling steps (0 for the unsupported teacher)
  bool supported = false;  // this build can run it
  bool speaker = false, voice_caption = false, style_caption = false, duration = false;
  int latent_dim = 0, max_text_tokens = 0, max_voice_tokens = 0, max_style_tokens = 0;
  float max_ref_seconds = 0;
};

// What a checkpoint is, from its header alone.
inline ModelInfo classify_model(const SafeHeader& h, Json* config_out = nullptr) {
  const auto it = h.metadata.find("config_json");
  if (it == h.metadata.end()) throw Error(kErrLoad, "the model file has no config_json metadata (not an Irodori-TTS checkpoint)");
  Json cfg = Json::parse(it->second);
  ModelInfo m;
  m.latent_dim = int(cfg.integer("latent_dim", 0));
  if (m.latent_dim < 1 || !h.has("out_proj.weight") || h.entry("out_proj.weight").shape.size() != 2)
    throw Error(kErrLoad, "the model file is not an Irodori-TTS checkpoint (latent_dim / out_proj missing)");
  const int out_dim = int(h.entry("out_proj.weight").shape[0]);
  if (h.has("delta_cond_module.0.weight")) {
    m.kind = kModelMeanflow;
    m.steps = kMeanflowSteps;
  } else if (out_dim > m.latent_dim && out_dim % m.latent_dim == 0) {
    m.kind = kModelPdd;  // one output head per step
    m.steps = out_dim / m.latent_dim;
  } else {
    m.kind = kModelTeacher;  // needs classifier-free guidance
  }
  m.supported = m.kind != kModelTeacher;
  m.speaker = h.has_prefix("speaker_encoder.");
  const bool captions = m.kind != kModelMeanflow && h.has_prefix("pretrained_caption_backbone.");
  m.voice_caption = captions && h.has_prefix("caption_encoder.");
  m.style_caption = captions && h.has_prefix("style_encoder.");
  m.duration = cfg.truthy("use_duration_predictor") && h.has_prefix("duration_predictor.");
  m.max_text_tokens = int(cfg.integer("max_text_len", 1024));
  m.max_voice_tokens = int(cfg.integer("max_voice_len", 256));
  m.max_style_tokens = int(cfg.integer("max_style_len", 256));
  const double ref = cfg.number("ref_max_seconds", 0);
  m.max_ref_seconds = std::isfinite(ref) && ref > 0 ? float(ref) : kDefaultMaxRefSeconds;
  if (config_out) *config_out = std::move(cfg);
  return m;
}

struct EngineConfig {
  std::string model_path, tokenizer_dir, codec_path;
  int backend = kBackendCpu, gpu_device = -1;
  int threads = 0;        // <= 0: min(8, hardware threads)
  std::vector<int> cpus;  // optional affinity; cpus[0] pins the thread that creates the engine
  int spin_us = -1;       // < 0: 2000
  float max_seconds = 0;  // <= 0: 60
  int cache_size = 0;     // <= 0: 32 texts and 32 captions
  int short_frames = -1;  // < 0: 32; 0 turns the short-utterance decoder off
  int max_context_tokens = 0;  // <= 0: 1024
};

// A voice: the latent of a reference audio and the speaker condition of the engine it belongs to.
struct Voice {
  uint64_t owner = 0;  // serial of the engine
  uint64_t codec_fingerprint = 0;
  int sample_rate = 0, hop = 0, latent_dim = 0, frames = 0;
  float normalize_db = kNormalizeDb, max_ref_seconds = 0;
  bool cut = false;           // the input was longer than max_ref_seconds
  std::vector<float> latent;  // [frames][latent_dim]
  int tokens = 0, speaker_dim = 0;
  std::vector<float> state;   // [tokens][speaker_dim]
  double encode_ms = 0, speaker_ms = 0;
};

struct Request {
  std::string text, voice_caption, style_caption;
  const Voice* voice = nullptr;
  uint64_t seed = 0;
  float duration_scale = 1.0f;
  float seconds = 0;       // > 0: the length, instead of the duration predictor
  float min_seconds = 0.5f;
  float max_seconds = 0;   // <= 0: the engine's limit
  bool trim_tail = true;
  bool whole = false;      // the caller waits for the whole utterance: no short first block
};

struct JobInfo {
  int64_t total_samples = 0;  // what `read` will deliver in total
  int frames = 0;             // generated latent frames (before the tail was trimmed)
  int text_tokens = 0;
  float predicted_frames = NAN;  // output of the duration predictor (NaN when the length was given)
  bool trimmed = false;
};

struct Times {
  double text_ms = 0, conditions_ms = 0, duration_ms = 0, context_ms = 0, sample_ms = 0;
  double begin_ms = 0;        // the whole of `begin`
  double decode_ms = 0;       // all `read` calls of the utterance so far
  double first_block_ms = 0;  // the `read` that decoded the first block
  int32_t blocks = 0;
};

namespace detail {

inline std::string parent_dir(const std::string& path) {
  const size_t at = path.find_last_of("/\\");
  return at == std::string::npos ? std::string(".") : path.substr(0, at);
}

template <class K, class V>
class Lru {
 public:
  explicit Lru(size_t size) : size_(size) {}
  std::shared_ptr<V> find(const K& key) {
    for (auto it = items_.begin(); it != items_.end(); ++it)
      if (it->first == key) {
        items_.splice(items_.begin(), items_, it);
        return items_.front().second;
      }
    return nullptr;
  }
  void put(const K& key, std::shared_ptr<V> value) {
    items_.emplace_front(key, std::move(value));
    while (items_.size() > size_) items_.pop_back();
  }

 private:
  size_t size_;
  std::list<std::pair<K, std::shared_ptr<V>>> items_;
};

inline bool blank(const std::string& s) {
  for (char32_t c : utf8_decode(s))
    if (!is_space(c)) return false;
  return true;
}

// Python's round(): halves go to the even neighbour.
inline double round_half_even(double v) {
  const double f = std::floor(v), d = v - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return std::fmod(f, 2.0) == 0.0 ? f : f + 1;
}

}  // namespace detail

class Engine {
 public:
  ModelInfo model;
  int backend = kBackendCpu, threads = 0;
  int sample_rate = 0, hop = 0, latent_dim = 0, max_frames = 0, max_context_tokens = 0;
  int text_dim = 0, speaker_dim = 0, caption_dim = 0, model_dim = 0;
  uint64_t serial = 0, codec_fingerprint = 0;
  double load_ms = 0;
  std::string device_name;  // GPU backends: the name of the GPU when the library reports it

  explicit Engine(const EngineConfig& c) : cfg_(c), text_cache_(cache_size(c)), caption_cache_(cache_size(c)) {
    const double t0 = irn::now_ms();
    static std::atomic<uint64_t> counter{0};
    serial = ++counter;
    if (c.backend < 0 || c.backend >= kBackendCount) throw Error(kErrArg, "unknown backend");
    backend = c.backend;
    if (c.model_path.empty() || c.codec_path.empty()) throw Error(kErrArg, "model_path and codec_path are required");
    weights_ = std::make_unique<SafeTensors>(c.model_path);
    model = classify_model(weights_->header, &model_cfg_);
    if (!model.supported)
      throw Error(kErrUnsupported, "this model needs classifier-free guidance (the teacher model), which is not "
                                   "supported; use a distilled model (PDD or MeanFlow)");
    const auto bert_json = weights_->header.metadata.find("text_encoder_config_json");
    if (bert_json == weights_->header.metadata.end()) throw Error(kErrLoad, "the model file has no text_encoder_config_json");
    const Json bert_cfg = Json::parse(bert_json->second);
    eps_ = float(model_cfg_.number("norm_eps", 1e-5));
    latent_dim = model.latent_dim;
    float max_seconds = c.max_seconds > 0 ? c.max_seconds : float(kMaxClipFrames) / kFramesPerSecond;
    max_frames = int(std::ceil(double(max_seconds) * kFramesPerSecond));
    if (max_frames > kMaxClipFrames) max_frames = kMaxClipFrames;
    if (max_frames < 1) max_frames = 1;
    max_context_tokens = c.max_context_tokens > 0 ? c.max_context_tokens : 1024;

    int hw = int(std::thread::hardware_concurrency());
    if (hw < 1) hw = 1;
    threads = c.threads > 0 ? c.threads : (hw < 8 ? hw : 8);
    if (threads > 256) throw Error(kErrArg, "threads must be at most 256");
    th_ = std::make_unique<Threads>(threads, c.cpus, c.spin_us >= 0 ? c.spin_us : 2000);

    load_tokenizer(c.tokenizer_dir.empty() ? detail::parent_dir(c.model_path) + "/tokenizer" : c.tokenizer_dir);

    const bool with_caption = model.voice_caption || model.style_caption;
    // A fast-decoder codec file (lfm.hpp) is decoded on the CPU with every backend.
    bool fast_decoder = false;
    {
      const irn::pth::Checkpoint ck(c.codec_path, codec_limits());
      fast_decoder = irn::is_fast_decoder_file(ck);
    }
    if (backend == kBackendCpu) {
      text_ = std::make_unique<CpuText>(*weights_, *th_, model_cfg_, bert_cfg, with_caption);
      weights_->release_pages();
      dit_ = std::make_unique<CpuDit>(*weights_, *th_, max_frames, max_context_tokens, eps_);
    } else {
#ifdef __EMSCRIPTEN__
      throw Error(kErrUnsupported, "Wasm supports only the CPU backend");
#else
      // the three heavy parts on the GPU; everything else below is the same as with the CPU backend
      GpuParts gpu = make_gpu_parts(backend, *weights_, model_cfg_, bert_cfg, fast_decoder ? std::string() : c.codec_path, with_caption, model.duration,
                                    max_frames, max_context_tokens, eps_, c.gpu_device);
      text_ = std::move(gpu.text);
      dit_ = std::move(gpu.dit);
      decoder_ = std::move(gpu.decoder);
      device_name = std::move(gpu.device_name);
#endif
    }
    text_dim = text_->text_dim;
    caption_dim = text_->caption_dim;
    if (model.duration) duration_ = std::make_unique<DurationHead>(*weights_, *th_, eps_, special_, base_vocab_);
    time_ = std::make_unique<TimeMlp>(*weights_, *th_, int(model_cfg_.integer("timestep_embed_dim", 512)),
                                      model.kind == kModelMeanflow);
    model_dim = dit_->dim;
    speaker_dim = dit_->ctx_dim[1];
    if (dit_->latent_dim != latent_dim || dit_->ctx_dim[0] != text_dim || time_->out_dim != 3 * dit_->dim)
      throw Error(kErrLoad, "the parts of the model do not fit together (latent / text / timestep dimensions)");
    {
      const irn::pth::Checkpoint ck(c.codec_path, codec_limits());
      if (fast_decoder) decoder_ = std::make_unique<CpuLfmDecoder>(ck, *th_, max_frames);
      else if (!decoder_) decoder_ = std::make_unique<CpuDecoder>(ck, *th_, max_frames, c.short_frames < 0 ? 32 : c.short_frames);
      codec_fingerprint = DacvaeEncoder::fingerprint(ck);
      enc_sample_rate_ = fast_decoder ? DacvaeEncoder::codec_sample_rate(ck) : decoder_->sample_rate;
    }
    sample_rate = decoder_->sample_rate;
    hop = decoder_->hop;
    // The encoder's side of the codec: the same frame rate, possibly another sampling rate (fast decoder: the
    // encoder reads 48 kHz, the decoder writes 24 kHz).  A voice is tied to this side only.
    enc_hop_ = int(int64_t(hop) * enc_sample_rate_ / sample_rate);
    if (int64_t(enc_hop_) * sample_rate != int64_t(hop) * enc_sample_rate_)
      throw Error(kErrLoad, "the codec's encoder and decoder have different frame rates");
    if (decoder_->latent_dim != latent_dim) throw Error(kErrLoad, "the codec's latent dimension differs from the model's");
    block_.resize(size_t(decoder_->max_block()));
    build_schedule();
    weights_->release_pages();
    load_ms = irn::now_ms() - t0;
  }

  // ---------------------------------------------------------------------------------------------- voices

  // pcm: [n][channels] interleaved float32 at sample_rate (n sample frames).
  std::unique_ptr<Voice> voice_from_pcm(const float* pcm, int64_t n, int rate, int channels) {
    std::lock_guard<std::mutex> lock(m_);
    if (!model.speaker) throw Error(kErrUnsupported, "this model has no speaker encoder");
    if (!pcm || n < 1) throw Error(kErrArg, "the reference audio is empty");
    if (rate < 1000 || rate > 768000 || channels < 1 || channels > 64)
      throw Error(kErrArg, "the reference audio's sample rate or channel count is out of range");
    const double t0 = irn::now_ms();
    codec_encoder();
    auto v = std::make_unique<Voice>();
    v->max_ref_seconds = model.max_ref_seconds;
    // the limit applies at the original rate, before anything else
    const int64_t limit = std::max<int64_t>(1, int64_t(double(model.max_ref_seconds) * double(rate)));
    v->cut = n > limit;
    if (v->cut) n = limit;
    std::vector<float> mono(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      const float* p = pcm + size_t(i) * size_t(channels);
      float s = p[0];
      for (int ch = 1; ch < channels; ++ch) s += p[ch];
      if (channels > 1) s /= float(channels);
      if (!std::isfinite(s)) throw Error(kErrArg, "the reference audio contains NaN or infinity");
      mono[size_t(i)] = s;
    }
    mono = resample(mono, rate, encoder_->sample_rate, th_->pool);
    if (!meter_) meter_ = std::make_unique<LoudnessMeter>(encoder_->sample_rate);
    normalize_loudness(mono, *meter_, kNormalizeDb);
    int frames = 0;
    std::vector<float> latent = encoder_->encode(std::move(mono), frames);
    if (frames < 1) throw Error(kErrArg, "the reference audio is too short");
    const int most = max_reference_frames();
    if (frames > most) frames = most;
    latent.resize(size_t(frames) * size_t(latent_dim));
    v->latent = std::move(latent);
    v->frames = frames;
    v->encode_ms = irn::now_ms() - t0;
    bind(*v);
    return v;
  }

  // The blob holds the voice latent and what it was made with; see irn_tts.h for the layout.
  static std::vector<uint8_t> voice_save(const Voice& v) {
    std::vector<uint8_t> out(kVoiceHeader + v.latent.size() * sizeof(float));
    uint8_t* p = out.data();
    std::memcpy(p, kVoiceMagic, 8);
    put32(p + 8, kVoiceFormat);
    put32(p + 12, kVoiceHeader);
    put64(p + 16, v.codec_fingerprint);
    put32(p + 24, uint32_t(v.sample_rate));
    put32(p + 28, uint32_t(v.hop));
    put32(p + 32, uint32_t(v.latent_dim));
    put32(p + 36, uint32_t(v.frames));
    std::memcpy(p + 40, &v.normalize_db, 4);
    std::memcpy(p + 44, &v.max_ref_seconds, 4);
    put32(p + 48, kVoicePreprocessVersion);
    put32(p + 52, v.cut ? 1u : 0u);
    if (!v.latent.empty()) std::memcpy(p + kVoiceHeader, v.latent.data(), v.latent.size() * sizeof(float));
    put64(p + 56, checksum(p + kVoiceHeader, v.latent.size() * sizeof(float)));
    return out;
  }

  std::unique_ptr<Voice> voice_load(const void* buf, size_t size) {
    std::lock_guard<std::mutex> lock(m_);
    if (!model.speaker) throw Error(kErrUnsupported, "this model has no speaker encoder");
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    if (!p || size < kVoiceHeader || std::memcmp(p, kVoiceMagic, 8) != 0) throw Error(kErrVoice, "not a voice blob");
    if (get32(p + 8) != kVoiceFormat || get32(p + 12) != kVoiceHeader)
      throw Error(kErrVoice, "the voice blob has an unknown format version");
    auto v = std::make_unique<Voice>();
    v->codec_fingerprint = get64(p + 16);
    v->sample_rate = int(get32(p + 24));
    v->hop = int(get32(p + 28));
    v->latent_dim = int(get32(p + 32));
    const uint32_t frames = get32(p + 36);
    std::memcpy(&v->normalize_db, p + 40, 4);
    std::memcpy(&v->max_ref_seconds, p + 44, 4);
    v->cut = (get32(p + 52) & 1u) != 0;
    if (frames < 1 || frames > (1u << 20) || v->latent_dim != latent_dim ||
        size != kVoiceHeader + size_t(frames) * size_t(latent_dim) * sizeof(float))
      throw Error(kErrVoice, "the voice blob is damaged or was made for another latent dimension");
    if (get64(p + 56) != checksum(p + kVoiceHeader, size - kVoiceHeader)) throw Error(kErrVoice, "the voice blob is damaged (checksum)");
    if (v->codec_fingerprint != codec_fingerprint || v->sample_rate != enc_sample_rate_ || v->hop != enc_hop_)
      throw Error(kErrVoice, "the voice was made with another codec; create it again from the audio");
    if (get32(p + 48) != kVoicePreprocessVersion || v->normalize_db != kNormalizeDb)
      throw Error(kErrVoice, "the voice was made with another preprocessing; create it again from the audio");
    // A voice whose audio was cut at another limit differs from what this model would have encoded.
    if (v->max_ref_seconds != model.max_ref_seconds && (v->cut || int(frames) > max_reference_frames()))
      throw Error(kErrVoice, "the voice was cut at another reference length; create it again from the audio");
    v->frames = int(frames);
    v->latent.resize(size_t(frames) * size_t(latent_dim));
    std::memcpy(v->latent.data(), p + kVoiceHeader, v->latent.size() * sizeof(float));
    for (float f : v->latent)
      if (!std::isfinite(f)) throw Error(kErrVoice, "the voice blob contains NaN or infinity");
    bind(*v);
    return v;
  }

  // ------------------------------------------------------------------------------------------ synthesis

  // Normalized text -> token ids with BOS (kind kCondText), or a caption with its "Voice: " / "Style: " prefix.
  std::vector<int32_t> tokenize(const std::string& text, int kind) {
    std::lock_guard<std::mutex> lock(m_);
    if (kind == kCondText) return text_ids(normalize(text));
    if (kind != kCondVoice && kind != kCondStyle) throw Error(kErrArg, "unknown text kind");
    return caption_ids(kind, text);
  }

  // The length `begin` would generate, in seconds (before the tail is trimmed).
  float predict(const Request& r, float* predicted_frames = nullptr) {
    std::lock_guard<std::mutex> lock(m_);
    const Conditions c = conditions(r, nullptr);
    const Length len = length(r, c);
    if (predicted_frames) *predicted_frames = len.predicted;
    return float(double(len.samples) / double(sample_rate));
  }

  JobInfo begin(const Request& r) {
    std::lock_guard<std::mutex> lock(m_);
    cancel_.store(false);
    active_ = false;
    times_ = Times();
    const double t0 = irn::now_ms();
    double clock = t0;
    auto lap = [&](double& slot) {
      const double now = irn::now_ms();
      slot += now - clock;
      clock = now;
      if (cancel_.exchange(false)) throw Error(kErrCancelled, "cancelled");
    };
    const Conditions c = conditions(r, &times_);
    clock = irn::now_ms();
    const Length len = length(r, c);
    lap(times_.duration_ms);

    const int frames = len.frames;
    x_.resize(size_t(frames) * size_t(latent_dim));
    torch_randn(r.seed, x_.data(), x_.size());
    const float* states[kDitCtx] = {c.text->state.data(), c.speaker, c.voice->data(), c.style->data(), nullptr};
    const int counts[kDitCtx] = {int(c.text->ids.size()), c.speaker_tokens, int(c.voice->size()) / caption_dim,
                                 int(c.style->size()) / caption_dim, 0};
    int total = 0;
    for (int n : counts) total += n;
    if (total > max_context_tokens)
      throw Error(kErrArg, "the conditions are too long together: " + std::to_string(total) + " tokens (text " +
                               std::to_string(counts[0]) + ", voice " + std::to_string(counts[1]) + ", captions " +
                               std::to_string(counts[2] + counts[3]) + "), the limit is " +
                               std::to_string(max_context_tokens));
    dit_->set_context(states, counts);
    lap(times_.context_ms);
    if (!dit_->sample(x_.data(), frames, sched_conds_.data(), sched_mix_.data(), sched_steps_, cancel_)) {
      cancel_.store(false);
      throw Error(kErrCancelled, "cancelled");
    }
    lap(times_.sample_ms);

    int64_t kept = len.samples;
    JobInfo info;
    if (r.trim_tail) {
      const int64_t flat = int64_t(find_flattening_point(x_.data(), frames, latent_dim)) * hop;
      if (flat > 0 && flat < kept) {
        kept = flat;
        info.trimmed = true;
      }
    }
    decoder_->whole = r.whole;
    decoder_->begin(x_.data(), frames);
    kept_ = kept;
    decoded_ = delivered_ = 0;
    pending_ = pending_at_ = 0;
    active_ = true;
    info.total_samples = kept;
    info.frames = frames;
    info.text_tokens = counts[0];
    info.predicted_frames = len.predicted;
    job_ = info;
    times_.begin_ms = irn::now_ms() - t0;
    return info;
  }

  // Writes up to cap samples of the utterance in time order; returns how many.  A call decodes at most one
  // block, so it may return fewer than cap: call until `done`.
  int read(float* out, int cap, bool& done) {
    std::lock_guard<std::mutex> lock(m_);
    if (cap < 0 || (cap > 0 && !out)) throw Error(kErrArg, "bad output buffer");
    if (cancel_.exchange(false)) {
      active_ = false;
      throw Error(kErrCancelled, "cancelled");
    }
    if (!active_) throw Error(kErrState, "no utterance in progress (call irn_tts_begin first)");
    if (pending_at_ == pending_ && decoded_ < kept_ && cap > 0) {
      const double t0 = irn::now_ms();
      int n = 0;
      try {
        n = decoder_->read(block_.data());
      } catch (...) {
        active_ = false;
        throw;
      }
      if (n <= 0) {
        active_ = false;
        throw Error(kErrRun, "the decoder ended before the utterance did");
      }
      if (int64_t(n) > kept_ - decoded_) n = int(kept_ - decoded_);
      decoded_ += n;
      pending_ = n;
      pending_at_ = 0;
      const double dt = irn::now_ms() - t0;
      if (times_.blocks++ == 0) times_.first_block_ms = dt;
      times_.decode_ms += dt;
    }
    int n = pending_ - pending_at_;
    if (n > cap) n = cap;
    if (n > 0) std::memcpy(out, block_.data() + pending_at_, sizeof(float) * size_t(n));
    pending_at_ += n;
    delivered_ += n;
    done = delivered_ == kept_;
    return n;
  }

  // May be called from any thread while `begin` or `read` runs: the running call returns kErrCancelled at its
  // next check (between the stages and the sampling steps of `begin`, before a block in `read`) and the
  // utterance is dropped.  Without a call in progress it drops the utterance that is waiting to be read.
  void cancel() { cancel_.store(true); }

  Times times() {
    std::lock_guard<std::mutex> lock(m_);
    return times_;
  }
  int max_reference_frames() const {
    const int n = int(std::ceil(double(model.max_ref_seconds) * double(sample_rate) / double(hop)));
    return n > 1 ? n : 1;
  }
  int block_samples() const { return int(block_.size()); }

 private:
  struct TextCond {
    std::vector<int32_t> ids;
    std::vector<float> state;  // [ids][text_dim]
  };
  struct Conditions {
    std::shared_ptr<TextCond> text;
    const float* speaker = nullptr;  // [speaker_tokens][speaker_dim]
    int speaker_tokens = 0;
    std::shared_ptr<std::vector<float>> voice, style;  // [n][caption_dim]
  };
  struct Length {
    int frames = 0;
    int64_t samples = 0;
    float predicted = NAN;
  };
  static constexpr char kVoiceMagic[9] = "IRNVOICE";
  static constexpr uint32_t kVoiceFormat = 1, kVoiceHeader = 64;

  static size_t cache_size(const EngineConfig& c) { return size_t(c.cache_size > 0 ? c.cache_size : 32); }
  static irn::pth::Limits codec_limits() {
    irn::pth::Limits lim;
    lim.allow_opaque = true;
    return lim;
  }
  static void put32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
  static void put64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }
  static uint32_t get32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
  }
  static uint64_t get64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
  }
  static uint64_t checksum(const uint8_t* p, size_t n) {  // FNV-1a
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
  }

  void load_tokenizer(const std::string& dir) {
    tokenizer_ = std::make_unique<Tokenizer>(dir + "/tokenizer.json");
    base_vocab_ = int(model_cfg_.integer("text_vocab_size", 0));
    if (const Json* sp = model_cfg_.find("text_special_tokens"); sp && sp->is_array())
      for (const Json& s : sp->arr) special_.push_back(s.str);
    const int size = tokenizer_->total_size();
    if (size == base_vocab_ && !special_.empty()) {
      for (size_t i = 0; i < special_.size(); ++i) tokenizer_->add_token(special_[i], base_vocab_ + int(i));
    } else if (size != base_vocab_ + int(special_.size())) {
      throw Error(kErrLoad, "the tokenizer's vocabulary size " + std::to_string(size) + " does not match the model (" +
                                std::to_string(base_vocab_) + " + " + std::to_string(special_.size()) + ")");
    }
    for (size_t i = 0; i < special_.size(); ++i)
      if (tokenizer_->token_to_id(special_[i]) != base_vocab_ + int(i))
        throw Error(kErrLoad, "the ids of the tokenizer's special tokens differ from the model's");
    add_bos_ = model_cfg_.truthy("text_add_bos", true);
    if (add_bos_) {
      const Json tok_cfg = Json::parse(read_text_file(dir + "/tokenizer_config.json"));
      std::string bos = tok_cfg.string("bos_token");
      if (const Json* b = tok_cfg.find("bos_token"); b && b->is_object()) bos = b->string("content");
      bos_id_ = bos.empty() ? -1 : tokenizer_->token_to_id(bos);
      if (bos_id_ < 0) throw Error(kErrLoad, "the tokenizer has no BOS token");
    }
  }

  // PDD: `steps` points of a cosine grid, head i at step i.  MeanFlow: four equal steps, one head, and the
  // length of the interval as a second condition.
  void build_schedule() {
    const int steps = model.steps, heads = dit_->out_dim / latent_dim, cond = 3 * dit_->dim;
    std::vector<float> t(size_t(steps) + 1);
    if (model.kind == kModelPdd) {
      const int stride = 128 / steps;
      if (stride < 1 || heads != steps) throw Error(kErrLoad, "unexpected number of PDD steps");
      for (int i = 0; i <= steps; ++i) {
        const int g = i * stride;
        t[size_t(i)] = g == 0 ? 1.0f : g >= 128 ? 0.0f : float(std::cos(double(g) * kPi / 256.0));
      }
    } else {
      if (heads != 1) throw Error(kErrLoad, "unexpected output width of the MeanFlow model");
      for (int i = 0; i <= steps; ++i) t[size_t(i)] = float(1.0 - double(i) / double(steps));
    }
    sched_steps_ = steps;
    sched_conds_.resize(size_t(steps) * size_t(cond));
    sched_mix_.assign(size_t(steps) * size_t(heads), 0.0f);
    for (int i = 0; i < steps; ++i) {
      const std::vector<float>& cv = time_->condition(t[size_t(i)], t[size_t(i)] - t[size_t(i) + 1]);
      std::memcpy(sched_conds_.data() + size_t(i) * size_t(cond), cv.data(), sizeof(float) * size_t(cond));
      sched_mix_[size_t(i) * size_t(heads) + size_t(model.kind == kModelPdd ? i : 0)] = t[size_t(i) + 1] - t[size_t(i)];
    }
  }

  DacvaeEncoder& codec_encoder() {
    if (!encoder_) {
      const irn::pth::Checkpoint ck(cfg_.codec_path, codec_limits());
      auto enc = std::make_unique<DacvaeEncoder>(ck, *th_);
      if (enc->latent_dim != latent_dim || enc->hop != enc_hop_ || enc->sample_rate != enc_sample_rate_)
        throw Error(kErrLoad, "the codec's encoder does not match its decoder");
      encoder_ = std::move(enc);
    }
    return *encoder_;
  }
  // The speaker condition of this engine's model: LatentEncoder states with their mean in front.
  void bind(Voice& v) {
    const double t0 = irn::now_ms();
    if (!speaker_) {
      speaker_ = std::make_unique<LatentEncoder>(*weights_, *th_, "speaker_encoder", "speaker_norm",
                                                 int(model_cfg_.integer("speaker_heads", 12)),
                                                 int(model_cfg_.integer("speaker_patch_size", 4)), eps_);
      weights_->release_pages();
    }
    if (speaker_->dim != speaker_dim || speaker_->latent_dim != latent_dim)
      throw Error(kErrLoad, "the speaker encoder does not match the model");
    int tokens = 0;
    const std::vector<float> state = speaker_->encode(v.latent.data(), v.frames, tokens);
    const int dim = speaker_dim;
    v.state.assign(size_t(tokens + 1) * size_t(dim), 0.0f);
    for (int t = 0; t < tokens; ++t)
      for (int d = 0; d < dim; ++d) v.state[size_t(d)] += state[size_t(t) * size_t(dim) + size_t(d)];
    for (int d = 0; d < dim; ++d) v.state[size_t(d)] /= float(tokens);
    std::memcpy(v.state.data() + dim, state.data(), state.size() * sizeof(float));
    v.tokens = tokens + 1;
    v.speaker_dim = dim;
    v.owner = serial;
    v.codec_fingerprint = codec_fingerprint;
    v.sample_rate = enc_sample_rate_;
    v.hop = enc_hop_;
    v.latent_dim = latent_dim;
    v.speaker_ms = irn::now_ms() - t0;
  }

  // What the runtime gives the tokenizer for a request's text.
  std::string normalize(const std::string& text) const {
    const U32 n = strip(normalize_text(utf8_decode(text)));
    if (n.empty()) throw Error(kErrArg, "the text is empty after normalization");
    return utf8_encode(n);
  }
  std::vector<int32_t> with_bos(const std::string& s, int limit, const char* name) const {
    std::vector<int32_t> ids;
    if (add_bos_) ids.push_back(bos_id_);
    tokenizer_->encode(s, ids);
    if (ids.empty() || int(ids.size()) > limit)
      throw Error(kErrArg, std::string(name) + ": " + std::to_string(ids.size()) + " tokens, the limit is " +
                               std::to_string(limit) + " (nothing is cut; shorten or split the input)");
    return ids;
  }
  std::vector<int32_t> text_ids(const std::string& normalized) const {
    return with_bos(normalized, model.max_text_tokens, "text");
  }
  std::vector<int32_t> caption_ids(int kind, const std::string& caption) const {
    if (detail::blank(caption)) return {};
    const bool voice = kind == kCondVoice;
    return with_bos(std::string(voice ? "Voice: " : "Style: ") + caption,
                    voice ? model.max_voice_tokens : model.max_style_tokens, voice ? "voice caption" : "style caption");
  }
  std::shared_ptr<std::vector<float>> caption(int kind, const std::string& text) {
    const std::pair<int, std::string> key(kind, text);
    if (auto hit = caption_cache_.find(key)) return hit;
    auto state = std::make_shared<std::vector<float>>();
    const std::vector<int32_t> ids = caption_ids(kind, text);
    if (!ids.empty()) {
      state->resize(ids.size() * size_t(caption_dim));
      text_->encode(kind, ids.data(), int(ids.size()), state->data());
    }
    caption_cache_.put(key, state);
    return state;
  }

  Conditions conditions(const Request& r, Times* t) {
    double clock = irn::now_ms();
    auto lap = [&](double Times::* slot) {
      const double now = irn::now_ms();
      if (t) t->*slot += now - clock;
      clock = now;
      if (t && cancel_.exchange(false)) throw Error(kErrCancelled, "cancelled");
    };
    const bool has_voice_caption = !detail::blank(r.voice_caption), has_style_caption = !detail::blank(r.style_caption);
    if (has_voice_caption && !model.voice_caption)
      throw Error(kErrUnsupported, model.kind == kModelMeanflow
                                       ? "this model (MeanFlow) does not support a voice caption; use a reference voice"
                                       : "this model does not support a voice caption");
    if (has_style_caption && !model.style_caption)
      throw Error(kErrUnsupported, model.kind == kModelMeanflow ? "this model (MeanFlow) does not support a style caption"
                                                                : "this model does not support a style caption");
    if (r.voice && r.voice->owner != serial) throw Error(kErrArg, "the voice belongs to another engine");
    Conditions c;
    const std::string normalized = normalize(r.text);
    c.text = text_cache_.find(normalized);
    if (!c.text) {
      auto tc = std::make_shared<TextCond>();
      tc->ids = text_ids(normalized);
      tc->state.resize(tc->ids.size() * size_t(text_dim));
      text_->encode(kCondText, tc->ids.data(), int(tc->ids.size()), tc->state.data());
      text_cache_.put(normalized, tc);
      c.text = tc;
    }
    lap(&Times::text_ms);
    // the speaker comes from the voice caption when there is one, otherwise from the reference voice
    if (r.voice && !has_voice_caption) {
      c.speaker = r.voice->state.data();
      c.speaker_tokens = r.voice->tokens;
    }
    c.voice = caption(kCondVoice, has_voice_caption ? r.voice_caption : std::string());
    c.style = caption(kCondStyle, has_style_caption ? r.style_caption : std::string());
    lap(&Times::conditions_ms);
    return c;
  }

  // Frames and samples to generate.
  Length length(const Request& r, const Conditions& c) {
    if (!(r.duration_scale > 0) || !std::isfinite(r.duration_scale)) throw Error(kErrArg, "duration_scale must be positive");
    if (!std::isfinite(r.seconds) || !std::isfinite(r.min_seconds) || !std::isfinite(r.max_seconds))
      throw Error(kErrArg, "seconds / min_seconds / max_seconds must be finite");
    const double limit = double(max_frames) / kFramesPerSecond;
    const double max_seconds = r.max_seconds > 0 && double(r.max_seconds) < limit ? double(r.max_seconds) : limit;
    const double min_seconds = r.min_seconds > 0 ? double(r.min_seconds) : 0.0;
    const int64_t max_samples = int64_t(std::floor(max_seconds * sample_rate));
    Length len;
    if (r.seconds > 0) {
      const double clamped = std::min(max_seconds, std::max(min_seconds, double(r.seconds)));
      len.samples = std::max<int64_t>(1, int64_t(clamped * sample_rate));
      len.frames = int((len.samples + hop - 1) / hop);
    } else {
      if (!duration_) throw Error(kErrUnsupported, "this model has no duration predictor; give the length in seconds");
      std::vector<float> vecs[2];
      const std::vector<float>* states[2] = {c.voice.get(), c.style.get()};
      for (int k = 0; k < 2; ++k) {  // mean of the caption states, zero without a caption
        vecs[k].assign(size_t(caption_dim), 0.0f);
        const size_t rows = states[k]->size() / size_t(caption_dim);
        for (size_t t = 0; t < rows; ++t)
          for (int d = 0; d < caption_dim; ++d) vecs[k][size_t(d)] += (*states[k])[t * size_t(caption_dim) + size_t(d)];
        if (rows)
          for (float& v : vecs[k]) v /= float(rows);
      }
      len.predicted = duration_->frames(*text_, c.text->ids.data(), int(c.text->ids.size()), c.text->state.data(),
                                        c.speaker_tokens ? c.speaker : nullptr, vecs[0], vecs[1]);
      const int64_t min_frames = std::max<int64_t>(1, int64_t(std::ceil(min_seconds * sample_rate / hop)));
      const int64_t most = std::max<int64_t>(1, max_samples / hop);
      const int64_t want = int64_t(detail::round_half_even(double(len.predicted) * double(r.duration_scale)));
      len.frames = int(std::max(min_frames, std::min(most, want)));
      len.samples = std::min<int64_t>(int64_t(len.frames) * hop, max_samples);
    }
    if (len.frames < 1) len.frames = 1;
    if (len.frames > max_frames) len.frames = max_frames;
    if (len.samples > int64_t(len.frames) * hop) len.samples = int64_t(len.frames) * hop;
    if (len.samples < 1) len.samples = 1;
    return len;
  }

  EngineConfig cfg_;
  std::mutex m_;
  std::atomic<bool> cancel_{false};
  std::unique_ptr<SafeTensors> weights_;
  Json model_cfg_;
  float eps_ = 1e-5f;
  std::unique_ptr<Threads> th_;
  std::unique_ptr<Tokenizer> tokenizer_;
  std::vector<std::string> special_;
  int base_vocab_ = 0, bos_id_ = -1;
  bool add_bos_ = true;
  std::unique_ptr<TextBackend> text_;
  std::unique_ptr<DurationHead> duration_;
  std::unique_ptr<TimeMlp> time_;
  std::unique_ptr<DitBackend> dit_;
  std::unique_ptr<DecoderBackend> decoder_;
  std::unique_ptr<DacvaeEncoder> encoder_;  // made by the first voice_from_pcm
  int enc_sample_rate_ = 0, enc_hop_ = 0;   // the encoder's side of the codec
  std::unique_ptr<LoudnessMeter> meter_;
  std::unique_ptr<LatentEncoder> speaker_;  // made by the first voice
  detail::Lru<std::string, TextCond> text_cache_;
  detail::Lru<std::pair<int, std::string>, std::vector<float>> caption_cache_;
  std::vector<float> sched_conds_, sched_mix_;
  int sched_steps_ = 0;
  // the utterance in progress
  std::vector<float> x_, block_;
  JobInfo job_;
  Times times_;
  int64_t kept_ = 0, decoded_ = 0, delivered_ = 0;
  int pending_ = 0, pending_at_ = 0;
  bool active_ = false;
};

}  // namespace irn::tts
