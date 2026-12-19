// irodori: implementation of the core API (include/irn/irn_tts.h).  No exception crosses the boundary.
#include "irn/irn_tts.h"
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include "irn/tts/engine.hpp"

namespace tts = irn::tts;

struct irn_tts {
  tts::Engine engine;
  explicit irn_tts(const tts::EngineConfig& c) : engine(c) {}
};

struct irn_voice {
  std::unique_ptr<tts::Voice> v;
};

namespace {

thread_local std::string g_error;

int fail(int code, const char* what) {
  try {
    g_error = what;
  } catch (...) {
  }
  return code;
}

// Runs f; an irn::tts::Error gives its own code, anything else `other`.
template <class F>
int guarded(int other, F&& f) {
  try {
    f();
    return IRN_TTS_OK;
  } catch (const tts::Error& e) {
    return fail(e.code, e.what());
  } catch (const std::bad_alloc&) {
    return fail(other, "out of memory");
  } catch (const std::exception& e) {
    return fail(other, e.what());
  } catch (...) {
    return fail(other, "unknown error");
  }
}

// A string argument: NULL becomes empty; anything that is not UTF-8 is refused here.
std::string text_arg(const char* s, const char* name) {
  std::string out = s ? s : "";
  try {
    (void)tts::utf8_decode(out);
  } catch (const std::exception&) {
    throw tts::Error(tts::kErrArg, std::string(name) + " is not valid UTF-8");
  }
  return out;
}

tts::Request to_request(const irn_request* r) {
  if (!r || r->struct_size != sizeof(irn_request)) throw tts::Error(tts::kErrArg, "bad request (use irn_request_init)");
  if (!r->text) throw tts::Error(tts::kErrArg, "the request has no text");
  tts::Request q;
  q.text = text_arg(r->text, "text");
  q.voice_caption = text_arg(r->voice_caption, "voice_caption");
  q.style_caption = text_arg(r->style_caption, "style_caption");
  q.voice = r->voice ? r->voice->v.get() : nullptr;
  q.seed = r->seed;
  q.duration_scale = r->duration_scale;
  q.seconds = r->seconds;
  q.min_seconds = r->min_seconds;
  q.max_seconds = r->max_seconds;
  q.trim_tail = r->trim_tail != 0;
  q.whole = r->whole != 0;
  return q;
}

}  // namespace

int irn_abi_version(void) { return IRN_TTS_ABI_VERSION; }

const char* irn_backend_name(int32_t backend) { return tts::backend_name(backend); }

int irn_backend_status(int32_t backend, char* reason, size_t reason_size) {
  if (reason && reason_size) reason[0] = '\0';
  if (backend < 0 || backend >= IRN_BACKEND_COUNT) return fail(IRN_TTS_ERR_ARG, "unknown backend");
  if (backend == IRN_BACKEND_CPU) return 1;
  try {
    std::string why;
    if (tts::gpu_backend_status(backend, &why)) return 1;
    if (reason && reason_size) std::snprintf(reason, reason_size, "%s", why.c_str());
  } catch (...) {
    if (reason && reason_size) std::snprintf(reason, reason_size, "the backend could not be examined");
  }
  return 0;
}

int irn_set_backend_dir(const char* dir) {
  return guarded(IRN_TTS_ERR_ARG, [&] { tts::set_backend_dir(text_arg(dir, "dir")); });
}

int irn_probe_model(const char* model_path, irn_model_info* info) {
  if (!model_path || !info) return fail(IRN_TTS_ERR_ARG, "null argument");
  return guarded(IRN_TTS_ERR_LOAD, [&] {
    const tts::ModelInfo m = tts::classify_model(tts::SafeHeader::read(model_path));
    *info = irn_model_info{};
    info->kind = m.kind;
    info->supported = m.supported;
    info->steps = m.supported ? m.steps : 0;
    info->latent_dim = m.latent_dim;
    info->has_speaker = m.speaker;
    info->has_voice_caption = m.voice_caption;
    info->has_style_caption = m.style_caption;
    info->has_duration = m.duration;
    info->max_text_tokens = m.max_text_tokens;
    info->max_caption_tokens = m.max_voice_tokens > m.max_style_tokens ? m.max_voice_tokens : m.max_style_tokens;
    info->max_ref_seconds = m.max_ref_seconds;
  });
}

void irn_tts_config_init(irn_tts_config* c) {
  if (!c) return;
  *c = irn_tts_config{};
  c->struct_size = sizeof(irn_tts_config);
  c->backend = IRN_BACKEND_CPU;
  c->gpu_device = -1;
  c->spin_us = -1;
  c->short_frames = -1;
}

int irn_tts_create(const irn_tts_config* c, irn_tts** out) {
  if (out) *out = nullptr;
  if (!c || !out || c->struct_size != sizeof(irn_tts_config)) return fail(IRN_TTS_ERR_ARG, "bad config (use irn_tts_config_init)");
  if (!c->model_path || !c->codec_path) return fail(IRN_TTS_ERR_ARG, "model_path and codec_path are required");
  if (c->n_cpu_affinity < 0 || (c->n_cpu_affinity > 0 && !c->cpu_affinity)) return fail(IRN_TTS_ERR_ARG, "bad cpu_affinity");
  return guarded(IRN_TTS_ERR_LOAD, [&] {
    tts::EngineConfig e;
    e.model_path = c->model_path;
    e.tokenizer_dir = c->tokenizer_dir ? c->tokenizer_dir : "";
    e.codec_path = c->codec_path;
    e.backend = c->backend;
    e.gpu_device = c->gpu_device;
    e.threads = c->threads;
    e.cpus.assign(c->cpu_affinity, c->cpu_affinity + c->n_cpu_affinity);
    e.spin_us = c->spin_us;
    e.max_seconds = c->max_seconds;
    e.cache_size = c->cache_size;
    e.short_frames = c->short_frames;
    e.max_context_tokens = c->max_context_tokens;
    *out = new irn_tts(e);
  });
}

void irn_tts_destroy(irn_tts* t) { delete t; }

int irn_tts_get_info(const irn_tts* t, irn_tts_info* info) {
  if (!t || !info) return fail(IRN_TTS_ERR_ARG, "null argument");
  const tts::Engine& e = t->engine;
  *info = irn_tts_info{};
  info->backend = e.backend;
  info->model_kind = e.model.kind;
  info->steps = e.model.steps;
  info->sample_rate = e.sample_rate;
  info->hop = e.hop;
  info->frames_per_second = tts::kFramesPerSecond;
  info->latent_dim = e.latent_dim;
  info->max_frames = e.max_frames;
  info->max_seconds = float(e.max_frames) / float(tts::kFramesPerSecond);
  info->threads = e.threads;
  info->has_speaker = e.model.speaker;
  info->has_voice_caption = e.model.voice_caption;
  info->has_style_caption = e.model.style_caption;
  info->has_duration = e.model.duration;
  info->max_text_tokens = e.model.max_text_tokens;
  info->max_caption_tokens =
      e.model.max_voice_tokens > e.model.max_style_tokens ? e.model.max_voice_tokens : e.model.max_style_tokens;
  info->max_context_tokens = e.max_context_tokens;
  info->max_ref_seconds = e.model.max_ref_seconds;
  info->max_block_samples = e.block_samples();
  info->codec_id = e.codec_fingerprint;
  info->load_ms = e.load_ms;
  return IRN_TTS_OK;
}

int irn_voice_from_pcm(irn_tts* t, const float* pcm, int64_t n, int32_t sample_rate, int32_t channels, irn_voice** out) {
  if (out) *out = nullptr;
  if (!t || !out) return fail(IRN_TTS_ERR_ARG, "null argument");
  return guarded(IRN_TTS_ERR_RUN, [&] {
    auto v = std::make_unique<irn_voice>();
    v->v = t->engine.voice_from_pcm(pcm, n, sample_rate, channels);
    *out = v.release();
  });
}

int irn_voice_save(const irn_voice* voice, void* buf, size_t cap, size_t* size) {
  if (!voice || !voice->v || !size) return fail(IRN_TTS_ERR_ARG, "null argument");
  return guarded(IRN_TTS_ERR_RUN, [&] {
    const size_t need = 64 + voice->v->latent.size() * sizeof(float);
    *size = need;
    if (!buf && cap == 0) return;  // size query
    if (!buf || cap < need)
      throw tts::Error(tts::kErrBuffer, "the buffer is too small for the voice: " + std::to_string(need) + " bytes are needed");
    const std::vector<uint8_t> blob = tts::Engine::voice_save(*voice->v);
    std::memcpy(buf, blob.data(), blob.size());
  });
}

int irn_voice_load(irn_tts* t, const void* buf, size_t size, irn_voice** out) {
  if (out) *out = nullptr;
  if (!t || !buf || !out) return fail(IRN_TTS_ERR_ARG, "null argument");
  return guarded(IRN_TTS_ERR_RUN, [&] {
    auto v = std::make_unique<irn_voice>();
    v->v = t->engine.voice_load(buf, size);
    *out = v.release();
  });
}

int irn_voice_get_info(const irn_voice* voice, irn_voice_info* info) {
  if (!voice || !voice->v || !info) return fail(IRN_TTS_ERR_ARG, "null argument");
  const tts::Voice& v = *voice->v;
  *info = irn_voice_info{};
  info->frames = v.frames;
  info->tokens = v.tokens;
  info->seconds = v.sample_rate > 0 ? float(double(v.frames) * double(v.hop) / double(v.sample_rate)) : 0.0f;
  info->truncated = v.cut;
  info->encode_ms = v.encode_ms;
  info->speaker_ms = v.speaker_ms;
  return IRN_TTS_OK;
}

void irn_voice_destroy(irn_voice* voice) { delete voice; }

void irn_request_init(irn_request* r) {
  if (!r) return;
  *r = irn_request{};
  r->struct_size = sizeof(irn_request);
  r->duration_scale = 1.0f;
  r->min_seconds = 0.5f;
  r->trim_tail = 1;
}

int irn_tts_predict(irn_tts* t, const irn_request* request, float* seconds) {
  if (!t || !seconds) return fail(IRN_TTS_ERR_ARG, "null argument");
  return guarded(IRN_TTS_ERR_RUN, [&] { *seconds = t->engine.predict(to_request(request)); });
}

int irn_tts_begin(irn_tts* t, const irn_request* request, irn_job_info* info) {
  if (!t) return fail(IRN_TTS_ERR_ARG, "null argument");
  return guarded(IRN_TTS_ERR_RUN, [&] {
    const tts::JobInfo j = t->engine.begin(to_request(request));
    if (!info) return;
    *info = irn_job_info{};
    info->total_samples = j.total_samples;
    info->sample_rate = t->engine.sample_rate;
    info->frames = j.frames;
    info->text_tokens = j.text_tokens;
    info->trimmed = j.trimmed;
    info->predicted_frames = j.predicted_frames;
    info->seconds = float(double(j.total_samples) / double(t->engine.sample_rate));
  });
}

int irn_tts_read(irn_tts* t, float* out, int32_t cap, int32_t* n_out, int32_t* done) {
  if (n_out) *n_out = 0;
  if (done) *done = 0;
  if (!t) return fail(IRN_TTS_ERR_ARG, "null argument");
  return guarded(IRN_TTS_ERR_RUN, [&] {
    bool finished = false;
    const int n = t->engine.read(out, cap, finished);
    if (n_out) *n_out = n;
    if (done) *done = finished ? 1 : 0;
  });
}

int irn_tts_cancel(irn_tts* t) {
  if (!t) return fail(IRN_TTS_ERR_ARG, "null argument");
  t->engine.cancel();
  return IRN_TTS_OK;
}

int irn_tts_get_times(const irn_tts* t, irn_times* times) {
  if (!t || !times) return fail(IRN_TTS_ERR_ARG, "null argument");
  return guarded(IRN_TTS_ERR_RUN, [&] {
    const tts::Times s = const_cast<irn_tts*>(t)->engine.times();
    *times = irn_times{};
    times->text_ms = s.text_ms;
    times->conditions_ms = s.conditions_ms;
    times->duration_ms = s.duration_ms;
    times->context_ms = s.context_ms;
    times->sample_ms = s.sample_ms;
    times->begin_ms = s.begin_ms;
    times->first_block_ms = s.first_block_ms;
    times->decode_ms = s.decode_ms;
    times->blocks = s.blocks;
  });
}

int irn_tts_tokenize(irn_tts* t, const char* text, int32_t kind, int32_t* ids, int32_t cap, int32_t* n) {
  if (!t || !text || !n || cap < 0 || (cap > 0 && !ids)) return fail(IRN_TTS_ERR_ARG, "null argument");
  return guarded(IRN_TTS_ERR_RUN, [&] {
    const std::vector<int32_t> v = t->engine.tokenize(text_arg(text, "text"), kind);
    *n = int32_t(v.size());
    if (!ids && cap == 0) return;
    if (size_t(cap) < v.size())
      throw tts::Error(tts::kErrBuffer, "the buffer is too small for the token ids: " + std::to_string(v.size()) + " are needed");
    if (!v.empty()) std::memcpy(ids, v.data(), v.size() * sizeof(int32_t));
  });
}

const char* irn_tts_last_error(const irn_tts*) { return g_error.c_str(); }
