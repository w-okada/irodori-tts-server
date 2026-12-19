// irodori: C API の実装 (Metal 版 DACVAE デコーダ)。libirn_metal.dylib に入る。
#include "irn/irn_metal_dec.h"
#include <algorithm>
#include "irn/metal/dec_metal.hpp"

using irn::metal::DecMetal;

static thread_local std::string g_dec_err;

static int dec_fail(int code, const char* what) {
  try {
    g_dec_err = what;
  } catch (...) {
  }
  return code;
}

struct irn_metal_dec {
  std::unique_ptr<DecMetal> dec;
};

void irn_metal_dec_config_init(irn_metal_dec_config* c) {
  if (!c) return;
  *c = irn_metal_dec_config{};
  c->struct_size = sizeof(irn_metal_dec_config);
  const irn::metal::DecOptions def;
  c->max_frames = def.max_frames;
  c->window = def.window;
  c->stream_first = def.stream_first;
  c->preallocate = def.preallocate;
  c->warmup = def.warmup;
  c->adapter = def.adapter;
}

int irn_metal_dec_create(const irn_metal_dec_config* c, irn_metal_dec** out) {
  if (!c || !out || c->struct_size != sizeof(irn_metal_dec_config)) return dec_fail(IRN_METAL_DEC_ERR_ARG, "bad config");
  if (!c->weights_path) return dec_fail(IRN_METAL_DEC_ERR_ARG, "weights_path is null");
  if (c->max_frames < 1 || c->window < 1) return dec_fail(IRN_METAL_DEC_ERR_ARG, "bad max_frames / window");
  try {
    irn::metal::DecOptions o;
    o.max_frames = c->max_frames;
    o.window = c->window;
    o.stream_first = c->stream_first;
    o.preallocate = c->preallocate != 0;
    o.warmup = c->warmup != 0;
    o.profile = c->profile != 0;
    o.adapter = c->adapter;
    auto d = std::make_unique<irn_metal_dec>();
    d->dec = std::make_unique<DecMetal>(c->weights_path, o);
    *out = d.release();
    return IRN_METAL_DEC_OK;
  } catch (const std::exception& e) {
    return dec_fail(IRN_METAL_DEC_ERR_LOAD, e.what());
  } catch (...) {
    return dec_fail(IRN_METAL_DEC_ERR_LOAD, "unknown error");
  }
}

int irn_metal_dec_get_info(const irn_metal_dec* d, irn_metal_dec_info* info) {
  if (!d || !info) return dec_fail(IRN_METAL_DEC_ERR_ARG, "null argument");
  DecMetal& m = *d->dec;
  info->sample_rate = m.sample_rate;
  info->hop = m.hop;
  info->latent_dim = m.latent_dim;
  info->max_frames = m.opt.max_frames;
  info->window = m.opt.window;
  info->halo = m.halo;
  info->weight_bytes = int64_t(m.weight_bytes);
  info->work_bytes = int64_t(m.work_bytes);
  info->weights_ms = m.weights_ms;
  info->upload_ms = m.upload_ms;
  info->warm_ms = m.warm_ms;
  info->total_ms = m.total_ms;
  info->device_ms = m.device_ms;
  info->shared = m.shared_device ? 1 : 0;
  std::snprintf(info->adapter, sizeof info->adapter, "%s", m.adapter_name().c_str());
  return IRN_METAL_DEC_OK;
}

int irn_metal_dec_get_timing(const irn_metal_dec* d, irn_metal_dec_timing* t) {
  if (!d || !t) return dec_fail(IRN_METAL_DEC_ERR_ARG, "null argument");
  const DecMetal& m = *d->dec;
  t->upload_ms = m.t_upload;
  t->enqueue_ms = m.t_enqueue;
  t->sync_ms = m.t_sync;
  t->copy_ms = m.t_copy;
  t->runs = m.last_runs;
  return IRN_METAL_DEC_OK;
}

#define IRN_METAL_DEC_GUARD(body)                         \
  try {                                                  \
    body;                                                \
  } catch (const std::exception& e) {                    \
    return dec_fail(IRN_METAL_DEC_ERR_RUN, e.what());     \
  } catch (...) {                                        \
    return dec_fail(IRN_METAL_DEC_ERR_RUN, "unknown error"); \
  }

static int check_decode_args(const irn_metal_dec* d, const void* z, int32_t frames, const float* audio, int64_t cap) {
  if (!d || !z || !audio) return dec_fail(IRN_METAL_DEC_ERR_ARG, "null argument");
  if (frames < 1 || frames > d->dec->opt.max_frames) return dec_fail(IRN_METAL_DEC_ERR_ARG, "frame count out of range");
  if (cap < int64_t(frames) * d->dec->hop) return dec_fail(IRN_METAL_DEC_ERR_ARG, "audio buffer too small");
  return IRN_METAL_DEC_OK;
}

int irn_metal_dec_decode(irn_metal_dec* d, const float* z, int32_t frames, float* audio, int64_t audio_cap) {
  if (const int rc = check_decode_args(d, z, frames, audio, audio_cap)) return rc;
  IRN_METAL_DEC_GUARD(d->dec->decode(z, frames, audio))
  return IRN_METAL_DEC_OK;
}

int irn_metal_dec_decode_device(irn_metal_dec* d, void* z_buf, int32_t frames, float* audio, int64_t audio_cap) {
  if (const int rc = check_decode_args(d, z_buf, frames, audio, audio_cap)) return rc;
  IRN_METAL_DEC_GUARD(d->dec->decode_device(static_cast<irn::metal::DevBuf*>(z_buf), 0, frames, audio))
  return IRN_METAL_DEC_OK;
}
int irn_metal_dec_stream_begin(irn_metal_dec* d, const float* z, int32_t frames) {
  if (!d || !z) return dec_fail(IRN_METAL_DEC_ERR_ARG, "null argument");
  if (frames < 1 || frames > d->dec->opt.max_frames) return dec_fail(IRN_METAL_DEC_ERR_ARG, "frame count out of range");
  IRN_METAL_DEC_GUARD(d->dec->stream_begin(z, frames))
  return IRN_METAL_DEC_OK;
}

int64_t irn_metal_dec_stream_next(const irn_metal_dec* d) { return d ? d->dec->stream_next_samples() : 0; }

int64_t irn_metal_dec_stream_read(irn_metal_dec* d, float* audio, int64_t audio_cap) {
  if (!d || !audio) return dec_fail(IRN_METAL_DEC_ERR_ARG, "null argument");
  IRN_METAL_DEC_GUARD(return d->dec->stream_read(audio, audio_cap))
}

int irn_metal_dec_report(irn_metal_dec* d, char* buf, int32_t cap) {
  if (!d || !buf || cap < 1) return 0;
  try {
    const std::string s = d->dec->report();
    const int n = int(std::min<size_t>(s.size(), size_t(cap) - 1));
    std::memcpy(buf, s.data(), size_t(n));
    buf[n] = 0;
    return n;
  } catch (...) {
    buf[0] = 0;
    return 0;
  }
}

void irn_metal_dec_profile_reset(irn_metal_dec* d) {
  if (d) d->dec->profile_reset();
}

int irn_metal_dec_gpu_memory(irn_metal_dec* d, double* used_mib, double* budget_mib) {
  if (!d) return dec_fail(IRN_METAL_DEC_ERR_ARG, "null argument");
  uint64_t used = 0, budget = 0;
  if (!d->dec->context().video_memory(&used, &budget)) return dec_fail(IRN_METAL_DEC_ERR_RUN, "QueryVideoMemoryInfo failed");
  if (used_mib) *used_mib = double(used) / 1048576.0;
  if (budget_mib) *budget_mib = double(budget) / 1048576.0;
  return IRN_METAL_DEC_OK;
}
const char* irn_metal_dec_last_error(void) { return g_dec_err.c_str(); }

void irn_metal_dec_destroy(irn_metal_dec* d) { delete d; }
