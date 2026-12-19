// irodori: C API の実装 (Direct3D 12 版 DiT)。irn_dx.dll になる (tools/build_dx.sh)。
#include "irn/irn_dx_dit.h"
#include <algorithm>
#include <cstdio>
#include "irn/dx/dit_dx.hpp"

using irn::dx::DitDx;

static thread_local std::string g_err;

static int fail(int code, const char* what) {
  try {
    g_err = what;
  } catch (...) {
  }
  return code;
}

struct irn_dx_dit {
  std::unique_ptr<DitDx> dit;
};

void irn_dx_dit_config_init(irn_dx_dit_config* c) {
  if (!c) return;
  *c = irn_dx_dit_config{};
  c->struct_size = sizeof(irn_dx_dit_config);
  const irn::dx::DitDxOptions def;
  c->max_frames = def.max_frames;
  c->max_ctx = def.max_ctx;
  c->norm_eps = def.eps;
  c->preallocate = def.preallocate;
  c->warmup = def.warmup;
  c->adapter = def.adapter;
}

int irn_dx_dit_create(const irn_dx_dit_config* c, irn_dx_dit** out) {
  if (!c || !out || c->struct_size != sizeof(irn_dx_dit_config)) return fail(IRN_DX_ERR_ARG, "bad config");
  if (c->n_tensors < 1 || !c->names || !c->data || !c->shape || !c->ndim) return fail(IRN_DX_ERR_ARG, "no tensors");
  if (c->max_frames < 1 || c->max_ctx < 1) return fail(IRN_DX_ERR_ARG, "bad max_frames / max_ctx");
  try {
    irn::dx::Weights w;
    for (int i = 0; i < c->n_tensors; ++i) {
      if (!c->names[i] || !c->data[i] || c->ndim[i] < 1 || c->ndim[i] > 4) return fail(IRN_DX_ERR_ARG, "bad tensor");
      irn::dx::TensorView t;
      t.data = c->data[i];
      t.shape.assign(c->shape[i], c->shape[i] + c->ndim[i]);
      w[c->names[i]] = std::move(t);
    }
    irn::dx::DitDxOptions o;
    o.max_frames = c->max_frames;
    o.max_ctx = c->max_ctx;
    o.eps = c->norm_eps;
    o.preallocate = c->preallocate != 0;
    o.warmup = c->warmup != 0;
    o.profile = c->profile != 0;
    o.adapter = c->adapter;
    auto d = std::make_unique<irn_dx_dit>();
    d->dit = std::make_unique<DitDx>(w, o);
    *out = d.release();
    return IRN_DX_OK;
  } catch (const std::exception& e) {
    return fail(IRN_DX_ERR_LOAD, e.what());
  } catch (...) {
    return fail(IRN_DX_ERR_LOAD, "unknown error");
  }
}

int irn_dx_dit_get_info(const irn_dx_dit* d, irn_dx_dit_info* info) {
  if (!d || !info) return fail(IRN_DX_ERR_ARG, "null argument");
  const DitDx& m = *d->dit;
  info->dim = m.dim;
  info->heads = m.heads;
  info->layers = m.layers;
  info->latent_dim = m.latent;
  info->out_dim = m.out_dim;
  info->max_frames = m.opt.max_frames;
  info->max_ctx = m.opt.max_ctx;
  info->mix_dim = m.mix_n;
  for (int i = 0; i < DitDx::kCtx; ++i) info->ctx_dim[i] = m.ctx_dim[i];
  info->device_bytes = int64_t(m.device_bytes);
  info->create_ms = m.create_ms;
  info->shader_ms = m.shader_ms;
  std::snprintf(info->adapter, sizeof(info->adapter), "%s", d->dit->context().adapter_name.c_str());
  return IRN_DX_OK;
}

#define IRN_DX_GUARD(body)                         \
  try {                                              \
    body;                                            \
    return IRN_DX_OK;                              \
  } catch (const std::exception& e) {                \
    return fail(IRN_DX_ERR_RUN, e.what());         \
  } catch (...) {                                    \
    return fail(IRN_DX_ERR_RUN, "unknown error");  \
  }

int irn_dx_dit_set_context(irn_dx_dit* d, const float* const* states, const int32_t* n, const float* prefix_pos,
                             float target_start) {
  if (!d || !states || !n) return fail(IRN_DX_ERR_ARG, "null argument");
  int cnt[DitDx::kCtx];
  for (int i = 0; i < DitDx::kCtx; ++i) {
    cnt[i] = n[i];
    if (n[i] < 0 || (n[i] > 0 && !states[i])) return fail(IRN_DX_ERR_ARG, "bad context");
  }
  if (n[DitDx::kCtx - 1] > 0 && !prefix_pos) return fail(IRN_DX_ERR_ARG, "prefix positions missing");
  IRN_DX_GUARD(d->dit->set_context(states, cnt, prefix_pos, target_start))
}

int irn_dx_dit_context_reused(const irn_dx_dit* d) { return d ? d->dit->ctx_reused : 0; }

int irn_dx_dit_velocity(irn_dx_dit* d, const float* x, int32_t frames, const float* cond, float* out) {
  if (!d || !x || !cond || !out) return fail(IRN_DX_ERR_ARG, "null argument");
  IRN_DX_GUARD(d->dit->velocity(x, frames, cond, out))
}

int irn_dx_dit_sample(irn_dx_dit* d, const float* noise, int32_t frames, const float* conds, const float* mix,
                        int32_t steps, float* out) {
  if (!d || !noise || !conds || !mix) return fail(IRN_DX_ERR_ARG, "null argument");
  IRN_DX_GUARD(d->dit->sample(noise, frames, conds, mix, steps, out))
}

int irn_dx_dit_latent_device(irn_dx_dit* d, void** resource, int32_t* frames, void** device) {
  if (!d) return fail(IRN_DX_ERR_ARG, "null argument");
  int f = 0;
  irn::dx::DevBuf* p = d->dit->latent_device(&f);
  if (resource) *resource = p ? p->res.get() : nullptr;
  if (frames) *frames = f;
  if (device) *device = d->dit->context().dev.get();
  return p ? IRN_DX_OK : fail(IRN_DX_ERR_RUN, "no sample result yet");
}

int irn_dx_dit_report(irn_dx_dit* d, char* buf, int32_t cap) {
  if (!d || !buf || cap < 1) return 0;
  try {
    const std::string s = d->dit->report();
    const int n = int(std::min<size_t>(s.size(), size_t(cap) - 1));
    std::memcpy(buf, s.data(), size_t(n));
    buf[n] = 0;
    return n;
  } catch (...) {
    buf[0] = 0;
    return 0;
  }
}

void irn_dx_dit_profile_reset(irn_dx_dit* d) {
  if (d) d->dit->profile_reset();
}

int irn_dx_dit_latent_handle(irn_dx_dit* d, void** handle, int32_t* frames) {
  if (!d || !handle) return fail(IRN_DX_ERR_ARG, "null argument");
  int f = 0;
  irn::dx::DevBuf* p = d->dit->latent_device(&f);
  *handle = p;
  if (frames) *frames = f;
  return p ? IRN_DX_OK : fail(IRN_DX_ERR_RUN, "no sample result yet");
}

int irn_dx_dit_gpu_memory(const irn_dx_dit* d, double* used_mib, double* budget_mib) {
  if (!d) return fail(IRN_DX_ERR_ARG, "null argument");
  uint64_t used = 0, budget = 0;
  if (!d->dit->context().video_memory(&used, &budget)) return fail(IRN_DX_ERR_RUN, "QueryVideoMemoryInfo failed");
  if (used_mib) *used_mib = double(used) / 1048576.0;
  if (budget_mib) *budget_mib = double(budget) / 1048576.0;
  return IRN_DX_OK;
}

int irn_dx_dit_counters(const irn_dx_dit* d, int64_t* flushes, int64_t* dispatches) {
  if (!d) return fail(IRN_DX_ERR_ARG, "null argument");
  if (flushes) *flushes = d->dit->context().flushes;
  if (dispatches) *dispatches = d->dit->context().dispatches;
  return IRN_DX_OK;
}

const char* irn_dx_dit_last_error(void) { return g_err.c_str(); }

void irn_dx_dit_destroy(irn_dx_dit* d) { delete d; }

// ライブラリの中だけで使う (次の段階のテキスト側・復号): DiT のデバイスとコマンドリストを共用するため
irn::dx::Context* irn_dx_dit_context_internal(irn_dx_dit* d);
irn::dx::Context* irn_dx_dit_context_internal(irn_dx_dit* d) { return d ? &d->dit->context() : nullptr; }
