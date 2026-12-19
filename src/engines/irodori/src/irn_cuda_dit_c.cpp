// irodori: C API の実装 (CUDA 版 DiT)。libirn_cuda.so に入る (tools/build_cuda.sh)。
#include "irn/irn_cuda_dit.h"
#include <algorithm>
#include <cstdio>
#include "irn/cuda/dit_cuda.hpp"

using irn::cuda::DitCuda;

static thread_local std::string g_err;

static int fail(int code, const char* what) {
  try {
    g_err = what;
  } catch (...) {
  }
  return code;
}

struct irn_cuda_dit {
  std::unique_ptr<DitCuda> dit;
};

void irn_cuda_dit_config_init(irn_cuda_dit_config* c) {
  if (!c) return;
  *c = irn_cuda_dit_config{};
  c->struct_size = sizeof(irn_cuda_dit_config);
  const irn::cuda::DitCudaOptions def;
  c->max_frames = def.max_frames;
  c->max_ctx = def.max_ctx;
  c->norm_eps = def.eps;
  c->preallocate = def.preallocate;
  c->warmup = def.warmup;
}

int irn_cuda_dit_create(const irn_cuda_dit_config* c, irn_cuda_dit** out) {
  if (!c || !out || c->struct_size != sizeof(irn_cuda_dit_config)) return fail(IRN_CUDA_ERR_ARG, "bad config");
  if (c->n_tensors < 1 || !c->names || !c->data || !c->shape || !c->ndim) return fail(IRN_CUDA_ERR_ARG, "no tensors");
  if (c->max_frames < 1 || c->max_ctx < 1) return fail(IRN_CUDA_ERR_ARG, "bad max_frames / max_ctx");
  try {
    irn::cuda::Weights w;
    for (int i = 0; i < c->n_tensors; ++i) {
      if (!c->names[i] || !c->data[i] || c->ndim[i] < 1 || c->ndim[i] > 4) return fail(IRN_CUDA_ERR_ARG, "bad tensor");
      irn::cuda::TensorView t;
      t.data = c->data[i];
      t.shape.assign(c->shape[i], c->shape[i] + c->ndim[i]);
      w[c->names[i]] = std::move(t);
    }
    irn::cuda::DitCudaOptions o;
    o.max_frames = c->max_frames;
    o.max_ctx = c->max_ctx;
    o.eps = c->norm_eps;
    o.preallocate = c->preallocate != 0;
    o.warmup = c->warmup != 0;
    o.profile = c->profile != 0;
    auto d = std::make_unique<irn_cuda_dit>();
    d->dit = std::make_unique<DitCuda>(w, o);
    *out = d.release();
    return IRN_CUDA_OK;
  } catch (const std::exception& e) {
    return fail(IRN_CUDA_ERR_LOAD, e.what());
  } catch (...) {
    return fail(IRN_CUDA_ERR_LOAD, "unknown error");
  }
}

int irn_cuda_dit_get_info(const irn_cuda_dit* d, irn_cuda_dit_info* info) {
  if (!d || !info) return fail(IRN_CUDA_ERR_ARG, "null argument");
  const DitCuda& m = *d->dit;
  info->dim = m.dim;
  info->heads = m.heads;
  info->layers = m.layers;
  info->latent_dim = m.latent;
  info->out_dim = m.out_dim;
  info->max_frames = m.opt.max_frames;
  info->max_ctx = m.opt.max_ctx;
  info->mix_dim = m.mix_n;
  for (int i = 0; i < DitCuda::kCtx; ++i) info->ctx_dim[i] = m.ctx_dim[i];
  info->device_bytes = int64_t(m.device_bytes);
  info->create_ms = m.create_ms;
  return IRN_CUDA_OK;
}

#define IRN_CUDA_GUARD(body)                         \
  try {                                              \
    body;                                            \
    return IRN_CUDA_OK;                              \
  } catch (const std::exception& e) {                \
    return fail(IRN_CUDA_ERR_RUN, e.what());         \
  } catch (...) {                                    \
    return fail(IRN_CUDA_ERR_RUN, "unknown error");  \
  }

int irn_cuda_dit_set_context(irn_cuda_dit* d, const float* const* states, const int32_t* n, const float* prefix_pos,
                             float target_start) {
  if (!d || !states || !n) return fail(IRN_CUDA_ERR_ARG, "null argument");
  int cnt[DitCuda::kCtx];
  for (int i = 0; i < DitCuda::kCtx; ++i) {
    cnt[i] = n[i];
    if (n[i] < 0 || (n[i] > 0 && !states[i])) return fail(IRN_CUDA_ERR_ARG, "bad context");
  }
  if (n[DitCuda::kCtx - 1] > 0 && !prefix_pos) return fail(IRN_CUDA_ERR_ARG, "prefix positions missing");
  IRN_CUDA_GUARD(d->dit->set_context(states, cnt, prefix_pos, target_start))
}

int irn_cuda_dit_context_reused(const irn_cuda_dit* d) { return d ? d->dit->ctx_reused : 0; }

int irn_cuda_dit_velocity(irn_cuda_dit* d, const float* x, int32_t frames, const float* cond, float* out) {
  if (!d || !x || !cond || !out) return fail(IRN_CUDA_ERR_ARG, "null argument");
  IRN_CUDA_GUARD(d->dit->velocity(x, frames, cond, out))
}

int irn_cuda_dit_sample(irn_cuda_dit* d, const float* noise, int32_t frames, const float* conds, const float* mix,
                        int32_t steps, float* out) {
  if (!d || !noise || !conds || !mix) return fail(IRN_CUDA_ERR_ARG, "null argument");
  IRN_CUDA_GUARD(d->dit->sample(noise, frames, conds, mix, steps, out))
}

int irn_cuda_dit_latent_device(const irn_cuda_dit* d, void** latent, int32_t* frames, void** stream) {
  if (!d) return fail(IRN_CUDA_ERR_ARG, "null argument");
  int f = 0;
  void* p = d->dit->latent_device(&f);
  if (latent) *latent = p;
  if (frames) *frames = f;
  if (stream) *stream = d->dit->stream();
  return p ? IRN_CUDA_OK : fail(IRN_CUDA_ERR_RUN, "no sample result yet");
}

int irn_cuda_dit_report(irn_cuda_dit* d, char* buf, int32_t cap) {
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

void irn_cuda_dit_profile_reset(irn_cuda_dit* d) {
  if (d) d->dit->profile_reset();
}

int irn_cuda_dit_gpu_memory(double* used_mib, double* total_mib) {
  size_t f = 0, t = 0;
  if (cudaMemGetInfo(&f, &t) != cudaSuccess) return fail(IRN_CUDA_ERR_RUN, "cudaMemGetInfo failed");
  if (used_mib) *used_mib = double(t - f) / 1048576.0;
  if (total_mib) *total_mib = double(t) / 1048576.0;
  return IRN_CUDA_OK;
}

const char* irn_cuda_dit_last_error(void) { return g_err.c_str(); }

void irn_cuda_dit_destroy(irn_cuda_dit* d) { delete d; }

// ライブラリの中だけで使う (irn_cuda_text_c.cpp): DiT のストリームと cuBLAS のハンドルを共用するため
irn::cuda::Context* irn_cuda_dit_context_internal(irn_cuda_dit* d);
irn::cuda::Context* irn_cuda_dit_context_internal(irn_cuda_dit* d) { return d ? &d->dit->context() : nullptr; }
