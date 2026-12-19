// irodori: C API の実装 (CUDA 版のテキスト側)。libirn_cuda.so に DiT (irn_cuda_dit_c.cpp) と一緒に入る。
#include "irn/irn_cuda_text.h"
#include <algorithm>
#include "irn/cuda/text_cuda.hpp"

using irn::cuda::TextCuda;

#ifdef IRN_CUDA_WITH_DIT
struct irn_cuda_dit;
// irn_cuda_dit_c.cpp にある (ライブラリの外には見せない)
irn::cuda::Context* irn_cuda_dit_context_internal(irn_cuda_dit* d);
#endif

static thread_local std::string g_err;

static int fail(int code, const char* what) {
  try {
    g_err = what;
  } catch (...) {
  }
  return code;
}

struct irn_cuda_text {
  std::unique_ptr<TextCuda> text;
};

void irn_cuda_text_config_init(irn_cuda_text_config* c) {
  if (!c) return;
  *c = irn_cuda_text_config{};
  c->struct_size = sizeof(irn_cuda_text_config);
  const irn::cuda::TextCudaOptions def;
  c->heads = def.bert.heads;
  c->window = def.bert.window;
  c->theta_global = def.bert.theta_global;
  c->theta_local = def.bert.theta_local;
  c->bert_eps = def.bert.eps;
  c->norm_eps = def.eps;
  c->max_text = def.max_text;
  c->max_caption = def.max_caption;
  c->caption = def.caption;
  c->duration = def.duration;
  c->warmup = def.warmup;
}

int irn_cuda_text_create(const irn_cuda_text_config* c, irn_cuda_text** out) {
  if (!c || !out || c->struct_size != sizeof(irn_cuda_text_config)) return fail(IRN_CUDA_ERR_ARG, "bad config");
  if (c->n_tensors < 1 || !c->names || !c->data || !c->shape || !c->ndim) return fail(IRN_CUDA_ERR_ARG, "no tensors");
  if (c->layers < 1 || !c->local || c->heads < 1 || c->window < 0) return fail(IRN_CUDA_ERR_ARG, "bad backbone settings");
  if (c->max_text < 1 || c->max_caption < 1) return fail(IRN_CUDA_ERR_ARG, "bad max_text / max_caption");
  try {
    irn::cuda::Weights w;
    for (int i = 0; i < c->n_tensors; ++i) {
      if (!c->names[i] || !c->data[i] || c->ndim[i] < 1 || c->ndim[i] > 4) return fail(IRN_CUDA_ERR_ARG, "bad tensor");
      irn::cuda::TensorView t;
      t.data = c->data[i];
      t.shape.assign(c->shape[i], c->shape[i] + c->ndim[i]);
      w[c->names[i]] = std::move(t);
    }
    irn::cuda::TextCudaOptions o;
    const auto& wi = irn::cuda::tensor(w, "pretrained_text_backbone.backbone.layers.0.mlp.Wi.weight");
    if (wi.shape.size() != 2) return fail(IRN_CUDA_ERR_ARG, "bad Wi");
    o.bert.hidden = int(wi.shape[1]);
    o.bert.inter = int(wi.shape[0] / 2);
    o.bert.heads = c->heads;
    o.bert.eps = c->bert_eps;
    o.bert.window = c->window;
    o.bert.theta_global = c->theta_global;
    o.bert.theta_local = c->theta_local;
    o.bert.local.assign(c->local, c->local + c->layers);
    o.eps = c->norm_eps;
    o.max_text = c->max_text;
    o.max_caption = c->max_caption;
    o.caption = c->caption != 0;
    o.duration = c->duration != 0;
    o.warmup = c->warmup != 0;
    o.profile = c->profile != 0;
    irn::cuda::Context* shared = nullptr;
    if (c->share_dit) {
#ifdef IRN_CUDA_WITH_DIT
      shared = irn_cuda_dit_context_internal(static_cast<irn_cuda_dit*>(c->share_dit));
#else
      return fail(IRN_CUDA_ERR_ARG, "share_dit: this library has no DiT");
#endif
    }
    auto t = std::make_unique<irn_cuda_text>();
    t->text = std::make_unique<TextCuda>(w, o, shared);
    *out = t.release();
    return IRN_CUDA_OK;
  } catch (const std::exception& e) {
    return fail(IRN_CUDA_ERR_LOAD, e.what());
  } catch (...) {
    return fail(IRN_CUDA_ERR_LOAD, "unknown error");
  }
}

int irn_cuda_text_get_info(const irn_cuda_text* t, irn_cuda_text_info* info) {
  if (!t || !info) return fail(IRN_CUDA_ERR_ARG, "null argument");
  const TextCuda& m = *t->text;
  info->hidden = m.hidden;
  info->heads = m.opt.bert.heads;
  info->layers = int(m.opt.bert.local.size());
  info->inter = m.opt.bert.inter;
  info->text_dim = m.text_dim;
  info->caption_dim = m.caption_dim;
  info->dur_dim = m.dur_dim;
  info->dur_blocks = m.dur_blocks;
  info->max_text = m.opt.max_text;
  info->max_caption = m.opt.max_caption;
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

int irn_cuda_text_encode(irn_cuda_text* t, int32_t kind, const int64_t* ids, int32_t n, float* out) {
  if (!t || !ids) return fail(IRN_CUDA_ERR_ARG, "null argument");
  IRN_CUDA_GUARD(t->text->encode(kind, ids, n, out))
}

int irn_cuda_text_backbone(irn_cuda_text* t, int32_t kind, const int64_t* ids, int32_t n, float* out) {
  if (!t || !ids || !out) return fail(IRN_CUDA_ERR_ARG, "null argument");
  IRN_CUDA_GUARD(t->text->backbone(kind, ids, n, out))
}

int irn_cuda_text_state_device(const irn_cuda_text* t, int32_t kind, void** state, int32_t* n, void** stream) {
  if (!t || kind < 0 || kind >= TextCuda::kKinds) return fail(IRN_CUDA_ERR_ARG, "bad argument");
  int cnt = 0;
  void* p = t->text->state_device(kind, &cnt);
  if (state) *state = p;
  if (n) *n = cnt;
  if (stream) *stream = t->text->stream();
  return p ? IRN_CUDA_OK : fail(IRN_CUDA_ERR_RUN, "no encode result yet");
}

int irn_cuda_text_duration_hidden(irn_cuda_text* t, const float* state, int32_t n, const float* coef, float* out) {
  if (!t || !coef || !out) return fail(IRN_CUDA_ERR_ARG, "null argument");
  IRN_CUDA_GUARD(t->text->duration_hidden(state, n, coef, out))
}

int irn_cuda_text_report(irn_cuda_text* t, char* buf, int32_t cap) {
  if (!t || !buf || cap < 1) return 0;
  try {
    const std::string s = t->text->report();
    const int n = int(std::min<size_t>(s.size(), size_t(cap) - 1));
    std::memcpy(buf, s.data(), size_t(n));
    buf[n] = 0;
    return n;
  } catch (...) {
    buf[0] = 0;
    return 0;
  }
}

void irn_cuda_text_profile_reset(irn_cuda_text* t) {
  if (t) t->text->profile_reset();
}

const char* irn_cuda_text_last_error(void) { return g_err.c_str(); }

void irn_cuda_text_destroy(irn_cuda_text* t) { delete t; }
