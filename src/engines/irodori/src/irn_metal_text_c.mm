// irodori: C API の実装 (Metal 版のテキスト側)。libirn_metal.dylib に DiT (irn_metal_dit_c.mm) などと一緒に入る。
#include "irn/irn_metal_text.h"
#include <algorithm>
#include "irn/metal/text_metal.hpp"

using irn::metal::TextMetal;

static thread_local std::string g_err;

static int fail(int code, const char* what) {
  try {
    g_err = what;
  } catch (...) {
  }
  return code;
}

struct irn_metal_text {
  std::unique_ptr<TextMetal> text;
};

void irn_metal_text_config_init(irn_metal_text_config* c) {
  if (!c) return;
  *c = irn_metal_text_config{};
  c->struct_size = sizeof(irn_metal_text_config);
  const irn::metal::TextMetalOptions def;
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
  c->adapter = -1;
}

int irn_metal_text_create(const irn_metal_text_config* c, irn_metal_text** out) {
  if (!c || !out || c->struct_size != sizeof(irn_metal_text_config)) return fail(IRN_METAL_ERR_ARG, "bad config");
  if (c->n_tensors < 1 || !c->names || !c->data || !c->shape || !c->ndim) return fail(IRN_METAL_ERR_ARG, "no tensors");
  if (c->layers < 1 || !c->local || c->heads < 1 || c->window < 0) return fail(IRN_METAL_ERR_ARG, "bad backbone settings");
  if (c->max_text < 1 || c->max_caption < 1) return fail(IRN_METAL_ERR_ARG, "bad max_text / max_caption");
  try {
    irn::metal::Weights w;
    for (int i = 0; i < c->n_tensors; ++i) {
      if (!c->names[i] || !c->data[i] || c->ndim[i] < 1 || c->ndim[i] > 4) return fail(IRN_METAL_ERR_ARG, "bad tensor");
      irn::metal::TensorView t;
      t.data = c->data[i];
      t.shape.assign(c->shape[i], c->shape[i] + c->ndim[i]);
      w[c->names[i]] = std::move(t);
    }
    irn::metal::TextMetalOptions o;
    const auto& wi = irn::metal::tensor(w, "pretrained_text_backbone.backbone.layers.0.mlp.Wi.weight");
    if (wi.shape.size() != 2) return fail(IRN_METAL_ERR_ARG, "bad Wi");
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
    o.adapter = c->adapter;
    auto t = std::make_unique<irn_metal_text>();
    t->text = std::make_unique<TextMetal>(w, o);
    *out = t.release();
    return IRN_METAL_OK;
  } catch (const std::exception& e) {
    return fail(IRN_METAL_ERR_LOAD, e.what());
  } catch (...) {
    return fail(IRN_METAL_ERR_LOAD, "unknown error");
  }
}

int irn_metal_text_get_info(const irn_metal_text* t, irn_metal_text_info* info) {
  if (!t || !info) return fail(IRN_METAL_ERR_ARG, "null argument");
  const TextMetal& m = *t->text;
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
  std::snprintf(info->adapter, sizeof(info->adapter), "%s", t->text->context().adapter_name.c_str());
  return IRN_METAL_OK;
}

#define IRN_METAL_GUARD(body)                         \
  try {                                              \
    body;                                            \
    return IRN_METAL_OK;                              \
  } catch (const std::exception& e) {                \
    return fail(IRN_METAL_ERR_RUN, e.what());         \
  } catch (...) {                                    \
    return fail(IRN_METAL_ERR_RUN, "unknown error");  \
  }

int irn_metal_text_encode(irn_metal_text* t, int32_t kind, const int64_t* ids, int32_t n, float* out) {
  if (!t || !ids) return fail(IRN_METAL_ERR_ARG, "null argument");
  IRN_METAL_GUARD(t->text->encode(kind, ids, n, out))
}

int irn_metal_text_backbone(irn_metal_text* t, int32_t kind, const int64_t* ids, int32_t n, float* out) {
  if (!t || !ids || !out) return fail(IRN_METAL_ERR_ARG, "null argument");
  IRN_METAL_GUARD(t->text->backbone(kind, ids, n, out))
}

int irn_metal_text_state_device(irn_metal_text* t, int32_t kind, void** resource, int32_t* n, void** device) {
  if (!t || kind < 0 || kind >= TextMetal::kKinds) return fail(IRN_METAL_ERR_ARG, "bad argument");
  int cnt = 0;
  irn::metal::DevBuf* b = t->text->state_device(kind, &cnt);
  if (resource) *resource = b ? (__bridge void*)b->res : nullptr;
  if (n) *n = cnt;
  if (device) *device = (__bridge void*)t->text->context().dev;
  return b ? IRN_METAL_OK : fail(IRN_METAL_ERR_RUN, "no encode result yet");
}

int irn_metal_text_duration_hidden(irn_metal_text* t, const float* state, int32_t n, const float* coef, float* out) {
  if (!t || !coef || !out) return fail(IRN_METAL_ERR_ARG, "null argument");
  IRN_METAL_GUARD(t->text->duration_hidden(state, n, coef, out))
}

int irn_metal_text_gpu_memory(irn_metal_text* t, double* used_mib, double* budget_mib) {
  if (!t) return fail(IRN_METAL_ERR_ARG, "null argument");
  uint64_t used = 0, budget = 0;
  if (!t->text->context().video_memory(&used, &budget)) return fail(IRN_METAL_ERR_RUN, "QueryVideoMemoryInfo failed");
  if (used_mib) *used_mib = double(used) / 1048576.0;
  if (budget_mib) *budget_mib = double(budget) / 1048576.0;
  return IRN_METAL_OK;
}

int irn_metal_text_report(irn_metal_text* t, char* buf, int32_t cap) {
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

void irn_metal_text_profile_reset(irn_metal_text* t) {
  if (t) t->text->profile_reset();
}

const char* irn_metal_text_last_error(void) { return g_err.c_str(); }

void irn_metal_text_destroy(irn_metal_text* t) { delete t; }
