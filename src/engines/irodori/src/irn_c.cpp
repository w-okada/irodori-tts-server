// irodori: C API implementation.  No exception crosses the boundary.
#include "irn/irn.h"
#include <memory>
#include <string>
#include "irn/bert.hpp"
#include "irn/dacvae.hpp"
#include "irn/dit.hpp"

struct irn_decoder {
  std::unique_ptr<irn::ThreadPool> pool;
  std::unique_ptr<irn::Decoder> dec;
  int threads = 0;
};

static thread_local std::string g_err;

static int fail(int code, const char* what) {
  try {
    g_err = what;
  } catch (...) {
  }
  return code;
}

void irn_config_init(irn_config* c) {
  if (!c) return;
  *c = irn_config{};
  c->struct_size = sizeof(irn_config);
  c->threads = 8;
  c->max_frames = 1500;
  c->spin_us = 2000;
}

int irn_create(const irn_config* c, irn_decoder** out) {
  if (!c || !out || c->struct_size != sizeof(irn_config) || !c->weights_path) return fail(IRN_ERR_ARG, "bad config");
  if (c->threads < 1 || c->threads > 256 || c->max_frames < 1) return fail(IRN_ERR_ARG, "bad threads / max_frames");
  try {
    auto d = std::make_unique<irn_decoder>();
    std::vector<int> cpus;
    for (int i = 0; c->cpus && i < c->n_cpus; ++i) cpus.push_back(c->cpus[i]);
    d->threads = c->threads;
    d->pool = std::make_unique<irn::ThreadPool>(c->threads, cpus, c->spin_us);
    irn::Options opt;
    opt.max_frames = c->max_frames;
    if (c->chunk2 > 0) opt.chunk[2] = c->chunk2;
    if (c->chunk3 > 0) opt.chunk[3] = c->chunk3;
    if (c->par_stage > 0) opt.par_stage = c->par_stage;
    irn::pth::Limits lim;
    lim.allow_opaque = true;
    irn::pth::Checkpoint ck(c->weights_path, lim);
    d->dec = std::make_unique<irn::Decoder>(ck, opt, *d->pool);
    *out = d.release();
    return IRN_OK;
  } catch (const std::exception& e) {
    return fail(IRN_ERR_LOAD, e.what());
  } catch (...) {
    return fail(IRN_ERR_LOAD, "unknown error");
  }
}

int irn_get_info(const irn_decoder* d, irn_info* info) {
  if (!d || !info) return fail(IRN_ERR_ARG, "null argument");
  info->sample_rate = d->dec->sample_rate;
  info->hop = d->dec->hop;
  info->latent_dim = d->dec->latent_dim;
  info->max_frames = d->dec->opt.max_frames;
  info->threads = d->threads;
  info->chunk_samples = d->dec->chunk_samples();
  info->arena_bytes = int64_t(d->dec->arena_bytes());
  info->load_ms = d->dec->load_ms;
  return IRN_OK;
}

int irn_decode(irn_decoder* d, const float* z, int32_t frames, float* audio, int64_t audio_cap) {
  if (!d || !z || !audio) return fail(IRN_ERR_ARG, "null argument");
  if (frames < 1 || frames > d->dec->opt.max_frames) return fail(IRN_ERR_ARG, "frames out of range");
  if (audio_cap < int64_t(frames) * d->dec->hop) return fail(IRN_ERR_ARG, "audio buffer too small");
  try {
    d->dec->decode(z, frames, audio);
    return IRN_OK;
  } catch (const std::exception& e) {
    return fail(IRN_ERR_RUN, e.what());
  } catch (...) {
    return fail(IRN_ERR_RUN, "unknown error");
  }
}

int irn_stream_begin(irn_decoder* d, const float* z, int32_t frames) {
  if (!d || !z) return fail(IRN_ERR_ARG, "null argument");
  if (frames < 1 || frames > d->dec->opt.max_frames) return fail(IRN_ERR_ARG, "frames out of range");
  try {
    d->dec->stream_begin(z, frames);
    return IRN_OK;
  } catch (const std::exception& e) {
    return fail(IRN_ERR_RUN, e.what());
  } catch (...) {
    return fail(IRN_ERR_RUN, "unknown error");
  }
}

int64_t irn_stream_read(irn_decoder* d, float* audio, int64_t audio_cap) {
  if (!d || !audio) return fail(IRN_ERR_ARG, "null argument");
  const int64_t n = audio_cap / d->dec->chunk_samples();
  if (n < 1) return fail(IRN_ERR_ARG, "audio buffer smaller than one chunk");
  try {
    return d->dec->stream_read(audio, n > (1 << 20) ? (1 << 20) : int(n));
  } catch (const std::exception& e) {
    return fail(IRN_ERR_RUN, e.what());
  } catch (...) {
    return fail(IRN_ERR_RUN, "unknown error");
  }
}

struct irn_dit {
  std::unique_ptr<irn::ThreadPool> pool;
  std::unique_ptr<irn::Dit> dit;
  int threads = 0;
};

void irn_dit_config_init(irn_dit_config* c) {
  if (!c) return;
  *c = irn_dit_config{};
  c->struct_size = sizeof(irn_dit_config);
  c->threads = 8;
  c->max_frames = 1500;
  c->max_ctx = 1024;
  c->spin_us = 2000;
  c->norm_eps = 1e-5f;
}

int irn_dit_create(const irn_dit_config* c, irn_dit** out) {
  if (!c || !out || c->struct_size != sizeof(irn_dit_config)) return fail(IRN_ERR_ARG, "bad config");
  if (c->n_tensors < 1 || !c->names || !c->data || !c->shape || !c->ndim) return fail(IRN_ERR_ARG, "no tensors");
  if (c->threads < 1 || c->threads > 256 || c->max_frames < 1 || c->max_ctx < 1)
    return fail(IRN_ERR_ARG, "bad threads / max_frames / max_ctx");
  try {
    irn::DitWeights w;
    for (int i = 0; i < c->n_tensors; ++i) {
      if (!c->names[i] || !c->data[i] || c->ndim[i] < 1 || c->ndim[i] > 4) return fail(IRN_ERR_ARG, "bad tensor");
      irn::DitTensor t;
      t.data = c->data[i];
      t.shape.assign(c->shape[i], c->shape[i] + c->ndim[i]);
      w[c->names[i]] = std::move(t);
    }
    auto d = std::make_unique<irn_dit>();
    std::vector<int> cpus;
    for (int i = 0; c->cpus && i < c->n_cpus; ++i) cpus.push_back(c->cpus[i]);
    d->threads = c->threads;
    d->pool = std::make_unique<irn::ThreadPool>(c->threads, cpus, c->spin_us);
    irn::DitOptions opt;
    opt.max_frames = c->max_frames;
    opt.max_ctx = c->max_ctx;
    opt.eps = c->norm_eps;
    d->dit = std::make_unique<irn::Dit>(w, opt, *d->pool);
    *out = d.release();
    return IRN_OK;
  } catch (const std::exception& e) {
    return fail(IRN_ERR_LOAD, e.what());
  } catch (...) {
    return fail(IRN_ERR_LOAD, "unknown error");
  }
}

int irn_dit_get_info(const irn_dit* d, irn_dit_info* info) {
  if (!d || !info) return fail(IRN_ERR_ARG, "null argument");
  const irn::Dit& m = *d->dit;
  info->dim = m.dim;
  info->heads = m.heads;
  info->layers = m.layers;
  info->latent_dim = m.latent;
  info->out_dim = m.out_dim;
  info->threads = d->threads;
  info->max_frames = m.opt.max_frames;
  info->max_ctx = m.opt.max_ctx;
  for (int i = 0; i < irn::kDitCtx; ++i) info->ctx_dim[i] = m.ctx_dim[i];
  info->arena_bytes = int64_t(m.arena_bytes());
  info->load_ms = m.load_ms;
  return IRN_OK;
}

int irn_dit_set_context(irn_dit* d, const float* const* states, const int32_t* n, const float* prefix_pos,
                        float target_start) {
  if (!d || !states || !n) return fail(IRN_ERR_ARG, "null argument");
  int cnt[irn::kDitCtx];
  for (int i = 0; i < irn::kDitCtx; ++i) {
    cnt[i] = n[i];
    if (n[i] < 0 || (n[i] > 0 && !states[i])) return fail(IRN_ERR_ARG, "bad context");
  }
  if (n[irn::kDitCtx - 1] > 0 && !prefix_pos) return fail(IRN_ERR_ARG, "prefix positions missing");
  try {
    d->dit->set_context(states, cnt, prefix_pos, target_start);
    return IRN_OK;
  } catch (const std::exception& e) {
    return fail(IRN_ERR_RUN, e.what());
  } catch (...) {
    return fail(IRN_ERR_RUN, "unknown error");
  }
}

int irn_dit_velocity(irn_dit* d, const float* x, int32_t frames, const float* cond, float* out) {
  if (!d || !x || !cond || !out) return fail(IRN_ERR_ARG, "null argument");
  try {
    d->dit->velocity(x, frames, cond, out);
    return IRN_OK;
  } catch (const std::exception& e) {
    return fail(IRN_ERR_RUN, e.what());
  } catch (...) {
    return fail(IRN_ERR_RUN, "unknown error");
  }
}

int irn_dit_profile(irn_dit* d, double* prof, int32_t reset) {
  if (!d) return fail(IRN_ERR_ARG, "null argument");
  for (int i = 0; i < 7; ++i) {
    if (prof) prof[i] = d->dit->prof[i];
    if (reset) d->dit->prof[i] = 0;
  }
  return IRN_OK;
}

void irn_dit_destroy(irn_dit* d) { delete d; }

// Threads and the per-thread scratch of the layers that run on them without an arena of their own.
struct irn_threads {
  irn::ThreadPool pool;
  irn::Arena ar;
  std::vector<float*> scratch;
  irn_threads(int threads, const std::vector<int>& cpus, int spin_us)
      : pool(threads, cpus, spin_us), ar(size_t(threads) * irn::kScratchFloats * sizeof(float) + 4096, false) {
    for (int i = 0; i < threads; ++i) scratch.push_back(ar.floats(irn::kScratchFloats));
    ar.prefault();
  }
};

struct irn_bert {
  std::shared_ptr<irn_threads> th;
  std::unique_ptr<irn::Bert> bert;
};

struct irn_linear {
  std::shared_ptr<irn_threads> th;
  std::unique_ptr<irn::Linear> lin;
};

void irn_bert_config_init(irn_bert_config* c) {
  if (!c) return;
  *c = irn_bert_config{};
  c->struct_size = sizeof(irn_bert_config);
  const irn::BertOptions def;
  c->threads = 8;
  c->max_tokens = def.max_tokens;
  c->spin_us = 200;
  c->heads = def.heads;
  c->global_every = def.global_every;
  c->local_window = def.local_window;
  c->theta_global = def.theta_global;
  c->theta_local = def.theta_local;
  c->norm_eps = def.eps;
}

int irn_bert_create(const irn_bert_config* c, irn_bert** out) {
  if (!c || !out || c->struct_size != sizeof(irn_bert_config)) return fail(IRN_ERR_ARG, "bad config");
  if (c->n_tensors < 1 || !c->names || !c->data || !c->shape || !c->ndim) return fail(IRN_ERR_ARG, "no tensors");
  if (!c->share_threads && (c->threads < 1 || c->threads > 256)) return fail(IRN_ERR_ARG, "bad threads");
  if (c->max_tokens < 1 || c->max_tokens > (1 << 16)) return fail(IRN_ERR_ARG, "bad max_tokens");
  try {
    irn::DitWeights w;
    for (int i = 0; i < c->n_tensors; ++i) {
      if (!c->names[i] || !c->data[i] || c->ndim[i] < 1 || c->ndim[i] > 4) return fail(IRN_ERR_ARG, "bad tensor");
      irn::DitTensor t;
      t.data = c->data[i];
      t.shape.assign(c->shape[i], c->shape[i] + c->ndim[i]);
      w[c->names[i]] = std::move(t);
    }
    auto b = std::make_unique<irn_bert>();
    if (c->share_threads) {
      b->th = c->share_threads->th;
    } else {
      std::vector<int> cpus;
      for (int i = 0; c->cpus && i < c->n_cpus; ++i) cpus.push_back(c->cpus[i]);
      b->th = std::make_shared<irn_threads>(c->threads, cpus, c->spin_us);
    }
    irn::BertOptions opt;
    opt.max_tokens = c->max_tokens;
    opt.heads = c->heads;
    opt.global_every = c->global_every;
    opt.local_window = c->local_window;
    opt.theta_global = c->theta_global;
    opt.theta_local = c->theta_local;
    opt.eps = c->norm_eps;
    b->bert = std::make_unique<irn::Bert>(w, opt, b->th->pool);
    *out = b.release();
    return IRN_OK;
  } catch (const std::exception& e) {
    return fail(IRN_ERR_LOAD, e.what());
  } catch (...) {
    return fail(IRN_ERR_LOAD, "unknown error");
  }
}

int irn_bert_get_info(const irn_bert* b, irn_bert_info* info) {
  if (!b || !info) return fail(IRN_ERR_ARG, "null argument");
  const irn::Bert& m = *b->bert;
  info->dim = m.dim;
  info->heads = m.heads;
  info->layers = m.layers;
  info->intermediate = m.inter;
  info->threads = b->th->pool.threads();
  info->max_tokens = m.opt.max_tokens;
  info->arena_bytes = int64_t(m.arena_bytes());
  info->load_ms = m.load_ms;
  return IRN_OK;
}

int irn_bert_encode(irn_bert* b, const float* emb, int32_t tokens, float* out) {
  if (!b || !emb || !out) return fail(IRN_ERR_ARG, "null argument");
  try {
    b->bert->encode(emb, tokens, out);
    return IRN_OK;
  } catch (const std::exception& e) {
    return fail(IRN_ERR_RUN, e.what());
  } catch (...) {
    return fail(IRN_ERR_RUN, "unknown error");
  }
}

int irn_bert_profile(irn_bert* b, double* prof, int32_t reset) {
  if (!b) return fail(IRN_ERR_ARG, "null argument");
  for (int i = 0; i < irn::kBertProf; ++i) {
    if (prof) prof[i] = b->bert->prof[i];
    if (reset) b->bert->prof[i] = 0;
  }
  return IRN_OK;
}

void irn_bert_destroy(irn_bert* b) { delete b; }

int irn_linear_create(const irn_bert* threads, const float* weight, const float* bias, int32_t out_dim,
                      int32_t in_dim, int32_t max_rows, irn_linear** out) {
  if (!threads || !weight || !out) return fail(IRN_ERR_ARG, "null argument");
  if (out_dim < 1 || in_dim < 1 || max_rows < 1 || out_dim > (1 << 20) || in_dim > (1 << 20) || max_rows > (1 << 20))
    return fail(IRN_ERR_ARG, "bad dimensions");
  try {
    auto l = std::make_unique<irn_linear>();
    l->th = threads->th;
    l->lin = std::make_unique<irn::Linear>(weight, bias, out_dim, in_dim, max_rows, l->th->pool, l->th->scratch.data());
    *out = l.release();
    return IRN_OK;
  } catch (const std::exception& e) {
    return fail(IRN_ERR_LOAD, e.what());
  } catch (...) {
    return fail(IRN_ERR_LOAD, "unknown error");
  }
}

int irn_linear_run(irn_linear* l, const float* x, int32_t rows, float* y) {
  if (!l || !x || !y) return fail(IRN_ERR_ARG, "null argument");
  try {
    l->lin->run(x, rows, y);
    return IRN_OK;
  } catch (const std::exception& e) {
    return fail(IRN_ERR_RUN, e.what());
  } catch (...) {
    return fail(IRN_ERR_RUN, "unknown error");
  }
}

void irn_linear_destroy(irn_linear* l) { delete l; }

const char* irn_last_error(void) { return g_err.c_str(); }

void irn_destroy(irn_decoder* d) { delete d; }
