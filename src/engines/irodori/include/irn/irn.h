/* irodori: C API of the DACVAE decoder (latent frames -> waveform). */
#ifndef IRN_H
#define IRN_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#if defined(IRN_BUILD_DLL)
#define IRN_API __declspec(dllexport)
#else
#define IRN_API __declspec(dllimport)
#endif
#elif defined(__GNUC__)
#define IRN_API __attribute__((visibility("default")))
#else
#define IRN_API
#endif

enum { IRN_OK = 0, IRN_ERR_ARG = -1, IRN_ERR_LOAD = -2, IRN_ERR_RUN = -3 };

typedef struct irn_decoder irn_decoder;

typedef struct irn_config {
  uint32_t struct_size;     /* sizeof(irn_config), set by irn_config_init */
  const char* weights_path; /* DACVAE weights.pth (read directly; no code in the file is executed) */
  int32_t threads;          /* total threads including the caller (default 8) */
  const int32_t* cpus;      /* optional: logical CPU per thread; cpus[0] pins the CALLING thread */
  int32_t n_cpus;
  int32_t max_frames;       /* longest utterance in latent frames (default 1500 = 60 s) */
  int32_t spin_us;          /* how long idle workers spin before sleeping (default 2000) */
  int32_t chunk2, chunk3;   /* time chunk sizes (0 = default) */
  int32_t par_stage;        /* stage whose chunks the threads share (0 = default 2; streaming needs 2).
                               3 with a small chunk3 spreads a very short utterance over all cores. */
} irn_config;

typedef struct irn_info {
  int32_t sample_rate, hop, latent_dim, max_frames, threads;
  int32_t chunk_samples; /* streaming granularity: irn_stream_read returns whole chunks */
  int64_t arena_bytes;
  double load_ms;
} irn_info;

IRN_API void irn_config_init(irn_config* c);
IRN_API int irn_create(const irn_config* c, irn_decoder** out);
IRN_API int irn_get_info(const irn_decoder* d, irn_info* info);
/* z: [frames][latent_dim] float32, audio: frames * hop float32 samples (audio_cap = capacity).
   Does not allocate.  Calls on the same decoder must not overlap. */
IRN_API int irn_decode(irn_decoder* d, const float* z, int32_t frames, float* audio, int64_t audio_cap);
/* Streaming: the same result as irn_decode, delivered in time order.
   irn_stream_begin starts an utterance (z is not referenced after it returns).
   irn_stream_read decodes the next whole chunks that fit in audio_cap (which must be at least
   chunk_samples) and returns the number of samples written, 0 at the end, < 0 on error. */
IRN_API int irn_stream_begin(irn_decoder* d, const float* z, int32_t frames);
IRN_API int64_t irn_stream_read(irn_decoder* d, float* audio, int64_t audio_cap);

/* ---- DiT (velocity prediction of the diffusion Transformer, one row) ----
   The weights are passed as named float32 tensors (state_dict names of TextToLatentRFDiT:
   "in_proj.weight", "blocks.0.attention.wq.weight", ...) and copied; they are not referenced
   after irn_dit_create returns. */
typedef struct irn_dit irn_dit;

typedef struct irn_dit_config {
  uint32_t struct_size;        /* sizeof(irn_dit_config), set by irn_dit_config_init */
  int32_t n_tensors;
  const char* const* names;    /* [n_tensors] */
  const float* const* data;    /* [n_tensors] row-major float32 */
  const int64_t* const* shape; /* [n_tensors] */
  const int32_t* ndim;         /* [n_tensors] */
  int32_t threads;             /* default 8 */
  const int32_t* cpus;         /* optional, as in irn_config */
  int32_t n_cpus;
  int32_t max_frames;          /* longest target in latent frames (default 1500) */
  int32_t max_ctx;             /* most context tokens of all conditions together (default 1024) */
  int32_t spin_us;
  float norm_eps;              /* ModelConfig.norm_eps (default 1e-5) */
} irn_dit_config;

typedef struct irn_dit_info {
  int32_t dim, heads, layers, latent_dim, out_dim, threads, max_frames, max_ctx;
  int32_t ctx_dim[5]; /* text, speaker, voice, style, prefix */
  int64_t arena_bytes;
  double load_ms;
} irn_dit_info;

IRN_API void irn_dit_config_init(irn_dit_config* c);
IRN_API int irn_dit_create(const irn_dit_config* c, irn_dit** out);
IRN_API int irn_dit_get_info(const irn_dit* d, irn_dit_info* info);
/* Projects the condition contexts once per utterance.  states[i]: [n[i]][ctx_dim[i]] holds the
   VALID tokens of condition i only (text, speaker, voice, style, prefix; n[i] may be 0).
   prefix_pos: [n[4]] frame position of each prefix patch; target_start: position of frame 0. */
IRN_API int irn_dit_set_context(irn_dit* d, const float* const* states, const int32_t* n, const float* prefix_pos,
                                float target_start);
/* x: [frames][latent_dim], cond: [3 * dim] (timestep condition), out: [frames][out_dim].
   Does not allocate.  Calls on the same object must not overlap. */
IRN_API int irn_dit_velocity(irn_dit* d, const float* x, int32_t frames, const float* cond, float* out);
/* prof[7]: accumulated ms (adaln, qkv projections, attention, wo, mlp in, mlp out, rest); reset != 0 clears. */
IRN_API int irn_dit_profile(irn_dit* d, double* prof, int32_t reset);
IRN_API void irn_dit_destroy(irn_dit* d);

/* ---- ModernBERT (text / caption backbone: embedding rows -> last hidden states, one sequence) ----
   The weights are passed as named float32 tensors (state_dict names of the backbone:
   "embeddings.norm.weight", "layers.0.attn.Wqkv.weight", ..., "final_norm.weight"; the token
   embedding table is not needed) and copied; they are not referenced after irn_bert_create returns. */
typedef struct irn_bert irn_bert;

typedef struct irn_bert_config {
  uint32_t struct_size;        /* sizeof(irn_bert_config), set by irn_bert_config_init */
  int32_t n_tensors;
  const char* const* names;    /* [n_tensors] */
  const float* const* data;    /* [n_tensors] row-major float32 (any alignment) */
  const int64_t* const* shape; /* [n_tensors] */
  const int32_t* ndim;         /* [n_tensors] */
  int32_t threads;             /* default 8 */
  const int32_t* cpus;         /* optional, as in irn_config */
  int32_t n_cpus;
  int32_t max_tokens;          /* longest sequence (default 1024) */
  int32_t spin_us;             /* default 200 */
  int32_t heads;               /* num_attention_heads (default 12) */
  int32_t global_every;        /* global_attn_every_n_layers: layer i is global when i % global_every == 0 (default 3) */
  int32_t local_window;        /* local_attention / 2: the other layers see |i - j| <= local_window (default 64) */
  float theta_global;          /* rope_theta of the global layers (default 160000) */
  float theta_local;           /* rope_theta of the local layers (default 10000) */
  float norm_eps;              /* default 1e-5 */
  const irn_bert* share_threads; /* optional: run on the threads of this object instead of starting new ones
                                    (threads / cpus / spin_us are then ignored; calls on the two objects must
                                    not overlap; either may be destroyed first) */
} irn_bert_config;

typedef struct irn_bert_info {
  int32_t dim, heads, layers, intermediate, threads, max_tokens;
  int64_t arena_bytes;
  double load_ms;
} irn_bert_info;

IRN_API void irn_bert_config_init(irn_bert_config* c);
IRN_API int irn_bert_create(const irn_bert_config* c, irn_bert** out);
IRN_API int irn_bert_get_info(const irn_bert* b, irn_bert_info* info);
/* emb: [tokens][dim] rows of the token embedding table (before the embedding LayerNorm),
   out: [tokens][dim] output of final_norm.  Does not allocate.  Calls on the same object (or on
   objects that share threads) must not overlap. */
IRN_API int irn_bert_encode(irn_bert* b, const float* emb, int32_t tokens, float* out);
/* prof[7]: accumulated ms (LayerNorm, Wqkv, RoPE + attention, attention Wo, Wi, GELU * gate, MLP Wo);
   reset != 0 clears. */
IRN_API int irn_bert_profile(irn_bert* b, double* prof, int32_t reset);
IRN_API void irn_bert_destroy(irn_bert* b);

/* ---- nn.Linear on the threads of an irn_bert (the small dense layers around the backbone) ----
   y = x W^T + b.  weight: [out_dim][in_dim] row-major float32 (any alignment), bias: [out_dim] or NULL;
   both are copied.  The object keeps the threads alive, so `threads` may be destroyed first.
   Calls on objects that share threads must not overlap. */
typedef struct irn_linear irn_linear;

IRN_API int irn_linear_create(const irn_bert* threads, const float* weight, const float* bias, int32_t out_dim,
                              int32_t in_dim, int32_t max_rows, irn_linear** out);
/* x: [rows][in_dim], y: [rows][out_dim] (any alignment).  Does not allocate. */
IRN_API int irn_linear_run(irn_linear* l, const float* x, int32_t rows, float* y);
IRN_API void irn_linear_destroy(irn_linear* l);

IRN_API const char* irn_last_error(void);
IRN_API void irn_destroy(irn_decoder* d);

#ifdef __cplusplus
}
#endif
#endif
