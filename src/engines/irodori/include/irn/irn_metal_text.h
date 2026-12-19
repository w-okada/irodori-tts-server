/* irodori: C API of the Metal text side (ModernBERT backbones for the text and the captions, their
   projectors, and the body of the duration predictor) on the GPU of an Apple-silicon Mac; fp32 only.
   The counterpart of irn_dx_text_* (irn_dx_text.h).  Built into libirn_metal.dylib together with irn_metal_dit_* and
   irn_metal_dec_* (tools/build_metal.sh).  The objects of one process share one Metal device and one set of shaders;
   their calls are serialized internally. */
#ifndef IRN_METAL_TEXT_H
#define IRN_METAL_TEXT_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef IRN_METAL_API
#if defined(IRN_METAL_BUILD)
#define IRN_METAL_API __attribute__((visibility("default")))
#else
#define IRN_METAL_API
#endif
#endif

/* same values as in irn_metal_dit.h (do not include both headers in one translation unit) */
enum { IRN_METAL_OK = 0, IRN_METAL_ERR_ARG = -1, IRN_METAL_ERR_LOAD = -2, IRN_METAL_ERR_RUN = -3 };

typedef struct irn_metal_text irn_metal_text;

enum { IRN_METAL_TEXT = 0, IRN_METAL_VOICE = 1, IRN_METAL_STYLE = 2 };

/* The weights are passed as named float32 tensors with the names of the checkpoint:
     "pretrained_text_backbone.backbone.*", "text_encoder.*", "text_norm.weight",
     "pretrained_caption_backbone.backbone.*", "caption_encoder.*", "caption_norm.weight",
     "style_encoder.*", "style_norm.weight"                         (when `caption` is set)
     "duration_predictor.*" (float tensors only)                     (when `duration` is set)
   Everything is copied to the device while irn_metal_text_create runs, EXCEPT the two token embedding tables
   ("...embeddings.tok_embeddings.weight"): their rows are gathered on the host for every call, so that memory
   must stay valid until irn_metal_text_destroy. */
typedef struct irn_metal_text_config {
  uint32_t struct_size;        /* sizeof(irn_metal_text_config), set by irn_metal_text_config_init */
  int32_t n_tensors;
  const char* const* names;    /* [n_tensors] */
  const float* const* data;    /* [n_tensors] row-major float32 (any alignment) */
  const int64_t* const* shape; /* [n_tensors] */
  const int32_t* ndim;         /* [n_tensors] */
  int32_t heads;               /* ModernBERT num_attention_heads (default 12) */
  int32_t layers;              /* number of ModernBERT layers = length of `local` */
  const int32_t* local;        /* [layers] 1 = sliding (local) attention, 0 = full attention */
  int32_t window;              /* local_attention / 2 (default 64): a local layer sees |i - j| <= window */
  float theta_global;          /* RoPE theta of the full-attention layers (default 160000) */
  float theta_local;           /* RoPE theta of the local layers (default 10000) */
  float bert_eps;              /* LayerNorm eps of ModernBERT (default 1e-5) */
  float norm_eps;              /* ModelConfig.norm_eps: RMSNorm of the projectors / duration predictor (1e-5) */
  int32_t max_text;            /* most text tokens (default 1024) */
  int32_t max_caption;         /* most caption tokens (default 256) */
  int32_t caption;             /* 1 (default): load the caption backbone and the voice / style projectors */
  int32_t duration;            /* 1 (default): load the duration predictor */
  int32_t warmup;              /* 1 (default): run a few lengths once in create */
  int32_t profile;             /* debugging: 1 times every kind of operation on the GPU */
  int32_t adapter;             /* unused (kept so that the struct matches irn_dx_text_config) */
} irn_metal_text_config;

typedef struct irn_metal_text_info {
  int32_t hidden, heads, layers, inter;
  int32_t text_dim, caption_dim; /* width of the states irn_metal_text_encode returns (0 if not loaded) */
  int32_t dur_dim, dur_blocks;   /* duration predictor (0 if not loaded) */
  int32_t max_text, max_caption;
  int64_t device_bytes;          /* weights and buffers this object allocated on the device */
  double create_ms;
  char adapter[128];             /* name of the GPU */
} irn_metal_text_info;

IRN_METAL_API void irn_metal_text_config_init(irn_metal_text_config* c);
IRN_METAL_API int irn_metal_text_create(const irn_metal_text_config* c, irn_metal_text** out);
IRN_METAL_API int irn_metal_text_get_info(const irn_metal_text* t, irn_metal_text_info* info);
/* ids: [n] token ids -> out: [n][text_dim or caption_dim], the valid tokens of Conditions.text / .voice / .style.
   kind: IRN_METAL_TEXT / IRN_METAL_VOICE / IRN_METAL_STYLE.  Any 1 <= n <= max_text (max_caption).
   out may be NULL: the result then stays on the device only (irn_metal_text_state_device). */
IRN_METAL_API int irn_metal_text_encode(irn_metal_text* t, int32_t kind, const int64_t* ids, int32_t n, float* out);
/* The backbone alone (final_norm output), out: [n][hidden].  For checks. */
IRN_METAL_API int irn_metal_text_backbone(irn_metal_text* t, int32_t kind, const int64_t* ids, int32_t n, float* out);
/* id<MTLBuffer> (not retained; float32 [n][dim] from offset 0) of the result of the last
   irn_metal_text_encode of that kind and the id<MTLDevice> it lives on; valid until the next encode of the same kind. */
IRN_METAL_API int irn_metal_text_state_device(irn_metal_text* t, int32_t kind, void** resource, int32_t* n, void** device);
/* Hidden states of the duration predictor's token blocks, out: [n][dur_dim].
   state: [n][text_dim] text states, or NULL to use the result of the last irn_metal_text_encode(IRN_METAL_TEXT)
   on the device (n must match).  coef: [dur_blocks][3][dur_dim], per block
   (shift | norm.weight * (1 + scale) | tanh(gate)) of the modulation, computed by the caller. */
IRN_METAL_API int irn_metal_text_duration_hidden(irn_metal_text* t, const float* state, int32_t n, const float* coef,
                                               float* out);
/* Metal memory this process has allocated on the device and the recommended working-set limit [MiB]. */
IRN_METAL_API int irn_metal_text_gpu_memory(irn_metal_text* t, double* used_mib, double* budget_mib);
IRN_METAL_API int irn_metal_text_report(irn_metal_text* t, char* buf, int32_t cap);
IRN_METAL_API void irn_metal_text_profile_reset(irn_metal_text* t);
IRN_METAL_API const char* irn_metal_text_last_error(void);
IRN_METAL_API void irn_metal_text_destroy(irn_metal_text* t);

#ifdef __cplusplus
}
#endif
#endif
