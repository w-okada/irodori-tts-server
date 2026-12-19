/* irodori: C API of the CUDA text side (ModernBERT backbones for the text and the captions, their
   projectors, and the body of the duration predictor) on an NVIDIA GPU with cuBLAS and hand-written CUDA
   kernels; fp32 only, no TensorRT.  The counterpart of irn_bert_* / irn_linear_* in irn.h.
   Built into libirn_cuda.so together with irn_cuda_dit_* (tools/build_cuda.sh). */
#ifndef IRN_CUDA_TEXT_H
#define IRN_CUDA_TEXT_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__)
#define IRN_CUDA_API __attribute__((visibility("default")))
#else
#define IRN_CUDA_API
#endif

#ifndef IRN_CUDA_OK
enum { IRN_CUDA_OK = 0, IRN_CUDA_ERR_ARG = -1, IRN_CUDA_ERR_LOAD = -2, IRN_CUDA_ERR_RUN = -3 };
#endif

typedef struct irn_cuda_text irn_cuda_text;

enum { IRN_CUDA_TEXT = 0, IRN_CUDA_VOICE = 1, IRN_CUDA_STYLE = 2 };

/* The weights are passed as named float32 tensors with the names of the checkpoint:
     "pretrained_text_backbone.backbone.*", "text_encoder.*", "text_norm.weight",
     "pretrained_caption_backbone.backbone.*", "caption_encoder.*", "caption_norm.weight",
     "style_encoder.*", "style_norm.weight"                         (when `caption` is set)
     "duration_predictor.*" (float tensors only)                     (when `duration` is set)
   Everything is copied to the device while irn_cuda_text_create runs, EXCEPT the two token embedding tables
   ("...embeddings.tok_embeddings.weight"): their rows are gathered on the host for every call, so that memory
   must stay valid until irn_cuda_text_destroy. */
typedef struct irn_cuda_text_config {
  uint32_t struct_size;        /* sizeof(irn_cuda_text_config), set by irn_cuda_text_config_init */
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
  int32_t profile;             /* debugging: 1 times every kind of operation (slow; ignored with share_dit) */
  void* share_dit;             /* optional irn_cuda_dit* of the same library: use its stream and cuBLAS handle
                                  instead of creating new ones.  The DiT must outlive this object and the two
                                  must then not be called at the same time from different threads. */
} irn_cuda_text_config;

typedef struct irn_cuda_text_info {
  int32_t hidden, heads, layers, inter;
  int32_t text_dim, caption_dim; /* width of the states irn_cuda_text_encode returns (0 if not loaded) */
  int32_t dur_dim, dur_blocks;   /* duration predictor (0 if not loaded) */
  int32_t max_text, max_caption;
  int64_t device_bytes;          /* weights and buffers this object allocated on the device */
  double create_ms;
} irn_cuda_text_info;

IRN_CUDA_API void irn_cuda_text_config_init(irn_cuda_text_config* c);
IRN_CUDA_API int irn_cuda_text_create(const irn_cuda_text_config* c, irn_cuda_text** out);
IRN_CUDA_API int irn_cuda_text_get_info(const irn_cuda_text* t, irn_cuda_text_info* info);
/* ids: [n] token ids -> out: [n][text_dim or caption_dim], the valid tokens of Conditions.text / .voice / .style.
   kind: IRN_CUDA_TEXT / IRN_CUDA_VOICE / IRN_CUDA_STYLE.  Any 1 <= n <= max_text (max_caption).
   out may be NULL: the result then stays on the device only (irn_cuda_text_state_device). */
IRN_CUDA_API int irn_cuda_text_encode(irn_cuda_text* t, int32_t kind, const int64_t* ids, int32_t n, float* out);
/* The backbone alone (final_norm output), out: [n][hidden].  For checks. */
IRN_CUDA_API int irn_cuda_text_backbone(irn_cuda_text* t, int32_t kind, const int64_t* ids, int32_t n, float* out);
/* Device pointer (float32 [n][dim]) of the result of the last irn_cuda_text_encode of that kind and the CUDA
   stream the work was queued on; valid until the next encode of the same kind. */
IRN_CUDA_API int irn_cuda_text_state_device(const irn_cuda_text* t, int32_t kind, void** state, int32_t* n, void** stream);
/* Hidden states of the duration predictor's token blocks, out: [n][dur_dim].
   state: [n][text_dim] text states, or NULL to use the result of the last irn_cuda_text_encode(IRN_CUDA_TEXT)
   on the device (n must match).  coef: [dur_blocks][3][dur_dim], per block
   (shift | norm.weight * (1 + scale) | tanh(gate)) of the modulation, computed by the caller. */
IRN_CUDA_API int irn_cuda_text_duration_hidden(irn_cuda_text* t, const float* state, int32_t n, const float* coef,
                                               float* out);
IRN_CUDA_API int irn_cuda_text_report(irn_cuda_text* t, char* buf, int32_t cap);
IRN_CUDA_API void irn_cuda_text_profile_reset(irn_cuda_text* t);
IRN_CUDA_API const char* irn_cuda_text_last_error(void);
IRN_CUDA_API void irn_cuda_text_destroy(irn_cuda_text* t);

#ifdef __cplusplus
}
#endif
#endif
