/* irodori: C API of the CUDA DiT (velocity prediction and sampling on an NVIDIA GPU with cuBLAS and
   hand-written CUDA kernels; no TensorRT).  The counterpart of irn_dit_* in irn.h;
   built into libirn_cuda.so (tools/build_cuda.sh). */
#ifndef IRN_CUDA_DIT_H
#define IRN_CUDA_DIT_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__)
#define IRN_CUDA_API __attribute__((visibility("default")))
#else
#define IRN_CUDA_API
#endif

enum { IRN_CUDA_OK = 0, IRN_CUDA_ERR_ARG = -1, IRN_CUDA_ERR_LOAD = -2, IRN_CUDA_ERR_RUN = -3 };

typedef struct irn_cuda_dit irn_cuda_dit;

/* The weights are passed as named float32 tensors exactly as for irn_dit_create ("in_proj.weight",
   "blocks.0.attention.wq.weight", ..., "out_norm.weight", "out_proj.weight").  They are copied to the
   device while irn_cuda_dit_create runs and not referenced afterwards. */
typedef struct irn_cuda_dit_config {
  uint32_t struct_size;        /* sizeof(irn_cuda_dit_config), set by irn_cuda_dit_config_init */
  int32_t n_tensors;
  const char* const* names;    /* [n_tensors] */
  const float* const* data;    /* [n_tensors] row-major float32 (any alignment) */
  const int64_t* const* shape; /* [n_tensors] */
  const int32_t* ndim;         /* [n_tensors] */
  int32_t max_frames;          /* longest target in latent frames (default 1500) */
  int32_t max_ctx;             /* most context tokens, all conditions together (default 2304) */
  float norm_eps;              /* ModelConfig.norm_eps (default 1e-5) */
  int32_t preallocate;         /* 1 (default): work buffers for the largest shape are allocated up front */
  int32_t warmup;              /* 1 (default): run a few shapes once in create (first-use setup of cuBLAS) */
  int32_t profile;             /* debugging: 1 times every kind of operation (synchronises after each; slow) */
} irn_cuda_dit_config;

typedef struct irn_cuda_dit_info {
  int32_t dim, heads, layers, latent_dim, out_dim, max_frames, max_ctx;
  int32_t mix_dim;      /* out_dim / latent_dim: length of one row of `mix` in irn_cuda_dit_sample */
  int32_t ctx_dim[5];   /* text, speaker, voice, style, prefix */
  int64_t device_bytes; /* weights and buffers this object allocated on the device */
  double create_ms;
} irn_cuda_dit_info;

IRN_CUDA_API void irn_cuda_dit_config_init(irn_cuda_dit_config* c);
IRN_CUDA_API int irn_cuda_dit_create(const irn_cuda_dit_config* c, irn_cuda_dit** out);
IRN_CUDA_API int irn_cuda_dit_get_info(const irn_cuda_dit* d, irn_cuda_dit_info* info);
/* The contexts of one utterance.  states[i]: [n[i]][ctx_dim[i]] valid tokens only, in the order text, speaker,
   voice, style, prefix; n[i] may be 0 (states[i] is then ignored).  prefix_pos: [n[4]] positions of the prefix
   tokens.  target_start: position of frame 0.  A condition whose tokens are bit-identical to the previous call
   is not projected again.  The device work is finished when the call returns. */
IRN_CUDA_API int irn_cuda_dit_set_context(irn_cuda_dit* d, const float* const* states, const int32_t* n,
                                          const float* prefix_pos, float target_start);
/* How many of the 5 conditions the last irn_cuda_dit_set_context reused. */
IRN_CUDA_API int irn_cuda_dit_context_reused(const irn_cuda_dit* d);
/* x: [frames][latent_dim], cond: [3 * dim], out: [frames][out_dim].  Any 1 <= frames <= max_frames. */
IRN_CUDA_API int irn_cuda_dit_velocity(irn_cuda_dit* d, const float* x, int32_t frames, const float* cond, float* out);
/* The whole sampling loop on the device:
     x_0 = noise;  v_i = velocity(x_i, conds[i]);
     x_{i+1} = x_i + sum_j mix[i][j] * v_i[:, j * latent_dim : (j + 1) * latent_dim]
   noise: [frames][latent_dim], conds: [steps][3 * dim], mix: [steps][mix_dim], out: [frames][latent_dim].
   out may be NULL: the result then stays on the device only (irn_cuda_dit_latent_device). */
IRN_CUDA_API int irn_cuda_dit_sample(irn_cuda_dit* d, const float* noise, int32_t frames, const float* conds,
                                     const float* mix, int32_t steps, float* out);
/* Device pointer (float32 [frames][latent_dim]) of the result of the last irn_cuda_dit_sample and the
   CUDA stream (cudaStream_t) the work was queued on; valid until the next sample / velocity call. */
IRN_CUDA_API int irn_cuda_dit_latent_device(const irn_cuda_dit* d, void** latent, int32_t* frames, void** stream);
/* Human-readable summary (creation times, device memory, and with config.profile the time per kind of
   operation since the last irn_cuda_dit_profile_reset); returns the length written. */
IRN_CUDA_API int irn_cuda_dit_report(irn_cuda_dit* d, char* buf, int32_t cap);
IRN_CUDA_API void irn_cuda_dit_profile_reset(irn_cuda_dit* d);
/* GPU memory of the device in MiB (whole device, all processes). */
IRN_CUDA_API int irn_cuda_dit_gpu_memory(double* used_mib, double* total_mib);
IRN_CUDA_API const char* irn_cuda_dit_last_error(void);
IRN_CUDA_API void irn_cuda_dit_destroy(irn_cuda_dit* d);

#ifdef __cplusplus
}
#endif
#endif
