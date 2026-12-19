/* irodori: C API of the Direct3D 12 DiT (velocity prediction and sampling on any D3D12 GPU with
   compute shaders only; fp32, no DirectML / ONNX).  The counterpart of irn_dit_* in irn.h and of
   irn_dx_dit_*; lives in its own library (irn_dx.dll, tools/build_dx.sh). */
#ifndef IRN_DX_DIT_H
#define IRN_DX_DIT_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#if defined(IRN_DX_BUILD)
#define IRN_DX_API __declspec(dllexport)
#else
#define IRN_DX_API __declspec(dllimport)
#endif
#else
#define IRN_DX_API
#endif

enum { IRN_DX_OK = 0, IRN_DX_ERR_ARG = -1, IRN_DX_ERR_LOAD = -2, IRN_DX_ERR_RUN = -3 };

typedef struct irn_dx_dit irn_dx_dit;

/* The weights are passed as named float32 tensors exactly as for irn_dit_create ("in_proj.weight",
   "blocks.0.attention.wq.weight", ..., "out_norm.weight", "out_proj.weight").  They are copied to the
   device while irn_dx_dit_create runs and not referenced afterwards. */
typedef struct irn_dx_dit_config {
  uint32_t struct_size;        /* sizeof(irn_dx_dit_config), set by irn_dx_dit_config_init */
  int32_t n_tensors;
  const char* const* names;    /* [n_tensors] */
  const float* const* data;    /* [n_tensors] row-major float32 (any alignment) */
  const int64_t* const* shape; /* [n_tensors] */
  const int32_t* ndim;         /* [n_tensors] */
  int32_t max_frames;          /* longest target in latent frames (default 1500) */
  int32_t max_ctx;             /* most context tokens, all conditions together (default 2304) */
  float norm_eps;              /* ModelConfig.norm_eps (default 1e-5) */
  int32_t preallocate;         /* 1 (default): work buffers for the largest shape are allocated up front */
  int32_t warmup;              /* 1 (default): run one small shape in create (first-use setup of the pipelines) */
  int32_t profile;             /* debugging: 1 measures the GPU time of every kind of operation (timestamp queries) */
  int32_t adapter;             /* index in IDXGIFactory6::EnumAdapterByGpuPreference(HIGH_PERFORMANCE) order;
                                  -1 (default): the first hardware adapter.  Environment IRN_DX_ADAPTER overrides */
} irn_dx_dit_config;

typedef struct irn_dx_dit_info {
  int32_t dim, heads, layers, latent_dim, out_dim, max_frames, max_ctx;
  int32_t mix_dim;      /* out_dim / latent_dim: length of one row of `mix` in irn_dx_dit_sample */
  int32_t ctx_dim[5];   /* text, speaker, voice, style, prefix */
  int64_t device_bytes; /* weights and buffers this object allocated on the device */
  double create_ms;
  double shader_ms;     /* part of create_ms: compiling the shaders (near 0 when the bytecode cache was used) */
  char adapter[128];    /* name of the adapter in use (UTF-8) */
} irn_dx_dit_info;

IRN_DX_API void irn_dx_dit_config_init(irn_dx_dit_config* c);
IRN_DX_API int irn_dx_dit_create(const irn_dx_dit_config* c, irn_dx_dit** out);
IRN_DX_API int irn_dx_dit_get_info(const irn_dx_dit* d, irn_dx_dit_info* info);
/* The contexts of one utterance.  states[i]: [n[i]][ctx_dim[i]] valid tokens only, in the order text, speaker,
   voice, style, prefix; n[i] may be 0 (states[i] is then ignored).  prefix_pos: [n[4]] positions of the prefix
   tokens.  target_start: position of frame 0.  A condition whose tokens are bit-identical to the previous call
   is not projected again.  The device work is finished when the call returns. */
IRN_DX_API int irn_dx_dit_set_context(irn_dx_dit* d, const float* const* states, const int32_t* n,
                                          const float* prefix_pos, float target_start);
/* How many of the 5 conditions the last irn_dx_dit_set_context reused. */
IRN_DX_API int irn_dx_dit_context_reused(const irn_dx_dit* d);
/* x: [frames][latent_dim], cond: [3 * dim], out: [frames][out_dim].  Any 1 <= frames <= max_frames. */
IRN_DX_API int irn_dx_dit_velocity(irn_dx_dit* d, const float* x, int32_t frames, const float* cond, float* out);
/* The whole sampling loop on the device:
     x_0 = noise;  v_i = velocity(x_i, conds[i]);
     x_{i+1} = x_i + sum_j mix[i][j] * v_i[:, j * latent_dim : (j + 1) * latent_dim]
   noise: [frames][latent_dim], conds: [steps][3 * dim], mix: [steps][mix_dim], out: [frames][latent_dim].
   out may be NULL: the result then stays on the device only (irn_dx_dit_latent_device). */
IRN_DX_API int irn_dx_dit_sample(irn_dx_dit* d, const float* noise, int32_t frames, const float* conds,
                                     const float* mix, int32_t steps, float* out);
/* The buffer (ID3D12Resource*, float32 [frames][latent_dim] from byte 0) that holds the result of the last
   irn_dx_dit_sample, and the ID3D12Device* it belongs to; valid until the next sample / velocity call. */
IRN_DX_API int irn_dx_dit_latent_device(irn_dx_dit* d, void** resource, int32_t* frames, void** device);
/* The same buffer as an opaque handle for irn_dx_dec_decode_device (irn_dx_dec.h): the decoder of the same
   process reads the latent on the device without a round trip through the host. */
IRN_DX_API int irn_dx_dit_latent_handle(irn_dx_dit* d, void** handle, int32_t* frames);
/* Human-readable summary (creation times, device memory, and with config.profile the time per kind of
   operation since the last irn_dx_dit_profile_reset); returns the length written. */
IRN_DX_API int irn_dx_dit_report(irn_dx_dit* d, char* buf, int32_t cap);
IRN_DX_API void irn_dx_dit_profile_reset(irn_dx_dit* d);
/* Dedicated GPU memory in MiB: what this process uses now, and the budget the OS gives it. */
IRN_DX_API int irn_dx_dit_gpu_memory(const irn_dx_dit* d, double* used_mib, double* budget_mib);
/* Counters since creation: command-list submissions (each one waits for the GPU) and dispatches. */
IRN_DX_API int irn_dx_dit_counters(const irn_dx_dit* d, int64_t* flushes, int64_t* dispatches);
IRN_DX_API const char* irn_dx_dit_last_error(void);
IRN_DX_API void irn_dx_dit_destroy(irn_dx_dit* d);

#ifdef __cplusplus
}
#endif
#endif
