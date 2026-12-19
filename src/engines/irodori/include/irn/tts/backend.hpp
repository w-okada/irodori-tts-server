// irodori: the three heavy parts of the text-to-speech core behind interfaces, so that the same
// pipeline (engine.hpp) can run them on the CPU or on a GPU library.
//
//   TextBackend     token ids -> condition states (ModernBERT + projector), and the token blocks of the
//                   duration predictor
//   DitBackend      the sampling loop of the diffusion Transformer
//   DecoderBackend  latent frames -> waveform, delivered in blocks
//
// cpu_backend.hpp is the CPU implementation, gpu_backend.hpp the GPU ones.  The GPU libraries export a C
// API of the same shape, which is what the interfaces follow:
//   libirn_cuda.so     irn_cuda_text_*  / irn_cuda_dit_*  / irn_cuda_dec_*    (include/irn/irn_cuda_*.h)
//   irn_dx.dll         irn_dx_text_*    / irn_dx_dit_*    / irn_dx_dec_*      (include/irn/irn_dx_*.h)
//   libirn_metal.dylib irn_metal_text_* / irn_metal_dit_* / irn_metal_dec_*   (include/irn/irn_metal_*.h)
// A GPU backend is an implementation of the three interfaces that forwards to those functions, looked up in
// a library opened with DynLib at run time (so libirn itself never links against a GPU runtime):
//   encode            -> irn_*_text_encode(kind, ids, n, out)
//   duration_hidden   -> irn_*_text_duration_hidden(state, n, coef, out)   (coef is derived from `mod`)
//   set_context       -> irn_*_dit_set_context
//   sample            -> irn_*_dit_sample(noise, frames, conds, mix, steps, out)
//   begin / read      -> irn_*_dec_stream_begin / irn_*_dec_stream_read
#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include "../dit.hpp"

namespace irn::tts {

enum : int { kBackendCpu = 0, kBackendCuda = 1, kBackendDx = 2, kBackendMetal = 3, kBackendCount = 4 };
enum : int { kCondText = 0, kCondVoice = 1, kCondStyle = 2 };

inline const char* backend_name(int backend) {
  switch (backend) {
    case kBackendCpu: return "cpu";
    case kBackendCuda: return "cuda";
    case kBackendDx: return "dx";
    case kBackendMetal: return "metal";
    default: return nullptr;
  }
}
// File name of the library a GPU backend lives in (nullptr for the CPU, which is part of libirn).
inline const char* backend_library(int backend) {
  switch (backend) {
    case kBackendCuda: return "libirn_cuda.so";
    case kBackendDx: return "irn_dx.dll";
    case kBackendMetal: return "libirn_metal.dylib";
    default: return nullptr;
  }
}

struct TextBackend {
  int text_dim = 0, caption_dim = 0;  // width of the states `encode` returns
  int dur_dim = 0, dur_blocks = 0;    // duration predictor (0 when the model has none)
  int max_text = 0, max_caption = 0;  // most tokens per call
  bool has_caption = false;           // the caption backbone and the voice / style projectors are loaded
  virtual ~TextBackend() = default;
  // ids: [n] token ids -> out: [n][text_dim or caption_dim] (the valid tokens of Conditions.text / .voice / .style).
  virtual void encode(int kind, const int32_t* ids, int n, float* out) = 0;
  // Hidden states of the duration predictor after its token blocks.  state: [n][text_dim];
  // mod: [dur_blocks][3 * dur_dim], per block (shift | scale | gate) of the modulation; out: [n][dur_dim].
  virtual void duration_hidden(const float* state, int n, const float* mod, float* out) = 0;
};

struct DitBackend {
  int dim = 0, latent_dim = 0, out_dim = 0, max_frames = 0, max_ctx = 0;
  int ctx_dim[kDitCtx] = {};  // text, speaker, voice, style, prefix
  virtual ~DitBackend() = default;
  // states[c]: [n[c]][ctx_dim[c]], the valid tokens of condition c (copied).
  virtual void set_context(const float* const states[kDitCtx], const int n[kDitCtx]) = 0;
  // The sampling loop: x [frames][latent_dim] holds the initial noise and receives the latent.
  // Step i: out = velocity(x, conds[i]);  x += sum_j mix[i][j] * out[:, j * latent_dim : (j + 1) * latent_dim].
  // conds: [steps][3 * dim], mix: [steps][out_dim / latent_dim].  `cancel` is looked at between steps;
  // returns false when it stopped early.
  virtual bool sample(float* x, int frames, const float* conds, const float* mix, int steps,
                      const std::atomic<bool>& cancel) = 0;
};

struct DecoderBackend {
  int sample_rate = 0, hop = 0, latent_dim = 0, max_frames = 0;
  // Set before `begin`: the caller waits for the whole utterance, so the first audio need not come early.
  bool whole = false;
  virtual ~DecoderBackend() = default;
  // Starts an utterance (z: [frames][latent_dim], copied).
  virtual void begin(const float* z, int frames) = 0;
  // Most samples one `read` writes.
  virtual int max_block() const = 0;
  // Decodes the next block in time order into out (room for max_block()); returns its samples, 0 at the end.
  virtual int read(float* out) = 0;
};

// A shared library opened at run time (the GPU libraries).
class DynLib {
 public:
  DynLib() = default;
  DynLib(const DynLib&) = delete;
  DynLib& operator=(const DynLib&) = delete;
  ~DynLib() { close(); }
  bool open(const std::string& path, std::string* error = nullptr) {
    close();
#if defined(_WIN32)
    std::wstring wp(path.size() + 1, L'\0');
    if (MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wp.data(), int(wp.size()))) h_ = LoadLibraryW(wp.c_str());
    if (!h_ && error) *error = "cannot load " + path;
#else
    h_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h_ && error) {
      const char* e = dlerror();
      *error = e ? e : "cannot load " + path;
    }
#endif
    return h_ != nullptr;
  }
  void* symbol(const char* name) const {
    if (!h_) return nullptr;
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(h_), name));
#else
    return dlsym(h_, name);
#endif
  }
  void close() {
    if (!h_) return;
#if defined(_WIN32)
    FreeLibrary(static_cast<HMODULE>(h_));
#else
    dlclose(h_);
#endif
    h_ = nullptr;
  }
  explicit operator bool() const { return h_ != nullptr; }

 private:
  void* h_ = nullptr;
};

}  // namespace irn::tts
