// irodori: the GPU implementations of the three backends (backend.hpp).  Each one forwards to the C API of a
// GPU library that is opened at run time, so libirn itself never links against a GPU runtime:
//   cuda   libirn_cuda.so      irn_cuda_text_*  / irn_cuda_dit_*  / irn_cuda_dec_*    (Linux)
//   dx     irn_dx.dll          irn_dx_text_*    / irn_dx_dit_*    / irn_dx_dec_*      (Windows)
//   metal  libirn_metal.dylib  irn_metal_text_* / irn_metal_dit_* / irn_metal_dec_*   (macOS)
// The three libraries export functions of the same shape; only the configuration and information structs
// differ in a few fields, so one set of templates serves all of them.
//
// The library is looked for, in this order: the directory given to `set_backend_dir`, the directory in the
// environment variable IRN_BACKEND_DIR, the directory of the running executable, and at last the bare file
// name (the search path of the system's loader).
//
// What stays on the CPU with a GPU backend: the tokenizer, the reference audio (codec encoder and speaker
// encoder), the timestep embedding and the small heads of the duration predictor.
#pragma once
#include <stdint.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#elif !defined(_WIN32)
#include <unistd.h>
#endif
#include "backend.hpp"
#include "common.hpp"
#include "cpu_backend.hpp"
#include "json.hpp"
#include "safetensors.hpp"

// The C headers of the GPU libraries, for their struct layouts only (none of the functions they declare is
// referenced: everything is looked up by name).  Each header gets a namespace of its own because the headers
// of one library repeat the same enum.
namespace irn::tts::abi {
namespace cuda_text {
#include "../irn_cuda_text.h"
}
namespace cuda_dit {
#include "../irn_cuda_dit.h"
}
namespace cuda_dec {
#include "../irn_cuda_dec.h"
}
namespace dx_text {
#include "../irn_dx_text.h"
}
namespace dx_dit {
#include "../irn_dx_dit.h"
}
namespace dx_dec {
#include "../irn_dx_dec.h"
}
namespace metal_text {
#include "../irn_metal_text.h"
}
namespace metal_dit {
#include "../irn_metal_dit.h"
}
namespace metal_dec {
#include "../irn_metal_dec.h"
}
}  // namespace irn::tts::abi

namespace irn::tts {

struct CudaAbi {
  static constexpr int backend = kBackendCuda;
  static constexpr const char* prefix = "irn_cuda";
  using Text = abi::cuda_text::irn_cuda_text;
  using TextConfig = abi::cuda_text::irn_cuda_text_config;
  using TextInfo = abi::cuda_text::irn_cuda_text_info;
  using Dit = abi::cuda_dit::irn_cuda_dit;
  using DitConfig = abi::cuda_dit::irn_cuda_dit_config;
  using DitInfo = abi::cuda_dit::irn_cuda_dit_info;
  using Dec = abi::cuda_dec::irn_cuda_dec;
  using DecConfig = abi::cuda_dec::irn_cuda_dec_config;
  using DecInfo = abi::cuda_dec::irn_cuda_dec_info;
};
struct DxAbi {
  static constexpr int backend = kBackendDx;
  static constexpr const char* prefix = "irn_dx";
  using Text = abi::dx_text::irn_dx_text;
  using TextConfig = abi::dx_text::irn_dx_text_config;
  using TextInfo = abi::dx_text::irn_dx_text_info;
  using Dit = abi::dx_dit::irn_dx_dit;
  using DitConfig = abi::dx_dit::irn_dx_dit_config;
  using DitInfo = abi::dx_dit::irn_dx_dit_info;
  using Dec = abi::dx_dec::irn_dx_dec;
  using DecConfig = abi::dx_dec::irn_dx_dec_config;
  using DecInfo = abi::dx_dec::irn_dx_dec_info;
};
struct MetalAbi {
  static constexpr int backend = kBackendMetal;
  static constexpr const char* prefix = "irn_metal";
  using Text = abi::metal_text::irn_metal_text;
  using TextConfig = abi::metal_text::irn_metal_text_config;
  using TextInfo = abi::metal_text::irn_metal_text_info;
  using Dit = abi::metal_dit::irn_metal_dit;
  using DitConfig = abi::metal_dit::irn_metal_dit_config;
  using DitInfo = abi::metal_dit::irn_metal_dit_info;
  using Dec = abi::metal_dec::irn_metal_dec;
  using DecConfig = abi::metal_dec::irn_metal_dec_config;
  using DecInfo = abi::metal_dec::irn_metal_dec_info;
};

namespace detail {

inline std::mutex& backend_dir_mutex() {
  static std::mutex m;
  return m;
}
inline std::string& backend_dir_storage() {
  static std::string dir;
  return dir;
}

inline std::string executable_dir() {
  std::string path;
#if defined(_WIN32)
  std::wstring w(32768, L'\0');
  const DWORD n = GetModuleFileNameW(nullptr, w.data(), DWORD(w.size()));
  if (n > 0 && n < w.size()) {
    const int bytes = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(n), nullptr, 0, nullptr, nullptr);
    if (bytes > 0) {
      path.resize(size_t(bytes));
      WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(n), path.data(), bytes, nullptr, nullptr);
    }
  }
#elif defined(__APPLE__)
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  std::string buf(size, '\0');
  if (size && _NSGetExecutablePath(buf.data(), &size) == 0) path = buf.c_str();
#else
  std::string buf(4096, '\0');
  const ssize_t n = readlink("/proc/self/exe", buf.data(), buf.size());
  if (n > 0 && size_t(n) < buf.size()) path.assign(buf.data(), size_t(n));
#endif
  const size_t at = path.find_last_of("/\\");
  return at == std::string::npos ? std::string() : path.substr(0, at);
}

// Does this operating system have the backend at all?  (reason: why not)
inline bool backend_on_this_os(int backend, std::string* reason) {
#if defined(_WIN32)
  const int here = kBackendDx;
#elif defined(__APPLE__)
  const int here = kBackendMetal;
#else
  const int here = kBackendCuda;
#endif
  if (backend == here) return true;
  if (reason)
    *reason = std::string("the ") + backend_name(backend) + " backend is for " +
              (backend == kBackendCuda ? "Linux" : backend == kBackendDx ? "Windows" : "macOS");
  return false;
}

}  // namespace detail

// The directory the GPU libraries are loaded from (empty: the default search).
inline void set_backend_dir(const std::string& dir) {
  std::lock_guard<std::mutex> lock(detail::backend_dir_mutex());
  detail::backend_dir_storage() = dir;
}

// The functions of one GPU library.  Loaded once and kept for the life of the process.
template <class A>
struct GpuApi {
  void (*text_config_init)(typename A::TextConfig*) = nullptr;
  int (*text_create)(const typename A::TextConfig*, typename A::Text**) = nullptr;
  int (*text_get_info)(const typename A::Text*, typename A::TextInfo*) = nullptr;
  int (*text_encode)(typename A::Text*, int32_t, const int64_t*, int32_t, float*) = nullptr;
  int (*text_duration_hidden)(typename A::Text*, const float*, int32_t, const float*, float*) = nullptr;
  const char* (*text_last_error)() = nullptr;
  void (*text_destroy)(typename A::Text*) = nullptr;

  void (*dit_config_init)(typename A::DitConfig*) = nullptr;
  int (*dit_create)(const typename A::DitConfig*, typename A::Dit**) = nullptr;
  int (*dit_get_info)(const typename A::Dit*, typename A::DitInfo*) = nullptr;
  int (*dit_set_context)(typename A::Dit*, const float* const*, const int32_t*, const float*, float) = nullptr;
  int (*dit_sample)(typename A::Dit*, const float*, int32_t, const float*, const float*, int32_t, float*) = nullptr;
  const char* (*dit_last_error)() = nullptr;
  void (*dit_destroy)(typename A::Dit*) = nullptr;

  void (*dec_config_init)(typename A::DecConfig*) = nullptr;
  int (*dec_create)(const typename A::DecConfig*, typename A::Dec**) = nullptr;
  int (*dec_get_info)(const typename A::Dec*, typename A::DecInfo*) = nullptr;
  int (*dec_stream_begin)(typename A::Dec*, const float*, int32_t) = nullptr;
  int64_t (*dec_stream_read)(typename A::Dec*, float*, int64_t) = nullptr;
  const char* (*dec_last_error)() = nullptr;
  void (*dec_destroy)(typename A::Dec*) = nullptr;

  std::string path;  // where the library was found

  // The loaded library, or nullptr with the reason in *error.  A failure is not remembered: the next call
  // looks again, so a library that was put in place later is found without restarting.
  static const GpuApi* get(std::string* error) {
    static std::mutex m;
    static DynLib lib;  // never closed
    static GpuApi api;
    static bool ready = false;
    std::lock_guard<std::mutex> lock(m);
    if (ready) return &api;
    if (!detail::backend_on_this_os(A::backend, error)) return nullptr;
    const std::string name = backend_library(A::backend);
    std::vector<std::string> candidates;
    {
      std::lock_guard<std::mutex> dir_lock(detail::backend_dir_mutex());
      if (!detail::backend_dir_storage().empty()) candidates.push_back(detail::backend_dir_storage() + "/" + name);
    }
    if (const char* env = std::getenv("IRN_BACKEND_DIR"); env && *env) candidates.push_back(std::string(env) + "/" + name);
    if (const std::string exe = detail::executable_dir(); !exe.empty()) candidates.push_back(exe + "/" + name);
    candidates.push_back(name);
    std::string looked, broken;
    for (const std::string& candidate : candidates) {
      std::string why;
      if (lib.open(candidate, &why)) {
        api.path = candidate;
        break;
      }
      if (candidate != name && file_exists(candidate)) {  // it is there but does not load: a missing dependency
        broken = candidate + " could not be loaded (" + why + ")";
        break;
      }
      if (candidate != name) looked += (looked.empty() ? "" : ", ") + parent(candidate);
    }
    if (!lib) {
      if (error)
        *error = !broken.empty() ? broken
                                 : name + " was not found (looked in " + (looked.empty() ? "" : looked + " and ") +
                                       "the loader's search path)";
      return nullptr;
    }
    std::string missing;
    auto bind = [&](auto& slot, const char* suffix) {
      const std::string symbol = std::string(A::prefix) + suffix;
      slot = reinterpret_cast<std::remove_reference_t<decltype(slot)>>(lib.symbol(symbol.c_str()));
      if (!slot && missing.empty()) missing = symbol;
    };
    bind(api.text_config_init, "_text_config_init");
    bind(api.text_create, "_text_create");
    bind(api.text_get_info, "_text_get_info");
    bind(api.text_encode, "_text_encode");
    bind(api.text_duration_hidden, "_text_duration_hidden");
    bind(api.text_last_error, "_text_last_error");
    bind(api.text_destroy, "_text_destroy");
    bind(api.dit_config_init, "_dit_config_init");
    bind(api.dit_create, "_dit_create");
    bind(api.dit_get_info, "_dit_get_info");
    bind(api.dit_set_context, "_dit_set_context");
    bind(api.dit_sample, "_dit_sample");
    bind(api.dit_last_error, "_dit_last_error");
    bind(api.dit_destroy, "_dit_destroy");
    bind(api.dec_config_init, "_dec_config_init");
    bind(api.dec_create, "_dec_create");
    bind(api.dec_get_info, "_dec_get_info");
    bind(api.dec_stream_begin, "_dec_stream_begin");
    bind(api.dec_stream_read, "_dec_stream_read");
    bind(api.dec_last_error, "_dec_last_error");
    bind(api.dec_destroy, "_dec_destroy");
    if (!missing.empty()) {
      if (error) *error = api.path + " has no function " + missing + " (the library is from another version)";
      lib.close();
      return nullptr;
    }
    ready = true;
    return &api;
  }

 private:
  static std::string parent(const std::string& path) {
    const size_t at = path.find_last_of("/\\");
    return at == std::string::npos ? std::string(".") : path.substr(0, at);
  }
  static bool file_exists(const std::string& path) {
    FILE* fp = irn::fopen_utf8(path, "rb");
    if (fp) std::fclose(fp);
    return fp != nullptr;
  }
};

namespace detail {

template <class A>
const GpuApi<A>& gpu_api() {
  std::string why;
  const GpuApi<A>* api = GpuApi<A>::get(&why);
  if (!api) throw Error(kErrUnsupported, std::string("the ") + backend_name(A::backend) + " backend cannot be used: " + why);
  return *api;
}

inline std::string gpu_message(const char* what, const char* (*last_error)()) {
  const char* e = last_error ? last_error() : nullptr;
  return std::string(what) + ": " + (e && *e ? e : "unknown error");
}

// Named float32 tensors in the form the GPU libraries take them.
struct TensorList {
  std::vector<const char*> names;
  std::vector<const float*> data;
  std::vector<const int64_t*> shape;
  std::vector<int32_t> ndim;
  explicit TensorList(const DitWeights& w) {
    for (const auto& kv : w) {
      names.push_back(kv.first.c_str());
      data.push_back(kv.second.data);
      shape.push_back(kv.second.shape.data());
      ndim.push_back(int32_t(kv.second.shape.size()));
    }
  }
  template <class C>
  void put(C& c) const {
    c.n_tensors = int32_t(names.size());
    c.names = names.data();
    c.data = data.data();
    c.shape = shape.data();
    c.ndim = ndim.data();
  }
};

// The device index, for the libraries whose configuration has one (Direct3D 12; Metal keeps the field unused).
// CUDA uses the first visible device: choose with CUDA_VISIBLE_DEVICES.
template <class C>
void put_device(C& c, int device) {
  if constexpr (requires { c.adapter; }) {
    c.adapter = device < 0 ? -1 : device;
  } else {
    if (device > 0)
      throw Error(kErrUnsupported, "the cuda backend always uses the first visible GPU; choose another one with the "
                                   "environment variable CUDA_VISIBLE_DEVICES");
  }
}

}  // namespace detail

template <class A>
class GpuText : public TextBackend {
 public:
  GpuText(const SafeTensors& w, const Json& model_cfg, const Json& bert_cfg, bool with_caption, bool with_duration,
          int device)
      : api_(detail::gpu_api<A>()) {
    std::vector<std::string> prefixes = {"pretrained_text_backbone.backbone.", "text_encoder.", "text_norm."};
    if (with_caption)
      for (const char* p : {"pretrained_caption_backbone.backbone.", "caption_encoder.", "caption_norm.", "style_encoder.",
                            "style_norm."})
        prefixes.push_back(p);
    if (with_duration) prefixes.push_back("duration_predictor.");
    // The token embedding tables are read from this map (a view into the model file) for every call, so the
    // model file must stay open for as long as this object lives: the engine owns both.
    weights_ = w.subset(prefixes);
    const detail::TensorList tensors(weights_);
    const BertOptions opt = CpuText::bert_options(bert_cfg);
    const Json* types = bert_cfg.find("layer_types");
    std::vector<int32_t> local;
    for (size_t i = 0; i < types->arr.size(); ++i) local.push_back(i % size_t(opt.global_every) == 0 ? 0 : 1);

    typename A::TextConfig c;
    api_.text_config_init(&c);
    if (c.struct_size != sizeof(c)) throw Error(kErrLoad, api_.path + " is from another version (text configuration)");
    tensors.put(c);
    c.heads = opt.heads;
    c.layers = int32_t(local.size());
    c.local = local.data();
    c.window = opt.local_window;
    c.theta_global = opt.theta_global;
    c.theta_local = opt.theta_local;
    c.bert_eps = opt.eps;
    c.norm_eps = float(model_cfg.number("norm_eps", 1e-5));
    c.max_text = int32_t(model_cfg.integer("max_text_len", 1024));
    c.max_caption = int32_t(std::max(model_cfg.integer("max_voice_len", 256), model_cfg.integer("max_style_len", 256)));
    c.caption = with_caption ? 1 : 0;
    c.duration = with_duration ? 1 : 0;
    detail::put_device(c, device);
    if (api_.text_create(&c, &h_) != 0 || !h_)
      throw Error(kErrLoad, detail::gpu_message("the text encoder on the GPU could not be created", api_.text_last_error));
    typename A::TextInfo info{};
    if (api_.text_get_info(h_, &info) != 0) {
      api_.text_destroy(h_);
      throw Error(kErrLoad, detail::gpu_message("text encoder", api_.text_last_error));
    }
    text_dim = info.text_dim;
    caption_dim = with_caption ? info.caption_dim : int(model_cfg.integer("caption_dim", info.text_dim));
    dur_dim = info.dur_dim;
    dur_blocks = info.dur_blocks;
    max_text = info.max_text;
    max_caption = info.max_caption;
    has_caption = with_caption;
    try {
      for (int i = 0; i < dur_blocks; ++i) {
        norms_.push_back(w.floats("duration_predictor.token_blocks." + std::to_string(i) + ".norm.weight"));
        if (int(norms_.back().size()) != dur_dim) throw Error(kErrLoad, "duration predictor: unexpected dimensions");
      }
    } catch (...) {
      api_.text_destroy(h_);
      throw;
    }
    coef_.resize(size_t(dur_blocks) * 3 * size_t(dur_dim));
  }
  ~GpuText() override { api_.text_destroy(h_); }

  void encode(int kind, const int32_t* ids, int n, float* out) override {
    const bool text = kind == kCondText;
    if (!text && !has_caption) throw Error(kErrUnsupported, "the caption encoder is not loaded");
    if (n < 1 || n > (text ? max_text : max_caption)) throw Error(kErrArg, "token count out of range");
    ids_.assign(ids, ids + n);
    if (api_.text_encode(h_, kind, ids_.data(), n, out) != 0)
      throw Error(kErrRun, detail::gpu_message("text encoder", api_.text_last_error));
  }

  void duration_hidden(const float* state, int n, const float* mod, float* out) override {
    if (!dur_blocks) throw Error(kErrUnsupported, "the model has no duration predictor");
    const size_t dim = size_t(dur_dim);
    // per block: shift | norm.weight * (1 + scale) | tanh(gate)
    for (int b = 0; b < dur_blocks; ++b) {
      const float* m = mod + size_t(b) * 3 * dim;
      float* c = coef_.data() + size_t(b) * 3 * dim;
      const float* norm = norms_[size_t(b)].data();
      for (size_t i = 0; i < dim; ++i) {
        c[i] = m[i];
        c[dim + i] = norm[i] * (m[dim + i] + 1.0f);
        c[2 * dim + i] = std::tanh(m[2 * dim + i]);
      }
    }
    if (api_.text_duration_hidden(h_, state, n, coef_.data(), out) != 0)
      throw Error(kErrRun, detail::gpu_message("duration predictor", api_.text_last_error));
  }

 private:
  const GpuApi<A>& api_;
  typename A::Text* h_ = nullptr;
  DitWeights weights_;
  std::vector<std::vector<float>> norms_;
  std::vector<float> coef_;
  std::vector<int64_t> ids_;
};

template <class A>
class GpuDit : public DitBackend {
 public:
  GpuDit(const SafeTensors& w, int frames, int ctx, float eps, int device) : api_(detail::gpu_api<A>()) {
    const DitWeights weights = w.subset({"in_proj.", "blocks.", "out_norm.", "out_proj."});
    const detail::TensorList tensors(weights);
    typename A::DitConfig c;
    api_.dit_config_init(&c);
    if (c.struct_size != sizeof(c)) throw Error(kErrLoad, api_.path + " is from another version (DiT configuration)");
    tensors.put(c);
    c.max_frames = frames;
    c.max_ctx = ctx;
    c.norm_eps = eps;
    detail::put_device(c, device);
    if (api_.dit_create(&c, &h_) != 0 || !h_)
      throw Error(kErrLoad, detail::gpu_message("the DiT on the GPU could not be created", api_.dit_last_error));
    typename A::DitInfo info{};
    if (api_.dit_get_info(h_, &info) != 0) {
      api_.dit_destroy(h_);
      throw Error(kErrLoad, detail::gpu_message("DiT", api_.dit_last_error));
    }
    dim = info.dim;
    latent_dim = info.latent_dim;
    out_dim = info.out_dim;
    max_frames = info.max_frames;
    max_ctx = info.max_ctx;
    for (int i = 0; i < kDitCtx; ++i) ctx_dim[i] = info.ctx_dim[i];
    if constexpr (requires { info.adapter; }) device_name = info.adapter;
  }
  ~GpuDit() override { api_.dit_destroy(h_); }

  std::string device_name;  // name of the GPU, when the library reports one

  void set_context(const float* const states[kDitCtx], const int n[kDitCtx]) override {
    int32_t counts[kDitCtx];
    for (int i = 0; i < kDitCtx; ++i) counts[i] = n[i];
    if (api_.dit_set_context(h_, states, counts, nullptr, 0.0f) != 0)
      throw Error(kErrRun, detail::gpu_message("DiT context", api_.dit_last_error));
  }
  // The whole loop runs on the device in one call, so `cancel` is looked at before and after it only.
  bool sample(float* x, int frames, const float* conds, const float* mix, int steps,
              const std::atomic<bool>& cancel) override {
    if (cancel.load(std::memory_order_relaxed)) return false;
    noise_.assign(x, x + size_t(frames) * size_t(latent_dim));
    if (api_.dit_sample(h_, noise_.data(), frames, conds, mix, steps, x) != 0)
      throw Error(kErrRun, detail::gpu_message("DiT sampling", api_.dit_last_error));
    return !cancel.load(std::memory_order_relaxed);
  }

 private:
  const GpuApi<A>& api_;
  typename A::Dit* h_ = nullptr;
  std::vector<float> noise_;
};

template <class A>
class GpuDecoder : public DecoderBackend {
 public:
  GpuDecoder(const std::string& weights_path, int frames, int device) : api_(detail::gpu_api<A>()) {
    typename A::DecConfig c;
    api_.dec_config_init(&c);
    if (c.struct_size != sizeof(c)) throw Error(kErrLoad, api_.path + " is from another version (decoder configuration)");
    c.weights_path = weights_path.c_str();
    c.max_frames = frames;
    detail::put_device(c, device);
    if (api_.dec_create(&c, &h_) != 0 || !h_)
      throw Error(kErrLoad, detail::gpu_message("the decoder on the GPU could not be created", api_.dec_last_error));
    typename A::DecInfo info{};
    if (api_.dec_get_info(h_, &info) != 0 || info.window < 1 || info.hop < 1) {
      api_.dec_destroy(h_);
      throw Error(kErrLoad, detail::gpu_message("decoder", api_.dec_last_error));
    }
    sample_rate = info.sample_rate;
    hop = info.hop;
    latent_dim = info.latent_dim;
    max_frames = info.max_frames;
    const int window = info.window < info.max_frames ? info.window : info.max_frames;
    block_ = window * info.hop;
  }
  ~GpuDecoder() override { api_.dec_destroy(h_); }

  void begin(const float* z, int frames) override {
    if (frames < 1 || frames > max_frames) throw Error(kErrArg, "frame count out of range");
    if (api_.dec_stream_begin(h_, z, frames) != 0)
      throw Error(kErrRun, detail::gpu_message("decoder", api_.dec_last_error));
  }
  int max_block() const override { return block_; }
  int read(float* out) override {
    const int64_t n = api_.dec_stream_read(h_, out, block_);
    if (n < 0 || n > block_) throw Error(kErrRun, detail::gpu_message("decoder", api_.dec_last_error));
    return int(n);
  }

 private:
  const GpuApi<A>& api_;
  typename A::Dec* h_ = nullptr;
  int block_ = 0;
};

// What the engine asks for: the three parts of one backend.
struct GpuParts {
  std::unique_ptr<TextBackend> text;
  std::unique_ptr<DitBackend> dit;
  std::unique_ptr<DecoderBackend> decoder;
  std::string device_name;
};

template <class A>
GpuParts make_gpu_parts(const SafeTensors& w, const Json& model_cfg, const Json& bert_cfg, const std::string& codec_path,
                        bool with_caption, bool with_duration, int frames, int ctx, float eps, int device) {
  GpuParts p;
  // the DiT first: on Direct3D 12 and Metal the first part of the process makes the device the others share
  auto dit = std::make_unique<GpuDit<A>>(w, frames, ctx, eps, device);
  p.device_name = dit->device_name;
  p.dit = std::move(dit);
  w.release_pages();  // macOS: keeps the peak of the resident memory down while loading
  p.text = std::make_unique<GpuText<A>>(w, model_cfg, bert_cfg, with_caption, with_duration, device);
  w.release_pages();
  // an empty codec_path: the caller brings its own decoder (the fast decoder, which runs on the CPU)
  if (!codec_path.empty()) p.decoder = std::make_unique<GpuDecoder<A>>(codec_path, frames, device);
  return p;
}

inline GpuParts make_gpu_parts(int backend, const SafeTensors& w, const Json& model_cfg, const Json& bert_cfg,
                               const std::string& codec_path, bool with_caption, bool with_duration, int frames, int ctx,
                               float eps, int device) {
  switch (backend) {
    case kBackendCuda:
      return make_gpu_parts<CudaAbi>(w, model_cfg, bert_cfg, codec_path, with_caption, with_duration, frames, ctx, eps, device);
    case kBackendDx:
      return make_gpu_parts<DxAbi>(w, model_cfg, bert_cfg, codec_path, with_caption, with_duration, frames, ctx, eps, device);
    case kBackendMetal:
      return make_gpu_parts<MetalAbi>(w, model_cfg, bert_cfg, codec_path, with_caption, with_duration, frames, ctx, eps, device);
    default:
      throw Error(kErrArg, "unknown backend");
  }
}

// 1 = the backend's library loads on this machine; 0 = not, with the reason.  Nothing is created on the GPU.
inline bool gpu_backend_status(int backend, std::string* reason) {
  switch (backend) {
    case kBackendCuda: {
      if (!GpuApi<CudaAbi>::get(reason)) return false;
#if !defined(_WIN32) && !defined(__APPLE__)
      // the CUDA runtime loads without a driver; the driver's library tells whether there is an NVIDIA GPU set up
      DynLib driver;
      if (!driver.open("libcuda.so.1")) {
        if (reason) *reason = "the NVIDIA driver (libcuda.so.1) was not found";
        return false;
      }
#endif
      return true;
    }
    case kBackendDx:
      return GpuApi<DxAbi>::get(reason) != nullptr;
    case kBackendMetal:
      return GpuApi<MetalAbi>::get(reason) != nullptr;
    default:
      if (reason) *reason = "unknown backend";
      return false;
  }
}

}  // namespace irn::tts
