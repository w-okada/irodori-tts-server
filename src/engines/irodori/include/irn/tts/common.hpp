// irodori: pieces shared by the parts of the text-to-speech core (errors, dense layers on the
// engine's threads, small float32 helpers).
#pragma once
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "../core.hpp"
#include "../dit.hpp"
#include "../linear.hpp"

namespace irn::tts {

// Error with the code the C API returns (values of IRN_TTS_ERR_* in irn_tts.h).
enum : int {
  kErrArg = -1,
  kErrLoad = -2,
  kErrRun = -3,
  kErrUnsupported = -4,
  kErrBuffer = -5,
  kErrCancelled = -6,
  kErrState = -7,
  kErrVoice = -8,
};

struct Error : std::runtime_error {
  int code;
  Error(int c, const std::string& what) : std::runtime_error(what), code(c) {}
};

// The thread pool of the engine and the per-thread scratch of the dense layers that run on it.
// Everything that uses it runs one after another (the engine does one thing at a time).
struct Threads {
  irn::ThreadPool pool;
  irn::Arena ar;
  std::vector<float*> scratch;
  Threads(int threads, const std::vector<int>& cpus, int spin_us)
      : pool(threads, cpus, spin_us), ar(size_t(threads) * irn::kScratchFloats * sizeof(float) + 4096, false) {
    for (int i = 0; i < threads; ++i) scratch.push_back(ar.floats(irn::kScratchFloats));
    ar.prefault();
  }
};

// nn.Linear (y = x W^T + b) on the engine's threads.  Rows are processed `block` at a time, so the object
// keeps only a small output buffer however many rows a call has.
class Dense {
 public:
  int in_dim = 0, out_dim = 0;

  Dense() = default;
  // weight: [out_dim][in_dim] row-major float32 (any alignment), bias: [out_dim] or nullptr.  Both are copied.
  Dense(Threads& th, const float* weight, const float* bias, int out, int in, int block = 128)
      : in_dim(in), out_dim(out), lin_(std::make_unique<Linear>(weight, bias, out, in, block, th.pool, th.scratch.data())) {}
  Dense(Threads& th, const DitTensor& weight, const DitTensor* bias = nullptr, int block = 128) {
    if (weight.shape.size() != 2) throw std::runtime_error("dense layer: the weight is not a matrix");
    if (bias && (bias->shape.size() != 1 || bias->shape[0] != weight.shape[0]))
      throw std::runtime_error("dense layer: the bias does not match the weight");
    out_dim = int(weight.shape[0]);
    in_dim = int(weight.shape[1]);
    lin_ = std::make_unique<Linear>(weight.data, bias ? bias->data : nullptr, out_dim, in_dim, block, th.pool,
                                    th.scratch.data());
  }
  explicit operator bool() const { return bool(lin_); }

  // x: [rows][in_dim], y: [rows][out_dim]
  void run(const float* x, int rows, float* y) const {
    for (int r = 0; r < rows; r += lin_->max_rows) {
      const int n = rows - r < lin_->max_rows ? rows - r : lin_->max_rows;
      lin_->run(x + size_t(r) * size_t(in_dim), n, y + size_t(r) * size_t(out_dim));
    }
  }
  std::vector<float> operator()(const std::vector<float>& x, int rows) const {
    std::vector<float> y(size_t(rows) * size_t(out_dim));
    run(x.data(), rows, y.data());
    return y;
  }

 private:
  std::unique_ptr<Linear> lin_;
};

// Two weights with the same input stacked into one layer (the outputs follow one another).
inline Dense stacked_dense(Threads& th, const std::vector<DitTensor>& parts, int block = 128) {
  if (parts.empty()) throw std::runtime_error("dense layer: nothing to stack");
  const int in = int(parts[0].shape.at(1));
  int out = 0;
  for (const DitTensor& p : parts) {
    if (p.shape.size() != 2 || p.shape[1] != in) throw std::runtime_error("dense layer: stacked weights differ in width");
    out += int(p.shape[0]);
  }
  std::vector<float> w(size_t(out) * size_t(in));
  size_t at = 0;
  for (const DitTensor& p : parts) {
    const size_t n = size_t(p.shape[0]) * size_t(in);
    std::memcpy(w.data() + at, p.data, n * sizeof(float));
    at += n;
  }
  return Dense(th, w.data(), nullptr, out, in, block);
}

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

// torch.nn.functional.softplus (identity above 20)
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

inline std::vector<float> copy_floats(const DitTensor& t) {
  size_t n = 1;
  for (int64_t s : t.shape) n *= size_t(s);
  std::vector<float> v(n);
  if (n) std::memcpy(v.data(), t.data, n * sizeof(float));
  return v;
}

}  // namespace irn::tts
