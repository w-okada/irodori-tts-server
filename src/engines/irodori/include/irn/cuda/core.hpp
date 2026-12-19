// irodori: CUDA 版の共通部品 (TensorRT を使わない GPU 実装の土台)。Linux + NVIDIA GPU。
// 行列積は cuBLAS、それ以外は自前のカーネル (src/cuda/kernels.cu、宣言は kernels.hpp)。fp32 のみ。
//   Context … ストリームと cuBLAS のハンドル。TF32 は使わない (cublasSetMathMode で明示)。
//   DevBuf  … デバイス上の float の配列 (大きくなる方向にだけ確保し直す)
//   PinBuf  … ホストのページ固定メモリ (非同期の転送用)
//   Profile … 調査用: 演算の種類ごとの時間 (有効なときは演算ごとに同期するので遅くなる)
// DiT 以外 (本文エンコーダなど) からも使えるよう、モデルに依存するものはここに置かない。
#pragma once
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace irn::cuda {

inline double wall_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void cu(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("cuda: ") + what + ": " + cudaGetErrorString(e));
}
inline void cb(cublasStatus_t s, const char* what) {
  if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("cublas: ") + what + ": status " + std::to_string(int(s)));
}

// 重み: 名前 → float32 の配列 (呼び出し側が持つメモリを指す)
struct TensorView {
  const float* data = nullptr;
  std::vector<int64_t> shape;
  size_t size() const {
    size_t n = 1;
    for (int64_t d : shape) n *= size_t(d);
    return n;
  }
};
using Weights = std::unordered_map<std::string, TensorView>;
inline const TensorView& tensor(const Weights& w, const std::string& name, std::vector<int64_t> shape = {}) {
  auto it = w.find(name);
  if (it == w.end()) throw std::runtime_error("missing tensor: " + name);
  if (!shape.empty() && it->second.shape != shape) throw std::runtime_error("unexpected shape: " + name);
  return it->second;
}

struct Profile {
  bool on = false;
  std::map<std::string, std::pair<double, long>> t;  // 種類 → (合計 ms、回数)
  double last = 0;
};

struct Context {
  cudaStream_t stream = nullptr;
  cublasHandle_t blas = nullptr;
  Profile prof;
  Context() {
    // TF32 を確実に使わせない: cuBLAS は既定でも使わないが、明示する。環境変数は念のため。
    setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
    cu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    cb(cublasCreate(&blas), "cublasCreate");
    cb(cublasSetStream(blas, stream), "cublasSetStream");
    cb(cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");  // CUBLAS_TF32_TENSOR_OP_MATH を立てない
    cb(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_HOST), "cublasSetPointerMode");
  }
  ~Context() {
    if (blas) cublasDestroy(blas);
    if (stream) cudaStreamDestroy(stream);
  }
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
  void sync() { cu(cudaStreamSynchronize(stream), "cudaStreamSynchronize"); }
  // 調査用: 直前の演算が終わるまで待ち、その時間を kind に足す
  void mark(const char* kind) {
    if (!prof.on) return;
    sync();
    const double now = wall_ms();
    auto& e = prof.t[kind];
    e.first += now - prof.last;
    e.second += 1;
    prof.last = now;
  }
  void profile_begin() {
    if (!prof.on) return;
    sync();
    prof.last = wall_ms();
  }
};

struct DevBuf {
  float* p = nullptr;
  size_t n = 0;  // 要素数
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  ~DevBuf() {
    if (p) cudaFree(p);
  }
  // 中身は保たない
  void ensure(size_t elems) {
    if (elems <= n) return;
    if (p) cudaFree(p);
    p = nullptr;
    n = 0;
    cu(cudaMalloc(reinterpret_cast<void**>(&p), elems * sizeof(float)), "cudaMalloc");
    n = elems;
  }
  void upload(const float* src, size_t elems) {
    ensure(elems);
    cu(cudaMemcpy(p, src, elems * sizeof(float), cudaMemcpyHostToDevice), "upload");
  }
};

struct PinBuf {
  float* p = nullptr;
  size_t n = 0;
  PinBuf() = default;
  PinBuf(const PinBuf&) = delete;
  PinBuf& operator=(const PinBuf&) = delete;
  ~PinBuf() {
    if (p) cudaFreeHost(p);
  }
  void ensure(size_t elems) {
    if (elems <= n) return;
    if (p) cudaFreeHost(p);
    p = nullptr;
    n = 0;
    cu(cudaMallocHost(reinterpret_cast<void**>(&p), elems * sizeof(float)), "cudaMallocHost");
    n = elems;
  }
};

}  // namespace irn::cuda
