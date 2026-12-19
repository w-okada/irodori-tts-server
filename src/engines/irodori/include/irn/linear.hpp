// irodori: nn.Linear on the engine's threads.
// The small dense layers around the text backbone (condition projectors, Duration Predictor) are
// memory bound like the backbone itself; running them here keeps a second set of BLAS threads
// from competing with the engine's.  Nothing is allocated during `run`.
#pragma once
#include <string>
#include "conv.hpp"
#include "core.hpp"

namespace irn {

// Weight [oc][ic] (row-major float32, any alignment; typically a mapped file) as a packed 1-tap
// convolution ([ocp / 16][ic][16], see conv.hpp; ocp = oc rounded up to 16, extra rows zero).
// The threads share the packing: the source is read once and no intermediate copy is made.
inline irn::PackedConv pack_linear(irn::Arena& ar, irn::ThreadPool& pool, const float* weight, const float* bias,
                                    int oc, int ic) {
#if defined(IRN_ACCEL)
  if (irn::accel::pack_layout() != irn::accel::kNeon) return irn::accel::pack_linear(ar, weight, bias, oc, ic);
#endif
  const char* src = reinterpret_cast<const char*>(weight);
  irn::PackedConv pc;
  pc.ic = ic;
  pc.oc = (oc + 15) / 16 * 16;
  pc.nob = pc.oc / 16;
  pc.nsub = 1;
  float* f = ar.floats(size_t(pc.oc) * size_t(ic));  // zero-filled
  pool.parallel(pc.nob, [&](int ob, int) {
    float* dst = f + size_t(ob) * size_t(ic) * 16;
    for (int r = 0; r < 16 && ob * 16 + r < oc; ++r) {
      const char* row = src + (size_t(ob) * 16 + size_t(r)) * size_t(ic) * sizeof(float);
      for (int c = 0; c < ic; ++c) std::memcpy(dst + size_t(c) * 16 + r, row + size_t(c) * sizeof(float), sizeof(float));
    }
  });
  pc.sub[0].w = f;
  pc.sub[0].K = 1;
  float* b = ar.floats(size_t(pc.oc));
  if (bias) std::memcpy(b, bias, sizeof(float) * size_t(oc));
  pc.bias = b;
  pc.macs_per_t = uint64_t(oc) * uint64_t(ic);
  return pc;
}

class Linear {
 public:
  int in_dim = 0, out_dim = 0, max_rows = 0;

  // scratch: [pool.threads()] buffers of irn::kScratchFloats floats, owned by the caller.
  Linear(const float* weight, const float* bias, int oc, int ic, int rows, irn::ThreadPool& pool, float** scratch)
      : in_dim(ic), out_dim(oc), max_rows(rows), ar_(capacity(oc, ic, rows), false) {
    if (oc < 1 || ic < 1 || rows < 1) throw std::runtime_error("Linear: bad dimensions");
    ex_.pool = &pool;
    ex_.scratch = scratch;
#if defined(IRN_ACCEL)
    irn::accel::PackScope accel_scope(irn::accel::enabled(irn::accel::Part::Text) ? irn::accel::dense_layout(irn::accel::kDense) : irn::accel::kNeon);
#endif
    pc_ = pack_linear(ar_, pool, weight, bias, oc, ic);
    Y_ = ar_.floats(size_t(rows) * size_t(pc_.oc));
    ar_.prefault();
  }

  size_t arena_bytes() const { return ar_.bytes(); }

  // x: [rows][in_dim], y: [rows][out_dim] (any alignment)
  void run(const float* x, int rows, float* y) {
    if (rows < 1 || rows > max_rows) throw std::runtime_error("Linear: row count out of range");
    irn::ScopedDenormalsOff dn;
    irn::ConvIO io;
    io.src = x;
    io.src_C = in_dim;
    io.dst = Y_;
    io.dst_C = pc_.oc;
    io.T = rows;
    irn::conv_run(ex_, pc_, io);
    for (int t = 0; t < rows; ++t)
      std::memcpy(y + size_t(t) * out_dim, Y_ + size_t(t) * pc_.oc, sizeof(float) * size_t(out_dim));
  }

 private:
  static size_t capacity(int oc, int ic, int rows) {
    const size_t ocp = size_t(oc > 0 ? oc : 1) / 16 * 16 + 16;
    return (ocp * size_t(ic > 0 ? ic : 1) + ocp * (size_t(rows > 0 ? rows : 1) + 1)) * sizeof(float) + (size_t(1) << 16);
  }
  irn::Arena ar_;
  irn::Exec ex_;
  irn::PackedConv pc_;
  float* Y_ = nullptr;
};

}  // namespace irn
