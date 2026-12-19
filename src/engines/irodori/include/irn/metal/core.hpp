// irodori: Metal (コンピュートシェーダー) 版の共通部品。Apple シリコンの Mac。fp32 のみ。Objective-C++ (ARC) で読むこと。
//   Context … デバイス、コマンドキュー、コマンドバッファ、転送用のバッファ、時間の計測
//   DevBuf  … デバイス上の float の配列 (storageModeShared。ホストからも同じメモリが見える。大きくなる方向にだけ確保し直す)
//   Kernel  … MSL のコンピュートシェーダー 1 つ (実行時に newLibraryWithSource でコンパイルする)
// 作りは Direct3D 12 版 (irn/dx/core.hpp) と同じ: 演算は cx.run(kernel, 入力, 出力, 定数, グループ数) で積み、cx.flush() で
// 実行を待つ。バッファは「リソース + 要素の位置」(Ref) で渡し、シェーダーからは off 番目の要素が先頭に見える。
//
// D3D12 版との違い:
//   - 統合メモリなので、ホスト → デバイスの転送は、積んだ仕事が無ければバッファへ直接書く (写しは 1 回)。
//     積んだ仕事があるときは順序を保つため、中継用のバッファに書いて GPU 側の複写を積む。
//   - 積んだ仕事の見積もり (行列積の積和の数) が一定量を超えるたびにコマンドバッファを区切って投入する (待たない)。
//     1 本のコマンドバッファが GPU を長く占有しないようにするため (画面の描画と同じ GPU を使う)。
//   - 範囲の検査: Metal のバッファにも範囲外アクセスの保護は無いので、D3D12 版と同じく Context::need を常に通す。
//     加えて run() が、渡された位置がバッファの中にあることと 4 要素の倍数であること (シェーダーは float4 で読む) を確かめる。
//   - コマンドバッファがエラーで終わるか、待ち時間が上限 (既定 60 秒、IRN_METAL_TIMEOUT_MS) を超えたら例外を投げ、
//     以後の呼び出しをすべて断る (止めて原因を調べるため)。
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if !__has_feature(objc_arc)
#error "irn/metal needs ARC (-fobjc-arc)"
#endif

namespace irn::metal {

using UINT = uint32_t;

inline double wall_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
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

class Context;

struct DevBuf {
  id<MTLBuffer> res = nil;
  float* ptr = nullptr;  // res の中身 (ホストから見える)
  size_t n = 0;          // 要素数 (float)
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  inline void ensure(Context& cx, size_t elems);  // 中身は保たない (新しく確保したぶんは 0)
  inline void upload(Context& cx, const float* src, size_t elems);
};

// バッファの中の位置 (要素単位)。シェーダーからは off 番目の要素が先頭に見える。
struct Ref {
  DevBuf* buf = nullptr;
  size_t off = 0;
  Ref() = default;
  Ref(DevBuf& b, size_t o = 0) : buf(&b), off(o) {}
  Ref(DevBuf* b, size_t o = 0) : buf(b), off(o) {}
  Ref operator+(size_t o) const { return Ref(buf, off + o); }
};

struct Kernel {
  id<MTLComputePipelineState> pso = nil;
  int nsrv = 0, nuav = 0, nconst = 0;  // 読むだけのバッファ、読み書きするバッファ、32 ビット定数の個数
  int tx = 1, ty = 1, tz = 1;          // 1 グループのスレッド数
  std::string name;
  double compile_ms = 0;
};

struct Profile {
  bool on = false;
  std::map<std::string, std::pair<double, long>> t;  // 種類 → (合計 ms、回数)
};

class Context {
 public:
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  std::string adapter_name;
  Profile prof;
  double compile_ms = 0;  // シェーダーのコンパイルとパイプラインの作成にかかった時間の合計 (壁時計)
  int kernels_made = 0;
  long flushes = 0, dispatches = 0, commits = 0;
  size_t buffer_bytes = 0;      // DevBuf として確保した合計
  double gpu_ms = 0;            // 完了したコマンドバッファの GPU 上の時間の合計 (flush のたびに足す)
  double cost_budget = 6e9;     // 積和の見積もりがこれを超えたらコマンドバッファを区切る (M1 で 10〜20 ms 程度)
  int max_dispatches = 256;     // 1 本のコマンドバッファに積む演算の数の上限
  double timeout_ms = 60000.0;  // flush の待ち時間の上限

  // adapter_index は使わない (D3D12 版と引数をそろえるため)。既定のデバイス (Apple シリコンでは内蔵 GPU) を使う。
  explicit Context(int adapter_index = -1) {
    (void)adapter_index;
    @autoreleasepool {
      dev = MTLCreateSystemDefaultDevice();
      if (!dev) {
        // 画面を持たないプロセス (CoreGraphics を読み込んでいない Python など) では nil が返ることがあるので、一覧から取る
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (all.count > 0) dev = all[0];
      }
      if (!dev) throw std::runtime_error("metal: no device (MTLCreateSystemDefaultDevice and MTLCopyAllDevices found none)");
      queue = [dev newCommandQueue];
      if (!queue) throw std::runtime_error("metal: newCommandQueue failed");
      adapter_name = [[dev name] UTF8String];
    }
    if (const char* e = std::getenv("IRN_METAL_TIMEOUT_MS")) timeout_ms = std::atof(e);
    if (const char* e = std::getenv("IRN_METAL_COST_BUDGET")) cost_budget = std::atof(e);
    if (const char* e = std::getenv("IRN_METAL_MAX_DISPATCHES")) max_dispatches = std::max(1, std::atoi(e));
  }
  ~Context() {
    try {
      if (dev && !failed_) flush();
    } catch (...) {
    }
  }
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  bool failed() const { return failed_; }
  const std::string& failure() const { return failure_; }

  // 積んだ仕事をすべて投入し、終わるまで待つ。読み戻しの写しもここで行う。
  void flush() {
    if (failed_) throw std::runtime_error("metal: device is in a failed state: " + failure_);
    if (!dirty_) return;
    @autoreleasepool {
      // 待つ相手が要るので、最後の 1 本は必ず作る (空でもよい)
      if (!cb_) begin();
      id<MTLCommandBuffer> last = cb_;
      commit_current();
      wait(last);
      for (id<MTLCommandBuffer> c : inflight_) {
        if (c.status == MTLCommandBufferStatusError || c.error) fail(c);
        const double g = (c.GPUEndTime - c.GPUStartTime) * 1e3;
        if (g > 0) gpu_ms += g;
        if (g > max_cb_ms) max_cb_ms = g;
      }
      inflight_.clear();
    }
    ++flushes;
    dirty_ = false;
    for (const Download& d : downloads_) std::memcpy(d.dst, reinterpret_cast<const char*>(rb_.ptr) + d.off, d.bytes);
    downloads_.clear();
    up_used_ = 0;
    rb_used_ = 0;
  }
  double max_cb_ms = 0;  // これまでのコマンドバッファ 1 本の GPU 上の時間の最大 (調査用)

  // 見積もり (積和の数) を足す。行列積が呼ぶ。
  void add_cost(double macs) { pending_cost_ += macs; }

  // ---- 転送 ----
  // ホスト → デバイス (戻った時点で src は不要)
  void upload(Ref dst, const float* src, size_t elems) {
    if (!dst.buf) throw std::runtime_error("upload: missing buffer");
    need(dst, elems, "upload");
    if (elems == 0) return;
    if (failed_) throw std::runtime_error("metal: device is in a failed state: " + failure_);
    if (dirty_ && (up_used_ + elems > up_.n)) flush();
    if (!dirty_) {
      std::memcpy(dst.buf->ptr + dst.off, src, elems * 4);
      return;
    }
    std::memcpy(up_.ptr + up_used_, src, elems * 4);
    @autoreleasepool {
      [blit() copyFromBuffer:up_.res sourceOffset:up_used_ * 4 toBuffer:dst.buf->res destinationOffset:dst.off * 4 size:elems * 4];
    }
    up_used_ += elems;
  }
  // デバイス → ホスト。dst には次の flush で書かれる。
  void download(Ref src, float* dst, size_t elems) {
    if (!src.buf) throw std::runtime_error("download: missing buffer");
    need(src, elems, "download");
    if (elems == 0) return;
    if (rb_.n - rb_used_ < elems) {
      if (rb_used_ > 0 || dirty_) flush();
      if (rb_.n < elems) rb_.ensure(*this, std::max<size_t>(elems, 1 << 18));
    }
    @autoreleasepool {
      [blit() copyFromBuffer:src.buf->res sourceOffset:src.off * 4 toBuffer:rb_.res destinationOffset:rb_used_ * 4 size:elems * 4];
    }
    downloads_.push_back({dst, rb_used_ * 4, elems * 4});
    rb_used_ += elems;
  }
  void copy(Ref dst, Ref src, size_t elems) {
    if (!dst.buf || !src.buf) throw std::runtime_error("copy: missing buffer");
    need(dst, elems, "copy to");
    need(src, elems, "copy from");
    if (elems == 0) return;
    if (dst.buf == src.buf && dst.off < src.off + elems && src.off < dst.off + elems) throw std::runtime_error("copy: ranges overlap");
    @autoreleasepool {
      [blit() copyFromBuffer:src.buf->res sourceOffset:src.off * 4 toBuffer:dst.buf->res destinationOffset:dst.off * 4 size:elems * 4];
    }
  }

  // ---- シェーダー ----
  // MSL をコンパイルしてパイプラインを作る。エントリポイントは k_main。バッファの番号は
  //   0 .. nsrv-1: 読むだけ (device const)、nsrv .. nsrv+nuav-1: 読み書き、nsrv+nuav: 定数 (nconst 個の 32 ビット値の構造体)。
  struct KernelSpec {
    std::string name, source;
    int nsrv = 0, nuav = 0, nconst = 0;
    int tx = 1, ty = 1, tz = 1;
    bool fast_math = false;  // 既定は厳密 (式の並べ替えをさせない)
  };
  Kernel make_kernel(const KernelSpec& sp) {
    std::vector<Kernel> k = make_kernels({sp});
    return std::move(k[0]);
  }
  std::vector<Kernel> make_kernels(const std::vector<KernelSpec>& specs) {
    const double t0 = wall_ms();
    const size_t n = specs.size();
    std::vector<Kernel> out(n);
    std::vector<std::string> errors(n);
    auto compile = [&](size_t i) {
      @autoreleasepool {
        const KernelSpec& sp = specs[i];
        const double c0 = wall_ms();
        MTLCompileOptions* co = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        co.fastMathEnabled = sp.fast_math ? YES : NO;
#pragma clang diagnostic pop
        co.languageVersion = MTLLanguageVersion3_0;
        NSError* err = nil;
        NSString* src = [[NSString alloc] initWithBytes:sp.source.data() length:sp.source.size() encoding:NSUTF8StringEncoding];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:co error:&err];
        if (!lib) {
          errors[i] = "metal: compile failed (" + sp.name + "): " + (err ? std::string([[err localizedDescription] UTF8String]) : "");
          return;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"k_main"];
        if (!fn) {
          errors[i] = "metal: no k_main in " + sp.name;
          return;
        }
        err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
          errors[i] = "metal: pipeline failed (" + sp.name + "): " + (err ? std::string([[err localizedDescription] UTF8String]) : "");
          return;
        }
        if (size_t(sp.tx) * size_t(sp.ty) * size_t(sp.tz) > size_t(pso.maxTotalThreadsPerThreadgroup)) {
          errors[i] = "metal: threadgroup too large for " + sp.name + " (limit " + std::to_string(pso.maxTotalThreadsPerThreadgroup) + ")";
          return;
        }
        Kernel& k = out[i];
        k.pso = pso;
        k.name = sp.name;
        k.nsrv = sp.nsrv;
        k.nuav = sp.nuav;
        k.nconst = sp.nconst;
        k.tx = sp.tx;
        k.ty = sp.ty;
        k.tz = sp.tz;
        k.compile_ms = wall_ms() - c0;
      }
    };
    if (n > 1) {
      std::vector<std::thread> th;
      for (size_t i = 0; i < n; ++i) th.emplace_back(compile, i);
      for (auto& t : th) t.join();
    } else if (n == 1) {
      compile(0);
    }
    for (const std::string& e : errors)
      if (!e.empty()) throw std::runtime_error(e);
    kernels_made += int(n);
    compile_ms += wall_ms() - t0;
    return out;
  }

  // 演算を 1 つ積む。srv / uav はシェーダーのバッファ番号の順。consts は nconst 個の 32 ビット値。
  // 同じバッファを srv と uav の両方に渡してはいけない。
  void run(const Kernel& k, std::initializer_list<Ref> srv, std::initializer_list<Ref> uav, const void* consts, UINT gx, UINT gy = 1,
           UINT gz = 1, const char* kind = nullptr) {
    if (gx == 0 || gy == 0 || gz == 0) return;
    if (failed_) throw std::runtime_error("metal: device is in a failed state: " + failure_);
    if (!k.pso) throw std::runtime_error("run: kernel was not created");
    if (gx > 65535 || gy > 65535 || gz > 65535) throw std::runtime_error("run: too many groups for " + k.name);
    if (int(srv.size()) != k.nsrv || int(uav.size()) != k.nuav) throw std::runtime_error("run: wrong buffer count for " + k.name);
    auto check = [&](const Ref& r) {
      if (!r.buf) return;
      if (!r.buf->res || r.off >= r.buf->n) throw std::runtime_error("run: buffer offset out of range in " + k.name);
      if (r.off & 3) throw std::runtime_error("run: buffer offset is not a multiple of 4 elements in " + k.name);
    };
    for (const Ref& r : srv) {
      check(r);
      if (r.buf)
        for (const Ref& u : uav)
          if (u.buf == r.buf) throw std::runtime_error("run: buffer bound as both input and output in " + k.name);
    }
    for (const Ref& r : uav) check(r);
    // 使わない入出力 (buf が空) には小さな空のバッファを渡す
    if (!dummy_srv_.res) {
      dummy_srv_.ensure(*this, 65536);
      dummy_uav_.ensure(*this, 65536);
    }
    @autoreleasepool {
      id<MTLComputeCommandEncoder> e = compute();
      if (cur_pso_ != k.pso) {
        [e setComputePipelineState:k.pso];
        cur_pso_ = k.pso;
      }
      NSUInteger idx = 0;
      for (const Ref& r : srv) [e setBuffer:(r.buf ? r.buf->res : dummy_srv_.res) offset:(r.buf ? r.off * 4 : 0) atIndex:idx++];
      for (const Ref& r : uav) [e setBuffer:(r.buf ? r.buf->res : dummy_uav_.res) offset:(r.buf ? r.off * 4 : 0) atIndex:idx++];
      if (k.nconst > 0) [e setBytes:consts length:NSUInteger(k.nconst) * 4 atIndex:idx];
      [e dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(NSUInteger(k.tx), NSUInteger(k.ty), NSUInteger(k.tz))];
    }
    after(kind ? kind : k.name.c_str());
  }

  // ---- 外部のカーネル (MPS など) をこのコマンドバッファに積むための口 ----
  // external() が返すコマンドバッファに相手が自分のエンコーダーで積む。積み終えたら external_done() を呼ぶ。
  id<MTLCommandBuffer> external() {
    if (failed_) throw std::runtime_error("metal: device is in a failed state: " + failure_);
    if (enc_) [enc_ endEncoding];
    if (blit_) [blit_ endEncoding];
    enc_ = nil;
    blit_ = nil;
    cur_pso_ = nil;
    if (!cb_) begin();
    dirty_ = true;
    return cb_;
  }
  void external_done(const char* kind) { after(kind); }

 private:
  // 演算を 1 つ積んだあとの共通処理: 数える、(調査用) 1 つずつ実行して時間を測る、溜まったら投入する
  void after(const char* kind) {
    ++dispatches;
    ++pending_n_;
    if (prof.on) {
      @autoreleasepool {
        id<MTLCommandBuffer> c = cb_;
        commit_current();
        wait(c);
        if (c.status == MTLCommandBufferStatusError || c.error) fail(c);
        auto& en = prof.t[kind];
        en.first += (c.GPUEndTime - c.GPUStartTime) * 1e3;
        en.second += 1;
      }
    } else if (pending_cost_ > cost_budget || pending_n_ >= max_dispatches) {
      @autoreleasepool {
        commit_current();
      }
    }
  }

 public:
  // r から elems 要素がバッファに収まっていることを確かめる (空の Ref は調べない)。
  // シェーダーには範囲の検査が無いので、積む前に必ず呼ぶ。
  void need(const Ref& r, size_t elems, const char* what) const {
    if (!r.buf) return;
    if (!r.buf->res || r.off + elems > r.buf->n) {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "%s: needs %zu elements at offset %zu, buffer has %zu", what, elems, r.off, r.buf->n);
      throw std::runtime_error(buf);
    }
  }

  id<MTLBuffer> make_buffer(uint64_t bytes) {
    @autoreleasepool {
      id<MTLBuffer> b = [dev newBufferWithLength:NSUInteger(bytes) options:MTLResourceStorageModeShared];
      if (!b) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "metal: newBufferWithLength failed (%.1f MiB)", double(bytes) / 1048576.0);
        throw std::runtime_error(buf);
      }
      return b;
    }
  }

  // このプロセスが Metal のデバイス上に確保している量 [バイト]
  uint64_t allocated() const { return uint64_t(dev.currentAllocatedSize); }
  // D3D12 版と同じ形の問い合わせ (予算は推奨の上限)
  bool video_memory(uint64_t* used, uint64_t* budget) const {
    if (used) *used = allocated();
    if (budget) *budget = uint64_t(dev.recommendedMaxWorkingSetSize);
    return true;
  }

 private:
  struct Download {
    float* dst;
    size_t off, bytes;
  };

  void begin() {
    cb_ = [queue commandBuffer];
    if (!cb_) throw std::runtime_error("metal: commandBuffer failed");
  }
  id<MTLComputeCommandEncoder> compute() {
    if (blit_) {
      [blit_ endEncoding];
      blit_ = nil;
    }
    if (!cb_) begin();
    if (!enc_) {
      enc_ = [cb_ computeCommandEncoder];
      if (!enc_) throw std::runtime_error("metal: computeCommandEncoder failed");
      cur_pso_ = nil;
    }
    dirty_ = true;
    return enc_;
  }
  id<MTLBlitCommandEncoder> blit() {
    if (failed_) throw std::runtime_error("metal: device is in a failed state: " + failure_);
    if (enc_) {
      [enc_ endEncoding];
      enc_ = nil;
      cur_pso_ = nil;
    }
    if (!cb_) begin();
    if (!blit_) {
      blit_ = [cb_ blitCommandEncoder];
      if (!blit_) throw std::runtime_error("metal: blitCommandEncoder failed");
    }
    dirty_ = true;
    return blit_;
  }
  // 積んだぶんを投入する (待たない)
  void commit_current() {
    if (enc_) [enc_ endEncoding];
    if (blit_) [blit_ endEncoding];
    enc_ = nil;
    blit_ = nil;
    cur_pso_ = nil;
    pending_cost_ = 0;
    pending_n_ = 0;
    if (!cb_) return;
    [cb_ commit];
    inflight_.push_back(cb_);
    cb_ = nil;
    ++commits;
  }
  void wait(id<MTLCommandBuffer> c) {
    // waitUntilCompleted には時間切れが無いので、状態を見ながら待つ (短い仕事は少しの間だけ回って待つ)
    const double t0 = wall_ms();
    for (int i = 0; i < 2000; ++i) {
      const MTLCommandBufferStatus s = c.status;
      if (s == MTLCommandBufferStatusCompleted || s == MTLCommandBufferStatusError) return;
      if (wall_ms() - t0 > 0.05) break;
    }
    for (;;) {
      const MTLCommandBufferStatus s = c.status;
      if (s == MTLCommandBufferStatusCompleted || s == MTLCommandBufferStatusError) return;
      const double el = wall_ms() - t0;
      if (el > timeout_ms) {
        failed_ = true;
        failure_ = "timed out waiting for the GPU";
        throw std::runtime_error("metal: " + failure_);
      }
      if (el < 2.0) std::this_thread::yield();
      else std::this_thread::sleep_for(std::chrono::microseconds(el < 50.0 ? 100 : 1000));
    }
  }
  [[noreturn]] void fail(id<MTLCommandBuffer> c) {
    failed_ = true;
    NSError* e = c.error;
    failure_ = std::string("command buffer failed: ") + (e ? [[e description] UTF8String] : "(no error object)");
    inflight_.clear();
    downloads_.clear();
    dirty_ = false;
    throw std::runtime_error("metal: " + failure_);
  }

  id<MTLCommandBuffer> cb_ = nil;
  id<MTLComputeCommandEncoder> enc_ = nil;
  id<MTLBlitCommandEncoder> blit_ = nil;
  id<MTLComputePipelineState> cur_pso_ = nil;
  std::vector<id<MTLCommandBuffer>> inflight_;
  std::vector<Download> downloads_;
  bool dirty_ = false, failed_ = false;
  std::string failure_;
  double pending_cost_ = 0;
  int pending_n_ = 0;
  DevBuf dummy_srv_, dummy_uav_;
  DevBuf rb_;       // 読み戻しの中継
  size_t up_used_ = 0, rb_used_ = 0;  // 要素数

 public:
  DevBuf up_;       // 転送の中継 (積んだ仕事があるときだけ使う)。必要なら reserve_upload で広げておく
  void reserve_upload(size_t elems) {
    if (up_.n >= elems) return;
    if (dirty_) flush();
    up_.ensure(*this, elems);
  }
};

// すべて有限か (NaN・無限大が無いか)。差を取って 0 を掛けると、有限なら 0、そうでなければ NaN になる
inline bool all_finite(const float* p, size_t n) {
  float acc = 0.0f;
  for (size_t i = 0; i < n; ++i) acc += (p[i] - p[i]);
  return acc == 0.0f;
}
inline void DevBuf::ensure(Context& cx, size_t elems) {
  if (elems <= n) return;
  if (res) cx.flush();  // 積んであるコマンドが古いリソースを指しているかもしれない
  if (res) cx.buffer_bytes -= (n + 64) * 4;
  res = nil;
  ptr = nullptr;
  n = 0;
  // シェーダーは 4 要素ずつ読むことがあるので、末尾に少し余裕を持たせる
  res = cx.make_buffer((elems + 64) * 4);
  ptr = static_cast<float*>([res contents]);
  n = elems;
  cx.buffer_bytes += (elems + 64) * 4;
}
inline void DevBuf::upload(Context& cx, const float* src, size_t elems) {
  ensure(cx, elems);
  cx.upload(Ref(this), src, elems);
}

}  // namespace irn::metal
