// irodori: Direct3D 12 (コンピュートシェーダー) 版の共通部品。Windows。GPU のメーカーを問わない。fp32 のみ。
//   Context … アダプタの選択、デバイス、コマンドキュー、コマンドリスト、フェンス、転送用のバッファ、時間の計測
//   DevBuf  … デバイス上の float の配列 (大きくなる方向にだけ確保し直す)
//   Kernel  … HLSL のコンピュートシェーダー 1 つ (実行時に D3DCompile でコンパイルする) とそのルートシグネチャ
// 演算は cx.run(kernel, 入力, 出力, 定数, スレッドグループ数) でコマンドリストに積み、cx.flush() でまとめて実行する。
// バッファは「リソース + 要素の位置」(Ref) で渡す。シェーダーにはルート記述子 (GPU 上のアドレス) として渡すので、
// 大きなバッファの途中からをそのまま 1 つの配列として見せられる (CUDA 版のポインタ演算に当たる)。
// DiT 以外 (本文エンコーダ、復号) からも使えるよう、モデルに依存するものはここに置かない。
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>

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

namespace irn::dx {

inline double wall_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void hr(HRESULT h, const char* what) {
  if (FAILED(h)) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), ": HRESULT 0x%08lx", static_cast<unsigned long>(h));
    throw std::runtime_error(std::string("d3d12: ") + what + buf);
  }
}

template <class T>
class Com {
 public:
  Com() = default;
  Com(const Com&) = delete;
  Com& operator=(const Com&) = delete;
  Com(Com&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
  Com& operator=(Com&& o) noexcept {
    if (this != &o) {
      reset();
      p_ = o.p_;
      o.p_ = nullptr;
    }
    return *this;
  }
  ~Com() { reset(); }
  void reset() {
    if (p_) p_->Release();
    p_ = nullptr;
  }
  T* get() const { return p_; }
  T* operator->() const { return p_; }
  T** put() {
    reset();
    return &p_;
  }
  explicit operator bool() const { return p_ != nullptr; }

 private:
  T* p_ = nullptr;
};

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
  Com<ID3D12Resource> res;
  D3D12_GPU_VIRTUAL_ADDRESS va = 0;
  size_t n = 0;  // 要素数 (float)
  D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  inline void ensure(Context& cx, size_t elems);  // 中身は保たない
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
  Com<ID3D12RootSignature> rs;
  Com<ID3D12PipelineState> pso;
  int nsrv = 0, nuav = 0, nconst = 0;  // t0.., u0.., b0 の 32 ビット定数の個数
  std::string name;
  double fxc_ms = 0;    // D3DCompile にかかった時間 (ファイルから読んだときは 0)
  bool cached = false;  // バイトコードをファイルから読んだ
};

struct Profile {
  bool on = false;
  std::map<std::string, std::pair<double, long>> t;  // 種類 → (合計 ms、回数)
};

class Context {
 public:
  Com<IDXGIFactory6> factory;
  Com<IDXGIAdapter1> adapter;
  Com<ID3D12Device> dev;
  Com<ID3D12CommandQueue> queue;
  std::string adapter_name;
  uint64_t dedicated_bytes = 0;
  Profile prof;
  double compile_ms = 0;  // シェーダーのコンパイルと PSO の作成にかかった時間の合計
  double fxc_ms = 0;      // うち D3DCompile (HLSL → バイトコード) の合計 (並行に走らせたぶんは足し合わせ)
  int kernels_made = 0, kernels_cached = 0;
  long flushes = 0, dispatches = 0;
  bool debug_layer = false;

  // デバッグレイヤーが溜めたメッセージ (無効なら空)
  bool gpu_validation = false;
  std::string debug_messages() {
    std::string out;
    Com<ID3D12InfoQueue> q;
    if (!debug_layer || FAILED(dev.get()->QueryInterface(IID_PPV_ARGS(q.put())))) return out;
    const UINT64 n = q->GetNumStoredMessages();
    for (UINT64 i = 0; i < n; ++i) {
      SIZE_T len = 0;
      q->GetMessage(i, nullptr, &len);
      std::vector<char> buf(len);
      D3D12_MESSAGE* m = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
      if (SUCCEEDED(q->GetMessage(i, m, &len))) out += std::string(m->pDescription) + "\n";
    }
    q->ClearStoredMessages();
    return out;
  }

  // adapter_index < 0: 高性能な GPU を優先 (IDXGIFactory6::EnumAdapterByGpuPreference の先頭。ソフトウェア実装は除く)。
  // 環境変数 IRN_DX_ADAPTER (番号か、名前の一部) で差し替えられる。
  explicit Context(int adapter_index = -1) {
    // 調査用: IRN_DX_DEBUG=1 でデバッグレイヤーを有効にする (Windows の「グラフィックス ツール」が要る)。
    // 2 なら GPU ベースの検証も有効にする (遅い)。
    if (const char* e = std::getenv("IRN_DX_DEBUG"); e && (*e == '1' || *e == '2')) {
      Com<ID3D12Debug> dbg;
      if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(dbg.put())))) {
        dbg->EnableDebugLayer();
        debug_layer = true;
        Com<ID3D12Debug1> dbg1;
        if (*e == '2' && SUCCEEDED(dbg.get()->QueryInterface(IID_PPV_ARGS(dbg1.put())))) {
          dbg1->SetEnableGPUBasedValidation(TRUE);
          gpu_validation = true;
        }
      }
    }
    hr(CreateDXGIFactory2(0, IID_PPV_ARGS(factory.put())), "CreateDXGIFactory2");
    std::string want;
    if (const char* e = std::getenv("IRN_DX_ADAPTER")) want = e;
    if (!want.empty() && want.find_first_not_of("0123456789") == std::string::npos) {
      adapter_index = std::atoi(want.c_str());
      want.clear();
    }
    std::string seen;
    for (UINT i = 0;; ++i) {
      Com<IDXGIAdapter1> a;
      if (factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(a.put())) ==
          DXGI_ERROR_NOT_FOUND)
        break;
      DXGI_ADAPTER_DESC1 d;
      a->GetDesc1(&d);
      const std::string name = narrow(d.Description);
      seen += (seen.empty() ? "" : ", ") + name;
      const bool software = (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
      bool take;
      if (adapter_index >= 0) take = int(i) == adapter_index;
      else if (!want.empty()) take = name.find(want) != std::string::npos;
      else take = !software;
      if (!take) continue;
      if (FAILED(D3D12CreateDevice(a.get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(dev.put())))) continue;
      adapter = std::move(a);
      adapter_name = name;
      dedicated_bytes = d.DedicatedVideoMemory;
      break;
    }
    if (!dev) throw std::runtime_error("d3d12: no usable adapter (found: " + seen + ")");
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    hr(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(queue.put())), "CreateCommandQueue");
    hr(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(alloc_.put())), "CreateCommandAllocator");
    hr(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, alloc_.get(), nullptr, IID_PPV_ARGS(list_.put())),
       "CreateCommandList");
    open_ = true;
    hr(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(fence_.put())), "CreateFence");
    event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!event_) throw std::runtime_error("d3d12: CreateEvent failed");
    UINT64 f = 0;
    if (SUCCEEDED(queue->GetTimestampFrequency(&f)) && f) ts_freq_ = double(f);
    if (const char* e = std::getenv("IRN_DX_SPIN_US")) spin_us_ = std::atof(e);
    if (const char* e = std::getenv("IRN_DX_SHADER_CACHE")) {
      const std::string v = e;
      if (v != "0" && v != "off") shader_cache_dir = v;
    } else if (const char* l = std::getenv("LOCALAPPDATA")) {
      shader_cache_dir = std::string(l) + "\\irodori-native\\dx-shaders";
    }
  }
  ~Context() {
    try {
      if (dev) flush();
    } catch (...) {
    }
    if (up_map_) up_.get()->Unmap(0, nullptr);
    if (event_) CloseHandle(event_);
  }
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  ID3D12GraphicsCommandList* cmd() {
    if (!open_) {
      hr(alloc_->Reset(), "allocator Reset");
      hr(list_->Reset(alloc_.get(), nullptr), "list Reset");
      open_ = true;
      cur_rs_ = nullptr;
      cur_pso_ = nullptr;
    }
    dirty_ = true;
    return list_.get();
  }

  // 積んだコマンドを実行し、終わるまで待つ。読み戻しの写しもここで行う。
  void flush() {
    if (!dirty_) return;
    const bool timing = prof.on && !marks_.empty();
    if (timing) {
      list_->ResolveQueryData(qheap_.get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, UINT(marks_.size() + 1), qread_.get(), 0);
    }
    hr(list_->Close(), "list Close");
    open_ = false;
    dirty_ = false;
    ID3D12CommandList* lists[1] = {list_.get()};
    queue->ExecuteCommandLists(1, lists);
    ++fence_value_;
    hr(queue->Signal(fence_.get(), fence_value_), "Signal");
    wait();
    ++flushes;
    if (!downloads_.empty()) {
      D3D12_RANGE r{0, size_t(rb_used_)};
      void* p = nullptr;
      hr(rb_->Map(0, &r, &p), "readback Map");
      for (const Download& d : downloads_) std::memcpy(d.dst, static_cast<const char*>(p) + d.off, d.bytes);
      D3D12_RANGE none{0, 0};
      rb_->Unmap(0, &none);
      downloads_.clear();
    }
    if (timing) {
      D3D12_RANGE r{0, (marks_.size() + 1) * 8};
      void* p = nullptr;
      hr(qread_->Map(0, &r, &p), "query Map");
      const UINT64* t = static_cast<const UINT64*>(p);
      for (size_t i = 0; i < marks_.size(); ++i) {
        auto& e = prof.t[marks_[i]];
        e.first += double(t[i + 1] - t[i]) * 1e3 / ts_freq_;
        e.second += 1;
      }
      D3D12_RANGE none{0, 0};
      qread_->Unmap(0, &none);
    }
    marks_.clear();
    up_used_ = 0;
    rb_used_ = 0;
  }

  // ---- 転送 ----
  // ホスト → デバイス (flush まで src を保持する必要はない。中継用のバッファに写す)
  void upload(Ref dst, const float* src, size_t elems) {
    if (!dst.buf) throw std::runtime_error("upload: missing buffer");
    need(dst, elems, "upload");
    size_t done = 0;
    while (done < elems) {
      if (up_used_ >= up_cap_ || (up_cap_ - up_used_ < (elems - done) * 4 && up_cap_ < kMaxStage)) {
        if (up_used_ > 0) flush();
        grow_upload(std::min<uint64_t>(std::max<uint64_t>((elems - done) * 4, 1 << 20), kMaxStage));
      }
      const size_t part = std::min<size_t>(elems - done, size_t(up_cap_ - up_used_) / 4);
      std::memcpy(up_map_ + up_used_, src + done, part * 4);
      ID3D12GraphicsCommandList* c = cmd();
      to_state(dst.buf, D3D12_RESOURCE_STATE_COPY_DEST);
      c->CopyBufferRegion(dst.buf->res.get(), (dst.off + done) * 4, up_.get(), up_used_, part * 4);
      up_used_ += part * 4;
      done += part;
      if (done < elems) flush();
    }
  }
  // デバイス → ホスト。dst には次の flush で書かれる。
  void download(Ref src, float* dst, size_t elems) {
    if (!src.buf) throw std::runtime_error("download: missing buffer");
    need(src, elems, "download");
    const uint64_t bytes = elems * 4;
    if (rb_cap_ - rb_used_ < bytes) {
      if (rb_used_ > 0) flush();
      if (rb_cap_ < bytes) {
        rb_cap_ = std::max<uint64_t>(bytes, 1 << 20);
        rb_.reset();
        make_buffer(rb_, rb_cap_, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
      }
    }
    ID3D12GraphicsCommandList* c = cmd();
    to_state(src.buf, D3D12_RESOURCE_STATE_COPY_SOURCE);
    c->CopyBufferRegion(rb_.get(), rb_used_, src.buf->res.get(), src.off * 4, bytes);
    downloads_.push_back({dst, rb_used_, size_t(bytes)});
    rb_used_ += bytes;
  }
  void copy(Ref dst, Ref src, size_t elems) {
    if (!dst.buf || !src.buf) throw std::runtime_error("copy: missing buffer");
    need(dst, elems, "copy to");
    need(src, elems, "copy from");
    ID3D12GraphicsCommandList* c = cmd();
    to_state(src.buf, D3D12_RESOURCE_STATE_COPY_SOURCE);
    to_state(dst.buf, D3D12_RESOURCE_STATE_COPY_DEST);
    c->CopyBufferRegion(dst.buf->res.get(), dst.off * 4, src.buf->res.get(), src.off * 4, elems * 4);
  }

  // ---- シェーダー ----
  // HLSL をコンパイルして PSO を作る。nsrv / nuav: t0.. / u0.. のバッファの数、nconst: b0 の 32 ビット定数の個数。
  // バッファは StructuredBuffer / RWStructuredBuffer / (RW)ByteAddressBuffer で宣言する (ルート記述子で渡すため)。
  // コンパイル結果 (バイトコード) はファイルに残し、次回からはそれを読む (shader_cache_dir。空なら残さない)。
  struct KernelSpec {
    std::string name, source;
    int nsrv = 0, nuav = 0, nconst = 0;
  };
  Kernel make_kernel(const char* name, const std::string& source, const char* entry, int nsrv, int nuav, int nconst) {
    (void)entry;
    std::vector<Kernel> k = make_kernels({KernelSpec{name, source, nsrv, nuav, nconst}});
    return std::move(k[0]);
  }
  // 複数をまとめて作る (D3DCompile はスレッドに分けて並行に走らせる)。エントリポイントは main。
  std::vector<Kernel> make_kernels(const std::vector<KernelSpec>& specs) {
    const double t0 = wall_ms();
    const size_t n = specs.size();
    std::vector<std::vector<char>> code(n);
    std::vector<std::string> errors(n);
    std::vector<double> fxc(n, 0.0);
    std::vector<char> cached(n, 0);
    auto compile = [&](size_t i) {
      const KernelSpec& sp = specs[i];
      const std::string file = cache_file(sp);
      if (!file.empty() && read_file(file, code[i]) && code[i].size() > 32) {
        cached[i] = 1;
        return;
      }
      const double c0 = wall_ms();
      ID3DBlob *blob = nullptr, *err = nullptr;
      const HRESULT h = D3DCompile(sp.source.data(), sp.source.size(), sp.name.c_str(), nullptr, nullptr, "main", "cs_5_0",
                                   D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &blob, &err);
      if (FAILED(h)) {
        errors[i] = "D3DCompile failed (" + sp.name + "): " +
                    (err ? std::string(static_cast<const char*>(err->GetBufferPointer()), err->GetBufferSize()) : std::string());
      } else {
        const char* p = static_cast<const char*>(blob->GetBufferPointer());
        code[i].assign(p, p + blob->GetBufferSize());
        if (!file.empty()) write_file(file, code[i]);
      }
      if (blob) blob->Release();
      if (err) err->Release();
      fxc[i] = wall_ms() - c0;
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
    std::vector<Kernel> out(n);
    for (size_t i = 0; i < n; ++i) {
      const KernelSpec& sp = specs[i];
      Kernel& k = out[i];
      k.name = sp.name;
      k.nsrv = sp.nsrv;
      k.nuav = sp.nuav;
      k.nconst = sp.nconst;
      k.fxc_ms = fxc[i];
      k.cached = cached[i] != 0;
      std::vector<D3D12_ROOT_PARAMETER> params;
      for (int j = 0; j < sp.nsrv; ++j) {
        D3D12_ROOT_PARAMETER p{};
        p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        p.Descriptor.ShaderRegister = UINT(j);
        params.push_back(p);
      }
      for (int j = 0; j < sp.nuav; ++j) {
        D3D12_ROOT_PARAMETER p{};
        p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        p.Descriptor.ShaderRegister = UINT(j);
        params.push_back(p);
      }
      if (sp.nconst > 0) {
        D3D12_ROOT_PARAMETER p{};
        p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        p.Constants.ShaderRegister = 0;
        p.Constants.Num32BitValues = UINT(sp.nconst);
        params.push_back(p);
      }
      D3D12_ROOT_SIGNATURE_DESC rd{};
      rd.NumParameters = UINT(params.size());
      rd.pParameters = params.data();
      Com<ID3DBlob> blob, rerr;
      hr(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, blob.put(), rerr.put()), "D3D12SerializeRootSignature");
      hr(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(k.rs.put())),
         "CreateRootSignature");
      D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
      pd.pRootSignature = k.rs.get();
      pd.CS.pShaderBytecode = code[i].data();
      pd.CS.BytecodeLength = code[i].size();
      const HRESULT h = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(k.pso.put()));
      if (FAILED(h)) {
        // 残してあったバイトコードが壊れていたら消す (次回コンパイルし直す)
        if (cached[i]) DeleteFileW(widen(cache_file(sp)).c_str());
        hr(h, ("CreateComputePipelineState " + sp.name).c_str());
      }
      fxc_ms += fxc[i];
      kernels_made += 1;
      kernels_cached += cached[i] ? 1 : 0;
    }
    compile_ms += wall_ms() - t0;
    return out;
  }
  // バイトコードを残すフォルダ。既定は %LOCALAPPDATA%\irodori-native\dx-shaders。
  // 環境変数 IRN_DX_SHADER_CACHE で差し替えられる ("0" か "off" なら残さない)。
  std::string shader_cache_dir;

  // 演算を 1 つ積む。srv / uav はシェーダーの t0.. / u0.. の順。consts は nconst 個の 32 ビット値。
  // 同じバッファを srv と uav の両方に渡してはいけない (読み書きするものは uav だけに渡す)。
  void run(const Kernel& k, std::initializer_list<Ref> srv, std::initializer_list<Ref> uav, const void* consts, UINT gx, UINT gy = 1,
           UINT gz = 1, const char* kind = nullptr) {
    if (gx == 0 || gy == 0 || gz == 0) return;
    if (gx > 65535 || gy > 65535 || gz > 65535) throw std::runtime_error("run: too many groups for " + k.name);
    if (int(srv.size()) != k.nsrv || int(uav.size()) != k.nuav) throw std::runtime_error("run: wrong buffer count for " + k.name);
    ID3D12GraphicsCommandList* c = cmd();
    for (const Ref& r : uav)
      if (r.buf) to_state(r.buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    for (const Ref& r : srv)
      if (r.buf) {
        if (r.buf->state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
          for (const Ref& u : uav)
            if (u.buf == r.buf) throw std::runtime_error("run: buffer bound as both input and output in " + k.name);
        to_state(r.buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      }
    if (cur_pso_ != k.pso.get()) {
      c->SetPipelineState(k.pso.get());
      cur_pso_ = k.pso.get();
    }
    if (cur_rs_ != k.rs.get()) {
      c->SetComputeRootSignature(k.rs.get());
      cur_rs_ = k.rs.get();
    }
    // 使わない入出力 (buf が空) には小さな空のバッファを渡す (ルート記述子を未設定のままにしない)
    if (!dummy_srv_.res) {
      dummy_srv_.ensure(*this, 65536);
      dummy_uav_.ensure(*this, 65536);
    }
    to_state(&dummy_srv_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    to_state(&dummy_uav_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    UINT idx = 0;
    for (const Ref& r : srv) c->SetComputeRootShaderResourceView(idx++, r.buf ? r.buf->va + r.off * 4 : dummy_srv_.va);
    for (const Ref& r : uav) c->SetComputeRootUnorderedAccessView(idx++, r.buf ? r.buf->va + r.off * 4 : dummy_uav_.va);
    if (k.nconst > 0) c->SetComputeRoot32BitConstants(idx, UINT(k.nconst), consts, 0);
    if (prof.on) stamp_begin();
    c->Dispatch(gx, gy, gz);
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = nullptr;
    c->ResourceBarrier(1, &b);
    ++dispatches;
    if (prof.on) mark(kind ? kind : k.name.c_str());
  }

  // r から elems 要素がバッファに収まっていることを確かめる (空の Ref は調べない)。
  // ルート記述子で渡したバッファには範囲の検査が無く、はみ出すとデバイスが止まることがあるので、積む前に必ず呼ぶ。
  void need(const Ref& r, size_t elems, const char* what) const {
    if (!r.buf) return;
    if (!r.buf->res || r.off + elems > r.buf->n) {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "%s: needs %zu elements at offset %zu, buffer has %zu", what, elems, r.off, r.buf->n);
      throw std::runtime_error(buf);
    }
  }

  void to_state(DevBuf* b, D3D12_RESOURCE_STATES s) {
    if (b->state == s) return;
    D3D12_RESOURCE_BARRIER rb{};
    rb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    rb.Transition.pResource = b->res.get();
    rb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    rb.Transition.StateBefore = b->state;
    rb.Transition.StateAfter = s;
    cmd()->ResourceBarrier(1, &rb);
    b->state = s;
  }

  void make_buffer(Com<ID3D12Resource>& out, uint64_t bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state, bool uav) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = heap;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    const HRESULT h = dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(out.put()));
    if (FAILED(h)) {
      char buf[96];
      std::snprintf(buf, sizeof(buf), "CreateCommittedResource (%.1f MiB)", double(bytes) / 1048576.0);
      hr(h, buf);
    }
  }

  // このプロセスが GPU 上で使っているメモリ (専用メモリ) と予算 [バイト]
  bool video_memory(uint64_t* used, uint64_t* budget) const {
    Com<IDXGIAdapter3> a3;
    if (FAILED(adapter.get()->QueryInterface(IID_PPV_ARGS(a3.put())))) return false;
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (FAILED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) return false;
    if (used) *used = info.CurrentUsage;
    if (budget) *budget = info.Budget;
    return true;
  }

  static std::wstring widen(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w(size_t(n > 0 ? n - 1 : 0), L'\0');
    if (n > 1) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
  }
  static std::string narrow(const wchar_t* w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(size_t(n > 0 ? n - 1 : 0), '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
  }

 private:
  static constexpr uint64_t kMaxStage = 256ull << 20;
  static constexpr size_t kMaxMarks = 16384;
  struct Download {
    float* dst;
    uint64_t off;
    size_t bytes;
  };

  static uint64_t fnv(const std::string& s, uint64_t h = 1469598103934665603ull) {
    for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
    return h;
  }
  std::string cache_file(const KernelSpec& sp) const {
    if (shader_cache_dir.empty()) return {};
    char buf[40];
    std::snprintf(buf, sizeof(buf), "-%016llx.cso", static_cast<unsigned long long>(fnv(sp.source, fnv("cs_5_0/O3/v1/"))));
    return shader_cache_dir + "\\" + sp.name + buf;
  }
  static bool read_file(const std::string& path, std::vector<char>& out) {
    FILE* f = _wfopen(widen(path).c_str(), L"rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out.resize(size_t(n > 0 ? n : 0));
    const bool ok = n > 0 && std::fread(out.data(), 1, size_t(n), f) == size_t(n);
    std::fclose(f);
    return ok;
  }
  // 途中まで書いたファイルを読まれないよう、別名で書いてから置き換える。失敗しても構わない (次回もコンパイルするだけ)。
  void write_file(const std::string& path, const std::vector<char>& data) const {
    const std::wstring dir = widen(shader_cache_dir);
    for (size_t i = 3; i <= dir.size(); ++i)
      if (i == dir.size() || dir[i] == L'\\' || dir[i] == L'/') CreateDirectoryW(dir.substr(0, i).c_str(), nullptr);
    char suffix[48];
    std::snprintf(suffix, sizeof(suffix), ".%lu.%lu.tmp", GetCurrentProcessId(), GetCurrentThreadId());
    const std::wstring tmp = widen(path + suffix), dst = widen(path);
    FILE* f = _wfopen(tmp.c_str(), L"wb");
    if (!f) return;
    const bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
    std::fclose(f);
    if (!ok || !MoveFileExW(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING)) DeleteFileW(tmp.c_str());
  }

  void wait() {
    // 短い仕事はイベントの通知より先に終わることが多いので、少しの間だけ値を見て回る
    if (spin_us_ > 0) {
      const double until = wall_ms() + spin_us_ * 1e-3;
      while (fence_->GetCompletedValue() < fence_value_) {
        if (wall_ms() > until) break;
        YieldProcessor();
      }
    }
    if (fence_->GetCompletedValue() < fence_value_) {
      hr(fence_->SetEventOnCompletion(fence_value_, event_), "SetEventOnCompletion");
      WaitForSingleObject(event_, INFINITE);
    }
    if (fence_->GetCompletedValue() == UINT64_MAX) hr(dev->GetDeviceRemovedReason(), "device removed");
  }
  void grow_upload(uint64_t bytes) {
    if (up_cap_ >= bytes) return;
    if (up_map_) up_->Unmap(0, nullptr);
    up_map_ = nullptr;
    up_.reset();
    make_buffer(up_, bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    D3D12_RANGE none{0, 0};
    void* p = nullptr;
    hr(up_->Map(0, &none, &p), "upload Map");
    up_map_ = static_cast<char*>(p);
    up_cap_ = bytes;
    up_used_ = 0;
  }
  void ensure_queries() {
    if (qheap_) return;
    D3D12_QUERY_HEAP_DESC qd{};
    qd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qd.Count = UINT(kMaxMarks + 1);
    hr(dev->CreateQueryHeap(&qd, IID_PPV_ARGS(qheap_.put())), "CreateQueryHeap");
    make_buffer(qread_, (kMaxMarks + 1) * 8, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
  }
  void stamp_begin() {
    ensure_queries();
    if (marks_.empty()) list_->EndQuery(qheap_.get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
  }
  void mark(const char* kind) {
    if (marks_.size() >= kMaxMarks) return;
    marks_.push_back(kind);
    list_->EndQuery(qheap_.get(), D3D12_QUERY_TYPE_TIMESTAMP, UINT(marks_.size()));
  }

  Com<ID3D12CommandAllocator> alloc_;
  Com<ID3D12GraphicsCommandList> list_;
  Com<ID3D12Fence> fence_;
  HANDLE event_ = nullptr;
  UINT64 fence_value_ = 0;
  bool open_ = false, dirty_ = false;
  ID3D12RootSignature* cur_rs_ = nullptr;
  ID3D12PipelineState* cur_pso_ = nullptr;
  DevBuf dummy_srv_, dummy_uav_;
  Com<ID3D12Resource> up_, rb_;
  char* up_map_ = nullptr;
  uint64_t up_cap_ = 0, up_used_ = 0, rb_cap_ = 0, rb_used_ = 0;
  std::vector<Download> downloads_;
  Com<ID3D12QueryHeap> qheap_;
  Com<ID3D12Resource> qread_;
  std::vector<std::string> marks_;
  double ts_freq_ = 1e7;
  double spin_us_ = 200.0;
};

inline void DevBuf::ensure(Context& cx, size_t elems) {
  if (elems <= n) return;
  if (res) cx.flush();  // 積んであるコマンドが古いリソースを指しているかもしれない
  res.reset();
  n = 0;
  // シェーダーは 4 要素ずつ読むことがあるので、末尾に少し余裕を持たせる
  cx.make_buffer(res, (elems + 64) * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
  va = res->GetGPUVirtualAddress();
  state = D3D12_RESOURCE_STATE_COMMON;
  n = elems;
}
inline void DevBuf::upload(Context& cx, const float* src, size_t elems) {
  ensure(cx, elems);
  cx.upload(Ref(this), src, elems);
}

}  // namespace irn::dx
