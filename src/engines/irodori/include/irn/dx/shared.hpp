// irodori: 1 つのプロセスの中で DiT・テキスト側・復号が共用するもの (D3D12 のデバイス、コマンドリスト、
// 行列積と共通のカーネル)。Shared::get() が同じアダプタに対して同じものを返すので、3 つ作ってもデバイスや
// シェーダーは 1 組しか作られない。最後の利用者がいなくなると解放される。
// コマンドリストは 1 本なので、同じ Shared を使う呼び出しは mu で直列にする (各クラスの公開メソッドが取る)。
#pragma once
#include <map>
#include <memory>
#include <mutex>
#include "irn/dx/core.hpp"
#include "irn/dx/gemm.hpp"
#include "irn/dx/kernels.hpp"

namespace irn::dx {

struct Shared {
  Context cx;
  GemmSet gemm;
  k::Set ks;
  std::recursive_mutex mu;
  double create_ms = 0;  // デバイスと共通のシェーダーの準備にかかった時間

  explicit Shared(int adapter) : cx(adapter), gemm(cx), ks(cx) {}

  // 追加のカーネルの組 (テキスト側用、復号用など) を、初めて要るときに 1 回だけ作る。T は T(Context&) で作れること。
  template <class T>
  T& kernels(const char* name) {
    std::lock_guard<std::recursive_mutex> lock(mu);
    auto it = extra_.find(name);
    if (it == extra_.end()) it = extra_.emplace(name, std::static_pointer_cast<void>(std::make_shared<T>(cx))).first;
    return *static_cast<T*>(it->second.get());
  }

  // adapter < 0: 既定のアダプタ (高性能な GPU を優先。環境変数 IRN_DX_ADAPTER でも選べる)
  static std::shared_ptr<Shared> get(int adapter = -1) {
    static std::mutex m;
    static std::map<int, std::weak_ptr<Shared>> all;
    std::lock_guard<std::mutex> lock(m);
    std::shared_ptr<Shared> s = all[adapter].lock();
    if (!s) {
      const double t0 = wall_ms();
      s = std::make_shared<Shared>(adapter);
      s->create_ms = wall_ms() - t0;
      all[adapter] = s;
    }
    return s;
  }

 private:
  std::map<std::string, std::shared_ptr<void>> extra_;
};

}  // namespace irn::dx
