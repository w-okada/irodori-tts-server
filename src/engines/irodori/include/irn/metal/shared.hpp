// irodori: 1 つのプロセスの中で DiT・テキスト側・復号が共用するもの (Metal のデバイス、コマンドキュー、
// 行列積と共通のカーネル)。Shared::get() が同じものを返すので、3 つ作ってもデバイスや
// シェーダーは 1 組しか作られない。最後の利用者がいなくなると解放される。
// コマンドバッファは 1 本ずつ積むので、同じ Shared を使う呼び出しは mu で直列にする (各クラスの公開メソッドが取る)。
#pragma once
#include <map>
#include <memory>
#include <mutex>
#include "irn/metal/core.hpp"
#include "irn/metal/gemm.hpp"
#include "irn/metal/kernels.hpp"

namespace irn::metal {

struct Shared {
  Context cx;
  GemmSet gemm;
  k::Set ks;
  std::recursive_mutex mu;
  double create_ms = 0;  // デバイスと共通のシェーダーの準備にかかった時間
  // MPS の行列積が NaN を返す現象 (gemm.hpp の mps_fallback の説明) への備え。各部品が、ホストに戻した結果に NaN を見つけたら
  // switch_to_fallback を呼んで計算し直す。test_fallback は試験用 (IRN_METAL_TEST_FALLBACK=1): 最初の結果を NaN があったものとして扱う。
  bool test_fallback = false;
  int mps_fallbacks = 0;  // 切り替えた回数 (0 か 1)
  void switch_to_fallback(const char* who) {
    test_fallback = false;
    if (gemm.mps_fallback()) return;
    gemm.set_mps_fallback(true);
    ++mps_fallbacks;
    std::fprintf(stderr, "irn_metal: %s: the result of an MPS matrix multiplication was not finite; switching to the built-in shaders for the rest of this process\n", who);
  }

  explicit Shared(int adapter) : cx(adapter), gemm(cx), ks(cx) {
    if (const char* e = std::getenv("IRN_METAL_TEST_FALLBACK")) test_fallback = std::atoi(e) != 0 && gemm.mps_enabled() && !gemm.mps_fallback();
  }

  // 追加のカーネルの組 (テキスト側用、復号用など) を、初めて要るときに 1 回だけ作る。T は T(Context&) で作れること。
  template <class T>
  T& kernels(const char* name) {
    std::lock_guard<std::recursive_mutex> lock(mu);
    auto it = extra_.find(name);
    if (it == extra_.end()) it = extra_.emplace(name, std::static_pointer_cast<void>(std::make_shared<T>(cx))).first;
    return *static_cast<T*>(it->second.get());
  }

  // adapter は使わない (D3D12 版と形をそろえるための引数。Apple シリコンではデバイスは 1 つ)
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

}  // namespace irn::metal
