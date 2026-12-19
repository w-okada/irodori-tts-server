#!/bin/bash
# irodori: Metal 版 (Apple シリコンの GPU。自作のコンピュートシェーダー。オプションで MPS の行列積) を Mac 上でビルドする。clang++ だけで足りる (CMake・Xcode 本体は不要)。
#   tools/build_metal.sh              -> build-macos/libirn_metal.dylib
# 必要なもの: Xcode Command Line Tools。シェーダー (MSL) は実行時に newLibraryWithSource でコンパイルするので、
# オフラインのシェーダーコンパイラ (xcrun metal) は要らない。
# 上書きできる環境変数: CXX、IRN_ARCH_FLAGS (既定 -mcpu=apple-m1)、IRN_EXTRA_FLAGS、IRN_OUT (既定 build-macos)
set -euo pipefail
cd "$(dirname "$0")/.."
CXX=${CXX:-clang++}
OUT=${IRN_OUT:-build-macos}
ARCH=${IRN_ARCH_FLAGS:--mcpu=apple-m1}
FLAGS="-std=c++20 -O2 -DNDEBUG $ARCH -fobjc-arc -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -Wno-format-security -Iinclude ${IRN_EXTRA_FLAGS:-}"
FW="-framework Metal -framework MetalPerformanceShaders -framework CoreGraphics -framework Foundation"
mkdir -p "$OUT"
echo "compiler: $($CXX --version | head -1)"
$CXX $FLAGS -fPIC -fvisibility=hidden -fvisibility-inlines-hidden -DIRN_METAL_BUILD -dynamiclib \
  ${IRN_METAL_SRCS:-src/irn_metal_dit_c.mm src/irn_metal_text_c.mm src/irn_metal_dec_c.mm} $FW \
  -install_name @rpath/libirn_metal.dylib -o "$OUT/libirn_metal.dylib"
echo "built $OUT/libirn_metal.dylib ($(nm -gU "$OUT/libirn_metal.dylib" | grep -c ' _irn_metal_') irn_metal_* symbols, others: $(nm -gU "$OUT/libirn_metal.dylib" | grep -vc ' _irn_metal_'))"
