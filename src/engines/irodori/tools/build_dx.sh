#!/usr/bin/env bash
# Direct3D 12 版 (コンピュートシェーダー) の DiT・テキスト側・デコーダを Windows 向けにビルドして build-dx/irn_dx.dll を作る。
# Linux から MinGW-w64 でクロスコンパイルする (Windows 上の MinGW でも同じコマンドで通るはず。未確認)。
#
#   tools/build_dx.sh            # build-dx/irn_dx.dll
#
# 環境変数:
#   MINGW_CXX        x86_64-w64-mingw32-g++ (posix スレッド版) の場所。既定は PATH 上の x86_64-w64-mingw32-g++-posix
#   IRN_DX_BUILD_DIR 出力先 (既定 build-dx)
# 依存は Windows に入っている d3d12.dll / dxgi.dll / d3dcompiler_47.dll だけ (C++ のランタイムは静的に入れる)。
set -euo pipefail
IRN_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CXX=${MINGW_CXX:-x86_64-w64-mingw32-g++-posix}
cd "$IRN_DIR"
OUT=${IRN_DX_BUILD_DIR:-build-dx}
mkdir -p "$OUT"
FLAGS=(-std=c++20 -O2 -DNDEBUG -mavx2 -mfma -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -Wno-dangling-reference -Iinclude)
LIBS=(-ld3d12 -ldxgi -ld3dcompiler -ldxguid)
# デコーダは別にコンパイルする (weights.pth を読む ヘッダ (pth.hpp)が F16C を要るため。DiT・テキスト側のフラグは変えない)
"$CXX" "${FLAGS[@]}" -mf16c -DIRN_DX_BUILD -fvisibility=hidden -c src/irn_dx_dec_c.cpp -o "$OUT/irn_dx_dec_c.o"
"$CXX" "${FLAGS[@]}" -shared -static -DIRN_DX_BUILD -fvisibility=hidden src/irn_dx_dit_c.cpp src/irn_dx_text_c.cpp "$OUT/irn_dx_dec_c.o" "${LIBS[@]}" -o "$OUT/irn_dx.dll"
rm -f "$OUT/irn_dx_dec_c.o"
echo "built $OUT/irn_dx.dll"
