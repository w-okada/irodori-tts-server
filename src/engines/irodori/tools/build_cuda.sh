#!/usr/bin/env bash
# CUDA 版 (cuBLAS + 自前のカーネル) の DiT・テキスト側・DACVAE デコーダを 1 つにまとめて build-cuda/libirn_cuda.so を作る。
#
#   tools/build_cuda.sh
#
# 場所は環境変数で差し替えられる:
#   CUDA_PATH    CUDA のツールキット (bin/nvcc、include、lib/libcudart.so)
#   CUBLAS_ROOT  cuBLAS (include/cublas_v2.h、lib/libcublas.so.12 と libcublasLt.so.12)。pip の nvidia-cublas-cu12 の形
#   CXX          ホスト側のコンパイラ (既定 clang++-18)。カーネル (.cu) は nvcc が g++ を使ってコンパイルする
#   IRN_CUDA_BUILD_DIR  出力先 (既定 build-cuda。リポジトリ直下からの相対か絶対パス)
#   IRN_CUDA_RPATH      none にすると、実行時のライブラリの場所 (rpath) を埋め込まない (配布用)
# 既定では、実行時のライブラリの場所を rpath に埋め込む。
# ライブラリのフォルダは lib と lib64 のどちらでもよい (pip の wheel は lib、NVIDIA の apt パッケージは lib64)。
set -euo pipefail
IRN_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CUDA_PATH=${CUDA_PATH:-/usr/local/cuda}
CUBLAS_ROOT=${CUBLAS_ROOT:-$CUDA_PATH}
CUBLAS_ROOT=$(cd "$CUBLAS_ROOT" && pwd)
CXX=${CXX:-clang++-18}
libdir() { if [ -e "$1/lib/$2" ]; then echo "$1/lib"; else echo "$1/lib64"; fi; }
CUDA_LIB=$(libdir "$CUDA_PATH" libcudart.so)
CUBLAS_LIB=$(libdir "$CUBLAS_ROOT" libcublas.so.12)
RPATH=(-Wl,-rpath,"$CUBLAS_LIB" -Wl,-rpath,"$CUDA_LIB")
if [ "${IRN_CUDA_RPATH:-}" = none ]; then RPATH=(); fi
cd "$IRN_DIR"
OUT=${IRN_CUDA_BUILD_DIR:-build-cuda}
mkdir -p "$OUT"
# カーネル: sm_75 / sm_86 / sm_89 向けのコードを入れる
"$CUDA_PATH/bin/nvcc" -std=c++17 -O3 -Xcompiler -fPIC -Xcompiler -fvisibility=hidden \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -Iinclude -c src/cuda/kernels.cu -o "$OUT/kernels.o"
"$CUDA_PATH/bin/nvcc" -std=c++17 -O3 -Xcompiler -fPIC -Xcompiler -fvisibility=hidden \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -Iinclude -c src/cuda/dec_kernels.cu -o "$OUT/dec_kernels.o"
# デコーダは別にコンパイルする (weights.pth を読む ヘッダ (pth.hpp)が F16C を要るため。DiT・テキスト側のフラグは変えない)
$CXX -std=c++20 -O2 -DNDEBUG -fPIC -mavx2 -mfma -mf16c -fvisibility=hidden -fvisibility-inlines-hidden \
  -Wall -Wextra -Wno-deprecated-declarations -Wno-unused-parameter \
  -Iinclude -isystem "$CUBLAS_ROOT/include" -isystem "$CUDA_PATH/include" \
  -c src/irn_cuda_dec_c.cpp -o "$OUT/irn_cuda_dec_c.o"
$CXX -std=c++20 -O2 -DNDEBUG -fPIC -shared -mavx2 -mfma -fvisibility=hidden -fvisibility-inlines-hidden \
  -Wall -Wextra -Wno-deprecated-declarations -Wno-unused-parameter \
  -Iinclude -isystem "$CUBLAS_ROOT/include" -isystem "$CUDA_PATH/include" \
  -DIRN_CUDA_WITH_DIT src/irn_cuda_dit_c.cpp src/irn_cuda_text_c.cpp \
  "$OUT/irn_cuda_dec_c.o" "$OUT/kernels.o" "$OUT/dec_kernels.o" \
  -L"$CUDA_LIB" -lcudart "$CUBLAS_LIB/libcublas.so.12" -lpthread \
  "${RPATH[@]}" -Wl,--no-undefined \
  -o "$OUT/libirn_cuda.so"
echo "built $OUT/libirn_cuda.so (cuBLAS: $CUBLAS_ROOT)"
