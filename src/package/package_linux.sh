#!/usr/bin/env bash
# Linux (x86-64) の配布物を作る: dist-package/irodori-<版>-linux-x86_64.tar.gz
#   src/package/package_linux.sh
# 要るもの: Rust、clang++ (既定 clang++-18)、node + pnpm、Tauri の依存 (libwebkit2gtk-4.1-dev など)、
#           CUDA 版のために nvcc と cuBLAS (場所は CUDA_PATH / CUBLAS_ROOT。src/engines/irodori/tools/build_cuda.sh を参照)。
# NVIDIA のライブラリは入れない (利用者が画面から取得する)。libirn_cuda.so には開発機の場所 (rpath) を入れない。
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
NAME=irodori-$VERSION-linux-x86_64
STAGE=$OUT/$NAME
rm -rf "$STAGE" "$OUT/$NAME.tar.gz"
build_gui
(cd "$APPS/irodori-server" && cargo build --release --locked)
(cd "$APPS/gui/src-tauri" && cargo build --release --locked)
IRN_CUDA_RPATH=none IRN_CUDA_BUILD_DIR="$OUT/build-cuda" "$ENGINE/tools/build_cuda.sh"
add_common "$STAGE" "$STAGE/web"
cp "$APPS/irodori-server/target/release/irodori-server" "$APPS/gui/src-tauri/target/release/irodori-app" \
  "$OUT/build-cuda/libirn_cuda.so" "$STAGE/"
strip --strip-debug "$STAGE/irodori-server" "$STAGE/irodori-app" "$STAGE/libirn_cuda.so"
chmod +x "$STAGE/irodori-server" "$STAGE/irodori-app"
if readelf -d "$STAGE/libirn_cuda.so" | grep -qE 'RPATH|RUNPATH'; then
  echo "libirn_cuda.so has an rpath" >&2
  exit 1
fi
tar -C "$OUT" -czf "$OUT/$NAME.tar.gz" "$NAME"
echo "built $OUT/$NAME.tar.gz"
