#!/usr/bin/env bash
# Windows (x64) の配布物を作る: dist-package/irodori-<版>-windows-x86_64.zip
# Linux から MinGW-w64 (posix スレッド版) でクロスビルドする。
#   src/package/package_windows.sh
# 要るもの: Rust と target x86_64-pc-windows-gnu、MinGW-w64 (PATH に x86_64-w64-mingw32-gcc / g++ / windres / ar / dlltool)、
#           node + pnpm、zip。
# 環境変数: MINGW_CXX (irn_dx.dll をビルドするコンパイラ。既定は x86_64-w64-mingw32-g++-posix、無ければ x86_64-w64-mingw32-g++)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
NAME=irodori-$VERSION-windows-x86_64
STAGE=$OUT/$NAME
TARGET=x86_64-pc-windows-gnu
rm -rf "$STAGE" "$OUT/$NAME.zip"
if [ -z "${MINGW_CXX:-}" ]; then
  if command -v x86_64-w64-mingw32-g++-posix >/dev/null; then MINGW_CXX=x86_64-w64-mingw32-g++-posix; else MINGW_CXX=x86_64-w64-mingw32-g++; fi
fi
build_gui
(cd "$APPS/irodori-server" && cargo build --release --locked --target $TARGET)
(cd "$APPS/gui/src-tauri" && cargo build --release --locked --target $TARGET)
MINGW_CXX=$MINGW_CXX IRN_DX_BUILD_DIR="$OUT/build-dx" "$ENGINE/tools/build_dx.sh"
add_common "$STAGE" "$STAGE/web"
cp "$APPS/irodori-server/target/$TARGET/release/irodori-server.exe" \
  "$APPS/gui/src-tauri/target/$TARGET/release/irodori-app.exe" \
  "$APPS/gui/src-tauri/target/$TARGET/release/WebView2Loader.dll" \
  "$OUT/build-dx/irn_dx.dll" "$STAGE/"
if command -v x86_64-w64-mingw32-strip >/dev/null; then
  x86_64-w64-mingw32-strip --strip-debug "$STAGE/irodori-server.exe" "$STAGE/irodori-app.exe"
fi
# Windows のメモ帳でも読めるように、テキストの改行を CRLF にする
for f in LICENSE.txt THIRD-PARTY-LICENSES.txt README.txt; do sed -i 's/\r$//; s/$/\r/' "$STAGE/$f"; done
(cd "$OUT" && zip -qr "$NAME.zip" "$NAME")
echo "built $OUT/$NAME.zip"
