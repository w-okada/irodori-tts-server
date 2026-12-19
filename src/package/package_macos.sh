#!/usr/bin/env bash
# macOS (Apple シリコン) の配布物を作る: dist-package/irodori-<版>-macos-arm64.zip (中身は irodori-tts-server.app と説明・ライセンス)
# Mac の上で動かす。
#   src/package/package_macos.sh
# 要るもの: Rust、Xcode Command Line Tools (clang++、sips、iconutil、codesign、ditto)、node + pnpm。
# 署名は、その場かぎりの署名 (ad-hoc) だけ。Apple の公証は受けていないので、ダウンロードした Mac では初回に警告が出る。
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
NAME=irodori-$VERSION-macos-arm64
STAGE=$OUT/$NAME
APP=$STAGE/irodori-tts-server.app
rm -rf "$STAGE" "$OUT/$NAME.zip"
build_gui
(cd "$APPS/irodori-server" && cargo build --release --locked)
(cd "$APPS/gui/src-tauri" && cargo build --release --locked)
IRN_OUT="$OUT/build-macos" "$ENGINE/tools/build_metal.sh"
# irodori-tts-server.app: 実行ファイルは irodori-server (引数なしで起動されるとウィンドウつきで動く)。画面は Resources/web
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
add_common "$STAGE" "$APP/Contents/Resources/web"
cp "$APPS/irodori-server/target/release/irodori-server" "$APPS/gui/src-tauri/target/release/irodori-app" \
  "$OUT/build-macos/libirn_metal.dylib" "$APP/Contents/MacOS/"
strip -S "$APP/Contents/MacOS/irodori-server" "$APP/Contents/MacOS/irodori-app"
sed "s/@VERSION@/$VERSION/g" "$ROOT/src/package/Info.plist" > "$APP/Contents/Info.plist"
# アイコン (icon.png → icon.icns)
ICONSET=$OUT/icon.iconset
rm -rf "$ICONSET" && mkdir -p "$ICONSET"
for size in 16 32 128 256; do
  sips -z $size $size "$APPS/gui/src-tauri/icons/icon.png" --out "$ICONSET/icon_${size}x${size}.png" >/dev/null
done
for size in 16 128; do
  double=$((size * 2))
  sips -z $double $double "$APPS/gui/src-tauri/icons/icon.png" --out "$ICONSET/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/icon.icns"
rm -rf "$ICONSET"
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"
(cd "$OUT" && ditto -c -k --keepParent "$NAME" "$NAME.zip")
echo "built $OUT/$NAME.zip"
