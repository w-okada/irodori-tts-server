#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# em++ writes an intermediate .wasm before optimizing and renaming its imports.
# Keep intermediate module / loader pairs outside the document root.
stage=$(mktemp -d build-stage-XXXXXXXX)
trap 'rm -rf -- "$stage"' EXIT
../gui/node_modules/.bin/tsc --target ES2022 --module ESNext --skipLibCheck ../gui/src/audio/player.ts --outDir "$stage"
build() {
  local name="$1"
  shift
  em++ bridge.cpp -I../../engines/irodori/include -std=c++20 -O3 -DNDEBUG \
    -msimd128 -mavx2 -ffp-contract=off -fwasm-exceptions --no-entry \
    -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=worker -sFORCE_FILESYSTEM \
    -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB -sSTACK_SIZE=4MB \
    -sEXPORTED_FUNCTIONS=_malloc,_free -sEXPORTED_RUNTIME_METHODS=FS,HEAPU8,HEAPF32,ccall,UTF8ToString \
    "$@" -o "$stage/irn-$name.mjs"
}
build mt -pthread -sPTHREAD_POOL_SIZE='Math.max(0,Math.min(8,navigator.hardwareConcurrency||1)-1)' &
mt=$!
result=0
build st || result=$?
wait "$mt" || result=$?
if (( result )); then exit "$result"; fi
cp index.html app.js worker.js style.css "$stage/"
# The same list as the desktop application (a superset: it also covers the Emscripten runtime linked into the .wasm).
node ../../package/licenses-text.mjs ../gui/public/licenses.json > "$stage/THIRD-PARTY-LICENSES.txt"
mkdir -p build-web
mv "$stage"/* build-web/
