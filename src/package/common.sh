# 配布物を作るスクリプトの共通部分 (source して使う)。
#   ROOT     リポジトリの場所
#   VERSION  版 (irodori-server の Cargo.toml。環境変数 IRODORI_VERSION で上書きできる)
#   OUT      出力先 (既定 dist-package。環境変数 IRODORI_PACKAGE_DIR で上書きできる)
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
VERSION=${IRODORI_VERSION:-$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/src/apps/irodori-server/Cargo.toml" | head -1)}
OUT=${IRODORI_PACKAGE_DIR:-$ROOT/dist-package}
APPS=$ROOT/src/apps
ENGINE=$ROOT/src/engines/irodori

# 画面 (GUI の dist) を作る。IRODORI_SKIP_GUI=1 なら、既にある dist を使う
build_gui() {
  if [ "${IRODORI_SKIP_GUI:-}" = 1 ] && [ -f "$APPS/gui/dist/index.html" ]; then return; fi
  (cd "$APPS/gui" && pnpm install --frozen-lockfile && pnpm build)
}

# どの OS の配布物にも入れるもの: 画面、ライセンス、説明
#   $1: 置き場  $2: 画面 (web) の置き場
add_common() {
  mkdir -p "$1" "$2"
  cp -R "$APPS/gui/dist/." "$2/"
  cp "$ROOT/LICENSE" "$1/LICENSE.txt"
  # IRODORI_THIRD_PARTY: 作ってあるテキストを使う (node の無い機械で試すとき)
  if [ -n "${IRODORI_THIRD_PARTY:-}" ]; then
    cp "$IRODORI_THIRD_PARTY" "$1/THIRD-PARTY-LICENSES.txt"
  else
    node "$ROOT/src/package/licenses-text.mjs" "$APPS/gui/public/licenses.json" > "$1/THIRD-PARTY-LICENSES.txt"
  fi
  cp "$ROOT/src/package/README.txt" "$1/README.txt"
}
