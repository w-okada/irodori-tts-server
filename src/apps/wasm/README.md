# Irodori WebAssembly 版

このリポジトリの [C++ エンジン](../../engines/irodori) をブラウザ内で動かす独立した試作。ページとモデルを静的 HTTP サーバから読み込み、専用の Web Worker でテキストから 48 kHz モノラルの波形を生成する。既存の GUI と音声プレイヤーを共有する。合成中はネットワークが切れても動作する。ページの再読み込みには静的サーバが必要。

## ビルド済みの場合

```bash
cd src/apps/wasm
python3 serve.py
```

[http://127.0.0.1:18890/](http://127.0.0.1:18890/) を開き、モデルを選んで「モデルを読み込む」を押す。PDD なら既定の説明文とテキストのまま「読み上げる」で試せる。合成した音声は再生中にも WAV として保存できる。モデルを切り替えるときは「モデルを解放」を押す。

- **PDD 2 step / 4 step** は声の説明文と参照音声のどちらかを選べる。話し方の説明文はどちらでも使える。
- **MeanFlow 4 step** は参照音声を選ぶ。説明文は使えない。
- **参照音声** はブラウザでデコードできる 0.5〜15 秒、32 MB 以下の音声。話者本人の許可を得たものを使用する。同じファイルを続けて使う場合、エンジンが話者の特徴を再利用する。音声や文章をサーバに送信しない。
- **生成終了を待って再生** は既定でオン。分割した文章も全文の合成が終わってから自動再生する。オフにすると音声が届いた順に再生する。合成が再生に追いつかず音が途切れるときはオンにする。
- **文章** は最大 1,000 文字。改行、文末、60 文字で区切り、各部分を独立に合成する。1 回の生成上限は 20 秒、条件の合計は 512 トークン。長い文が途切れる場合は短く区切る。停止は再生をすぐに止め、計算中の処理が戻ったところで次のブロックの生成を止める。

## LAN の別端末から使う場合

`--host` でこの PC の LAN 側 IPv4 アドレスを指定する。下の例は `192.168.0.3` の場合。配信対象は `build-web/` 以下で、認証はない。接続できる端末はモデルも取得できるので、信頼できる LAN で使う。

```bash
# src/apps/wasm から起動。HTTP の LAN 接続は 1 スレッド。
python3 serve.py --host 192.168.0.3 --port 18890

# HTTPS は別の端末で起動。接続先 IP に対応する証明書と秘密鍵を配信フォルダの外に置く。
python3 serve.py --host 192.168.0.3 --port 18891 --cert ../../../work/https/cert.pem --key ../../../work/https/key.pem
```

ブラウザで `https://192.168.0.3:18891/` または `http://192.168.0.3:18890/` を開く。マルチスレッドを使うには接続端末で信頼される証明書を使う。自己署名証明書の場合、端末によっては警告が出る。画面の「準備完了」の横に実際のスレッド数が表示される。

## 新しくビルドする場合

Linux、Emscripten 4.0.22、Node.js 24、pnpm、Python 3 と NumPy で確認。先に `em++` を PATH に通す。リポジトリ直下から実行する。

```bash
pnpm --dir src/apps/gui install --frozen-lockfile
src/apps/wasm/build.sh
python3 src/apps/wasm/prepare.py /path/to/data --model pdd-2-step
python3 src/apps/wasm/serve.py
```

`/path/to/data` は irodori-server のデータフォルダ。モデルが別の worktree に置かれていてもそのまま指定できる。必要なファイルは次のとおり。

```text
data/
  codec/weights.pth
  models/pdd-2-step/
    model.safetensors
    tokenizer/tokenizer.json
    tokenizer/tokenizer_config.json
```

`--model` は `pdd-2-step`（既定）、`pdd-4-step`、`meanflow-4-step`、`all`（3 種すべて）。指定した一覧を `build-web/manifest.json` に書く。変換はモデル更新時だけでよい。コードの変更には `build.sh` を再実行する。出力先の `build-web/` は Git 管理外。変換元のファイルには書き込まない。ブラウザで読み込むのは選択した 1 モデルと共通の codec、tokenizer だけ。

## 実装と制約

- 量子化は WebAssembly 版だけの例外。このリポジトリのエンジンは量子化しない方針 (fp16・TF32 も使わない) だが、wasm32 はメモリの上限が 4 GB で、FP32 のままの 4.7 GB のモデルが載らないため、この版に限って INT8 を使う。ネイティブ版 (Linux / Windows / macOS) は FP32 のまま。
- `prepare.py` が ModernBERT の埋め込み・線形層、DiT の attention と MLP の大きな重みを出力行ごとに対称 INT8 量子化する。線形層の重みは 16 行単位で並べ替える。未使用の continuation 用エンコーダを除外する。`model.irn` は独自形式。通常の safetensors や GGUF の代わりには使えない。
- ページ側で Wasm と JavaScript を一度ずつ取得し、各 Worker に渡す。モデルはページ側で取得したストリームを `worker.js` に渡し、直接 Wasm ヒープに転送する。`bridge.cpp` から `irn::tts::Engine` を呼ぶ。INT8 の線形層は各スレッドの作業領域で最大 512 列ずつ展開し、SIMD128 で FP32 の積和を計算する。量子化と丸めの違いで、同じシードでもネイティブ FP32 版とは波形が異なる。
- モデル一式の読み込みは約 2 GB。PDD 2 step の試行で Wasm ヒープは初期化後に約 3.27 GB、参照音声利用後に約 3.80 GB。ブラウザ自体や JS のメモリは別途必要。64 bit PC 向け。メモリ不足時は他のタブを閉じて再読み込みする。
- `serve.py` は既定でループバックのみに公開する。別の静的サーバを使う場合は localhost または HTTPS で配信し、`.wasm` を `application/wasm`、`.mjs` を `text/javascript` にする。`Cross-Origin-Opener-Policy: same-origin` と `Cross-Origin-Embedder-Policy: require-corp` が有効でクロスオリジン分離されたページでは最大 8 スレッドで動く。分離できないとき、または URL に `?single` を付けると 1 スレッドになる。
- ライセンス: `.wasm` には Emscripten のランタイム (musl、libc++、libc++abi、compiler-rt、libunwind、dlmalloc) が入る。`build.sh` が、デスクトップ版と同じ一覧 (これらを含む) を `build-web/THIRD-PARTY-LICENSES.txt` に書き、ページの下のリンクから開ける。
- モデル、codec は別配布物。利用条件は [PDD](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step)、[MeanFlow](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF)、[DACVAE](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) を参照。このエンジンは SilentCipher の透かしを付与しない。

## ブラウザテスト

Google Chrome と GUI の playwright-core を使う。別の端末で `serve.py` を起動し、`src/apps/wasm` から実行する。

```bash
node smoke.mjs
node smoke.mjs 'http://127.0.0.1:18890/?single'
MODEL=pdd-4-step node smoke.mjs http://127.0.0.1:18890/ /path/to/ref.wav
MODEL=meanflow-4-step node smoke.mjs http://127.0.0.1:18890/ /path/to/ref.wav
```

読み込み後にオフラインに切り替え、合成、WAV ダウンロード、サンプリング周波数、非無音、停止とモデル解放を確認する。参照音声を渡すとその音声でも合成する。第 3 引数に既存の出力ディレクトリを指定すると、WAV と画面を残す。テストでは音声出力をミュートする。
