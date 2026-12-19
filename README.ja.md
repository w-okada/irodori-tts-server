# Irodori TTS Server

[English](README.md) | 日本語

日本語の音声合成モデル [Irodori-TTS v5-Small](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step) を、手元の PC で動かすためのアプリケーションです。Python も PyTorch も要りません。推論エンジンは C++ の自前実装で、ダウンロードして展開すればそのまま動きます。

- **読み上げ**: 文章を入力すると音声になります (24 kHz。高品質の 48 kHz も選べます)。できた分から順に再生します。
- **声の指定**: 数秒の参照音声から声を作るか、「落ち着いた女性の声」のような説明文で指定します。話し方 (ゆっくり、優しく など) も説明文で指定できます。
- **GPU 対応**: Windows は Direct3D 12 (メーカーを問わない)、macOS は Metal、Linux は NVIDIA CUDA。GPU が無くても CPU だけで実時間の 10 倍以上の速さで動きます。
- **API**: REST と WebSocket のほか、OpenAI の Speech API と同じ形の `POST /v1/audio/speech` を持ちます。
- **量子化なし**: デスクトップ版は fp32 のまま計算します。

## ダウンロード

[Releases](../../releases) から、OS に合ったものをダウンロードして展開します。

| OS | ファイル | 必要な環境 |
|---|---|---|
| Windows | `irodori-<版>-windows-x86_64.zip` | Windows 10 / 11 (x64、AVX2)。WebView2 ランタイム (Windows 11 には入っています) |
| macOS | `irodori-<版>-macos-arm64.zip` | Apple シリコン、macOS 14 以降 |
| Linux | `irodori-<版>-linux-x86_64.tar.gz` | x86-64 (AVX2)、glibc 2.39 以降 (Ubuntu 24.04 相当)。ウィンドウには WebKitGTK 4.1 (`libwebkit2gtk-4.1-0`) |

メモリは 8 GB 以上を推奨します。モデルは配布物に入っていません。最初の起動で約 5 GB を Hugging Face からダウンロードします。

コード署名はしていません。

- **Windows**: SmartScreen の警告が出たら、「詳細情報」→「実行」を選びます。
- **macOS**: 初回は `irodori-tts-server.app` を右クリックして「開く」を選びます。それでも開けないときは、ターミナルで `xattr -dr com.apple.quarantine irodori-tts-server.app` を実行します。

## 使い方

### ウィンドウつきで起動する

| OS | 起動のしかた |
|---|---|
| Windows | `irodori-app.exe` をダブルクリック |
| macOS | `irodori-tts-server.app` をダブルクリック |
| Linux | `./irodori-app` |

1. 最初の起動では、モデルのダウンロードが終わるのを待ちます。
2. 「ボイスを追加」で、参照音声か説明文から声を作ります。
3. 文章を入力して「読み上げる」を押します。

ウィンドウを閉じると、サーバも一緒に終わります。

### サーバだけを起動する

ブラウザや API から使うときは、サーバだけを起動します。

```sh
irodori-server            # macOS: irodori-tts-server.app/Contents/MacOS/irodori-server --port 18889
```

起動時に表示される場所 (既定は `http://127.0.0.1:18889/`) をブラウザで開くと、ウィンドウ版と同じ画面が使えます。18889 が使われていれば、空いている次のポートで起動します。

ほかの PC から使うときは `--host 0.0.0.0 --token <文字列>` を付けます。通信は暗号化されないので、信頼できる LAN の中だけで使ってください。

### API から使う

OpenAI の Speech API と同じ形で呼べます。`voice` には、画面で作ったボイスの ID を指定します。

```sh
curl http://127.0.0.1:18889/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "irodori", "input": "今日はとても良い天気ですね。", "voice": "<ボイスの ID>", "response_format": "wav"}' \
  -o speech.wav
```

画面のプレイヤーにある「スクリプトを表示」を押すと、直前の読み上げを再現する Python / TypeScript / curl のスクリプトが出ます。API の全体は [`src/apps/irodori-server/docs/api.md`](src/apps/irodori-server/docs/api.md) にあります。

### GPU を使う

「詳細設定」でバックエンドを選びます。

| OS | バックエンド | 必要なもの |
|---|---|---|
| Windows | Direct3D 12 | Direct3D 12 に対応した GPU |
| macOS | Metal | (追加のものは不要) |
| Linux | NVIDIA CUDA | NVIDIA のドライバ。CUDA 12 が入っていなければ、同じ画面から NVIDIA のライブラリ (約 0.6 GB) をダウンロードできます |

## 速度

約 5.6 秒の音声を合成するのにかかった時間です (PDD 2 step、参照音声を登録した声)。「最初の音」は文章を受け取ってから最初の音声ができるまで、「全体」は最後の波形までです。

| 機械 | バックエンド | 高速: 最初の音 | 高速: 全体 | 高品質: 最初の音 | 高品質: 全体 |
|---|---|---|---|---|---|
| Linux、Core i9-14900KF | CPU | 178 ms | 188 ms | 264 ms | 786 ms |
| Linux、GeForce RTX 4090 | CUDA | 16 ms | 27 ms | 16 ms | 40 ms |
| Windows 11、Ryzen 9 7900X | CPU | 220 ms | 234 ms | 320 ms | 897 ms |
| Windows 11、Radeon RX 7900 XTX | Direct3D 12 | 28 ms | 43 ms | 26 ms | 65 ms |
| macOS、M1 | CPU | 362 ms | 392 ms | 396 ms | 1,239 ms |
| macOS、M1 | Metal | 224 ms | 261 ms | 284 ms | 1,122 ms |

- 「高速」は既定の高速デコーダ (24 kHz)、「高品質」は高品質デコーダ (48 kHz) です。配布物のサーバで、できた分から順に受け取る呼び出し方 (画面の再生と同じ) を使い、毎回違う文を送って測った中央値です。CPU は 8 スレッドです。声を最初に使うときは、参照音声の処理に 0.1〜1.3 秒が加わります。
- 既定の高速デコーダは [Semantic-DACVAE-Japanese-32dim-Fast-Decoder](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder) です。出力は 24 kHz で、12 kHz より上の音は出ません。48 kHz で出力する高品質デコーダは、「詳細設定」から追加でダウンロードして切り替えます (約 0.4 GB)。ボイスはどちらでもそのまま使えます。
- 高速デコーダの復号は、どのバックエンドでも CPU で行います。GPU が受け持つのは、文章のエンコードとサンプリングです。
- GPU 版の出力は、同じシードの CPU 版と長さが一致します。
- 動作を確かめたのは上の機械だけです。NVIDIA / Intel の GPU での Direct3D 12 と、M1 以外の Mac は未確認です。

## モデルと利用上の注意

| モデル | 配布元 | ライセンス |
|---|---|---|
| Irodori-TTS v5-Small PDD 2 step / 4 step | [dena-ai](https://huggingface.co/dena-ai) | MIT |
| Irodori-TTS v5-Small MeanFlow 4 step | [Aratako](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) | MIT |
| Semantic-DACVAE-Japanese-32dim-Fast-Decoder (codec、既定) | [Aratako](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder) | MIT |
| Semantic-DACVAE-Japanese-32dim (codec、高品質版。任意) | [Aratako](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) | MIT |

モデルカードには利用上の制限が書かれています。**本人の同意なしに声を複製すること、なりすまし、誤解させる目的の音声の生成には使わないでください。** 参照音声には、話者本人の許可を得たものを使ってください。このアプリは、生成した音声に透かしを入れません。

## ブラウザ版 (試作)

[`src/apps/wasm`](src/apps/wasm) に、同じエンジンを WebAssembly にしてブラウザの中だけで合成する試作があります。wasm32 のメモリの上限 (4 GB) に収めるため、この版だけ大きな重みを INT8 に量子化しています。Chrome、8 スレッド、Core i9-14900KF で、3.4 秒の音声の合成に 1.6 秒でした。配布物には入っていません。

## ソースからビルドする

| フォルダ | 内容 |
|---|---|
| `src/engines/irodori/` | 推論エンジン (C++20、ヘッダ主体)。C API は `include/irn/irn_tts.h` |
| `src/crates/irn/` | エンジンの Rust ラッパー |
| `src/apps/server-core/` | モデルと声の管理、設定、発話の待ち行列 |
| `src/apps/irodori-server/` | REST + WebSocket のサーバ |
| `src/apps/gui/` | 画面 (React) と、ウィンドウ (Tauri。`src-tauri/`) |
| `src/apps/wasm/` | ブラウザ版の試作 |

必要なもの: Rust、clang++ (C++20)、Node.js と pnpm。

```sh
cd src/apps/gui && pnpm install && pnpm build          # 画面
cd ../irodori-server && cargo build --release           # サーバ (エンジンも一緒にビルドされます)
cd ../gui/src-tauri && cargo build --release            # ウィンドウ
```

GPU バックエンドのビルドは [`src/engines/irodori/README.md`](src/engines/irodori/README.md) を見てください。配布物 (zip / tar.gz) は [`src/package/`](src/package) のスクリプトで作ります。GitHub Actions も同じスクリプトを使います。

## ライセンス

このアプリケーションは [MIT License](LICENSE) です。組み込まれているソフトウェアの一覧と全文は、画面の「ライセンス情報」と、配布物の `THIRD-PARTY-LICENSES.txt` で見られます。

## 謝辞

- [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) (Aratako 氏): モデルと元の実装
- [DACVAE](https://github.com/facebookresearch/dacvae)、[Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec): codec
- [Hugging Face Transformers](https://github.com/huggingface/transformers): 高速デコーダの構造 (Liquid Codec / LFM の層)
