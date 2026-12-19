# irodori-server

server-core に REST と WebSocket の口を付けたサーバ (GUI なし)。OpenAI の Speech API と同じ形の口 (`POST /v1/audio/speech`) もある。仕様は [`docs/api.md`](docs/api.md)。

```sh
cargo build --release
target/release/irodori-server [--data-dir <データの置き場>] [--host 127.0.0.1] [--port 18889] [--token <文字列>] \
    [--web-dir ../gui/dist] [--allow-origin <Origin>]... [--start] [--no-download] [--backend-dir <フォルダ>] \
    [--gui] [--gui-app <irodori-app のパス>]
```

起動のしかたは 2 通り:

- **サーバだけ** (オプションなし): 画面はブラウザから開く (`--web-dir` を付けたとき)、または API だけを使う。
- **ウィンドウつき** (`--gui`): サーバを立てたあと、ウィンドウ ([`../gui/src-tauri`](../gui/src-tauri) の `irodori-app`) を
  子プロセスとして開く。ウィンドウを閉じるとサーバも終わり、サーバが終わる (強制終了も含む) とウィンドウも閉じる。
  `irodori-app` は `irodori-server` と同じフォルダに置く (別の場所なら `--gui-app`)。Windows は `WebView2Loader.dll` も同じフォルダに置く。
  `--gui` のときは、`--port` を省くと空きポート、`--token` を省くとその場で作ったトークンになり、`--start` と同じくエンジンも読み込む。
  `irodori-app` を単体で起動 (ダブルクリック) すると、隣の `irodori-server` を `--gui` 付きで立ち上げて自分は終わる
  (引数はサーバへそのまま渡す。Windows ではコンソールの窓が出ない)。利用者はこれを入口にする。

- `--data-dir` を省くと OS ごとの既定の置き場 (Linux: `~/.local/share/irodori-tts-server`、Windows: `%APPDATA%\irodori-tts-server`、
  macOS: `~/Library/Application Support/irodori-tts-server`)。

- 既定の待ち受けは 127.0.0.1 だけ。`--host 0.0.0.0` (か、その計算機の IP アドレス) でほかの計算機からも受ける。
  そのときは `--token` が必須。画面は `http://<サーバの IP>:18889/?token=<文字列>` で開く。
  通信は平文 (TLS なし) なので、信頼できる LAN の中だけで使う。
- `--port` を省くと 18889 で待ち受ける。使われていたら 18890 から順に空いているポートを探す (20 個まで)。実際の場所は
  起動時に `irodori-server: http://127.0.0.1:<ポート>` と表示する。`--port` を指定したときは、そのポートだけを使う。
- `--web-dir` を付けると画面 (GUI の dist) も配信する。`http://127.0.0.1:18889/` を開く。
- モデルと codec は同梱していない。codec が無いか、モデルが 1 つも無ければ、起動時に Hugging Face から取得して
  (高速デコーダつきの codec 0.15 GB、PDD 2 step 4.8 GB。高品質版の codec 0.4 GB は、画面の詳細設定から追加で取得する)、そろったらエンジンを開始する。`--no-download` で止められる。
- `--start` は、設定にモデルが選ばれていれば起動時にエンジンを読み込む。
- GPU で動かすには、その OS 向けのライブラリ (Linux: `libirn_cuda.so`、Windows: `irn_dx.dll`、macOS: `libirn_metal.dylib`。
  作り方はエンジンの README の「GPU バックエンド」) を `irodori-server` と同じフォルダに置くか、`--backend-dir` で場所を渡す
  (このリポジトリの中でビルドしたサーバは、エンジンのビルドフォルダにあるものを自分で見つける)。そのうえで設定の
  `backend` を `cuda` / `dx` / `metal` にする (画面では「詳細設定」)。使えるかどうかは `GET /api/v1/info` の `backends`。
- Linux の CUDA (`libirn_cuda.so`) は NVIDIA の `libcudart.so.12` / `libcublas.so.12` / `libcublasLt.so.12` に頼る。
  この 3 つは配布物に入れない (約 0.9 GB あり、NVIDIA の利用許諾 (EULA) のもとのファイルなので)。OS に CUDA 12 が
  入っていなければ、画面の「詳細設定」(API では `POST /api/v1/downloads/cuda-runtime`) で NVIDIA が PyPI に置いている
  wheel を取得し、中の `.so` を書き換えずに `<data>/runtime/cuda/` へ取り出して、このプロセスに先に読み込む
  (取得は約 0.6 GB。版と SHA-256 は固定)。NVIDIA のドライバは別に要る。配布する `libirn_cuda.so` には、
  開発機のフォルダを指す RUNPATH を残さない。
- Windows 向けは Linux からクロスビルドできる (`cargo build --release --target x86_64-pc-windows-gnu`。MinGW-w64 が要る)。
  できた `irodori-server.exe` は追加の DLL なしで動く。

```sh
A=http://127.0.0.1:18889/api/v1
curl -X POST $A/models/import -d '{"path": "/…/model.safetensors", "name": "PDD 2 step"}'
curl -X PUT $A/codec -d '{"path": "/…/weights.pth"}'
curl -X POST $A/voices -d '{"name": "voice1"}'   # 返る "id" (UUID) を V に入れる
curl -X PUT $A/voices/$V/ref --data-binary @ref.wav
curl -X PATCH $A/settings -d "{\"model_id\": \"pdd-2-step\", \"voice_id\": \"$V\"}"
curl -X POST "$A/engine/start?wait=1"
curl -X POST $A/speak -d '{"text": "今日はとても良い天気ですね。"}' -o out.wav
```

自動テストは Origin の判定だけ。
