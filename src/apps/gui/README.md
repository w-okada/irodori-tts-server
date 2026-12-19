# Irodori GUI

Irodori 音声合成の画面。TypeScript + React + Vite。**サーバの操作は REST (`/api/v1`) と WebSocket (`/ws/speak`) だけ**で行う
(仕様は [`../irodori-server/docs/api.md`](../irodori-server/docs/api.md))。同じ画面を 2 通りに使う:

- **ブラウザ**: `irodori-server --web-dir dist` が配信する。`http://127.0.0.1:18889/` を開く。
- **ウィンドウ (Tauri v2)**: `src-tauri/` の `irodori-app`。画面を表示するだけで、サーバは持たない。`irodori-server --gui` が
  子プロセスとして開き、サーバの場所とトークンを環境変数で渡す。ウィンドウを閉じるとサーバも終わり、サーバが終わるとウィンドウも
  閉じる (サーバとつないだ標準入力のパイプが閉じるのを見ている)。Tauri の invoke で渡すのは「サーバの場所とトークン」
  (`server_endpoint`) と「ファイルを選ぶ窓」(`pick_file`) だけ。

```sh
cd src/apps/gui
pnpm install
pnpm build                     # 型チェック + dist/ を作る
../irodori-server/target/release/irodori-server --data-dir <データの置き場> --web-dir dist --start   # ブラウザ版
cd src-tauri && cargo build --release                                                              # ウィンドウ (先に pnpm build。画面は実行ファイルに埋め込まれる)
../irodori-server/target/release/irodori-server --gui --gui-app src-tauri/target/release/irodori-app   # ウィンドウつきで起動
```

ウィンドウの Windows 版は Linux からクロスビルドできる (`cargo build --release --target x86_64-pc-windows-gnu`。MinGW-w64 と、
PATH の上の `x86_64-w64-mingw32-windres` / `-gcc` が要る)。できた `irodori-app.exe` は、同じフォルダの `WebView2Loader.dll`
(ビルド結果の隣にできる) と、OS の WebView2 ランタイムを使う。macOS 版は Mac の上で `cargo build --release`。

開発 (ホットリロード) は `IRODORI_SERVER=http://127.0.0.1:18889 pnpm dev`。サーバは `--allow-origin http://127.0.0.1:5174` を
付けて起動する (この開発モードは動かしていない)。

## 画面

上から順に:

0. **必要なファイルのダウンロード**: codec とモデルがそろっていない間だけ、一番上にカードを出す (進み具合、中止、失敗の理由と再試行)。
1. **ヘッダ**: タイトル、バージョン、接続状態、GitHub と Buy Me a Coffee へのリンク (`src/links.ts`)、テーマ (ライト / ダーク)、
   言語 (日本語 / English)。テーマと言語はブラウザに保存する。
2. **ボイス**: タイルの一覧 (アイコン、名前、参照音声 / 声の説明文 / 話し方のバッジ)。タイルを押すと読み上げに使うボイスになる。
   ボイスが 1 つも無いときは、追加を促す案内を出す (ボイスを選ばない読み上げは無い)。
   「ボイスを追加」(名前と、声の決め方 = 参照音声か声の説明文。参照音声は選んだその場で試聴でき、声の説明文は種とサンプル文から音声を生成してプレイヤーで確かめ、「説明文として追加」(説明文と種を保存) か「参照音声を生成して追加」(生成したサンプルの音声を参照音声として登録。文章が変わっても声が安定する) を選ぶ)、「ボイスを編集」(選んでいるボイスのアイコン、名前、参照音声の登録・試聴・解除、
   声の説明文、話し方の説明文の既定、削除)。
3. **2 カラム**
   - 左: 選んでいるボイスの大きいアイコンと説明文、**パフォーマンス** (最初の音まで、合成の全体、速度、音声の長さ、声の用意、セグメント)。
   - 右: **モデル** (選んでいるモデルの表示、開始 / 停止、「モデルを管理」= 使うモデルの選択、ダウンロード・取り込み・削除と codec の登録)、**読み上げテキスト** (文章、句読点で区切るかどうか、「話し方を調整」= 話し方の説明文と話速、読み上げる / 止める)、**プレイヤー** (最後に合成した音声の再生と「WAV を保存」)。合成中は、届いたブロックを順に鳴らす。
4. **詳細メニュー**: 詳細設定 (バックエンド、スレッド数、長さの上限、分割の文字数)、サーバ情報、ログ、データ (区分ごとの使用量と、区分を選んでの初期化: 設定 / ボイス / キャッシュ / モデル / codec / ダウンロードの途中のファイル)。

## 構成

```
src/api/types.ts      REST / WebSocket の JSON の型
src/api/client.ts     REST クライアント + /ws/speak (fetch と WebSocket だけ。React に依存しない)
src/audio/player.ts   届いたブロックを切れ目なく鳴らす、WAV にする
src/speech.ts         発話 1 つの進行 (送る、鳴らす、止める、統計と WAV)
src/prefs.ts          言語とテーマ
src/i18n/             文言の辞書 (en.ts が基準、ja.ts は同じキーを型で強制)
src/links.ts          ヘッダのリンク
src/App.tsx           ヘッダと全体の状態 (1 秒ごとに状態を読み、一覧が変わったら読み直す)
src/components/       Dialog、Portrait
src/views/            VoicesCard、StatusCards、SpeakCards、ModelsDialog、SettingsDialogs、DataDialogs
src/styles.css        素の CSS (テーマは CSS 変数)
src-tauri/            Tauri v2 のシェル (Rust)。アイコンは自作
tools/smoke.mjs       動いているサーバの画面を開いて読み上げまで通す確認 (playwright-core + 既存の Chromium)
docs/screenshots/     その確認で撮った画面の出力先 (git の管理外)
```

依存 (実行時): react 19 / react-dom 19。UI ライブラリ、CSS フレームワーク、状態管理ライブラリは使っていない。
