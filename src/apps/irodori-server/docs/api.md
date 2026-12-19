# irodori-server API (版 1)

`http://127.0.0.1:<port>` (既定 18889)。JSON は UTF-8。失敗は `{"error": {"code", "message"}}` と HTTP の状態コード。

| code | HTTP | 意味 |
|---|---|---|
| `invalid_argument` | 400 | 引数の誤り |
| `unauthorized` | 401 | トークンが無い / 違う |
| `forbidden` | 403 | 許可していない Origin |
| `not_found` | 404 | 無い id、無いファイル |
| `conflict` | 409 | いまの状態ではできない (エンジン未開始、使用中のモデルの削除) |
| `cancelled` | 409 | 発話が打ち切られた |
| `too_large` | 413 | 大きすぎる |
| `unsupported` | 422 | 非対応のモデルやバックエンド |
| `engine` / `io` / `internal` | 500 | エンジン、ファイル、内部の失敗 |

**守り**: `--token` を付けて起動すると、`/api/` と `/ws/` は `Authorization: Bearer <token>` か `?token=<token>` を要求する。
`Origin` ヘッダー (ブラウザが付ける) があれば、このサーバ自身 (127.0.0.1 / localhost)、Tauri の画面、`--allow-origin` で
許可したものだけを通す。既定の待ち受けは 127.0.0.1 だけ。`--host` でほかの計算機からも受けるときはトークンが必須で、
このサーバ自身が配信した画面の Origin は Host の名前を問わず通す。

## 状態と設定

| | |
|---|---|
| `GET /api/v1/info` | 名前、版、バックエンドの一覧 `backends` (`name`、`available`、使えない理由 `reason`、この OS 向けかどうか `this_os`)、データディレクトリ |
| `GET /api/v1/status` | `state` (`stopped` / `loading` / `ready` / `error`)、`engine` (動作中のエンジンの情報)、`error`、`speaking` (合成中の発話の id)、`queued`、`voices_loaded`、`models_rev`、`voices_rev` (一覧が変わると増える)、`downloads` (下の「取得」と同じ一覧) |
| `GET /api/v1/settings` | `{"settings": {...}}` |
| `PATCH /api/v1/settings` | 渡した項目だけ変える。`{"settings", "restart_required"}` |
| `POST /api/v1/engine/start` | 設定のモデルでエンジンを読み込む (動いていれば作り直す)。すぐ戻る。`?wait=1` で読み込みが終わるまで待つ |
| `POST /api/v1/engine/stop` | エンジンを破棄する |

設定の項目: `model_id`、`voice_id` (既定の声)、`backend` (`cpu` / `cuda` = Linux / `dx` = Windows / `metal` = macOS。`info` の `backends` で `available` のもの)、`threads` (0: 自動)、`cpu_affinity`、`gpu_device` (`dx` のアダプタ番号。省略で既定)、`decoder` (`fast` = 高速デコーダで 24 kHz、既定 / `standard` = 高品質版で 48 kHz。高品質版は取得物 `codec` を追加で取得する。選んだほうが無く、もう一方があれば、そちらで動く)、
`max_seconds` (0: 60)、`segment_max_chars` (10〜300、既定 60)、`speed` (話速。0.5〜2、既定 1)。`voice_id`、`segment_max_chars`、`speed` 以外は、変えた後に
`engine/start` で反映される (`restart_required`)。

## モデル

| | |
|---|---|
| `GET /api/v1/models` | `{"models": [...], "codec": {"present", "file_bytes"}, "fast_decoder": {"present", "file_bytes"}}` |
| `POST /api/v1/models/import` | `{"path", "name", "tokenizer_dir"?}`。`path` はサーバの上の model.safetensors。tokenizer は既定で隣の `tokenizer` フォルダ |
| `PATCH /api/v1/models/:id` | `{"name"?, "description"?}` |
| `DELETE /api/v1/models/:id` | 使用中なら 409 |
| `PUT /api/v1/codec` | `{"path"}`。DACVAE の weights.pth (全モデル共通) |

モデルの項目: `id`、`name`、`description`、`kind` (`pdd` / `meanflow`)、`steps`、`has_speaker`、`has_voice_caption`、
`has_style_caption`、`has_duration`、`max_ref_seconds`、`file_bytes`、`source` (取得元の一覧の id。手で取り込んだものは空)、`created_unix`。

## 取得 (Hugging Face からのダウンロード)

モデルと codec はアプリに同梱しない。起動時に、codec が無ければ codec を、モデルが 1 つも無ければ既定のモデル (PDD 2 step) を
取得し、そろったらエンジンを開始する (`--no-download` で止める)。版 (revision)・大きさ・SHA-256 を固定してあり、合わなければ
取り込まない。途中で切れたり打ち切ったりした分は `downloads/<id>/` に残り、次は続きから取る。

| | |
|---|---|
| `GET /api/v1/downloads` | `{"downloads": [...]}`。取得できるものの一覧と状態 |
| `POST /api/v1/downloads/:id` | 取得を始める (すぐ戻る) |
| `DELETE /api/v1/downloads/:id` | 取得を打ち切る |

一覧の id: `codec`、`pdd-2-step`、`pdd-4-step`、`meanflow-4-step`。項目: `id`、`name`、`kind` (`model` / `codec`)、`repo`、`license`、
`default` (起動時に取得する組か)、`total_bytes`、`done_bytes`、`state` (`none` / `downloading` / `installing` / `failed` /
`cancelled` / `installed`)、`error`。

## 声

| | |
|---|---|
| `GET /api/v1/voices` | `{"voices": [...]}` |
| `POST /api/v1/voices` | `{"name"}`。空の声を作る。返る `id` (UUID) が、以後この声を指す |
| `GET /api/v1/voices/:id` | |
| `PATCH /api/v1/voices/:id` | `{"name"?, "description"?, "voice_caption"?, "style_caption"?, "settings"?}` |
| `DELETE /api/v1/voices/:id` | |
| `PUT /api/v1/voices/:id/ref` | 本文 = WAV のバイト列 (PCM 8〜32 bit か float、0.5 秒以上、100 MB まで) |
| `GET /api/v1/voices/:id/ref` | 登録した WAV (`audio/wav`) |
| `DELETE /api/v1/voices/:id/ref` | |
| `PUT /api/v1/voices/:id/icon` | 本文 = 画像のバイト列 (PNG / JPEG / WebP / GIF、5 MB まで。種類は中身から判定) |
| `GET /api/v1/voices/:id/icon` | 登録した画像 |
| `DELETE /api/v1/voices/:id/icon` | |

声の項目: `id`、`name`、`description`、`voice_caption` (声の説明文)、`style_caption` (話し方の説明文の既定)、`has_ref`、
`ref_seconds`、`ref_sample_rate`、`ref_channels`、`ref_bytes`、`ref_rev`、`has_icon`、`icon_type`、`icon_rev`、`settings` (`duration_scale` 0.5〜2、`seed`
(null: 毎回変える)、`prefer_caption`)、`created_unix`。

## ログとデータ

| | |
|---|---|
| `GET /api/v1/logs?after=SEQ` | `{"lines": [{"seq", "unix_ms", "level", "text"}], "last_seq"}`。サーバを起動してからの記録 (メモリ上に新しいものから 1000 行)。`after` より新しい行だけを返す |
| `GET /api/v1/data` | `{"data_dir", "usage"}`。`usage`: `models_bytes`、`codec_bytes`、`voices_bytes`、`cache_bytes`、`downloads_bytes`、`models` (数)、`voices` (数)、`settings` (設定ファイルがあるか) |
| `POST /api/v1/data/reset` | `{"targets": [...], "confirm": "reset"}`。選んだ区分を消す (元には戻せない)。`{"reset": {"done", "freed_bytes", "failed"}, "usage", "status"}` |

初期化の区分 (`confirm` が `"reset"` でなければ 400):

| 区分 | 消すもの |
|---|---|
| `settings` | バックエンド、スレッド数などを既定値に戻す。選んでいるモデルとボイスは残す |
| `voices` | すべての声 (参照音声、説明文、アイコン、設定)。既定の声の選択も外れる |
| `cache` | 参照音声の潜在表現のキャッシュ (次に使うときに作り直される) |
| `models` | すべてのモデル。選択も外れる |
| `codec` | codec |
| `downloads` | 取得の途中のファイル。取得中なら止める |

`cache` と `downloads` 以外を含むときは、先にエンジンを止める (自動では再開しない)。モデルと codec は、消したあとその場では
取得し直さない (`POST /downloads/:id` か、次の起動時)。

## 発話

発話の指定 (どちらの口でも同じ):

```json
{ "text": "こんにちは。", "voice_id": null, "voice_caption": null, "style_caption": null,
  "seed": null, "duration_scale": null, "segment_max_chars": null, "split": null, "speed": null }
```

`text` 以外は省略できる。`voice_id` は声の id (UUID。`GET /voices` の `id`)。無ければ設定の既定の声。`style_caption` は声の既定の代わり (空文字列: なし)。
`split` が `false` なら、文の切れ目で分けずに全体を 1 回で合成する (既定は分ける)。
`speed` は話速 (0.5〜2。省略: 設定の `speed`)。合成した音声を、サーバが音の高さを変えずに伸び縮みさせる (WSOLA)。
モデルに長さを変えさせる `duration_scale` とは別の仕組みで、返る音声・`samples`・統計の `seconds` は、変換した後のものになる。

| | |
|---|---|
| `POST /api/v1/speak` | 最後まで合成して WAV (モノラル 16 bit。高速デコーダは 24 kHz、高品質版は 48 kHz) を返す。統計は `X-Speech-Stats` ヘッダー (JSON) |
| `POST /api/v1/speak/cancel` | `{"id"?}`。省略すると全部の発話を打ち切る |

### `POST /v1/audio/speech` (OpenAI の Speech API と同じ形)

OpenAI のクライアントの `base_url` を `http://<このサーバ>/v1` に、API キーをトークンにすると、そのまま呼べる。
合成できた分から、チャンク転送で返る (セグメントごと)。

| 項目 | 扱い |
|---|---|
| `input` | 読み上げる文章 (必須) |
| `voice` | 声の id (UUID) か、声の名前 (同じ名前が複数あれば、作成順で最初)。文字列か `{"id": "..."}`。省略すると設定の既定の声 |
| `instructions` | 話し方の説明文 (`style_caption`) |
| `speed` | 話速。0.5〜2 の外は、上限と下限に丸める |
| `response_format` | `wav` (高速デコーダは 24 kHz、高品質版は 48 kHz) か `pcm` (24 kHz。ヘッダーなし)。どちらも 16 bit モノラル。省略すると `wav`。ほか (`mp3` など) は 400 |
| `model` | 受け取るだけ (動いているモデルを使う) |
| `stream_format` | 省略か `audio`。`sse` は 400 |

- `wav` は流しながら返すので、ヘッダーの長さの欄は `0xFFFFFFFF` (不明) になる。
- 応答の `X-Sample-Rate` ヘッダーに、返した音声のサンプリング周波数が入る。
- エラーは OpenAI と同じ形: `{"error": {"message", "type", "param", "code"}}`。最初の音声が出るまでの失敗は HTTP のエラーで返り、
  それより後の失敗は、応答が途中で切れる。
- 接続を切ると、その発話は打ち切られる。

### `GET /ws/speak` (WebSocket)

発話の指定を JSON のテキストで送ると、次の順に届く。1 本の接続で、終わるたびに次の発話を送れる。

1. `{"type": "accepted", "id", "sample_rate", "segments"}`
2. セグメントごとに `{"type": "segment", "index", "text", "samples", "begin_ms"}`、続けてその波形
   (バイナリ。float32 リトルエンディアン、モノラル)。波形はブロックごとに分かれて届く
3. 最後に 1 つ: `{"type": "done", "id", "stats"}` / `{"type": "failed", "code", "message"}` / `{"type": "cancelled", "id"}`

発話の途中で `{"type": "cancel"}` を送ると打ち切る。接続を切っても打ち切られる。

`stats`: `segments`、`samples`、`seconds`、`queue_ms` (待ち行列で待った時間)、`first_audio_ms` (処理を始めてから最初の波形まで)、
`total_ms`、`voice_ms` (声の用意。読み込み済みなら 0)、`seed`、`ignored` (モデルが受け付けず使わなかった条件)。
