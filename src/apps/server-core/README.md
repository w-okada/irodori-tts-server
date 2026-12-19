# server-core

Irodori 音声合成アプリのサーバの中核。コア API (`src/crates/irn`) の上のアプリ層で、GUI もネットワークも持たない
(REST / WebSocket は `irodori-server`、画面は `gui` の仕事)。

| 部品 | 役割 |
|---|---|
| `ServerCore` | エンジンの読み込みと破棄、発話の待ち行列 (先着順で 1 つずつ)、長い文章の分割、打ち切り、状態 |
| `ModelStore` | モデル (model.safetensors + tokenizer) の取り込み・一覧・削除と、全モデル共通の codec |
| `VoiceStore` | 声: 参照音声 (WAV)、声の説明文、話し方の説明文の既定、名前と設定、潜在表現のキャッシュ |
| `GlobalSettings` | 使うモデル、既定の声、バックエンド、スレッド数など (`settings.json`) |

```rust
let core = ServerCore::new(ServerCoreOptions { data_dir })?;
let model = core.models().import(model_path, None, "PDD 2 step")?;   // 同じファイルシステムならハードリンク
core.models().set_codec(codec_path)?;
let voice = core.voices().create("声 1")?;
core.voices().set_ref(&voice.id, &wav_bytes)?;
core.patch_settings(&json!({ "model_id": model.id, "voice_id": voice.id }))?;
core.start()?;                                                         // 読み込みは裏で進む (数秒)
let speech = core.speak(SpeakRequest { text: "こんにちは。".into(), ..Default::default() })?;
while let Some(event) = speech.recv() {
    match event {
        SpeechEvent::Audio(block) => play(&block),                     // 48 kHz モノラル float32
        SpeechEvent::Done(stats) => break,
        _ => {}
    }
}
```

## データディレクトリ

```text
settings.json
models/<id>/model.safetensors, tokenizer/, meta.json
codec/fast-decoder.pth    高速デコーダつきの codec (24 kHz。既定)
codec/weights.pth
voices/<id>/meta.json, ref.wav, latent-<版>.bin
```

## 動き

- **発話**: `speak` は待ち行列に入れてすぐ戻る。合成スレッドが文章をセグメント (文の切れ目、既定で 60 文字まで) に分け、
  1 つずつ合成してブロック単位で流す。エンジンが読み込み中でも受け付ける。
- **声**: 最初に使うときにエンジンの上へ読み込む。潜在表現のキャッシュがあればそこから (約 60 ms)、無ければ参照音声から
  作って (約 1.2 秒) キャッシュに書く。参照音声を差し替えると作り直す。説明文は文章のまま保管し、エンコード結果は
  エンジンがメモリ上に持つ。
- **声を決めるもの**: 発話で指定した説明文 > 声の参照音声 > 声の説明文 (`prefer_caption` で後ろ 2 つを入れ替え)。
  モデルが受け付けない条件 (MeanFlow の説明文など) は使わず、`SpeechStats::ignored` に載せる。
- **打ち切り**: `cancel(id)` / `cancel_all()`。合成中のものはエンジンの次の確認点で止まる。`Speech` を手放しても止まる。
- **設定の変更**: モデルやスレッド数などエンジンの構成に関わる項目は、`start()` で作り直すと反映される。

## 入っていないもの

音声デバイスでの再生、発話の履歴、モデルのダウンロード、声のアイコン、文をまたぐタグ (`<whisper>…</whisper>`) の扱い。

## テスト

```sh
IRN_TEST_MODEL=<model.safetensors> IRN_TEST_CODEC=<weights.pth> [IRN_TEST_REF=<wav>] cargo test --release
```

環境変数が無ければ、エンジンを使うテストはスキップされる。
