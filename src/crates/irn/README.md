# irn (Rust ラッパー)

irodori エンジンのコア API (`src/engines/irodori/include/irn/irn_tts.h`) の安全なラッパー。文章 → 48 kHz モノラル float32。
範囲は合成だけで、発話の待ち行列・文の分割・再生・音声ファイルの読み書き・モデルや声の管理は上の層 (server-core) の仕事。

```rust
use irn::{Config, Engine, Request};

let mut engine = Engine::new(&Config {
    model: "model.safetensors".into(),   // 隣に tokenizer/ があること
    codec: "weights.pth".into(),
    ..Config::default()
})?;
let voice = engine.voice_from_pcm(&pcm, 24000, 1)?;        // 参照音声 → 声 (何度でも使える)
let job = engine.begin(&Request { text: "こんにちは。", voice: Some(&voice), seed: 7, ..Request::default() })?;
let mut block = vec![0.0f32; engine.info().max_block_samples];
loop {
    let (n, done) = engine.read(&mut block)?;               // ブロックごとに受け取る
    play(&block[..n]);
    if done { break; }
}
```

- `Engine::synthesize`: `begin` + `read` をまとめて `Vec<f32>` で返す。
- `Engine::predict`: 合成せずに長さだけ求める。
- `Voice::save` / `Engine::load_voice`: 声の潜在表現を保存し、次回は音声からの作成を省く。合わなければ `Error::Voice`。
- `Engine::canceller()` → `Canceller::cancel()`: 別スレッドから発話を止める (止められた側は `Error::Cancelled`)。
- `irn::backends()`、`irn::probe_model()`: 使えるバックエンドと、モデルの種類・受け付ける条件。

バックエンドは CPU と、OS ごとの GPU (`Backend::Cuda` = Linux、`Backend::Dx` = Windows、`Backend::Metal` = macOS)。
GPU のものは別のライブラリ (`libirn_cuda.so` / `irn_dx.dll` / `libirn_metal.dylib`) で、初めて使うときに読み込む。
探す順は `irn::set_backend_dir` で指定したフォルダ → 環境変数 `IRN_BACKEND_DIR` → 実行ファイルと同じフォルダ → OS の検索パス。
どこにも無く、ビルドに使ったエンジンのソースが手元にあれば、そのビルドフォルダ (`build-cuda` / `build-dx` / `build-macos`) を使う
(開発時の便宜)。詳しくはエンジンの README の「GPU バックエンド」。

## ビルド

`cargo build` がエンジンの C++ (`src/irn_tts_c.cpp` とヘッダー) をその場でコンパイルして静的リンクする (CMake 不要、clang++ 推奨)。

| 環境変数 | 意味 |
|---|---|
| `IRN_ENGINE_DIR` | エンジンの場所 (既定: `../../engines/irodori`) |
| `IRN_LIB_DIR` | ビルド済みの `libirn.so` などがあるフォルダ。指定するとそれを動的リンクする |
| `CXX` | C++ コンパイラ |

## テストと使用例

```sh
IRN_TEST_MODEL=<model.safetensors> IRN_TEST_CODEC=<weights.pth> cargo test --release
cargo run --release --example tts -- --model <model.safetensors> --codec <weights.pth> \
    --ref <wav> --text "今日はとても良い天気ですね。" --out out.wav
```

モデルの環境変数が無ければ、エンジンを動かすテストはスキップされる。
