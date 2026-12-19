# irodori エンジン

Irodori-TTS v5-Small の推論を、C++20 だけで書いたエンジン。外部の推論ライブラリを使わず、重みのファイル
(`model.safetensors`、codec の `weights.pth`、`tokenizer.json`) を直接読む。計算は fp32 のままで、量子化も fp16 も使わない。

「本文 → 音声」の全部がこの中にある: 正規化、トークナイザ、本文と説明文のエンコード (ModernBERT)、長さ予測、
サンプリング (DiT)、復号、参照音声の前処理とエンコード。出力はモノラルの float32。

復号は、渡した codec のファイルで決まる:

- [Semantic-DACVAE-Japanese-32dim-Fast-Decoder](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder): 高速デコーダ (`include/irn/lfm.hpp`)。出力は 24 kHz。どのバックエンドでも CPU で復号する。
- [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim): 元の DACVAE のデコーダ (`include/irn/dacvae.hpp` と GPU の実装)。出力は 48 kHz。

エンコーダは同じなので、`irn_voice` はどちらの codec でも使える。出力の周波数は `irn_tts_get_info` の `sample_rate` でわかる。

| バックエンド | OS | 実装 |
|---|---|---|
| `cpu` | Linux / Windows (x86-64、AVX2 + FMA + F16C)、macOS (Apple シリコン、NEON + Accelerate) | `include/irn/*.hpp`、`include/irn/tts/` |
| `cuda` | Linux | cuBLAS + 自前の CUDA カーネル (`include/irn/cuda/`、`src/cuda/`) |
| `dx` | Windows | Direct3D 12 のコンピュートシェーダー (`include/irn/dx/`)。GPU のメーカーを問わない |
| `metal` | macOS | Metal のコンピュートシェーダー (`include/irn/metal/`) |

## 構成

| 場所 | 内容 |
|---|---|
| `include/irn/irn_tts.h` | C API (本文 → 音声)。アプリが使うのはこれだけ |
| `include/irn/irn.h` | 部品ごとの C API (復号、DiT、ModernBERT、線形層) |
| `include/irn/tts/` | 全体の流れ: 正規化、トークナイザ、条件のエンコード、長さ予測、参照音声、バックエンドの切り口 |
| `include/irn/{dacvae,lfm,dit,bert,conv,core,simd,accel,pth}.hpp` | CPU の実装 (ヘッダだけ) |
| `include/irn/{cuda,dx,metal}/` | GPU の実装 |
| `src/` | C API の実装と、CUDA のカーネル |
| `tools/build_{cuda,dx,metal}.sh` | GPU バックエンドのライブラリを作る |
| `tools/irn_tts_cli.cpp` | コマンドラインの例 (本文 → WAV) |
| `tools/gen_nfkc_table.py` | 正規化の表 (`tts/nfkc_data.hpp`、Unicode 15.0) を作る |

## ビルド

```sh
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=clang++ && cmake --build build   # libirn と irn_tts_cli
```

Rust から使うときは CMake は要らない ([`../../crates/irn`](../../crates/irn) の `build.rs` がエンジンをコンパイルして静的にリンクする)。

GPU バックエンドは別のライブラリで、`libirn` が初めて使うときに読み込む。`libirn` 自体は GPU のランタイムにリンクしないので、
ライブラリが無い機械でも CPU はそのまま動く。

| バックエンド | ライブラリ | ビルド | 要るもの |
|---|---|---|---|
| `cuda` | `libirn_cuda.so` | `tools/build_cuda.sh` → `build-cuda/` | ビルド: nvcc と cuBLAS (`CUDA_PATH`、`CUBLAS_ROOT`)。実行: NVIDIA のドライバ、CUDA 12 のランタイム、cuBLAS |
| `dx` | `irn_dx.dll` | `tools/build_dx.sh` → `build-dx/` (Linux から MinGW-w64 でクロスビルド) | Direct3D 12 の GPU |
| `metal` | `libirn_metal.dylib` | `tools/build_metal.sh` → `build-macos/` (Mac 上で) | Apple シリコン |

探す順: `irn_set_backend_dir` で指定したフォルダ → 環境変数 `IRN_BACKEND_DIR` → 実行ファイルと同じフォルダ →
OS のライブラリ検索パス。

## C API (`include/irn/irn_tts.h`)

1 エンジンは一度に 1 発話。文の分割、待ち行列、再生、ファイル形式は持たない (参照音声は PCM で渡す)。

```c
irn_tts_config cfg;  irn_tts_config_init(&cfg);
cfg.model_path = "<...>/model.safetensors";   /* tokenizer/ は同じ場所から読む (tokenizer_dir で変えられる) */
cfg.codec_path = "<...>/weights.pth";
cfg.backend = IRN_BACKEND_CPU;                /* IRN_BACKEND_CUDA / _DX / _METAL */
irn_tts* tts;
if (irn_tts_create(&cfg, &tts) != IRN_TTS_OK) { puts(irn_tts_last_error(NULL)); return 1; }

irn_voice* voice = NULL;                       /* 参照音声 (省略可)。pcm は任意のサンプリング周波数 */
irn_voice_from_pcm(tts, pcm, n_frames, 24000, 1, &voice);

irn_request req;  irn_request_init(&req);
req.text = "今日はとても良い天気ですね。";
req.voice = voice;
req.seed = 7;
irn_job_info job;
irn_tts_begin(tts, &req, &job);                /* サンプリングまで。job.total_samples が決まる */
float buf[48000];
for (int done = 0; !done;) {
  int32_t n;
  if (irn_tts_read(tts, buf, 48000, &n, &done) != IRN_TTS_OK) break;   /* 次のブロックを復号 */
  play(buf, n);
}
irn_voice_destroy(voice);
irn_tts_destroy(tts);
```

- 戻り値は 0 が成功、負がエラー (`IRN_TTS_ERR_*`)。理由は `irn_tts_last_error` (スレッドごと)。
- 条件は本文、参照音声 (`irn_voice`)、声の説明文、話し方の説明文。説明文があれば参照音声は使わない。
  MeanFlow のモデルは説明文に対応しない (`IRN_TTS_ERR_UNSUPPORTED`)。
- 対応するモデルは蒸留版 (PDD 2 step / 4 step、MeanFlow 4 step)。`irn_probe_model` で、種類と使える条件がわかる。
- `irn_voice` は保存できる (`irn_voice_save` / `irn_voice_load`)。codec の重みや前処理の設定が合わなければ
  `irn_voice_load` が `IRN_TTS_ERR_VOICE` を返すので、音声から作り直す。
- `irn_tts_cancel` は別スレッドから呼べる。サンプリングと、復号の 1 ブロックの終わりで止まる。
- `irn_backend_status` は、その OS 向けか、ライブラリが読み込めるかを見る (GPU には触らない)。
  GPU が使えないなどの失敗は `irn_tts_create` がエラーで返す。
- GPU でも同じ seed なら音声の長さは CPU と一致する。波形はビット一致ではない (計算の順序が違うため)。
- `gpu_device`: dx はアダプタの番号 (負 = 性能の高い GPU)。cuda は見えている最初の GPU (`CUDA_VISIBLE_DEVICES` で選ぶ)。

コマンドラインの例:

```sh
build/irn_tts_cli --model <model.safetensors> --codec <weights.pth> --ref <wav> \
    --text "今日はとても良い天気ですね。" --seed 7 --out out.wav
build/irn_tts_cli --model <model.safetensors> --codec <weights.pth> --text "こんにちは。" --out out.wav \
    --backend cuda --backend-dir build-cuda
build/irn_tts_cli --model <model.safetensors> --probe    # モデルの種類と、使えるバックエンド
```

Windows では日本語の引数が UTF-8 で渡らないので、`--text-file <UTF-8 のファイル>` を使う。

## 無いもの

- 蒸留前のモデル (guidance つきのサンプリング)、直前の音声からの続き (continuation)。
- 透かし。
- 複数の GPU の使い分け。
