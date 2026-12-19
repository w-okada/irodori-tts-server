# Irodori TTS Server

English | [日本語](README.ja.md)

A desktop application that runs the Japanese text-to-speech model [Irodori-TTS v5-Small](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step) on your own PC. No Python and no PyTorch: the inference engine is written from scratch in C++, so you download, unpack and run.

- **Speech**: type text, get audio (24 kHz; a high-quality 48 kHz decoder can be selected). Playback starts while the rest is still being generated.
- **Voices**: clone a voice from a few seconds of reference audio, or describe one in words ("a calm female voice"). The speaking style ("slowly, gently") can be described too.
- **GPU**: Direct3D 12 on Windows (any vendor), Metal on macOS, NVIDIA CUDA on Linux. Without a GPU it still runs more than 10 times faster than real time on the CPU.
- **API**: REST and WebSocket, plus `POST /v1/audio/speech` in the shape of OpenAI's Speech API.
- **No quantization**: the desktop builds compute in fp32.

## Download

Get the archive for your OS from [Releases](../../releases) and unpack it.

| OS | File | Requirements |
|---|---|---|
| Windows | `irodori-<version>-windows-x86_64.zip` | Windows 10 / 11 (x64, AVX2). WebView2 runtime (part of Windows 11) |
| macOS | `irodori-<version>-macos-arm64.zip` | Apple silicon, macOS 14 or later |
| Linux | `irodori-<version>-linux-x86_64.tar.gz` | x86-64 (AVX2), glibc 2.39 or later (Ubuntu 24.04). The window needs WebKitGTK 4.1 (`libwebkit2gtk-4.1-0`) |

8 GB of memory or more is recommended. The models are not included: the first start downloads about 5 GB from Hugging Face.

The application is not code-signed.

- **Windows**: if SmartScreen warns, choose "More info" → "Run anyway".
- **macOS**: the first time, right-click `irodori-tts-server.app` and choose "Open". If macOS still refuses, run `xattr -dr com.apple.quarantine irodori-tts-server.app` in a terminal.

## Usage

### With a window

| OS | Start |
|---|---|
| Windows | double-click `irodori-app.exe` |
| macOS | double-click `irodori-tts-server.app` |
| Linux | `./irodori-app` |

1. On the first start, wait for the model download to finish.
2. Create a voice with "Add voice", from reference audio or from a description.
3. Type text and press "Speak".

Closing the window stops the server too.

### Server only

To use it from a browser or through the API, start the server alone.

```sh
irodori-server            # macOS: irodori-tts-server.app/Contents/MacOS/irodori-server --port 18889
```

Open the address printed at startup (by default `http://127.0.0.1:18889/`) in a browser to get the same screen as the window. If port 18889 is in use, the server takes the next free port.

To reach it from another PC, add `--host 0.0.0.0 --token <string>`. The connection is not encrypted, so use it only on a LAN you trust.

### Through the API

The endpoint has the shape of OpenAI's Speech API. `voice` is the ID of a voice you created on the screen.

```sh
curl http://127.0.0.1:18889/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "irodori", "input": "今日はとても良い天気ですね。", "voice": "<voice ID>", "response_format": "wav"}' \
  -o speech.wav
```

"Show script" in the player prints a Python / TypeScript / curl script that reproduces the last utterance. The whole API is described in [`src/apps/irodori-server/docs/api.md`](src/apps/irodori-server/docs/api.md) (in Japanese).

### GPU

Choose the backend in "Advanced settings".

| OS | Backend | Needs |
|---|---|---|
| Windows | Direct3D 12 | a GPU that supports Direct3D 12 |
| macOS | Metal | nothing else |
| Linux | NVIDIA CUDA | the NVIDIA driver. If CUDA 12 is not installed, the same dialog can download NVIDIA's libraries (about 0.6 GB) |

## Speed

Time to synthesize about 5.6 seconds of audio (PDD 2 step, a voice with reference audio). "First audio" is from receiving the text until the first audio is ready; "total" is until the last sample.

| Machine | Backend | Fast: first audio | Fast: total | High quality: first audio | High quality: total |
|---|---|---|---|---|---|
| Linux, Core i9-14900KF | CPU | 178 ms | 188 ms | 264 ms | 786 ms |
| Linux, GeForce RTX 4090 | CUDA | 16 ms | 27 ms | 16 ms | 40 ms |
| Windows 11, Ryzen 9 7900X | CPU | 220 ms | 234 ms | 320 ms | 897 ms |
| Windows 11, Radeon RX 7900 XTX | Direct3D 12 | 28 ms | 43 ms | 26 ms | 65 ms |
| macOS, M1 | CPU | 362 ms | 392 ms | 396 ms | 1,239 ms |
| macOS, M1 | Metal | 224 ms | 261 ms | 284 ms | 1,122 ms |

- "Fast" is the default fast decoder (24 kHz); "high quality" is the high-quality decoder (48 kHz). Medians measured with the released server, receiving the audio as it is made (as the app plays it) and sending a different sentence each time. The CPU rows use 8 threads. The first use of a voice adds 0.1 to 1.3 seconds for processing its reference audio.
- The default fast decoder is [Semantic-DACVAE-Japanese-32dim-Fast-Decoder](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder). Its output is 24 kHz and has nothing above 12 kHz. The high-quality decoder writes 48 kHz; download it from "Advanced settings" (about 0.4 GB) and switch there. Voices work with either.
- The fast decoder runs on the CPU with every backend. The GPU does the text encoding and the sampling.
- With the same seed, the GPU backends produce audio of the same length as the CPU.
- Only the machines above have been tested. Direct3D 12 on NVIDIA / Intel GPUs and Macs other than the M1 are untested.

## Models and responsible use

| Model | Source | License |
|---|---|---|
| Irodori-TTS v5-Small PDD 2 step / 4 step | [dena-ai](https://huggingface.co/dena-ai) | MIT |
| Irodori-TTS v5-Small MeanFlow 4 step | [Aratako](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) | MIT |
| Semantic-DACVAE-Japanese-32dim-Fast-Decoder (codec, default) | [Aratako](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder) | MIT |
| Semantic-DACVAE-Japanese-32dim (codec, high quality, optional) | [Aratako](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) | MIT |

The model cards restrict how the models may be used. **Do not clone a voice without the speaker's consent, impersonate anyone, or generate audio meant to mislead.** Use reference audio only with the speaker's permission. This application does not watermark the audio it generates.

## In the browser (experimental)

[`src/apps/wasm`](src/apps/wasm) builds the same engine to WebAssembly and synthesizes entirely inside the browser. To fit the 4 GB limit of wasm32, this build alone quantizes the large weights to INT8. In Chrome with 8 threads on a Core i9-14900KF, 3.4 seconds of audio took 1.6 seconds. It is not part of the release archives.

## Building from source

| Folder | Contents |
|---|---|
| `src/engines/irodori/` | the inference engine (C++20, mostly headers). The C API is `include/irn/irn_tts.h` |
| `src/crates/irn/` | Rust wrapper of the engine |
| `src/apps/server-core/` | model and voice stores, settings, the speech queue |
| `src/apps/irodori-server/` | the REST + WebSocket server |
| `src/apps/gui/` | the screen (React) and the window (Tauri, `src-tauri/`) |
| `src/apps/wasm/` | the browser experiment |

You need Rust, clang++ (C++20), Node.js and pnpm.

```sh
cd src/apps/gui && pnpm install && pnpm build          # the screen
cd ../irodori-server && cargo build --release           # the server (builds the engine too)
cd ../gui/src-tauri && cargo build --release            # the window
```

For the GPU backends see [`src/engines/irodori/README.md`](src/engines/irodori/README.md) (in Japanese). The release archives are made by the scripts in [`src/package/`](src/package); GitHub Actions runs the same scripts.

## License

This application is under the [MIT License](LICENSE). The bundled software and its license texts are listed in the application ("License information") and in `THIRD-PARTY-LICENSES.txt` in the archives.

## Acknowledgments

- [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) by Aratako: the models and the original implementation
- [DACVAE](https://github.com/facebookresearch/dacvae) and [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec): the codec
- [Hugging Face Transformers](https://github.com/huggingface/transformers): the structure of the fast decoder (Liquid Codec / LFM layers)
