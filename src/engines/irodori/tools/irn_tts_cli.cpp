// irodori: text -> WAV through the core API (include/irn/irn_tts.h).  A usage example as much as a tool:
// only irn_tts.h is used, so this is what a caller of the library looks like.
//
//   irn_tts_cli --model model.safetensors --codec weights.pth --text "こんにちは。" --out out.wav
//               [--tokenizer DIR] [--ref voice.wav | --voice-in voice.bin] [--voice-out voice.bin]
//               [--voice-caption TEXT] [--style-caption TEXT] [--seed N] [--seconds S] [--duration-scale X]
//               [--max-seconds S] [--no-trim] [--threads N] [--predict] [--probe]
//               [--backend cpu|cuda|dx|metal] [--gpu-device N] [--backend-dir DIR]
//   --text-file  the text from a UTF-8 file instead of --text
//
//   --ref        reference audio: WAV, PCM 8 / 16 / 24 / 32 bit or float 32 bit, any rate and channel count
//   --voice-out  saves the voice made from --ref (irn_voice_save); --voice-in loads one (irn_voice_load)
//   --predict    prints the predicted length and stops;  --probe prints what the model file is and stops
// The output is 48 kHz mono 16 bit PCM, written block by block as the engine delivers it.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "irn/irn_tts.h"

namespace {

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] void die(const std::string& what) {
  std::fprintf(stderr, "irn_tts_cli: %s\n", what.c_str());
  std::exit(1);
}
void check(int rc, const char* what) {
  if (rc != IRN_TTS_OK) die(std::string(what) + ": " + irn_tts_last_error(nullptr) + " (code " + std::to_string(rc) + ")");
}

std::vector<uint8_t> read_file(const std::string& path) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) die("cannot open " + path);
  std::vector<uint8_t> data;
  uint8_t buf[1 << 16];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) data.insert(data.end(), buf, buf + n);
  std::fclose(fp);
  return data;
}

uint32_t le32(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }
uint16_t le16(const uint8_t* p) { return uint16_t(p[0] | p[1] << 8); }

// Minimal WAV reader: interleaved float32 samples.
std::vector<float> read_wav(const std::string& path, int& rate, int& channels) {
  const std::vector<uint8_t> d = read_file(path);
  if (d.size() < 12 || std::memcmp(d.data(), "RIFF", 4) != 0 || std::memcmp(d.data() + 8, "WAVE", 4) != 0)
    die(path + " is not a WAV file");
  int format = 0, bits = 0;
  rate = channels = 0;
  for (size_t at = 12; at + 8 <= d.size();) {
    const uint32_t size = le32(d.data() + at + 4);
    const uint8_t* body = d.data() + at + 8;
    const size_t room = d.size() - at - 8, len = size < room ? size : room;
    if (std::memcmp(d.data() + at, "fmt ", 4) == 0 && len >= 16) {
      format = le16(body);
      channels = le16(body + 2);
      rate = int(le32(body + 4));
      bits = le16(body + 14);
      if (format == 0xFFFE && len >= 26) format = le16(body + 24);  // WAVE_FORMAT_EXTENSIBLE: the sub-format
    } else if (std::memcmp(d.data() + at, "data", 4) == 0) {
      if (!channels || !rate || !bits) die(path + ": the data chunk comes before the format chunk");
      const size_t width = size_t(bits) / 8, count = len / width;
      std::vector<float> out(count);
      for (size_t i = 0; i < count; ++i) {
        const uint8_t* p = body + i * width;
        if (format == 3 && bits == 32) {
          std::memcpy(&out[i], p, 4);
        } else if (format == 1 && bits == 8) {
          out[i] = (float(p[0]) - 128.0f) / 128.0f;
        } else if (format == 1 && bits == 16) {
          out[i] = float(int16_t(le16(p))) / 32768.0f;
        } else if (format == 1 && bits == 24) {
          out[i] = float(int32_t(uint32_t(p[0]) << 8 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 24) >> 8) / 8388608.0f;
        } else if (format == 1 && bits == 32) {
          out[i] = float(double(int32_t(le32(p))) / 2147483648.0);
        } else {
          die(path + ": unsupported WAV sample format");
        }
      }
      return out;
    }
    at += 8 + size_t(size) + (size & 1);
  }
  die(path + ": no data chunk");
}

// 16 bit mono WAV whose header is completed when the file is closed.
struct WavWriter {
  FILE* fp = nullptr;
  uint32_t samples = 0;
  int rate = 0;
  WavWriter(const std::string& path, int sample_rate) : rate(sample_rate) {
    fp = std::fopen(path.c_str(), "wb");
    if (!fp) die("cannot write " + path);
    header();
  }
  void put32(uint32_t v) {
    const uint8_t b[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
    std::fwrite(b, 1, 4, fp);
  }
  void put16(uint16_t v) {
    const uint8_t b[2] = {uint8_t(v), uint8_t(v >> 8)};
    std::fwrite(b, 1, 2, fp);
  }
  void header() {
    std::fwrite("RIFF", 1, 4, fp);
    put32(36 + samples * 2);
    std::fwrite("WAVEfmt ", 1, 8, fp);
    put32(16);
    put16(1);
    put16(1);
    put32(uint32_t(rate));
    put32(uint32_t(rate) * 2);
    put16(2);
    put16(16);
    std::fwrite("data", 1, 4, fp);
    put32(samples * 2);
  }
  void write(const float* x, int n) {
    for (int i = 0; i < n; ++i) {
      float v = x[i] * 32767.0f;
      v = v > 32767.0f ? 32767.0f : v < -32768.0f ? -32768.0f : v;
      put16(uint16_t(int16_t(std::lrint(v))));
    }
    samples += uint32_t(n);
  }
  ~WavWriter() {
    std::fseek(fp, 0, SEEK_SET);
    header();
    std::fclose(fp);
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::string model, codec, tokenizer, text, out_path, ref, voice_in, voice_out, voice_caption, style_caption;
  uint64_t seed = 0;
  float seconds = 0, duration_scale = 1, max_seconds = 0;
  int threads = 0, gpu_device = -1;
  std::string backend_name = "cpu";
  bool trim = true, predict = false, probe = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) die("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model") model = value();
    else if (a == "--codec") codec = value();
    else if (a == "--tokenizer") tokenizer = value();
    else if (a == "--text") text = value();
    else if (a == "--text-file") {  // UTF-8; for shells that do not pass UTF-8 arguments (Windows)
      const std::vector<uint8_t> d = read_file(value());
      text.assign(d.begin(), d.end());
      while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
    }
    else if (a == "--out") out_path = value();
    else if (a == "--ref") ref = value();
    else if (a == "--voice-in") voice_in = value();
    else if (a == "--voice-out") voice_out = value();
    else if (a == "--voice-caption") voice_caption = value();
    else if (a == "--style-caption") style_caption = value();
    else if (a == "--seed") seed = std::strtoull(value().c_str(), nullptr, 10);
    else if (a == "--seconds") seconds = float(std::atof(value().c_str()));
    else if (a == "--duration-scale") duration_scale = float(std::atof(value().c_str()));
    else if (a == "--max-seconds") max_seconds = float(std::atof(value().c_str()));
    else if (a == "--threads") threads = std::atoi(value().c_str());
    else if (a == "--backend") backend_name = value();
    else if (a == "--gpu-device") gpu_device = std::atoi(value().c_str());
    else if (a == "--backend-dir") irn_set_backend_dir(value().c_str());
    else if (a == "--no-trim") trim = false;
    else if (a == "--predict") predict = true;
    else if (a == "--probe") probe = true;
    else die("unknown option " + a);
  }
  if (model.empty()) die("--model is required (see the head of tools/irn_tts_cli.cpp)");

  if (probe) {
    irn_model_info mi;
    check(irn_probe_model(model.c_str(), &mi), "irn_probe_model");
    static const char* kinds[] = {"?", "pdd", "meanflow", "teacher"};
    std::printf("kind=%s supported=%d steps=%d speaker=%d voice_caption=%d style_caption=%d duration=%d "
                "max_text_tokens=%d max_ref_seconds=%g\n",
                kinds[mi.kind >= 0 && mi.kind <= 3 ? mi.kind : 0], mi.supported, mi.steps, mi.has_speaker,
                mi.has_voice_caption, mi.has_style_caption, mi.has_duration, mi.max_text_tokens, double(mi.max_ref_seconds));
    for (int b = 0; b < IRN_BACKEND_COUNT; ++b) {
      char reason[160];
      const int ok = irn_backend_status(b, reason, sizeof(reason));
      std::printf("backend %s: %s%s%s\n", irn_backend_name(b), ok == 1 ? "available" : "not available", ok == 1 ? "" : " - ",
                  ok == 1 ? "" : reason);
    }
    return 0;
  }
  if (codec.empty() || text.empty()) die("--codec and --text are required");
  if (!predict && out_path.empty()) die("--out is required");

  // 1. the engine
  irn_tts_config cfg;
  irn_tts_config_init(&cfg);
  cfg.model_path = model.c_str();
  cfg.codec_path = codec.c_str();
  cfg.tokenizer_dir = tokenizer.empty() ? nullptr : tokenizer.c_str();
  cfg.threads = threads;
  cfg.gpu_device = gpu_device;
  cfg.backend = -1;
  for (int b = 0; b < IRN_BACKEND_COUNT; ++b)
    if (backend_name == irn_backend_name(b)) cfg.backend = b;
  if (cfg.backend < 0) {
    std::fprintf(stderr, "unknown backend: %s\n", backend_name.c_str());
    return 2;
  }
  irn_tts* tts = nullptr;
  check(irn_tts_create(&cfg, &tts), "irn_tts_create");
  irn_tts_info info;
  check(irn_tts_get_info(tts, &info), "irn_tts_get_info");
  std::fprintf(stderr, "engine: abi %d, %s, %d steps, %d Hz, %d threads, loaded in %.0f ms\n", irn_abi_version(),
               irn_backend_name(info.backend), info.steps, info.sample_rate, info.threads, info.load_ms);

  // 2. the voice (optional)
  irn_voice* voice = nullptr;
  if (!ref.empty()) {
    int rate = 0, channels = 0;
    const std::vector<float> pcm = read_wav(ref, rate, channels);
    check(irn_voice_from_pcm(tts, pcm.data(), int64_t(pcm.size() / size_t(channels)), rate, channels, &voice),
          "irn_voice_from_pcm");
  } else if (!voice_in.empty()) {
    const std::vector<uint8_t> blob = read_file(voice_in);
    check(irn_voice_load(tts, blob.data(), blob.size(), &voice), "irn_voice_load");
  }
  if (voice) {
    irn_voice_info vi;
    check(irn_voice_get_info(voice, &vi), "irn_voice_get_info");
    std::fprintf(stderr, "voice: %.2f s, %d tokens, audio -> latent %.0f ms, latent -> condition %.0f ms\n",
                 double(vi.seconds), vi.tokens, vi.encode_ms, vi.speaker_ms);
    if (!voice_out.empty()) {
      size_t size = 0;
      check(irn_voice_save(voice, nullptr, 0, &size), "irn_voice_save");
      std::vector<uint8_t> blob(size);
      check(irn_voice_save(voice, blob.data(), blob.size(), &size), "irn_voice_save");
      FILE* fp = std::fopen(voice_out.c_str(), "wb");
      if (!fp || std::fwrite(blob.data(), 1, blob.size(), fp) != blob.size()) die("cannot write " + voice_out);
      std::fclose(fp);
    }
  }

  // 3. the request
  irn_request req;
  irn_request_init(&req);
  req.text = text.c_str();
  req.voice = voice;
  req.voice_caption = voice_caption.empty() ? nullptr : voice_caption.c_str();
  req.style_caption = style_caption.empty() ? nullptr : style_caption.c_str();
  req.seed = seed;
  req.seconds = seconds;
  req.duration_scale = duration_scale;
  req.max_seconds = max_seconds;
  req.trim_tail = trim ? 1 : 0;

  if (predict) {
    float sec = 0;
    check(irn_tts_predict(tts, &req, &sec), "irn_tts_predict");
    std::printf("%.3f\n", double(sec));
  } else {
    // 4. begin (everything up to the sampling), then read the audio block by block
    const double t0 = now_ms();
    irn_job_info job;
    check(irn_tts_begin(tts, &req, &job), "irn_tts_begin");
    WavWriter wav(out_path, job.sample_rate);
    std::vector<float> buf(size_t(info.max_block_samples));
    double first_ms = 0;
    for (int done = 0; !done;) {
      int n = 0;
      check(irn_tts_read(tts, buf.data(), int32_t(buf.size()), &n, &done), "irn_tts_read");
      if (first_ms == 0) first_ms = now_ms() - t0;
      wav.write(buf.data(), n);  // a player would hand the block to the audio device here
    }
    const double total_ms = now_ms() - t0;
    irn_times tm;
    check(irn_tts_get_times(tts, &tm), "irn_tts_get_times");
    std::fprintf(stderr,
                 "audio: %.2f s (%lld samples, %d tokens%s)\n"
                 "time : first block after %.0f ms, all after %.0f ms (text %.0f, captions %.0f, duration %.0f, "
                 "context %.0f, sampling %.0f, decoding %.0f in %d blocks)\n",
                 double(job.seconds), static_cast<long long>(job.total_samples), job.text_tokens,
                 job.trimmed ? ", tail trimmed" : "", first_ms, total_ms, tm.text_ms, tm.conditions_ms, tm.duration_ms,
                 tm.context_ms, tm.sample_ms, tm.decode_ms, tm.blocks);
  }
  irn_voice_destroy(voice);
  irn_tts_destroy(tts);
  return 0;
}
