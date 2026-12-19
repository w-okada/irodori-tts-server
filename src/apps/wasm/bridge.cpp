// One engine per dedicated Web Worker. Terminating the worker frees the module and its pthreads.
#include <emscripten.h>
#include "irn/tts/engine.hpp"

namespace {
using namespace irn::tts;
std::unique_ptr<Engine> engine;
std::unique_ptr<Voice> voice;
std::string error;

template <typename F>
int checked(F f) {
  try {
    return f();
  } catch (const std::exception& e) {
    error = e.what();
    return -1;
  }
}
}  // namespace

extern "C" {
EMSCRIPTEN_KEEPALIVE const char* last_error() { return error.c_str(); }

EMSCRIPTEN_KEEPALIVE int init_model(const uint8_t* data, size_t bytes, int threads) {
  return checked([&] {
    FileMap::model = data;
    FileMap::model_bytes = bytes;
    EngineConfig config;
    config.model_path = "/model.irn";
    config.tokenizer_dir = "/";
    config.codec_path = "/weights.pth";
    config.max_seconds = 20;
    config.max_context_tokens = 512;
    config.threads = threads;
    config.cache_size = 4;
    engine = std::make_unique<Engine>(config);
    return engine->sample_rate;
  });
}

EMSCRIPTEN_KEEPALIVE int set_voice(const float* pcm, int n, int rate) {
  return checked([&] {
    voice = engine->voice_from_pcm(pcm, n, rate, 1);
    return 0;
  });
}

EMSCRIPTEN_KEEPALIVE int begin_speech(const char* text, const char* caption, const char* style,
                                     unsigned seed, int use_voice) {
  return checked([&] {
    Request req;
    req.text = text;
    req.seed = seed;
    req.style_caption = style;
    if (use_voice) {
      if (!voice) throw std::runtime_error("missing reference");
      req.voice = voice.get();
    } else {
      req.voice_caption = caption;
    }
    return int(engine->begin(req).total_samples);
  });
}

EMSCRIPTEN_KEEPALIVE int read_audio(float* output, int capacity) {
  return checked([&] {
    bool done = false;
    return engine->read(output, capacity, done);
  });
}
}
