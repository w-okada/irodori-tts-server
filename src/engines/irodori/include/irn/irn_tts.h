/* irodori: THE CORE API of the text-to-speech engine ("API コア"): text in, 48 kHz mono float32 out.
 *
 * This is the layer the Rust wrapper, the server and every application sit on.  It is the synthesis engine and
 * nothing else: one utterance at a time, no queue, no sentence splitting, no playback, no resampling of the
 * output, no file formats (the reference audio is given as PCM).  It needs no Python: the tokenizer
 * (tokenizer.json), the text normalization, the condition encoders, the duration predictor, the sampler and the
 * codec are all inside the library.
 *
 *   irn_tts_create ─┬─ irn_voice_from_pcm / irn_voice_load ──▶ irn_voice   (reference audio as a condition; reusable)
 *                   └─ irn_tts_begin(request) ──▶ irn_tts_read ... irn_tts_read (done) ──▶ next irn_tts_begin
 *
 * The functions of irn.h (irn_dit_*, irn_bert_*, irn_linear_*, irn_decode, ...) are the parts this API is built
 * from; they are not needed by a user of this header.
 *
 * Conventions
 *   - Every function returns IRN_TTS_OK (0) or a negative IRN_TTS_ERR_* code; irn_tts_last_error() gives the
 *     text of the last failure on the calling thread.  No C++ exception crosses the boundary.
 *   - Structs that the caller fills start with struct_size and are prepared by their *_init function.
 *   - Strings are UTF-8, NUL-terminated, and only read during the call (the library keeps its own copies).
 *   - Threading: an engine does one thing at a time.  Calls on the same engine from several threads are
 *     serialized by the engine (they never run in parallel and never corrupt it), but an utterance is a
 *     begin / read sequence, so one thread at a time should drive it.  irn_tts_cancel is the only call meant
 *     to be made while another call on the same engine is running.  Different engines are independent.
 */
#ifndef IRN_TTS_H
#define IRN_TTS_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef IRN_API
#if defined(_WIN32)
#if defined(IRN_BUILD_DLL)
#define IRN_API __declspec(dllexport)
#else
#define IRN_API __declspec(dllimport)
#endif
#elif defined(__GNUC__)
#define IRN_API __attribute__((visibility("default")))
#else
#define IRN_API
#endif
#endif

/* ABI history
 * 1: first version of the core API (CPU backend). */
#define IRN_TTS_ABI_VERSION 1

enum {
  IRN_TTS_OK = 0,
  IRN_TTS_ERR_ARG = -1,         /* a bad argument: NULL, out of range, text that is empty or too long, ... */
  IRN_TTS_ERR_LOAD = -2,        /* a file is missing, unreadable or not what it should be */
  IRN_TTS_ERR_RUN = -3,         /* a failure while computing */
  IRN_TTS_ERR_UNSUPPORTED = -4, /* the backend cannot be used on this machine, the model kind is not supported
                                   (teacher), or the model does not take this condition (caption on MeanFlow) */
  IRN_TTS_ERR_BUFFER = -5,      /* the caller's buffer is too small (the needed size is reported) */
  IRN_TTS_ERR_CANCELLED = -6,   /* irn_tts_cancel stopped the call; the utterance is gone */
  IRN_TTS_ERR_STATE = -7,       /* irn_tts_read without an utterance in progress */
  IRN_TTS_ERR_VOICE = -8        /* irn_voice_load: the blob is damaged or was made with another codec /
                                   preprocessing; create the voice again from the audio */
};

enum { IRN_BACKEND_CPU = 0, IRN_BACKEND_CUDA = 1, IRN_BACKEND_DX = 2, IRN_BACKEND_METAL = 3, IRN_BACKEND_COUNT = 4 };
enum { IRN_MODEL_PDD = 1, IRN_MODEL_MEANFLOW = 2, IRN_MODEL_TEACHER = 3 };
enum { IRN_TEXT_BODY = 0, IRN_TEXT_VOICE_CAPTION = 1, IRN_TEXT_STYLE_CAPTION = 2 };

IRN_API int irn_abi_version(void);

/* Backends.  irn_backend_name: "cpu" / "cuda" / "dx" / "metal" (NULL for an unknown id).
 * irn_backend_status: 1 = usable in this build on this machine, 0 = not (the reason is written to `reason`,
 * which may be NULL), negative = error code.
 * The GPU backends live in libraries of their own, loaded when they are first asked for:
 *   cuda  (Linux)    libirn_cuda.so      needs the CUDA runtime, cuBLAS and an NVIDIA driver
 *   dx    (Windows)  irn_dx.dll          Direct3D 12, any GPU
 *   metal (macOS)    libirn_metal.dylib  Apple silicon
 * They are looked for in the directory given to irn_set_backend_dir, then in the environment variable
 * IRN_BACKEND_DIR, then next to the running executable, then on the loader's search path.  The status says
 * whether the library loads (and, for cuda, whether the driver is there); the GPU itself is first touched by
 * irn_tts_create, which reports what went wrong.  With a GPU backend the text encoders, the duration
 * predictor, the sampling and the decoder run on the GPU (fp32); the reference audio stays on the CPU.
 * irn_tts_config.gpu_device picks the adapter for dx; cuda uses the first visible device
 * (CUDA_VISIBLE_DEVICES) and metal the system's default device. */
IRN_API const char* irn_backend_name(int32_t backend);
IRN_API int irn_backend_status(int32_t backend, char* reason, size_t reason_size);
/* dir: UTF-8, NULL or "" = back to the default search.  Affects libraries that are not loaded yet. */
IRN_API int irn_set_backend_dir(const char* dir);

/* Reads what a checkpoint (model.safetensors) is from its header, without loading it. */
typedef struct irn_model_info {
  int32_t kind;      /* IRN_MODEL_PDD / IRN_MODEL_MEANFLOW / IRN_MODEL_TEACHER */
  int32_t supported; /* 1: irn_tts_create can run it.  0 for the teacher model (it needs guidance) */
  int32_t steps;     /* sampling steps: 2 or 4 for PDD, 4 for MeanFlow, 0 when not supported */
  int32_t latent_dim;
  int32_t has_speaker;       /* 1: takes a reference voice (irn_voice) */
  int32_t has_voice_caption; /* 1: takes a description of the voice (irn_request.voice_caption) */
  int32_t has_style_caption; /* 1: takes a description of the speaking style (irn_request.style_caption) */
  int32_t has_duration;      /* 1: predicts the length itself; 0: irn_request.seconds is required */
  int32_t max_text_tokens;   /* longest text in tokens, BOS included */
  int32_t max_caption_tokens;
  float max_ref_seconds;     /* reference audio beyond this is not used */
  int32_t reserved;
} irn_model_info;
IRN_API int irn_probe_model(const char* model_path, irn_model_info* info);

/* ------------------------------------------------------------------------------------------------ engine */
typedef struct irn_tts irn_tts;

typedef struct irn_tts_config {
  uint32_t struct_size;      /* = sizeof(irn_tts_config); set by irn_tts_config_init */
  const char* model_path;    /* Irodori-TTS checkpoint (model.safetensors): PDD 2 / 4 step or MeanFlow */
  const char* tokenizer_dir; /* directory with tokenizer.json and tokenizer_config.json;
                                NULL = "tokenizer" next to the model file */
  const char* codec_path;    /* DACVAE weights.pth (read directly; no code in the file is executed) */
  int32_t backend;           /* IRN_BACKEND_* (default CPU) */
  int32_t gpu_device;        /* GPU backends: device index, < 0 = default.  Ignored by the CPU backend */
  int32_t threads;           /* CPU threads including the caller; <= 0: min(8, hardware threads).
                                One thread per physical core is the usual best. */
  const int32_t* cpu_affinity; /* optional: logical CPU per thread.  cpu_affinity[0] is applied to the thread that
                                  calls irn_tts_create (and stays), the rest to the pool workers.  Ignored on macOS */
  int32_t n_cpu_affinity;
  int32_t spin_us;           /* idle workers busy-wait this long before they sleep; < 0: default (2000) */
  float max_seconds;         /* longest utterance; <= 0 or > 60: 60 (the model's limit).  Smaller = less memory */
  int32_t cache_size;        /* encoded texts and captions kept in memory (each); <= 0: 32 */
  int32_t short_frames;      /* utterances up to this many frames (25 / s) use a decoder tuned for very short
                                audio and arrive in one block; < 0: default (32); 0: off */
  int32_t max_context_tokens; /* most condition tokens of one utterance (text + voice + captions); <= 0: 1024.
                                 A reference of N seconds takes about 6.25 * N + 1 of them. */
} irn_tts_config;

typedef struct irn_tts_info {
  int32_t backend;
  int32_t model_kind;        /* IRN_MODEL_* */
  int32_t steps;
  int32_t sample_rate;       /* of the output: 48000 */
  int32_t hop;               /* samples per latent frame: 1920 */
  int32_t frames_per_second; /* 25 */
  int32_t latent_dim;
  int32_t max_frames;        /* longest utterance in frames */
  float max_seconds;         /* = max_frames / frames_per_second */
  int32_t threads;
  int32_t has_speaker, has_voice_caption, has_style_caption, has_duration; /* as in irn_model_info */
  int32_t max_text_tokens, max_caption_tokens, max_context_tokens;
  float max_ref_seconds;
  int32_t max_block_samples; /* the most one irn_tts_read returns; a buffer of this size never splits a block */
  int32_t reserved;
  uint64_t codec_id;         /* identifies the codec's encoder weights (stored in saved voices) */
  double load_ms;            /* time spent in irn_tts_create */
} irn_tts_info;

IRN_API void irn_tts_config_init(irn_tts_config* config);
/* On failure *out is NULL.  Takes a few seconds (it reads and repacks about 4.7 GB of weights) and about 5 GB of
 * memory.  The file paths are opened during the call only, except the model file, which stays mapped. */
IRN_API int irn_tts_create(const irn_tts_config* config, irn_tts** out);
/* Not while another call on the engine is running.  Voices made by the engine stay valid as objects (they can
 * be saved and destroyed) but can no longer be used in a request. */
IRN_API void irn_tts_destroy(irn_tts* tts);
IRN_API int irn_tts_get_info(const irn_tts* tts, irn_tts_info* info);

/* ------------------------------------------------------------------------------------------------- voices
 * A voice is the condition made from a reference audio.  It has two parts: the codec latent of the audio
 * (depends on the codec only) and the speaker condition computed from it by the engine's model.  Create it
 * once and use it in any number of requests of the engine it was made with. */
typedef struct irn_voice irn_voice;

/* pcm: n sample frames of `channels` interleaved float32 samples in [-1, 1] at sample_rate (any rate from 1000 Hz;
 * it is resampled inside).  Audio beyond max_ref_seconds is ignored.  The first call also loads the codec's
 * encoder and the speaker encoder (a fraction of a second, about 0.5 GB). */
IRN_API int irn_voice_from_pcm(irn_tts* tts, const float* pcm, int64_t n, int32_t sample_rate, int32_t channels,
                               irn_voice** out);
/* Serializes the codec latent (not the model-dependent part), preceded by a header with the format version,
 * the id of the codec weights and the preprocessing settings.  *size always receives the size of the blob.
 * buf == NULL with cap == 0 only asks for the size; a buffer that is too small gives IRN_TTS_ERR_BUFFER.
 * The blob is little-endian and can be stored in a file as it is. */
IRN_API int irn_voice_save(const irn_voice* voice, void* buf, size_t cap, size_t* size);
/* Rebuilds a voice from a saved blob for this engine (computes the speaker condition; much faster than
 * irn_voice_from_pcm).  IRN_TTS_ERR_VOICE if the blob does not fit this engine's codec or preprocessing:
 * the caller then creates the voice again from the audio. */
IRN_API int irn_voice_load(irn_tts* tts, const void* buf, size_t size, irn_voice** out);
typedef struct irn_voice_info {
  int32_t frames;       /* latent frames (25 / s) */
  int32_t tokens;       /* condition tokens it takes in a request */
  float seconds;        /* length of the audio that was used */
  int32_t truncated;    /* 1: the audio was longer than max_ref_seconds */
  double encode_ms;     /* audio -> latent (0 for a loaded voice) */
  double speaker_ms;    /* latent -> speaker condition */
} irn_voice_info;
IRN_API int irn_voice_get_info(const irn_voice* voice, irn_voice_info* info);
/* May be called at any time, also after the engine was destroyed; not while a call that uses the voice runs. */
IRN_API void irn_voice_destroy(irn_voice* voice);

/* ---------------------------------------------------------------------------------------------- synthesis */
typedef struct irn_request {
  uint32_t struct_size;      /* = sizeof(irn_request); set by irn_request_init */
  const char* text;          /* what to say.  Normalized inside; "[...]" annotations and scope tags such as
                                <whisper>...</whisper> are passed to the model as they are */
  const irn_voice* voice;    /* reference voice, or NULL */
  const char* voice_caption; /* description of the voice, or NULL.  When given, `voice` is not used */
  const char* style_caption; /* description of the speaking style, or NULL */
  uint64_t seed;             /* the same seed, text and conditions give the same audio */
  float duration_scale;      /* multiplies the predicted length (default 1) */
  float seconds;             /* > 0: generate this length instead of predicting it */
  float min_seconds;         /* default 0.5 */
  float max_seconds;         /* <= 0: the engine's limit */
  int32_t trim_tail;         /* 1 (default): cut where the generated speech ends */
  int32_t whole;             /* 0 (default): the first block is short, for playing while the rest is made.
                                1: the caller waits for the whole utterance; decode with the least work */
} irn_request;
IRN_API void irn_request_init(irn_request* request);

typedef struct irn_job_info {
  int64_t total_samples;  /* samples irn_tts_read will deliver in total */
  int32_t sample_rate;
  int32_t frames;         /* generated latent frames (before the tail was trimmed) */
  int32_t text_tokens;
  int32_t trimmed;        /* 1: the tail was cut (total_samples < frames * hop) */
  float predicted_frames; /* output of the duration predictor; NaN when `seconds` was given */
  float seconds;          /* = total_samples / sample_rate */
} irn_job_info;

typedef struct irn_times {
  double text_ms;        /* normalization, tokenizer, text encoder (0 when the text was in the cache) */
  double conditions_ms;  /* captions (0 when cached) */
  double duration_ms;    /* duration predictor */
  double context_ms;     /* initial noise and the projection of the conditions */
  double sample_ms;      /* the sampling steps */
  double begin_ms;       /* the whole of irn_tts_begin */
  double first_block_ms; /* the irn_tts_read that decoded the first block */
  double decode_ms;      /* all irn_tts_read calls of the utterance so far */
  int32_t blocks;        /* blocks decoded so far */
  int32_t reserved;
} irn_times;

/* The length irn_tts_begin would generate for this request, in seconds, without synthesizing (the tail trimming
 * can only shorten it).  Encodes the text and the captions (and keeps them for the following begin). */
IRN_API int irn_tts_predict(irn_tts* tts, const irn_request* request, float* seconds);
/* Starts an utterance and runs it up to the end of the sampling: afterwards its length is known (info may be
 * NULL).  An utterance that was not read to the end is dropped. */
IRN_API int irn_tts_begin(irn_tts* tts, const irn_request* request, irn_job_info* info);
/* Decodes the next block and writes up to cap samples (48 kHz mono float32) to out; *n_out receives the count,
 * *done becomes 1 with the last sample of the utterance (both may be NULL).  The first block is about a second
 * of audio, the following ones grow; what does not fit into `out` stays in the engine and comes first in the
 * next call, so any cap > 0 works.  A call returns at most one block: loop until *done. */
IRN_API int irn_tts_read(irn_tts* tts, float* out, int32_t cap, int32_t* n_out, int32_t* done);
/* The one call that may come from another thread while irn_tts_begin / irn_tts_read runs: that call returns
 * IRN_TTS_ERR_CANCELLED at its next check (between the stages and sampling steps of begin, between blocks in
 * read) and the utterance is dropped.  With no call running it drops the utterance waiting to be read (the next
 * irn_tts_read reports IRN_TTS_ERR_CANCELLED).  A following irn_tts_begin starts normally. */
IRN_API int irn_tts_cancel(irn_tts* tts);
/* Times of the current / last utterance. */
IRN_API int irn_tts_get_times(const irn_tts* tts, irn_times* times);
/* Token ids the engine uses for a text (BOS included): the body text after normalization (IRN_TEXT_BODY) or a
 * caption with its prefix.  *n always receives the count; ids may be NULL with cap == 0.  Meant for checks and
 * for callers that split long text by token count. */
IRN_API int irn_tts_tokenize(irn_tts* tts, const char* text, int32_t kind, int32_t* ids, int32_t cap, int32_t* n);
/* Text of the last failure on the calling thread (tts is not used and may be NULL).  Never NULL; valid until
 * the next failing call on this thread. */
IRN_API const char* irn_tts_last_error(const irn_tts* tts);

#ifdef __cplusplus
}
#endif
#endif /* IRN_TTS_H */
