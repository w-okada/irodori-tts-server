// irodori: the CPU implementation of the three backends (backend.hpp), built from the existing
// parts: irn::Bert (bert.hpp), irn::Linear (linear.hpp), irn::Dit (dit.hpp) and irn::Decoder (dacvae.hpp).
// All of them run on the one thread pool of the engine.
#pragma once
#include <cmath>
#include <memory>
#include <string>
#include <vector>
#include "../bert.hpp"
#include "../dacvae.hpp"
#include "../dit.hpp"
#include "../lfm.hpp"
#include "backend.hpp"
#include "common.hpp"
#include "json.hpp"
#include "safetensors.hpp"

namespace irn::tts {

// PretrainedConditionProjector followed by its RMSNorm:
//   out = RMSNorm(Linear(state) + residual_down(silu(residual_up(RMSNorm(state)))))
class Projector {
 public:
  int dim = 0;
  Projector(const SafeTensors& w, Threads& th, const std::string& prefix, const std::string& norm, float eps) : eps_(eps) {
    auto layer = [&](const std::string& name) {
      const DitTensor weight = w.f32(prefix + name + ".weight"), bias = w.f32(prefix + name + ".bias");
      return Dense(th, weight, &bias);
    };
    proj_ = layer("projector");
    up_ = layer("residual_up");
    down_ = layer("residual_down");
    res_norm_ = w.floats(prefix + "residual_norm.weight");
    out_norm_ = w.floats(norm);
    dim = proj_.out_dim;
    if (int(res_norm_.size()) != proj_.in_dim || int(out_norm_.size()) != dim || up_.in_dim != proj_.in_dim ||
        down_.in_dim != up_.out_dim || down_.out_dim != dim)
      throw std::runtime_error(prefix + ": unexpected dimensions");
  }
  // state: [n][in] -> out: [n][dim]
  void run(const std::vector<float>& state, int n, float* out) const {
    const int in = proj_.in_dim;
    std::vector<float> projected = proj_(state, n), normed(state.size());
    rms_norm_rows(state.data(), normed.data(), n, in, res_norm_.data(), eps_);
    std::vector<float> residual = up_(normed, n);
    for (float& v : residual) v = silu(v);
    const std::vector<float> down = down_(residual, n);
    for (size_t i = 0; i < projected.size(); ++i) projected[i] += down[i];
    rms_norm_rows(projected.data(), out, n, dim, out_norm_.data(), eps_);
  }

  // x / sqrt(sum(x^2) / n + eps) * weight per row
  static void rms_norm_rows(const float* src, float* dst, int rows, int n, const float* weight, float eps) {
    for (int r = 0; r < rows; ++r) {
      const float* s = src + size_t(r) * size_t(n);
      float* d = dst + size_t(r) * size_t(n);
      double sum = 0;
      for (int i = 0; i < n; ++i) sum += double(s[i]) * double(s[i]);
      const float sc = std::sqrt(float(sum) * (1.0f / float(n)) + eps);
      for (int i = 0; i < n; ++i) d[i] = s[i] / sc * weight[i];
    }
  }

 private:
  float eps_;
  Dense proj_, up_, down_;
  std::vector<float> res_norm_, out_norm_;
};

class CpuText : public TextBackend {
 public:
  // model_cfg: config_json of the checkpoint, bert_cfg: text_encoder_config_json.
  CpuText(const SafeTensors& w, Threads& th, const Json& model_cfg, const Json& bert_cfg, bool with_caption) : w_(w) {
    eps_ = float(model_cfg.number("norm_eps", 1e-5));
    max_text = int(model_cfg.integer("max_text_len", 1024));
    max_caption = int(std::max(model_cfg.integer("max_voice_len", 256), model_cfg.integer("max_style_len", 256)));
    const BertOptions opt = bert_options(bert_cfg);
    const std::string text_prefix = "pretrained_text_backbone.backbone.";
    const std::string caption_prefix = "pretrained_caption_backbone.backbone.";
    text_table_ = table(text_prefix);
    BertOptions text_opt = opt;
    text_opt.max_tokens = max_text;
    text_bert_ = std::make_unique<Bert>(w.subset({text_prefix}, text_prefix.size(), text_prefix + kTable), text_opt, th.pool);
    check(*text_bert_, bert_cfg, text_table_);
    projector_[kCondText] = std::make_unique<Projector>(w, th, "text_encoder.", "text_norm.weight", eps_);
    text_dim = projector_[kCondText]->dim;
    caption_dim = int(model_cfg.integer("caption_dim", text_dim));
    if (with_caption) {
      caption_table_ = table(caption_prefix);
      BertOptions cap_opt = opt;
      cap_opt.max_tokens = max_caption;
      caption_bert_ = std::make_unique<Bert>(w.subset({caption_prefix}, caption_prefix.size(), caption_prefix + kTable),
                                             cap_opt, th.pool);
      check(*caption_bert_, bert_cfg, caption_table_);
      projector_[kCondVoice] = std::make_unique<Projector>(w, th, "caption_encoder.", "caption_norm.weight", eps_);
      projector_[kCondStyle] = std::make_unique<Projector>(w, th, "style_encoder.", "style_norm.weight", eps_);
      caption_dim = projector_[kCondVoice]->dim;
      has_caption = true;
    }
    if (model_cfg.truthy("use_duration_predictor")) {
      const std::string p = "duration_predictor.";
      const DitTensor in_w = w.f32(p + "token_input_proj.weight"), in_b = w.f32(p + "token_input_proj.bias");
      token_in_ = Dense(th, in_w, &in_b);
      dur_dim = token_in_.out_dim;
      for (int i = 0;; ++i) {
        const std::string base = p + "token_blocks." + std::to_string(i) + ".";
        if (!w.has(base + "norm.weight")) break;
        DurBlock b;
        b.norm = w.floats(base + "norm.weight");
        // w1 and w3 read the same input: one layer whose outputs are w1 | w3
        b.w13 = stacked_dense(th, {w.f32(base + "mlp.w1.weight"), w.f32(base + "mlp.w3.weight")});
        b.w2 = Dense(th, w.f32(base + "mlp.w2.weight"));
        if (int(b.norm.size()) != dur_dim || b.w13.in_dim != dur_dim || b.w13.out_dim % 2 ||
            b.w2.in_dim != b.w13.out_dim / 2 || b.w2.out_dim != dur_dim)
          throw std::runtime_error(base + ": unexpected dimensions");
        blocks_.push_back(std::move(b));
      }
      dur_blocks = int(blocks_.size());
    }
  }

  void encode(int kind, const int32_t* ids, int n, float* out) override {
    const bool text = kind == kCondText;
    if (!text && !has_caption) throw Error(kErrUnsupported, "the caption encoder is not loaded");
    Bert& bert = text ? *text_bert_ : *caption_bert_;
    const DitTensor& tab = text ? text_table_ : caption_table_;
    if (n < 1 || n > bert.opt.max_tokens) throw Error(kErrArg, "token count out of range");
    const int hidden = bert.dim;
    const int64_t rows = tab.shape[0];
    std::vector<float> emb(size_t(n) * size_t(hidden)), state(emb.size());
    for (int i = 0; i < n; ++i) {  // rows of the embedding table (ids outside the table are clipped)
      const int64_t id = ids[i] < 0 ? 0 : ids[i] >= rows ? rows - 1 : ids[i];
#ifdef __EMSCRIPTEN__
      if (tab.q8) {
        const auto* row = tab.q8 + size_t(id) * hidden;
        for (int j = 0; j < hidden; ++j) emb[size_t(i) * hidden + j] = row[j] * tab.scale[id];
        continue;
      }
#endif
      std::memcpy(emb.data() + size_t(i) * size_t(hidden),
                  reinterpret_cast<const char*>(tab.data) + size_t(id) * size_t(hidden) * sizeof(float),
                  sizeof(float) * size_t(hidden));
    }
    bert.encode(emb.data(), n, state.data());
    projector_[kind]->run(state, n, out);
  }

  void duration_hidden(const float* state, int n, const float* mod, float* out) override {
    if (!dur_blocks) throw Error(kErrUnsupported, "the model has no duration predictor");
    const int dim = dur_dim;
    token_in_.run(state, n, out);
    std::vector<float> y(size_t(n) * size_t(dim)), gain(static_cast<size_t>(dim)), gate(static_cast<size_t>(dim));
    for (size_t b = 0; b < blocks_.size(); ++b) {
      const DurBlock& bl = blocks_[b];
      const float* shift = mod + b * size_t(3 * dim);
      const float* scale = shift + dim;
      for (int i = 0; i < dim; ++i) {
        gain[size_t(i)] = scale[i] + 1.0f;
        gate[size_t(i)] = std::tanh(shift[2 * dim + i]);
      }
      Projector::rms_norm_rows(out, y.data(), n, dim, bl.norm.data(), eps_);
      for (int t = 0; t < n; ++t) {
        float* r = y.data() + size_t(t) * size_t(dim);
        for (int i = 0; i < dim; ++i) r[i] = r[i] * gain[size_t(i)] + shift[i];
      }
      const std::vector<float> both = bl.w13(y, n);
      const int hidden = bl.w13.out_dim / 2;
      std::vector<float> mlp(size_t(n) * size_t(hidden));
      for (int t = 0; t < n; ++t) {
        const float* a = both.data() + size_t(t) * size_t(2 * hidden);
        float* m = mlp.data() + size_t(t) * size_t(hidden);
        for (int i = 0; i < hidden; ++i) m[i] = silu(a[i]) * a[hidden + i];
      }
      const std::vector<float> upd = bl.w2(mlp, n);
      for (int t = 0; t < n; ++t) {
        float* h = out + size_t(t) * size_t(dim);
        const float* u = upd.data() + size_t(t) * size_t(dim);
        for (int i = 0; i < dim; ++i) h[i] += u[i] * gate[size_t(i)];
      }
    }
  }

  double load_ms() const { return text_bert_->load_ms + (caption_bert_ ? caption_bert_->load_ms : 0.0); }

 private:
  static constexpr const char* kTable = "embeddings.tok_embeddings.weight";
  struct DurBlock {
    std::vector<float> norm;
    Dense w13, w2;
  };

  DitTensor table(const std::string& prefix) const {
    const DitTensor t = w_.matrix(prefix + kTable);
    if (t.shape.size() != 2) throw std::runtime_error(prefix + kTable + ": not a matrix");
    return t;
  }
  static void check(const Bert& bert, const Json& cfg, const DitTensor& tab) {
    if (bert.dim != int(cfg.integer("hidden_size", 0)) || bert.inter != int(cfg.integer("intermediate_size", 0)) ||
        tab.shape[1] != bert.dim)
      throw std::runtime_error("ModernBERT: the weights do not match the configuration");
    const Json* types = cfg.find("layer_types");
    if (!types || int(types->arr.size()) != bert.layers)
      throw std::runtime_error("ModernBERT: the number of layers does not match the configuration");
  }
 public:
  // The values irn::Bert needs from the backbone configuration.
  static BertOptions bert_options(const Json& cfg) {
    if (cfg.string("model_type") != "modernbert") throw std::runtime_error("unsupported text backbone: " + cfg.string("model_type"));
    if (cfg.string("hidden_activation") != "gelu") throw std::runtime_error("unsupported activation in the text backbone");
    if (cfg.truthy("norm_bias") || cfg.truthy("attention_bias") || cfg.truthy("mlp_bias"))
      throw std::runtime_error("ModernBERT with biases is not supported");
    BertOptions opt;
    opt.heads = int(cfg.integer("num_attention_heads", 12));
    opt.global_every = int(cfg.integer("global_attn_every_n_layers", 0));
    opt.local_window = int(cfg.integer("local_attention", 128)) / 2;
    opt.eps = float(cfg.number("norm_eps", 1e-5));
    const Json* types = cfg.find("layer_types");
    const Json* rope = cfg.find("rope_parameters");
    if (!types || !types->is_array() || !rope || opt.global_every < 1)
      throw std::runtime_error("ModernBERT: layer_types / rope_parameters / global_attn_every_n_layers missing");
    for (size_t i = 0; i < types->arr.size(); ++i) {
      const bool global = i % size_t(opt.global_every) == 0;
      if (types->arr[i].str != (global ? "full_attention" : "sliding_attention"))
        throw std::runtime_error("ModernBERT: layer_types does not follow global_attn_every_n_layers");
    }
    auto theta = [&](const char* name, float def) {
      const Json* p = rope->find(name);
      if (!p) return def;
      if (p->string("rope_type", "default") != "default") throw std::runtime_error("ModernBERT: unsupported RoPE type");
      return float(p->number("rope_theta", def));
    };
    opt.theta_global = theta("full_attention", 160000.0f);
    opt.theta_local = theta("sliding_attention", 10000.0f);
    return opt;
  }

 private:
  const SafeTensors& w_;
  float eps_ = 1e-5f;
  DitTensor text_table_, caption_table_;
  std::unique_ptr<Bert> text_bert_, caption_bert_;
  std::unique_ptr<Projector> projector_[3];
  Dense token_in_;
  std::vector<DurBlock> blocks_;
};

class CpuDit : public DitBackend {
 public:
  CpuDit(const SafeTensors& w, Threads& th, int frames, int ctx, float eps) {
    DitOptions opt;
    opt.max_frames = frames;
    opt.max_ctx = ctx;
    opt.eps = eps;
    dit_ = std::make_unique<Dit>(w.subset({"in_proj.", "blocks.", "out_norm.", "out_proj."}), opt, th.pool);
    dim = dit_->dim;
    latent_dim = dit_->latent;
    out_dim = dit_->out_dim;
    max_frames = frames;
    max_ctx = ctx;
    for (int i = 0; i < kDitCtx; ++i) ctx_dim[i] = dit_->ctx_dim[i];
    out_.resize(size_t(frames) * size_t(out_dim));
  }
  void set_context(const float* const states[kDitCtx], const int n[kDitCtx]) override {
    dit_->set_context(states, n, nullptr, 0.0f);
  }
  bool sample(float* x, int frames, const float* conds, const float* mix, int steps,
              const std::atomic<bool>& cancel) override {
    const int heads = out_dim / latent_dim;
    for (int i = 0; i < steps; ++i) {
      if (cancel.load(std::memory_order_relaxed)) return false;
      dit_->velocity(x, frames, conds + size_t(i) * size_t(3 * dim), out_.data());
      for (int j = 0; j < heads; ++j) {
        const float m = mix[size_t(i) * size_t(heads) + size_t(j)];
        if (m == 0.0f) continue;
        for (int t = 0; t < frames; ++t) {
          float* xr = x + size_t(t) * size_t(latent_dim);
          const float* v = out_.data() + size_t(t) * size_t(out_dim) + size_t(j) * size_t(latent_dim);
          for (int d = 0; d < latent_dim; ++d) xr[d] += m * v[d];
        }
      }
    }
    return !cancel.load(std::memory_order_relaxed);
  }
  double load_ms() const { return dit_->load_ms; }

 private:
  std::unique_ptr<Dit> dit_;
  std::vector<float> out_;
};

// The streaming decoder, plus a second one for very short utterances: the main decoder hands one 0.16 s chunk
// to each thread, so an utterance of a few chunks waits for whichever lands on a slow core; the short one
// splits one stage finer and decodes the whole utterance at once.
class CpuDecoder : public DecoderBackend {
 public:
  CpuDecoder(const irn::pth::Checkpoint& ck, Threads& th, int frames, int short_frames) : threads_(th.pool.threads()) {
    Options opt;
    opt.max_frames = frames;
    main_ = std::make_unique<Decoder>(ck, opt, th.pool);
    if (short_frames > 0) {
      Options so;
      so.max_frames = short_frames < frames ? short_frames : frames;
      so.par_stage = 3;
      so.chunk[3] = 32;
      short_ = std::make_unique<Decoder>(ck, so, th.pool);
    }
    sample_rate = main_->sample_rate;
    hop = main_->hop;
    latent_dim = main_->latent_dim;
    max_frames = frames;
  }
  void begin(const float* z, int frames) override {
    if (frames < 1 || frames > max_frames) throw Error(kErrArg, "frame count out of range");
    whole_ = short_ && frames <= short_->opt.max_frames;
    frames_ = frames;
    if (whole_) z_.assign(z, z + size_t(frames) * size_t(latent_dim));
    else main_->stream_begin(z, frames);
  }
  int max_block() const override {
    const int stream = 4 * threads_ * main_->chunk_samples();
    const int whole = short_ ? short_->opt.max_frames * hop : 0;
    return stream > whole ? stream : whole;
  }
  int read(float* out) override {
    if (whole_) {
      if (frames_ == 0) return 0;
      short_->decode(z_.data(), frames_, out);
      const int n = frames_ * hop;
      frames_ = 0;
      return n;
    }
    return main_->stream_read(out, 4 * threads_);
  }
  double load_ms() const { return main_->load_ms + (short_ ? short_->load_ms : 0.0); }

 private:
  std::unique_ptr<Decoder> main_, short_;
  std::vector<float> z_;
  int threads_, frames_ = 0;
  bool whole_ = false;
};

// The fast decoder (lfm.hpp): 24 kHz output from the same latents.  It runs on the CPU with every backend (a few
// milliseconds per second of audio).  An utterance is decoded in blocks of kBlockFrames with the receptive field
// as context on both sides, which gives the result of a single pass.
class CpuLfmDecoder : public DecoderBackend {
 public:
  static constexpr int kBlockFrames = 250;  // 10 s
  // Unless the caller waits for the whole utterance (`whole`), the first block is short, so that the first
  // audio comes early (the price is one more pass over the receptive field).
  static constexpr int kFirstFrames = 25;  // 1 s

  CpuLfmDecoder(const irn::pth::Checkpoint& ck, Threads& th, int frames) {
    const int dict = ck.get(ck.root, "decoder");
    if (dict < 0) throw Error(kErrLoad, "the fast-decoder file has no decoder");
    dec_ = std::make_unique<irn::LfmDecoder>(ck, dict, th.pool, kBlockFrames, true);
    ctx_ = dec_->receptive_field();
    sample_rate = dec_->cfg.sample_rate;
    hop = dec_->cfg.samples_per_frame();
    latent_dim = dec_->cfg.latent_dim;
    max_frames = frames;
  }
  void begin(const float* z, int frames) override {
    if (frames < 1 || frames > max_frames) throw Error(kErrArg, "frame count out of range");
    z_.assign(z, z + size_t(frames) * size_t(latent_dim));
    frames_ = frames;
    pos_ = 0;
  }
  int max_block() const override { return kBlockFrames * hop; }
  int read(float* out) override {
    if (pos_ >= frames_) return 0;
    const bool first = pos_ == 0 && !whole && frames_ > 2 * kFirstFrames;
    const int stop = std::min(frames_, pos_ + (first ? kFirstFrames : kBlockFrames));
    const int left = std::max(0, pos_ - ctx_), right = std::min(frames_, stop + ctx_);
    dec_->decode_pass(z_.data() + size_t(left) * size_t(latent_dim), right - left, pos_ - left, stop - left, out);
    const int n = (stop - pos_) * hop;
    // the network has no limiter: a few samples can pass full scale where the voice peaks
    for (int i = 0; i < n; ++i) out[i] = out[i] > 1.f ? 1.f : out[i] < -1.f ? -1.f : out[i];
    pos_ = stop;
    return n;
  }
  double load_ms() const { return dec_->load_ms; }

 private:
  std::unique_ptr<irn::LfmDecoder> dec_;
  std::vector<float> z_;
  int ctx_ = 0, frames_ = 0, pos_ = 0;
};

}  // namespace irn::tts
