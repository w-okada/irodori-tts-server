// irodori: ModernBERT の本体 (埋め込み → 層 → final_norm) の CUDA 版。cuBLAS + 自前のカーネル、fp32 のみ。
// CPU 版 (bert.hpp) と同じ計算。1 系列、パディングなし。
//   - 埋め込みのあとに LayerNorm (バイアスなし)。位置は RoPE だけ (「前半 / 後半」型、theta は層の種類ごと)
//   - 層 0 だけ attn_norm が無い。他は pre-norm
//   - 局所注意の層は |i - j| <= window の相手だけを見る
//   - MLP は Wi の出力の前半に GELU (erf 版) を掛け、後半 (ゲート) との積を取る
// 埋め込みの表 (語彙 × hidden、約 300 MB) はデバイスに置かず、必要な行だけをホストで集めて転送する。
// 作業用の配列と RoPE の表 (BertScratch) は、同じ形のバックボーンどうしで共用できる。
#pragma once
#include <algorithm>
#include <cmath>
#include "irn/cuda/ops.hpp"

namespace irn::cuda {

struct BertShape {
  int hidden = 768, heads = 12, inter = 3072;
  float eps = 1e-5f;
  int window = 64;                           // 局所注意の片側の幅 (local_attention / 2)
  float theta_global = 160000.0f, theta_local = 10000.0f;
  std::vector<int> local;                    // 層ごと: 1 = 局所注意、0 = 大域注意
};

// 作業用の配列 (最長 max_tokens) と RoPE の表
struct BertScratch {
  BertShape shape;
  int max_tokens = 0, hd = 0;
  DevBuf x, n, qkv, scores, o, t, wi, act;
  DevBuf rope;  // [2 種類][cos | sin][max_tokens][hd/2]
  PinBuf embh;  // ホストで集めた埋め込み [max_tokens][hidden]

  void init(Context& cx, const BertShape& s, int max_tok) {
    shape = s;
    max_tokens = max_tok;
    if (s.hidden % s.heads) throw std::runtime_error("bert: hidden % heads != 0");
    hd = s.hidden / s.heads;
    if (hd % 2) throw std::runtime_error("bert: odd head_dim");
    const size_t S = size_t(max_tok), H = size_t(s.hidden), I = size_t(s.inter);
    x.ensure(S * H);
    n.ensure(S * H);
    qkv.ensure(S * 3 * H);
    scores.ensure(size_t(s.heads) * S * S);
    o.ensure(S * H);
    t.ensure(S * H);
    wi.ensure(S * 2 * I);
    act.ensure(S * I);
    embh.ensure(S * H);
    // RoPE の表。float32 で作る
    const int half = hd / 2;
    std::vector<float> tab(size_t(4) * S * half);
    const float thetas[2] = {s.theta_global, s.theta_local};
    for (int ty = 0; ty < 2; ++ty) {
      float* cs = tab.data() + size_t(ty) * 2 * S * half;
      float* sn = cs + S * half;
      for (int i = 0; i < half; ++i) {
        const float inv = 1.0f / std::pow(thetas[ty], float(2 * i) / float(hd));
        for (size_t p = 0; p < S; ++p) {
          const float a = inv * float(p);
          cs[p * half + i] = std::cos(a);
          sn[p * half + i] = std::sin(a);
        }
      }
    }
    rope.upload(tab.data(), tab.size());
  }
  const float* cs(bool local) const { return rope.p + size_t(local ? 1 : 0) * 2 * max_tokens * (hd / 2); }
  const float* sn(bool local) const { return cs(local) + size_t(max_tokens) * (hd / 2); }
  size_t device_elems() const { return x.n + n.n + qkv.n + scores.n + o.n + t.n + wi.n + act.n + rope.n; }
};

class BertCuda {
 public:
  int layers = 0;
  int64_t vocab = 0;

  // prefix: 重みの名前の前に付く文字列 ("pretrained_text_backbone.backbone." など)。
  // 埋め込みの表 (prefix + "embeddings.tok_embeddings.weight") はコピーせず、渡されたメモリを使い続ける。
  void load(Context& cx, const Weights& w, const std::string& prefix, const BertShape& s) {
    shape_ = s;
    const int H = s.hidden, I = s.inter;
    layers = int(s.local.size());
    const TensorView& tok = tensor(w, prefix + "embeddings.tok_embeddings.weight");
    if (tok.shape.size() != 2 || tok.shape[1] != H) throw std::runtime_error("bert: bad tok_embeddings");
    tok_ = tok.data;
    vocab = tok.shape[0];
    // 正規化の重み: [埋め込み | 層ごと (attn_norm, mlp_norm) | final] を 1 つの配列に
    std::vector<float> norms(size_t(2 * layers + 2) * H, 1.0f);
    auto put = [&](size_t slot, const std::string& name) {
      const TensorView& t = tensor(w, prefix + name, {H});
      std::memcpy(norms.data() + slot * H, t.data, size_t(H) * sizeof(float));
    };
    put(0, "embeddings.norm.weight");
    lay_ = std::vector<Layer>(size_t(layers));
    for (int l = 0; l < layers; ++l) {
      const std::string b = prefix + "layers." + std::to_string(l) + ".";
      if (l) put(size_t(1 + 2 * l), "layers." + std::to_string(l) + ".attn_norm.weight");
      put(size_t(2 + 2 * l), "layers." + std::to_string(l) + ".mlp_norm.weight");
      Layer& L = lay_[size_t(l)];
      L.qkv.load(cx, {&tensor(w, b + "attn.Wqkv.weight", {3 * H, H})});
      L.wo.load(cx, {&tensor(w, b + "attn.Wo.weight", {H, H})});
      L.wi.load(cx, {&tensor(w, b + "mlp.Wi.weight", {2 * I, H})});
      L.wo2.load(cx, {&tensor(w, b + "mlp.Wo.weight", {H, I})});
    }
    put(size_t(2 * layers + 1), "final_norm.weight");
    norms_.upload(norms.data(), norms.size());
  }

  size_t device_elems() const {
    size_t n = norms_.n;
    for (const Layer& L : lay_) n += L.qkv.w.n + L.wo.w.n + L.wi.w.n + L.wo2.w.n;
    return n;
  }

  // ids [S] → 最終層の状態 [S][hidden] を ws.n (デバイス) に作る。ストリームに積むだけで、終わるのは待たない。
  void forward(Context& cx, BertScratch& ws, const int64_t* ids, int S) const {
    if (S < 1 || S > ws.max_tokens) throw std::runtime_error("bert: token count out of range");
    const int H = shape_.hidden, I = shape_.inter, heads = shape_.heads, hd = H / heads;
    const float eps = shape_.eps;
    for (int r = 0; r < S; ++r) {
      const int64_t id = std::clamp<int64_t>(ids[r], 0, vocab - 1);
      std::memcpy(ws.embh.p + size_t(r) * H, tok_ + size_t(id) * H, size_t(H) * sizeof(float));
    }
    cx.profile_begin();
    cu(cudaMemcpyAsync(ws.x.p, ws.embh.p, size_t(S) * H * sizeof(float), cudaMemcpyHostToDevice, cx.stream), "upload embeddings");
    float* x = ws.x.p;
    k::add_layer_norm(cx.stream, x, nullptr, S, H, eps, norm(0), x);
    cx.mark("embed");
    const float qscale = 1.0f / std::sqrt(float(hd));
    const float* y = nullptr;  // まだ x に足していない残差 (次の正規化とまとめて足す)
    for (int l = 0; l < layers; ++l) {
      const Layer& L = lay_[size_t(l)];
      const bool local = shape_.local[size_t(l)] != 0;
      const float* h = x;
      if (l) {
        k::add_layer_norm(cx.stream, x, y, S, H, eps, norm(size_t(1 + 2 * l)), ws.n.p);
        cx.mark("norm");
        h = ws.n.p;
      }
      L.qkv.forward(cx, h, H, S, ws.qkv.p, 3 * H);
      cx.mark("dense");
      k::rope_half(cx.stream, ws.qkv.p, 3 * H, S, heads, hd, ws.cs(local), ws.sn(local), qscale);
      cx.mark("rope");
      self_attention(cx, ws.qkv.p, 3 * H, ws.qkv.p + H, 3 * H, ws.qkv.p + 2 * H, 3 * H, S, heads, hd, local ? shape_.window : -1,
                     ws.scores.p, ws.o.p, H);
      L.wo.forward(cx, ws.o.p, H, S, ws.t.p, H);
      cx.mark("dense");
      k::add_layer_norm(cx.stream, x, ws.t.p, S, H, eps, norm(size_t(2 + 2 * l)), ws.n.p);
      cx.mark("norm");
      L.wi.forward(cx, ws.n.p, H, S, ws.wi.p, 2 * I);
      cx.mark("dense");
      k::gelu_gate(cx.stream, ws.wi.p, 2 * I, S, I, ws.act.p);
      cx.mark("gelu");
      L.wo2.forward(cx, ws.act.p, I, S, ws.t.p, H);
      cx.mark("dense");
      y = ws.t.p;
    }
    k::add_layer_norm(cx.stream, x, y, S, H, eps, norm(size_t(2 * layers + 1)), ws.n.p);
    cx.mark("norm");
  }

 private:
  struct Layer {
    Dense qkv, wo, wi, wo2;
  };
  const float* norm(size_t slot) const { return norms_.p + slot * size_t(shape_.hidden); }
  BertShape shape_;
  const float* tok_ = nullptr;
  std::vector<Layer> lay_;
  DevBuf norms_;
};

}  // namespace irn::cuda
