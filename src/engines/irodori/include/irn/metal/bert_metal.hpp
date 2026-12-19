// irodori: ModernBERT の本体 (埋め込み → 層 → final_norm) の Metal 版。fp32 のみ。全結合は MPS の行列積 (gemm.hpp の Dense)、
// それ以外はコンピュートシェーダー。Direct3D 12 版 (dx/bert_dx.hpp) と同じ組み立て。
// CPU 版 (bert.hpp) / CUDA 版 (cuda/bert_cuda.hpp) と同じ計算。1 系列、パディングなし。
//   - 埋め込みのあとに LayerNorm (バイアスなし)。位置は RoPE だけ (「前半 / 後半」型、theta は層の種類ごと)
//   - 層 0 だけ attn_norm が無い。他は pre-norm
//   - 局所注意の層は |i - j| <= window の相手だけを見る
//   - MLP は Wi の出力の前半に GELU (erf 版) を掛け、後半 (ゲート) との積を取る
// 埋め込みの表 (語彙 × hidden、約 300 MB) はデバイスに置かず、必要な行だけをホストで集めて転送する。
// 作業用の配列と RoPE の表 (BertScratch) は、同じ形のバックボーンどうしで共用できる。
#pragma once
#include <algorithm>
#include <cmath>
#include "irn/metal/shared.hpp"
#include "irn/metal/text_kernels.hpp"

namespace irn::metal {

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
  int max_tokens = 0, hd = 0, cap = 0;
  DevBuf e, x, n, qkv, q, kp, vp, scores, o, t, wi, act;
  DevBuf rope;  // [2 種類][cos | sin][max_tokens][hd/2]
  std::vector<float> embh;  // ホストで集めた埋め込み [max_tokens][hidden]

  void init(Context& cx, const BertShape& s, int max_tok) {
    shape = s;
    max_tokens = max_tok;
    if (s.hidden % s.heads) throw std::runtime_error("bert: hidden % heads != 0");
    hd = s.hidden / s.heads;
    if (hd % 16 || s.hidden % 4 || s.inter % 4) throw std::runtime_error("bert: unsupported dimensions");
    cap = (max_tok + 15) / 16 * 16;
    const size_t S = size_t(max_tok), H = size_t(s.hidden), I = size_t(s.inter);
    e.ensure(cx, S * H);
    x.ensure(cx, S * H);
    n.ensure(cx, S * H);
    qkv.ensure(cx, S * 3 * H);
    q.ensure(cx, S * H);
    kp.ensure(cx, size_t(cap) * H);
    vp.ensure(cx, size_t(cap) * H);
    scores.ensure(cx, size_t(s.heads) * S * size_t((max_tok + 3) / 4 * 4));
    o.ensure(cx, S * H);
    t.ensure(cx, S * H);
    wi.ensure(cx, S * 2 * I);
    act.ensure(cx, S * I);
    embh.resize(S * H);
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
    rope.upload(cx, tab.data(), tab.size());
  }
  Ref cs(bool local) { return Ref(rope, size_t(local ? 1 : 0) * 2 * size_t(max_tokens) * size_t(hd / 2)); }
  Ref sn(bool local) { return cs(local) + size_t(max_tokens) * size_t(hd / 2); }
  size_t device_elems() const {
    return e.n + x.n + n.n + qkv.n + q.n + kp.n + vp.n + scores.n + o.n + t.n + wi.n + act.n + rope.n;
  }
};

class BertMetal {
 public:
  int layers = 0;
  int64_t vocab = 0;

  // prefix: 重みの名前の前に付く文字列 ("pretrained_text_backbone.backbone." など)。
  // 埋め込みの表 (prefix + "embeddings.tok_embeddings.weight") はコピーせず、渡されたメモリを使い続ける。
  void load(Context& cx, const GemmSet& g, const Weights& w, const std::string& prefix, const BertShape& s) {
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
      L.qkv.load(cx, g, {&tensor(w, b + "attn.Wqkv.weight", {3 * H, H})});
      L.wo.load(cx, g, {&tensor(w, b + "attn.Wo.weight", {H, H})});
      L.wi.load(cx, g, {&tensor(w, b + "mlp.Wi.weight", {2 * I, H})});
      L.wo2.load(cx, g, {&tensor(w, b + "mlp.Wo.weight", {H, I})});
    }
    put(size_t(2 * layers + 1), "final_norm.weight");
    norms_.upload(cx, norms.data(), norms.size());
  }

  size_t device_elems() const {
    size_t n = norms_.n;
    for (const Layer& L : lay_) n += L.qkv.w.n + L.wo.w.n + L.wi.w.n + L.wo2.w.n;
    return n;
  }

  // ids [S] → 最終層の状態 [S][hidden] を ws.n (デバイス) に作る。コマンドを積むだけで、実行は次の flush。
  void forward(Shared& sh, const tk::Set& ts, BertScratch& ws, const int64_t* ids, int S) {
    if (S < 1 || S > ws.max_tokens) throw std::runtime_error("bert: token count out of range");
    Context& cx = sh.cx;
    const GemmSet& g = sh.gemm;
    const int H = shape_.hidden, I = shape_.inter, heads = shape_.heads, hd = H / heads;
    const float eps = shape_.eps;
    for (int r = 0; r < S; ++r) {
      const int64_t id = std::clamp<int64_t>(ids[r], 0, vocab - 1);
      std::memcpy(ws.embh.data() + size_t(r) * H, tok_ + size_t(id) * H, size_t(H) * sizeof(float));
    }
    cx.upload(Ref(ws.e), ws.embh.data(), size_t(S) * H);
    tk::add_layer_norm(cx, ts, Ref(ws.e), Ref(), S, H, eps, norm(0), Ref(ws.x));
    const float qscale = 1.0f / std::sqrt(float(hd));
    const int ldt = (S + 3) / 4 * 4;
    const uint32_t per_head = uint32_t(size_t(S) * size_t(ldt) / 4);
    Ref y;  // まだ x に足していない残差 (次の正規化とまとめて足す)
    for (int l = 0; l < layers; ++l) {
      Layer& L = lay_[size_t(l)];
      const bool local = shape_.local[size_t(l)] != 0;
      Ref h = Ref(ws.x);
      if (l) {
        tk::add_layer_norm(cx, ts, Ref(ws.x), y, S, H, eps, norm(size_t(1 + 2 * l)), Ref(ws.n));
        h = Ref(ws.n);
      }
      L.qkv.forward(cx, g, h, H, S, Ref(ws.qkv), 3 * H, "dense qkv");
      tk::QkvArgs a;
      a.src = Ref(ws.qkv);
      a.sld = 3 * H;
      a.cs = ws.cs(local);
      a.sn = ws.sn(local);
      a.qscale = qscale;
      a.qdst = Ref(ws.q);
      a.qld = H;
      a.kp = Ref(ws.kp);
      a.vp = Ref(ws.vp);
      a.cap = ws.cap;
      tk::qkv(cx, ts, a, S, heads, hd);
      // 注意 (head ごとの行列をまとめて 1 回の行列積で。dit_metal.hpp の attention と同じ形)
      GemmBatch sb;  // scores_h [S][S] = Q_h [S][hd] K_h^T
      sb.count = uint32_t(heads);
      sb.xz = uint32_t(hd / 4);
      sb.yz = per_head;
      sb.wz = uint32_t(ws.cap / 16) * uint32_t(hd) * 4;
      g.run_variant(cx, g.pick_short(double(heads) * S * S), Ref(ws.kp), hd, ldt, Ref(ws.q), H, S, Ref(ws.scores), ldt, "attn scores", sb);
      if (local && S > shape_.window + 1) tk::softmax_band(cx, ts, Ref(ws.scores), heads, S, S, ldt, shape_.window);
      else k::softmax_rows(cx, sh.ks, Ref(ws.scores), heads, S, S, ldt);
      GemmBatch vb;  // O_h [S][hd] = P_h [S][S] V_h
      vb.count = uint32_t(heads);
      vb.xz = per_head;
      vb.yz = uint32_t(hd / 4);
      vb.ps = uint32_t(ws.cap) * 4;
      vb.wz = uint32_t(hd / 16) * vb.ps;
      g.run_variant(cx, g.pick_cells(double(heads) * S * hd), Ref(ws.vp), S, hd, Ref(ws.scores), ldt, S, Ref(ws.o), H, "attn values", vb);
      L.wo.forward(cx, g, Ref(ws.o), H, S, Ref(ws.t), H, "dense wo");
      tk::add_layer_norm(cx, ts, Ref(ws.x), Ref(ws.t), S, H, eps, norm(size_t(2 + 2 * l)), Ref(ws.n));
      L.wi.forward(cx, g, Ref(ws.n), H, S, Ref(ws.wi), 2 * I, "dense wi");
      tk::gelu_gate(cx, ts, Ref(ws.wi), 2 * I, S, I, Ref(ws.act));
      L.wo2.forward(cx, g, Ref(ws.act), I, S, Ref(ws.t), H, "dense wo2");
      y = Ref(ws.t);
    }
    tk::add_layer_norm(cx, ts, Ref(ws.x), y, S, H, eps, norm(size_t(2 * layers + 1)), Ref(ws.n));
  }

 private:
  struct Layer {
    Dense qkv, wo, wi, wo2;
  };
  Ref norm(size_t slot) { return Ref(norms_, slot * size_t(shape_.hidden)); }
  BertShape shape_;
  const float* tok_ = nullptr;
  std::vector<Layer> lay_;
  DevBuf norms_;
};

}  // namespace irn::metal
