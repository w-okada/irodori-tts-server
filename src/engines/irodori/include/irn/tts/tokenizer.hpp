// irodori: the tokenizer of Irodori-TTS read straight from tokenizer.json (Hugging Face `tokenizers`
// format).  Clean-room implementation, no third-party code.
//
// Only what the tokenizer of sbintuitions/modernbert-ja-310m uses is implemented, and anything else in the
// file is an error instead of a silent difference:
//   normalizer      none
//   added tokens    matched in the raw text, leftmost-longest (no lstrip / rstrip / single_word / normalized)
//   pre-tokenizer   Metaspace, prepend_scheme "never", split false (a space becomes U+2581, nothing is split)
//   model           Unigram with byte_fallback: Viterbi search for the best-scoring segmentation; a character
//                   no token covers is unknown, runs of unknown characters are fused, and a fused run becomes
//                   its "<0xNN>" byte tokens when the vocabulary has them all (otherwise unk_id)
// The post-processor (BOS / EOS template) is not applied: the caller encodes with add_special_tokens = False
// and adds BOS itself.
#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "../core.hpp"
#include "json.hpp"

namespace irn::tts {

inline std::string read_text_file(const std::string& path, size_t max_bytes = size_t(256) << 20) {
  FILE* fp = irn::fopen_utf8(path, "rb");
  if (!fp) throw std::runtime_error("cannot open " + path);
  const int64_t n = irn::file_size(fp);
  if (n < 0 || size_t(n) > max_bytes) {
    std::fclose(fp);
    throw std::runtime_error("file too large: " + path);
  }
  std::string s(size_t(n), '\0');
  const size_t got = n ? std::fread(s.data(), 1, size_t(n), fp) : 0;
  std::fclose(fp);
  if (got != size_t(n)) throw std::runtime_error("cannot read " + path);
  return s;
}

class Tokenizer {
 public:
  explicit Tokenizer(const std::string& json_path) {
    const std::string text = read_text_file(json_path);
    const Json root = Json::parse(text);
    if (const Json* v = root.find("normalizer"); v && !v->is_null())
      throw std::runtime_error("tokenizer.json: a normalizer is not supported");
    const Json& pre = root.at("pre_tokenizer");
    if (pre.string("type") != "Metaspace" || pre.string("prepend_scheme") != "never" || pre.truthy("split", true))
      throw std::runtime_error("tokenizer.json: only the Metaspace pre-tokenizer (prepend never, no split) is supported");
    replacement_ = pre.string("replacement", "\xE2\x96\x81");
    const Json& model = root.at("model");
    if (model.string("type") != "Unigram") throw std::runtime_error("tokenizer.json: only the Unigram model is supported");
    byte_fallback_ = model.truthy("byte_fallback");
    const Json* unk = model.find("unk_id");
    unk_id_ = unk && unk->is_number() ? int(unk->num) : -1;
    const Json& vocab = model.at("vocab");
    if (!vocab.is_array() || vocab.arr.empty()) throw std::runtime_error("tokenizer.json: empty vocabulary");
    pieces_.reserve(vocab.arr.size());
    score_.reserve(vocab.arr.size());
    min_score_ = 1e300;
    for (const Json& item : vocab.arr) {
      if (!item.is_array() || item.arr.size() != 2 || !item.arr[0].is_string() || !item.arr[1].is_number())
        throw std::runtime_error("tokenizer.json: bad vocabulary entry");
      pieces_.push_back(item.arr[0].str);
      score_.push_back(item.arr[1].num);
      if (item.arr[1].num < min_score_) min_score_ = item.arr[1].num;
    }
    build_trie();
    if (byte_fallback_)
      for (int b = 0; b < 256; ++b) {
        char name[8];
        std::snprintf(name, sizeof(name), "<0x%02X>", b);
        byte_id_[b] = piece_id(name);
      }
    if (const Json* added = root.find("added_tokens"); added && added->is_array())
      for (const Json& a : added->arr) {
        if (a.truthy("single_word") || a.truthy("lstrip") || a.truthy("rstrip") || a.truthy("normalized"))
          throw std::runtime_error("tokenizer.json: added token options (single_word / lstrip / rstrip / normalized) "
                                   "are not supported");
        add_token(a.string("content"), int(a.integer("id", -1)));
      }
  }

  int vocab_size() const { return int(pieces_.size()); }  // the model's vocabulary, without added tokens
  // Vocabulary and added tokens together (get_vocab_size(with_added_tokens=True)).
  int total_size() const {
    int n = vocab_size();
    for (const auto& a : added_)
      if (piece_id(a.content) < 0) ++n;
    return n;
  }
  // Tokenizer.token_to_id: added tokens first, then the vocabulary; -1 if unknown.
  int token_to_id(const std::string& token) const {
    for (const auto& a : added_)
      if (a.content == token) return a.id;
    return piece_id(token);
  }
  // Tokenizer.add_special_tokens for a token that is not in the file yet.
  void add_token(const std::string& content, int id) {
    if (content.empty() || id < 0) throw std::runtime_error("tokenizer: bad added token");
    for (const auto& a : added_)
      if (a.content == content) return;
    added_.push_back({content, id});
  }

  // encode(text, add_special_tokens=False).ids
  void encode(const std::string& text, std::vector<int32_t>& ids) const {
    const size_t n = text.size();
    size_t start = 0;
    for (size_t i = 0; i < n;) {
      // leftmost-longest match of the added tokens
      int best = -1;
      size_t best_len = 0;
      for (size_t a = 0; a < added_.size(); ++a) {
        const std::string& c = added_[a].content;
        if (c.size() > best_len && c.size() <= n - i && text.compare(i, c.size(), c) == 0) {
          best = int(a);
          best_len = c.size();
        }
      }
      if (best < 0) {
        ++i;
        continue;
      }
      if (i > start) segment(text.substr(start, i - start), ids);
      ids.push_back(added_[size_t(best)].id);
      i += best_len;
      start = i;
    }
    if (n > start) segment(text.substr(start), ids);
  }

 private:
  struct Added {
    std::string content;
    int id;
  };
  struct Node {
    int32_t first_child = -1, next_sibling = -1, last_child = -1, id = -1;
    uint8_t byte = 0;
  };
  struct Best {
    double score = 0;
    int32_t start = -1, id = 0;
  };

  int piece_id(const std::string& s) const {
    const auto it = piece_to_id_.find(s);
    return it == piece_to_id_.end() ? -1 : it->second;
  }

  // Byte trie of the vocabulary.  A later duplicate of a piece replaces the id of the earlier one.
  void build_trie() {
    piece_to_id_.reserve(pieces_.size() * 2);
    nodes_.reserve(pieces_.size() * 4);
    nodes_.emplace_back();
    for (int i = 0; i < 256; ++i) root_[i] = -1;
    for (size_t id = 0; id < pieces_.size(); ++id) {
      const std::string& p = pieces_[id];
      piece_to_id_[p] = int(id);
      if (p.empty()) continue;
      int node = 0;
      for (size_t k = 0; k < p.size(); ++k) {
        const uint8_t b = uint8_t(p[k]);
        int child = -1;
        if (node == 0) {
          child = root_[b];
        } else {
          for (int c = nodes_[size_t(node)].first_child; c >= 0; c = nodes_[size_t(c)].next_sibling)
            if (nodes_[size_t(c)].byte == b) {
              child = c;
              break;
            }
        }
        if (child < 0) {
          child = int(nodes_.size());
          nodes_.emplace_back();
          nodes_[size_t(child)].byte = b;
          if (node == 0) {
            root_[b] = child;
          } else {
            Node& parent = nodes_[size_t(node)];
            if (parent.last_child < 0) parent.first_child = child;
            else nodes_[size_t(parent.last_child)].next_sibling = child;
            parent.last_child = child;
          }
        }
        node = child;
      }
      nodes_[size_t(node)].id = int(id);
    }
  }

  static int char_len(unsigned char c) { return c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4; }

  // One piece of text between added tokens: Metaspace, then the Unigram model.
  void segment(const std::string& raw, std::vector<int32_t>& ids) const {
    std::string s;
    s.reserve(raw.size() + 16);
    for (char c : raw) {
      if (c == ' ') s += replacement_;
      else s.push_back(c);
    }
    const size_t size = s.size();
    if (size == 0) return;
    if (unk_id_ < 0) throw std::runtime_error("tokenizer: the model has no unk_id");
    const double unk_score = min_score_ - 10.0;
    std::vector<Best> best(size + 1);
    for (size_t at = 0; at < size;) {
      const double here = best[at].score;
      size_t mblen = size_t(char_len(static_cast<unsigned char>(s[at])));
      if (at + mblen > size) mblen = size - at;
      bool single = false;
      int node = root_[static_cast<unsigned char>(s[at])];
      for (size_t pos = at + 1; node >= 0; ++pos) {
        const Node& nd = nodes_[size_t(node)];
        if (nd.id >= 0) {
          Best& t = best[pos];
          const double cand = score_[size_t(nd.id)] + here;
          if (t.start < 0 || cand > t.score) {
            t.score = cand;
            t.start = int32_t(at);
            t.id = nd.id;
          }
          if (pos - at == mblen) single = true;
        }
        if (pos >= size) break;
        const uint8_t b = uint8_t(s[pos]);
        int child = -1;
        for (int c = nd.first_child; c >= 0; c = nodes_[size_t(c)].next_sibling)
          if (nodes_[size_t(c)].byte == b) {
            child = c;
            break;
          }
        node = child;
      }
      if (!single) {
        Best& t = best[at + mblen];
        const double cand = unk_score + here;
        if (t.start < 0 || cand > t.score) {
          t.score = cand;
          t.start = int32_t(at);
          t.id = unk_id_;
        }
      }
      at += mblen;
    }
    // Walk back; consecutive unknown characters are fused into one piece.
    struct Piece {
      size_t a, b;
      bool unk;
    };
    std::vector<Piece> rev;
    for (size_t end = size; end > 0;) {
      const Best& t = best[end];
      const size_t a = size_t(t.start);
      const bool unk = t.id == unk_id_;
      if (unk && !rev.empty() && rev.back().unk && rev.back().a == end) rev.back().a = a;
      else rev.push_back({a, end, unk});
      end = a;
    }
    for (size_t i = rev.size(); i-- > 0;) {
      const std::string piece = s.substr(rev[i].a, rev[i].b - rev[i].a);
      const int id = piece_id(piece);
      if (id >= 0) {
        ids.push_back(id);
        continue;
      }
      bool bytes = byte_fallback_;
      for (size_t k = 0; bytes && k < piece.size(); ++k) bytes = byte_id_[static_cast<unsigned char>(piece[k])] >= 0;
      if (bytes) {
        for (unsigned char c : piece) ids.push_back(byte_id_[c]);
      } else {
        ids.push_back(unk_id_);
      }
    }
  }

  std::vector<std::string> pieces_;
  std::vector<double> score_;
  std::unordered_map<std::string, int> piece_to_id_;
  std::vector<Node> nodes_;
  int root_[256];
  std::vector<Added> added_;
  std::string replacement_;
  double min_score_ = 0;
  int unk_id_ = -1;
  bool byte_fallback_ = false;
  int byte_id_[256] = {};
};

}  // namespace irn::tts
