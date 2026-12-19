// irodori: UTF-8 <-> code points, NFKC, and the text normalization of Irodori-TTS
// (irodori_tts/text_normalization.py).
// Clean-room implementation, no third-party code.  NFKC follows the algorithm of the Unicode standard with
// tables generated from Python's unicodedata (nfkc_data.hpp), so the result equals
// `unicodedata.normalize("NFKC", s)` of that Python version.
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "nfkc_data.hpp"

namespace irn::tts {

using U32 = std::u32string;

// Invalid bytes are an error (the API takes UTF-8 only).
inline U32 utf8_decode(const std::string& s) {
  U32 out;
  out.reserve(s.size());
  const size_t n = s.size();
  for (size_t i = 0; i < n;) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    uint32_t cp;
    int len;
    if (c < 0x80) {
      cp = c;
      len = 1;
    } else if (c >= 0xC2 && c < 0xE0) {
      cp = c & 0x1F;
      len = 2;
    } else if (c >= 0xE0 && c < 0xF0) {
      cp = c & 0x0F;
      len = 3;
    } else if (c >= 0xF0 && c < 0xF5) {
      cp = c & 0x07;
      len = 4;
    } else {
      throw std::runtime_error("text is not valid UTF-8");
    }
    if (i + size_t(len) > n) throw std::runtime_error("text is not valid UTF-8");
    for (int k = 1; k < len; ++k) {
      const unsigned char d = static_cast<unsigned char>(s[i + size_t(k)]);
      if ((d & 0xC0) != 0x80) throw std::runtime_error("text is not valid UTF-8");
      cp = (cp << 6) | (d & 0x3F);
    }
    if ((len == 3 && cp < 0x800) || (len == 4 && (cp < 0x10000 || cp > 0x10FFFF)) || (cp >= 0xD800 && cp < 0xE000))
      throw std::runtime_error("text is not valid UTF-8");
    out.push_back(char32_t(cp));
    i += size_t(len);
  }
  return out;
}

inline void utf8_append(std::string& s, uint32_t c) {
  if (c < 0x80) {
    s.push_back(char(c));
  } else if (c < 0x800) {
    s.push_back(char(0xC0 | (c >> 6)));
    s.push_back(char(0x80 | (c & 0x3F)));
  } else if (c < 0x10000) {
    s.push_back(char(0xE0 | (c >> 12)));
    s.push_back(char(0x80 | ((c >> 6) & 0x3F)));
    s.push_back(char(0x80 | (c & 0x3F)));
  } else {
    s.push_back(char(0xF0 | (c >> 18)));
    s.push_back(char(0x80 | ((c >> 12) & 0x3F)));
    s.push_back(char(0x80 | ((c >> 6) & 0x3F)));
    s.push_back(char(0x80 | (c & 0x3F)));
  }
}

inline std::string utf8_encode(const U32& s) {
  std::string out;
  out.reserve(s.size() * 3);
  for (char32_t c : s) utf8_append(out, uint32_t(c));
  return out;
}

// Python's str.isspace for one character (what str.strip removes).
inline bool is_space(char32_t c) {
  if (c < 0x80) return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20);
  return c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 ||
         c == 0x202F || c == 0x205F || c == 0x3000;
}

inline U32 strip(const U32& s) {
  size_t a = 0, b = s.size();
  while (a < b && is_space(s[a])) ++a;
  while (b > a && is_space(s[b - 1])) --b;
  return s.substr(a, b - a);
}

// ---------------------------------------------------------------------------------------------------- NFKC

namespace nfkc {

constexpr uint32_t kSBase = 0xAC00, kLBase = 0x1100, kVBase = 0x1161, kTBase = 0x11A7;
constexpr uint32_t kLCount = 19, kVCount = 21, kTCount = 28, kNCount = kVCount * kTCount, kSCount = kLCount * kNCount;

inline int combining_class(uint32_t c) {
  if (c < 0x300) return 0;
  int lo = 0, hi = kCccCount - 1;
  while (lo <= hi) {
    const int mid = (lo + hi) / 2;
    if (kCcc[mid][0] == c) return int(kCcc[mid][1]);
    if (kCcc[mid][0] < c) lo = mid + 1;
    else hi = mid - 1;
  }
  return 0;
}

inline void decompose(uint32_t c, std::vector<uint32_t>& out) {
  if (c < 0xA0) {
    out.push_back(c);
    return;
  }
  if (c >= kSBase && c < kSBase + kSCount) {
    const uint32_t s = c - kSBase;
    out.push_back(kLBase + s / kNCount);
    out.push_back(kVBase + (s % kNCount) / kTCount);
    if (s % kTCount) out.push_back(kTBase + s % kTCount);
    return;
  }
  int lo = 0, hi = kDecompCount - 1;
  while (lo <= hi) {
    const int mid = (lo + hi) / 2;
    if (kDecompIndex[mid][0] == c) {
      for (uint32_t i = kDecompIndex[mid][1]; i < kDecompIndex[mid + 1][1]; ++i) out.push_back(kDecompPool[i]);
      return;
    }
    if (kDecompIndex[mid][0] < c) lo = mid + 1;
    else hi = mid - 1;
  }
  out.push_back(c);
}

// The primary composite of (a, b), or 0.
inline uint32_t compose_pair(uint32_t a, uint32_t b) {
  int lo = 0, hi = kComposeCount - 1;
  while (lo <= hi) {
    const int mid = (lo + hi) / 2;
    const uint32_t* e = kCompose[mid];
    if (e[0] == a && e[1] == b) return e[2];
    if (e[0] < a || (e[0] == a && e[1] < b)) lo = mid + 1;
    else hi = mid - 1;
  }
  return 0;
}

}  // namespace nfkc

inline U32 nfkc_normalize(const U32& in) {
  using namespace nfkc;
  bool plain = true;
  for (char32_t c : in)
    if (c >= 0xA0) {
      plain = false;
      break;
    }
  if (plain) return in;
  // 1. compatibility decomposition, 2. canonical ordering
  std::vector<uint32_t> d;
  d.reserve(in.size() + 16);
  for (char32_t c : in) decompose(uint32_t(c), d);
  std::vector<uint8_t> cc(d.size());
  for (size_t i = 0; i < d.size(); ++i) cc[i] = uint8_t(combining_class(d[i]));
  for (size_t i = 1; i < d.size(); ++i) {
    if (cc[i] == 0) continue;
    size_t j = i;
    while (j > 0 && cc[j - 1] > cc[j]) {  // cc[j - 1] != 0 follows from > cc[j] >= 1
      std::swap(cc[j - 1], cc[j]);
      std::swap(d[j - 1], d[j]);
      --j;
    }
  }
  // 3. canonical composition (the same walk as CPython's nfc_nfkc)
  const size_t n = d.size();
  std::vector<uint8_t> skipped(n, 0);
  U32 out;
  out.reserve(n);
  for (size_t i = 0; i < n;) {
    if (skipped[i]) {
      ++i;
      continue;
    }
    uint32_t code = d[i];
    if (code >= kLBase && code < kLBase + kLCount && i + 1 < n && d[i + 1] >= kVBase && d[i + 1] < kVBase + kVCount) {
      const uint32_t l = code - kLBase, v = d[i + 1] - kVBase;
      code = kSBase + (l * kVCount + v) * kTCount;
      i += 2;
      if (i < n && d[i] > kTBase && d[i] < kTBase + kTCount) {
        code += d[i] - kTBase;
        ++i;
      }
      out.push_back(char32_t(code));
      continue;
    }
    int comb = 0;
    for (size_t i1 = i + 1; i1 < n;) {
      const int comb1 = cc[i1];
      if (comb) {
        if (comb1 == 0) break;
        if (comb >= comb1) {  // blocked
          ++i1;
          continue;
        }
      }
      const uint32_t c = skipped[i1] ? 0 : compose_pair(code, d[i1]);
      if (c == 0) {
        if (comb1 == 0) break;
        comb = comb1;
        ++i1;
        continue;
      }
      code = c;
      skipped[i1] = 1;
      ++i1;
    }
    out.push_back(char32_t(code));
    ++i;
  }
  return out;
}

// ------------------------------------------------------------------------------- text normalization

namespace detail {

inline void replace_all(U32& s, const U32& from, const U32& to) {
  if (from.empty()) return;
  size_t pos = 0;
  while ((pos = s.find(from, pos)) != U32::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
}

inline bool in_set(char32_t c, const char32_t* set) {
  for (; *set; ++set)
    if (*set == c) return true;
  return false;
}

inline U32 strip_outer_brackets(U32 text) {
  static const char32_t open[] = U"\u300C\u300E\uFF08\u3010(", close[] = U"\u300D\u300F\uFF09\u3011)";
  while (text.size() >= 2) {
    const char32_t a = text.front(), b = text.back();
    int which = -1;
    for (int i = 0; open[i]; ++i)
      if (open[i] == a) which = i;
    if (which < 0 || close[which] != b) break;
    int depth = 0;
    bool all = true;
    for (size_t i = 0; i < text.size(); ++i) {
      if (text[i] == a) ++depth;
      else if (text[i] == b) --depth;
      if (depth == 0 && i + 1 < text.size()) {
        all = false;
        break;
      }
    }
    if (!(all && depth == 0)) break;
    text = text.substr(1, text.size() - 2);
  }
  return text;
}

inline U32 decimal(size_t v) {
  U32 s;
  do {
    s.insert(s.begin(), char32_t(U'0' + v % 10));
    v /= 10;
  } while (v);
  return s;
}

}  // namespace detail

// Where the next complete annotation tag ("[...]" without brackets inside, or "<...>" without angle brackets
// inside) starts at or after `from`; `end` receives the position after it.  npos if there is none.
inline size_t find_tag(const U32& s, size_t from, size_t& end) {
  for (size_t i = from; i < s.size(); ++i) {
    const char32_t c = s[i];
    if (c != U'[' && c != U'<') continue;
    const char32_t o = c, cl = c == U'[' ? U']' : U'>';
    for (size_t j = i + 1; j < s.size(); ++j) {
      if (s[j] == cl) {
        end = j + 1;
        return i;
      }
      if (s[j] == o) break;
    }
  }
  return U32::npos;
}

// normalize_text(text, preserve_tags=True): complete tags are kept verbatim.
inline U32 normalize_text(U32 text) {
  using detail::replace_all;
  std::vector<U32> tags;
  char32_t marker = 0xE000;
  while (text.find(marker) != U32::npos) ++marker;
  {
    U32 out;
    size_t pos = 0, end = 0;
    for (;;) {
      const size_t at = find_tag(text, pos, end);
      if (at == U32::npos) break;
      out.append(text, pos, at - pos);
      out.push_back(marker);
      out += detail::decimal(tags.size());
      out.push_back(marker);
      tags.push_back(text.substr(at, end - at));
      pos = end;
    }
    out.append(text, pos, U32::npos);
    text.swap(out);
  }
  replace_all(text, U"\t", U" ");
  replace_all(text, U"\\[n\\]", U"");
  replace_all(text, U"[n]", U"");
  replace_all(text, U"\u3000", U" ");
  replace_all(text, U"\uFF1F", U"?");
  replace_all(text, U"\uFF01", U"!");
  replace_all(text, U"\u2665", U"\u2661");
  replace_all(text, U"\u25CF", U"\u25CB");
  replace_all(text, U"\u25EF", U"\u25CB");
  replace_all(text, U"\u3007", U"\u25CB");
  {
    static const char32_t drop1[] = U"\u25BC\u2640\u2642\u300A\u300B\u226A\u226B\u2460\u2461\u2462\u2463\u2464\u2465";
    static const char32_t hyphen[] = U"\u02D7\u2010\u2011\u2012\u2043\u2212";
    static const char32_t dash[] = U"\u2015\u2E3A\u2E3B";
    static const char32_t drop2[] = U"\u23AF\u23E4\u2500\u2501";
    static const char32_t wave[] = U"\uFF5E\u301C";
    U32 out;
    out.reserve(text.size());
    for (char32_t c : text) {  // the five character classes are disjoint, so one pass equals five
      if (detail::in_set(c, drop1) || detail::in_set(c, drop2)) continue;
      if (detail::in_set(c, hyphen)) c = U'-';
      else if (detail::in_set(c, dash)) c = 0x2014;
      else if (detail::in_set(c, wave)) c = 0x30FC;
      out.push_back(c);
    }
    text.swap(out);
    out.clear();
    for (size_t i = 0; i < text.size();) {  // three or more ellipses -> two
      size_t j = i;
      while (j < text.size() && text[j] == 0x2026) ++j;
      if (j - i >= 3) {
        out.append(2, char32_t(0x2026));
        i = j;
      } else if (j > i) {
        out.append(text, i, j - i);
        i = j;
      } else {
        out.push_back(text[i++]);
      }
    }
    text.swap(out);
  }
  text = detail::strip_outer_brackets(std::move(text));
  text = nfkc_normalize(text);
  replace_all(text, U"...", U"\u2026");
  replace_all(text, U"..", U"\u2026");
  for (size_t i = 0; i < tags.size(); ++i) {
    U32 key(1, marker);
    key += detail::decimal(i);
    key.push_back(marker);
    replace_all(text, key, tags[i]);
  }
  return text;
}

}  // namespace irn::tts
