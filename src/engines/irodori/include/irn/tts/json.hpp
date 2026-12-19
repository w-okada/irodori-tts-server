// irodori: a small JSON reader (tokenizer.json, the safetensors header, the model configuration).
// Clean-room implementation, no third-party code.  Reads UTF-8 text into a tree; nothing is written.
// Numbers are kept as double (integers up to 2^53 are exact); strings are UTF-8 with the escapes resolved.
#pragma once
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace irn::tts {

class Json {
 public:
  enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool b = false;
  double num = 0;
  std::string str;
  std::vector<Json> arr;
  std::vector<std::string> keys;  // object: member names in file order
  std::vector<Json> vals;         // object: member values (same order)

  bool is_null() const { return type == Type::Null; }
  bool is_string() const { return type == Type::String; }
  bool is_number() const { return type == Type::Number; }
  bool is_object() const { return type == Type::Object; }
  bool is_array() const { return type == Type::Array; }

  // Member of an object, or nullptr (also when this is not an object).
  const Json* find(const std::string& key) const {
    if (type != Type::Object) return nullptr;
    for (size_t i = 0; i < keys.size(); ++i)
      if (keys[i] == key) return &vals[i];
    return nullptr;
  }
  const Json& at(const std::string& key) const {
    const Json* v = find(key);
    if (!v) throw std::runtime_error("json: missing key \"" + key + "\"");
    return *v;
  }
  double number(const std::string& key, double def) const {
    const Json* v = find(key);
    return v && v->type == Type::Number ? v->num : def;
  }
  // The number if it is finite (bool and non-numbers give `def`).
  int64_t integer(const std::string& key, int64_t def) const {
    const Json* v = find(key);
    return v && v->type == Type::Number && std::isfinite(v->num) ? int64_t(v->num) : def;
  }
  std::string string(const std::string& key, const std::string& def = {}) const {
    const Json* v = find(key);
    return v && v->type == Type::String ? v->str : def;
  }
  bool truthy(const std::string& key, bool def = false) const {
    const Json* v = find(key);
    if (!v) return def;
    switch (v->type) {
      case Type::Null: return false;
      case Type::Bool: return v->b;
      case Type::Number: return v->num != 0;
      case Type::String: return !v->str.empty();
      case Type::Array: return !v->arr.empty();
      default: return !v->keys.empty();
    }
  }

  static Json parse(const char* text, size_t size) {
    Parser p{text, text + size, 0};
    Json v;
    p.value(v);
    p.space();
    if (p.cur != p.end) p.fail("trailing characters");
    return v;
  }
  static Json parse(const std::string& s) { return parse(s.data(), s.size()); }

 private:
  struct Parser {
    const char* cur;
    const char* end;
    int depth;

    [[noreturn]] void fail(const char* what) const { throw std::runtime_error(std::string("json: ") + what); }
    void space() {
      while (cur < end && (*cur == ' ' || *cur == '\n' || *cur == '\r' || *cur == '\t')) ++cur;
    }
    void expect(const char* word) {
      const size_t n = std::strlen(word);
      if (size_t(end - cur) < n || std::memcmp(cur, word, n) != 0) fail("unexpected token");
      cur += n;
    }
    unsigned hex4() {
      if (end - cur < 4) fail("bad \\u escape");
      unsigned v = 0;
      for (int i = 0; i < 4; ++i) {
        const char c = *cur++;
        v <<= 4;
        if (c >= '0' && c <= '9') v |= unsigned(c - '0');
        else if (c >= 'a' && c <= 'f') v |= unsigned(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= unsigned(c - 'A' + 10);
        else fail("bad \\u escape");
      }
      return v;
    }
    static void utf8(std::string& s, uint32_t c) {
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
    void string(std::string& s) {
      ++cur;  // opening quote
      for (;;) {
        const char* run = cur;
        while (cur < end && *cur != '"' && *cur != '\\') ++cur;
        s.append(run, cur);
        if (cur >= end) fail("unterminated string");
        if (*cur++ == '"') return;
        if (cur >= end) fail("unterminated string");
        const char c = *cur++;
        switch (c) {
          case '"': s.push_back('"'); break;
          case '\\': s.push_back('\\'); break;
          case '/': s.push_back('/'); break;
          case 'b': s.push_back('\b'); break;
          case 'f': s.push_back('\f'); break;
          case 'n': s.push_back('\n'); break;
          case 'r': s.push_back('\r'); break;
          case 't': s.push_back('\t'); break;
          case 'u': {
            uint32_t u = hex4();
            if (u >= 0xD800 && u < 0xDC00 && end - cur >= 6 && cur[0] == '\\' && cur[1] == 'u') {
              cur += 2;
              const uint32_t lo = hex4();
              if (lo >= 0xDC00 && lo < 0xE000) u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
              else fail("bad surrogate pair");
            }
            utf8(s, u);
            break;
          }
          default: fail("bad escape");
        }
      }
    }
    // strtod reads the decimal point of the current C locale; the text always has '.'.
    double number() {
      const char* b = cur;
      if (cur < end && (*cur == '-' || *cur == '+')) ++cur;
      while (cur < end && ((*cur >= '0' && *cur <= '9') || *cur == '.' || *cur == 'e' || *cur == 'E' || *cur == '-' ||
                           *cur == '+'))
        ++cur;
      if (cur == b) fail("bad number");
      std::string t(b, cur);
      const struct lconv* lc = std::localeconv();
      if (lc && lc->decimal_point && lc->decimal_point[0] && lc->decimal_point[0] != '.')
        for (char& c : t)
          if (c == '.') c = lc->decimal_point[0];
      char* stop = nullptr;
      const double v = std::strtod(t.c_str(), &stop);
      if (stop != t.c_str() + t.size()) fail("bad number");
      return v;
    }
    void value(Json& v) {
      if (++depth > 256) fail("nested too deeply");
      space();
      if (cur >= end) fail("unexpected end");
      switch (*cur) {
        case '{':
          v.type = Type::Object;
          ++cur;
          space();
          if (cur < end && *cur == '}') {
            ++cur;
            break;
          }
          for (;;) {
            space();
            if (cur >= end || *cur != '"') fail("object key expected");
            v.keys.emplace_back();
            string(v.keys.back());
            space();
            if (cur >= end || *cur++ != ':') fail("':' expected");
            v.vals.emplace_back();
            value(v.vals.back());
            space();
            if (cur < end && *cur == ',') {
              ++cur;
              continue;
            }
            if (cur < end && *cur == '}') {
              ++cur;
              break;
            }
            fail("',' or '}' expected");
          }
          break;
        case '[':
          v.type = Type::Array;
          ++cur;
          space();
          if (cur < end && *cur == ']') {
            ++cur;
            break;
          }
          for (;;) {
            v.arr.emplace_back();
            value(v.arr.back());
            space();
            if (cur < end && *cur == ',') {
              ++cur;
              continue;
            }
            if (cur < end && *cur == ']') {
              ++cur;
              break;
            }
            fail("',' or ']' expected");
          }
          break;
        case '"':
          v.type = Type::String;
          string(v.str);
          break;
        case 't':
          expect("true");
          v.type = Type::Bool;
          v.b = true;
          break;
        case 'f':
          expect("false");
          v.type = Type::Bool;
          break;
        case 'n':
          expect("null");
          break;
        default:
          v.type = Type::Number;
          v.num = number();
      }
      --depth;
    }
  };
};

}  // namespace irn::tts
