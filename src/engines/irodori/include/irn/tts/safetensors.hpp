// irodori: reader for safetensors files (the Irodori-TTS checkpoint).
// Clean-room implementation, no third-party code.
//
// Format: 8 bytes header length (little endian), a JSON header {name: {dtype, shape, data_offsets}} whose
// "__metadata__" member is a dictionary of strings, then the tensor data.  The file is mapped read-only and the
// tensors are views into the mapping (no copy; a tensor may start at any alignment).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include "../core.hpp"
#include "../dit.hpp"
#include "json.hpp"

namespace irn::tts {

// A whole file mapped read-only.
class FileMap {
 public:
  const uint8_t* data = nullptr;
  size_t size = 0;

#ifdef __EMSCRIPTEN__
  // The worker streams the model directly into an allocation kept alive for the engine lifetime.
  inline static const uint8_t* model = nullptr;
  inline static size_t model_bytes = 0;
#endif
  explicit FileMap(const std::string& path) {
#ifdef __EMSCRIPTEN__
    if (!model || path != "/model.irn") throw std::runtime_error("missing Wasm model");
    data = model;
    size = model_bytes;
#elif defined(_WIN32)
    std::wstring wp(path.size() + 1, L'\0');
    if (!MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wp.data(), int(wp.size())))
      throw std::runtime_error("cannot open " + path);
    file_ = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file_ == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
    LARGE_INTEGER n;
    if (!GetFileSizeEx(file_, &n) || n.QuadPart <= 0) {
      CloseHandle(file_);
      throw std::runtime_error("cannot read the size of " + path);
    }
    size = size_t(n.QuadPart);
    map_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
    void* p = map_ ? MapViewOfFile(map_, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (!p) {
      if (map_) CloseHandle(map_);
      CloseHandle(file_);
      throw std::runtime_error("cannot map " + path);
    }
    data = static_cast<const uint8_t*>(p);
#else
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
      close(fd);
      throw std::runtime_error("cannot read the size of " + path);
    }
    size = size_t(st.st_size);
#if defined(__APPLE__)
    const int sharing = MAP_SHARED;  // release_pages (msync) works on a shared mapping only
#else
    const int sharing = MAP_PRIVATE;
#endif
    void* p = mmap(nullptr, size, PROT_READ, sharing, fd, 0);
    close(fd);
    if (p == MAP_FAILED) throw std::runtime_error("cannot map " + path);
    data = static_cast<const uint8_t*>(p);
#endif
  }
  FileMap(const FileMap&) = delete;
  FileMap& operator=(const FileMap&) = delete;
  // macOS only: drops the pages that were read through the mapping from the resident memory of the process.
  // They would otherwise stay counted after the weights were copied to their own place (4.4 GB for pdd2; not
  // swapped, but a 16 GB Mac then shows 9 to 10 GB in use).  The mapping stays valid: a later read loads the
  // page again.  Nothing happens on the other systems.
  void release_pages() const {
#if defined(__APPLE__)
    msync(const_cast<uint8_t*>(data), size, MS_INVALIDATE);
#endif
  }
  ~FileMap() {
#if defined(_WIN32)
    UnmapViewOfFile(data);
    CloseHandle(map_);
    CloseHandle(file_);
#elif !defined(__EMSCRIPTEN__)
    munmap(const_cast<uint8_t*>(data), size);
#endif
  }

 private:
#if defined(_WIN32)
  HANDLE file_ = INVALID_HANDLE_VALUE, map_ = nullptr;
#endif
};

struct SafeEntry {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t begin = 0, end = 0;  // offsets into the data section
  size_t numel() const {
    size_t n = 1;
    for (int64_t s : shape) n *= size_t(s);
    return n;
  }
};

// The header alone (irn_probe_model reads nothing else).
struct SafeHeader {
  std::map<std::string, SafeEntry> entries;
  std::map<std::string, std::string> metadata;
  uint64_t data_offset = 0;

  bool has(const std::string& name) const { return entries.count(name) != 0; }
  bool has_prefix(const std::string& prefix) const {
    const auto it = entries.lower_bound(prefix);
    return it != entries.end() && it->first.compare(0, prefix.size(), prefix) == 0;
  }
  const SafeEntry& entry(const std::string& name) const {
    const auto it = entries.find(name);
    if (it == entries.end()) throw std::runtime_error("the model has no tensor \"" + name + "\"");
    return it->second;
  }

  void parse(const char* json, size_t json_size, uint64_t file_size) {
    const Json root = Json::parse(json, json_size);
    if (!root.is_object()) throw std::runtime_error("safetensors: the header is not an object");
    data_offset = 8 + uint64_t(json_size);
    for (size_t i = 0; i < root.keys.size(); ++i) {
      const std::string& name = root.keys[i];
      const Json& v = root.vals[i];
      if (name == "__metadata__") {
        if (v.is_object())
          for (size_t k = 0; k < v.keys.size(); ++k)
            if (v.vals[k].is_string()) metadata[v.keys[k]] = v.vals[k].str;
        continue;
      }
      SafeEntry e;
      e.dtype = v.string("dtype");
      const Json* shape = v.find("shape");
      const Json* off = v.find("data_offsets");
      if (!shape || !shape->is_array() || !off || !off->is_array() || off->arr.size() != 2)
        throw std::runtime_error("safetensors: bad entry " + name);
      for (const Json& s : shape->arr) {
        if (!s.is_number() || s.num < 0) throw std::runtime_error("safetensors: bad shape of " + name);
        e.shape.push_back(int64_t(s.num));
      }
      e.begin = uint64_t(off->arr[0].num);
      e.end = uint64_t(off->arr[1].num);
      if (e.end < e.begin || data_offset + e.end > file_size) throw std::runtime_error("safetensors: bad offsets of " + name);
      entries[name] = std::move(e);
    }
  }

  // Reads only the first bytes of the file.
  static SafeHeader read(const std::string& path) {
    FILE* fp = irn::fopen_utf8(path, "rb");
    if (!fp) throw std::runtime_error("cannot open " + path);
    const int64_t total = irn::file_size(fp);
    uint8_t len8[8];
    uint64_t len = 0;
    if (total < 8 || std::fread(len8, 1, 8, fp) != 8) {
      std::fclose(fp);
      throw std::runtime_error("not a safetensors file: " + path);
    }
    for (int i = 7; i >= 0; --i) len = (len << 8) | len8[i];
    if (len < 2 || len > (uint64_t(100) << 20) || 8 + len > uint64_t(total)) {
      std::fclose(fp);
      throw std::runtime_error("not a safetensors file: " + path);
    }
    std::string json(size_t(len), '\0');
    const size_t got = std::fread(json.data(), 1, size_t(len), fp);
    std::fclose(fp);
    if (got != size_t(len)) throw std::runtime_error("cannot read " + path);
    SafeHeader h;
    h.parse(json.data(), json.size(), uint64_t(total));
    return h;
  }
};

class SafeTensors {
 public:
  SafeHeader header;

  explicit SafeTensors(const std::string& path) : map_(path) {
    uint64_t len = 0;
    if (map_.size < 8) throw std::runtime_error("not a safetensors file: " + path);
    for (int i = 7; i >= 0; --i) len = (len << 8) | map_.data[i];
    if (len < 2 || 8 + len > map_.size) throw std::runtime_error("not a safetensors file: " + path);
    header.parse(reinterpret_cast<const char*>(map_.data) + 8, size_t(len), map_.size);
#ifdef __EMSCRIPTEN__
    if (header.metadata["irn_layout"] != "wasm-q8-v1")
      throw std::runtime_error("incompatible model.irn format; run prepare.py again");
#endif
  }

  bool has(const std::string& name) const { return header.has(name); }
  void release_pages() const { map_.release_pages(); }
  const std::vector<int64_t>& shape(const std::string& name) const { return header.entry(name).shape; }

  // float32 tensor as a view into the file (any alignment).
  DitTensor f32(const std::string& name) const {
    const SafeEntry& e = header.entry(name);
    if (e.dtype != "F32" || e.end - e.begin != uint64_t(e.numel()) * 4)
      throw std::runtime_error("the tensor \"" + name + "\" is not float32");
    DitTensor t;
    t.data = reinterpret_cast<const float*>(map_.data + header.data_offset + e.begin);
    t.shape = e.shape;
    return t;
  }
  DitTensor matrix(const std::string& name) const {
#ifdef __EMSCRIPTEN__
    const auto& e = header.entry(name);
    if (e.dtype == "I8") {
      if (e.shape.size() != 2 || e.end - e.begin != e.numel())
        throw std::runtime_error("invalid Q8 matrix " + name);
      const auto scale = f32("irn_scale." + name);
      if (scale.shape != std::vector<int64_t>{e.shape[0]}) throw std::runtime_error("invalid Q8 scale " + name);
      DitTensor t;
      t.shape = e.shape;
      t.q8 = reinterpret_cast<const int8_t*>(map_.data + header.data_offset + e.begin);
      t.scale = scale.data;
      return t;
    }
#endif
    return f32(name);
  }
  // Copy of a float32 tensor (aligned).
  std::vector<float> floats(const std::string& name) const {
    const DitTensor t = f32(name);
    std::vector<float> v(header.entry(name).numel());
    if (!v.empty()) std::memcpy(v.data(), t.data, v.size() * sizeof(float));
    return v;
  }
  // Integer tensor (I8 / U8 / BOOL / I16 / I32 / I64) converted to int64.
  std::vector<int64_t> integers(const std::string& name) const {
    const SafeEntry& e = header.entry(name);
    const uint8_t* p = map_.data + header.data_offset + e.begin;
    const size_t n = e.numel();
    size_t width = 0;
    if (e.dtype == "I8" || e.dtype == "U8" || e.dtype == "BOOL") width = 1;
    else if (e.dtype == "I16") width = 2;
    else if (e.dtype == "I32") width = 4;
    else if (e.dtype == "I64") width = 8;
    if (!width || e.end - e.begin != uint64_t(n) * width)
      throw std::runtime_error("the tensor \"" + name + "\" is not an integer tensor");
    std::vector<int64_t> v(n);
    for (size_t i = 0; i < n; ++i) {
      if (e.dtype == "I8") {
        v[i] = int8_t(p[i]);
      } else if (width == 1) {
        v[i] = p[i];
      } else if (width == 2) {
        int16_t x;
        std::memcpy(&x, p + i * 2, 2);
        v[i] = x;
      } else if (width == 4) {
        int32_t x;
        std::memcpy(&x, p + i * 4, 4);
        v[i] = x;
      } else {
        std::memcpy(&v[i], p + i * 8, 8);
      }
    }
    return v;
  }
  // Every float32 tensor (also packed Q8 matrices on Wasm) whose name starts with one of the prefixes; `strip` characters are removed from the
  // front of the names; a tensor named `skip` (full name) is left out.
  DitWeights subset(const std::vector<std::string>& prefixes, size_t strip = 0, const std::string& skip = {}) const {
    DitWeights w;
    for (const auto& kv : header.entries) {
      if (kv.first == skip) continue;
      for (const std::string& p : prefixes)
        if (kv.first.compare(0, p.size(), p) == 0) {
          if (kv.second.dtype == "F32") w[kv.first.substr(strip)] = f32(kv.first);
#ifdef __EMSCRIPTEN__
          if (kv.second.dtype == "I8") w[kv.first.substr(strip)] = matrix(kv.first);
#endif
          break;
        }
    }
    return w;
  }

 private:
  FileMap map_;
};

}  // namespace irn::tts
