// Byte-pair tokenizer reading the llama2.c tokenizer.bin format.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace llm {

struct Tokenizer {
  std::vector<std::string> vocab;
  std::vector<float> score;
  std::unordered_map<std::string, int> index;
  int32_t max_len = 0;

  Tokenizer(const char* path, int vocab_size) {
    FILE* f = std::fopen(path, "rb");
    if (!f) throw std::runtime_error(std::string("cannot open ") + path);
    struct Closer { FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    if (vocab_size < 259) throw std::runtime_error("vocab too small for byte fallback tokens");
    if (std::fread(&max_len, 4, 1, f) != 1 || max_len < 1 || max_len > 4096)
      throw std::runtime_error("bad tokenizer header");
    vocab.resize(vocab_size);
    score.resize(vocab_size);
    for (int i = 0; i < vocab_size; ++i) {
      int32_t len = 0;
      if (std::fread(&score[i], 4, 1, f) != 1 || std::fread(&len, 4, 1, f) != 1)
        throw std::runtime_error("tokenizer file is truncated");
      if (len < 0 || len > max_len) throw std::runtime_error("bad token length in tokenizer file");
      vocab[i].resize(len);
      if (len && std::fread(&vocab[i][0], 1, len, f) != (size_t)len)
        throw std::runtime_error("tokenizer file is truncated");
      index[vocab[i]] = i;
    }
  }

  std::vector<int> encode(const std::string& text, bool bos, bool eos) const {
    std::vector<int> t;
    if (bos) t.push_back(1);
    if (!text.empty()) {  // the model expects a leading space before the first word
      auto it = index.find(" ");
      if (it != index.end()) t.push_back(it->second);
    }
    // Split into UTF-8 characters; characters that are not in the vocabulary fall back to byte tokens.
    std::string buf;
    for (size_t i = 0; i < text.size(); ++i) {
      unsigned char c = text[i];
      if ((c & 0xC0) != 0x80) buf.clear();
      buf.push_back((char)c);
      bool more = i + 1 < text.size() && ((unsigned char)text[i + 1] & 0xC0) == 0x80 && buf.size() < 4;
      if (more) continue;
      auto it = index.find(buf);
      if (it != index.end()) t.push_back(it->second);
      else for (char ch : buf) t.push_back((unsigned char)ch + 3);
      buf.clear();
    }
    // Repeatedly merge the adjacent pair whose joined string has the best score.
    for (;;) {
      float best = -1e10f;
      int at = -1, merged = -1;
      for (size_t i = 0; i + 1 < t.size(); ++i) {
        auto it = index.find(vocab[t[i]] + vocab[t[i + 1]]);
        if (it != index.end() && score[it->second] > best) {
          best = score[it->second];
          at = (int)i;
          merged = it->second;
        }
      }
      if (at < 0) break;
      t[at] = merged;
      t.erase(t.begin() + at + 1);
    }
    if (eos) t.push_back(2);
    return t;
  }

  // Text for one generated token. `prev` is the token before it (the first word loses its leading space).
  std::string piece(int prev, int tok) const {
    if (tok < 0 || tok >= (int)vocab.size()) throw std::out_of_range("token id out of range");
    const std::string& p = vocab[tok];
    if (p.empty()) return "";
    unsigned v;
    const char* s = p.c_str();
    if (prev == 1 && p[0] == ' ') ++s;
    if (p.size() == 6 && std::sscanf(s, "<0x%02X>", &v) == 1) return std::string(1, (char)v);
    return s;
  }
};

}  // namespace llm
