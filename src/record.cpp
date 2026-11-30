// tinyrecord MODEL TOKENIZER > gens.json
// Greedy generations from the engine, one per prompt per weight format, with the time each token took.
// The site replays these recordings.
#include <chrono>
#include "../include/llm.hpp"
#include "../include/sampler.hpp"
#include "../include/tokenizer.hpp"
using namespace llm;

static std::string json_escape(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    if (c == '"') o += "\\\"";
    else if (c == '\\') o += "\\\\";
    else if (c == '\n') o += "\\n";
    else if (c < 32) {
      char b[8];
      std::snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else o += (char)c;
  }
  return o;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: tinyrecord MODEL TOKENIZER > gens.json\n");
    return 2;
  }
  try {
    const char* prompts[] = {"Once upon a time", "Tom and Sue went to the park", "The dragon was very sad because",
                             "Lily found a little blue box"};
    const Quant qs[3] = {Quant::F32, Quant::Q8, Quant::Q4};
    const char* names[3] = {"f32", "q8", "q4"};
    std::vector<Model> models;
    for (Quant q : qs) models.push_back(load(argv[1], q));
    const Config& c = models[0].c;
    Tokenizer tk(argv[2], c.vocab);
    const int steps = 120;
    std::printf("{\"steps\": %d, \"kv_bytes_per_token\": %d, \"runs\": [\n", steps, 2 * c.layers * c.kv_dim() * 4);
    bool first_run = true;
    for (const char* prompt : prompts) {
      for (int k = 0; k < 3; ++k) {
        std::vector<int> pt = tk.encode(prompt, true, false);
        State s;
        init_state(s, c);
        int tok = pt[0], pos = 0;
        std::string pieces, times, ids;
        while (pos < steps) {
          auto t0 = std::chrono::steady_clock::now();
          float* lg = forward(models[k], s, tok, pos);
          double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          int next = pos + 1 < (int)pt.size() ? pt[pos + 1] : argmax(lg, c.vocab);
          ++pos;
          if (next == 1 || next == 2) break;
          bool from_prompt = pos < (int)pt.size();
          pieces += std::string(pieces.empty() ? "" : ",") + "[\"" + json_escape(tk.piece(tok, next)) + "\"," +
                    (from_prompt ? "1" : "0") + "]";
          char b[32];
          std::snprintf(b, sizeof b, "%s%.2f", times.empty() ? "" : ",", dt);
          times += b;
          ids += (ids.empty() ? "" : ",") + std::to_string(next);
          tok = next;
        }
        std::printf("%s {\"prompt\": \"%s\", \"quant\": \"%s\", \"tokens\": [%s], \"ms\": [%s], \"ids\": [%s]}",
                    first_run ? "" : ",\n", json_escape(prompt).c_str(), names[k], pieces.c_str(), times.c_str(),
                    ids.c_str());
        first_run = false;
      }
    }
    std::printf("\n]}\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tinyrecord: %s\n", e.what());
    return 1;
  }
}
