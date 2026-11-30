// tinyinfer command line: generate text from a llama2.c checkpoint.
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include "../include/llm.hpp"
#include "../include/sampler.hpp"
#include "../include/tokenizer.hpp"
using namespace llm;

static const char* kUsage =
    "usage: tinyinfer MODEL TOKENIZER [--quant f32|q8|q4] [--steps N] [--prompt TEXT]\n"
    "                 [--temp T] [--topp P] [--seed S] [--nocache] [--ids]\n";

static int fail(const std::string& msg) {
  std::fprintf(stderr, "tinyinfer: %s\n%s", msg.c_str(), kUsage);
  return 2;
}

static bool parse_int(const char* s, long lo, long hi, long& out) {
  char* end = nullptr;
  errno = 0;
  long v = std::strtol(s, &end, 10);
  if (errno || end == s || *end || v < lo || v > hi) return false;
  out = v;
  return true;
}

static bool parse_float(const char* s, float lo, float hi, float& out) {
  char* end = nullptr;
  errno = 0;
  float v = std::strtof(s, &end);
  if (errno || end == s || *end || !(v >= lo && v <= hi)) return false;
  out = v;
  return true;
}

int main(int argc, char** argv) {
  if (argc < 3) return fail("need MODEL and TOKENIZER paths");
  Quant quant = Quant::F32;
  long steps = 128, seed = 1;
  float temp = 0.f, topp = 0.9f;
  std::string prompt;
  bool nocache = false, ids = false;
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    bool has_value = i + 1 < argc;
    if (a == "--nocache") nocache = true;
    else if (a == "--ids") ids = true;
    else if (!has_value) return fail("missing value for " + a);
    else if (a == "--quant") {
      std::string v = argv[++i];
      if (v == "f32") quant = Quant::F32;
      else if (v == "q8") quant = Quant::Q8;
      else if (v == "q4") quant = Quant::Q4;
      else return fail("unknown --quant " + v + " (use f32, q8 or q4)");
    } else if (a == "--steps") {
      if (!parse_int(argv[++i], 1, 1000000, steps)) return fail("--steps must be a whole number from 1 to 1000000");
    } else if (a == "--seed") {
      if (!parse_int(argv[++i], 0, 2147483647L, seed)) return fail("--seed must be a whole number, 0 or more");
    } else if (a == "--temp") {
      if (!parse_float(argv[++i], 0.f, 100.f, temp)) return fail("--temp must be a number from 0 to 100");
    } else if (a == "--topp") {
      if (!parse_float(argv[++i], 0.f, 1.f, topp)) return fail("--topp must be a number from 0 to 1");
    } else if (a == "--prompt") {
      prompt = argv[++i];
    } else {
      return fail("unknown option " + a);
    }
  }
  try {
    Model m = load(argv[1], quant);
    Tokenizer tk(argv[2], m.c.vocab);
    std::vector<int> prompt_tokens = tk.encode(prompt, true, false);
    if ((int)prompt_tokens.size() > m.c.seq) return fail("prompt is longer than the model's context window");
    State s;
    init_state(s, m.c);
    Rng rng((uint64_t)seed);
    if (steps > m.c.seq) steps = m.c.seq;
    int tok = prompt_tokens[0], pos = 0;
    std::vector<int> history;
    auto t0 = std::chrono::steady_clock::now();
    while (pos < steps) {
      float* logits = nullptr;
      if (!nocache) {
        logits = forward(m, s, tok, pos);
      } else {  // recompute every earlier position first, as if there were no cache
        history.resize(pos + 1);
        history[pos] = tok;
        for (int p = 0; p <= pos; ++p) logits = forward(m, s, history[p], p);
      }
      int next = pos + 1 < (int)prompt_tokens.size() ? prompt_tokens[pos + 1]
                                                     : sample(logits, m.c.vocab, temp, topp, rng);
      ++pos;
      if (next == 1 || (next == 2 && pos >= (int)prompt_tokens.size())) break;
      if (ids) std::printf("%d ", next);
      else std::fputs(tk.piece(tok, next).c_str(), stdout);
      std::fflush(stdout);
      tok = next;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const char* name = quant == Quant::F32 ? "f32" : quant == Quant::Q8 ? "q8" : "q4";
    std::fprintf(stderr, "\n[%s%s] %d tokens in %.1f ms = %.1f tok/s, weights %.1f MB\n", name,
                 nocache ? ", no cache" : "", pos, ms, pos * 1000.0 / ms, m.weight_bytes() / 1048576.0);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tinyinfer: %s\n", e.what());
    return 1;
  }
}
