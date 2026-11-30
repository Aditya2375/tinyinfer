// Tests. Needs model/ (make fetch). Golden outputs in tests/golden/ were produced by Karpathy's run.c
// (llama2.c commit 350e04f, greedy, 200 steps) from the same checkpoint, so they pin the engine to an
// independent implementation.
#include <cstdio>
#include <fstream>
#include <sstream>
#include "../include/llm.hpp"
#include "../include/sampler.hpp"
#include "../include/tokenizer.hpp"
using namespace llm;

static int fails = 0;
#define CHECK(c)                                                    \
  do {                                                              \
    if (!(c)) {                                                     \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);      \
      ++fails;                                                      \
    }                                                               \
  } while (0)

static const char* kModel = "model/stories15M.bin";
static const char* kTok = "model/tokenizer.bin";

static std::string slurp(const std::string& p) {
  std::ifstream f(p);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

static std::string rstrip(std::string s) {
  while (!s.empty() && isspace((unsigned char)s.back())) s.pop_back();
  return s;
}

static std::string generate(const Model& m, const Tokenizer& tk, const std::string& prompt, int steps) {
  std::vector<int> pt = tk.encode(prompt, true, false);
  State s;
  init_state(s, m.c);
  int tok = pt[0], pos = 0;
  std::string out;
  while (pos < steps) {
    float* lg = forward(m, s, tok, pos);
    int next = pos + 1 < (int)pt.size() ? pt[pos + 1] : argmax(lg, m.c.vocab);
    ++pos;
    if (next == 1 || (next == 2 && pos >= (int)pt.size())) break;
    out += tk.piece(tok, next);
    tok = next;
  }
  return out;
}

static uint32_t lcg = 12345;
static float rnd() {  // deterministic noise in [-1, 1)
  lcg = lcg * 1664525u + 1013904223u;
  return ((lcg >> 8) / 16777216.f) * 2.f - 1.f;
}

template <class F>
static bool throws(F f) {
  try {
    f();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

static void test_quant() {
  const int R = 256, C = 288;
  std::vector<float> w(R * C);
  for (auto& x : w) x = rnd() * 0.7f;
  for (Quant q : {Quant::Q8, Quant::Q4}) {
    Mat m = make_mat(w.data(), R, C, q);
    const int gs = m.gs, ng = C / gs;
    const int qmax = q == Quant::Q8 ? 127 : 7;
    double worst = 0;  // each weight must land within half a quantisation step of the original
    for (int r = 0; r < R; ++r) {
      for (int g = 0; g < ng; ++g) {
        for (int k = 0; k < gs; ++k) {
          size_t idx = (size_t)r * C + g * gs + k;
          float s = m.scale[r * ng + g];
          int v = q == Quant::Q8 ? m.i8[idx] : ((idx & 1) ? (m.i4[idx >> 1] >> 4) : (m.i4[idx >> 1] & 15)) - 8;
          CHECK(std::abs(v) <= qmax);
          worst = std::max(worst, (double)std::fabs(v * s - w[idx]) / s);
        }
      }
    }
    CHECK(worst <= 0.5001);
    // The quantised matrix-vector product stays close to fp32, and is not secretly identical to it.
    std::vector<float> x(C), a(R), b(R);
    for (auto& v : x) v = rnd();
    Scratch sc;
    Mat f = make_mat(w.data(), R, C, Quant::F32);
    matvec(a.data(), x.data(), f, sc);
    matvec(b.data(), x.data(), m, sc);
    double num = 0, den = 0;
    for (int r = 0; r < R; ++r) {
      num += (a[r] - b[r]) * (a[r] - b[r]);
      den += a[r] * a[r];
    }
    double rel = std::sqrt(num / den);
    CHECK(rel < (q == Quant::Q8 ? 0.01 : 0.1));
    CHECK(rel > 0);
  }
  std::vector<float> z(64, 0.f), x(64, 1.f), o(1);
  Mat mz = make_mat(z.data(), 1, 64, Quant::Q8);
  Scratch sc;
  matvec(o.data(), x.data(), mz, sc);
  CHECK(o[0] == 0.f);
  CHECK(throws([&] { make_mat(z.data(), 1, 60, Quant::Q8); }));  // width must be a multiple of the group size
}

static void test_ops() {
  float x[5] = {1, 2, 3, 4, 5};
  softmax(x, 5);
  float s = 0;
  for (float v : x) s += v;
  CHECK(std::fabs(s - 1.f) < 1e-6f);
  CHECK(x[4] > x[3] && x[3] > x[0]);
  float big[3] = {1000.f, 1001.f, 999.f};  // would overflow without subtracting the max
  softmax(big, 3);
  CHECK(std::isfinite(big[0]) && std::fabs(big[0] + big[1] + big[2] - 1.f) < 1e-6f);
  float a[4] = {3, 4, 0, 0}, w[4] = {1, 1, 1, 1}, o[4];
  rmsnorm(o, a, w, 4);
  CHECK(std::fabs(o[0] - 3.f / std::sqrt(6.25f + 1e-5f)) < 1e-5f);
  // dot product with a length that is not a multiple of 8
  float p[19], q[19], ref = 0;
  for (int i = 0; i < 19; ++i) {
    p[i] = (float)(i + 1);
    q[i] = 0.5f;
    ref += p[i] * q[i];
  }
  CHECK(std::fabs(dot_f32(p, q, 19) - ref) < 1e-4f);
}

static void test_sampler() {
  std::vector<float> base = {0.1f, 3.0f, 0.5f, 2.0f, -1.0f};
  auto fresh = [&] { return base; };
  Rng r(7);
  auto l = fresh();
  CHECK(sample(l.data(), 5, 0.f, 0.9f, r) == 1);  // temperature 0 is greedy
  // Very low top-p keeps only the single most likely token, so it is deterministic whatever the seed.
  for (uint64_t seed = 1; seed < 40; ++seed) {
    Rng rr(seed);
    l = fresh();
    CHECK(sample(l.data(), 5, 1.f, 0.05f, rr) == 1);
  }
  // Plain sampling at temperature 1 follows the softmax: token 1 is the most common, and others do occur.
  int hits[5] = {0, 0, 0, 0, 0};
  Rng rr(99);
  for (int i = 0; i < 4000; ++i) {
    l = fresh();
    ++hits[sample(l.data(), 5, 1.f, 1.f, rr)];
  }
  CHECK(hits[1] > hits[3] && hits[3] > hits[2] && hits[2] > hits[0] && hits[4] > 0);
  std::vector<float> e = fresh();
  softmax(e.data(), 5);
  CHECK(std::fabs(hits[1] / 4000.0 - e[1]) < 0.04);
  // Top-p 0.9 never picks a token outside the nucleus: here tokens 4 and 0 are far out in the tail.
  int tail = 0;
  for (int i = 0; i < 4000; ++i) {
    l = fresh();
    int t = sample(l.data(), 5, 1.f, 0.9f, rr);
    tail += t == 4;
  }
  CHECK(tail == 0);
  // Same seed, same draws; seed 0 is accepted.
  Rng a(5), b(5), z(0);
  CHECK(a.next() == b.next());
  CHECK(z.next() != 0);
}

static void write_file(const char* path, const std::vector<char>& bytes) {
  std::ofstream f(path, std::ios::binary);
  f.write(bytes.data(), (std::streamsize)bytes.size());
}

static std::vector<char> header(int32_t dim, int32_t hidden, int32_t layers, int32_t heads, int32_t kv, int32_t vocab, int32_t seq) {
  int32_t h[7] = {dim, hidden, layers, heads, kv, vocab, seq};
  return std::vector<char>((char*)h, (char*)h + 28);
}

// Corrupt files must be rejected with an exception before anything is allocated or indexed.
static void test_corrupt_inputs() {
  {  // the header check on its own, so it is tested apart from the file-size check
    int32_t good[7] = {288, 768, 6, 6, 6, -32000, 256}, bad[7];
    CHECK(check_header(good).vocab == 32000 && !check_header(good).shared_cls);
    std::memcpy(bad, good, 28);
    bad[2] = 2000;
    CHECK(throws([&] { check_header(bad); }));
    bad[2] = 0;
    CHECK(throws([&] { check_header(bad); }));
    std::memcpy(bad, good, 28);
    bad[6] = 0;
    CHECK(throws([&] { check_header(bad); }));
  }
  const char* p = "/tmp/tinyinfer_bad.bin";
  CHECK(throws([&] { load("/nonexistent/model.bin", Quant::F32); }));
  write_file(p, {});
  CHECK(throws([&] { load(p, Quant::F32); }));                                   // empty
  write_file(p, std::vector<char>(10, 1));
  CHECK(throws([&] { load(p, Quant::F32); }));                                   // shorter than a header
  write_file(p, header(288, 768, 2000, 6, 6, 32000, 256));
  CHECK(throws([&] { load(p, Quant::F32); }));                                   // 2000 layers, no data
  write_file(p, header(-288, 768, 6, 6, 6, 32000, 256));
  CHECK(throws([&] { load(p, Quant::F32); }));                                   // negative size
  write_file(p, header(288, 768, 6, 5, 5, 32000, 256));
  CHECK(throws([&] { load(p, Quant::F32); }));                                   // 288 not divisible by 5 heads
  write_file(p, header(288, 768, 6, 6, 4, 32000, 256));
  CHECK(throws([&] { load(p, Quant::F32); }));                                   // kv heads do not divide heads
  write_file(p, header(2000000000, 768, 6, 6, 6, 32000, 256));
  CHECK(throws([&] { load(p, Quant::F32); }));                                   // absurd dimension
  write_file(p, header(288, 768, 6, 6, 6, 32000, 256));
  CHECK(throws([&] { load(p, Quant::F32); }));                                   // header only, weights missing
  {  // a real file cut short
    std::string full = slurp(kModel);
    std::vector<char> cut(full.begin(), full.begin() + 1000000);
    write_file(p, cut);
    CHECK(throws([&] { load(p, Quant::F32); }));
  }
  {  // a real file with extra bytes on the end
    std::string full = slurp(kModel);
    full += "xxxx";
    write_file(p, std::vector<char>(full.begin(), full.end()));
    CHECK(throws([&] { load(p, Quant::F32); }));
  }
  // Tokenizer files
  auto tok_file = [&](int32_t max_len, int32_t len) {
    std::vector<char> b;
    auto put = [&](const void* d, size_t n) { b.insert(b.end(), (const char*)d, (const char*)d + n); };
    put(&max_len, 4);
    float sc = 0;
    put(&sc, 4);
    put(&len, 4);
    write_file(p, b);
  };
  CHECK(throws([&] { Tokenizer("/nonexistent/tok.bin", 32000); }));
  tok_file(-5, 1);
  CHECK(throws([&] { Tokenizer(p, 32000); }));                                   // negative max length
  tok_file(10, -1);
  CHECK(throws([&] { Tokenizer(p, 32000); }));                                   // negative token length
  tok_file(10, 2000000000);
  CHECK(throws([&] { Tokenizer(p, 32000); }));                                   // huge token length
  tok_file(10, 3);
  CHECK(throws([&] { Tokenizer(p, 32000); }));                                   // truncated
  CHECK(throws([&] { Tokenizer(kTok, 100); }));                                  // vocab too small for byte tokens
  std::remove(p);
}

static void test_tokenizer(const Tokenizer& tk) {
  for (const char* t : {"Once upon a time", "The quick brown fox, it jumped!", "Hello  world", "caf\xC3\xA9 au lait"}) {
    auto ids = tk.encode(t, true, false);
    std::string back;
    int prev = ids[0];
    for (size_t i = 1; i < ids.size(); ++i) {
      back += tk.piece(prev, ids[i]);
      prev = ids[i];
    }
    CHECK(back == t);
  }
  CHECK(tk.encode("", true, false).size() == 1);
  CHECK(throws([&] { tk.piece(1, -1); }));
  CHECK(throws([&] { tk.piece(1, 32000); }));
  CHECK(tk.piece(1, 0) == "<unk>");
}

static void test_forward_bounds(const Model& f) {
  State s;
  init_state(s, f.c);
  CHECK(throws([&] { forward(f, s, -1, 0); }));
  CHECK(throws([&] { forward(f, s, f.c.vocab, 0); }));
  CHECK(throws([&] { forward(f, s, 1, -1); }));
  CHECK(throws([&] { forward(f, s, 1, f.c.seq); }));
}

int main() {
  Model f = load(kModel, Quant::F32);
  Tokenizer tk(kTok, f.c.vocab);
  CHECK(f.c.dim == 288 && f.c.layers == 6 && f.c.heads == 6 && f.c.vocab == 32000 && f.c.seq == 256);
  test_quant();
  test_ops();
  test_sampler();
  test_tokenizer(tk);
  test_forward_bounds(f);
  test_corrupt_inputs();

  // 1. fp32 engine output equals run.c output, character for character.
  for (int i = 1; i <= 3; ++i) {
    std::string base = "tests/golden/" + std::to_string(i);
    std::string got = rstrip(generate(f, tk, slurp(base + ".prompt"), 200)), want = rstrip(slurp(base + ".txt"));
    CHECK(got == want);
    if (got != want) std::printf("  golden %d differs\n", i);
  }

  // 2. Recomputing the whole prefix gives exactly the same logits as the KV cache.
  {
    State a, b;
    init_state(a, f.c);
    init_state(b, f.c);
    int tok = 1;
    std::vector<int> seq;
    for (int p = 0; p < 24; ++p) {
      seq.push_back(tok);
      float* la = forward(f, a, tok, p);
      float* lb = nullptr;
      for (int q = 0; q <= p; ++q) lb = forward(f, b, seq[q], q);
      CHECK(std::memcmp(la, lb, f.c.vocab * 4) == 0);
      tok = argmax(la, f.c.vocab);
    }
  }

  // 3. Quantised models follow fp32 closely on a teacher-forced run: int8 almost always agrees on the next
  //    token, int4 agrees on most of them but not all.
  {
    Model q8 = load(kModel, Quant::Q8), q4 = load(kModel, Quant::Q4);
    State a, b, c;
    init_state(a, f.c);
    init_state(b, f.c);
    init_state(c, f.c);
    int tok = 1, ag8 = 0, ag4 = 0;
    const int n = 120;
    for (int p = 0; p < n; ++p) {
      int top = argmax(forward(f, a, tok, p), f.c.vocab);
      ag8 += argmax(forward(q8, b, tok, p), f.c.vocab) == top;
      ag4 += argmax(forward(q4, c, tok, p), f.c.vocab) == top;
      tok = top;
    }
    CHECK(ag8 >= n * 95 / 100);
    CHECK(ag4 >= n * 70 / 100);
    CHECK(ag4 < n);  // int4 really is a different, lossy model
  }

  // 4. Position matters: the same token at a different position gives different logits (RoPE is on).
  {
    State a, b;
    init_state(a, f.c);
    init_state(b, f.c);
    forward(f, a, 1, 0);
    forward(f, b, 1, 0);
    float* x = forward(f, a, 500, 1);
    std::vector<float> xs(x, x + 32000);
    forward(f, b, 7, 1);
    float* y = forward(f, b, 500, 2);
    CHECK(std::memcmp(xs.data(), y, 32000 * 4) != 0);
  }
  std::printf(fails ? "FAILED (%d)\n" : "ALL PASS\n", fails);
  return fails ? 1 : 0;
}
