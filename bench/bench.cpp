// tinybench MODEL TOKENIZER [REPS] > bench.json
// 1. Decode speed per weight format: 255 greedy tokens from BOS. The formats are timed in turn, round
//    after round, so slow drift on a shared machine hits all of them equally. Median and range reported.
// 2. Time for one more token at context length n, with the KV cache vs recomputing the whole prefix.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <string>
#include "../include/llm.hpp"
#include "../include/sampler.hpp"
#include "../include/tokenizer.hpp"
using namespace llm;
using clk = std::chrono::steady_clock;

static double elapsed_ms(clk::time_point a, clk::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

static std::string cpu_name() {
  std::ifstream f("/proc/cpuinfo");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("model name", 0) == 0) {
      size_t c = line.find(':');
      return c == std::string::npos ? "unknown" : line.substr(c + 2);
    }
  }
  return "unknown";
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: tinybench MODEL TOKENIZER [REPS] > bench.json\n");
    return 2;
  }
  try {
    const int reps = argc > 3 ? std::max(3, std::atoi(argv[3])) : 9;
    const Quant qs[3] = {Quant::F32, Quant::Q8, Quant::Q4};
    const char* names[3] = {"f32", "q8", "q4"};
    std::vector<Model> models;
    for (Quant q : qs) models.push_back(load(argv[1], q));
    const Config& c = models[0].c;

    // One fixed token stream (from the fp32 model) so every format does identical work.
    std::vector<int> seq;
    {
      State s;
      init_state(s, c);
      int t = 1;
      seq.push_back(t);
      for (int p = 0; p < 255; ++p) {
        t = argmax(forward(models[0], s, t, p), c.vocab);
        seq.push_back(t);
      }
    }

    std::vector<double> tps[3];
    for (int rep = 0; rep < reps + 1; ++rep) {  // round 0 is a warm-up and is dropped
      for (int k = 0; k < 3; ++k) {
        State s;
        init_state(s, c);
        auto t0 = clk::now();
        for (int p = 0; p < 255; ++p) forward(models[k], s, seq[p], p);
        if (rep > 0) tps[k].push_back(255000.0 / elapsed_ms(t0, clk::now()));
      }
    }
    std::printf("{\n \"provenance\": {\"compiler\": \"%s\", \"cpu\": \"%s\", \"threads_used\": 1, \"decode_rounds\": %d},\n",
                __VERSION__, cpu_name().c_str(), reps);
    std::printf(" \"decode\": [\n");
    for (int k = 0; k < 3; ++k) {
      double med = median(tps[k]);
      std::printf("  {\"quant\": \"%s\", \"weights_mb\": %.1f, \"tokens\": 255, \"ms_per_token\": %.2f, "
                  "\"tokens_per_sec\": %.1f, \"tps_min\": %.1f, \"tps_max\": %.1f}%s\n",
                  names[k], models[k].weight_bytes() / 1048576.0, 1000.0 / med, med,
                  *std::min_element(tps[k].begin(), tps[k].end()), *std::max_element(tps[k].begin(), tps[k].end()),
                  k < 2 ? "," : "");
    }
    std::printf(" ],\n \"context\": [\n");
    const int ns[] = {8, 16, 32, 64, 128, 255};
    const int NN = 6;
    for (int i = 0; i < NN; ++i) {
      const int n = ns[i];
      State s;
      init_state(s, c);
      for (int p = 0; p < n; ++p) forward(models[0], s, seq[p], p);  // fill the cache with n tokens
      std::vector<double> cached, recompute;
      for (int r = 0; r < 9; ++r) {
        auto t0 = clk::now();
        forward(models[0], s, seq[n], n);
        cached.push_back(elapsed_ms(t0, clk::now()));
      }
      for (int r = 0; r < 5; ++r) {
        auto t0 = clk::now();
        for (int p = 0; p <= n; ++p) forward(models[0], s, seq[p], p);
        recompute.push_back(elapsed_ms(t0, clk::now()));
      }
      double a = median(cached), b = median(recompute);
      std::printf("  {\"context\": %d, \"cached_ms\": %.3f, \"no_cache_ms\": %.2f, \"ratio\": %.1f, "
                  "\"reps_cached\": 9, \"reps_no_cache\": 5, \"kv_cache_kb\": %.0f}%s\n",
                  n, a, b, b / a, 2.0 * c.layers * (n + 1) * c.kv_dim() * 4 / 1024, i + 1 < NN ? "," : "");
    }
    std::printf(" ]\n}\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tinybench: %s\n", e.what());
    return 1;
  }
}
