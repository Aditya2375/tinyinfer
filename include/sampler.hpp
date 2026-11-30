// Token sampling: greedy, temperature, and top-p (nucleus), with a small seeded generator.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
#include "llm.hpp"

namespace llm {

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}  // xorshift needs a non-zero state
  uint32_t next() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return (uint32_t)((s * 0x2545F4914F6CDD1DULL) >> 32);
  }
  float unit() { return (next() >> 8) / 16777216.0f; }  // [0, 1)
};

inline int argmax(const float* v, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i) if (v[i] > v[best]) best = i;
  return best;
}

// Picks the next token. `logits` is overwritten. temp == 0 means greedy. topp outside (0, 1) means
// sample from the full distribution.
inline int sample(float* logits, int n, float temp, float topp, Rng& rng) {
  if (temp <= 0.f) return argmax(logits, n);
  for (int i = 0; i < n; ++i) logits[i] /= temp;
  softmax(logits, n);
  const float coin = rng.unit();
  if (topp <= 0.f || topp >= 1.f) {
    float cum = 0;
    for (int i = 0; i < n; ++i) {
      cum += logits[i];
      if (coin < cum) return i;
    }
    return n - 1;
  }
  // Keep the smallest set of most likely tokens whose probabilities add up past topp, then sample inside it.
  std::vector<int> idx;
  const float cutoff = (1.f - topp) / (n - 1);  // tokens below this cannot be in the nucleus
  for (int i = 0; i < n; ++i) if (logits[i] >= cutoff) idx.push_back(i);
  if (idx.empty()) return argmax(logits, n);
  std::sort(idx.begin(), idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
  float cum = 0;
  size_t last = idx.size() - 1;
  for (size_t i = 0; i < idx.size(); ++i) {
    cum += logits[idx[i]];
    if (cum > topp) {
      last = i;
      break;
    }
  }
  float total = 0;
  for (size_t i = 0; i <= last; ++i) total += logits[idx[i]];
  const float target = coin * total;
  float c = 0;
  for (size_t i = 0; i <= last; ++i) {
    c += logits[idx[i]];
    if (target < c) return idx[i];
  }
  return idx[last];
}

}  // namespace llm
