// How much does quantisation change the model? Teacher-forced on held-out stories.
//   tinyeval MODEL TOKENIZER STORIES.txt [START [COUNT]]   -> JSON of raw sums on stdout
// For each format, against the fp32 model on the same text: next-token cross-entropy, how often the
// top-1 prediction matches fp32, and KL(fp32 || quant). Raw sums are printed so shards can be merged
// exactly with tools/merge_eval.py. Stories are separated by <|endoftext|> (TinyStories format).
#include <fstream>
#include <sstream>
#include "../include/llm.hpp"
#include "../include/sampler.hpp"
#include "../include/tokenizer.hpp"
using namespace llm;

static void log_softmax(const float* x, int n, std::vector<double>& out) {
  out.resize(n);
  double mx = x[0];
  for (int i = 1; i < n; ++i) mx = std::max<double>(mx, x[i]);
  double s = 0;
  for (int i = 0; i < n; ++i) s += std::exp(x[i] - mx);
  double lse = std::log(s) + mx;
  for (int i = 0; i < n; ++i) out[i] = x[i] - lse;
}

static std::string trim(std::string s) {
  while (!s.empty() && (s.front() == '\n' || s.front() == ' ')) s.erase(s.begin());
  while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
  return s;
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: tinyeval MODEL TOKENIZER STORIES.txt [START [COUNT]]\n");
    return 2;
  }
  try {
    const int start = argc > 4 ? std::atoi(argv[4]) : 0;
    const int count = argc > 5 ? std::atoi(argv[5]) : 8;
    std::ifstream in(argv[3]);
    if (!in) throw std::runtime_error(std::string("cannot open ") + argv[3]);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string all = ss.str(), sep = "<|endoftext|>";

    std::vector<Model> models;
    models.push_back(load(argv[1], Quant::F32));
    models.push_back(load(argv[1], Quant::Q8));
    models.push_back(load(argv[1], Quant::Q4));
    const int V = models[0].c.vocab;
    Tokenizer tk(argv[2], V);

    std::vector<std::vector<int>> docs;
    size_t pos = all.find(sep);
    pos = pos == std::string::npos ? 0 : pos + sep.size();  // the first chunk may be cut off, skip it
    int seen = 0;
    while ((int)docs.size() < count) {
      size_t e = all.find(sep, pos);
      if (e == std::string::npos) break;
      std::string story = trim(all.substr(pos, e - pos));
      pos = e + sep.size();
      if (story.size() < 100 || seen++ < start) continue;
      std::vector<int> t = tk.encode(story, true, false);
      if ((int)t.size() > models[0].c.seq) t.resize(models[0].c.seq);
      docs.push_back(t);
    }

    const char* names[3] = {"f32", "q8", "q4"};
    double nll[3] = {0, 0, 0}, kl[3] = {0, 0, 0};
    long agree[3] = {0, 0, 0}, tokens = 0;
    std::vector<double> ref, lp;
    for (const auto& d : docs) {
      State st[3];
      for (int k = 0; k < 3; ++k) init_state(st[k], models[k].c);
      for (size_t p = 0; p + 1 < d.size(); ++p) {
        float* lg[3];
        for (int k = 0; k < 3; ++k) lg[k] = forward(models[k], st[k], d[p], (int)p);
        log_softmax(lg[0], V, ref);
        const int top_ref = argmax(lg[0], V);
        for (int k = 0; k < 3; ++k) {
          log_softmax(lg[k], V, lp);
          nll[k] -= lp[d[p + 1]];
          agree[k] += argmax(lg[k], V) == top_ref;
          double s = 0;
          for (int i = 0; i < V; ++i) {
            double pr = std::exp(ref[i]);
            if (pr > 1e-12) s += pr * (ref[i] - lp[i]);
          }
          kl[k] += s;
        }
        ++tokens;
      }
    }
    std::printf("{\"stories\": %zu, \"tokens\": %ld, \"models\": [\n", docs.size(), tokens);
    for (int k = 0; k < 3; ++k) {
      std::printf(" {\"quant\": \"%s\", \"weights_mb\": %.1f, \"nll_sum\": %.6f, \"agree\": %ld, \"kl_sum\": %.8f}%s\n",
                  names[k], models[k].weight_bytes() / 1048576.0, nll[k], agree[k], kl[k], k < 2 ? "," : "");
    }
    std::printf("]}\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tinyeval: %s\n", e.what());
    return 1;
  }
}
