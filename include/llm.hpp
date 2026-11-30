// Small LLM inference engine: Llama-2 architecture, fp32 / int8 / int4 weights, optional KV cache.
// Reads the llama2.c checkpoint format. C++17, no dependencies.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace llm {

struct Config {
  int dim, hidden, layers, heads, kv_heads, vocab, seq;
  bool shared_cls;
  int head_size() const { return dim / heads; }
  int kv_dim() const { return dim * kv_heads / heads; }
};

enum class Quant { F32, Q8, Q4 };

// One weight matrix [rows x cols], row-major, in one of three formats.
// Q8: int8 with one fp32 scale per group of 32 columns.
// Q4: two 4-bit values per byte, one fp32 scale per group of 32 columns.
struct Mat {
  Quant q = Quant::F32;
  int rows = 0, cols = 0, gs = 0;
  std::vector<float> f;
  std::vector<int8_t> i8;
  std::vector<uint8_t> i4;
  std::vector<float> scale;
  size_t bytes() const { return f.size() * 4 + i8.size() + i4.size() + scale.size() * 4; }
};

inline Mat make_mat(const float* w, int rows, int cols, Quant q) {
  Mat m;
  m.q = q;
  m.rows = rows;
  m.cols = cols;
  if (q == Quant::F32) {
    m.f.assign(w, w + (size_t)rows * cols);
    return m;
  }
  m.gs = 32;
  if (cols % m.gs) throw std::runtime_error("cols not a multiple of group size");
  int ng = cols / m.gs;
  m.scale.resize((size_t)rows * ng);
  if (q == Quant::Q8) m.i8.resize((size_t)rows * cols);
  else m.i4.resize((size_t)rows * cols / 2);
  const float qmax = q == Quant::Q8 ? 127.f : 7.f;
  for (int r = 0; r < rows; ++r) {
    for (int g = 0; g < ng; ++g) {
      const float* p = w + (size_t)r * cols + (size_t)g * m.gs;
      float mx = 0;
      for (int k = 0; k < m.gs; ++k) mx = std::max(mx, std::fabs(p[k]));
      float s = mx > 0 ? mx / qmax : 1.f;
      m.scale[(size_t)r * ng + g] = s;
      for (int k = 0; k < m.gs; ++k) {
        int v = (int)std::lrintf(p[k] / s);
        size_t idx = (size_t)r * cols + (size_t)g * m.gs + k;
        if (q == Quant::Q8) {
          m.i8[idx] = (int8_t)v;
        } else {
          uint8_t nib = (uint8_t)(v + 8) & 15;
          if (idx & 1) m.i4[idx >> 1] |= nib << 4;
          else m.i4[idx >> 1] = nib;
        }
      }
    }
  }
  return m;
}

// Scratch space for the int8 copy of the activation vector.
struct Scratch {
  std::vector<int8_t> xq;
  std::vector<float> xs;
};

// Dot product of two fp32 vectors with eight independent accumulators, so the compiler can
// use vector registers without needing -ffast-math. (A single running sum cannot be vectorised
// because float addition is not associative.)
inline float dot_f32(const float* a, const float* b, int n) {
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    for (int j = 0; j < 8; ++j) acc[j] += a[i + j] * b[i + j];
  }
  float s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}

// out[r] = sum_c W[r][c] * x[c]. For Q8/Q4 the activation vector is first quantised to int8
// per group of 32, so the inner loop is an integer dot product.
inline void matvec(float* out, const float* x, const Mat& m, Scratch& sc) {
  const int R = m.rows, C = m.cols;
  if (m.q == Quant::F32) {
    for (int r = 0; r < R; ++r) out[r] = dot_f32(&m.f[(size_t)r * C], x, C);
    return;
  }
  const int gs = m.gs, ng = C / gs;
  sc.xq.resize(C);
  sc.xs.resize(ng);
  for (int g = 0; g < ng; ++g) {
    float mx = 0;
    for (int k = 0; k < gs; ++k) mx = std::max(mx, std::fabs(x[g * gs + k]));
    float s = mx > 0 ? mx / 127.f : 1.f;
    sc.xs[g] = s;
    for (int k = 0; k < gs; ++k) sc.xq[g * gs + k] = (int8_t)std::lrintf(x[g * gs + k] / s);
  }
  for (int r = 0; r < R; ++r) {
    const float* ws = &m.scale[(size_t)r * ng];
    float acc = 0;
    for (int g = 0; g < ng; ++g) {
      const int8_t* b = &sc.xq[g * gs];
      int32_t d = 0;
      if (m.q == Quant::Q8) {
        const int8_t* a = &m.i8[(size_t)r * C + g * gs];
        for (int k = 0; k < gs; ++k) d += (int32_t)a[k] * b[k];
      } else {
        const uint8_t* a = &m.i4[((size_t)r * C + g * gs) / 2];
        for (int k = 0; k < gs / 2; ++k) {
          d += ((int)(a[k] & 15) - 8) * b[2 * k] + ((int)(a[k] >> 4) - 8) * b[2 * k + 1];
        }
      }
      acc += (float)d * ws[g] * sc.xs[g];
    }
    out[r] = acc;
  }
}

struct Layer {
  Mat wq, wk, wv, wo, w1, w2, w3;
  std::vector<float> rms_att, rms_ffn;
};

struct Model {
  Config c;
  std::vector<float> tok_emb, rms_final;
  std::vector<Layer> L;
  Mat cls;
  Quant quant = Quant::F32;
  size_t weight_bytes() const {
    size_t b = tok_emb.size() * 4 + cls.bytes();
    for (const Layer& l : L) {
      b += l.wq.bytes() + l.wk.bytes() + l.wv.bytes() + l.wo.bytes() + l.w1.bytes() + l.w2.bytes() + l.w3.bytes();
    }
    return b;
  }
};

// Check every header field before it is used to size an allocation or index a buffer.
inline Config check_header(const int32_t h[7]) {
  Config c{h[0], h[1], h[2], h[3], h[4], std::abs(h[5]), h[6], h[5] > 0};
  auto in = [](int v, int lo, int hi) { return v >= lo && v <= hi; };
  if (!in(c.dim, 32, 16384) || !in(c.hidden, 32, 65536) || !in(c.layers, 1, 256) || !in(c.heads, 1, 256) ||
      !in(c.kv_heads, 1, 256) || !in(c.vocab, 3, 262144) || !in(c.seq, 1, 32768))
    throw std::runtime_error("header values out of range: not a llama2.c checkpoint");
  if (c.dim % c.heads || c.heads % c.kv_heads || c.head_size() % 2 || c.dim % 32 || c.hidden % 32)
    throw std::runtime_error("header values are inconsistent (heads, kv_heads, dim, hidden)");
  return c;
}

inline Model load(const char* path, Quant q) {
  FILE* f = std::fopen(path, "rb");
  if (!f) throw std::runtime_error(std::string("cannot open ") + path);
  struct Closer { FILE* f; ~Closer() { std::fclose(f); } } closer{f};
  int32_t h[7];
  if (std::fread(h, 4, 7, f) != 7) throw std::runtime_error("file too short for a header");
  Model m;
  Config& c = m.c;
  c = check_header(h);
  m.quant = q;
  const size_t D = c.dim, K = c.kv_dim(), H = c.hidden, Ly = c.layers, V = c.vocab;
  const size_t hs = c.head_size();
  // Layout: embeddings, rms_att, wq, wk, wv, wo, rms_ffn, w1, w2, w3, rms_final, legacy RoPE tables, [classifier].
  const size_t n_emb = V * D;
  const size_t n_body = Ly * D + Ly * D * D + 2 * Ly * K * D + Ly * D * D + Ly * D + 3 * Ly * H * D + D + (size_t)c.seq * hs;
  const size_t n_total = n_emb + n_body + (c.shared_cls ? 0 : V * D);
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 28, SEEK_SET);
  if (sz < 28 || (size_t)(sz - 28) != n_total * 4) throw std::runtime_error("file size does not match its header");
  std::vector<float> w(n_total);
  if (std::fread(w.data(), 4, n_total, f) != n_total) throw std::runtime_error("short read");

  m.tok_emb.assign(w.data(), w.data() + n_emb);
  const float* pa = w.data() + n_emb;
  size_t o = 0;
  auto take = [&](size_t n) { const float* p = pa + o; o += n; return p; };
  const float* r_att = take(Ly * D);
  const float* wq = take(Ly * D * D);
  const float* wk = take(Ly * K * D);
  const float* wv = take(Ly * K * D);
  const float* wo = take(Ly * D * D);
  const float* r_ffn = take(Ly * D);
  const float* w1 = take(Ly * H * D);
  const float* w2 = take(Ly * D * H);
  const float* w3 = take(Ly * H * D);
  const float* r_fin = take(D);
  take((size_t)c.seq * hs);  // legacy RoPE tables, recomputed on the fly instead
  const float* wcls = c.shared_cls ? w.data() : pa + o;
  m.rms_final.assign(r_fin, r_fin + D);
  m.L.resize(Ly);
  for (size_t l = 0; l < Ly; ++l) {
    Layer& y = m.L[l];
    y.rms_att.assign(r_att + l * D, r_att + (l + 1) * D);
    y.rms_ffn.assign(r_ffn + l * D, r_ffn + (l + 1) * D);
    y.wq = make_mat(wq + l * D * D, D, D, q);
    y.wk = make_mat(wk + l * K * D, K, D, q);
    y.wv = make_mat(wv + l * K * D, K, D, q);
    y.wo = make_mat(wo + l * D * D, D, D, q);
    y.w1 = make_mat(w1 + l * H * D, H, D, q);
    y.w2 = make_mat(w2 + l * D * H, D, H, q);
    y.w3 = make_mat(w3 + l * H * D, H, D, q);
  }
  m.cls = make_mat(wcls, V, D, q);
  return m;
}

// Per-sequence state: activations and the key/value cache.
struct State {
  std::vector<float> x, xb, xb2, hb, hb2, q, att, logits, k, v;
  std::vector<float> kc, vc;
  Scratch sc;
};

inline void init_state(State& s, const Config& c) {
  s.x.resize(c.dim);
  s.xb.resize(c.dim);
  s.xb2.resize(c.dim);
  s.hb.resize(c.hidden);
  s.hb2.resize(c.hidden);
  s.q.resize(c.dim);
  s.k.resize(c.kv_dim());
  s.v.resize(c.kv_dim());
  s.att.resize((size_t)c.heads * c.seq);
  s.logits.resize(c.vocab);
  s.kc.assign((size_t)c.layers * c.seq * c.kv_dim(), 0.f);
  s.vc.assign((size_t)c.layers * c.seq * c.kv_dim(), 0.f);
}

inline void rmsnorm(float* o, const float* x, const float* w, int n) {
  float ss = 0;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  ss = 1.f / std::sqrt(ss / n + 1e-5f);
  for (int i = 0; i < n; ++i) o[i] = w[i] * (ss * x[i]);
}

inline void softmax(float* x, int n) {
  float mx = x[0];
  for (int i = 1; i < n; ++i) mx = std::max(mx, x[i]);
  float s = 0;
  for (int i = 0; i < n; ++i) {
    x[i] = std::exp(x[i] - mx);
    s += x[i];
  }
  for (int i = 0; i < n; ++i) x[i] /= s;
}

// One token through the network. Processes `tok` at position `pos`, stores its keys and values in the
// cache and returns the logits. Cache rows for positions below `pos` must already be filled, so
// calling forward() for 0, 1, 2, ... in order is the normal "cached" decode. Calling it again for every
// earlier position before each new token is the "no cache" decode: same logits, far more work.
inline float* forward(const Model& m, State& s, int tok, int pos) {
  const Config& c = m.c;
  if (tok < 0 || tok >= c.vocab) throw std::out_of_range("token id out of range");
  if (pos < 0 || pos >= c.seq) throw std::out_of_range("position beyond the context window");
  const int D = c.dim, hs = c.head_size(), kvd = c.kv_dim(), kvmul = c.heads / c.kv_heads;
  std::memcpy(s.x.data(), &m.tok_emb[(size_t)tok * D], D * 4);
  for (int l = 0; l < c.layers; ++l) {
    const Layer& y = m.L[l];
    rmsnorm(s.xb.data(), s.x.data(), y.rms_att.data(), D);
    float* kr = &s.kc[((size_t)l * c.seq + pos) * kvd];
    float* vr = &s.vc[((size_t)l * c.seq + pos) * kvd];
    matvec(s.q.data(), s.xb.data(), y.wq, s.sc);
    matvec(kr, s.xb.data(), y.wk, s.sc);
    matvec(vr, s.xb.data(), y.wv, s.sc);
    for (int i = 0; i < D; i += 2) {  // rotary position embedding on queries, and on keys where they exist
      int hd = i % hs;
      float freq = 1.f / std::pow(10000.f, hd / (float)hs);
      float th = pos * freq, co = std::cos(th), si = std::sin(th);
      int rot = i < kvd ? 2 : 1;
      for (int v = 0; v < rot; ++v) {
        float* t = v == 0 ? s.q.data() : kr;
        float a = t[i], b = t[i + 1];
        t[i] = a * co - b * si;
        t[i + 1] = a * si + b * co;
      }
    }
    for (int h = 0; h < c.heads; ++h) {
      const float* qh = &s.q[h * hs];
      float* at = &s.att[(size_t)h * c.seq];
      const size_t koff = (size_t)(h / kvmul) * hs;
      for (int t = 0; t <= pos; ++t) {
        const float* k = &s.kc[((size_t)l * c.seq + t) * kvd + koff];
        float sc = 0;
        for (int i = 0; i < hs; ++i) sc += qh[i] * k[i];
        at[t] = sc / std::sqrt((float)hs);
      }
      softmax(at, pos + 1);
      float* xb = &s.xb[h * hs];
      std::memset(xb, 0, hs * 4);
      for (int t = 0; t <= pos; ++t) {
        const float* v = &s.vc[((size_t)l * c.seq + t) * kvd + koff];
        float a = at[t];
        for (int i = 0; i < hs; ++i) xb[i] += a * v[i];
      }
    }
    matvec(s.xb2.data(), s.xb.data(), y.wo, s.sc);
    for (int i = 0; i < D; ++i) s.x[i] += s.xb2[i];
    rmsnorm(s.xb.data(), s.x.data(), y.rms_ffn.data(), D);
    matvec(s.hb.data(), s.xb.data(), y.w1, s.sc);
    matvec(s.hb2.data(), s.xb.data(), y.w3, s.sc);
    for (int i = 0; i < c.hidden; ++i) {  // SwiGLU
      float v = s.hb[i];
      v *= 1.f / (1.f + std::exp(-v));
      s.hb[i] = v * s.hb2[i];
    }
    matvec(s.xb.data(), s.hb.data(), y.w2, s.sc);
    for (int i = 0; i < D; ++i) s.x[i] += s.xb[i];
  }
  rmsnorm(s.x.data(), s.x.data(), m.rms_final.data(), D);
  matvec(s.logits.data(), s.x.data(), m.cls, s.sc);
  return s.logits.data();
}

}  // namespace llm
