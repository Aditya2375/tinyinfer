#!/usr/bin/env python3
"""Break the engine on purpose, one edit at a time, and require the tests to fail.
usage: mutate.py [lo hi]   (a hang counts as caught)"""
import subprocess, shutil, os, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L, T, S = "include/llm.hpp", "include/tokenizer.hpp", "include/sampler.hpp"
MUTANTS = [
  ("RoPE rotates the wrong way", L, "t[i] = a * co - b * si;\n        t[i + 1] = a * si + b * co;", "t[i] = a * co + b * si;\n        t[i + 1] = a * si - b * co;"),
  ("attention scores not scaled by sqrt(head size)", L, "at[t] = sc / std::sqrt((float)hs);", "at[t] = sc;"),
  ("attention reads one position too few", L, "for (int t = 0; t <= pos; ++t) {\n        const float* v", "for (int t = 0; t < pos; ++t) {\n        const float* v"),
  ("attention output replaces the residual instead of adding", L, "s.x[i] += s.xb2[i];", "s.x[i] = s.xb2[i];"),
  ("RMSNorm epsilon too large", L, "ss / n + 1e-5f", "ss / n + 1e-2f"),
  ("SwiGLU without the sigmoid", L, "v *= 1.f / (1.f + std::exp(-v));", "v *= 1.f;"),
  ("int4 nibble offset off by one", L, "(uint8_t)(v + 8) & 15", "(uint8_t)(v + 7) & 15"),
  ("int8 matvec forgets the activation scale", L, "acc += (float)d * ws[g] * sc.xs[g];", "acc += (float)d * ws[g];"),
  ("RoPE frequency base wrong", L, "std::pow(10000.f, hd / (float)hs)", "std::pow(1000.f, hd / (float)hs)"),
  ("softmax without max subtraction", L, "x[i] = std::exp(x[i] - mx);", "x[i] = std::exp(x[i]);"),
  ("KV cache layers overlap", L, "float* kr = &s.kc[((size_t)l * c.seq + pos) * kvd];", "float* kr = &s.kc[((size_t)l * 1 + pos) * kvd];"),
  ("fp32 dot product drops the tail elements", L, "for (; i < n; ++i) s += a[i] * b[i];", ""),
  ("int4 scale uses the wrong group", L, "const float* ws = &m.scale[(size_t)r * ng];", "const float* ws = &m.scale[(size_t)r * ng + (m.q == Quant::Q4)];"),
  ("header check accepts any layer count", L, "!in(c.layers, 1, 256)", "!in(c.layers, 1, 1 << 30)"),
  ("token id bound removed from forward", L, "if (tok < 0 || tok >= c.vocab)", "if (false)"),
  ("tokenizer never merges pairs", T, "score[it->second] > best", "score[it->second] < best"),
  ("tokenizer drops the leading space", T, "if (!text.empty()) {  // the model", "if (false) {  // the model"),
  ("top-p keeps the whole distribution", S, "if (cum > topp) {", "if (cum > 2.f) {"),
  ("temperature ignored", S, "logits[i] /= temp;", ""),
  ("seed 0 left as zero", S, "s(seed ? seed : 1)", "s(seed)"),
]
lo, hi = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(MUTANTS))
killed = 0
for name, f, a, b in MUTANTS[lo:hi]:
    src = open(os.path.join(ROOT, f)).read()
    if a not in src: print("  PATTERN MISSING:", name); sys.exit(2)
    tmp = tempfile.mkdtemp()
    shutil.copytree(os.path.join(ROOT, "include"), tmp + "/include"); shutil.copytree(os.path.join(ROOT, "tests"), tmp + "/tests"); os.symlink(os.path.join(ROOT, "model"), tmp + "/model")
    open(os.path.join(tmp, f), "w").write(src.replace(a, b, 1))
    c = subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "tests/test_main.cpp", "-o", "t"], cwd=tmp, capture_output=True, text=True)
    if c.returncode: print("  BUILD ERROR", name, c.stderr[:300]); sys.exit(2)
    try: r = subprocess.run(["./t"], cwd=tmp, capture_output=True, text=True, timeout=90); dead = r.returncode != 0
    except subprocess.TimeoutExpired: dead = True
    killed += dead; print(("  killed   " if dead else "  SURVIVED ") + name, flush=True); shutil.rmtree(tmp)
print(f"{killed}/{len(MUTANTS[lo:hi])} mutants killed"); sys.exit(0 if killed == len(MUTANTS[lo:hi]) else 1)
