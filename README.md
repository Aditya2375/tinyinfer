# tinyinfer

A small C++17 inference engine for Llama-style language models, with no dependencies. It loads Andrej Karpathy's `stories15M` checkpoint (15M parameters, trained on TinyStories) and generates text with a KV cache and fp32, int8 or int4 weights.

Page with recorded runs, the KV cache chart and the quantisation numbers: https://aditya2375.github.io/tinyinfer/

## What is in it

- `include/llm.hpp`: checkpoint loader with header validation, RMSNorm, RoPE, attention, SwiGLU, KV cache, and fp32 / int8 / int4 weights (one scale per group of 32; activations are quantised to int8 on the fly for the integer dot product). The embedding table stays fp32 in every format.
- `include/tokenizer.hpp`: the llama2.c byte-pair tokenizer.
- `include/sampler.hpp`: greedy, temperature and top-p sampling with a seeded generator.
- `src/main.cpp`: command line generator. `src/eval.cpp`, `src/record.cpp`, `bench/bench.cpp`: produce the numbers on the page.

## Run it

    make fetch          # downloads the checkpoint and tokenizer into model/, checks sha256
    make
    ./build/tinyinfer model/stories15M.bin model/tokenizer.bin --prompt "Once upon a time" --quant q8 --steps 120

Options: `--quant f32|q8|q4`, `--steps N`, `--temp T`, `--topp P`, `--seed S`, `--nocache` (recompute the whole prefix every step), `--ids`. Bad options, a bad model file or a bad tokenizer file print a message and exit non-zero.

The Makefile builds with `-O3`. With GCC 11 at `-O2` none of these loops were reported as vectorised. At `-O3` the compiler reports (`-fopt-info-vec`) that it vectorises the fp32 dot product and the int8 and int4 loops, using 16-byte SSE2 vectors.

## How it is checked

    make test        # needs `make fetch` first
    npm ci && npm test   # browser test of the page, needs Chrome

- Greedy output for three prompts (200 steps) must equal the output of Karpathy's `run.c` (llama2.c commit 350e04f) from the same checkpoint. Those outputs are in `tests/golden`.
- The KV cache and a full recompute give bit-identical logits.
- int8 and int4 kernels are checked against fp32 for error bounds; int8 and int4 must agree with fp32 on at least 95% and 70% of next tokens on a teacher-forced run (and int4 must not be identical to fp32).
- Sampling: greedy, top-p, temperature and seeding have tests.
- Corrupt inputs: truncated, padded or inconsistent checkpoint headers, absurd sizes, bad tokenizer files and out-of-range token ids must raise an error, never crash. These run under AddressSanitizer and UBSan.
- `tools/mutate.py` applies 20 deliberate bugs to the engine, one at a time, and requires the tests to fail for each.
- CI runs the engine tests with g++ and clang++, and the page test in Chrome.

## Numbers and where they come from

Everything on the page is read from `docs/data/*.json`.

| file | made by | notes |
|---|---|---|
| `bench.json` | `make site-data` (`tinybench`) | 9 rounds, three formats timed in turn each round, median and range. Provenance (compiler, CPU) is inside the file. One thread. |
| `gens.json` | `make site-data` (`tinyrecord`) | 4 prompts x 3 formats, 120 greedy tokens each, with the time each token took. |
| `quant.json` | `make quant-data STORIES=...` | 30 held-out TinyStories stories (6,035 tokens): the first 400,000 bytes of `TinyStoriesV2-GPT4-valid.txt`, stories 0 to 29 that are at least 100 characters. The text is not in this repo (CDLA-Sharing licence), so you need to download it. |

| weights | memory | perplexity | top-1 same as fp32 |
|---|---|---|---|
| fp32 | 93.1 MB | 3.087 | - |
| int8 | 51.5 MB | 3.094 | 98.6% |
| int4 | 44.2 MB | 3.555 | 84.0% |

Limits:

- Quality was measured on 30 stories of one kind of text. That separates int8 from int4 but is too small to rank close results.
- Speed depends heavily on the machine and on shared-VM noise (the recorded fp32 range is wide). Compare the ratios, and read the median and range, not a single run. On the machine used, int8 decodes at about the same speed as fp32; int4 is faster. The saving from int8 is memory.
- The fp32 dot product uses eight independent accumulators so the compiler can vectorise it without `-ffast-math`. A single running sum would not vectorise and would make fp32 look far slower than it needs to be.
- "KV cache ratio" on the page is a ratio of times (cached token vs recomputing the whole prefix), not a count of operations.
- It is a teaching-size engine: one thread, no batching, no GPU, no hand-written SIMD, one model size. The model writes simple children's stories and is not a chatbot.
- The web page replays recorded runs of the C++ engine. It does not run the engine in the browser.

## Licence

MIT. The checkpoint and tokenizer are from [llama2.c](https://github.com/karpathy/llama2.c) and [tinyllamas](https://huggingface.co/karpathy/tinyllamas), also MIT, and are downloaded rather than included.

## CI time

`make test` takes several minutes: the sanitised test binary is slow (about a minute), and the mutation check rebuilds and reruns the tests 20 times. CI runs it once per compiler.
