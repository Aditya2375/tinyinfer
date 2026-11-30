CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra
SAN      := -fsanitize=address,undefined -fno-sanitize-recover=undefined
# Both files are pinned to an exact revision and checked against model.sha256.
MODEL_URL := https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories15M.bin
TOK_URL   := https://github.com/karpathy/llama2.c/raw/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin
M := model/stories15M.bin
T := model/tokenizer.bin

all: build/tinyinfer

build/tinyinfer: src/main.cpp include/*.hpp
	@mkdir -p build && $(CXX) $(CXXFLAGS) $< -o $@
build/tinybench: bench/bench.cpp include/*.hpp
	@mkdir -p build && $(CXX) $(CXXFLAGS) $< -o $@
build/tinyrecord: src/record.cpp include/*.hpp
	@mkdir -p build && $(CXX) $(CXXFLAGS) $< -o $@
build/tinyeval: src/eval.cpp include/*.hpp
	@mkdir -p build && $(CXX) $(CXXFLAGS) $< -o $@
build/test_san: tests/test_main.cpp include/*.hpp
	@mkdir -p build && $(CXX) $(CXXFLAGS) $(SAN) $< -o $@

# Download the checkpoint and tokenizer (both MIT, from Karpathy's projects) and verify their checksums.
fetch:
	@mkdir -p model
	curl -L --fail -o $(M) $(MODEL_URL)
	curl -L --fail -o $(T) $(TOK_URL)
	sha256sum -c model.sha256

# Sanitized tests (golden output from run.c, corrupt files, sampling) plus the mutation check.
test: build/test_san
	./build/test_san
	python3 tools/mutate.py

# Regenerate the speed numbers and recorded generations shown on the site.
site-data: build/tinybench build/tinyrecord
	./build/tinybench $(M) $(T) 9 > docs/data/bench.json
	./build/tinyrecord $(M) $(T) > docs/data/gens.json

# Regenerate the quality numbers. Needs the TinyStories validation text (not stored in this repo):
#   make quant-data STORIES=path/to/TinyStoriesV2-GPT4-valid.txt
quant-data: build/tinyeval
	@test -n "$(STORIES)" || { echo "set STORIES=path/to/TinyStoriesV2-GPT4-valid.txt"; exit 2; }
	for s in 0 10 20; do ./build/tinyeval $(M) $(T) $(STORIES) $$s 10 > build/shard$$s.json || exit 1; done
	python3 tools/merge_eval.py docs/data/quant.json build/shard0.json build/shard10.json build/shard20.json

clean:
	rm -rf build
.PHONY: all fetch test site-data quant-data clean
