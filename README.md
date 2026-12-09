# llama-qwen-metal-moe

**Faster Qwen mixture-of-experts models on Apple Silicon: same model file, same answers.**

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) with speed-only changes to its Apple Metal backend,
built on llama.cpp **b12973**: the exact version that Ollama v0.40.21 runs. So it works both as a plain llama.cpp
and as the engine inside Ollama.
On an M1 Max, Qwen 4 35B-A3B generates **17-20% faster at short context, 48-61% faster at 262K, and 2.7x
faster at 1M**. Reading long prompts gets faster too. Every test gave **bit-identical output** to upstream
llama.cpp: the same text, logit fingerprints and KLD statistics. The model file is not changed, converted or
re-quantized.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/generating-dark.svg">
    <img alt="Generating a reply, tokens per second, upstream vs this fork: 4K 44.65 vs 53.57; 4K with MTP head 52.02 vs 61.05; 262K 29.92 vs 48.12; 262K with MTP head 37.92 vs 56.01; 1M 14.7 vs 39.2" src="docs/img/generating-light.svg" width="760">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/reading-dark.svg">
    <img alt="Reading a prompt, tokens per second, upstream vs this fork: 4K 622.1 vs 619.0; 262K 426.6 vs 490.4; 1M 193.7 vs 321.7" src="docs/img/reading-light.svg" width="760">
  </picture>
</p>

<sub>Apple M1 Max (32 GPU cores, 64 GB), Qwen4-35B-A3B Q4_K_M. These charts were measured with the same changes
on a newer llama.cpp (commit 2ed8d09); a re-measurement on this b12973 base is in progress. "Generating" is
llama-server, 400 tokens × 3 requests at temperature 0; 1M was measured with the first 15 changes. "Reading" is
6,144 new tokens read with a conversation of that length already in place, measured with the first 11 changes.
Sources and every other number: [docs/RESULTS.md](docs/RESULTS.md).</sub>

## What gets faster

| Model | Change in generation speed |
|---|---|
| Qwen 4 35B-A3B (Q4_K_M, unsloth UD-Q4_K_M) | **+12% to +20%** at 4K, **+48% to +61%** at 262K, **+167%** at 1M |
| qwopus3.6-coder 35B-A3B (Qwen 3.6 MoE) | **+14%** at 4K, **+8%** at 64K |
| Qwen3-30B-A3B | +5% |
| Qwen3.8-27B, gemma-4-26B-A4B, gpt-oss-20b, Inkling-2-Mini | +1% to +3% |
| Llama-3.1-8B, gemma-3-1b (dense) | unchanged |

Most of the work targets shapes that only the Qwen 4 family has. The biggest wins come from its long-context
sparse attention. A few changes (command-buffer size, expert kernels, the sampler) help any model a little.

## How it stays identical

- **Speed only:** kernels are fused, reordered or narrowed. The math and its order are kept wherever the result
  could change.
- **An off switch for every change:** an environment variable restores the original llama.cpp code path. Each
  change also has a `*_VERIFY` self-check that runs both paths and reports any bit difference. The switches are
  listed in [docs/CHANGES.md](docs/CHANGES.md).
- **Checked on 8 models, 314 comparisons, 0 differences:**
  - 2,000-token generations, answers, seeded sampling, 8-turn chats and KLD on every model;
  - a 262K-token needle test and the MTP draft head on Qwen 4.

## Quick start

To build from source:

```bash
zsh kit/release/build-from-source.sh                 # -> build/bin/llama-server, build/bin/llama-cli
```

(or the usual llama.cpp CMake build with `-DGGML_METAL=ON`). Then:

```bash
zsh kit/release/start-server.sh MODEL.gguf [CONTEXT]   # MTP_HEAD=head.gguf to add the Qwen 4 draft head
zsh kit/release/check.sh MODEL.gguf                    # same text with all changes on and all off?
```

Everything else works like upstream llama.cpp; its README is kept as [README-llama.cpp.md](README-llama.cpp.md).

## Using it with Ollama

Ollama runs GGUF models through its own pinned copy of llama.cpp's `llama-server`. Ollama v0.40.21 pins b12973,
the base of this repository. With [kit/studio/ollama_stopgap.sh](kit/studio/ollama_stopgap.sh) you can build
your installed Ollama version against this source. Through the Ollama API on the M1 Max: **+13% to +15%**
generation, identical text 8 of 8. Details: [docs/OLLAMA.md](docs/OLLAMA.md).

## What is in this repository

llama.cpp tag `b12973` + 18 change commits (one per change) + 5 test-only commits + docs and kit. The same
changes are being offered to llama.cpp itself as pull requests against its current version.

## Test it on your own Mac

[tester/](tester/README.md) is a self-contained kit: it fetches stock llama.cpp b12973, applies these changes
as plain patch files, builds both, downloads the tested model (only after you confirm), and compares speed and
generated text. It is written so that an AI assistant can review every file and walk you through it.

## Repository guide

- [docs/RESULTS.md](docs/RESULTS.md): every measured number, with its source and method.
- [docs/CHANGES.md](docs/CHANGES.md): one section per commit: what it does, why, its measured effect, its off switch.
- [docs/OLLAMA.md](docs/OLLAMA.md): the Ollama build.
- [kit/](kit/README.md): the measurement and validation scripts behind the numbers, and the chart generator.

## Limits

- Measured on one M1 Max (32 GPU cores, 64 GB) and tested on one base M1 (8 GB). Other Apple chips are untested.
- Some defaults were tuned on the M1 Max and may not suit other chips: command-buffer size 512, the short-row
  kernel layout, the top-k width limits. Each can be switched off.
- Speeds for models other than Qwen 4 and qwopus come from single runs of the identity check, so the small
  differences are within noise.
- The charts and most numbers were measured on the same changes applied to a newer llama.cpp (2ed8d09). The
  b12973 numbers are being re-measured. 1M was measured with an earlier stage, and the MTP head does not fit at 1M
  on a 64 GB Mac.
- Metal compiles shaders per machine, so the `*_VERIFY` switches exist to re-check bit identity on your own
  hardware.
- This is an independent fork. It is not affiliated with or endorsed by the llama.cpp, Ollama or Qwen projects.

## Credit and license

llama.cpp and ggml are the work of ggml-org and their contributors, and Ollama is the work of its authors. Both
are MIT licensed. This fork keeps llama.cpp's [LICENSE](LICENSE) unchanged, and the changes here are under the
same license.

## AI assistance

The changes, tests, scripts and documentation in this fork were written with AI assistance (Anthropic's
Claude). All measurements were run on the machines named above.
