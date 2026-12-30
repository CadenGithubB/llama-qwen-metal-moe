# llama-qwen-metal-moe

**Faster Qwen mixture-of-experts models on Apple Silicon: same model file, same answers.**

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) with speed-only changes to its Apple Metal backend,
built on llama.cpp **b12973**: the exact version that Ollama v0.40.21 runs. So it works both as a plain llama.cpp
and as the engine inside Ollama.
On an M1 Max, Qwen 4 35B-A3B writes replies **16% faster at short context, 45-58% faster at 262K, 72-140% faster
at 768K and 150-162% faster at 1M** (the range spans the two most common quants and with or without the MTP head),
and reads long prompts 15-74% faster. Every test gave **bit-identical output** to upstream llama.cpp: the same
text, logit fingerprints and KLD statistics. The model file is not changed, converted or re-quantized.

### Qwen 4 35B-A3B Q4_K_M (bartowski)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/summary-dark.svg">
    <img alt="Qwen 4 35B-A3B on an M1 Max, unmodified llama.cpp b12973 to this fork. Writing a reply, no MTP head: 4K 45.0 to 52.3 tokens/s (16% faster), 262K 30.1 to 47.5 (58%), 768K 17.6 to 42.1 (140%), 1M 15.4 to 40.3 (162%). Writing a reply with the MTP head: 4K 48.9 to 58.3 (19%), 262K 35.6 to 51.6 (45%), 768K 22.5 to 41.2 (83%). Reading a prompt: 262K 425.1 to 487.2 (15%), 768K 232.6 to 366.8 (58%), 1M 191.1 to 332.0 (74%)." src="docs/img/summary-light.svg" width="820">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/generating-dark.svg">
    <img alt="Generating a reply, tokens per second, upstream vs this fork: 4K 45.0 vs 52.3; 4K with MTP head 48.9 vs 58.3; 262K 30.1 vs 47.5; 262K with head 35.6 vs 51.6; 768K 17.6 vs 42.1; 768K with head 22.5 vs 41.2; 1M 15.4 vs 40.3" src="docs/img/generating-light.svg" width="820">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/reading-dark.svg">
    <img alt="Reading a prompt, tokens per second, upstream vs this fork: 262K 425.1 vs 487.2; 768K 232.6 vs 366.8; 1M 191.1 vs 332.0" src="docs/img/reading-light.svg" width="820">
  </picture>
</p>

<sub>Apple M1 Max (32 GPU cores, 64 GB), llama.cpp b12973 against b12973 with these changes, December 2026. "Generating" is llama-server, 400 tokens × 3 requests at temperature 0, identical text in every
request; "head" is the Qwen 4 MTP draft head. There is no 1M + head bar: 1M context plus the MTP head needs about 58 GB of GPU memory with the context cache at full (f16, unquantized) precision: more than the ~53 GB a 64 GB Mac lets the GPU use by default. "Reading" is
6,144 new tokens read with a conversation of that length already in place, one run each. At short context these
changes leave reading speed unchanged. 4K reading measured 609.6 vs 577.1 t/s with the changed build loaded first and
604.3 vs 630.0 with upstream loaded first, which averages to 607 vs 604 (-0.6%, within noise): the build loaded first
after a model start reads slower, so the 4K point is left out of the chart rather than picking one order. The charts
measure the changed build first, which if anything understates it (at 4K it wrote 54.3 t/s plain when measured second,
against 52.3 when first). Sources and every other number: [docs/RESULTS.md](docs/RESULTS.md).</sub>

### Qwen 4 35B-A3B UD-Q4_K_M (Unsloth, the most-downloaded Qwen 4 quant)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/summary-ud-dark.svg">
    <img alt="Qwen 4 35B-A3B UD-Q4_K_M (Unsloth) on an M1 Max, unmodified b12973 to this fork. Writing a reply, no MTP head: 4K 42.3 to 49.1 tokens/s (16% faster), 262K 28.7 to 44.9 (56%), 768K 17.3 to 39.7 (129%), 1M 15.2 to 38.0 (150%). With the MTP head: 4K 47.1 to 50.4 (7%), 262K 35.8 to 46.4 (30%), 768K 22.3 to 38.3 (72%). Reading a prompt: 262K 414.8 to 496.7 (20%), 768K 230.2 to 364.0 (58%), 1M 189.3 to 327.0 (73%)." src="docs/img/summary-ud-light.svg" width="820">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/generating-ud-dark.svg">
    <img alt="Generating a reply with UD-Q4_K_M, tokens per second, upstream vs this fork: 4K 42.3 vs 49.1; 4K with MTP head 47.1 vs 50.4; 262K 28.7 vs 44.9; 262K with head 35.8 vs 46.4; 768K 17.3 vs 39.7; 768K with head 22.3 vs 38.3; 1M 15.2 vs 38.0" src="docs/img/generating-ud-light.svg" width="820">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/reading-ud-dark.svg">
    <img alt="Reading a prompt with UD-Q4_K_M, tokens per second, upstream vs this fork: 262K 414.8 vs 496.7; 768K 230.2 vs 364.0; 1M 189.3 vs 327.0" src="docs/img/reading-ud-light.svg" width="820">
  </picture>
</p>

<sub>Same machine, method and builds as above, on the Unsloth file (2 shards, 35.2 GB). Plain generation gains about the same as
Q4_K_M (+16% at 4K, +56% at 262K, +150% at 1M). The MTP head adds less on this file: the fork with the head is only 3% faster
than the fork without it at 4K here (50.4 against 49.1), and in the more varied requests of the per-model test below the
order is the other way round (50.7 plain against 49.0 with the head). So for this quant the head is worth little at short
context; at 262K and beyond it still helps (46.4 against 44.9 at 262K). 1M + head would need about 56 GB with an f16 context
cache, so it was not run. The 4K reading run (585.1 vs 593.0 t/s) had the changed build loaded first; the Q4_K_M
re-check in the other order shows that is a load-order effect, so 4K reading is most likely unchanged for this file
too (not re-run for this file).</sub>

## What gets faster

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/models-qwen4-dark.svg">
    <img alt="Qwen 4 35B-A3B quants, writing speed at short context in tokens/s. Q4_K_M: stock 45.1, stock + MTP head 49.1, this fork 54.0, this fork + head 58.3. Unsloth UD-Q4_K_M: stock 43.2, stock + head 44.2, this fork + head 49.0, this fork 50.7. Q5_K_M: stock + head 41.3, stock 42.1, this fork + head 45.3, this fork 48.6. Q4_0: stock 54.6, stock + head 56.0, this fork 59.3, this fork + head 61.6." src="docs/img/models-qwen4-light.svg" width="820">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/models-others-dark.svg">
    <img alt="Other tested models, change in writing speed: Qwen3-30B-A3B +5.1%, Inkling-2-Mini +1.0%, gemma-4-26B-A4B +1.0%, gpt-oss-20b +0.4%; Qwen3.5-0.8B +8.4%, Qwen3.8-27B Q8_0 +3.1%, Qwen3.8-27B UD-Q4_K_M +1.4%, gemma-3-1b +1.0%, Llama-3.1-8B Q8_0 +0.4%, Q4_K_M +0.1%" src="docs/img/models-others-light.svg" width="820">
  </picture>
</p>

<sub>Short-context writing speed from the b12973 identity runs: total tokens over total writing time across 31
requests per model (10 with the MTP head), with identical text on every model. For the Unsloth UD-Q4_K_M and
Q5_K_M files this fork is fastest without the MTP head. These requests mix lengths and
topics, so the Qwen 4 Q4_K_M figure here (+19.8%) differs a little from the 4K figure in the charts above
(+16.1%, three fixed requests after a 4K document). Through Ollama (v0.40.21 built against these changes),
qwopus3.6-coder 35B-A3B wrote 13-15% faster with identical text.</sub>

Most of the work targets shapes that only the Qwen 4 family has. The biggest wins come from its long-context
sparse attention. A few changes (command-buffer size, expert kernels, the sampler) help any model a little.

## How it stays identical

- **Speed only:** kernels are fused, reordered or narrowed. The math and its order are kept wherever the result
  could change.
- **An off switch for every change:** an environment variable restores the original llama.cpp code path. Each
  change also has a `*_VERIFY` self-check that runs both paths and reports any bit difference. The switches are
  listed in [docs/CHANGES.md](docs/CHANGES.md).
- **Checked on many models, 0 differences:**
  - **On this b12973 base:** every Qwen 4 speed request above; a long Qwen 4 validation (2,000-token generations,
    answers, a 262K-token needle test, seeded sampling, 8-turn chat); and **14 model files, 488 comparisons, 0
    differences**, KLD included: Qwen 4 Q4_0, Q4_K_M, Q5_K_M and Unsloth UD-Q4_K_M (with the MTP head), Qwen3.8-27B
    Q8_0 and UD-Q4_K_M, Qwen3-30B-A3B, Qwen3.5-0.8B, gemma-4-26B-A4B, gemma-3-1b, gpt-oss-20b, Inkling-2-Mini,
    Llama-3.1-8B Q4_K_M and Q8_0.
  - **On the same changes over llama.cpp 2ed8d09:** 8 models, 314 comparisons, KLD statistics included.
  - **What's compared:** 2,000-token generations, answers, seeded sampling, 8-turn chats and KLD on every model,
    plus the MTP draft head on Qwen 4.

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

**Newer base:** the branch [`b13793`](https://github.com/CadenGithubB/llama-qwen-metal-moe/tree/b13793) has the same changes on llama.cpp
b13793, for Ollama v0.40.26 and for models that b12973 does not support. Its numbers are in
[docs/FORK.md](https://github.com/CadenGithubB/llama-qwen-metal-moe/blob/b13793/docs/FORK.md) there.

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
- The Qwen 4 charts and table are measured on this repository's b12973 base. Some other numbers in
  docs/RESULTS.md (other models, the per-change effects) come from the same changes on a newer llama.cpp
  (2ed8d09), and are labeled so.
- 1M context plus the MTP head needs about 58 GB of GPU memory with the context cache at full (f16, unquantized) precision: more than the ~53 GB a 64 GB Mac lets the GPU use by default. A quantized context cache would make it fit, but changes the results,
  so it was not tested here.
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
