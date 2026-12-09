# Reference results (Apple M1 Max, 32 GPU cores, 64 GB)

**Setup:**
- **Model:** Qwen4-35B-A3B Q4_K_M (`bartowski/Qwen4-35B-A3B-GGUF`).
- **MTP draft head:** `ggml-org/Qwen4-35B-A3B-GGUF` `mtp-Qwen4-35B-A3B-Q8_0.gguf`, drafting up to 3 tokens.
- **Builds:** stock llama.cpp b12973 against b12973 with the patches in `patches/`. Same build settings.
- **Method:** the same method as `scripts/4-test.sh`, a different document, December 2026.

![Summary: tokens per second before and after, per context](img/summary-light.svg)

![Generating a reply, by context, with and without the MTP head](img/generating-light.svg)

![Reading a prompt, by context](img/reading-light.svg)

![Unsloth UD-Q4_K_M: summary](img/summary-ud-light.svg)

![Unsloth UD-Q4_K_M: generating a reply, by context](img/generating-ud-light.svg)

![Unsloth UD-Q4_K_M: reading a prompt, by context](img/reading-ud-light.svg)

![Qwen 4 quants: stock, MTP head and this fork, slowest to fastest](img/models-qwen4-light.svg)

![Other tested models](img/models-others-light.svg)

The `img/` folder also has dark-background versions (`*-dark.svg`). Every number in the charts is in the tables
below.

**Same text:** every request produced identical text in both builds. That holds in plain mode and with the head,
at every context length.

## Writing replies (tokens/s, mean of 3 requests × 400 tokens, temperature 0)

| context | plain: stock → modified | with MTP head: stock → modified |
|---|---|---|
| 4K | 45.0 → 52.3 (**+16%**) | 48.9 → 58.3 (**+19%**) |
| 262K | 30.1 → 47.5 (**+58%**) | 35.6 → 51.7 (**+45%**) |
| 768K | 17.6 → 42.1 (**+140%**) | 22.5 → 41.2 (**+83%**) |
| 1M | 15.4 → 40.3 (**+162%**) | does not fit: 1M + head needs about 58 GB with an f16 (unquantized) context cache; a 64 GB Mac gives the GPU about 53 GB |

## Unsloth UD-Q4_K_M (tokens/s, same method, plain: stock -> modified; with MTP head: stock -> modified)

| context | plain | with MTP head |
|---|---|---|
| 4K | 42.3 -> 49.1 (**+16%**) | 47.1 -> 50.4 (**+7%**) |
| 262K | 28.7 -> 44.9 (**+56%**) | 35.8 -> 46.4 (**+30%**) |
| 768K | 17.3 -> 39.7 (**+129%**) | 22.3 -> 38.3 (**+72%**) |
| 1M | 15.2 -> 38.0 (**+150%**) | not run (needs about 56 GB with an f16 context cache) |

Reading 6,144 more tokens: 262K 414.8 -> 496.7 (+20%), 768K 230.2 -> 364.0 (+58%), 1M 189.3 -> 327.0 (+73%).

## Reading a prompt (tokens/s, reading 6,144 more tokens with that much context already present)

| context | stock → modified |
|---|---|
| 262K | 425 → 487 (**+15%**) |
| 768K | 233 → 367 (**+58%**) |
| 1M | 191 → 332 (**+74%**) |

At 4K, reading is unchanged: 609.6 vs 577.1 t/s with the changed build loaded first and 604.3 vs 630.0 with upstream loaded first (average 607 vs 604, -0.6%). The build loaded first after a model start reads slower, which is why the test script loads the changed build first for the document and the stock build second: expect a few percent of noise at 4K either way.

## Through Ollama

Ollama v0.40.21 was built from source against these changes and tested on qwopus3.6-coder 35B-A3B (a Qwen 3.6
MoE). Replies were **+13% to +15%** faster, with identical text in 8 of 8 requests.

## Every tested model (short context, single runs, from the identity runs on b12973)

| Model | Change in writing speed |
|---|---|
| Qwen4-35B-A3B Q4_K_M | +19.8% (with the MTP head +18.6%) |
| Qwen4-35B-A3B UD-Q4_K_M (Unsloth) | +17.4% (with the head +10.8%) |
| Qwen4-35B-A3B Q5_K_M | +15.3% (with the head +9.5%) |
| Qwen4-35B-A3B Q4_0 | +8.6% (with the head +10.0%) |
| Qwen3.5-0.8B | +8.4% |
| Qwen3-30B-A3B | +5.1% |
| Qwen3.8-27B Q8_0 / UD-Q4_K_M | +3.1% / +1.4% |
| Inkling-2-Mini, gemma-4-26B-A4B, gemma-3-1b | about +1% |
| gpt-oss-20b, Llama-3.1-8B | under +0.5% (unchanged) |

All 14 model files produced text identical to stock (488 comparisons, KLD included). Changes under about 2% are
within run-to-run noise.

## Memory on a 64 GB Mac

- **GPU limit:** by default macOS lets the GPU use about 53 GB.
- **Model files (on disk):**
  - Q4_0: 32.2 GB
  - UD-Q4_K_M: 35.2 GB
  - Q4_K_M: 37.3 GB
  - Q5_K_M: 43.1 GB
  - Q6_K: 53.3 GB
  - head: 2.0 GB
- **The GPU needs less than the file size.** A Qwen 4 file contains a per-layer embedding lookup table that stays in
  ordinary memory and is read one row at a time, so it does not count against the GPU limit. In the Q4_K_M file
  it is 14.1 GB (Q5_0, `per_layer_token_embd.weight`), and llama.cpp's own memory planner projected 21.7 GiB (23.3 GB)
  of GPU memory for Q4_K_M at 4K context: the file minus the table. Unsloth UD-Q4_K_M projected 22.2 GiB. The table
  size has not been checked in the other files yet, so their GPU needs (roughly file size minus table) are not
  measured. The Q6_K file in particular was assumed not to fit and has not been tried.
- **Conversation memory, on top of the model:** the same for every quant. About 7 GB at 262K, 14 GB at 512K, 20 GB
  at 768K and 26 GB at 1M. The head adds about 10% of that.
- **Tested combinations:**
  - Q4_K_M at 512K with the head and the vision file runs fully on the GPU.
  - 1M fits without the head, not with it: with the head it needs about 58 GB at full (f16, unquantized) context
    precision.
