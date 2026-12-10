# Measured results

**Base of the numbers:** the first section is measured on this repository's base, llama.cpp b12973, against
b12973 with these changes. The later sections were measured earlier with the same changes applied to llama.cpp
commit 2ed8d09, a newer llama.cpp, and say so. The changes are the same commits; the llama.cpp underneath differs.

## Qwen 4 on b12973 (this repository)

2026-12-09, `RECORD.md` section "b12973 re-measurement". Qwen4-35B-A3B Q4_K_M (`bartowski/Qwen4-35B-A3B-GGUF`),
MTP head `ggml-org/Qwen4-35B-A3B-GGUF` `mtp-Qwen4-35B-A3B-Q8_0.gguf` (draft max 3). A long document is read once
by the changed build and its state restored for upstream; then 3 requests × 400 tokens, temperature 0. Text was
identical between the builds in every request.

| context | plain: upstream → changed | with MTP head: upstream → changed |
|---|---|---|
| 4K | 45.01 → 52.26 (+16.1%) | 48.91 → 58.29 (+19.2%) |
| 262K | 30.05 → 47.46 (+57.9%) | 35.63 → 51.65 (+45.0%) |
| 768K | 17.59 → 42.14 (+139.6%) | 22.51 → 41.21 (+83.0%) |
| 1M | 15.41 → 40.30 (+161.5%) | does not fit: 58,012 MiB needed with an f16 (unquantized) context cache, 53,083 MiB free on 64 GB |

Reading 6,144 more tokens at that depth (tokens/s, one run each):

| context | upstream → changed |
|---|---|
| 4K | 609.6 → 577.1 with the changed build loaded first; 604.3 → 630.0 with upstream loaded first (re-check, 2026-12-09); averaged over both orders 606.9 → 603.6 (−0.6%, unchanged). Not in the charts because the result depends on which build loads first. |
| 262K | 425.1 → 487.2 (+14.6%) |
| 768K | 232.6 → 366.8 (+57.7%) |
| 1M | 191.1 → 332.0 (+73.7%) |

Load-order check at 4K (2026-12-09, upstream b12973 loaded and read the document first, changed build second): plain
writing 45.07 → 54.27 tokens/s (+20.4%), with the MTP head 49.89 → 59.08 (+18.4%), text identical. The tables above measure
the changed build first, so they slightly understate it (+16.1% and +19.2% there).

Whole-document reading by the changed build: 605.7 (4K), 539.2 (262K), 463.8 (768K), 433.1 (1M) tokens/s.

### Qwen4-35B-A3B UD-Q4_K_M (Unsloth, `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M, 2 shards, 35.2 GB) on b12973

2026-12-09, `RECORD.md` section "b12973 depth run, Unsloth". Same method and MTP head as the Q4_K_M table above. Text was
identical between the builds in every request.

| context | plain: upstream → changed | with MTP head: upstream → changed |
|---|---|---|
| 4K | 42.30 → 49.09 (+16.0%) | 47.06 → 50.36 (+7.0%) |
| 262K | 28.72 → 44.92 (+56.4%) | 35.75 → 46.42 (+29.8%) |
| 768K | 17.32 → 39.73 (+129.4%) | 22.30 → 38.28 (+71.7%) |
| 1M | 15.19 → 38.00 (+150.2%) | not run: about 56 GB needed with an f16 context cache, 53 GB available on 64 GB |

Reading 6,144 more tokens at that depth (tokens/s, one run each, changed build loaded first):

| context | upstream → changed |
|---|---|
| 4K | 593.0 → 585.1 (−1.3%; not used in the charts, see the Q4_K_M note) |
| 262K | 414.8 → 496.7 (+19.7%) |
| 768K | 230.2 → 364.0 (+58.1%) |
| 1M | 189.3 → 327.0 (+72.7%) |

**Per-model writing speed on b12973** (`studio/model_speeds.py` over the all-models identity runs: total tokens /
total writing time across the gen, answers, seed and chat requests; short context; single runs):

| model | mode | b12973 | changed | change |
|---|---|---|---|---|
| Qwen4-35B-A3B Q4_K_M (bartowski) | plain | 45.10 | 54.01 | +19.8% |
| Qwen4-35B-A3B Q4_K_M | MTP head | 49.14 | 58.26 | +18.6% |
| Qwen4-35B-A3B UD-Q4_K_M (Unsloth) | plain | 43.18 | 50.70 | +17.4% |
| Qwen4-35B-A3B UD-Q4_K_M | MTP head | 44.19 | 48.98 | +10.8% |
| Qwen4-35B-A3B Q5_K_M | plain | 42.13 | 48.56 | +15.3% |
| Qwen4-35B-A3B Q5_K_M | MTP head | 41.34 | 45.26 | +9.5% |
| Qwen4-35B-A3B Q4_0 | plain | 54.64 | 59.33 | +8.6% |
| Qwen4-35B-A3B Q4_0 | MTP head | 56.03 | 61.61 | +10.0% |
| Qwen3-30B-A3B Q4_K_M | plain | 72.94 | 76.66 | +5.1% |
| Qwen3.5-0.8B Q8_0 | plain | 161.92 | 175.58 | +8.4% |
| Qwen3.8-27B Q8_0 | plain | 11.96 | 12.33 | +3.1% |
| Qwen3.8-27B UD-Q4_K_M | plain | 13.45 | 13.64 | +1.4% |
| Inkling-2-Mini UD-Q4_K_M | plain | 17.53 | 17.71 | +1.1% |
| gemma-4-26B-A4B UD-Q4_K_M | plain | 57.83 | 58.41 | +1.0% |
| gemma-3-1b Q8_0 | plain | 146.36 | 147.81 | +1.0% |
| gpt-oss-20b MXFP4 | plain | 72.90 | 73.20 | +0.4% |
| Llama-3.1-8B Q8_0 | plain | 40.08 | 40.24 | +0.4% |
| Llama-3.1-8B Q4_K_M | plain | 45.45 | 45.48 | +0.1% |

Changes under about 2% are within run-to-run noise. Qwen3.5-0.8B shares the recurrent-layer design of Qwen 4,
so some of the changes apply to it as well.

**Identity on b12973** (`studio/b12973_numbers.sh`, long validation and all-models stages):
- **Long Qwen 4 validation:** 2,000-token generations, answers, a 262K needle test, seeded sampling and an 8-turn
  chat were all identical. Its KLD check was covered by the all-models run below (Qwen4 Q4_K_M).
- **All models, 14 files, 488 comparisons, 0 differences** (KLD statistics block equal to upstream's own control
  on every file), `RECORD.md` "b12973 identity, all models":
  - Qwen4-35B-A3B Q4_0, Q4_K_M, Q5_K_M and Unsloth UD-Q4_K_M: 42 comparisons each, plain and with the MTP head.
    Q6_K (53.3 GB file) was not in this run: it was skipped on the wrong assumption that it would not fit on the GPU.
    It fits (its per-layer lookup table stays in ordinary memory); its depth run below gave identical text in every request.
  - Qwen3.8-27B Q8_0 and UD-Q4_K_M: 32 each.
  - gemma-3-1b Q8_0, gemma-4-26B-A4B UD-Q4_K_M, gpt-oss-20b MXFP4, Inkling-2-Mini UD-Q4_K_M, Llama-3.1-8B Q4_K_M
    and Q8_0, Qwen3-30B-A3B Q4_K_M, Qwen3.5-0.8B Q8_0: 32 each.


Every number here is copied from the project's measurement notes. The notes themselves are not in this
repository; each section names the note it comes from (`RECORD.md` = the Studio run record,
`results/studio-20261207-reading-and-matrix/RECORD.md`; `improvements/NN-*.md` = one note per change).

Machines:
- **M1 Max** (Apple M1 Max, 32 GPU cores, 64 GB): all speed numbers and all model-level identity checks.
- **base M1** (Apple M1, 8 GPU cores, 8 GB): unit tests (test-backend-ops, test-llama-archs) and script trials only.
  Its speed numbers are not results and are not quoted here.

In the sections below, "upstream" is llama.cpp commit 2ed8d09 built the same way, unless a section says
b12973. Main model: Qwen4-35B-A3B Q4_K_M; "MTP head" is the Qwen 4 MTP draft head (Q8_0), draft max 3.
"Identical" means the same generated text (server tests) or the same logit fingerprint (depth bench).

### Qwen4-35B-A3B Q5_K_M and Q6_K on b12973

2026-12-09, `RECORD.md` "overnight (update 113)". Same method and MTP head as the tables above; text identical between
the builds in every request. Measured before change 19 (which adds about 5% to Q5_K_M generation).

| context | Q5_K_M plain | Q5_K_M + MTP head | Q6_K plain | Q6_K + MTP head |
|---|---|---|---|---|
| 4K | 41.48 → 47.25 (+13.9%) | 44.83 → 46.81 (+4.4%) | 43.45 → 50.87 (+17.1%) | 48.66 → 54.54 (+12.1%) |
| 262K | 28.49 → 43.52 (+52.8%) | 32.14 → 40.99 (+27.5%) | 29.35 → 46.23 (+57.5%) | 35.40 → 46.40 (+31.1%) |
| 768K | 17.09 → 38.36 (+124.5%) | does not fit (55.0 GB) | 17.36 → 42.08 (+142.4%) | does not fit (58.6 GB) |

Reading 6,144 more tokens at depth, upstream → changed: Q5_K_M 262K 419.6 → 493.6 (+17.6%), 768K 230.1 → 359.1 (+56.1%);
Q6_K 262K 425.5 → 493.3 (+15.9%), 768K 230.9 → 358.6 (+55.3%). Memory (fit planner, plain / with head): Q5_K_M 4K 26.0 / 28.0 GB,
262K 33.3 / 36.9, 768K 48.1 / 55.0; Q6_K 4K 29.6 / 31.7, 262K 36.9 / 40.5, 768K 51.7 / 58.6. Q6_K writes faster than Q5_K_M at every
depth; change 19 narrows that gap.

## Qwen 4, llama-server, on llama.cpp 2ed8d09 (earlier measurement)

2026-12-08, `RECORD.md` section "srv-all20". 400 tokens x 3 requests (write-code, edit-code, prose),
temperature 0. Mean tokens/s:

| setup | upstream | all20 |
|---|---|---|
| plain, 4096 context | 44.65 | 53.57 |
| MTP head, 4096 | 52.02 | 61.05 |
| plain, 262144 | 29.92 | 48.12 |
| MTP head, 262144 | 37.92 | 56.01 |
| unsloth UD-Q4_K_M, plain, 4096 | 42.35 | 49.27 |
| unsloth UD-Q4_K_M, MTP head, 4096 | 47.71 | 53.34 |

Every configuration gave the same text as upstream in the same mode. (The upstream MTP number at 262144 was 39.27
in the all19 run of the same day; run-to-run variation of upstream.)

## Qwen 4, reading a prompt at depth (upstream vs the first 11 changes)

2026-12-07, `RECORD.md` section "Full comparison, upstream vs all11". Each run loads a saved context of the given
length, reads 6144 more tokens in batches of 2048, then generates 32 tokens; 3 rounds, medians. Identical
fingerprints. The changes after the eleventh target generation; a later one (last-block query skip) raised
reading at 1M further, 322.8 -> 335.2 tokens/s.

| context already in place | upstream read tokens/s | all11 read tokens/s | change |
|---|---|---|---|
| 4096 | 622.1 | 619.0 | same (noise) |
| 262144 | 426.6 | 490.4 | +15% |
| 1M | 193.7 | 321.7 | +66% |

Reading a whole 262k document from empty with all20: 504.2 -> 558.5 tokens/s (long validation, below).

## Qwen 4 at 1M context

Not measured with all20. The latest 1M generation number is for an earlier stage (all15, the first 11 commits of `main`),
2026-12-07, `RECORD.md` section "all15 vs upstream at 1M": llama-depth-bench, 3 rounds,
upstream 67.87 ms/token, all15 25.50 ms/token (-62.4%, 14.7 -> 39.2 tokens/s), identical (fingerprint
f75a96295e76d4bc). The MTP head at 1M was not measured.

Prompt reading at 1M (all11 + last-block skip, 2026-12-07, `RECORD.md` "38 last-block query skip"):
upstream 5.213 ms per token read, this stage 2.983 ms; identical.

## qwopus3.6-coder 35B-A3B Q4_K_M (arch qwen35moe), plain

2026-12-08, `RECORD.md` section "qwopus3.6-coder". Loaded from Ollama's blob file by llama-server.
Same text as upstream in all 6 requests.

| context | upstream tokens/s | all20 tokens/s | change |
|---|---|---|---|
| 4096 | 67.25 / 66.90 / 67.03 | 76.61 / 76.38 / 76.49 | +14.1% |
| 65536 | 39.96 / 39.95 / 39.98 | 43.01 / 42.99 / 43.00 | +7.6% |

## Ollama stopgap (Ollama v0.40.21 + llama.cpp b12973 + the same changes)

2026-12-08, `RECORD.md` section "Ollama stopgap". qwopus3.6-coder 35B-A3B Q4_K_M through the Ollama API,
context 24576, 400 tokens, temperature 0, 2 rounds, same llama-server flags for both:
- text identical 8 of 8;
- generation: installed Ollama 69.2-69.8 tokens/s, stopgap 78.8-79.6 (x1.13-1.15);
- long prose (15,930-token prompt): 57.6 -> 64.6 tokens/s (x1.12);
- prompt reading x1.0-1.17.

See [OLLAMA.md](OLLAMA.md).

## Identity across models (all20 vs upstream)

2026-12-08, `RECORD.md` section "All-models validation". 266 comparisons, 0 differences:
gemma-3-1b Q8_0, gemma-4-26B-A4B UD-Q4_K_M, gpt-oss-20b MXFP4, Inkling-2-Mini UD-Q4_K_M,
Llama-3.1-8B Q4_K_M, Qwen3-30B-A3B Q4_K_M, Qwen3.8-27B UD-Q4_K_M (32 comparisons each: 2000-token generation,
answers, seeded sampling, 8-turn chat, KLD statistics block equal to upstream's own control) and unsloth
Qwen4-35B-A3B UD-Q4_K_M with the MTP head (42 comparisons).

Most changes target shapes that only Qwen 4 has (for example the narrow Q8_0 matrices exist only in the Qwen 4
files and the MTP heads, `RECORD.md` "PR 01 path check"); some (command-buffer size, expert kernel paths,
sampler scan) are general.

### Speed per model from the same run

`RECORD.md` section "Speed per model from the all-models validation". Mean tokens/s over all generation,
answer, seeded and chat requests, short context, single runs one after the other (not interleaved, no repeat
rounds), so small differences are within noise. This was an identity run, not a speed benchmark.

| model | upstream | all20 | change |
|---|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_M, plain | 43.1 | 49.6 | +15.1% |
| Qwen4-35B-A3B UD-Q4_K_M, MTP head | 48.5 | 54.1 | +11.5% |
| Qwen3-30B-A3B Q4_K_M | 73.2 | 76.7 | +4.8% |
| Qwen3.8-27B UD-Q4_K_M | 13.4 | 13.8 | +2.6% |
| gemma-4-26B-A4B UD-Q4_K_M | 57.7 | 58.7 | +1.7% |
| gpt-oss-20b MXFP4 | 72.0 | 73.1 | +1.6% |
| Inkling-2-Mini UD-Q4_K_M | 18.2 | 18.3 | +0.9% |
| Llama-3.1-8B Q4_K_M | 45.3 | 45.3 | +0.0% |
| gemma-3-1b Q8_0 | 146.5 | 146.0 | -0.3% (within noise) |

## Long validation, Qwen 4 + MTP head (all20 vs upstream)

2026-12-08, `RECORD.md` section "Long validation". 48 comparisons, all identical:
- 2000-token generations 20/20 (plain and MTP head);
- answers 10/10 (thinking off; math, logic, a 40-item list, translation, JSON all correct in both builds);
- needle in a 261,648-token document 6/6 (all 5 facts found by both builds; top-20 probabilities of the reply
  identical);
- seeded sampling 3/3 (temperature 0.8, seed 42);
- 8-turn chat with cache reuse 8/8.
- KLD (-c 4096, 20 chunks): all20's statistics block identical to upstream's own control (max KLD 0.000065,
  same top token 99.998%).
Speeds in the same run: plain generation 45.3-46.0 -> 53.4-55.2 tokens/s; reading 262k of text
504.2 -> 558.5 tokens/s.

## Per-change numbers

See [CHANGES.md](CHANGES.md) (one section per commit, each with its source note).
