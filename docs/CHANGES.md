# Changes

One section per commit, in commit order. The commits were written and measured on llama.cpp commit 2ed8d09 and
carried unchanged onto this repository's b12973 base, so the numbers below are from the 2ed8d09 build. Each was measured on the M1 Max with Qwen4-35B-A3B
Q4_K_M unless it says otherwise. Source notes are named in each section (paths in the project's measurement
workspace, not in this repository; see [RESULTS.md](RESULTS.md)). Every change can be turned off at run time with
the environment variable named under "Off switch"; with the switch set, the original llama.cpp code path runs.
Self-check (`*_VERIFY`) switches run both paths and mark any bit difference.

## 1. metal : sparse-attention index scan, direct indexer keys, conv-state and gate fusions

Four changes that exist only as one combined patch (all4); they touch the same
fusion and op files and do not split cleanly, so they are one commit:
- the sparse-attention index list for single-token decode is built by one
  threadgroup per chunk plus a merge instead of one threadgroup per row;
- the lightning indexer reads the f16 key cache rows through the index list
  instead of a GET_ROWS copy to f32;
- conv-state fusion: CONCAT + CPY + SSM_CONV + SILU of the recurrent layers in
  one kernel (non-replay path, at most 32 tokens). The GDN prologue fusion is
  also in the patch but stays off unless GGML_METAL_GDN_PRO is set, because its
  output is not bit-identical;
- hyper-connection gate: SCALE + silu in one kernel.

Why: at long context the index scan and the key copy grow with depth; the
fusions remove kernels and barriers from every token.

Measured on the M1 Max, Qwen4-35B-A3B Q4_K_M, 2026-12-06 (results/improvements/04-combined.md):
the first three changes (all3) against upstream, 262144 depth 33.71 -> 23.76
ms/token (-29.5%), 4096 depth 22.01 -> 21.19 ms (-3.7%). With all four, 1M
depth 32.11 ms against upstream 68.15 ms (results/improvements/07-top-k-two-step.md). The gate
merge alone was not measured on the M1 Max (results/improvements/06-gate-scale-silu.md).

Identity: same logit fingerprints as upstream at 262144 and 4096 in every run;
Metal test-backend-ops 21703/21703 on the M1 with all four.

Off switches: GGML_METAL_FA_IDX_SERIAL, GGML_METAL_INDEXER_GATHER_OFF,
GGML_METAL_NO_SSM_STATE, GGML_METAL_HC_SCALE_SILU_OFF.

## 2. metal : indexer loads evenly spaced keys straight from the cache rows

In the gather form of the lightning indexer each simdgroup checks whether its
8 keys are evenly spaced rows of the f16 cache (Qwen 4 pools every 4th cell);
if so it loads its K tile directly with that row stride instead of staging the
keys through threadgroup memory. The arithmetic is unchanged.

Measured on the M1 Max, 1M depth, same binary on/off, 2026-12-07
(results/improvements/08-indexer-direct-load.md): 27.61 -> 27.32 ms/token (-1.0%) and
27.57 -> 27.33 ms (-0.9%) in two runs.

Identity: fingerprint on and off equals upstream's at 1M; indexer tests 60/60
on the M1 with the change on, self-check on and change off.

Off switch: GGML_METAL_INDEXER_DIRECT_OFF.

## 3. metal : two-step single-row top-k for wide rows

For one f32 row of at least 32768 columns, 32 threadgroups each pick the
candidates of their chunk, then one threadgroup selects among them. Falls back
to the stock selection on ties it cannot place. Kept set and output order are
the same as the stock kernel.

Why: at 1M depth TOP_K cost 5.18 ms of a 32.1 ms token; the stock kernel
reads the whole row 6 times with one threadgroup.

Measured on the M1 Max, alone on upstream, 2026-12-07 (results/improvements/07-top-k-two-step.md):
1M depth 68.13 -> 63.21 ms/token (-7.2%), 262144 depth 33.90 -> 33.26 ms
(-1.9%), faster in every round.

Identity: same fingerprints as upstream; TOP_K tests 656/656 on the M1 in on,
self-check and off modes.

Off switch: GGML_METAL_TOP_K_TWO_OFF (self-check: GGML_METAL_TOP_K_TWO_VERIFY).

## 4. metal : narrow Q8_0 mat-vec launches only the simdgroups that have work

For Q8_0 rows of at most 1024 columns the mat-vec now uses
min(4, ceil(blocks/8)) simdgroups instead of a fixed 4; the extra simdgroups
never entered the loop and only added +0.0 to the reduction.

Measured on the M1 Max, 262144 depth, same binary on/off, 2026-12-07
(results/improvements/09-narrow-q8-simdgroups.md, results/studio-20261207-reading-and-matrix/RECORD.md section 3): 22.72 -> 21.75 ms/token
(-4.3%), faster in every round.

Identity: fingerprint 6ad06551ca3484b4 on and off (= upstream); MUL_MAT
2874/2874 on the M1 with the change on and off.

Off switch: GGML_METAL_MV_NARROW_OFF.

## 5. metal : 512-column Q4_K expert mat-vec uses the idle half of each simdgroup

A 512-column Q4_K row has 2 blocks, so lanes 16..31 of the upstream kernel
did nothing. A new kernel lets those lanes compute the next rows with the same
roles, so each simdgroup covers 4 rows instead of 2 (MUL_MAT_ID, ne00 == 512,
rows a multiple of 4).

Measured on the M1 Max, 262144 depth, same binary on/off, 2026-12-07
(results/improvements/10-q4k-512-expert-kernel.md, results/studio-20261207-reading-and-matrix/RECORD.md section 5): 21.98 -> 21.53 ms/token
(-2.0%), faster in every round.

Identity: fingerprint unchanged (= upstream); MUL_MAT_ID 1249/1249 on the M1 in
on, bitwise self-check and off modes.

Off switch: GGML_METAL_MVID_H2_OFF (self-check: GGML_METAL_MVID_H2_VERIFY).

## 6. metal : short-row Q8_0 mat-vec without the threadgroup reduction

For Q8_0 rows of at most 256 columns, a new kernel sums in registers
(simd_sum) instead of through threadgroup memory and two barriers, with 4 rows
per simdgroup and 8 simdgroups per threadgroup (picked by a sweep on the M1
Max).

Measured on the M1 Max, 4096 depth, 2026-12-07 (results/improvements/11-short-row-q8-kernel.md):
19.44 -> 19.22 ms/token (-1.1%) with the default layout.

Identity: every layout gave the upstream fingerprint; MUL_MAT 2894/2894 on the
M1 in on, self-check and off modes.

Off switch: GGML_METAL_MV_SHORT_OFF (self-check: GGML_METAL_MV_SHORT_VERIFY).

## 7. metal : faster mask scan in batched sparse attention

kernel_flash_attn_ext_vec_idx turns each query's mask row into an index list.
It now skips a whole step of entries when they are all -inf (f16 bit pattern
0xFC00) and tests the rest one by one exactly as before. Integer logic only.
This speeds up prompt reading at long context.

Measured on the M1 Max, prompt reading, same binary on/off, 2026-12-07
(results/improvements/12-fast-mask-scan.md): 1M depth 5.048 -> 3.849 ms/token (-23.7%) with a
step of 8; with the default step of 32, 5.104 -> 3.543 ms (median of 2
rounds). 262144 depth 2.297 -> 2.177 ms (-5.2%). 4096 unchanged.

Identity: read fingerprints equal upstream's at every depth; FLASH_ATTN_EXT
5604/5604 on the M1 with the change on and off.

Off switch: GGML_METAL_FA_SCAN_FAST_OFF (GGML_METAL_FA_SCAN_STEP sets the step).

## 8. metal : lightning indexer scores several queries per multiply round

A multiply round of the indexer is an 8 x 8 simdgroup product; with 4 indexer
heads upstream fills 4 rows and leaves 4 zero. The rows now hold the heads of
8/nh queries, so one round scores two queries for Qwen 4. Affects prompt
reading only (single-token decode has one query).

Measured on the M1 Max, prompt reading, same binary on/off, 2026-12-07
(results/improvements/13-indexer-pack.md): 262144 depth 2.183 -> 2.035 ms/token (-6.8%),
1M depth 3.545 -> 3.096 ms (-12.7%), faster in every round.

Identity: read fingerprints equal upstream's; indexer tests 132/132 on the M1
under the bitwise self-check.

Off switch: GGML_METAL_INDEXER_PACK_OFF.

## 9. metal : fold the gate Q8_0 mat-vec, SCALE and silu into one kernel

Each of the 80 hyper-connection gates per token ran MUL_MAT (Q8_0,
8192 -> 260) and then the merged SCALE + silu kernel with a barrier between
them. A new fusion computes the mat-vec exactly as the standard kernel and
writes the SCALE and silu outputs from the same store. Single token only.

Measured on the M1 Max, 262144 depth, same binary on/off, 2026-12-07
(results/studio-20261207-reading-and-matrix/RECORD.md, "39 gate down fold"): 21.34 -> 21.27 ms/token (-0.08 ms, -0.4%),
faster in every round.

Identity: self-check clean on the real model at 262k, fingerprints equal
upstream; 12/12 new cases on the M1 under the bitwise self-check
(results/improvements/19-gate-down-fold.md).

Off switch: GGML_METAL_GATE_DOWN_FOLD_OFF (self-check:
GGML_METAL_GATE_DOWN_FOLD_VERIFY).

## 10. qwen4exp : skip the last block's query side in passes without output

While reading a prompt most passes have no output row, but the last block
still computed its whole query side (indexer scoring, top-k, Q projection,
attention, gate, output projection) and then cropped it to zero rows. In such
passes it now builds only the cache writes (K, V, indexer keys and pooled
keys). Used only when the model has another sparse-attention block.
The skip changed the memory layout planned for the next generation graph and
cost about 0.4 ms per generated token; the next pass with outputs now
re-reserves with the start-up worst-case parameters, which restores the
start-up layout.

Measured on the M1 Max, 2026-12-07 (results/studio-20261207-reading-and-matrix/RECORD.md, "38 last-block query skip" and
"Layout fix"; results/improvements/18-last-block-query-skip.md, results/improvements/24-last-block-skip-layout-fix.md):
prompt reading on vs off, 1M depth 3.098 -> 2.983 ms/token (-3.7%),
262144 depth -1.0% / -0.9%, 4096 depth -1.8% / -1.6% (two runs). Generation at 4096: skip off 18.92 ms,
skip without the layout fix 19.29 ms, skip with the fix 18.89 ms.

Identity: fingerprints equal upstream's; test-llama-archs state comparison
byte-identical with the skip on and off.

Off switches: LLAMA_QWEN4_LAST_BLOCK_SKIP_OFF (no skip),
LLAMA_LAYOUT_RESERVE_OFF (layout fix only).

## 11. metal : encode 512 nodes per command buffer instead of 256

The graph is committed in chunks of 512 nodes (upstream 256). Only the grouping
of nodes into command buffers changes, never a kernel or its inputs. The chunk
size and related constants can be set for experiments.

Measured on the M1 Max, 2026-12-07 (results/studio-20261207-reading-and-matrix/RECORD.md, "35 chunk sweep" and "all13"):
generation vs 256 in the same binary, 4096 depth -0.31 ms/token, 262144 depth
-0.24 ms; on all13 at 262144, 21.22 -> 21.02 ms (-0.9%), faster in every
round.

Identity: every sweep row equal to upstream's fingerprint.

Off switch: GGML_METAL_CB_CHUNK_OFF (exact upstream behaviour); also
GGML_METAL_CB_CHUNK, GGML_METAL_CB_FIRST, GGML_METAL_N_CB, GGML_METAL_QUEUE_MAX.

## 12. metal : shape constants for the expert mat-vec of few-token passes

The expert (MUL_MAT_ID) mat-vec gets its shape as function constants, so the
compiler can specialise the loops. This mostly helps the 2-4 token passes that
check MTP drafts.

Measured on the M1 Max, 4096 depth, 3 rounds, 2026-12-07 (results/studio-20261207-reading-and-matrix/RECORD.md, "cpx in the
model"; results/improvements/28-cpx-expert-kernel-shape-constants.md): 4-token pass
30.595 -> 29.928 ms (-2.2%), plain generation 18.95 -> 18.69 ms/token
(-1.4%), faster in every round.

Identity: fingerprints equal upstream's; MUL_MAT_ID 1281/1281 on the M1 Max
with the change on, self-check on and off.

Off switch: GGML_METAL_MVID_FC_OFF (self-check: GGML_METAL_MVID_FC_VERIFY).

## 13. metal : keep the upstream expert kernel for Q4_K with more columns than rows

Q4_K expert matrices with more columns than rows (2048 > 512 in Qwen 4) keep
the upstream kernel instead of the shape-constant one.

Why: on the M1 Max that shape was +3.0 to +4.9% slower per call with the
constants at 2-4 tokens, every round (results/studio-20261207-reading-and-matrix/RECORD.md, "cpx kernel alone"). At model level
the filter made no measurable difference (all18 with and without it, results/studio-20261207-reading-and-matrix/RECORD.md
"srv-all18 on the Studio"); it is kept on the kernel-level evidence.

Identity: MUL_MAT_ID 1281/1281 with defaults and with GGML_METAL_MVID_FC_ALL.

Switch: GGML_METAL_MVID_FC_ALL=1 gives every Q4_K shape the constants again.

## 14. metal : gate fold and two-step top-k for 2-8 token passes

Extends two single-token paths to the few-token passes that check MTP drafts:
- gate fold at 2..8 tokens: a copy of the few-row Q8_0 MMA kernel whose store
  also writes the SCALE and silu outputs;
- two-step top-k for 2..4 rows (each row its own scratch), by default only for
  wide rows.

Measured on the M1 Max, 4-token pass with all tokens giving logits, 3 rounds,
2026-12-07 (results/studio-20261207-reading-and-matrix/RECORD.md, "cpg gate fold and top-k"; results/improvements/29-cpg-check-pass.md):
4096 depth 31.659 -> 31.170 ms per pass (-0.489 ms), 262144 depth
35.813 -> 35.262 ms (-0.552 ms), faster in every round.

Identity: output equal to upstream at 4096 and 262144, self-check clean, gate
fold fired.

Off switches: GGML_METAL_GATE_FOLD_ROWS_OFF, GGML_METAL_TOP_K_ROWS_OFF
(self-checks: GGML_METAL_GATE_FOLD_ROWS_VERIFY, GGML_METAL_TOP_K_TWO_VERIFY).

## 15. metal : two-step top-k for 2-4 rows from 65536 columns

Lowers the width at which several rows take the two-step top-k from 131072 to
65536 score columns (about 262k tokens of context).

Measured on the M1 Max, 262144 depth, 4-token pass, 2026-12-07 (results/studio-20261207-reading-and-matrix/RECORD.md, "cpg gate
fold and top-k", topk-wide row): 35.813 -> 35.374 ms per pass (-0.439 ms).

Identity: TOP_K 884/884 on the M1 Max, also with GGML_METAL_TOP_K_TWO_VERIFY
(results/studio-20261207-reading-and-matrix/RECORD.md, "srv-all18 on the Studio").

Switches: GGML_METAL_TOP_K_ROWS_MIN_COLS=131072 restores the previous limit;
GGML_METAL_TOP_K_ROWS_OFF turns the multi-row form off.

## 16. common, server : greedy argmax scan for the slot sampler, skip the draft prompt copy

- At temperature 0 the server's slot sampler picks the token with an argmax
  scan instead of running the full sampler chain. Only samplers that opt in use
  it (only the server slot sampler does), so examples/speculative and the MTP
  draft samplers keep the full chain.
- The speculative draft no longer copies the prompt tokens every cycle when the
  slot has no media.

Measured on the M1 Max, depth about 4k, 2026-12-07 (results/studio-20261207-reading-and-matrix/RECORD.md, "cps MTP cycle
split"; results/improvements/30-cps-mtp-cycle.md): plain 53.59 -> 54.06 tokens/s (+0.9%), with
the MTP head +0.0 to +0.4%. Together with the two previous commits (all18
against all15, 2026-12-08, results/studio-20261207-reading-and-matrix/RECORD.md): +2.0% plain / +3.2% with head at 4096,
+3.6% / +3.7% at 262144.

Identity: 33 text comparisons against upstream all the same; scan self-check 0
mismatches over 1200 plain and 1200 head tokens; prompt copy self-check 0
mismatches over 484 copies.

Off switches: LLAMA_SAMPLER_ARGMAX_OFF, LLAMA_SPEC_PROMPT_OFF (self-checks:
LLAMA_SAMPLER_ARGMAX_VERIFY, LLAMA_SPEC_PROMPT_VERIFY).

## 17. metal : replay conv history fusion for MTP/draft mode

In MTP/draft mode every recurrent layer builds its conv input with GET_ROWS,
CONCAT, CPY, CONT(TRANSPOSE), SSM_CONV and SILU. The existing conv-state fusion
only matched the non-replay graph. A new kernel does the replay form in one
pass (one thread per channel and sequence), with the same arithmetic as the
SSM_CONV + SILU path.

Measured on the M1 Max, llama-server, 2026-12-08 (results/studio-20261207-reading-and-matrix/RECORD.md, "srv-all19";
results/improvements/37-replay-conv-fuse.md): with the MTP head +3.0% at 4096 (59.00 -> 60.78
tokens/s), +2.8% at 262144, +2.7% on the unsloth UD quant at 4096. Plain
decoding unchanged, as expected.

Identity: every configuration same text as upstream at 4096 and 262144 and on
the UD quant; SSM_CONV_STATE 93/93 with defaults, self-check and off.

Off switch: GGML_METAL_SSM_REPLAY_OFF (self-check: GGML_METAL_SSM_REPLAY_VERIFY).

## 18. metal : k-pool mean in one kernel reading the f16 cache

Qwen 4 makes one pooled indexer key per block of 4 cache rows with GET_ROWS,
CONT, three ADDs and a SCALE. A new fusion runs those nodes as one kernel that
reads the f16 rows straight from the cache and adds them in the same order.

Measured on the M1 Max, llama-server, 2026-12-08 (results/studio-20261207-reading-and-matrix/RECORD.md, "srv-all20";
results/improvements/38-kpool-mean.md): plain +0.8% at 4096 (53.12 -> 53.57 tokens/s) and at
262144 (47.73 -> 48.12), with the MTP head +0.4% / +0.7%, unsloth UD quant
+0.5% / +0.4%.

Identity: every configuration same text as upstream at 4096, 262144 and on the
UD quant; KPOOL_MEAN 85/85 with defaults, self-check and off.

Off switch: GGML_METAL_KPOOL_MEAN_OFF (self-check: GGML_METAL_KPOOL_MEAN_VERIFY).

## 19. metal : 512-column Q5_K expert mat-vec uses the idle half of each simdgroup

The Q5_K form of change 5. A 512-column Q5_K row has 2 blocks, and the upstream kernel hands block `tiisg%4` to each
lane, so the lanes with `tiisg%4` of 2 or 3 did nothing. The new kernel gives those lanes the roles of their partner lanes
for the next rows, then sums every row in the upstream lane layout (the second set of rows is moved into place with
`simd_shuffle_xor(v, 2)` before the same `simd_sum`). It applies to MUL_MAT_ID with ne00 == 512: the expert
down-projections of Q5_K files such as Q5_K_M and Unsloth's UD-Q4_K_M.

Measured on the M1 Max, same binary on/off, 2026-12-10 (`RECORD.md` "update 115"), generation tokens/s, tg128, median of 8:

| model | fresh context | after 4096 tokens |
|---|---|---|
| Qwen4-35B-A3B Q5_K_M | 47.89 → 50.23 (+4.9%) | 46.54 → 49.20 (+5.7%) |
| Qwen4-35B-A3B UD-Q4_K_M (Unsloth) | 49.95 → 52.85 (+5.8%) | 48.89 → 51.64 (+5.6%) |
| Qwen4-35B-A3B Q4_K_M (no Q5_K tensors, control) | 1.002 | 1.005 |

Identity: 300-token greedy text identical with the change on, off and in self-check mode on all three models;
MUL_MAT_ID Q5_K cases 97/97 on the M1 Max and 44/44 on this branch in on, bitwise self-check and off modes.
The depth tables in RESULTS.md were measured before this change.

Off switch: GGML_METAL_MVID_H2_Q5_OFF (GGML_METAL_MVID_H2_OFF turns off changes 5 and 19; self-check: GGML_METAL_MVID_H2_VERIFY).

## Test-only commits

Five commits after the code add the backend-ops test cases for changes 14, 12, 15, 17 and 18.
They do not change the library.

## Not included yet

A further change (incremental k-pool input tables, built on the CPU each pass) is still being measured and is
not part of this repository yet.
