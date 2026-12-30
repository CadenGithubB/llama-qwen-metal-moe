# llama-qwen-metal-moe on llama.cpp b13793

This branch is the same set of speed-only Metal changes as [`main`](https://github.com/CadenGithubB/llama-qwen-metal-moe), moved from
llama.cpp b12973 to b13793 plus one commit (`ce5462300`, 29 December 2026). `main` stays on b12973, the version its charts were measured on.

Use this branch for models that b12973 does not know, such as NemoChonk, or with Ollama v0.40.26. That Ollama version pins llama.cpp
b13665. This tree is newer; Ollama's own compatibility patches apply to it, and Ollama builds and runs with it.

## What is different from `main`

- The changes are one commit here instead of one per change. What each does, and its off switch, is in
  [docs/CHANGES.md](https://github.com/CadenGithubB/llama-qwen-metal-moe/blob/main/docs/CHANGES.md) on `main`.
- The 512-column Q5_K expert kernel is upstream's own (#34822): the same idea as ours, for more rows.
- The sparse-attention indexer uses a loop form of its kernel.

## Measured

Qwen 4 35B-A3B Q6_K on an M1 Max (32 GPU cores, 64 GB), December 2026, unmodified b13793 to this branch, tokens per second:

| | 4K context | 262K context |
|---|---|---|
| Writing, no MTP head | 41.2 to 48.2 | 28.6 to 46.1 |
| Writing, with the MTP head | 58.6 to 65.9 | 43.9 to 60.2 |
| Reading | 571 to 590 | 415 to 509 |

The text was identical to upstream in every comparison, and the kernel tests pass. Compared with the same changes on b12973, this branch is
about level (-1% to +2%). Only this model file was measured on this base.
