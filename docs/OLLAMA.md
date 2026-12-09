# Ollama stopgap

Ollama on macOS runs models through its own copy of llama.cpp's `llama-server`. Ollama v0.40.21 pins llama.cpp
tag **b12973**. The stopgap is a local build of the same Ollama version whose `llama-server` comes from this
repository (b12973 + the 18 changes + their tests). Nothing in the installed app or in `~/.ollama` is changed.

## About the base

The 23 commits (18 code, 5 tests) were first written on llama.cpp commit 2ed8d09 and then applied on tag b12973.
Only one real conflict came up: a comment line in `ggml-metal-ops.cpp` next to the code the first commit
inserts; the code itself is unchanged. The commit messages carry the numbers measured on the 2ed8d09 build.

## How the stopgap is built (kit/studio/ollama_stopgap.sh)

Steps, each re-runnable: `check`, `get-go`, `get-src`, `get-cmake` (only if `check` asks for it), `build`,
`test`, `switch-instructions`, `clean`.

1. `get-src` clones Ollama at the tag of the installed version (`https://github.com/ollama/ollama`) and unpacks
   the patched llama.cpp source. Make that source from this repository:

       git archive --format=tar.gz -o ~/llama.cpp-b12973-fork.tar.gz main
       TARBALL=~/llama.cpp-b12973-fork.tar.gz zsh kit/studio/ollama_stopgap.sh get-src

   (A TARBALL other than the script's default is accepted with a warning; its sha256 is recorded.)
2. `build` applies Ollama's own compat patch (`llama/compat`, with Ollama's own applier) to that tree and builds
   Ollama and its `llama-server` with the flags of Ollama's macOS release build (static, Metal library embedded).
   After the build it checks that `llama-server` contains three strings that only exist with these changes.
3. `test` starts a second Ollama server on another port (default 127.0.0.1:11435) with a private model store
   that links to the blobs of the chosen model, sends the same requests to the installed Ollama and to the
   stopgap, and compares text and speed. It refuses to run while the installed Ollama has a model loaded or while
   one of the LaunchAgents listed in `OLLAMA_CLIENT_AGENTS` is loaded.
4. `switch-instructions` prints how to run the stopgap on the normal port by hand. The script does not do this.

Settings (environment): `W` (workspace folder), `OLLAMA_APP` (default `/Applications/Ollama.app`), `MODEL`,
`CTX`, `NPRED`, `ROUNDS`, `VARIANT=stock` (same build from plain b12973, for comparison), and others listed at
the top of the script.

## Result

Measured on the M1 Max on 2026-12-08: text identical 8 of 8, generation x1.13-1.15, long prose x1.12. Details in
[RESULTS.md](RESULTS.md).

## Limits

- The stopgap must match the installed Ollama version; a new Ollama release that pins another llama.cpp build
  needs a new port.
- Only one model (qwopus3.6-coder 35B-A3B, arch qwen35moe) was measured through Ollama.
