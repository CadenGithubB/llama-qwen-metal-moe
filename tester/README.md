# llama-qwen-metal-moe: test kit

This folder lets you check two claims on your own Apple-silicon Mac:

1. **Faster:** a modified llama.cpp (the engine inside Ollama) runs Qwen 4 35B-A3B noticeably faster, most of all
   in long conversations.
2. **Same answers:** with the same model file, the modified version writes exactly the same text as stock
   llama.cpp. The changes only make the same math run faster. The test checks this on every request; see
   "How the test compares" below for exactly what's compared.

Measured on an M1 Max (64 GB) with Qwen4-35B-A3B Q4_K_M:

| context | stock tokens/s | modified tokens/s | change |
|---|---|---|---|
| 4K | 45.0 | 52.3 | +16% |
| 262K | 30.1 | 47.5 | +58% |
| 768K | 17.6 | 42.1 | +140% |
| 1M | 15.4 | 40.3 | +162% |

All numbers, including reading speed and the MTP draft head, are in [RESULTS-REFERENCE.md](RESULTS-REFERENCE.md).

## If you use an AI assistant

Give it this whole folder and point it at **[FOR-YOUR-AI.md](FOR-YOUR-AI.md)** first. That file tells it to read
and explain everything before running anything, and to ask you before every download, build or long test.

## What's in here

| path | what it is |
|---|---|
| `patches/` | The 23 changes as plain-text patch files (18 speed changes and 5 test additions), with a checksum list. Every line is readable. |
| `scripts/0-check.sh` | Looks at your Mac: chip, memory, free disk, tools. **Read-only.** |
| `scripts/1-get-source.sh` | Downloads llama.cpp tag b12973 from GitHub twice, verifies the exact commit, and applies the patches to the second copy. About 300 MB. |
| `scripts/2-build.sh` | Builds both copies with identical settings, about 5-15 minutes. No network. |
| `scripts/3-get-models.sh` | Shows the model files and sizes. Downloads only with `YES=1`, then verifies size and sha256. 37.3 GB, plus 2.0 GB for the optional head. |
| `scripts/4-test.sh` | The speed and same-text test. Runs only with `YES=1`. About 35-45 minutes by default. |
| `scripts/5-check-switches.sh` | Optional: turns every change off with its switch and checks the text stays identical. |
| `scripts/6-compare-with-repo.sh` | Optional: proves the patched source is byte-for-byte the code in the published repository. |
| `scripts/drive.py` | The part of the test that talks to the local server (Python standard library only). |
| `RESULTS-REFERENCE.md` | The numbers measured on the M1 Max, to compare against, with charts. |
| `img/` | The charts (SVG images, light and dark versions). |

## Steps

```bash
cd PATH/TO/this-folder
zsh scripts/0-check.sh
zsh scripts/1-get-source.sh
zsh scripts/2-build.sh
zsh scripts/3-get-models.sh            # shows what it would download
YES=1 zsh scripts/3-get-models.sh      # downloads 39.3 GB
zsh scripts/4-test.sh                  # shows the plan
YES=1 zsh scripts/4-test.sh            # runs the test
```

Already have the same model file? `USE_EXISTING=/path/to/Qwen4-35B-A3B-Q4_K_M.gguf zsh scripts/3-get-models.sh`
links it after checking it's byte-identical, so nothing is downloaded twice.

## What it will and won't do

- **Everything stays in this folder:** `src/` (source and builds), `models/` (downloads) and `results/`. Delete
  the folder and it's all gone.
- **No `sudo`, no installs, no system settings.** If a tool is missing, `0-check.sh` tells you how to install
  it, and you decide.
- **Your setup is untouched:** nothing in Ollama, LM Studio, `~/.ollama` or any other app or config is changed.
  The test servers listen only on `127.0.0.1` (this Mac), on port 18793, and stop at the end.
- **Network use:** only github.com (step 1) and Hugging Face (step 3: huggingface.co, which hands the download
  to its file hosts such as `cas-bridge.xethub.hf.co` or `cdn-lfs.hf.co`). Steps 0, 2, 4 and 5 use no network.
  The build is set to skip llama.cpp's optional web-UI download.
- **Before the test:** quit other model apps. `4-test.sh` refuses to start while an Ollama model is loaded, another
  `llama-server` runs, or LM Studio is open, because they would share the GPU and distort the numbers.
- **CPU spill check:** before each context length, the test checks with llama.cpp's own memory planner that the
  whole model fits on the GPU. If it wouldn't, that length is skipped rather than measured.

## How the test compares

- **At 4K context:** both builds read the same document themselves and answer the same 3 requests. The text must
  match exactly.
- **At longer contexts:** the modified build reads the document once and saves the result, and the stock build
  loads that saved state instead of spending another 10+ minutes reading. So the writing path is compared for
  identical text, and the reading path is compared for speed only. (On the M1 Max, a separate 262K test had both
  builds read the document themselves, and the results matched exactly.)

## Checking it against the repository

This kit is also the `tester/` folder of the GitHub repository llama-qwen-metal-moe. The patches are the
repository's commits, exported as files. After step 1, clone the repository and run
`zsh scripts/6-compare-with-repo.sh /path/to/the/clone`. It compares git tree hashes and prints IDENTICAL only if
every file of the patched source matches the repository's code exactly.

## Results to share back

`4-test.sh` writes `results/run-DATE/RESULTS.md`: a small table of tokens/s and "same text: yes/no". It contains
no personal data.

## Background

- **Where the changes came from:** they were written with AI assistance (Anthropic's Claude) and measured on an
  M1 Max.
- **Base:** llama.cpp tag b12973 is the version Ollama v0.40.21 uses internally.
- **License:** llama.cpp is MIT licensed, and the patches are under the same license.
- **Limits:** only an M1 Max and a base M1 have been tested. Other chips may gain more or less, and that's
  part of what this kit is for.
