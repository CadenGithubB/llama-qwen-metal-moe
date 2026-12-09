# Kit

Scripts used to measure and validate this fork. They were written for a measurement workspace with this layout,
and expect it (set `W` or run them from the workspace root):

    WORKSPACE/
      llama.cpp/            source tree that tools/variant.py builds from
      variants/NAME/        variant.json (base commit + patch list) and bin/ (built programs)
      models/               GGUF files
      results/              output folders the scripts create
      studio/  tools/       = kit/studio and kit/tools

With this fork a variant can simply be a build of a branch: put its `llama-server` (and `llama-cli`) in
`variants/NAME/bin/`.

## kit/studio (run on the measuring machine)

- `spec_depth.sh`: llama-server at a given context depth, plain and with the MTP head, several builds, text
  compared against the first build.
- `all18_test.sh`, `all19_test.sh`, `all20_test.sh`: the full check for each stage (unit tests, server
  identity at 4096 and 262144, speed, self-check runs).
- `long_validate.sh`: long generations, answers, needle in a 262k document, seeded sampling, multi-turn chat and
  KLD, two builds compared.
- `validate_all_models.sh`: the same kind of comparison over a list of models.
- `ollama_compare.sh`: llama-server against the installed Ollama on the same model.
- `ollama_stopgap.sh`: builds and tests the Ollama stopgap (see docs/OLLAMA.md).

Stop other programs that use the GPU or the model before measuring.

## kit/tools

- `variant.py`: builds frozen variants from `variants/NAME/variant.json`, benchmarks and KLD.
- `with_lock.sh`: runs a command under a machine-wide lock so builds and GPU tests do not overlap
  (lock path: `WITH_LOCK_FILE`, default in `$TMPDIR`).

## kit/charts

- `make_charts.py`: draws the README charts (`docs/img/*.svg`, light and dark) from the numbers in
  docs/RESULTS.md. Plain Python 3, no packages needed.

## kit/release

- `build-from-source.sh`: builds `llama-server` and `llama-cli` from this checkout.
- `start-server.sh`: starts llama-server with settings for Qwen 4 (`MTP_HEAD=...` for the draft head).
- `check.sh`: generates the same text with every change on and with every off switch set, and compares.

Not included: the machine-specific scripts that paused and resumed the measuring machine's own background
services and switched its Ollama setup.

A few comments and optional calls name workspace scripts that are not part of the kit (`studio/spec2.sh`,
`studio/depth.sh`, `tools/preflight.sh`); the kit scripts run without them.
