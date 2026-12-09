# Shared settings for the scripts in this folder. Sourced, not run.
# Everything stays inside this folder: src/ (source and builds), models/ (downloads), results/ (test output).
ROOT=${0:A:h:h}
SRC=$ROOT/src
STOCK=$SRC/stock          # llama.cpp tag b12973, unmodified
MOD=$SRC/modified         # the same tag + the 23 patches in patches/
MODELS=$ROOT/models
RESULTS=$ROOT/results

UPSTREAM_URL=${UPSTREAM_URL:-https://github.com/ggml-org/llama.cpp.git}
UPSTREAM_TAG=b12973
UPSTREAM_COMMIT=59b716523f1ba73be12a9f0f51eb4c072b7fa523   # what tag b12973 must point to

# The model files the published numbers were measured with (public Hugging Face files, checked by size and sha256).
MAIN_REPO=bartowski/Qwen4-35B-A3B-GGUF
MAIN_FILE=Qwen4-35B-A3B-Q4_K_M.gguf
MAIN_SIZE=37308182816
MAIN_SHA=e460b427a02773d2efb8f7c267460763333991ef46fb7e6db632894f7a2da3e7
HEAD_REPO=ggml-org/Qwen4-35B-A3B-GGUF
HEAD_FILE=mtp-Qwen4-35B-A3B-Q8_0.gguf
HEAD_SIZE=2006806176
HEAD_SHA=26cf4dec3de9cbca3ed3f5a72278b091f86ab90320d4eaffc2b1557b744f7eb2

PORT=${PORT:-18793}       # the test servers listen on 127.0.0.1 only

say()  { print -r -- "$*"; }
die()  { print -r -- "STOPPED: $*"; exit 1; }
need() { command -v $1 > /dev/null 2>&1; }
