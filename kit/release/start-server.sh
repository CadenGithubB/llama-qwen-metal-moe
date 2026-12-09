#!/bin/zsh
# Start the server with settings that suit Qwen 4 on an Apple-silicon Mac.
#   ./start-server.sh MODEL.gguf [CONTEXT_TOKENS]
# Optional settings (put them before the command):
#   MTP_HEAD=/path/to/mtp-head.gguf   use the MTP draft head (guesses up to 3 tokens ahead)
#   PORT=8080  HOST=127.0.0.1         where the server listens (default: this Mac only)
HERE=${0:A:h}
BIN=${LLAMA_BIN:-$HERE/../../build/bin}   # binaries built by build-from-source.sh
M=$1; CTX=${2:-32768}
[[ -f $M ]] || { print "usage: ./start-server.sh MODEL.gguf [CONTEXT_TOKENS]"; exit 2; }
ARGS=(-m $M -ngl 99 -c $CTX -np 1 --host ${HOST:-127.0.0.1} --port ${PORT:-8080})
if [[ -n $MTP_HEAD ]]; then
  [[ -f $MTP_HEAD ]] || { print "MTP head not found: $MTP_HEAD"; exit 2; }
  ARGS+=(--spec-type draft-mtp -md $MTP_HEAD --spec-draft-n-max 3)
fi
print "starting: llama-server ${ARGS[*]}"
print "open http://${HOST:-127.0.0.1}:${PORT:-8080} in a browser, or point an OpenAI-compatible client at that address"
exec $BIN/llama-server $ARGS
