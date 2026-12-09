#!/bin/zsh
# Self-check: generate the same short text twice with the server, once with the speedups on and once with every
# speedup that has an off switch turned off (which runs the original llama.cpp code paths), and compare.
#   ./check.sh MODEL.gguf
# Takes about as long as loading the model twice. Prints SAME or DIFFERENT.
HERE=${0:A:h}
BIN=${LLAMA_BIN:-$HERE/../../build/bin}   # binaries built by build-from-source.sh
M=$1
[[ -f $M ]] || { print "usage: ./check.sh MODEL.gguf"; exit 2; }
PORT=${PORT:-18899}
T=$(mktemp -d)
REQ='{"prompt":"Explain in a few sentences how a hash table handles collisions.\n","n_predict":96,"temperature":0,"seed":1,"cache_prompt":false,"response_fields":["content"]}'
run() {   # run NAME : starts the server with the current environment, asks once, stops it
  $BIN/llama-server -m $M -ngl 99 -c 4096 -np 1 --host 127.0.0.1 --port $PORT --no-webui > $T/$1.log 2>&1 &
  local pid=$! ok=0
  for i in {1..900}; do
    curl -fsS --max-time 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { ok=1; break; }
    kill -0 $pid 2>/dev/null || break
    sleep 1
  done
  if (( ok )); then curl -fsS --max-time 600 http://127.0.0.1:$PORT/completion -H 'Content-Type: application/json' -d $REQ > $T/$1.txt 2>> $T/$1.log; fi
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  sleep 2
  (( ok ))
}
print "run 1 of 2: speedups on ..."
run on || { print "RESULT: the server did not start. Last lines of its log:"; tail -5 $T/on.log; exit 1; }
print "run 2 of 2: speedups off ..."
GGML_METAL_NO_SSM_STATE=1 GGML_METAL_FA_IDX_SERIAL=1 GGML_METAL_INDEXER_GATHER_OFF=1 GGML_METAL_HC_SCALE_SILU_OFF=1 \
GGML_METAL_INDEXER_DIRECT_OFF=1 GGML_METAL_TOP_K_TWO_OFF=1 GGML_METAL_MV_NARROW_OFF=1 GGML_METAL_MVID_H2_OFF=1 \
GGML_METAL_MV_SHORT_OFF=1 GGML_METAL_FA_SCAN_FAST_OFF=1 GGML_METAL_INDEXER_PACK_OFF=1 GGML_METAL_GATE_DOWN_FOLD_OFF=1 \
LLAMA_QWEN4_LAST_BLOCK_SKIP_OFF=1 GGML_METAL_CB_CHUNK_OFF=1 GGML_METAL_MVID_FC_OFF=1 GGML_METAL_GATE_FOLD_ROWS_OFF=1 \
GGML_METAL_TOP_K_ROWS_OFF=1 LLAMA_SAMPLER_ARGMAX_OFF=1 LLAMA_SPEC_PROMPT_OFF=1 GGML_METAL_SSM_REPLAY_OFF=1 \
GGML_METAL_KPOOL_MEAN_OFF=1 run off || { print "RESULT: the server did not start the second time. Last lines of its log:"; tail -5 $T/off.log; exit 1; }
n=$(wc -c < $T/on.txt | tr -d ' ')
if (( n < 40 )); then print "RESULT: no text was generated. Server log: $T/on.log"; exit 1; fi
if cmp -s $T/on.txt $T/off.txt; then print "RESULT: SAME text with the speedups on and off ($n bytes compared)"; rm -rf $T; exit 0
else print "RESULT: DIFFERENT text. Kept both in $T (on.txt, off.txt). Please report this."; exit 1; fi
