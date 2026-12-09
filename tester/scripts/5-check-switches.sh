#!/bin/zsh
# Step 5 (optional): every change in the modified build has an off switch (an environment variable) that runs the
# original llama.cpp code instead. This runs the modified server twice on a short request, once normally and once
# with every switch off, and checks that the text is identical. About 2 minutes. No network; 127.0.0.1 only.
# Output (two short texts and the server logs) goes to results/switch-check-DATE/.
source ${0:A:h}/common.sh
M=$MODELS/$MAIN_FILE; BIN=$MOD/build/bin/llama-server
[[ -x $BIN && -f $M ]] || die "run steps 1-3 first"
T=$RESULTS/switch-check-$(date +%Y%m%d-%H%M%S); mkdir -p $T
pid=""
trap '[[ -n $pid ]] && kill $pid 2>/dev/null; exit 130' INT TERM
trap '[[ -n $pid ]] && kill $pid 2>/dev/null' EXIT
curl -fsS --max-time 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && die "something already answers on 127.0.0.1:$PORT (an old test server?); stop it first"
REQ='{"prompt":"Explain in a few sentences how a hash table handles collisions.\n","n_predict":96,"temperature":0,"seed":1,"cache_prompt":false}'
run() {
  $BIN -m $M -c 4096 -np 1 --host 127.0.0.1 --port $PORT --no-webui > $T/$1.log 2>&1 &
  pid=$!; local ok=0 i
  for i in {1..900}; do curl -fsS --max-time 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 1; done
  (( ok )) && curl -fsS --max-time 600 http://127.0.0.1:$PORT/completion -H 'Content-Type: application/json' -d $REQ \
              | python3 -I -c 'import json,sys; sys.stdout.write(json.load(sys.stdin)["content"])' > $T/$1.txt
  kill $pid 2>/dev/null; wait $pid 2>/dev/null; pid=""; sleep 2
  (( ok ))
}
say "run 1 of 2: changes on ..."; run on || die "server did not start (log $T/on.log)"
say "run 2 of 2: every change switched off ..."
GGML_METAL_NO_SSM_STATE=1 GGML_METAL_FA_IDX_SERIAL=1 GGML_METAL_INDEXER_GATHER_OFF=1 GGML_METAL_HC_SCALE_SILU_OFF=1 \
GGML_METAL_INDEXER_DIRECT_OFF=1 GGML_METAL_TOP_K_TWO_OFF=1 GGML_METAL_MV_NARROW_OFF=1 GGML_METAL_MVID_H2_OFF=1 \
GGML_METAL_MV_SHORT_OFF=1 GGML_METAL_FA_SCAN_FAST_OFF=1 GGML_METAL_INDEXER_PACK_OFF=1 GGML_METAL_GATE_DOWN_FOLD_OFF=1 \
LLAMA_QWEN4_LAST_BLOCK_SKIP_OFF=1 GGML_METAL_CB_CHUNK_OFF=1 GGML_METAL_MVID_FC_OFF=1 GGML_METAL_GATE_FOLD_ROWS_OFF=1 \
GGML_METAL_TOP_K_ROWS_OFF=1 LLAMA_SAMPLER_ARGMAX_OFF=1 LLAMA_SPEC_PROMPT_OFF=1 GGML_METAL_SSM_REPLAY_OFF=1 \
GGML_METAL_KPOOL_MEAN_OFF=1 LLAMA_LAYOUT_RESERVE_OFF=1 run off || die "server did not start (log $T/off.log)"
n=$(wc -c < $T/on.txt | tr -d ' ')
(( n >= 40 )) || die "no text was generated (log $T/on.log)"
(( $(wc -c < $T/off.txt | tr -d ' ') >= 40 )) || die "no text was generated with the changes off (log $T/off.log)"
if cmp -s $T/on.txt $T/off.txt; then say "RESULT: SAME text with the changes on and off ($n bytes compared; files in $T)"
else say "RESULT: DIFFERENT text; both kept in $T (on.txt, off.txt). Please report this."; exit 1; fi
