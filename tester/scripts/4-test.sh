#!/bin/zsh
# Step 4: speed and identity test, stock vs modified, on the same model, the same document and the same requests.
#   zsh scripts/4-test.sh                         checks and prints the plan, runs nothing
#   YES=1 zsh scripts/4-test.sh                   runs it (about 35-45 minutes with the default depths)
#   DEPTHS="4096" YES=1 zsh scripts/4-test.sh     only the short test (about 5 minutes)
#   DEPTHS="4096 262144 786432" ...               longer contexts if they fit (each depth is checked first)
# For each depth and mode (plain, and with the MTP head if it was downloaded):
#   - first a quick memory check: the modified server is started once with detailed logging, and llama.cpp's own
#     memory planner must place every layer on the GPU (otherwise that depth/mode is skipped: a number with part
#     of the model on the CPU would not be valid);
#   - the modified server reads the document and saves its state. At 4K the stock server reads it too; at longer
#     contexts it restores the saved state instead (reading 262K tokens again would take 10+ minutes), so there
#     the texts compare the writing path, and the reading path is compared for speed only;
#   - both answer the same 3 requests (400 tokens, temperature 0); the texts must be identical.
# Nothing outside this folder is touched; no network; servers listen on 127.0.0.1 only and are stopped at the
# end, also on Ctrl-C. Run it in a normal Terminal window: a tool that force-kills it after a time limit would
# leave a server running (the next run detects that and stops).
source ${0:A:h}/common.sh
DEPTHS=(${=DEPTHS:-4096 262144})
MAIN=$MODELS/$MAIN_FILE; HEAD=$MODELS/$HEAD_FILE
for b in $STOCK $MOD; do [[ -x $b/build/bin/llama-server ]] || die "missing $b/build/bin/llama-server (run 2-build.sh)"; done
[[ -f $MAIN ]] || die "missing models/$MAIN_FILE (run 3-get-models.sh)"
MODES=(plain); [[ -f $HEAD ]] && MODES+=(head)

say "== plan: depths $DEPTHS, modes $MODES, model $MAIN_FILE"
curl -fsS --max-time 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && die "something already answers on 127.0.0.1:$PORT (an old test server?); stop it first"
others=$(pgrep -fl "llama-server|ollama runner|ollama_llama_server|LM Studio" | head -5)
[[ -n $others ]] && { say "Other model programs (or LM Studio) are running; they share the GPU and memory and would distort the numbers:"; print -r -- $others | sed 's/^/   /'; [[ -n $FORCE ]] || die "quit them (or unload their models and set FORCE=1) first"; }
maxd=0; for d in $DEPTHS; do (( d > maxd )) && maxd=$d; done
need_gb=$(( maxd * 27000 / 1000000000 + 5 ))   # saved document state is about 26 KB per token
free_gb=$(df -g $ROOT | awk 'NR==2 {print $4}')
(( free_gb >= need_gb )) || die "need about $need_gb GB free for the saved document state at depth $maxd (free: $free_gb GB)"
[[ $YES == 1 ]] || { say "CHECK ONLY. Run with YES=1 to start. Leave the Mac alone while it runs (no other heavy apps)."; exit 0; }

RUN=$RESULTS/run-$(date +%Y%m%d-%H%M%S); mkdir -p $RUN/slots
DOCLIST=$RUN/document-files.txt
(cd $STOCK && find docs tools src common ggml/src -type f \( -name '*.md' -o -name '*.cpp' -o -name '*.h' -o -name '*.c' \) | LC_ALL=C sort | sed "s#^#$STOCK/#") > $DOCLIST
say "   results in $RUN"
SPID=""
stop_server() { [[ -n $SPID ]] && { kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; }; SPID=""; }
cleanup() { stop_server; rm -f $RUN/slots/*.bin(N); }
trap 'say "interrupted"; cleanup; exit 130' INT TERM
trap cleanup EXIT

launch() {   # $1 build folder, $2 mode, $3 depth, $4 log, $5.. extra flags ; 0 = this server is up and answering
  local b=$1 mode=$2 d=$3 log=$4 spec=() i; shift 4
  [[ $mode == head ]] && spec=(--spec-type draft-mtp -md $HEAD --spec-draft-n-max 3)
  $b/build/bin/llama-server -m $MAIN -c $(( d + 8192 )) -np 1 --host 127.0.0.1 --port $PORT --no-webui \
     --slot-save-path $RUN/slots $spec "$@" > $log 2>&1 &
  SPID=$!
  for i in {1..900}; do
    kill -0 $SPID 2>/dev/null || { say "   server stopped while loading; last lines of $log:"; tail -5 $log | sed 's/^/     /'; SPID=""; return 1; }
    curl -fsS --max-time 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && return 0
    sleep 1
  done
  say "   server did not become ready in 15 minutes ($log)"; stop_server; return 1
}
fits() {   # $1 mode, $2 depth ; 0 = llama.cpp's memory planner puts every layer fully on the GPU
  local log=$RUN/fitcheck-$1-$2.log
  launch $MOD $1 $2 $log --log-verbosity 4 || return 1
  stop_server
  grep -E "projected to use|MTL0.*layers" $log | sed 's/^.*common_params_fit_impl: */   memory: /' | tail -2
  if grep -qE "\( *[1-9][0-9]* overflowing\)|buffer type overridden to CPU" $log; then
    say "   does not fit fully on the GPU at this context; skipped (a number with part of the model on the CPU would not be valid)"
    return 1
  fi
  grep -qE "projected to use|MTL0.*layers" $log || { say "   could not read the memory planner's result ($log); skipped"; return 1; }
  return 0
}

for d in $DEPTHS; do
  for mode in $MODES; do
    say "== depth $d, $mode ($(date +%H:%M))"
    fits $mode $d || continue
    sleep 3
    launch $MOD $mode $d $RUN/server-modified-$mode-$d.log || continue
    caffeinate -i python3 -I ${0:A:h}/drive.py $PORT $RUN $d modified-$d $mode read $DOCLIST || { stop_server; rm -f $RUN/slots/*.bin(N); continue; }
    stop_server; sleep 3
    sact=restore; (( d <= 8192 )) && sact=read       # short context: stock reads the document itself as well
    launch $STOCK $mode $d $RUN/server-stock-$mode-$d.log || { rm -f $RUN/slots/*.bin(N); continue; }
    caffeinate -i python3 -I ${0:A:h}/drive.py $PORT $RUN $d stock-$d $mode $sact $DOCLIST
    stop_server; sleep 3
    rm -f $RUN/slots/*.bin(N)                         # the saved state is large: free it after each mode
  done
done

# summary (also written to RESULTS.md in the run folder, to share)
python3 -I - $RUN <<'EOF' | tee $RUN/RESULTS.md
import glob, json, os, sys
run = sys.argv[1]
R = {}
for f in glob.glob(os.path.join(run, '*.json')):
    d = json.load(open(f)); R[(d['label'].split('-')[0], d['depth'], d['mode'])] = d
print('# Results: stock llama.cpp b12973 vs modified (llama-qwen-metal-moe)\n')
print('| context | mode | stock tokens/s | modified tokens/s | change | same text |')
print('|---|---|---|---|---|---|')
allsame = True; complete = 0
for depth, mode in sorted({(k[1], k[2]) for k in R}):
    s, m = R.get(('stock', depth, mode)), R.get(('modified', depth, mode))
    if not (s and m) or len(s['requests']) != 3 or len(m['requests']) != 3:
        print('| %d | %s | incomplete | | | |' % (depth, mode)); allsame = False; continue
    complete += 1
    st = sum(r['tps'] for r in s['requests'].values()) / len(s['requests'])
    mt = sum(r['tps'] for r in m['requests'].values()) / len(m['requests'])
    same = all(s['requests'][k]['content'] == m['requests'][k]['content'] for k in m['requests'])
    allsame &= same
    print('| %d | %s | %.2f | %.2f | %+.1f%% | %s |' % (depth, mode, st, mt, 100 * (mt / st - 1), 'yes' if same else 'NO'))
rows = [(k[1], R[k]) for k in R if k[0] == 'modified' and k[2] == 'plain' and R[k].get('read6k_tps')]
if rows:
    print('\nReading 6144 more tokens at that context (tokens/s):\n')
    print('| context | stock | modified | change |'); print('|---|---|---|---|')
    for depth, m in sorted(rows, key=lambda x: x[0]):
        s = R.get(('stock', depth, 'plain'))
        if s and s.get('read6k_tps'):
            print('| %d | %.1f | %.1f | %+.1f%% |' % (depth, s['read6k_tps'], m['read6k_tps'], 100 * (m['read6k_tps'] / s['read6k_tps'] - 1)))
if complete == 0: print('\nOVERALL: NOTHING COMPLETED (every depth was skipped or failed; see the logs in this folder)')
else: print('\nOVERALL: ' + ('all texts identical (%d comparisons)' % (3 * complete) if allsame else 'SOME TEXT DIFFERED OR A STEP DID NOT FINISH: please report it'))
print('Each number is one run; differences under about 2% are within run-to-run noise.')
EOF
say ""
say "RESULT: see $RUN/RESULTS.md (safe to share: numbers and yes/no only, no personal data)"
