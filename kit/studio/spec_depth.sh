#!/bin/zsh
# MTP head at a long context: the same 3 requests as studio/spec2.sh, asked after a long document.
#   zsh studio/spec_depth.sh MODEL.gguf MTP_HEAD.gguf [DEPTH]      DEPTH default 262144 tokens
# For each of 4 setups (upstream plain, upstream + head, our build plain, our build + head) it starts llama-server,
# reads a document of DEPTH tokens once (reading speed is reported), saves that state, then asks each request
# from the saved state (temperature 0, 400 tokens). Prints decode tokens/s and drafted / accepted tokens.
#   BUILD=srv-all15   our build (default)        DRAFT=3   tokens drafted ahead
#   ONLY="plain"      or ONLY="head": run only those setups
#   DEPTH 0 = no document (short context)
#   REUSE=1           read the document only with the first build (once plain, once per head) and restore that state in the others
ROOT=${0:A:h:h}; cd $ROOT
M=${1:A}; HEAD=${2:+${2:a}}; DEPTH=${3:-262144}
[[ -f $M && -n $HEAD && -f $HEAD ]] || { print "usage: zsh studio/spec_depth.sh MODEL.gguf MTP_HEAD.gguf [DEPTH]"; exit 2; }
BUILD=${BUILD:-srv-all15}; DRAFT=${DRAFT:-3}; PORT=${PORT:-18793}
DOC=wikitext-2-raw/wiki.test.raw
[[ -f $DOC ]] || { print "missing $DOC"; exit 2; }
OUT=results/spec-depth-$(date +%Y%m%d-%H%M%S); mkdir -p $OUT/slots
SPEC="--spec-type draft-mtp -md $HEAD --spec-draft-n-max $DRAFT"
[[ -n $NO_HEAD_FLAGS ]] && SPEC=""
# BUILDS="srv-baseline srv-all3 ..."  run these builds instead of the default pair (each plain, then with the head)
# OLD_HEAD=path                       also run each build with the original head (mode "old")
# A BUILDS entry NAME+TAG runs build NAME with the environment in $ENV_TAG, e.g.
#   BUILDS="srv-all18 srv-all18+fcall" ENV_fcall="GGML_METAL_MVID_FC_ALL=1"
BUILDS=(${=BUILDS:-srv-baseline $BUILD})
OLDSPEC=""
[[ -n $OLD_HEAD ]] && { [[ -f $OLD_HEAD ]] || { print "old head not found: $OLD_HEAD"; exit 2; }; OLDSPEC="--spec-type draft-mtp -md ${OLD_HEAD:A} --spec-draft-n-max $DRAFT"; }
CONFIGS=()
for b in $BUILDS; do
  [[ $ONLY == head ]]  || CONFIGS+=("$b|plain|")
  [[ $ONLY == plain ]] || CONFIGS+=("$b|head|$SPEC")
  [[ -n $OLDSPEC && $ONLY != plain ]] && CONFIGS+=("$b|old|$OLDSPEC")
done

cat > $OUT/drive.py <<'PY'
import json, sys, time, urllib.request
import os
out, port, doc, depth, v, mode, first, reuse = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7], sys.argv[8] == '1'
fname = ('doc-%s.bin' % mode) if reuse else 'doc.bin'
base = 'http://127.0.0.1:%s' % port
def post(path, body, timeout=7200):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=timeout))
code = "def parse_config(path):\n    cfg = {}\n    with open(path) as f:\n        for line in f:\n            line = line.strip()\n            if not line or line.startswith('#'):\n                continue\n            key, _, value = line.partition('=')\n            cfg[key.strip()] = value.strip()\n    return cfg\n"
prompts = [
  ('write-code', "Write a Python class LRUCache with get and put methods, O(1) each, with type hints and a short docstring per method. Then write five pytest tests for it. Reply with code only."),
  ('edit-code',  "Here is a function:\n\n" + code + "\nRewrite it so that values in double quotes keep their inner spaces, lines without '=' raise ValueError with the line number, and keys are lower-cased. Return the full updated function, then the same function again with logging added."),
  ('prose',      "Explain in about 300 words how a hash table handles collisions, comparing chaining and open addressing."),
]
tpl = post('/apply-template', {'messages': [{'role': 'user', 'content': '@@DOC@@@@REQ@@'}]})['prompt']
head, rest = tpl.split('@@DOC@@'); tail = rest.split('@@REQ@@')[1]
tok = lambda s, sp: post('/tokenize', {'content': s, 'add_special': sp, 'parse_special': True})['tokens']
text = open(doc, encoding='utf-8', errors='replace').read()
doc_toks = []
while len(doc_toks) < depth:
    doc_toks += tok(text, False)
P = tok(head, True) + doc_toks[:depth]
saved = True
if reuse and os.path.exists('%s/slots/%s' % (out, fname)):
    print('%-12s %-5s document state reused from the first build (not read again)' % (v, mode), flush=True)
else:
    t0 = time.time()
    r = post('/completion', {'prompt': P, 'n_predict': 1, 'temperature': 0, 'seed': 1, 'cache_prompt': True})
    t = r.get('timings', {})
    print('%-12s %-5s read %d tokens in %.0f s: %.1f tokens/s' % (v, mode, t.get('prompt_n', 0), time.time() - t0, t.get('prompt_per_second', float('nan'))), flush=True)
    try:
        post('/slots/0?action=save', {'filename': fname})
    except Exception as e:
        saved = False; print('  (could not save the state: %s; each request may re-read the document)' % e, flush=True)
for name, p in prompts:
    try:
        if saved: post('/slots/0?action=restore', {'filename': fname})
        S = tok("\n\n---\nThe text above is background only. Now do this task:\n\n" + p + tail, False)
        r = post('/completion', {'prompt': P + S, 'n_predict': 400, 'temperature': 0, 'seed': 1, 'cache_prompt': True})
        json.dump(r, open('%s/resp-%s-%s-%s.json' % (out, v, mode, name), 'w'))
        t = r.get('timings', {})
        same = '-'
        if mode != 'plain':
            try: same = 'yes' if json.load(open('%s/resp-%s-plain-%s.json' % (out, v, name)))['content'] == r['content'] else 'NO'
            except Exception: same = '?'
        if v != first:
            try: same += '   same as %s %s: %s' % (first, mode, 'yes' if json.load(open('%s/resp-%s-%s-%s.json' % (out, first, mode, name)))['content'] == r['content'] else 'NO')
            except Exception: same += '   same as %s %s: ?' % (first, mode)
        extra = ('  drafted %s, accepted %s' % (t.get('draft_n'), t.get('draft_n_accepted'))) if 'draft_n' in t else ''
        print('%-12s %-5s %-11s %8.2f tokens/s  %4d tokens  re-read %6d  same text as plain: %s%s' % (v, mode, name, t.get('predicted_per_second', float('nan')), t.get('predicted_n', 0), t.get('prompt_n', 0), same, extra), flush=True)
    except Exception as e:
        print('%-12s %-5s %-11s FAILED (%s)' % (v, mode, name, e), flush=True)
PY

print "== MTP head at depth $DEPTH, draft max $DRAFT, 400 tokens per request, temperature 0, one run each"
print "   're-read' = prompt tokens processed for that request; it should be small (the document is restored, not read again)"
for c in $CONFIGS; do
  v=${c%%|*}; rest=${c#*|}; mode=${rest%%|*}; flags=${rest#*|}
  vb=${v%%+*}; ENVS=()
  if [[ $v == *+* ]]; then ev=ENV_${v#*+}; ENVS=(${=${(P)ev}}); [[ -n $ENVS ]] || { print "$v: $ev is empty"; continue; }; print "   $v = $vb with $ENVS"; fi
  BIN=variants/$vb/bin/llama-server
  [[ -x $BIN ]] || { print "missing $BIN"; continue; }
  [[ -n $REUSE ]] || rm -f $OUT/slots/doc.bin
  env $ENVS caffeinate -i $BIN -m $M -ngl 99 -c $((DEPTH + 8192)) -np 1 --port $PORT --host 127.0.0.1 --no-webui --slot-save-path $OUT/slots ${=flags} > $OUT/server-$v-$mode.log 2>&1 &
  pid=$!
  ok=0
  for i in {1..900}; do
    curl -fsS --max-time 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { ok=1; break; }
    kill -0 $pid 2>/dev/null || break
    sleep 1
  done
  if (( ! ok )); then
    print "$v $mode: server did not start; last log lines:"; tail -5 $OUT/server-$v-$mode.log | sed 's/^/    /'
    kill $pid 2>/dev/null; wait $pid 2>/dev/null; continue
  fi
  python3 -I $OUT/drive.py $OUT $PORT $DOC $DEPTH $v $mode $BUILDS[1] ${REUSE:-0} 2>&1 | tee -a $OUT/RESULT.txt
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  [[ -n $REUSE ]] || rm -f $OUT/slots/doc.bin
  sleep 3
done
rm -f $OUT/slots/*.bin
print "\nRESULT saved in $OUT/RESULT.txt (paste everything from the == line down)"
