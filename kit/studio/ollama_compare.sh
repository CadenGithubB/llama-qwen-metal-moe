#!/bin/zsh
# Same model, same requests: Ollama vs upstream llama-server vs our llama-server (optionally also with an MTP head).
#   zsh studio/ollama_compare.sh MODEL.gguf [OLLAMA_NAME]        OLLAMA_NAME default qwen4-local
# Steps: (0) Ollama CLI + server version, server check, (1) is OLLAMA_NAME in Ollama (if not: prints how to create it),
# (2) memory and loaded-model check (never unloads anything; refuses if there is no room or Ollama would evict
# another model), (3) Ollama: 3 requests + 1 long request, (4) llama-server srv-baseline and srv-all20: the same
# 4 requests, (5) table + text comparison.
# Settings on both sides: context 24576 for every request, temperature 0, seed 1, 400 tokens, thinking off,
# top_k 40, top_p 0.9, min_p 0, repeat_penalty 1.0, repeat_last_n 64, typical_p 1.0, n_keep 4 (Ollama's own
# defaults, sent explicitly to both), batch 512 / ubatch 512, one slot.
# Long request = wikitext document cut to about 16000 tokens (by characters: 64000 chars, about 4 chars per
# token, so approximate) + the prose request.
#   HEAD=path      also compare with an MTP draft head: Ollama gets a second model OLLAMA_NAME-mtp
#                  (Modelfile: FROM model, DRAFT head, PARAMETER draft_num_predict $DRAFT), and every llama-server
#                  build also runs with --spec-type draft-mtp -md HEAD --spec-draft-n-max $DRAFT
#   DRAFT=3        tokens drafted ahead (both sides)
#   NAME_MTP=...   Ollama name of the MTP model (default OLLAMA_NAME-mtp)
#   CHECK=1        only steps 0-2 (and print what would run), then stop
#   CREATE=1       run 'ollama create' for missing Ollama models (copies the model file into Ollama's store;
#                  the MTP model shares that copy and adds only the head). Refuses if free disk < size + 10 GB.
#   SKIP_OLLAMA=1  run only the llama-server half
#   QUICK=1        dry run: 64 tokens per request, long document 8000 chars
#   BUILDS="srv-baseline srv-all20"   llama-server builds to run (first one is the reference for text equality)
#   MARGIN_GB=6    memory needed on top of the model (+ head) file size (KV cache for 24576 + compute buffers)
#   MAX_LOADED=2   assumed Ollama model-count limit (Ollama's default is 3; the server's env cannot be read):
#                  refuses if loading ours would reach it while other models are loaded
#   MEMCHECK=0     skip the free-memory check (dry runs on a small machine only)
#   OUT_DIR=...    output folder (default results/ollama-compare-DATE)
# It never starts or stops Ollama and never unloads models other services use (only the models it loaded itself,
# with keep_alive 0). It kills only the llama-servers it started.
ROOT=${0:A:h:h}; cd $ROOT
M=${1:+${1:A}}; NAME=${2:-qwen4-local}
[[ -n $M && -f $M ]] || { print "usage: [HEAD=mtp-head.gguf] zsh studio/ollama_compare.sh MODEL.gguf [OLLAMA_NAME]"; exit 2; }
HEAD=${HEAD:+${HEAD:A}}; DRAFT=${DRAFT:-3}; NAME_MTP=${NAME_MTP:-$NAME-mtp}
[[ -z $HEAD || -f $HEAD ]] || { print "HEAD not found: $HEAD"; exit 2; }
DOC=wikitext-2-raw/wiki.test.raw
[[ -f $DOC ]] || { print "missing $DOC"; exit 2; }
NPRED=400; LONG_CHARS=64000
[[ -n $QUICK ]] && { NPRED=64; LONG_CHARS=8000; }
CTX=24576
PORT=${PORT:-18795}
MARGIN_GB=${MARGIN_GB:-6}
MAX_LOADED=${MAX_LOADED:-2}
BUILDS=(${=BUILDS:-srv-baseline srv-all20})
OHOST=127.0.0.1:11434
OLLAMA=${OLLAMA:-/Applications/Ollama.app/Contents/Resources/ollama}
[[ -x $OLLAMA ]] || OLLAMA=$(command -v ollama 2>/dev/null)
OUT=${OUT_DIR:-results/ollama-compare-$(date +%Y%m%d-%H%M%S)}; mkdir -p $OUT
R=$OUT/RESULT.txt
say() { print -r -- "$*" | tee -a $R; }

MSIZE=$(stat -L -f %z $M); HSIZE=0
[[ -n $HEAD ]] && HSIZE=$(stat -L -f %z $HEAD)
SPEC=(); [[ -n $HEAD ]] && SPEC=(--spec-type draft-mtp -md $HEAD --spec-draft-n-max $DRAFT)
gb() { printf '%.1f' $(( $1 / 1073741824.0 )); }
avail_bytes() {   # free + inactive + speculative pages (what the system can hand out without swapping much)
  vm_stat | awk '/page size of/ {ps=$8} /Pages free/ {f=$3} /Pages inactive/ {i=$3} /Pages speculative/ {s=$3} END {printf "%.0f", (f+i+s)*ps}'
}
mem_ok() {   # $1 = label, $2 = extra bytes (head); returns 1 (and explains) if there is no room for the model + margin
  [[ $MEMCHECK == 0 ]] && { say "  memory check skipped (MEMCHECK=0)"; return 0; }
  local a=$(avail_bytes) need=$(( MSIZE + ${2:-0} + MARGIN_GB * 1073741824 ))
  local mp=$(memory_pressure -Q 2>/dev/null | grep -i 'free percentage')
  say "  memory before $1: available $(gb $a) GB, needed $(gb $need) GB (model $(gb $MSIZE)$( (( ${2:-0} )) && print " + head $(gb $2)") + margin $MARGIN_GB). ${mp}"
  if (( a < need )); then
    say "  NOT ENOUGH MEMORY for $1. Nothing was unloaded (other services use those models)."
    say "  Stop other programs that use Ollama (and unload its models), run this again, then restart them."
    return 1
  fi
  return 0
}

# ---------- request driver (also parses /api/ps for the shell) ----------
cat > $OUT/drive.py <<'PY'
import json, os, re, subprocess, sys, time, urllib.request, urllib.error
mode, out = sys.argv[1], sys.argv[2]
def post(url, body, timeout=7200):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    try:
        return json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as e:
        raise RuntimeError('HTTP %d: %s' % (e.code, e.read().decode(errors='replace')[:400]))
# Ollama's sampler defaults (api/types.go), sent explicitly to both sides so the sampler chain is the same
SAMPLER = {'top_k': 40, 'top_p': 0.9, 'min_p': 0.0, 'repeat_penalty': 1.0, 'repeat_last_n': 64, 'typical_p': 1.0}
# same three requests as studio/spec_depth.sh (and spec2.sh)
code = "def parse_config(path):\n    cfg = {}\n    with open(path) as f:\n        for line in f:\n            line = line.strip()\n            if not line or line.startswith('#'):\n                continue\n            key, _, value = line.partition('=')\n            cfg[key.strip()] = value.strip()\n    return cfg\n"
prompts = [
  ('write-code', "Write a Python class LRUCache with get and put methods, O(1) each, with type hints and a short docstring per method. Then write five pytest tests for it. Reply with code only."),
  ('edit-code',  "Here is a function:\n\n" + code + "\nRewrite it so that values in double quotes keep their inner spaces, lines without '=' raise ValueError with the line number, and keys are lower-cased. Return the full updated function, then the same function again with logging added."),
  ('prose',      "Explain in about 300 words how a hash table handles collisions, comparing chaining and open addressing."),
]
def requests(doc, long_chars):
    text = open(doc, encoding='utf-8', errors='replace').read()[:long_chars]
    return prompts + [('long-prose', text + "\n\n---\nThe text above is background only. Now do this task:\n\n" + prompts[2][1])]
def names_of(n):
    return {n, n + ':latest'}
def model_name(m):
    return m.get('name') or m.get('model')

FLAGS = {'-c', '--ctx-size', '-np', '--parallel', '-b', '--batch-size', '-ub', '--ubatch-size', '-fa', '--flash-attn',
         '-ctk', '--cache-type-k', '-ctv', '--cache-type-v', '-md', '--model-draft', '-ngl', '--n-gpu-layers'}
def flags(line):
    t = line.split(); res = []
    for i, x in enumerate(t):
        if x in FLAGS or x.startswith('--spec'):
            v = t[i + 1] if i + 1 < len(t) and (not t[i + 1].startswith('-') or re.fullmatch(r'-\d+', t[i + 1])) else ''
            res.append((x, v))
    return res

if mode == 'ps':   # stdin = /api/ps JSON; prints: other_bytes other_count preloaded preloaded_ctx  (-1 ... = cannot tell)
    try:
        d = json.load(sys.stdin); ours = names_of(sys.argv[3])
        ms = d['models']
        oth = [m for m in ms if model_name(m) not in ours]
        mine = [m for m in ms if model_name(m) in ours]
        print(sum(m.get('size_vram', m.get('size', 0)) for m in oth), len(oth), int(bool(mine)),
              (mine[0].get('context_length') or 0) if mine else 0)
    except Exception:
        print('-1 -1 0 0')

elif mode == 'listed':   # stdin = /api/ps JSON; exit 0 = NAME listed, 1 = not listed, 2 = cannot tell
    try:
        d = json.load(sys.stdin); ours = names_of(sys.argv[3])
        sys.exit(0 if any(model_name(m) in ours for m in d['models']) else 1)
    except SystemExit:
        raise
    except Exception:
        sys.exit(2)

elif mode == 'ollama':
    host, name, label, npred, doc, long_chars, ctx, preloaded = sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), sys.argv[7], int(sys.argv[8]), int(sys.argv[9]), sys.argv[10] == '1'
    base = 'http://%s' % host
    show = post(base + '/api/show', {'model': name})
    caps = show.get('capabilities', [])
    digests = set(re.findall(r'sha256[-:]([0-9a-f]{64})', show.get('modelfile', '')))
    info = {'capabilities': caps, 'details': show.get('details', {}), 'think_false_sent': True,
            'modelfile_digests': sorted(digests)}
    reqs = requests(doc, long_chars)
    engine_seen = []; matched = False
    for i, (rname, p) in enumerate(reqs):
        last = i == len(reqs) - 1
        opts = {'temperature': 0, 'seed': 1, 'num_predict': npred, 'num_ctx': ctx}
        opts.update(SAMPLER)
        body = {'model': name, 'messages': [{'role': 'user', 'content': p}], 'stream': False, 'options': opts}
        if info['think_false_sent']: body['think'] = False   # always pinned, unless Ollama said the model does not support thinking
        if last and not preloaded: body['keep_alive'] = 0
        try:
            try:
                r = post(base + '/api/chat', body)
            except RuntimeError as e:
                if 'think' in str(e).lower() and 'think' in body:
                    body.pop('think'); info['think_false_sent'] = False; r = post(base + '/api/chat', body)
                else:
                    raise
        except Exception as e:
            print('%-12s %-11s FAILED (%s)' % (label, rname, e), flush=True); continue
        json.dump(r, open('%s/resp-%s-%s.json' % (out, label, rname), 'w'))
        if not engine_seen:   # runner process while the model is still loaded
            ps = subprocess.run(['ps', 'axo', 'pid,rss,command'], capture_output=True, text=True).stdout
            cand = [l.strip() for l in ps.splitlines()
                    if ('llama-server' in l and 'blobs/sha256-' in l) or (' runner --model' in l and 'ollama' in l)]
            mine = [l for l in cand if any(dg in l for dg in digests)]
            matched = bool(mine)
            engine_seen = mine or cand   # unmatched: every Ollama runner (may include other services' models)
        msg = r.get('message', {})
        pe, ped, ec, ed = r.get('prompt_eval_count', 0), r.get('prompt_eval_duration', 0), r.get('eval_count', 0), r.get('eval_duration', 0)
        print('%-12s %-11s read %6d tok %8.1f t/s  generate %4d tok %7.2f t/s  load %.1f s  thinking text: %s' % (
            label, rname, pe, pe / (ped / 1e9) if ped else float('nan'), ec, ec / (ed / 1e9) if ed else float('nan'),
            r.get('load_duration', 0) / 1e9, 'yes (%d chars)' % len(msg['thinking']) if msg.get('thinking') else 'no'), flush=True)
    info['runner_processes'] = engine_seen; info['runner_matched_to_model'] = matched
    guess = 'unknown'
    if engine_seen:
        guess = 'upstream llama-server (GGUF path)' if any('llama-server' in l for l in engine_seen) else 'Ollama MLX runner'
    info['engine_guess'] = guess
    print('%-12s thinking capability: %s; think=false sent: %s; engine: %s%s' % (
        label, 'thinking' in caps, info['think_false_sent'], guess,
        '' if matched or not engine_seen else ' (runner not matched to this model blob; may be another model)'), flush=True)
    for l in engine_seen:
        print('             runner: %s' % re.sub(r'/Users/[^/ ]+', '~', l)[:2000], flush=True)
        fl = flags(l); info.setdefault('runner_flags', []).append(fl)
        print('             flags: %s' % (' '.join('%s %s' % (k, v) for k, v in fl) or '(none of the checked flags)'), flush=True)
        np_ = [v for k, v in fl if k in ('-np', '--parallel')]
        if np_ and np_[0] != '1':
            print('             WARNING: -np %s: OLLAMA_NUM_PARALLEL > 1 multiplies -c, so context and speed are not like for like' % np_[0], flush=True)
        if not np_:
            print('             note: no -np on the runner command line (llama-server default slots)', flush=True)
    json.dump(info, open('%s/ollama-info-%s.json' % (out, label), 'w'), indent=1)

elif mode == 'llama':
    port, label, npred, doc, long_chars = sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6], int(sys.argv[7])
    for rname, p in requests(doc, long_chars):
        body = {'messages': [{'role': 'user', 'content': p}], 'temperature': 0, 'seed': 1, 'max_tokens': npred,
                'n_keep': 4, 'chat_template_kwargs': {'enable_thinking': False}}
        body.update(SAMPLER)
        try:
            r = post('http://127.0.0.1:%s/v1/chat/completions' % port, body)
        except Exception as e:
            print('%-12s %-11s FAILED (%s)' % (label, rname, e), flush=True); continue
        json.dump(r, open('%s/resp-%s-%s.json' % (out, label, rname), 'w'))
        t = r.get('timings', {}); msg = r['choices'][0]['message']
        cn, pn, pms = t.get('cache_n', 0), t.get('prompt_n', 0), t.get('prompt_ms', 0)
        dr = ''
        if t.get('draft_n'):
            dr = '  drafted %d accepted %d (%.0f%%)' % (t['draft_n'], t.get('draft_n_accepted', 0), 100.0 * t.get('draft_n_accepted', 0) / t['draft_n'])
        print('%-12s %-11s read %6d tok (cached %d) %8.1f t/s  generate %4d tok %7.2f t/s  thinking text: %s%s' % (
            label, rname, cn + pn, cn, (cn + pn) / (pms / 1000) if pms else float('nan'), t.get('predicted_n', 0),
            t.get('predicted_per_second', float('nan')), 'yes' if msg.get('reasoning_content') else 'no', dr), flush=True)

elif mode == 'report':
    labels = sys.argv[3:]
    names = [n for n, _ in prompts] + ['long-prose']
    def load(label, n):
        try: r = json.load(open('%s/resp-%s-%s.json' % (out, label, n)))
        except Exception: return None
        if label.startswith('ollama'):
            m = r.get('message', {})
            pe, ped, ec, ed = r.get('prompt_eval_count', 0), r.get('prompt_eval_duration', 0), r.get('eval_count', 0), r.get('eval_duration', 0)
            return dict(rd=pe / (ped / 1e9) if ped else float('nan'), gen=ec / (ed / 1e9) if ed else float('nan'), pn=pe, cn=None, gn=ec,
                        acc='', text=(m.get('thinking') or '') + '\x00' + (m.get('content') or ''))
        t = r.get('timings', {}); m = r['choices'][0]['message']
        # read rate counted like Ollama's prompt_eval_count: cached + new prompt tokens over the prompt time
        cn, pn, pms = t.get('cache_n', 0), t.get('prompt_n', 0), t.get('prompt_ms', 0)
        acc = '%.0f%%' % (100.0 * t.get('draft_n_accepted', 0) / t['draft_n']) if t.get('draft_n') else ''
        return dict(rd=(cn + pn) / (pms / 1000) if pms else float('nan'), gen=t.get('predicted_per_second', float('nan')),
                    pn=cn + pn, cn=cn, gn=t.get('predicted_n', 0), acc=acc,
                    text=(m.get('reasoning_content') or '') + '\x00' + (m.get('content') or ''))
    print('\n%-18s %-11s %10s %13s %9s %7s %8s %9s' % ('setup', 'request', 'read t/s', 'generate t/s', 'read tok', 'cached', 'gen tok', 'accepted'))
    for lab in labels:
        for n in names:
            d = load(lab, n)
            if d is None: print('%-18s %-11s %10s' % (lab, n, 'no result')); continue
            print('%-18s %-11s %10.1f %13.2f %9d %7s %8d %9s' % (lab, n, d['rd'], d['gen'], d['pn'], '-' if d['cn'] is None else d['cn'], d['gn'], d['acc']))
    print('(read tok = cached + new prompt tokens on both sides; Ollama does not report its cached count;'
          ' accepted = draft tokens accepted by llama-server; Ollama does not report it per request)')
    def compare(title, pairs, must):
        print('\n' + title)
        bad = 0
        for a_lab, b_lab in pairs:
            for n in names:
                a, b = load(a_lab, n), load(b_lab, n)
                yes, no = ('yes', 'NO') if must else ('same', 'different')
                s = '?' if a is None or b is None else (yes if a['text'] == b['text'] else no)
                bad += s == no
                print('  %s vs %s  %-11s %s' % (b_lab, a_lab, n, s))
        if must:
            print('  => %s' % ('ALL IDENTICAL' if bad == 0 else 'DIFFERENCES FOUND: %d (this must not happen; report it)' % bad))
        return bad
    plain = [l for l in labels if not l.startswith('ollama') and not l.endswith('+mtp')]
    mtp = [l for l in labels if not l.startswith('ollama') and l.endswith('+mtp')]
    if len(plain) >= 2:
        compare('Same text (llama-server builds; MUST be identical):', [(plain[0], o) for o in plain[1:]], True)
    if len(mtp) >= 2:
        compare('Same text (llama-server builds with the MTP head; MUST be identical):', [(mtp[0], o) for o in mtp[1:]], True)
    if plain and mtp:
        bad = compare('MTP head vs plain, same build (expected identical at temperature 0; report a difference):',
                      [(b[:-4], b) for b in mtp if b[:-4] in plain], False)
        print('  => %s' % ('identical' if bad == 0 else '%d differences' % bad))
    if 'ollama' in labels and plain:
        compare('Ollama text vs %s (information only; different engine/version, not expected to match):' % plain[0], [(plain[0], 'ollama')], False)
    if 'ollama' in labels and 'ollama-mtp' in labels:
        compare('Ollama with MTP head vs Ollama plain (information only):', [('ollama', 'ollama-mtp')], False)
PY

ps_json() { curl -fsS --max-time 5 http://$OHOST/api/ps; }
# 0 = listed, 1 = not listed, 2 = cannot tell (treat as listed)
listed() { local j; j=$(ps_json 2>/dev/null) || return 2; print -r -- "$j" | python3 -I $OUT/drive.py listed $OUT $1; }

say "== Ollama vs llama-server: $M"
say "   model file $(gb $MSIZE) GB; Ollama name $NAME; builds $BUILDS; $NPRED tokens per request; context $CTX; temperature 0, seed 1, thinking off"
[[ -n $HEAD ]] && say "   MTP head $HEAD ($(gb $HSIZE) GB), $DRAFT tokens ahead; Ollama MTP name $NAME_MTP"
say "   long request: $DOC cut to $LONG_CHARS characters (about $(( LONG_CHARS / 4 )) tokens, approximate; real count is in the table)"
[[ -n $QUICK ]] && say "   QUICK=1 dry run: numbers are not meaningful"

# ---------- (0)-(2) Ollama checks ----------
DO_OLLAMA=1; DO_LLAMA=1
[[ -n $SKIP_OLLAMA ]] && { DO_OLLAMA=0; say "-- Ollama half skipped (SKIP_OLLAMA=1)"; }
if (( DO_OLLAMA )) && [[ -z $OLLAMA ]]; then
  DO_OLLAMA=0; say "-- no Ollama binary on this machine (looked at /Applications/Ollama.app/Contents/Resources/ollama and PATH): Ollama half skipped"
fi
ONAMES=(); OLABELS=(); typeset -A OPRE OEXTRA
in_list() { $OLLAMA list 2>/dev/null | awk 'NR>1 {print $1}' | grep -qx -e "$1" -e "$1:latest"; }
make_modelfile() {   # $1 = file, $2 = 1 to add the MTP head
  { print -r -- "FROM \"$M\""
    if (( $2 )); then print -r -- "DRAFT \"$HEAD\""; print -r -- "PARAMETER draft_num_predict $DRAFT"; fi } > $1
}
# room check for one Ollama model; sets OPRE[$1]; exits 5 when loading it could evict another model
ollama_room() {   # $1 = name, $2 = extra bytes (head)
  local j o on pre pctx need
  j=$(ps_json 2>/dev/null) || { say "   cannot read /api/ps: refusing (cannot tell which models are loaded)"; exit 5; }
  print -r -- "$j" > $OUT/ollama-ps-$1.json
  read o on pre pctx <<< "$(print -r -- "$j" | python3 -I $OUT/drive.py ps $OUT $1 2>/dev/null || print -- '-1 -1 0 0')"
  (( on < 0 )) && { say "   cannot parse /api/ps: refusing"; exit 5; }
  OPRE[$1]=$pre
  need=$(( MSIZE + $2 + MARGIN_GB * 1073741824 ))
  say "   $1: GPU budget about $(( LIMIT_MB / 1024 )) GB; other models loaded in Ollama: $on ($(gb $o) GB); this model needs about $(gb $need) GB (file + margin)"
  if (( pre )); then
    say "   note: $1 was already loaded before this run; it will be left loaded afterwards"
    (( pctx > 0 && pctx != CTX )) && say "   note: that copy runs with context $pctx; our requests use $CTX, so Ollama will RELOAD it with context $CTX (it stays loaded that way afterwards)"
    return 0
  fi
  if (( o + need > LIMIT_MB * 1048576 )); then
    if (( on > 0 )); then say "   REFUSED: loading $1 would make Ollama unload the other models (other services use them)."
    else say "   REFUSED: $1 does not fit Ollama's GPU budget (about $(( LIMIT_MB / 1024 )) GB)."; fi
    say "   Stop other programs that use Ollama (and unload its models), run this again, then restart them."
    exit 5
  fi
  if (( on >= MAX_LOADED )); then
    say "   REFUSED: $on other models are loaded; Ollama unloads one when it reaches its model-count limit (assumed $MAX_LOADED; set MAX_LOADED= if you know OLLAMA_MAX_LOADED_MODELS)."
    say "   Stop other programs that use Ollama (and unload its models), run this again, then restart them."
    exit 5
  fi
  mem_ok "Ollama $1" $2 || exit 5
}
if (( DO_OLLAMA )); then
  say "-- (0) CLI: $($OLLAMA --version 2>&1 | tr '\n' ' ')"
  if ! curl -fsS --max-time 3 http://$OHOST/api/version > $OUT/ollama-version.json 2>/dev/null; then
    say "   Ollama server is NOT answering on $OHOST. This script does not start or stop Ollama."
    say "   Start the Ollama app (or your services), or run with SKIP_OLLAMA=1 for the llama-server half only."
    exit 3
  fi
  say "   Ollama server is up on $OHOST; server version: $(<$OUT/ollama-version.json)"
  ONAMES=($NAME); OLABELS=(ollama); OEXTRA[$NAME]=0
  [[ -n $HEAD ]] && { ONAMES+=($NAME_MTP); OLABELS+=(ollama-mtp); OEXTRA[$NAME_MTP]=$HSIZE; }
  say "-- (1) are '${(j:' and ':)ONAMES}' in 'ollama list'?"
  MISSING=(); need_disk=0
  for n in $ONAMES; do
    if in_list $n; then say "   $n: found"; else say "   $n: NOT FOUND"; MISSING+=($n); fi
  done
  if (( $#MISSING )); then
    (( ${MISSING[(Ie)$NAME]} )) && need_disk=$(( need_disk + MSIZE ))
    (( ${MISSING[(Ie)$NAME_MTP]} )) && need_disk=$(( need_disk + HSIZE ))   # the model blob is shared between the two
    OM=${OLLAMA_MODELS:-$HOME/.ollama/models}; d=$OM; while [[ ! -d $d && $d != / ]]; do d=${d:h}; done
    free=$(( $(df -k $d | awk 'NR==2 {print $4}') * 1024 ))
    say "   'ollama create' COPIES files into Ollama's store ($OM, as seen by this shell; the server's OLLAMA_MODELS may differ):"
    say "   about $(gb $need_disk) GB of extra disk; free there now: $(gb $free) GB. Remove later with: $OLLAMA rm ${(j: :)MISSING}"
    for n in $MISSING; do
      mf=$OUT/Modelfile.$n
      [[ $n == $NAME_MTP ]] && make_modelfile $mf 1 || make_modelfile $mf 0
      say "   To create $n by hand:"
      sed 's/^/       | /' $mf | tee -a $R > /dev/null
      say "     $OLLAMA create $n -f <that Modelfile>   (saved as $mf)"
    done
    if [[ -n $CREATE ]]; then
      if (( free < need_disk + 10 * 1073741824 )); then
        say "   REFUSED: CREATE=1 needs $(gb $(( need_disk + 10 * 1073741824 ))) GB free (copy + 10 GB), only $(gb $free) GB free."
        exit 4
      fi
      for n in $MISSING; do
        say "   CREATE=1: creating $n now (takes a few minutes)"
        $OLLAMA create $n -f $OUT/Modelfile.$n > $OUT/create-$n.log 2>&1; rc=$?
        tail -5 $OUT/create-$n.log | sed 's/^/   | /' | tee -a $R > /dev/null
        (( rc == 0 )) || { say "   create of $n FAILED (exit $rc); see $OUT/create-$n.log"; exit 4; }
        in_list $n || { say "   create did not produce $n"; exit 4; }
      done
    else
      say "   Not created (set CREATE=1 to let this script do it). Stopping here; or run with SKIP_OLLAMA=1."
      exit 4
    fi
  fi
  for n in $ONAMES; do
    $OLLAMA show $n > $OUT/ollama-show-$n.txt 2>&1
    $OLLAMA show $n --template > $OUT/ollama-template-$n.txt 2>&1
    $OLLAMA show $n --modelfile > $OUT/ollama-modelfile-$n.txt 2>&1
    say "   $n:"
    sed -n '1,40p' $OUT/ollama-show-$n.txt | sed 's/^/   | /' | tee -a $R > /dev/null
    grep -E '^(FROM|DRAFT|PARAMETER)' $OUT/ollama-modelfile-$n.txt | sed 's#/Users/[^/ ]*#~#; s/^/   modelfile | /' | tee -a $R > /dev/null
    say "   chat template Ollama will use: $(head -c 300 $OUT/ollama-template-$n.txt | tr '\n' ' ')..."
    grep -q '{{ .Prompt }}' $OUT/ollama-template-$n.txt && [[ $(wc -l < $OUT/ollama-template-$n.txt) -le 2 ]] && \
      say "   WARNING: Ollama's template looks like a bare prompt (no chat template detected from the GGUF): its answers will not be comparable."
  done
  [[ -n $HEAD ]] && ! grep -q '^DRAFT' $OUT/ollama-modelfile-$NAME_MTP.txt && \
    say "   WARNING: $NAME_MTP shows no DRAFT line: Ollama may not use the head (check its server log below)"
  say "-- (2) memory and other loaded models"
  $OLLAMA ps 2>&1 | sed 's/^/   | /' | tee -a $R > /dev/null
  # Ollama evicts idle models when a new one does not fit its GPU budget or the model-count limit; refuse instead
  LIMIT_MB=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null); (( LIMIT_MB > 0 )) || LIMIT_MB=$(( $(sysctl -n hw.memsize) * 3 / 4 / 1048576 ))
  for n in $ONAMES; do ollama_room $n $OEXTRA[$n]; done
fi
for b in $BUILDS; do [[ -x variants/$b/bin/llama-server ]] || { say "missing variants/$b/bin/llama-server"; exit 2; }; done
CONFIGS=(); for b in $BUILDS; do CONFIGS+=($b); [[ -n $HEAD ]] && CONFIGS+=($b+mtp); done
if [[ -n $CHECK ]]; then
  say "-- CHECK=1: checks passed; would now run Ollama (${(j: :)ONAMES:-skipped}) and llama-server ($CONFIGS). Stopping."
  exit 0
fi

# ---------- (3) Ollama runs ----------
LABELS=()
if (( DO_OLLAMA )); then
  OLOG=$HOME/.ollama/logs/server.log
  for (( k = 1; k <= $#ONAMES; k++ )); do
    n=$ONAMES[k]; lab=$OLABELS[k]
    (( k > 1 )) && { say "-- (2) again before $n"; ollama_room $n $OEXTRA[$n]; }
    pre=$OPRE[$n]
    say "-- (3) Ollama $n (/api/chat, stream false, num_ctx $CTX for every request$( (( pre )) || print ', keep_alive 0 on the last request'))"
    OL0=0; [[ -f $OLOG ]] && OL0=$(wc -l < $OLOG)
    python3 -I $OUT/drive.py ollama $OUT $OHOST $n $lab $NPRED $DOC $LONG_CHARS $CTX $pre 2>&1 | tee -a $R
    LABELS+=($lab)
    if [[ -f $OLOG ]]; then
      tail -n +$((OL0 + 1)) $OLOG > $OUT/ollama-server-log-$lab.txt
      grep -iE 'engine|runner|architecture|backend|offload|draft|spec|accept|error' $OUT/ollama-server-log-$lab.txt | head -40 | sed 's/^/   log | /' | tee -a $R > /dev/null
    else
      say "   (no Ollama server log at ~/.ollama/logs/server.log)"
    fi
    if (( ! pre )); then   # unload only our model (also if the last request failed), then wait until Ollama lets go
      curl -fsS --max-time 30 http://$OHOST/api/generate -d "{\"model\":\"$n\",\"keep_alive\":0}" > /dev/null 2>&1
      st=0
      for i in {1..60}; do listed $n; st=$?; (( st == 1 )) && break; sleep 1; done
      if (( st != 1 )); then
        say "   $n still listed in 'ollama ps' (or /api/ps unreadable) after 60 s: skipping the rest so two copies are never in memory at once"
        DO_LLAMA=0; break
      fi
    fi
    sleep 3
  done
fi

# ---------- (4) llama-server runs ----------
if (( DO_LLAMA )); then
  say "-- (4) llama-server runs (/v1/chat/completions, -c $CTX -b 512 -ub 512 -ngl 99 -np 1, chat template from the GGUF, enable_thinking false$([[ -n $HEAD ]] && print ", +mtp: --spec-type draft-mtp -md HEAD --spec-draft-n-max $DRAFT"))"
  for c in $CONFIGS; do
    b=${c%+mtp}; extra=(); xb=0
    [[ $c == *+mtp ]] && { extra=($SPEC); xb=$HSIZE; }
    curl -fsS --max-time 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { say "port $PORT is busy (not ours): set PORT=..."; break; }
    mem_ok "$c" $xb || break
    variants/$b/bin/llama-server -m $M -c $CTX -b 512 -ub 512 -ngl 99 -np 1 $extra --port $PORT --host 127.0.0.1 --no-webui --jinja > $OUT/server-$c.log 2>&1 &
    pid=$!
    caffeinate -i -w $pid &
    ok=0
    for i in {1..900}; do
      curl -fsS --max-time 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { ok=1; break; }
      kill -0 $pid 2>/dev/null || break
      sleep 1
    done
    if (( ok )); then
      python3 -I $OUT/drive.py llama $OUT $PORT $c $NPRED $DOC $LONG_CHARS 2>&1 | tee -a $R
      LABELS+=($c)
    else
      say "$c: server did not start; last log lines:"; tail -5 $OUT/server-$c.log | sed 's/^/    /' | tee -a $R
    fi
    kill $pid 2>/dev/null; wait $pid 2>/dev/null
    sleep 3
  done
else
  say "-- (4) llama-server half skipped (our Ollama model is still loaded)"
fi

# ---------- (5) table ----------
python3 -I $OUT/drive.py report $OUT $LABELS 2>&1 | tee -a $R
say ""; say "RESULT saved in $OUT/RESULT.txt (paste everything from the == line down)"
