#!/bin/zsh
# Run studio/long_validate.sh on many models, one after another, and print one table at the end.
#   zsh studio/validate_all_models.sh [MODEL ...]
# MODEL: a .gguf path, or a name in models/ (with or without .gguf). Default: every models/*.gguf except MTP head files
# (names starting "mtp-") and the later parts of split files (only the -00001-of-NNNNN part is passed; llama.cpp loads
# the rest itself).
# Per model:
#   HEAD_PATTERN (default 'Qwen4-*') matching the model name -> run with the MTP head HEAD_FILE
#     (default models/mtp-Qwen4-35B-A3B-Q8_0.gguf), parts HEAD_PARTS (default "gen answers seed chat kld").
#     If HEAD_FILE is missing the model runs without a head and is marked so (and "ALL MODELS IDENTICAL" is withheld).
#   every other model -> NO_HEAD=1, parts NOHEAD_PARTS (default "gen answers seed chat kld").
#   NEEDLE=1 adds the needle part (for models whose name matches NEEDLE_PATTERN, default '*'); default NEEDLE=0
#     (the Qwen4 Q4_K_M needle check is a separate run).
# Settings passed through to long_validate.sh: BUILDS (default "srv-baseline srv-all20"; the first is the reference),
#   QUICK, KLD_CTX, KLD_CHUNKS (default here 8, QUICK: long_validate's 2), DEPTH, DRAFT, THINK, PORT, SMALL_CTX.
#   KLD runs only if the disk has room (long_validate checks; the base file is deleted after each model).
#   MODEL_TIMEOUT=seconds  stop a model that runs longer than this (0 = no limit, default); it is reported INCOMPLETE.
#   ALL_DIR=path           output folder (default results/validate-all-<date>); one OUT_DIR per model inside it.
# Before starting it prints an ESTIMATE of the run time per model (a formula, not a measurement; see est_* below,
# tunable with EST_GBPS, EST_OVERHEAD_MS, EST_MOE_OVERHEAD_MS, EST_TFLOPS, EST_LOAD_GBPS, EST_ACTIVE="name=frac,...").
# At the end: one table (model | head? | parts | OVERALL | comparisons | sanity flags | wall time), the reasons for
# every INCOMPLETE model (e.g. a build's server could not load the model), and the line "ALL MODELS IDENTICAL" only
# if every model's OVERALL is "ALL IDENTICAL". Table also in ALL_DIR/ALL-SUMMARY.txt.
# Studio: run stop other programs that use the model first and restart them afterwards (see long_validate.sh).
# Mini (8 GB): refuses to run without QUICK=1; wrap the run in tools/with_lock.sh.
ROOT=${0:A:h:h}; cd $ROOT
QUICK=${QUICK:-0}
export BUILDS=${BUILDS:-srv-baseline srv-all20}
HEAD_PATTERN=${HEAD_PATTERN:-Qwen4-*}
HEAD_FILE=${HEAD_FILE:-models/mtp-Qwen4-35B-A3B-Q8_0.gguf}
HEAD_PARTS=${HEAD_PARTS:-gen answers seed chat kld}
NOHEAD_PARTS=${NOHEAD_PARTS:-gen answers seed chat kld}
NEEDLE=${NEEDLE:-0}; NEEDLE_PATTERN=${NEEDLE_PATTERN:-*}
MODEL_TIMEOUT=${MODEL_TIMEOUT:-0}
if (( ! QUICK )); then export KLD_CHUNKS=${KLD_CHUNKS:-8}; fi
mem=$(sysctl -n hw.memsize 2>/dev/null); mem=${mem:-0}
if (( ! QUICK && mem > 0 && mem < 16 * 1024 * 1024 * 1024 )) && [[ $ALLOW_FULL_SMALL != 1 ]]; then
  print "this machine has $(( mem / 1024 / 1024 / 1024 )) GB of memory: run with QUICK=1"; exit 2
fi
[[ -f studio/long_validate.sh ]] || { print "missing studio/long_validate.sh"; exit 2; }

# ---------------------------------------------------------------- model list
is_later_part() { [[ ${1:t} == *-<->-of-<->.gguf && ${1:t} != *-00001-of-<->.gguf ]]; }
MODELS=()
if (( $# )); then
  for a in "$@"; do
    f=""
    for c in $a models/$a models/$a.gguf; do [[ -f $c ]] && { f=${c:A}; break; }; done
    [[ -n $f ]] || { print "model not found: $a"; exit 2; }
    [[ ${f:t} == mtp-* ]] && print "warning: ${f:t} looks like an MTP head file"
    is_later_part $f && { print "${f:t} is not the first part of a split model; pass the -00001-of- file"; exit 2; }
    MODELS+=$f
  done
else
  for f in models/*.gguf(N:A); do
    [[ ${f:t} == mtp-* ]] && continue
    is_later_part $f && continue
    MODELS+=$f
  done
fi
(( $#MODELS )) || { print "no models found (models/*.gguf)"; exit 2; }
mname() { local n=${1:t:r}; print -r -- ${n%-00001-of-<->}; }
msize() {  # bytes, all parts of a split file
  local f=$1
  if [[ ${f:t} == *-00001-of-<->.gguf ]]; then local s=0 p; for p in ${f%-00001-of-*}-<->-of-<->.gguf(N); do s=$(( s + $(stat -f %z $p) )); done; print $s
  else stat -f %z $f; fi
}

ALL=${ALL_DIR:-results/validate-all-$(date +%Y%m%d-%H%M%S)}
[[ -d $ALL && -n $(ls -A $ALL 2>/dev/null) ]] && { print "ALL_DIR $ALL is not empty; use a new folder"; exit 2; }
mkdir -p $ALL; ALL=${ALL:A}

# ---------------------------------------------------------------- helper (estimate + final table)
cat > $ALL/all.py <<'PY'
import os, re, sys, glob, json

def env(k, d): return float(os.environ.get(k) or d)

BPW = [('MXFP4', 4.25), ('Q8_0', 8.5), ('Q6_K', 6.56), ('Q5_K_M', 5.69), ('Q5_K_S', 5.54), ('Q4_K_M', 4.89),
       ('Q4_K_S', 4.58), ('Q4_0', 4.55), ('Q3_K_M', 3.91), ('BF16', 16.0), ('F16', 16.0)]
ACTIVE = {'gpt-oss-20b': 3.6 / 21.0}   # published active/total parameters (name does not say)

def active_frac(name):
    for kv in filter(None, os.environ.get('EST_ACTIVE', '').split(',')):
        k, v = kv.split('=')
        if k in name: return float(v), True
    for k, v in ACTIVE.items():
        if k in name: return v, True
    m = re.search(r'(\d+(?:\.\d+)?)B-A(\d+(?:\.\d+)?)B', name)
    if m: return float(m.group(2)) / float(m.group(1)), True
    return 1.0, False

def estimate(name, size, parts, head, quick, nbuilds, kctx, kchunks):
    """Upper ESTIMATE in seconds: every reply runs to its token limit. Not a measurement.
    decode ms/token = active bytes / EST_GBPS (250 GB/s) + fixed overhead (8 ms dense, 10 ms MoE); with the defaults this
    gives 22.8 ms/token for the 37.3 GB Qwen4-35B-A3B-Q4_K_M; measured upstream at 4096 depth on the M1 Max: 22.4 ms.
    Only that one point is calibrated; other models can be far off (e.g. unusual architectures).
    reading tokens/s = EST_TFLOPS (4) * 1e12 / (2 * active parameters), used for KLD."""
    bpw = next((b for q, b in BPW if q in name), 5.0)
    frac, moe = active_frac(name)
    act_bytes = size * frac
    ms = act_bytes / (env('EST_GBPS', 250) * 1e9) * 1e3 + (env('EST_MOE_OVERHEAD_MS', 10) if moe and frac < 1 else env('EST_OVERHEAD_MS', 8))
    n_gen, n_ans, n_seed, n_chat = (150, 400, 80, 60) if quick else (2000, 2000, 400, 300)
    tok = 0; starts = 0
    if 'gen' in parts: tok += 10 * n_gen * (2 if head else 1); starts += 2 if head else 1
    if 'answers' in parts: tok += 10 * n_ans
    if 'seed' in parts: tok += 3 * n_seed
    if 'chat' in parts: tok += 8 * n_chat
    if any(p in parts for p in ('answers', 'seed', 'chat')) and not ('gen' in parts): starts += 1
    if 'needle' in parts: starts += 1
    gen_s = nbuilds * tok * ms / 1e3
    params = size * 8 / bpw * frac
    pp = env('EST_TFLOPS', 4) * 1e12 / (2 * params)
    kld_s = 0.0
    if 'kld' in parts: kld_s = (2 + (nbuilds - 1)) * kctx * kchunks / pp
    needle_s = 0.0
    if 'needle' in parts:
        depth = int(os.environ.get('DEPTH') or (3000 if quick else 262144 - 512))
        needle_s = nbuilds * 2 * depth / pp   # read once + a slower deep read; rough
    load_s = nbuilds * starts * size / (env('EST_LOAD_GBPS', 2) * 1e9)
    return ms, gen_s + kld_s + needle_s + load_s, gen_s, kld_s + needle_s, load_s

def fmt(s):
    s = int(s); return '%dh%02dm' % (s // 3600, s % 3600 // 60) if s >= 3600 else '%dm%02ds' % (s // 60, s % 60)

def cmd_estimate(rows_file, quick, nbuilds, kctx, kchunks):
    tot = 0
    print('RUNTIME ESTIMATE (an ESTIMATE from a formula, NOT measured; upper bound: every reply runs to its token limit)')
    print('  %-44s %7s  %-4s  %-30s %9s  %10s' % ('model', 'GB', 'head', 'parts', 'ms/token', 'ESTIMATE'))
    for line in open(rows_file):
        name, size, head, parts = line.rstrip('\n').split('\t')
        size = int(size); head = head == '1'
        ms, t, g, k, l = estimate(name, size, parts.split(), head, quick == '1', int(nbuilds), int(kctx), int(kchunks))
        tot += t
        print('  %-44s %7.1f  %-4s  %-30s %9.1f  %10s  (gen %s, kld/needle %s, loading %s)' % (name, size / 1e9, 'yes' if head else 'no', parts, ms, '~' + fmt(t), fmt(g), fmt(k), fmt(l)))
    print('  %-44s %57s' % ('TOTAL (ESTIMATE)', '~' + fmt(tot)))
    print('  Formula: decode ms/token = active GB / %g GB/s + overhead; edit EST_* to tune. Real times are in the final table.' % env('EST_GBPS', 250))

def cmd_table(alldir):
    rows = []; reasons = []; all_ok = True; head_missing = False
    for line in open(os.path.join(alldir, 'models.tsv')):
        name, size, head, parts, headnote = line.rstrip('\n').split('\t')
        d = os.path.join(alldir, name)
        meta = {}
        try: meta = json.load(open(os.path.join(alldir, name + '.meta.json')))
        except Exception: pass
        overall = None; comps = 0; flags = '?'
        sp = os.path.join(d, 'SUMMARY.txt')
        if os.path.exists(sp):
            s = open(sp, errors='replace').read()
            m = re.search(r'(?m)^OVERALL:.*$', s); overall = m.group(0).strip() if m else None
            for a, b in re.findall(r'identity: (\d+) PASS, (\d+) FAIL', s): comps += int(a) + int(b)
            comps += len(re.findall(r'(PASS|FAIL) \(statistics', s))
            m = re.search(r'== sanity flags \((\d+)\)', s); flags = m.group(1) if m else '?'
        why = []
        for f in sorted(glob.glob(os.path.join(d, 'logs', 'server-FAILED-*.txt'))):
            why.append((open(f, errors='replace').read().strip().splitlines() or ['?'])[0])
        if meta.get('timeout'): why.append('stopped after MODEL_TIMEOUT=%ss' % meta.get('timeout'))
        if str(meta.get('rc', '?')) != '0': why.append('long_validate exit %s' % meta.get('rc', '?'))
        if overall is None:
            last = ''
            try: last = [x for x in open(os.path.join(alldir, name + '.console.txt'), errors='replace').read().splitlines() if x.strip()][-1][:160]
            except Exception: pass
            overall = 'OVERALL: INCOMPLETE (no SUMMARY.txt; long_validate exit %s)' % meta.get('rc', '?')
            why.append('long_validate ended without a summary (exit %s); last console line: %s' % (meta.get('rc', '?'), last))
        if overall.startswith('OVERALL: ALL IDENTICAL') and why:
            overall = 'OVERALL: INCOMPLETE (%s)' % '; '.join(why)   # never call a model identical if something failed
        ok = overall.startswith('OVERALL: ALL IDENTICAL')
        all_ok &= ok
        if headnote: head_missing = True; why.append(headnote)
        if not ok or headnote:
            for w in why or ['see %s/SUMMARY.txt' % d]: reasons.append('%s: %s' % (name, w))
        hcol = 'yes' if head == '1' else ('NO (head file missing)' if headnote else 'no')
        rows.append((name, hcol, parts, overall, str(comps), flags, fmt(meta['secs']) if 'secs' in meta else '?'))
    hdr = ('model', 'head?', 'parts', 'OVERALL', 'comparisons', 'sanity flags', 'wall time')
    w = [max(len(r[i]) for r in rows + [hdr]) for i in range(len(hdr))]
    out = []
    line = lambda r: ' | '.join(x.ljust(w[i]) for i, x in enumerate(r)).rstrip()
    out.append(line(hdr)); out.append('-+-'.join('-' * x for x in w))
    for r in rows: out.append(line(r))
    if reasons:
        out.append(''); out.append('Why not identical / notes:')
        for x in reasons: out.append('  ' + x)
    out.append('')
    n_ok = sum(r[3].startswith('OVERALL: ALL IDENTICAL') for r in rows)
    if all_ok and rows and not head_missing: out.append('ALL MODELS IDENTICAL')
    elif all_ok and rows: out.append('NOT CONFIRMED: every OVERALL is ALL IDENTICAL, but a head file was missing (head runs skipped)')
    else: out.append('NOT ALL MODELS IDENTICAL: %d of %d models ALL IDENTICAL' % (n_ok, len(rows)))
    open(os.path.join(alldir, 'ALL-SUMMARY.txt'), 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out))
    sys.exit(0 if (all_ok and rows and not head_missing) else 1)

if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'estimate': cmd_estimate(*a[1:])
    elif a[0] == 'table': cmd_table(a[1])
PY

# ---------------------------------------------------------------- plan
: > $ALL/models.tsv
typeset -A MHEAD MPARTS MNOTE MPATH
for f in $MODELS; do
  n=$(mname $f)
  [[ -n $MPATH[$n] ]] && { print "two models share the name $n: $MPATH[$n] and $f; give only one of them"; exit 2; }
  MPATH[$n]=$f
  if [[ $n == ${~HEAD_PATTERN} ]]; then
    if [[ -f $HEAD_FILE ]]; then MHEAD[$n]=1; P=$HEAD_PARTS; MNOTE[$n]=""
    else MHEAD[$n]=0; P=$NOHEAD_PARTS; MNOTE[$n]="head file $HEAD_FILE missing: ran without the MTP head"; fi
  else MHEAD[$n]=0; P=$NOHEAD_PARTS; MNOTE[$n]=""; fi
  [[ $NEEDLE == 1 && $n == ${~NEEDLE_PATTERN} && " $P " != *" needle "* ]] && P="$P needle"
  MPARTS[$n]=$P
  print -r -- "$n	$(msize $f)	$MHEAD[$n]	$P	$MNOTE[$n]" >> $ALL/models.tsv
done
{
  print "VALIDATE ALL MODELS  $(date)  host $(hostname -s)  builds: $BUILDS  QUICK=$QUICK  output $ALL"
  print "  models: ${#MODELS}   head pattern '$HEAD_PATTERN' -> ${HEAD_FILE:t}$( [[ -f $HEAD_FILE ]] || print ' (MISSING)')   NEEDLE=$NEEDLE   MODEL_TIMEOUT=$MODEL_TIMEOUT"
  if (( QUICK )); then KC=${KLD_CTX:-512}; KN=${KLD_CHUNKS:-2}; else KC=${KLD_CTX:-4096}; KN=${KLD_CHUNKS:-8}; fi
  print "  kld -c $KC --chunks $KN"
  cut -f1-4 $ALL/models.tsv > $ALL/est.tsv
  python3 -I $ALL/all.py estimate $ALL/est.tsv $QUICK ${#${=BUILDS}} $KC $KN
  print
} 2>&1 | tee $ALL/PLAN.txt

# ---------------------------------------------------------------- run
CP=""; WD=""
treepids() { local c; for c in $(pgrep -P $1 2>/dev/null); do treepids $c; done; print $1; }
killtree() { local p=($(treepids $1)); kill -TERM $p 2>/dev/null; }
stop_all() { [[ -n $WD ]] && killtree $WD; [[ -n $CP ]] && killtree $CP; wait 2>/dev/null; }
trap 'print "\ninterrupted: stopping the current model"; stop_all; exit 130' INT TERM

i=0
for f in $MODELS; do
  (( i++ )); n=$(mname $f); OUTM=$ALL/$n
  if [[ $MHEAD[$n] == 1 ]]; then HA=${HEAD_FILE:A}; NH=0; else HA=-; NH=1; fi
  rm -f $ALL/$n.rc
  print "\n######## [$i/${#MODELS}] $n   head: $( ((NH)) && print no || print ${HA:t})   parts: $MPARTS[$n]   $(date +%H:%M:%S)"
  print "         console: $ALL/$n.console.txt"
  t0=$(date +%s)
  ( { NO_HEAD=$NH NEEDLE=$( [[ " $MPARTS[$n] " == *" needle "* ]] && print 1 || print 0 ) OUT_DIR=$OUTM QUICK=$QUICK \
      zsh studio/long_validate.sh $f $HA "$MPARTS[$n]"; print $? > $ALL/$n.rc; } 2>&1 | tee $ALL/$n.console.txt | grep -E --line-buffered '^(-- |OVERALL|  SKIP|.*server did not start|.*FAILED)' ) &
  CP=$!; WD=""; TO=0
  if (( MODEL_TIMEOUT > 0 )); then
    ( sleep $MODEL_TIMEOUT; kill -0 $CP 2>/dev/null && { print "TIMEOUT after ${MODEL_TIMEOUT}s: stopping $n"; touch $ALL/$n.TIMEOUT; killtree $CP; } ) &
    WD=$!
  fi
  wait $CP
  rc=$(cat $ALL/$n.rc 2>/dev/null); rc=${rc:-none}
  [[ -n $WD ]] && { killtree $WD; wait $WD 2>/dev/null; }
  [[ -f $ALL/$n.TIMEOUT ]] && TO=$MODEL_TIMEOUT
  secs=$(( $(date +%s) - t0 ))
  print "{\"rc\": \"$rc\", \"secs\": $secs, \"timeout\": $TO}" > $ALL/$n.meta.json
  CP=""; WD=""
  print "         done in ${secs}s"
done

print "\n================================================================ ALL MODELS"
python3 -I $ALL/all.py table $ALL; rc=$?
print "\nAll output in $ALL  (ALL-SUMMARY.txt, PLAN.txt, <model>/SUMMARY.txt, <model>.console.txt)"
exit $rc
