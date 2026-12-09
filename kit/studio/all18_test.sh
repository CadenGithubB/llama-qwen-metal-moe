#!/bin/zsh
# srv-all18 (all15 + expert kernel shape constants + gate fold / top-k for the check pass + server greedy scan and
# prompt copy) against upstream and all15, through llama-server, plain and with the MTP head.
#   zsh studio/all18_test.sh MODEL.gguf MTP_HEAD.gguf
# Step 1, context 4096: upstream, all15, all18, all18 with every Q4_K expert shape on constants (fcall), all18 with
#         every self-check on (check: slower; its text must still be the same as upstream). Then the same builds
#         again in the reverse order (drift control).
# Step 2, context 262144: upstream, all15, all18, all18 fcall, all18 check (document read once per mode, then restored).
# Step 0: test-backend-ops of all18-test (top-k, expert kernel; skipped if that build is missing).
# STEPS="1" or STEPS="2" runs one step only.
ROOT=${0:A:h:h}; cd $ROOT
M=${1:A}; HEAD=${2:+${2:a}}
[[ -f $M && -n $HEAD && -f $HEAD ]] || { print "usage: zsh studio/all18_test.sh MODEL.gguf MTP_HEAD.gguf"; exit 2; }
for b in srv-baseline srv-all15 srv-all18; do [[ -x variants/$b/bin/llama-server ]] || { print "missing variants/$b/bin/llama-server"; exit 2; }; done
OUT=results/all18-$(date +%Y%m%d-%H%M%S); mkdir -p $OUT
export ENV_fcall="GGML_METAL_MVID_FC_ALL=1"
export ENV_check="GGML_METAL_MVID_FC_VERIFY=1 GGML_METAL_GATE_FOLD_ROWS_VERIFY=1 GGML_METAL_TOP_K_TWO_VERIFY=1 LLAMA_SAMPLER_ARGMAX_VERIFY=1 LLAMA_SPEC_PROMPT_VERIFY=1"
export ENV_fcallcheck="GGML_METAL_MVID_FC_ALL=1 $ENV_check"
STEPS=(${=STEPS:-0 1 2})
print "ALL18 TEST  $(date)  model ${M:t}  head ${HEAD:t}" | tee $OUT/ALL.txt
if (( ${STEPS[(Ie)0]} )) && [[ -x variants/all18-test/bin/test-backend-ops ]]; then
  print "\n######## step 0: test-backend-ops (all18-test)" | tee -a $OUT/ALL.txt
  for spec in "TOP_K|" "TOP_K|GGML_METAL_TOP_K_TWO_VERIFY=1" "MUL_MAT_ID|" "MUL_MAT_ID|GGML_METAL_MVID_FC_ALL=1" "MUL_MAT_ID|GGML_METAL_MVID_FC_VERIFY=1 GGML_METAL_MVID_FC_ALL=1"; do
    op=${spec%%|*}; ev=${spec#*|}
    r=$(env ${=ev} variants/all18-test/bin/test-backend-ops -b MTL0 -o $op 2>&1 | grep -E "tests passed|FAIL" | sort | uniq -c | tail -4)
    print "  $op ${ev:-(defaults)}: $r" | tee -a $OUT/ALL.txt
  done
fi
if (( ${STEPS[(Ie)1]} )); then
  print "\n######## step 1a: context 4096" | tee -a $OUT/ALL.txt
  REUSE=1 BUILDS="srv-baseline srv-all15 srv-all18 srv-all18+fcall srv-all18+check srv-all18+fcallcheck" zsh studio/spec_depth.sh $M $HEAD 4096 2>&1 | tee -a $OUT/ALL.txt
  d1=$(ls -td results/spec-depth-* | head -1)
  print "\n######## step 1b: context 4096, reverse order" | tee -a $OUT/ALL.txt
  REUSE=1 BUILDS="srv-baseline srv-all18+fcall srv-all18 srv-all15" zsh studio/spec_depth.sh $M $HEAD 4096 2>&1 | tee -a $OUT/ALL.txt
  print "\n######## self-check lines from the check run (step 1a, $d1)" | tee -a $OUT/ALL.txt
  for f in $d1/server-srv-all18+*check-*.log; do print "  ${f:t}:"; grep -h -E "MISMATCH|SAMPLER_ARGMAX|SPEC_PROMPT_VERIFY|self-check is running|abort|GGML_ASSERT" $f | sed -E "s/^[^:]*: //" | sort | uniq -c; done | tee -a $OUT/ALL.txt
fi
if (( ${STEPS[(Ie)2]} )); then
  print "\n######## step 2: context 262144" | tee -a $OUT/ALL.txt
  REUSE=1 BUILDS="srv-baseline srv-all15 srv-all18 srv-all18+fcall srv-all18+check" zsh studio/spec_depth.sh $M $HEAD 262144 2>&1 | tee -a $OUT/ALL.txt
  d2=$(ls -td results/spec-depth-* | head -1)
  print "\n######## self-check lines from the check run at 262144 ($d2)" | tee -a $OUT/ALL.txt
  for f in $d2/server-srv-all18+check-*.log; do print "  ${f:t}:"; grep -h -E "MISMATCH|SAMPLER_ARGMAX|SPEC_PROMPT_VERIFY|self-check is running|abort|GGML_ASSERT" $f | sed -E "s/^[^:]*: //" | sort | uniq -c; done | tee -a $OUT/ALL.txt
fi
print "\nSUMMARY (tokens/s; mean of write-code, edit-code, prose; 'same' = all 3 texts the same as upstream with the same mode)" | tee -a $OUT/ALL.txt
python3 -I - $OUT/ALL.txt <<'PY' | tee -a $OUT/ALL.txt
import re, sys, collections
step = None; rows = collections.OrderedDict()
for line in open(sys.argv[1]):
    m = re.match(r'#+ step (\S+): context (\d+)', line)
    if m: step = m.group(2); continue
    m = re.match(r'(\S+)\s+(plain|head)\s+(write-code|edit-code|prose)\s+([\d.]+) tokens/s.*?same text as plain: (.*)$', line)
    if not m: continue
    v, mode, req, tps, rest = m.groups()
    same = 'yes' if v == 'srv-baseline' else ('yes' if re.search(r'same as srv-baseline \S+: yes', rest) else 'NO')
    rows.setdefault((step, v, mode), []).append((float(tps), same))
for (step, v, mode), xs in rows.items():
    print('  ctx %-7s %-16s %-5s %7.2f tokens/s  (%s)  same as upstream: %s' % (step, v, mode, sum(t for t, _ in xs) / len(xs),
          ' '.join('%.2f' % t for t, _ in xs), 'all %d' % len(xs) if all(s == 'yes' for _, s in xs) else 'NOT ALL'))
PY
print "\nsaved in $OUT/ALL.txt (paste from SUMMARY down, plus the self-check lines)"
