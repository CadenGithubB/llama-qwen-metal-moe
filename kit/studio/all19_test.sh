#!/bin/zsh
# srv-all19 (all18 + replay conv-history fusion, note 37) against upstream and all18, llama-server, plain and MTP head.
#   zsh studio/all19_test.sh MODEL.gguf MTP_HEAD.gguf [UD_MODEL.gguf]
# Step 0: test-backend-ops (all19-test) for the new kernel, plain and with its self-check.
# Step 1: context 4096: upstream, all18, all19, all19 with the change off (off), all19 with its self-check (verify);
#         then again in reverse order.  Step 2: context 262144: upstream, all18, all19, all19 verify.
# Step 3 (if a third model is given, e.g. unsloth UD-Q4_K_M): context 4096, upstream, all18, all19.
ROOT=${0:A:h:h}; cd $ROOT
M=${1:A}; HEAD=${2:+${2:a}}; UD=${3:+${3:A}}
[[ -f $M && -n $HEAD && -f $HEAD ]] || { print "usage: zsh studio/all19_test.sh MODEL.gguf MTP_HEAD.gguf [UD_MODEL.gguf]"; exit 2; }
for b in srv-baseline srv-all18 srv-all19; do [[ -x variants/$b/bin/llama-server ]] || { print "missing variants/$b/bin/llama-server"; exit 2; }; done
OUT=results/all19-$(date +%Y%m%d-%H%M%S); mkdir -p $OUT
export ENV_off="GGML_METAL_SSM_REPLAY_OFF=1"
export ENV_verify="GGML_METAL_SSM_REPLAY_VERIFY=1"
STEPS=(${=STEPS:-0 1 2 3})
print "ALL19 TEST  $(date)  model ${M:t}  head ${HEAD:t}  ud ${UD:t}" | tee $OUT/ALL.txt
if (( ${STEPS[(Ie)0]} )) && [[ -x variants/all19-test/bin/test-backend-ops ]]; then
  print "\n######## step 0: test-backend-ops (all19-test)" | tee -a $OUT/ALL.txt
  for spec in "SSM_CONV_STATE|" "SSM_CONV_STATE|GGML_METAL_SSM_REPLAY_VERIFY=1" "SSM_CONV_STATE|GGML_METAL_SSM_REPLAY_OFF=1" "SSM_CONV|"; do
    op=${spec%%|*}; ev=${spec#*|}
    r=$(env ${=ev} variants/all19-test/bin/test-backend-ops -b MTL0 -o $op 2>&1 | grep -E "tests passed|FAIL" | sort | uniq -c | tail -4)
    print "  $op ${ev:-(defaults)}: $r" | tee -a $OUT/ALL.txt
  done
fi
selfcheck() { for f in $1/server-srv-all19+verify-*.log(N); do print "  ${f:t}:"; grep -h -E "MISMATCH|self-check|replay|abort|GGML_ASSERT" $f | sed -E "s/^[^:]*: //" | sort | uniq -c; done | tee -a $OUT/ALL.txt; }
if (( ${STEPS[(Ie)1]} )); then
  print "\n######## step 1a: context 4096" | tee -a $OUT/ALL.txt
  REUSE=1 BUILDS="srv-baseline srv-all18 srv-all19 srv-all19+off srv-all19+verify" zsh studio/spec_depth.sh $M $HEAD 4096 2>&1 | tee -a $OUT/ALL.txt
  d1=$(ls -td results/spec-depth-* | head -1)
  print "\n######## step 1b: context 4096, reverse order" | tee -a $OUT/ALL.txt
  REUSE=1 BUILDS="srv-baseline srv-all19+off srv-all19 srv-all18" zsh studio/spec_depth.sh $M $HEAD 4096 2>&1 | tee -a $OUT/ALL.txt
  print "\n######## self-check lines (step 1a, $d1)" | tee -a $OUT/ALL.txt; selfcheck $d1
fi
if (( ${STEPS[(Ie)2]} )); then
  print "\n######## step 2: context 262144" | tee -a $OUT/ALL.txt
  REUSE=1 BUILDS="srv-baseline srv-all18 srv-all19 srv-all19+verify" zsh studio/spec_depth.sh $M $HEAD 262144 2>&1 | tee -a $OUT/ALL.txt
  d2=$(ls -td results/spec-depth-* | head -1)
  print "\n######## self-check lines (step 2, $d2)" | tee -a $OUT/ALL.txt; selfcheck $d2
fi
if (( ${STEPS[(Ie)3]} )) && [[ -n $UD && -f $UD ]]; then
  print "\n######## step 3: context 4096 (ud model ${UD:t})" | tee -a $OUT/ALL.txt
  REUSE=1 BUILDS="srv-baseline srv-all18 srv-all19" zsh studio/spec_depth.sh $UD $HEAD 4096 2>&1 | tee -a $OUT/ALL.txt
fi
print "\nSUMMARY (tokens/s; mean of write-code, edit-code, prose; 'same' = all 3 texts the same as upstream with the same mode)" | tee -a $OUT/ALL.txt
python3 -I - $OUT/ALL.txt <<'PY' | tee -a $OUT/ALL.txt
import re, sys, collections
step = None; rows = collections.OrderedDict()
for line in open(sys.argv[1]):
    m = re.match(r'#+ step (\S+): context (\d+)(.*)', line)
    if m: step = m.group(2) + (' ud' if 'ud model' in m.group(3) else ''); continue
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
