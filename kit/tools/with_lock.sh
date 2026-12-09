#!/bin/zsh
# Run a command while holding the machine-wide build/GPU lock, so that several agents never build in the shared
# llama.cpp tree or run GPU tests at the same time (8 GB machine, one GPU, one shared source tree).
#   zsh tools/with_lock.sh COMMAND [ARGS...]
# Waits up to LOCK_WAIT seconds (default 420) for the lock; exits 75 if it is still busy (just run it again).
# Priority: if $L.prio exists, a waiter whose command or folder contains one of its words (one per line) goes first:
# while such a waiter is waiting, other waiters do not take the lock.
L=${WITH_LOCK_FILE:-${TMPDIR:-/tmp}/llama-qwen-metal-moe-build-gpu.lock}
W=${LOCK_WAIT:-420}; t=0
me="$PWD $*"; prio=0
if [[ -f $L.prio ]]; then for w in ${(f)"$(<$L.prio)"}; do [[ -n $w && $me == *$w* ]] && prio=1; done; fi
(( prio )) && { touch $L.pw.$$; trap 'rm -f $L.pw.$$' EXIT INT TERM; }
prio_waiting() {
  local f p
  for f in $L.pw.*(N); do p=${f##*.}; if kill -0 $p 2>/dev/null; then return 0; else rm -f $f; fi; done
  return 1
}
while true; do
  if (( ! prio )) && prio_waiting; then :; elif mkdir $L 2>/dev/null; then break; fi
  p=$(cat $L/pid 2>/dev/null)
  if [[ -n $p ]] && ! kill -0 $p 2>/dev/null; then rm -rf $L; continue; fi   # holder is gone: stale lock
  (( t >= W )) && { print -u2 "with_lock: still busy after ${W}s (held by pid $p: $(cat $L/what 2>/dev/null)); run the command again"; exit 75; }
  if (( prio )); then sleep 0.5; (( t += 1 )); else sleep 3; (( t += 3 )); fi
done
rm -f $L.pw.$$
print $$ > $L/pid; print -r -- "$*" | cut -c1-160 > $L/what
trap 'rm -rf $L' EXIT INT TERM
"$@"
