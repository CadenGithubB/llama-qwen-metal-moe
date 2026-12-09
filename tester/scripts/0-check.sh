#!/bin/zsh
# Step 0: look at this Mac and say whether the next steps can run. READ-ONLY: installs nothing, changes nothing,
# uses no network.
source ${0:A:h}/common.sh

ok=1
warn() { say "  ! $*"; }
bad()  { say "  X $*"; ok=0; }

say "== this Mac"
chip=$(sysctl -n machdep.cpu.brand_string 2>/dev/null)
ram_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))
say "  chip: $chip"
say "  memory: ${ram_gb} GB    macOS $(sw_vers -productVersion)    arch $(uname -m)"
[[ $(uname -m) == arm64 ]] || bad "this needs an Apple-silicon Mac (arm64)"
wl=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null)
say "  GPU memory limit setting (iogpu.wired_limit_mb): ${wl:-unreadable} (0 = macOS default, about 75-85% of memory)"
(( ram_gb >= 48 )) || warn "the Q4_K_M model is 37.3 GB: with ${ram_gb} GB it will not fit on the GPU; 4-test.sh checks this and skips what does not fit"

say "== disk (this folder: $ROOT)"
free_gb=$(df -g $ROOT | awk 'NR==2 {print $4}')
say "  free: ${free_gb} GB"
say "  needed: about 1.5 GB for source and builds, 39.3 GB for the model and head, and up to 7 GB while the 262K test runs"
(( free_gb >= 50 )) || bad "less than 50 GB free here"

say "== tools (nothing is installed by these scripts)"
if xcode-select -p > /dev/null 2>&1; then say "  Xcode command line tools: $(xcode-select -p)"
else bad "Xcode command line tools missing: install with  xcode-select --install  (Apple's own installer)"; fi
for t in git curl python3 shasum; do need $t && say "  $t: $(command -v $t)" || bad "$t missing"; done
if need cmake; then say "  cmake: $(cmake --version | head -1)"
else bad "cmake missing: install it, e.g.  brew install cmake  (or  python3 -m pip install --user cmake)"; fi
need ninja && say "  ninja: found (faster builds)" || say "  ninja: not found (optional; builds use make instead)"

say "== other programs that use the GPU (the speed test needs them idle; nothing is stopped by these scripts)"
busy=0
for p in "ollama runner" ollama_llama_server "LM Studio" llama-server mlx_lm; do
  if pgrep -fi "$p" > /dev/null 2>&1; then warn "running: $p (quit it, or at least unload its models, before 4-test.sh)"; busy=1; fi
done
(( busy )) || say "  none found"

say "== already done here"
[[ -d $STOCK/.git ]] && say "  source: stock present" || say "  source: not fetched yet (1-get-source.sh)"
[[ -d $MOD/.git ]]   && say "  source: modified present" || true
[[ -x $STOCK/build/bin/llama-server && -x $MOD/build/bin/llama-server ]] && say "  builds: both present" || say "  builds: not built yet (2-build.sh)"
[[ -f $MODELS/$MAIN_FILE ]] && say "  model: $MAIN_FILE present" || say "  model: not downloaded yet (3-get-models.sh)"

say ""
(( ok )) && say "RESULT: OK, the next steps can run on this Mac." || say "RESULT: fix the X lines first."
