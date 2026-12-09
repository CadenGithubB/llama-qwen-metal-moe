#!/bin/zsh
# Ollama stopgap: build Ollama (same version as the installed app) with our llama.cpp b12973 + all20 tree,
# run it on a second port, and A/B it against the installed app. No sudo needed.
#   zsh studio/ollama_stopgap.sh check | get-go | get-src | get-cmake | build | test | switch-instructions | clean
# Order: check, get-go, get-src, (get-cmake if check says so), build, then stop other programs that use Ollama, test, restart them.
# Every step can be re-run; finished work is skipped. Nothing system-wide, nothing in the app, its LaunchAgents
# or ~/.ollama is changed. 'test' starts a SECOND Ollama server on a PRIVATE model store, $STOP/models: a copy of
# MODEL's manifest (manifests-v2 or legacy layout, as Ollama v0.40.21 finds it) plus links to its blob files (see
# make_store). Nothing in ~/.ollama is created, renamed or deleted; the user's store is only read (manifest, blobs,
# and ~/.ollama/logs/server.log for the config line).
# Knobs (env):
#   W=~/m1-llama-work  OLLAMA_APP=/Applications/Ollama.app  OHOST=127.0.0.1:11434 (installed)  SHOST=127.0.0.1:11435
#   VARIANT=all20|stock   stock = unmodified b12973 built the same way (only to explain a text difference)
#   TARBALL=...           patched source (default $W/prototypes/ollama-b12973/llama.cpp-b12973-all20-src.tar.gz)
#   OLLAMA_TAG=0.40.21    build this Ollama version instead of the installed one
#   GO_VERSION=1.26.11    default: the 'go' line of ollama-src/go.mod
#   MODEL=qwopus3.6-coder:35b-a3b-q4_K_M  CTX=24576  NPRED=400  ROUNDS=1  MARGIN_GB=6  JOBS=8
#   ALLOW_VERSION_MISMATCH=1  test even if the installed server is not the version the stopgap was built from
#   STORE_LINK=symlink|hard   how $STOP/models refers to the user's blobs (default symlink: user inodes untouched;
#                             hard: same volume only, falls back to symlink; link count of the blob rises meanwhile)
#   GO_SHA256=<hex>           optional: pin the Go archive sha256 independently of go.dev's JSON
#   OLOG=~/.ollama/logs/server.log  installed server log, read only
PIN=b12973
W=${W:-$HOME/m1-llama-work}
APP=${OLLAMA_APP:-/Applications/Ollama.app}
OCLI=$APP/Contents/Resources/ollama
OHOST=${OHOST:-127.0.0.1:11434}
SHOST=${SHOST:-127.0.0.1:11435}
TOOLS=$W/tools
GODIR=$TOOLS/go
OSRC=$W/ollama-src
VARIANT=${VARIANT:-all20}
TARBALL_DEFAULT=$W/prototypes/ollama-b12973/llama.cpp-$PIN-all20-src.tar.gz
TARBALL=${TARBALL:-$TARBALL_DEFAULT}
TARBALL_SHA=5e0f8ff4c2272866319f548628880add704f110f7c1bea7bb4633d54438c42b2   # all20 tarball, checked on the mini
STOCK_COMMIT=59b716523f1ba73be12a9f0f51eb4c072b7fa523                          # llama.cpp tag b12973
CMAKE_PIN=4.4.4                                                                  # same as the mini
MARKERS='GGML_METAL_MVID_FC_OFF|LLAMA_SPEC_PROMPT_OFF|GGML_METAL_KPOOL_MEAN_OFF'  # all20-only strings (3 of 3)
if [[ $VARIANT == stock ]]; then LSRC=$W/ollama-llama-src-stock; STOP=$W/ollama-stopgap-stock
else LSRC=$W/ollama-llama-src; STOP=$W/ollama-stopgap; fi
MODEL=${MODEL:-qwopus3.6-coder:35b-a3b-q4_K_M}
CTX=${CTX:-24576}; NPRED=${NPRED:-400}; ROUNDS=${ROUNDS:-1}; MARGIN_GB=${MARGIN_GB:-6}; JOBS=${JOBS:-8}
# LaunchAgent labels of programs that send requests to Ollama; the test refuses to run while one is loaded.
AGENTS=(${=OLLAMA_CLIENT_AGENTS:-})
export PATH=$HOME/Library/Python/3.9/bin:$PATH

CLEAN=()
say() { print -r -- "$*"; }
ILOADED=0   # 1 while the installed server may hold MODEL from our driver
cleanup() {
  (( $+functions[stop_server] )) && stop_server
  if (( ILOADED )); then   # die() during the installed round: do not leave the model loaded there
    curl -fsS --max-time 30 http://$OHOST/api/generate -d "{\"model\":\"$MODEL\",\"keep_alive\":0}" > /dev/null 2>&1
    ILOADED=0
  fi
  (( $#CLEAN )) && rm -rf $CLEAN; CLEAN=()
}
die() { print -r -- "REFUSED: $*"; cleanup; exit ${2:-1}; }
trap 'cleanup; exit 130' INT TERM
gb() { printf '%.1f' $(( $1 / 1073741824.0 )); }
free_bytes() {   # free disk of the volume holding $1 (walks up to an existing dir)
  local d=$1; while [[ ! -d $d && $d != / ]]; do d=${d:h}; done
  print $(( $(df -k $d | awk 'NR==2 {print $4}') * 1024 ))
}
need_disk() {   # $1 path, $2 GB
  local f=$(free_bytes $1)
  (( f >= $2 * 1073741824 )) || die "only $(gb $f) GB free on the volume of $1; this step needs $2 GB"
}
avail_bytes() {   # free + inactive + speculative pages
  vm_stat | awk '/page size of/ {ps=$8} /Pages free/ {f=$3} /Pages inactive/ {i=$3} /Pages speculative/ {s=$3} END {printf "%.0f", (f+i+s)*ps}'
}
find_cmake() {
  local c
  for c in ${CMAKE:-} $(command -v cmake 2>/dev/null) $HOME/Library/Python/3.9/bin/cmake /Applications/CMake.app/Contents/bin/cmake; do
    [[ -n $c && -x $c ]] && { print $c; return 0; }
  done
  return 1
}
cmake_ok() {   # $1 = cmake; needs >= 3.24
  local v=$($1 --version 2>/dev/null | awk 'NR==1 {print $3}')
  [[ -n $v ]] || return 1
  local a=${v%%.*} r=${v#*.}; local b=${r%%.*}
  (( a > 3 || (a == 3 && b >= 24) ))
}
plist_version() { plutil -extract CFBundleShortVersionString raw -o - $APP/Contents/Info.plist 2>/dev/null; }
server_version() {   # $1 host
  curl -fsS --max-time 3 http://$1/api/version 2>/dev/null | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["version"])' 2>/dev/null
}
# Version to build: OLLAMA_TAG, else the running server, else the app's Info.plist
resolve_version() {
  VER=${OLLAMA_TAG#v}; VSRC="OLLAMA_TAG"
  [[ -z $VER ]] && { VER=$(server_version $OHOST); VSRC="installed server on $OHOST"; }
  [[ -z $VER ]] && { VER=$(plist_version); VSRC="$APP/Contents/Info.plist"; }
  [[ -n $VER ]]
}
go_wanted() {   # Go version from go.mod, else the verified default
  local g
  [[ -f $OSRC/go.mod ]] && g=$(awk '$1 == "go" {print $2; exit}' $OSRC/go.mod)
  print ${GO_VERSION:-${g:-1.26.11}}
}
# git with a ceiling, so a non-git dir never resolves to a parent repo
gitc() { local d=$1; shift; GIT_CEILING_DIRECTORIES=${d:h} git -C $d "$@"; }
src_tag() { gitc $OSRC tag --points-at HEAD 2>/dev/null | head -1; }
listen_pid() { lsof -nP -iTCP:${1##*:} -sTCP:LISTEN -t 2>/dev/null | head -1; }
# lsof only sees this user's sockets; also refuse if anything at all accepts a TCP connection there
port_free() {   # $1 host:port
  [[ -z $(listen_pid $1) ]] || return 1
  curl -s -o /dev/null --max-time 2 http://$1/ 2>/dev/null; (( $? == 7 ))   # 7 = could not connect
}
marker_count() { (( $+commands[strings] )) || { print -- -1; return; }; strings -a $1 2>/dev/null | grep -oE $MARKERS | sort -u | wc -l | tr -d ' '; }   # distinct markers
markers_ok() {   # $1 llama-server; all20 must have 3 of 3, stock 0
  local n=$(marker_count $1)
  (( n >= 0 )) || return 1   # no 'strings' tool: cannot prove anything (also not for stock)
  if [[ $VARIANT == all20 ]]; then (( n == 3 )); else (( n == 0 )); fi
}
agent_loaded() { launchctl print gui/$(id -u)/$1 >/dev/null 2>&1; }
# compat patch state in a llama.cpp tree: applied | applies | FAILS
compat_state() {   # $1 tree
  local p=$OSRC/llama/compat/001-llama-cpp-hooks.patch
  [[ -f $p ]] || { print "unknown (no ollama-src yet)"; return; }
  ( cd $1 && export GIT_CEILING_DIRECTORIES=${1:h}
    if git apply --reverse --check $p >/dev/null 2>&1; then print applied
    elif git apply --check $p >/dev/null 2>&1; then print applies
    else print FAILS; fi )
}

# ---------------------------------------------------------------------------------------------------------------
check() {
  local blockers=0 v pv c g
  say "== check ($(date '+%Y-%m-%d %H:%M'))  host $(hostname -s), user $USER, macOS $(sw_vers -productVersion 2>/dev/null), $(sysctl -n machdep.cpu.brand_string 2>/dev/null), RAM $(gb $(sysctl -n hw.memsize)) GB"
  say "-- installed Ollama"
  pv=$(plist_version)
  say "   app: $APP  Info.plist version: ${pv:-NOT FOUND}"
  [[ -x $OCLI ]] && say "   CLI: $OCLI ($($OCLI --version 2>&1 | tr '\n' ' '))" || say "   CLI: not found at $OCLI"
  v=$(server_version $OHOST)
  say "   server on $OHOST: ${v:-not answering}"
  [[ -n $v && -n $pv && $v != $pv ]] && say "   NOTE: app $pv but server $v (app updated, server not restarted?). The build uses the server version."
  [[ -x $APP/Contents/Resources/llama-server ]] && say "   bundled llama-server: $APP/Contents/Resources/llama-server ($(otool -L $APP/Contents/Resources/llama-server 2>/dev/null | grep -c libggml) libggml dylib links; 0 = static, as Ollama builds it for darwin/arm64)"
  [[ -d $APP/Contents/Resources ]] && say "   bundle Resources: $(ls $APP/Contents/Resources | grep -vE '\.(icns|png|lproj)$' | tr '\n' ' ')"
  if resolve_version; then say "   version to build: $VER (from $VSRC)"
  else say "   BLOCKER: cannot tell the installed version (server down and no Info.plist); set OLLAMA_TAG=x.y.z"; (( blockers++ )); fi
  say "   (checked on GitHub 2026-12-08: v0.40.21 and v0.40.22-rc0 pin llama.cpp b12973; v0.40.20 pins b12910)"
  if [[ -f $OSRC/LLAMA_CPP_VERSION ]]; then
    say "   ollama-src: $(src_tag) pins $(<$OSRC/LLAMA_CPP_VERSION)"
    [[ $(<$OSRC/LLAMA_CPP_VERSION) == $PIN ]] || { say "   BLOCKER: ollama-src does not pin $PIN"; (( blockers++ )); }
  fi
  say "-- disk"
  say "   $W volume: $(gb $(free_bytes $W)) GB free (get-go 2, get-src 3, build 12 GB needed [estimates])"
  say "   model store volume (~/.ollama): $(gb $(free_bytes $HOME/.ollama)) GB free (test copies only the manifest; blobs are linked into $STOP/models)"
  say "-- toolchain"
  c=$(xcode-select -p 2>/dev/null); say "   xcode-select: ${c:-NONE}"
  [[ -z $c ]] && { say "   BLOCKER: no developer tools; run 'xcode-select --install' (installer dialog; if it asks for an admin password, ask an administrator)"; (( blockers++ )); }
  say "   clang: $(clang --version 2>/dev/null | head -1)"
  say "   git: $(git --version 2>/dev/null)"
  if c=$(find_cmake) && cmake_ok $c; then say "   cmake: $c ($($c --version | head -1))"
  else
    say "   cmake >= 3.24: NOT FOUND. Get it with:  zsh studio/ollama_stopgap.sh get-cmake"
    say "     (= python3 -m pip install --user 'cmake==$CMAKE_PIN'  -> ~/Library/Python/3.9/bin/cmake, same as the mini)"
    (( blockers++ ))
  fi
  g=$(go_wanted)
  if [[ -x $GODIR/bin/go ]]; then say "   go: $($GODIR/bin/go version) (wanted go$g)"
  else say "   go: not yet in $GODIR (get-go fetches go$g darwin-arm64 from go.dev)"; fi
  say "-- sources and builds"
  [[ -f $TARBALL ]] && say "   patched source tarball: $TARBALL ($(gb $(stat -f %z $TARBALL)) GB, sha256 $(shasum -a 256 $TARBALL | cut -c1-16)...)" \
                    || { say "   BLOCKER: patched source tarball missing: $TARBALL (copy it from the mini)"; [[ $VARIANT == all20 ]] && (( blockers++ )); }
  [[ -d $OSRC ]] && say "   ollama-src: $OSRC ($(src_tag))" || say "   ollama-src: not cloned yet"
  [[ -d $LSRC ]] && say "   llama.cpp source: $LSRC (compat patch: $(compat_state $LSRC))" || say "   llama.cpp source: not unpacked yet"
  [[ -f $TARBALL && $TARBALL == $TARBALL_DEFAULT ]] && { [[ $(shasum -a 256 $TARBALL | awk '{print $1}') == $TARBALL_SHA ]] && say "   tarball sha256 matches the pinned value" \
      || { say "   BLOCKER: tarball sha256 is not the pinned $TARBALL_SHA"; [[ $VARIANT == all20 ]] && (( blockers++ )); }; }
  [[ -x $STOP/dist/ollama ]] && say "   stopgap build: $STOP/dist ($(cat $STOP/dist/BUILD-INFO.txt 2>/dev/null | head -1); all20 markers in llama-server: $(marker_count $STOP/dist/lib/ollama/llama-server)/3)" || say "   stopgap build: none yet"
  say "-- services (test needs them paused)"
  for c in $AGENTS; do agent_loaded $c && say "   loaded: $c" || say "   paused: $c"; done
  say "   memory available now: $(gb $(avail_bytes)) GB"
  say "-- plan"
  say "   1 zsh studio/ollama_stopgap.sh get-go     # go.dev tarball -> $GODIR, sha256 checked"
  say "   2 zsh studio/ollama_stopgap.sh get-src    # clone ollama v<version> -> $OSRC; unpack tarball -> $LSRC"
  say "   3 zsh studio/ollama_stopgap.sh build      # -> $STOP/dist/{ollama,lib/ollama/llama-server}"
  say "   4 stop other programs that use Ollama; zsh studio/ollama_stopgap.sh test; restart them"
  say "   5 zsh studio/ollama_stopgap.sh switch-instructions   # prints only"
  (( blockers )) && { say "== $blockers BLOCKER(S) above"; return 1; }
  say "== no blockers"
}

# ---------------------------------------------------------------------------------------------------------------
get_go() {
  local g=$(go_wanted) dl=$TOOLS/dl-go.$$ fn sha got
  if [[ -x $GODIR/bin/go ]]; then
    [[ $($GODIR/bin/go version) == "go version go$g darwin/arm64" ]] && { say "go$g already in $GODIR"; return 0; }
    die "$GODIR holds $($GODIR/bin/go version), not go$g. Move it away yourself (mv $GODIR $GODIR.old) and re-run."
  fi
  need_disk $TOOLS 2
  mkdir -p $dl || die "cannot create $dl"
  CLEAN+=($dl)
  say "-- go.dev release list"
  curl -fsSL --max-time 60 'https://go.dev/dl/?mode=json&include=all' -o $dl/list.json || die "cannot fetch the go.dev list"
  read fn sha <<< "$(python3 -I - $dl/list.json go$g <<'PY'
import json, sys
for r in json.load(open(sys.argv[1])):
    if r.get('version') == sys.argv[2]:
        for f in r['files']:
            if f.get('os') == 'darwin' and f.get('arch') == 'arm64' and f.get('kind') == 'archive':
                print(f['filename'], f['sha256']); sys.exit(0)
PY
)"
  [[ -n $fn && ${#sha} == 64 ]] || die "go$g darwin-arm64 archive not in the go.dev list"
  [[ -z $GO_SHA256 || $GO_SHA256 == $sha ]] || die "go.dev lists sha256 $sha, but GO_SHA256 pins $GO_SHA256"
  say "   $fn sha256 $sha"
  curl -fL --max-time 900 -o $dl/$fn "https://go.dev/dl/$fn" || die "download failed"
  got=$(shasum -a 256 $dl/$fn | awk '{print $1}')
  [[ $got == $sha ]] || die "sha256 mismatch: got $got"
  say "   sha256 OK"
  mkdir -p $dl/x && tar -xzf $dl/$fn -C $dl/x || die "unpack failed"
  [[ -x $dl/x/go/bin/go ]] || die "unexpected archive layout"
  mv $dl/x/go $GODIR || die "cannot move to $GODIR"
  cleanup
  say "installed: $($GODIR/bin/go version) in $GODIR"
}

get_cmake() {
  local c
  c=$(find_cmake) && cmake_ok $c && { say "cmake already OK: $c ($($c --version | head -1))"; return 0; }
  need_disk $HOME 1
  say "-- python3 -m pip install --user 'cmake==$CMAKE_PIN'  (installs into ~/Library/Python/3.9, user only; same version as the mini)"
  python3 -m pip install --user "cmake==$CMAKE_PIN" || die "pip install failed"
  c=$(find_cmake) && cmake_ok $c || die "cmake still not found"
  say "cmake: $c ($($c --version | head -1))"
}

# ---------------------------------------------------------------------------------------------------------------
get_src() {
  local t sha tmp root
  resolve_version || die "cannot tell the installed version; set OLLAMA_TAG=x.y.z"
  command -v git >/dev/null || die "git missing (xcode-select --install)"
  need_disk $W 3
  say "-- Ollama v$VER source ($VSRC)"
  if [[ -d $OSRC ]]; then
    t=$(src_tag)
    [[ $t == v$VER ]] || die "$OSRC is at '${t:-unknown}', not v$VER. Move it away yourself (mv $OSRC $OSRC.old) and re-run."
    say "   $OSRC already at v$VER"
  else
    git clone --depth 1 --branch v$VER https://github.com/ollama/ollama $OSRC || die "clone failed (does tag v$VER exist?)"
  fi
  [[ $(<$OSRC/LLAMA_CPP_VERSION) == $PIN ]] || die "Ollama v$VER pins llama.cpp $(<$OSRC/LLAMA_CPP_VERSION), not $PIN: our tree does not match it. Update the app to a $PIN release (v0.40.21) or set OLLAMA_TAG."
  say "   LLAMA_CPP_VERSION $PIN OK; go.mod wants go$(go_wanted)"
  say "-- llama.cpp source ($VARIANT) -> $LSRC"
  if [[ $VARIANT == stock ]]; then
    if [[ -d $LSRC ]]; then
      [[ $(gitc $LSRC rev-parse HEAD 2>/dev/null) == $STOCK_COMMIT ]] || die "$LSRC is not at $PIN ($STOCK_COMMIT); move it away yourself"
      say "   already there"
    else
      git clone --depth 1 --branch $PIN https://github.com/ggml-org/llama.cpp $LSRC || die "clone failed"
    fi
    t=$(gitc $LSRC rev-parse HEAD 2>/dev/null)
    [[ $t == $STOCK_COMMIT ]] || die "$LSRC HEAD is ${t:-unknown}, not $STOCK_COMMIT (tag $PIN). Move it away yourself."
    say "   HEAD $t = pinned $PIN commit"
  else
    [[ -f $TARBALL ]] || die "missing $TARBALL (copy it from the mini)"
    sha=$(shasum -a 256 $TARBALL | awk '{print $1}')
    if [[ $TARBALL == $TARBALL_DEFAULT ]]; then
      [[ $sha == $TARBALL_SHA ]] || die "$TARBALL sha256 is $sha, not the pinned $TARBALL_SHA. Copy it from the mini again."
      say "   tarball sha256 matches the pinned value"
    else
      say "   WARNING: TARBALL is not the default; sha256 $sha recorded but not pinned"
    fi
    if [[ -d $LSRC ]]; then
      [[ $(cat $LSRC/.stopgap-source 2>/dev/null) == "$sha" ]] || die "$LSRC exists but was not unpacked from this tarball. Move it away yourself and re-run."
      say "   already unpacked from this tarball (sha256 ${sha[1,16]}...)"
    else
      tmp=$W/.unpack.$$; mkdir -p $tmp; CLEAN+=($tmp)
      tar -xzf $TARBALL -C $tmp || die "unpack failed"
      root=$tmp; [[ -f $root/CMakeLists.txt ]] || root=$(print -l $tmp/*/CMakeLists.txt(N) | head -1); root=${root%/CMakeLists.txt}
      [[ -n $root && -d $root/ggml/src/ggml-metal ]] || die "tarball has no llama.cpp tree at its top"
      mv $root $LSRC && print $sha > $LSRC/.stopgap-source || die "cannot move to $LSRC"
      cleanup
      say "   unpacked (sha256 ${sha[1,16]}...)"
    fi
  fi
  say "   Ollama compat patch (llama/compat/001-llama-cpp-hooks.patch) on this tree: $(compat_state $LSRC)"
  [[ $(compat_state $LSRC) == FAILS ]] && die "the compat patch does not apply to $LSRC"
  return 0
}

# ---------------------------------------------------------------------------------------------------------------
build() {
  local c bdir new log t0 n mk
  c=$(find_cmake) && cmake_ok $c || die "cmake >= 3.24 missing: run get-cmake"
  [[ -x $GODIR/bin/go ]] || die "no Go in $GODIR: run get-go"
  [[ -d $OSRC && -d $LSRC ]] || die "sources missing: run get-src"
  resolve_version || die "cannot tell the installed version; set OLLAMA_TAG"
  [[ $(src_tag) == v$VER ]] || die "ollama-src is $(src_tag), installed is v$VER: re-run get-src (or set OLLAMA_TAG=$(src_tag | sed 's/^v//'))"
  [[ $(<$OSRC/LLAMA_CPP_VERSION) == $PIN ]] || die "ollama-src does not pin $PIN"
  [[ $($GODIR/bin/go version) == "go version go$(go_wanted) darwin/arm64" ]] || die "Go is $($GODIR/bin/go version), go.mod wants go$(go_wanted)"
  need_disk $W 12
  (( $(avail_bytes) >= 4 * 1073741824 )) || die "less than 4 GB memory available; close apps or pause services"
  bdir=$STOP/build; new=$STOP/dist.new; mkdir -p $STOP; log=$STOP/build-$(date +%Y%m%d-%H%M%S).log
  rm -rf $bdir $new
  say "-- compat patch on $LSRC (Ollama's own idempotent applier; the stock app has it too)"
  ( cd $LSRC && export GIT_CEILING_DIRECTORIES=${LSRC:h} && $c -DPATCH_DIR=$OSRC/llama/compat -DPATCH_LABEL=llama/compat -P $OSRC/cmake/apply-git-patches.cmake ) 2>&1 | tee -a $log
  [[ $(compat_state $LSRC) == applied ]] || die "compat patch not applied; see $log"
  # Same settings as scripts/build_darwin.sh for arm64; local.cmake adds for the llama-server sub-build:
  # BUILD_SHARED_LIBS=OFF GGML_BACKEND_DL=OFF GGML_METAL=ON GGML_METAL_EMBED_LIBRARY=ON GGML_NATIVE=OFF GGML_OPENMP=OFF
  # MLX is left out (OLLAMA_MLX_BACKENDS empty): GGUF models only.
  export GOTOOLCHAIN=local GOPATH=$TOOLS/gopath GOMODCACHE=$TOOLS/gopath/pkg/mod GOCACHE=$TOOLS/gocache GOFLAGS=-modcacherw
  export GOOS=darwin GOARCH=arm64 CGO_ENABLED=1
  export CGO_CFLAGS="-O3 -mmacosx-version-min=14.0" CGO_CXXFLAGS="-O3 -mmacosx-version-min=14.0"
  export CGO_LDFLAGS="-lc++ -framework Metal -framework Foundation -framework Accelerate -mmacosx-version-min=14.0"
  export PATH=$GODIR/bin:$PATH
  say "-- configure + build (log: $log)"
  t0=$SECONDS
  $c -S $OSRC -B $bdir -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 \
     -DCMAKE_INSTALL_PREFIX=$new -DOLLAMA_PAYLOAD_INSTALL_PREFIX=$new -DOLLAMA_GO_OUTPUT=$new/ollama \
     -DOLLAMA_VERSION=$VER -DOLLAMA_MLX_BACKENDS= -DOLLAMA_LLAMA_BACKENDS= \
     -DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=$LSRC -DGO_EXECUTABLE=$GODIR/bin/go >> $log 2>&1 \
    || { tail -30 $log; die "configure failed (full log $log)"; }
  $c --build $bdir --target ollama-local --parallel $JOBS >> $log 2>&1 \
    || { grep -nE 'error|Error' $log | tail -20; die "build failed (full log $log; build dir kept: $bdir)"; }
  [[ -x $new/ollama && -x $new/lib/ollama/llama-server ]] || die "build finished but $new/ollama or $new/lib/ollama/llama-server is missing"
  # proof that FETCHCONTENT_SOURCE_DIR_LLAMA_CPP was used: the all20 tree has 3 strings stock b12973 lacks
  mk=$(marker_count $new/lib/ollama/llama-server)
  (( mk >= 0 )) || die "no 'strings' tool (xcode-select --install): cannot check the marker strings; dist.new kept: $new"
  if [[ $VARIANT == all20 ]]; then (( mk == 3 )) || die "llama-server lacks the all20 code ($mk/3 marker strings); dist.new kept for inspection: $new"
  else (( mk == 0 )) || die "stock llama-server contains all20 strings ($mk/3); dist.new kept: $new"; fi
  n=$(otool -L $new/lib/ollama/llama-server | grep -c libggml)
  { print "Ollama v$VER + llama.cpp $PIN ($VARIANT), built $(date '+%Y-%m-%d %H:%M') in $(( SECONDS - t0 )) s"
    print "llama.cpp source: $LSRC $(cat $LSRC/.stopgap-source 2>/dev/null)$([[ $VARIANT == stock ]] && print " HEAD $(gitc $LSRC rev-parse HEAD 2>/dev/null)")"
    print "ollama-src: $OSRC $(src_tag) HEAD $(gitc $OSRC rev-parse HEAD 2>/dev/null)"
    print "all20 marker strings in llama-server: $mk/3 (all20 needs 3, stock 0)"
    print "llama-server libggml dylib links: $n (0 = static, like the app)"
    print "$($GODIR/bin/go version); $($c --version | head -1); $(clang --version | head -1)"
  } > $new/BUILD-INFO.txt
  if [[ -d $STOP/dist ]]; then rm -rf $STOP/dist.prev; mv $STOP/dist $STOP/dist.prev; fi
  mv $new $STOP/dist || die "cannot move $new to $STOP/dist"
  rm -rf $bdir
  say "-- done in $(( SECONDS - t0 )) s; build dir removed"
  cat $STOP/dist/BUILD-INFO.txt
  say "   $STOP/dist: $(ls $STOP/dist $STOP/dist/lib/ollama | tr '\n' ' ')"
  say "   the stopgap 'ollama' finds llama-server next to it in lib/ollama/ (llm/llama_binary.go: <exe dir>/lib/ollama)"
}

# ---------------------------------------------------------------------------------------------------------------
# R1: private model store for the stopgap, $STOP/models. Ollama writes into its store at every start (split-model
# alias dirs, sha256: renames) and when loading split models, so the stopgap never gets the user's store.
# From the user's store it only READS MODEL's manifest and the blob paths. Manifest lookup = Ollama v0.40.21
# (manifest/paths.go resolveManifestPath): first manifests-v2/<host>/<ns>/<name>/<tag> (host registry.ollama.ai is
# written ollama.com, ':' in the host as %3A; the entry is a relative symlink to blobs/sha256-<manifest digest>),
# then the legacy manifests/<host>/<ns>/<name>/<tag> file. v2 wins when both exist (a legacy file left after a
# re-pull can be stale). The private store gets the same layout as the user's:
#   v2:     $STOP/models/blobs/sha256-<mdigest>   COPY of the manifest blob (small; digest re-checked)
#           $STOP/models/manifests-v2/<same path> the same relative symlink to ../../../../blobs/sha256-<mdigest>
#   legacy: $STOP/models/manifests/<same path>    copy of MODEL's manifest file
#   both:   $STOP/models/blobs/sha256-<hex>       symlink (default) or hard link to the user's config/layer blob
# Manifest lists (no layers, only child manifests) are refused.
# Removing $STOP/models removes only links and copies (rm -rf does not follow symlinks; a hard link is a name).
SMODELS=$STOP/models
store_drop() {   # remove our private store (only if it carries our marker)
  [[ -e $SMODELS ]] || return 0
  [[ -f $SMODELS/.stopgap-private-store ]] || die "$SMODELS exists but is not a stopgap private store; move it away yourself"
  rm -rf $SMODELS
}
manifest_info() {   # $1 user store (absolute), $2 model -> kind, rel, manifest digest|-, link target|-, blob hexes
  python3 -I - $1 $2 <<'PY2'
import hashlib, json, os, re, sys
store, model = sys.argv[1], sys.argv[2]
name, tag = model, 'latest'
i = model.rfind(':')
if i > model.rfind('/'): name, tag = model[:i], model[i + 1:]
p = name.split('/')
if len(p) == 1: p = ['registry.ollama.ai', 'library'] + p
elif len(p) == 2: p = ['registry.ollama.ai'] + p
p = p + [tag]
if any(x in ('', '.', '..') or '\\' in x or '%' in x for x in p): sys.exit('bad model name %r' % model)
host = 'ollama.com' if p[0].lower() == 'registry.ollama.ai' else p[0]
v2rel = os.path.join('manifests-v2', host.replace(':', '%3A'), *p[1:])
legrel = os.path.join('manifests', *p)
def find(rel):   # names are case-insensitive in Ollama: use the on-disk spelling (same path in the private store)
    top = os.path.join(store, rel.split(os.sep)[0])
    hits = []
    if os.path.isdir(top):
        for root, dirs, files in os.walk(top):
            for fn in files + dirs:
                r = os.path.relpath(os.path.join(root, fn), store)
                if r.lower() == rel.lower(): hits.append(r)
    if len(hits) > 1:
        if rel in hits: return rel
        sys.exit('more than one manifest matches %s: %s' % (rel, ' '.join(hits)))
    if hits: return hits[0]
    return rel if os.path.lexists(os.path.join(store, rel)) else None
def inside(rel):   # no symlinked directories on the way (the entry itself may be a symlink)
    d = os.path.join(store, os.path.dirname(rel))
    if os.path.realpath(d) != os.path.normpath(d): sys.exit('manifest dir %s is (under) a symlink; refused' % d)
mdig = target = '-'
rel = find(v2rel)
if rel is not None:
    inside(rel); full = os.path.join(store, rel)
    if os.path.islink(full):
        t = os.readlink(full)
        res = os.path.normpath(os.path.join(os.path.dirname(full), t))
        mm = re.fullmatch(re.escape(os.path.join(store, 'blobs')) + r'/sha256-([0-9a-f]{64})', res)
        if not mm: sys.exit('v2 manifest %s points to %s, not to %s/blobs/sha256-<hex>' % (rel, t, store))
        mdig = mm.group(1)
        if os.path.islink(res) or not os.path.isfile(res): sys.exit('manifest blob %s is missing or not a regular file' % res)
        data = open(res, 'rb').read()
        if hashlib.sha256(data).hexdigest() != mdig: sys.exit('manifest blob %s does not match its digest' % res)
        target = os.path.relpath(os.path.join('blobs', 'sha256-' + mdig), os.path.dirname(rel))
        kind = 'v2link'
    elif os.path.isfile(full):
        data = open(full, 'rb').read(); kind = 'v2file'
    else: sys.exit('v2 manifest %s is not a file or symlink' % rel)
else:
    rel = find(legrel)
    if rel is None: sys.exit('no manifest for %s (looked for %s, then %s)' % (model, v2rel, legrel))
    inside(rel); full = os.path.join(store, rel)
    if os.path.islink(full) or not os.path.isfile(full): sys.exit('legacy manifest %s is not a regular file' % rel)
    data = open(full, 'rb').read(); kind = 'legacy'
try: m = json.loads(data)
except ValueError: sys.exit('manifest %s is not JSON' % rel)
mt = str(m.get('mediaType', ''))
if 'manifests' in m or 'manifest.list' in mt or 'image.index' in mt:
    sys.exit('%s is a manifest list (mediaType %r, %d child manifests), not a single model manifest; the stopgap '
             'does not handle manifest lists: use a tag that names one model' % (model, mt, len(m.get('manifests') or [])))
if not m.get('layers'): sys.exit('manifest %s has no layers' % rel)
ds = [m['config']['digest']] if (m.get('config') or {}).get('digest') else []
ds += [x['digest'] for x in m['layers']]
for d in ds:
    if not re.fullmatch(r'sha256[:-][0-9a-f]{64}', d): sys.exit('bad digest %r' % d)
print(kind); print(rel); print(mdig); print(target)
for d in dict.fromkeys(ds): print(d[7:])
PY2
}
make_store() {   # $1 = user store (read only)
  local src=$1 mode=${STORE_LINK:-symlink} kind rel mdig tgt h f n=0 hl=0 sl=0 l
  [[ $mode == symlink || $mode == hard ]] || die "STORE_LINK must be symlink or hard"
  [[ ( -d $src/manifests-v2 || -d $src/manifests ) && -d $src/blobs ]] || die "model store $src has no manifests-v2/ or manifests/, or no blobs/"
  src=${src:A}
  mkdir -p $STOP || die "cannot create $STOP"
  [[ ${SMODELS:A} != $src && ${SMODELS:A} != $src/* && $src != ${SMODELS:A}/* ]] || die "private store $SMODELS overlaps the user store $src"
  l=("${(@f)$(manifest_info $src $MODEL 2>&1)}")
  kind=$l[1] rel=$l[2] mdig=$l[3] tgt=$l[4]
  [[ $kind == (v2link|v2file|legacy) && $#l -ge 5 ]] || die "cannot use MODEL's manifest in $src: ${(j: :)l}"
  case $kind in
    v2link) [[ -L $src/$rel && $mdig =~ '^[0-9a-f]{64}$' && $tgt =~ '^(\.\./)+blobs/sha256-[0-9a-f]{64}$' && $tgt == */sha256-$mdig ]] \
              || die "unexpected v2 manifest entry $src/$rel -> $tgt" ;;
    *) [[ -f $src/$rel && ! -L $src/$rel ]] || die "manifest $src/$rel is not a regular file" ;;
  esac
  if [[ $mode == hard && $(stat -f %d $src/blobs) != $(stat -f %d $STOP) ]]; then
    say "   STORE_LINK=hard but $STOP and $src are on different volumes: using symlinks"; mode=symlink
  fi
  store_drop
  mkdir -p $SMODELS/blobs $SMODELS/${rel:h} && print "private stopgap store; links into $src; safe to delete" > $SMODELS/.stopgap-private-store \
    || die "cannot create $SMODELS"
  CLEAN+=($SMODELS)   # removed by cleanup (end of test, die, Ctrl-C): only links and copies
  if [[ $kind == v2link ]]; then
    cp $src/blobs/sha256-$mdig $SMODELS/blobs/sha256-$mdig || die "cannot copy the manifest blob"
    [[ $(shasum -a 256 $SMODELS/blobs/sha256-$mdig | cut -c1-64) == $mdig ]] || die "manifest blob copy does not match sha256-$mdig"
    ln -s $tgt $SMODELS/$rel || die "cannot create the v2 manifest symlink"
    [[ -f $SMODELS/$rel && ${$(readlink $SMODELS/$rel)} == $tgt ]] || die "v2 manifest symlink in $SMODELS does not resolve"
  else
    cp $src/$rel $SMODELS/$rel || die "cannot copy the manifest"
  fi
  for h in $l[5,-1]; do
    [[ -e $SMODELS/blobs/sha256-$h ]] && continue
    f=$src/blobs/sha256-$h; [[ -f $f ]] || f=$src/blobs/sha256:$h
    [[ -f $f ]] || die "blob sha256-$h of $MODEL is missing in $src/blobs"
    if [[ $mode == hard ]] && ln $f $SMODELS/blobs/sha256-$h 2>/dev/null; then (( hl++ ))
    elif ln -s $f $SMODELS/blobs/sha256-$h; then (( sl++ ))
    else die "cannot link $f into $SMODELS/blobs (neither hard link nor symlink)"; fi
    (( n++ ))
  done
  say "   private store $SMODELS: $kind manifest $rel${${tgt:#-}:+ -> $tgt (manifest blob copied)}, $n blob(s) linked ($hl hard, $sl symlink) from $src"
}

# ---------------------------------------------------------------------------------------------------------------
# Installed server env (OLLAMA_*, GGML_*, LLAMA_*): from ps -E of the listening process, then launchctl getenv.
installed_env() {
  local pid k v t
  typeset -gA IENV; IENV=()
  pid=$(listen_pid $OHOST)
  if [[ -n $pid ]]; then
    for t in ${(z)$(ps -E -ww -o command= -p $pid 2>/dev/null)}; do
      [[ $t =~ '^(OLLAMA|GGML|LLAMA)_[A-Z0-9_]+=' ]] && IENV[${t%%=*}]=${t#*=}
    done
  fi
  for k in OLLAMA_CONTEXT_LENGTH OLLAMA_FLASH_ATTENTION OLLAMA_KV_CACHE_TYPE OLLAMA_NUM_PARALLEL OLLAMA_MAX_LOADED_MODELS \
           OLLAMA_KEEP_ALIVE OLLAMA_MODELS OLLAMA_GPU_OVERHEAD OLLAMA_LOAD_TIMEOUT OLLAMA_ORIGINS OLLAMA_NO_CLOUD OLLAMA_DEBUG \
           OLLAMA_SCHED_SPREAD OLLAMA_MAX_QUEUE OLLAMA_LLM_LIBRARY; do
    [[ -n ${IENV[$k]} ]] && continue
    v=$(launchctl getenv $k 2>/dev/null); [[ -n $v ]] && IENV[$k]=$v
  done
}

test_ab() {
  local out drv size pid ok i r lab think label models ilog line k doc
  [[ -x $STOP/dist/ollama && -x $STOP/dist/lib/ollama/llama-server ]] || die "no stopgap build in $STOP/dist: run build"
  markers_ok $STOP/dist/lib/ollama/llama-server || die "$STOP/dist/lib/ollama/llama-server has $(marker_count $STOP/dist/lib/ollama/llama-server)/3 all20 marker strings; not a $VARIANT build. Re-run build."
  out=$W/results/ollama-stopgap-$VARIANT-$(date +%Y%m%d-%H%M%S); mkdir -p $out; drv=$out/drive.py
  exec > >(tee -a $out/RESULT.txt) 2>&1
  say "== stopgap A/B: installed Ollama ($OHOST) vs stopgap $VARIANT ($SHOST), $MODEL, ctx $CTX, $NPRED tokens, $ROUNDS round(s)"
  cat $STOP/dist/BUILD-INFO.txt
  # --- refusals
  for k in $AGENTS; do agent_loaded $k && die "$k is loaded: stop it first (launchctl bootout gui/$(id -u)/$k)"; done
  r=$(server_version $OHOST); [[ -n $r ]] || die "installed server not answering on $OHOST (start the Ollama app)"
  say "   installed server: $r; stopgap: $(head -1 $STOP/dist/BUILD-INFO.txt)"
  if [[ $(head -1 $STOP/dist/BUILD-INFO.txt) != "Ollama v$r "* ]]; then
    [[ -n $ALLOW_VERSION_MISMATCH ]] || die "installed is $r but the stopgap was built from another version (ALLOW_VERSION_MISMATCH=1 to go on)"
    say "   WARNING: version mismatch allowed; text identity is then not a clean test of our changes"
  fi
  curl -fsS --max-time 5 http://$OHOST/api/ps > $out/ps-before.json || die "cannot read /api/ps"
  python3 -I -c 'import json,sys; sys.exit(1 if json.load(open(sys.argv[1]))["models"] else 0)' $out/ps-before.json \
    || die "the installed Ollama has models loaded ($($OCLI ps 2>/dev/null | awk 'NR>1 {print $1}' | tr '\n' ' ')); unload them first (ollama stop MODEL)"
  port_free $SHOST || die "port ${SHOST##*:} is in use (or something answers on $SHOST); set SHOST=127.0.0.1:<free port>"
  curl -fsS --max-time 5 http://$OHOST/api/tags > $out/tags.json || die "cannot read /api/tags"
  size=$(python3 -I -c 'import json,sys
for m in json.load(open(sys.argv[1]))["models"]:
    if m["name"] in (sys.argv[2], sys.argv[2] + ":latest"): print(m["size"]); break' $out/tags.json $MODEL)
  [[ -n $size ]] || die "$MODEL is not in the installed Ollama ('ollama list')"
  installed_env
  models=${IENV[OLLAMA_MODELS]:-$HOME/.ollama/models}
  say "   model $(gb $size) GB; installed model store $models (read only)"
  make_store $models
  ENVW=()
  for k in ${(ok)IENV}; do
    [[ $k == OLLAMA_HOST || $k == OLLAMA_MODELS ]] && continue
    if [[ $IENV[$k] == *$HOME/.ollama* || $IENV[$k] == *'~/.ollama'* || $IENV[$k] == *${models:A}* ]]; then
      say "   NOT passed on: $k=$IENV[$k] (points into ~/.ollama or the user's model store; the stopgap must not use them)"; continue
    fi
    ENVW+=("$k=$IENV[$k]")
  done
  say "   installed server env passed on to the stopgap: ${ENVW:-none seen (ps -E and launchctl getenv showed no OLLAMA_/GGML_/LLAMA_ vars)}"
  doc=$W/wikitext-2-raw/wiki.test.raw; [[ -f $doc ]] || { say "   no $doc: long request skipped"; doc=-; }
  mem_ok() {
    local a=$(avail_bytes) need=$(( size + MARGIN_GB * 1073741824 ))
    say "   memory before $1: available $(gb $a) GB, needed $(gb $need) GB"
    (( a >= need ))
  }
  write_driver $drv
  caffeinate -i -w $$ &
  STOP_PID=
  stop_server() {   # kill only the stopgap server and llama-servers started from $STOP/dist
    [[ -n $STOP_PID ]] && kill -0 $STOP_PID 2>/dev/null && {
      kill $STOP_PID; for i in {1..30}; do kill -0 $STOP_PID 2>/dev/null || break; sleep 1; done
      kill -0 $STOP_PID 2>/dev/null && kill -9 $STOP_PID; }
    STOP_PID=
    local pl=($(ps axo pid=,command= | awk -v d="$STOP/dist/" 'index($0, d "ollama serve") || index($0, d "lib/ollama/llama-server") {print $1}')) q live
    (( $#pl )) || return 0
    kill $pl 2>/dev/null
    for i in {1..30}; do   # wait for the runners to exit (frees their memory before the next round)
      live=0; for q in $pl; do kill -0 $q 2>/dev/null && live=1; done; (( live )) || break; sleep 1; done
    for q in $pl; do kill -0 $q 2>/dev/null && kill -9 $q 2>/dev/null; done
    return 0
  }
  think=auto
  for (( r = 1; r <= ROUNDS; r++ )); do
    # --- installed
    mem_ok "installed r$r" || die "not enough memory"
    say "-- round $r: installed Ollama"
    ILOADED=1
    python3 -I $drv chat $out $OHOST installed-r$r $MODEL $NPRED $doc $CTX $think Ollama.app/Contents/Resources/llama-server || die "driver failed"
    think=$(<$out/think.txt)
    curl -fsS --max-time 30 http://$OHOST/api/generate -d "{\"model\":\"$MODEL\",\"keep_alive\":0}" > /dev/null 2>&1
    ok=0; for i in {1..60}; do
      curl -fsS --max-time 5 http://$OHOST/api/ps 2>/dev/null | python3 -I -c 'import json,sys; sys.exit(1 if json.load(sys.stdin)["models"] else 0)' && { ok=1; break; }
      sleep 1; done
    (( ok )) || die "installed Ollama still holds the model after 60 s; stopping so two copies are never loaded"
    ILOADED=0
    sleep 3
    # --- stopgap
    mem_ok "stopgap r$r" || die "not enough memory"
    say "-- round $r: stopgap $VARIANT (HOME=$STOP/home, OLLAMA_MODELS=$SMODELS: ~/.ollama is not touched; OLLAMA_NOPRUNE=1)"
    port_free $SHOST || die "port ${SHOST##*:} is in use (or something answers on $SHOST)"
    mkdir -p $STOP/home
    label=stopgap-r$r
    env -i HOME=$STOP/home USER=$USER LOGNAME=$USER PATH=/usr/bin:/bin:/usr/sbin:/sbin TMPDIR=${TMPDIR:-/tmp} \
        $ENVW OLLAMA_HOST=$SHOST OLLAMA_MODELS=$SMODELS OLLAMA_NOPRUNE=1 \
        $STOP/dist/ollama serve > $out/stopgap-server-r$r.log 2>&1 &
    STOP_PID=$!
    ok=0; for i in {1..60}; do [[ -n $(server_version $SHOST) ]] && { ok=1; break; }; kill -0 $STOP_PID 2>/dev/null || break; sleep 1; done
    (( ok )) || { tail -20 $out/stopgap-server-r$r.log; die "stopgap server did not come up"; }
    pid=$(listen_pid $SHOST)
    [[ $pid == $STOP_PID ]] || die "$SHOST is held by pid ${pid:-unknown (another user?)}, not by the stopgap (pid $STOP_PID)"
    say "   stopgap pid $STOP_PID listens on $SHOST"
    python3 -I $drv chat $out $SHOST $label $MODEL $NPRED $doc $CTX $think $STOP/dist/lib/ollama/llama-server || say "   driver failed"
    curl -fsS --max-time 30 http://$SHOST/api/generate -d "{\"model\":\"$MODEL\",\"keep_alive\":0}" > /dev/null 2>&1
    stop_server
    sleep 3
  done
  # --- server config, as each server logged it at start
  ilog=${OLOG:-$HOME/.ollama/logs/server.log}   # read only
  line=$(grep 'msg="server config"' $ilog 2>/dev/null | tail -1); print -r -- "$line" > $out/config-installed.txt
  grep 'msg="server config"' $out/stopgap-server-r1.log 2>/dev/null | tail -1 > $out/config-stopgap.txt
  python3 -I $drv report $out $ROUNDS
  cleanup
  say ""; say "saved in $out (RESULT.txt, resp-*.json, stopgap-server-r*.log); private store $SMODELS removed"
}

write_driver() {
cat > $1 <<'PY'
import json, re, subprocess, sys, urllib.request, urllib.error
mode, out = sys.argv[1], sys.argv[2]
def post(url, body, timeout=7200):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    try:
        return json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as e:
        raise RuntimeError('HTTP %d: %s' % (e.code, e.read().decode(errors='replace')[:400]))
# Ollama's sampler defaults, sent explicitly (same as studio/ollama_compare.sh)
SAMPLER = {'top_k': 40, 'top_p': 0.9, 'min_p': 0.0, 'repeat_penalty': 1.0, 'repeat_last_n': 64, 'typical_p': 1.0}
code = "def parse_config(path):\n    cfg = {}\n    with open(path) as f:\n        for line in f:\n            line = line.strip()\n            if not line or line.startswith('#'):\n                continue\n            key, _, value = line.partition('=')\n            cfg[key.strip()] = value.strip()\n    return cfg\n"
prompts = [
  ('write-code', "Write a Python class LRUCache with get and put methods, O(1) each, with type hints and a short docstring per method. Then write five pytest tests for it. Reply with code only."),
  ('edit-code',  "Here is a function:\n\n" + code + "\nRewrite it so that values in double quotes keep their inner spaces, lines without '=' raise ValueError with the line number, and keys are lower-cased. Return the full updated function, then the same function again with logging added."),
  ('prose',      "Explain in about 300 words how a hash table handles collisions, comparing chaining and open addressing."),
]
def reqs(doc):
    if doc == '-': return prompts
    text = open(doc, encoding='utf-8', errors='replace').read()[:64000]
    return prompts + [('long-prose', text + "\n\n---\nThe text above is background only. Now do this task:\n\n" + prompts[2][1])]
NAMES = [n for n, _ in prompts] + ['long-prose']

if mode == 'chat':
    host, label, model, npred, doc, ctx, think, expect = sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), sys.argv[7], int(sys.argv[8]), sys.argv[9], sys.argv[10]
    base = 'http://' + host; rq = reqs(doc); runner = None; ps = None
    for i, (rn, p) in enumerate(rq):
        opts = {'temperature': 0, 'seed': 1, 'num_predict': npred, 'num_ctx': ctx}; opts.update(SAMPLER)
        body = {'model': model, 'messages': [{'role': 'user', 'content': p}], 'stream': False, 'options': opts}
        if think in ('auto', 'false'): body['think'] = False
        if i == len(rq) - 1: body['keep_alive'] = 0
        try:
            try:
                r = post(base + '/api/chat', body)
            except RuntimeError as e:
                if think == 'auto' and 'think' in str(e).lower():
                    body.pop('think'); think = 'none'; r = post(base + '/api/chat', body)
                else: raise
        except Exception as e:
            print('%-14s %-11s FAILED (%s)' % (label, rn, e), flush=True); continue
        if think == 'auto': think = 'false'
        json.dump(r, open('%s/resp-%s-%s.json' % (out, label, rn), 'w'))
        if runner is None:   # the llama-server this server started (matched by its path)
            pl = subprocess.run(['ps', 'axo', 'pid=,command='], capture_output=True, text=True).stdout.splitlines()
            m = [l.strip() for l in pl if 'llama-server' in l and expect in l and '--model' in l]
            runner = m[0] if m else ''
            try: ps = json.load(urllib.request.urlopen(base + '/api/ps', timeout=5))
            except Exception: ps = None
        ec, ed, pe, pd = r.get('eval_count', 0), r.get('eval_duration', 0), r.get('prompt_eval_count', 0), r.get('prompt_eval_duration', 0)
        print('%-14s %-11s read %6d tok %8.1f t/s  generate %4d tok %7.2f t/s  load %.1f s' % (
            label, rn, pe, pe / (pd / 1e9) if pd else float('nan'), ec, ec / (ed / 1e9) if ed else float('nan'),
            r.get('load_duration', 0) / 1e9), flush=True)
    open(out + '/think.txt', 'w').write(think if think != 'auto' else 'auto')
    json.dump({'runner': runner, 'ps': ps, 'think': think}, open('%s/info-%s.json' % (out, label), 'w'), indent=1)
    print('%-14s runner: %s' % (label, re.sub(r'/Users/[^/ ]+', '~', runner) if runner else 'NOT SEEN (expected a llama-server path containing %r)' % expect), flush=True)

elif mode == 'report':
    rounds = int(sys.argv[3])
    def load(lab, n):
        try: r = json.load(open('%s/resp-%s-%s.json' % (out, lab, n)))
        except Exception: return None
        m = r.get('message', {})
        ec, ed, pe, pd = r.get('eval_count', 0), r.get('eval_duration', 0), r.get('prompt_eval_count', 0), r.get('prompt_eval_duration', 0)
        return dict(rd=pe / (pd / 1e9) if pd else float('nan'), gen=ec / (ed / 1e9) if ed else float('nan'), pn=pe, gn=ec,
                    text=(m.get('thinking') or '') + '\x00' + (m.get('content') or ''))
    print('\n%-14s %-11s %10s %13s %9s %8s' % ('setup', 'request', 'read t/s', 'generate t/s', 'read tok', 'gen tok'))
    for r in range(1, rounds + 1):
        for lab in ('installed-r%d' % r, 'stopgap-r%d' % r):
            for n in NAMES:
                d = load(lab, n)
                if d: print('%-14s %-11s %10.1f %13.2f %9d %8d' % (lab, n, d['rd'], d['gen'], d['pn'], d['gn']))
    print('\nstopgap / installed, generate and read speed (per round):')
    for r in range(1, rounds + 1):
        for n in NAMES:
            a, b = load('installed-r%d' % r, n), load('stopgap-r%d' % r, n)
            if a and b: print('  r%d %-11s generate x%.3f  read x%.3f' % (r, n, b['gen'] / a['gen'], b['rd'] / a['rd']))
    print('\nSame text, stopgap vs installed (both llama.cpp b12973; our changes must keep output identical):')
    bad = cmp = 0
    for r in range(1, rounds + 1):
        for n in NAMES:
            a, b = load('installed-r%d' % r, n), load('stopgap-r%d' % r, n)
            if a is None or b is None: continue
            cmp += 1; same = a['text'] == b['text']; bad += not same
            print('  r%d %-11s %s' % (r, n, 'yes' if same else 'NO'))
    if rounds > 1:
        print('Run-to-run (installed r1 vs later rounds, information):')
        for r in range(2, rounds + 1):
            for n in NAMES:
                a, b = load('installed-r1', n), load('installed-r%d' % r, n)
                if a and b: print('  r%d %-11s %s' % (r, n, 'same' if a['text'] == b['text'] else 'different'))
    def runner(lab):
        try: return json.load(open('%s/info-%s.json' % (out, lab)))['runner'] or ''
        except Exception: return ''
    unseen = [r for r in range(1, rounds + 1) if not runner('stopgap-r%d' % r)]
    if cmp and unseen:
        print('  => NOT VALID: the stopgap llama-server was NOT SEEN in round(s) %s, so the text may come from another '
              'llama-server. %d of %d differ; identity is NOT shown.' % (','.join(map(str, unseen)), bad, cmp))
    else:
        print('  => %s' % ('nothing compared' if cmp == 0 else 'ALL IDENTICAL (%d of %d)' % (cmp, cmp) if bad == 0 else
              'DIFFERENCES: %d of %d. Next: VARIANT=stock get-src + build + test, to see if the build itself (not our changes) differs' % (bad, cmp)))
    # llama-server launch flags as Ollama chose them, minus binary path and port
    def flags(lab):
        try: line = json.load(open('%s/info-%s.json' % (out, lab)))['runner']
        except Exception: return None
        t = line.split()
        if not t: return None
        i = next((k for k, x in enumerate(t) if 'llama-server' in x), 0)
        t = t[i + 1:]
        # port differs; blob paths differ only in the store dir (stopgap uses its private store): keep the blob name
        return ' '.join('PORT' if k > 0 and t[k - 1] == '--port' else
                        'STORE/blobs/' + x.rsplit('/', 1)[1] if '/blobs/sha256' in x else x for k, x in enumerate(t))
    fi, fs = flags('installed-r1'), flags('stopgap-r1')
    print('\nllama-server launch flags (installed r1): %s' % fi)
    print('llama-server launch flags (stopgap r1):   %s' % fs)
    print('  => %s' % ('IDENTICAL' if fi and fi == fs else 'cannot tell (runner not seen)' if not fi or not fs else 'DIFFERENT: settings are not like for like'))
    def cfg(f):
        try: s = open(out + '/' + f).read()
        except Exception: return {}
        m = re.search(r'env="?map\[(.*?)\]"?\s*$', s.strip())
        if not m: return {}
        parts = re.split(r' (?=[A-Z][A-Z0-9_]+:)', m.group(1))
        return dict(p.split(':', 1) for p in parts if ':' in p)
    ci, cs = cfg('config-installed.txt'), cfg('config-stopgap.txt')
    skip = {'OLLAMA_HOST', 'OLLAMA_NOPRUNE', 'OLLAMA_MODELS'}
    if ci and cs:
        diff = [k for k in sorted(set(ci) | set(cs)) if k not in skip and ci.get(k) != cs.get(k)]
        print('server config (from each server log, OLLAMA_HOST/NOPRUNE/MODELS ignored): %s' % ('same' if not diff else 'DIFFERENT: ' + '; '.join('%s installed=%r stopgap=%r' % (k, ci.get(k), cs.get(k)) for k in diff)))
    else:
        print('server config: cannot compare (installed log ~/.ollama/logs/server.log %s)' % ('found' if ci else 'has no "server config" line'))
PY
}

# ---------------------------------------------------------------------------------------------------------------
switch_instructions() {
  local envs="" k
  installed_env
  for k in ${(ok)IENV}; do [[ $k == OLLAMA_HOST ]] || envs+="$k=${(q)IENV[$k]} "; done
  cat <<EOF
== How to run the stopgap instead of the Ollama app (nothing here was executed)
Only after 'test' showed ALL IDENTICAL text and launch flags IDENTICAL.
The stopgap = $STOP/dist/ollama (+ lib/ollama/llama-server). GGUF models only (no MLX engine built).
Installed server env seen now: ${envs:-none}

1. Stop the app's server: menu bar Ollama icon > Quit Ollama   (or: osascript -e 'quit app "Ollama"')
   Check the port is free:   lsof -nP -iTCP:11434 -sTCP:LISTEN     (must print nothing)
2. Start the stopgap on the normal port, with the same settings (real HOME, so pull/sign-in keep working):
   cd ~ && ${envs}OLLAMA_HOST=127.0.0.1:11434 nohup $STOP/dist/ollama serve >> $STOP/serve.log 2>&1 &
3. Check:   curl -s http://127.0.0.1:11434/api/version
            ps axo pid,command | grep -F "$STOP/dist" | grep -v grep
4. Restart the programs you stopped before the test.
   (local clients talk to 127.0.0.1:11434 through the app's CLI; same version, so they work unchanged)

Notes:
- It lasts until logout/reboot. At the next login the Ollama app starts again and takes port 11434 (the stopgap
  is then simply not running). That is also the automatic rollback.
- The app may auto-update. If it updates to a release that pins a newer llama.cpp than $PIN, go back to the app.
- Models that need the MLX engine (safetensors) will fail on the stopgap. Check with: $OCLI list ; $OCLI show <name>

Rollback (any time):
1. kill \$(ps axo pid=,command= | grep -F "$STOP/dist/ollama serve" | grep -v grep | awk '{print \$1}')
2. open "$APP"
3. curl -s http://127.0.0.1:11434/api/version     (shows the app version; ps shows Ollama.app/Contents/Resources/ollama)
EOF
}

clean() {   # only our own caches; the build output and sources stay
  say "Go caches: $(du -sh $TOOLS/gocache $TOOLS/gopath 2>/dev/null | tr '\n' ' ')"
  [[ -n $YES ]] || { say "re-run with YES=1 to delete $TOOLS/gocache and $TOOLS/gopath (re-downloaded by the next build)"; return 0; }
  rm -rf $TOOLS/gocache $TOOLS/gopath && say "deleted"
}

case $1 in
  check) check ;;
  get-go) get_go ;;
  get-cmake) get_cmake ;;
  get-src) get_src ;;
  build) build ;;
  test) test_ab ;;
  switch-instructions) switch_instructions ;;
  clean) clean ;;
  *) print "usage: zsh studio/ollama_stopgap.sh check|get-go|get-src|get-cmake|build|test|switch-instructions|clean"; exit 2 ;;
esac
