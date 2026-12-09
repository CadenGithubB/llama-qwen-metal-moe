#!/bin/zsh
# Step 1: get llama.cpp tag b12973 from GitHub twice: once unmodified (src/stock) and once with the patches applied
# (src/modified). Network: github.com only, about 300 MB. Writes only inside src/. Safe to run again: existing
# trees are checked and kept.
source ${0:A:h}/common.sh
need git || die "git missing (run 0-check.sh)"
mkdir -p $SRC

fetch() {   # $1 = destination folder
  if [[ -d $1/.git ]]; then say "  $1 already exists, checking it"
  else
    say "  cloning $UPSTREAM_URL tag $UPSTREAM_TAG into $1 ..."
    git -c advice.detachedHead=false clone --quiet --depth 1 --branch $UPSTREAM_TAG $UPSTREAM_URL $1 || die "clone failed"
  fi
  local head=$(git -C $1 rev-parse HEAD)
  [[ $head == $UPSTREAM_COMMIT ]] || die "$1 is at $head, expected $UPSTREAM_COMMIT (tag $UPSTREAM_TAG)"
  say "  $1 is at $UPSTREAM_COMMIT (tag $UPSTREAM_TAG): OK"
}

say "== stock"
fetch $STOCK
[[ -z $(git -C $STOCK status --porcelain --untracked-files=no) ]] || die "$STOCK has local changes; delete the folder and run again"

say "== modified"
fetch $MOD
if [[ -f $MOD/.patches-applying ]]; then
  die "an earlier run stopped halfway through the patches; delete src/modified and run again"
elif [[ -f $MOD/.patches-applied ]]; then
  cmp -s $MOD/.patches-applied $ROOT/patches/SERIES || die "src/modified has a different patch list; delete it and run again"
  say "  patches were applied earlier ($(wc -l < $MOD/.patches-applied | tr -d ' ') files)"
else
  [[ -z $(git -C $MOD status --porcelain --untracked-files=no) ]] || die "$MOD has local changes; delete the folder and run again"
  (cd $ROOT/patches && shasum -a 256 -c SHA256SUMS > /dev/null) || die "patches/ does not match patches/SHA256SUMS"
  rm -f $MOD/.patches-applying
  for p in ${(f)"$(cat $ROOT/patches/SERIES)"}; do
    git -C $MOD apply --check $ROOT/patches/$p || die "patch $p does not apply; delete src/modified and run again"
    git -C $MOD apply $ROOT/patches/$p || die "patch $p failed; delete src/modified and run again"
    print -r -- $p >> $MOD/.patches-applying
  done
  mv $MOD/.patches-applying $MOD/.patches-applied   # only written when every patch applied
  say "  applied $(wc -l < $MOD/.patches-applied | tr -d ' ') patches"
fi
say "  files changed against stock: $(git -C $MOD diff --stat | tail -1)"
say ""
say "RESULT: source ready. Next: zsh scripts/2-build.sh"
