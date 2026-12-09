#!/bin/zsh
# Optional: prove that src/modified (tag b12973 + patches/) is exactly the code in the published repository.
#   zsh scripts/6-compare-with-repo.sh /path/to/a/clone/of/llama-qwen-metal-moe
# Compares git tree hashes: identical hashes mean every file is byte-for-byte the same. Read-only for this
# folder (it uses a temporary git index file, which it deletes; build folders and logs are ignored by
# llama.cpp's own .gitignore); no network (clone the repository yourself first).
source ${0:A:h}/common.sh
REPO=${1:A}
CODE_COMMIT=c612384f5   # the last code commit in the repository (b12973 + 18 changes + 5 test commits)
[[ -d $REPO/.git ]] || die "usage: zsh scripts/6-compare-with-repo.sh /path/to/clone   (git clone the repository first)"
[[ -f $MOD/.patches-applied ]] || die "run 1-get-source.sh first"
want=$(git -C $REPO rev-parse "$CODE_COMMIT^{tree}" 2>/dev/null) || die "commit $CODE_COMMIT not found in $REPO"
idx=$(mktemp -u $ROOT/results/.tmpindex.XXXXXX); mkdir -p $ROOT/results
GIT_INDEX_FILE=$idx git -C $MOD read-tree HEAD && GIT_INDEX_FILE=$idx git -C $MOD add -A -- . ':!.patches-applied' \
  && have=$(GIT_INDEX_FILE=$idx git -C $MOD write-tree)
rm -f $idx
say "  repository commit $CODE_COMMIT tree: $want"
say "  src/modified tree:                   $have"
[[ -n $have && $have == $want ]] && say "RESULT: IDENTICAL: the patched source is exactly the repository's code." \
  || { say "RESULT: DIFFERENT: the patched source does not match the repository's code. Please report this."; exit 1; }
