#!/bin/zsh
# Step 3: download the model (37.3 GB) and the optional MTP draft head (2.0 GB) from Hugging Face into models/,
# then check each file's size and sha256 against the values in common.sh.
#   zsh scripts/3-get-models.sh            shows what it would download and stops (nothing is downloaded)
#   YES=1 zsh scripts/3-get-models.sh      downloads (resumes a partial file; skips finished, verified files)
#   NO_HEAD=1 ...                          skip the head (then the tests run without the head)
#   USE_EXISTING=/path/file.gguf ...       use a copy you already have instead of downloading the model:
#                                          it is linked into models/ only if its size and sha256 match
# Network: huggingface.co (and its file CDN) only. Writes only inside models/.
source ${0:A:h}/common.sh
mkdir -p $MODELS

FILES=("$MAIN_REPO|$MAIN_FILE|$MAIN_SIZE|$MAIN_SHA")
[[ -z $NO_HEAD ]] && FILES+=("$HEAD_REPO|$HEAD_FILE|$HEAD_SIZE|$HEAD_SHA")

verify() {   # $1 path, $2 size, $3 sha256 -> 0 if both match
  [[ -f $1 ]] || return 1
  [[ $(stat -Lf %z $1) == $2 ]] || return 1
  say "  checking sha256 of ${1:t} (a minute or two for large files) ..."
  [[ $(shasum -a 256 $1 | awk '{print $1}') == $3 ]]
}

if [[ -n $USE_EXISTING ]]; then
  [[ -f $USE_EXISTING ]] || die "USE_EXISTING: no such file"
  verify $USE_EXISTING $MAIN_SIZE $MAIN_SHA || die "USE_EXISTING file is not the tested $MAIN_FILE (size or sha256 differs)"
  ln -sf ${USE_EXISTING:A} $MODELS/$MAIN_FILE && say "  linked the verified file as models/$MAIN_FILE"
  keep=(); for e in $FILES; do [[ ${${(s:|:)e}[2]} == $MAIN_FILE ]] || keep+=($e); done; FILES=($keep)
fi

total=0
say "== files"
for e in $FILES; do
  parts=(${(s:|:)e})
  if [[ -f $MODELS/${parts[2]} && $(stat -Lf %z $MODELS/${parts[2]}) == ${parts[3]} ]]; then
    say "  ${parts[2]}  already here at full size (its sha256 is checked before use)"
  else
    have=$( [[ -f $MODELS/${parts[2]} ]] && stat -Lf %z $MODELS/${parts[2]} || print 0 )
    total=$(( total + parts[3] - have ))
    say "  ${parts[2]}  $(( parts[3] / 1000000 )) MB  from https://huggingface.co/${parts[1]}"
  fi
done
free=$(( $(df -k $MODELS | awk 'NR==2 {print $4}') * 1024 ))
say "  still to fetch: $(( total / 1000000000 )) GB; free space here $(( free / 1000000000 )) GB"
say "  (Hugging Face serves the files through its download hosts, e.g. cas-bridge.xethub.hf.co or cdn-lfs.hf.co)"
(( free > total + 10000000000 )) || die "not enough free space (need the files plus 10 GB)"
[[ $YES == 1 ]] || { say ""; say "NOTHING DOWNLOADED. Run again with YES=1 to download."; exit 0; }

for e in $FILES; do
  parts=(${(s:|:)e}); repo=$parts[1]; f=$parts[2]; size=$parts[3]; sha=$parts[4]
  out=$MODELS/$f
  if verify $out $size $sha; then say "  have $f (verified)"; continue; fi
  [[ -f $out && $(stat -Lf %z $out) -ge $size ]] && die "models/$f is complete in size but its sha256 is wrong: delete models/$f and run again"
  say "== downloading $f ($(date +%H:%M)); interrupting is fine, running again resumes"
  curl -fL --proto '=https' -C - --retry 5 --retry-delay 10 -o $out "https://huggingface.co/$repo/resolve/main/$f" \
    || die "download of $f stopped; run the script again to resume"
  verify $out $size $sha || die "$f does not match the expected size/sha256; delete models/$f and run again"
  say "  done: $f (verified)"
done
say ""
say "RESULT: models ready and verified. Next: zsh scripts/4-test.sh"
