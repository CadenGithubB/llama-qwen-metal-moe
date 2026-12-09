#!/bin/zsh
# Step 2: build llama-server and llama-cli from both trees with exactly the same settings (Metal on, static,
# no network features). No network. Writes only src/stock/build and src/modified/build. About 5-15 minutes.
source ${0:A:h}/common.sh
need cmake || die "cmake missing (run 0-check.sh)"
[[ -d $STOCK/.git && -f $MOD/.patches-applied ]] || die "run 1-get-source.sh first"
cmp -s $MOD/.patches-applied $ROOT/patches/SERIES || die "src/modified does not have exactly the patches in patches/SERIES; delete src/modified and run 1-get-source.sh again"

GEN=(); need ninja && GEN=(-G Ninja)
# LLAMA_USE_PREBUILT_UI=OFF: llama.cpp would otherwise download its web chat page from Hugging Face while building.
# Not needed here (the test servers run with --no-webui), and it keeps this step fully offline.
FLAGS=(-DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
       -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
       -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF)
JOBS=$(( $(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.ncpu) ))

for t in $STOCK $MOD; do
  say "== building ${t:t} ($(date +%H:%M))"
  cmake -S $t -B $t/build $GEN $FLAGS > $t/build-configure.log 2>&1 || { tail -20 $t/build-configure.log; die "configure failed for ${t:t} (log: $t/build-configure.log)"; }
  cmake --build $t/build -j $JOBS --target llama-server llama-cli > $t/build.log 2>&1 || { tail -20 $t/build.log; die "build failed for ${t:t} (log: $t/build.log)"; }
  [[ -x $t/build/bin/llama-server ]] || die "no llama-server after building ${t:t}"
  say "  ok: $t/build/bin/llama-server"
done

# the modified build must contain the change switches; the stock build must not
n=$(strings $MOD/build/bin/llama-server | grep -c -E 'GGML_METAL_KPOOL_MEAN_OFF|GGML_METAL_SSM_REPLAY_OFF|GGML_METAL_TOP_K_TWO_OFF')
m=$(strings $STOCK/build/bin/llama-server | grep -c -E 'GGML_METAL_KPOOL_MEAN_OFF|GGML_METAL_SSM_REPLAY_OFF|GGML_METAL_TOP_K_TWO_OFF')
(( n >= 3 && m == 0 )) || die "build check failed (modified markers $n, stock markers $m)"
say "  check: modified build has the changes, stock build has none: OK"
say ""
say "RESULT: both builds ready. Next: zsh scripts/3-get-models.sh   (asks before downloading 39 GB)"
