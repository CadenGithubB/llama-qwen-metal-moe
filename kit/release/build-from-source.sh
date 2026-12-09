#!/bin/zsh
# Build llama-server and llama-cli from this checkout with the Metal backend.
# Needs: Xcode command line tools and cmake. Nothing is downloaded.
#   zsh kit/release/build-from-source.sh        result: build/bin/llama-server and build/bin/llama-cli
set -e
ROOT=${0:A:h:h:h}
cd $ROOT
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_SERVER=ON \
      -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
cmake --build build -j --target llama-server llama-cli
print "\nbuilt: $ROOT/build/bin/llama-server and llama-cli"
