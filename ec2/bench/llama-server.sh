#!/bin/bash
# ec2/bench/llama-server.sh - user-data: Ubuntu 24.04 + llama.cpp's llama-server on
# port 7777 (the unikernel's security group), Qwen3-0.6B Q8_0, continuous batching.
# For ec2/httpbench.py: the Linux side of slots= throughput. Progress on the console
# as "LLAMA| ..." lines; "LLAMA| ready" when the server answers.
LLAMA_TAG="${LLAMA_TAG:-b12819}"
PARALLEL="${PARALLEL:-16}"
CTX="${CTX:-16384}"                    # shared by the PARALLEL slots
GGUF_URL="https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf"
W=/opt/llama
say() { echo "LLAMA| $*" > /dev/ttyS0; echo "LLAMA| $*"; }
mkdir -p $W && cd $W
say "apt"
apt-get update -q && apt-get install -yq build-essential cmake git curl ca-certificates >/dev/null
say "build $LLAMA_TAG"
git clone -q --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp src
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF >/dev/null && cmake --build build -j"$(nproc)" --target llama-server >/dev/null \
    || { say "build failed"; exit 1; }
say "gguf"
curl -sL -o model.gguf "$GGUF_URL" || { say "download failed"; exit 1; }
say "start parallel=$PARALLEL ctx=$CTX threads=$(nproc)"
nohup build/bin/llama-server -m model.gguf --host 0.0.0.0 --port 7777 -t "$(nproc)" \
    --parallel "$PARALLEL" -c "$CTX" --cont-batching --jinja --no-webui > server.log 2>&1 &
for i in $(seq 120); do curl -sf localhost:7777/health >/dev/null && { say "ready"; break; }; sleep 1; done
