#!/bin/bash
# ============================================================================
# ec2/bench/linux-bench.sh — "normal" Linux baseline for the unikernel
#
# Runs as EC2 user-data on Ubuntu 24.04 (also runnable locally, see below):
#   1. apt: build tools + nasm
#   2. weights: the exact model.asmbin the unikernel booted, read from a second
#      EBS volume restored from the unikernel snapshot (FAT label ASMLLM)
#   3. builds llm.asm Phase 1 (same assembly compute code, as a Linux ELF)
#   4. builds llama.cpp (pinned tag, -DGGML_NATIVE=ON) + downloads GGUF Q8_0
#   5. benchmarks both with the same prompt / thread count, RUNS times
# Results go to the kernel log (/dev/kmsg -> console=ttyS0) as "BENCH|..." lines,
# read via get-console-output, ending with BENCH_DONE. Writing to /dev/ttyS0
# directly does not work: getty hangs the tty up and writers get EIO. Builds are kept in $WORK, so an AMI made from this
# instance can rerun the benchmark without rebuilding (steps 1, 3, 4 skipped).
#
# Local test:
#   SKIP_APT=1 OUT=/tmp/bench.out WORK=/tmp/bench ASMBIN=models/qwen3-0.6b-q8_0.asmbin \
#     RUNS=2 THREADS=2 bash ec2/bench/linux-bench.sh
# ============================================================================
set -uo pipefail

WORK="${WORK:-/opt/bench}"
OUT="${OUT:-kmsg}"                  # kmsg | a file such as /dev/stdout
SKIP_APT="${SKIP_APT:-0}"
RUNS="${RUNS:-5}"
THREADS="${THREADS:-$(nproc)}"
N_GEN="${N_GEN:-64}"
LLAMA_TAG="${LLAMA_TAG:-b12819}"
REPO="${REPO:-https://github.com/max1mbo/ec2-llm-asm}"
REPO_REF="${REPO_REF:-master}"
ASMBIN="${ASMBIN:-}"
GGUF_URL="${GGUF_URL:-https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf}"
PROMPT="Explain how a CPU cache works in 3 concise sentences."

mkdir -p "$WORK"
exec >> "$WORK/bench.log" 2>&1        # full build/apt log stays on disk only
if [[ "$OUT" == kmsg ]]; then
    echo on > /proc/sys/kernel/printk_devkmsg 2>/dev/null || true   # no rate limit
fi

up() { cut -d' ' -f1 /proc/uptime; }
emit() {
    echo "$1"
    # <2> = KERN_CRIT: printed on the console even with Ubuntu's console_loglevel=4
    if [[ "$OUT" == kmsg ]]; then echo "<2>$1" > /dev/kmsg; else echo "$1" >> "$OUT"; fi
}
say() { emit "BENCH|$*"; }
step() { say "step|$(up)|$*"; }
die() { say "error|$*"; emit BENCH_DONE; exit 1; }

step "start"
say "sys|cpu|$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"
say "sys|nproc|$(nproc)|threads|$THREADS"
say "sys|mem_mib|$(free -m | awk '/^Mem:/{print $2}')"
say "sys|kernel|$(uname -r)"
command -v systemd-analyze >/dev/null && say "sys|boot|$(systemd-analyze 2>/dev/null | head -1)"

# --- 1. packages ---
if [[ "$SKIP_APT" != 1 ]] && ! command -v nasm >/dev/null; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -q && apt-get install -yq build-essential cmake nasm git curl ca-certificates \
        || die "apt failed"
fi
step "packages ready"

# --- 2. weights (bit-identical to what the unikernel booted) ---
if [[ -z "$ASMBIN" ]]; then
    dev=$(blkid -L ASMLLM || true)
    [[ -n "$dev" ]] || die "no ASMLLM volume attached"
    mkdir -p /mnt/asmllm
    mountpoint -q /mnt/asmllm || mount -o ro "$dev" /mnt/asmllm || die "mount $dev failed"
    ASMBIN=/mnt/asmllm/boot/model.asmbin
fi
[[ -f "$ASMBIN" ]] || die "model not found: $ASMBIN"
say "model|asmbin|$(stat -c %s "$ASMBIN")|sha256|$(sha256sum "$ASMBIN" | cut -c1-16)"

# --- 3. llm.asm Phase 1 (Linux ELF) ---
if [[ ! -x "$WORK/llm.asm/build/asm-llm" ]]; then
    git clone -q --depth 1 --branch "$REPO_REF" "$REPO" "$WORK/llm.asm" || die "clone llm.asm failed"
    make -C "$WORK/llm.asm" inference >/dev/null || die "build asm-llm failed"
fi
say "build|asm-llm|$(git -C "$WORK/llm.asm" rev-parse --short HEAD)|$(stat -c %s "$WORK/llm.asm/build/asm-llm") B"
step "asm-llm ready"

# --- 4. llama.cpp + GGUF ---
LB="$WORK/llama.cpp/build/bin/llama-bench"
if [[ ! -x "$LB" ]]; then
    git clone -q --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$WORK/llama.cpp" \
        || die "clone llama.cpp failed"
    cmake -S "$WORK/llama.cpp" -B "$WORK/llama.cpp/build" -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF >/dev/null || die "cmake failed"
    cmake --build "$WORK/llama.cpp/build" -j"$(nproc)" --target llama-bench >/dev/null \
        || die "build llama.cpp failed"
fi
say "build|llama.cpp|$LLAMA_TAG|$(du -sh "$WORK/llama.cpp/build/bin" | cut -f1)"
step "llama.cpp ready"

GGUF="$WORK/models/Qwen3-0.6B-Q8_0.gguf"
if [[ ! -s "$GGUF" ]]; then
    mkdir -p "$WORK/models"
    curl -fsSL --retry 3 -o "$GGUF.part" "$GGUF_URL" && mv "$GGUF.part" "$GGUF" || die "GGUF download failed"
fi
say "model|gguf|$(stat -c %s "$GGUF")"
step "gguf ready"

# --- 5a. llm.asm on Linux: same prompt as the unikernel runs ---
for i in $(seq 1 "$RUNS"); do
    out=$("$WORK/llm.asm/build/asm-llm" -m "$ASMBIN" -p "$PROMPT" -n "$N_GEN" -t "$THREADS" 2>&1)
    pf=$(grep -o 'prefill: [0-9]* tok in [0-9.]* ms ([0-9.]* tok/s)' <<<"$out" | grep -o '([0-9.]*' | tr -d '(')
    dc=$(grep -o 'decode : [0-9]* tok in [0-9.]* ms ([0-9.]* tok/s' <<<"$out" | grep -o '([0-9.]*' | tr -d '(')
    say "run|asm-llm-linux|$i|prefill_tps|${pf:-?}|decode_tps|${dc:-?}"
    [[ $i == 1 ]] && say "text|asm-llm-linux|$(grep -v '^\[asm-llm\]' <<<"$out" | tr '\n' ' ' | cut -c1-200)"
done
step "asm-llm bench done"

# --- 5b. llama.cpp: pp25 (same prompt length) / tg64 ---
"$LB" -m "$GGUF" -t "$THREADS" -p 25 -n "$N_GEN" -r "$RUNS" -o csv 2>/dev/null \
    | awk -F, 'NR==1{for(i=1;i<=NF;i++) h[$i]=i; next}
               {gsub(/"/,""); print "BENCH|run|llama.cpp|" (($h["n_prompt"]>0)?"pp"$h["n_prompt"]:"tg"$h["n_gen"]) "|avg_tps|" $h["avg_ts"] "|stddev|" $h["stddev_ts"]}' \
    | while IFS= read -r l; do emit "$l"; done
step "llama.cpp bench done"

say "disk|root_used|$(df -h / | awk 'NR==2{print $3}')|work|$(du -sh "$WORK" | cut -f1)"
emit BENCH_DONE
