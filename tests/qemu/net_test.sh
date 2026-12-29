#!/usr/bin/env bash
# ============================================================================
# tests/qemu/net_test.sh — TCP/IP stack over virtio-net (QEMU user networking)
#
#   1. net=echo (model-free): 1 MiB random data echoed byte-identically,
#      then 5 sequential connections
#   2. net=chat (with model, if present): one prompt over nc gets an answer
#
# Port 7777 is forwarded on 127.0.0.1 only. Needs nc (OpenBSD netcat).
#   make os && tests/qemu/net_test.sh
# ============================================================================
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
KERNEL="$ROOT/build/asm-llm-os.elf"
MODEL="${MODEL:-$ROOT/models/qwen3-0.6b-q8_0.asmbin}"
PORT="${PORT:-7777}"
TMP="$(mktemp -d)"
QPID=""
cleanup() { [[ -n "$QPID" ]] && kill "$QPID" 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT

boot() {  # cmdline, extra qemu args...
    local cmd="$1"; shift
    rm -f "$TMP/serial.txt"
    qemu-system-x86_64 -enable-kvm -cpu host -m 2G -smp 4 -kernel "$KERNEL" "$@" \
        -append "$cmd" \
        -netdev user,id=n0,hostfwd=tcp:127.0.0.1:$PORT-:7777 \
        -device virtio-net-pci,netdev=n0,disable-legacy=on \
        -display none -serial "file:$TMP/serial.txt" -monitor none -no-reboot </dev/null &
    QPID=$!
    for _ in $(seq 1 100); do
        grep -aq 'echo server ready\|asm-llm>' "$TMP/serial.txt" 2>/dev/null && return 0
        sleep 0.2
    done
    return 1
}
stop() { kill "$QPID" 2>/dev/null; wait "$QPID" 2>/dev/null; QPID=""; }

fail=0
boot "net=echo ip=10.0.2.15" || { echo "FAIL echo server did not start"; exit 1; }
head -c 1048576 /dev/urandom > "$TMP/in.bin"
timeout 60 nc -q 3 127.0.0.1 "$PORT" < "$TMP/in.bin" > "$TMP/out.bin"
if cmp -s "$TMP/in.bin" "$TMP/out.bin"; then echo "PASS echo 1 MiB byte-identical"
else echo "FAIL echo 1 MiB ($(stat -c %s "$TMP/out.bin") bytes back)"; fail=1; fi
ok=0
for i in 1 2 3 4 5; do
    [[ "$(echo "conn $i" | timeout 5 nc -q 1 127.0.0.1 "$PORT")" == "conn $i" ]] && ok=$((ok + 1))
done
[[ $ok == 5 ]] && echo "PASS 5 sequential connections" || { echo "FAIL connections $ok/5"; fail=1; }
stop

if [[ -f "$MODEL" ]]; then
    boot "net=chat ip=10.0.2.15" -initrd "$MODEL" || { echo "FAIL chat did not start"; exit 1; }
    out=$( (printf 'What is the capital of France? One sentence.\n'; sleep 8) \
        | timeout 15 nc 127.0.0.1 "$PORT" | tr -d '\r')
    if grep -q 'connected over TCP' <<<"$out" && grep -qi 'paris' <<<"$out"; then
        echo "PASS chat over TCP: $(grep -i paris <<<"$out" | head -1 | sed 's/^asm-llm> //')"
    else
        echo "FAIL chat over TCP"; fail=1
    fi
    stop
else
    echo "SKIP chat (no model at $MODEL)"
fi
exit $fail
