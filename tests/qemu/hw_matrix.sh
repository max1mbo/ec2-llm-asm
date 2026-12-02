#!/usr/bin/env bash
# ============================================================================
# tests/qemu/hw_matrix.sh — Platform bring-up matrix (QEMU -kernel, Multiboot 1)
#
# Boots the kernel under different virtual-hardware configurations and prints
# the kernel's [hw] diagnostics line for each: TSC frequency source, APIC
# mode, ACPI RSDP source, online/total CPUs. Uses a stub .asmbin by default
# (boot stops at model_init), so no real model is needed.
#
#   make os && tests/qemu/hw_matrix.sh            # stub model
#   MODEL=models/qwen3-0.6b-q8_0.asmbin tests/qemu/hw_matrix.sh
# ============================================================================
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
KERNEL="${KERNEL:-$ROOT/build/asm-llm-os.elf}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if [[ -z "${MODEL:-}" ]]; then
    MODEL="$TMP/stub.asmbin"
    python3 -c 'import sys; open(sys.argv[1], "wb").write(b"ASML" + bytes(65532))' "$MODEL"
fi
[[ -f "$KERNEL" ]] || { echo "error: build the kernel first (make os)" >&2; exit 1; }

# name | QEMU machine | QEMU cpu | vCPUs | kernel cmdline | expected substrings (all, space-separated)
CASES=(
    "baseline|pc|host|4||tsc=kvmclock"
    "no PIT|pc,pit=off|host|4||tsc=kvmclock"
    "no kvmclock|pc|host,kvmclock=off|4||tsc=pit"
    "no PIT, no kvmclock|pc,pit=off|host,kvmclock=off|4||tsc=default!"
    "hypervisor freq leaf|pc|host,+invtsc,vmware-cpuid-freq=on|4||tsc=cpuid-hv"
    "x2APIC|pc|host|4|x2apic=1|apic=x2apic cpus=4/4"
    "x2APIC, 16 vCPU|pc|host|16|x2apic=1|apic=x2apic cpus=16/16"
    "q35, 16 vCPU|q35|host|16||cpus=16/16"
    "1 vCPU|pc|host|1||cpus=1/1"
)

fail=0
for c in "${CASES[@]}"; do
    IFS='|' read -r name machine cpu smp cmdline expect <<<"$c"
    timeout 30 qemu-system-x86_64 -enable-kvm -machine "$machine" -cpu "$cpu" \
        -m 2048 -smp "$smp" -kernel "$KERNEL" -initrd "$MODEL" -append "shutdown=1 $cmdline" \
        -display none -serial "file:$TMP/serial.txt" -monitor none -no-reboot </dev/null
    hw=$(tr -d '\r' < "$TMP/serial.txt" | grep -ao '\[hw\].*' | head -1)
    res=PASS
    [[ -n "$hw" ]] || res=FAIL
    for e in $expect; do [[ "$hw" == *"$e"* ]] || res=FAIL; done
    [[ $res == PASS ]] || fail=1
    printf '%-4s %-24s %s\n' "$res" "$name" "${hw:-<no [hw] line>}"
done
exit $fail
