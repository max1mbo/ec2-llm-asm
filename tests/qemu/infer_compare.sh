#!/usr/bin/env bash
# ============================================================================
# tests/qemu/infer_compare.sh — End-to-end greedy inference regression
#
# Runs one batch prompt through:
#   1. a reference kernel (default: built from git REF, default HEAD)
#   2. the working-tree kernel via QEMU -kernel (Multiboot 1)
#   3. the working-tree kernel with x2apic=1, and with the PIT removed
#   4. the working-tree disk image via OVMF UEFI -> GRUB -> Multiboot 2 -> NVMe
#   5. the same disk image via SeaBIOS (legacy BIOS GRUB), if grub-pc-bin built it
# and checks that all GEN_TOKENS sequences are identical to the reference.
#
#   make os && tests/qemu/infer_compare.sh
#   REF=48feccb SMP=16 tests/qemu/infer_compare.sh
# ============================================================================
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL="${MODEL:-$ROOT/models/qwen3-0.6b-q8_0.asmbin}"
REF="${REF:-HEAD}"
SMP="${SMP:-8}"
OVMF_CODE="${OVMF_CODE:-/usr/share/OVMF/OVMF_CODE_4M.fd}"
OVMF_VARS="${OVMF_VARS:-/usr/share/OVMF/OVMF_VARS_4M.fd}"
PROMPT='Explain how a CPU cache works in 3 concise sentences.'
CMD="prompt=\"$PROMPT\" max_tokens=64 print_tokens=1 shutdown=1"

[[ -f "$MODEL" ]] || { echo "error: model not found: $MODEL" >&2; exit 1; }
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# --- reference kernel from git ---
mkdir -p "$TMP/ref"
git -C "$ROOT" archive "$REF" | tar -x -C "$TMP/ref"
make -C "$TMP/ref" os >/dev/null 2>&1 || { echo "error: cannot build $REF" >&2; exit 1; }
make -C "$ROOT" os >/dev/null

clean() { sed 's/\x1b\[[0-9;?]*[a-zA-Z]//g' "$1" | tr -d '\r'; }

boot_kernel() {  # out, kernel, machine, extra cmdline
    timeout 180 qemu-system-x86_64 -enable-kvm -machine "$3" -cpu host -m 2G -smp "$SMP" \
        -kernel "$2" -initrd "$MODEL" -append "$CMD $4" \
        -display none -serial "file:$1" -monitor none -no-reboot </dev/null
}

make_disk() {
    bash "$ROOT/scripts/mkdisk.sh" "$ROOT/build/asm-llm-os.elf" "$MODEL" "$TMP/disk.img" "$CMD" \
        | grep -q 'legacy-bios' && HAVE_BIOS=1 || HAVE_BIOS=0
}

boot_bios_disk() {  # out
    timeout 180 qemu-system-x86_64 -enable-kvm -machine q35 -cpu host -m 2G -smp "$SMP" \
        -drive file="$TMP/disk.img",if=none,id=root,format=raw \
        -device nvme,drive=root,serial=asmllm0 \
        -display none -serial "file:$1" -monitor none -no-reboot </dev/null
}

boot_uefi_disk() {  # out
    cp "$OVMF_VARS" "$TMP/vars.fd"
    timeout 180 qemu-system-x86_64 -enable-kvm -machine q35 -cpu host -m 2G -smp "$SMP" \
        -drive if=pflash,format=raw,readonly=on,file="$OVMF_CODE" \
        -drive if=pflash,format=raw,file="$TMP/vars.fd" \
        -drive file="$TMP/disk.img",if=none,id=root,format=raw \
        -device nvme,drive=root,serial=asmllm0 \
        -display none -serial "file:$1" -monitor none -no-reboot </dev/null
}

boot_kernel "$TMP/ref.txt"   "$TMP/ref/build/asm-llm-os.elf" pc ""
boot_kernel "$TMP/mb1.txt"   "$ROOT/build/asm-llm-os.elf"    pc ""
boot_kernel "$TMP/x2.txt"    "$ROOT/build/asm-llm-os.elf"    pc "x2apic=1"
boot_kernel "$TMP/nopit.txt" "$ROOT/build/asm-llm-os.elf"    pc,pit=off ""
make_disk
boot_uefi_disk "$TMP/uefi.txt"
CASES="mb1 x2 nopit uefi"
if [[ $HAVE_BIOS == 1 ]]; then
    boot_bios_disk "$TMP/bios.txt"
    CASES="$CASES bios"
else
    echo "note: legacy BIOS case skipped (install grub-pc-bin)"
fi

ref_tokens=$(clean "$TMP/ref.txt" | grep -a GEN_TOKENS | head -1)
[[ -n "$ref_tokens" ]] || { echo "error: reference produced no GEN_TOKENS" >&2; exit 1; }
echo "reference: $REF"
fail=0
for name in $CASES; do
    out=$(clean "$TMP/$name.txt")
    tokens=$(grep -a GEN_TOKENS <<<"$out" | head -1)
    hw=$(grep -ao '\[hw\].*' <<<"$out" | head -1)
    decode=$(grep -ao 'decode : .*tok/s[^)]*' <<<"$out" | head -1)
    if [[ "$tokens" == "$ref_tokens" ]]; then res=PASS; else res=FAIL; fail=1; fi
    printf '%-4s %-6s %s\n       %s\n' "$res" "$name" "${hw:-<no [hw]>}" "${decode:-<no decode>}"
done
exit $fail
