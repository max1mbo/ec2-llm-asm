#!/usr/bin/env bash
# ============================================================================
# Build BIOS-bootable GRUB2 Multiboot1 ISO for Zero-App Ephemeral OS
# Usage: scripts/mkiso.sh <zero-app-os.elf> <out.iso> [optional_model.zappm]
# ============================================================================
set -euo pipefail

ELF="${1:?usage: mkiso.sh <zero-app-os.elf> <out.iso> [model.zappm]}"
OUT_ISO="${2:?missing out.iso}"
MODEL="${3:-}"

OUT_DIR="$(dirname "$OUT_ISO")"
mkdir -p "$OUT_DIR"
WORK="$(mktemp -d "$OUT_DIR/iso-work.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

ISO_ROOT="$WORK/iso"
mkdir -p "$ISO_ROOT/boot/grub"
cp "$ELF" "$ISO_ROOT/boot/zero-app-os.elf"

MOD_LINE=""
if [[ -n "$MODEL" && -f "$MODEL" ]]; then
    echo "[mkiso] Bundling model into ISO: $MODEL"
    cp "$MODEL" "$ISO_ROOT/boot/minicpm5-2b-zeroapp.zappm"
    MOD_LINE="    module /boot/minicpm5-2b-zeroapp.zappm"
fi

cat > "$ISO_ROOT/boot/grub/grub.cfg" << GRUBEOF
serial --unit=0 --speed=115200 --word=8 --parity=no --stop=1
terminal_input console serial
terminal_output console serial
set timeout=1
set default=0

menuentry "Zero-App Ephemeral OS (Bare-Metal MiniCPM5-2B + Ring 3 Sandbox)" {
    multiboot /boot/zero-app-os.elf
${MOD_LINE}
    boot
}
GRUBEOF

grub-mkrescue -o "$OUT_ISO" "$ISO_ROOT" -iso-level 3 2>&1 | tail -n 10
ls -lh "$OUT_ISO"
