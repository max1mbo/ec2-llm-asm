#!/usr/bin/env bash
# ============================================================================
# scripts/mkdisk.sh — Build a raw GPT disk image for asm-llm OS (EC2 / QEMU)
#
# Layout (sized to a whole number of GiB so it maps 1:1 onto an EBS volume):
#   p1  BIOS boot partition (1 MiB, EF02)  <- GRUB i386-pc core.img (optional)
#   p2  EFI System Partition (FAT32, EF00):
#         /EFI/BOOT/BOOTX64.EFI   GRUB x86_64-efi (standalone, embedded config)
#         /boot/grub/grub.cfg     multiboot2 kernel + module
#         /boot/asm-llm-os.elf    kernel (Multiboot 1 + 2 headers)
#         /boot/model.asmbin      weights
#
# GRUB boots the kernel with `multiboot2`, which passes the ACPI RSDP as a tag
# (required under UEFI). Legacy BIOS boot is installed only if grub-pc-bin is
# present (/usr/lib/grub/i386-pc); otherwise the image is UEFI-only.
#
# Needs: sgdisk (gdisk), mtools, grub-efi-amd64-bin. No root, no loop mounts.
# ============================================================================
set -euo pipefail

usage() { echo "usage: mkdisk.sh <asm-llm-os.elf> <model.asmbin|none> <out.img> [cmdline]" >&2; exit 1; }
KERNEL_ELF="${1:-}"; MODEL_BIN="${2:-}"; OUT_IMG="${3:-}"; CMDLINE="${4:-}"
[[ -n "$KERNEL_ELF" && -n "$MODEL_BIN" && -n "$OUT_IMG" ]] || usage
# MODEL_BIN=none: model-free image (e.g. net=echo), no multiboot module
for f in "$KERNEL_ELF" $([[ "$MODEL_BIN" == none ]] || echo "$MODEL_BIN"); do
    [[ -f "$f" ]] || { echo "error: not found: $f" >&2; exit 1; }
done
for t in sgdisk mformat mcopy mmd grub-mkstandalone; do
    command -v "$t" >/dev/null || { echo "error: missing tool: $t" >&2; exit 1; }
done
[[ -d /usr/lib/grub/x86_64-efi ]] || { echo "error: grub-efi-amd64-bin not installed" >&2; exit 1; }

MiB=$((1024 * 1024))
GiB=$((1024 * MiB))
model_bytes=0
[[ "$MODEL_BIN" == none ]] || model_bytes=$(stat -c %s "$MODEL_BIN")
MODULE_LINE="module2 /boot/model.asmbin model"
[[ "$MODEL_BIN" == none ]] && MODULE_LINE=""
kernel_bytes=$(stat -c %s "$KERNEL_ELF")

# ESP: payload + 64 MiB slack (FAT32 needs >= 65525 clusters -> >= ~33 MiB at 512 B)
esp_mib=$(( (model_bytes + kernel_bytes + MiB - 1) / MiB + 64 ))
# GPT: 1 MiB head (p1 starts at 1 MiB), p1 = 1 MiB, p2 = ESP, >= 1 MiB tail
need_bytes=$(( (2 + esp_mib + 1) * MiB ))
disk_gib=$(( (need_bytes + GiB - 1) / GiB ))
disk_bytes=$(( disk_gib * GiB ))

OUT_DIR="$(dirname "$OUT_IMG")"
mkdir -p "$OUT_DIR"
WORK="$(mktemp -d "$(cd "$OUT_DIR" && pwd)/mkdisk.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

# --- grub.cfg (shared by UEFI and BIOS GRUB) ---
cat > "$WORK/grub.cfg" <<EOF
serial --unit=0 --speed=115200 --word=8 --parity=no --stop=1
terminal_input serial console
terminal_output serial console
set timeout=0
set default=0

menuentry "asm-llm OS (Qwen3-0.6B, bare metal)" {
    echo "asm-llm: loading kernel + model (multiboot2)..."
    multiboot2 /boot/asm-llm-os.elf ${CMDLINE}
    ${MODULE_LINE}
    boot
}
EOF

# Embedded early config: find our ESP by a marker file, then load grub.cfg
cat > "$WORK/embed.cfg" <<'EOF'
search --no-floppy --file --set=root /boot/asm-llm-os.elf
set prefix=($root)/boot/grub
configfile ($root)/boot/grub/grub.cfg
EOF

GRUB_MODS="part_gpt fat multiboot2 normal serial terminal search search_fs_file configfile echo"

# --- UEFI GRUB ---
# --install-modules: only these modules (and their dependencies) go into the
# image's memdisk - without it every module is embedded (~11 MiB instead of ~1).
# efi_gop: multiboot2 hands the kernel the UEFI framebuffer (fbcon)
grub-mkstandalone -O x86_64-efi -o "$WORK/BOOTX64.EFI" \
    --modules="$GRUB_MODS efi_gop" --install-modules="$GRUB_MODS efi_gop" \
    --locales= --fonts= --themes= \
    "boot/grub/grub.cfg=$WORK/embed.cfg"

# --- ESP (FAT32) as a standalone image, then spliced into the disk ---
ESP="$WORK/esp.img"
truncate -s $(( esp_mib * MiB )) "$ESP"
mformat -i "$ESP" -F -v ASMLLM ::
mmd -i "$ESP" ::/EFI ::/EFI/BOOT ::/boot ::/boot/grub
mcopy -i "$ESP" "$WORK/BOOTX64.EFI" ::/EFI/BOOT/BOOTX64.EFI
mcopy -i "$ESP" "$WORK/grub.cfg" ::/boot/grub/grub.cfg
mcopy -i "$ESP" "$KERNEL_ELF" ::/boot/asm-llm-os.elf
[[ "$MODEL_BIN" == none ]] || mcopy -i "$ESP" "$MODEL_BIN" ::/boot/model.asmbin

# --- GPT disk ---
rm -f "$OUT_IMG"
truncate -s "$disk_bytes" "$OUT_IMG"
sgdisk --clear \
    --new=1:1MiB:+1MiB    --typecode=1:EF02 --change-name=1:"BIOS boot" \
    --new=2:2MiB:+"${esp_mib}"MiB --typecode=2:EF00 --change-name=2:"EFI System" \
    "$OUT_IMG" >/dev/null
dd if="$ESP" of="$OUT_IMG" bs=1M seek=2 conv=notrunc,sparse status=none

# --- Optional legacy BIOS GRUB (needs grub-pc-bin) ---
if [[ -d /usr/lib/grub/i386-pc ]] && command -v grub-mkimage >/dev/null; then
    grub-mkimage -O i386-pc -o "$WORK/core.img" -p "(hd0,gpt2)/boot/grub" \
        -c "$WORK/embed.cfg" biosdisk part_gpt $GRUB_MODS
    core_sectors=$(( ($(stat -c %s "$WORK/core.img") + 511) / 512 ))
    (( core_sectors <= 2048 )) || { echo "error: core.img > 1 MiB" >&2; exit 1; }
    # boot.img -> MBR bootstrap code (bytes 0..439), keep protective MBR table
    dd if=/usr/lib/grub/i386-pc/boot.img of="$OUT_IMG" bs=440 count=1 conv=notrunc status=none
    # core.img -> BIOS boot partition (LBA 2048)
    dd if="$WORK/core.img" of="$OUT_IMG" bs=512 seek=2048 conv=notrunc status=none
    python3 - "$OUT_IMG" "$core_sectors" <<'PYEOF'
import struct, sys
img, n = sys.argv[1], int(sys.argv[2])
CORE_LBA = 2048
with open(img, "r+b") as f:
    # boot.img: 64-bit LBA of core.img's first sector at offset 0x5C
    f.seek(0x5C); f.write(struct.pack("<Q", CORE_LBA))
    # boot.img: drive check (0x66) — keep default; diskboot.img blocklist at
    # end of core.img's first sector: {u64 lba, u16 len, u16 segment}
    f.seek(CORE_LBA * 512 + 512 - 12)
    f.write(struct.pack("<QH", CORE_LBA + 1, n - 1))
PYEOF
    echo "[mkdisk] boot modes: legacy-bios + uefi"
else
    echo "[mkdisk] boot modes: uefi only (install grub-pc-bin for legacy BIOS)"
fi

echo "[mkdisk] $OUT_IMG: ${disk_gib} GiB disk, ESP ${esp_mib} MiB, model $((model_bytes / MiB)) MiB"
echo "[mkdisk] cmdline: '${CMDLINE}'"
