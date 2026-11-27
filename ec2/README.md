# ec2/ — asm-llm OS as a bare EC2 instance (no Linux)

Goal: boot `02-baremetal-os` directly as an EC2 Nitro instance from a custom AMI,
with the Nitro hypervisor in place of local KVM, and talk to it over the
virtual COM1 (EC2 Serial Console / `get-console-output`). No TCP/IP, no
ENA driver, no filesystem after boot.

```text
EC2 Nitro -> UEFI (or legacy BIOS) -> GRUB (ESP on EBS/NVMe) -> multiboot2
          -> asm-llm-os.elf + model.asmbin in RAM -> COM1 0x3F8
```

## Status

| Step | State |
|---|---|
| Kernel: TSC frequency without PIT (CPUID `0x40000010` / kvmclock / CPUID `0x15` / PIT with timeout) | done, tested in QEMU |
| Kernel: x2APIC (MSR) mode when firmware leaves it on | done, tested in QEMU (`x2apic=1`) |
| Kernel: Multiboot 2 + ACPI RSDP from the bootloader (UEFI) | done, tested in QEMU + OVMF |
| Kernel: `[hw]` platform diagnostics line on COM1 | done |
| Disk image: GPT + FAT32 ESP + GRUB, whole-GiB size for EBS (`scripts/mkdisk.sh`), hybrid UEFI + legacy BIOS | done, both boot modes tested in QEMU (NVMe root) |
| `ec2/register-ami.sh`: image -> EBS snapshot -> `register-image` | todo |
| First boot on `c7a.xlarge`, read `[hw]` via `get-console-output` | todo |
| Interactive chat over EC2 Serial Console | todo |

## Local testing

```bash
make os
tests/qemu/hw_matrix.sh                 # TSC / APIC / ACPI bring-up matrix (stub model)
tests/qemu/infer_compare.sh             # greedy tokens vs git REF: MB1, x2APIC, no PIT, UEFI disk, BIOS disk
make os-disk CMDLINE='prompt="Hello" shutdown=1' && make os-run-uefi SMP=4 RAM=8G
```

`make os-run-uefi` approximates Nitro: q35, OVMF, root disk on NVMe.

## AMI notes

- Register with `--ena-support` (Nitro instance types refuse AMIs without the
  attribute, even though no ENA driver is used), `--virtualization-type hvm`,
  `--architecture x86_64`, `--boot-mode uefi` or `legacy-bios` (the image supports both).
- Use `register-image` on an EBS snapshot directly; `import-image` expects a
  supported OS.
- `aws ec2 get-console-output --latest` returns COM1 output passively: enough
  for the first boots (`[hw]` line or panic), no Serial Console session needed.
- The instance reachability status check is expected to report `impaired`
  (nothing answers on the ENI); harmless unless auto-recovery is configured.
- To verify on the first boots: TSC source (expect `kvmclock`), `acpi=bootloader`,
  `cpus=N/N`, firmware x2APIC state, and whether VGA/PS2 ports are absent.
