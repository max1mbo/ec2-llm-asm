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
| `ec2/ec2.sh` + `ec2/ebs_upload.py`: image -> EBS snapshot (EBS direct APIs, AWS CLI only) -> AMI -> instance | done |
| **First boot on EC2** (`m7i-flex.large`, us-west-2, UEFI): greedy tokens identical to local QEMU | **done** ([log](first-boot-m7i-flex.large.txt)) |
| Run on `c7a.xlarge` (AMD; needs the account on a paid plan) | todo |
| Interactive chat over EC2 Serial Console (`ec2/ec2.sh serial`) | done |

## First EC2 boot (2026-11-27)

`m7i-flex.large` (2 vCPU Xeon Platinum 8488C, 8 GiB), us-west-2, `--boot-mode uefi`:

```text
[hw] boot=mb2 acpi=bootloader apic=xapic tsc=cpuid-hv 2400MHz hv=KVMKVMKVM cpus=2/2
  RAM   : 8028 MiB | Arena: 449 MiB | Boot: 58.15 ms
[asm-llm-os] prefill: 25 tok in 848.95 ms (29.45 tok/s)
[asm-llm-os] decode : 53 tok in 2455.78 ms (21.17 tok/s, cores=2) ctx=80/2048
```

- Nitro exposes the hypervisor timing leaf (`tsc=cpuid-hv`), signature `KVMKVMKVM`;
  firmware hands over in xAPIC mode; MADT found via the Multiboot 2 RSDP tag.
- The guest's ACPI S5 poweroff (`shutdown=1`) works on Nitro: the instance ends with
  `Client.InstanceInitiatedShutdown` (and is terminated with
  `--instance-initiated-shutdown-behavior terminate`). Its console buffer is lost
  then, so use `shutdown=0` when the output matters.
- New accounts on the AWS free plan can launch only Free Tier types
  (`m7i-flex.large`, `c7i-flex.large`, `t3.*`, ...).
- Upload: 1255 non-zero 512 KiB blocks (628 MiB) in 60-90 s with 16 parallel
  `aws ebs put-snapshot-block` calls.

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
