# ec2/ — asm-llm OS as a bare EC2 instance (no Linux)

`02-baremetal-os` booted directly as an EC2 Nitro instance from a custom AMI:
the Nitro hypervisor takes the place of local KVM, and the model is reached over
the virtual COM1 (EC2 Serial Console, or `get-console-output`). Inside the
instance there is no Linux, no TCP/IP, no ENA driver, no SSH server and no
filesystem after boot.

```text
EC2 Nitro -> UEFI or legacy BIOS -> GRUB (ESP on EBS/NVMe) -> multiboot2
          -> asm-llm-os.elf (26 KB) + model.asmbin (614 MiB) in RAM -> COM1 0x3F8
client    -> ssh <instance>.port0@serial-console.ec2-instance-connect.<region>.aws
          -> AWS Serial Console service -> COM1
```

**Status: works.** First boot on 2026-11-27 (`m7i-flex.large`, us-west-2, UEFI):
greedy tokens identical to local QEMU, interactive multi-turn chat over the
EC2 Serial Console, and **TCP/IP over ENA**: `nc <public-ip> 7777` reaches the
model over the internet, still with no Linux inside the instance
([TCP/IP over ENA](#tcpip-over-ena)). Next to HTTP there is **LLMP**, a
minimal UDP protocol, and with `slots=N` several LLMP requests are decoded
as one batch ([LLMP and N slots](#llmp-and-n-slots)).

## Quick start

```bash
make os os-disk                       # kernel + 1 GiB GPT image (UEFI + legacy BIOS)
ec2/ec2.sh all                        # image -> EBS snapshot -> AMI -> instance
ec2/ec2.sh console                    # boot log + [hw] line (passive, after ~1 min)
ec2/ec2.sh serial                     # interactive chat on COM1 ('~.' to quit)
ec2/ec2.sh cleanup                    # terminate + deregister AMI + delete snapshot
```

A batch prompt can be baked into the image instead of chatting:
`make os-disk CMDLINE='prompt="Hello" max_tokens=64 shutdown=0'`.
With `shutdown=1` the guest powers itself off after answering (ACPI S5 works on
Nitro), and the instance is terminated, which also discards its console buffer.

## Prerequisites (one-time AWS setup)

- **Identity:** an IAM user with `PowerUserAccess` and MFA, used through
  `aws login` (AWS CLI >= 2.32): short-lived credentials, no access keys on disk.
  Root is used only for MFA and billing.
- **Region:** any region with the instance type; `ec2.sh` uses the profile region.
- **Serial Console:** `aws ec2 enable-serial-console-access` (per region; only
  needed for `ec2.sh serial`, not for `console`).
- **Account plan:** new accounts on the AWS free plan can launch only Free Tier
  types (`m7i-flex.large`, `c7i-flex.large`, `t3.*`, `t8i.*`); `c7a.*` etc. need
  the account upgraded to a paid plan. `ec2.sh` defaults to `m7i-flex.large`.
- **Quota:** 5 vCPU for on-demand standard instances on a new account.

## Files

| File | Purpose |
|---|---|
| `ec2.sh` | `upload` / `register` / `launch` / `net-plan` / `console` / `serial` / `status` / `terminate` / `cleanup` / `all` (`NET=1 launch`: private IP + public IP + /32 security group); state in `build/ec2.env`, everything tagged `Project=ec2-llm-asm` |
| `ebs_upload.py` | raw image -> EBS snapshot via the EBS direct APIs using only the AWS CLI (no SDK, S3 or IAM role); zero blocks skipped, 16 parallel PUTs |
| `bench-linux.sh` | Linux baseline on the same instance type: `launch` / `wait` / `results` / `save` (AMI with prebuilt tools) / `terminate` |
| `bench/linux-bench.sh` | user-data for that instance: builds llm.asm Phase 1 + llama.cpp, runs both, prints `BENCH|` lines to `/dev/ttyS0`; also runs locally |
| `first-boot-m7i-flex.large.txt` | COM1 log of the first successful EC2 boot |
| `netsplit.py` | network vs model time, HTTP vs LLMP (server times from the COM1 log); `netsplit-m7i-flex.large.txt`: a run from ~27 ms away |
| `batchscale.py` | would batched decode pay off: step time vs N (prefill of N tokens past a cached prefix, from LLMP's END); `batchscale-m7i-flex.large.txt` |
| `slotbench.py` | LLMP throughput vs concurrent clients (`slots=`); `slotbench-m7i-flex.large.txt` |
| `httpbench.py` | the same load over the OpenAI HTTP API (llama-server: `bench/llama-server.sh` as user-data) |
| `llmp.py` | LLMP client (UDP, stdlib only): `ec2/llmp.py HOST "prompt" [--loss 0.2]`; protocol in `02-baremetal-os/llmp.asm` |

## What Nitro looks like from a bare-metal guest

From the kernel's `[hw]` line and the first boots:

```text
[hw] boot=mb2 acpi=bootloader apic=xapic tsc=cpuid-hv 2400MHz hv=KVMKVMKVM cpus=2/2
```

- **TSC:** Nitro exposes the hypervisor timing leaf `0x40000010`, so the TSC
  frequency is exact without a PIT; hypervisor signature `KVMKVMKVM`.
- **APIC / ACPI:** firmware hands over in xAPIC mode; the MADT is found via the
  RSDP that GRUB passes as a Multiboot 2 tag (required under UEFI).
- **Console:** COM1 at I/O `0x3F8` (16550-compatible) is what both
  `get-console-output` and the Serial Console attach to.
- **Power:** the guest's ACPI S5 poweroff works (`Client.InstanceInitiatedShutdown`).
- **Status checks:** the instance reachability check is expected to report
  `impaired`, since nothing answers on the network interface; harmless unless
  auto-recovery is configured.

## AMI notes

- Register with `--ena-support` (Nitro instance types refuse AMIs without the
  attribute, even though no ENA driver is used), `--virtualization-type hvm`,
  `--architecture x86_64`, `--boot-mode uefi` or `legacy-bios` (the image boots
  either way).
- Use `register-image` on an EBS snapshot directly; `import-image` expects a
  supported OS.
- Upload: 1255 non-zero 512 KiB blocks (628 MiB) take 60-160 s.
- A volume restored from a fresh snapshot is lazily loaded from S3, so the
  first GRUB read of the 614 MiB model dominates boot time (tens of seconds).

## Benchmark: unikernel vs Linux on the same instance type

Same prompt (`Explain how a CPU cache works in 3 concise sentences.`, 25 prompt
tokens, greedy, 53 generated tokens), same weights, 2 threads, `m7i-flex.large`
(2 vCPU Xeon Platinum 8488C), us-west-2.

| Mode | Stack | Prefill tok/s | Decode tok/s |
|---|---|---:|---:|
| A. unikernel | asm-llm OS on Nitro, no Linux | 42.3 (35.5-44.3) | 27.9 (24.7-31.2) |
| B. llm.asm on Linux | Ubuntu 24.04 (kernel 7.0 aws), same assembly compute code (Phase 1 ELF) | 27.8 (27.7-27.9) | 20.3 (20.28-20.33) |
| C. llama.cpp on Linux | Ubuntu 24.04, `b12819`, `GGML_NATIVE=ON`, GGUF Q8_0 | 155.9 ± 1.0 (pp25) | 19.4 ± 0.05 (tg64) |

Median (min-max) of 5 runs; llama.cpp: mean ± stddev of `llama-bench -r 5`.
A and B were measured with token-by-token prefill, before batched prefill
landed; see the prefill kernels table below for the current unikernel.

### Prefill kernels (unikernel, one host, same prompt, 2 vCPU)

Switched at runtime with the REPL knobs `/batch 0|32` and `/vnni 0|1` over
`nc`, 3 runs each, `m7i-flex.large` (Sapphire Rapids), so the host is the same
for all rows:

| Prefill kernel | tok/s |
|---|---:|
| token by token (GEMV, AVX2) | 28.6 (28.5-28.7) |
| batched 32, AVX2 (`vpmaddubsw`) | 66.1 (63.5-68.2) |
| batched 32, AVX512-VNNI, 2x4 register tile | **119.3** (115.4-123.3) |
| llama.cpp on Linux (row C, other host) | 155.9 |

All three asm kernels give bit-identical logits (`make test-vnni`,
`tests/qemu/infer_compare.sh`). The VNNI kernel biases weights to u8
(`w xor 0x80`) and starts each int32 lane at `-128 * sum4(x)`, so the integer
sums equal `vpmaddubsw + vpmaddwd`; scale products, `cvt`, FMA and the
reduction tree are the same ops in the same order. The remaining gap to
llama.cpp was mostly the per-block `cvt + mul + fma` (Q8_0 scales per 32
weights) and no AMX; the AMX kernel below closes it.

### AMX-INT8 prefill

On CPUs with AMX-INT8 (Sapphire Rapids and later: every `m7i` / `m7i-flex`)
batches of 16+ tokens run `matmul_q8_0_amx_range`: one `tdpbssd` per Q8_0
block and 16 x 16 tile (weights loaded straight from the model, activations
in VNNI order), the per-block scales applied by an AVX-512 epilogue that
overlaps the next block's tile ops. Block dots are exact int32, so the result
differs from the VNNI / AVX2 kernels only in fp32 summation order: logits are
not bit-identical to them (greedy tokens and top-1 matched on all test
prompts; `make test-amx` checks the kernel against a double reference).
`--no-amx` (Linux), `amx=0` (kernel option) and `/amx 0` (REPL) fall back to
the regular kernels; `/amx 1` re-enables AMX if supported. Build with
`AMX=0` to omit both AMX kernels. The bare-metal kernel enables the tile
state in XCR0; Linux asks for it with `arch_prctl(ARCH_REQ_XCOMP_PERM)`.

The AMX measurements below are from `ec2-amx-frozen-2026-12-03`.
`m7i-flex.large` (1 core, 2 vCPU, Xeon Platinum 8488C), Qwen3-0.6B Q8_0,
prompts of exactly 128 / 512 / 2048 tokens, prefill tok/s, median of 3:

| Engine (2 threads) | 128 | 512 | 2048 |
|---|---:|---:|---:|
| asm-llm on Linux, VNNI (`--no-amx`) | 159 | 144 | 98 |
| asm-llm on Linux, AMX | 511 | 385 | 174 |
| **asm-llm on Linux, AMX + AMX-BF16 attention** | **506** | **487** | **345** |
| llama.cpp `llama-bench` (AMX), same instance type | 217 | 194 | 127 |
| asm-llm OS (unikernel), AMX, server-side via the HTTP API (154 / 538 / 2078 tokens) | 405 | 307 | 150 |

Qwen3-1.7B on Linux, 2 threads: 177 / 159 / 104 tok/s (VNNI 48 / 47 / 42,
llama.cpp 83 / 82 / 65). The kernel alone: ~238 vs ~71 GMAC/s for VNNI on
one core (`make test-amx`). Decode is unchanged (memory-bound).

### AMX-BF16 attention

With AMX matmuls, attention (AVX2, fp32, bit-identical to the decode path)
was about two thirds of a 2048-token prefill. On CPUs with AMX-BF16 and
AVX512-BF16 batched attention runs `attn_amx_group`: flash attention over
key blocks of 32 for a pair of query heads (one KV head) x 32 tokens, as 4
tiles of 16 query rows. S^T = K . Q^T on tiles (K rows as they are, Q^T
built once per job), so the online softmax is vertical (one lane per
query); P . V on tiles with V in key pairs; O in fp32, rescaled only in the
lanes whose max grew. The KV cache stays fp32 (decode is unchanged); each
key block is converted to bf16 once per job. `--no-amx-attn` (Linux) keeps
the AVX2 pass. `make test-attn-amx` checks the kernel against a double
reference (max error ~0.4% of max |out|); end to end, top-1 and 16 greedy
tokens match the AVX2 attention on all test prompts (logits differ by up to
~1.4, like the AMX matmul).

Same instance, same run (the 2048-token prompt is 2052 tokens), prefill
tok/s with AMX matmuls, `--no-amx-attn` -> AMX attention:

| | 128 | 512 | 2048 |
|---|---:|---:|---:|
| Qwen3-0.6B, 2 threads | 455 -> 506 | 327 -> 487 | 155 -> 345 |
| Qwen3-0.6B, 1 thread | 335 -> 350 | 264 -> 346 | 134 -> 284 |
| Qwen3-1.7B, 2 threads | 153 -> 164 | 140 -> 163 | 92 -> 141 |
| Qwen3-1.7B, 1 thread | 108 -> 108 | 101 -> 110 | 73 -> 103 |

The `--no-amx-attn` column is 5-10% below the AMX row of the table above
(another day, same instance type: `m7i-flex` hosts vary). llama.cpp (AMX
for the matmuls) is at 217 / 194 / 127.

Same token counts on both sides (the OS prefills its chat template too:
150 / 534 / 2074 new tokens), 2 threads, prefill in ms: Linux 333 / 1453 /
12505, the unikernel 371 / ~1700 / ~13400 (1 thread: Linux 478 / 1941 /
14860, unikernel 550 / 2250 / 16800). The unikernel is 7-17% slower here,
not faster; why is open (the host of an `m7i-flex` instance may cap its
CPU: CloudWatch shows flat 80.0% / 50.0% / 90.0% ceilings).

### Idle cores halt

The kernel used to spin on every vCPU forever (CloudWatch: 100% CPU on an
idle instance). Now an AP worker spins 2 ms for the next job, then halts
until a wake IPI; the BSP halts between requests until ENA's RX interrupt
(MSI-X; its table is in BAR 1, which the firmware leaves unassigned) or a
10 ms LAPIC timer (1 ms without a NIC interrupt, e.g. virtio-net). Idle
instance: 0.1-1.3% CPU. `idle=0` restores the spinning. EC2 `stop` presses
the ACPI power button: the kernel polls PWRBTN_STS and enters S5 (`\_S5`
is in an SSDT there), so a stop takes ~15 s instead of a forced stop after
~6 min.
A was measured on one instance via the Serial Console (`/clear` between runs),
B and C together on another one ([log](bench-linux-m7i-flex.large.txt)).

Reading the numbers:
- **B vs C (same OS, different engine):** decode is memory-bound and about
  equal (llm.asm +4.6%). Prefill is not like-for-like: llama.cpp batches the
  prompt (GEMM, AVX-512/AMX on Sapphire Rapids), llm.asm runs token-by-token
  (GEMV, AVX2), hence 5.6x.
- **A vs B (same code, with vs without Linux):** A's median decode is +37%
  and prefill +52%, but this is **not conclusive yet**. A and B ran on
  different hosts of a burstable `-flex` type; A varied by +-12% between runs
  and its first boot (another host) gave 21.2 tok/s, about B's level, while B
  was stable to +-0.2%. A clean comparison needs a non-flex type (`c7i.large`
  / `c7a.large`) and A/B interleaved on the same host class, several instances each.
- Plausible real effects, to be isolated: 2 MiB identity-mapped pages for
  weights and KV cache (no TLB misses, no page faults) and no scheduler ticks
  or interrupts on the compute cores; the README of Phase 2 reports ~10% from
  huge pages under KVM.

Rerun the Linux side without rebuilding: the saved AMI below has the tools
prebuilt in `/opt/bench`, so its user-data run skips apt and builds.

## Saved Linux benchmark AMI

`ami-02d299c66185291b5` (`asm-llm-linux-bench-20261127-213108`, us-west-2):
Ubuntu 24.04 + `/opt/bench/{llm.asm, llama.cpp b12819 build, Qwen3-0.6B-Q8_0.gguf}`.
One 12 GiB root snapshot (`snap-0acf172aaa9f15d9a`, ~3.5 GiB used), standard
tier: about $0.2/month. The EBS Snapshots Archive tier would be ~4x cheaper
per GB but has a 90-day minimum, a per-GB restore fee and a 24-72 h restore,
which does not pay off at this size:
`aws ec2 modify-snapshot-tier --snapshot-id snap-0acf172aaa9f15d9a --storage-tier archive`.

To reuse it, launch the AMI with `ec2/bench/linux-bench.sh` as user-data plus
the unikernel snapshot as a second volume (for `model.asmbin`), as
`ec2/bench-linux.sh launch` does with the stock Ubuntu AMI.

Rerun the Linux side: `ec2/bench-linux.sh launch && ec2/bench-linux.sh wait &&
ec2/bench-linux.sh results`.

## TCP/IP over ENA

```bash
IP=$(ec2/ec2.sh net-plan)            # subnet + free private IP; SG open to this host's /32 (tcp/7777, icmp)
make os os-disk MODEL=none CMDLINE="net=echo ip=$IP"     # 13 MiB model-free image
ec2/ec2.sh upload && ec2/ec2.sh register && NET=1 ec2/ec2.sh launch
ping <public-ip>; echo hi | nc -q 2 <public-ip> 7777    # echo server
make os-disk CMDLINE="net=chat ip=$IP"                  # same, with the model: chat over nc
ec2/ec2.sh cleanup                                       # also deletes the security group
```

The image bakes the private IP into the kernel cmdline, and `launch` assigns
the same address to the instance, so no DHCP client is needed. Replies go to
the source MAC of each received frame (the VPC router), so no ARP resolver is
needed either; the stack only answers ARP for its own address.

What it took on `m7i-flex.large` (kernel log):

```text
[ena] found bdf=0x00002700 bar0=0xC8700000 bar2=0x00000002A2000000 ver=0x0000000A
[ena] features=0x942059F6 mtu=0x00002400
[ena] llq=00000001
[ena] queues up (TX 32, RX 32)
[net] nic=ena mac=02:ff:e6:e0:5c:19 ip=172.31.16.100 tcp=7777
```

- ENA is on **bus 0x27**, behind several levels of Amazon PCIe bridges
  (`1D0F:0200`); a bus-0 scan does not find it.
- The firmware **leaves the ENA BARs unassigned** (BAR0 = 0, BAR2 = 64-bit
  prefetchable at 0): the kernel places them at the start of the parent
  bridge's memory window (`0xC8700000`) and prefetchable window
  (`0x2_A2000000`, above 4 GiB).
- The driver follows the iPXE ENA driver's documented hardware quirks:
  host info page before CREATE_CQ, MSI-X vector `0xFFFFFFFF`, completions
  out of order, RX ring kept completely full (newer hardware hashes packets
  onto ring portions), and **LLQ for TX** (newer hardware requires it).
- Fatal errors halt instead of powering off (unless `shutdown=1`), otherwise
  the instance terminates itself and takes the console log with it.
- Results: ping 30 ms RTT; 1 MiB echoed byte-identically over the internet
  in ~3 s (64 KiB window); chat: prefill 62 tok/s (batched, vs 29 before),
  decode ~20 tok/s on 2 vCPUs.

## LLMP and N slots

LLMP (`02-baremetal-os/llmp.asm`, the spec is its header; client
`ec2/llmp.py`, stdlib only) is a request / reply protocol over UDP on
`port= + 1` (7778), next to HTTP on the same model:

- one datagram type per step: `REQ` (body fragments, in order) -> `RACK`;
  the server streams `OUT` (raw text from the last `ACK`, up to 8 x 1400 B,
  resent on a 200 ms RTO), the client `ACK`s what it has (it may move back to
  resume), `END` carries the reason and usage, `CANCEL` stops it;
- a request is named by a random 128-bit id: idempotent `REQ`, the reply
  follows whoever sends the id last (roaming, resume), so the id is also the
  capability to read or cancel it;
- flow control: `credit` (free request entries) on every server packet,
  `BUSY` with a retry time estimated from the running requests' token rate;
  a 10 s lease drops a silent client.

Network vs model (`netsplit.py`, `m7i-flex.large`, client ~27 ms away):
one token costs 137 ms of model time either way, the rest is 56 ms over LLMP
vs 87 ms over HTTP (no handshake); streamed tokens arrive 47.2 ms apart for
47.0 ms of decode, jitter ~1 ms.

`slots=N` (1..16, default 1): each LLMP request runs in its own KV slot (a
block table from the shared pool plus the tokens its cache holds); a new
request takes the free slot whose cache shares the longest prefix with its
prompt. Each serve-loop iteration does one prefill chunk (<= 128 tokens,
round robin) and one decode step of all decoding slots,
`transformer_decode_batch`: the weights are streamed once for B tokens, each
at its own position with its own KV table, attention per token over its own
cache. HTTP requests run whole in a free slot.

Throughput (`slotbench.py`, 100 tokens per client, all at once):

| clients | m7i-flex.large tok/s | gain | QEMU, Ryzen 9 7900, 4 vCPU tok/s | gain |
|---:|---:|---:|---:|---:|
| 1 | 20.5 | 1.0x | 73 | 1.0x |
| 2 | 20.5 | 1.0x | 67 | 0.9x |
| 4 | 37.9 | 1.8x | 125 | 1.7x |
| 8 | 65.6 | 3.2x | 213 | 2.9x |
| 16 | 102.4 | 5.0x | 327 | 4.5x |

With that kernel (b2d6868), against llama.cpp's `llama-server --parallel 16`
(continuous batching, b12819, same GGUF weights) on the same instance type,
same prompts and client (`ec2/httpbench.py`, `ec2/bench/llama-server.sh`), tok/s:

| clients | unikernel, LLMP, slots=16 | Linux, llama-server, HTTP |
|---:|---:|---:|
| 1 | 20.1 | 18.7 |
| 2 | 28.6 | 28.8 |
| 4 | 50.3 | 52.0 |
| 8 | 77.3 | 82.2 |
| 16 | 101.7 | 121.3 |

Even up to 4 clients; at 16 llama.cpp is 19% ahead (its step at B = 16 is
~119 ms vs ~122-139 here: attention and the per-row LM head, see below).
One run each, flex instances: a few % of noise.

Replies of 4 / 8 / 16 concurrent greedy requests are byte-identical to the
same requests one by one (`tests/qemu/slots_test.py`, QEMU and EC2) when the
prompts are cached the same way: a cold slot prefills the whole prompt (AMX
from 16 tokens) and a warm one a short tail (VNNI), and greedy text can
depend on that.

Where a decode step goes (rdtsc per phase, summed over the 28 layers, EC2):

| ms per step | QKV | attention | O | gate/up | down | LM head | total |
|---|---:|---:|---:|---:|---:|---:|---:|
| B = 8 (VNNI) | 17.7 | 12.3 | 9.6 | 26.4 | 13.7 | 23.2 | ~104 |
| B = 16 (AMX) | 17.6 | 25.0 | 9.9 | 26.3 | 12.9 | 22.7 | ~117 |

- The batched VNNI kernel (`q8r_vnni_range`) used to compute 16 tokens per
  pass whatever B was, so B = 2..16 cost the same and B = 2 gained nothing;
  it now takes a pass of 2, 4, 8 or 16 tokens (same bytes, `make test-q8r`).
  QEMU, step time: B = 2 29.8 -> 18.1 ms, B = 4 31.0 -> 22.8 ms, B = 8
  33.7 -> 29.8 ms (one token 13.8 ms); 2 clients 107 tok/s (1.5x), 4 166
  (2.4x). AMX at B = 16 is no faster than VNNI on 2 vCPU.
- Attention costs ~1.5 ms per sequence per step at ~100 tokens of context
  (f16 KV traffic) and grows with B and context; the LM head (~23 ms) is
  shared by all B.

## Model on its own volume (NVMe)

The boot image and the model are separate EBS snapshots: the AMI holds only
GRUB and the kernel (`MODEL=none`, uploaded in seconds, rebuilt per kernel
change), the model snapshot holds the `.asmbin` itself as a plain binary from
LBA 0 - no partition table, no file system - and is uploaded once per model.
`launch` attaches it as a second gp3 volume.

```bash
# the header's max_seq_len caps ctx= (exporter default 4096; Qwen3 is trained for 32K)
python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 \
    --out models/qwen3-0.6b-q8_0.asmbin --scale-dtype fp16 --max-seq-len 32768
MODEL=models/qwen3-0.6b-q8_0.asmbin ec2/ec2.sh model-upload   # once per model
make os os-disk MODEL=none CMDLINE="net=http ip=$IP ctx=8192"  # kernel only
ec2/ec2.sh upload && ec2/ec2.sh register && NET=1 ec2/ec2.sh launch
ec2/ec2.sh cleanup        # keeps the model snapshot; ec2/ec2.sh model-delete
```

When the boot loader passes no model, the kernel (`nvme.asm`) enables each
NVMe controller in turn (on Nitro every EBS volume is one, the boot volume
included), identifies namespace 1, reads LBA 0, and reads the first one that
starts with the `.asmbin` magic in full: polled admin + one I/O queue pair,
32 reads of up to 1 MiB (or MDTS) in flight via PRP lists, by DMA straight
into the model buffer; the size comes from the header. Other controllers are
disabled again. A volume restored from a snapshot is loaded lazily from S3,
so the first boot reads at the snapshot's hydration rate, a stopped and
restarted instance at gp3 speed.

## One AMI, configured per launch (DHCP + user-data)

Without `ip=` the kernel takes its address from the VPC's DHCP; with
`userdata=1` it reads the instance's user-data from IMDSv2 (PUT token, GET
`/latest/user-data`) and parses it as further cmdline options before the
model is loaded. So one image serves any subnet, context or thread count:

```bash
make os os-disk MODEL=none CMDLINE="net=http userdata=1"     # no ip=, no ctx=
ec2/ec2.sh upload && ec2/ec2.sh register
ec2/ec2.sh net-plan                                           # security group
NET=1 DHCP=1 USERDATA="ctx=8192 threads=2" ec2/ec2.sh launch
```

`launch` enables the metadata endpoint (IMDSv2 only, hop limit 1) only when
`USERDATA` is set. In QEMU, slirp can stand in for both: its DHCP server,
and a stub IMDS reached through `-netdev user,net=169.254.169.0/24,
host=169.254.169.2,dhcpstart=169.254.169.15,guestfwd=tcp:169.254.169.254:80-cmd:nc
127.0.0.1 18080`.

## Local testing

```bash
make os
tests/qemu/hw_matrix.sh                 # TSC / APIC / ACPI bring-up matrix (stub model)
tests/qemu/infer_compare.sh             # greedy tokens vs git REF: MB1, x2APIC, no PIT, UEFI disk, BIOS disk
tests/qemu/net_test.sh                  # virtio-net: 1 MiB echo, reconnects, chat over nc
tests/qemu/llmp_test.py                 # LLMP vs HTTP, loss up to 40%, resend, resume, busy, cancel, lease
tests/qemu/slots_test.py --slots 4      # slots=: batched replies byte-identical to one-by-one, BUSY, chunked prefill
# model from NVMe: the .asmbin padded to whole MiB as a raw drive, no -initrd
cp model.asmbin /tmp/m.img && truncate -s %1M /tmp/m.img
qemu-system-x86_64 -enable-kvm -cpu host -m 4G -smp 4 -kernel build/asm-llm-os.elf \
    -drive file=/tmp/m.img,if=none,id=m,format=raw,readonly=on -device nvme,drive=m,serial=m0 -nographic
make os-disk CMDLINE='prompt="Hello" shutdown=1' && make os-run-uefi SMP=4 RAM=8G
```

`make os-run-uefi` approximates Nitro: q35, OVMF, root disk on NVMe.

Known issue: the legacy BIOS path (SeaBIOS + GRUB i386-pc from an NVMe
disk) prints nothing with 3 GiB of RAM or more in QEMU, the same image
boots with 2 GiB; EC2 boots UEFI.

## Roadmap

- Rerun A/B on EC2 with batched prefill, on non-flex instances
  (`c7i.large` / `c7a.large`, paid plan) for stable numbers.
- Batched decode: KV int8
  (attention traffic), shared prefix blocks between slots.
- An HTTP -> LLMP gateway in front, so OpenAI clients get the batch.
- Network: HTTP keep-alive, window scaling, WC mapping of the LLQ BAR,
  authentication / TLS before exposing it beyond a single /32.
