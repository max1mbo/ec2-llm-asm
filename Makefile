# --- Cross-platform toolchain detection ---
# Linux  : GNU binutils (ld, objcopy) supports all ELF and linker-script flags natively.
# macOS  : Apple ld/objcopy only targets Mach-O; use LLVM (ld.lld, llvm-objcopy) or mold.
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  LLVM_BIN := $(firstword \
    $(wildcard /opt/homebrew/opt/llvm/bin) \
    $(wildcard /usr/local/opt/llvm/bin) \
    $(wildcard /opt/local/libexec/llvm-devel/bin) \
    $(wildcard /opt/local/libexec/llvm-21/bin) \
    $(wildcard /opt/local/libexec/llvm-19/bin) \
    $(wildcard /opt/local/libexec/llvm-18/bin) \
    $(wildcard /opt/local/libexec/llvm-17/bin) \
    $(patsubst %/,%,$(dir $(shell command -v ld.lld 2>/dev/null))) \
  )
  OS_LD   := $(if $(LLVM_BIN),$(LLVM_BIN)/ld.lld,ld.lld)
  OBJCOPY := $(if $(LLVM_BIN),$(LLVM_BIN)/llvm-objcopy,llvm-objcopy)
  LD      := $(if $(shell command -v mold 2>/dev/null),mold,$(OS_LD))
else
  LD      := ld
  OBJCOPY := objcopy
  OS_LD   := ld
endif

NASM := nasm

LDFLAGS := --gc-sections -s -z noexecstack -z noseparate-code
BUILD   := build

# MODEL_ARCH selects the bare-metal kernel: qwen3 (default, .asmbin v1/v2, Qwen3-0.6B) or
# qwen35 (-DQWEN35=1, .asmbin v3, Qwen3.5-2B: DeltaNet + gated attention). `make os-qwen35` builds the latter.
MODEL_ARCH ?= qwen3
ifeq ($(MODEL_ARCH),qwen35)
OS_SUFFIX := -qwen35
MODEL     ?= models/qwen35-2b-q8_0-v3.asmbin
# the ~2 GB module needs a 4G guest
RAM       ?= 4G
endif

# Portable defaults (override on CLI, e.g. make inference FAST_Q8=0)
FAST_Q8 ?= 1
AVX1    ?= 0
# VNNI=0: no AVX512-VNNI batched-prefill kernel in the binaries (it is chosen
# at run time otherwise, so the default build also runs on CPUs without it)
VNNI    ?= 1
# AMX=0: omit the AMX prefill kernels (otherwise selected at run time).
AMX     ?= 1
# SSE2=1: x86-64 BASELINE build of the bare-metal OS only (`make os`): no AVX/AVX2/FMA/F16C/
# SSSE3 at all, so it runs on any x86-64 CPU (Core 2, Athlon 64/Phenom, ...). Implies
# FAST_Q8=1 and uses shared/matmul_sse2.asm. The Linux phases are not ported:
#   make BUILD=build-sse2 SSE2=1 os
SSE2    ?= 0
ifeq ($(SSE2),1)
FAST_Q8 := 1
MATMUL_SRC := matmul_sse2
ifeq ($(AVX1),1)
$(error SSE2=1 and AVX1=1 are different baselines; pick one)
endif
else
MATMUL_SRC := matmul
endif
# the qwen35 kernel's DeltaNet and attention paths are AVX2/FMA only
ifeq ($(MODEL_ARCH),qwen35)
ifneq ($(filter 1,$(SSE2) $(AVX1)),)
$(error MODEL_ARCH=qwen35 needs AVX2: build it without SSE2=1 or AVX1=1)
endif
endif
MODEL   ?= models/qwen3-0.6b-q8_0.asmbin
DATA    ?= data/tinyshakespeare.txt
SMP     ?= 16
RAM     ?= 2G
CMDLINE ?=
CHAT_SESSIONS ?= 1

ifneq ($(words $(CHAT_SESSIONS)),1)
$(error CHAT_SESSIONS must be one integer from 1 to 4)
endif
ifeq ($(filter 1 2 3 4,$(CHAT_SESSIONS)),)
$(error CHAT_SESSIONS must be an integer from 1 to 4)
endif

# Track compile-time toggles so changing them rebuilds cleanly.
FAST_Q8_STAMP := $(BUILD)/.cfg_q8_$(FAST_Q8)_avx1_$(AVX1)_sse2_$(SSE2)_vnni_$(VNNI)_amx_$(AMX)
CHAT_SESSIONS_STAMP := $(BUILD)/.chat_sessions_$(CHAT_SESSIONS)

# --- Shared x86-64 NASM modules ---
SHARED_DIR := shared
AFLAGS     := -f elf64 -DFAST_Q8=$(FAST_Q8) -DAVX1=$(AVX1) -DVNNI=$(VNNI) -DAMX=$(AMX) -I$(SHARED_DIR)/

# --- Phase 1: Qwen3-0.6B Linux Inference Engine (12 KB static ELF) ---
P1_DIR  := 01-qwen3-inference
TARGET  := $(BUILD)/asm-llm
TEST    := $(BUILD)/test_math
TEST_Q4 := $(BUILD)/test_q4
P1_MATMUL_OBJS := $(addprefix $(BUILD)/,matmul.o amx_matmul.o amx_attn.o)

P1_SHARED_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(P1_MATMUL_OBJS) \
	$(BUILD)/threads.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/pretok.o \
	$(BUILD)/transformer.o

P1_OBJS := $(P1_SHARED_OBJS) $(BUILD)/main.o

TEST_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(P1_MATMUL_OBJS) \
	$(BUILD)/test_math.o

TEST_Q4_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(P1_MATMUL_OBJS) \
	$(BUILD)/test_q4.o

# --- Phase 2: Bare-Metal Bootable LLM OS (22 KB Multiboot 1 kernel) ---
P2_DIR     := 02-baremetal-os
OS_BUILD   := $(BUILD)/os$(OS_SUFFIX)
OS_ELF64   := $(OS_BUILD)/asm-llm-os.elf64
OS_ELF     := $(BUILD)/asm-llm-os$(OS_SUFFIX).elf
OS_ISO     := $(BUILD)/asm-llm-os$(OS_SUFFIX).iso
OS_DISK    := $(BUILD)/asm-llm-os$(OS_SUFFIX).img
OVMF_CODE  ?= /usr/share/OVMF/OVMF_CODE_4M.fd
OVMF_VARS  ?= /usr/share/OVMF/OVMF_VARS_4M.fd
OS_AFLAGS  := -f elf64 -DBARE_METAL -DFAST_Q8=$(FAST_Q8) -DAVX1=$(AVX1) -DSSE2=$(SSE2) -DVNNI=$(VNNI) -DAMX=$(AMX) -DMAX_CHAT_SESSIONS=$(CHAT_SESSIONS) -I$(SHARED_DIR)/ -I$(P2_DIR)/
ifeq ($(MODEL_ARCH),qwen35)
OS_AFLAGS  += -DQWEN35=1
endif
OS_LDFLAGS := -m elf_x86_64 -T $(P2_DIR)/linker.ld --gc-sections -s -z max-page-size=0x1000 -z noexecstack

OS_OBJS := \
	$(OS_BUILD)/boot.o \
	$(OS_BUILD)/drivers.o \
	$(OS_BUILD)/fbcon.o \
	$(OS_BUILD)/runtime.o \
	$(OS_BUILD)/smp.o \
	$(OS_BUILD)/cpupm.o \
	$(OS_BUILD)/pci.o \
	$(OS_BUILD)/virtio_net.o \
	$(OS_BUILD)/ena.o \
	$(OS_BUILD)/net.o \
	$(OS_BUILD)/http.o \
	$(OS_BUILD)/nvme.o \
	$(OS_BUILD)/imds.o \
	$(OS_BUILD)/kernel.o \
	$(OS_BUILD)/math.o \
	$(OS_BUILD)/matmul.o \
	$(OS_BUILD)/amx_matmul.o \
	$(OS_BUILD)/amx_attn.o \
	$(OS_BUILD)/tokenizer.o \
	$(OS_BUILD)/pretok.o \
	$(OS_BUILD)/transformer.o \
	$(OS_BUILD)/ctxshift.o \
	$(OS_BUILD)/usb2ps2.o

# --- Phase 3: Pure x86-64 Mini-GPT Training & Inference Engine (32 KB ELF) ---
P3_DIR       := 03-minigpt-train
TRAIN_BUILD  := $(BUILD)/train
TRAIN_TARGET := $(BUILD)/asm-gpt-train
TRAIN_AFLAGS := -f elf64 -I$(SHARED_DIR)/ -I$(P3_DIR)/

TRAIN_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(TRAIN_BUILD)/sgemm.o \
	$(TRAIN_BUILD)/kernels.o \
	$(TRAIN_BUILD)/model.o \
	$(TRAIN_BUILD)/tui.o \
	$(TRAIN_BUILD)/main.o

.PHONY: all inference test-math test-q4 test-vnni check os os-qwen35 os-check os-iso os-iso-dual os-run isa-check train train-check check-all export-check qwen3-8b-check pretok-check clean os-disk os-run-uefi os-run-bios-disk

all: inference $(TEST) os train

# --- Phase 1 Targets ---
inference: $(TARGET)

test-math: $(TEST)

$(BUILD):
	mkdir -p $(BUILD)

$(FAST_Q8_STAMP): | $(BUILD)
	rm -f $(BUILD)/.cfg_* $(BUILD)/.fast_q8_* && touch $@

$(CHAT_SESSIONS_STAMP): | $(BUILD)
	rm -f $(BUILD)/.chat_sessions_* && touch $@

$(BUILD)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/main.o: $(P1_DIR)/main.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/pretok.o: $(SHARED_DIR)/unicode.inc
$(addprefix $(BUILD)/,matmul.o amx_matmul.o amx_attn.o threads.o transformer.o): $(SHARED_DIR)/amx.inc

$(BUILD)/test_math.o: $(P1_DIR)/test_math.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(TARGET): $(P1_OBJS)
	$(LD) $(LDFLAGS) $(P1_OBJS) -o $@

$(TEST): $(TEST_OBJS)
	$(LD) $(LDFLAGS) $(TEST_OBJS) -o $@

$(BUILD)/test_q4.o: $(P1_DIR)/test_q4.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD) q4-avx-guard
	$(NASM) $(AFLAGS) $< -o $@

$(TEST_Q4): $(TEST_Q4_OBJS) | q4-avx-guard
	$(LD) $(LDFLAGS) $(TEST_Q4_OBJS) -o $@

.PHONY: q4-avx-guard
q4-avx-guard:
	@test "$(AVX1)" != 1 -a "$(SSE2)" != 1 || { echo "test-q4 has no AVX1/SSE2 build (Q4 kernels need AVX2+FMA+F16C)" >&2; exit 2; }

test-q4: $(TEST_Q4)
	python3 scripts/test_q4.py --bin $(TEST_Q4)

# AVX512-VNNI batched matmul: bit-identical to the AVX2 kernel, + GMAC/s
# (needs a C compiler; skips itself on a CPU without AVX512-VNNI)
test-vnni: $(P1_MATMUL_OBJS)
	@test "$(VNNI)" != 0 -a "$(AVX1)" != 1 || { echo "test-vnni needs the VNNI kernel (not VNNI=0 / AVX1=1)" >&2; exit 2; }
	$(CC) -O2 -no-pie -Wl,--gc-sections -o $(BUILD)/matmul_vnni tests/kernels/matmul_vnni.c $^
	@for a in "64 1024 25" "33 1024 1" "7 2048 30" "4096 1024 25 28" "1024 3072 25 28" "256 12288 32"; do \
		$(BUILD)/matmul_vnni $$a || exit 1; done

.PHONY: test-amx test-attn-amx amx-test-guard
amx-test-guard:
	@test "$(AMX)" = 1 -a "$(VNNI)" = 1 -a "$(FAST_Q8)" = 1 -a "$(AVX1)" != 1 || { echo "AMX tests need AMX=1 VNNI=1 FAST_Q8=1 AVX1=0" >&2; exit 2; }

test-amx: $(P1_MATMUL_OBJS) | amx-test-guard
	$(CC) -O2 -no-pie -Wl,--gc-sections -o $(BUILD)/matmul_amx tests/kernels/matmul_amx.c $^ -lm
	@for a in "64 1024 37" "70 2048 1" "64 1152 17" "32 1024 33" "1024 1024 128 28" "1024 3072 128 28" "256 12288 128"; do \
		$(BUILD)/matmul_amx $$a || exit 1; done

test-attn-amx: $(P1_MATMUL_OBJS) | amx-test-guard
	$(CC) -O2 -no-pie -Wl,--gc-sections -o $(BUILD)/attn_amx tests/kernels/attn_amx.c $^ -lm
	@for a in "1 0" "8 0" "5 3" "32 0" "17 40" "32 31" "32 100" "9 1000" "32 2016"; do \
		$(BUILD)/attn_amx $$a || exit 1; done

check: $(TARGET)
	ls -la $(TARGET)
	file $(TARGET)
	readelf -d $(TARGET) || true
	wc -l $(SHARED_DIR)/*.asm $(SHARED_DIR)/*.inc $(P1_DIR)/*.asm

# --- Phase 2 Targets ---
$(OS_BUILD):
	mkdir -p $(OS_BUILD)

$(OS_BUILD)/%.o: $(P2_DIR)/%.asm $(P2_DIR)/os_constants.inc $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/fbcon.o: $(P2_DIR)/font8x8.inc

$(OS_BUILD)/kernel.o: $(CHAT_SESSIONS_STAMP)

$(OS_BUILD)/math.o: $(SHARED_DIR)/math.asm $(SHARED_DIR)/isa.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/matmul.o: $(SHARED_DIR)/$(MATMUL_SRC).asm $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/amx_matmul.o: $(SHARED_DIR)/amx_matmul.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/amx_attn.o: $(SHARED_DIR)/amx_attn.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(addprefix $(OS_BUILD)/,boot.o kernel.o smp.o matmul.o amx_matmul.o amx_attn.o transformer.o): $(SHARED_DIR)/amx.inc

$(OS_BUILD)/tokenizer.o: $(SHARED_DIR)/tokenizer.asm $(SHARED_DIR)/constants.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/pretok.o: $(SHARED_DIR)/pretok.asm $(SHARED_DIR)/unicode.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/ctxshift.o: $(SHARED_DIR)/ctxshift.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/usb2ps2.o: $(SHARED_DIR)/usb2ps2.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/transformer.o: $(SHARED_DIR)/transformer.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_ELF64): $(OS_OBJS) $(P2_DIR)/linker.ld
	$(OS_LD) $(OS_LDFLAGS) $(OS_OBJS) -o $@

$(OS_ELF): $(OS_ELF64)
	$(OBJCOPY) -O elf32-i386 $< $@

os: $(OS_ELF)

os-qwen35:
	$(MAKE) os MODEL_ARCH=qwen35

os-check: $(OS_ELF)
	ls -la $(OS_ELF)
	file $(OS_ELF)
	readelf -S $(OS_ELF)
	readelf -l $(OS_ELF)
	readelf -d $(OS_ELF) || true
	wc -l $(P2_DIR)/*.asm $(P2_DIR)/*.inc $(P2_DIR)/linker.ld

os-iso: $(OS_ELF)
	bash scripts/mkiso.sh "$(OS_ELF)" "$(MODEL)" "$(OS_ISO)" '$(CMDLINE)'

# Raw GPT disk image (UEFI + optional legacy BIOS GRUB, multiboot2) for EC2/EBS
os-disk: $(OS_ELF)
	bash scripts/mkdisk.sh "$(OS_ELF)" "$(MODEL)" "$(OS_DISK)" '$(CMDLINE)'

# Boot the disk image like an EC2 Nitro instance: OVMF UEFI, root disk on NVMe
os-run-uefi:
	cp $(OVMF_VARS) $(BUILD)/OVMF_VARS.fd
	qemu-system-x86_64 -enable-kvm -machine q35 -cpu host -m $(RAM) -smp $(SMP) \
		-drive if=pflash,format=raw,readonly=on,file=$(OVMF_CODE) \
		-drive if=pflash,format=raw,file=$(BUILD)/OVMF_VARS.fd \
		-drive file=$(OS_DISK),if=none,id=root,format=raw \
		-device nvme,drive=root,serial=asmllm0 \
		-nographic -no-reboot

# Boot the disk image with SeaBIOS (legacy BIOS; needs grub-pc-bin at build)
os-run-bios-disk:
	qemu-system-x86_64 -enable-kvm -machine q35 -cpu host -m $(RAM) -smp $(SMP) \
		-drive file=$(OS_DISK),if=none,id=root,format=raw \
		-device nvme,drive=root,serial=asmllm0 \
		-nographic -no-reboot

# Scan built binaries for instructions outside the selected baseline.
#   AVX1=1: Phase 1 + Phase 2 binaries against the AVX1 (Sandy Bridge) profile
#   SSE2=1: the Phase 2 kernel against the x86-64 SSE2 profile
# need-isa comes first, so a run without AVX1=1 / SSE2=1 stops before it rebuilds anything
ifeq ($(SSE2),1)
isa-check: need-isa $(OS_ELF)
	python3 scripts/check_isa.py --profile sse2 $(OS_ELF)
else
isa-check: need-isa $(TARGET) $(OS_ELF)
	python3 scripts/check_isa.py --profile avx1 $(TARGET) $(OS_ELF)
endif

.PHONY: need-isa
need-isa:
	@test "$(AVX1)" = 1 -o "$(SSE2)" = 1 || { echo "isa-check needs AVX1=1 or SSE2=1 (it scans the AVX1 / SSE2 binaries)" >&2; exit 2; }

# One ISO with a GRUB menu: MODEL on the default kernel (Qwen3) and MODEL2 on the qwen35 kernel
# (Qwen3.5-2B); needs a 4G+ VM
MODEL2  ?= models/qwen35-2b-q8_0-v3.asmbin
os-iso-dual:
	$(MAKE) os
	$(MAKE) os-qwen35
	KERNEL2=$(BUILD)/asm-llm-os-qwen35.elf MODEL2="$(MODEL2)" bash scripts/mkiso.sh $(BUILD)/asm-llm-os.elf "$(MODEL)" $(BUILD)/asm-llm-os-dual.iso '$(CMDLINE)'

os-run: $(OS_ELF)
	qemu-system-x86_64 -enable-kvm -cpu host -m $(RAM) -smp $(SMP) \
		-kernel $(OS_ELF) -initrd "$(MODEL)" \
		-append '$(CMDLINE)' -nographic

# --- Phase 3 Targets ---
$(TRAIN_BUILD):
	mkdir -p $(TRAIN_BUILD)

$(TRAIN_BUILD)/%.o: $(P3_DIR)/%.asm $(P3_DIR)/train_constants.inc $(SHARED_DIR)/constants.inc | $(TRAIN_BUILD)
	$(NASM) $(TRAIN_AFLAGS) $< -o $@

$(TRAIN_TARGET): $(TRAIN_OBJS)
	$(LD) $(LDFLAGS) $(TRAIN_OBJS) -o $@

train: $(TRAIN_TARGET)

# Phase 3 has its own AVX2 + FMA kernels; an AVX1 math.o would make a mixed, untested trainer
$(TRAIN_TARGET): | avx1-guard
.PHONY: avx1-guard
avx1-guard:
	@test "$(AVX1)" != 1 || { echo "Phase 3 (train) has no AVX1 build; build it without AVX1=1" >&2; exit 2; }

train-check: $(TRAIN_TARGET)
	ls -la $(TRAIN_TARGET)
	file $(TRAIN_TARGET)
	readelf -d $(TRAIN_TARGET) || true
	readelf -S $(TRAIN_TARGET)
	wc -l $(P3_DIR)/*.asm $(P3_DIR)/*.inc

check-all: check os-check train-check

# Compact Qwen3-8B shape/stride/untied-head contract; no large weights needed.
qwen3-8b-check:
	python3 scripts/test_qwen3_8b_geometry.py

# Exporter on fabricated checkpoints (no real weights): single file vs shards,
# tied lm_head.weight, untied lm_head (offset 112), engine loads the result.
export-check: $(TARGET) qwen3-8b-check
	python3 scripts/test_export.py --work $(BUILD)/export-test --engine $(TARGET)

# --pretok against the reference tokenizer (Hugging Face `tokenizers`; skipped
# without it) and the default against plain BPE, on a fabricated model.
pretok-check: $(TARGET)
	python3 scripts/test_pretok.py $(TARGET)

clean:
	rm -rf $(BUILD)
