# Target profile: NVIDIA Maxwell GM107 (SM50)
# Supported SKUs: Quadro K2200 (13BA), GeForce GTX 750 Ti / 750.
# Mode: Linux Static ELF (zero libc, zero libcuda.so, NVIDIA 580.x NVRM/UVM).

TARGET_NAME       := nvidia-gm107
GPU_VENDOR        := nvidia
GPU_ISA           := sm50
SASS_ARCH         := SM50
GPU_DRIVER        := nvidia_gm107
BAREMETAL_DEFINES :=

# Maxwell GM107 Linux Static ELF standalone backend (00-engine/kernels/sm50/dense/)
UNPORTED_BINS     := qwen35 multi-arch asm-llm-gpu-os
SASS_DEPS          = $(BIN)/asm-llm-gpu
SASS_OBJECTS      := kernels/sm50/dense/build/kernels_sm50.o kernels/sm50/dense/build/nvrm_sm50.o
