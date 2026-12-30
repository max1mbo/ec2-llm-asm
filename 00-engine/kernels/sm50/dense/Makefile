# Pure x86-64 NASM engine for Maxwell SM50 (Quadro K2200)
NASM      := nasm
LD        := ld
SM86_DENSE := ../../sm86/dense
SHARED    := ../../../../shared
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I. -I$(SM86_DENSE) -I../../../runtime/http-server -I$(SHARED)
SSE2      ?= 0
NASMFLAGS += -DSSE2=$(SSE2)
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

.PHONY: all clean test-hello test-bw test-gemv test-sched

all: $(BUILD)/asm-llm-gpu $(BUILD)/test_hello $(BUILD)/test_bw $(BUILD)/test_gemv $(BUILD)/test_sched

OBJS := \
	$(BUILD)/sampling.o \
	$(BUILD)/nvrm_sm50.o \
	$(BUILD)/kernels_sm50.o \
	$(BUILD)/gguf_loader.o \
	$(BUILD)/tokenizer_gguf.o \
	$(BUILD)/gpu_model_sm50.o \
	$(BUILD)/main.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/pretok.o \
	$(BUILD)/math.o

$(BUILD)/sampling.o: $(SM86_DENSE)/sampling.asm | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gguf_loader.o: $(SM86_DENSE)/gguf_loader.asm $(SM86_DENSE)/gguf_consts.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tokenizer_gguf.o: $(SM86_DENSE)/tokenizer_gguf.asm $(SM86_DENSE)/pretokenizer.inc $(SM86_DENSE)/unicode_categories.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gpu_model_sm50.o: gpu_model_sm50.asm $(SM86_DENSE)/gguf_consts.inc nvrm_consts_sm50.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/main.o: $(SM86_DENSE)/main.asm $(SM86_DENSE)/prompt_file.inc $(SM86_DENSE)/chat_io.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/asm-llm-gpu: $(OBJS)
	$(LD) $(LDFLAGS) -o $@ $(OBJS)
	ls -lh $@

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/nvrm_sm50.o: nvrm_sm50.asm nvrm_consts_sm50.inc $(SM86_DENSE)/nvrm_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_hello.o: test_hello.asm hello_kernel_sm50.inc sass_sm50.inc nvrm_consts_sm50.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_hello: $(BUILD)/nvrm_sm50.o $(BUILD)/test_hello.o
	$(LD) $(LDFLAGS) -o $@ $^

$(BUILD)/test_bw.o: test_bw.asm sass_sm50.inc nvrm_consts_sm50.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_bw: $(BUILD)/nvrm_sm50.o $(BUILD)/test_bw.o
	$(LD) $(LDFLAGS) -o $@ $^

test-hello: $(BUILD)/test_hello
	$(BUILD)/test_hello

$(BUILD)/kernels_sm50.o: kernels_sm50.asm sass_sm50.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_gemv.o: test_gemv.asm sass_sm50.inc nvrm_consts_sm50.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_gemv: $(BUILD)/nvrm_sm50.o $(BUILD)/kernels_sm50.o $(BUILD)/test_gemv.o
	$(LD) $(LDFLAGS) -o $@ $^

$(BUILD)/test_sched.o: test_sched.asm sass_sm50.inc nvrm_consts_sm50.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_sched: $(BUILD)/nvrm_sm50.o $(BUILD)/test_sched.o
	$(LD) $(LDFLAGS) -o $@ $^

test-sched: $(BUILD)/test_sched
	$(BUILD)/test_sched

test-bw: $(BUILD)/test_bw
	$(BUILD)/test_bw

test-gemv: $(BUILD)/test_gemv
	$(BUILD)/test_gemv

clean:
	rm -rf $(BUILD)
