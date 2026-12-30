# `kernels/sm50/dense/`: Maxwell GM107 (Quadro K2200)

Single-GPU Linux engine for `TARGET=nvidia-gm107`. It talks to `/dev/nvidia*`
directly (compute class `0xB0C0`, QMD v1.7) and is built with `nasm` and `ld`
only. Tested with the proprietary NVIDIA 580.196.11 driver.

| File | What it is |
| --- | --- |
| `nvrm_sm50.asm`, `nvrm_consts_sm50.inc` | NVRM/UVM driver: channel, memory, QMDs, shader-based DMA copy |
| `gpu_model_sm50.asm` | Qwen3 dense inference, one token per step, prompt included |
| `kernels_sm50.asm` | The eight inference kernels |
| `sass_sm50.inc` | NASM macros for Maxwell instructions and their 32-byte bundles |
| `test_hello.asm`, `test_bw.asm`, `test_gemv.asm` | Hardware tests: threads, copy bandwidth, mat-vec and RMSNorm |
| `test_sched.asm` | Measures on the card how long a stall each kind of result needs |

Everything else (GGUF loader, tokenizer, sampling, `main`) comes from
[`../../sm86/dense`](../../sm86/dense) and `shared/`. `main` still prints the
SM86 banner.

The inference kernels are [`../../sm37/kernels_sm37.ptx`](../../sm37/kernels_sm37.ptx)
compiled with CUDA 11.4 `ptxas -arch=sm_50` and transcribed word for word. The
kernels in the driver and in the tests are written by hand with the macros.

## Limits

- Qwen3 dense models with every matrix in Q8_0. Other quantizations, models
  with attention bias or without Q/K norms are refused with a message.
- Greedy decoding only; `--temp` above 0 is refused.
- The KV cache is FP32; `--kv-fp16` has no effect.
- The model and its KV cache must fit in VRAM; `--max-seq` sets the cache size.

## Build and check

```sh
make -C 00-engine TARGET=nvidia-gm107 TARGET_BIN=bin/nvidia-gm107 verify-static verify-sass
make -C 00-engine/kernels/sm50/dense test-hello test-bw test-gemv test-sched   # needs the card
00-engine/bin/nvidia-gm107/asm-llm-gpu -m Qwen3-0.6B-Q8_0.gguf -p "The capital of France is" --raw --temp 0 -n 48
```

If the GPU faults, the engine reports it after about 10 s and exits; the kernel
log has the Xid.
