; ============================================================================
; test_bw.asm - Quadro K2200 (SM50) GDDR5 & PCIe Bandwidth Benchmark
;               Pure x86-64 NASM + Hand-Assembled SM50 SASS (LDG.E.128/STG.E.128)
; ============================================================================

bits 64
default rel

%include "nvrm_consts_sm50.inc"
%include "sass_sm50.inc"

extern g_gpu
extern gpu_init
extern gpu_alloc
extern gpu_submit_compute
extern gpu_wait_u64
extern gpu_fill_qmd_base
extern sys_write_str
extern sys_print_u64

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16

%define COPY_BYTES          (64 << 20)  ; 64 MiB
%define COPY_VEC4S          (COPY_BYTES / 16)
%define NUM_ITERS           20

section .rodata
msg_banner: db "=== llm.asm SM50 test_bw: Quadro K2200 (GM107) GDDR5 / PCIe Benchmark ===", 10, 0
msg_vram:   db "VRAM->VRAM 64 MiB x20: ", 0
msg_h2d:    db "Sysmem->VRAM 64 MiB x20: ", 0
msg_ms:     db " ms  (", 0
msg_gbs:    db " GB/s)", 10, 0

align 32
; c[0x0][0x140] = dst (u64), c[0x0][0x148] = src (u64), c[0x0][0x150] = n_vec4 (u32)
sass_bw_copy:
    M_MOV_C0        R1, 0x20, 0x0007f6
    M_S2R           R0, SR_CTAID_X, 0x00071f
    M_S2R           R2, SR_TID_X, 0x00073f
    M_SHL           R0, R0, 8, 0x000ff6             ; wait SB0, stall=6
    M_IADD          R0, R0, R2, 0x0017f6            ; wait SB1, stall=6
    M_ISETP_GE_U32_AND_C0 P0, PT, R0, 0x150, PT, 0x0007ed
    M_EXIT          0x0007ff, PRED_P0
    M_SHR_U32       R3, R0, 28, 0x0007f6            ; stall=6
    M_ISCADD_CC_C0  R4, R0, 0x148, 4, 0x0007f6      ; stall=6
    M_IADD_X_C0     R5, R3, 0x14c, 0x0007f6         ; stall=6
    M_LDG_128       R8, R4, 0, 0x000715             ; wr=0
    M_ISCADD_CC_C0  R6, R0, 0x140, 4, 0x0007f6      ; stall=6
    M_IADD_X_C0     R7, R3, 0x144, 0x0007f6         ; stall=6
    M_STG_128       R6, 0, R8, 0x000ff5             ; wait SB0
    M_EXIT          0x0007ff
    M_END_KERNEL
sass_bw_copy_end:
%define SASS_BW_SIZE (sass_bw_copy_end - sass_bw_copy)

section .bss
ts0: resq 2
ts1: resq 2

section .text
global _start

; rdi = dst, rsi = src
run_copy_bench:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     [r13 + 0x100 + 0x140], rdi
    mov     [r13 + 0x100 + 0x148], rsi
    mov     dword [r13 + 0x100 + 0x150], COPY_VEC4S

    ; Warmup
    mov     qword [r13 + 0x2000], 0
    mov     dword [r13 + 25*4], 1
    lea     rdi, [r13 + 0x1000]
    mov     esi, 8
    call    gpu_submit_compute
    lea     rdi, [r13 + 0x2000]
    mov     rsi, 1
    call    gpu_wait_u64

    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [rel ts0]
    mov     eax, SYS_clock_gettime
    syscall

    mov     ebx, 1
.iter:
    mov     qword [r13 + 0x2000], 0
    mov     [r13 + 25*4], ebx
    sfence
    lea     rdi, [r13 + 0x1000]
    mov     esi, 8
    call    gpu_submit_compute
    lea     rdi, [r13 + 0x2000]
    mov     rsi, rbx
    call    gpu_wait_u64
    inc     ebx
    cmp     ebx, NUM_ITERS
    jle     .iter

    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [rel ts1]
    mov     eax, SYS_clock_gettime
    syscall

    ; ms = (ts1.sec - ts0.sec)*1000 + (ts1.ns - ts0.ns)/1e6
    mov     rax, [rel ts1]
    sub     rax, [rel ts0]
    imul    rax, 1000
    mov     rcx, [rel ts1 + 8]
    sub     rcx, [rel ts0 + 8]
    cqo
    mov     r8, 1000000
    idiv    r8
    add     rax, rcx
    test    rax, rax
    jnz     .nz
    mov     rax, 1
.nz:
    ; wait: rax = (ts1.sec-ts0.sec)*1000 + (ts1.ns-ts0.ns)/1e6
    mov     rax, [rel ts1]
    sub     rax, [rel ts0]
    imul    rax, 1000
    push    rax
    mov     rax, [rel ts1 + 8]
    sub     rax, [rel ts0 + 8]
    cqo
    mov     r8, 1000000
    idiv    r8
    pop     rcx
    add     rax, rcx
    cmp     rax, 1
    jge     .ms_ok
    mov     rax, 1
.ms_ok:
    mov     r14, rax
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_ms]
    call    sys_write_str
    ; GB/s (approx integer): (NUM_ITERS * 64 MiB * 2 for R+W) / ms ~ (20 * 128 * 1.07374) / ms
    ; Wait: 64 MiB = 0.067108864 GB. 20 * 2 * 0.067108864 * 1000 / ms = 2684 / ms
    mov     rax, 2684
    xor     edx, edx
    div     r14
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_gbs]
    call    sys_write_str

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

_start:
    lea     rdi, [rel msg_banner]
    call    sys_write_str
    xor     edi, edi
    call    gpu_init
    test    rax, rax
    js      .fail

    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    mov     r12, rax
    mov     rdi, r12
    lea     rsi, [rel sass_bw_copy]
    mov     rcx, SASS_BW_SIZE
    rep     movsb
    sfence

    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    mov     r13, rax

    mov     rdi, COPY_BYTES
    xor     esi, esi
    call    gpu_alloc
    mov     r14, rax                    ; VRAM dst
    mov     rdi, COPY_BYTES
    xor     esi, esi
    call    gpu_alloc
    mov     r15, rax                    ; VRAM src

    ; Fill QMD
    mov     rdi, r13
    mov     rsi, r12
    mov     rdx, SASS_BW_SIZE
    lea     rcx, [r13 + 0x100]
    mov     r8d, 16
    mov     r9d, 0x400
    call    gpu_fill_qmd_base
    mov     dword [r13 + 12*4], (COPY_VEC4S / 256)
    mov     dword [r13 + 18*4], (256 << 16) | QMD1_VER_BYTE
    or      dword [r13 + 6*4], (1 << 10)
    lea     rax, [r13 + 0x2000]
    mov     [r13 + 23*4], eax
    shr     rax, 32
    and     eax, 0xff
    or      eax, 0x80000000
    mov     [r13 + 24*4], eax

    ; Build pushbuf (8 dwords)
    lea     r8, [r13 + 0x1000]
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, r13
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVB0C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 3
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_WAIT_FOR_IDLE, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx

    lea     rdi, [rel msg_vram]
    call    sys_write_str
    mov     rdi, r14
    mov     rsi, r15
    call    run_copy_bench

    ; Sysmem -> VRAM
    mov     rdi, COPY_BYTES
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    mov     r15, rax
    lea     rdi, [rel msg_h2d]
    call    sys_write_str
    mov     rdi, r14
    mov     rsi, r15
    call    run_copy_bench

    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall
.fail:
    mov     edi, 1
    mov     eax, SYS_exit_group
    syscall
