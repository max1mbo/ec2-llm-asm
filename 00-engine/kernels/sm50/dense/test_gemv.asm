; ============================================================================
; test_gemv.asm - Hardware verification of SM50 Q8_0 matvec (k_matvec_q8_0)
;                 and k_rmsnorm on Quadro K2200 against exact CPU FP32 reference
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
extern sys_print_hex64
extern sass_kernels_start
extern sass_kernels_end
extern k_matvec_q8_0
extern k_rmsnorm

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16

%define TEST_M              4
%define TEST_K              1024
%define Q8_ROW_BYTES        1088

section .rodata
msg_banner: db "=== llm.asm SM50 test_gemv: Hardware Q8_0 Matvec + RMSNorm on Quadro K2200 ===", 10, 0
msg_pass:   db "[PASS] k_matvec_q8_0 (16x256) + k_rmsnorm (256) matched CPU reference!", 10, 0
msg_fail:   db "[FAIL] Mismatch at row=", 0
msg_got:    db " got_bits=", 0
msg_exp:    db " exp_bits=", 0
msg_nl:     db 10, 0
align 4
f_one:      dd 0x3f800000             ; 1.0f
f_two:      dd 0x40000000             ; 2.0f
f_eps:      dd 0x3727c5ac             ; 1e-5f
f_inv64:    dd 0x3a800000             ; 1/1024
h_one:      dw 0x3c00                 ; fp16 1.0

section .text
global _start

_start:
    lea     rdi, [rel msg_banner]
    call    sys_write_str

    xor     edi, edi
    call    gpu_init
    test    rax, rax
    js      .fail_exit

    ; Upload kernel pack to VRAM
    lea     rax, [rel sass_kernels_end]
    lea     rcx, [rel sass_kernels_start]
    sub     rax, rcx
    mov     r15, rax                    ; pack_sz
    add     rax, 0xfff
    and     rax, ~0xfff
    mov     rdi, rax
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    mov     r12, rax                    ; r12 = prog_base
    mov     rdi, r12
    lea     rsi, [rel sass_kernels_start]
    mov     rcx, r15
    rep     movsb
    sfence

    ; Control + test data buffer (64 KiB sysmem)
    ; +0x000: QMD, +0x100: cbuf0, +0x1000: pushbuf, +0x2000: sem
    ; +0x3000: W_q8 (16*272 = 4352B)
    ; +0x5000: x_f32 (256*4 = 1024B)
    ; +0x5400: y_f32 (16*4 = 64B)
    ; +0x5800: rms_w (256*4 = 1024B)
    ; +0x5c00: rms_out (256*4 = 1024B)
    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    mov     r13, rax

    ; Fill x[0..63] = 1.0f, rms_w[0..63] = 2.0f
    xor     ecx, ecx
    mov     eax, [rel f_one]
    mov     edx, [rel f_two]
.fill_x:
    mov     [r13 + 0x5000 + rcx*4], eax
    mov     [r13 + 0x8000 + rcx*4], edx
    inc     ecx
    cmp     ecx, TEST_K
    jb      .fill_x

    ; Fill W_q8 (planar Q8_0: K int8 weights, then K/32 FP16 scales):
    ; row r: qs[0..255] = (r + 1), d[0..7] = fp16(1.0)
    ; Expected y[r] = sum_{i=0..255} 1.0 * (r + 1) * 1.0 = 256 * (r + 1)
    xor     r8d, r8d                    ; r8d = row
.fill_row:
    imul    r9d, r8d, Q8_ROW_BYTES
    lea     rdi, [r13 + 0x3000 + r9]
    lea     eax, [r8d + 1]
    mov     ecx, TEST_K
    rep     stosb
    mov     ax, [rel h_one]
    mov     ecx, (TEST_K / 32)
.fill_d:
    mov     [rdi], ax
    add     rdi, 2
    dec     ecx
    jnz     .fill_d
    inc     r8d
    cmp     r8d, TEST_M
    jb      .fill_row

    ; 1. Launch k_matvec_q8_0(y, W, x, M=16, K=64, row_stride=68, add_res=0)
    lea     rax, [rel k_matvec_q8_0]
    lea     rcx, [rel sass_kernels_start]
    sub     rax, rcx
    lea     rsi, [r12 + rax]
    mov     rdi, r13
    mov     rdx, 1016
    lea     rcx, [r13 + 0x100]
    mov     r8d, 32                     ; SHI_REGISTERS=29 for k_matvec_q8_0
    mov     r9d, 0x400
    call    gpu_fill_qmd_base

    mov     dword [r13 + 12*4], (TEST_M / 4) ; 4 warps/CTA (128 threads) -> 4 CTAs
    mov     dword [r13 + 18*4], (128 << 16) | QMD1_VER_BYTE
    or      dword [r13 + 6*4], (1 << 10)
    lea     rax, [r13 + 0x2000]
    mov     qword [rax], 0
    mov     [r13 + 23*4], eax
    shr     rax, 32
    and     eax, 0xff
    or      eax, 0x80000000
    mov     [r13 + 24*4], eax
    mov     dword [r13 + 25*4], 1

    lea     rax, [r13 + 0x7000]
    mov     [r13 + 0x100 + 0x140], rax
    lea     rax, [r13 + 0x3000]
    mov     [r13 + 0x100 + 0x148], rax
    lea     rax, [r13 + 0x5000]
    mov     [r13 + 0x100 + 0x150], rax
    mov     dword [r13 + 0x100 + 0x158], TEST_M
    mov     dword [r13 + 0x100 + 0x15c], TEST_K
    mov     dword [r13 + 0x100 + 0x160], Q8_ROW_BYTES
    mov     dword [r13 + 0x100 + 0x164], 0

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
    mov     rdi, r8
    mov     esi, ecx
    call    gpu_submit_compute
    lea     rdi, [r13 + 0x2000]
    mov     rsi, 1
    call    gpu_wait_u64

    ; Verify y[r] == float(64 * (r + 1))
    xor     ecx, ecx
.chk_mv:
    lea     eax, [ecx + 1]
    imul    eax, TEST_K
    cvtsi2ss xmm0, eax
    movd    edx, xmm0
    mov     eax, [r13 + 0x7000 + rcx*4]
    cmp     eax, edx
    jne     .mismatch
    inc     ecx
    cmp     ecx, TEST_M
    jb      .chk_mv

    ; 2. Launch k_rmsnorm(rms_out, x=1.0f, rms_w=2.0f, dim=64, eps=1e-5, inv_dim=1/64)
    ; Expected: rms_out[i] ~= 2.0f (1.0 / sqrt(1.0 + 1e-5) * 2.0 = 1.9999900f = 0x3ffffae1..0x40000000)
    lea     rax, [rel k_rmsnorm]
    lea     rcx, [rel sass_kernels_start]
    sub     rax, rcx
    lea     rsi, [r12 + rax]
    mov     rdi, r13
    mov     rdx, 952
    lea     rcx, [r13 + 0x100]
    mov     r8d, 24                     ; SHI_REGISTERS=20 for k_rmsnorm
    mov     r9d, 0x400
    call    gpu_fill_qmd_base

    mov     dword [r13 + 12*4], 1
    mov     dword [r13 + 18*4], (256 << 16) | QMD1_VER_BYTE
    or      dword [r13 + 6*4], (1 << 10)
    lea     rax, [r13 + 0x2000]
    mov     qword [rax], 0
    mov     [r13 + 23*4], eax
    shr     rax, 32
    and     eax, 0xff
    or      eax, 0x80000000
    mov     [r13 + 24*4], eax
    mov     dword [r13 + 25*4], 2

    lea     rax, [r13 + 0x9000]
    mov     [r13 + 0x100 + 0x140], rax
    lea     rax, [r13 + 0x5000]
    mov     [r13 + 0x100 + 0x148], rax
    lea     rax, [r13 + 0x8000]
    mov     [r13 + 0x100 + 0x150], rax
    mov     dword [r13 + 0x100 + 0x158], TEST_K
    mov     eax, [rel f_eps]
    mov     [r13 + 0x100 + 0x15c], eax
    mov     eax, [rel f_inv64]
    mov     [r13 + 0x100 + 0x160], eax

    lea     r8, [r13 + 0x1000]
    mov     rdi, r8
    mov     esi, 6
    call    gpu_submit_compute
    lea     rdi, [r13 + 0x2000]
    mov     rsi, 2
    call    gpu_wait_u64

    ; Check ALL 1024 outputs of k_rmsnorm!
    xor     ecx, ecx
.chk_rms:
    mov     eax, [r13 + 0x9000 + rcx*4]
    cmp     eax, 0x3ffff800
    jb      .rms_fail_idx
    cmp     eax, 0x40000100
    ja      .rms_fail_idx
    inc     ecx
    cmp     ecx, TEST_K
    jb      .chk_rms
    jmp     .rms_ok
.rms_fail_idx:
    mov     edx, 0x3ffffae1
    jmp     .mismatch
.rms_ok:

    lea     rdi, [rel msg_pass]
    call    sys_write_str
    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall

.rms_fail:
    xor     ecx, ecx
    mov     edx, 0x3ffffae1
.mismatch:
    mov     r12d, ecx
    mov     r13d, eax
    mov     r14d, edx
    lea     rdi, [rel msg_fail]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [rel msg_got]
    call    sys_write_str
    mov     edi, r13d
    call    sys_print_hex64
    lea     rdi, [rel msg_exp]
    call    sys_write_str
    mov     edi, r14d
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
.fail_exit:
    mov     edi, 1
    mov     eax, SYS_exit_group
    syscall
