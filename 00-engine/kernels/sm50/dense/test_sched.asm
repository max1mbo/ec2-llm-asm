; ============================================================================
; test_sched.asm - measures when a fixed-latency result is visible on SM50
;
; For every stall 1..15 (0 means dual issue), with and without yield, one straight-line kernel asks:
;   guard: does @P0 on the next instruction see the ISETP before it?
;   bra:   does a @P0 BRA right after the ISETP see it?
;   alu:   does the next LOP see the MOV before it?
; Bit s of a mask is 1 when stall s was long enough. The kernel has no loop and
; no load: its only memory access is six stores into the control buffer.
; ============================================================================

bits 64
default rel

%include "nvrm_consts_sm50.inc"
%include "sass_sm50.inc"

extern gpu_init
extern gpu_alloc
extern gpu_submit_compute
extern gpu_fill_qmd_base
extern sys_write_str
extern sys_print_hex64

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16

section .rodata
align 32
k_sched:
; Let every earlier result land
%macro SETTLE 0
    %rep 3
        M_NOP 0x0007fb
    %endrep
%endmacro
; %1 = stall, %2 = no-yield bit, %3..%5 = result registers
%macro PROBE 5
    %assign %%sc (0x7e0 | ((%2) << 4) | (%1))
    M_MOV32I        R14, (1 << (%1)), 0x0007f6
    M_ISETP_EQ_AND  P0, PT, R0, RZ, PT, 0x0007ed    ; P0 = false
    SETTLE
    M_ISETP_EQ_AND  P0, PT, RZ, RZ, PT, %%sc        ; P0 = true
    M_IADD          %3, %3, R14, 0x0007f6, PRED_P0
    SETTLE
    M_ISETP_EQ_AND  P0, PT, R0, RZ, PT, 0x0007ed
    M_MOV           R12, R14, 0x0007f6
    SETTLE
    M_ISETP_EQ_AND  P0, PT, RZ, RZ, PT, %%sc
    M_BRA           %%taken, 0x0007ff, PRED_P0
    M_MOV           R12, RZ, 0x0007f6               ; stale P0: not taken
%%taken:
    SETTLE
    M_IADD          %4, %4, R12, 0x0007f6
    M_MOV           R13, RZ, 0x0007f6
    SETTLE
    M_MOV           R13, R14, %%sc
    M_IADD          %5, %5, R13, 0x0007f6
    SETTLE
%endmacro

    M_MOV_C0        R1, 0x20, 0x0007f6
    M_MOV32I        R0, 1, 0x0007f6
    %assign r 4
    %rep 6
        M_MOV       r, RZ, 0x0007f6
        %assign r r+1
    %endrep
    %assign s 1
    %rep 15
        PROBE s, 1, R4, R5, R6
        PROBE s, 0, R7, R8, R9
        %assign s s+1
    %endrep
    SETTLE
    M_MOV_C0        R2, 0x140, 0x0007f6
    M_MOV_C0        R3, 0x144, 0x0007f6
    SETTLE
    %assign r 4
    %rep 6
        M_STG_32    R2, (r - 4) * 4, r, 0x0007f5
        %assign r r+1
    %endrep
    M_EXIT          0x0007ff
    M_END_KERNEL
k_sched_end:

msg_head:   db "[test_sched] bit s = stall s is long enough", 10, 0
n0:         db "no-yield guard ", 0
n1:         db "no-yield bra   ", 0
n2:         db "no-yield alu   ", 0
n3:         db "yield    guard ", 0
n4:         db "yield    bra   ", 0
n5:         db "yield    alu   ", 0
msg_nl:     db 10, 0
msg_pass:   db "[PASS] stall 13 + yield is enough for predicates", 10, 0
msg_bad:    db "[FAIL] stall 13 + yield is too short for predicates", 10, 0
msg_time:   db "[FAIL] GPU did not finish in 2 s (check dmesg for Xid)", 10, 0
align 8
names:      dq n0, n1, n2, n3, n4, n5
ts_1ms:     dq 0, 1000000

section .text
global _start
_start:
    xor     edi, edi
    call    gpu_init
    test    rax, rax
    js      .fail

    mov     edi, (k_sched_end - k_sched + 0xfff) & ~0xfff
    mov     esi, (GPU_ALLOC_CPU | GPU_ALLOC_WC | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    mov     r13, rax                    ; r13 = code_va
    mov     rdi, rax
    lea     rsi, [rel k_sched]
    mov     ecx, k_sched_end - k_sched
    rep     movsb
    sfence

    mov     edi, 0x10000
    mov     esi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC)
    call    gpu_alloc
    mov     rbp, rax                    ; rbp = ctrl_va
    mov     rdi, rax
    xor     eax, eax
    mov     ecx, (0x10000 / 8)
    rep     stosq

    lea     rdi, [rbp + 0x6000]
    mov     rsi, r13
    mov     edx, 4096
    lea     rcx, [rbp + 0x6100]
    mov     r8d, 16
    mov     r9d, 0x400
    call    gpu_fill_qmd_base           ; grid and block are 1 x 1 x 1

    lea     rdi, [rbp + 0x6000]
    or      dword [rdi + 6*4], (1 << 10)
    lea     rax, [rbp + 0x5000]
    mov     [rdi + 23*4], eax
    shr     rax, 32
    and     eax, 0xff
    or      eax, 0x80000000
    mov     [rdi + 24*4], eax
    mov     dword [rdi + 25*4], 1
    lea     rax, [rbp + 0x2000]
    mov     [rdi + 0x100 + 0x140], rax

    lea     r8, [rbp + 0x7000]
    mov     dword [r8 + 0], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [r8 + 4], NVC7C0_INV_ALL_CACHES_VAL
    mov     dword [r8 + 8], NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    lea     rax, [rbp + 0x6000]
    shr     rax, 8
    mov     [r8 + 12], eax
    mov     dword [r8 + 16], NVM_HDR(1, NVB0C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [r8 + 20], 3
    mov     dword [r8 + 24], NVM_HDR(1, NVC7C0_WAIT_FOR_IDLE, 1)
    mov     dword [r8 + 28], 0
    sfence
    mov     rdi, r8
    mov     esi, 8
    call    gpu_submit_compute

    mov     r12d, 2000
.poll:
    cmp     dword [rbp + 0x5000], 1
    jae     .done
    lea     rdi, [rel ts_1ms]
    xor     esi, esi
    mov     eax, 35                     ; nanosleep
    syscall
    dec     r12d
    jnz     .poll
    lea     rdi, [rel msg_time]
    call    sys_write_str
    jmp     .fail
.done:
    lfence
    lea     rdi, [rel msg_head]
    call    sys_write_str
    xor     ebx, ebx
.print:
    lea     rax, [rel names]
    mov     rdi, [rax + rbx*8]
    call    sys_write_str
    mov     edi, [rbp + 0x2000 + rbx*4]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    inc     ebx
    cmp     ebx, 6
    jb      .print
    mov     eax, [rbp + 0x200c]
    and     eax, [rbp + 0x2010]
    lea     rdi, [rel msg_bad]
    test    eax, 1 << 13
    jz      .bad
    lea     rdi, [rel msg_pass]
    call    sys_write_str
    xor     edi, edi
    mov     eax, 231
    syscall
.bad:
    call    sys_write_str
.fail:
    mov     edi, 1
    mov     eax, 231
    syscall
