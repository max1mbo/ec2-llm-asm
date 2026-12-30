; ============================================================================
; test_hello.asm - Proof-of-Life: Pure x86-64 NASM -> NVIDIA Quadro K2200 (SM50)
;                  Zero libc, Zero libcuda.so, Zero nvcc, Zero ptxas!
;
; Usage: ./test_hello [gpu_index]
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
extern gpu_dma_copy
extern sys_write_str
extern sys_print_u64
extern sys_print_hex64

%ifndef GPU_INDEX
%define GPU_INDEX           0
%endif

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_CONTIG    4
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16

section .rodata
msg_banner:      db "=== llm.asm SM50: Pure NASM + Hand-Assembled Maxwell SASS (0 libcuda) ===", 10, 0
msg_initok:      db "[OK] NVRM/UVM + GPFIFO(0xB06F) + Compute(0xB0C0 / SM50) + Copy(0xB0B5) online!", 10, 0
msg_initfl:      db "[FAIL] gpu_init failed with step=", 0
msg_rmstat:      db " rmStatus=", 0
msg_nl:          db 10, 0
msg_launch:      db "[..] Launching hand-assembled SM50 SASS kernel (256 threads) via QMDv1 + USERD...", 10, 0
msg_done:        db "[OK] GPU QMD semaphore signaled! Verifying 256 outputs from GPU VRAM...", 10, 0
msg_pass:        db "[PASS] ALL 256/256 GPU threads matched exact expected values! out[0]=", 0
msg_out255:      db " out[255]=", 0
msg_fail:        db "[FAIL] Mismatch at tid=", 0
msg_got:         db " got=", 0
msg_exp:         db " exp=", 0
msg_dmaok:       db "[PASS] DMA Copy Engine (0xB0B5) VRAM<->Sysmem roundtrip verified!", 10, 0

%include "hello_kernel_sm50.inc"

section .text
global _start

_start:
    mov     ebp, GPU_INDEX
    cmp     qword [rsp], 2
    jb      .gpu_idx_ready
    mov     rsi, [rsp + 16]
    xor     eax, eax
.parse_idx:
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .parse_done
    imul    eax, eax, 10
    add     eax, ecx
    inc     rsi
    jmp     .parse_idx
.parse_done:
    mov     ebp, eax
.gpu_idx_ready:
    lea     rdi, [rel msg_banner]
    call    sys_write_str

    mov     edi, ebp
    call    gpu_init
    test    rax, rax
    jns     .init_ok

    neg     rax
    sub     rsp, 8
    push    rax
    lea     rdi, [rel msg_initfl]
    call    sys_write_str
    pop     rdi
    add     rsp, 8
    call    sys_print_u64
    lea     rdi, [rel msg_rmstat]
    call    sys_write_str
    lea     rax, [rel g_gpu]
    mov     edi, [rax + 84]             ; GPU_LAST_ERR
    call    sys_print_hex64
    lea     rdi, [rel msg_rmstat]
    call    sys_write_str
    lea     rax, [rel g_gpu]
    mov     edi, [rax + 64]             ; GPU_ALLOC_STEP (substep)
    call    sys_print_u64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    mov     edi, 1
    mov     eax, SYS_exit_group
    syscall

.init_ok:
    lea     rdi, [rel msg_initok]
    call    sys_write_str

    ; Allocate VRAM buffer for SASS code (64KB, CPU WC mapped)
    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    mov     r12, rax                    ; r12 = prog_va

    mov     rdi, r12
    lea     rsi, [rel sass_hello_kernel]
    mov     rcx, SASS_HELLO_SIZE
    rep     movsb
    sfence

    ; Allocate 64KB VRAM buffer: QMD(0x000) + cbuf0(0x100) + pushbuf(0x1000) + sem(0x2000) + out_host(0x3000)
    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    mov     r13, rax

    ; Allocate 64KB Sysmem output buffer (coherent with GPU L2/sysmem)
    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    mov     r14, rax

    ; Build QMD v01_07 at r13 + 0x000, cbuf0 at r13 + 0x100
    mov     rdi, r13
    mov     rsi, r12
    mov     rdx, SASS_HELLO_SIZE
    lea     rcx, [r13 + 0x100]
    mov     r8d, 16
    mov     r9d, 0x400
    call    gpu_fill_qmd_base

    ; Grid = (1, 1, 1), Block = (256, 1, 1)
    mov     dword [r13 + 12*4], 1
    mov     dword [r13 + 18*4], (256 << 16) | QMD1_VER_BYTE

    ; Kernel arguments in cbuf0[0x140..0x14c] (SM50 standard ABI) -> test output at r13 + 0x3000
    lea     rax, [r13 + 0x3000]
    mov     [r13 + 0x100 + 0x140], rax
    mov     dword [r13 + 0x100 + 0x148], 0x1000

    ; Configure QMDV01_07 RELEASE0 semaphore at r13 + 0x2000 (32-bit 0xcafebabe)
    or      dword [r13 + 6*4], (1 << 10)        ; SEMAPHORE_RELEASE_ENABLE0 = MW(202:202) = dw6[10]
    lea     rax, [r13 + 0x2000]
    mov     qword [rax], 0
    mov     [r13 + 23*4], eax                   ; RELEASE0_ADDRESS_LOWER
    shr     rax, 32
    and     eax, 0xff
    or      eax, 0x80000000                     ; STRUCTURE_SIZE_ONE_WORD
    mov     [r13 + 24*4], eax                   ; RELEASE0_ADDRESS_UPPER
    mov     dword [r13 + 25*4], 0xcafebabe      ; RELEASE0_PAYLOAD

    ; Build Compute Pushbuffer at r13 + 0x1000
    lea     r8, [r13 + 0x1000]
    xor     ecx, ecx
    ; First test NVB0C0_SET_REPORT_SEMAPHORE_A (0x1b00) on subchannel 1 to r13 + 0x2010
    mov     dword [r8 + rcx*4], NVM_HDR(1, 0x1b00, 4)
    inc     ecx
    lea     rax, [r13 + 0x2010]
    mov     qword [rax], 0
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    lea     rax, [r13 + 0x2010]
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], 0xdeadbeef
    inc     ecx
    mov     dword [r8 + rcx*4], 0x10000000
    inc     ecx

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
    mov     dword [r8 + rcx*4], 3       ; INVALIDATE(1) | SCHEDULE(2)
    inc     ecx

    lea     rdi, [rel msg_launch]
    call    sys_write_str

    lea     rdi, [r13 + 0x1000]
    mov     esi, 11
    call    gpu_submit_compute

    ; Wait on QMD RELEASE0 semaphore (0xcafebabe)
    lea     rdi, [r13 + 0x2000]
    mov     rsi, 0xcafebabe
    call    gpu_wait_u64

    lea     rdi, [rel msg_done]
    call    sys_write_str

    lea     r8, [r13 + 0x3000]
    jmp     .do_verify
.do_verify:
    xor     ecx, ecx
.verify_lp:
    cmp     ecx, 256
    jae     .all_pass
    mov     eax, [r8 + rcx*4]
    lea     edx, [rcx + rcx*2 + 0x1000]
    cmp     eax, edx
    jne     .mismatch
    inc     ecx
    jmp     .verify_lp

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
    mov     edi, 1
    mov     eax, SYS_exit_group
    syscall

.all_pass:
    lea     rdi, [rel msg_pass]
    call    sys_write_str
    mov     edi, [r8]
    call    sys_print_hex64
    lea     rdi, [rel msg_out255]
    call    sys_write_str
    mov     edi, [r8 + 255*4]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall
