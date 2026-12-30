; ============================================================================
; nvrm_sm50.asm - Pure x86-64 NASM NVIDIA Maxwell GM107 (SM50) Driver
;                 Zero libcuda.so. Zero libc. Talks directly to /dev/nvidia*.
;
; Reuses base NVRM/UVM constants from ../../sm86/dense/nvrm_consts.inc.
; ============================================================================

bits 64
default rel

%ifndef SSE2
%define SSE2 0
%endif

%include "nvrm_consts_sm50.inc"
%include "sass_sm50.inc"

; --- GPU Alloc Flags ---
%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_CONTIG    4
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16
%define GPU_ALLOC_CACHED    32

; --- Global GPU Context Struct (g_gpu) ---
%define GPU_FD_CTL          0
%define GPU_FD_UVM          4
%define GPU_FD_UVM2         8
%define GPU_FD_DEV          12
%define GPU_HROOT           16
%define GPU_HDEVICE         20
%define GPU_HSUBDEV         24
%define GPU_HVIRTMEM        28
%define GPU_HVASPACE        32
%define GPU_HCHGRP          36
%define GPU_HCTXSHARE       40
%define GPU_HCH_COMP        48
%define GPU_HOBJ_COMP       52
%define GPU_ALLOC_STEP      64
%define GPU_MINOR           72
%define GPU_DEV_INST        76
%define GPU_ID              80
%define GPU_LAST_ERR        84
%define GPU_COMP_USERD_MMIO 88      ; u64: mapped USERD MMIO for compute channel
%define GPU_GPFIFO_VA       96
%define GPU_GPFIFO_HMEM     104
%define GPU_COMP_PUT        112
%define GPU_LOW_VA_CUR      128
%define GPU_HIGH_VA_CUR     136
%define GPU_LMEM_VA         144
%define GPU_INIT_PB_VA      152
%define GPU_SEM_SEQ         160
%define GPU_UUID            168
%define GPU_FB_SIZE         184
%define GPU_CTX_SIZE        224

%define GPFIFO_NUM_ENTRIES  0x10000
%define GPFIFO_MASK         0x0ffff
%define GPFIFO_COMP_OFF     0x000000
%define GPFIFO_COMP_USERD   0x080000

section .rodata
str_dev_ctl:    db "/dev/nvidiactl", 0
str_dev_uvm:    db "/dev/nvidia-uvm", 0
str_dev_pfx:    db "/dev/nvidia", 0

align 32
sass_begin:
global k_dma_copy_u32
k_dma_copy_u32:
sass_dma_copy_u32:
    M_MOV_C0        R1, 0x20, 0x0007f6
    M_S2R           R0, SR_CTAID_X, 0x00071f
    M_S2R           R2, SR_TID_X, 0x00073f
    M_SHL           R0, R0, 7, 0x000ff6
    M_IADD          R0, R0, R2, 0x0017f6
    M_ISETP_GE_U32_AND_C0 P0, PT, R0, 0x150, PT, 0x0007ed
    M_EXIT          0x0007ff, PRED_P0
    M_SHR_U32       R3, R0, 30, 0x0007f6
    M_ISCADD_CC_C0  R4, R0, 0x148, 2, 0x0007f6
    M_IADD_X_C0     R5, R3, 0x14c, 0x0007f6
    M_LDG_32        R6, R4, 0, 0x000715
    M_ISCADD_CC_C0  R8, R0, 0x140, 2, 0x0007f6
    M_IADD_X_C0     R9, R3, 0x144, 0x0007f6
    M_STG_32        R8, 0, R6, 0x000ff5
    M_EXIT          0x0007ff
    M_END_KERNEL
sass_dma_copy_u32_end:
sass_end:
%define SASS_DMA_COPY_SIZE (sass_dma_copy_u32_end - sass_dma_copy_u32)

section .bss
alignb 64
global g_gpu
g_gpu:          resb GPU_CTX_SIZE
alignb 64
g_card_info:    resb CARDINFO_SIZE * 64
alignb 64
g_uvm_mapext:   resb UVM_MAPEXT_SIZE
alignb 64
g_tmp_params:   resb 512
global gpu_sm_count
gpu_sm_count:   resd 1
g_dev_path:     resb 32

section .text
global gpu_init
global gpu_alloc
global gpu_submit_compute
global gpu_wait_u64
global gpu_fill_qmd_base
global gpu_dma_copy
global sys_write_str
global sys_print_u64
global sys_print_hex64

zero_mem:
    push    rdi
    xor     eax, eax
    rep     stosb
    pop     rdi
    ret

open_rw:
    mov     rsi, rdi
    mov     rdi, AT_FDCWD
    mov     rdx, O_RDWR_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    ret

do_ioctl:
    mov     eax, SYS_ioctl
    syscall
    ret

open_gpu_dev_fd:
    push    rbx
    sub     rsp, 16
    lea     rdi, [rel g_dev_path]
    call    open_rw
    test    rax, rax
    js      .fail
    mov     rbx, rax
    lea     rcx, [rel g_gpu]
    mov     edx, [rcx + GPU_FD_CTL]
    mov     [rsp], edx
    mov     rdi, rbx
    mov     rsi, IOCTL_NV_REGISTER_FD
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .fail_close
    mov     rax, rbx
    add     rsp, 16
    pop     rbx
    ret
.fail_close:
    mov     rdi, rbx
    mov     eax, SYS_close
    syscall
    mov     rax, -1
.fail:
    add     rsp, 16
    pop     rbx
    ret

rm_alloc:
    push    rbx
    sub     rsp, NVOS21_SIZE
    mov     dword [rsp + NVOS21_HROOT], r8d
    mov     dword [rsp + NVOS21_HPARENT], edi
    mov     dword [rsp + NVOS21_HNEW], 0
    mov     dword [rsp + NVOS21_HCLASS], esi
    mov     qword [rsp + NVOS21_PPARMS], rdx
    mov     dword [rsp + NVOS21_PARMSSIZE], ecx
    mov     dword [rsp + NVOS21_STATUS], 0
    lea     rbx, [rel g_gpu]
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_ALLOC
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .err
    mov     eax, [rsp + NVOS21_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err
    mov     eax, [rsp + NVOS21_HNEW]
    add     rsp, NVOS21_SIZE
    pop     rbx
    ret
.err:
    xor     eax, eax
    add     rsp, NVOS21_SIZE
    pop     rbx
    ret

rm_control:
    push    rbx
    sub     rsp, NVOS54_SIZE
    lea     rbx, [rel g_gpu]
    mov     eax, [rbx + GPU_HROOT]
    mov     dword [rsp + NVOS54_HCLIENT], eax
    mov     dword [rsp + NVOS54_HOBJECT], edi
    mov     dword [rsp + NVOS54_CMD], esi
    mov     dword [rsp + NVOS54_FLAGS], 0
    mov     qword [rsp + NVOS54_PARAMS], rdx
    mov     dword [rsp + NVOS54_PARAMSSIZE], ecx
    mov     dword [rsp + NVOS54_STATUS], 0
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_CONTROL
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .err_sys
    mov     eax, [rsp + NVOS54_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    add     rsp, NVOS54_SIZE
    pop     rbx
    ret
.err_sys:
    mov     dword [rbx + GPU_LAST_ERR], eax
    mov     eax, -1
    add     rsp, NVOS54_SIZE
    pop     rbx
    ret

gpu_map_to_cpu:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, NVOS33FD_SIZE + 8
    mov     r12d, edi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15d, ecx

    test    r8d, r8d
    jnz     .open_ctl
    call    open_gpu_dev_fd
    jmp     .got_fd
.open_ctl:
    lea     rdi, [rel str_dev_ctl]
    call    open_rw
.got_fd:
    test    rax, rax
    js      .fail
    mov     ebx, eax

    mov     rdi, rsp
    mov     rcx, NVOS33FD_SIZE
    call    zero_mem

    lea     r9, [rel g_gpu]
    mov     eax, [r9 + GPU_HROOT]
    mov     [rsp + NVOS33_HCLIENT], eax
    mov     eax, [r9 + GPU_HDEVICE]
    mov     [rsp + NVOS33_HDEVICE], eax
    mov     [rsp + NVOS33_HMEMORY], r12d
    mov     qword [rsp + NVOS33_OFFSET], 0
    mov     [rsp + NVOS33_LENGTH], r13
    mov     [rsp + NVOS33_FLAGS], r15d
    mov     [rsp + NVOS33_FD], ebx

    mov     edi, [r9 + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_MAP_MEMORY
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .fail_close
    lea     r9, [rel g_gpu]
    mov     eax, [rsp + NVOS33_STATUS]
    mov     [r9 + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail_close

    mov     r10d, MAP_SHARED
    test    r14, r14
    jz      .do_mmap
    or      r10d, MAP_FIXED
.do_mmap:
    mov     rdi, r14
    mov     rsi, r13
    mov     edx, PROT_RW
    mov     r8d, ebx
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    push    rax
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    pop     rax
    test    rax, rax
    js      .fail
    jmp     .done
.fail_close:
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
.fail:
    mov     rax, -1
.done:
    add     rsp, NVOS33FD_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

alloc_va:
    lea     rcx, [rel g_gpu]
    test    edx, edx
    jnz     .low
    mov     rax, [rcx + GPU_HIGH_VA_CUR]
    dec     rsi
    add     rax, rsi
    not     rsi
    and     rax, rsi
    lea     r8, [rax + rdi]
    mov     [rcx + GPU_HIGH_VA_CUR], r8
    ret
.low:
    mov     rax, [rcx + GPU_LOW_VA_CUR]
    dec     rsi
    add     rax, rsi
    not     rsi
    and     rax, rsi
    lea     r8, [rax + rdi]
    mov     [rcx + GPU_LOW_VA_CUR], r8
    ret

gpu_alloc:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, NVMEMALLOC_SIZE + 72

    mov     r12, rdi
    mov     r13d, esi

    mov     r14, 0x1000                 ; Maxwell GM107: 4 KiB pages
.pg_ready:
    lea     rax, [r14 - 1]
    add     r12, rax
    not     rax
    and     r12, rax

    mov     edx, r13d
    and     edx, (GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    mov     rdi, r12
    mov     rsi, r14
    call    alloc_va
    mov     r15, rax

    mov     rdi, rsp
    mov     rcx, NVMEMALLOC_SIZE
    call    zero_mem

    lea     rbx, [rel g_gpu]
    mov     eax, [rbx + GPU_HROOT]
    mov     [rsp + NVMEMALLOC_OWNER], eax
    mov     dword [rsp + NVMEMALLOC_FORMAT], 6
    mov     [rsp + NVMEMALLOC_MEMSIZE], r12
    mov     [rsp + NVMEMALLOC_ALIGN], r14
    lea     rax, [r12 - 1]
    mov     [rsp + NVMEMALLOC_LIMIT], rax

    test    r13d, GPU_ALLOC_SYSMEM
    jnz     .setup_sysmem

    mov     dword [rsp + NVMEMALLOC_TYPE], NVOS32_TYPE_IMAGE
    mov     dword [rsp + NVMEMALLOC_FLAGS], NVOS32_FL_VRAM
    cmp     r14, (2 << 20)
    je      .vram_2m
    mov     eax, NVOS32_ATTR_VRAM_4K
    test    r13d, GPU_ALLOC_CONTIG
    jz      .vram_4k_set
    mov     eax, NVOS32_ATTR_VRAM_4K_C
.vram_4k_set:
    mov     dword [rsp + NVMEMALLOC_ATTR], eax
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_VRAM_4K
    jmp     .do_rm_alloc_mem
.vram_2m:
    mov     dword [rsp + NVMEMALLOC_ATTR], NVOS32_ATTR_VRAM_2M
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_VRAM_2M
.do_rm_alloc_mem:
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_LOCAL_USER
    jmp     .call_alloc_mem

.setup_sysmem:
    mov     dword [rsp + NVMEMALLOC_TYPE], NVOS32_TYPE_NOTIFIER
    mov     dword [rsp + NVMEMALLOC_FLAGS], NVOS32_FL_SYSMEM
    mov     dword [rsp + NVMEMALLOC_ATTR], NVOS32_ATTR_SYSMEM_4K
    test    r13d, GPU_ALLOC_CACHED
    jz      .sysmem_attr_ready
    or      dword [rsp + NVMEMALLOC_ATTR], 1 << 29
.sysmem_attr_ready:
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_SYSMEM_4K
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_SYSTEM

.call_alloc_mem:
    mov     rdx, rsp
    mov     ecx, NVMEMALLOC_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    mov     dword [rbx + GPU_ALLOC_STEP], 1
    call    rm_alloc
    test    eax, eax
    jz      .fail
    mov     ebp, eax

    test    r13d, GPU_ALLOC_CPU
    jz      .uvm_map
    mov     dword [rbx + GPU_ALLOC_STEP], 2
    mov     edi, ebp
    mov     rsi, r12
    mov     rdx, r15
    xor     ecx, ecx
    test    r13d, GPU_ALLOC_WC
    jz      .no_wc
    mov     ecx, NVOS33_FLAGS_WC
.no_wc:
    mov     r8d, r13d
    and     r8d, GPU_ALLOC_SYSMEM
    call    gpu_map_to_cpu
    cmp     rax, r15
    jne     .release_unmapped

.uvm_map:
    mov     dword [rbx + GPU_ALLOC_STEP], 3
    lea     rdi, [rsp + 128]
    mov     rcx, UVM_EXTRANGE_SIZE
    call    zero_mem
    mov     [rsp + 128 + UVM_EXTRANGE_BASE], r15
    mov     [rsp + 128 + UVM_EXTRANGE_LENGTH], r12
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_CREATE_EXTERNAL_RANGE
    lea     rdx, [rsp + 128]
    call    do_ioctl
    test    rax, rax
    js      .fail
    mov     eax, [rsp + 128 + UVM_EXTRANGE_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail

    mov     dword [rbx + GPU_ALLOC_STEP], 5

    lea     rdi, [rel g_uvm_mapext]
    mov     rcx, UVM_MAPEXT_SIZE
    call    zero_mem
    lea     rdi, [rel g_uvm_mapext]
    mov     [rdi + UVM_MAPEXT_BASE], r15
    mov     [rdi + UVM_MAPEXT_LENGTH], r12
    mov     rax, [rbx + GPU_UUID]
    mov     [rdi + UVM_MAPEXT_ATTRS], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdi + UVM_MAPEXT_ATTRS + 8], rax
    mov     dword [rdi + UVM_MAPEXT_ATTR_MTYPE], 1
    mov     qword [rdi + UVM_MAPEXT_ATTR_CNT], 1
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdi + UVM_MAPEXT_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdi + UVM_MAPEXT_HCLIENT], eax
    mov     [rdi + UVM_MAPEXT_HMEMORY], ebp

    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_MAP_EXTERNAL_ALLOCATION
    lea     rdx, [rel g_uvm_mapext]
    call    do_ioctl
    test    rax, rax
    js      .fail
    lea     rdi, [rel g_uvm_mapext]
    mov     eax, [rdi + UVM_MAPEXT_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail

    mov     rax, r15
    mov     edx, ebp
    jmp     .ret

.release_unmapped:
    mov     eax, [rbx + GPU_HROOT]
    mov     [rsp], eax
    mov     eax, [rbx + GPU_HDEVICE]
    mov     [rsp + 4], eax
    mov     [rsp + 8], ebp
    mov     dword [rsp + 12], 0
    mov     edi, [rbx + GPU_FD_CTL]
    mov     esi, IOCTL_NV_RM_FREE
    mov     rdx, rsp
    call    do_ioctl
.fail:
    xor     eax, eax
    xor     edx, edx
.ret:
    add     rsp, NVMEMALLOC_SIZE + 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; gpu_submit_compute(rdi = pushbuffer VA, rsi = dwords)
; Writes GP_ENTRY to ring and rings GP_PUT in mapped USERD MMIO
; ============================================================================
gpu_submit_compute:
    push    r9
    push    r10
    lea     r8, [rel g_gpu]
    mov     rcx, [r8 + GPU_COMP_PUT]
    mov     r9, rcx
    and     r9, GPFIFO_MASK
    mov     rax, rsi
    shl     rax, 42
    or      rax, rdi
    mov     r10, [r8 + GPU_GPFIFO_VA]
    mov     [r10 + r9*8 + GPFIFO_COMP_OFF], rax
    inc     rcx
    mov     [r8 + GPU_COMP_PUT], rcx
    and     ecx, GPFIFO_MASK
    sfence
    mov     dword [r10 + GPFIFO_COMP_USERD + USERD_GPPUT], ecx
    sfence
    mov     r11, [r8 + GPU_COMP_USERD_MMIO]
    mov     dword [r11 + USERD_GPPUT], ecx
    sfence
    pop     r10
    pop     r9
    ret

; gpu_wait_u64(rdi = semaphore, rsi = value): spin until qword [rdi] >= rsi.
; gpu_wait_u32(rdi = semaphore, esi = value): spin until dword [rdi] >= esi.
; After about 10 s the GPU has faulted: report it and exit, as a spin would never end.
; Clobbers rax only.
%define GPU_WAIT_SPINS      (1 << 20)       ; between two clock reads
%define GPU_WAIT_SECONDS    10
gpu_wait_u64:
    push    rcx
    push    rdx
    push    r8
    xor     r8d, r8d                    ; 0 = 64-bit wait
    jmp     gpu_wait_common

gpu_wait_u32:
    push    rcx
    push    rdx
    push    r8
    mov     r8d, 1                      ; 1 = 32-bit wait

gpu_wait_common:
    xor     edx, edx                    ; deadline in seconds, 0 = not set
    lfence
.arm:
    mov     ecx, GPU_WAIT_SPINS
.spin:
    test    r8d, r8d
    jnz     .poll_32
    mov     rax, [rdi]
    cmp     rax, rsi
    jae     .done
    jmp     .pause
.poll_32:
    mov     eax, [rdi]
    cmp     eax, esi
    jae     .done
.pause:
    pause
    dec     ecx
    jnz     .spin
    push    rdi
    push    rsi
    push    rdx
    push    r8
    push    r11
    sub     rsp, 16
    mov     edi, 1                      ; CLOCK_MONOTONIC
    mov     rsi, rsp
    mov     eax, 228                    ; clock_gettime
    syscall
    mov     rax, [rsp]
    add     rsp, 16
    pop     r11
    pop     r8
    pop     rdx
    pop     rsi
    pop     rdi
    test    rdx, rdx
    jnz     .check
    lea     rdx, [rax + GPU_WAIT_SECONDS]
.check:
    cmp     rax, rdx
    jbe     .arm
    mov     edi, 2
    lea     rsi, [rel msg_gpu_hang]
    mov     edx, msg_gpu_hang_len
    mov     eax, 1                      ; write
    syscall
    mov     edi, 1
    mov     eax, 231                    ; exit_group
    syscall
.done:
    lfence
    pop     r8
    pop     rdx
    pop     rcx
    ret

section .rodata
msg_gpu_hang:     db 10, "[sm50] GPU did not finish in 10 s; check the kernel log for Xid", 10
msg_gpu_hang_len  equ $ - msg_gpu_hang
section .text

gpu_dma_copy:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12, rdi                    ; dst
    mov     r13, rsi                    ; src
    mov     r14, rdx                    ; size_bytes
    test    r14, r14
    jz      .copy_done
    lea     rbx, [rel g_gpu]
    mov     r8, [rbx + GPU_INIT_PB_VA]  ; +0x9000: code, +0x9200: QMD, +0x9300: cbuf0, +0x8000: sem
    lea     r9, [r8 + 0x8000]
    inc     qword [rbx + GPU_SEM_SEQ]
    mov     r10, [rbx + GPU_SEM_SEQ]

    ; Fill QMD at r8 + 0x9200, cbuf0 at r8 + 0x9300
    lea     rdi, [r8 + 0x9200]
    lea     rsi, [r8 + 0x9000]
    mov     rdx, SASS_DMA_COPY_SIZE
    lea     rcx, [r8 + 0x9300]
    mov     r8d, 16
    mov     r9d, 0x400
    call    gpu_fill_qmd_base

    mov     r8, [rbx + GPU_INIT_PB_VA]
    lea     r9, [r8 + 0x8000]
    ; n_u32 = (size_bytes + 3) >> 2; grid = (n_u32 + 127) >> 7
    mov     rax, r14
    add     rax, 3
    shr     rax, 2
    mov     [r8 + 0x9300 + 0x150], eax
    add     rax, 127
    shr     rax, 7
    mov     [r8 + 0x9200 + 12*4], eax
    mov     dword [r8 + 0x9200 + 18*4], (128 << 16) | QMD1_VER_BYTE
    or      dword [r8 + 0x9200 + 6*4], (1 << 10)
    mov     [r8 + 0x9200 + 23*4], r9d
    mov     rax, r9
    shr     rax, 32
    and     eax, 0xff
    or      eax, 0x80000000
    mov     [r8 + 0x9200 + 24*4], eax
    mov     [r8 + 0x9200 + 25*4], r10d

    mov     [r8 + 0x9300 + 0x140], r12
    mov     [r8 + 0x9300 + 0x148], r13

    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    inc     ecx
    lea     rax, [r8 + 0x9200]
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

    mov     rdi, r8
    mov     rsi, rcx
    call    gpu_submit_compute

    mov     rdi, r9
    mov     esi, r10d
    call    gpu_wait_u32
.copy_done:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; gpu_fill_qmd_base(rdi = qmd_ptr, rsi = prog_va, rdx = prog_sz,
;                   rcx = cbuf0_va, r8d = regs_count, r9d = shmem_bytes)
; Initializes a 256-byte NVB0C0_QMDV01_07 struct.
; ============================================================================
gpu_fill_qmd_base:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rcx

    mov     rcx, 256
    call    zero_mem

    mov     dword [rbx + 4*4],  QMD_DW4_FLAGS
    mov     dword [rbx + 5*4],  QMD_DW5_INVALIDATE
    mov     dword [rbx + 11*4], 0x44014000  ; FE_SYSMEMBAR | L1_SYSMEMBAR | API_CALL_LIMIT | SAMPLER_INDEX

    ; dw8: PROGRAM_OFFSET = prog_va - GPU_LOW_VA_BASE
    mov     rax, rsi
    mov     rcx, GPU_LOW_VA_BASE
    sub     rax, rcx
    mov     [rbx + 8*4], eax

    ; Default grid = (1, 1, 1): dw12=WIDTH, dw13=HEIGHT[15:0] | DEPTH[31:16]
    mov     dword [rbx + 12*4], 1
    mov     dword [rbx + 13*4], 0x00010001
    mov     dword [rbx + 14*4], 0

    ; dw17: SHARED_MEMORY_SIZE[17:0] | MIN_SM_CFG[23:18]=2 (32KB) | MAX_SM_CFG[30:25]=2
    cmp     r9d, 0x400
    jae     .smem_ok
    mov     r9d, 0x400
.smem_ok:
    mov     ecx, r9d
    and     ecx, 0x3ffff
    mov     [rbx + 17*4], ecx

    ; dw18: QMD_VERSION=7 | QMD_MAJOR_VERSION=1 (0x17) | (block_x=1 << 16)
    mov     dword [rbx + 18*4], 0x00010017
    mov     dword [rbx + 19*4], 0x00010001

    ; dw20: CBUF0_VALID(1) | L1_CONFIGURATION(3 = 48KB at bits[31:29])
    mov     dword [rbx + 20*4], 0x60000001

    ; dw29, dw30: CONSTANT_BUFFER_0 in QMDV01_07 (addr = cbuf0_va, size = 0x300 bytes at bits[31:15])
    mov     [rbx + 29*4], r12d
    mov     rax, r12
    shr     rax, 32
    and     eax, 0xff
    or      eax, (1 << 14) | (0x300 << 15)
    mov     [rbx + 30*4], eax

    ; dw45: BARRIER_COUNT=1 (bit 27)
    mov     dword [rbx + 45*4], (1 << 27)

    ; dw46: REGISTER_COUNT[31:24]
    mov     ecx, r8d
    and     ecx, 0xff
    shl     ecx, 24
    mov     [rbx + 46*4], ecx

    ; dw47: SASS_VERSION[31:24] = 0x50
    mov     dword [rbx + 47*4], (0x50 << 24)

    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; alloc_gpfifo_channel(edi = hObjError, rsi = gpfifo_off, rdx = userd_off) -> eax = hChannel
alloc_gpfifo_channel:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12d, edi
    mov     r13, rsi
    mov     r14, rdx
    lea     rbx, [rel g_gpu]

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCHAN_R595_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     [rdx + NVCHAN_HOBJ_ERR], r12d
    mov     eax, [rbx + GPU_GPFIFO_HMEM]
    mov     [rdx + NVCHAN_HOBJ_BUF], eax
    mov     [rdx + NVCHAN_R595_HUSERD_MEM], eax
    mov     rax, [rbx + GPU_GPFIFO_VA]
    add     rax, r13
    mov     [rdx + NVCHAN_GPFIFO_OFF], rax
    mov     dword [rdx + NVCHAN_GPFIFO_ENT], GPFIFO_NUM_ENTRIES
    mov     eax, [rbx + GPU_HCTXSHARE]
    mov     [rdx + NVCHAN_HCTXSHARE], eax
    mov     [rdx + NVCHAN_R595_USERD_OFF], r14

    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, MAXWELL_CHANNEL_GPFIFO_A
    mov     ecx, NVCHAN_R595_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jnz     .done
    ; Fallback to KEPLER_CHANNEL_GPFIFO_A (0xA06F)
    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, KEPLER_CHANNEL_GPFIFO_A
    lea     rdx, [rel g_tmp_params]
    mov     ecx, NVCHAN_R595_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
.done:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; gpu_init(rdi = gpu_index) -> rax = 0 on success, negative error step on fail
; ============================================================================
gpu_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     r12d, edi
    lea     rbx, [rel g_gpu]
    mov     rdi, rbx
    mov     rcx, GPU_CTX_SIZE
    call    zero_mem

    mov     rax, GPU_LOW_VA_BASE
    mov     [rbx + GPU_LOW_VA_CUR], rax
    mov     rax, GPU_HIGH_VA_BASE
    mov     [rbx + GPU_HIGH_VA_CUR], rax

    lea     rdi, [rel str_dev_ctl]
    call    open_rw
    test    rax, rax
    js      .err1
    mov     [rbx + GPU_FD_CTL], eax

    lea     rdi, [rel str_dev_uvm]
    call    open_rw
    test    rax, rax
    js      .err2
    mov     [rbx + GPU_FD_UVM], eax

    lea     rdi, [rel str_dev_uvm]
    call    open_rw
    test    rax, rax
    js      .err3
    mov     [rbx + GPU_FD_UVM2], eax

    xor     edi, edi
    mov     esi, NV01_ROOT_CLIENT
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    rm_alloc
    test    eax, eax
    jz      .err4
    mov     [rbx + GPU_HROOT], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_INIT_SIZE
    call    zero_mem
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_INITIALIZE
    lea     rdx, [rel g_tmp_params]
    call    do_ioctl
    test    rax, rax
    js      .err5
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_INIT_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err5

    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_FD_UVM]
    mov     [rdx + UVM_MM_INIT_FD], eax
    mov     dword [rdx + UVM_MM_INIT_STATUS], 0
    mov     edi, [rbx + GPU_FD_UVM2]
    mov     rsi, IOCTL_UVM_MM_INITIALIZE
    call    do_ioctl

    lea     rdi, [rel g_card_info]
    mov     rcx, CARDINFO_SIZE * 64
    call    zero_mem
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_CARD_INFO
    lea     rdx, [rel g_card_info]
    call    do_ioctl
    test    rax, rax
    js      .err6

.select_card:
    lea     rsi, [rel g_card_info]
    mov     ecx, 64
    mov     r8, -1
    xor     edi, edi
.scan_cards:
    cmp     byte [rsi + CARDINFO_VALID], 0
    je      .next_card
    mov     eax, [rsi + CARDINFO_PCI_DOMAIN]
    shl     rax, 24
    mov     edx, [rsi + CARDINFO_PCI_BUS]
    bswap   edx
    shr     edx, 8
    or      rax, rdx
    cmp     rax, r8
    cmovb   rdi, rsi
    cmovb   r8, rax
.next_card:
    add     rsi, CARDINFO_SIZE
    dec     ecx
    jnz     .scan_cards
    test    rdi, rdi
    jz      .err7
    mov     rsi, rdi
    test    r12d, r12d
    jz      .found_card
    mov     byte [rdi + CARDINFO_VALID], 0
    dec     r12d
    jmp     .select_card

.found_card:
    mov     eax, [rsi + CARDINFO_GPU_ID]
    mov     [rbx + GPU_ID], eax
    mov     eax, [rsi + CARDINFO_MINOR]
    mov     [rbx + GPU_MINOR], eax
    mov     rax, [rsi + CARDINFO_FB_SIZE]
    mov     [rbx + GPU_FB_SIZE], rax

    lea     rdi, [rel g_dev_path]
    lea     rsi, [rel str_dev_pfx]
    mov     rcx, 11
    rep     movsb
    mov     eax, [rbx + GPU_MINOR]
    cmp     eax, 10
    jb      .one_digit
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    stosb
    mov     al, dl
.one_digit:
    add     al, '0'
    stosb
    mov     byte [rdi], 0

    call    open_gpu_dev_fd
    test    rax, rax
    js      .err8
    mov     [rbx + GPU_FD_DEV], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, CTRL_IDINFO_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_ID]
    mov     [rdx + CTRL_IDINFO_GPUID], eax
    mov     edi, [rbx + GPU_HROOT]
    mov     esi, NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2
    mov     ecx, CTRL_IDINFO_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err9
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + CTRL_IDINFO_DEVINST]
    mov     [rbx + GPU_DEV_INST], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NV0080_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_DEV_INST]
    mov     [rdx + NV0080_DEVICE_ID], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + NV0080_HCLIENT_SHARE], eax
    mov     dword [rdx + NV0080_VA_MODE], 2
    mov     edi, [rbx + GPU_HROOT]
    mov     esi, NV01_DEVICE_0
    mov     ecx, NV0080_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err10
    mov     [rbx + GPU_HDEVICE], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NV2080_SIZE
    call    zero_mem
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV20_SUBDEVICE_0
    lea     rdx, [rel g_tmp_params]
    mov     ecx, NV2080_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err11
    mov     [rbx + GPU_HSUBDEV], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVMEMVIRT_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, 0x000000ffffffffff
    mov     [rdx + NVMEMVIRT_LIMIT], rax
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_VIRTUAL
    mov     ecx, NVMEMVIRT_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err12
    mov     [rbx + GPU_HVIRTMEM], eax

    ; PERF_BOOST
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + CTRL_BOOST_FLAGS], PERF_BOOST_FLAGS
    mov     dword [rdx + CTRL_BOOST_DURATION], 0xffffffff
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_PERF_BOOST
    mov     ecx, CTRL_BOOST_SIZE
    call    rm_control

    ; Query SM count
    lea     rdi, [rel g_tmp_params]
    mov     rcx, 96
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx], 2
    lea     rax, [rdx + 64]
    mov     [rdx + 8], rax
    mov     dword [rdx + 64], 0x09
    mov     dword [rdx + 72], 0x20
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, 0x20801201
    mov     ecx, 32
    call    rm_control
    test    eax, eax
    jnz     .sm_done
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + 68]
    imul    eax, [rdx + 76]
    cmp     eax, 1024
    ja      .sm_done
    mov     [rel gpu_sm_count], eax
.sm_done:

    ; FERMI_VASPACE_A + UUID + UVM_REGISTER_GPU + UVM_REGISTER_GPU_VASPACE
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVVASPACE_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + NVVASPACE_FLAGS], VASPACE_FLAGS_UVM
    mov     rax, 0x000000fffb000000
    mov     [rdx + NVVASPACE_VASIZE], rax
    mov     qword [rdx + NVVASPACE_VABASE], 0x1000
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, FERMI_VASPACE_A
    mov     ecx, NVVASPACE_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err15
    mov     [rbx + GPU_HVASPACE], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, CTRL_GID_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + CTRL_GID_FLAGS], 2
    mov     dword [rdx + CTRL_GID_LENGTH], 16
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_GPU_GET_GID_INFO
    mov     ecx, CTRL_GID_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err16
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rdx + CTRL_GID_DATA]
    mov     [rbx + GPU_UUID], rax
    mov     rax, [rdx + CTRL_GID_DATA + 8]
    mov     [rbx + GPU_UUID + 8], rax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGGPU_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGGPU_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGGPU_UUID + 8], rax
    mov     dword [rdx + UVM_REGGPU_RMFD], -1
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_GPU
    call    do_ioctl
    test    rax, rax
    js      .err17
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGGPU_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err17

    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGVA_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGVA_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGVA_UUID + 8], rax
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdx + UVM_REGVA_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + UVM_REGVA_HCLIENT], eax
    mov     eax, [rbx + GPU_HVASPACE]
    mov     [rdx + UVM_REGVA_HVASPACE], eax
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_GPU_VASPACE
    call    do_ioctl
    test    rax, rax
    js      .err18
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGVA_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err18

    ; Channel group + ctxshare
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCHGRP_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + NVCHGRP_ENGINETYPE], ENGINE_TYPE_GRAPHICS
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, KEPLER_CHANNEL_GROUP_A
    mov     ecx, NVCHGRP_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err19
    mov     [rbx + GPU_HCHGRP], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCTXSHARE_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_HVASPACE]
    mov     [rdx + NVCTXSHARE_HVASPACE], eax
    mov     dword [rdx + NVCTXSHARE_FLAGS], CTXSHARE_FLAGS_ASYNC
    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, FERMI_CONTEXT_SHARE_A
    mov     ecx, NVCTXSHARE_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err20
    mov     [rbx + GPU_HCTXSHARE], eax

    ; GPFIFO rings (3 MiB contiguous VRAM)
    mov     rdi, (3 << 20)
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_CONTIG | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .err21
    mov     [rbx + GPU_GPFIFO_VA], rax
    mov     [rbx + GPU_GPFIFO_HMEM], edx

    ; Compute channel + MAXWELL_COMPUTE_A (0xB0C0) + map USERD
    mov     rdi, (4 << 20)
    mov     rsi, GPU_ALLOC_SYSMEM
    call    gpu_alloc
    test    rax, rax
    jz      .err22
    mov     r13d, edx

    mov     edi, r13d
    mov     esi, GPFIFO_COMP_OFF
    mov     edx, GPFIFO_COMP_USERD
    call    alloc_gpfifo_channel
    test    eax, eax
    jz      .err23
    mov     [rbx + GPU_HCH_COMP], eax

    ; Map Compute Channel USERD to CPU (512B MaxwellAControlGPFifo)
    mov     edi, eax
    mov     rsi, 0x200
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    gpu_map_to_cpu
    test    rax, rax
    js      .err24
    mov     [rbx + GPU_COMP_USERD_MMIO], rax

    mov     edi, [rbx + GPU_HCH_COMP]
    mov     esi, MAXWELL_COMPUTE_A
    xor     edx, edx
    xor     ecx, ecx
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err25
    mov     [rbx + GPU_HOBJ_COMP], eax

    ; UVM_REGISTER_CHANNEL for Compute channel
    mov     rdi, 0x4000000
    mov     rsi, 0x1000
    mov     edx, 1
    call    alloc_va
    mov     r14, rax
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGCH_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGCH_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGCH_UUID + 8], rax
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdx + UVM_REGCH_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + UVM_REGCH_HCLIENT], eax
    mov     eax, [rbx + GPU_HCH_COMP]
    mov     [rdx + UVM_REGCH_HCHAN], eax
    mov     [rdx + UVM_REGCH_BASE], r14
    mov     qword [rdx + UVM_REGCH_LENGTH], 0x4000000
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_CHANNEL
    call    do_ioctl
    test    rax, rax
    js      .err26
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGCH_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err26


    ; Schedule channel group (R580+ uses 3-byte params; R550/R570 uses 2-byte params)
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx], 1
    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE
    mov     ecx, CTRL_SCHED_ACTUAL_SIZE
    call    rm_control
    cmp     eax, NV_ERR_INVALID_ARGUMENT
    jne     .sched_done
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx], 1
    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE
    mov     ecx, 2
    call    rm_control
.sched_done:
    test    eax, eax
    jnz     .err32

    ; Local memory + init pushbuf
    mov     rdi, (16 << 20)
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err33
    mov     [rbx + GPU_LMEM_VA], rax

    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .err34
    mov     [rbx + GPU_INIT_PB_VA], rax
    mov     qword [rax + 0x8000], 0
    mov     qword [rbx + GPU_SEM_SEQ], 0
    ; Copy sass_dma_copy_u32 into GPU_INIT_PB_VA + 0x9000
    lea     rdi, [rax + 0x9000]
    lea     rsi, [rel sass_dma_copy_u32]
    mov     rcx, SASS_DMA_COPY_SIZE
    rep     movsb
    sfence

    ; Set up the compute object (0xB0C0). Its pushbuffer sits at +0x4000: the GPU
    ; may still be reading it when the first gpu_dma_copy writes its own at +0.
    lea     r8, [rax + 0x4000]
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SET_OBJECT, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], MAXWELL_COMPUTE_A
    inc     ecx

    ; SET_PROGRAM_REGION_A/B = GPU_LOW_VA_BASE
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVB0C0_SET_PROGRAM_REGION_A, 2)
    inc     ecx
    mov     rax, GPU_LOW_VA_BASE
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], (GPU_LOW_VA_BASE & 0xffffffff)
    inc     ecx

    ; Maxwell 32-bit memory windows: 0x0214 (SHARED) and 0x077c (LOCAL)
    mov     dword [r8 + rcx*4], NVM_HDR(1, 0x0214, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0x02000000
    inc     ecx

    mov     dword [r8 + rcx*4], NVM_HDR(1, 0x077c, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0x01000000
    inc     ecx

    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SET_SHADER_LOCAL_MEM_A, 2)
    inc     ecx
    mov     rax, [rbx + GPU_LMEM_VA]
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     eax, [rbx + GPU_LMEM_VA]
    mov     [r8 + rcx*4], eax
    inc     ecx

    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SET_SHADER_LOCAL_MEM_NT_A, 3)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], 0x40000
    inc     ecx
    mov     dword [r8 + rcx*4], 0xff
    inc     ecx

    mov     dword [r8 + rcx*4], NVM_HDR(1, 0x02f0, 3) ; SET_SHADER_LOCAL_MEM_THROTTLED_A/B/C
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], 0x40000
    inc     ecx
    mov     dword [r8 + rcx*4], 0xff
    inc     ecx

    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_WAIT_FOR_IDLE, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx

    mov     rdi, r8
    mov     rsi, rcx
    call    gpu_submit_compute


    xor     eax, eax
    jmp     .ret

.err1:  mov rax, -1
        jmp .ret
.err2:  mov rax, -2
        jmp .ret
.err3:  mov rax, -3
        jmp .ret
.err4:  mov rax, -4
        jmp .ret
.err5:  mov rax, -5
        jmp .ret
.err6:  mov rax, -6
        jmp .ret
.err7:  mov rax, -7
        jmp .ret
.err8:  mov rax, -8
        jmp .ret
.err9:  mov rax, -9
        jmp .ret
.err10: mov rax, -10
        jmp .ret
.err11: mov rax, -11
        jmp .ret
.err12: mov rax, -12
        jmp .ret
.err15: mov rax, -15
        jmp .ret
.err16: mov rax, -16
        jmp .ret
.err17: mov rax, -17
        jmp .ret
.err18: mov rax, -18
        jmp .ret
.err19: mov rax, -19
        jmp .ret
.err20: mov rax, -20
        jmp .ret
.err21: mov rax, -21
        jmp .ret
.err22: mov rax, -22
        jmp .ret
.err23: mov rax, -23
        jmp .ret
.err24: mov rax, -24
        jmp .ret
.err25: mov rax, -25
        jmp .ret
.err26: mov rax, -26
        jmp .ret
.err32: mov rax, -32
        jmp .ret
.err33: mov rax, -33
        jmp .ret
.err34: mov rax, -34
.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

sys_write_str:
    push    rdi
    xor     ecx, ecx
.len_lp:
    cmp     byte [rdi + rcx], 0
    je      .do_wr
    inc     rcx
    jmp     .len_lp
.do_wr:
    pop     rsi
    mov     rdx, rcx
    mov     edi, 1
    mov     eax, SYS_write
    syscall
    ret

sys_print_u64:
    sub     rsp, 32
    lea     rsi, [rsp + 31]
    mov     rax, rdi
    mov     ecx, 10
    xor     r8d, r8d
    test    rax, rax
    jnz     .lp
    mov     byte [rsi], '0'
    mov     r8d, 1
    jmp     .wr
.lp:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    mov     [rsi], dl
    dec     rsi
    inc     r8d
    test    rax, rax
    jnz     .lp
    inc     rsi
.wr:
    mov     edi, 1
    mov     rdx, r8
    mov     eax, SYS_write
    syscall
    add     rsp, 32
    ret

sys_print_hex64:
    sub     rsp, 32
    mov     byte [rsp], '0'
    mov     byte [rsp + 1], 'x'
    mov     rcx, 16
    mov     rax, rdi
.lp:
    mov     rdx, rax
    and     edx, 15
    cmp     edx, 10
    jb      .dig
    add     dl, 'a' - 10
    jmp     .st
.dig:
    add     dl, '0'
.st:
    mov     [rsp + rcx + 1], dl
    shr     rax, 4
    dec     rcx
    jnz     .lp
    mov     edi, 1
    mov     rsi, rsp
    mov     edx, 18
    mov     eax, SYS_write
    syscall
    add     rsp, 32
    ret
