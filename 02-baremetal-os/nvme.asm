; ============================================================================
; os/nvme.asm — Polled NVMe driver: load the model from a raw block device
;
; The model volume carries the .asmbin as a plain binary from LBA 0 - no
; partition table, no file system (on EC2: an EBS snapshot made from the file
; itself). Its header has the magic and the file size, so nothing else is
; needed to read it.
;
;   nvme_load_model() -> rax = model base (page aligned), rdx = file size;
;                        rax = 0 if no NVMe namespace holds a model
;
; Every NVMe controller (PCI class 01:08:02; on Nitro each EBS volume is one)
; is enabled in turn, namespace 1 is identified and its LBA 0 read; the first
; one starting with the .asmbin magic is read whole, the others are disabled
; again (the boot volume among them). Admin queue + one I/O queue pair,
; interrupts off, up to QD reads in flight, each up to XFER_MAX bytes (or the
; controller's MDTS) through a PRP list, straight into the model buffer.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "os_constants.inc"

extern pci_cfg_read32
extern pci_cfg_read8
extern pci_assign_bar
extern pci_enable_mem_bm
extern pci_enable_bridges
extern pci_bar_sz
extern mmio_map
extern sys_mmap_anon
extern timer_ns
extern console_write_cstr
extern write_hex64_raw
extern write_u64

global nvme_load_model

%define PCI_MAX_BUS     256
%define NVME_CLASS      0x010802        ; mass storage / NVM / NVMe

; controller registers
%define R_CAP       0x00
%define R_CC        0x14
%define R_CSTS      0x1C
%define R_AQA       0x24
%define R_ASQ       0x28
%define R_ACQ       0x30
%define R_DB        0x1000

%define AQ_DEPTH    32                  ; admin queue entries
%define IOQ_DEPTH   64                  ; I/O queue entries
%define QD          32                  ; reads in flight (< IOQ_DEPTH)
%define XFER_MAX    (1 << 20)           ; bytes per read command (PRP list: <= 2 MiB)
%define PAGE        4096

%define ADMIN_TIMEOUT_NS 5000000000
%define IO_TIMEOUT_NS    60000000000    ; a lazily loaded EBS block can be slow
%define PROGRESS_BYTES   (256 << 20)    ; a dot per 256 MiB read

section .text

; ============================================================================
; nvme_load_model
; ============================================================================
nvme_load_model:
    push    rbx
    push    r12
    sub     rsp, 8
    call    pci_enable_bridges
    xor     ebx, ebx                    ; bdf
.scan:
    cmp     ebx, PCI_MAX_BUS << 8
    jae     .none
    mov     edi, ebx
    xor     esi, esi
    call    pci_cfg_read32
    cmp     ax, 0xFFFF
    je      .absent
    mov     edi, ebx
    mov     esi, 8
    call    pci_cfg_read32
    shr     eax, 8
    cmp     eax, NVME_CLASS
    jne     .next
    mov     edi, ebx
    call    nvme_try
    test    rax, rax
    jnz     .ret
    jmp     .next
.absent:
    test    ebx, 7                      ; function 0 absent: skip the device
    jnz     .inc
    add     ebx, 8
    jmp     .scan
.next:
    test    ebx, 7
    jnz     .inc
    mov     edi, ebx
    mov     esi, 0x0E
    call    pci_cfg_read8               ; header type: single function?
    test    al, 0x80
    jnz     .inc
    add     ebx, 8
    jmp     .scan
.inc:
    inc     ebx
    jmp     .scan
.none:
    lea     rdi, [rel m_none]
    call    console_write_cstr
    xor     eax, eax
    xor     edx, edx
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; nvme_try(bdf edi) -> rax = model base, rdx = size; rax = 0 if this
; controller has no model (it is disabled again)
; ----------------------------------------------------------------------------
nvme_try:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     ebx, edi
    lea     rdi, [rel m_ctrl]
    call    console_write_cstr
    mov     edi, ebx
    call    write_hex64_raw

    mov     edi, ebx
    xor     esi, esi
    call    pci_assign_bar
    mov     edi, ebx
    call    pci_enable_mem_bm
    mov     edi, ebx
    xor     esi, esi
    call    pci_bar_sz
    test    rax, rax
    jz      .fail_bar
    mov     [rel nv_bar], rax
    mov     rdi, rax
    mov     rsi, rdx
    xor     edx, edx
    call    mmio_map                    ; registers: UC

    call    ctrl_enable
    test    eax, eax
    jnz     .fail_enable

    ; Identify controller: MDTS -> bytes per command
    mov     edi, 0x06
    xor     esi, esi
    lea     rdx, [rel ident]
    mov     ecx, 1                      ; CNS 1
    xor     r8d, r8d
    call    admin_cmd
    test    eax, eax
    jnz     .fail_cmd
    mov     qword [rel nv_xfer], XFER_MAX
    movzx   ecx, byte [rel ident + 77]  ; MDTS: 2^n minimum pages, 0 = no limit
    test    ecx, ecx
    jz      .xfer_ok
    mov     eax, PAGE
    shl     rax, cl
    cmp     rax, XFER_MAX
    jae     .xfer_ok
    mov     [rel nv_xfer], rax
.xfer_ok:
    ; Identify namespace 1: size and LBA size
    mov     edi, 0x06
    mov     esi, 1
    lea     rdx, [rel ident]
    xor     ecx, ecx                    ; CNS 0
    xor     r8d, r8d
    call    admin_cmd
    test    eax, eax
    jnz     .fail_cmd
    mov     rax, [rel ident]            ; NSZE (LBAs)
    mov     [rel nv_nsze], rax
    movzx   eax, byte [rel ident + 26]  ; FLBAS
    and     eax, 15
    lea     rcx, [rel ident]
    movzx   ecx, byte [rcx + 128 + rax*4 + 2] ; LBADS
    cmp     ecx, 9
    jb      .fail_ns
    cmp     ecx, 12
    ja      .fail_ns                    ; LBA larger than a page: not handled
    mov     [rel nv_lbads], ecx

    ; I/O completion queue 1, then submission queue 1 (physically contiguous,
    ; polled: no interrupt)
    mov     edi, 0x05
    xor     esi, esi
    lea     rdx, [rel iocq]
    mov     ecx, ((IOQ_DEPTH - 1) << 16) | 1
    mov     r8d, 1                      ; PC
    call    admin_cmd
    test    eax, eax
    jnz     .fail_cmd
    mov     edi, 0x01
    xor     esi, esi
    lea     rdx, [rel iosq]
    mov     ecx, ((IOQ_DEPTH - 1) << 16) | 1
    mov     r8d, (1 << 16) | 1          ; CQID 1, PC
    call    admin_cmd
    test    eax, eax
    jnz     .fail_cmd
    mov     dword [rel io_sq_tail], 0
    mov     dword [rel io_cq_head], 0
    mov     byte [rel io_phase], 1

    ; LBA 0 -> ident: the .asmbin header?
    lea     rdi, [rel ident]
    mov     esi, PAGE
    call    read_small
    test    eax, eax
    jnz     .fail_cmd
    cmp     dword [rel ident + HDR_MAGIC], ASMBIN_MAGIC
    jne     .no_model
    mov     r12, [rel ident + HDR_FILE_SIZE]
    cmp     r12, 128
    jb      .no_model
    ; the namespace must hold the whole file
    mov     ecx, [rel nv_lbads]
    mov     rax, [rel nv_nsze]
    shl     rax, cl
    cmp     rax, r12
    jb      .short_ns

    lea     rdi, [rel m_model]
    call    console_write_cstr
    mov     edi, 1
    mov     rsi, r12
    shr     rsi, 20
    call    write_u64
    lea     rdi, [rel m_mib]
    call    console_write_cstr

    ; buffer: page aligned, whole pages (the last LBA read may pass the end)
    lea     rdi, [r12 + 2 * PAGE - 1]
    and     rdi, -PAGE
    call    sys_mmap_anon
    cmp     rax, -1
    je      .oom
    add     rax, PAGE - 1
    and     rax, -PAGE
    mov     r13, rax                    ; base

    call    timer_ns
    mov     r15, rax
    mov     rdi, r13
    mov     rsi, r12
    call    read_all
    test    eax, eax
    jnz     .fail_io
    call    timer_ns
    sub     rax, r15
    mov     r14, rax                    ; ns

    ; " 614 MiB in 3150 ms (195 MiB/s)"
    lea     rdi, [rel m_read]
    call    console_write_cstr
    mov     rax, r14
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    mov     r15, rax                    ; ms
    mov     edi, 1
    mov     rsi, rax
    call    write_u64
    lea     rdi, [rel m_ms]
    call    console_write_cstr
    mov     rax, r12
    shr     rax, 20
    imul    rax, rax, 1000
    mov     rcx, r15
    test    rcx, rcx
    jnz     .rate
    inc     rcx
.rate:
    xor     edx, edx
    div     rcx
    mov     edi, 1
    mov     rsi, rax
    call    write_u64
    lea     rdi, [rel m_rate]
    call    console_write_cstr
    mov     rax, r13
    mov     rdx, r12
    jmp     .ret

.short_ns:
    lea     rdi, [rel m_short]
    jmp     .msg_disable
.no_model:
    lea     rdi, [rel m_nomodel]
    jmp     .msg_disable
.fail_ns:
    lea     rdi, [rel m_lbasize]
    jmp     .msg_disable
.fail_cmd:
    lea     rdi, [rel m_cmdfail]
    jmp     .msg_disable
.fail_io:
    lea     rdi, [rel m_iofail]
    jmp     .msg_disable
.oom:
    lea     rdi, [rel m_oom]
.msg_disable:
    call    console_write_cstr
    call    ctrl_disable
    xor     eax, eax
    jmp     .ret
.fail_enable:
    lea     rdi, [rel m_enfail]
    call    console_write_cstr
    xor     eax, eax
    jmp     .ret
.fail_bar:
    lea     rdi, [rel m_nobar]
    call    console_write_cstr
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; ctrl_enable -> eax = 0 ok: reset, admin queues, enable, wait ready
; ----------------------------------------------------------------------------
ctrl_enable:
    push    rbx
    mov     rbx, [rel nv_bar]
    mov     rax, [rbx + R_CAP]
    mov     rcx, rax
    shr     rcx, 32
    and     ecx, 15
    mov     eax, 4
    shl     eax, cl
    mov     [rel nv_dstrd], eax         ; doorbell stride (bytes)
    mov     rax, [rbx + R_CAP]
    shr     rax, 24
    and     eax, 0xFF
    inc     eax
    imul    rax, rax, 500000000         ; CAP.TO (500 ms units) + 500 ms
    mov     [rel nv_to_ns], rax

    call    ctrl_disable
    test    eax, eax
    jnz     .ret

    ; zeroed queues (memory is reused across controllers)
    lea     rdi, [rel asq]
    mov     ecx, (4 * PAGE) / 8         ; asq, acq, iosq, iocq
    xor     eax, eax
    rep     stosq
    mov     dword [rel adm_sq_tail], 0
    mov     dword [rel adm_cq_head], 0
    mov     byte [rel adm_phase], 1

    mov     dword [rbx + R_AQA], ((AQ_DEPTH - 1) << 16) | (AQ_DEPTH - 1)
    lea     rax, [rel asq]
    mov     [rbx + R_ASQ], rax
    lea     rax, [rel acq]
    mov     [rbx + R_ACQ], rax
    ; IOCQES 16 B, IOSQES 64 B, MPS 4 KiB, NVM command set, enable
    mov     dword [rbx + R_CC], (4 << 20) | (6 << 16) | 1
    call    timer_ns
    add     rax, [rel nv_to_ns]
    mov     rcx, rax
.wait:
    mov     eax, [rbx + R_CSTS]
    test    eax, 2                      ; CFS: fatal
    jnz     .fail
    test    eax, 1
    jnz     .ok
    push    rcx
    call    timer_ns
    pop     rcx
    cmp     rax, rcx
    jb      .wait
.fail:
    mov     eax, 1
    jmp     .ret
.ok:
    xor     eax, eax
.ret:
    pop     rbx
    ret

; ctrl_disable -> eax = 0 once CSTS.RDY = 0
ctrl_disable:
    push    rbx
    mov     rbx, [rel nv_bar]
    mov     eax, [rbx + R_CC]
    and     eax, ~1
    mov     [rbx + R_CC], eax
    call    timer_ns
    add     rax, [rel nv_to_ns]
    mov     rcx, rax
.wait:
    test    dword [rbx + R_CSTS], 1
    jz      .ok
    push    rcx
    call    timer_ns
    pop     rcx
    cmp     rax, rcx
    jb      .wait
    mov     eax, 1
    pop     rbx
    ret
.ok:
    xor     eax, eax
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; admin_cmd(opcode edi, nsid esi, prp1 rdx, cdw10 ecx, cdw11 r8d)
;   -> eax = status (0 = success, -1 = timeout)
; ----------------------------------------------------------------------------
admin_cmd:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, [rel nv_bar]
    mov     eax, [rel adm_sq_tail]
    shl     eax, 6
    lea     r9, [rel asq]
    add     r9, rax                     ; SQE
    mov     r10d, [rel adm_cid]
    inc     dword [rel adm_cid]
    and     r10d, 0xFFFF
    shl     r10d, 16
    or      edi, r10d
    mov     [r9], edi                   ; CDW0: opcode, CID
    mov     [r9 + 4], esi               ; NSID
    mov     qword [r9 + 8], 0
    mov     qword [r9 + 16], 0
    mov     [r9 + 24], rdx              ; PRP1
    mov     qword [r9 + 32], 0          ; PRP2
    mov     [r9 + 40], ecx              ; CDW10
    mov     [r9 + 44], r8d              ; CDW11
    mov     qword [r9 + 48], 0
    mov     qword [r9 + 56], 0
    mov     eax, [rel adm_sq_tail]
    inc     eax
    cmp     eax, AQ_DEPTH
    jb      .t
    xor     eax, eax
.t:
    mov     [rel adm_sq_tail], eax
    sfence
    mov     [rbx + R_DB], eax           ; SQ0 tail doorbell

    call    timer_ns
    mov     r12, rax
    mov     rcx, ADMIN_TIMEOUT_NS
    add     r12, rcx
.poll:
    mov     eax, [rel adm_cq_head]
    shl     eax, 4
    lea     r9, [rel acq]
    mov     edx, [r9 + rax + 12]        ; DW3: phase (bit 16), status
    mov     ecx, edx
    shr     ecx, 16
    and     ecx, 1
    movzx   r8d, byte [rel adm_phase]
    cmp     ecx, r8d
    je      .done
    call    timer_ns
    cmp     rax, r12
    jb      .poll
    mov     eax, -1
    jmp     .ret
.done:
    shr     edx, 17                     ; status (SC + SCT ...)
    mov     r12d, edx
    mov     eax, [rel adm_cq_head]
    inc     eax
    cmp     eax, AQ_DEPTH
    jb      .h
    xor     eax, eax
    xor     byte [rel adm_phase], 1
.h:
    mov     [rel adm_cq_head], eax
    mov     ecx, [rel nv_dstrd]
    mov     [rbx + R_DB + rcx], eax     ; CQ0 head doorbell
    mov     eax, r12d
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; read_small(dst rdi, bytes esi <= PAGE) -> eax = 0 ok: LBA 0.. into one page
; ----------------------------------------------------------------------------
read_small:
    sub     rsp, 8
    mov     ecx, [rel nv_lbads]
    mov     eax, esi
    shr     eax, cl                     ; LBAs
    dec     eax                         ; NLB is 0-based
    mov     rsi, rdi                    ; prp1
    xor     edi, edi                    ; slba
    mov     edx, eax
    xor     ecx, ecx                    ; prp2
    xor     r8d, r8d                    ; cid 0
    call    io_submit
    mov     edi, 1
    call    io_reap
    test    eax, eax
    js      .fail
    mov     eax, [rel last_status]
    add     rsp, 8
    ret
.fail:
    mov     eax, 1
    add     rsp, 8
    ret

; io_submit(slba rdi, prp1 rsi, nlb-1 edx, prp2 rcx, cid r8d)
io_submit:
    mov     eax, [rel io_sq_tail]
    shl     eax, 6
    lea     r9, [rel iosq]
    add     r9, rax
    mov     eax, r8d
    shl     eax, 16
    or      eax, 0x02                   ; Read
    mov     [r9], eax
    mov     dword [r9 + 4], 1           ; NSID 1
    mov     qword [r9 + 8], 0
    mov     qword [r9 + 16], 0
    mov     [r9 + 24], rsi              ; PRP1
    mov     [r9 + 32], rcx              ; PRP2
    mov     [r9 + 40], rdi              ; CDW10-11: SLBA
    mov     [r9 + 48], edx              ; CDW12: NLB - 1
    mov     dword [r9 + 52], 0
    mov     qword [r9 + 56], 0
    mov     eax, [rel io_sq_tail]
    inc     eax
    cmp     eax, IOQ_DEPTH
    jb      .t
    xor     eax, eax
.t:
    mov     [rel io_sq_tail], eax
    sfence
    mov     r9, [rel nv_bar]
    mov     ecx, [rel nv_dstrd]
    lea     rcx, [rcx * 2]              ; SQ1 tail doorbell: 2 * stride
    mov     [r9 + R_DB + rcx], eax
    ret

; io_reap(wait edi) -> eax = CID of one completion (last_status set),
; -1 on timeout (wait != 0) or -2 when nothing completed (wait == 0)
io_reap:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    call    timer_ns
    mov     r12, rax
    mov     rcx, IO_TIMEOUT_NS
    add     r12, rcx
.poll:
    mov     eax, [rel io_cq_head]
    shl     eax, 4
    lea     r9, [rel iocq]
    mov     edx, [r9 + rax + 12]
    mov     ecx, edx
    shr     ecx, 16
    and     ecx, 1
    movzx   r8d, byte [rel io_phase]
    cmp     ecx, r8d
    je      .done
    test    ebx, ebx
    jz      .nothing
    pause
    call    timer_ns
    cmp     rax, r12
    jb      .poll
    mov     eax, -1
    jmp     .ret
.nothing:
    mov     eax, -2
    jmp     .ret
.done:
    mov     ecx, edx
    shr     ecx, 17
    mov     [rel last_status], ecx
    movzx   r12d, dx                    ; CID
    mov     eax, [rel io_cq_head]
    inc     eax
    cmp     eax, IOQ_DEPTH
    jb      .h
    xor     eax, eax
    xor     byte [rel io_phase], 1
.h:
    mov     [rel io_cq_head], eax
    mov     r9, [rel nv_bar]
    mov     ecx, [rel nv_dstrd]
    lea     rcx, [rcx + rcx*2]          ; CQ1 head doorbell: 3 * stride
    mov     [r9 + R_DB + rcx], eax
    mov     eax, r12d
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; read_all(dst rdi page aligned, bytes rsi) -> eax = 0 ok
; Up to QD commands of nv_xfer bytes in flight; command slot = CID.
; ----------------------------------------------------------------------------
read_all:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi                    ; dst
    ; bytes to read: whole LBAs
    mov     ecx, [rel nv_lbads]
    mov     eax, 1
    shl     eax, cl
    dec     eax
    lea     r13, [rsi + rax]
    not     rax
    and     r13, rax                    ; total (LBA multiple)
    xor     r14d, r14d                  ; next offset to submit
    xor     r15d, r15d                  ; bytes completed
    xor     ebp, ebp                    ; in flight
    mov     qword [rel next_dot], PROGRESS_BYTES
    ; free slot stack: 0 .. QD-1
    xor     ecx, ecx
    lea     rdx, [rel free_slots]
.init_free:
    mov     [rdx + rcx*4], ecx
    inc     ecx
    cmp     ecx, QD
    jb      .init_free
    mov     dword [rel n_free], QD

.loop:
    cmp     r15, r13
    jae     .ok
.submit:
    cmp     r14, r13
    jae     .reap
    cmp     dword [rel n_free], 0
    je      .reap
    ; slot
    dec     dword [rel n_free]
    mov     eax, [rel n_free]
    lea     rdx, [rel free_slots]
    mov     ebx, [rdx + rax*4]          ; ebx = cid
    ; length = min(xfer, total - next)
    mov     rcx, r13
    sub     rcx, r14
    cmp     rcx, [rel nv_xfer]
    jbe     .len
    mov     rcx, [rel nv_xfer]
.len:
    lea     rdx, [rel slot_len]
    mov     [rdx + rbx*8], rcx
    ; PRP1 = dst + next; PRP2 = none / second page / list
    lea     rsi, [r12 + r14]
    xor     edx, edx                    ; prp2
    lea     rax, [rcx + PAGE - 1]
    shr     rax, 12                     ; pages
    cmp     rax, 1
    je      .prp_done
    lea     rdx, [rsi + PAGE]
    cmp     rax, 2
    je      .prp_done
    ; PRP list for this slot: pages 1 .. n-1
    mov     r8, rbx
    shl     r8, 12
    lea     rdx, [rel prp_lists]
    add     rdx, r8
    mov     r8, rsi
    xor     r9d, r9d
.prp:
    add     r8, PAGE
    mov     [rdx + r9*8], r8
    inc     r9
    lea     r10, [r9 + 1]
    cmp     r10, rax
    jb      .prp
.prp_done:
    ; slba = next >> lbads, nlb - 1 = (len >> lbads) - 1
    push    rcx
    push    rdx
    mov     ecx, [rel nv_lbads]
    mov     rdi, r14
    shr     rdi, cl
    mov     rax, [rsp + 8]              ; len
    shr     rax, cl
    dec     eax
    mov     r10d, eax
    pop     rcx                         ; prp2
    add     rsp, 8
    mov     edx, r10d
    mov     r8d, ebx
    call    io_submit
    lea     rax, [rel slot_len]
    add     r14, [rax + rbx*8]
    inc     ebp
    jmp     .submit

.reap:
    test    ebp, ebp
    jz      .loop
    mov     edi, 1                      ; wait for at least one
.reap_one:
    call    io_reap
    cmp     eax, -2
    je      .loop
    test    eax, eax
    js      .fail
    cmp     dword [rel last_status], 0
    jne     .fail
    cmp     eax, QD
    jae     .fail
    lea     rdx, [rel slot_len]
    add     r15, [rdx + rax*8]
    dec     ebp
    mov     ecx, [rel n_free]
    lea     rdx, [rel free_slots]
    mov     [rdx + rcx*4], eax
    inc     dword [rel n_free]
    ; progress dots
    cmp     r15, [rel next_dot]
    jb      .more
    add     qword [rel next_dot], PROGRESS_BYTES
    lea     rdi, [rel m_dot]
    call    console_write_cstr
.more:
    xor     edi, edi                    ; drain what is already done
    jmp     .reap_one
.ok:
    xor     eax, eax
    jmp     .ret
.fail:
    mov     eax, 1
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
section .rodata
m_ctrl:     db "[nvme] controller bdf=0x", 0
m_model:    db ": namespace 1 holds a model, ", 0
m_mib:      db " MiB, reading", 0
m_read:     db " done in ", 0
m_ms:       db " ms (", 0
m_rate:     db " MiB/s)", 10, 0
m_dot:      db ".", 0
m_none:     db "[nvme] no model on any NVMe namespace", 10, 0
m_nomodel:  db ": no model at LBA 0", 10, 0
m_short:    db ": namespace smaller than the model file", 10, 0
m_lbasize:  db ": unsupported LBA size", 10, 0
m_cmdfail:  db ": command failed", 10, 0
m_iofail:   db ": read failed", 10, 0
m_oom:      db ": not enough RAM for the model", 10, 0
m_enfail:   db ": controller did not become ready", 10, 0
m_nobar:    db ": no BAR0", 10, 0

; ============================================================================
section .bss
alignb 4096
asq:        resb PAGE                   ; admin SQ (AQ_DEPTH x 64 B)
acq:        resb PAGE                   ; admin CQ (AQ_DEPTH x 16 B)
iosq:       resb PAGE                   ; I/O SQ (IOQ_DEPTH x 64 B)
iocq:       resb PAGE                   ; I/O CQ (IOQ_DEPTH x 16 B)
ident:      resb PAGE                   ; identify data / LBA 0
prp_lists:  resb QD * PAGE
alignb 8
nv_bar:     resq 1
nv_to_ns:   resq 1
nv_nsze:    resq 1
nv_xfer:    resq 1
next_dot:   resq 1
slot_len:   resq QD
free_slots: resd QD
n_free:     resd 1
nv_dstrd:   resd 1
nv_lbads:   resd 1
adm_sq_tail: resd 1
adm_cq_head: resd 1
adm_cid:    resd 1
io_sq_tail: resd 1
io_cq_head: resd 1
last_status: resd 1
adm_phase:  resb 1
io_phase:   resb 1
