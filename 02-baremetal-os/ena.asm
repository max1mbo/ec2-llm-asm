; ============================================================================
; os/ena.asm — Amazon Elastic Network Adapter (ENA) driver, polled
;
; Minimal single-queue-pair driver for EC2 Nitro, modelled on the iPXE ENA
; driver (which documents several hardware quirks this follows):
;   - plain MMIO register reads; device reset via CTRL / STAT
;   - 2-entry admin SQ / CQ, 2-entry AENQ with all events disabled
;   - a host information page (some firmware fails CREATE_CQ without it)
;   - the RX completion queue raises MSI-X vector 1 (IRQ_VEC_NET on the
;     BSP) when ena_irq_arm has unmasked it, so an idle server can halt;
;     TX completions are polled (no interrupt, vector 0xFFFFFFFF)
;   - 32-entry TX and RX rings; the RX ring is kept completely full (newer
;     hardware hashes packets onto ring portions and drops into empty ones)
;   - id indirection, since completions may arrive out of order
;   - TX through low latency queues (LLQ: 128-byte entries written to the
;     on-device memory in BAR2: meta descriptor + descriptor + 96 bytes of
;     inlined packet) when supported; newer hardware requires them.
;     Otherwise host-memory TX descriptors.
;
;   A shared/net/nic.asm driver (table row "NIC ena", nic_type NIC_ID_ENA):
;   int  ena_init(uint32 tsc_mhz)       -> 0 ok, < 0 not found / failed
;   int  ena_link(void)                 -> 1 (Nitro has no link state to read)
;   int  ena_send(const void *frame, uint32 len) -> 0 ok, -1 ring full
;   int  ena_recv(void *buf, uint32 max) -> frame length (cut to max), 0 none
;   uint8 ena_mac[6]
;   Beyond the nic.asm interface (callers check nic_type first):
;   int  ena_irq_arm(void)              -> -1 frames waiting, 1 armed, 0 no IRQ
; ============================================================================

bits 64
default rel

%include "os_constants.inc"

%define ENA_VENDOR          0x1D0F
%define ENA_COUNT           32          ; TX and RX ring entries
%define ENA_BUF             2048
%define ENA_LLQ_ENTRY       128
%define ENA_LLQ_INLINE      96

%define R_VERSION           0x00
%define R_AQ_BASE           0x10
%define R_AQ_CAPS           0x18
%define R_ACQ_BASE          0x20
%define R_ACQ_CAPS          0x28
%define R_AQ_DB             0x2C
%define R_AENQ_CAPS         0x34
%define R_AENQ_BASE         0x38
%define R_CTRL              0x54
%define R_STAT              0x58

%define OP_CREATE_SQ        1
%define OP_CREATE_CQ        3
%define OP_GET_FEATURE      8
%define OP_SET_FEATURE      9
%define FEAT_DEVICE_ATTR    1
%define FEAT_LLQ            4
%define FEAT_MTU            14
%define FEAT_AENQ           26
%define FEAT_HOST_ATTR      28

%define SQE_PHASE           0x01
%define SQE_FIRST           0x04
%define SQE_LAST            0x08
%define SQE_CPL             0x10

extern pci_find
extern pci_enable_mem_bm
extern pci_enable_bridges
extern pci_assign_bar
extern pci_bar_sz
extern pci_cfg_read32
extern pci_cfg_write16
extern pci_cfg_read16
extern pci_find_cap
extern mmio_map
extern delay_us
extern console_write_cstr
extern write_hex64_raw

section .text

global ena_init
global ena_link
global ena_send
global ena_recv
global ena_mac
global ena_irq_arm

; ----------------------------------------------------------------------------
; Register helpers (rbx-independent; use [ena_regs])
; ----------------------------------------------------------------------------
%macro REG_WR 2                         ; offset, value (32-bit reg/imm)
    mov     rax, [rel ena_regs]
    mov     dword [rax + %1], %2
%endmacro

; void ena_set_base(off edi, phys rsi)
ena_set_base:
    mov     rax, [rel ena_regs]
    mov     [rax + rdi], esi
    shr     rsi, 32
    mov     [rax + rdi + 4], esi
    ret

; int ena_reset_wait(expected edi) -> eax 0 / -1
ena_reset_wait:
    push    rbx
    push    r12
    mov     r12d, edi
    mov     ebx, 1000                   ; ms
.lp:
    mov     rax, [rel ena_regs]
    mov     eax, [rax + R_STAT]
    and     eax, 8                      ; reset in progress
    cmp     eax, r12d
    je      .ok
    mov     edi, 1000
    call    delay_us
    dec     ebx
    jnz     .lp
    mov     eax, -1
    jmp     .ret
.ok:
    xor     eax, eax
.ret:
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Admin queue
; ----------------------------------------------------------------------------
; rax = request (64 B: header id/opcode set, rest zeroed) ena_req(opcode edi)
ena_req:
    mov     eax, [rel aq_prod]
    and     eax, 1
    shl     eax, 6
    lea     rdx, [rel aq_ring]
    add     rdx, rax
    push    rdi
    lea     rdi, [rdx + 4]
    mov     ecx, 60
    xor     eax, eax
    rep     stosb
    pop     rdi
    mov     eax, [rel aq_prod]
    mov     [rdx], al                   ; id
    mov     byte [rdx + 1], 0
    mov     [rdx + 2], dil              ; opcode
    inc     dword [rel aq_prod]
    mov     rax, rdx
    ret

; eax = 0 ok, < 0 error, > 0 device status; rdx = response: ena_admin(req rdi)
ena_admin:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     eax, [rel acq_cons]
    and     eax, 1
    shl     eax, 6
    lea     r13, [rel acq_ring]
    add     r13, rax                    ; response slot
    xor     byte [r12 + 3], SQE_PHASE   ; toggle phase: entry is now valid
    sfence
    mov     eax, [rel aq_prod]
    mov     rcx, [rel ena_regs]
    mov     [rcx + R_AQ_DB], eax
    mov     ebx, 5000                   ; ms
.wait:
    movzx   eax, byte [r13 + 3]
    xor     eax, [rel acq_phase]
    test    eax, 1
    jz      .done
    mov     edi, 1000
    call    delay_us
    dec     ebx
    jnz     .wait
    mov     eax, -1                     ; timeout
    jmp     .ret
.done:
    inc     dword [rel acq_cons]
    test    dword [rel acq_cons], 1
    jnz     .no_wrap
    xor     dword [rel acq_phase], 1
.no_wrap:
    mov     al, [r13]
    cmp     al, [r12]
    jne     .bad_id
    movzx   eax, byte [r13 + 2]         ; status
    jmp     .ret
.bad_id:
    mov     eax, -2
.ret:
    mov     rdx, r13
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int ena_init(void)
; ----------------------------------------------------------------------------
ena_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8

    mov     edi, ENA_VENDOR
    mov     esi, 0xEC20                 ; ENA PF
    mov     edx, 0xEC21                 ; ENA VF
    call    pci_find
    cmp     eax, -1
    jne     .found
    mov     edi, ENA_VENDOR
    mov     esi, 0x0EC2                 ; ENA LLQ PF
    mov     edx, 0x1EC2                 ; ENA LLQ VF
    call    pci_find
    cmp     eax, -1
    je      .absent
.found:
    mov     ebx, eax
    mov     [rel ena_bdf], eax
    lea     rdi, [rel m_found]
    call    console_write_cstr
    mov     edi, ebx
    call    write_hex64_raw
    call    pci_enable_bridges
    ; Firmware may leave the ENA BARs unassigned (EC2 m7i-flex): place them
    ; inside the parent bridge's windows.
    mov     edi, ebx
    xor     esi, esi
    call    pci_assign_bar
    mov     edi, ebx
    mov     esi, 2
    call    pci_assign_bar
    mov     edi, ebx
    call    pci_enable_mem_bm

    mov     edi, ebx
    xor     esi, esi
    call    pci_bar_sz
    test    rax, rax
    jz      .fail_bar
    mov     [rel ena_regs], rax
    mov     rdi, rax
    mov     rsi, rdx
    xor     edx, edx
    call    mmio_map                    ; registers: UC
    mov     edi, ebx
    mov     esi, 2
    call    pci_bar_sz
    mov     [rel ena_mem], rax
    test    rax, rax
    jz      .no_mem
    mov     rdi, rax
    mov     rsi, rdx
    xor     edx, edx
    call    mmio_map                    ; LLQ memory: UC (correct, if not fastest)
.no_mem:
    lea     rdi, [rel m_bar0]
    call    console_write_cstr
    mov     rdi, [rel ena_regs]
    call    write_hex64_raw
    lea     rdi, [rel m_bar2]
    call    console_write_cstr
    mov     rdi, [rel ena_mem]
    call    write_hex64_raw
    lea     rdi, [rel m_ver]
    call    console_write_cstr
    mov     rax, [rel ena_regs]
    mov     edi, [rax + R_VERSION]
    call    write_hex64_raw
    lea     rdi, [rel m_nl]
    call    console_write_cstr

    ; --- reset ---
    mov     r15d, 1                     ; step (for error reports)
    REG_WR  R_CTRL, 1
    mov     edi, 8
    call    ena_reset_wait
    test    eax, eax
    jnz     .fail
    REG_WR  R_CTRL, 0
    xor     edi, edi
    call    ena_reset_wait
    test    eax, eax
    jnz     .fail

    ; --- admin queues + AENQ ---
    mov     dword [rel aq_prod], 0
    mov     dword [rel acq_cons], 0
    mov     dword [rel acq_phase], 1
    mov     edi, R_ACQ_BASE
    lea     rsi, [rel acq_ring]
    call    ena_set_base
    REG_WR  R_ACQ_CAPS, (64 << 16) | 2
    mov     edi, R_AQ_BASE
    lea     rsi, [rel aq_ring]
    call    ena_set_base
    REG_WR  R_AQ_CAPS, (64 << 16) | 2
    mov     edi, R_AENQ_BASE
    lea     rsi, [rel aenq_ring]
    call    ena_set_base
    REG_WR  R_AENQ_CAPS, (64 << 16) | 2

    mov     r15d, 2                     ; AENQ config: all events disabled
    mov     edi, OP_SET_FEATURE
    call    ena_req
    mov     byte [rax + 17], FEAT_AENQ
    mov     rdi, rax
    call    ena_admin
    test    eax, eax
    jnz     .fail

    ; --- host information page ---
    mov     r15d, 3
    lea     rdi, [rel host_info]
    mov     dword [rdi + 0], 5          ; os type (same as iPXE)
    lea     rsi, [rel s_dist]
    lea     rdi, [rdi + 4]
    mov     ecx, s_dist_len
    rep     movsb
    lea     rdi, [rel host_info]
    lea     rsi, [rel s_dist]
    add     rdi, 136
    mov     ecx, s_dist_len
    rep     movsb
    lea     rdi, [rel host_info]
    mov     dword [rdi + 172], 2        ; driver version
    mov     word [rdi + 184], 0x0200    ; ENA spec 2.0
    mov     eax, [rel ena_bdf]
    mov     [rdi + 186], ax
    mov     word [rdi + 188], 1         ; cpus
    mov     edi, OP_SET_FEATURE
    call    ena_req
    mov     byte [rax + 17], FEAT_HOST_ATTR
    lea     rcx, [rel host_info]
    mov     [rax + 20], rcx
    mov     rdi, rax
    call    ena_admin
    test    eax, eax
    jnz     .fail

    ; --- device attributes: MAC, features, MTU ---
    mov     r15d, 4
    mov     edi, OP_GET_FEATURE
    call    ena_req
    mov     byte [rax + 17], FEAT_DEVICE_ATTR
    mov     rdi, rax
    call    ena_admin
    test    eax, eax
    jnz     .fail
    mov     eax, [rdx + 16]
    mov     [rel ena_features], eax
    mov     eax, [rdx + 32]
    mov     [rel ena_mac], eax
    mov     ax, [rdx + 36]
    mov     [rel ena_mac + 4], ax
    mov     eax, [rdx + 40]
    mov     [rel ena_mtu], eax
    lea     rdi, [rel m_feat]
    call    console_write_cstr
    mov     edi, [rel ena_features]
    call    write_hex64_raw
    lea     rdi, [rel m_mtu]
    call    console_write_cstr
    mov     edi, [rel ena_mtu]
    call    write_hex64_raw
    lea     rdi, [rel m_nl]
    call    console_write_cstr

    ; Cap the device MTU at 1500 so every frame fits one 2 KiB RX buffer
    ; (best effort: ignore failure).
    mov     edi, OP_SET_FEATURE
    call    ena_req
    mov     byte [rax + 17], FEAT_MTU
    mov     dword [rax + 20], 1500
    mov     rdi, rax
    call    ena_admin

    ; --- LLQ (if supported and BAR2 present) ---
    mov     dword [rel ena_llq], 0
    test    dword [rel ena_features], 1 << FEAT_LLQ
    jz      .llq_done
    cmp     qword [rel ena_mem], 0
    je      .llq_done
    call    ena_llq_config
.llq_done:
    lea     rdi, [rel m_llq]
    call    console_write_cstr
    mov     edi, [rel ena_llq]
    call    write_hex64_raw
    lea     rdi, [rel m_nl]
    call    console_write_cstr

    call    ena_msix_setup

    ; --- TX queue pair ---
    mov     r15d, 5
    lea     rdi, [rel tx_cqe]
    mov     esi, 2                      ; 8-byte TX completions = 2 words
    mov     edx, 0xFFFFFFFF             ; no interrupt
    call    ena_create_cq
    test    eax, eax
    jnz     .fail
    mov     [rel tx_cq_id], edx
    mov     [rel tx_cq_actual], ecx
    mov     r15d, 6
    mov     edi, 0x20                   ; direction TX
    mov     esi, 0x0101                 ; host memory | contiguous
    cmp     dword [rel ena_llq], 0
    je      .tx_pol
    mov     esi, 0x0103                 ; device memory (LLQ) | contiguous
.tx_pol:
    mov     edx, [rel tx_cq_id]
    lea     rcx, [rel tx_sqe]
    call    ena_create_sq
    test    eax, eax
    jnz     .fail
    mov     [rel tx_db], edx
    mov     ecx, ecx
    add     rcx, [rel ena_mem]
    mov     [rel tx_llqe], rcx
    mov     eax, [rel tx_cq_actual]
    mov     ecx, ENA_COUNT
    cmp     eax, ecx
    jbe     .tx_fill
    mov     eax, ecx
.tx_fill:
    mov     [rel tx_fill], eax
    dec     eax
    mov     [rel tx_cq_mask], eax
    mov     dword [rel tx_prod], 0
    mov     dword [rel tx_sq_phase], 1
    mov     dword [rel tx_cq_cons], 0
    mov     dword [rel tx_cq_phase], 1

    ; --- RX queue pair ---
    mov     r15d, 7
    lea     rdi, [rel rx_cqe]
    mov     esi, 4                      ; 16-byte RX completions = 4 words
    mov     edx, 0xFFFFFFFF
    cmp     dword [rel ena_irq], 0
    je      .rx_cq
    mov     edx, 1                      ; MSI-X vector 1
.rx_cq:
    call    ena_create_cq
    test    eax, eax
    jz      .rx_cq_ok
    cmp     dword [rel ena_irq], 0
    je      .fail
    mov     [rel msix_cq_st], eax
    mov     dword [rel ena_irq], 0      ; refused with an interrupt: poll
    lea     rdi, [rel rx_cqe]
    mov     esi, 4
    mov     edx, 0xFFFFFFFF
    call    ena_create_cq
    test    eax, eax
    jnz     .fail
.rx_cq_ok:
    mov     [rel rx_cq_id], edx
    mov     [rel rx_cq_actual], ecx
    mov     eax, [rel cq_unmask]
    mov     [rel rx_unmask], eax
    lea     rdi, [rel m_irq]
    call    console_write_cstr
    mov     edi, [rel ena_irq]
    call    write_hex64_raw
    lea     rdi, [rel m_msix_cap]
    call    console_write_cstr
    mov     edi, [rel msix_cap]
    call    write_hex64_raw
    lea     rdi, [rel m_msix_ctl]
    call    console_write_cstr
    mov     edi, [rel msix_ctl]
    call    write_hex64_raw
    lea     rdi, [rel m_msix_tbl]
    call    console_write_cstr
    mov     edi, [rel msix_tbl]
    call    write_hex64_raw
    lea     rdi, [rel m_status]
    call    console_write_cstr
    mov     edi, [rel msix_cq_st]
    call    write_hex64_raw
    lea     rdi, [rel m_nl]
    call    console_write_cstr
    mov     r15d, 8
    mov     edi, 0x40                   ; direction RX
    mov     esi, 0x0101
    mov     edx, [rel rx_cq_id]
    lea     rcx, [rel rx_sqe]
    call    ena_create_sq
    test    eax, eax
    jnz     .fail
    mov     [rel rx_db], edx
    mov     eax, [rel rx_cq_actual]
    mov     ecx, ENA_COUNT
    cmp     eax, ecx
    jbe     .rx_fill
    mov     eax, ecx
.rx_fill:
    mov     [rel rx_fill], eax
    dec     eax
    mov     [rel rx_cq_mask], eax
    mov     dword [rel rx_prod], 0
    mov     dword [rel rx_sq_phase], 1
    mov     dword [rel rx_cq_cons], 0
    mov     dword [rel rx_cq_phase], 1

    ; id tables: identity
    xor     ecx, ecx
.ids:
    lea     rax, [rel tx_ids]
    mov     [rax + rcx], cl
    lea     rax, [rel rx_ids]
    mov     [rax + rcx], cl
    inc     ecx
    cmp     ecx, ENA_COUNT
    jb      .ids
    call    ena_refill_rx

    lea     rdi, [rel m_up]
    call    console_write_cstr
    xor     eax, eax
    jmp     .ret

.fail_bar:
    ; diagnostics: raw BARs of the ENA function
    mov     r12d, 0x10
.bar_dump:
    lea     rdi, [rel m_rawbar]
    call    console_write_cstr
    mov     edi, ebx
    mov     esi, r12d
    call    pci_cfg_read32
    mov     edi, eax
    call    write_hex64_raw
    add     r12d, 4
    cmp     r12d, 0x28
    jb      .bar_dump
    lea     rdi, [rel m_nl]
    call    console_write_cstr
    mov     r15d, 0
.fail:
    push    rax
    lea     rdi, [rel m_fail]
    call    console_write_cstr
    mov     edi, r15d
    call    write_hex64_raw
    lea     rdi, [rel m_status]
    call    console_write_cstr
    pop     rdi
    call    write_hex64_raw
    lea     rdi, [rel m_nl]
    call    console_write_cstr
.absent:
    mov     eax, -1
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: configure LLQ (inline headers, 128-byte entries, 2 descriptors
; before the header, first supported stride). Sets ena_llq = 1 on success.
ena_llq_config:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     edi, OP_GET_FEATURE
    call    ena_req
    mov     byte [rax + 17], FEAT_LLQ
    mov     rdi, rax
    call    ena_admin
    test    eax, eax
    jnz     .ret
    cmp     dword [rdx + 8], 0          ; queues
    je      .ret
    test    word [rdx + 16], 0x0001     ; header: inline
    jz      .ret
    test    word [rdx + 20], 0x0001     ; entry size: 128
    jz      .ret
    test    word [rdx + 24], 0x0002     ; 2 descriptors before header
    jz      .ret
    movzx   ebx, word [rdx + 28]        ; stride supported
    mov     eax, ebx
    neg     eax
    and     ebx, eax                    ; lowest set bit
    movzx   r12d, word [rdx + 36]       ; mode
    mov     edi, OP_SET_FEATURE
    call    ena_req
    mov     byte [rax + 17], FEAT_LLQ
    mov     word [rax + 30], 0x0001
    mov     word [rax + 34], 0x0001
    mov     word [rax + 38], 0x0002
    mov     [rax + 42], bx
    mov     [rax + 48], r12w
    mov     rdi, rax
    call    ena_admin
    test    eax, eax
    jnz     .ret
    mov     dword [rel ena_llq], 1
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; (eax status, edx = cq id, ecx = actual count; cq_unmask = the unmask
; register offset) ena_create_cq(ring rdi, entry words esi, MSI-X vector edx
; or 0xFFFFFFFF = no interrupt)
ena_create_cq:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12d, esi
    mov     r13d, edx
    mov     edi, OP_CREATE_CQ
    call    ena_req
    mov     byte [rax + 4], 0           ; cq_caps_1: no interrupts
    cmp     r13d, 0xFFFFFFFF
    je      .caps
    mov     byte [rax + 4], 0x20        ; interrupt_mode_enabled
.caps:
    mov     [rax + 5], r12b             ; entry size (words)
    mov     word [rax + 6], ENA_COUNT
    mov     [rax + 8], r13d             ; MSI-X vector
    mov     [rax + 12], rbx
    mov     rdi, rax
    call    ena_admin
    mov     ecx, [rdx + 20]             ; interrupt unmask register offset
    mov     [rel cq_unmask], ecx
    movzx   ecx, word [rdx + 10]        ; actual count
    movzx   edx, word [rdx + 8]         ; id
    pop     r13
    pop     r12
    pop     rbx
    ret

; ena_msix_setup: MSI-X table entry 1 -> IRQ_VEC_NET, fixed, to the BSP;
; entry 0 (admin queue / AENQ, polled here) stays masked. Sets ena_irq = 1.
ena_msix_setup:
    push    rbx
    push    r12
    push    r13
    mov     dword [rel ena_irq], 0
    mov     ebx, [rel ena_bdf]
    mov     edi, ebx
    mov     esi, 0x11                   ; MSI-X capability
    xor     edx, edx
    call    pci_find_cap
    test    eax, eax
    jz      .ret
    mov     r12d, eax                   ; capability offset
    mov     [rel msix_cap], eax
    mov     edi, ebx
    lea     esi, [r12d + 2]
    call    pci_cfg_read16              ; message control
    mov     [rel msix_ctl], eax
    and     eax, 0x7FF                  ; table size - 1
    jz      .ret                        ; need entries 0 and 1
    mov     edi, ebx
    lea     esi, [r12d + 4]
    call    pci_cfg_read32              ; table offset | BIR
    mov     r13d, eax
    mov     [rel msix_tbl], eax
    mov     edi, ebx
    mov     esi, r13d
    and     esi, 7
    call    pci_assign_bar              ; EC2 m7i-flex: BAR 1 unassigned
    mov     edi, ebx
    mov     esi, r13d
    and     esi, 7
    call    pci_bar_sz
    test    rax, rax
    jz      .ret
    push    rax
    mov     rdi, rax
    mov     rsi, rdx
    xor     edx, edx
    call    mmio_map                    ; UC (already mapped for BAR 0 / 2)
    pop     rax
    and     r13d, -8
    add     r13, rax                    ; table
    mov     dword [r13 + 12], 1         ; entry 0: masked
    mov     eax, 1
    cpuid
    shr     ebx, 24                     ; initial (BSP) APIC ID
    shl     ebx, 12
    or      ebx, 0xFEE00000
    mov     [r13 + 16], ebx             ; entry 1: address
    mov     dword [r13 + 20], 0
    mov     dword [r13 + 24], IRQ_VEC_NET ; fixed, edge
    mov     dword [r13 + 28], 0         ; unmasked
    mov     ebx, [rel ena_bdf]
    mov     edi, ebx
    lea     esi, [r12d + 2]
    call    pci_cfg_read16
    and     eax, ~(1 << 14)             ; function mask off
    or      eax, 1 << 15                ; MSI-X enable
    mov     edx, eax
    mov     edi, ebx
    lea     esi, [r12d + 2]
    call    pci_cfg_write16
    mov     dword [rel ena_irq], 1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; int ena_irq_arm(void): unmask the RX completion interrupt (it masks itself
; when it fires) -> 1; -1 if a completion is already there (it may have
; arrived before the unmask without an interrupt); 0 without MSI-X.
ena_irq_arm:
    xor     eax, eax
    cmp     dword [rel ena_irq], 0
    je      .ret
    mov     rax, [rel ena_regs]
    mov     ecx, [rel rx_unmask]
    mov     dword [rax + rcx], 1 << 30  ; unmask, no moderation delay
    mfence
    mov     eax, [rel rx_cq_cons]
    and     eax, [rel rx_cq_mask]
    shl     eax, 4
    lea     rcx, [rel rx_cqe]
    movzx   eax, byte [rcx + rax + 3]
    xor     eax, [rel rx_cq_phase]
    test    eax, 1
    mov     eax, 1
    jnz     .ret                        ; phase not flipped: nothing new
    mov     eax, -1
.ret:
    ret

; (eax status, edx = doorbell offset, ecx = llqe offset)
; ena_create_sq(direction edi, policy esi, cq id edx, ring rcx)
ena_create_sq:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     ebx, edi
    mov     r12d, esi
    mov     r13d, edx
    mov     r14, rcx
    mov     edi, OP_CREATE_SQ
    call    ena_req
    mov     [rax + 4], bl               ; direction
    mov     [rax + 6], r12w             ; policy
    mov     [rax + 8], r13w             ; cq id
    mov     word [rax + 10], ENA_COUNT
    test    r12d, 2                     ; device memory: no host address
    jnz     .no_addr
    mov     [rax + 12], r14
.no_addr:
    mov     rdi, rax
    call    ena_admin
    mov     ecx, [rdx + 16]             ; llqe offset
    mov     edx, [rdx + 12]             ; doorbell offset
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Data path
; ----------------------------------------------------------------------------
; Internal: post RX buffers until the ring is full, ring the doorbell
ena_refill_rx:
    xor     r9d, r9d                    ; refilled
.lp:
    mov     eax, [rel rx_prod]
    sub     eax, [rel rx_cq_cons]
    cmp     eax, [rel rx_fill]
    jae     .db
    mov     ecx, [rel rx_prod]
    and     ecx, ENA_COUNT - 1          ; index
    lea     rax, [rel rx_ids]
    movzx   edx, byte [rax + rcx]       ; id
    mov     r8, rcx
    shl     r8, 4
    lea     rax, [rel rx_sqe]
    add     r8, rax                     ; sqe
    mov     word [r8], ENA_BUF          ; len
    mov     byte [r8 + 2], 0
    mov     [r8 + 4], dx                ; id
    mov     word [r8 + 6], 0
    mov     rax, rdx
    shl     rax, 11
    lea     r10, [rel rx_bufs]
    add     rax, r10
    mov     [r8 + 8], rax               ; buffer address
    sfence
    mov     eax, [rel rx_sq_phase]
    or      eax, SQE_FIRST | SQE_LAST | SQE_CPL
    mov     [r8 + 3], al                ; flags last (valid)
    inc     dword [rel rx_prod]
    test    dword [rel rx_prod], ENA_COUNT - 1
    jnz     .nowrap
    xor     dword [rel rx_sq_phase], 1
.nowrap:
    inc     r9d
    jmp     .lp
.db:
    test    r9d, r9d
    jz      .ret
    sfence
    mov     eax, [rel rx_prod]
    mov     rcx, [rel ena_regs]
    mov     edx, [rel rx_db]
    mov     [rcx + rdx], eax
.ret:
    ret

; (rax = frame or 0, edx = len) ena_rx_poll(void)
ena_rx_poll:
    mov     eax, [rel rx_cq_cons]
    cmp     eax, [rel rx_prod]
    je      .none
    mov     ecx, eax
    and     ecx, [rel rx_cq_mask]       ; index
    mov     r8, rcx
    shl     r8, 4
    lea     rax, [rel rx_cqe]
    add     r8, rax                     ; cqe
    movzx   eax, byte [r8 + 3]
    xor     eax, [rel rx_cq_phase]
    test    eax, 1
    jnz     .none
    inc     dword [rel rx_cq_cons]
    mov     eax, [rel rx_cq_cons]
    test    eax, [rel rx_cq_mask]
    jnz     .nowrap
    xor     dword [rel rx_cq_phase], 1
.nowrap:
    movzx   eax, word [r8 + 6]          ; id
    and     eax, ENA_COUNT - 1
    lea     rdx, [rel rx_ids]
    mov     [rdx + rcx], al             ; recycle id at this ring index
    movzx   edx, word [r8 + 4]          ; length
    movzx   ecx, byte [r8 + 14]         ; packet offset in buffer (rx_cdesc.offset)
    shl     rax, 11
    lea     r9, [rel rx_bufs]
    add     rax, r9
    add     rax, rcx
    ret
.none:
    xor     eax, eax
    xor     edx, edx
    ret

ena_rx_release:
    jmp     ena_refill_rx

ena_link:
    mov     eax, 1
    ret

; int ena_recv(void *buf rdi, uint32 max esi) -> eax = length, 0 = none.
; Copies the next frame out of its ring buffer and gives the buffer back.
ena_recv:
    mov     r10, rdi
    mov     r11d, esi
    call    ena_rx_poll
    test    rax, rax
    jz      .none
    mov     ecx, edx
    cmp     ecx, r11d
    jbe     .copy
    mov     ecx, r11d
.copy:
    push    rcx
    mov     rsi, rax
    mov     rdi, r10
    cld
    rep     movsb
    call    ena_rx_release
    pop     rax
    ret
.none:
    xor     eax, eax
    ret


; Internal: reap TX completions
ena_poll_tx:
.lp:
    mov     eax, [rel tx_cq_cons]
    cmp     eax, [rel tx_prod]
    je      .ret
    mov     ecx, eax
    and     ecx, [rel tx_cq_mask]
    lea     r8, [rel tx_cqe]
    lea     r8, [r8 + rcx * 8]
    movzx   eax, byte [r8 + 3]
    xor     eax, [rel tx_cq_phase]
    test    eax, 1
    jnz     .ret
    inc     dword [rel tx_cq_cons]
    mov     eax, [rel tx_cq_cons]
    test    eax, [rel tx_cq_mask]
    jnz     .nowrap
    xor     dword [rel tx_cq_phase], 1
.nowrap:
    movzx   eax, word [r8]
    shr     eax, 2                      ; id (stored in bits 24..31 of meta_ctrl)
    and     eax, ENA_COUNT - 1
    lea     rdx, [rel tx_ids]
    mov     [rdx + rcx], al
    jmp     .lp
.ret:
    ret

; int ena_send(const void *frame rdi, uint32 len esi) -> eax 0 / -1
ena_send:
    mov     esi, esi
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; frame
    mov     r13, rsi                    ; len
    call    ena_poll_tx
    mov     eax, [rel tx_prod]
    sub     eax, [rel tx_cq_cons]
    cmp     eax, [rel tx_fill]
    jae     .full
    cmp     r13, ENA_BUF
    ja      .full
    mov     ebx, [rel tx_prod]
    and     ebx, ENA_COUNT - 1          ; index
    lea     rax, [rel tx_ids]
    movzx   r14d, byte [rax + rbx]      ; id
    mov     r15, r14
    shl     r15, 11
    lea     rax, [rel tx_bufs]
    add     r15, rax                    ; buffer
    mov     rdi, r15
    mov     rsi, r12
    mov     rcx, r13
    rep     movsb

    cmp     dword [rel ena_llq], 0
    jne     .llq

    ; host-memory descriptor
    mov     r8, rbx
    shl     r8, 4
    lea     rax, [rel tx_sqe]
    add     r8, rax
    mov     [r8], r13w                  ; len
    mov     byte [r8 + 2], 0            ; meta
    mov     word [r8 + 4], 0
    mov     byte [r8 + 6], 0
    mov     [r8 + 7], r14b              ; id
    mov     [r8 + 8], r15               ; address (inlined byte = 0)
    sfence
    mov     eax, [rel tx_sq_phase]
    or      eax, SQE_FIRST | SQE_LAST | SQE_CPL
    mov     [r8 + 3], al
    jmp     .doorbell

.llq:
    ; 128-byte LLQ entry: [0] meta descriptor, [16] descriptor, [32] inline
    lea     rdi, [rel llqe_buf]
    xor     eax, eax
    mov     ecx, ENA_LLQ_ENTRY / 8
    rep     stosq
    lea     r8, [rel llqe_buf]
    mov     byte [r8 + 2], 0x80         ; meta descriptor marker
    mov     eax, [rel tx_sq_phase]
    or      eax, SQE_FIRST
    mov     [r8 + 3], al                ; meta: FIRST | phase
    mov     ecx, r13d
    cmp     ecx, ENA_LLQ_INLINE
    jbe     .inl
    mov     ecx, ENA_LLQ_INLINE
.inl:
    mov     r9d, ecx                    ; inlined length
    lea     rdi, [r8 + 32]
    mov     rsi, r12
    rep     movsb
    mov     eax, r13d
    sub     eax, r9d
    mov     [r8 + 16], ax               ; remaining length
    mov     [r8 + 23], r14b             ; id
    mov     rax, r15
    add     rax, r9
    mov     [r8 + 24], rax              ; address of the remainder
    mov     [r8 + 31], r9b              ; inlined (header) length
    mov     eax, [rel tx_sq_phase]
    or      eax, SQE_LAST | SQE_CPL
    mov     [r8 + 19], al               ; descriptor flags
    ; copy to on-device memory with 64-bit stores
    mov     rdi, rbx
    shl     rdi, 7                      ; * 128
    add     rdi, [rel tx_llqe]
    mov     rsi, r8
    mov     ecx, ENA_LLQ_ENTRY / 8
.cp:
    mov     rax, [rsi]
    mov     [rdi], rax
    add     rsi, 8
    add     rdi, 8
    dec     ecx
    jnz     .cp
    sfence

.doorbell:
    inc     dword [rel tx_prod]
    test    dword [rel tx_prod], ENA_COUNT - 1
    jnz     .nowrap
    xor     dword [rel tx_sq_phase], 1
.nowrap:
    sfence
    mov     eax, [rel tx_prod]
    mov     rcx, [rel ena_regs]
    mov     edx, [rel tx_db]
    mov     [rcx + rdx], eax
    xor     eax, eax
    jmp     .ret
.full:
    mov     eax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
m_found:    db "[ena] found bdf=0x", 0
m_bar0:     db " bar0=0x", 0
m_bar2:     db " bar2=0x", 0
m_ver:      db " ver=0x", 0
m_feat:     db "[ena] features=0x", 0
m_mtu:      db " mtu=0x", 0
m_llq:      db "[ena] llq=", 0
m_up:       db "[ena] queues up (TX 32, RX 32)", 10, 0
m_irq:      db "[ena] rx msi-x=", 0
m_msix_cap: db " cap=0x", 0
m_msix_ctl: db " ctl=0x", 0
m_msix_tbl: db " tbl=0x", 0
m_fail:     db "[ena] FAILED at step 0x", 0
m_status:   db " status=0x", 0
m_nl:       db 10, 0
m_rawbar:   db " bar=0x", 0
s_dist:     db "asm-llm OS", 0
s_dist_len  equ $ - s_dist

section .bss
alignb 4096
aq_ring:        resb 2 * 64
alignb 4096
acq_ring:       resb 2 * 64
alignb 4096
aenq_ring:      resb 2 * 64
alignb 4096
host_info:      resb 4096
alignb 4096
tx_sqe:         resb ENA_COUNT * 16
alignb 4096
tx_cqe:         resb ENA_COUNT * 8
alignb 4096
rx_sqe:         resb ENA_COUNT * 16
alignb 4096
rx_cqe:         resb ENA_COUNT * 16
alignb 4096
tx_bufs:        resb ENA_COUNT * ENA_BUF
alignb 4096
rx_bufs:        resb ENA_COUNT * ENA_BUF
alignb 64
llqe_buf:       resb ENA_LLQ_ENTRY
alignb 8
ena_regs:       resq 1
ena_mem:        resq 1
tx_llqe:        resq 1
ena_bdf:        resd 1
ena_features:   resd 1
ena_mtu:        resd 1
ena_llq:        resd 1
ena_irq:        resd 1                  ; 1 = RX CQ on MSI-X vector 1
cq_unmask:      resd 1
rx_unmask:      resd 1
msix_cap:       resd 1
msix_ctl:       resd 1
msix_tbl:       resd 1
msix_cq_st:     resd 1
aq_prod:        resd 1
acq_cons:       resd 1
acq_phase:      resd 1
tx_cq_id:       resd 1
tx_cq_actual:   resd 1
tx_db:          resd 1
tx_fill:        resd 1
tx_cq_mask:     resd 1
tx_prod:        resd 1
tx_sq_phase:    resd 1
tx_cq_cons:     resd 1
tx_cq_phase:    resd 1
rx_cq_id:       resd 1
rx_cq_actual:   resd 1
rx_db:          resd 1
rx_fill:        resd 1
rx_cq_mask:     resd 1
rx_prod:        resd 1
rx_sq_phase:    resd 1
rx_cq_cons:     resd 1
rx_cq_phase:    resd 1
tx_ids:         resb ENA_COUNT
rx_ids:         resb ENA_COUNT
ena_mac:        resb 8
