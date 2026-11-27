; ============================================================================
; os/pci.asm — PCI configuration space, device scan, BARs, MMIO mapping
;
;   - Config access via mechanism #1 (I/O 0xCF8 / 0xCFC), 256-byte space:
;     enough for the standard header and the capability lists used by
;     virtio-net and ENA. bdf = bus << 8 | dev << 3 | fn.
;   - pci_find(vendor, device_mask...) scans buses 0..PCI_MAX_BUS.
;   - pci_bar(bdf, idx) decodes 32/64-bit memory BARs (base + size).
;   - mmio_map(phys, size, attr) remaps the 2 MiB pages covering an MMIO
;     range as UC (attr 0) or WC (attr 1, via PAT entry 4), adding page
;     directories for ranges above the boot-time 0..4 GiB identity map.
; ============================================================================

bits 64
default rel

%include "os_constants.inc"

%define PCI_MAX_BUS     16
%define PD_POOL_PAGES   8               ; page directories for MMIO above 4 GiB

extern pdpt_table
extern pd_tables

section .text

global pci_cfg_read32
global pci_cfg_write32
global pci_cfg_read16
global pci_cfg_write16
global pci_cfg_read8
global pci_find
global pci_bar
global pci_enable_mem_bm
global pci_find_cap
global mmio_map
global pat_set_wc

; uint32 pci_cfg_read32(uint16 bdf in edi, uint8 off in esi) -> eax
pci_cfg_read32:
    mov     eax, edi
    shl     eax, 8
    mov     ecx, esi
    and     ecx, 0xFC
    or      eax, ecx
    or      eax, 0x80000000
    mov     dx, 0xCF8
    out     dx, eax
    mov     dx, 0xCFC
    in      eax, dx
    ret

; void pci_cfg_write32(bdf edi, off esi, uint32 val edx)
pci_cfg_write32:
    mov     r8d, edx
    mov     eax, edi
    shl     eax, 8
    mov     ecx, esi
    and     ecx, 0xFC
    or      eax, ecx
    or      eax, 0x80000000
    mov     dx, 0xCF8
    out     dx, eax
    mov     dx, 0xCFC
    mov     eax, r8d
    out     dx, eax
    ret

; uint16 pci_cfg_read16(bdf edi, off esi) -> eax
pci_cfg_read16:
    push    rsi
    call    pci_cfg_read32
    pop     rcx
    and     ecx, 2
    shl     ecx, 3
    shr     eax, cl
    movzx   eax, ax
    ret

; uint8 pci_cfg_read8(bdf edi, off esi) -> eax
pci_cfg_read8:
    push    rsi
    call    pci_cfg_read32
    pop     rcx
    and     ecx, 3
    shl     ecx, 3
    shr     eax, cl
    movzx   eax, al
    ret

; void pci_cfg_write16(bdf edi, off esi, uint16 val edx) (read-modify-write)
pci_cfg_write16:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12d, esi
    movzx   r13d, dx
    call    pci_cfg_read32
    mov     ecx, r12d
    and     ecx, 2
    shl     ecx, 3
    mov     edx, 0xFFFF
    shl     edx, cl
    not     edx
    and     eax, edx
    mov     edx, r13d
    shl     edx, cl
    or      edx, eax
    mov     edi, ebx
    mov     esi, r12d
    call    pci_cfg_write32
    pop     r13
    pop     r12
    pop     rbx
    ret

; int32 pci_find(uint16 vendor in edi, uint16 dev_a in esi, uint16 dev_b in edx)
; -> eax = bdf of the first function with vendor and device == dev_a or dev_b
;    (dev_b = 0xFFFF: dev_a only), or -1.
pci_find:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi                   ; vendor
    mov     r13d, esi                   ; dev_a
    mov     r14d, edx                   ; dev_b
    xor     ebx, ebx                    ; bdf = 0
.lp:
    cmp     ebx, PCI_MAX_BUS << 8
    jae     .none
    mov     edi, ebx
    xor     esi, esi
    call    pci_cfg_read32              ; device << 16 | vendor
    cmp     ax, 0xFFFF
    je      .no_fn
    cmp     ax, r12w
    jne     .next
    shr     eax, 16
    cmp     eax, r13d
    je      .found
    cmp     eax, r14d
    je      .found
    jmp     .next
.no_fn:
    ; function 0 absent -> skip the whole device
    test    ebx, 7
    jnz     .next
    add     ebx, 8
    jmp     .lp
.next:
    ; single-function device: skip functions 1..7
    test    ebx, 7
    jnz     .inc
    mov     edi, ebx
    mov     esi, 0x0E
    call    pci_cfg_read8               ; header type
    test    al, 0x80
    jnz     .inc
    add     ebx, 8
    jmp     .lp
.inc:
    inc     ebx
    jmp     .lp
.found:
    mov     eax, ebx
    jmp     .ret
.none:
    mov     eax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; void pci_enable_mem_bm(bdf edi): command |= MEM (bit 1) | BUS MASTER (bit 2),
; INTx disabled (bit 10): drivers here are polled.
pci_enable_mem_bm:
    push    rbx
    mov     ebx, edi
    mov     esi, 0x04
    call    pci_cfg_read16
    or      eax, (1 << 1) | (1 << 2) | (1 << 10)
    mov     edx, eax
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_cfg_write16
    pop     rbx
    ret

; (rax = base, rdx = size) pci_bar(bdf edi, bar index esi)
; Memory BARs only (32 or 64-bit); rax = 0 for I/O or unimplemented BARs.
pci_bar:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     ebx, edi
    lea     r12d, [esi * 4 + 0x10]      ; BAR config offset
    mov     edi, ebx
    mov     esi, r12d
    call    pci_cfg_read32
    mov     r13d, eax                   ; original low
    test    eax, 1
    jnz     .none                       ; I/O BAR
    xor     r14d, r14d                  ; original high
    mov     r15d, eax
    and     r15d, 6
    cmp     r15d, 4                     ; 64-bit?
    jne     .size
    mov     edi, ebx
    lea     esi, [r12d + 4]
    call    pci_cfg_read32
    mov     r14d, eax
.size:
    ; Size probe with memory decode off: write all-ones, read back, restore
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_cfg_read16
    push    rax
    sub     rsp, 8
    mov     edx, eax
    and     edx, ~2
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_cfg_write16

    mov     edi, ebx
    mov     esi, r12d
    mov     edx, 0xFFFFFFFF
    call    pci_cfg_write32
    mov     edi, ebx
    mov     esi, r12d
    call    pci_cfg_read32
    mov     [rsp], eax                  ; probe low
    mov     edi, ebx
    mov     esi, r12d
    mov     edx, r13d
    call    pci_cfg_write32
    mov     dword [rsp + 4], 0xFFFFFFFF ; probe high (32-bit BAR)
    cmp     r15d, 4
    jne     .restore_cmd
    mov     edi, ebx
    lea     esi, [r12d + 4]
    mov     edx, 0xFFFFFFFF
    call    pci_cfg_write32
    mov     edi, ebx
    lea     esi, [r12d + 4]
    call    pci_cfg_read32
    mov     [rsp + 4], eax
    mov     edi, ebx
    lea     esi, [r12d + 4]
    mov     edx, r14d
    call    pci_cfg_write32
.restore_cmd:
    mov     r15, [rsp]                  ; probe value (high:low)
    mov     rdx, [rsp + 8]              ; original command register
    add     rsp, 16
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_cfg_write16

    mov     rax, r15
    and     rax, -16                    ; clear flag bits
    neg     rax                         ; size = ~mask + 1
    mov     rdx, rax
    mov     eax, r13d
    and     eax, -16
    mov     rcx, r14
    shl     rcx, 32
    or      rax, rcx                    ; base
    jmp     .ret
.none:
    xor     eax, eax
    xor     edx, edx
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; uint8 pci_find_cap(bdf edi, cap_id esi, start esi=0 -> first) -> eax = offset or 0
; edx = previous offset to continue after (0 = from the list head)
pci_find_cap:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12d, esi
    mov     r13d, edx
    test    r13d, r13d
    jnz     .continue
    mov     edi, ebx
    mov     esi, 0x06
    call    pci_cfg_read16              ; status
    test    eax, 0x10
    jz      .none
    mov     edi, ebx
    mov     esi, 0x34
    call    pci_cfg_read8
    jmp     .walk
.continue:
    mov     edi, ebx
    lea     esi, [r13d + 1]
    call    pci_cfg_read8               ; next pointer
.walk:
    and     eax, 0xFC
    jz      .none
    mov     r13d, eax
    mov     edi, ebx
    mov     esi, r13d
    call    pci_cfg_read8               ; cap id
    cmp     eax, r12d
    je      .found
    jmp     .continue
.found:
    mov     eax, r13d
    jmp     .ret
.none:
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; void mmio_map(uint64 phys rdi, uint64 size rsi, uint32 attr edx)
; attr 0 = UC (PCD|PWT), 1 = WC (PAT bit -> PAT entry 4, see pat_set_wc).
mmio_map:
    push    rbx
    push    r12
    push    r13
    lea     r12, [rdi + rsi]            ; end
    mov     rbx, rdi
    and     rbx, -0x200000              ; 2 MiB aligned start
    mov     r13d, 0x83 | 0x18           ; P | RW | PS | PWT | PCD (UC)
    test    edx, edx
    jz      .lp
    mov     r13d, 0x83 | 0x1000         ; P | RW | PS | PAT (entry 4 = WC)
.lp:
    cmp     rbx, r12
    jae     .flush
    mov     rax, rbx
    shr     rax, 30                     ; PDPT index (1 GiB)
    cmp     rax, 512
    jae     .flush                      ; > 512 GiB: unsupported
    cmp     rax, 4
    jb      .low
    ; High MMIO: ensure a page directory for this 1 GiB slot
    lea     rcx, [rel pdpt_table]
    mov     rdx, [rcx + rax * 8]
    test    rdx, 1
    jnz     .have_pd
    mov     edx, [rel pd_pool_used]
    cmp     edx, PD_POOL_PAGES
    jae     .next                       ; pool exhausted: leave unmapped
    inc     dword [rel pd_pool_used]
    shl     rdx, 12
    lea     r8, [rel pd_pool]
    add     rdx, r8                     ; zeroed (.bss) page directory
    mov     r8, rdx
    or      r8, 3
    mov     [rcx + rax * 8], r8
.have_pd:
    and     rdx, -4096
    mov     rax, rbx
    shr     rax, 21
    and     eax, 511
    lea     rdx, [rdx + rax * 8]
    jmp     .store
.low:
    lea     rdx, [rel pd_tables]
    mov     rax, rbx
    shr     rax, 21                     ; 0 .. 2047
    lea     rdx, [rdx + rax * 8]
.store:
    mov     rax, rbx
    or      rax, r13
    mov     [rdx], rax
.next:
    add     rbx, 0x200000
    jmp     .lp
.flush:
    mov     rax, cr3
    mov     cr3, rax                    ; flush TLB
    pop     r13
    pop     r12
    pop     rbx
    ret

; void pat_set_wc(void): IA32_PAT entry 4 := WC (0x01); entries 0..3 unchanged.
; Must run on every CPU that touches a WC mapping (only the BSP here).
pat_set_wc:
    mov     ecx, 0x277
    rdmsr
    and     edx, 0xFFFFFF00
    or      edx, 0x01
    wrmsr
    wbinvd
    ret

section .bss
alignb 4096
pd_pool:        resb PD_POOL_PAGES * 4096
pd_pool_used:   resd 1
