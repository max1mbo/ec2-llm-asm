; ============================================================================
; ec2pci.asm — PCI helpers for ENA and NVMe (EC2 fork; NIC drivers use shared/pci)
;
;   - Config access via mechanism #1 (I/O 0xCF8 / 0xCFC), 256-byte space:
;     enough for the standard header and the capability lists used by
;     ENA and NVMe. bdf = bus << 8 | dev << 3 | fn.
;   - pci_find(vendor, device_mask...) scans buses 0..PCI_MAX_BUS.
;   - pci_bar_sz(bdf, idx) decodes 32/64-bit memory BARs (base + size).
;   - mmio_map(phys, size, attr) remaps the 2 MiB pages covering an MMIO
;     range as UC (attr 0) or WC (attr 1, via PAT entry 4), adding page
;     directories for ranges above the boot-time 0..4 GiB identity map.
; ============================================================================

bits 64
default rel

%include "os_constants.inc"

%define PCI_MAX_BUS     256
%define PD_POOL_PAGES   8               ; PDs / PDPTs for MMIO above 4 GiB

extern pdpt_table
extern pml4_table
extern pd_tables
extern console_write_cstr
extern write_hex64_raw

section .text

global pci_cfg_read32
global pci_cfg_write32
global pci_cfg_read16
global pci_cfg_write16
global pci_cfg_read8
global pci_find
global pci_bar_sz
global pci_enable_mem_bm
global pci_find_cap
global mmio_map
global pat_set_wc
global pci_dump
global pci_enable_bridges
global pci_assign_bar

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

; (rax = base, rdx = size) pci_bar_sz(bdf edi, bar index esi)
; Memory BARs only (32 or 64-bit); rax = 0 for I/O or unimplemented BARs.
pci_bar_sz:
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

; uint64 pci_assign_bar(bdf edi, bar index esi) -> rax = base (0 = failed)
; If firmware left a memory BAR unassigned (base 0, seen on EC2 m7i-flex
; for ENA behind PCIe bridges), place it at the start of the parent bridge's
; window: the prefetchable window for prefetchable BARs, else the memory
; window, aligned to the BAR size. Assigned BARs are returned unchanged.
pci_assign_bar:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     ebx, edi                    ; bdf
    mov     r12d, esi                   ; bar index
    call    pci_bar_sz                     ; rax = base, rdx = size
    test    rax, rax
    jnz     .ret
    test    rdx, rdx
    jz      .fail                       ; I/O or unimplemented
    mov     r13, rdx                    ; size
    lea     r14d, [r12d * 4 + 0x10]     ; BAR offset
    mov     edi, ebx
    mov     esi, r14d
    call    pci_cfg_read32
    mov     r15d, eax                   ; BAR flags (bit 3 prefetch, bits 2:1 type)

    ; parent bridge: secondary bus == our bus
    mov     ebp, ebx
    shr     ebp, 8                      ; our bus
    xor     ecx, ecx
.find:
    cmp     ecx, 0x10000
    jae     .fail
    mov     [rsp], ecx
    mov     edi, ecx
    mov     esi, 0x08
    call    pci_cfg_read32
    shr     eax, 16
    cmp     eax, 0x0604
    jne     .fnext
    mov     edi, [rsp]
    mov     esi, 0x18
    call    pci_cfg_read32
    shr     eax, 8
    and     eax, 0xFF                   ; secondary bus
    cmp     eax, ebp
    je      .bridge
.fnext:
    mov     ecx, [rsp]
    inc     ecx
    jmp     .find

.bridge:
    test    r15d, 8                     ; prefetchable?
    jz      .memwin
    mov     edi, [rsp]
    mov     esi, 0x24
    call    pci_cfg_read32
    mov     r8d, eax                    ; limit:base (16 bits each)
    mov     edi, [rsp]
    mov     esi, 0x28
    call    pci_cfg_read32
    mov     r9d, eax                    ; base upper 32
    mov     edi, [rsp]
    mov     esi, 0x2C
    call    pci_cfg_read32
    mov     r10d, eax                   ; limit upper 32
    mov     eax, r8d
    and     eax, 0xFFF0
    shl     rax, 16
    mov     rcx, r9
    shl     rcx, 32
    or      rax, rcx                    ; window base
    mov     edx, r8d
    shr     edx, 16
    and     edx, 0xFFF0
    shl     rdx, 16
    or      rdx, 0xFFFFF
    mov     rcx, r10
    shl     rcx, 32
    or      rdx, rcx                    ; window limit
    jmp     .place
.memwin:
    mov     edi, [rsp]
    mov     esi, 0x20
    call    pci_cfg_read32
    mov     edx, eax
    and     eax, 0xFFF0
    shl     rax, 16                     ; base
    shr     edx, 16
    and     edx, 0xFFF0
    shl     rdx, 16
    or      rdx, 0xFFFFF                ; limit
.place:
    cmp     rax, rdx
    ja      .fail                       ; window disabled
    mov     [rsp], rdx                  ; window limit
.align:
    lea     rcx, [r13 - 1]
    add     rax, rcx
    not     rcx
    and     rax, rcx                    ; aligned base
    lea     rcx, [rax + r13 - 1]
    cmp     rcx, [rsp]
    ja      .fail                       ; does not fit
    mov     rbp, rax
    ; not over another BAR of this device (EC2 m7i-flex leaves ENA's
    ; BAR 0, 1 (MSI-X) and 2 unassigned, two of them in one window)
    mov     edi, ebx
    mov     esi, r12d
    mov     rdx, rbp
    mov     rcx, r13
    call    bar_overlap
    test    rax, rax
    jnz     .align                      ; retry after the overlapping BAR
    ; write BAR (memory decode off meanwhile)
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_cfg_read16
    mov     [rsp], eax
    mov     edx, eax
    and     edx, ~2
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_cfg_write16
    mov     edx, r15d
    and     edx, 0xF
    or      edx, ebp                    ; low 32 bits | flags
    mov     edi, ebx
    mov     esi, r14d
    call    pci_cfg_write32
    mov     eax, r15d
    and     eax, 6
    cmp     eax, 4                      ; 64-bit BAR
    jne     .cmd
    mov     rdx, rbp
    shr     rdx, 32
    mov     edi, ebx
    lea     esi, [r14d + 4]
    call    pci_cfg_write32
.cmd:
    mov     edx, [rsp]
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_cfg_write16
    mov     rax, rbp
    jmp     .ret
.fail:
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; rax = end of the first assigned memory BAR of bdf edi, other than index
; esi, that overlaps [rdx, rdx + rcx); 0 if none
bar_overlap:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     ebx, edi
    mov     r12d, esi
    mov     r13, rdx
    mov     r14, rcx
    xor     r15d, r15d                  ; BAR index
.lp:
    cmp     r15d, 6
    jae     .none
    mov     edi, ebx
    lea     esi, [r15d * 4 + 0x10]
    call    pci_cfg_read32
    mov     ebp, 1                      ; BAR slots taken by this one
    test    eax, 1
    jnz     .next                       ; I/O
    and     eax, 6
    cmp     eax, 4
    jne     .chk
    mov     ebp, 2                      ; 64-bit
.chk:
    cmp     r15d, r12d
    je      .next
    mov     edi, ebx
    mov     esi, r15d
    call    pci_bar_sz                     ; rax base, rdx size
    test    rax, rax
    jz      .next
    lea     rcx, [r13 + r14]
    cmp     rax, rcx
    jae     .next                       ; starts after the range
    add     rax, rdx                    ; end
    cmp     rax, r13
    ja      .ret                        ; ends inside: overlap
.next:
    add     r15d, ebp
    jmp     .lp
.none:
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; void pci_enable_bridges(void): MEM | BUS MASTER on every PCI-to-PCI bridge
; (class 0x0604), so devices behind them (EC2: ENA on bus 0x27) can DMA.
pci_enable_bridges:
    push    rbx
    xor     ebx, ebx
.lp:
    cmp     ebx, 0x10000
    jae     .done
    mov     edi, ebx
    xor     esi, esi
    call    pci_cfg_read32
    cmp     ax, 0xFFFF
    je      .skip_dev
    mov     edi, ebx
    mov     esi, 0x08
    call    pci_cfg_read32
    shr     eax, 16
    cmp     eax, 0x0604
    jne     .next
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_cfg_read16
    or      eax, (1 << 1) | (1 << 2)
    mov     edx, eax
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_cfg_write16
.next:
    test    ebx, 7
    jnz     .inc
    mov     edi, ebx
    mov     esi, 0x0E
    call    pci_cfg_read8
    test    al, 0x80
    jnz     .inc
.skip_dev:
    test    ebx, 7
    jnz     .inc
    add     ebx, 8
    jmp     .lp
.inc:
    inc     ebx
    jmp     .lp
.done:
    pop     rbx
    ret

; void pci_dump(void): "[pci] bb:dd.f vvvv:dddd class cccccc" for every
; function on buses 0..255 (diagnostics when no NIC is found).
pci_dump:
    push    rbx
    push    r12
    push    r13
    xor     ebx, ebx
    xor     r13d, r13d                  ; functions found
.lp:
    cmp     ebx, 0x10000
    jae     .done
    mov     edi, ebx
    xor     esi, esi
    call    pci_cfg_read32
    cmp     ax, 0xFFFF
    je      .skip_dev
    mov     r12d, eax
    inc     r13d
    lea     rdi, [rel d_pre]
    call    console_write_cstr
    mov     edi, ebx
    call    write_hex64_raw
    lea     rdi, [rel d_id]
    call    console_write_cstr
    mov     edi, r12d
    call    write_hex64_raw
    lea     rdi, [rel d_cls]
    call    console_write_cstr
    mov     edi, ebx
    mov     esi, 0x08
    call    pci_cfg_read32
    mov     edi, eax
    call    write_hex64_raw
    ; bridges: bus numbers (0x18), mem window (0x20), pref window (0x24/28/2C), cmd
    mov     edi, ebx
    mov     esi, 0x08
    call    pci_cfg_read32
    shr     eax, 16
    cmp     eax, 0x0604
    jne     .no_br
    mov     r12d, 0x18
.br_lp:
    lea     rdi, [rel d_br]
    call    console_write_cstr
    mov     edi, ebx
    mov     esi, r12d
    call    pci_cfg_read32
    mov     edi, eax
    call    write_hex64_raw
    add     r12d, 4
    cmp     r12d, 0x30
    jb      .br_lp
    lea     rdi, [rel d_cmd]
    call    console_write_cstr
    mov     edi, ebx
    mov     esi, 0x04
    call    pci_cfg_read32
    mov     edi, eax
    call    write_hex64_raw
.no_br:
    lea     rdi, [rel d_nl]
    call    console_write_cstr
    test    ebx, 7
    jnz     .inc
    mov     edi, ebx
    mov     esi, 0x0E
    call    pci_cfg_read8
    test    al, 0x80
    jnz     .inc
.skip_dev:
    test    ebx, 7
    jnz     .inc
    add     ebx, 8
    jmp     .lp
.inc:
    inc     ebx
    jmp     .lp
.done:
    lea     rdi, [rel d_cnt]
    call    console_write_cstr
    mov     edi, r13d
    call    write_hex64_raw
    lea     rdi, [rel d_nl]
    call    console_write_cstr
    pop     r13
    pop     r12
    pop     rbx
    ret

; void mmio_map(uint64 phys rdi, uint64 size rsi, uint32 attr edx)
; attr 0 = UC (PCD|PWT), 1 = WC (PAT bit -> PAT entry 4, see pat_set_wc).
; Below 16 GiB the boot identity map already has page directories; above, the
; page directory - and above 512 GiB also the PDPT under its own PML4 entry -
; comes from pd_pool (QEMU with -cpu host and a few GiB of RAM puts 64-bit BARs
; at 0x3800_0000_0000). Canonical lower half only (< 128 TiB).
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
    shr     rax, 39                     ; PML4 index (512 GiB)
    cmp     rax, 256
    jae     .flush                      ; not in the canonical lower half
    lea     rcx, [rel pdpt_table]
    test    rax, rax
    jz      .first_512g
    ; above 512 GiB: ensure a PDPT for this PML4 slot
    lea     r9, [rel pml4_table]
    lea     r9, [r9 + rax * 8]
    mov     rdx, [r9]
    test    edx, 1
    jnz     .have_pdpt
    call    pool_page
    jc      .next                       ; pool exhausted: leave unmapped
    lea     r8, [rdx + 3]
    mov     [r9], r8
.have_pdpt:
    and     rdx, -4096
    mov     rcx, rdx
    mov     rax, rbx
    shr     rax, 30
    and     eax, 511                    ; PDPT index (1 GiB)
    jmp     .need_pd
.first_512g:
    mov     rax, rbx
    shr     rax, 30                     ; PDPT index (1 GiB)
    cmp     rax, 4
    jb      .low
.need_pd:
    ; High MMIO: ensure a page directory for this 1 GiB slot (PDPT rcx)
    lea     r9, [rcx + rax * 8]
    mov     rdx, [r9]
    test    edx, 1
    jnz     .have_pd
    call    pool_page
    jc      .next
    lea     r8, [rdx + 3]
    mov     [r9], r8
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

; pool_page -> rdx = a zeroed (.bss) page-table page from pd_pool, CF = 1 if
; the pool is exhausted. Clobbers rdx, r8.
pool_page:
    mov     edx, [rel pd_pool_used]
    cmp     edx, PD_POOL_PAGES
    jae     .none
    inc     dword [rel pd_pool_used]
    shl     rdx, 12
    lea     r8, [rel pd_pool]
    add     rdx, r8
    clc
    ret
.none:
    stc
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

section .rodata
d_pre:  db "[pci] bdf=0x", 0
d_id:   db " id=0x", 0
d_cls:  db " class/rev=0x", 0
d_cnt:  db "[pci] functions found: 0x", 0
d_nl:   db 10, 0
d_br:   db " w=0x", 0
d_cmd:  db " cmd=0x", 0

section .bss
alignb 4096
pd_pool:        resb PD_POOL_PAGES * 4096
pd_pool_used:   resd 1
