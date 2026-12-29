; ============================================================================
; os/boot.asm — Multiboot 1 Entry (32-bit) -> 64-bit Long Mode + AVX2/FMA + IDT
;
; Boot sequence:
;   1. Multiboot 1 header (0x1BADB002) within first 8 KiB of ELF.
;   2. 32-bit _start saves Multiboot magic/info, constructs 4-level page tables
;      identity-mapping 0..16 GiB with 2 MiB huge pages (UC on 0xFE000000..4GiB
;      for Local APIC MMIO), enables PAE + EFER.LME + CR0.PG, loads 64-bit GDT,
;      and far-jumps to 64-bit Long Mode.
;   2b. UEFI path: BOOTX64.EFI (uefi_loader.asm) enters uefi_entry64 already in
;      long mode; it builds the same identity map and joins at long_mode_start.
;   3. 64-bit long_mode_start records initial RDTSC, installs minimal exception
;      IDT, verifies CPUID (AVX2+FMA+F16C, or AVX+SSSE3+SSE4.1 with AVX1=1), enables SSE/AVX/OSXSAVE/XCR0=7/MXCSR, and
;      enters kernel_main.
; ============================================================================

%include "os_constants.inc"
%include "isa.inc"
%include "uefi_handoff.inc"

%ifndef SSE2
%define SSE2 0
%endif

extern _bss_start
extern _bss_end
extern kernel_main
extern serial_putc
extern console_write_cstr
extern g_vga_base
extern write_hex64_raw
extern g_apic_x2
extern g_smp_apic_base

global _start
global enable_avx_fpu
global idt_load
global gdt64_ptr
global idt64_ptr
global pml4_table
global pdpt_table
global pd_tables
global g_mb_magic
global g_mb_info
global g_boot_tsc
global g_has_avx2_fma
global g_boot_path
global g_uefi_model_base
global g_uefi_model_size
global g_uefi_rsdp
global msr_rd_safe
global msr_wr_safe
global g_rsdp_ptr
global g_boot_proto

; ============================================================================
; Multiboot 1 Header (must reside in first 8192 bytes of ELF file)
; + Multiboot 2 Header (first 32 KiB, 8-byte aligned). GRUB `multiboot2`
; passes the ACPI RSDP as a tag, which is the only way to find ACPI tables
; under UEFI (e.g. EC2 Nitro in uefi boot mode). QEMU -kernel uses MB1.
; ============================================================================
%define MB2_HDR_LEN 24
%define MB1_MMAP_MAX 128                ; synthesized mmap capacity
section .multiboot align=8
    dd MB_HEADER_MAGIC
    dd MB_HEADER_FLAGS
    dd MB_HEADER_CHECKSUM
    dd 0, 0, 0, 0, 0            ; address fields (unused: flags bit 16 clear, ELF used)
    dd MB_VIDEO_EGA_TEXT        ; mode_type: EGA text on BIOS, GOP framebuffer on UEFI
    dd VGA_COLS, VGA_ROWS, 0    ; width, height, depth

; UEFI kernel header (see uefi_handoff.inc). Ignored by Multiboot loaders;
; BOOTX64.EFI scans the first 8 KiB of the image for it to find uefi_entry64.
align 8
uefi_kernel_header:
    dq UEFI_KHDR_MAGIC
    dq uefi_entry64
    dd UEFI_HANDOFF_VERSION
    dd 0

mb2_header:                             ; MB2 header must be 8-byte aligned
%if (mb2_header - $$) % 8
%error "Multiboot 2 header is not 8-byte aligned"
%endif
    dd MB2_HEADER_MAGIC
    dd 0                                ; architecture: i386 protected mode
    dd MB2_HDR_LEN
    dd 0x100000000 - (MB2_HEADER_MAGIC + 0 + MB2_HDR_LEN)
    dw 0, 0                             ; end tag: type 0, flags 0
    dd 8                                ;          size 8
mb2_header_end:
%if (mb2_header_end - mb2_header) != MB2_HDR_LEN
%error "Multiboot 2 header length mismatch"
%endif

; ============================================================================
; 32-bit Protected Mode Bootstrap
; ============================================================================
section .text.boot
bits 32
default abs

_start:
    cli
    cld

    ; Preserve Multiboot magic (eax) and info ptr (ebx) across .bss zeroing
    mov     esi, eax
    mov     ebp, ebx

    ; Explicitly zero .bss so every Multiboot loader (QEMU, GRUB BIOS/UEFI) starts clean
    mov     edi, _bss_start
    mov     ecx, _bss_end
    sub     ecx, edi
    shr     ecx, 2
    xor     eax, eax
    rep     stosd

    ; Console text cells start at VGA text memory; fb_init may swap in a shadow
    mov     dword [g_vga_base], VGA_MEM

    ; Set up temporary 32-bit stack at top of BSP stack
    mov     esp, bsp_stack_top

    ; Save Multiboot 1 magic and info pointer
    mov     [g_mb_magic], esi
    mov     [g_mb_info], ebp

    ; Capture earliest possible RDTSC right at boot entry
    rdtsc
    mov     [g_boot_tsc], eax
    mov     [g_boot_tsc + 4], edx

    ; Zero page tables (PML4 + PDPT + 16 PDs = 18 pages = 72 KiB)
    mov     edi, pml4_table
    xor     eax, eax
    mov     ecx, (18 * 4096) / 4
    rep     stosd

    ; PML4[0] -> pdpt_table | Present | Writable (0x03)
    mov     eax, pdpt_table
    or      eax, 0x03
    mov     [pml4_table], eax

    ; PDPT[0..15] -> 16 page directories (16 GiB identity mapping)
    mov     eax, pd_tables
    or      eax, 0x03
    mov     edi, pdpt_table
    mov     ecx, 16
.fill_pdpt:
    mov     [edi], eax
    mov     dword [edi + 4], 0
    add     eax, 4096
    add     edi, 8
    dec     ecx
    jnz     .fill_pdpt

    ; Fill 16 * 512 = 8192 PD entries: identity-map 0..16 GiB
    ; Each PDE maps 2 MiB. EDX tracks the high 32 bits of the physical address.
    ; Preserve UC MMIO flags for 0xFE000000..0xFFFFFFFF in the first 4 GiB.
    mov     edi, pd_tables
    xor     ebx, ebx                    ; physical address low 32 bits
    xor     edx, edx                    ; physical address high 32 bits
    xor     ecx, ecx                    ; entry index 0..8191
.fill_pd:
    mov     eax, ebx

    ; 0..2031: normal RAM mappings
    ; 2032..2047: original MMIO range (0xFE000000..0xFFFFFFFF)
    ; 2048..8191: high-memory mappings (4..16 GiB), normal RAM flags
    cmp     ecx, 2032
    jb      .normal_flags

    cmp     ecx, 2048
    jb      .mmio_flags

.normal_flags:
    or      eax, 0x83
    jmp     .store_pde

.mmio_flags:
    or      eax, 0x9B

.store_pde:
    mov     [edi], eax
    mov     [edi + 4], edx              ; high 32 bits of physical address
    add     edi, 8
    add     ebx, 0x00200000             ; advance by 2 MiB
    adc     edx, 0                     ; carry into high 32 bits
    inc     ecx
    cmp     ecx, 8192
    jb      .fill_pd

    ; Load CR3 with PML4 physical address
    mov     eax, pml4_table
    mov     cr3, eax

    ; Enable PAE (CR4.PAE = bit 5)
    mov     eax, cr4
    or      eax, (1 << 5)
    mov     cr4, eax

    ; Enable Long Mode in IA32_EFER MSR (0xC0000080, bit 8 = LME)
    mov     ecx, 0xC0000080
    rdmsr
    or      eax, (1 << 8)
    wrmsr

    ; Enable Paging (CR0.PG = bit 31, CR0.PE = bit 0)
    mov     eax, cr0
    or      eax, 0x80000001
    mov     cr0, eax

    ; Load 64-bit GDT and far jump into 64-bit Long Mode
    lgdt    [gdt64_ptr]
    jmp     0x08:long_mode_start

; ============================================================================
; 64-bit Long Mode Entry
; ============================================================================
section .text
bits 64
default rel

long_mode_start:
    mov     ax, 0x10
    mov     ds, ax
    mov     es, ax
    mov     ss, ax
    mov     fs, ax
    mov     gs, ax

    lea     rsp, [rel bsp_stack_top]
    and     rsp, -16

    ; Clean RFLAGS (IF=0, DF=0)
    push    0
    popfq

    ; Build & load minimal 32-entry exception IDT (catches any CPU fault cleanly)
    call    idt_setup_and_load

    ; Check CPUID for XSAVE + AVX + FMA + AVX2 (AVX1=1: XSAVE + AVX + SSSE3 + SSE4.1)
    call    check_cpu_features
    mov     [rel g_has_avx2_fma], eax
    test    eax, eax
    jz      .skip_avx
    call    enable_avx_fpu
.skip_avx:

    ; Normalize Multiboot 2 boot info into the Multiboot 1 layout used below
    call    mb2_to_mb1

    ; Enter bare-metal OS kernel
    call    kernel_main

.halt_forever:
    cli
    hlt
    jmp     .halt_forever

; ============================================================================
; 64-bit UEFI Entry (from BOOTX64.EFI after ExitBootServices)
;
; In:  64-bit long mode, firmware page tables/GDT, interrupts in any state,
;      RDI = handoff struct (uefi_handoff.inc, below 4 GiB).
; Out: same machine state as the Multiboot path at long_mode_start: our own
;      16 GiB identity map, our GDT, zeroed .bss, g_mb_magic/g_mb_info pointing
;      at the loader-synthesized MB1 info block, plus the 64-bit model
;      base/size in g_uefi_model_base/size.
; The firmware stack is abandoned; no stack is used before bsp_stack_top.
; ============================================================================
uefi_entry64:
    cli
    cld
    mov     r12, rdi                    ; handoff (outside kernel image)

    mov     rax, HANDOFF_MAGIC
    cmp     [r12 + HO_MAGIC], rax
    jne     .bad_handoff

    ; Zero .bss (page tables, stacks, globals) exactly like _start does
    lea     rdi, [rel _bss_start]
    lea     rcx, [rel _bss_end]
    sub     rcx, rdi
    shr     rcx, 3
    xor     eax, eax
    rep     stosq

    ; Console text cells start at VGA text memory, as in _start; fb_init may
    ; swap in a shadow. Left at 0, vga_clear/vga_putc would write from
    ; physical 0 (IVT/BDA).
    mov     qword [rel g_vga_base], VGA_MEM

    lea     rsp, [rel bsp_stack_top]

    rdtsc
    mov     [rel g_boot_tsc], eax
    mov     [rel g_boot_tsc + 4], edx

    ; Present the loader's MB1-format info block to the unchanged kernel paths
    mov     dword [rel g_mb_magic], MB_BOOTLOADER_MAGIC
    mov     rax, [r12 + HO_MBI_PTR]
    mov     [rel g_mb_info], eax        ; loader guarantees < 4 GiB
    mov     rax, [r12 + HO_MODEL_BASE]
    mov     [rel g_uefi_model_base], rax
    mov     rax, [r12 + HO_MODEL_SIZE]
    mov     [rel g_uefi_model_size], rax
    mov     rax, [r12 + HO_RSDP]
    mov     [rel g_uefi_rsdp], rax
    mov     dword [rel g_boot_path], BOOT_PATH_UEFI

    ; Build the same 16 GiB identity map as the 32-bit path
    call    build_identity_map64

    ; Drop firmware global TLB entries (CR4.PGE off), then switch CR3
    mov     rax, cr4
    and     rax, ~(1 << 7)
    mov     cr4, rax
    lea     rax, [rel pml4_table]
    mov     cr3, rax

    ; Load our GDT and reload CS = 0x08 via far return
    lgdt    [rel gdt64_ptr]
    push    0x08
    lea     rax, [rel long_mode_start]
    push    rax
    retfq

.bad_handoff:
    cli
    hlt
    jmp     .bad_handoff

; ----------------------------------------------------------------------------
; build_identity_map64: 64-bit twin of the 32-bit page-table builder in _start.
; PML4[0] -> PDPT[0..15] -> 16 PDs x 512 x 2 MiB = 0..16 GiB identity map.
; 0xFE000000..0xFFFFFFFF (PDE 2032..2047) mapped UC for LAPIC/IOAPIC MMIO.
; Assumes the tables are already zero (.bss).
; ----------------------------------------------------------------------------
build_identity_map64:
    lea     rax, [rel pdpt_table]
    or      rax, 0x03
    mov     [rel pml4_table], rax

    lea     rax, [rel pd_tables]
    or      rax, 0x03
    lea     rdi, [rel pdpt_table]
    mov     ecx, 16
.pdpt:
    mov     [rdi], rax
    add     rax, 4096
    add     rdi, 8
    dec     ecx
    jnz     .pdpt

    lea     rdi, [rel pd_tables]
    xor     eax, eax                    ; physical address
    xor     ecx, ecx                    ; PDE index 0..8191
.pd:
    mov     rdx, rax
    cmp     ecx, 2032
    jb      .ram
    cmp     ecx, 2048
    jb      .mmio
.ram:
    or      rdx, 0x83                   ; P | RW | PS
    jmp     .store
.mmio:
    or      rdx, 0x9B                   ; P | RW | PWT | PCD | PS
.store:
    mov     [rdi], rdx
    add     rdi, 8
    add     rax, 0x00200000
    inc     ecx
    cmp     ecx, 8192
    jb      .pd
    ret

; ----------------------------------------------------------------------------
; void mb2_to_mb1(void)
; If booted via Multiboot 2, walks the MB2 tag list and synthesizes an MB1
; info struct (cmdline, first module, basic meminfo, mmap) in .bss, so the
; rest of the kernel stays MB1-only. Copies the ACPI RSDP from tag 15 (v2)
; or tag 14 (v1) into g_rsdp_copy and sets g_rsdp_ptr.
; ----------------------------------------------------------------------------
mb2_to_mb1:
    mov     dword [rel g_boot_proto], 1
    cmp     dword [rel g_mb_magic], MB2_BOOTLOADER_MAGIC
    jne     .ret
    mov     dword [rel g_boot_proto], 2
    push    rbx
    push    r12

    mov     esi, [rel g_mb_info]        ; rsi = MB2 info (phys, < 4 GiB)
    lea     rdi, [rel mb1_synth]
    mov     ebx, [rsi]                  ; total_size
    lea     r8, [rsi + rbx]             ; end of tag list
    add     rsi, 8                      ; first tag
    xor     r12d, r12d                  ; 1 once an ACPI v2 RSDP was taken

.tag:
    lea     rax, [rsi + 8]
    cmp     rax, r8
    ja      .done
    mov     eax, [rsi + 0]              ; type
    mov     r9d, [rsi + 4]              ; size (excl. padding)
    cmp     eax, MB2_TAG_END
    je      .done
    cmp     r9d, 8
    jb      .done
    cmp     eax, MB2_TAG_CMDLINE
    je      .t_cmdline
    cmp     eax, MB2_TAG_MODULE
    je      .t_module
    cmp     eax, MB2_TAG_BASIC_MEM
    je      .t_mem
    cmp     eax, MB2_TAG_MMAP
    je      .t_mmap
    cmp     eax, MB2_TAG_ACPI_NEW
    je      .t_acpi_new
    cmp     eax, MB2_TAG_ACPI_OLD
    je      .t_acpi_old
.next:
    add     r9d, 7
    and     r9d, ~7
    add     rsi, r9
    jmp     .tag

.t_cmdline:
    lea     rax, [rsi + 8]
    mov     [rdi + MBI_CMDLINE], eax
    or      dword [rdi + MBI_FLAGS], 0x04
    jmp     .next

.t_module:
    cmp     dword [rdi + MBI_MODS_COUNT], 0
    jne     .next                       ; only the first module (the .asmbin)
    lea     rdx, [rel mb1_mod]
    mov     eax, [rsi + 8]
    mov     [rdx + MB_MOD_START], eax
    mov     eax, [rsi + 12]
    mov     [rdx + MB_MOD_END], eax
    lea     rax, [rsi + 16]
    mov     [rdx + MB_MOD_STRING], eax
    mov     dword [rdi + MBI_MODS_COUNT], 1
    mov     [rdi + MBI_MODS_ADDR], edx
    or      dword [rdi + MBI_FLAGS], 0x08
    jmp     .next

.t_mem:
    mov     eax, [rsi + 8]
    mov     [rdi + MBI_MEM_LOWER], eax
    mov     eax, [rsi + 12]
    mov     [rdi + MBI_MEM_UPPER], eax
    or      dword [rdi + MBI_FLAGS], 0x01
    jmp     .next

.t_mmap:
    ; MB2: {u32 entry_size, u32 version, entries {u64 base, u64 len, u32 type, u32 rsvd}}
    ; MB1: entries {u32 size=20, u64 base, u64 len, u32 type}
    mov     r10d, [rsi + 8]             ; entry_size
    cmp     r10d, 20
    jb      .next
    lea     r11, [rsi + 16]             ; src entry
    lea     rcx, [rsi + r9]             ; src end
    lea     rdx, [rel mb1_mmap]         ; dst entry
    lea     rbx, [rdx + MB1_MMAP_MAX * 24]
.mm_lp:
    lea     rax, [r11 + 20]
    cmp     rax, rcx
    ja      .mm_done
    cmp     rdx, rbx
    jae     .mm_done
    mov     dword [rdx + 0], 20
    mov     rax, [r11 + 0]
    mov     [rdx + 4], rax
    mov     rax, [r11 + 8]
    mov     [rdx + 12], rax
    mov     eax, [r11 + 16]
    mov     [rdx + 20], eax
    add     rdx, 24
    add     r11, r10
    jmp     .mm_lp
.mm_done:
    lea     rax, [rel mb1_mmap]
    mov     [rdi + MBI_MMAP_ADDR], eax
    sub     rdx, rax
    mov     [rdi + MBI_MMAP_LENGTH], edx
    or      dword [rdi + MBI_FLAGS], 0x40
    jmp     .next

.t_acpi_new:
    mov     r12d, 1
    jmp     .copy_rsdp
.t_acpi_old:
    test    r12d, r12d
    jnz     .next                       ; v2 RSDP already taken
.copy_rsdp:
    ; Copy up to 36 bytes of the RSDP (v1 = 20 B, v2 = 36 B)
    mov     ecx, r9d
    sub     ecx, 8
    cmp     ecx, 36
    jbe     .cp_len
    mov     ecx, 36
.cp_len:
    push    rsi
    push    rdi
    add     rsi, 8
    lea     rdi, [rel g_rsdp_copy]
    rep     movsb
    pop     rdi
    pop     rsi
    lea     rax, [rel g_rsdp_copy]
    mov     [rel g_rsdp_ptr], rax
    jmp     .next

.done:
    mov     dword [rel g_mb_magic], MB_BOOTLOADER_MAGIC
    lea     rax, [rel mb1_synth]
    mov     [rel g_mb_info], eax
    pop     r12
    pop     rbx
.ret:
    ret

; ----------------------------------------------------------------------------
; uint32 check_cpu_features(void) -> eax = 1 if XSAVE+AVX+FMA+F16C+AVX2 supported
;                                     (AVX1=1: XSAVE+AVX+SSSE3+SSE4.1)
; ----------------------------------------------------------------------------
check_cpu_features:
    push    rbx
    mov     eax, 1
    cpuid
%if AVX1
    ; AVX1 build: ECX bit 9 (SSSE3), bit 19 (SSE4.1), bit 26 (XSAVE), bit 28 (AVX)
    mov     edx, (1 << 9) | (1 << 19) | (1 << 26) | (1 << 28)
    and     ecx, edx
    cmp     ecx, edx
%elif SSE2
    ; EDX: bit 24 (FXSR), bit 26 (SSE2) -- the x86-64 baseline; nothing newer needed
    mov     eax, (1 << 24) | (1 << 26)
    and     edx, eax
    cmp     edx, eax
%endif
%if AVX1 || SSE2
    jne     .no
    mov     eax, 1
    pop     rbx
    ret
%endif
    ; ECX: bit 12 (FMA), bit 26 (XSAVE), bit 28 (AVX), bit 29 (F16C)
    mov     edx, (1 << 12) | (1 << 26) | (1 << 28) | (1 << 29)
    and     ecx, edx
    cmp     ecx, edx
    jne     .no

    ; Check max leaf >= 7
    xor     eax, eax
    cpuid
    cmp     eax, 7
    jb      .no

    mov     eax, 7
    xor     ecx, ecx
    cpuid
    ; EBX: bit 5 (AVX2)
    test    ebx, (1 << 5)
    jz      .no

    mov     eax, 1
    pop     rbx
    ret
.no:
    xor     eax, eax
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void enable_avx_fpu(void)
; Called by BSP and EVERY AP core before executing SSE/AVX2/FMA instructions.
; Clears CR0.EM, sets CR0.MP, sets CR4.OSFXSR|OSXMMEXCPT|OSXSAVE, sets XCR0=7,
; initializes x87 and MXCSR (0x1F80: round-to-nearest-even, exceptions masked).
; ----------------------------------------------------------------------------
%include "amx.inc"
enable_avx_fpu:
    mov     rax, cr0
    and     ax, 0xFFFB                  ; clear CR0.EM (bit 2)
    or      ax, 0x0002                  ; set CR0.MP (bit 1)
    mov     cr0, rax

%if SSE2
    ; SSE2 baseline: no XSAVE / XCR0 / AVX state, only FXSAVE-style SSE enable
    mov     rax, cr4
    or      eax, (1 << 9) | (1 << 10)   ; OSFXSR | OSXMMEXCPT
    mov     cr4, rax
%else
    mov     rax, cr4
    or      eax, (1 << 9) | (1 << 10) | (1 << 18) ; OSFXSR | OSXMMEXCPT | OSXSAVE
    mov     cr4, rax

    ; AVX-512 state (opmask, ZMM_Hi256, Hi16_ZMM) too when the CPU has it:
    ; EVEX instructions (the AVX512-VNNI batched matmul) #UD without it
%ifndef VNNI
%define VNNI 1
%endif
%if VNNI && AVX1 == 0
    push    rbx
    xor     eax, eax                    ; max standard CPUID leaf
    cpuid
    cmp     eax, 0x0D                   ; leaves 7 and 0x0D present?
    jb      .xcr_none                   ; old CPU: leaf 0x0D would alias leaf 0
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    bt      ebx, 16                     ; CPUID.7.0:EBX[16] = AVX512F
    jnc     .xcr_none                   ; no AVX-512: leave XCR0[7:5] clear
    mov     eax, 0x0D                   ; XSAVE leaf: supported XCR0 bits
    xor     ecx, ecx
    cpuid
    mov     ebx, eax
    and     ebx, 0xE0                   ; opmask | ZMM_Hi256 | Hi16_ZMM
    cmp     ebx, 0xE0
    jne     .xcr_none
%if HAVE_AMX
    and     eax, AMX_TILE_XCR0          ; both tile-state bits must be supported
    cmp     eax, AMX_TILE_XCR0
    jne     .xcr_avx512
    or      ebx, eax
%endif
    jmp     .xcr_avx512
.xcr_none:
    xor     ebx, ebx                    ; (every cpuid above clobbers EBX)
.xcr_avx512:
    xor     ecx, ecx                    ; XCR0
    xgetbv
    or      eax, 7                      ; x87 (bit 0) | SSE (bit 1) | AVX (bit 2)
    or      eax, ebx                    ; + AVX-512 and tile state if supported
    xsetbv
    pop     rbx
%else
    xor     ecx, ecx                    ; XCR0
    xgetbv
    or      eax, 7                      ; x87 (bit 0) | SSE (bit 1) | AVX (bit 2)
    xsetbv
%endif
%endif                                  ; SSE2

    fninit
    ldmxcsr [rel default_mxcsr]
    ret

; ----------------------------------------------------------------------------
; 64-bit IDT: exceptions 0..31 report and halt; vectors 32..254 (LAPIC
; timer, wake IPI, NIC MSI-X) only send EOI - they exist to end a `hlt` -
; and 255 (spurious) returns without EOI. Interrupts are enabled only around
; `sti; hlt` (cpu_idle, the idle AP workers), everything else runs with IF=0.
; ----------------------------------------------------------------------------
idt_setup_and_load:
    lea     rdi, [rel idt64]
    lea     rsi, [rel isr_stub_table]
    xor     ecx, ecx
.fill:
    cmp     ecx, 256
    jae     .load
    lea     rax, [rel isr_irq]
    cmp     ecx, 255
    jne     .not_spur
    lea     rax, [rel isr_spurious]
.not_spur:
    cmp     ecx, 32
    jae     .set
    mov     rax, [rsi + rcx*8]          ; exception handler address
.set:
    mov     [rdi + 0], ax               ; offset 15..0
    mov     word [rdi + 2], 0x08        ; 64-bit code selector
    mov     byte [rdi + 4], 0           ; IST = 0
    mov     byte [rdi + 5], 0x8E        ; Present | DPL=0 | Interrupt Gate
    shr     rax, 16
    mov     [rdi + 6], ax               ; offset 31..16
    shr     rax, 16
    mov     [rdi + 8], eax              ; offset 63..32
    mov     dword [rdi + 12], 0         ; reserved
    add     rdi, 16
    inc     ecx
    jmp     .fill
.load:
    lidt    [rel idt64_ptr]
    ret

idt_load:
    lidt    [rel idt64_ptr]
    ret

; Common CPU exception reporter (prints vector + RIP + error code to COM1 & halts)
isr_common:
    ; Stack: [rsp] = vec, [rsp+8] = err, [rsp+16] = rip, [rsp+24] = cs, [rsp+32] = rflags
    mov     r12, [rsp + 0]              ; vec
    mov     r13, [rsp + 8]              ; err
    mov     r14, [rsp + 16]             ; rip
    and     rsp, -16
    lea     rdi, [rel msg_exc_hdr]
    call    console_write_cstr
    mov     rdi, r12
    call    write_hex64_raw
    lea     rdi, [rel msg_exc_rip]
    call    console_write_cstr
    mov     rdi, r14
    call    write_hex64_raw
    lea     rdi, [rel msg_exc_err]
    call    console_write_cstr
    mov     rdi, r13
    call    write_hex64_raw
    lea     rdi, [rel msg_exc_cr2]
    call    console_write_cstr
    mov     rdi, cr2
    call    write_hex64_raw
    mov     al, 10
    call    serial_putc
.hang:
    cli
    hlt
    jmp     .hang

; External interrupt (vectors 32..254): EOI to this CPU's Local APIC, return.
; Only taken inside `sti; hlt`, so the interrupted code is a halted loop.
isr_irq:
    push    rax
    push    rcx
    push    rdx
    cmp     dword [rel g_apic_x2], 0
    jne     .x2
    mov     rax, [rel g_smp_apic_base]
    test    rax, rax
    jz      .out
    mov     dword [rax + 0xB0], 0       ; xAPIC EOI
    jmp     .out
.x2:
    mov     ecx, 0x80B                  ; IA32_X2APIC_EOI
    xor     eax, eax
    xor     edx, edx
    wrmsr
.out:
    pop     rdx
    pop     rcx
    pop     rax
    iretq

; Spurious interrupt (vector 255): no EOI
isr_spurious:
    iretq

%macro ISR_NOERR 1
isr_stub_%1:
    push    qword 0
    push    qword %1
    jmp     isr_common
%endmacro

%macro ISR_ERR 1
isr_stub_%1:
    push    qword %1
    jmp     isr_common
%endmacro

ISR_NOERR 0
ISR_NOERR 1
ISR_NOERR 2
ISR_NOERR 3
ISR_NOERR 4
ISR_NOERR 5
ISR_NOERR 6
ISR_NOERR 7
ISR_ERR   8
ISR_NOERR 9
ISR_ERR   10
ISR_ERR   11
ISR_ERR   12
; Vector 13 (#GP): recoverable when g_msr_probe is set, so RDMSR/WRMSR
; of unsupported MSRs (common in QEMU) does not panic the machine.
isr_stub_13:
    cmp     dword [rel g_msr_probe], 0
    jne     msr_probe_gp
    push    qword 13
    jmp     isr_common
ISR_ERR   14
ISR_NOERR 15
ISR_NOERR 16
ISR_ERR   17
ISR_NOERR 18
ISR_NOERR 19
ISR_NOERR 20
ISR_ERR   21
ISR_NOERR 22
ISR_NOERR 23
ISR_NOERR 24
ISR_NOERR 25
ISR_NOERR 26
ISR_NOERR 27
ISR_NOERR 28
ISR_ERR   29
ISR_ERR   30
ISR_NOERR 31

; Recoverable #GP from an RDMSR/WRMSR probe. Stack: err, rip, cs, rflags.
; RDMSR and WRMSR are 2-byte opcodes (0F 32 / 0F 30) with no prefix.
msr_probe_gp:
    mov     dword [rel g_msr_ok], 0
    mov     dword [rel g_msr_probe], 0
    add     qword [rsp + 8], 2
    add     rsp, 8
    iretq

; ----------------------------------------------------------------------------
; uint64 msr_rd_safe(uint32 ecx) -> rax, CF=1 on #GP
; uint64 in rax on success. Serialises with a small spinlock so APs and the
; BSP never overlap a probe (the #GP flag is a single global).
; ----------------------------------------------------------------------------
msr_rd_safe:
    push    rbx
    mov     ebx, ecx
.acq:
    mov     eax, 1
    xchg    eax, [rel g_msr_lock]
    test    eax, eax
    jz      .held
    pause
    jmp     .acq
.held:
    mov     dword [rel g_msr_ok], 1
    mov     dword [rel g_msr_probe], 1
    mov     ecx, ebx
    rdmsr
    mov     dword [rel g_msr_probe], 0
    mov     ebx, [rel g_msr_ok]
    mov     dword [rel g_msr_lock], 0
    shl     rdx, 32
    or      rax, rdx
    test    ebx, ebx
    jz      .fail
    pop     rbx
    clc
    ret
.fail:
    xor     eax, eax
    pop     rbx
    stc
    ret

; void msr_wr_safe(uint32 ecx, uint64 val in rdi) -> CF=1 on #GP
msr_wr_safe:
    push    rbx
    mov     ebx, ecx
    mov     rax, rdi
    mov     rdx, rdi
    shr     rdx, 32
.acq:
    mov     ecx, 1
    xchg    ecx, [rel g_msr_lock]
    test    ecx, ecx
    jz      .held
    pause
    jmp     .acq
.held:
    mov     dword [rel g_msr_ok], 1
    mov     dword [rel g_msr_probe], 1
    mov     ecx, ebx
    wrmsr
    mov     dword [rel g_msr_probe], 0
    mov     ebx, [rel g_msr_ok]
    mov     dword [rel g_msr_lock], 0
    test    ebx, ebx
    jz      .fail
    pop     rbx
    clc
    ret
.fail:
    pop     rbx
    stc
    ret

; ============================================================================
; Read-only tables & GDT
; ============================================================================
section .rodata
align 16
gdt64:
    dq 0x0000000000000000               ; 0x00: Null descriptor
    dq 0x00AF9A000000FFFF               ; 0x08: 64-bit Code (L=1, P=1, DPL=0, RX)
    dq 0x00CF92000000FFFF               ; 0x10: 64-bit Data (P=1, DPL=0, RW)
gdt64_end:

align 8
gdt64_ptr:
    dw gdt64_end - gdt64 - 1
    dq gdt64

align 8
idt64_ptr:
    dw 256 * 16 - 1
    dq idt64

align 8
isr_stub_table:
%assign i 0
%rep 32
    dq isr_stub_%+i
%assign i i+1
%endrep

align 4
default_mxcsr:  dd 0x00001F80

msg_exc_hdr:    db 10, "[PANIC] CPU Exception vec=0x", 0
msg_exc_rip:    db " RIP=0x", 0
msg_exc_err:    db " ERR=0x", 0
msg_exc_cr2:    db " CR2=0x", 0

; ============================================================================
; Uninitialized Data (.bss — zero bytes on disk)
; ============================================================================
section .bss
alignb 4096
pml4_table:     resb 4096
pdpt_table:     resb 4096
pd_tables:      resb 16 * 4096           ; 16 x 512 x 2 MiB = 16 GiB identity map

alignb 16
idt64:          resb 256 * 16

alignb 16
bsp_stack:      resb BSP_STACK_SIZE
bsp_stack_top:

alignb 8
g_boot_tsc:     resq 1
g_mb_magic:     resd 1
g_mb_info:      resd 1
g_has_avx2_fma: resd 1
g_boot_path:    resd 1                  ; BOOT_PATH_MULTIBOOT1 (0) / BOOT_PATH_UEFI (1)
alignb 8
g_uefi_model_base: resq 1
g_uefi_model_size: resq 1
g_uefi_rsdp:    resq 1
alignb 4
g_msr_probe:    resd 1
g_msr_ok:       resd 1
g_msr_lock:     resd 1

g_boot_proto:   resd 1                  ; 1 = Multiboot 1, 2 = Multiboot 2
g_rsdp_ptr:     resq 1                  ; RSDP from bootloader (0 = scan BIOS)

alignb 8
mb1_synth:      resb 128                ; synthesized Multiboot 1 info struct
mb1_mod:        resb 16                 ; synthesized module entry
mb1_mmap:       resb MB1_MMAP_MAX * 24  ; synthesized MB1 mmap entries
g_rsdp_copy:    resb 40
