; ============================================================================
; os/smp.asm — Bare-Metal SMP Engine (ACPI MADT + Local APIC INIT-SIPI-SIPI
;              + 16->32->64 Trampoline + Lock-Free Spin-Barrier Matmul Pool)
;
; 100% pure x86-64 NASM assembly. Zero OS, zero futex, zero libc.
; Produces bit-for-bit identical matmul_q8_0 outputs across 1..64 cores and
; matches Phase 1 Linux threads.asm partitioning identically.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "os_constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif
%ifndef AVX_VNNI
%define AVX_VNNI 1
%endif
%ifndef AVX1
%define AVX1 0
%endif
%ifndef SSE2
%define SSE2 0
%endif

extern g_uefi_rsdp
extern pml4_table
extern gdt64_ptr
extern idt64_ptr
extern enable_avx_fpu
extern cpu_pm_init_core
extern pit_delay_us
extern delay_us
extern timer_ns
extern g_tsc_hz
extern net_irq_arm
extern console_write_cstr
extern write_hex64_raw
extern qemu_shutdown
extern g_rsdp_ptr
extern matmul_q8_0_range_any
extern q8b_n
%include "amx.inc"
%if HAVE_AMX
extern g_amx
%endif
%if FAST_Q8
extern quantize_x_q8_0
extern gqa_attn_range
%if !AVX1 && !SSE2 && AVX_VNNI
extern matmul_init_cpu_features
%endif
%endif
%ifdef QWEN35
extern deltanet_heads_range
%endif

; TP_CHUNKS (rbx = n_threads, tp_M set): tp_chunk = ceil(M / (4 n)) (a
; multiple of 4 rows with FAST_Q8=0), tp_next = 0. Clobbers rax, rcx, rdx.
%macro TP_CHUNKS 0
    mov     rax, [rel tp_M]
    lea     rcx, [rbx*4]
    add     rax, rcx
    dec     rax
    xor     edx, edx
    div     rcx
    ; matmul jobs (tp_K = K > 0): at most TP_CHUNK_BYTES of weights per chunk,
    ; so a chunk stays in L2 while the batched kernel walks its token tiles
    mov     rcx, [rel tp_K]
    test    rcx, rcx
    jle     %%nocap
    push    rax
    mov     eax, TP_CHUNK_BYTES
    xor     edx, edx
    div     rcx                         ; rows of K bytes in TP_CHUNK_BYTES
    mov     rcx, rax
    pop     rax
    cmp     rax, rcx
    cmova   rax, rcx
    AMX_ALIGN_CHUNK
%%nocap:
%if FAST_Q8 == 0
    add     rax, 3
    and     rax, -4
%endif
    mov     ecx, 1
    cmp     rax, rcx
    cmovb   rax, rcx
    mov     [rel tp_chunk], rax
    mov     qword [rel tp_next], 0
%endmacro

%define MAX_SSDT 16

; TP_KICK: right after a job is published (lock xadd / lock inc on tp_gen, a
; full barrier): wake the workers that halted. A worker increments
; tp_sleepers (locked) before it re-checks tp_gen and halts, so either it
; sees the new generation or this load sees it asleep. Clobbers rax, rcx, rdx.
%macro TP_KICK 0
    cmp     dword [rel tp_sleepers], 0
    je      %%awake
    call    tp_wake_all
%%awake:
%endmacro

section .text

global smp_init
global tp_shutdown
global tp_run
global tp_n_threads
global tp_matmul_q8_0
global tp_on_all_cores
%if FAST_Q8
global tp_gqa_attn
%endif
%ifdef QWEN35
global tp_deltanet
%endif
global g_smp_total_cpus
global g_smp_online_cpus
global g_smp_apic_base
global g_apic_x2
global g_opt_x2apic
global g_acpi_src
global cpu_idle
global g_idle_off
global g_idle_ok
global acpi_pwrbtn_poll
global acpi_s5_off

; ----------------------------------------------------------------------------
; uint64 smp_init(uint64 max_threads in rdi; 0 = use all detected CPUs)
; Discovers APs via ACPI MADT (with broadcast fallback if no MADT), copies the
; 16-bit Real Mode trampoline to 0x8000, sends INIT-SIPI-SIPI via Local APIC
; MMIO, waits for all APs to enable Long Mode + AVX2/FMA and join the
; lock-free spin-barrier pool.
; Returns number of active cores (including BSP).
; ----------------------------------------------------------------------------
smp_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12, rdi                    ; requested max_threads (0 = all)
%if FAST_Q8 && !AVX1 && !SSE2 && AVX_VNNI
    call    matmul_init_cpu_features
%endif

    ; Initialize thread pool state
    mov     qword [rel tp_n_threads], 1
    mov     dword [rel tp_gen], 0
    mov     dword [rel tp_stop], 0
    mov     dword [rel smp_next_tid], 1
    mov     dword [rel g_smp_online_cpus], 1
    mov     dword [rel g_smp_total_cpus], 1

    ; Zero completion array & ap_started bitmap
    lea     rdi, [rel tp_done_arr]
    xor     eax, eax
    mov     ecx, (OS_MAX_CPUS * 64) / 4
    rep     stosd

    lea     rdi, [rel ap_started]
    mov     ecx, 256 / 4
    rep     stosd

    ; Optional: force x2APIC mode (cmdline x2apic=1) to exercise the MSR path
    cmp     dword [rel g_opt_x2apic], 0
    je      .apic_mode
    call    apic_switch_x2
.apic_mode:
    ; Read IA32_APIC_BASE MSR (0x1B): bit 10 = x2APIC (EXTD), bits 12+ = base.
    ; Firmware may hand over in x2APIC mode, where xAPIC MMIO is dead.
    mov     ecx, 0x1B
    rdmsr
    xor     r8d, r8d
    test    eax, (1 << 10)
    setnz   r8b
    mov     [rel g_apic_x2], r8d
    shl     rdx, 32
    or      rax, rdx
    and     rax, ~0xFFF
    test    rax, rax
    jnz     .have_apic_base
    mov     rax, APIC_DEFAULT_BASE
.have_apic_base:
    mov     [rel g_smp_apic_base], rax
    mov     r13, rax                    ; r13 = apic_base

    ; Software-enable Local APIC (SVR bit 8 = 0x100, spurious vector 0xFF)
    call    apic_enable_svr
    ; Idle support: LAPIC one-shot timer, masked 8259s
    call    lapic_timer_init

%ifdef KVM_IDLE
    call    idle_init
%endif
    ; Read BSP Local APIC ID
    call    apic_read_id
    mov     [rel bsp_apic_id], al
    movzx   rcx, al
    lea     rdx, [rel ap_started]
    mov     byte [rdx + rcx], 1

    ; If caller explicitly requested 1 thread, skip waking APs!
    cmp     r12, 1
    je      .discover_only

    ; Discover CPUs from ACPI MADT
    call    acpi_discover_madt          ; eax = 1 if MADT found, 0 if not
    mov     r14d, eax                   ; r14d = madt_found
    jmp     .check_wake

.discover_only:
    call    acpi_discover_madt
    jmp     .done

.check_wake:
    ; Copy 16-bit->32-bit->64-bit AP trampoline to 0x8000
    call    install_trampoline

    test    r14d, r14d
    jz      .wake_broadcast             ; UEFI/no-MADT fallback

    ; MADT found: check how many APs to wake
    mov     r15d, [rel n_ap_ids]
    test    r15d, r15d
    jz      .done                       ; Single-core system (-smp 1) -> 0 ms delay!

    ; Clamp n_to_wake if max_threads > 0
    test    r12, r12
    jz      .chk_cap
    lea     rax, [r12 - 1]
    cmp     r15, rax
    jbe     .chk_cap
    mov     r15, rax
.chk_cap:
    cmp     r15, OS_MAX_CPUS - 1
    jbe     .do_targeted_init
    mov     r15, OS_MAX_CPUS - 1

.do_targeted_init:
    ; Step 1: Send INIT IPI to all target APs
    xor     ebx, ebx
.init_lp:
    cmp     rbx, r15
    jae     .init_delay
    lea     rax, [rel ap_apic_ids]
    movzx   edi, byte [rax + rbx]
    mov     esi, 0x00004500             ; INIT, Level=Assert, Edge
    call    apic_send_ipi
    inc     rbx
    jmp     .init_lp

.init_delay:
    ; Step 2: 10 ms delay (Intel MP spec)
    mov     rdi, 10000
    call    delay_us

    ; Step 3: Send 1st SIPI (vector = 0x08 -> physical 0x8000) to all target APs
    xor     ebx, ebx
.sipi1_lp:
    cmp     rbx, r15
    jae     .sipi1_delay
    lea     rax, [rel ap_apic_ids]
    movzx   edi, byte [rax + rbx]
    mov     esi, 0x00004600 | TRAMP_VECTOR
    call    apic_send_ipi
    inc     rbx
    jmp     .sipi1_lp

.sipi1_delay:
    ; Step 4: 200 us delay
    mov     rdi, 200
    call    delay_us

    ; Step 5: Send 2nd SIPI ONLY to APs that have not yet checked in
    xor     ebx, ebx
.sipi2_lp:
    cmp     rbx, r15
    jae     .wait_aps
    lea     rax, [rel ap_apic_ids]
    movzx   edi, byte [rax + rbx]
    lea     rcx, [rel ap_started]
    cmp     byte [rcx + rdi], 0
    jne     .sipi2_next
    mov     esi, 0x00004600 | TRAMP_VECTOR
    call    apic_send_ipi
.sipi2_next:
    inc     rbx
    jmp     .sipi2_lp

.wait_aps:
    ; Step 6: Wait until g_smp_online_cpus == r15 + 1 (or 150 ms timeout)
    lea     rbp, [r15 + 1]
    call    timer_ns
    mov     r14, rax
    add     r14, 150000000              ; 150 ms deadline
.wait_lp:
    mov     eax, [rel g_smp_online_cpus]
    cmp     rax, rbp
    jae     .online_ready
    call    timer_ns
    cmp     rax, r14
    jae     .online_ready
    pause
    jmp     .wait_lp

; Fallback when ACPI MADT is unavailable (e.g. UEFI Multiboot 1 without BIOS RSDP):
; Uses Local APIC "All Excluding Self" shorthand INIT + SIPI.
.wake_broadcast:
    xor     edi, edi
    mov     esi, 0x000C4500             ; All Excl Self, INIT Assert
    call    apic_send_ipi

    mov     rdi, 10000
    call    delay_us

    xor     edi, edi
    mov     esi, 0x000C4600 | TRAMP_VECTOR ; All Excl Self, SIPI
    call    apic_send_ipi

    ; Wait 25 ms for APs to boot and check in
    mov     rdi, 25000
    call    delay_us

    mov     eax, [rel g_smp_online_cpus]
    mov     [rel g_smp_total_cpus], eax

.online_ready:
    ; Finalize active worker count (clamp to requested max_threads if set)
    mov     eax, [rel g_smp_online_cpus]
    test    r12, r12
    jz      .set_tp_cnt
    cmp     rax, r12
    jbe     .set_tp_cnt
    mov     rax, r12
.set_tp_cnt:
    cmp     rax, OS_MAX_CPUS
    jbe     .store_tp_cnt
    mov     rax, OS_MAX_CPUS
.store_tp_cnt:
    mov     [rel tp_n_threads], rax

.done:
    call    acpi_power_init
    mov     rax, [rel tp_n_threads]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: wait for APIC ICR Delivery Status bit (bit 12) to clear
; Assumes r13 = apic_base.
; ----------------------------------------------------------------------------
apic_wait_icr:
    mov     ecx, 1000000
.lp:
    mov     eax, [r13 + APIC_REG_ICR_LO]
    test    eax, (1 << 12)
    jz      .ok
    pause
    dec     ecx
    jnz     .lp
.ok:
    ret

; ----------------------------------------------------------------------------
; Internal: apic_send_ipi(uint8 dest_apic_id in dil, uint32 icr_lo in esi)
; xAPIC: MMIO ICR (assumes r13 = apic_base). x2APIC: single 64-bit MSR 0x830
; write (destination in EDX), no delivery-status polling needed.
; ----------------------------------------------------------------------------
apic_send_ipi:
    cmp     dword [rel g_apic_x2], 0
    jne     .x2
    mov     dword [r13 + APIC_REG_ESR], 0
    movzx   eax, dil
    shl     eax, 24
    mov     [r13 + APIC_REG_ICR_HI], eax
    mov     [r13 + APIC_REG_ICR_LO], esi
    jmp     apic_wait_icr
.x2:
    movzx   edx, dil
    mov     eax, esi
    mov     ecx, 0x830                  ; IA32_X2APIC_ICR
    wrmsr
    ret

; ----------------------------------------------------------------------------
; Internal: switch this CPU's Local APIC to x2APIC mode (if CPUID.1:ECX[21])
; ----------------------------------------------------------------------------
apic_switch_x2:
    push    rbx
    mov     eax, 1
    cpuid
    bt      ecx, 21
    jnc     .out
    mov     ecx, 0x1B
    rdmsr
    test    eax, (1 << 10)
    jnz     .out
    or      eax, (1 << 11) | (1 << 10)  ; EN | EXTD (xAPIC -> x2APIC is legal)
    wrmsr
.out:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: software-enable Local APIC via SVR (spurious vector 0xFF)
; ----------------------------------------------------------------------------
apic_enable_svr:
    cmp     dword [rel g_apic_x2], 0
    jne     .x2
    mov     rax, [rel g_smp_apic_base]
    mov     ecx, [rax + APIC_REG_SVR]
    or      ecx, 0x1FF
    mov     [rax + APIC_REG_SVR], ecx
    ret
.x2:
    mov     ecx, 0x80F                  ; IA32_X2APIC_SIVR
    rdmsr
    or      eax, 0x1FF
    wrmsr
    ret

; ----------------------------------------------------------------------------
; ACPI fixed power button and S5 soft-off (FADT + DSDT \_S5). EC2 "stop"
; presses the power button: without this the instance is force-stopped only
; after a timeout of several minutes.
; ----------------------------------------------------------------------------
acpi_power_init:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, [rel fadt_ptr]
    test    rbx, rbx
    jz      .ret
    cmp     dword [rbx + 4], 116        ; FADT up to Flags
    jb      .ret
    test    dword [rbx + 112], 1 << 20  ; HW_REDUCED_ACPI: no PM1 blocks
    jnz     .ret
    mov     eax, [rbx + 56]             ; PM1a_EVT_BLK (I/O port)
    test    eax, eax
    jz      .ret
    cmp     eax, 0xFFFF
    ja      .ret
    mov     [rel pm1a_evt], eax
    movzx   ecx, byte [rbx + 88]        ; PM1_EVT_LEN: status, then enable
    shr     ecx, 1
    add     eax, ecx
    mov     [rel pm1a_en], eax
    mov     eax, [rbx + 64]             ; PM1a_CNT_BLK
    mov     [rel pm1a_cnt], eax
    mov     eax, [rbx + 68]             ; PM1b_CNT_BLK (0 = none)
    mov     [rel pm1b_cnt], eax
    ; ACPI mode (SCI_EN) if the firmware left the machine in legacy mode
    mov     edx, [rel pm1a_cnt]
    test    edx, edx
    jz      .ret
    in      ax, dx
    test    eax, 1
    jnz     .acpi_on
    mov     edx, [rbx + 48]             ; SMI_CMD
    mov     al, [rbx + 52]              ; ACPI_ENABLE
    test    edx, edx
    jz      .acpi_on
    test    al, al
    jz      .acpi_on
    out     dx, al
    mov     r12d, 300                   ; up to 300 ms for SCI_EN
.acpi_wait:
    mov     edx, [rel pm1a_cnt]
    in      ax, dx
    test    eax, 1
    jnz     .acpi_on
    mov     edi, 1000
    call    delay_us
    dec     r12d
    jnz     .acpi_wait
.acpi_on:
    ; clear a stale PWRBTN_STS (write 1), set PWRBTN_EN: QEMU latches the
    ; status only when enabled; the SCI it then raises stays masked (8259 /
    ; I/O APIC), the bit is polled (acpi_pwrbtn_poll)
    mov     edx, [rel pm1a_evt]
    mov     ax, 1 << 8
    out     dx, ax
    mov     edx, [rel pm1a_en]
    in      ax, dx
    or      ax, 1 << 8
    out     dx, ax
    mov     dword [rel g_pwrbtn_ok], 1
    ; \_S5 SLP_TYPa / SLP_TYPb from the DSDT (X_DSDT if present)
    mov     eax, [rbx + 40]
    cmp     dword [rbx + 4], 148
    jb      .dsdt
    mov     rcx, [rbx + 140]
    test    rcx, rcx
    jz      .dsdt
    mov     rax, rcx
.dsdt:
    test    rax, rax
    jz      .ssdt
    mov     rdi, rax
    call    acpi_find_s5
.ssdt:
    xor     r12d, r12d
.ssdt_lp:
    cmp     dword [rel s5_ok], 0
    jne     .report
    cmp     r12d, [rel n_ssdt]
    jae     .report
    lea     rax, [rel ssdt_ptrs]
    mov     rdi, [rax + r12*8]
    call    acpi_find_s5
    inc     r12d
    jmp     .ssdt_lp
.report:
    lea     rdi, [rel m_acpi_pm]
    call    console_write_cstr
    mov     edi, [rel pm1a_evt]
    call    write_hex64_raw
    lea     rdi, [rel m_acpi_cnt]
    call    console_write_cstr
    mov     edi, [rel pm1a_cnt]
    call    write_hex64_raw
    lea     rdi, [rel m_acpi_s5]
    call    console_write_cstr
    mov     edi, [rel s5_ok]
    call    write_hex64_raw
    lea     rdi, [rel m_acpi_nl]
    call    console_write_cstr
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; acpi_find_s5(DSDT rdi): scan the AML for Name(_S5_, Package(){a, b, ...})
acpi_find_s5:
    mov     ecx, [rdi + 4]              ; length
    lea     rsi, [rdi + rcx - 8]        ; last start that leaves room
    add     rdi, 36
.lp:
    cmp     rdi, rsi
    jae     .ret
    cmp     dword [rdi], 0x5F35535F     ; "_S5_"
    je      .name
.next:
    inc     rdi
    jmp     .lp
.name:
    cmp     byte [rdi + 4], 0x12        ; PackageOp
    jne     .next
    movzx   eax, byte [rdi + 5]         ; PkgLength lead byte
    shr     eax, 6                      ; extra length bytes
    lea     rdi, [rdi + rax + 7]        ; skip PkgLength and NumElements
    call    .elem
    mov     [rel slp_typa], eax
    call    .elem
    mov     [rel slp_typb], eax
    mov     dword [rel s5_ok], 1
.ret:
    ret
.elem:                                  ; eax = value at rdi, advances rdi
    movzx   eax, byte [rdi]
    inc     rdi
    cmp     eax, 0x0A                   ; BytePrefix
    jne     .elem_op
    movzx   eax, byte [rdi]
    inc     rdi
    ret
.elem_op:                               ; ZeroOp 0 / OneOp 1 (as is)
    and     eax, 7
    ret

; void acpi_pwrbtn_poll(void): power button pressed -> S5 (does not return).
; Clobbers eax, edx (like check_reboot_key, which calls it).
acpi_pwrbtn_poll:
    cmp     dword [rel g_pwrbtn_ok], 0
    je      .ret
    mov     edx, [rel pm1a_evt]
    in      ax, dx
    test    eax, 1 << 8                 ; PWRBTN_STS
    jnz     .pressed
.ret:
    ret
.pressed:
    and     rsp, -16
    lea     rdi, [rel m_acpi_btn]
    call    console_write_cstr
    call    tp_shutdown
    jmp     qemu_shutdown               ; S5 (acpi_s5_off), then legacy ports

; void acpi_s5_off(void): enter S5 through PM1a/PM1b_CNT; returns only if the
; FADT / \_S5 were not found (the caller then tries the QEMU / Bochs ports)
acpi_s5_off:
    cmp     dword [rel s5_ok], 0
    je      .ret
    mov     edx, [rel pm1a_cnt]
    test    edx, edx
    jz      .ret
    in      ax, dx
    and     eax, ~(7 << 10)
    mov     ecx, [rel slp_typa]
    and     ecx, 7
    shl     ecx, 10
    or      eax, ecx
    or      eax, 1 << 13                ; SLP_EN
    out     dx, ax
    mov     edx, [rel pm1b_cnt]
    test    edx, edx
    jz      .wait
    in      ax, dx
    and     eax, ~(7 << 10)
    mov     ecx, [rel slp_typb]
    and     ecx, 7
    shl     ecx, 10
    or      eax, ecx
    or      eax, 1 << 13
    out     dx, ax
.wait:
    mov     edi, 100000                 ; 100 ms for the power to go
    call    delay_us
.ret:
    ret

; ----------------------------------------------------------------------------
; Local APIC register access in either mode: lapic_wr(reg edi, value esi),
; eax = lapic_rd(reg edi). x2APIC MSR = 0x800 + reg / 16. Clobber rax, rcx, rdx.
; ----------------------------------------------------------------------------
lapic_wr:
    cmp     dword [rel g_apic_x2], 0
    jne     .x2
    mov     rax, [rel g_smp_apic_base]
    mov     [rax + rdi], esi
    ret
.x2:
    mov     ecx, edi
    shr     ecx, 4
    add     ecx, 0x800
    mov     eax, esi
    xor     edx, edx
    wrmsr
    ret

lapic_rd:
    cmp     dword [rel g_apic_x2], 0
    jne     .x2
    mov     rax, [rel g_smp_apic_base]
    mov     eax, [rax + rdi]
    ret
.x2:
    mov     ecx, edi
    shr     ecx, 4
    add     ecx, 0x800
    rdmsr
    ret

; ----------------------------------------------------------------------------
; Internal (BSP): mask the legacy 8259 PICs (interrupts are enabled now, in
; `sti; hlt`), set the LAPIC timer to one-shot / divide-by-16 / IRQ_VEC_TIMER,
; count its ticks per ms against the TSC, and enable idle halts unless idle=0.
; ----------------------------------------------------------------------------
lapic_timer_init:
    push    rbx
    mov     al, 0xFF
    out     0xA1, al
    out     0x21, al
    mov     rax, [rel g_tsc_hz]
    imul    rax, rax, TP_SPIN_US
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    mov     [rel tp_spin_tsc], rax
    mov     edi, APIC_REG_TIMER_DIV
    mov     esi, 0x3                    ; divide by 16
    call    lapic_wr
    mov     edi, APIC_REG_LVT_TIMER
    mov     esi, IRQ_VEC_TIMER          ; one-shot, unmasked
    call    lapic_wr
    mov     edi, APIC_REG_TIMER_INIT
    mov     esi, 0xFFFFFFFF
    call    lapic_wr
    mov     edi, 1000
    call    delay_us
    mov     edi, APIC_REG_TIMER_CUR
    call    lapic_rd
    mov     ebx, 0xFFFFFFFF
    sub     ebx, eax                    ; ticks in 1 ms
    mov     edi, APIC_REG_TIMER_INIT
    xor     esi, esi                    ; stop
    call    lapic_wr
    mov     [rel lapic_ticks_ms], ebx
    cmp     ebx, 1000                   ; no usable timer (< 1 MHz)
    jb      .off
    cmp     dword [rel g_idle_off], 0
    jne     .off
    mov     dword [rel g_idle_ok], 1
.off:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void cpu_idle(void) - the BSP's idle wait: arm the NIC interrupt and halt
; until it (or any interrupt) arrives, at most IDLE_IRQ_US (IDLE_POLL_US when
; the NIC has no interrupt). Returns at once when the NIC has work. Without
; the LAPIC timer (net=echo boots no SMP) or with idle=0 it is one `pause`.
; Callers poll all their sources again afterwards.
; ----------------------------------------------------------------------------
cpu_idle:
    cmp     dword [rel g_idle_ok], 0
    je      .spin
    push    rbx
    call    net_irq_arm                 ; -1 work pending, 0 no IRQ, 1 armed
    test    eax, eax
    js      .out
    mov     ebx, IDLE_POLL_US
    jz      .arm
    mov     ebx, IDLE_IRQ_US
.arm:
    mov     eax, [rel lapic_ticks_ms]
    imul    rax, rbx
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     esi, eax
    mov     edi, APIC_REG_TIMER_INIT
    call    lapic_wr
    sti                                 ; `sti; hlt`: no interrupt slips in between
    hlt
    cli
    mov     edi, APIC_REG_TIMER_INIT
    xor     esi, esi
    call    lapic_wr
.out:
    pop     rbx
    ret
.spin:
    pause
    ret

; ----------------------------------------------------------------------------
; Internal: IPI IRQ_VEC_WAKE to all CPUs but this one (shorthand 11b, fixed).
; Clobbers rax, rcx, rdx.
; ----------------------------------------------------------------------------
tp_wake_all:
    cmp     dword [rel g_apic_x2], 0
    jne     .x2
    mov     rax, [rel g_smp_apic_base]
.busy:
    test    dword [rax + APIC_REG_ICR_LO], 1 << 12
    jz      .send
    pause
    jmp     .busy
.send:
    mov     dword [rax + APIC_REG_ICR_LO], 0x000C4000 | IRQ_VEC_WAKE
    ret
.x2:
    mov     ecx, 0x830                  ; IA32_X2APIC_ICR
    mov     eax, 0x000C4000 | IRQ_VEC_WAKE
    xor     edx, edx
    wrmsr
    ret

; ----------------------------------------------------------------------------
; Internal: eax = this CPU's Local APIC ID. Checks this CPU's own mode, so it
; is correct on APs regardless of what the BSP uses. Clobbers rcx, rdx.
; ----------------------------------------------------------------------------
apic_read_id:
    mov     ecx, 0x1B
    rdmsr
    test    eax, (1 << 10)
    jnz     .x2
    mov     rax, [rel g_smp_apic_base]
    mov     eax, [rax + APIC_REG_ID]
    shr     eax, 24
    ret
.x2:
    mov     ecx, 0x802                  ; IA32_X2APIC_APICID
    rdmsr
    ret

; ----------------------------------------------------------------------------
; Internal: Copy 16->32->64 trampoline to 0x8000 and populate mailbox fields
; ----------------------------------------------------------------------------
install_trampoline:
    lea     rsi, [rel ap_trampoline_start]
    mov     rdi, TRAMP_BASE
    mov     rcx, ap_trampoline_end - ap_trampoline_start
    rep     movsb

    lea     rax, [rel pml4_table]
    mov     dword [abs TRAMP_PML4], eax

    lea     rax, [rel ap_entry64]
    mov     qword [abs TRAMP_ENTRY64], rax
    mfence
    ret

; ----------------------------------------------------------------------------
; Internal: Discover ACPI RSDP -> RSDT/XSDT -> MADT ("APIC") -> ap_apic_ids[]
; Returns eax = 1 if MADT found and parsed, 0 otherwise.
; ----------------------------------------------------------------------------
acpi_discover_madt:
    push    rbx
    push    rbp
    push    r12
    push    r13
    mov     dword [rel n_ap_ids], 0
    mov     dword [rel g_smp_total_cpus], 1
    mov     dword [rel g_acpi_src], ACPI_SRC_NONE
    mov     qword [rel madt_ptr], 0
    mov     qword [rel fadt_ptr], 0
    mov     dword [rel n_ssdt], 0

    ; 0a. UEFI boot through the upstream loader: RSDP from the firmware
    ;     configuration table
    mov     rax, [rel g_uefi_rsdp]
    test    rax, rax
    jz      .scan_mb2
    cmp     dword [rax], 'RSD '
    jne     .scan_mb2
    cmp     dword [rax + 4], 'PTR '
    jne     .scan_mb2
    mov     dword [rel g_acpi_src], ACPI_SRC_BOOTLOADER
    jmp     .have_rsdp

.scan_mb2:
    ; 0b. Bootloader-provided RSDP (Multiboot 2 ACPI tag; required under UEFI,
    ;    where the RSDP lives in the EFI system table, not the BIOS area)
    mov     rax, [rel g_rsdp_ptr]
    test    rax, rax
    jz      .scan_legacy
    mov     r8, 0x2052545020445352      ; "RSD PTR "
    cmp     [rax], r8
    jne     .scan_legacy
    mov     dword [rel g_acpi_src], ACPI_SRC_BOOTLOADER
    jmp     .have_rsdp

.scan_legacy:
    ; 1. Scan EBDA (BDA 0x40E << 4, 1 KiB)
    movzx   rdi, word [abs 0x40E]
    shl     rdi, 4
    cmp     rdi, 0x80000
    jb      .scan_bios
    cmp     rdi, 0xA0000
    jae     .scan_bios
    mov     rsi, 1024
    call    find_rsdp_in_range
    test    rax, rax
    jnz     .have_bios_rsdp

.scan_bios:
    ; 2. Scan BIOS ROM area 0xE0000 .. 0xFFFFF (128 KiB)
    mov     rdi, 0x000E0000
    mov     rsi, 0x00020000
    call    find_rsdp_in_range
    test    rax, rax
    jz      .not_found
.have_bios_rsdp:
    mov     dword [rel g_acpi_src], ACPI_SRC_BIOS

.have_rsdp:
    mov     rbx, rax                    ; rbx = RSDP ptr
    ; Check ACPI revision >= 2 and valid 32-bit-accessible XSDT
    cmp     byte [rbx + 15], 2
    jb      .use_rsdt
    mov     r12, [rbx + 24]             ; XSDT phys addr
    test    r12, r12
    jz      .use_rsdt
    mov     rax, 0xF0000000
    cmp     r12, rax
    jae     .use_rsdt

    ; Scan XSDT (8-byte entries starting at +36)
    mov     ebp, [r12 + 4]              ; XSDT length
    cmp     ebp, 36
    jb      .use_rsdt
    sub     ebp, 36
    shr     ebp, 3                      ; entry count
    xor     ecx, ecx
.xsdt_lp:
    cmp     ecx, ebp
    jae     .xsdt_end
    mov     rax, [r12 + 36 + rcx*8]
    test    rax, rax
    jz      .xsdt_next
    mov     rdx, 0xF0000000
    cmp     rax, rdx
    jae     .xsdt_next
    call    .note_table
.xsdt_next:
    inc     ecx
    jmp     .xsdt_lp

.xsdt_end:
    mov     rax, [rel madt_ptr]
    test    rax, rax
    jnz     .parse_madt

.use_rsdt:
    mov     r12d, [rbx + 16]            ; RSDT phys addr (32-bit)
    test    r12, r12
    jz      .not_found
    mov     rax, 0xF0000000
    cmp     r12, rax
    jae     .not_found

    mov     ebp, [r12 + 4]              ; RSDT length
    cmp     ebp, 36
    jb      .not_found
    sub     ebp, 36
    shr     ebp, 2                      ; entry count
    xor     ecx, ecx
.rsdt_lp:
    cmp     ecx, ebp
    jae     .rsdt_end
    mov     eax, [r12 + 36 + rcx*4]
    test    eax, eax
    jz      .rsdt_next
    cmp     eax, 0xF0000000
    jae     .rsdt_next
    call    .note_table
.rsdt_next:
    inc     ecx
    jmp     .rsdt_lp

; rax = an SDT: remember the first MADT ("APIC") and FADT ("FACP")
.note_table:
    cmp     dword [rax], 0x43495041     ; "APIC"
    jne     .note_facp
    cmp     qword [rel madt_ptr], 0
    jne     .note_ret
    mov     [rel madt_ptr], rax
    ret
.note_facp:
    cmp     dword [rax], 0x50434146     ; "FACP"
    jne     .note_ssdt
    cmp     qword [rel fadt_ptr], 0
    jne     .note_ret
    mov     [rel fadt_ptr], rax
    ret
.note_ssdt:
    cmp     dword [rax], 0x54445353     ; "SSDT" (\_S5 may live there)
    jne     .note_ret
    mov     edx, [rel n_ssdt]
    cmp     edx, MAX_SSDT
    jae     .note_ret
    lea     r8, [rel ssdt_ptrs]
    mov     [r8 + rdx*8], rax
    inc     dword [rel n_ssdt]
.note_ret:
    ret

.rsdt_end:
    mov     rax, [rel madt_ptr]
    test    rax, rax
    jz      .not_found

.parse_madt:
    ; rax = MADT ("APIC") table pointer
    mov     dword [rel g_smp_total_cpus], 0
    mov     ebx, [rax + 4]              ; MADT total length
    lea     rbp, [rax + rbx]            ; end ptr
    lea     r12, [rax + 44]             ; first entry (after 36B SDT + 8B MADT hdr)
    movzx   r13d, byte [rel bsp_apic_id]

.madt_lp:
    lea     rax, [r12 + 2]
    cmp     rax, rbp
    ja      .madt_done
    movzx   ecx, byte [r12 + 0]         ; entry type
    movzx   edx, byte [r12 + 1]         ; entry length
    cmp     edx, 2
    jb      .madt_done
    lea     rax, [r12 + rdx]
    cmp     rax, rbp
    ja      .madt_done

    cmp     ecx, 0                      ; Type 0: Processor Local APIC
    je      .madt_lapic
    cmp     ecx, 9                      ; Type 9: Processor Local x2APIC
    je      .madt_x2apic
    jmp     .madt_next

.madt_lapic:
    cmp     edx, 8
    jb      .madt_next
    mov     eax, [r12 + 4]              ; flags (bit 0 = enabled, bit 1 = online capable)
    test    eax, 3
    jz      .madt_next
    movzx   eax, byte [r12 + 3]         ; APIC ID
    jmp     .madt_record_cpu

.madt_x2apic:
    cmp     edx, 16
    jb      .madt_next
    mov     eax, [r12 + 8]              ; flags
    test    eax, 3
    jz      .madt_next
    mov     eax, [r12 + 4]              ; x2APIC ID
    cmp     eax, 255
    ja      .madt_next

.madt_record_cpu:
    inc     dword [rel g_smp_total_cpus]
    cmp     eax, r13d                   ; skip BSP
    je      .madt_next
    mov     ecx, [rel n_ap_ids]
    cmp     ecx, OS_MAX_CPUS - 1
    jae     .madt_next
    lea     r8, [rel ap_apic_ids]
    mov     [r8 + rcx], al
    inc     ecx
    mov     [rel n_ap_ids], ecx

.madt_next:
    add     r12, rdx
    jmp     .madt_lp

.madt_done:
    cmp     dword [rel g_smp_total_cpus], 0
    jne     .madt_ok
    mov     dword [rel g_smp_total_cpus], 1
.madt_ok:
    mov     eax, 1
    jmp     .ret

.not_found:
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: find_rsdp_in_range(uint64 start in rdi, uint64 len in rsi) -> rax or 0
find_rsdp_in_range:
    mov     r8, 0x2052545020445352      ; "RSD PTR " little-endian
    lea     r9, [rdi + rsi]
.lp:
    cmp     rdi, r9
    jae     .none
    cmp     [rdi], r8
    jne     .next
    ; Verify 20-byte RSDP checksum
    xor     ecx, ecx
    xor     eax, eax
.chk:
    add     al, [rdi + rcx]
    inc     ecx
    cmp     ecx, 20
    jb      .chk
    test    al, al
    jnz     .next
    mov     rax, rdi
    ret
.next:
    add     rdi, 16
    jmp     .lp
.none:
    xor     eax, eax
    ret

; ============================================================================
; 64-bit AP Worker Entrypoint (jumped to from 0x8000 trampoline)
; ============================================================================
ap_entry64:
    ; Atomically claim unique worker tid = 1, 2, 3, ...
    mov     eax, 1
    lock xadd dword [rel smp_next_tid], eax
    mov     r12d, eax                   ; r12 = my worker tid
    cmp     r12, OS_MAX_CPUS
    jae     .ap_halt

    ; Assign private 32 KiB 16-byte-aligned stack
    mov     rax, r12
    shl     rax, 15                     ; tid * 32768
    lea     rsp, [rel ap_stacks]
    add     rsp, rax
    add     rsp, AP_STACK_SIZE          ; top of stack (16B aligned)

    ; Switch to kernel's permanent GDT & exception IDT
    lgdt    [rel gdt64_ptr]
    mov     ax, 0x10
    mov     ds, ax
    mov     es, ax
    mov     ss, ax
    mov     fs, ax
    mov     gs, ax
    lidt    [rel idt64_ptr]

    ; Clean RFLAGS
    push    0
    popfq

    ; Enable SSE / AVX / AVX2 / FMA / MXCSR identically to BSP!
    call    enable_avx_fpu
    call    cpu_pm_init_core            ; apply /turbo policy if already requested

    ; Match the BSP's APIC mode, then record own APIC ID and announce online
    cmp     dword [rel g_apic_x2], 0
    je      .ap_read_id
    call    apic_switch_x2
.ap_read_id:
    call    apic_enable_svr             ; accept the wake IPI
    call    apic_read_id
    cmp     eax, 255
    ja      .ap_id_done
    lea     rcx, [rel ap_started]
    mov     byte [rcx + rax], 1
.ap_id_done:
    lock inc dword [rel g_smp_online_cpus]

    ; Enter lock-free spin-barrier matmul worker loop (identical math to Phase 1!)
    xor     r13d, r13d                  ; my_gen = 0
.worker_wait:
    ; Spin TP_SPIN_US for the next job (jobs follow each other within
    ; microseconds during inference), then halt until the wake IPI, so an
    ; idle server leaves its vCPUs to the hypervisor.
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    add     rax, [rel tp_spin_tsc]
    mov     r14, rax                    ; spin deadline
.spin:
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .got_job
    pause
    cmp     dword [rel g_idle_ok], 0
    je      .spin
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    cmp     rax, r14
    jb      .spin
    lock inc dword [rel tp_sleepers]
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .woken                      ; published meanwhile (see TP_KICK)
    sti                                 ; `sti; hlt`: no interrupt slips in between
    hlt
    cli
.woken:
    lock dec dword [rel tp_sleepers]
    jmp     .worker_wait

.got_job:
    cmp     dword [rel tp_stop], 0
    jne     .ap_halt
    mov     r13d, eax                   ; latch new generation

    ; Only participate if tid < tp_n_threads
    mov     r8, [rel tp_n_threads]
    cmp     r12, r8
    jae     .job_done

    ; Per-core callback (turbo/HWP): every participating worker runs it
    cmp     qword [rel tp_K], -1
    je      .run_core_fn

    ; Dynamic chunks [r0, r1) from the shared tp_next counter (see Phase 1
    ; threads.asm): a slowed-down core takes fewer chunks
.grab:
    mov     r14, [rel tp_chunk]
    lock xadd [rel tp_next], r14        ; r0
    mov     rcx, [rel tp_M]
    cmp     r14, rcx
    jae     .job_done
    mov     r15, r14
    add     r15, [rel tp_chunk]
    cmp     r15, rcx
    jbe     .run_slice
    mov     r15, rcx                    ; r1 = min(r0 + chunk, M)

.run_slice:
    ; Generic range callbacks use the same dynamically claimed [r14, r15)
    ; chunks as matmul/attention jobs; only the final call ABI differs.
    cmp     qword [rel tp_K], TP_JOB_FN
    je      .run_user_fn

    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
%if FAST_Q8
    test    rcx, rcx
    jz      .run_attn
%endif
%ifdef QWEN35
    cmp     rcx, 1
    je      .run_dn
%endif
    mov     r8,  r14                    ; r0
    mov     r9,  r15                    ; r1
    call    matmul_q8_0_range_any
    jmp     .grab
.run_core_fn:                           ; tp_on_all_cores: fn() once per core
    call    qword [rel tp_W]
    jmp     .job_done
.run_user_fn:
    mov     rdi, r14                    ; i0
    mov     rsi, r15                    ; i1
    mov     rdx, r12                    ; tid
    call    qword [rel tp_W]
    jmp     .grab
%if FAST_Q8
.run_attn:
    mov     rcx, r14                    ; h0
    mov     r8,  r15                    ; h1
    call    gqa_attn_range
    jmp     .grab
%endif
%ifdef QWEN35
.run_dn:                                ; K == 1: Gated-DeltaNet head job
    mov     rdi, r14                    ; h0
    mov     rsi, r15                    ; h1
    call    deltanet_heads_range
    jmp     .grab
%endif

.job_done:
    ; Lock-free TSO release store to this core's private 64B cache line
    lea     rax, [rel tp_done_arr]
    mov     rcx, r12
    shl     rcx, 6                      ; tid * 64
    mov     [rax + rcx], r13d
    jmp     .worker_wait

.ap_halt:
    cli
    hlt
    jmp     .ap_halt

; ----------------------------------------------------------------------------
; void tp_shutdown(void) — halts all AP workers cleanly
; ----------------------------------------------------------------------------
tp_shutdown:
    cmp     dword [rel g_smp_online_cpus], 1
    jle     .ret
    mov     dword [rel tp_stop], 1
    lock inc dword [rel tp_gen]
    TP_KICK
.ret:
    ret

; ----------------------------------------------------------------------------
; void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64 M, uint64 K)
; Exact same ABI and 4-row-aligned partitioning as Phase 1 src/threads.asm!
; ----------------------------------------------------------------------------
tp_matmul_q8_0:
%if FAST_Q8
    cmp     qword [rel q8b_n], 0     ; batched: activations already quantized
    jne     .quant_done
    ; Quantize input vector x[0..K-1] to Q8_0 ONCE before waking AP cores
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    push    r8
    mov     rdi, rsi                    ; x
    mov     rsi, r8                     ; K
    call    quantize_x_q8_0
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
.quant_done:
%endif
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .single_thread

    push    rbx
    push    r12
    sub     rsp, 8                      ; 16B aligned
    mov     rbx, rax                    ; n_threads

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     [rel tp_K], r8
    TP_CHUNKS

    ; Full memory barrier + broadcast new generation to all spinning APs
    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d                        ; r12d = new_gen
    TP_KICK

.run_bsp_slice:
    ; the BSP takes chunks like the APs (tid 0)
    mov     r8, [rel tp_chunk]
    lock xadd [rel tp_next], r8         ; r0
    mov     r9, [rel tp_M]
    cmp     r8, r9
    jae     .wait_workers
    mov     rax, r8
    add     rax, [rel tp_chunk]
    cmp     rax, r9
    cmovb   r9, rax                     ; r1 = min(r0 + chunk, M)

    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
    cmp     rcx, TP_JOB_FN
    je      .bsp_fn
%if FAST_Q8
    test    rcx, rcx
    jz      .bsp_attn
%endif
%ifdef QWEN35
    cmp     rcx, 1
    je      .bsp_dn
%endif
    call    matmul_q8_0_range_any
    jmp     .run_bsp_slice
%if FAST_Q8
.bsp_attn:
    mov     rcx, r8                     ; h0
    mov     r8,  r9                     ; h1
    call    gqa_attn_range
    jmp     .run_bsp_slice
%endif
.bsp_fn:
    mov     rdi, r8                      ; i0
    mov     rsi, r9                      ; i1
    xor     edx, edx                     ; tid 0
    call    qword [rel tp_W]
    jmp     .run_bsp_slice
%ifdef QWEN35
.bsp_dn:
    mov     rdi, r8                     ; h0
    mov     rsi, r9                     ; h1
    call    deltanet_heads_range
    jmp     .run_bsp_slice
%endif

.wait_workers:
    ; Spin-wait for each worker tid = 1 .. n_threads - 1
    lea     rdi, [rel tp_done_arr]
    mov     rcx, 1
.wait_tid:
    cmp     rcx, rbx
    jae     .all_done
    mov     rdx, rcx
    shl     rdx, 6
.spin_tid:
    cmp     dword [rdi + rdx], r12d
    je      .next_tid
    pause
    jmp     .spin_tid
.next_tid:
    inc     rcx
    jmp     .wait_tid

.all_done:
    lfence
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

.single_thread:
    mov     r9,  rcx                    ; r1 = M
    mov     rcx, r8                     ; K
    xor     r8d, r8d                    ; r0 = 0
    jmp     matmul_q8_0_range_any

; void tp_run(void (*fn)(uint64 i0, uint64 i1, uint64 tid), uint64 n)
; SysV AMD64 callback ABI: RDI=i0, RSI=i1, RDX=tid; caller-saved regs
; are volatile and callbacks must not re-enter this same thread pool.
; Dynamic callback chunks cover [0, n); tid 0 is the BSP.
tp_run:
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .run_single
    push    rbx
    push    r12
    sub     rsp, 8                      ; preserve 16-byte call alignment
    mov     rbx, rax                    ; n_threads
    mov     [rel tp_W], rdi              ; callback
    mov     [rel tp_M], rsi              ; n items
    mov     qword [rel tp_K], TP_JOB_FN
    TP_CHUNKS
    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d
    TP_KICK
    jmp     tp_matmul_q8_0.run_bsp_slice
.run_single:
    test    rsi, rsi
    jz      .run_empty
    mov     rax, rdi
    xor     edi, edi                    ; i0 = 0
    xor     edx, edx                    ; tid = 0
    jmp     rax
.run_empty:
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void tp_gqa_attn(uint64 layer_off, uint64 pos, uint64 scale_gqa_packed,
;                  uint64 n_heads)
; Dispatches GQA attention across SMP AP cores (tp_K = 0 signals attn job).
; ----------------------------------------------------------------------------
tp_gqa_attn:
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .attn_single

    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     qword [rel tp_K], 0
    TP_CHUNKS

    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d
    TP_KICK
    jmp     tp_matmul_q8_0.run_bsp_slice

.attn_single:
    mov     r8, rcx                     ; h1 = n_heads
    xor     ecx, ecx                    ; h0 = 0
    jmp     gqa_attn_range
%endif
%ifdef QWEN35

; ----------------------------------------------------------------------------
; void tp_deltanet(uint64 n_heads)   job kind tp_K = 1; params are in transformer.asm g_dn_job
; ----------------------------------------------------------------------------
tp_deltanet:
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .dn_single
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax
    mov     [rel tp_M], rdi
    mov     qword [rel tp_K], 1
    TP_CHUNKS
    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d
    TP_KICK
    jmp     tp_matmul_q8_0.run_bsp_slice
.dn_single:
    mov     rsi, rdi                    ; h1 = n_heads
    xor     edi, edi                    ; h0 = 0
    jmp     deltanet_heads_range
%endif

; ----------------------------------------------------------------------------
; void tp_on_all_cores(void (*fn)(void) in rdi)
; Run fn on the BSP and every worker that participates in the thread pool.
; Used to apply a turbo/HWP policy per core. fn must be #GP-safe and must
; not re-enter the thread pool. If SMP is not up, fn runs only on the caller.
; ----------------------------------------------------------------------------
tp_on_all_cores:
    test    rdi, rdi
    jz      .ret
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .just_me

    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax                    ; n_threads
    mov     [rel tp_W], rdi
    mov     qword [rel tp_K], -1
    mov     qword [rel tp_M], 1         ; non-zero so slice math is harmless

    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d                        ; new_gen
    TP_KICK                             ; halted workers (idle=1) must run it too

    call    qword [rel tp_W]

    lea     rdi, [rel tp_done_arr]
    mov     rcx, 1
.wait:
    cmp     rcx, rbx
    jae     .done
    mov     rdx, rcx
    shl     rdx, 6
.spin:
    cmp     dword [rdi + rdx], r12d
    je      .next
    pause
    jmp     .spin
.next:
    inc     rcx
    jmp     .wait
.done:
    lfence
    add     rsp, 8
    pop     r12
    pop     rbx
.ret:
    ret

.just_me:
    jmp     rdi

%ifdef KVM_IDLE
; Only the idle console may enable interrupts. The BSP periodically rechecks
; COM1 and PS/2. APs sleep until the line completes, never between matmuls.
global console_idle
global console_wake
global idle_irq

idle_init:
    push    rbx
    mov     eax, 1
    cpuid
    test    ecx, 1 << 31                ; hypervisor present
    jz      .done
    mov     eax, 0x40000000
    cpuid
    cmp     ebx, 'KVMK'
    jne     .done
    cmp     ecx, 'VMKV'
    jne     .done
    cmp     edx, 'M'
    jne     .done
    mov     ecx, 0x1B
    rdmsr
    and     eax, 0xC00
    cmp     eax, 0x800                  ; enabled, xAPIC MMIO mode
    jne     .done
    mov     al, 0xFF                    ; keep legacy devices polled
    out     0x21, al
    out     0xA1, al
    call    idle_init_core
    mov     byte [rel idle_enabled], 1
.done:
    pop     rbx
    ret

idle_init_core:
    mov     rax, [rel g_smp_apic_base]
    or      dword [rax + APIC_REG_SVR], 0x1FF
    mov     dword [rax + APIC_REG_TIMER_DIV], 3 ; KVM 1 GHz / 16
    mov     dword [rax + APIC_REG_LVT_TIMER], IDLE_VECTOR
    ret

console_idle:
    cmp     byte [rel idle_enabled], 0
    jne     .sleep
    pause
    ret
.sleep:
    mov     byte [rel at_console], 1
    mov     ecx, 250000                 ; ~4 ms
idle_wait:
    mov     rax, [rel g_smp_apic_base]
    mov     [rax + APIC_REG_TIMER_INIT], ecx
    ; IF is clear on entry. A pending interrupt cannot slip between STI
    ; and HLT. Even a stale wake is safe: both callers retest their loop.
    sti
    hlt
    cli
    mov     dword [rax + APIC_REG_TIMER_INIT], 0
    ret

idle_irq:
    push    rax
    mov     rax, [rel g_smp_apic_base]
    mov     dword [rax + APIC_REG_EOI], 0
    pop     rax
    iretq

console_wake:
    cmp     byte [rel at_console], 0
    je      .done
    xor     eax, eax
    xchg    al, [rel at_console]        ; publish before sending the IPI
    cmp     dword [rel g_smp_online_cpus], 1
    jbe     .done
    push    r13
    mov     r13, [rel g_smp_apic_base]
    mov     dword [r13 + APIC_REG_ICR_LO], 0x000C4000 | IDLE_VECTOR
    call    apic_wait_icr
    pop     r13
.done:
    ret
%endif

; ============================================================================
; Position-Independent 16-bit -> 32-bit -> 64-bit AP Trampoline (copied to 0x8000)
; ZERO relocations inside this block — all offsets evaluated at assembly time!
; ============================================================================
section .rodata
align 16
ap_trampoline_start:
bits 16
default abs
    cli
    cld
    xor     ax, ax
    mov     ds, ax
    mov     es, ax
    mov     ss, ax

    ; Load self-contained trampoline GDT (selectors match kernel's 0x08 / 0x10!)
    o32 lgdt [TRAMP_BASE + (tramp_gdtr - ap_trampoline_start)]

    ; Enable Protected Mode (CR0.PE = 1)
    mov     eax, cr0
    or      eax, 1
    mov     cr0, eax

    ; Far jump to 32-bit Protected Mode (selector 0x18 = 32-bit code)
    jmp     dword 0x18:(TRAMP_BASE + (ap_pm32 - ap_trampoline_start))

align 4
bits 32
ap_pm32:
    mov     ax, 0x20                    ; 32-bit data selector
    mov     ds, ax
    mov     es, ax
    mov     ss, ax

    ; Load BSP's 4-level PML4 page table
    mov     eax, [TRAMP_PML4]
    mov     cr3, eax

    ; Enable PAE (CR4.PAE = bit 5)
    mov     eax, cr4
    or      eax, (1 << 5)
    mov     cr4, eax

    ; Enable Long Mode (IA32_EFER.LME = bit 8)
    mov     ecx, 0xC0000080
    rdmsr
    or      eax, (1 << 8)
    wrmsr

    ; Enable Paging (CR0.PG = bit 31)
    mov     eax, cr0
    or      eax, 0x80000000
    mov     cr0, eax

    ; Far jump to 64-bit Long Mode (selector 0x08 = 64-bit code, matching gdt64!)
    jmp     0x08:(TRAMP_BASE + (ap_lm64 - ap_trampoline_start))

align 8
bits 64
ap_lm64:
    mov     ax, 0x10                    ; 64-bit data selector (matching gdt64!)
    mov     ds, ax
    mov     es, ax
    mov     ss, ax
    mov     fs, ax
    mov     gs, ax

    mov     eax, TRAMP_ENTRY64          ; zero-extended to 64-bit 0x8F88
    mov     rax, [rax]                  ; load 64-bit ap_entry64
    jmp     rax

align 8
tramp_gdt:
    dq 0x0000000000000000               ; 0x00: Null
    dq 0x00AF9A000000FFFF               ; 0x08: 64-bit Code (L=1)
    dq 0x00CF92000000FFFF               ; 0x10: 64-bit Data
    dq 0x00CF9A000000FFFF               ; 0x18: 32-bit Code (D=1)
    dq 0x00CF92000000FFFF               ; 0x20: 32-bit Data
tramp_gdt_end:

tramp_gdtr:
    dw tramp_gdt_end - tramp_gdt - 1
    dd TRAMP_BASE + (tramp_gdt - ap_trampoline_start)
ap_trampoline_end:

; Restore default rel for any trailing code
bits 64
default rel

m_acpi_pm:   db "[acpi] power button pm1_evt=0x", 0
m_acpi_cnt:  db " pm1_cnt=0x", 0
m_acpi_s5:   db " s5=", 0
m_acpi_nl:   db 10, 0
m_acpi_btn:  db 10, "[acpi] power button: powering off", 10, 0

; ============================================================================
; SMP & Spin-Barrier State (.bss — 0 bytes in ELF file)
; ============================================================================
section .bss
alignb 64
tp_gen:            resd 1
tp_stop:           resd 1
tp_n_threads:      resq 1
tp_W:              resq 1
tp_x:              resq 1
tp_out:            resq 1
tp_M:              resq 1
tp_K:              resq 1
tp_chunk:          resq 1

alignb 64
tp_next:           resq 1             ; next unclaimed row / item (own cache line)

alignb 8
madt_ptr:          resq 1
fadt_ptr:          resq 1
pm1a_evt:          resd 1
pm1a_en:           resd 1
pm1a_cnt:          resd 1
pm1b_cnt:          resd 1
slp_typa:          resd 1
slp_typb:          resd 1
s5_ok:             resd 1
n_ssdt:            resd 1
ssdt_ptrs:         resq MAX_SSDT
g_pwrbtn_ok:       resd 1

alignb 64
tp_sleepers:       resd 1             ; workers halted (or about to) in .worker_wait
g_idle_ok:         resd 1             ; 1 = idle halts on (LAPIC timer calibrated)
g_idle_off:        resd 1             ; cmdline idle=0: spin like before
lapic_ticks_ms:    resd 1
tp_spin_tsc:       resq 1

alignb 64
tp_done_arr:       resb OS_MAX_CPUS * 64

alignb 64
g_smp_apic_base:   resq 1
g_apic_x2:         resd 1             ; 1 = Local APIC in x2APIC (MSR) mode
g_opt_x2apic:      resd 1             ; cmdline x2apic=1: force x2APIC
g_acpi_src:        resd 1             ; ACPI_SRC_*
g_smp_total_cpus:  resd 1
g_smp_online_cpus: resd 1
smp_next_tid:      resd 1
n_ap_ids:          resd 1
bsp_apic_id:       resb 1
ap_apic_ids:       resb OS_MAX_CPUS
ap_started:        resb 256

alignb 64
ap_stacks:         resb OS_MAX_CPUS * AP_STACK_SIZE

%ifdef KVM_IDLE
alignb 64
idle_enabled:      resb 1
at_console:        resb 1
%endif
