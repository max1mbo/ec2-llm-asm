; ============================================================================
; test_gemv_moe_dp4a.asm - RDNA2 (gfx1032) DP4A MoE kernel numeric parity test:
;   gemv_iq4xs_q8_mt (K=2048, N_gate=512, fused SwiGLU)
;   q8k_512_quant    (K=512 -> hq, hd[2], hbs[16])
;   gemv_q4k_512_q8_mt (K=512, N=2048)
;
; Tests ntok = 1, 3, 4 with deterministic negative & positive weights and
; activations against exact CPU int8 DP4A references.
; Usage: ./test_gemv_moe_dp4a
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "rdna_target.inc"

extern g_kfd, kfd_init, kfd_alloc, kfd_dispatch, kfd_wait, kfd_puts, kfd_putu
extern exp_f64

%define OFF_IQ4     0x0000
%define OFF_Q512    0x2000
%define OFF_Q4K     0x3000
%define CODE_BYTES  0x5000

%define GU_BYTES    0x114000            ; Q (0x100000) + SC (0x10000) + D (0x4000)
%define DN_BYTES    0x94000             ; Q (0x80000)  + S  (0x10000) + D (0x4000)

section .rodata
msg_banner: db "=== llm.asm ", RDNA_NAME, " DP4A MoE numeric parity (iq4xs_q8_mt + q8k_512_quant + q4k_512_q8_mt) ===", 10, 0
msg_fail:   db "[FAIL] step ", 0
msg_qbad:   db "[FAIL] q8k_512_quant mismatch tok=", 0
msg_bad_gu: db "[FAIL] gemv_iq4xs_q8_mt mismatch tok=", 0
msg_bad_dn: db "[FAIL] gemv_q4k_512_q8_mt mismatch tok=", 0
msg_row:    db " row=", 0
msg_got:    db " gpu*1e3=", 0
msg_exp:    db " ref*1e3=", 0
msg_pass:   db "[PASS] ntok=", 0
msg_guerr:  db " iq4xs_max_err*1e6=", 0
msg_dnerr:  db " q4k_max_err*1e6=", 0
msg_allok:  db "[PASS] all 3 DP4A MoE kernels match CPU int8 reference across ntok=1,3,4", 10, 0
msg_nl:     db 10, 0
msg_minus:  db "-", 0
kvalues:    db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113

align 4
f_inv127:   dd 0.007874015748031496
f_1e3:      dd 1000.0
f_1e6:      dd 1000000.0
tol_d:      dd 1.0e-5
tol_gu_abs: dd 2.0e-3
tol_dn_abs: dd 1.0e-3
tol_rel:    dd 5.0e-5
align 8
d_one:      dq 1.0
d_neg:      dq 0x8000000000000000
align 16
abs_mask:   dd 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF

section .bss
alignb 8
rng:        resq 1
code_va:    resq 1
karg_va:    resq 1
buf_wgu:    resq 1
buf_wdn:    resq 1
buf_xq:     resq 1                      ; 4 * 2048
buf_xd:     resq 1                      ; 4 * 32
buf_h:      resq 1                      ; 4 * 2048 (512 f32)
buf_hq:     resq 1                      ; 4 * 512
buf_hd:     resq 1                      ; 4 * 8
buf_hbs:    resq 1                      ; 4 * 64
buf_y:      resq 1                      ; 4 * 8192 (2048 f32)
cur_ntok:   resq 1
max_gu_err: resd 1
max_dn_err: resd 1
ref_val:    resd 1
ref_sumabs: resd 1

section .text
%include "gemv_iq4xs_q8_mt_kernel.inc"
%include "q8k_512_quant_kernel.inc"
%include "gemv_q4k_512_q8_mt_kernel.inc"

xorshift:
    mov     rax, [rng]
    mov     rdx, rax
    shl     rdx, 13
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 7
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 17
    xor     rax, rdx
    mov     [rng], rax
    ret

die:
    lea     rdi, [msg_fail]
    call    kfd_puts
    mov     edi, ebx
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

alloc_or_die:
    call    kfd_alloc
    test    rax, rax
    js      die
    ret

put_s32:
    test    edi, edi
    jns     .pos
    push    rdi
    lea     rdi, [msg_minus]
    call    kfd_puts
    pop     rdi
    neg     edi
.pos:
    mov     edi, edi
    call    kfd_putu
    ret

; fill_inputs(): W_gu (IQ4_XS), W_dn (Q4_K), xq (i8), xd (f32) with neg & pos values
fill_inputs:
    ; W_gu Q (0x100000 bytes) + SC (0x10000 bytes, signed i8 in [-32, 31])
    mov     rdi, [buf_wgu]
    xor     r9, r9
.gu_q:
    call    xorshift
    mov     [rdi + r9], al
    inc     r9
    cmp     r9, 0x100000
    jb      .gu_q
.gu_sc:
    call    xorshift
    and     eax, 0x3F
    sub     eax, 32                         ; signed [-32, 31]
    mov     [rdi + r9], al
    inc     r9
    cmp     r9, 0x110000
    jb      .gu_sc
    ; W_gu D (0x4000 bytes = 8192 fp16 scales in [2^-12, 2^-11))
    xor     r9, r9
.gu_d:
    call    xorshift
    and     eax, 0x03FF
    or      eax, 0x1000
    mov     [rdi + 0x110000 + r9 * 2], ax
    inc     r9
    cmp     r9, 8192
    jb      .gu_d
    ; W_dn Q (0x80000 bytes) + S (0x10000 bytes, u8 in [0..63]) + D (0x4000 bytes = 8192 fp16)
    mov     rdi, [buf_wdn]
    xor     r9, r9
.dn_q:
    call    xorshift
    mov     [rdi + r9], al
    inc     r9
    cmp     r9, 0x80000
    jb      .dn_q
.dn_s:
    call    xorshift
    and     eax, 0x3F
    mov     [rdi + r9], al
    inc     r9
    cmp     r9, 0x90000
    jb      .dn_s
    xor     r9, r9
.dn_d:
    call    xorshift
    and     eax, 0x03FF
    or      eax, 0x2000
    mov     [rdi + 0x90000 + r9 * 2], ax
    inc     r9
    cmp     r9, 8192
    jb      .dn_d
    ; xq (4 * 2048 signed i8 in [-127, 127])
    mov     rdi, [buf_xq]
    xor     r9, r9
.xq:
    call    xorshift
    mov     [rdi + r9], al
    inc     r9
    cmp     r9, 4 * 2048
    jb      .xq
    ; xd (4 * 8 f32 scales in [0.004, 0.008])
    mov     rdi, [buf_xd]
    xor     r9, r9
.xd:
    call    xorshift
    and     eax, 0xFFFF
    cvtsi2ss xmm0, eax
    mulss   xmm0, [f_inv127]
    mulss   xmm0, [f_inv127]
    mulss   xmm0, [f_inv127]
    movss   [rdi + r9 * 4], xmm0
    inc     r9
    cmp     r9, 4 * 8
    jb      .xd
    ret

; cpu_iq4_dot(rdi = tok, rsi = row 0..1023) -> xmm0 = dot, xmm1 = sumabs
cpu_iq4_dot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                        ; tok
    mov     r13, rsi                        ; row
    vxorps  xmm6, xmm6, xmm6                ; acc
    vxorps  xmm7, xmm7, xmm7                ; sumabs
    xor     r14, r14                        ; sub-block s = 0..63
.sb:
    cmp     r14, 64
    jae     .done
    ; Q ptr = buf_wgu + row * 1024 + s * 16
    mov     rsi, r13
    shl     rsi, 10
    mov     rax, r14
    shl     rax, 4
    add     rsi, rax
    add     rsi, [buf_wgu]
    ; xq ptr = buf_xq + tok * 2048 + s * 32
    mov     rdi, r12
    shl     rdi, 11
    mov     rax, r14
    shl     rax, 5
    add     rdi, rax
    add     rdi, [buf_xq]
    ; sc = i8 at buf_wgu + 0x100000 + row * 64 + s
    mov     rax, r13
    shl     rax, 6
    add     rax, r14
    mov     rdx, [buf_wgu]
    movsx   r8d, byte [rdx + 0x100000 + rax]
    ; d = fp16 at buf_wgu + 0x110000 + row * 16 + (s >> 3) * 2
    mov     rax, r13
    shl     rax, 4
    add     rax, rdx
    mov     rcx, r14
    shr     rcx, 3
    movzx   r9d, word [rax + rcx * 2 + 0x110000]
    vmovd   xmm2, r9d
    vcvtph2ps xmm2, xmm2                    ; d_w
    ; xd = f32 at buf_xd + tok * 32 + (s >> 3) * 4
    mov     rax, r12
    shl     rax, 5
    add     rax, [buf_xd]
    movss   xmm3, [rax + rcx * 4]           ; d_x
    ; dot32 = sum_{j=0..31} kvalues[q[j]] * xq[j]
    lea     r10, [kvalues]
    xor     ebp, ebp
    xor     ecx, ecx
.el:
    mov     edx, ecx
    and     edx, 15
    movzx   eax, byte [rsi + rdx]
    cmp     ecx, 16
    jb      .lo
    shr     eax, 4
.lo:
    and     eax, 15
    movsx   eax, byte [r10 + rax]
    movsx   edx, byte [rdi + rcx]
    imul    eax, edx
    add     ebp, eax
    inc     ecx
    cmp     ecx, 32
    jb      .el
    cvtsi2ss xmm0, ebp
    cvtsi2ss xmm1, r8d
    mulss   xmm0, xmm1
    mulss   xmm0, xmm2
    mulss   xmm0, xmm3
    addss   xmm6, xmm0
    andps   xmm0, [abs_mask]
    addss   xmm7, xmm0
    inc     r14
    jmp     .sb
.done:
    movaps  xmm0, xmm6
    movaps  xmm1, xmm7
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cpu_ref_q4k(rdi = tok, rsi = row 0..2047) -> [ref_val], [ref_sumabs]
cpu_ref_q4k:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                        ; tok
    mov     r13, rsi                        ; row
    vxorps  xmm6, xmm6, xmm6                ; acc
    vxorps  xmm7, xmm7, xmm7                ; sumabs
    xor     r14, r14                        ; sub-block s = 0..15
.sb:
    cmp     r14, 16
    jae     .done
    ; Q ptr = buf_wdn + row * 256 + s * 16
    mov     rsi, r13
    shl     rsi, 8
    mov     rax, r14
    shl     rax, 4
    add     rsi, rax
    add     rsi, [buf_wdn]
    ; hq ptr = buf_hq + tok * 512 + s * 32
    mov     rdi, r12
    shl     rdi, 9
    mov     rax, r14
    shl     rax, 5
    add     rdi, rax
    add     rdi, [buf_hq]
    ; sc, m at buf_wdn + 0x80000 + row * 32 + s * 2
    mov     rax, r13
    shl     rax, 5
    mov     rdx, [buf_wdn]
    add     rax, rdx
    movzx   r8d, byte [rax + r14 * 2 + 0x80000]
    movzx   r9d, byte [rax + r14 * 2 + 0x80001]
    ; d, dmin at buf_wdn + 0x90000 + row * 8 + (s >> 3) * 4
    mov     rax, r13
    shl     rax, 3
    add     rax, rdx
    mov     rcx, r14
    shr     rcx, 3
    movzx   ebx, word [rax + rcx * 4 + 0x90000]
    vmovd   xmm2, ebx
    vcvtph2ps xmm2, xmm2                    ; d
    movzx   ebx, word [rax + rcx * 4 + 0x90002]
    vmovd   xmm3, ebx
    vcvtph2ps xmm3, xmm3                    ; dmin
    ; hd at buf_hd + tok * 8 + (s >> 3) * 4
    mov     rax, r12
    shl     rax, 3
    add     rax, [buf_hd]
    movss   xmm4, [rax + rcx * 4]           ; hd
    ; hbs at buf_hbs + tok * 64 + s * 4
    mov     rax, r12
    shl     rax, 6
    add     rax, [buf_hbs]
    movss   xmm5, [rax + r14 * 4]           ; hbs = sum_32(hq) * hd
    xor     ebp, ebp
    xor     ecx, ecx
.el:
    mov     edx, ecx
    and     edx, 15
    movzx   eax, byte [rsi + rdx]
    cmp     ecx, 16
    jb      .lo
    shr     eax, 4
.lo:
    and     eax, 15
    movsx   edx, byte [rdi + rcx]
    imul    eax, edx
    add     ebp, eax
    inc     ecx
    cmp     ecx, 32
    jb      .el
    ; term = (d * sc * hd) * dot - (dmin * m) * hbs
    cvtsi2ss xmm0, ebp
    cvtsi2ss xmm1, r8d
    mulss   xmm0, xmm1
    mulss   xmm0, xmm2
    mulss   xmm0, xmm4
    cvtsi2ss xmm1, r9d
    mulss   xmm1, xmm3
    mulss   xmm1, xmm5
    subss   xmm0, xmm1
    addss   xmm6, xmm0
    andps   xmm0, [abs_mask]
    addss   xmm7, xmm0
    inc     r14
    jmp     .sb
.done:
    movss   [ref_val], xmm6
    movss   [ref_sumabs], xmm7
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; test_ntok(rdi = ntok in 1..4)
test_ntok:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     [cur_ntok], rdi
    ; 1. Dispatch gemv_iq4xs_q8_mt
    mov     rax, [karg_va]
    mov     rdx, [buf_wgu]
    mov     [rax + 0], rdx
    mov     rdx, [buf_xq]
    mov     [rax + 8], rdx
    mov     rdx, [buf_xd]
    mov     [rax + 16], rdx
    mov     rdx, [buf_h]
    mov     [rax + 24], rdx
    mov     edx, [cur_ntok]
    mov     [rax + 32], edx
    mov     rdi, [code_va]
    add     rdi, OFF_IQ4
    mov     rsi, rax
    mov     edx, 32 * 256
    mov     ecx, 256
    xor     r8d, r8d
    call    kfd_dispatch
    mov     ebx, 20
    test    rax, rax
    js      die
    mov     edi, 5000
    call    kfd_wait
    mov     ebx, 21
    test    rax, rax
    js      die
    ; Verify every (tok, r in 0..511): h[t][r] == silu(gate) * up
    mov     dword [max_gu_err], 0
    xor     r12, r12
.gtok:
    cmp     r12, [cur_ntok]
    jae     .q512
    xor     r13, r13
.grow:
    cmp     r13, 512
    jae     .gtnxt
    mov     rdi, r12
    mov     rsi, r13
    call    cpu_iq4_dot
    movss   [rsp], xmm0                     ; gate
    movss   [rsp + 4], xmm1                 ; gate sumabs
    mov     rdi, r12
    lea     rsi, [r13 + 512]
    call    cpu_iq4_dot
    movss   [rsp + 8], xmm0                 ; up
    ; silu(gate) * up using exp_f64
    cvtss2sd xmm0, [rsp]
    xorpd   xmm0, [d_neg]                   ; -gate
    call    exp_f64
    addsd   xmm0, [d_one]                   ; 1 + exp(-gate)
    cvtss2sd xmm1, [rsp]
    divsd   xmm1, xmm0                      ; silu(gate)
    cvtss2sd xmm2, [rsp + 8]
    mulsd   xmm1, xmm2                      ; ref h
    cvtsd2ss xmm1, xmm1
    mov     rax, r12
    shl     rax, 9
    add     rax, r13
    mov     rdx, [buf_h]
    movss   xmm0, [rdx + rax * 4]           ; gpu h
    movaps  xmm2, xmm0
    subss   xmm2, xmm1
    andps   xmm2, [abs_mask]
    movaps  xmm3, xmm1
    andps   xmm3, [abs_mask]
    mulss   xmm3, [tol_rel]
    addss   xmm3, [tol_gu_abs]
    ucomiss xmm2, xmm3
    ja      .bad_gu
    maxss   xmm2, [max_gu_err]
    movss   [max_gu_err], xmm2
    inc     r13
    jmp     .grow
.gtnxt:
    inc     r12
    jmp     .gtok
.bad_gu:
    lea     rdi, [msg_bad_gu]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_row]
    call    kfd_puts
    mov     rdi, r13
    call    kfd_putu
    lea     rdi, [msg_got]
    call    kfd_puts
    mulss   xmm0, [f_1e3]
    cvtss2si edi, xmm0
    call    put_s32
    lea     rdi, [msg_exp]
    call    kfd_puts
    mulss   xmm1, [f_1e3]
    cvtss2si edi, xmm1
    call    put_s32
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

    ; 2. Dispatch q8k_512_quant and verify hd + hbs
.q512:
    mov     rax, [karg_va]
    mov     rdx, [buf_h]
    mov     [rax + 0], rdx
    mov     rdx, [buf_hq]
    mov     [rax + 8], rdx
    mov     rdx, [buf_hd]
    mov     [rax + 16], rdx
    mov     rdx, [buf_hbs]
    mov     [rax + 24], rdx
    mov     rdi, [code_va]
    add     rdi, OFF_Q512
    mov     rsi, rax
    mov     rdx, [cur_ntok]
    shl     rdx, 6                          ; ntok * 64
    mov     ecx, 64
    xor     r8d, r8d
    call    kfd_dispatch
    mov     ebx, 30
    test    rax, rax
    js      die
    mov     edi, 5000
    call    kfd_wait
    mov     ebx, 31
    test    rax, rax
    js      die
    ; Verify for each tok: 2 halves (256 elems) hd == amax/127, 16 sub-blocks hbs == sum_32(hq)*hd
    xor     r12, r12
.qtok:
    cmp     r12, [cur_ntok]
    jae     .dn_go
    xor     r13, r13                        ; half 0..1
.qhalf:
    cmp     r13, 2
    jae     .qtnxt
    mov     rax, r12
    shl     rax, 9
    mov     rdx, r13
    shl     rdx, 8
    add     rax, rdx
    mov     rsi, [buf_h]
    lea     rsi, [rsi + rax * 4]
    vxorps  xmm0, xmm0, xmm0
    xor     ecx, ecx
.qamax:
    movss   xmm1, [rsi + rcx * 4]
    andps   xmm1, [abs_mask]
    maxss   xmm0, xmm1
    inc     ecx
    cmp     ecx, 256
    jb      .qamax
    mulss   xmm0, [f_inv127]                ; expected hd
    mov     rax, r12
    shl     rax, 3
    add     rax, [buf_hd]
    movss   xmm2, [rax + r13 * 4]           ; gpu hd
    movaps  xmm1, xmm2
    subss   xmm1, xmm0
    andps   xmm1, [abs_mask]
    ucomiss xmm1, [tol_d]
    ja      .qbad
    ; check 8 sub-blocks of 32 inside this half
    xor     r14, r14
.qsb:
    cmp     r14, 8
    jae     .qhnxt
    mov     rax, r13
    shl     rax, 3
    add     rax, r14                        ; sub-block s = 0..15
    mov     rdx, r12
    shl     rdx, 9
    mov     rcx, rax
    shl     rcx, 5
    add     rdx, rcx
    add     rdx, [buf_hq]
    xor     ebp, ebp
    xor     ecx, ecx
.qsum:
    movsx   ebx, byte [rdx + rcx]
    add     ebp, ebx
    inc     ecx
    cmp     ecx, 32
    jb      .qsum
    cvtsi2ss xmm1, ebp
    mulss   xmm1, xmm2                      ; sum_32(hq) * hd
    mov     rdx, r12
    shl     rdx, 6
    add     rdx, [buf_hbs]
    subss   xmm1, [rdx + rax * 4]
    andps   xmm1, [abs_mask]
    ucomiss xmm1, [tol_d]
    ja      .qbad
    inc     r14
    jmp     .qsb
.qhnxt:
    inc     r13
    jmp     .qhalf
.qtnxt:
    inc     r12
    jmp     .qtok
.qbad:
    lea     rdi, [msg_qbad]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

    ; 3. Dispatch gemv_q4k_512_q8_mt and verify every (tok, row in 0..2047)
.dn_go:
    mov     rax, [karg_va]
    mov     rdx, [buf_wdn]
    mov     [rax + 0], rdx
    mov     rdx, [buf_hq]
    mov     [rax + 8], rdx
    mov     rdx, [buf_hd]
    mov     [rax + 16], rdx
    mov     rdx, [buf_hbs]
    mov     [rax + 24], rdx
    mov     rdx, [buf_y]
    mov     [rax + 32], rdx
    mov     edx, [cur_ntok]
    mov     [rax + 40], edx
    mov     rdi, [code_va]
    add     rdi, OFF_Q4K
    mov     rsi, rax
    mov     edx, 32 * 256
    mov     ecx, 256
    xor     r8d, r8d
    call    kfd_dispatch
    mov     ebx, 40
    test    rax, rax
    js      die
    mov     edi, 5000
    call    kfd_wait
    mov     ebx, 41
    test    rax, rax
    js      die
    mov     dword [max_dn_err], 0
    xor     r12, r12
.dtok:
    cmp     r12, [cur_ntok]
    jae     .pass
    xor     r13, r13
.drow:
    cmp     r13, 2048
    jae     .dtnxt
    mov     rdi, r12
    mov     rsi, r13
    call    cpu_ref_q4k
    mov     rax, r12
    shl     rax, 11
    add     rax, r13
    mov     rdx, [buf_y]
    movss   xmm0, [rdx + rax * 4]
    movss   xmm1, [ref_val]
    movaps  xmm2, xmm0
    subss   xmm2, xmm1
    andps   xmm2, [abs_mask]
    movss   xmm3, [ref_sumabs]
    mulss   xmm3, [tol_rel]
    addss   xmm3, [tol_dn_abs]
    ucomiss xmm2, xmm3
    ja      .bad_dn
    maxss   xmm2, [max_dn_err]
    movss   [max_dn_err], xmm2
    inc     r13
    jmp     .drow
.dtnxt:
    inc     r12
    jmp     .dtok
.bad_dn:
    lea     rdi, [msg_bad_dn]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_row]
    call    kfd_puts
    mov     rdi, r13
    call    kfd_putu
    lea     rdi, [msg_got]
    call    kfd_puts
    mulss   xmm0, [f_1e3]
    cvtss2si edi, xmm0
    call    put_s32
    lea     rdi, [msg_exp]
    call    kfd_puts
    mulss   xmm1, [f_1e3]
    cvtss2si edi, xmm1
    call    put_s32
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

.pass:
    lea     rdi, [msg_pass]
    call    kfd_puts
    mov     rdi, [cur_ntok]
    call    kfd_putu
    lea     rdi, [msg_guerr]
    call    kfd_puts
    movss   xmm0, [max_gu_err]
    mulss   xmm0, [f_1e6]
    cvtss2si edi, xmm0
    call    kfd_putu
    lea     rdi, [msg_dnerr]
    call    kfd_puts
    movss   xmm0, [max_dn_err]
    mulss   xmm0, [f_1e6]
    cvtss2si edi, xmm0
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

global _start
_start:
    and     rsp, -16
    mov     rax, 0x9E3779B97F4A7C15
    mov     [rng], rax
    lea     rdi, [msg_banner]
    call    kfd_puts
    KFD_TEST_GPU
    call    kfd_init
    mov     ebx, 1
    test    rax, rax
    js      die

    mov     edi, CODE_BYTES
    mov     esi, KA_HOST | KA_EXEC
    mov     ebx, 2
    call    alloc_or_die
    mov     [code_va], rax
    mov     rdi, rax
    lea     rsi, [amd_gemv_iq4xs_q8_mt_kd]
    mov     rcx, amd_gemv_iq4xs_q8_mt_end - amd_gemv_iq4xs_q8_mt_kd
    rep     movsb
    mov     rdi, [code_va]
    add     rdi, OFF_Q512
    lea     rsi, [amd_q8k_512_quant_kd]
    mov     rcx, amd_q8k_512_quant_end - amd_q8k_512_quant_kd
    rep     movsb
    mov     rdi, [code_va]
    add     rdi, OFF_Q4K
    lea     rsi, [amd_gemv_q4k_512_q8_mt_kd]
    mov     rcx, amd_gemv_q4k_512_q8_mt_end - amd_gemv_q4k_512_q8_mt_kd
    rep     movsb

    mov     edi, 4096
    mov     esi, KA_HOST
    mov     ebx, 3
    call    alloc_or_die
    mov     [karg_va], rax

    mov     edi, GU_BYTES
    mov     esi, KA_HOST
    mov     ebx, 4
    call    alloc_or_die
    mov     [buf_wgu], rax

    mov     edi, DN_BYTES
    mov     esi, KA_HOST
    mov     ebx, 5
    call    alloc_or_die
    mov     [buf_wdn], rax

    mov     edi, 8192
    mov     esi, KA_HOST
    mov     ebx, 6
    call    alloc_or_die
    mov     [buf_xq], rax

    mov     edi, 4096
    mov     esi, KA_HOST
    mov     ebx, 7
    call    alloc_or_die
    mov     [buf_xd], rax

    mov     edi, 8192
    mov     esi, KA_HOST
    mov     ebx, 8
    call    alloc_or_die
    mov     [buf_h], rax

    mov     edi, 4096
    mov     esi, KA_HOST
    mov     ebx, 9
    call    alloc_or_die
    mov     [buf_hq], rax

    mov     edi, 4096
    mov     esi, KA_HOST
    mov     ebx, 10
    call    alloc_or_die
    mov     [buf_hd], rax

    mov     edi, 4096
    mov     esi, KA_HOST
    mov     ebx, 11
    call    alloc_or_die
    mov     [buf_hbs], rax

    mov     edi, 32768
    mov     esi, KA_HOST
    mov     ebx, 12
    call    alloc_or_die
    mov     [buf_y], rax

    call    fill_inputs
    mov     edi, 1
    call    test_ntok
    mov     edi, 3
    call    test_ntok
    mov     edi, 4
    call    test_ntok

    lea     rdi, [msg_allok]
    call    kfd_puts
    mov     eax, SYS_exit_group
    xor     edi, edi
    syscall
