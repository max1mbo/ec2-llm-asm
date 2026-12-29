; AMX-INT8 batched Q8_0 matmul, available behind the AVX-512 VNNI dispatch.
bits 64
default rel
%include "amx.inc"
%include "constants.inc"

%if HAVE_AMX
%define AMX_XT_BLK (PREFILL_BATCH_MAX * 32)
%define AMX_SX_BLK (PREFILL_BATCH_MAX * 4)
%if PREFILL_BATCH_MAX % 32
%error "AMX path: PREFILL_BATCH_MAX must be a multiple of 32"
%endif

extern g_q8vnni
extern g_fp16_scales
extern amx_attn_detect
extern q8b_n
extern q8b_out_stride
extern q8r_vnni_range

section .text

; Called from matmul_set_fp16 after the AVX-512 VNNI check (g_q8vnni): tile
; support, fp16 row scales, tile-data permission (Linux, process-wide).
global amx_detect
amx_detect:
    push    rbx
    xor     r8d, r8d
    cmp     dword [rel g_q8vnni], 0
    je      .done
    cmp     dword [rel g_fp16_scales], 0
    je      .done                       ; v1 fp32 row scales: VNNI kernel
    cmp     dword [rel g_amx_off], 0
    jne     .done
    mov     eax, 7                      ; VNNI detection already checked leaf 7
    xor     ecx, ecx
    cpuid
    and     edx, (1 << 24) | (1 << 25)  ; AMX-TILE | AMX-INT8
    cmp     edx, (1 << 24) | (1 << 25)
    jne     .done
    xor     ecx, ecx
    xgetbv
    and     eax, AMX_TILE_XCR0
    cmp     eax, AMX_TILE_XCR0
    jne     .done
%ifndef BARE_METAL
    mov     eax, 158                    ; arch_prctl
    mov     edi, 0x1023                 ; ARCH_REQ_XCOMP_PERM
    mov     esi, 18                     ; XFEATURE_XTILEDATA
    syscall
    test    rax, rax
    jnz     .done
%endif
    mov     r8d, 1
.done:
    mov     [rel g_amx], r8d
    call    amx_attn_detect
    pop     rbx
    ret

; void amx_prep_slot(uint64 slot, uint64 K, const int8 *xq, const float *xs)
; After quantize_x_q8_0_to_xs (fb_quant): the slot's codes and scales in the
; AMX tile layouts q8b_xt / q8b_sxt.
global amx_prep_slot
amx_prep_slot:
    mov     r10, rcx                    ; xs
    ; q8b_xt: token b's 4-byte groups into the VNNI rows of its 16-token tile
    ; (block k at k * AMX_XT_BLK, tile (b / 16) * 512, row kk * 64, b % 16)
    mov     rcx, rdi
    shr     rcx, 4
    shl     rcx, 9
    mov     rax, rdi
    and     eax, 15
    lea     rcx, [rcx + rax*4]
    lea     r8, [rel q8b_xt]
    add     r8, rcx
    vmovdqa32 zmm5, [rel amx_xt_idx]
    xor     eax, eax
.xlp:
    cmp     rax, rsi
    jae     .xdone
    vmovdqa32 zmm0, [rdx + rax]
    kxnorw  k1, k1, k1
    vpscatterdd [r8 + zmm5]{k1}, zmm0
    add     r8, 2*AMX_XT_BLK
    add     rax, 64
    jmp     .xlp
.xdone:
    ; q8b_sxt[block][b] = xs[block]
    lea     r8, [rel q8b_sxt]
    lea     r8, [r8 + rdi*4]
    vmovdqa32 zmm5, [rel amx_sx_idx]
    mov     r9, rsi
    shr     r9, 5                       ; KB
    xor     eax, eax
.slp:
    mov     rcx, r9
    sub     rcx, rax
    jbe     .pend
    cmp     rcx, 16
    jb      .smask
    mov     ecx, 16
.smask:
    mov     r11d, 1
    shl     r11d, cl
    dec     r11d
    kmovw   k1, r11d
    vmovups zmm0{k1}{z}, [r10 + rax*4]
    vscatterdps [r8 + zmm5]{k1}, zmm0
    add     r8, 16*AMX_SX_BLK
    add     rax, 16
    jmp     .slp
.pend:
    vzeroupper
    ret

; ----------------------------------------------------------------------------
; AMX-INT8 batched path (g_amx != 0: Sapphire Rapids and later)
;
; C = W . X^T per Q8_0 block with tdpbssd (s8 x s8 -> exact int32 block dots):
;   A tile = 16 weight rows x 32 bytes, loaded straight from the model with
;            the row stride (no weight repacking);
;   B tile = 16 tokens x 32 bytes in VNNI order (q8b_xt, written by
;            amx_prep_slot): row kk holds bytes 4kk..4kk+3 of each token.
; Per block a 32-row x 32-token tile takes 4 tdpbssd; the AVX-512 epilogue
; scales the int32 dots by sw * sx and accumulates fp32 in an L1 buffer:
; acc += float(dot) * (sw[row] * sx[token]). Block dots are exact, so the sum
; differs from the VNNI / AVX2 kernels (lane partials) only in fp32 rounding:
; not bit-identical to them. The int32 tiles are double-buffered, so the
; epilogue of block b-1 runs while the tile unit works on block b.
; At the end the [row][token] buffer is transposed 16 x 16 into
; out[token][row]. Rows past the last multiple of 32 (none in Qwen3) go to
; the VNNI kernel; tokens past q8b_n are computed on stale slots and dropped.
;
; Frame (64-byte aligned, 16.5 KB: fits the 32 KB AP stacks):
;   ACC [32 rows][32 tokens] fp32, CS0 / CS1 [32 rows][32 tokens] int32,
;   SWT [2 segments][32 rows][16 blocks] fp32 row scales (fp16 -> fp32 once
;   per 16 blocks).
; ----------------------------------------------------------------------------
%define AF_ACC       0
%define AF_CS        4096
%define AF_SWT       12288
%define AV_W0        16384
%define AV_OUT0      16392
%define AV_K         16400
%define AV_R1        16408
%define AV_RS        16416
%define AV_MAIN      16424
%define AV_TOK0      16432
%define AV_R         16440
%define AV_SP        16448
%define AV_WS        16456
%define AV_R0        16464
%define AF_SIZE      16512

; AMX_EPI rr, set: epilogue of row rr (both 16-token halves); rdi = int32
; tile buffer, r9 = SWT entry of the block, zmm30 / zmm31 = token scales
%macro AMX_EPI 2
  %assign %%a 5*(%2)
  %assign %%b 5*(%2) + 1
  %assign %%s 5*(%2) + 2
  %assign %%t 5*(%2) + 3
    vcvtdq2ps zmm%[%%a], [rdi + (%1)*128]
    vcvtdq2ps zmm%[%%b], [rdi + (%1)*128 + 64]
    vbroadcastss zmm%[%%s], [r9 + (%1)*64]
    vmulps  zmm%[%%t], zmm%[%%s], zmm30
    vmulps  zmm%[%%s], zmm%[%%s], zmm31
    vfmadd213ps zmm%[%%a], zmm%[%%t], [rsp + AF_ACC + (%1)*128]
    vfmadd213ps zmm%[%%b], zmm%[%%s], [rsp + AF_ACC + (%1)*128 + 64]
    vmovaps [rsp + AF_ACC + (%1)*128], zmm%[%%a]
    vmovaps [rsp + AF_ACC + (%1)*128 + 64], zmm%[%%b]
%endmacro

; AMX_TSTORE col, reg, tq, rq: column col of quadrant (rq, tq) -> token
; tq*16 + col of the pair (if < r8 = valid tokens), rows rq*16 .. +15
%macro AMX_TSTORE 4
    cmp     r8, %3*16 + %1
    jbe     %%skip
    imul    rax, r9, %3*16 + %1
    vmovups [rdi + rax + %4*64], zmm%2
%%skip:
%endmacro

; AMX_QUAD rq, tq: transpose ACC rows rq*16..+15, tokens tq*16..+15 (16 x 16
; fp32) and store the token rows to out
%macro AMX_QUAD 2
  %assign %%i 0
  %rep 16
    vmovaps zmm%[%%i], [rsp + AF_ACC + (%1*16 + %%i)*128 + %2*64]
    %assign %%i %%i+1
  %endrep
  %assign %%i 0
  %rep 8
    %assign %%x 2*%%i
    %assign %%y 2*%%i + 1
    %assign %%l 16 + 2*%%i
    %assign %%h 17 + 2*%%i
    vunpcklps zmm%[%%l], zmm%[%%x], zmm%[%%y]
    vunpckhps zmm%[%%h], zmm%[%%x], zmm%[%%y]
    %assign %%i %%i+1
  %endrep
  %assign %%a 0
  %rep 4
    %assign %%t0 16 + 4*%%a
    %assign %%t1 17 + 4*%%a
    %assign %%t2 18 + 4*%%a
    %assign %%t3 19 + 4*%%a
    %assign %%u0 4*%%a
    %assign %%u1 4*%%a + 1
    %assign %%u2 4*%%a + 2
    %assign %%u3 4*%%a + 3
    vunpcklpd zmm%[%%u0], zmm%[%%t0], zmm%[%%t2]
    vunpckhpd zmm%[%%u1], zmm%[%%t0], zmm%[%%t2]
    vunpcklpd zmm%[%%u2], zmm%[%%t1], zmm%[%%t3]
    vunpckhpd zmm%[%%u3], zmm%[%%t1], zmm%[%%t3]
    %assign %%a %%a+1
  %endrep
  ; zmm(4a + c), 128-bit lane L = rows 4a..4a+3 of column 4L + c
  %assign %%c 0
  %rep 4
    %assign %%v0 %%c
    %assign %%v1 4 + %%c
    %assign %%v2 8 + %%c
    %assign %%v3 12 + %%c
    vshuff32x4 zmm16, zmm%[%%v0], zmm%[%%v1], 0x44
    vshuff32x4 zmm17, zmm%[%%v0], zmm%[%%v1], 0xEE
    vshuff32x4 zmm18, zmm%[%%v2], zmm%[%%v3], 0x44
    vshuff32x4 zmm19, zmm%[%%v2], zmm%[%%v3], 0xEE
    vshuff32x4 zmm20, zmm16, zmm18, 0x88
    vshuff32x4 zmm21, zmm16, zmm18, 0xDD
    vshuff32x4 zmm22, zmm17, zmm19, 0x88
    vshuff32x4 zmm23, zmm17, zmm19, 0xDD
    AMX_TSTORE %%c,      20, %2, %1
    AMX_TSTORE %%c + 4,  21, %2, %1
    AMX_TSTORE %%c + 8,  22, %2, %1
    AMX_TSTORE %%c + 12, 23, %2, %1
    %assign %%c %%c+1
  %endrep
%endmacro

; void matmul_q8_0_amx_range(const void *W, (unused), float *out,
;                            uint64 K, uint64 r0, uint64 r1)
; Same contract as q8r_vnni_range (fp16 scales, K % 128 == 0).
; Loop order: 32-token pairs outside, 32-row pairs inside (the chunk's rows
; stay in L2, a pair's q8b_xt in L1 / L2), K blocks innermost.
global matmul_q8_0_amx_range
matmul_q8_0_amx_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, AF_SIZE
    and     rsp, -64
    mov     [rsp + AV_SP], rax
    mov     [rsp + AV_W0], rdi
    mov     [rsp + AV_OUT0], rdx
    mov     [rsp + AV_K], rcx
    mov     [rsp + AV_R0], r8
    mov     [rsp + AV_R1], r9
    mov     rax, rcx
    shr     rax, 4
    add     rax, rcx
    mov     [rsp + AV_RS], rax          ; row stride (fp16 scales)
    mov     rax, r9
    sub     rax, r8
    and     rax, -32
    add     rax, r8
    mov     [rsp + AV_MAIN], rax        ; end of the 32-row groups
    cmp     rax, r8
    je      .tail
    ldtilecfg [rel amx_cfg]
    mov     qword [rsp + AV_TOK0], 0
.tp:
    mov     rax, [rsp + AV_TOK0]
    cmp     rax, [rel q8b_n]
    jae     .tdone
    mov     rax, [rsp + AV_R0]
    mov     [rsp + AV_R], rax
.rp:
    mov     rax, [rsp + AV_R]
    cmp     rax, [rsp + AV_MAIN]
    jae     .rpdone
    vpxord  zmm0, zmm0, zmm0
  %assign amx_i 0
  %rep 64
    vmovaps [rsp + AF_ACC + amx_i*64], zmm0
    %assign amx_i amx_i+1
  %endrep
    mov     r13, [rsp + AV_RS]
    mov     rsi, rax
    imul    rsi, r13
    add     rsi, [rsp + AV_W0]          ; A0: rows r .. r+15
    mov     rax, r13
    shl     rax, 4
    lea     r12, [rsi + rax]            ; A1: rows r+16 .. r+31
    mov     rax, rsi
    add     rax, [rsp + AV_K]
    mov     [rsp + AV_WS], rax          ; row r's fp16 scales
    mov     rax, [rsp + AV_TOK0]
    mov     rcx, rax
    shl     rcx, 5                      ; (tok0 / 16) * 512
    lea     r14, [rel q8b_xt]
    add     r14, rcx                    ; B0 / B1 of block 0
    lea     r15, [rel q8b_sxt]
    lea     r15, [r15 + rax*4]          ; token scales of block 0
    mov     rbp, [rsp + AV_K]
    shr     rbp, 5                      ; KB
    mov     r10d, 128                   ; int32 tile buffer row stride
    mov     r11d, 64                    ; B tile row stride
    xor     ebx, ebx
.kl:
    cmp     rbx, rbp
    jae     .epi                        ; b == KB: last epilogue only
    test    ebx, 15
    jnz     .tiles
    ; new 16-block segment: fp16 row scales -> SWT[(b / 16) & 1]
    mov     rax, rbp
    sub     rax, rbx
    mov     ecx, 16
    cmp     rax, rcx
    cmova   rax, rcx
    mov     ecx, eax
    mov     eax, 1
    shl     eax, cl
    dec     eax
    kmovw   k1, eax
    mov     rax, [rsp + AV_WS]
    lea     rax, [rax + rbx*2]
    mov     ecx, ebx
    shr     ecx, 4
    and     ecx, 1
    shl     ecx, 11
    lea     rcx, [rsp + AF_SWT + rcx]
  %assign amx_i 0
  %rep 32
    vcvtph2ps zmm0{k1}{z}, [rax]
    vmovaps [rcx + amx_i*64], zmm0
    add     rax, r13
    %assign amx_i amx_i+1
  %endrep
.tiles:
    tilezero tmm4
    tilezero tmm5
    tilezero tmm6
    tilezero tmm7
    tileloadd tmm0, [rsi + r13]
    tileloadd tmm2, [r14 + r11]
    tileloadd tmm3, [r14 + r11 + 512]
    tdpbssd tmm4, tmm0, tmm2
    tileloadd tmm1, [r12 + r13]
    tdpbssd tmm5, tmm0, tmm3
    tdpbssd tmm6, tmm1, tmm2
    tdpbssd tmm7, tmm1, tmm3
    mov     eax, ebx
    and     eax, 1
    shl     eax, 12
    lea     rax, [rsp + AF_CS + rax]
    tilestored [rax + r10], tmm4
    tilestored [rax + r10 + 64], tmm5
    tilestored [rax + r10 + 2048], tmm6
    tilestored [rax + r10 + 2112], tmm7
    test    rbx, rbx
    jz      .adv
.epi:
    ; epilogue of block b - 1
    lea     eax, [rbx - 1]
    mov     ecx, eax
    and     ecx, 1
    shl     ecx, 12
    lea     rdi, [rsp + AF_CS + rcx]
    mov     ecx, eax
    shr     ecx, 4
    and     ecx, 1
    shl     ecx, 11
    and     eax, 15
    lea     ecx, [rcx + rax*4]
    lea     r9, [rsp + AF_SWT + rcx]
    vmovaps zmm30, [r15]
    vmovaps zmm31, [r15 + 64]
  %assign amx_i 0
  %rep 32
    AMX_EPI amx_i, amx_i % 6
    %assign amx_i amx_i+1
  %endrep
    add     r15, AMX_SX_BLK
    cmp     rbx, rbp
    jae     .kdone
.adv:
    inc     rbx
    add     rsi, 32
    add     r12, 32
    add     r14, AMX_XT_BLK
    jmp     .kl
.kdone:
    mov     r9, [rel q8b_out_stride]
    mov     rdi, [rsp + AV_R]
    shl     rdi, 2
    add     rdi, [rsp + AV_OUT0]
    mov     rax, [rsp + AV_TOK0]
    imul    rax, r9
    add     rdi, rax                    ; &out[tok0][r]
    mov     r8, [rel q8b_n]
    sub     r8, [rsp + AV_TOK0]         ; valid tokens of the pair (>= 1)
    AMX_QUAD 0, 0
    AMX_QUAD 1, 0
    cmp     r8, 16
    jbe     .qdone
    AMX_QUAD 0, 1
    AMX_QUAD 1, 1
.qdone:
    add     qword [rsp + AV_R], 32
    jmp     .rp
.rpdone:
    add     qword [rsp + AV_TOK0], 32
    jmp     .tp
.tdone:
    tilerelease
.tail:
    mov     rdi, [rsp + AV_W0]
    mov     rdx, [rsp + AV_OUT0]
    mov     rcx, [rsp + AV_K]
    mov     r8, [rsp + AV_MAIN]
    mov     r9, [rsp + AV_R1]
    mov     rsp, [rsp + AV_SP]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    cmp     r8, r9
    jb      q8r_vnni_range              ; rows past the last 32-row group
    vzeroupper
    ret

section .rodata
align 64
; tile config: palette 1; tmm0-1 A (16 rows x 32 B), tmm2-3 B (8 rows x
; 64 B), tmm4-7 C (16 rows x 64 B)
amx_cfg:      db 1, 0
              times 14 db 0
              dw 32, 32, 64, 64, 64, 64, 64, 64
              times 16 db 0
              db 16, 16, 8, 8, 16, 16, 16, 16
              times 8 db 0
amx_xt_idx:   dd 0, 64, 128, 192, 256, 320, 384, 448
              dd AMX_XT_BLK, AMX_XT_BLK + 64, AMX_XT_BLK + 128, AMX_XT_BLK + 192
              dd AMX_XT_BLK + 256, AMX_XT_BLK + 320, AMX_XT_BLK + 384, AMX_XT_BLK + 448
amx_sx_idx:
  %assign amx_i 0
  %rep 16
              dd amx_i * AMX_SX_BLK
    %assign amx_i amx_i+1
  %endrep
%endif

section .bss
global g_amx, g_amx_off
g_amx:         resd 1                   ; AMX-INT8 usable and enabled
g_amx_off:     resd 1                   ; request VNNI instead of AMX
%if HAVE_AMX
alignb 4096
q8b_xt:       resb (PREFILL_MAX_K / 32) * AMX_XT_BLK  ; [block][tile][kk][16][4]
alignb 64
q8b_sxt:      resb (PREFILL_MAX_K / 32) * AMX_SX_BLK  ; [block][token] fp32
%endif

section .note.GNU-stack noalloc noexec nowrite progbits
