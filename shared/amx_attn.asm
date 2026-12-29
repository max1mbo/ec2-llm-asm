; AMX-BF16 batched causal attention and its thread-pool dispatch.
bits 64
default rel
%include "amx.inc"
%include "constants.inc"

%if HAVE_AMX
%define ATTA_Q              32
%define ATTA_SCR            73728       ; per-thread scratch bytes (72 KB)
%if KV_BLOCK_TOKENS != 32
%error "AMX-BF16 attention requires 32-token KV blocks"
%endif
; parameter block (rdi)
%define ATTA_P_Q            0           ; q of token b0, head 2j (fp32)
%define ATTA_P_QS           8           ; bytes between tokens' q
%define ATTA_P_OUT          16          ; out of token b0, head 2j (fp32)
%define ATTA_P_OS           24          ; bytes between tokens' out
%define ATTA_P_K            32          ; byte offset of the head's K within a KV block
%define ATTA_P_V            40          ; byte offset of its V within the same block
%define ATTA_P_NQ           48          ; tokens (1 .. ATTA_Q)
%define ATTA_P_POS          56          ; position of token b0 (keys 0 .. pos + b)
%define ATTA_P_SCALE        64          ; f32 1 / sqrt(head_dim)
%define ATTA_P_SCR          72          ; this thread's scratch
%define ATTA_P_KV_TABLE     80          ; logical -> physical KV block pointers
%define ATTA_P_SIZE         96          ; round up to preserve stack alignment

extern g_amx

section .text

; Called after INT8 detection (including Linux tile-data permission).
; Clear the pointer on every call so /amx and /vnni can turn attention off.
global amx_attn_detect
amx_attn_detect:
    xor     r8d, r8d
    cmp     dword [rel g_amx], 0
    je      .done
    cmp     dword [rel g_atta_off], 0
    jne     .done
    push    rbx
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    cmp     eax, 1                      ; leaf 7 subleaf 1 must exist
    jb      .no_bf16
    bt      edx, 22                     ; AMX-BF16
    jnc     .no_bf16
    and     ebx, (1 << 17) | (1 << 30)  ; AVX512DQ | AVX512BW
    cmp     ebx, (1 << 17) | (1 << 30)
    jne     .no_bf16
    mov     eax, 7
    mov     ecx, 1
    cpuid
    bt      eax, 5                      ; AVX512-BF16
    jnc     .no_bf16
    lea     r8, [rel attn_amx_group]
.no_bf16:
    pop     rbx
.done:
    mov     [rel g_attn_amx_fn], r8
    ret

; ----------------------------------------------------------------------------
; AMX-BF16 batched attention (g_amx && AMX-BF16 && AVX512-BF16)
;
; void attn_amx_group(const atta_params *p)   (ATTA_P_* above)
; Causal attention of query heads 2j, 2j + 1 (one KV head) for nq <= ATTA_Q
; batch tokens: flash attention (online softmax), a key block of 32 at a time.
; A tile is 16 query rows (2 heads x 8 tokens, lane i: head i >> 3, token
; i & 7); a job has up to 4 tiles, which share each key block's bf16 copy:
;   S^T = K . Q^T   tdpbf16ps, A = K block rows (bf16, row-major, no
;                   transpose), B = Q^T (VNNI pairs, built once per job, q
;                   pre-scaled by scale * log2e): C = 32 keys x 16 queries,
;                   so the softmax is vertical (lane = query), masks by
;                   position compares, exp2
;   O += P . V      tdpbf16ps, A = P (bf16, transposed in registers), B = V
;                   block in VNNI pairs of keys; O in fp32 (scratch), rescaled
;                   only in lanes whose running max grew
; The KV cache stays fp32 (decode is unchanged); K / V blocks are converted
; per job. Not bit-identical to attn_pair_block (bf16 Q / K / P / V, fp32
; accumulation). head_dim must be 128.
; ----------------------------------------------------------------------------
%define AS_QT       0                   ; 4 tiles x 4 chunks x 1 KB (Q^T, VNNI)
%define AS_O        16384               ; 4 tiles x 16 x 128 fp32
%define AS_KB       49152               ; 32 keys x 128 bf16
%define AS_VB       57344               ; 16 key pairs x 128 x 2 bf16
%define AS_ST       65536               ; 32 keys x 16 fp32 (S^T)
%define AS_PT       67584               ; 16 key pairs x 16 queries (dwords)
%define AS_PA       68608               ; 16 queries x 32 keys bf16 (A of P . V)
%define AS_M        69632               ; 4 x 16 fp32 running max (log2 units)
%define AS_L        69888               ; 4 x 16 fp32 running sum
%define AS_POS      70144               ; 4 x 16 int32 query positions
%define AS_ALPHA    70400               ; 16 fp32
%define AS_T        70464               ; tiles
%define AS_KMAX     70472               ; keys of the job: pos + nq
%define AS_BLK      70480               ; key block start
%define AS_TMIN     70488               ; position of the tile's token 0
%if AS_TMIN + 8 > ATTA_SCR
%error "attn_amx_group scratch overflow"
%endif

; EXP2 x, n, t: x = 2^x (x <= 0; clamped at -126), clobbers n, t
%macro ATTA_EXP2 3
    vmaxps  %1, %1, [rel atta_m126]{1to16}
    vrndscaleps %2, %1, 0               ; n = round(x)
    vsubps  %1, %1, %2                  ; f in [-0.5, 0.5]
    vbroadcastss %3, [rel atta_c5]
    vfmadd213ps %3, %1, [rel atta_c4]{1to16}
    vfmadd213ps %3, %1, [rel atta_c3]{1to16}
    vfmadd213ps %3, %1, [rel atta_c2]{1to16}
    vfmadd213ps %3, %1, [rel atta_c1]{1to16}
    vfmadd213ps %3, %1, [rel atta_one]{1to16}
    vscalefps %1, %3, %2                ; 2^f * 2^n
%endmacro

; ATTA_TR16 dst: transpose the 16 x 16 dwords in zmm0..15 (rows) and store
; row r of the transpose at [dst + r*64]. Clobbers zmm0..31.
%macro ATTA_TR16 1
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
    vmovaps [%1 + (%%c)*64], zmm20
    vmovaps [%1 + (%%c + 4)*64], zmm21
    vmovaps [%1 + (%%c + 8)*64], zmm22
    vmovaps [%1 + (%%c + 12)*64], zmm23
    %assign %%c %%c+1
  %endrep
%endmacro

global attn_amx_group
attn_amx_group:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi                    ; params
    mov     rbp, [rbx + ATTA_P_SCR]     ; scratch (64-byte aligned)
    ldtilecfg [rel atta_cfg]
    mov     rax, [rbx + ATTA_P_NQ]
    add     rax, 7
    shr     rax, 3
    mov     [rbp + AS_T], rax
    mov     rax, [rbx + ATTA_P_POS]
    add     rax, [rbx + ATTA_P_NQ]
    mov     [rbp + AS_KMAX], rax
    vbroadcastss zmm31, [rbx + ATTA_P_SCALE]
    vmulps  zmm31, zmm31, [rel atta_log2e]{1to16}
    vmovdqa32 zmm30, [rel atta_idx64]
    vmovdqu16 zmm29, [rel atta_il]

    ; ---- per tile: positions, max, sum, O = 0, Q^T
    xor     r12d, r12d                  ; t
.init_t:
    cmp     r12, [rbp + AS_T]
    jae     .init_done
    mov     rcx, r12
    shl     rcx, 6
    mov     rax, r12
    shl     rax, 3
    add     rax, [rbx + ATTA_P_POS]
    vpbroadcastd zmm0, eax
    vpaddd  zmm0, zmm0, [rel atta_lane_tok]
    vmovdqa32 [rbp + AS_POS + rcx], zmm0
    vbroadcastss zmm1, [rel atta_negbig]
    vmovaps [rbp + AS_M + rcx], zmm1
    vpxord  zmm2, zmm2, zmm2
    vmovaps [rbp + AS_L + rcx], zmm2
    mov     rdi, r12
    shl     rdi, 13
    lea     rdi, [rbp + AS_O + rdi]
    mov     ecx, 128
.zo:
    vmovaps [rdi], zmm2
    add     rdi, 64
    dec     ecx
    jnz     .zo
    xor     r13d, r13d                  ; lane
.qlane:
    mov     rdi, r12
    shl     rdi, 12
    lea     rdi, [rbp + AS_QT + rdi]
    lea     rdi, [rdi + r13*4]          ; column of this lane in Q^T
    mov     eax, r13d
    and     eax, 7
    mov     rcx, r12
    shl     rcx, 3
    add     rax, rcx                    ; token
    cmp     rax, [rbx + ATTA_P_NQ]
    jae     .qzero
    imul    rax, [rbx + ATTA_P_QS]
    add     rax, [rbx + ATTA_P_Q]
    mov     ecx, r13d
    shr     ecx, 3
    shl     ecx, 9                      ; head * 512
    add     rax, rcx
  %assign atta_c 0
  %rep 4
    vmulps  zmm0, zmm31, [rax + atta_c*128]
    vmulps  zmm1, zmm31, [rax + atta_c*128 + 64]
    vcvtne2ps2bf16 zmm2, zmm1, zmm0     ; dims c*32 .. +31 as 16 bf16 pairs
    kxnorw  k1, k1, k1
    vpscatterdd [rdi + zmm30 + atta_c*1024]{k1}, zmm2
    %assign atta_c atta_c+1
  %endrep
    jmp     .qnext
.qzero:
    vpxord  zmm2, zmm2, zmm2
  %assign atta_c 0
  %rep 4
    kxnorw  k1, k1, k1
    vpscatterdd [rdi + zmm30 + atta_c*1024]{k1}, zmm2
    %assign atta_c atta_c+1
  %endrep
.qnext:
    inc     r13d
    cmp     r13d, 16
    jb      .qlane
    inc     r12
    jmp     .init_t
.init_done:

    ; ---- key blocks
    mov     qword [rbp + AS_BLK], 0
.blk:
    mov     r14, [rbp + AS_BLK]
    cmp     r14, [rbp + AS_KMAX]
    jae     .blk_done
    mov     r15, [rbp + AS_KMAX]
    sub     r15, r14
    cmp     r15, 32
    jbe     .nk_ok
    mov     r15d, 32                    ; r15 = keys in this block
.nk_ok:
    ; K block -> bf16 rows (keys past the job's last one: zero)
    mov     rax, r14
    shr     rax, KV_BLOCK_SHIFT
    mov     r10, [rbx + ATTA_P_KV_TABLE]
    mov     r10, [r10 + rax*8]
    mov     rsi, r10
    add     rsi, [rbx + ATTA_P_K]
    lea     rdi, [rbp + AS_KB]
    xor     ecx, ecx
.kc:
    cmp     rcx, r15
    jae     .kz
  %assign atta_c 0
  %rep 4
    vmovups zmm0, [rsi + atta_c*128]
    vmovups zmm1, [rsi + atta_c*128 + 64]
    vcvtne2ps2bf16 zmm2, zmm1, zmm0
    vmovaps [rdi + atta_c*64], zmm2
    %assign atta_c atta_c+1
  %endrep
    jmp     .kn
.kz:
    vpxord  zmm2, zmm2, zmm2
    vmovaps [rdi], zmm2
    vmovaps [rdi + 64], zmm2
    vmovaps [rdi + 128], zmm2
    vmovaps [rdi + 192], zmm2
.kn:
    add     rsi, 512
    add     rdi, 256
    inc     ecx
    cmp     ecx, 32
    jb      .kc
    ; V block -> pairs of keys interleaved per dim (B of P . V)
    mov     rsi, r10
    add     rsi, [rbx + ATTA_P_V]
    lea     rdi, [rbp + AS_VB]
    xor     ecx, ecx                    ; key 2p
.vc:
    cmp     rcx, r15
    sbb     eax, eax
    kmovw   k2, eax                     ; key 2p present
    lea     rdx, [rcx + 1]
    cmp     rdx, r15
    sbb     eax, eax
    kmovw   k3, eax                     ; key 2p + 1 present
  %assign atta_c 0
  %rep 8
    vmovups zmm0{k2}{z}, [rsi + atta_c*64]
    vmovups zmm1{k3}{z}, [rsi + 512 + atta_c*64]
    vcvtne2ps2bf16 zmm2, zmm1, zmm0     ; 16 bf16 of key 2p | 16 of key 2p + 1
    vpermw  zmm2, zmm29, zmm2           ; interleave: (v[2p][d], v[2p + 1][d])
    vmovaps [rdi + atta_c*64], zmm2
    %assign atta_c atta_c+1
  %endrep
    add     rsi, 1024
    add     rdi, 512
    add     ecx, 2
    cmp     ecx, 32
    jb      .vc

    xor     r12d, r12d                  ; t
.tile:
    cmp     r12, [rbp + AS_T]
    jae     .tiles_done
    mov     rax, r12
    shl     rax, 3
    add     rax, [rbx + ATTA_P_POS]
    mov     [rbp + AS_TMIN], rax
    add     rax, 7
    cmp     r14, rax
    ja      .tile_next                  ; block after all of the tile's keys

    ; S^T = K . Q^T (32 keys x 16 queries)
    mov     rax, r12
    shl     rax, 12
    lea     rsi, [rbp + AS_QT + rax]
    lea     rdi, [rbp + AS_KB]
    mov     r8d, 64
    mov     r9d, 256
    tilezero tmm4
    tilezero tmm5
  ; (displacements precomputed: NASM swaps base and index of a tile
  ; address whose displacement has several terms)
  %assign atta_c 0
  %rep 4
    %assign atta_d0 atta_c*1024
    %assign atta_d1 atta_c*64
    %assign atta_d2 4096 + atta_c*64
    tileloadd tmm0, [rsi + r8*1 + atta_d0]
    tileloadd tmm1, [rdi + r9*1 + atta_d1]
    tileloadd tmm2, [rdi + r9*1 + atta_d2]
    tdpbf16ps tmm4, tmm1, tmm0
    tdpbf16ps tmm5, tmm2, tmm0
    %assign atta_c atta_c+1
  %endrep
    lea     rdi, [rbp + AS_ST]
    tilestored [rdi + r8*1], tmm4
    tilestored [rdi + r8*1 + 1024], tmm5

    ; online softmax over the block (lane = query)
    mov     r13, r12
    shl     r13, 6
    vmovdqa32 zmm28, [rbp + AS_POS + r13]
    vmovaps zmm27, [rbp + AS_M + r13]   ; m_old
    vmovaps zmm26, zmm27                ; m_new
    lea     rsi, [rbp + AS_ST]
    lea     rax, [r14 + 31]
    cmp     rax, [rbp + AS_TMIN]
    jbe     .nomask
    vpbroadcastd zmm25, r14d            ; key index
    mov     eax, 1
    vpbroadcastd zmm24, eax
    vbroadcastss zmm23, [rel atta_neginf]
  %assign atta_c 0
  %rep 32
    vmovaps zmm0, [rsi + atta_c*64]
    vpcmpgtd k1, zmm25, zmm28           ; key > position: masked
    vmovaps zmm0{k1}, zmm23
    vmovaps [rsi + atta_c*64], zmm0
    vmaxps  zmm26, zmm26, zmm0
    vpaddd  zmm25, zmm25, zmm24
    %assign atta_c atta_c+1
  %endrep
    jmp     .max_done
.nomask:
  %assign atta_c 0
  %rep 32
    vmaxps  zmm26, zmm26, [rsi + atta_c*64]
    %assign atta_c atta_c+1
  %endrep
.max_done:
    vcmpps  k5, zmm26, zmm27, 0x1E      ; GT_OQ: running max grew
    vsubps  zmm22, zmm27, zmm26
    ATTA_EXP2 zmm22, zmm16, zmm17       ; alpha = 2^(m_old - m_new)
    vmovaps [rbp + AS_M + r13], zmm26
    vpxord  zmm21, zmm21, zmm21         ; row sums
    lea     rdi, [rbp + AS_PT]
  %assign atta_c 0
  %rep 16
    vsubps  zmm0, zmm26, [rsi + (2*atta_c)*64]
    vsubps  zmm1, zmm26, [rsi + (2*atta_c + 1)*64]
    vxorps  zmm0, zmm0, [rel atta_signbit]{1to16}   ; s - m_new
    vxorps  zmm1, zmm1, [rel atta_signbit]{1to16}
    ATTA_EXP2 zmm0, zmm16, zmm17
    ATTA_EXP2 zmm1, zmm18, zmm19
    vaddps  zmm21, zmm21, zmm0
    vaddps  zmm21, zmm21, zmm1
    vcvtne2ps2bf16 zmm2, zmm1, zmm0
    vpermw  zmm2, zmm29, zmm2           ; dword q = (p[q][2c], p[q][2c + 1])
    vmovaps [rdi + atta_c*64], zmm2
    %assign atta_c atta_c+1
  %endrep
    vmulps  zmm0, zmm22, [rbp + AS_L + r13]
    vaddps  zmm0, zmm0, zmm21
    vmovaps [rbp + AS_L + r13], zmm0    ; l = l * alpha + sum

    ; O *= alpha in the lanes whose max grew
    mov     rdi, r12
    shl     rdi, 13
    lea     rdi, [rbp + AS_O + rdi]
    kmovw   eax, k5
    test    eax, eax
    jz      .scaled
    vmovaps [rbp + AS_ALPHA], zmm22
.rs:
    tzcnt   edx, eax
    vbroadcastss zmm0, [rbp + AS_ALPHA + rdx*4]
    shl     edx, 9
  %assign atta_c 0
  %rep 8
    vmulps  zmm1, zmm0, [rdi + rdx + atta_c*64]
    vmovaps [rdi + rdx + atta_c*64], zmm1
    %assign atta_c atta_c+1
  %endrep
    blsr    eax, eax
    jnz     .rs
.scaled:

    ; P (16 queries x 32 keys bf16) = transpose of the key-pair rows
    lea     rsi, [rbp + AS_PT]
  %assign atta_c 0
  %rep 16
    vmovaps zmm%[atta_c], [rsi + atta_c*64]
    %assign atta_c atta_c+1
  %endrep
    lea     rsi, [rbp + AS_PA]
    ATTA_TR16 rsi
    vmovdqu16 zmm29, [rel atta_il]      ; (clobbered by the transpose)

    ; O += P . V (two halves of 64 dims, 4 C tiles each)
    lea     rsi, [rbp + AS_VB]
    lea     rdx, [rbp + AS_PA]
    mov     r8d, 512
    mov     r9d, 64
    tileloadd tmm0, [rdx + r9*1]
  %assign atta_h 0
  %rep 2
    %assign atta_d0 atta_h*256
    %assign atta_d1 atta_h*256 + 64
    %assign atta_d2 atta_h*256 + 128
    %assign atta_d3 atta_h*256 + 192
    tileloadd tmm4, [rdi + r8*1 + atta_d0]
    tileloadd tmm5, [rdi + r8*1 + atta_d1]
    tileloadd tmm6, [rdi + r8*1 + atta_d2]
    tileloadd tmm7, [rdi + r8*1 + atta_d3]
    tileloadd tmm1, [rsi + r8*1 + atta_d0]
    tdpbf16ps tmm4, tmm0, tmm1
    tileloadd tmm2, [rsi + r8*1 + atta_d1]
    tdpbf16ps tmm5, tmm0, tmm2
    tileloadd tmm3, [rsi + r8*1 + atta_d2]
    tdpbf16ps tmm6, tmm0, tmm3
    tileloadd tmm1, [rsi + r8*1 + atta_d3]
    tdpbf16ps tmm7, tmm0, tmm1
    tilestored [rdi + r8*1 + atta_d0], tmm4
    tilestored [rdi + r8*1 + atta_d1], tmm5
    tilestored [rdi + r8*1 + atta_d2], tmm6
    tilestored [rdi + r8*1 + atta_d3], tmm7
    %assign atta_h atta_h+1
  %endrep
.tile_next:
    inc     r12
    jmp     .tile

.tiles_done:
    add     qword [rbp + AS_BLK], 32
    jmp     .blk

.blk_done:
    ; out = O / l for the lanes of real tokens
    xor     r12d, r12d
.fin_t:
    cmp     r12, [rbp + AS_T]
    jae     .fin_done
    xor     r13d, r13d
.fin_l:
    mov     eax, r13d
    and     eax, 7
    mov     rcx, r12
    shl     rcx, 3
    add     rax, rcx                    ; token
    cmp     rax, [rbx + ATTA_P_NQ]
    jae     .fin_next
    imul    rax, [rbx + ATTA_P_OS]
    add     rax, [rbx + ATTA_P_OUT]
    mov     ecx, r13d
    shr     ecx, 3
    shl     ecx, 9
    add     rax, rcx                    ; out row of (token, head)
    mov     rcx, r12
    shl     rcx, 6
    lea     rcx, [rbp + AS_L + rcx]
    vbroadcastss zmm0, [rcx + r13*4]
    vbroadcastss zmm2, [rel atta_one]
    vdivps  zmm0, zmm2, zmm0            ; 1 / l (exact)
    mov     rdx, r12
    shl     rdx, 13
    lea     rdx, [rbp + AS_O + rdx]
    mov     ecx, r13d
    shl     ecx, 9
    add     rdx, rcx
  %assign atta_c 0
  %rep 8
    vmulps  zmm1, zmm0, [rdx + atta_c*64]
    vmovups [rax + atta_c*64], zmm1
    %assign atta_c atta_c+1
  %endrep
.fin_next:
    inc     r13d
    cmp     r13d, 16
    jb      .fin_l
    inc     r12
    jmp     .fin_t
.fin_done:
    tilerelease
    vzeroupper
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
align 64
; attn_amx_group: every tile 16 rows x 64 bytes
atta_cfg:     db 1, 0
              times 14 db 0
              times 8 dw 64
              times 16 db 0
              times 8 db 16
              times 8 db 0
atta_idx64:
  %assign amx_i 0
  %rep 16
              dd amx_i * 64
    %assign amx_i amx_i+1
  %endrep
atta_il:
  %assign amx_i 0
  %rep 16
              dw amx_i, amx_i + 16
    %assign amx_i amx_i+1
  %endrep
atta_lane_tok: dd 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7
atta_log2e:   dd 1.4426950408889634
atta_negbig:  dd -1.0e30
atta_neginf:  dd 0xFF800000
atta_signbit: dd 0x80000000
atta_m126:    dd -126.0
atta_one:     dd 1.0
atta_c1:      dd 0.69314718056
atta_c2:      dd 0.24022650696
atta_c3:      dd 0.05550410866
atta_c4:      dd 0.00961812911
atta_c5:      dd 0.00133335581

section .text.amx_attn_dispatch progbits alloc exec nowrite align=16

extern g_ctx
extern tp_run, tp_n_threads
extern sys_mmap_anon, sys_munmap

; int amx_attn_try(n_pairs, n_tokens, pos0, kv_offset, packed_scale_ratio)
; Returns 1 if it dispatched attention, 0 to use the existing attention path.
; Job metadata stays valid until the synchronous tp_run joins the workers.
global amx_attn_try
amx_attn_try:
    xor     eax, eax
    cmp     qword [rel g_attn_amx_fn], 0
    je      .ret
    cmp     qword [rel g_ctx + CTX_HEAD_DIM], 128
    jne     .ret
    mov     [rel atta_n], rsi
    mov     [rel atta_pos0], rdx
    mov     [rel atta_kv], rcx
    mov     [rel atta_packed], r8
    push    rdi                         ; number of head pairs; align stack
    call    atta_scr
    pop     rsi
    test    rax, rax
    jz      .ret
    mov     rax, [rel atta_n]
    add     rax, ATTA_Q - 1
    shr     rax, 5                      ; groups = ceil(n_tokens / ATTA_Q)
    mov     [rel atta_groups], rax
    imul    rsi, rax
    lea     rdi, [rel fb_attn_amx]
    sub     rsp, 8
    call    tp_run
    add     rsp, 8
    mov     eax, 1
.ret:
    ret

; Lazy per-context scratch. Failed allocation leaves the context untouched,
; so a later call can retry. Use the same pool size as the worker dispatch.
atta_scr:
    mov     rdi, [rel tp_n_threads]
    test    rdi, rdi
    jz      .none
    imul    rdi, rdi, ATTA_SCR
    mov     rax, [rel g_ctx + CTX_BB_SCR_AMX]
    cmp     [rel g_ctx + CTX_BB_SCR_AMX_SIZE], rdi
    jae     .ret
    push    rbx
    mov     rbx, rdi
    call    sys_mmap_anon
    test    rax, rax
    js      .fail
    mov     rdi, [rel g_ctx + CTX_BB_SCR_AMX]
    mov     rsi, [rel g_ctx + CTX_BB_SCR_AMX_SIZE]
    mov     [rel g_ctx + CTX_BB_SCR_AMX], rax
    mov     [rel g_ctx + CTX_BB_SCR_AMX_SIZE], rbx
    mov     rbx, rax
    test    rdi, rdi
    jz      .saved
    call    sys_munmap
.saved:
    mov     rax, rbx
    pop     rbx
.ret:
    ret
.fail:
    pop     rbx
.none:
    xor     eax, eax
    ret

; void amx_attn_free(void): release the active context's scratch, if any.
global amx_attn_free
amx_attn_free:
    mov     rdi, [rel g_ctx + CTX_BB_SCR_AMX]
    test    rdi, rdi
    jz      .ret
    mov     rsi, [rel g_ctx + CTX_BB_SCR_AMX_SIZE]
    mov     qword [rel g_ctx + CTX_BB_SCR_AMX], 0
    mov     qword [rel g_ctx + CTX_BB_SCR_AMX_SIZE], 0
    jmp     sys_munmap
.ret:
    ret

; fb_attn_amx(i0, i1, tid): items u = j * groups + g -> attn_amx_group for
; head pair j and tokens g * ATTA_Q .. min(B, g * ATTA_Q + ATTA_Q) - 1
fb_attn_amx:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, ATTA_P_SIZE
    lea     rbx, [rel g_ctx]
    mov     r12, rdi
    mov     r13, rsi
    imul    rax, rdx, ATTA_SCR
    add     rax, [rbx + CTX_BB_SCR_AMX]
    mov     [rsp + ATTA_P_SCR], rax
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     [rsp + ATTA_P_KV_TABLE], rax
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    mov     [rsp + ATTA_P_QS], rax
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    mov     [rsp + ATTA_P_OS], rax
    mov     eax, [rel atta_packed]        ; att_scale bits
    mov     [rsp + ATTA_P_SCALE], rax
.lp:
    cmp     r12, r13
    jae     .done
    mov     rax, r12
    xor     edx, edx
    div     qword [rel atta_groups]
    mov     r14, rax                    ; j
    mov     r15, rdx
    shl     r15, 5                      ; b0 = g * ATTA_Q
    mov     rax, [rel atta_n]
    sub     rax, r15
    mov     ecx, ATTA_Q
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rsp + ATTA_P_NQ], rax
    mov     rax, [rel atta_pos0]
    add     rax, r15
    mov     [rsp + ATTA_P_POS], rax
    mov     rcx, r14
    shl     rcx, 10                     ; head 2j * 512 bytes
    mov     rax, r15
    imul    rax, [rsp + ATTA_P_QS]
    add     rax, [rbx + CTX_BB_QKV]
    add     rax, rcx
    mov     [rsp + ATTA_P_Q], rax
    mov     rax, r15
    imul    rax, [rsp + ATTA_P_OS]
    add     rax, [rbx + CTX_BB_ATT]
    add     rax, rcx
    mov     [rsp + ATTA_P_OUT], rax
    mov     rax, r14
    add     rax, rax                    ; h = 2j
    mov     rcx, [rel atta_packed]
    shr     rcx, 32                     ; gqa_ratio
    xor     edx, edx
    div     rcx                         ; kv_h
    imul    rax, [rbx + CTX_KV_HEAD_BYTES]
    add     rax, [rel atta_kv]
    mov     [rsp + ATTA_P_K], rax
    add     rax, [rbx + CTX_KV_V_OFF]
    mov     [rsp + ATTA_P_V], rax
    mov     rdi, rsp
    call    [rel g_attn_amx_fn]
    inc     r12
    jmp     .lp
.done:
    add     rsp, ATTA_P_SIZE
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .bss
alignb 8
global g_attn_amx_fn
g_attn_amx_fn: resq 1                   ; attn_amx_group if enabled, else 0
atta_n:       resq 1
atta_pos0:    resq 1
atta_kv:      resq 1
atta_packed:  resq 1
atta_groups:  resq 1
%endif

section .bss
global g_atta_off
g_atta_off:    resd 1                   ; request existing attention kernels

section .note.GNU-stack noalloc noexec nowrite progbits
