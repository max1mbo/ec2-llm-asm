; ============================================================================
; matmul.asm — High-throughput AVX2 + FMA + F16C Q8_0 matmul kernels (zero libc)
;
; Weight layout (per-row split Q8_0, block size = 32, int8 in [-127, 127]):
;   v2 (FP16 scales, HDR_FLAG_FP16_SCALES):
;     row_stride = K + (K / 32) * 2 = K + (K >> 4) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 IEEE-754 fp16 block scales
;   v1 (FP32 scales, legacy):
;     row_stride = K + (K / 32) * 4 = K + (K >> 3) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 fp32 block scales
;
; Compile-time modes:
;   FAST_Q8=1 (default): Q8_0 x Q8_0 INT8xINT8 AVX2 (vpabsb + vpsignb +
;                        vpmaddubsw + vpmaddwd + vcvtdq2ps + vfmadd231ps),
;                        1-row sequential 4-block (128B) unrolled with
;                        next-row software prefetch for max DRAM streaming BW.
;                        Auto-detects v1 (fp32) and v2 (fp16) scales.
;   FAST_Q8=0 (legacy) : Q8_0 x FP32 AVX2+FMA exact FP32-activation matmul,
;                        auto-detects v1 (fp32) and v2 (fp16) scales.
;   AVX1=1             : FAST_Q8=1 kernel on AVX + VEX-128 SSSE3/SSE4.1 only
;                        (Sandy/Ivy Bridge): two 16-byte halves per Q8_0
;                        block, separate mul+add, software fp16 scales.
;
; Q4_0 weights (.asmbin v4, FAST_Q8=1 only), block size = 32, fp16 scales:
;     row_stride = K/2 + (K / 32) * 2 = (K >> 1) + (K >> 4) bytes
;     [row + 0 .. row + K/2 - 1]       : packed 4-bit codes, 64-weight groups
;     [row + K/2 .. row + row_stride-1]: K/32 fp16 block scales
;   Group g (32 bytes) holds weights 64g .. 64g+63: byte j has weight 64g+j in
;   its low nibble and weight 64g+32+j in its high nibble, so ONE 32-byte load
;   + vpand / vpsrlw+vpand yields two whole Q8-ordered blocks (no shuffles).
;   Code c in [0, 15] decodes to w = (c - 8) * d (symmetric, like llama.cpp
;   Q4_0). K must be a multiple of 64.
;   Q4_K (asm layout, wtype 2): same packed codes, unsigned q in [0, 15] with
;   256-weight super-blocks (fp16 d/dmin + 6-bit per-32 scales/mins), see
;   matmul_q4k_range. Same row stride. K must be a multiple of 256. matmul_q8_0_range dispatches to
;   matmul_q4_0_range while matmul_set_wq4(1) is in effect; the BSP sets it
;   before waking workers, so every core sees the same weight type.
;
; Functions:
;   matmul_set_fp16   : (uint64 is_fp16)
;   matmul_set_wq4    : (uint64 is_q4)            [FAST_Q8=1]
;   dequant_row_q4_0  : (const void *row_ptr, float *out, uint64 K) [FAST_Q8=1]
;   matmul_q4_0_range : same args as matmul_q8_0_range [FAST_Q8=1]
;   quantize_x_q8_0   : (const float *x, uint64 K)  [FAST_Q8=1]
;   dequant_row_q8_0  : (const void *row_ptr, float *out, uint64 K)
;   matmul_q8_0_range : (const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
;   matmul_q8_0_batch_range / matmul_q8_0_vnni_range : batched prefill
;                       (q8b_n tokens; VNNI path when g_vnni, bit-identical)
;   matmul_detect_vnni : AVX512F+VL+VNNI and OS ZMM state -> g_vnni; AMX-INT8
;                        and OS tile state (+ Linux permission) -> g_amx
;   matmul_q8_0_amx_range : batched prefill on AMX-INT8 (g_amx, not bit-identical)
;   dot_f32_avx2      : (const float *a, const float *b, uint64 n) -> xmm0
;   saxpy_f32_avx2    : (float *dst, const float *src, uint64 n, float alpha)
; ============================================================================

bits 64
default rel

%ifndef FAST_Q8
%define FAST_Q8 1
%endif
; VNNI=0 (make VNNI=0): leave the AVX512-VNNI batched kernel out of the build
%ifndef VNNI
%define VNNI 1
%endif
%if AVX1 == 0 && VNNI
%define HAVE_VNNI 1
%else
%define HAVE_VNNI 0
%endif
; AMX=0 (make AMX=0): leave the AMX-INT8 batched kernel out (it needs the
; AVX-512 code of the VNNI path for its epilogue)
%ifndef AMX
%define AMX 1
%endif
%if HAVE_VNNI && AMX
%define HAVE_AMX 1
%else
%define HAVE_AMX 0
%endif

%include "isa.inc"


%ifndef Q8_PREFETCH
%define Q8_PREFETCH prefetcht0
%endif

%define Q8_MAX_K 16384

; Batched prefill activations: PREFILL_BATCH_MAX tokens x K <= PREFILL_MAX_K,
; slot strides Q8B_XQ_STRIDE / Q8B_XS_STRIDE (constants.inc).
%include "constants.inc"
%define Q8B_MAX_N     PREFILL_BATCH_MAX
%if HAVE_AMX
%define AMX_XT_BLK   (Q8B_MAX_N * 32)    ; q8b_xt bytes per K block
%define AMX_SX_BLK   (Q8B_MAX_N * 4)     ; q8b_sxt bytes per K block
%if Q8B_MAX_N % 32
%error "AMX path: PREFILL_BATCH_MAX must be a multiple of 32"
%endif
%endif

section .text

global matmul_set_fp16
%if FAST_Q8
global quantize_x_q8_0
global matmul_set_wq4
%if !AVX1
global dequant_row_q4_0
global matmul_q4_0_range
global q8_xq_ptr
global q8_xs_ptr
global q8_xsum_ptr
global matmul_q4k_range
%endif
global quantize_x_q8_0_to
%ifndef QWEN35
global matmul_q8_0_batch_range
global q8b_xq
global q8b_xs
%endif
%endif
global dequant_row_q8_0
global matmul_q8_0_range
global matmul_q8_0_range_any
global q8b_n
global q8b_out_stride
global dot_f32_avx2
global saxpy_f32_avx2

; ----------------------------------------------------------------------------
; void matmul_set_fp16(uint64 is_fp16)
; rdi = 0 for v1 FP32 scales, non-zero for v2 FP16 scales
; ----------------------------------------------------------------------------
matmul_set_fp16:
    xor     eax, eax
    test    rdi, rdi
    setnz   al
    mov     [rel g_fp16_scales], eax
%if FAST_Q8
    jmp     matmul_detect_vnni
%else
    ret
%endif

%if FAST_Q8
; ----------------------------------------------------------------------------
; void matmul_set_wq4(uint64 wtype)
; rdi = 0 for Q8_0, 1 for Q4_0, 2 for Q4_K weights (applies to all following
; matmul_q8_0_range calls on every core)
; ----------------------------------------------------------------------------
matmul_set_wq4:
    mov     [rel g_wq4], edi
    ret
%endif

; ----------------------------------------------------------------------------
; void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 32)
; Auto-detects v1 FP32 vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
dequant_row_q8_0:
    lea     r8, [rdi + rdx]             ; scales_ptr = row_ptr + K
    mov     rcx, rdx
    shr     rcx, 5                      ; nb = K / 32
    mov     r11d, [rel g_fp16_scales]
    xor     eax, eax                    ; b = 0
.lp:
    cmp     rax, rcx
    jae     .done
    test    r11d, r11d
    jnz     .sc_f16
    vbroadcastss ymm4, [r8 + rax*4]     ; v1 fp32 scale[b]
    jmp     .sc_ok
.sc_f16:
    movzx   r10d, word [r8 + rax*2]     ; v2 fp16 scale[b]
    vmovd   xmm4, r10d
    CVTPH2PS4 xmm4, xmm5
    VBROADCASTSS_R ymm4, xmm4
.sc_ok:
    mov     r9, rax
    shl     r9, 5                       ; b * 32 (q offset)
    mov     r10, rax
    shl     r10, 7                      ; b * 128 (out offset)

%if AVX1
%assign i 0
%rep 4
    vpmovsxbd xmm %+ i, dword [rdi + r9 + i*8]
    vpmovsxbd xmm5, dword [rdi + r9 + i*8 + 4]
    vinsertf128 ymm %+ i, ymm %+ i, xmm5, 1
%assign i i+1
%endrep
%else
    vpmovsxbd ymm0, qword [rdi + r9]
    vpmovsxbd ymm1, qword [rdi + r9 + 8]
    vpmovsxbd ymm2, qword [rdi + r9 + 16]
    vpmovsxbd ymm3, qword [rdi + r9 + 24]
%endif
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vmulps  ymm0, ymm0, ymm4
    vmulps  ymm1, ymm1, ymm4
    vmulps  ymm2, ymm2, ymm4
    vmulps  ymm3, ymm3, ymm4
    vmovups [rsi + r10], ymm0
    vmovups [rsi + r10 + 32], ymm1
    vmovups [rsi + r10 + 64], ymm2
    vmovups [rsi + r10 + 96], ymm3

    inc     rax
    jmp     .lp
.done:
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void quantize_x_q8_0(const float *x, uint64 K)
; rdi = x (f32), rsi = K (multiple of 32, <= Q8_MAX_K)
; Quantizes x into Q8_0 blocks of 32 ONCE before matmul dispatch:
;   q8_xq[0..K-1]  : int8 in [-127, 127] (32-byte aligned, fits in L1D!)
;   q8_xs[0..K/32] : float32 scale = max_abs / 127.0f
; ----------------------------------------------------------------------------
quantize_x_q8_0:
    lea     rdx, [rel q8_xq]
    lea     rcx, [rel q8_xs]
    ; fall through
; void quantize_x_q8_0_to(const float *x, uint64 K, int8 *dst_q, float *dst_s)
; Same as quantize_x_q8_0 but into caller-provided buffers (dst_q 32B aligned).
quantize_x_q8_0_to:
    mov     r9, rdx
    mov     r10, rcx
    mov     rcx, rsi
    shr     rcx, 5                      ; nb = K / 32

%if AVX1
    vbroadcastss ymm12, [rel q8_abs_mask]
%else
    vpbroadcastd ymm12, [rel q8_abs_mask]
%endif
    vmovss  xmm13, [rel q8_inv_127]
    vmovss  xmm14, [rel q8_f127]
    vxorps  xmm15, xmm15, xmm15
%if AVX1
    vmovdqa xmm10, [rel q8_min_i8x16]
%else
    vmovdqa ymm11, [rel q8_pack_perm]
    vpbroadcastb ymm10, [rel q8_min_i8]
    vpbroadcastb ymm9, [rel q8_one8]
    vpbroadcastw ymm8, [rel q8_one16]
    lea     r11, [rel q8_xsum]          ; 1-token buffer: only Q4_K reads it, and
%endif                                  ; Q4 models prefill token by token

    xor     eax, eax                    ; b = 0
    xor     r8d, r8d                    ; x byte offset (b * 128)
    xor     edx, edx                    ; xq byte offset (b * 32)
.qlp:
    cmp     rax, rcx
    jae     .qdone

    vmovups ymm0, [rdi + r8]
    vmovups ymm1, [rdi + r8 + 32]
    vmovups ymm2, [rdi + r8 + 64]
    vmovups ymm3, [rdi + r8 + 96]

    vandps  ymm4, ymm0, ymm12
    vandps  ymm5, ymm1, ymm12
    vandps  ymm6, ymm2, ymm12
    vandps  ymm7, ymm3, ymm12
    vmaxps  ymm4, ymm4, ymm5
    vmaxps  ymm6, ymm6, ymm7
    vmaxps  ymm4, ymm4, ymm6

    vextractf128 xmm5, ymm4, 1
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x0E
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x01
    vmaxss  xmm4, xmm4, xmm5            ; xmm4 = max_abs

    vmulss  xmm5, xmm4, xmm13           ; scale_x = max_abs / 127.0f
    vmovss  [r10 + rax*4], xmm5

    vxorps  xmm6, xmm6, xmm6            ; inv_scale = 0.0f if max_abs == 0
    vucomiss xmm4, xmm15
    jbe     .qinv_ok
    vdivss  xmm6, xmm14, xmm4           ; inv_scale = 127.0f / max_abs
.qinv_ok:
    VBROADCASTSS_R ymm6, xmm6

    vmulps  ymm0, ymm0, ymm6
    vmulps  ymm1, ymm1, ymm6
    vmulps  ymm2, ymm2, ymm6
    vmulps  ymm3, ymm3, ymm6

    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3

%if AVX1
    ; 128-bit packs keep linear order, no cross-lane permute needed
    vextractf128 xmm4, ymm0, 1
    vextractf128 xmm5, ymm1, 1
    vextractf128 xmm6, ymm2, 1
    vextractf128 xmm7, ymm3, 1
    vpackssdw xmm0, xmm0, xmm4          ; [0..7]
    vpackssdw xmm1, xmm1, xmm5          ; [8..15]
    vpackssdw xmm2, xmm2, xmm6          ; [16..23]
    vpackssdw xmm3, xmm3, xmm7          ; [24..31]
    vpacksswb xmm0, xmm0, xmm1          ; [0..15]
    vpacksswb xmm2, xmm2, xmm3          ; [16..31]
    vpmaxsb xmm0, xmm0, xmm10           ; clamp >= -127
    vpmaxsb xmm2, xmm2, xmm10
    vmovdqa [r9 + rdx], xmm0
    vmovdqa [r9 + rdx + 16], xmm2
%else
    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpacksswb ymm0, ymm0, ymm2
    vpermd  ymm0, ymm11, ymm0           ; restore exact linear [0..31] byte order
    vpmaxsb ymm0, ymm0, ymm10           ; clamp >= -127 (prevents -128 overflow)

    vmovdqa [r9 + rdx], ymm0            ; q8_xq[b*32 .. b*32+31]
    ; q8_xsum[b] = scale_x * sum(q8_xq[b*32 .. b*32+31])  (Q4_K min term)
    vpmaddubsw ymm1, ymm9, ymm0         ; u8 ones x s8 codes -> 16 x s16
    vpmaddwd   ymm1, ymm1, ymm8         ; -> 8 x s32
    vextracti128 xmm2, ymm1, 1
    vpaddd     xmm1, xmm1, xmm2
    vphaddd    xmm1, xmm1, xmm1
    vphaddd    xmm1, xmm1, xmm1
    vcvtdq2ps  xmm1, xmm1
    vmulss     xmm1, xmm1, xmm5
    vmovss     [r11 + rax*4], xmm1
%endif

    add     r8, 128
    add     rdx, 32
    inc     rax
    jmp     .qlp
.qdone:
    ret

;   AVX1 variant: one Q8_0 block (32 B) as two 16-byte halves.
;   %1 = byte offset of the block, %2 = vpermilps imm selecting its scale
;   from xmm12, %3 = xmm accumulator, %4..%7 = xmm scratch.
;   Both halves are summed in int32 (exact) before the single fp32 scale.
%macro INT8_BLK_AVX1 7
    vmovdqa    %4, [r11 + rbx + %1]          ; x int8 [0..15]
    vmovdqa    %5, [r11 + rbx + %1 + 16]     ; x int8 [16..31]
    vmovdqu    %6, [rax + rbx + %1]          ; w int8 [0..15]
    vmovdqu    %7, [rax + rbx + %1 + 16]     ; w int8 [16..31]
    vpsignb    %6, %6, %4                    ; w * sign(x)
    vpsignb    %7, %7, %5
    vpabsb     %4, %4                        ; |x|
    vpabsb     %5, %5
    vpmaddubsw %6, %4, %6
    vpmaddubsw %7, %5, %7
    vpmaddwd   %6, %6, xmm15
    vpmaddwd   %7, %7, xmm15
    vpaddd     %6, %6, %7
    vcvtdq2ps  %6, %6
    vpermilps  %4, xmm12, %2
    vmulps     %6, %6, %4
    vaddps     %3, %3, %6
%endmacro

%macro INT8_1ROW_4BLK_AVX1 0
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]
    INT8_BLK_AVX1 0,  0x00, xmm0, xmm4, xmm5, xmm6, xmm7
    INT8_BLK_AVX1 32, 0x55, xmm1, xmm8, xmm9, xmm10, xmm11
    INT8_BLK_AVX1 64, 0xAA, xmm2, xmm4, xmm5, xmm6, xmm7
    INT8_BLK_AVX1 96, 0xFF, xmm3, xmm8, xmm9, xmm10, xmm11
%endmacro

; Macro: 1-row x 4-block (128 bytes = 2 cache lines) INT8xINT8 AVX2 body.
; Preconditions:
;   rax = w (current row), r8 = s_cur = w + K (scales of current row)
;   r11 = q8_xq, rbx = byte offset into weights (multiple of 128)
;   ymm0..ymm3 = 4 independent f32 accumulators (hides FMA latency!)
;   ymm12 = [s0*xs0, s1*xs1, s2*xs2, s3*xs3] duplicated in both 128b lanes
;   ymm15 = 16x int16(1)
; Prefetching [r8 + rbx] (= [w + K + rbx]) streams monotonically across both
; the current row's scales and the entire next row without jumping pages or
; resetting the CPU's L1/L2 hardware stream prefetcher.
%macro INT8_1ROW_4BLK 0
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]

    ; Blocks 0 & 1 (+0, +32)
    vmovdqa    ymm4,  [r11 + rbx]
    vmovdqa    ymm10, [r11 + rbx + 32]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovdqu    ymm6,  [rax + rbx]
    vmovdqu    ymm7,  [rax + rbx + 32]
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, 0x00
    vpermilps  ymm9,  ymm12, 0x55
    vfmadd231ps ymm0, ymm6, ymm8
    vfmadd231ps ymm1, ymm7, ymm9

    ; Blocks 2 & 3 (+64, +96)
    vmovdqa    ymm4,  [r11 + rbx + 64]
    vmovdqa    ymm10, [r11 + rbx + 96]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovdqu    ymm6,  [rax + rbx + 64]
    vmovdqu    ymm7,  [rax + rbx + 96]
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, 0xAA
    vpermilps  ymm9,  ymm12, 0xFF
    vfmadd231ps ymm2, ymm6, ymm8
    vfmadd231ps ymm3, ymm7, ymm9
%endmacro

; Macros: full dot product of one weight row with one quantized activation
; vector -> xmm0 (scalar). Shared by matmul_q8_0_range (1 token) and
; matmul_q8_0_batch_range (B tokens), so both execute the exact same FP
; operation sequence per (row, token) -> bit-identical results.
; In: rax = row weights, r8 = row scales, r11 = xq, rbp = xs, r13 = K & ~127,
;     r15 = K, ymm15 = 16x int16(1) (AVX1: xmm15 = 8x int16(1)).
;     Clobbers rbx, r9, ecx, ymm0..ymm13.
%macro ROWDOT_F32 0
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 16, ... (fp32 scale & xs offset)
    test    r13, r13
    jz      %%tail

align 16
%%blk4:
    vmovups    xmm12, [r8 + r9]         ; 4x fp32 scale_w
    vmulps     xmm12, xmm12, [rbp + r9] ; * 4x fp32 scale_x
%if AVX1
    INT8_1ROW_4BLK_AVX1
%else
    vinsertf128 ymm12, ymm12, xmm12, 1

    INT8_1ROW_4BLK
%endif

    add     rbx, 128
    add     r9, 16
    cmp     rbx, r13
    jb      %%blk4

%%tail:
    cmp     rbx, r15
    jae     %%red
%if AVX1
    vmovss     xmm12, [r8 + r9]
    vmulss     xmm12, xmm12, [rbp + r9]
    INT8_BLK_AVX1 0, 0x00, xmm0, xmm4, xmm5, xmm6, xmm7
%else
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmovss     xmm8, [r8 + r9]
    vmulss     xmm8, xmm8, [rbp + r9]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
%endif
    add     rbx, 32
    add     r9, 4
    jmp     %%tail

%%red:
%if AVX1
    vaddps  xmm0, xmm0, xmm1
    vaddps  xmm2, xmm2, xmm3
    vaddps  xmm0, xmm0, xmm2
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
%else
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
%endif
%endmacro

%macro ROWDOT_F16 0
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 8, ... (fp16 scale offset; xs = r9*2)
    test    r13, r13
    jz      %%tail

align 16
%%blk4:
    vmovq      xmm12, qword [r8 + r9]   ; 4x fp16 scale_w
    CVTPH2PS4  xmm12, xmm13             ; -> 4x fp32
    vmulps     xmm12, xmm12, [rbp + r9*2] ; * 4x fp32 scale_x
%if AVX1
    INT8_1ROW_4BLK_AVX1
%else
    vinsertf128 ymm12, ymm12, xmm12, 1

    INT8_1ROW_4BLK
%endif

    add     rbx, 128
    add     r9, 8
    cmp     rbx, r13
    jb      %%blk4

%%tail:
    cmp     rbx, r15
    jae     %%red
%if AVX1
    movzx      ecx, word [r8 + r9]
    vmovd      xmm12, ecx
    CVTPH2PS4  xmm12, xmm13
    vmulss     xmm12, xmm12, [rbp + r9*2]
    INT8_BLK_AVX1 0, 0x00, xmm0, xmm4, xmm5, xmm6, xmm7
%else
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    movzx      ecx, word [r8 + r9]
    vmovd      xmm8, ecx
    vcvtph2ps  xmm8, xmm8
    vmulss     xmm8, xmm8, [rbp + r9*2]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
%endif
    add     rbx, 32
    add     r9, 2
    jmp     %%tail

%%red:
%if AVX1
    vaddps  xmm0, xmm0, xmm1
    vaddps  xmm2, xmm2, xmm3
    vaddps  xmm0, xmm0, xmm2
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
%else
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
%endif
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=1: 1-row sequential 4-block (128B) unrolled AVX2 + FMA + F16C
; INT8xINT8 kernel with monotonic next-row software prefetch.
;   - Linear row-by-row memory traversal maximizes DRAM/L2 streaming BW
;   - 4 independent FP32 accumulators saturate Zen2/Haswell FMA & int pipes
;   - Zero stack accesses inside row/block loops
;   - 100% bit-for-bit identical per row for ANY partitioning (1T..64T)
; ----------------------------------------------------------------------------
matmul_q8_0_range:
%if !AVX1
    cmp     dword [rel g_wq4], 0
    jne     matmul_q4_dispatch          ; Q4_0 / Q4_K weights (.asmbin v4)
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rsi = rows_left = r1 - r0
    jle     .exit

    lea     rdx, [rdx + r8 * 4]         ; rdx = out_ptr = out + r0 * 4
%if AVX1
    vmovdqa xmm15, [rel q8_one16x8]     ; 8x int16(1)
%else
    vpbroadcastw ymm15, [rel q8_one16]  ; 16x int16(1)
%endif
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    mov     r15, rcx                    ; r15 = K
    mov     r13, rcx
    and     r13, -128                   ; r13 = K_128 = K & ~127

    cmp     dword [rel g_fp16_scales], 0
    jne     .fast_fp16

    ; ========================================================================
    ; FAST_Q8=1, v1 FP32 scales: row_stride = K + (K >> 3)
    ; ========================================================================
    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f32:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp32)

    ROWDOT_F32
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f32
    jmp     .exit

    ; ========================================================================
    ; FAST_Q8=1, v2 FP16 scales: row_stride = K + (K >> 4)
    ; ========================================================================
.fast_fp16:
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f16:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp16)

    ROWDOT_F16
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f16

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if !AVX1

; ----------------------------------------------------------------------------
; void dequant_row_q4_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 64). Q4_0 layout: see header.
; Used for the embedding lookup when the tied embedding is Q4_0.
; ----------------------------------------------------------------------------
%macro Q4_DQ_BLOCK 4                    ; %1 = xmmN, %2 = ymmN (32 int8 codes),
                                        ; %3 = scale ymm, %4 = out byte offset reg
    vextracti128 xmm3, %2, 1
    vpmovsxbd ymm6, %1
    vpsrldq   xmm7, %1, 8
    vpmovsxbd ymm7, xmm7
    vpmovsxbd ymm8, xmm3
    vpsrldq   xmm9, xmm3, 8
    vpmovsxbd ymm9, xmm9
    vcvtdq2ps ymm6, ymm6
    vcvtdq2ps ymm7, ymm7
    vcvtdq2ps ymm8, ymm8
    vcvtdq2ps ymm9, ymm9
    vmulps    ymm6, ymm6, %3
    vmulps    ymm7, ymm7, %3
    vmulps    ymm8, ymm8, %3
    vmulps    ymm9, ymm9, %3
    vmovups   [rsi + %4], ymm6
    vmovups   [rsi + %4 + 32], ymm7
    vmovups   [rsi + %4 + 64], ymm8
    vmovups   [rsi + %4 + 96], ymm9
%endmacro

dequant_row_q4_0:
    mov     r8, rdx
    shr     r8, 1
    add     r8, rdi                     ; scales_ptr = row_ptr + K/2
    mov     rcx, rdx
    shr     rcx, 6                      ; groups = K / 64
    vpbroadcastb ymm15, [rel q4_mask0f]
    vpbroadcastb ymm14, [rel q4_eight]
    xor     eax, eax                    ; g = 0
.lp:
    cmp     rax, rcx
    jae     .done
    mov     r9, rax
    shl     r9, 5                       ; g * 32 (packed offset)
    vmovdqu ymm0, [rdi + r9]
    vpsrlw  ymm1, ymm0, 4
    vpand   ymm0, ymm0, ymm15
    vpand   ymm1, ymm1, ymm15
    vpsubb  ymm0, ymm0, ymm14           ; block 2g   codes - 8
    vpsubb  ymm1, ymm1, ymm14           ; block 2g+1 codes - 8
    movzx   r10d, word [r8 + rax*4]
    vmovd   xmm4, r10d
    vcvtph2ps xmm4, xmm4
    vbroadcastss ymm4, xmm4
    movzx   r10d, word [r8 + rax*4 + 2]
    vmovd   xmm5, r10d
    vcvtph2ps xmm5, xmm5
    vbroadcastss ymm5, xmm5
    mov     r10, rax
    shl     r10, 8                      ; g * 256 (out byte offset, 64 floats)
    Q4_DQ_BLOCK xmm0, ymm0, ymm4, r10
    add     r10, 128
    Q4_DQ_BLOCK xmm1, ymm1, ymm5, r10
    inc     rax
    jmp     .lp
.done:
    ret

; Macro: one Q4_0 64-weight group (32 packed bytes = 2 blocks) x Q8_0 activations.
;   %1 = packed byte offset expr (from rax), %2 = activation byte offset expr
;   (from r11), %3/%4 = vpermilps selectors for the two block scales in ymm12,
;   %5/%6 = accumulators.
; Needs ymm13 = 8 (bytes), ymm14 = 0x0F (bytes), ymm15 = 1 (words).
%macro Q4_GROUP 6
    vmovdqu    ymm6,  [rax + %1]
    vpsrlw     ymm7,  ymm6, 4
    vpand      ymm6,  ymm6, ymm14       ; low nibbles : weights +0 .. +31
    vpand      ymm7,  ymm7, ymm14       ; high nibbles: weights +32 .. +63
    vpsubb     ymm6,  ymm6, ymm13       ; -> signed [-8, 7]
    vpsubb     ymm7,  ymm7, ymm13
    vmovdqa    ymm4,  [r11 + %2]
    vmovdqa    ymm10, [r11 + %2 + 32]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, %3
    vpermilps  ymm9,  ymm12, %4
    vfmadd231ps %5, ymm6, ymm8
    vfmadd231ps %6, ymm7, ymm9
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q4_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; Q4_0 weights x Q8_0 activations (q8_xq / q8_xs from quantize_x_q8_0).
; Same structure as the FAST_Q8 kernel: 1 row at a time, 128 weights (64 B of
; packed codes = 1 cache line) per step, 4 accumulators, next-row prefetch.
; Per-row results do not depend on the row partitioning.
; ----------------------------------------------------------------------------
matmul_q4_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rows_left = r1 - r0
    jle     .exit

    lea     rdx, [rdx + r8 * 4]         ; out_ptr = out + r0 * 4
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm14, [rel q4_mask0f]
    vpbroadcastb ymm13, [rel q4_eight]
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    mov     r15, rcx                    ; K
    mov     r13, rcx
    and     r13, -128                   ; K_128
    mov     r14, rcx
    shr     r14, 4
    mov     rax, rcx
    shr     rax, 1
    add     r14, rax                    ; row_stride = K/2 + K/16
    mov     rcx, rax                    ; rcx = K/2 (scales start inside a row)
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; w_cur = W + r0 * row_stride

align 16
.row:
    lea     r12, [rax + r14]            ; w_next
    lea     r8,  [rax + rcx]            ; s_cur (fp16)
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; activation offset: 0, 128, ...
    xor     r9d, r9d                    ; fp16 scale offset: 0, 8, ... (xs = r9*2)
    xor     r10d, r10d                  ; packed offset: 0, 64, ...
    test    r13, r13
    jz      .tail

align 16
.blk4:
    Q8_PREFETCH [r8 + r10]              ; ~one row ahead (stream continues)
    vmovq      xmm12, qword [r8 + r9]   ; 4x fp16 scale_w
    vcvtph2ps  xmm12, xmm12
    vmulps     xmm12, xmm12, [rbp + r9*2] ; * 4x fp32 scale_x
    vinsertf128 ymm12, ymm12, xmm12, 1

    Q4_GROUP r10, rbx, 0x00, 0x55, ymm0, ymm1
    Q4_GROUP r10 + 32, rbx + 64, 0xAA, 0xFF, ymm2, ymm3

    add     rbx, 128
    add     r9, 8
    add     r10, 64
    cmp     rbx, r13
    jb      .blk4

.tail:                                  ; K % 128 == 64: one group left
    cmp     rbx, r15
    jae     .red
    vmovd      xmm12, dword [r8 + r9]   ; 2x fp16 scale_w
    vcvtph2ps  xmm12, xmm12
    vmovsd     xmm9, qword [rbp + r9*2] ; 2x fp32 scale_x
    vmulps     xmm12, xmm12, xmm9
    vinsertf128 ymm12, ymm12, xmm12, 1
    Q4_GROUP r10, rbx, 0x00, 0x55, ymm0, ymm1
    add     rbx, 64
    add     r9, 4
    add     r10, 32
    jmp     .tail

.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret


; Macro: one Q4_K 64-weight group (2 sub-blocks) x Q8_0 activations.
;   %1 = packed offset (from rax + r10), %2 = activation offset (from r11 + rbx),
;   %3 = ymm with 4 sub-block scales in both lanes, %4/%5 = vpermilps selectors,
;   %6/%7 = accumulators. Codes are unsigned [0, 15]: vpmaddubsw(codes, x) directly.
%macro Q4K_GROUP 7
    vmovdqu    ymm6, [rax + r10 + %1]
    vpsrlw     ymm7, ymm6, 4
    vpand      ymm6, ymm6, ymm14
    vpand      ymm7, ymm7, ymm14
    vpmaddubsw ymm6, ymm6, [r11 + rbx + %2]
    vpmaddubsw ymm7, ymm7, [r11 + rbx + %2 + 32]
    vpmaddwd   ymm6, ymm6, ymm15
    vpmaddwd   ymm7, ymm7, ymm15
    vcvtdq2ps  ymm6, ymm6
    vcvtdq2ps  ymm7, ymm7
    vpermilps  ymm8, %3, %4
    vpermilps  ymm9, %3, %5
    vfmadd231ps %6, ymm6, ymm8
    vfmadd231ps %7, ymm7, ymm9
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q4k_range(const void *W, const float *x, float *out,
;                       uint64 K, uint64 r0, uint64 r1)
; Q4_K (asm layout, see export_weights.py) x Q8_0 activations. K % 256 == 0.
; Row: [K/2 packed codes (Q4_0 group order)][K/256 x 16 B super-block header:
;      fp16 d, fp16 dmin, 8 x (sc_lo | m_lo << 4), u32 high bits].
;   w = d*sc_j*q - dmin*m_j  =>  dot = sum_j d*sc_j*xs_j*isum_j(q*xq)
;                                     - sum_j dmin*m_j*(xs_j*sum(xq_j))
; The second term uses q8_xsum (xs * sum of the block's int8 codes), filled by
; quantize_x_q8_0, and is accumulated in its own register.
; ----------------------------------------------------------------------------
matmul_q4k_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rows_left
    jle     .exit

    lea     rdx, [rdx + r8 * 4]         ; out_ptr
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm14, [rel q4_mask0f]
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    lea     r13, [rel q8_xsum]
    mov     r15, rcx                    ; K
    mov     r14, rcx
    shr     r14, 4
    mov     rax, rcx
    shr     rax, 1
    add     r14, rax                    ; row_stride = K/2 + K/16
    mov     rcx, rax                    ; K/2 = header area offset
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; w_cur

align 16
.row:
    lea     r12, [rax + r14]            ; w_next
    lea     r8,  [rax + rcx]            ; super-block headers
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm12, ymm12, ymm12         ; min-term accumulator
    xor     ebx, ebx                    ; activation offset: 0, 256, ...
    xor     r10d, r10d                  ; packed offset: 0, 128, ...
    xor     r9d, r9d                    ; header offset: 0, 16, ...
    xor     edi, edi                    ; xs / xsum offset: 0, 32, ...

align 16
.sb:
    Q8_PREFETCH [r8 + r10]
    Q8_PREFETCH [r8 + r10 + 64]
    vmovd      xmm8, dword [r8 + r9]            ; d, dmin (fp16)
    vcvtph2ps  xmm8, xmm8
    vpmovzxbd  ymm9, qword [r8 + r9 + 4]        ; 8 x (sc_lo | m_lo << 4)
    vpbroadcastd ymm10, dword [r8 + r9 + 12]    ; high bits
    vpsrlvd    ymm11, ymm10, [rel q4k_sh_sc]
    vpsrlvd    ymm10, ymm10, [rel q4k_sh_m]
    vpand      ymm11, ymm11, [rel q4k_dw3]
    vpand      ymm10, ymm10, [rel q4k_dw3]
    vpslld     ymm11, ymm11, 4
    vpslld     ymm10, ymm10, 4
    vpand      ymm6, ymm9, ymm14                ; sc_lo
    vpsrld     ymm7, ymm9, 4                    ; m_lo
    vpor       ymm6, ymm6, ymm11                ; sc_j (0..63)
    vpor       ymm7, ymm7, ymm10                ; m_j  (0..63)
    vcvtdq2ps  ymm6, ymm6
    vcvtdq2ps  ymm7, ymm7
    vbroadcastss ymm9, xmm8                     ; d
    vmovshdup  xmm10, xmm8
    vbroadcastss ymm10, xmm10                   ; dmin
    vmulps     ymm6, ymm6, ymm9
    vmulps     ymm6, ymm6, [rbp + rdi]          ; S_j = d*sc_j*xs_j
    vmulps     ymm7, ymm7, ymm10
    vfmadd231ps ymm12, ymm7, [r13 + rdi]        ; += dmin*m_j * xsum_j
    vperm2f128 ymm4, ymm6, ymm6, 0x00           ; S0..S3 | S0..S3
    vperm2f128 ymm5, ymm6, ymm6, 0x11           ; S4..S7 | S4..S7

    Q4K_GROUP 0,  0,   ymm4, 0x00, 0x55, ymm0, ymm1
    Q4K_GROUP 32, 64,  ymm4, 0xAA, 0xFF, ymm2, ymm3
    Q4K_GROUP 64, 128, ymm5, 0x00, 0x55, ymm0, ymm1
    Q4K_GROUP 96, 192, ymm5, 0xAA, 0xFF, ymm2, ymm3

    add     rbx, 256
    add     r10, 128
    add     r9, 16
    add     rdi, 32
    cmp     rbx, r15
    jb      .sb

    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vsubps  ymm0, ymm0, ymm12
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Dispatch for matmul_q8_0_range when g_wq4 != 0: 1 = Q4_0, 2 = Q4_K
matmul_q4_dispatch:
    cmp     dword [rel g_wq4], 2
    je      matmul_q4k_range
    jmp     matmul_q4_0_range


%endif

%ifndef QWEN35
; Batched prefill only (transformer.asm prefills per token in the qwen35 kernel)
; ----------------------------------------------------------------------------
; void matmul_q8_0_batch_range(const void *W, (unused), float *out,
;                              uint64 K, uint64 r0, uint64 r1)
; Batched prefill: for each weight row r in [r0, r1), for each token b in
; [0, q8b_n): out[b * q8b_out_stride + r * 4] = dot(W[r], xq_b).
; Row-outer / token-inner: each weight row is streamed from DRAM once and
; reused from L1 for the other tokens (DRAM traffic / q8b_n). Activations:
; q8b_xq + b * Q8B_XQ_STRIDE, q8b_xs + b * Q8B_XS_STRIDE.
; ----------------------------------------------------------------------------
matmul_q8_0_batch_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rows_left
    jle     .bexit

    lea     rdx, [rdx + r8 * 4]         ; rdx = &out[token 0][r0]
%if AVX1
    vmovdqa xmm15, [rel q8_one16x8]     ; 8x int16(1)
%else
    vpbroadcastw ymm15, [rel q8_one16]
%endif
    mov     r15, rcx                    ; K
    mov     r13, rcx
    and     r13, -128                   ; K_128

    cmp     dword [rel g_fp16_scales], 0
    jne     .bfast_fp16

    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx                    ; row_stride (fp32 scales)
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
align 16
.brow_f32:
    lea     r12, [rax + r14]            ; next row
    lea     r8,  [rax + r15]            ; row scales
    lea     r11, [rel q8b_xq]
    lea     rbp, [rel q8b_xs]
    mov     rdi, rdx                    ; &out[0][r]
    xor     r10d, r10d                  ; b = 0
.btok_f32:
    ROWDOT_F32
    vmovss  [rdi], xmm0
    add     rdi, [rel q8b_out_stride]
    add     r11, Q8B_XQ_STRIDE
    add     rbp, Q8B_XS_STRIDE
    inc     r10
    cmp     r10, [rel q8b_n]
    jb      .btok_f32
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .brow_f32
    jmp     .bexit

.bfast_fp16:
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; row_stride (fp16 scales)
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
align 16
.brow_f16:
    lea     r12, [rax + r14]
    lea     r8,  [rax + r15]
    lea     r11, [rel q8b_xq]
    lea     rbp, [rel q8b_xs]
    mov     rdi, rdx
    xor     r10d, r10d
.btok_f16:
    ROWDOT_F16
    vmovss  [rdi], xmm0
    add     rdi, [rel q8b_out_stride]
    add     r11, Q8B_XQ_STRIDE
    add     rbp, Q8B_XS_STRIDE
    inc     r10
    cmp     r10, [rel q8b_n]
    jb      .btok_f16
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .brow_f16

.bexit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if HAVE_VNNI
; ----------------------------------------------------------------------------
; AVX512-VNNI batched path (g_vnni != 0, K % 128 == 0)
;
; Same arithmetic as ROWDOT_* per (row, token), lane for lane:
;   int32 lane = sum of 4 byte products: vpdpbusd needs u8 x s8, so the
;     weight byte is biased to u8 (w xor 0x80 = w + 128) and the accumulator
;     starts at -128 * sum4(x) (q8b_nc, per token): exact, no saturation.
;   zmm [blk 4j | blk 4j+1] and [blk 4j+2 | blk 4j+3] are the old acc0|acc1 and
;     acc2|acc3 ymm accumulators; fp32 scale products sw * sx, cvt, fma and the
;     final reduction tree are the same ops -> bit-identical results.
; Register tile: 2 rows x 4 tokens (16 zmm accumulators); biased weights and
; expanded row scales are built once per row and reused by the 4 tokens.
; Token tails (q8b_n % 4, only in a prompt's last chunk) run 1-wide tiles.
; FP16 row scales only (.asmbin v2+, the exporter's default): v1 files with
; fp32 scales keep the AVX2 kernel (matmul_detect_vnni), which keeps the
; code to 4 tile instances.
;
; Per-token data (stride Q8B_XQ_STRIDE, same byte offset as xq):
;   q8b_nc : int32[8] per block = -128 * sum of 4 consecutive xq bytes
;   q8b_sx : fp32[8]  per block = xs[block] broadcast
; ----------------------------------------------------------------------------

; void q8b_prep_slot(uint64 b, uint64 K): fill q8b_nc / q8b_sx of slot b
; from its q8b_xq / q8b_xs (no-op unless g_vnni).
global q8b_prep_slot
q8b_prep_slot:
    cmp     dword [rel g_vnni], 0
    je      .pret
    imul    rax, rdi, Q8B_XQ_STRIDE
    lea     rdx, [rel q8b_xq]
    add     rdx, rax
    lea     r8,  [rel q8b_nc]
    add     r8,  rax
    lea     r9,  [rel q8b_sx]
    add     r9,  rax
    imul    rcx, rdi, Q8B_XS_STRIDE
    lea     r10, [rel q8b_xs]
    add     r10, rcx
    vpbroadcastd zmm1, [rel vn_bias]
    vpxord  zmm2, zmm2, zmm2
    xor     eax, eax                    ; byte offset, 2 blocks per step
.plp:
    cmp     rax, rsi
    jae     .pdone
    vpxord  zmm0, zmm0, zmm0
    vpdpbusd zmm0, zmm1, [rdx + rax]    ; 128 * sum4(x) per lane
    vpsubd  zmm0, zmm2, zmm0
    vmovdqa32 [r8 + rax], zmm0
    mov     rcx, rax
    shr     rcx, 3                      ; block * 4 bytes
    vbroadcastss ymm3, [r10 + rcx]
    vbroadcastss ymm4, [r10 + rcx + 4]
    vinsertf64x4 zmm3, zmm3, ymm4, 1
    vmovaps [r9 + rax], zmm3
    add     rax, 64
    jmp     .plp
.pdone:
%if HAVE_AMX
    cmp     dword [rel g_amx], 0
    je      .pend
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
%endif
    vzeroupper
.pret:
    ret

; VN_ROWPREP r, wreg: biased weights + expanded scales of row r (0|1) for the
; 128-byte group at rbx; r9 = offset of its scales from the row start. %3 = 1 for fp16 scales.
; Scale permutation indices in zmm24 / zmm25 (loaded by VN_GROUP).
%macro VN_ROWPREP 3
    %assign %%w0 16 + 2*%1
    %assign %%w1 17 + 2*%1
    %assign %%s0 20 + 2*%1
    %assign %%s1 21 + 2*%1
    vpxord  zmm%[%%w0], zmm28, [%2 + rbx]
    vpxord  zmm%[%%w1], zmm28, [%2 + rbx + 64]
  %if %3
    vcvtph2ps xmm31, qword [%2 + r9]
  %else
    vmovups xmm31, [%2 + r9]
  %endif
    vpermps zmm%[%%s0], zmm24, zmm31
    vpermps zmm%[%%s1], zmm25, zmm31
%endmacro

; VN_GROUP R, T, fp16: one 128-byte K group for an R x T tile; prefetches
; the matching part of the next row pair (r8) so its first tile hits cache.
; A token's data (xq, nc, sx of one 64-byte half) is loaded into registers
; once (zmm27, zmm26, zmm29) and used by both rows: the kernel is bound by
; L1 loads, not by the 4 vector ops per vpdpbusd.
%macro VN_GROUP 3
    prefetcht0 [r8 + rbx*2]
    prefetcht0 [r8 + rbx*2 + 64]
    vmovdqa32 zmm24, [rel vn_idx_lo]
    vmovdqa32 zmm25, [rel vn_idx_hi]
    VN_ROWPREP 0, rax, %3
  %if %1 == 2
    VN_ROWPREP 1, r12, %3
  %endif
  %assign %%t 0
  %rep %2
    %assign %%h 0
    %rep 2
      %assign %%off %%t*Q8B_XQ_STRIDE + 64*%%h
      vmovdqa32 zmm27, [r11 + rbx + %%off]
      vmovdqa32 zmm26, [rbp + rbx + %%off]
      vmovaps   zmm29, [r10 + rbx + %%off]
      %assign %%r 0
      %rep %1
        %assign %%acc 2*(%%r*4 + %%t) + %%h
        %assign %%w   16 + 2*%%r + %%h
        %assign %%s   20 + 2*%%r + %%h
        vmovdqa32 zmm24, zmm26
        vpdpbusd  zmm24, zmm%[%%w], zmm27
        vcvtdq2ps zmm24, zmm24
        vmulps    zmm25, zmm%[%%s], zmm29
        vfmadd231ps zmm%[%%acc], zmm24, zmm25
        %assign %%r %%r+1
      %endrep
      %assign %%h %%h+1
    %endrep
    %assign %%t %%t+1
  %endrep
%endmacro

; VN_STORE acc_pair_index, dst: ROWDOT reduction tree of [zmmA|zmmB] -> dst
%macro VN_STORE 2
    %assign %%a 2*(%1)
    %assign %%b 2*(%1) + 1
    vextractf64x4 ymm24, zmm%[%%a], 1
    vaddps  ymm%[%%a], ymm%[%%a], ymm24     ; acc0 + acc1
    vextractf64x4 ymm25, zmm%[%%b], 1
    vaddps  ymm%[%%b], ymm%[%%b], ymm25     ; acc2 + acc3
    vaddps  ymm%[%%a], ymm%[%%a], ymm%[%%b]
    vhaddps ymm%[%%a], ymm%[%%a], ymm%[%%a]
    vhaddps ymm%[%%a], ymm%[%%a], ymm%[%%a]
    vextractf32x4 xmm24, ymm%[%%a], 1
    vaddss  xmm%[%%a], xmm%[%%a], xmm24
    vmovss  %2, xmm%[%%a]
%endmacro

; VN_TILE R, T, fp16: one R x T tile over all of K; outputs at rcx
%macro VN_TILE 3
  %assign %%r 0
  %rep %1
    %assign %%t 0
    %rep %2
      %assign %%a 2*(%%r*4 + %%t)
      %assign %%b %%a + 1
      vpxord  zmm%[%%a], zmm%[%%a], zmm%[%%a]
      vpxord  zmm%[%%b], zmm%[%%b], zmm%[%%b]
      %assign %%t %%t+1
    %endrep
    %assign %%r %%r+1
  %endrep
    lea     r8, [rax + r14*2]           ; next row pair (prefetch target)
    xor     ebx, ebx
    mov     r9, r15                     ; row scales start at row + K
align 16
%%k:
    VN_GROUP %1, %2, %3
    add     rbx, 128
  %if %3
    add     r9, 8
  %else
    add     r9, 16
  %endif
    cmp     rbx, r15
    jb      %%k
    lea     r8, [r13 + r13*2]           ; 3 * out_stride
  %assign %%r 0
  %rep %1
    VN_STORE 4*%%r, [rcx + 4*%%r]
    %if %2 > 1
      VN_STORE 4*%%r + 1, [rcx + r13 + 4*%%r]
    %endif
    %if %2 > 2
      VN_STORE 4*%%r + 2, [rcx + r13*2 + 4*%%r]
    %endif
    %if %2 > 3
      VN_STORE 4*%%r + 3, [rcx + r8 + 4*%%r]
    %endif
    %assign %%r %%r+1
  %endrep
%endmacro

; VN_ROWS T: one T-token tile (r11 / rbp / r10 at its first token) against
; every row of the range: row pairs, then a single-row tail. Row range and
; output base of the tile in [rsp] (row r0), [rsp + 8] (rows), [rsp + 16].
%macro VN_ROWS 1
    mov     rax, [rsp]
    mov     rsi, [rsp + 8]
    mov     rcx, [rsp + 16]
%%pair:
    cmp     rsi, 2
    jb      %%one
    lea     r12, [rax + r14]
    VN_TILE 2, %1, 1
    lea     rax, [rax + r14*2]
    add     rcx, 8
    sub     rsi, 2
    jmp     %%pair
%%one:
    test    rsi, rsi
    jz      %%done
    VN_TILE 1, %1, 1
%%done:
%endmacro

; void matmul_q8_0_vnni_range(const void *W, (unused), float *out,
;                             uint64 K, uint64 r0, uint64 r1)
; Same contract as matmul_q8_0_batch_range; K % 128 == 0.
; Loop order: token tiles outside, rows inside. A 4-token tile's xq / nc / sx
; (12 KB at K = 1024) stays in L1 while the range's rows (a tp chunk, ~100 KB)
; stream from L2; rows outside made every row pair re-read all tokens' data
; from L2 (one L2 access per ~5 instructions).
global matmul_q8_0_vnni_range
matmul_q8_0_vnni_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes + 24 + ret = 80 (16B aligned)

    mov     rsi, r9
    sub     rsi, r8                     ; rows
    jle     .vexit
    lea     rdx, [rdx + r8 * 4]
    mov     r15, rcx                    ; K
    mov     r13, [rel q8b_out_stride]
    vpbroadcastd zmm28, [rel vn_bias]

    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; row_stride (fp16 scales)
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
    mov     [rsp], rax                  ; row r0
    mov     [rsp + 8], rsi              ; rows
    mov     [rsp + 16], rdx             ; &out[token 0][r0]

    mov     rdi, [rel q8b_n]            ; tokens left
    lea     r11, [rel q8b_xq]
    lea     rbp, [rel q8b_nc]
    lea     r10, [rel q8b_sx]
.tile4:
    cmp     rdi, 4
    jb      .tail
    VN_ROWS 4
    add     r11, 4*Q8B_XQ_STRIDE
    add     rbp, 4*Q8B_XQ_STRIDE
    add     r10, 4*Q8B_XQ_STRIDE
    lea     rax, [r13*4]
    add     [rsp + 16], rax
    sub     rdi, 4
    jmp     .tile4
.tail:
    test    rdi, rdi
    jz      .vexit
    VN_ROWS 1
    add     r11, Q8B_XQ_STRIDE
    add     rbp, Q8B_XQ_STRIDE
    add     r10, Q8B_XQ_STRIDE
    add     [rsp + 16], r13
    dec     rdi
    jmp     .tail

.vexit:
    vzeroupper
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if HAVE_AMX
; ----------------------------------------------------------------------------
; AMX-INT8 batched path (g_amx != 0: Sapphire Rapids and later)
;
; C = W . X^T per Q8_0 block with tdpbssd (s8 x s8 -> exact int32 block dots):
;   A tile = 16 weight rows x 32 bytes, loaded straight from the model with
;            the row stride (no weight repacking);
;   B tile = 16 tokens x 32 bytes in VNNI order (q8b_xt, written by
;            q8b_prep_slot): row kk holds bytes 4kk..4kk+3 of each token.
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
; Same contract as matmul_q8_0_vnni_range (fp16 scales, K % 128 == 0).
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
    jb      matmul_q8_0_vnni_range      ; rows past the last 32-row group
    vzeroupper
    ret

; ----------------------------------------------------------------------------
; AMX-BF16 batched attention (g_amx && AMX-BF16 && AVX512-BF16)
;
; void attn_amx_group(const atta_params *p)   (ATTA_P_* in constants.inc)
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
    mov     rsi, r14
    shl     rsi, 9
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
    mov     rsi, r14
    shl     rsi, 9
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
%endif

; uint32 matmul_detect_vnni(void): g_vnni = AVX512F+VL+VNNI usable (CPUID +
; OS-enabled ZMM state in XCR0) && g_vnni_allow. Returns g_vnni.
global matmul_detect_vnni
matmul_detect_vnni:
    push    rbx
    xor     r8d, r8d
    mov     eax, 1
    cpuid
    bt      ecx, 27                     ; OSXSAVE
    jnc     .dno
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    mov     eax, ebx
    and     eax, (1 << 16) | (1 << 31)  ; AVX512F | AVX512VL
    cmp     eax, (1 << 16) | (1 << 31)
    jne     .dno
    bt      ecx, 11                     ; AVX512_VNNI
    jnc     .dno
    xor     ecx, ecx
    xgetbv
    and     eax, 0xE6                   ; SSE | AVX | opmask | ZMM_Hi256 | Hi16_ZMM
    cmp     eax, 0xE6
    jne     .dno
    cmp     dword [rel g_fp16_scales], 0
    je      .dno                        ; v1 fp32 scales: AVX2 kernel
    mov     r8d, [rel g_vnni_off]
    xor     r8d, 1                      ; allowed unless g_vnni_off
.dno:
    mov     [rel g_vnni], r8d
%if HAVE_AMX
    ; g_amx = g_vnni && AMX-TILE + AMX-INT8 && XCR0 tile state && !g_amx_off
    ; (Linux: && the process may use tile data, ARCH_REQ_XCOMP_PERM)
    xor     r9d, r9d
    test    r8d, r8d
    jz      .ano
    cmp     dword [rel g_amx_off], 0
    jne     .ano
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    and     edx, (1 << 24) | (1 << 25)  ; AMX-TILE | AMX-INT8
    cmp     edx, (1 << 24) | (1 << 25)
    jne     .ano
    xor     ecx, ecx
    xgetbv
    and     eax, 0x60000                ; XTILECFG | XTILEDATA
    cmp     eax, 0x60000
    jne     .ano
%ifndef BARE_METAL
    mov     eax, 158                    ; arch_prctl
    mov     edi, 0x1023                 ; ARCH_REQ_XCOMP_PERM
    mov     esi, 18                     ; XFEATURE_XTILEDATA
    syscall
    test    rax, rax
    jnz     .ano
%endif
    mov     r9d, 1
    ; batched attention on tiles: AMX-BF16 (CPUID.7.0:EDX[22]) and
    ; AVX512-BF16 (CPUID.7.1:EAX[5], vcvtne2ps2bf16)
    xor     r10d, r10d
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    bt      edx, 22
    jnc     .abf
    mov     eax, 7
    mov     ecx, 1
    cpuid
    bt      eax, 5
    jnc     .abf
    cmp     dword [rel g_atta_off], 0
    jne     .abf
    lea     r10, [rel attn_amx_group]
.abf:
    mov     [rel g_attn_amx_fn], r10
.ano:
    mov     [rel g_amx], r9d
    test    r9d, r9d
    jnz     .amx_on
    mov     qword [rel g_attn_amx_fn], 0
.amx_on:
%endif
    mov     eax, r8d
    pop     rbx
    ret

%else
; AVX1 or VNNI=0 build: no AVX512 code in the binary; the batched path uses
; ROWDOT only.
global q8b_prep_slot
global matmul_detect_vnni
q8b_prep_slot:
    ret

matmul_detect_vnni:
    mov     dword [rel g_vnni], 0
    xor     eax, eax
    ret
%endif

; Thread-pool entry: batched kernel while q8b_n != 0, else the 1-token kernel.
matmul_q8_0_range_any:
    cmp     qword [rel q8b_n], 0
    je      matmul_q8_0_range
%if HAVE_VNNI == 0
    jmp     matmul_q8_0_batch_range
%else
    cmp     dword [rel g_vnni], 0
    je      matmul_q8_0_batch_range
    test    rcx, 127
    jnz     matmul_q8_0_batch_range
%if HAVE_AMX
    cmp     dword [rel g_amx], 0
    je      matmul_q8_0_vnni_range
    cmp     qword [rel q8b_n], AMX_MIN_N
    jae     matmul_q8_0_amx_range       ; few tokens: VNNI (no 32-token padding)
%endif
    jmp     matmul_q8_0_vnni_range
%endif
%else
; qwen35 kernel: per-token prefill only, no batched or VNNI kernels
global matmul_detect_vnni
matmul_q8_0_range_any:
    jmp     matmul_q8_0_range

matmul_detect_vnni:
    mov     dword [rel g_vnni], 0
    xor     eax, eax
    ret
%endif

%else
; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=0 (legacy): 4-row unrolled AVX2 + FMA Q8_0 x FP32 matmul
; (AVX1=1: the same structure through the isa.inc macros).
; Full FP32 activations (zero activation quantization noise).
; Auto-detects v1 FP32 scales vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48
    ; [rsp + 0]  = out_ptr
    ; [rsp + 8]  = rows_left (r1 - r0)
    ; [rsp + 16] = row_stride
    ; [rsp + 24] = stride4
    ; [rsp + 32] = base_w_cur
    ; [rsp + 40] = is_fp16 (0 or 1)

    mov     rax, r9
    sub     rax, r8                     ; rows_left = r1 - r0
    jle     .exit
    mov     [rsp + 8], rax

    mov     ebp, [rel g_fp16_scales]
    mov     [rsp + 40], rbp

    ; row_stride = K + (K >> (is_fp16 ? 4 : 3))
    mov     rbx, rcx
    test    ebp, ebp
    jnz     .stride_f16
    shr     rbx, 3
    jmp     .stride_done
.stride_f16:
    shr     rbx, 4
.stride_done:
    add     rbx, rcx
    mov     [rsp + 16], rbx
    lea     rax, [rbx * 4]
    mov     [rsp + 24], rax

    lea     rdx, [rdx + r8 * 4]
    mov     [rsp + 0], rdx

    mov     rax, r8
    imul    rax, rbx
    add     rdi, rax
    mov     [rsp + 32], rdi

    mov     r11, rsi                    ; x_ptr (float*)
    mov     r15, rcx                    ; K

.row4_lp:
    cmp     qword [rsp + 8], 4
    jb      .row1_check

    mov     rax, [rsp + 32]             ; w0
    mov     rbx, [rsp + 16]             ; row_stride
    lea     rcx, [rax + rbx]            ; w1
    lea     rdx, [rcx + rbx]            ; w2
    lea     rsi, [rdx + rbx]            ; w3

    lea     rdi, [rax + r15]            ; s0
    lea     r8,  [rcx + r15]            ; s1
    lea     r9,  [rdx + r15]            ; s2
    lea     r10, [rsi + r15]            ; s3

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3

    xor     r12d, r12d                  ; b_x = 0, 128, ...
    xor     r13d, r13d                  ; b_q = 0, 32,  ...
    xor     r14d, r14d                  ; b_idx = 0, 1, 2, ... (block index)
    mov     ebp, [rsp + 40]             ; is_fp16

.blk4_lp:
    vmovups ymm4, [r11 + r12]
    vmovups ymm5, [r11 + r12 + 32]
    vmovups ymm6, [r11 + r12 + 64]
    vmovups ymm7, [r11 + r12 + 96]

    ; --- Interleaved Rows 0 & 1 ---
    PMOVSXBD8 ymm8, xmm8, rax + r13, xmm9
    PMOVSXBD8 ymm12, xmm12, rcx + r13, xmm13
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    PMOVSXBD8 ymm9, xmm9, rax + r13 + 8, xmm10
    PMOVSXBD8 ymm13, xmm13, rcx + r13 + 8, xmm14
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    VFMADD231PS ymm8, ymm9, ymm5, ymm9
    VFMADD231PS ymm12, ymm13, ymm5, ymm13

    PMOVSXBD8 ymm10, xmm10, rax + r13 + 16, xmm11
    PMOVSXBD8 ymm14, xmm14, rcx + r13 + 16, xmm15
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    VFMADD231PS ymm8, ymm10, ymm6, ymm10
    VFMADD231PS ymm12, ymm14, ymm6, ymm14

    PMOVSXBD8 ymm11, xmm11, rax + r13 + 24, xmm9
    PMOVSXBD8 ymm15, xmm15, rcx + r13 + 24, xmm13
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    VFMADD231PS ymm8, ymm11, ymm7, ymm11
    VFMADD231PS ymm12, ymm15, ymm7, ymm15

    test    ebp, ebp
    jnz     .s01_f16
    vbroadcastss ymm9,  dword [rdi + r14*4]
    vbroadcastss ymm13, dword [r8 + r14*4]
    jmp     .s01_ok
.s01_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm9, ebx
    CVTPH2PS4 xmm9, xmm10
    VBROADCASTSS_R ymm9, xmm9
    movzx   ebx, word [r8 + r14*2]
    vmovd   xmm13, ebx
    CVTPH2PS4 xmm13, xmm14
    VBROADCASTSS_R ymm13, xmm13
.s01_ok:
    VFMADD231PS ymm0, ymm8, ymm9, ymm8
    VFMADD231PS ymm1, ymm12, ymm13, ymm12

    ; --- Interleaved Rows 2 & 3 ---
    PMOVSXBD8 ymm8, xmm8, rdx + r13, xmm9
    PMOVSXBD8 ymm12, xmm12, rsi + r13, xmm13
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    PMOVSXBD8 ymm9, xmm9, rdx + r13 + 8, xmm10
    PMOVSXBD8 ymm13, xmm13, rsi + r13 + 8, xmm14
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    VFMADD231PS ymm8, ymm9, ymm5, ymm9
    VFMADD231PS ymm12, ymm13, ymm5, ymm13

    PMOVSXBD8 ymm10, xmm10, rdx + r13 + 16, xmm11
    PMOVSXBD8 ymm14, xmm14, rsi + r13 + 16, xmm15
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    VFMADD231PS ymm8, ymm10, ymm6, ymm10
    VFMADD231PS ymm12, ymm14, ymm6, ymm14

    PMOVSXBD8 ymm11, xmm11, rdx + r13 + 24, xmm9
    PMOVSXBD8 ymm15, xmm15, rsi + r13 + 24, xmm13
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    VFMADD231PS ymm8, ymm11, ymm7, ymm11
    VFMADD231PS ymm12, ymm15, ymm7, ymm15

    test    ebp, ebp
    jnz     .s23_f16
    vbroadcastss ymm9,  dword [r9 + r14*4]
    vbroadcastss ymm13, dword [r10 + r14*4]
    jmp     .s23_ok
.s23_f16:
    movzx   ebx, word [r9 + r14*2]
    vmovd   xmm9, ebx
    CVTPH2PS4 xmm9, xmm10
    VBROADCASTSS_R ymm9, xmm9
    movzx   ebx, word [r10 + r14*2]
    vmovd   xmm13, ebx
    CVTPH2PS4 xmm13, xmm14
    VBROADCASTSS_R ymm13, xmm13
.s23_ok:
    VFMADD231PS ymm2, ymm8, ymm9, ymm8
    VFMADD231PS ymm3, ymm12, ymm13, ymm12

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk4_lp

    vhaddps ymm0, ymm0, ymm1
    vhaddps ymm2, ymm2, ymm3
    vhaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1

    mov     rax, [rsp + 0]
    vmovups [rax], xmm0
    add     rax, 16
    mov     [rsp + 0], rax

    mov     rax, [rsp + 24]
    add     [rsp + 32], rax
    sub     qword [rsp + 8], 4
    jmp     .row4_lp

.row1_check:
    cmp     qword [rsp + 8], 0
    je      .exit
.row1_lp:
    mov     rax, [rsp + 32]
    lea     rdi, [rax + r15]
    vxorps  ymm0, ymm0, ymm0
    xor     r12d, r12d
    xor     r13d, r13d
    xor     r14d, r14d
    mov     ebp, [rsp + 40]
.blk1_lp:
    PMOVSXBD8 ymm8, xmm8, rax + r13, xmm12
    PMOVSXBD8 ymm9, xmm9, rax + r13 + 8, xmm12
    PMOVSXBD8 ymm10, xmm10, rax + r13 + 16, xmm12
    PMOVSXBD8 ymm11, xmm11, rax + r13 + 24, xmm12
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm11, ymm11
    vmulps    ymm8,  ymm8,  [r11 + r12]
    VFMADD231PS ymm8, ymm9, [r11 + r12 + 32], ymm9
    VFMADD231PS ymm8, ymm10, [r11 + r12 + 64], ymm10
    VFMADD231PS ymm8, ymm11, [r11 + r12 + 96], ymm11
    test    ebp, ebp
    jnz     .s1_f16
    vbroadcastss ymm12, dword [rdi + r14*4]
    jmp     .s1_ok
.s1_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm12, ebx
    CVTPH2PS4 xmm12, xmm13
    VBROADCASTSS_R ymm12, xmm12
.s1_ok:
    VFMADD231PS ymm0, ymm8, ymm12, ymm8

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk1_lp

    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    mov     rax, [rsp + 0]
    vmovss  [rax], xmm0
    add     rax, 4
    mov     [rsp + 0], rax
    mov     rax, [rsp + 16]
    add     [rsp + 32], rax
    dec     qword [rsp + 8]
    jnz     .row1_lp

.exit:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

%if FAST_Q8 == 0
global matmul_detect_vnni
matmul_q8_0_range_any:
    jmp     matmul_q8_0_range

matmul_detect_vnni:                     ; no batched / VNNI kernels with FAST_Q8=0
    mov     dword [rel g_vnni], 0
    xor     eax, eax
    ret
%endif

; ----------------------------------------------------------------------------
; float dot_f32_avx2(const float *a, const float *b, uint64 n) -> xmm0
; rdi = a, rsi = b, rdx = n (multiple of 32, e.g. head_dim = 128)
; ----------------------------------------------------------------------------
dot_f32_avx2:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .red
    vmovups ymm4, [rdi + rax]
    vmovups ymm5, [rdi + rax + 32]
    vmovups ymm6, [rdi + rax + 64]
    vmovups ymm7, [rdi + rax + 96]
    VFMADD231PS ymm0, ymm4, [rsi + rax], ymm4
    VFMADD231PS ymm1, ymm5, [rsi + rax + 32], ymm5
    VFMADD231PS ymm2, ymm6, [rsi + rax + 64], ymm6
    VFMADD231PS ymm3, ymm7, [rsi + rax + 96], ymm7
    add     rax, 128
    jmp     .lp
.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; void saxpy_f32_avx2(float *dst, const float *src, uint64 n, float alpha)
; rdi = dst, rsi = src, rdx = n (multiple of 32, e.g. head_dim = 128), xmm0 = alpha
; dst[i] += alpha * src[i]
; ----------------------------------------------------------------------------
saxpy_f32_avx2:
    VBROADCASTSS_R ymm0, xmm0
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .done
    vmovups ymm1, [rdi + rax]
    vmovups ymm2, [rdi + rax + 32]
    vmovups ymm3, [rdi + rax + 64]
    vmovups ymm4, [rdi + rax + 96]
    VFMADD231PS ymm1, ymm0, [rsi + rax], ymm5
    VFMADD231PS ymm2, ymm0, [rsi + rax + 32], ymm6
    VFMADD231PS ymm3, ymm0, [rsi + rax + 64], ymm7
    VFMADD231PS ymm4, ymm0, [rsi + rax + 96], ymm8
    vmovups [rdi + rax], ymm1
    vmovups [rdi + rax + 32], ymm2
    vmovups [rdi + rax + 64], ymm3
    vmovups [rdi + rax + 96], ymm4
    add     rax, 128
    jmp     .lp
.done:
    ret

%if FAST_Q8
section .rodata
align 32
q8_pack_perm: dd 0, 4, 1, 5, 2, 6, 3, 7
q8_abs_mask:  dd 0x7FFFFFFF
q8_f127:      dd 127.0
q8_inv_127:   dd 0.007874015748031496       ; 1.0f / 127.0f
q8_one16:     dw 1
q8_min_i8:    db -127
%if HAVE_VNNI
%ifndef QWEN35
align 64
vn_idx_lo:    dd 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1
vn_idx_hi:    dd 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3
vn_bias:      dd 0x80808080
%if HAVE_AMX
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
%endif
%endif
%endif
%if AVX1
align 16
q8_one16x8:   times 8 dw 1
q8_min_i8x16: times 16 db -127
%endif
q4_mask0f:    db 0x0F
q4_eight:     db 8
q8_one8:      db 1
align 32
q4k_sh_sc:    dd 0, 2, 4, 6, 8, 10, 12, 14
q4k_sh_m:     dd 16, 18, 20, 22, 24, 26, 28, 30
q4k_dw3:      times 8 dd 3
align 8
q8_xq_ptr:    dq q8_xq                  ; for unit tests (test_q4)
q8_xs_ptr:    dq q8_xs
q8_xsum_ptr:  dq q8_xsum
%endif

%if AVX1
section .rodata
align 16
f16_sign_mask: times 4 dd 0x00008000
f16_magic:     times 4 dd 0x77800000    ; 2^112
%endif

section .bss
alignb 64
g_fp16_scales: resd 1
g_wq4:        resd 1                    ; 0 = Q8_0, 1 = Q4_0, 2 = Q4_K (FAST_Q8 only)
global g_vnni
g_vnni:        resd 1                   ; 1 = batched matmul uses AVX512-VNNI
global g_vnni_off
g_vnni_off:    resd 1                   ; 1 = never use the AVX512-VNNI path
global g_amx
g_amx:         resd 1                   ; 1 = batched matmul uses AMX-INT8
global g_amx_off
g_amx_off:     resd 1                   ; 1 = never use the AMX path
global g_atta_off
g_atta_off:    resd 1                   ; 1 = batched attention without AMX
global g_attn_amx_fn
alignb 8
g_attn_amx_fn: resq 1                   ; attn_amx_group if AMX-BF16, else 0
%if FAST_Q8
alignb 64
q8_xq:        resb Q8_MAX_K
alignb 64
q8_xs:        resb (Q8_MAX_K / 32) * 4
alignb 64
q8_xsum:      resb (Q8_MAX_K / 32) * 4
%ifndef QWEN35
; xq, nc and sx are read at the same offset by the VNNI kernel: their bases
; sit 1 KB apart modulo 4 KB, so those streams never share L1 sets
; whatever Q8B_MAX_N is (a multiple of 4 KB apart cost ~10% at 64 tokens)
alignb 4096
q8b_xq:       resb Q8B_MAX_N * Q8B_XQ_STRIDE
alignb 64
q8b_xs:       resb Q8B_MAX_N * Q8B_XS_STRIDE
%if HAVE_VNNI
alignb 4096
              resb 1024
q8b_nc:       resb Q8B_MAX_N * Q8B_XQ_STRIDE
alignb 4096
              resb 2048
q8b_sx:       resb Q8B_MAX_N * Q8B_XQ_STRIDE
%endif
%if HAVE_AMX
alignb 4096
q8b_xt:       resb (PREFILL_MAX_K / 32) * AMX_XT_BLK  ; [block][tile][kk][16][4]
alignb 64
q8b_sxt:      resb (PREFILL_MAX_K / 32) * AMX_SX_BLK  ; [block][token] fp32
%endif
%endif
%endif
alignb 8
q8b_n:          resq 1                  ; 0 = 1-token matmul, else batch size
q8b_out_stride: resq 1                  ; bytes between tokens' output vectors
