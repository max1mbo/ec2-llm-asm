; ============================================================================
; gpu_model_sm50.asm - Pure x86-64 NASM Qwen3 Dense Inference Orchestrator (SM50)
;                      Targets Quadro K2200 (0xB0C0 / QMDV01_07), zero libc.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "gguf_consts.inc"
%include "nvrm_consts_sm50.inc"

extern g_gpu
extern gpu_init
extern gpu_alloc
extern gpu_submit_compute
extern gpu_wait_u64
extern gpu_fill_qmd_base
extern gpu_dma_copy
extern gg_parse
extern gg_upload
extern gg_layer_tensors
extern gg_weights_size
extern gg_norm_offset
extern gg_output_offset
extern gg_tied_embeddings
extern gg_has_norm, gg_has_bias
extern gg_emb, gg_out
extern sample_temp
extern write_cstr
extern init_rope_freqs
extern sys_openat_ro, sys_fstat, sys_mmap_file, sys_mmap_anon, sys_close
extern sass_kernels_start, sass_kernels_end
extern k_embed_dequant, k_rmsnorm, k_matvec_q8_0, k_matvec_q8_0_4w
extern k_matvec_swiglu_q8_0, k_fused_qk_rope_gqa, k_argmax_p1, k_argmax_p2

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16

%define QMD_SLOT_BYTES      1024
%define MAX_DEC_QMDS        1536
%define SYS_CTRL_BYTES      (0x20000 + MAX_DEC_QMDS * QMD_SLOT_BYTES)

%define GMOD_SYS_CTRL       80
%define GMOD_QMDS_VA        120
%define GMOD_NUM_QMDS_DEC   236
%define GMOD_TAIL_FLAG_VA   272

section .bss
alignb 64
global g_ctx
g_ctx:          resb CTX_SIZE
alignb 64
global g_gmod
g_gmod:         resb 512
global kv_fp16
kv_fp16:        resd 1
global pp_serial
pp_serial:      resd 1

vram_code:      resq 1
vram_weights:   resq 1
vram_fnorm:     resq 1
vram_output:    resq 1
vram_cos:       resq 1
vram_sin:       resq 1
vram_kcache:    resq 1
vram_vcache:    resq 1
vram_x:         resq 1
vram_xb:        resq 1
vram_xb2:       resq 1
vram_q:         resq 1
vram_k:         resq 1
vram_v:         resq 1
vram_att:       resq 1
vram_hb:        resq 1
vram_logits:    resq 1
vram_argmax:    resq 1
stage_va:       resq 1
pb_dec_dwords:  resd 1

section .rodata
align 4
f_one:          dd 0x3f800000
msg_greedy:     db "[sm50] only greedy decoding is supported (--temp 0)", 10, 0
msg_shape:      db "[sm50] unsupported model shape: needs head_dim=128, Q/K norms, no bias, and dimensions that are multiples of 256", 10, 0
msg_quant:      db "[sm50] unsupported quantization: every matrix must be Q8_0", 10, 0
msg_nomem:      db "[sm50] out of VRAM: use a smaller model or a lower --max-seq", 10, 0

section .text
global gpu_model_init
global gpu_forward
global gpu_prefill_batch

; Helper: alloc_vram(rdi = bytes) -> rax = vram_va (0 on fail)
alloc_vram:
    add     rdi, 0xfff
    and     rdi, ~0xfff
    xor     esi, esi
    jmp     gpu_alloc

; Helper: add_qmd(rsi = kernel_sym, r8d = regs, r9d = shmem, eax = grid_x, edx = block_x)
; Returns rdi = qmd_ptr (cbuf0 at rdi + 0x100), advances GMOD_NUM_QMDS_DEC and appends to pb_dec.
add_qmd:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, eax                   ; grid_x
    mov     r13d, edx                   ; block_x

    lea     rbx, [rel g_gmod]
    mov     ecx, [rbx + GMOD_NUM_QMDS_DEC]
    inc     dword [rbx + GMOD_NUM_QMDS_DEC]
    imul    r14, rcx, QMD_SLOT_BYTES
    add     r14, [rbx + GMOD_QMDS_VA]   ; r14 = qmd_ptr

    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [rel vram_code]        ; prog_va
    mov     rdi, r14
    mov     rdx, 4096
    lea     rcx, [r14 + 0x100]
    call    gpu_fill_qmd_base

    mov     [r14 + 12*4], r12d
    shl     r13d, 16
    or      r13d, QMD1_VER_BYTE
    mov     [r14 + 18*4], r13d

    ; Append SEND_PCAS_A + SEND_SIGNALING_PCAS_B(3) + WAIT_FOR_IDLE to pb_dec
    mov     r15, [rbx + GMOD_SYS_CTRL]
    add     r15, 0x1000                 ; pb_dec_va
    mov     ecx, [rel pb_dec_dwords]
    mov     dword [r15 + rcx*4], NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, r14
    shr     rax, 8
    mov     [r15 + rcx*4], eax
    inc     ecx
    mov     dword [r15 + rcx*4], NVM_HDR(1, NVB0C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r15 + rcx*4], 3
    inc     ecx
    mov     dword [r15 + rcx*4], NVM_HDR(1, NVC7C0_WAIT_FOR_IDLE, 1)
    inc     ecx
    mov     dword [r15 + rcx*4], 0
    inc     ecx
    mov     dword [r15 + rcx*4], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r15 + rcx*4], NVC7C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     [rel pb_dec_dwords], ecx

    mov     rdi, r14
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; gpu_model_init(rdi = model_path, rsi = max_seq, edx = gpu_idx) -> rax = 0 or <0
; ============================================================================
gpu_model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 168
    mov     r12, rdi                    ; path
    mov     r13, rsi                    ; max_seq
    mov     r14d, edx                   ; gpu_idx

    mov     dword [rel pp_serial], 1
    mov     dword [rel kv_fp16], 0

    lea     rsi, [rel msg_greedy]
    cmp     dword [rel sample_temp], 0
    jne     .err_unsupported

    ; 1. Open and mmap GGUF model
    mov     rdi, r12
    call    sys_openat_ro
    test    rax, rax
    js      .err_open
    mov     ebp, eax                    ; fd
    mov     edi, ebp
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .err_open
    mov     r15, [rsp + STAT_ST_SIZE]   ; file_size
    mov     rdi, r15
    mov     esi, ebp
    call    sys_mmap_file
    test    rax, rax
    js      .err_open
    lea     rbx, [rel g_ctx]
    mov     [rbx + CTX_MMAP_BASE], rax
    mov     [rbx + CTX_MMAP_SIZE], r15
    mov     edi, ebp
    call    sys_close

    mov     rdi, [rbx + CTX_MMAP_BASE]
    mov     rsi, [rbx + CTX_MMAP_SIZE]
    call    gg_parse
    test    eax, eax
    jnz     .err_hdr

    ; What the kernels can run; anything else would decode to garbage
    lea     rsi, [rel msg_shape]
    cmp     qword [rbx + CTX_HEAD_DIM], 128
    jne     .err_unsupported
    cmp     byte [rel gg_has_norm], 0
    je      .err_unsupported
    cmp     byte [rel gg_has_bias], 0
    jne     .err_unsupported
    test    dword [rbx + CTX_DIM], 255
    jnz     .err_unsupported
    test    dword [rbx + CTX_Q_DIM], 255
    jnz     .err_unsupported
    test    dword [rbx + CTX_HIDDEN_DIM], 255
    jnz     .err_unsupported
    test    dword [rbx + CTX_VOCAB_SIZE], 3
    jnz     .err_unsupported
    lea     rsi, [rel msg_quant]
    cmp     dword [rel gg_emb + gt.type], GGML_Q8_0
    jne     .err_unsupported
    cmp     byte [rel gg_tied_embeddings], 0
    jne     .tied
    cmp     dword [rel gg_out + gt.type], GGML_Q8_0
    jne     .err_unsupported
.tied:
    lea     rdi, [rel gg_layer_tensors + GG_Q * gt_size]
    mov     rcx, [rbx + CTX_N_LAYERS]
.chk_layer:
    xor     eax, eax
.chk_mat:
    cmp     dword [rdi + rax + gt.type], GGML_Q8_0
    jne     .err_unsupported
    add     eax, gt_size
    cmp     eax, (GG_DOWN - GG_Q + 1) * gt_size
    jb      .chk_mat
    add     rdi, GG_LAYER_SLOTS * gt_size
    dec     rcx
    jnz     .chk_layer

    test    r13, r13
    jz      .keep_seq
    cmp     r13, [rbx + CTX_MAX_SEQ]
    jae     .keep_seq
    mov     [rbx + CTX_MAX_SEQ], r13
.keep_seq:

    ; 2. Initialize Quadro K2200 (SM50)
    mov     edi, r14d
    call    gpu_init
    test    rax, rax
    js      .err_gpu

    ; 3. Upload SASS kernels
    lea     rdi, [rel sass_kernels_end]
    lea     rax, [rel sass_kernels_start]
    sub     rdi, rax
    mov     r12, rdi
    add     rdi, 0xfff
    and     rdi, ~0xfff
    mov     esi, (GPU_ALLOC_CPU | GPU_ALLOC_WC | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rel vram_code], rax
    mov     rdi, rax
    lea     rsi, [rel sass_kernels_start]
    mov     rcx, r12
    rep     movsb
    sfence

    ; Staging sysmem buffer (16 MiB) for weights & cos/sin (WC so CPU writes bypass WB cache)
    mov     rdi, (16 << 20)
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rel stage_va], rax

    ; 4. Sysmem control buffer
    mov     rdi, SYS_CTRL_BYTES
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    lea     rbp, [rel g_gmod]
    mov     [rbp + GMOD_SYS_CTRL], rax
    lea     rcx, [rax + 0x100]
    mov     [rbp + GMOD_TAIL_FLAG_VA], rcx
    lea     rcx, [rax + 0x20000]
    mov     [rbp + GMOD_QMDS_VA], rcx
    mov     dword [rbp + GMOD_NUM_QMDS_DEC], 0

    ; 5. Upload GGUF weights
    mov     rdi, [rel gg_weights_size]
    call    alloc_vram
    test    rax, rax
    jz      .err_alloc
    mov     [rel vram_weights], rax
    mov     rcx, [rel gg_norm_offset]
    add     rcx, rax
    mov     [rel vram_fnorm], rcx
    mov     rcx, [rel gg_output_offset]
    add     rcx, rax
    mov     [rel vram_output], rcx
    mov     rdi, rax
    mov     rsi, [rel stage_va]
    xor     edx, edx
    call    gg_upload

    ; 6. Allocate activation & KV cache buffers in VRAM
    mov     rdi, [rbx + CTX_DIM]
    shl     rdi, 2
    mov     r12, rdi
    call    alloc_vram
    test    rax, rax
    jz      .err_alloc
    mov     [rel vram_x], rax
    mov     rdi, r12
    call    alloc_vram
    test    rax, rax
    jz      .err_alloc
    mov     [rel vram_xb], rax
    mov     rdi, r12
    call    alloc_vram
    test    rax, rax
    jz      .err_alloc
    mov     [rel vram_xb2], rax
    mov     rdi, [rbx + CTX_Q_DIM]
    shl     rdi, 2
    call    alloc_vram
    test    rax, rax
    jz      .err_alloc
    mov     [rel vram_att], rax

    mov     rdi, [rbx + CTX_Q_DIM]
    shl     rdi, 2
    call    alloc_vram
    test    rax, rax
    jz      .err_alloc
    mov     [rel vram_q], rax

    mov     rdi, [rbx + CTX_KV_DIM]
    shl     rdi, 2
    mov     r12, rdi
    call    alloc_vram
    test    rax, rax
    jz      .err_alloc
    mov     [rel vram_k], rax
    mov     rdi, r12
    call    alloc_vram
    test    rax, rax
    jz      .err_alloc
    mov     [rel vram_v], rax

    mov     rdi, [rbx + CTX_HIDDEN_DIM]
    shl     rdi, 2
    call    alloc_vram
    test    rax, rax
    jz      .err_alloc
    mov     [rel vram_hb], rax

    mov     rdi, [rbx + CTX_VOCAB_SIZE]
    shl     rdi, 2
    call    alloc_vram
    test    rax, rax
    jz      .err_alloc
    mov     [rel vram_logits], rax

    mov     rdi, 4096
    call    alloc_vram
    test    rax, rax
    jz      .err_alloc
    mov     [rel vram_argmax], rax

    ; KV cache: n_layers * n_kv_heads * max_seq * head_dim * 4
    mov     rax, [rbx + CTX_N_LAYERS]
    imul    rax, [rbx + CTX_KV_DIM]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2
    mov     r12, rax
    mov     rdi, rax
    call    alloc_vram
    test    rax, rax
    jz      .err_alloc
    mov     [rel vram_kcache], rax
    mov     rdi, r12
    call    alloc_vram
    test    rax, rax
    jz      .err_alloc
    mov     [rel vram_vcache], rax

    ; 7. Host arena (prompt, gen, inv_freq, cos, sin) + RoPE tables [max_seq, head_dim/2]
    mov     rdi, [rbx + CTX_MAX_SEQ]
    lea     rdi, [rdi*8 + 4096]
    mov     [rbx + CTX_ARENA_SIZE], rdi
    call    sys_mmap_anon
    test    rax, rax
    js      .err_alloc
    mov     [rbx + CTX_ARENA_BASE], rax
    mov     [rbx + CTX_BUF_PROMPT], rax
    mov     rcx, [rbx + CTX_MAX_SEQ]
    lea     rax, [rax + rcx*4]
    mov     [rbx + CTX_BUF_GEN], rax
    lea     rax, [rax + rcx*4 + 63]
    and     rax, -64
    mov     [rbx + CTX_BUF_INV_FREQ], rax
    lea     rcx, [rax + 1024]
    mov     [rbx + CTX_BUF_COS], rcx
    lea     rcx, [rax + 2048]
    mov     [rbx + CTX_BUF_SIN], rcx
    mov     rdi, rax
    mov     rsi, [rbx + CTX_HEAD_DIM]
    movss   xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs

    mov     r12, [rbx + CTX_HEAD_DIM]
    shr     r12, 1                      ; half_dim
    mov     r13, [rbx + CTX_MAX_SEQ]
    imul    r13, r12
    shl     r13, 2                      ; table_bytes
    mov     rdi, r13
    shl     rdi, 1
    add     rdi, 0xfff
    and     rdi, ~0xfff
    mov     esi, (GPU_ALLOC_CPU | GPU_ALLOC_WC | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rel vram_cos], rax
    lea     rcx, [rax + r13]
    mov     [rel vram_sin], rcx

    mov     r14, rax
    lea     r15, [r14 + r13]
    xor     ecx, ecx                    ; pos
.rope_pos:
    cmp     rcx, [rbx + CTX_MAX_SEQ]
    jae     .rope_up
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    xor     r8d, r8d                    ; i = 0..half_dim-1
.rope_dim:
    cmp     r8, r12
    jae     .rope_next_pos
    mov     rax, rcx
    imul    rax, r12
    add     rax, r8
    mov     [rsp], rcx
    fild    qword [rsp]
    fld     qword [rdx + r8*8]
    fmulp   st1, st0
    fsincos
    fstp    dword [r14 + rax*4]         ; cos
    fstp    dword [r15 + rax*4]         ; sin
    inc     r8
    jmp     .rope_dim
.rope_next_pos:
    inc     rcx
    jmp     .rope_pos
.rope_up:
    sfence

    ; 8. Initialize pb_dec header (INV_SHADER_CACHES_NO_WFI) and bake decode QMDs
    mov     r8, [rbp + GMOD_SYS_CTRL]
    add     r8, 0x1000
    mov     dword [r8], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [r8 + 4], NVC7C0_INV_ALL_CACHES_VAL
    mov     dword [rel pb_dec_dwords], 2

    ; QMD 0: k_embed_dequant
    lea     rsi, [rel k_embed_dequant]
    mov     r8d, 16
    mov     r9d, 0x400
    mov     eax, [rbx + CTX_DIM]
    add     eax, 255
    shr     eax, 8
    mov     edx, 256
    call    add_qmd
    mov     rax, [rel vram_weights]
    mov     [rdi + 0x100 + 0x140], rax
    mov     rax, [rel vram_x]
    mov     [rdi + 0x100 + 0x148], rax
    mov     rax, [rbp + GMOD_SYS_CTRL]
    mov     [rdi + 0x100 + 0x150], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdi + 0x100 + 0x158], eax
    mov     edx, eax
    shr     edx, 4
    add     eax, edx
    mov     [rdi + 0x100 + 0x15c], eax

    ; Per-layer QMDs
    xor     r15d, r15d                  ; layer l
.layer_lp:
    cmp     r15, [rbx + CTX_N_LAYERS]
    jae     .layers_done
    imul    r12, r15, GG_LAYER_SLOTS * gt_size
    lea     r13, [rel gg_layer_tensors]
    add     r13, r12                    ; r13 = layer l tensor table

    ; Input RMSNorm: xb = rmsnorm(x, in_norm)
    lea     rsi, [rel k_rmsnorm]
    mov     r8d, 24
    mov     r9d, 0x400
    mov     eax, 1
    mov     edx, 256
    call    add_qmd
    mov     rax, [rel vram_xb]
    mov     [rdi + 0x100 + 0x140], rax
    mov     rax, [rel vram_x]
    mov     [rdi + 0x100 + 0x148], rax
    mov     rax, [r13 + GG_IN * gt_size + gt.dst]
    add     rax, [rel vram_weights]
    mov     [rdi + 0x100 + 0x150], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdi + 0x100 + 0x158], eax
    mov     edx, [rbx + CTX_RMS_EPS]
    mov     [rdi + 0x100 + 0x15c], edx
    cvtsi2ss xmm0, eax
    movss   xmm1, [rel f_one]
    divss   xmm1, xmm0
    movss   [rdi + 0x100 + 0x160], xmm1

    ; Q, K, V matvecs
    mov     r14, r13
    add     r14, GG_Q * gt_size
    mov     rax, [rel vram_q]
    call    emit_matvec_gt
    mov     r14, r13
    add     r14, GG_K * gt_size
    mov     rax, [rel vram_k]
    call    emit_matvec_gt
    mov     r14, r13
    add     r14, GG_V * gt_size
    mov     rax, [rel vram_v]
    call    emit_matvec_gt

    ; k_fused_qk_rope_gqa
    lea     rsi, [rel k_fused_qk_rope_gqa]
    mov     r8d, 32
    mov     r9d, 0x2800
    mov     eax, [rbx + CTX_N_HEADS]
    mov     edx, 512
    call    add_qmd
    mov     rax, [rel vram_att]
    mov     [rdi + 0x100 + 0x140], rax
    mov     rax, [rel vram_q]
    mov     [rdi + 0x100 + 0x148], rax
    mov     rax, [rel vram_k]
    mov     [rdi + 0x100 + 0x150], rax
    mov     rax, [rel vram_v]
    mov     [rdi + 0x100 + 0x158], rax
    mov     rax, [r13 + GG_QN * gt_size + gt.dst]
    test    rax, rax
    jz      .no_qn_va
    add     rax, [rel vram_weights]
.no_qn_va:
    mov     [rdi + 0x100 + 0x160], rax
    mov     rax, [r13 + GG_KN * gt_size + gt.dst]
    test    rax, rax
    jz      .no_kn_va
    add     rax, [rel vram_weights]
.no_kn_va:
    mov     [rdi + 0x100 + 0x168], rax
    ; kv_head_stride = max_seq * head_dim * 4
    mov     rcx, [rbx + CTX_MAX_SEQ]
    imul    rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    mov     [rdi + 0x100 + 0x198], ecx
    ; layer cache base = vram_kcache + l * kv_head_stride * n_kv_heads
    mov     rax, rcx
    imul    rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, r15
    mov     rdx, [rel vram_kcache]
    add     rdx, rax
    mov     [rdi + 0x100 + 0x170], rdx
    mov     rdx, [rel vram_vcache]
    add     rdx, rax
    mov     [rdi + 0x100 + 0x178], rdx
    mov     rax, [rel vram_cos]
    mov     [rdi + 0x100 + 0x180], rax
    mov     rax, [rel vram_sin]
    mov     [rdi + 0x100 + 0x188], rax
    mov     rax, [rbp + GMOD_SYS_CTRL]
    mov     [rdi + 0x100 + 0x190], rax
    ; gqa_group, gqa_recip = ceil(65536 / gqa_group)
    mov     eax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     dword [rbx + CTX_N_KV_HEADS]
    mov     [rdi + 0x100 + 0x1ac], eax
    mov     ecx, [rdi + 0x100 + 0x1ac]
    lea     eax, [ecx - 1 + 65536]
    xor     edx, edx
    div     ecx
    mov     [rdi + 0x100 + 0x19c], eax
    ; att_scale = 1/sqrt(head_dim), inv_head_dim = 1/head_dim
    mov     eax, [rbx + CTX_HEAD_DIM]
    cvtsi2ss xmm0, eax
    movss   xmm1, [rel f_one]
    divss   xmm1, xmm0
    movss   [rdi + 0x100 + 0x1a8], xmm1
    sqrtss  xmm0, xmm0
    movss   xmm1, [rel f_one]
    divss   xmm1, xmm0
    movss   [rdi + 0x100 + 0x1a0], xmm1
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdi + 0x100 + 0x1a4], eax
    xor     eax, eax
    cmp     qword [r13 + GG_QN * gt_size + gt.dst], 0
    setne   al
    mov     [rdi + 0x100 + 0x1b0], eax

    ; O proj: x += W_o * att (add_res=1)
    mov     r14, r13
    add     r14, GG_O * gt_size
    mov     rax, [rel vram_x]
    mov     rcx, [rel vram_att]
    mov     r8d, 1
    call    emit_matvec_gt_full

    ; Post-attn RMSNorm: xb = rmsnorm(x, post_norm)
    lea     rsi, [rel k_rmsnorm]
    mov     r8d, 24
    mov     r9d, 0x400
    mov     eax, 1
    mov     edx, 256
    call    add_qmd
    mov     rax, [rel vram_xb]
    mov     [rdi + 0x100 + 0x140], rax
    mov     rax, [rel vram_x]
    mov     [rdi + 0x100 + 0x148], rax
    mov     rax, [r13 + GG_POST * gt_size + gt.dst]
    add     rax, [rel vram_weights]
    mov     [rdi + 0x100 + 0x150], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdi + 0x100 + 0x158], eax
    mov     edx, [rbx + CTX_RMS_EPS]
    mov     [rdi + 0x100 + 0x15c], edx
    cvtsi2ss xmm0, eax
    movss   xmm1, [rel f_one]
    divss   xmm1, xmm0
    movss   [rdi + 0x100 + 0x160], xmm1

    ; Fused SwiGLU: hb = silu(W_gate * xb) * (W_up * xb)
    lea     rsi, [rel k_matvec_swiglu_q8_0]
    mov     r8d, 32
    mov     r9d, 0x400
    mov     eax, [r13 + GG_GATE * gt_size + gt.rows]
    add     eax, 3
    shr     eax, 2
    mov     edx, 128
    call    add_qmd
    mov     rax, [rel vram_hb]
    mov     [rdi + 0x100 + 0x140], rax
    mov     rax, [r13 + GG_GATE * gt_size + gt.dst]
    add     rax, [rel vram_weights]
    mov     [rdi + 0x100 + 0x148], rax
    mov     rax, [rel vram_xb]
    mov     [rdi + 0x100 + 0x150], rax
    mov     eax, [r13 + GG_GATE * gt_size + gt.rows]
    mov     [rdi + 0x100 + 0x158], eax
    mov     eax, [r13 + GG_GATE * gt_size + gt.cols]
    mov     [rdi + 0x100 + 0x15c], eax
    mov     eax, [r13 + GG_GATE * gt_size + gt.dst_stride]
    mov     [rdi + 0x100 + 0x160], eax
    mov     dword [rdi + 0x100 + 0x164], 0
    mov     rax, [r13 + GG_UP * gt_size + gt.dst]
    add     rax, [rel vram_weights]
    mov     [rdi + 0x100 + 0x168], rax

    ; Down proj: x += W_down * hb (add_res=1)
    mov     r14, r13
    add     r14, GG_DOWN * gt_size
    mov     rax, [rel vram_x]
    mov     rcx, [rel vram_hb]
    mov     r8d, 1
    call    emit_matvec_gt_full

    inc     r15
    jmp     .layer_lp

.layers_done:
    ; Final RMSNorm: xb = rmsnorm(x, fnorm)
    lea     rsi, [rel k_rmsnorm]
    mov     r8d, 24
    mov     r9d, 0x400
    mov     eax, 1
    mov     edx, 256
    call    add_qmd
    mov     rax, [rel vram_xb]
    mov     [rdi + 0x100 + 0x140], rax
    mov     rax, [rel vram_x]
    mov     [rdi + 0x100 + 0x148], rax
    mov     rax, [rel vram_fnorm]
    mov     [rdi + 0x100 + 0x150], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdi + 0x100 + 0x158], eax
    mov     edx, [rbx + CTX_RMS_EPS]
    mov     [rdi + 0x100 + 0x15c], edx
    cvtsi2ss xmm0, eax
    movss   xmm1, [rel f_one]
    divss   xmm1, xmm0
    movss   [rdi + 0x100 + 0x160], xmm1

    ; LM head: logits = W_out * xb (4 warps/row if K % 1024 == 0, else 1 warp/row)
    mov     eax, [rbx + CTX_DIM]
    test    eax, 1023
    jnz     .lm_1w
    lea     rsi, [rel k_matvec_q8_0_4w]
    mov     r8d, 32
    mov     r9d, 0x400
    mov     eax, [rbx + CTX_VOCAB_SIZE]
    mov     edx, 128
    call    add_qmd
    jmp     .lm_args
.lm_1w:
    lea     rsi, [rel k_matvec_q8_0]
    mov     r8d, 32
    mov     r9d, 0x400
    mov     eax, [rbx + CTX_VOCAB_SIZE]
    add     eax, 3
    shr     eax, 2
    mov     edx, 128
    call    add_qmd
.lm_args:
    mov     rax, [rel vram_logits]
    mov     [rdi + 0x100 + 0x140], rax
    mov     rax, [rel vram_output]
    mov     [rdi + 0x100 + 0x148], rax
    mov     rax, [rel vram_xb]
    mov     [rdi + 0x100 + 0x150], rax
    mov     eax, [rbx + CTX_VOCAB_SIZE]
    mov     [rdi + 0x100 + 0x158], eax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdi + 0x100 + 0x15c], eax
    mov     edx, eax
    shr     edx, 4
    add     eax, edx
    mov     [rdi + 0x100 + 0x160], eax
    mov     dword [rdi + 0x100 + 0x164], 0

    ; Argmax pass 1
    lea     rsi, [rel k_argmax_p1]
    mov     r8d, 16
    mov     r9d, 0x400
    mov     eax, 64
    mov     edx, 256
    call    add_qmd
    mov     rax, [rel vram_logits]
    mov     [rdi + 0x100 + 0x140], rax
    mov     rax, [rel vram_argmax]
    mov     [rdi + 0x100 + 0x148], rax
    mov     eax, [rbx + CTX_VOCAB_SIZE]
    mov     [rdi + 0x100 + 0x150], eax

    ; Argmax pass 2 (tail QMD: RELEASE0 writes u32(1) to GMOD_TAIL_FLAG_VA)
    lea     rsi, [rel k_argmax_p2]
    mov     r8d, 16
    mov     r9d, 0x400
    mov     eax, 1
    mov     edx, 32
    call    add_qmd
    mov     rax, [rel vram_argmax]
    mov     [rdi + 0x100 + 0x140], rax
    mov     rax, [rbp + GMOD_SYS_CTRL]
    mov     [rdi + 0x100 + 0x148], rax
    or      dword [rdi + 6*4], (1 << 10)
    mov     rax, [rbp + GMOD_TAIL_FLAG_VA]
    mov     [rdi + 23*4], eax
    shr     rax, 32
    and     eax, 0xff
    or      eax, 0x80000000
    mov     [rdi + 24*4], eax
    mov     dword [rdi + 25*4], 1

    xor     eax, eax
    jmp     .ret

.err_open:  mov rax, -1
            jmp .ret
.err_hdr:   mov rax, -2
            jmp .ret
.err_gpu:   mov rax, -3
            jmp .ret
.err_unsupported:
            mov edi, 2
            call write_cstr
            mov rax, -5
            jmp .ret
.err_alloc: mov edi, 2
            lea rsi, [rel msg_nomem]
            call write_cstr
            mov rax, -4
.ret:
    add     rsp, 168
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; emit_matvec_gt(rax = y_va, r14 = gt_ptr) using x = vram_xb, add_res = 0
emit_matvec_gt:
    mov     rcx, [rel vram_xb]
    xor     r8d, r8d
; emit_matvec_gt_full(rax = y_va, rcx = x_va, r14 = gt_ptr, r8d = add_res)
emit_matvec_gt_full:
    push    rax
    push    rcx
    push    r8
    lea     rsi, [rel k_matvec_q8_0]
    mov     r8d, 32
    mov     r9d, 0x400
    mov     eax, [r14 + gt.rows]
    add     eax, 3
    shr     eax, 2
    mov     edx, 128
    call    add_qmd
    pop     r8
    pop     rcx
    pop     rax
    mov     [rdi + 0x100 + 0x140], rax
    mov     rax, [r14 + gt.dst]
    add     rax, [rel vram_weights]
    mov     [rdi + 0x100 + 0x148], rax
    mov     [rdi + 0x100 + 0x150], rcx
    mov     eax, [r14 + gt.rows]
    mov     [rdi + 0x100 + 0x158], eax
    mov     eax, [r14 + gt.cols]
    mov     [rdi + 0x100 + 0x15c], eax
    mov     eax, [r14 + gt.dst_stride]
    mov     [rdi + 0x100 + 0x160], eax
    mov     [rdi + 0x100 + 0x164], r8d
    ret

; ============================================================================
; gpu_forward(edi = token_id, esi = pos) -> eax = next_token_id
; ============================================================================
gpu_forward:
    push    rbx
    lea     rbx, [rel g_gmod]
    mov     rax, [rbx + GMOD_SYS_CTRL]
    mov     [rax], edi                  ; state[0] = token_id
    mov     [rax + 4], esi              ; state[1] = pos
    mov     rcx, [rbx + GMOD_TAIL_FLAG_VA]
    mov     qword [rcx], 0
    sfence

    lea     rdi, [rax + 0x1000]
    mov     esi, [rel pb_dec_dwords]
    call    gpu_submit_compute

    mov     rdi, [rbx + GMOD_TAIL_FLAG_VA]
    mov     rsi, 1
    call    gpu_wait_u64

    mov     rax, [rbx + GMOD_SYS_CTRL]
    mov     eax, [rax + 8]              ; state[2] = next_token
    pop     rbx
    ret

; ============================================================================
; gpu_prefill_batch(rdi = tokens_ptr, esi = n_tokens, edx = start_pos) -> eax
; ============================================================================
gpu_prefill_batch:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12, rdi
    mov     r13d, esi
    mov     r14d, edx
    xor     ebx, ebx
.pp_lp:
    cmp     ebx, r13d
    jae     .pp_done
    mov     edi, [r12 + rbx*4]
    lea     esi, [r14d + ebx]
    call    gpu_forward
    inc     ebx
    jmp     .pp_lp
.pp_done:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
