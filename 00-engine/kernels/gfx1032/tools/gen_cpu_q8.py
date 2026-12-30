#!/usr/bin/env python3
"""gen_cpu_q8.py - write cpu_q8_kernels.inc: the int8 (Q8_K-style activation) row
kernels of cm_batch (cpu_moe.asm).

Direct 1..4-token kernels (used when an expert has nq <= 4 tokens):
  iq4_row{n}q(rsi = IQ4_XS row of 2048, r9 -> 4 int8 x ptrs [+0], 4 f32 xd ptrs [+32])
  q4k_row{n}q(rsi = Q4_K row of 512, r9 -> 4 int8 h ptrs [+0], 4 f32 hd ptrs [+32], 4 i16 hbs ptrs [+64])
  Both keep rbx, rbp, r12..r15 and jump to cb_red4 (ymm6..9 -> xmm0..3).

Decode-once-per-row kernels (used when an expert has nq > 4 tokens):
  iq4_decode_row(rsi = IQ4_XS row [1088 B], rdi = dst [4256 B, 32B aligned])
      Interleaved layout: [w_sgn (32B), w_abs (32B)] per sub-block (one 64B line!),
      w_sc[64] i16 at +4096, w_d[8] f32 at +4224.
  iq4_dec_row8q(rsi = decoded, r9 -> 8 xq ptrs [+0] + 8 xd ptrs [+64], r8 = &cb_G[q][col])
      Writes 8 floats at stride 4096 using bit-exact 4-wide SSE transpose reduction.
  iq4_dec_row{1..4}q(rsi = decoded, r9 -> 4 xq ptrs [+0] + 4 xd ptrs [+32]) -> xmm0..3 via cb_red4
  q4k_decode_row(rsi = Q4_K row [288 B], rdi = dst [640 B, 32B aligned])
  q4k_dec_row8q(rsi = decoded, r9 = &cb_hq[q], rdx = &cb_hd[q], rcx = &cb_hbs[q], r8 = &cb_Y[q][col])
      Fully unrolled 2-block kernel with contiguous hq/hd/hbs (zero pointer tables),
      writes 8 floats at stride 8192 using bit-exact 4-wide SSE transpose reduction.
  q4k_dec_row{1..4}q(rsi = decoded, r9 = &cb_hq[q], rdx = &cb_hd[q], rcx = &cb_hbs[q]) -> xmm0..3
"""
T4 = ["rdi", "rdx", "rcx", "rax"]
D4 = ["r12", "r13", "r14", "r15"]
T8 = ["rdi", "rdx", "rcx", "rax", "r10", "r11", "r12", "r13"]
o = []
a = o.append


def prologue4(frame, d_off="32"):
    a("    push    rbx\n    push    r12\n    push    r13\n    push    r14\n    push    r15")
    if frame:
        a(f"    sub     rsp, {frame}")
    for i in range(4):
        a(f"    mov     {T4[i]}, [r9 + {8 * i}]")
        a(f"    mov     {D4[i]}, [r9 + {d_off} + {8 * i}]")
    for i in range(4):
        a(f"    vxorps  ymm{6 + i}, ymm{6 + i}, ymm{6 + i}")


def epilogue4(frame, nt, rowb):
    a(f"    add     rsi, {rowb}")
    for i in range(nt):
        a(f"    add     {T4[i]}, 256\n    add     {D4[i]}, 4")
    a("    dec     r8d\n    jnz     .blk")
    if frame:
        a(f"    add     rsp, {frame}")
    a("    pop     r15\n    pop     r14\n    pop     r13\n    pop     r12\n    pop     rbx")
    a("    jmp     cb_red4\n")


def emit_transpose_store4(facc_base, dst_reg, stride_sym, base_t):
    """Bit-exact 4-wide horizontal reduction of 4 YMM accumulators at [rsp + facc_base + 32*0..3]
    matching (a0+a1)+(a2+a3) order of cb_red4, storing 4 scalars at [dst_reg + stride*(base_t+0..3)]."""
    for i in range(4):
        a(f"    vmovaps ymm{i}, [rsp + {facc_base + 32 * i}]")
        a(f"    vextractf128 xmm{4 + i}, ymm{i}, 1")
        a(f"    vaddps  xmm{i}, xmm{i}, xmm{4 + i}")
    a("""    vunpcklps xmm4, xmm0, xmm1
    vunpckhps xmm5, xmm0, xmm1
    vunpcklps xmm6, xmm2, xmm3
    vunpckhps xmm7, xmm2, xmm3
    vshufps xmm0, xmm4, xmm6, 0x44
    vshufps xmm1, xmm4, xmm6, 0xEE
    vaddps  xmm0, xmm0, xmm1
    vshufps xmm2, xmm5, xmm7, 0x44
    vshufps xmm3, xmm5, xmm7, 0xEE
    vaddps  xmm2, xmm2, xmm3
    vaddps  xmm0, xmm0, xmm2""")
    a(f"    vmovss  [{dst_reg} + {stride_sym} * {base_t}], xmm0")
    for k in range(1, 4):
        a(f"    vpextrd [{dst_reg} + {stride_sym} * {base_t + k}], xmm0, {k}")


def iq4(nt):
    a(f"iq4_row{nt}q:")
    prologue4(48, "32")
    a("    vbroadcasti128 ymm13, [iq4_lut]\n    vmovdqa ymm12, [nib_mask32]\n    mov     r8d, 8\n.blk:")
    a("    prefetcht0 [rsi + PF_DIST]\n    prefetcht0 [rsi + PF_DIST + 64]\n    prefetcht0 [rsi + PF_DIST + 128]")
    a("    movzx   r9d, word [rsi + 2]\n    mov     r10d, [rsi + 4]")
    for ib in range(8):
        a(f"""    mov     r11d, r10d
    shr     r11d, {4 * ib}
    and     r11d, 15
    mov     ebx, r9d
    shr     ebx, {2 * ib}
    and     ebx, 3
    shl     ebx, 4
    or      r11d, ebx
    sub     r11d, 32
    mov     [rsp + {4 * ib}], r11d""")
    for t in range(nt):
        a(f"    vpxor   ymm{2 + t}, ymm{2 + t}, ymm{2 + t}")
    for ib in range(8):
        a(f"""    vmovdqu xmm0, [rsi + {8 + 16 * ib}]
    vpsrlw  xmm1, xmm0, 4
    vinserti128 ymm0, ymm0, xmm1, 1
    vpand   ymm0, ymm0, ymm12
    vpshufb ymm10, ymm13, ymm0
    vpabsb  ymm11, ymm10
    vpbroadcastw ymm14, [rsp + {4 * ib}]""")
        for t in range(nt):
            a(f"""    vmovdqu ymm0, [{T4[t]} + {32 * ib}]
    vpsignb ymm0, ymm0, ymm10
    vpmaddubsw ymm0, ymm11, ymm0
    vpmaddwd ymm0, ymm0, ymm14
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm0""")
    a("    movzx   r10d, word [rsi]\n    vmovd   xmm0, r10d\n    vcvtph2ps xmm0, xmm0")
    for t in range(nt):
        a(f"""    vmulss  xmm1, xmm0, [{D4[t]}]
    vbroadcastss ymm1, xmm1
    vcvtdq2ps ymm{2 + t}, ymm{2 + t}
    vfmadd231ps ymm{6 + t}, ymm{2 + t}, ymm1""")
    epilogue4(48, nt, 136)


def q4k(nt):
    a(f"q4k_row{nt}q:")
    prologue4(88, "32")
    a("    vmovdqu ymm0, [r9 + 64]\n    vmovdqu [rsp + 48], ymm0")
    a("    vmovdqa ymm12, [nib_mask32]\n    mov     r8d, 2\n.blk:")
    a("    prefetcht0 [rsi + PF_DIST]\n    prefetcht0 [rsi + PF_DIST + 64]\n    prefetcht0 [rsi + PF_DIST + 128]")
    for j in range(8):
        if j < 4:
            a(f"""    movzx   r10d, byte [rsi + {4 + j}]
    and     r10d, 63
    movzx   r11d, byte [rsi + {8 + j}]
    and     r11d, 63""")
        else:
            a(f"""    movzx   r10d, byte [rsi + {8 + j}]
    mov     r11d, r10d
    and     r10d, 15
    shr     r11d, 4
    movzx   ebx, byte [rsi + {j}]
    shr     ebx, 6
    shl     ebx, 4
    or      r10d, ebx
    movzx   ebx, byte [rsi + {4 + j}]
    shr     ebx, 6
    shl     ebx, 4
    or      r11d, ebx""")
        a(f"    mov     [rsp + {4 * j}], r10d\n    mov     [rsp + {32 + 2 * j}], r11w")
    for t in range(nt):
        a(f"    vpxor   ymm{2 + t}, ymm{2 + t}, ymm{2 + t}")
    for k in range(4):
        a(f"""    vmovdqu ymm0, [rsi + {16 + 32 * k}]
    vpand   ymm10, ymm0, ymm12
    vpsrlw  ymm11, ymm0, 4
    vpand   ymm11, ymm11, ymm12
    vpbroadcastw ymm14, [rsp + {8 * k}]
    vpbroadcastw ymm15, [rsp + {8 * k + 4}]""")
        for t in range(nt):
            a(f"""    vpmaddubsw ymm0, ymm10, [{T4[t]} + {64 * k}]
    vpmaddwd ymm0, ymm0, ymm14
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm0
    vpmaddubsw ymm1, ymm11, [{T4[t]} + {64 * k + 32}]
    vpmaddwd ymm1, ymm1, ymm15
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm1""")
    a("""    movzx   r10d, word [rsi]
    vmovd   xmm10, r10d
    vcvtph2ps xmm10, xmm10
    movzx   r10d, word [rsi + 2]
    vmovd   xmm11, r10d
    vcvtph2ps xmm11, xmm11
    vmovdqu xmm14, [rsp + 32]""")
    for t in range(nt):
        a(f"""    mov     r10, [rsp + {48 + 8 * t}]
    vpmaddwd xmm0, xmm14, [r10]
    vcvtdq2ps ymm0, ymm0
    vmulss  xmm15, xmm11, [{D4[t]}]
    vbroadcastss ymm15, xmm15
    vfnmadd231ps ymm{6 + t}, ymm0, ymm15
    vmulss  xmm1, xmm10, [{D4[t]}]
    vbroadcastss ymm1, xmm1
    vcvtdq2ps ymm{2 + t}, ymm{2 + t}
    vfmadd231ps ymm{6 + t}, ymm{2 + t}, ymm1
    add     qword [rsp + {48 + 8 * t}], 16""")
    epilogue4(88, nt, 144)


def iq4_decode():
    a("""iq4_decode_row:
    vbroadcasti128 ymm13, [iq4_lut]
    vmovdqa ymm12, [nib_mask32]
    mov     r8, rdi
    lea     r9, [rdi + 4096]
    xor     ecx, ecx
.blk:
    prefetcht0 [rsi + PF_DIST]
    prefetcht0 [rsi + PF_DIST + 64]
    prefetcht0 [rsi + PF_DIST + 128]
    movzx   eax, word [rsi]
    vmovd   xmm0, eax
    vcvtph2ps xmm0, xmm0
    vmovss  [rdi + 4224 + rcx], xmm0
    vpbroadcastd ymm0, [rsi + 4]
    vpsrlvd ymm0, ymm0, [iq4_shl]
    vpand   ymm0, ymm0, [iq4_m15]
    movzx   eax, word [rsi + 2]
    vmovd   xmm1, eax
    vpbroadcastd ymm1, xmm1
    vpsrlvd ymm1, ymm1, [iq4_shh]
    vpand   ymm1, ymm1, [iq4_m3]
    vpslld  ymm1, ymm1, 4
    vpor    ymm0, ymm0, ymm1
    vpsubd  ymm0, ymm0, [iq4_c32]
    vpackssdw ymm0, ymm0, ymm0
    vpermq  ymm0, ymm0, 0xD8
    vmovdqu [r9], xmm0""")
    for ib in range(8):
        # Interleave [w_sgn (32B), w_abs (32B)] inside ONE 64B cache line!
        a(f"""    vmovdqu xmm0, [rsi + {8 + 16 * ib}]
    vpsrlw  xmm1, xmm0, 4
    vinserti128 ymm0, ymm0, xmm1, 1
    vpand   ymm0, ymm0, ymm12
    vpshufb ymm10, ymm13, ymm0
    vpabsb  ymm11, ymm10
    vmovdqa [r8 + {64 * ib}], ymm10
    vmovdqa [r8 + {64 * ib + 32}], ymm11""")
    a("""    add     rsi, 136
    add     r8, 512
    add     r9, 16
    add     rcx, 4
    cmp     rcx, 32
    jb      .blk
    ret
""")


def iq4_dec_n(nt):
    a(f"iq4_dec_row{nt}q:")
    a("    push    rbx\n    push    r12\n    push    r13\n    push    r14\n    push    r15")
    for i in range(nt):
        a(f"    mov     {T4[i]}, [r9 + {8 * i}]")
        a(f"    mov     {D4[i]}, [r9 + {32 + 8 * i}]")
    for i in range(4):
        a(f"    vxorps  ymm{6 + i}, ymm{6 + i}, ymm{6 + i}")
    a("    lea     r10, [rsi + 4096]\n    lea     r11, [rsi + 4224]\n    xor     ebx, ebx\n.blk:")
    for t in range(nt):
        a(f"    vpxor   ymm{2 + t}, ymm{2 + t}, ymm{2 + t}")
    for ib in range(8):
        a(f"""    vmovdqa ymm10, [rsi + {64 * ib}]
    vmovdqa ymm11, [rsi + {64 * ib + 32}]
    vpbroadcastw ymm14, [r10 + {2 * ib}]""")
        for t in range(nt):
            a(f"""    vmovdqu ymm0, [{T4[t]} + {32 * ib}]
    vpsignb ymm0, ymm0, ymm10
    vpmaddubsw ymm0, ymm11, ymm0
    vpmaddwd ymm0, ymm0, ymm14
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm0""")
    a("    vmovss  xmm0, [r11 + rbx]")
    for t in range(nt):
        a(f"""    vmulss  xmm1, xmm0, [{D4[t]}]
    vbroadcastss ymm1, xmm1
    vcvtdq2ps ymm{2 + t}, ymm{2 + t}
    vfmadd231ps ymm{6 + t}, ymm{2 + t}, ymm1""")
    a("    add     rsi, 512\n    add     r10, 16")
    for i in range(nt):
        a(f"    add     {T4[i]}, 256\n    add     {D4[i]}, 4")
    a("    add     rbx, 4\n    cmp     rbx, 32\n    jb      .blk")
    a("    pop     r15\n    pop     r14\n    pop     r13\n    pop     r12\n    pop     rbx")
    a("    jmp     cb_red4\n")


def iq4_dec_8():
    a("""iq4_dec_row8q:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbp, rsp
    and     rsp, -32
    sub     rsp, 288
    mov     [rsp + 256], r8
    vxorps  ymm0, ymm0, ymm0""")
    for t in range(8):
        a(f"    vmovaps [rsp + {32 * t}], ymm0")
    for t in range(8):
        a(f"    mov     {T8[t]}, [r9 + {8 * t}]")
    a("""    lea     r14, [rsi + 4096]
    lea     r15, [rsi + 4224]
    xor     ebx, ebx
.blk:""")
    for t in range(8):
        a(f"    vpxor   ymm{2 + t}, ymm{2 + t}, ymm{2 + t}")
    for ib in range(8):
        a(f"""    vmovdqa ymm10, [rsi + {64 * ib}]
    vmovdqa ymm11, [rsi + {64 * ib + 32}]
    vpbroadcastw ymm14, [r14 + {2 * ib}]""")
        for t in range(8):
            reg = "ymm0" if (t & 1) == 0 else "ymm1"
            a(f"""    vmovdqu {reg}, [{T8[t]} + {32 * ib}]
    vpsignb {reg}, {reg}, ymm10
    vpmaddubsw {reg}, ymm11, {reg}
    vpmaddwd {reg}, {reg}, ymm14
    vpaddd  ymm{2 + t}, ymm{2 + t}, {reg}""")
    a("    vmovss  xmm10, [r15 + rbx]")
    for t in range(8):
        a(f"""    mov     r8, [r9 + {64 + 8 * t}]
    vmulss  xmm1, xmm10, [r8 + rbx]
    vbroadcastss ymm1, xmm1
    vcvtdq2ps ymm{2 + t}, ymm{2 + t}
    vmovaps ymm15, [rsp + {32 * t}]
    vfmadd231ps ymm15, ymm{2 + t}, ymm1
    vmovaps [rsp + {32 * t}], ymm15""")
    a("    add     rsi, 512\n    add     r14, 16")
    for t in range(8):
        a(f"    add     {T8[t]}, 256")
    a("    add     rbx, 4\n    cmp     rbx, 32\n    jb      .blk")
    a("    mov     r8, [rsp + 256]")
    emit_transpose_store4(0, "r8", "4096", 0)
    emit_transpose_store4(128, "r8", "4096", 4)
    a("""    mov     rsp, rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
""")


def q4k_decode():
    a("""q4k_decode_row:
    vmovdqa ymm12, [nib_mask32]
    mov     r8, rdi
    lea     r9, [rdi + 512]
    xor     ecx, ecx
.blk:
    prefetcht0 [rsi + PF_DIST]
    prefetcht0 [rsi + PF_DIST + 64]
    prefetcht0 [rsi + PF_DIST + 128]
    movzx   eax, word [rsi]
    vmovd   xmm0, eax
    vcvtph2ps xmm0, xmm0
    vmovss  [rdi + 576 + rcx], xmm0
    movzx   eax, word [rsi + 2]
    vmovd   xmm0, eax
    vcvtph2ps xmm0, xmm0
    vmovss  [rdi + 584 + rcx], xmm0""")
    for j in range(8):
        if j < 4:
            a(f"""    movzx   r10d, byte [rsi + {4 + j}]
    and     r10d, 63
    movzx   r11d, byte [rsi + {8 + j}]
    and     r11d, 63""")
        else:
            a(f"""    movzx   r10d, byte [rsi + {8 + j}]
    mov     r11d, r10d
    and     r10d, 15
    shr     r11d, 4
    movzx   edx, byte [rsi + {j}]
    shr     edx, 6
    shl     edx, 4
    or      r10d, edx
    movzx   edx, byte [rsi + {4 + j}]
    shr     edx, 6
    shl     edx, 4
    or      r11d, edx""")
        a(f"    mov     [r9 + {2 * j}], r10w\n    mov     [r9 + {32 + 2 * j}], r11w")
    for k in range(4):
        a(f"""    vmovdqu ymm0, [rsi + {16 + 32 * k}]
    vpand   ymm10, ymm0, ymm12
    vpsrlw  ymm11, ymm0, 4
    vpand   ymm11, ymm11, ymm12
    vmovdqa [r8 + {64 * k}], ymm10
    vmovdqa [r8 + {64 * k + 32}], ymm11""")
    a("""    add     rsi, 144
    add     r8, 256
    add     r9, 16
    add     rcx, 4
    cmp     rcx, 8
    jb      .blk
    ret
""")


def q4k_dec_n(nt):
    """Contiguous Q4_K decoded tail: rsi=decoded, r9=&cb_hq[q], rdx=&cb_hd[q], rcx=&cb_hbs[q] -> xmm0..3."""
    a(f"q4k_dec_row{nt}q:")
    a("    push    rbx\n    push    r12\n    push    r13\n    push    r14\n    push    r15")
    a("    mov     r12, rdx\n    mov     r13, rcx")
    # Build contiguous hq pointers in T4[0..nt-1]
    a("    mov     rdi, r9")
    if nt >= 2:
        a("    lea     rdx, [r9 + 512]")
    if nt >= 3:
        a("    lea     rcx, [r9 + 512 * 2]")
    if nt >= 4:
        a("    lea     rax, [r9 + 512 * 3]")
    for i in range(4):
        a(f"    vxorps  ymm{6 + i}, ymm{6 + i}, ymm{6 + i}")
    for blk in (0, 1):
        woff = 256 * blk
        hoff = 256 * blk
        soff = 512 + 16 * blk
        moff = 544 + 16 * blk
        doff = 576 + 4 * blk
        dmoff = 584 + 4 * blk
        for t in range(nt):
            a(f"    vpxor   ymm{2 + t}, ymm{2 + t}, ymm{2 + t}")
        for k in range(4):
            a(f"""    vmovdqa ymm10, [rsi + {woff + 64 * k}]
    vmovdqa ymm11, [rsi + {woff + 64 * k + 32}]
    vpbroadcastw ymm14, [rsi + {soff + 4 * k}]
    vpbroadcastw ymm15, [rsi + {soff + 4 * k + 2}]""")
            for t in range(nt):
                a(f"""    vpmaddubsw ymm0, ymm10, [{T4[t]} + {hoff + 64 * k}]
    vpmaddwd ymm0, ymm0, ymm14
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm0
    vpmaddubsw ymm1, ymm11, [{T4[t]} + {hoff + 64 * k + 32}]
    vpmaddwd ymm1, ymm1, ymm15
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm1""")
        a(f"""    vmovss  xmm10, [rsi + {doff}]
    vmovss  xmm11, [rsi + {dmoff}]
    vmovdqu xmm14, [rsi + {moff}]""")
        for t in range(nt):
            a(f"""    vpmaddwd xmm0, xmm14, [r13 + {32 * t + 16 * blk}]
    vcvtdq2ps ymm0, ymm0
    vmulss  xmm15, xmm11, [r12 + {8 * t + 4 * blk}]
    vbroadcastss ymm15, xmm15
    vfnmadd231ps ymm{6 + t}, ymm0, ymm15
    vmulss  xmm1, xmm10, [r12 + {8 * t + 4 * blk}]
    vbroadcastss ymm1, xmm1
    vcvtdq2ps ymm{2 + t}, ymm{2 + t}
    vfmadd231ps ymm{6 + t}, ymm{2 + t}, ymm1""")
    a("    pop     r15\n    pop     r14\n    pop     r13\n    pop     r12\n    pop     rbx")
    a("    jmp     cb_red4\n")


def q4k_dec_8():
    """Fully unrolled 2-block contiguous 8-token Q4_K kernel (zero pointer tables, zero facc zeroing)."""
    a("""q4k_dec_row8q:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbp, rsp
    and     rsp, -32
    sub     rsp, 288
    mov     [rsp + 256], r8
    mov     r14, rdx
    mov     r15, rcx
    mov     rdi, r9
    lea     rdx, [r9 + 512]
    lea     rcx, [r9 + 512 * 2]
    lea     rax, [r9 + 512 * 3]
    lea     r10, [r9 + 512 * 4]
    lea     r11, [r9 + 512 * 5]
    lea     r12, [r9 + 512 * 6]
    lea     r13, [r9 + 512 * 7]""")
    for blk in (0, 1):
        woff = 256 * blk
        hoff = 256 * blk
        soff = 512 + 16 * blk
        moff = 544 + 16 * blk
        doff = 576 + 4 * blk
        dmoff = 584 + 4 * blk
        for t in range(8):
            a(f"    vpxor   ymm{2 + t}, ymm{2 + t}, ymm{2 + t}")
        for k in range(4):
            a(f"""    vmovdqa ymm10, [rsi + {woff + 64 * k}]
    vmovdqa ymm11, [rsi + {woff + 64 * k + 32}]
    vpbroadcastw ymm14, [rsi + {soff + 4 * k}]
    vpbroadcastw ymm15, [rsi + {soff + 4 * k + 2}]""")
            for t in range(8):
                a(f"""    vpmaddubsw ymm0, ymm10, [{T8[t]} + {hoff + 64 * k}]
    vpmaddwd ymm0, ymm0, ymm14
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm0
    vpmaddubsw ymm1, ymm11, [{T8[t]} + {hoff + 64 * k + 32}]
    vpmaddwd ymm1, ymm1, ymm15
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm1""")
        a(f"""    vmovss  xmm10, [rsi + {doff}]
    vmovss  xmm11, [rsi + {dmoff}]
    vmovdqu xmm14, [rsi + {moff}]""")
        for t in range(8):
            a(f"""    vpmaddwd xmm0, xmm14, [r15 + {32 * t + 16 * blk}]
    vcvtdq2ps ymm0, ymm0
    vmulss  xmm15, xmm11, [r14 + {8 * t + 4 * blk}]
    vbroadcastss ymm15, xmm15""")
            if blk == 0:
                a("    vxorps  ymm1, ymm1, ymm1")
            else:
                a(f"    vmovaps ymm1, [rsp + {32 * t}]")
            a(f"""    vfnmadd231ps ymm1, ymm0, ymm15
    vmulss  xmm0, xmm10, [r14 + {8 * t + 4 * blk}]
    vbroadcastss ymm0, xmm0
    vcvtdq2ps ymm{2 + t}, ymm{2 + t}
    vfmadd231ps ymm1, ymm{2 + t}, ymm0
    vmovaps [rsp + {32 * t}], ymm1""")
    a("    mov     r8, [rsp + 256]")
    emit_transpose_store4(0, "r8", "8192", 0)
    emit_transpose_store4(128, "r8", "8192", 4)
    a("""    mov     rsp, rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
""")


a("; generated by tools/gen_cpu_q8.py")
for line in __doc__.strip().splitlines()[2:]:
    a("; " + line if line else ";")
for n in (1, 2, 3, 4):
    iq4(n)
    q4k(n)
iq4_decode()
iq4_dec_8()
for n in (1, 2, 3, 4):
    iq4_dec_n(n)
q4k_decode()
q4k_dec_8()
for n in (1, 2, 3, 4):
    q4k_dec_n(n)
a("section .rodata\nalign 32")
a("iq4_shl:    dd 0, 4, 8, 12, 16, 20, 24, 28")
a("iq4_shh:    dd 0, 2, 4, 6, 8, 10, 12, 14")
a("iq4_m15:    times 8 dd 15")
a("iq4_m3:     times 8 dd 3")
a("iq4_c32:    times 8 dd 32")
a("align 8")
a("iq4_tab:     dq " + ", ".join(f"iq4_row{n}q" for n in (1, 2, 3, 4)))
a("q4k_tab:     dq " + ", ".join(f"q4k_row{n}q" for n in (1, 2, 3, 4)))
a("iq4_dec_tab: dq " + ", ".join(f"iq4_dec_row{n}q" for n in (1, 2, 3, 4)))
a("q4k_dec_tab: dq " + ", ".join(f"q4k_dec_row{n}q" for n in (1, 2, 3, 4)))
a("section .text")
print("\n".join(o))
