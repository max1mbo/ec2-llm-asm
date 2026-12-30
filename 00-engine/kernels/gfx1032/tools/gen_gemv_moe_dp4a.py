#!/usr/bin/env python3
"""gen_gemv_moe_dp4a.py - Low-VGPR INT8 DP4A (v_dot4_i32_i8) batched MoE kernels for RDNA2.

  tools/gen_gemv_moe_dp4a.py iq4xs    > gemv_iq4xs_q8_mt_kernel.s   (112 VGPRs, NT=4, DP4A)
  tools/gen_gemv_moe_dp4a.py q4k_q8   > gemv_q4k_512_q8_mt_kernel.s (112 VGPRs, NT=4, DP4A)
  tools/gen_gemv_moe_dp4a.py quant512 > q8k_512_quant_kernel.s      (32 VGPRs, VRAM Q8_K quant)
"""
import sys

kind = sys.argv[1]
assert kind in ("iq4xs", "q4k_q8", "quant512")
o = []
e = o.append

if kind == "iq4xs":
    # N=1024, K=2048 (iters=2), fused SwiGLU -> y[512], NT=4 tokens, Q8_K int8 activations!
    # kernarg (40 bytes):
    #   +0  u64 W_base (GU_BLK)
    #   +8  u64 xq     (int8[ntok][2048], stride 2048)
    #   +16 u64 xd     (f32[ntok][8], stride 32)
    #   +24 u64 y      (f32[ntok][512], stride 2048)
    #   +32 u32 ntok   (1..4)
    NT = 4
    X = 16       # v16..v47: 4 tokens x 8 dwords (= 32 int8s/token)
    XD = 48      # v48..v51: 4 tokens x 1 f32 scale
    RB = 52      # v52..v75: 4 rows x 6 VGPRs
    ACC = 76     # v76..v91: 4 rows x 4 tokens
    T = 92       # v92..v95: 4 int32 dot4 accumulators
    C, TMP, TS, THI, TM, TQ, TA, TB = 96, 97, 98, 99, 100, 101, 102, 103
    e("// doc: RDNA2 DP4A (v_dot4_i32_i8) IQ4_XS MoE gate|up + fused SwiGLU (NT=4, 112 VGPRs).")
    e("// doc: Fixed shape K=2048, N_gate=512 (1024 rows), Q8_K input activations (xq, xd), ntok in 1..4.")
    e("// doc: kernarg (40 B): +0 W_gu, +8 xq (i8[ntok][2048]), +16 xd (f32[ntok][8]), +24 h (f32[ntok][512]), +32 ntok.")
    e("// kd: name=gemv_iq4xs_q8_mt karg=40 lds=0 vgprs=112 rsrc2=RSRC2_KARG_TGIDX")
    e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
    e("  s_load_dword s31, s[0:1], 0x20")          # s31 = ntok
    e("  v_lshrrev_b32 v1, 5, v0")
    e("  v_readfirstlane_b32 s16, v1")
    e("  v_and_b32 v1, 31, v0")
    e("  s_lshl_b32 s17, s2, 4")
    e("  s_lshl_b32 s16, s16, 1")
    e("  s_add_u32 s16, s17, s16")               # s16 = first gate row r (0..510 step 2)
    e("  v_lshlrev_b32 v2, 5, v1")               # xq: lane * 32 bytes
    e("  v_lshlrev_b32 v3, 4, v1")               # Q:  lane * 16 bytes
    e("  v_mov_b32 v4, v1")                      # SC: lane * 1 byte
    e("  v_lshrrev_b32 v5, 3, v1")               # lane / 8 (0..3)
    e("  v_lshlrev_b32 v6, 2, v5")               # xd: (lane / 8) * 4 bytes
    e("  v_lshlrev_b32 v5, 1, v5")               # D:  (lane / 8) * 2 bytes
    # Raw signed kvalues_nl bytes (for native signed v_dot4_i32_i8 - NO +128 bias!)
    e("  v_mov_b32 v8, 0xbfad9881")
    e("  v_mov_b32 v9, 0xf6eaddcf")
    e("  v_mov_b32 v10, 0x26190d01")
    e("  v_mov_b32 v11, 0x71594535")
    for i in range(16):
        e(f"  v_mov_b32 v{ACC + i}, 0")
    e("  s_mov_b32 s27, 0x0f0f0f0f")
    e("  s_mov_b32 s28, 0x07070707")
    e("  s_mov_b32 s30, 0x01010101")
    e("  s_movk_i32 s20, 0x400")                 # xq advance (1024 bytes)
    e("  s_movk_i32 s21, 0x200")                 # Q advance
    e("  s_movk_i32 s22, 0x20")                  # SC advance
    e("  s_movk_i32 s23, 0x8")                   # D advance
    e("  s_movk_i32 s29, 0x10")                  # xd advance (4 f32 = 16 bytes)
    e("  s_movk_i32 s18, 2")                     # iters = 2
    e("  s_waitcnt lgkmcnt(0)")
    # s[4:5]=W_base, s[6:7]=xq, s[8:9]=xd, s[10:11]=y, s31=ntok
    e("  s_sub_u32 s19, s31, 1")
    for t in range(NT):
        e(f"  s_min_u32 s17, s19, {t}")
        e("  s_lshl_b32 s24, s17, 11")           # * 2048 (xq stride)
        e(f"  s_add_u32 s{40 + 2 * t}, s6, s24")
        e(f"  s_addc_u32 s{41 + 2 * t}, s7, 0")
        e("  s_lshl_b32 s24, s17, 5")            # * 32 (xd stride)
        e(f"  s_add_u32 s{48 + 2 * t}, s8, s24")
        e(f"  s_addc_u32 s{49 + 2 * t}, s9, 0")
        e(f"  s_movk_i32 s24, {t * 2048}")       # y stride = 512 * 4 = 2048
        e(f"  s_add_u32 s{56 + 2 * t}, s10, s24")
        e(f"  s_addc_u32 s{57 + 2 * t}, s11, 0")
    e("  s_add_u32 s12, s4, 0x100000")
    e("  s_addc_u32 s13, s5, 0")
    e("  s_add_u32 s14, s12, 0x10000")
    e("  s_addc_u32 s15, s13, 0")
    for base_s, first_s, rsh, half_off in (
        (4, 64, 10, 0x80000),
        (12, 72, 6, 0x8000),
        (14, 80, 4, 0x2000),
    ):
        rstr = 1 << rsh
        e(f"  s_lshl_b32 s17, s16, {rsh}")
        e(f"  s_add_u32 s{first_s}, s{base_s}, s17")
        e(f"  s_addc_u32 s{first_s + 1}, s{base_s + 1}, 0")
        e(f"  s_add_u32 s{first_s + 2}, s{first_s}, {rstr}")
        e(f"  s_addc_u32 s{first_s + 3}, s{first_s + 1}, 0")
        e(f"  s_add_u32 s{first_s + 4}, s{first_s}, {half_off}")
        e(f"  s_addc_u32 s{first_s + 5}, s{first_s + 1}, 0")
        e(f"  s_add_u32 s{first_s + 6}, s{first_s + 4}, {rstr}")
        e(f"  s_addc_u32 s{first_s + 7}, s{first_s + 5}, 0")

    e(".Lloop:")
    for t in range(NT):
        xb = X + 8 * t
        e(f"  global_load_dwordx4 v[{xb}:{xb + 3}], v2, s[{40 + 2 * t}:{41 + 2 * t}]")
        e(f"  global_load_dwordx4 v[{xb + 4}:{xb + 7}], v2, s[{40 + 2 * t}:{41 + 2 * t}] offset:16")
        e(f"  global_load_dword v{XD + t}, v6, s[{48 + 2 * t}:{49 + 2 * t}]")
    for r in range(4):
        b = RB + 6 * r
        e(f"  global_load_dwordx4 v[{b}:{b + 3}], v3, s[{64 + 2 * r}:{65 + 2 * r}]")
        e(f"  global_load_sbyte v{b + 4}, v4, s[{72 + 2 * r}:{73 + 2 * r}]")
        e(f"  global_load_ushort v{b + 5}, v5, s[{80 + 2 * r}:{81 + 2 * r}]")
    e("  s_waitcnt vmcnt(0)")

    def iq4_lut(dst):
        e(f"  v_and_b32 v{TS}, s28, v{TMP}")
        e(f"  v_perm_b32 v{dst}, v9, v8, v{TS}")
        e(f"  v_perm_b32 v{THI}, v11, v10, v{TS}")
        e(f"  v_lshrrev_b32 v{TS}, 3, v{TMP}")
        e(f"  v_and_b32 v{TS}, s30, v{TS}")
        e(f"  v_lshlrev_b32 v{TM}, 8, v{TS}")
        e(f"  v_sub_nc_u32 v{TM}, v{TM}, v{TS}")
        e(f"  v_bfi_b32 v{dst}, v{TM}, v{THI}, v{dst}")

    for r in range(4):
        b = RB + 6 * r
        for t in range(NT):
            e(f"  v_mov_b32 v{T + t}, 0")
        for w in range(4):
            e(f"  v_and_b32 v{TMP}, s27, v{b + w}")
            iq4_lut(TQ)
            for t in range(NT):
                e(f"  v_dot4_i32_i8 v{T + t}, v{TQ}, v{X + 8 * t + w}, v{T + t}")
            e(f"  v_lshrrev_b32 v{TMP}, 4, v{b + w}")
            e(f"  v_and_b32 v{TMP}, s27, v{TMP}")
            iq4_lut(TQ)
            for t in range(NT):
                e(f"  v_dot4_i32_i8 v{T + t}, v{TQ}, v{X + 8 * t + 4 + w}, v{T + t}")
        e(f"  v_cvt_f32_i32 v{TA}, v{b + 4}")
        e(f"  v_cvt_f32_f16 v{TB}, v{b + 5}")
        e(f"  v_mul_f32 v{TA}, v{TA}, v{TB}")
        for t in range(NT):
            e(f"  v_cvt_f32_i32 v{C}, v{T + t}")
            e(f"  v_mul_f32 v{TB}, v{TA}, v{XD + t}")
            e(f"  v_fmac_f32 v{ACC + 4 * r + t}, v{TB}, v{C}")

    e("  v_add_nc_u32 v2, s20, v2")
    e("  v_add_nc_u32 v3, s21, v3")
    e("  v_add_nc_u32 v4, s22, v4")
    e("  v_add_nc_u32 v5, s23, v5")
    e("  v_add_nc_u32 v6, s29, v6")
    e("  s_sub_u32 s18, s18, 1")
    e("  s_cmp_lg_u32 s18, 0")
    e("  s_cbranch_scc1 .Lloop")

    for m in (16, 8, 4, 2, 1):
        for i in range(16):
            e(f"  ds_swizzle_b32 v{X + i}, v{ACC + i} offset:swizzle(SWAP,{m})")
        e("  s_waitcnt lgkmcnt(0)")
        for i in range(16):
            e(f"  v_add_f32 v{ACC + i}, v{ACC + i}, v{X + i}")

    e("  s_mov_b32 exec_lo, 1")
    e("  s_mov_b32 s26, 0xbfb8aa3b")
    e("  v_mov_b32 v2, 0")
    e("  s_lshl_b32 s17, s16, 2")
    for t in range(NT):
        e(f"  s_cmp_le_u32 s31, {t}")
        e("  s_cbranch_scc1 .Ldone")
        for rr in range(2):
            g = ACC + 4 * rr + t
            u = ACC + 4 * (rr + 2) + t
            e(f"  v_mul_f32 v{C}, s26, v{g}")
            e(f"  v_exp_f32 v{C}, v{C}")
            e(f"  v_add_f32 v{C}, 1.0, v{C}")
            e(f"  v_rcp_f32 v{C}, v{C}")
            e(f"  v_mul_f32 v{32 + rr}, v{g}, v{C}")
            e(f"  v_mul_f32 v{32 + rr}, v{32 + rr}, v{u}")
        e(f"  s_add_u32 s24, s{56 + 2 * t}, s17")
        e(f"  s_addc_u32 s25, s{57 + 2 * t}, 0")
        e("  global_store_dwordx2 v2, v[32:33], s[24:25]")
    e(".Ldone:")
    e("  s_endpgm")
else:
    if kind == "q4k_q8":
        # Q4_K down proj (N=2048, K=512, HALFK) with NT=4 tokens and INT8 DP4A (112 VGPRs!)
        # kernarg (48 bytes):
        #   +0  u64 W_base (DN_BLK)
        #   +8  u64 hq     (int8[ntok][512], stride 512)
        #   +16 u64 hd     (f32[ntok][2], stride 8)
        #   +24 u64 hbs    (f32[ntok][16], stride 64, pre-scaled sum_32(hq)*hd)
        #   +32 u64 y      (f32[ntok][2048], stride 8192)
        #   +40 u32 ntok   (1..4)
        NT = 4
        HQ = 16      # v16..v47: 4 tokens x 8 dwords (= 32 int8s/token)
        HD = 48      # v48..v51: 4 tokens x 1 f32 scale
        HBS = 52     # v52..v55: 4 tokens x 1 f32 pre-scaled sub-block sum
        RB = 56      # v56..v79: 4 rows x 6 VGPRs
        ACC = 80     # v80..v95: 4 rows x 4 tokens
        T = 96       # v96..v99: 4 int32 dot4 accumulators
        C, TMP, TA, TB = 100, 101, 102, 103
        e("// doc: RDNA2 DP4A (v_dot4_i32_i8) Q4_K MoE down projection (NT=4, 112 VGPRs).")
        e("// doc: Fixed shape K=512, N=2048, Q8_K quantized hidden activations (hq, hd, hbs), ntok in 1..4.")
        e("// doc: kernarg (48 B): +0 W_dn, +8 hq, +16 hd, +24 hbs, +32 y (f32[ntok][2048]), +40 ntok.")
        e("// kd: name=gemv_q4k_512_q8_mt karg=48 lds=0 vgprs=112 rsrc2=RSRC2_KARG_TGIDX")
        e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
        e("  s_load_dwordx4 s[12:15], s[0:1], 0x20")
        e("  v_lshrrev_b32 v1, 5, v0")
        e("  v_readfirstlane_b32 s16, v1")
        e("  v_and_b32 v1, 15, v0")                   # lane_k (0..15)
        e("  v_bfe_u32 v7, v0, 4, 1")                 # half-wave (0 or 1)
        e("  s_lshl_b32 s17, s2, 6")
        e("  s_lshl_b32 s16, s16, 3")
        e("  s_add_u32 s16, s17, s16")                # first row r = tgidx*64 + wave*8
        e("  v_lshlrev_b32 v2, 5, v1")                # hq:  lane_k * 32 bytes
        e("  v_lshrrev_b32 v8, 3, v1")                # lane_k / 8 (0 or 1)
        e("  v_lshlrev_b32 v8, 2, v8")                # hd:  (lane_k / 8) * 4 bytes
        e("  v_lshlrev_b32 v9, 2, v1")                # hbs: lane_k * 4 bytes
        e("  v_lshlrev_b32 v3, 4, v1")                # Q:   lane_k * 16 + hw * 1024
        e("  v_lshlrev_b32 v6, 10, v7")
        e("  v_add_nc_u32 v3, v3, v6")
        e("  v_lshlrev_b32 v4, 1, v1")                # SC:  lane_k * 2 + hw * 128
        e("  v_lshlrev_b32 v6, 7, v7")
        e("  v_add_nc_u32 v4, v4, v6")
        e("  v_lshrrev_b32 v5, 3, v1")                # D:   (lane_k / 8) * 4 + hw * 32
        e("  v_lshlrev_b32 v5, 2, v5")
        e("  v_lshlrev_b32 v6, 5, v7")
        e("  v_add_nc_u32 v5, v5, v6")
        for i in range(16):
            e(f"  v_mov_b32 v{ACC + i}, 0")
        e("  s_mov_b32 s27, 0x0f0f0f0f")
        e("  s_waitcnt lgkmcnt(0)")
        # s[4:5]=W_base, s[6:7]=hq, s[8:9]=hd, s[10:11]=hbs, s[12:13]=y, s14=ntok
        e("  s_sub_u32 s19, s14, 1")
        for t in range(NT):
            e(f"  s_min_u32 s17, s19, {t}")
            e("  s_lshl_b32 s18, s17, 9")             # * 512 (hq stride)
            e(f"  s_add_u32 s{32 + 2 * t}, s6, s18")
            e(f"  s_addc_u32 s{33 + 2 * t}, s7, 0")
            e("  s_lshl_b32 s18, s17, 3")             # * 8 (hd stride)
            e(f"  s_add_u32 s{40 + 2 * t}, s8, s18")
            e(f"  s_addc_u32 s{41 + 2 * t}, s9, 0")
            e("  s_lshl_b32 s18, s17, 6")             # * 64 (hbs stride)
            e(f"  s_add_u32 s{48 + 2 * t}, s10, s18")
            e(f"  s_addc_u32 s{49 + 2 * t}, s11, 0")
            e(f"  s_movk_i32 s18, {t * 8192}")        # y stride = 2048 * 4 = 8192
            e(f"  s_add_u32 s{56 + 2 * t}, s12, s18")
            e(f"  s_addc_u32 s{57 + 2 * t}, s13, 0")
        e("  s_add_u32 s20, s4, 0x80000")             # SC base
        e("  s_addc_u32 s21, s5, 0")
        e("  s_add_u32 s22, s20, 0x10000")            # D base
        e("  s_addc_u32 s23, s21, 0")
        for base_s, first_s, rsh in ((4, 64, 8), (20, 72, 5), (22, 80, 3)):
            rstr = 1 << rsh
            e(f"  s_lshl_b32 s17, s16, {rsh}")
            e(f"  s_add_u32 s{first_s}, s{base_s}, s17")
            e(f"  s_addc_u32 s{first_s + 1}, s{base_s + 1}, 0")
            for r in range(1, 4):
                b = first_s + 2 * r
                e(f"  s_add_u32 s{b}, s{b - 2}, {rstr}")
                e(f"  s_addc_u32 s{b + 1}, s{b - 1}, 0")

        for t in range(NT):
            xb = HQ + 8 * t
            e(f"  global_load_dwordx4 v[{xb}:{xb + 3}], v2, s[{32 + 2 * t}:{33 + 2 * t}]")
            e(f"  global_load_dwordx4 v[{xb + 4}:{xb + 7}], v2, s[{32 + 2 * t}:{33 + 2 * t}] offset:16")
            e(f"  global_load_dword v{HD + t}, v8, s[{40 + 2 * t}:{41 + 2 * t}]")
            e(f"  global_load_dword v{HBS + t}, v9, s[{48 + 2 * t}:{49 + 2 * t}]")
        for r in range(4):
            b = RB + 6 * r
            e(f"  global_load_dwordx4 v[{b}:{b + 3}], v3, s[{64 + 2 * r}:{65 + 2 * r}]")
            e(f"  global_load_ushort v{b + 4}, v4, s[{72 + 2 * r}:{73 + 2 * r}]")
            e(f"  global_load_dword v{b + 5}, v5, s[{80 + 2 * r}:{81 + 2 * r}]")
        e("  s_waitcnt vmcnt(0)")

        for r in range(4):
            b = RB + 6 * r
            for t in range(NT):
                e(f"  v_mov_b32 v{T + t}, 0")
            for w in range(4):
                e(f"  v_and_b32 v{TMP}, s27, v{b + w}")
                for t in range(NT):
                    e(f"  v_dot4_i32_i8 v{T + t}, v{TMP}, v{HQ + 8 * t + w}, v{T + t}")
                e(f"  v_lshrrev_b32 v{TMP}, 4, v{b + w}")
                e(f"  v_and_b32 v{TMP}, s27, v{TMP}")
                for t in range(NT):
                    e(f"  v_dot4_i32_i8 v{T + t}, v{TMP}, v{HQ + 8 * t + 4 + w}, v{T + t}")
            e(f"  v_cvt_f32_f16 v{TA}, v{b + 5}")
            e(f"  v_cvt_f32_ubyte0 v{C}, v{b + 4}")
            e(f"  v_mul_f32 v{TA}, v{TA}, v{C}")
            e(f"  v_lshrrev_b32 v{TB}, 16, v{b + 5}")
            e(f"  v_cvt_f32_f16 v{TB}, v{TB}")
            e(f"  v_cvt_f32_ubyte1 v{C}, v{b + 4}")
            e(f"  v_mul_f32 v{TB}, v{TB}, v{C}")
            for t in range(NT):
                a = ACC + 4 * r + t
                e(f"  v_cvt_f32_i32 v{C}, v{T + t}")
                e(f"  v_mul_f32 v{C}, v{C}, v{HD + t}")
                e(f"  v_fmac_f32 v{a}, v{TA}, v{C}")
                e(f"  v_mul_f32 v{C}, v{TB}, v{HBS + t}")
                e(f"  v_sub_f32 v{a}, v{a}, v{C}")

        for m in (8, 4, 2, 1):
            for i in range(16):
                e(f"  ds_swizzle_b32 v{HQ + i}, v{ACC + i} offset:swizzle(SWAP,{m})")
            e("  s_waitcnt lgkmcnt(0)")
            for i in range(16):
                e(f"  v_add_f32 v{ACC + i}, v{ACC + i}, v{HQ + i}")

        e("  s_mov_b32 exec_lo, 0x10001")
        e("  v_lshlrev_b32 v2, 4, v7")
        e("  s_lshl_b32 s17, s16, 2")
        for t in range(NT):
            e(f"  s_cmp_le_u32 s14, {t}")
            e("  s_cbranch_scc1 .Ldone")
            for r in range(4):
                e(f"  v_mov_b32 v{32 + r}, v{ACC + 4 * r + t}")
            e(f"  s_add_u32 s24, s{56 + 2 * t}, s17")
            e(f"  s_addc_u32 s25, s{57 + 2 * t}, 0")
            e("  global_store_dwordx4 v2, v[32:35], s[24:25]")
        e(".Ldone:")
        e("  s_endpgm")
    else:
        # q8k_512_quant: quantize m_gp_h (f32[ng][512]) -> hq (int8[ng][512]), hd (f32[ng][2]), hbs (f32[ng][16])
        # WG = 64 (2 waves per pair g = s2): wave 0 -> [0..255], wave 1 -> [256..511].
        # Each lane handles 8 consecutive floats (4 lanes = 32-element sub-block).
        # kernarg (32 bytes): +0 h, +8 hq, +16 hd, +24 hbs
        e("// doc: VRAM Q8_K quantizer for K=512 MoE intermediate vectors (WG=64, 1 WG per token-expert pair).")
        e("// doc: kernarg (32 B): +0 h (f32[ng][512]), +8 hq (i8[ng][512]), +16 hd (f32[ng][2]), +24 hbs (f32[ng][16]).")
        e("// kd: name=q8k_512_quant karg=32 lds=0 vgprs=32 rsrc2=RSRC2_KARG_TGIDX")
        e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
        e("  v_lshrrev_b32 v1, 5, v0")                  # wave (0 or 1)
        e("  v_readfirstlane_b32 s16, v1")
        e("  v_and_b32 v1, 31, v0")                   # lane (0..31)
        e("  v_lshlrev_b32 v2, 5, v1")                # h offset: lane * 32 bytes
        e("  v_lshlrev_b32 v3, 3, v1")                # hq offset: lane * 8 bytes
        e("  v_lshrrev_b32 v4, 2, v1")                # sub-block (0..7)
        e("  v_lshlrev_b32 v4, 2, v4")                # hbs offset: sb * 4 bytes
        e("  s_waitcnt lgkmcnt(0)")
        # base pointers for pair g = s2 and wave = s16
        e("  s_lshl_b32 s17, s2, 11")                 # g * 2048
        e("  s_lshl_b32 s18, s16, 10")                # wave * 1024
        e("  s_add_u32 s17, s17, s18")
        e("  s_add_u32 s4, s4, s17")
        e("  s_addc_u32 s5, s5, 0")
        e("  s_lshl_b32 s17, s2, 9")                  # g * 512
        e("  s_lshl_b32 s18, s16, 8")                 # wave * 256
        e("  s_add_u32 s17, s17, s18")
        e("  s_add_u32 s6, s6, s17")
        e("  s_addc_u32 s7, s7, 0")
        e("  s_lshl_b32 s17, s2, 3")                  # g * 8
        e("  s_lshl_b32 s18, s16, 2")                 # wave * 4
        e("  s_add_u32 s17, s17, s18")
        e("  s_add_u32 s8, s8, s17")
        e("  s_addc_u32 s9, s9, 0")
        e("  s_lshl_b32 s17, s2, 6")                  # g * 64
        e("  s_lshl_b32 s18, s16, 5")                 # wave * 32
        e("  s_add_u32 s17, s17, s18")
        e("  s_add_u32 s10, s10, s17")
        e("  s_addc_u32 s11, s11, 0")
        # load 8 floats into v8..v15
        e("  global_load_dwordx4 v[8:11], v2, s[4:5]")
        e("  global_load_dwordx4 v[12:15], v2, s[4:5] offset:16")
        e("  s_mov_b32 s20, 0x7fffffff")
        e("  s_mov_b32 s21, 0x0d800000")              # ~1e-30f (2^-100)
        e("  s_mov_b32 s22, 0x42fe0000")              # 127.0f
        e("  s_mov_b32 s23, 0x3c010204")              # 1.0f / 127.0f
        e("  s_waitcnt vmcnt(0)")
        # amax over v8..v15 -> v16
        e("  v_and_b32 v16, s20, v8")
        for i in range(9, 16):
            e(f"  v_and_b32 v17, s20, v{i}")
            e("  v_max_f32 v16, v16, v17")
        for m in (16, 8, 4, 2, 1):
            e(f"  ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,{m})")
            e("  s_waitcnt lgkmcnt(0)")
            e("  v_max_f32 v16, v16, v17")
        e("  v_max_f32 v16, v16, s21")                # amax = max(amax, 2^-100)
        e("  v_mul_f32 v18, v16, s23")                # d = amax / 127.0
        e("  v_rcp_f32 v19, v16")
        e("  v_mul_f32 v19, v19, s22")                # inv_d = 127.0 / amax
        # quantize v8..v15 -> int32 in v8..v15, sum -> v20
        e("  v_mov_b32 v20, 0")
        e("  s_mov_b32 s24, 0xc2fe0000")              # -127.0f
        for i in range(8, 16):
            e(f"  v_mul_f32 v{i}, v{i}, v19")
            e(f"  v_max_f32 v{i}, v{i}, s24")
            e(f"  v_min_f32 v{i}, v{i}, s22")
            e(f"  v_rndne_f32 v{i}, v{i}")
            e(f"  v_cvt_i32_f32 v{i}, v{i}")
            e(f"  v_add_nc_u32 v20, v20, v{i}")
        # pack 8 int8s into v22:v23
        e("  s_mov_b32 s25, 0xff")
        for grp, dst in ((8, 22), (12, 23)):
            e(f"  v_and_b32 v{dst}, s25, v{grp}")
            for k in range(1, 4):
                e(f"  v_and_b32 v17, s25, v{grp + k}")
                e(f"  v_lshlrev_b32 v17, {8 * k}, v17")
                e(f"  v_or_b32 v{dst}, v{dst}, v17")
        e("  global_store_dwordx2 v3, v[22:23], s[6:7]")
        # reduce sub-block sum v20 across 4 consecutive lanes (SWAP 2, 1)
        for m in (2, 1):
            e(f"  ds_swizzle_b32 v17, v20 offset:swizzle(SWAP,{m})")
            e("  s_waitcnt lgkmcnt(0)")
            e("  v_add_nc_u32 v20, v20, v17")
        e("  v_cvt_f32_i32 v20, v20")
        e("  v_mul_f32 v20, v20, v18")                # hbs = sum_32(hq) * d
        e("  s_mov_b32 exec_lo, 0x11111111")
        e("  global_store_dword v4, v20, s[10:11]")
        e("  s_mov_b32 exec_lo, 1")
        e("  v_mov_b32 v2, 0")
        e("  global_store_dword v2, v18, s[8:9]")
        e("  s_endpgm")

print("\n".join(o))
