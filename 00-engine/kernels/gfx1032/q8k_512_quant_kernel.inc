; q8k_512_quant_kernel.inc - RDNA2 (gfx1032).
;   VRAM Q8_K quantizer for K=512 MoE intermediate vectors (WG=64, 1 WG per token-expert pair).
;   kernarg (32 B): +0 h (f32[ng][512]), +8 hq (i8[ng][512]), +16 hd (f32[ng][2]), +24 hbs (f32[ng][16]).
; Generated from q8k_512_quant_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_q8k_512_quant_kd, amd_q8k_512_quant_code, 32, 0, RSRC1_GFX10(32), RSRC2_KARG_TGIDX
amd_q8k_512_quant_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 16, V(1)               ; v_readfirstlane_b32 s16, v1
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0                     ; v_and_b32_e32 v1, 31, v0
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(5), 1                  ; v_lshlrev_b32_e32 v2, 5, v1
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(3), 1                  ; v_lshlrev_b32_e32 v3, 3, v1
    V_VOP2      VOP2_LSHRREV_B32, 4, IK(2), 1                  ; v_lshrrev_b32_e32 v4, 2, v1
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 4                  ; v_lshlrev_b32_e32 v4, 2, v4
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHL_B32, 17, 2, IK(11)                   ; s_lshl_b32 s17, s2, 11
    S_SOP2      SOP2_LSHL_B32, 18, 16, IK(10)                  ; s_lshl_b32 s18, s16, 10
    S_SOP2      SOP2_ADD_U32, 17, 17, 18                       ; s_add_u32 s17, s17, s18
    S_SOP2      SOP2_ADD_U32, 4, 4, 17                         ; s_add_u32 s4, s4, s17
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    S_SOP2      SOP2_LSHL_B32, 17, 2, IK(9)                    ; s_lshl_b32 s17, s2, 9
    S_SOP2      SOP2_LSHL_B32, 18, 16, IK(8)                   ; s_lshl_b32 s18, s16, 8
    S_SOP2      SOP2_ADD_U32, 17, 17, 18                       ; s_add_u32 s17, s17, s18
    S_SOP2      SOP2_ADD_U32, 6, 6, 17                         ; s_add_u32 s6, s6, s17
    S_SOP2      SOP2_ADDC_U32, 7, 7, IK(0)                     ; s_addc_u32 s7, s7, 0
    S_SOP2      SOP2_LSHL_B32, 17, 2, IK(3)                    ; s_lshl_b32 s17, s2, 3
    S_SOP2      SOP2_LSHL_B32, 18, 16, IK(2)                   ; s_lshl_b32 s18, s16, 2
    S_SOP2      SOP2_ADD_U32, 17, 17, 18                       ; s_add_u32 s17, s17, s18
    S_SOP2      SOP2_ADD_U32, 8, 8, 17                         ; s_add_u32 s8, s8, s17
    S_SOP2      SOP2_ADDC_U32, 9, 9, IK(0)                     ; s_addc_u32 s9, s9, 0
    S_SOP2      SOP2_LSHL_B32, 17, 2, IK(6)                    ; s_lshl_b32 s17, s2, 6
    S_SOP2      SOP2_LSHL_B32, 18, 16, IK(5)                   ; s_lshl_b32 s18, s16, 5
    S_SOP2      SOP2_ADD_U32, 17, 17, 18                       ; s_add_u32 s17, s17, s18
    S_SOP2      SOP2_ADD_U32, 10, 10, 17                       ; s_add_u32 s10, s10, s17
    S_SOP2      SOP2_ADDC_U32, 11, 11, IK(0)                   ; s_addc_u32 s11, s11, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 8, 2, 4, 0                ; global_load_dwordx4 v[8:11], v2, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 12, 2, 4, 16              ; global_load_dwordx4 v[12:15], v2, s[4:5] offset:16
    S_SOP1      SOP1_MOV_B32, 20, LIT                          ; s_mov_b32 s20, 0x7fffffff
    dd          0x7FFFFFFF
    S_SOP1      SOP1_MOV_B32, 21, LIT                          ; s_mov_b32 s21, 0xd800000
    dd          0x0D800000
    S_SOP1      SOP1_MOV_B32, 22, LIT                          ; s_mov_b32 s22, 0x42fe0000
    dd          0x42FE0000
    S_SOP1      SOP1_MOV_B32, 23, LIT                          ; s_mov_b32 s23, 0x3c010204
    dd          0x3C010204
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_AND_B32, 16, 20, 8                        ; v_and_b32_e32 v16, s20, v8
    V_VOP2      VOP2_AND_B32, 17, 20, 9                        ; v_and_b32_e32 v17, s20, v9
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    V_VOP2      VOP2_AND_B32, 17, 20, 10                       ; v_and_b32_e32 v17, s20, v10
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    V_VOP2      VOP2_AND_B32, 17, 20, 11                       ; v_and_b32_e32 v17, s20, v11
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    V_VOP2      VOP2_AND_B32, 17, 20, 12                       ; v_and_b32_e32 v17, s20, v12
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    V_VOP2      VOP2_AND_B32, 17, 20, 13                       ; v_and_b32_e32 v17, s20, v13
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    V_VOP2      VOP2_AND_B32, 17, 20, 14                       ; v_and_b32_e32 v17, s20, v14
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    V_VOP2      VOP2_AND_B32, 17, 20, 15                       ; v_and_b32_e32 v17, s20, v15
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    DS_OP       DS_SWIZZLE_B32, 17, 16, 0, 0, 0x401f           ; ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    DS_OP       DS_SWIZZLE_B32, 17, 16, 0, 0, 0x201f           ; ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    DS_OP       DS_SWIZZLE_B32, 17, 16, 0, 0, 0x101f           ; ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    DS_OP       DS_SWIZZLE_B32, 17, 16, 0, 0, 0x81f            ; ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    DS_OP       DS_SWIZZLE_B32, 17, 16, 0, 0, 0x41f            ; ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    V_VOP3      VOP3_MAX_F32, 16, V(16), 21, IK(0), 0x0, 0x0   ; v_max_f32_e64 v16, v16, s21
    V_VOP3      VOP3_MUL_F32, 18, V(16), 23, IK(0), 0x0, 0x0   ; v_mul_f32_e64 v18, v16, s23
    V_VOP1      VOP1_RCP_F32, 19, V(16)                        ; v_rcp_f32_e32 v19, v16
    V_VOP3      VOP3_MUL_F32, 19, V(19), 22, IK(0), 0x0, 0x0   ; v_mul_f32_e64 v19, v19, s22
    V_VOP1      VOP1_MOV_B32, 20, IK(0)                        ; v_mov_b32_e32 v20, 0
    S_SOP1      SOP1_MOV_B32, 24, LIT                          ; s_mov_b32 s24, 0xc2fe0000
    dd          0xC2FE0000
    V_VOP2      VOP2_MUL_F32, 8, V(8), 19                      ; v_mul_f32_e32 v8, v8, v19
    V_VOP3      VOP3_MAX_F32, 8, V(8), 24, IK(0), 0x0, 0x0     ; v_max_f32_e64 v8, v8, s24
    V_VOP3      VOP3_MIN_F32, 8, V(8), 22, IK(0), 0x0, 0x0     ; v_min_f32_e64 v8, v8, s22
    V_VOP1      VOP1_RNDNE_F32, 8, V(8)                        ; v_rndne_f32_e32 v8, v8
    V_VOP1      VOP1_CVT_I32_F32, 8, V(8)                      ; v_cvt_i32_f32_e32 v8, v8
    V_VOP2      VOP2_ADD_NC_U32, 20, V(20), 8                  ; v_add_nc_u32_e32 v20, v20, v8
    V_VOP2      VOP2_MUL_F32, 9, V(9), 19                      ; v_mul_f32_e32 v9, v9, v19
    V_VOP3      VOP3_MAX_F32, 9, V(9), 24, IK(0), 0x0, 0x0     ; v_max_f32_e64 v9, v9, s24
    V_VOP3      VOP3_MIN_F32, 9, V(9), 22, IK(0), 0x0, 0x0     ; v_min_f32_e64 v9, v9, s22
    V_VOP1      VOP1_RNDNE_F32, 9, V(9)                        ; v_rndne_f32_e32 v9, v9
    V_VOP1      VOP1_CVT_I32_F32, 9, V(9)                      ; v_cvt_i32_f32_e32 v9, v9
    V_VOP2      VOP2_ADD_NC_U32, 20, V(20), 9                  ; v_add_nc_u32_e32 v20, v20, v9
    V_VOP2      VOP2_MUL_F32, 10, V(10), 19                    ; v_mul_f32_e32 v10, v10, v19
    V_VOP3      VOP3_MAX_F32, 10, V(10), 24, IK(0), 0x0, 0x0   ; v_max_f32_e64 v10, v10, s24
    V_VOP3      VOP3_MIN_F32, 10, V(10), 22, IK(0), 0x0, 0x0   ; v_min_f32_e64 v10, v10, s22
    V_VOP1      VOP1_RNDNE_F32, 10, V(10)                      ; v_rndne_f32_e32 v10, v10
    V_VOP1      VOP1_CVT_I32_F32, 10, V(10)                    ; v_cvt_i32_f32_e32 v10, v10
    V_VOP2      VOP2_ADD_NC_U32, 20, V(20), 10                 ; v_add_nc_u32_e32 v20, v20, v10
    V_VOP2      VOP2_MUL_F32, 11, V(11), 19                    ; v_mul_f32_e32 v11, v11, v19
    V_VOP3      VOP3_MAX_F32, 11, V(11), 24, IK(0), 0x0, 0x0   ; v_max_f32_e64 v11, v11, s24
    V_VOP3      VOP3_MIN_F32, 11, V(11), 22, IK(0), 0x0, 0x0   ; v_min_f32_e64 v11, v11, s22
    V_VOP1      VOP1_RNDNE_F32, 11, V(11)                      ; v_rndne_f32_e32 v11, v11
    V_VOP1      VOP1_CVT_I32_F32, 11, V(11)                    ; v_cvt_i32_f32_e32 v11, v11
    V_VOP2      VOP2_ADD_NC_U32, 20, V(20), 11                 ; v_add_nc_u32_e32 v20, v20, v11
    V_VOP2      VOP2_MUL_F32, 12, V(12), 19                    ; v_mul_f32_e32 v12, v12, v19
    V_VOP3      VOP3_MAX_F32, 12, V(12), 24, IK(0), 0x0, 0x0   ; v_max_f32_e64 v12, v12, s24
    V_VOP3      VOP3_MIN_F32, 12, V(12), 22, IK(0), 0x0, 0x0   ; v_min_f32_e64 v12, v12, s22
    V_VOP1      VOP1_RNDNE_F32, 12, V(12)                      ; v_rndne_f32_e32 v12, v12
    V_VOP1      VOP1_CVT_I32_F32, 12, V(12)                    ; v_cvt_i32_f32_e32 v12, v12
    V_VOP2      VOP2_ADD_NC_U32, 20, V(20), 12                 ; v_add_nc_u32_e32 v20, v20, v12
    V_VOP2      VOP2_MUL_F32, 13, V(13), 19                    ; v_mul_f32_e32 v13, v13, v19
    V_VOP3      VOP3_MAX_F32, 13, V(13), 24, IK(0), 0x0, 0x0   ; v_max_f32_e64 v13, v13, s24
    V_VOP3      VOP3_MIN_F32, 13, V(13), 22, IK(0), 0x0, 0x0   ; v_min_f32_e64 v13, v13, s22
    V_VOP1      VOP1_RNDNE_F32, 13, V(13)                      ; v_rndne_f32_e32 v13, v13
    V_VOP1      VOP1_CVT_I32_F32, 13, V(13)                    ; v_cvt_i32_f32_e32 v13, v13
    V_VOP2      VOP2_ADD_NC_U32, 20, V(20), 13                 ; v_add_nc_u32_e32 v20, v20, v13
    V_VOP2      VOP2_MUL_F32, 14, V(14), 19                    ; v_mul_f32_e32 v14, v14, v19
    V_VOP3      VOP3_MAX_F32, 14, V(14), 24, IK(0), 0x0, 0x0   ; v_max_f32_e64 v14, v14, s24
    V_VOP3      VOP3_MIN_F32, 14, V(14), 22, IK(0), 0x0, 0x0   ; v_min_f32_e64 v14, v14, s22
    V_VOP1      VOP1_RNDNE_F32, 14, V(14)                      ; v_rndne_f32_e32 v14, v14
    V_VOP1      VOP1_CVT_I32_F32, 14, V(14)                    ; v_cvt_i32_f32_e32 v14, v14
    V_VOP2      VOP2_ADD_NC_U32, 20, V(20), 14                 ; v_add_nc_u32_e32 v20, v20, v14
    V_VOP2      VOP2_MUL_F32, 15, V(15), 19                    ; v_mul_f32_e32 v15, v15, v19
    V_VOP3      VOP3_MAX_F32, 15, V(15), 24, IK(0), 0x0, 0x0   ; v_max_f32_e64 v15, v15, s24
    V_VOP3      VOP3_MIN_F32, 15, V(15), 22, IK(0), 0x0, 0x0   ; v_min_f32_e64 v15, v15, s22
    V_VOP1      VOP1_RNDNE_F32, 15, V(15)                      ; v_rndne_f32_e32 v15, v15
    V_VOP1      VOP1_CVT_I32_F32, 15, V(15)                    ; v_cvt_i32_f32_e32 v15, v15
    V_VOP2      VOP2_ADD_NC_U32, 20, V(20), 15                 ; v_add_nc_u32_e32 v20, v20, v15
    S_SOP1      SOP1_MOV_B32, 25, LIT                          ; s_mov_b32 s25, 0xff
    dd          0x000000FF
    V_VOP2      VOP2_AND_B32, 22, 25, 8                        ; v_and_b32_e32 v22, s25, v8
    V_VOP2      VOP2_AND_B32, 17, 25, 9                        ; v_and_b32_e32 v17, s25, v9
    V_VOP2      VOP2_LSHLREV_B32, 17, IK(8), 17                ; v_lshlrev_b32_e32 v17, 8, v17
    V_VOP2      VOP2_OR_B32, 22, V(22), 17                     ; v_or_b32_e32 v22, v22, v17
    V_VOP2      VOP2_AND_B32, 17, 25, 10                       ; v_and_b32_e32 v17, s25, v10
    V_VOP2      VOP2_LSHLREV_B32, 17, IK(16), 17               ; v_lshlrev_b32_e32 v17, 16, v17
    V_VOP2      VOP2_OR_B32, 22, V(22), 17                     ; v_or_b32_e32 v22, v22, v17
    V_VOP2      VOP2_AND_B32, 17, 25, 11                       ; v_and_b32_e32 v17, s25, v11
    V_VOP2      VOP2_LSHLREV_B32, 17, IK(24), 17               ; v_lshlrev_b32_e32 v17, 24, v17
    V_VOP2      VOP2_OR_B32, 22, V(22), 17                     ; v_or_b32_e32 v22, v22, v17
    V_VOP2      VOP2_AND_B32, 23, 25, 12                       ; v_and_b32_e32 v23, s25, v12
    V_VOP2      VOP2_AND_B32, 17, 25, 13                       ; v_and_b32_e32 v17, s25, v13
    V_VOP2      VOP2_LSHLREV_B32, 17, IK(8), 17                ; v_lshlrev_b32_e32 v17, 8, v17
    V_VOP2      VOP2_OR_B32, 23, V(23), 17                     ; v_or_b32_e32 v23, v23, v17
    V_VOP2      VOP2_AND_B32, 17, 25, 14                       ; v_and_b32_e32 v17, s25, v14
    V_VOP2      VOP2_LSHLREV_B32, 17, IK(16), 17               ; v_lshlrev_b32_e32 v17, 16, v17
    V_VOP2      VOP2_OR_B32, 23, V(23), 17                     ; v_or_b32_e32 v23, v23, v17
    V_VOP2      VOP2_AND_B32, 17, 25, 15                       ; v_and_b32_e32 v17, s25, v15
    V_VOP2      VOP2_LSHLREV_B32, 17, IK(24), 17               ; v_lshlrev_b32_e32 v17, 24, v17
    V_VOP2      VOP2_OR_B32, 23, V(23), 17                     ; v_or_b32_e32 v23, v23, v17
    G_STOREX    GLOBAL_STORE_DWORDX2, 3, 22, 6, 0              ; global_store_dwordx2 v3, v[22:23], s[6:7]
    DS_OP       DS_SWIZZLE_B32, 17, 20, 0, 0, 0x81f            ; ds_swizzle_b32 v17, v20 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 20, V(20), 17                 ; v_add_nc_u32_e32 v20, v20, v17
    DS_OP       DS_SWIZZLE_B32, 17, 20, 0, 0, 0x41f            ; ds_swizzle_b32 v17, v20 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 20, V(20), 17                 ; v_add_nc_u32_e32 v20, v20, v17
    V_VOP1      VOP1_CVT_F32_I32, 20, V(20)                    ; v_cvt_f32_i32_e32 v20, v20
    V_VOP2      VOP2_MUL_F32, 20, V(20), 18                    ; v_mul_f32_e32 v20, v20, v18
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, LIT                   ; s_mov_b32 exec_lo, 0x11111111
    dd          0x11111111
    G_STOREX    GLOBAL_STORE_DWORD, 4, 20, 10, 0               ; global_store_dword v4, v20, s[10:11]
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    V_VOP1      VOP1_MOV_B32, 2, IK(0)                         ; v_mov_b32_e32 v2, 0
    G_STOREX    GLOBAL_STORE_DWORD, 2, 18, 8, 0                ; global_store_dword v2, v18, s[8:9]
    S_ENDPGM                                                   ; s_endpgm
amd_q8k_512_quant_code_end:
    S_CODE_END_PAD
amd_q8k_512_quant_end:
%define AMD_Q8K_512_QUANT_SIZE (amd_q8k_512_quant_end - amd_q8k_512_quant_kd)
