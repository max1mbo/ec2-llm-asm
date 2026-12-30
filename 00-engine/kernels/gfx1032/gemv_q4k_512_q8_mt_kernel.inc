; gemv_q4k_512_q8_mt_kernel.inc - RDNA2 (gfx1032).
;   RDNA2 DP4A (v_dot4_i32_i8) Q4_K MoE down projection (NT=4, 112 VGPRs).
;   Fixed shape K=512, N=2048, Q8_K quantized hidden activations (hq, hd, hbs), ntok in 1..4.
;   kernarg (48 B): +0 W_dn, +8 hq, +16 hd, +24 hbs, +32 y (f32[ntok][2048]), +40 ntok.
; Generated from gemv_q4k_512_q8_mt_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_gemv_q4k_512_q8_mt_kd, amd_gemv_q4k_512_q8_mt_code, 48, 0, RSRC1_GFX10(112), RSRC2_KARG_TGIDX
amd_gemv_q4k_512_q8_mt_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 0x20                 ; s_load_dwordx4 s[12:15], s[0:1], 0x20
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 16, V(1)               ; v_readfirstlane_b32 s16, v1
    V_VOP2      VOP2_AND_B32, 1, IK(15), 0                     ; v_and_b32_e32 v1, 15, v0
    V_VOP3      VOP3_BFE_U32, 7, V(0), IK(4), IK(1), 0x0, 0x0  ; v_bfe_u32 v7, v0, 4, 1
    S_SOP2      SOP2_LSHL_B32, 17, 2, IK(6)                    ; s_lshl_b32 s17, s2, 6
    S_SOP2      SOP2_LSHL_B32, 16, 16, IK(3)                   ; s_lshl_b32 s16, s16, 3
    S_SOP2      SOP2_ADD_U32, 16, 17, 16                       ; s_add_u32 s16, s17, s16
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(5), 1                  ; v_lshlrev_b32_e32 v2, 5, v1
    V_VOP2      VOP2_LSHRREV_B32, 8, IK(3), 1                  ; v_lshrrev_b32_e32 v8, 3, v1
    V_VOP2      VOP2_LSHLREV_B32, 8, IK(2), 8                  ; v_lshlrev_b32_e32 v8, 2, v8
    V_VOP2      VOP2_LSHLREV_B32, 9, IK(2), 1                  ; v_lshlrev_b32_e32 v9, 2, v1
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(4), 1                  ; v_lshlrev_b32_e32 v3, 4, v1
    V_VOP2      VOP2_LSHLREV_B32, 6, IK(10), 7                 ; v_lshlrev_b32_e32 v6, 10, v7
    V_VOP2      VOP2_ADD_NC_U32, 3, V(3), 6                    ; v_add_nc_u32_e32 v3, v3, v6
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(1), 1                  ; v_lshlrev_b32_e32 v4, 1, v1
    V_VOP2      VOP2_LSHLREV_B32, 6, IK(7), 7                  ; v_lshlrev_b32_e32 v6, 7, v7
    V_VOP2      VOP2_ADD_NC_U32, 4, V(4), 6                    ; v_add_nc_u32_e32 v4, v4, v6
    V_VOP2      VOP2_LSHRREV_B32, 5, IK(3), 1                  ; v_lshrrev_b32_e32 v5, 3, v1
    V_VOP2      VOP2_LSHLREV_B32, 5, IK(2), 5                  ; v_lshlrev_b32_e32 v5, 2, v5
    V_VOP2      VOP2_LSHLREV_B32, 6, IK(5), 7                  ; v_lshlrev_b32_e32 v6, 5, v7
    V_VOP2      VOP2_ADD_NC_U32, 5, V(5), 6                    ; v_add_nc_u32_e32 v5, v5, v6
    V_VOP1      VOP1_MOV_B32, 80, IK(0)                        ; v_mov_b32_e32 v80, 0
    V_VOP1      VOP1_MOV_B32, 81, IK(0)                        ; v_mov_b32_e32 v81, 0
    V_VOP1      VOP1_MOV_B32, 82, IK(0)                        ; v_mov_b32_e32 v82, 0
    V_VOP1      VOP1_MOV_B32, 83, IK(0)                        ; v_mov_b32_e32 v83, 0
    V_VOP1      VOP1_MOV_B32, 84, IK(0)                        ; v_mov_b32_e32 v84, 0
    V_VOP1      VOP1_MOV_B32, 85, IK(0)                        ; v_mov_b32_e32 v85, 0
    V_VOP1      VOP1_MOV_B32, 86, IK(0)                        ; v_mov_b32_e32 v86, 0
    V_VOP1      VOP1_MOV_B32, 87, IK(0)                        ; v_mov_b32_e32 v87, 0
    V_VOP1      VOP1_MOV_B32, 88, IK(0)                        ; v_mov_b32_e32 v88, 0
    V_VOP1      VOP1_MOV_B32, 89, IK(0)                        ; v_mov_b32_e32 v89, 0
    V_VOP1      VOP1_MOV_B32, 90, IK(0)                        ; v_mov_b32_e32 v90, 0
    V_VOP1      VOP1_MOV_B32, 91, IK(0)                        ; v_mov_b32_e32 v91, 0
    V_VOP1      VOP1_MOV_B32, 92, IK(0)                        ; v_mov_b32_e32 v92, 0
    V_VOP1      VOP1_MOV_B32, 93, IK(0)                        ; v_mov_b32_e32 v93, 0
    V_VOP1      VOP1_MOV_B32, 94, IK(0)                        ; v_mov_b32_e32 v94, 0
    V_VOP1      VOP1_MOV_B32, 95, IK(0)                        ; v_mov_b32_e32 v95, 0
    S_SOP1      SOP1_MOV_B32, 27, LIT                          ; s_mov_b32 s27, 0xf0f0f0f
    dd          0x0F0F0F0F
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_SUB_U32, 19, 14, IK(1)                    ; s_sub_u32 s19, s14, 1
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(0)                    ; s_min_u32 s17, s19, 0
    S_SOP2      SOP2_LSHL_B32, 18, 17, IK(9)                   ; s_lshl_b32 s18, s17, 9
    S_SOP2      SOP2_ADD_U32, 32, 6, 18                        ; s_add_u32 s32, s6, s18
    S_SOP2      SOP2_ADDC_U32, 33, 7, IK(0)                    ; s_addc_u32 s33, s7, 0
    S_SOP2      SOP2_LSHL_B32, 18, 17, IK(3)                   ; s_lshl_b32 s18, s17, 3
    S_SOP2      SOP2_ADD_U32, 40, 8, 18                        ; s_add_u32 s40, s8, s18
    S_SOP2      SOP2_ADDC_U32, 41, 9, IK(0)                    ; s_addc_u32 s41, s9, 0
    S_SOP2      SOP2_LSHL_B32, 18, 17, IK(6)                   ; s_lshl_b32 s18, s17, 6
    S_SOP2      SOP2_ADD_U32, 48, 10, 18                       ; s_add_u32 s48, s10, s18
    S_SOP2      SOP2_ADDC_U32, 49, 11, IK(0)                   ; s_addc_u32 s49, s11, 0
    S_SOPK      SOPK_MOVK_I32, 18, 0x0                         ; s_movk_i32 s18, 0x0
    S_SOP2      SOP2_ADD_U32, 56, 12, 18                       ; s_add_u32 s56, s12, s18
    S_SOP2      SOP2_ADDC_U32, 57, 13, IK(0)                   ; s_addc_u32 s57, s13, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(1)                    ; s_min_u32 s17, s19, 1
    S_SOP2      SOP2_LSHL_B32, 18, 17, IK(9)                   ; s_lshl_b32 s18, s17, 9
    S_SOP2      SOP2_ADD_U32, 34, 6, 18                        ; s_add_u32 s34, s6, s18
    S_SOP2      SOP2_ADDC_U32, 35, 7, IK(0)                    ; s_addc_u32 s35, s7, 0
    S_SOP2      SOP2_LSHL_B32, 18, 17, IK(3)                   ; s_lshl_b32 s18, s17, 3
    S_SOP2      SOP2_ADD_U32, 42, 8, 18                        ; s_add_u32 s42, s8, s18
    S_SOP2      SOP2_ADDC_U32, 43, 9, IK(0)                    ; s_addc_u32 s43, s9, 0
    S_SOP2      SOP2_LSHL_B32, 18, 17, IK(6)                   ; s_lshl_b32 s18, s17, 6
    S_SOP2      SOP2_ADD_U32, 50, 10, 18                       ; s_add_u32 s50, s10, s18
    S_SOP2      SOP2_ADDC_U32, 51, 11, IK(0)                   ; s_addc_u32 s51, s11, 0
    S_SOPK      SOPK_MOVK_I32, 18, 0x2000                      ; s_movk_i32 s18, 0x2000
    S_SOP2      SOP2_ADD_U32, 58, 12, 18                       ; s_add_u32 s58, s12, s18
    S_SOP2      SOP2_ADDC_U32, 59, 13, IK(0)                   ; s_addc_u32 s59, s13, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(2)                    ; s_min_u32 s17, s19, 2
    S_SOP2      SOP2_LSHL_B32, 18, 17, IK(9)                   ; s_lshl_b32 s18, s17, 9
    S_SOP2      SOP2_ADD_U32, 36, 6, 18                        ; s_add_u32 s36, s6, s18
    S_SOP2      SOP2_ADDC_U32, 37, 7, IK(0)                    ; s_addc_u32 s37, s7, 0
    S_SOP2      SOP2_LSHL_B32, 18, 17, IK(3)                   ; s_lshl_b32 s18, s17, 3
    S_SOP2      SOP2_ADD_U32, 44, 8, 18                        ; s_add_u32 s44, s8, s18
    S_SOP2      SOP2_ADDC_U32, 45, 9, IK(0)                    ; s_addc_u32 s45, s9, 0
    S_SOP2      SOP2_LSHL_B32, 18, 17, IK(6)                   ; s_lshl_b32 s18, s17, 6
    S_SOP2      SOP2_ADD_U32, 52, 10, 18                       ; s_add_u32 s52, s10, s18
    S_SOP2      SOP2_ADDC_U32, 53, 11, IK(0)                   ; s_addc_u32 s53, s11, 0
    S_SOPK      SOPK_MOVK_I32, 18, 0x4000                      ; s_movk_i32 s18, 0x4000
    S_SOP2      SOP2_ADD_U32, 60, 12, 18                       ; s_add_u32 s60, s12, s18
    S_SOP2      SOP2_ADDC_U32, 61, 13, IK(0)                   ; s_addc_u32 s61, s13, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(3)                    ; s_min_u32 s17, s19, 3
    S_SOP2      SOP2_LSHL_B32, 18, 17, IK(9)                   ; s_lshl_b32 s18, s17, 9
    S_SOP2      SOP2_ADD_U32, 38, 6, 18                        ; s_add_u32 s38, s6, s18
    S_SOP2      SOP2_ADDC_U32, 39, 7, IK(0)                    ; s_addc_u32 s39, s7, 0
    S_SOP2      SOP2_LSHL_B32, 18, 17, IK(3)                   ; s_lshl_b32 s18, s17, 3
    S_SOP2      SOP2_ADD_U32, 46, 8, 18                        ; s_add_u32 s46, s8, s18
    S_SOP2      SOP2_ADDC_U32, 47, 9, IK(0)                    ; s_addc_u32 s47, s9, 0
    S_SOP2      SOP2_LSHL_B32, 18, 17, IK(6)                   ; s_lshl_b32 s18, s17, 6
    S_SOP2      SOP2_ADD_U32, 54, 10, 18                       ; s_add_u32 s54, s10, s18
    S_SOP2      SOP2_ADDC_U32, 55, 11, IK(0)                   ; s_addc_u32 s55, s11, 0
    S_SOPK      SOPK_MOVK_I32, 18, 0x6000                      ; s_movk_i32 s18, 0x6000
    S_SOP2      SOP2_ADD_U32, 62, 12, 18                       ; s_add_u32 s62, s12, s18
    S_SOP2      SOP2_ADDC_U32, 63, 13, IK(0)                   ; s_addc_u32 s63, s13, 0
    S_SOP2      SOP2_ADD_U32, 20, 4, LIT                       ; s_add_u32 s20, s4, 0x80000
    dd          0x00080000
    S_SOP2      SOP2_ADDC_U32, 21, 5, IK(0)                    ; s_addc_u32 s21, s5, 0
    S_SOP2      SOP2_ADD_U32, 22, 20, LIT                      ; s_add_u32 s22, s20, 0x10000
    dd          0x00010000
    S_SOP2      SOP2_ADDC_U32, 23, 21, IK(0)                   ; s_addc_u32 s23, s21, 0
    S_SOP2      SOP2_LSHL_B32, 17, 16, IK(8)                   ; s_lshl_b32 s17, s16, 8
    S_SOP2      SOP2_ADD_U32, 64, 4, 17                        ; s_add_u32 s64, s4, s17
    S_SOP2      SOP2_ADDC_U32, 65, 5, IK(0)                    ; s_addc_u32 s65, s5, 0
    S_SOP2      SOP2_ADD_U32, 66, 64, LIT                      ; s_add_u32 s66, s64, 0x100
    dd          0x00000100
    S_SOP2      SOP2_ADDC_U32, 67, 65, IK(0)                   ; s_addc_u32 s67, s65, 0
    S_SOP2      SOP2_ADD_U32, 68, 66, LIT                      ; s_add_u32 s68, s66, 0x100
    dd          0x00000100
    S_SOP2      SOP2_ADDC_U32, 69, 67, IK(0)                   ; s_addc_u32 s69, s67, 0
    S_SOP2      SOP2_ADD_U32, 70, 68, LIT                      ; s_add_u32 s70, s68, 0x100
    dd          0x00000100
    S_SOP2      SOP2_ADDC_U32, 71, 69, IK(0)                   ; s_addc_u32 s71, s69, 0
    S_SOP2      SOP2_LSHL_B32, 17, 16, IK(5)                   ; s_lshl_b32 s17, s16, 5
    S_SOP2      SOP2_ADD_U32, 72, 20, 17                       ; s_add_u32 s72, s20, s17
    S_SOP2      SOP2_ADDC_U32, 73, 21, IK(0)                   ; s_addc_u32 s73, s21, 0
    S_SOP2      SOP2_ADD_U32, 74, 72, IK(32)                   ; s_add_u32 s74, s72, 32
    S_SOP2      SOP2_ADDC_U32, 75, 73, IK(0)                   ; s_addc_u32 s75, s73, 0
    S_SOP2      SOP2_ADD_U32, 76, 74, IK(32)                   ; s_add_u32 s76, s74, 32
    S_SOP2      SOP2_ADDC_U32, 77, 75, IK(0)                   ; s_addc_u32 s77, s75, 0
    S_SOP2      SOP2_ADD_U32, 78, 76, IK(32)                   ; s_add_u32 s78, s76, 32
    S_SOP2      SOP2_ADDC_U32, 79, 77, IK(0)                   ; s_addc_u32 s79, s77, 0
    S_SOP2      SOP2_LSHL_B32, 17, 16, IK(3)                   ; s_lshl_b32 s17, s16, 3
    S_SOP2      SOP2_ADD_U32, 80, 22, 17                       ; s_add_u32 s80, s22, s17
    S_SOP2      SOP2_ADDC_U32, 81, 23, IK(0)                   ; s_addc_u32 s81, s23, 0
    S_SOP2      SOP2_ADD_U32, 82, 80, IK(8)                    ; s_add_u32 s82, s80, 8
    S_SOP2      SOP2_ADDC_U32, 83, 81, IK(0)                   ; s_addc_u32 s83, s81, 0
    S_SOP2      SOP2_ADD_U32, 84, 82, IK(8)                    ; s_add_u32 s84, s82, 8
    S_SOP2      SOP2_ADDC_U32, 85, 83, IK(0)                   ; s_addc_u32 s85, s83, 0
    S_SOP2      SOP2_ADD_U32, 86, 84, IK(8)                    ; s_add_u32 s86, s84, 8
    S_SOP2      SOP2_ADDC_U32, 87, 85, IK(0)                   ; s_addc_u32 s87, s85, 0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 2, 32, 0              ; global_load_dwordx4 v[16:19], v2, s[32:33]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 2, 32, 16             ; global_load_dwordx4 v[20:23], v2, s[32:33] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 48, 8, 40, 0                ; global_load_dword v48, v8, s[40:41]
    G_LOADX     GLOBAL_LOAD_DWORD, 52, 9, 48, 0                ; global_load_dword v52, v9, s[48:49]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 2, 34, 0              ; global_load_dwordx4 v[24:27], v2, s[34:35]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 2, 34, 16             ; global_load_dwordx4 v[28:31], v2, s[34:35] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 49, 8, 42, 0                ; global_load_dword v49, v8, s[42:43]
    G_LOADX     GLOBAL_LOAD_DWORD, 53, 9, 50, 0                ; global_load_dword v53, v9, s[50:51]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 2, 36, 0              ; global_load_dwordx4 v[32:35], v2, s[36:37]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 2, 36, 16             ; global_load_dwordx4 v[36:39], v2, s[36:37] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 50, 8, 44, 0                ; global_load_dword v50, v8, s[44:45]
    G_LOADX     GLOBAL_LOAD_DWORD, 54, 9, 52, 0                ; global_load_dword v54, v9, s[52:53]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 40, 2, 38, 0              ; global_load_dwordx4 v[40:43], v2, s[38:39]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 44, 2, 38, 16             ; global_load_dwordx4 v[44:47], v2, s[38:39] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 51, 8, 46, 0                ; global_load_dword v51, v8, s[46:47]
    G_LOADX     GLOBAL_LOAD_DWORD, 55, 9, 54, 0                ; global_load_dword v55, v9, s[54:55]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 56, 3, 64, 0              ; global_load_dwordx4 v[56:59], v3, s[64:65]
    G_LOADX     GLOBAL_LOAD_USHORT, 60, 4, 72, 0               ; global_load_ushort v60, v4, s[72:73]
    G_LOADX     GLOBAL_LOAD_DWORD, 61, 5, 80, 0                ; global_load_dword v61, v5, s[80:81]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 62, 3, 66, 0              ; global_load_dwordx4 v[62:65], v3, s[66:67]
    G_LOADX     GLOBAL_LOAD_USHORT, 66, 4, 74, 0               ; global_load_ushort v66, v4, s[74:75]
    G_LOADX     GLOBAL_LOAD_DWORD, 67, 5, 82, 0                ; global_load_dword v67, v5, s[82:83]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 68, 3, 68, 0              ; global_load_dwordx4 v[68:71], v3, s[68:69]
    G_LOADX     GLOBAL_LOAD_USHORT, 72, 4, 76, 0               ; global_load_ushort v72, v4, s[76:77]
    G_LOADX     GLOBAL_LOAD_DWORD, 73, 5, 84, 0                ; global_load_dword v73, v5, s[84:85]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 74, 3, 70, 0              ; global_load_dwordx4 v[74:77], v3, s[70:71]
    G_LOADX     GLOBAL_LOAD_USHORT, 78, 4, 78, 0               ; global_load_ushort v78, v4, s[78:79]
    G_LOADX     GLOBAL_LOAD_DWORD, 79, 5, 86, 0                ; global_load_dword v79, v5, s[86:87]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_MOV_B32, 96, IK(0)                        ; v_mov_b32_e32 v96, 0
    V_VOP1      VOP1_MOV_B32, 97, IK(0)                        ; v_mov_b32_e32 v97, 0
    V_VOP1      VOP1_MOV_B32, 98, IK(0)                        ; v_mov_b32_e32 v98, 0
    V_VOP1      VOP1_MOV_B32, 99, IK(0)                        ; v_mov_b32_e32 v99, 0
    V_VOP2      VOP2_AND_B32, 101, 27, 56                      ; v_and_b32_e32 v101, s27, v56
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(16), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v16, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(24), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v24, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(32), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v32, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(40), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v40, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 56               ; v_lshrrev_b32_e32 v101, 4, v56
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(20), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v20, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(28), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v28, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(36), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v36, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(44), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v44, v99
    V_VOP2      VOP2_AND_B32, 101, 27, 57                      ; v_and_b32_e32 v101, s27, v57
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(17), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v17, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(25), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v25, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(33), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v33, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(41), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v41, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 57               ; v_lshrrev_b32_e32 v101, 4, v57
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(21), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v21, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(29), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v29, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(37), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v37, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(45), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v45, v99
    V_VOP2      VOP2_AND_B32, 101, 27, 58                      ; v_and_b32_e32 v101, s27, v58
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(18), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v18, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(26), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v26, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(34), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v34, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(42), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v42, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 58               ; v_lshrrev_b32_e32 v101, 4, v58
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(22), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v22, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(30), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v30, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(38), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v38, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(46), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v46, v99
    V_VOP2      VOP2_AND_B32, 101, 27, 59                      ; v_and_b32_e32 v101, s27, v59
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(19), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v19, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(27), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v27, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(35), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v35, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(43), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v43, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 59               ; v_lshrrev_b32_e32 v101, 4, v59
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(23), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v23, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(31), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v31, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(39), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v39, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(47), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v47, v99
    V_VOP1      VOP1_CVT_F32_F16, 102, V(61)                   ; v_cvt_f32_f16_e32 v102, v61
    V_VOP1      VOP1_CVT_F32_UBYTE0, 100, V(60)                ; v_cvt_f32_ubyte0_e32 v100, v60
    V_VOP2      VOP2_MUL_F32, 102, V(102), 100                 ; v_mul_f32_e32 v102, v102, v100
    V_VOP2      VOP2_LSHRREV_B32, 103, IK(16), 61              ; v_lshrrev_b32_e32 v103, 16, v61
    V_VOP1      VOP1_CVT_F32_F16, 103, V(103)                  ; v_cvt_f32_f16_e32 v103, v103
    V_VOP1      VOP1_CVT_F32_UBYTE1, 100, V(60)                ; v_cvt_f32_ubyte1_e32 v100, v60
    V_VOP2      VOP2_MUL_F32, 103, V(103), 100                 ; v_mul_f32_e32 v103, v103, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(96)                   ; v_cvt_f32_i32_e32 v100, v96
    V_VOP2      VOP2_MUL_F32, 100, V(100), 48                  ; v_mul_f32_e32 v100, v100, v48
    V_VOP2      VOP2_FMAC_F32, 80, V(102), 100                 ; v_fmac_f32_e32 v80, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 52                  ; v_mul_f32_e32 v100, v103, v52
    V_VOP2      VOP2_SUB_F32, 80, V(80), 100                   ; v_sub_f32_e32 v80, v80, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(97)                   ; v_cvt_f32_i32_e32 v100, v97
    V_VOP2      VOP2_MUL_F32, 100, V(100), 49                  ; v_mul_f32_e32 v100, v100, v49
    V_VOP2      VOP2_FMAC_F32, 81, V(102), 100                 ; v_fmac_f32_e32 v81, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 53                  ; v_mul_f32_e32 v100, v103, v53
    V_VOP2      VOP2_SUB_F32, 81, V(81), 100                   ; v_sub_f32_e32 v81, v81, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(98)                   ; v_cvt_f32_i32_e32 v100, v98
    V_VOP2      VOP2_MUL_F32, 100, V(100), 50                  ; v_mul_f32_e32 v100, v100, v50
    V_VOP2      VOP2_FMAC_F32, 82, V(102), 100                 ; v_fmac_f32_e32 v82, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 54                  ; v_mul_f32_e32 v100, v103, v54
    V_VOP2      VOP2_SUB_F32, 82, V(82), 100                   ; v_sub_f32_e32 v82, v82, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(99)                   ; v_cvt_f32_i32_e32 v100, v99
    V_VOP2      VOP2_MUL_F32, 100, V(100), 51                  ; v_mul_f32_e32 v100, v100, v51
    V_VOP2      VOP2_FMAC_F32, 83, V(102), 100                 ; v_fmac_f32_e32 v83, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 55                  ; v_mul_f32_e32 v100, v103, v55
    V_VOP2      VOP2_SUB_F32, 83, V(83), 100                   ; v_sub_f32_e32 v83, v83, v100
    V_VOP1      VOP1_MOV_B32, 96, IK(0)                        ; v_mov_b32_e32 v96, 0
    V_VOP1      VOP1_MOV_B32, 97, IK(0)                        ; v_mov_b32_e32 v97, 0
    V_VOP1      VOP1_MOV_B32, 98, IK(0)                        ; v_mov_b32_e32 v98, 0
    V_VOP1      VOP1_MOV_B32, 99, IK(0)                        ; v_mov_b32_e32 v99, 0
    V_VOP2      VOP2_AND_B32, 101, 27, 62                      ; v_and_b32_e32 v101, s27, v62
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(16), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v16, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(24), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v24, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(32), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v32, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(40), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v40, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 62               ; v_lshrrev_b32_e32 v101, 4, v62
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(20), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v20, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(28), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v28, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(36), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v36, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(44), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v44, v99
    V_VOP2      VOP2_AND_B32, 101, 27, 63                      ; v_and_b32_e32 v101, s27, v63
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(17), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v17, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(25), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v25, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(33), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v33, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(41), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v41, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 63               ; v_lshrrev_b32_e32 v101, 4, v63
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(21), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v21, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(29), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v29, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(37), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v37, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(45), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v45, v99
    V_VOP2      VOP2_AND_B32, 101, 27, 64                      ; v_and_b32_e32 v101, s27, v64
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(18), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v18, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(26), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v26, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(34), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v34, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(42), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v42, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 64               ; v_lshrrev_b32_e32 v101, 4, v64
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(22), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v22, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(30), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v30, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(38), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v38, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(46), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v46, v99
    V_VOP2      VOP2_AND_B32, 101, 27, 65                      ; v_and_b32_e32 v101, s27, v65
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(19), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v19, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(27), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v27, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(35), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v35, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(43), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v43, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 65               ; v_lshrrev_b32_e32 v101, 4, v65
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(23), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v23, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(31), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v31, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(39), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v39, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(47), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v47, v99
    V_VOP1      VOP1_CVT_F32_F16, 102, V(67)                   ; v_cvt_f32_f16_e32 v102, v67
    V_VOP1      VOP1_CVT_F32_UBYTE0, 100, V(66)                ; v_cvt_f32_ubyte0_e32 v100, v66
    V_VOP2      VOP2_MUL_F32, 102, V(102), 100                 ; v_mul_f32_e32 v102, v102, v100
    V_VOP2      VOP2_LSHRREV_B32, 103, IK(16), 67              ; v_lshrrev_b32_e32 v103, 16, v67
    V_VOP1      VOP1_CVT_F32_F16, 103, V(103)                  ; v_cvt_f32_f16_e32 v103, v103
    V_VOP1      VOP1_CVT_F32_UBYTE1, 100, V(66)                ; v_cvt_f32_ubyte1_e32 v100, v66
    V_VOP2      VOP2_MUL_F32, 103, V(103), 100                 ; v_mul_f32_e32 v103, v103, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(96)                   ; v_cvt_f32_i32_e32 v100, v96
    V_VOP2      VOP2_MUL_F32, 100, V(100), 48                  ; v_mul_f32_e32 v100, v100, v48
    V_VOP2      VOP2_FMAC_F32, 84, V(102), 100                 ; v_fmac_f32_e32 v84, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 52                  ; v_mul_f32_e32 v100, v103, v52
    V_VOP2      VOP2_SUB_F32, 84, V(84), 100                   ; v_sub_f32_e32 v84, v84, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(97)                   ; v_cvt_f32_i32_e32 v100, v97
    V_VOP2      VOP2_MUL_F32, 100, V(100), 49                  ; v_mul_f32_e32 v100, v100, v49
    V_VOP2      VOP2_FMAC_F32, 85, V(102), 100                 ; v_fmac_f32_e32 v85, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 53                  ; v_mul_f32_e32 v100, v103, v53
    V_VOP2      VOP2_SUB_F32, 85, V(85), 100                   ; v_sub_f32_e32 v85, v85, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(98)                   ; v_cvt_f32_i32_e32 v100, v98
    V_VOP2      VOP2_MUL_F32, 100, V(100), 50                  ; v_mul_f32_e32 v100, v100, v50
    V_VOP2      VOP2_FMAC_F32, 86, V(102), 100                 ; v_fmac_f32_e32 v86, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 54                  ; v_mul_f32_e32 v100, v103, v54
    V_VOP2      VOP2_SUB_F32, 86, V(86), 100                   ; v_sub_f32_e32 v86, v86, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(99)                   ; v_cvt_f32_i32_e32 v100, v99
    V_VOP2      VOP2_MUL_F32, 100, V(100), 51                  ; v_mul_f32_e32 v100, v100, v51
    V_VOP2      VOP2_FMAC_F32, 87, V(102), 100                 ; v_fmac_f32_e32 v87, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 55                  ; v_mul_f32_e32 v100, v103, v55
    V_VOP2      VOP2_SUB_F32, 87, V(87), 100                   ; v_sub_f32_e32 v87, v87, v100
    V_VOP1      VOP1_MOV_B32, 96, IK(0)                        ; v_mov_b32_e32 v96, 0
    V_VOP1      VOP1_MOV_B32, 97, IK(0)                        ; v_mov_b32_e32 v97, 0
    V_VOP1      VOP1_MOV_B32, 98, IK(0)                        ; v_mov_b32_e32 v98, 0
    V_VOP1      VOP1_MOV_B32, 99, IK(0)                        ; v_mov_b32_e32 v99, 0
    V_VOP2      VOP2_AND_B32, 101, 27, 68                      ; v_and_b32_e32 v101, s27, v68
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(16), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v16, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(24), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v24, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(32), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v32, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(40), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v40, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 68               ; v_lshrrev_b32_e32 v101, 4, v68
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(20), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v20, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(28), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v28, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(36), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v36, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(44), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v44, v99
    V_VOP2      VOP2_AND_B32, 101, 27, 69                      ; v_and_b32_e32 v101, s27, v69
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(17), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v17, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(25), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v25, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(33), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v33, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(41), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v41, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 69               ; v_lshrrev_b32_e32 v101, 4, v69
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(21), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v21, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(29), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v29, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(37), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v37, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(45), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v45, v99
    V_VOP2      VOP2_AND_B32, 101, 27, 70                      ; v_and_b32_e32 v101, s27, v70
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(18), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v18, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(26), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v26, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(34), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v34, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(42), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v42, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 70               ; v_lshrrev_b32_e32 v101, 4, v70
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(22), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v22, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(30), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v30, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(38), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v38, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(46), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v46, v99
    V_VOP2      VOP2_AND_B32, 101, 27, 71                      ; v_and_b32_e32 v101, s27, v71
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(19), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v19, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(27), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v27, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(35), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v35, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(43), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v43, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 71               ; v_lshrrev_b32_e32 v101, 4, v71
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(23), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v23, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(31), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v31, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(39), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v39, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(47), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v47, v99
    V_VOP1      VOP1_CVT_F32_F16, 102, V(73)                   ; v_cvt_f32_f16_e32 v102, v73
    V_VOP1      VOP1_CVT_F32_UBYTE0, 100, V(72)                ; v_cvt_f32_ubyte0_e32 v100, v72
    V_VOP2      VOP2_MUL_F32, 102, V(102), 100                 ; v_mul_f32_e32 v102, v102, v100
    V_VOP2      VOP2_LSHRREV_B32, 103, IK(16), 73              ; v_lshrrev_b32_e32 v103, 16, v73
    V_VOP1      VOP1_CVT_F32_F16, 103, V(103)                  ; v_cvt_f32_f16_e32 v103, v103
    V_VOP1      VOP1_CVT_F32_UBYTE1, 100, V(72)                ; v_cvt_f32_ubyte1_e32 v100, v72
    V_VOP2      VOP2_MUL_F32, 103, V(103), 100                 ; v_mul_f32_e32 v103, v103, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(96)                   ; v_cvt_f32_i32_e32 v100, v96
    V_VOP2      VOP2_MUL_F32, 100, V(100), 48                  ; v_mul_f32_e32 v100, v100, v48
    V_VOP2      VOP2_FMAC_F32, 88, V(102), 100                 ; v_fmac_f32_e32 v88, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 52                  ; v_mul_f32_e32 v100, v103, v52
    V_VOP2      VOP2_SUB_F32, 88, V(88), 100                   ; v_sub_f32_e32 v88, v88, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(97)                   ; v_cvt_f32_i32_e32 v100, v97
    V_VOP2      VOP2_MUL_F32, 100, V(100), 49                  ; v_mul_f32_e32 v100, v100, v49
    V_VOP2      VOP2_FMAC_F32, 89, V(102), 100                 ; v_fmac_f32_e32 v89, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 53                  ; v_mul_f32_e32 v100, v103, v53
    V_VOP2      VOP2_SUB_F32, 89, V(89), 100                   ; v_sub_f32_e32 v89, v89, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(98)                   ; v_cvt_f32_i32_e32 v100, v98
    V_VOP2      VOP2_MUL_F32, 100, V(100), 50                  ; v_mul_f32_e32 v100, v100, v50
    V_VOP2      VOP2_FMAC_F32, 90, V(102), 100                 ; v_fmac_f32_e32 v90, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 54                  ; v_mul_f32_e32 v100, v103, v54
    V_VOP2      VOP2_SUB_F32, 90, V(90), 100                   ; v_sub_f32_e32 v90, v90, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(99)                   ; v_cvt_f32_i32_e32 v100, v99
    V_VOP2      VOP2_MUL_F32, 100, V(100), 51                  ; v_mul_f32_e32 v100, v100, v51
    V_VOP2      VOP2_FMAC_F32, 91, V(102), 100                 ; v_fmac_f32_e32 v91, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 55                  ; v_mul_f32_e32 v100, v103, v55
    V_VOP2      VOP2_SUB_F32, 91, V(91), 100                   ; v_sub_f32_e32 v91, v91, v100
    V_VOP1      VOP1_MOV_B32, 96, IK(0)                        ; v_mov_b32_e32 v96, 0
    V_VOP1      VOP1_MOV_B32, 97, IK(0)                        ; v_mov_b32_e32 v97, 0
    V_VOP1      VOP1_MOV_B32, 98, IK(0)                        ; v_mov_b32_e32 v98, 0
    V_VOP1      VOP1_MOV_B32, 99, IK(0)                        ; v_mov_b32_e32 v99, 0
    V_VOP2      VOP2_AND_B32, 101, 27, 74                      ; v_and_b32_e32 v101, s27, v74
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(16), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v16, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(24), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v24, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(32), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v32, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(40), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v40, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 74               ; v_lshrrev_b32_e32 v101, 4, v74
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(20), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v20, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(28), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v28, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(36), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v36, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(44), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v44, v99
    V_VOP2      VOP2_AND_B32, 101, 27, 75                      ; v_and_b32_e32 v101, s27, v75
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(17), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v17, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(25), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v25, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(33), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v33, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(41), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v41, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 75               ; v_lshrrev_b32_e32 v101, 4, v75
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(21), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v21, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(29), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v29, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(37), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v37, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(45), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v45, v99
    V_VOP2      VOP2_AND_B32, 101, 27, 76                      ; v_and_b32_e32 v101, s27, v76
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(18), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v18, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(26), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v26, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(34), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v34, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(42), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v42, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 76               ; v_lshrrev_b32_e32 v101, 4, v76
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(22), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v22, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(30), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v30, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(38), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v38, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(46), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v46, v99
    V_VOP2      VOP2_AND_B32, 101, 27, 77                      ; v_and_b32_e32 v101, s27, v77
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(19), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v19, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(27), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v27, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(35), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v35, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(43), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v43, v99
    V_VOP2      VOP2_LSHRREV_B32, 101, IK(4), 77               ; v_lshrrev_b32_e32 v101, 4, v77
    V_VOP2      VOP2_AND_B32, 101, 27, 101                     ; v_and_b32_e32 v101, s27, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 96, V(101), V(23), V(96), 0x40, 0x3 ; v_dot4_i32_i8 v96, v101, v23, v96
    V_VOP3P     VOP3P_DOT4_I32_I8, 97, V(101), V(31), V(97), 0x40, 0x3 ; v_dot4_i32_i8 v97, v101, v31, v97
    V_VOP3P     VOP3P_DOT4_I32_I8, 98, V(101), V(39), V(98), 0x40, 0x3 ; v_dot4_i32_i8 v98, v101, v39, v98
    V_VOP3P     VOP3P_DOT4_I32_I8, 99, V(101), V(47), V(99), 0x40, 0x3 ; v_dot4_i32_i8 v99, v101, v47, v99
    V_VOP1      VOP1_CVT_F32_F16, 102, V(79)                   ; v_cvt_f32_f16_e32 v102, v79
    V_VOP1      VOP1_CVT_F32_UBYTE0, 100, V(78)                ; v_cvt_f32_ubyte0_e32 v100, v78
    V_VOP2      VOP2_MUL_F32, 102, V(102), 100                 ; v_mul_f32_e32 v102, v102, v100
    V_VOP2      VOP2_LSHRREV_B32, 103, IK(16), 79              ; v_lshrrev_b32_e32 v103, 16, v79
    V_VOP1      VOP1_CVT_F32_F16, 103, V(103)                  ; v_cvt_f32_f16_e32 v103, v103
    V_VOP1      VOP1_CVT_F32_UBYTE1, 100, V(78)                ; v_cvt_f32_ubyte1_e32 v100, v78
    V_VOP2      VOP2_MUL_F32, 103, V(103), 100                 ; v_mul_f32_e32 v103, v103, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(96)                   ; v_cvt_f32_i32_e32 v100, v96
    V_VOP2      VOP2_MUL_F32, 100, V(100), 48                  ; v_mul_f32_e32 v100, v100, v48
    V_VOP2      VOP2_FMAC_F32, 92, V(102), 100                 ; v_fmac_f32_e32 v92, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 52                  ; v_mul_f32_e32 v100, v103, v52
    V_VOP2      VOP2_SUB_F32, 92, V(92), 100                   ; v_sub_f32_e32 v92, v92, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(97)                   ; v_cvt_f32_i32_e32 v100, v97
    V_VOP2      VOP2_MUL_F32, 100, V(100), 49                  ; v_mul_f32_e32 v100, v100, v49
    V_VOP2      VOP2_FMAC_F32, 93, V(102), 100                 ; v_fmac_f32_e32 v93, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 53                  ; v_mul_f32_e32 v100, v103, v53
    V_VOP2      VOP2_SUB_F32, 93, V(93), 100                   ; v_sub_f32_e32 v93, v93, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(98)                   ; v_cvt_f32_i32_e32 v100, v98
    V_VOP2      VOP2_MUL_F32, 100, V(100), 50                  ; v_mul_f32_e32 v100, v100, v50
    V_VOP2      VOP2_FMAC_F32, 94, V(102), 100                 ; v_fmac_f32_e32 v94, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 54                  ; v_mul_f32_e32 v100, v103, v54
    V_VOP2      VOP2_SUB_F32, 94, V(94), 100                   ; v_sub_f32_e32 v94, v94, v100
    V_VOP1      VOP1_CVT_F32_I32, 100, V(99)                   ; v_cvt_f32_i32_e32 v100, v99
    V_VOP2      VOP2_MUL_F32, 100, V(100), 51                  ; v_mul_f32_e32 v100, v100, v51
    V_VOP2      VOP2_FMAC_F32, 95, V(102), 100                 ; v_fmac_f32_e32 v95, v102, v100
    V_VOP2      VOP2_MUL_F32, 100, V(103), 55                  ; v_mul_f32_e32 v100, v103, v55
    V_VOP2      VOP2_SUB_F32, 95, V(95), 100                   ; v_sub_f32_e32 v95, v95, v100
    DS_OP       DS_SWIZZLE_B32, 16, 80, 0, 0, 0x201f           ; ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 17, 81, 0, 0, 0x201f           ; ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 18, 82, 0, 0, 0x201f           ; ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 19, 83, 0, 0, 0x201f           ; ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 20, 84, 0, 0, 0x201f           ; ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 21, 85, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 22, 86, 0, 0, 0x201f           ; ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 23, 87, 0, 0, 0x201f           ; ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 24, 88, 0, 0, 0x201f           ; ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 25, 89, 0, 0, 0x201f           ; ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 26, 90, 0, 0, 0x201f           ; ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 27, 91, 0, 0, 0x201f           ; ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 28, 92, 0, 0, 0x201f           ; ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 29, 93, 0, 0, 0x201f           ; ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 30, 94, 0, 0, 0x201f           ; ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 31, 95, 0, 0, 0x201f           ; ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 80, V(80), 16                    ; v_add_f32_e32 v80, v80, v16
    V_VOP2      VOP2_ADD_F32, 81, V(81), 17                    ; v_add_f32_e32 v81, v81, v17
    V_VOP2      VOP2_ADD_F32, 82, V(82), 18                    ; v_add_f32_e32 v82, v82, v18
    V_VOP2      VOP2_ADD_F32, 83, V(83), 19                    ; v_add_f32_e32 v83, v83, v19
    V_VOP2      VOP2_ADD_F32, 84, V(84), 20                    ; v_add_f32_e32 v84, v84, v20
    V_VOP2      VOP2_ADD_F32, 85, V(85), 21                    ; v_add_f32_e32 v85, v85, v21
    V_VOP2      VOP2_ADD_F32, 86, V(86), 22                    ; v_add_f32_e32 v86, v86, v22
    V_VOP2      VOP2_ADD_F32, 87, V(87), 23                    ; v_add_f32_e32 v87, v87, v23
    V_VOP2      VOP2_ADD_F32, 88, V(88), 24                    ; v_add_f32_e32 v88, v88, v24
    V_VOP2      VOP2_ADD_F32, 89, V(89), 25                    ; v_add_f32_e32 v89, v89, v25
    V_VOP2      VOP2_ADD_F32, 90, V(90), 26                    ; v_add_f32_e32 v90, v90, v26
    V_VOP2      VOP2_ADD_F32, 91, V(91), 27                    ; v_add_f32_e32 v91, v91, v27
    V_VOP2      VOP2_ADD_F32, 92, V(92), 28                    ; v_add_f32_e32 v92, v92, v28
    V_VOP2      VOP2_ADD_F32, 93, V(93), 29                    ; v_add_f32_e32 v93, v93, v29
    V_VOP2      VOP2_ADD_F32, 94, V(94), 30                    ; v_add_f32_e32 v94, v94, v30
    V_VOP2      VOP2_ADD_F32, 95, V(95), 31                    ; v_add_f32_e32 v95, v95, v31
    DS_OP       DS_SWIZZLE_B32, 16, 80, 0, 0, 0x101f           ; ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 17, 81, 0, 0, 0x101f           ; ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 18, 82, 0, 0, 0x101f           ; ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 19, 83, 0, 0, 0x101f           ; ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 20, 84, 0, 0, 0x101f           ; ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 21, 85, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 22, 86, 0, 0, 0x101f           ; ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 23, 87, 0, 0, 0x101f           ; ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 24, 88, 0, 0, 0x101f           ; ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 25, 89, 0, 0, 0x101f           ; ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 26, 90, 0, 0, 0x101f           ; ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 27, 91, 0, 0, 0x101f           ; ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 28, 92, 0, 0, 0x101f           ; ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 29, 93, 0, 0, 0x101f           ; ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 30, 94, 0, 0, 0x101f           ; ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 31, 95, 0, 0, 0x101f           ; ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 80, V(80), 16                    ; v_add_f32_e32 v80, v80, v16
    V_VOP2      VOP2_ADD_F32, 81, V(81), 17                    ; v_add_f32_e32 v81, v81, v17
    V_VOP2      VOP2_ADD_F32, 82, V(82), 18                    ; v_add_f32_e32 v82, v82, v18
    V_VOP2      VOP2_ADD_F32, 83, V(83), 19                    ; v_add_f32_e32 v83, v83, v19
    V_VOP2      VOP2_ADD_F32, 84, V(84), 20                    ; v_add_f32_e32 v84, v84, v20
    V_VOP2      VOP2_ADD_F32, 85, V(85), 21                    ; v_add_f32_e32 v85, v85, v21
    V_VOP2      VOP2_ADD_F32, 86, V(86), 22                    ; v_add_f32_e32 v86, v86, v22
    V_VOP2      VOP2_ADD_F32, 87, V(87), 23                    ; v_add_f32_e32 v87, v87, v23
    V_VOP2      VOP2_ADD_F32, 88, V(88), 24                    ; v_add_f32_e32 v88, v88, v24
    V_VOP2      VOP2_ADD_F32, 89, V(89), 25                    ; v_add_f32_e32 v89, v89, v25
    V_VOP2      VOP2_ADD_F32, 90, V(90), 26                    ; v_add_f32_e32 v90, v90, v26
    V_VOP2      VOP2_ADD_F32, 91, V(91), 27                    ; v_add_f32_e32 v91, v91, v27
    V_VOP2      VOP2_ADD_F32, 92, V(92), 28                    ; v_add_f32_e32 v92, v92, v28
    V_VOP2      VOP2_ADD_F32, 93, V(93), 29                    ; v_add_f32_e32 v93, v93, v29
    V_VOP2      VOP2_ADD_F32, 94, V(94), 30                    ; v_add_f32_e32 v94, v94, v30
    V_VOP2      VOP2_ADD_F32, 95, V(95), 31                    ; v_add_f32_e32 v95, v95, v31
    DS_OP       DS_SWIZZLE_B32, 16, 80, 0, 0, 0x81f            ; ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 17, 81, 0, 0, 0x81f            ; ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 18, 82, 0, 0, 0x81f            ; ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 19, 83, 0, 0, 0x81f            ; ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 20, 84, 0, 0, 0x81f            ; ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 21, 85, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 22, 86, 0, 0, 0x81f            ; ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 23, 87, 0, 0, 0x81f            ; ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 24, 88, 0, 0, 0x81f            ; ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 25, 89, 0, 0, 0x81f            ; ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 26, 90, 0, 0, 0x81f            ; ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 27, 91, 0, 0, 0x81f            ; ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 28, 92, 0, 0, 0x81f            ; ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 29, 93, 0, 0, 0x81f            ; ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 30, 94, 0, 0, 0x81f            ; ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 31, 95, 0, 0, 0x81f            ; ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 80, V(80), 16                    ; v_add_f32_e32 v80, v80, v16
    V_VOP2      VOP2_ADD_F32, 81, V(81), 17                    ; v_add_f32_e32 v81, v81, v17
    V_VOP2      VOP2_ADD_F32, 82, V(82), 18                    ; v_add_f32_e32 v82, v82, v18
    V_VOP2      VOP2_ADD_F32, 83, V(83), 19                    ; v_add_f32_e32 v83, v83, v19
    V_VOP2      VOP2_ADD_F32, 84, V(84), 20                    ; v_add_f32_e32 v84, v84, v20
    V_VOP2      VOP2_ADD_F32, 85, V(85), 21                    ; v_add_f32_e32 v85, v85, v21
    V_VOP2      VOP2_ADD_F32, 86, V(86), 22                    ; v_add_f32_e32 v86, v86, v22
    V_VOP2      VOP2_ADD_F32, 87, V(87), 23                    ; v_add_f32_e32 v87, v87, v23
    V_VOP2      VOP2_ADD_F32, 88, V(88), 24                    ; v_add_f32_e32 v88, v88, v24
    V_VOP2      VOP2_ADD_F32, 89, V(89), 25                    ; v_add_f32_e32 v89, v89, v25
    V_VOP2      VOP2_ADD_F32, 90, V(90), 26                    ; v_add_f32_e32 v90, v90, v26
    V_VOP2      VOP2_ADD_F32, 91, V(91), 27                    ; v_add_f32_e32 v91, v91, v27
    V_VOP2      VOP2_ADD_F32, 92, V(92), 28                    ; v_add_f32_e32 v92, v92, v28
    V_VOP2      VOP2_ADD_F32, 93, V(93), 29                    ; v_add_f32_e32 v93, v93, v29
    V_VOP2      VOP2_ADD_F32, 94, V(94), 30                    ; v_add_f32_e32 v94, v94, v30
    V_VOP2      VOP2_ADD_F32, 95, V(95), 31                    ; v_add_f32_e32 v95, v95, v31
    DS_OP       DS_SWIZZLE_B32, 16, 80, 0, 0, 0x41f            ; ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 17, 81, 0, 0, 0x41f            ; ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 18, 82, 0, 0, 0x41f            ; ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 19, 83, 0, 0, 0x41f            ; ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 20, 84, 0, 0, 0x41f            ; ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 21, 85, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 22, 86, 0, 0, 0x41f            ; ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 23, 87, 0, 0, 0x41f            ; ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 24, 88, 0, 0, 0x41f            ; ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 25, 89, 0, 0, 0x41f            ; ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 26, 90, 0, 0, 0x41f            ; ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 27, 91, 0, 0, 0x41f            ; ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 28, 92, 0, 0, 0x41f            ; ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 29, 93, 0, 0, 0x41f            ; ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 30, 94, 0, 0, 0x41f            ; ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 31, 95, 0, 0, 0x41f            ; ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 80, V(80), 16                    ; v_add_f32_e32 v80, v80, v16
    V_VOP2      VOP2_ADD_F32, 81, V(81), 17                    ; v_add_f32_e32 v81, v81, v17
    V_VOP2      VOP2_ADD_F32, 82, V(82), 18                    ; v_add_f32_e32 v82, v82, v18
    V_VOP2      VOP2_ADD_F32, 83, V(83), 19                    ; v_add_f32_e32 v83, v83, v19
    V_VOP2      VOP2_ADD_F32, 84, V(84), 20                    ; v_add_f32_e32 v84, v84, v20
    V_VOP2      VOP2_ADD_F32, 85, V(85), 21                    ; v_add_f32_e32 v85, v85, v21
    V_VOP2      VOP2_ADD_F32, 86, V(86), 22                    ; v_add_f32_e32 v86, v86, v22
    V_VOP2      VOP2_ADD_F32, 87, V(87), 23                    ; v_add_f32_e32 v87, v87, v23
    V_VOP2      VOP2_ADD_F32, 88, V(88), 24                    ; v_add_f32_e32 v88, v88, v24
    V_VOP2      VOP2_ADD_F32, 89, V(89), 25                    ; v_add_f32_e32 v89, v89, v25
    V_VOP2      VOP2_ADD_F32, 90, V(90), 26                    ; v_add_f32_e32 v90, v90, v26
    V_VOP2      VOP2_ADD_F32, 91, V(91), 27                    ; v_add_f32_e32 v91, v91, v27
    V_VOP2      VOP2_ADD_F32, 92, V(92), 28                    ; v_add_f32_e32 v92, v92, v28
    V_VOP2      VOP2_ADD_F32, 93, V(93), 29                    ; v_add_f32_e32 v93, v93, v29
    V_VOP2      VOP2_ADD_F32, 94, V(94), 30                    ; v_add_f32_e32 v94, v94, v30
    V_VOP2      VOP2_ADD_F32, 95, V(95), 31                    ; v_add_f32_e32 v95, v95, v31
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, LIT                   ; s_mov_b32 exec_lo, 0x10001
    dd          0x00010001
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(4), 7                  ; v_lshlrev_b32_e32 v2, 4, v7
    S_SOP2      SOP2_LSHL_B32, 17, 16, IK(2)                   ; s_lshl_b32 s17, s16, 2
    S_SOPC      SOPC_CMP_LE_U32, 14, IK(0)                     ; s_cmp_le_u32 s14, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 32, V(80)                        ; v_mov_b32_e32 v32, v80
    V_VOP1      VOP1_MOV_B32, 33, V(84)                        ; v_mov_b32_e32 v33, v84
    V_VOP1      VOP1_MOV_B32, 34, V(88)                        ; v_mov_b32_e32 v34, v88
    V_VOP1      VOP1_MOV_B32, 35, V(92)                        ; v_mov_b32_e32 v35, v92
    S_SOP2      SOP2_ADD_U32, 24, 56, 17                       ; s_add_u32 s24, s56, s17
    S_SOP2      SOP2_ADDC_U32, 25, 57, IK(0)                   ; s_addc_u32 s25, s57, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 32, 24, 0             ; global_store_dwordx4 v2, v[32:35], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 14, IK(1)                     ; s_cmp_le_u32 s14, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 32, V(81)                        ; v_mov_b32_e32 v32, v81
    V_VOP1      VOP1_MOV_B32, 33, V(85)                        ; v_mov_b32_e32 v33, v85
    V_VOP1      VOP1_MOV_B32, 34, V(89)                        ; v_mov_b32_e32 v34, v89
    V_VOP1      VOP1_MOV_B32, 35, V(93)                        ; v_mov_b32_e32 v35, v93
    S_SOP2      SOP2_ADD_U32, 24, 58, 17                       ; s_add_u32 s24, s58, s17
    S_SOP2      SOP2_ADDC_U32, 25, 59, IK(0)                   ; s_addc_u32 s25, s59, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 32, 24, 0             ; global_store_dwordx4 v2, v[32:35], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 14, IK(2)                     ; s_cmp_le_u32 s14, 2
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 32, V(82)                        ; v_mov_b32_e32 v32, v82
    V_VOP1      VOP1_MOV_B32, 33, V(86)                        ; v_mov_b32_e32 v33, v86
    V_VOP1      VOP1_MOV_B32, 34, V(90)                        ; v_mov_b32_e32 v34, v90
    V_VOP1      VOP1_MOV_B32, 35, V(94)                        ; v_mov_b32_e32 v35, v94
    S_SOP2      SOP2_ADD_U32, 24, 60, 17                       ; s_add_u32 s24, s60, s17
    S_SOP2      SOP2_ADDC_U32, 25, 61, IK(0)                   ; s_addc_u32 s25, s61, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 32, 24, 0             ; global_store_dwordx4 v2, v[32:35], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 14, IK(3)                     ; s_cmp_le_u32 s14, 3
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 32, V(83)                        ; v_mov_b32_e32 v32, v83
    V_VOP1      VOP1_MOV_B32, 33, V(87)                        ; v_mov_b32_e32 v33, v87
    V_VOP1      VOP1_MOV_B32, 34, V(91)                        ; v_mov_b32_e32 v34, v91
    V_VOP1      VOP1_MOV_B32, 35, V(95)                        ; v_mov_b32_e32 v35, v95
    S_SOP2      SOP2_ADD_U32, 24, 62, 17                       ; s_add_u32 s24, s62, s17
    S_SOP2      SOP2_ADDC_U32, 25, 63, IK(0)                   ; s_addc_u32 s25, s63, 0
    G_STOREX    GLOBAL_STORE_DWORDX4, 2, 32, 24, 0             ; global_store_dwordx4 v2, v[32:35], s[24:25]
.done:
    S_ENDPGM                                                   ; s_endpgm
amd_gemv_q4k_512_q8_mt_code_end:
    S_CODE_END_PAD
amd_gemv_q4k_512_q8_mt_end:
%define AMD_GEMV_Q4K_512_Q8_MT_SIZE (amd_gemv_q4k_512_q8_mt_end - amd_gemv_q4k_512_q8_mt_kd)
