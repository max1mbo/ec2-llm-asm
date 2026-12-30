; gemv_iq4xs_q8_mt_kernel.inc - RDNA2 (gfx1032).
;   RDNA2 DP4A (v_dot4_i32_i8) IQ4_XS MoE gate|up + fused SwiGLU (NT=4, 112 VGPRs).
;   Fixed shape K=2048, N_gate=512 (1024 rows), Q8_K input activations (xq, xd), ntok in 1..4.
;   kernarg (40 B): +0 W_gu, +8 xq (i8[ntok][2048]), +16 xd (f32[ntok][8]), +24 h (f32[ntok][512]), +32 ntok.
; Generated from gemv_iq4xs_q8_mt_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_gemv_iq4xs_q8_mt_kd, amd_gemv_iq4xs_q8_mt_code, 40, 0, RSRC1_GFX10(112), RSRC2_KARG_TGIDX
amd_gemv_iq4xs_q8_mt_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORD, 31, 0, 0x20                   ; s_load_dword s31, s[0:1], 0x20
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 16, V(1)               ; v_readfirstlane_b32 s16, v1
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0                     ; v_and_b32_e32 v1, 31, v0
    S_SOP2      SOP2_LSHL_B32, 17, 2, IK(4)                    ; s_lshl_b32 s17, s2, 4
    S_SOP2      SOP2_LSHL_B32, 16, 16, IK(1)                   ; s_lshl_b32 s16, s16, 1
    S_SOP2      SOP2_ADD_U32, 16, 17, 16                       ; s_add_u32 s16, s17, s16
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(5), 1                  ; v_lshlrev_b32_e32 v2, 5, v1
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(4), 1                  ; v_lshlrev_b32_e32 v3, 4, v1
    V_VOP1      VOP1_MOV_B32, 4, V(1)                          ; v_mov_b32_e32 v4, v1
    V_VOP2      VOP2_LSHRREV_B32, 5, IK(3), 1                  ; v_lshrrev_b32_e32 v5, 3, v1
    V_VOP2      VOP2_LSHLREV_B32, 6, IK(2), 5                  ; v_lshlrev_b32_e32 v6, 2, v5
    V_VOP2      VOP2_LSHLREV_B32, 5, IK(1), 5                  ; v_lshlrev_b32_e32 v5, 1, v5
    V_VOP1      VOP1_MOV_B32, 8, LIT                           ; v_mov_b32_e32 v8, 0xbfad9881
    dd          0xBFAD9881
    V_VOP1      VOP1_MOV_B32, 9, LIT                           ; v_mov_b32_e32 v9, 0xf6eaddcf
    dd          0xF6EADDCF
    V_VOP1      VOP1_MOV_B32, 10, LIT                          ; v_mov_b32_e32 v10, 0x26190d01
    dd          0x26190D01
    V_VOP1      VOP1_MOV_B32, 11, LIT                          ; v_mov_b32_e32 v11, 0x71594535
    dd          0x71594535
    V_VOP1      VOP1_MOV_B32, 76, IK(0)                        ; v_mov_b32_e32 v76, 0
    V_VOP1      VOP1_MOV_B32, 77, IK(0)                        ; v_mov_b32_e32 v77, 0
    V_VOP1      VOP1_MOV_B32, 78, IK(0)                        ; v_mov_b32_e32 v78, 0
    V_VOP1      VOP1_MOV_B32, 79, IK(0)                        ; v_mov_b32_e32 v79, 0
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
    S_SOP1      SOP1_MOV_B32, 27, LIT                          ; s_mov_b32 s27, 0xf0f0f0f
    dd          0x0F0F0F0F
    S_SOP1      SOP1_MOV_B32, 28, LIT                          ; s_mov_b32 s28, 0x7070707
    dd          0x07070707
    S_SOP1      SOP1_MOV_B32, 30, LIT                          ; s_mov_b32 s30, 0x1010101
    dd          0x01010101
    S_SOPK      SOPK_MOVK_I32, 20, 0x400                       ; s_movk_i32 s20, 0x400
    S_SOPK      SOPK_MOVK_I32, 21, 0x200                       ; s_movk_i32 s21, 0x200
    S_SOPK      SOPK_MOVK_I32, 22, 0x20                        ; s_movk_i32 s22, 0x20
    S_SOPK      SOPK_MOVK_I32, 23, 0x8                         ; s_movk_i32 s23, 0x8
    S_SOPK      SOPK_MOVK_I32, 29, 0x10                        ; s_movk_i32 s29, 0x10
    S_SOPK      SOPK_MOVK_I32, 18, 0x2                         ; s_movk_i32 s18, 0x2
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_SUB_U32, 19, 31, IK(1)                    ; s_sub_u32 s19, s31, 1
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(0)                    ; s_min_u32 s17, s19, 0
    S_SOP2      SOP2_LSHL_B32, 24, 17, IK(11)                  ; s_lshl_b32 s24, s17, 11
    S_SOP2      SOP2_ADD_U32, 40, 6, 24                        ; s_add_u32 s40, s6, s24
    S_SOP2      SOP2_ADDC_U32, 41, 7, IK(0)                    ; s_addc_u32 s41, s7, 0
    S_SOP2      SOP2_LSHL_B32, 24, 17, IK(5)                   ; s_lshl_b32 s24, s17, 5
    S_SOP2      SOP2_ADD_U32, 48, 8, 24                        ; s_add_u32 s48, s8, s24
    S_SOP2      SOP2_ADDC_U32, 49, 9, IK(0)                    ; s_addc_u32 s49, s9, 0
    S_SOPK      SOPK_MOVK_I32, 24, 0x0                         ; s_movk_i32 s24, 0x0
    S_SOP2      SOP2_ADD_U32, 56, 10, 24                       ; s_add_u32 s56, s10, s24
    S_SOP2      SOP2_ADDC_U32, 57, 11, IK(0)                   ; s_addc_u32 s57, s11, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(1)                    ; s_min_u32 s17, s19, 1
    S_SOP2      SOP2_LSHL_B32, 24, 17, IK(11)                  ; s_lshl_b32 s24, s17, 11
    S_SOP2      SOP2_ADD_U32, 42, 6, 24                        ; s_add_u32 s42, s6, s24
    S_SOP2      SOP2_ADDC_U32, 43, 7, IK(0)                    ; s_addc_u32 s43, s7, 0
    S_SOP2      SOP2_LSHL_B32, 24, 17, IK(5)                   ; s_lshl_b32 s24, s17, 5
    S_SOP2      SOP2_ADD_U32, 50, 8, 24                        ; s_add_u32 s50, s8, s24
    S_SOP2      SOP2_ADDC_U32, 51, 9, IK(0)                    ; s_addc_u32 s51, s9, 0
    S_SOPK      SOPK_MOVK_I32, 24, 0x800                       ; s_movk_i32 s24, 0x800
    S_SOP2      SOP2_ADD_U32, 58, 10, 24                       ; s_add_u32 s58, s10, s24
    S_SOP2      SOP2_ADDC_U32, 59, 11, IK(0)                   ; s_addc_u32 s59, s11, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(2)                    ; s_min_u32 s17, s19, 2
    S_SOP2      SOP2_LSHL_B32, 24, 17, IK(11)                  ; s_lshl_b32 s24, s17, 11
    S_SOP2      SOP2_ADD_U32, 44, 6, 24                        ; s_add_u32 s44, s6, s24
    S_SOP2      SOP2_ADDC_U32, 45, 7, IK(0)                    ; s_addc_u32 s45, s7, 0
    S_SOP2      SOP2_LSHL_B32, 24, 17, IK(5)                   ; s_lshl_b32 s24, s17, 5
    S_SOP2      SOP2_ADD_U32, 52, 8, 24                        ; s_add_u32 s52, s8, s24
    S_SOP2      SOP2_ADDC_U32, 53, 9, IK(0)                    ; s_addc_u32 s53, s9, 0
    S_SOPK      SOPK_MOVK_I32, 24, 0x1000                      ; s_movk_i32 s24, 0x1000
    S_SOP2      SOP2_ADD_U32, 60, 10, 24                       ; s_add_u32 s60, s10, s24
    S_SOP2      SOP2_ADDC_U32, 61, 11, IK(0)                   ; s_addc_u32 s61, s11, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(3)                    ; s_min_u32 s17, s19, 3
    S_SOP2      SOP2_LSHL_B32, 24, 17, IK(11)                  ; s_lshl_b32 s24, s17, 11
    S_SOP2      SOP2_ADD_U32, 46, 6, 24                        ; s_add_u32 s46, s6, s24
    S_SOP2      SOP2_ADDC_U32, 47, 7, IK(0)                    ; s_addc_u32 s47, s7, 0
    S_SOP2      SOP2_LSHL_B32, 24, 17, IK(5)                   ; s_lshl_b32 s24, s17, 5
    S_SOP2      SOP2_ADD_U32, 54, 8, 24                        ; s_add_u32 s54, s8, s24
    S_SOP2      SOP2_ADDC_U32, 55, 9, IK(0)                    ; s_addc_u32 s55, s9, 0
    S_SOPK      SOPK_MOVK_I32, 24, 0x1800                      ; s_movk_i32 s24, 0x1800
    S_SOP2      SOP2_ADD_U32, 62, 10, 24                       ; s_add_u32 s62, s10, s24
    S_SOP2      SOP2_ADDC_U32, 63, 11, IK(0)                   ; s_addc_u32 s63, s11, 0
    S_SOP2      SOP2_ADD_U32, 12, 4, LIT                       ; s_add_u32 s12, s4, 0x100000
    dd          0x00100000
    S_SOP2      SOP2_ADDC_U32, 13, 5, IK(0)                    ; s_addc_u32 s13, s5, 0
    S_SOP2      SOP2_ADD_U32, 14, 12, LIT                      ; s_add_u32 s14, s12, 0x10000
    dd          0x00010000
    S_SOP2      SOP2_ADDC_U32, 15, 13, IK(0)                   ; s_addc_u32 s15, s13, 0
    S_SOP2      SOP2_LSHL_B32, 17, 16, IK(10)                  ; s_lshl_b32 s17, s16, 10
    S_SOP2      SOP2_ADD_U32, 64, 4, 17                        ; s_add_u32 s64, s4, s17
    S_SOP2      SOP2_ADDC_U32, 65, 5, IK(0)                    ; s_addc_u32 s65, s5, 0
    S_SOP2      SOP2_ADD_U32, 66, 64, LIT                      ; s_add_u32 s66, s64, 0x400
    dd          0x00000400
    S_SOP2      SOP2_ADDC_U32, 67, 65, IK(0)                   ; s_addc_u32 s67, s65, 0
    S_SOP2      SOP2_ADD_U32, 68, 64, LIT                      ; s_add_u32 s68, s64, 0x80000
    dd          0x00080000
    S_SOP2      SOP2_ADDC_U32, 69, 65, IK(0)                   ; s_addc_u32 s69, s65, 0
    S_SOP2      SOP2_ADD_U32, 70, 68, LIT                      ; s_add_u32 s70, s68, 0x400
    dd          0x00000400
    S_SOP2      SOP2_ADDC_U32, 71, 69, IK(0)                   ; s_addc_u32 s71, s69, 0
    S_SOP2      SOP2_LSHL_B32, 17, 16, IK(6)                   ; s_lshl_b32 s17, s16, 6
    S_SOP2      SOP2_ADD_U32, 72, 12, 17                       ; s_add_u32 s72, s12, s17
    S_SOP2      SOP2_ADDC_U32, 73, 13, IK(0)                   ; s_addc_u32 s73, s13, 0
    S_SOP2      SOP2_ADD_U32, 74, 72, IK(64)                   ; s_add_u32 s74, s72, 64
    S_SOP2      SOP2_ADDC_U32, 75, 73, IK(0)                   ; s_addc_u32 s75, s73, 0
    S_SOP2      SOP2_ADD_U32, 76, 72, LIT                      ; s_add_u32 s76, s72, 0x8000
    dd          0x00008000
    S_SOP2      SOP2_ADDC_U32, 77, 73, IK(0)                   ; s_addc_u32 s77, s73, 0
    S_SOP2      SOP2_ADD_U32, 78, 76, IK(64)                   ; s_add_u32 s78, s76, 64
    S_SOP2      SOP2_ADDC_U32, 79, 77, IK(0)                   ; s_addc_u32 s79, s77, 0
    S_SOP2      SOP2_LSHL_B32, 17, 16, IK(4)                   ; s_lshl_b32 s17, s16, 4
    S_SOP2      SOP2_ADD_U32, 80, 14, 17                       ; s_add_u32 s80, s14, s17
    S_SOP2      SOP2_ADDC_U32, 81, 15, IK(0)                   ; s_addc_u32 s81, s15, 0
    S_SOP2      SOP2_ADD_U32, 82, 80, IK(16)                   ; s_add_u32 s82, s80, 16
    S_SOP2      SOP2_ADDC_U32, 83, 81, IK(0)                   ; s_addc_u32 s83, s81, 0
    S_SOP2      SOP2_ADD_U32, 84, 80, LIT                      ; s_add_u32 s84, s80, 0x2000
    dd          0x00002000
    S_SOP2      SOP2_ADDC_U32, 85, 81, IK(0)                   ; s_addc_u32 s85, s81, 0
    S_SOP2      SOP2_ADD_U32, 86, 84, IK(16)                   ; s_add_u32 s86, s84, 16
    S_SOP2      SOP2_ADDC_U32, 87, 85, IK(0)                   ; s_addc_u32 s87, s85, 0
.loop:
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 2, 40, 0              ; global_load_dwordx4 v[16:19], v2, s[40:41]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 2, 40, 16             ; global_load_dwordx4 v[20:23], v2, s[40:41] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 48, 6, 48, 0                ; global_load_dword v48, v6, s[48:49]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 2, 42, 0              ; global_load_dwordx4 v[24:27], v2, s[42:43]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 2, 42, 16             ; global_load_dwordx4 v[28:31], v2, s[42:43] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 49, 6, 50, 0                ; global_load_dword v49, v6, s[50:51]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 2, 44, 0              ; global_load_dwordx4 v[32:35], v2, s[44:45]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 2, 44, 16             ; global_load_dwordx4 v[36:39], v2, s[44:45] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 50, 6, 52, 0                ; global_load_dword v50, v6, s[52:53]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 40, 2, 46, 0              ; global_load_dwordx4 v[40:43], v2, s[46:47]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 44, 2, 46, 16             ; global_load_dwordx4 v[44:47], v2, s[46:47] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 51, 6, 54, 0                ; global_load_dword v51, v6, s[54:55]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 52, 3, 64, 0              ; global_load_dwordx4 v[52:55], v3, s[64:65]
    G_LOADX     GLOBAL_LOAD_SBYTE, 56, 4, 72, 0                ; global_load_sbyte v56, v4, s[72:73]
    G_LOADX     GLOBAL_LOAD_USHORT, 57, 5, 80, 0               ; global_load_ushort v57, v5, s[80:81]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 58, 3, 66, 0              ; global_load_dwordx4 v[58:61], v3, s[66:67]
    G_LOADX     GLOBAL_LOAD_SBYTE, 62, 4, 74, 0                ; global_load_sbyte v62, v4, s[74:75]
    G_LOADX     GLOBAL_LOAD_USHORT, 63, 5, 82, 0               ; global_load_ushort v63, v5, s[82:83]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 64, 3, 68, 0              ; global_load_dwordx4 v[64:67], v3, s[68:69]
    G_LOADX     GLOBAL_LOAD_SBYTE, 68, 4, 76, 0                ; global_load_sbyte v68, v4, s[76:77]
    G_LOADX     GLOBAL_LOAD_USHORT, 69, 5, 84, 0               ; global_load_ushort v69, v5, s[84:85]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 70, 3, 70, 0              ; global_load_dwordx4 v[70:73], v3, s[70:71]
    G_LOADX     GLOBAL_LOAD_SBYTE, 74, 4, 78, 0                ; global_load_sbyte v74, v4, s[78:79]
    G_LOADX     GLOBAL_LOAD_USHORT, 75, 5, 86, 0               ; global_load_ushort v75, v5, s[86:87]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_MOV_B32, 92, IK(0)                        ; v_mov_b32_e32 v92, 0
    V_VOP1      VOP1_MOV_B32, 93, IK(0)                        ; v_mov_b32_e32 v93, 0
    V_VOP1      VOP1_MOV_B32, 94, IK(0)                        ; v_mov_b32_e32 v94, 0
    V_VOP1      VOP1_MOV_B32, 95, IK(0)                        ; v_mov_b32_e32 v95, 0
    V_VOP2      VOP2_AND_B32, 97, 27, 52                       ; v_and_b32_e32 v97, s27, v52
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(16), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v16, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(24), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v24, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(32), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v32, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(40), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v40, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 52                ; v_lshrrev_b32_e32 v97, 4, v52
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(20), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v20, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(28), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v28, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(36), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v36, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(44), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v44, v95
    V_VOP2      VOP2_AND_B32, 97, 27, 53                       ; v_and_b32_e32 v97, s27, v53
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(17), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v17, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(25), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v25, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(33), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v33, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(41), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v41, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 53                ; v_lshrrev_b32_e32 v97, 4, v53
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(21), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v21, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(29), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v29, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(37), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v37, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(45), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v45, v95
    V_VOP2      VOP2_AND_B32, 97, 27, 54                       ; v_and_b32_e32 v97, s27, v54
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(18), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v18, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(26), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v26, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(34), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v34, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(42), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v42, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 54                ; v_lshrrev_b32_e32 v97, 4, v54
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(22), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v22, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(30), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v30, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(38), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v38, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(46), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v46, v95
    V_VOP2      VOP2_AND_B32, 97, 27, 55                       ; v_and_b32_e32 v97, s27, v55
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(19), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v19, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(27), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v27, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(35), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v35, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(43), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v43, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 55                ; v_lshrrev_b32_e32 v97, 4, v55
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(23), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v23, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(31), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v31, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(39), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v39, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(47), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v47, v95
    V_VOP1      VOP1_CVT_F32_I32, 102, V(56)                   ; v_cvt_f32_i32_e32 v102, v56
    V_VOP1      VOP1_CVT_F32_F16, 103, V(57)                   ; v_cvt_f32_f16_e32 v103, v57
    V_VOP2      VOP2_MUL_F32, 102, V(102), 103                 ; v_mul_f32_e32 v102, v102, v103
    V_VOP1      VOP1_CVT_F32_I32, 96, V(92)                    ; v_cvt_f32_i32_e32 v96, v92
    V_VOP2      VOP2_MUL_F32, 103, V(102), 48                  ; v_mul_f32_e32 v103, v102, v48
    V_VOP2      VOP2_FMAC_F32, 76, V(103), 96                  ; v_fmac_f32_e32 v76, v103, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(93)                    ; v_cvt_f32_i32_e32 v96, v93
    V_VOP2      VOP2_MUL_F32, 103, V(102), 49                  ; v_mul_f32_e32 v103, v102, v49
    V_VOP2      VOP2_FMAC_F32, 77, V(103), 96                  ; v_fmac_f32_e32 v77, v103, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(94)                    ; v_cvt_f32_i32_e32 v96, v94
    V_VOP2      VOP2_MUL_F32, 103, V(102), 50                  ; v_mul_f32_e32 v103, v102, v50
    V_VOP2      VOP2_FMAC_F32, 78, V(103), 96                  ; v_fmac_f32_e32 v78, v103, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(95)                    ; v_cvt_f32_i32_e32 v96, v95
    V_VOP2      VOP2_MUL_F32, 103, V(102), 51                  ; v_mul_f32_e32 v103, v102, v51
    V_VOP2      VOP2_FMAC_F32, 79, V(103), 96                  ; v_fmac_f32_e32 v79, v103, v96
    V_VOP1      VOP1_MOV_B32, 92, IK(0)                        ; v_mov_b32_e32 v92, 0
    V_VOP1      VOP1_MOV_B32, 93, IK(0)                        ; v_mov_b32_e32 v93, 0
    V_VOP1      VOP1_MOV_B32, 94, IK(0)                        ; v_mov_b32_e32 v94, 0
    V_VOP1      VOP1_MOV_B32, 95, IK(0)                        ; v_mov_b32_e32 v95, 0
    V_VOP2      VOP2_AND_B32, 97, 27, 58                       ; v_and_b32_e32 v97, s27, v58
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(16), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v16, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(24), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v24, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(32), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v32, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(40), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v40, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 58                ; v_lshrrev_b32_e32 v97, 4, v58
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(20), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v20, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(28), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v28, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(36), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v36, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(44), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v44, v95
    V_VOP2      VOP2_AND_B32, 97, 27, 59                       ; v_and_b32_e32 v97, s27, v59
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(17), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v17, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(25), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v25, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(33), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v33, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(41), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v41, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 59                ; v_lshrrev_b32_e32 v97, 4, v59
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(21), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v21, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(29), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v29, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(37), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v37, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(45), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v45, v95
    V_VOP2      VOP2_AND_B32, 97, 27, 60                       ; v_and_b32_e32 v97, s27, v60
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(18), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v18, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(26), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v26, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(34), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v34, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(42), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v42, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 60                ; v_lshrrev_b32_e32 v97, 4, v60
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(22), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v22, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(30), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v30, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(38), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v38, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(46), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v46, v95
    V_VOP2      VOP2_AND_B32, 97, 27, 61                       ; v_and_b32_e32 v97, s27, v61
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(19), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v19, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(27), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v27, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(35), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v35, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(43), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v43, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 61                ; v_lshrrev_b32_e32 v97, 4, v61
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(23), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v23, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(31), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v31, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(39), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v39, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(47), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v47, v95
    V_VOP1      VOP1_CVT_F32_I32, 102, V(62)                   ; v_cvt_f32_i32_e32 v102, v62
    V_VOP1      VOP1_CVT_F32_F16, 103, V(63)                   ; v_cvt_f32_f16_e32 v103, v63
    V_VOP2      VOP2_MUL_F32, 102, V(102), 103                 ; v_mul_f32_e32 v102, v102, v103
    V_VOP1      VOP1_CVT_F32_I32, 96, V(92)                    ; v_cvt_f32_i32_e32 v96, v92
    V_VOP2      VOP2_MUL_F32, 103, V(102), 48                  ; v_mul_f32_e32 v103, v102, v48
    V_VOP2      VOP2_FMAC_F32, 80, V(103), 96                  ; v_fmac_f32_e32 v80, v103, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(93)                    ; v_cvt_f32_i32_e32 v96, v93
    V_VOP2      VOP2_MUL_F32, 103, V(102), 49                  ; v_mul_f32_e32 v103, v102, v49
    V_VOP2      VOP2_FMAC_F32, 81, V(103), 96                  ; v_fmac_f32_e32 v81, v103, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(94)                    ; v_cvt_f32_i32_e32 v96, v94
    V_VOP2      VOP2_MUL_F32, 103, V(102), 50                  ; v_mul_f32_e32 v103, v102, v50
    V_VOP2      VOP2_FMAC_F32, 82, V(103), 96                  ; v_fmac_f32_e32 v82, v103, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(95)                    ; v_cvt_f32_i32_e32 v96, v95
    V_VOP2      VOP2_MUL_F32, 103, V(102), 51                  ; v_mul_f32_e32 v103, v102, v51
    V_VOP2      VOP2_FMAC_F32, 83, V(103), 96                  ; v_fmac_f32_e32 v83, v103, v96
    V_VOP1      VOP1_MOV_B32, 92, IK(0)                        ; v_mov_b32_e32 v92, 0
    V_VOP1      VOP1_MOV_B32, 93, IK(0)                        ; v_mov_b32_e32 v93, 0
    V_VOP1      VOP1_MOV_B32, 94, IK(0)                        ; v_mov_b32_e32 v94, 0
    V_VOP1      VOP1_MOV_B32, 95, IK(0)                        ; v_mov_b32_e32 v95, 0
    V_VOP2      VOP2_AND_B32, 97, 27, 64                       ; v_and_b32_e32 v97, s27, v64
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(16), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v16, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(24), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v24, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(32), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v32, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(40), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v40, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 64                ; v_lshrrev_b32_e32 v97, 4, v64
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(20), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v20, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(28), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v28, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(36), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v36, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(44), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v44, v95
    V_VOP2      VOP2_AND_B32, 97, 27, 65                       ; v_and_b32_e32 v97, s27, v65
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(17), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v17, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(25), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v25, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(33), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v33, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(41), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v41, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 65                ; v_lshrrev_b32_e32 v97, 4, v65
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(21), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v21, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(29), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v29, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(37), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v37, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(45), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v45, v95
    V_VOP2      VOP2_AND_B32, 97, 27, 66                       ; v_and_b32_e32 v97, s27, v66
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(18), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v18, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(26), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v26, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(34), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v34, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(42), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v42, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 66                ; v_lshrrev_b32_e32 v97, 4, v66
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(22), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v22, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(30), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v30, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(38), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v38, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(46), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v46, v95
    V_VOP2      VOP2_AND_B32, 97, 27, 67                       ; v_and_b32_e32 v97, s27, v67
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(19), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v19, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(27), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v27, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(35), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v35, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(43), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v43, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 67                ; v_lshrrev_b32_e32 v97, 4, v67
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(23), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v23, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(31), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v31, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(39), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v39, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(47), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v47, v95
    V_VOP1      VOP1_CVT_F32_I32, 102, V(68)                   ; v_cvt_f32_i32_e32 v102, v68
    V_VOP1      VOP1_CVT_F32_F16, 103, V(69)                   ; v_cvt_f32_f16_e32 v103, v69
    V_VOP2      VOP2_MUL_F32, 102, V(102), 103                 ; v_mul_f32_e32 v102, v102, v103
    V_VOP1      VOP1_CVT_F32_I32, 96, V(92)                    ; v_cvt_f32_i32_e32 v96, v92
    V_VOP2      VOP2_MUL_F32, 103, V(102), 48                  ; v_mul_f32_e32 v103, v102, v48
    V_VOP2      VOP2_FMAC_F32, 84, V(103), 96                  ; v_fmac_f32_e32 v84, v103, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(93)                    ; v_cvt_f32_i32_e32 v96, v93
    V_VOP2      VOP2_MUL_F32, 103, V(102), 49                  ; v_mul_f32_e32 v103, v102, v49
    V_VOP2      VOP2_FMAC_F32, 85, V(103), 96                  ; v_fmac_f32_e32 v85, v103, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(94)                    ; v_cvt_f32_i32_e32 v96, v94
    V_VOP2      VOP2_MUL_F32, 103, V(102), 50                  ; v_mul_f32_e32 v103, v102, v50
    V_VOP2      VOP2_FMAC_F32, 86, V(103), 96                  ; v_fmac_f32_e32 v86, v103, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(95)                    ; v_cvt_f32_i32_e32 v96, v95
    V_VOP2      VOP2_MUL_F32, 103, V(102), 51                  ; v_mul_f32_e32 v103, v102, v51
    V_VOP2      VOP2_FMAC_F32, 87, V(103), 96                  ; v_fmac_f32_e32 v87, v103, v96
    V_VOP1      VOP1_MOV_B32, 92, IK(0)                        ; v_mov_b32_e32 v92, 0
    V_VOP1      VOP1_MOV_B32, 93, IK(0)                        ; v_mov_b32_e32 v93, 0
    V_VOP1      VOP1_MOV_B32, 94, IK(0)                        ; v_mov_b32_e32 v94, 0
    V_VOP1      VOP1_MOV_B32, 95, IK(0)                        ; v_mov_b32_e32 v95, 0
    V_VOP2      VOP2_AND_B32, 97, 27, 70                       ; v_and_b32_e32 v97, s27, v70
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(16), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v16, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(24), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v24, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(32), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v32, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(40), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v40, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 70                ; v_lshrrev_b32_e32 v97, 4, v70
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(20), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v20, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(28), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v28, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(36), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v36, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(44), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v44, v95
    V_VOP2      VOP2_AND_B32, 97, 27, 71                       ; v_and_b32_e32 v97, s27, v71
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(17), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v17, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(25), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v25, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(33), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v33, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(41), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v41, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 71                ; v_lshrrev_b32_e32 v97, 4, v71
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(21), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v21, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(29), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v29, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(37), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v37, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(45), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v45, v95
    V_VOP2      VOP2_AND_B32, 97, 27, 72                       ; v_and_b32_e32 v97, s27, v72
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(18), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v18, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(26), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v26, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(34), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v34, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(42), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v42, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 72                ; v_lshrrev_b32_e32 v97, 4, v72
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(22), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v22, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(30), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v30, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(38), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v38, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(46), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v46, v95
    V_VOP2      VOP2_AND_B32, 97, 27, 73                       ; v_and_b32_e32 v97, s27, v73
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(19), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v19, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(27), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v27, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(35), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v35, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(43), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v43, v95
    V_VOP2      VOP2_LSHRREV_B32, 97, IK(4), 73                ; v_lshrrev_b32_e32 v97, 4, v73
    V_VOP2      VOP2_AND_B32, 97, 27, 97                       ; v_and_b32_e32 v97, s27, v97
    V_VOP2      VOP2_AND_B32, 98, 28, 97                       ; v_and_b32_e32 v98, s28, v97
    V_VOP3      VOP3_PERM_B32, 101, V(9), V(8), V(98), 0x0, 0x0 ; v_perm_b32 v101, v9, v8, v98
    V_VOP3      VOP3_PERM_B32, 99, V(11), V(10), V(98), 0x0, 0x0 ; v_perm_b32 v99, v11, v10, v98
    V_VOP2      VOP2_LSHRREV_B32, 98, IK(3), 97                ; v_lshrrev_b32_e32 v98, 3, v97
    V_VOP2      VOP2_AND_B32, 98, 30, 98                       ; v_and_b32_e32 v98, s30, v98
    V_VOP2      VOP2_LSHLREV_B32, 100, IK(8), 98               ; v_lshlrev_b32_e32 v100, 8, v98
    V_VOP2      VOP2_SUB_NC_U32, 100, V(100), 98               ; v_sub_nc_u32_e32 v100, v100, v98
    V_VOP3      VOP3_BFI_B32, 101, V(100), V(99), V(101), 0x0, 0x0 ; v_bfi_b32 v101, v100, v99, v101
    V_VOP3P     VOP3P_DOT4_I32_I8, 92, V(101), V(23), V(92), 0x40, 0x3 ; v_dot4_i32_i8 v92, v101, v23, v92
    V_VOP3P     VOP3P_DOT4_I32_I8, 93, V(101), V(31), V(93), 0x40, 0x3 ; v_dot4_i32_i8 v93, v101, v31, v93
    V_VOP3P     VOP3P_DOT4_I32_I8, 94, V(101), V(39), V(94), 0x40, 0x3 ; v_dot4_i32_i8 v94, v101, v39, v94
    V_VOP3P     VOP3P_DOT4_I32_I8, 95, V(101), V(47), V(95), 0x40, 0x3 ; v_dot4_i32_i8 v95, v101, v47, v95
    V_VOP1      VOP1_CVT_F32_I32, 102, V(74)                   ; v_cvt_f32_i32_e32 v102, v74
    V_VOP1      VOP1_CVT_F32_F16, 103, V(75)                   ; v_cvt_f32_f16_e32 v103, v75
    V_VOP2      VOP2_MUL_F32, 102, V(102), 103                 ; v_mul_f32_e32 v102, v102, v103
    V_VOP1      VOP1_CVT_F32_I32, 96, V(92)                    ; v_cvt_f32_i32_e32 v96, v92
    V_VOP2      VOP2_MUL_F32, 103, V(102), 48                  ; v_mul_f32_e32 v103, v102, v48
    V_VOP2      VOP2_FMAC_F32, 88, V(103), 96                  ; v_fmac_f32_e32 v88, v103, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(93)                    ; v_cvt_f32_i32_e32 v96, v93
    V_VOP2      VOP2_MUL_F32, 103, V(102), 49                  ; v_mul_f32_e32 v103, v102, v49
    V_VOP2      VOP2_FMAC_F32, 89, V(103), 96                  ; v_fmac_f32_e32 v89, v103, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(94)                    ; v_cvt_f32_i32_e32 v96, v94
    V_VOP2      VOP2_MUL_F32, 103, V(102), 50                  ; v_mul_f32_e32 v103, v102, v50
    V_VOP2      VOP2_FMAC_F32, 90, V(103), 96                  ; v_fmac_f32_e32 v90, v103, v96
    V_VOP1      VOP1_CVT_F32_I32, 96, V(95)                    ; v_cvt_f32_i32_e32 v96, v95
    V_VOP2      VOP2_MUL_F32, 103, V(102), 51                  ; v_mul_f32_e32 v103, v102, v51
    V_VOP2      VOP2_FMAC_F32, 91, V(103), 96                  ; v_fmac_f32_e32 v91, v103, v96
    V_VOP2      VOP2_ADD_NC_U32, 2, 20, 2                      ; v_add_nc_u32_e32 v2, s20, v2
    V_VOP2      VOP2_ADD_NC_U32, 3, 21, 3                      ; v_add_nc_u32_e32 v3, s21, v3
    V_VOP2      VOP2_ADD_NC_U32, 4, 22, 4                      ; v_add_nc_u32_e32 v4, s22, v4
    V_VOP2      VOP2_ADD_NC_U32, 5, 23, 5                      ; v_add_nc_u32_e32 v5, s23, v5
    V_VOP2      VOP2_ADD_NC_U32, 6, 29, 6                      ; v_add_nc_u32_e32 v6, s29, v6
    S_SOP2      SOP2_SUB_U32, 18, 18, IK(1)                    ; s_sub_u32 s18, s18, 1
    S_SOPC      SOPC_CMP_LG_U32, 18, IK(0)                     ; s_cmp_lg_u32 s18, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loop                       ; s_cbranch_scc1 .Lloop
    DS_OP       DS_SWIZZLE_B32, 16, 76, 0, 0, 0x401f           ; ds_swizzle_b32 v16, v76 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 17, 77, 0, 0, 0x401f           ; ds_swizzle_b32 v17, v77 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 18, 78, 0, 0, 0x401f           ; ds_swizzle_b32 v18, v78 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 19, 79, 0, 0, 0x401f           ; ds_swizzle_b32 v19, v79 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 20, 80, 0, 0, 0x401f           ; ds_swizzle_b32 v20, v80 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 21, 81, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v81 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 22, 82, 0, 0, 0x401f           ; ds_swizzle_b32 v22, v82 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 23, 83, 0, 0, 0x401f           ; ds_swizzle_b32 v23, v83 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 24, 84, 0, 0, 0x401f           ; ds_swizzle_b32 v24, v84 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 25, 85, 0, 0, 0x401f           ; ds_swizzle_b32 v25, v85 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 26, 86, 0, 0, 0x401f           ; ds_swizzle_b32 v26, v86 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 27, 87, 0, 0, 0x401f           ; ds_swizzle_b32 v27, v87 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 28, 88, 0, 0, 0x401f           ; ds_swizzle_b32 v28, v88 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 29, 89, 0, 0, 0x401f           ; ds_swizzle_b32 v29, v89 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 30, 90, 0, 0, 0x401f           ; ds_swizzle_b32 v30, v90 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 31, 91, 0, 0, 0x401f           ; ds_swizzle_b32 v31, v91 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 76, V(76), 16                    ; v_add_f32_e32 v76, v76, v16
    V_VOP2      VOP2_ADD_F32, 77, V(77), 17                    ; v_add_f32_e32 v77, v77, v17
    V_VOP2      VOP2_ADD_F32, 78, V(78), 18                    ; v_add_f32_e32 v78, v78, v18
    V_VOP2      VOP2_ADD_F32, 79, V(79), 19                    ; v_add_f32_e32 v79, v79, v19
    V_VOP2      VOP2_ADD_F32, 80, V(80), 20                    ; v_add_f32_e32 v80, v80, v20
    V_VOP2      VOP2_ADD_F32, 81, V(81), 21                    ; v_add_f32_e32 v81, v81, v21
    V_VOP2      VOP2_ADD_F32, 82, V(82), 22                    ; v_add_f32_e32 v82, v82, v22
    V_VOP2      VOP2_ADD_F32, 83, V(83), 23                    ; v_add_f32_e32 v83, v83, v23
    V_VOP2      VOP2_ADD_F32, 84, V(84), 24                    ; v_add_f32_e32 v84, v84, v24
    V_VOP2      VOP2_ADD_F32, 85, V(85), 25                    ; v_add_f32_e32 v85, v85, v25
    V_VOP2      VOP2_ADD_F32, 86, V(86), 26                    ; v_add_f32_e32 v86, v86, v26
    V_VOP2      VOP2_ADD_F32, 87, V(87), 27                    ; v_add_f32_e32 v87, v87, v27
    V_VOP2      VOP2_ADD_F32, 88, V(88), 28                    ; v_add_f32_e32 v88, v88, v28
    V_VOP2      VOP2_ADD_F32, 89, V(89), 29                    ; v_add_f32_e32 v89, v89, v29
    V_VOP2      VOP2_ADD_F32, 90, V(90), 30                    ; v_add_f32_e32 v90, v90, v30
    V_VOP2      VOP2_ADD_F32, 91, V(91), 31                    ; v_add_f32_e32 v91, v91, v31
    DS_OP       DS_SWIZZLE_B32, 16, 76, 0, 0, 0x201f           ; ds_swizzle_b32 v16, v76 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 17, 77, 0, 0, 0x201f           ; ds_swizzle_b32 v17, v77 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 18, 78, 0, 0, 0x201f           ; ds_swizzle_b32 v18, v78 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 19, 79, 0, 0, 0x201f           ; ds_swizzle_b32 v19, v79 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 20, 80, 0, 0, 0x201f           ; ds_swizzle_b32 v20, v80 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 21, 81, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v81 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 22, 82, 0, 0, 0x201f           ; ds_swizzle_b32 v22, v82 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 23, 83, 0, 0, 0x201f           ; ds_swizzle_b32 v23, v83 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 24, 84, 0, 0, 0x201f           ; ds_swizzle_b32 v24, v84 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 25, 85, 0, 0, 0x201f           ; ds_swizzle_b32 v25, v85 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 26, 86, 0, 0, 0x201f           ; ds_swizzle_b32 v26, v86 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 27, 87, 0, 0, 0x201f           ; ds_swizzle_b32 v27, v87 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 28, 88, 0, 0, 0x201f           ; ds_swizzle_b32 v28, v88 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 29, 89, 0, 0, 0x201f           ; ds_swizzle_b32 v29, v89 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 30, 90, 0, 0, 0x201f           ; ds_swizzle_b32 v30, v90 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 31, 91, 0, 0, 0x201f           ; ds_swizzle_b32 v31, v91 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 76, V(76), 16                    ; v_add_f32_e32 v76, v76, v16
    V_VOP2      VOP2_ADD_F32, 77, V(77), 17                    ; v_add_f32_e32 v77, v77, v17
    V_VOP2      VOP2_ADD_F32, 78, V(78), 18                    ; v_add_f32_e32 v78, v78, v18
    V_VOP2      VOP2_ADD_F32, 79, V(79), 19                    ; v_add_f32_e32 v79, v79, v19
    V_VOP2      VOP2_ADD_F32, 80, V(80), 20                    ; v_add_f32_e32 v80, v80, v20
    V_VOP2      VOP2_ADD_F32, 81, V(81), 21                    ; v_add_f32_e32 v81, v81, v21
    V_VOP2      VOP2_ADD_F32, 82, V(82), 22                    ; v_add_f32_e32 v82, v82, v22
    V_VOP2      VOP2_ADD_F32, 83, V(83), 23                    ; v_add_f32_e32 v83, v83, v23
    V_VOP2      VOP2_ADD_F32, 84, V(84), 24                    ; v_add_f32_e32 v84, v84, v24
    V_VOP2      VOP2_ADD_F32, 85, V(85), 25                    ; v_add_f32_e32 v85, v85, v25
    V_VOP2      VOP2_ADD_F32, 86, V(86), 26                    ; v_add_f32_e32 v86, v86, v26
    V_VOP2      VOP2_ADD_F32, 87, V(87), 27                    ; v_add_f32_e32 v87, v87, v27
    V_VOP2      VOP2_ADD_F32, 88, V(88), 28                    ; v_add_f32_e32 v88, v88, v28
    V_VOP2      VOP2_ADD_F32, 89, V(89), 29                    ; v_add_f32_e32 v89, v89, v29
    V_VOP2      VOP2_ADD_F32, 90, V(90), 30                    ; v_add_f32_e32 v90, v90, v30
    V_VOP2      VOP2_ADD_F32, 91, V(91), 31                    ; v_add_f32_e32 v91, v91, v31
    DS_OP       DS_SWIZZLE_B32, 16, 76, 0, 0, 0x101f           ; ds_swizzle_b32 v16, v76 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 17, 77, 0, 0, 0x101f           ; ds_swizzle_b32 v17, v77 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 18, 78, 0, 0, 0x101f           ; ds_swizzle_b32 v18, v78 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 19, 79, 0, 0, 0x101f           ; ds_swizzle_b32 v19, v79 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 20, 80, 0, 0, 0x101f           ; ds_swizzle_b32 v20, v80 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 21, 81, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v81 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 22, 82, 0, 0, 0x101f           ; ds_swizzle_b32 v22, v82 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 23, 83, 0, 0, 0x101f           ; ds_swizzle_b32 v23, v83 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 24, 84, 0, 0, 0x101f           ; ds_swizzle_b32 v24, v84 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 25, 85, 0, 0, 0x101f           ; ds_swizzle_b32 v25, v85 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 26, 86, 0, 0, 0x101f           ; ds_swizzle_b32 v26, v86 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 27, 87, 0, 0, 0x101f           ; ds_swizzle_b32 v27, v87 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 28, 88, 0, 0, 0x101f           ; ds_swizzle_b32 v28, v88 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 29, 89, 0, 0, 0x101f           ; ds_swizzle_b32 v29, v89 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 30, 90, 0, 0, 0x101f           ; ds_swizzle_b32 v30, v90 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 31, 91, 0, 0, 0x101f           ; ds_swizzle_b32 v31, v91 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 76, V(76), 16                    ; v_add_f32_e32 v76, v76, v16
    V_VOP2      VOP2_ADD_F32, 77, V(77), 17                    ; v_add_f32_e32 v77, v77, v17
    V_VOP2      VOP2_ADD_F32, 78, V(78), 18                    ; v_add_f32_e32 v78, v78, v18
    V_VOP2      VOP2_ADD_F32, 79, V(79), 19                    ; v_add_f32_e32 v79, v79, v19
    V_VOP2      VOP2_ADD_F32, 80, V(80), 20                    ; v_add_f32_e32 v80, v80, v20
    V_VOP2      VOP2_ADD_F32, 81, V(81), 21                    ; v_add_f32_e32 v81, v81, v21
    V_VOP2      VOP2_ADD_F32, 82, V(82), 22                    ; v_add_f32_e32 v82, v82, v22
    V_VOP2      VOP2_ADD_F32, 83, V(83), 23                    ; v_add_f32_e32 v83, v83, v23
    V_VOP2      VOP2_ADD_F32, 84, V(84), 24                    ; v_add_f32_e32 v84, v84, v24
    V_VOP2      VOP2_ADD_F32, 85, V(85), 25                    ; v_add_f32_e32 v85, v85, v25
    V_VOP2      VOP2_ADD_F32, 86, V(86), 26                    ; v_add_f32_e32 v86, v86, v26
    V_VOP2      VOP2_ADD_F32, 87, V(87), 27                    ; v_add_f32_e32 v87, v87, v27
    V_VOP2      VOP2_ADD_F32, 88, V(88), 28                    ; v_add_f32_e32 v88, v88, v28
    V_VOP2      VOP2_ADD_F32, 89, V(89), 29                    ; v_add_f32_e32 v89, v89, v29
    V_VOP2      VOP2_ADD_F32, 90, V(90), 30                    ; v_add_f32_e32 v90, v90, v30
    V_VOP2      VOP2_ADD_F32, 91, V(91), 31                    ; v_add_f32_e32 v91, v91, v31
    DS_OP       DS_SWIZZLE_B32, 16, 76, 0, 0, 0x81f            ; ds_swizzle_b32 v16, v76 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 17, 77, 0, 0, 0x81f            ; ds_swizzle_b32 v17, v77 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 18, 78, 0, 0, 0x81f            ; ds_swizzle_b32 v18, v78 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 19, 79, 0, 0, 0x81f            ; ds_swizzle_b32 v19, v79 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 20, 80, 0, 0, 0x81f            ; ds_swizzle_b32 v20, v80 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 21, 81, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v81 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 22, 82, 0, 0, 0x81f            ; ds_swizzle_b32 v22, v82 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 23, 83, 0, 0, 0x81f            ; ds_swizzle_b32 v23, v83 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 24, 84, 0, 0, 0x81f            ; ds_swizzle_b32 v24, v84 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 25, 85, 0, 0, 0x81f            ; ds_swizzle_b32 v25, v85 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 26, 86, 0, 0, 0x81f            ; ds_swizzle_b32 v26, v86 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 27, 87, 0, 0, 0x81f            ; ds_swizzle_b32 v27, v87 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 28, 88, 0, 0, 0x81f            ; ds_swizzle_b32 v28, v88 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 29, 89, 0, 0, 0x81f            ; ds_swizzle_b32 v29, v89 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 30, 90, 0, 0, 0x81f            ; ds_swizzle_b32 v30, v90 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 31, 91, 0, 0, 0x81f            ; ds_swizzle_b32 v31, v91 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 76, V(76), 16                    ; v_add_f32_e32 v76, v76, v16
    V_VOP2      VOP2_ADD_F32, 77, V(77), 17                    ; v_add_f32_e32 v77, v77, v17
    V_VOP2      VOP2_ADD_F32, 78, V(78), 18                    ; v_add_f32_e32 v78, v78, v18
    V_VOP2      VOP2_ADD_F32, 79, V(79), 19                    ; v_add_f32_e32 v79, v79, v19
    V_VOP2      VOP2_ADD_F32, 80, V(80), 20                    ; v_add_f32_e32 v80, v80, v20
    V_VOP2      VOP2_ADD_F32, 81, V(81), 21                    ; v_add_f32_e32 v81, v81, v21
    V_VOP2      VOP2_ADD_F32, 82, V(82), 22                    ; v_add_f32_e32 v82, v82, v22
    V_VOP2      VOP2_ADD_F32, 83, V(83), 23                    ; v_add_f32_e32 v83, v83, v23
    V_VOP2      VOP2_ADD_F32, 84, V(84), 24                    ; v_add_f32_e32 v84, v84, v24
    V_VOP2      VOP2_ADD_F32, 85, V(85), 25                    ; v_add_f32_e32 v85, v85, v25
    V_VOP2      VOP2_ADD_F32, 86, V(86), 26                    ; v_add_f32_e32 v86, v86, v26
    V_VOP2      VOP2_ADD_F32, 87, V(87), 27                    ; v_add_f32_e32 v87, v87, v27
    V_VOP2      VOP2_ADD_F32, 88, V(88), 28                    ; v_add_f32_e32 v88, v88, v28
    V_VOP2      VOP2_ADD_F32, 89, V(89), 29                    ; v_add_f32_e32 v89, v89, v29
    V_VOP2      VOP2_ADD_F32, 90, V(90), 30                    ; v_add_f32_e32 v90, v90, v30
    V_VOP2      VOP2_ADD_F32, 91, V(91), 31                    ; v_add_f32_e32 v91, v91, v31
    DS_OP       DS_SWIZZLE_B32, 16, 76, 0, 0, 0x41f            ; ds_swizzle_b32 v16, v76 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 17, 77, 0, 0, 0x41f            ; ds_swizzle_b32 v17, v77 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 18, 78, 0, 0, 0x41f            ; ds_swizzle_b32 v18, v78 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 19, 79, 0, 0, 0x41f            ; ds_swizzle_b32 v19, v79 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 20, 80, 0, 0, 0x41f            ; ds_swizzle_b32 v20, v80 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 21, 81, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v81 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 22, 82, 0, 0, 0x41f            ; ds_swizzle_b32 v22, v82 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 23, 83, 0, 0, 0x41f            ; ds_swizzle_b32 v23, v83 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 24, 84, 0, 0, 0x41f            ; ds_swizzle_b32 v24, v84 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 25, 85, 0, 0, 0x41f            ; ds_swizzle_b32 v25, v85 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 26, 86, 0, 0, 0x41f            ; ds_swizzle_b32 v26, v86 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 27, 87, 0, 0, 0x41f            ; ds_swizzle_b32 v27, v87 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 28, 88, 0, 0, 0x41f            ; ds_swizzle_b32 v28, v88 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 29, 89, 0, 0, 0x41f            ; ds_swizzle_b32 v29, v89 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 30, 90, 0, 0, 0x41f            ; ds_swizzle_b32 v30, v90 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 31, 91, 0, 0, 0x41f            ; ds_swizzle_b32 v31, v91 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 76, V(76), 16                    ; v_add_f32_e32 v76, v76, v16
    V_VOP2      VOP2_ADD_F32, 77, V(77), 17                    ; v_add_f32_e32 v77, v77, v17
    V_VOP2      VOP2_ADD_F32, 78, V(78), 18                    ; v_add_f32_e32 v78, v78, v18
    V_VOP2      VOP2_ADD_F32, 79, V(79), 19                    ; v_add_f32_e32 v79, v79, v19
    V_VOP2      VOP2_ADD_F32, 80, V(80), 20                    ; v_add_f32_e32 v80, v80, v20
    V_VOP2      VOP2_ADD_F32, 81, V(81), 21                    ; v_add_f32_e32 v81, v81, v21
    V_VOP2      VOP2_ADD_F32, 82, V(82), 22                    ; v_add_f32_e32 v82, v82, v22
    V_VOP2      VOP2_ADD_F32, 83, V(83), 23                    ; v_add_f32_e32 v83, v83, v23
    V_VOP2      VOP2_ADD_F32, 84, V(84), 24                    ; v_add_f32_e32 v84, v84, v24
    V_VOP2      VOP2_ADD_F32, 85, V(85), 25                    ; v_add_f32_e32 v85, v85, v25
    V_VOP2      VOP2_ADD_F32, 86, V(86), 26                    ; v_add_f32_e32 v86, v86, v26
    V_VOP2      VOP2_ADD_F32, 87, V(87), 27                    ; v_add_f32_e32 v87, v87, v27
    V_VOP2      VOP2_ADD_F32, 88, V(88), 28                    ; v_add_f32_e32 v88, v88, v28
    V_VOP2      VOP2_ADD_F32, 89, V(89), 29                    ; v_add_f32_e32 v89, v89, v29
    V_VOP2      VOP2_ADD_F32, 90, V(90), 30                    ; v_add_f32_e32 v90, v90, v30
    V_VOP2      VOP2_ADD_F32, 91, V(91), 31                    ; v_add_f32_e32 v91, v91, v31
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    S_SOP1      SOP1_MOV_B32, 26, LIT                          ; s_mov_b32 s26, 0xbfb8aa3b
    dd          0xBFB8AA3B
    V_VOP1      VOP1_MOV_B32, 2, IK(0)                         ; v_mov_b32_e32 v2, 0
    S_SOP2      SOP2_LSHL_B32, 17, 16, IK(2)                   ; s_lshl_b32 s17, s16, 2
    S_SOPC      SOPC_CMP_LE_U32, 31, IK(0)                     ; s_cmp_le_u32 s31, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 96, 26, 76                       ; v_mul_f32_e32 v96, s26, v76
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 32, V(76), 96                    ; v_mul_f32_e32 v32, v76, v96
    V_VOP2      VOP2_MUL_F32, 32, V(32), 84                    ; v_mul_f32_e32 v32, v32, v84
    V_VOP2      VOP2_MUL_F32, 96, 26, 80                       ; v_mul_f32_e32 v96, s26, v80
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 33, V(80), 96                    ; v_mul_f32_e32 v33, v80, v96
    V_VOP2      VOP2_MUL_F32, 33, V(33), 88                    ; v_mul_f32_e32 v33, v33, v88
    S_SOP2      SOP2_ADD_U32, 24, 56, 17                       ; s_add_u32 s24, s56, s17
    S_SOP2      SOP2_ADDC_U32, 25, 57, IK(0)                   ; s_addc_u32 s25, s57, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 32, 24, 0             ; global_store_dwordx2 v2, v[32:33], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 31, IK(1)                     ; s_cmp_le_u32 s31, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 96, 26, 77                       ; v_mul_f32_e32 v96, s26, v77
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 32, V(77), 96                    ; v_mul_f32_e32 v32, v77, v96
    V_VOP2      VOP2_MUL_F32, 32, V(32), 85                    ; v_mul_f32_e32 v32, v32, v85
    V_VOP2      VOP2_MUL_F32, 96, 26, 81                       ; v_mul_f32_e32 v96, s26, v81
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 33, V(81), 96                    ; v_mul_f32_e32 v33, v81, v96
    V_VOP2      VOP2_MUL_F32, 33, V(33), 89                    ; v_mul_f32_e32 v33, v33, v89
    S_SOP2      SOP2_ADD_U32, 24, 58, 17                       ; s_add_u32 s24, s58, s17
    S_SOP2      SOP2_ADDC_U32, 25, 59, IK(0)                   ; s_addc_u32 s25, s59, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 32, 24, 0             ; global_store_dwordx2 v2, v[32:33], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 31, IK(2)                     ; s_cmp_le_u32 s31, 2
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 96, 26, 78                       ; v_mul_f32_e32 v96, s26, v78
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 32, V(78), 96                    ; v_mul_f32_e32 v32, v78, v96
    V_VOP2      VOP2_MUL_F32, 32, V(32), 86                    ; v_mul_f32_e32 v32, v32, v86
    V_VOP2      VOP2_MUL_F32, 96, 26, 82                       ; v_mul_f32_e32 v96, s26, v82
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 33, V(82), 96                    ; v_mul_f32_e32 v33, v82, v96
    V_VOP2      VOP2_MUL_F32, 33, V(33), 90                    ; v_mul_f32_e32 v33, v33, v90
    S_SOP2      SOP2_ADD_U32, 24, 60, 17                       ; s_add_u32 s24, s60, s17
    S_SOP2      SOP2_ADDC_U32, 25, 61, IK(0)                   ; s_addc_u32 s25, s61, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 32, 24, 0             ; global_store_dwordx2 v2, v[32:33], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 31, IK(3)                     ; s_cmp_le_u32 s31, 3
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 96, 26, 79                       ; v_mul_f32_e32 v96, s26, v79
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 32, V(79), 96                    ; v_mul_f32_e32 v32, v79, v96
    V_VOP2      VOP2_MUL_F32, 32, V(32), 87                    ; v_mul_f32_e32 v32, v32, v87
    V_VOP2      VOP2_MUL_F32, 96, 26, 83                       ; v_mul_f32_e32 v96, s26, v83
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 33, V(83), 96                    ; v_mul_f32_e32 v33, v83, v96
    V_VOP2      VOP2_MUL_F32, 33, V(33), 91                    ; v_mul_f32_e32 v33, v33, v91
    S_SOP2      SOP2_ADD_U32, 24, 62, 17                       ; s_add_u32 s24, s62, s17
    S_SOP2      SOP2_ADDC_U32, 25, 63, IK(0)                   ; s_addc_u32 s25, s63, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 32, 24, 0             ; global_store_dwordx2 v2, v[32:33], s[24:25]
.done:
    S_ENDPGM                                                   ; s_endpgm
amd_gemv_iq4xs_q8_mt_code_end:
    S_CODE_END_PAD
amd_gemv_iq4xs_q8_mt_end:
%define AMD_GEMV_IQ4XS_Q8_MT_SIZE (amd_gemv_iq4xs_q8_mt_end - amd_gemv_iq4xs_q8_mt_kd)
