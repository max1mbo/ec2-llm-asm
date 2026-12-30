// doc: RDNA2 DP4A (v_dot4_i32_i8) IQ4_XS MoE gate|up + fused SwiGLU (NT=4, 112 VGPRs).
// doc: Fixed shape K=2048, N_gate=512 (1024 rows), Q8_K input activations (xq, xd), ntok in 1..4.
// doc: kernarg (40 B): +0 W_gu, +8 xq (i8[ntok][2048]), +16 xd (f32[ntok][8]), +24 h (f32[ntok][512]), +32 ntok.
// kd: name=gemv_iq4xs_q8_mt karg=40 lds=0 vgprs=112 rsrc2=RSRC2_KARG_TGIDX
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dword s31, s[0:1], 0x20
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s16, v1
  v_and_b32 v1, 31, v0
  s_lshl_b32 s17, s2, 4
  s_lshl_b32 s16, s16, 1
  s_add_u32 s16, s17, s16
  v_lshlrev_b32 v2, 5, v1
  v_lshlrev_b32 v3, 4, v1
  v_mov_b32 v4, v1
  v_lshrrev_b32 v5, 3, v1
  v_lshlrev_b32 v6, 2, v5
  v_lshlrev_b32 v5, 1, v5
  v_mov_b32 v8, 0xbfad9881
  v_mov_b32 v9, 0xf6eaddcf
  v_mov_b32 v10, 0x26190d01
  v_mov_b32 v11, 0x71594535
  v_mov_b32 v76, 0
  v_mov_b32 v77, 0
  v_mov_b32 v78, 0
  v_mov_b32 v79, 0
  v_mov_b32 v80, 0
  v_mov_b32 v81, 0
  v_mov_b32 v82, 0
  v_mov_b32 v83, 0
  v_mov_b32 v84, 0
  v_mov_b32 v85, 0
  v_mov_b32 v86, 0
  v_mov_b32 v87, 0
  v_mov_b32 v88, 0
  v_mov_b32 v89, 0
  v_mov_b32 v90, 0
  v_mov_b32 v91, 0
  s_mov_b32 s27, 0x0f0f0f0f
  s_mov_b32 s28, 0x07070707
  s_mov_b32 s30, 0x01010101
  s_movk_i32 s20, 0x400
  s_movk_i32 s21, 0x200
  s_movk_i32 s22, 0x20
  s_movk_i32 s23, 0x8
  s_movk_i32 s29, 0x10
  s_movk_i32 s18, 2
  s_waitcnt lgkmcnt(0)
  s_sub_u32 s19, s31, 1
  s_min_u32 s17, s19, 0
  s_lshl_b32 s24, s17, 11
  s_add_u32 s40, s6, s24
  s_addc_u32 s41, s7, 0
  s_lshl_b32 s24, s17, 5
  s_add_u32 s48, s8, s24
  s_addc_u32 s49, s9, 0
  s_movk_i32 s24, 0
  s_add_u32 s56, s10, s24
  s_addc_u32 s57, s11, 0
  s_min_u32 s17, s19, 1
  s_lshl_b32 s24, s17, 11
  s_add_u32 s42, s6, s24
  s_addc_u32 s43, s7, 0
  s_lshl_b32 s24, s17, 5
  s_add_u32 s50, s8, s24
  s_addc_u32 s51, s9, 0
  s_movk_i32 s24, 2048
  s_add_u32 s58, s10, s24
  s_addc_u32 s59, s11, 0
  s_min_u32 s17, s19, 2
  s_lshl_b32 s24, s17, 11
  s_add_u32 s44, s6, s24
  s_addc_u32 s45, s7, 0
  s_lshl_b32 s24, s17, 5
  s_add_u32 s52, s8, s24
  s_addc_u32 s53, s9, 0
  s_movk_i32 s24, 4096
  s_add_u32 s60, s10, s24
  s_addc_u32 s61, s11, 0
  s_min_u32 s17, s19, 3
  s_lshl_b32 s24, s17, 11
  s_add_u32 s46, s6, s24
  s_addc_u32 s47, s7, 0
  s_lshl_b32 s24, s17, 5
  s_add_u32 s54, s8, s24
  s_addc_u32 s55, s9, 0
  s_movk_i32 s24, 6144
  s_add_u32 s62, s10, s24
  s_addc_u32 s63, s11, 0
  s_add_u32 s12, s4, 0x100000
  s_addc_u32 s13, s5, 0
  s_add_u32 s14, s12, 0x10000
  s_addc_u32 s15, s13, 0
  s_lshl_b32 s17, s16, 10
  s_add_u32 s64, s4, s17
  s_addc_u32 s65, s5, 0
  s_add_u32 s66, s64, 1024
  s_addc_u32 s67, s65, 0
  s_add_u32 s68, s64, 524288
  s_addc_u32 s69, s65, 0
  s_add_u32 s70, s68, 1024
  s_addc_u32 s71, s69, 0
  s_lshl_b32 s17, s16, 6
  s_add_u32 s72, s12, s17
  s_addc_u32 s73, s13, 0
  s_add_u32 s74, s72, 64
  s_addc_u32 s75, s73, 0
  s_add_u32 s76, s72, 32768
  s_addc_u32 s77, s73, 0
  s_add_u32 s78, s76, 64
  s_addc_u32 s79, s77, 0
  s_lshl_b32 s17, s16, 4
  s_add_u32 s80, s14, s17
  s_addc_u32 s81, s15, 0
  s_add_u32 s82, s80, 16
  s_addc_u32 s83, s81, 0
  s_add_u32 s84, s80, 8192
  s_addc_u32 s85, s81, 0
  s_add_u32 s86, s84, 16
  s_addc_u32 s87, s85, 0
.Lloop:
  global_load_dwordx4 v[16:19], v2, s[40:41]
  global_load_dwordx4 v[20:23], v2, s[40:41] offset:16
  global_load_dword v48, v6, s[48:49]
  global_load_dwordx4 v[24:27], v2, s[42:43]
  global_load_dwordx4 v[28:31], v2, s[42:43] offset:16
  global_load_dword v49, v6, s[50:51]
  global_load_dwordx4 v[32:35], v2, s[44:45]
  global_load_dwordx4 v[36:39], v2, s[44:45] offset:16
  global_load_dword v50, v6, s[52:53]
  global_load_dwordx4 v[40:43], v2, s[46:47]
  global_load_dwordx4 v[44:47], v2, s[46:47] offset:16
  global_load_dword v51, v6, s[54:55]
  global_load_dwordx4 v[52:55], v3, s[64:65]
  global_load_sbyte v56, v4, s[72:73]
  global_load_ushort v57, v5, s[80:81]
  global_load_dwordx4 v[58:61], v3, s[66:67]
  global_load_sbyte v62, v4, s[74:75]
  global_load_ushort v63, v5, s[82:83]
  global_load_dwordx4 v[64:67], v3, s[68:69]
  global_load_sbyte v68, v4, s[76:77]
  global_load_ushort v69, v5, s[84:85]
  global_load_dwordx4 v[70:73], v3, s[70:71]
  global_load_sbyte v74, v4, s[78:79]
  global_load_ushort v75, v5, s[86:87]
  s_waitcnt vmcnt(0)
  v_mov_b32 v92, 0
  v_mov_b32 v93, 0
  v_mov_b32 v94, 0
  v_mov_b32 v95, 0
  v_and_b32 v97, s27, v52
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v16, v92
  v_dot4_i32_i8 v93, v101, v24, v93
  v_dot4_i32_i8 v94, v101, v32, v94
  v_dot4_i32_i8 v95, v101, v40, v95
  v_lshrrev_b32 v97, 4, v52
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v20, v92
  v_dot4_i32_i8 v93, v101, v28, v93
  v_dot4_i32_i8 v94, v101, v36, v94
  v_dot4_i32_i8 v95, v101, v44, v95
  v_and_b32 v97, s27, v53
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v17, v92
  v_dot4_i32_i8 v93, v101, v25, v93
  v_dot4_i32_i8 v94, v101, v33, v94
  v_dot4_i32_i8 v95, v101, v41, v95
  v_lshrrev_b32 v97, 4, v53
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v21, v92
  v_dot4_i32_i8 v93, v101, v29, v93
  v_dot4_i32_i8 v94, v101, v37, v94
  v_dot4_i32_i8 v95, v101, v45, v95
  v_and_b32 v97, s27, v54
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v18, v92
  v_dot4_i32_i8 v93, v101, v26, v93
  v_dot4_i32_i8 v94, v101, v34, v94
  v_dot4_i32_i8 v95, v101, v42, v95
  v_lshrrev_b32 v97, 4, v54
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v22, v92
  v_dot4_i32_i8 v93, v101, v30, v93
  v_dot4_i32_i8 v94, v101, v38, v94
  v_dot4_i32_i8 v95, v101, v46, v95
  v_and_b32 v97, s27, v55
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v19, v92
  v_dot4_i32_i8 v93, v101, v27, v93
  v_dot4_i32_i8 v94, v101, v35, v94
  v_dot4_i32_i8 v95, v101, v43, v95
  v_lshrrev_b32 v97, 4, v55
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v23, v92
  v_dot4_i32_i8 v93, v101, v31, v93
  v_dot4_i32_i8 v94, v101, v39, v94
  v_dot4_i32_i8 v95, v101, v47, v95
  v_cvt_f32_i32 v102, v56
  v_cvt_f32_f16 v103, v57
  v_mul_f32 v102, v102, v103
  v_cvt_f32_i32 v96, v92
  v_mul_f32 v103, v102, v48
  v_fmac_f32 v76, v103, v96
  v_cvt_f32_i32 v96, v93
  v_mul_f32 v103, v102, v49
  v_fmac_f32 v77, v103, v96
  v_cvt_f32_i32 v96, v94
  v_mul_f32 v103, v102, v50
  v_fmac_f32 v78, v103, v96
  v_cvt_f32_i32 v96, v95
  v_mul_f32 v103, v102, v51
  v_fmac_f32 v79, v103, v96
  v_mov_b32 v92, 0
  v_mov_b32 v93, 0
  v_mov_b32 v94, 0
  v_mov_b32 v95, 0
  v_and_b32 v97, s27, v58
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v16, v92
  v_dot4_i32_i8 v93, v101, v24, v93
  v_dot4_i32_i8 v94, v101, v32, v94
  v_dot4_i32_i8 v95, v101, v40, v95
  v_lshrrev_b32 v97, 4, v58
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v20, v92
  v_dot4_i32_i8 v93, v101, v28, v93
  v_dot4_i32_i8 v94, v101, v36, v94
  v_dot4_i32_i8 v95, v101, v44, v95
  v_and_b32 v97, s27, v59
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v17, v92
  v_dot4_i32_i8 v93, v101, v25, v93
  v_dot4_i32_i8 v94, v101, v33, v94
  v_dot4_i32_i8 v95, v101, v41, v95
  v_lshrrev_b32 v97, 4, v59
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v21, v92
  v_dot4_i32_i8 v93, v101, v29, v93
  v_dot4_i32_i8 v94, v101, v37, v94
  v_dot4_i32_i8 v95, v101, v45, v95
  v_and_b32 v97, s27, v60
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v18, v92
  v_dot4_i32_i8 v93, v101, v26, v93
  v_dot4_i32_i8 v94, v101, v34, v94
  v_dot4_i32_i8 v95, v101, v42, v95
  v_lshrrev_b32 v97, 4, v60
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v22, v92
  v_dot4_i32_i8 v93, v101, v30, v93
  v_dot4_i32_i8 v94, v101, v38, v94
  v_dot4_i32_i8 v95, v101, v46, v95
  v_and_b32 v97, s27, v61
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v19, v92
  v_dot4_i32_i8 v93, v101, v27, v93
  v_dot4_i32_i8 v94, v101, v35, v94
  v_dot4_i32_i8 v95, v101, v43, v95
  v_lshrrev_b32 v97, 4, v61
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v23, v92
  v_dot4_i32_i8 v93, v101, v31, v93
  v_dot4_i32_i8 v94, v101, v39, v94
  v_dot4_i32_i8 v95, v101, v47, v95
  v_cvt_f32_i32 v102, v62
  v_cvt_f32_f16 v103, v63
  v_mul_f32 v102, v102, v103
  v_cvt_f32_i32 v96, v92
  v_mul_f32 v103, v102, v48
  v_fmac_f32 v80, v103, v96
  v_cvt_f32_i32 v96, v93
  v_mul_f32 v103, v102, v49
  v_fmac_f32 v81, v103, v96
  v_cvt_f32_i32 v96, v94
  v_mul_f32 v103, v102, v50
  v_fmac_f32 v82, v103, v96
  v_cvt_f32_i32 v96, v95
  v_mul_f32 v103, v102, v51
  v_fmac_f32 v83, v103, v96
  v_mov_b32 v92, 0
  v_mov_b32 v93, 0
  v_mov_b32 v94, 0
  v_mov_b32 v95, 0
  v_and_b32 v97, s27, v64
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v16, v92
  v_dot4_i32_i8 v93, v101, v24, v93
  v_dot4_i32_i8 v94, v101, v32, v94
  v_dot4_i32_i8 v95, v101, v40, v95
  v_lshrrev_b32 v97, 4, v64
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v20, v92
  v_dot4_i32_i8 v93, v101, v28, v93
  v_dot4_i32_i8 v94, v101, v36, v94
  v_dot4_i32_i8 v95, v101, v44, v95
  v_and_b32 v97, s27, v65
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v17, v92
  v_dot4_i32_i8 v93, v101, v25, v93
  v_dot4_i32_i8 v94, v101, v33, v94
  v_dot4_i32_i8 v95, v101, v41, v95
  v_lshrrev_b32 v97, 4, v65
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v21, v92
  v_dot4_i32_i8 v93, v101, v29, v93
  v_dot4_i32_i8 v94, v101, v37, v94
  v_dot4_i32_i8 v95, v101, v45, v95
  v_and_b32 v97, s27, v66
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v18, v92
  v_dot4_i32_i8 v93, v101, v26, v93
  v_dot4_i32_i8 v94, v101, v34, v94
  v_dot4_i32_i8 v95, v101, v42, v95
  v_lshrrev_b32 v97, 4, v66
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v22, v92
  v_dot4_i32_i8 v93, v101, v30, v93
  v_dot4_i32_i8 v94, v101, v38, v94
  v_dot4_i32_i8 v95, v101, v46, v95
  v_and_b32 v97, s27, v67
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v19, v92
  v_dot4_i32_i8 v93, v101, v27, v93
  v_dot4_i32_i8 v94, v101, v35, v94
  v_dot4_i32_i8 v95, v101, v43, v95
  v_lshrrev_b32 v97, 4, v67
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v23, v92
  v_dot4_i32_i8 v93, v101, v31, v93
  v_dot4_i32_i8 v94, v101, v39, v94
  v_dot4_i32_i8 v95, v101, v47, v95
  v_cvt_f32_i32 v102, v68
  v_cvt_f32_f16 v103, v69
  v_mul_f32 v102, v102, v103
  v_cvt_f32_i32 v96, v92
  v_mul_f32 v103, v102, v48
  v_fmac_f32 v84, v103, v96
  v_cvt_f32_i32 v96, v93
  v_mul_f32 v103, v102, v49
  v_fmac_f32 v85, v103, v96
  v_cvt_f32_i32 v96, v94
  v_mul_f32 v103, v102, v50
  v_fmac_f32 v86, v103, v96
  v_cvt_f32_i32 v96, v95
  v_mul_f32 v103, v102, v51
  v_fmac_f32 v87, v103, v96
  v_mov_b32 v92, 0
  v_mov_b32 v93, 0
  v_mov_b32 v94, 0
  v_mov_b32 v95, 0
  v_and_b32 v97, s27, v70
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v16, v92
  v_dot4_i32_i8 v93, v101, v24, v93
  v_dot4_i32_i8 v94, v101, v32, v94
  v_dot4_i32_i8 v95, v101, v40, v95
  v_lshrrev_b32 v97, 4, v70
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v20, v92
  v_dot4_i32_i8 v93, v101, v28, v93
  v_dot4_i32_i8 v94, v101, v36, v94
  v_dot4_i32_i8 v95, v101, v44, v95
  v_and_b32 v97, s27, v71
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v17, v92
  v_dot4_i32_i8 v93, v101, v25, v93
  v_dot4_i32_i8 v94, v101, v33, v94
  v_dot4_i32_i8 v95, v101, v41, v95
  v_lshrrev_b32 v97, 4, v71
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v21, v92
  v_dot4_i32_i8 v93, v101, v29, v93
  v_dot4_i32_i8 v94, v101, v37, v94
  v_dot4_i32_i8 v95, v101, v45, v95
  v_and_b32 v97, s27, v72
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v18, v92
  v_dot4_i32_i8 v93, v101, v26, v93
  v_dot4_i32_i8 v94, v101, v34, v94
  v_dot4_i32_i8 v95, v101, v42, v95
  v_lshrrev_b32 v97, 4, v72
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v22, v92
  v_dot4_i32_i8 v93, v101, v30, v93
  v_dot4_i32_i8 v94, v101, v38, v94
  v_dot4_i32_i8 v95, v101, v46, v95
  v_and_b32 v97, s27, v73
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v19, v92
  v_dot4_i32_i8 v93, v101, v27, v93
  v_dot4_i32_i8 v94, v101, v35, v94
  v_dot4_i32_i8 v95, v101, v43, v95
  v_lshrrev_b32 v97, 4, v73
  v_and_b32 v97, s27, v97
  v_and_b32 v98, s28, v97
  v_perm_b32 v101, v9, v8, v98
  v_perm_b32 v99, v11, v10, v98
  v_lshrrev_b32 v98, 3, v97
  v_and_b32 v98, s30, v98
  v_lshlrev_b32 v100, 8, v98
  v_sub_nc_u32 v100, v100, v98
  v_bfi_b32 v101, v100, v99, v101
  v_dot4_i32_i8 v92, v101, v23, v92
  v_dot4_i32_i8 v93, v101, v31, v93
  v_dot4_i32_i8 v94, v101, v39, v94
  v_dot4_i32_i8 v95, v101, v47, v95
  v_cvt_f32_i32 v102, v74
  v_cvt_f32_f16 v103, v75
  v_mul_f32 v102, v102, v103
  v_cvt_f32_i32 v96, v92
  v_mul_f32 v103, v102, v48
  v_fmac_f32 v88, v103, v96
  v_cvt_f32_i32 v96, v93
  v_mul_f32 v103, v102, v49
  v_fmac_f32 v89, v103, v96
  v_cvt_f32_i32 v96, v94
  v_mul_f32 v103, v102, v50
  v_fmac_f32 v90, v103, v96
  v_cvt_f32_i32 v96, v95
  v_mul_f32 v103, v102, v51
  v_fmac_f32 v91, v103, v96
  v_add_nc_u32 v2, s20, v2
  v_add_nc_u32 v3, s21, v3
  v_add_nc_u32 v4, s22, v4
  v_add_nc_u32 v5, s23, v5
  v_add_nc_u32 v6, s29, v6
  s_sub_u32 s18, s18, 1
  s_cmp_lg_u32 s18, 0
  s_cbranch_scc1 .Lloop
  ds_swizzle_b32 v16, v76 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v17, v77 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v18, v78 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v19, v79 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v20, v80 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v21, v81 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v22, v82 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v23, v83 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v24, v84 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v25, v85 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v26, v86 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v27, v87 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v28, v88 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v29, v89 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v30, v90 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v31, v91 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v76, v76, v16
  v_add_f32 v77, v77, v17
  v_add_f32 v78, v78, v18
  v_add_f32 v79, v79, v19
  v_add_f32 v80, v80, v20
  v_add_f32 v81, v81, v21
  v_add_f32 v82, v82, v22
  v_add_f32 v83, v83, v23
  v_add_f32 v84, v84, v24
  v_add_f32 v85, v85, v25
  v_add_f32 v86, v86, v26
  v_add_f32 v87, v87, v27
  v_add_f32 v88, v88, v28
  v_add_f32 v89, v89, v29
  v_add_f32 v90, v90, v30
  v_add_f32 v91, v91, v31
  ds_swizzle_b32 v16, v76 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v17, v77 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v18, v78 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v19, v79 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v20, v80 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v21, v81 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v22, v82 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v23, v83 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v24, v84 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v25, v85 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v26, v86 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v27, v87 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v28, v88 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v29, v89 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v30, v90 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v31, v91 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v76, v76, v16
  v_add_f32 v77, v77, v17
  v_add_f32 v78, v78, v18
  v_add_f32 v79, v79, v19
  v_add_f32 v80, v80, v20
  v_add_f32 v81, v81, v21
  v_add_f32 v82, v82, v22
  v_add_f32 v83, v83, v23
  v_add_f32 v84, v84, v24
  v_add_f32 v85, v85, v25
  v_add_f32 v86, v86, v26
  v_add_f32 v87, v87, v27
  v_add_f32 v88, v88, v28
  v_add_f32 v89, v89, v29
  v_add_f32 v90, v90, v30
  v_add_f32 v91, v91, v31
  ds_swizzle_b32 v16, v76 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v17, v77 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v18, v78 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v19, v79 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v20, v80 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v21, v81 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v22, v82 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v23, v83 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v24, v84 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v25, v85 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v26, v86 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v27, v87 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v28, v88 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v29, v89 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v30, v90 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v31, v91 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v76, v76, v16
  v_add_f32 v77, v77, v17
  v_add_f32 v78, v78, v18
  v_add_f32 v79, v79, v19
  v_add_f32 v80, v80, v20
  v_add_f32 v81, v81, v21
  v_add_f32 v82, v82, v22
  v_add_f32 v83, v83, v23
  v_add_f32 v84, v84, v24
  v_add_f32 v85, v85, v25
  v_add_f32 v86, v86, v26
  v_add_f32 v87, v87, v27
  v_add_f32 v88, v88, v28
  v_add_f32 v89, v89, v29
  v_add_f32 v90, v90, v30
  v_add_f32 v91, v91, v31
  ds_swizzle_b32 v16, v76 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v17, v77 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v18, v78 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v19, v79 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v20, v80 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v21, v81 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v22, v82 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v23, v83 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v24, v84 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v25, v85 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v26, v86 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v27, v87 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v28, v88 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v29, v89 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v30, v90 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v31, v91 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v76, v76, v16
  v_add_f32 v77, v77, v17
  v_add_f32 v78, v78, v18
  v_add_f32 v79, v79, v19
  v_add_f32 v80, v80, v20
  v_add_f32 v81, v81, v21
  v_add_f32 v82, v82, v22
  v_add_f32 v83, v83, v23
  v_add_f32 v84, v84, v24
  v_add_f32 v85, v85, v25
  v_add_f32 v86, v86, v26
  v_add_f32 v87, v87, v27
  v_add_f32 v88, v88, v28
  v_add_f32 v89, v89, v29
  v_add_f32 v90, v90, v30
  v_add_f32 v91, v91, v31
  ds_swizzle_b32 v16, v76 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v17, v77 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v18, v78 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v19, v79 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v20, v80 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v21, v81 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v22, v82 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v23, v83 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v24, v84 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v25, v85 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v26, v86 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v27, v87 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v28, v88 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v29, v89 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v30, v90 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v31, v91 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v76, v76, v16
  v_add_f32 v77, v77, v17
  v_add_f32 v78, v78, v18
  v_add_f32 v79, v79, v19
  v_add_f32 v80, v80, v20
  v_add_f32 v81, v81, v21
  v_add_f32 v82, v82, v22
  v_add_f32 v83, v83, v23
  v_add_f32 v84, v84, v24
  v_add_f32 v85, v85, v25
  v_add_f32 v86, v86, v26
  v_add_f32 v87, v87, v27
  v_add_f32 v88, v88, v28
  v_add_f32 v89, v89, v29
  v_add_f32 v90, v90, v30
  v_add_f32 v91, v91, v31
  s_mov_b32 exec_lo, 1
  s_mov_b32 s26, 0xbfb8aa3b
  v_mov_b32 v2, 0
  s_lshl_b32 s17, s16, 2
  s_cmp_le_u32 s31, 0
  s_cbranch_scc1 .Ldone
  v_mul_f32 v96, s26, v76
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v32, v76, v96
  v_mul_f32 v32, v32, v84
  v_mul_f32 v96, s26, v80
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v33, v80, v96
  v_mul_f32 v33, v33, v88
  s_add_u32 s24, s56, s17
  s_addc_u32 s25, s57, 0
  global_store_dwordx2 v2, v[32:33], s[24:25]
  s_cmp_le_u32 s31, 1
  s_cbranch_scc1 .Ldone
  v_mul_f32 v96, s26, v77
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v32, v77, v96
  v_mul_f32 v32, v32, v85
  v_mul_f32 v96, s26, v81
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v33, v81, v96
  v_mul_f32 v33, v33, v89
  s_add_u32 s24, s58, s17
  s_addc_u32 s25, s59, 0
  global_store_dwordx2 v2, v[32:33], s[24:25]
  s_cmp_le_u32 s31, 2
  s_cbranch_scc1 .Ldone
  v_mul_f32 v96, s26, v78
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v32, v78, v96
  v_mul_f32 v32, v32, v86
  v_mul_f32 v96, s26, v82
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v33, v82, v96
  v_mul_f32 v33, v33, v90
  s_add_u32 s24, s60, s17
  s_addc_u32 s25, s61, 0
  global_store_dwordx2 v2, v[32:33], s[24:25]
  s_cmp_le_u32 s31, 3
  s_cbranch_scc1 .Ldone
  v_mul_f32 v96, s26, v79
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v32, v79, v96
  v_mul_f32 v32, v32, v87
  v_mul_f32 v96, s26, v83
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v33, v83, v96
  v_mul_f32 v33, v33, v91
  s_add_u32 s24, s62, s17
  s_addc_u32 s25, s63, 0
  global_store_dwordx2 v2, v[32:33], s[24:25]
.Ldone:
  s_endpgm
