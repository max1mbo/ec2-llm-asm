// doc: RDNA2 DP4A (v_dot4_i32_i8) Q4_K MoE down projection (NT=4, 112 VGPRs).
// doc: Fixed shape K=512, N=2048, Q8_K quantized hidden activations (hq, hd, hbs), ntok in 1..4.
// doc: kernarg (48 B): +0 W_dn, +8 hq, +16 hd, +24 hbs, +32 y (f32[ntok][2048]), +40 ntok.
// kd: name=gemv_q4k_512_q8_mt karg=48 lds=0 vgprs=112 rsrc2=RSRC2_KARG_TGIDX
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx4 s[12:15], s[0:1], 0x20
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s16, v1
  v_and_b32 v1, 15, v0
  v_bfe_u32 v7, v0, 4, 1
  s_lshl_b32 s17, s2, 6
  s_lshl_b32 s16, s16, 3
  s_add_u32 s16, s17, s16
  v_lshlrev_b32 v2, 5, v1
  v_lshrrev_b32 v8, 3, v1
  v_lshlrev_b32 v8, 2, v8
  v_lshlrev_b32 v9, 2, v1
  v_lshlrev_b32 v3, 4, v1
  v_lshlrev_b32 v6, 10, v7
  v_add_nc_u32 v3, v3, v6
  v_lshlrev_b32 v4, 1, v1
  v_lshlrev_b32 v6, 7, v7
  v_add_nc_u32 v4, v4, v6
  v_lshrrev_b32 v5, 3, v1
  v_lshlrev_b32 v5, 2, v5
  v_lshlrev_b32 v6, 5, v7
  v_add_nc_u32 v5, v5, v6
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
  v_mov_b32 v92, 0
  v_mov_b32 v93, 0
  v_mov_b32 v94, 0
  v_mov_b32 v95, 0
  s_mov_b32 s27, 0x0f0f0f0f
  s_waitcnt lgkmcnt(0)
  s_sub_u32 s19, s14, 1
  s_min_u32 s17, s19, 0
  s_lshl_b32 s18, s17, 9
  s_add_u32 s32, s6, s18
  s_addc_u32 s33, s7, 0
  s_lshl_b32 s18, s17, 3
  s_add_u32 s40, s8, s18
  s_addc_u32 s41, s9, 0
  s_lshl_b32 s18, s17, 6
  s_add_u32 s48, s10, s18
  s_addc_u32 s49, s11, 0
  s_movk_i32 s18, 0
  s_add_u32 s56, s12, s18
  s_addc_u32 s57, s13, 0
  s_min_u32 s17, s19, 1
  s_lshl_b32 s18, s17, 9
  s_add_u32 s34, s6, s18
  s_addc_u32 s35, s7, 0
  s_lshl_b32 s18, s17, 3
  s_add_u32 s42, s8, s18
  s_addc_u32 s43, s9, 0
  s_lshl_b32 s18, s17, 6
  s_add_u32 s50, s10, s18
  s_addc_u32 s51, s11, 0
  s_movk_i32 s18, 8192
  s_add_u32 s58, s12, s18
  s_addc_u32 s59, s13, 0
  s_min_u32 s17, s19, 2
  s_lshl_b32 s18, s17, 9
  s_add_u32 s36, s6, s18
  s_addc_u32 s37, s7, 0
  s_lshl_b32 s18, s17, 3
  s_add_u32 s44, s8, s18
  s_addc_u32 s45, s9, 0
  s_lshl_b32 s18, s17, 6
  s_add_u32 s52, s10, s18
  s_addc_u32 s53, s11, 0
  s_movk_i32 s18, 16384
  s_add_u32 s60, s12, s18
  s_addc_u32 s61, s13, 0
  s_min_u32 s17, s19, 3
  s_lshl_b32 s18, s17, 9
  s_add_u32 s38, s6, s18
  s_addc_u32 s39, s7, 0
  s_lshl_b32 s18, s17, 3
  s_add_u32 s46, s8, s18
  s_addc_u32 s47, s9, 0
  s_lshl_b32 s18, s17, 6
  s_add_u32 s54, s10, s18
  s_addc_u32 s55, s11, 0
  s_movk_i32 s18, 24576
  s_add_u32 s62, s12, s18
  s_addc_u32 s63, s13, 0
  s_add_u32 s20, s4, 0x80000
  s_addc_u32 s21, s5, 0
  s_add_u32 s22, s20, 0x10000
  s_addc_u32 s23, s21, 0
  s_lshl_b32 s17, s16, 8
  s_add_u32 s64, s4, s17
  s_addc_u32 s65, s5, 0
  s_add_u32 s66, s64, 256
  s_addc_u32 s67, s65, 0
  s_add_u32 s68, s66, 256
  s_addc_u32 s69, s67, 0
  s_add_u32 s70, s68, 256
  s_addc_u32 s71, s69, 0
  s_lshl_b32 s17, s16, 5
  s_add_u32 s72, s20, s17
  s_addc_u32 s73, s21, 0
  s_add_u32 s74, s72, 32
  s_addc_u32 s75, s73, 0
  s_add_u32 s76, s74, 32
  s_addc_u32 s77, s75, 0
  s_add_u32 s78, s76, 32
  s_addc_u32 s79, s77, 0
  s_lshl_b32 s17, s16, 3
  s_add_u32 s80, s22, s17
  s_addc_u32 s81, s23, 0
  s_add_u32 s82, s80, 8
  s_addc_u32 s83, s81, 0
  s_add_u32 s84, s82, 8
  s_addc_u32 s85, s83, 0
  s_add_u32 s86, s84, 8
  s_addc_u32 s87, s85, 0
  global_load_dwordx4 v[16:19], v2, s[32:33]
  global_load_dwordx4 v[20:23], v2, s[32:33] offset:16
  global_load_dword v48, v8, s[40:41]
  global_load_dword v52, v9, s[48:49]
  global_load_dwordx4 v[24:27], v2, s[34:35]
  global_load_dwordx4 v[28:31], v2, s[34:35] offset:16
  global_load_dword v49, v8, s[42:43]
  global_load_dword v53, v9, s[50:51]
  global_load_dwordx4 v[32:35], v2, s[36:37]
  global_load_dwordx4 v[36:39], v2, s[36:37] offset:16
  global_load_dword v50, v8, s[44:45]
  global_load_dword v54, v9, s[52:53]
  global_load_dwordx4 v[40:43], v2, s[38:39]
  global_load_dwordx4 v[44:47], v2, s[38:39] offset:16
  global_load_dword v51, v8, s[46:47]
  global_load_dword v55, v9, s[54:55]
  global_load_dwordx4 v[56:59], v3, s[64:65]
  global_load_ushort v60, v4, s[72:73]
  global_load_dword v61, v5, s[80:81]
  global_load_dwordx4 v[62:65], v3, s[66:67]
  global_load_ushort v66, v4, s[74:75]
  global_load_dword v67, v5, s[82:83]
  global_load_dwordx4 v[68:71], v3, s[68:69]
  global_load_ushort v72, v4, s[76:77]
  global_load_dword v73, v5, s[84:85]
  global_load_dwordx4 v[74:77], v3, s[70:71]
  global_load_ushort v78, v4, s[78:79]
  global_load_dword v79, v5, s[86:87]
  s_waitcnt vmcnt(0)
  v_mov_b32 v96, 0
  v_mov_b32 v97, 0
  v_mov_b32 v98, 0
  v_mov_b32 v99, 0
  v_and_b32 v101, s27, v56
  v_dot4_i32_i8 v96, v101, v16, v96
  v_dot4_i32_i8 v97, v101, v24, v97
  v_dot4_i32_i8 v98, v101, v32, v98
  v_dot4_i32_i8 v99, v101, v40, v99
  v_lshrrev_b32 v101, 4, v56
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v20, v96
  v_dot4_i32_i8 v97, v101, v28, v97
  v_dot4_i32_i8 v98, v101, v36, v98
  v_dot4_i32_i8 v99, v101, v44, v99
  v_and_b32 v101, s27, v57
  v_dot4_i32_i8 v96, v101, v17, v96
  v_dot4_i32_i8 v97, v101, v25, v97
  v_dot4_i32_i8 v98, v101, v33, v98
  v_dot4_i32_i8 v99, v101, v41, v99
  v_lshrrev_b32 v101, 4, v57
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v21, v96
  v_dot4_i32_i8 v97, v101, v29, v97
  v_dot4_i32_i8 v98, v101, v37, v98
  v_dot4_i32_i8 v99, v101, v45, v99
  v_and_b32 v101, s27, v58
  v_dot4_i32_i8 v96, v101, v18, v96
  v_dot4_i32_i8 v97, v101, v26, v97
  v_dot4_i32_i8 v98, v101, v34, v98
  v_dot4_i32_i8 v99, v101, v42, v99
  v_lshrrev_b32 v101, 4, v58
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v22, v96
  v_dot4_i32_i8 v97, v101, v30, v97
  v_dot4_i32_i8 v98, v101, v38, v98
  v_dot4_i32_i8 v99, v101, v46, v99
  v_and_b32 v101, s27, v59
  v_dot4_i32_i8 v96, v101, v19, v96
  v_dot4_i32_i8 v97, v101, v27, v97
  v_dot4_i32_i8 v98, v101, v35, v98
  v_dot4_i32_i8 v99, v101, v43, v99
  v_lshrrev_b32 v101, 4, v59
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v23, v96
  v_dot4_i32_i8 v97, v101, v31, v97
  v_dot4_i32_i8 v98, v101, v39, v98
  v_dot4_i32_i8 v99, v101, v47, v99
  v_cvt_f32_f16 v102, v61
  v_cvt_f32_ubyte0 v100, v60
  v_mul_f32 v102, v102, v100
  v_lshrrev_b32 v103, 16, v61
  v_cvt_f32_f16 v103, v103
  v_cvt_f32_ubyte1 v100, v60
  v_mul_f32 v103, v103, v100
  v_cvt_f32_i32 v100, v96
  v_mul_f32 v100, v100, v48
  v_fmac_f32 v80, v102, v100
  v_mul_f32 v100, v103, v52
  v_sub_f32 v80, v80, v100
  v_cvt_f32_i32 v100, v97
  v_mul_f32 v100, v100, v49
  v_fmac_f32 v81, v102, v100
  v_mul_f32 v100, v103, v53
  v_sub_f32 v81, v81, v100
  v_cvt_f32_i32 v100, v98
  v_mul_f32 v100, v100, v50
  v_fmac_f32 v82, v102, v100
  v_mul_f32 v100, v103, v54
  v_sub_f32 v82, v82, v100
  v_cvt_f32_i32 v100, v99
  v_mul_f32 v100, v100, v51
  v_fmac_f32 v83, v102, v100
  v_mul_f32 v100, v103, v55
  v_sub_f32 v83, v83, v100
  v_mov_b32 v96, 0
  v_mov_b32 v97, 0
  v_mov_b32 v98, 0
  v_mov_b32 v99, 0
  v_and_b32 v101, s27, v62
  v_dot4_i32_i8 v96, v101, v16, v96
  v_dot4_i32_i8 v97, v101, v24, v97
  v_dot4_i32_i8 v98, v101, v32, v98
  v_dot4_i32_i8 v99, v101, v40, v99
  v_lshrrev_b32 v101, 4, v62
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v20, v96
  v_dot4_i32_i8 v97, v101, v28, v97
  v_dot4_i32_i8 v98, v101, v36, v98
  v_dot4_i32_i8 v99, v101, v44, v99
  v_and_b32 v101, s27, v63
  v_dot4_i32_i8 v96, v101, v17, v96
  v_dot4_i32_i8 v97, v101, v25, v97
  v_dot4_i32_i8 v98, v101, v33, v98
  v_dot4_i32_i8 v99, v101, v41, v99
  v_lshrrev_b32 v101, 4, v63
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v21, v96
  v_dot4_i32_i8 v97, v101, v29, v97
  v_dot4_i32_i8 v98, v101, v37, v98
  v_dot4_i32_i8 v99, v101, v45, v99
  v_and_b32 v101, s27, v64
  v_dot4_i32_i8 v96, v101, v18, v96
  v_dot4_i32_i8 v97, v101, v26, v97
  v_dot4_i32_i8 v98, v101, v34, v98
  v_dot4_i32_i8 v99, v101, v42, v99
  v_lshrrev_b32 v101, 4, v64
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v22, v96
  v_dot4_i32_i8 v97, v101, v30, v97
  v_dot4_i32_i8 v98, v101, v38, v98
  v_dot4_i32_i8 v99, v101, v46, v99
  v_and_b32 v101, s27, v65
  v_dot4_i32_i8 v96, v101, v19, v96
  v_dot4_i32_i8 v97, v101, v27, v97
  v_dot4_i32_i8 v98, v101, v35, v98
  v_dot4_i32_i8 v99, v101, v43, v99
  v_lshrrev_b32 v101, 4, v65
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v23, v96
  v_dot4_i32_i8 v97, v101, v31, v97
  v_dot4_i32_i8 v98, v101, v39, v98
  v_dot4_i32_i8 v99, v101, v47, v99
  v_cvt_f32_f16 v102, v67
  v_cvt_f32_ubyte0 v100, v66
  v_mul_f32 v102, v102, v100
  v_lshrrev_b32 v103, 16, v67
  v_cvt_f32_f16 v103, v103
  v_cvt_f32_ubyte1 v100, v66
  v_mul_f32 v103, v103, v100
  v_cvt_f32_i32 v100, v96
  v_mul_f32 v100, v100, v48
  v_fmac_f32 v84, v102, v100
  v_mul_f32 v100, v103, v52
  v_sub_f32 v84, v84, v100
  v_cvt_f32_i32 v100, v97
  v_mul_f32 v100, v100, v49
  v_fmac_f32 v85, v102, v100
  v_mul_f32 v100, v103, v53
  v_sub_f32 v85, v85, v100
  v_cvt_f32_i32 v100, v98
  v_mul_f32 v100, v100, v50
  v_fmac_f32 v86, v102, v100
  v_mul_f32 v100, v103, v54
  v_sub_f32 v86, v86, v100
  v_cvt_f32_i32 v100, v99
  v_mul_f32 v100, v100, v51
  v_fmac_f32 v87, v102, v100
  v_mul_f32 v100, v103, v55
  v_sub_f32 v87, v87, v100
  v_mov_b32 v96, 0
  v_mov_b32 v97, 0
  v_mov_b32 v98, 0
  v_mov_b32 v99, 0
  v_and_b32 v101, s27, v68
  v_dot4_i32_i8 v96, v101, v16, v96
  v_dot4_i32_i8 v97, v101, v24, v97
  v_dot4_i32_i8 v98, v101, v32, v98
  v_dot4_i32_i8 v99, v101, v40, v99
  v_lshrrev_b32 v101, 4, v68
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v20, v96
  v_dot4_i32_i8 v97, v101, v28, v97
  v_dot4_i32_i8 v98, v101, v36, v98
  v_dot4_i32_i8 v99, v101, v44, v99
  v_and_b32 v101, s27, v69
  v_dot4_i32_i8 v96, v101, v17, v96
  v_dot4_i32_i8 v97, v101, v25, v97
  v_dot4_i32_i8 v98, v101, v33, v98
  v_dot4_i32_i8 v99, v101, v41, v99
  v_lshrrev_b32 v101, 4, v69
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v21, v96
  v_dot4_i32_i8 v97, v101, v29, v97
  v_dot4_i32_i8 v98, v101, v37, v98
  v_dot4_i32_i8 v99, v101, v45, v99
  v_and_b32 v101, s27, v70
  v_dot4_i32_i8 v96, v101, v18, v96
  v_dot4_i32_i8 v97, v101, v26, v97
  v_dot4_i32_i8 v98, v101, v34, v98
  v_dot4_i32_i8 v99, v101, v42, v99
  v_lshrrev_b32 v101, 4, v70
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v22, v96
  v_dot4_i32_i8 v97, v101, v30, v97
  v_dot4_i32_i8 v98, v101, v38, v98
  v_dot4_i32_i8 v99, v101, v46, v99
  v_and_b32 v101, s27, v71
  v_dot4_i32_i8 v96, v101, v19, v96
  v_dot4_i32_i8 v97, v101, v27, v97
  v_dot4_i32_i8 v98, v101, v35, v98
  v_dot4_i32_i8 v99, v101, v43, v99
  v_lshrrev_b32 v101, 4, v71
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v23, v96
  v_dot4_i32_i8 v97, v101, v31, v97
  v_dot4_i32_i8 v98, v101, v39, v98
  v_dot4_i32_i8 v99, v101, v47, v99
  v_cvt_f32_f16 v102, v73
  v_cvt_f32_ubyte0 v100, v72
  v_mul_f32 v102, v102, v100
  v_lshrrev_b32 v103, 16, v73
  v_cvt_f32_f16 v103, v103
  v_cvt_f32_ubyte1 v100, v72
  v_mul_f32 v103, v103, v100
  v_cvt_f32_i32 v100, v96
  v_mul_f32 v100, v100, v48
  v_fmac_f32 v88, v102, v100
  v_mul_f32 v100, v103, v52
  v_sub_f32 v88, v88, v100
  v_cvt_f32_i32 v100, v97
  v_mul_f32 v100, v100, v49
  v_fmac_f32 v89, v102, v100
  v_mul_f32 v100, v103, v53
  v_sub_f32 v89, v89, v100
  v_cvt_f32_i32 v100, v98
  v_mul_f32 v100, v100, v50
  v_fmac_f32 v90, v102, v100
  v_mul_f32 v100, v103, v54
  v_sub_f32 v90, v90, v100
  v_cvt_f32_i32 v100, v99
  v_mul_f32 v100, v100, v51
  v_fmac_f32 v91, v102, v100
  v_mul_f32 v100, v103, v55
  v_sub_f32 v91, v91, v100
  v_mov_b32 v96, 0
  v_mov_b32 v97, 0
  v_mov_b32 v98, 0
  v_mov_b32 v99, 0
  v_and_b32 v101, s27, v74
  v_dot4_i32_i8 v96, v101, v16, v96
  v_dot4_i32_i8 v97, v101, v24, v97
  v_dot4_i32_i8 v98, v101, v32, v98
  v_dot4_i32_i8 v99, v101, v40, v99
  v_lshrrev_b32 v101, 4, v74
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v20, v96
  v_dot4_i32_i8 v97, v101, v28, v97
  v_dot4_i32_i8 v98, v101, v36, v98
  v_dot4_i32_i8 v99, v101, v44, v99
  v_and_b32 v101, s27, v75
  v_dot4_i32_i8 v96, v101, v17, v96
  v_dot4_i32_i8 v97, v101, v25, v97
  v_dot4_i32_i8 v98, v101, v33, v98
  v_dot4_i32_i8 v99, v101, v41, v99
  v_lshrrev_b32 v101, 4, v75
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v21, v96
  v_dot4_i32_i8 v97, v101, v29, v97
  v_dot4_i32_i8 v98, v101, v37, v98
  v_dot4_i32_i8 v99, v101, v45, v99
  v_and_b32 v101, s27, v76
  v_dot4_i32_i8 v96, v101, v18, v96
  v_dot4_i32_i8 v97, v101, v26, v97
  v_dot4_i32_i8 v98, v101, v34, v98
  v_dot4_i32_i8 v99, v101, v42, v99
  v_lshrrev_b32 v101, 4, v76
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v22, v96
  v_dot4_i32_i8 v97, v101, v30, v97
  v_dot4_i32_i8 v98, v101, v38, v98
  v_dot4_i32_i8 v99, v101, v46, v99
  v_and_b32 v101, s27, v77
  v_dot4_i32_i8 v96, v101, v19, v96
  v_dot4_i32_i8 v97, v101, v27, v97
  v_dot4_i32_i8 v98, v101, v35, v98
  v_dot4_i32_i8 v99, v101, v43, v99
  v_lshrrev_b32 v101, 4, v77
  v_and_b32 v101, s27, v101
  v_dot4_i32_i8 v96, v101, v23, v96
  v_dot4_i32_i8 v97, v101, v31, v97
  v_dot4_i32_i8 v98, v101, v39, v98
  v_dot4_i32_i8 v99, v101, v47, v99
  v_cvt_f32_f16 v102, v79
  v_cvt_f32_ubyte0 v100, v78
  v_mul_f32 v102, v102, v100
  v_lshrrev_b32 v103, 16, v79
  v_cvt_f32_f16 v103, v103
  v_cvt_f32_ubyte1 v100, v78
  v_mul_f32 v103, v103, v100
  v_cvt_f32_i32 v100, v96
  v_mul_f32 v100, v100, v48
  v_fmac_f32 v92, v102, v100
  v_mul_f32 v100, v103, v52
  v_sub_f32 v92, v92, v100
  v_cvt_f32_i32 v100, v97
  v_mul_f32 v100, v100, v49
  v_fmac_f32 v93, v102, v100
  v_mul_f32 v100, v103, v53
  v_sub_f32 v93, v93, v100
  v_cvt_f32_i32 v100, v98
  v_mul_f32 v100, v100, v50
  v_fmac_f32 v94, v102, v100
  v_mul_f32 v100, v103, v54
  v_sub_f32 v94, v94, v100
  v_cvt_f32_i32 v100, v99
  v_mul_f32 v100, v100, v51
  v_fmac_f32 v95, v102, v100
  v_mul_f32 v100, v103, v55
  v_sub_f32 v95, v95, v100
  ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v80, v80, v16
  v_add_f32 v81, v81, v17
  v_add_f32 v82, v82, v18
  v_add_f32 v83, v83, v19
  v_add_f32 v84, v84, v20
  v_add_f32 v85, v85, v21
  v_add_f32 v86, v86, v22
  v_add_f32 v87, v87, v23
  v_add_f32 v88, v88, v24
  v_add_f32 v89, v89, v25
  v_add_f32 v90, v90, v26
  v_add_f32 v91, v91, v27
  v_add_f32 v92, v92, v28
  v_add_f32 v93, v93, v29
  v_add_f32 v94, v94, v30
  v_add_f32 v95, v95, v31
  ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v80, v80, v16
  v_add_f32 v81, v81, v17
  v_add_f32 v82, v82, v18
  v_add_f32 v83, v83, v19
  v_add_f32 v84, v84, v20
  v_add_f32 v85, v85, v21
  v_add_f32 v86, v86, v22
  v_add_f32 v87, v87, v23
  v_add_f32 v88, v88, v24
  v_add_f32 v89, v89, v25
  v_add_f32 v90, v90, v26
  v_add_f32 v91, v91, v27
  v_add_f32 v92, v92, v28
  v_add_f32 v93, v93, v29
  v_add_f32 v94, v94, v30
  v_add_f32 v95, v95, v31
  ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v80, v80, v16
  v_add_f32 v81, v81, v17
  v_add_f32 v82, v82, v18
  v_add_f32 v83, v83, v19
  v_add_f32 v84, v84, v20
  v_add_f32 v85, v85, v21
  v_add_f32 v86, v86, v22
  v_add_f32 v87, v87, v23
  v_add_f32 v88, v88, v24
  v_add_f32 v89, v89, v25
  v_add_f32 v90, v90, v26
  v_add_f32 v91, v91, v27
  v_add_f32 v92, v92, v28
  v_add_f32 v93, v93, v29
  v_add_f32 v94, v94, v30
  v_add_f32 v95, v95, v31
  ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v80, v80, v16
  v_add_f32 v81, v81, v17
  v_add_f32 v82, v82, v18
  v_add_f32 v83, v83, v19
  v_add_f32 v84, v84, v20
  v_add_f32 v85, v85, v21
  v_add_f32 v86, v86, v22
  v_add_f32 v87, v87, v23
  v_add_f32 v88, v88, v24
  v_add_f32 v89, v89, v25
  v_add_f32 v90, v90, v26
  v_add_f32 v91, v91, v27
  v_add_f32 v92, v92, v28
  v_add_f32 v93, v93, v29
  v_add_f32 v94, v94, v30
  v_add_f32 v95, v95, v31
  s_mov_b32 exec_lo, 0x10001
  v_lshlrev_b32 v2, 4, v7
  s_lshl_b32 s17, s16, 2
  s_cmp_le_u32 s14, 0
  s_cbranch_scc1 .Ldone
  v_mov_b32 v32, v80
  v_mov_b32 v33, v84
  v_mov_b32 v34, v88
  v_mov_b32 v35, v92
  s_add_u32 s24, s56, s17
  s_addc_u32 s25, s57, 0
  global_store_dwordx4 v2, v[32:35], s[24:25]
  s_cmp_le_u32 s14, 1
  s_cbranch_scc1 .Ldone
  v_mov_b32 v32, v81
  v_mov_b32 v33, v85
  v_mov_b32 v34, v89
  v_mov_b32 v35, v93
  s_add_u32 s24, s58, s17
  s_addc_u32 s25, s59, 0
  global_store_dwordx4 v2, v[32:35], s[24:25]
  s_cmp_le_u32 s14, 2
  s_cbranch_scc1 .Ldone
  v_mov_b32 v32, v82
  v_mov_b32 v33, v86
  v_mov_b32 v34, v90
  v_mov_b32 v35, v94
  s_add_u32 s24, s60, s17
  s_addc_u32 s25, s61, 0
  global_store_dwordx4 v2, v[32:35], s[24:25]
  s_cmp_le_u32 s14, 3
  s_cbranch_scc1 .Ldone
  v_mov_b32 v32, v83
  v_mov_b32 v33, v87
  v_mov_b32 v34, v91
  v_mov_b32 v35, v95
  s_add_u32 s24, s62, s17
  s_addc_u32 s25, s63, 0
  global_store_dwordx4 v2, v[32:35], s[24:25]
.Ldone:
  s_endpgm
