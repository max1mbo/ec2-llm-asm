// doc: VRAM Q8_K quantizer for K=512 MoE intermediate vectors (WG=64, 1 WG per token-expert pair).
// doc: kernarg (32 B): +0 h (f32[ng][512]), +8 hq (i8[ng][512]), +16 hd (f32[ng][2]), +24 hbs (f32[ng][16]).
// kd: name=q8k_512_quant karg=32 lds=0 vgprs=32 rsrc2=RSRC2_KARG_TGIDX
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s16, v1
  v_and_b32 v1, 31, v0
  v_lshlrev_b32 v2, 5, v1
  v_lshlrev_b32 v3, 3, v1
  v_lshrrev_b32 v4, 2, v1
  v_lshlrev_b32 v4, 2, v4
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s17, s2, 11
  s_lshl_b32 s18, s16, 10
  s_add_u32 s17, s17, s18
  s_add_u32 s4, s4, s17
  s_addc_u32 s5, s5, 0
  s_lshl_b32 s17, s2, 9
  s_lshl_b32 s18, s16, 8
  s_add_u32 s17, s17, s18
  s_add_u32 s6, s6, s17
  s_addc_u32 s7, s7, 0
  s_lshl_b32 s17, s2, 3
  s_lshl_b32 s18, s16, 2
  s_add_u32 s17, s17, s18
  s_add_u32 s8, s8, s17
  s_addc_u32 s9, s9, 0
  s_lshl_b32 s17, s2, 6
  s_lshl_b32 s18, s16, 5
  s_add_u32 s17, s17, s18
  s_add_u32 s10, s10, s17
  s_addc_u32 s11, s11, 0
  global_load_dwordx4 v[8:11], v2, s[4:5]
  global_load_dwordx4 v[12:15], v2, s[4:5] offset:16
  s_mov_b32 s20, 0x7fffffff
  s_mov_b32 s21, 0x0d800000
  s_mov_b32 s22, 0x42fe0000
  s_mov_b32 s23, 0x3c010204
  s_waitcnt vmcnt(0)
  v_and_b32 v16, s20, v8
  v_and_b32 v17, s20, v9
  v_max_f32 v16, v16, v17
  v_and_b32 v17, s20, v10
  v_max_f32 v16, v16, v17
  v_and_b32 v17, s20, v11
  v_max_f32 v16, v16, v17
  v_and_b32 v17, s20, v12
  v_max_f32 v16, v16, v17
  v_and_b32 v17, s20, v13
  v_max_f32 v16, v16, v17
  v_and_b32 v17, s20, v14
  v_max_f32 v16, v16, v17
  v_and_b32 v17, s20, v15
  v_max_f32 v16, v16, v17
  ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v16, v16, v17
  ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v16, v16, v17
  ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v16, v16, v17
  ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v16, v16, v17
  ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v16, v16, v17
  v_max_f32 v16, v16, s21
  v_mul_f32 v18, v16, s23
  v_rcp_f32 v19, v16
  v_mul_f32 v19, v19, s22
  v_mov_b32 v20, 0
  s_mov_b32 s24, 0xc2fe0000
  v_mul_f32 v8, v8, v19
  v_max_f32 v8, v8, s24
  v_min_f32 v8, v8, s22
  v_rndne_f32 v8, v8
  v_cvt_i32_f32 v8, v8
  v_add_nc_u32 v20, v20, v8
  v_mul_f32 v9, v9, v19
  v_max_f32 v9, v9, s24
  v_min_f32 v9, v9, s22
  v_rndne_f32 v9, v9
  v_cvt_i32_f32 v9, v9
  v_add_nc_u32 v20, v20, v9
  v_mul_f32 v10, v10, v19
  v_max_f32 v10, v10, s24
  v_min_f32 v10, v10, s22
  v_rndne_f32 v10, v10
  v_cvt_i32_f32 v10, v10
  v_add_nc_u32 v20, v20, v10
  v_mul_f32 v11, v11, v19
  v_max_f32 v11, v11, s24
  v_min_f32 v11, v11, s22
  v_rndne_f32 v11, v11
  v_cvt_i32_f32 v11, v11
  v_add_nc_u32 v20, v20, v11
  v_mul_f32 v12, v12, v19
  v_max_f32 v12, v12, s24
  v_min_f32 v12, v12, s22
  v_rndne_f32 v12, v12
  v_cvt_i32_f32 v12, v12
  v_add_nc_u32 v20, v20, v12
  v_mul_f32 v13, v13, v19
  v_max_f32 v13, v13, s24
  v_min_f32 v13, v13, s22
  v_rndne_f32 v13, v13
  v_cvt_i32_f32 v13, v13
  v_add_nc_u32 v20, v20, v13
  v_mul_f32 v14, v14, v19
  v_max_f32 v14, v14, s24
  v_min_f32 v14, v14, s22
  v_rndne_f32 v14, v14
  v_cvt_i32_f32 v14, v14
  v_add_nc_u32 v20, v20, v14
  v_mul_f32 v15, v15, v19
  v_max_f32 v15, v15, s24
  v_min_f32 v15, v15, s22
  v_rndne_f32 v15, v15
  v_cvt_i32_f32 v15, v15
  v_add_nc_u32 v20, v20, v15
  s_mov_b32 s25, 0xff
  v_and_b32 v22, s25, v8
  v_and_b32 v17, s25, v9
  v_lshlrev_b32 v17, 8, v17
  v_or_b32 v22, v22, v17
  v_and_b32 v17, s25, v10
  v_lshlrev_b32 v17, 16, v17
  v_or_b32 v22, v22, v17
  v_and_b32 v17, s25, v11
  v_lshlrev_b32 v17, 24, v17
  v_or_b32 v22, v22, v17
  v_and_b32 v23, s25, v12
  v_and_b32 v17, s25, v13
  v_lshlrev_b32 v17, 8, v17
  v_or_b32 v23, v23, v17
  v_and_b32 v17, s25, v14
  v_lshlrev_b32 v17, 16, v17
  v_or_b32 v23, v23, v17
  v_and_b32 v17, s25, v15
  v_lshlrev_b32 v17, 24, v17
  v_or_b32 v23, v23, v17
  global_store_dwordx2 v3, v[22:23], s[6:7]
  ds_swizzle_b32 v17, v20 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v20, v20, v17
  ds_swizzle_b32 v17, v20 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v20, v20, v17
  v_cvt_f32_i32 v20, v20
  v_mul_f32 v20, v20, v18
  s_mov_b32 exec_lo, 0x11111111
  global_store_dword v4, v20, s[10:11]
  s_mov_b32 exec_lo, 1
  v_mov_b32 v2, 0
  global_store_dword v2, v18, s[8:9]
  s_endpgm
