; ============================================================================
; hello_kernel_sm50.inc - Minimal SM50 SASS smoke kernel
;   out[tid] = tid * 3 + add_const
;   c[0x0][0x140..0x147] = out_ptr (u64)
;   c[0x0][0x148..0x14b] = add_const (u32)
; ============================================================================

section .rodata
align 32
sass_hello_kernel:
    M_MOV_C0    R1, 0x20, 0x0007f6          ; MOV R1, c[0x0][0x20]
    M_MOV32I    R5, 3, 0x0007f0             ; MOV32I R5, 0x3
    M_S2R       R0, SR_TID_X, 0x00071f      ; S2R R0, SR_TID.X (wr=0)
    M_SHR_U32   R3, R0, 30, 0x000ff1        ; SHR.U32 R3, R0, 0x1e (wait=1)
    M_XMAD_C0   R5, R0, R5, 0x148, 0x0007f1 ; XMAD R5, R0, R5, c[0x0][0x148]
    M_ISCADD_CC_C0 R2, R0, 0x140, 2, 0x0007f5 ; ISCADD.CC R2, R0, c[0x0][0x140], 2
    M_XMAD_PSL_AH1 R0, R0, 3, R5, 0x0007f1  ; XMAD.PSL R0, R0.H1, 0x3, R5
    M_IADD_X_C0 R3, R3, 0x144, 0x0007f2     ; IADD.X R3, R3, c[0x0][0x144]
    M_STG_32    R2, 0, R0, 0x0007f5         ; STG.E [R2], R0
    M_NOP       0x0007ed
    M_EXIT      0x0007ff
    M_END_KERNEL
sass_hello_kernel_end:

%define SASS_HELLO_SIZE (sass_hello_kernel_end - sass_hello_kernel)
