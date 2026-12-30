%ifndef SASS_SM50_INC
%define SASS_SM50_INC
; ============================================================================
; sass_sm50.inc - NASM macros for NVIDIA Maxwell GM107 (SM50, Quadro K2200)
;                 64-bit SASS instructions in 32-byte bundles.
;
; Each 32-byte bundle = 1x64-bit sched control word + 3x64-bit instructions.
; Control word = s0 | (s1 << 21) | (s2 << 42), where each 21-bit sched is:
;   stall[3:0] | (noyield<<4) | (wr<<5) | (rd<<8) | (wait<<11) | (reuse<<17)
; ============================================================================

; --- Registers R0..R254, RZ ---
%assign M_I 0
%rep 255
%xdefine R%[M_I] M_I
%assign M_I M_I+1
%endrep
%define RZ 255

; --- Predicates and guards ---
%define P0 0
%define P1 1
%define P2 2
%define P3 3
%define P4 4
%define P5 5
%define P6 6
%define PT 7
%define PRED_P0  0
%define PRED_P1  1
%define PRED_P2  2
%define PRED_P3  3
%define PRED_P4  4
%define PRED_P5  5
%define PRED_P6  6
%define PRED_PT  7
%define PRED_NP0 8
%define PRED_NP1 9
%define PRED_NP2 10
%define PRED_NP3 11
%define PRED_NP4 12
%define PRED_NP5 13
%define PRED_NP6 14
%define PRED_NPT 15

; --- Special registers for S2R ---
%define SR_LANEID  0x00
%define SR_TID_X   0x21
%define SR_TID_Y   0x22
%define SR_TID_Z   0x23
%define SR_CTAID_X 0x25
%define SR_CTAID_Y 0x26
%define SR_CTAID_Z 0x27

; --- Schedule helper: default no-yield=1, wr=7, rd=7, wait=0, reuse=0 ---
%define M_SCHED(stall, wr, rd, wait) (((stall) & 15) | (1 << 4) | (((wr) & 7) << 5) | (((rd) & 7) << 8) | (((wait) & 63) << 11))
%define M_S_DEF   0x0007f1          ; stall=1, noyield=1, wr=7, rd=7
%define M_S_EXIT  0x0007ff          ; stall=15, noyield=1, wr=7, rd=7

; --- Field encoders ---
%define M_D(r)      ((r) & 255)
%define M_A(r)      (((r) & 255) << 8)
%define M_GUARD(p)  (((p) & 15) << 16)
%define M_B(r)      (((r) & 255) << 20)
%define M_C(r)      (((r) & 255) << 39)
%define M_P(p)      (((p) & 7) << 3)
%define M_Q(p)      ((p) & 7)
%define M_R(p)      (((p) & 15) << 39)
%define M_Z(p)      (((p) & 7) << 48)
%define M_C0(off)   ((((off) >> 2) & 0x3fff) << 20)
%define M_I20(v)    ((((v) & 0x7ffff) << 20) | ((((v) >> 19) & 1) << 56))
%define M_I16(v)    (((v) & 0xffff) << 20)
%define M_FIMM(v)   (((((v) >> 12) & 0x7ffff) << 20) | ((((v) >> 31) & 1) << 56))
%define M_OFF24(v)  (((v) & 0xffffff) << 20)
%define M_U32(v)    (((v) & 0xffffffff) << 20)
%define M_U5(v)     (((v) & 31) << 20)
%define M_SHAMT(v)  (((v) & 31) << 39)
%define M_SHFLW(v)  (((v) & 31) << 20)
%define M_SHFLM(v)  (((v) & 31) << 34)

%define M_NOP_WORD  0x50b0000000070f00

; --- Bundle state ---
%assign M_GRP  0
%assign M_SLOT 0
%assign M_S0   0
%assign M_S1   0
%assign M_S2   0

%macro M_EMIT 2
    %if M_SLOT == 0
        dq M_CTRL_%[M_GRP]
        %assign M_S0 (%2) & 0x1fffff
        dq (%1)
        %assign M_SLOT 1
    %elif M_SLOT == 1
        %assign M_S1 (%2) & 0x1fffff
        dq (%1)
        %assign M_SLOT 2
    %else
        %assign M_S2 (%2) & 0x1fffff
        dq (%1)
        M_CTRL_%[M_GRP] equ (M_S0 | (M_S1 << 21) | (M_S2 << 42))
        %assign M_GRP  M_GRP + 1
        %assign M_SLOT 0
    %endif
%endmacro

%macro M_ALIGN 1
    %if M_SLOT != 0
        %error "sm50: M_ALIGN inside an incomplete 32-byte bundle"
    %endif
    %assign _pad_rem ((%1) - (($ - $$) % (%1))) % (%1)
    %rep (_pad_rem / 32)
        M_NOP 0x0007e0
        M_NOP 0x0007e0
        M_NOP 0x0007e0
    %endrep
%endmacro

; End kernel with BRA to self (inside current or new bundle) and pad to 32 bytes.
%macro M_END_KERNEL 0
%%self_bra:
    M_BRA %%self_bra, M_S_EXIT
%rep 2
    %if M_SLOT != 0
        M_EMIT M_NOP_WORD, 0x0007e0
    %endif
%endrep
%endmacro

; --- Instruction macros (optional final arg = guard, default PRED_PT) ---
%macro M_NOP 1-2 PRED_PT
    M_EMIT (0x50b0000000000f00 | M_GUARD(%2)), (%1)
%endmacro

%macro M_EXIT 1-2 PRED_PT
    M_EMIT (0xe30000000000000f | M_GUARD(%2)), (%1)
%endmacro

%macro M_BRA 2-3 PRED_PT
    M_EMIT (0xe24000000000000f | M_GUARD(%3) | M_OFF24((%1) - ($ + 8))), (%2)
%endmacro

%macro M_S2R 3-4 PRED_PT
    M_EMIT (0xf0c8000000000000 | M_GUARD(%4) | M_B(%2) | M_D(%1)), (%3)
%endmacro

%macro M_MOV 3-4 PRED_PT
    M_EMIT (0x5c98078000000000 | M_GUARD(%4) | M_B(%2) | M_D(%1)), (%3)
%endmacro

%macro M_MOV_C0 3-4 PRED_PT
    M_EMIT (0x4c98078000000000 | M_GUARD(%4) | M_C0(%2) | M_D(%1)), (%3)
%endmacro

%macro M_MOV32I 3-4 PRED_PT
    M_EMIT (0x010000000000f000 | M_GUARD(%4) | M_U32(%2) | M_D(%1)), (%3)
%endmacro

; --- Integer ALU ---
%macro M_IADD 4-5 PRED_PT
    M_EMIT (0x5c10000000000000 | M_GUARD(%5) | M_B(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_IADD_X_C0 4-5 PRED_PT
    M_EMIT (0x4c10080000000000 | M_GUARD(%5) | M_C0(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_ISCADD_CC_C0 5-6 PRED_PT
    M_EMIT (0x4c18800000000000 | M_GUARD(%6) | M_SHAMT(%4) | M_C0(%3) | M_A(%2) | M_D(%1)), (%5)
%endmacro

%macro M_SHL 4-5 PRED_PT
    M_EMIT (0x3848000000000000 | M_GUARD(%5) | M_U5(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_SHR_U32 4-5 PRED_PT
    M_EMIT (0x3828000000000000 | M_GUARD(%5) | M_U5(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

; --- XMAD ---
%macro M_XMAD_C0 5-6 PRED_PT
    M_EMIT (0x5100000000000000 | M_GUARD(%6) | M_C(%3) | M_C0(%4) | M_A(%2) | M_D(%1)), (%5)
%endmacro

%macro M_XMAD_PSL_AH1 5-6 PRED_PT
    M_EMIT (0x3620001000000000 | M_GUARD(%6) | M_C(%4) | M_I16(%3) | M_A(%2) | M_D(%1)), (%5)
%endmacro

; --- Predicates ---
%macro M_ISETP_GE_U32_AND_C0 6-7 PRED_PT
    M_EMIT (0x4b6c000000000000 | M_GUARD(%7) | M_R(%5) | M_C0(%4) | M_A(%3) | M_P(%1) | M_Q(%2)), (%6)
%endmacro

%macro M_ISETP_EQ_AND 6-7 PRED_PT
    M_EMIT (0x5b65000000000000 | M_GUARD(%7) | M_R(%5) | M_B(%4) | M_A(%3) | M_P(%1) | M_Q(%2)), (%6)
%endmacro

; --- Memory & Warp Shuffle ---
%macro M_LDG_32 4-5 PRED_PT
    M_EMIT (0xeed4200000000000 | M_GUARD(%5) | M_OFF24(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_LDG_128 4-5 PRED_PT
    M_EMIT (0xeed6200000000000 | M_GUARD(%5) | M_OFF24(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_STG_32 4-5 PRED_PT
    M_EMIT (0xeedc200000000000 | M_GUARD(%5) | M_OFF24(%2) | M_A(%1) | M_D(%3)), (%4)
%endmacro

%macro M_STG_128 4-5 PRED_PT
    M_EMIT (0xeede200000000000 | M_GUARD(%5) | M_OFF24(%2) | M_A(%1) | M_D(%3)), (%4)
%endmacro

%endif
