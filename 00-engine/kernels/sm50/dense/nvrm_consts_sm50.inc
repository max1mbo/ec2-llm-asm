; ============================================================================
; nvrm_consts_sm50.inc - Maxwell GM107 (SM50) NVRM & QMD v01_07 constants
; Reuses base NVRM constants from ../../sm86/dense/nvrm_consts.inc
; ============================================================================

%include "nvrm_consts.inc"

; --- Maxwell Class IDs (GM107 / SM50) ---
%define MAXWELL_CHANNEL_GPFIFO_A    0x0000b06f
%define KEPLER_CHANNEL_GPFIFO_A     0x0000a06f
%define MAXWELL_COMPUTE_A           0x0000b0c0

; --- Maxwell Compute Methods (0xB0C0) ---
%define NVB0C0_SEND_SIGNALING_PCAS_B        0x02bc
%define NVB0C0_SET_PROGRAM_REGION_A         0x1608

; --- QMD v01_07 (NVB0C0_QMDV01_07, 256 bytes = 64 dwords) ---
%define QMD1_VER_BYTE                       0x17    ; QMD_MAJOR_VERSION=1, QMD_VERSION=7
