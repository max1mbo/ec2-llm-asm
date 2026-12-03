%ifndef AMX_INC
%define AMX_INC

%ifndef AMX
%define AMX 1
%endif
%ifndef VNNI
%define VNNI 1
%endif
%ifndef FAST_Q8
%define FAST_Q8 1
%endif
%ifndef AVX1
%define AVX1 0
%endif
%ifndef SSE2
%define SSE2 0
%endif
%assign HAVE_AMX 0
%ifndef QWEN35
%if AMX && VNNI && FAST_Q8 && !AVX1 && !SSE2
%assign HAVE_AMX 1
%endif
%endif

%define AMX_MIN_N 16
%define AMX_TILE_XCR0 ((1 << 17) | (1 << 18))

; Round a batched matmul chunk in rax up to the AMX kernel's row group.
; Other jobs skip the matmul chunk cap entirely.
%macro AMX_ALIGN_CHUNK 0
%if HAVE_AMX
    cmp     dword [rel g_amx], 0
    je      %%done
    cmp     qword [rel q8b_n], AMX_MIN_N
    jb      %%done
    test    qword [rel tp_K], 127
    jnz     %%done
    add     rax, 31
    and     rax, -32
%%done:
%endif
%endmacro

%endif
