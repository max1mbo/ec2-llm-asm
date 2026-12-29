; ============================================================================
; os/sched.inc — KV slots and the batch scheduler (included by http.asm)
;
; slots=N (1..MAX_SLOTS, default 1) sequences run at once. A slot owns a KV
; block table (blocks from the shared pool), the token list of what its cache
; holds (kv_toks / kv_len: the prefix a new request can reuse), a prompt,
; and the per-request decode state. Activating a slot points g_ctx's block
; table (and http.asm's kv_toks / kv_len) at it, so prefill, kv_reserve and
; kv_trim work on it unchanged.
;
; LLMP requests (http_serve takes one while a slot is free) go to the free
; slot whose cache shares the longest prefix with the prompt, then
; sched_step, called from the serve loop, does per iteration:
;   1. one prefill chunk (<= SLICE tokens) of one prefilling slot (round
;      robin): long prompts are interleaved with the others' decoding;
;   2. one decode step of every decoding slot together - transformer_
;      decode_batch streams the weights once for all of them (one slot:
;      transformer_forward) - then per slot: sample, emit, check the end.
; HTTP requests run as before (http_generate: whole, in a free slot, the
; LLMP slots wait). Qwen3.5 (recurrent DeltaNet state) and builds without
; the batched kernels keep one slot.
; ============================================================================

%define MAX_SLOTS   16

%ifndef QWEN35
%if FAST_Q8 && SSE2 == 0
%define HAVE_DECODE_BATCH 1
%endif
%endif
%ifndef HAVE_DECODE_BATCH
%define HAVE_DECODE_BATCH 0
%endif

%if HAVE_DECODE_BATCH
extern transformer_decode_batch
%endif


; slot
%define S_STATE     0                   ; u32: 0 free, 1 prefill, 2 decode
%define S_REQ       8                   ; LLMP entry
%define S_TAB       16                  ; KV block table
%define S_NBLK      24                  ; blocks mapped (synced by slot_off)
%define S_KVTOK     32                  ; tokens whose K/V are in the cache
%define S_KVLEN     40                  ; ... how many (synced by slot_off)
%define S_TOKS      48                  ; prompt tokens
%define S_TOKN      56
%define S_PF        64                  ; prompt tokens prefilled
%define S_MAXNEW    72
%define S_GEN       80
%define S_NEXT      88                  ; last token: emitted, not yet forwarded
%define S_CACHED    96
%define S_TSTART    104
%define S_TPF       112                 ; prefill done
%define S_LRU       120                 ; last use (ties of the prefix match)
%define S_TEMP      128                 ; f32
%define S_EMIT      132                 ; 16 bytes = pend, pend_n, in_think, strip_nl
%define S_SZ        160

section .text

; ----------------------------------------------------------------------------
; sched_init: slot 0 is the context as it is; the others get their own
; tables and token lists. Then LLMP with one entry per slot.
; ----------------------------------------------------------------------------
sched_init:
    push    rbx
    push    r12
    push    r13
    mov     eax, [rel g_slots]
    test    eax, eax
    jnz     .n
    mov     eax, 1
.n:
    cmp     eax, MAX_SLOTS
    jbe     .n_ok
    mov     eax, MAX_SLOTS
.n_ok:
%if HAVE_DECODE_BATCH
    cmp     qword [rel g_ctx + CTX_BB_X], 0
    je      .one
%if AVX1
    cmp     dword [rel g_ctx + CTX_Q4_LAYERS], 0
    jne     .one
    cmp     dword [rel g_ctx + CTX_Q4_EMBED], 0
    jne     .one
%endif
    jmp     .set
%endif
.one:
    mov     eax, 1
.set:
    mov     [rel n_slots], eax
    mov     r12d, eax

    lea     rbx, [rel slots]
    mov     rax, [rel g_ctx + CTX_KV_TABLE]
    mov     [rbx + S_TAB], rax
    mov     rax, [rel g_ctx + CTX_KV_NBLK]
    mov     [rbx + S_NBLK], rax
    mov     rax, [rel kv_toks]
    mov     [rbx + S_KVTOK], rax
    mov     rax, [rel kv_len]
    mov     [rbx + S_KVLEN], rax
    mov     [rel cur_slot], rbx
    jmp     .toks
.slot:
    mov     rdi, [rel g_ctx + CTX_KV_MAX_BLOCKS]
    lea     rdi, [rdi*8 + 64]
    call    http_init.alloc
    mov     [rbx + S_TAB], rax
    mov     rdi, [rel tok_cap]
    lea     rdi, [rdi*4 + 64]
    call    http_init.alloc
    mov     [rbx + S_KVTOK], rax
.toks:
    mov     rdi, [rel tok_cap]
    lea     rdi, [rdi*4 + 64]
    call    http_init.alloc
    mov     [rbx + S_TOKS], rax
    add     rbx, S_SZ
    dec     r12d
    jnz     .slot

    cmp     dword [rel n_slots], 1
    je      .llmp
    mov     rdi, [rel g_ctx + CTX_VOCAB_SIZE]
    imul    rdi, MAX_SLOTS * 4
    call    http_init.alloc
    mov     [rel logits_buf], rax
.llmp:
    mov     edi, [rel n_slots]
    call    llmp_init
    pop     r13
    pop     r12
    pop     rbx
    ret

; slot_off: write the active slot's mapped blocks / cached length back
slot_off:
    mov     rdi, [rel cur_slot]
    mov     rax, [rel g_ctx + CTX_KV_NBLK]
    mov     [rdi + S_NBLK], rax
    mov     rax, [rel kv_len]
    mov     [rdi + S_KVLEN], rax
    ret

; slot_on(slot rdi): make it the active one
slot_on:
    push    rdi
    call    slot_off
    pop     rdi
    mov     [rel cur_slot], rdi
    mov     rax, [rdi + S_TAB]
    mov     [rel g_ctx + CTX_KV_TABLE], rax
    mov     rax, [rdi + S_NBLK]
    mov     [rel g_ctx + CTX_KV_NBLK], rax
    mov     rax, [rdi + S_KVTOK]
    mov     [rel kv_toks], rax
    mov     rax, [rdi + S_KVLEN]
    mov     [rel kv_len], rax
    ret

; free_slot -> rax = a free slot or 0
free_slot:
    lea     rax, [rel slots]
    mov     ecx, [rel n_slots]
.lp:
    cmp     dword [rax + S_STATE], 0
    je      .ret
    add     rax, S_SZ
    dec     ecx
    jnz     .lp
    xor     eax, eax
.ret:
    ret

; lcp(a rsi, a_len rcx, b rdi, b_len rdx) -> rax = common prefix length
lcp:
    cmp     rcx, rdx
    jbe     .n
    mov     rcx, rdx
.n:
    xor     eax, eax
.lp:
    cmp     rax, rcx
    jae     .ret
    mov     edx, [rsi + rax*4]
    cmp     edx, [rdi + rax*4]
    jne     .ret
    inc     rax
    jmp     .lp
.ret:
    ret

; pick_slot -> rax = the free slot whose cache shares the longest prefix with
; tok_buf (ties: used longest ago), 0 if none is free
pick_slot:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    call    slot_off
    xor     r12d, r12d                  ; best slot
    mov     r13, -1                     ; its prefix
    xor     r14d, r14d                  ; its last use
    lea     rbx, [rel slots]
    mov     r15d, [rel n_slots]
.lp:
    cmp     dword [rbx + S_STATE], 0
    jne     .next
    mov     rsi, [rbx + S_KVTOK]
    mov     rcx, [rbx + S_KVLEN]
    mov     rdi, [rel tok_buf]
    mov     rdx, [rel tok_n]
    call    lcp
    cmp     r13, -1
    je      .take
    cmp     rax, r13
    ja      .take
    jb      .next
    mov     rcx, [rbx + S_LRU]
    cmp     rcx, r14
    jae     .next
.take:
    mov     r12, rbx
    mov     r13, rax
    mov     r14, [rbx + S_LRU]
.next:
    add     rbx, S_SZ
    dec     r15d
    jnz     .lp
    mov     rax, r12
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; http_generate: an HTTP request, whole, in the best free slot
; ----------------------------------------------------------------------------
http_generate:
    sub     rsp, 8
    call    pick_slot
    test    rax, rax
    jz      .busy
    mov     rdi, rax
    call    slot_on
    call    generate
    call    slot_off
    call    timer_ns
    mov     rdi, [rel cur_slot]
    mov     [rdi + S_LRU], rax
    add     rsp, 8
    ret
.busy:
    lea     rdi, [rel st_503]
    lea     rsi, [rel e_slots_busy]
    add     rsp, 8
    jmp     send_error

; ----------------------------------------------------------------------------
; sched_admit: an LLMP request (cur_req, selected; tok_buf, r_* from
; http_chat) into the best free slot; sets admitted, or answers an error
; ----------------------------------------------------------------------------
sched_admit:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    call    pick_slot
    test    rax, rax
    jz      .busy
    mov     rbx, rax
    mov     r12, [rel tok_n]
    cmp     r12, [rel tok_cap]
    jae     .too_long
    mov     rax, [rel tok_cap]
    sub     rax, r12                    ; room
    mov     rcx, [rel r_maxnew]
    cmp     rcx, rax
    jbe     .mx
    mov     rcx, rax                    ; -1 (absent) or too many: up to the context
.mx:
    test    rcx, rcx
    jnz     .mx_ok
    mov     ecx, 1
.mx_ok:
    mov     [rbx + S_MAXNEW], rcx
    mov     rdi, [rbx + S_TOKS]
    mov     rsi, [rel tok_buf]
    mov     rcx, r12
    rep     movsd
    mov     [rbx + S_TOKN], r12

    mov     rdi, rbx
    call    slot_on
    ; reuse the cached prefix (at least the last prompt token is prefilled)
    mov     rsi, [rel kv_toks]
    mov     rcx, [rel kv_len]
    mov     rdi, [rbx + S_TOKS]
    mov     rdx, r12
    call    lcp
    cmp     rax, r12
    jb      .lcp_ok
    lea     rax, [r12 - 1]
.lcp_ok:
%ifdef QWEN35
    cmp     rax, [rel kv_len]           ; DeltaNet state: extend only
    je      .lcp_keep
    xor     eax, eax
.lcp_keep:
%endif
    mov     r14, rax
    mov     [rel kv_len], rax
    mov     rdi, r14
    call    kv_trim
    mov     rdi, r12
    call    kv_reserve
    test    rax, rax
    jns     .kv_ok
    call    evict_free                  ; the idle slots' caches go first
    mov     rdi, r12
    call    kv_reserve
    test    rax, rax
    jns     .kv_ok
    mov     rdi, r14
    call    kv_trim
    call    slot_off
    lea     rdi, [rel st_503]
    lea     rsi, [rel e_kv_full]
    call    send_error
    jmp     .ret
.kv_ok:
    call    slot_off
    mov     [rbx + S_CACHED], r14
    mov     [rbx + S_PF], r14
    mov     qword [rbx + S_GEN], 0
    mov     qword [rbx + S_TPF], 0
    mov     rax, [rel cur_req]
    mov     [rbx + S_REQ], rax
    mov     eax, [rel opt_temp]         ; this request's temperature
    mov     [rbx + S_TEMP], eax
    mov     eax, [rel r_open_think]
    mov     dword [rbx + S_EMIT], 0     ; pend
    mov     dword [rbx + S_EMIT + 4], 0 ; pend_n
    mov     [rbx + S_EMIT + 8], eax     ; in_think
    mov     [rbx + S_EMIT + 12], eax    ; strip_nl
    test    eax, eax
    jz      .no_think
    lea     rsi, [rel s_think_on]       ; the prompt opened <think>
    mov     edx, 7
    call    llmp_out
.no_think:
    call    timer_ns
    mov     [rbx + S_TSTART], rax
    mov     dword [rbx + S_STATE], 1
    mov     dword [rel admitted], 1
    jmp     .ret
.busy:
    lea     rdi, [rel st_503]
    lea     rsi, [rel e_slots_busy]
    call    send_error
    jmp     .ret
.too_long:
    lea     rdi, [rel st_400]
    lea     rsi, [rel e_too_long]
    call    send_error
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; evict_free: drop the caches of the free slots other than the active one
; (rbx), which stays active
evict_free:
    push    r12
    push    r13
    push    r14
    call    slot_off
    lea     r12, [rel slots]
    mov     r13d, [rel n_slots]
.lp:
    cmp     r12, rbx
    je      .next
    cmp     dword [r12 + S_STATE], 0
    jne     .next
    cmp     qword [r12 + S_NBLK], 0
    je      .next
    mov     rdi, r12
    call    slot_on
    xor     edi, edi
    call    kv_trim
    mov     qword [rel kv_len], 0
.next:
    add     r12, S_SZ
    dec     r13d
    jnz     .lp
    mov     rdi, rbx
    call    slot_on
    pop     r14
    pop     r13
    pop     r12
    ret

; ----------------------------------------------------------------------------
; int sched_step(void) -> eax = 1 when it did work (one prefill chunk and / or
; one decode step), 0 when every slot is free
; ----------------------------------------------------------------------------
sched_step:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    xor     ebp, ebp

    ; 1. one prefill chunk, round robin over the prefilling slots
    mov     ecx, [rel n_slots]
    mov     eax, [rel pf_rr]
.pf_find:
    inc     eax
    cmp     eax, [rel n_slots]
    jb      .pf_i
    xor     eax, eax
.pf_i:
    imul    rbx, rax, S_SZ
    lea     rdx, [rel slots]
    add     rbx, rdx
    cmp     dword [rbx + S_STATE], 1
    je      .pf_go
    dec     ecx
    jnz     .pf_find
    jmp     .decode
.pf_go:
    mov     [rel pf_rr], eax
    mov     ebp, 1
    mov     rdi, rbx
    call    slot_on
    mov     r12, [rbx + S_PF]
    mov     r13, [rbx + S_TOKN]
    sub     r13, r12
    cmp     r13, SLICE
    jbe     .pf_n
    mov     r13d, SLICE
.pf_n:
    mov     rsi, [rbx + S_TOKS]
    lea     rsi, [rsi + r12*4]
    mov     rdi, [rel kv_toks]
    lea     rdi, [rdi + r12*4]
    mov     rcx, r13
    rep     movsd                       ; the tokens whose K/V this writes
    mov     rdi, [rbx + S_TOKS]
    lea     rdi, [rdi + r12*4]
    mov     rsi, r13
    mov     rdx, r12
    call    transformer_prefill
    add     r12, r13
    mov     [rbx + S_PF], r12
    mov     [rel kv_len], r12
    call    slot_off
    cmp     r12, [rbx + S_TOKN]
    jne     .decode
    call    timer_ns
    mov     [rbx + S_TPF], rax
    mov     rdi, rbx
    call    slot_pick                   ; first token, from the prefill logits
    mov     dword [rbx + S_STATE], 2
    mov     rdi, rbx
    mov     rsi, rax
    call    slot_token

.decode:
    ; 2. gather the decoding slots: token, position, table
    xor     r12d, r12d                  ; B
    lea     rbx, [rel slots]
    mov     r13d, [rel n_slots]
.g_lp:
    cmp     dword [rbx + S_STATE], 2
    jne     .g_next
    mov     rdi, rbx
    call    slot_on
    mov     r14, [rel kv_len]           ; its position
    lea     rdi, [r14 + 1]
    call    kv_reserve
    mov     r15, rax
    call    slot_off
    test    r15, r15
    jns     .g_ok
    mov     rdi, rbx                    ; pool empty: finish_reason "length"
    mov     esi, 1
    call    slot_finish
    jmp     .g_next
.g_ok:
    lea     rax, [rel dec_tok]
    mov     ecx, [rbx + S_NEXT]
    mov     [rax + r12*4], ecx
    lea     rax, [rel dec_pos]
    mov     [rax + r12*8], r14
    lea     rax, [rel dec_tab]
    mov     rcx, [rbx + S_TAB]
    mov     [rax + r12*8], rcx
    lea     rax, [rel dec_slot]
    mov     [rax + r12*8], rbx
    inc     r12
.g_next:
    add     rbx, S_SZ
    dec     r13d
    jnz     .g_lp
    test    r12, r12
    jz      .ret
    mov     ebp, 1
    cmp     r12, 1
    ja      .batch
    mov     rdi, [rel dec_slot]         ; one: the 1-token forward
    call    slot_on
    mov     edi, [rel dec_tok]
    mov     rsi, [rel dec_pos]
    mov     edx, 1
    call    transformer_forward
    call    slot_off
    jmp     .sample
.batch:
%if HAVE_DECODE_BATCH
    lea     rdi, [rel dec_tok]
    lea     rsi, [rel dec_pos]
    lea     rdx, [rel dec_tab]
    mov     rcx, r12
    mov     r8,  [rel logits_buf]
    call    transformer_decode_batch
%endif
.sample:
    mov     r14, [rel g_ctx + CTX_BUF_LOGITS]
    xor     r13d, r13d
.s_lp:
    cmp     r13, r12
    jae     .ret
    lea     rax, [rel dec_slot]
    mov     rbx, [rax + r13*8]
    mov     rdi, rbx
    call    slot_on
    mov     rax, [rel kv_toks]
    mov     rcx, [rel kv_len]
    mov     edx, [rbx + S_NEXT]
    mov     [rax + rcx*4], edx          ; its K/V are in the cache now
    inc     qword [rel kv_len]
    call    slot_off
    cmp     r12, 1
    je      .pick
    mov     rax, [rel g_ctx + CTX_VOCAB_SIZE]
    imul    rax, r13
    shl     rax, 2
    add     rax, [rel logits_buf]
    mov     [rel g_ctx + CTX_BUF_LOGITS], rax
.pick:
    mov     rdi, rbx
    call    slot_pick
    mov     [rel g_ctx + CTX_BUF_LOGITS], r14
    mov     rdi, rbx
    mov     rsi, rax
    call    slot_token
    inc     r13
    jmp     .s_lp
.ret:
    mov     eax, ebp
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; slot_pick(slot rdi) -> rax = next token from CTX_BUF_LOGITS, with the
; slot's temperature
slot_pick:
    push    rbx
    mov     eax, [rel opt_temp]
    mov     ebx, eax
    mov     eax, [rdi + S_TEMP]
    mov     [rel opt_temp], eax
    call    pick_next_token
    mov     [rel opt_temp], ebx
    pop     rbx
    ret

; emit_in / emit_out (slot rbx): its UTF-8 / think state in http.asm's
; globals while emit_token runs; output to its LLMP request
emit_in:
    mov     rdi, [rbx + S_REQ]
    call    llmp_select
    mov     rax, [rbx + S_EMIT]
    mov     [rel pend], rax
    mov     rax, [rbx + S_EMIT + 8]
    mov     [rel pend + 8], rax
    mov     dword [rel r_proto], 1
    mov     dword [rel r_stream], 0
    ret
emit_out:
    mov     rax, [rel pend]
    mov     [rbx + S_EMIT], rax
    mov     rax, [rel pend + 8]
    mov     [rbx + S_EMIT + 8], rax
    mov     dword [rel r_proto], 0
    ret

; slot_token(slot rdi, token rsi): the slot's next token - EOS ends it,
; otherwise emit it and check cancel / max tokens / context
slot_token:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    cmp     r12, [rel g_ctx + CTX_EOS_1]
    je      .stop
    cmp     r12, [rel g_ctx + CTX_EOS_2]
    je      .stop
    call    emit_in
    mov     rdi, r12
    call    emit_token
    call    emit_out
    inc     qword [rbx + S_GEN]
    mov     [rbx + S_NEXT], r12
    mov     rdi, [rbx + S_GEN]
    mov     rsi, [rbx + S_MAXNEW]
    call    llmp_alive                  ; (selected by emit_in)
    test    eax, eax
    jz      .cancel
    mov     rax, [rbx + S_GEN]
    cmp     rax, [rbx + S_MAXNEW]
    jae     .length
    call    slot_off
    mov     rax, [rbx + S_KVLEN]
    cmp     rax, [rel tok_cap]
    jae     .length
    jmp     .ret
.stop:
    xor     esi, esi
    jmp     .fin
.length:
    mov     esi, 1
    jmp     .fin
.cancel:
    mov     esi, 3
.fin:
    mov     rdi, rbx
    call    slot_finish
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; slot_finish(slot rdi, finish esi: 0 stop, 1 length, 3 cancelled): END with
; the usage, a log line, the slot is free (its cache stays)
slot_finish:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 32
    mov     rbx, rdi
    mov     r12d, esi
    call    emit_in
    call    flush_pending
    call    emit_out
    call    timer_ns
    mov     r13, rax                    ; now
    mov     rax, [rbx + S_TPF]
    test    rax, rax
    jnz     .tpf
    mov     rax, r13
    mov     [rbx + S_TPF], rax
.tpf:
    mov     rax, [rbx + S_TOKN]
    mov     [rsp], eax
    mov     [rel tok_n], rax
    mov     rax, [rbx + S_CACHED]
    mov     [rsp + 4], eax
    mov     [rel r_cached], rax
    mov     rax, [rbx + S_GEN]
    mov     [rsp + 8], eax
    mov     [rel r_gen], rax
    mov     rax, [rbx + S_TSTART]
    mov     [rel t_start], rax
    mov     rax, [rbx + S_TPF]
    mov     [rel t_prefill], rax
    mov     [rel t_end], r13
    sub     rax, [rbx + S_TSTART]
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    mov     [rsp + 12], eax             ; prefill ms
    mov     rax, r13
    sub     rax, [rbx + S_TPF]
    xor     edx, edx
    div     rcx
    mov     [rsp + 16], eax             ; decode ms
    xor     eax, eax
    cmp     r12d, 3
    sete    al
    mov     [rel aborted], eax
    call    log_chat
    mov     rdi, [rbx + S_REQ]
    call    llmp_select
    mov     edi, r12d
    mov     rsi, rsp
    call    llmp_end
    mov     dword [rbx + S_STATE], 0
    mov     [rbx + S_LRU], r13
    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret

e_slots_busy:   db "all slots are busy", 0

section .bss
alignb 8
cur_slot:       resq 1
cur_req:        resq 1
logits_buf:     resq 1                  ; [MAX_SLOTS][vocab] (slots > 1)
dec_pos:        resq MAX_SLOTS
dec_tab:        resq MAX_SLOTS
dec_slot:       resq MAX_SLOTS
dec_tok:        resd MAX_SLOTS
n_slots:        resd 1
alignb 8
pf_rr:          resd 1
alignb 64
slots:          resb MAX_SLOTS * S_SZ

section .text
