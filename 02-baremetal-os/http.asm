; ============================================================================
; os/http.asm — OpenAI-compatible HTTP API over the bare-metal TCP stack
;
; net=http turns the kernel into a small inference server instead of the REPL:
;
;   GET  /v1/models             one model, named like the boot banner
;   POST /v1/chat/completions   messages (system/developer, user, assistant;
;                               content as a string or text parts), stream,
;                               stream_options.include_usage, max_tokens /
;                               max_completion_tokens, temperature,
;                               chat_template_kwargs.enable_thinking
;   GET  /health                "ok"
;
; HTTP/1.1, one request per connection (Connection: close, the server closes
; after the response), one connection at a time (net.asm). The same requests
; also come over LLMP (llmp.asm, UDP port= + 1): the body is the same JSON, the
; reply is the raw text (thinking between <think> and </think>). A streamed reply is
; Server-Sent Events: one chunk per token (complete UTF-8 only), thinking as
; delta.reasoning_content, then finish_reason, usage, [DONE].
;
; The API is stateless - every request carries the whole conversation - but
; the KV cache is kept between requests: the tokens of the new prompt are
; compared with the tokens whose K/V are in the cache, and only the part after
; the common prefix is prefilled (Qwen3.5: only when the prompt extends the
; whole cache - its DeltaNet state cannot be rewound). Past assistant turns get the same empty
; think block the model saw while writing them (think off), so a follow-up
; usually reuses the cache up to the end of the previous reply.
;
; The prompt is tokenized with the reference pre-tokenizer (pretok.asm), so
; token ids match the Hugging Face tokenizer and BPE runs per piece (it is
; quadratic in the piece length); a piece over PIECE_MAX bytes - only
; pathological text, like a long run of one letter - is cut at a character
; boundary.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "os_constants.inc"

extern g_ctx
extern g_net_port
extern net_poll
extern tcp_read
extern tcp_write
extern tcp_close
extern tcp_is_open
extern tcp_take_new_conn
extern sys_mmap_anon
extern timer_ns
extern check_reboot_key
extern cpu_idle
extern write_cstr
extern write_u64
extern parse_f32
extern transformer_prefill
extern transformer_forward
extern kv_reserve
extern kv_trim
extern tok_encode_bpe
extern pretok_next
extern pick_next_token
extern model_name
extern opt_think
extern opt_temp
extern llmp_init
extern llmp_take
extern llmp_out
extern llmp_alive
extern llmp_end
extern llmp_error
extern llmp_finish

global http_serve

%define REQ_MAX     (1 << 20)           ; request (headers + body)
%define OUT_CAP     (1 << 20)           ; content / reasoning of a non-streamed reply
%define RESP_CAP    (2 * OUT_CAP + 4096)
%define EV_CAP      65536               ; one SSE event / error body
%define SLICE       128                 ; prefill tokens between network polls
%define TOK_BYTES_MAX 256
%define PIECE_MAX   1024

; builder: {base, len, cap}
%define B_BASE  0
%define B_LEN   8
%define B_CAP   16

%ifdef QWEN35
%macro TOKID 2
    mov     %1, [rel g_ctx + CTX_TOK_%2]
%endmacro
%else
%macro TOKID 2
    mov     %1, TOK_%2
%endmacro
%endif

section .text

; ============================================================================
; void http_serve(void) - never returns
; ============================================================================
http_serve:
    sub     rsp, 8
    call    http_init
.loop:
    call    check_reboot_key
    call    net_poll
    call    llmp_take                   ; a complete LLMP request?
    test    rax, rax
    jz      .tcp
    mov     dword [rel r_proto], 1
    mov     rsi, rax
    call    http_chat                   ; rdx = body length
    call    llmp_finish                 ; (no-op unless it ended without END)
    mov     dword [rel r_proto], 0
    jmp     .loop
.tcp:
    call    tcp_take_new_conn
    test    eax, eax
    jz      .read
    mov     qword [rel req_len], 0
.read:
    mov     rdi, [rel req_buf]
    add     rdi, [rel req_len]
    mov     rsi, REQ_MAX
    sub     rsi, [rel req_len]
    jz      .parse                      ; full: let http_request answer 413
    call    tcp_read
    test    rax, rax
    jz      .idle
    add     [rel req_len], rax
.parse:
    call    http_request
    test    eax, eax
    jz      .loop
    mov     qword [rel req_len], 0
    call    tcp_close
    jmp     .loop
.idle:
    call    cpu_idle                    ; halt until a frame (or the timer)
    jmp     .loop

; ----------------------------------------------------------------------------
; http_init: buffers, pre-tokenizer, model id, SSE chunk prefix, banner
; ----------------------------------------------------------------------------
http_init:
    push    rbx

    mov     rdi, REQ_MAX
    call    .alloc
    mov     [rel req_buf], rax
    mov     rdi, REQ_MAX
    call    .alloc
    mov     [rel dec_buf], rax
    mov     rdi, OUT_CAP
    call    .alloc
    mov     [rel cb + B_BASE], rax
    mov     qword [rel cb + B_CAP], OUT_CAP
    mov     rdi, OUT_CAP
    call    .alloc
    mov     [rel rb + B_BASE], rax
    mov     qword [rel rb + B_CAP], OUT_CAP
    mov     rdi, RESP_CAP
    call    .alloc
    mov     [rel resp + B_BASE], rax
    mov     qword [rel resp + B_CAP], RESP_CAP
    mov     rdi, EV_CAP
    call    .alloc
    mov     [rel eb + B_BASE], rax
    mov     qword [rel eb + B_CAP], EV_CAP
    lea     rax, [rel hb_buf]
    mov     [rel hb + B_BASE], rax
    mov     qword [rel hb + B_CAP], 512
    lea     rax, [rel ch_buf]
    mov     [rel chd + B_BASE], rax
    mov     qword [rel chd + B_CAP], 256

    mov     rbx, [rel g_ctx + CTX_MAX_SEQ]
    mov     [rel tok_cap], rbx
    lea     rdi, [rbx*4 + 64]
    call    .alloc
    mov     [rel tok_buf], rax
    lea     rdi, [rbx*4 + 64]
    call    .alloc
    mov     [rel kv_toks], rax
    mov     qword [rel kv_len], 0

    lea     rdi, [rel model_id]
    call    model_name

    ; 'data: {"id":...,"model":"<id>","choices":[{"index":0,'
    lea     rdi, [rel chd]
    lea     rsi, [rel s_chunk_a]
    call    b_cstr
    lea     rdi, [rel chd]
    lea     rsi, [rel model_id]
    call    b_cstr
    lea     rdi, [rel chd]
    lea     rsi, [rel s_chunk_b]
    call    b_cstr

    mov     edi, 1
    lea     rsi, [rel m_ready1]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel g_net_port]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel m_ready2]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel model_id]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel m_ready3]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel tok_cap]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel m_ready4]
    call    write_cstr
    call    llmp_init
    pop     rbx
    ret
.alloc:                                 ; rdi = size -> rax, halts on OOM
    sub     rsp, 8
    call    sys_mmap_anon
    add     rsp, 8
    cmp     rax, -1
    je      .oom
    ret
.oom:
    mov     edi, 1
    lea     rsi, [rel m_oom]
    call    write_cstr
.halt:
    cli
    hlt
    jmp     .halt

; ============================================================================
; int http_request(void) -> eax = 1 when a response was sent, 0 = need more
; ============================================================================
http_request:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, [rel req_buf]
    mov     r12, [rel req_len]

    ; end of headers
    xor     ecx, ecx
.hdr_scan:
    lea     rax, [rcx + 4]
    cmp     rax, r12
    ja      .incomplete
    cmp     dword [rbx + rcx], 0x0A0D0A0D   ; "\r\n\r\n"
    je      .hdr_found
    inc     rcx
    jmp     .hdr_scan
.incomplete:
    cmp     r12, REQ_MAX
    jb      .need_more
    lea     rdi, [rel st_413]
    lea     rsi, [rel e_too_large]
    call    send_error
    jmp     .sent
.need_more:
    xor     eax, eax
    jmp     .ret
.hdr_found:
    lea     r13, [rcx + 4]              ; r13 = body offset

    ; method
    xor     r14d, r14d                  ; 1 = GET, 2 = POST
    mov     eax, [rbx]
    cmp     eax, 0x20544547             ; "GET "
    jne     .not_get
    mov     r14d, 1
    lea     rbp, [rbx + 4]
    jmp     .path
.not_get:
    cmp     eax, 0x54534F50             ; "POST"
    jne     .bad_method
    cmp     byte [rbx + 4], ' '
    jne     .bad_method
    mov     r14d, 2
    lea     rbp, [rbx + 5]
.path:
    ; rbp = path start, r15 = path length (up to ' ' or '?')
    xor     r15d, r15d
.path_lp:
    lea     rax, [rbp + r15]
    sub     rax, rbx
    cmp     rax, r13
    jae     .path_end
    mov     al, [rbp + r15]
    cmp     al, ' '
    je      .path_end
    cmp     al, '?'
    je      .path_end
    inc     r15
    jmp     .path_lp
.path_end:

    ; Content-Length (POST)
    xor     eax, eax
    cmp     r14d, 2
    jne     .route
    mov     rdi, rbx
    mov     rsi, r13
    call    content_length
    lea     rcx, [r13 + rax]
    cmp     rcx, REQ_MAX
    jbe     .fits
    lea     rdi, [rel st_413]
    lea     rsi, [rel e_too_large]
    call    send_error
    jmp     .sent
.fits:
    cmp     rcx, r12
    ja      .need_more                  ; body not complete yet
    mov     [rsp], rax                  ; body length

.route:
    cmp     r14d, 1
    jne     .post
    mov     rdi, rbp
    mov     rsi, r15
    lea     rdx, [rel p_models]
    call    path_is
    test    eax, eax
    jnz     .models
    mov     rdi, rbp
    mov     rsi, r15
    lea     rdx, [rel p_health]
    call    path_is
    test    eax, eax
    jnz     .health
    mov     rdi, rbp
    mov     rsi, r15
    lea     rdx, [rel p_root]
    call    path_is
    test    eax, eax
    jnz     .health
    jmp     .not_found
.post:
    mov     rdi, rbp
    mov     rsi, r15
    lea     rdx, [rel p_chat]
    call    path_is
    test    eax, eax
    jz      .not_found
    lea     rsi, [rbx + r13]
    mov     rdx, [rsp]
    call    http_chat
    jmp     .sent

.models:
    mov     edi, 1
    lea     rsi, [rel m_get_models]
    call    write_cstr
    lea     rdi, [rel eb]
    mov     qword [rdi + B_LEN], 0
    lea     rsi, [rel s_models_a]
    call    b_cstr
    lea     rdi, [rel eb]
    lea     rsi, [rel model_id]
    call    b_cstr
    lea     rdi, [rel eb]
    lea     rsi, [rel s_models_b]
    call    b_cstr
    lea     rdi, [rel st_200]
    lea     rsi, [rel eb]
    lea     rdx, [rel ct_json]
    call    send_body
    jmp     .sent
.health:
    lea     rdi, [rel eb]
    mov     qword [rdi + B_LEN], 0
    lea     rsi, [rel s_ok]
    call    b_cstr
    lea     rdi, [rel st_200]
    lea     rsi, [rel eb]
    lea     rdx, [rel ct_text]
    call    send_body
    jmp     .sent
.bad_method:
    lea     rdi, [rel st_405]
    lea     rsi, [rel e_method]
    call    send_error
    jmp     .sent
.not_found:
    lea     rdi, [rel st_404]
    lea     rsi, [rel e_not_found]
    call    send_error
.sent:
    mov     eax, 1
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; int path_is(path rdi, len rsi, cstr rdx) -> eax = 1 if equal
path_is:
    xor     ecx, ecx
.lp:
    movzx   eax, byte [rdx + rcx]
    cmp     rcx, rsi
    je      .end
    test    eax, eax
    jz      .no
    cmp     al, [rdi + rcx]
    jne     .no
    inc     rcx
    jmp     .lp
.end:
    test    eax, eax
    jnz     .no
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; uint64 content_length(headers rdi, header bytes rsi) -> rax (0 if absent)
; Header names are matched case-insensitively at the start of a line.
content_length:
    xor     ecx, ecx
.line:
    ; find the next "\n"
    cmp     rcx, rsi
    jae     .none
    cmp     byte [rdi + rcx], 10
    je      .at_line
    inc     rcx
    jmp     .line
.at_line:
    inc     rcx                         ; first byte of the next line
    lea     rax, [rcx + 15]
    cmp     rax, rsi
    ja      .none
    xor     edx, edx
.cmp:
    cmp     edx, 15                     ; strlen("content-length:")
    je      .match
    lea     r9, [rdi + rcx]
    movzx   eax, byte [r9 + rdx]
    cmp     al, 'A'
    jb      .cmp_c
    cmp     al, 'Z'
    ja      .cmp_c
    or      al, 0x20
.cmp_c:
    lea     r8, [rel h_clen]
    cmp     al, [r8 + rdx]
    jne     .line
    inc     edx
    jmp     .cmp
.match:
    add     rcx, 15
.sp:
    cmp     rcx, rsi
    jae     .none
    cmp     byte [rdi + rcx], ' '
    jne     .num
    inc     rcx
    jmp     .sp
.num:
    xor     eax, eax
.dig:
    cmp     rcx, rsi
    jae     .done
    movzx   edx, byte [rdi + rcx]
    sub     edx, '0'
    cmp     edx, 9
    ja      .done
    imul    rax, rax, 10
    add     rax, rdx
    inc     rcx
    jmp     .dig
.done:
    ret
.none:
    xor     eax, eax
    ret

; ============================================================================
; Responses
; ============================================================================
; send_body(status cstr rdi, builder rsi, content-type cstr rdx)
send_body:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rsi
    mov     r12, rdi
    mov     r13, rdx
    lea     rdi, [rel hb]
    mov     qword [rdi + B_LEN], 0
    lea     rsi, [rel s_http11]
    call    b_cstr
    lea     rdi, [rel hb]
    mov     rsi, r12
    call    b_cstr
    lea     rdi, [rel hb]
    lea     rsi, [rel s_ctype]
    call    b_cstr
    lea     rdi, [rel hb]
    mov     rsi, r13
    call    b_cstr
    lea     rdi, [rel hb]
    lea     rsi, [rel s_clen]
    call    b_cstr
    lea     rdi, [rel hb]
    mov     rsi, [rbx + B_LEN]
    call    b_u64
    lea     rdi, [rel hb]
    lea     rsi, [rel s_close]
    call    b_cstr
    lea     rdi, [rel hb]
    call    b_send
    mov     rdi, rbx
    call    b_send
    pop     r13
    pop     r12
    pop     rbx
    ret

; send_error(status cstr rdi, message cstr rsi): OpenAI-style error JSON
send_error:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     edi, 1
    lea     rsi, [rel m_error]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r12
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel m_nl]
    call    write_cstr
    cmp     dword [rel r_proto], 0
    je      .http
    mov     rsi, r12
    call    llmp_error
    jmp     .ret
.http:
    lea     rdi, [rel eb]
    mov     qword [rdi + B_LEN], 0
    lea     rsi, [rel s_err_a]
    call    b_cstr
    mov     rdi, r12
    call    cstr_len
    mov     rdx, rax
    lea     rdi, [rel eb]
    mov     rsi, r12
    call    b_esc
    lea     rdi, [rel eb]
    lea     rsi, [rel s_err_b]
    call    b_cstr
    mov     rdi, rbx
    lea     rsi, [rel eb]
    lea     rdx, [rel ct_json]
    call    send_body
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; POST /v1/chat/completions: http_chat(body rsi, length rdx)
; ============================================================================
http_chat:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 32                     ; [rsp] number buffer
    mov     rbx, rsi                    ; body
    add     rdx, rsi
    mov     [rel js_end], rdx

    mov     edi, 1
    lea     rsi, [rel m_post_chat]
    call    write_cstr

    ; stream
    mov     dword [rel r_stream], 0
    mov     rsi, rbx
    lea     rdi, [rel k_stream]
    call    js_find
    test    rax, rax
    jz      .no_stream
    mov     rsi, rax
    call    js_bool
    cmp     eax, 1
    jne     .no_stream
    mov     dword [rel r_stream], 1
.no_stream:
    cmp     dword [rel r_proto], 0      ; LLMP: the reply is its own stream
    je      .proto_http
    mov     dword [rel r_stream], 0
.proto_http:
    ; stream_options.include_usage
    mov     dword [rel r_usage], 0
    mov     rsi, rbx
    lea     rdi, [rel k_stream_options]
    call    js_find
    test    rax, rax
    jz      .no_usage
    mov     rsi, rax
    lea     rdi, [rel k_include_usage]
    call    js_find
    test    rax, rax
    jz      .no_usage
    mov     rsi, rax
    call    js_bool
    cmp     eax, 1
    jne     .no_usage
    mov     dword [rel r_usage], 1
.no_usage:
    ; chat_template_kwargs.enable_thinking (default: boot option think=)
    mov     eax, [rel opt_think]
    mov     [rel r_think], eax
    mov     rsi, rbx
    lea     rdi, [rel k_ctk]
    call    js_find
    test    rax, rax
    jz      .no_think
    mov     rsi, rax
    lea     rdi, [rel k_enable_thinking]
    call    js_find
    test    rax, rax
    jz      .no_think
    mov     rsi, rax
    call    js_bool
    test    eax, eax
    js      .no_think
    mov     [rel r_think], eax
.no_think:
    ; max_tokens / max_completion_tokens
    mov     qword [rel r_maxnew], -1
    mov     rsi, rbx
    lea     rdi, [rel k_max_tokens]
    call    js_find
    test    rax, rax
    jz      .no_mt
    mov     rsi, rax
    call    js_uint
    mov     [rel r_maxnew], rax
.no_mt:
    mov     rsi, rbx
    lea     rdi, [rel k_max_completion_tokens]
    call    js_find
    test    rax, rax
    jz      .no_mct
    mov     rsi, rax
    call    js_uint
    mov     [rel r_maxnew], rax
.no_mct:
    ; temperature (for this request only)
    mov     eax, [rel opt_temp]
    mov     [rel saved_temp], eax
    mov     rsi, rbx
    lea     rdi, [rel k_temperature]
    call    js_find
    test    rax, rax
    jz      .no_temp
    xor     ecx, ecx
.temp_cp:
    lea     rdx, [rax + rcx]
    cmp     rdx, [rel js_end]
    jae     .temp_end
    movzx   edx, byte [rax + rcx]
    cmp     dl, '.'
    je      .temp_ok
    cmp     dl, '0'
    jb      .temp_end
    cmp     dl, '9'
    ja      .temp_end
.temp_ok:
    mov     [rsp + rcx], dl
    inc     ecx
    cmp     ecx, 30
    jb      .temp_cp
.temp_end:
    test    ecx, ecx
    jz      .no_temp
    mov     byte [rsp + rcx], 0
    mov     rdi, rsp
    call    parse_f32
    movss   [rel opt_temp], xmm0
.no_temp:

    ; messages -> prompt tokens
    mov     rsi, rbx
    lea     rdi, [rel k_messages]
    call    js_find
    test    rax, rax
    jz      .no_messages
    mov     rsi, rax
    call    build_prompt
    cmp     rax, -2
    je      .too_long
    test    rax, rax
    jle     .bad_messages
    call    generate
    jmp     .done
.no_messages:
    lea     rdi, [rel st_400]
    lea     rsi, [rel e_messages]
    call    send_error
    jmp     .done
.bad_messages:
    lea     rdi, [rel st_400]
    lea     rsi, [rel e_bad_messages]
    call    send_error
    jmp     .done
.too_long:
    lea     rdi, [rel st_400]
    lea     rsi, [rel e_too_long]
    call    send_error
.done:
    mov     eax, [rel saved_temp]
    mov     [rel opt_temp], eax
    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int64 build_prompt(messages array rsi) -> rax = tokens in tok_buf,
;   0 = no usable message, -1 = malformed JSON, -2 = longer than the context
; Qwen3 chat template: <|im_start|>role\ncontent<|im_end|>\n per message, then
; <|im_start|>assistant\n (+ the empty think block when thinking is off).
; ----------------------------------------------------------------------------
build_prompt:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16
    mov     qword [rel tok_n], 0
    mov     byte [rel tok_over], 0
    mov     dword [rel r_open_think], 0
    xor     r14d, r14d                  ; messages used
    call    js_ws
    cmp     rsi, [rel js_end]
    jae     .bad
    cmp     byte [rsi], '['
    jne     .bad
    inc     rsi
.elem:
    call    js_ws
    cmp     rsi, [rel js_end]
    jae     .bad
    cmp     byte [rsi], ']'
    je      .end
    mov     r13, rsi                    ; element start

    ; role -> rbp: 1 system, 2 user, 3 assistant, 0 other
    xor     ebp, ebp
    lea     rdi, [rel k_role]
    call    js_find
    test    rax, rax
    jz      .content
    mov     rsi, rax
    cmp     byte [rsi], '"'
    jne     .content
    lea     rdi, [rel role_buf]
    mov     edx, 15
    call    js_string
    test    rax, rax
    js      .bad
    lea     rcx, [rel role_buf]
    mov     byte [rcx + rax], 0
    mov     ebp, 1
    lea     rdi, [rel role_buf]
    lea     rsi, [rel v_system]
    call    cstr_eq
    test    eax, eax
    jnz     .content
    lea     rdi, [rel role_buf]
    lea     rsi, [rel v_developer]
    call    cstr_eq
    test    eax, eax
    jnz     .content
    mov     ebp, 2
    lea     rdi, [rel role_buf]
    lea     rsi, [rel v_user]
    call    cstr_eq
    test    eax, eax
    jnz     .content
    mov     ebp, 3
    lea     rdi, [rel role_buf]
    lea     rsi, [rel v_assistant]
    call    cstr_eq
    test    eax, eax
    jnz     .content
    xor     ebp, ebp

.content:
    ; content -> dec_buf[0..rbx)
    xor     ebx, ebx
    mov     rsi, r13
    lea     rdi, [rel k_content]
    call    js_find
    test    rax, rax
    jz      .emit
    mov     rsi, rax
    cmp     byte [rsi], '"'
    je      .c_string
    cmp     byte [rsi], '['
    jne     .emit                       ; null or anything else: empty
    ; text parts: [{"type":"text","text":"..."}, ...]
    inc     rsi
.part:
    call    js_ws
    cmp     rsi, [rel js_end]
    jae     .bad
    cmp     byte [rsi], ']'
    je      .emit
    mov     r12, rsi
    lea     rdi, [rel k_text]
    call    js_find
    test    rax, rax
    jz      .part_next
    mov     rsi, rax
    cmp     byte [rsi], '"'
    jne     .part_next
    mov     rdi, [rel dec_buf]
    add     rdi, rbx
    mov     edx, REQ_MAX
    sub     rdx, rbx
    call    js_string
    test    rax, rax
    js      .bad
    add     rbx, rax
.part_next:
    mov     rsi, r12
    call    js_skip_value
    test    eax, eax
    jnz     .bad
    call    js_ws
    cmp     rsi, [rel js_end]
    jae     .bad
    cmp     byte [rsi], ','
    jne     .part
    inc     rsi
    jmp     .part
.c_string:
    mov     rdi, [rel dec_buf]
    mov     edx, REQ_MAX
    call    js_string
    test    rax, rax
    js      .bad
    mov     rbx, rax

.emit:
    test    ebp, ebp
    jz      .next
    inc     r14
    TOKID   eax, IM_START
    call    emit_tok
    cmp     ebp, 1
    jne     .r_user
    lea     rsi, [rel v_system]
    mov     edx, 6
    call    emit_text
    jmp     .r_nl
.r_user:
    cmp     ebp, 2
    jne     .r_asst
    TOKID   eax, USER
    call    emit_tok
    jmp     .r_nl
.r_asst:
    TOKID   eax, ASSISTANT
    call    emit_tok
.r_nl:
    TOKID   eax, NL
    call    emit_tok
    cmp     ebp, 3
    jne     .body
    cmp     dword [rel r_think], 0
    jne     .body
    call    emit_empty_think
.body:
    mov     rsi, [rel dec_buf]
    mov     rdx, rbx
    call    emit_text
    TOKID   eax, IM_END
    call    emit_tok
    TOKID   eax, NL
    call    emit_tok

.next:
    mov     rsi, r13
    call    js_skip_value
    test    eax, eax
    jnz     .bad
    call    js_ws
    cmp     rsi, [rel js_end]
    jae     .bad
    cmp     byte [rsi], ','
    jne     .elem
    inc     rsi
    jmp     .elem

.end:
    test    r14, r14
    jz      .none
    TOKID   eax, IM_START
    call    emit_tok
    TOKID   eax, ASSISTANT
    call    emit_tok
    TOKID   eax, NL
    call    emit_tok
    cmp     dword [rel r_think], 0
    jne     .think_on
    call    emit_empty_think
    jmp     .tail_done
.think_on:
%ifdef QWEN35
    ; Qwen3.5 opens the think block in the prompt
    cmp     qword [rel g_ctx + CTX_TPL_THINK_NL], 0
    je      .tail_done
    TOKID   eax, THINK_START
    call    emit_tok
    TOKID   eax, NL
    call    emit_tok
    mov     dword [rel r_open_think], 1 ; the reply starts inside the think block
%endif
.tail_done:
    cmp     byte [rel tok_over], 0
    jne     .long
    mov     rax, [rel tok_n]
    jmp     .ret
.none:
    xor     eax, eax
    jmp     .ret
.long:
    mov     rax, -2
    jmp     .ret
.bad:
    mov     rax, -1
.ret:
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; <think>\n\n</think>\n\n
emit_empty_think:
    sub     rsp, 8
    TOKID   eax, THINK_START
    call    emit_tok
    TOKID   eax, NL2
    call    emit_tok
    TOKID   eax, THINK_END
    call    emit_tok
    TOKID   eax, NL2
    call    emit_tok
    add     rsp, 8
    ret

; emit_tok(eax = id): append to tok_buf, or set tok_over
emit_tok:
    mov     rcx, [rel tok_n]
    cmp     rcx, [rel tok_cap]
    jae     .over
    mov     rdx, [rel tok_buf]
    mov     [rdx + rcx*4], eax
    inc     qword [rel tok_n]
    ret
.over:
    mov     byte [rel tok_over], 1
    ret

; emit_text(text rsi, len rdx): pre-tokenize, BPE each piece into tok_buf
emit_text:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rsi                    ; text
    mov     r12, rdx                    ; bytes left
.piece:
    test    r12, r12
    jz      .ret
    cmp     byte [rel tok_over], 0
    jne     .ret
    mov     rdi, rbx
    mov     rsi, r12
    call    pretok_next
    mov     r13, rax                    ; piece bytes
.chunk:
    test    r13, r13
    jz      .piece
    mov     rdx, r13
    cmp     rdx, PIECE_MAX
    jbe     .enc
    mov     edx, PIECE_MAX              ; cut before a UTF-8 lead byte
.back:
    movzx   eax, byte [rbx + rdx]
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .enc
    dec     rdx
    jnz     .back
    mov     edx, PIECE_MAX
.enc:
    push    rdx
    sub     rsp, 8
    mov     rdi, rbx
    mov     rsi, rdx
    lea     rdx, [rel piece_toks]
    mov     ecx, PIECE_MAX
    call    tok_encode_bpe
    add     rsp, 8
    pop     rdx
    add     rbx, rdx
    sub     r12, rdx
    sub     r13, rdx
    ; append rax tokens, if they fit
    mov     rcx, [rel tok_cap]
    sub     rcx, [rel tok_n]
    cmp     rax, rcx
    ja      .over
    mov     rdi, [rel tok_buf]
    mov     rcx, [rel tok_n]
    lea     rdi, [rdi + rcx*4]
    add     [rel tok_n], rax
    lea     rsi, [rel piece_toks]
    mov     rcx, rax
    rep     movsd
    jmp     .chunk
.over:
    mov     byte [rel tok_over], 1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; generate: prefill tok_buf (reusing the cached prefix), decode, respond
; ----------------------------------------------------------------------------
generate:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, [rel tok_n]            ; prompt tokens
    mov     rbp, [rel tok_cap]          ; context

    ; room for at least one new token
    cmp     r12, rbp
    jb      .fits
    lea     rdi, [rel st_400]
    lea     rsi, [rel e_too_long]
    call    send_error
    jmp     .ret
.fits:
    mov     rax, rbp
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
    mov     [rel r_maxnew], rcx

    ; common prefix with the KV cache (at least the last prompt token is prefilled)
    mov     rsi, [rel tok_buf]
    mov     rdi, [rel kv_toks]
    mov     rcx, [rel kv_len]
    cmp     rcx, r12
    jbe     .lcp_n
    mov     rcx, r12
.lcp_n:
    xor     eax, eax
.lcp:
    cmp     rax, rcx
    jae     .lcp_done
    mov     edx, [rsi + rax*4]
    cmp     edx, [rdi + rax*4]
    jne     .lcp_done
    inc     rax
    jmp     .lcp
.lcp_done:
    cmp     rax, r12
    jb      .lcp_ok
    lea     rax, [r12 - 1]
.lcp_ok:
%ifdef QWEN35
    ; DeltaNet layers keep a recurrent state, not per-position K/V: it cannot
    ; be rewound, only extended. Reuse the cache only when the prompt starts
    ; with all of it; otherwise prefill from 0 (which clears the state).
    cmp     rax, [rel kv_len]
    je      .lcp_keep
    xor     eax, eax
.lcp_keep:
%endif
    mov     [rel r_cached], rax
    mov     [rel kv_len], rax
    mov     rbx, rax                    ; position

    ; Paged KV-cache (bare metal): give back the blocks past the reused
    ; prefix, then map the whole prompt before prefilling (a batched chunk
    ; writes K / V for many positions at once).
    mov     rdi, rbx
    call    kv_trim
    mov     rdi, r12
    call    kv_reserve
    test    rax, rax
    jns     .kv_ok
    mov     rdi, rbx                    ; release the partial reservation
    call    kv_trim
    lea     rdi, [rel st_503]
    lea     rsi, [rel e_kv_full]
    call    send_error
    jmp     .ret
.kv_ok:

    call    timer_ns
    mov     [rel t_start], rax
    ; prefill in slices, polling the network in between
.pf:
    mov     rsi, r12
    sub     rsi, rbx
    jz      .pf_done
    cmp     rsi, SLICE
    jbe     .pf_n
    mov     esi, SLICE
.pf_n:
    mov     r13, rsi
    ; record the tokens whose K/V this writes
    mov     rdx, [rel tok_buf]
    mov     rdi, [rel kv_toks]
    xor     ecx, ecx
.pf_cp:
    lea     rax, [rbx + rcx]
    mov     r8d, [rdx + rax*4]
    mov     [rdi + rax*4], r8d
    inc     rcx
    cmp     rcx, r13
    jb      .pf_cp
    mov     rdi, [rel tok_buf]
    lea     rdi, [rdi + rbx*4]
    mov     rsi, r13
    mov     rdx, rbx
    call    transformer_prefill
    add     rbx, r13
    mov     [rel kv_len], rbx
    call    net_poll
    call    check_reboot_key
    jmp     .pf
.pf_done:
    call    timer_ns
    mov     [rel t_prefill], rax

    ; reply state
    mov     qword [rel cb + B_LEN], 0
    mov     qword [rel rb + B_LEN], 0
    mov     dword [rel pend_n], 0
    mov     eax, [rel r_open_think]
    mov     [rel in_think], eax
    mov     [rel strip_nl], eax
    mov     dword [rel aborted], 0
    cmp     dword [rel r_proto], 0
    je      .sse
    test    eax, eax                    ; LLMP: the prompt opened <think>
    jz      .first
    lea     rsi, [rel s_think_on]
    mov     edx, 7
    call    llmp_out
    jmp     .first
.sse:
    cmp     dword [rel r_stream], 0
    je      .first
    lea     rdi, [rel hb]
    mov     qword [rdi + B_LEN], 0
    lea     rsi, [rel s_sse_head]
    call    b_cstr
    lea     rdi, [rel hb]
    call    b_send
    lea     rdi, [rel eb]
    mov     qword [rdi + B_LEN], 0
    lea     rsi, [rel chd]
    call    b_append
    lea     rdi, [rel eb]
    lea     rsi, [rel s_role_chunk]
    call    b_cstr
    lea     rdi, [rel eb]
    call    b_send

.first:
    call    pick_next_token
    mov     r14, rax                    ; next token
    xor     r15d, r15d                  ; generated
    lea     rax, [rel v_length]
    mov     [rel r_finish], rax
.dec:
    cmp     r14, [rel g_ctx + CTX_EOS_1]
    je      .stop
    cmp     r14, [rel g_ctx + CTX_EOS_2]
    je      .stop
    mov     rdi, r14
    call    emit_token
    inc     r15
    cmp     dword [rel r_proto], 0
    je      .tcp_alive
    mov     rdi, r15
    mov     rsi, [rel r_maxnew]
    call    llmp_alive                  ; polls, sends the new bytes
    jmp     .alive
.tcp_alive:
    call    tcp_is_open
.alive:
    test    eax, eax
    jz      .abort
    cmp     r15, [rel r_maxnew]
    jae     .dec_end
    mov     rsi, [rel kv_len]
    cmp     rsi, rbp
    jae     .dec_end
    lea     rdi, [rsi + 1]              ; back position kv_len with a KV block
    call    kv_reserve
    test    rax, rax
    js      .dec_end                    ; pool empty: finish_reason "length"
    mov     rdi, r14
    mov     rsi, [rel kv_len]
    mov     edx, 1
    call    transformer_forward
    mov     rax, [rel kv_len]
    mov     rdx, [rel kv_toks]
    mov     [rdx + rax*4], r14d
    inc     qword [rel kv_len]
    call    check_reboot_key
    call    pick_next_token
    mov     r14, rax
    jmp     .dec
.abort:
    mov     dword [rel aborted], 1
    jmp     .dec_end
.stop:
    lea     rax, [rel v_stop]
    mov     [rel r_finish], rax
.dec_end:
    call    flush_pending
    mov     [rel r_gen], r15
    call    timer_ns
    mov     [rel t_end], rax
    call    log_chat
    cmp     dword [rel r_proto], 0
    jne     .llmp_end
    cmp     dword [rel aborted], 0
    jne     .ret
    cmp     dword [rel r_stream], 0
    je      .whole

    ; stream: finish_reason, usage, [DONE]
    lea     rdi, [rel eb]
    mov     qword [rdi + B_LEN], 0
    lea     rsi, [rel chd]
    call    b_append
    lea     rdi, [rel eb]
    lea     rsi, [rel s_fin_a]
    call    b_cstr
    lea     rdi, [rel eb]
    mov     rsi, [rel r_finish]
    call    b_cstr
    lea     rdi, [rel eb]
    lea     rsi, [rel s_fin_b]
    call    b_cstr
    cmp     dword [rel r_usage], 0
    je      .done_ev
    lea     rdi, [rel eb]
    lea     rsi, [rel chd]
    call    b_append
    lea     rdi, [rel eb]
    sub     qword [rdi + B_LEN], 11     ; drop '{"index":0,' ...
    lea     rsi, [rel s_usage_chunk]    ; ... and close the choices as []
    call    b_cstr
    lea     rdi, [rel eb]
    call    b_usage
    lea     rdi, [rel eb]
    lea     rsi, [rel s_ev_end]
    call    b_cstr
.done_ev:
    lea     rdi, [rel eb]
    lea     rsi, [rel s_done]
    call    b_cstr
    lea     rdi, [rel eb]
    call    b_send
    jmp     .ret

.whole:
    lea     rdi, [rel resp]
    mov     qword [rdi + B_LEN], 0
    lea     rsi, [rel s_whole_a]
    call    b_cstr
    lea     rdi, [rel resp]
    lea     rsi, [rel model_id]
    call    b_cstr
    lea     rdi, [rel resp]
    lea     rsi, [rel s_whole_b]
    call    b_cstr
    lea     rdi, [rel resp]
    lea     rsi, [rel cb]
    call    b_append
    cmp     qword [rel rb + B_LEN], 0
    je      .no_reasoning
    lea     rdi, [rel resp]
    lea     rsi, [rel s_whole_r]
    call    b_cstr
    lea     rdi, [rel resp]
    lea     rsi, [rel rb]
    call    b_append
.no_reasoning:
    lea     rdi, [rel resp]
    lea     rsi, [rel s_whole_c]
    call    b_cstr
    lea     rdi, [rel resp]
    mov     rsi, [rel r_finish]
    call    b_cstr
    lea     rdi, [rel resp]
    lea     rsi, [rel s_whole_d]
    call    b_cstr
    lea     rdi, [rel resp]
    call    b_usage
    lea     rdi, [rel resp]
    lea     rsi, [rel s_whole_e]
    call    b_cstr
    lea     rdi, [rel st_200]
    lea     rsi, [rel resp]
    lea     rdx, [rel ct_json]
    call    send_body
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.llmp_end:
    ; END: finish code, then prompt / cached / generated tokens, prefill and
    ; decode ms
    sub     rsp, 32
    mov     rax, [rel tok_n]
    mov     [rsp], eax
    mov     rax, [rel r_cached]
    mov     [rsp + 4], eax
    mov     [rsp + 8], r15d
    mov     rax, [rel t_prefill]
    sub     rax, [rel t_start]
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    mov     [rsp + 12], eax
    mov     rax, [rel t_end]
    sub     rax, [rel t_prefill]
    xor     edx, edx
    div     rcx
    mov     [rsp + 16], eax
    mov     edi, 3                      ; cancelled
    cmp     dword [rel aborted], 0
    jne     .llmp_code
    xor     edi, edi                    ; stop
    lea     rax, [rel v_stop]
    cmp     [rel r_finish], rax
    je      .llmp_code
    mov     edi, 1                      ; length
.llmp_code:
    mov     rsi, rsp
    call    llmp_end
    add     rsp, 32
    jmp     .ret

; b_usage(builder rdi): "usage":{...} object body (after "usage":)
b_usage:
    push    rbx
    mov     rbx, rdi
    lea     rsi, [rel s_u_a]
    call    b_cstr
    mov     rdi, rbx
    mov     rsi, [rel tok_n]
    call    b_u64
    mov     rdi, rbx
    lea     rsi, [rel s_u_b]
    call    b_cstr
    mov     rdi, rbx
    mov     rsi, [rel r_gen]
    call    b_u64
    mov     rdi, rbx
    lea     rsi, [rel s_u_c]
    call    b_cstr
    mov     rdi, rbx
    mov     rsi, [rel tok_n]
    add     rsi, [rel r_gen]
    call    b_u64
    mov     rdi, rbx
    lea     rsi, [rel s_u_d]
    call    b_cstr
    mov     rdi, rbx
    mov     rsi, [rel r_cached]
    call    b_u64
    mov     rdi, rbx
    lea     rsi, [rel s_u_e]
    call    b_cstr
    pop     rbx
    ret

; log_chat: "[http] prompt N tok (cached C), prefill X ms, G tok in Y ms"
log_chat:
    sub     rsp, 8
    mov     edi, 1
    lea     rsi, [rel m_l1]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel tok_n]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel m_l2]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel r_cached]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel m_l3]
    call    write_cstr
    mov     rax, [rel t_prefill]
    sub     rax, [rel t_start]
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    mov     edi, 1
    mov     rsi, rax
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel m_l4]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel r_gen]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel m_l5]
    call    write_cstr
    mov     rax, [rel t_end]
    sub     rax, [rel t_prefill]
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    mov     edi, 1
    mov     rsi, rax
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel m_l6]
    cmp     dword [rel aborted], 0
    je      .p
    lea     rsi, [rel m_l6_abort]
.p:
    call    write_cstr
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; emit_token(id rdi): think markers switch the channel; token bytes go through
; the UTF-8 assembler (a character split over tokens waits for its rest)
; ----------------------------------------------------------------------------
emit_token:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
%ifdef QWEN35
    mov     eax, [rel g_ctx + CTX_TOK_THINK_START]
    cmp     rbx, rax
%else
    cmp     rbx, TOK_THINK_START
%endif
    jne     .not_ts
    call    flush_pending
    lea     rsi, [rel s_think_on]
    mov     edx, 7
    call    .marker
    mov     dword [rel in_think], 1
    mov     dword [rel strip_nl], 1
    jmp     .ret
.not_ts:
%ifdef QWEN35
    mov     eax, [rel g_ctx + CTX_TOK_THINK_END]
    cmp     rbx, rax
%else
    cmp     rbx, TOK_THINK_END
%endif
    jne     .bytes
    call    flush_pending
    lea     rsi, [rel s_think_off]
    mov     edx, 8
    call    .marker
    mov     dword [rel in_think], 0
    mov     dword [rel strip_nl], 1
    jmp     .ret
.bytes:
    lea     rax, [rel g_ctx]
    cmp     rbx, [rax + CTX_VOCAB_SIZE]
    jae     .ret
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rbx*4]
    mov     r12d, [rcx + rbx*4 + 4]
    sub     r12, rdx                    ; token length
    jz      .ret
    cmp     r12, TOK_BYTES_MAX
    jbe     .len_ok
    mov     r12d, TOK_BYTES_MAX
.len_ok:
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    add     rsi, rdx
    ; tbuf = pending bytes + token bytes
    lea     rdi, [rel tbuf]
    mov     ecx, [rel pend_n]
    mov     eax, [rel pend]
    mov     [rdi], eax
    add     rdi, rcx
    mov     rcx, r12
    rep     movsb
    mov     ecx, [rel pend_n]
    lea     rdx, [r12 + rcx]
    lea     rsi, [rel tbuf]
    lea     rdi, [rel pbuf]
    call    utf8_feed
    lea     rsi, [rel pbuf]
    mov     rdx, rax
    call    out_piece
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.marker:                                ; LLMP: think markers stay in the text
    cmp     dword [rel r_proto], 0
    jne     llmp_out
    ret

; flush_pending: an incomplete UTF-8 sequence left at a channel switch / end
; becomes U+FFFD
flush_pending:
    cmp     dword [rel pend_n], 0
    je      .ret
    mov     dword [rel pend_n], 0
    lea     rsi, [rel s_fffd]
    mov     edx, 3
    jmp     out_piece
.ret:
    ret

; uint64 utf8_feed(src rsi, n rdx, dst rdi) -> rax = bytes written to dst.
; Copies complete, valid UTF-8 sequences; an invalid byte becomes U+FFFD; an
; incomplete sequence at the end is kept in pend / pend_n.
utf8_feed:
    push    rbx
    mov     r8, rdi                     ; dst start
    lea     r9, [rsi + rdx]             ; src end
    mov     dword [rel pend_n], 0
.lp:
    cmp     rsi, r9
    jae     .done
    movzx   eax, byte [rsi]
    cmp     eax, 0x80
    jb      .one
    mov     r10d, 0x80                  ; second byte range [lo, hi]
    mov     r11d, 0xBF
    cmp     eax, 0xC2
    jb      .bad
    mov     ecx, 2
    cmp     eax, 0xDF
    jbe     .multi
    mov     ecx, 3
    cmp     eax, 0xE0
    jne     .not_e0
    mov     r10d, 0xA0
    jmp     .multi
.not_e0:
    cmp     eax, 0xED
    jne     .not_ed
    mov     r11d, 0x9F
    jmp     .multi
.not_ed:
    cmp     eax, 0xEF
    jbe     .multi
    mov     ecx, 4
    cmp     eax, 0xF0
    jne     .not_f0
    mov     r10d, 0x90
    jmp     .multi
.not_f0:
    cmp     eax, 0xF3
    jbe     .multi
    cmp     eax, 0xF4
    jne     .bad
    mov     r11d, 0x8F
.multi:
    mov     rdx, r9
    sub     rdx, rsi                    ; bytes available
    cmp     rdx, 2
    jb      .partial
    movzx   eax, byte [rsi + 1]
    cmp     eax, r10d
    jb      .bad
    cmp     eax, r11d
    ja      .bad
    mov     ebx, 2
.cont:
    cmp     ebx, ecx
    jae     .emit
    cmp     rbx, rdx
    jae     .partial
    movzx   eax, byte [rsi + rbx]
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .bad
    inc     ebx
    jmp     .cont
.emit:
    rep     movsb                       ; ecx bytes
    jmp     .lp
.one:
    movsb
    jmp     .lp
.bad:
    mov     byte [rdi], 0xEF
    mov     byte [rdi + 1], 0xBF
    mov     byte [rdi + 2], 0xBD
    add     rdi, 3
    inc     rsi
    jmp     .lp
.partial:
    ; rdx (< 4) valid leading bytes of a sequence that continues in the next token
    mov     [rel pend_n], edx
    lea     r10, [rel pend]
.pcp:
    test    rdx, rdx
    jz      .done
    mov     al, [rsi]
    mov     [r10], al
    inc     rsi
    inc     r10
    dec     rdx
    jmp     .pcp
.done:
    mov     rax, rdi
    sub     rax, r8
    pop     rbx
    ret

; out_piece(text rsi, len rdx): one SSE chunk, or append to content/reasoning
out_piece:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rsi
    mov     r12, rdx
    cmp     dword [rel strip_nl], 0
    je      .send
.strip:
    test    r12, r12
    jz      .ret
    cmp     byte [rbx], 10
    jne     .stripped
    inc     rbx
    dec     r12
    jmp     .strip
.stripped:
    mov     dword [rel strip_nl], 0
.send:
    test    r12, r12
    jz      .ret
    cmp     dword [rel r_proto], 0
    je      .http
    mov     rsi, rbx
    mov     rdx, r12
    call    llmp_out
    jmp     .ret
.http:
    cmp     dword [rel r_stream], 0
    je      .collect
    lea     rdi, [rel eb]
    mov     qword [rdi + B_LEN], 0
    lea     rsi, [rel chd]
    call    b_append
    lea     rdi, [rel eb]
    lea     rsi, [rel s_delta_c]
    cmp     dword [rel in_think], 0
    je      .field
    lea     rsi, [rel s_delta_r]
.field:
    call    b_cstr
    lea     rdi, [rel eb]
    mov     rsi, rbx
    mov     rdx, r12
    call    b_esc
    lea     rdi, [rel eb]
    lea     rsi, [rel s_delta_end]
    call    b_cstr
    lea     rdi, [rel eb]
    call    b_send
    jmp     .ret
.collect:
    lea     rdi, [rel cb]
    cmp     dword [rel in_think], 0
    je      .c
    lea     rdi, [rel rb]
.c:
    mov     rsi, rbx
    mov     rdx, r12
    call    b_esc
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Builders {base, len, cap}: writes past cap are dropped
; ============================================================================
; b_put(builder rdi, src rsi, n rdx)
b_put:
    mov     rax, [rdi + B_CAP]
    sub     rax, [rdi + B_LEN]
    cmp     rdx, rax
    jbe     .n
    mov     rdx, rax
.n:
    mov     rcx, rdx
    mov     r8, [rdi + B_BASE]
    add     r8, [rdi + B_LEN]
    add     [rdi + B_LEN], rdx
    mov     rdi, r8
    rep     movsb
    ret

; b_cstr(builder rdi, cstr rsi)
b_cstr:
    xor     edx, edx
.len:
    cmp     byte [rsi + rdx], 0
    je      b_put
    inc     rdx
    jmp     .len

; b_append(builder rdi, builder rsi): the contents of another builder
b_append:
    mov     rdx, [rsi + B_LEN]
    mov     rsi, [rsi + B_BASE]
    jmp     b_put

; b_u64(builder rdi, value rsi)
b_u64:
    sub     rsp, 40
    lea     r8, [rsp + 32]              ; digits grow down from here
    mov     rax, rsi
    mov     ecx, 10
.d:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     r8
    mov     [r8], dl
    test    rax, rax
    jnz     .d
    lea     rdx, [rsp + 32]
    sub     rdx, r8
    mov     rsi, r8
    call    b_put
    add     rsp, 40
    ret

; b_esc(builder rdi, src rsi, n rdx): JSON string escaping (UTF-8 passes through)
b_esc:
    mov     r8, [rdi + B_BASE]
    mov     r9, [rdi + B_LEN]
    mov     r10, [rdi + B_CAP]
    sub     r10, 6                      ; room for the longest escape
    lea     r11, [rsi + rdx]
.lp:
    cmp     rsi, r11
    jae     .done
    cmp     r9, r10
    ja      .done
    movzx   eax, byte [rsi]
    inc     rsi
    cmp     eax, '"'
    je      .bs
    cmp     eax, '\'
    je      .bs
    cmp     eax, 0x20
    jb      .ctl
    mov     [r8 + r9], al
    inc     r9
    jmp     .lp
.bs:
    mov     byte [r8 + r9], '\'
    mov     [r8 + r9 + 1], al
    add     r9, 2
    jmp     .lp
.ctl:
    mov     ecx, 'n'
    cmp     eax, 10
    je      .short
    mov     ecx, 't'
    cmp     eax, 9
    je      .short
    mov     ecx, 'r'
    cmp     eax, 13
    je      .short
    mov     dword [r8 + r9], '\u00'
    mov     ecx, eax
    shr     ecx, 4
    lea     rdx, [rel hexd]
    mov     cl, [rdx + rcx]
    mov     [r8 + r9 + 4], cl
    and     eax, 15
    mov     al, [rdx + rax]
    mov     [r8 + r9 + 5], al
    add     r9, 6
    jmp     .lp
.short:
    mov     byte [r8 + r9], '\'
    mov     [r8 + r9 + 1], cl
    add     r9, 2
    jmp     .lp
.done:
    mov     [rdi + B_LEN], r9
    ret

; b_send(builder rdi): send and empty
b_send:
    push    rbx
    mov     rbx, rdi
    mov     rsi, [rdi + B_LEN]
    test    rsi, rsi
    jz      .ret
    mov     rdi, [rdi + B_BASE]
    call    tcp_write
    mov     qword [rbx + B_LEN], 0
.ret:
    pop     rbx
    ret

; ============================================================================
; JSON (just enough to read a request): rsi = cursor, bounded by js_end
; ============================================================================
; js_ws: skip whitespace
js_ws:
    mov     rax, [rel js_end]
.lp:
    cmp     rsi, rax
    jae     .ret
    cmp     byte [rsi], ' '
    je      .s
    cmp     byte [rsi], 10
    je      .s
    cmp     byte [rsi], 13
    je      .s
    cmp     byte [rsi], 9
    jne     .ret
.s:
    inc     rsi
    jmp     .lp
.ret:
    ret

; js_skip_string: rsi at '"' -> after the closing quote; eax = 0 ok, 1 error
js_skip_string:
    mov     rdx, [rel js_end]
    inc     rsi
.lp:
    cmp     rsi, rdx
    jae     .err
    mov     al, [rsi]
    inc     rsi
    cmp     al, '\'
    jne     .q
    inc     rsi
    jmp     .lp
.q:
    cmp     al, '"'
    jne     .lp
    xor     eax, eax
    ret
.err:
    mov     eax, 1
    ret

; js_skip_value: rsi at a value (whitespace allowed) -> after it; eax = 0 / 1
js_skip_value:
    call    js_ws
    mov     rdx, [rel js_end]
    cmp     rsi, rdx
    jae     .err
    mov     al, [rsi]
    cmp     al, '"'
    je      js_skip_string
    cmp     al, '{'
    je      .nest
    cmp     al, '['
    je      .nest
    mov     r8, rsi
.lit:
    cmp     rsi, rdx
    jae     .lit_end
    mov     al, [rsi]
    cmp     al, ','
    je      .lit_end
    cmp     al, '}'
    je      .lit_end
    cmp     al, ']'
    je      .lit_end
    cmp     al, ' '
    jbe     .lit_end
    inc     rsi
    jmp     .lit
.lit_end:
    cmp     rsi, r8
    je      .err
    xor     eax, eax
    ret
.nest:
    xor     ecx, ecx                    ; depth
.n:
    mov     rdx, [rel js_end]
    cmp     rsi, rdx
    jae     .err
    mov     al, [rsi]
    cmp     al, '"'
    jne     .n_open
    call    js_skip_string
    test    eax, eax
    jnz     .err
    jmp     .n
.n_open:
    inc     rsi
    cmp     al, '{'
    je      .deeper
    cmp     al, '['
    je      .deeper
    cmp     al, '}'
    je      .up
    cmp     al, ']'
    je      .up
    jmp     .n
.deeper:
    inc     ecx
    jmp     .n
.up:
    dec     ecx
    jnz     .n
    xor     eax, eax
    ret
.err:
    mov     eax, 1
    ret

; int64 js_string(rsi at '"', dst rdi, cap rdx) -> rax = decoded bytes
; (written up to cap; the rest is parsed and dropped), -1 on error;
; rsi after the closing quote
js_string:
    push    rbx
    mov     r9, rdi                     ; dst start
    lea     r10, [rdi + rdx]            ; dst limit
    mov     r11, [rel js_end]
    inc     rsi
.lp:
    cmp     rsi, r11
    jae     .err
    movzx   eax, byte [rsi]
    inc     rsi
    cmp     eax, '"'
    je      .done
    cmp     eax, '\'
    je      .esc
    call    .put
    jmp     .lp
.esc:
    cmp     rsi, r11
    jae     .err
    movzx   eax, byte [rsi]
    inc     rsi
    cmp     eax, 'n'
    jne     .e1
    mov     eax, 10
    jmp     .put_lp
.e1:
    cmp     eax, 't'
    jne     .e2
    mov     eax, 9
    jmp     .put_lp
.e2:
    cmp     eax, 'r'
    jne     .e3
    mov     eax, 13
    jmp     .put_lp
.e3:
    cmp     eax, 'b'
    jne     .e4
    mov     eax, 8
    jmp     .put_lp
.e4:
    cmp     eax, 'f'
    jne     .e5
    mov     eax, 12
    jmp     .put_lp
.e5:
    cmp     eax, 'u'
    je      .uni
    cmp     eax, '"'
    je      .put_lp
    cmp     eax, '\'
    je      .put_lp
    cmp     eax, '/'
    je      .put_lp
    jmp     .err
.put_lp:
    call    .put
    jmp     .lp
.uni:
    call    .hex4
    jc      .err
    mov     ebx, eax                    ; code point
    mov     ecx, eax
    and     ecx, 0xFC00
    cmp     ecx, 0xDC00
    je      .repl                       ; lone low surrogate
    cmp     ecx, 0xD800
    jne     .cp
    ; high surrogate: a "\uDC00-DFFF" must follow
    lea     rax, [rsi + 6]
    cmp     rax, r11
    ja      .repl
    cmp     word [rsi], 0x755C          ; "\u"
    jne     .repl
    add     rsi, 2
    call    .hex4
    jc      .err
    mov     ecx, eax
    and     ecx, 0xFC00
    cmp     ecx, 0xDC00
    jne     .repl_both
    sub     ebx, 0xD800
    shl     ebx, 10
    sub     eax, 0xDC00
    add     ebx, eax
    add     ebx, 0x10000
    jmp     .cp
.repl_both:
    ; the second escape was not a low surrogate: U+FFFD for the first, keep it
    push    rax
    mov     ebx, 0xFFFD
    call    .utf8
    pop     rbx
    mov     ecx, ebx
    and     ecx, 0xF800
    cmp     ecx, 0xD800
    jne     .cp
.repl:
    mov     ebx, 0xFFFD
.cp:
    call    .utf8
    jmp     .lp
.done:
    mov     rax, rdi
    sub     rax, r9
    pop     rbx
    ret
.err:
    mov     rax, -1
    pop     rbx
    ret
; .put: al -> dst (if room)
.put:
    cmp     rdi, r10
    jae     .put_ret
    mov     [rdi], al
    inc     rdi
.put_ret:
    ret
; .utf8: code point ebx -> dst
.utf8:
    cmp     ebx, 0x80
    jae     .u2
    mov     eax, ebx
    jmp     .put
.u2:
    cmp     ebx, 0x800
    jae     .u3
    mov     eax, ebx
    shr     eax, 6
    or      eax, 0xC0
    call    .put
    jmp     .tail1
.u3:
    cmp     ebx, 0x10000
    jae     .u4
    mov     eax, ebx
    shr     eax, 12
    or      eax, 0xE0
    call    .put
    jmp     .tail2
.u4:
    mov     eax, ebx
    shr     eax, 18
    or      eax, 0xF0
    call    .put
    mov     eax, ebx
    shr     eax, 12
    and     eax, 0x3F
    or      eax, 0x80
    call    .put
.tail2:
    mov     eax, ebx
    shr     eax, 6
    and     eax, 0x3F
    or      eax, 0x80
    call    .put
.tail1:
    mov     eax, ebx
    and     eax, 0x3F
    or      eax, 0x80
    jmp     .put
; .hex4: 4 hex digits at rsi -> eax, rsi += 4; CF on error
.hex4:
    lea     rax, [rsi + 4]
    cmp     rax, r11
    ja      .hex_err
    xor     eax, eax
    mov     ecx, 4
.hx:
    movzx   edx, byte [rsi]
    inc     rsi
    shl     eax, 4
    cmp     edx, '0'
    jb      .hex_err
    cmp     edx, '9'
    jbe     .hd
    or      edx, 0x20
    cmp     edx, 'a'
    jb      .hex_err
    cmp     edx, 'f'
    ja      .hex_err
    sub     edx, 'a' - 10
    jmp     .hadd
.hd:
    sub     edx, '0'
.hadd:
    or      eax, edx
    dec     ecx
    jnz     .hx
    clc
    ret
.hex_err:
    stc
    ret

; uint64 js_find(object rsi, key cstr rdi) -> rax = the key's value (after
; whitespace), 0 if absent or malformed. Keys longer than 63 bytes never match.
js_find:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12, rdi
    call    js_ws
    cmp     rsi, [rel js_end]
    jae     .none
    cmp     byte [rsi], '{'
    jne     .none
    inc     rsi
.pair:
    call    js_ws
    cmp     rsi, [rel js_end]
    jae     .none
    cmp     byte [rsi], '"'
    jne     .none
    lea     rdi, [rel key_buf]
    mov     edx, 63
    call    js_string
    test    rax, rax
    js      .none
    lea     rcx, [rel key_buf]
    mov     byte [rcx + rax], 0
    call    js_ws
    cmp     rsi, [rel js_end]
    jae     .none
    cmp     byte [rsi], ':'
    jne     .none
    inc     rsi
    call    js_ws
    lea     rdi, [rel key_buf]
    mov     rbx, rsi
    mov     rsi, r12
    call    cstr_eq
    mov     rsi, rbx
    test    eax, eax
    jnz     .found
    call    js_skip_value
    test    eax, eax
    jnz     .none
    call    js_ws
    cmp     rsi, [rel js_end]
    jae     .none
    cmp     byte [rsi], ','
    jne     .none
    inc     rsi
    jmp     .pair
.found:
    mov     rax, rsi
    jmp     .ret
.none:
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; int js_bool(rsi) -> eax = 1 true, 0 false, -1 other
js_bool:
    mov     rdx, [rel js_end]
    lea     rax, [rsi + 4]
    cmp     rax, rdx
    ja      .no
    cmp     dword [rsi], 'true'
    je      .t
    lea     rax, [rsi + 5]
    cmp     rax, rdx
    ja      .no
    cmp     dword [rsi], 'fals'
    jne     .no
    cmp     byte [rsi + 4], 'e'
    jne     .no
    xor     eax, eax
    ret
.t:
    mov     eax, 1
    ret
.no:
    mov     eax, -1
    ret

; uint64 js_uint(rsi) -> rax (-1 if not a non-negative integer)
js_uint:
    mov     rdx, [rel js_end]
    xor     eax, eax
    mov     r8, rsi
.d:
    cmp     rsi, rdx
    jae     .end
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .end
    imul    rax, rax, 10
    add     rax, rcx
    inc     rsi
    jmp     .d
.end:
    cmp     rsi, r8
    jne     .ret
    mov     rax, -1
.ret:
    ret

; int cstr_eq(a rdi, b rsi) -> eax = 1 if equal
cstr_eq:
    xor     ecx, ecx
.lp:
    mov     al, [rdi + rcx]
    cmp     al, [rsi + rcx]
    jne     .no
    test    al, al
    jz      .yes
    inc     rcx
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; uint64 cstr_len(rdi)
cstr_len:
    xor     eax, eax
.lp:
    cmp     byte [rdi + rax], 0
    je      .ret
    inc     rax
    jmp     .lp
.ret:
    ret

; ============================================================================
section .rodata
hexd:           db "0123456789abcdef"
s_fffd:         db 0xEF, 0xBF, 0xBD
s_think_on:     db "<think>"
s_think_off:    db "</think>"
h_clen:         db "content-length:"

p_models:       db "/v1/models", 0
p_chat:         db "/v1/chat/completions", 0
p_health:       db "/health", 0
p_root:         db "/", 0

st_200:         db "200 OK", 0
st_400:         db "400 Bad Request", 0
st_404:         db "404 Not Found", 0
st_405:         db "405 Method Not Allowed", 0
st_413:         db "413 Payload Too Large", 0
st_503:         db "503 Service Unavailable", 0

s_http11:       db "HTTP/1.1 ", 0
s_ctype:        db 13, 10, "Content-Type: ", 0
s_clen:         db 13, 10, "Content-Length: ", 0
s_close:        db 13, 10, "Connection: close", 13, 10, 13, 10, 0
ct_json:        db "application/json", 0
ct_text:        db "text/plain", 0
s_ok:           db "ok", 10, 0
s_sse_head:     db "HTTP/1.1 200 OK", 13, 10
                db "Content-Type: text/event-stream", 13, 10
                db "Cache-Control: no-cache", 13, 10
                db "Connection: close", 13, 10, 13, 10, 0

s_models_a:     db '{"object":"list","data":[{"id":"', 0
s_models_b:     db '","object":"model","created":0,"owned_by":"llm.asm"}]}', 0

s_err_a:        db '{"error":{"message":"', 0
s_err_b:        db '","type":"invalid_request_error"}}', 0

s_chunk_a:      db 'data: {"id":"chatcmpl-llmasm","object":"chat.completion.chunk","created":0,"model":"', 0
s_chunk_b:      db '","choices":[{"index":0,', 0
s_role_chunk:   db '"delta":{"role":"assistant","content":""},"finish_reason":null}]}', 10, 10, 0
s_delta_c:      db '"delta":{"content":"', 0
s_delta_r:      db '"delta":{"reasoning_content":"', 0
s_delta_end:    db '"},"finish_reason":null}]}', 10, 10, 0
s_fin_a:        db '"delta":{},"finish_reason":"', 0
s_fin_b:        db '"}]}', 10, 10, 0
s_usage_chunk:  db '],"usage":', 0
s_ev_end:       db '}', 10, 10, 0
s_done:         db 'data: [DONE]', 10, 10, 0

s_whole_a:      db '{"id":"chatcmpl-llmasm","object":"chat.completion","created":0,"model":"', 0
s_whole_b:      db '","choices":[{"index":0,"message":{"role":"assistant","content":"', 0
s_whole_r:      db '","reasoning_content":"', 0
s_whole_c:      db '"},"finish_reason":"', 0
s_whole_d:      db '"}],"usage":', 0
s_whole_e:      db '}', 0

s_u_a:          db '{"prompt_tokens":', 0
s_u_b:          db ',"completion_tokens":', 0
s_u_c:          db ',"total_tokens":', 0
s_u_d:          db ',"prompt_tokens_details":{"cached_tokens":', 0
s_u_e:          db '}}', 0

v_stop:         db "stop", 0
v_length:       db "length", 0
v_system:       db "system", 0
v_developer:    db "developer", 0
v_user:         db "user", 0
v_assistant:    db "assistant", 0

k_messages:     db "messages", 0
k_role:         db "role", 0
k_content:      db "content", 0
k_text:         db "text", 0
k_stream:       db "stream", 0
k_stream_options: db "stream_options", 0
k_include_usage: db "include_usage", 0
k_ctk:          db "chat_template_kwargs", 0
k_enable_thinking: db "enable_thinking", 0
k_max_tokens:   db "max_tokens", 0
k_max_completion_tokens: db "max_completion_tokens", 0
k_temperature:  db "temperature", 0

e_too_large:    db "request too large (1 MiB max)", 0
e_method:       db "only GET and POST", 0
e_not_found:    db "not found: POST /v1/chat/completions, GET /v1/models", 0
e_messages:     db "messages is required", 0
e_bad_messages: db "messages: malformed JSON or no system/user/assistant message", 0
e_kv_full:      db "the KV-cache block pool is full (boot with a smaller ctx= or fewer sessions)", 0
e_too_long:     db "the prompt does not fit the context (boot with a larger ctx=; the model header caps it: export with --max-seq-len)", 0

m_ready1:       db "[http] OpenAI-compatible API on port ", 0
m_ready2:       db ": POST /v1/chat/completions, GET /v1/models (model ", 0
m_ready3:       db ", context ", 0
m_ready4:       db " tokens)", 10, 0
m_oom:          db "[http] out of memory for the request buffers", 10, 0
m_get_models:   db "[http] GET /v1/models", 10, 0
m_post_chat:    db "[http] POST /v1/chat/completions", 10, 0
m_error:        db "[http] error: ", 0
m_nl:           db 10, 0
m_l1:           db "[http] prompt ", 0
m_l2:           db " tok (cached ", 0
m_l3:           db "), prefill ", 0
m_l4:           db " ms, ", 0
m_l5:           db " tok in ", 0
m_l6:           db " ms", 10, 0
m_l6_abort:     db " ms, client gone", 10, 0

; ============================================================================
section .bss
alignb 8
req_buf:        resq 1
req_len:        resq 1
dec_buf:        resq 1
tok_buf:        resq 1
tok_n:          resq 1
tok_cap:        resq 1
kv_toks:        resq 1
kv_len:         resq 1
js_end:         resq 1
r_maxnew:       resq 1
r_cached:       resq 1
r_gen:          resq 1
r_finish:       resq 1
t_start:        resq 1
t_prefill:      resq 1
t_end:          resq 1
cb:             resq 3                  ; content (non-streamed reply)
rb:             resq 3                  ; reasoning (non-streamed reply)
resp:           resq 3                  ; whole non-streamed response body
eb:             resq 3                  ; one SSE event / error body
hb:             resq 3                  ; response headers
chd:            resq 3                  ; SSE chunk prefix with the model id
r_proto:        resd 1                  ; 1 = the request came over LLMP
r_stream:       resd 1
r_usage:        resd 1
r_think:        resd 1
r_open_think:   resd 1
saved_temp:     resd 1
pend:           resd 1                  ; incomplete UTF-8 sequence (<= 3 bytes)
pend_n:         resd 1
in_think:       resd 1
strip_nl:       resd 1
aborted:        resd 1
tok_over:       resb 1
alignb 8
model_id:       resb 32
key_buf:        resb 64
role_buf:       resb 16
hb_buf:         resb 512
ch_buf:         resb 256
tbuf:           resb TOK_BYTES_MAX + 8
pbuf:           resb 3 * (TOK_BYTES_MAX + 8)
alignb 4
piece_toks:     resd PIECE_MAX
