; ============================================================================
; os/llmp.asm — LLMP: a minimal datagram protocol for remote inference (UDP)
;
; An experiment next to HTTP (net=http serves both): what transport does
; remote inference need if we start from the task, not from TCP? The answer
; tried here: no connection, no stream, no congestion window. A request is an
; id; its reply is a byte string that only grows (the generated text), and the
; server keeps all of it, so the client can lose packets, go silent, or come
; back from another address and continue from any offset.
;
; Port: port= + 1 (default 7778). All fields little-endian. Header, 32 bytes:
;
;   0  u8  type        8  u32 aux
;   1  u8  version 2   12 u16 credit  (S->C: requests the server would take now)
;   2  u16 code        14 u16 0
;   4  u32 off         16 id[16]      (chosen by the client, names the request)
;   32 ..  data        (at most DATA_MAX bytes)
;
; The id is opaque to the server: 128 random bits, or a keyed hash of the body
; and a seed, for a client that wants a retry after a crash to find its reply.
; It is also the capability: whoever sends the current id is the peer.
;
;   REQ    C->S  off = byte offset of data in the body, aux = body length.
;                The body is the JSON of POST /v1/chat/completions (stream is
;                ignored). Fragments are taken in order only (off == received).
;   RACK   S->C  off = body bytes received. off == aux of REQ: running.
;   OUT    S->C  data = reply bytes [off, off + len), aux = reply length now.
;                Sent from the client's last ACK on, up to BURST packets, when
;                the reply grew or RTO passed: a lost OUT is repaired by the
;                next one (state sync, as in Mosh), not by a timer per packet.
;   ACK    C->S  off = reply bytes the client has (contiguous); code bit 0 =
;                END seen. off may go back (a new client resuming at 0).
;                A client sends one per OUT and every second while waiting:
;                LEASE without one from the client aborts the generation.
;   END    S->C  off = final reply length, code = finish (0 stop, 1 length,
;                2 error, 3 cancelled, 4 client gone), data = u32 prompt
;                tokens, cached tokens, generated tokens, prefill ms, decode ms,
;                then the error text for code 2. Repeated every RTO until an
;                ACK with bit 0 and off == final length.
;   CANCEL C->S  stop the request (END code 3).
;   BUSY   S->C  another request has the one slot (code 0), or the body is too
;                large (code 1). aux = retry in ms: the server's estimate of
;                when the slot frees (tokens left x the current decode time).
;                Nothing is queued: the client retries then (credit says the
;                same on every packet, so a gateway sends only when it is 1).
;
; A REQ with the id of the current or last request never starts it again: it
; gets RACK, and the reply (from the offset of the next ACK) - so a resend
; is harmless, and a client that lost everything resumes with the same id.
; The peer (IP, port, MAC) is whoever last sent a packet with the current id.
;
; Not here (trusted VPC, one gateway in front): authentication, encryption,
; address validation (a spoofed REQ starts real compute), a queue.
; ============================================================================

bits 64
default rel

%define T_REQ       1
%define T_RACK      2
%define T_OUT       3
%define T_ACK       4
%define T_END       5
%define T_CANCEL    6
%define T_BUSY      7

%define VER         2
%define HDR         32
%define DATA_MAX    1400
%define BURST       8
%define IN_MAX      (1 << 20)
%define OUT_MAX     (1 << 20)
%define ERR_MAX     200
%define RTO_NS      200000000
%define LEASE_NS    10000000000

%define P_IDLE      0
%define P_RECV      1                   ; receiving the body
%define P_READY     2                   ; body complete, waiting for http_serve
%define P_RUN       3                   ; generating
%define P_DONE      4                   ; finished: slot free, reply kept

%define E_ERROR     2
%define E_CANCEL    3
%define E_GONE      4

; peer: {ip u32, port u16 (network order), mac[6]}
%define PEER_SZ     12

extern udp_send
extern timer_ns
extern net_poll
extern sys_mmap_anon
extern g_net_port
extern write_cstr
extern write_u64

global g_llmp_port_be
global llmp_init
global llmp_input
global llmp_tick
global llmp_take
global llmp_out
global llmp_alive
global llmp_end
global llmp_error
global llmp_finish

section .text

; ----------------------------------------------------------------------------
; llmp_init: buffers, port (port= + 1), banner. Without memory LLMP stays off.
; ----------------------------------------------------------------------------
llmp_init:
    sub     rsp, 8
    mov     edi, IN_MAX
    call    sys_mmap_anon
    cmp     rax, -1
    je      .ret
    mov     [rel in_buf], rax
    mov     edi, OUT_MAX
    call    sys_mmap_anon
    cmp     rax, -1
    je      .ret
    mov     [rel out_buf], rax
    mov     eax, [rel g_net_port]
    inc     eax
    mov     [rel llmp_port], eax
    xchg    al, ah
    mov     [rel g_llmp_port_be], ax
    mov     edi, 1
    lea     rsi, [rel m_ready]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel llmp_port]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel m_ready2]
    call    write_cstr
.ret:
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; llmp_input(data rdi, len esi, src ip edx, src port ecx (network order),
;            src mac r8) - from net.asm (inside net_poll)
; ----------------------------------------------------------------------------
llmp_input:
    cmp     esi, HDR
    jb      .ret
    cmp     byte [rdi + 1], VER
    jne     .ret
    push    rbx
    push    r12
    push    r13
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12d, esi
    mov     [rel src_peer], edx
    mov     [rel src_peer + 4], cx
    mov     eax, [r8]
    mov     [rel src_peer + 6], eax
    mov     ax, [r8 + 4]
    mov     [rel src_peer + 10], ax
    call    timer_ns
    mov     r15, rax                    ; now
    lea     r13, [rbx + 16]             ; id
    movzx   eax, byte [rbx]
    cmp     eax, T_REQ
    je      .req
    cmp     eax, T_ACK
    je      .ack
    cmp     eax, T_CANCEL
    je      .cancel
    jmp     .done

.req:
    mov     eax, [rel phase]
    cmp     eax, P_IDLE
    je      .new
    call    id_is_cur
    je      .same
    cmp     dword [rel phase], P_DONE
    je      .new
    xor     esi, esi                    ; the slot is taken
    jmp     .busy
.new:
    mov     eax, [rbx + 8]              ; body length
    test    eax, eax
    jz      .too_large
    cmp     eax, IN_MAX
    ja      .too_large
    mov     [rel in_total], eax
    mov     rax, [r13]
    mov     [rel cur_id], rax
    mov     rax, [r13 + 8]
    mov     [rel cur_id + 8], rax
    xor     eax, eax
    mov     [rel in_len], eax
    mov     [rel out_len], eax
    mov     [rel acked], eax
    mov     [rel sent_hi], eax
    mov     [rel err_len], eax
    mov     [rel last_tx], rax
    mov     [rel flags], eax            ; end_new, end_acked, cancel, gone
    mov     [rel tok_ns], rax
    mov     dword [rel phase], P_RECV
.same:
    call    adopt_peer
    mov     [rel last_heard], r15
    cmp     dword [rel phase], P_RECV
    jne     .rack
    mov     eax, [rbx + 4]                  ; off
    cmp     eax, [rel in_len]
    jne     .rack                       ; out of order: RACK says where we are
    lea     ecx, [r12d - HDR]
    mov     edx, [rel in_total]
    sub     edx, [rel in_len]
    cmp     ecx, edx
    jbe     .n
    mov     ecx, edx
.n:
    mov     rdi, [rel in_buf]
    mov     eax, [rel in_len]
    add     rdi, rax
    lea     rsi, [rbx + HDR]
    add     [rel in_len], ecx
    rep     movsb
    mov     eax, [rel in_len]
    cmp     eax, [rel in_total]
    jne     .rack
    mov     dword [rel phase], P_READY
.rack:
    mov     edi, T_RACK
    xor     esi, esi
    lea     rdx, [rel cur_id]
    mov     ecx, [rel in_len]
    mov     r8d, [rel in_total]
    call    pkt_hdr
    lea     rdi, [rel peer]
    mov     esi, HDR
    call    pkt_send
    jmp     .done
.too_large:
    mov     esi, 1
.busy:
    push    rsi
    sub     rsp, 8
    call    retry_ms
    add     rsp, 8
    pop     rsi
    mov     r8d, eax
    mov     edi, T_BUSY
    mov     rdx, r13
    xor     ecx, ecx
    call    pkt_hdr
    lea     rdi, [rel src_peer]
    mov     esi, HDR
    call    pkt_send
    jmp     .done

.ack:
    call    id_is_cur
    jne     .done
    cmp     dword [rel phase], P_IDLE
    je      .done
    call    adopt_peer
    mov     [rel last_heard], r15
    mov     eax, [rbx + 4]                  ; off
    cmp     eax, [rel out_len]
    ja      .done
    mov     ecx, [rel acked]
    mov     [rel acked], eax
    test    byte [rbx + 2], 1
    jz      .ack_no_end
    cmp     dword [rel phase], P_DONE
    jne     .done
    cmp     eax, [rel out_len]
    jne     .done
    mov     byte [rel end_acked], 1
    jmp     .done
.ack_no_end:
    mov     byte [rel end_acked], 0     ; (again) someone without the END
    cmp     eax, ecx
    jb      .kick                       ; went back: a client resuming
    cmp     dword [rel phase], P_DONE
    jne     .done
.kick:
    mov     qword [rel last_tx], 0      ; due now
    jmp     .done

.cancel:
    call    id_is_cur
    jne     .done
    call    adopt_peer
    mov     [rel last_heard], r15
    mov     eax, [rel phase]
    cmp     eax, P_RUN
    je      .cancel_run
    cmp     eax, P_RECV
    je      .cancel_now
    cmp     eax, P_READY
    jne     .done                       ; DONE: END is already on its way
.cancel_now:
    mov     edi, E_CANCEL
    lea     rsi, [rel zero_usage]
    call    finish
    jmp     .done
.cancel_run:
    mov     byte [rel cancel], 1

.done:
    add     rsp, 8
    pop     r15
    pop     r13
    pop     r12
    pop     rbx
.ret:
    ret

; id_is_cur: ZF = the id at r13 is the current request's
id_is_cur:
    mov     rax, [r13]
    cmp     rax, [rel cur_id]
    jne     .ret
    mov     rax, [r13 + 8]
    cmp     rax, [rel cur_id + 8]
.ret:
    ret

; retry_ms -> eax: when the slot is expected to free, 20 .. 10000 ms
retry_ms:
    mov     eax, 1000                   ; not decoding yet: no estimate
    cmp     dword [rel phase], P_RUN
    jne     .ret
    mov     rax, [rel tok_ns]
    test    rax, rax
    jz      .unknown
    mov     ecx, [rel tok_left]
    imul    rax, rcx
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    cmp     eax, 20
    jae     .hi
    mov     eax, 20
.hi:
    cmp     eax, 10000
    jbe     .ret
    mov     eax, 10000
.ret:
    ret
.unknown:
    mov     eax, 1000
    ret

; adopt_peer: peer = src_peer (whoever sent the last packet of this request)
adopt_peer:
    mov     rax, [rel src_peer]
    mov     [rel peer], rax
    mov     eax, [rel src_peer + 8]
    mov     [rel peer + 8], eax
    ret

; ----------------------------------------------------------------------------
; llmp_tick: from net_poll - retransmissions, END, an abandoned upload
; ----------------------------------------------------------------------------
llmp_tick:
    cmp     dword [rel phase], P_RECV
    jne     pump
    sub     rsp, 8
    call    timer_ns
    add     rsp, 8
    sub     rax, [rel last_heard]
    cmp     rax, [rel lease_ns]
    jb      .ret
    mov     dword [rel end_code], E_GONE
    mov     dword [rel phase], P_DONE
    mov     byte [rel end_acked], 1
.ret:
    ret

; ----------------------------------------------------------------------------
; pump: send the reply from the last ACK on (when it grew, or after RTO), and
; END once finished
; ----------------------------------------------------------------------------
pump:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     eax, [rel phase]
    cmp     eax, P_RUN
    je      .go
    cmp     eax, P_DONE
    jne     .ret
    cmp     byte [rel end_acked], 0
    jne     .ret
.go:
    call    timer_ns
    mov     r13, rax
    cmp     dword [rel phase], P_DONE
    jne     .alive
    mov     rax, r13
    sub     rax, [rel last_heard]
    cmp     rax, [rel lease_ns]
    jb      .alive
    mov     byte [rel end_acked], 1     ; nobody listens: stop sending
    jmp     .ret
.alive:
    xor     r14d, r14d                  ; sent OUT
    mov     eax, [rel out_len]
    cmp     eax, [rel acked]
    jbe     .end
    cmp     eax, [rel sent_hi]
    ja      .send
    mov     rax, r13
    sub     rax, [rel last_tx]
    cmp     rax, RTO_NS
    jb      .end
.send:
    mov     ebx, [rel acked]
    mov     r12d, BURST
.chunk:
    mov     eax, [rel out_len]
    sub     eax, ebx
    jz      .sent
    cmp     eax, DATA_MAX
    jbe     .cn
    mov     eax, DATA_MAX
.cn:
    mov     [rsp], eax
    mov     edi, T_OUT
    xor     esi, esi
    lea     rdx, [rel cur_id]
    mov     ecx, ebx
    mov     r8d, [rel out_len]
    call    pkt_hdr
    mov     ecx, [rsp]
    mov     rsi, [rel out_buf]
    add     rsi, rbx
    rep     movsb
    lea     rdi, [rel peer]
    mov     esi, [rsp]
    add     esi, HDR
    call    pkt_send
    add     ebx, [rsp]
    dec     r12d
    jnz     .chunk
.sent:
    mov     eax, [rel out_len]
    mov     [rel sent_hi], eax
    mov     [rel last_tx], r13
    mov     r14d, 1
.end:
    cmp     dword [rel phase], P_DONE
    jne     .ret
    cmp     byte [rel end_new], 0
    jne     .send_end
    test    r14d, r14d
    jnz     .send_end
    mov     rax, r13
    sub     rax, [rel last_tx]
    cmp     rax, RTO_NS
    jb      .ret
.send_end:
    mov     byte [rel end_new], 0
    mov     edi, T_END
    mov     esi, [rel end_code]
    lea     rdx, [rel cur_id]
    mov     ecx, [rel out_len]
    xor     r8d, r8d
    call    pkt_hdr
    lea     rsi, [rel usage]
    mov     ecx, 20
    rep     movsb
    lea     rsi, [rel err_msg]
    mov     ecx, [rel err_len]
    rep     movsb
    lea     rdi, [rel peer]
    mov     esi, [rel err_len]
    add     esi, HDR + 20
    call    pkt_send
    mov     [rel last_tx], r13
.ret:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pkt_hdr(type edi, code esi, id ptr rdx, off ecx, aux r8d) -> rdi = pkt + HDR
pkt_hdr:
    lea     rax, [rel pkt]
    mov     [rax], dil
    mov     byte [rax + 1], VER
    mov     [rax + 2], si
    mov     [rax + 4], ecx
    mov     [rax + 8], r8d
    xor     ecx, ecx                    ; credit: 1 when the slot is free
    cmp     dword [rel phase], P_IDLE
    je      .free
    cmp     dword [rel phase], P_DONE
    jne     .credit
.free:
    inc     ecx
.credit:
    mov     [rax + 12], ecx             ; credit, 0
    mov     rcx, [rdx]
    mov     [rax + 16], rcx
    mov     rcx, [rdx + 8]
    mov     [rax + 24], rcx
    lea     rdi, [rax + HDR]
    ret

; pkt_send(peer rdi, len esi)
pkt_send:
    mov     edx, esi
    lea     rsi, [rel pkt]
    jmp     udp_send

; ----------------------------------------------------------------------------
; http.asm side
; ----------------------------------------------------------------------------
; llmp_take() -> rax = request body or 0, rdx = its length; the request runs
llmp_take:
    xor     eax, eax
    cmp     dword [rel phase], P_READY
    jne     .ret
    mov     dword [rel phase], P_RUN
    mov     rax, [rel in_buf]
    mov     edx, [rel in_total]
.ret:
    ret

; llmp_out(text rsi, len rdx): append to the reply (past OUT_MAX: dropped)
llmp_out:
    mov     eax, OUT_MAX
    sub     eax, [rel out_len]
    cmp     rdx, rax
    jbe     .n
    mov     edx, eax
.n:
    mov     rdi, [rel out_buf]
    mov     eax, [rel out_len]
    add     rdi, rax
    add     [rel out_len], edx
    mov     ecx, edx
    rep     movsb
    ret

; int llmp_alive(generated rdi, max new rsi) -> eax = 0 when the client
; cancelled or went silent. Polls the network and sends what is new: call once
; per generated token. The counts feed BUSY's retry estimate.
llmp_alive:
    sub     rsp, 8
    mov     rax, rsi
    sub     rax, rdi
    mov     [rel tok_left], eax
    mov     [rsp], rdi
    call    timer_ns
    mov     rdi, [rsp]
    cmp     rdi, 1
    ja      .rate
    mov     [rel t_tok1], rax           ; first token: start the clock
    jmp     .poll
.rate:
    sub     rax, [rel t_tok1]
    dec     rdi
    xor     edx, edx
    div     rdi
    mov     [rel tok_ns], rax           ; mean ns per token so far
.poll:
    call    net_poll
    call    pump
    xor     eax, eax
    cmp     byte [rel cancel], 0
    jne     .ret
    call    timer_ns
    sub     rax, [rel last_heard]
    cmp     rax, [rel lease_ns]
    jae     .gone
    mov     eax, 1
    jmp     .ret
.gone:
    mov     byte [rel gone], 1
    xor     eax, eax
.ret:
    add     rsp, 8
    ret

; llmp_end(finish edi, usage rsi: 5 x u32) - generation over (cancelled: the
; caller passes 3; a client that went silent turns it into 4)
llmp_end:
    cmp     byte [rel gone], 0
    je      finish
    mov     edi, E_GONE
; finish(code edi, usage rsi): reply complete, END goes out
finish:
    mov     [rel end_code], edi
    lea     rdi, [rel usage]
    mov     ecx, 20
    rep     movsb
    mov     dword [rel phase], P_DONE
    mov     byte [rel end_new], 1
    jmp     pump

; llmp_error(message cstr rsi): the request failed (END code 2 with the text)
llmp_error:
    cmp     dword [rel phase], P_RUN
    jne     .ret
    lea     rdi, [rel err_msg]
    xor     ecx, ecx
.cp:
    mov     al, [rsi + rcx]
    test    al, al
    jz      .cp_end
    mov     [rdi + rcx], al
    inc     ecx
    cmp     ecx, ERR_MAX
    jb      .cp
.cp_end:
    mov     [rel err_len], ecx
    mov     edi, E_ERROR
    lea     rsi, [rel zero_usage]
    jmp     finish
.ret:
    ret

; llmp_finish: after http_chat - a request that ended without END gets one
llmp_finish:
    lea     rsi, [rel m_internal]
    jmp     llmp_error

section .data
lease_ns:       dq LEASE_NS
m_ready:        db "[llmp] UDP port ", 0
m_ready2:       db " (LLMP v1, one request at a time)", 10, 0
m_internal:     db "internal error", 0
alignb 4
zero_usage:     dd 0, 0, 0, 0, 0

section .bss
alignb 8
in_buf:         resq 1
out_buf:        resq 1
last_heard:     resq 1
last_tx:        resq 1
cur_id:         resq 2
tok_ns:         resq 1
t_tok1:         resq 1
tok_left:       resd 1
src_peer:       resb PEER_SZ
peer:           resb PEER_SZ
phase:          resd 1
in_len:         resd 1
in_total:       resd 1
out_len:        resd 1
acked:          resd 1
sent_hi:        resd 1
end_code:       resd 1
err_len:        resd 1
llmp_port:      resd 1
usage:          resd 5
flags:
end_new:        resb 1
end_acked:      resb 1
cancel:         resb 1
gone:           resb 1
g_llmp_port_be: resw 1
alignb 8
pkt:            resb HDR + DATA_MAX + 8
err_msg:        resb ERR_MAX + 8
