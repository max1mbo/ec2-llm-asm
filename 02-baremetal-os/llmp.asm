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
;   BUSY   S->C  every slot is taken (code 0), or the body is too large
;                (code 1). aux = retry in ms: the server's estimate of when a
;                slot frees (tokens left x the current decode time, the
;                soonest of the running requests). Nothing is queued: the
;                client retries then (credit, on every packet, is the number
;                of free slots, so a gateway sends only while it is > 0).
;
; slots= (http.asm) requests run at once, decoded as one batch. A request
; keeps its entry after END - its reply stays, for a resend or a resume -
; until a new request needs the entry (the one finished longest ago).
;
; A REQ with the id of a known request never starts it again: it gets RACK,
; and the reply (from the offset of the next ACK) - so a resend is harmless,
; and a client that lost everything resumes with the same id. The peer (IP,
; port, MAC) is whoever last sent a packet with the request's id.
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
%define MAX_REQ     16                  ; = http.asm MAX_SLOTS

%define P_IDLE      0
%define P_RECV      1                   ; receiving the body
%define P_READY     2                   ; body complete, waiting for http_serve
%define P_RUN       3                   ; generating
%define P_DONE      4                   ; finished: entry reusable, reply kept

%define E_ERROR     2
%define E_CANCEL    3
%define E_GONE      4

; request entry
%define R_PHASE     0                   ; u32
%define R_IN_LEN    4
%define R_IN_TOTAL  8
%define R_OUT_LEN   12
%define R_ACKED     16
%define R_SENT_HI   20
%define R_END_CODE  24
%define R_ERR_LEN   28
%define R_ID        32                  ; 16 bytes
%define R_PEER      48                  ; {ip u32, port u16, mac[6]}
%define R_IN_BUF    64                  ; u64
%define R_OUT_BUF   72
%define R_HEARD     80                  ; last packet from the client (ns)
%define R_LAST_TX   88
%define R_TOK_NS    96                  ; mean decode ns per token
%define R_TOK1      104                 ; time of the first token
%define R_DONE_T    112                 ; when it finished (entry reuse order)
%define R_TOK_LEFT  120                 ; u32
%define R_FLAGS     124                 ; u32: the four bytes below
%define R_END_NEW   124
%define R_END_ACKED 125
%define R_CANCEL    126
%define R_GONE      127
%define R_USAGE     128                 ; 5 x u32
%define R_ERR       152                 ; ERR_MAX bytes
%define R_SZ        384

%define PEER_SZ     12

extern udp_send
extern timer_ns
extern sys_mmap_anon
extern g_net_port
extern write_cstr
extern write_u64

global g_llmp_port_be
global llmp_init
global llmp_input
global llmp_tick
global llmp_take
global llmp_select
global llmp_out
global llmp_alive
global llmp_end
global llmp_error
global llmp_finish

section .text

; ----------------------------------------------------------------------------
; llmp_init(entries edi): buffers, port (port= + 1), banner. Without memory
; LLMP stays off.
; ----------------------------------------------------------------------------
llmp_init:
    push    rbx
    push    r12
    sub     rsp, 8
    cmp     edi, 1
    jae     .lo
    mov     edi, 1
.lo:
    cmp     edi, MAX_REQ
    jbe     .hi
    mov     edi, MAX_REQ
.hi:
    mov     [rel n_req], edi
    lea     rbx, [rel reqs]
    mov     r12d, edi
.alloc:
    mov     edi, IN_MAX
    call    sys_mmap_anon
    cmp     rax, -1
    je      .ret
    mov     [rbx + R_IN_BUF], rax
    mov     edi, OUT_MAX
    call    sys_mmap_anon
    cmp     rax, -1
    je      .ret
    mov     [rbx + R_OUT_BUF], rax
    add     rbx, R_SZ
    dec     r12d
    jnz     .alloc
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
    mov     edi, 1
    mov     esi, [rel n_req]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel m_ready3]
    call    write_cstr
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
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
    push    r14
    push    r15
    mov     r14, rdi                    ; packet
    mov     r12d, esi
    mov     [rel src_peer], edx
    mov     [rel src_peer + 4], cx
    mov     eax, [r8]
    mov     [rel src_peer + 6], eax
    mov     ax, [r8 + 4]
    mov     [rel src_peer + 10], ax
    call    timer_ns
    mov     r15, rax                    ; now
    lea     r13, [r14 + 16]             ; id
    call    find_id                     ; rbx = its entry or 0
    movzx   eax, byte [r14]
    cmp     eax, T_REQ
    je      .req
    test    rbx, rbx
    jz      .done                       ; ACK / CANCEL of an unknown id
    cmp     eax, T_ACK
    je      .ack
    cmp     eax, T_CANCEL
    je      .cancel
    jmp     .done

.req:
    test    rbx, rbx
    jnz     .same
    mov     eax, [r14 + 8]              ; body length
    test    eax, eax
    jz      .too_large
    cmp     eax, IN_MAX
    ja      .too_large
    call    free_entry                  ; rbx = an entry for it, or 0
    test    rbx, rbx
    jz      .slots_taken
    mov     eax, [r14 + 8]
    mov     [rbx + R_IN_TOTAL], eax
    mov     rax, [r13]
    mov     [rbx + R_ID], rax
    mov     rax, [r13 + 8]
    mov     [rbx + R_ID + 8], rax
    xor     eax, eax
    mov     [rbx + R_IN_LEN], eax
    mov     [rbx + R_OUT_LEN], eax
    mov     [rbx + R_ACKED], eax
    mov     [rbx + R_SENT_HI], eax
    mov     [rbx + R_ERR_LEN], eax
    mov     [rbx + R_FLAGS], eax
    mov     [rbx + R_LAST_TX], rax
    mov     [rbx + R_TOK_NS], rax
    mov     dword [rbx + R_PHASE], P_RECV
.same:
    call    adopt_peer
    mov     [rbx + R_HEARD], r15
    cmp     dword [rbx + R_PHASE], P_RECV
    jne     .rack
    mov     eax, [r14 + 4]
    cmp     eax, [rbx + R_IN_LEN]
    jne     .rack                       ; out of order: RACK says where we are
    lea     ecx, [r12d - HDR]
    mov     edx, [rbx + R_IN_TOTAL]
    sub     edx, [rbx + R_IN_LEN]
    cmp     ecx, edx
    jbe     .n
    mov     ecx, edx
.n:
    mov     rdi, [rbx + R_IN_BUF]
    mov     eax, [rbx + R_IN_LEN]
    add     rdi, rax
    lea     rsi, [r14 + HDR]
    add     [rbx + R_IN_LEN], ecx
    rep     movsb
    mov     eax, [rbx + R_IN_LEN]
    cmp     eax, [rbx + R_IN_TOTAL]
    jne     .rack
    mov     dword [rbx + R_PHASE], P_READY
.rack:
    mov     edi, T_RACK
    xor     esi, esi
    lea     rdx, [rbx + R_ID]
    mov     ecx, [rbx + R_IN_LEN]
    mov     r8d, [rbx + R_IN_TOTAL]
    call    pkt_hdr
    lea     rdi, [rbx + R_PEER]
    mov     esi, HDR
    call    pkt_send
    jmp     .done
.too_large:
    mov     esi, 1
    jmp     .busy
.slots_taken:
    xor     esi, esi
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
    call    adopt_peer
    mov     [rbx + R_HEARD], r15
    mov     eax, [r14 + 4]              ; off
    cmp     eax, [rbx + R_OUT_LEN]
    ja      .done
    mov     ecx, [rbx + R_ACKED]
    mov     [rbx + R_ACKED], eax
    test    byte [r14 + 2], 1
    jz      .ack_no_end
    cmp     dword [rbx + R_PHASE], P_DONE
    jne     .done
    cmp     eax, [rbx + R_OUT_LEN]
    jne     .done
    mov     byte [rbx + R_END_ACKED], 1
    jmp     .done
.ack_no_end:
    mov     byte [rbx + R_END_ACKED], 0 ; (again) someone without the END
    cmp     eax, ecx
    jb      .kick                       ; went back: a client resuming
    cmp     dword [rbx + R_PHASE], P_DONE
    jne     .done
.kick:
    mov     qword [rbx + R_LAST_TX], 0  ; due now
    jmp     .done

.cancel:
    call    adopt_peer
    mov     [rbx + R_HEARD], r15
    mov     eax, [rbx + R_PHASE]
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
    mov     byte [rbx + R_CANCEL], 1

.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.ret:
    ret

; find_id: rbx = the entry (not idle) whose id is at r13, or 0
find_id:
    lea     rbx, [rel reqs]
    mov     ecx, [rel n_req]
.lp:
    cmp     dword [rbx + R_PHASE], P_IDLE
    je      .next
    mov     rax, [r13]
    cmp     rax, [rbx + R_ID]
    jne     .next
    mov     rax, [r13 + 8]
    cmp     rax, [rbx + R_ID + 8]
    je      .ret
.next:
    add     rbx, R_SZ
    dec     ecx
    jnz     .lp
    xor     ebx, ebx
.ret:
    ret

; free_entry: rbx = an idle entry, else the one finished longest ago, else 0
free_entry:
    lea     rbx, [rel reqs]
    mov     ecx, [rel n_req]
    xor     edx, edx                    ; best finished entry
    mov     r8, -1                      ; its R_DONE_T
.lp:
    mov     eax, [rbx + R_PHASE]
    cmp     eax, P_IDLE
    je      .ret
    cmp     eax, P_DONE
    jne     .next
    cmp     [rbx + R_DONE_T], r8
    jae     .next
    mov     r8, [rbx + R_DONE_T]
    mov     rdx, rbx
.next:
    add     rbx, R_SZ
    dec     ecx
    jnz     .lp
    mov     rbx, rdx
.ret:
    ret

; adopt_peer: the request's peer = src_peer (whoever sent its last packet)
adopt_peer:
    mov     rax, [rel src_peer]
    mov     [rbx + R_PEER], rax
    mov     eax, [rel src_peer + 8]
    mov     [rbx + R_PEER + 8], eax
    ret

; retry_ms -> eax: when the first running request is expected to end,
; 20 .. 10000 ms (1000 without an estimate)
retry_ms:
    push    rbx
    mov     r9d, 10000                  ; best so far
    xor     r10d, r10d                  ; found an estimate
    lea     rbx, [rel reqs]
    mov     r11d, [rel n_req]
.lp:
    cmp     dword [rbx + R_PHASE], P_RUN
    jne     .next
    mov     rax, [rbx + R_TOK_NS]
    test    rax, rax
    jz      .next
    mov     ecx, [rbx + R_TOK_LEFT]
    imul    rax, rcx
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    mov     r10d, 1
    cmp     eax, r9d
    jae     .next
    mov     r9d, eax
.next:
    add     rbx, R_SZ
    dec     r11d
    jnz     .lp
    mov     eax, 1000
    test    r10d, r10d
    jz      .ret
    mov     eax, r9d
    cmp     eax, 20
    jae     .ret
    mov     eax, 20
.ret:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; llmp_tick: from net_poll - for every entry: retransmissions, END, an
; abandoned upload
; ----------------------------------------------------------------------------
llmp_tick:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel reqs]
    mov     r12d, [rel n_req]
    test    r12d, r12d
    jz      .ret
.lp:
    cmp     dword [rbx + R_PHASE], P_RECV
    jne     .pump
    call    timer_ns
    sub     rax, [rbx + R_HEARD]
    cmp     rax, [rel lease_ns]
    jb      .next
    mov     dword [rbx + R_END_CODE], E_GONE
    mov     dword [rbx + R_PHASE], P_DONE
    mov     byte [rbx + R_END_ACKED], 1
    call    timer_ns
    mov     [rbx + R_DONE_T], rax
    jmp     .next
.pump:
    call    pump
.next:
    add     rbx, R_SZ
    dec     r12d
    jnz     .lp
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; pump (entry rbx): send the reply from the last ACK on (when it grew, or
; after RTO), and END once finished. Keeps rbx.
; ----------------------------------------------------------------------------
pump:
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     eax, [rbx + R_PHASE]
    cmp     eax, P_RUN
    je      .go
    cmp     eax, P_DONE
    jne     .ret
    cmp     byte [rbx + R_END_ACKED], 0
    jne     .ret
.go:
    call    timer_ns
    mov     r13, rax
    cmp     dword [rbx + R_PHASE], P_DONE
    jne     .alive
    mov     rax, r13
    sub     rax, [rbx + R_HEARD]
    cmp     rax, [rel lease_ns]
    jb      .alive
    mov     byte [rbx + R_END_ACKED], 1 ; nobody listens: stop sending
    jmp     .ret
.alive:
    xor     r14d, r14d                  ; sent OUT
    mov     eax, [rbx + R_OUT_LEN]
    cmp     eax, [rbx + R_ACKED]
    jbe     .end
    cmp     eax, [rbx + R_SENT_HI]
    ja      .send
    mov     rax, r13
    sub     rax, [rbx + R_LAST_TX]
    cmp     rax, RTO_NS
    jb      .end
.send:
    mov     r15d, [rbx + R_ACKED]
    mov     r12d, BURST
.chunk:
    mov     eax, [rbx + R_OUT_LEN]
    sub     eax, r15d
    jz      .sent
    cmp     eax, DATA_MAX
    jbe     .cn
    mov     eax, DATA_MAX
.cn:
    mov     [rsp], eax
    mov     edi, T_OUT
    xor     esi, esi
    lea     rdx, [rbx + R_ID]
    mov     ecx, r15d
    mov     r8d, [rbx + R_OUT_LEN]
    call    pkt_hdr
    mov     ecx, [rsp]
    mov     rsi, [rbx + R_OUT_BUF]
    add     rsi, r15
    rep     movsb
    lea     rdi, [rbx + R_PEER]
    mov     esi, [rsp]
    add     esi, HDR
    call    pkt_send
    add     r15d, [rsp]
    dec     r12d
    jnz     .chunk
.sent:
    mov     eax, [rbx + R_OUT_LEN]
    mov     [rbx + R_SENT_HI], eax
    mov     [rbx + R_LAST_TX], r13
    mov     r14d, 1
.end:
    cmp     dword [rbx + R_PHASE], P_DONE
    jne     .ret
    cmp     byte [rbx + R_END_NEW], 0
    jne     .send_end
    test    r14d, r14d
    jnz     .send_end
    mov     rax, r13
    sub     rax, [rbx + R_LAST_TX]
    cmp     rax, RTO_NS
    jb      .ret
.send_end:
    mov     byte [rbx + R_END_NEW], 0
    mov     edi, T_END
    mov     esi, [rbx + R_END_CODE]
    lea     rdx, [rbx + R_ID]
    mov     ecx, [rbx + R_OUT_LEN]
    xor     r8d, r8d
    call    pkt_hdr
    lea     rsi, [rbx + R_USAGE]
    mov     ecx, 20
    rep     movsb
    lea     rsi, [rbx + R_ERR]
    mov     ecx, [rbx + R_ERR_LEN]
    rep     movsb
    lea     rdi, [rbx + R_PEER]
    mov     esi, [rbx + R_ERR_LEN]
    add     esi, HDR + 20
    call    pkt_send
    mov     [rbx + R_LAST_TX], r13
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; pkt_hdr(type edi, code esi, id ptr rdx, off ecx, aux r8d) -> rdi = pkt + HDR
pkt_hdr:
    lea     rax, [rel pkt]
    mov     [rax], dil
    mov     byte [rax + 1], VER
    mov     [rax + 2], si
    mov     [rax + 4], ecx
    mov     [rax + 8], r8d
    xor     ecx, ecx                    ; credit: free entries
    lea     r9, [rel reqs]
    mov     r10d, [rel n_req]
.cr:
    mov     r11d, [r9 + R_PHASE]
    cmp     r11d, P_IDLE
    je      .free
    cmp     r11d, P_DONE
    jne     .cr_next
.free:
    inc     ecx
.cr_next:
    add     r9, R_SZ
    dec     r10d
    jnz     .cr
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
; http.asm side: llmp_take picks a request, the others act on the selected
; one (llmp_select)
; ----------------------------------------------------------------------------
; llmp_take() -> rax = request body or 0, rdx = its length, rcx = its entry
; (selected); the request runs
llmp_take:
    lea     rcx, [rel reqs]
    mov     r8d, [rel n_req]
    test    r8d, r8d
    jz      .none
.lp:
    cmp     dword [rcx + R_PHASE], P_READY
    je      .found
    add     rcx, R_SZ
    dec     r8d
    jnz     .lp
.none:
    xor     eax, eax
    ret
.found:
    mov     dword [rcx + R_PHASE], P_RUN
    mov     [rel sel], rcx
    mov     rax, [rcx + R_IN_BUF]
    mov     edx, [rcx + R_IN_TOTAL]
    ret

; llmp_select(entry rdi)
llmp_select:
    mov     [rel sel], rdi
    ret

; llmp_out(text rsi, len rdx): append to the reply (past OUT_MAX: dropped)
llmp_out:
    mov     r8, [rel sel]
    mov     eax, OUT_MAX
    sub     eax, [r8 + R_OUT_LEN]
    cmp     rdx, rax
    jbe     .n
    mov     edx, eax
.n:
    mov     rdi, [r8 + R_OUT_BUF]
    mov     eax, [r8 + R_OUT_LEN]
    add     rdi, rax
    add     [r8 + R_OUT_LEN], edx
    mov     ecx, edx
    rep     movsb
    ret

; int llmp_alive(generated rdi, max new rsi) -> eax = 0 when the client
; cancelled or went silent. Call once per generated token (the counts feed
; BUSY's retry estimate); the bytes go out on the next net_poll.
llmp_alive:
    push    rbx
    mov     rbx, [rel sel]
    mov     rax, rsi
    sub     rax, rdi
    mov     [rbx + R_TOK_LEFT], eax
    push    rdi
    call    timer_ns
    pop     rdi
    cmp     rdi, 1
    ja      .rate
    mov     [rbx + R_TOK1], rax         ; first token: start the clock
    jmp     .check
.rate:
    mov     r8, rax
    sub     rax, [rbx + R_TOK1]
    dec     rdi
    xor     edx, edx
    div     rdi
    mov     [rbx + R_TOK_NS], rax       ; mean ns per token so far
    mov     rax, r8
.check:
    cmp     byte [rbx + R_CANCEL], 0
    jne     .dead
    sub     rax, [rbx + R_HEARD]
    cmp     rax, [rel lease_ns]
    jae     .gone
    mov     eax, 1
    pop     rbx
    ret
.gone:
    mov     byte [rbx + R_GONE], 1
.dead:
    xor     eax, eax
    pop     rbx
    ret

; llmp_end(finish edi, usage rsi: 5 x u32) - generation over (cancelled: the
; caller passes 3; a client that went silent turns it into 4)
llmp_end:
    push    rbx
    mov     rbx, [rel sel]
    cmp     byte [rbx + R_GONE], 0
    je      .fin
    mov     edi, E_GONE
.fin:
    call    finish
    pop     rbx
    ret

; finish(entry rbx, code edi, usage rsi): reply complete, END goes out
finish:
    mov     [rbx + R_END_CODE], edi
    lea     rdi, [rbx + R_USAGE]
    mov     ecx, 20
    rep     movsb
    mov     dword [rbx + R_PHASE], P_DONE
    mov     byte [rbx + R_END_NEW], 1
    sub     rsp, 8
    call    timer_ns
    add     rsp, 8
    mov     [rbx + R_DONE_T], rax
    jmp     pump

; llmp_error(message cstr rsi): the selected request failed (END code 2)
llmp_error:
    push    rbx
    mov     rbx, [rel sel]
    test    rbx, rbx
    jz      .ret
    cmp     dword [rbx + R_PHASE], P_RUN
    jne     .ret
    lea     rdi, [rbx + R_ERR]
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
    mov     [rbx + R_ERR_LEN], ecx
    mov     edi, E_ERROR
    lea     rsi, [rel zero_usage]
    call    finish
.ret:
    pop     rbx
    ret

; llmp_finish: the selected request ended without END: give it one
llmp_finish:
    lea     rsi, [rel m_internal]
    jmp     llmp_error

section .data
lease_ns:       dq LEASE_NS
m_ready:        db "[llmp] UDP port ", 0
m_ready2:       db " (LLMP v2, ", 0
m_ready3:       db " slots)", 10, 0
m_internal:     db "internal error", 0
alignb 4
zero_usage:     dd 0, 0, 0, 0, 0

section .bss
alignb 8
sel:            resq 1                  ; the entry http.asm acts on
src_peer:       resb PEER_SZ
alignb 4
n_req:          resd 1
llmp_port:      resd 1
g_llmp_port_be: resw 1
alignb 64
reqs:           resb MAX_REQ * R_SZ
pkt:            resb HDR + DATA_MAX + 8
