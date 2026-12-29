; ============================================================================
; os/imds.asm — EC2 instance metadata (IMDSv2): read the instance's user-data
;
;   int64 imds_userdata(char *dst rdi, uint64 cap rsi)
;     -> rax = bytes of user-data copied to dst (NUL-terminated, at most
;        cap - 1), 0 if the instance has none, -1 if there is no metadata
;        service (not on EC2, or the endpoint is disabled)
;
; Two HTTP/1.1 exchanges with 169.254.169.254:80 over net.asm's tcp_connect,
; each "Connection: close" (the response ends when the server closes):
;   PUT /latest/api/token  (X-aws-ec2-metadata-token-ttl-seconds) -> token
;   GET /latest/user-data  (X-aws-ec2-metadata-token: <token>)    -> 200 / 404
; Runs during boot, before the HTTP server listens; net_listen() puts the
; server port back afterwards.
; ============================================================================

bits 64
default rel

extern tcp_connect
extern tcp_write
extern tcp_read
extern tcp_close
extern tcp_state
extern net_poll
extern net_listen
extern timer_ns

global imds_userdata

%define IMDS_IP         0xFEA9FEA9      ; 169.254.169.254, network byte order
%define RESP_CAP        (32 * 1024)     ; user-data is at most 16 KiB
%define REPLY_NS        3000000000
%define CLOSE_NS        1000000000
%define TCP_LISTEN      1
%define TCP_ESTAB       3

section .text

imds_userdata:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi                    ; dst
    mov     r13, rsi                    ; cap

    ; 1. session token
    lea     rdi, [rel req_token]
    mov     esi, req_token_len
    call    http_exchange
    cmp     eax, 200
    jne     .no_imds
    ; token = body without trailing whitespace, <= 128 bytes
    mov     rsi, [rel body_ptr]
    mov     rcx, [rel body_len]
.trim:
    test    rcx, rcx
    jz      .no_imds
    cmp     byte [rsi + rcx - 1], ' '
    ja      .trimmed
    dec     rcx
    jmp     .trim
.trimmed:
    cmp     rcx, 128
    ja      .no_imds

    ; 2. GET /latest/user-data with the token
    lea     rdi, [rel req_buf]
    push    rsi
    push    rcx
    lea     rsi, [rel req_ud_a]
    mov     ecx, req_ud_a_len
    rep     movsb
    pop     rcx
    pop     rsi
    rep     movsb                       ; token
    lea     rsi, [rel req_ud_b]
    mov     ecx, req_ud_b_len
    rep     movsb
    lea     rsi, [rel req_buf]
    sub     rdi, rsi
    mov     rsi, rdi                    ; request length
    lea     rdi, [rel req_buf]
    call    http_exchange
    cmp     eax, 404
    je      .none
    cmp     eax, 200
    jne     .no_imds
    mov     rcx, [rel body_len]
    lea     rax, [r13 - 1]
    cmp     rcx, rax
    jbe     .copy
    mov     rcx, rax
.copy:
    mov     rbx, rcx
    mov     rdi, r12
    mov     rsi, [rel body_ptr]
    rep     movsb
    mov     byte [rdi], 0
    mov     rax, rbx
    jmp     .ret
.none:
    mov     byte [r12], 0
    xor     eax, eax
    jmp     .ret
.no_imds:
    mov     rax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int http_exchange(request rdi, length rsi) -> eax = HTTP status, -1 if
; there was no reply; body_ptr / body_len = the response body
; ----------------------------------------------------------------------------
http_exchange:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     qword [rel resp_len], 0
    mov     qword [rel body_len], 0

    rdtsc
    and     eax, 0x3FFF
    lea     edx, [eax + 49152]          ; ephemeral local port
    mov     edi, IMDS_IP
    mov     esi, 80
    call    tcp_connect
    test    eax, eax
    jnz     .no_reply_listen

    mov     rdi, r12
    mov     rsi, r13
    call    tcp_write

    ; read until the server closes (Connection: close) or REPLY_NS passes
    call    timer_ns
    mov     r14, rax
    mov     rax, REPLY_NS
    add     r14, rax
.read:
    call    net_poll
    lea     rdi, [rel resp_buf]
    add     rdi, [rel resp_len]
    mov     esi, RESP_CAP - 1
    sub     rsi, [rel resp_len]
    jz      .read_done
    call    tcp_read
    add     [rel resp_len], rax
    test    rax, rax
    jnz     .read
    call    tcp_state
    cmp     eax, TCP_ESTAB
    jne     .read_done                  ; closed by the server, all read
    call    timer_ns
    cmp     rax, r14
    jb      .read
.read_done:
    ; close our side, wait for the connection to end, listen again
    call    tcp_close
    call    timer_ns
    mov     r14, rax
    mov     rax, CLOSE_NS
    add     r14, rax
.closing:
    call    net_poll
    call    tcp_state
    cmp     eax, TCP_LISTEN
    je      .closed
    call    timer_ns
    cmp     rax, r14
    jb      .closing
.closed:
    call    net_listen

    ; "HTTP/1.x NNN ..." and the body after the blank line
    lea     rbx, [rel resp_buf]
    mov     r15, [rel resp_len]
    cmp     r15, 12
    jb      .no_reply
    cmp     dword [rbx], 'HTTP'
    jne     .no_reply
    xor     eax, eax
    mov     ecx, 9
.status:
    cmp     ecx, 12
    je      .status_done
    movzx   edx, byte [rbx + rcx]
    sub     edx, '0'
    cmp     edx, 9
    ja      .no_reply
    imul    eax, eax, 10
    add     eax, edx
    inc     ecx
    jmp     .status
.status_done:
    mov     r12d, eax                   ; status
    xor     ecx, ecx
.hdr_end:
    lea     rax, [rcx + 4]
    cmp     rax, r15
    ja      .no_body
    cmp     dword [rbx + rcx], 0x0A0D0A0D
    je      .body
    inc     rcx
    jmp     .hdr_end
.body:
    lea     rax, [rbx + rcx + 4]
    mov     [rel body_ptr], rax
    mov     rax, r15
    sub     rax, rcx
    sub     rax, 4
    mov     [rel body_len], rax
.no_body:
    mov     eax, r12d
    jmp     .ret
.no_reply_listen:
    call    net_listen
.no_reply:
    mov     eax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
req_token:      db "PUT /latest/api/token HTTP/1.1", 13, 10
                db "Host: 169.254.169.254", 13, 10
                db "X-aws-ec2-metadata-token-ttl-seconds: 60", 13, 10
                db "Content-Length: 0", 13, 10
                db "Connection: close", 13, 10, 13, 10
req_token_len   equ $ - req_token
req_ud_a:       db "GET /latest/user-data HTTP/1.1", 13, 10
                db "Host: 169.254.169.254", 13, 10
                db "X-aws-ec2-metadata-token: "
req_ud_a_len    equ $ - req_ud_a
req_ud_b:       db 13, 10, "Connection: close", 13, 10, 13, 10
req_ud_b_len    equ $ - req_ud_b

section .bss
alignb 8
resp_len:       resq 1
body_ptr:       resq 1
body_len:       resq 1
req_buf:        resb 512
resp_buf:       resb RESP_CAP
