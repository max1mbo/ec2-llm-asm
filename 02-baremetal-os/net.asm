; ============================================================================
; os/net.asm — Minimal polled network stack: Ethernet / ARP / IPv4 / ICMP / TCP
;
; Single NIC through shared/net/nic.asm (ENA on EC2 Nitro, virtio-net in QEMU,
; any other card nic.asm has a driver for),
; IPv4 address from the cmdline (ip=) or, without it, from DHCP; one TCP
; server port (port=, default 7777) and ONE connection at a time, which can
; also be an outgoing one (tcp_connect: imds.asm reads EC2 user-data). Everything is polled: net_poll() is
; called from the console input loop and from every console write.
;
;   ARP:  replies to requests for our IP (no resolver: replies go to the
;         source MAC of the received frame, which on EC2 is the VPC router)
;   IPv4: no options sent, fragments dropped, DF set
;   UDP:  LLMP (llmp.asm, net=http) and the DHCP client (DISCOVER / OFFER /
;         REQUEST / ACK, no renewal: an EC2 private address belongs to the
;         interface for its lifetime). The reply's source MAC (the VPC
;         router) is the gateway for tcp_connect.
;   ICMP: echo reply
;   TCP:  passive open, MSS option, fixed window = free buffer space,
;         in-order receive only (out-of-order -> dup ACK), go-back-N
;         retransmission on an exponential RTO, FIN in both directions.
;
; Modes (g_net_mode): 1 = echo (received bytes are sent back),
;                     2 = chat (TCP is a second console of the REPL),
;                     3 = http (http.asm: an OpenAI-compatible API).
; ============================================================================

bits 64
default rel

%include "os_constants.inc"

%define TCP_CLOSED      0
%define TCP_LISTEN      1
%define TCP_SYN_RCVD    2
%define TCP_ESTAB       3
%define TCP_CLOSE_WAIT  4               ; peer sent FIN; ours not sent yet
%define TCP_LAST_ACK    5               ; our FIN sent, waiting for its ACK
%define TCP_SYN_SENT    6               ; tcp_connect: our SYN sent

%define F_FIN 0x01
%define F_SYN 0x02
%define F_RST 0x04
%define F_PSH 0x08
%define F_ACK 0x10

%define SBUF_SIZE       65536
%define RBUF_SIZE       16384
%define TCP_MSS_MAX     1460
%define RX_FRAME_MAX    2048
%define PEND_MAX        128
%define NIC_ID_ENA      7               ; shared/net/nic.asm: NIC ena, 1, 7
%define RTO_INIT_NS     300000000
%define RTO_MAX_NS      4000000000
%define TCP_MAX_RETRIES 10
%define WRITE_STALL_NS  5000000000

extern nic_init, nic_send, nic_recv, nic_mac, nic_type
extern ena_irq_arm
extern g_tsc_mhz
extern pci_dump
extern timer_ns
extern console_write_cstr
extern write_hex64_raw
extern llmp_input, llmp_tick, g_llmp_port_be

section .text

global net_init
global net_poll
global tcp_getc
global tcp_write
global tcp_take_new_conn
global tcp_is_open
global tcp_read
global tcp_close
global net_greet
global g_net_mode
global g_net_ip
global g_net_port
global g_net_up
global tcp_connect
global tcp_state
global net_listen
global net_irq_arm
global udp_send

; ----------------------------------------------------------------------------
; int net_init(void) -> 0 ok, -1 no usable NIC
; ----------------------------------------------------------------------------
net_init:
    xor     eax, eax
    cmp     dword [rel g_net_up], 0
    jne     .done_already               ; brought up earlier (boot order)
    push    rbx
    lea     rsi, [rel msg_probe]
    call    log_str
    mov     edi, [rel g_tsc_mhz]
    call    nic_init                    ; eax = nic_type, -1 none
    test    eax, eax
    js      .fail
    cmp     eax, NIC_NAMES
    jb      .named
    xor     eax, eax
.named:
    lea     rcx, [rel nic_names]
    mov     rbx, [rcx + rax*8]
    lea     rsi, [rel nic_mac]
.have_nic:
    lea     rdi, [rel net_mac]
    mov     eax, [rsi]
    mov     [rdi], eax
    mov     ax, [rsi + 4]
    mov     [rdi + 4], ax

    call    net_listen
    mov     dword [rel g_net_up], 1
    cmp     dword [rel g_net_ip], 0
    jne     .have_ip
    call    dhcp_run                    ; no ip= on the cmdline
    test    eax, eax
    jnz     .fail_dhcp
.have_ip:

    ; "[net] nic=virtio mac=52:54:00:12:34:56 ip=10.0.2.15 tcp=7777"
    lea     rsi, [rel msg_nic]
    call    log_str
    mov     rsi, rbx
    call    log_str
    lea     rsi, [rel msg_mac]
    call    log_str
    xor     ebx, ebx
.mac_lp:
    lea     rax, [rel net_mac]
    movzx   edi, byte [rax + rbx]
    call    log_hex8
    inc     ebx
    cmp     ebx, 6
    jae     .mac_done
    lea     rsi, [rel str_colon]
    call    log_str
    jmp     .mac_lp
.mac_done:
    lea     rsi, [rel msg_ip]
    call    log_str
    xor     ebx, ebx
.ip_lp:
    lea     rax, [rel g_net_ip]
    movzx   edi, byte [rax + rbx]
    call    log_dec
    inc     ebx
    cmp     ebx, 4
    jae     .ip_done
    lea     rsi, [rel str_dot]
    call    log_str
    jmp     .ip_lp
.ip_done:
    lea     rsi, [rel msg_tcp]
    call    log_str
    mov     edi, [rel g_net_port]
    call    log_dec
    lea     rsi, [rel str_nl]
    call    log_str
    xor     eax, eax
    pop     rbx
    ret
.fail:
    lea     rsi, [rel msg_nonic]
    call    log_str
    call    pci_dump
    mov     eax, -1
    pop     rbx
    ret
.fail_dhcp:
    mov     dword [rel g_net_up], 0
    lea     rsi, [rel msg_nodhcp]
    call    log_str
    mov     eax, -1
    pop     rbx
.done_already:
    ret

; void net_listen(void): the TCP server port (port=, default 7777), LISTEN
net_listen:
    mov     eax, [rel g_net_port]
    test    eax, eax
    jnz     .port_ok
    mov     eax, 7777
    mov     [rel g_net_port], eax
.port_ok:
    xchg    al, ah
    mov     [rel port_be], ax
    mov     dword [rel tcb_state], TCP_LISTEN
    ret

; int tcp_state(void) -> eax = TCP_* state (1 LISTEN, 3 ESTAB, 4 CLOSE_WAIT ...)
tcp_state:
    mov     eax, [rel tcb_state]
    ret

; ----------------------------------------------------------------------------
; void net_poll(void): drain RX (bounded), run TCP timers
; ----------------------------------------------------------------------------
net_poll:
    cmp     dword [rel g_net_up], 0
    je      .ret
    cmp     dword [rel in_poll], 0
    jne     .ret
    mov     dword [rel in_poll], 1
    push    rbx
    mov     ebx, 64
.lp:
    lea     rdi, [rel rx_frame]
    mov     esi, RX_FRAME_MAX
    call    nic_recv
    test    eax, eax
    jz      .timers
    lea     rdi, [rel rx_frame]
    mov     esi, eax
    call    net_input
    dec     ebx
    jnz     .lp
.timers:
    cmp     dword [rel pend_len], 0     ; a SYN kept during LAST_ACK (tcp_input)
    je      .no_pend
    cmp     dword [rel tcb_state], TCP_LISTEN
    jne     .no_pend
    mov     esi, [rel pend_len]
    mov     dword [rel pend_len], 0
    lea     rdi, [rel pend_frame]
    call    net_input
.no_pend:
    cmp     byte [rel tx_blocked], 0
    je      .no_retry
    mov     byte [rel tx_blocked], 0
    call    tcp_output
.no_retry:
    call    tcp_timer
    call    llmp_tick
    pop     rbx
    mov     dword [rel in_poll], 0
.ret:
    ret

; int net_irq_arm(void) - before the BSP halts (cpu_idle): -1 = frames are
; waiting, 1 = the NIC will interrupt on the next frame, 0 = no NIC interrupt
; (any card but ENA, or no network): wake up on the timer and poll.
net_irq_arm:
    xor     eax, eax
    cmp     dword [rel g_net_up], 0
    je      .ret
    cmp     dword [rel nic_type], NIC_ID_ENA ; the one driver with an RX interrupt
    je      ena_irq_arm
.ret:
    ret

; Internal: net_input(frame rdi, len esi)
net_input:
    cmp     esi, 14
    jb      .ret
    mov     ax, [rdi + 12]
    cmp     ax, 0x0608                  ; ARP (0x0806 big-endian)
    je      arp_input
    cmp     ax, 0x0008                  ; IPv4
    je      ip_input
.ret:
    ret

; ----------------------------------------------------------------------------
; ARP: answer "who-has <our ip>"
; ----------------------------------------------------------------------------
arp_input:
    cmp     esi, 42
    jb      .ret
    cmp     word [rdi + 14], 0x0100     ; htype = Ethernet
    jne     .ret
    cmp     word [rdi + 16], 0x0008     ; ptype = IPv4
    jne     .ret
    cmp     word [rdi + 20], 0x0100     ; oper = request
    jne     .ret
    mov     eax, [rdi + 38]             ; tpa
    cmp     eax, [rel g_net_ip]
    jne     .ret
    lea     r8, [rel txbuf]
    mov     eax, [rdi + 22]             ; eth dst = requester (sha)
    mov     [r8], eax
    mov     ax, [rdi + 26]
    mov     [r8 + 4], ax
    call    put_src_mac                 ; eth src (+6)
    mov     word [r8 + 12], 0x0608
    mov     dword [r8 + 14], 0x00080100 ; htype 1, ptype 0x0800
    mov     dword [r8 + 18], 0x02000406 ; hlen 6, plen 4, oper 2 (reply)
    lea     rax, [rel net_mac]
    mov     ecx, [rax]
    mov     [r8 + 22], ecx              ; sha = our MAC
    mov     cx, [rax + 4]
    mov     [r8 + 26], cx
    mov     eax, [rel g_net_ip]
    mov     [r8 + 28], eax              ; spa = our IP
    mov     eax, [rdi + 22]
    mov     [r8 + 32], eax              ; tha = requester
    mov     ax, [rdi + 26]
    mov     [r8 + 36], ax
    mov     eax, [rdi + 28]
    mov     [r8 + 38], eax              ; tpa = requester IP
    mov     ecx, 42
    jmp     tx_frame
.ret:
    ret

; ----------------------------------------------------------------------------
; IPv4 input
; ----------------------------------------------------------------------------
ip_input:
    lea     r9, [rdi + 14]              ; ip header
    movzx   eax, byte [r9]
    mov     ecx, eax
    shr     ecx, 4
    cmp     ecx, 4
    jne     .ret
    and     eax, 15
    shl     eax, 2                      ; ihl bytes
    cmp     eax, 20
    jb      .ret
    movzx   ecx, word [r9 + 2]
    xchg    cl, ch                      ; total length
    lea     edx, [esi - 14]
    cmp     ecx, edx
    ja      .ret
    cmp     ecx, eax
    jb      .ret
    test    byte [r9 + 6], 0x3F         ; MF bit / fragment offset high
    jnz     .ret
    cmp     byte [r9 + 7], 0
    jne     .ret
    mov     edx, [r9 + 16]
    cmp     edx, [rel g_net_ip]
    je      .for_us
    cmp     byte [rel dhcp_active], 0   ; DHCP replies: broadcast or to the
    je      .ret                        ; offered address (any dst while active)
    cmp     byte [r9 + 9], 17
    jne     .ret
.for_us:
    lea     rdx, [r9 + rax]             ; payload
    sub     ecx, eax                    ; payload length
    movzx   eax, byte [r9 + 9]
    mov     rsi, r9
    cmp     eax, 1
    je      icmp_input
    cmp     eax, 6
    je      tcp_input
    cmp     eax, 17
    je      udp_input
.ret:
    ret

; udp_input(frame rdi, ip rsi, payload rdx, plen ecx): LLMP (llmp.asm) and
; DHCP replies
udp_input:
    cmp     ecx, 8
    jb      .ret
    mov     ax, [rel g_llmp_port_be]
    test    ax, ax
    jz      .dhcp
    cmp     ax, [rdx + 2]
    jne     .dhcp
    movzx   eax, word [rdx + 4]         ; UDP length
    xchg    al, ah
    cmp     eax, 8
    jb      .ret
    cmp     eax, ecx
    ja      .ret
    mov     r10d, [rsi + 12]            ; src ip
    movzx   ecx, word [rdx]             ; src port
    lea     r8, [rdi + 6]               ; src mac
    lea     rdi, [rdx + 8]
    lea     esi, [eax - 8]
    mov     edx, r10d
    jmp     llmp_input
.dhcp:
    cmp     byte [rel dhcp_active], 0
    je      .ret
    cmp     word [rdx + 2], 0x4400      ; dst port 68 (big-endian)
    jne     .ret
    lea     rsi, [rdx + 8]
    sub     ecx, 8
    jmp     dhcp_input
.ret:
    ret

; udp_send(peer rdi {ip u32, port u16 network order, mac[6]}, data rsi,
;          len edx <= 1472): one datagram from the LLMP port, with checksum
udp_send:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14d, edx
    lea     r8, [rel txbuf]
    mov     eax, [r12 + 6]
    mov     [r8], eax
    mov     ax, [r12 + 10]
    mov     [r8 + 4], ax
    call    put_src_mac
    mov     word [r8 + 12], 0x0008
    lea     ebx, [r14d + 28]            ; ip total length
    mov     edi, [r12]
    mov     al, 17
    call    put_ip_hdr
    lea     r9, [r8 + 34]
    mov     ax, [rel g_llmp_port_be]
    mov     [r9], ax
    mov     ax, [r12 + 4]
    mov     [r9 + 2], ax
    lea     eax, [r14d + 8]
    xchg    al, ah
    mov     [r9 + 4], ax
    mov     word [r9 + 6], 0
    lea     rdi, [r9 + 8]
    mov     rsi, r13
    mov     ecx, r14d
    rep     movsb
    ; pseudo header: src, dst, zero/proto, udp length
    movzx   edx, word [r8 + 26]
    movzx   eax, word [r8 + 28]
    add     edx, eax
    movzx   eax, word [r8 + 30]
    add     edx, eax
    movzx   eax, word [r8 + 32]
    add     edx, eax
    add     edx, 0x1100                 ; bytes 00 11 as a little-endian word
    movzx   eax, word [r9 + 4]
    add     edx, eax
    mov     rdi, r9
    lea     esi, [r14d + 8]
    call    csum_add
    call    csum_fold
    test    ax, ax
    jnz     .cs
    mov     ax, 0xFFFF                  ; 0 means "no checksum"
.cs:
    mov     [r9 + 6], ax
    lea     ecx, [r14d + 42]
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    jmp     tx_frame

; icmp_input(frame rdi, ip rsi, payload rdx, plen ecx): echo request -> reply
icmp_input:
    cmp     ecx, 8
    jb      .ret
    cmp     byte [rdx], 8
    jne     .ret
    cmp     ecx, 1400
    ja      .ret
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi                    ; ip
    mov     r13d, ecx                   ; icmp length
    lea     r8, [rel txbuf]
    mov     eax, [rdi + 6]              ; eth dst = sender
    mov     [r8], eax
    mov     ax, [rdi + 10]
    mov     [r8 + 4], ax
    call    put_src_mac
    mov     word [r8 + 12], 0x0008
    ; IP header (20 B, no options)
    lea     ebx, [r13d + 20]
    mov     edi, [r12 + 12]             ; reply to sender
    mov     al, 1                       ; ICMP
    call    put_ip_hdr                  ; (r8 frame, ebx total, edi dst, al proto)
    ; ICMP: copy request, type 0, recompute checksum
    lea     rdi, [r8 + 34]
    mov     rsi, rdx
    mov     ecx, r13d
    rep     movsb
    mov     byte [r8 + 34], 0
    mov     word [r8 + 36], 0
    lea     rdi, [r8 + 34]
    mov     esi, r13d
    xor     edx, edx
    call    csum_add
    call    csum_fold
    mov     [r8 + 36], ax
    lea     ecx, [r13d + 34]
    pop     r13
    pop     r12
    pop     rbx
    jmp     tx_frame
.ret:
    ret

; ----------------------------------------------------------------------------
; TCP input: tcp_input(frame rdi, ip rsi, seg rdx, seglen ecx)
; ----------------------------------------------------------------------------
tcp_input:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    ; [rsp + 0] = data ptr, [rsp + 8] = data len, [rsp + 16] = need_ack
    mov     r12, rdi                    ; frame
    mov     r13, rsi                    ; ip
    mov     r14, rdx                    ; seg
    mov     r15d, ecx                   ; seglen
    cmp     r15d, 20
    jb      .ret
    movzx   eax, byte [r14 + 12]
    shr     eax, 4
    shl     eax, 2                      ; tcp header length
    cmp     eax, 20
    jb      .ret
    cmp     eax, r15d
    ja      .ret
    mov     ebp, eax
    lea     rcx, [r14 + rbp]
    mov     [rsp + 0], rcx
    mov     ecx, r15d
    sub     ecx, ebp
    mov     [rsp + 8], rcx
    mov     qword [rsp + 16], 0

    mov     ax, [r14 + 2]
    cmp     ax, [rel port_be]
    jne     .ret
    movzx   ebx, byte [r14 + 13]        ; flags
    mov     r8d, [r14 + 4]
    bswap   r8d                         ; seq
    mov     r9d, [r14 + 8]
    bswap   r9d                         ; ack
    movzx   r10d, word [r14 + 14]
    rol     r10w, 8                     ; window (host order)

    mov     eax, [rel tcb_state]
    cmp     eax, TCP_LISTEN
    jne     .have_conn

    ; ---- LISTEN: accept a SYN ----
    test    ebx, F_RST | F_ACK
    jnz     .ret
    test    ebx, F_SYN
    jz      .ret
    mov     eax, [r13 + 12]
    mov     [rel tcb_rip], eax
    mov     ax, [r14]
    mov     [rel tcb_rport], ax
    mov     eax, [r12 + 6]
    mov     [rel tcb_rmac], eax
    mov     ax, [r12 + 10]
    mov     [rel tcb_rmac + 4], ax
    lea     eax, [r8d + 1]
    mov     [rel rcv_nxt], eax
    rdtsc
    mov     [rel iss], eax
    mov     [rel snd_una], eax
    mov     [rel snd_nxt], eax
    mov     [rel snd_wnd], r10d
    mov     dword [rel s_start], 0
    mov     dword [rel s_count], 0
    mov     dword [rel r_head], 0
    mov     dword [rel r_count], 0
    mov     byte [rel fin_pending], 0
    mov     byte [rel fin_sent], 0
    mov     dword [rel retries], 0
    ; MSS option (kind 2, len 4)
    mov     dword [rel tcb_mss], 536
    lea     rsi, [r14 + 20]
    lea     rdi, [r14 + rbp]
.opt_lp:
    cmp     rsi, rdi
    jae     .opt_done
    movzx   eax, byte [rsi]
    test    eax, eax                    ; end of options
    jz      .opt_done
    cmp     eax, 1                      ; NOP
    jne     .opt_kind
    inc     rsi
    jmp     .opt_lp
.opt_kind:
    movzx   ecx, byte [rsi + 1]
    cmp     ecx, 2
    jb      .opt_done
    cmp     eax, 2
    jne     .opt_next
    cmp     ecx, 4
    jne     .opt_next
    movzx   eax, word [rsi + 2]
    xchg    al, ah
    cmp     eax, TCP_MSS_MAX
    jbe     .mss_ok
    mov     eax, TCP_MSS_MAX
.mss_ok:
    cmp     eax, 64
    jb      .opt_next
    mov     [rel tcb_mss], eax
.opt_next:
    add     rsi, rcx
    jmp     .opt_lp
.opt_done:
    mov     dword [rel tcb_state], TCP_SYN_RCVD
    call    send_synack
    call    rto_arm_init
    jmp     .ret

.have_conn:
    mov     eax, [r13 + 12]
    cmp     eax, [rel tcb_rip]
    jne     .other
    mov     ax, [r14]
    cmp     ax, [rel tcb_rport]
    jne     .other
    test    ebx, F_RST
    jz      .no_rst
    call    tcb_reset
    jmp     .ret
.no_rst:
    cmp     dword [rel tcb_state], TCP_SYN_SENT
    jne     .not_syn_sent
    ; tcp_connect: wait for SYN+ACK acking our SYN
    mov     eax, ebx
    and     eax, F_SYN | F_ACK
    cmp     eax, F_SYN | F_ACK
    jne     .ret
    mov     eax, [rel iss]
    inc     eax
    cmp     r9d, eax
    jne     .ret
    mov     [rel snd_una], eax
    mov     [rel snd_nxt], eax
    mov     [rel snd_wnd], r10d
    lea     eax, [r8d + 1]
    mov     [rel rcv_nxt], eax
    mov     dword [rel tcb_state], TCP_ESTAB
    mov     qword [rel rto_deadline], 0
    mov     dword [rel retries], 0
    call    send_ack
    jmp     .ret
.not_syn_sent:
    cmp     dword [rel tcb_state], TCP_SYN_RCVD
    jne     .ack_proc
    test    ebx, F_ACK
    jnz     .synrcvd_ack
    test    ebx, F_SYN
    jz      .ret
    call    send_synack                 ; retransmitted SYN
    jmp     .ret
.other:
    ; A SYN of another connection. One connection at a time: while ours only
    ; waits for the ACK of its FIN (LAST_ACK) the SYN is kept (net_poll
    ; replays it once the TCB is back in LISTEN: the network may deliver it
    ; before the last ACKs of the closing connection); otherwise, or with one
    ; already kept, it is refused with a RST at once instead of being left to
    ; the client's SYN retransmission timer.
    mov     eax, ebx
    and     eax, F_SYN | F_ACK | F_RST
    cmp     eax, F_SYN
    jne     .ret
    cmp     dword [rel tcb_state], TCP_LAST_ACK
    jne     .refuse
    cmp     dword [rel pend_len], 0
    je      .keep
    mov     eax, [r13 + 12]             ; the kept SYN, retransmitted: keep waiting
    cmp     eax, [rel pend_rip]
    jne     .refuse
    mov     ax, [r14]
    cmp     ax, [rel pend_rport]
    je      .ret
    jmp     .refuse
.keep:
    mov     eax, [r13 + 12]
    mov     [rel pend_rip], eax
    mov     ax, [r14]
    mov     [rel pend_rport], ax
    mov     rcx, r14
    sub     rcx, r12
    add     ecx, r15d                   ; frame length up to the TCP segment end
    cmp     ecx, PEND_MAX
    ja      .refuse
    mov     [rel pend_len], ecx
    mov     rsi, r12
    lea     rdi, [rel pend_frame]
    cld
    rep     movsb
    jmp     .ret
.refuse:
    call    send_rst_syn
    jmp     .ret
.synrcvd_ack:
    mov     eax, [rel iss]
    inc     eax
    cmp     r9d, eax
    jne     .ret
    mov     [rel snd_una], eax
    mov     [rel snd_nxt], eax
    mov     [rel snd_wnd], r10d
    mov     dword [rel tcb_state], TCP_ESTAB
    mov     qword [rel rto_deadline], 0
    mov     dword [rel retries], 0
    mov     dword [rel g_tcp_new_conn], 1

.ack_proc:
    test    ebx, F_ACK
    jz      .data
    mov     eax, r9d
    sub     eax, [rel snd_una]          ; newly acked (mod 2^32)
    jz      .wnd
    mov     ecx, [rel snd_nxt]
    sub     ecx, [rel snd_una]          ; in flight
    cmp     eax, ecx
    ja      .wnd                        ; acks something never sent: ignore
    mov     edx, eax                    ; data bytes acked
    cmp     byte [rel fin_sent], 0
    je      .ack_data
    mov     ecx, [rel fin_seq]
    inc     ecx
    cmp     r9d, ecx
    jne     .ack_data
    dec     edx                         ; our FIN is acked too
    mov     byte [rel fin_acked], 1
.ack_data:
    mov     ecx, [rel s_start]
    add     ecx, edx
    and     ecx, SBUF_SIZE - 1
    mov     [rel s_start], ecx
    sub     [rel s_count], edx
    mov     [rel snd_una], r9d
    mov     dword [rel retries], 0
    mov     qword [rel rto_ns], RTO_INIT_NS
    mov     qword [rel rto_deadline], 0
    mov     eax, [rel snd_nxt]
    cmp     eax, r9d
    je      .acked_all
    call    rto_arm
.acked_all:
    cmp     byte [rel fin_acked], 0
    je      .wnd
    cmp     dword [rel tcb_state], TCP_LAST_ACK
    jne     .wnd
    ; our FIN is acked: closed. A FIN riding on this segment (we closed first)
    ; gets its ACK before the reset, or the peer would keep resending it.
    test    ebx, F_FIN
    jz      .closed
    mov     eax, r8d
    add     eax, [rsp + 8]
    inc     eax
    mov     [rel rcv_nxt], eax
    call    send_ack
.closed:
    call    tcb_reset
    jmp     .ret
.wnd:
    mov     [rel snd_wnd], r10d

.data:
    mov     rcx, [rsp + 8]              ; data length
    test    ecx, ecx
    jz      .fin
    mov     qword [rsp + 16], 1         ; always ACK data (in or out of order)
    cmp     dword [rel tcb_state], TCP_ESTAB
    jne     .fin
    cmp     r8d, [rel rcv_nxt]
    jne     .fin                        ; out of order / duplicate: dup ACK
    mov     rsi, [rsp + 0]
    mov     edx, ecx
    cmp     dword [rel g_net_mode], 1
    jne     .to_rbuf
    call    sbuf_append                 ; echo: straight into the send ring
    jmp     .accepted
.to_rbuf:
    call    rbuf_append
.accepted:
    add     [rel rcv_nxt], eax
    mov     ecx, eax
    add     r8d, ecx                    ; seq of the next unaccepted byte
    cmp     rcx, [rsp + 8]
    jne     .out                        ; partially accepted: ignore FIN for now
    mov     qword [rsp + 8], 0          ; all data consumed: r8d = segment end

.fin:
    test    ebx, F_FIN
    jz      .out
    mov     eax, r8d
    add     eax, [rsp + 8]
    cmp     eax, [rel rcv_nxt]
    jne     .out
    cmp     dword [rel tcb_state], TCP_LAST_ACK
    jne     .fin_estab
    inc     dword [rel rcv_nxt]         ; we closed first: just ACK the peer's FIN
    mov     qword [rsp + 16], 1
    jmp     .out
.fin_estab:
    cmp     dword [rel tcb_state], TCP_ESTAB
    jne     .out
    inc     dword [rel rcv_nxt]         ; FIN consumes one sequence number
    mov     dword [rel tcb_state], TCP_CLOSE_WAIT
    mov     byte [rel fin_pending], 1   ; close after the queued data
    mov     qword [rsp + 16], 1

.out:
    call    tcp_output
    test    eax, eax
    jnz     .ret
    cmp     qword [rsp + 16], 0
    je      .ret
    call    send_ack
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Send path
; ----------------------------------------------------------------------------
; int tcp_output(void) -> eax = 1 if a segment was sent
tcp_output:
    push    rbx
    push    r12
    xor     r12d, r12d                  ; sent
    mov     eax, [rel tcb_state]
    cmp     eax, TCP_ESTAB
    je      .lp
    cmp     eax, TCP_CLOSE_WAIT
    jne     .done
.lp:
    cmp     byte [rel fin_sent], 0
    jne     .done
    mov     ebx, [rel snd_nxt]
    sub     ebx, [rel snd_una]          ; in flight
    mov     eax, [rel s_count]
    sub     eax, ebx                    ; unsent
    jbe     .maybe_fin
    mov     ecx, [rel snd_wnd]
    sub     ecx, ebx                    ; window room
    jbe     .done
    cmp     eax, ecx
    jbe     .w1
    mov     eax, ecx
.w1:
    cmp     eax, [rel tcb_mss]
    jbe     .w2
    mov     eax, [rel tcb_mss]
.w2:
    mov     ecx, eax                    ; segment length
    mov     edx, [rel s_start]
    add     edx, ebx
    and     edx, SBUF_SIZE - 1          ; ring offset
    mov     edi, F_ACK | F_PSH
    mov     esi, [rel snd_nxt]
    push    rcx
    sub     rsp, 8
    call    send_segment
    add     rsp, 8
    pop     rcx
    test    eax, eax
    jz      .sent
    mov     byte [rel tx_blocked], 1    ; NIC ring full: net_poll sends the rest
    jmp     .done
.sent:
    add     [rel snd_nxt], ecx
    mov     r12d, 1
    cmp     qword [rel rto_deadline], 0
    jne     .lp
    call    rto_arm
    jmp     .lp
.maybe_fin:
    cmp     byte [rel fin_pending], 0
    je      .done
    mov     edi, F_FIN | F_ACK
    mov     esi, [rel snd_nxt]
    xor     edx, edx
    xor     ecx, ecx
    call    send_segment
    mov     eax, [rel snd_nxt]
    mov     [rel fin_seq], eax
    inc     dword [rel snd_nxt]
    mov     byte [rel fin_sent], 1
    mov     dword [rel tcb_state], TCP_LAST_ACK
    mov     r12d, 1
    call    rto_arm
.done:
    mov     eax, r12d
    pop     r12
    pop     rbx
    ret

; send_rst_syn: RST|ACK to the SYN in tcp_input (frame r12, ip r13, seg r14,
; seq r8d) without touching the connection: the TCB's peer fields are swapped
; for the segment's around send_segment.
send_rst_syn:
    push    rbx
    mov     eax, [rel tcb_rip]
    mov     [rel rst_save], eax
    mov     ax, [rel tcb_rport]
    mov     [rel rst_save + 4], ax
    mov     eax, [rel tcb_rmac]
    mov     [rel rst_save + 6], eax
    mov     ax, [rel tcb_rmac + 4]
    mov     [rel rst_save + 10], ax
    mov     eax, [rel rcv_nxt]
    mov     [rel rst_save + 12], eax
    mov     eax, [r13 + 12]
    mov     [rel tcb_rip], eax
    mov     ax, [r14]
    mov     [rel tcb_rport], ax
    mov     eax, [r12 + 6]
    mov     [rel tcb_rmac], eax
    mov     ax, [r12 + 10]
    mov     [rel tcb_rmac + 4], ax
    lea     eax, [r8d + 1]
    mov     [rel rcv_nxt], eax
    mov     edi, F_RST | F_ACK
    xor     esi, esi
    xor     edx, edx
    xor     ecx, ecx
    call    send_segment
    mov     eax, [rel rst_save]
    mov     [rel tcb_rip], eax
    mov     ax, [rel rst_save + 4]
    mov     [rel tcb_rport], ax
    mov     eax, [rel rst_save + 6]
    mov     [rel tcb_rmac], eax
    mov     ax, [rel rst_save + 10]
    mov     [rel tcb_rmac + 4], ax
    mov     eax, [rel rst_save + 12]
    mov     [rel rcv_nxt], eax
    pop     rbx
    ret

send_ack:
    mov     edi, F_ACK
    mov     esi, [rel snd_nxt]
    xor     edx, edx
    xor     ecx, ecx
    jmp     send_segment

send_syn:
    mov     edi, F_SYN
    mov     esi, [rel iss]
    xor     edx, edx
    xor     ecx, ecx
    jmp     send_segment

send_synack:
    mov     edi, F_SYN | F_ACK
    mov     esi, [rel iss]
    xor     edx, edx
    xor     ecx, ecx
    jmp     send_segment

; send_segment(flags edi, seq esi, sbuf ring offset edx, len ecx)
send_segment:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12d, edi                   ; flags
    mov     r13d, esi                   ; seq
    mov     r14d, ecx                   ; data length
    mov     ebp, 20                     ; tcp header length
    test    r12d, F_SYN
    jz      .hl
    mov     ebp, 24                     ; + MSS option
.hl:
    lea     r8, [rel txbuf]
    mov     eax, [rel tcb_rmac]
    mov     [r8], eax
    mov     ax, [rel tcb_rmac + 4]
    mov     [r8 + 4], ax
    call    put_src_mac
    mov     word [r8 + 12], 0x0008
    lea     ebx, [ebp + r14d + 20]      ; ip total length
    push    rdx
    mov     edi, [rel tcb_rip]
    mov     al, 6
    call    put_ip_hdr
    pop     rdx

    lea     r9, [r8 + 34]               ; tcp header
    mov     ax, [rel port_be]
    mov     [r9], ax
    mov     ax, [rel tcb_rport]
    mov     [r9 + 2], ax
    mov     eax, r13d
    bswap   eax
    mov     [r9 + 4], eax
    mov     eax, [rel rcv_nxt]
    bswap   eax
    mov     [r9 + 8], eax
    mov     eax, ebp
    shl     eax, 2                      ; (hlen / 4) << 4
    mov     [r9 + 12], al
    mov     [r9 + 13], r12b
    call    rcv_window
    xchg    al, ah
    mov     [r9 + 14], ax
    mov     dword [r9 + 16], 0          ; checksum, urgent
    cmp     ebp, 24
    jne     .no_opt
    mov     dword [r9 + 20], 0xB4050402 ; MSS = 1460
.no_opt:
    ; payload from the send ring (may wrap)
    lea     rdi, [r9 + rbp]
    mov     ecx, r14d
    test    ecx, ecx
    jz      .csum
    lea     rsi, [rel sbuf]
    mov     eax, SBUF_SIZE
    sub     eax, edx                    ; bytes until ring end
    add     rsi, rdx
    cmp     ecx, eax
    jbe     .one
    mov     ecx, eax
    rep     movsb
    lea     rsi, [rel sbuf]
    mov     ecx, r14d
    sub     ecx, eax
.one:
    rep     movsb
.csum:
    ; pseudo header: src, dst, zero/proto, tcp length
    lea     ecx, [ebp + r14d]           ; tcp length
    movzx   edx, word [r8 + 26]
    movzx   eax, word [r8 + 28]
    add     edx, eax
    movzx   eax, word [r8 + 30]
    add     edx, eax
    movzx   eax, word [r8 + 32]
    add     edx, eax
    add     edx, 0x0600                 ; bytes 00 06 as a little-endian word
    mov     eax, ecx
    xchg    al, ah
    add     edx, eax
    mov     rdi, r9
    mov     esi, ecx
    call    csum_add
    call    csum_fold
    mov     [r9 + 16], ax
    lea     ecx, [ebp + r14d + 34]
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    jmp     tx_frame

; eax = advertised receive window (free buffer space, <= 65535)
rcv_window:
    mov     eax, RBUF_SIZE
    sub     eax, [rel r_count]
    cmp     dword [rel g_net_mode], 1
    jne     .ok
    mov     eax, SBUF_SIZE - 1
    sub     eax, [rel s_count]
.ok:
    cmp     eax, 65535
    jbe     .r
    mov     eax, 65535
.r:
    ret

; ----------------------------------------------------------------------------
; Timers / connection reset
; ----------------------------------------------------------------------------
tcp_timer:
    mov     rax, [rel rto_deadline]
    test    rax, rax
    jz      .ret
    push    rbx
    mov     rbx, rax
    call    timer_ns
    cmp     rax, rbx
    pop     rbx
    jb      .ret
    inc     dword [rel retries]
    cmp     dword [rel retries], TCP_MAX_RETRIES
    ja      tcb_reset
    mov     rax, [rel rto_ns]
    add     rax, rax
    mov     rcx, RTO_MAX_NS
    cmp     rax, rcx
    jbe     .rto_ok
    mov     rax, rcx
.rto_ok:
    mov     [rel rto_ns], rax
    call    rto_arm
    cmp     dword [rel tcb_state], TCP_SYN_SENT
    je      send_syn
    cmp     dword [rel tcb_state], TCP_SYN_RCVD
    jne     .gbn
    jmp     send_synack
.gbn:
    ; go-back-N: resend everything from snd_una (FIN included)
    mov     eax, [rel snd_una]
    mov     [rel snd_nxt], eax
    cmp     byte [rel fin_sent], 0
    je      .resend
    mov     byte [rel fin_sent], 0
    mov     dword [rel tcb_state], TCP_CLOSE_WAIT
.resend:
    jmp     tcp_output
.ret:
    ret

rto_arm_init:
    mov     qword [rel rto_ns], RTO_INIT_NS
rto_arm:
    call    timer_ns
    add     rax, [rel rto_ns]
    mov     [rel rto_deadline], rax
    ret

tcb_reset:
    mov     dword [rel tcb_state], TCP_LISTEN
    mov     qword [rel rto_deadline], 0
    mov     dword [rel s_count], 0
    mov     dword [rel r_count], 0
    mov     byte [rel fin_sent], 0
    mov     byte [rel fin_pending], 0
    mov     byte [rel fin_acked], 0
    ret

; ----------------------------------------------------------------------------
; Buffers
; ----------------------------------------------------------------------------
; eax = bytes appended: sbuf_append(src rsi, len edx)
sbuf_append:
    mov     eax, SBUF_SIZE - 1
    sub     eax, [rel s_count]          ; free
    cmp     edx, eax
    jbe     .n
    mov     edx, eax
.n:
    push    rdx
    mov     ecx, [rel s_start]
    add     ecx, [rel s_count]
    and     ecx, SBUF_SIZE - 1          ; write offset
    lea     rdi, [rel sbuf]
.lp:
    test    edx, edx
    jz      .done
    mov     al, [rsi]
    mov     [rdi + rcx], al
    inc     rsi
    inc     ecx
    and     ecx, SBUF_SIZE - 1
    dec     edx
    jmp     .lp
.done:
    pop     rax
    add     [rel s_count], eax
    ret

; eax = bytes appended: rbuf_append(src rsi, len edx)
rbuf_append:
    mov     eax, RBUF_SIZE
    sub     eax, [rel r_count]
    cmp     edx, eax
    jbe     .n
    mov     edx, eax
.n:
    push    rdx
    mov     ecx, [rel r_head]
    add     ecx, [rel r_count]
    and     ecx, RBUF_SIZE - 1
    lea     rdi, [rel rbuf]
.lp:
    test    edx, edx
    jz      .done
    mov     al, [rsi]
    mov     [rdi + rcx], al
    inc     rsi
    inc     ecx
    and     ecx, RBUF_SIZE - 1
    dec     edx
    jmp     .lp
.done:
    pop     rax
    add     [rel r_count], eax
    ret

; ----------------------------------------------------------------------------
; Application API
; ----------------------------------------------------------------------------
; int tcp_getc(void) -> eax = byte or -1
tcp_getc:
    cmp     dword [rel r_count], 0
    je      .none
    mov     ecx, [rel r_head]
    lea     rdx, [rel rbuf]
    movzx   eax, byte [rdx + rcx]
    inc     ecx
    and     ecx, RBUF_SIZE - 1
    mov     [rel r_head], ecx
    dec     dword [rel r_count]
    ret
.none:
    mov     eax, -1
    ret

; uint64 tcp_read(void *buf rdi, uint64 max rsi) -> rax = bytes taken from the
; receive ring (0 when empty)
tcp_read:
    mov     eax, [rel r_count]
    cmp     rax, rsi
    jbe     .n
    mov     rax, rsi
.n:
    mov     r8, rax                     ; n
    mov     ecx, [rel r_head]
    lea     rdx, [rel rbuf]
    xor     r9d, r9d
.lp:
    cmp     r9, r8
    jae     .done
    mov     r10b, [rdx + rcx]
    mov     [rdi + r9], r10b
    inc     r9
    inc     ecx
    and     ecx, RBUF_SIZE - 1
    jmp     .lp
.done:
    mov     [rel r_head], ecx
    sub     [rel r_count], r8d
    mov     rax, r8
    ret

; void tcp_close(void): active close - FIN after the queued data. The
; connection returns to LISTEN when the FIN is acked (no TIME_WAIT: one
; connection at a time, and the peer's next connection uses a new port).
tcp_close:
    cmp     dword [rel tcb_state], TCP_ESTAB
    je      .fin
    cmp     dword [rel tcb_state], TCP_CLOSE_WAIT
    jne     .ret
.fin:
    mov     byte [rel fin_pending], 1
    cmp     dword [rel in_poll], 0
    jne     .ret
    call    tcp_output
    call    net_poll
.ret:
    ret

; int tcp_is_open(void) -> eax = 1 while a connection is established
tcp_is_open:
    xor     eax, eax
    cmp     dword [rel tcb_state], TCP_ESTAB
    sete    al
    ret

; int tcp_take_new_conn(void) -> eax = 1 once per new connection
tcp_take_new_conn:
    xor     eax, eax
    xchg    eax, [rel g_tcp_new_conn]
    ret

; void tcp_write(const void *buf rdi, uint64 len rsi): queue + send, blocking
; on a full send ring (polling the NIC), dropped after WRITE_STALL_NS.
tcp_write:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    cmp     dword [rel in_poll], 0      ; never from inside the stack
    jne     .ret
    call    timer_ns
    mov     rbx, rax
.lp:
    test    r13, r13
    jz      .flush
    cmp     dword [rel tcb_state], TCP_ESTAB
    jne     .ret
    mov     rsi, r12
    mov     edx, r13d
    cmp     r13, 0x10000
    jb      .app
    mov     edx, 0x10000
.app:
    call    sbuf_append
    add     r12, rax
    sub     r13, rax
    call    tcp_output
    test    r13, r13
    jz      .flush
    call    net_poll                    ; wait for ACKs
    call    timer_ns
    sub     rax, rbx
    mov     rcx, WRITE_STALL_NS
    cmp     rax, rcx
    jb      .lp
    jmp     .ret
.flush:
    call    net_poll
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; int tcp_connect(ip edi (network order), port esi, local port edx) -> eax =
; 0 once established, -1 (busy, refused, 2 s timeout). Frames go to the
; gateway MAC learned from DHCP. While it lasts the server port is not
; listening; net_listen() restores it after the connection is closed.
tcp_connect:
    push    rbx
    push    r12
    sub     rsp, 8
    cmp     dword [rel tcb_state], TCP_LISTEN
    jne     .fail
    mov     [rel tcb_rip], edi
    mov     eax, esi
    xchg    al, ah
    mov     [rel tcb_rport], ax
    mov     eax, edx
    xchg    al, ah
    mov     [rel port_be], ax
    lea     rax, [rel g_gw_mac]
    mov     ecx, [rax]
    mov     [rel tcb_rmac], ecx
    mov     cx, [rax + 4]
    mov     [rel tcb_rmac + 4], cx
    xor     eax, eax
    mov     [rel s_start], eax
    mov     [rel s_count], eax
    mov     [rel r_head], eax
    mov     [rel r_count], eax
    mov     [rel rcv_nxt], eax
    mov     [rel snd_wnd], eax
    mov     [rel retries], eax
    mov     byte [rel fin_pending], 0
    mov     byte [rel fin_sent], 0
    mov     byte [rel fin_acked], 0
    mov     dword [rel tcb_mss], 536
    rdtsc
    mov     [rel iss], eax
    mov     [rel snd_una], eax
    mov     [rel snd_nxt], eax
    mov     dword [rel tcb_state], TCP_SYN_SENT
    call    send_syn
    call    rto_arm_init
    call    timer_ns
    mov     r12, rax
    mov     rax, 2000000000
    add     r12, rax
.wait:
    call    net_poll
    cmp     dword [rel tcb_state], TCP_ESTAB
    je      .ok
    cmp     dword [rel tcb_state], TCP_LISTEN
    je      .fail                       ; reset by the peer
    call    timer_ns
    cmp     rax, r12
    jb      .wait
    call    tcb_reset
.fail:
    mov     eax, -1
    jmp     .ret
.ok:
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; DHCP client
; ----------------------------------------------------------------------------
%define DHCP_DISCOVER   1
%define DHCP_OFFER      2
%define DHCP_REQUEST    3
%define DHCP_ACK        5
%define DHCP_NAK        6
; dhcp_state: 1 discovering, 2 offered, 3 requesting, 4 bound

; int dhcp_run(void) -> eax = 0 with g_net_ip and g_gw_mac set, -1 after 4 tries
dhcp_run:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     byte [rel dhcp_active], 1
    rdtsc
    mov     [rel dhcp_xid], eax
    mov     ebx, 4                      ; attempts
.try:
    mov     dword [rel dhcp_state], 1
    mov     eax, DHCP_DISCOVER
    call    dhcp_send
    mov     edi, 2
    call    dhcp_wait
    cmp     dword [rel dhcp_state], 2
    jne     .again
    mov     dword [rel dhcp_state], 3
    mov     eax, DHCP_REQUEST
    call    dhcp_send
    mov     edi, 4
    call    dhcp_wait
    cmp     dword [rel dhcp_state], 4
    je      .bound
.again:
    dec     ebx
    jnz     .try
    mov     byte [rel dhcp_active], 0
    mov     eax, -1
    jmp     .ret
.bound:
    mov     byte [rel dhcp_active], 0
    mov     eax, [rel dhcp_yiaddr]
    mov     [rel g_net_ip], eax
    lea     rsi, [rel msg_dhcp]
    call    log_str
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; dhcp_wait(state edi): poll up to 2 s until dhcp_state == edi
dhcp_wait:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    call    timer_ns
    mov     r12, rax
    mov     rax, 2000000000
    add     r12, rax
.lp:
    call    net_poll
    cmp     [rel dhcp_state], ebx
    je      .ret
    call    timer_ns
    cmp     rax, r12
    jb      .lp
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; dhcp_send(message type eax): broadcast DISCOVER / REQUEST (300-byte BOOTP)
dhcp_send:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12d, eax
    lea     r8, [rel txbuf]
    mov     rdi, r8
    mov     ecx, 42 + 300
    xor     eax, eax
    rep     stosb
    mov     dword [r8], 0xFFFFFFFF      ; eth dst: broadcast
    mov     word [r8 + 4], 0xFFFF
    call    put_src_mac
    mov     word [r8 + 12], 0x0008
    mov     ebx, 20 + 8 + 300
    mov     edi, 0xFFFFFFFF             ; 255.255.255.255 (src 0.0.0.0: no ip yet)
    mov     al, 17
    call    put_ip_hdr
    mov     word [r8 + 34], 0x4400      ; UDP 68 -> 67, length 308, no checksum
    mov     word [r8 + 36], 0x4300
    mov     word [r8 + 38], 0x3401
    lea     r9, [r8 + 42]               ; BOOTP
    mov     dword [r9], 0x00060101      ; op 1, htype 1, hlen 6, hops 0
    mov     eax, [rel dhcp_xid]
    mov     [r9 + 4], eax
    mov     word [r9 + 10], 0x0080      ; flags: broadcast reply
    lea     rax, [rel net_mac]
    mov     ecx, [rax]
    mov     [r9 + 28], ecx              ; chaddr
    mov     cx, [rax + 4]
    mov     [r9 + 32], cx
    mov     dword [r9 + 236], 0x63538263 ; magic cookie 99.130.83.99
    lea     rdi, [r9 + 240]
    mov     byte [rdi], 53              ; message type
    mov     byte [rdi + 1], 1
    mov     [rdi + 2], r12b
    add     rdi, 3
    cmp     r12d, DHCP_REQUEST
    jne     .params
    mov     byte [rdi], 50              ; requested address
    mov     byte [rdi + 1], 4
    mov     eax, [rel dhcp_yiaddr]
    mov     [rdi + 2], eax
    mov     byte [rdi + 6], 54          ; server identifier
    mov     byte [rdi + 7], 4
    mov     eax, [rel dhcp_server]
    mov     [rdi + 8], eax
    add     rdi, 12
.params:
    mov     dword [rdi], 0x03010237     ; 55, len 2: subnet mask (1), router (3)
    mov     byte [rdi + 4], 255         ; end
    mov     ecx, 42 + 300
    add     rsp, 8
    pop     r12
    pop     rbx
    jmp     tx_frame

; dhcp_input(frame rdi, bootp rsi, len ecx): OFFER / ACK / NAK for our xid
dhcp_input:
    cmp     ecx, 240
    jb      .ret
    cmp     byte [rsi], 2               ; BOOTREPLY
    jne     .ret
    mov     eax, [rel dhcp_xid]
    cmp     [rsi + 4], eax
    jne     .ret
    cmp     dword [rsi + 236], 0x63538263
    jne     .ret
    ; options: message type (53), server identifier (54)
    xor     r10d, r10d                  ; type
    xor     r11d, r11d                  ; server id
    lea     r8, [rsi + 240]
    lea     r9, [rsi + rcx]
.opt:
    cmp     r8, r9
    jae     .opts_done
    movzx   eax, byte [r8]
    cmp     eax, 255
    je      .opts_done
    test    eax, eax
    jnz     .opt_len
    inc     r8                          ; pad
    jmp     .opt
.opt_len:
    lea     rdx, [r8 + 2]
    cmp     rdx, r9
    ja      .opts_done
    movzx   edx, byte [r8 + 1]
    cmp     eax, 53
    jne     .opt_54
    mov     r10b, [r8 + 2]
.opt_54:
    cmp     eax, 54
    jne     .opt_next
    cmp     edx, 4
    jne     .opt_next
    mov     r11d, [r8 + 2]
.opt_next:
    lea     r8, [r8 + rdx + 2]
    jmp     .opt
.opts_done:
    cmp     r10d, DHCP_OFFER
    jne     .not_offer
    cmp     dword [rel dhcp_state], 1
    jne     .ret
    mov     eax, [rsi + 16]             ; yiaddr
    mov     [rel dhcp_yiaddr], eax
    mov     [rel dhcp_server], r11d
    mov     dword [rel dhcp_state], 2
    jmp     .gw
.not_offer:
    cmp     dword [rel dhcp_state], 3
    jne     .ret
    cmp     r10d, DHCP_NAK
    jne     .not_nak
    mov     dword [rel dhcp_state], 0   ; start over
    ret
.not_nak:
    cmp     r10d, DHCP_ACK
    jne     .ret
    mov     eax, [rsi + 16]
    mov     [rel dhcp_yiaddr], eax
    mov     dword [rel dhcp_state], 4
.gw:
    mov     eax, [rdi + 6]              ; the reply's source MAC = the gateway
    mov     [rel g_gw_mac], eax
    mov     ax, [rdi + 10]
    mov     [rel g_gw_mac + 4], ax
.ret:
    ret

; void net_greet(void): banner + prompt for a new chat client
net_greet:
    lea     rdi, [rel msg_greet]
    mov     esi, msg_greet_len
    jmp     tcp_write

; ----------------------------------------------------------------------------
; Helpers
; ----------------------------------------------------------------------------
; put_src_mac: frame r8 + 6 = our MAC
put_src_mac:
    lea     rax, [rel net_mac]
    mov     ecx, [rax]
    mov     [r8 + 6], ecx
    mov     cx, [rax + 4]
    mov     [r8 + 10], cx
    ret

; put_ip_hdr(frame r8, total length ebx, dst ip edi, proto al) -> 20 B at r8+14
put_ip_hdr:
    push    rdx
    mov     word [r8 + 14], 0x0045      ; version 4, ihl 5, tos 0
    mov     ecx, ebx
    xchg    cl, ch
    mov     [r8 + 16], cx
    mov     cx, [rel ip_id]
    inc     word [rel ip_id]
    xchg    cl, ch
    mov     [r8 + 18], cx
    mov     word [r8 + 20], 0x0040      ; DF
    mov     byte [r8 + 22], 64          ; TTL
    mov     [r8 + 23], al               ; protocol
    mov     word [r8 + 24], 0
    mov     eax, [rel g_net_ip]
    mov     [r8 + 26], eax
    mov     [r8 + 30], edi
    push    rdi
    push    rsi
    lea     rdi, [r8 + 14]
    mov     esi, 20
    xor     edx, edx
    call    csum_add
    call    csum_fold
    mov     [r8 + 24], ax
    pop     rsi
    pop     rdi
    pop     rdx
    ret

; csum_add(ptr rdi, len esi, partial edx) -> eax = 32-bit partial sum of
; little-endian 16-bit words (byte-order independent ones' complement)
csum_add:
    mov     eax, edx
.lp:
    cmp     esi, 2
    jb      .tail
    movzx   ecx, word [rdi]
    add     eax, ecx
    adc     eax, 0
    add     rdi, 2
    sub     esi, 2
    jmp     .lp
.tail:
    test    esi, esi
    jz      .ret
    movzx   ecx, byte [rdi]
    add     eax, ecx
    adc     eax, 0
.ret:
    ret

; csum_fold(eax partial) -> ax = ~folded
csum_fold:
    mov     ecx, eax
    shr     ecx, 16
    and     eax, 0xFFFF
    add     eax, ecx
    mov     ecx, eax
    shr     ecx, 16
    add     eax, ecx
    not     eax
    and     eax, 0xFFFF
    ret

; tx_frame(txbuf r8, len ecx): pad to 60 bytes, hand to the NIC
tx_frame:
    cmp     ecx, 60
    jae     .send
    lea     rdi, [r8 + rcx]
    mov     edx, 60
    sub     edx, ecx
    push    rcx
    mov     ecx, edx
    xor     eax, eax
    rep     stosb
    pop     rcx
    mov     ecx, 60
.send:
    mov     rdi, r8
    mov     esi, ecx
    jmp     nic_send

; Logging straight to COM1/VGA (never mirrored to TCP)
log_str:
    mov     rdi, rsi
    jmp     console_write_cstr

log_hex8:
    lea     rax, [rel hexd]
    mov     ecx, edi
    shr     ecx, 4
    and     ecx, 15
    mov     cl, [rax + rcx]
    mov     [rel numbuf], cl
    and     edi, 15
    mov     cl, [rax + rdi]
    mov     [rel numbuf + 1], cl
    mov     byte [rel numbuf + 2], 0
    lea     rsi, [rel numbuf]
    jmp     log_str

log_dec:
    mov     eax, edi
    lea     rsi, [rel numbuf + 15]
    mov     byte [rsi], 0
    mov     ecx, 10
.lp:
    xor     edx, edx
    div     ecx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    eax, eax
    jnz     .lp
    jmp     log_str

section .rodata
hexd:       db "0123456789abcdef"
msg_probe:  db "[net] probing for a NIC ...", 10, 0
msg_nic:    db "[net] nic=", 0
msg_mac:    db " mac=", 0
msg_ip:     db " ip=", 0
msg_tcp:    db " tcp=", 0
msg_nonic:  db "[net] no usable NIC found", 10, 0
msg_nodhcp: db "[net] no DHCP reply (and no ip= on the cmdline)", 10, 0
msg_dhcp:   db "[net] address from DHCP", 10, 0
; nic_type -> name (shared/net/nic.asm table ids)
str_nic:    db "nic", 0
str_r8169:  db "r8169", 0
str_e1000:  db "e1000", 0
str_rtl:    db "rtl8139", 0
str_virtio: db "virtio", 0
str_usb:    db "usb-ecm", 0
str_i219:   db "i219", 0
str_ena:    db "ena", 0
align 8
nic_names:  dq str_nic, str_r8169, str_e1000, str_rtl, str_virtio, str_usb, str_i219, str_ena
NIC_NAMES   equ ($ - nic_names) / 8
str_colon:  db ":", 0
str_dot:    db ".", 0
str_nl:     db 10, 0
msg_greet:  db "asm-llm OS (bare-metal Qwen3-0.6B, no Linux) - connected over TCP.", 10
            db "Type a message and press Enter. Commands: /clear /think /nothink /help", 10
            db "asm-llm> "
msg_greet_len equ $ - msg_greet

section .bss
alignb 64
txbuf:          resb 2048
sbuf:           resb SBUF_SIZE
rbuf:           resb RBUF_SIZE
alignb 8
rx_frame:       resb RX_FRAME_MAX       ; nic_recv copies each frame here
pend_frame:     resb PEND_MAX           ; one SYN kept while the TCB is in LAST_ACK
pend_len:       resd 1
pend_rip:       resd 1
pend_rport:     resw 1
rst_save:       resb 16                 ; send_rst_syn: the TCB's peer fields
rto_deadline:   resq 1
rto_ns:         resq 1
g_net_mode:     resd 1                  ; 0 off, 1 echo, 2 chat, 3 http
g_net_ip:       resd 1                  ; network byte order
g_net_port:     resd 1
g_net_up:       resd 1
g_tcp_new_conn: resd 1
in_poll:        resd 1
tx_blocked:     resb 1                  ; tcp_output stopped on a full NIC TX ring
tcb_state:      resd 1
tcb_rip:        resd 1
tcb_mss:        resd 1
snd_una:        resd 1
snd_nxt:        resd 1
snd_wnd:        resd 1
iss:            resd 1
rcv_nxt:        resd 1
fin_seq:        resd 1
retries:        resd 1
s_start:        resd 1
s_count:        resd 1
r_head:         resd 1
r_count:        resd 1
tcb_rport:      resw 1
port_be:        resw 1
ip_id:          resw 1
tcb_rmac:       resb 8
net_mac:        resb 8
fin_pending:    resb 1
fin_sent:       resb 1
fin_acked:      resb 1
numbuf:         resb 16
g_gw_mac:       resb 8                  ; gateway (DHCP server's frame source)
dhcp_state:     resd 1
dhcp_xid:       resd 1
dhcp_yiaddr:    resd 1
dhcp_server:    resd 1
dhcp_active:    resb 1
