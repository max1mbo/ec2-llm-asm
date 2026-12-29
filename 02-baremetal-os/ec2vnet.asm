; ============================================================================
; os/virtio_net.asm — virtio-net (virtio 1.0 "modern" PCI), polled
;
; Used for local QEMU testing of the network stack (EC2 Nitro has no virtio;
; it uses ENA). One RX and one TX split virtqueue of VQ_SIZE entries, one
; 2 KiB buffer per descriptor, no interrupts (MSI-X / INTx unused).
; Features negotiated: VIRTIO_F_VERSION_1, VIRTIO_NET_F_MAC.
;
;   int  virtio_net_init(void)            -> 0 ok, < 0 not found / failed
;   int  vnet_tx(const void *frame, len)  -> 0 ok, -1 ring full
;   (rax = frame, edx = len) vnet_rx_poll(void)   rax = 0 if none
;   void vnet_rx_release(void)            return the last polled RX buffer
;   uint8 vnet_mac[6]
; ============================================================================

bits 64
default rel

%include "os_constants.inc"

%define VQ_SIZE         256
%define VBUF_SIZE       2048
%define VNET_HDR        12              ; virtio_net_hdr_v1 (VERSION_1)

; common config (virtio 1.0, 4.1.4.3)
%define VC_DFSEL        0x00
%define VC_DF           0x04
%define VC_GFSEL        0x08
%define VC_GF           0x0C
%define VC_STATUS       0x14
%define VC_QSEL         0x16
%define VC_QSIZE        0x18
%define VC_QENABLE      0x1C
%define VC_QNOTOFF      0x1E
%define VC_QDESC        0x20
%define VC_QDRIVER      0x28
%define VC_QDEVICE      0x30

extern pci_find
extern pci_enable_mem_bm
extern pci_find_cap
extern pci_cfg_read8
extern pci_cfg_read32
extern pci_bar_sz
extern mmio_map

section .text

global virtio_net_init
global vnet_tx
global vnet_rx_poll
global vnet_rx_release
global vnet_mac

virtio_net_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8

    mov     edi, 0x1AF4                 ; Red Hat / virtio
    mov     esi, 0x1041                 ; modern virtio-net
    mov     edx, 0x1000                 ; transitional virtio-net
    call    pci_find
    cmp     eax, -1
    je      .fail
    mov     ebx, eax                    ; bdf
    mov     edi, ebx
    call    pci_enable_mem_bm

    ; Walk vendor-specific capabilities (id 0x09)
    xor     r12d, r12d                  ; prev cap offset
.cap_lp:
    mov     edi, ebx
    mov     esi, 0x09
    mov     edx, r12d
    call    pci_find_cap
    test    eax, eax
    jz      .caps_done
    mov     r12d, eax
    mov     edi, ebx
    lea     esi, [r12d + 3]
    call    pci_cfg_read8
    mov     r13d, eax                   ; cfg_type
    mov     edi, ebx
    lea     esi, [r12d + 4]
    call    pci_cfg_read8
    mov     r14d, eax                   ; bar
    mov     edi, ebx
    lea     esi, [r12d + 8]
    call    pci_cfg_read32
    mov     r15d, eax                   ; offset in bar
    cmp     r13d, 1
    jb      .cap_lp
    cmp     r13d, 4
    ja      .cap_lp
    mov     edi, ebx
    mov     esi, r14d
    call    pci_bar_sz                     ; rax = base, rdx = size
    test    rax, rax
    jz      .cap_lp
    mov     rbp, rax
    mov     rdi, rax
    mov     rsi, rdx
    xor     edx, edx                    ; UC
    call    mmio_map
    add     rbp, r15                    ; structure address
    cmp     r13d, 1
    jne     .not_common
    mov     [rel vn_common], rbp
    jmp     .cap_lp
.not_common:
    cmp     r13d, 2
    jne     .not_notify
    mov     [rel vn_notify], rbp
    mov     edi, ebx
    lea     esi, [r12d + 16]
    call    pci_cfg_read32
    mov     [rel vn_notify_mult], eax
    jmp     .cap_lp
.not_notify:
    cmp     r13d, 4
    jne     .cap_lp
    mov     [rel vn_devcfg], rbp
    jmp     .cap_lp

.caps_done:
    mov     r12, [rel vn_common]
    test    r12, r12
    jz      .fail
    cmp     qword [rel vn_notify], 0
    je      .fail
    cmp     qword [rel vn_devcfg], 0
    je      .fail

    ; Reset, ACKNOWLEDGE, DRIVER
    mov     byte [r12 + VC_STATUS], 0
    mov     ecx, 1000000
.rst_wait:
    cmp     byte [r12 + VC_STATUS], 0
    je      .rst_ok
    pause
    dec     ecx
    jnz     .rst_wait
    jmp     .fail
.rst_ok:
    mov     byte [r12 + VC_STATUS], 1
    mov     byte [r12 + VC_STATUS], 1 | 2

    ; Features: require VERSION_1 (bit 32); take MAC (bit 5) if offered
    mov     dword [r12 + VC_DFSEL], 1
    mov     eax, [r12 + VC_DF]
    test    eax, 1
    jz      .fail
    mov     dword [r12 + VC_DFSEL], 0
    mov     r13d, [r12 + VC_DF]
    and     r13d, (1 << 5)
    mov     dword [r12 + VC_GFSEL], 0
    mov     [r12 + VC_GF], r13d
    mov     dword [r12 + VC_GFSEL], 1
    mov     dword [r12 + VC_GF], 1
    mov     byte [r12 + VC_STATUS], 1 | 2 | 8
    test    byte [r12 + VC_STATUS], 8
    jz      .fail

    ; Queues: 0 = RX, 1 = TX
    xor     edi, edi
    call    vq_setup
    test    eax, eax
    jnz     .fail
    mov     [rel vn_rx_notify], rax
    mov     rax, [rel vq_notify_addr]
    mov     [rel vn_rx_notify], rax
    mov     edi, 1
    call    vq_setup
    test    eax, eax
    jnz     .fail
    mov     rax, [rel vq_notify_addr]
    mov     [rel vn_tx_notify], rax

    mov     byte [r12 + VC_STATUS], 1 | 2 | 4 | 8   ; DRIVER_OK

    ; MAC from device config (bytes 0..5)
    mov     rsi, [rel vn_devcfg]
    lea     rdi, [rel vnet_mac]
    xor     ecx, ecx
.mac_lp:
    mov     al, [rsi + rcx]
    mov     [rdi + rcx], al
    inc     ecx
    cmp     ecx, 6
    jb      .mac_lp

    ; Post all RX buffers (device-writable)
    lea     rdi, [rel rx_desc]
    lea     rsi, [rel rx_bufs]
    xor     ecx, ecx
.rxd_lp:
    mov     rax, rcx
    shl     rax, 11                     ; * VBUF_SIZE
    add     rax, rsi
    mov     rdx, rcx
    shl     rdx, 4
    mov     [rdi + rdx], rax            ; addr
    mov     dword [rdi + rdx + 8], VBUF_SIZE
    mov     word [rdi + rdx + 12], 2    ; VIRTQ_DESC_F_WRITE
    mov     word [rdi + rdx + 14], 0
    lea     r8, [rel rx_avail]
    mov     [r8 + 4 + rcx * 2], cx      ; ring[i] = i
    inc     ecx
    cmp     ecx, VQ_SIZE
    jb      .rxd_lp
    lea     r8, [rel rx_avail]
    mov     word [r8 + 2], VQ_SIZE      ; avail.idx
    mov     word [rel rx_avail_idx], VQ_SIZE
    sfence
    mov     rax, [rel vn_rx_notify]
    mov     word [rax], 0

    mov     dword [rel tx_free], VQ_SIZE
    xor     eax, eax
    jmp     .ret
.fail:
    mov     eax, -1
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: vq_setup(queue edi) with r12 = common cfg -> eax 0 ok;
; vq_notify_addr = notify doorbell address of the queue.
vq_setup:
    mov     [r12 + VC_QSEL], di
    movzx   eax, word [r12 + VC_QSIZE]
    cmp     eax, VQ_SIZE
    jb      .bad
    mov     word [r12 + VC_QSIZE], VQ_SIZE
    lea     rax, [rel rx_desc]
    lea     rcx, [rel rx_avail]
    lea     rdx, [rel rx_used]
    test    edi, edi
    jz      .addrs
    lea     rax, [rel tx_desc]
    lea     rcx, [rel tx_avail]
    lea     rdx, [rel tx_used]
.addrs:
    mov     [r12 + VC_QDESC], eax
    shr     rax, 32
    mov     [r12 + VC_QDESC + 4], eax
    mov     [r12 + VC_QDRIVER], ecx
    shr     rcx, 32
    mov     [r12 + VC_QDRIVER + 4], ecx
    mov     [r12 + VC_QDEVICE], edx
    shr     rdx, 32
    mov     [r12 + VC_QDEVICE + 4], edx
    movzx   eax, word [r12 + VC_QNOTOFF]
    imul    eax, [rel vn_notify_mult]
    add     rax, [rel vn_notify]
    mov     [rel vq_notify_addr], rax
    mov     word [r12 + VC_QENABLE], 1
    xor     eax, eax
    ret
.bad:
    mov     eax, -1
    ret

; (rax = frame or 0, edx = len) vnet_rx_poll(void)
vnet_rx_poll:
    lea     rcx, [rel rx_used]
    movzx   eax, word [rcx + 2]         ; used.idx
    movzx   edx, word [rel rx_last_used]
    cmp     eax, edx
    je      .none
    and     edx, VQ_SIZE - 1
    mov     eax, [rcx + 4 + rdx * 8]    ; id
    mov     edx, [rcx + 8 + rdx * 8]    ; len (incl. header)
    inc     word [rel rx_last_used]
    mov     [rel rx_cur_id], eax
    sub     edx, VNET_HDR
    jbe     .runt
    shl     rax, 11
    lea     rcx, [rel rx_bufs]
    lea     rax, [rax + rcx + VNET_HDR]
    ret
.runt:
    call    vnet_rx_release
.none:
    xor     eax, eax
    xor     edx, edx
    ret

; void vnet_rx_release(void): requeue the buffer of the last polled frame
vnet_rx_release:
    lea     rcx, [rel rx_avail]
    movzx   edx, word [rel rx_avail_idx]
    mov     eax, edx
    and     eax, VQ_SIZE - 1
    mov     r8d, [rel rx_cur_id]
    mov     [rcx + 4 + rax * 2], r8w
    inc     edx
    mov     [rel rx_avail_idx], dx
    mov     [rcx + 2], dx
    sfence
    mov     rax, [rel vn_rx_notify]
    mov     word [rax], 0
    ret

; int vnet_tx(const void *frame rdi, uint64 len rsi) -> eax 0 / -1
vnet_tx:
    ; Reclaim completed TX descriptors (completed in order)
    lea     rcx, [rel tx_used]
    movzx   eax, word [rcx + 2]
    movzx   edx, word [rel tx_last_used]
    sub     ax, dx
    movzx   eax, ax
    add     [rel tx_free], eax
    mov     dx, [rcx + 2]
    mov     [rel tx_last_used], dx

    cmp     dword [rel tx_free], 0
    je      .full
    cmp     rsi, VBUF_SIZE - VNET_HDR
    ja      .full

    movzx   r8d, word [rel tx_avail_idx]
    mov     r9d, r8d
    and     r9d, VQ_SIZE - 1            ; slot = descriptor index
    mov     r10, r9
    shl     r10, 11
    lea     rax, [rel tx_bufs]
    add     r10, rax                    ; buffer
    xor     eax, eax
    mov     [r10], rax                  ; zero virtio_net_hdr (12 B)
    mov     [r10 + 8], eax
    push    rdi
    push    rsi
    mov     rcx, rsi
    mov     rsi, rdi
    lea     rdi, [r10 + VNET_HDR]
    rep     movsb
    pop     rsi
    pop     rdi

    lea     rax, [rel tx_desc]
    mov     rdx, r9
    shl     rdx, 4
    mov     [rax + rdx], r10
    lea     ecx, [esi + VNET_HDR]
    mov     [rax + rdx + 8], ecx
    mov     dword [rax + rdx + 12], 0   ; flags = 0, next = 0
    lea     rax, [rel tx_avail]
    mov     [rax + 4 + r9 * 2], r9w
    inc     r8d
    mov     [rel tx_avail_idx], r8w
    mov     [rax + 2], r8w
    dec     dword [rel tx_free]
    sfence
    mov     rax, [rel vn_tx_notify]
    mov     word [rax], 1
    xor     eax, eax
    ret
.full:
    mov     eax, -1
    ret

section .bss
alignb 4096
rx_desc:        resb VQ_SIZE * 16
alignb 4096
rx_avail:       resb 4096
alignb 4096
rx_used:        resb 4096
alignb 4096
tx_desc:        resb VQ_SIZE * 16
alignb 4096
tx_avail:       resb 4096
alignb 4096
tx_used:        resb 4096
alignb 4096
rx_bufs:        resb VQ_SIZE * VBUF_SIZE
alignb 4096
tx_bufs:        resb VQ_SIZE * VBUF_SIZE

alignb 8
vn_common:      resq 1
vn_notify:      resq 1
vn_devcfg:      resq 1
vn_rx_notify:   resq 1
vn_tx_notify:   resq 1
vq_notify_addr: resq 1
vn_notify_mult: resd 1
rx_cur_id:      resd 1
tx_free:        resd 1
rx_avail_idx:   resw 1
rx_last_used:   resw 1
tx_avail_idx:   resw 1
tx_last_used:   resw 1
vnet_mac:       resb 8
