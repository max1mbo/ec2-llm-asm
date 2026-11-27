; ============================================================================
; os/ena.asm — Amazon Elastic Network Adapter (ENA) driver, polled
; (placeholder until the driver lands: reports "not found")
; ============================================================================
bits 64
default rel

section .text
global ena_init
global ena_tx
global ena_rx_poll
global ena_rx_release
global ena_mac

ena_init:
    mov     eax, -1
    ret
ena_tx:
    mov     eax, -1
    ret
ena_rx_poll:
    xor     eax, eax
    xor     edx, edx
    ret
ena_rx_release:
    ret

section .bss
ena_mac:    resb 8
