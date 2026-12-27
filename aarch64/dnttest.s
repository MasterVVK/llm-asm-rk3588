// ============================================================================
// dnttest.s — scripts/valhall_dn7.py --threads: one kernel of gxdnc.s over the
// memory of a file (AArch64, GNU as)
//
//   dnttest FILE    mapped at DTT_BASE: u64 the kernel (0 dnc .. 3 dnn), its units,
//                   1: sigmoid, then the FAU table; its addresses are in the file
// ============================================================================
        .include "constants.s"
        .equ    DTT_BASE, 0x300000000
        .text
        .global dnt_test
dnt_test:
        ldr     x1, [sp, #16]
        mov     x0, #-100                       // openat(AT_FDCWD, FILE, O_RDWR)
        mov     x2, #2
        mov     x3, #0
        mov     x8, #56
        svc     #0
        tbnz    x0, #63, 9f
        mov     x4, x0
        ldr     x0, =DTT_BASE                   // mmap, MAP_SHARED | MAP_FIXED
        mov     x1, #(64 << 20)
        mov     x2, #3
        mov     x3, #0x11
        mov     x5, #0
        mov     x8, #222
        svc     #0
        ldr     x19, =DTT_BASE
        cmp     x0, x19
        b.ne    9f
        ldp     x20, x21, [x19]
        ldr     x9, [x19, #16]
        ADR_L   x10, g_ctx
        mov     x11, #Q4F_SIG
        cmp     x9, #0
        csel    x11, x11, xzr, ne
        str     x11, [x10, #CTX_Q4F]
        mov     x22, #0
1:      cmp     x22, x21
        b.hs    8f
        add     x0, x19, #64
        cbz     x20, 2f
        cmp     x20, #2
        b.lo    3f
        b.eq    4f
        lsr     x1, x22, #5
        and     x2, x22, #31
        bl      dnt_n
        b       5f
2:      lsr     x1, x22, #6
        and     x2, x22, #63
        bl      dnt_c
        b       5f
3:      lsr     x1, x22, #4
        and     x2, x22, #15
        bl      dnt_k
        b       5f
4:      mov     x1, x22
        bl      dnt_h
5:      add     x22, x22, #1
        b       1b
8:      mov     x0, #0
        mov     x8, #93
        svc     #0
9:      mov     x0, #1
        mov     x8, #93
        svc     #0
