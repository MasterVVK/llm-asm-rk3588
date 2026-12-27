// ============================================================================
// gxdnc.s — the four kernels of a DeltaNet layer's pass (shaders/dnc.vasm,
// dnk.vasm, dnh4.vasm, dnn.vasm) as functions of a thread (AArch64, GNU as)
//
// Each takes a kernel's FAU table and one of its units of work, and does what the
// kernel does with the same operations in the same order over the same memory, so
// its bits. When a job of the GPU fails the threads make it by them (gxdn.s:
// gn_make), and nothing else changes; else nobody calls them: the threads' own way
// through DeltaNet (q35.s: dnb_kh_item) adds the products of a sum in another
// order and is faster on a core.
// Check: scripts/valhall_dn7.py --threads.
// ============================================================================
        .include "constants.s"

        .equ GN_PLANE,  4160                    // dnc's planes, bytes
        .equ GN_HEAD,   64                      // of them before the pass's lines

        .text
        .global dnt_c, dnt_k, dnt_h, dnt_n

// void dnt_c(const uint64 *fau x0, uint64 group x1, uint64 b x2): dnc's warps of
// a block of 128 channels: b = 0 .. 15 q, 16 .. 31 k of the key heads, 32 .. 63 v
dnt_c:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     d8, d9, [sp, #64]
        stp     d10, d11, [sp, #-48]!
        stp     d12, d13, [sp, #16]
        stp     d14, d15, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        sub     sp, sp, #4096
        sub     sp, sp, #2048
        ldr     x9, [x19]                       // the block's first plane, the
        ldr     x10, =(16 * GN_PLANE)           // group's lines, those of the three
        madd    x9, x21, x10, x9                // tokens before
        add     x22, x9, x20, lsl #6
        add     x9, x22, #(GN_HEAD - 48)
        ldr     x10, [x19, #8]                  // the taps [16 channels][4][16]
        add     x10, x10, x21, lsl #11
        mov     x11, sp                         // dnb_conv4's table
        mov     x12, #GN_PLANE
        mov     x13, #8
1:      mov     x14, x10
        mov     x16, #2
2:      mov     x15, x9
        .irp    h, 0, 1
        ldr     q0, [x14]
        ldr     q1, [x14, #64]
        ldr     q2, [x14, #128]
        ldr     q3, [x14, #192]
        ldr     d4, [x15]
        ldr     d5, [x15, #16]
        ldr     d6, [x15, #32]
        fcvtl   v4.4s, v4.4h
        fcvtl   v5.4s, v5.4h
        fcvtl   v6.4s, v6.4h
        stp     q0, q1, [x11]
        stp     q2, q3, [x11, #32]
        stp     q4, q5, [x11, #64]
        str     q6, [x11, #96]
        add     x11, x11, #128
        add     x14, x14, #16
        add     x15, x15, #8
        .endr
        add     x9, x9, x12
        subs    x16, x16, #1
        b.ne    2b
        add     x10, x10, #256
        subs    x13, x13, #1
        b.ne    1b
        add     x0, x22, #GN_HEAD
        mov     x1, #GN_PLANE
        mov     x2, sp
        add     x3, sp, #4096
        mov     x4, #512
        bl      dnb_conv4
        add     x9, sp, #4096                   // [token][128]
        subs    x10, x21, #32
        b.hs    5f
        ldr     x11, [x19, #16]                 // k, q: [token][4 fours][8][4]
        add     x11, x11, x20, lsl #16
        and     x12, x21, #15
        add     x11, x11, x12, lsl #12
        tst     x21, #16
        add     x12, x11, #2048
        csel    x11, x11, x12, ne
        mov     x13, #4
3:      mov     x14, #8
4:      ldp     q0, q1, [x9], #32
        ldp     q2, q3, [x9], #32
        str     q0, [x11]
        str     q1, [x11, #128]
        str     q2, [x11, #256]
        str     q3, [x11, #384]
        add     x11, x11, #16
        subs    x14, x14, #1
        b.ne    4b
        add     x11, x11, #(512 - 128)
        subs    x13, x13, #1
        b.ne    3b
        b       9f
5:      ldr     x11, [x19, #88]                 // v: [channel][token]
        add     x11, x11, x20, lsl #16
        add     x11, x11, x10, lsl #11
        mov     x13, #32
6:      ldr     q1, [x9, #512]
        ldr     q2, [x9, #1024]
        ldr     q3, [x9, #1536]
        ldr     q0, [x9], #16
        st4     {v0.4s, v1.4s, v2.4s, v3.4s}, [x11], #64
        subs    x13, x13, #1
        b.ne    6b
9:      add     sp, sp, #2048
        add     sp, sp, #4096
        ldp     d14, d15, [sp, #32]
        ldp     d12, d13, [sp, #16]
        ldp     d10, d11, [sp], #48
        ldp     d8, d9, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .ltorg

// dnt_dot: s0 = the kernels' sum of the products of two tokens' rows (k's or q's of
// the message: [4 fours][8][4]) at x10 and x11: lane L (of 16) takes rows 8 L .. 8 L
// + 7 in turn from +0, then L + 8's to L's, L + 4's, L + 2's, L + 1's. Leaf, clobbers
// x10, x11, v1-v3, v16-v23.
        .macro  DNT_SUM                         // v0, v1: lanes 0, 2, 4 .. 14;
        fadd    v0.4s, v0.4s, v1.4s             // v2, v3: 1, 3, 5 .. 15
        fadd    v2.4s, v2.4s, v3.4s
        ext     v1.16b, v0.16b, v0.16b, #8
        ext     v3.16b, v2.16b, v2.16b, #8
        fadd    v0.2s, v0.2s, v1.2s
        fadd    v2.2s, v2.2s, v3.2s
        faddp   s0, v0.2s
        faddp   s2, v2.2s
        fadd    s0, s0, s2
        .endm
dnt_dot:
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        .irp    r, v0, v1, v0, v1, v2, v3, v2, v3
        ld4     {v16.4s, v17.4s, v18.4s, v19.4s}, [x10], #64
        ld4     {v20.4s, v21.4s, v22.4s, v23.4s}, [x11], #64
        fmla    \r\().4s, v16.4s, v20.4s
        fmla    \r\().4s, v17.4s, v21.4s
        fmla    \r\().4s, v18.4s, v22.4s
        fmla    \r\().4s, v19.4s, v23.4s
        .endr
        DNT_SUM
        ret

// void dnt_k(const uint64 *fau x0, uint64 group x1, uint64 jk x2): dnk's warp: a
// key head's q and k by their norms, their products, the numbers of its two value
// heads
dnt_k:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        sub     sp, sp, #64
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        ldr     x22, [x19]
        add     x22, x22, x20, lsl #16
        add     x22, x22, x21, lsl #12
        mov     x23, #0                         // k of the four tokens, q
1:      add     x24, x22, x23, lsl #9
        mov     x10, x24
        mov     x11, x24
        bl      dnt_dot
        ldp     s1, s2, [x19, #40]              // q's factor, eps
        fadd    s0, s0, s2
        fsqrt   s0, s0
        fmov    s3, #1.0
        cmp     x23, #4
        fcsel   s1, s1, s3, hs
        fdiv    s0, s1, s0
        mov     x9, #16
2:      ldp     q16, q17, [x24]
        fmul    v16.4s, v16.4s, v0.s[0]
        fmul    v17.4s, v17.4s, v0.s[0]
        stp     q16, q17, [x24], #32
        subs    x9, x9, #1
        b.ne    2b
        add     x23, x23, #1
        cmp     x23, #8
        b.lo    1b
        mov     x23, #0                         // the products as in dnk's r40-r55
3:      ADR_L   x9, dnt_pairs
        ldrh    w9, [x9, x23, lsl #1]
        and     x10, x9, #255
        lsr     x11, x9, #8
        add     x10, x22, x10, lsl #9
        add     x11, x22, x11, lsl #9
        bl      dnt_dot
        str     s0, [sp, x23, lsl #2]
        add     x23, x23, #1
        cmp     x23, #16
        b.lo    3b
        ldp     s16, s17, [sp]                  // k_i k_j: 01 02 03 12 13 23
        ldp     s18, s19, [sp, #8]
        ldp     s20, s21, [sp, #16]
        ldr     x9, [x19, #8]                   // d1 .. d4, b1 .. b4
        add     x9, x9, x20, lsl #10
        add     x9, x9, x21, lsl #5
        ldr     x10, [x19, #16]
        add     x10, x10, x20, lsl #13
        add     x10, x10, x21, lsl #8
        mov     x11, #2
4:      ldp     s0, s4, [x9]
        ldp     s5, s6, [x9, #8]
        ldr     q7, [x9, #16]
        fmul    s1, s0, s4                      // D02 D03 D04
        fmul    s2, s1, s5
        fmul    s3, s2, s6
        fmul    s22, s4, s5                     // D13 D24 D14
        fmul    s23, s5, s6
        fmul    s24, s22, s6
        stp     s0, s1, [x10]
        stp     s2, s3, [x10, #8]
        str     q7, [x10, #16]
        fmul    s25, s16, s4                    // L21 L31 L41 L32 L42 L43
        fmul    s26, s17, s22
        stp     s25, s26, [x10, #32]
        fmul    s25, s18, s24
        fmul    s26, s19, s5
        stp     s25, s26, [x10, #40]
        fmul    s25, s20, s23
        fmul    s26, s21, s6
        stp     s25, s26, [x10, #48]
        stp     s24, s23, [x10, #64]
        stp     s6, s3, [x10, #72]
        movi    v27.4s, #0                      // the tokens' C, D0
        ldr     s25, [sp, #24]
        str     q25, [x10, #128]
        str     s0, [x10, #144]
        ldp     s25, s26, [sp, #28]
        fmul    s25, s25, s4
        mov     v25.s[1], v26.s[0]
        str     q25, [x10, #160]
        str     s1, [x10, #176]
        ldp     s25, s26, [sp, #36]
        fmul    s25, s25, s22
        fmul    s26, s26, s5
        ldr     s28, [sp, #44]
        stp     s25, s26, [x10, #192]
        str     d28, [x10, #200]
        str     s2, [x10, #208]
        ldp     s25, s26, [sp, #48]
        fmul    s25, s25, s24
        fmul    s26, s26, s23
        ldp     s28, s29, [sp, #56]
        fmul    s28, s28, s6
        stp     s25, s26, [x10, #224]
        stp     s28, s29, [x10, #232]
        str     s3, [x10, #240]
        add     x9, x9, #(16 * 32)              // the value head jk + 16
        add     x10, x10, #(16 * 256)
        subs    x11, x11, #1
        b.ne    4b
        add     sp, sp, #64
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// dnt_st: v0, v1 = S^T w of 8 columns: S's rows at x10, 128 bytes apart, w as in the
// message at x11: 8 chains of 16 rows from +0, then ((0 + 4) + (2 + 6)) + ((1 + 5)
// + (3 + 7)). Leaf, clobbers x10-x12, v2-v18.
        .macro  DNT_CHAIN a, b                  // 16 rows into va, vb
        movi    v\a\().4s, #0
        movi    v\b\().4s, #0
        .irp    q, 0, 128, 256, 384
        ldr     q16, [x12, #\q]
        .irp    r, 0, 1, 2, 3
        ldp     q17, q18, [x10]
        add     x10, x10, #128
        fmla    v\a\().4s, v17.4s, v16.s[\r]
        fmla    v\b\().4s, v18.4s, v16.s[\r]
        .endr
        .endr
        add     x12, x12, #16
        .endm
        .macro  DNT_ADD a, b, c, d
        fadd    v\a\().4s, v\a\().4s, v\c\().4s
        fadd    v\b\().4s, v\b\().4s, v\d\().4s
        .endm
dnt_st:
        mov     x12, x11
        DNT_CHAIN 0, 1
        DNT_CHAIN 2, 3
        DNT_CHAIN 4, 5
        DNT_CHAIN 6, 7
        DNT_CHAIN 8, 9
        DNT_CHAIN 10, 11
        DNT_CHAIN 12, 13
        DNT_CHAIN 14, 15
        DNT_ADD 0, 1, 8, 9
        DNT_ADD 4, 5, 12, 13
        DNT_ADD 2, 3, 10, 11
        DNT_ADD 6, 7, 14, 15
        DNT_ADD 0, 1, 4, 5
        DNT_ADD 2, 3, 6, 7
        DNT_ADD 0, 1, 2, 3
        ret

// void dnt_h(const uint64 *fau x0, uint64 j x1): dnh4's warps of value head j (from
// the table's first one): the groups in turn, columns by eights
        .equ    DTH_X,  0                       // x of the four tokens, 32 bytes each
        .equ    DTH_D,  128                     // the deltas
        .equ    DTH_SZ, 256
dnt_h:
        stp     x29, x30, [sp, #-160]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     d8, d9, [sp, #96]
        stp     d10, d11, [sp, #112]
        stp     d12, d13, [sp, #128]
        stp     d14, d15, [sp, #144]
        sub     sp, sp, #DTH_SZ
        mov     x19, x0
        ldp     w28, w9, [x19, #48]             // groups, the first head
        add     x20, x1, x9                     // j
        ldp     x21, x9, [x19]                  // S after, before
        add     x21, x21, x20, lsl #16
        add     x9, x9, x20, lsl #16
        cmp     x9, x21
        b.eq    2f
        mov     x10, x21
        mov     x11, #2048
1:      ldp     q0, q1, [x9], #32
        stp     q0, q1, [x10], #32
        subs    x11, x11, #1
        b.ne    1b
2:      mov     x22, #0                         // the first of eight columns
3:      lsr     x9, x22, #5                     // S's: four blocks of 32 columns
        add     x24, x21, x9, lsl #14
        and     x9, x22, #31
        add     x24, x24, x9, lsl #2
        mov     x23, #0                         // group
4:      ldr     x25, [x19, #16]                 // its k and q
        add     x25, x25, x23, lsl #16
        and     x9, x20, #15
        add     x25, x25, x9, lsl #12
        ldr     x26, [x19, #32]                 // its numbers
        add     x26, x26, x23, lsl #13
        add     x26, x26, x20, lsl #8
        lsl     x27, x23, #16                   // its v and o: [column][token]
        add     x27, x27, x20, lsl #11
        add     x27, x27, x22, lsl #4
        .irp    t, 0, 1, 2, 3                   // x = S^T k
        mov     x10, x24
        add     x11, x25, #(512 * \t)
        bl      dnt_st
        stp     q0, q1, [sp, #(DTH_X + 32 * \t)]
        .endr
        ldr     x9, [x19, #24]
        add     x9, x9, x27
        ld4     {v0.4s, v1.4s, v2.4s, v3.4s}, [x9], #64
        ld4     {v4.4s, v5.4s, v6.4s, v7.4s}, [x9]
        ldp     q28, q29, [x26]                 // D01 .., b1 ..
        ldp     q30, q31, [x26, #32]            // L21 L31 L41 L32, L42 L43
        .macro  DTH_T t, a, b                   // the deltas: v - x D0
        ldp     q16, q17, [sp, #(DTH_X + 32 * \t)]
        fmls    v\a\().4s, v16.4s, v28.s[\t]
        fmls    v\b\().4s, v17.4s, v28.s[\t]
        .endm
        .macro  DTH_L a, b, i, k, l
        fmls    v\a\().4s, v\i\().4s, \l
        fmls    v\b\().4s, v\k\().4s, \l
        .endm
        .macro  DTH_B t, a, b
        fmul    v\a\().4s, v\a\().4s, v29.s[\t]
        fmul    v\b\().4s, v\b\().4s, v29.s[\t]
        stp     q\a, q\b, [sp, #(DTH_D + 32 * \t)]
        .endm
        DTH_T   0, 0, 4
        DTH_B   0, 0, 4
        DTH_T   1, 1, 5
        DTH_L   1, 5, 0, 4, v30.s[0]
        DTH_B   1, 1, 5
        DTH_T   2, 2, 6
        DTH_L   2, 6, 0, 4, v30.s[1]
        DTH_L   2, 6, 1, 5, v30.s[3]
        DTH_B   2, 2, 6
        DTH_T   3, 3, 7
        DTH_L   3, 7, 0, 4, v30.s[2]
        DTH_L   3, 7, 1, 5, v31.s[0]
        DTH_L   3, 7, 2, 6, v31.s[1]
        DTH_B   3, 3, 7
        .irp    t, 0, 1, 2, 3                   // o = S^T q D0 + the deltas' parts
        mov     x10, x24
        add     x11, x25, #(2048 + 512 * \t)
        bl      dnt_st
        ldr     s16, [x26, #(144 + 32 * \t)]
        fmul    v0.4s, v0.4s, v16.s[0]
        fmul    v1.4s, v1.4s, v16.s[0]
        ldr     q16, [x26, #(128 + 32 * \t)]
        .irp    i, 0, 1, 2, 3
        ldp     q17, q18, [sp, #(DTH_D + 32 * \i)]
        fmla    v0.4s, v17.4s, v16.s[\i]
        fmla    v1.4s, v18.4s, v16.s[\i]
        .endr
        stp     q0, q1, [sp, #(DTH_X + 32 * \t)]
        .endr
        ldp     q0, q4, [sp, #DTH_X]
        ldp     q1, q5, [sp, #(DTH_X + 32)]
        ldp     q2, q6, [sp, #(DTH_X + 64)]
        ldp     q3, q7, [sp, #(DTH_X + 96)]
        ldr     x9, [x19, #40]
        add     x9, x9, x27
        st4     {v0.4s, v1.4s, v2.4s, v3.4s}, [x9], #64
        st4     {v4.4s, v5.4s, v6.4s, v7.4s}, [x9]
        ldp     q0, q4, [sp, #DTH_D]            // S = S D04 + the deltas by k
        ldp     q1, q5, [sp, #(DTH_D + 32)]
        ldp     q2, q6, [sp, #(DTH_D + 64)]
        ldp     q3, q7, [sp, #(DTH_D + 96)]
        ldr     q16, [x26, #64]                 // D14 D24 D34 D04
        .irp    r, 0, 4
        fmul    v\r\().4s, v\r\().4s, v16.s[0]
        .endr
        .irp    r, 1, 5
        fmul    v\r\().4s, v\r\().4s, v16.s[1]
        .endr
        .irp    r, 2, 6
        fmul    v\r\().4s, v\r\().4s, v16.s[2]
        .endr
        mov     x10, x24
        mov     x11, x25
        mov     x12, #0                         // 16 rows
5:      .irp    q, 0, 128, 256, 384
        ldr     q20, [x11, #\q]                 // k of the tokens, four rows
        ldr     q21, [x11, #(512 + \q)]
        ldr     q22, [x11, #(1024 + \q)]
        ldr     q23, [x11, #(1536 + \q)]
        .irp    r, 0, 1, 2, 3
        ldp     q18, q19, [x10]
        fmul    v18.4s, v18.4s, v16.s[3]
        fmul    v19.4s, v19.4s, v16.s[3]
        fmla    v18.4s, v0.4s, v20.s[\r]
        fmla    v19.4s, v4.4s, v20.s[\r]
        fmla    v18.4s, v1.4s, v21.s[\r]
        fmla    v19.4s, v5.4s, v21.s[\r]
        fmla    v18.4s, v2.4s, v22.s[\r]
        fmla    v19.4s, v6.4s, v22.s[\r]
        fmla    v18.4s, v3.4s, v23.s[\r]
        fmla    v19.4s, v7.4s, v23.s[\r]
        stp     q18, q19, [x10]
        add     x10, x10, #128
        .endr
        .endr
        add     x11, x11, #16
        add     x12, x12, #16
        cmp     x12, #128
        b.lo    5b
        add     x23, x23, #1
        cmp     w23, w28
        b.lo    4b
        add     x22, x22, #8
        cmp     x22, #128
        b.lo    3b
        add     sp, sp, #DTH_SZ
        ldp     d14, d15, [sp, #144]
        ldp     d12, d13, [sp, #128]
        ldp     d10, d11, [sp, #112]
        ldp     d8, d9, [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #160
        ret

// void dnt_n(const uint64 *fau x0, uint64 group x1, uint64 j x2): dnn's warp: the
// gated norm of a value head's four tokens
dnt_n:
        stp     x29, x30, [sp, #-80]!
        stp     d8, d9, [sp, #16]
        stp     d10, d11, [sp, #32]
        stp     d12, d13, [sp, #48]
        stp     d14, d15, [sp, #64]
        sub     sp, sp, #2048
        mov     x8, x0
        ldr     x9, [x8]                        // o: [column][token]
        add     x9, x9, x1, lsl #16
        add     x9, x9, x2, lsl #11
        mov     x10, x9
        .irp    l, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        movi    v\l\().4s, #0
        .irp    p, 0, 1, 2, 3
        ldp     q16, q17, [x10], #32
        fmla    v\l\().4s, v16.4s, v16.4s
        fmla    v\l\().4s, v17.4s, v17.4s
        .endr
        .endr
        DNT_ADD 0, 1, 8, 9
        DNT_ADD 2, 3, 10, 11
        DNT_ADD 4, 5, 12, 13
        DNT_ADD 6, 7, 14, 15
        DNT_ADD 0, 1, 4, 5
        DNT_ADD 2, 3, 6, 7
        DNT_ADD 0, 1, 2, 3
        fadd    v0.4s, v0.4s, v1.4s
        ldp     s1, s2, [x8, #112]              // 1/128, eps
        fmul    v0.4s, v0.4s, v1.s[0]
        dup     v2.4s, v2.s[0]
        fadd    v0.4s, v0.4s, v2.4s
        fsqrt   v0.4s, v0.4s
        fmov    v1.4s, #1.0
        fdiv    v18.4s, v1.4s, v0.4s
        mov     x12, sp                         // the rows by token
        add     x13, x12, #512
        add     x14, x12, #1024
        add     x15, x12, #1536
        mov     x10, #0
1:      ld4     {v0.4s, v1.4s, v2.4s, v3.4s}, [x9], #64
        str     q0, [x12, x10]
        str     q1, [x13, x10]
        str     q2, [x14, x10]
        str     q3, [x15, x10]
        add     x10, x10, #16
        cmp     x10, #512
        b.lo    1b
        lsl     x2, x2, #4                      // the planes
        lsl     x9, x1, #6
        mov     x3, #GN_PLANE
        mov     x5, #4096
        ldp     x10, x11, [x8, #8]
        madd    x4, x2, x5, x11
        add     x4, x4, x9
        madd    x2, x2, x3, x10
        add     x2, x2, x9
        add     x2, x2, #GN_HEAD
        ldr     x6, [x8, #88]
        bl      dnb_gn4r
        add     sp, sp, #2048
        ldp     d14, d15, [sp, #64]
        ldp     d12, d13, [sp, #48]
        ldp     d10, d11, [sp, #32]
        ldp     d8, d9, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

        .section .rodata.dnt, "a"
dnt_pairs:                                      // k_i k_j, then k_i q_j: the messages of
        .byte   0,1, 0,2, 0,3, 1,2, 1,3, 2,3    // both (q's from 4 on)
        .byte   0,4, 0,5, 1,5, 0,6, 1,6, 2,6, 0,7, 1,7, 2,7, 3,7
