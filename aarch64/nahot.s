// ============================================================================
// nahot.s - Qwen4's attention of a long document's pass on the NPU and the
// threads (--npu-docs, with --npu-att)
//
// Past QSA's budget a token attends to 512 blocks of 4 rows that it picks itself
// (qsa.s). The rows that the tokens of a pass want are three times as many as a
// token has, too many to be products of whole matrices; but a part of the blocks
// is wanted by many of them. In a document of 20 thousand tokens the blocks that
// at least an eighth of a pass's 256 tokens want, 5 thousand rows, hold 80 % of
// what the tokens attend to. Those, the hot ones, are the NPU's here, all rows
// for all tokens, and what a token does not want gets no weight; the rest, a few
// blocks of each token, stays with the threads as in attnh.s:
//
//  1. ah_picks: q as f16 and each token's blocks, for the whole pass;
//  2. nh_cnt_item, nh_choose: how many tokens want a block; the hot ones;
//  3. nh_kv_item: their rows of K and V into the NPU's layouts;
//  then groups of NH_M tokens, one in each of two slots,
//  4. a job, S = Q K^T over the hot rows, in f16;
//  and for each AH_G tokens of the group
//  5. nh_union: their other blocks behind the hot ones, their bits of all;
//  6. ah_sc_item: their scores of the others, where they stand in a token's list;
//  7. nh_w_item, 8 tokens and 4 heads: their scores of the hot blocks out of S to
//     the head of that list, ah_sm_item's softmax over both (the blocks that
//     weigh much with scores in f32 again), the weights of the hot ones into P,
//     zeros for the rest;
//  8. ah_vl_item: the sums over the others' values, into buf_batt; npa_p_clean:
//     P out of the caches;
//  9. a job, O = P V, sums in f32; nh_out_item adds them.
//
// The pass's own blocks are never hot: a token's incomplete block has to be the
// last one of its list (ah_sm_item).
//
// A prompt of more tokens than --npu-docs says is read as without it, from its
// first token on, and so is one whose request has flag bit 24. The tokens are
// those of the request: rows that a talk, a typed beginning or a document's file
// keeps from a shorter prompt stay as they were computed.
//
// A task has all kernels of a kv head and NH_PT positions (or a part of them of
// P V), and each core a third of the tasks: so K and V are read once a job.
// ============================================================================
        .include "constants.s"
        .include "npudefs.s"

        .equ NH_M,      64              // tokens of a job
        .equ NH_R,      5632            // hot rows at most
        .ifndef NH_PT
        .equ NH_PT,     512             // those of a task of scores
        .endif
        .ifndef NH_MIN
        .equ NH_MIN,    128             // tokens of a pass at least
        .endif
        .ifndef NH_LEAST
        .equ NH_LEAST,  1024            // hot rows at least
        .endif
        .equ NH_N,      256             // tokens of a pass at most
        .equ NH_PART,   8               // a block is hot from n / 8 tokens on
        .equ NH_NP,     ((NH_R + NPA_KP - 1) / NPA_KP)
        // the buffer, in nattn.s's place: K, V^T, then a slot's Q, O, P, S
        .equ NH_KB,     (NA_KV * NH_R * NA_D * 2)
        .equ NH_QB,     (NA_H * NH_M * NA_D * 2)
        .equ NH_OB,     (NA_H * NH_M * NA_D * 4 * NH_NP)
        .equ NH_PB,     (NA_H * NH_M * NH_R * 2)
        .equ NH_O_O,    NH_QB
        .equ NH_O_P,    (NH_O_O + NH_OB)
        .equ NH_O_S,    (NH_O_P + NH_PB)
        .equ NH_SLOT,   (NH_O_S + NH_PB)
        .equ NH_SIZE,   (2 * NH_KB + 2 * NH_SLOT)
        .if     NH_NP * 2 * NA_KV > NA_JT || NH_LEAST <= NH_PT || NH_M != 2 * AH_G
        .error  "nahot.s: more tasks than NA_JT, or fewer than cores, or a group of other size"
        .endif
        .if     NH_PT == 512 && NH_R / NH_PT * NA_KV > NA_JT
        .error  "nahot.s: more tasks of scores than NA_JT"
        .endif

        .text
        .global nh_opt, nh_len, nh_skip, nh_init, nh_pass, nh_report

// uint64 nh_init(void) -> x0: bytes that the NPU's buffer needs for it, 0 without
// --npu-docs or room for its lists, or in a context that never gets past the budget
nh_init:
        ADR_L   x9, nh_opt
        ldr     x9, [x9]
        cbz     x9, 8f
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_MAX_SEQ]
        ADR_L   x10, qsa_keep
        ldr     x10, [x10]
        cmp     x9, x10, lsl #2
        b.ls    8f
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        ADR_L   x9, qsa_bw
        ldr     x9, [x9]
        lsl     x19, x9, #11            // NH_N rows of block bits
        add     x19, x19, #64           // (the last one is read by whole lines)
        .if     NH_N != 256
        .error  "nh_init: NH_N"
        .endif
        lsl     x10, x9, #6             // and a count of each block, 4 words at a
        add     x10, x10, #512          // time
        add     x0, x19, x10
        add     x0, x0, x9, lsl #3      // the hot ones' bits
        mov     x10, #(NH_N * NA_H * 512)       // the queries as f16
        add     x0, x0, #63
        and     x0, x0, #~63
        ADR_L   x11, nh_q
        str     x0, [x11]
        add     x0, x0, x10
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    7f
        ADR_L   x11, nh_q
        ldr     x9, [x11]
        add     x9, x9, x0
        add     x10, x0, x19
        stp     x9, x0, [x11]           // nh_q, nh_bm
        ADR_L   x9, qsa_bw
        ldr     x9, [x9]
        add     x11, x10, x9, lsl #6
        add     x11, x11, #512
        ADR_L   x9, nh_ct
        stp     x10, x11, [x9]          // nh_ct, nh_hb
        mov     x9, #1
        ADR_L   x10, nh_on
        str     x9, [x10]
        ldr     x0, =NH_SIZE
        b       9f
7:      mov     x0, #0
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
8:      mov     x0, #0
        ret

// uint64 nh_pass(uint64 layer x0, uint64 n x1, uint64 a x2) -> x0 as na_pass, for
// a pass that ends past the budget
nh_pass:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x9, nh_skip             // (this request without it)
        ldr     x9, [x9]
        cbnz    x9, 7f
        ADR_L   x9, nh_len              // (a prompt longer than --npu-docs says:
        ldr     x9, [x9]                // all of it as without the option)
        ADR_L   x10, nh_opt
        ldr     x10, [x10]
        cmp     x9, x10
        b.hi    7f
        ADR_L   x9, nh_on
        ldr     x9, [x9]
        cbz     x9, 7f
        ADR_L   x9, npu_herr
        ldr     x9, [x9]
        cbnz    x9, 7f
        cmp     x1, #NH_MIN
        b.lo    7f
        cmp     x1, #NH_N
        b.hi    7f
        cmp     x2, #NH_LEAST           // (the rows before it are all that can be)
        b.lo    7f
        ADR_L   x28, nh_st
        stp     x0, x1, [x28, #NHS_LAY] // (NHS_NN)
        str     x2, [x28, #NHS_A]
        mov     x19, x0                 // x19 = layer
        mov     x20, x1                 // x20 = n
        mov     x21, x2                 // x21 = a
        ADR_L   x9, qsa_gbm             // (the threads' own again at the end)
        ldr     x9, [x9]
        ADR_L   x10, ah_q16
        ldr     x10, [x10]
        stp     x9, x10, [x28, #NHS_OLD]

        // the picks of the whole pass
        mov     x22, #0                 // x22 = its first token
1:      mov     x0, x22
        bl      nh_sub
        mov     x1, x0
        mov     x0, x19
        add     x2, x21, x22
        mov     x3, x22
        ADR_L   x4, ah_q_item
        bl      ah_picks
        add     x22, x22, #AH_G
        cmp     x22, x20
        b.lo    1b

        // the hot blocks
        lsr     x9, x21, #2
        str     x9, [x28, #NHS_LIM]
        ADR_L   x0, nh_cnt_item
        add     x1, x9, #255
        lsr     x1, x1, #8
        bl      tp_for
        bl      nh_choose
        cbz     x0, 6f
        MPROF   36
        ADR_L   x0, nh_kv_item
        ldr     x1, [x28, #NHS_R]
        lsr     x1, x1, #(6 - 1)        // (2 kv heads)
        bl      tp_for

        add     x23, x20, #(NH_M - 1)
        lsr     x23, x23, #6            // x23 = groups
        mov     x0, #0
        bl      nh_begin
        cmp     x23, #1
        b.eq    2f
        mov     x0, #1
        bl      nh_begin
2:      mov     x24, #0                 // x24 = group
3:      and     x25, x24, #1            // x25 = its slot
        lsl     x0, x25, #1
        bl      na_wait
        cbnz    x0, 6f
        mov     x0, x25
        bl      na_use
        lsl     x22, x24, #6            // its AH_G tokens
        mov     x26, #0                 // x26 = 0, AH_G
4:      str     x26, [x28, #NHS_T]
        add     x0, x22, x26
        cmp     x0, x20
        b.hs    5f
        bl      nh_union
        ADR_L   x27, aq_st
        ADR_L   x0, nh_sc_item
        ldr     x1, [x27, #AQ_NW]
        ldr     x9, [x28, #NHS_HW]
        sub     x1, x1, x9
        lsl     x1, x1, #1              // (2 kv heads)
        bl      tp_for
        ADR_L   x0, nh_w_item
        ldr     x1, [x27, #AQ_M]
        add     x1, x1, #7
        lsr     x1, x1, #3
        lsl     x1, x1, #2              // (quads of heads)
        bl      tp_for
        ADR_L   x9, ah_nm               // the heads' norms, for nh_out_item
        ldr     x9, [x9]
        ADR_L   x10, nh_nm
        add     x10, x10, x25, lsl #12
        add     x10, x10, x26, lsl #6
        mov     x11, #AH_G
41:     ldp     q0, q1, [x9], #32
        ldp     q2, q3, [x9], #32
        stp     q0, q1, [x10], #32
        stp     q2, q3, [x10], #32
        subs    x11, x11, #1
        b.ne    41b
        ADR_L   x0, ah_vl_item
        mov     x1, #(NA_KV * 4)
        bl      tp_for
        add     x26, x26, #AH_G
        cmp     x26, #NH_M
        b.lo    4b
5:      mov     x0, #NA_KV
        bl      npa_p_clean             // P to memory
        lsl     x0, x25, #1
        add     x0, x0, #1
        bl      nh_submit
        ADR_L   x9, na_s                // (as nh_out needs it)
        add     x9, x9, x25, lsl #7
        .irp    o, 0, 32, 64, 96
        ldp     q0, q1, [x9, #\o]
        stp     q0, q1, [x9, #(2 * NC_SZ + \o)]
        .endr
        add     x0, x24, #2
        cmp     x0, x23
        b.hs    51f
        bl      nh_begin
51:     cbz     x24, 52f
        sub     x0, x24, #1
        bl      nh_out
        cbnz    x0, 6f
52:     add     x24, x24, #1
        cmp     x24, x23
        b.lo    3b
        sub     x0, x24, #1
        bl      nh_out
        cbnz    x0, 6f
        MPROF   37
        ADR_L   x9, nh_cnt
        ldp     x10, x11, [x9]
        ldp     x12, x13, [x9, #16]
        ldr     x14, [x28, #NHS_R]
        add     x10, x10, #1
        add     x11, x11, x20
        madd    x12, x14, x20, x12
        stp     x10, x11, [x9]
        str     x12, [x9, #16]
        mov     x19, #1
        b       61f
6:      bl      na_drain                // (as na_pass does)
        mov     x19, #0
61:     ldp     x9, x10, [x28, #NHS_OLD]
        ADR_L   x11, qsa_gbm
        str     x9, [x11]
        ADR_L   x11, ah_q16
        str     x10, [x11]
        ADR_L   x11, aq_st
        str     xzr, [x11, #AQ_W0]
        mov     x0, x19
        b       8f
7:      mov     x0, #0
8:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// uint64 nh_sub(uint64 t x0) -> x0: how many of the pass's tokens t .. t + AH_G - 1
// there are; their queries and block bits are the ones of ah_q16, qsa_gbm. Leaf.
nh_sub:
        ADR_L   x9, nh_q
        ldp     x9, x10, [x9]
        add     x9, x9, x0, lsl #13     // (16 heads of 256 f16)
        .if     NA_H * NA_D * 2 != 8192
        .error  "nh_sub: a token's q"
        .endif
        ADR_L   x11, ah_q16
        str     x9, [x11]
        ADR_L   x11, qsa_bw
        ldr     x11, [x11]
        lsl     x11, x11, #3
        madd    x10, x11, x0, x10
        ADR_L   x11, qsa_gbm
        str     x10, [x11]
        ADR_L   x9, nh_st
        ldr     x9, [x9, #NHS_NN]
        sub     x9, x9, x0
        mov     x10, #AH_G
        cmp     x9, x10
        csel    x0, x9, x10, lo
        ret

// nh_cnt_item(item x0): how many of the pass's tokens want each of the blocks
// 256 x0 .. + 255: a byte each in nh_ct, at most 255. Leaf.
        .macro  NH_CNT q, h, r          // 16 blocks of a token, 1 to those it wants
        dup     v2.8h, v\q\().h[\h]
        cmtst   v2.16b, v2.16b, v9.16b
        sqsub   v\r\().16b, v\r\().16b, v2.16b
        .endm
nh_cnt_item:
        stp     d8, d9, [sp, #-16]!
        ADR_L   x9, nh_bm
        ldr     x9, [x9]
        add     x9, x9, x0, lsl #5      // 4 words of the first token
        ADR_L   x10, qsa_bw
        ldr     x10, [x10]
        lsl     x10, x10, #3
        ADR_L   x11, nh_st
        ldr     x11, [x11, #NHS_NN]
        movi    v8.16b, #0x80           // -128: sqsub of -1 stops at 127
        .irp    r, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        mov     v\r\().16b, v8.16b
        .endr
        ldr     x12, =0x0808040402020101
        ldr     x13, =0x8080404020201010
        fmov    d9, x12
        mov     v9.d[1], x13            // the bits of two bytes, in turn
1:      ldp     q0, q1, [x9]
        add     x9, x9, x10
        NH_CNT  0, 0, 16
        NH_CNT  0, 1, 17
        NH_CNT  0, 2, 18
        NH_CNT  0, 3, 19
        NH_CNT  0, 4, 20
        NH_CNT  0, 5, 21
        NH_CNT  0, 6, 22
        NH_CNT  0, 7, 23
        NH_CNT  1, 0, 24
        NH_CNT  1, 1, 25
        NH_CNT  1, 2, 26
        NH_CNT  1, 3, 27
        NH_CNT  1, 4, 28
        NH_CNT  1, 5, 29
        NH_CNT  1, 6, 30
        NH_CNT  1, 7, 31
        subs    x11, x11, #1
        b.ne    1b
        ADR_L   x9, nh_ct
        ldr     x9, [x9]
        add     x9, x9, x0, lsl #8
        .irp    r, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        eor     v0.16b, v\r\().16b, v8.16b
        uzp1    v1.16b, v0.16b, v0.16b  // the first byte's, the second's
        uzp2    v2.16b, v0.16b, v0.16b
        mov     v1.d[1], v2.d[0]
        str     q1, [x9], #16
        .endr
        ldp     d8, d9, [sp], #16
        ret

// uint64 nh_choose(void) -> x0 = 1: the hot blocks: those before the pass that at
// least n / NH_PART of its tokens want, or more of them, if NH_R rows do not hold
// them all; whole words of 16. Their first rows into qsa_bl, their bits into
// nh_hb, NHS_HW, NHS_R. 0: too few, or too many that all tokens want. Leaf.
nh_choose:
        ADR_L   x9, nh_st
        ldr     x10, [x9, #NHS_LIM]     // x10 = blocks to look at
        ldr     x11, [x9, #NHS_NN]
        lsr     x11, x11, #3            // x11 = the threshold
        .if     NH_PART != 8
        .error  "nh_choose: NH_PART"
        .endif
        ADR_L   x12, nh_ct
        ldp     x12, x13, [x12]         // x12 = the counts, x13 = nh_hb
        add     x14, x12, x10           // none past the last one, up to a line
        .rept   4
        str     xzr, [x14], #8
        .endr
1:      dup     v1.16b, w11
        movi    v2.16b, #1
        movi    v3.2d, #0
        mov     x14, x12
        mov     x15, #0                 // x15 = how many
        mov     x16, x10
2:      ldr     q0, [x14], #16
        cmhs    v0.16b, v0.16b, v1.16b
        and     v0.16b, v0.16b, v2.16b
        uaddlv  h0, v0.16b
        fmov    w17, s0
        add     x15, x15, x17
        subs    x16, x16, #16
        b.hi    2b
        cmp     x15, #(NH_R / 4)
        b.ls    3f
        add     x11, x11, x11, lsr #3   // an eighth more
        add     x11, x11, #1
        cmp     x11, #255
        b.ls    1b
        b       9f                      // (a budget of far more than 2048 rows)
3:      and     x15, x15, #~15
        cmp     x15, #(NH_LEAST / 4)
        b.lo    9f
        lsr     x16, x15, #4
        lsl     x17, x15, #2
        stp     x16, x17, [x9, #NHS_HW] // (NHS_R)
        ADR_L   x14, qsa_bw
        ldr     x14, [x14]
        mov     x16, x13
4:      str     xzr, [x16], #8
        subs    x14, x14, #1
        b.ne    4b
        ADR_L   x14, qsa_bl
        ldr     x14, [x14]
        mov     x16, #0                 // block
        mov     x17, #1
5:      ldrb    w9, [x12, x16]
        cmp     w9, w11
        b.lo    6f
        lsl     w9, w16, #2
        str     w9, [x14], #4
        lsr     x9, x16, #6
        ldr     x10, [x13, x9, lsl #3]
        lsl     x0, x17, x16            // (shifts are mod 64)
        orr     x10, x10, x0
        str     x10, [x13, x9, lsl #3]
        subs    x15, x15, #1
        b.eq    7f
6:      add     x16, x16, #1
        b       5b
7:      mov     x0, #1
        ret
9:      mov     x0, #0
        ret

// nh_kv_item(item x0): 64 hot rows of a kv head (item = kv head * chunks +
// chunk): na_kv_item's layouts, planes of NH_R positions. Leaf.
nh_kv_item:
        sub     sp, sp, #128
        stp     d8, d9, [sp]
        stp     d10, d11, [sp, #16]
        stp     d12, d13, [sp, #32]
        stp     d14, d15, [sp, #48]
        stp     x19, x20, [sp, #64]
        stp     x21, x22, [sp, #80]
        stp     x23, x24, [sp, #96]
        ADR_L   x9, nh_st
        ldr     x10, [x9, #NHS_HW]      // chunks: a word's rows each
        udiv    x11, x0, x10            // kv head
        msub    x12, x11, x10, x0
        lsl     x20, x12, #6            // x20 = position
        ADR_L   x19, qsa_bl
        ldr     x19, [x19]
        add     x19, x19, x20           // x19 = its blocks (4 bytes for 4 rows)
        add     x21, x20, #64           // x21 = the end
        ADR_L   x9, g_ctx
        ldr     x12, [x9, #CTX_MAX_SEQ]
        mul     x12, x12, x11
        ADR_L   x13, tp_kv_base
        ldr     x13, [x13]
        add     x13, x13, x12, lsl #9
        ldr     x14, [x9, #CTX_BUF_K_CACHE]
        ldr     x15, [x9, #CTX_BUF_V_CACHE]
        add     x14, x14, x13           // x14, x15 = the kv head's rows
        add     x15, x15, x13
        ADR_L   x9, na_b
        ldr     x9, [x9, #NB_PTR]
        ldr     x10, =(NH_KB / NA_KV)
        madd    x16, x11, x10, x9       // x16 = its K,
        ldr     x10, =NH_KB
        add     x17, x16, x10           // x17 = its V^T
        mov     x22, x20                // x22 = position
        ldr     x24, =(NH_R * 16)
        mov     x9, x19                 // the rows on their way
        mov     x10, #16
0:      ldr     w11, [x9], #4
        add     x12, x14, x11, lsl #9
        add     x13, x15, x11, lsl #9
        prfm    pldl2keep, [x12]
        prfm    pldl2keep, [x13]
        prfm    pldl2keep, [x12, #1024]
        prfm    pldl2keep, [x13, #1024]
        subs    x10, x10, #1
        b.ne    0b
1:      ldp     w0, w4, [x19], #8       // 8 rows: x0-x7
        add     x23, x15, x0, lsl #9    // (of V: two blocks from x23, x8)
        add     x8, x15, x4, lsl #9
        add     x0, x14, x0, lsl #9
        add     x4, x14, x4, lsl #9
        .irp    r, 1, 2, 3
        add     x\r, x0, #(\r * 512)
        .endr
        add     x5, x4, #512
        add     x6, x4, #1024
        add     x7, x4, #1536
        add     x9, x16, x22, lsl #4    // plane 0 from the position
        mov     x11, #32
2:      ldr     q0, [x0], #16
        ldr     q1, [x1], #16
        ldr     q2, [x2], #16
        ldr     q3, [x3], #16
        ldr     q4, [x4], #16
        ldr     q5, [x5], #16
        ldr     q6, [x6], #16
        ldr     q7, [x7], #16
        stp     q0, q1, [x9]
        stp     q2, q3, [x9, #32]
        stp     q4, q5, [x9, #64]
        stp     q6, q7, [x9, #96]
        add     x9, x9, x24
        subs    x11, x11, #1
        b.ne    2b
        mov     x0, x23                 // of V
        mov     x4, x8
        .irp    r, 1, 2, 3
        add     x\r, x0, #(\r * 512)
        .endr
        add     x5, x4, #512
        add     x6, x4, #1024
        add     x7, x4, #1536
        add     x9, x17, x22, lsl #9    // plane position / 8: 4 KiB
        mov     x11, #32
3:      ldr     q0, [x0], #16
        ldr     q1, [x1], #16
        ldr     q2, [x2], #16
        ldr     q3, [x3], #16
        ldr     q4, [x4], #16
        ldr     q5, [x5], #16
        ldr     q6, [x6], #16
        ldr     q7, [x7], #16
        zip1    v8.8h, v0.8h, v4.8h     // rows 0 4, 1 5, 2 6, 3 7
        zip2    v9.8h, v0.8h, v4.8h
        zip1    v10.8h, v1.8h, v5.8h
        zip2    v11.8h, v1.8h, v5.8h
        zip1    v12.8h, v2.8h, v6.8h
        zip2    v13.8h, v2.8h, v6.8h
        zip1    v14.8h, v3.8h, v7.8h
        zip2    v15.8h, v3.8h, v7.8h
        zip1    v0.8h, v8.8h, v12.8h    // 0 2 4 6
        zip2    v1.8h, v8.8h, v12.8h
        zip1    v2.8h, v10.8h, v14.8h   // 1 3 5 7
        zip2    v3.8h, v10.8h, v14.8h
        zip1    v4.8h, v9.8h, v13.8h
        zip2    v5.8h, v9.8h, v13.8h
        zip1    v6.8h, v11.8h, v15.8h
        zip2    v7.8h, v11.8h, v15.8h
        zip1    v16.8h, v0.8h, v2.8h    // 0 .. 7
        zip2    v17.8h, v0.8h, v2.8h
        zip1    v18.8h, v1.8h, v3.8h
        zip2    v19.8h, v1.8h, v3.8h
        zip1    v20.8h, v4.8h, v6.8h
        zip2    v21.8h, v4.8h, v6.8h
        zip1    v22.8h, v5.8h, v7.8h
        zip2    v23.8h, v5.8h, v7.8h
        stp     q16, q17, [x9]
        stp     q18, q19, [x9, #32]
        stp     q20, q21, [x9, #64]
        stp     q22, q23, [x9, #96]
        add     x9, x9, #128
        subs    x11, x11, #1
        b.ne    3b
        add     x22, x22, #8
        cmp     x22, x21
        b.lo    1b
        add     x9, x16, x20, lsl #4    // K: 64 positions, 16 bytes each in 32
        mov     x11, #32                // planes
4:      .irp    o, 0, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960
        add     x13, x9, #\o
        dc      cvac, x13
        .endr
        add     x9, x9, x24
        subs    x11, x11, #1
        b.ne    4b
        add     x9, x17, x20, lsl #9    // V^T: 512 each
        add     x14, x9, #(64 * 512)
6:      dc      cvac, x9
        add     x9, x9, #64
        cmp     x9, x14
        b.lo    6b
        dsb     sy
        ldp     x23, x24, [sp, #96]
        ldp     x21, x22, [sp, #80]
        ldp     x19, x20, [sp, #64]
        ldp     d14, d15, [sp, #48]
        ldp     d12, d13, [sp, #32]
        ldp     d10, d11, [sp, #16]
        ldp     d8, d9, [sp]
        add     sp, sp, #128
        ret

// void nh_begin(uint64 g x0): group g of the pass into slot g mod 2 (na_s, as
// npa_cur): its queries, and the job of its scores of the hot rows
nh_begin:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        and     x19, x0, #1
        ADR_L   x9, na_s
        add     x9, x9, x19, lsl #7
        ADR_L   x15, nh_st
        ldp     x1, x2, [x15, #NHS_NN]  // (NHS_A)
        lsl     x10, x0, #6             // its first token
        sub     x11, x1, x10
        mov     x12, #NH_M
        cmp     x11, x12
        csel    x11, x11, x12, lo       // its tokens
        stp     x11, x10, [x9, #NG_N]
        add     x12, x2, x10
        str     x12, [x9, #NG_A0]
        add     x13, x11, #15
        and     x13, x13, #~15          // Mq
        lsl     x14, x13, #3            // NK: 8 heads
        stp     x13, x14, [x9, #NG_MQ]
        ldr     x13, [x15, #NHS_R]
        str     x13, [x9, #NG_NPAD]
        add     x13, x13, #(NPA_KP - 1)
        lsr     x13, x13, #10
        mov     x14, #NPA_KP
        stp     x13, x14, [x9, #NG_NP]
        ADR_L   x10, na_b
        ldr     x10, [x10, #NB_PTR]
        ldr     x12, =NH_KB
        add     x11, x10, x12
        stp     x10, x11, [x9, #NC_KF]
        add     x10, x11, x12
        ldr     x11, =NH_SLOT
        madd    x10, x19, x11, x10
        add     x11, x10, #NH_O_O
        stp     x10, x11, [x9, #NC_QW]
        ldr     x12, =NH_O_P
        add     x11, x10, x12
        ldr     x12, =NH_O_S
        add     x12, x10, x12
        stp     x11, x12, [x9, #NC_PW]
        mov     x0, x19
        bl      na_use
        ADR_L   x0, na_q_item
        mov     x1, #NA_H
        bl      tp_for
        lsl     x0, x19, #1
        bl      nh_submit
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void nh_submit(uint64 j x0): job j as na_submit's: the scores of slot j / 2, or
// its sums (j odd): all kernels of a kv head a task, a third of the tasks a core
        .equ NS_P,      96              // npa_task's parameters
        .equ NS_C0,     184             // first task of core 0, 1, 2, and all
        .equ NS_SZ,     224
nh_submit:
        stp     x29, x30, [sp, #-NS_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x28, x0                 // x28 = job
        lsr     x9, x0, #1
        ADR_L   x19, na_s
        add     x19, x19, x9, lsl #7    // x19 = the group
        ADR_L   x9, na_b                // x20 = device address less the CPU's
        ldr     x20, [x9, #NB_DMA]
        ldr     x10, [x9, #NB_PTR]
        sub     x20, x20, x10
        ldr     x9, [x19, #NG_NPAD]     // tasks of a kv head: positions, or parts
        ldr     x10, [x19, #NG_NP]      // and halves
        add     x9, x9, #(NH_PT - 1)
        mov     x11, #NH_PT
        udiv    x9, x9, x11
        lsl     x10, x10, #1
        tst     x28, #1
        csel    x26, x9, x10, eq        // x26 = they
        lsl     x9, x26, #1             // (2 kv heads)
        mov     x11, #3
        str     xzr, [sp, #NS_C0]
        udiv    x10, x9, x11
        lsl     x12, x9, #1
        udiv    x12, x12, x11
        stp     x10, x12, [sp, #(NS_C0 + 8)]
        str     x9, [sp, #(NS_C0 + 24)]
        mov     x25, #0                 // x25 = task
        mov     x23, #0                 // x23 = kv head
2:      mov     x24, #0                 // x24 = its task
3:      ldr     x14, [x19, #NG_NK]
        ldr     x15, [x19, #NG_NPAD]
        mul     x13, x23, x14           // x13 = kernel j NK
        ldr     x9, =(NH_KB / NA_KV)
        mul     x12, x23, x9            // the kv head's K or V^T
        tbnz    x28, #0, 31f
        mov     x9, #NH_PT
        mul     x21, x24, x9            // p0
        sub     x10, x15, x21
        cmp     x10, x9
        csel    x10, x10, x9, lo        // P'
        lsr     x9, x10, #2
        mov     x11, #4
        stp     x9, x11, [sp, #(NS_P + NT_W)]
        mov     x9, #NA_D
        stp     x9, x14, [sp, #(NS_P + NT_K)]
        ldr     x9, [x19, #NC_KF]
        add     x9, x9, x12
        add     x9, x9, x21, lsl #4
        add     x9, x9, x20
        ldr     x11, =(NH_R * 16)
        stp     x9, x11, [sp, #(NS_P + NT_IN)]
        ldr     x9, [x19, #NC_QW]
        add     x9, x9, x13, lsl #9
        add     x9, x9, x20
        str     x9, [sp, #(NS_P + NT_WT)]
        ldr     x9, [x19, #NC_S]
        mul     x11, x13, x15
        add     x9, x9, x11, lsl #1
        add     x9, x9, x21, lsl #4
        add     x9, x9, x20
        lsl     x11, x15, #4
        stp     x9, x11, [sp, #(NS_P + NT_OUT)]
        stp     xzr, xzr, [sp, #(NS_P + NT_EW)] // f16 sums
        b       4f
31:     lsr     x10, x24, #1            // part
        lsl     x11, x10, #10           // c0
        sub     x9, x15, x11
        mov     x16, #NPA_KP
        cmp     x9, x16
        csel    x16, x9, x16, lo        // K'
        mov     x9, #32
        mov     x17, #4
        stp     x9, x17, [sp, #(NS_P + NT_W)]
        stp     x16, x14, [sp, #(NS_P + NT_K)]
        ldr     x9, [x19, #NC_VF]
        add     x9, x9, x12
        add     x9, x9, x11, lsl #9     // the planes from c0 / 8 on, 4 KiB each
        and     x17, x24, #1
        add     x9, x9, x17, lsl #11    // of the half
        add     x9, x9, x20
        mov     x17, #4096
        stp     x9, x17, [sp, #(NS_P + NT_IN)]
        ldr     x9, [x19, #NC_PW]       // P: j NK Npad + NK c0, 2 bytes each
        mul     x17, x13, x15
        madd    x17, x14, x11, x17
        add     x9, x9, x17, lsl #1
        add     x9, x9, x20
        str     x9, [sp, #(NS_P + NT_WT)]
        ldr     x9, [x19, #NC_OT]       // (part 2 + half) 2 NK + j NK, 512 each
        mul     x17, x24, x14
        add     x17, x13, x17, lsl #1
        add     x9, x9, x17, lsl #9
        add     x9, x9, x20
        mov     x17, #2048
        stp     x9, x17, [sp, #(NS_P + NT_OUT)]
        mov     x9, #1
        stp     xzr, x9, [sp, #(NS_P + NT_EW)]
4:      ldp     x9, x10, [sp, #NS_C0]   // the first of a core?
        ldr     x11, [sp, #(NS_C0 + 16)]
        cmp     x25, x9
        ccmp    x25, x10, #4, ne
        ccmp    x25, x11, #4, ne
        cset    x2, ne
        mov     x9, #NA_JT
        madd    x1, x28, x9, x25
        add     x0, sp, #NS_P
        bl      na_put
        add     x25, x25, #1
        add     x24, x24, #1
        cmp     x24, x26
        b.lo    3b
        add     x23, x23, #1
        cmp     x23, #NA_KV
        b.lo    2b
        mov     x0, x28
        add     x1, sp, #NS_C0
        bl      na_go
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #NS_SZ
        ret

// void nh_union(uint64 t x0): the pass's tokens t .. t + AH_G - 1 as a group of
// attnh.s's in aq_st: the blocks of their list, first the hot ones, then those
// that any of them wants beside, and each token's rows of it
nh_union:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        bl      nh_sub
        ADR_L   x20, aq_st
        ADR_L   x15, nh_st
        ldp     x9, x11, [x15, #NHS_LAY]        // (NHS_NN)
        ldr     x10, [x15, #NHS_A]
        add     x10, x10, x19           // the first one's position
        str     x0, [x20, #AQ_M]
        str     x10, [x20, #AQ_POS]
        str     x19, [x20, #AQ_B0]
        str     x9, [x20, #AQ_LAYER]
        ldr     x9, [x15, #NHS_HW]
        stp     xzr, x9, [x20, #AQ_K0]  // (AQ_W0)
        mov     x1, x0
        ADR_L   x11, qsa_ginfo          // t and its visible blocks
        mov     x12, x10
        mov     x13, x0
1:      add     x14, x12, #1
        lsr     x14, x14, #2
        stp     x12, x14, [x11], #16
        add     x12, x12, #1
        subs    x13, x13, #1
        b.ne    1b
        lsr     x12, x12, #2            // the word of the last one's block, or of
        lsr     x12, x12, #6            // the one after
        ADR_L   x11, qsa_bw
        ldr     x14, [x11]
        sub     x13, x14, #1
        cmp     x12, x13
        csel    x12, x12, x13, lo
        ADR_L   x11, qsa_gbm
        ldr     x11, [x11]
        ADR_L   x13, nh_hb
        ldr     x13, [x13]
        ADR_L   x16, qsa_bl
        ldr     x16, [x16]
        str     x16, [x20, #AQ_BL]
        add     x17, x16, x9, lsl #6    // behind the hot ones
        mov     x2, x17
        mov     x3, #0                  // word
2:      mov     x4, #0
        add     x5, x11, x3, lsl #3
        mov     x6, x1
3:      ldr     x7, [x5]
        orr     x4, x4, x7
        add     x5, x5, x14, lsl #3
        subs    x6, x6, #1
        b.ne    3b
        ldr     x7, [x13, x3, lsl #3]
        bic     x4, x4, x7
        lsl     x8, x3, #6
4:      cbz     x4, 5f
        rbit    x7, x4
        clz     x7, x7
        add     x7, x7, x8
        lsl     w7, w7, #2              // its first row
        str     w7, [x17], #4
        sub     x7, x4, #1
        and     x4, x4, x7
        b       4b
5:      add     x3, x3, #1
        cmp     x3, x12
        b.ls    2b
        cmp     x17, x2                 // (none: one that nobody wants)
        b.ne    6f
        and     w7, w10, #~3
        str     w7, [x17], #4
6:      sub     x17, x17, x16
        lsr     x17, x17, #2
        add     x9, x17, #15
        lsr     x9, x9, #4
        stp     x17, x9, [x20, #AQ_NB]  // (AQ_NW)
        ADR_L   x0, qsa_pass_item
        bl      tp_for
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// nh_in_item(item x0): 8 tokens (item / 4) and a quad of heads: their scores of
// their own hot blocks out of S (npa_cur; a line has 4 positions of 8 tokens of
// a head) to their places in ah_sc: rows of 4 heads in f32, times tp_scale.
// Nothing is written past a token's last hot block: the others' scores
// (ah_sc_item) are there already.
        .equ NHI_D,     96              // tokens there are, bytes of a token's scores
        .equ NHI_SZ,    (128 + 8 * 64)  // [128..): a block's scores, 8 tokens
        .macro  NH_TOK i, r, b          // token i: its scores' place, its bits
        ldp     x12, x16, [sp, #NHI_D]
        mov     x15, #\i
        madd    x16, x16, x15, x4
        madd    x15, x14, x15, x19
        cmp     x12, #\i
        csel    x\r, x16, x27, hi
        csel    x\b, x15, x28, hi
        .endm
        .macro  NH_ON i, r, b           // the block's to token i, if it is its own
        .if     \b
        ldr     x15, [x\b]
        lsr     x15, x15, x16
        .else
        lsr     x15, x12, x16
        .endif
        tbz     x15, #0, 77f
        ldp     q0, q1, [sp, #(128 + 64 * \i)]
        ldp     q2, q3, [sp, #(160 + 64 * \i)]
        stp     q0, q1, [x\r], #32
        stp     q2, q3, [x\r], #32
77:
        .endm
nh_in_item:
        sub     sp, sp, #NHI_SZ
        stp     x29, x30, [sp]
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        and     x1, x0, #3              // quad
        lsr     x2, x0, #2
        lsl     x2, x2, #3              // its first token
        ADR_L   x16, npa_cur
        ldp     x5, x6, [x16, #NG_MQ]   // Mq, NK
        ldr     x7, [x16, #NG_NPAD]     // R
        ldr     x8, [x16, #NC_S]
        ADR_L   x17, nh_st
        ldr     x9, [x17, #NHS_T]
        add     x9, x9, x2              // the token in the slot
        lsr     x10, x1, #1             // kv head
        and     x11, x1, #1
        lsl     x11, x11, #2            // head there
        madd    x9, x11, x5, x9
        madd    x9, x10, x6, x9         // kernel
        lsl     x10, x7, #1             // bytes a kernel
        madd    x0, x9, x10, x8         // x0-x3: the heads' planes
        mul     x10, x10, x5
        ADR_L   x15, aq_st
        ldr     x12, [x15, #AQ_M]
        ldr     x13, [x15, #AQ_BM]
        ldr     x14, [x15, #AQ_WS]
        lsl     x14, x14, #3
        madd    x13, x14, x2, x13       // the first token's bits
        ADR_L   x9, ah_sc
        ldr     x9, [x9]
        ADR_L   x11, ah_ss
        ldr     x11, [x11]
        madd    x9, x11, x2, x9
        ADR_L   x8, ah_qs
        ldr     x8, [x8]
        madd    x9, x8, x1, x9          // its scores
        sub     x12, x12, x2            // tokens that there are
        add     x1, x0, x10
        add     x2, x1, x10
        add     x3, x2, x10
        // x4-x11 = the tokens' places, x19-x26 their bits' words
        add     x27, sp, #128
        ADR_L   x28, nh_zero
        stp     x12, x11, [sp, #NHI_D]
        mov     x4, x9
        mov     x19, x13
        NH_TOK  1, 5, 20
        NH_TOK  2, 6, 21
        NH_TOK  3, 7, 22
        NH_TOK  4, 8, 23
        NH_TOK  5, 9, 24
        NH_TOK  6, 10, 25
        NH_TOK  7, 11, 26
        ldr     x27, [x17, #NHS_HW]     // x27 = words

        // the lines that are read, out of the caches: the NPU has written them
        mov     x12, #0
1:      ldr     x13, [x19, x12, lsl #3]
        .irp    r, 20, 21, 22, 23, 24, 25, 26
        ldr     x14, [x\r, x12, lsl #3]
        orr     x13, x13, x14
        .endr
        and     x13, x13, #0x1111111111111111 // a bit a block
        cbz     x13, 3f
        lsl     x15, x12, #10           // the word's lines: 16 of 64 bytes
2:      rbit    x14, x13
        clz     x14, x14                // 4 b
        add     x14, x15, x14, lsl #4
        add     x16, x0, x14
        dc      civac, x16
        add     x16, x1, x14
        dc      civac, x16
        add     x16, x2, x14
        dc      civac, x16
        add     x16, x3, x14
        dc      civac, x16
        sub     x14, x13, #1
        and     x13, x13, x14
        cbnz    x13, 2b
3:      add     x12, x12, #1
        cmp     x12, x27
        b.lo    1b
        dsb     sy

        ADR_L   x15, tp_scale           // (S is Q K^T as it is)
        ld1r    {v24.4s}, [x15]
        mov     x28, x27                // words left
4:      ldr     x12, [x19], #8
        mov     x17, x12
        .irp    r, 20, 21, 22, 23, 24, 25, 26
        ldr     x15, [x\r]
        orr     x17, x17, x15
        .endr
        cbz     x17, 8f
        mov     x16, #0                 // 4 b
5:      lsr     x15, x17, x16
        tbz     x15, #0, 7f
        .irp    h, 0, 1, 2, 3
        prfm    pldl1keep, [x\h, #384]
        .endr
        .irp    o, 0, 16, 32, 48
        ldr     q0, [x0, #\o]           // a position: 8 tokens of heads 0-3
        ldr     q1, [x1, #\o]
        ldr     q2, [x2, #\o]
        ldr     q3, [x3, #\o]
        zip1    v4.8h, v0.8h, v2.8h
        zip2    v5.8h, v0.8h, v2.8h
        zip1    v6.8h, v1.8h, v3.8h
        zip2    v7.8h, v1.8h, v3.8h
        zip1    v0.8h, v4.8h, v6.8h     // tokens 0 1, 2 3, 4 5, 6 7: 4 heads each
        zip2    v1.8h, v4.8h, v6.8h
        zip1    v2.8h, v5.8h, v7.8h
        zip2    v3.8h, v5.8h, v7.8h
        fcvtl   v16.4s, v0.4h
        fcvtl2  v17.4s, v0.8h
        fcvtl   v18.4s, v1.4h
        fcvtl2  v19.4s, v1.8h
        fcvtl   v20.4s, v2.4h
        fcvtl2  v21.4s, v2.8h
        fcvtl   v22.4s, v3.4h
        fcvtl2  v23.4s, v3.8h
        fmul    v16.4s, v16.4s, v24.4s
        fmul    v17.4s, v17.4s, v24.4s
        fmul    v18.4s, v18.4s, v24.4s
        fmul    v19.4s, v19.4s, v24.4s
        fmul    v20.4s, v20.4s, v24.4s
        fmul    v21.4s, v21.4s, v24.4s
        fmul    v22.4s, v22.4s, v24.4s
        fmul    v23.4s, v23.4s, v24.4s
        str     q16, [sp, #(128 + 64 * 0 + \o)]
        str     q17, [sp, #(128 + 64 * 1 + \o)]
        str     q18, [sp, #(128 + 64 * 2 + \o)]
        str     q19, [sp, #(128 + 64 * 3 + \o)]
        str     q20, [sp, #(128 + 64 * 4 + \o)]
        str     q21, [sp, #(128 + 64 * 5 + \o)]
        str     q22, [sp, #(128 + 64 * 6 + \o)]
        str     q23, [sp, #(128 + 64 * 7 + \o)]
        .endr
        NH_ON   0, 4, 0
        NH_ON   1, 5, 20
        NH_ON   2, 6, 21
        NH_ON   3, 7, 22
        NH_ON   4, 8, 23
        NH_ON   5, 9, 24
        NH_ON   6, 10, 25
        NH_ON   7, 11, 26
7:      .irp    h, 0, 1, 2, 3
        add     x\h, x\h, #64
        .endr
        add     x16, x16, #4
        cmp     x16, #64
        b.lo    5b
        b       9f
8:      .irp    h, 0, 1, 2, 3
        add     x\h, x\h, #1024
        .endr
9:      .irp    r, 20, 21, 22, 23, 24, 25, 26
        add     x\r, x\r, #8
        .endr
        subs    x28, x28, #1
        b.ne    4b
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        add     sp, sp, #NHI_SZ
        ret

// nh_sc_item(item x0): ah_sc_item for the words of blocks that are not hot
nh_sc_item:
        ADR_L   x9, aq_st
        ldr     x10, [x9, #AQ_NW]
        ldr     x11, [x9, #AQ_W0]
        sub     x12, x10, x11
        udiv    x13, x0, x12            // kv head
        msub    x14, x13, x12, x0
        add     x14, x14, x11
        madd    x0, x13, x10, x14
        b       ah_sc_item

// nh_p(token k x0 of the group in aq_st, quad x1): the quad's weights of the hot
// rows into P (the layout: npa_smax_item, npu.s), zeros for the blocks that are
// not the token's own; npa_p_clean puts the lines to memory for the NPU. Leaf.
        .macro  NH_TWO i, a, b, c, e    // blocks 2 i, 2 i + 1: heads 0-3
        sbfx    x11, x9, #(8 * \i), #1
        sbfx    x12, x9, #(8 * \i + 4), #1
        ldp     q0, q1, [x0]
        and     x13, x11, #32
        add     x0, x0, x13
        ldp     q2, q3, [x0]
        and     x13, x12, #32
        add     x0, x0, x13
        dup     v4.2d, x11
        dup     v5.2d, x12
        and     v0.16b, v0.16b, v4.16b
        and     v1.16b, v1.16b, v4.16b
        and     v2.16b, v2.16b, v5.16b
        and     v3.16b, v3.16b, v5.16b
        uzp1    v4.8h, v0.8h, v1.8h     // heads 0 2, 1 3
        uzp2    v5.8h, v0.8h, v1.8h
        uzp1    v6.8h, v2.8h, v3.8h
        uzp2    v7.8h, v2.8h, v3.8h
        uzp1    v\a\().8h, v4.8h, v6.8h
        uzp1    v\b\().8h, v5.8h, v7.8h
        uzp2    v\c\().8h, v4.8h, v6.8h
        uzp2    v\e\().8h, v5.8h, v7.8h
        .endm
nh_p:   sub     sp, sp, #64
        stp     x19, x20, [sp]
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     x25, x26, [sp, #48]
        ADR_L   x16, npa_cur
        ldp     x19, x20, [x16, #NG_MQ] // Mq, NK
        ldr     x21, [x16, #NG_NPAD]    // R
        ldr     x22, [x16, #NC_PW]
        ADR_L   x17, nh_st
        ldr     x23, [x17, #NHS_T]
        add     x23, x23, x0            // x23 = the token in the slot
        ADR_L   x15, aq_st
        ldr     x24, [x15, #AQ_BM]
        ldr     x9, [x15, #AQ_WS]
        mul     x9, x9, x0
        add     x24, x24, x9, lsl #3    // x24 = its bits
        ADR_L   x9, ah_w
        ldp     x25, x26, [x9]          // x26 = bytes of a quad's
        ldr     x9, [x9, #16]
        madd    x25, x9, x0, x25        // x25 = its weights
        mov     x17, x1                 // x17 = the quad
        madd    x25, x17, x26, x25
        mov     x0, x25                 // x0 = the weights
        mov     x1, x24                 // x1 = the words
        mov     x2, #0                  // x2 = position
        lsr     x3, x17, #1
        mul     x3, x3, x20
        madd    x3, x3, x21, xzr
        add     x3, x22, x3, lsl #1     // x3 = the kv head's P
2:      tst     x2, #(NPA_KP - 1)       // a part's first position: 4 heads' lines
        b.ne    3f
        sub     x4, x21, x2
        mov     x5, #NPA_KP
        cmp     x4, x5
        csel    x4, x4, x5, lo          // Kj
        mul     x5, x20, x2             // NK c0
        add     x5, x3, x5, lsl #1
        and     x6, x17, #1
        lsl     x6, x6, #2              // the quad's first head there
        madd    x6, x6, x19, x23        // kernel
        and     x7, x6, #15
        lsr     x6, x6, #4
        lsl     x4, x4, #5              // bytes of a group of 16 kernels
        madd    x5, x6, x4, x5
        add     x5, x5, x7, lsl #6      // x5, x6, x7, x8 = the lines
        lsr     x9, x19, #4
        mul     x9, x9, x4              // (Mq / 16 groups a head)
        add     x6, x5, x9
        add     x7, x6, x9
        add     x8, x7, x9
3:      ldr     x9, [x1], #8            // 16 blocks: two lines a head
        mov     x10, #2
4:      cbz     w9, 6f
        NH_TWO  0, 16, 20, 24, 28
        NH_TWO  1, 17, 21, 25, 29
        NH_TWO  2, 18, 22, 26, 30
        NH_TWO  3, 19, 23, 27, 31
5:      stp     q16, q17, [x5]
        stp     q18, q19, [x5, #32]
        stp     q20, q21, [x6]
        stp     q22, q23, [x6, #32]
        stp     q24, q25, [x7]
        stp     q26, q27, [x7, #32]
        stp     q28, q29, [x8]
        stp     q30, q31, [x8, #32]
        .irp    r, 5, 6, 7, 8
        add     x\r, x\r, #1024
        .endr
        lsr     x9, x9, #32
        subs    x10, x10, #1
        b.ne    4b
        add     x2, x2, #64
        cmp     x2, x21
        b.lo    2b
        ldp     x25, x26, [sp, #48]
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp]
        add     sp, sp, #64
        ret
6:      .irp    r, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        movi    v\r\().2d, #0
        .endr
        b       5b

// nh_w_item(item x0): 8 tokens (item / 4) and a quad of heads from S to P: their
// scores of the hot blocks to those of the others, the softmax over both, the
// weights of the hot ones into P: one after the other, so that the scores (a
// quarter of a megabyte) stay in the core's cache
nh_w_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        and     x20, x0, #3             // x20 = quad
        lsr     x19, x0, #2
        lsl     x19, x19, #3            // x19 = token
        bl      nh_in_item
        ADR_L   x9, aq_st
        ldr     x21, [x9, #AQ_M]
        add     x9, x19, #8
        cmp     x21, x9
        csel    x21, x21, x9, lo        // x21 = their end
1:      add     x0, x20, x19, lsl #2
        bl      ah_sm_item
        mov     x0, x19
        mov     x1, x20
        bl      nh_p
        add     x19, x19, #1
        cmp     x19, x21
        b.lo    1b
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// int nh_out(uint64 g x0) -> 0, or the ioctl's error: the sums of group g over the
// hot rows, when their job is done, onto the threads' in buf_batt
nh_out:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        and     x19, x0, #1
        lsl     x0, x19, #1
        add     x0, x0, #1
        bl      na_wait
        cbnz    x0, 9f
        add     x0, x19, #2
        bl      na_use
        ADR_L   x9, nh_st
        str     x19, [x9, #NHS_O]
        ADR_L   x9, npa_cur
        ldr     x0, [x9, #NC_OT]
        ldr     x1, [x9, #NG_NK]
        ldr     x10, [x9, #NG_NP]
        mul     x1, x1, x10
        lsl     x1, x1, #(1 + 1 + 9)    // kv heads, halves, 128 f32
        mov     x2, #1
        bl      npu_cm
        ADR_L   x9, npa_cur
        ldr     x1, [x9, #NG_N]
        add     x1, x1, #3
        lsr     x1, x1, #2
        lsl     x1, x1, #4
        ADR_L   x0, nh_out_item
        bl      tp_for
        mov     x0, #0
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// nh_out_item(item x0): na_out_item for up to NH_NP parts, times the heads'
// norms, added to the rows. Leaf.
nh_out_item:
        sub     sp, sp, #1024           // the row of a token that is not there
        ADR_L   x16, npa_cur
        ldp     x3, x4, [x16, #NG_N]    // tokens, the first in the pass
        ldp     x5, x6, [x16, #NG_MQ]   // Mq, NK
        add     x9, x3, #3
        lsr     x9, x9, #2
        udiv    x7, x0, x9              // head
        msub    x8, x7, x9, x0
        lsl     x8, x8, #2              // x8 = the first of the four
        ADR_L   x9, nh_st
        ldr     x9, [x9, #NHS_O]
        ADR_L   x10, nh_nm              // the norms of the head: 64 bytes a token
        add     x10, x10, x9, lsl #12
        add     x10, x10, x8, lsl #6
        add     x10, x10, x7, lsl #2
        ldr     s16, [x10]
        add     x11, x10, #64
        ld1     {v16.s}[1], [x11]
        add     x11, x10, #128
        ld1     {v16.s}[2], [x11]
        add     x11, x10, #192
        ld1     {v16.s}[3], [x11]
        lsr     x9, x7, #3
        and     x10, x7, #7
        mul     x9, x9, x6
        madd    x9, x10, x5, x9
        add     x9, x9, x8              // its kernel
        ldr     x10, [x16, #NC_OT]
        add     x9, x10, x9, lsl #9     // x9 = the plane of the four (2 KiB)
        lsl     x6, x6, #10             // x6 = bytes of a half (both kv heads)
        ldr     x17, [x16, #NG_NP]      // x17 = parts
        ADR_L   x15, g_ctx
        ldr     x14, [x15, #CTX_BUF_BATT]
        ldr     x15, [x15, #CTX_Q_DIM]
        lsl     x15, x15, #2
        add     x10, x4, x8
        madd    x14, x10, x15, x14
        add     x14, x14, x7, lsl #10   // the head's values in the first row
        sub     x10, x3, x8             // tokens that are there
        mov     x11, sp
        mov     x0, x14
        .irp    r, 1, 2, 3
        add     x14, x14, x15
        cmp     x10, #\r
        csel    x\r, x14, x11, hi
        .endr
        mov     x12, #2
1:      mov     x13, x9
        mov     x4, #32
2:      ldp     q0, q1, [x13]
        ldp     q2, q3, [x13, #32]
        mov     x5, x13
        mov     x7, x17
3:      subs    x7, x7, #1
        b.eq    4f
        add     x5, x5, x6, lsl #1      // the next part
        ldp     q4, q5, [x5]
        ldp     q6, q7, [x5, #32]
        fadd    v0.4s, v0.4s, v4.4s
        fadd    v1.4s, v1.4s, v5.4s
        fadd    v2.4s, v2.4s, v6.4s
        fadd    v3.4s, v3.4s, v7.4s
        b       3b
4:      add     x13, x13, #64
        .irp    r, 0, 1, 2, 3
        fmul    v\r\().4s, v\r\().4s, v16.4s
        .endr
        zip1    v4.4s, v0.4s, v2.4s     // value by value: a token a lane
        zip2    v5.4s, v0.4s, v2.4s
        zip1    v6.4s, v1.4s, v3.4s
        zip2    v7.4s, v1.4s, v3.4s
        zip1    v0.4s, v4.4s, v6.4s
        zip2    v1.4s, v4.4s, v6.4s
        zip1    v2.4s, v5.4s, v7.4s
        zip2    v3.4s, v5.4s, v7.4s
        .irp    r, 0, 1, 2, 3
        ldr     q4, [x\r]
        fadd    v4.4s, v4.4s, v\r\().4s
        str     q4, [x\r], #16
        .endr
        subs    x4, x4, #1
        b.ne    2b
        add     x9, x9, x6              // the other half
        subs    x12, x12, #1
        b.ne    1b
        add     sp, sp, #1024
        ret

// void nh_report(void): a line on the passes past the budget that were made here
nh_report:
        ADR_L   x9, nh_cnt
        ldr     x10, [x9]
        cbz     x10, 9f
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ldp     x19, x20, [x9]
        ldr     x21, [x9, #16]
        stp     xzr, xzr, [x9]
        stp     xzr, xzr, [x9, #16]
        mov     x0, #2
        ADR_L   x1, nhm_a
        bl      write_cstr
        mov     x0, #2
        mov     x1, x19
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, nhm_b
        bl      write_cstr
        mov     x0, #2
        mov     x1, x20
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, nhm_c
        bl      write_cstr
        mov     x0, #2
        udiv    x1, x21, x20
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, nhm_d
        bl      write_cstr
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
9:      ret

        .section .rodata
nhm_a:  .asciz "[asm-llm] npu    : of a document's attention "
nhm_b:  .asciz " passes, "
nhm_c:  .asciz " rows, each to "
nhm_d:  .asciz " hot ones\n"

        .bss
        .balign 64
nh_nm:  .skip 2 * NH_M * NA_H * 4       // [slot][token][head] the weights' norms
        .equ NHS_LAY,   0               // the pass: its layer, tokens, first position
        .equ NHS_NN,    8
        .equ NHS_A,     16
        .equ NHS_LIM,   24              // blocks before it
        .equ NHS_HW,    32              // hot blocks / 16, their rows
        .equ NHS_R,     40
        .equ NHS_T,     48              // the group's first token in its slot
        .equ NHS_O,     56              // the slot whose sums are read
        .equ NHS_OLD,   64              // qsa_gbm, ah_q16 of the others
nh_st:  .skip 80
        .balign 16
nh_zero: .skip NH_R / 8                 // bits of no token
nh_q:   .skip 8                         // the pass's queries as f16,
nh_bm:  .skip 8                         // its tokens' block bits;
nh_ct:  .skip 8                         // how many want a block,
nh_hb:  .skip 8                         // the hot ones' bits
nh_cnt: .skip 32                        // passes, their rows, rows x hot rows
nh_opt: .skip 8                         // --npu-docs: a prompt's tokens at most
nh_len: .skip 8                         // the tokens of the prompt that is read
nh_skip: .skip 8                        // a request's flag bit 24
nh_on:  .skip 8
