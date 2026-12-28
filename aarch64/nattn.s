// ============================================================================
// nattn.s - Qwen4's attention of a prompt's pass on the NPU (--npu-att)
//
// Up to QSA's budget (qsa.s: 512 blocks of 4 rows) a token attends to every row
// up to its own, so the scores of a group of tokens are one product Q K^T and
// its outputs one product P V. The four big cores make them near their peak and
// need a seventh of a long prompt's time for it, while the NPU has nothing to
// do; here it makes both, and the threads what lies between, the softmax.
//
// A pass of n tokens from position a: the rows 0 .. a + n - 1 of the layer's f16
// cache go into the NPU's layouts (na_kv_item: K [32][NA_N][8] and V^T
// [NA_N / 8][256][8] of each kv head; all of them for every pass, a few MB: no
// state is left from one pass to the next), then groups of NA_M tokens, one in
// each of two slots:
//
//  1. na_q_item: the queries as f16 into the weights' layout;
//  2. a job, S = Q K^T: positions are pixels, tokens kernels, sums in f32;
//  3. npa_smax_item (npu.s): the softmax of 4 tokens of a head, P as f16 into the
//     weights' layout, while the NPU has the other group's scores to make;
//  4. a job, O = P V: 128 of a head's 256 values are the pixels, positions the
//     channels, NPA_KP at a time, sums in f32;
//  5. na_out_item: a token's sums of the parts into its row of buf_batt.
//
// Every core has the same third of the kernels of both kv heads. K, V and q are
// the threads' f16 values; the scores are not rounded to f16 as there (attnh.s),
// the outputs differ from the threads' in the last bits.
//
// A pass past the budget, of few tokens or early in the prompt, of several
// answers, or after an error of the NPU is the threads'.
// ============================================================================
        .include "constants.s"
        .include "npudefs.s"

        .ifndef NA_ML
        .equ NA_ML,     7
        .endif
        .equ NA_M,      (1 << NA_ML)    // tokens of a group
        .equ NA_N,      2048            // positions at most
        .equ NA_PT,     512             // those of a task of scores: 8 banks of features
        .equ NA_MIN,    16              // tokens of a pass at least
        .ifndef NA_WORK
        .equ NA_WORK,   65536           // and n (2 a + n), twice its pairs of rows
        .endif
        // the buffer: K, V^T, then a slot's Q, O (part x half), P, S
        .equ NA_KB,     (NA_KV * NA_N * NA_D * 2)
        .equ NA_QB,     (NA_H * NA_M * NA_D * 2)
        .equ NA_OB,     (NA_H * NA_M * NA_D * 4 * (NA_N / NPA_KP))
        .equ NA_PB,     (NA_H * NA_M * NA_N * 2)
        .equ NA_SB,     (NA_PB * 2)
        .equ NA_O_O,    NA_QB
        .equ NA_O_P,    (NA_O_O + NA_OB)
        .equ NA_O_S,    (NA_O_P + NA_PB)
        .equ NA_SLOT,   (NA_O_S + NA_SB)
        .equ NA_SIZE,   (2 * NA_KB + 2 * NA_SLOT)
        .if     NA_N * NA_KV * 3 * 2 > NA_JT * NA_PT * 2 || NPA_KP != 1024
        .error  "nattn.s: more tasks than NA_JT, or parts of P V of another size"
        .endif

        .text
        .global na_opt, na_on, na_init, na_pass, na_report
        .global na_s, na_b, na_zero, na_drain, na_wait, na_use, na_put, na_go, na_q_item

// void na_init(void): after npu_init and qsa_init, with --npu-att: the buffers.
// Without one of them, or for another model, the attention stays on the threads
na_init:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, na_opt
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, g_npu_on
        ldr     x9, [x9]
        ADR_L   x10, ah_on
        ldr     x10, [x10]
        cmp     x9, #0
        ccmp    x10, #0, #4, ne
        b.eq    8f
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_N_HEADS]
        ldr     x11, [x9, #CTX_N_KV_HEADS]
        ldr     x12, [x9, #CTX_HEAD_DIM]
        cmp     x10, #NA_H
        ccmp    x11, #NA_KV, #0, eq
        mov     x13, #NA_D
        ccmp    x12, x13, #0, eq
        b.ne    8f
        mov     x0, #(4 * NA_JT * NPU_TASK_STRIDE)
        mov     x1, #NPU_MEM_UNCACHED
        ADR_L   x2, na_b + NB_SZ
        mov     x3, #0
        bl      npu_alloc
        cbnz    x0, 8f
        mov     x0, #(4 * NA_JT * 40 + 64)
        mov     x1, #NPU_MEM_KMAP
        ADR_L   x2, na_b + 2 * NB_SZ
        mov     x3, #0
        bl      npu_alloc
        cbnz    x0, 8f
        // the large buffer last: a failure before it keeps none of its size
        bl      nh_init                 // (with --npu-docs: its bytes, or 0)
        ldr     x9, =NA_SIZE
        cmp     x0, x9
        csel    x0, x0, x9, hi
        mov     x1, #NPU_MEM_PAGES
        ADR_L   x2, na_b
        mov     x3, #0
        bl      npu_alloc
        cbnz    x0, 8f
        mov     x9, #1
        ADR_L   x10, na_on
        str     x9, [x10]
        ADR_L   x1, nam_on
        b       7f
8:      ADR_L   x1, nam_off
7:      mov     x0, #2
        bl      write_cstr
9:      ldp     x29, x30, [sp], #16
        ret

// uint64 na_pass(uint64 layer x0, uint64 n x1, uint64 a x2) -> x0: 1: the
// attention of a pass of n tokens is done, the first at position a, as
// attn_h_pass does it group by group (their q at ap_qsrc, the outputs into the
// rows of buf_batt); 0: it is the threads' (nothing done, or a job failed)
na_pass:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x9, na_on
        ldr     x9, [x9]
        cbz     x9, 8f
        ADR_L   x9, g_npu_on            // (--serve's bit 12: a request without it)
        ldr     x9, [x9]
        cbz     x9, 8f
        ADR_L   x9, qsa_pk              // (a layer without an indexer: not
        ldr     x9, [x9, x0, lsl #3]    // attn_h_pass's)
        cbz     x9, 8f
        cmp     x1, #NA_MIN
        b.lo    8f
        add     x9, x1, x2, lsl #1
        mul     x9, x9, x1
        mov     x10, #NA_WORK
        cmp     x9, x10
        b.lo    8f
        add     x22, x1, x2             // x22 = the rows
        cmp     x22, #NA_N
        b.hi    7f
        lsr     x9, x22, #2
        ADR_L   x10, qsa_keep
        ldr     x10, [x10]
        cmp     x9, x10
        b.hi    7f
        mov     x19, x1                 // x19 = n
        mov     x20, x2                 // x20 = a
        ADR_L   x9, npu_herr            // (an NPU that failed: its matmuls say so)
        ldr     x9, [x9]
        cbnz    x9, 8f
        ADR_L   x9, na_rows
        str     x22, [x9]
        ADR_L   x0, na_kv_item
        add     x1, x22, #63
        lsr     x1, x1, #6
        lsl     x1, x1, #1
        bl      tp_for
        MPROF   36
        add     x21, x19, #(NA_M - 1)
        lsr     x21, x21, #NA_ML        // x21 = groups
        mov     x0, #0
        mov     x1, x19
        mov     x2, x20
        bl      na_begin
        cmp     x21, #1
        b.eq    1f
        mov     x0, #1
        mov     x1, x19
        mov     x2, x20
        bl      na_begin
1:      mov     x23, #0                 // x23 = group
2:      and     x24, x23, #1            // x24 = its slot
        lsl     x0, x24, #1
        bl      na_wait
        cbnz    x0, 77f
        mov     x0, x24
        bl      na_use
        ADR_L   x9, npa_cur             // its scores out of the caches
        ldr     x0, [x9, #NC_S]
        ldr     x1, [x9, #NG_NK]
        ldr     x10, [x9, #NG_NPAD]
        mul     x1, x1, x10
        lsl     x1, x1, #(2 + 1)        // (two kv heads)
        mov     x2, #1
        bl      npu_cm
        ADR_L   x9, npa_cur
        ldr     x1, [x9, #NG_N]
        add     x1, x1, #3
        lsr     x1, x1, #2
        lsl     x1, x1, #4              // (16 heads)
        ADR_L   x0, npa_smax_item
        bl      tp_for
        mov     x0, #NA_KV
        bl      npa_p_clean
        lsl     x0, x24, #1
        add     x0, x0, #1
        bl      na_submit
        ADR_L   x9, na_s                // (the group as na_out needs it: the
        add     x9, x9, x24, lsl #7     // slot's next one takes its place)
        .irp    o, 0, 32, 64, 96
        ldp     q0, q1, [x9, #\o]
        stp     q0, q1, [x9, #(2 * NC_SZ + \o)]
        .endr
        add     x0, x23, #2             // the slot's scores are read: the next
        cmp     x0, x21                 // group's into it
        b.hs    3f
        mov     x1, x19
        mov     x2, x20
        bl      na_begin
3:      cbz     x23, 4f                 // the outputs of the group before
        sub     x0, x23, #1
        bl      na_out
        cbnz    x0, 77f
4:      add     x23, x23, #1
        cmp     x23, x21
        b.lo    2b
        sub     x0, x23, #1
        bl      na_out
        cbnz    x0, 77f
        MPROF   37
        ADR_L   x9, na_cnt
        ldp     x10, x11, [x9]
        add     x10, x10, #1
        add     x11, x11, x19
        stp     x10, x11, [x9]
        mov     x0, #1
        b       9f
7:      bl      nh_pass                 // past the budget: nahot.s
        b       9f
77:     bl      na_drain                // a job failed: the others end first
8:      mov     x0, #0
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void na_begin(uint64 g x0, uint64 n x1, uint64 a x2): group g of the pass into
// slot g mod 2 (na_s, as npa_cur): its queries, and the job of its scores
na_begin:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        and     x19, x0, #1
        ADR_L   x9, na_s
        add     x9, x9, x19, lsl #7
        .if     NC_SZ != 128
        .error  "na_s: 128 bytes a slot"
        .endif
        lsl     x10, x0, #NA_ML         // its first token
        sub     x11, x1, x10
        mov     x12, #NA_M
        cmp     x11, x12
        csel    x11, x11, x12, lo       // its tokens
        stp     x11, x10, [x9, #NG_N]
        add     x12, x2, x10            // the first one's position
        str     x12, [x9, #NG_A0]
        add     x13, x11, #15
        and     x13, x13, #~15          // Mq
        lsl     x14, x13, #3            // NK: 8 heads
        stp     x13, x14, [x9, #NG_MQ]
        add     x13, x12, x11
        add     x13, x13, #31
        and     x13, x13, #~31          // Npad
        str     x13, [x9, #NG_NPAD]
        add     x13, x13, #(NPA_KP - 1)
        lsr     x13, x13, #10
        mov     x14, #NPA_KP
        stp     x13, x14, [x9, #NG_NP]
        ADR_L   x10, na_b
        ldr     x10, [x10, #NB_PTR]
        add     x11, x10, #NA_KB
        stp     x10, x11, [x9, #NC_KF]
        add     x10, x11, #NA_KB
        ldr     x11, =NA_SLOT
        madd    x10, x19, x11, x10
        add     x11, x10, #NA_O_O
        stp     x10, x11, [x9, #NC_QW]
        ldr     x12, =NA_O_P
        add     x11, x10, x12
        ldr     x12, =NA_O_S
        add     x12, x10, x12
        stp     x11, x12, [x9, #NC_PW]
        mov     x0, x19
        bl      na_use
        ADR_L   x0, na_q_item
        mov     x1, #NA_H
        bl      tp_for
        lsl     x0, x19, #1
        bl      na_submit
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void na_use(uint64 slot x0): npa_cur for the items; + 2: as its sums were made.
// Leaf.
na_use:
        ADR_L   x9, na_s
        add     x9, x9, x0, lsl #7
        ADR_L   x10, npa_cur
        .irp    o, 0, 32, 64, 96
        ldp     q0, q1, [x9, #\o]
        stp     q0, q1, [x10, #\o]
        .endr
        ret

// int na_out(uint64 g x0) -> 0, or the ioctl's error: the outputs of group g,
// when their job is done
na_out:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        and     x19, x0, #1
        lsl     x0, x19, #1
        add     x0, x0, #1
        bl      na_wait
        cbnz    x0, 9f
        add     x0, x19, #2
        bl      na_use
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
        ADR_L   x0, na_out_item
        bl      tp_for
        mov     x0, #0
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// int na_wait(uint64 j x0) -> 0, else the ioctl's error: job j (2 slot, + 1: the
// sums) done, asleep meanwhile
na_wait:
        ADR_L   x9, na_gen
        ldr     w0, [x9, x0, lsl #2]
na_wait_n:                              // the job of number w0
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        ADR_L   x20, npu_hdone
1:      ldar    w2, [x20]
        subs    w9, w2, w19
        b.pl    2f
        mov     x0, x20
        bl      nap_second              // returns at once if it changed (w2)
        cbz     x0, 1b
        ldar    w0, [x20]
        bl      npu_late
        b       1b
2:      ADR_L   x9, npu_herr
        ldr     x0, [x9]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void na_drain(): the jobs kicked so far done, whatever became of them: a pass
// that gives up leaves none that a later one could write under
na_drain:
        ADR_L   x9, npu_hgen
        ldr     w0, [x9]
        b       na_wait_n

// na_kv_item(item x0): 64 positions of a kv head (item = kv head * chunks +
// chunk): their rows of the layer's cache into K's planes, a line of 4 positions
// at a time, and into V^T's, 8 x 8 values at a time; zeros past the last row (P
// is zero there, and 0 times whatever lies there need not be). The lines go to
// memory for the NPU. Leaf.
na_kv_item:
        sub     sp, sp, #128
        stp     d8, d9, [sp]
        stp     d10, d11, [sp, #16]
        stp     d12, d13, [sp, #32]
        stp     d14, d15, [sp, #48]
        stp     x19, x20, [sp, #64]
        stp     x21, x22, [sp, #80]
        ADR_L   x9, na_rows
        ldr     x19, [x9]               // x19 = the rows
        add     x10, x19, #63
        lsr     x10, x10, #6
        udiv    x11, x0, x10            // kv head
        msub    x12, x11, x10, x0
        lsl     x20, x12, #6            // x20 = position
        add     x21, x20, #64           // x21 = the end: whole 32s
        add     x12, x19, #31
        and     x12, x12, #~31
        cmp     x21, x12
        csel    x21, x21, x12, lo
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
        mov     x10, #(NA_KB / NA_KV)
        madd    x16, x11, x10, x9       // x16 = its K,
        add     x17, x16, #NA_KB        // x17 = its V^T
        mov     x22, x20                // x22 = position
1:      ADR_L   x8, na_zero             // 8 rows of K: x0-x7
        .irp    r, 0, 1, 2, 3, 4, 5, 6, 7
        add     x9, x22, #\r
        cmp     x9, x19
        add     x9, x14, x9, lsl #9
        csel    x\r, x9, x8, lo
        .endr
        add     x9, x16, x22, lsl #4    // plane 0 from the position
        mov     x10, #(NA_N * 16)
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
        add     x9, x9, x10
        subs    x11, x11, #1
        b.ne    2b
        .irp    r, 0, 1, 2, 3, 4, 5, 6, 7       // of V
        add     x9, x22, #\r
        cmp     x9, x19
        add     x9, x15, x9, lsl #9
        csel    x\r, x9, x8, lo
        .endr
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
        sub     x12, x21, x20           // the item's positions
        add     x9, x16, x20, lsl #4    // K: 16 bytes each in 32 planes
        mov     x11, #32
4:      mov     x13, x9
        add     x14, x9, x12, lsl #4
5:      dc      cvac, x13
        add     x13, x13, #64
        cmp     x13, x14
        b.lo    5b
        add     x9, x9, x10
        subs    x11, x11, #1
        b.ne    4b
        add     x9, x17, x20, lsl #9    // V^T: 512 each
        add     x14, x9, x12, lsl #9
6:      dc      cvac, x9
        add     x9, x9, #64
        cmp     x9, x14
        b.lo    6b
        dsb     sy
        ldp     x21, x22, [sp, #80]
        ldp     x19, x20, [sp, #64]
        ldp     d14, d15, [sp, #48]
        ldp     d12, d13, [sp, #32]
        ldp     d10, d11, [sp, #16]
        ldp     d8, d9, [sp]
        add     sp, sp, #128
        ret

// na_q_item(head x0): its queries of the slot's group (npa_cur) as f16 kernels:
// token t is kernel g Mq + t of its kv head, g the head's number there; groups
// of 16 kernels, [8 blocks of 32 values][16][32]. Leaf.
na_q_item:
        ADR_L   x16, npa_cur
        ldp     x3, x4, [x16, #NG_N]    // tokens, the first in the pass
        ldp     x5, x6, [x16, #NG_MQ]   // Mq, NK
        lsr     x7, x0, #3
        and     x8, x0, #7
        mul     x7, x7, x6
        madd    x7, x8, x5, x7          // kernel of token 0
        ldr     x9, [x16, #NC_QW]
        add     x9, x9, x7, lsl #9      // x9 = its group of 16
        ADR_L   x10, ap_qsrc
        ldp     x1, x2, [x10]           // the rows, bytes from one to the next
        madd    x1, x4, x2, x1
        add     x1, x1, x0, lsl #10
        mov     x13, #0                 // t
1:      lsr     x10, x13, #4
        add     x10, x9, x10, lsl #13   // its group
        and     x11, x13, #15
        add     x10, x10, x11, lsl #6   // its row there
        mov     x14, x1
        mov     x15, #8
2:      ldp     q0, q1, [x14]
        ldp     q2, q3, [x14, #32]
        ldp     q4, q5, [x14, #64]
        ldp     q6, q7, [x14, #96]
        add     x14, x14, #128
        fcvtn   v16.4h, v0.4s
        fcvtn2  v16.8h, v1.4s
        fcvtn   v17.4h, v2.4s
        fcvtn2  v17.8h, v3.4s
        fcvtn   v18.4h, v4.4s
        fcvtn2  v18.8h, v5.4s
        fcvtn   v19.4h, v6.4s
        fcvtn2  v19.8h, v7.4s
        stp     q16, q17, [x10]
        stp     q18, q19, [x10, #32]
        add     x10, x10, #1024
        subs    x15, x15, #1
        b.ne    2b
        add     x1, x1, x2
        add     x13, x13, #1
        cmp     x13, x3
        b.lo    1b
        add     x12, x3, #15            // its groups to memory
        lsr     x12, x12, #4
        add     x12, x9, x12, lsl #13
3:      dc      cvac, x9
        add     x9, x9, #64
        cmp     x9, x12
        b.lo    3b
        dsb     sy
        ret

// na_out_item(item x0): four tokens of a head (item = head * fours + four): the
// sums of the parts of P V, both halves of the head's values, into the tokens'
// rows of buf_batt. Leaf.
na_out_item:
        sub     sp, sp, #1024           // the row of a token that is not there
        ADR_L   x16, npa_cur
        ldp     x3, x4, [x16, #NG_N]    // tokens, the first in the pass
        ldp     x5, x6, [x16, #NG_MQ]   // Mq, NK
        add     x9, x3, #3
        lsr     x9, x9, #2
        udiv    x7, x0, x9              // head
        msub    x8, x7, x9, x0
        lsl     x8, x8, #2              // x8 = the first of the four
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
        add     x5, x9, x6, lsl #1      // the second part
        mov     x4, #32
2:      ldp     q0, q1, [x13]
        ldp     q2, q3, [x13, #32]
        add     x13, x13, #64
        cmp     x17, #1
        b.eq    3f
        ldp     q4, q5, [x5]
        ldp     q6, q7, [x5, #32]
        add     x5, x5, #64
        fadd    v0.4s, v0.4s, v4.4s
        fadd    v1.4s, v1.4s, v5.4s
        fadd    v2.4s, v2.4s, v6.4s
        fadd    v3.4s, v3.4s, v7.4s
3:      zip1    v4.4s, v0.4s, v2.4s     // value by value: a token a lane
        zip2    v5.4s, v0.4s, v2.4s
        zip1    v6.4s, v1.4s, v3.4s
        zip2    v7.4s, v1.4s, v3.4s
        zip1    v0.4s, v4.4s, v6.4s
        zip2    v1.4s, v4.4s, v6.4s
        zip1    v2.4s, v5.4s, v7.4s
        zip2    v3.4s, v5.4s, v7.4s
        str     q0, [x0], #16
        str     q1, [x1], #16
        str     q2, [x2], #16
        str     q3, [x3], #16
        subs    x4, x4, #1
        b.ne    2b
        add     x9, x9, x6              // the other half
        subs    x12, x12, #1
        b.ne    1b
        add     sp, sp, #1024
        ret

// void na_submit(uint64 j x0): job j (na_wait) to the NPU, its number into na_gen:
// the scores of slot j / 2, or its sums (j odd). A core has the kernels k0 .. k1
// of both kv heads, its tasks chained one to the next:
//   scores: positions p0 .. p0 + P', P' <= NA_PT, as 4 lines of P' / 4 pixels of
//     256 channels, f32 sums into the kernels' planes of Npad pixels from p0 on;
//   sums: positions c0 .. c0 + K', K' <= NPA_KP, are the channels, 128 of the
//     values 4 lines of 32 pixels, f32 sums into planes of their own for every
//     part and half
        .equ NS_P,      96              // npa_task's parameters
        .equ NS_C0,     184             // first task of core 0, 1, 2, and all
        .equ NS_SZ,     224
na_submit:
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
        mov     x25, #0                 // x25 = task
        mov     x22, #0                 // x22 = core
1:      add     x9, sp, #NS_C0
        str     x25, [x9, x22, lsl #3]
        ldr     x9, [x19, #NG_NK]       // k0 = core NK / 3, k1, in whole 16s
        mov     x11, #3
        mul     x26, x9, x22
        udiv    x26, x26, x11
        and     x26, x26, #~15          // x26 = k0
        add     x10, x22, #1
        mul     x27, x9, x10
        udiv    x27, x27, x11
        and     x27, x27, #~15          // (NK itself for the last: whole 128s)
        cmp     x22, #2
        csel    x27, x9, x27, eq
        sub     x27, x27, x26           // x27 = its kernels
        mov     x23, #0                 // x23 = kv head
2:      mov     x24, #0                 // x24 = p0, or part * 2 + half
3:      ldr     x14, [x19, #NG_NK]
        ldr     x15, [x19, #NG_NPAD]
        mul     x13, x23, x14
        add     x13, x13, x26           // x13 = kernel j NK + k0
        mov     x9, #(NA_KB / NA_KV)
        mul     x12, x23, x9            // the kv head's K or V^T
        tbnz    x28, #0, 31f
        subs    x10, x15, x24
        b.ls    5f
        mov     x9, #NA_PT
        cmp     x10, x9
        csel    x10, x10, x9, lo        // P'
        lsr     x9, x10, #2
        mov     x11, #4
        stp     x9, x11, [sp, #(NS_P + NT_W)]
        mov     x9, #NA_D
        stp     x9, x27, [sp, #(NS_P + NT_K)]
        ldr     x9, [x19, #NC_KF]
        add     x9, x9, x12
        add     x9, x9, x24, lsl #4
        add     x9, x9, x20
        mov     x11, #(NA_N * 16)
        stp     x9, x11, [sp, #(NS_P + NT_IN)]
        ldr     x9, [x19, #NC_QW]
        add     x9, x9, x13, lsl #9
        add     x9, x9, x20
        str     x9, [sp, #(NS_P + NT_WT)]
        ldr     x9, [x19, #NC_S]
        mul     x11, x13, x15
        add     x9, x9, x11, lsl #2
        add     x9, x9, x24, lsl #4
        add     x9, x9, x20
        lsl     x11, x15, #4
        stp     x9, x11, [sp, #(NS_P + NT_OUT)]
        add     x24, x24, #NA_PT
        b       4f
31:     ldr     x9, [x19, #NG_NP]
        lsr     x10, x24, #1            // part
        cmp     x10, x9
        b.hs    5f
        lsl     x11, x10, #10           // c0
        sub     x9, x15, x11
        mov     x16, #NPA_KP
        cmp     x9, x16
        csel    x16, x9, x16, lo        // K'
        mov     x9, #32
        mov     x17, #4
        stp     x9, x17, [sp, #(NS_P + NT_W)]
        stp     x16, x27, [sp, #(NS_P + NT_K)]
        ldr     x9, [x19, #NC_VF]
        add     x9, x9, x12
        add     x9, x9, x11, lsl #9     // the planes from c0 / 8 on, 4 KiB each
        and     x17, x24, #1
        add     x9, x9, x17, lsl #11    // of the half
        add     x9, x9, x20
        mov     x17, #4096
        stp     x9, x17, [sp, #(NS_P + NT_IN)]
        ldr     x9, [x19, #NC_PW]       // P: j NK Npad + NK c0 + k0 K', 2 bytes each
        mul     x17, x23, x14
        mul     x17, x17, x15
        madd    x17, x14, x11, x17
        madd    x17, x26, x16, x17
        add     x9, x9, x17, lsl #1
        add     x9, x9, x20
        str     x9, [sp, #(NS_P + NT_WT)]
        ldr     x9, [x19, #NC_OT]       // (part 2 + half) 2 NK + j NK + k0, 512 each
        mul     x17, x24, x14
        add     x17, x13, x17, lsl #1
        add     x9, x9, x17, lsl #9
        add     x9, x9, x20
        mov     x17, #2048
        stp     x9, x17, [sp, #(NS_P + NT_OUT)]
        add     x24, x24, #1
4:      mov     x9, #1
        stp     xzr, x9, [sp, #(NS_P + NT_EW)]
        mov     x9, #NA_JT
        madd    x1, x28, x9, x25        // its list
        add     x9, sp, #NS_C0          // the core's task before chains to it
        ldr     x9, [x9, x22, lsl #3]
        cmp     x25, x9
        cset    x2, ne
        add     x0, sp, #NS_P
        bl      na_put
        add     x25, x25, #1
        b       3b
5:      add     x23, x23, #1
        cmp     x23, #NA_KV
        b.lo    2b
        add     x22, x22, #1
        cmp     x22, #3
        b.lo    1b
        str     x25, [sp, #(NS_C0 + 24)]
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

// void na_put(uint64 *p x0, uint64 t x1, uint64 chain x2): task t of the table, by
// npa_task's parameters at p; chain: the list before it goes on with it
na_put:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x1
        mov     x20, x2
        mov     x1, x0
        ADR_L   x9, na_b + NB_SZ
        ldr     x0, [x9, #NB_PTR]
        add     x0, x0, x19, lsl #10
        bl      npa_task
        ADR_L   x9, na_b + NB_SZ
        ldp     x10, x9, [x9, #NB_OBJ]  // (NB_DMA)
        add     x9, x9, x19, lsl #10
        ADR_L   x10, na_b + 2 * NB_SZ
        ldr     x0, [x10, #NB_PTR]
        mov     x10, #40                // struct rknpu_task
        madd    x0, x19, x10, x0
        stp     wzr, wzr, [x0]          // flags, op_idx
        mov     w10, #0x1d              // enable_mask: PC, CNA, DPU, DPU RDMA
        mov     w11, #0x300             // int_mask: the end of the DPU
        stp     w10, w11, [x0, #8]
        mov     w10, #0x1ffff           // int_clear, int_status
        stp     w10, wzr, [x0, #16]
        mov     w10, #NPU_TASK_BODY     // regcfg_amount, regcfg_offset
        stp     w10, wzr, [x0, #24]
        str     x9, [x0, #32]           // regcmd_addr
        cbz     x20, 1f
        ADR_L   x10, na_b + NB_SZ
        ldr     x0, [x10, #NB_PTR]
        sub     x10, x19, #1
        add     x0, x0, x10, lsl #10
        lsl     x10, x9, #16
        movk    x10, #0x0010            // PC_BASE_ADDRESS: this list
        movk    x10, #T_PC, lsl #48
        str     x10, [x0, #(NPU_TASK_BODY * 8)]
        movz    x10, #0x0014            // PC_REGISTER_AMOUNTS: its size
        movk    x10, #NPU_CHAIN_AMOUNT, lsl #16
        movk    x10, #T_PC, lsl #48
        str     x10, [x0, #((NPU_TASK_BODY + 1) * 8)]
1:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void na_go(uint64 j x0, uint64 *c x1): job j to the NPU, its number into
// na_gen: its tasks NA_JT j + c[0] .. c[1] on core 0, .. c[2], .. c[3] on 1, 2
na_go:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x28, [sp, #32]
        mov     x28, x0
        mov     x19, x1
        ADR_L   x20, na_sub             // one submit: the three chains
        mov     x9, #112
        madd    x20, x28, x9, x20
        .irp    o, 0, 16, 32, 48, 64, 80
        stp     xzr, xzr, [x20, #\o]
        .endr
        str     xzr, [x20, #96]
        mov     w9, #NPU_JOB_FLAGS
        mov     w10, #6000              // ms
        stp     w9, w10, [x20]
        ldr     x9, [x19, #24]
        str     w9, [x20, #12]          // task_number
        ADR_L   x9, na_b + 2 * NB_SZ
        ldr     x9, [x9, #NB_OBJ]
        str     x9, [x20, #24]          // task_obj_addr (domain 0)
        mov     w9, #7
        mov     w10, #-1
        stp     w9, w10, [x20, #56]     // core_mask, fence_fd
        mov     x9, #NA_JT
        mul     x9, x28, x9             // the job's first
        mov     x10, x19
        add     x11, x20, #80           // subcore_task[2 + c]: the first, how many
        mov     x12, #3
6:      ldp     x13, x14, [x10], #8
        sub     x14, x14, x13
        add     x13, x13, x9
        stp     w13, w14, [x11], #8
        subs    x12, x12, #1
        b.ne    6b
        ADR_L   x9, npu_hgen            // a place in the helper's queue
        ldr     w0, [x9]
        sub     w0, w0, #(NPU_HQ - 2)
        bl      na_wait_n
        ADR_L   x9, npu_hgen            // (npu_ring_chunk asks for its matmul)
        ldr     w10, [x9]
        add     w10, w10, #1
        and     x10, x10, #(NPU_HQ - 1)
        ADR_L   x9, npu_hm
        mov     x11, #63
        str     x11, [x9, x10, lsl #3]
        mov     x0, x28
        mov     x1, x20
        bl      npu_kick
        ADR_L   x9, npu_hgen
        ldr     w10, [x9]
        ADR_L   x9, na_gen
        str     w10, [x9, x28, lsl #2]
        ldr     x28, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void na_report(void): a line on the prompt's passes whose attention the NPU made
na_report:
        ADR_L   x9, na_cnt
        ldr     x10, [x9]
        cbz     x10, 9f
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ldp     x19, x20, [x9]
        stp     xzr, xzr, [x9]
        mov     x0, #2
        ADR_L   x1, nam_a
        bl      write_cstr
        mov     x0, #2
        mov     x1, x19
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, nam_b
        bl      write_cstr
        mov     x0, #2
        mov     x1, x20
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, nam_c
        bl      write_cstr
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
9:      ret

        .section .rodata
nam_on:  .asciz "[asm-llm] npu    : the prompt's attention, up to 2048 rows\n"
nam_off: .asciz "[asm-llm] npu    : the attention stays on the threads (its model, or no memory)\n"
nam_a:   .asciz "[asm-llm] npu    : the attention of "
nam_b:   .asciz " passes, "
nam_c:   .asciz " rows\n"

        .bss
        .balign 64
na_zero: .skip 512                      // a row of zeros
na_s:    .skip 4 * NC_SZ                // the slots' groups, as npa_cur: of the
                                        // scores, then of the sums
na_sub:  .skip 4 * 112                  // the jobs' struct rknpu_submit
na_b:    .skip 3 * NB_SZ                // the buffer, the register lists, the tasks
na_opt:  .skip 8                        // --npu-att
na_on:   .skip 8                        // the buffers are there
na_rows: .skip 8                        // rows of K and V for the pass
na_cnt:  .skip 16                       // passes, their rows
na_gen:  .skip 16                       // u32 [4] the jobs' numbers (npu_hgen)
