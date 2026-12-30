// ============================================================================
// mtntest.s - mtpn.s against mtp_kv_batch, without the NPU and the model
// (mtntest.sh; qemu-aarch64)
//
// A model of the real sizes with random weights is laid out in memory: the
// MTP block's eh_proj, attention mixer and fused projection as Q8_0 rows (with
// a second argument Q5_K ones) and their repacked copy, its norms, the indexer's rows, an embedding of a few
// words, random streams of a prompt. Then
//   A  mtp_prefill makes the block's entries of positions 4 .. 115 as it does
//      now (no pass noted: mtp_kv_batch, eight positions at a time);
//   B  from the same state, mtn_pass makes those of two passes that end early
//      (10 .. 61: its blocks begin at 12; 76 .. 113: they end at 111), not
//      those of a pass between them (67 .. 74, as one that ends at a
//      snapshot's position) and of the last one (117 .. 119); then
//      mtp_prefill the missing ones. Count its calls to emb_row in a
//      copy of mtp.o: 8 + 16 + 8 positions, including the ring's tail.
// In B the NPU is npu_mm_run below: the matmul of npu_mm_ins computed here in
// fp16 from the slot's input planes and the block's fp16 weights, as the real
// npu_mtp_conv wrote them, into the output planes, part of K by part (fp32
// sums, fp16 outputs, a part after the first added to the fp16 outputs so far;
// three copies where the cores share the parts). Everything else is the
// engine's code: npu_mtp_kinds, npu_mtp_conv, npu_mm_ins, mtn_pass and its
// items, q35_mixn, qsa_pf_blk, mtp_prefill, mtn_look, mtn_gap.
// Compared: the rows of the block's K and V cache, the blocks' keys, the
// indexer's ring. What mtp_prefill made in both must be the same bits, what a
// pass made the same up to the rounding (Q8_0 inputs there, fp16 here), and
// the ring must be untouched by the passes and end as in A.
//   C  passes that must not make entries make none; one with a stream that
//      is not finite runs its jobs and is not noted. Repeat with only V
//      infinite and check reuse of the slot before and after that pass.
// Exit code 0: all checks passed.
// ============================================================================
        .include "constants.s"
        .include "npudefs.s"

        .equ T_DIM,     2048
        .equ T_LR,      256
        .equ T_NH,      16
        .equ T_NKV,     2
        .equ T_HD,      256
        .equ T_QD,      (T_NH * T_HD)
        .equ T_KVD,     (T_NKV * T_HD)
        .equ T_ROT,     64
        .equ T_NL,      2                       // the block is layer 2
        .equ T_SEQ,     128
        .equ T_VOC,     64
        .equ T_N,       117                     // the prompt's tokens
        .equ T_A,       4                       // the first entry to make
        .equ T_B,       (T_N - 1)               // the one after the last
        .equ T_BLK,     (T_SEQ / 4 + 1)
        .equ T_PPM,     30000                   // a pass's rows against A's: the
                                                // differences' rms over the values'
                                                // rms, at most (3 %)

        .equ T_DELTA,   0x4000000               // the copy's distance (g_mm_delta)
        .equ O_EH,      0x0100000               // offsets in the "file"
        .equ O_ADI,     0x1000000
        .equ O_AUP,     0x1400000
        .equ O_PROJ,    0x1800000
        .equ O_EMB,     0x3000000
        .equ O_ANORM,   0x3100000
        .equ O_KN,      0x3110000
        .equ O_HNORM,   0x3120000
        .equ O_ENORM,   0x3130000
        .equ O_IK,      0x3140000
        .equ O_IKN,     0x3250000
        .equ O_INVF,    0x3260000
        .equ O_BUFS,    (2 * T_DELTA)           // the buffers (h_alloc)
        .equ T_ARENA,   0x40000000

        // the entries of npu.s that the software NPU reads (its locals)
        .equ NK_K,      0
        .equ NK_N,      8
        .equ NK_MT,     64
        .equ NK_KOFF,   72
        .equ NK_SPLIT,  88
        .equ NK_KP,     96
        .equ NK_KL,     104
        .equ NK_KC,     120
        .equ NK_SZ,     128
        .equ NPU_NK,    15

        .macro  SAY s
        mov     x0, #1
        ADR_L   x1, \s
        bl      write_cstr
        .endm
        .macro  NUM r
        mov     x1, \r
        mov     x0, #1
        bl      write_u64
        .endm

        .text
        .global mtn_test, npu_mm_run

// --- small helpers ----------------------------------------------------------

// uint64 h_rnd(void) -> x0: xorshift64*. x9, x10.
h_rnd:  ADR_L   x9, h_seed
        ldr     x0, [x9]
        eor     x0, x0, x0, lsr #12
        eor     x0, x0, x0, lsl #25
        eor     x0, x0, x0, lsr #27
        str     x0, [x9]
        ldr     x10, =0x2545F4914F6CDD1D
        mul     x0, x0, x10
        ret

// void *h_alloc(uint64 bytes x0) -> x0: zeroed memory of the arena, 64-byte
// aligned, a line of slack after it. x9-x11.
h_alloc:
        ADR_L   x9, h_top
        ldr     x10, [x9]
        add     x11, x0, #127
        and     x11, x11, #~63
        add     x11, x10, x11
        str     x11, [x9]
        mov     x0, x10
        ret

// void h_f32(float *p x0, uint64 n x1, float lo s0, float span s1): n values
// lo + span u, u in [0, 1)
h_f32:  stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     d8, d9, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        fmov    s8, s0
        fmov    s9, s1
1:      bl      h_rnd
        lsr     x0, x0, #40                     // 24 bits
        ucvtf   s0, x0
        ldr     s1, =0x33800000                 // 2^-24
        fmul    s0, s0, s1
        fmadd   s0, s0, s9, s8
        str     s0, [x19], #4
        subs    x20, x20, #1
        b.ne    1b
        ldp     d8, d9, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void h_q8(void *rows x0, uint64 M x1, uint64 K x2, uint32 sbits w3): M
// Q8_0 rows of the file's form: K int8 in [-127, 127], then K / 32 fp16
// scales with the bits sbits | 10 random ones (sbits = 0x1800: [2^-9, 2^-8))
h_q8:   stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     w22, w3
1:      mov     x23, x21
        movi    v1.16b, #0x81                   // -127
2:      bl      h_rnd
        mov     x24, x0
        bl      h_rnd
        fmov    d0, x24
        mov     v0.d[1], x0
        smax    v0.16b, v0.16b, v1.16b
        str     q0, [x19], #16
        subs    x23, x23, #16
        b.ne    2b
        lsr     x23, x21, #5
3:      bl      h_rnd
        and     w0, w0, #0x3ff
        orr     w0, w0, w22
        strh    w0, [x19], #2
        subs    x23, x23, #1
        b.ne    3b
        subs    x20, x20, #1
        b.ne    1b
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void h_q5(void *rows x0, uint64 M x1, uint64 K x2, uint32 sbits w3): M
// Q5_K rows of the file's form (matmulq4.s): K / 2 random bytes, a header per
// 256 weights (d with the bits sbits - 0x800 | 10 random ones, dmin = 15.5 d,
// sc_j = m_j random in 32 .. 63: w = d sc_j (q - 15.5)), K / 8 random bytes
h_q5:   stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        sub     w22, w3, #0x800
1:      lsr     x23, x21, #4
2:      bl      h_rnd
        str     x0, [x19], #8
        subs    x23, x23, #1
        b.ne    2b
        lsr     x23, x21, #8
3:      bl      h_rnd
        and     w9, w0, #0x3ff
        orr     w9, w9, w22
        fmov    s0, w9
        str     h0, [x19]
        fcvt    s0, h0
        fmov    s1, #15.5
        fmul    s0, s0, s1
        fcvt    h0, s0
        str     h0, [x19, #2]
        lsr     x24, x0, #10
        mov     x10, #0
        mov     w11, #0
4:      and     w12, w24, #15                   // sc_j & 15 | (m_j & 15) << 4
        orr     w12, w12, w12, lsl #4
        add     x13, x19, x10
        strb    w12, [x13, #4]
        ubfx    w12, w24, #4, #1                // sc_j >> 4: 2 or 3
        orr     w12, w12, #2
        lsl     w13, w10, #1
        lsl     w12, w12, w13
        orr     w11, w11, w12
        lsr     x24, x24, #5
        add     x10, x10, #1
        cmp     x10, #8
        b.lo    4b
        orr     w11, w11, w11, lsl #16
        str     w11, [x19, #12]
        add     x19, x19, #16
        subs    x23, x23, #1
        b.ne    3b
        lsr     x23, x21, #6
5:      bl      h_rnd
        str     x0, [x19], #8
        subs    x23, x23, #1
        b.ne    5b
        subs    x20, x20, #1
        b.ne    1b
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void h_copy(void *dst x0, const void *src x1, uint64 bytes x2), bytes a
// multiple of 16; h_zero(void *p x0, uint64 bytes x1). x9.
h_copy: cbz     x2, 2f
1:      ldr     q0, [x1], #16
        str     q0, [x0], #16
        subs    x2, x2, #16
        b.ne    1b
2:      ret
h_zero: movi    v0.16b, #0
1:      str     q0, [x0], #16
        subs    x1, x1, #16
        b.ne    1b
        ret

// uint64 h_same(const void *a x0, const void *b x1, uint64 bytes x2) -> x0:
// the 4-byte words that differ
h_same: mov     x9, #0
1:      ldr     w10, [x0], #4
        ldr     w11, [x1], #4
        cmp     w10, w11
        cinc    x9, x9, ne
        subs    x2, x2, #4
        b.ne    1b
        mov     x0, x9
        ret

// void h_err(const float *a x0, const float *ref x1, uint64 n x2, acc x3):
// added to the sums at acc: max |a - ref|, sum (a - ref)^2, sum ref^2 (d),
// the values of a that are not finite, the values
h_err:  ldp     d4, d5, [x3]
        ldr     d6, [x3, #16]
        ldp     x12, x13, [x3, #24]
        add     x13, x13, x2
1:      ldr     s0, [x0], #4
        ldr     s1, [x1], #4
        fmov    w10, s0
        and     w10, w10, #0x7fffffff
        mov     w11, #0x7f800000
        cmp     w10, w11
        cinc    x12, x12, hs
        fcvt    d0, s0
        fcvt    d1, s1
        fsub    d2, d0, d1
        fabs    d3, d2
        fmaxnm  d4, d4, d3
        fmadd   d5, d2, d2, d5
        fmadd   d6, d1, d1, d6
        subs    x2, x2, #1
        b.ne    1b
        stp     d4, d5, [x3]
        str     d6, [x3, #16]
        stp     x12, x13, [x3, #24]
        ret

// void h_report(const char *what x0, uint64 ppm x1, acc x2): the line of the
// sums at acc: the values' rms, the largest difference and the differences'
// rms, in 1e-6; the last over the first in ppm. More than `ppm`, a value that
// is not finite or no value at all: h_fail.
h_report:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x20, x1
        mov     x19, x2
        mov     x1, x0
        mov     x0, #1
        bl      write_cstr
        ldr     x21, [x19, #32]                 // values
        ucvtf   d7, x21
        ldr     d0, [x19, #16]
        fdiv    d0, d0, d7
        fsqrt   d0, d0
        ldr     d1, =0x412e848000000000         // 1e6
        fmul    d0, d0, d1
        fcvtau  x1, d0
        mov     x0, #1
        bl      write_u64
        SAY     s_max
        ldr     d0, [x19]
        ldr     d1, =0x412e848000000000
        fmul    d0, d0, d1
        fcvtau  x1, d0
        mov     x0, #1
        bl      write_u64
        SAY     s_rms
        ucvtf   d7, x21
        ldr     d0, [x19, #8]
        fdiv    d0, d0, d7
        fsqrt   d0, d0
        ldr     d1, =0x412e848000000000
        fmul    d0, d0, d1
        fcvtau  x1, d0
        mov     x0, #1
        bl      write_u64
        SAY     s_rel
        ldp     d0, d2, [x19, #8]
        fdiv    d0, d0, d2
        fsqrt   d0, d0
        ldr     d1, =0x412e848000000000
        fmul    d0, d0, d1
        fcvtau  x9, d0
        str     x9, [sp, #40]
        NUM     x9
        SAY     s_ppm
        SAY     s_of
        NUM     x21
        SAY     s_vals
        ldr     x9, [sp, #40]
        ldr     x1, [x19, #24]
        cmp     x9, x20
        ccmp    x1, #0, #0, ls
        ccmp    x21, #0, #4, eq
        b.ne    1f
        ADR_L   x9, h_fail
        mov     x10, #1
        str     x10, [x9]
        SAY     s_bad
1:      SAY     s_nl
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void h_check(const char *what x0, uint64 differing x1): a line; x1 != 0:
// h_fail
h_check:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x1
        mov     x1, x0
        mov     x0, #1
        bl      write_cstr
        NUM     x19
        cbz     x19, 1f
        ADR_L   x9, h_fail
        mov     x10, #1
        str     x10, [x9]
        SAY     s_bad
1:      SAY     s_nl
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// --- the software NPU -------------------------------------------------------

// int npu_mm_run(uint64 layer x0) -> 0: in the place of npu.s's: the matmul
// of npu_mm_ins in slot 0 (npu_st_s: its entry, rows, tiles, Mt), computed
// from the slot's input planes and the layer's fp16 block into its output
// planes; then npu_up as npu_mm_end leaves it.
//   input   value (row t, channel c): tile t / Mt at Mt K 2 bytes a tile; in
//           it plane c / 8 (Mt 16 bytes a plane), row t % Mt (16 bytes)
//   weights part j at j N K' 2; in it group n / 16 at 16 K_j 2 bytes a group,
//           block c / 32 (1024 bytes), row n % 16 (64 bytes)
//   output  as the input with N for K; three copies tiles N Mt 2 bytes apart
//           where the cores share the parts of K (NK_KC = 3)
// A core's first part writes fp16(sum), each later one fp16(output + sum).
npu_mm_run:
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x9, npu_wbufs
        mov     x10, #NB_SZ
        madd    x9, x0, x10, x9
        ldr     x28, [x9, #NB_PTR]              // the layer's block
        ADR_L   x9, npu_st_s
        ldr     x19, [x9]                       // the entry
        ldr     x20, [x9, #8]                   // rows
        ldp     x21, x22, [x9, #16]             // tiles, Mt
        ldr     x9, [x19, #NK_KOFF]
        add     x28, x28, x9
        ADR_L   x9, npu_bufs
        ldr     x26, [x9, #(NB_IN + NB_PTR)]
        ldr     x27, [x9, #(NB_OUT + NB_PTR)]
        ADR_L   x9, h_jobs                      // (the jobs, their products)
        ldp     x10, x11, [x9]
        add     x10, x10, #1
        ldp     x12, x13, [x19, #NK_K]
        mul     x12, x12, x13
        madd    x11, x12, x20, x11
        stp     x10, x11, [x9]
        mov     x23, #0                         // row t
.Lnm_row:
        cmp     x23, x20
        b.hs    .Lnm_done
        udiv    x24, x23, x22                   // tile
        msub    x25, x24, x22, x23              // row in it
        mov     x0, #0                          // core (copy)
.Lnm_core:
        ldr     x9, [x19, #NK_KC]
        cmp     x0, x9
        b.hs    .Lnm_rnext
        ldr     x10, [x19, #NK_SPLIT]
        udiv    x10, x10, x9                    // a core's parts
        mul     x1, x10, x0                     // its first one
        cmp     x9, #1
        csel    x1, xzr, x1, eq
        add     x2, x1, x10                     // the one after its last
        str     x1, [sp, #96]
        mov     x3, #0                          // n
.Lnm_n: ldr     x9, [x19, #NK_N]
        cmp     x3, x9
        b.hs    .Lnm_cnext
        mul     x4, x24, x9                     // its place in the outputs:
        ldr     x10, [x19, #NK_KC]              // (copy tiles N + tile N) Mt 2
        cmp     x10, #1                         //   + (n / 8) Mt 16 + row 16
        b.eq    1f                              //   + (n % 8) 2
        mul     x10, x21, x9
        madd    x4, x10, x0, x4
1:      mul     x4, x4, x22
        add     x4, x27, x4, lsl #1
        lsr     x10, x3, #3
        mul     x10, x10, x22
        add     x4, x4, x10, lsl #4
        add     x4, x4, x25, lsl #4
        and     x10, x3, #7
        add     x4, x4, x10, lsl #1
        ldr     x5, [sp, #96]                   // part j
.Lnm_part:
        cmp     x5, x2
        b.hs    .Lnm_nnext
        ldr     x6, [x19, #NK_KP]               // K', K_j
        ldr     x7, [x19, #NK_SPLIT]
        sub     x7, x7, #1
        cmp     x5, x7
        mov     x7, x6
        b.lo    2f
        ldr     x7, [x19, #NK_KL]
2:      ldr     x9, [x19, #NK_N]                // its weights: part, group, row
        mul     x10, x5, x9
        mul     x10, x10, x6
        add     x10, x28, x10, lsl #1
        lsr     x11, x3, #4
        mul     x11, x11, x7
        add     x10, x10, x11, lsl #5
        and     x11, x3, #15
        add     x10, x10, x11, lsl #6           // block 0 (the next 1024 on)
        ldr     x9, [x19, #NK_K]                // its input: tile, plane of its
        mul     x11, x24, x9                    // first channel, row
        madd    x11, x5, x6, x11
        mul     x11, x11, x22
        add     x11, x26, x11, lsl #1
        add     x11, x11, x25, lsl #4
        lsl     x12, x22, #4                    // a plane's bytes
        movi    v16.4s, #0
        movi    v17.4s, #0
        lsr     x13, x7, #5                     // blocks
3:      mov     x14, #0
4:      ldr     q0, [x10, x14, lsl #4]          // 8 weights, 8 inputs
        ldr     q1, [x11]
        add     x11, x11, x12
        fcvtl   v2.4s, v0.4h
        fcvtl2  v3.4s, v0.8h
        fcvtl   v4.4s, v1.4h
        fcvtl2  v5.4s, v1.8h
        fmla    v16.4s, v2.4s, v4.4s
        fmla    v17.4s, v3.4s, v5.4s
        add     x14, x14, #1
        cmp     x14, #4
        b.lo    4b
        add     x10, x10, #1024
        subs    x13, x13, #1
        b.ne    3b
        fadd    v16.4s, v16.4s, v17.4s
        faddp   v16.4s, v16.4s, v16.4s
        faddp   s16, v16.2s
        ldr     x9, [sp, #96]
        cmp     x5, x9
        b.eq    5f
        ldr     h0, [x4]                        // a later part: plus the fp16
        fcvt    s0, h0                          // output so far
        fadd    s16, s16, s0
5:      fcvt    h16, s16
        str     h16, [x4]
        add     x5, x5, #1
        b       .Lnm_part
.Lnm_nnext:
        add     x3, x3, #1
        b       .Lnm_n
.Lnm_cnext:
        add     x0, x0, #1
        b       .Lnm_core
.Lnm_rnext:
        add     x23, x23, #1
        b       .Lnm_row
.Lnm_done:
        ADR_L   x9, h_vinf
        ldr     x10, [x9]
        cbz     x10, .Lnm_clean
        ADR_L   x9, npu_st_s
        ldr     x10, [x9, #56]
        cmp     x10, #NPU_M_MTK
        b.ne    .Lnm_clean
        // Tile 0, first V plane, row 0.
        mov     x10, #(T_KVD * 2)
        mul     x10, x10, x22
        mov     w11, #0x7c00
        strh    w11, [x27, x10]
.Lnm_clean:
        ADR_L   x9, npu_up_s                    // as npu_mm_submit describes them
        stp     x27, x22, [x9]
        ldr     x10, [x19, #NK_N]
        mul     x11, x21, x22
        mul     x11, x11, x10
        lsl     x11, x11, #1
        ldr     x12, [x19, #NK_KC]
        mul     x11, x11, x12
        cmp     x12, #1
        b.eq    6f
        mul     x12, x21, x10
        orr     x11, x11, x12, lsl #30
6:      stp     x10, x11, [x9, #16]
        mov     x0, #0
        bl      npu_use
        SAY     s_jobdone
        ADR_L   x9, h_jobs
        ldr     x1, [x9]
        mov     x0, #1
        bl      write_u64
        SAY     s_nl
        mov     x0, #0
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// --- the test ---------------------------------------------------------------

        .macro  CTXI f, v                       // a field of g_ctx (x19) = v
        ldr     x9, =\v
        str     x9, [x19, #\f]
        .endm
        .macro  CTXB f, bytes                   // = a buffer of the arena
        ldr     x0, =\bytes
        bl      h_alloc
        str     x0, [x19, #\f]
        .endm
        .macro  RNDF off, n, lo, span           // n random F32 at the file's off
        ldr     x0, =\off
        add     x0, x0, x20
        ldr     x1, =\n
        ldr     s0, =\lo
        ldr     s1, =\span
        bl      h_f32
        .endm
        .macro  MTM off, m, k, sbits            // a random matrix of the MTP file
        ldr     x0, =\off                       // (mtp_dwt: Q8_0 or Q5_K) at off
        add     x0, x0, x20                     // and its repacked copy T_DELTA on
        ldr     x1, =\m
        ldr     x2, =\k
        mov     w3, #\sbits
        ADR_L   x9, mtp_dwt
        ldr     w9, [x9]
        cbz     w9, 771f
        bl      h_q5
        b       772f
771:    bl      h_q8
772:
        ldr     x0, =\off
        add     x0, x0, x20
        ldr     x1, =(\off + T_DELTA)
        add     x1, x1, x20
        ldr     x2, =\m
        ldr     x3, =\k
        ADR_L   x4, mtp_dwt
        ldr     w4, [x4]
        bl      repack_rows
        .endm

mtn_test:
        ADR_L   x19, g_ctx
        ldr     x0, =T_ARENA
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    .Lt_die
        mov     x20, x0                         // the "file"'s mapping
        ldr     x9, =O_BUFS
        add     x9, x9, x20
        ADR_L   x10, h_top
        str     x9, [x10]
        str     x20, [x19, #CTX_MMAP_BASE]
        ldr     x9, =T_DELTA
        ADR_L   x10, g_mm_delta
        str     x9, [x10]
        CTXI    CTX_DIM, T_DIM
        CTXI    CTX_N_LAYERS, T_NL
        CTXI    CTX_N_ALL, (T_NL + 1)
        CTXI    CTX_N_HEADS, T_NH
        CTXI    CTX_N_KV_HEADS, T_NKV
        CTXI    CTX_HEAD_DIM, T_HD
        CTXI    CTX_Q_DIM, T_QD
        CTXI    CTX_KV_DIM, T_KVD
        CTXI    CTX_MAX_SEQ, T_SEQ
        CTXI    CTX_LAYER_STRIDE, 128
        CTXI    CTX_IS_HYB, 1
        CTXI    CTX_IS_Q4, 1
        CTXI    CTX_ROT, T_ROT
        CTXI    CTX_HC_LR, T_LR
        CTXI    CTX_Q4F, Q4F_QSA
        ldr     w9, =0x358637bd                 // 1e-6
        str     w9, [x19, #CTX_RMS_EPS]
        ldr     x9, =O_EMB
        add     x9, x9, x20
        str     x9, [x19, #CTX_EMB_PTR]
        mov     x9, #(T_DIM + T_DIM / 16)
        ADR_L   x10, g_emb_rs
        str     x9, [x10]
        ldr     x9, =O_INVF
        add     x9, x9, x20
        str     x9, [x19, #CTX_BUF_INV_FREQ]
        mov     x10, #0                         // inv_freq[i] = 1 / (1 + i)
1:      add     x11, x10, #1
        ucvtf   d0, x11
        fmov    d1, #1.0
        fdiv    d0, d1, d0
        str     d0, [x9, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #T_HD
        b.lo    1b
        CTXB    CTX_LAYERS_PTR, ((T_NL + 1) * 128)
        CTXB    CTX_DESC7, ((T_NL + 1) * 128)
        ldr     x9, [x19, #CTX_LAYERS_PTR]      // the block's descriptors
        add     x9, x9, #(T_NL * 128)
        ldr     x10, =O_PROJ
        str     x10, [x9, #D_PROJ]
        ldr     x10, =O_KN
        str     x10, [x9, #D_KN]
        mov     x10, #1
        str     x10, [x9, #D_KIND]
        ldr     x9, [x19, #CTX_DESC7]
        add     x9, x9, #(T_NL * 128)
        ldr     x10, =O_ANORM
        str     x10, [x9, #D7_ANORM]
        ldr     x10, =O_ADI
        str     x10, [x9, #D7_ADI]
        ldr     x10, =O_AUP
        str     x10, [x9, #D7_AUP]
        ldr     x10, =O_IK
        str     x10, [x9, #D7_IK]
        ldr     x10, =O_IKN
        str     x10, [x9, #D7_IKN]
        ADR_L   x9, mtp_st
        ldr     x10, =O_HNORM
        add     x10, x10, x20
        str     x10, [x9, #MS_HNORM]
        ldr     x10, =O_ENORM
        add     x10, x10, x20
        str     x10, [x9, #MS_ENORM]
        ldr     x10, =O_EH
        str     x10, [x9, #MS_EH]
        ldr     x10, =-T_DELTA
        str     x10, [x9, #MS_FILE]
        ldr     x10, [sp]                       // argv[2]: Q5_K rows, not Q8_0
        cmp     x10, #3
        cset    w10, hs
        lsl     w10, w10, #2
        ADR_L   x9, mtp_dwt
        str     w10, [x9]
        ADR_L   x9, g_q4k_on                    // (the inputs' sums for them)
        str     w10, [x9]
        mov     x10, #1
        ADR_L   x9, mtp_on
        str     x10, [x9]
        ADR_L   x9, mtn_want
        str     x10, [x9]

        CTXB    CTX_BUF_X, (T_DIM * 4)          // what mtp_kv_batch, q4_pf_mix,
        CTXB    CTX_BUF_XB, (T_DIM * 4)         // q35_mixn and qsa.s write to
        CTXB    CTX_BUF_HN, (HC * T_DIM * 4)
        CTXB    CTX_BUF_COS, (T_HD * 4)
        CTXB    CTX_BUF_SIN, (T_HD * 4)
        CTXB    CTX_BUF_MH, (T_N * HC * T_DIM * 4)
        CTXB    CTX_BUF_BHN, (NPU_BATCH * HC * T_DIM * 4)
        CTXB    CTX_BUF_BHG, (NPU_BATCH * HC * T_DIM * 4)
        CTXB    CTX_BUF_BHR, (NPU_BATCH * 1024 * 4)
        CTXB    CTX_BUF_BXB, (NPU_BATCH * T_DIM * 4)
        CTXB    CTX_BUF_BX, (NPU_BATCH * T_DIM * 4)
        CTXB    CTX_BUF_BINJ, (NPU_BATCH * HC * 4)
        CTXB    CTX_BUF_K_CACHE, (T_NKV * T_SEQ * T_HD * 4)
        CTXB    CTX_BUF_V_CACHE, (T_NKV * T_SEQ * T_HD * 4)
        ldr     x0, =(T_BLK * QSA_D * 4)
        bl      h_alloc
        ADR_L   x9, qsa_pk
        str     x0, [x9, #(T_NL * 8)]
        ldr     x0, =((T_NL + 1) * QSA_R * QSA_D * 4)
        bl      h_alloc
        ADR_L   x9, qsa_ring
        str     x0, [x9]
        ldr     x0, =(NPU_BATCH * QSA_D * 4)
        bl      h_alloc
        ADR_L   x9, qsa_kb
        str     x0, [x9]

        SAY     s_fill
        ADR_L   x9, mtp_dwt
        ldr     w9, [x9]
        cbz     w9, 1f
        SAY     s_q5
1:
        MTM     O_EH, T_DIM, (2 * T_DIM), 0x1800
        MTM     O_ADI, (T_LR + HC), (HC * T_DIM), 0x1000
        MTM     O_AUP, (HC * T_DIM), T_LR, 0x1000
        MTM     O_PROJ, (2 * (T_QD + T_KVD)), T_DIM, 0x1800
        ldr     x0, =O_EMB                      // the embedding: the file's rows
        add     x0, x0, x20
        mov     x1, #T_VOC
        mov     x2, #T_DIM
        mov     w3, #0x2000
        bl      h_q8
        RNDF    O_ANORM, (HC * T_DIM), 0x3f400000, 0x3f000000 // 0.75 + 0.5 u
        RNDF    O_KN, T_HD, 0x3f400000, 0x3f000000
        RNDF    O_HNORM, (HC * T_DIM), 0x3f400000, 0x3f000000
        RNDF    O_ENORM, T_DIM, 0x3f400000, 0x3f000000
        RNDF    O_IKN, QSA_D, 0x3f400000, 0x3f000000
        RNDF    O_IK, (QSA_D * T_DIM), 0xbd4ccccd, 0x3dcccccd // -0.05 + 0.1 u
        ldr     x0, [x19, #CTX_BUF_MH]          // the trunk's streams: -1 + 2 u
        ldr     x1, =(T_N * HC * T_DIM)
        ldr     s0, =0xbf800000
        ldr     s1, =0x40000000
        bl      h_f32
        ADR_L   x21, h_toks                     // the prompt
        mov     x22, #0
1:      bl      h_rnd
        and     w0, w0, #(T_VOC - 1)
        str     w0, [x21, x22, lsl #2]
        add     x22, x22, #1
        cmp     x22, #(T_N + 1)
        b.lo    1b
        ADR_L   x0, h_toks2                     // the same in another list, as a
        mov     x1, x21                         // state's
        mov     x2, #((T_N + 8) * 4 / 16 * 16)
        bl      h_copy
        ADR_L   x9, qsa_ring                    // the ring as the entries before
        ldr     x0, [x9]                        // left it: any values
        add     x0, x0, #(T_NL * QSA_R * QSA_D * 4)
        mov     x1, #(QSA_R * QSA_D)
        ldr     s0, =0xbf800000
        ldr     s1, =0x40000000
        bl      h_f32
        ADR_L   x9, qsa_ring
        ldr     x1, [x9]
        add     x1, x1, #(T_NL * QSA_R * QSA_D * 4)
        ADR_L   x0, h_ring0
        mov     x2, #(QSA_R * QSA_D * 4)
        bl      h_copy

        ldr     x0, [sp, #16]                   // threads: argv[1], else 4
        mov     x22, #4
        cbz     x0, 2f
        ldrb    w22, [x0]
        sub     x22, x22, #'0'
2:      mov     x0, x22
        bl      tp_init
        SAY     s_thr
        ADR_L   x9, tp_n_threads
        ldr     x1, [x9]
        mov     x0, #1
        bl      write_u64
        SAY     s_nl

        // the NPU's side: the matmuls, the block, its conversion; the slot's
        // buffers
        ADR_L   x0, npu_kinds
        mov     x1, #128
        bl      npu_mtp_kinds
        ADR_L   x9, npu_mtp
        ldr     x22, [x9]
        cbz     x22, .Lt_die
        ADR_L   x9, npu_kinds
        ADR_L   x10, npu_kinds_r
        mov     x11, #(NPU_NK * NK_SZ)
3:      ldr     q0, [x9], #16
        str     q0, [x10], #16
        subs    x11, x11, #16
        b.ne    3b
        SAY     s_blk
        NUM     x22
        SAY     s_kinds
        mov     x23, #NPU_M_MTE
4:      ADR_L   x9, npu_kinds
        mov     x10, #NK_SZ
        madd    x24, x23, x10, x9
        SAY     s_k1
        ldr     x1, [x24, #NK_K]
        mov     x0, #1
        bl      write_u64
        SAY     s_k2
        ldr     x1, [x24, #NK_N]
        mov     x0, #1
        bl      write_u64
        SAY     s_k3
        ldr     x1, [x24, #NK_SPLIT]
        mov     x0, #1
        bl      write_u64
        SAY     s_k4
        ldr     x1, [x24, #NK_KP]
        mov     x0, #1
        bl      write_u64
        SAY     s_k5
        ldr     x1, [x24, #NK_KL]
        mov     x0, #1
        bl      write_u64
        SAY     s_k6
        ldr     x1, [x24, #NK_KC]
        mov     x0, #1
        bl      write_u64
        SAY     s_k7
        ldr     x1, [x24, #NK_MT]
        mov     x0, #1
        bl      write_u64
        SAY     s_nl
        add     x23, x23, #1
        cmp     x23, #NPU_M_MTK
        b.ls    4b
        mov     x0, x22
        bl      h_alloc
        ADR_L   x9, npu_wbufs + (NPU_L_MTP * NB_SZ)
        str     x0, [x9, #NB_PTR]
        ldr     x0, =0x1000000
        bl      h_alloc
        ADR_L   x9, npu_bufs
        str     x0, [x9, #(NB_IN + NB_PTR)]
        ldr     x0, =0x1000000
        bl      h_alloc
        ADR_L   x9, npu_bufs
        str     x0, [x9, #(NB_OUT + NB_PTR)]
        bl      npu_mtp_conv

        // A: as now
        SAY     s_a
        ADR_L   x0, h_toks
        mov     x1, #T_A
        mov     x2, #T_B
        bl      mtp_prefill
        ldr     x1, [x19, #CTX_BUF_K_CACHE]
        ADR_L   x0, h_rk
        ldr     x2, =(T_NKV * T_SEQ * T_HD * 4)
        bl      h_copy
        ldr     x1, [x19, #CTX_BUF_V_CACHE]
        ADR_L   x0, h_rv
        ldr     x2, =(T_NKV * T_SEQ * T_HD * 4)
        bl      h_copy
        ADR_L   x9, qsa_pk
        ldr     x1, [x9, #(T_NL * 8)]
        ADR_L   x0, h_rq
        ldr     x2, =(T_BLK * QSA_D * 4)
        bl      h_copy
        ADR_L   x9, qsa_ring
        ldr     x1, [x9]
        add     x1, x1, #(T_NL * QSA_R * QSA_D * 4)
        ADR_L   x0, h_rr
        mov     x2, #(QSA_R * QSA_D * 4)
        bl      h_copy

        // the state before, again
        ldr     x0, [x19, #CTX_BUF_K_CACHE]
        ldr     x1, =(T_NKV * T_SEQ * T_HD * 4)
        bl      h_zero
        ldr     x0, [x19, #CTX_BUF_V_CACHE]
        ldr     x1, =(T_NKV * T_SEQ * T_HD * 4)
        bl      h_zero
        ADR_L   x9, qsa_pk
        ldr     x0, [x9, #(T_NL * 8)]
        ldr     x1, =(T_BLK * QSA_D * 4)
        bl      h_zero
        ADR_L   x9, qsa_ring
        ldr     x0, [x9]
        add     x0, x0, #(T_NL * QSA_R * QSA_D * 4)
        ADR_L   x1, h_ring0
        mov     x2, #(QSA_R * QSA_D * 4)
        bl      h_copy

        // B: two passes that end early, then mtp_prefill
        SAY     s_b
        bl      mtn_reset
        mov     x9, #1
        ADR_L   x10, fb_npu
        str     x9, [x10]
        ADR_L   x9, h_toks
        ADR_L   x0, h_frame
        str     x9, [x0, #QF_TOKS]
        mov     x21, x20                        // (x20: the prompt's end)
        mov     x20, #T_N
        mov     x25, #10
        mov     x26, #52
        bl      mtn_pass
        cbnz    x0, .Lt_die
        ADR_L   x0, h_frame
        mov     x25, #76
        mov     x26, #38
        bl      mtn_pass
        cbnz    x0, .Lt_die
        mov     x20, x21
        ADR_L   x10, fb_npu
        str     xzr, [x10]
        ADR_L   x9, mtn_rg
        ldr     x22, [x9]
        SAY     s_rg
        NUM     x22
        mov     x23, #0
5:      cmp     x23, x22
        b.hs    6f
        SAY     s_rg1
        ADR_L   x9, mtn_rg + 8
        add     x9, x9, x23, lsl #4
        ldr     x1, [x9]
        mov     x0, #1
        bl      write_u64
        SAY     s_rg2
        ADR_L   x9, mtn_rg + 8
        add     x9, x9, x23, lsl #4
        ldr     x1, [x9, #8]
        sub     x1, x1, #1
        mov     x0, #1
        bl      write_u64
        add     x23, x23, #1
        b       5b
6:      SAY     s_nl
        ADR_L   x9, h_jobs
        ldp     x22, x23, [x9]
        SAY     s_jobs
        NUM     x22
        SAY     s_jobs2
        lsr     x23, x23, #20
        NUM     x23
        SAY     s_nl
        cmp     x22, #10                        // five jobs a pass
        b.eq    7f
        ADR_L   x9, h_fail
        mov     x10, #1
        str     x10, [x9]
7:      ADR_L   x9, mtn_rg
        ldr     x9, [x9]
        cmp     x9, #2
        b.eq    8f
        ADR_L   x9, h_fail
        mov     x10, #1
        str     x10, [x9]
8:      ADR_L   x9, mtn_rg
        ldp     x10, x11, [x9, #8]
        ldp     x12, x13, [x9, #24]
        // Check all four bounds independently.
        cmp     x10, #12
        cset    x1, ne
        cmp     x11, #60
        cinc    x1, x1, ne
        cmp     x12, #76
        cinc    x1, x1, ne
        cmp     x13, #112
        cinc    x1, x1, ne
        ADR_L   x0, s_bounds
        bl      h_check
        ADR_L   x9, mtn_cnt
        ldr     x1, [x9]
        sub     x1, x1, #84
        ADR_L   x0, s_count
        bl      h_check
        ADR_L   x9, qsa_ring                    // the ring after the passes
        ldr     x0, [x9]
        add     x0, x0, #(T_NL * QSA_R * QSA_D * 4)
        ADR_L   x1, h_ring0
        mov     x2, #(QSA_R * QSA_D * 4)
        bl      h_same
        mov     x1, x0
        ADR_L   x0, s_c1
        bl      h_check
        mov     x0, #T_A                        // the notes hold for another list
        mov     x1, #T_B                        // of the same IDs
        ADR_L   x2, h_toks2
        bl      mtn_look
        sub     x1, x0, #((T_B - QSA_R) / QSA_B * QSA_B)
        ADR_L   x0, s_cl1
        bl      h_check
        ADR_L   x2, h_toks2                     // and not with another ID in the
        ldr     w22, [x2, #(4 * 112)]            // second pass
        eor     w9, w22, #1
        str     w9, [x2, #(4 * 112)]
        mov     x0, #T_A
        mov     x1, #T_B
        bl      mtn_look
        sub     x1, x0, #T_A
        ADR_L   x9, h_toks2
        str     w22, [x9, #(4 * 112)]
        ADR_L   x9, mtn_rg                      // (it has dropped them)
        ldr     x10, [x9]
        add     x1, x1, x10
        mov     x10, #2
        str     x10, [x9]
        ADR_L   x0, s_cl2
        bl      h_check
        ADR_L   x9, h_cpu_rows
        str     xzr, [x9]
        ADR_L   x0, h_toks2
        mov     x1, #T_A
        mov     x2, #T_B
        bl      mtp_prefill
        ADR_L   x9, h_cpu_rows
        ldr     x1, [x9]
        sub     x1, x1, #32
        ADR_L   x0, s_batch
        bl      h_check
        ADR_L   x9, mtn_rg                      // (its notes are gone)
        ldr     x1, [x9]
        ADR_L   x0, s_c0
        bl      h_check

        // the rows: position p is row p of each kv head
        mov     x22, #T_A
.Lt_pos:
        cmp     x22, #T_B
        b.hs    .Lt_keys
        mov     x23, x22
        mov     x24, #0                         // kv head
9:      mov     x9, #(T_SEQ * T_HD * 4)
        mul     x9, x9, x24
        mov     x10, #(T_HD * 4)
        madd    x25, x23, x10, x9               // the row's offset
        bl      .Lt_made                        // x0 = 1: a pass made it
        cbz     x0, 10f
        ldr     x0, [x19, #CTX_BUF_K_CACHE]
        add     x0, x0, x25
        ADR_L   x1, h_rk
        add     x1, x1, x25
        mov     x2, #T_HD
        ADR_L   x3, h_stk
        bl      h_err
        ldr     x0, [x19, #CTX_BUF_V_CACHE]
        add     x0, x0, x25
        ADR_L   x1, h_rv
        add     x1, x1, x25
        mov     x2, #T_HD
        ADR_L   x3, h_stv
        bl      h_err
        b       11f
10:     ldr     x0, [x19, #CTX_BUF_K_CACHE]     // mtp_prefill's in both: the bits
        add     x0, x0, x25
        ADR_L   x1, h_rk
        add     x1, x1, x25
        mov     x2, #(T_HD * 4)
        bl      h_same
        ADR_L   x9, h_cnt
        ldr     x10, [x9, #8]
        add     x10, x10, x0
        str     x10, [x9, #8]
        ldr     x0, [x19, #CTX_BUF_V_CACHE]
        add     x0, x0, x25
        ADR_L   x1, h_rv
        add     x1, x1, x25
        mov     x2, #(T_HD * 4)
        bl      h_same
        ADR_L   x9, h_cnt
        ldr     x10, [x9, #8]
        add     x10, x10, x0
        str     x10, [x9, #8]
        ldr     x10, [x9, #16]
        add     x10, x10, #1
        str     x10, [x9, #16]
11:     add     x24, x24, #1
        cmp     x24, #T_NKV
        b.lo    9b
        add     x22, x22, #1
        b       .Lt_pos
.Lt_keys:
        // 8 + 16 + 8 positions outside the retained ranges, per KV head.
        ADR_L   x9, h_cnt
        ldr     x1, [x9, #16]
        sub     x1, x1, #(32 * T_NKV)
        ADR_L   x0, s_cpu
        bl      h_check
        // Neither retained range may have been silently rebuilt on the CPU.
        .irp    place, 12, 76
        ldr     x0, [x19, #CTX_BUF_V_CACHE]
        ldr     x9, =(\place * T_HD * 4)
        add     x0, x0, x9
        ADR_L   x1, h_rv
        add     x1, x1, x9
        mov     x2, #(T_HD * 4)
        bl      h_same
        cmp     x0, #0
        cset    x1, eq
        ADR_L   x0, s_changed
        bl      h_check
        .endr
        ADR_L   x0, s_k
        mov     x1, #T_PPM
        ADR_L   x2, h_stk
        bl      h_report
        ADR_L   x0, s_v
        mov     x1, #T_PPM
        ADR_L   x2, h_stv
        bl      h_report
        ADR_L   x9, h_cnt
        ldr     x1, [x9, #8]
        ADR_L   x0, s_c2
        bl      h_check
        SAY     s_c2n
        ADR_L   x9, h_cnt
        ldr     x1, [x9, #16]
        mov     x0, #1
        bl      write_u64
        SAY     s_c2m
        // the blocks' keys: block b is the places 4 b .. 4 b + 3 of the text
        mov     x22, #(T_A / 4)
        mov     x27, #0                         // words that differ in the others
12:     lsl     x23, x22, #2                    // its first place
        add     x9, x23, #QSA_B
        cmp     x9, #T_B
        b.hi    13f
        bl      .Lt_made
        lsl     x25, x22, #9
        ADR_L   x9, qsa_pk
        ldr     x9, [x9, #(T_NL * 8)]
        add     x9, x9, x25
        ADR_L   x1, h_rq
        add     x1, x1, x25
        cbz     x0, 14f
        mov     x0, x9
        mov     x2, #QSA_D
        ADR_L   x3, h_stq
        bl      h_err
        b       15f
14:     mov     x0, x9
        mov     x2, #(QSA_D * 4)
        bl      h_same
        add     x27, x27, x0
15:     add     x22, x22, #1
        b       12b
13:     ADR_L   x0, s_q
        mov     x1, #T_PPM
        ADR_L   x2, h_stq
        bl      h_report
        mov     x1, x27
        ADR_L   x0, s_c3
        bl      h_check
        ADR_L   x9, qsa_ring                    // the ring at the end
        ldr     x0, [x9]
        add     x0, x0, #(T_NL * QSA_R * QSA_D * 4)
        ADR_L   x1, h_rr
        mov     x2, #(QSA_R * QSA_D * 4)
        bl      h_same
        mov     x1, x0
        ADR_L   x0, s_c4
        bl      h_check
        // rows that nobody was to write: those before T_A and from T_B on
        ldr     x0, [x19, #CTX_BUF_K_CACHE]
        ldr     x9, =(T_B * T_HD * 4)
        add     x0, x0, x9
        ADR_L   x1, h_rk
        ldr     x9, =(T_B * T_HD * 4)
        add     x1, x1, x9
        ldr     x2, =((T_SEQ - T_B) * T_HD * 4)
        bl      h_same
        mov     x22, x0
        ldr     x0, [x19, #CTX_BUF_K_CACHE]
        ADR_L   x1, h_rk
        mov     x2, #(T_A * T_HD * 4)
        bl      h_same
        add     x1, x22, x0
        ADR_L   x0, s_c5
        bl      h_check
        // C: when a pass must not make them: nothing noted, no job
        SAY     s_c
        bl      mtn_reset
        ADR_L   x9, h_jobs
        ldr     x27, [x9]
        mov     x21, x20
        mov     x20, #T_N
        mov     x25, #72
        mov     x26, #42
        ADR_L   x0, h_frame                     // a pass on the threads
        bl      mtn_pass
        bl      .Lt_none
        mov     x9, #1
        ADR_L   x10, fb_npu
        str     x9, [x10]
        ADR_L   x10, mtn_want                   // no drafts asked for
        str     xzr, [x10]
        ADR_L   x0, h_frame
        bl      mtn_pass
        bl      .Lt_none
        ADR_L   x10, mtn_want
        mov     x9, #1
        str     x9, [x10]
        ADR_L   x10, npu_mtp                    // no block of weights
        ldr     x28, [x10]
        str     xzr, [x10]
        ADR_L   x0, h_frame
        bl      mtn_pass
        bl      .Lt_none
        ADR_L   x10, npu_mtp
        str     x28, [x10]
        mov     x26, #45                        // the last pass: no next token
        ADR_L   x0, h_frame
        bl      mtn_pass
        bl      .Lt_none
        mov     x26, #42
        mov     x25, #74                        // fewer than NPU_MIN_B in whole
        mov     x26, #17                        // blocks: 74 .. 90 has 76 .. 87
        ADR_L   x0, h_frame
        bl      mtn_pass
        bl      .Lt_none
        ldr     x9, [x19, #CTX_BUF_MH]          // a stream that is not finite at
        ldr     x10, =(77 * HC * T_DIM * 4 + 400) // position 77: the pass runs
        ldr     w24, [x9, x10]
        mov     w11, #0x7f800000                // its jobs and is not noted
        str     w11, [x9, x10]
        mov     x25, #72
        mov     x26, #16
        ADR_L   x0, h_frame
        bl      mtn_pass
        mov     x28, x0
        mov     x20, x21
        ADR_L   x9, h_jobs
        ldr     x9, [x9]
        sub     x9, x9, x27
        cmp     x9, #5
        cset    x1, ne
        ADR_L   x9, mtn_rg
        ldr     x9, [x9]
        cmp     x9, #0
        cinc    x1, x1, ne
        cmp     x28, #0
        cinc    x1, x1, ne
        ADR_L   x0, s_c7
        bl      h_check
        ldr     x9, [x19, #CTX_BUF_MH]
        ldr     x10, =(77 * HC * T_DIM * 4 + 400)
        str     w24, [x9, x10]
        mov     x20, #T_N
        // Same slot and range. Repair, poison only V, repair again.
        .irp    bad, 0, 1, 0
        bl      mtn_reset
        ADR_L   x9, h_vinf
        mov     x10, #\bad
        str     x10, [x9]
        ADR_L   x0, h_frame
        bl      mtn_pass
        cbnz    x0, .Lt_die
        ADR_L   x9, mtn_rg
        ldr     x1, [x9]
        .if     \bad
        ADR_L   x0, s_vinf
        .else
        sub     x1, x1, #1
        ADR_L   x0, s_repair
        .endif
        bl      h_check
        .endr
        mov     x20, x21
        ADR_L   x9, h_none
        ldr     x1, [x9]
        ADR_L   x0, s_c6
        bl      h_check
        ADR_L   x9, h_fail
        ldr     x22, [x9]
        cbnz    x22, 16f
        SAY     s_ok
        b       17f
16:     SAY     s_failed
17:     mov     x0, x22
        b       sys_exit_group
.Lt_die:
        SAY     s_die
        mov     x0, #2
        b       sys_exit_group

// after an mtn_pass that was to do nothing (x0: its result; x27: the jobs
// before): h_none counts those that did not: an error, a job, a pass noted
.Lt_none:
        ADR_L   x9, h_jobs
        ldr     x9, [x9]
        cmp     x9, x27
        cset    x10, ne
        ADR_L   x9, mtn_rg
        ldr     x9, [x9]
        orr     x10, x10, x9
        orr     x10, x10, x0
        cmp     x10, #0
        ADR_L   x9, h_none
        ldr     x10, [x9]
        cinc    x10, x10, ne
        str     x10, [x9]
        ret

// x23 = a place in the block's text -> x0 = 1 when a pass made its entry:
// 12 .. 59 and 76 .. 107 (108 .. 111 were made again by mtp_prefill). x9.
.Lt_made:
        mov     x0, #0
        cmp     x23, #12
        b.lo    1f
        cmp     x23, #60
        b.lo    2f
        cmp     x23, #76
        b.lo    1f
        cmp     x23, #108
        b.hs    1f
2:      mov     x0, #1
1:      ret

        .section .rodata
s_fill: .asciz  "mtntest: dim 2048, lr 256, 16 heads of 256 over 2 kv heads; random weights and streams\n"
s_q5:   .asciz  "the MTP file's rows in Q5_K\n"
s_thr:  .asciz  "threads of the pool: "
s_blk:  .asciz  "the block of fp16 weights (npu_mtp): bytes "
s_kinds: .asciz "\n"
s_k1:   .asciz  "  matmul: K "
s_k2:   .asciz  ", N "
s_k3:   .asciz  ", parts "
s_k4:   .asciz  " of K' "
s_k5:   .asciz  " (the last "
s_k6:   .asciz  "), copies "
s_k7:   .asciz  ", tokens of a tile "
s_a:    .asciz  "A: mtp_prefill, positions 4 .. 115, no pass noted\n"
s_b:    .asciz  "B: mtn_pass of positions 10 .. 61 and 76 .. 113, then mtp_prefill 4 .. 115\n"
s_rg:   .asciz  "passes noted: "
s_rg1:  .asciz  ", "
s_rg2:  .asciz  " .. "
s_jobs: .asciz  "jobs of the software NPU: "
s_jobs2: .asciz ", products in 2^20: "
s_c0:   .asciz  "passes still noted after mtp_prefill (0 wanted): "
s_cl1:  .asciz  "the notes for the same IDs in another list: off by (0 wanted): "
s_cl2:  .asciz  "the notes with one other ID: kept (0 wanted): "
s_c1:   .asciz  "the ring after the passes, words that differ from before (0 wanted): "
s_k:    .asciz  "K rows a pass made, against A (in 1e-6): rms of the values "
s_v:    .asciz  "V rows a pass made, against A (in 1e-6): rms of the values "
s_q:    .asciz  "block keys of the passes' blocks, against A (in 1e-6): rms "
s_max:  .asciz  ", largest difference: "
s_rms:  .asciz  ", rms of the differences: "
s_rel:  .asciz  ", that over the values' rms: "
s_ppm:  .asciz  " ppm"
s_of:   .asciz  " ("
s_vals: .asciz  " values)"
s_c2m:  .asciz  ")\n"
s_c2:   .asciz  "K and V rows mtp_prefill made in both, words that differ (0 wanted): "
s_c2n:  .asciz  "  (rows of a kv head compared so: "
s_c3:   .asciz  "block keys of the other blocks, words that differ (0 wanted): "
s_c4:   .asciz  "the ring at the end, words that differ from A's (0 wanted): "
s_c5:   .asciz  "K rows outside 4 .. 115, words that differ (0 wanted): "
s_c:    .asciz  "C: passes that must not make entries\n"
s_c6:   .asciz  "a pass on the threads, no drafts asked for, no block, the last pass, 12 positions in whole blocks: passes that made something (0 wanted): "
s_c7:   .asciz  "a stream that is not finite: not five jobs, or noted, or an error (0 wanted): "
s_bad:  .asciz  "   <-- FAILED"
s_nl:   .asciz  "\n"
s_jobdone: .asciz "completed matrix "
s_bounds: .asciz "range errors: "
s_count: .asciz "pass count minus 84: "
s_batch: .asciz "actual CPU positions minus 32: "
s_cpu: .asciz "CPU head rows minus 64: "
s_changed: .asciz "retained V row identical to CPU: "
s_vinf: .asciz "passes noted with Inf only in V: "
s_repair: .asciz "repaired pass count minus one: "
s_ok:   .asciz  "mtntest: all checks passed\n"
s_failed: .asciz "mtntest: FAILED\n"
s_die:  .asciz  "mtntest: could not set up\n"

        .data
        .balign 8
h_seed: .quad   0x9E3779B97F4A7C15

        .bss
        .balign 16
h_top:  .skip   8
h_fail: .skip   8
h_jobs: .skip   16
h_stk:  .skip   40                              // h_err's sums: K's, V's, the keys'
h_stv:  .skip   40
h_stq:  .skip   40
h_cnt:  .skip   24
h_vinf: .skip   8
h_none: .skip   8
h_frame: .skip  QF_SZ
h_toks: .skip   (T_N + 8) * 4
h_toks2: .skip  (T_N + 8) * 4
        .balign 64
h_ring0: .skip  QSA_R * QSA_D * 4
h_rr:   .skip   QSA_R * QSA_D * 4
h_rk:   .skip   T_NKV * T_SEQ * T_HD * 4
h_rv:   .skip   T_NKV * T_SEQ * T_HD * 4
h_rq:   .skip   T_BLK * QSA_D * 4

// Only mtp.o calls this wrapper. Both mtp_kv_batch and mtp_step read one
// embedding per position on the calling thread. Count those actual reads,
// independently of the ranges which the passes say they have made.
        .text
        .balign 4
        .global h_emb_row
h_emb_row:
        ADR_L   x9, h_cpu_rows
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
        b       emb_row

        .bss
        .balign 8
h_cpu_rows: .skip 8
