// ============================================================================
// mtpn.s - the MTP block's entries of a prompt, made in its passes, with the
// block's matmuls on the NPU
//
// mtp_prefill (mtp.s) makes the block's entries of a prompt after its run, on
// the threads alone: 0.3 to 0.6 ms a token, while the NPU and the GPU have
// nothing to do. In the last layer all passes but the last one (and the one
// that ends at a snapshot's position) leave after their K and V rows and the
// indexer's keys (q35.s: pf_layer, pf_pass); their streams are final then,
// and the token after each of their tokens is known. So such a pass makes the
// block's entries of its tokens right there (mtn_pass), in its own flow
// (flow.s), with five matmuls on the NPU (npu.s: npu_mtp_kinds; their fp16
// weights in a block of their own, npu_mtp):
//   E   enorm of the next tokens' embeddings times eh_proj's columns for it,
//       once a token: the same for its four streams;
//   H   hnorm of the streams times eh_proj's other columns, HC rows a token
//       (a token's rows are a group of four of the planes: one 64-byte line
//       of each, npu_scatter4); the threads add E's row to each of them;
//   D,U the block's attention mixer over those sums, as q35_mixn runs a
//       layer's (its norms, silu and gated means on the threads);
//   K   the K and V rows of the block's fused projection alone.
// The threads then do what mtp_kv_batch does after its matmuls: K's norm and
// RoPE, the rows of the block's cache, the indexer's raw keys and from them
// the blocks' keys.
//
// The entries are those of mtp_kv_batch but for the rounding: fp16 inputs,
// weights and outputs in the place of Q8_0 blocks. Only the MTP block reads
// them and every draft is checked by the trunk, so the drafts may be others,
// never the text. Nothing of the trunk is written: not buf_mh (the streams
// are read), not the rows of buf_mbxb (the block's inputs go into rows of
// mtn_buf), not the indexer's ring.
//
// The ring is why a pass makes whole blocks only. A block's key is made from
// its four raw keys in the layer's ring (qsa_pool), and mtp_prefill goes
// through the positions in order; a pass here comes before the positions that
// mtp_prefill has still to make. So it leaves the ring alone (qsa_pf_blk),
// makes the positions from the first block that begins in it to the last one
// that ends in it, and notes them (mtn_rg). mtp_prefill makes what is missing
// between them, each time from a block's begin on or, at its first position,
// with the ring as the entries before left it; and it makes the last QSA_R to
// QSA_R + QSA_B - 1 positions again whatever a pass made of them, so that the
// ring ends as it does now.
//
// Not taken, and then all as before: a request with flag bit 27 (mtn_off), no
// block of weights (no --npu, no --mtp,
// no drafts asked for, no memory: npu_mtp = 0), a pass on
// the threads (fb_npu: the CPU's run after a non-finite output too), fewer
// than NPU_MIN_B positions in whole blocks, another talk's cache than that of
// the passes before (mtn_bind), no room in mtn_rg, no memory for mtn_buf. A pass of
// --mtp-spec, rows of several answers, --head-log and flag bit 26 never come
// here (pf_layer). An output that is not finite (fp16 beyond 65504): the
// pass is not noted, and mtp_prefill makes its entries.
// ============================================================================
        .include "constants.s"

        .equ MN_TOKS,   0                       // a pass here (mtn_s, one a slot of the
        .equ MN_A0,     8                       // NPU's buffers): the prompt's IDs, its
        .equ MN_N,      16                      // first position, the positions; its
        .equ MN_E,      32                      // rows: E's outputs [n][dim], the
        .equ MN_H,      40                      // block's streams [n][HC][dim], its
        .equ MN_X,      48                      // inputs [n][dim]; 1: an output was not
        .equ MN_BAD,    56                      // finite
        .equ MN_SZ,     64
        .equ MTN_RG,    512                     // passes noted at most
        .equ MB_K,      0                       // mtn_bind: the K cache, the blocks'
        .equ MB_QK,     8                       // keys, the prompt's IDs
        .equ MB_TOKS,   16

        .text
        .global mtn_pass, mtn_reset, mtn_look, mtn_gap, mtn_want, mtn_off, mtn_cnt
        .global mtn_e_item, mtn_h_item, mtn_hs_item, mtn_kv_item, mtn_cur, mtn_rg

// void mtn_reset(void): no pass is noted any more: before a prompt's run
// (q35_prefill), after mtp_prefill, with a new request (srv_reuse). Leaf, x9.
mtn_reset:
        ADR_L   x9, mtn_rg
        str     xzr, [x9]
        ret

// uint64 mtn_look(uint64 a x0, uint64 b x1, const uint32 *toks x2) -> x0:
// mtp_prefill before the entries of a .. b - 1: the position from which it
// makes all of them, a: none noted, or not for this text: another K cache,
// other blocks' keys or other IDs than the passes had. Else the begin of the
// block QSA_R positions before b, at least a: the ring's slots are then
// those of the last positions, in order. The IDs may be another list of the
// same ones, a state's (srv_entries): each entry has read the next token's.
// Leaf, x9-x16.
mtn_look:
        ADR_L   x9, mtn_rg
        ldr     x10, [x9], #8
        cbz     x10, 9f
        ADR_L   x11, g_ctx
        ldr     x12, [x11, #CTX_BUF_K_CACHE]
        ldr     x13, [x11, #CTX_N_LAYERS]
        ADR_L   x14, qsa_pk
        ldr     x13, [x14, x13, lsl #3]
        ADR_L   x11, mtn_bind
        ldr     x14, [x11, #MB_K]
        cmp     x14, x12
        ldr     x14, [x11, #MB_QK]
        ccmp    x14, x13, #0, eq
        b.ne    4f
        ldr     x11, [x11, #MB_TOKS]
        cmp     x11, x2
        b.eq    1f
2:      ldp     x13, x14, [x9], #16             // a pass: its first position, the one
        cmp     x14, x1                         // after its last
        b.hi    4f
3:      add     x13, x13, #1
        ldr     w15, [x11, x13, lsl #2]
        ldr     w16, [x2, x13, lsl #2]
        cmp     w15, w16
        b.ne    4f
        cmp     x13, x14
        b.lo    3b
        subs    x10, x10, #1
        b.ne    2b
        b       1f
4:      ADR_L   x9, mtn_rg
        str     xzr, [x9]
        ret
1:      subs    x14, x1, #QSA_R
        b.lo    9f
        and     x14, x14, #~(QSA_B - 1)
        cmp     x14, x0
        csel    x0, x14, x0, hi
9:      ret

// (uint64, uint64) mtn_gap(uint64 a x0, uint64 b x1, uint64 r x2) -> x0, x1:
// the next positions of a .. b - 1 whose entries mtp_prefill makes: from the
// first one at or after a that no pass has made, or r (mtn_look), to the
// begin of the next pass that is noted, or to b when none begins before r.
// Leaf, x9-x15.
mtn_gap:
        ADR_L   x9, mtn_rg
        ldr     x10, [x9], #8
1:      cmp     x0, x2
        b.hs    9f
        mov     x11, #0
        mov     x12, x2                         // the end so far
2:      cmp     x11, x10
        b.hs    4f
        add     x13, x9, x11, lsl #4
        ldp     x14, x15, [x13]                 // a pass: its first position, the one
        add     x11, x11, #1                    // after its last
        cmp     x0, x14
        b.lo    3f
        cmp     x0, x15
        b.hs    2b
        cmp     x15, x2                         // in it: on after it
        csel    x0, x15, x2, lo
        b       1b
3:      cmp     x14, x12
        csel    x12, x14, x12, lo
        b       2b
4:      cmp     x12, x2
        csel    x1, x1, x12, eq
9:      ret

// int mtn_pass(const void *frame x0) -> 0, or the NPU's error: the pass under
// way in the last layer ends after its K and V rows (pf_pass; the registers
// of q35_prefill's loop: x19 = g_ctx, x20 = the prompt's end, x25 = its first
// position, x26 = its tokens): the MTP block's entries of its whole blocks,
// as the top of the file says, and those noted in mtn_rg; or nothing. Like
// any step of a pass it is put aside at each of its five matmuls (npu_mm_run:
// fl_wait), and a later pass goes on after its k-th matmul only when this one
// has (fl_pick); what it keeps over them is in its registers, in the slot's
// record (mtn_s) and in the globals of a pass (fl_tab). With the three that
// the pass had before they are the eight of a whole pass, never more: so the
// last pass, a whole one, still ends last, and the layer's end finds its
// globals (flow.s).
// It leaves buf_bxb, g_mm_b and tp_ab_b as the pass had them; the slot's
// buf_binj and q4_inv and the NPU's buffers of the slot, which the pass needs
// no more, are its scratch, with buf_bhr and qsa_kb (inside one step).
mtn_pass:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x27, x0
        ADR_L   x9, npu_mtp                     // the block's weights there, its
        ldr     x9, [x9]                        // entries asked for, the pass on
        ADR_L   x10, mtn_off                    // the NPU
        ldr     x10, [x10]
        cbnz    x10, .Lmn_none
        ADR_L   x10, mtn_want
        ldr     x10, [x10]
        cmp     x9, #0
        ccmp    x10, #0, #4, ne
        ADR_L   x9, fb_npu
        ldr     x9, [x9]
        ccmp    x9, #0, #4, ne
        b.eq    .Lmn_none
        add     x9, x25, x26                    // (the token after its last one)
        cmp     x9, x20
        b.hs    .Lmn_none
        add     x22, x25, #(QSA_B - 1)          // its whole blocks: x22 the first
        and     x22, x22, #~(QSA_B - 1)         // position, x23 how many
        and     x9, x9, #~(QSA_B - 1)
        subs    x23, x9, x22
        b.ls    .Lmn_none
        cmp     x23, #NPU_MIN_B
        b.lo    .Lmn_none
        ADR_L   x9, mtn_rg                      // room for it; the cache, the
        ldr     x10, [x9]                       // blocks' keys and the IDs those of
        cmp     x10, #MTN_RG                    // the passes noted
        b.hs    .Lmn_none
        ldr     x11, [x19, #CTX_BUF_K_CACHE]
        ldr     x12, [x19, #CTX_N_LAYERS]
        ADR_L   x13, qsa_pk
        ldr     x12, [x13, x12, lsl #3]
        ldr     x13, [x27, #QF_TOKS]
        ADR_L   x9, mtn_bind
        cbnz    x10, 1f
        stp     x11, x12, [x9, #MB_K]
        str     x13, [x9, #MB_TOKS]
1:      ldp     x14, x15, [x9, #MB_K]
        cmp     x14, x11
        ccmp    x15, x12, #0, eq
        ldr     x14, [x9, #MB_TOKS]
        ccmp    x14, x13, #0, eq
        b.ne    .Lmn_none
        bl      mtn_bufs                        // x28 = the slot's record
        cbz     x0, .Lmn_none
        mov     x28, x0
        ldr     x9, [x27, #QF_TOKS]
        stp     x9, x22, [x28, #MN_TOKS]
        str     x23, [x28, #MN_N]
        str     xzr, [x28, #MN_BAD]
        ldr     x21, [x19, #CTX_BUF_BXB]        // (the pass's, put back below)

        mov     x0, #NPU_M_MTE                  // E: enorm of the next tokens
        mov     x1, x23
        mov     x2, #NPU_L_MTP
        bl      npu_mm_ins
        ADR_L   x9, mtn_cur
        str     x28, [x9]
        ADR_L   x0, mtn_e_item
        lsr     x1, x23, #2
        bl      tp_for
        mov     x0, #NPU_L_MTP
        bl      npu_mm_run
        cbnz    x0, .Lmn_end

        mov     x0, #NPU_M_MTH                  // H: E's outputs into their rows,
        lsl     x1, x23, #2                     // hnorm of the streams, HC rows a
        mov     x2, #NPU_L_MTP                  // token
        bl      npu_mm_ins
        ADR_L   x9, mtn_cur
        str     x28, [x9]
        ADR_L   x0, mtn_h_item
        lsr     x1, x23, #2
        bl      tp_for
        mov     x0, #NPU_L_MTP
        bl      npu_mm_run
        cbnz    x0, .Lmn_end
        ADR_L   x9, mtn_cur                     // the block's streams: H's rows
        str     x28, [x9]                       // plus E's
        ADR_L   x0, mtn_hs_item
        lsr     x1, x23, #2
        bl      tp_for

        ADR_L   x9, g_mm_b                      // its attention mixer over them, the
        str     x23, [x9]                       // block's inputs into rows of mtn_buf
        ADR_L   x9, tp_ab_b                     // and the input of K
        str     x23, [x9]
        ldr     x9, [x28, #MN_X]
        str     x9, [x19, #CTX_BUF_BXB]
        ldr     x9, [x28, #MN_H]
        ADR_L   x10, q4_hsrc
        str     x9, [x10]
        ldr     x0, [x19, #CTX_DESC7]
        ldr     x9, [x19, #CTX_N_LAYERS]
        add     x0, x0, x9, lsl #7
        mov     x1, x23
        mov     x2, #0
        ldr     x3, [x19, #CTX_BUF_BINJ]
        mov     x4, #0
        mov     x5, #NPU_M_MTD
        mov     x6, #NPU_L_MTP
        mov     x7, #NPU_M_MTK
        bl      q35_mixn
        cbnz    x0, .Lmn_end
        mov     x0, #NPU_L_MTP                  // K and V: the norm, RoPE, the
        bl      npu_mm_run                      // block's cache
        cbnz    x0, .Lmn_end
        ADR_L   x9, mtn_cur
        str     x28, [x9]
        ADR_L   x0, mtn_kv_item
        lsr     x1, x23, #2
        bl      tp_for
        ldr     x0, [x19, #CTX_Q4F]             // the indexer's raw keys of the
        tbz     x0, #2, 2f                      // block's inputs, the blocks' keys
        ldr     x0, [x19, #CTX_N_LAYERS]
        mov     x1, x23
        mov     x2, x22
        bl      qsa_pf_blk
2:      ldr     x9, [x28, #MN_BAD]              // noted, unless an output was not
        cbnz    x9, 3f                          // finite
        ADR_L   x9, mtn_rg                      // (room still: other passes may
        ldr     x10, [x9]                       // have been noted over its waits)
        cmp     x10, #MTN_RG
        b.hs    3f
        add     x11, x9, x10, lsl #4
        add     x12, x22, x23
        stp     x22, x12, [x11, #8]
        add     x10, x10, #1
        str     x10, [x9]
        ADR_L   x9, mtn_cnt                     // (q35.s: pf_report)
        ldr     x10, [x9]
        add     x10, x10, x23
        str     x10, [x9]
3:      mov     x0, #0
.Lmn_end:
        str     x21, [x19, #CTX_BUF_BXB]
        ADR_L   x9, g_mm_b
        str     x26, [x9]
        ADR_L   x9, tp_ab_b
        str     x26, [x9]
        b       .Lmn_ret
.Lmn_none:
        mov     x0, #0
.Lmn_ret:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// record *mtn_bufs(void) -> x0: the record of the slot of the pass under way
// (npu_slot) with its rows of mtn_buf, once: [NPU_BATCH] rows of E's outputs,
// of the block's streams and of its inputs (pages that are never written take
// no memory); 0 without memory for them
mtn_bufs:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        ADR_L   x9, npu_slot
        ldr     x9, [x9]
        ADR_L   x19, mtn_s
        add     x19, x19, x9, lsl #6
        .if     MN_SZ != 64
        .error  "mtn_bufs: a record's bytes"
        .endif
        ldr     x0, [x19, #MN_E]
        cbnz    x0, 1f
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_DIM]
        mov     x10, #(NPU_BATCH * 4 * (HC + 2))
        mul     x0, x9, x10
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    8f
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_DIM]
        mov     x10, #(NPU_BATCH * 4)
        mul     x10, x9, x10
        add     x11, x0, x10
        stp     x0, x11, [x19, #MN_E]
        mov     x12, #HC
        madd    x11, x10, x12, x11
        str     x11, [x19, #MN_X]
1:      mov     x0, x19
        b       9f
8:      mov     x0, #0
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void mtn_e_item(uint64 g x0): positions 4 g .. 4 g + 3 of the pass in
// mtn_cur: the embedding of the token after each (emb_row) and its enorm, on
// the stack, in fp16 into the input of E: one 64-byte line of each plane
mtn_e_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x29, sp
        ADR_L   x19, g_ctx
        lsl     x20, x0, #2                     // the first of them
        ADR_L   x9, mtn_cur
        ldr     x21, [x9]
        ldr     x22, [x19, #CTX_DIM]
        sub     x9, sp, x22, lsl #4             // four rows of dim values
        and     sp, x9, #~63
        mov     x23, #0
1:      ldp     x9, x10, [x21, #MN_TOKS]
        add     x10, x10, x20
        add     x10, x10, x23
        add     x10, x10, #1                    // the token after it
        ldr     w0, [x9, x10, lsl #2]
        ADR_L   x2, g_emb_rs
        ldr     x2, [x2]
        ldr     x9, [x19, #CTX_EMB_PTR]
        madd    x0, x0, x2, x9
        mul     x24, x23, x22
        add     x24, sp, x24, lsl #2
        mov     x1, x24
        mov     x2, x22
        bl      emb_row
        mov     x0, x24
        mov     x1, x24
        ADR_L   x9, mtp_st
        ldr     x2, [x9, #MS_ENORM]
        mov     x3, x22
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x23, x23, #1
        cmp     x23, #4
        b.lo    1b
        mov     x0, x20
        mov     x1, sp
        lsl     x2, x22, #2
        mov     x3, #0
        lsr     x4, x22, #3
        bl      npu_scatter4
        mov     sp, x29
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void mtn_h_item(uint64 g x0): positions 4 g .. 4 g + 3 of the pass in
// mtn_cur: E's outputs (the last matmul's) into their rows of MN_E; then for
// each of them hnorm of the trunk's streams there (the rows of buf_mh, one
// norm over the four, as mtp_kv_batch), on the stack, in fp16 into rows
// 4 p .. 4 p + 3 of the input of H: a stream each
mtn_h_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x29, sp
        ADR_L   x19, g_ctx
        lsl     x20, x0, #2                     // the first of them
        ADR_L   x9, mtn_cur
        ldr     x21, [x9]
        ldr     x22, [x19, #CTX_DIM]
        mov     x0, x20
        mov     x1, #0
        lsr     x2, x22, #2
        ldr     x3, [x21, #MN_E]
        mul     x9, x20, x22
        add     x3, x3, x9, lsl #2
        lsl     x4, x22, #2
        mov     x5, #0
        bl      npu_gather4
        sub     x9, sp, x22, lsl #4             // the streams of one: HC dim values
        and     sp, x9, #~63
        mov     x23, #0
1:      mov     x0, sp
        ldr     x1, [x19, #CTX_BUF_MH]
        ldr     x9, [x21, #MN_A0]
        add     x9, x9, x20
        add     x9, x9, x23
        mul     x9, x9, x22
        add     x1, x1, x9, lsl #4
        ADR_L   x9, mtp_st
        ldr     x2, [x9, #MS_HNORM]
        lsl     x3, x22, #2
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x0, x20, x23
        lsl     x0, x0, #2                      // its rows
        mov     x1, sp
        lsl     x2, x22, #2
        mov     x3, #0
        lsr     x4, x22, #3
        bl      npu_scatter4
        add     x23, x23, #1
        cmp     x23, #4
        b.lo    1b
        mov     sp, x29
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void mtn_hs_item(uint64 g x0): positions 4 g .. 4 g + 3 of the pass in
// mtn_cur: the block's streams of each into its rows of MN_H: E's row, the
// same for the four, plus H's outputs (rows 4 p .. 4 p + 3 of the last
// matmul): eh_proj . [enorm ; hnorm_s]. One that is not finite: MN_BAD.
mtn_hs_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x9, g_ctx
        ldr     x22, [x9, #CTX_DIM]
        lsl     x20, x0, #2                     // the first of them
        ADR_L   x9, mtn_cur
        ldr     x21, [x9]
        mov     x23, #0
1:      add     x19, x20, x23                   // p
        mul     x9, x19, x22
        ldr     x10, [x21, #MN_E]
        add     x10, x10, x9, lsl #2            // E's row
        ldr     x24, [x21, #MN_H]
        add     x24, x24, x9, lsl #4            // its streams
        mov     x11, x24
        lsl     x12, x22, #2                    // a stream's bytes
        mov     x13, x22
2:      ldp     q0, q1, [x10], #32
        add     x14, x11, x12
        stp     q0, q1, [x11], #32
        stp     q0, q1, [x14]
        add     x14, x14, x12
        stp     q0, q1, [x14]
        add     x14, x14, x12
        stp     q0, q1, [x14]
        subs    x13, x13, #8
        b.ne    2b
        lsl     x0, x19, #2
        mov     x1, #0
        lsr     x2, x22, #2
        mov     x3, x24
        lsl     x4, x22, #2
        mov     x5, #1
        bl      npu_gather4
        mov     x0, x24
        lsl     x1, x22, #2
        bl      npu_finite
        cbnz    x0, 3f
        mov     x9, #1
        str     x9, [x21, #MN_BAD]
3:      add     x23, x23, #1
        cmp     x23, #4
        b.lo    1b
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void mtn_kv_item(uint64 g x0): positions 4 g .. 4 g + 3 of the pass in
// mtn_cur: their K and V rows (the last matmul's outputs) onto the stack;
// then for each what mtp_kv_batch does with them: K's norm by kv head, RoPE
// at its position (the rotary dims of a head), both into
// the rows of the block's cache (mpb_kv_put). A row that is not finite, or
// an input of the block that is not (its row of MN_X): MN_BAD, no rows.
mtn_kv_item:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        ADR_L   x19, g_ctx
        lsl     x20, x0, #2                     // the first of them
        ADR_L   x9, mtn_cur
        ldr     x21, [x9]
        ldr     x22, [x19, #CTX_KV_DIM]
        ldr     x25, [x19, #CTX_HEAD_DIM]
        ldr     x9, [x19, #CTX_N_LAYERS]        // the block's descriptor
        ldr     x10, [x19, #CTX_LAYER_STRIDE]
        ldr     x11, [x19, #CTX_LAYERS_PTR]
        madd    x26, x9, x10, x11
        lsl     x10, x22, #5                    // four rows of [K ; V], then cos
        sub     x9, sp, x10                     // and sin of a head
        sub     x9, x9, x25, lsl #3
        and     sp, x9, #~63
        mov     x27, sp
        add     x27, x27, x10                   // cos (sin head_dim floats on)
        mov     x0, x20
        mov     x1, #0
        lsr     x2, x22, #1
        mov     x3, sp
        lsl     x4, x22, #3
        mov     x5, #0
        bl      npu_gather4
        mov     x23, #0
1:      lsl     x9, x22, #3
        mul     x9, x9, x23
        add     x24, sp, x9                     // its K (V kv_dim floats on)
        mov     x0, x24
        lsl     x1, x22, #1
        bl      npu_finite
        cbz     x0, 7f
        ldr     x0, [x21, #MN_X]
        ldr     x1, [x19, #CTX_DIM]
        add     x9, x20, x23
        mul     x9, x9, x1
        add     x0, x0, x9, lsl #2
        bl      npu_finite
        cbz     x0, 7f
        mov     x28, #0                         // kv head
2:      mul     x0, x28, x25
        add     x0, x24, x0, lsl #2
        mov     x1, x0
        ldr     x2, [x26, #D_KN]
        ldr     x9, [x19, #CTX_MMAP_BASE]
        add     x2, x2, x9
        mov     x3, x25
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x28, x28, #1
        ldr     x9, [x19, #CTX_N_KV_HEADS]
        cmp     x28, x9
        b.lo    2b
        mov     x0, x27
        add     x1, x27, x25, lsl #2
        ldr     x2, [x19, #CTX_BUF_INV_FREQ]
        lsr     x3, x25, #1
        ldr     x9, [x19, #CTX_IS_HYB]
        cbz     x9, 3f
        ldr     x3, [x19, #CTX_ROT]
        lsr     x3, x3, #1
3:      ldr     x4, [x21, #MN_A0]
        add     x4, x4, x20
        add     x4, x4, x23
        bl      compute_rope_cs
        mov     x0, x24
        mov     x1, x27
        add     x2, x27, x25, lsl #2
        ldr     x3, [x19, #CTX_N_KV_HEADS]
        mov     x4, x25
        bl      rope_any
        mov     x0, x24
        add     x1, x24, x22, lsl #2
        ldr     x2, [x21, #MN_A0]
        add     x2, x2, x20
        add     x2, x2, x23
        bl      mpb_kv_put
        b       8f
7:      mov     x9, #1
        str     x9, [x21, #MN_BAD]
8:      add     x23, x23, #1
        cmp     x23, #4
        b.lo    1b
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

        .bss
        .balign 8
mtn_want: .skip 8                               // 1: the block's entries of a prompt are
                                                // asked for (main.s: --mtp-stats, --mtp-spec)
mtn_off: .skip  8                               // 1: not of this request's (flag bit 27)
mtn_cnt: .skip  8                               // positions made by passes since the last
                                                // pf_report
mtn_cur: .skip  8                               // the record of the pass whose items run
mtn_bind: .skip 24                              // what the passes noted wrote to (MB_*)
mtn_rg: .skip   8 + MTN_RG * 16                 // how many, then of each its first
                                                // position and the one after its last
mtn_s:  .skip   NPU_SLOTS * MN_SZ
