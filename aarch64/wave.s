// ============================================================================
// wave.s — a prompt's experts on the GPU while the threads and the NPU are at
// the next layer, AArch64 (--wave PARTS).
//
// A prompt of several passes on the NPU (q35.s) goes layer by layer: all its
// passes, then the experts of all its tokens, and the next layer waits for
// them. But a pass needs of the layer before only the outputs of its own
// tokens; what it carries from token to token (DeltaNet's states, the KV cache)
// comes from the passes before it in the same layer. So here the passes are
// cut into a few parts (wv_pos), and when a part's last pass is over in layer
// l its experts are the GPU's (gxdirect.s) while the threads and the NPU run
// the layer's other passes and then those of layer l + 1. There the part's
// first pass waits (wv_in) for the part's experts alone, and helps with them.
//
// What a part has is its own as long as the prompt runs, in every layer: its
// tokens' rows of buf_mbx, buf_mbxb, buf_mq8, buf_msel and buf_my, a range of
// the GPU's rows for the outputs (gd_y), its lists. Its experts in layer l + 1
// begin when those of layer l are in the sums, so nothing is written that
// somebody still reads.
//
// The layers: those whose experts are none of the NPU's, nor the next one's
// (gd_own), but for the last one and the one before PLE's. Who runs a group
// changes no value, so the results do not hang on what the GPU has time for:
// they are those of --gpu-ahead without the GPU's part of the attention (with
// it that one leaves some layers' experts to the NPU: gd_layer).
//
// The GPU takes groups from the front (larger buckets of expert pair
// counts first), the threads from the end when they wait. WP_ENDS says
// which are left, with the job number to reject stale claims. WP_LEFT
// counts groups still to finish or to hand back for retry (WP_NBAD).
// ============================================================================
        .include "constants.s"

        .text
        .global wv_begin, wv_layer, wv_in, wv_out, wv_chunk
        .global wv_take, wv_took, wv_fail, wv_help, wv_ready
        .global wv_span_rows, wv_sumx, wv_base
        .global wv_opt, wv_np, wv_cur, wv_hopt, wv_auto, wv_from, wv_most, wv_choose
        .global wv_rested

        .equ WV_B,      32                      // pairs of a group (moe.s: MO_B)
        .equ WV_K,      64                      // the experts' order: by pairs / 8
        .equ WV_FEW,    8                       // pairs of a group for wv_help
        .ifndef WV_KINDS
        .equ WV_KINDS,  4                       // WV_SPAN: a layer in four is one of
        .endif                                  // attention (a power of two)
        .if WV_KINDS != 1 && WV_KINDS != 2 && WV_KINDS != 4
        .error "WV_KINDS must be 1, 2 or 4 (four slots per part in wv_span)"
        .endif
        // a part
        .equ WP_JOB,    0                       // the GPU's job (gd_wjob)
        .equ WP_LAYER,  GDJ_SZ                  // the layer + 1, 0: nothing to wait for
        .equ WP_ROW,    (WP_LAYER + 8)          // its first token's row, its tokens
        .equ WP_N,      (WP_LAYER + 16)
        .equ WP_Y0,     (WP_LAYER + 24)         // its rows of gd_y: the first, the
        .equ WP_YN,     (WP_LAYER + 32)         // next one, the end
        .equ WP_Y1,     (WP_LAYER + 40)
        .equ WP_GPU,    (WP_LAYER + 48)         // 1: the GPU may take groups
        .equ WP_NBAD,   (WP_LAYER + 56)         // groups that it failed to do
        .equ WP_PAIRS,  (WP_LAYER + 64)         // the lists: t << 4 | j; first pair
        .equ WP_GRP,    (WP_LAYER + 72)         // u32, pairs u16, expert u16
        .equ WP_BLK,    (WP_LAYER + 80)         // u32: the blocks of 8 slots of the
                                                // groups before each, of all
        .equ WP_T0,     (WP_LAYER + 88)         // when the lists were there
        .equ WP_NG,     (WP_LAYER + 96)         // all its groups
        .equ WP_SUM,    (WP_LAYER + 104)        // 1: the GPU made the sums (gd_sa)
        .equ WP_ENDS,   (GDJ_SZ + 128)          // u16 the first group left, u16 the
                                                // end, u32 the job's number
        .equ WP_LEFT,   (WP_ENDS + 64)          // u32
        .equ WP_BADG,   (WP_LEFT + 64)
        .equ WP_SZ,     (WP_BADG + 8 * WV_BAD)
        .if     (WP_SZ & 63) != 0 || WP_SUM + 8 > WP_ENDS
        .error  "wave.s: a part"
        .endif

// WV_PASS b, pos, end, cut, sizes, t: b = the tokens of the pass from pos on, as
// q35_prefill cuts them; 0 when it is the CPU's
        .macro  WV_PASS b, pos, end, cut, sizes, t
        cmp     \pos, \cut
        add     \t, \sizes, #16
        csel    \t, \t, \sizes, hs
        csel    \b, \end, \cut, hs
        ldr     \t, [\t]
        sub     \b, \b, \pos
        cmp     \b, \t
        csel    \b, \b, \t, ls
        cmp     \b, #NPU_MIN_B
        csel    \b, \b, xzr, hs
        .endm

// WV_SPAN d, part, layer, t: d = where the time is kept from a part's lists in a
// layer to the pass of the next one that needs their outputs (wv_in): by the
// part and the layer modulo WV_KINDS
        .macro  WV_SPAN d, part, layer, t
        ADR_L   \d, wv_parts
        sub     \d, \part, \d
        mov     \t, #WP_SZ
        udiv    \t, \d, \t
        ADR_L   \d, wv_span
        add     \d, \d, \t, lsl #5
        .if     WV_KINDS > 1
        and     \t, \layer, #(WV_KINDS - 1)
        add     \d, \d, \t, lsl #3
        .endif
        .endm

// WV_ROWX a, t, u: a = from a row of buf_mbx to the same token's in a (rows of the
// run from its first token on: gd_sa, gd_sb), bytes
        .macro  WV_ROWX a, t, u
        ADR_L   \t, g_ctx
        ldr     \u, [\t, #CTX_BUF_MBX]
        sub     \a, \a, \u
        ldr     \t, [\t, #CTX_DIM]
        ADR_L   \u, wv_start
        ldr     \u, [\u]
        mul     \t, \t, \u
        sub     \a, \a, \t, lsl #2
        .endm

// uint64 wv_choose(uint64 tokens x11) -> x11: with --wave auto the order of the
// prompt's passes by the tokens to run. From wv_from on (WV_LONG, or what
// --wave-from says), keep the count,
// overlap passes with the earliest ready one first (flow.s), let the GPU
// run DeltaNet's steps (gxdn.s) and ask for two parts. Below it with
// the GPU, run one pass at a time and return 0. With x11 = 0 or no GPU,
// restore the pass limit and return 0. All zero returns in auto clear
// fl_pol and gn_opt. A later fl_init failure limits passes to one at once,
// and only the next choice sees that limit and returns 0. Without auto
// keep x11 and the settings. Leaf, clobbers x9, x10, x12, x13.
        .ifndef WV_LONG
        .equ WV_LONG,           1000
        .endif
        .ifndef GD_IQ_FROM
        .equ GD_IQ_FROM,        1121            // the runs whose IQ4_XS experts
        .endif                                  // are the GPU's as well: of so
        .ifndef GD_IQ_TO                        // many tokens (what was measured:
        .equ GD_IQ_TO,          2048            // prompts of 1121 to 2024, a long
        .endif                                  // text's parts of 2048), unless
        .if     GD_IQ_TO < GD_IQ_FROM           // the request has bit 25
        .error  "wv_choose: GD_IQ_TO"
        .endif
        .if     (GD_IQ_TO - GD_IQ_FROM) > 4095
        .error  "wv_choose: GD_IQ_TO"
        .endif
wv_choose:
        ldr     x9, =GD_IQ_FROM                 // (the tokens of the run, as
        sub     x10, x11, x9                    // --wave-from's, before x11 is
        cmp     x10, #(GD_IQ_TO - GD_IQ_FROM)   // changed; only who computes
        cset    x10, ls                         // them changes: the imports go
        ADR_L   x9, wv_iq_no                    // on whatever the run)
        ldr     x9, [x9]
        cmp     x9, #0
        csel    x10, x10, xzr, eq
        ADR_L   x9, gd_iq_on
        str     x10, [x9]
        ADR_L   x9, wv_auto
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, fl_most                     // (1 for good where flow.s has no
        ADR_L   x10, wv_most                    // threads: fl_init)
        ldr     x12, [x10]
        cbnz    x12, 1f
        ldr     x12, [x9]
        str     x12, [x10]
1:      ADR_L   x10, gd_on
        ldr     x10, [x10]
        cmp     x10, #0
        ccmp    x11, #0, #4, ne                 // (4: eq)
        csel    x13, x12, xzr, ne               // the passes in flight, or 0
        ADR_L   x10, wv_from
        ldr     x10, [x10]
        cmp     x11, x10
        ccmp    x13, #0, #4, lo
        csinc   x10, x12, xzr, eq               // short, on the GPU: 1
        str     x10, [x9]
        ADR_L   x10, wv_from
        ldr     x10, [x10]
        cmp     x11, x10
        ccmp    x13, #1, #0, hs                 // (0: ls)
        cset    x12, hi
        ADR_L   x9, fl_pol
        str     x12, [x9]
        ADR_L   x9, gn_opt
        str     x12, [x9]
        cmp     x12, #0
        csel    x11, x11, xzr, ne
        mov     x12, #2
        ADR_L   x9, wv_opt
        str     x12, [x9]                       // (wv_hopt stays)
9:      ret

// void wv_rested(uint64 ticks x0): the main thread stood still for so long
// (rest.s: --soc-rest): the pass that needs a part's lists comes that much
// later, and that is no time that they took (WV_SPAN). Leaf, x9 to x12.
wv_rested:
        ADR_L   x9, wv_np
        ldr     x9, [x9]
        ADR_L   x10, wv_parts
        mov     x12, #WP_SZ
1:      cbz     x9, 2f
        ldr     x11, [x10, #WP_T0]
        add     x11, x11, x0
        str     x11, [x10, #WP_T0]
        add     x10, x10, x12
        sub     x9, x9, #1
        b       1b
2:      ret

// void wv_begin(uint64 start x0, uint64 end x1, uint64 cut x2, const uint64
// *sizes x3): a prompt's passes over the tokens start .. end - 1 begin: those
// before cut have sizes[0] tokens, the others sizes[2], 0: on the CPU. Its
// parts, or none (wv_np = 0): without --wave, in a prompt of one pass, with one
// on the CPU or the router's logits elsewhere than on the NPU. Leaf.
wv_begin:
        ADR_L   x9, wv_np
        str     xzr, [x9]
        ADR_L   x9, wv_cur
        stp     xzr, xzr, [x9]
        ADR_L   x9, wv_opt
        ldr     x10, [x9]
        cmp     x10, #2
        b.lo    9f
        .irp    v, gd_aheadp, npu_nrt
        ADR_L   x9, \v
        ldr     x9, [x9]
        cbz     x9, 9f
        .endr
        ADR_L   x9, gd_few
        ldr     x9, [x9]
        cbnz    x9, 9f
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_IS_Q4]
        cbz     x9, 9f
        sub     x11, x1, x0
        cmp     x11, #RUN_MAX
        b.hi    9f
        mov     x4, #0                          // passes
        mov     x5, x0
1:      cmp     x5, x1
        b.hs    2f
        WV_PASS x7, x5, x1, x2, x3, x6
        cbz     x7, 9f
        add     x5, x5, x7
        add     x4, x4, #1
        b       1b
2:      cmp     x4, #2
        b.lo    9f
        cmp     x10, #WV_G
        mov     x9, #WV_G
        csel    x10, x10, x9, ls
        cmp     x10, x4
        csel    x10, x10, x4, ls                // parts
        mov     x5, x0                          // pass i is in part i parts / passes
        mov     x8, #0
        mov     x12, #0
        ADR_L   x13, wv_pos
3:      cmp     x5, x1
        b.hs    4f
        mul     x14, x8, x10
        udiv    x14, x14, x4
        cmp     x14, x12
        b.lo    31f
        str     x5, [x13, x12, lsl #3]
        add     x12, x12, #1
31:     WV_PASS x7, x5, x1, x2, x3, x6
        add     x5, x5, x7
        add     x8, x8, #1
        b       3b
4:      str     x1, [x13, x12, lsl #3]
        ADR_L   x9, wv_start
        str     x0, [x9]
        ADR_L   x9, wv_span                     // (nothing known of this prompt's)
        mov     x14, #(4 * WV_G)
41:     str     xzr, [x9], #8
        subs    x14, x14, #1
        b.ne    41b
        ADR_L   x9, gd_rows                     // each one's rows of gd_y, by its
        ldr     x4, [x9]                        // tokens
        ADR_L   x14, wv_parts
        ADR_L   x15, wv_pairs
        ADR_L   x16, wv_grps
        mov     x5, #0
        mov     x6, #0                          // where they begin
5:      add     x8, x13, x5, lsl #3
        ldp     x7, x8, [x8]
        sub     x9, x8, x0
        mul     x9, x9, x4
        udiv    x9, x9, x11
        and     x9, x9, #~7                     // where they end
        str     xzr, [x14, #WP_LAYER]
        sub     x8, x8, x7
        stp     x7, x8, [x14, #WP_ROW]
        str     x6, [x14, #WP_Y0]
        str     x9, [x14, #WP_Y1]
        mov     x6, x9
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_N_USED]
        sub     x7, x7, x0                      // its pairs, its groups: behind
        mul     x7, x7, x9                      // those of the parts before it
        add     x8, x15, x7, lsl #2
        lsr     x7, x7, #5                      // (WV_B)
        add     x7, x7, x5, lsl #9              // (MOE_MAX_EXP)
        ADR_L   x9, wv_blk
        add     x9, x9, x7, lsl #2
        add     x9, x9, x5, lsl #2
        str     x9, [x14, #WP_BLK]
        add     x7, x16, x7, lsl #3
        stp     x8, x7, [x14, #WP_PAIRS]
        add     x14, x14, #WP_SZ
        add     x5, x5, #1
        cmp     x5, x10
        b.lo    5b
        ADR_L   x9, wv_np
        str     x10, [x9]
9:      ret
        .if     WV_B != 32 || MOE_MAX_EXP != 512 || WP_N != WP_ROW + 8
        .error  "wv_begin: the lists"
        .endif

// void wv_layer(uint64 layer x0): a prompt comes to a layer (after gd_layer):
// wv_cur: do its experts run while the next layer's passes do? And those of the
// layer before it?
wv_layer:
        ADR_L   x9, wv_cur
        ldr     x10, [x9]
        stp     xzr, x10, [x9]
        ADR_L   x9, wv_basex
        str     xzr, [x9]
        ADR_L   x9, wv_np
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_N_LAYERS]
        add     x11, x0, #1
        cmp     x11, x10
        b.hs    9f
        ldr     x9, [x9, #CTX_MMAP_BASE]
        ldr     w10, [x9, #HDR7_PLE]
        cmp     x11, x10
        b.eq    9f
        stp     x29, x30, [sp, #-32]!
        str     x11, [sp, #16]
        bl      gd_own
        cbz     x0, 8f
        ldr     x0, [sp, #16]                   // the next one's too: for experts of
        bl      gd_own                          // the NPU's (nx_plan) the side
8:      ldp     x29, x30, [sp], #32             // threads read mo_st, which is this
        ADR_L   x9, wv_cur                      // layer's while its parts run
        str     x0, [x9]
        cbz     x0, 9f
        ADR_L   x9, gd_sb                       // the GPU may make the sums: what
        ldr     x9, [x9]                        // they begin with is for it too
        cbz     x9, 9f                          // (q35_shadd_item)
        WV_ROWX x9, x10, x11
        ADR_L   x10, wv_basex
        str     x9, [x10]
9:      ret

// void wv_in(uint64 pos x0): the pass from token pos begins, all that it needs
// of the layer before must be there: at a part's first pass that part's
// experts, their outputs added to buf_mbx
wv_in:
        ADR_L   x9, wv_cur
        ldr     x9, [x9, #8]
        cbz     x9, 91f
        ADR_L   x9, wv_np
        ldr     x9, [x9]
        ADR_L   x10, wv_pos
        ADR_L   x12, wv_parts
        mov     x13, #WP_SZ
1:      ldr     x11, [x10], #8
        cmp     x11, x0
        b.eq    2f
        add     x12, x12, x13
        subs    x9, x9, #1
        b.ne    1b
        ret                                     // (one of the part's others)
91:     ADR_L   x9, wv_sumx
        str     xzr, [x9]
        ret
2:      stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x12
        ADR_L   x9, wv_sumx
        str     xzr, [x9]
3:      bl      wv_chunk                        // (a list still to make)
        cbnz    x0, 3b
        ldr     x0, [x19, #WP_LAYER]
        cbz     x0, 8f
        sub     x0, x0, #1
        WV_SPAN x9, x19, x0, x10
        ldr     x10, [x19, #WP_T0]              // how long its lists were there: half
        mrs     x11, cntvct_el0                 // of what it was, half of this time
        sub     x11, x11, x10
        ldr     x10, [x9]
        cmp     x10, #0
        csel    x10, x10, x11, ne
        add     x10, x10, x11
        lsr     x10, x10, #1
        str     x10, [x9]
        bl      mo_open
        ADR_L   x9, wv_now
        str     x19, [x9]
        mrs     x20, cntvct_el0
        ADR_L   x1, tp_n_threads
        ldr     x1, [x1]
        ADR_L   x0, wv_item
        bl      tp_for
        SPIN_FROM x21, x22, x11, GD_LIMIT_S     // (their own work does not count)
        add     x10, x19, #WP_LEFT
4:      ldar    w9, [x10]
        cbz     w9, 5f
        yield
        SPIN_LEFT x21, x22, x11, x9
        b.hi    4b
        b       gd_hang
5:      mrs     x0, cntvct_el0
        sub     x0, x0, x20
        bl      gd_waited
        ldr     x1, [x19, #WP_NBAD]             // what the GPU failed to do
        cbz     x1, 6f
        ADR_L   x0, wv_bad_item
        bl      tp_for
6:      ldr     x9, [x19, #WP_SUM]              // the sums: the GPU has them, or
        cbz     x9, 61f                         // the threads make them
        ADR_L   x9, gd_sa
        ldr     x9, [x9]
        WV_ROWX x9, x10, x11
        ADR_L   x10, wv_sumx
        str     x9, [x10]
        ADR_L   x0, wv_seen_item
        b       62f
61:     ADR_L   x0, wv_acc_item
62:     ldr     x1, [x19, #WP_N]
        bl      tp_for
        ldp     x9, x10, [x19, #WP_ROW]         // its rows of buf_my have their
        ADR_L   x11, g_ctx                      // own values again
        ldr     x11, [x11, #CTX_N_USED]
        mul     x9, x9, x11
        mul     x10, x10, x11
        ADR_L   x12, gd_src
        ldr     x12, [x12]
        add     x9, x12, x9, lsl #2
7:      str     wzr, [x9], #4
        subs    x10, x10, #1
        b.ne    7b
        str     xzr, [x19, #WP_LAYER]
8:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void wv_item(uint64 i x0): a thread's part of the groups left of wv_now, from
// the end on, until none is
wv_item:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, wv_now
        ldr     x19, [x19]
        add     x20, x19, #WP_ENDS
1:      ldar    x9, [x20]
        and     x10, x9, #0xFFFF
        ubfx    x11, x9, #16, #16
        cmp     x10, x11
        b.hs    9f
        sub     x10, x9, #0x10000
        mov     x12, x9
        casal   x12, x10, [x20]
        cmp     x12, x9
        b.ne    1b
        ldp     x12, x13, [x19, #WP_PAIRS]
        sub     x11, x11, #1
        ldr     x0, [x13, x11, lsl #3]
        add     x1, x12, w0, uxtw #2
        ldp     x2, x3, [x19, #(WP_JOB + GDJ_Q8)]
        bl      moe_group
        mov     w9, #-1
        add     x10, x19, #WP_LEFT
        staddl  w9, [x10]
        b       1b
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 wv_help(void) -> x0: 1 if the threads were sent for a group each,
// even if the GPU took the last one first, 0 if none were sent. While the NPU
// has a matmul and they have nothing else to do (npu.s: npu_mm_end):
// any, those of its end, if they are small (WV_FEW): soon done, and a block of
// the GPU's for a pair or two. With wv_hopt 2 only of a job that the GPU would not
// end in time (wv_late).
wv_help:
        ADR_L   x9, wv_hopt
        ldr     x9, [x9]
        ADR_L   x10, wv_np
        ldr     x10, [x10]
        cbz     x9, 9f
        cbz     x10, 9f
        cmp     x9, #2
        b.eq    wv_late
        ADR_L   x11, wv_parts
        mov     x12, #0                         // the part
        mov     x13, #0                         // its job's number
1:      ldr     x9, [x11, #WP_LAYER]
        cbz     x9, 2f
        add     x14, x11, #WP_ENDS
        ldar    x14, [x14]
        and     x15, x14, #0xFFFF
        ubfx    x16, x14, #16, #16
        cmp     x15, x16
        b.hs    2f                              // (none left, or no list yet)
        ldr     x17, [x11, #WP_GRP]
        add     x17, x17, x16, lsl #3
        ldrh    w17, [x17, #-4]                 // the last one's pairs
        cmp     w17, #WV_FEW
        b.hi    2f
        lsr     x14, x14, #32
        cbz     x12, 11f
        sub     w15, w14, w13
        tbz     w15, #31, 2f
11:     mov     x12, x11
        mov     x13, x14
2:      add     x11, x11, #WP_SZ
        subs    x10, x10, #1
        b.ne    1b
        cbz     x12, 9f
wv_help1:                                       // (x12: the part)
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, wv_now
        str     x12, [x9]
        ldr     x0, [x12, #WP_LAYER]
        sub     x0, x0, #1
        bl      mo_open
        ADR_L   x0, wv_one_item
        ADR_L   x1, tp_n_threads
        ldr     x1, [x1]
        bl      tp_for
        mov     x0, #1
        ldp     x29, x30, [sp], #16
        ret
9:      mov     x0, #0
        ret

// wv_help with wv_hopt 2: when will the GPU be done with each job, as fast as it
// was with the last batches (gd_eta), and when does a pass need it, as long
// after its lists as in the layers before (WV_SPAN)? The oldest that would be late
// and has small groups at its end gets the threads' help; all the others are left
// to the GPU, which is the slower the more the threads read beside it. Before a
// layer of this kind was seen nothing is late.
wv_late:
        stp     x29, x30, [sp, #-16]!
        bl      gd_eta
        ldp     x29, x30, [sp], #16
        mov     x11, x0                         // the end of what it has
        mov     x14, x1                         // ticks a block
        ADR_L   x15, wv_head
        ldr     x15, [x15]
        ADR_L   x16, wv_tail
        ldr     x16, [x16]
1:      cmp     x15, x16
        b.hs    9f
        ADR_L   x9, wv_ring
        and     x12, x15, #(2 * WV_G - 1)
        ldr     x12, [x9, x12, lsl #3]
        add     x9, x12, #WP_ENDS
        ldar    x0, [x9]
        lsr     x9, x0, #32
        cmp     w9, w15                         // (done, and the part has a new job)
        b.ne    3f
        and     x1, x0, #0xFFFF
        ubfx    x2, x0, #16, #16
        cmp     x1, x2
        b.hs    3f
        ldr     x9, [x12, #WP_BLK]
        ldr     w3, [x9, x1, lsl #2]
        ldr     w4, [x9, x2, lsl #2]
        sub     x3, x4, x3                      // its blocks left
        madd    x11, x3, x14, x11               // their end
        ldr     x0, [x12, #WP_LAYER]
        cbz     x0, 3f
        sub     x0, x0, #1
        WV_SPAN x9, x12, x0, x3
        ldr     x9, [x9]
        cbz     x9, 3f
        ldr     x3, [x12, #WP_T0]
        add     x3, x3, x9
        cmp     x11, x3
        b.ls    3f                              // (in time)
        ldr     x9, [x12, #WP_GRP]
        add     x9, x9, x2, lsl #3
        ldrh    w9, [x9, #-4]                   // the last one's pairs
        cmp     w9, #WV_FEW
        b.ls    wv_help1
3:      add     x15, x15, #1
        b       1b
9:      mov     x0, #0
        ret

// void wv_one_item(uint64 i x0): the last group left of wv_now, if it is small
wv_one_item:
        ADR_L   x9, wv_now
        ldr     x9, [x9]
        add     x10, x9, #WP_ENDS
        ldp     x12, x13, [x9, #WP_PAIRS]
1:      ldar    x11, [x10]
        and     x14, x11, #0xFFFF
        ubfx    x15, x11, #16, #16
        cmp     x14, x15
        b.hs    2f
        sub     x15, x15, #1
        ldr     x0, [x13, x15, lsl #3]
        ubfx    x14, x0, #32, #16
        cmp     x14, #WV_FEW
        b.hi    2f
        sub     x14, x11, #0x10000
        mov     x16, x11
        casal   x16, x14, [x10]
        cmp     x16, x11
        b.ne    1b
        stp     x29, x30, [sp, #-32]!
        str     x9, [sp, #16]
        add     x1, x12, w0, uxtw #2
        ldp     x2, x3, [x9, #(WP_JOB + GDJ_Q8)]
        bl      moe_group
        ldr     x9, [sp, #16]
        mov     w10, #-1
        add     x9, x9, #WP_LEFT
        staddl  w10, [x9]
        ldp     x29, x30, [sp], #32
2:      ret

// void wv_bad_item(uint64 i x0): group i of those that the GPU failed to do
wv_bad_item:
        ADR_L   x9, wv_now
        ldr     x9, [x9]
        add     x10, x9, #WP_BADG
        ldr     x0, [x10, x0, lsl #3]
        ldr     x1, [x9, #WP_PAIRS]
        add     x1, x1, w0, uxtw #2
        ldp     x2, x3, [x9, #(WP_JOB + GDJ_Q8)]
        b       moe_group

// void wv_acc_item(uint64 i x0): the outputs of the part's token i into its sum
wv_acc_item:
        ADR_L   x9, wv_now
        ldr     x9, [x9]
        ldr     x9, [x9, #WP_ROW]
        add     x0, x0, x9
        b       moe_acc_item

// void wv_seen_item(uint64 i x0): the part's token i, whose sum the GPU wrote: its
// row out of the caches
wv_seen_item:
        ADR_L   x9, wv_now
        ldr     x9, [x9]
        ldr     x9, [x9, #WP_ROW]
        ADR_L   x10, wv_start
        ldr     x10, [x10]
        sub     x9, x9, x10
        add     x0, x0, x9
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_DIM]
        lsl     x1, x1, #2
        ADR_L   x9, gd_sa
        ldr     x9, [x9]
        madd    x0, x0, x1, x9
        b       gpu_cache_inval

// uint64 wv_span_rows(const part *p x0) -> x0: its first token in the run, x1: its
// tokens. Leaf, x9.
wv_span_rows:
        ldp     x9, x1, [x0, #WP_ROW]
        ADR_L   x0, wv_start
        ldr     x0, [x0]
        sub     x0, x9, x0
        ret

// void wv_base(const float *row x0): q35_shadd_item wrote the shared expert's part
// of a token's sum into its row of buf_mbx: where the GPU may make the sums, into
// its row there too, and out of the caches. Leaf, x0, x9-x12, v0-v3.
wv_base:
        ADR_L   x9, wv_basex
        ldr     x9, [x9]
        cbz     x9, 9f
        add     x9, x0, x9
        ADR_L   x10, g_ctx
        ldr     x10, [x10, #CTX_DIM]
        add     x10, x0, x10, lsl #2
1:      ldp     q0, q1, [x0], #32
        ldp     q2, q3, [x0], #32
        stp     q0, q1, [x9]
        stp     q2, q3, [x9, #32]
        dc      cvac, x9
        add     x9, x9, #64
        cmp     x0, x10
        b.lo    1b
        dsb     sy
9:      ret

// uint64 wv_ready(uint64 pos x0) -> x0: 0 when wv_in would wait at a pass from
// token pos on: a part begins there whose experts of the layer before still run.
// Leaf, x9-x14.
wv_ready:
        ADR_L   x9, wv_cur
        ldr     x9, [x9, #8]
        cbz     x9, 8f
        ADR_L   x9, wv_np
        ldr     x9, [x9]
        ADR_L   x10, wv_pos
        ADR_L   x12, wv_parts
        mov     x13, #WP_SZ
1:      ldr     x11, [x10], #8
        cmp     x11, x0
        b.eq    2f
        add     x12, x12, x13
        subs    x9, x9, #1
        b.ne    1b
8:      mov     x0, #1
        ret
2:      ldr     x9, [x12, #WP_LAYER]
        cbz     x9, 8b
        ADR_L   x9, wv_todo                     // (its list is still to make)
        ldp     x9, x14, [x9]
        cmp     x9, #0
        ccmp    x14, x12, #0, ne
        b.eq    3f
        add     x9, x12, #WP_LEFT
        ldar    w9, [x9]
        cbz     w9, 8b
3:      mov     x0, #0
        ret

// void wv_out(uint64 layer x0, uint64 pos x1): a pass that ends before token pos
// is over in a layer with wv_cur, the choices of its tokens and their experts'
// input are there, and nothing else reads that: when it was a part's last one,
// its list is to be made (wv_chunk)
wv_out:
        ADR_L   x9, wv_np
        ldr     x9, [x9]
        ADR_L   x10, wv_pos
        ADR_L   x12, wv_parts
        mov     x13, #WP_SZ
1:      ldr     x11, [x10, #8]!
        cmp     x11, x1
        b.eq    2f
        add     x12, x12, x13
        subs    x9, x9, #1
        b.ne    1b
        ret
2:      stp     x29, x30, [sp, #-32]!
        stp     x0, x12, [sp, #16]
3:      bl      wv_chunk                        // (the part before it)
        cbnz    x0, 3b
        ldp     x0, x12, [sp, #16]
        add     x0, x0, #1
        str     x0, [x12, #WP_LAYER]
        ADR_L   x9, wv_todo
        mov     x10, #1
        stp     x10, x12, [x9]
        ldp     x29, x30, [sp], #32
        ret

// uint64 wv_chunk(void) -> x0: 1 when it did a part of what the last wv_out left
// to do, 0: there was nothing: the tokens' rows quantized by the pool, then the
// list (npu.s: npu_mm_end, while the NPU has a matmul)
wv_chunk:
        ADR_L   x9, wv_todo
        ldp     x10, x11, [x9]
        cbz     x10, 9f
        stp     x29, x30, [sp, #-16]!
        cmp     x10, #1
        b.ne    1f
        mov     x10, #2
        str     x10, [x9]
        ADR_L   x9, nx_hf                       // (none of them is the NPU's)
        str     xzr, [x9]
        ldp     x10, x1, [x11, #WP_ROW]
        ADR_L   x9, me_q0
        str     x10, [x9]
        ADR_L   x0, me_rest_item
        bl      tp_for
        b       2f
1:      str     xzr, [x9]
        mov     x0, x11
        bl      wv_build
2:      mov     x0, #1
        ldp     x29, x30, [sp], #16
        ret
9:      mov     x0, #0
        ret

// void wv_build(part *p x0): its pairs by expert, in groups of WV_B and what is
// left of each expert. An expert's groups stay together. Buckets go from
// most pairs to fewest (count / 8, capped at WV_K - 1), experts by index
// within a bucket. The GPU and the threads can then take groups.
wv_build:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_N_EXP]
        ldr     x11, [x9, #CTX_N_USED]
        ldr     x12, [x9, #CTX_BUF_MSEL]
        ldp     x13, x14, [x19, #WP_ROW]
        add     x12, x12, x13, lsl #6           // the part's choices
        ADR_L   x15, wv_start
        ldr     x15, [x15]
        sub     x13, x13, x15                   // its first token in the run
        ADR_L   x15, wv_cnt
        ADR_L   x16, wv_beg
        ldp     x17, x20, [x19, #WP_PAIRS]
        mov     x0, #0
1:      str     wzr, [x15, x0, lsl #2]
        add     x0, x0, #1
        cmp     x0, x10
        b.lo    1b
        mov     x0, #0                          // how many pairs each has
2:      add     x1, x12, x0, lsl #6
        mov     x2, #0
3:      ldr     w3, [x1, x2, lsl #2]
        ldr     w4, [x15, x3, lsl #2]
        add     w4, w4, #1
        str     w4, [x15, x3, lsl #2]
        add     x2, x2, #1
        cmp     x2, x11
        b.lo    3b
        add     x0, x0, #1
        cmp     x0, x14
        b.lo    2b
        mov     w5, #0                          // where they begin
        mov     x0, #0
4:      str     w5, [x16, x0, lsl #2]
        ldr     w4, [x15, x0, lsl #2]
        add     w5, w5, w4
        add     x0, x0, #1
        cmp     x0, x10
        b.lo    4b
        mov     x0, #0                          // they, tokens in order
5:      add     x1, x12, x0, lsl #6
        add     x6, x13, x0
        lsl     x6, x6, #4
        mov     x2, #0
6:      ldr     w3, [x1, x2, lsl #2]
        ldr     w4, [x16, x3, lsl #2]
        add     w7, w6, w2                      // t << 4 | j
        str     w7, [x17, x4, lsl #2]
        add     w4, w4, #1
        str     w4, [x16, x3, lsl #2]
        add     x2, x2, #1
        cmp     x2, x11
        b.lo    6b
        add     x0, x0, #1
        cmp     x0, x14
        b.lo    5b
        ADR_L   x7, wv_first                    // the groups of the experts of each
        mov     x0, #0                          // size, then where they begin
7:      str     wzr, [x7, x0, lsl #2]
        add     x0, x0, #1
        cmp     x0, #WV_K
        b.lo    7b
        mov     x9, #(WV_K - 1)
        mov     x0, #0
8:      ldr     w1, [x15, x0, lsl #2]
        lsr     w4, w1, #3
        cmp     x4, x9
        csel    x4, x4, x9, ls
        add     w2, w1, #(WV_B - 1)
        lsr     w2, w2, #5
        ldr     w3, [x7, x4, lsl #2]
        add     w3, w3, w2
        str     w3, [x7, x4, lsl #2]
        add     x0, x0, #1
        cmp     x0, x10
        b.lo    8b
        mov     w21, #0
        mov     x0, #WV_K
10:     sub     x0, x0, #1
        ldr     w2, [x7, x0, lsl #2]
        str     w21, [x7, x0, lsl #2]
        add     w21, w21, w2                    // all of them
        cbnz    x0, 10b
        mov     x0, #0                          // expert
11:     ldr     w1, [x15, x0, lsl #2]
        cbz     w1, 13f
        ldr     w2, [x16, x0, lsl #2]
        sub     w2, w2, w1                      // its first pair
        lsr     w6, w1, #3
        cmp     x6, x9
        csel    x6, x6, x9, ls
        ldr     w4, [x7, x6, lsl #2]
        mov     w5, #WV_B
12:     cmp     w1, #WV_B
        csel    w3, w1, w5, ls
        orr     x8, x2, x3, lsl #32
        orr     x8, x8, x0, lsl #48
        str     x8, [x20, x4, lsl #3]
        add     w4, w4, #1
        add     w2, w2, w3
        subs    w1, w1, w3
        b.ne    12b
        str     w4, [x7, x6, lsl #2]
13:     add     x0, x0, #1
        cmp     x0, x10
        b.lo    11b
        ldr     x1, [x19, #WP_BLK]              // the blocks before each, for wv_late
        mov     w2, #0
        mov     x0, #0
15:     str     w2, [x1, x0, lsl #2]
        cmp     w0, w21
        b.hs    16f
        ldr     x3, [x20, x0, lsl #3]
        ubfx    x3, x3, #32, #16
        add     w3, w3, #7
        add     w2, w2, w3, lsr #3
        add     x0, x0, #1
        b       15b
16:
        ldr     x0, [x19, #WP_LAYER]            // where its rows are
        sub     x0, x0, #1
        bl      mo_open
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        ADR_L   x11, wv_start
        ldr     x11, [x11]
        add     x12, x10, x10, lsr #2           // bytes of a quantized row
        ldr     x3, [x9, #CTX_BUF_MQ8]
        madd    x3, x12, x11, x3
        ldr     x12, [x9, #CTX_N_USED]
        ldr     x5, [x19, #WP_N]
        mul     x5, x5, x12                     // pairs
        mul     x12, x12, x10
        mul     x12, x12, x11
        ldr     x4, [x9, #CTX_BUF_MY]
        add     x4, x4, x12, lsl #2
        add     x0, x19, #WP_JOB
        ldr     x1, [x19, #WP_LAYER]
        sub     x1, x1, #1
        ldr     x2, [x19, #WP_PAIRS]
        ADR_L   x6, wv_parts
        cmp     x6, x19
        cset    x6, eq
        bl      gd_wjob
        stp     x0, xzr, [x19, #WP_GPU]
        mov     x22, x0
        ldr     x9, [x19, #WP_Y0]
        str     x9, [x19, #WP_YN]
        str     w21, [x19, #WP_LEFT]
        stp     x21, xzr, [x19, #WP_NG]
        ADR_L   x9, gd_sl                       // the weights of its choices, for
        ldr     x9, [x9]                        // the GPU's sums (the rows of the
        cbz     x9, 18f                         // outputs: gd_fill)
        ldp     x10, x11, [x19, #WP_ROW]
        ADR_L   x12, g_ctx
        ldr     x13, [x12, #CTX_MAX_SEQ]
        add     x13, x13, x10
        ldr     x12, [x12, #CTX_BUF_MSEL]
        add     x12, x12, x13, lsl #6
        ADR_L   x13, wv_start
        ldr     x13, [x13]
        sub     x10, x10, x13
        add     x9, x9, x10, lsl #6
17:     ldp     q0, q1, [x12], #64
        stp     q0, q1, [x9, #32]
        add     x9, x9, #64
        subs    x11, x11, #1
        b.ne    17b
18:     mrs     x9, cntvct_el0
        str     x9, [x19, #WP_T0]
        ADR_L   x9, wv_tail
        ldr     x10, [x9]
        lsl     x11, x10, #32                   // the job's number
        orr     x11, x11, x21, lsl #16
        add     x12, x19, #WP_ENDS
        stlr    x11, [x12]                      // after all that a claim needs
        ADR_L   x12, wv_ring
        and     x11, x10, #(2 * WV_G - 1)
        str     x19, [x12, x11, lsl #3]
        add     x10, x10, #1
        stlr    x10, [x9]
        cbz     x22, 14f
        bl      gd_kick
14:     ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .if     WP_NBAD != WP_GPU + 8 || WP_GRP != WP_PAIRS + 8 || (WV_G & (WV_G - 1)) != 0
        .error  "wv_build: a part"
        .endif

// uint64 wv_take(uint64 *groups x0, uint64 blocks x1) -> x0: how many groups it
// took for the GPU's thread, the only one that may ask, 0: none; x1: their pairs,
// x2: their blocks of 8 slots, as many as fit into `blocks` and the part's rows of
// gd_y, x3: the first of these, x4: the part's job, x5: the part, if these are the
// last of its groups and the GPU had all the others, and there is a kernel for the
// sums, or 0. Of the oldest part that has some. Leaf, x5-x17.
wv_take:
1:      ADR_L   x5, wv_head
        ldr     x6, [x5]
        ADR_L   x7, wv_tail
        ldar    x7, [x7]
        cmp     x6, x7
        b.hs    8f
        ADR_L   x7, wv_ring
        and     x8, x6, #(2 * WV_G - 1)
        ldr     x4, [x7, x8, lsl #3]
        add     x7, x4, #WP_ENDS
        ldar    x9, [x7]
        lsr     x10, x9, #32
        cmp     w10, w6                         // (done, and the part has a new job)
        b.ne    7f
        and     x10, x9, #0xFFFF
        ubfx    x11, x9, #16, #16
        cmp     x10, x11
        b.hs    7f
        ldr     x12, [x4, #WP_GPU]
        cbz     x12, 7f
        ldp     x3, x12, [x4, #WP_YN]
        sub     x12, x12, x3
        lsr     x12, x12, #3
        cmp     x12, x1
        csel    x12, x12, x1, lo
        ldr     x13, [x4, #WP_GRP]
        mov     x14, x10
        mov     x2, #0
2:      cmp     x14, x11
        b.hs    3f
        ldr     x17, [x13, x14, lsl #3]
        ubfx    x17, x17, #32, #16
        add     x17, x17, #7
        add     x17, x2, x17, lsr #3
        cmp     x17, x12
        b.hi    3f
        mov     x2, x17
        add     x14, x14, #1
        b       2b
3:      subs    x15, x14, x10
        b.eq    7f                              // no room: the threads'
        add     x16, x9, x15
        mov     x17, x9
        casal   x17, x16, [x7]
        cmp     x17, x9
        b.ne    1b
        add     x9, x3, x2, lsl #3
        str     x9, [x4, #WP_YN]
        mov     x9, x0
        mov     x1, #0
4:      ldr     x17, [x13, x10, lsl #3]
        str     x17, [x9], #8
        ubfx    x17, x17, #32, #16
        add     x1, x1, x17
        add     x10, x10, #1
        cmp     x10, x14
        b.lo    4b
        mov     x0, x15
        ADR_L   x5, gd_sa
        ldr     x5, [x5]
        ldr     x6, [x4, #WP_NG]
        cmp     x14, x6                         // (the end was never moved)
        ccmp    x5, #0, #4, eq
        csel    x5, x4, xzr, ne
        ret
7:      add     x6, x6, #1                      // nothing left of it
        str     x6, [x5]
        b       1b
8:      mov     x0, #0
        ret
        .if     WP_Y1 != WP_YN + 8 || WP_JOB != 0
        .error  "wv_take: a part"
        .endif

// void wv_took(part *p x0, uint64 groups x1, uint64 sum x2): so many of wv_take's
// are done, their outputs where gd_src says; sum != 0: and all of the part's sums in
// gd_sa. Leaf, x9.
wv_took:
        cbz     x2, 1f
        mov     x9, #1
        str     x9, [x0, #WP_SUM]
1:      neg     w9, w1
        add     x0, x0, #WP_LEFT
        staddl  w9, [x0]
        ret

// void wv_fail(part *p x0, const uint64 *groups x1, uint64 n x2): they are not:
// the threads' (wv_in). Leaf, x3-x10.
wv_fail:
        ldr     x3, [x0, #WP_NBAD]
        add     x4, x0, #WP_BADG
        mov     x5, x2
1:      ldr     x6, [x1], #8
        str     x6, [x4, x3, lsl #3]
        add     x3, x3, #1
        subs    x5, x5, #1
        b.ne    1b
        str     x3, [x0, #WP_NBAD]
        mov     x1, x2
        mov     x2, #0
        b       wv_took

        .data
        .balign 8
wv_from: .quad  WV_LONG                         // --wave-from: --wave auto's long prompts
                                                // have so many tokens to run at least
        .bss
        .balign 64
wv_parts: .skip WV_G * WP_SZ
wv_head: .skip  64                              // the GPU's thread's: the job that it is
wv_tail: .skip  64                              // at; how many there were
wv_ring: .skip  8 * 2 * WV_G                    // the parts of the last ones
wv_now: .skip   8                               // the part of wv_item
wv_todo: .skip  16                              // 1: a part's rows to quantize, 2: its
                                                // list to make; the part
wv_opt: .skip   8                               // --wave
wv_hopt: .skip  8                               // 1: wv_help, 2: of late jobs alone
wv_auto: .skip  8                               // 1: --wave auto
wv_most: .skip  8                               // fl_most as fl_init left it
wv_span: .skip  8 * 4 * WV_G                    // WV_SPAN: ticks, 0: not known yet
wv_np:  .skip   8                               // the prompt's parts, 0: none
        .global gd_iq_on, wv_iq_no
gd_iq_on: .skip 8                               // 1: this run's IQ4_XS experts on the GPU too
wv_iq_no: .skip 8                               // a request's flag bit 25: not they
wv_cur: .skip   16                              // 1: the layer's experts in parts, those
                                                // of the layer before it
wv_start: .skip 8                               // the prompt's first token
wv_sumx: .skip  8                               // from a row of buf_mbx to where the sum
                                                // of the part at its next layer is
wv_basex: .skip 8                               // != 0: to where the GPU has what the
                                                // layer's sums begin with
wv_pos: .skip   8 * (WV_G + 1)                  // the parts' first tokens, the end
wv_cnt: .skip   4 * MOE_MAX_EXP
wv_beg: .skip   4 * MOE_MAX_EXP
wv_first: .skip 4 * WV_K
        .balign 64
wv_pairs: .skip 4 * MOE_MAX_USED * RUN_MAX
wv_grps: .skip  8 * (MOE_MAX_USED * RUN_MAX / WV_B + WV_G * MOE_MAX_EXP)
wv_blk: .skip   4 * (MOE_MAX_USED * RUN_MAX / WV_B + WV_G * MOE_MAX_EXP + WV_G)
