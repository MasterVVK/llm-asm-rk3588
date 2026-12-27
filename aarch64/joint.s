// ============================================================================
// joint.s — --serve: several answers at once, a token of each in one pass (v7)
//
// A pass of the trunk over a few tokens costs little more than over one: most of
// its time reads weights, and those of the matrices are read once for all of them,
// whichever text a token belongs to. --mtp-spec uses that within one answer (its
// drafts); here the rows of a pass are the next tokens of up to JN_MAX answers.
//
// A request with flags bit SRV_JOIN has its prompt read as any other. Then its
// answer gets a record (LN_*): the rows of its talk's caches, a copy of the state
// after the prompt, its settings and its text's words so far (sample.s, script.s).
// Between two requests, while none waits on stdin, jn_step runs a pass for all the
// answers under way: q35_prefill with jn_on rows, in which only what reads a state
// (the attention, DeltaNet's convolution and heads, PLE's ring) goes from one
// answer to the next (q35.s: jn_first; q4.s: q4_pf_plej). Every row gets the bits
// that it gets alone, so an answer does not depend on who else is served.
//
// So many answers as jn_dtab says have drafts too (--mtp-spec), of a pass's rows those that
// the answers' own tokens leave: an answer's drafts follow its token, in rows of
// their own. What --mtp-spec keeps of a pass (main.s: the drafts taken owe
// DeltaNet's states, the histories after each draft, the rings' slots that refused
// ones wrote over) each answer has for itself, and so the entries of its MTP block.
// The talk of an answer under way is busy (TK_BUSY): no
// prompt is run in its place and it is not given up. When the answer ends the talk
// has the state after its prompt, as if the answer had been taken back: a prompt that
// goes on from the answer reads it again.
//
// An answer under way in the ordinary way, with its drafts, goes on here after a 'J'
// on stdin: the state after its tokens is as good as the one after a prompt.
//
// Frames beside main.s's: 0xfffffffb, the talk's number: the next frame, a token's
// or an end, is that answer's; 0xfffffffa, the talk's number, the prompt's tokens and
// those of them that were not run: the prompt is read, the answer begins. On stdin
// between two requests the byte 'X' and a u32: that talk's answer stops there (0:
// all of them).
// ============================================================================
        .include "constants.s"

        .text
        .global jn_on, jn_na, jn_al, jn_rt, jn_n, jn_l, jn_join, jn_step, jn_stop, jn_in, jn_out, jn_can

// Test builds only: fail the Nth anonymous mapping of this file once.
        .ifdef JN_FAIL_MAP
        .pushsection .data
        .balign 8
jn_maps_left: .quad JN_FAIL_MAP
        .popsection
jn_map:
        ADR_L   x9, jn_maps_left
        ldr     x10, [x9]
        subs    x10, x10, #1
        str     x10, [x9]
        b.ne    sys_mmap_anon
        mov     x0, #-12
        ret
        .endif

        .macro JN_MAP_ANON
        .ifdef JN_FAIL_MAP
        bl      jn_map
        .else
        bl      sys_mmap_anon
        .endif
        .endm

// jn_can() -> x0: a prepared record, or 0 to ignore 'J' and keep going.
jn_can:
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_IS_Q4]
        ADR_L   x10, tk_n
        ldr     x10, [x10]
        ADR_L   x11, jn_n
        ldr     x11, [x11]
        cmp     x9, #0
        ccmp    x10, #0, #4, ne
        ccmp    x11, #JN_MAX, #2, ne
        b.lo    jn_prepare
        mov     x0, #0
        ret

// Only the server thread takes records. Between 'J' and srv_join it
// cannot start another answer, so both calls find the same free record.
// LN_NO stays zero until join. Even if only LN_ST succeeded, reuse it
// on the next attempt. These bounded caches live until exit_group.
jn_prepare:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, jn_rec
        mov     x9, #JN_MAX
1:      ldr     x10, [x19, #LN_NO]
        cbz     x10, 2f
        add     x19, x19, #LN_SZ
        subs    x9, x9, #1
        b.ne    1b
        mov     x0, #0
        b       9f
2:      ldr     x9, [x19, #LN_ST]               // its state's place, once
        cbnz    x9, 3f
        bl      q35_snap_bytes
        add     x20, x0, #63
        and     x20, x20, #~63
        add     x0, x20, #SCR_SEENSZ
        JN_MAP_ANON
        cmn     x0, #4096
        mov     x9, x0
        mov     x0, #0
        b.hi    9f
        add     x10, x9, x20
        str     x9, [x19, #LN_ST]
        str     x10, [x19, #LN_SEEN]
3:      ADR_L   x9, jn_mh                       // the streams of a pass's rows, once
        ldr     x9, [x9]
        cbnz    x9, 4f
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_DIM]
        lsl     x0, x0, #4
        mov     x10, #JN_MAX
        mul     x0, x0, x10
        JN_MAP_ANON
        cmn     x0, #4096
        mov     x9, x0
        mov     x0, #0
        b.hi    9f
        ADR_L   x10, jn_mh
        str     x9, [x10]
4:      mov     x0, x19
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 jn_join(uint64 n x0, uint64 token x1, uint64 most x2, const uint64 *t x3,
// uint64 kept x4, uint64 npu x5, uint64 out x6, uint64 pos x7) -> x0: the prompt of
// n tokens is read and the token of position pos chosen, the first of its answer
// (out: 0) or the last one of the `out` that are out: the answer goes on here, with
// at most `most` tokens (t: the ns of its start and of its prompt's end). The state
// in place is the one before that token. 0: no place, or no memory for its state
jn_join:
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x0, x1, [sp, #48]
        stp     x2, x3, [sp, #64]
        stp     x4, x5, [sp, #80]
        stp     x6, x7, [sp, #96]
        bl      jn_prepare
        cbz     x0, 9f
        mov     x19, x0
        mov     x0, #0                          // the state
        ldr     x1, [x19, #LN_ST]
        bl      q35_snap
        ADR_L   x20, tk_here
        ldp     x9, x10, [x20, #TK_K]
        stp     x9, x10, [x19, #LN_K]
        ldr     x9, [x20, #TK_QK]
        str     x9, [x19, #LN_QK]
        ldr     x9, [x20, #TK_TOKS]
        str     x9, [x19, #LN_TOKS]
        ADR_L   x21, tk_cur
        ldr     x21, [x21]
        str     x21, [x19, #LN_REC]
        ldr     x9, [sp, #48]                   // what it may take: its tokens, and
        ldr     x10, [sp, #64]                  // that state
        add     x9, x9, x10
        ADR_L   x10, g_ctx
        ldr     x10, [x10, #CTX_MAX_SEQ]
        cmp     x9, x10
        csel    x9, x9, x10, lo
        ADR_L   x10, tk_cost
        ldr     x10, [x10, #8]
        add     x9, x9, x10
        str     x9, [x20, #TK_BUSY]
        str     x9, [x21, #TK_BUSY]
        str     xzr, [x20, #TK_LIVE]
        ldr     x9, [sp, #48]
        str     x9, [x19, #LN_N]
        ldp     x9, x10, [sp, #96]
        str     x9, [x19, #LN_GEN]
        str     x10, [x19, #LN_P]
        ldp     x9, x10, [sp, #64]
        str     x9, [x19, #LN_MOST]
        ldp     x9, x10, [x10]
        stp     x9, x10, [x19, #LN_T0]
        ldp     x9, x10, [sp, #80]
        str     x9, [x19, #LN_KEPT]
        str     x10, [x19, #LN_NPU]
        ADR_L   x9, sure_on                     // main.s: SURE_ON, with heads.s's file
        ldr     x9, [x9]
        ADR_L   x10, hq_map
        ldr     x10, [x10]
        ADR_L   x11, sure_off
        ldr     x11, [x11]
        ADR_L   x12, smp_whole
        ldr     x12, [x12]
        orr     x11, x11, x12
        cmp     x9, #0
        ccmp    x10, #0, #4, ne
        ccmp    x11, #0, #0, ne
        cset    x9, ne
        str     x9, [x19, #LN_FULL]
        ADR_L   x9, smp_text                    // its text from now on
        ldr     x10, [x19, #LN_TOKS]
        str     x10, [x9]
        ADR_L   x0, scr_seen0
        ldr     x2, [x19, #LN_SEEN]
        mov     x1, #SCR_SEENSZ
        ADR_L   x9, scr_fl                      // (0: no --keep-script)
        ldr     x9, [x9]
        cbz     x9, 5f
        bl      snp_copy
5:      mov     x0, x19
        bl      jn_out
        ldr     x9, [x20, #TK_NO]
        str     x9, [x19, #LN_NO]
        ADR_L   x10, jn_n
        ldr     x11, [x10]
        add     x11, x11, #1
        str     x11, [x10]
        ADR_L   x1, jn_fr                       // "the answer begins"
        mov     w10, #-6
        stp     w10, w9, [x1]
        ldr     x9, [x19, #LN_N]
        ldr     x10, [x19, #LN_KEPT]
        stp     w9, w10, [x1, #8]
        mov     x0, #1
        mov     x2, #16
        bl      sys_write_all
        ldr     x9, [sp, #56]
        str     x9, [x19, #LN_NEXT]
        mov     x0, x19
        ldr     x9, [sp, #96]
        cbnz    x9, 6f
        bl      jn_give
        b       7f
6:      bl      jn_ask                          // (it is out)
7:      str     xzr, [x19, #LN_MT]              // its drafts
        str     xzr, [x19, #LN_ND]
        str     xzr, [x19, #LN_PEND]
        str     xzr, [x19, #LN_HSRC]
        ldr     x9, [x19, #LN_NO]
        cbz     x9, 8f                          // (over already)
        ADR_L   x9, spec_mtp
        ldr     x9, [x9]
        ldr     x10, [x19, #LN_FULL]
        cmp     x9, #0
        ccmp    x10, #0, #0, ne
        b.ne    8f
        mov     x0, x19
        bl      jn_room
        cbz     x0, 8f
        bl      spec_bufs
        cbz     x0, 8f
        bl      spec_setup
        mov     x9, #1
        str     x9, [x19, #LN_MT]
        ldr     x0, [x19, #LN_P]                // the entries of its text but the last
        bl      srv_entries                     // one's
        ldr     x9, [x19, #LN_P]
        sub     x9, x9, #1
        str     x9, [x19, #LN_E]
        str     x9, [x19, #LN_E0]
        str     xzr, [x19, #LN_CST]
        ADR_L   x10, g_ctx                      // its streams
        ldr     x11, [x10, #CTX_DIM]
        lsl     x2, x11, #4
        ldr     x1, [x10, #CTX_BUF_MH]
        madd    x1, x9, x2, x1
        ldr     x0, [x19, #LN_MH]
        bl      mtp_copy
        ADR_L   x9, qsa_ring                    // the raw keys of its MTP block
        ldr     x1, [x9]
        cbz     x1, 71f
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_N_LAYERS]
        add     x1, x1, x9, lsl #12
        ldr     x0, [x19, #LN_MR]
        mov     x2, #4096
        bl      mtp_copy
71:     ADR_L   x9, jn_left                     // (jn_step leaves out what is too
        mov     x10, #JN_DMAX                   // much for the next pass)
        str     x10, [x9]
        mov     x0, x19
        bl      jn_draft
8:      mov     x0, #1
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// jn_ask(const answer *l x0): the n-gram rows of its token at LN_P, asked for
jn_ask:
        ldp     x9, x10, [x0, #LN_TOKS]
        add     x9, x9, x10, lsl #2
        ldr     w0, [x9]
        mov     w1, w0
        cbz     x10, 1f
        ldur    w1, [x9, #-4]
1:      mov     w2, w1
        cmp     x10, #2
        b.lo    2f
        ldur    w2, [x9, #-8]
2:      b       q4_ple_ask

// jn_in(answer *l x0), jn_out(answer *l x0): its settings and what is known of its
// text into sample.s's and script.s's places, and back. Leaf, x9-x12, v0, v1.
jn_in:
        ldr     x9, [x0, #LN_SEEN]
        ADR_L   x10, scr_seen
        str     x9, [x10]
        add     x9, x0, #LN_SMP
        ADR_L   x10, smp_cfg
        mov     x11, #LN_SMPSZ
        mov     x12, x30
        bl      jn_mv
        ADR_L   x10, scr_act
        mov     x11, #LN_SCRSZ
        mov     x30, x12
        b       jn_mv
jn_out:
        ADR_L   x9, smp_cfg
        add     x10, x0, #LN_SMP
        mov     x11, #LN_SMPSZ
        mov     x12, x30
        bl      jn_mv
        ADR_L   x9, scr_act
        mov     x11, #LN_SCRSZ
        bl      jn_mv
        mov     x30, x12
        ADR_L   x9, scr_seen0
        ADR_L   x10, scr_seen
        str     x9, [x10]
        ret
jn_mv:                                          // x11 bytes (a multiple of 16) from
        ldr     q0, [x9], #16                   // x9 to x10, both on
        str     q0, [x10], #16
        subs    x11, x11, #16
        b.ne    jn_mv
        ret
        .if     (LN_SMPSZ | LN_SCRSZ | LN_SZ | LN_SMP) & 15 || LN_SCR != LN_SMP + LN_SMPSZ
        .error  "jn_mv: multiples of 16"
        .endif

// jn_talk(const answer *l x0) -> x0: its talk's record as it is now. Leaf, x9, x10.
jn_talk:
        ldr     x0, [x0, #LN_REC]
        ADR_L   x9, tk_cur
        ldr     x9, [x9]
        ADR_L   x10, tk_here
        cmp     x9, x0
        csel    x0, x10, x0, eq
        ret

// jn_tag(const answer *l x0): the next frame is its
jn_tag:
        mov     w9, #-5
        ldr     x10, [x0, #LN_NO]
        ADR_L   x1, jn_fr
        stp     w9, w10, [x1]
        mov     x0, #1
        mov     x2, #8
        b       sys_write_all

// void jn_give(answer *l x0): its token LN_NEXT, of position LN_P, goes out and into
// its text; the answer ends as main.s's decode does: at an end token (which does not go
// out), after LN_MOST tokens, with the cache full
jn_give:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        ADR_L   x9, g_ctx
        ldr     x20, [x19, #LN_NEXT]
        mov     x1, #0
        ldr     x10, [x9, #CTX_EOS_1]
        ldr     x11, [x9, #CTX_EOS_2]
        cmp     x20, x10
        ccmp    x20, x11, #4, ne
        b.eq    8f
        ldp     x9, x10, [x19, #LN_TOKS]        // (and LN_P)
        mov     x1, #2
        cmp     x10, #MAX_PROMPT_TOKENS
        b.hs    8f
        str     w20, [x9, x10, lsl #2]
        ldr     x9, [x19, #LN_GEN]
        add     x9, x9, #1
        str     x9, [x19, #LN_GEN]
        mov     x0, x19
        bl      jn_talk
        ldp     x9, x10, [x19, #LN_N]
        add     x9, x9, x10
        str     x9, [x0, #TK_ALL]
        mov     x0, x19
        bl      jn_tag
        mov     w0, w20
        bl      srv_emit
        ldp     x9, x10, [x19, #LN_GEN]         // (and LN_MOST)
        mov     x1, #1
        cmp     x9, x10
        b.hs    8f
        ldp     x9, x10, [x19, #LN_TOKS]
        ADR_L   x11, g_ctx
        ldr     x11, [x11, #CTX_MAX_SEQ]
        mov     x1, #2
        cmp     x10, x11
        b.hs    8f
        mov     x0, x19
        bl      jn_ask
        b       9f
8:      mov     x0, x19
        bl      jn_end
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .if     LN_GEN != LN_N + 8 || LN_MOST != LN_GEN + 8
        .error  "jn_give: pairs"
        .endif

// void jn_end(answer *l x0, uint64 stop x1): it is over: main.s's end frame, its
// talk free again
jn_end:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        bl      jn_talk
        str     xzr, [x0, #TK_BUSY]
        ldr     x9, [x19, #LN_REC]
        str     xzr, [x9, #TK_BUSY]
        mov     x0, x19
        bl      jn_tag
        bl      talk_held
        ADR_L   x9, jn_fr
        stp     w0, w1, [x9, #40]
        stp     w2, w3, [x9, #48]
        mov     w10, #-1
        stp     w10, w20, [x9]
        ldp     x10, x11, [x19, #LN_N]
        stp     w10, w11, [x9, #8]
        ldr     x10, [x19, #LN_NO]
        ldr     x11, [x19, #LN_NPU]
        orr     x10, x11, x10, lsl #8
        ldr     x11, [x19, #LN_KEPT]
        stp     w10, w11, [x9, #32]
        bl      sys_clock_ns
        ldp     x10, x11, [x19, #LN_T0]
        sub     x10, x11, x10
        sub     x11, x0, x11
        ADR_L   x1, jn_fr
        stp     x10, x11, [x1, #16]
        mov     x0, #1
        mov     x2, #56
        bl      sys_write_all
        str     xzr, [x19, #LN_NO]
        ADR_L   x9, jn_n
        ldr     x10, [x9]
        subs    x10, x10, #1
        str     x10, [x9]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void jn_stop(uint32 number w0): that talk's answer ends (0: all), stop 3
jn_stop:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     w20, w0
        ADR_L   x19, jn_rec
        mov     x21, #JN_MAX
1:      ldr     x9, [x19, #LN_NO]
        cbz     x9, 2f
        cmp     x20, #0
        ccmp    x9, x20, #4, ne
        b.ne    2f
        mov     x0, x19
        mov     x1, #3
        bl      jn_end
2:      add     x19, x19, #LN_SZ
        subs    x21, x21, #1
        b.ne    1b
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 jn_room(answer *l x0) -> x0: 1: there is what its drafts need (once): the
// sets of slots for the convolution's history (as spec_dn; only that part of a set
// is written), the records of a pass's drafts, the rings' slots, its streams
jn_room:
        ldr     x9, [x0, #LN_RB]
        cbnz    x9, 1f
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0
        ADR_L   x23, g_ctx
        ADR_L   x9, g_dn_bytes
        ldr     x20, [x9]
        bl      dnr_bytes
        ldr     x9, [x23, #CTX_N_LAYERS]
        mul     x21, x0, x9
        mov     x10, #SPEC_BMAX
        mul     x21, x21, x10                   // the records' bytes
        ldr     x10, [x23, #CTX_DIM]
        lsl     x10, x10, #4                    // a row of streams
        add     x22, x10, x9, lsl #9            // a position's slots
        mov     x11, #JN_MHN
        mul     x0, x10, x11
        mov     x11, #JN_DMAX
        madd    x0, x22, x11, x0
        madd    x0, x20, x11, x0
        add     x0, x0, x21
        add     x0, x0, #4096                   // (the MTP block's ring)
        JN_MAP_ANON
        cmn     x0, #4096
        mov     x9, x0
        mov     x0, #0
        b.hi    9f
        ldr     x10, [x19, #LN_ST]              // (its own once, as these)
        sub     x11, x9, x10                    // from its state's place
        .set    jn_o, 0
        .rept   JN_DMAX
        str     x11, [x19, #(LN_DLT + jn_o)]
        add     x11, x11, x20
        add     x9, x9, x20
        .set    jn_o, jn_o + 8
        .endr
        str     x9, [x19, #LN_RB]
        add     x9, x9, x21
        str     x9, [x19, #LN_SL]
        mov     x11, #JN_DMAX
        madd    x9, x22, x11, x9
        str     x9, [x19, #LN_MH]
        ldr     x10, [x23, #CTX_DIM]
        lsl     x10, x10, #4
        mov     x11, #JN_MHN
        madd    x9, x10, x11, x9
        str     x9, [x19, #LN_MR]
        mov     x0, #1
9:      ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
1:      mov     x0, #1
        ret

        .macro  JN_SLOT                         // x6 bytes at x7, to or (x2) from x16
        cbnz    x2, 71f
70:     ldp     q0, q1, [x7], #32
        stp     q0, q1, [x16], #32
        subs    x6, x6, #32
        b.ne    70b
        b       72f
71:     ldp     q0, q1, [x16], #32
        stp     q0, q1, [x7], #32
        subs    x6, x6, #32
        b.ne    71b
72:
        .endm

// void jn_slots(const answer *l x0, uint64 t x1, uint64 back x2): the slots of its
// rings (QSA's raw keys of each layer, PLE's history: q35_snap_slots) that the drafts
// t .. LN_ND of the pass (from 1 on) write over, at LN_P + t: kept (back: 0), or put
// back after they were refused. Leaf, x3-x17, v0, v1
jn_slots:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_N_LAYERS]
        ldr     x11, [x9, #CTX_DIM]
        lsl     x11, x11, #4                    // a slot of PLE's
        add     x12, x11, x10, lsl #9
        ldr     x13, [x0, #LN_ST]
        ADR_L   x14, g_dn_bytes
        ldr     x14, [x14]
        add     x13, x13, x14                   // the rings
        ldr     x14, [x0, #LN_ND]
        ldr     x15, [x0, #LN_P]
        ldr     x16, [x0, #LN_SL]
        sub     x17, x1, #1
        madd    x16, x17, x12, x16
1:      cmp     x1, x14
        b.hi    9f
        add     x3, x15, x1                     // the position
        and     x4, x3, #(QSA_R - 1)
        add     x4, x13, x4, lsl #9
        mov     x5, x10
2:      mov     x6, #512
        mov     x7, x4
        JN_SLOT
        add     x4, x4, #4096
        subs    x5, x5, #1
        b.ne    2b
        mov     x4, #PLE_RING
        udiv    x5, x3, x4
        msub    x5, x5, x4, x3
        add     x7, x13, x10, lsl #12
        madd    x7, x5, x11, x7
        mov     x6, x11
        JN_SLOT
        add     x1, x1, #1
        b       1b
9:      ret

// void jn_draft(answer *l x0): the drafts of its next pass, as main.s's loop makes
// them after a pass. None: LN_ND = 0; without the MTP block's turn its entries wait
jn_draft:
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        str     xzr, [x19, #LN_ND]
        ldr     x9, [x19, #LN_MT]
        cbz     x9, 9f
        ADR_L   x9, jn_n
        ldr     x9, [x9]
        ADR_L   x10, jn_dtab
        add     x10, x10, x9, lsl #3
        ldp     w21, w22, [x10]                 // of so many answers: its drafts at
        ADR_L   x10, jn_left                    // most, the least chance of the first;
        ldr     x10, [x10]                      // no more than there are rows for
        cmp     x21, x10
        csel    x21, x21, x10, ls
        cbnz    w21, 1f
        ldr     x9, [x19, #LN_P]                // (none: its entries once there is no
        ldr     x10, [x19, #LN_E0]              // more room for the streams)
        sub     x9, x9, x10
        cmp     x9, #(JN_MHN - 2 * JN_MAX)
        b.lo    9f
1:      ldp     x9, x10, [x19, #LN_GEN]         // (and LN_MOST)
        sub     x9, x10, x9
        cmp     x9, #1                          // one token left: none
        b.ls    9f
        sub     x20, x9, #1
        ADR_L   x9, g_npu_on                    // (as in generation)
        str     xzr, [x9]
        ADR_L   x9, g_ctx                       // the text and the caches in place
        ldr     x10, [x9, #CTX_BUF_MH]
        ldr     x11, [x9, #CTX_BUF_PROMPT]
        stp     x10, x11, [sp, #48]
        ldr     x10, [x9, #CTX_BUF_K_CACHE]
        ldr     x11, [x9, #CTX_BUF_V_CACHE]
        stp     x10, x11, [sp, #64]
        ldr     x10, [x19, #LN_MH]              // (where its streams of position 0
        ldr     x11, [x19, #LN_E0]              // would be)
        ldr     x12, [x9, #CTX_DIM]
        lsl     x12, x12, #4
        msub    x10, x11, x12, x10
        str     x10, [x9, #CTX_BUF_MH]
        ldr     x10, [x19, #LN_TOKS]
        str     x10, [x9, #CTX_BUF_PROMPT]
        ldp     x10, x11, [x19, #LN_K]
        str     x10, [x9, #CTX_BUF_K_CACHE]
        str     x11, [x9, #CTX_BUF_V_CACHE]
        ADR_L   x9, tk_qkb
        ldr     x9, [x9]
        ldr     x10, [x19, #LN_QK]
        sub     x0, x10, x9
        str     x0, [sp, #80]
        bl      jn_keys
        ADR_L   x9, qsa_ring                    // (of the rings the MTP block's)
        ldr     x10, [x9]
        str     x10, [sp, #104]
        cbz     x10, 2f
        ADR_L   x11, g_ctx
        ldr     x11, [x11, #CTX_N_LAYERS]
        ldr     x10, [x19, #LN_MR]
        sub     x10, x10, x11, lsl #12
        str     x10, [x9]
2:      ADR_L   x9, tp_mixed
        ldr     x9, [x9]
        ADR_L   x10, tp_little_off
        str     x9, [x10]
        ADR_L   x9, spec_dmax                   // the limits of so many answers
        ldr     x10, [x9]
        str     x10, [sp, #88]
        cmp     x10, x21
        csel    x10, x10, x21, ls
        str     x10, [x9]
        ADR_L   x9, spec_gate1
        ldr     w10, [x9]
        str     w10, [sp, #96]
        fmov    s0, w10
        fmov    s1, w22
        fmax    s0, s0, s1
        str     s0, [x9]
        ldr     x0, [x19, #LN_TOKS]
        ldr     x1, [x19, #LN_E]
        ldr     x2, [x19, #LN_P]
        sub     x2, x2, #1
        bl      mtp_draft_from
        ADR_L   x9, mtp_draft
        str     x0, [x9]
        ldr     x0, [x19, #LN_P]
        sub     x0, x0, #1
        mov     x1, x20
        bl      spec_chain_n
        ADR_L   x9, spec_nd                     // (none past the context)
        ldr     x9, [x9]
        ldr     x10, [x19, #LN_P]
        str     x10, [x19, #LN_E]
        str     x10, [x19, #LN_E0]
        ADR_L   x11, g_ctx
        ldr     x11, [x11, #CTX_MAX_SEQ]
        sub     x11, x11, x10
        sub     x11, x11, #1
        cmp     x9, x11
        csel    x9, x9, x11, ls
        cmp     x9, x21
        csel    x9, x9, x21, ls
        str     x9, [x19, #LN_ND]
        ADR_L   x11, jn_left
        ldr     x10, [x11]
        sub     x10, x10, x9
        str     x10, [x11]
        ADR_L   x9, mtp_csteps
        ldr     x9, [x9]
        str     x9, [x19, #LN_CST]
        ADR_L   x9, mtp_dr
        .set    jn_o, 0
        .rept   JN_DMAX
        ldr     x10, [x9, #jn_o]
        str     x10, [x19, #(LN_DR + jn_o)]
        .set    jn_o, jn_o + 8
        .endr
        ADR_L   x9, spec_dmax
        ldr     x10, [sp, #88]
        str     x10, [x9]
        ADR_L   x9, spec_gate1
        ldr     w10, [sp, #96]
        str     w10, [x9]
        ldr     x0, [sp, #80]
        neg     x0, x0
        bl      jn_keys
        ADR_L   x9, qsa_ring
        ldr     x10, [sp, #104]
        str     x10, [x9]
        ADR_L   x9, g_ctx
        ldp     x10, x11, [sp, #48]
        str     x10, [x9, #CTX_BUF_MH]
        str     x11, [x9, #CTX_BUF_PROMPT]
        ldp     x10, x11, [sp, #64]
        str     x10, [x9, #CTX_BUF_K_CACHE]
        str     x11, [x9, #CTX_BUF_V_CACHE]
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret
        .if     LN_V != LN_K + 8
        .error  "jn_draft: pairs"
        .endif

// jn_keys(int64 d x0): every layer's blocks' keys d bytes further. Leaf, x9-x11
jn_keys:
        ADR_L   x9, qsa_pk
        ADR_L   x10, g_ctx
        ldr     x10, [x10, #CTX_N_ALL]
1:      ldr     x11, [x9]
        cbz     x11, 2f
        add     x11, x11, x0
        str     x11, [x9]
2:      add     x9, x9, #8
        subs    x10, x10, #1
        b.ne    1b
        ret

// void jn_after(answer *l x0): after a pass and jn_heads: LN_A of its drafts were
// right (main.s: spec_settle); its tokens go out, and its next drafts are made
jn_after:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        ldr     x20, [x19, #LN_A]
        str     x20, [x19, #LN_PEND]            // owed to its state
        mov     x9, #0
        cbz     x20, 1f
        add     x9, x19, #(LN_DLT - 8)
        ldr     x9, [x9, x20, lsl #3]
1:      str     x9, [x19, #LN_HSRC]
        ldr     x9, [x19, #LN_ND]
        cmp     x20, x9
        b.hs    2f
        add     x1, x20, #1
        mov     x2, #1
        bl      jn_slots
2:      ldr     x9, [x19, #LN_MT]               // the streams of what stays
        cbz     x9, 5f
        ldr     x9, [x19, #LN_CST]              // (of the entries that the drafts made
        cmp     x9, x20                         // those of the right ones stay)
        csel    x9, x9, x20, ls
        ldr     x10, [x19, #LN_E]
        add     x10, x10, x9
        str     x10, [x19, #LN_E]
        str     xzr, [x19, #LN_CST]
        ldr     x9, [x19, #LN_P]
        ldr     x10, [x19, #LN_E0]
        sub     x9, x9, x10                     // from this row on
        add     x10, x9, x20
        cmp     x10, #JN_MHN
        b.lo    3f
        str     xzr, [x19, #LN_MT]              // (too many since its last drafts)
        b       5f
3:      ADR_L   x10, g_ctx
        ldr     x10, [x10, #CTX_DIM]
        lsl     x10, x10, #4
        ldr     x11, [x19, #LN_MH]
        madd    x11, x9, x10, x11
        ADR_L   x12, jn_mh
        ldr     x12, [x12]
        ldr     x13, [x19, #LN_ROW]
        madd    x12, x13, x10, x12
        add     x13, x20, #1
        mul     x13, x13, x10
4:      ldp     q0, q1, [x12], #32
        stp     q0, q1, [x11], #32
        subs    x13, x13, #32
        b.ne    4b
5:      mov     x21, #0                         // the tokens
6:      ldr     x9, [x19, #LN_P]
        add     x9, x9, #1
        str     x9, [x19, #LN_P]
        add     x9, x19, #LN_OUT
        ldr     x9, [x9, x21, lsl #3]
        str     x9, [x19, #LN_NEXT]
        mov     x0, x19
        bl      jn_give
        ldr     x9, [x19, #LN_NO]
        cbz     x9, 9f
        add     x21, x21, #1
        cmp     x21, x20
        b.ls    6b
        mov     x0, x19
        bl      jn_draft
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void jn_step(void): one pass for the answers under way (jn_n >= 1), a token each
// and their drafts. Between two requests: the state in place stays as it is
jn_step:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        str     x27, [sp, #80]
        mrs     x23, cntvct_el0
        ADR_L   x19, g_ctx
        ADR_L   x20, jn_rec                     // the rows: the answers in turn
        ADR_L   x21, jn_al
        mov     x24, #0                         // rows
        mov     x25, #0                         // answers
        ADR_L   x9, jn_n
        ldr     x9, [x9]
        mov     x26, #JN_MAX
        sub     x26, x26, x9                    // rows for drafts
        mov     x27, #JN_MAX
1:      ldr     x9, [x20, #LN_NO]
        cbz     x9, 2f
        ldr     x9, [x20, #LN_ND]
        cmp     x9, x26
        csel    x9, x9, x26, ls
        str     x9, [x20, #LN_ND]
        sub     x26, x26, x9
        add     x10, x9, #1
        str     x24, [x20, #LN_ROW]
        str     x10, [x20, #LN_CNT]
        str     x20, [x21, x25, lsl #3]
        add     x25, x25, #1
        ldp     x11, x12, [x20, #LN_TOKS]       // (and LN_P)
        add     x11, x11, x12, lsl #2
        add     x12, x20, #LN_DR
        mov     x13, #0                         // t
11:     cbz     x13, 12f
        ldr     x14, [x12], #8                  // a draft into the text
        str     w14, [x11, x13, lsl #2]
12:     ldr     w14, [x11, x13, lsl #2]
        ADR_L   x15, jn_ids
        str     w14, [x15, x24, lsl #2]
        ADR_L   x15, jn_l
        str     x20, [x15, x24, lsl #3]
        ADR_L   x15, jn_rt
        str     x13, [x15, x24, lsl #3]
        add     x24, x24, #1
        add     x13, x13, #1
        cmp     x13, x10
        b.lo    11b
        mov     x0, x20
        mov     x1, #1
        mov     x2, #0
        bl      jn_slots
2:      add     x20, x20, #LN_SZ
        subs    x27, x27, #1
        b.ne    1b
        ADR_L   x9, srv_cut                     // (of the last request)
        str     xzr, [x9]
        ADR_L   x9, q35_cut
        str     xzr, [x9, #8]
        ADR_L   x9, g_npu_on
        str     xzr, [x9]
        ADR_L   x9, tp_mixed                    // the threads of generation (main.s)
        ldr     x9, [x9]
        ADR_L   x10, tp_little_off
        str     x9, [x10]
        ADR_L   x9, dn_delta
        str     xzr, [x9]
        ADR_L   x9, dn_hsrc
        str     xzr, [x9]
        ADR_L   x9, dn_pend
        str     xzr, [x9]
        mov     x10, #1                         // each token's attention as decode's
        ADR_L   x9, qp_g1
        str     x10, [x9]
        ADR_L   x9, jn_on
        str     x24, [x9]
        ADR_L   x9, jn_na
        str     x25, [x9]
        ldr     x26, [x19, #CTX_BUF_MH]         // rows of streams of its own: the
        ADR_L   x9, jn_mh                       // others' stay for the MTP block
        ldr     x9, [x9]
        str     x9, [x19, #CTX_BUF_MH]
        .ifdef MOE_PROF
        mov     x0, #2                          // (the times of the steps follow)
        ADR_L   x1, jn_m1
        bl      write_cstr
        mov     x0, #2
        mov     x1, x24
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, jn_m6
        bl      write_cstr
        .endif
        ADR_L   x0, jn_ids
        mov     x1, x24
        mov     x2, #0
        mov     x3, x24
        mov     x4, #0
        bl      q35_prefill
        ADR_L   x9, jn_on
        str     xzr, [x9]
        ADR_L   x9, qp_g1
        str     xzr, [x9]
        mrs     x22, cntvct_el0
        bl      jn_heads
        str     x26, [x19, #CTX_BUF_MH]
        mov     x20, #0
        mov     x26, #0                         // drafts that were right
        ADR_L   x9, jn_n                        // the next pass's rows for drafts, and
        ldr     x9, [x9]                        // which answer has the first choice:
        mov     x10, #JN_MAX                    // each in turn
        sub     x10, x10, x9
        ADR_L   x9, jn_left
        str     x10, [x9]
        ADR_L   x9, jn_turn
        ldr     x10, [x9]
        add     x11, x10, #1
        str     x11, [x9]
        udiv    x11, x10, x25
        msub    x27, x11, x25, x10
3:      add     x9, x20, x27
        subs    x10, x9, x25
        csel    x9, x10, x9, hs
        ldr     x0, [x21, x9, lsl #3]           // the tokens out, the next drafts
        ldr     x9, [x0, #LN_A]
        add     x26, x26, x9
        bl      jn_after
        add     x20, x20, #1
        cmp     x20, x25
        b.lo    3b
        mrs     x9, cntvct_el0                  // what it took: the pass, the rest;
        sub     x10, x22, x23                   // its rows and its tokens
        sub     x11, x9, x22
        ADR_L   x12, jn_t
        sub     x13, x25, #1
        mov     x14, #JN_TSZ
        madd    x12, x13, x14, x12
        ldp     x13, x14, [x12]
        add     x13, x13, x10
        add     x14, x14, x11
        stp     x13, x14, [x12]
        ldp     x13, x14, [x12, #16]
        add     x13, x13, #1
        add     x14, x14, x24
        stp     x13, x14, [x12, #16]
        ldr     x13, [x12, #32]
        add     x13, x13, x25
        add     x13, x13, x26
        str     x13, [x12, #32]
        ADR_L   x9, jn_n                        // (none left: what it all took)
        ldr     x9, [x9]
        cbnz    x9, 4f
        bl      jn_report
4:      ldr     x27, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void jn_heads(void): the next tokens of each answer of the pass (its record still
// at the token that was run) into LN_OUT, up to the first that is not its draft, and
// how many drafts were right: LN_A. By heads.s's codes, those without drafts up to
// SPEC_BMAX in a sweep, or by all logits
jn_heads:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, g_ctx
        mov     x23, #0
        mov     x22, #0                         // gathered for a sweep
1:      ADR_L   x9, jn_al
        ldr     x20, [x9, x23, lsl #3]
        ldr     x21, [x20, #LN_ROW]
        ldr     x24, [x20, #LN_CNT]
        cmp     x24, #1
        b.hi    3f
        ldr     x9, [x20, #LN_FULL]
        cbnz    x9, 2f
        ADR_L   x9, jn_hl
        str     x20, [x9, x22, lsl #3]
        ADR_L   x9, jn_hr
        str     x21, [x9, x22, lsl #3]
        add     x22, x22, #1
        cmp     x22, #SPEC_BMAX
        b.lo    25f
        bl      jn_sweep
        b       25f
2:      add     x0, x21, #1
        bl      q4_pf_final
        ADR_L   x0, g_lmh_ptr
        ldr     x0, [x0]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_BUF_LOGITS]
        ldr     x3, [x19, #CTX_VOCAB_SIZE]
        ldr     x4, [x19, #CTX_DIM]
        SET_KTAB_LMH
        bl      tp_matmul
        mov     x0, x20
        bl      jn_in
        ldr     x0, [x19, #CTX_BUF_LOGITS]
        ldr     x1, [x20, #LN_P]
        add     x1, x1, #1
        bl      pick_token
        str     x0, [x20, #LN_NEXT]
        mov     x0, x20
        bl      jn_out
        b       25f
3:      mov     x0, x20                         // with drafts: main.s's heads for its
        bl      jn_in                           // rows
        ldr     x0, [x20, #LN_P]
        sub     x9, x0, x21
        ADR_L   x10, hq_off
        str     x9, [x10]
        add     x0, x0, #1
        mov     x1, x24
        add     x2, x20, #LN_DR
        bl      hq_trunk
        ADR_L   x10, hq_off
        str     xzr, [x10]
        mov     x0, x20
        bl      jn_out
        ADR_L   x9, hn_tok
        add     x10, x20, #LN_DR
        add     x11, x20, #LN_OUT
        mov     x12, #0
        sub     x24, x24, #1
31:     ldr     x13, [x9, x12, lsl #3]
        str     x13, [x11, x12, lsl #3]
        cmp     x12, x24
        b.hs    32f
        ldr     x14, [x10, x12, lsl #3]
        cmp     x13, x14
        b.ne    32f
        add     x12, x12, #1
        b       31b
32:     str     x12, [x20, #LN_A]
25:     add     x23, x23, #1
        ADR_L   x9, jn_na
        ldr     x9, [x9]
        cmp     x23, x9
        b.lo    1b
        bl      jn_sweep
        mov     x23, #0                         // those without drafts
4:      ADR_L   x9, jn_al
        ldr     x20, [x9, x23, lsl #3]
        ldr     x9, [x20, #LN_CNT]
        cmp     x9, #1
        b.hi    5f
        ldr     x9, [x20, #LN_NEXT]
        str     x9, [x20, #LN_OUT]
        str     xzr, [x20, #LN_A]
5:      add     x23, x23, #1
        ADR_L   x9, jn_na
        ldr     x9, [x9]
        cmp     x23, x9
        b.lo    4b
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
jn_sweep:                                       // of the x22 gathered, if any
        cbz     x22, 1f
        mov     x0, x22
        mov     x22, #0
        ADR_L   x1, jn_hl
        ADR_L   x2, jn_hr
        b       hq_lanes
1:      ret

// void jn_report(void): on stderr, per number of answers in a pass: the passes and
// the ms of one, and of the choice of their tokens; from the last report on
jn_report:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADR_L   x19, jn_t
        mov     x20, #1
1:      ldr     x21, [x19, #16]
        cbz     x21, 2f
        mov     x0, #2
        ADR_L   x1, jn_m1
        bl      write_cstr
        mov     x0, #2
        mov     x1, x20
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, jn_m2
        bl      write_cstr
        mov     x0, #2
        mov     x1, x21
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, jn_m3
        bl      write_cstr
        ldr     x0, [x19]
        mov     x1, x21
        bl      jn_ms
        mov     x0, #2
        ADR_L   x1, jn_m4
        bl      write_cstr
        ldr     x0, [x19, #8]
        mov     x1, x21
        bl      jn_ms
        mov     x0, #2
        ADR_L   x1, jn_m5
        bl      write_cstr
        ldr     x0, [x19, #32]
        mov     x1, x21
        bl      jn_per
        mov     x0, #2
        ADR_L   x1, jn_m7
        bl      write_cstr
        ldr     x0, [x19, #24]
        mov     x1, x21
        bl      jn_per
        mov     x0, #2
        ADR_L   x1, jn_m8
        bl      write_cstr
2:      stp     xzr, xzr, [x19], #16
        stp     xzr, xzr, [x19], #16
        str     xzr, [x19], #8
        add     x20, x20, #1
        cmp     x20, #JN_MAX
        b.ls    1b
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
jn_per:                                         // x0 / x1
        ucvtf   d0, x0
        ucvtf   d1, x1
        fdiv    d0, d0, d1
        mov     x0, #2
        b       write_f64_2dp
jn_ms:                                          // x0 ticks / x1 as ms
        ucvtf   d0, x0
        ucvtf   d1, x1
        fdiv    d0, d0, d1
        mrs     x9, cntfrq_el0
        ucvtf   d1, x9
        fdiv    d0, d0, d1
        mov     x9, #1000
        ucvtf   d1, x9
        fmul    d0, d0, d1
        mov     x0, #2
        b       write_f64_2dp

        .section .rodata
jn_m1:  .asciz  "[asm-llm] joint  : "
jn_m2:  .asciz  " answers a pass: "
jn_m3:  .asciz  " passes, "
jn_m4:  .asciz  " ms each and "
jn_m5:  .asciz  " ms for their tokens; "
jn_m7:  .asciz  " tokens a pass of "
jn_m8:  .asciz  " rows\n"
        .balign 8                               // of 0 .. JN_MAX answers: the drafts of
jn_dtab:                                        // each in a pass at most, and the least
        .word   0, 0                            // chance of the first. From the times of
        .word   3, 0                            // passes on the board: another answer's
        .word   3, 0x3f0ccccd                   // row costs about 32 ms, a draft's 17,
        .word   2, 0x3f0ccccd                   // the first past four 20 more; the rest
        .word   2, 0x3f266666                   // is a calculation. 0.55, 0.65
        .rept   JN_MAX - 5
        .word   1, 0x3f266666
        .endr
        .word   0, 0                            // (no room)
        .ifdef MOE_PROF
jn_m6:  .asciz  " in a pass:\n"
        .endif

        .bss
        .balign 64
jn_rec:   .skip JN_MAX * LN_SZ          // the answers (LN_*)
jn_l:     .skip 8 * JN_MAX              // the pass's rows: their records
jn_hl:    .skip 8 * JN_MAX              // a sweep's records and rows
jn_hr:    .skip 8 * JN_MAX
jn_al:    .skip 8 * JN_MAX              // the pass's answers: their records
jn_na:    .skip 8
jn_left:  .skip 8                       // rows for drafts in the next pass
jn_turn:  .skip 8                       // passes: whose drafts are first
jn_rt:    .skip 8 * JN_MAX              // the rows: which of its answer's
        .equ    JN_TSZ, 40
jn_t:     .skip JN_TSZ * JN_MAX             // by answers: ticks of the passes, the heads,
jn_n:     .skip 8                       // how many answers are under way
jn_on:    .skip 8                       // q35_prefill: the rows of this pass (0: a
                                        // text's)
jn_mh:    .skip 8                       // their streams
jn_ids:   .skip 4 * JN_MAX              // their tokens
jn_fr:    .skip 64                      // a frame
