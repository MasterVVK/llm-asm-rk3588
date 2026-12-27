// flow.s - several passes of a prompt in flight at once (q35_prefill's, those
// on the NPU)
//
// A pass of up to NPU_BATCH tokens takes turns through a layer: the NPU has a
// matmul (npu_mm_run: eight in a v7 layer, four in v6), then the threads a step
// that makes the next one's input from its outputs. One pass after the other,
// the threads wait for every matmul and the NPU for every step. Here the
// passes of a layer overlap: while the NPU has a matmul of one, the threads do
// a step of another.
//
// The code of a pass stays as it is. Each pass in flight has a stack, the
// registers of q35_prefill's loop, the globals that describe a pass (fl_tab)
// and a slot of the NPU's buffers (npu.s) of its own, and all of them run on
// the main thread, one at a time. Where one waits for its matmul (npu_mm_end),
// it is put aside (fl_wait), and the main thread, with it the pool, goes on
// with another (fl_sched): one whose matmul is done, or a new one from the
// first position that none has begun with. Only when there is neither, it
// waits.
//
// What a pass needs of those before it (DeltaNet's states, the KV cache, the
// count of the tokens whose experts are known) it finds as if they ran one
// after the other: the NPU does the jobs in the order of their kicks, and
// after its k-th matmul a pass goes on only when every earlier one has done so
// (fl_pick). So the results are the same bits. A pass that needs all of the
// layer's state between two passes (at a snapshot's position, QF_CUT), and one
// of the threads alone (fewer than NPU_MIN_B tokens: it never waits) begin
// when the others are through (fl_may).
        .include "constants.s"

        .equ FB_SP,     0                       // a pass put aside: its stack pointer,
        .equ FB_GEN,    8                       // the job it waits for (npu_hgen)
        .equ FB_STEP,   16                      // the matmuls it has waited for,
        .equ FB_PASS,   24                      // its number in the layer
        .equ FB_ST,     32                      // FS_..
        .equ FB_TOP,    40                      // its stack's end
        .equ FB_SLOT,   48                      // its slot of the NPU's buffers
        .equ FB_PTR,    56                      // its buf_bhn, buf_binj, q4_inv
        .equ FB_GL,     80                      // its globals: those of fl_tab
        .equ FB_GLSZ,   (QP_SZ + PP_SZ + 12 * 8)
        .equ FB_GPU,    (FB_GL + FB_GLSZ)       // the GPU's job it waits for (gxdn.s), 0: none
        .equ FB_SZ,     (FB_GPU + 8)

        .equ FS_FREE,   0                       // no pass has it
        .equ FS_JOB,    1                       // waits for its job
        .equ FS_END,    2                       // the loop's own: for the others' end
        .equ FS_RUN,    3                       // the pass under way

        .equ FL_STACK,  (1 << 20)               // bytes of a stack (untouched pages
                                                // take no memory)
        .equ FF_SZ,     160                     // fl_park's frame

        // tests: a hook of the software NPU (its jobs done at random times)
        .macro  FL_POLL
        .endm
        .macro  FL_IDLE
        .endm

        .text
        .global fl_layer, fl_took, fl_next, fl_wait, fl_gwait, fl_act, fl_hold, fl_most, fl_pol

// void fl_layer(void *frame x0, void *entry x1): q35_prefill before the first
// pass of a layer, with the registers of its loop: its frame (QF_..) and where
// a pass begins (x25: its position). fl_act = 1 when passes of the layer may
// at least two passes on one side of the snapshot, the NPU with its helper
// thread and no GPU part of a pass from gpux.s. The last pass may be the
// CPU's alone (31 tokens at PASS 16 give 16 and 15): fl_may then waits
// for the others before starting it.
fl_layer:
        stp     x29, x30, [sp, #-32]!
        stp     x0, x1, [sp, #16]
        ADR_L   x9, fl_act
        stp     xzr, xzr, [x9]
        ADR_L   x9, fl_most
        ldr     x9, [x9]
        cmp     x9, #2
        b.lo    9f
        ADR_L   x9, npu_hok
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, gx_on
        ldr     x9, [x9]
        cbnz    x9, 9f
        ldr     x9, [x0, #QF_PASS]
        cbz     x9, 9f
        ldr     x10, [x0, #QF_CUT]              // (the prompt's end without one)
        sub     x11, x10, x25
        cmp     x11, x9
        b.hi    1f
        ldr     x9, [x0, #QF_PASS2]
        sub     x11, x20, x10
        cmp     x11, x9
        b.ls    9f
1:      ADR_L   x9, fl_ready                    // the stacks, once
        ldr     x9, [x9]
        cbnz    x9, 11f
        bl      fl_init
        cbnz    x0, 9f
11:     ADR_L   x9, npu_herr                    // no job is under way: an error of
        str     xzr, [x9]                       // the experts' (npux.s) is told
        ADR_L   x9, fl_regs
        stp     x19, x20, [x9]
        stp     x21, x22, [x9, #16]
        stp     x23, x24, [x9, #32]
        stp     x25, x26, [x9, #48]
        stp     x27, x28, [x9, #64]
        ldp     x0, x1, [sp, #16]
        stp     x0, x1, [x9, #80]               // fl_frame, fl_entry
        stp     x25, xzr, [x9, #96]             // fl_pos, fl_np
        ADR_L   x10, fl_recs                    // the loop's own stack: record 0,
        ADR_L   x9, fl_cur                      // the buffers as they are
        str     x10, [x9]
        ADR_L   x9, g_ctx
        ldr     x11, [x9, #CTX_BUF_BHN]
        ldr     x12, [x9, #CTX_BUF_BINJ]
        ADR_L   x9, q4_invp
        ldr     x13, [x9]
        stp     x11, x12, [x10, #FB_PTR]
        str     x13, [x10, #(FB_PTR + 16)]
        mov     x11, #FS_RUN
        str     x11, [x10, #FB_ST]
        mov     x11, #1
2:      add     x10, x10, #FB_SZ
        str     xzr, [x10, #FB_ST]
        add     x11, x11, #1
        cmp     x11, #NPU_SLOTS
        b.lo    2b
        mov     x10, #1
        ADR_L   x9, fl_act
        str     x10, [x9]
9:      ldp     x29, x30, [sp], #32
        ret

// int fl_init(void) -> 0, or -1 (then fl_most = 1: one pass after the other):
// the records' stacks and, in v7, their rows of the mixers' buffers that live
// over a matmul: buf_bhn (of it only the last tokens' rows are ever written:
// q35_mixn), buf_binj, q4_inv
fl_init:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADR_L   x19, fl_recs
        str     xzr, [x19, #FB_SLOT]
        mov     x20, #1                         // the record
1:      add     x19, x19, #FB_SZ
        str     x20, [x19, #FB_SLOT]
        mov     x0, #FL_STACK
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    8f
        add     x9, x0, #FL_STACK
        str     x9, [x19, #FB_TOP]
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_BUF_BHN]
        ldr     x11, [x9, #CTX_BUF_BINJ]
        stp     x10, x11, [x19, #FB_PTR]
        ADR_L   x12, q4_invp
        ldr     x12, [x12]
        str     x12, [x19, #(FB_PTR + 16)]
        ldr     x10, [x9, #CTX_IS_Q4]
        cbz     x10, 2f
        ldr     x10, [x9, #CTX_DIM]             // [NPU_BATCH][HC][dim] floats
        mov     x11, #(NPU_BATCH * HC * 4)
        mul     x21, x10, x11
        add     x0, x21, #(2 * NPU_BATCH * HC * 4) // [NPU_BATCH][HC] twice
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    8f
        add     x10, x0, x21
        stp     x0, x10, [x19, #FB_PTR]
        add     x10, x10, #(NPU_BATCH * HC * 4)
        str     x10, [x19, #(FB_PTR + 16)]
2:      add     x20, x20, #1
        cmp     x20, #NPU_SLOTS
        b.lo    1b
        ADR_L   x9, fl_ready
        str     x20, [x9]
        mov     x0, #0
        b       9f
8:      ADR_L   x9, fl_most
        mov     x10, #1
        str     x10, [x9]
        ADR_L   x9, wv_most                     // (wv_choose sets fl_most from it)
        str     x10, [x9]
        mov     x0, #-1
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void fl_took(void): a pass of x26 tokens from x25 on begins (the registers
// of the loop): the first position after it is the next one's. Leaf, x9-x11.
fl_took:
        ADR_L   x9, fl_act
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, fl_pos
        add     x10, x25, x26
        ldr     x11, [x9, #8]                   // fl_np
        str     x10, [x9]
        add     x10, x11, #1
        str     x10, [x9, #8]
        ADR_L   x9, fl_cur
        ldr     x9, [x9]
        stp     xzr, x11, [x9, #FB_STEP]
9:      ret

// uint64 fl_next(void) -> x0: a pass of the layer is done, its loop goes on at
// this position: the next one's, or the prompt's end once all of them are done
// (fl_act = 0 then). A pass on a stack of flow.s does not come back when none is
// left to begin, or (fl_pol bit 0) when one in flight can go on now: that one
// goes first. The loop's own stack waits then, and asks again.
fl_next:
        stp     x29, x30, [sp, #-16]!
        .ifdef MOE_PROF
        mov     x9, #56
        MPROFR  x9
        .endif
1:      bl      fl_njob
        bl      fl_may
        // The same stack can start another pass without visiting fl_sched.
        // Yield it if a suspended pass could resume now.
        cbz     x0, .Lfl_yield
        cbz     x1, 8f
        ADR_L   x9, fl_pol
        ldr     x9, [x9]
        tbz     x9, #0, 8f
        stp     x19, x20, [sp, #-32]!
        stp     x21, x1, [sp, #16]
        mov     x21, x9
        bl      gn_look
        ADR_L   x19, fl_recs
        ADR_L   x9, npu_hdone
        ldar    w20, [x9]
        bl      fl_pick
        ldp     x21, x1, [sp, #16]
        ldp     x19, x20, [sp], #32
        cbz     x0, 8f
.Lfl_yield:
        ADR_L   x9, fl_cur
        ldr     x9, [x9]
        ldr     x10, [x9, #FB_SLOT]
        cbz     x10, 2f
        str     xzr, [x9, #FB_ST]               // FS_FREE
        b       fl_sched
2:      cbz     x1, 7f
        mov     x0, #FS_END
        bl      fl_park
        b       1b
7:      ADR_L   x9, fl_act
        str     xzr, [x9]
8:      ADR_L   x9, fl_pos
        ldr     x0, [x9]
        ldp     x29, x30, [sp], #16
        ret

// uint64 fl_njob(void) -> x1: the passes that wait for a job. Leaf, x9-x11.
fl_njob:
        ADR_L   x9, fl_recs
        mov     x10, #NPU_SLOTS
        mov     x1, #0
1:      ldr     x11, [x9, #FB_ST]
        add     x9, x9, #FB_SZ
        cmp     x11, #FS_JOB
        cinc    x1, x1, eq
        subs    x10, x10, #1
        b.ne    1b
        ret

// uint64 fl_may(uint64 others x1) -> x0: 1 when the pass from fl_pos may begin
// beside `others` in flight (as q35_prefill cuts it: fl_took comes later), 0
// when it must wait for them or there is none. Keeps x1; x9-x14.
fl_may:
        ADR_L   x9, fl_regs
        ldr     x10, [x9, #96]                  // fl_pos
        ldr     x11, [x9, #8]                   // the prompt's end (x20)
        mov     x0, #0
        cmp     x10, x11
        b.hs    9f
        mov     x0, #1
        cbz     x1, 9f
        stp     x29, x30, [sp, #-32]!           // the experts of the layer before,
        str     x1, [sp, #16]                   // of its tokens, still run (wave.s)
        mov     x0, x10
        bl      wv_ready
        ldr     x1, [sp, #16]
        ldp     x29, x30, [sp], #32
        cbz     x0, 9f
        ADR_L   x9, fl_regs
        ldr     x10, [x9, #96]
        ldr     x11, [x9, #8]
        ldr     x9, [x9, #80]                   // the frame
        ldr     x12, [x9, #QF_CUT]
        ldr     x13, [x9, #QF_PASS]
        ldr     x14, [x9, #QF_PASS2]
        cmp     x10, x12
        b.eq    8f                              // at the snapshot's position
        csel    x13, x14, x13, hi
        csel    x12, x11, x12, hi
        sub     x12, x12, x10
        cmp     x12, x13
        csel    x12, x12, x13, ls               // its tokens
        cmp     x12, #NPU_MIN_B
        cset    x0, hs
        ret
8:      mov     x0, #0
9:      ret

// int fl_wait(void) -> 0, or the ioctl's error: npu_mm_end for a pass in
// flight: put aside until its matmul is done and its turn comes, then npu_up
// and npk as npu_mm_end leaves them
fl_wait:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, fl_cur
        ldr     x9, [x9]
        ADR_L   x10, npu_hgen                   // (its job is the last one kicked)
        ldr     w10, [x10]
        str     x10, [x9, #FB_GEN]
        ldr     x10, [x9, #FB_STEP]
        add     x10, x10, #1
        str     x10, [x9, #FB_STEP]
        .ifdef MOE_PROF
        add     x9, x10, #47                    // the step before it: 48 ..
        MPROFR  x9
        .endif
        mov     x0, #FS_JOB
        bl      fl_park
        ADR_L   x9, npu_herr
        ldr     x0, [x9]
        cbnz    x0, 9f
        ADR_L   x9, npu_slot
        ldr     x0, [x9]
        bl      npu_mm_post
        ADR_L   x9, npu_slot
        ldr     x0, [x9]
        bl      npu_use
        mov     x0, #0
9:      ldp     x29, x30, [sp], #16
        ret

// void fl_gwait(uint64 job x0): a pass in flight put aside until a job of gxdn.s is
// done (0: it has none) and its turn comes. It counts as a matmul's wait: every pass
// of the layer comes here once
fl_gwait:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, fl_cur
        ldr     x9, [x9]
        str     x0, [x9, #FB_GPU]
        ADR_L   x10, npu_hdone                  // (none of the NPU's)
        ldar    w10, [x10]
        str     x10, [x9, #FB_GEN]
        ldr     x10, [x9, #FB_STEP]
        add     x10, x10, #1
        str     x10, [x9, #FB_STEP]
        .ifdef MOE_PROF
        add     x9, x10, #47
        MPROFR  x9
        .endif
        mov     x0, #FS_JOB
        bl      fl_park
        ADR_L   x9, fl_cur
        ldr     x9, [x9]
        str     xzr, [x9, #FB_GPU]
        ldp     x29, x30, [sp], #16
        ret

// void fl_park(uint64 state x0): the pass under way put aside: its registers on
// its stack, with FS_JOB its globals into its record; then fl_sched. It returns
// when fl_sched takes the pass up again.
fl_park:
        sub     sp, sp, #FF_SZ
        stp     x29, x30, [sp]
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     d8, d9, [sp, #96]
        stp     d10, d11, [sp, #112]
        stp     d12, d13, [sp, #128]
        stp     d14, d15, [sp, #144]
        ADR_L   x9, fl_cur
        ldr     x19, [x9]
        mov     x10, sp
        str     x10, [x19, #FB_SP]
        str     x0, [x19, #FB_ST]
        cmp     x0, #FS_JOB
        b.ne    fl_sched
        ADR_L   x9, fl_tab
        add     x10, x19, #FB_GL
1:      ldp     x11, x12, [x9], #16             // a global, its bytes
        cbz     x12, fl_sched
2:      ldr     x13, [x11], #8
        str     x13, [x10], #8
        subs    x12, x12, #8
        b.ne    2b
        b       1b

// fl_sched: on the stack of a pass that was put aside or is through, what comes
// next; it does not return
fl_sched:
        ADR_L   x19, fl_recs
1:      bl      wv_chunk                        // the GPU's next part (wave.s), its
        cbnz    x0, 1b                          // next groups (early.s)
        bl      me_chunk
        cbnz    x0, 1b
        mov     x22, #0                         // 1: it waited
2:      FL_POLL
        ADR_L   x9, npu_hdone
        ldar    w20, [x9]                       // the jobs that are done
        ADR_L   x9, fl_pol
        ldr     x21, [x9]
        tbz     x21, #1, 3f
        bl      fl_njob                         // (order 2, 3: a new pass before
        bl      fl_may                          // those in flight)
        cbz     x0, 3f
        bl      fl_new
3:      bl      gn_look                         // (the GPU's jobs of gxdn.s)
        bl      fl_pick
        cbnz    x0, 6f
        bl      fl_njob
        cbnz    x1, 4f
        ldr     x9, [x19, #FB_ST]               // none waits for a job: the loop's
        cmp     x9, #FS_END                     // own stack, if it waits for that
        b.eq    5f
4:      bl      fl_may                          // a new pass
        cbz     x0, 41f
        bl      fl_new
41:     mov     x22, #1
        FL_IDLE
        bl      npu_ring_chunk                  // the ring's conversions, small
        cbnz    x0, 2b                          // groups of a part (wave.s), or
        bl      wv_help                         // asleep until a job is done
        cbnz    x0, 2b
        ADR_L   x9, fl_pos                      // the GPU's thread wakes nobody
        ldr     x0, [x9]                        // here: a nap only, when a part's
        bl      wv_ready                        // experts hold the next pass back
        ADR_L   x3, fl_nap
        cmp     x0, #0                          // or one waits for the GPU's job
        ADR_L   x9, gn_njob
        ldp     x9, x10, [x9]
        ccmp    x9, x10, #0, ne
        ADR_L   x0, npu_hdone
        mov     w2, w20
        b.eq    42f
        mov     x1, #FUTEX_WAIT_PRIVATE
        SYSCALL SYS_futex
        b       2b
42:     bl      nap_second                      // as npu_mm_wait
        cbz     x0, 2b
        ADR_L   x0, npu_hdone
        ldar    w0, [x0]
        bl      npu_late
        b       2b
5:
.Lfl_own:
        mov     x0, x19                         // the loop's own: the globals stay
        bl      fl_set                          // those of the pass before
        b       8f
6:      bl      fl_set
        ADR_L   x9, fl_tab
        add     x10, x0, #FB_GL
61:     ldp     x11, x12, [x9], #16
        cbz     x12, 8f
62:     ldr     x13, [x10], #8
        str     x13, [x11], #8
        subs    x12, x12, #8
        b.ne    62b
        b       61b
8:
        .ifdef MOE_PROF
        add     x9, x22, #57                    // 57: the switch, 58: the wait
        MPROFR  x9
        .endif
        ldr     x9, [x0, #FB_SP]
        mov     sp, x9
        ldp     d14, d15, [sp, #144]
        ldp     d12, d13, [sp, #128]
        ldp     d10, d11, [sp, #112]
        ldp     d8, d9, [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        add     sp, sp, #FF_SZ
        ret

// fl_new: a new pass in a free record (one of the first fl_most), or the loop's
// own goes on with it when it waits (fl_next: for the others' end, after a
// snapshot's position, or for one that went first): it does not return then;
// without one it does. A free
// one's stack begins with a copy of q35_prefill's frame; the globals of a pass
// that are not its layer's it sets itself.
fl_new:
        ADR_L   x9, fl_most
        ldr     x9, [x9]
        mov     x0, x19
1:      ldr     x10, [x0, #FB_ST]
        cbz     x10, 2f
        add     x0, x0, #FB_SZ
        subs    x9, x9, #1
        b.ne    1b
        ldr     x10, [x19, #FB_ST]
        cmp     x10, #FS_END
        b.eq    .Lfl_own
        ret
2:      bl      fl_set                          // (x30: not needed any more)
        .ifdef MOE_PROF
        add     x9, x22, #57
        MPROFR  x9
        .endif
        ADR_L   x9, fl_regs
        ldp     x10, x11, [x9, #80]             // the frame, the entry
        ldr     x12, [x0, #FB_TOP]
        sub     x12, x12, #QF_SZ
        mov     sp, x12
        mov     x13, #QF_SZ
3:      ldp     x14, x15, [x10], #16
        stp     x14, x15, [x12], #16
        subs    x13, x13, #16
        b.ne    3b
        ldp     x19, x20, [x9]
        ldp     x21, x22, [x9, #16]
        ldp     x23, x24, [x9, #32]
        ldr     x25, [x9, #96]                  // fl_pos
        mov     x26, #0
        ldp     x27, x28, [x9, #64]
        mov     x29, #0
        mov     x30, #0
        br      x11

// void fl_set(record x0): it is the pass under way: its slot, its buffers.
// Leaf, keeps x0, x9-x12.
fl_set:
        ADR_L   x9, fl_cur
        str     x0, [x9]
        mov     x10, #FS_RUN
        str     x10, [x0, #FB_ST]
        ldr     x10, [x0, #FB_SLOT]
        ADR_L   x9, npu_slot
        str     x10, [x9]
        ldp     x10, x11, [x0, #FB_PTR]
        ldr     x12, [x0, #(FB_PTR + 16)]
        ADR_L   x9, g_ctx
        str     x10, [x9, #CTX_BUF_BHN]
        str     x11, [x9, #CTX_BUF_BINJ]
        ADR_L   x9, q4_invp
        str     x12, [x9]
        ret

// record fl_pick(records x19, jobs done w20, order x21) -> x0: a pass whose
// matmul is done and before which every earlier pass has gone on after the
// same one; of several the latest one (order bit 0: the earliest), 0: none.
// Leaf, x7, x9-x17.
fl_pick:
        mov     x0, #0
        mov     x9, x19
        mov     x10, #NPU_SLOTS
1:      ldr     x11, [x9, #FB_ST]
        cmp     x11, #FS_JOB
        b.ne    5f
        ldr     x11, [x9, #FB_GEN]
        sub     w11, w20, w11
        tbnz    w11, #31, 5f                    // its job is not done
        ldr     x11, [x9, #FB_GPU]              // nor the GPU's?
        ADR_L   x16, gn_ndone
        ldr     x16, [x16]
        cmp     x11, x16
        b.hi    5f
        ldp     x12, x13, [x9, #FB_STEP]        // its step, its number
        mov     x14, x19
        mov     x15, #NPU_SLOTS
2:      ldr     x16, [x14, #FB_ST]
        cmp     x16, #FS_JOB
        b.ne    3f
        ldp     x16, x17, [x14, #FB_STEP]
        cmp     x17, x13
        b.hs    3f                              // (itself, or a later one)
        cmp     x16, x12
        b.ls    5f                              // an earlier one's turn first
3:      add     x14, x14, #FB_SZ
        subs    x15, x15, #1
        b.ne    2b
        cbz     x0, 4f
        ldr     x7, [x0, #FB_PASS]
        cmp     x13, x7
        cset    x7, lo                          // 1: earlier than the one so far
        and     x11, x21, #1
        cmp     x7, x11
        b.ne    5f
4:      mov     x0, x9
5:      add     x9, x9, #FB_SZ
        subs    x10, x10, #1
        b.ne    1b
        ret

        .section .data.flow, "aw"
        .balign 8
        .ifdef  NPU_PROF                        // passes in flight at most (1: one
fl_most: .quad  1                               // after the other, as npu.s's
        .else                                   // profile needs them)
fl_most: .quad  NPU_SLOTS
        .endif
fl_pol: .quad   0                               // bit 0: the earliest pass first,
                                                // else the latest; bit 1: a new one
                                                // before all in flight
fl_tab: .quad   qp, QP_SZ                       // the globals of a pass, bytes
        .quad   q4pp, PP_SZ
        .quad   g_ctx + CTX_BUF_BX, 8           // its rows
        .quad   g_ctx + CTX_BUF_BXB, 8
        .quad   g_mm_b, 8                       // its tokens
        .quad   tp_ab_b, 8
        .quad   tp_pos, 8
        .quad   fb_npu, 8
        .quad   fb_norm, 8
        .quad   fb_res, 8
        .quad   fb_post, 8
        .quad   0, 0
fl_nap: .quad   0, 100000                       // 100 us

        .bss
        .balign 16
fl_act: .skip   8                               // 1: the layer's passes may overlap
fl_hold: .skip  8                               // 1: npu_mm_end waits in place
                                                // (follows fl_act)
fl_ready: .skip 8                               // the stacks are there
fl_cur: .skip   8                               // the record of the pass under way
fl_regs: .skip  80                              // x19-x28 of the loop at the layer's
fl_frame: .skip 8                               // first pass; q35_prefill's frame,
fl_entry: .skip 8                               // where a pass begins,
fl_pos: .skip   8                               // the first position none has begun
fl_np:  .skip   8                               // with, the passes begun (all these
                                                // in this order after fl_regs)
        .balign 64
fl_recs: .skip  NPU_SLOTS * FB_SZ
