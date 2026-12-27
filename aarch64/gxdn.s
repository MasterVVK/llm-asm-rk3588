// ============================================================================
// gxdn.s — the Mali-G610 has DeltaNet's steps of a prompt's passes on the NPU
// (AArch64, GNU as)
//
// A pass of a DeltaNet layer goes from the NPU's fused projection by a step of the
// threads to its output projection: the convolution and silu of q, k and v, the
// norms, the heads' states over the pass's tokens, the gated norm (q35.s:
// dnb_kh_item). It is the threads' largest step of such a layer. In the long prompts
// of --wave auto (wave.s: wv_auto), whose results need not be those of a run without
// it, the GPU makes it here (gn_opt, and what gn_even asks for): one job a pass
// of four kernels, each behind the one before (shaders/dnc, dnk, dnh4, dnn), while
// the threads do steps of other passes (flow.s: fl_gwait).
//
//   the threads   the projection's outputs into the GPU's memory
//   the GPU       dnc: q, k, v  ->  dnk: norms, products  ->  dnh4: states, outputs
//                 ->  dnn: the norm, z's gates
//   the threads   its outputs into the input of O
//
// The states go from job to job on the GPU: the layer's first one takes them from
// the slots of the layer (QP_S), each writes the next of GN_STATES copies, and they
// come back when the threads need them (gn_home): for a pass's last tokens, fewer
// than four, for a snapshot, after the layer's last pass. The passes have whole
// fours of tokens but for the last (q35_prefill), so that is about once a layer.
//
// The kernels add the products of a sum in another order than the threads do, in
// the last bits another result. So who makes the step may not hang on time: when
// gn_run is set, all passes of at least GN_MIN tokens go this way, but for the last
// tokens of a pass, fewer than four, which are the threads'. When a job fails the
// threads make what it and those behind it should have (gn_make: gxdnc.s, the same
// bits), to the prompt's end, and the GPU takes no more.
//
// Memory: the CPU caches it, the GPU does not see the caches (gxdirect.s): what the
// GPU reads is cleaned, what it wrote dropped from the caches before it is read.
// ============================================================================
        .include "constants.s"
        .include "gpu_defs.s"

        .equ GN_NKH,    16                      // the kernels' sizes: heads of q, k,
        .equ GN_NVH,    32                      // of v and z, 128 values each
        .equ GN_PLANE,  4160                    // dnc's input, a plane: 64 bytes, the
        .equ GN_HEAD,   64                      // last 48 the three tokens before
        .equ GN_NPL,    (12 * GN_NVH + 4 * 2 * GN_NKH)
        .equ GN_NHI,    (16 * (GN_NVH + 2 * GN_NKH)) // those with a history: q, k, v
        .equ GN_NOU,    (16 * GN_NVH)           // of the outputs, 4096 bytes each
        .equ GN_GRPS,   (NPU_BATCH / 4)
        .equ GN_SETS,   NPU_SLOTS               // jobs under way: one a pass in flight
        .equ GN_STATES, (GN_SETS + 1)
        .equ GN_PSZ,    (16 * (2 * GN_NVH + 2 * GN_NKH) * GN_PLANE)
        .equ GN_OSZ,    (GN_NOU * 4096)
        .equ GN_GSZ,    (GN_GRPS * 32 * GN_NVH)
        .equ GN_SET,    (GN_PSZ + GN_OSZ + GN_GSZ)
        .equ GN_STSZ,   (GN_NVH << 16)          // a state: the heads', the last three
        .equ GN_STATE,  (GN_STSZ + 48 * GN_NHI) // tokens' lines, fp16
        .equ GN_BIG,    (GN_GRPS << 16)         // k and q, v, o of a job
        .equ GN_TAPS,   (4 * 4 * GN_NHI * 8)
        .equ GN_BYTES,  (GN_SETS * GN_SET + GN_STATES * GN_STATE + 3 * GN_BIG + (GN_GRPS << 13) + GN_TAPS + 4096)
        .if     (GN_SET & 4095) != 0 || (GN_STATE & 4095) != 0 || NPU_BATCH * 16 + GN_HEAD > GN_PLANE
        .error  "gxdn.s: the buffers"
        .endif
        .ifndef GN_MIN
        .equ GN_MIN,    32                      // tokens of a pass at least
        .endif
        .equ GN_LATE_S, 1                       // a job, those before it too, takes
        .ifndef GN_LIMIT_S                      // less; after so much more the GPU
        .equ GN_LIMIT_S, 9                      // counts as hung
        .endif
        .equ GN_STAMP,  EVT_GN                  // in the event page: a job's times and,
        .equ GN_SYNC,   (GN_STAMP + 32)         // behind them, its sync object, a set's
        .equ GN_US,     17                      // us of the GPU a token, about
        .equ GN_ITP,    32                      // planes of an item

        .equ GND_TSD,   0                       // the descriptors' page: TSD, SPD,
        .equ GND_SPD,   0x40                    // the tables of a job's kernels
        .equ GND_FAU,   0x200
        .equ GND_FAUN,  0x80
        .if     GND_FAU + 4 * GN_SETS * GND_FAUN > 4096 || 64 * GN_SETS > 256
        .error  "gxdn.s: GN_SETS"
        .endif

        .equ GNJ_SEQ,   0                       // a job: its number at the GPU (0: not
        .equ GNJ_SYNC,  8                       // there), its sync object, its set, its
        .equ GNJ_SET,   16                      // tokens, the states that it reads
        .equ GNJ_T,     24                      // and writes, the ticks after which it
        .equ GNJ_IN,    32                      // is late
        .equ GNJ_OUT,   40
        .equ GNJ_END,   48
        .equ GNJ_SZ,    64
        .equ GN_RING,   (2 * GN_SETS)

        .text
        .global gn_init, gn_run, gn_even, gn_layer, gn_pass, gn_home, gn_look, gn_report
        .global gn_opt, gn_njob, gn_ndone

// GN_AT rd, sym: rd = the address held at sym
        .macro  GN_AT rd, sym
        ADR_L   \rd, \sym
        ldr     \rd, [\rd]
        .endm

// --- the start --------------------------------------------------------------

// void gn_init(void): --gpu-direct, the device and its queue open (gd_init): the
// kernels, the buffers. Without one of them, or for a model of other sizes, the
// step stays with the threads
gn_init:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        .ifndef GN_ALWAYS
        GN_AT   x9, gd_aopt
        cbz     x9, 9f
        .endif
        ldr     x9, [x19, #CTX_IS_HYB]          // (the NPU opens later)
        cbz     x9, 9f
        ldr     x9, [x19, #CTX_NKH]
        ldr     x10, [x19, #CTX_NVH]
        cmp     x9, #GN_NKH
        b.ne    9f
        cmp     x10, #GN_NVH
        b.ne    9f
        ADR_L   x9, gpu_alloc_limit
        ldr     x10, [x9]
        ldr     x11, =(GN_BYTES + 4096 + 4 * (16384 + 4096))
        add     x10, x10, x11
        str     x10, [x9]
        mov     x0, #4096
        ldr     x1, =GMEM_DATA
        bl      gpu_alloc
        cbz     x0, 9f
        mov     x20, x0
        mov     x10, #0x1F                      // (as gd_init's)
        lsl     x10, x10, #32
        mov     x11, #0x10000000
        lsl     x11, x11, #32
        stp     x10, x11, [x20, #GND_TSD]
        stp     xzr, xzr, [x20, #(GND_TSD + 16)]
        mov     x21, #0
1:      ADR_L   x22, gn_names
        ldr     x9, [x19, #CTX_Q4F]             // dnn, or with silu
        and     x9, x9, #Q4F_SIG
        cmp     x21, #3
        ccmp    x9, #0, #0, eq
        mov     x10, #4
        csel    x10, x10, x21, eq
        ldr     x22, [x22, x10, lsl #3]
        mov     x0, x22
        bl      gx_load_meta
        cbz     x0, 9f
        mov     x0, x22
        add     x1, x20, #GND_SPD
        add     x1, x1, x21, lsl #6
        bl      gx_load_code
        cbz     x0, 9f
        add     x21, x21, #1
        cmp     x21, #4
        b.lo    1b
        ldr     x0, =GN_BYTES
        ldr     x1, =GMEM_DATA_CACHED
        bl      gpu_alloc
        cbz     x0, 9f
        ADR_L   x9, gn_mem
        ldr     x10, =(GN_SETS * GN_SET)
        add     x10, x0, x10                    // the states
        ldr     x11, =(GN_STATES * GN_STATE)
        add     x11, x10, x11                   // k and q, v, o
        stp     x0, x10, [x9]
        ldr     x10, =GN_BIG
        add     x12, x11, x10
        add     x13, x12, x10
        stp     x11, x12, [x9, #16]
        add     x14, x13, x10                   // the numbers, the taps, w
        stp     x13, x14, [x9, #32]
        ldr     x10, =(GN_GRPS << 13)
        add     x14, x14, x10
        ldr     x10, =GN_TAPS
        add     x15, x14, x10
        stp     x14, x15, [x9, #48]
        ADR_L   x9, gn_desc
        str     x20, [x9]
        mov     x10, #1
        ADR_L   x9, gn_ok
        str     x10, [x9]
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .ltorg

// uint64 gn_even(uint64 n x0, uint64 most x1) -> x0: qp_even(n, most), the tokens of
// a pass on the NPU; whole fours of them, still at most `most` and in no more passes
// than fours need, when the prompt that begins has its DeltaNet steps here: gn_run (0
// before the first call), as told by its numbers and the options (gd_aheadp is set).
// Not in a request without the GPU. Keeps x1; x9, x10.
gn_even:
        cbz     x0, 8f
        GN_AT   x9, gx_none
        cbnz    x9, 8f
        .irp    v, gn_ok, gn_opt, gd_aheadp, gd_on
        GN_AT   x9, \v
        cbz     x9, 8f
        .endr
        and     x9, x1, #~3
        cbz     x9, 8f
        mov     x10, #1
        ADR_L   x9, gn_run
        str     x10, [x9]
        stp     x1, x30, [sp, #-16]!
        and     x1, x1, #~3
        bl      qp_even
        ldp     x1, x30, [sp], #16
        add     x0, x0, #3                      // (at most `most`'s whole fours)
        and     x0, x0, #~3
        ret
8:      b       qp_even

// void gn_layer(uint64 kind x0): the prompt's passes come to a layer whose fields of
// qp are set: gn_lay = 1 when its DeltaNet steps are the GPU's: its taps and its
// norm's weight for the kernels. After a failure too: then the threads make every job
// (gn_make), and the prompt's results stay what they are
gn_layer:
        ADR_L   x9, gn_lay
        str     xzr, [x9]
        cbnz    x0, 9f
        GN_AT   x10, gn_run
        cbz     x10, 9f
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x10, #1
        str     x10, [x9]
        ADR_L   x9, gn_cur
        mov     x10, #-1
        str     x10, [x9]
        ADR_L   x19, qp
        ldr     x9, [x19, #QP_CONV]             // [tap][channel] into [16 channels]
        GN_AT   x10, gn_taps                    // [tap][16]
        mov     x0, x10
        mov     x11, #(8 * GN_NHI * 4)          // a tap's bytes
        mov     x12, #(GN_NHI / 2)
1:      mov     x13, x9
        mov     x14, #4
2:      ldp     q0, q1, [x13]
        ldp     q2, q3, [x13, #32]
        stp     q0, q1, [x10], #32
        stp     q2, q3, [x10], #32
        add     x13, x13, x11
        subs    x14, x14, #1
        b.ne    2b
        add     x9, x9, #64
        subs    x12, x12, #1
        b.ne    1b
        ldr     x1, =GN_TAPS
        bl      gpu_cache_clean
        ldr     x9, [x19, #QP_QN]
        GN_AT   x0, gn_w
        mov     x10, x0
        mov     x12, #16
3:      ldp     q0, q1, [x9], #32
        stp     q0, q1, [x10], #32
        subs    x12, x12, #1
        b.ne    3b
        mov     x1, #512
        bl      gpu_cache_clean
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
9:      ret
        .ltorg

// --- a pass -----------------------------------------------------------------

// uint64 gn_pass(uint64 layer x0, uint64 B x1) -> x0: 1: the pass's DeltaNet is made,
// from the outputs of the projection (npu_mm_end was called, b, a and the gates are
// there) to the input of O; 0: it is the threads' (nothing done). Passes in flight:
// other passes go on meanwhile
gn_pass:
        GN_AT   x9, gn_lay
        cbnz    x9, 1f
        mov     x0, #0
        ret
1:      stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        mov     x19, x0
        mov     x20, x1
        and     x21, x20, #3                    // the threads' tokens, the last
        sub     x22, x20, x21
        cmp     x20, #GN_MIN                    // (few: all of them)
        csel    x21, x21, x20, hs
        csel    x22, x22, xzr, hs
        mov     x23, #0
        cbz     x22, 2f
        mov     x0, x22
        bl      gn_go
        mov     x23, x0                         // its job
2:      mov     x24, sp                         // their gates: other passes write
        sub     x9, x24, x21, lsl #9            // qp_gates meanwhile
        mov     sp, x9
        ADR_L   x25, qp_gates
        add     x25, x25, x22, lsl #9
        mov     x0, sp
        mov     x1, x25
        lsl     x2, x21, #9
        bl      gn_copy
        mov     x0, x23
        bl      gn_wait
        GN_AT   x0, npu_slot
        bl      npu_use
        mov     x0, #1
        mov     x1, x20
        mov     x2, x19
        bl      npu_mm_ins
        cbz     x22, 3f
        mov     x0, x23
        bl      gn_take
3:      cbz     x21, 4f
        bl      gn_home
        mov     x0, x25
        mov     x1, sp
        lsl     x2, x21, #9
        bl      gn_copy
        ADR_L   x9, dnb_kh_t0
        str     x22, [x9]
        ADR_L   x0, dnb_kh_item
        mov     x1, #GN_NKH
        bl      tp_for
        ADR_L   x9, dnb_kh_t0
        str     xzr, [x9]
4:      mov     sp, x24
        mov     x0, #1
        ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// void gn_copy(void *d x0, const void *s x1, uint64 n x2): n a multiple of 64, 0 too.
// Leaf, x0-x2, v0-v3.
gn_copy:
        cbz     x2, 9f
1:      ldp     q0, q1, [x1]
        ldp     q2, q3, [x1, #32]
        add     x1, x1, #64
        stp     q0, q1, [x0]
        stp     q2, q3, [x0, #32]
        add     x0, x0, #64
        subs    x2, x2, #64
        b.ne    1b
9:      ret

// uint64 gn_go(uint64 T x0) -> x0: the number of its job: the first T tokens of the
// pass (whole fours): the planes, the gates, on the layer's first pass the states
// into the GPU's memory, the four kernels submitted. A job that cannot be is one
// that failed (gn_look)
gn_go:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x9, gn_njob
        ldr     x20, [x9]
        add     x20, x20, #1
        ADR_L   x19, gn_jobs
        and     x9, x20, #(GN_RING - 1)
        add     x19, x19, x9, lsl #6
        .if     GNJ_SZ != 64
        .error  "gn_go: the jobs"
        .endif
        GN_AT   x9, npu_slot                    // the pass's own set
        ldr     x10, =GN_SET
        GN_AT   x21, gn_mem
        madd    x21, x9, x10, x21
        stp     xzr, xzr, [x19]
        stp     x21, x0, [x19, #GNJ_SET]
        ldr     x11, =GN_STATE
        GN_AT   x12, gn_states
        ADR_L   x22, gn_cur
        ldr     x9, [x22]
        cmp     x9, #0
        csel    x10, xzr, x9, lt                // what it reads, what it writes
        add     x13, x10, #1
        cmp     x13, #GN_STATES
        csel    x13, x13, xzr, lo
        str     x13, [x22]
        madd    x10, x10, x11, x12
        madd    x13, x13, x11, x12
        stp     x10, x13, [x19, #GNJ_IN]
        ADR_L   x14, gn_arg
        str     x19, [x14]
        tbz     x9, #63, 1f
        ADR_L   x0, gn_in_item
        mov     x1, #GN_NVH
        bl      tp_for
1:      bl      gn_gates
        ADR_L   x0, gn_pl_item
        mov     x1, #((GN_PSZ / GN_PLANE) / GN_ITP)
        bl      tp_for
        mov     x0, x19
        bl      gn_submit
        ADR_L   x9, gn_njob
        str     x20, [x9]
        mov     x0, x20
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .ltorg

// gn_in_item(uint64 j x0): value head j's state from the layer's slots into the state
// that the job in gn_arg reads, and 32 planes of the last three tokens' values
gn_in_item:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        GN_AT   x9, gn_arg
        ldr     x20, [x9, #GNJ_IN]
        ADR_L   x9, qp
        ldr     x10, [x9, #QP_S]
        add     x11, x10, #GN_STSZ              // [token][plane][8] f32
        add     x11, x11, x19, lsl #10
        ldr     x12, =GN_STSZ
        add     x12, x20, x12                   // [plane][token][8] fp16
        mov     x13, #(32 * 48)
        madd    x12, x19, x13, x12
        mov     x13, #32
        mov     x14, #(GN_NHI * 32)
1:      mov     x15, x11
        .rept   3
        ldp     q0, q1, [x15]
        fcvtn   v0.4h, v0.4s
        fcvtn2  v0.8h, v1.4s
        str     q0, [x12], #16
        add     x15, x15, x14
        .endr
        add     x11, x11, #32
        subs    x13, x13, #1
        b.ne    1b
        add     x20, x20, x19, lsl #16
        mov     x0, x20
        add     x1, x10, x19, lsl #16
        mov     x2, #65536
        bl      gn_copy
        mov     x0, x20
        mov     x1, #65536
        bl      gpu_cache_clean
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .if     GN_NHI != 32 * GN_NVH
        .error  "gn_in_item: the planes"
        .endif
        .ltorg

// gn_home_item(uint64 j x0): the same way back, from the newest state (gn_arg)
gn_home_item:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        GN_AT   x20, gn_arg
        ADR_L   x9, qp
        ldr     x10, [x9, #QP_S]
        add     x11, x10, #GN_STSZ
        add     x11, x11, x19, lsl #10
        ldr     x12, =GN_STSZ
        add     x12, x20, x12
        mov     x13, #(32 * 48)
        madd    x12, x19, x13, x12
        mov     x13, #32
        mov     x14, #(GN_NHI * 32)
1:      mov     x15, x11
        .rept   3
        ldr     q1, [x12], #16
        fcvtl   v0.4s, v1.4h
        fcvtl2  v1.4s, v1.8h
        stp     q0, q1, [x15]
        add     x15, x15, x14
        .endr
        add     x11, x11, #32
        subs    x13, x13, #1
        b.ne    1b
        add     x20, x20, x19, lsl #16
        mov     x0, x20
        mov     x1, #65536
        bl      gpu_cache_inval
        ADR_L   x9, qp
        ldr     x0, [x9, #QP_S]
        add     x0, x0, x19, lsl #16
        mov     x1, x20
        mov     x2, #65536
        bl      gn_copy
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .ltorg

// void gn_home(void): the layer's states and last tokens back in its slots, if a job
// has newer ones. No pass of the layer before this one is under way
gn_home:
        ADR_L   x9, gn_cur
        ldr     x10, [x9]
        tbz     x10, #63, 1f
        ret
1:      stp     x29, x30, [sp, #-16]!
        mov     x11, #-1
        str     x11, [x9]
        ldr     x11, =GN_STATE
        GN_AT   x12, gn_states
        madd    x10, x10, x11, x12
        ADR_L   x9, gn_arg
        str     x10, [x9]
        ADR_L   x0, gn_home_item
        mov     x1, #GN_NVH
        bl      tp_for
        ldp     x29, x30, [sp], #16
        ret
        .ltorg

// void gn_gates(void): the gates of the job's tokens (gn_arg; qp_gates: [token][b, d]
// [head]) into its set: [four tokens][head] d of the four, b
gn_gates:
        GN_AT   x9, gn_arg
        ldp     x10, x11, [x9, #GNJ_SET]
        ldr     x12, =(GN_PSZ + GN_OSZ)
        add     x0, x10, x12
        mov     x12, x0
        lsl     x1, x11, #8                     // 32 bytes a head, 8 a token
        ADR_L   x9, qp_gates
        lsr     x11, x11, #2
1:      mov     x13, #(GN_NVH / 4)
2:      .irp    t, 0, 1, 2, 3
        ldr     q\t, [x9, #(512 * \t + 256)]    // d of four heads
        .endr
        ldr     q4, [x9]
        ldr     q5, [x9, #512]
        ldr     q6, [x9, #1024]
        ldr     q7, [x9, #1536]
        zip1    v16.4s, v0.4s, v2.4s
        zip2    v17.4s, v0.4s, v2.4s
        zip1    v18.4s, v1.4s, v3.4s
        zip2    v19.4s, v1.4s, v3.4s
        zip1    v20.4s, v16.4s, v18.4s
        zip2    v21.4s, v16.4s, v18.4s
        zip1    v22.4s, v17.4s, v19.4s
        zip2    v23.4s, v17.4s, v19.4s
        zip1    v16.4s, v4.4s, v6.4s
        zip2    v17.4s, v4.4s, v6.4s
        zip1    v18.4s, v5.4s, v7.4s
        zip2    v19.4s, v5.4s, v7.4s
        zip1    v24.4s, v16.4s, v18.4s
        zip2    v25.4s, v16.4s, v18.4s
        zip1    v26.4s, v17.4s, v19.4s
        zip2    v27.4s, v17.4s, v19.4s
        stp     q20, q24, [x12], #32
        stp     q21, q25, [x12], #32
        stp     q22, q26, [x12], #32
        stp     q23, q27, [x12], #32
        add     x9, x9, #16
        subs    x13, x13, #1
        b.ne    2b
        add     x9, x9, #(2048 - 4 * GN_NVH)
        subs    x11, x11, #1
        b.ne    1b
        b       gpu_cache_clean
        .ltorg

// gn_pl_item(uint64 i x0): GN_ITP planes of the projection's outputs for the job in
// gn_arg: the lines of the tokens before (its state's), those of its tokens; the last
// three into the next state
gn_pl_item:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        lsl     x19, x0, #5                     // the first plane
        .if     GN_ITP != 32
        .error  "gn_pl_item: the planes"
        .endif
        GN_AT   x26, gn_arg
        ldp     x20, x21, [x26, #GNJ_SET]       // the set, the tokens
        mov     x9, #GN_PLANE
        madd    x20, x19, x9, x20
        mov     x22, #0                         // token
1:      mov     x0, x22
        bl      npu_lines4
        madd    x23, x19, x1, x0                // the tile's plane
        mov     x24, x1
        sub     x9, x21, x22
        cmp     x4, x9
        csel    x25, x4, x9, lo                 // its tokens
        add     x9, x20, #GN_HEAD
        add     x9, x9, x22, lsl #4
        mov     x10, #GN_ITP
        mov     x11, #GN_PLANE
2:      mov     x0, x9
        mov     x1, x23
        lsl     x2, x25, #4
        bl      gn_copy
        add     x23, x23, x24
        add     x9, x9, x11
        subs    x10, x10, #1
        b.ne    2b
        add     x22, x22, x25
        cmp     x22, x21
        b.lo    1b
        cmp     x19, #GN_NHI                    // z has no history
        b.hs    4f
        ldp     x9, x10, [x26, #GNJ_IN]
        ldr     x11, =GN_STSZ
        mov     x12, #48
        madd    x11, x19, x12, x11
        add     x9, x9, x11
        add     x10, x10, x11
        add     x12, x20, x21, lsl #4           // (its last three lines)
        add     x12, x12, #(GN_HEAD - 48)
        mov     x13, x20
        mov     x14, #GN_ITP
        mov     x15, #GN_PLANE
3:      ldp     q0, q1, [x9]
        ldr     q2, [x9, #32]
        stp     q0, q1, [x13, #(GN_HEAD - 48)]
        str     q2, [x13, #(GN_HEAD - 16)]
        ldp     q0, q1, [x12]
        ldr     q2, [x12, #32]
        stp     q0, q1, [x10]
        str     q2, [x10, #32]
        add     x9, x9, #48
        add     x10, x10, #48
        add     x12, x12, x15
        add     x13, x13, x15
        subs    x14, x14, #1
        b.ne    3b
4:      mov     x22, #GN_ITP
5:      mov     x0, x20
        lsl     x1, x21, #4
        add     x1, x1, #GN_HEAD
        bl      gpu_cache_clean
        mov     x9, #GN_PLANE
        add     x20, x20, x9
        subs    x22, x22, #1
        b.ne    5b
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .ltorg

// gn_out_item(uint64 j x0): value head j's planes of the job's outputs (gn_arg) into
// the input of O
gn_out_item:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        lsl     x19, x0, #4
        GN_AT   x9, gn_arg
        ldp     x20, x21, [x9, #GNJ_SET]
        ldr     x9, =GN_PSZ
        add     x20, x20, x9
        add     x20, x20, x19, lsl #12
        mov     x22, #16
0:      mov     x0, x20
        lsl     x1, x21, #4
        bl      gpu_cache_inval
        add     x20, x20, #4096
        subs    x22, x22, #1
        b.ne    0b
        sub     x20, x20, #(16 * 4096)
1:      mov     x0, x22
        bl      npu_lines4
        madd    x23, x19, x3, x2
        mov     x24, x3
        sub     x9, x21, x22
        cmp     x4, x9
        csel    x25, x4, x9, lo
        add     x9, x20, x22, lsl #4
        mov     x10, #16
2:      mov     x0, x23
        mov     x1, x9
        lsl     x2, x25, #4
        bl      gn_copy
        add     x23, x23, x24
        add     x9, x9, #4096
        subs    x10, x10, #1
        b.ne    2b
        add     x22, x22, x25
        cmp     x22, x21
        b.lo    1b
        ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .ltorg

// void gn_submit(job *x0): its tables, its four kernels
gn_submit:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        ldp     x20, x21, [x19, #GNJ_SET]       // the set, the tokens
        GN_AT   x9, gn_mem
        sub     x9, x20, x9
        ldr     x10, =GN_SET
        udiv    x24, x9, x10                    // its number
        GN_AT   x22, gn_desc
        add     x23, x22, #GND_FAU
        add     x23, x23, x24, lsl #9
        .if     4 * GND_FAUN != 512
        .error  "gn_submit: the tables"
        .endif
        ADR_L   x9, gn_fau                      // the constants
        mov     x10, x23
        mov     x11, #64
1:      ldr     x12, [x9], #8
        str     x12, [x10], #8
        subs    x11, x11, #1
        b.ne    1b
        ADR_L   x9, gn_mem
        ldp     x10, x11, [x9, #16]             // k and q, v
        ldp     x12, x13, [x9, #32]             // o, the numbers
        ldp     x14, x15, [x9, #48]             // the taps, w
        stp     x20, x14, [x23]                 // dnc
        str     x10, [x23, #16]
        str     x11, [x23, #88]
        ldr     x9, =(GN_PSZ + GN_OSZ)
        add     x9, x20, x9
        add     x16, x23, #GND_FAUN             // dnk
        stp     x10, x9, [x16]
        str     x13, [x16, #16]
        add     x16, x16, #GND_FAUN             // dnh4
        ldp     x9, x17, [x19, #GNJ_IN]
        stp     x17, x9, [x16]
        stp     x10, x11, [x16, #16]
        stp     x13, x12, [x16, #32]
        lsr     x9, x21, #2
        str     x9, [x16, #48]
        add     x16, x16, #GND_FAUN             // dnn
        ldr     x9, =(GN_NHI * GN_PLANE)
        add     x9, x20, x9
        stp     x12, x9, [x16]
        ldr     x9, =GN_PSZ
        add     x9, x20, x9
        str     x9, [x16, #16]
        str     x15, [x16, #88]
        ADR_L   x9, g_ctx
        ldr     w9, [x9, #CTX_RMS_EPS]
        str     w9, [x16, #116]
        GN_AT   x9, gd_on                       // (not behind one that failed)
        cbz     x9, 9f
        GN_AT   x9, gn_bad
        cbnz    x9, 9f
        ADR_L   x9, gpu_st
        ldr     x9, [x9, #GS_EVT_CPU]
        add     x0, x9, #GN_STAMP
        add     x0, x0, x24, lsl #6
        bl      gx_begin
        mov     x9, #GN_SYNC                    // (its own: a pass may wait for its
        add     x9, x9, x24, lsl #6             // experts while more batches of them
        ADR_L   x10, gpu_sync_at                // are handed in than gpu_sync_off has
        str     x9, [x10]                       // objects: an error would be lost)
        mov     x20, #0
2:      ADR_L   x9, gn_disp                     // entries, workgroups a group
        add     x9, x9, x20, lsl #3
        ldp     w2, w3, [x9]
        lsr     x10, x21, #2
        mul     x3, x3, x10
        mov     x11, #(8 * GN_NVH)              // (dnh4: all heads' warps)
        cmp     x3, #0
        csel    x3, x3, x11, ne
        add     x1, x23, x20, lsl #7
        orr     x2, x1, x2, lsl #56
        add     x0, x22, #GND_SPD
        add     x0, x0, x20, lsl #6
        add     x1, x22, #GND_TSD
        bl      gx_emit
        add     x20, x20, #1
        cmp     x20, #4
        b.lo    2b
        bl      gx_end
        cbz     x2, 9f                          // (an error, but in the ring: it is waited
        mov     x20, x0                         // for: the GPU may write to its buffers)
        ADR_L   x9, gpu_st
        ldr     x9, [x9, #GS_EVT_CPU]
        add     x1, x9, #GN_SYNC
        add     x1, x1, x24, lsl #6
        stp     x20, x1, [x19, #GNJ_SEQ]
        mrs     x9, cntfrq_el0
        .if     GN_LATE_S != 1
        .error  "gn_submit: GN_LATE_S"
        .endif
        mrs     x10, cntvct_el0
        add     x9, x9, x10
        str     x9, [x19, #GNJ_END]
        GN_AT   x9, gd_tpu                      // (gd_qend: what the GPU has to do)
        mov     x11, #GN_US
        mul     x9, x9, x11
        mul     x9, x9, x21
        ADR_L   x11, gd_qend
        ldr     x12, [x11]
        cmp     x12, x10
        csel    x12, x12, x10, hi
        add     x12, x12, x9
        str     x12, [x11]
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .ltorg

// void gn_look(void): gn_ndone: the jobs up to it are done. The first that failed is
// gn_bad (0: none): it and all behind it are the threads' (gn_make), and count as done
// only when the GPU has none of them any more: they are made in the same buffers. A
// job that the GPU does not end in GN_LIMIT_S: nobody knows what it still writes: the
// end of the process (as gd_await). That the driver has told of an error (gpu_dead) is
// not the end of a job: after a fault the group goes on with those behind it, and of
// one that it ends it tells before the GPU has stopped. Nor is an error in a job's
// sync object: the driver only acknowledges a fault (mali_kbase_csf.c: handle_fault_
// event), it stops and flushes nothing, and what the stream leaves out while it is in
// error (the job's own flush) is the firmware's: lines of dnn's may still be in the
// GPU's L2, to reach the NPU's input later. So after such a job one more goes behind
// all that the GPU has (gn_bar_go): nothing but a wait for the scoreboard, the flush
// and a sync object, after the error's barrier. Only when that ends, without an error,
// do the jobs from gn_bad on count as done: until then no pass goes on to its slot's
// shared buffer. It is looked at as a job is: one that does not end in GN_LIMIT_S, or
// ends with an error, is the end of the process (gn_dead). x0-x18 may change.
gn_look:
        ADR_L   x9, gn_njob
        ldp     x10, x11, [x9]                  // (gn_ndone: the caller's)
        ldp     x12, x11, [x9, #16]             // gn_bad, gn_seen
1:      cmp     x11, x10
        b.hs    7f
        add     x13, x11, #1
        ADR_L   x14, gn_jobs
        and     x15, x13, #(GN_RING - 1)
        add     x14, x14, x15, lsl #6
        ldp     x15, x16, [x14, #GNJ_SEQ]
        cbz     x15, 4f                         // the GPU never had it
        ADR_L   x17, gpu_st
        ldr     x17, [x17, #GS_EVT_CACHED]
        cbz     x17, 2f
        dc      civac, x16
        dsb     sy
2:      ldr     x17, [x16]                      // the value and its error at once
        sub     w16, w17, w15
        tbz     w16, #31, 3f
        ldr     x14, [x14, #GNJ_END]            // under way
        mrs     x15, cntvct_el0
        subs    x15, x15, x14
        b.hs    8f
        ret
3:      lsr     x17, x17, #32
        cbz     x17, 32f
        ADR_L   x16, gn_bar                     // an error: that the job has ended does
        ldr     x17, [x16]                      // not say that the GPU has written all
        cmp     x17, x13                        // of it (gn_need); in the job behind
        b.eq    gn_dead                         // them all: nothing says so any more
        mov     x17, #1
        str     x17, [x16, #8]
        b       4f
32:     cbnz    x12, 5f                         // (made from what a bad one left)
        str     x13, [x9, #8]
        b       5f
4:      cbnz    x12, 5f
        mov     x12, x13
        str     x12, [x9, #16]
5:      mov     x11, x13
        str     x11, [x9, #24]
        b       1b
7:      cbz     x12, 9f
        ADR_L   x13, gn_bar                     // all that the GPU had is looked at. One of
        ldp     x14, x15, [x13]                 // them ended with an error: the job behind
        cmp     x15, #0                         // them first (it comes back to the caller,
        ccmp    x14, #0, #0, ne                 // gn_ndone as it is), and when it is here
        b.eq    gn_bar_go                       // (seen as they are) it has ended well
        str     x10, [x9, #8]
9:      ret
8:      ADR_L   x9, gn_late                     // late (x14: which): GN_LIMIT_S from the
        ldp     x10, x11, [x9]                  // first look on that finds it so, without the
        ldr     x12, [x9, #16]                  // time in which the process was stopped
        mrs     x13, cntfrq_el0                 // (and has the device told of an error?)
        cmp     x10, x14
        b.eq    81f
        str     x14, [x9]
        SPIN_FROM x12, x11, x13, GN_LIMIT_S
        b       82f
81:     lsr     x13, x13, #2
        SPIN_LEFT x12, x11, x13, x15
        b.ls    gd_hang
82:     stp     x11, x12, [x9, #8]
        b       gpu_drain

// gn_bar_go: gn_look's, on the main thread: after a job that ended with an error, when
// every job that the GPU had has been looked at: the job behind them all. Empty: the
// wait for every scoreboard slot (what a job that failed may have left under way), the
// GPU's caches cleaned and invalidated and the wait for that (gx_end), its sync object
// with the error of what came before, the error's barrier. In the ring it follows
// every accepted GN job. We rely on completion of the wait and flush before
// the successful sync to exclude late GN writes from L2. This is job gn_njob + 1,
// seen by gn_look as the others are; no pass waits for it by its number, all wait for
// gn_ndone. Its times and sync object are those of the set of gn_bad: that pass is put
// aside until this ends, and no GN job is handed in any more. The GPU's thread may be in
// gpu.s meanwhile: gx_begin .. gx_end (gx_lock). A job that the ring does not take
// proves nothing: gn_dead.
gn_bar_go:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        bl      gd_stop                         // (disable new work. An expert batch may already be in flight)
        ADR_L   x9, gn_njob
        ldr     x20, [x9]
        add     x20, x20, #1                    // its number
        ADR_L   x19, gn_jobs
        and     x9, x20, #(GN_RING - 1)
        add     x19, x19, x9, lsl #6
        .if     GNJ_SZ != 64 || GN_RING < GN_SETS + 1
        .error  "gn_bar_go: the jobs"
        .endif
        stp     xzr, xzr, [x19]
        stp     xzr, xzr, [x19, #16]
        stp     xzr, xzr, [x19, #32]
        stp     xzr, xzr, [x19, #48]
        GN_AT   x9, gn_bad                      // the set of the first that failed
        ADR_L   x10, gn_jobs
        and     x9, x9, #(GN_RING - 1)
        add     x10, x10, x9, lsl #6
        ldr     x9, [x10, #GNJ_SET]
        GN_AT   x10, gn_mem
        sub     x9, x9, x10
        ldr     x10, =GN_SET
        udiv    x21, x9, x10
        ADR_L   x9, gpu_st
        ldr     x9, [x9, #GS_EVT_CPU]
        add     x0, x9, #GN_STAMP
        add     x0, x0, x21, lsl #6
        bl      gx_begin
        bl      gpu_cs_wait_all
        mov     x9, #GN_SYNC
        add     x9, x9, x21, lsl #6
        ADR_L   x10, gpu_sync_at
        str     x9, [x10]
        bl      gx_end
        cbz     x2, gn_dead
        ADR_L   x9, gpu_st
        ldr     x9, [x9, #GS_EVT_CPU]
        add     x1, x9, #GN_SYNC
        add     x1, x1, x21, lsl #6
        stp     x0, x1, [x19, #GNJ_SEQ]
        mrs     x9, cntfrq_el0                  // (GN_LATE_S, as gn_submit)
        mrs     x10, cntvct_el0
        add     x9, x9, x10
        str     x9, [x19, #GNJ_END]
        ADR_L   x9, gn_bar
        str     x20, [x9]
        ADR_L   x9, gn_njob
        str     x20, [x9]
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .ltorg

// gn_dead: nothing can say any more that the GPU has stopped writing to the buffers it
// uses for DeltaNet: a message and the end of the process (as gd_hang), before a
// pass goes on with one of them. The kernel ends the group and takes the GPU's
// mappings away when the process is gone; no call of the driver here, none of them
// tells whether it did (mali_kbase_csf.c: kbase_csf_queue_group_terminate is void).
gn_dead:
        ADR_L   x0, gnm_dead
        b       hw_end                          // (npu.s)

// void gn_wait(uint64 job x0): until the job is done, 0: until the pass's turn comes:
// other passes in flight go on (fl_gwait), or here
gn_wait:
        ADR_L   x9, fl_act
        ldp     x9, x10, [x9]
        cmp     x9, #0
        ccmp    x10, #0, #0, ne
        b.eq    fl_gwait
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
1:      bl      gn_look
        GN_AT   x9, gn_ndone
        cmp     x19, x9
        b.ls    2f
        ADR_L   x0, gn_nap
        mov     x1, #0
        mov     x8, #SYS_nanosleep
        svc     #0
        b       1b
2:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gn_take(uint64 job x0): a job is done: its outputs into the input of O; the
// threads make them first if it failed
gn_take:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x20, x0
        ADR_L   x19, gn_jobs
        and     x9, x0, #(GN_RING - 1)
        add     x19, x19, x9, lsl #6
        ADR_L   x9, gn_arg
        str     x19, [x9]
        GN_AT   x9, gn_bad
        cbz     x9, 1f
        cmp     x20, x9
        b.lo    1f
        bl      gn_make
        b       2f
1:      GN_AT   x9, gn_mem                      // its times
        ldr     x10, [x19, #GNJ_SET]
        sub     x9, x10, x9
        ldr     x10, =GN_SET
        udiv    x9, x9, x10
        ADR_L   x10, gpu_st
        ldr     x10, [x10, #GS_EVT_CPU]
        add     x10, x10, #GN_STAMP
        add     x19, x10, x9, lsl #6
        mov     x0, x19
        mov     x1, #64
        bl      gpu_cache_inval
        ldr     x9, [x19]
        ldr     x10, [x19, #16]
        ADR_L   x11, gn_cnt
        ldp     x12, x13, [x11]
        subs    x9, x10, x9
        csel    x9, x9, xzr, hi
        add     x12, x12, #1
        add     x13, x13, x9
        stp     x12, x13, [x11]
2:      ADR_L   x0, gn_out_item
        mov     x1, #GN_NVH
        bl      tp_for
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .ltorg

// void gn_make(void): the job in gn_arg on the threads, as the GPU would have done it
gn_make:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        GN_AT   x9, gn_failed
        cbnz    x9, 1f
        ADR_L   x9, gn_failed
        mov     x10, #1
        str     x10, [x9]
        bl      gd_stop
        mov     x0, #2
        ADR_L   x1, gnm_fail
        bl      write_cstr
1:      GN_AT   x19, gn_arg
        ldr     x0, [x19, #GNJ_IN]
        ldr     x1, =GN_STSZ
        bl      gpu_cache_inval
        ldr     x19, [x19, #GNJ_T]
        lsr     x19, x19, #2
        .irp    f, gn_mc_item, gn_mk_item, gn_mh_item, gn_mn_item
        ADR_L   x0, \f
        mov     x1, x19
        .ifc    \f, gn_mh_item
        mov     x1, #GN_NVH
        .endif
        bl      tp_for
        .endr
        .irp    b, gn_kq, gn_v, gn_o            // what one kernel leaves to the next is of
        GN_AT   x0, \b                          // all jobs: no line of it may stay in the
        lsl     x1, x19, #16                    // caches, to reach the memory later, over
        bl      gpu_cache_inval                 // what the GPU writes for another one
        .endr
        GN_AT   x0, gn_num
        lsl     x1, x19, #13
        bl      gpu_cache_inval
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .ltorg

// gn_mc_item, gn_mk_item, gn_mn_item(uint64 g x0): dnc, dnk, dnn of a group of four
// tokens; gn_mh_item(uint64 j x0): dnh4 of a value head (gxdnc.s)
        .macro  GN_MAKE name, fn, k, n
\name:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        bl      gn_table
        add     x21, x0, #(\k * GND_FAUN)
        mov     x20, #0
1:      mov     x0, x21
        mov     x1, x19
        mov     x2, x20
        bl      \fn
        add     x20, x20, #1
        cmp     x20, #\n
        b.lo    1b
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .endm
        GN_MAKE gn_mc_item, dnt_c, 0, 64
        GN_MAKE gn_mk_item, dnt_k, 1, GN_NKH
        GN_MAKE gn_mh_item, dnt_h, 2, 1
        GN_MAKE gn_mn_item, dnt_n, 3, GN_NVH

// gn_table -> x0: the tables of the job in gn_arg. Leaf.
gn_table:
        GN_AT   x9, gn_arg
        ldr     x9, [x9, #GNJ_SET]
        GN_AT   x10, gn_mem
        sub     x9, x9, x10
        ldr     x10, =GN_SET
        udiv    x9, x9, x10
        GN_AT   x0, gn_desc
        add     x0, x0, #GND_FAU
        add     x0, x0, x9, lsl #9
        ret
        .ltorg

// void gn_report(void): after a prompt, a line about the GPU's DeltaNet, and the
// counts from zero
gn_report:
        ADR_L   x9, gn_cnt
        ldr     x10, [x9]
        cbnz    x10, 1f
        ret
1:      stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ldp     x19, x20, [x9]
        stp     xzr, xzr, [x9]
        mov     x0, #2
        ADR_L   x1, gnm_rep
        bl      write_cstr
        mov     x0, #2
        mov     x1, x19
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gnm_rep2
        bl      write_cstr
        mrs     x9, cntfrq_el0
        mov     x10, #1000
        mul     x1, x20, x10
        udiv    x1, x1, x9
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gnm_rep3
        bl      write_cstr
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .section .rodata.gxdn, "a"
        .balign 8
gn_names: .quad gnn_c, gnn_k, gnn_h, gnn_n, gnn_s
gn_disp: .word  16, 32, 8, 4, 8, 0, 16, 8       // table entries, workgroups for four
                                                // tokens (0: for the pass), by kernel
// the tables' constants by kernel, 16 entries each; 0: gn_submit's
        .macro  GN_GATE                         // u3 .. u10 of shaders/gate.inc
        .word   0x42AEAC50, 0x3FB8AA3B          // -exp_lo, log2e
        .word   0x3F318000, 0xB95E8083          // ln2
        .word   0x3AB60B61, 0x3C088889          // 1/720, 1/120
        .word   0x3D2AAAAB, 0x3E2AAAAB          // 1/24, 1/6
        .word   0x3EF0F0F1, 0x3FB4B4B5          // 8/17, 24/17
        .word   0x3F000000, 0x3C010204          // 1/2, 1/127
        .word   0, 0x71800000                   // 2^100
        .word   0x0D800000, 0x0D800000          // 2^-100, its bits
        .endm
gn_fau:
        .quad   0, 0, 0
        GN_GATE
        .quad   0                               // v
        .word   0x3FFFFFFF, 0x3F000001
        .quad   0, 0, 0
        .quad   0, 0, 0                         // dnk
        .word   0x5F3759DF, 0xFFFFFE00
        .word   0x3F000000, 0
        .word   0x3DB504F3, 0x358637BD          // 1/sqrt(128), 1e-6
        .skip   8 * 10
        .skip   8 * 16                          // dnh4
        .quad   0, 0, 0                         // dnn
        GN_GATE
        .quad   0
        .word   0x3FFFFFFF, 0x3F000001
        .word   0x5F3759DF, 0xFFFFFE00
        .word   0x3C000000, 0                   // 1/128, eps
        .quad   0
        .if     . - gn_fau != 512
        .error  "gn_fau"
        .endif
gn_nap: .quad   0, 50000                        // 50 us
gnn_c:  .asciz  "dnc"
gnn_k:  .asciz  "dnk"
gnn_h:  .asciz  "dnh4"
gnn_n:  .asciz  "dnn"
gnn_s:  .asciz  "dnn_silu"
gnm_fail: .asciz "gpu-direct: a job of DeltaNet's failed: from now on it stays on the threads\n"
gnm_dead:
        .ascii  "gpu-direct: the GPU does not confirm that DeltaNet's jobs have ended: "
        .asciz  "the engine ends\n"
gnm_rep: .asciz "gpu-direct: DeltaNet of "
gnm_rep2: .asciz " passes, the GPU at it "
gnm_rep3: .asciz " ms\n"

        .data
        .balign 8
gn_opt: .quad   0                               // 1: DeltaNet's steps on the GPU where
                                                // the experts are ahead (gd_aheadp)
gn_cur: .quad   -1                              // the newest state, -1: the slots have it
        .bss
        .balign 8
gn_late: .skip  24                              // gn_look: the late job's GNJ_END, the
                                                // clock at the last look, what is left
        .balign 64
gn_jobs: .skip  GNJ_SZ * GN_RING
gn_njob: .skip  8                               // the jobs so far; those done; the
gn_ndone: .skip 8                               // first that failed (0: none): in this
gn_bad: .skip   8                               // order; those looked at (gn_look)
gn_seen: .skip  8
gn_mem: .skip   8                               // the sets
gn_states: .skip 8                              // (in this order from gn_mem on:
gn_kq:  .skip   8                               // gn_init, gn_submit)
gn_v:   .skip   8
gn_o:   .skip   8
gn_num: .skip   8
gn_taps: .skip  8
gn_w:   .skip   8
gn_desc: .skip  8
gn_ok:  .skip   8                               // 1: the kernels and buffers are there
gn_run: .skip   8                               // in the prompt under way they are used,
gn_lay: .skip   8                               // in the layer
gn_arg: .skip   8                               // for the items: the job, a state
gn_failed: .skip 8
gn_cnt: .skip   16                              // jobs, their ticks
gn_bar: .skip   8                               // the job behind all after a failure (0:
gn_need: .skip  8                               // none); 1: a job ended with an error (in
                                                // this order: gn_look)
