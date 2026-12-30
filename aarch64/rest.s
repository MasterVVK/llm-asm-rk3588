// ============================================================================
// rest.s — --rest C: short rests in the work that keep a board at C degrees
//
// A long prompt or a long answer heats a board with a small heatsink: on an
// RK3588 the cores take some 10 C within the first second, the rest of the
// board 30 C and more in the minutes after it. Waiting before each request
// until the board is cool, and then working at full speed to the end, takes far
// more time than the work itself when one request follows another, and a long
// answer goes over any limit all the same. So the pool's main thread looks at
// the board's sensors between two layers, and two batches of the MTP block's
// entries (every REST_LOOK_US at most), and while the hottest of them shows more
// than C degrees it sleeps, and with it the pool, until that one is a little
// lower: tens of milliseconds, as the cores give back what they took in as short
// a time. Nothing that is computed changes.
//
// The memory's clock falls as well when nobody reads it, and comes back only
// after the governor's next look with work (every 50 ms on the RK3588). So a
// prompt's rests are fewer and longer (REST_READ) than an answer's
// (REST_BACK): by a model of the board's heat and of that governor a long
// prompt then takes a sixth less at the same temperature, and an answer, with
// its longer turns at the memory, does not.
//
// A rest is no longer than REST_MOST times the work before it: when something
// else heats the board, or a sensor is stuck, the engine goes on at a quarter
// of its speed.
//
// --soc-rest FILE HI LO: a prompt that stands still for one sensor's sake
//
// One prompt after another, with no time between them to cool down, heats the
// heatsink, and then the part of the chip that FILE measures goes on rising
// while a long one is read. Before each layer of a prompt (q35_prefill: every
// pass of the layer before is done, the NPU has no job, and what the GPU was
// given it ends by itself) the main thread reads FILE, and at more than HI
// degrees it sleeps, and with it the pool, until FILE shows LO at most: one
// rest SOC_ONE seconds at most, those of a request SOC_ALL together (--soc-
// rest-most), after which it is read as without the option. A file that gives
// no number counts as hot. With --serve a byte on stdin ends a rest, and the
// request has no other: who asked has left, or another one waits. Nothing
// rests while answers are under way beside the prompt (joint.s), which would
// stand still as well. Passes and their order are the same, so are the bits.
// ============================================================================
        .include "constants.s"

        .equ REST_ZONES,   16           // thermal_zone0 to thermal_zone15
        .equ REST_LOOK_US, 40000        // between two looks at least
        .equ REST_WORK_US, 1000000      // the work before a look counts as no more
        .equ REST_MOST,    3
        .equ REST_BACK,    500          // 1/1000 C below C, an answer: a step of
                                        // the RK3588's sensors is 923
        .equ REST_READ,    3000         // a prompt

        .text
        .global rest_init, rest_look, rest_report, rest_start, rest_ms
        .global soc_deg, soc_init, soc_start, soc_most, soc_ms, soc_look, soc_path, soc_hi, soc_one_s, soc_all_s

// uint64 rest_init(uint64 c x0) -> the hottest sensor in 1/1000 C, from now on
// rests are made at more than c degrees; 0: no sensor can be read
rest_init:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADR_L   x19, rest_max
        mov     x1, #1000
        mul     x0, x0, x1
        str     x0, [x19]
        mov     x20, #0                 // the zone
        mov     x21, #0                 // those that are there
1:      ADR_L   x0, rest_num            // its number, one digit or two
        mov     w1, #'0'
        cmp     x20, #10
        b.lo    2f
        mov     w2, #'1'
        strb    w2, [x0], #1
        sub     w1, w1, #10
2:      add     w1, w1, w20
        strb    w1, [x0], #1
        ADR_L   x1, rest_file
        ldr     x1, [x1]
        str     x1, [x0]
        ADR_L   x0, rest_path
        bl      sys_open_ro
        tbnz    x0, #63, 3f
        ADR_L   x1, rest_fd
        str     w0, [x1, x21, lsl #2]
        add     x21, x21, #1
3:      add     x20, x20, #1
        cmp     x20, #REST_ZONES
        b.lo    1b
        str     x21, [x19, #(rest_zones - rest_max)]
        bl      rest_hot
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// uint64 rest_hot(void) -> the hottest sensor in 1/1000 C (0: none can be read;
// one below zero counts as 0)
rest_hot:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADR_L   x19, rest_fd
        ADR_L   x20, rest_zones
        ldr     x20, [x20]
        mov     x21, #0
1:      cbz     x20, 4f
        sub     x20, x20, #1
        ldr     w0, [x19], #4
        add     x1, sp, #48
        mov     x2, #16
        mov     x3, #0
        SYSCALL SYS_pread64
        cmp     x0, #0
        b.le    1b
        add     x1, sp, #48             // its digits, to the end of the line
        add     x2, x1, x0
        mov     x0, #0
        mov     x5, #10
2:      ldrb    w3, [x1], #1
        sub     w3, w3, #'0'
        cmp     w3, #9
        b.hi    3f
        madd    x0, x0, x5, x3
        cmp     x1, x2
        b.lo    2b
3:      cmp     x0, x21
        csel    x21, x0, x21, hi
        b       1b
4:      mov     x0, x21
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #64
        ret

// void rest_look(uint64 n): on the pool's main thread, between two layers of n
// tokens: MOE_SMALL at most are answers'
rest_look:
        ADR_L   x9, rest_max
        ldr     x10, [x9]
        cbz     x10, 1f                 // without --rest
        mrs     x11, cntvct_el0
        ldr     x12, [x9, #(rest_next - rest_max)]
        cmp     x11, x12
        b.hs    2f
1:      ret
2:      stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x12, #REST_BACK
        mov     x13, #REST_READ
        cmp     x0, #MOE_SMALL          // (an answer's tokens, or several's)
        csel    x12, x12, x13, ls
        sub     x23, x10, x12           // a rest ends there
        mov     x19, x9
        mov     x20, x11                // now
        mrs     x22, cntfrq_el0
        bl      rest_hot
        ldr     x9, [x19, #(rest_top - rest_max)]
        cmp     x0, x9
        csel    x9, x0, x9, hi
        str     x9, [x19, #(rest_top - rest_max)]
        ldr     x9, [x19]
        cmp     x0, x9
        b.ls    5f                      // cool enough
        ldr     x9, =1000000            // until then at most: REST_MOST times
        ldr     x10, =REST_WORK_US      // the work since the last look
        mul     x10, x10, x22
        udiv    x10, x10, x9
        ldr     x11, [x19, #(rest_last - rest_max)]
        sub     x11, x20, x11
        cmp     x11, x10
        csel    x11, x11, x10, lo
        mov     x10, #REST_MOST
        madd    x21, x11, x10, x20
3:      mov     x0, #0                  // no descriptors: a sleep of 10 ms
        mov     x1, #0
        ADR_L   x2, rest_nap
        mov     x3, #0
        mov     x4, #0
        SYSCALL SYS_ppoll
        bl      rest_hot
        cmp     x0, x23
        mrs     x11, cntvct_el0
        b.ls    4f
        cmp     x11, x21
        b.lo    3b
4:      ldp     x9, x10, [x19, #(rest_n - rest_max)]
        add     x9, x9, #1
        add     x10, x10, x11
        sub     x10, x10, x20
        stp     x9, x10, [x19, #(rest_n - rest_max)]
        mov     x20, x11
5:      ldr     x9, =1000000
        ldr     x10, =REST_LOOK_US
        mul     x10, x10, x22
        udiv    x10, x10, x9
        add     x10, x10, x20
        stp     x20, x10, [x19, #(rest_last - rest_max)]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldr     x23, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// void rest_start(void): --serve, a request begins: the rests until now were none
// of its own (the MTP block's entries may have come after an answer: srv_trim),
// and the time until now is no work before its first rest. As rest_ms
rest_start:
        ADR_L   x9, rest_max
        mrs     x10, cntvct_el0
        str     x10, [x9, #(rest_last - rest_max)]

// uint64 rest_ms(void) -> the ms of the rests since the last call; clobbers x0
// and x9 to x11 alone
rest_ms:
        ADR_L   x9, rest_max
        ldp     x0, x10, [x9, #(rest_ticks - rest_max)]
        str     x0, [x9, #(rest_told - rest_max)]
        sub     x0, x0, x10
rest_in_ms:                             // x0 ticks
        mov     x10, #1000
        mul     x0, x0, x10
        mrs     x10, cntfrq_el0
        udiv    x0, x0, x10
        ret

// void rest_report(void): "[asm-llm] rest   : 12 rests, 840 ms, the hottest
// sensor 85 C" on stderr (nothing without --rest)
rest_report:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        ADR_L   x19, rest_max
        ldr     x9, [x19]
        cbz     x9, 9f
        mov     x0, #2
        ADR_L   x1, msg_rest1
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x19, #(rest_n - rest_max)]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_rest2
        bl      write_cstr
        ldr     x0, [x19, #(rest_ticks - rest_max)]
        ldr     x9, [x19, #(soc_ticks - rest_max)]      // (not --soc-rest's)
        sub     x0, x0, x9
        bl      rest_in_ms
        mov     x1, x0
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_rest3
        bl      write_cstr
        ldr     x1, [x19, #(rest_top - rest_max)]
        add     x1, x1, #500
        mov     x2, #1000
        udiv    x1, x1, x2
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_rest4
        bl      write_cstr
9:      ldr     x9, [x19, #(soc_fd - rest_max)]         // "[asm-llm] soc rest: 3 rests,
        cbz     x9, 8f                                  // 12840 ms, the file 84 C at most,
        mov     x0, #2                                  // 0 looks without a number"
        ADR_L   x1, msg_soc5
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x19, #(soc_n - rest_max)]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_rest2
        bl      write_cstr
        ldr     x0, [x19, #(soc_ticks - rest_max)]
        bl      rest_in_ms
        mov     x1, x0
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_soc6
        bl      write_cstr
        ldr     x1, [x19, #(soc_top - rest_max)]
        add     x1, x1, #500
        mov     x2, #1000
        udiv    x1, x1, x2
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_soc7
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x19, #(soc_bad - rest_max)]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_soc8
        bl      write_cstr
8:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 soc_deg(float c s0) -> x0: c in 1/1000 C, or 0 when it is not from 30
// to 110. Leaf, x9 to x11.
soc_deg:
        mov     w9, #1000
        scvtf   s1, w9
        fmul    s0, s0, s1
        fcvtns  x0, s0
        mov     x9, #30000
        sub     x10, x0, x9
        ldr     x11, =80000
        cmp     x10, x11
        csel    x0, x0, xzr, ls
        ret

// uint64 soc_init(uint64 lo x0) -> 0: from now on a prompt rests at more than
// soc_hi until lo (both 1/1000 C), by the file soc_path, which is said on
// stderr with what it shows now; 1: lo is not below soc_hi; 2: the file gives
// no number
soc_init:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, soc_fd
        ldr     x9, [x19, #(soc_hi - soc_fd)]
        mov     x20, #1
        cmp     x0, x9
        b.hs    9f
        str     x0, [x19, #(soc_lo - soc_fd)]
        mov     x20, #2
        ldr     x0, [x19, #(soc_path - soc_fd)]
        bl      sys_open_ro
        tbnz    x0, #63, 9f
        add     x0, x0, #1
        str     x0, [x19]
        bl      soc_read
        cmn     x0, #1
        b.ne    1f
        str     xzr, [x19]
        b       9f
1:      mov     x20, x0
        bl      soc_most
        mov     x0, #2
        ADR_L   x1, msg_soc1
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x19, #(soc_hi - soc_fd)]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_soc2
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x19, #(soc_lo - soc_fd)]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_soc3
        bl      write_cstr
        mov     x0, #2
        mov     x1, x20
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_soc4
        bl      write_cstr
        mov     x20, #0
9:      mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void soc_start(void): --serve, a request begins: it may rest for soc_all_s
// again, and a byte on stdin ends a rest. soc_most: after the options, the same
// time without that. Leaf, x9 to x11.
soc_start:
        ADR_L   x9, soc_in
        mov     x10, #1
        str     x10, [x9]
soc_most:
        ADR_L   x9, soc_all_s
        ldr     x10, [x9]
        mrs     x11, cntfrq_el0
        mul     x10, x10, x11
        ADR_L   x9, soc_left
        str     x10, [x9]
        ret

// void soc_ms(uint64 ms x0): the request that began may rest for ms at most, a
// u32 (who sent it has counted the rests of the parts before). Leaf, x9 to x11.
soc_ms:
        mrs     x11, cntfrq_el0
        mul     x10, x0, x11
        mov     x11, #1000
        udiv    x10, x10, x11
        ADR_L   x9, soc_left
        ldr     x11, [x9]
        cmp     x10, x11
        csel    x10, x10, x11, lo
        str     x10, [x9]
        ret

// uint64 soc_read(void) -> x0: the file's number, 1/1000 C (one below zero: 0),
// or -1: it gave none
soc_read:
        stp     x29, x30, [sp, #-32]!
        ADR_L   x9, soc_fd
        ldr     x0, [x9]
        sub     x0, x0, #1
        add     x1, sp, #16
        mov     x2, #16
        mov     x3, #0
        SYSCALL SYS_pread64
        cmp     x0, #0
        b.le    8f
        add     x1, sp, #16
        add     x2, x1, x0
        ldrb    w3, [x1]
        cmp     w3, #'-'
        b.eq    7f
        mov     x0, #0
        mov     x5, #10
        mov     x6, #0                  // its digits
1:      ldrb    w3, [x1], #1
        sub     w3, w3, #'0'
        cmp     w3, #9
        b.hi    2f
        madd    x0, x0, x5, x3
        add     x6, x6, #1
        cmp     x1, x2
        b.lo    1b
2:      cbnz    x6, 9f
        b       8f
7:      mov     x0, #0
        b       9f
8:      mov     x0, #-1
9:      ldp     x29, x30, [sp], #32
        ret

// void soc_look(uint64 n x0): on the pool's main thread, before a layer of a
// prompt's n tokens, when every pass of the layer before is done
soc_look:
        ADR_L   x9, soc_fd
        ldr     x10, [x9]
        cbz     x10, 1f                 // without --soc-rest
        cmp     x0, #MOE_SMALL          // an answer's tokens, or several's
        b.ls    1f
        ADR_L   x10, jn_n               // answers under way beside it
        ldr     x10, [x10]
        cbnz    x10, 1f
        ldr     x10, [x9, #(soc_left - soc_fd)]
        cbnz    x10, 2f
1:      ret
2:      stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x9
        bl      soc_read
        cmn     x0, #1
        b.ne    3f
        ldr     x9, [x19, #(soc_bad - soc_fd)]  // no number: as hot as can be,
        add     x9, x9, #1                      // which is said once
        str     x9, [x19, #(soc_bad - soc_fd)]
        cmp     x9, #1
        b.ne    4f
        mov     x0, #2
        ADR_L   x1, msg_soc_bad
        bl      write_cstr
        b       4f
3:      ldr     x9, [x19, #(soc_top - soc_fd)]
        cmp     x0, x9
        csel    x9, x0, x9, hi
        str     x9, [x19, #(soc_top - soc_fd)]
        ldr     x9, [x19, #(soc_hi - soc_fd)]
        cmp     x0, x9
        b.ls    9f                      // cool enough
4:      mrs     x20, cntvct_el0         // a rest: until x21 at most
        mrs     x9, cntfrq_el0
        ADR_L   x10, soc_one_s
        ldr     x10, [x10]
        mul     x10, x10, x9
        ldr     x11, [x19, #(soc_left - soc_fd)]
        cmp     x10, x11
        csel    x10, x10, x11, lo
        add     x21, x20, x10
        mov     x22, #0                 // 1: a byte waits on stdin
5:      mrs     x9, cntvct_el0          // a nap of 100 ms, or of what is left
        subs    x9, x21, x9
        b.ls    6f
        mrs     x10, cntfrq_el0
        mov     x11, #10
        udiv    x12, x10, x11
        cmp     x9, x12
        csel    x9, x9, x12, lo
        ldr     x11, =1000000000
        mul     x9, x9, x11
        udiv    x9, x9, x10
        stp     xzr, x9, [sp, #72]      // struct timespec
        str     xzr, [sp, #64]          // struct pollfd: fd 0, POLLIN (--serve;
        mov     w0, #1                  // else no descriptor): the nap ends when a
        strh    w0, [sp, #68]           // byte waits there, or at its end
        add     x0, sp, #64
        ldr     x1, [x19, #(soc_in - soc_fd)]
        add     x2, sp, #72
        mov     x3, #0
        mov     x4, #0
        SYSCALL SYS_ppoll
        cmp     x0, #1
        cset    x22, eq
        b.eq    6f
        bl      soc_read
        ldr     x9, [x19, #(soc_lo - soc_fd)]
        cmp     x0, x9                  // (no number: never low enough)
        b.hi    5b
6:      mrs     x23, cntvct_el0
        sub     x24, x23, x20           // its ticks
        ldr     x9, [x19, #(soc_left - soc_fd)]
        subs    x9, x9, x24
        csel    x9, x9, xzr, hi
        cmp     x22, #0                 // (a byte: no other rest in this request)
        csel    x9, x9, xzr, eq
        str     x9, [x19, #(soc_left - soc_fd)]
        ldp     x9, x10, [x19, #(soc_n - soc_fd)]
        add     x9, x9, #1
        add     x10, x10, x24
        stp     x9, x10, [x19, #(soc_n - soc_fd)]
        ADR_L   x9, rest_max            // rest_ms tells them as well, and they
        ldr     x10, [x9, #(rest_ticks - rest_max)]     // are no work before
        add     x10, x10, x24                           // --rest's next look
        str     x10, [x9, #(rest_ticks - rest_max)]
        str     x23, [x9, #(rest_last - rest_max)]
        mov     x0, x24                 // wave.s: the passes that need a part's
        bl      wv_rested               // lists come that much later
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #96
        ret

        .section .rodata
msg_rest1: .asciz "[asm-llm] rest   : "
msg_rest2: .asciz " rests, "
msg_rest3: .asciz " ms, the hottest sensor "
msg_rest4: .asciz " C\n"
msg_soc1: .asciz "[asm-llm] soc rest: a prompt rests at more than "
msg_soc2: .asciz ", until "
msg_soc3: .asciz " (1/1000 C); now "
msg_soc4: .asciz "\n"
msg_soc5: .asciz "[asm-llm] soc rest: "
msg_soc6: .asciz " ms, the file "
msg_soc7: .asciz " C at most, "
msg_soc8: .asciz " looks without a number\n"
msg_soc_bad: .asciz "[asm-llm] soc rest: the file gives no number: that counts as hot\n"
        .balign 8
rest_file: .ascii "/temp\0\0\0"
rest_nap: .quad 0, 10000000

        .data
rest_path: .ascii "/sys/class/thermal/thermal_zone"
rest_num: .skip 16
        .balign 8
soc_one_s: .quad 20                     // --soc-rest-most: seconds of one rest,
soc_all_s: .quad 60                     // of a request's together

        .bss
        .balign 8
rest_max: .skip 8                       // 1/1000 C (0: no --rest)
rest_last: .skip 8                      // the end of the last look or rest, ticks
rest_next: .skip 8                      // no look before then
rest_n:   .skip 8                       // rests
rest_ticks: .skip 8                     // the time they took
rest_told: .skip 8                      // of it told by rest_ms
rest_top: .skip 8                       // the hottest that a look saw, 1/1000 C
rest_zones: .skip 8                     // open sensors
rest_fd:  .skip 4 * REST_ZONES
soc_fd:   .skip 8                       // --soc-rest: the file's descriptor + 1 (0: none)
soc_path: .skip 8                       // its name
soc_hi:   .skip 8                       // a rest at more than that, 1/1000 C,
soc_lo:   .skip 8                       // until that
soc_left: .skip 8                       // ticks that this request may still rest
soc_in:   .skip 8                       // 1: --serve, a byte on stdin ends a rest
soc_n:    .skip 8                       // rests,
soc_ticks: .skip 8                      // the time they took (in rest_ticks too)
soc_top:  .skip 8                       // the most that a look saw, 1/1000 C
soc_bad:  .skip 8                       // looks without a number
