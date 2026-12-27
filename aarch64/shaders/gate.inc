; SPDX-License-Identifier: MIT
; The gates of swq8, dnc and dnn: silu(g) or sigmoid(g) with the bits of the CPU's steps
; (EXP of aarch64/constants.s, then an IEEE division). The user declares the constants as
; swq8.vasm does: ex, ln2, p65, p43, rcp, half, big, tiny, rfix.

; r{\t + 2} = silu(r\g), with \sig = 1 sigmoid(r\g); temporaries r\t .. r\t + 11
.macro GATE g, t, sig
    LSHIFT_AND.i32 r\t, r\g, 0x0.b00, 0x7FFFFFFF         ; |g| (bits)
    FMA.f32 r{\t + 1}, r\t.neg, ex.w1, 0x0.neg           ; -|g| log2e
    F32_TO_S32 r{\t + 1}, r{\t + 1}                      ; k: RTE (frintn, fcvtzs)
    S32_TO_F32 r{\t + 2}, r{\t + 1}
    FMA.f32 r{\t + 3}, r{\t + 2}.neg, ln2.w0, r\t.neg    ; r = -|g| - k ln2_hi
    FMA.f32 r{\t + 3}, r{\t + 2}.neg, ln2.w1, r{\t + 3}  ; r -= k ln2_lo
    FMA.f32 r{\t + 4}, p65.w0, r{\t + 3}, p65.w1         ; p = c5 + c6 r
    FMA.f32 r{\t + 5}, r{\t + 4}, r{\t + 3}, p43.w0      ; q = c4 + p r
    FMA.f32 r{\t + 4}, r{\t + 5}, r{\t + 3}, p43.w1      ; p = c3 + q r
    FMA.f32 r{\t + 5}, r{\t + 4}, r{\t + 3}, half.w0     ; q = 0.5 + p r
    FMA.f32 r{\t + 4}, r{\t + 5}, r{\t + 3}, 0x3F800000  ; p = 1 + q r
    FMA.f32 r{\t + 5}, r{\t + 4}, r{\t + 3}, 0x3F800000  ; q = 1 + p r
    IADD_IMM.i32 r{\t + 6}, r{\t + 1}, #127
    LSHIFT_AND.i32 r{\t + 6}, r{\t + 6}, 0x17161514.b33, 0xFFFFFFFF ; 2^k
    FMA.f32 r{\t + 7}, r{\t + 5}, r{\t + 6}, 0x0.neg     ; e = q 2^k
    CSEL.u32.gt r{\t + 7}, r\t, ex.w0, 0x0, r{\t + 7}    ; |g| > 87.33654: e = 0
    CSEL.s32.lt r{\t + 8}, r\g, 0x0, r{\t + 7}, 0x3F800000 ; num = g < 0 ? e : 1
    FADD.f32 r{\t + 9}, r{\t + 7}, 0x3F800000            ; den = e + 1
.if \sig
    MOV.i32 r{\t + 10}, r{\t + 8}                       ; t = num
.else
    FMA.f32 r{\t + 10}, r{\t + 8}, r\g, 0x0.neg          ; t = num g
.endif
    LSHIFT_AND.i32 r{\t + 11}, r{\t + 10}, 0x0.b00, 0x7FFFFFFF ; |t|
    FMA.f32 r\t, r{\t + 10}, big.w1, 0x0.neg
    CSEL.u32.lt r\t, r{\t + 11}, tiny.w1, r\t, r{\t + 10} ; ts = |t| < 2^-100 ? t 2^100 : t
    FMA.f32 r{\t + 1}, r{\t + 9}.neg, rcp.w0, rcp.w1     ; y = 24/17 - 8/17 den
.rept 4
    FMA.f32 r{\t + 2}, r{\t + 9}.neg, r{\t + 1}, 0x3F800000 ; 1 - den y
    FMA.f32 r{\t + 1}, r{\t + 1}, r{\t + 2}, r{\t + 1}   ; y += y (1 - den y)
.endr
    CSEL.u32.eq r{\t + 1}, r{\t + 9}, rfix.w0, rfix.w1, r{\t + 1} ; the one den whose RN(1/den) Newton misses
    FMA.f32 r{\t + 2}, r\t, r{\t + 1}, 0x0.neg           ; q0 = ts y
    FMA.f32 r{\t + 3}, r{\t + 9}.neg, r{\t + 2}, r\t     ; ts - den q0 (exact)
    FMA.f32 r{\t + 2}, r{\t + 3}, r{\t + 1}, r{\t + 2}   ; RN(ts / den)
    FMA.f32 r{\t + 3}, r{\t + 2}, tiny.w0, 0x0.neg
    CSEL.u32.lt r{\t + 2}, r{\t + 11}, tiny.w1, r{\t + 3}, r{\t + 2} ; back by 2^-100 for a tiny t
    CSEL.u32.eq r{\t + 2}, r{\t + 11}, 0x0, r{\t + 10}, r{\t + 2} ; t = +-0: the quotient is t
.endm
