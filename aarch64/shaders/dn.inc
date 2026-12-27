; SPDX-License-Identifier: MIT
; What DeltaNet's kernels share (dnc, dnk, dnn).

; r\d = r\a << \n, r\a >> \n; bits \lo .. \lo + \n - 1 of r\a
.macro SHL d, a, n
    LSHIFT_AND.i32 r\d, r\a, {0x03020100 + 0x04040404 * (\n >> 2)}.b{\n & 3}{\n & 3}, 0xFFFFFFFF
.endm
.macro SHR d, a, n
    RSHIFT_AND.i32 r\d, r\a, {0x03020100 + 0x04040404 * (\n >> 2)}.b{\n & 3}{\n & 3}, 0xFFFFFFFF
.endm
.macro BITS d, a, lo, n
    SHL \d, \a, {32 - \lo - \n}
    SHR \d, \d, {32 - \n}
.endm
; r\d = r\a << \n | r\b
.macro SHLOR d, a, n, b
    LSHIFT_OR.i32 r\d, r\a, {0x03020100 + 0x04040404 * (\n >> 2)}.b{\n & 3}{\n & 3}, r\b
.endm

; the 16 lanes' r\a .. r\a + \n - 1 into their sums, the same in every lane; temporaries r\t ..:
; lane L's with L + 8's, then L + 4's, L + 2's, L + 1's
.macro TREE a, n, t
.irp rot, 0xB0A0908.b00, 0x7060504.b00, 0x3020100.b22, 0x3020100.b11
.set I 0
.rept \n
    CLPER.i32.rotate r{\t + I}, r{\a + I}, \rot
.set I {I + 1}
.endr
.set I 0
.rept \n
    FADD.f32 r{\a + I}, r{\a + I}, r{\t + I}
.set I {I + 1}
.endr
.endr
.endm

; r\o = RN(c / RN(sqrt(r\x))) as fsqrt and fdiv give it: three Newton steps from the bits' seed
; and a correction each (all 2^24 mantissas of x were tried for c = 1 and 1/sqrt(128)). \one = 1: c
; is 1, and the one mantissa of the root where the correction misses the quotient is mended;
; else c = \c. Temporaries r\t .. r\t + 3. The user declares seed (w0 = 0x5F3759DF, w1 =
; 0xFFFFFE00) and half (w0 = 0.5)
.macro SQINV o, x, t, one, c
    SHR \t, \x, 1
    ISUB.u32 r\t, seed.w0, r\t                            ; y, about 1 / sqrt(x)
    FMA.f32 r{\t + 1}, r\x, r\t, 0x0.neg                  ; g = x y
    FMA.f32 r{\t + 2}, r\t, half.w0, 0x0.neg              ; h = y / 2
.rept 3
    FMA.f32 r{\t + 3}, r{\t + 1}.neg, r{\t + 2}, half.w0
    FMA.f32 r{\t + 1}, r{\t + 1}, r{\t + 3}, r{\t + 1}
    FMA.f32 r{\t + 2}, r{\t + 2}, r{\t + 3}, r{\t + 2}
.endr
    FMA.f32 r{\t + 3}, r{\t + 1}.neg, r{\t + 1}, r\x
    FMA.f32 r{\t + 1}, r{\t + 3}, r{\t + 2}, r{\t + 1}    ; s = RN(sqrt(x))
    FADD.f32 r{\t + 2}, r{\t + 2}, r{\t + 2}
    FMA.f32 r{\t + 3}, r{\t + 1}.neg, r{\t + 2}, 0x3F800000
    FMA.f32 r{\t + 2}, r{\t + 2}, r{\t + 3}, r{\t + 2}    ; z, about 1 / s
.if \one
    FMA.f32 r{\t + 3}, r{\t + 1}.neg, r{\t + 2}, 0x3F800000
    FMA.f32 r\o, r{\t + 3}, r{\t + 2}, r{\t + 2}
    SHL {\t + 3}, {\t + 1}, 9
    IADD_IMM.i32 r\t, r\o, #1
    CSEL.u32.eq r\o, r{\t + 3}, seed.w1, r\t, r\o
.else
    FMA.f32 r\t, r{\t + 2}, \c, 0x0.neg
    FMA.f32 r{\t + 3}, r{\t + 1}.neg, r\t, \c
    FMA.f32 r\o, r{\t + 3}, r{\t + 2}, r\t
.endif
.endm
