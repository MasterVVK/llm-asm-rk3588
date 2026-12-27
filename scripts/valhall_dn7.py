#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
A DeltaNet layer's pass on the GPU, from the outputs of the fused projection to the input of O
(aarch64/shaders: dnc, dnk, dnh4, dnn), checked offline: random outputs, taps, gates, states and
norm weights, the four kernels one after the other over the same memory in the emulator against
NumPy models of the threads' steps (aarch64/q35.s), each kernel's outputs bit for bit.

  python3 -I scripts/valhall_dn7.py [--groups 2] [--sig 1] [--seed 1] [--roots]
                                    [--threads [QEMU] DNTTEST]

--threads: aarch64/gxdnc.s, the same steps on the threads, in place of the kernels: DNTTEST is
aarch64/dnttest.s linked with the engine's objects (ld -e dnt_test), under an emulator if this
is no AArch64 machine. --roots: the square root and the quotient by it of dn.inc in NumPy, for all
mantissas, some two million values of any size and the ends of the binades (a minute).
"""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import valhall_asm as va  # noqa: E402
import valhall_dnh as vd  # noqa: E402
import valhall_dnh4 as v4  # noqa: E402
import valhall_emu as ve  # noqa: E402
import valhall_swq8 as vs  # noqa: E402

SHADERS = os.path.join(os.path.dirname(HERE), 'aarch64', 'shaders')
f16, f32 = np.float16, np.float32
D, NKH, NVH, PLANE = 128, 16, 32, 4160
QSCALE = f32(0.08838834764831845)
TEST_CASES = [(1, 1, 1), (2, 0, 2)]             # valhall_test.py's cases: groups, sig, seed
u64 = lambda lo, hi=0: int(np.asarray(lo).view(np.uint32) if isinstance(lo, f32) else lo) | \
    int(np.asarray(hi).view(np.uint32) if isinstance(hi, f32) else hi) << 32


def gate_fau():
    """gate.inc's constants by their numbers in dnc and dnn."""
    c = vs.fau(4)
    return {**{i: c[i - 2] for i in range(3, 11)}, 12: c[13]}


def conv(x, taps):
    """dnb_conv4: x [3 + T][channels] f32, taps [4][channels] -> [T][channels]."""
    y = vd.fmul(taps[0], x[:-3])
    for k in (1, 2, 3):
        y = ve.fma32(np.broadcast_to(taps[k], y.shape).copy(), x[k:len(x) - 3 + k], y)
    e = vd.exp1(-np.abs(y))
    with np.errstate(all='ignore'):
        return (vd.fmul(np.where(y < 0, e, f32(1)), y) / (e + f32(1))).astype(f32)


def l2n(x, c):
    n = np.sqrt(v4.sum16(x) + f32(1e-6))
    return vd.fmul(x, (f32(c) / n)[..., None])


def gated_norm(o, z, w, eps, sig):
    ss = vd.fmul(v4.sum16(o), f32(1 / 128)) + f32(eps)
    r = f32(1) / np.sqrt(ss)
    e = vd.exp1(-np.abs(z))
    num = np.where(z < 0, e, f32(1)).astype(f32)
    g = ((num if sig else vd.fmul(num, z)) / (e + f32(1))).astype(f32)
    return vd.fmul(vd.fmul(vd.fmul(o, r[..., None]), w), g)


def roots():
    """SQINV of dn.inc against fsqrt and fdiv: every mantissa with both parities of the exponent, then any values and the ends of every binade."""
    near = np.arange(-64, 64)
    parts = [np.arange(a, a + (1 << 21), dtype=np.uint32) for a in range(127 << 23, 129 << 23, 1 << 21)]
    parts.append(np.concatenate([np.random.default_rng(1).integers(0x35000000, 0x60000000, 1 << 21).astype(np.uint32)] + [(near + (e << 23)).astype(np.uint32) for e in range(108, 190)]))
    fails = 0
    for one, c in ((1, f32(1)), (0, QSCALE)):
        bad = np.sum([sqinv(x.view(f32), one, c) for x in parts], 0)
        fails += sum(bad)
        print(f'roots: c = {float(c):.4f}: {bad[0]} roots and {bad[1]} quotients of {sum(x.size for x in parts)} differ')
    return fails


def sqinv(x, one, c):
    """-> how many roots and quotients are not the correctly rounded ones"""
    fm, full = ve.fma32, lambda v: np.full(x.shape, v, f32)
    y = (0x5F3759DF - (x.view(np.uint32) >> 1)).astype(np.uint32).view(f32)
    g, h = vd.fmul(x, y), vd.fmul(y, f32(0.5))
    for _ in range(3):
        r = fm(-g, h, full(0.5))
        g, h = fm(g, r, g), fm(h, r, h)
    s = fm(fm(-g, g, x), h, g)
    z = h + h
    z = fm(z, fm(-s, z, full(1)), z)
    if one:
        q = fm(fm(-s, z, full(1)), z, z)
        q = np.where((s.view(np.uint32) << 9).astype(np.uint32) == 0xFFFFFE00, (q.view(np.uint32) + 1).view(f32), q)
    else:
        q = vd.fmul(z, c)
        q = fm(fm(-s, q, full(c)), z, q)
    return int(np.sum(s != np.sqrt(x))), int(np.sum(q != c / np.sqrt(x)))


def assemble(name, defines=None):
    prog = va.assemble_file(os.path.join(SHADERS, name + '.vasm'), defines or {}, name)
    return prog.code(), {'regs': '64', 'preload_mask': hex(prog.preload_mask()), 'wg_size': '64 1 1'}


def alone(name, code):
    """valhall_cost.py's run of one kernel over four tokens, any values."""
    mem, wgs = ve.Memory(), {'dnc': 32, 'dnk': 4}.get(name, 8)
    a = mem.alloc(1536 * PLANE)
    mem.fill_u32(a, np.zeros(1536 * PLANE // 4, np.uint32))
    out = mem.alloc(1 << 21)
    mem.fill_u32(out, np.zeros(1 << 19, np.uint32))
    lists = {'dnc': {0: a, 1: a, 2: out, 11: out + 65536}, 'dnk': {0: out, 1: a, 2: out + 65536, 3: u64(0x5F3759DF, 0xFFFFFE00)}}
    fau = lists.get(name, {0: a, 1: a, 2: out, 11: a})
    ve.emulator_for(*code).run((wgs, 1, 1), [fau.get(i, 0) for i in range(15)], mem)
    return 0


class Threads:
    """ve.Memory's calls over a file that dnttest maps at BASE, and gxdnc.s's functions over it."""
    BASE, SIZE, UNITS = 0x300000000, 64 << 20, {'dnc': 2, 'dnk': 4, 'dnh4': 1 / 8, 'dnn': 4}

    def __init__(self, cmd, sig):
        self.cmd, self.sig, self.top = cmd, sig, 4096
        self.file = tempfile.NamedTemporaryFile(prefix='dnttest.')
        self.file.truncate(self.SIZE)
        self.m = np.memmap(self.file.name, np.uint8, 'r+')

    def alloc(self, n):
        a, self.top = self.top, (self.top + n + 4095) & ~4095
        assert self.top <= self.SIZE
        return self.BASE + a

    def write(self, a, raw):
        self.m[a - self.BASE:][:len(raw)] = raw

    def fill_u32(self, a, w):
        self.write(a, w.view(np.uint8))

    def u32(self, a, n):
        return self.m[a - self.BASE:][:4 * n].view(np.uint32).copy()

    def run(self, name, wgs, fau):
        head = [list(self.UNITS).index(name), int(wgs * self.UNITS[name]), self.sig] + [0] * 5
        self.write(self.BASE, np.array(head + list(fau), np.uint64).view(np.uint8))
        self.m.flush()
        subprocess.run([*self.cmd, self.file.name], check=True)


def check(groups, sig, seed, codes=None, verbose=True, threads=None):
    """codes: {name: (code, meta)} of kernels built already; threads: dnttest's command."""
    codes = dict(codes or {})
    for name in ('dnc', 'dnk', 'dnh4', 'dnn'):
        if name not in codes and not threads:
            codes[name] = assemble(name, {'SIG': sig} if name == 'dnn' else None)
    rng, T, H = np.random.default_rng(seed), 4 * groups, (3, 19)
    ch = (2 * NKH + 2 * NVH) * D
    x = (rng.standard_normal((T + 3, ch)) * np.exp(rng.normal(0, 1, (1, ch)))).astype(f16)
    x.reshape(-1)[rng.integers(0, x.size, x.size // 200)] = f16(0)
    x.reshape(-1)[rng.integers(0, x.size, x.size // 500)] = f16(-100)
    taps = (rng.standard_normal((4, 8192)) * 0.5).astype(f32)
    d = (1 - rng.uniform(0, 0.2, (T, NVH)) ** 2).astype(f32)
    b = rng.uniform(0.05, 1, (T, NVH)).astype(f32)
    w = (1 + 0.2 * rng.standard_normal(D)).astype(f32)
    S0 = (rng.standard_normal((NVH, D, D)) * 0.3).astype(f32)
    eps = f32(1e-6)
    # the models
    y = conv(x[:, :8192].astype(f32), taps).reshape(T, 64, D)
    q, k, v = l2n(y[:, :16], QSCALE), l2n(y[:, 16:32], 1), y[:, 32:]
    lay = lambda a, c: np.stack([a, c], axis=2).reshape(groups, 4, NKH, 2, 8, 4, 4).transpose(0, 2, 3, 1, 5, 4, 6)
    num, o, S1 = np.zeros((groups, NVH, 64), f32), np.zeros((groups, NVH, D, 4), f32), S0.copy()
    for g in range(groups):
        t = slice(4 * g, 4 * g + 4)
        for j in range(NVH):
            num[g, j] = v4.numbers(k[t, j % NKH], q[t, j % NKH], d[t, j], b[t, j])
            if j in H:
                S1[j], oj = v4.step(S1[j], k[t, j % NKH], q[t, j % NKH], v[t, j], num[g, j])
            else:                                   # (dnh4 runs for two heads only; dnn for all)
                oj = rng.standard_normal((4, D)).astype(f32)
            o[g, j] = oj.T
    z = x[3:, 8192:].astype(f32).reshape(T, NVH, D)
    out = gated_norm(o.transpose(0, 3, 1, 2).reshape(T, NVH, D), z, w, eps, sig)
    with np.errstate(all='ignore'):
        out = out.astype(f16).reshape(T, 512, 8).transpose(1, 0, 2)
    # the memory
    mem, fails, dead = Threads(threads, sig) if threads else ve.Memory(), 0, 0xDEADBEEF

    def put(a):
        p = mem.alloc(a.nbytes)
        mem.write(p, np.ascontiguousarray(a).reshape(-1).view(np.uint8))
        return p

    def area(n):
        p = mem.alloc(n)
        mem.fill_u32(p, np.full(n // 4, dead, np.uint32))
        return p

    planes = np.full((1536, PLANE // 2), np.nan, f16)
    planes[:, 8:8 * (T + 4)] = x.reshape(T + 3, 1536, 8).transpose(1, 0, 2).reshape(1536, -1)
    a_pl = put(planes)
    a_taps = put(taps.reshape(4, 512, 16).transpose(1, 0, 2))
    a_gates = put(np.concatenate([d.reshape(groups, 4, NVH), b.reshape(groups, 4, NVH)], axis=1).transpose(0, 2, 1))
    a_w = put(w)
    a_kq, a_v, a_num, a_o, a_out = area(groups * 65536), area(groups * 65536), area(groups * 8192), area(groups * 65536), area(512 * 4096)
    a_s0, a_s1 = put(v4.slots(S0)), area(NVH * 65536)
    gates, seedf, half = gate_fau(), u64(0x5F3759DF, 0xFFFFFE00), u64(f32(0.5))

    def run(name, wgs, fau):
        if isinstance(fau, dict):
            fau = [fau.get(i, 0) for i in range(max(fau) + 1)]
        if threads:
            return mem.run(name, wgs, fau)
        ve.emulator_for(*codes[name]).run((wgs, 1, 1), fau, mem)

    def same(what, addr, want, got=None):
        nonlocal fails
        want = np.ascontiguousarray(want)
        raw = want.reshape(-1).view(np.uint32)
        got = mem.u32(addr, raw.size) if got is None else np.ascontiguousarray(got).reshape(-1).view(np.uint32)
        if not np.array_equal(got, raw):
            fails += 1
            bad = np.flatnonzero(got != raw)
            print(f'{what}: {bad.size} of {raw.size} words differ, the first {bad[0]}: {int(got[bad[0]]):#010x} vs {int(raw[bad[0]]):#010x}')

    run('dnc', 32 * groups, {0: a_pl, 1: a_taps, 2: a_kq, 11: a_v, **gates})
    same('dnc: k and q', a_kq, lay(y[:, 16:32], y[:, :16]))
    same('dnc: v', a_v, v.reshape(groups, 4, NVH, D).transpose(0, 2, 3, 1))
    run('dnk', 4 * groups, [a_kq, a_gates, a_num, seedf, half, u64(QSCALE, f32(1e-6))])
    same('dnk: k and q', a_kq, lay(k, q))
    got = mem.u32(a_num, groups * NVH * 64).reshape(groups, NVH, 64)
    used = [*range(14), *range(16, 20), *(32 + 8 * t + i for t in range(4) for i in range(5))]
    same('dnk: the numbers', 0, num[..., used], got[..., used])
    if not np.all(np.delete(got, used, axis=2) == dead):
        fails += 1
        print('dnk: writes between the numbers')
    for j in H:
        run('dnh4', 8, [a_s1, a_s0, a_kq, a_v, a_num, a_o, groups | j << 32])
    go = mem.u32(a_o, groups * NVH * 512).reshape(groups, NVH, 512)
    same('dnh4: o', 0, o[:, H], go[:, H])
    gs = mem.u32(a_s1, NVH * 16384).reshape(NVH, 16384)
    same('dnh4: the states', 0, v4.slots(S1)[list(H)], gs[list(H)])
    mem.write(a_o, np.ascontiguousarray(o).reshape(-1).view(np.uint8))
    run('dnn', 8 * groups, {0: a_o, 1: a_pl + 1024 * PLANE, 2: a_out, **gates, 11: a_w, 13: seedf, 14: u64(f32(1 / 128), eps)})
    got = mem.u32(a_out, 512 * 1024).reshape(512, 1024)
    same('dnn', 0, out, got[:, :4 * T])
    if not np.all(got[:, 4 * T:] == dead):
        fails += 1
        print('dnn: writes past the tokens')
    if verbose:
        print(f'dnc, dnk, dnh4, dnn: {groups} groups, {"sigmoid" if sig else "silu"}: {"threads" if threads else "kernels"} vs models '
              f'{"identical" if not fails else "FAILED"}')
    return fails


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--groups', type=int, default=2)
    ap.add_argument('--sig', type=int, default=1)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--roots', action='store_true')
    ap.add_argument('--threads', nargs='+', metavar='CMD')
    a = ap.parse_args()
    sys.exit(1 if (roots() if a.roots else check(a.groups, a.sig, a.seed, threads=a.threads)) else 0)
