#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Gated DeltaNet's recurrence for four tokens at a time (aarch64/shaders/dnh4.vasm), checked offline:
random k, q, v, gates and states, the kernel in the emulator against a NumPy model of the threads'
steps (dnb_head4t in aarch64/q35.s: fused multiply-adds in the same order, the 128 rows' sums
by 8 chains of 16), bit for bit. Nothing may be written outside the outputs. The
model is also held against the recurrence token by token in fp64.

  python3 -I scripts/valhall_dnh4.py [--groups 2] [--heads 1] [--seed 1]
"""

import argparse
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import valhall_asm as va  # noqa: E402
import valhall_emu as ve  # noqa: E402

KERNEL = os.path.join(os.path.dirname(HERE), 'aarch64', 'shaders', 'dnh4.vasm')
f32 = np.float32
D, NKH = 128, 16
TEST_CASES = [(1, 0, 1, 1), (2, 17, 1, 2)]      # valhall_test.py's cases: groups, j0, heads, seed


def sum16(a, b=None):
    """The kernels' sums of 128 products (dnk, dnn; dnb_sum16 of the threads): 16 chains of 8 rows
    from +0, then L + 8's to L's, L + 4's, L + 2's, L + 1's; over the last axis."""
    b = a if b is None else b
    a, b = (np.asarray(x, f32).reshape(x.shape[:-1] + (16, 8)) for x in (a, b))
    acc = np.zeros(a.shape[:-1], f32)
    for i in range(8):
        acc = ve.fma32(a[..., i], b[..., i], acc)
    for r in (8, 4, 2, 1):
        acc = acc[..., :r] + acc[..., r:2 * r]
    return acc[..., 0]


def numbers(k, q, d, b):
    """A head's numbers of a group: k, q [4][128], the decays d and betas b -> f32 [64]."""
    n = np.zeros(64, f32)
    D13, D24 = d[1] * d[2], d[2] * d[3]
    D14, D02 = D13 * d[3], d[0] * d[1]
    D03 = D02 * d[2]
    D04 = D03 * d[3]
    d0 = [d[0], D02, D03, D04]
    n[0:4], n[4:8] = d0, b
    n[8:14] = [sum16(k[0], k[1]) * d[1], sum16(k[0], k[2]) * D13, sum16(k[0], k[3]) * D14,
               sum16(k[1], k[2]) * d[2], sum16(k[1], k[3]) * D24, sum16(k[2], k[3]) * d[3]]
    n[16:20] = [D14, D24, d[3], D04]
    scale = {(0, 1): d[1], (0, 2): D13, (0, 3): D14, (1, 2): d[2], (1, 3): D24, (2, 3): d[3]}
    for t in range(4):
        for i in range(t + 1):
            n[32 + 8 * t + i] = sum16(k[i], q[t]) * scale.get((i, t), f32(1))
        n[36 + 8 * t] = d0[t]
    return n


def chains(S, w):
    """S^T w: 8 chains of 16 rows, then ((0 + 4) + (2 + 6)) + ((1 + 5) + (3 + 7))."""
    a = []
    for s in range(8):
        acc = np.zeros(D, f32)
        for i in range(16 * s, 16 * s + 16):
            acc = ve.fma32(S[i], np.full(D, w[i], f32), acc)
        a.append(acc)
    return ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]))


def step(S, k, q, v, n):
    """dnb_head4t: a head's four tokens: S [128][128] f32, v [4][128] -> S', o [4][128]."""
    c = lambda x: np.full(D, x, f32)
    x, dl, o = [chains(S, k[t]) for t in range(4)], [], []
    L = {(1, 0): n[8], (2, 0): n[9], (3, 0): n[10], (2, 1): n[11], (3, 1): n[12], (3, 2): n[13]}
    for t in range(4):
        r = ve.fma32(-x[t], c(n[t]), v[t])
        for i in range(t):
            r = ve.fma32(-dl[i], c(L[t, i]), r)
        dl.append(r * n[4 + t])
    for t in range(4):
        y = chains(S, q[t]) * n[36 + 8 * t]
        for i in range(4):
            y = ve.fma32(dl[i], c(n[32 + 8 * t + i]), y)
        o.append(y)
    S = S * n[19]
    for i in range(4):
        e = dl[i] * n[16 + i] if i < 3 else dl[i]
        S = ve.fma32(np.broadcast_to(e, (D, D)).copy(), np.broadcast_to(k[i][:, None], (D, D)).copy(), S)
    return S, np.stack(o)


def token_by_token(S, k, q, v, d, b):
    S, o = S.astype(np.float64), []
    for t in range(4):
        dl = (v[t].astype(np.float64) - float(d[t]) * (k[t].astype(np.float64) @ S)) * float(b[t])
        S1 = float(d[t]) * S + np.outer(k[t].astype(np.float64), dl)
        o.append(q[t].astype(np.float64) @ S1)
        S = S1
    return S, np.stack(o)


def slots(S):
    """[head][128][128] -> the CPU's slots: four blocks of 32 columns."""
    return np.concatenate([S[:, :, c:c + 32] for c in range(0, D, 32)], axis=1).reshape(len(S), 4, D, 32)


def check(groups, j0, heads, seed, code=None, verbose=True):
    rng = np.random.default_rng(seed)
    T = 4 * groups
    unit = lambda a: (a / np.linalg.norm(a, axis=-1, keepdims=True)).astype(f32)
    k = unit(rng.standard_normal((T, NKH, D)) + rng.standard_normal((1, NKH, D)))
    q = unit(rng.standard_normal((T, NKH, D)) + rng.standard_normal((1, NKH, D)))
    v = (rng.standard_normal((T, 32, D)) * np.exp(rng.normal(0, 1, (T, 32, D)))).astype(f32)
    v.reshape(-1)[rng.integers(0, v.size, v.size // 100)] = f32(1e-41)          # subnormals
    d = (1 - rng.uniform(0, 0.2, (T, 32)) ** 2).astype(f32)
    b = rng.uniform(0.05, 1, (T, 32)).astype(f32)
    S0 = (rng.standard_normal((heads, D, D)) * 0.3).astype(f32)
    if code is None:
        prog = va.assemble_file(KERNEL, {}, 'dnh4')
        code = (prog.code(), {'regs': '64', 'preload_mask': hex(prog.preload_mask()), 'wg_size': '64 1 1'})
    # by message: [group][key head][k, q][token][4][8 segments][4 rows]
    kq = np.stack([k, q], axis=2).reshape(groups, 4, NKH, 2, 8, 4, 4).transpose(0, 2, 3, 1, 5, 4, 6)
    vin = v.reshape(groups, 4, 32, D).transpose(0, 2, 3, 1)
    num = np.full((groups, 32, 64), np.nan, f32)
    want, S1 = np.zeros((groups, heads, D, 4), f32), S0.copy()
    worst = 0.0
    for g in range(groups):
        t = slice(4 * g, 4 * g + 4)
        for h in range(heads):
            j, jk = j0 + h, (j0 + h) % NKH
            num[g, j] = numbers(k[t, jk], q[t, jk], d[t, j], b[t, j])
            ref = token_by_token(S1[h], k[t, jk], q[t, jk], v[t, j], d[t, j], b[t, j])
            S1[h], o = step(S1[h], k[t, jk], q[t, jk], v[t, j], num[g, j])
            want[g, h] = o.T
            worst = max(worst, np.abs(ref[1] - o).max() / np.abs(ref[1]).max(),
                        np.abs(ref[0] - S1[h]).max() / np.abs(ref[0]).max())
    mem, fails = ve.Memory(), 0
    put = lambda a, align=4096: (lambda p: (mem.write(p, np.ascontiguousarray(a).reshape(-1).view(np.uint8)), p)[1])(mem.alloc(a.nbytes))
    state = np.full((32, 4, D, 32), np.nan, f32)
    state[j0:j0 + heads] = slots(S0)
    a_in, a_kq, a_v, a_n = put(state), put(kq), put(vin), put(num)
    dead = 0xDEADBEEF
    a_out, a_o = mem.alloc(state.nbytes), mem.alloc(groups * 65536)
    mem.fill_u32(a_out, np.full(state.size, dead, np.uint32))
    mem.fill_u32(a_o, np.full(groups * 16384, dead, np.uint32))
    ve.emulator_for(*code).run((8 * heads, 1, 1), [a_out, a_in, a_kq, a_v, a_n, a_o, groups | j0 << 32], mem)
    out = mem.u32(a_out, state.size).reshape(32, 4, D, 32)
    o = mem.u32(a_o, groups * 16384).reshape(groups, 32, D, 4)
    for what, got, need, rest in (
            ('states', out[j0:j0 + heads], slots(S1), np.delete(out, slice(j0, j0 + heads), 0)),
            ('outputs', o[:, j0:j0 + heads], want, np.delete(o, slice(j0, j0 + heads), 1))):
        need = np.ascontiguousarray(need).view(np.uint32).reshape(got.shape)
        if not np.array_equal(got, need):
            fails += 1
            bad = np.argwhere(got != need)
            print(f'dnh4: {len(bad)} of {got.size} {what} differ, the first at {bad[0].tolist()}: '
                  f'{int(got[tuple(bad[0])]):#010x} vs {int(need[tuple(bad[0])]):#010x}')
        if not np.all(rest == dead):
            fails += 1
            print(f'dnh4: writes outside the {what}')
    if worst > 1e-5:
        fails += 1
        print(f'dnh4: the model is {worst:.2g} from the recurrence token by token')
    if verbose:
        print(f'dnh4: {groups} groups, heads {j0}..{j0 + heads - 1}: kernel vs model '
              f'{"identical" if not fails else "FAILED"}; the model within {worst:.1e} of fp64 token by token')
    return fails


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--groups', type=int, default=2)
    ap.add_argument('--j0', type=int, default=0)
    ap.add_argument('--heads', type=int, default=1)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    sys.exit(1 if check(a.groups, a.j0, a.heads, a.seed) else 0)
