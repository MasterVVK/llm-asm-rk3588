#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
The kernel that sums a token's experts (aarch64/shaders/ysum.vasm), checked offline: random rows,
places, weights and first values, the kernel in the emulator against a NumPy model of the CPU's
steps (moe_acc_item in aarch64/moe.s: a fused multiply-add a row, the rows in the order of the
token's choices), bit for bit. Nothing may be written outside the sums.

  python3 -I scripts/valhall_ysum.py [--tokens 3] [--seed 1]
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

KERNEL = os.path.join(os.path.dirname(HERE), 'aarch64', 'shaders', 'ysum.vasm')
f32 = np.float32
DIM, USED = 2048, 8
TEST_CASES = [(1, 1), (3, 2)]           # valhall_test.py's cases: (tokens, seed)


def model(base, y, w):
    """moe_acc_item: base [token][DIM], y [token][USED][DIM], w [token][USED] -> the sums."""
    acc = base.copy()
    for j in range(USED):
        acc = ve.fma32(y[:, j], w[:, j, None], acc)
    return acc


def check(tokens, seed, code=None, verbose=True):
    """Random inputs through the kernel and the model -> failures."""
    rng = np.random.default_rng(seed)
    draw = lambda *s: (rng.standard_normal(s) * np.exp(rng.normal(0, 3, s))).astype(f32)
    base, y, w = draw(tokens, DIM), draw(tokens, USED, DIM), rng.dirichlet(np.ones(USED), tokens).astype(f32)
    y.reshape(-1)[rng.integers(0, y.size, y.size // 50)] = f32(1e-41)         # subnormals
    y.reshape(-1)[rng.integers(0, y.size, y.size // 50)] = f32(-0.0)
    base[:, ::64] = 0
    if code is None:
        prog = va.assemble_file(KERNEL, {}, 'ysum')
        code = (prog.code(), {'regs': '64', 'preload_mask': hex(prog.preload_mask()), 'wg_size': '64 1 1'})
    mem, guard = ve.Memory(), 4096
    n = tokens * USED * 2                                       # the area: rows of others between
    row = rng.permutation(n)[:tokens * USED].reshape(tokens, USED)
    area = mem.alloc(n * DIM * 4, fill=0xFF)
    for t in range(tokens):
        for j in range(USED):
            mem.write(area + int(row[t, j]) * DIM * 4, y[t, j].view(np.uint8))
    lists = np.concatenate([(row + 1).astype(np.uint32), w.view(np.uint32)], axis=1)
    where = mem.alloc(64 * tokens)
    mem.write(where, lists.reshape(-1).view(np.uint8))
    size = tokens * DIM * 4
    out = mem.alloc(size + 2 * guard)
    mem.fill_u32(out, np.full((size + 2 * guard) // 4, 0xDEADBEEF, dtype=np.uint32))
    first = mem.alloc(size)
    mem.write(first, base.reshape(-1).view(np.uint8))
    ve.emulator_for(*code).run((8 * tokens, 1, 1), [out + guard, area - DIM * 4, where, first], mem)
    everything = mem.u32(out, (size + 2 * guard) // 4)
    got, g = everything[guard // 4:-guard // 4], guard // 4
    want, fails = model(base, y, w).reshape(-1).view(np.uint32), 0
    if not np.array_equal(got, want):
        fails += 1
        bad = np.flatnonzero(got != want)
        t, c = np.unravel_index(bad[0], (tokens, DIM))
        print(f'ysum: {bad.size} of {got.size} sums differ, the first: token {t}, column {c}: '
              f'{int(got[bad[0]]):#010x} vs {int(want[bad[0]]):#010x}')
    if not (np.all(everything[:g] == 0xDEADBEEF) and np.all(everything[-g:] == 0xDEADBEEF)):
        fails += 1
        print('ysum: writes outside the sums')
    if verbose:
        print(f'ysum: {tokens} tokens: kernel vs model {"identical" if not fails else "FAILED"}')
    return fails


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--tokens', type=int, default=3)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    sys.exit(1 if check(a.tokens, a.seed) else 0)
