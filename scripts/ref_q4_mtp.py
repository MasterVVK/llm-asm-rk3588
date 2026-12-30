#!/usr/bin/env python3
"""
A NumPy reference of Qwen4's MTP block (scripts/export_gguf_q4_mtp.py's file,
asm-llm --mtp), in float64, on ref_q4.py's trunk, mixers, attention and
experts: the logits of the block's draft. It shares no code with the engine.

For tokens t[0] .. t[n] the block drafts t[n + 1], the token after the next
one, as aarch64/mtp.s (mtp_step) and the exporter say it:

  - the trunk runs t[0] .. t[n - 1] (ref_q4.py's layers); H[i] are its four
    streams of dim at position i after the last layer, before the final mixer;
  - the block's input at position i is, for each stream s,
    eh_proj . [enorm(embedding of t[i + 1]) ; hnorm(H[i])[s]]: enorm an RMS
    norm over dim, hnorm ONE RMS norm over the 4 x dim values of all streams
    (the stored weights are 1 + w), eh_proj [dim][2 dim];
  - one layer of attention as the trunk's (the hyper-connections' mixers
    before the attention and before the experts, RoPE at position i, QSA's
    cells past its budget with the block's own indexer, the experts and the
    shared expert) over the inputs of positions 0 .. n - 1: the block has an
    entry for every position, each made of the trunk's streams there and the
    token after it;
  - the head mixer (the block's own norm, down and up; as the trunk's final
    mixer) of the layer's streams at position n - 1, then the trunk's LM head.

A second draft, of t[n + 2] (mtp_chain: --mtp-spec --mtp-draft 2 or more):
the block once more, at position n, on an input made as any other, with the
streams that its layer left at position n - 1 in the place of the trunk's and
the first draft in the place of the next token; and so on for a third. Such an
entry stays in the place of the trunk's when the trunk takes its draft.

The file (the exporter's layout): the header's sizes, the v6 and v7 descriptors
of the layer (as the trunk's attention layers have them), the expert table
entry, eh_proj, enorm, hnorm, the head mixer; version 2: the dense rows are of
the type at 140 (4: Q5_K), else Q8_0.

  python3 scripts/ref_q4_mtp.py MODEL.asmbin TABLE.gguf MODEL.mtp IDS OUT.bin [X.bin]

IDS: a file of comma-separated token IDs, t[0] .. t[n] (two or more). OUT: the
draft's float32 logits; X: the LM head's input for it (float32 [dim]), which is
what asm-llm --head-log writes for a draft (after a u32 1). TABLE: the n-gram
table that the model was converted with (ref_q4.py).

For a test (tests/mtp_ref_check.py): trunk(m, ids) -> the streams, the head's
inputs and the logits at every position; inputs(m, b, H, next) -> the block's
inputs; block(b, X) -> its streams and the head's inputs; drafts(m, b, H, ids)
-> those and the logits of the draft at every position but the last. An engine
in float32 may choose the other way between two nearly equal numbers (the
experts used, the blocks QSA keeps): trunk_near() and block_near() say where
the reference has such a pair, and trunk() and block() take the other choice
there (swap, qswap).
"""
import importlib.util
import mmap
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ref = load("ref_q4")
rq = ref.rq


class Block(rq.Model):
    """the MTP file, with what ref_q4.py's and ref_q35.py's functions ask of a model: its one layer is layer 0"""

    def __init__(self, path, m):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        (magic, self.version, self.dim, self.hc, self.lr, self.n_exp, self.n_used, self.exp_dim, self.n_heads, self.n_kv,
         self.hd, self.sh_dim, self.vocab, self.flags7) = struct.unpack_from("<4sI12I", self.mm, 0)
        if magic != b"AMTP" or self.version not in (1, 2):
            raise SystemExit(f"{path}: not an MTP file")
        mine = (self.dim, self.hc, self.lr, self.n_exp, self.n_used, self.exp_dim, self.n_heads, self.n_kv, self.hd, self.sh_dim, self.vocab)
        if mine != (m.dim, m.hc, m.lr, m.n_exp, m.n_used, m.exp_dim, m.n_heads, m.n_kv, m.hd, m.sh_dim, m.vocab):
            raise SystemExit(f"{path}: not the MTP block of this model")
        off_desc, off_desc7, off_table = struct.unpack_from("<3Q", self.mm, 56)
        self.eh, self.enorm, self.hnorm, self.fnorm, self.fdown, self.fup = struct.unpack_from("<6Q", self.mm, 80)
        size, _, self.dense = struct.unpack_from("<QII", self.mm, 128)
        if size != len(self.mm):
            raise SystemExit(f"{path}: {len(self.mm)} bytes, its header says {size}")
        self.dense = self.dense if self.version == 2 else 0
        self.desc = [struct.unpack_from("<16Q", self.mm, off_desc)]
        self.desc7 = [struct.unpack_from("<16Q", self.mm, off_desc7)]
        self.table = [struct.unpack_from("<QQIIQ", self.mm, off_table)]
        # what the file does not say is the trunk's: the norms' epsilon, RoPE, the experts' weights, QSA's sizes
        self.eps, self.theta, self.rot, self.renorm, self.qsa = m.eps, m.theta, m.rot, m.renorm, m.qsa
        self.ple_layer = -1

    def q8(self, off, M, K):
        """a dense matrix of the file: Q8_0 rows, or (version 2) asm Q5_K rows"""
        return self.q5k(off, M, K) if self.dense == 4 else super().q8(off, M, K)


class quiet:
    """ref_q4.py's and ref_q35.py's notes on stderr (a line a layer) not printed"""

    def __enter__(self):
        self.err, sys.stderr = sys.stderr, open(os.devnull, "w")

    def __exit__(self, *_):
        sys.stderr.close()
        sys.stderr = self.err


def embedding(m, ids):
    d = m.dim
    return np.stack([m.q8(m.off_emb + int(t) * (d + d // 16), 1, d)[0] for t in ids])


# --- a layer, with the other choice of a near tie where one is asked for ----------------------------------------------
# The engine computes in float32 and rounds the inputs of its quantized matrices; where two numbers that a choice
# hangs on are nearly equal, it may choose the other way. Two such choices a layer: the experts used (the router's
# largest logits) and, past QSA's budget, the blocks kept (the indexer's largest scores).

def qsa_scores(m, l, h, pos):
    """QSA's scores of the blocks before each position, as ref_q4.py's qsa_mask has them -> per position None (all
    of them kept, or a layer without the indexer), or (the scores, the blocks from the best one on, how many are kept)"""
    n = len(h)
    if m.desc[l][0] != 1 or not m.flags7 & 4:
        return [None] * n
    heads, idim, budget, block = m.qsa
    w7 = m.desc7[l]
    q = h @ m.f32(w7[12], heads * idim * m.dim).reshape(heads * idim, m.dim).T
    k = h @ m.f32(w7[13], idim * m.dim).reshape(idim, m.dim).T
    q = rq.rope(rq.rmsnorm(q.reshape(n, heads, idim), m.f32(w7[14], idim), m.eps), pos, m.theta, m.rot)
    nb, keep = n // block, budget // block
    pk = k[:nb * block].reshape(nb, block, idim).mean(1)
    pk = rq.rope(rq.rmsnorm(pk[:, None, :], m.f32(w7[15], idim), m.eps), pos[:nb * block:block], m.theta, m.rot)[:, 0]
    out = [None] * n
    for t in range(n):
        nvis = (t + 1) // block
        if nvis > keep:
            s = np.maximum(q[t] @ pk[:nvis].T, 0).sum(0) / np.sqrt(idim)
            out[t] = (s, np.lexsort((np.arange(nvis), -s)), keep)
    return out


def router(m, l, h):
    """-> the router's matrix, its logits [n][experts]"""
    r = m.f32(m.desc[l][10], m.n_exp * m.dim).reshape(m.n_exp, m.dim)
    return r, h @ r.T


def before_experts(m, l, H, pos, ids=None, qswap=None):
    """the layer l up to the experts -> the streams after the attention (or DeltaNet), the experts' input, the streams'
    weights, the attention's input. qswap {position: (a block kept, a block left)}: QSA keeps the second there, not
    the first"""
    n = len(H)
    w, w7 = m.desc[l], m.desc7[l]
    if ids is not None and l == m.ple_layer and m.flags7 & 2:
        H = ref.ple(m, w7, H, ids)
    h0, inj = ref.hc_mix(m, H, w7[0], w7[1], w7[2])
    mask_of, block = ref.qsa_mask, m.qsa[3]

    def other(*args):
        mask, sparse, ties = mask_of(*args)
        for t, (kept, left) in qswap.items():
            if t < n:
                mask[t, kept * block:(kept + 1) * block] = -np.inf
                mask[t, left * block:(left + 1) * block] = 0
        return mask, sparse, ties
    if qswap:
        ref.qsa_mask = other
    try:
        y = ref.attention(m, w, w7, h0, pos) if w[0] == 1 else rq.deltanet(m, w, h0, ref.sigmoid)
    finally:
        ref.qsa_mask = mask_of
    H = H + (inj[:, :, None] * y[:, None, :]).reshape(n, -1)
    h, inj = ref.hc_mix(m, H, w7[3], w7[4], w7[5])
    return H, h, inj, h0


def layer(m, l, H, pos, ids=None, swap=(), qswap=None):
    """one layer of the model m (the trunk, or the block: l = 0) on the streams H [n][hc x dim]. swap: positions where
    the router takes its next best expert in the place of the last one used (for that position's row of the result
    the router's row of the one not used is moved towards the position's input by twice their distance); qswap:
    before_experts()"""
    n = len(H)
    w = m.desc[l]
    H, h, inj, _ = before_experts(m, l, H, pos, ids, qswap)
    y, _ = rq.moe(m, l, w, h)
    for t in swap:
        if t >= n:
            continue
        r, logits = router(m, l, h)
        order = np.argsort(-logits[t], kind="stable")
        used, free = order[m.n_used - 1], order[m.n_used]
        r = r.copy()
        r[free] += 2 * (logits[t, used] - logits[t, free]) / (h[t] @ h[t]) * h[t]
        f32 = m.f32
        m.f32 = lambda off, k: r.reshape(-1) if off == w[10] else f32(off, k)
        try:
            y[t] = rq.moe(m, l, w, h[t:t + 1])[0][0]
        finally:
            del m.f32
    return H + (inj[:, :, None] * y[:, None, :]).reshape(n, -1)


def near(m, l, H, pos, ids, t, tie, qtie, qswap=None):
    """the near ties of the layer l at position t -> a line on how near its choices are, and the other choices to try:
    (what, swap positions, qswap) for the router if the last expert used is within tie of the next one, for every block
    kept and block left of QSA within qtie of each other, and for the router with each of those"""
    with quiet():
        _, h, _, h0 = before_experts(m, l, H, pos, ids, qswap)
    logits = np.sort(router(m, l, h)[1][t])[::-1]
    step = float(logits[m.n_used - 1] - logits[m.n_used])
    said, out = f"the router of experts {step:.5f} from another choice", []
    if step < tie:
        out.append((f"the router's other choice of experts, {step:.5f} away", [t], {}))
    q = qsa_scores(m, l, h0, pos)[t]
    if q:
        s, order, keep = q
        said += f", QSA's blocks {s[order[keep - 1]] - s[order[keep]]:.5f}"
        pairs = [(float(s[a] - s[c]), int(a), int(c)) for a in order[:keep] for c in order[keep:] if s[a] - s[c] < qtie]
        for d, a, c in sorted(pairs)[:8]:
            out.append((f"QSA keeping block {c} for block {a}, {d:.5f} away", [], {t: (a, c)}))
        out += [(f"{what} and {out[0][0]}", [t], qs) for what, _, qs in out[1:] if step < tie]
    return said, out


def head(m, x):
    """the trunk's LM head on its inputs x [n][dim] -> logits [n][vocab]"""
    d = m.dim
    out = np.empty((len(x), m.vocab), np.float64)
    xq = load("export_gguf_q4") if m.flags7 & 8 else None
    for r in range(0, m.vocab, 8192):
        nr = min(8192, m.vocab - r)
        if xq:
            rb = d // 256 * 210
            w = xq.q6k_asm_dequant(np.frombuffer(m.mm, np.uint8, nr * rb, m.off_lm + r * rb), nr, d).astype(np.float64)
        else:
            w = m.q8(m.off_lm + r * (d + d // 16), nr, d)
        out[:, r:r + nr] = rq.aq(x, 'lm') @ w.T
    return out


def trunk(m, ids, swap=None, qswap=None):
    """-> the streams after the last layer [n][hc x dim], the LM head's inputs [n][dim], the logits [n][vocab].
    swap {layer: positions}, qswap {layer: {position: (kept, left)}}: the other choices of near ties, layer()"""
    with quiet():
        H = np.tile(embedding(m, ids), (1, m.hc))
        pos = np.arange(len(ids), dtype=np.float64)
        for l in range(m.n_layers):
            H = layer(m, l, H, pos, ids, (swap or {}).get(l, ()), (qswap or {}).get(l))
        x, _ = ref.hc_mix(m, H, *m.fin, inject=False)
    return H, x, head(m, x)


def trunk_near(m, ids, t, tie, qtie, swap=None, qswap=None):
    """the near ties of the trunk's layers at position t (near()), each as (what, {layer: positions}, {layer: qswap})"""
    said, out = [], []
    with quiet():
        H = np.tile(embedding(m, ids), (1, m.hc))
        pos = np.arange(len(ids), dtype=np.float64)
        for l in range(m.n_layers):
            line, alts = near(m, l, H, pos, ids, t, tie, qtie, (qswap or {}).get(l))
            said.append(f"layer {l}: {line}")
            out += [(f"layer {l}: {what}", {l: sw} if sw else {}, {l: qs} if qs else {}) for what, sw, qs in alts]
            H = layer(m, l, H, pos, ids, (swap or {}).get(l, ()), (qswap or {}).get(l))
    return "; ".join(said), out


def inputs(m, b, H, nxt):
    """the block's streams at positions whose trunk streams are H [n][hc x dim] and whose next tokens are nxt [n]"""
    n, d = len(H), m.dim
    hn = rq.rmsnorm(H, b.f32(b.hnorm, m.hc * d), m.eps).reshape(n, m.hc, d)      # one norm over all the streams
    en = rq.rmsnorm(embedding(m, nxt), b.f32(b.enorm, d), m.eps)
    eh = b.q8(b.eh, d, 2 * d)
    return np.concatenate([rq.aq(np.concatenate([en, hn[:, s]], axis=1), 'eh') @ eh.T for s in range(m.hc)], axis=1)


def block(b, X, swap=(), qswap=None):
    """the block's layer on its inputs X [n][hc x dim] at positions 0 .. n - 1 -> its streams, the LM head's inputs
    (swap, qswap: the other choices of near ties, layer())"""
    with quiet():
        Y = layer(b, 0, X, np.arange(len(X), dtype=np.float64), swap=swap, qswap=qswap)
        x, _ = ref.hc_mix(b, Y, b.fnorm, b.fdown, b.fup, inject=False)
    return Y, x


def block_near(b, X, tie, qtie):
    """the near ties of the block at its last position (near())"""
    return near(b, 0, X, np.arange(len(X), dtype=np.float64), None, len(X) - 1, tie, qtie)


def drafts(m, b, H, ids):
    """ids t[0] .. t[n], H the trunk's streams at 0 .. n - 1 (or more of them) -> the block's streams Y [n], the LM
    head's inputs x [n][dim] and the logits [n][vocab]: row i is the draft of t[i + 2] after t[0] .. t[i + 1]"""
    n = len(ids) - 1
    Y, x = block(b, inputs(m, b, H[:n], ids[1:n + 1]))
    return Y, x, head(m, x)


def main():
    if len(sys.argv) not in (6, 7):
        raise SystemExit(__doc__)
    m = ref.Model(sys.argv[1], sys.argv[2])
    b = Block(sys.argv[3], m)
    ids = [int(t) for t in open(sys.argv[4]).read().replace("\n", "").split(",") if t.strip()]
    if len(ids) < 2:
        raise SystemExit("IDS: two tokens or more, the last one the token after which the draft comes")
    H, _, _ = trunk(m, ids[:-1])
    _, x, logits = drafts(m, b, H, ids)
    logits[-1].astype(np.float32).tofile(sys.argv[5])
    if len(sys.argv) == 7:
        x[-1].astype(np.float32).tofile(sys.argv[6])
    top = np.argsort(-logits[-1])[:5]
    print("the draft's top-5:", ", ".join(f"{t} {logits[-1][t]:.3f}" for t in top))


if __name__ == "__main__":
    main()
