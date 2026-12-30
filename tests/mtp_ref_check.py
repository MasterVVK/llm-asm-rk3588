#!/usr/bin/env python3
"""mtp_ref_check.py ENGINE MODEL [engine options]: the MTP block's drafts (MODEL.mtp beside the model) against those of
scripts/ref_q4_mtp.py, the NumPy reference in float64 that shares no code with the engine.

For a small model of tests/tiny_model.py (--dim 512 --head-dim 256 --layers 2 --end-gain 0: an answer that does not end;
without --ple). No other test says that the block's numbers are the model's: sample_check --drafts and mtp_budget say
that the answer with drafts is the answer without them, which a wrong draft does not change.

What the engine shows of a draft: --head-log FILE has, for every LM head it computes, a u32 (0: the trunk's, 1: the
block's) and the head's input (dim f32); --mtp-stats counts the drafts and those that were the trunk's next token.
The draft's token itself is not printed. It shows in the count, and with --mtp-spec in the trunk's record of the
position where the draft stood as a token: the trunk's head input there is that of the text with the draft.

For each SEED (a prompt of PROMPT random tokens, N tokens of answer), three runs of the engine:
  plain   --mtp-stats: a draft after every token, each from the trunk's streams;
  spec    --mtp-spec: passes of the trunk over the pending token and one draft, if its probability is --mtp-first's
          0.4 or more;
  chain   --mtp-spec --mtp-first 0 --mtp-gate 0 --mtp-draft 3: three drafts a pass, the second and third from the
          block's own streams and the draft before (mtp_chain); the entries of drafts that the trunk takes stay.
and for each the same steps in the reference (as aarch64/main.s's loop of --mtp-spec and mtp.s's mtp_chain have them):
  - every record of the log is of the kind the reference expects, and its cosine with the reference's head input is
    COS or more;
  - the answer is the plain run's, and that is the reference's trunk's;
  - the two counts of --mtp-stats are the reference's.

The reference rounds the input of every quantized matrix as the engine's kernels do (int8 per block of 32 values: ref_q35.py's
REF_ACTQ), in float64 otherwise: the two then agree to five digits, and COS is 0.9999. FLOAT=1: without that rounding,
the model's numbers as they are; the engine is a rounding away and COS is 0.999.

Either way a choice between two nearly equal numbers may fall the other way in the engine. Four kinds are looked for,
said, and not counted as wrong, each only where the reference's two numbers are as near as written here:
  - a draft's token is the largest logit of the reference's head, in float64 without rounding. The same head with the
    kernels' rounding of its input, on the engine's own record, gives the engine's logits to four decimals: where
    that is another token, within LTIE (0.25) of the first in the reference, the steps go on with it. (The rounding
    of the head's input moves a logit by up to 0.12, measured.)
  - a record below COS, of the block or of the trunk, is tried with the layer's router of experts taking its next
    expert in the place of the last one used, if the two logits are within TIE (0.01), and
  - with QSA keeping a block it left in the place of one it kept, for every such pair within QTIE (0.01) of each
    other, and with both: one of these has to give COS, and that choice then stays for the steps after it;
  - a probability (the softmax of the engine's logits, as above) within NEAR (0.002) of --mtp-first's or --mtp-gate's
    threshold ends the comparison of that run there.
What the engine really took as a draft shows either way: in the trunk's record of the draft's position, and in the counts.

Needs numpy. The reference takes about a second a run for a prompt of 24 and an answer of 30 tokens."""
import os, random, re, struct, subprocess, sys, tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import ref_q4_mtp as R

engine, model, options = sys.argv[1], sys.argv[2], sys.argv[3:]
with open(model, "rb") as f:
    head = f.read(512)
if head[4] != 7: sys.exit("an .asmbin v7 is needed")
flags7 = struct.unpack_from("<I", head, 236)[0]
if flags7 & 2: sys.exit("a model without the n-gram table is needed (tests/tiny_model.py without --ple)")
if not flags7 & 8: sys.exit("a model with a Q6_K LM head is needed (the passes of --mtp-spec log one head a position with it)")
vocab, t_size, chat = struct.unpack_from("<I", head, 32)[0], struct.unpack_from("<Q", head, 472)[0], struct.unpack_from("<8I", head, 192)
SEEDS = [int(x) for x in (os.environ.get("SEEDS") or "8 13").replace(",", " ").split()]
N, PROMPT = int(os.environ.get("N") or 30), int(os.environ.get("PROMPT") or 24)
FLOAT = bool(os.environ.get("FLOAT"))
R.rq.ACTQ = not FLOAT                           # the kernels' rounding of activations, in ref_q35.py's aq()
COS, TIE = float(os.environ.get("COS") or (0.999 if FLOAT else 0.9999)), 0.01
LTIE, QTIE, NEAR = 0.25, 0.01, 0.002
VERBOSE = bool(os.environ.get("VERBOSE"))
GATE4 = 0.9                                     # constants.s, SPEC_GATE4: the fourth draft's threshold at least
RUNS = [("plain", ["--mtp-stats"], None),
        ("spec", ["--mtp-spec", "--mtp-stats"], (1, 0.8, 0.4)),
        ("chain", ["--mtp-spec", "--mtp-stats", "--mtp-first", "0", "--mtp-gate", "0", "--mtp-draft", "3"], (3, 0.0, 0.0))]
if os.environ.get("RUNS"):
    RUNS = [r for r in RUNS if r[0] in os.environ["RUNS"].replace(",", " ").split()]


def cosine(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(a @ b / np.sqrt((a @ a) * (b @ b))) if a.any() and b.any() and np.isfinite(a).all() else 0.0


class Lost(Exception):
    """the engine's log and the reference's steps part ways: nothing after it can be compared"""


class Log:
    """the engine's records in turn, each against what the reference expects there"""

    def __init__(self, records):
        self.rec, self.k, self.bad, self.n, self.least, self.notes = records, 0, 0, [0, 0], [1.0, 1.0], []

    def peek(self, kind, what):
        if self.k >= len(self.rec):
            raise Lost(f"the engine's log ends after {self.k} records, the reference expects {what}")
        if self.rec["k"][self.k] != kind:
            raise Lost(f"record {self.k + 1} of the engine's log is {'a draft' if kind == 0 else 'the trunk'}'s, the reference expects {what}")
        return self.rec["x"][self.k]

    def mark(self, kind, cos, what, note=""):
        self.k += 1
        self.n[kind] += 1
        self.least[kind] = min(self.least[kind], cos)
        if cos < COS:
            self.bad += 1
            self.notes.append(f"record {self.k}, {what}: cosine {cos:.5f}: WRONG{note}")
        elif note:
            self.notes.append(f"record {self.k}, {what}: cosine {cos:.5f}{note}")


class Trunk:
    """the reference's trunk, with the other choices of the near ties that the engine's records have shown"""

    def __init__(self, m, log):
        self.m, self.log, self.swap, self.qswap, self.changed = m, log, {}, {}, False

    def run(self, ids):
        return R.trunk(self.m, ids, self.swap, self.qswap)

    def record(self, ids, t, res, what):
        """the engine's next record against the head input at position t of res = run(ids) -> res, or the run with the
        other choice of a near tie at t that gives the record (kept for the runs after it: self.changed)"""
        e = self.log.peek(0, what)
        cos, note = cosine(e, res[1][t]), ""
        if cos < COS:
            said, alts = R.trunk_near(self.m, ids, t, TIE, QTIE, self.swap, self.qswap)
            note = f" ({said})"
            for name, sw, qs in alts:
                swap = {l: sorted(set(self.swap.get(l, [])) | set(sw.get(l, []))) for l in set(self.swap) | set(sw)}
                qswap = {l: {**self.qswap.get(l, {}), **qs.get(l, {})} for l in set(self.qswap) | set(qs)}
                trial = R.trunk(self.m, ids, swap, qswap)
                if cosine(e, trial[1][t]) >= COS:
                    note = f" with {name}; {cos:.5f} without: NOT COUNTED (a near tie)"
                    res, cos, self.swap, self.qswap, self.changed = trial, cosine(e, trial[1][t]), swap, qswap, True
                    break
        self.log.mark(0, cos, what, note)
        return res

    def forget(self, c):
        """the choices at positions after c go: other tokens will stand there"""
        self.swap = {l: [t for t in ts if t <= c] for l, ts in self.swap.items()}
        self.qswap = {l: {t: v for t, v in d.items() if t <= c} for l, d in self.qswap.items()}


def heads(m, x, e):
    """the reference's LM head in float64 on its own input x; with the kernels' rounding of the input on the engine's
    record e, which gives the engine's logits"""
    was = R.rq.ACTQ
    try:
        R.rq.ACTQ = False
        mine = R.head(m, x[None])[0]
        R.rq.ACTQ = True
        return mine, R.head(m, np.asarray(e, np.float64)[None])[0]
    finally:
        R.rq.ACTQ = was


def token(m, log, x, e, what):
    """the draft's token and the engine's logits: the largest logit of the reference's head input x; the head on the
    engine's record e says which of two near ones the engine has"""
    logits, mine = heads(m, x, e)
    d, de = int(logits.argmax()), int(mine.argmax())
    if VERBOSE:
        print(f"    {what}: " + ", ".join(f"{t} {logits[t]:.4f} ({mine[t]:.4f} by the engine's record)" for t in np.argsort(-logits)[:3]), flush=True)
    if d != de:
        near = logits[d] - logits[de] <= LTIE
        log.notes.append(f"{what}: token {d} ({logits[d]:.4f}; {logits[de]:.4f} for {de}) in the reference, {de} ({mine[de]:.4f}; {mine[d]:.4f} for {d}) "
                         f"by the head on the engine's record: " + ("NOT COUNTED (a near tie), on with the second" if near else "WRONG"))
        log.bad += not near
        if near: d = de
    return d, mine


def draft_record(b, log, X, e, what, Y=None, x=None):
    """the block at the last entry of X against the engine's record e -> its streams and head input there; below COS
    with the other choice of a near tie (the router of experts, QSA's blocks, or both) if one gives the record"""
    if x is None:
        Y, x = R.block(b, X)
        Y, x = Y[-1], x[-1]
    cos, note = cosine(e, x), ""
    if cos < COS:
        said, alts = R.block_near(b, X, TIE, QTIE)
        note = f" ({said})"
        for name, swap, qswap in alts:
            Y2, x2 = R.block(b, X, swap=swap, qswap=qswap)
            if cosine(e, x2[-1]) >= COS:
                note = f" with {name}; {cos:.5f} without: NOT COUNTED (a near tie)"
                Y, x, cos = Y2[-1], x2[-1], cosine(e, x2[-1])
                break
    if cos < COS and os.environ.get("DUMP"):
        np.savez(f"{os.environ['DUMP']}.{log.k + 1}.npz", X=X, e=e)
    log.mark(1, cos, what, note)
    return Y, x


class Drafter:
    """the block's entries (its inputs by position) and its steps"""

    def __init__(self, m, b, log):
        self.m, self.b, self.log, self.X, self.Y = m, b, log, [], None

    def fill(self, H, T, a, c):
        """the entries a .. c from the trunk's streams there and the tokens after them (mtp_prefill)"""
        del self.X[a:]
        self.X.extend(R.inputs(self.m, self.b, H[a:c + 1], T[a + 1:c + 2]))

    def entry(self, d):
        """one more entry from the block's own streams of the last step and the draft d (mtp_chain)"""
        self.X.append(R.inputs(self.m, self.b, self.Y[None], [d])[0])

    def step(self, what, wantp):
        """the block at its last entry: the draft's token and probability; its record of the engine's log"""
        e = self.log.peek(1, what)
        self.Y, x = draft_record(self.b, self.log, np.stack(self.X), e, what)
        d, logits = token(self.m, self.log, x, e, what)
        return d, float(1 / np.exp(logits - logits.max()).sum()) if wantp else 1.0


def plain(m, b, T, n, log):
    """--mtp-stats: a draft after every token -> the drafts compared and those right, the tokens of the right ones"""
    tr = Trunk(m, log)
    res = tr.run(T[:-1])
    for i in range(n):
        res = tr.record(T[:-1], i, res, f"the trunk at position {i} (the prompt)")
    drafts, X = [], None
    for i in range(n - 1, len(T) - 1):                  # the draft of T[i + 2] after T[i + 1]
        if i >= n:
            res = tr.record(T[:-1], i, res, f"the trunk at position {i}")
        if X is None or tr.changed:
            X = R.inputs(m, b, res[0], T[1:])
            Y, dx = R.block(b, X)
            tr.changed = False
        what = f"the draft at position {i} (of token {i + 2})"
        e = log.peek(1, what)
        _, xi = draft_record(b, log, X[:i + 1], e, what, Y[i], dx[i])
        drafts.append(token(m, log, xi, e, what)[0])
    right = [d for i, d in enumerate(drafts[:-1]) if d == T[n + 1 + i]]         # the last draft has no token to meet
    return len(drafts) - 1, len(right), right, [int(t) for t in res[2][n - 1:].argmax(1)]


def spec(m, b, T, n, log, dmax, gate, first):
    """--mtp-spec, as main.s's loop: -> the drafts in passes, those taken, the tokens of those taken"""
    tr = Trunk(m, log)
    res = tr.run(T[:-1])
    for i in range(n):
        res = tr.record(T[:-1], i, res, f"the trunk at position {i} (the prompt)")
    dr = Drafter(m, b, log)
    wantp = dmax > 1 and gate > 0 or first > 0
    n_drafts, taken = 0, []

    def near(p, limit, what):
        if abs(p - limit) < NEAR:
            raise Lost(f"{what}: probability {p:.4f} at the threshold {limit}: NOT COUNTED from here")

    def chain(c, budget):
        """the draft at c (of token c + 2) and those after it -> the drafts of the pass, the chain's steps"""
        d, p = dr.step(f"the draft at position {c} (of token {c + 2})", wantp)
        if first > 0:
            near(p, first, f"the draft at position {c}")
            if p < first:
                return [], 0
        out, steps, limit = [d], 0, max(1, min(dmax, budget))
        while len(out) < limit:
            least = gate if len(out) < 3 else max(gate, GATE4)
            if gate > 0: near(p, least, f"the drafts after position {c}")
            if p < least:
                break
            dr.entry(out[-1])
            d, p1 = dr.step(f"draft {len(out) + 1} of the pass, at position {c + len(out)} (of token {c + len(out) + 2})", wantp)
            steps += 1
            if gate > 0: near(p * p1, least, f"the drafts after position {c}")
            if p * p1 < least:
                break
            p *= p1
            out.append(d)
        return out, steps

    dr.fill(res[0], T, 0, n - 1)
    P, out, nxt = n, 1, n                               # the pending token's position, the tokens out, spec_next
    ds, steps = chain(n - 1, N - 2)
    while out < N:
        if not ds:
            res = tr.record(T[:-1], P, res, f"the trunk at position {P} (a pass without drafts)")
            a = 0
        else:
            ids = T[:P + 1] + ds
            pres = tr.run(ids)
            for j in range(len(ds) + 1):
                pres = tr.record(ids, P + j, pres, f"the trunk at position {P + j}" + (f", where draft {j} of the pass ({ds[j - 1]}) stands" if j else ", before the pass's drafts"))
            mine = [int(t) for t in pres[2][P:].argmax(1)]
            a = 0
            while a < len(ds) and ds[a] == mine[a]:
                a += 1
            if VERBOSE: print(f"    pass at {P}: drafts {ds}, the trunk's {mine}, {a} taken; records up to {log.k}", flush=True)
            if mine[:a + 1] != T[P + 1:P + a + 2]:
                raise Lost(f"after position {P} the reference's trunk gives {mine[:a + 1]}, the engine's answer has {T[P + 1:P + a + 2]}")
            n_drafts += len(ds)
            taken += ds[:a]
        out += a + 1
        c = P + a
        P = c + 1
        tr.forget(c)
        if tr.changed:                                  # a near tie at a position that stays: the streams after it
            res, tr.changed = tr.run(T[:-1]), False
        if N - out <= 1:                                # one token left: without drafts
            ds, steps = [], 0
            continue
        nxt += min(a, steps)                            # the chain's entries of the drafts taken stay
        dr.fill(res[0], T, nxt, c)
        ds, steps = chain(c, N - out - 1)
        nxt = c + 1
    return n_drafts, len(taken), taken


bad = 0
rnd_words = [i for i in range(256, vocab - 64) if i not in chat]
with tempfile.TemporaryDirectory() as tmp:
    table, hlog = os.path.join(tmp, "table"), os.path.join(tmp, "heads")
    with open(table, "wb") as f:
        f.truncate(t_size)
    m = R.ref.Model(model, table)
    b = R.Block(model + ".mtp", m)
    for seed in SEEDS:
        rnd = random.Random(seed)
        prompt = [rnd.choice(rnd_words) for _ in range(PROMPT)]
        answer = None
        for name, more, how in RUNS:
            if os.path.exists(hlog): os.remove(hlog)
            cmd = [engine, "-m", model, "--mtp", model + ".mtp", "--raw", "--print-tokens", "--tokens", ",".join(map(str, prompt)), "-n", str(N),
                   "--head-log", hlog] + more + options
            e = subprocess.run(cmd, capture_output=True)
            err = e.stderr.decode(errors="replace")
            g = re.search(r"GEN_TOKENS:([\d,]*)", err)
            s = re.search(r"(\d+) drafts, (\d+) of them the trunk's next token", err)
            if e.returncode or not g or not s or not os.path.exists(hlog):
                bad += 1; print(f"seed {seed}, {name}: WRONG, the engine's exit code {e.returncode}, its tokens, counts or log missing\n{err[-300:]}"); continue
            gen = [int(t) for t in g.group(1).split(",") if t]
            if len(gen) != N:
                bad += 1; print(f"seed {seed}, {name}: WRONG, an answer of {len(gen)} tokens for -n {N} (a model made with --end-gain 0 is needed)"); continue
            if answer is None: answer = gen
            T = prompt + answer
            log = Log(np.fromfile(hlog, np.dtype([("k", "<u4"), ("x", "<f4", (m.dim,))])))
            lost, mine = "", None
            try:
                if how is None:
                    *mine, right, trunk = plain(m, b, T, PROMPT, log)
                    if trunk != answer:
                        k = next(i for i in range(N) if trunk[i] != answer[i])
                        raise Lost(f"token {k + 1} of the answer is {answer[k]}, the reference's trunk gives {trunk[k]}")
                else:
                    *mine, right = spec(m, b, T, PROMPT, log, *how)
                if log.k != len(log.rec):
                    raise Lost(f"the engine's log has {len(log.rec) - log.k} records more than the reference's steps")
            except Lost as why:
                lost = str(why)
            counts = [int(s.group(1)), int(s.group(2))]
            wrong = log.bad + (gen != answer) + bool(lost and "NOT COUNTED" not in lost) + (not lost and mine != counts)
            bad += wrong
            print(f"seed {seed}, {name}: {log.n[1]} draft records, least cosine {log.least[1]:.5f}; {log.n[0]} of the trunk, least {log.least[0]:.5f}; "
                  + (f"{counts[0]} drafts, {counts[1]} of them the trunk's next token, the reference's {mine[0]} and {mine[1]}"
                     f" ({sum(d >= m.dim for d in right)} of those with a token of {m.dim} or more)" if mine else f"{counts[0]} drafts, {counts[1]} right")
                  + ("" if gen == answer else "; the answer is NOT the plain run's") + f": {'WRONG' if wrong else 'as it has to be'}"
                  + "".join("\n    " + line for line in log.notes[:6] + ([f"and {len(log.notes) - 6} more"] if len(log.notes) > 6 else []) + ([lost] if lost else [])),
                  flush=True)
print("wrong:", bad)
sys.exit(1 if bad else 0)
