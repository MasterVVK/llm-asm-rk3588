#!/usr/bin/env python3
"""talks_cut.py ENGINE_CMD: a prompt that is stopped between its parts leaves no state after more tokens than it ran.

A talk has a state after the 32 tokens of P (SLOT_PREV: a longer prompt went on from there). P comes once more, and
with --dump-logits a state after all of a prompt's tokens is not taken (main.s: srv_same), so P is run from an earlier
state, here from position 0, and the rows after that are given back to the system. It is stopped after its first part
(flag 22, n = 1: 2 tokens). The state after 32 tokens must be gone then: the rows before it are, and the talk's record
still has P's old tokens behind its 2. A later prompt that begins with P must not start from it: main.s's srv_reuse
compares no further than the talk's tokens go, and srv_snapshot leaves no state after more tokens than the prompt had.

  P, Q = P + 4 tokens, P stopped after 2, X (another talk, so the first is put away), R = P + 5 tokens.

R must not start after more than 2 tokens; its answer and the logits after its prompt have to be those of an engine
that got only the stopped P and then R (the same parts: the same bytes), and against an engine that reads R from
position 0 the logits may differ by rounding only.

An emulator may leave the rows that are given back as they were (qemu-user 6.2: madvise is a hint there), and R from the
wrong state has the right logits then: only the count shows it. tests/run_all.sh runs this with a build that writes zeros
into such rows (main.s: ROWS_ZERO), as a kernel does.

ENGINE_CMD is a command line of `asm-llm -m MODEL ..` with a v7 file of tests/tiny_model.py, --dim 512 or wider
(without --serve, --talks and --dump-logits; under QEMU as well)."""
import os, random, struct, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiny_model

FROM0, IDS, ONE_PART = 1 << 14, 1 << 16, 1 << 22
END, ERROR, OF, BEGIN = 0xFFFFFFFF, 0xFFFFFFFE, 0xFFFFFFFB, 0xFFFFFFFA
cmd = sys.argv[1:]
tok = tiny_model.Tokenizer.from_file(cmd[cmd.index("-m") + 1])
im_start, im_end, think_on, think_off, user, assistant, nl, _ = tok.chat
rnd = random.Random(int(os.environ.get("SEED") or 1))
words = [i for i in range(256, len(tok.texts) - 64) if i not in tok.chat]
some = lambda n: [rnd.choice(words) for _ in range(n)]


class Engine:
    def __init__(self, name, tmp):
        self.lg = os.path.join(tmp, name + ".logits")
        self.p = subprocess.Popen(cmd + ["--talks", "2", "--serve", "--dump-logits", self.lg], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        first = self.u32(1)[0]
        self.u32(5 if first == 0xFFFFFFFD else 7)

    def u32(self, n):
        b = self.p.stdout.read(4 * n)
        if len(b) != 4 * n: sys.exit(f"the engine closed its output, rc {self.p.wait()}")
        return struct.unpack(f"<{n}I", b)

    def ask(self, ids, flags=0, part=None):
        """-> the answer's tokens, the logits after the prompt, the prompt's tokens that were not run, how it stopped"""
        body = struct.pack(f"<{len(ids)}I", *ids)
        if part is not None: body, flags = struct.pack("<I", part) + body, flags | ONE_PART
        self.p.stdin.write(b"REQ1" + struct.pack("<III", len(body), 1, flags | IDS) + body)
        self.p.stdin.flush()
        out = []
        while True:
            a, b = self.u32(2)
            if a == BEGIN: self.u32(2); continue
            if a == OF: a, b = self.u32(2)
            if a == ERROR: sys.exit(f"refused, error {b}")
            if a == END:
                end = self.u32(12)
                with open(self.lg, "rb") as f:
                    return out, f.read(), end[7], b
            self.p.stdout.read(b); out.append(a)

    def end(self):
        self.p.stdin.close()
        return self.p.wait()


P = some(22) and [im_start, user, nl] + some(22) + [im_end, nl, im_start, assistant, nl, think_on, think_off]
Q, R, X = P + some(4), P + some(5), some(5)
assert len(P) == 32
bad, codes = 0, []
with tempfile.TemporaryDirectory() as tmp:
    e = Engine("talks", tmp)
    for name, ids, part in (("P", P, None), ("Q", Q, None), ("P stopped", P, 1), ("X", X, None)):
        got = e.ask(ids, part=part)
        ok = got[3] == (4 if part else 1) and (name != "Q" or got[2] == 32)
        bad += not ok
        print(f"{name}: {len(ids)} tokens, {got[2]} not run, stop {got[3]}" + ("" if ok else ": WRONG, not as this test needs it"), flush=True)
    r = e.ask(R); codes.append(e.end())
    e = Engine("parts", tmp); e.ask(P, part=1); parts = e.ask(R); codes.append(e.end())
    e = Engine("whole", tmp); whole = e.ask(R, flags=FROM0); codes.append(e.end())
far = lambda a, b: max(abs(x - y) for x, y in zip(struct.unpack(f"<{len(a) // 4}f", a), struct.unpack(f"<{len(b) // 4}f", b)))
ok = r[:2] == parts[:2] and r[2] <= 2 and parts[2] == 2
bad += not ok
print(f"R: {len(R)} tokens, {r[2]} not run, the answer {r[0]}: " + ("as after the stopped P alone" if ok else
      f"WRONG, after the stopped P alone {parts[2]} not run, the answer {parts[0]}, the logits up to {far(r[1], parts[1]):.4g} away"), flush=True)
d, top = far(r[1], whole[1]), max(struct.unpack(f"<{len(whole[1]) // 4}f", whole[1]))
ok = r[0] == whole[0] and d < 0.02
bad += not ok
print(f"R against the whole prompt from position 0: the logits up to {d:.4g} away (the largest {top:.4g}): " + ("rounding" if ok else "WRONG"), flush=True)
print(f"wrong: {bad}, exit codes: {codes}")
sys.exit(1 if bad or any(codes) else 0)
