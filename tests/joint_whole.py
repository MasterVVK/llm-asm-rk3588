#!/usr/bin/env python3
"""joint_whole.py ENGINE_CMD: an answer beside others (flags bit 23, aarch64/joint.s) that takes its tokens from the whole
head, in the place of one that had drafts.

ENGINE_CMD is a command line of `asm-llm -m MODEL --mtp MODEL.mtp --mtp-spec --head-pq FILE --talks 4 ..` (without --serve;
under QEMU as well). Only with --head-pq do the answers of joint.s have drafts: FILE for a small model of
tests/tiny_model.py is made by tests/tiny_head.py. The model's answers have to end by themselves now and then (tiny_model.py
without --end-gain 0).

PAIRS (6) times, each with an engine of its own: answer A is asked for beside others, greedy, of up to 200 tokens, so that
it ends when the model ends it, in the middle of its drafts; then answer B in its place, with a presence penalty below 0:
that takes the whole head (sample.s: smp_whole), and such an answer has no drafts (joint.s: LN_FULL). To be so:
  - B's tokens are those that the same request gets alone (asked before, without bit 23), and A's too;
  - the engine's own count at its end ("[asm-llm] joint  : .. T tokens a pass of R rows", the last such line is B's when B
    has two tokens or more): a token and a row a pass, 1.00 and 1.00. A row more is a draft that A left behind.
At least one A must have had drafts and ended by itself, or the test has shown nothing (it says so and fails).
WORDS names a file of tokens (with commas) of which the prompts are drawn instead of the whole vocabulary: those of a
text in Cyrillic, for an engine with --keep-script (aarch64/script.s; joint.s keeps each answer's state of it).""" 
import os, random, re, struct, subprocess, sys, tempfile

FROM0, IDS, DRAW, JOIN = 1 << 14, 1 << 16, 1 << 17, 1 << 23
END, ERROR, OF, BEGIN = 0xFFFFFFFF, 0xFFFFFFFE, 0xFFFFFFFB, 0xFFFFFFFA
PAIRS, MOST = int(os.environ.get("PAIRS") or 6), 200
WHOLE = (0.0, 1.0, 0.0, 0, -0.25, 0.0, 7)       # temperature 0, top-p, min-p, top-k, presence penalty, frequency penalty, seed
cmd = sys.argv[1:]
with open(cmd[cmd.index("-m") + 1], "rb") as f:
    head = f.read(256)
vocab, chat = struct.unpack_from("<I", head, 32)[0], struct.unpack_from("<8I", head, 192)
rnd = random.Random(int(os.environ.get("SEED") or 1))
words = [i for i in range(*((1000, 20000) if vocab > 40000 else (256, vocab - 64))) if i not in chat]
if os.environ.get("WORDS"):          # prompts of these tokens instead (a text in Cyrillic: with --keep-script the rules are on)
    with open(os.environ["WORDS"]) as f:
        words = [int(x) for x in f.read().replace(",", " ").split()]


class Engine:
    def __init__(self, err):
        self.p = subprocess.Popen(cmd + ["--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        if self.u32(8)[0] != 0xFFFFFFFC: sys.exit("no ready frame")

    def u32(self, n):
        b = self.p.stdout.read(4 * n)
        if len(b) != 4 * n: sys.exit(f"the engine closed its output, rc {self.p.wait()}")
        return struct.unpack(f"<{n}I", b)

    def ask(self, ids, most, draw, flags):
        """-> the answer's tokens, its stop"""
        body = struct.pack(f"<{len(ids)}I", *ids)
        self.p.stdin.write(b"REQ1" + struct.pack("<III", len(body), most, flags | IDS | FROM0 | (DRAW if draw else 0))
                           + (struct.pack("<fffIffQ", *draw) if draw else b"") + body)
        self.p.stdin.flush()
        out = []
        while True:
            a, b = self.u32(2)
            if a == BEGIN: self.u32(2); continue
            if a == OF: a, b = self.u32(2)
            if a == ERROR: sys.exit(f"refused, error {b}")
            if a == END: self.u32(12); return out, b
            self.p.stdout.read(b); out.append(a)


bad = shown = 0
for pair in range(PAIRS):
    pa, pb = ([rnd.choice(words) for _ in range(rnd.randrange(20, 40))] for _ in range(2))
    with tempfile.TemporaryFile() as err:
        e = Engine(err)
        wa, wb = e.ask(pa, MOST, None, 0), e.ask(pb, 12, WHOLE, 0)
        ga, gb = e.ask(pa, MOST, None, JOIN), e.ask(pb, 12, WHOLE, JOIN)
        e.p.stdin.close(); rc = e.p.wait()
        err.seek(0)
        lines = re.findall(r"joint  : 1 answers a pass: (\d+) passes.*; ([\d.]+) tokens a pass of ([\d.]+) rows", err.read().decode("utf-8", "replace"))
    drafted = len(ga[0]) < MOST and len(lines) == 2 and float(lines[0][2]) > 1 and len(gb[0]) >= 2
    shown += drafted
    ok = ga == wa and gb == wb and rc == 0 and (len(gb[0]) < 2 or len(lines) >= 1 and (float(lines[-1][1]), float(lines[-1][2])) == (1.0, 1.0))
    bad += not ok
    print(f"pair {pair}: A {len(ga[0])} tokens, stop {ga[1]}" + (f", {lines[0][1]} tokens a pass of {lines[0][2]} rows" if len(lines) == 2 else "")
          + f"; B by the whole head {len(gb[0])} tokens" + (f", {lines[-1][1]} tokens a pass of {lines[-1][2]} rows" if lines and len(gb[0]) >= 2 else "")
          + (": as it has to be" if ok else f": WRONG (alone: A {wa}, B {wb}; here A {ga}, B {gb}; rc {rc})"), flush=True)
if not shown: bad += 1; print("WRONG: no A had drafts and ended by itself before a B of two tokens or more: nothing was tested")
print("wrong:", bad)
sys.exit(1 if bad else 0)
