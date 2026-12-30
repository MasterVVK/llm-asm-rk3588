#!/usr/bin/env python3
"""serve_joint.py ENGINE_CMD: several answers at once (flags bit 23, aarch64/joint.s). Prompts of random lengths are answered one
after the other first, then all of them beside each other, joining while others are under way, with requests of the ordinary kind
in between, some of them stopped. Every answer has to be, token for token, the one that its prompt gets alone; one that is stopped
has to be its beginning; and a talk whose answer is over has to go on as one whose answer was taken back.

ENGINE_CMD is a command line of `asm-llm ... --serve` with a v7 file (without --serve; under QEMU as well), with --talks. IDS names
a file of tokens (with commas) of which the prompts are cut. LANES (4): answers at once at most; RUNS (12): prompts; TOKENS (24), LEAST (1): tokens
of an answer; PROMPT (41): of a prompt's own part, about; SEED; ON (1): some prompts go on from an earlier answer; PLAIN (20): requests of the ordinary kind, in percent, MOVES (100): how many of 1000
tokens of theirs are followed by the byte that puts the answer beside the others; STOPS (10): how many of 1000 tokens are followed by a stop; JOINS (50): how soon, in percent, the next one
joins; DRAW=1: every second answer is drawn with settings of its own; DRAW=2: every answer with the same settings and seed, as with
the server's --fixed-draw and a temperature (there the seed is the server's own each time; no penalty: with --head-pq the tokens come from the short list of sample.s's pick_list)."""
import os, random, struct, subprocess, sys, time

FROM0, IDS, DRAW, JOIN = 1 << 14, 1 << 16, 1 << 17, 1 << 23
END, ERROR, OF, BEGIN = 0xFFFFFFFF, 0xFFFFFFFE, 0xFFFFFFFB, 0xFFFFFFFA
env = lambda name, default: int(os.environ.get(name, default))


class Engine:
    def __init__(self, cmd):
        self.p = subprocess.Popen(cmd + ["--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.ready = self.u32(8)

    def u32(self, n):
        b = self.p.stdout.read(4 * n)
        if len(b) != 4 * n: sys.exit(f"the engine closed its output, rc {self.p.wait()}")
        return struct.unpack(f"<{n}I", b)

    def send(self, ids, most, draw=None, flags=FROM0):
        body = struct.pack(f"<{len(ids)}I", *ids)
        head = struct.pack("<fffIffQ", *draw) if draw else b""
        self.p.stdin.write(b"REQ1" + struct.pack("<III", len(body), most, flags | IDS | (DRAW if draw else 0)) + head + body)
        self.p.stdin.flush()

    def stop(self, number):
        self.p.stdin.write(b"X" + struct.pack("<I", number)); self.p.stdin.flush()

    def frame(self):
        """-> kind, the talk's number (0: the request's own), a token or the end's fields or an error's code"""
        a, b = self.u32(2); of = 0
        if a == BEGIN: return "begin", b, self.u32(2)
        if a == OF: of = b; a, b = self.u32(2)
        if a == ERROR: self.u32(2); return "error", of, b
        if a == END: return "end", of, (b,) + self.u32(12)
        self.p.stdout.read(b)
        return "token", of, a


T0 = time.time()


def say(*a):
    print(f"{time.time() - T0:6.1f}", *a)


def main():
    sys.stdout.reconfigure(line_buffering=True)
    rnd = random.Random(env("SEED", 1)); lanes, runs, most = env("LANES", 4), env("RUNS", 12), env("TOKENS", 24)
    text = [int(x) for x in open(os.environ["IDS"]).read().split(",")]
    e = Engine(sys.argv[1:]); say("ready:", *e.ready)
    want = []

    def alone(ids, limit, draw, flags):
        e.send(ids, limit, draw, flags); out = []
        while True:
            kind, of, x = e.frame()
            if kind == "token": out.append(x)
            elif kind == "end": return out, x
            else: sys.exit(f"alone: {kind} {x}")

    for i in range(runs):
        n = rnd.choice([k for k in (1, 2, 3, 9, 17, 30, 41) if k <= env("PROMPT", 41)]) + rnd.randrange(4); at = rnd.randrange(len(text) - n)
        draw = (0.8, 0.95, 0.0, 40, 0.5 * (i % 4 == 1), 1.0, 1000 + i) if env("DRAW", 0) and i % 2 else None
        if env("DRAW", 0) == 2: draw = (0.8, 0.95, 0.0, 40, 0.0, 0.0, 7)    # (one setting for all, as with scripts/serve.py --fixed-draw)
        ids, limit = text[at:at + n], rnd.randrange(env("LEAST", 1), most + 1) if i % 3 else most
        base = i - 4 if env("ON", 1) and i >= 4 and i % 4 == 0 and want[i - 4][3] else None    # the text of an earlier one, its answer and more
        if base is not None: ids = want[base][0] + want[base][3] + ids; n = len(ids)
        if n + limit > e.ready[2]: base, ids, n = None, ids[-20:], 20
        if base is not None: alone(want[base][0], 1, None, FROM0)   # (then it starts where it will beside the others)
        out, x = alone(ids, limit, draw, FROM0 if base is None else 0)
        want.append((ids, limit, draw, out, x[0], base, x[8]))
        say(f"alone {i}: {n} tokens, {len(out)} of {limit}, stop {x[0]}: {out[:6]}" + ("" if base is None else f", goes on from {base}"))
    if os.environ.get("TEXTS"):         # (for a build that takes its drafts from there)
        with open(os.environ["TEXTS"], "wb") as f:
            for w in want:
                t = (w[0] + w[3])[:1023]; f.write(struct.pack("<1024I", len(t), *t, *[0] * (1023 - len(t))))
    todo, live, over, bad, widest, kept, other, moved = list(range(runs)), {}, set(), 0, 0, 0, 0, 0
    ask, plain, asked, cut = None, None, False, set()

    def check(i, out, stop, name, stopped=False):
        ids, limit, draw, right, why = want[i][:5]
        ok = stop == 3 and out == right[:len(out)] if stopped and stop == 3 else out == right and stop == why     # (3: only one that was told to stop)
        say(f"{name} {i}: {len(out)} tokens, stop {stop}" + ("" if ok else f" WRONG, alone {right} stop {why}, here {out}"))
        return not ok

    while todo or live or ask is not None:
        if ask is None and todo and len(live) < lanes and (not live or rnd.random() < env("JOINS", 50) / 100):
            # (one that goes on from another's answer: after that)
            ask = next((i for i in todo if want[i][5] is None or want[i][5] in over), None)
        if ask is not None and ask in todo:
            todo.remove(ask); plain = [] if rnd.random() < env("PLAIN", 20) / 100 else None; asked = False
            ids, limit, draw, _, _, base, _ = want[ask]
            e.send(ids, limit, draw, (FROM0 if base is None else 0) | (0 if plain is not None else JOIN))
        kind, of, x = e.frame()
        if kind == "error": sys.exit(f"error {x} with {len(live)} under way")
        if kind == "begin":
            live[of] = (ask, plain or []); kept += x[1] > 0; moved += plain is not None
            if x[1] != want[ask][6]: other += 1; say(f"{ask}: {x[1]} tokens not run, alone {want[ask][6]}")
            ask = plain = None; widest = max(widest, len(live))
        elif kind == "token":
            if of: live[of][1].append(x)
            else:
                plain.append(x)
                if not asked and rnd.random() < env("MOVES", 100) / 1000: e.p.stdin.write(b"J"); e.p.stdin.flush(); asked = True
            if of and rnd.random() < env("STOPS", 10) / 1000: e.stop(of); cut.add(of)
        elif of:
            i, out = live.pop(of); bad += check(i, out, x[0], "beside", of in cut); over.add(i); cut.discard(of)
            if x[7] >> 8 != of or x[1] != len(want[i][0]) or x[2] != len(out): bad += 1; say("WRONG end frame", of, x)
        else:
            bad += check(ask, plain, x[0], "between"); todo.append(ask); ask = plain = None  # (beside the others later)
    e.p.stdin.close(); rc = e.p.wait()
    say(f"serve_joint: {len(over)} answers beside others, up to {widest} at once, {kept} went on from a state kept, {other} started elsewhere than alone, {moved} came from an answer of the ordinary kind, {bad} wrong, rc {rc}")
    return bad != 0 or rc != 0 or min(lanes, runs) > 1 and widest < 2


if __name__ == "__main__":
    sys.exit(main())
