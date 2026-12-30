#!/usr/bin/env python3
"""serve_snap.py ENGINE_CMD: where the engine keeps a state inside a prompt, at the very limits of main.s's two rules.

ENGINE_CMD is a command line of `asm-llm -m MODEL ... --serve` (without --serve; under QEMU as well, a small model of
tests/tiny_model.py will do). The chat's tokens come from MODEL's header (192: <|im_start|>, <|im_end|>, .., user, assistant,
a line's end), the words are any other tokens. SNAP (64) is SRV_SNAP_MIN of main.s, for an engine built with another one.

  1. the state before the first turn of a user is kept from SNAP tokens on: a second chat with the same system part of
     exactly SNAP tokens starts after them (the end frame's tokens not run), one of SNAP - 1 tokens from the start;
  2. two prompts with SNAP + 2 tokens in common (so that the last multiple of 16 is SNAP itself): the second one leaves a
     state after SNAP tokens, the third starts there. With SNAP + 15 in common as well, with SNAP - 1 not (start 0);
  3. whatever was not run, the answer is the one that the same engine gives from position 0 (flag bit 14).

tests/serve_talks.py has the same rules for many random chats, but none of its texts is as long as the limit exactly:
an engine whose limit is one more passes it. Without --talks every case has an engine of its own (30 MB, a tenth of a
second); with --talks N (4 or more) all go to one engine one after the other, each with another system part."""
import os, random, struct, subprocess, sys

IDS, FROM0 = 1 << 16, 1 << 14
N, SNAP = int(os.environ.get("N") or 3), int(os.environ.get("SNAP") or 64)
cmd = sys.argv[1:]
with open(cmd[cmd.index("-m") + 1], "rb") as f:
    head = f.read(256)
IM_START, IM_END, _, _, USER, ASSISTANT, NL, _ = struct.unpack_from("<8I", head, 192)
if not IM_START or not USER: sys.exit("the model's header has no chat tokens (an .asmbin v7 is needed)")


class Engine:
    def __init__(self):
        self.p = subprocess.Popen(cmd + ["--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        ready = self.u32(8)
        if ready[0] != 0xFFFFFFFC: sys.exit("no ready frame")
        self.vocab = ready[1]

    def u32(self, n):
        b = self.p.stdout.read(4 * n)
        if len(b) != 4 * n: sys.exit("the engine closed its output")
        return struct.unpack(f"<{n}I", b)

    def ask(self, ids, flags=0):
        """-> its tokens, how many of the prompt's were not run"""
        body = struct.pack(f"<{len(ids)}I", *ids)
        self.p.stdin.write(b"REQ1" + struct.pack("<III", len(body), N, flags | IDS) + body)
        self.p.stdin.flush()
        out = []
        while True:
            t, k = self.u32(2)
            if t == 0xFFFFFFFE: sys.exit(f"refused, error {k}")
            if t == 0xFFFFFFFF: return out, self.u32(12)[7]
            self.p.stdout.read(k); out.append(t)

    def end(self):
        self.p.stdin.close()
        return self.p.wait()


one = "--talks" in cmd
eng = Engine() if one else None
vocab = eng.vocab if one else struct.unpack_from("<I", head, 32)[0]
lo, hi = (1000, 20000) if vocab > 40000 else (256, vocab - 64)      # (tiny_model.py: the special tokens from vocab - 64 on)
rnd = random.Random(int(os.environ.get("SEED") or 1))
words = [i for i in range(lo, hi) if i not in (IM_START, IM_END, USER, ASSISTANT, NL)]
some = lambda n: [rnd.choice(words) for _ in range(n)]
turn = lambda who, text: [IM_START, who, NL] + text + [IM_END, NL]
bad, rcs = 0, []


def case(what, prompts, want):
    """prompts one after the other to an engine: the tokens not run of each have to be want's; the answers those from 0"""
    global bad
    e = eng or Engine()
    got = [e.ask(p) for p in prompts]
    ref = [e.ask(p, FROM0) for p in prompts]
    if not eng: rcs.append(e.end())
    ok = [g[1] for g in got] == want and [g[0] for g in got] == [r[0] for r in ref] and all(r[1] == 0 for r in ref)
    bad += not ok
    print(f"{what}: tokens not run {[g[1] for g in got]}, {'as it has to be' if ok else 'WRONG: it has to be ' + str(want)}"
          + ("" if [g[0] for g in got] == [r[0] for r in ref] else f"; ANSWERS {[g[0] for g in got]}, from 0 {[r[0] for r in ref]}"), flush=True)


def chats(system, n):
    """n chats of one system part, each with another question (their first words differ)"""
    first = rnd.sample(words, n)
    return [system + turn(USER, [w] + some(9)) + [IM_START, ASSISTANT, NL] for w in first]


# 1. the state before the first turn of a user: system parts of SNAP - 1, SNAP and SNAP + 1 tokens. (With SNAP - 1 the
#    two chats have SNAP + 2 tokens in common, as "<|im_start|>user\n" is the same: rule 2's state, for a third one.)
for n, want in ((SNAP, [0, SNAP, SNAP]), (SNAP + 1, [0, SNAP + 1, SNAP + 1]), (SNAP - 1, [0, 0, SNAP])):
    case(f"1. a system part of {n} tokens, three chats", chats(turn(some(1)[0], some(n - 5)), 3), want)
# 2. no turn of a user at all (a text that is gone on with): n tokens in common, then other ones
for n, want in ((SNAP + 2, [0, 0, SNAP]), (SNAP + 15, [0, 0, SNAP]), (SNAP + 16, [0, 0, SNAP + 16]), (SNAP - 1, [0, 0, 0])):
    start = some(n)
    case(f"2. three prompts with {n} tokens in common", [start + [w] + some(11) for w in rnd.sample(words, 3)], want)
if eng: rcs.append(eng.end())
print("wrong:", bad, "exit codes:", *rcs)
sys.exit(1 if bad or any(rcs) else 0)
