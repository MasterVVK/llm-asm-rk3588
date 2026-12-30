#!/usr/bin/env python3
"""talks_sys.py ENGINE_CMD: a state that one talk hands to another is only handed on when the tokens are the same
(aarch64/talks.s: tk_same, tk_alike), at the bounds of that comparison.

Where a state is moved from one talk into another existing one, the comparison of talks.s is the only one: main.s's
srv_reuse compares the prompt with the tokens of the talk it is run in, not with those of the talk the state came
from. That happens in two places:
  tk_give_up: SLOT_SYS (the state before the first turn of a user) of a talk that is given up goes to a talk that
    begins with the same tokens and has none;
  talk_pick, tk_take: a prompt that is run in the place of its talk starts from a state of another talk that is
    further on than its own ones.
tests/serve_talks.py has one text before the first turn of a user in all of its chats, so tk_give_up's comparison
never says no there. The cases here (each with an engine of its own, --talks 2 or 3; S: 80 tokens, W: 100):

  give up, another text     A = S' + a chat, B = 10 tokens + a long chat, C; A is given up. B2 = B's first 90 tokens
                            and another end: not from a state after 80 tokens (that would be A's)
  give up, the same text    A = S + a chat, B = S + a short chat (it takes A's SLOT_SYS), C; B is given up and its
                            SLOT_SYS goes to A. A2 = S and other words: 80 tokens not run (the count of the state is
                            the number of tokens in common: the bound "no more than")
  give up, the last differs A = S but for its last token, and words (no chat: no SLOT_SYS), B = S + a short chat, C; B
                            is given up. A2 = A's first 100 tokens and others: not from a state after 80 tokens
  a new talk, the same text A = the first 60 tokens of S, B = S + a short chat, C (A, the shorter one, is given up).
                            A2 = S and other words: a new talk from B's SLOT_SYS, 80 tokens not run. (The bound
                            "the other talk's tokens end before the state's", tk_give_up's `cmp x9, x20`, is not
                            reached from outside this way: of two talks the shorter one is given up first.)
  take, the same text       T1 = W, T2 = W's first 80 tokens and others (a state after 80 is kept: SLOT_PREV). W once
                            more: run in T1's place from T2's state, 80 tokens not run
  take, one token fewer     T2 = W but for token 79, and words; T3 = T2's first 90 tokens and others (a state after 80
                            of T3's tokens is kept); T1 = W, read from position 0 (so it keeps no state inside itself).
                            W once more, in T1's place: the only state that is not past its end is the one after 80
                            tokens of T3, of which 79 are in common: 0 tokens not run

In every case the last request's answer and the logits after its prompt have to be those of an engine that reads it
from position 0, and the tokens that the engine says it did not run have to be as said above. (With --dump-logits a
prompt sent once more does not start after all of its tokens: main.s, pr_nologits.)

ENGINE_CMD is a command line of `asm-llm -m MODEL ..` with a v7 file of tests/tiny_model.py (without --serve, --talks and
--dump-logits; under QEMU as well). ONLY names some of the cases (a part of the name)."""
import hashlib, os, random, struct, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiny_model

FROM0, IDS = 1 << 14, 1 << 16
END, ERROR, OF, BEGIN = 0xFFFFFFFF, 0xFFFFFFFE, 0xFFFFFFFB, 0xFFFFFFFA
cmd = sys.argv[1:]
tok = tiny_model.Tokenizer.from_file(cmd[cmd.index("-m") + 1])
im_start, im_end, think_on, think_off, user, assistant, nl, _ = tok.chat
rnd = random.Random(int(os.environ.get("SEED") or 1))
words = [i for i in range(256, len(tok.texts) - 64) if i not in tok.chat]
some = lambda n: [rnd.choice(words) for _ in range(n)]
chat = lambda before, question: before + [im_start, user, nl] + question + [im_end, nl, im_start, assistant, nl, think_on, think_off]


class Engine:
    def __init__(self, more, name, tmp):
        self.lg = os.path.join(tmp, name + ".logits")
        self.p = subprocess.Popen(cmd + more + ["--serve", "--dump-logits", self.lg], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL)
        first = self.u32(1)[0]
        self.u32(5 if first == 0xFFFFFFFD else 7)

    def u32(self, n):
        b = self.p.stdout.read(4 * n)
        if len(b) != 4 * n: sys.exit(f"the engine closed its output, rc {self.p.wait()}")
        return struct.unpack(f"<{n}I", b)

    def ask(self, ids, most=2, flags=0):
        """-> the answer's tokens, the logits after the prompt, the prompt's tokens that were not run"""
        body = struct.pack(f"<{len(ids)}I", *ids)
        self.p.stdin.write(b"REQ1" + struct.pack("<III", len(body), most, flags | IDS) + body)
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
                    return out, hashlib.md5(f.read()).hexdigest(), end[7]
            self.p.stdout.read(b); out.append(a)

    def end(self):
        self.p.stdin.close()
        return self.p.wait()


S, W, V, U = some(80), some(100), some(40), some(30)
other = lambda w: next(x for x in words if x != w)
long_question = some(150)
B_long = chat(some(10), long_question)
S79 = S[:79] + [other(S[79])]                                      # S but for its last token
A_raw = S79 + some(60)
W79 = W[:79] + [other(W[79])]
T2b = W79 + some(40)
C = chat(some(10), some(30))
# name, --talks, the requests, the last one's tokens not run: a number or a limit below which they have to be
CASES = [
    ("give up, another text", 2, [chat(some(80), some(20)), B_long, C, chat(B_long[:10], long_question[:77] + some(40))], ("<", 80)),
    ("give up, the same text", 2, [chat(S, some(20)), chat(S, some(4)), C, S + some(30)], ("=", 80)),
    ("give up, the last differs", 2, [A_raw, chat(S, some(4)), C, A_raw[:100] + some(30)], ("<", 80)),
    ("a new talk, the same text", 2, [S[:60], chat(S, some(4)), C, S + some(30)], ("=", 80)),
    ("take, the same text", 3, [W, W[:80] + V, W], ("=", 80)),
    ("take, one token fewer", 3, [T2b, T2b[:90] + U, (W, FROM0), W], ("=", 0)),
]
only = os.environ.get("ONLY")
bad = 0
with tempfile.TemporaryDirectory() as tmp:
    ref = Engine([], "reference", tmp)
    for name, talks, asked, (how, n) in CASES:
        if only and only not in name: continue
        eng = Engine(["--talks", str(talks)], "talks", tmp)
        for i, ids in enumerate(asked):
            ids, flags = ids if isinstance(ids, tuple) else (ids, 0)
            got = eng.ask(ids, flags=flags)
        want = ref.ask(ids, flags=FROM0)
        ok = want[:2] == got[:2] and (got[2] == n if how == "=" else got[2] < n)
        bad += not ok
        print(f"{name}: the last of {len(asked)} requests: {len(ids)} tokens, {got[2]} not run (has to be {how} {n}): " +
              ("as it has to be" if ok else "WRONG" + ("" if want[:2] == got[:2] else
               f", from position 0 the answer is {want[0]} and not {got[0]}, the logits {want[1][:8]} and not {got[1][:8]}")), flush=True)
        bad += eng.end() != 0
    bad += ref.end() != 0
print(f"wrong: {bad}")
sys.exit(1 if bad else 0)
