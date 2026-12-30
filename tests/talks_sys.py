#!/usr/bin/env python3
"""talks_sys.py ENGINE_CMD: a state that one talk hands to another (aarch64/talks.s, tk_give_up: SLOT_SYS of a talk that
is given up goes to a talk that begins with the same tokens) is only handed on when the tokens are the same.

Where a state is moved from one talk into another existing one, the comparison of talks.s (tk_same) is the only one:
main.s's srv_reuse compares the prompt with the tokens of the talk it is run in, not with those of the talk the state
came from. tests/serve_talks.py has one text before the first turn of a user in all of its chats, so this comparison
never says no there. Here it has to:

  A: 80 tokens before <|im_start|>user (a state after them is kept: SLOT_SYS), a short question;
  B: 10 other tokens before it (too few for such a state), a question of 150 tokens;
  C: a short chat. With --talks 2 it takes A's place, and A is given up: its SLOT_SYS must not go to B.
  B2: B's first 90 tokens and another end. It may start after 80 tokens only from a state that is B's.

B2's answer and the logits after its prompt have to be those of an engine that reads B2 from position 0, and the engine
has to say that none of B2's tokens were left out (a state after 80 of them would be A's).

ENGINE_CMD is a command line of `asm-llm -m MODEL ..` with a v7 file of tests/tiny_model.py (without --serve, --talks and
--dump-logits; under QEMU as well)."""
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


b_question = some(150)
A, B, C = chat(some(80), some(20)), chat(some(10), b_question), chat(some(10), some(30))
B2 = chat(B[:10], b_question[:77] + some(40))            # B's first 90 tokens: 10, <|im_start|>user\n, 77 of the question
assert B2[:90] == B[:90] and B2[90] != B[90] and A[:80] != B[:80]
bad = 0
with tempfile.TemporaryDirectory() as tmp:
    ref, eng = Engine([], "reference", tmp), Engine(["--talks", "2"], "talks", tmp)
    for name, ids, flags in (("A", A, 0), ("B", B, 0), ("C", C, 0), ("B2", B2, 0)):
        want, got = ref.ask(ids, flags=FROM0), eng.ask(ids, flags=flags)
        ok = want[:2] == got[:2] and not (name == "B2" and got[2] >= 80)
        bad += not ok
        print(f"{name}: {len(ids)} tokens, {got[2]} not run, the answer {got[0]}: " + ("as it has to be" if ok else
              f"WRONG, from position 0 the answer is {want[0]}, the logits {want[1][:8]} and not {got[1][:8]}"), flush=True)
    codes = ref.end(), eng.end()
print(f"wrong: {bad}, exit codes: {codes[0]} {codes[1]}")
sys.exit(1 if bad or any(codes) else 0)
