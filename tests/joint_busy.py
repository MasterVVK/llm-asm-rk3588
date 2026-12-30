#!/usr/bin/env python3
"""joint_busy.py ENGINE_CMD: a prompt that goes on from the text of a talk whose answer is being written beside others
(aarch64/joint.s; aarch64/talks.s, talk_pick: a talk that is busy is not the place of another prompt, but its states are
there to take).

  A: a prompt of PROMPT (40) tokens, its answer of up to TOKENS (40) tokens beside others (flags bit 23);
  B: A's prompt and 20 more tokens, sent as soon as A's answer has begun;
  C: A's prompt, the first 3 tokens of A's answer and 20 more, sent as soon as B's has begun.
B and C have to start from the state after A's prompt (PROMPT tokens not run: the state of a busy talk is taken), in a talk of
their own, and all three answers have to be, token for token, those that the prompts get alone from position 0. If A's
answer is over before C has begun, nothing was tested: rc 2.

ENGINE_CMD is a command line of `asm-llm -m MODEL ..` with a v7 file of tests/tiny_model.py made with --end-gain 0 (the
answers do not end early) and --talks 4 (without --serve; under QEMU as well). TOKENS, SEED. PROMPT above 512 also passes main.s's rows_back
(srv_trim after the join: the rows of the prompt's buffers from 512 on go back to the system); it needs a larger -c, as
the three texts and what A may still get have to have room beside each other (else the engine refuses: error 8)."""
import os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiny_model
from serve_joint import Engine, FROM0, JOIN

cmd = sys.argv[1:]
tok = tiny_model.Tokenizer.from_file(cmd[cmd.index("-m") + 1])
rnd = random.Random(int(os.environ.get("SEED") or 1))
most, plen = int(os.environ.get("TOKENS") or 40), int(os.environ.get("PROMPT") or 40)
words = [i for i in range(256, len(tok.texts) - 64) if i not in tok.chat]
some = lambda n: [rnd.choice(words) for _ in range(n)]
e = Engine(cmd)


def alone(ids, limit):
    e.send(ids, limit, None, FROM0); out = []
    while True:
        kind, of, x = e.frame()
        if kind == "token": out.append(x)
        elif kind == "end": return out
        else: sys.exit(f"alone: {kind} {x}")


A = some(plen)
wa = alone(A, most)
if len(wa) < 8: print(f"A's answer alone has {len(wa)} tokens: too short to test anything"); sys.exit(2)
B, C = A + some(20), A + wa[:3] + some(20)
asked, want, limit = [A, B, C], [wa, alone(B, 8), alone(C, 8)], [most, 8, 8]
alone(some(50), 1)                                     # (another text in place, in a talk of its own)
live, got, kept, order, bad = {}, [None] * 3, [None] * 3, [], 0
for i in range(4):
    if i < 3: e.send(asked[i], limit[i], None, JOIN | (FROM0 if i == 0 else 0))
    while (i < 3 and kept[i] is None) or (i == 3 and live):
        kind, of, x = e.frame()
        if kind == "error": sys.exit(f"error {x}")
        if kind == "begin": live[of] = (i, []); kept[i] = x[1]; order.append(f"begin {i}")
        elif kind == "token": live[of][1].append(x)
        else:
            k, out = live.pop(of); got[k] = out; order.append(f"end {k}")
print("the order:", ", ".join(order))
for i, name in enumerate("ABC"):
    ok = got[i] == want[i] and (i == 0 or kept[i] == plen); bad += not ok
    print(f"{name}: {len(asked[i])} tokens, {kept[i]} not run" + ("" if i == 0 else f" (has to be {plen})") + ": " +
          ("as alone" if got[i] == want[i] else f"WRONG, alone {want[i]}, here {got[i]}") + ("" if ok or got[i] != want[i] else ", WRONG start"))
e.p.stdin.close(); bad += e.p.wait() != 0
print(f"wrong: {bad}")
if not bad and order.index("end 0") < order.index("begin 2"): print("A's answer was over before C began: nothing tested"); sys.exit(2)
sys.exit(1 if bad else 0)
