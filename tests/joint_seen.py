#!/usr/bin/env python3
"""joint_seen.py ENGINE_CMD: --keep-script beside others: the words that an answer's prompt holds (aarch64/script.s: scr_seen)
go with the answer when it is moved beside the others (aarch64/joint.s, jn_join: snp_copy into LN_SEEN).

With --keep-script b a word in Latin letters counts b less after Cyrillic text, but not one that the text before holds. The
prompts here are built so that such a word has to be the next token:
  1. without the option, some prompts of Cyrillic tokens alone: the Latin words among the tokens of their answers are the
     model's frequent ones (tests/tiny_model.py --hot; a model without any: rc 2, nothing is tested);
  2. with --keep-script 1000, the same prompts: none of these words may be the first token of an answer (else the option
     is not at work here: rc 2; further on in an answer of a tiny model, whose tokens are of any script, it is not);
  3. with --keep-script 1000, every second one of these words (the others in the next prompt) and then the Cyrillic
     tokens: the answers alone. In at least one of them a word of the prompt has to come after the first token with no
     token with a Latin letter before it (else rc 2): the first token is chosen before the answer is moved beside the
     others (main.s), from the second on the choice rests on the copy, and after a Latin letter no word counts less;
  4. the prompts of 3 once more, beside each other (flags bit 23), three at once: every answer token for token as alone.

ENGINE_CMD is a command line of `asm-llm -m MODEL ..` with a v7 file of tests/tiny_model.py and --talks (without --serve and
--keep-script; under QEMU as well). PROMPTS (8), TOKENS (6), SEED."""
import os, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiny_model
from serve_joint import Engine, FROM0, JOIN

cmd = sys.argv[1:]
tok = tiny_model.Tokenizer.from_file(cmd[cmd.index("-m") + 1])
rnd = random.Random(int(os.environ.get("SEED") or 1))
n, most = int(os.environ.get("PROMPTS") or 8), int(os.environ.get("TOKENS") or 6)
cyr = [i for i in range(256, len(tok.texts)) if i not in tok.chat and re.fullmatch(r" ?[а-яё]+", tok.texts[i].decode("utf-8", "ignore"))
       and tok.texts[i].decode("utf-8", "ignore").encode() == tok.texts[i]]
latin = lambda i: re.fullmatch(rb" [A-Za-z]{3,}", tok.texts[i]) and re.search(rb"[a-z]", tok.texts[i])   # (a word that script.s counts less)
plain = [[rnd.choice(cyr) for _ in range(30)] for _ in range(n)]


def alone(e, ids):
    e.send(ids, most, None, FROM0); out = []
    while True:
        kind, of, x = e.frame()
        if kind == "token": out.append(x)
        elif kind == "end": return out
        else: sys.exit(f"alone: {kind} {x}")


e = Engine(cmd)
outs = [alone(e, p) for p in plain]
words = sorted({t for o in outs for t in o if latin(t)})
e.p.stdin.close(); e.p.wait()
print(f"1. without the option: the Latin words in the answers to {n} Cyrillic prompts: {[tok.texts[t].decode() for t in words]}, "
      f"the first token of {sum(o[:1] != [] and o[0] in words for o in outs)} answers")
if not words: sys.exit(2)
e = Engine(cmd + ["--keep-script", "1000"])
came = [t for p in plain for t in alone(e, p)[:1] if t in words]
print(f"2. with --keep-script 1000, the same prompts: {len(came)} of these words as the first token of an answer")
if came: sys.exit(2)
asked = [words[i % 2::2] + p for i, p in enumerate(plain)]
want = [alone(e, p) for p in asked]
letter = lambda t: re.search(rb"[A-Za-z]", tok.texts[t])
later = lambda i: next((j for j, t in enumerate(want[i]) if letter(t)), 0) > 0 and next(t for t in want[i] if letter(t)) in asked[i][:len(words)]
first = [i for i in range(n) if later(i)]
print(f"3. half of these words before the Cyrillic tokens: a word of the prompt after the first token and no Latin letter before it "
      f"in the answers {first}; alone: {want}")
if not first: sys.exit(2)
live, got, bad, widest = {}, [None] * n, 0, 0
begun = -1
for i in range(n + 1):                                 # each one sent when the one before has begun, three at once at most
    while len(live) == 3 or begun < i - 1 or (i == n and live):
        kind, of, x = e.frame()
        if kind == "error": sys.exit(f"error {x}")
        if kind == "begin": begun += 1; live[of] = (begun, []); widest = max(widest, len(live))
        elif kind == "token": live[of][1].append(x)
        else:
            k, out = live.pop(of); got[k] = out
    if i < n: e.send(asked[i], most, None, FROM0 | JOIN)
for i in range(n):
    ok = got[i] == want[i]; bad += not ok
    print(f"4. beside others {i}: " + ("as alone" if ok else f"WRONG, alone {want[i]}, here {got[i]}"))
e.p.stdin.close(); bad += e.p.wait() != 0
print(f"wrong: {bad}; up to {widest} answers at once")
sys.exit(1 if bad else 0)
