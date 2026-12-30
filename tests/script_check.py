#!/usr/bin/env python3
"""script_check.py ENGINE MODEL [engine options]: --keep-script B (aarch64/script.s) against its rules written once
more in Python, on the logits of the NumPy reference (scripts/ref_q4_mtp.py's trunk, with the kernels' rounding).

--keep-script B: in an answer in Cyrillic the logits of words in other letters count B less. What would be wrong
without anyone seeing an error: an English or Chinese word in a Russian answer where the option should have kept it
out (the table of tokens or the state of the text wrong: nothing fails, the text is only worse); or a word that the
text needs kept out (a name from the question, a unit, a term in brackets: the answer then says something else);
or, with drafts, with the codes of --head-pq, or beside other answers, another text than the same request alone
gives, which no one can reproduce.

For a small model of tests/tiny_model.py (--dim 512 --head-dim 256 --layers 2 --hot 0 --end-gain 0: an answer of any
tokens that does not end; without --ple). The prompts are chats whose answer has begun (--raw --tokens: a text that
goes on, goes on with its state), one for each clause of script.s's header: an answer in Cyrillic, one with too few
Cyrillic tokens, code (` and ```), formulas ($ and $$), after an opening bracket or quotation mark, after another mark
or a digit, inside a word in other letters, words that the question holds, a <think> part, a new turn.

1. Rules: ENGINE -m MODEL --raw --tokens PROMPT -n N --keep-script B for B = 1000 (such a token only where nothing
   else is left) and, for five of the prompts (FULL=1: for all, and six prompts in 2), B = 1.5 (where the amount
   counts). At every position of the answer the engine's token has to be
   the largest of the reference's logits minus B for the tokens that the Python rules say count less there. A position
   where the two largest are within TIE (0.05) of each other is not counted. The test says how many positions had
   the rules on, and at how many the largest logit was one that counts less (where the option changed the token).
2. Paths: the same answer, token for token, as in 1 with B = 1000
     - with the MTP block's drafts (--mtp MODEL.mtp --mtp-spec --mtp-draft 3 --mtp-first 0 --mtp-gate 0),
     - with the codes of --head-pq (HEAD=FILE.apq3, tests/tiny_head.py; the short list of sample.s's pick_list), and with both;
     - drawn (--temp 0.9 --top-k 40 --seed 7): the answer of the whole head again with drafts, with the codes, with both.
       The drawn answer has no reference here (the draw's number is the engine's own): the paths are compared with
       each other, and the answer must differ from the one drawn without --keep-script where the rules were on.

Answers beside other answers (joint.s) and the server's --fixed-draw are not in this test: tests/joint_whole.py and
tests/serve_joint.py take --keep-script among the engine's options (see tests/run_all.sh).

Needs numpy."""
import os, struct, subprocess, sys, tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tests")]
import ref_q4_mtp as R
import tiny_model

engine, model, options = sys.argv[1], sys.argv[2], sys.argv[3:]
N, TIE = int(os.environ.get("N") or 16), 0.05
HEAD, VERBOSE, FULL = os.environ.get("HEAD"), bool(os.environ.get("VERBOSE")), bool(os.environ.get("FULL"))
AMOUNT = ("an answer in Cyrillic", "after an opening bracket", "after a capital", "a word of the question in capitals", "after a colon and a space")
SPEC_BMAX = 5                                   # constants.s
WS, NONE, OPEN, L, SMALL, C, O = range(7)       # what a character is (script.s: scr_ranges)
RANGES = [(0x21, WS), (0x22, NONE), (0x23, OPEN), (0x27, NONE), (0x29, OPEN), (0x3c, NONE), (0x3d, OPEN), (0x41, NONE), (0x5b, L),
          (0x5c, OPEN), (0x61, NONE), (0x7b, SMALL), (0x7c, OPEN), (0xa0, NONE), (0xa1, WS), (0xab, NONE), (0xac, OPEN), (0xc0, NONE),
          (0xd7, L), (0xd8, NONE), (0xdf, L), (0xf7, SMALL), (0xf8, NONE), (0x2b0, SMALL), (0x370, NONE), (0x3ac, L), (0x400, SMALL),
          (0x530, C), (0x1e00, O), (0x2000, SMALL), (0x200c, WS), (0x2018, NONE), (0x2019, OPEN), (0x201c, NONE), (0x201d, OPEN),
          (0x201e, NONE), (0x201f, OPEN), (0x202f, NONE), (0x2030, WS), (0x2e80, NONE), (0xd800, O), (0xf900, NONE), (0xfb00, O),
          (0xfb07, NONE), (0xfe00, O), (0xfe30, NONE), (0xfeff, O), (0xff01, NONE), (0xfff0, O), (0x10000, NONE), (0x1d000, O),
          (0x20000, NONE), (0x40000, O), (1 << 32, NONE)]


def chars(b):
    """a token's characters as (code, kind): bytes that go on a character before the token are passed over, one that
    the token cuts off counts by the bytes it has (the missing ones as zeros)"""
    out, i = [], 0
    while i < len(b):
        c = b[i]; i += 1
        if 0x80 <= c < 0xc0:
            continue
        if c >= 0x80:
            more, c = (1, c & 0x1f) if c < 0xe0 else (2, c & 0x0f) if c < 0xf0 else (3, c & 0x07)
            for _ in range(more):
                if i < len(b) and 0x80 <= b[i] < 0xc0:
                    c = c << 6 | b[i] & 0x3f; i += 1
                else:
                    c <<= 6
        out.append((c, next(kind for limit, kind in RANGES if c < limit)))
    return out


class Token:
    """what script.s keeps of a token (scr_class): cls 0 no letters, 1 Cyrillic, 2 Latin or Greek, 3 other scripts; pen:
    it may count less; end: its last character is a letter; open, glue: it is an opening bracket or quotation mark, any
    mark or digit; go: its first character is a letter; the odd counts of ```, `, $$ and $; a line's end"""

    def __init__(self, b):
        cs = chars(b)
        kinds = [k for _, k in cs]
        letters = [k >= L for k in kinds]
        self.cls = 3 if O in kinds else 1 if C in kinds else 2 if L in kinds or SMALL in kinds else 0
        self.end, self.go = bool(cs) and letters[-1], bool(cs) and letters[0]
        self.open, self.glue = bool(cs) and kinds[-1] == OPEN, bool(cs) and kinds[-1] in (NONE, OPEN)
        first = None if not cs or letters[0] else kinds[0]              # a mark before its letters
        latin = [k in (L, SMALL) for k in kinds]
        word = any(a and b_ for a, b_ in zip(latin, latin[1:]))        # two Latin letters in a row
        digit = any(k < L and 0x30 <= c <= 0x39 for c, k in cs)
        if self.cls == 3:
            self.pen = first != OPEN
        else:
            self.pen = self.cls == 2 and word and SMALL in kinds and not digit and first in (None, WS)
        self.fence = self.tick = self.dd = self.d = False
        ticks = dollars = 0
        for (c, k) in cs:
            if k >= L:
                ticks = dollars = 0
            elif c == 0x60:
                dollars = 0
                self.tick = not self.tick
                ticks += 1
                if ticks == 3:
                    ticks, self.tick, self.fence = 0, not self.tick, not self.fence
            elif c == 0x24:
                ticks = 0
                self.d = not self.d
                dollars ^= 1
                if not dollars:
                    self.dd = not self.dd
            else:
                ticks = dollars = 0
        self.nl = any(c == 0x0a for c, _ in cs)
        # its words in other letters than Cyrillic, small ASCII letters for capital ones; the first one is its key
        self.words, self.runs, word = [], [], None
        for c, k in cs:
            if k in (L, SMALL, O):
                word = (word or ()) + (c + 32 if 0x41 <= c <= 0x5a else c,)
            else:
                if word is not None: self.runs.append((word, True))
                word = None
        if word is not None: self.runs.append((word, False))            # (False: it may go on in the next token)
        self.key = self.runs[0][0] if self.runs else ()
        self.cs = cs


class Rules:
    """the state of a text (scr_start, scr_on, scr_pen): feed() its tokens in turn, less() the tokens that count less
    for the next one"""

    def __init__(self, tok):
        self.t = [Token(b) for b in tok.texts]
        for i in range(tok.added[0], min(tok.added[1] + 1, len(self.t))):      # <|im_end|> and the like: nothing
            self.t[i] = Token(b"")
        self.im_start, _, self.think_on, self.think_off = tok.chat[:4]
        self.pen = np.array([t.pen for t in self.t])
        self.seen, self.role = set(), False
        self.turn()

    def turn(self):
        self.hist, self.inside, self.think, self.prev, self.word = [], set(), False, Token(b""), None

    def feed(self, i):
        if self.role:                                   # the role after <|im_start|> is no word
            self.role = False
            return
        if i == self.im_start:
            self.turn()
            self.role = True
            return
        t = self.t[i]
        if not self.think and t.cls >= 2:               # its words never count less from now on
            word = self.word
            for k, (c, kind) in enumerate(t.cs):
                if kind in (L, SMALL, O):
                    word = (word or ()) + (c + 32 if 0x41 <= c <= 0x5a else c,)
                    if len(word) >= 3: self.seen.add(word)
                elif word is not None:
                    self.seen.add(word)
                    word = None
            if word is not None: self.seen.add(word)
            self.seen.add(t.key)
            self.word = word
        else:
            self.word = None
        if i == self.think_on: self.think = True
        if i == self.think_off:
            self.turn()
        if t.fence:
            self.inside ^= {"fence"}
            self.inside -= {"tick"}
        for name in ("tick", "dd", "d"):
            if getattr(t, name): self.inside ^= {name}
        if t.nl:
            self.inside -= {"tick", "d"}
        if t.cls:
            self.hist = (self.hist + [t.cls])[-4:]
        self.prev = t

    def on(self):
        if self.inside or self.think or self.prev.end and self.prev.cls >= 2:
            return False
        return self.hist.count(1) >= 3

    def less(self):
        """-> a mask of the vocabulary"""
        if not self.on():
            return np.zeros(len(self.t), bool)
        out = self.pen.copy()
        for i in np.flatnonzero(out):
            t = self.t[i]
            if t.go and (self.prev.open or t.cls != 3 and self.prev.glue) or t.key in self.seen:
                out[i] = False
        return out


def run(ids, more, n=None):
    e = subprocess.run([engine, "-m", model, "--raw", "--print-tokens", "--tokens", ",".join(map(str, ids)), "-n", str(n or N)] + more + options,
                       capture_output=True)
    err = e.stderr.decode(errors="replace")
    line = next((l for l in err.splitlines() if l.startswith("GEN_TOKENS:")), None)
    if e.returncode or line is None:
        sys.exit(f"the engine's exit code {e.returncode} with {more}\n{err[-400:]}")
    return [int(t) for t in line[11:].split(",") if t]


with open(model, "rb") as f:
    head = f.read(512)
flags7, t_size = struct.unpack_from("<I", head, 236)[0], struct.unpack_from("<Q", head, 472)[0]
if head[4] != 7 or flags7 & 2: sys.exit("an .asmbin v7 without the n-gram table is needed")
tok = tiny_model.Tokenizer.from_file(model)
im_start, im_end, think_on, think_off, user, assistant, nl, _ = tok.chat
R.rq.ACTQ = True
Q, A = "Почему небо голубое? Ответь одним предложением.", "Небо голубое потому что свет"
CASES = [("an answer in Cyrillic", Q, A), ("an answer that begins", Q, ""), ("two Cyrillic tokens", Q, "Не"),
         ("after English words", Q, A + " the sky is over the river and"), ("inside `", Q, A + " `"), ("after `code`", Q, A + " `a` и цвет неба это"),
         ("inside ```", Q, A + "\n```\n"), ("after ``` ```", Q, A + "\n```\nx\n```\nи цвет неба это"), ("` to the line's end", Q, A + " `a\nи цвет неба это"),
         ("inside $", Q, A + " $"), ("after $x$", Q, A + " $2$ и цвет неба это"), ("inside $$", Q, A + " $$"), ("after an opening bracket", Q, A + " ("),
         ("after an opening quotation mark", Q, A + " «"), ("after a full stop", Q, A + " и."), ("after a digit", Q, A + " 8080"),
         ("after a slash", Q, A + " и/"), ("after a colon and a space", Q, A + ": "), ("inside a Latin word", Q, A + " sk"),
         ("after a Chinese word", Q, A + " 天气"), ("after a capital", Q, A + " S"),
         ("words of the question", "Что такое the sea и river? Sky и 天气.", A), ("a word of the question in capitals", "THREE THINGS и The Sea", A),
         ("a <think> part", Q, None), ("after </think>", Q, "<T>Небо голубое потому что свет the sea</T>"),
         ("after </think> and three words", Q, "<T>the sea and the river</T>" + A),
         ("a second turn", Q, A + " the sea<|im_end|>\n<|im_start|>user\nА ещё?<|im_end|>\n<|im_start|>assistant\n<think></think>Потому что свет и цвет")]

bad = total = active = changed = skipped = 0
with tempfile.TemporaryDirectory() as tmp:
    table = os.path.join(tmp, "table")
    with open(table, "wb") as f:
        f.truncate(t_size)
    m = R.ref.Model(model, table)
    rules0 = Rules(tok)
    kinds = [sum(t.cls == c for t in rules0.t) for c in range(4)]
    print(f"the vocabulary: {kinds[1]} tokens with Cyrillic letters, {kinds[2]} Latin or Greek, {kinds[3]} of other scripts, {kinds[0]} without letters; "
          f"{int(rules0.pen.sum())} may count less", flush=True)
    prompts = []
    for name, q, a in CASES:
        ids = [im_start, user, nl] + tok.plain(q) + [im_end, nl, im_start, assistant, nl, think_on]
        if a is None:
            ids += tok.plain("\n" + A)
        elif a.startswith("<T>"):
            inner, rest = a[3:].split("</T>")
            ids += tok.plain("\n" + inner) + [think_off] + tok.plain(rest)
        else:
            ids += [think_off] + tok.encode(a)
        prompts.append((name, ids))
    answers = {}
    for name, ids in prompts:
        for B in (1000.0, 1.5) if FULL or name in AMOUNT else (1000.0,):
            got = run(ids, ["--keep-script", "%g" % B])
            if B == 1000.0: answers[name] = got
            logits = R.trunk(m, ids + got[:-1])[2]
            rules = Rules(tok)
            for i in ids: rules.feed(i)
            wrong, line = [], []
            for k, g in enumerate(got):
                less = rules.less()
                l0 = logits[len(ids) - 1 + k]
                l = l0 - B * less
                order = np.argsort(-l)[:2]
                total += 1
                active += bool(less.any())
                if l[order[0]] - l[order[1]] < TIE:
                    skipped += 1
                elif g != order[0]:
                    wrong.append(f"token {k + 1}: {g} {tok.texts[g]!r} ({l0[g]:.3f}{', counts less' if less[g] else ''}), the rules give {order[0]} "
                                 f"{tok.texts[order[0]]!r} ({l0[order[0]]:.3f}{', counts less' if less[order[0]] else ''}); the rules are {'on' if less.any() else 'off'}")
                changed += bool(less[int(l0.argmax())])
                line.append(("+" if less.any() else "-") + ("!" if less[int(l0.argmax())] else ""))
                rules.feed(g)
            bad += len(wrong)
            if wrong or VERBOSE:
                print(f"{name}, --keep-script {B:g}: {'WRONG' if wrong else 'as it has to be'} {' '.join(line)}  {tok.decode(got)!r}" + "".join("\n    " + w for w in wrong[:4]), flush=True)
    print(f"rules: {len(prompts)} prompts, {total} positions, at {active} of them the rules are on, at {changed} the largest logit counts less; "
          f"{skipped} not counted (the two largest within {TIE}); wrong: {bad}", flush=True)

    # 2. the paths that choose a token
    drafts = ["--mtp", model + ".mtp", "--mtp-spec", "--mtp-draft", "3", "--mtp-first", "0", "--mtp-gate", "0"]
    paths = [("drafts", drafts)] + ([("--head-pq", ["--head-pq", HEAD]), ("--head-pq and drafts", ["--head-pq", HEAD] + drafts)] if HEAD else [])
    drawn = ["--temp", "0.9", "--top-k", "40", "--seed", "7"]
    some = [p for p in prompts if p[0] in ("an answer in Cyrillic", "after an opening bracket", "words of the question") + (("after `code`", "a second turn", "after a full stop") if FULL else ())]
    pbad = same = 0
    for name, ids in some:
        keep = ["--keep-script", "1000"]
        whole = run(ids, keep + drawn)
        same += whole == run(ids, drawn)
        for what, more in paths:
            for kind, base, first in (("greedy", keep, answers[name]), ("drawn", keep + drawn, whole)):
                got = run(ids, base + more)
                if got != first:
                    pbad += 1
                    k = next((i for i in range(min(len(got), len(first))) if got[i] != first[i]), min(len(got), len(first)))
                    print(f"{name}, {kind}, {what}: WRONG, token {k + 1} is {got[k:k + 1]}, the whole head's without drafts {first[k:k + 1]}", flush=True)
    print(f"paths: {len(some)} prompts, greedy and drawn, each with {', '.join(w for w, _ in paths)}: wrong: {pbad}; "
          f"{len(some) - same} of the {len(some)} drawn answers are others than without --keep-script", flush=True)
    if same == len(some):
        pbad += 1; print("WRONG: no drawn answer differs from the one without --keep-script: the paths were not compared where it counts")
print("wrong:", bad + pbad)
sys.exit(1 if bad + pbad else 0)
