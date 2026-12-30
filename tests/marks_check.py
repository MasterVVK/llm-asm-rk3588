#!/usr/bin/env python3
"""marks_check.py TOKENIZER.json | MODEL.asmbin [--every N] [--no-sweep] [--show K]: the places in a chat's text from which
scripts/serve.py lets the engine go on (Talk.marks) against a vocabulary. The engine keeps the tokens of the text up to a
mark and is sent the rest alone (Engine.answer): so the tokens of every text that the mark allows after it have to be the
tokens of the text up to the mark and then those of the rest by itself. A difference is a wrong number of tokens to go on
from, or other tokens after them than the whole text has.

The marks, as scripts/serve.py sets them (read_ahead, mark, Documents.keep) for a chat of Qwen4's template (chat_prompt_q4):
  NO_SPACE  before a question that is being typed (after "<|im_start|>user\\n"), when it begins with no space; what
            follows has to match \\S;
  WORD_END  in a question that is being typed, before every space that follows something else than a space; what follows
            is that space, or "<|im_end|>";
  ANYTHING  after the template's last token ("<think>" or "<think></think>"); anything follows;
  TURN_END  after an answer; "<|im_end|>" follows;
  document  (--docs) after the turns before "<|im_start|>assistant\\n"; a turn follows.
The regular expressions are the server's own (the module is loaded), the template is its chat_prompt_q4.

The texts: tests/tokenizer_check.py's corpus (this repository's paragraphs and sources, random strings, numbers, runs of
spaces, added tokens inside text, decomposed text, marks, Hangul), every Nth of them, the lines of tests/tiny_model.py's
corpus (English, Russian, Chinese, code) and sentences in other scripts and with emoji here; each as a user's question,
cut at 500 characters. For every mark of every text:
  - the prefix against the whole chat as it is sent in the end, and against the chat whose question ends at the mark;
  - the prefix, from its turn's "<|im_start|>" on (a special token: what is before it has its own tokens), with each of
    some forty other things after it that the mark's expression allows (a space and a combining mark, a digit, a line's
    end, "'s", more spaces, an emoji's joiner, "|>", ..).
And once for each kind of mark, with every character of Unicode's first three planes at the mark's two sides (--no-sweep:
not), as the marks' expressions are Python's (\\S, str.isspace) and the tokenizer's are its own (\\s).

TOKENIZER.json: a tokenizer.json of Hugging Face (needs the tokenizers package, 0.2x or 1.0); it stands for the engine, whose tokens
tests/tokenizer_check.py compares with that library's. MODEL.asmbin: the tokenizer of a model file by tests/tiny_model.py's
Tokenizer (slow: --every 20 is the default there; a small model has no special tokens in a text, and says so here).
Prints the marks and the pairs tried and every difference, the shortest first (--show K of them, 40). Exit code 1 if any."""
import importlib.util, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


serve = load(os.path.join(os.path.dirname(HERE), "scripts", "serve.py"), "serve_py")
import tiny_model
import tokenizer_check

OTHER = ["مرحبا بالعالم، كيف حالك اليوم؟ الجو جميل.", "שלום עולם, מה שלומך היום? מזג האוויר יפה.", "नमस्ते दुनिया, आज आप कैसे हैं? मौसम अच्छा है।",
         "สวัสดีชาวโลก วันนี้เป็นอย่างไรบ้าง อากาศดีมาก", "안녕하세요 세계, 오늘 어떻게 지내세요? 날씨가 좋습니다.", "こんにちは世界、今日はお元気ですか? 天気がいいですね。",
         "Καλημέρα κόσμε, τι κάνεις σήμερα; Ο καιρός είναι ωραίος.", "Xin chào thế giới, hôm nay bạn thế nào? Thời tiết đẹp quá.",
         "Xin cha\u0300o the\u0302\u0301 gio\u031b\u0301i, ho\u0302m nay ba\u0323n the\u0302\u0301 na\u0300o?", "I ❤️ this 👍🏽 a lot 👨‍👩‍👧‍👦 and 🇷🇺 too 😀😀 ok?",
         "Цена 1 250,50 руб. за 3 шт. (итого 3 751,50), см. п. 4.2.1 от 30.12.2026 г. №17-ФЗ", "x = a[i] << 2 | b >> 1; // TODO: fix it's 0x1F !",
         "Пиши на русском: what's the 天气 today? 今天 12°C, ветер 5 м/с — ok 👍", "<think> is it? </think> no <|im_end|> yes <|im_start|>user",
         "a  b   c \t d \n e \r\n f  ", "It's John's, isn't it? I'M sure they'LL say we'VE seen it; he'D know.", "１２３ ４５６ ½ ² Ⅻ ٣ ४ ๓ 〇 一二三",
         "e\u0301 a\u0308 o\u0302\u0303 \u0301 x \u0301\u0301 y\u200d z\ufe0f w\u200b v\u00a0u\u3000t\u2028s\u0085r"]
# what may come after a mark, before the rest of a chat; the mark's own expression says which of them it allows
AFTER = ["x", "X", "й", "1", "9 ", "\u0301", "\u0301a", "\u0308 ", "'s", "'S ", "'ll", "s", " ", "  ", "   x", "\n", "\n\n", "\r\n", "\t", " \n", ".", "?", "!", ",",
         "中", "한", "😀", "\u200d", "\u200dx", "\ufe0f", "\u00a0", "\u3000", "\u200b", "|>", ">", "<", "<|", "<|im_end", "<|im_end|>", "<think>", "</think>",
         "_", "-", "/", "\\", "е\u0301"]
TAIL = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
NEXT = "<|im_end|>\n<|im_start|>user\nИ что?<|im_end|>\n<|im_start|>assistant\n<think>"


def main():
    args = sys.argv[1:]
    path = args.pop(0)
    hf = path.endswith(".json")
    every, sweep, show = 1 if hf else 20, hf, 40
    while args:
        a = args.pop(0)
        if a == "--every": every = int(args.pop(0))
        elif a == "--no-sweep": sweep = False
        elif a == "--sweep": sweep = True
        elif a == "--show": show = int(args.pop(0))
        else: sys.exit(__doc__)
    if hf:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(path)
        if not hasattr(tok, "encode"):          # (tokenizers 1.0: the tokenizer is compiled first)
            tok = tok.compile()
        enc = lambda texts: [e.ids for e in tok.encode_batch(texts, add_special_tokens=False)]
        special = len(tok.encode("<|im_end|>", add_special_tokens=False).ids) == 1
    else:
        tok = tiny_model.Tokenizer.from_file(path)
        enc = lambda texts: [tok.encode(t) for t in texts]
        special = len(tok.encode("<|im_end|>")) == 1
    print(f"{path}: \"<|im_end|>\" in a text is {'one token' if special else 'NOT a token of its own: the pieces of any other text'}")

    texts = tokenizer_check.corpus()[::every] + [l for l in tiny_model.CORPUS.split("\n") if l.strip()] + OTHER
    texts = [t[:500] for t in texts if t.strip()]
    jobs, marks, bad, pairs = [], {}, [], {}    # (kind, what, the prefix, the text that goes on from it); marks, pairs by kind

    def flush():
        parts = sorted({j[2] for j in jobs} | {j[3][len(j[2]):] for j in jobs})
        known = dict(zip(parts, enc(parts)))
        for (kind, what, prefix, whole), ids in zip(jobs, enc([j[3] for j in jobs])):
            pairs[kind] = pairs.get(kind, 0) + 1
            want, rest = known[prefix], known[whole[len(prefix):]]
            if ids != want + rest:      # (the engine has the prefix's tokens and is sent the rest alone: answer())
                k = next((n for n in range(len(want)) if n >= len(ids) or ids[n] != want[n]), None)
                bad.append((len(prefix), kind, what, prefix, whole, k, len(want)))
        jobs.clear()

    def job(kind, what, prefix, whole, follows, at):
        if len(whole) > len(prefix) and whole.startswith(prefix) and follows.match(whole, at):  # (as goes_on() asks)
            jobs.append((kind, what, prefix, whole))
            if len(jobs) >= 100000:
                flush()

    for c in texts:
        T = serve.chat_prompt_q4([{"role": "user", "content": c}], "off")
        end = T.rindex("<|im_end|>\n<|im_start|>assistant\n<think>")       # typing()
        start = end - len(c)
        text = T[:end]
        turn = start - len(serve.USER)
        ends = [i for i in range(start + 1, len(text)) if text[i] == " " and not text[i - 1].isspace()]        # read_ahead()
        if text[start:start + 1].strip():
            ends.insert(0, start)
        for p in ends:
            kind, follows = ("NO_SPACE", serve.NO_SPACE) if p == start else ("WORD_END", serve.WORD_END)
            marks[kind] = marks.get(kind, 0) + 1
            job(kind, "the chat whole", text[:p], T, follows, p)
            job(kind, "the question ends there", text[:p], text[:p] + TAIL, follows, p)
            w = text[turn:p]
            for x in AFTER:
                for y in (x, " " + x):
                    job(kind, "another text", w, w + y + " и ещё" + TAIL, follows, len(w))
        last = T[T.rindex("<|im_start|>"):]
        for effort in ("off", "high"):                                      # mark(): after the prompt, after the answer
            P = serve.chat_prompt_q4([{"role": "user", "content": c}], effort)
            marks["ANYTHING"] = marks.get("ANYTHING", 0) + 1
            for a in (c, c.strip(), "\n" + c, " " + c):
                job("ANYTHING", "an answer", P, P + a + NEXT, serve.ANYTHING, len(P))
        for a in (c, c.strip()):
            marks["TURN_END"] = marks.get("TURN_END", 0) + 1
            job("TURN_END", "the next turn", last + a, last + a + NEXT, serve.TURN_END, len(last + a))
        D = T[:T.rindex("<|im_start|>assistant\n")]                         # Documents.keep()
        marks["document"] = marks.get("document", 0) + 1
        d = D[D.rindex("<|im_start|>"):]
        for nxt in (serve.USER + "Что в нём?", serve.USER, "<|im_start|>assistant\n<think>"):
            job("document", "a chat with it", d, d + nxt, serve.ANYTHING, len(d))
    swept = 0
    if sweep:
        U, A = serve.USER, "<|im_start|>assistant\n<think>"
        for cp in range(0x30000):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            ch = chr(cp)
            swept += 1
            job("NO_SPACE", "every character", U, U + ch + "b и" + TAIL, serve.NO_SPACE, len(U))
            for w in (U + "a" + ch, U + ch, U + "a " + ch, U + "1" + ch, U + "." + ch):
                if not ch.isspace():                                        # (a mark is before a space after no space)
                    job("WORD_END", "every character", w, w + " b" + TAIL, serve.WORD_END, len(w))
                    job("WORD_END", "every character", w, w + TAIL, serve.WORD_END, len(w))
            for w in (A, A + "</think>"):
                job("ANYTHING", "every character", w, w + ch + "b" + NEXT, serve.ANYTHING, len(w))
            job("TURN_END", "every character", A + "</think>a" + ch, A + "</think>a" + ch + NEXT, serve.TURN_END, len(A) + 10)
            job("document", "every character", U + "a" + ch + "<|im_end|>\n", U + "a" + ch + "<|im_end|>\n" + U, serve.ANYTHING, len(U) + 13)

    flush()
    print(f"{len(texts)} texts" + (f", and {swept} characters at each kind of mark" if sweep else ""))
    for kind in ("NO_SPACE", "WORD_END", "ANYTHING", "TURN_END", "document"):
        n = sum(1 for b in bad if b[1] == kind)
        print(f"  {kind:9} {marks.get(kind, 0):7} marks of the texts, {pairs.get(kind, 0):8} pairs of a prefix and a text that goes on: {n} differ")
    bad.sort(key=lambda b: (b[0], b[4]))
    for n, kind, what, prefix, whole, k, m in bad[:show]:
        print(f"DIFFERENT ({kind}, {what}): after {prefix[-24:]!r} comes {whole[len(prefix):len(prefix) + 16]!r}: "
              + (f"token {k + 1} of the prefix's {m} is another" if k is not None else "the rest has other tokens after the prefix than alone"))
    if len(bad) > show: print(f"... and {len(bad) - show} more")
    print("marks tried:", sum(marks.values()), "pairs tried:", sum(pairs.values()), "different:", len(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
