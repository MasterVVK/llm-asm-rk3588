#!/usr/bin/env python3
"""tiny_model.py: a small model with random weights for the engine's tests, and its tokenizer.

    python3 tests/tiny_model.py OUT.asmbin [--seed 1] [--dim 256] [--head-dim 128] [--vocab 1024] ...

writes OUT.asmbin (an .asmbin v7 as scripts/export_gguf_q4.py makes it: DeltaNet and attention layers in turn,
experts, hyper-connections, the indexer of the sparse attention, an LM head in Q6_K rows) and OUT.asmbin.mtp
(the MTP block, scripts/export_gguf_q4_mtp.py); with --ple also OUT.asmbin.ple, the n-gram table. The weights
are random numbers of --seed: the same options give the same bytes, with every numpy and on every machine
(they are made of the raw 64-bit numbers of numpy's PCG64, whose sequence is fixed, by sums and products
that are exact: class Random). Nothing else is needed than numpy.

The sizes that the engine takes: --dim a multiple of 256 (with --ple: 2048 only), --head-dim 128 or 256,
--low-rank and --shared multiples of 64 and 32. 256 x 128 with a vocabulary of 1024 is 23 MiB and runs at some
tokens a second under qemu-aarch64; "--dim 2048 --low-rank 64 --ple" is 170 MiB.
A test that compares logits takes a --dim that is a multiple of 512 and --head-dim 256, as tests/run_all.sh
does: the kernels work on 512 values at a time, and with another --dim (256, 768) or --head-dim 128 the sums
depend on how a prompt is cut into passes and on what the process has read before (measured with 256: up to 8.6
between 33 tokens whole and as 32 and 1; with 512, 1024 and 2048: nothing).

The tokenizer is a real one, and it is the same for every seed:
  * the tokens 0 .. 255 are the single bytes;
  * then come merged pieces (BPE): first those of TRAPS, which no text may ever be cut into ("12": every
    digit is a piece of its own; "a1", " 1", "e ", a line's end and a letter): a tokenizer that splits a text
    in another way than the pattern says gives these tokens, and tests/tokenizer_check.py sees them; then
    "user", "assistant", "system" and two line ends, which the chat templates need as single tokens; then
    those learned here from a few lines of English, Russian, Chinese and code (CORPUS), as many as the
    vocabulary has room for;
  * then the special tokens of Qwen4, in its order (<|endoftext|>, <|im_start|>, <|im_end|>, ... <tool_call>,
    </tool_call>, ... <think>, </think>, the audio ones), 33 of them (26 with --v6), from ID vocab - 64 on;
  * the IDs after them have no text (as in Qwen's vocabulary).
The file has what aarch64/tokenizer.s reads: the byte table, the texts' offsets and bytes, the hash table of
the merges (2^19 slots: 8 MiB), the chat tokens at 192 and the tokenizer flags at 224 (--tokenizer-flags: 1 marks
count as letters, 2 no NFC, 4 a piece that is a token is that token; 7 as Qwen4).

The special tokens are tokens by their IDs only (the header's chat tokens, a file of IDS, the engine's own
chat template): the engine looks for special tokens in a TEXT at Qwen's own IDs, 248044 to 248076, which a
small vocabulary does not have. So "<|im_start|>" in a text is cut into pieces as any other text is, here and
in the engine, and scripts/serve.py's chats have no turns for the engine with such a model. The table of the
texts' offsets goes on to ID 248077 (1 MiB), all without a text, so that the engine reads "no text" there
and not what happens to follow.

The class Tokenizer below is that tokenizer written once more, from the pattern and the rules and not from
the engine's code: text -> tokens (encode), tokens -> text (decode), and the prompt of the engine's own chat
template (engine_chat). It reads any model file of the engine (v6, v7), also a real one:

    python3 tests/tiny_model.py MODEL.asmbin --encode "Hello, мир! 你好"      the IDs, with commas
    python3 tests/tiny_model.py MODEL.asmbin --decode 72,101,108              their text
    python3 tests/tiny_model.py MODEL.asmbin --chat "Hello"                   the engine's prompt for -p Hello
    python3 tests/tiny_model.py MODEL.asmbin --question 100                   a chat's first prompt with 100 or more
                                                                              tokens of words: IDS of the tests
tests/tokenizer_check.py compares the engine with it (its command "model").
"""
import argparse
import re
import struct
import sys
import unicodedata

import numpy as np

HEADER = 512
HASH_BITS = 19                                  # of the merges' table (aarch64/constants.s: HT_SHIFT = 64 - 19)
HASH_MULT = 0x9E3779B97F4A7C15
TOKF_MARKS, TOKF_NO_NFC, TOKF_IGNORE_MERGES = 1, 2, 4
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>",
           "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
           "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>",
           "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>",
           "<think>", "</think>",
           "<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>",
           "<|audio_pad|>"]
SPECIAL_V6 = 26                                 # a v6 file (Qwen3.6) ends with </think>
AFTER_SPECIAL = 64                              # the special tokens begin so many IDs before the vocabulary's end
WHOLE = ["user", "assistant", "system", "\n\n"]  # pieces that have to be one token (the chat tokens; "system")
# merges across the borders of the pre-tokenizer's pieces: tokens that a right tokenizer never gives
TRAPS = ["%d%d" % (a, b) for a in range(10) for b in range(10)] + ["a1", "1a", " 1", "e ", "\na"]
QWEN_ADDED = {6: (248044, 248069), 7: (248044, 248076)}    # where the engine looks without a range in the header

# What the merged pieces are learned from. Changing it changes every token after 255.
CORPUS = """\
The engine reads a prompt, runs the layers of the model and writes the tokens of an answer one after the other.
A question that comes again is not read again: the state after its last token is kept and the next one goes on from there.
What is the weather like today? It is warm and the sun is over the river. I'm sure you'll like it, don't you think so?
The three things that I like best about the sea are the light, the sound of the water and the smell of the wind.
You are a helpful assistant of our office. Please answer the user in one sentence, and say what you have not checked.
sun river stone cloud seven music paper window garden silver night summer letter bridge copper orange winter
The user asks about the system, the assistant answers; a tool is called with its arguments and gives a result back.
How many tokens does the model have, and how long does it take to read 1024 of them on 4 cores at 3.5 tokens a second?
Reasoning effort is set to high. Reasoning effort is set to low. Reasoning effort is set to off. Hello! Hello, world.
She said that they would come back in 2026, or in 2027 at the latest, and that nothing had to be changed before then.
Почему небо голубое? Ответь одним предложением. А почему на закате оно красное, и всегда ли так бывает?
Сколько будет семь умножить на восемь? Расскажи о насосе. Как дела? Другое. И ещё? Привет, мир!
станок масло давление клапан насос проверить двигатель почему температура график смена журнал много деталь размер
после пуска нельзя открыть левый правый срок паспорт ремонт сколько Паспорт насоса НК-12. Пункт 1: деталь 7 проверять
раз в 3 дня, давление не выше 4 атм. Модель читает вопрос, пока его печатают, и отвечает, когда он пришёл целиком.
Движок написан на ассемблере: он считает слои модели на ядрах процессора и не держит в памяти ничего лишнего.
Каждый посетитель получает свой ответ, и ни одного чужого слова в нём быть не должно, даже если запросы идут вместе.
今天天气怎么样？今天很暖和，太阳在河的上面。请用一句话回答用户的问题。模型读取提示，然后一个一个地写出答案。
温度是多少？压力不能高于四个大气压。这个引擎是用汇编语言写的，它在处理器的核心上计算模型的每一层。你好，世界！
我们的办公室有一个助手，它回答问题，也调用工具。一二三四五六七八九十，中文没有空格，所以每个字都是一个词。
def main(argv):
    for i in range(len(argv)):
        if argv[i] == "--help": print(__doc__); return 0
    return sum(x * x for x in values) / max(len(values), 1)
import os, sys, struct
class Engine:
    def __init__(self, cmd, name): self.name = name; self.lines = []
        ldr     x10, [x9, #CTX_VOCAB_SIZE]
        add     x10, x10, x0, lsl #2
        cmp     w11, w12
        b.eq    1f
    static int count = 0; if (ptr != NULL && n >= 0) { buf[n++] = '\\0'; }
    {"role": "user", "content": "text"}, {"role": "assistant", "content": null, "tool_calls": []}
<tool_call>\n<function=name>\n<parameter=key>\nvalue\n</parameter>\n</function>\n</tool_call>
#include <stdio.h>\n\nint main(void) {\n\treturn 0;\n}\n\n// TODO: x86_64 and aarch64, 0x1F, 3.14e-2, a[i] += b[j] * c;
"""
SAMPLE = ["Почему небо голубое? Ответь одним предложением.", "The three things that I like best about the sea are", "30.12.2026, 12:30 a1 1a",
          "今天天气怎么样？请用一句话回答。", "def f(x):\n    return x * 2  # twice\n\n\tif (a[i] != 0x1F) { n++; }",
          "é é ё 한국어 😀 ½ 12345 'ſ don't\r\n  \t ", "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"]


def _classes():
    """The pre-tokenizer's sets of characters as classes of Python's re, which does not know \\p{L}: letters,
    marks, numbers by unicodedata, White_Space by Unicode's list (\\s of Python has four characters more)."""
    spans = {"L": [], "M": [], "N": []}
    for cp in range(0x110000):
        k = unicodedata.category(chr(cp))[0]
        if k in spans:
            s = spans[k]
            if s and s[-1][1] == cp - 1:
                s[-1][1] = cp
            else:
                s.append([cp, cp])
    cls = {k: "".join("\\U%08x-\\U%08x" % (a, b) for a, b in v) for k, v in spans.items()}
    cls["S"] = "\\t-\\r \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000"
    return cls


_PATTERNS = {}


def pattern(marks):
    """The pre-tokenizer of Qwen's tokenizer.json, compiled: marks: \\p{M} beside \\p{L} (Qwen3.6 and Qwen4)."""
    if marks not in _PATTERNS:
        c = _classes()
        letters = c["L"] + (c["M"] if marks else "")
        _PATTERNS[marks] = re.compile(
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n%s%s]?[%s]+|[%s]| ?[^%s%s%s]+[\\r\\n]*|[%s]*[\\r\\n]+|[%s]+(?![^%s])|[%s]+"
            % (c["L"], c["N"], letters, c["N"], c["S"], letters, c["N"], c["S"], c["S"], c["S"], c["S"]))
    return _PATTERNS[marks]


def train(corpus, count, marks=True):
    """Byte pair encoding: -> the merges [(left ID, right ID)] in the order of their rank, at most count of them,
    and the bytes of every token. The pair that the corpus has most often is merged next, of several the first
    by its bytes; the pieces of WHOLE count as if they came very often, so that each of them becomes a token."""
    words = {}
    for piece in pattern(marks).findall(corpus):
        b = piece.encode()
        words[b] = words.get(b, 0) + 1
    for i, w in enumerate(TRAPS + WHOLE):
        words[w.encode()] = 1 << (200 - i)
    words = [(list(w), n) for w, n in sorted(words.items())]
    text = [bytes([i]) for i in range(256)]
    merges = []
    while len(merges) < count:
        pairs = {}
        for w, n in words:
            for p in zip(w, w[1:]):
                pairs[p] = pairs.get(p, 0) + n
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], text[p[0]], text[p[1]]))
        new = len(text)
        text.append(text[best[0]] + text[best[1]])
        merges.append(best)
        for w, _ in words:
            i = 0
            while i < len(w) - 1:
                if w[i] == best[0] and w[i + 1] == best[1]:
                    w[i:i + 2] = [new]
                i += 1
    return merges, text


class Tokenizer:
    """The tokenizer of a model file: what the Hugging Face tokenizer of Qwen does with its tokenizer.json.

    texts: the bytes of every token; merges: {(left, right): (rank, merged)}; added: (first, last) ID of the
    special tokens; flags: TOKF_*; chat: the IDs of <|im_start|>, <|im_end|>, <think>, </think>, user, assistant,
    one line end, two line ends."""

    def __init__(self, texts, merges, added, flags, chat, byte_ids=None):
        self.texts, self.merges, self.added, self.flags, self.chat = texts, merges, added, flags, tuple(chat)
        self.byte_ids = byte_ids or list(range(256))
        # the special tokens that a text is searched for: those of the range that the vocabulary has
        self.special = sorted(((texts[i], i) for i in range(added[0], min(added[1] + 1, len(texts))) if texts[i]), key=lambda x: -len(x[0]))
        self.whole = {}
        for i, t in enumerate(texts[:added[0]]):
            if t:
                self.whole.setdefault(t, i)

    @classmethod
    def build(cls, vocab, flags=7, v6=False):
        """The tokenizer of a small model of this vocabulary."""
        n = SPECIAL_V6 if v6 else len(SPECIAL)
        first = vocab - AFTER_SPECIAL
        if first < 256 + 192:
            raise SystemExit("--vocab: %d at least (the bytes, some merged pieces, the special tokens)" % (256 + 192 + AFTER_SPECIAL))
        merges, texts = train(CORPUS, first - 256, bool(flags & TOKF_MARKS))
        ids = {t: i for i, t in enumerate(texts)}
        missing = [w for w in WHOLE if w.encode() not in ids]
        if missing:
            raise SystemExit("--vocab: too small for the tokens %r" % missing)
        texts += [b""] * (first - len(texts)) + [s.encode() for s in SPECIAL[:n]] + [b""] * (vocab - first - n)
        sp = {s: first + i for i, s in enumerate(SPECIAL[:n])}
        chat = [sp["<|im_start|>"], sp["<|im_end|>"], sp["<think>"], sp["</think>"], ids[b"user"], ids[b"assistant"], 10, ids[b"\n\n"]]
        return cls(texts, {m: (r, 256 + r) for r, m in enumerate(merges)}, QWEN_ADDED[6 if v6 else 7], flags, chat)

    @classmethod
    def from_file(cls, path):
        """The tokenizer of an .asmbin v6 or v7."""
        with open(path, "rb") as f:
            h = f.read(HEADER)
            magic, version = struct.unpack_from("<4sI", h)
            if magic != b"ASML" or version not in (6, 7):
                raise SystemExit("%s: not an .asmbin v6 or v7" % path)
            vocab, = struct.unpack_from("<I", h, 32)
            mask, = struct.unpack_from("<I", h, 56)
            off, = struct.unpack_from("<Q", h, 64)
            chat = struct.unpack_from("<8I", h, 192)
            flags, = struct.unpack_from("<I", h, 224)
            f.seek(off)
            o_bytes, o_offs, o_text, o_hash = struct.unpack("<4Q", f.read(32))
            f.seek(off + o_bytes)
            byte_ids = list(struct.unpack("<256I", f.read(1024)))
            f.seek(off + o_offs)
            offs = np.frombuffer(f.read(4 * vocab + 4), "<u4")
            f.seek(off + o_text)
            blob = f.read(int(offs[-1]))
            f.seek(off + o_hash)
            table = np.frombuffer(f.read(16 * (mask + 1)), np.dtype([("key", "<u8"), ("merged", "<u4"), ("rank", "<u4")]))
        texts = [blob[a:b] for a, b in zip(offs[:-1].tolist(), offs[1:].tolist())]
        used = table[table["rank"] != 0xFFFFFFFF]
        merges = {(int(k) >> 32, int(k) & 0xFFFFFFFF): (int(r), int(m)) for k, m, r in zip(used["key"], used["merged"], used["rank"])}
        if version == 6:
            flags = flags & TOKF_MARKS                      # (the engine takes the other two of a v7 file only)
        return cls(texts, merges, QWEN_ADDED[version], flags, chat, byte_ids)

    def blob(self):
        """The tokenizer's part of a model file (scripts/export_weights.py: build_tokenizer_blob)."""
        offs = np.cumsum([0] + [len(t) for t in self.texts])
        if len(self.texts) <= self.added[1]:            # (where the engine looks for special tokens: none)
            offs = np.concatenate([offs, np.full(self.added[1] + 1 - len(self.texts), offs[-1])])
        offs = offs.astype("<u4").tobytes()
        text = b"".join(self.texts)
        table = np.zeros(1 << HASH_BITS, np.dtype([("key", "<u8"), ("merged", "<u4"), ("rank", "<u4")]))
        table["rank"] = 0xFFFFFFFF
        for (a, b), (rank, merged) in sorted(self.merges.items(), key=lambda x: x[1]):
            key = a << 32 | b
            slot = (key * HASH_MULT & (1 << 64) - 1) >> (64 - HASH_BITS)
            while table["rank"][slot] != 0xFFFFFFFF:
                slot = (slot + 1) & ((1 << HASH_BITS) - 1)
            table[slot] = (key, merged, rank)
        pad = lambda n: (n + 63) & ~63
        at_bytes = 64
        at_offs = pad(at_bytes + 1024)
        at_text = pad(at_offs + len(offs))
        at_hash = pad(at_text + len(text))
        out = bytearray(at_hash + table.nbytes)
        struct.pack_into("<4Q", out, 0, at_bytes, at_offs, at_text, at_hash)
        out[at_bytes:at_bytes + 1024] = struct.pack("<256I", *self.byte_ids)
        out[at_offs:at_offs + len(offs)] = offs
        out[at_text:at_text + len(text)] = text
        out[at_hash:] = table.tobytes()
        return bytes(out)

    def piece(self, b):
        """The tokens of one piece of the pre-tokenizer."""
        if self.flags & TOKF_IGNORE_MERGES and len(b) > 1 and b in self.whole:
            return [self.whole[b]]
        ids = [self.byte_ids[x] for x in b]
        while True:
            best = min(((self.merges[p][0], i) for i, p in enumerate(zip(ids, ids[1:])) if p in self.merges), default=None)
            if best is None:
                return ids
            i = best[1]
            ids[i:i + 2] = [self.merges[ids[i], ids[i + 1]][1]]

    def plain(self, text):
        """The tokens of a text in which no special token is looked for."""
        if not self.flags & TOKF_NO_NFC:
            text = unicodedata.normalize("NFC", text)
        out = []
        for m in pattern(bool(self.flags & TOKF_MARKS)).finditer(text):
            out += self.piece(m.group().encode("utf-8", "surrogateescape"))
        return out

    def encode(self, text):
        """Text -> tokens: the special tokens first, the longest one at the leftmost place, the text between
        them piece by piece."""
        out, start, i = [], 0, 0
        while i < len(text):
            hit = next(((t, n) for t, n in self.special if text.startswith(t.decode(), i)), None) if text[i] == "<" else None
            if hit:
                out += self.plain(text[start:i]) + [hit[1]]
                i += len(hit[0].decode())
                start = i
            else:
                i += 1
        return out + self.plain(text[start:])

    def decode(self, ids):
        """Tokens -> text (the bytes of the tokens one after the other)."""
        return b"".join(self.texts[i] for i in ids).decode("utf-8", "replace")

    def engine_chat(self, prompt, think=False):
        """What asm-llm -p PROMPT makes of it for a v7 file (aarch64/tokenizer.s: tok_build_chat_prompt)."""
        im_start, im_end, think_on, think_off, user, assistant, nl, _ = self.chat
        effort = "Reasoning effort is set to %s." % ("high" if think else "off")
        return [im_start] + self.plain("system\n") + self.plain(effort) + [im_end, nl, im_start, user, nl] + self.plain(prompt) + \
            [im_end, nl, im_start, assistant, nl, think_on] + ([] if think else [think_off])

    def question(self, least, seed=1):
        """A chat's first prompt as scripts/serve.py sends it for Qwen4, without thinking: at least `least`
        tokens of words between <|im_start|>user\\n and <|im_end|>\\n<|im_start|>assistant\\n<think></think>."""
        words = sorted(set(re.findall(r"[a-z]{3,}", CORPUS)) - {"user", "assistant", "system"})
        rng = Random(seed)
        text = ""
        while len(self.plain(text)) < least:
            text += (" " if text else "") + words[int(rng.raw.random_raw()) % len(words)]
        im_start, im_end, think_on, think_off, user, assistant, nl, _ = self.chat
        return [im_start, user, nl] + self.plain(text) + [im_end, nl, im_start, assistant, nl, think_on, think_off]


class Random:
    """Random numbers that are the same everywhere: from the raw output of PCG64, not from numpy's
    distributions, which are free to change with its version and with the machine's exp and log."""

    def __init__(self, seed):
        self.raw = np.random.PCG64(seed)

    def bytes(self, *shape):
        n = int(np.prod(shape))
        return self.raw.random_raw(-(-n // 8)).astype("<u8").view(np.uint8)[:n].reshape(shape)

    def normal(self, *shape):
        """about N(0, 1): four bytes added up (no value beyond 3.45)"""
        four = self.bytes(*shape, 4).astype(np.int32).sum(axis=-1)
        return (four - 510) * (1.0 / 147.80223949724598)

    def uniform(self, low, high, *shape):
        two = self.bytes(*shape, 2).astype(np.int32)
        return low + (high - low) * ((two[..., 0] * 256 + two[..., 1]) * (1.0 / 65536))

    def choice(self, items, n):
        """n different ones of items"""
        items = list(items)
        for i in range(n):
            j = i + int(self.raw.random_raw()) % (len(items) - i)
            items[i], items[j] = items[j], items[i]
        return items[:n]


class Writer:
    """A file whose parts begin at multiples of 64 bytes, after a header that is written last."""

    def __init__(self, path, header):
        self.f = open(path, "wb")
        self.f.write(b"\0" * header)

    def put(self, data):
        """-> the offset of data"""
        at = self.f.tell()
        start = (at + 63) & ~63
        self.f.write(b"\0" * (start - at))
        self.f.write(data)
        return start

    def close(self, header, descriptors=()):
        for at, data in descriptors:
            self.f.seek(at)
            self.f.write(data)
        self.f.seek(0)
        self.f.write(header)
        self.f.close()


def generate(a):
    """Writes the model of the options a."""
    rng = Random(a.seed)
    dim, layers, heads, kv_heads, head_dim = a.dim, a.layers, 4, 1, a.head_dim
    q_dim, kv_dim = heads * head_dim, kv_heads * head_dim
    key_heads, value_heads, low_rank, rotary = 2, 4 * head_dim // 128, a.low_rank, head_dim // 4
    experts, used, expert_dim, shared = 4, a.used, 256, a.shared
    streams_dim = 4 * dim                               # the four streams of the hyper-connections

    def q8(rows, cols, sigma=None):
        """random Q8_0 rows of the engine: values about N(0, sigma^2)"""
        sigma = sigma or 1.0 / np.sqrt(cols)
        unit, limit = (12, 31) if a.dense6 else (40, 127)
        codes = np.clip(np.rint(rng.normal(rows, cols) * unit), -limit, limit).astype(np.int8)
        scales = np.full((rows, cols // 32), sigma / unit, np.float16) * rng.uniform(0.7, 1.3, rows, cols // 32).astype(np.float16)
        return np.concatenate([codes.view(np.uint8), scales.astype("<f2").view(np.uint8).reshape(rows, cols // 16)], axis=1).tobytes()

    def f32(*shape, sigma=1.0, mean=0.0):
        return (mean + sigma * rng.normal(*shape)).astype("<f4").tobytes()

    def norm(n):
        return f32(n, sigma=0.1, mean=1.0)

    def attention(out, d, d7):
        d[0] = 1
        d[3] = out.put(norm(head_dim))
        d[4] = out.put(norm(head_dim))
        d[5] = out.put(q8(2 * q_dim + 2 * kv_dim, dim))
        d[8] = out.put(q8(dim, q_dim))
        if not a.v6 and not a.no_indexer:
            d7[12] = out.put(f32(512, dim, sigma=1 / np.sqrt(dim)))
            d7[13] = out.put(f32(128, dim, sigma=1 / np.sqrt(dim)))
            d7[14] = out.put(norm(128))
            d7[15] = out.put(norm(128))

    def deltanet(out, d):
        d[3] = out.put(norm(128))
        d[5] = out.put(q8(2 * 128 * (key_heads + value_heads), dim))
        d[6] = out.put(f32(2 * value_heads, dim, sigma=1 / np.sqrt(dim)))
        d[7] = out.put(f32(4, 128 * (2 * key_heads + value_heads), sigma=0.5))
        d[8] = out.put(q8(dim, q_dim, 1e-30 if "m" in a.zero else None))
        d[9] = out.put(f32(value_heads, sigma=0.5) + rng.uniform(-0.6, -0.02, value_heads).astype("<f4").tobytes())

    def mlp(out, d, d7):
        """the router, the shared expert and, in a v7 file, the two mixers of a layer"""
        d[10] = out.put(f32(experts, dim, sigma=1 / np.sqrt(dim)))
        d[11] = out.put(q8(2 * shared, dim))
        d[12] = out.put(q8(dim, shared, 1e-30 if "s" in a.zero else None))
        d[13] = out.put(f32(dim, sigma=1 / np.sqrt(dim)))
        if a.v6:
            d[1] = out.put(norm(dim))
            d[2] = out.put(norm(dim))
            return
        for k in (0, 3):
            d7[k] = out.put(norm(streams_dim))
            d7[k + 1] = out.put(q8(low_rank + 4, streams_dim))
            d7[k + 2] = out.put(q8(streams_dim, low_rank))

    def expert_table(out):
        gate_up = out.put(b"".join(q8(2 * expert_dim, dim) for _ in range(experts)))
        down = out.put(b"".join(q8(dim, expert_dim, 1e-30 if "e" in a.zero else None) for _ in range(experts)))
        return struct.pack("<QQIIQ", gate_up, down, 0, 0, 0)

    out = Writer(a.out, HEADER)
    if a.tokenizer_of:
        with open(a.tokenizer_of, "rb") as t:
            h = t.read(HEADER)
            vocab, = struct.unpack_from("<I", h, 32)
            start, end = struct.unpack_from("<QQ", h, 64)
            eos1, eos2, hash_mask = struct.unpack_from("<III", h, 48)
            chat = struct.unpack_from("<8I", h, 192)
            tok_flags, = struct.unpack_from("<I", h, 224)
            t.seek(start)
            tok_blob = t.read(end - start)
        candidates = np.arange(12, 20000)
    else:
        vocab, tok_flags, hash_mask = a.vocab, a.tokenizer_flags, (1 << HASH_BITS) - 1
        tok = Tokenizer.build(vocab, tok_flags, a.v6)
        for text in SAMPLE:                             # (in both directions, before anything is written)
            want = text if tok_flags & TOKF_NO_NFC else unicodedata.normalize("NFC", text)
            assert tok.decode(tok.encode(text)) == want, text
        tok_blob, chat, first = tok.blob(), tok.chat, vocab - AFTER_SPECIAL
        eos1, eos2 = chat[1], first                     # <|im_end|>, <|endoftext|>
        # tokens that come often: whole words or signs, so that an answer is a text
        traps = {t.encode() for t in TRAPS}
        candidates = [i for i in range(256, first) if i not in chat and tok.texts[i] not in traps and tok.texts[i]
                      and tok.texts[i].decode("utf-8", "ignore").encode() == tok.texts[i] and tok.texts[i].decode().isprintable()]
    off_tok = out.put(tok_blob)
    off_emb = out.put(q8(vocab, dim, 1.0))
    off_desc = out.put(b"\0" * 128 * layers)
    off_desc7 = out.put(b"\0" * 128 * layers)
    desc, desc7 = [], []
    for layer in range(layers):
        d, d7 = [0] * 16, [0] * 16
        if layer % 2:
            attention(out, d, d7)
        else:
            deltanet(out, d)
        mlp(out, d, d7)
        if a.ple and layer == 1:
            d7[6] = out.put(f32(streams_dim, dim, sigma=1 / np.sqrt(dim)))
            d7[7] = out.put(f32(dim, dim, sigma=1 / np.sqrt(dim)))
            d7[8] = out.put(norm(streams_dim))
            d7[9] = out.put(norm(streams_dim))
            d7[10] = out.put(norm(streams_dim))
            d7[11] = out.put(f32(4, streams_dim, sigma=0.5))
        desc.append(d)
        desc7.append(d7)
    final_norm = out.put(norm(dim)) if a.v6 else 0
    final_mixer = [0, 0, 0] if a.v6 else [out.put(norm(streams_dim)), out.put(q8(low_rank, streams_dim)), out.put(q8(streams_dim, low_rank))]
    off_table = out.put(b"".join([expert_table(out) for _ in range(layers)]))
    hot = rng.choice(candidates, a.hot)
    gain = np.full(vocab, 0.25)                         # of a token's row of the LM head: its logits' spread
    gain[hot] = 1.0
    gain[eos1] = a.end_gain                             # (0: its logit is 0, and some other one is above that)
    if a.v6:                                            # Q8_0 rows
        head = np.frombuffer(q8(vocab, dim), np.uint8).reshape(vocab, -1).copy()
        scales = head[:, dim:].copy().view("<f2") * gain[:, None].astype(np.float16)
        head[:, dim:] = scales.astype("<f2").view(np.uint8).reshape(vocab, -1)
    else:                                               # Q6_K rows: 192 bytes of codes, 16 scales and an f16 for 256 values
        blocks = dim // 256
        head = np.empty((vocab, 210 * blocks), np.uint8)
        head[:, :192 * blocks] = rng.bytes(vocab, 192 * blocks)
        tail = np.empty((vocab, blocks, 18), np.uint8)
        tail[..., :16] = 20 + rng.bytes(vocab, blocks, 16) % 40
        tail[..., 16:] = np.repeat((gain * 2e-3 / np.sqrt(blocks)).astype("<f2")[:, None], blocks, 1).view(np.uint8).reshape(vocab, blocks, 2)
        head[:, 192 * blocks:] = tail.reshape(vocab, -1)
    off_head = out.put(head.tobytes())
    size = out.put(b"")
    flags = 2 | 4 | 64 | 128                            # QK norm, fp16 scales, experts, DeltaNet layers
    h = struct.pack("<4sIIIIIIIIIffIIIIQQQQQQQI4s", b"ASML", 6 if a.v6 else 7, dim, used * expert_dim, layers, heads, kv_heads, head_dim,
                    vocab, 262144, 1e-6, 1e6, eos1, eos2, hash_mask, flags, off_tok, off_emb, off_desc, 128, final_norm, size, off_head, 0, b"\0" * 4)
    h += struct.pack("<IIIIQ", experts, used, expert_dim, 1, off_table)
    h = h.ljust(160, b"\0") + struct.pack("<7I", rotary, shared, key_heads, value_heads, 128, 128, 4)
    h = h.ljust(192, b"\0") + struct.pack("<8I", *chat)
    flags7 = 0 if a.v6 else 1 | (2 if a.ple else 0) | (0 if a.no_indexer else 4) | 8 | (16 if a.dense6 else 0)
    if a.v6:
        h += struct.pack("<I", tok_flags)
    else:
        rows = 16 * 997                                 # of the n-gram table: 16 heads of 997 rows
        h += struct.pack("<IIII", tok_flags, 4, low_rank, flags7) + struct.pack("<QQ", off_desc7, 0) + struct.pack("<3Q", *final_mixer)
        h += struct.pack("<6I", 1, 3, 8, 4, eos2, 128) + struct.pack("<3Q", 3943618441 * 7 + 1, 36765493 * 5 + 2, 4142611367 + 4)
        h += struct.pack("<16I", *[997 * i for i in range(16)]) + struct.pack("<16I", *[997] * 16)
        h += struct.pack("<QQQI", rows, 0, rows * 72, 20) + struct.pack("<4I", 4, 128, a.budget, 4)
        assert len(h) == 500
    out.close(h.ljust(HEADER, b"\0"), [(off_desc, b"".join(struct.pack("<16Q", *d) for d in desc)),
                                       (off_desc7, b"".join(struct.pack("<16Q", *d) for d in desc7))])
    if a.ple:                                           # IQ4_NL rows: an f16 and 16 bytes of codes for 32 values
        table = rng.bytes(rows, 4, 18).copy()
        table[..., :2] = np.full((rows, 4, 1), 0.02, np.float16).view(np.uint8).reshape(rows, 4, 2)
        with open(a.out + ".ple", "wb") as f:
            f.write(table.tobytes())
    if not a.v6:                                        # the MTP block: one more attention layer and its own head input
        out = Writer(a.out + ".mtp", 256)
        d, d7 = [0] * 16, [0] * 16
        attention(out, d, d7)
        mlp(out, d, d7)
        extra = [out.put(q8(dim, 2 * dim)), out.put(norm(dim)), out.put(norm(streams_dim)), out.put(norm(streams_dim)),
                 out.put(q8(low_rank, streams_dim)), out.put(q8(streams_dim, low_rank))]
        table = expert_table(out)
        off_d, off_d7, off_t = out.put(struct.pack("<16Q", *d)), out.put(struct.pack("<16Q", *d7)), out.put(table)
        size = out.put(b"")
        h = struct.pack("<4sI12I", b"AMTP", 1, dim, 4, low_rank, experts, used, expert_dim, heads, kv_heads, head_dim, shared, vocab,
                        0 if a.no_indexer else 4) + struct.pack("<3Q", off_d, off_d7, off_t) + struct.pack("<6Q", *extra) + \
            struct.pack("<QII", size, layers + 1, 0)
        out.close(h.ljust(256, b"\0"))
    print(a.out, "vocab", vocab, "often", sorted(map(int, hot)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="See the text at the top of this file.")
    ap.add_argument("out", metavar="FILE", help="the model to write; with --encode, --decode, --chat, --question: the one to read")
    ap.add_argument("--seed", type=int, default=1, help="of the random weights (default 1)")
    ap.add_argument("--dim", type=int, default=256, help="the model's width, a multiple of 256 (default 256)")
    ap.add_argument("--head-dim", "--hd", type=int, default=128, help="of the attention's four heads: 128 or 256 (default 128)")
    ap.add_argument("--vocab", type=int, default=1024, help="tokens (default 1024, at least 512)")
    ap.add_argument("--layers", type=int, default=4, help="DeltaNet and attention in turn (default 4)")
    ap.add_argument("--low-rank", "--lr", type=int, default=256, help="of the mixers of the hyper-connections (default 256)")
    ap.add_argument("--shared", "--sh", type=int, default=256, help="size of the shared expert (default 256)")
    ap.add_argument("--used", type=int, default=2, help="experts a token, of four (default 2)")
    ap.add_argument("--hot", type=int, default=6, help="tokens that come often in an answer (default 6)")
    ap.add_argument("--end-gain", type=float, default=0.75, metavar="G", help="how often an answer ends: the spread of the logit of <|im_end|>, "
                    "1 as a token that comes often, 0.25 as any other (default 0.75); 0: a greedy answer never ends")
    ap.add_argument("--budget", type=int, default=32, help="tokens the sparse attention looks at (default 32)")
    ap.add_argument("--ple", action="store_true", help="with the n-gram table FILE.ple (--dim 2048 only)")
    ap.add_argument("--v6", action="store_true", help="an .asmbin v6 (Qwen3.6): no hyper-connections, no MTP block")
    ap.add_argument("--dense6", "--d6", action="store_true", help="the dense rows' codes in 6 bits")
    ap.add_argument("--zero", default="", metavar="LETTERS", help="outputs that are nearly 0: m DeltaNet's, s the shared expert's, e the experts'")
    ap.add_argument("--no-indexer", "--noqsa", action="store_true", help="without the indexer of the sparse attention")
    ap.add_argument("--tokenizer-flags", type=int, default=7, metavar="N", help="1: marks are letters, 2: no NFC, 4: whole pieces first (default 7)")
    ap.add_argument("--tokenizer-of", "--tok", metavar="MODEL", help="the tokenizer and the vocabulary of this model file instead")
    ap.add_argument("--encode", metavar="TEXT", help="print the tokens of TEXT by FILE's tokenizer")
    ap.add_argument("--decode", metavar="IDS", help="print the text of these tokens (with commas)")
    ap.add_argument("--chat", metavar="TEXT", help="print the tokens of the engine's chat prompt for TEXT (a v7 file)")
    ap.add_argument("--think", action="store_true", help="with --chat: as asm-llm --think")
    ap.add_argument("--question", type=int, metavar="N", help="print a chat's first prompt with N tokens of words or more")
    a = ap.parse_args()
    if a.encode is not None or a.decode is not None or a.chat is not None or a.question is not None:
        tok = Tokenizer.from_file(a.out)
        if a.decode is not None:
            sys.stdout.write(tok.decode([int(x) for x in a.decode.replace(",", " ").split()]) + "\n")
        else:
            ids = tok.encode(a.encode) if a.encode is not None else tok.engine_chat(a.chat, a.think) if a.chat is not None else \
                tok.question(a.question, a.seed)
            print(",".join(map(str, ids)))
        return
    if a.dim % 256 or a.dim < 256 or a.head_dim not in (128, 256) or a.low_rank % 64 or not 64 <= a.low_rank <= 256 or a.shared % 32:
        ap.error("--dim: a multiple of 256; --head-dim: 128 or 256; --low-rank: 64, 128, 192 or 256; --shared: a multiple of 32")
    if a.ple and a.dim != 2048:
        ap.error("--ple: the n-gram table has 16 rows of 128 values a token: --dim 2048")
    generate(a)


if __name__ == "__main__":
    main()
