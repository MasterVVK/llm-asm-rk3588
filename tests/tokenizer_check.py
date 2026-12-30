"""Compare the engine's tokenizer with the Hugging Face tokenizers library.

  expect TOKENIZER_JSON OUT.json    build the corpus and its expected IDs
                                    (Tokenizer.encode(text, add_special_tokens=False))
  run ENGINE MODEL EXPECTED.json [engine options]
                                    ENGINE -m MODEL --raw --tokenize -p TEXT must
                                    print the expected IDs for every text
  classes                           aarch64/unicode_table.s against the classes
                                    of the Hugging Face pre-tokenizer, every code point
  model ENGINE MODEL [--every N] [--jobs J] [engine options]
                                    without tokenizer.json: the expected IDs are those of
                                    tests/tiny_model.py's Tokenizer, which reads the
                                    tokenizer of MODEL (an .asmbin v6 or v7, a small one of
                                    tiny_model.py or a real one) and is the same pattern
                                    and rules written once more. Every Nth text of the
                                    corpus (default 1: all), J engines at a time. Then the
                                    way back: the texts of the IDs give the text again
                                    (after NFC, where the model has it); and for a v7 file
                                    the prompt of the engine's own chat template

expect and classes need the tokenizers package; run needs only Python, model
numpy as well. The
corpus: paragraphs of this repository's text and sources, random strings over
letters, digits, whitespace, punctuation, combining marks, CJK and emoji, long
numbers, runs of spaces and tabs, added tokens inside text, and text for the
NFC normalizer of Qwen3: decomposed (NFD) paragraphs, random runs of bases and
combining marks, Hangul jamo, singletons and composition exclusions. In raw
mode the LFM2 engine starts with <|startoftext|> (ID 1).
"""
import glob
import json
import unicodedata
import os
import random
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def corpus():
    texts = []
    for pattern in ('**/*.md', 'aarch64/*.s', 'scripts/*.py', 'tests/*.py'):
        for path in sorted(glob.glob(os.path.join(ROOT, pattern), recursive=True)):
            if 'unicode_table' in path:
                continue
            with open(path, encoding='utf-8') as f:
                texts += [p for p in f.read().split('\n\n') if p.strip()]
    rng = random.Random(1)
    alphabet = list(" \t\n\r\x0b\x0c'sStTmMdDrReEvVlLxyz0123456789.,!?()-_/\\\"#@$%^&*+=<>[]{}|~`;:") + [
        'ſ', ' ', '\u0085', ' ', '　', '́', 'é', 'ж', 'Ж', 'ё', '中', '文', '²', '½',
        'Ⅻ', '٣', '😀', '‍', '﻿', 'ﬁ', 'ß', 'İ', 'ı', 'ʼ', '’']
    for _ in range(1500):
        texts.append(''.join(rng.choice(alphabet) for _ in range(rng.randint(1, 60))))
    for _ in range(300):
        texts.append(' '.join(str(rng.randint(0, 10 ** rng.randint(1, 15))) for _ in range(rng.randint(1, 6))))
    for _ in range(200):
        texts.append('x' + ' ' * rng.randint(1, 9) + 'y' + '\t' * rng.randint(0, 3) + 'z' + '\n' * rng.randint(0, 3) + ' ' * rng.randint(0, 3))
    added = ['python', 'Mathias', '<think>', '</think>', '<|im_end|>', '<|im_start|>', '<|endoftext|>',
             '<|startoftext|>', '<tool_call>', '<|fim_pre|>', ' python3', 'pythonic', '<|im_end', '<think']
    plain = list(texts)
    for _ in range(600):
        texts.append(rng.choice(plain)[:rng.randint(0, 60)] + rng.choice(added) + rng.choice(plain)[:rng.randint(0, 60)])
    # NFC: decomposed text, marks in every order, Hangul jamo, singletons, exclusions
    texts += [unicodedata.normalize('NFD', t) for t in plain[:400]]
    marks = [chr(c) for c in range(0x300, 0x370)] + list('\u0483\u0591\u05b0\u05c4\u0610\u064b\u0670\u093c\u094d'
                                                       '\u0951\u09bc\u0e38\u0e48\u0f71\u0f80\u302a\u3099\u1dc0\u20d0\u0345')
    bases = list('aeiouyAEIOUYcnsxzCNSZ \u0438\u0435\u0418\u0415\u03b1\u03c9\u0915\u0b47\u0dd9\u304b\u30cf') + \
        [chr(c) for c in (0x1100, 0x1112, 0x1161, 0x1175, 0x11a8, 0x11c2, 0xac00, 0xac01, 0xd7a3, 0x212b, 0x2126,
                          0x0958, 0x0344, 0x0f73, 0x2adc, 0x1e9b, 0xf900, 0x2f800, 0x0b3e, 0x0dcf, 0x0dca)]
    for _ in range(1500):
        texts.append(''.join(rng.choice(bases) + ''.join(rng.choice(marks) for _ in range(rng.randint(0, 4)))
                             for _ in range(rng.randint(1, 8))))
    texts += ['Ångström Ω K ﬁ é é ẹ́ ệ Việt Nam ᾂ ἄν', 'й й ё ё Ё', '한국어 한국어 \u1112\u1161\u11ab', 'क़ क़ ড় ਲ਼']
    return [t for t in texts if t and '\0' not in t]


def expect(tokenizer_json, out):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_json)
    norm = tok.normalizer
    items = [{'text': t, 'ids': tok.encode(t, add_special_tokens=False).ids} for t in corpus()]
    changed = sum(1 for it in items if norm is not None and norm.normalize_str(it['text']) != it['text'])
    with open(out, 'w') as f:
        json.dump(items, f)
    print(f'{len(items)} texts written to {out}, {changed} of them changed by the normalizer')


def run(engine, model, expected, options):
    with open(expected) as f:
        items = json.load(f)
    bad = 0
    with open(model, 'rb') as f:
        lfm2 = f.read(4) == b'ALF2'
    for item in items:
        p = subprocess.run([engine, '-m', model, '--raw', '--tokenize', '-p', item['text']] + options,
                           capture_output=True, timeout=60)
        line = p.stdout.decode().strip()
        got = [int(v) for v in line.split(',')] if p.returncode == 0 and line else None
        if got and lfm2:
            got = got[1:] if got[0] == 1 else None
        if got != item['ids']:
            bad += 1
            if bad <= 5:
                print('MISMATCH', repr(item['text'][:80]), '\n  engine:', got and got[:20], '\n  hf    :', item['ids'][:20])
    print(f'{len(items) - bad} of {len(items)} texts tokenized as the Hugging Face tokenizer')
    return bad == 0


def model(engine, path, options):
    import unicodedata as ud
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import tiny_model
    every, jobs = 1, os.cpu_count() or 1
    while options[:1] in (['--every'], ['--jobs']):
        every, jobs = (int(options[1]), jobs) if options[0] == '--every' else (every, int(options[1]))
        options = options[2:]
    tok = tiny_model.Tokenizer.from_file(path)
    with open(path, 'rb') as f:
        v7 = f.read(8)[4] == 7
    nfc = not tok.flags & tiny_model.TOKF_NO_NFC
    # four languages and code first, whatever N is; the special tokens as scripts/serve.py writes them; numbers
    texts = ['Почему небо голубое? Ответь одним предложением. Ёжик — это не «ёлка»!',
             "The three things that I like best about the sea are: it's wide, it's old, and it doesn't care.",
             '今天天气怎么样？请用一句话回答。模型读取提示，然后写出答案。１２３ 한국어 日本語のテキスト',
             'def f(x):\n    return [i * 2 for i in range(x)]  # twice\n\n\tif (a[i] != 0x1F) { n++; }\r\n',
             '        ldr     x10, [x9, #CTX_VOCAB_SIZE]\n        b.eq    1f\n',
             '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>',
             '<tool_call>\n<function=f>\n</function>\n</tool_call><|endoftext|><tool_response></tool_response><think',
             # every digit is a piece of its own, and no piece goes on over a space or a line's end to a letter or
             # a digit: tiny_model.py's vocabulary has tokens for what a wrong cut would give ("12", "a1", " 1", "e ")
             '2026-12-30 12:30:07, 3.14159 and 100000 рублей; x86_64, a1 1a, e 1 e\na 00 99'] + corpus()[::every]

    def ids(text, raw=True, more=()):
        p = subprocess.run([engine, '-m', path] + (['--raw'] if raw else []) + ['--tokenize', '-p', text] + list(more) + options,
                           capture_output=True, timeout=600)
        line = p.stdout.decode().strip()
        return [int(v) for v in line.split(',')] if p.returncode == 0 and line else None

    bad = back = 0
    with ThreadPoolExecutor(jobs) as pool:
        got = list(pool.map(ids, texts))
    for n, (text, g) in enumerate(zip(texts, got)):
        want = tok.encode(text)
        if g != want:
            bad += 1
            if bad <= 5:
                print('MISMATCH', repr(text[:80]), '\n  engine  :', g and g[:20], '\n  expected:', want[:20])
        elif tok.decode(g) != (ud.normalize('NFC', text) if nfc else text):
            back += 1
            if back <= 5:
                print('NOT THE TEXT AGAIN', repr(text[:80]), '\n  ', repr(tok.decode(g)[:80]))
        if n < 4:
            print(f'  {text[:40]!r}: {len(text.encode())} bytes, {len(want)} tokens, {"the same" if g == want else "WRONG"} in the engine, '
                  f'and {"the text again" if g and tok.decode(g) == (ud.normalize("NFC", text) if nfc else text) else "ANOTHER TEXT"}')
    print(f'{len(texts) - bad} of {len(texts)} texts tokenized as tests/tiny_model.py does, {back} of them do not give their text back')
    chat = 0
    for text in texts[:4] if v7 else ():
        for think in (False, True):
            g, want = ids(text, False, ['--think'] if think else []), tok.engine_chat(text, think)
            if g != want:
                chat += 1
                print('MISMATCH of the chat prompt', repr(text[:60]), think, '\n  engine  :', g and g[:30], '\n  expected:', want[:30])
    if v7:
        print(f'{chat} of 8 chat prompts differ')
    return not (bad or back or chat)


def classes():
    from tokenizers import pre_tokenizers, Regex
    pattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
    split = pre_tokenizers.Split(Regex(pattern), behavior='isolated')
    with open(os.path.join(ROOT, 'aarch64', 'unicode_table.s')) as f:
        block = f.read().split('\nuc_ranges:\n')[1].split(':')[0]
        table = [int(v, 16) for v in re.findall(r'0x([0-9A-F]{8})', block)]
    mine = bytearray(0x110000)
    for v in table:
        first = v >> 14
        mine[first:first + ((v >> 2) & 0xFFF) + 1] = bytes([v & 3]) * (((v >> 2) & 0xFFF) + 1)
    bad = 0
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        c = chr(cp)
        if c in '\r\n':
            k = 3
        else:
            pieces = tuple(s for s, _ in split.pre_tokenize_str('x' + c + c + 'x'))
            k = {('x' + c + c + 'x',): 1, ('x', c, c, 'x'): 2, ('x', c, c + 'x'): 3, ('x', c + c, 'x'): 0}.get(pieces, -1)
        if k != mine[cp]:
            bad += 1
    print(f'{bad} code points differ from the Hugging Face pre-tokenizer classes')
    return bad == 0


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'expect' and len(sys.argv) == 4:
        expect(sys.argv[2], sys.argv[3])
    elif cmd == 'run' and len(sys.argv) >= 5:
        sys.exit(0 if run(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]) else 1)
    elif cmd == 'model' and len(sys.argv) >= 4:
        sys.exit(0 if model(sys.argv[2], sys.argv[3], sys.argv[4:]) else 1)
    elif cmd == 'classes':
        sys.exit(0 if classes() else 1)
    else:
        print(__doc__)
        sys.exit(2)
