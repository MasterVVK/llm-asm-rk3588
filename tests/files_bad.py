#!/usr/bin/env python3
"""files_bad.py ENGINE_CMD: files of a talk's state (aarch64/tkfile.s; the server's --docs) that must not be used: each is
refused with its line on stderr, the text is read as usual, and the answer and the logits after the prompt are those of
an engine that never saw a file. What tests/serve_files.py leaves out of this:

  - a file cut short at several places: in its header, in the pieces' checksums, in the tokens, in the rows; and the
    same cuts with a header that says the shorter size (its own checksum right): a file that lies about itself;
  - checksums: a byte of a piece in the middle of the rows, each checksum of the header;
  - a real file of another model (OTHER_MODEL: one with the same vocabulary) and of another --kv, not an edited header;
    and of a copy of the model with 64 other bytes, which the test makes, at a place that tf_look does not read;
  - a file whose text is longer than -c; a FIFO; no pieces at all with a right checksum for none;
  - TF_MFROM, the one field of the header that nothing compares: any number in it changes no answer;
  - a file replaced while the engine has its text in memory, by a cut one and by one of another text;
  - which line the engine writes for each: " cannot be opened", " is damaged", " was made with another model",
    " has another text".
What a user would see if this were wrong: an answer about another document, or about a damaged one, with no error; or
an engine that ends, or waits for ever, because of a file that somebody else wrote.

ENGINE_CMD: `asm-llm -m MODEL ... -c N` with a v7 file, without --serve, --talks and --dump-logits (one talk: the text
before is driven out by another request). IDS: a file with the tokens of a chat's first prompt (tests/tiny_model.py
--question); DOC (70): the document's tokens, 64 or more (main.s: SRV_SNAP_MIN); KEEP: a folder for the files."""
import hashlib, os, struct, subprocess, sys, tempfile, zlib

IDS, PART, FILE, SAVE, FROM0 = 1 << 16, 1 << 18, 1 << 20, 1 << 21, 1 << 14
SUMS, TOKS = 4096, 20480                                            # of the file (tkfile.s)
D = os.environ.get("KEEP") or tempfile.mkdtemp(prefix="files_bad.")
os.makedirs(D, exist_ok=True)
bad = 0


def check(what, ok, more=""):
    global bad
    bad += not ok
    print(("ok    " if ok else "WRONG ") + what, "" if ok else more, flush=True)


class Engine:
    def __init__(self, cmd, name):
        self.lg, self.name, self.errs = os.path.join(D, name + ".logits"), name, os.path.join(D, name + ".err")
        self.err = open(self.errs, "w")
        self.p = subprocess.Popen(cmd + ["--serve", "--dump-logits", self.lg], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err)
        self.u32(8)
        self.seen = 0

    def u32(self, n):
        b = self.p.stdout.read(4 * n)
        if len(b) != 4 * n: sys.exit(f"{self.name}: the engine closed its output; {open(self.errs, errors='replace').read()[-300:]}")
        return struct.unpack(f"<{n}I", b)

    def ask(self, ids, n=2, flags=0, path=None):
        if os.path.exists(self.lg): os.remove(self.lg)
        body = struct.pack(f"<{len(ids)}I", *ids)
        if path:
            b = os.fsencode(path) + b"\0"
            body = struct.pack("<I", len(b)) + b + body
            flags |= FILE
        self.p.stdin.write(b"REQ1" + struct.pack("<III", len(body), n, flags | IDS) + body); self.p.stdin.flush()
        out = []
        while True:
            t, k = self.u32(2)
            if t == 0xFFFFFFFE: return ("error", k, self.u32(2)[0])
            if t == 0xFFFFFFFF: end = self.u32(12); break
            self.p.stdout.read(k); out.append(t)
        lg = hashlib.md5(open(self.lg, "rb").read()).hexdigest() if os.path.exists(self.lg) else ""
        return {"tokens": out, "logits": lg, "stop": k, "n": end[0], "file": end[6] >> 1 & 3, "kept": end[7]}

    def said(self):
        """the lines about files that the engine has written since the last call"""
        self.err.flush()
        with open(self.errs, errors="replace") as f:
            f.seek(self.seen); new = f.read(); self.seen = f.tell()
        return [l for l in new.splitlines() if l.startswith("kept text: ")]

    def end(self):
        self.p.stdin.close()
        return self.p.wait()


def same(a, b):
    return isinstance(a, dict) and isinstance(b, dict) and (a["tokens"], a["logits"]) == (b["tokens"], b["logits"])


def header(b, **new):
    """the file with other numbers in its header and the header's checksum right (hsum=...: a wrong one)"""
    at = {"ident": (8, "<Q"), "n": (16, "<Q"), "size": (24, "<Q"), "pieces": (32, "<Q"), "mfrom": (40, "<Q"), "tsum": (48, "<I"), "ssum": (52, "<I")}
    b = bytearray(b)
    for k, v in new.items():
        if k != "hsum": b[at[k][0]:at[k][0] + struct.calcsize(at[k][1])] = struct.pack(at[k][1], v)
    b[56:60] = struct.pack("<I", new.get("hsum", zlib.crc32(bytes(b[:56]))))
    return bytes(b)


cmd = sys.argv[1:]
ids = [int(x) for x in open(os.environ["IDS"]).read().replace(",", " ").split()]
im_start, first, nl = ids[:3]
im_end = ids[max(i for i, x in enumerate(ids) if x == im_start) - 2]
user, assistant = [ids[i + 1] for i, x in enumerate(ids) if x == im_start][-2:]
r = [x for x in ids if x < min(im_start, 151000) and x not in (first, user, nl, assistant)]
k = int(os.environ.get("DOC") or 70)
turn = lambda role, body: [im_start, role, nl] + body + [im_end, nl]
doc = turn(r[0], r[1:k - 4])
ask1, ask2 = [*turn(user, r[k:k + 6]), im_start, assistant, nl], [*turn(user, r[k + 10:k + 19]), im_start, assistant, nl]
other = turn(user, r[60:64])
ctx = int(cmd[cmd.index("-c") + 1])
good_path, p = os.path.join(D, "good.state"), os.path.join(D, "bad.state")


def written(cmd, name, text, path):
    """an engine reads the text and writes its state"""
    e = Engine(cmd, name)
    e.ask(text, 1, PART)
    open(path, "wb").close()
    out = e.ask(text, 0, SAVE, path)
    check(f"{name}: written, {os.path.getsize(path)} bytes", isinstance(out, dict) and out["stop"] == 5 and e.end() == 0, out)
    return open(path, "rb").read()


good = written(cmd, "writer", doc, good_path)
magic, ident, n, size, pieces, mfrom, tsum, ssum, hsum, _ = struct.unpack("<8s5Q4I", good[:64])
data = (TOKS + 4 * n + 4095) & ~4095
print(f"the file: {n} tokens, {pieces} pieces, {size} bytes, the rows from {data}, TF_MFROM {mfrom}", flush=True)

ref = Engine(cmd, "never")                                          # the engine that never sees a file
plain, plain2 = ref.ask(doc + ask1), ref.ask(doc + ask2)
b = Engine(cmd, "reader")


def refused(what, content, line, prompt=doc + ask1, want=plain, path=p):
    if content is not None:
        if os.path.lexists(path): os.unlink(path)
        open(path, "wb").write(content)
    b.ask(other, 1, FROM0); b.said()
    e = b.ask(prompt, path=path)
    said = b.said()
    check(f"{what}: not used, the answer of an engine without it, '{line.strip()}'",
          same(e, want) and e["file"] == 3 and e["kept"] == 0 and len(said) == 1 and said[0].endswith(line), (e, said))


DAMAGED, OTHER, TEXT, OPEN = " is damaged, the text is read", "or without its drafts, the text is read", " has another text, the prompt is read", " cannot be opened, the text is read"
cuts = [("no bytes", 0), ("in the header", 10), ("one byte before the header's end", 63), ("the header alone", 64), ("in the pieces' checksums", SUMS + 2),
        ("before the tokens", TOKS), ("in the tokens", TOKS + 6), ("at the rows", data), ("in the first piece", data + 100), ("in the middle", size // 2 + 1),
        ("one page before the end", size - 4096)]
for what, at in cuts:
    refused(f"cut short {what} ({at} bytes)", good[:at], DAMAGED)
for what, at in cuts[4:]:
    refused(f"cut short {what}, the header says {at} bytes", header(good[:at], size=at), DAMAGED)
flip = lambda at: good[:at] + bytes([good[at] ^ 0x01]) + good[at + 1:]
refused("a bit of a piece in the middle of the rows", flip((data + size) // 2), DAMAGED)
refused("the header's checksum", header(good, hsum=hsum ^ 1), DAMAGED)
refused("the tokens' checksum, the header's right", header(good, tsum=tsum ^ 1), DAMAGED)
refused("the pieces' checksums' checksum, the header's right", header(good, ssum=ssum ^ 1), DAMAGED)
refused("no pieces, with the checksum of none", header(good, pieces=0, ssum=zlib.crc32(b"")), DAMAGED)
refused("one piece more, its checksum 0", header(good, pieces=pieces + 1, ssum=zlib.crc32(good[SUMS:SUMS + 4 * pieces + 4])), DAMAGED)
for what, at in (("first", 0), ("middle", n // 2), ("last", n - 1)):
    x = bytearray(good); x[TOKS + 4 * at:TOKS + 4 * at + 4] = struct.pack("<I", doc[at] ^ 1)
    refused(f"another {what} token, the checksums right", header(bytes(x), tsum=zlib.crc32(bytes(x[TOKS:TOKS + 4 * n]))), TEXT)
refused("a text of no fewer tokens than the prompt", good, TEXT, prompt=doc, want=ref.ask(doc))
refused("one token fewer in the header", header(good, n=n - 1), DAMAGED)
refused("2^62 tokens in the header", header(good, n=1 << 62), TEXT)
refused("another model's number in the header", header(good, ident=ident ^ 1), OTHER)

for what, at in (("0", 0), ("1", 1), ("2^63", 1 << 63), ("all bits", (1 << 64) - 1)):   # the field that nothing compares
    open(p, "wb").write(header(good, mfrom=at))
    b.ask(other, 1, FROM0); b.said()
    e = b.ask(doc + ask1, path=p)
    check(f"TF_MFROM {what}: used, the same answer", same(e, plain) and e["file"] == 1 and e["kept"] == n, (e, b.said()))

os.unlink(p); os.mkfifo(p)
refused("a FIFO", None, DAMAGED)
os.unlink(p); os.symlink(good_path, p)
refused("a link to the good file", None, OPEN)
os.unlink(p)
refused("a folder", None, DAMAGED, path=D)

# files of other engines: another --kv, another model, a longer context
kv = cmd.index("--kv") + 1 if "--kv" in cmd else 0
alt = cmd[:kv] + ["f32" if cmd[kv] == "f16" else "f16"] + cmd[kv + 1:] if kv else cmd + ["--kv", "f16"]
refused("a file of another --kv", written(alt, "writer_kv", doc, os.path.join(D, "kv.state")), OTHER)
if os.environ.get("OTHER_MODEL"):
    m = cmd.index("-m") + 1
    alt = [os.environ["OTHER_MODEL"] + x[len(cmd[m]):] if x.startswith(cmd[m]) else x for x in cmd]
    refused("a file of another model", written(alt, "writer_model", doc, os.path.join(D, "model.state")), OTHER)
# a model changed in a few bytes: 64 codes of the embedding of one of the document's tokens, at a place that the
# engine's look at its file (tkfile.s, tf_look: the size, the first 4096 bytes, 64 bytes at each of 256 places) passes over
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import ref_q35
m = cmd.index("-m") + 1
raw = bytearray(open(cmd[m], "rb").read())
h = struct.unpack_from(ref_q35.HEADER, raw, 0)
dim, off_emb, step = h[2], h[17], (len(raw) // 256) & ~63
row = off_emb + doc[5] * (dim + dim // 16)
at = next(a for a in range(row, row + dim - 64) if a >= 4096 and all(not (i * step < a + 64 and a < i * step + 64) for i in range(256)))
for i in range(at, at + 64): raw[i] ^= 0x7f
edited = os.path.join(D, "edited.asmbin")
open(edited, "wb").write(raw)
alt = cmd[:m] + [edited] + cmd[m + 1:]
state = written(alt, "writer_edited", doc, os.path.join(D, "edited.state"))
x = Engine(alt, "edited"); own = x.ask(doc + ask1); x.end()
check("the model with 64 other bytes answers another way (else the next line says nothing)", not same(own, plain), (own, plain))
print(f"its file's TF_IDENT {state[8:16].hex()}, the model's own {good[8:16].hex()}", flush=True)
open(p, "wb").write(state)
b.ask(other, 1, FROM0); b.said()
e = b.ask(doc + ask1, path=p)
# a known limit, printed and not counted: the engine looks at 20,480 bytes of a model's file (tf_look), since reading all
# of some 20 GB at every start costs seconds. A model exported again differs in nearly every byte and is refused; after
# bytes of a model's file are changed in place the --docs files have to be deleted.
print("%s a file of the model with 64 other bytes (at %d, of %d): %s" % (
    "known" if e["file"] == 1 else "ok   ", at, len(raw), "not used" if e["file"] == 3 and same(e, plain) else
    "USED, the answer is " + ("the other model's" if same(e, own) else "the model's own" if same(e, plain) else "neither's") +
    " (tf_look does not read these bytes)"), flush=True)
b.said()
long = turn(r[0], (r * (ctx // len(r) + 2))[:ctx + 20])
at = cmd.index("-c") + 1
big = written(cmd[:at] + [str(4 * ctx)] + cmd[at + 1:], "writer_ctx", long, os.path.join(D, "long.state"))
refused(f"a file of {len(long)} tokens for a prompt of {len(doc + ask1)} with -c {ctx}", big, TEXT)
open(p, "wb").write(big)
want = ref.ask(long + ask1)
b.ask(other, 1, FROM0); b.said()
e = b.ask(long + ask1, path=p)
check(f"the same file for its own text, {len(long + ask1)} tokens with -c {ctx}: as without it ({want if isinstance(want, tuple) else 'an answer'})",
      e == want if isinstance(want, tuple) else same(e, want) and e["kept"] == 0, (e, want, b.said()))

# a file replaced while the engine has its text
open(p, "wb").write(good)
b.ask(other, 1, FROM0); b.said()
e = b.ask(doc + ask1, path=p)
check("the good file: used", same(e, plain) and e["file"] == 1 and e["kept"] == n and len(b.said()) == 1, e)
open(p, "wb").write(good[:size // 2])
e = b.ask(doc + ask2, path=p)
check("cut short while the engine has the text: memory has it, the answer is right", same(e, plain2) and e["file"] in (2, 3) and e["kept"] == n, (e, b.said()))
refused("the cut one once the text is out of memory", None, DAMAGED)
open(p, "wb").write(good)
b.ask(other, 1, FROM0); b.ask(doc + ask1, path=p); b.said()
x = bytearray(good); x[TOKS + 8:TOKS + 12] = struct.pack("<I", doc[2] ^ 1)
with open(p, "r+b") as f:                                            # in place: the same file, other bytes
    f.write(header(bytes(x), tsum=zlib.crc32(bytes(x[TOKS:TOKS + 4 * n]))))
e = b.ask(doc + ask2, path=p)
check("another text written into it while the engine has the first: the answer is right", same(e, plain2) and e["kept"] == n, (e, b.said()))
refused("that one once the text is out of memory", None, TEXT)
open(p, "wb").write(good)
b.ask(other, 1, FROM0); b.said()
e = b.ask(doc + ask1, path=p)
check("and the good file is used after all that", same(e, plain) and e["file"] == 1 and e["kept"] == n, (e, b.said()))
check("the engines end", (b.end(), ref.end()) == (0, 0))
print("wrong:", bad)
sys.exit(bad > 0)
