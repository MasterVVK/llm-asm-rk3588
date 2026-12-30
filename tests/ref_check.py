#!/usr/bin/env python3
"""ref_check.py ENGINE MODEL [engine options]: the engine's logits after a prompt against those of scripts/ref_q4.py, the
NumPy reference in float64 that shares no code with the engine (it reads the same .asmbin v7 and nothing else).

For a small model of tests/tiny_model.py (--dim 512 --hd 256; a second or less a prompt for the reference): no test of
this repository says otherwise that the engine's numbers are the model's, as all the others compare the engine with
itself. Above all the sparse attention (aarch64/qsa.s): the header's budget and block size are 32 and 4 there, so a prompt
of 100 tokens has most of its tokens past the budget, each of them with the 8 best blocks before it and no other.

The prompts (random words, the same for a SEED): LENGTHS, by default budget / 2 (every token sees all before it),
budget + 3 block + 1 (the first tokens past it, the last one with an incomplete block of its own) and 3 budget + 2.
For each: ENGINE -m MODEL --raw --tokens IDS -n 1 --dump-logits FILE [options] and the reference; the cosine of the two
has to be COS (0.999) at least and the largest logit the same token's. (aarch64/qsa.s gives 0.99914 to 0.99991 for the
real model; the small one has 0.9999 and more.) A tie at the edge of the budget, which the reference counts and the
engine may break in another way, is said and not counted as wrong.

The model must be without the n-gram table (tiny_model.py without --ple): the reference wants a file of the table's
size, which is made here with zeros and never read. Needs numpy."""
import os, random, struct, subprocess, sys, tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
engine, model, options = sys.argv[1], sys.argv[2], sys.argv[3:]
with open(model, "rb") as f:
    head = f.read(512)
version, vocab = head[4], struct.unpack_from("<I", head, 32)[0]
if version != 7: sys.exit("an .asmbin v7 is needed")
flags7 = struct.unpack_from("<I", head, 236)[0]
t_size = struct.unpack_from("<Q", head, 472)[0]
_, _, budget, block = struct.unpack_from("<4I", head, 484)
chat = struct.unpack_from("<8I", head, 192)
if flags7 & 2: sys.exit("a model without the n-gram table is needed (tests/tiny_model.py without --ple)")
lengths = [int(x) for x in os.environ.get("LENGTHS", "").replace(",", " ").split()] or [budget // 2, budget + 3 * block + 1, 3 * budget + 2]
if max(lengths) > 4096: sys.exit(f"prompts of {lengths} tokens: too long for the reference; a small model, or LENGTHS")
COS = float(os.environ.get("COS") or 0.999)
rnd = random.Random(int(os.environ.get("SEED") or 1))
lo, hi = (1000, 20000) if vocab > 40000 else (256, vocab - 64)
words = [i for i in range(lo, hi) if i not in chat]
bad = 0
with tempfile.TemporaryDirectory() as tmp:
    table, ids_file, e_out, r_out = (os.path.join(tmp, n) for n in ("table", "ids", "engine.bin", "ref.bin"))
    with open(table, "wb") as f:
        f.truncate(t_size)
    for n in lengths:
        ids = ",".join(str(rnd.choice(words)) for _ in range(n))
        with open(ids_file, "w") as f:
            f.write(ids)
        for out in (e_out, r_out):
            if os.path.exists(out): os.remove(out)
        e = subprocess.run([engine, "-m", model, "--raw", "--tokens", ids, "-n", "1", "--dump-logits", e_out] + options, capture_output=True)
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "ref_q4.py"), model, table, ids_file, r_out], capture_output=True, text=True)
        if e.returncode or r.returncode or not os.path.exists(e_out):
            bad += 1
            print(f"{n} tokens: WRONG, the engine's exit code {e.returncode}, the reference's {r.returncode}\n{r.stderr[-400:]}")
            continue
        a, b = np.fromfile(e_out, "<f4").astype(np.float64), np.fromfile(r_out, "<f4").astype(np.float64)
        if len(a) != vocab or len(b) != vocab:
            bad += 1; print(f"{n} tokens: WRONG, {len(a)} and {len(b)} logits for a vocabulary of {vocab}"); continue
        cos = float(a @ b / np.sqrt((a @ a) * (b @ b))) if a.any() and np.isfinite(a).all() else 0.0
        qsa = [line for line in r.stderr.splitlines() if line.startswith("QSA:")]
        ties = any(not line.endswith(" 0 with a tie at its edge") for line in qsa)
        ok = cos >= COS and a.argmax() == b.argmax() or ties
        bad += not ok
        print(f"{n} tokens: cosine {cos:.5f}, the largest logit: token {a.argmax()} ({a.max():.3f}), the reference's {b.argmax()} ({b.max():.3f}), "
              f"largest difference {np.abs(a - b).max():.3f}: {'as it has to be' if ok and not ties else 'NOT COUNTED (a tie)' if ok else 'WRONG'}"
              + "".join("\n    the reference, " + line for line in qsa[-1:]), flush=True)
print("wrong:", bad)
sys.exit(1 if bad else 0)
