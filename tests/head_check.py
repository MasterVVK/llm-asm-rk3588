#!/usr/bin/env python3
"""head_check.py ENGINE MODEL FILE [engine options]: the tokens by the rows' codes (--head-pq FILE, aarch64/heads.s) are
those of the whole head.

For a small model of tests/tiny_model.py with the FILE that tests/tiny_head.py makes for it. RUNS (6) prompts of 20 to 60
random tokens (SEED), answers of up to N (24) tokens, greedy: ENGINE -m MODEL --raw --tokens IDS -n N [options] is run
  1. as it is (the whole head),
  2. with --head-pq FILE,
  3. with --head-pq FILE --mtp MODEL.mtp --mtp-spec --mtp-draft 3 (the drafts' rows by their codes as well),
and the three texts have to be the same. heads.s gives the whole head's token whenever its row passes the thresholds; the
small FILE's thresholds let nearly every row pass (tiny_head.py says how many), so that a miss here is an error of the
code and not of the thresholds. Exit code 1 if any text differs."""
import os, random, struct, subprocess, sys

engine, model, file, options = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
RUNS, N = int(os.environ.get("RUNS") or 6), int(os.environ.get("N") or 24)
with open(model, "rb") as f:
    head = f.read(256)
vocab, chat = struct.unpack_from("<I", head, 32)[0], struct.unpack_from("<8I", head, 192)
rnd = random.Random(int(os.environ.get("SEED") or 1))
words = [i for i in range(*((1000, 20000) if vocab > 40000 else (256, vocab - 64))) if i not in chat]
KINDS = (("the whole head", []), ("--head-pq", ["--head-pq", file]),
         ("--head-pq with drafts", ["--head-pq", file, "--mtp", model + ".mtp", "--mtp-spec", "--mtp-draft", "3"]))
bad = 0
for run in range(RUNS):
    ids = ",".join(str(rnd.choice(words)) for _ in range(rnd.randrange(20, 61)))
    out = []
    for name, more in KINDS:
        p = subprocess.run([engine, "-m", model, "--raw", "--tokens", ids, "-n", str(N)] + more + options, capture_output=True)
        out.append((p.returncode, p.stdout))
    ok = all(o == (0, out[0][1]) for o in out)
    bad += not ok
    print(f"prompt {run}: {len(out[0][1])} bytes of answer, " + ("the same three times" if ok else "WRONG: " + "; ".join(
        f"{name}: rc {rc}, {text[:60]!r}" for (name, _), (rc, text) in zip(KINDS, out))), flush=True)
print("wrong:", bad)
sys.exit(1 if bad else 0)
