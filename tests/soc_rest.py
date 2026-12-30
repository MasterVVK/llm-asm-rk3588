#!/usr/bin/env python3
"""soc_rest.py ENGINE_CMD: --soc-rest FILE HI LO (aarch64/rest.s): before a layer of a prompt the engine stands still while
FILE shows more than HI degrees, until it shows LO at most, for no longer than --soc-rest-most and the request allow, and
what it answers is what it answers without the option.

The file is one of this test, with 45000, 85000, 70000 or nothing in it; the limits are 2 s a rest and 3 s a request.
The model has two layers, so a request has two looks. Each case is a request of 40 tokens from position 0 whose answer has
to be that of an engine without the option, and whose end frame says for how many ms it rested:

  cool           45 C: 0 ms
  hot            85 C all the time: 2 s before the first layer, 1 s before the second
  cools down     85 C, 70 C after 0.7 s: one rest of some 0.7 s
  no number      the file is empty: as hot, and said once on stderr
  700 ms         hot, the request says that it may rest 700 ms (flags bit 28): 700 ms
  0 ms           hot, the request says 0: none
  100 s          hot, the request says 100 s: the 3 s of --soc-rest-most
  a part         hot, the request says 16 tokens of the prompt (flags bit 22) and 700 ms: it ends there, after 700 ms
  a byte         hot, a byte on stdin after 0.5 s: the rest ends there, no other follows, and the answer is stopped
  beside         an answer is under way beside others (flags bit 23) when a hot prompt comes: no rest; after it one alone rests

and without --serve: a hot prompt rests 1 s and 1 s (--soc-rest-most 1 2), prints the same answer and says so on stderr.
A wrong option ends the engine with an error. The times are the engine's own; under an emulator they hold as well.

ENGINE_CMD is a command line of `asm-llm -m MODEL ..` with a v7 file of tests/tiny_model.py made with --end-gain 0 and with
--talks 4 (without --serve and --soc-rest; under QEMU as well)."""
import os, random, struct, subprocess, sys, tempfile, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiny_model
import serve_joint
from serve_joint import FROM0, IDS, JOIN

ONE_PART, RESTS = 1 << 22, 1 << 28
cmd = sys.argv[1:]
tok = tiny_model.Tokenizer.from_file(cmd[cmd.index("-m") + 1])
rnd = random.Random(int(os.environ.get("SEED") or 1))
words = [i for i in range(256, len(tok.texts) - 64) if i not in tok.chat]
some = lambda n: [rnd.choice(words) for _ in range(n)]
tmp = tempfile.mkdtemp()
sensor = os.path.join(tmp, "temp")
bad = 0


def shows(text):
    with open(sensor, "w") as f: f.write(text)


def check(ok, line):
    global bad
    bad += not ok
    print(line + ("" if ok else ": WRONG"), flush=True)


class Engine(serve_joint.Engine):
    def __init__(self, more, name):
        self.err = os.path.join(tmp, name + ".err")
        with open(self.err, "w") as f:
            self.p = subprocess.Popen(cmd + more + ["--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=f)
        self.ready = self.u32(8)

    def ask(self, ids, most=4, flags=FROM0, ms=None, part=None):
        """-> the answer's tokens, how it stopped, the ms of its rests"""
        body = struct.pack(f"<{len(ids)}I", *ids)
        if ms is not None: body, flags = struct.pack("<I", ms) + body, flags | RESTS
        if part is not None: body, flags = struct.pack("<I", part) + body, flags | ONE_PART
        self.p.stdin.write(b"REQ1" + struct.pack("<III", len(body), most, flags | IDS) + body); self.p.stdin.flush()
        out = []
        while True:
            kind, of, x = self.frame()
            if kind == "token": out.append(x)
            elif kind == "end": return out, x[0] & 255, x[0] >> 8
            else: sys.exit(f"{kind} {x}")

    def end(self):
        self.p.stdin.close(); rc = self.p.wait()
        with open(self.err) as f: return rc, f.read()


shows("45000\n")
P = [some(40) for _ in range(10)]
plain = Engine([], "plain")
want = [plain.ask(p)[0] for p in P]
check(plain.ready[5] >> 8 & 255 >= 29, f"the engine knows {plain.ready[5] >> 8 & 255} bits of a request's flags (29 with that of the rests)")
rc, _ = plain.end(); check(rc == 0, f"without the option: answers of {[len(w) for w in want]} tokens, rc {rc}")

e = Engine(["--soc-rest", sensor, "80.4", "78.5", "--soc-rest-most", "2", "3"], "rests")
for i, (name, text, ms, lo, hi) in enumerate((("cool", "45000\n", None, 0, 0), ("hot", "85000\n", None, 2950, 3400),
                                              ("cools down", "85000\n", None, 400, 1500), ("no number", "", None, 2950, 3400),
                                              ("no number again", "", None, 2950, 3400), ("700 ms", "85000\n", 700, 650, 900),
                                              ("0 ms", "85000\n", 0, 0, 0), ("100 s", "85000\n", 100000, 2950, 3400))):
    shows(text)
    if name == "cools down": threading.Timer(0.7, shows, ("70000\n",)).start()
    t = time.time(); out, stop, rested = e.ask(P[i], ms=ms); t = time.time() - t
    check(out == want[i] and lo <= rested <= hi, f"{name}: rested {rested} ms ({lo} to {hi}), {t:.1f} s in all, the answer "
          + ("as without the option" if out == want[i] else f"{out}, without the option {want[i]}"))
out, stop, rested = e.ask(P[0], ms=700, part=16)
check(stop == 4 and out == [] and 650 <= rested <= 900, f"a part of 16 tokens: rested {rested} ms (650 to 900), stop {stop} (4)")
shows("85000\n")
threading.Timer(0.5, lambda: (e.p.stdin.write(b"S"), e.p.stdin.flush())).start()
out, stop, rested = e.ask(P[8], most=40)
check(stop == 3 and 300 <= rested <= 1300 and len(out) < 40, f"a byte after 0.5 s: rested {rested} ms (300 to 1300), stop {stop} (3), {len(out)} tokens")
rc, err = e.end()
said = err.count("gives no number")
check(rc == 0 and said == 1, f"rc {rc}, the file without a number said {said} time(s) (1)")
line = [x for x in err.splitlines() if "soc rest: " in x and " rests, " in x]
check(len(line) == 1 and line[0].split("soc rest: ")[1].startswith("12 rests, "), f"at its end: {line}")

# beside an answer under way nothing rests
shows("45000\n")
e = Engine(["--soc-rest", sensor, "80.4", "78.5", "--soc-rest-most", "2", "3"], "beside")
A, B = some(40), some(40)
e.p.stdin.write(b"REQ1" + struct.pack("<III", 160, 200, FROM0 | IDS | JOIN) + struct.pack("<40I", *A)); e.p.stdin.flush()
live, began, t0, over = set(), 0, None, None
while began < 2 or live:
    kind, of, x = e.frame()
    if kind == "error": sys.exit(f"error {x}")
    if kind == "begin":
        live.add(of); began += 1
        if began == 1:
            shows("85000\n"); t0 = time.time()
            e.p.stdin.write(b"REQ1" + struct.pack("<III", 160, 4, FROM0 | IDS | JOIN) + struct.pack("<40I", *B)); e.p.stdin.flush()
        else: over = len(live) == 2
    elif kind == "end": live.discard(of)
out, stop, rested = e.ask(P[9])
check(out == want[9] and 2950 <= rested <= 3400, f"after them, alone and hot: rested {rested} ms (2950 to 3400)")
rc, err = e.end()
line = [x for x in err.splitlines() if "soc rest: " in x and " rests, " in x]
check(rc == 0 and len(line) == 1 and line[0].split("soc rest: ")[1].startswith("2 rests, "), f"beside an answer under way: no rest of the prompt that came then: {line}")
if not over: print("the first answer was over before the second prompt was read: that case tested nothing"); bad += 1

# without --serve
ids = ",".join(map(str, P[0]))
runs = [subprocess.run(cmd + more + ["--tokens", ids, "-n", "4"], stdin=subprocess.DEVNULL, capture_output=True)
        for more in ([], ["--soc-rest", sensor, "80.4", "78.5", "--soc-rest-most", "1", "2"])]
line = [x for x in runs[1].stderr.decode(errors="replace").splitlines() if "soc rest: " in x and " rests, " in x]
ms = int(line[0].split(" rests, ")[1].split(" ms")[0]) if len(line) == 1 else -1
check(runs[0].returncode == 0 and runs[1].returncode == 0 and runs[0].stdout == runs[1].stdout and len(runs[0].stdout) > 0
      and 1950 <= ms <= 2300 and line[0].split("soc rest: ")[1].startswith("2 rests, "), f"without --serve: {line}, the same {len(runs[0].stdout)} bytes of answer")

for more in (["--soc-rest", sensor, "78", "78.5"], ["--soc-rest", sensor, "120", "78.5"], ["--soc-rest", sensor + ".none", "80.4", "78.5"],
             ["--soc-rest", sensor, "80.4"], ["--soc-rest-most", "0", "5"], ["--soc-rest-most", "5", "3601"]):
    r = subprocess.run(cmd + more + ["--tokens", ids, "-n", "1"], stdin=subprocess.DEVNULL, capture_output=True)
    check(r.returncode != 0 and r.stdout == b"", f"{' '.join(more[:1] + more[2:] if more[0] == '--soc-rest' else more)}: rc {r.returncode}")
shows("")
r = subprocess.run(cmd + ["--soc-rest", sensor, "80.4", "78.5", "--tokens", ids, "-n", "1"], stdin=subprocess.DEVNULL, capture_output=True)
check(r.returncode != 0 and b"gives no number" in r.stderr, f"a file without a number at the start: rc {r.returncode}")
print(f"wrong: {bad}")
sys.exit(1 if bad else 0)
