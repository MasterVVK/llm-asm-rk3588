#!/usr/bin/env python3
"""serve_rests.py [serve.py]: --soc-rest of scripts/serve.py: the engine is started with the option, and with each part of a
text it is told the ms that it may still rest: what --soc-rest-most gives one text less the rests of the parts before.

The engine is a stand-in (this file, run by serve.py): a byte is a token, and a part "rests" FAKE_REST ms or what it may,
whichever is less, which its end frame says. A text of some 8,000 bytes is read in several parts (--cool: the board of
this test has no sensor, so nothing waits). With `--soc-rest FILE 80.4 78.5 --soc-rest-most 2 3` and rests of 1,700 ms
the parts have to be sent with 3000, 1300, 0, .. ms, and the answer says 3000 ms of rests. A second text begins
with 3000 again. Without the option no part is sent with such a number, and the engine is started without it.
The stand-in's time of a part is its reading at 60 tokens a second and its rest, as the engine's clock has it: the parts
after a rest have to be as long as the first, since a rest is no slow reading."""
import http.client, json, os, select, socket, struct, subprocess, sys, tempfile, time

READY, END = 0xFFFFFFFC, 0xFFFFFFFF
KEEP, DRAW, ONE_PART, RESTS = 1 << 13, 1 << 17, 1 << 22, 1 << 28


def engine():
    i, o, log = sys.stdin.buffer.raw, sys.stdout.buffer, open(os.environ["FAKE_LOG"], "a", buffering=1)

    def take(n):
        b = b""
        while len(b) < n:
            c = i.read(n - len(b))
            if not c:
                sys.exit(0)
            b += c
        return b
    log.write("argv %s\n" % json.dumps(sys.argv[2:]))
    o.write(struct.pack("<8I", READY, 1000, 65536, 0, 0, 3 << 16 | 29 << 8 | 4, 1, 1)); o.flush()
    had = b""
    while True:
        while take(1) != b"R":
            pass
        assert take(3) == b"EQ1"
        n, most_words, flags = struct.unpack("<III", take(12))
        take(32 if flags & DRAW else 0)
        text, kept, most, left = take(n), 0, 0, None
        if flags & ONE_PART:
            most, = struct.unpack("<I", text[:4]); text = text[4:]
        if flags & RESTS:
            left, = struct.unpack("<I", text[:4]); text = text[4:]
        if flags & KEEP:
            kept, _ = struct.unpack("<II", text[:8]); text = had[:kept] + text[8:]
        cut = bool(most) and len(text) - kept > most + most // 8
        ran, words = kept + most if cut else len(text), 0
        rested = min(left or 0, int(os.environ["FAKE_REST"]))
        log.write("part %d tokens, left %s\n" % (ran - kept, left))
        while not cut and words < most_words:
            o.write(struct.pack("<II", 100 + words, 2) + b" w"); o.flush(); words += 1
        had = text[:ran] + b" w" * words
        o.write(struct.pack("<IIIIQQ6I", END, (4 if cut else 1) | rested << 8, ran, words, int(((ran - kept) / 60 + rested / 1e3) * 1e9), 10**6, 1 << 8, kept, 1, len(had), 1, 0))
        o.flush()


if "--engine" in sys.argv[:2]:
    try: engine()
    except BrokenPipeError: os._exit(0)

HERE = os.path.dirname(os.path.abspath(__file__))
SERVE = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "..", "scripts", "serve.py")
wrong = 0


def check(ok, what):
    global wrong
    wrong += not ok
    print(("ok: " if ok else "WRONG: ") + what, flush=True)


def served(args, texts):
    """A server with these options answers each text. -> the stand-in's lines, the answers' timings."""
    with tempfile.TemporaryDirectory() as d:
        with open(d + "/model", "wb") as f:
            f.write(struct.pack("<4sI", b"ASML", 7))
        with open(d + "/engine", "w") as f:
            f.write("#!/bin/sh\nexec %s %s --engine \"$@\"\n" % (sys.executable, os.path.abspath(__file__)))
        os.chmod(d + "/engine", 0o755)
        s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
        with open(d + "/err", "w") as err:
            p = subprocess.Popen([sys.executable, SERVE, "--engine", d + "/engine", "--model", d + "/model", "--port", str(port), "--cool", "66",
                                  *args], stderr=err, env=dict(os.environ, FAKE_LOG=d + "/log", FAKE_REST="1700", PYTHONDONTWRITEBYTECODE="1"))
        try:
            for _ in range(200):
                try:
                    socket.create_connection(("127.0.0.1", port), 1).close(); break
                except OSError:
                    if p.poll() is not None:
                        return None, open(d + "/err").read()
                    time.sleep(0.05)
            out = []
            for text in texts:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
                c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": text}], "max_tokens": 2}).encode(),
                          {"Content-Type": "application/json"})
                r = c.getresponse(); body = r.read(); c.close()
                out.append(json.loads(body).get("timings", {}) if r.status == 200 else {"status": r.status, "body": body[:200].decode(errors="replace")})
            return open(d + "/log").read().splitlines(), out
        finally:
            p.terminate()
            try: p.wait(20)
            except subprocess.TimeoutExpired: p.kill()


with tempfile.TemporaryDirectory() as t:
    sensor = t + "/temp"
    with open(sensor, "w") as f: f.write("50000\n")
    long_a, long_b = "a " * 4000, "b " * 4000
    lines, got = served(["--soc-rest", sensor, "80.4", "78.5", "--soc-rest-most", "2", "3"], [long_a, long_b, "short"])
    if lines is None:
        print(got); sys.exit("the server has not started")
    argv = json.loads(lines[0][5:])
    k = argv.index("--soc-rest") if "--soc-rest" in argv else -1
    check(k >= 0 and argv[k:k + 7] == ["--soc-rest", sensor, "80.4", "78.5", "--soc-rest-most", "2", "3"], "the engine's options: %s" % argv[k:k + 7])
    left, texts = [x.split("left ")[1] for x in lines[1:]], []
    for x in left:
        if x == "3000" or not texts: texts.append([])
        texts[-1].append(x)
    check(len(texts) == 3 and all(t == [str(max(3000 - 1700 * k, 0)) for k in range(len(t))] for t in texts) and
          len(texts[0]) >= 3 and len(texts[1]) >= 3 and len(texts[2]) == 1, "two texts in parts and a short one: left %s" % ", ".join(left))
    check([g.get("rested_ms") for g in got] == [3000, 3000, 1700], "the answers' rests: %s" % [g.get("rested_ms", g) for g in got])
    sizes, k = [int(x.split()[1]) for x in lines[1:]], 0
    for t in texts[:2]:                                     # (the last part of a text is what is left of it)
        check(len(set(sizes[k:k + len(t) - 1])) == 1 and sizes[k] == 1280, "the parts after a rest are as long as the first: %s" % sizes[k:k + len(t)])
        k += len(t)
    lines, got = served([], [long_a])
    argv = json.loads(lines[0][5:])
    left = [x.split("left ")[1] for x in lines[1:]]
    check("--soc-rest" not in argv and len(left) >= 3 and set(left) == {"None"} and "rested_ms" not in got[0], "without the option: left %s, the answer's rests %s" % (", ".join(left), got[0].get("rested_ms")))
    for bad in (["--soc-rest", sensor, "78", "78.5"], ["--soc-rest", sensor, "hot", "78.5"], ["--soc-rest", sensor, "80.4", "78.5", "--soc-rest-most", "0", "3"]):
        lines, got = served(bad, [])
        check(lines is None and "soc-rest" in got, "%s: refused" % " ".join(bad[2:]))
print("wrong: %d" % wrong)
sys.exit(1 if wrong else 0)
