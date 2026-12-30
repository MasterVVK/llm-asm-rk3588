#!/usr/bin/env python3
"""serve_part.py [SERVE.PY]: how much of a prompt the server asks the engine to read at once.

The last answer beside a request can end between any two looks at the answers under way. Check the size sent
on a warm board, then the decisions after a cut or a refused request. No engine, real sleeps or thermal zones.
The stub records the requested limit, not the number of tokens the engine can fit in its last part."""
import importlib.util, itertools, os, sys, threading

PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "serve.py")
spec = importlib.util.spec_from_file_location("serve", PATH)
serve = importlib.util.module_from_spec(spec)
sys.dont_write_bytecode = True
spec.loader.exec_module(serve)
keys = (0, 76) if hasattr(serve.Engine, "has_of") else (0,)
bad = {}


class Clock:
    now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Fading(dict):
    """One other answer until the k-th look, then none."""
    def __init__(self, k):
        super().__init__({7: serve.Going()} if k else {})
        self.k, self.looks = k, 0

    def look(self):
        self.looks += 1
        if self.looks >= self.k:
            self.clear()

    def __len__(self):
        self.look()
        return super().__len__()

    def values(self):
        self.look()
        return super().values()


class Full(dict):
    """Another answer in the only place beside a request, for 600 s."""
    def __init__(self):
        super().__init__({7: serve.Going()})

    def __len__(self):
        if super().__len__():
            serve.time.now += 200
            if serve.time.now >= 600:
                self.clear()
        return super().__len__()


ways = []           # of each part: whether the experts are computed as in a short run (AS_SHORT)
last = {}           # and what the end of the last request says


def request(k, heat, key, text, steps=(), speed=60, doc=None, flags=0, full=False):
    e = object.__new__(serve.Engine)
    e.count, e.pen, e.lock = threading.Condition(), threading.Lock(), threading.Lock()
    e.documents, e.leaving, e.together, e.speed, e.breath_from = doc, False, 4, speed, 0
    e.cool_to, e.cool_beside, e.cool_short = 66, 76, key
    e.beside, e.known = Full() if full else Fading(k), {}
    if full:
        e.together = 1
    e.write = lambda data: None
    if 4 in steps:
        talk = serve.Talk(text[:-1])
        e.mark(talk, text[:-1], None, 300, 0)
        e.known[3] = talk
    sent = []
    reads = 0
    serve.time = Clock()

    def hottest():
        nonlocal reads
        t = heat(len(sent), reads)
        reads += 1
        return t

    def run(data, limit, flags=0, draw=b"", client=None, go=None, path=None, yields=False, most=0, rested=0):
        i = len(sent)
        sent.append((most, heat(i, reads)))
        ways.append(flags >> 25 & 1)
        if i < len(steps) and steps[i] != "cut":
            go.others = len(e.beside)
            e.beside.clear()
            yield "error", steps[i], 0
            return
        yield "end", dict(stop=serve.CUT if i < len(steps) else 0, prompt_tokens=257 * (i + 1), completion_tokens=0,
                          prompt_s=0.1, cached_tokens=0, file=0, rested_ms=0)

    serve.hottest, e.run = hottest, run
    ways.clear()
    *_, (_, end) = e.answer(text, 5, flags)
    last.clear()
    last.update(end)
    return sent


def check(what, got, want):
    if got != want:
        bad[what] = f"got {got}, expected {want}"


long = "one two three " * 300
n = wrong = 0
for warm, reads, key, text, k in itertools.product((67, 70, 75.9, 76.1, 80), range(1, 14), keys,
                                                   ("red green blue", long), range(40)):
    sent = request(k, lambda i, r: warm if r < reads else 60, key, text)
    n += 1
    for most, t in sent:
        if t > 66 and not 0 < most <= 256:
            wrong += 1
            what = f"cool-short={key}, chars={len(text)}, most={most}"
            bad.setdefault(what, f"first at {t} C, {reads} hot readings, departure on look {k}")

# The board warms up again after each part. Only the first can use the short question threshold.
for key in keys:
    def heat(i, r):
        return 70 if serve.time.monotonic() < (i + 1) * 0.5 else 60

    first = (256, 70) if key else (1280, 60)
    check(f"two cuts, cool-short={key}", request(0, heat, key, "x" * 768, ("cut", "cut")),
          [first, (1280, 60), (1280, 60)])
    check(f"long, cool-short={key}", request(0, heat, key, "x" * 769), [(1280, 60)])
    for error in (serve.NO_ROOM, 4):
        # The other answer ends before the retry. A mark rejected by the engine no longer shortens the text.
        check(f"retry after error {error}, cool-short={key}", request(100, heat, key, long, (error,)),
              [(256, 70), (1280, 60)])

# The time in which a request waits for a place beside the others is not one in which the board cools down.
got = request(0, lambda i, r: 72 if serve.time.monotonic() < 610 else 60, 0, "x" * 100, full=True)
check("600 s of waiting for a place, then 10 s for the board", (got, round(last["cooled_s"])), ([(1280, 60)], 10))

# What is read in parts is so as in short runs, and what follows a document: a question of one part is not. (A part after the
# server's start has 1,280 tokens, later up to 2,048: a text of 1,500 is a question then.)
if hasattr(serve, "AS_SHORT"):
    class Doc:
        find = staticmethod(lambda text: {"id": "doc-1", "chars": 9})
        path = staticmethod(lambda no: "doc-1.state")

    for speed, part in (60, 1280), (170, 2048):
        most = 3 * (part + part // 8)
        for chars, steps, doc, flags, want in ((100, (), None, 0, [0]), (most, (), None, 0, [0]), (most + 1, ("cut",), None, 0, [1, 1]), (3 * part, ("cut",), None, 0, [0, 1]),
                                               (4 * most, ("cut",) * 4, None, 0, [1] * 5), (100, (), Doc, 0, [1]), (most, (4,), None, 0, [0, 0]), (most + 1, (4,), None, 0, [0, 1]),
                                               (200, (), None, serve.TYPING, [0])):
            got = request(0, lambda i, r: 60, 0, "x" * chars, steps, speed, doc, flags)
            check(f"as in short runs: parts of {part}, {chars} characters, {steps}, document {bool(doc)}", (list(ways), got[0][0]), (want, part))

if bad:
    for what, why in bad.items():
        print("WRONG", what, why)
    print(f"{wrong} oversized hot requests in {n} departure cases")
    sys.exit(1)
print(f"OK: {n} departure cases, two cuts, length boundary and retries after NO_ROOM and a lost talk")
