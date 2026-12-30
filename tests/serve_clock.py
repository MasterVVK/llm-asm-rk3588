#!/usr/bin/env python3
"""serve_clock.py [SERVE.PY [THE ONE BEFORE]]: --hot-clock of scripts/serve.py: a hot board reads on at a lower clock.

First Engine.answer with a clock and a board of this test (no engine, no real sleeps): what begins when, at which limits, and
when these are back. Then servers with a stand-in engine (this file): every way out has to leave the limits as they were.
The system's files are this test's own, in a temporary directory. THE ONE BEFORE: without the keys the server says and answers
the same as that one."""
import atexit, contextlib, http.client, importlib.util, json, os, re, select, signal, socket, struct, subprocess, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
READY, END = 0xFFFFFFFC, 0xFFFFFFFF
FULL = {"policy0": 1800000, "policy4": 2304000, "policy6": 2352000}
LOW = 2016


def engine():
    """The stand-in: a part of a text takes FAKE_READ s and a word FAKE_WORD s, a byte is a token. FAKE_LOG: the limit of policy4 at
    the begin of each part and at every word. FAKE_DIES: it ends amid the first part. FAKE_DEAF: it hears a stop only after a part, as
    the engine does."""
    i, o, log = sys.stdin.buffer.raw, sys.stdout.buffer, open(os.environ["FAKE_LOG"], "a", buffering=1)
    limit = lambda: open(os.environ["FAKE_LIMIT"]).read().strip()

    def take(n):
        b = b""
        while len(b) < n:
            c = i.read(n - len(b))
            if not c:
                sys.exit(0)
            b += c
        return b
    o.write(struct.pack("<8I", READY, 1000, 65536, 0, 0, 3 << 16 | 26 << 8 | 4, 1, 1)); o.flush()
    had = b""
    while True:
        while take(1) != b"R":
            pass
        assert take(3) == b"EQ1"
        n, most_words, flags = struct.unpack("<III", take(12))
        take(32 if flags & 1 << 17 else 0)
        text, kept, most = take(n), 0, 0
        if flags & 1 << 22:
            most, = struct.unpack("<I", text[:4]); text = text[4:]
        if flags & 1 << 13:
            kept, _ = struct.unpack("<II", text[:8]); text = had[:kept] + text[8:]
        cut = bool(most) and len(text) - kept > most + most // 8
        log.write("part %s\n" % limit())
        # Let the test finish its checks while this part is still being read.
        hold = os.environ.get("FAKE_HOLD")
        while hold and os.path.exists(hold):
            if select.select([i], [], [], 0.05)[0]:  # stop, or the server died
                break
        time.sleep(float(os.environ["FAKE_READ"]) if "FAKE_DEAF" in os.environ else 0)
        stopped = bool(select.select([i], [], [], 0 if "FAKE_DEAF" in os.environ else float(os.environ["FAKE_READ"]))[0])
        if "FAKE_DIES" in os.environ:
            sys.exit(1)
        ran, words = kept + most if cut else len(text), 0
        while not cut and not stopped and words < most_words:
            o.write(struct.pack("<II", 100 + words, 2) + b" w"); o.flush(); words += 1
            log.write("word %s\n" % limit())
            stopped = bool(select.select([i], [], [], float(os.environ["FAKE_WORD"]))[0])
        if stopped:
            take(1)
        had = text[:ran] + b" w" * words
        o.write(struct.pack("<IIIIQQ6I", END, 4 if cut or stopped else 1, ran, words, int(float(os.environ["FAKE_READ"]) * 1e9), 10**6, 1 << 8, kept, 1, len(had), 1, 0))
        o.flush()


if "--engine" in sys.argv[:2]:
    try: engine()
    except BrokenPipeError: os._exit(0)     # (its server was killed)

PATH = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "..", "scripts", "serve.py")
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("serve", PATH)
serve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve)
F = tempfile.mkdtemp(prefix="serve_clock.")
CPU, ZONES, MARK, OFF = (os.path.join(F, x) for x in ("cpufreq", "thermal", "mark.json", "off"))
wrong = 0


def check(ok, what, more=""):
    global wrong
    wrong += not ok
    print(("ok: " if ok else "WRONG: ") + what, "" if ok else more, flush=True)


def put(path, what):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".new", "w") as f:
        f.write("%s\n" % what)
    os.replace(path + ".new", path)


def limits():
    def one(path):
        while not (x := open(path).read()):     # (a server is just writing it: these are common files)
            pass
        return int(x)
    return {p: one(os.path.join(CPU, p, "scaling_max_freq")) for p in FULL}


def asked(p, khz): put(os.path.join(CPU, p, "scaling_max_freq"), khz)


def fresh():
    for p, khz in FULL.items():
        put(os.path.join(CPU, p, "scaling_max_freq"), khz)
        put(os.path.join(CPU, p, "cpuinfo_max_freq"), khz)
        put(os.path.join(CPU, p, "scaling_available_frequencies"), "408000 1800000 " + "%d 2208000 %d " % (LOW * 1000, khz) * (khz > 1800000))
    os.makedirs(os.path.join(CPU, "ondemand"), exist_ok=True)
    put(os.path.join(ZONES, "cooling_device0", "type"), "cpufreq-cpu4"); put(os.path.join(ZONES, "cooling_device0", "cur_state"), 0)
    put(os.path.join(ZONES, "cooling_device5", "type"), "pwm-fan"); put(os.path.join(ZONES, "cooling_device5", "cur_state"), 3)
    put(os.path.join(ZONES, "cooling_device1", "type"), "thermal-cpufreq-1"); put(os.path.join(ZONES, "cooling_device1", "cur_state"), 0)
    put(os.path.join(ZONES, "thermal_zone0", "temp"), 60000)
    for x in MARK, MARK + ".lock", OFF:
        with contextlib.suppress(OSError):
            os.unlink(x)


LOWERED = {"policy0": 1800000, "policy4": LOW * 1000, "policy6": LOW * 1000}


# ---- a clock of this test
class Time:
    now, timers = 0.0, []

    def monotonic(self):
        return self.now

    time = monotonic

    def sleep(self, seconds):
        end = self.now + seconds
        while due := sorted((t for t in self.timers if t.at <= end), key=lambda t: t.at):
            self.now = max(self.now, due[0].at)
            self.timers.remove(due[0])
            due[0].what()
        self.now = end


class Timer:
    daemon = False

    def __init__(self, after, what):
        self.after, self.what = after, what

    def start(self):
        self.at = T.now + self.after
        T.timers.append(self)

    def cancel(self):
        if self in T.timers:
            T.timers.remove(self)


class Threads:
    Timer = Timer

    def __getattr__(self, name):
        return getattr(threading, name)


class Count:
    def __enter__(self): return self
    def __exit__(self, *_): pass
    def notify_all(self): pass
    def wait(self, seconds): T.sleep(seconds)


T, said, clocks = Time(), [], []
serve.CPUFREQ, serve.THERMAL, serve.HOT_MARK = CPU, ZONES, MARK
first_line = serve.first_line


def kernel(cap):
    """The kernel's own limits: what a limit's file says is the least of what was written and cap(its policy, the time)."""
    def reads(path):
        x = first_line(path)
        return str(min(int(x), cap(path.split(os.sep)[-2], T.now))) if path.endswith("scaling_max_freq") else x
    serve.first_line = reads


def a_clock(*k, **kk):
    clocks.append(serve.Clock(*k, **kk))
    return clocks[-1]


class Err:
    def write(self, x): said.append(x)


@contextlib.contextmanager
def ours():
    """The test's time instead of the system's."""
    kept = serve.time, serve.threading, sys.stderr, serve.hottest
    T.now, T.timers = 0.0, []
    said.clear()
    fresh()
    serve.time, serve.threading, sys.stderr = T, Threads(), Err()
    try:
        yield
    finally:
        serve.time, serve.threading, sys.stderr, serve.hottest = kept
        serve.first_line = first_line
        while clocks:
            clocks.pop().mine.close()


def a_board(heat, off=OFF):
    e = object.__new__(serve.Engine)
    e.count, e.pen, e.lock = Count(), threading.Lock(), threading.Lock()
    e.documents, e.leaving, e.together, e.speed, e.breath_from = None, False, 4, 60, 0
    e.cool_to, e.cool_beside, e.beside, e.known, e.write = 66, 76, {}, {}, lambda data: None
    e.clock = a_clock(LOW, 80, off); T.now = 0.0
    serve.hottest = lambda: heat(T.now)
    e.seen = []                         # each part: when it began, the most tokens, the limits and the mark
    e.steps, e.read_s, e.words, e.on_part = (), 10, 200, lambda k: None

    def run(data, limit, flags=0, draw=b"", client=None, go=None, path=None, yields=False, most=0, rested=0):
        k = len(e.seen)
        e.seen.append((round(T.now, 1), most, "low" if limits() == LOWERED else "full" if limits() == FULL else limits(), os.path.exists(MARK)))
        e.on_part(k)
        T.sleep(e.read_s)
        step = e.steps[k] if k < len(e.steps) else None
        if isinstance(step, Exception):
            raise step
        if isinstance(step, int):
            yield "error", step, 0
            return
        for w in range(0 if step == "cut" else e.words):
            yield "token", w, b"w"
            T.sleep(1)
        yield "end", dict(stop=serve.CUT if step == "cut" else 0, prompt_tokens=3000 * (k + 1), completion_tokens=0, prompt_s=e.read_s,
                          cached_tokens=0, file=0, rested_ms=0)
    e.run = run
    return e


def told(e, text="x" * 9000, **k):
    """The answer: when the limits were as they were again, after its first word, and its end."""
    first = back = end = None
    for ev in e.answer(text, 5, **k):
        if ev[0] == "token":
            first = T.now if first is None else first
            if back is None and limits() == FULL:
                back = T.now - first
        end = ev
    return back, end[1] if end and end[0] == "end" else end


def parts(e): return [x[2] for x in e.seen]
def begins(e): return [x[0] for x in e.seen]


for n in 1, 2, 5:
    with ours():
        e = a_board(lambda t: 60); e.steps = ("cut",) * (n - 1)
        writes = []; real = serve.put_limits; serve.put_limits = lambda x: writes.append(x) or real(x)
        back, end = told(e); serve.put_limits = real
    check(parts(e) == ["full"] * n and not writes and end["hot_s"] == 0 and begins(e) == [10 * k for k in range(n)], f"cool, {n} parts: nothing is written", (e.seen, writes, end))
    with ours():
        e = a_board(lambda t: 70); e.steps = ("cut",) * (n - 1); back, end = told(e); after = limits(), os.path.exists(MARK), T.timers
    check(parts(e) == ["low"] * n and all(x[3] for x in e.seen) and begins(e) == [10 * k for k in range(n)], f"hot, {n} parts: none waits, each at the lower clocks, the mark is there", e.seen)
    check(60 <= back <= 61 and end["hot_s"] == 10 * n and end["hot_c"] == 70 and end["cooled_s"] == 0 and after == (FULL, False, []), "   back a minute after the first word; the mark and the timer are gone", (back, end, after))
with ours():
    e = a_board(lambda t: 70); e.words = 20; back, end = told(e)
check(back is None and limits() == FULL and not os.path.exists(MARK) and not T.timers, "a short answer: they are back at its end", (back, limits(), T.timers))
with ours():
    e = a_board(lambda t: 90 - t); back, end = told(e)
check(10 <= begins(e)[0] <= 10.3 and parts(e) == ["low"] and end["hot_c"] >= 79.6 and 9.9 <= end["cooled_s"] <= 10.3, "90 degrees: it waits for 80", (e.seen, end))
with ours():
    e = a_board(lambda t: 78 if t < 5 else 70); e.steps = ("cut",); back, end = told(e)
check(parts(e) == ["low"] * 2 and end["hot_c"] == 78, "what is told of the heat is the most of all parts", end)
with ours():
    e = a_board(lambda t: 95); back, end = told(e)
check(240 <= begins(e)[0] <= 240.4 and parts(e) == ["low"], "it never cools: the patience is over after four minutes, and then the lower clocks", e.seen)
with ours():
    e = a_board(lambda t: 70 if t < 5 or 15 < t < 25 else 60); e.steps = ("cut",) * 3; back, end = told(e)
check(parts(e) == ["low", "full", "low", "full"] and end["hot_s"] == 20 and limits() == FULL, "it cools between two parts, and warms up again", (e.seen, end))
with ours():
    e = a_board(lambda t: 70); e.on_part = lambda k: put(OFF, "") if k == 1 else None; e.steps = ("cut",) * 3; serve.hottest = lambda: 70 if T.now < 50 else 60; back, end = told(e)
check(parts(e) == ["low", "low", "full", "full"] and begins(e)[2] >= 50, "the switch's file comes: from the next part on it waits for --cool, at the full clocks", e.seen)
with ours():
    e = a_board(lambda t: 72); e.beside = {7: serve.Going()}; back, end = told(e)
check(parts(e) == ["full"] and e.seen[0][:2] == (0, 256), "beside somebody's answer: as without the key (--cool-beside)", e.seen)
with ours():
    e = a_board(lambda t: 78 - t / 10); e.beside = {7: serve.Going()}; e.breathe = lambda client=None: False; back, end = told(e)
check(parts(e) == ["full"] and 20 <= begins(e)[0] <= 20.5, "   hotter: it waits for --cool-beside", e.seen)
with ours():
    e = a_board(lambda t: 72); back, end = told(e, "x" * 100)
check(parts(e) == ["low"] and begins(e) == [0] and limits() == FULL, "a short question on a hot board: the lower clocks too", e.seen)
with ours():
    e = a_board(lambda t: 60); told(e, "x" * 100, flags=serve.TYPING); a = parts(e)
    e.seen.clear(); serve.hottest = lambda: 70; told(e, "x" * 100, flags=serve.TYPING)
check(a + parts(e) == ["full"] * 2, "a question that is typed never lowers them", e.seen)
with ours():
    e = a_board(lambda t: 70); e.steps = (4,); talk = serve.Talk("x" * 8999); e.mark(talk, "x" * 8999, None, 300, 0); e.known[3] = talk; back, end = told(e)
check(parts(e) == ["low"] * 2 and limits() == FULL and end["hot_s"] == 10, "a talk that the engine has lost: read once more", (e.seen, end))
for what, step in ("the engine takes no more", serve.EngineGone("gone")), ("the client leaves while it is read", serve.ClientLeft()), ("it does not fit", serve.NO_ROOM):
    with ours():
        e = a_board(lambda t: 70); e.steps = ("cut", step)
        with contextlib.suppress(serve.EngineGone, serve.ClientLeft):
            told(e)
        after = limits(), os.path.exists(MARK), T.timers
    check(parts(e) == ["low"] * 2 and after == (FULL, False, []), what + ": they are back at once", (e.seen, after))
with ours():
    e = a_board(lambda t: 70); it = e.answer("x" * 9000, 5); [next(it) for _ in range(5)]; a = limits(); it.close(); after = limits(), os.path.exists(MARK), T.timers
check(a == LOWERED and after == (FULL, False, []), "the client leaves in the answer: they are back at once", (a, after))
with ours():
    e = a_board(lambda t: 90 if t < 11 else 85); e.steps = ("cut",); serve.has_left, real = (lambda c: T.now > 30), serve.has_left
    serve.hottest = lambda: 70 if T.now < 5 else 85
    try:
        told(e, client=1); r = None
    except serve.ClientLeft:
        r = limits(), os.path.exists(MARK)
    serve.has_left = real
check(parts(e) == ["low"] and r == (FULL, False), "the client leaves while the next part waits", (e.seen, r))
with ours():
    e = a_board(lambda t: 70); e.stuck, e.failed = False, lambda s: False; e.clock.lower(); real, r = os._exit, []; os._exit = lambda rc: r.append((rc, limits()))
    serve.lost(e, "gone"); os._exit = real
check(r == [(1, FULL)], "another request's thread ends the server, for the engine is gone: they are back before that", r)
with ours():
    e = a_board(lambda t: 70); e.read_s, e.steps = 1000, ("cut",); back = []; e.on_part = lambda k: back or T.timers.append(t := Timer(0, lambda: back.append(limits()))) or setattr(t, "at", T.now + 179) or \
        T.timers.append(t := Timer(0, lambda: back.append(limits()))) or setattr(t, "at", T.now + 181)
    told(e); after = limits(), os.path.exists(MARK), T.timers
check(back == [LOWERED, FULL] and parts(e) == ["low"] * 2 and after == (FULL, False, []), "an engine that hangs: they are back after three minutes, and lowered again for the next part", (back, e.seen, after))
for what, heat, steps, want in (("a hot board", lambda t: 72, 3, ["low"] * 3), ("a cool one", lambda t: 60, 3, ["full"] * 3), ("one that cools", lambda t: 72 if t < 15 else 60, 3, ["low", "low", "full"]),
                                ("a very hot one", lambda t: 90 - t if t < 11 else 72, 2, ["low"] * 2), ("the switch's file", lambda t: 72 if t < 5 else 60, 2, ["full"] * 2),
                                ("one that never cools", lambda t: 95, 1, ["low"]), ("while another waits", lambda t: 72, 1, ["low"])):
    with ours():
        e = a_board(heat); e.words, e.talks, e.waiting, e.row_bytes, e.state_bytes = 0, 3, 0, 1, 1; e.save = lambda text, part, most: ("end", dict(prompt_tokens=9000)) if len(e.seen) >= steps else ("error", serve.NOT_THERE, 9000)
        d = object.__new__(serve.Documents); d.folder = os.path.join(F, "docs"); os.makedirs(d.folder, exist_ok=True)
        d.engine, d.lock, d.turn, d.known, d.making, d.most, d.spare, d.mine = e, threading.Lock(), threading.Lock(), {}, set(), 1 << 40, 0, os.open(d.folder, os.O_RDONLY)
        if "file" in what: put(OFF, "")
        if "waits" in what: e.waiting = type("", (), {"__bool__": lambda _: T.now < 5})()
        doc = d.keep("x" * 9000); after = limits(), os.path.exists(MARK), T.timers; os.close(d.mine)
    check(parts(e) == want and after == (FULL, False, []) and doc["tokens"] == 9000 and (10 <= begins(e)[0] <= 10.3 if "very" in what else 5 <= begins(e)[0] <= 5.3 if "file" in what or "waits" in what else 240 <= begins(e)[0] <= 240.4 if "never" in what else begins(e)[0] == 0),
          "a document, %s: %s" % (what, " ".join(want)), (e.seen, after))
with ours():
    e = a_board(lambda t: 72); e.words, e.talks, e.waiting, e.row_bytes, e.state_bytes = 0, 3, 0, 1, 1; e.save = lambda *_: ("error", serve.NOT_THERE, 9000); e.steps = (serve.EngineGone("gone"),)
    d = object.__new__(serve.Documents); d.folder = os.path.join(F, "docs"); d.engine, d.lock, d.turn, d.known, d.making, d.most, d.spare = e, threading.Lock(), threading.Lock(), {}, set(), 1 << 40, 0
    with contextlib.suppress(serve.EngineGone):
        d.keep("x" * 9000)
    after = limits(), os.path.exists(MARK), T.timers
check(parts(e) == ["low"] and after == (FULL, False, []), "a document whose reading fails: they are back", (e.seen, after))
with ours():
    e = a_board(lambda t: 70); a = e.clock.lower(); e.clock.back(a, 60); b = e.clock.lower(); T.sleep(100); c = limits(); e.clock.back(a); d = limits(); e.clock.back(b); f = limits()
check((c, d, f) == (LOWERED, LOWERED, FULL), "who has ended puts back no other's, nor does its timer", (c, d, f))
with ours():
    e = a_board(lambda t: 70 if t < 50 else 60); os.chmod(os.path.join(CPU, "policy6", "scaling_max_freq"), 0o444); back, end = told(e); a = limits(), e.clock.broken, len(said)
    e.seen.clear(); serve.hottest = lambda: 70 - (T.now - t0) / 10; t0 = T.now; told(e)
    os.chmod(os.path.join(CPU, "policy6", "scaling_max_freq"), 0o644); T.sleep(61); z = limits(), os.path.exists(MARK)
check(a[0] == FULL and e.clock.broken and parts(e) == ["full"] and begins(e)[0] >= t0 + 40 and z == (FULL, False) and "cannot be lowered" in "".join(said), "a limit cannot be written: they are put back, and it waits for --cool from then on", (a, e.seen, said, z))
with ours():
    e = a_board(lambda t: 70 - t / 10); real = serve.put_limits; serve.put_limits = lambda x: True; back, end = told(e); serve.put_limits = real
check(e.clock.broken and parts(e) == ["full"] and 40 <= begins(e)[0] <= 41, "what is written does not count: the same", (e.seen, said))
with ours():
    e = a_board(lambda t: 70 - t / 10); real = serve.put_limits
    serve.put_limits = lambda x: real({p: k for p, k in x.items() if "policy6" not in p or k == FULL["policy6"]}); back, end = told(e); serve.put_limits = real; a = limits()
check(e.clock.broken and a == FULL and parts(e) == ["full"] and 40 <= begins(e)[0] <= 41, "   for one group of cores alone: the same", (e.seen, a))
with ours():
    e = a_board(lambda t: 70); kernel(lambda p, t: 1608000 if t < 100 else 1 << 30); told(e); a = limits()
check(parts(e) == ["low"] and a == FULL and not e.clock.broken, "the kernel has a limit down already when they are lowered: that is not what is put back", (e.seen, a))
with ours():
    asked("policy6", 2208000); want = dict(FULL, policy6=2208000); e = a_board(lambda t: 70); told(e); a = limits(), os.path.exists(MARK)
check(a == (want, False), "a limit that somebody has set below the clocks' maximum stays that", a)
for what, before in ("at 85 degrees the kernel lowers it by itself", lambda: None), ("it throttles", lambda: put(os.path.join(ZONES, "cooling_device0", "cur_state"), 2)), ("it throttles the other cores", lambda: put(os.path.join(ZONES, "cooling_device1", "cur_state"), 2)):
    with ours():
        hot = "85" in what; heat = (lambda t: 90 - t) if hot else lambda t: 60
        serve.hottest = lambda: heat(T.now); kernel(lambda p, t: 2208000 if t < (10 if hot else 20) and p == "policy6" else 1 << 30); before()
        for d in 0, 1: T.timers.append(t := Timer(0, lambda d=d: put(os.path.join(ZONES, "cooling_device%d" % d, "cur_state"), 0))); t.at = 20
        c = a_clock(LOW, 80); a = T.now, sorted(c.full.values())
    check(15 <= a[0] < 22 and a[1] == [2304000, 2352000], "a server that begins on a hot board waits to see the limits: " + what, a)
with ours():
    serve.hottest = lambda: 78 if T.now < 200 else 72; kernel(lambda p, t: 2208000 if t < 200 else 1 << 30); c = a_clock(LOW, 80); a = T.now, dict(c.full), c.lower(), limits(); T.now = 201; b = c.lower(), sorted(c.full.values()), limits(); c.back(); d = limits()
check(60 <= a[0] <= 61 and a[1:3] == ({}, 0) and a[3] == FULL and b == (1, [2304000, 2352000], LOWERED) and d == FULL, "   for a minute at most: it begins without the lower clocks, and has them once the limits can be seen", (a, b, d))
with ours():
    serve.hottest = lambda: 60; n = [0]
    def reads(path, real=first_line):
        n[0] += path.endswith("policy6/scaling_max_freq"); return "2208000" if path.endswith("policy6/scaling_max_freq") and n[0] < 2 else real(path)
    serve.first_line = reads; c = a_clock(LOW, 80); a = T.now, sorted(c.full.values())
check(a == (1.0, [2304000, 2352000]), "   two readings that differ do not count", a)
with ours():
    serve.hottest = lambda: 76 if 0.3 < T.now < 3 else 74; c = a_clock(LOW, 80); a = T.now
check(a == 3.5, "   nor a board that gets hot between them", a)
with ours():
    serve.hottest = lambda: 60; asked("policy4", LOW * 1000); asked("policy6", LOW * 1000)
    try: a_clock(LOW, 80); a = None
    except ValueError as x: a = str(x)
check(a and "no clock's limit is above" in a, "both limits are at MHZ and there is no mark: that is not taken for the usual", a)
with ours():
    serve.hottest = lambda: 90; put(MARK, json.dumps({"policy4": 2304000, "policy6": 2208000})); asked("policy4", LOW * 1000); asked("policy6", LOW * 1000); k = serve.restore_clock(); a = limits()
    kernel(lambda p, t: LOW * 1000); c = a_clock(LOW, 80, "", k); b = T.now, {os.path.basename(os.path.dirname(p)): x for p, x in c.full.items()}
check(a == dict(FULL, policy6=2208000) and b == (0.0, {"policy4": 2304000, "policy6": 2208000}), "what a killed server had lowered is known from its mark, not read at once", (a, b))
with ours():
    serve.hottest = lambda: 60; c = a_clock(LOW, 80, "", {os.path.join(CPU, "policy4", "scaling_max_freq"): 2208000}); a = T.now, sorted(c.full.values())
check(a == (0.5, [2304000, 2352000]), "   a mark that names one group of cores alone: all are looked at", a)
with ours():
    e = a_board(lambda t: 70); e.read_s = 150; back, end = told(e)
check(29.9 <= back <= 31 and limits() == FULL, "a first word after 150 seconds: they are back three minutes after the part's begin", (back, limits()))
with ours():
    e = a_board(lambda t: 70); f = os.path.join(CPU, "policy6", "scaling_max_freq"); os.chmod(f, 0o444); a = e.clock.lower(), limits()["policy4"], e.clock.lower(); os.chmod(f, 0o644)
check(a == (0, 2304000, 0), "   those that could be lowered are back at once, and it is not tried again", a)
with ours():
    e = a_board(lambda t: 66); told(e); a = parts(e); e.seen.clear(); serve.hottest = lambda: 80; t0 = T.now; told(e); b = parts(e), begins(e)[0] - t0
check(a == ["full"] and b[0] == ["low"] and abs(b[1]) <= 0.1, "exactly --cool degrees are cool, exactly --hot-cool not too hot", (a, b))
with ours():
    e = a_board(lambda t: 70); calls = []; real, dump = serve.put_limits, json.dump; serve.put_limits = lambda x: calls.append((max(x.values()) == LOW * 1000, os.path.exists(MARK))) or real(x)
    json.dump = lambda what, f: calls.append(("dump", os.path.exists(MARK))) or dump(what, f); told(e); serve.put_limits, json.dump = real, dump
check(calls == [("dump", False), (True, True), (False, True)], "the mark is whole before they are lowered, and there until they are back", calls)
with ours():
    e = a_board(lambda t: 70); a = e.answer("x" * 9000, 5); [next(a) for _ in range(3)]; b = e.answer("y" * 9000, 5); [next(b) for _ in range(3)]; a.close(); c = limits(); b.close(); d = limits()
check((c, d) == (LOWERED, FULL), "an answer that ends puts back nothing that a later one has lowered", (c, d))
with ours():
    e = a_board(lambda t: 70); e.steps = ("cut",); e.words = 1; e.on_part = lambda k: k or e.beside.update({7: serve.Going()}); it = e.answer("x" * 9000, 5); n = [ev[0] for ev in it]; a = limits(), T.timers
check(parts(e) == ["low", "low"] and a == (FULL, []), "a last part beside others, not lowered for it: at the end they are back", (e.seen, n, a))
with ours():
    e = a_board(lambda t: 70); e.steps = ("cut",); back = []; e.on_part = lambda k: k and [T.timers.append(t := Timer(0, lambda: back.append(limits()))) or setattr(t, "at", T.now + s) for s in (179, 181)] and setattr(e, "read_s", 1000)
    told(e)
check(back == [LOWERED, FULL] and parts(e) == ["low"] * 2, "an engine that hangs in the second part: the same three minutes", (back, e.seen))
with ours():
    e = a_board(lambda t: 70); start = Timer.start
    def none(self): raise RuntimeError("can't start new thread")
    Timer.start = none; a = e.clock.lower(), limits(), os.path.exists(MARK); Timer.start = start; n = e.clock.lower(); b = limits(); Timer.start = none; e.clock.back(n, 60); d = limits(), os.path.exists(MARK); Timer.start = start
check(a == (0, FULL, False) and b == LOWERED and d == (FULL, False), "no thread for the timer: they are not lowered, or put back at once", (a, b, d))
with ours():
    e = a_board(lambda t: 70); e.stuck, r = False, []; e.failed = lambda s: r.append(e.clock.lower()) or False; real = os._exit; os._exit = lambda rc: r.append((rc, limits(), e.clock.lower(), limits()))
    serve.lost(e, "gone"); os._exit = real
check(r == [1, (1, FULL, 0, FULL)], "the engine is gone: what another request lowers meanwhile is back too, and nobody lowers them after that", r)
with ours():
    put(MARK, json.dumps({"policy6": 2352000})); asked("policy6", LOW * 1000); os.chmod(os.path.join(CPU, "policy6", "scaling_max_freq"), 0o444); a = serve.restore_clock(), os.path.exists(MARK); os.chmod(os.path.join(CPU, "policy6", "scaling_max_freq"), 0o644); b = serve.restore_clock(), limits(), os.path.exists(MARK)
check(a == (None, True) and b[0] and b[1:] == (FULL, False), "what cannot be put back keeps its mark", (a, b))
with ours():
    e = a_board(lambda t: 72); e.words, e.talks, e.waiting, e.row_bytes, e.state_bytes = 0, 3, 0, 1, 1; ends = []; e.save = lambda text, part, most: ("end", dict(prompt_tokens=9000)) if len(e.seen) >= 2 else ("error", serve.NOT_THERE, 9000)
    d = object.__new__(serve.Documents); d.folder = os.path.join(F, "docs"); os.makedirs(d.folder, exist_ok=True)
    class Once:
        def acquire(self, *k, **kk): return True
        def release(self): ends.append(limits())
    e.on_part = lambda k: k or setattr(e, "waiting", 1); real = serve.has_left; serve.has_left = lambda client: T.now >= 20
    d.engine, d.lock, d.turn, d.known, d.making, d.most, d.spare, d.mine = e, threading.Lock(), Once(), {}, set(), 1 << 40, 0, os.open(d.folder, os.O_RDONLY)
    try: d.keep("x" * 9000, client=1); a = None
    except serve.NotKept as x: a = x.args[0], limits(), T.timers
    serve.has_left = real; os.close(d.mine)
check(ends == [FULL] and a == (499, FULL, []) and parts(e) == ["low"], "a document whose client leaves while it lets others go first: they are back before the next one has its turn", (ends, a, e.seen))
fresh(); serve.LOOK_S, real = 0, serve.hottest; serve.hottest = lambda: 60; c = serve.Clock(LOW, 80); a = c.lower()         # (the system's own time and threads)
with c.lock:
    c.later(0); time.sleep(0.1); c.later(100)           # (the first one's thread waits for the lock)
time.sleep(0.1); b = limits(); c.close(); d = limits(), c.lower(), limits(); c.mine.close(); serve.hottest = real; serve.LOOK_S = 60
check((a, b, d) == (1, LOWERED, (FULL, 0, FULL)), "a timer that is called off while it waits for its turn does nothing", (a, b, d))
with ours():
    put(MARK, "nonsense"); [put(os.path.join(CPU, p, "scaling_max_freq"), k) for p, k in LOWERED.items()]; a = serve.restore_clock(), limits(), os.path.exists(MARK), serve.restore_clock()
check(len(a[0]) == 3 and a[1:] == (FULL, False, {}), "a mark that cannot be read: the clocks' own maximum; none: nothing to do", a)


# ---- servers
class Server:
    def __init__(self, serve=PATH, args=("--hot-clock", str(LOW), "--hot-clock-off", OFF), cool="66", back=60, more="", before=None, look=60, **env):
        self.log = os.path.join(F, "log"); open(self.log, "w").close(); self.err = os.path.join(F, "err"); open(self.err, "w").close()
        open(os.path.join(F, "model"), "wb").write(struct.pack("<4sI", b"ASML", 7) + b"\0" * 4088)
        eng, mod = os.path.join(F, "engine"), os.path.join(F, "server.py")
        open(eng, "w").write(f"#!/bin/sh\nexec {sys.executable} {os.path.abspath(__file__)} --engine\n"); os.chmod(eng, 0o755)
        open(mod, "w").write(f"import sys\nsys.dont_write_bytecode = True\nsys.path.insert(0, {F!r})\nimport importlib.util\ns = importlib.util.spec_from_file_location('serve', {serve!r})\n"
                             f"serve = importlib.util.module_from_spec(s)\ns.loader.exec_module(serve)\nserve.CPUFREQ, serve.THERMAL, serve.HOT_MARK, serve.HOT_BACK_S = {CPU!r}, {ZONES!r}, {MARK!r}, {back}\nserve.LOOK_S = {look}\n{more}\nserve.main()\n")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]
        self.argv = [sys.executable, mod, "--engine", eng, "--model", os.path.join(F, "model"), "--name", "qwen4", "--talks", "3", "--port", str(self.port), *(["--cool", cool] if cool else []), *args]
        self.p = subprocess.Popen(self.argv, stderr=open(self.err, "a"), preexec_fn=before, env=dict(os.environ, FAKE_LOG=self.log, FAKE_LIMIT=os.path.join(CPU, "policy4", "scaling_max_freq"),
                                                                                  **dict({"FAKE_READ": "0.3", "FAKE_WORD": "0.05"}, **env)))
        atexit.register(self.p.kill)
        for _ in range(600):
            if self.p.poll() is not None:
                return
            try: self.ask("GET", "/health"); return
            except OSError: time.sleep(0.05)
        sys.exit("the server does not answer")

    def ask(self, how, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15); c.request(how, path, body and json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse(); b = r.read(); c.close()
        return r.status, json.loads(b)

    def chat(self, text="Привет", words=5): return self.ask("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": words})

    def stream(self, text, words):
        x = socket.create_connection(("127.0.0.1", self.port)); b = json.dumps({"messages": [{"role": "user", "content": text}], "max_tokens": words, "stream": True}).encode()
        x.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n" % len(b) + b)
        return x

    def leaves(self, text, words, after):
        with self.stream(text, words):
            time.sleep(after)

    def lines(self): return open(self.log).read().splitlines()
    def told(self): return open(self.err).read()
    def ends(self, s=signal.SIGTERM): self.p.send_signal(s); self.p.wait(30)


def soon(what, s=5):
    t0 = time.monotonic()
    while not (r := what()) and time.monotonic() - t0 < s:
        time.sleep(0.02)
    return r


def quiet(): return limits() == FULL and not os.path.exists(MARK)


def Started(**k):
    """A server that began on a cool board, which is hot now."""
    s = Server(**k); hot(78)
    return s


def hot(c): put(os.path.join(ZONES, "thermal_zone0", "temp"), int(c * 1000))


big = "Длинный текст о станках. " * 200
fresh(); s = Started(back=0.4)
c, r = s.chat(big, 12); x = s.lines()
check(c == 200 and [l for l in x if l.startswith("part")] == ["part %d" % (LOW * 1000)] * len([l for l in x if l.startswith("part")]) and len(x) > 14 and quiet(), "a long text on a hot board: every part at the lower clocks", x)
check(x[-12] == "word %d" % (LOW * 1000) and x[-1] == "word %d" % FULL["policy4"], "   the answer begins in them and goes on in the full ones", x[-12:])
check(abs(r["timings"]["hot_ms"] - 300 * (len(x) - 12)) < 1 and "s of its reading at %d MHz from 78 C" % LOW in s.told() and "hotter than 66 C the board reads at %d MHz" % LOW in s.told(), "   and what the server says of it", (r["timings"], s.told()))
hot(60); k = len(s.lines()); c, r = s.chat("Коротко"); check(r["timings"]["hot_ms"] == 0 and s.lines()[k] == "part %d" % FULL["policy4"], "a cool board", (r["timings"], s.lines()[k:]))
hot(78); put(OFF, ""); k = len(s.lines()); t = threading.Timer(1, lambda: hot(60)); t.start(); c, r = s.chat("Ещё"); os.unlink(OFF)
check(s.lines()[k] == "part %d" % FULL["policy4"] and r["timings"]["cooled_ms"] > 500, "the switch's file: it waits", (r["timings"], s.lines()[k:]))
hot(78); s.leaves("Уйду в чтении", 5, 0.15); check(soon(quiet, 2), "a client that leaves while it is read", limits())
s.leaves("Уйду в ответе", 60, 0.45); check(soon(quiet, 2), "a client that leaves in the answer", limits()); s.ends(); check(quiet() and s.p.returncode == 0, "the end", s.told())
for name, sig in ("SIGTERM amid a part", signal.SIGTERM), ("Ctrl-C amid a part", signal.SIGINT), ("the terminal is gone amid a part", signal.SIGHUP):
    fresh()
    s = Started(FAKE_READ="1.5")
    with s.stream(big, 5):
        a = soon(lambda: s.lines() == ["part %d" % (LOW * 1000)], 30)
        s.ends(sig)
    check(a and quiet() and s.p.returncode == 0, name, (a, limits(), s.p.returncode, s.told()))
fresh(); s = Started(FAKE_READ="9", FAKE_DEAF="1"); s.leaves(big, 5, 0.3); s.p.send_signal(signal.SIGTERM); time.sleep(0.8); a = limits(); s.p.send_signal(signal.SIGTERM); soon(quiet, 4)
check(a == LOWERED and quiet() and s.lines() == ["part %d" % (LOW * 1000)], "SIGTERM twice: they are back although the engine is still at its part", (a, limits(), s.p.poll(), s.lines(), s.told()))
fresh(); s = Started(FAKE_READ="1", before=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN)); s.p.send_signal(signal.SIGHUP); c, _ = s.chat(big, 3); check(c == 200 and quiet() and s.p.poll() is None, "   but not one that was started to outlive it (nohup)", (c, limits(), s.p.poll())); s.ends()
slow = "put = serve.put_limits\ndef slowly(x):\n    if max(x.values()) > %d: open(%r, 'w').close(); time.sleep(1)\n    return put(x)\nimport time\nserve.put_limits = slowly" % (LOW * 1000, os.path.join(F, "writes"))
fresh(); s = Started(FAKE_READ="9", FAKE_DEAF="1", more=slow); s.leaves(big, 5, 0.3); s.p.send_signal(signal.SIGTERM); time.sleep(0.5); s.p.send_signal(signal.SIGTERM); a = soon(lambda: os.path.exists(os.path.join(F, "writes")), 8); s.p.send_signal(signal.SIGTERM); s.p.send_signal(signal.SIGINT); s.p.wait(30)
check(a and quiet() and "Traceback" not in s.told(), "SIGTERM once more while they are put back changes nothing", (a, limits(), s.told()))
os.unlink(os.path.join(F, "writes")); fresh(); s = Started(FAKE_READ="1.5", more=slow); s.leaves(big, 5, 0.3); s.p.send_signal(signal.SIGTERM); a = soon(lambda: os.path.exists(os.path.join(F, "writes")), 8); s.p.send_signal(signal.SIGTERM); s.p.wait(30)
check(a and quiet() and "Traceback" not in s.told(), "   nor when it is the second one", (a, limits(), s.told()))

@contextlib.contextmanager
def reading():
    """One real client stays connected until the other processes have finished."""
    fresh()
    hold = os.path.join(F, "reading")
    put(hold, "")
    try:
        s = Started(FAKE_HOLD=hold, FAKE_READ="0")
        with s.stream(big, 5):
            if not soon(lambda: s.lines() == ["part %d" % (LOW * 1000)], 30):
                raise AssertionError(("not reading at the lower clocks", s.lines(), s.told()))
            yield s
    finally:
        os.unlink(hold)


with reading() as s:
    a = limits()
    r1 = subprocess.run([sys.executable, s.argv[1], "--restore-clock"], capture_output=True, text=True, timeout=30)
    b = limits(), os.path.exists(MARK)
    F2 = os.path.join(F, "second"); os.makedirs(F2, exist_ok=True); again = lambda: subprocess.run([*s.argv[:s.argv.index("--port") + 1], "1", *s.argv[s.argv.index("--port") + 2:]], capture_output=True, text=True, env=dict(os.environ, FAKE_LOG=os.path.join(F2, "log"), FAKE_LIMIT=os.path.join(CPU, "policy4", "scaling_max_freq"), FAKE_READ="1", FAKE_WORD="1"), timeout=30); r2 = again(); c = limits(), os.path.exists(MARK)
    check(a == LOWERED and r1.returncode == 1 and "a server that runs" in r1.stderr and b == (LOWERED, True) and r2.returncode == 1 and "it puts them back" in r2.stderr and "cannot be put back" in r2.stderr and c == (LOWERED, True), "while a server reads in the lower clocks no other one touches them, nor does --restore-clock", (a, r1, b, r2, c))
a = soon(quiet, 30); r2 = again(); s.ends()
check(a and quiet() and r2.returncode == 1 and "another server has it" in r2.stderr, "   and it puts them back itself; a second server with the key does not start beside it", (limits(), r2))
fresh(); hot(78); put(MARK, json.dumps({"policy4": 2304000, "policy6": 2208000})); asked("policy4", LOW * 1000); asked("policy6", LOW * 1000); s = Server(look=0); a = s.told(); c, r = s.chat(big, 3); x = s.lines()
check("policy4: else 2304, policy6: else 2208" in a and c == 200 and x[0] == "part %d" % (LOW * 1000) and limits() == dict(FULL, policy6=2208000), "a server that begins on a hot board after one that was killed: the mark says what the limits are", (a, x, limits())); s.ends()
fresh(); hot(78); s = Server(look=0); a = "until then nobody knows" in s.told(); k = threading.Timer(1.5, lambda: hot(72)); k.start(); t0 = time.time(); c, r = s.chat(big, 3); x = s.lines(); check(a and c == 200 and time.time() - t0 > 1.9 and x[0] == "part %d" % (LOW * 1000) and quiet(), "a server that began on a hot board has the lower clocks once the limits can be seen", (a, x, s.told())); s.ends()
fresh(); s = Started(FAKE_READ="0.5", FAKE_DIES="1"); s.leaves(big, 5, 1); s.p.wait(60); check(quiet() and s.p.returncode == 1 and "engine gone" in s.told(), "the engine ends amid a part", (limits(), s.p.returncode, s.told()))
with reading() as s:
    s.ends(signal.SIGKILL)
a = limits(), os.path.exists(MARK), os.path.exists(MARK) and os.stat(MARK).st_mode & 0o777
r = subprocess.run([sys.executable, s.argv[1], "--restore-clock"], capture_output=True, text=True); check(a == (LOWERED, True, 0o600) and r.returncode == 0 and quiet() and "put back" in r.stderr, "killed amid a part: --restore-clock puts them back", (a, r, limits()))
r = subprocess.run([sys.executable, s.argv[1], "--restore-clock"], capture_output=True, text=True); check((r.returncode, r.stderr) == (0, "") and quiet(), "   and once more: nothing to do", r)
with reading() as s:
    s.ends(signal.SIGKILL)
a = limits(); hot(60); s = Server(); check(a == LOWERED and quiet() and "put back" in s.told(), "killed amid a part: the next server puts them back", (a, limits(), s.told())); s.ends()
with reading() as s:
    s.ends(signal.SIGKILL)
a = limits(); hot(60); s = Server(args=()); check(a == LOWERED and quiet() and "put back" in s.told() and s.p.poll() is None, "   and by a server without the key", (a, limits(), s.told())); s.ends()
for args, cool, words in ((("--hot-clock", "2017"), "66", "has no clock of 2017 MHz"), (("--hot-clock", "2400"), "66", "no clock goes above 2400 MHz"), (("--hot-clock", str(LOW)), "", "--hot-clock: with --cool"),
                          (("--hot-clock", str(LOW), "--hot-cool", "86"), "66", "from its to 85"), (("--hot-clock", str(LOW), "--hot-cool", "60"), "66", "from its to 85"), (("--hot-clock-off", OFF), "66", "only with --hot-clock")):
    fresh(); s = Server(args=args, cool=cool); check(s.p.poll() not in (None, 0) and words in s.told() and quiet(), "does not start: " + " ".join(args[:4]), (s.p.poll(), s.told()))
    if s.p.poll() is None: s.ends()
fresh(); os.chmod(os.path.join(CPU, "policy6", "scaling_max_freq"), 0o444); s = Server(); check(s.p.poll() == 1 and "Permission denied" in s.told(), "does not start: no right to write", (s.p.poll(), s.told())); os.chmod(os.path.join(CPU, "policy6", "scaling_max_freq"), 0o644)
if len(sys.argv) > 2:
    both = []
    for path in os.path.abspath(sys.argv[2]), PATH:
        fresh(); hot(60); s = Server(path, args=()); a = [s.chat(big, 5), s.chat("Коротко", 3)]; s.ends()
        both.append(re.sub(r"127.0.0.1:\d+|\d+\.\d+|chatcmpl-\w+|\b\d+ ms|\"?created\"?: \d+|'created': \d+", "#", repr((a, s.told()))))
    check(both[0] == both[1], "without the key: the log and the answers are those of the server before", next(((i, both[0][max(i - 80, 0):i + 80], both[1][max(i - 80, 0):i + 80]) for i in range(min(map(len, both))) if both[0][i] != both[1][i]), list(map(len, both))))
print("CLOCK_DONE wrong", wrong)
sys.exit(bool(wrong))
