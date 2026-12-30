#!/usr/bin/env python3
"""serve_visitors.py [serve.py]: what one visitor of scripts/serve.py can do to the others, over HTTP, with the server as it
is run for several of them (--talks 6 --together 4 --cool --cool-beside --docs --fixed-draw). The engine is a stand-in (this
file, run by serve.py) that keeps talks in numbered places, takes them for new texts when it has no free one, and answers
beside others (JOIN, the frames of an answer that begins and of whose a frame is, the stop of one by its number).

Every answer of the stand-in says whose it is and of what: its first word is the mark of the question (the last [...] of
the text), its second the first 16 hex digits of the SHA-256 of all that the engine has of the talk before the answer, be it
from the request or from what it kept. So an answer that goes on from a state that is not that of its own text is seen.

The cases: a visitor that sends a byte after its request and leaves; one whose connection has a number that select() does
not take; one that reads nothing, or a little now and then, of a stream while another waits for the turn; a list of stop
strings that takes longer than the engine; tool results by the thousand; bodies whose two lengths differ; a line of the log
written by a client; connections by the hundred, slow ones, and what the server still does beside them."""
import collections, concurrent.futures, contextlib, hashlib, http.client, importlib.util, json, os, re, resource, select
import shutil, signal, socket, struct, subprocess, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
READY, END, ERROR, BEGINS, OF = 0xFFFFFFFC, 0xFFFFFFFF, 0xFFFFFFFE, 0xFFFFFFFA, 0xFFFFFFFB
KEEP, DRAW, TYPING, TALK, FILE, SAVE, ONE, JOIN = 1 << 13, 1 << 17, 1 << 18, 1 << 19, 1 << 20, 1 << 21, 1 << 22, 1 << 23
NOBODY = 0xFFFFFFFF
ROW, SNAP = 24000, 60 << 20         # the bytes of a token of a chat, and of a snapshot
PIECE = 256                         # tokens of a prompt that are read at once
TOKENS = 12                         # of an answer
LONG = {b"long": 400, b"slow": 400, b"flood": 30000, b"endless": 10 ** 9}
THINK_END = 248069


def engine():
    """The stand-in: `asm-llm --serve` as serve.py sees it. A byte of a prompt is a token, a token of an answer some bytes.
    FAKE_LOG: a line for every request (mark, tokens sent, keep or whole, the settings, the talk's number, why it ended),
    and one for whatever the server may not do: OUT_OF_STEP, REQ_IN_TURN, KEEP_BUSY, X_UNKNOWN. FAKE_TOKEN_S, FAKE_PIECE_S:
    how long a pass of the answers and a part of a prompt take; FAKE_ZONE: the file of the board's temperature, which a
    part of a prompt raises; FAKE_ANSWER: the file with the answer to a mark that begins with "file"."""
    out, log = sys.stdout.buffer, open(os.environ["FAKE_LOG"], "a", buffering=1)
    places = int(sys.argv[sys.argv.index("--talks") + 1]) if "--talks" in sys.argv else 1
    ctx = int(sys.argv[sys.argv.index("-c") + 1]) if "-c" in sys.argv else 4096
    token_s, piece_s = float(os.environ.get("FAKE_TOKEN_S") or 0.01), float(os.environ.get("FAKE_PIECE_S") or 0.02)
    zone, ident = os.environ.get("FAKE_ZONE"), int(os.environ.get("FAKE_IDENT") or 1)
    buf = bytearray()

    def need(n):
        while len(buf) < n:
            c = os.read(0, 1 << 20)
            if not c:
                log.write("left by itself\n")
                sys.exit(0)
            buf.extend(c)

    def take(n):
        need(n)
        b = bytes(buf[:n])
        del buf[:n]
        return b

    def ready():
        return bool(buf) or bool(select.select([0], [], [], 0)[0])

    def peek():
        if not buf and select.select([0], [], [], 0)[0]:
            need(1)
        return bytes(buf[:1])

    def say(b):
        out.write(b)
        out.flush()

    def wrong(what):
        log.write(what + "\n")

    out.write(struct.pack("<8I", READY, 248320, ctx, 0, 0, places << 16 | 26 << 8 | 4, ROW, SNAP)); out.flush()
    talks = collections.OrderedDict()   # by their numbers, the one used last at the end: {"tok": its tokens, "raw": their
    beside = {}                         # bytes, "states": {tokens: bytes} where it has a state, "busy": it is answered}

    class Answer:
        def __init__(self, no, mark, todo, limit, n_prompt, cached, file, gone, how, draw, t_prompt):
            self.no, self.mark, self.todo, self.limit, self.n_prompt, self.cached = no, mark, todo, limit, n_prompt, cached
            self.file, self.gone, self.how, self.draw, self.t_prompt = file, gone, how, draw, t_prompt
            self.sent, self.beside, self.t0 = 0, False, time.monotonic()

    def end(a, why):
        t = talks[a.no]
        t["busy"] = False
        t["states"][len(t["tok"])] = len(t["raw"])
        say((struct.pack("<II", OF, a.no) if a.beside else b"") + struct.pack(
            "<IIIIQQ6I", END, why, a.n_prompt, a.sent, a.t_prompt, int((time.monotonic() - a.t0) * 1e9), a.no << 8 | a.file << 1,
            a.cached, len(talks), sum(len(t["tok"]) for t in talks.values()), sum(len(t["states"]) for t in talks.values()), a.gone))
        if a.beside:
            del beside[a.no]
        log.write("%s %d %s %s %d %d%s\n" % (a.mark.decode(), a.sent, a.how, a.draw.hex() or "none", a.no, why, " beside" if a.beside else ""))

    def error(code, tokens=0, what=""):
        say(struct.pack("<IIII", ERROR, code, tokens, 0))
        log.write("error %d %s\n" % (code, what))

    def begins(a):
        a.beside, beside[a.no] = True, a
        say(struct.pack("<IIII", BEGINS, a.no, a.n_prompt, 0))

    def stop_one():
        no, = struct.unpack("<I", take(4))          # (it waits for the number: the answers stand still meanwhile)
        if no in beside:
            end(beside[no], 3)
        elif no != NOBODY:
            wrong("X_UNKNOWN %d" % no)

    def place(but=None):
        """A place for a new talk -> (its number, how many were given up), or None"""
        free = [k for k in range(1, places + 1) if k not in talks]
        if free:
            return free[0], 0
        old = [k for k, t in talks.items() if not t["busy"] and k != but]
        if not old:
            return None
        del talks[old[0]]
        return old[0], 1

    def request():
        """A request that has its turn -> its answer, or None when it is over or goes on beside the others"""
        n, limit, flags = struct.unpack("<III", take(12))
        draw = take(32) if flags & DRAW else b""
        data, path, most, did, gone = take(n), None, 0, 0, 0
        t_start = time.monotonic()
        if n > 8 << 20:
            return error(3, 0, "too long")
        if flags & FILE:
            k, = struct.unpack("<I", data[:4])
            path, data = os.fsdecode(data[4:4 + k - 1]), data[4 + k:]
        if flags & ONE:
            most, = struct.unpack("<I", data[:4])
            data = data[4:]
        if flags & SAVE:
            code = 0 if any(t["raw"][:len(data)] == data and len(data) in t["states"].values() for t in talks.values()) else 4
            file = struct.pack("<8s5Q", b"ASMTALK1", ident, len(data), 0, 1, 0) + b"\0" * 976 + b"\0" * 3072 + data + b"data"
            if not code and limit and len(file) > limit << 20:
                code = 7
            if code:
                return error(code, len(data), "save")
            with open(path, "r+b") as f:
                f.write(file)
            log.write("save %d\n" % len(data))
            return say(struct.pack("<IIIIQQ6I", END, 5, len(data), 0, 10 ** 6, 0, 0, len(data), 0, 0, 0, 0))
        if flags & KEEP:
            kept, no = struct.unpack("<II", data[:8])
            data, t = data[8:], talks.get(no)
            if not flags & TALK or t is None or kept > len(t["tok"]):
                return error(4, 0, "gone")
            front, how = t["tok"][:kept], "keep"
            if t["busy"]:                           # (the server names a talk whose answer is under way)
                wrong("KEEP_BUSY %d" % no)
                at = place()
                if not at:
                    return error(8, 0, "no room")
                no, gone = at
        else:
            best, no, front, how = 0, 0, [], "whole"
            for k, t in talks.items():
                for tokens, size in t["states"].items():
                    if best < tokens and size <= len(data) and t["raw"][:size] == data[:size]:
                        best, no, front = tokens, k, t["tok"][:tokens]
            data = data[len(b"".join(front)):]
            if path:
                did = 3
                with contextlib.suppress(OSError, struct.error):
                    with open(path, "rb") as f:
                        b = f.read()
                    magic, idn, k = struct.unpack("<8sQQ", b[:24])
                    whole = b"".join(front) + data
                    if magic == b"ASMTALK1" and idn == ident and k < len(whole):
                        if k <= len(b"".join(front)):
                            did = 2
                        elif whole[:k] == b[4096:4096 + k] and b[4096 + k:] == b"data":
                            did, no, front, data = 1, 0, [whole[i:i + 1] for i in range(k)], whole[k:]
            if not no or talks[no]["busy"] or len(front) != len(talks[no]["tok"]):
                at = place(no)
                if not at:
                    return error(8, 0, "no room")
                no, gone = at
        kept = len(front)
        total = kept + len(data)
        if not total:
            return error(1)
        if total >= ctx:
            return error(2, total, "does not fit")
        to = kept + most if most and total - kept > most + most // 8 else total
        ran, why, join = kept, 0, bool(flags & JOIN)
        while ran < total and not why:
            ran = min(ran + PIECE, to)
            time.sleep(piece_s)
            if zone:
                heat(zone, +4)
            while peek() in (b"S", b"J", b"X"):
                c = take(1)
                if c == b"S":
                    why = 4 if ran < total else 0
                elif c == b"J":
                    join = True
                else:
                    stop_one()
            if ran == to < total:
                why = 4
        tok = front + [data[i:i + 1] for i in range(ran - kept)]
        raw = b"".join(tok)
        states = {ran: len(raw)}
        if kept:
            states[kept] = len(b"".join(front))
        first = raw.find(b"<|im_start|>user")
        if first >= 64 and b"<|im_start|>assistant" not in raw[:first]:      # (a state before the first question of a user)
            states[first] = first
        talks.pop(no, None)
        talks[no] = {"tok": tok, "raw": bytearray(raw), "states": states, "busy": False}
        mark = (re.findall(rb"\[([a-z0-9-]+)\]", raw) or [b"none"])[-1]
        a = Answer(no, mark, collections.deque(), limit or 10 ** 9, ran, kept, did, gone, how, draw, int((time.monotonic() - t_start) * 1e9))
        if why or flags & TYPING:
            a.how += " typed" if flags & TYPING else ""
            return end(a, why or 1)
        digest = hashlib.sha256(raw).hexdigest()[:16].encode()
        count = LONG.get(mark.split(b"-")[0], TOKENS)
        if mark.startswith(b"file"):
            with open(os.environ["FAKE_ANSWER"], "rb") as f:
                b = f.read()
            a.todo.extend((1000, b[i:i + 7]) for i in range(0, len(b), 7))
        else:
            if raw.endswith(b"<think>"):
                a.todo.extend([(900, b"r"), (901, b" " + mark), (THINK_END, b"</think>")])
            word = b" " + (b"word" * 256 if mark.startswith(b"flood") else mark)
            a.todo.extend([(1000, mark), (1001, b" " + digest)])
            a.count = count - 2
            a.word = word
        talks[no]["busy"] = True
        if join:
            return begins(a)
        return a

    def passes(a):
        """A token of an answer -> whether it goes on"""
        if a.todo:
            tid, b = a.todo.popleft()
        elif getattr(a, "count", 0) > 0:
            tid, b, a.count = 1002, a.word, a.count - 1
        else:
            end(a, 0)
            return False
        say((struct.pack("<II", OF, a.no) if a.beside else b"") + struct.pack("<II", tid, len(b)) + b)
        a.sent += 1
        t = talks[a.no]
        t["tok"].append(b)
        t["raw"] += b
        if a.sent >= a.limit:
            end(a, 1)
            return False
        return True

    turn = None
    while True:
        if not turn and not beside:
            need(1)
        while ready():
            c = take(1)
            if c == b"S":
                if turn:
                    end(turn, 3)
                    turn = None
            elif c == b"J":
                if turn:
                    begins(turn)
                    turn = None
            elif c == b"X":
                stop_one()
            elif c == b"R":
                if take(3) != b"EQ1":
                    wrong("OUT_OF_STEP")
                    sys.exit(1)
                if turn:
                    wrong("REQ_IN_TURN")
                    sys.exit(1)
                turn = request()
        fast = True
        for a in ([turn] if turn else []) + list(beside.values()):
            fast = fast and a.mark.startswith(b"flood")
            if not passes(a) and a is turn:
                turn = None
        if not fast:
            time.sleep(token_s * (20 if any(a.mark.startswith(b"slow") for a in [turn] + list(beside.values()) if a) else 1))


def heat(zone, by, least=40, most=120):
    """The temperature of the stand-in's board changes by so many degrees (nobody reads half a number)."""
    with contextlib.suppress(OSError, ValueError):
        with open(zone) as f:
            t = int(f.read()) / 1000
        new = "%s.%d.%d" % (zone, os.getpid(), threading.get_ident())
        with open(new, "w") as f:
            f.write("%d\n" % (min(max(t + by, least), most) * 1000))
        os.replace(new, zone)


COMMAND = ["--npu", "--ctx", "65536", "--talks", "6", "--together", "4", "--mtp", "mtp.bin", "--mtp-draft", "3", "--mtp-gate", "0.65",
           "--keep-script", "2.5", "--fixed-draw", "--cool", "66", "--cool-beside", "76"]      # as the server is run


class Server:
    """serve.py as it is run for its visitors, with this file's stand-in for the engine, in a folder of its own.
    client_s: CLIENT_S of the server (60 s as it is); cools: the board cools down by itself; more: lines of Python that
    are run in the server before its main(); files: the most open files of the process."""

    def __init__(self, serve, args=COMMAND, docs=True, client_s=None, cools=True, more="", files=None, host="127.0.0.1", **env):
        self.dir = d = tempfile.mkdtemp(prefix="serve_visitors.")
        with open(d + "/model", "wb") as f:
            f.write(struct.pack("<4sI", b"ASML", 7) + b"\0" * 4088)
        with open(d + "/engine", "w") as f:
            f.write("#!/bin/sh\nexec %s %s engine \"$@\"\n" % (sys.executable, os.path.abspath(__file__)))
        os.chmod(d + "/engine", 0o755)
        self.zone = d + "/zones/thermal_zone0/temp"
        os.makedirs(os.path.dirname(self.zone))
        with open(self.zone, "w") as f:
            f.write("50000\n")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log, self.err_path = d + "/log", d + "/err"
        open(self.log, "w").close()
        self.err = open(self.err_path, "w")
        code = "import sys; sys.dont_write_bytecode = True; sys.argv[0] = %r; sys.path.insert(0, %r); import serve\nserve.THERMAL = %r\n" % (
            serve, os.path.dirname(serve), d + "/zones")
        if client_s:
            code += "serve.CLIENT_S = serve.Handler.timeout = %r\n" % client_s
        limit = (lambda: resource.setrlimit(resource.RLIMIT_NOFILE, (files, files))) if files else None
        self.p = subprocess.Popen([sys.executable, "-c", code + more + "\nserve.main()", "--engine", d + "/engine", "--model", d + "/model",
                                   "--host", host, "--port", str(self.port), *args, *(["--docs", d + "/docs"] if docs else [])],
                                  stderr=self.err, cwd=d, preexec_fn=limit,
                                  env=dict(os.environ, FAKE_LOG=self.log, FAKE_ZONE=self.zone, **{k: str(v) for k, v in env.items()}))
        self.over = threading.Event()
        if cools:
            threading.Thread(target=self.cools, daemon=True).start()
        for _ in range(200):
            try:
                socket.create_connection(("127.0.0.1", self.port), 1).close()
                return
            except OSError:
                time.sleep(0.05)
        sys.exit("serve_visitors: the server has not started: %s" % open(self.err_path).read()[-400:])

    def cools(self):
        while not self.over.wait(0.05):
            heat(self.zone, -2, 50)

    def lines(self):
        with open(self.log) as f:
            return f.read().splitlines()

    def said(self):
        """What the server has written to its log."""
        self.err.flush()
        with open(self.err_path, errors="replace") as f:
            return f.read()

    def state(self):
        """The server's threads and open files."""
        return len(os.listdir("/proc/%d/task" % self.p.pid)), len(os.listdir("/proc/%d/fd" % self.p.pid))

    def post(self, body, path="/v1/chat/completions", headers={}, timeout=60, how="POST"):
        """-> (status, the answer's JSON or its text)"""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request(how, path, body if body is None or isinstance(body, (bytes, str)) else json.dumps(body), dict({"Content-Type": "application/json"}, **headers))
            r = c.getresponse()
            b = r.read()
        finally:
            c.close()
        with contextlib.suppress(ValueError):
            return r.status, json.loads(b)
        return r.status, b.decode("utf-8", "replace")

    def health(self, timeout=10):
        return self.post(None, "/health", how="GET", timeout=timeout)[1]

    def ask(self, mark, turns=(), stream=False, timeout=60, **more):
        """-> the words of the answer to a question with this mark after these turns ([question, answer], ...), or what
        went wrong; the whole of what came as .whole of the result"""
        messages = [m for q, a in turns for m in ({"role": "user", "content": q}, {"role": "assistant", "content": a})]
        messages.append({"role": "user", "content": "[%s]" % mark})
        try:
            status, r = self.post(dict({"messages": messages, "stream": stream}, **more), timeout=timeout)
        except (OSError, http.client.HTTPException) as e:
            return "no answer: %r" % e
        if status != 200:
            return "%d %s" % (status, r)
        if stream:
            return "".join(json.loads(l[6:])["choices"][0]["delta"].get("content") or "" for l in r.split("\n") if l.startswith("data: {"))
        return r["choices"][0]["message"]["content"] or ""

    def raw(self, data, wait=1.0):
        """What comes back for these bytes until the server closes, or says nothing for a while."""
        with socket.create_connection(("127.0.0.1", self.port)) as x:
            x.sendall(data)
            x.settimeout(wait)
            r = b""
            with contextlib.suppress(OSError):
                while c := x.recv(65536):
                    r += c
        return r

    def close(self, keep=False):
        self.over.set()
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGTERM)
            try:
                self.p.wait(15)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        self.err.close()
        if not keep:
            shutil.rmtree(self.dir, ignore_errors=True)


def template(serve):
    """serve.py as a module, for the text that it makes of a chat."""
    spec = importlib.util.spec_from_file_location("serve_as_module", serve)
    m = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(m)
    return m


def expected(module, mark, turns=()):
    """The first two words of the right answer to Server.ask(mark, turns)."""
    messages = [m for q, a in turns for m in ({"role": "user", "content": q}, {"role": "assistant", "content": a})]
    text = module.chat_prompt_q4(messages + [{"role": "user", "content": "[%s]" % mark}], "off")
    return "%s %s" % (mark, hashlib.sha256(text.encode()).hexdigest()[:16])


def request_bytes(body, path="/v1/chat/completions", more=b""):
    b = body if isinstance(body, bytes) else json.dumps(body).encode()
    return b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n%sContent-Length: %d\r\n\r\n" % (path.encode(), more, len(b)) + b


def flood(s, n, most_s=60):
    """Connections that each send a byte of a request now and then, made by many at once, until the server has n open
    files or as many were made -> those that were made"""
    out, lock, over = [], threading.Lock(), threading.Event()

    def some():
        while not over.is_set():
            try:
                x = socket.create_connection(("127.0.0.1", s.port), 10)
                x.sendall(b"G")
            except OSError:
                continue
            with lock:
                out.append(x)
    ths = [threading.Thread(target=some, daemon=True) for _ in range(64)]
    t = time.time()
    [x.start() for x in ths]
    while time.time() - t < most_s and s.state()[1] < n and len(out) < n + 300:
        time.sleep(0.2)
    over.set()
    time.sleep(0.3)
    return out


def sent_of(s, mark, wait=8):
    """How many tokens the engine sent for the question with this mark, once it has ended."""
    t = time.time()
    while time.time() - t < wait:
        got = [int(l.split()[1]) for l in s.lines() if l.startswith(mark + " ")]
        if got:
            return got[0]
        time.sleep(0.1)
    return None


def test_plain(serve, module):
    """Ordinary visitors: every answer is of its own question, and of its own text."""
    s = Server(serve)
    a = s.ask("one")
    b = s.ask("two", [("[one]", a)])
    c = s.ask("three", [("[one]", a), ("[two]", b)], stream=True)
    check(a.startswith(expected(module, "one")) and b.startswith(expected(module, "two", [("[one]", a)])) and
          c.startswith(expected(module, "three", [("[one]", a), ("[two]", b)])), "a chat that goes on", (a, b, c))
    got = {}
    ths = [threading.Thread(target=lambda k=k: got.update({k: s.ask("long-%d" % k, stream=k % 2 == 0)})) for k in range(7)]
    [t.start() for t in ths]; [t.join() for t in ths]
    check(all(got[k].startswith(expected(module, "long-%d" % k)) and got[k].count("long") == 399 for k in range(7)), "seven long answers at once, four beside each other", got)
    check(not [l for l in s.lines() if l.split()[0] in ("OUT_OF_STEP", "REQ_IN_TURN", "KEEP_BUSY", "X_UNKNOWN")] and "Traceback" not in s.said(), "the engine got nothing that it may not get")
    s.close()


def test_left(serve, module):
    """A visitor that leaves is seen, also behind a byte that it sent after its request, and on a socket from 1024 on."""
    s = Server(serve)
    for name, extra in (("fin", b""), ("bytefin", b"\n")):
        x = socket.create_connection(("127.0.0.1", s.port))
        x.sendall(request_bytes({"messages": [{"role": "user", "content": "[long-%s]" % name}]}))
        time.sleep(0.25)
        x.sendall(extra)
        time.sleep(0.25)
        x.close()
        sent = sent_of(s, "long-" + name)
        check(sent is not None and sent < 200, "left %s: the engine stops (%s of 400 tokens)" % ("after one more byte" if extra else "at once", sent))
    for k in range(4):                  # four answers without an end, whose senders are gone, and no connection of theirs is open
        x = socket.create_connection(("127.0.0.1", s.port))
        x.sendall(request_bytes({"messages": [{"role": "user", "content": "[endless-%d]" % k}]}))
        time.sleep(0.3); x.sendall(b"\n"); time.sleep(0.1); x.close()
    t = time.time()
    a = s.ask("after-gone", timeout=15)
    check(a.startswith(expected(module, "after-gone")), "four that asked for answers without an end and left: the next visitor has its answer (%.1f s)" % (time.time() - t), a)
    s.close()
    resource.setrlimit(resource.RLIMIT_NOFILE, (4096, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
    held = []
    while not held or held[-1][0].fileno() < 1030:
        held.append(socket.socketpair())
    here, there = held[-1]
    try:
        first = module.has_left(here)
        there.send(b"x"); there.close()
        check(first is False and module.has_left(here) is True, "a socket with the number %d: there, and gone behind a byte" % here.fileno())
    except ValueError as e:
        check(False, "a socket with the number %d" % here.fileno(), e)
    [x.close() for pair in held for x in pair if x is not there]


def test_clients(serve, module):
    """A thousand connections: the server keeps files for its own work, among them the board's temperature."""
    s = Server(serve, files=1024, cools=False)
    first = socket.create_connection(("127.0.0.1", s.port))
    base = s.state()
    idle = flood(s, 1020)
    files = s.state()[1]
    check(files < 400, "%d connections were made: the server has %d open files of 1024" % (len(idle), files))
    heat(s.zone, +70)                   # 120 degrees, and --cool 66
    first.sendall(request_bytes({"messages": [{"role": "user", "content": "[hot]"}]}))
    first.settimeout(3)
    try:
        got = first.recv(65536)
    except OSError:
        got = b""
    check(b"hot" not in got, "on a board of 120 degrees no answer begins, with all these connections either", got[:200])
    heat(s.zone, -70)
    first.settimeout(20)
    with contextlib.suppress(OSError):
        while b"hot" not in got:
            c = first.recv(65536)
            if not c:
                break
            got += c
    check(expected(module, "hot").encode() in got, "and when it has cooled down, the answer comes", got[:200])
    [x.close() for x in idle]
    first.close()
    before, zones = module.THERMAL, tempfile.mkdtemp(prefix="serve_visitors.")
    try:
        module.THERMAL = zones
        os.mkdir(zones + "/thermal_zone0")
        none = module.hottest()
        with open(zones + "/thermal_zone0/temp", "w") as f:
            f.write("61000\n")
        warm = module.hottest()
        os.unlink(zones + "/thermal_zone0/temp")
        if hasattr(module, "HOT_UNKNOWN"):
            check((none, warm) == (0, 61) and module.hottest() > 200, "a sensor that could be read and cannot be any more: the board counts as hot", (none, warm, module.hottest()))
    finally:
        module.THERMAL = before
        shutil.rmtree(zones)
    time.sleep(1.5)
    a = s.ask("after-flood", timeout=20)
    time.sleep(1)
    check(a.startswith(expected(module, "after-flood")) and s.state()[0] <= base[0] and s.state()[1] <= base[1], "after they left: an answer, and threads and files as before (%s, before %s)" % (s.state(), base), a)
    s.close()


def test_drip(serve, module):
    """Requests that come a byte at a time: each of them has the connection's timeout for all of it, its body too."""
    s = Server(serve, client_s=3)
    head = [socket.create_connection(("127.0.0.1", s.port)) for _ in range(module.CLIENTS_MOST)]
    for x in head:
        x.sendall(b"GET /health HTTP/1.1\r\nX: ")
    full = s.ask("beside-drip", timeout=10)
    t0, closed = time.time(), 0
    while time.time() - t0 < 5:             # a byte every half second: no read of the server waits for long
        for x in head:
            with contextlib.suppress(OSError):
                x.send(b"a")
        time.sleep(0.5)
    a = s.ask("after-drip", timeout=10)
    for x in head:
        x.settimeout(0.2)
        try:
            closed += not x.recv(65536)
        except socket.timeout:
            pass
        except OSError:
            closed += 1
        x.close()
    check("503" in full or "too many" in full, "all connections taken by requests that do not end: the next visitor is told so", full[:120])
    check(a.startswith(expected(module, "after-drip")) and closed == len(head), "after CLIENT_S they are gone, all %d, and the next visitor has its answer" % closed, a[:120])
    body = socket.create_connection(("127.0.0.1", s.port))
    body.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 400\r\n\r\n{")
    t0, gone = time.time(), None
    while time.time() - t0 < 8 and gone is None:
        try:
            body.send(b" ")
            body.settimeout(0.5)
            if not body.recv(65536):
                gone = time.time() - t0
        except socket.timeout:
            pass
        except OSError:
            gone = time.time() - t0
    body.close()
    check(gone is not None and gone < 6, "a body that comes a byte at a time: its connection is closed after CLIENT_S (%s s)" % (gone and round(gone, 1)))
    whole = s.ask("whole-drip", timeout=10)
    check(whole.startswith(expected(module, "whole-drip")), "and a request that comes at once is answered as before", whole[:120])
    s.close()


def slow_reader(s, mark, takes=None):
    """A stream whose reader takes nothing, or takes = (bytes, every so many seconds) -> the socket, and how to end it"""
    x = socket.socket()
    x.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    x.connect(("127.0.0.1", s.port))
    x.sendall(request_bytes({"messages": [{"role": "user", "content": "[%s]" % mark}], "stream": True}))
    over = threading.Event()

    def run():
        while takes and not over.wait(takes[1]):
            with contextlib.suppress(OSError):
                x.recv(takes[0])
    threading.Thread(target=run, daemon=True).start()
    return x, over


def test_turn(serve, module):
    """A visitor that does not read its stream, or a little now and then, while another one comes."""
    for takes in (None, (4096, 1.5)):
        s = Server(serve, client_s=5)
        x, over = slow_reader(s, "flood-slow", takes)
        time.sleep(1)
        t = time.time()
        a = s.ask("beside-slow", timeout=20)
        t = time.time() - t
        check(a.startswith(expected(module, "beside-slow")) and t < 2, "a reader that takes %s: the next visitor waits %.1f s for its answer" % (
            "%d bytes every %.1f s" % takes if takes else "nothing", t), a)
        over.set(); x.close(); s.close()


def test_slow(serve, module):
    """The same where answers take turns (no --together): the reader's time is CLIENT_S in all."""
    s = Server(serve, args=["--ctx", "65536", "--talks", "6", "--fixed-draw"], client_s=3)
    base = s.state()
    x, over = slow_reader(s, "flood-turns", (4096, 1.5))
    time.sleep(1)
    t = time.time()
    a = s.ask("after-slow", timeout=20)
    t = time.time() - t
    check(a.startswith(expected(module, "after-slow")) and t < 8, "a reader that takes 4096 bytes every 1.5 s, CLIENT_S 3: the next visitor waits %.1f s" % t, a)
    for i in range(16):
        if s.state()[0] <= base[0]:
            break
        time.sleep(0.5)
    check(s.state()[0] <= base[0], "and its thread is gone within 8 s", s.state())
    over.set(); x.close(); s.close()


def test_stops(serve, module):
    """Stop strings by the ten thousand."""
    s = Server(serve)
    body = json.dumps({"messages": [{"role": "user", "content": "[long-stops]"}], "stream": True, "stop": ["z" * 100000] + ["q%x" % i for i in range(50000)]})
    got = {}
    th = threading.Thread(target=lambda: got.update(a=s.post(body, timeout=300)))
    th.start()
    time.sleep(1.5)
    t = time.time()
    a = s.ask("beside-stops", timeout=300)
    t = time.time() - t
    th.join()
    check(got["a"][0] == 400 and "stop" in str(got["a"][1]), "50,001 stop strings in %d KB are refused" % (len(body) >> 10), (got["a"][0], str(got["a"][1])[:100]))
    check(a.startswith(expected(module, "beside-stops")) and t < 2, "and the next visitor waits %.1f s" % t, a)
    a = s.ask("long-cut", stop=["x" * 256] * 15 + [" long-cut long-cut long-cut"])
    check(a == expected(module, "long-cut"), "sixteen of 256 characters are taken, and work", a)
    s.close()


def test_tools(serve, module):
    """An answer with thousands of calls and as many results that name none of them."""
    calls = [{"id": i} for i in range(37000)]
    messages = [{"role": "user", "content": "?"}, {"role": "assistant", "tool_calls": calls}] + [{"role": "tool", "tool_call_id": "x"}] * 15000
    t = time.time()
    module.in_call_order(messages)
    t = time.time() - t
    check(t < 1, "37,000 calls and 15,000 results (1 MiB as JSON) are put in order in %.2f s" % t)
    import random
    r = random.Random(3)

    def old(messages):                  # (as it was)
        out, run, ids = [], [], []
        for m in messages + [None]:
            if m is not None and m.get("role") == "tool":
                cid = m.get("tool_call_id")
                run.append((ids.index(str(cid)) if cid is not None and str(cid) in ids else None, m))
                continue
            if all(at is not None for at, _ in run):
                run.sort(key=lambda x: x[0])
            out += [x[1] for x in run]
            run = []
            if m is not None:
                if m.get("role") == "assistant":
                    ids = [str(c["id"]) for c in m.get("tool_calls") or [] if isinstance(c, dict) and c.get("id") is not None]
                out.append(m)
        return out
    same = True
    for _ in range(3000):
        ms = []
        for _ in range(r.randrange(1, 12)):
            k = r.random()
            ms.append({"role": "tool", "tool_call_id": r.choice(["a", "b", "c", 1, None, "zz"]), "content": str(r.random())} if k < 0.6 else
                      {"role": "assistant", "tool_calls": [{"id": r.choice(["a", "b", "c", 1, None])} for _ in range(r.randrange(5))]} if k < 0.85 else {"role": "user", "content": "q"})
        same = same and module.in_call_order(ms) == old(ms)
    check(same, "and 3,000 random chats come out in the order they had before")


def test_lengths(serve, module):
    """A request in the body of another one, whose length the server does not see."""
    s = Server(serve)
    inside = b"GET /v1/documents HTTP/1.1\r\nHost: localhost\r\n\r\n"
    for what, head in (("two lengths, 0 first", b"Content-Length: 0\r\nContent-Length: %d\r\n" % len(inside)), ("Transfer-Encoding: 0", b"Transfer-Encoding: 0\r\n"),
                       ("a space before the colon", b"Content-Length : %d\r\n" % len(inside)), ("a tab before the colon", b"Content-Length\t: %d\r\n" % len(inside))):
        for how in (b"GET /health", b"POST /v1/chat/completions"):
            r = s.raw(how + b" HTTP/1.1\r\nHost: site.example\r\nX-Forwarded-For: 10.0.0.7\r\n" + head + b"\r\n" + inside)
            check(r.count(b"HTTP/1.1 ") == 1 and b'"object": "list"' not in r, "%s, %s: one answer, and no list of the documents" % (how.decode().split()[0], what), r[-300:])
    r = s.raw(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\nGET /health HTTP/1.1\r\nHost: x\r\n\r\n")
    check(r.count(b"HTTP/1.1 200") == 2, "two requests in a row are still two", r[:100])
    r = s.raw(b"GET /health\r\n\r\n")
    time.sleep(0.3)
    s.err.flush()
    with open(s.err_path, "rb") as f:
        said = f.read()
    check(b'"status"' in r and b"Traceback" not in said, "a request line without a version is answered as before", (r[:80], said[-200:]))
    s.close()


def test_log(serve, module):
    """A request's line in the server's log."""
    s = Server(serve)
    s.raw(b"GET /x\x1b[2J\rchatcmpl-ffff 1+1 tokens, a line of the client's own HTTP/1.1\r\nHost: x\r\n\r\n")
    time.sleep(0.3)
    s.err.flush()
    with open(s.err_path, "rb") as f:
        said = f.read()
    check(b"\x1b" not in said and b"\r" not in said and b"a line of the client's own" in said, "no control characters of a client's in the log", said[-200:])
    s.close()


def test_calls(serve, module):
    """An answer with ten thousand calls, or parameters, that do not end."""
    tools = [{"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}]
    for what, answer in (("calls", "<tool_call><function=f>" * 10000), ("parameters", "<tool_call><function=f>" + "<parameter=a>x</parameter>y" * 10000 + "</function></tool_call>"),
                         ("names", "<tool_call><function=" * 10000 + "</function></tool_call>")):
        c = module.Calls(tools)
        c.add(answer)
        t = time.time()
        c.end()
        t = time.time() - t
        check(t < 1, "10,000 %s that do not end, %d KB: read in %.2f s, in which no other thread of the server runs" % (what, len(answer) >> 10, t))
    c = module.Calls(tools)
    c.add("a<tool_call>\n<function=f>\n<parameter=a>\n1 </parameter> 2\n</parameter>\n</function>\n</tool_call>b<tool_call>")
    left, made = c.end()
    check(left == "b<tool_call>" and [json.loads(m["function"]["arguments"]) for m in made] == [{"a": "1 </parameter> 2"}], "a call is read as before", (left, made))


def test_body(serve, module):
    """The body of a chat."""
    s = Server(serve)
    big = b'{"messages":[' + b"{}," * (3 << 19) + b"{}]}"
    status, r = s.post(big, timeout=120)
    check(status == 400 and "bytes" in str(r), "a chat's body of %d MiB is refused for its size" % (len(big) >> 20), (status, str(r)[:150]))
    check(s.post(big, "/v1/documents", timeout=120)[0] == 400 and s.ask("after-big").startswith(expected(module, "after-big")), "a document's is looked at, and the next one is answered")
    s.close()
    s = Server(serve, args=["--ctx", "262144"] + COMMAND[3:])
    status, r = s.post(big, timeout=120)
    check(status == 400 and "bytes" not in str(r), "with four times the context it is not", (status, str(r)[:150]))
    s.close()


def test_key(serve, module):
    """--api-key (how long the comparison takes is not measured here)."""
    s = Server(serve, args=COMMAND + ["--api-key", "k\u00e9y"])
    body = {"messages": [{"role": "user", "content": "[key]"}]}
    got = [s.post(body, headers=h)[0] for h in ({}, {"Authorization": "Bearer x"}, {"Authorization": "Bearer k\u00e9y".encode().decode("latin-1")}, {"Authorization": "Bearer k\u00e9"})]
    check(got == [401, 401, 200, 401], "who has the key, and who has not", got)
    s.close()


bad = 0


def check(ok, what, more=""):
    global bad
    bad += not ok
    print(("ok: " if ok else "WRONG: ") + what, "" if ok else str(more)[:600], flush=True)


def main():
    serve = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "..", "scripts", "serve.py")
    only = sys.argv[2:]
    module = template(serve)
    for name, test in list(globals().items()):
        if name.startswith("test_") and (not only or name[5:] in only):
            test(serve, module)
    print("serve_visitors: %d wrong" % bad)
    sys.exit(bad > 0)


if __name__ == "__main__":
    engine() if sys.argv[1:2] == ["engine"] else main()
