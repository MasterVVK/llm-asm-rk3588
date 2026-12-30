#!/usr/bin/env python3
"""serve_clients.py [serve.py]: what ordinary client programs send to scripts/serve.py, and whether its answers are what
they take. The requests are the recorded ones of the real programs (recorded/requests.jsonl beside this file: method,
path, headers and body as each sent them, the host's name replaced by HOST): the openai packages for Python and Node,
LiteLLM and its proxy, LangChain (Python and JS), LlamaIndex, Pydantic AI, Vercel's AI SDK, llm, aider and Open WebUI's
backend. They are sent again byte for byte over a socket to the server as it is run for its visitors, with a stand-in for
the engine (this file, run by serve.py; that of serve_visitors.py with three things more: a mark [waitN] is read for N
times FAKE_WAIT_S before its first token, [gapN] stands still so long in the middle of its answer, [call1] and [call2]
answer with one and two tool calls when the request offers tools, and with a text once their results are there, [json]
answers with a JSON object).

Each answer is looked at as the client that sent the request does: the fields that its parser needs, the lines of a
stream that its SSE reader takes, the status that its error handling goes by. The cases:
  replay   every recorded request once: chats, streams, chats of several turns as each client sends the earlier answers
           back, tools and their results, a text that does not fit, another model's name, the list of models, requests
           for what the server has not (/v1/responses, /v1/embeddings: an error in JSON is all they need);
  stop     a stream that its client leaves after six chunks: the engine stops;
  slow     each client's stream with a prompt that is read for long: a client gives up when no byte comes for its time
           (measured: 60 s LlamaIndex, 300 s all that run on Node, 600 s the others; here a fifth of the reading time):
           with --wait-note the headers come at once and a comment line before that time is over;
  error    a stream whose text does not fit: its client is told so, by the status or by an event of the stream;
  page     a page in a browser (these three requests are written by hand after the Fetch standard, not recorded):
           with --cors its origin is let in, any other is not.
Without the options --wait-note and --cors (the attached serve.py) slow and page are WRONG, and of replay the requests
with "tool_choice" required or a function's name, and GET /v1/models/ID."""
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
CALL_A = b"<tool_call>\n<function=get_weather>\n<parameter=city>\nPerm\n</parameter>\n</function>\n</tool_call>"
CALL_B = b"<tool_call>\n<function=get_time>\n<parameter=zone>\nAsia/Yekaterinburg\n</parameter>\n</function>\n</tool_call>"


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
    wait_s = float(os.environ.get("FAKE_WAIT_S") or 1)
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
        m = re.match(rb"wait(\d+)", mark)                   # a prompt that is read for so long (times FAKE_WAIT_S)
        if m and ran == total and not why and not flags & TYPING:
            until = time.monotonic() + int(m[1]) * wait_s
            while time.monotonic() < until and not why:
                time.sleep(0.02)
                while peek() in (b"S", b"J", b"X"):
                    c = take(1)
                    if c == b"S":
                        why = 3
                    elif c == b"J":
                        join = True
                    else:
                        stop_one()
        a = Answer(no, mark, collections.deque(), limit or 10 ** 9, ran, kept, did, gone, how, draw, int((time.monotonic() - t_start) * 1e9))
        if why or flags & TYPING:
            a.how += " typed" if flags & TYPING else ""
            return end(a, why or 1)
        digest = hashlib.sha256(raw).hexdigest()[:16].encode()
        count = LONG.get(mark.split(b"-")[0], TOKENS)
        asked = raw[raw.rfind(b"<|im_start|>user"):]         # the last question and what follows it
        if mark.startswith(b"file"):
            with open(os.environ["FAKE_ANSWER"], "rb") as f:
                b = f.read()
            a.todo.extend((1000, b[i:i + 7]) for i in range(0, len(b), 7))
        elif mark.startswith(b"call") and b"<tools>" in raw and b"<|im_start|>tool\n" not in asked:
            b = (b"I look. " + CALL_A + (CALL_B if mark.startswith(b"call2") else b""))     # (calls: one or two; then their results come)
            if raw.endswith(b"<think>"):
                a.todo.extend([(900, b"r"), (901, b" " + mark), (THINK_END, b"</think>")])
            a.todo.extend((1000, b[i:i + 7]) for i in range(0, len(b), 7))
        elif mark.startswith(b"json"):                      # an answer that is JSON, for who asked for that
            b = b'{"city": "Perm", "days": 3}'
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
        if a.sent == 4 and (m := re.match(rb"gap(\d+)", a.mark)):         # so long nothing comes in the middle of it
            time.sleep(int(m[1]) * wait_s)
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

    def __init__(self, serve, args=COMMAND, docs=False, client_s=None, cools=True, more="", files=None, host="127.0.0.1", **env):
        self.dir = d = tempfile.mkdtemp(prefix="serve_clients.")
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
        sys.exit("serve_clients: the server has not started: %s" % open(self.err_path).read()[-400:])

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


RECORDED = os.path.join(HERE, "recorded", "requests.jsonl")
ERROR_KEYS = ("message", "type")
FINISH = ("stop", "length", "tool_calls", "content_filter", "function_call")
MARK = re.compile(r"\[([a-z0-9-]+)\]")


def recorded():
    with open(RECORDED, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def sent(r, port, body=None, more=()):
    """The bytes of a recorded request for the server at this port: as they were, but for the host's name (and the body's
    length where a case changes the body)."""
    body = utf8(r["body"]) if body is None else body
    lines = ["%s %s HTTP/1.1" % (r["method"], r["path"])]
    for k, v in list(r["headers"]) + list(more):
        if k.lower() == "content-length":
            v = str(len(body))
        lines.append("%s: %s" % (k, v.replace("HOST", "127.0.0.1:%d" % port)))
    return "\r\n".join(lines).encode("latin-1") + b"\r\n\r\n" + body


def utf8(s):
    return s.encode("utf-8", "replace")


class Answer:
    """What came back: status, headers (lower case), body; when its first byte came, and the longest time without one
    before the first event with data (first, gap; seconds); the lines of a stream. leave: after so many events with data
    the connection is closed, as a client does that stops; patience: no byte for so long, and it is given up."""

    def __init__(self, port, data, leave=0, patience=30):
        self.status, self.headers, self.body, self.first, self.gap, self.gave_up = 0, {}, b"", None, 0.0, False
        t0 = last = time.monotonic()
        buf, head = b"", None
        with socket.create_connection(("127.0.0.1", port)) as c:
            c.sendall(data)
            c.settimeout(patience)
            while True:
                try:
                    b = c.recv(65536)
                except OSError:
                    self.gave_up = True
                    break
                now = time.monotonic()
                if b and b"data: " not in buf:
                    self.gap, last = max(self.gap, now - last), now
                if not b:
                    break
                if self.first is None:
                    self.first = now - t0
                buf += b
                if head is None and b"\r\n\r\n" in buf:
                    head, _, buf = buf.partition(b"\r\n\r\n")
                    lines = head.decode("latin-1").split("\r\n")
                    self.status = int(lines[0].split(" ")[1])
                    self.headers = {k.lower(): v for k, _, v in (l.partition(": ") for l in lines[1:])}
                if head is not None:
                    n = self.headers.get("content-length")
                    if n is not None and len(buf) >= int(n) or leave and buf.count(b"\ndata: ") + buf.startswith(b"data: ") >= leave:
                        break
        if b"data: " not in buf and not self.gave_up:
            self.gap = max(self.gap, time.monotonic() - last) if head is None else self.gap
        self.body = buf
        self.text = buf.decode("utf-8", "replace")

    def json(self):
        with contextlib.suppress(ValueError):
            return json.loads(self.body)

    def events(self):
        """-> (the objects of the stream's data lines, the lines that an SSE reader of the clients does not take, whether
        it ended with [DONE])"""
        got, odd, done = [], [], False
        for line in self.text.split("\n"):
            line = line.rstrip("\r")
            if line.startswith("data: "):
                if line[6:] == "[DONE]":
                    done = True
                    continue
                try:
                    got.append(json.loads(line[6:]))
                except ValueError:
                    odd.append(line)
            elif line and not line.startswith(":"):         # (a comment is passed over by all of them: measured)
                odd.append(line)
        return got, odd, done


def wanted(r):
    """What the client of a recorded request needs back -> (status, kind, calls): kind: chat, text, list, model, error."""
    body = {}
    with contextlib.suppress(ValueError):
        body = json.loads(r["body"]) if r["body"] else {}
    marks = MARK.findall(r["body"])
    mark = marks[-1] if marks else ""
    if r["path"] == "/v1/models":
        return 200, "list", 0, mark, body
    if r["path"].startswith("/v1/models/"):
        return 200, "model", 0, mark, body
    if r["path"] not in ("/v1/chat/completions", "/v1/completions"):
        return 404, "error", 0, mark, body                  # (what the server has not: its client needs the error as JSON)
    if "x" * 1000 in r["body"]:
        return 400, "error", 0, mark, body
    msgs = body.get("messages") or [{}]
    calls = 0
    if body.get("tools") and body.get("tool_choice") != "none" and mark.startswith("call") and not any(m.get("role") == "tool" for m in msgs[
            max(i for i, m in enumerate(msgs) if m.get("role") == "user"):]):
        calls = 2 if mark.startswith("call2") else 1
        named = body.get("tool_choice") if isinstance(body.get("tool_choice"), dict) else None
        if named:                                           # (a function's name: only that is offered)
            calls = 1
    return 200, "chat" if r["path"] == "/v1/chat/completions" else "text", calls, mark, body


def faults(r, a):
    """What the client of this request would not take of this answer -> a list of words."""
    status, kind, calls, mark, body = wanted(r)
    out = []
    early = status == 400 and a.status == 200 and body.get("stream") and a.headers.get("content-type", "").startswith("text/event-stream")
    if a.status != status and not early:                    # (early: --wait-note, the error is an event of the stream)
        return ["status %d, not %d: %s" % (a.status, status, a.text[:200])]
    if kind == "error":
        e = (a.json() or {}).get("error") if not a.headers.get("content-type", "").startswith("text/event-stream") else next(
            (ev["error"] for ev in a.events()[0] if "error" in ev), None)
        if not isinstance(e, dict) or not all(isinstance(e.get(k), str) for k in ERROR_KEYS):
            out.append("no error object with a message and a type")
        elif status == 400 and e.get("code") != "context_length_exceeded":
            out.append("no code context_length_exceeded")           # (Pydantic AI goes by it, and LiteLLM by the message)
        return out
    if kind == "list":
        j = a.json() or {}
        return [] if j.get("object") == "list" and all(isinstance(m.get("id"), str) for m in j.get("data") or [0] if isinstance(m, dict)) else ["no list of models"]
    if kind == "model":
        return [] if isinstance((a.json() or {}).get("id"), str) else ["no model"]
    if body.get("stream"):
        if not a.headers.get("content-type", "").startswith("text/event-stream"):
            out.append("a stream without Content-Type: text/event-stream")
        evs, odd, done = a.events()
        if odd:
            out.append("lines that are no data and no comment: %r" % odd[:2])
        if not done:
            out.append("no [DONE]")
        if not evs or any(not isinstance(e.get("choices"), list) or not isinstance(e.get("id"), str) for e in evs):
            out.append("chunks without id or choices")
            return out
        ch = [e["choices"][0] for e in evs if e["choices"]]
        if kind == "chat":
            if any(not isinstance(c.get("delta"), dict) for c in ch):
                out.append("a chunk without delta")
            made = [t for c in ch for t in (c.get("delta") or {}).get("tool_calls") or []]
            if any(not isinstance(t.get("index"), int) for t in made):
                out.append("a call's delta without index")          # (all of them put the calls together by it)
            if len({t["index"] for t in made if isinstance(t.get("index"), int)}) != calls:
                out.append("%d calls, not %d" % (len(made), calls))
            text = "".join((c.get("delta") or {}).get("content") or "" for c in ch)
        else:
            text = "".join(c.get("text") or "" for c in ch)
        if ch[-1].get("finish_reason") not in FINISH or ch[-1]["finish_reason"] != ("tool_calls" if calls else ch[-1]["finish_reason"]):
            out.append("the last chunk's finish_reason: %r" % ch[-1].get("finish_reason"))
        if (body.get("stream_options") or {}).get("include_usage") and not any(isinstance((e.get("usage") or {}).get("total_tokens"), int) for e in evs):
            out.append("no usage, which stream_options asked for")
        if not calls and mark and mark not in text and mark != "json":
            out.append("not the answer to [%s]: %r" % (mark, text[:80]))
        return out
    j = a.json()
    if not isinstance(j, dict) or not isinstance(j.get("choices"), list) or not j["choices"] or not isinstance(j.get("id"), str):
        return ["no completion: %s" % a.text[:200]]
    c = j["choices"][0]
    u = j.get("usage") or {}
    if not all(isinstance(u.get(k), int) for k in ("prompt_tokens", "completion_tokens", "total_tokens")):
        out.append("no usage")
    if c.get("finish_reason") not in FINISH:
        out.append("finish_reason: %r" % c.get("finish_reason"))
    if kind == "text":
        return out + ([] if isinstance(c.get("text"), str) else ["no text"])
    m = c.get("message")
    if not isinstance(m, dict) or m.get("role") != "assistant":
        return out + ["no message of the assistant"]
    made = m.get("tool_calls") or []
    if len(made) != calls:
        out.append("%d calls, not %d" % (len(made), calls))
    for t in made:
        f = t.get("function") or {}
        try:
            ok = isinstance(t.get("id"), str) and t.get("type") == "function" and isinstance(f.get("name"), str) and isinstance(json.loads(f.get("arguments")), dict)
        except (ValueError, TypeError):
            ok = False
        if not ok:
            out.append("a call without id, type, name or arguments in JSON: %r" % (t,))
    if calls and c.get("finish_reason") != "tool_calls":
        out.append("calls with finish_reason %r" % c.get("finish_reason"))
    if not calls and not isinstance(m.get("content"), str):
        out.append("no content")                            # (None only beside calls: LangChain and llm take no other None)
    if not calls and mark and mark not in (m.get("content") or "") and mark != "json":
        out.append("not the answer to [%s]: %r" % (mark, (m.get("content") or "")[:80]))
    return out


def options(serve):
    """The options of the remedies, when this serve.py has them."""
    with open(serve, encoding="utf-8") as f:
        text = f.read()
    return (["--wait-note", "1"] if '"--wait-note"' in text else []) + (["--cors", "http://page.example"] if '"--cors"' in text else [])


def is_stream(r):
    return '"stream":true' in r["body"].replace(" ", "")


def test_replay(serve):
    """Every recorded request, one after another, each client's in the order in which it sent them."""
    s = Server(serve, COMMAND + options(serve), FAKE_WAIT_S=0.1, FAKE_TOKEN_S=0.002)
    wrong = collections.OrderedDict()
    n = 0
    for r in recorded():
        mark = wanted(r)[3]
        if mark.startswith("long"):
            continue                                        # (test_stop)
        n += 1
        f = faults(r, Answer(s.port, sent(r, s.port)))
        if f:
            wrong.setdefault((r["client"], r["path"], "; ".join(f)[:160]), []).append(mark)
    by = collections.Counter(r["client"] for r in recorded())
    for client in by:
        mine = {k: v for k, v in wrong.items() if k[0] == client}
        check(not mine, "%s (%s): its %d requests are answered as it needs" % (client, next(r["version"] for r in recorded() if r["client"] == client), by[client]),
              "\n    " + "\n    ".join("%s [%s]: %s" % (k[1], ", ".join(v), k[2]) for k, v in mine.items()))
    check(not [l for l in s.lines() if l.split()[0] in ("OUT_OF_STEP", "REQ_IN_TURN", "KEEP_BUSY", "X_UNKNOWN")] and "Traceback" not in s.said(),
          "the engine got nothing that it may not get, and the server raised nothing (%d requests)" % n, s.said()[-600:])
    s.close()


def test_stop(serve):
    """A stream that is left after six chunks: the engine stops that answer, for each client that was seen to do so."""
    s = Server(serve, COMMAND + options(serve), FAKE_TOKEN_S=0.01)
    for r in recorded():
        mark = wanted(r)[3]
        if not mark.startswith("long"):
            continue
        a = Answer(s.port, sent(r, s.port), leave=6)
        line = sent_of(s, mark)
        check(a.status == 200 and line and int(line[1]) < 200 and line[-1] in ("3", "beside") and line[5] == "3", "%s leaves its stream: the engine stops" % r["client"], (a.status, line))
    s.close()


def sent_of(s, mark, wait=8):
    """The stand-in's line of the answer to this mark, once it has ended."""
    until = time.monotonic() + wait
    while time.monotonic() < until:
        for l in s.lines():
            if l.split()[0] == mark:
                return l.split()
        time.sleep(0.05)
    return None


def test_slow(serve):
    """A prompt that is read for long (here 3 s for the minutes of the board), a client that gives up when no byte comes
    for a fifth of that (0.6 s for LlamaIndex's 60 s), and the comment lines of --wait-note 0.25 (for ten seconds)."""
    opts = options(serve)
    if "--wait-note" in opts:
        opts[opts.index("--wait-note") + 1] = "0.25"
    s = Server(serve, COMMAND + opts, FAKE_WAIT_S=1)
    seen = set()
    for r in recorded():
        mark = wanted(r)[3]
        if r["client"] in seen or r["path"] != "/v1/chat/completions" or not is_stream(r) or wanted(r)[:3] != (200, "chat", 0) or \
                mark.startswith(("long", "wait", "call")) or '"role":"tool"' in r["body"].replace(" ", ""):
            continue
        seen.add(r["client"])
        body = utf8(r["body"].replace("[%s]" % mark, "[wait3]"))    # (the recorded request with another mark, and its length)
        a = Answer(s.port, sent(r, s.port, body), patience=0.6)
        evs, odd, done = a.events()
        text = "".join((e["choices"][0].get("delta") or {}).get("content") or "" for e in evs if e.get("choices"))
        check(not a.gave_up and a.status == 200 and done and not odd and "wait3" in text and a.text.lstrip().startswith(":"),
              "%s waits for a slow start: something comes before it gives up" % r["client"],
              "gave up: %s, status %s, first byte after %.1f s, longest silence %.1f s, lines not taken: %r" % (a.gave_up, a.status, a.first or -1, a.gap, odd[:2]))
    check(len(seen) >= 11, "streams of %d clients" % len(seen))
    time.sleep(3.5)                                         # (those that gave up: the engine reads their prompts to the end)
    s.close()


def test_error(serve):
    """A stream whose text does not fit: the client is told, by the status (the attached server) or, when the headers are out
    already (--wait-note), by an event with the error, after which the stream ends."""
    s = Server(serve, COMMAND + options(serve))
    n = 0
    for r in recorded():
        if r["path"] == "/v1/chat/completions" and is_stream(r) and "x" * 1000 in r["body"]:
            n += 1
            a = Answer(s.port, sent(r, s.port))
            evs, odd, done = a.events()
            e = (a.json() or {}).get("error") if a.status == 400 else next((ev["error"] for ev in evs if "error" in ev), None) if a.status == 200 else None
            check(isinstance(e, dict) and "does not fit" in str(e.get("message")) and e.get("code") == "context_length_exceeded" and (a.status == 400 or not odd) and
                  not [ev for ev in evs if "choices" in ev], "%s is told that its text does not fit (%s)" % (r["client"], "status 400" if a.status == 400 else "an event of the stream"),
                  (a.status, a.text[:300]))
    check(n >= 5, "such streams of %d clients" % n)
    s.close()


def test_page(serve):
    """A page of a browser at another origin (not recorded: after the Fetch standard). With --cors http://page.example
    that page's question before its request is answered and it may read the answer; a page of another origin is refused."""
    s = Server(serve, COMMAND + options(serve))
    body = b'{"model":"model","messages":[{"role":"user","content":"[page]"}]}'
    page = {"method": "POST", "path": "/v1/chat/completions", "body": "", "headers": [
        ["Host", "HOST"], ["Origin", "http://page.example"], ["Content-Type", "application/json"], ["Content-Length", "0"], ["Sec-Fetch-Mode", "cors"], ["Sec-Fetch-Site", "cross-site"]]}
    before = dict(page, method="OPTIONS", headers=[["Host", "HOST"], ["Origin", "http://page.example"], ["Access-Control-Request-Method", "POST"],
                                                    ["Access-Control-Request-Headers", "authorization,content-type"], ["Sec-Fetch-Mode", "cors"]])
    a = Answer(s.port, sent(before, s.port), patience=5)
    allowed = [h.strip().lower() for h in a.headers.get("access-control-allow-headers", "").split(",")]
    check(a.status in (200, 204) and a.headers.get("access-control-allow-origin") == "http://page.example" and "POST" in a.headers.get("access-control-allow-methods", "") and
          "content-type" in allowed and "authorization" in allowed, "--cors: the browser's question before a page's request is answered", (a.status, a.headers))
    a = Answer(s.port, sent(page, s.port, body), patience=10)
    check(a.status == 200 and a.headers.get("access-control-allow-origin") == "http://page.example" and "page" in a.text, "--cors: the page may read the answer", (a.status, a.headers))
    other = dict(page, headers=[[k, v.replace("page.example", "other.example")] for k, v in page["headers"]])
    a = Answer(s.port, sent(other, s.port, body), patience=10)
    check(a.status == 403 and "access-control-allow-origin" not in a.headers and not [l for l in s.lines() if l.split()[0] == "page" and False] and
          len([l for l in s.lines() if l.split()[0] == "page"]) == 1, "--cors: a page of another origin is refused, and nothing is run for it", (a.status, a.headers, s.lines()[-3:]))
    s.close()


bad = 0


def check(ok, what, more=""):
    global bad
    bad += not ok
    print(("ok: " if ok else "WRONG: ") + what, "" if ok else str(more)[:1500], flush=True)


def main():
    serve = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "..", "scripts", "serve.py")
    only = sys.argv[2:]
    for name, test in list(globals().items()):
        if name.startswith("test_") and (not only or name[5:] in only):
            test(serve)
    print("serve_clients: %d wrong" % bad)
    sys.exit(bad > 0)


if __name__ == "__main__":
    engine() if sys.argv[1:2] == ["engine"] else main()
