#!/usr/bin/env python3
"""serve_notes.py [serve.py [case ...]]: what serve_clients.py, serve_visitors.py and serve_clock.py do not try: --wait-note,
the time a request has to arrive, --cors and tool_choice together with the turns, the rules for a hot board and the 128
connections of scripts/serve.py. It stands beside serve_clients.py (whose stand-in for the engine, Server and Answer it uses;
recorded/ is not needed).

The cases:
  kept      a request on a connection that is kept, or was made ahead: it has the connection's timeout from its first byte
            on, as one on a new connection has, not what the silence before it has left of it;
  twice     a stream's client that takes nothing, its buffers full of comment lines, and an error that is an event of the
            stream: it is gone after the connection's timeout in all, not after twice that, with the engine's turn;
  thread    no thread for the comment lines: the client gets its answer without them, not a 200 and an empty stream;
  interval  --wait-note -1 (or nan): no server that writes lines without a pause;
  says      while a request waits for the board to cool down, or for a place beside others, no line says "reading";
  lines     comment lines every millisecond, twelve streams at once: every stream is whole, no line after its first data;
  ends      a text that does not fit, a client that leaves, SIGTERM while streams wait: an event with the error, [DONE],
            nothing after it, and no thread left;
  many      128 streams at once, each with its thread for the lines: all are answered, the 129th is told so;
  arrives   a body of exactly the size allowed, slowly but in time; one byte more; too slowly; three requests sent at once
            on one connection (two of them "typing"); the timeout of the connection when the answer is written;
  cors      who is refused and who is told what, with --cors, --api-key and --docs-key together ("note:" lines are no
            verdict);
  choice    tool_choice of every shape: 200 or 400, nothing raised ("note:" lines: what is read again after it)."""
import contextlib, json, os, re, select, signal, socket, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import serve_clients as sc                                      # noqa: E402

TURNS = ["--ctx", "65536", "--talks", "6", "--fixed-draw"]      # requests take turns (no --together)


def req(body, more=b"", path=b"/v1/chat/completions", how=b"POST"):
    b = body if isinstance(body, bytes) else json.dumps(body).encode()
    return b"%s %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n%sContent-Length: %d\r\n\r\n" % (how, path, more, len(b)) + b


def chat(mark, **more):
    return dict({"messages": [{"role": "user", "content": "[%s]" % mark}]}, **more)


def stream(port, mark, out, k, patience=60, **more):
    out[k] = sc.Answer(port, req(chat(mark, stream=True, **more)), patience=patience)


def shape(a):
    """What is wrong with a stream's lines -> a list of words"""
    odd, data = [], False
    for l in a.text.split("\n"):
        if l.startswith("data: "):
            data = True
            if l[6:] != "[DONE]":
                try:
                    json.loads(l[6:])
                except ValueError:
                    odd.append("no JSON: %r" % l[:60])
        elif l.startswith(":"):
            if data:
                odd.append("a comment line after data: %r" % l)
            if not re.fullmatch(r": [a-z ]+(\d+ of some \d+)?[a-z ,]*, \d+ s", l):
                odd.append("not a whole line: %r" % l[:60])
        elif l:
            odd.append("neither: %r" % l[:60])
    if not a.text.rstrip().endswith("data: [DONE]"):
        odd.append("no [DONE] at the end")
    return odd


def notes(a):
    return [l for l in a.text.split("\n") if l.startswith(":")]


def words(a):
    return "".join((e["choices"][0].get("delta") or {}).get("content") or "" for e in a.events()[0] if e.get("choices"))


def test_kept(serve):
    """CLIENT_S 3. A request whose body comes one second after its headers: on a new connection; on the same connection after
    one second of silence; after two and a half; and on a connection that was made two and a half seconds before its request."""
    s = sc.Server(serve, sc.COMMAND, client_s=3)

    def late(x, mark, gap=1.0):
        b = json.dumps(chat(mark, max_tokens=3)).encode()
        try:
            x.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(b))
            time.sleep(gap)
            x.sendall(b)
            x.settimeout(5)
            r = b""
            while b"\r\n\r\n" not in r or len(r.partition(b"\r\n\r\n")[2]) < int(re.search(rb"Content-Length: (\d+)", r)[1]):
                c = x.recv(65536)
                if not c:
                    break
                r += c
        except OSError as e:
            return repr(e)
        return r[:15].decode() if mark.encode() in r else "closed without an answer" if not r else r[:60].decode("latin-1")
    x = socket.create_connection(("127.0.0.1", s.port))
    got = late(x, "new")
    check(got == "HTTP/1.1 200 OK", "a new connection, the body a second after the headers: answered", got)
    time.sleep(1.0)
    got = late(x, "kept-one")
    check(got == "HTTP/1.1 200 OK", "the same connection a second later, the same request: answered", got)
    time.sleep(2.5)
    got = late(x, "kept-late")
    check(got == "HTTP/1.1 200 OK", "the same connection after 2.5 s of silence (CLIENT_S 3), the same request, which takes 1 s: answered", got)
    x.close()
    x = socket.create_connection(("127.0.0.1", s.port))
    time.sleep(2.5)
    got = late(x, "ahead")
    check(got == "HTTP/1.1 200 OK", "a connection made 2.5 s before its request (a browser's, a pool's): answered", got)
    x.close()
    x = socket.create_connection(("127.0.0.1", s.port))         # and what the rule is for stays: silence, and a request that drips
    x.settimeout(6)
    t0 = time.time()
    with contextlib.suppress(OSError):
        x.recv(1)
    quiet = time.time() - t0
    x.close()
    check(2.5 < quiet < 4.5, "a connection that sends nothing is closed after CLIENT_S (%.1f s)" % quiet)
    s.close()


def test_twice(serve):
    """Requests take turns, CLIENT_S 3. A is read for four seconds. B is a stream whose text does not fit, and its client takes
    nothing: while it waits for its turn the comment lines fill what the connection holds (here the server's side is made
    small; on the board that takes some 250 lines). Then B has its turn, the engine says that the text does not fit, and
    that is written as an event. B's thread has to be gone CLIENT_S after that at most, and C, which came after B, is not
    to wait for more than that."""
    small = "real_setup = serve.Handler.setup\ndef setup(self):\n    real_setup(self)\n    self.connection.setsockopt(serve.socket.SOL_SOCKET, serve.socket.SO_SNDBUF, 4608)\nserve.Handler.setup = setup\n"
    s = sc.Server(serve, TURNS + ["--wait-note", "0.002"], client_s=3, more=small, FAKE_WAIT_S=1)
    base = s.state()
    a, c, t = {}, {}, {}
    ta = threading.Thread(target=lambda: (a.update(r=s.ask("wait4-a", timeout=30)), t.update(a=time.time())))
    ta.start()
    time.sleep(0.4)
    x = socket.socket()
    x.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2304)
    x.connect(("127.0.0.1", s.port))
    x.sendall(req({"messages": [{"role": "user", "content": "x" * 70000}], "stream": True}))
    time.sleep(0.4)
    tc = threading.Thread(target=lambda: (c.update(r=s.ask("c", timeout=40)), t.update(c=time.time())))
    tc.start()
    ta.join()
    while time.time() - t["a"] < 25 and s.state()[0] > base[0]:     # (its thread: the client, which takes nothing, would not see the end)
        time.sleep(0.05)
    t["b"] = time.time()
    tc.join()
    held = t["b"] - t["a"]
    check(held < 4.5, "a client that takes nothing, an error as an event of its stream: its thread is gone %.1f s after the request before it ended (CLIENT_S 3)" % held)
    check(c["r"].startswith("c ") and t["c"] - t["a"] < 4.5, "   and the request behind it has its answer after %.1f s" % (t["c"] - t["a"]), c["r"][:80])
    x.close(); s.close()


def test_thread(serve):
    """No thread for the comment lines (threading.Thread.start says so for wait_notes, as serve_clock.py does for the clock's timer)."""
    more = ("import threading\nreal_start = threading.Thread.start\ndef start(self):\n    if getattr(getattr(self, '_target', None), '__name__', '') == 'wait_notes':\n"
            "        raise RuntimeError(\"can't start new thread\")\n    return real_start(self)\nthreading.Thread.start = start\n")
    s = sc.Server(serve, sc.COMMAND + ["--wait-note", "0.2"], more=more)
    out = {}
    stream(s.port, "nothread", out, 0, patience=10)
    a = out[0]
    evs = a.events()[0]
    told = a.status >= 500 or any("error" in e for e in evs) or "nothread" in words(a)
    check(told, "no thread for the lines: the client has an error, or its answer without them", "status %d, %s, body %r" % (a.status, a.headers.get("content-type"), a.text[:200]))
    check("Traceback" not in s.said(), "   and the server raised nothing", s.said()[-300:])
    after = s.ask("after-nothread", timeout=10)
    check(after.startswith("after-nothread "), "   the next request is answered", after[:80])
    s.close()


def test_interval(serve):
    """--wait-note with a number that is no interval."""
    for v in ("-1", "nan"):
        try:
            s = sc.Server(serve, sc.COMMAND + ["--wait-note", v], FAKE_WAIT_S=0.5)
        except SystemExit:
            check(True, "--wait-note %s: the server does not start" % v)
            continue
        out = {}
        stream(s.port, "wait2-interval", out, 0)
        n = len(notes(out[0]))
        check(n < 2000, "--wait-note %s: no lines without a pause (%d lines, %d KB in the second that the prompt is read)" % (v, n, len(out[0].body) >> 10))
        s.close()


def test_says(serve):
    """--cool 66 and a board of 120 degrees for three seconds: nothing is read, and the lines are to say so. Then a fifth
    request beside four answers that go on: it waits for a place, nothing of it is read."""
    s = sc.Server(serve, sc.COMMAND + ["--wait-note", "0.5"], cools=False)
    sc.heat(s.zone, +70)
    threading.Timer(3, lambda: sc.heat(s.zone, -70)).start()
    out = {}
    stream(s.port, "hot", out, 0)
    ls = notes(out[0])
    check(len(ls) >= 4 and "hot" in words(out[0]), "a board that has to cool down for 3 s: the lines come (%d), and then the answer" % len(ls), out[0].text[:200])
    check(not [l for l in ls if l.startswith(": reading")], "   and none of them says that the text is being read", ls[:3])
    ths = [threading.Thread(target=stream, args=(s.port, "slow-%d" % k, {}, k)) for k in range(4)]
    [t.start() for t in ths]
    time.sleep(0.5)
    out = {}
    stream(s.port, "fifth", out, 0, patience=120)
    [t.join() for t in ths]
    ls = notes(out[0])
    check(len(ls) >= 4 and not [l for l in ls if l.startswith(": reading")], "a fifth request beside four answers: no line says that it is being read (%d lines in %s)" % (
        len(ls), ls[-1].split(", ")[-1] if ls else "?"), ls[:2])
    s.close()


def test_lines(serve):
    """Comment lines every millisecond, twelve streams at once, three times, each read for 0.3 to 0.9 s."""
    s = sc.Server(serve, sc.COMMAND + ["--wait-note", "0.001"], FAKE_WAIT_S=0.3, FAKE_TOKEN_S=0.002)
    base, bad, n, lines = s.state(), [], 0, 0
    for rnd in range(3):
        out = {}
        ths = [threading.Thread(target=stream, args=(s.port, "wait%d-%d-%d" % (1 + k % 3, rnd, k), out, k)) for k in range(12)]
        [t.start() for t in ths]; [t.join() for t in ths]
        for k, a in out.items():
            n, lines = n + 1, lines + len(notes(a))
            odd = shape(a)
            if odd or a.status != 200 or not words(a).startswith("wait%d-%d-%d " % (1 + k % 3, rnd, k)):
                bad.append((k, a.status, odd[:2], words(a)[:30]))
    check(not bad and lines > 1000, "%d streams with %d comment lines: each is whole, with its own answer, and no line comes after the first data" % (n, lines), bad[:3])
    time.sleep(0.5)
    check(s.state()[0] <= base[0] and "Traceback" not in s.said() and not [l for l in s.lines() if l.split()[0] in ("OUT_OF_STEP", "REQ_IN_TURN", "KEEP_BUSY", "X_UNKNOWN")],
          "   no thread is left, nothing raised, and the engine got nothing that it may not get", (s.state(), base))
    s.close()


def test_ends(serve):
    """The ways out of a stream whose headers are out."""
    s = sc.Server(serve, sc.COMMAND + ["--wait-note", "0.001"], FAKE_WAIT_S=0.5, FAKE_TOKEN_S=0.002)
    base = s.state()
    a = sc.Answer(s.port, req({"messages": [{"role": "user", "content": "x" * 70000}], "stream": True}), patience=20)
    evs = a.events()[0]
    check(a.status == 200 and not shape(a) and len(evs) == 1 and "does not fit" in evs[0].get("error", {}).get("message", ""), "a text that does not fit: one event with the error, then [DONE]", a.text[-300:])
    x = socket.create_connection(("127.0.0.1", s.port))         # a connection that is kept: an answer, then a stream, and a request behind it
    x.settimeout(10)
    x.sendall(req(chat("one")))
    time.sleep(0.5)
    r1, r2 = x.recv(65536), b""
    x.sendall(req(chat("wait1-two", stream=True)) + req(chat("three")))
    with contextlib.suppress(OSError):
        while c := x.recv(65536):
            r2 += c
    x.close()
    t = r2.decode()
    check(r1.startswith(b"HTTP/1.1 200") and t.count("HTTP/1.1") == 1 and t.rstrip().endswith("data: [DONE]") and "three" not in t and t.count("\n: ") > 100,
          "a kept connection: after its stream nothing more comes, no line and no answer to what was sent behind it", t[-200:])
    for k in range(6):                                          # clients that leave while they wait, or while it is read
        y = socket.create_connection(("127.0.0.1", s.port))
        y.sendall(req(chat("wait2-left%d" % k, stream=True)))
        time.sleep(0.2)
        y.close()
    time.sleep(4)
    now = s.state()
    check(now[0] <= base[0] and not s.health()["busy"], "six that left while they waited: no thread of theirs is left (%s, before %s)" % (now, base))
    out = {}
    ths = [threading.Thread(target=stream, args=(s.port, "wait8-end%d" % k, out, k)) for k in range(6)]
    [t.start() for t in ths]
    time.sleep(1.0)
    t0 = time.time()
    s.p.send_signal(signal.SIGTERM)
    rc = s.p.wait(60)
    took = time.time() - t0
    [t.join() for t in ths]
    bad = [(k, a.status, shape(a), a.text[-120:]) for k, a in out.items() if a.status != 200 or shape(a) or
           [e.get("error", {}).get("message") for e in a.events()[0]] != ["the server ends"]]
    check(not bad and rc == 0 and took < 5 and "Traceback" not in s.said(), "SIGTERM while six streams wait or are read: each has the error as an event and [DONE]; the server ends in %.1f s" % took, bad[:2])
    s.close()


def test_many(serve):
    """As many streams as the server has connections, all at once, each with a thread for its lines."""
    most = 128
    s = sc.Server(serve, sc.COMMAND + ["--wait-note", "0.05"], FAKE_TOKEN_S=0.002)
    base = s.state()
    hold = [socket.create_connection(("127.0.0.1", s.port)) for _ in range(most)]
    time.sleep(0.5)
    full = s.ask("one-more", timeout=10)
    for k, x in enumerate(hold):
        x.sendall(req(chat("many-%d" % k, stream=True)))
    got = []
    for x in hold:
        x.settimeout(60)
        r = b""
        with contextlib.suppress(OSError):
            while c := x.recv(65536):
                r += c
        x.close()
        got.append(r.decode("utf-8", "replace"))
    good = [k for k, r in enumerate(got) if r.startswith("HTTP/1.1 200") and r.rstrip().endswith("data: [DONE]") and '"content": "many-%d"' % k in r]
    check(len(good) == most and ("503" in full or "too many" in full), "%d streams at once: %d have their own answers, and one more connection is told that there are too many" % (most, len(good)), full[:100])
    time.sleep(1)
    after = s.ask("after-many", timeout=10)
    time.sleep(1)
    check(after.startswith("after-many ") and s.state()[0] <= base[0] and "Traceback" not in s.said(), "   after them: an answer, and no thread left (%s, before %s)" % (s.state(), base), after[:80])
    s.close()


def test_arrives(serve):
    """What a client gets for a request that comes slowly, and what timeout its connection has when the answer is written."""
    more = ("real_json = serve.Handler.send_json\ndef send_json(self, code, obj):\n    sys.stderr.write('TIMEOUT %r\\n' % self.connection.gettimeout())\n"
            "    return real_json(self, code, obj)\nserve.Handler.send_json = send_json\n")
    s = sc.Server(serve, sc.COMMAND, client_s=3, more=more)
    base, most = s.state(), max(1 << 21, 64 * 65536)

    def slowly(body, total, pieces=10, path=b"/v1/chat/completions"):
        x = socket.create_connection(("127.0.0.1", s.port))
        x.settimeout(8)
        r, n = b"", len(body) // pieces
        try:
            x.sendall(b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % (path, len(body)))
            for i in range(pieces):
                time.sleep(total / pieces)
                x.sendall(body[i * n:(i + 1) * n if i < pieces - 1 else len(body)])
            while b"\r\n\r\n" not in r:
                c = x.recv(65536)
                if not c:
                    break
                r += c
        except OSError:
            r = b""
        x.close()
        return r.split(b"\r\n")[0].decode()

    def pad(n):
        return (b'{"messages":[{"role":"user","content":"[size]"}],"max_tokens":2,"pad":"' + b"p" * n)[:n - 2] + b'"}'
    got = slowly(pad(most), 2.5), slowly(pad(most + 1), 2.5), slowly(pad(most), 4.0), slowly(pad(400), 2.9, 2), slowly(pad(400), 4.0, 4, b"/v1/nothing")
    check(got == ("HTTP/1.1 200 OK", "HTTP/1.1 400 Bad Request", "", "HTTP/1.1 200 OK", ""),
          "a body of exactly %d bytes in 2.5 s: answered; a byte more: 400; in 4 s: closed without an answer; a small one whose last byte comes at 2.9 s: answered; "
          "a timeout amid the body of a request that would be refused: closed" % most, got)
    x = socket.create_connection(("127.0.0.1", s.port))
    x.settimeout(8)
    typing = lambda text: req({"messages": [{"role": "user", "content": text}], "typing": True})
    x.sendall(typing("a question that ") + typing("a question that is being typed ") + req(chat("wait1-then", max_tokens=3)))
    time.sleep(2.5)
    r = b""
    with contextlib.suppress(OSError):
        while r.count(b"HTTP/1.1 ") < 3 or not r.rstrip().endswith(b"}"):
            r += x.recv(65536)
    x.close()
    check(r.count(b"HTTP/1.1 200") == 3 and re.findall(rb'"read": (\d+)', r) == [b"15", b"30"] and b"wait1-then" in r,
          "three requests sent at once on one connection, two of a question that is being typed: each is answered, none is taken for a client that left", r[-200:])
    time.sleep(1)
    check(s.state()[0] <= base[0] and set(re.findall(r"TIMEOUT (\S+)", s.said())) == {"3.0"}, "   no thread is left, and every answer is written with the connection's own timeout", (s.state(), set(re.findall(r"TIMEOUT (\S+)", s.said()))))
    s.close()


def test_cors(serve):
    """--cors http://page.example with --api-key k and --docs-key dk."""
    s = sc.Server(serve, sc.COMMAND + ["--cors", "http://page.example", "--api-key", "k", "--docs-key", "dk"], docs=True)

    def raw(how, path, headers, body=b""):
        h = "".join("%s: %s\r\n" % kv for kv in headers)
        r = s.raw(("%s %s HTTP/1.1\r\nHost: 127.0.0.1\r\n%sContent-Length: %d\r\n\r\n" % (how, path, h, len(body))).encode("latin-1") + body, 1.5)
        head, _, b = r.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        return int(lines[0].split()[1]), {l.partition(": ")[0].lower(): l.partition(": ")[2] for l in lines[1:]}, b.decode("utf-8", "replace"), lines
    body = json.dumps(chat("cors", max_tokens=2)).encode()
    typing = json.dumps({"messages": [{"role": "user", "content": "a question that is "}], "typing": True}).encode()
    P, O, K, DK = ("Origin", "http://page.example"), ("Origin", "http://other.example"), ("Authorization", "Bearer k"), ("Authorization", "Bearer dk")
    ACAO = "access-control-allow-origin"
    a = raw("OPTIONS", "/v1/chat/completions", [P, ("Access-Control-Request-Method", "POST"), ("Access-Control-Request-Headers", "authorization")])
    b = raw("OPTIONS", "/v1/chat/completions", [O, ("Access-Control-Request-Method", "POST")])
    c = raw("OPTIONS", "/v1/chat/completions", [P, ("Access-Control-Request-Headers", "a,\r\n b\r\nX-After: 1")])
    check(a[0] == 204 and a[1].get(ACAO) == P[1] and b[0] == 403 and ACAO not in b[1] and not b[2], "OPTIONS without the key: 204 for the page that is listed, 403 without a word for another", (a[:2], b[:3]))
    check(len([l for l in c[3] if l.lower().startswith("x-after")]) == 0 and c[3][0].startswith("HTTP/1.1 204") and not c[2], "   a header of the request that goes on in a second line makes no header of the answer", c[3])
    a, b, c, d = raw("POST", "/v1/chat/completions", [O], body), raw("POST", "/v1/chat/completions", [O, K], body), raw("POST", "/v1/chat/completions", [P], body), raw("POST", "/v1/chat/completions", [P, K], body)
    check(a[0] == b[0] == 403 and a[2] == b[2] and ACAO not in a[1] and ACAO not in b[1] and c[0] == 401 and c[1].get(ACAO) == P[1] and d[0] == 200 and d[1].get(ACAO) == P[1],
          "a chat: another page has the same 403 with the key and without it; the listed page 401 without, 200 with it, both to be read by it", (a[0], b[0], c[0], d[0]))
    a, b, c = raw("POST", "/v1/chat/completions", [O, K], typing), raw("POST", "/v1/chat/completions", [P, K], typing), raw("POST", "/v1/completions", [O, K], json.dumps({"prompt": "[c]", "max_tokens": 1}).encode())
    n = len([l for l in s.lines() if "typed" in l])
    check(a[0] == 403 and b[0] == 200 and '"chat.typing"' in b[2] and c[0] == 403 and n == 1, "a question that is being typed, and /v1/completions: refused for another page, and nothing is run for it", (a[0], b[0], c[0], n))
    a, b, c, d = raw("GET", "/health", [O]), raw("GET", "/v1/models", [O, K]), raw("GET", "/v1/models", [O]), raw("GET", "/v1/models/model", [P, K])
    check(a[0] == 200 and ACAO not in a[1] and b[0] == 200 and ACAO not in b[1] and c[0] == 401 and d[0] == 200 and d[1].get(ACAO) == P[1],
          "GET /health and /v1/models for another page: answered as for a program, without the header by which a page may read it", (a[0], b[0], c[0], d[0]))
    doc = json.dumps({"text": "A document. " * 40}).encode()
    a = raw("POST", "/v1/documents", [O, DK], doc)
    no = json.loads(a[2]).get("id", "") if a[0] == 200 else ""
    b = raw("DELETE", "/v1/documents/" + no, [O, DK])
    c = raw("POST", "/v1/chat/completions", [("Origin", "http://127.0.0.1:%d" % s.port), K], body)
    print("note: POST /v1/documents and DELETE with --docs-key and the Origin of a page that is not listed: %d and %d (a browser asks with OPTIONS first, and has 403 there)" % (a[0], b[0]))
    print("note: a chat from a page at the server's own address (Origin http://127.0.0.1:PORT), with the key: %d" % c[0])
    check("Traceback" not in s.said(), "   nothing raised")
    s.close()


def test_choice(serve):
    """tool_choice."""
    tools = [{"type": "function", "function": {"name": n, "description": "d" * 40, "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}} for n in ("get_weather", "get_time")]
    named = {"type": "function", "function": {"name": "get_weather"}}
    s = sc.Server(serve, sc.COMMAND)
    vals = ["auto", "none", "required", "x", 5, True, 1.5, [], ["auto"], {}, {"function": "abc"}, {"function": None}, {"function": ["x"]}, {"function": {"name": 5}}, {"function": {"name": None}},
            {"function": {"name": "nope"}}, {"function": {"name": ""}}, {"name": "get_time"}, {"name": 7}, {"type": "function"}, {"function": {}}, {"function": {"name": {"a": 1}}},
            {"function": {"name": ["get_time"]}}, {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": []}}, {"function": {"name": "get_time"}, "name": 3}, {"function": 0},
            {"function": {"name": "get_weather\n"}}, None, 0, "", {"function": {"name": "\ud800"}}, {"function": {"function": {"name": "get_time"}}}]
    want = [200, 200, 200] + [400] * 4 + [200, 400, 200] + [400] * 7 + [200] + [400] * 6 + [200, 400, 400, 200, 200, 200, 400, 400]
    got = []
    for v in vals:
        for path, body in (("/v1/chat/completions", dict(chat("tc", max_tokens=2), tools=tools, tool_choice=v)), ("/v1/chat/completions", dict(chat("tc", max_tokens=2, stream=True), tools=tools, tool_choice=v))):
            got.append(s.post(json.dumps(body), path)[0])
    check(got[::2] == want and got[1::2] == want and "Traceback" not in s.said(), "%d shapes of tool_choice, each as a stream too: 200 or 400, and the server raised nothing" % len(vals),
          [(json.dumps(v)[:50], g, w) for v, g, w in zip(vals, got[::2], want) if g != w] or s.said()[-300:])
    got = [s.post(json.dumps(dict(chat("tc"), tools=t, tool_choice=named)))[0] for t in ([{"function": {"name": 5}}], ["x"], [{}], [None], {"a": 1}, "str")]
    check(got == [400] * 6, "   and with tools that are none: 400", got)
    for label, c1, c2 in (("auto, then auto", {}, {}), ("a function's name, then auto", {"tool_choice": named}, {}), ("its name both times", {"tool_choice": named}, {"tool_choice": named})):
        q = {"role": "user", "content": "[call1] %s " % label + "w " * 300}
        m = s.post({"messages": [q], "tools": tools, **c1})[1]["choices"][0]["message"]
        r = s.post({"messages": [q, m, {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "sunny"}], "tools": tools, **c2})[1]
        print("note: a chat that goes on, tool_choice %s: of %d tokens %d are read again" % (label, r["usage"]["prompt_tokens"], r["timings"]["prompt_n"]))
    s.close()
    for label, c1, c2 in (("made with all tools, the chat names one", {}, {"tool_choice": named}), ("made with all tools, the chat says required", {}, {"tool_choice": "required"}), ("made with the name, the chat names it", {"tool_choice": named}, {"tool_choice": named})):
        s = sc.Server(serve, sc.COMMAND, docs=True)
        sysm = {"role": "system", "content": "A document. " * 40}
        st, d = s.post(dict({"messages": [sysm], "tools": tools, "name": "doc"}, **c1), "/v1/documents", headers={"Host": "localhost"})
        for k in range(7):                                      # (six talks: the document's is gone from the engine's memory)
            s.ask("fill-%d" % k)
        r = s.post(dict({"messages": [sysm, {"role": "user", "content": "[q]"}], "tools": tools, "max_tokens": 4}, **c2))[1]
        print("note: a document of %s tokens %s: its file is %s, %d of %d tokens are read" % (d.get("tokens"), label, "used" if r["timings"].get("from_file") else "not used", r["timings"]["prompt_n"], r["usage"]["prompt_tokens"]))
        s.close()


bad = 0


def check(ok, what, more=""):
    global bad
    bad += not ok
    print(("ok: " if ok else "WRONG: ") + what, "" if ok else str(more)[:1200], flush=True)


def main():
    serve = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "..", "scripts", "serve.py")
    only = sys.argv[2:]
    for name, test in list(globals().items()):
        if name.startswith("test_") and (not only or name[5:] in only):
            test(serve)
    print("serve_notes: %d wrong" % bad)
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
