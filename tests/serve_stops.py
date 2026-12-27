#!/usr/bin/env python3
"""serve_stops.py [SERVE.PY]: whom scripts/serve.py stops, and which of the engine's talks it lets a request go on from, when
answers go on beside others (--together), without an engine: the test itself says what an engine says, a frame at a time,
and looks at what the server has written to it.

An answer that is beside others is stopped by its talk's number, and the engine gives a talk's number to the next request
that goes on from it as soon as its answer has ended. So the server may not name a number while the engine has a request
that has not begun: that would stop the wrong answer. It has to do so as soon as that one has begun, or has ended.

A request that is read in the place of a talk changes it long before its answer ends. So from its beginning on nobody may be
sent to go on from what that talk was before: they would get the beginning of somebody else's question."""
import contextlib, importlib.util, os, queue, select, socket, struct, sys, threading, time

PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "serve.py")
spec = importlib.util.spec_from_file_location("serve", PATH)
serve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve)
FLAG_BITS, TALKS, bad = serve.FLAG_BITS, 6, 0


def check(ok, what):
    global bad
    bad += not ok
    print("ok   " if ok else "WRONG", what, flush=True)


class Said:
    """In the place of the engine's process."""

    def __init__(self, *_, **__):
        r, w = os.pipe()
        self.stdin, self.took = os.fdopen(w, "wb", 0), r
        r, w = os.pipe()
        self.stdout, self.out, self.pid = os.fdopen(r, "rb"), w, 0
        self.say(struct.pack("<8I", serve.MAGIC_READY, 256, 4096, 0, 0, 4 | FLAG_BITS << 8 | TALKS << 16, 100, 1000))

    def say(self, b):
        os.write(self.out, b)

    def heard(self, wait=0.3):
        """What the server has written, until it writes nothing for so long."""
        b = b""
        while select.select([self.took], [], [], wait)[0]:
            b += os.read(self.took, 65536)
        return b

    def begins(self, no):
        self.say(struct.pack("<IIII", serve.MAGIC_BEGINS, no, 10, 0))

    def token(self, no, t=b"x"):
        self.say((struct.pack("<II", serve.MAGIC_OF, no) if no else b"") + struct.pack("<II", 65, len(t)) + t)

    def end(self, no, talk, stop=0, after=b""):
        self.say(after + (struct.pack("<II", serve.MAGIC_OF, no) if no else b"") +
                 struct.pack("<IIIIQQ6I", serve.MAGIC_END, stop, 10, 3, 1000, 1000, talk << 8, 0, 1, 13, 1, 0))

    def kill(self):
        os.close(self.out)


serve.subprocess.Popen = Said


class Asks(threading.Thread):
    """A request, as a handler runs it: its events in got; stop: as when its client has left."""

    def __init__(self, engine, text, client=None):
        super().__init__(daemon=True)
        self.engine, self.text, self.client, self.got, self.go, self.why = engine, text, client, queue.Queue(), None, None
        self.start()

    def run(self):
        e, turn = self.engine, serve.Turn(self.engine)
        try:
            with e.count:
                e.waiting += 1
            with turn:
                with e.count:
                    e.waiting -= 1
                with contextlib.closing(e.answer(self.text, 50, client=self.client, turn=turn)) as events:
                    for ev in events:
                        self.go = turn.go
                        self.got.put(ev)
        except (serve.EngineGone, serve.ClientLeft) as x:
            self.why = type(x).__name__
        self.got.put(("over",))

    def next(self, wait=5):
        try:
            return self.got.get(timeout=wait)
        except queue.Empty:
            return ("nothing",)


def two(name):
    """An engine with the answer A under way beside others (talk 74), and a request B that it has got and not begun."""
    print(name)
    e = serve.Engine(["engine"])
    e.together = 4
    a = Asks(e, "first question")
    e.p.heard()
    e.comes()                           # (A makes way: it goes on beside)
    with e.count:
        e.waiting -= 1
    e.p.token(0)
    e.p.begins(74)
    e.p.token(74)
    a.next(), a.next()
    e.p.heard()
    b = Asks(e, "first question")
    check(serve.REQ in e.p.heard(), "the engine has B's request")
    return e, a, b


def stop(e, go):
    t = threading.Thread(target=e.stop, args=(go,), daemon=True)
    t.start()
    t.join(5)
    check(not t.is_alive(), "stop() comes back")


X = lambda no: serve.STOP_ONE + struct.pack("<I", no)

e, a, b = two("1. A has ended, B gets its number, then A's client leaves")
stop(e, a.go)
check(e.p.heard() == b"", "nobody is stopped by the number while B has not begun")
e.p.end(74, 74)
e.p.begins(74)
e.p.token(74)
check(e.p.heard() == b"", "B is not stopped in A's place")
check(a.next()[0] == "end", "A has its end")
e.p.end(74, 74)
check(b.next()[0] == "token" and b.next()[0] == "end", "B has its answer")

e, a, b = two("2. A is still under way when B begins")
stop(e, a.go)
check(e.p.heard() == b"", "A's stop waits")
e.p.begins(75)
check(e.p.heard() == X(74), "A is stopped once B has begun")
check(a.go.lost is not None, "and its time to end runs")
e.p.end(74, 74, 3)
check(a.next()[0] == "end", "A has its end")
e.p.end(75, 75)

e, a, b = two("3. B's client leaves too, during its prompt")
stop(e, a.go)
now = e.now
stop(e, now)
check(e.p.heard() == serve.STOP_BYTE, "B is stopped at once")
e.p.end(0, 75, serve.CUT)
check(e.p.heard() == X(74), "then A")
e.p.end(74, 74, 3)
check(a.next()[0] == "end", "A has its end")
time.sleep(0.2)
check(not e.beside and e.now is None, "no place is taken")

e, a, b = two("4. B ends with an error")
stop(e, a.go)
e.p.say(struct.pack("<IIII", serve.MAGIC_ERROR, 5, 0, 0))
check(e.p.heard() == X(74), "then A is stopped")
e.p.end(74, 74, 3)

e, a, b = two("5. The engine ends before B begins")
stop(e, a.go)
e.p.kill()
while a.next()[0] not in ("over", "nothing"):
    pass
while b.next()[0] not in ("over", "nothing"):
    pass
check(a.why == b.why == "EngineGone", "both hear of it (%s, %s)" % (a.why, b.why))

e, a, b = two("6. B waits for the board to cool down when its client leaves")
e.p.end(0, 75, 0)                       # (this B is over; another one waits)
while (ev := b.next())[0] not in ("over", "nothing"):
    pass
check(ev[0] == "over", "B is over")
e.p.heard()
e.cool_to, serve.hottest = 66, lambda: 80
here, there = socket.socketpair()
c = Asks(e, "another question", client=here)
time.sleep(0.6)
check(e.p.heard() == b"" and e.now is None and e.lock.locked(), "the engine has nothing of it")
stop(e, a.go)
check(e.p.heard() == X(74), "meanwhile A is stopped at once")
there.close()
check(c.next()[0] == "over" and c.why == "ClientLeft", "it ends")
check(not e.lock.locked() and e.now is None, "and its turn is free")
e.p.end(74, 74, 3)
check(a.next()[0] == "end", "A has its end")
time.sleep(0.2)
check(not e.beside, "no place is taken")
d = Asks(e, "third question")
serve.hottest = lambda: 50
check(serve.REQ in e.p.heard(0.6), "the next request comes to the engine")

def asked(b):
    """The first request in what the server has written -> (the number of the talk that it goes on from, 0: none; the tokens
    that it takes from there; its text)."""
    at = b.find(serve.REQ)
    if at < 0:
        return None
    n, _, flags = struct.unpack("<III", b[at + len(serve.REQ):][:12])
    text = b[at + len(serve.REQ) + 12:][:n]
    if flags & serve.ONE_PART:
        text = text[4:]
    tokens, no = struct.unpack("<II", text[:8]) if flags & serve.KEEP else (0, 0)
    return no, tokens, text[8 if flags & serve.KEEP else 0:].decode()


def over(x):
    while (ev := x.next())[0] not in ("over", "nothing"):
        pass
    return ev[0] == "over"


def fresh(name):
    print(name)
    e = serve.Engine(["engine"])
    e.together, e.talks = 4, 6
    return e


def beside(e, text, no):
    """The request of another one, whose text the engine reads in the place of talk no; it goes on beside others."""
    v = Asks(e, text)
    e.p.heard()
    e.p.token(0)
    e.comes()
    with e.count:
        e.waiting -= 1
    check(e.p.heard() == serve.JOIN_BYTE, "the other one's answer makes way")
    e.p.begins(no)
    v.next(), v.next()
    return v


ONE, TWO = "<user>How are you?<|im_end|>", "<user>And tomorrow?<|im_end|>"

e = fresh("7. A chat goes on while another one's question is read in the place of its talk")
a = Asks(e, ONE)
e.p.heard()
e.p.token(0)
e.p.end(0, 31)
over(a)
e.mark(a.go.talk, ONE, "Well.", 10, 3)
a = Asks(e, ONE + "Well." + "<|im_end|>" + TWO)
check(asked(e.p.heard())[:2] == (31, 13), "alone it goes on from its talk")
e.p.token(0)
e.p.end(0, 31)
over(a)
e.mark(a.go.talk, ONE + "Well." + "<|im_end|>" + TWO, "Rain.", 10, 3)
v = beside(e, ONE, 31)
a = Asks(e, ONE + "Well." + "<|im_end|>" + TWO + "Rain." + "<|im_end|>" + ONE)
no, _, text = asked(e.p.heard())
check(no == 0 and text.startswith(ONE + "Well."), "now it is sent whole, not to go on from talk %d" % no)
e.p.begins(32)
e.p.end(31, 31)
over(v)
e.mark(v.go.talk, ONE, "Fine.", 10, 3)
w = Asks(e, ONE + "Fine." + "<|im_end|>" + TWO)
check(asked(e.p.heard())[:2] == (31, 13), "the other one goes on from there")

e = fresh("8. A question is typed, and another one's is read in the place of its talk")
FRONT = "<system>Be brief.<end><user>"
got = []
t = threading.Thread(target=lambda: got.append(e.read_ahead(FRONT + "What is the capital of Fr", len(FRONT), "a", None)), daemon=True)
t.start()
check(asked(e.p.heard())[2] == FRONT + "What is the capital of", "its beginning is read")
e.p.end(0, 41)
t.join(5)
check(got and got[0].get("read") == len("What is the capital of"), "and that is said")
v = beside(e, FRONT + "List my salary.<end>", 41)
a = Asks(e, FRONT + "What is the capital of France?<end>")
no, _, text = asked(e.p.heard())
check(no == 0 and text.startswith(FRONT + "What is"), "the whole question is sent whole, not to go on from talk %d" % no)

e = fresh("9. The engine has no room for an answer after it has read its question")
a = Asks(e, ONE)
e.p.heard()
e.p.token(0)
e.p.end(0, 51)
over(a)
e.mark(a.go.talk, ONE, "Well.", 10, 3)
v = Asks(e, ONE)
e.p.heard()
e.p.say(struct.pack("<IIII", serve.MAGIC_ERROR, serve.NO_ROOM, 10, 0))
over(v)
a = Asks(e, ONE + "Well." + "<end>" + TWO)
check(asked(e.p.heard())[0] == 0, "no talk is what it was, for all that the server knows")

serve.LEFT_S = 1.5
e, a, b = two("10. The engine hangs in B's prompt while A's stop is owed")
stop(e, a.go)
check(e.p.heard(0.5) == b"" and e.gone is None, "A's stop waits")
check(over(a) and over(b) and a.why == b.why == "EngineGone", "the engine is lost LEFT_S after A was to stop (%s, %s)" % (a.why, b.why))

e, a, b = two("11. A's stop is owed for most of LEFT_S")
stop(e, a.go)
time.sleep(1)
e.p.begins(75)
check(e.p.heard(1) == X(74) and e.gone is None, "A's time to end begins when the engine is told")
stop(e, a.go)
check(e.p.heard() == b"", "which is told once")
check(over(a) and a.why == "EngineGone", "and ends")

e = fresh("12. No room for B beside A, and A ends in the same moment")
a = beside(e, ONE, 74)
b = Asks(e, TWO)
check(serve.REQ in e.p.heard(), "the engine has B's request")
e.p.end(74, 74, after=struct.pack("<IIII", serve.MAGIC_ERROR, serve.NO_ROOM, 10, 0))        # (both are there when the server reads)
over(a)
check(serve.REQ in e.p.heard(), "it is asked again, B's reader gets no error")
e.p.say(struct.pack("<IIII", serve.MAGIC_ERROR, serve.NO_ROOM, 10, 0))
ev = b.next()
check(ev[:2] == ("error", serve.NO_ROOM) and serve.REQ not in e.p.heard(), "but once there is nobody beside it, that is the answer")

print("serve_stops: %d wrong" % bad)
sys.exit(bad != 0)
