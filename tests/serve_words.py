#!/usr/bin/env python3
"""serve_words.py SERVE_CMD.. -- ENGINE_ARGS..: nobody gets a word of anybody else's from scripts/serve.py --together. Many
visitors at once, all with the same system message, each with a word of their own in every question. They type it (the server
reads ahead), ask, go on with their chat, ask the same once more as another visitor does, drawn with a seed (the engine reads
that in the place of the first one's talk), and leave in the middle. Before them the two cases in which that went wrong, one at a
time.

Then a server with one talk and without --together gets every request again, one after the other: each answer has to be the
same. A chat that goes on may be read as text or go on from the engine's own tokens of its first answer, which can be other
ones: either is right. An engine that repeats the question in its answer (a stand-in; ECHO=1) also has to have said the
visitor's own word and nobody else's.

From the environment: VISITORS (6), ASKS (4): chats of each, TOKENS (12): of an answer at most, LONGER (4): times as many for
the one who asks the same, TYPE, AGAIN, LEAVE (60, 50, 15): percent, PAUSE (1): seconds at most between two steps, ALONE (0:
all): requests asked again at most, LONG (40): tokens of the answers beside which the first two cases go on, SYSTEM (3):
sentences, SEED (1), PORT (18401), ECHO (0)."""
import http.client, json, os, random, re, signal, subprocess, sys, threading, time


def env(name, other):
    return type(other)(os.environ.get(name, other))


PORT, START, ECHO = env("PORT", 18401), time.time(), env("ECHO", 0)
WORDS = "sun river stone cloud seven music paper window garden silver night summer letter bridge copper orange".split()
SYSTEM = {"role": "system", "content": "You are a helpful assistant of our office. " * env("SYSTEM", 3)}
done, lock, count = [], threading.Lock(), {"typed": 0, "read ahead": 0, "left": 0, "errors": 0}


def post(req, leave=0, begun=None):
    """-> (the answer's text, why it ended); None: left after so many pieces; begun: (after so many, an Event)"""
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1800)
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(dict(req, stream=bool(leave or begun))), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            return None, "%d %s" % (r.status, r.read()[:200])
        if not leave and not begun:
            d = json.loads(r.read())
            return (d, "") if "choices" not in d else (d["choices"][0]["message"]["content"] or "", d["choices"][0]["finish_reason"])
        text, why = "", None
        for n, x in enumerate(json.loads(x[6:])["choices"][0] for x in r if x.startswith(b"data: {")):
            text, why = text + (x["delta"].get("content") or ""), x["finish_reason"] or why
            if begun and n >= begun[0]:
                begun[1].set()
            if leave and n >= leave:
                return None, "left"
        return text, why
    finally:
        c.close()


def start(alone):
    cmd = sys.argv[1:]
    at = cmd.index("--") if "--" in cmd else len(cmd)
    if alone:
        for a in "--talks", "--together":
            if a in cmd[:at]:
                cmd[cmd.index(a) + 1] = "1"
    p = subprocess.Popen(cmd[:at] + ["--port", str(PORT)] + cmd[at:])
    for _ in range(3000):
        try:
            c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
            c.request("GET", "/health")
            c.getresponse().read()
            return p
        except OSError:
            if p.poll() is not None:
                break
            time.sleep(0.1)
    sys.exit("the server did not start")


def visitor(i):
    rnd = random.Random(env("SEED", 1) * 1000 + i)
    often = lambda name, other: rnd.random() * 100 < env(name, other)
    pause = lambda: time.sleep(rnd.random() * env("PAUSE", 1.0))
    others = []

    def ask(req, word, first=None, me=None):
        """One question, typed or not. -> its answer, or None"""
        me = me or "visitor %d" % i
        *before, last = req["messages"]
        if often("TYPE", 60):
            words = last["content"].split(" ")
            for n in sorted(rnd.sample(range(2, len(words)), min(2, len(words) - 2))):
                part = " ".join(words[:n]) + " " + words[n][:1]
                d, _ = post({"messages": before + [{"role": "user", "content": part}], "typing": True, "user": me})
                with lock:
                    count["typed"] += 1
                    count["read ahead"] += bool(isinstance(d, dict) and d.get("read"))
                pause()
        leave = rnd.randrange(1, 6) if often("LEAVE", 15) else 0
        a, why = post(dict(req, user=me), leave)
        with lock:
            if why == "left":
                count["left"] += 1
            elif a is None:
                count["errors"] += 1
                print("WRONG an error:", why, flush=True)
            else:
                done.append((req, a, why, word, first))
        return a

    for n in range(env("ASKS", 4)):
        word = "%s%dx%d" % (rnd.choice(WORDS), i, n)
        q = "%s asks about %s %s" % (word, " ".join(rnd.choice(WORDS) for _ in range(rnd.choice((2, 4, 12)))), word)
        req = {"messages": [SYSTEM, {"role": "user", "content": q}], "temperature": 0, "max_tokens": rnd.randrange(2, env("TOKENS", 12) + 1)}
        pause()
        a = ask(req, word)
        if a is None:
            continue
        if often("AGAIN", 50):          # another one asks the same, and gets a longer answer, not the same
            same = dict(req, temperature=0.9, seed=rnd.randrange(1 << 30), max_tokens=env("TOKENS", 12) * env("LONGER", 4))
            others.append(threading.Thread(target=ask, args=(same, word), kwargs={"me": "another %d" % i}))
            others[-1].start()
        pause()
        two = {"role": "user", "content": "%s goes on with %s" % (word, " ".join(rnd.choice(WORDS) for _ in range(5)))}
        ask({"messages": req["messages"] + [{"role": "assistant", "content": a}, two], "temperature": 0, "max_tokens": rnd.randrange(2, env("TOKENS", 12) + 1)}, word, req)
    for t in others:
        t.join()


def pieces():
    """What goes wrong when the server does not hear that a talk is another one's from the beginning of its answer on."""
    chat = lambda q, most, *before, **more: dict({"messages": [SYSTEM, *before, {"role": "user", "content": q}], "temperature": 0, "max_tokens": most}, **more)

    def beside(req, word, after):
        """An answer under way: so many pieces of it are here."""
        begun = threading.Event()

        def run():
            try:
                a, why = post(dict(req, user="the other"), 0, (after, begun))
            finally:
                begun.set()
            with lock:
                done.append((req, a, why, word, None))
        t = threading.Thread(target=run)
        t.start()
        begun.wait()
        return t

    def then(req, word, first=None):
        a, why = post(dict(req, user="the one"))
        with lock:
            done.append((req, a, why, word, first))
        return a

    most = env("LONG", 40)
    one = chat("sun0x0 asks about the silver bridge and a letter sun0x0", 8)
    d, _ = post(dict(chat("sun0x0 asks about the silver br", 1), typing=True, user="the one"))
    count["typed"], count["read ahead"] = 1, int(bool(isinstance(d, dict) and d.get("read")))
    t = beside(chat("river0x1 has a question: what is copper? river0x1", most), "river0x1", 2)
    then(one, "sun0x0")                     # typed, and another one's question in the place of its beginning
    t.join()
    one = chat("stone0x2 asks about music stone0x2", 4)
    a = then(one, "stone0x2")
    t = beside(dict(one, temperature=2.0, top_p=1.0, top_k=0, seed=7, max_tokens=most), "stone0x2", 8)
    then(chat("stone0x2 goes on with winter", 8, one["messages"][1], {"role": "assistant", "content": a}), "stone0x2", one)
    t.join()                                # a chat that goes on, and the same question once more in its place
    if done[-1][1].startswith(a) and not ECHO:
        print("(the two answers begin alike: this case shows nothing)", flush=True)
    print("%6.1f the set pieces are over: %s" % (time.time() - START, count), flush=True)


def broken(a):
    """A visitor's thread that ends by an exception is an error, not a visitor fewer."""
    with lock:
        count["errors"] += 1
    print("WRONG a visitor's end: %r" % a.exc_value, flush=True)


def main():
    threading.excepthook = broken
    p = start(False)
    pieces()
    everybody = [threading.Thread(target=visitor, args=(i,)) for i in range(env("VISITORS", 6))]
    for t in everybody:
        t.start()
    for t in everybody:
        t.join()
    p.send_signal(signal.SIGTERM)
    ended = p.wait(900)
    print("%6.1f %d answers, %s; the server's end %d" % (time.time() - START, len(done), count, ended), flush=True)
    bad, own = count["errors"] + (ended != 0) + (not done), re.compile(r"\b(?:%s)\d+x\d+\b" % "|".join(WORDS))
    for req, a, why, word, _ in done if ECHO else ():
        if set(own.findall(a)) != {word}:
            bad += 1
            print("WRONG %s got %r" % (word, a[:200]), flush=True)
    p, texts = start(True), 0
    some = done if not env("ALONE", 0) else random.Random(1).sample(done, min(env("ALONE", 0), len(done)))
    for n, (req, a, why, word, first) in enumerate(some):
        one = post(dict(req, user="alone %d" % n))
        for before in ({"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 1}, first) if first else ():
            if (a, why) != one:         # (as text, the engine has nothing of it; then from its own tokens)
                texts += 1
                post(dict(before, user="alone %d" % n))
                one = post(dict(req, user="alone %d" % n))
        if (a, why) != one:
            bad += 1
            print("WRONG %s, alone %r, among others %r%s" % (word, one, (a, why), " (a chat that went on)" if first else ""), flush=True)
    p.send_signal(signal.SIGTERM)
    bad += p.wait(900) != 0
    print("%6.1f serve_words: %d wrong; %d of %d answers asked again alone; %d times in the other way" % (
        time.time() - START, bad, len(some), len(done), texts), flush=True)
    sys.exit(bad != 0)


main()
