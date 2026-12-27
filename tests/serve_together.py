#!/usr/bin/env python3
"""serve_together.py SERVE_CMD..: scripts/serve.py --together with a real engine: requests that come at the same time get
the answers that they get one after the other. SERVE_CMD: serve.py's command without --port (with python3 before it).

First each question is asked alone. Then all of them come within SPAN seconds, in several rounds, some in a stream and
some not, some drawn with a seed; every fifth client leaves in the middle of its answer. At the end no answer may be under
way, and the server has to end in order with SIGTERM while it answers. From the environment: ASKS (10): questions, TOKENS
(24): of an answer at most, ROUNDS (2), SPAN (4), LEAVE (20): percent of the clients, LONG (0): percent of
the questions that have hundreds of words (these are read in parts while others are answered), COPIES (1): of each
question in a round, SEED (1), PORT (18301)."""
import http.client, json, os, random, signal, subprocess, sys, threading, time


def env(name, other):
    return type(other)(os.environ.get(name, other))


PORT, START = env("PORT", 18301), time.time()
WORDS = "sun river stone cloud seven music paper window garden silver night summer letter bridge copper orange".split()


def say(*a):
    print("%6.1f" % (time.time() - START), *a, flush=True)


def ask(req, stream, leave=0):
    """-> the answer's text, why it ended, the timings; None: the client left after `leave` pieces"""
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=900)
    c.request("POST", "/v1/chat/completions", json.dumps(dict(req, stream=stream)), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        return r.read().decode(), r.status, {}
    if not stream:
        d = json.loads(r.read())
        return d["choices"][0]["message"]["content"] or "", d["choices"][0]["finish_reason"], d["timings"]
    text, why, times, n = "", None, {}, 0
    for line in r:
        if not line.startswith(b"data: {"):
            continue
        d = json.loads(line[6:])
        piece = d["choices"][0]
        text += piece["delta"].get("content") or ""
        why, times, n = piece["finish_reason"] or why, d.get("timings", times), n + 1
        if leave and n > leave:
            r.close()
            c.close()
            return None, None, {}
    return text, why, times


def health():
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
    c.request("GET", "/health")
    return json.loads(c.getresponse().read())


def main():
    rnd, bad, most = random.Random(env("SEED", 1)), 0, 0
    p = subprocess.Popen(sys.argv[1:sys.argv.index("--")] + ["--port", str(PORT)] + sys.argv[sys.argv.index("--"):] if "--" in sys.argv
                         else sys.argv[1:] + ["--port", str(PORT)])
    while True:
        try:
            health()
            break
        except OSError:
            if p.poll() is not None:
                sys.exit("the server did not start")
            time.sleep(0.2)
    asks = []
    for i in range(env("ASKS", 10)):
        q = "%s %d: " % (rnd.choice(WORDS), i) + " ".join(rnd.choice(WORDS) for _ in range(rnd.randrange(300, 500) if rnd.random() * 100 < env("LONG", 0) else rnd.choice((3, 8, 20))))
        req = {"messages": [{"role": "user", "content": q}], "max_tokens": rnd.randrange(env("TOKENS", 24) // 2, env("TOKENS", 24) + 1)}
        if i % 3 == 2:
            req.update(temperature=0.8, seed=i)
        text, why, _ = ask(req, False)
        if why not in ("stop", "length"):
            bad += 1
            say("alone %d WRONG: %s %r" % (i, why, text[:200]))
        asks.append((req, text, why))
        say("alone %d: %s, %d characters" % (i, why, len(text)))
    lock = threading.Lock()

    def broken(a):                          # (a client's thread that ends by an exception)
        nonlocal bad
        with lock:
            bad += 1
            say("a client's end WRONG: %r" % a.exc_value)
    threading.excepthook = broken

    def one(i, wait, stream, leave):
        nonlocal bad
        time.sleep(wait)
        req, right, end = asks[i]
        text, why, t = ask(req, stream, leave)
        with lock:
            if text is None:
                say("%d left" % i)
            elif text != right or why != end:
                bad += 1
                say("%d WRONG: %r %s, alone %r %s" % (i, text, why, right, end))
            else:
                say("%d as alone: %d tokens, %s tokens/s, waited %.0f ms" % (i, t["predicted_n"], t["predicted_per_second"], t["queued_ms"]))
    for k in range(env("ROUNDS", 2)):
        run = [threading.Thread(target=one, args=(i, rnd.random() * env("SPAN", 4.0), leave or rnd.random() < 0.5, leave))
               for i in rnd.sample([*range(len(asks))] * env("COPIES", 1), len(asks) * env("COPIES", 1))
               for leave in [rnd.randrange(1, 6) if rnd.random() * 100 < env("LEAVE", 20) else 0]]
        for t in run:
            t.start()
        while any(t.is_alive() for t in run):
            most = max(most, health()["beside"])
            time.sleep(0.2)
        t0 = time.time()
        while (h := health())["busy"] and time.time() - t0 < 60:
            time.sleep(0.2)
        if h["busy"] or h["beside"] or h["waiting"]:
            bad += 1
            say("WRONG: nobody asks and it is at work", h)
        say("round %d: up to %d beside others so far" % (k, most))
    run = [threading.Thread(target=lambda i=i: ask(asks[i][0], True), daemon=True) for i in range(4)]
    for t in run:
        t.start()
    time.sleep(3)
    threading.excepthook = lambda a: None   # (these four may lose the server)
    p.send_signal(signal.SIGTERM)
    rc = p.wait(120)
    say("serve_together: %d wrong, up to %d beside others, the server's end %d" % (bad, most, rc))
    return bad != 0 or rc != 0 or most < 2


if __name__ == "__main__":
    sys.exit(main())
