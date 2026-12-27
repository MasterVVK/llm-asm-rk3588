"""Run with IDS and an hqfull engine built with JN_FAIL_MAP=1 or 2.
Usage: serve_join_oom.py [retry|join|ignore] ENGINE [ARGS ...]
"""
import os
import sys
from serve_joint import Engine, FROM0, JOIN

mode = sys.argv[1]
most = int(os.getenv("TOKENS", "7"))
ids = list(map(int, open(os.environ["IDS"]).read().split(",")))[:int(os.getenv("PROMPT", "6"))]
e = Engine(sys.argv[2:])


def answer(label, at=(), flags=FROM0):
    e.send(ids, most, flags=flags)
    out = []
    number = 0
    while True:
        kind, of, x = e.frame()
        if kind == "error":
            assert label == "join" and x == 8 and not out, (kind, x)
            print(label, "error", x)
            return
        if kind == "begin":
            assert of and not number
            number = of
            print(label, "begin after", len(out))
            continue
        assert of == number
        if kind == "end":
            print(label, out, x[:3], number)
            assert len(out) == x[2] == most and x[0] == 1
            assert bool(number) == (label in ("retry", "next"))
            return out
        assert kind == "token"
        out.append(x)
        if len(out) in at:
            assert not number
            e.p.stdin.write(b"J")
            e.p.stdin.flush()


try:
    ref = answer("alone")
    if mode == "join":
        answer("join", flags=FROM0 | JOIN)
    elif mode == "retry":
        result = answer(mode, (1, 3))
        assert result == ref
    elif mode == "ignore":
        result = answer(mode, (1,))
        assert result == ref
    else:
        raise ValueError(mode)
    result = answer("next", (1,))
    assert result == ref
finally:
    e.p.stdin.close()
    rc = e.p.wait(timeout=20)
    assert rc == 0
