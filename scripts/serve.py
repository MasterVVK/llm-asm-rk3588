#!/usr/bin/env python3
"""
OpenAI-compatible HTTP server in front of `asm-llm --serve` (Python standard
library only).

The engine keeps the model, its thread pool and, with --npu, the NPU's fp16
weights in memory, and takes one prompt at a time over a pipe (frames
described in aarch64/main.s, "--serve"). This script renders the chat
template (Qwen3's, or Qwen4's for an .asmbin v7), lets the requests take
turns, streams the tokens as server-sent events and stops the engine when a
client goes away or a stop string comes out.

  python3 scripts/serve.py --engine build/asm-llm-arm64 \\
      --model models/qwen3-4b-q4_k.asmbin --npu --cpus 4-7 --port 8095

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions and
POST /v1/completions (prompt without template). Decoding is greedy unless a
request sets "temperature" (or --temp does): then each token is drawn from the
model's distribution, by "top_p", "top_k" and "min_p" (--top-p 0.95, --top-k
20, what Qwen's authors advise, and --min-p 0 where a request names none) and
by "seed", with which the same request gives the same text ("temperature": 0 is
greedy). "presence_penalty" and "frequency_penalty" work with both. With
--fixed-draw none of these fields counts, only the options.
--keep-script B keeps words in other letters out of answers in Cyrillic
(aarch64/script.s). Thinking (the <think> block) is off unless the request
sets "think": true or "chat_template_kwargs": {"enable_thinking": true} (or
--think); its text then comes as "reasoning_content". Qwen4 also takes
"reasoning_effort" (xhigh, high, low or off; thinking on is high), its
template's first system line; none is off, minimal low, medium high, max xhigh.
Qwen4 takes "tools" too, in its template's words: a call comes back whole, as
"tool_calls" after the text before it ("tool_choice": "auto" or "none").
Qwen4 needs its n-gram table: --ple FILE (the GGUF it was converted with).
With --mtp FILE (Qwen4's MTP block, scripts/export_gguf_q4_mtp.py) the engine
decodes in passes over the block's drafts (asm-llm --mtp-spec), the same
tokens as without it; --mtp-pq FILE (scripts/export_head_pq.py) takes the
drafts' tokens from the LM head's 4-bit codes; --mtp-draft N checks up to N
drafts a pass, the later ones while the product of their probabilities is at
least --mtp-gate (0.8). --head-pq FILE takes the model's own tokens from codes
too: a file of scripts/export_head_fast.py, which serves the drafts as well
(no --mtp-pq then), or the second layer of --mtp-pq's (export_head_pq.py
--after). Faster, and a statistical rather than a strict guarantee that they
are the whole head's. --overlay FILE (scripts/make_overlay.py) maps the pages
of another version of the model over its file, such as dense rows in 6 bits.
A chat that goes on is not read again: the engine (.asmbin v6 and v7) has the
states after its last answer, after and before the last prompt, and before the
first turn of a user, and runs what follows the furthest of them that fits; with
Qwen4's template it also keeps its own tokens of the answers sent back. --talks N
keeps up to N such chats, whose questions may come in any order, in the memory of
one of --ctx tokens and N snapshots of the state (aarch64/talks.s); after each
answer the log says how many it has, their tokens and their memory.
A question can be read while it is being typed (Qwen4): a chat request with
"typing": true, its last message as far as it is typed, runs the whole words of
it, up to PART characters more at a time, and answers {"read": characters,
"more": true when it stopped at PART}. It never waits for its turn ("busy":
true, also when somebody else's request ended it before it got there), nor is it read when the chats of others that were used in the last TALK_S
seconds have all the places, or when there is no room for it beside all that is
kept (when only some of the places are theirs, a new chat takes the place of the
one whose loss costs least, as it does with its question). The question itself
then starts where the reading ended. Others are those at another address, or
whose "prompt_cache_key" (else "safety_identifier", else "user") is another one:
behind a proxy all have one address.
--docs DIR keeps texts that many chats begin with, such as documents in the system
message (Qwen4 and Qwen3.6): POST /v1/documents with "messages" (or "text", which is
one system message), and "tools" and "reasoning_effort" as in the chats that are to
come, has the engine read them once and write its state after them to a file of
--docs. A chat request that begins with the same messages then starts from there,
also after a restart; only when no chat in memory has them the file is read
(aarch64/tkfile.s). GET /v1/documents lists them, DELETE /v1/documents/ID removes one
and its file. A file holds its document: it can be read by the server's user only,
and its name says nothing of it. No chat is ever written there. Only programs on this
machine may see or change them, at 127.0.0.1, ::1 or localhost (not through a proxy,
and no page of a browser), or with --docs-key whoever has that key. Reading one takes
as long as in a chat; requests that come meanwhile go first after each part of it,
when the engine keeps more than one chat (--talks 2 or more: with one they would take
the place of what is read, and so they wait).
--cool C is for a board that gets too hot from a long text: it is read in parts of
some 20 seconds (256 to 2,048 tokens), and before each of them, and before every
answer, the server waits until the hottest of the system's thermal zones has at most
C degrees Celsius (four minutes at most). A document that is being read leaves that
time to the chats. While the board is hotter, a question that is being typed is not
read ("busy"). With --together the answers of others keep it warm: a new one would
wait until they are over. With --cool-beside C2 (at least C) it waits for C2 degrees
while others go on, and is read in parts of 256 tokens. One answer alone may keep the
board above that, so for one that waits the answers under way stand still, for three
seconds at most, then go on for four times as long or more; no answer stands still
for more than some 15 seconds in all.
With --hot-clock MHZ a board above --cool need not wait when nobody is being answered: the
limit of the clocks that may be faster than MHZ (the big cores') is lowered to it for what
is read, which then begins at up to --hot-cool C degrees (80), and for the first minute of
the answer. What begins at --cool or below has the full clocks. While the file FILE of
--hot-clock-off is there the server does as without it. It needs the right to write the
system's limits, and only one server at a time can have the key. What the limits are it
reads on a board of at most 75 degrees (a hotter one may have the kernel's own): one that
begins on a hotter board waits for that. They are put back when the server ends, and after a
kill by the next one or by `serve.py --restore-clock` (systemd: ExecStopPost=).
With --soc-rest FILE HI LO the engine itself looks at one sensor while it reads a text,
before each layer: at more than HI degrees it stands still until FILE shows LO at most,
which keeps a board that reads one long text after another below a limit. One such rest
lasts 20 seconds at most, those of one question's or document's text, in however many parts
it is read, 60 together (--soc-rest-most S ALL); then it is read on as without the option.
Nothing rests while other answers go on. The answer's "timings" say the ms ("rested_ms"),
and so does the line that the server writes about it.
SIGTERM and Ctrl-C end the server when the engine has done the token that it is at, or
the part of a text (up to 3,072 tokens): a service needs time for its end (systemd:
TimeoutStopSec=300). The engine itself does not hear them, and ends after that. When
the engine ends by itself the server does too, with status 1, or 3 when the NPU failed
or its driver or the GPU's did not answer, while the server is being ended too: look at the
kernel's log before a new start (RestartPreventExitStatus=3).
The template is rendered as text, so special-token strings inside messages
become those tokens (as with the Jinja templates of other servers; Qwen4's
reference encoder keeps them as text).
"""

import argparse
import codecs
import contextlib
import fcntl
import hashlib
import hmac
import io
import ipaddress
import json
import math
import os
import queue
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAGIC_READY, MAGIC_END, MAGIC_ERROR = 0xFFFFFFFC, 0xFFFFFFFF, 0xFFFFFFFE
MAGIC_BEGINS, MAGIC_OF = 0xFFFFFFFA, 0xFFFFFFFB         # of answers beside others: one begins; whose the next frame is
REQ = b"REQ1"
STOP_BYTE = b"S"
STOP_ONE = b"X"                 # with a u32, a talk's number: that answer, one of several
JOIN_BYTE = b"J"                # the answer in progress goes on beside others
NOBODY = 0xFFFFFFFF             # no talk has this number: STOP_ONE and this stop nothing (breathe)
LEFT_S = 900                    # an engine that says something and does not stop in this time is lost (before its first
                                # token it may be reading a long prompt that it cannot leave: that takes what it takes)
DRIVERS = re.compile(r"mali|kbase|rknpu|iommu", re.I)   # the lines of the NPU's and the GPU's drivers in the kernel's log
USUAL = re.compile(r"takes longer than time interval|switch iommu domain|[Ff]irmware|Register LUT|shader.present|"
                   r"PROGRESS_TIMEOUT is capped|Clearing BASE_MEM_UNCACHED_GPU", re.I)
                                # and those that mean nothing (the third and on: when the GPU is opened for the first time)
STAMP = re.compile(r"\[ *(\d+\.\d+)\] \S+ [^ :]+: ")      # what a line of that log begins with (-o short-monotonic)
CLIENT_S = 60                   # a client that takes or sends nothing for this long is gone (it may have left the
                                # network without a word, and the others wait for its answer to end)
BODY_MOST = 1 << 24             # bytes of a request's body
CHAT_MOST = 1 << 21             # and of a chat's or a completion's, or 64 for each position of a larger context: what fits is
                                # far less, and as objects, while its request waits for its turn, a body takes up to sixty
                                # times its bytes of the server's memory
KEEP = 1 << 13                  # request flag: the text goes on after the first tokens of an earlier one
DRAW = 1 << 17                  # request flag: before the text come the settings its tokens are drawn by (drawing)
TYPING = 1 << 18                # request flag: the start of a question that is still being typed
TALK = 1 << 19                  # request flag, with KEEP: of the talk whose number is given (else the last one)
FILE = 1 << 20                  # request flag: the text begins with the name of a file that has the state after a text
SAVE = 1 << 21                  # request flag, with FILE: that is written now, and nothing is run
ONE_PART = 1 << 22              # request flag: the text begins with a u32 n: of a long prompt n tokens, then the end with CUT
JOIN = 1 << 23                  # request flag: its answer goes on beside others
AS_SHORT = 1 << 25              # request flag: the experts in IQ4_XS are computed as in a run of fewer than 1,121 tokens
RESTS = 1 << 28                 # request flag: the text begins with a u32: the ms that it may rest (asm-llm --soc-rest)
FLAG_BITS = 26                  # the flags' bits that the engine has to know, from bit 0 on
PART = 200                      # characters of one that are read at a time: a request that comes meanwhile waits for them
TALK_S = 120                    # so long another client's chat keeps its place in the engine
# What a text has to go on with after a place in an earlier one, for its tokens up to there to be the same (Talk.marks):
ANYTHING = re.compile("")                       # after the template's last token
TURN_END = re.compile(r"<\|im_end\|>")          # after an answer
WORD_END = re.compile(r" |<\|im_end\|>")        # after a word of a question: a letter more would be another word
NO_SPACE = re.compile(r"\S")                    # before a question: a space would join the line's end in one token
STOPS = {0: "stop", 1: "length", 2: "length", 3: "length", 4: "length"}    # (3, 4: before its end; at a stop string: Output.hit)
STOPPED, CUT = 3, 4             # of them: by the server (stop), and that while a long prompt was read, which ended there
SAVED = 5                       # after a request with SAVE
NOT_THERE, NOT_WRITTEN, TOO_BIG = 4, 6, 7       # of the errors, those that such a request can have
EXIT_HW = 3                     # the engine's status when the NPU failed or a driver did not answer (constants.s)
NO_ROOM = 8                     # and one beside answers under way
FIT, UNFIT = (1, 2), 3          # what became of the file of a request, "file" of the end: the prompt began with it, or memory
                                # had as much; it was not fit to be used
LOCAL = re.compile(r"(?i)(localhost|127(\.\d{1,3}){3}|\[::1\])(:\d+)?")     # how a program on this machine names it (a page that
                                # got another name to lead here is not one)
SNAP_MIN = 64                   # the engine keeps the state before a chat's first question from so many tokens on (main.s)
USER = "<|im_start|>user\n"     # how that question begins
ERRORS = {1: "the prompt has no tokens",
          2: "the prompt does not fit the context",
          3: "the prompt text is too long",
          4: "there is nothing to go on from",
          5: "the engine does not know this kind of request: it is not of serve.py's version",
          6: "the file cannot be written",
          7: "there is no room for the file",
          8: "there is no room for it beside the other answers"}
THINK_IDS = {151936: (151667, 151668), 248320: (248068, 248069)}    # <think>, </think> by vocabulary
EFFORTS = ("xhigh", "high", "low", "off")
STOPS_MOST, STOP_CHARS = 16, 256        # stop strings of a request, and the characters of one: each token is looked at for all of
                                        # them, with as much of the text before it as the longest has
EFFORT_OF = {"none": "off", "minimal": "low", "medium": "high", "max": "xhigh"}         # the other names of OpenAI's API
# the words of Qwen4's template on tools, and the shape of a call in an answer
TOOLS_HEAD = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
"""
TOOLS_TAIL = """</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call>"""
CALL_START = "<tool_call>"
CALL = re.compile(r"<tool_call>\s*<function=([^>]{0,256})>(.*?)</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([^>]{0,256})>\n?(.*?)\n?</parameter>\s*(?=<parameter=|$)", re.S)
CALL_END = re.compile(r"</function>\s*</tool_call>")                # where a call can end, and a parameter: a beginning with no
PARAM_END = re.compile(r"</parameter>\s*(?=<parameter=|$)")         # end after it is looked at to the end of the text, each of
                                                                    # ten thousand of them, and no other thread runs meanwhile


def last(ends, s):
    """Where the last of them ends in s (0: there is none)."""
    at = 0
    for m in ends.finditer(s):
        at = m.end()
    return at


def drivers_said(since):
    """What the drivers of the NPU and the GPU have written to the kernel's log since that time (time.monotonic(): the
    clock of a board without a battery is set some seconds after its start, maybe by a year, and lines from before would
    count), but for the usual lines. None: it cannot be read here."""
    try:
        r = subprocess.run(["journalctl", "-k", "--no-pager", "-b", "-o", "short-monotonic"], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, errors="replace", timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode or r.stderr.strip():        # (without the right to: a hint there)
        return None
    said, stamped, late = [], False, False
    lines = [x for x in r.stdout.splitlines() if not x.startswith("-- ")]
    for x in lines:                             # (one without a time belongs to the one before it)
        if m := STAMP.match(x):
            stamped, late = True, float(m[1]) >= since
        if late and DRIVERS.search(x, m.end() if m else 0) and not USUAL.search(x):
            said.append(x)
    return said if stamped or not lines else None


class EngineGone(Exception):
    """The engine is no more, or takes no more requests (Engine.leave). engine: which, when it has closed its output."""
    engine = None


GONE_S = 30                     # an engine that has closed its output is gone after so long


def lost(engine, why):
    """What a thread does then: the server ends too, for whoever supervises both to start them anew: with status 1, or
    with the engine's own EXIT_HW, after which that should not be done. Not when it is just being ended (Engine.leave):
    main() sees to that, nor when the engine is left as it is (Engine.lose)."""
    if not engine.leaving and not engine.stuck:
        hw = engine.failed(GONE_S)              # (its memory goes back meanwhile)
        sys.stderr.write("engine gone: %s%s\n" % (why, ", after a failure of the NPU or the GPU" if hw else ""))
        if engine.clock:
            engine.clock.close()
        os._exit(EXIT_HW if hw else 1)


class ClientLeft(Exception):
    """Whoever asked closed the connection while the board cooled down."""


def utf8(s):
    """The bytes of a text. JSON can hold half a surrogate pair, UTF-8 cannot:
    a question mark for it."""
    return s.encode("utf-8", "replace")


def named(path, data):
    """The bytes of a request with FILE: the file's name before its text."""
    name = os.fsencode(path) + b"\0"
    return struct.pack("<I", len(name)) + name + data


THERMAL = "/sys/class/thermal"  # where the system says how hot it is
HOT_UNKNOWN = 999               # degrees that hottest() says when it cannot be read any more
COOL_S = 240                    # --cool: no longer than that before a part, which is as long as the engine reads
BESIDE_PART, BESIDE_SHARE = 256, 0.5    # --together: tokens of a new text read at once while answers go on, and what of
                                        # that time those then have before the next ones
BREATH_S, BREATH_MOST = 3, 15   # --cool-beside: for one that waits the answers under way stand still so many seconds at
                                # most, one answer so many in all
BREATH_SHARE, BREATH_AGAIN = 4, 30      # until they do so again they go on for so many times as long, or for so many
                                        # seconds when it did not help
READ_S = 22                     # in so many seconds, in passes of 256 tokens, eight of them at most
CPUFREQ = "/sys/devices/system/cpu/cpufreq"     # the limits of the clocks, a directory for each group of cores
HOT_MARK = "/run/serve-hot-clock.json"  # --hot-clock: what they were, while they are lowered
HOT_BACK_S = 60                 # so long after an answer's first word they are that again, or when the answer ends,
HOT_MOST_S = 180                # and so long after a part's begin in any case, whatever the engine does
HOT_SURE = 75                   # what they are is read on a board of at most so many degrees: on a hotter one the kernel lowers
LOOK_S = 60                     # the same files' numbers by itself. So long the server waits for that at its start


def hottest():
    """The temperature of the hottest of the system's thermal zones in degrees Celsius, 0 without any. HOT_UNKNOWN when none
    can be read any more (a process without a file left to open): nobody goes on as if the board were cold."""
    best = 0
    with contextlib.suppress(OSError):
        for zone in os.listdir(THERMAL):
            with contextlib.suppress(OSError, ValueError):
                if zone.startswith("thermal_zone"):
                    with open(os.path.join(THERMAL, zone, "temp")) as f:
                        best = max(best, int(f.read()) / 1000)
    if best or not hottest.seen:
        if hottest.lost:
            sys.stderr.write("the board's temperature can be read again\n")
        hottest.seen, hottest.lost = hottest.seen or best > 0, False
        return best
    if not hottest.lost:
        hottest.lost = True
        sys.stderr.write("the board's temperature cannot be read any more (%s): until it can, the board counts as hot\n" % THERMAL)
    return HOT_UNKNOWN


hottest.seen = hottest.lost = False     # it has been read once; it cannot be now


def first_line(path):
    with open(path) as f:
        return f.readline().strip()


def put_limits(limits):
    """Writes the clocks' limits, {file: kHz}. -> whether all of them could be written."""
    good = True
    for path, khz in limits.items():
        try:
            with open(path, "w") as f:
                f.write("%d\n" % khz)
        except OSError as e:
            good = False
            sys.stderr.write("the clock's limit %d kHz: %s\n" % (khz, e))
    return good


def throttled():
    """Whether the kernel holds the cores' clocks down by itself now: the limits that are read then are not the system's."""
    for name in os.listdir(THERMAL):
        with contextlib.suppress(OSError, ValueError):
            if name.startswith("cooling_device") and "cpufreq" in first_line(os.path.join(THERMAL, name, "type")) and \
                    int(first_line(os.path.join(THERMAL, name, "cur_state"))) > 0:
                return True
    return False


def hold_clock():
    """The file beside HOT_MARK, which is locked while a server runs that may lower the clocks. -> None: another one has it."""
    f = open(HOT_MARK + ".lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except BlockingIOError:
        f.close()


def restore_clock():
    """What a server with --hot-clock left lowered when it was killed is put back: HOT_MARK says what it was. A mark that
    cannot be read: the clocks' own maximum. -> what the limits are by that, {file: kHz}; None: they could not be put
    back, or a server runs that will do it."""
    if not os.path.exists(HOT_MARK):
        return {}
    try:
        mine = hold_clock()
    except OSError as e:
        sys.stderr.write("the clocks' limits that a server left lowered: %s\n" % e)
        return None
    if not mine:
        sys.stderr.write("the clocks' limits are lowered by a server that runs: it puts them back\n")
        return None
    with mine:
        return put_marked()


def put_marked():
    """restore_clock()'s work"""
    try:
        with open(HOT_MARK) as f:
            limits = {os.path.join(CPUFREQ, os.path.basename(name), "scaling_max_freq"): int(khz) for name, khz in json.load(f).items()}
        if not limits:
            raise ValueError("it is empty")
    except (OSError, ValueError, AttributeError, TypeError) as e:
        sys.stderr.write("%s: %s: the clocks' limits become their maximum\n" % (HOT_MARK, e))
        limits = {}
        for name in os.listdir(CPUFREQ):
            with contextlib.suppress(OSError, ValueError):
                limits[os.path.join(CPUFREQ, name, "scaling_max_freq")] = int(first_line(os.path.join(CPUFREQ, name, "cpuinfo_max_freq")))
    if not put_limits(limits):
        return None
    sys.stderr.write("the clocks' limits are put back that a server left lowered: %s MHz\n" % ", ".join("%d" % (k // 1000) for k in limits.values()))
    with contextlib.suppress(OSError):
        os.unlink(HOT_MARK)
    return limits


class Clock:
    """--hot-clock: the limit of the fast cores' clocks is lowered for a request that begins on a hot board (Engine.answer),
    and put back after it. The kernel lowers what the same files say by itself on a hot board (Rockchip's at 85 degrees, and
    any when it throttles): so what is put back is what they said on a cool one (look), or what restore_clock() has just
    written (known), never what is read later. HOT_MARK holds that while they are lowered."""

    def __init__(self, mhz, cool, off="", known=None):
        self.mhz, self.cool, self.off = mhz, cool, off
        self.lock = threading.Lock()
        self.timer, self.until = None, 0        # it puts them back; not later than then
        self.no = 0                     # which lowering this is: whose request has ended puts back no other's
        self.low = self.broken = self.closed = False    # they are lowered; it did not work, and is not tried again; close()
        self.full = {}                  # what they were: {file: kHz}; empty: not known yet
        self.paths = []                 # the files of the clocks that may be faster than MHZ
        for name in sorted(os.listdir(CPUFREQ)):
            here = os.path.join(CPUFREQ, name)
            if name.startswith("policy") and int(first_line(os.path.join(here, "cpuinfo_max_freq"))) > mhz * 1000:
                if str(mhz * 1000) not in first_line(os.path.join(here, "scaling_available_frequencies")).split():
                    raise ValueError("%s has no clock of %d MHz" % (name, mhz))
                self.paths.append(os.path.join(here, "scaling_max_freq"))
                with open(self.paths[-1], "r+"):        # (the right to write)
                    pass
        if not self.paths:
            raise ValueError("no clock goes above %d MHz" % mhz)
        self.mine = hold_clock()
        if not self.mine:
            raise ValueError("another server has it")
        t0 = time.monotonic()
        while not (self.look(known) or self.broken) and time.monotonic() - t0 < LOOK_S:
            pass                        # (a look takes half a second)
        if self.broken:
            raise ValueError("no clock's limit is above %d MHz" % mhz)

    def look(self, known=None):
        """-> whether the limits are known. They are read twice, half a second apart, on a board that is cool."""
        def cool():
            return hottest() <= HOT_SURE and not throttled()

        def read():
            return {path: int(first_line(path)) for path in self.paths}
        if self.full or self.broken:
            return not self.broken
        now = {path: khz for path, khz in (known or {}).items() if path in self.paths}
        if len(now) < len(self.paths):
            sure, now = cool(), read()
            time.sleep(0.5)
            if not (sure and now == read() and cool()):
                return False
        self.full = {path: khz for path, khz in now.items() if khz > self.mhz * 1000}
        self.broken = not self.full
        return not self.broken

    def may(self):
        return not self.broken and not (self.off and os.path.exists(self.off))

    def lower(self):
        """-> the number of this lowering, for back(); 0: they are not lowered. Only when it may()."""
        with self.lock:
            if self.closed or not self.look() or not self.later(HOT_MOST_S):    # (first what puts them back)
                return 0
            self.until = time.monotonic() + HOT_MOST_S
            if not self.low:
                try:
                    with open(os.open(HOT_MARK + ".new", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
                        json.dump({os.path.basename(os.path.dirname(path)): khz for path, khz in self.full.items()}, f)
                    os.replace(HOT_MARK + ".new", HOT_MARK)
                    self.low = True             # (from here on they may be)
                except OSError as e:
                    sys.stderr.write("--hot-clock: %s\n" % e)
                if not (self.low and put_limits(dict.fromkeys(self.full, self.mhz * 1000)) and self.are_low()):
                    self.broken = True
                    self.put_back()
                    sys.stderr.write("--hot-clock: the clocks cannot be lowered: from now on a hot board waits for --cool\n")
                    return 0
            self.no += 1
            return self.no

    def back(self, no=0, after=0):
        """They are put back, after so many seconds. no: of which lowering; not when there has been another since (0: any)."""
        with self.lock:
            if self.low and no in (0, self.no):
                after = min(after, self.until - time.monotonic())
                if after <= 0 or not self.later(after):
                    self.put_back()

    def close(self):
        """The server ends: they are put back, and nobody lowers them any more."""
        with self.lock:
            self.closed = True
            self.put_back()

    # what follows: self.lock held

    def are_low(self):
        for _ in range(20):
            with contextlib.suppress(OSError, ValueError):
                if all(int(first_line(path)) <= self.mhz * 1000 for path in self.full):
                    return True
            time.sleep(0.01)
        return False

    def later(self, after):
        """They are put back so many seconds from now, not when it was said before. -> False: nothing can do that."""
        def due():
            with self.lock:
                if self.timer is t:     # (not when it was called off while it waited for the lock)
                    self.put_back()
        t, before = threading.Timer(after, due), self.timer
        t.daemon = True
        try:
            t.start()
        except RuntimeError as e:       # (no more threads)
            sys.stderr.write("--hot-clock: %s\n" % e)
            return False
        self.timer = t
        if before:
            before.cancel()
        return True

    def put_back(self):
        if self.timer:
            self.timer.cancel()
        self.timer = None
        if self.low and not put_limits(self.full):
            self.later(60)              # (once more: they must not stay lowered)
        elif self.low:
            self.low = False
            with contextlib.suppress(OSError):
                os.unlink(HOT_MARK)


class Talk:
    """What is known of a conversation that the engine has."""

    def __init__(self, said="", marks=(), who=None):
        self.said = said        # its text with the last answer, as the template renders them
        self.marks = list(marks)        # places in it: (characters, the engine's tokens up to there, what must follow, a regexp)
        self.who = who          # who asked last, and when
        self.when = time.monotonic()
        self.tokens = 0         # that the engine has of it


class Going:
    """A request that the engine has."""

    def __init__(self, talk=None):
        self.talk = talk or Talk()      # what is known of its text's
        self.heard = queue.SimpleQueue()        # what the engine says to it, as run() yields it
        self.asked = self.begun = self.ended = False    # to stop; its first, its last frame is here
        self.part = False       # a question that is still being typed
        self.may = False        # its answer may go on beside others
        self.stood = 0.0        # seconds that it stood still for others (breathe)
        self.no = 0             # it does, by its talk's number
        self.others = 0         # so many answers were beside it when it was sent
        self.owed = self.told = False   # stop(): the engine is to be told once the request in its input has begun; it is told
        self.lost = None        # stop()'s timer
        self.turn = None        # its Turn, which is over when the answer ends or goes on beside others


class Turn:
    """A request's time with the engine to itself (Engine.lock): to its answer's end, or until that goes on beside others."""
    low = 0                     # --hot-clock: the last lowering of the clocks for it (Clock.lower)

    def __init__(self, engine):
        self.lock, self.has, self.go, self.count = engine.lock, False, Going(), engine.count
        self.read = 0           # tokens of a long prompt that are read so far (--wait-note says it)
        self.waits = None       # and what the request waits for while it has the turn, if for anything

    def __enter__(self):
        self.lock.acquire()
        self.has = True
        return self

    def over(self):
        """Once, whoever says it: the request's handler, or the thread that hears the engine (reads)."""
        with self.count:
            has, self.has = self.has, False
        if has:
            self.lock.release()

    def __exit__(self, *_):
        self.over()


class Engine:
    """One `asm-llm --serve` process. Requests take turns (self.lock); with --together an answer gives up its turn when
    another request comes, and goes on beside that one's. A thread (reads) hears what the engine says to each."""
    clock = None                # --hot-clock
    rests = None                # --soc-rest: the ms that the engine may rest while it reads one text (--soc-rest-most), in
                                # however many parts: each part is sent with what is left of them

    def __init__(self, argv, cpus=None, stderr=None):
        def pre():
            for s in signal.SIGINT, signal.SIGTERM, signal.SIGHUP:      # what ends a terminal's or a service's processes
                signal.signal(s, signal.SIG_IGN)                        # all at once: leave()
            signal.signal(signal.SIGPIPE, signal.SIG_IGN)               # (the server is gone: the engine ends in order)
            if cpus:
                os.sched_setaffinity(0, cpus)
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, preexec_fn=pre)
        old = "the engine is older than this serve.py: build it from the same sources"
        if struct.unpack("<I", self.read(4))[0] != MAGIC_READY:
            self.p.stdin.close()
            raise EngineGone(old)
        self.vocab, self.ctx, self.npu, self.npu_attention, self.threads, self.row_bytes, self.state_bytes = \
            struct.unpack("<7I", self.read(28))         # (the bytes that a token of a chat takes, and a snapshot)
        self.talks, knows, self.threads = self.threads >> 16, self.threads >> 8 & 255, self.threads & 255
        if knows < FLAG_BITS:           # (it would take the settings of a request for the start of its text)
            self.p.stdin.close()
            raise EngineGone(old)
        self.held = {"talks": 0, "tokens": 0, "mib": 0}         # the talks that the engine has after the last answer
        self.state = -(-self.state_bytes // max(self.row_bytes, 1))     # what a snapshot counts in their common room, and
        self.used = 0                                           # they all: in tokens (aarch64/talks.s)
        self.lock = threading.Lock()
        self.leaving = False            # leave() has been called
        self.shut = None                # when its output ended
        self.stuck = False              # the engine does not stop, and may not be killed: lose()
        self.began = time.monotonic()
        self.drivers = bool(self.npu) or any(a.startswith("--gpu") for a in argv)
        self.gone = None                # why the engine says nothing any more
        self.count = threading.Condition()      # of what follows; an answer beside others ends
        self.pen = threading.Lock()     # of the engine's input
        self.now = None                 # the request in progress that has the engine to itself
        self.beside = {}                # the answers that go on beside others, by their talks' numbers
        self.together = 1               # --together: so many at once
        self.waiting = 0
        self.served = 0         # answers
        self.yields = None      # a request that is stopped, to go on later, when another one comes
        self.documents = None   # --docs
        self.cool_to = self.cool_beside = 0     # --cool, --cool-beside
        self.breath_from = 0    # no breathe() before that (time.monotonic)
        self.speed = 60         # tokens a second of the last long text
        self.known = {}         # the engine's talks by their numbers: Talk, the one used last at the end (some that the
                                # engine has given up are still among them)
        threading.Thread(target=self.reads, daemon=True).start()

    def read(self, n):
        b = self.p.stdout.read(n)
        if len(b) != n:
            self.shut = time.monotonic()
            e = EngineGone("the engine closed its output")
            e.engine = self
            raise e
        return b

    def run(self, text, max_tokens, flags=0, draw=b"", client=None, go=None, path=None, yields=False, most=0, rested=0):
        """Yields ("token", id, bytes) and then ("end", stats) or
        ("error", code, prompt_tokens); before that maybe ("beside",): from
        there on the answer goes on beside others, and the next request may
        run. The caller holds self.lock until then. text:
        a str, or bytes as they go (with flags bit 16, u32 token IDs);
        flags as the engine's request frame (aarch64/main.s, "--serve");
        draw: drawing()'s settings; b"": those of the engine's own options;
        client: the socket of who asks: stop() when it closes during the prompt;
        go: the request, with what is known of the text's talk (marks: the places
        that it goes on from); path: a file that it may begin with; yields: any
        request that waits its turn stops this one; most: of a long prompt so many
        tokens are run, then it ends with CUT (0: all of it); rested: the ms that
        the engine rested in the parts of this text before (--soc-rest). Closed
        before its end, it stops the engine and hears the rest of the answer."""
        go = go or Going()
        data = text if isinstance(text, bytes) else utf8(text)
        if self.rests is not None:
            data, flags = struct.pack("<I", max(self.rests - rested, 0)) + data, flags | RESTS
        if most:
            data, flags = struct.pack("<I", most) + data, flags | ONE_PART
        if path:
            data, flags = named(path, data), flags | FILE
        go.may = self.together > 1 and not flags & (TYPING | SAVE)
        go.part = bool(flags & TYPING)
        if self.leaving:
            raise EngineGone("the server ends")
        with self.pen:                          # (who comes later finds it here: comes)
            with self.count:
                if self.gone:
                    raise EngineGone(self.gone)
                self.now = go
                self.yields = go if yields else None
                beside = go.may and (self.beside or self.waiting)
                go.others = len(self.beside)
            self.write(REQ + struct.pack("<III", len(data), max_tokens, flags | (DRAW if draw else 0) |
                                         (JOIN if beside and not most else 0)) + draw + data + (JOIN_BYTE if beside and most else b""))
        if yields and self.waiting:
            self.stop(go)
        left = False
        try:
            while not go.ended:
                try:
                    ev = go.heard.get(timeout=0.25 if client and not left else None)
                except queue.Empty:
                    left = has_left(client)
                    if left:
                        self.stop(go)
                    continue
                if isinstance(ev, EngineGone):
                    go.ended = True
                    raise ev
                go.ended = ev[0] in ("end", "error")
                yield ev
        finally:
            with self.count:                    # (nobody stops it from now on)
                self.yields = None if self.yields is go else self.yields
            if not go.ended:
                self.stop(go)
                while not isinstance(ev := go.heard.get(), EngineGone) and ev[0] not in ("end", "error"):
                    pass
                go.ended = True
            with self.count:
                if go.lost:
                    go.lost.cancel()
                    go.lost = None

    def write(self, b):
        """To the engine (self.pen held)."""
        try:
            self.p.stdin.write(b)
            self.p.stdin.flush()
        except OSError as e:
            raise EngineGone(str(e))

    def comes(self):
        """A request comes, and waits for its turn: the answer in progress makes way for it."""
        with self.count:
            self.waiting += 1
            yields = self.yields
        if yields:
            self.stop(yields)
        elif self.together > 1:
            with self.pen, contextlib.suppress(EngineGone):
                with self.count:
                    now = self.now
                if now and now.may and not now.asked:
                    self.write(JOIN_BYTE)

    def reads(self):
        """The thread that reads what the engine says, and tells it to whom it is for."""
        try:
            while True:
                a, b = struct.unpack("<II", self.read(8))
                go = self.now
                if a == MAGIC_BEGINS:
                    n_prompt, _ = struct.unpack("<II", self.read(8))
                    with self.count:
                        self.beside[b], self.now, go.no = go, None, b
                        self.holds(b, go.talk, n_prompt)
                        asked = go.asked
                    if asked:                   # (that byte was for an answer that has its turn)
                        self.stop(go)
                    self.owes()
                    if go.turn:                 # (not when its handler gets there: that may be far behind what the engine has
                        go.turn.over()          # said, or wait for a client that takes nothing, and the next request with it)
                    go.heard.put(("beside",))
                    continue
                if a == MAGIC_OF:
                    go = self.beside[b]
                    a, b = struct.unpack("<II", self.read(8))
                ev = self.event(go, a, b)
                with self.count:
                    go.begun = True
                    if ev[0] != "token":
                        if go.no:
                            del self.beside[go.no]
                        else:
                            self.now = None
                        self.count.notify_all()
                    self.hurry(go)
                if ev[0] != "token" and not go.no:
                    self.owes()
                if ev[0] == "end" and ev[1]["stop"] != CUT and go.turn:     # (an answer's end: nothing of it is run after that)
                    go.turn.over()
                go.heard.put(ev)
        except (EngineGone, OSError, struct.error, KeyError, AttributeError) as e:
            with self.count:                    # (the last three: out of step, which is as bad)
                self.gone = str(e) or type(e).__name__
                all_of = list(self.beside.values()) + ([self.now] if self.now else [])
                self.count.notify_all()
            for go in all_of:
                go.heard.put(EngineGone(self.gone))

    def hot(self):
        """Whether the board has to cool down before it reads on (--cool; --cool-beside: while other answers go on)."""
        return self.cool_to and hottest() > (self.cool_beside if self.beside and self.cool_beside else self.cool_to)

    def reads_hot(self, late):
        """--hot-clock: nobody else is answered, and the board is above --cool: with at most --hot-cool degrees, or when the
        request has waited for long enough (late), it reads on at the lower clocks. -> the number of their lowering
        (Clock.lower) and the temperature; 0, 0: they are not lowered for it. What begins cool has the full clocks, and so
        has everything while the file of --hot-clock-off is there."""
        if not self.clock or self.beside or self.leaving:
            return 0, 0
        now = hottest()
        if now <= self.cool_to or not self.clock.may():
            self.clock.back()
            return 0, 0
        no = self.clock.lower() if now <= self.clock.cool or late else 0
        return no, now if no else 0

    def breathe(self, client=None):
        """One answer alone keeps the board hotter than --cool-beside, and a second without work cools its hottest place by
        ten degrees: so the answers that go on stand still for the request that has the engine's turn, until it may be read.
        -> whether the board is cool enough now. The caller holds self.lock: nothing is read meanwhile, and the passes of
        answers use neither the NPU nor the GPU. No signal does it, which others send too: between two passes the engine
        takes the order to stop one answer, and waits for its number; that comes when it may go on, and is nobody's. If
        this server dies meanwhile the engine finds its input closed, and ends. It is over at once when the one that waits
        leaves, or one of those that stand has to be stopped: that needs the engine's input too."""
        t0 = time.monotonic()
        with self.count:
            stand = list(self.beside.values())
        if not (self.cool_beside and stand) or t0 < self.breath_from or max(go.stood for go in stand) >= BREATH_MOST:
            return False
        with self.pen:
            self.write(STOP_ONE)
            try:
                while (hot := self.hot()) and self.beside and not self.leaving and time.monotonic() - t0 < BREATH_S:
                    if any(go.asked and not go.told for go in stand) or client and has_left(client):
                        break
                    time.sleep(0.1)
            finally:
                self.write(struct.pack("<I", NOBODY))
        took = time.monotonic() - t0
        for go in stand:
            go.stood += took
        self.breath_from = t0 + took + (BREATH_AGAIN if hot and took >= BREATH_S else took * BREATH_SHARE)
        return not hot

    def a_part(self):
        """How many tokens of a long text are read at once: with --cool those between two such breaks, while other answers
        go on those between two turns of theirs; 0: all."""
        if self.beside:
            return BESIDE_PART
        return min(max(int(self.speed * READ_S / 256), 1), 8) * 256 if self.cool_to else 0

    def event(self, go, a, b):
        """The engine's next frame, as run() yields it: a, b: its first two words, go: whose it is."""
        if a == MAGIC_END:
            b, rested = b & 255, b >> 8             # (why it ended, and the ms of its rests)
            n_prompt, n_gen, t_prompt, t_gen, npu, cached, talks, tokens, states, gone = struct.unpack("<IIQQ6I", self.read(48))
            no, npu, file = npu >> 8, npu & 1, npu >> 1 & 3
            if b != SAVED:                          # (that is of no talk's tokens)
                with self.count:
                    self.held = {"talks": talks, "tokens": tokens,
                                 "mib": (tokens * self.row_bytes + states * self.state_bytes) >> 20}
                    self.used = tokens + states * self.state
                    if b == CUT:                    # (what comes after that is not in the engine)
                        go.talk.marks = [m for m in go.talk.marks if m[1] <= n_prompt]
                    self.holds(no, go.talk, n_prompt + n_gen)
                    self.served += not go.part and b != CUT     # (a part of a question is no answer)
                    if n_prompt - cached >= 256:    # (its rests are no reading: a_part() must not shrink for them)
                        self.speed = (n_prompt - cached) / max(t_prompt / 1e9 - rested / 1e3, 0.001)
            return ("end", {"stop": b, "prompt_tokens": n_prompt, "completion_tokens": n_gen,
                            "prompt_s": t_prompt / 1e9, "decode_s": t_gen / 1e9, "npu": npu,
                            "cached_tokens": cached, "given_up": gone, "file": file, "talk": no, "rested_ms": rested})
        if a == MAGIC_ERROR:
            n_prompt, _ = struct.unpack("<II", self.read(8))
            if b == NO_ROOM:                        # (it may have been read in the place of a talk, nobody says of which:
                with self.count:                    # any but those whose answers go on)
                    self.known = {no: t for no, t in self.known.items() if no in self.beside}
            return ("error", b, n_prompt)
        return ("token", a, self.read(b))

    def holds(self, no, talk, tokens):
        """The engine's talk of this number is this one from now on, whatever it was before (self.count held). To be said before
        the next request can name it: at an answer's end, or when it goes on beside others."""
        talk.tokens, talk.when = tokens, time.monotonic()
        self.known.pop(no, None)
        self.known[no] = talk
        while len(self.known) > 4 * max(self.talks, 1):
            del self.known[next(iter(self.known))]

    def goes_on(self, text):
        """-> the number of the talk that text goes on, and the marks that it
        goes on from: of all of them the talk with the last such place"""
        best = 0, []
        with self.count:
            known = list(self.known.items())
        for no, t in known:
            marks = [m for m in t.marks if len(text) > m[0] and m[2].match(text, m[0]) and text.startswith(t.said[:m[0]])]
            if marks and (not best[1] or marks[-1][0] >= best[1][-1][0]):
                best = no, marks
        return best

    def answer(self, text, max_tokens, flags=0, draw=b"", client=None, who=None, chat=True, turn=None):
        """run() of a request's text, as often as it takes (self.lock held). Of a chat's that goes on from a place that the
        engine has of it (marks) only what follows is sent, after the engine's own tokens. When it begins with a document's
        (--docs), its file is named: the engine uses that when it has less of the text itself. With --cool the board cools
        down first, and again after each part of a long text. ClientLeft: meanwhile. For a part of a question (flags TYPING)
        nothing is waited for, and nothing is run twice. turn: its Turn, which is over with ("beside",).
        With --hot-clock what a part of it has lowered is put back when it is over, in whatever way."""
        turn = turn or Turn(self)
        try:
            yield from self.in_parts(text, max_tokens, flags, draw, client, who, chat, turn)
        finally:
            if turn.low:
                self.clock.back(turn.low)

    def in_parts(self, text, max_tokens, flags, draw, client, who, chat, turn):
        """answer()'s work"""
        doc = self.documents.find(text) if chat and self.documents else None
        typed = flags & TYPING
        waited, rested, read_s, cached, from_file, unfit = 0, 0, 0, None, False, False
        reached, further, full, theirs = 0, True, False, 0
        hot_s, hot_c = 0, 0                     # --hot-clock: the seconds of reading in the lower clocks, and the most degrees
        while True:
            until = time.monotonic() + theirs   # (after a part of a long text: the others' answers go on)
            turn.waits = "a place beside the others"
            with self.count:
                while self.beside and not self.leaving and (left := until - time.monotonic()) > 0:
                    self.count.wait(min(left, 0.5))
                    if client and has_left(client):
                        raise ClientLeft()
            with self.count:                    # (a place beside the others)
                while not typed and self.beside and (full or len(self.beside) >= self.together) and not self.leaving:
                    self.count.wait(0.5)
                    full = full and len(self.beside) >= full
                    if client and has_left(client):
                        raise ClientLeft()
            t0 = time.monotonic()               # (that wait is not one for the board, which may be hot after it)
            part, low = self.a_part(), 0        # low: which lowering of the clocks this part is read in
            turn.waits = "the board to cool down" if self.cool_to and not typed else None
            while self.cool_to and not typed:
                if client and has_left(client):
                    raise ClientLeft()
                part = self.a_part()    # (before the look at the heat: the others may leave meanwhile, and alone it is larger)
                late = time.monotonic() - t0 >= COOL_S
                low, degrees = self.reads_hot(late)
                if low or self.leaving or not self.hot() or late or self.breathe(client):
                    break
                time.sleep(0.2)
            waited += time.monotonic() - t0
            turn.waits = None
            if low:
                turn.low, hot_c = low, max(hot_c, degrees)
            hot = low
            no, marks = self.goes_on(text) if chat else (0, [])
            chars, tokens, _ = marks[-1] if marks else (0, 0, None)
            data = (struct.pack("<II", tokens, no) if marks else b"") + utf8(text[chars:])
            most = part if further else 0
            # What is read in parts is so AS_SHORT, and so is a chat with a document (its file may not fit). The other way reads a
            # question of one part 3.5 % sooner, and these 2 %, two parts with words a little further from the exact ones. (Before
            # the first part: some three letters a token; the engine ends a part only when more than an eighth of it is left.)
            parts = reached or doc or most and len(text) - chars > 3 * (most + most // 8)
            turn.go = go = Going(Talk(text if chat else "", marks, who))
            go.turn = turn
            with contextlib.closing(self.run(data, max_tokens, flags | (KEEP | TALK if marks else 0) | (AS_SHORT if parts else 0), draw, client,
                                             go, self.documents.path(doc["id"]) if doc else None,
                                             yields=bool(typed), most=most, rested=rested)) as events:
                for ev in events:
                    if ev[:2] == ("error", 4) and marks:                # (the engine has that chat no more)
                        with self.count:
                            self.known.pop(no, None)
                        if not typed:
                            break
                    if ev[:2] == ("error", NO_ROOM) and not typed:      # (once one of the others has ended: they may
                        with self.count:                                # all have, since the engine said it)
                            full = len(self.beside)
                        if full or go.others:
                            break
                    if ev[0] == "token" and low:
                        self.clock.back(low, HOT_BACK_S)        # (the answer goes on in them for a while)
                        low = 0
                    if ev[0] == "beside":
                        turn.over()
                        continue
                    if ev[0] == "end":
                        end = ev[1]
                        from_file = from_file or end["file"] == FIT[0]
                        if end["file"] == UNFIT:
                            doc, unfit = None, True
                        rested += end["rested_ms"]
                        read_s, cached = read_s + end["prompt_s"], end["cached_tokens"] if cached is None else cached
                        hot_s += end["prompt_s"] if hot else 0
                        if end["stop"] == CUT and not go.asked and not typed:         # (nobody stopped it: there is more to read,
                            theirs = end["prompt_s"] * BESIDE_SHARE
                            self.breath_from += end["prompt_s"]     # (they did not go on while it was read)
                            reached, further = end["prompt_tokens"], end["prompt_tokens"] > reached     # all at once if a part
                            if turn:
                                turn.read = reached
                            break                                                       # came no further than the one before it)
                        end.update(prompt_s=read_s, cached_tokens=cached, cooled_s=waited if self.cool_to else None, from_file=from_file, rested_ms=rested,
                                   stood_s=go.stood, hot_s=hot_s if self.clock else None, hot_c=hot_c)
                        if unfit and end["stop"] != CUT:                # (this chat has the document's state now, as a rule)
                            threading.Thread(target=self.documents.renew, args=(text,), daemon=True).start()
                    yield ev
                else:
                    return

    def save(self, text, path, most):
        """The state after a text that a talk has into the file at path, which
        is there and empty, of at most so many MiB (self.lock held). -> the
        end, or the error (NOT_THERE: no talk has it)."""
        *_, last = self.run(text, most, SAVE, path=path)
        return last

    def read_ahead(self, text, start, who, client):
        """Runs the start of a question that is still being typed: text is the
        chat's up to what is typed now, which begins at start. It ends before
        a space that follows a word: up to there the tokens are the same
        whatever comes next. -> the answer to the client."""
        if self.waiting or self.beside or self.hot() or not self.lock.acquire(blocking=False):
            return {"read": 0, "busy": True}
        try:
            others = [t.who not in (None, who) and time.monotonic() - t.when < TALK_S for t in list(self.known.values())]
            if sum(others[-max(self.talks, 1):]) >= max(self.talks, 1):
                return {"read": 0, "busy": True}        # (every chat begins alike: a mark there is no sign of theirs)
            no, marks = self.goes_on(text)
            done, tokens, _ = marks[-1] if marks else (0, 0, None)
            ends = [i for i in range(start + 1, len(text)) if text[i] == " " and not text[i - 1].isspace()]
            if text[start:start + 1].strip():       # (what comes before the question)
                ends.insert(0, start)
            ends = [i for i in ends if i > done]
            near = max(done, start) + PART
            if not ends or ends[0] > near + PART:   # (nothing new, or too much at once: a text without spaces)
                return {"read": max(done - start, 0)}
            end = max([i for i in ends if i <= near] or ends[:1])
            if any(others) and self.talks > 1:      # beside all that the talks hold, but for the client's own, when it is that
                t = self.known.get(no)              # one that goes on; a letter is a token at most, a sign of another kind four
                mine = t.tokens if marks and t.who == who and marks[-1] in t.marks[-2:] else 0
                more = sum(1 if c < "\u0800" else 4 for c in text[done:end])
                if self.used - mine + tokens + more + 1 > self.ctx + self.talks * self.state:
                    return {"read": max(done - start, 0), "busy": True}
            turn = Turn(self)
            for ev in self.answer(text[:end], 1, TYPING, client=client, who=who, turn=turn):
                if ev[:2] == ("error", 4):              # (that chat is gone: the next part is looked at as one of a new chat)
                    return {"read": 0}
                if ev[0] == "error":
                    return {"read": max(done - start, 0), "error": ERRORS.get(ev[1], "engine error %d" % ev[1])}
            if ev[1]["stop"] == CUT:                    # (somebody waits, or, with --cool, that was a part of a long text before
                return {"read": 0, "busy": True}        # the question: the next request goes on from there)
            self.mark(turn.go.talk, text[:end], None, ev[1]["prompt_tokens"], 0, NO_SPACE if end == start else WORD_END)
            return {"read": end - start, "more": end < ends[-1], "tokens": ev[1]["prompt_tokens"],
                    "ms": round(ev[1]["prompt_s"] * 1e3, 1)}
        finally:
            self.lock.release()

    def mark(self, talk, text, answer, prompt_tokens, completion_tokens, follows=ANYTHING):
        """After answer(): the places at the end of its text and of the answer
        (as the template renders it before the turn's end; None: when that is
        not the text of its tokens). follows: what the text has to go on with
        for its tokens to stay those of the whole."""
        with self.count:
            talk.said = text + (answer or "")
            talk.marks.append((len(text), prompt_tokens, follows))
            if answer is not None:
                talk.marks.append((len(talk.said), prompt_tokens + completion_tokens, TURN_END))

    def stop(self, go):
        """Stops a request after its current token, or after the
        part of its prompt that runs. An engine that does not end it in LEFT_S
        from its first frame on is lost (lose): then run() raises EngineGone,
        and nobody gets what it still had to say. An answer beside others is
        named by its talk's number. While the engine has a request that has not
        begun, that one may get the number of an answer which has just ended,
        and would be stopped in its place: until it has begun the stop is owed.
        LEFT_S goes on meanwhile, and begins anew when the engine is told."""
        with self.count:
            go.asked = True
            self.hurry(go)
        try:
            with self.pen:
                with self.count:
                    no, over = go.no, self.now is not go and self.beside.get(go.no) is not go or go.told
                    was, go.owed = go.owed, bool(no and self.now) and not over
                    go.told = go.told or bool(no) and not over and not go.owed
                    if was and go.told and go.lost:
                        go.lost.cancel()
                        go.lost = None
                    if not over:
                        self.hurry(go)
                if not over and not go.owed:
                    self.write(STOP_ONE + struct.pack("<I", no) if no else STOP_BYTE)
        except EngineGone:
            self.lose()

    def owes(self):
        """The stops that are owed (reads: no request that has not begun is in the engine's input, and none can come before
        this one's handler hears of its begin or its end)."""
        with self.count:
            owed = [go for go in self.beside.values() if go.owed]
        for go in owed:
            self.stop(go)

    def lose(self):
        """An engine that does not stop: it is killed, and the server ends (lost). Not when the driver of the NPU or the GPU
        has reported something since it began, or nobody can tell: to kill a process whose job the driver has lost can
        take the NPU and the GPU from every other one until the board is started anew. Then both stay as they are, for
        somebody to look at, and every request is told so."""
        said = drivers_said(self.began) if self.drivers else []
        if said == []:
            self.p.kill()
            return
        with self.count:
            if self.gone:
                return
            self.stuck = True
            self.gone = "the engine does not stop, and is not killed: " + (
                "the kernel's log has lines of the NPU's or the GPU's driver" if said else "the kernel's log cannot be read")
            all_of = list(self.beside.values()) + ([self.now] if self.now else [])
            self.count.notify_all()
        sys.stderr.write("%s; process %d\n%s" % (self.gone, self.p.pid, "".join("  %s\n" % x for x in (said or [])[-20:])))
        for go in all_of:
            go.heard.put(EngineGone(self.gone))

    def leave(self):
        """The server ends: the requests in progress are stopped, no other is run, and the engine, when its input is closed,
        ends by itself. A job that it has on the NPU or the GPU is over by then; with a signal it would not be."""
        self.leaving = True
        while True:
            with self.count:
                all_of = list(self.beside.values()) + ([self.now] if self.now else [])
                if not all_of or self.gone:
                    break
            for go in all_of:
                self.stop(go)           # (again: one that comes before a request's first byte is none)
            time.sleep(0.5)
        with self.lock, contextlib.suppress(OSError):
            self.p.stdin.close()
        while self.p.poll() is None and not (self.shut and time.monotonic() - self.shut > GONE_S):
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.p.wait(1)

    def failed(self, wait=0):
        """Whether the NPU or the GPU was why it ended (after at most so many seconds): it says so, or its output is closed
        and the process still there: a call of a driver holds one of its threads (npu.s: hw_end)."""
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.p.wait(wait)
        return self.p.returncode == EXIT_HW or self.p.returncode is None and bool(self.shut)

    def hurry(self, go):
        """LEFT_S begins when the engine is asked to stop and has said something (self.count held)."""
        if go.asked and go.begun and not go.ended and not go.lost:
            go.lost = threading.Timer(LEFT_S, self.lose)
            go.lost.daemon = True
            go.lost.start()


class NotKept(Exception):
    """A document that cannot be kept: the status of the answer, and why."""


class Documents:
    """--docs: texts that chats begin with, each with the engine's state after it in a file of its own
    (aarch64/tkfile.s), made for it by POST /v1/documents. What is known of a document is in the front of its
    file, where the engine leaves room: "chars" and "sha256" are the length and the hash of its text, by which
    a chat that begins with it is known. The text itself is in the file as tokens."""

    ID = re.compile(r"doc-[0-9a-f]{24}")
    MAGIC = b"ASMTALK1"
    FRONT, FRONT_BYTES = 1024, 3072
    low = 0                     # --hot-clock: the last lowering of the clocks for the document that is read

    def __init__(self, folder, engine, most, spare):
        self.folder, self.engine = os.path.abspath(folder), engine
        self.most, self.spare = most << 20, spare << 20         # bytes that all of them may have, that stay free on the disk
        self.lock = threading.Lock()    # of known and making
        self.turn = threading.Lock()    # they are read one after the other: two would take each other's place in the engine
        self.known = {}                 # by their ids
        self.making = set()             # of the texts whose files are being made: lengths and hashes
        os.makedirs(self.folder, 0o700, exist_ok=True)
        self.mine = os.open(self.folder, os.O_RDONLY | os.O_DIRECTORY)
        if os.fstat(self.mine).st_mode & 0o022:
            raise ValueError("%s: others may change what is in it (chmod go-w)" % self.folder)
        try:
            fcntl.flock(self.mine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ValueError("%s: another server keeps its documents there" % self.folder)
        for name in sorted(os.listdir(self.folder)):
            stem, kind = os.path.splitext(name)
            if not self.ID.fullmatch(stem):
                continue
            path = os.path.join(self.folder, name)
            if kind == ".part":                         # (a server that ended while it was written)
                os.unlink(path)
            elif kind == ".state":
                doc = self.front(path)
                if doc and doc["id"] == stem:
                    self.known[stem] = doc
                else:
                    sys.stderr.write("%s is no document's file, it is left alone\n" % path)

    def path(self, no, kind=".state"):
        return os.path.join(self.folder, no + kind)

    def front(self, path):
        """What is known of the document in a file; None: it is no such file."""
        try:
            with open(path, "rb") as f:
                head = f.read(self.FRONT + self.FRONT_BYTES)
            doc = json.loads(head[self.FRONT:].split(b"\0", 1)[0])
            if head.startswith(self.MAGIC) and all(isinstance(doc[k], int) for k in ("chars", "tokens", "created")) and \
                    all(isinstance(doc[k], str) for k in ("id", "name", "sha256")):
                return doc
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def find(self, text):
        """-> the longest document that a text goes on from, or None"""
        with self.lock:
            known = {(d["chars"], d["sha256"]): d for d in self.known.values()}
        so_far, at, best = hashlib.sha256(), 0, None
        for chars in sorted({c for c, _ in known if c < len(text)}):
            so_far.update(utf8(text[at:chars]))
            at, best = chars, known.get((chars, so_far.hexdigest()), best)
        return best

    def room(self, no):
        """The bytes that the file of the document no may have, in the place of the one that it has."""
        used = 0
        with os.scandir(self.folder) as files:
            for f in files:
                if f.name != no + ".state":
                    with contextlib.suppress(OSError):      # (one that goes meanwhile)
                        used += f.stat(follow_symlinks=False).st_size
        disk = os.statvfs(self.folder)
        return min(self.most - used, disk.f_bavail * disk.f_frsize - self.spare)

    def keep(self, text, name="", client=None, read=True, new=True):
        """Makes the file of a text, anew when the one that there is does not fit the engine any more. The engine
        reads what it does not have of the text; requests that come meanwhile go first after each part of that.
        client: the socket of who asks: the reading ends when it closes. read: False: only when the engine has it
        all; new: False: only in the place of a file that there is. -> what is known of it"""
        key, mine = (len(text), hashlib.sha256(utf8(text)).hexdigest()), False
        with self.lock:
            if key in self.making:
                raise NotKept(409, "this document is being read already")
            self.making.add(key)
        try:
            while read and not mine:
                mine = self.turn.acquire(timeout=0.2)
                if client and has_left(client):
                    raise NotKept(499, "the client left")
            with self.lock:
                old = next((d for d in self.known.values() if (d["chars"], d["sha256"]) == key), None)
            return self.make(text, key, name, client, read, new, old)
        finally:
            if mine:
                if self.low:
                    self.engine.clock.back(self.low)
                self.low = 0
                self.turn.release()
            with self.lock:
                self.making.discard(key)

    def make(self, text, key, name, client, read, new, old):
        """keep()'s work; key: the text's length and hash; old: what is known of the file that there is, or None"""
        eng, t0, ran, rested = self.engine, time.monotonic(), 0, 0
        doc = {"id": old["id"] if old else "doc-" + uuid.uuid4().hex[:24], "name": name or (old["name"] if old else ""),
               "created": int(time.time()), "chars": key[0], "sha256": key[1]}
        part, file = self.path(doc["id"], ".part"), self.path(old["id"]) if old and read else None
        try:
            os.close(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
            with eng.lock:
                while True:
                    if not file:                    # (one that there is may still be fit: that is looked at first)
                        end = eng.save(text, part, max(self.room(doc["id"]) >> 20, 1))
                        if end[0] == "end":
                            break
                        self.may_read(doc["id"], *end[1:], ran if read else None)
                    self.others_first(client)       # (the file is for a prompt that goes on after the text)
                    *_, end = eng.run(text + USER if file else text, 1, TYPING | AS_SHORT, client=client, go=Going(Talk(text)), path=file,
                                      yields=eng.talks > 1, most=eng.a_part(), rested=rested)
                    if end[0] == "error":
                        raise NotKept(400, ERRORS.get(end[1], "engine error %d" % end[1]))
                    rested += end[1]["rested_ms"]
                    if file and end[1]["file"] in FIT and doc["name"] == old["name"]:
                        os.unlink(part)
                        return old
                    file, ran = None, ran + end[1]["prompt_tokens"] - end[1]["cached_tokens"]
            doc["tokens"] = end[1]["prompt_tokens"]
            with open(part, "r+b") as f:
                f.seek(self.FRONT)
                f.write(json.dumps(doc).encode() + b"\0")
                f.flush()
                os.fsync(f.fileno())
            with self.lock:
                if not new and doc["id"] not in self.known:
                    raise NotKept(410, "it was deleted meanwhile")
                os.replace(part, self.path(doc["id"]))
                self.known[doc["id"]] = doc
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(part)
            raise
        with contextlib.suppress(OSError):          # (it is there, for as long as the power is)
            os.fsync(self.mine)
        sys.stderr.write("%s kept: %d tokens, %d MiB, in %.1f s%s\n" % (doc["id"], doc["tokens"], self.size(doc["id"]) >> 20,
                                                                     time.monotonic() - t0,
                                                                     ", %.1f s of rests" % (rested / 1e3) if rested >= 500 else ""))
        return doc

    def may_read(self, no, error, tokens, ran):
        """After save()'s error for the document no: NotKept, unless the engine only has to read it. ran: the tokens that it
        has run of it so far; None: it is not to be read."""
        if error != NOT_THERE:
            raise NotKept(507 if error in (NOT_WRITTEN, TOO_BIG) else 400, ERRORS.get(error, "engine error %d" % error))
        need, room = tokens * (self.engine.row_bytes + 4) + self.engine.state_bytes + (1 << 20), self.room(no)
        if need > room:
            raise NotKept(507, "its file takes %d MiB, there is room for %d" % (need >> 20, max(room, 0) >> 20))
        if tokens < SNAP_MIN:
            raise NotKept(400, "%d tokens: fewer than %d are read sooner than a file" % (tokens, SNAP_MIN))
        if ran is None:
            raise NotKept(503, "the engine does not have the document's state any more")
        if ran > 3 * tokens:
            raise NotKept(503, "the chats of others take the place of what is read of it")

    def others_first(self, client):
        """Before a part of a document is read (the engine's lock held): the requests that wait get their answers, and with
        --cool the board cools down (or the clocks are lowered: --hot-clock, as in answer()). An engine with one talk (--talks 1)
        would lose what it has read: then nobody goes first."""
        eng, waited = self.engine, 0
        while True:
            if client and has_left(client):
                raise NotKept(499, "the client left")
            others = eng.talks > 1 and (eng.waiting or eng.beside) and not eng.leaving
            low = 0 if others else eng.reads_hot(waited >= COOL_S)[0]
            self.low = low or self.low
            if low or eng.leaving or not others and (waited >= COOL_S or not eng.hot()):
                return
            if eng.talks > 1:
                eng.lock.release()
            try:
                time.sleep(0.02 if others else 0.2)             # (a lock is nobody's turn)
            finally:
                if eng.talks > 1:
                    eng.lock.acquire()
            waited += 0 if others else 0.2

    def renew(self, text):
        """After a chat whose document's file was not fit (another model, a damaged one): the engine has the document's
        state now, from that chat, unless a question of the user is in the document itself: then it is read once more.
        In a thread of its own, when it is its turn."""
        doc = self.find(text)
        if doc:
            text = text[:doc["chars"]]
            try:
                try:
                    self.keep(text, read=False, new=False)
                except NotKept as e:
                    if e.args[0] != 503:
                        raise
                    self.keep(text, new=False)
            except (NotKept, OSError) as e:
                sys.stderr.write("%s is not written anew: %s\n" % (doc["id"], e.args[-1]))
            except EngineGone as e:
                lost(self.engine, e)

    def drop(self, no):
        """-> whether there was such a document; it and its file are gone. OSError: the file is not, and so it stays"""
        with self.lock:
            if no not in self.known:
                return False
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self.path(no))
            del self.known[no]
            return True

    def size(self, no):
        try:
            return os.stat(self.path(no)).st_size
        except OSError:
            return 0

    def told(self, doc):
        """A document as the API has it."""
        return {"id": doc["id"], "object": "document", "name": doc["name"], "created": doc["created"],
                "tokens": doc["tokens"], "bytes": self.size(doc["id"])}


def has_left(client):
    """Whether a client has closed its end of the connection: also when bytes that it has sent before lie there unread, and
    whatever the socket's number is (select() takes none from 1024 on)."""
    try:
        look = select.poll()
        look.register(client, select.POLLIN | select.POLLRDHUP)
        seen = look.poll(0)
        return bool(seen) and (seen[0][1] != select.POLLIN or not client.recv(1, socket.MSG_PEEK))
    except OSError:
        return True


JSON_DEPTH = 128        # arrays and objects inside each other in a request's body and in a call's arguments, the outermost too


def check_depth(value, left=JSON_DEPTH):
    """ValueError when arrays and objects lie deeper inside each other than JSON_DEPTH. What Python's own json reads and
    writes depends on its version (3.14 takes thousands of levels where older ones raise RecursionError), and what the
    server takes should not."""
    if isinstance(value, (dict, list)):
        if not left:
            raise ValueError("JSON nested too deep")
        for child in value.values() if isinstance(value, dict) else value:
            if isinstance(child, (dict, list)):     # (no call for what is no container: a body may have a million numbers)
                check_depth(child, left - 1)


def tojson(x):
    return json.dumps(x, ensure_ascii=False)


def text_of(content, thought=False):
    """A message's content (thought: its reasoning) as Qwen4's template writes
    it: strings and parts of text in a row, other values as JSON. ValueError:
    a part that is no text, such as a picture."""
    if content is None or isinstance(content, str):
        return content or ""
    if not isinstance(content, list):
        return tojson(content)
    out = []
    for p in content:
        if isinstance(p, dict) and (p.get("type") == "text" or thought and p.get("type") is None):
            p = p.get("text") or ""
        elif not isinstance(p, str) and not thought:
            raise ValueError("only text is supported in a message's content")
        out.append(p if isinstance(p, str) else tojson(p))
    return "".join(out)


def chat_prompt(messages, think):
    """Qwen3's chat template without tools: earlier answers lose their
    <think> blocks, and without thinking the answer starts after an empty
    one (as the model's template with enable_thinking=False)."""
    out = []
    for m in messages:
        role = m.get("role", "user")
        content = text_of(m.get("content"))
        if role == "assistant" and "</think>" in content:
            content = content.split("</think>")[-1].lstrip("\n")
        if role == "tool":
            out.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
            continue
        if role not in ("system", "user", "assistant"):
            role = "user"
        out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    out.append("<|im_start|>assistant\n")
    if not think:
        out.append("<think>\n\n</think>\n\n")
    return "".join(out)


def function_of(tool):
    """The function schema in one of a request's tools. ValueError: there is none."""
    f = tool.get("function", tool) if isinstance(tool, dict) else None
    if not isinstance(f, dict) or not isinstance(f.get("name"), str):
        raise ValueError("tools: a list of function schemas with names is required")
    return f


def tools_q4(tools):
    """The template's text on the tools a request offers."""
    out = [TOOLS_HEAD]
    for t in tools:
        f = function_of(t)
        whole = t.get("type") == "function" and "function" in t
        out.append(tojson(t if whole else {"type": "function", "function": f}) + "\n")
    return "".join(out) + TOOLS_TAIL


def calls_q4(calls):
    """The calls of an earlier answer, as the template writes them (and the
    model): strings as they are, other values as JSON."""
    out = []
    for call in calls:
        f = call.get("function") if isinstance(call, dict) else None
        f = f if isinstance(f, dict) else call
        args = f.get("arguments") if isinstance(f, dict) else 0
        if isinstance(args, str):
            with contextlib.suppress(ValueError):   # (what is no JSON stays a string)
                args = json.loads(args) if args.strip() else {}
            check_depth(args)
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ValueError("tool_calls: the arguments of a call are a JSON object")
        out.append(f"<tool_call>\n<function={f.get('name', '')}>\n")
        for k, v in args.items():
            out.append(f"<parameter={k}>\n{v if isinstance(v, str) else tojson(v)}\n</parameter>\n")
        out.append("</function>\n</tool_call>")
    return "".join(out)


def in_call_order(messages):
    """The messages, each run of tool results in the order of the calls they
    answer, when every one of them names its call and is text."""
    out, run, ids = [], [], {}
    for m in messages + [None]:
        if m is not None and m.get("role") == "tool":
            content = m.get("content")
            parts = content if isinstance(content, list) else []
            text = content is None or isinstance(content, (str, list)) and all(
                isinstance(p, str) or isinstance(p, dict) and p.get("type") == "text" for p in parts)
            cid = m.get("tool_call_id")
            run.append((ids.get(str(cid)) if text and cid is not None else None, m))
            continue
        if all(at is not None for at, _ in run):
            run.sort(key=lambda r: r[0])
        out += [r[1] for r in run]
        run = []
        if m is not None:
            if m.get("role") == "assistant":
                ids = {}                # (by their names: a list would be looked through for each result)
                for c in m.get("tool_calls") or []:
                    if isinstance(c, dict) and c.get("id") is not None:
                        ids.setdefault(str(c["id"]), len(ids))
            out.append(m)
    return out


def chat_prompt_q4(messages, effort, tools=None):
    """Qwen4's chat template: the reasoning effort and the tools as the first
    system turn, earlier answers with their <think> blocks (its
    preserve_thinking default) and calls, the answer after <think> (and
    </think> when the effort is off). ValueError: tools or calls that are
    none."""
    out = [f"<|im_start|>system\nReasoning effort is set to {effort}."]
    if tools:
        out.append("\n\n" + tools_q4(tools))
    out.append("<|im_end|>\n")
    for m in in_call_order(messages):
        role = m.get("role", "user")
        content = text_of(m.get("content"))
        if role == "developer":
            role = "system"
        if role == "assistant":
            reasoning = text_of(m.get("reasoning_content", m.get("reasoning")), True).strip()
            if "</think>" in content:
                reasoning, content = content.split("</think>")[0].replace("<think>", "").strip(), \
                    content.split("</think>")[-1]
            calls = calls_q4(m.get("tool_calls") or [])
            out.append(f"<|im_start|>assistant\n<think>{reasoning}</think>{content.strip()}{calls}<|im_end|>\n")
        elif role == "tool":
            out.append(f"<|im_start|>tool\n{content}\n<|im_end|>\n")
        else:
            out.append(f"<|im_start|>{role if role in ('system', 'user') else 'user'}\n{content}<|im_end|>\n")
    out.append("<|im_start|>assistant\n<think>")
    if effort == "off":
        out.append("</think>")
    return "".join(out)


def finite(s):
    """A number in JSON. ValueError: NaN, Infinity or beyond a double, which
    could not be written as JSON again."""
    x = float(s)
    if not math.isfinite(x):
        raise ValueError("not a number in JSON: " + s)
    return x


def value_of(text, schema):
    """A call's parameter, whose text is a string as it is or JSON, by its schema."""
    def listed(x):
        return x if isinstance(x, list) else [x]
    schema = schema if isinstance(schema, dict) else {}
    kinds = set()
    for x in [schema] + [y for k in ("anyOf", "oneOf", "allOf") for y in listed(schema.get(k))]:
        kinds.update(t for t in listed(x.get("type") if isinstance(x, dict) else None) if isinstance(t, str))
    if text == "null" and "null" in kinds:
        return None
    if "string" in kinds or not kinds and text[:1] not in ("{", "["):
        return text
    try:
        value = json.loads(text.lower() if kinds & {"boolean"} and text.lower() in ("true", "false") else text,
                           parse_constant=finite, parse_float=finite)
        check_depth(value)
        return value
    except (ValueError, RecursionError):
        return text


class Calls:
    """The calls of an answer apart from its text: the text goes on as it
    comes (held back while it could still begin a call), the rest is read at
    the answer's end."""

    def __init__(self, tools):
        self.schemas = {}
        for f in map(function_of, tools or []):
            params = f.get("parameters")
            types = params.get("properties") if isinstance(params, dict) else None
            self.schemas[f["name"]] = types if isinstance(types, dict) else {}
        self.on = bool(tools)
        self.held = ""
        self.calls = ""

    def add(self, s):
        """-> the text to send now."""
        if not self.on:
            return s
        if self.calls:
            self.calls += s
            return ""
        s = self.held + s
        at = s.find(CALL_START)
        if at >= 0:
            self.held, self.calls = "", s[at:]
            return s[:at]
        n = next((n for n in range(min(len(CALL_START) - 1, len(s)), 0, -1) if CALL_START.startswith(s[-n:])), 0)
        self.held = s[len(s) - n:]
        return s[:len(s) - n]

    def end(self):
        """-> (the text left: what is no whole call, as it is; the calls as the API has them)."""
        calls, head = [], self.calls[:last(CALL_END, self.calls)]
        for name, body in CALL.findall(head):
            name = name.strip()
            types = self.schemas.get(name, {})
            args = {k.strip(): value_of(v, types.get(k.strip())) for k, v in PARAM.findall(body[:last(PARAM_END, body)])}
            calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                          "function": {"name": name, "arguments": tojson(args)}})
        left = CALL.sub("", head) + self.calls[len(head):]
        return self.held + (left if left.strip() else ""), calls


def drawing(req, cfg):
    """How a request's tokens are drawn, by its fields and the server's defaults: the engine's settings (SMP_* in
    aarch64/constants.s; at temperature 0 without penalties: greedy decode) and the words for the log. ValueError for
    a field that is no such number."""
    def number(name, default, low, high):
        v = req.get(name)
        v = default if v is None else v
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v <= high:
            raise ValueError("%s: a number from %g to %g is required" % (name, low, high))
        return v

    def whole(name, default):
        v = req.get(name)
        if v is not None and (isinstance(v, bool) or not isinstance(v, int)):
            raise ValueError("%s: an integer is required" % name)
        return default if v is None else v
    temp = number("temperature", cfg.temp, 0, 100)
    top_p, min_p = number("top_p", cfg.top_p, 0, 1), number("min_p", cfg.min_p, 0, 1)
    top_k = min(max(whole("top_k", cfg.top_k), 0), 1 << 20)         # (-1, as 0: no limit but the engine's)
    presence, frequency = number("presence_penalty", 0, -2, 2), number("frequency_penalty", 0, -2, 2)
    seed = whole("seed", None)
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little") if temp else 0
    said = (["temperature %g, top-p %g, top-k %d, min-p %g, seed %d" % (temp, top_p, top_k, min_p, seed)] if temp else []) + \
        (["penalties %g and %g" % (presence, frequency)] if presence or frequency else [])
    return struct.pack("<fffIffQ", temp, top_p, min_p, top_k, presence, frequency, seed & (1 << 64) - 1), "".join(", " + s for s in said)


class Output:
    """Token bytes to text: whole UTF-8 characters, the <think> block apart,
    stop strings cut (the text is held back while it could still begin one)."""

    def __init__(self, stops, think_ids, thinking=False):
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.stops = [s for s in stops if s]
        self.hold = max((len(s) for s in self.stops), default=1) - 1
        self.think_start, self.think_end = think_ids
        self.thinking = thinking        # Qwen4: the prompt ends inside <think>
        self.lstrip = False             # the newlines after </think>
        self.pending = ""
        self.content = []
        self.reasoning = []
        self.hit = False
        self.inside = thinking
        self.whole = True               # the text sent is that of the tokens

    def answer(self):
        """The answer as chat_prompt_q4 renders it after the text of its
        prompt, or None when its tokens are not those of such a text."""
        if self.hit or self.thinking or not self.whole:
            return None
        content = "".join(self.content).strip()
        return "".join(self.reasoning).strip() + "</think>" + content if self.inside else content

    def add(self, tid, raw):
        """-> (reasoning, content) to send now."""
        if self.hit:                    # tokens after a stop string
            return "", ""
        if tid == self.think_start:
            self.thinking, self.whole = True, False
            return "", ""
        if tid == self.think_end:
            self.whole = self.whole and self.thinking
            self.thinking, self.lstrip = False, True
            return "", ""
        s = self.dec.decode(raw)
        if self.thinking:
            self.reasoning.append(s)
            return s, ""
        if self.lstrip:
            s = s.lstrip("\n")
            self.lstrip = not s
        self.pending += s
        if self.stops:
            cut = min((i for i in (self.pending.find(x) for x in self.stops) if i >= 0), default=-1)
            if cut >= 0:
                send, self.pending, self.hit = self.pending[:cut], "", True
                self.content.append(send)
                return "", send
            if len(self.pending) <= self.hold:
                return "", ""
            send, self.pending = self.pending[:len(self.pending) - self.hold], self.pending[len(self.pending) - self.hold:]
        else:
            send, self.pending = self.pending, ""
        self.content.append(send)
        return "", send

    def flush(self):
        # a character cut by max_tokens is dropped, not shown as U+FFFD
        cut = self.dec.decode(b"", final=True)
        self.whole = self.whole and not cut
        s = "" if self.hit else self.pending + cut.rstrip("�")
        self.pending = ""
        if self.thinking:
            self.reasoning.append(s)
            return s, ""
        self.content.append(s)
        return "", s


class Arrives(io.RawIOBase):
    """What a client sends: each read within the connection's timeout, and all of a request, its body too, within that as
    well, from its first bytes on. A client that sends a byte now and then would else keep its connection, one of CLIENTS_MOST,
    as long as it likes."""

    def __init__(self, handler):
        self.handler = handler

    def readable(self):
        return True

    def readinto(self, b):
        h = self.handler
        left = h.timeout if h.until is None else h.until - time.monotonic()
        if left <= 0:
            raise socket.timeout("the request has not come in %d s" % h.timeout)
        try:
            h.connection.settimeout(min(h.timeout, left))
            n = h.connection.recv_into(b)
            if h.until is None:     # (its first bytes: a kept connection's silence before them is not the request's)
                h.until = time.monotonic() + h.timeout
            return n
        finally:
            with contextlib.suppress(OSError):
                h.connection.settimeout(h.timeout)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "asm-llm-serve"
    timeout = CLIENT_S              # of the connection: each read and each write
    typed = False                   # a request about a question that is still being typed
    slow = 0.0                      # seconds that a stream has waited for its client to take what was written
    early = False                   # --wait-note: the stream's headers went out before its first token
    notes = None                    # and the thread that writes a comment line now and then, with what ends it
    at = None                       # the request's Turn, once it has it
    until = None                    # when all of the request that is being read has to be there (Arrives; None: none of it has come)

    def setup(self):
        super().setup()
        self.rfile.close()          # (its own reader, which knows of no time but each read's)
        self.rfile = io.BufferedReader(Arrives(self))

    def handle_one_request(self):
        self.until = None
        super().handle_one_request()

    def log_message(self, fmt, *args):
        if not self.typed:          # (many of them come with every question)
            sys.stderr.write("%s %s\n" % (self.address_string(), re.sub(         # (the request's line is the client's: no
                r"[\x00-\x1f\x7f-\x9f]", lambda c: "\\x%02x" % ord(c[0]), fmt % args)))     # line of its own, nothing for a terminal)

    def send_json(self, code, obj):
        if self.early:              # (--wait-note: the status went out with the stream's headers: an error is an event of it,
            self.quiet()            # and the stream ends there)
            self.close_connection = True
            self.event(obj)
            self.event_raw(b"data: [DONE]\n\n")
            return
        body = utf8(tojson(obj))
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:
            self.send_header("Connection", "close")
        try:
            self.end_headers()
            self.wfile.write(body)
        except OSError:             # (the client is gone)
            self.close_connection = True

    def end_headers(self):
        """--cors: the page that asked may read the answer."""
        origin = self.headers.get("Origin") if getattr(self, "headers", None) else None
        if origin and self.page(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        super().end_headers()

    def page(self, origin):
        """Whether --cors names this origin."""
        cors = self.server.cfg.cors
        return "*" in cors or origin in cors

    def do_OPTIONS(self):
        """A browser's question before a page's request (--cors; else 501 as before)."""
        origin = self.headers.get("Origin")
        if not self.server.cfg.cors:
            return self.send_error(501, "Unsupported method ('OPTIONS')")
        with contextlib.suppress(ValueError):
            self.body()
        self.send_response(204 if origin and self.page(origin) else 403)
        if origin and self.page(origin):
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", self.headers.get("Access-Control-Request-Headers", "authorization, content-type"))
            if self.headers.get("Access-Control-Request-Private-Network"):
                self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def ends(self):
        """To whoever has no word of an answer yet when the server ends, or has lost its engine."""
        self.close_connection = True
        eng = self.server.engine
        self.error(503, eng.gone if eng.stuck else "the server ends", "server_error")

    def error(self, code, message, kind="invalid_request_error", ecode=None):
        self.send_json(code, {"error": {"message": message, "type": kind, "code": ecode}})

    def authorized(self):
        key = self.server.cfg.api_key
        if not key or hmac.compare_digest(self.headers.get("Authorization", "").encode("latin-1", "replace"), utf8("Bearer " + key)):
            return True
        self.refuse(401, "invalid API key", "authentication_error")
        return False

    def body(self):
        """The request's body. ValueError: its length is unknown or beyond
        BODY_MOST. It stays unread then, and the connection ends with the answer."""
        n, *more = self.headers.get_all("Content-Length") or ["0"]
        if more or getattr(self.headers, "defects", True) or self.headers.get("Transfer-Encoding") is not None or not re.fullmatch("[0-9]{1,9}", n) or \
                int(n) > BODY_MOST:         # (defects: a line that is no header, such as a name with a space before its colon,
                                            # hides every header after it, the body's length too)
            self.close_connection = True
            raise ValueError("a body of at most %d bytes is required, with its Content-Length" % BODY_MOST)
        return self.rfile.read(int(n))

    def refuse(self, *error):
        """error() for a request that is not looked into: what follows its body is the next one."""
        with contextlib.suppress(ValueError):
            self.body()
        self.error(*error)

    def do_GET(self):
        eng, cfg = self.server.engine, self.server.cfg
        if getattr(self.headers, "defects", True) or self.headers.get_all("Content-Length", ["0"]) != ["0"] or self.headers.get("Transfer-Encoding") is not None:
            self.close_connection = True        # (the body, which is not read, would be the next request, and not a proxy's)
        if self.path == "/health":
            self.send_json(503 if eng.stuck else 200, {"status": eng.gone if eng.stuck else "ok",
                                 "model": cfg.name, "ctx": eng.ctx, "npu": bool(eng.npu),
                                 "npu_attention": bool(eng.npu_attention), "threads": eng.threads, "talks": eng.talks,
                                 "kept": eng.held,
                                 "busy": eng.lock.locked() or bool(eng.beside), "beside": len(eng.beside), "waiting": eng.waiting,
                                 "served": eng.served})
        elif self.path == "/v1/models":
            if self.authorized():
                self.send_json(200, {"object": "list", "data": [
                    {"id": cfg.name, "object": "model", "created": cfg.started, "owned_by": "llm-asm"}]})
        elif self.path.startswith("/v1/models/"):
            if self.authorized():
                if urllib.parse.unquote(self.path[len("/v1/models/"):]) == cfg.name:
                    self.send_json(200, {"id": cfg.name, "object": "model", "created": cfg.started, "owned_by": "llm-asm"})
                else:
                    self.error(404, "no such model", ecode="model_not_found")
        elif self.path == "/v1/documents" or self.path.startswith("/v1/documents/"):
            if self.trusted():
                self.get_documents()
        else:
            self.error(404, "no such endpoint")

    def trusted(self):
        """Whether the client may see and change the documents: with --docs-key who has that key, else this machine's
        own requests. Those that a proxy hands on from others are not among them, nor those of pages in a browser here."""
        if not self.server.engine.documents:
            self.refuse(404, "no such endpoint")
            return False
        origin = self.headers.get("Origin")
        if self.server.cfg.cors and origin and not self.page(origin):      # (as for chats: the key does not make a page listed)
            self.refuse(403, "pages of this origin may not ask here (--cors)", "permission_error")
            return False
        key = self.server.cfg.docs_key
        if key:
            if hmac.compare_digest(self.headers.get("Authorization", "").encode("latin-1", "replace"), utf8("Bearer " + key)):
                return True
            self.refuse(401, "the documents have a key of their own", "authentication_error")
            return False
        address = ipaddress.ip_address(self.client_address[0].partition("%")[0])
        address = getattr(address, "ipv4_mapped", None) or address
        if not address.is_loopback or self.headers.defects or not LOCAL.fullmatch(self.headers.get("Host", "localhost")) or \
                any(h in self.headers for h in ("Forwarded", "X-Forwarded-For", "X-Real-IP", "Via", "Origin")):
            self.refuse(403, "the documents are for this machine's own requests (or --docs-key)", "permission_error")
            return False
        return self.authorized()

    def get_documents(self):
        docs, no = self.server.engine.documents, self.path[len("/v1/documents/"):]
        with docs.lock:
            known = list(docs.known.values()) if not no else [docs.known[no]] if no in docs.known else []
        if no and not known:
            return self.error(404, "no such document")
        told = [docs.told(d) for d in known]
        self.send_json(200, told[0] if no else {"object": "list", "data": told})

    def do_DELETE(self):
        if not self.path.startswith("/v1/documents/"):
            return self.refuse(404, "no such endpoint")
        if self.trusted():
            with contextlib.suppress(ValueError):
                self.body()
            no = self.path[len("/v1/documents/"):]
            try:
                there = self.server.engine.documents.drop(no)
            except OSError as e:
                return self.error(500, "the document's file: %s" % e.strerror, "server_error")
            if there:
                self.send_json(200, {"id": no, "object": "document", "deleted": True})
            else:
                self.error(404, "no such document")

    def new_document(self):
        """POST /v1/documents: the answer comes when the document is read and its file written."""
        try:
            req = self.asked_json()
            name = req.get("name") or ""
            if not isinstance(name, str) or len(name) > 200:
                raise ValueError("name: a string of at most 200 characters")
            if "text" in req:
                if not isinstance(req["text"], str) or not req["text"] or req.get("messages"):
                    raise ValueError("text: a string that is not empty, and no messages beside it")
                req["messages"] = [{"role": "system", "content": req["text"]}]
            text = self.asked(req, True)[1]
        except (ValueError, TypeError, AttributeError, RecursionError) as e:
            return self.error(400, str(e) if isinstance(e, ValueError) else "a field of the wrong type: %s" % e)
        docs = self.server.engine.documents
        try:
            doc = docs.keep(text[:text.rindex("<|im_start|>assistant\n")], name, self.connection)
        except NotKept as e:
            if e.args[0] == 499:
                self.close_connection = True
                return
            return self.error(e.args[0], e.args[1], "invalid_request_error" if e.args[0] < 500 else "server_error")
        except OSError as e:
            return self.error(507, "the document's file: %s" % e.strerror, "server_error")
        except EngineGone as e:
            lost(self.server.engine, e)
            return self.ends()
        self.send_json(200, docs.told(doc))

    def asked_json(self, most=BODY_MOST):
        """The object in the request's body. ValueError: there is none, or it has more than so many bytes."""
        req = self.body()
        if len(req) > most:
            raise ValueError("a body of at most %d bytes is required here" % most)
        try:
            req = json.loads(req or b"{}")
            check_depth(req)
        except (ValueError, RecursionError):
            raise ValueError("the body is not JSON, or nested too deep")
        if not isinstance(req, dict):
            raise ValueError("the body is not a JSON object")
        return req

    def do_POST(self):
        if self.path == "/v1/documents":
            return self.new_document() if self.trusted() else None
        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            return self.refuse(404, "no such endpoint")
        origin = self.headers.get("Origin")
        if self.server.cfg.cors and origin and not self.page(origin):
            return self.refuse(403, "pages of this origin may not ask here (--cors)", "permission_error")
        if not self.authorized():
            return
        try:
            req = self.asked_json(max(CHAT_MOST, 64 * self.server.engine.ctx))
            args = self.asked(req, self.path == "/v1/chat/completions")
            keys = [req.get(k) for k in ("prompt_cache_key", "safety_identifier", "user")]
            self.who = self.client_address[0], next((k for k in keys if k and isinstance(k, str)), None)
            if req.get("typing"):
                return self.typing(req, *args[:2])
        except (ValueError, TypeError, AttributeError, RecursionError) as e:
            return self.error(400, str(e) if isinstance(e, ValueError) else "a field of the wrong type: %s" % e)
        try:
            self.generate(*args)
        finally:
            self.quiet()

    def asked(self, req, chat):
        """generate()'s arguments for a request. ValueError (or, for a field of
        another type than expected, whatever comes of it): it is not to be run."""
        cfg = self.server.cfg
        kw = req.get("chat_template_kwargs") or {}
        think = bool(req.get("think", kw.get("enable_thinking", cfg.think)))
        inside = False                  # the answer starts inside <think>
        tools = None
        if chat:
            if not isinstance(req.get("messages"), list) or not req["messages"]:
                raise ValueError("messages: a non-empty list is required")
            if not all(isinstance(m, dict) for m in req["messages"]):
                raise ValueError("messages: each is an object with a role and a content")
            if req.get("tools"):
                if cfg.family != "qwen4" or not isinstance(req["tools"], list):
                    raise ValueError("tools: a list, and a Qwen4 model")
                choice = req.get("tool_choice") or "auto"
                named = choice.get("function", choice).get("name") if isinstance(choice, dict) else None
                if not isinstance(named, str) and choice not in ("auto", "none", "required"):
                    raise ValueError("tool_choice: auto, none, required or a function's name")
                tools = req["tools"] if choice != "none" else None      # (required: as auto, nothing makes the model call)
                if isinstance(named, str):                              # (and of a named one only that is offered)
                    tools = [t for t in tools if function_of(t)["name"] == named]
                    if not tools:
                        raise ValueError("tool_choice: no tool has this name")
            if cfg.family == "qwen4":
                effort = req.get("reasoning_effort", kw.get("reasoning_effort")) or ("high" if think else "off")
                effort = EFFORT_OF.get(effort, effort)
                if effort not in EFFORTS:
                    raise ValueError("reasoning_effort: one of " + ", ".join(EFFORTS + tuple(EFFORT_OF)))
                text = chat_prompt_q4(req["messages"], effort, tools)
                inside = effort != "off"
            else:
                text = chat_prompt(req["messages"], think)
        else:
            prompt = req.get("prompt", "")
            text = prompt[0] if isinstance(prompt, list) and prompt else prompt
            if not isinstance(text, str) or not text:
                raise ValueError("prompt: a non-empty string is required")
        stops = req.get("stop") or []
        stops = [stops] if isinstance(stops, str) else stops
        if not isinstance(stops, list) or not all(isinstance(s, str) for s in stops):
            raise ValueError("stop: a string or a list of strings is required")
        if len(stops) > STOPS_MOST or any(len(s) > STOP_CHARS for s in stops):
            raise ValueError("stop: at most %d strings of at most %d characters" % (STOPS_MOST, STOP_CHARS))
        max_tokens = req.get("max_completion_tokens", req.get("max_tokens")) or 0
        if not isinstance(max_tokens, int) or max_tokens < 0:
            raise ValueError("max_tokens: a non-negative integer is required")
        opts = req.get("stream_options") or {}
        return (chat, text, min(max_tokens, 0xFFFFFFFF), stops, bool(req.get("stream")), bool(opts.get("include_usage")),
                inside, Calls(tools), drawing({} if cfg.fixed_draw else req, cfg))

    def typing(self, req, chat, text):
        """A chat's last question as far as it is typed; text: the chat's as if it were whole."""
        last = req["messages"][-1] if chat and self.server.cfg.family == "qwen4" else {"role": "none"}
        if last.get("role", "user") != "user":
            raise ValueError("typing: only a chat of Qwen4 whose last message is the user's")
        end = text.rindex("<|im_end|>\n<|im_start|>assistant\n<think>")
        try:
            told = self.server.engine.read_ahead(text[:end], end - len(text_of(last.get("content"))), self.who, self.connection)
        except EngineGone as e:
            lost(self.server.engine, e)
            return self.ends()
        self.typed = True
        self.send_json(200, dict({"object": "chat.typing"}, **told))
        self.typed = False

    def generate(self, chat, text, max_tokens, stops, stream, usage_chunk, inside, calls, draw):
        eng, cfg = self.server.engine, self.server.cfg
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        kind = "chat.completion" if chat else "text_completion"
        out = Output(stops, THINK_IDS.get(eng.vocab, (-1, -1)), inside)
        said = []                       # the answer's text without its calls
        t0 = time.time()
        if stream and cfg.wait_note:    # the headers at once: no status of its own for what goes wrong from here on
            if not self.start_stream(rid, created, kind, False):
                return
            self.early, over = True, threading.Event()
            notes = threading.Thread(target=self.wait_notes, args=(cfg.wait_note, over, len(text)), daemon=True)
            with contextlib.suppress(RuntimeError):     # (no thread to be had: the stream goes without its lines)
                notes.start()
                self.notes = over, notes
        eng.comes()
        with Turn(eng) as turn:
            self.at = turn
            with eng.count:
                eng.waiting -= 1
            if eng.leaving:
                return self.ends()
            if self.gone():
                self.close_connection = True
                sys.stderr.write("%s left before its turn\n" % rid)
                return
            t_start = time.time()
            first, end, client = None, None, True
            try:
                with contextlib.closing(eng.answer(text, max_tokens, 0, draw[0], self.connection, self.who, chat, turn)) as events:
                    for ev in events:
                        if ev[0] == "error":
                            msg = ERRORS.get(ev[1], "engine error %d" % ev[1])
                            if ev[1] == 2:
                                msg += " (%d tokens, %d positions)" % (ev[2], eng.ctx)
                            return self.error(400, msg, ecode="context_length_exceeded" if ev[1] == 2 else None)
                        if ev[0] == "end":
                            end = ev[1]
                            break
                        if client and self.gone():      # (no stream or a call: nothing is written to it for long)
                            client = False
                            eng.stop(turn.go)
                        if first is None:
                            first = time.time()
                            if stream and client:
                                client = self.start_stream(rid, created, kind, chat)
                                self.early = False      # (the answer has begun: nothing more is said as an error)
                                if not client:
                                    eng.stop(turn.go)
                        hit = out.hit
                        r, c = out.add(ev[1], ev[2])
                        if out.hit and not hit:
                            eng.stop(turn.go)
                        c = calls.add(c)
                        said.append(c)
                        if stream and client and (r or c):
                            client = self.delta(rid, created, kind, chat, r, c)
                            if not client:
                                eng.stop(turn.go)
            except ClientLeft:
                self.close_connection = True
                sys.stderr.write("%s left while the board cooled down\n" % rid)
                return
            except EngineGone as e:
                lost(eng, e)
            cut = (eng.leaving or eng.stuck) and (end is None or end["stop"] in (STOPPED, CUT) and not out.hit)
            if cut and first is None:
                return self.ends()
            if end is None:                             # (in the middle of a stream: it breaks off)
                self.close_connection = True
                return
            r, c = out.flush()
            c = calls.add(c)
            left, made = calls.end()
            c += left
            said.append(c)
            if chat and cfg.family == "qwen4" and end["stop"] != CUT:
                eng.mark(turn.go.talk, text, out.answer(), end["prompt_tokens"], end["completion_tokens"])
        finish = "tool_calls" if made else "stop" if out.hit else "length" if cut else STOPS.get(end["stop"], "stop")
        usage = {"prompt_tokens": end["prompt_tokens"], "completion_tokens": end["completion_tokens"],
                 "total_tokens": end["prompt_tokens"] + end["completion_tokens"],
                 "prompt_tokens_details": {"cached_tokens": end["cached_tokens"]}}
        n_dec = max(end["completion_tokens"] - 1, 0)
        n_run = end["prompt_tokens"] - end["cached_tokens"]   # the tokens the engine ran
        timings = {"prompt_n": n_run, "cache_n": end["cached_tokens"], "prompt_ms": round(end["prompt_s"] * 1e3, 2),
                   "prompt_per_second": round(n_run / end["prompt_s"], 2) if end["prompt_s"] and n_run else None,
                   "predicted_n": end["completion_tokens"], "predicted_ms": round(end["decode_s"] * 1e3, 2),
                   "predicted_per_second": round(n_dec / end["decode_s"], 2) if end["decode_s"] and n_dec else None,
                   "first_token_ms": round(((first or time.time()) - t_start) * 1e3, 2),
                   "queued_ms": round((t_start - t0) * 1e3, 2), "npu": bool(end["npu"])}
        if end["cooled_s"] is not None:
            timings["cooled_ms"] = round(end["cooled_s"] * 1e3, 2)
        if end["hot_s"] is not None:
            timings["hot_ms"] = round(end["hot_s"] * 1e3, 2)
        if end["stood_s"]:
            timings["stood_ms"] = round(end["stood_s"] * 1e3, 2)
        if end["rested_ms"]:
            timings["rested_ms"] = end["rested_ms"]
        held = "; %(talks)d chats kept: %(tokens)d tokens, %(mib)d MiB" % eng.held if eng.talks > 1 else ""
        if held and end["given_up"]:
            held += ", %d given up for this one" % end["given_up"]
        if end["rested_ms"] >= 500:
            held = ", %.1f s of rests" % (end["rested_ms"] / 1e3) + held
        if end["hot_s"]:
            held = ", %.1f s of its reading at %d MHz from %.0f C" % (end["hot_s"], eng.clock.mhz, end["hot_c"]) + held
        if end["cooled_s"] and end["cooled_s"] >= 0.5:
            held = ", after %.0f s of cooling down" % end["cooled_s"] + held
        if end["stood_s"]:
            held += ", stood still %.1f s for others" % end["stood_s"]
        if end["from_file"]:
            timings["from_file"] = True
        sys.stderr.write("%s %d+%d tokens (%d of them not run again%s), first token %.0f ms, %s%s%s\n" % (
            rid, usage["prompt_tokens"], usage["completion_tokens"], end["cached_tokens"], ", a document's from its file" * end["from_file"],
            timings["first_token_ms"], finish if client else "the client left", draw[1], held))
        if not client:
            self.close_connection = True
            return
        if stream:
            if first is None and not self.start_stream(rid, created, kind, chat):
                return
            self.early = False
            if (r or c) and not self.delta(rid, created, kind, chat, r, c):
                return
            if made and not self.chunk(rid, created, kind, {"tool_calls": [dict(m, index=i) for i, m in enumerate(made)]}, None):
                return
            last = {"id": rid, "object": kind + ".chunk" if chat else kind, "created": created, "model": cfg.name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish} if chat else
                                {"index": 0, "text": "", "finish_reason": finish}], "timings": timings}
            if usage_chunk:
                last["usage"] = usage
            self.event(last)
            self.event_raw(b"data: [DONE]\n\n")
            return
        content = "".join(said)
        if chat:
            msg = {"role": "assistant", "content": content or None if made else content}
            if made:
                msg["tool_calls"] = made
            if out.reasoning:
                msg["reasoning_content"] = "".join(out.reasoning).strip("\n")
            choice = {"index": 0, "message": msg, "finish_reason": finish}
        else:
            choice = {"index": 0, "text": content, "finish_reason": finish}
        self.send_json(200, {"id": rid, "object": kind, "created": created, "model": cfg.name,
                             "choices": [choice], "usage": usage, "timings": timings})

    def gone(self):
        """Whether the client has closed its end of the connection."""
        return has_left(self.connection)

    def wait_notes(self, every, over, chars):
        """--wait-note: a comment line of the stream every so many seconds until its first token: a client, or a proxy before
        it, that gives up when nothing comes sees that something does. chars: of the prompt, some three a token."""
        t0 = time.monotonic()
        while not over.wait(every):
            turn = self.at
            s = time.monotonic() - t0
            if not (turn and turn.has):
                line = ": waiting for its turn, %d s\n\n" % s
            elif turn.waits:
                line = ": waiting for %s, %d s\n\n" % (turn.waits, s)
            elif turn.read:         # (known after each part of a long text that is read in parts)
                line = ": reading %d of some %d tokens, %d s\n\n" % (turn.read, max(chars // 3, turn.read), s)
            else:
                line = ": reading, %d s\n\n" % s
            try:
                room = select.poll()
                room.register(self.connection, select.POLLOUT)
                if room.poll(0):                # (a client that takes nothing is not waited for here)
                    self.wfile.write(utf8(line))
                    self.wfile.flush()
            except (OSError, ValueError):
                return

    def quiet(self):
        """No more of those lines: what follows is the answer's, or the next request's."""
        if self.notes:
            self.notes[0].set()
            self.notes[1].join()
            self.notes = None

    def start_stream(self, rid, created, kind, chat):
        """The stream's headers, and the first chunk of a chat's. This and the
        functions below: False when the client is gone."""
        self.close_connection = True        # (a connection has one stream at most: its slow seconds are that stream's;
        self.slow = 0.0                     # counted from here all the same)
        self.quiet()
        if not self.early:
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")     # (nginx before it would keep the lines back)
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.flush()
            except OSError:
                return False
        return not chat or self.chunk(rid, created, kind, {"role": "assistant", "content": ""}, None)

    def event_raw(self, b):
        """False too for a client that has kept its stream waiting for the connection's timeout in all: one that takes a little now and then
        lets no single write take that long, and would hold its thread, and without --together the engine, as long as it likes."""
        try:
            room = select.poll()
            room.register(self.connection, select.POLLOUT)
            if not room.poll(0):
                t0 = time.monotonic()
                if not room.poll(max(self.timeout - self.slow, 0) * 1000):
                    self.slow = self.timeout    # (and nothing more is waited for: what follows this event neither)
                    return False
                self.slow += time.monotonic() - t0
            self.wfile.write(b)
            self.wfile.flush()
            return True
        except OSError:             # (a TimeoutError too)
            return False

    def event(self, obj):
        return self.event_raw(b"data: " + utf8(tojson(obj)) + b"\n\n")

    def chunk(self, rid, created, kind, delta, finish):
        return self.event({"id": rid, "object": kind + ".chunk", "created": created, "model": self.server.cfg.name,
                           "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    def delta(self, rid, created, kind, chat, reasoning, content):
        if not chat:
            return self.event({"id": rid, "object": kind, "created": created, "model": self.server.cfg.name,
                               "choices": [{"index": 0, "text": content, "finish_reason": None}]})
        d = {}
        if reasoning:
            d["reasoning_content"] = reasoning
        if content:
            d["content"] = content
        return self.chunk(rid, created, kind, d, None)


def cpu_list(s):
    cpus = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        cpus.update(range(int(a), int(b or a) + 1))
    return cpus


CLIENTS_MOST = 128              # connections at once: each has a thread and an open file, of which a process has 1,024, and
                                # without one left nobody is let in, and nobody can read how hot the board is (hottest)


class Listener(ThreadingHTTPServer):
    """The server's socket. A signal that asks for the end is seen between two connections, half a second later at most:
    in the middle of one its thread would be there and its socket gone, or neither."""
    daemon_threads = True
    request_queue_size = CLIENTS_MOST   # (5 as it comes: connections made together would wait for the kernel to offer them again)
    asked = False
    since = None                    # when it was seen here that the engine is gone
    clients = 0                     # connections that have a thread
    door = threading.Lock()         # of that number

    def process_request(self, request, client_address):
        """A thread for a connection, while fewer than CLIENTS_MOST have one: any other is told so and closed at once."""
        with self.door:
            full = self.clients >= CLIENTS_MOST
            self.clients += not full
        if full:
            with contextlib.suppress(OSError):
                request.settimeout(0)
                body = b'{"error": {"message": "too many connections", "type": "server_error", "code": null}}'
                request.send(b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Type: application/json\r\n"
                             b"Content-Length: %d\r\n\r\n" % len(body) + body)
            return self.shutdown_request(request)
        try:
            super().process_request(request, client_address)
        except BaseException:               # (no thread for it)
            with self.door:
                self.clients -= 1
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self.door:
                self.clients -= 1

    def service_actions(self):
        if self.asked:
            raise KeyboardInterrupt
        if self.engine.gone and not self.engine.stuck:      # with nobody's request: whoever has one is told first
            self.since = self.since or time.monotonic()
            if time.monotonic() - self.since > 3:
                lost(self.engine, self.engine.gone)


class Restore(argparse.Action):
    """--restore-clock"""

    def __init__(self, **k):
        super().__init__(nargs=0, **k)

    def __call__(self, *_):
        sys.exit(restore_clock() is None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--engine", required=True, help="the asm-llm binary")
    ap.add_argument("--model", required=True, help="the .asmbin file")
    ap.add_argument("--name", help="model name in the API (default: the file's name)")
    ap.add_argument("--ctx", type=int, default=4096, help="KV cache length (default 4096)")
    ap.add_argument("--talks", type=int, default=1, help="how many conversations the engine keeps, so that none is read "
                    "again when they take turns (v6 and v7; asm-llm --talks N, 1 to 16; default 1)")
    ap.add_argument("--together", type=int, default=1, metavar="N", help="Qwen4: up to N answers at once, 2 to 8: when a request "
                    "comes, the answer in progress goes on beside it, a token of each in one pass (needs --talks N+1 or more; "
                    "default 1: they take turns)")
    ap.add_argument("--npu", action="store_true", help="prompts on the RK3588 NPU")
    ap.add_argument("--cpus", default="", help="CPU list of the engine, e.g. 4-7 (the A76 of the RK3588)")
    ap.add_argument("--think", action="store_true", help="thinking on by default (Qwen4: effort high)")
    ap.add_argument("--ple", default="", help="Qwen4: the n-gram table's GGUF (asm-llm --ple)")
    ap.add_argument("--mtp", default="", help="Qwen4: the MTP block's file, decode with its drafts "
                    "(asm-llm --mtp FILE --mtp-spec)")
    ap.add_argument("--mtp-pq", default="", help="with --mtp: the drafts' LM head by its 4-bit codes "
                    "(asm-llm --mtp-pq FILE)")
    ap.add_argument("--head-pq", default="", help="with --mtp: the model's own tokens and the drafts' from codes, a file "
                    "of export_head_fast.py; or with --mtp-pq its second layer (asm-llm --head-pq FILE)")
    ap.add_argument("--overlay", default="", help="pages mapped over the model's file, made by make_overlay.py "
                    "(asm-llm --overlay FILE)")
    ap.add_argument("--mtp-draft", type=int, default=0, help="with --mtp: up to N drafts a pass, the later ones "
                    "while the product of their probabilities is at least --mtp-gate (asm-llm --mtp-draft N)")
    ap.add_argument("--mtp-gate", default="", help="with --mtp-draft: that threshold (asm-llm --mtp-gate P, 0.8)")
    ap.add_argument("--temp", type=float, default=0, help="the temperature of the requests that name none (default 0: "
                    "greedy decode)")
    ap.add_argument("--top-p", type=float, default=0.95, help="with a temperature: \"top_p\" where a request names none "
                    "(default 0.95)")
    ap.add_argument("--top-k", type=int, default=20, help="\"top_k\" (default 20; 0: 256, the engine's most)")
    ap.add_argument("--min-p", type=float, default=0, help="\"min_p\" (default 0)")
    ap.add_argument("--keep-script", type=float, default=0, metavar="B", help="in answers in Cyrillic: B off the logits of "
                    "words in other letters that the text before does not hold (asm-llm --keep-script B; default 0, off)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--api-key", default=os.environ.get("ASM_LLM_API_KEY", ""),
                    help="require 'Authorization: Bearer KEY' (default: $ASM_LLM_API_KEY)")
    ap.add_argument("--cors", action="append", default=[], metavar="ORIGIN", help="pages of this origin (https://chat.example, "
                    "or * for any) may talk to the server from a browser: OPTIONS is answered, and Access-Control-Allow-Origin "
                    "sent; with it a request of any other page is refused (default: no page may read an answer)")
    ap.add_argument("--fixed-draw", action="store_true", help="every answer is drawn as these options say (greedy without "
                    "--temp), whatever settings its request names")
    ap.add_argument("--cool", type=float, default=0, metavar="C", help="a long prompt is read in parts, and before each of them, and "
                    "before every answer, the system's hottest thermal zone cools down to C degrees Celsius (default: no waiting)")
    ap.add_argument("--cool-beside", type=float, default=0, metavar="C", help="with --cool and --together: to C degrees while other "
                    "answers go on (default: as --cool)")
    ap.add_argument("--hot-clock", type=int, default=0, metavar="MHZ", help="with --cool: when no other answer goes on a hotter "
                    "board reads on at once with the big cores' clocks limited to MHZ (default: it waits)")
    ap.add_argument("--hot-cool", type=float, default=80, metavar="C", help="with --hot-clock: from at most C degrees (default 80)")
    ap.add_argument("--hot-clock-off", default="", metavar="FILE", help="with --hot-clock: as without it while FILE is there")
    ap.add_argument("--soc-rest", nargs=3, default=None, metavar=("FILE", "HI", "LO"), help="a text is not read on while FILE (a "
                    "sensor in 1/1000 degrees, such as the SoC's) shows more than HI degrees, until it shows LO at most "
                    "(asm-llm --soc-rest; default: no such rests)")
    ap.add_argument("--soc-rest-most", nargs=2, type=int, default=[20, 60], metavar=("S", "ALL"), help="with --soc-rest: one such "
                    "rest S seconds at most, those of one text, in however many parts it is read, ALL together (default 20 60)")
    ap.add_argument("--restore-clock", action=Restore, help="put back the clocks' limits that a server left lowered, and end "
                    "(systemd: ExecStopPost=)")
    ap.add_argument("--wait-note", type=float, default=0, metavar="S", help="a stream's status line and headers go out when its "
                    "request is accepted, and a comment line (\": reading 4096 of some 30000\") every S seconds until its first token, "
                    "for clients that give up when nothing comes; what goes wrong after that is an event of the stream, "
                    "data: {\"error\": ...}, with status 200 (default 0: nothing before the first token)")
    ap.add_argument("--docs", default="", metavar="DIR", help="keep documents that chats begin with in this folder "
                    "(POST /v1/documents)")
    ap.add_argument("--docs-most", type=int, default=8192, metavar="MIB", help="with --docs: no more than that in all (default 8192)")
    ap.add_argument("--docs-spare", type=int, default=4096, metavar="MIB", help="with --docs: so much stays free on its disk "
                    "(default 4096)")
    ap.add_argument("--docs-key", default=os.environ.get("ASM_LLM_DOCS_KEY", ""),
                    help="with --docs: 'Authorization: Bearer KEY' for /v1/documents from anywhere; without it only this "
                    "machine's own requests (default: $ASM_LLM_DOCS_KEY)")
    ap.add_argument("engine_args", nargs="*", help="more options for asm-llm after --")
    cfg = ap.parse_args()
    if not 0 <= cfg.keep_script < float("inf"):
        ap.error("--keep-script: 0 or a positive number")
    if not (cfg.wait_note == 0 or 0.001 <= cfg.wait_note <= 3600):      # (nan is neither)
        ap.error("--wait-note: 0.001 to 3600 seconds, or 0 for none")
    if not 1 <= cfg.together <= 8 or cfg.together > 1 and cfg.talks <= cfg.together:
        ap.error("--together: 1 to 8, and --talks more than that")
    if cfg.cool and not 20 <= cfg.cool <= 110:
        ap.error("--cool: 20 to 110 degrees")
    if cfg.cool_beside and not (cfg.cool and cfg.together > 1 and cfg.cool <= cfg.cool_beside <= 110):
        ap.error("--cool-beside: with --cool and --together, from --cool's to 110 degrees")
    if cfg.cool and not hottest():
        sys.stderr.write("serve.py: --cool: no sensor can be read (%s/thermal_zone*/temp): how hot the board is stays unknown, "
                         "and nothing waits for it to cool down\n" % THERMAL)
    if cfg.hot_clock and not (cfg.cool and cfg.hot_clock > 0 and cfg.cool <= cfg.hot_cool <= 85):
        ap.error("--hot-clock: with --cool, and --hot-cool from its to 85 degrees")
    if cfg.hot_clock_off and not cfg.hot_clock:
        ap.error("--hot-clock-off: only with --hot-clock")
    if cfg.soc_rest:
        try:
            hi, lo = float(cfg.soc_rest[1]), float(cfg.soc_rest[2])
        except ValueError:
            hi = lo = 0
        if not 30 <= lo < hi <= 110:
            ap.error("--soc-rest: a file and two numbers of degrees from 30 to 110, the second below the first")
    if not all(1 <= x <= 3600 for x in cfg.soc_rest_most):
        ap.error("--soc-rest-most: two numbers of seconds from 1 to 3600")
    try:
        drawing({}, cfg)
    except ValueError as e:
        ap.error("the settings of requests that name none: %s" % e)
    cfg.name = cfg.name or os.path.splitext(os.path.basename(cfg.model))[0]
    cfg.started = int(time.time())
    with open(cfg.model, "rb") as f:
        head = f.read(208)
    magic, version = struct.unpack_from("<4sI", head)
    if magic == b"ASML" and version in (6, 7) and len(head) == 208:     # a vocabulary of another size than Qwen's (a small model of
        vocab, think = struct.unpack_from("<I", head, 32)[0], struct.unpack_from("<2I", head, 200)      # tests/tiny_model.py): <think> and
        THINK_IDS.setdefault(vocab, think)                              # </think> are the file's own chat tokens
    cfg.family = "qwen4" if magic == b"ASML" and version == 7 else "qwen3"
    argv = [cfg.engine, "-m", cfg.model, "-c", str(cfg.ctx), "--serve"] + (["--npu"] if cfg.npu else []) + \
        (["--overlay", cfg.overlay] if cfg.overlay else []) + (["--ple", cfg.ple] if cfg.ple else []) + \
        (["--mtp", cfg.mtp, "--mtp-spec"] if cfg.mtp else []) + \
        (["--mtp-pq", cfg.mtp_pq] if cfg.mtp and cfg.mtp_pq else []) + \
        (["--head-pq", cfg.head_pq] if cfg.mtp and cfg.head_pq else []) + \
        (["--mtp-draft", str(cfg.mtp_draft)] if cfg.mtp and cfg.mtp_draft else []) + \
        (["--mtp-gate", cfg.mtp_gate] if cfg.mtp and cfg.mtp_gate else []) + \
        (["--keep-script", "%g" % cfg.keep_script] if cfg.keep_script > 0 else []) + \
        (["--soc-rest"] + cfg.soc_rest + ["--soc-rest-most"] + [str(x) for x in cfg.soc_rest_most] if cfg.soc_rest else []) + \
        (["--talks", str(cfg.talks)] if cfg.talks != 1 else []) + cfg.engine_args
    clock, known = None, restore_clock()        # (also without --hot-clock: a server that had it may have been killed)
    if cfg.hot_clock:
        try:
            if known is None:
                raise ValueError("what a server left lowered cannot be put back")
            clock = Clock(cfg.hot_clock, cfg.hot_cool, cfg.hot_clock_off, known)
        except (OSError, ValueError) as e:
            sys.exit("serve.py: --hot-clock: %s" % e)
    t0 = time.time()
    cpus = cpu_list(cfg.cpus) if cfg.cpus else None
    try:
        engine = Engine(argv, cpus)
    except EngineGone as e:
        sys.stderr.write("serve.py: %s\n" % e)
        sys.exit(EXIT_HW if e.engine and e.engine.failed(GONE_S) else 1)
    engine.cool_to, engine.cool_beside, engine.together = cfg.cool, cfg.cool_beside, cfg.together
    engine.clock = clock
    engine.rests = cfg.soc_rest_most[1] * 1000 if cfg.soc_rest else None
    if cfg.together > 1 and cfg.family != "qwen4":
        engine.p.stdin.close()
        sys.exit("serve.py: --together: only with a model file of .asmbin v7")
    if cfg.docs:
        try:
            if not engine.state_bytes:
                raise ValueError("only with a model file of .asmbin v6 or v7")
            engine.documents = Documents(cfg.docs, engine, cfg.docs_most, cfg.docs_spare)
        except (OSError, ValueError) as e:
            engine.p.stdin.close()
            sys.exit("serve.py: --docs: %s" % e)
    others = set(range(os.cpu_count() or 1)) - (cpus or set())
    if cpus and others:                 # this process (a few wakeups per token)
        os.sched_setaffinity(0, others) # off the engine's cores: a preempted
                                        # thread of a decode job holds up all
    n = engine.talks if engine.talks > 1 else 0
    room = ", %d chats in at most %d MiB" % (n, (engine.ctx * engine.row_bytes + (3 + n) * engine.state_bytes) >> 20) if n else ""
    sys.stderr.write("%s ready in %.1f s: ctx %d%s, npu %d, npu attention %d, %d threads; http://%s:%d/v1\n" % (
        cfg.name, time.time() - t0, engine.ctx, room, engine.npu, engine.npu_attention, engine.threads, cfg.host,
        cfg.port))
    if clock:
        sys.stderr.write("hotter than %g C the board reads at %d MHz, from at most %g C (%s)\n" % (cfg.cool, clock.mhz, clock.cool, ", ".join(
            "%s: else %d" % (os.path.basename(os.path.dirname(path)), khz // 1000) for path, khz in clock.full.items()) or
            "once it has been at %d C or less: until then nobody knows the clocks' limits" % HOT_SURE))
    httpd = Listener((cfg.host, cfg.port), Handler)
    httpd.engine, httpd.cfg = engine, cfg

    def ends(*_):
        nonlocal over
        if engine.leaving and not over:
            over = True                     # (once: what follows has to be done)
            raise KeyboardInterrupt
        httpd.asked = True
    over = False
    signal.signal(signal.SIGTERM, ends)
    signal.signal(signal.SIGINT, ends)
    if clock and signal.getsignal(signal.SIGHUP) == signal.SIG_DFL:     # (the terminal it was started in is gone)
        signal.signal(signal.SIGHUP, ends)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    sys.stderr.write("%s ends when the engine has done the part of the request that it is at\n" % cfg.name)
    httpd.server_close()
    with contextlib.suppress(KeyboardInterrupt):    # (asked once more: the engine is left to end alone)
        engine.leave()
        t0 = time.monotonic()                       # who has an answer gets the end of it
        for t in threading.enumerate():
            if t is not threading.main_thread():
                with contextlib.suppress(RuntimeError):     # (one that another thread is just starting)
                    t.join(max(t0 + 2 - time.monotonic(), 0))
        over = True
    if clock:
        clock.close()
    if engine.failed():                             # (lost() leaves it to this)
        sys.stderr.write("the engine ended after a failure of the NPU or the GPU\n")
        sys.exit(EXIT_HW)


if __name__ == "__main__":
    main()
