"""Torture Crab's clock from outside: every interface, limit and kind of position.

    export CRAB_BIN=path/to/crab CRAB_DATA=path/to/data
    python clock_torture.py --gpu --arena --out DIR   # quick: under 10 minutes
    python clock_torture.py --case siu/move-20/bag40/t4
    python clock_torture.py --suite full --estimate

It drives the real binary over SIU, NDJSON, the REPL and `crab bot`, and with
`--arena` plays whole games through `crab-arena run`. `quick` meets every
condition once, the likeliest faults first. `fast` is the part test_clock.py
runs. `full` is exhaustive, and nobody needs to wait for it. What must hold:

- every request gets one answer, legal and with the right score;
- it comes by its limit plus `--tolerance`, and a `stop` is answered within
  `--stop-tolerance`. A stall of the machine itself, seen by a watcher
  thread at the same priority, is added to the limit, and a late case runs
  again (`--tries`): `late` means late every time, `late-once` once;
- it is never a pass by accident, and never clearly worse than the static
  move. A second crab process prices the two on common worlds, or exactly
  when the bag is empty;
- it says why it stopped, and the reason fits what happened;
- a search with an iteration limit gives the same result on any number of
  threads;
- memory, threads and handles stay flat over a long session;
- no clock is ever overspent.

Each failure prints the command that runs its case alone. Exit status 1 means
something failed.
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import dataclasses
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import crabproc
from crabproc import LEXICON, Crab

HERE = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"
if WINDOWS:
    ctypes.WinDLL("winmm").timeBeginPeriod(1)

now = time.perf_counter
FULL = [9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1]  # A to Z; two blanks
ANALYSIS_GRACE = 20  # ms past its movetime by which a timed analysis is answered (docs/api/siu.md)
STOPS = {"time", "done", "late", "stop", "loading", "busy", "spent", "error"}


# ---------------------------------------------------------------- positions

def parse_board(field: str) -> str:
    board = "".join("." * int(m) if m.isdigit() else m for m in re.findall(r"\d+|[A-Za-z]", field))
    assert len(board) == 225, field
    return board


@dataclasses.dataclass(frozen=True)
class Position:
    name: str
    cgp: str

    @property
    def board(self) -> str:
        return parse_board(self.cgp.split()[0])

    @property
    def racks(self) -> list[str]:
        return self.cgp.split()[1].split("/")

    @property
    def bag(self) -> int:
        seen = 225 - self.board.count(".") + len(self.racks[0])
        return max(0, 100 - seen - 7)


def positions() -> dict[str, Position]:
    """`fixtures/clock_positions.tsv`: a name and a CGP a line. bagN are real
    NWL23 positions with N tiles in the bag; the others are the odd ones."""
    out = {}
    for line in (HERE / "fixtures" / "clock_positions.tsv").read_text().splitlines():
        if line and not line.startswith("#"):
            name, cgp = line.split("\t")
            out[name] = Position(name, f"{cgp} -lex {LEXICON}")
    return out


def canon(board: str, text: str):
    """A comparable form of a move in SIU or GCG notation."""
    t = text.strip()
    if t.lower() in ("pass", "-", "(pass)"):
        return "pass"
    if t.startswith(("ex.", "-")):
        return "ex." + "".join(sorted(t[3:] if t.startswith("ex.") else t[1:]))
    m = re.fullmatch(r"(\d+[A-O]|[A-O]\d+)[ .](.+)", t)
    if not m:
        return t
    at, word = m[1], re.sub(r"[()]", "", m[2])
    across = at[0].isdigit()
    r, c = (int(at[:-1]) - 1, ord(at[-1]) - 65) if across else (int(at[1:]) - 1, ord(at[0]) - 65)
    placed = []
    for i, ch in enumerate(word):
        sq = r * 15 + c + i if across else (r + i) * 15 + c
        if board[sq] == ".":
            placed.append((sq, ch))
    return tuple(sorted(placed))


# ---------------------------------------------------------------- processes

class Timed(Crab):
    """A crab process whose output lines carry their arrival times."""

    def _pump(self, stream, q):
        for line in stream:
            q.put((now(), line.rstrip("\r\n")))
        q.put(None)

    def line(self, timeout: float):
        """(time, text), or None at the end of the output; TimeoutError."""
        try:
            return self.lines.get(timeout=max(0.001, timeout))
        except crabproc.queue.Empty:
            raise TimeoutError from None


@dataclasses.dataclass
class Answer:
    """What came back for one request."""
    move: str | None = None
    score: int | None = None
    ms: float = 0.0             # from the request, or from `stop`
    total: float = 0.0          # from the request
    reason: str | None = None   # why it stopped, as the output says it
    static: bool = False        # the engine calls it a static fallback
    clock: dict = dataclasses.field(default_factory=dict)
    trace: str = ""
    player: str = ""
    error: str | None = None
    text: list[str] = dataclasses.field(default_factory=list)

    def spent(self, words: list[str]):
        """The turn's clock report: `grant 1980 limit 2000 ... stop time`."""
        f = dict(zip(words[::2], words[1::2]))
        self.reason = f.pop("stop", None)
        self.clock = {k: float(v) for k, v in f.items()}


class Host:
    """One session. `request` starts a turn or an analysis, `finish` reads it."""

    def __init__(self, args, threads: int, env: dict, engine: str):
        flags = ["--threads", str(threads), "--lexicon", LEXICON, "--engine", engine]
        self.p = Timed(self.mode, *flags, env=env)
        self.args = args
        self.at = None
        self.sent = 0.0
        self.stopped = 0.0
        self.turns = 0

    # Each interface says how it writes a request (`command`) and reads an
    # answer (`read`, true at its last line).
    mode = ""
    can_stop = True
    has_reason = True

    def load(self, pos: Position):
        self.at = pos

    def ready(self):
        pass

    def write(self, line: str):
        self.p.send(line)

    def request(self, action: str, limit, pos: Position):
        self.sent, self.stopped = now(), 0.0
        self.turns += 1
        self.write(self.command(action, limit, pos))

    def stop(self):
        self.stopped = now()
        self.write(self.STOP)

    STOP = "stop"

    def finish(self, timeout: float) -> Answer:
        """The answer, or `error` "no-answer" / "ended"."""
        a = Answer()
        end = now() + timeout
        while True:
            try:
                got = self.p.line(end - now())
            except TimeoutError:
                a.error = "no-answer"
                return a
            if got is None:
                a.error = f"ended: exit {self.p.proc.poll()} {' | '.join(self.p.stderr[-3:])}"
                return a
            t, text = got
            a.text.append(text)
            if self.read(a, text):
                a.total = (t - self.sent) * 1e3
                a.ms = (t - self.stopped) * 1e3 if self.stopped else a.total
                return a

    def extra(self) -> list[str]:
        """Any further final answer already written: there must be none."""
        out = []
        while True:
            try:
                got = self.p.lines.get_nowait()
            except crabproc.queue.Empty:
                return out
            if got and self.read(Answer(), got[1]):
                out.append(got[1])

    def close(self):
        self.p.kill()


class Siu(Host):
    mode = "siu"

    def load(self, pos):
        if self.at != pos:
            self.write(f"position cgp {pos.cgp}")
        self.at = pos

    def ready(self):
        self.write("isready")
        end = now() + 120
        while (got := self.p.line(end - now())) and got[1] != "readyok":
            pass

    def command(self, action, limit, pos):
        if action == "turn":
            return "go auto " + " ".join(f"{SIU_CLOCK[k]} {v}" for k, v in limit.items())
        what = "endgame" if pos.bag == 0 else "sim"
        return f"go {what} " + " ".join(f"{k} {v}" for k, v in limit.items())

    def read(self, a, text):
        w = text.split()
        if text.startswith("info string error ") and w[3] not in ("x-crab-turn-failed", "x-crab-internal", "busy"):
            a.error = " ".join(w[3:])
            return True
        if text.startswith("info string error "):
            a.trace += text
        elif text.startswith("info string trace "):
            a.trace += text[18:]
        elif text.startswith("info string provenance "):
            a.static = "x-crab-player=static-fallback" in text
            a.player = " ".join(w for w in text.split() if w.startswith(("x-crab-player=", "x-crab-fallback=", "x-crab-search=")))
        elif text.startswith("info x-crab-turn "):
            a.score = int(w[3])
            a.spent(w[4:])
        elif text.startswith("info sim status "):
            a.reason = w[3]
        elif text.startswith("info endgame ") and "x-crab-stop" in w:
            a.reason = w[w.index("x-crab-stop") + 1]
        elif text.startswith("bestmove "):
            a.move = w[1]
            return True
        return False


SIU_CLOCK = {"movetime": "movetime", "time": "x-crab-time", "inc": "x-crab-inc", "basetime": "x-crab-basetime"}


PHONY = "#player1 A A\n#player2 B B\n>A: ABCDE?? 8H qz +0 0\n#rack2 AEINRST\n"


class Ndjson(Host):
    mode = "json"
    STOP = '{"cmd":"stop"}'

    def write(self, line):
        self.p.send(line)

    def load(self, pos):
        if self.at != pos and pos.name == "phony":
            # A phony that stood: only a GCG can say it.
            self.write(json.dumps({"cmd": "position", "gcg": PHONY, "turn": 2}))
        elif self.at != pos:
            self.write(json.dumps({"cmd": "position", "cgp": pos.cgp}))
        self.at = pos

    def ready(self):
        self.write('{"cmd":"isready"}')
        end = now() + 120
        while (got := self.p.line(end - now())) and '"readyok"' not in got[1]:
            pass

    def command(self, action, limit, pos):
        if action == "turn":
            return json.dumps({"cmd": "play", **limit})
        limit = dict(limit) or {"infinite": True}
        return json.dumps({"cmd": "go", **limit})

    def read(self, a, text):
        m = json.loads(text)
        if m["type"] == "error" and m["code"] not in ("turn-failed", "busy"):
            a.error = f"{m['code']} {m['message']}"
            return True
        if m["type"] == "error":
            a.trace += text
        if m["type"] == "turn":
            a.move, a.score, a.static = m["move"], m["score"], m["fallback"]
            c = m.get("clock", {})
            a.clock = {k.replace("_ms", "").replace("elapsed", "time"): v for k, v in c.items() if k != "stop"}
            a.reason, a.trace = c.get("stop"), a.trace + m["trace"]
            return True
        if m["type"] == "bestmove":
            a.move, a.reason = m["best"], m["stop"]
            return True
        return False


class Repl(Host):
    mode = "repl"
    # `play` prints its trace after the move, and blocks the reader.
    has_reason = False

    def __init__(self, args, threads, env, engine):
        super().__init__(args, threads, env, engine)
        self.warm = False

    def load(self, pos):
        if self.at != pos:
            self.write(f"cgp {pos.cgp}")
        self.at = pos

    def ready(self):
        # Its first `play` builds the player.
        if not self.warm and self.at.name != "over":
            self.request("turn", {"movetime": 1}, self.at)
            self.finish(120)
            self.warm = True
        self.write("no-such-command")
        end = now() + 120
        while (got := self.p.line(end - now())) and "unknown command no-such-command" not in got[1]:
            pass

    def command(self, action, limit, pos):
        if action == "turn":
            ms = limit.get("movetime")
            if set(limit) == {"movetime"}:
                return f"play {ms}"
            return "play " + " ".join(f"{k} {v}" for k, v in limit.items())
        if not limit:
            return "infinite"
        return "sim " + " ".join(f"{'worlds' if k == 'iterations' else k} {v}" for k, v in limit.items())

    def read(self, a, text):
        t = re.sub(r"^(crab> )+", "", text)
        if t.startswith("error: "):
            a.error = t[7:]
            return True
        if m := re.match(r"(\S+) plays (.+) for (-?\d+)$", t):
            a.move, a.score, a.static = m[2], int(m[3]), m[1] == "static-fallback"
            return True
        if t.startswith("stopped: "):
            a.reason = t[9:]
        if t.startswith("best: "):
            a.move = t[6:]
            return True
        return False


class Bot(Host):
    mode = "bot"
    can_stop = False

    def command(self, action, limit, pos):
        ms = limit["movetime"] if set(limit) == {"movetime"} else ",".join(f"{k}={v}" for k, v in limit.items())
        return f"mc {ms} {pos.bag} {pos.cgp}"

    def read(self, a, text):
        if text.startswith("ERROR: "):
            a.error = text[7:]
        elif text == "ARENA_END":
            if a.move is None and a.error is None:
                a.error = "an empty reply"
            return True
        elif text.startswith("ARENA_CLOCK "):
            a.spent(text.split()[1:])
        elif not text.startswith(("ARENA_INFER", "Sim winner", "Iters")):
            play, score = text.rsplit(" ", 1)
            a.move, a.score = play, int(score)
        return False


HOSTS = {h.mode: h for h in (Siu, Ndjson, Repl, Bot)}


# ---------------------------------------------------------------- watching

class Watcher(threading.Thread):
    """Sees how long the machine itself holds back a thread that is ready."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stalls: collections.deque = collections.deque(maxlen=100_000)
        self.start()

    def run(self):
        last = now()
        while True:
            time.sleep(0.001)
            t = now()
            if t - last > 0.005:
                self.stalls.append((t, t - last - 0.002))
            last = t

    def since(self, start: float) -> float:
        """The longest stall since `start`, in ms."""
        return max((s for t, s in list(self.stalls) if t >= start), default=0.0) * 1e3


def usage(pid: int) -> dict[str, float]:
    """Private memory in MB, threads and handles of a process."""
    if not WINDOWS:
        status = Path(f"/proc/{pid}/status").read_text()
        kb = lambda k: int(re.search(rf"^{k}:\s+(\d+)", status, re.M)[1])
        return {"mb": kb("RssAnon") / 1024, "threads": kb("Threads"), "handles": len(os.listdir(f"/proc/{pid}/fd"))}

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (n, ctypes.c_size_t) for n in ("peak", "working", "qpp", "qp", "qnp", "qn", "pagefile", "peakfile", "private")]

    class Entry(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("usage", ctypes.c_ulong), ("pid", ctypes.c_ulong), ("heap", ctypes.c_size_t),
                    ("module", ctypes.c_ulong), ("threads", ctypes.c_ulong), ("parent", ctypes.c_ulong),
                    ("pri", ctypes.c_long), ("flags", ctypes.c_ulong), ("exe", ctypes.c_char * 260)]

    k = ctypes.windll.kernel32
    k.OpenProcess.restype = k.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    h = ctypes.c_void_p(k.OpenProcess(0x1010, False, pid))
    c, n = Counters(cb=ctypes.sizeof(Counters)), ctypes.c_ulong()
    k.K32GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
    k.GetProcessHandleCount(h, ctypes.byref(n))
    k.CloseHandle(h)
    snap, e, threads = ctypes.c_void_p(k.CreateToolhelp32Snapshot(2, 0)), Entry(size=ctypes.sizeof(Entry)), 0
    more = k.Process32First(snap, ctypes.byref(e))
    while more:
        if e.pid == pid:
            threads = e.threads
        more = k.Process32Next(snap, ctypes.byref(e))
    k.CloseHandle(snap)
    return {"mb": c.private / 2**20, "threads": threads, "handles": n.value}


class Load:
    """Busy processes, one per logical processor unless told otherwise."""

    def __init__(self, n: int):
        self.procs = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(n)]
        time.sleep(0.5)

    def close(self):
        for p in self.procs:
            p.kill()
            p.wait()


class Oracle:
    """A separate crab process: the legal moves of a position, and the price
    of two moves on common worlds."""

    def __init__(self, args):
        env = {"CUDA_VISIBLE_DEVICES": "-1"}
        old = os.environ.get("CRAB_BIN")
        if args.oracle:
            os.environ["CRAB_BIN"] = args.oracle
        self.h = Siu(args, args.judge_threads, env, "v2")
        if old:
            os.environ["CRAB_BIN"] = old
        self.args = args
        self.lists: dict[str, tuple] = {}
        self.prices: dict[tuple, dict] = {}

    def ask(self, line: str, last, timeout: float = 120) -> list[str]:
        self.h.write(line)
        out, end = [], now() + timeout
        while True:
            got = self.h.p.line(end - now())
            if got is None:
                raise RuntimeError(f"the oracle ended at {line!r}: {self.h.p.stderr[-3:]}")
            out.append(got[1])
            if last(got[1]):
                return out

    def legal(self, pos: Position) -> dict:
        """canonical move -> (text, score, equity), best static move first."""
        if pos.cgp not in self.lists:
            self.h.at = None
            self.h.load(pos)
            got = self.ask("x-crab-gen", lambda l: l.startswith(("x-crab-genok", "info string error")))
            if any("error" in l and "game-over" not in l for l in got):
                raise RuntimeError(f"the oracle refuses {pos.name}: {got[:2]}")
            moves = {}
            for l in got:
                w = l.split()
                if w[0] == "move":
                    moves[canon(pos.board, w[1])] = (w[1], int(w[3]), float(w[5]))
            self.lists[pos.cgp] = moves
        return self.lists[pos.cgp]

    def compare(self, pos: Position, a: str, b: str) -> dict:
        """How much better `b` is than `a`: win % and its standard error, or
        at an empty bag the exact outcome and spread."""
        key = (pos.cgp, a, b)
        if key in self.prices:
            return self.prices[key]
        self.h.at = None
        self.h.load(pos)
        final = lambda l: l.startswith("bestmove") or l.startswith("info string error")
        if pos.bag == 0:
            got = self.ask(f"go endgame movetime {self.args.judge_ms * 5} top 2 only {a} {b}", final)
            v = {}
            for l in got:
                if m := re.match(r"info endgame .*?move (\S+) spread (-?\d+) exact (\d)", l):
                    v[m[1]] = (int(m[2]), m[3] == "1")
            mine, theirs = (int(x) for x in pos.cgp.split()[2].split("/"))
            sign = lambda s: (s > 0) - (s < 0)
            end = {m: mine - theirs + s for m, (s, _) in v.items()}
            r = {"exact": len(v) == 2 and all(e for _, e in v.values()),
                 "win": 50.0 * (sign(end.get(b, 0)) - sign(end.get(a, 0))), "se": 0.0,
                 "spread": float(end.get(b, 0) - end.get(a, 0))}
        else:
            got = self.ask(f"go sim iterations {self.args.judge_worlds} movetime {self.args.judge_ms} seed 99 only {a} {b}", final)
            v = {}
            for l in got:
                if l.startswith("info sim move "):
                    w = l.split()
                    f = dict(zip(w[2::2], w[3::2]))
                    v[f["move"]] = f
            fa, fb = v.get(a, {}), v.get(b, {})
            gap = max(float(f.get("x-crab-gapse", 0)) for f in (fa, fb))
            r = {"exact": False, "win": float(fb.get("wp", 50)) - float(fa.get("wp", 50)), "se": gap,
                 "spread": float(fb.get("eq", 0)) - float(fa.get("eq", 0)), "worlds": int(fa.get("iters", 0))}
        self.prices[key] = r
        return r

    def close(self):
        self.h.close()


# ---------------------------------------------------------------- cases

@dataclasses.dataclass(frozen=True)
class Case:
    """`iface/action/position/tN[/condition]`.

    move-MS        a game turn of MS
    sim-MS         a timed analysis
    clock-MS[+INC] a game turn with MS left on the clock
    iter-N         an analysis of N iterations
    inf-MS         an endless analysis, stopped after MS
    halt-MS        a 30 s turn stopped after MS, then a turn of 500 ms, which
                   must be searched
    busy-MS        a second request MS into a 700 ms search, refused or
                   queued, never answered in the first one's place
    quit-MS        `quit` MS into an endless analysis
    same-N         an analysis of N iterations on 1, 2, 4 ... threads
    soak-N         N short turns and stops in one process
    game-MS[+INC]  a whole game, MS a side; arena/game-MS/ONE+TWO plays the
                   two players in both seats through `crab-arena run`

    Conditions: cold (a new process, nothing awaited), load (a busy machine),
    nogpu (the hybrid without a device), gpu (the hybrid with one).
    """
    iface: str
    action: str
    pos: str
    threads: int
    cond: str = ""

    @property
    def id(self) -> str:
        return f"{self.iface}/{self.action}/{self.pos}/t{self.threads}" + (f"/{self.cond}" if self.cond else "")

    @staticmethod
    def parse(text: str) -> "Case":
        p = text.split("/")
        return Case(p[0], p[1], p[2], int(p[3][1:]), p[4] if len(p) > 4 else "")

    @property
    def kind(self) -> str:
        return self.action.split("-")[0]

    @property
    def value(self) -> int:
        return int(self.action.split("-")[1].split("+")[0])

    @property
    def inc(self) -> int:
        return int(self.action.split("+")[1]) if "+" in self.action else 0

    @property
    def seconds(self) -> float:
        """About how long it takes, for the estimate."""
        v = self.value / 1e3
        if self.kind == "clock" and self.value >= 1000:
            v *= 0.6 if self.pos in ("bag1", "bag2", "bag3") else 0.5
        base = {"move": v, "sim": v, "clock": min(v, v / 8 + 0.02), "iter": min(6, 0.2 + self.value / 2e3),
                "inf": v + 0.05, "halt": v + 0.6, "busy": 0.8, "quit": v + 1.5, "same": 6 * (0.4 + self.value / 2e3),
                "soak": self.value * 0.045, "game": 2 * v * 0.7 + 4 + (2 * v * 0.7 + 5 if self.iface == "arena" else 0)}[self.kind]
        return base + (1.5 if self.cond == "cold" else 0) + 0.15


@dataclasses.dataclass
class Failure:
    kind: str
    case: Case
    detail: str
    note: bool = False      # worth reading, but not a failure


class Runner:
    def __init__(self, args):
        self.args = args
        self.pos = positions()
        self.watch = Watcher()
        self.oracle = Oracle(args)
        self.hosts: dict[tuple, Host] = {}
        self.rows: list[dict] = []
        self.load: Load | None = None
        self.gaps: dict[str, list[float]] = collections.defaultdict(list)

    # -- sessions

    def env(self, case: Case) -> tuple[dict, str]:
        env = {} if case.cond == "gpu" else {"CUDA_VISIBLE_DEVICES": "-1"}
        return env, "hybrid" if case.cond in ("gpu", "nogpu") else "v2"

    def host(self, case: Case) -> Host:
        env, engine = self.env(case)
        if case.cond == "cold":
            return HOSTS[case.iface](self.args, case.threads, env, engine)
        key = (case.iface, case.threads, engine, case.cond == "gpu")
        h = self.hosts.get(key)
        if h is None or h.p.proc.poll() is not None:
            for k in [k for k in self.hosts if k != key]:
                self.hosts.pop(k).close()
            h = self.hosts[key] = HOSTS[case.iface](self.args, case.threads, env, engine)
            if case.iface == "bot":
                # The bot builds its player before its first answer.
                h.request("turn", {"movetime": 1}, self.pos["bag40"])
                h.finish(120)
        return h

    def drop(self, h: Host):
        h.close()
        self.hosts = {k: v for k, v in self.hosts.items() if v is not h}

    def close(self):
        for h in self.hosts.values():
            h.close()
        self.oracle.close()
        if self.load:
            self.load.close()

    # -- checks

    def row(self, case: Case, a: Answer, limit: float | None, **more):
        self.rows.append({"case": case.id, "bag": self.pos[case.pos].bag if case.pos in self.pos else None, "limit": limit,
                          "ms": round(a.ms, 1), "total": round(a.total, 1), "move": a.move, "score": a.score,
                          "static": a.static, "reason": a.reason, "player": a.player, "clock": a.clock, "error": a.error, "trace": a.trace[:300], **more})

    def sound(self, case: Case, pos: Position, a: Answer, judge: bool = True) -> list[Failure]:
        """One legal answer with its score, no accidental pass, no blunder."""
        fail = lambda kind, detail, note=False: Failure(kind, case, detail, note)
        if a.error == "no-answer":
            return [fail("no-answer", f"nothing came back; last lines {a.text[-2:]}")]
        if a.error:
            return [fail("error", a.error)]
        moves = self.oracle.legal(pos)
        key = canon(pos.board, a.move)
        if key not in moves:
            # A pass is always legal, and is listed only when it stands alone.
            if key != "pass":
                return [fail("illegal", f"{a.move} is not a legal move")]
        elif a.score is not None and a.score != moves[key][1]:
            return [fail("wrong-score", f"{a.move} scores {moves[key][1]}, not {a.score}")]
        if not moves or key == next(iter(moves)):
            self.gaps[case.action].append(0.0)
            return []
        best, _, eq = next(iter(moves.values()))
        if a.static and key in moves and moves[key][2] < eq - 1e-3:
            return [fail("wrong-static", f"the static fallback {a.move} (equity {moves[key][2]}) is not the static best {best} ({eq})")]
        if not judge and key != "pass":
            return []
        mine = moves[key][0] if key in moves else "pass"
        r = self.oracle.compare(pos, mine, best)
        self.gaps[case.action].append(r["win"])
        said = f"{a.move} against the static {best}: static is {r['win']:+.1f} win% (se {r['se']:.1f}), {r['spread']:+.1f} points better"
        worse = r["win"] > max(3.0, 4 * r["se"]) or (r["exact"] and (r["win"] > 0 or r["win"] == 0 and r["spread"] > 5))
        if key == "pass" and (worse or (pos.bag > 0 and r["win"] > 2 * r["se"])):
            return [fail("accidental-pass", said)]
        return [fail("below-static", said)] if worse else []

    def on_time(self, a: Answer, limit: float, start: float, tolerance: float | None = None) -> float:
        """How late the answer is beyond limit, tolerance and stalls, in ms."""
        return a.ms - limit - (self.args.tolerance if tolerance is None else tolerance) - self.watch.since(start)

    def refused(self, case: Case, a: Answer) -> list[Failure]:
        """The answer to a request on a finished game."""
        if a.error and "game-over" in a.error.replace(" ", "-") or a.error and "went out" in a.error:
            return []
        return [Failure("not-refused", case, f"a finished game got {a.move or a.error}")]

    # -- the kinds of case

    def run(self, case: Case) -> list[Failure]:
        if case.cond == "load" and self.load is None:
            self.load = Load(self.args.load or os.cpu_count())
        elif case.cond != "load" and self.load:
            self.load.close()
            self.load = None
        if case.iface == "arena":
            for h in list(self.hosts.values()):
                self.drop(h)
            return arena(self.args, case)
        name = {"move": "timed", "sim": "timed", "clock": "timed"}.get(case.kind, case.kind)
        late, tries = [], 1 if case.kind in ("soak", "game", "same") else self.args.tries
        for n in range(tries):
            try:
                failures = getattr(self, "do_" + name)(case)
            except (TimeoutError, RuntimeError) as err:
                failures = [Failure("no-answer", case, f"{type(err).__name__} {err}")]
                for h in list(self.hosts.values()):
                    self.drop(h)
            except (ValueError, KeyError, IndexError) as err:
                failures = [Failure("unreadable", case, f"{type(err).__name__} {err}")]
                for h in list(self.hosts.values()):
                    self.drop(h)
            timing = ("late", "slow-stop", "misreport", "stop-static", "still-busy")
            other = [f for f in failures if f.kind not in timing]
            now_late = [f for f in failures if f.kind in timing]
            late += now_late
            if other or not now_late:
                break
        if late and len(late) < n + 1 and not other:
            f = late[0]
            quiet = not self.args.busy_machine
            return [Failure(f.kind + "-once", case, f"{f.detail} (once in {n + 1} tries)", note=not quiet)]
        return other + late[:1]

    def limit(self, case: Case) -> dict:
        if case.kind == "clock":
            return {"time": case.value, **({"inc": case.inc} if case.inc else {})}
        return {"movetime": case.value}

    def do_timed(self, case: Case) -> list[Failure]:
        pos, h = self.pos[case.pos], self.host(case)
        cold = case.cond == "cold"
        if pos.name != "over":
            self.oracle.legal(pos)
        h.load(pos)
        if not cold:
            h.ready()
        start = now()
        h.request("sim" if case.kind == "sim" else "turn", self.limit(case), pos)
        a = h.finish(case.value / 1e3 + self.args.patience)
        self.row(case, a, case.value)
        out = self.after(case, h, a)
        if pos.name == "over":
            out += self.refused(case, a)
        elif case.kind == "clock" and a.error and re.search(r"bad-go|bad-request|usage|invalid digit|unknown", a.error):
            return [Failure("no-clock", case, f"this build takes no remaining time: {a.error}")]
        else:
            out += self.sound(case, pos, a, judge=case.value <= self.args.judge_below)
        # A cold process first reads its word lists. Nothing can answer before.
        grace = (self.args.cold if cold else 0) + (ANALYSIS_GRACE if case.kind == "sim" else 0)
        over = self.on_time(a, case.value + grace, start)
        if a.error is None and over > 0:
            out.append(Failure("late", case, f"answered {a.ms:.0f} ms after a limit of {case.value} ms (stall {self.watch.since(start):.0f} ms)"))
        out += self.reasons(case, a, h)
        if cold:
            h.close()
        return out

    def reasons(self, case: Case, a: Answer, h: Host) -> list[Failure]:
        """The output says why it stopped, and it fits."""
        if a.error or not h.has_reason and case.kind not in ("sim", "inf", "iter"):
            return []
        fail = lambda detail: [Failure("reason", case, detail)]
        if a.reason is None:
            return fail("the answer does not say why it stopped")
        if case.kind in ("move", "clock", "halt"):
            if a.reason not in STOPS:
                return fail(f"unknown stop reason {a.reason}")
            c = a.clock
            if c.get("grant", 0) > c.get("limit", 0) + 1:
                return fail(f"grant {c['grant']} above its limit {c['limit']}")
            if c.get("limit", 0) > max(1, case.value if case.kind != "halt" else 30_000) + 1:
                return fail(f"limit {c['limit']} above the {case.value} ms there were")
            if case.kind == "clock" and case.value >= 1000 and self.pos[case.pos].bag and c.get("limit", 1e9) < 0.015 * case.value:
                return fail(f"with {case.value} ms left it may use only {c['limit']:.0f} ms")
            if "time" in c and abs(c["time"] - a.total) > self.args.tolerance + self.watch.since(h.sent):
                return [Failure("misreport", case, f"it says {c['time']:.0f} ms, and took {a.total:.0f}")]
            if a.reason == "time" and a.total < 0.5 * c.get("grant", 0):
                return fail(f"it says the time ran out, after {a.total:.0f} of {c['grant']} ms")
        elif case.kind == "sim" and a.reason == "movetime" and a.total < 0.7 * case.value:
            return fail(f"it says movetime, after {a.total:.0f} of {case.value} ms")
        return []

    def after(self, case: Case, h: Host, a: Answer) -> list[Failure]:
        """One answer only, and no crash."""
        out = [Failure("twice", case, f"a second answer: {l}") for l in h.extra()]
        if h.p.panicked():
            out.append(Failure("panic", case, " | ".join(h.p.stderr[-3:])))
        if case.cond == "gpu" and "x-crab-fallback=" in a.player:
            out.append(Failure("no-gpu", case, f"the hybrid did not run ({a.player}): set CRAB_SPATIAL_LEAF_MODEL, or check the device"))
        if a.error and a.error.startswith(("no-answer", "ended")):
            self.drop(h)
        return out

    def do_iter(self, case: Case) -> list[Failure]:
        pos, h = self.pos[case.pos], self.host(case)
        h.load(pos)
        h.ready()
        h.request("sim", {"iterations": case.value, "movetime": self.args.iter_ms}, pos)
        a = h.finish(self.args.iter_ms / 1e3 + self.args.patience)
        self.row(case, a, self.args.iter_ms)
        out = self.after(case, h, a) + self.sound(case, pos, a, judge=False) + self.reasons(case, a, h)
        if a.reason == "movetime" and a.total < 0.7 * self.args.iter_ms:
            out.append(Failure("reason", case, f"it says movetime, after {a.total:.0f} of {self.args.iter_ms} ms"))
        return out

    def do_inf(self, case: Case) -> list[Failure]:
        pos, h = self.pos[case.pos], self.host(case)
        h.load(pos)
        h.ready()
        h.request("sim", {}, pos)
        time.sleep(case.value / 1e3)
        start = now()
        h.stop()
        a = h.finish(self.args.patience)
        self.row(case, a, None)
        out = self.after(case, h, a) + self.sound(case, pos, a, judge=False) + self.reasons(case, a, h)
        # A search that proves its answer ends on its own, before the stop.
        if a.error is None and self.on_time(a, 0, start, self.args.stop_tolerance) > 0:
            out.append(Failure("slow-stop", case, f"stop was answered after {a.ms:.0f} ms (stall {self.watch.since(start):.0f} ms)"))
        if a.reason == "movetime":
            out.append(Failure("reason", case, "an endless search says movetime"))
        return out

    def do_halt(self, case: Case) -> list[Failure]:
        pos, h = self.pos[case.pos], self.host(case)
        h.load(pos)
        h.ready()
        h.request("turn", {"movetime": 30_000}, pos)
        time.sleep(case.value / 1e3)
        start = now()
        h.stop()
        a = h.finish(self.args.patience)
        self.row(case, a, None)
        out = self.after(case, h, a) + self.sound(case, pos, a, judge=case.value >= 200) + self.reasons(case, a, h)
        if a.error is None and self.on_time(a, 0, start, self.args.stop_tolerance) > 0:
            out.append(Failure("slow-stop", case, f"stop was answered after {a.ms:.0f} ms (stall {self.watch.since(start):.0f} ms)"))
        if a.static and case.value >= 200:
            out.append(Failure("stop-static", case, f"{case.value} ms of search were thrown away: {a.trace[:160]}"))
        # The next turn has its own half second, and must use it.
        start = now()
        h.request("turn", {"movetime": 500}, pos)
        b = h.finish(self.args.patience)
        self.row(case, b, 500, second=True)
        out += self.after(case, h, b) + self.sound(case, pos, b, judge=False)
        if b.static:
            out.append(Failure("still-busy", case, f"the turn after a stop was not searched: {b.trace[:160]}"))
            # The stopped search still runs: it would block the next case too.
            self.drop(h)
        if b.error is None and self.on_time(b, 500, start) > 0:
            out.append(Failure("late", case, f"the turn after a stop answered {b.ms:.0f} ms after a limit of 500 ms"))
        return out

    def do_busy(self, case: Case) -> list[Failure]:
        pos, h = self.pos[case.pos], self.host(case)
        other = self.pos["bag56" if pos.name != "bag56" else "bag40"]
        h.load(pos)
        h.ready()
        start = now()
        h.request("sim", {"movetime": 700}, pos)
        time.sleep(case.value / 1e3)
        # Another position and another turn, in the middle of the search.
        sent = h.sent
        h.load(other)
        h.write(h.command("turn", {"movetime": 5}, other))
        h.sent = sent
        a = h.finish(self.args.patience)
        self.row(case, a, 700)
        h.at = None
        out = self.sound(case, pos, a, judge=False)
        if a.error is None and self.on_time(a, 700 + ANALYSIS_GRACE, start) > 0:
            out.append(Failure("late", case, f"answered {a.ms:.0f} ms after a limit of 700 ms"))
        refusals = sum("busy" in l and "error" in l or "is running" in l for l in a.text)
        if h.mode == "siu" and refusals != 2 or h.mode == "json" and refusals != 2:
            out.append(Failure("busy", case, f"two commands during a search got {refusals} refusals"))
        # A piped REPL waits for a timed analysis, then plays the new line.
        if h.mode == "repl":
            b = h.finish(self.args.patience)
            out += self.sound(case, other, b, judge=False)
        h.load(other)
        h.ready()
        return out + self.after(case, h, a)

    def do_quit(self, case: Case) -> list[Failure]:
        pos, h = self.pos[case.pos], self.host(case)
        h.load(pos)
        h.ready()
        h.request("sim", {}, pos)
        time.sleep(case.value / 1e3)
        start = now()
        h.write('{"cmd":"quit"}' if h.mode == "json" else "quit")
        try:
            code = h.p.proc.wait(self.args.patience)
        except subprocess.TimeoutExpired:
            self.drop(h)
            return [Failure("no-answer", case, "quit did not end the process")]
        took = (now() - start) * 1e3
        out = [] if code == 0 else [Failure("panic", case, f"quit ended with status {code}: {h.p.stderr[-2:]}")]
        if took - self.watch.since(start) > self.args.stop_tolerance + 400:
            out.append(Failure("slow-stop", case, f"quit took {took:.0f} ms"))
        self.drop(h)
        return out

    def do_same(self, case: Case) -> list[Failure]:
        """The same work gives the same lines on any number of threads."""
        pos = self.pos[case.pos]
        seen: dict[int, list[str]] = {}
        for t in self.args.same_threads:
            c = dataclasses.replace(case, threads=t)
            h = self.host(c)
            h.load(pos)
            h.ready()
            limit = {"iterations": case.value} if pos.bag else {"movetime": 20_000}
            h.request("sim", {**limit, "seed": 7}, pos)
            a = h.finish(self.args.patience + 60)
            self.row(c, a, None)
            if a.error:
                return self.sound(c, pos, a)
            if pos.bag == 0 and a.reason not in (None, "exact"):
                continue
            timing = re.compile(r" (time|nps|nodes|threads|rollouttime|iters) \S+")
            keep = [timing.sub("", l) if pos.bag == 0 else re.sub(r" (time|nps|threads|rollouttime) \S+", "", l) for l in a.text]
            last = max((i for i, l in enumerate(keep) if l.startswith("info sim status")), default=0)
            seen[t] = [l for l in keep[last:] if not l.startswith(("info progress", "info string"))]
            if pos.bag == 0:
                seen[t] = seen[t][-1:]
        first = min(seen)
        out = []
        for t, lines in seen.items():
            if lines != seen[first]:
                d = next(((x, y) for x, y in zip(seen[first], lines) if x != y), ("", f"{len(lines)} lines"))
                out.append(Failure("not-deterministic", case, f"{t} threads differ from {first}: {d[1][:120]!r} is not {d[0][:120]!r}"))
        return out[:1]

    def do_soak(self, case: Case) -> list[Failure]:
        """Many turns in one process: right answers, flat memory, threads and handles."""
        h = self.host(case)
        rng = random.Random(case.value)
        names = [n for n in self.pos if n.startswith("bag")]
        out, samples, late, limits = [], [], [], [1, 5, 20, 20, 50]
        for i in range(case.value):
            pos = self.pos[rng.choice(names)]
            h.load(pos)
            if i == 0:  # A new process reads its word lists first: the cold cases judge that.
                h.ready()
            start = now()
            if h.can_stop and i % 10 == 9:
                h.request("sim", {}, pos)
                time.sleep(rng.random() * 0.03)
                h.stop()
                a, limit, tol = h.finish(self.args.patience), 0, self.args.stop_tolerance
            else:
                limit, tol = rng.choice(limits), None
                h.request("turn", {"movetime": limit}, pos)
                a = h.finish(self.args.patience)
            c = dataclasses.replace(case, pos=pos.name)
            self.row(c, a, limit, turn=i)
            bad = self.sound(c, pos, a, judge=False)
            out += [Failure(f.kind, case, f"turn {i + 1}, {pos.name}: {f.detail}") for f in bad + self.after(c, h, a)]
            # The position command is read before the turn, on the same clock.
            if a.error is None and self.on_time(a, limit, start, tol) > 0:
                late.append((a.ms - limit, f"turn {i + 1}, {pos.name}, {limit} ms: answered after {a.ms:.0f} ms"))
            if a.error and a.error.startswith(("no-answer", "ended")):
                return out
            if i % 5 == 0:
                samples.append(usage(h.p.proc.pid))
        # The first quarter fills caches, given enough turns to meet them all.
        # After that the lowest reading of each quarter must not climb: a peak
        # is a search in progress.
        q = len(samples) // 4
        if q >= 16:
            for what, room in (("mb", 24), ("threads", 3), ("handles", 24)):
                early, end = (min(s[what] for s in part) for part in (samples[q:2 * q], samples[-q:]))
                if end > early + room:
                    out.append(Failure("grows", case, f"{what} went from {early:.0f} to {end:.0f} in {case.value * 5 // 8} turns"))
            self.rows.append({"case": case.id, "usage": [samples[q], samples[-1]]})
        if late:
            out.append(Failure("late", case, f"{len(late)} of {case.value} turns; the worst: {max(late)[1]}", note=self.args.busy_machine))
        return out[:12]

    def do_game(self, case: Case) -> list[Failure]:
        """A whole game over one process that plays both sides, on its own
        remaining time. The host keeps the clock."""
        h = self.host(case)
        rng = random.Random(case.value * 1000 + case.inc)
        bag = [chr(65 + i) for i, n in enumerate(FULL) for _ in range(n)] + ["?"] * 2
        rng.shuffle(bag)
        racks = [[bag.pop() for _ in range(7)] for _ in range(2)]
        clocks, scores, zeros, seat, turn = [float(case.value)] * 2, [0, 0], 0, 0, 0
        board, lm, out, used = "/".join(["15"] * 15), "", [], [0.0, 0.0]
        while True:
            pos = Position(f"turn{turn + 1}", f"{board} {''.join(sorted(racks[seat]))}/ {scores[seat]}/{scores[1 - seat]} {zeros} -lex {LEXICON}{lm}")
            left = int(clocks[seat])
            h.load(pos)
            h.ready()
            start = now()
            h.request("turn", {"time": left, **({"inc": case.inc} if case.inc else {})}, pos)
            a = h.finish(left / 1e3 + self.args.patience)
            self.rows.append({"case": case.id, "turn": turn, "bag": len(bag), "left": left, "ms": round(a.ms, 1),
                              "move": a.move, "reason": a.reason, "player": a.player, "clock": a.clock, "error": a.error, "cgp": pos.cgp})
            if a.error and turn == 0:
                return [Failure("no-clock", case, f"this build takes no remaining time: {a.error}")]
            out += [Failure(f.kind, case, f"turn {turn + 1}, bag {len(bag)}, {left} ms left: {f.detail}") for f in self.sound(case, pos, a, judge=left < 500) + self.after(case, h, a)]
            if a.error or any(f.kind == "illegal" for f in out):
                return out
            clocks[seat] -= max(0.0, a.ms - self.watch.since(start))
            used[seat] += a.ms
            if clocks[seat] < 0:
                out.append(Failure("flag", case, f"turn {turn + 1}, bag {len(bag)}: used {a.ms:.0f} ms of the {left} ms left"))
                return out
            clocks[seat] += case.inc
            # Play it, by the other process's referee.
            o = self.oracle
            o.h.at = None
            o.h.load(pos)
            move = o.legal(pos).get(canon(pos.board, a.move), ("pass", 0, 0))
            o.h.write(f"position cgp {pos.cgp} moves {move[0]}")
            got = o.ask("x-crab-cgp", lambda l: re.match(r"\S+ \S*/\S* -?\d+/-?\d+ \d", l) or l.startswith("info string error"))
            board = got[-1].split()[0]
            scores[seat] += move[1]
            lm = f" -lm {move[0] if not move[0].startswith('ex.') else 'ex.%d' % len(move[0][3:])} {move[1]}"
            placed = canon(pos.board, a.move)
            gone = [("?" if c.islower() else c) for _, c in placed] if isinstance(placed, tuple) else list(placed[3:]) if placed != "pass" else []
            for t in gone:
                racks[seat].remove(t)
            racks[seat] += [bag.pop() for _ in range(min(len(gone), len(bag)))]
            if isinstance(placed, str) and placed != "pass":
                bag += gone
                rng.shuffle(bag)
            zeros = 0 if move[1] else zeros + 1
            turn += 1
            if not racks[seat] or zeros >= 6:
                break
            seat = 1 - seat
        self.rows.append({"case": case.id, "turns": turn, "scores": scores, "left": [round(c) for c in clocks], "used": [round(u) for u in used]})
        return out


# ---------------------------------------------------------------- arena games

def arena(args, case: Case) -> list[Failure]:
    """One pair of whole games through `crab-arena run`, both seats."""
    one, two = case.pos.split("+")
    data = Path(os.environ["CRAB_DATA"])
    find = lambda name: next((p for p in (data / "lexica" / "gaddag" / name, data / "lexica" / name) if p.exists()), None)
    # The word list with its GADDAG, but the leaves crab itself loads: RackNet V2 is bound to that pair.
    kwg, klv = find(f"{LEXICON}.kwg"), data / "lexica" / f"{LEXICON}.klv2"
    klv = klv if klv.exists() else find(f"{LEXICON}.klv2")
    folder = tempfile.mkdtemp(prefix="crab-torture-") if args.out is None else args.out
    out = Path(folder) / (case.id.replace("/", "-") + ".json")
    env = dict(os.environ) if case.cond == "gpu" else {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    cmd = [crabproc.crab_bin(), "run", str(out), str(kwg), str(args.seed), str(case.value),
           one, str(klv), two, str(klv), str(data), "strong", str(case.threads)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=case.value / 250 + 300, env=env)
    if r.returncode or not out.exists():
        return [Failure("error", case, f"exit {r.returncode}: {r.stderr.strip()[-300:]}")]
    return record(args, case, json.loads(out.read_text()))


def record(args, case: Case, m: dict) -> list[Failure]:
    """What an arena record says about its clocks."""
    failures = []
    for leg, g in enumerate(m["games"]):
        spent = [0, 0]
        for i, t in enumerate(g["turns"]):
            spent[t["actor"]] += t["elapsed_ns"] / 1e6
            g = t.get("grant") or {}
            grant = (g.get("hard_us") or g.get("us", 0)) / 1e3
            where = f"leg {leg} turn {i + 1} ({m['players'][t['actor']]}, bag {t['bag_count']}, grant {grant:.0f} ms)"
            if t["row"] is None:
                failures.append(Failure("flag", case, f"{where}: lost on time after {spent[t['actor']]:.0f} ms"))
            elif t["row"].lower().startswith(("(pass", "pass")) and t["bag_count"] > 0:
                failures.append(Failure("accidental-pass", case, f"{where}: passed: {t['row'][:120]}", note="last-draw" in t["row"]))
            if grant and t["elapsed_ns"] / 1e6 > grant + args.tolerance:
                failures.append(Failure("late", case, f"{where}: took {t['elapsed_ns'] / 1e6:.0f} ms"))
            if grant < 0.02 * (m["clock_ns"] / 1e6 - spent[t["actor"]]) / 20 and t["bag_count"] > 0:
                failures.append(Failure("no-time", case, f"{where}: almost no time, with {m['clock_ns'] / 1e6 - spent[t['actor']]:.0f} ms left"))
    return failures


# ---------------------------------------------------------------- suites

BANDS = ["empty", "bag79", "bag56", "bag40", "bag24", "bag14", "bag9", "bag7", "bag5", "bag3", "bag2", "bag1", "bag0", "bag0b"]
ODD = ["noplace", "onlyexchange", "onlypass", "passout", "blanks", "over", "pinned", "phony"]


def ids(text: str) -> list[Case]:
    """Cases written as ids; {a,b} stands for each of its words in turn."""
    out = []
    for word in text.split():
        todo = [word]
        while any("{" in w for w in todo):
            todo = [w[:m.start()] + x + w[m.end():] for w in todo for m in [re.search(r"\{([^{}]*)\}", w)] for x in m[1].split(",")]
        out += [Case.parse(w) for w in todo]
    return out


# A minute at most on a small machine without a GPU: test_clock.py.
FAST = """
siu/move-{1,20}/{bag40,bag9,bag5,bag1,bag0,onlypass,blanks,over}/t2
siu/clock-40/{bag40,bag24,bag3,bag1,bag0,noplace}/t2 siu/clock-3000+100/{bag40,bag3}/t2
siu/halt-250/{bag40,bag5}/t2 siu/inf-{0,90}/{bag24,bag2,bag0}/t2 siu/iter-20/{bag40,bag5}/t2
siu/busy-100/bag14/t2 siu/sim-50/{bag40,bag0}/t2 siu/quit-100/bag40/t2
{json,bot,repl}/move-20/{bag40,bag1,over,onlypass}/t2 {json,bot,repl}/clock-40/bag3/t2 json/inf-60/bag24/t2
{siu,json,bot,repl}/move-200/bag5/t2/cold
siu/soak-60/all/t2
"""

# Every condition once, the likeliest faults first.
QUICK = """
siu/move-{5,20}/{bag40,bag24,bag9,bag5,bag3,bag1,bag0,blanks}/t4
siu/clock-{60,8000,60000}/{bag40,bag24,bag9,bag5,bag1}/t12/gpu
arena/game-5000/crab-deep-hybrid+crab-deep-v2/t12/gpu
siu/halt-{250,1500}/{bag40,bag9,bag5,bag1,bag0b}/t12
{siu,json,bot,repl}/move-200/bag5/t12/cold siu/move-500/bag40/t12/cold
siu/clock-25/{EVERY}/t12
siu/move-1/{bag40,bag5,bag1,bag0b,blanks,empty}/t{1,24}
siu/move-100/{ODD}/t4 {json,repl}/move-20/{ODD}/t4 bot/move-20/{onlypass,passout,over,pinned}/t4
siu/move-{20,300}/{bag40,bag5,bag1}/t12/load siu/inf-150/bag3/t12/load
siu/game-{500,1000+50}/all/t12 arena/game-500/crab-deep-v2+crab-deep-v2/t12
siu/inf-{0,40,700}/{bag56,bag24,bag9,bag5,bag2,bag1,bag0}/t12 {json,repl}/inf-60/{bag40,bag3,bag0}/t12
siu/busy-150/{bag14,bag3}/t12 {json,repl}/busy-150/bag14/t12 {siu,json,repl}/quit-150/bag40/t12
siu/iter-{1,200}/{bag40,bag9,bag5,bag2,bag1}/t12 {json,repl}/iter-64/bag24/t12
siu/sim-{20,500}/{bag40,bag9,bag5,bag1,bag0b,blanks}/t12
siu/clock-300000/{bag40,bag5}/t12/gpu siu/clock-{1000,60000,300000}/bag3/t12
{json,repl,bot}/clock-{200+50,2000}/{bag40,bag3,bag0}/t12
siu/move-{20,500,2000}/{bag40,bag9}/t12/nogpu siu/{sim-500,inf-700,halt-800}/{bag40,bag9}/t12/gpu
siu/same-64/{bag40,bag9,bag3,bag0}/t1
siu/move-{2000,30000}/bag2/t12 siu/move-2000/{bag40,bag9}/t{1,12}
siu/soak-400/all/t12 bot/soak-100/all/t12 json/soak-100/all/t12
siu/game-5000+200/all/t12 siu/game-{500,12000}/all/t12/gpu
arena/game-12000/crab-deep-hybrid+crab-deep-v2/t12/gpu
"""


# Everything against everything, for a night when the machine is free.
FULL_SUITE = """
{siu,json,bot,repl}/move-{1,5,20,100,500,2000}/{BANDS,ODD}/t12 {siu,json,repl}/sim-{5,100,500}/{BANDS,ODD}/t12
siu/clock-{0,25,250,60+40}/{EVERY}/t12 bot/clock-60/{EVERY}/t12
siu/clock-{1000,5000,60000}/{BANDS}/t12 {json,bot,repl}/clock-100+50/{BANDS}/t12
{siu,json,repl}/inf-{0,7,60,333,1500,4000}/{BANDS}/t12 {siu,json}/halt-{2,250,1500}/{BANDS}/t12
{siu,json,repl}/busy-{0,150,600}/{bag14,bag3}/t12 {siu,json,repl}/iter-{1,10,1000}/{EARLY}/t12 {siu,json,repl}/quit-150/{bag40,bag3}/t12
siu/same-256/{BANDS}/t1 siu/{move-1,move-20,move-100,move-500,inf-90}/{BANDS,blanks}/t{1,2,4,24}
{siu,json,bot,repl}/move-{1,200,1000}/{bag40,bag5,bag1,bag0}/t12/cold
siu/{move-5,move-100,move-500,inf-90,clock-60}/{BANDS}/t12/load siu/game-{500,5000}/all/t12/load
siu/{move-1,move-20,move-100,move-500,move-2000,clock-60,clock-8000,sim-500,inf-700}/{BANDS,ODD}/t12/{nogpu,gpu}
siu/move-30000/{bag40,bag9,bag3,bag1,bag0b}/t12
{siu,json,bot,repl}/soak-800/all/t12 siu/soak-2000/all/t4
siu/game-{500,500+50,1000,5000,5000+200,12000,60000,60000+1000}/all/t12 siu/game-{500,5000}/all/t1
{json,bot,repl}/game-{1000,5000+100}/all/t12 siu/game-{500,5000,12000,60000,300000}/all/t12/gpu
arena/game-{500,1000,5000,12000,60000}/crab-deep-v2+crab-deep-v2/t12
arena/game-{500,1000,5000,12000,60000,300000}/crab-deep-hybrid+crab-deep-v2/t12/gpu
"""


def suite(name: str, names: list[str], gpu: bool, arena: bool) -> list[Case]:
    text = {"fast": FAST, "quick": QUICK, "full": FULL_SUITE}[name]
    for word, those in {"BANDS": BANDS, "ODD": ODD, "EVERY": names, "EARLY": [b for b in BANDS if not b.startswith("bag0")]}.items():
        text = re.sub(rf"\b{word}\b", ",".join(those), text)
    return [c for c in dict.fromkeys(ids(text)) if (gpu or c.cond != "gpu") and (arena or c.iface != "arena")]


# ---------------------------------------------------------------- the run

def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=["fast", "quick", "full"], default="quick")
    ap.add_argument("--case", action="append", default=[], help="run this case only (repeatable)")
    ap.add_argument("--only", default="", help="cases whose id matches this pattern")
    ap.add_argument("--list", action="store_true", help="print the cases")
    ap.add_argument("--estimate", action="store_true", help="print how long the suite takes")
    ap.add_argument("--gpu", action="store_true", help="also the hybrid on the GPU")
    ap.add_argument("--arena", action="store_true", help="also whole games through crab-arena run")
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--out", help="folder for every answer (answers.jsonl), the report and arena records")
    ap.add_argument("--oracle", help="the crab that lists and prices moves (default: the one tested)")
    ap.add_argument("--tolerance", type=float, default=15, help="ms past a limit (default 15)")
    ap.add_argument("--stop-tolerance", type=float, default=50, help="ms from stop to its answer (default 50)")
    ap.add_argument("--cold", type=float, default=2500, help="ms a new process may take to read its word lists")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--busy-machine", action="store_true", help="other work runs: an answer late only once is a note")
    ap.add_argument("--load", type=int, default=0, help="busy processes for the load cases (default: one per processor)")
    ap.add_argument("--patience", type=float, default=30, help="seconds before a missing answer counts as none")
    ap.add_argument("--iter-ms", type=int, default=8000, help="time limit beside an iteration limit")
    ap.add_argument("--judge-below", type=int, default=100, help="price answers to limits up to this many ms")
    ap.add_argument("--judge-worlds", type=int, default=500)
    ap.add_argument("--judge-ms", type=int, default=1500)
    ap.add_argument("--judge-threads", type=int, default=4)
    ap.add_argument("--same-threads", type=int, nargs="+", default=[1, 2, 4, 12, 24])
    ap.add_argument("--quiet", action="store_true", help="only the summary")
    return ap


def run(args, cases: list[Case]) -> list[Failure]:
    say = (lambda *a: None) if args.quiet else (lambda *a: print(*a, flush=True))
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    r, failures, began, written = Runner(args), [], now(), 0
    try:
        for i, case in enumerate(cases):
            got = r.run(case)
            failures += got
            for f in got:
                say(f"[{i + 1}/{len(cases)} {now() - began:.0f} s] {'note' if f.note else 'FAIL'} {f.kind} {case.id}: {f.detail}")
            if out:
                with open(out / "answers.jsonl", "a", encoding="utf-8") as log:
                    log.writelines(json.dumps(row) + "\n" for row in r.rows[written:])
                written = len(r.rows)
        # A small loss on every short turn hides in single answers.
        for action, gaps in r.gaps.items():
            if len(gaps) >= 12:
                mean = sum(gaps) / len(gaps)
                se = (sum((g - mean) ** 2 for g in gaps) / (len(gaps) - 1) / len(gaps)) ** 0.5
                if mean > max(0.3, 2.5 * se):
                    failures.append(Failure("below-static", Case("siu", action, "all", 4), f"over {len(gaps)} answers the static move is {mean:.2f} win% better (se {se:.2f})"))
    finally:
        r.close()
    if out:
        report = [{"kind": f.kind, "case": f.case.id, "detail": f.detail, "note": f.note} for f in failures]
        (out / "failures.json").write_text(json.dumps(report, indent=1))
    return failures


def summary(failures: list[Failure], cases: int, seconds: float) -> str:
    bad = [f for f in failures if not f.note]
    lines = [f"{cases} cases in {seconds:.0f} s: {len(bad)} failures, {len(failures) - len(bad)} notes"]
    kinds = collections.defaultdict(list)
    for f in bad:
        kinds[f.kind].append(f)
    for kind, fs in sorted(kinds.items(), key=lambda x: -len(x[1])):
        lines.append(f"\n{kind}: {len(fs)}")
        for f in fs[:6]:
            lines.append(f"  {f.detail}")
            lines.append(f"    python tools/conformance/clock_torture.py --case {f.case.id}")
        if len(fs) > 6:
            lines.append(f"  and {len(fs) - 6} more: " + " ".join(sorted({f.case.id for f in fs[6:]})[:8]))
    return "\n".join(lines)


def main() -> int:
    args = parser().parse_args()
    names = [n for n in positions() if re.fullmatch(r"bag\d+", n)]
    cases = [Case.parse(c) for c in args.case] or [c for c in suite(args.suite, names, args.gpu, args.arena) if re.search(args.only, c.id)]
    if args.list:
        print("\n".join(c.id for c in cases))
        return 0
    if args.estimate:
        t = collections.Counter()
        for c in cases:
            t[(c.cond or "plain", c.kind)] += c.seconds
        for (cond, kind), s in sorted(t.items()):
            print(f"{cond:6} {kind:6} {s / 60:6.1f} min")
        print(f"{len(cases)} cases, about {sum(t.values()) / 60:.0f} minutes")
        return 0
    began = now()
    failures = run(args, cases)
    print(summary(failures, len(cases), now() - began))
    return 1 if any(not f.note for f in failures) else 0


if __name__ == "__main__":
    sys.exit(main())
