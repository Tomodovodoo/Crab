"""Start a release zip the way a stranger does (standard library only, Python 3.8 or later).

    python tools/release/first_run.py ZIP                      on this system
    python tools/release/first_run.py ZIP --docker ubuntu:24.04   in a plain container without a network
    python tools/release/first_run.py ZIP [--docker IMAGE] --real     the one real download, no server of ours

The release workflow runs it on every zip. It tells what a new user would meet and
decides nothing: the draft release is made whatever it says.

It unpacks ZIP into a new folder with a space, an accent and a Chinese character
in its name, and starts crab with an empty home, no CRAB_* variable and a PATH
that holds the system's own programs only. Each check prints one line, "pass" or
"FAIL" with the reason, and the exit code is 1 if one failed. --log DIR keeps
what crab wrote. --only NAME (several with commas) runs those checks alone.

Word lists come from a small server in this script, so a run does not depend on
the real site. It answers as that site does: the SHA-256 in x-amz-meta-sha256, and
status 200 with a web page for a name it does not have. The files it serves as
NWL23 are the free ones in data/lexica, because no test of ours carries a real NWL23.

--docker makes an image with a normal user, python3 for this script and one
downloader: wget, as on an Ubuntu desktop, or what --with names. That run has no
network at all. Elsewhere "no network" means that both download addresses point
at a closed port. The check "bare" starts crab without any downloader.
"""

import argparse
import contextlib
import hashlib
import http.server
import json
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

WINDOWS = os.name == "nt"
CGP = "15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/6R3NO3/10DE3/15/15/15 AEEIJNR/ 37/111 0"
QUICK = ["analyze", "--movetime", "200", "--cgp", CGP]
OPENING = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0"
PAGE = b"<!doctype html><html><head><title>Woogles</title></head><body>Sign in to this network</body></html>\n"
SITE = "https://woogles.io/wasm/2026/"
LISTS = Path(__file__).resolve().parents[2] / "data" / "lexica" if len(Path(__file__).resolve().parents) > 2 else Path("/t/lexica")
WAIT = 90  # seconds for a step that may fetch and load


class Fault(Exception):
    pass


class Skip(Exception):
    """This check does not apply to this system."""


def need(ok, why):
    if not ok:
        raise Fault(why)


def brief(text, n=300):
    text = " / ".join(line.strip() for line in text.strip().splitlines() if line.strip())
    return text if len(text) <= n else text[:n] + " ..."


# The server.

class Site(http.server.ThreadingHTTPServer):
    """mode "good" serves the files, "page" answers all with a web page, "half" stops halfway."""
    daemon_threads = True

    def __init__(self, files, mode="good", delay=0.0):
        super().__init__(("127.0.0.1", 0), Answer)
        self.files, self.mode, self.delay = files, mode, delay
        self.seen, self.lock = [], threading.Lock()
        self.url = "http://127.0.0.1:%d" % self.server_address[1]
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def handle_error(self, request, client_address):
        pass  # a client that hangs up is part of the test


class Answer(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        s = self.server
        name = self.path.split("?")[0].rsplit("/", 1)[-1]
        with s.lock:
            s.seen.append((self.command, name, self.headers.get("User-Agent", "")))
        body = s.files.get(name)
        self.send_response(200)
        if s.mode == "page" or body is None:
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(PAGE)))
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(PAGE)
            return
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("x-amz-meta-sha256", hashlib.sha256(body).hexdigest())
        self.end_headers()
        if self.command != "GET":
            return
        size = len(body) // 2 if s.mode == "half" else len(body)
        step = max(1, len(body) // 20)
        for i in range(0, size, step):
            self.wfile.write(body[i:min(i + step, size)])
            time.sleep(s.delay / 20)
        self.close_connection = True


# A terminal: a pseudo-terminal on Linux and macOS, a pseudo-console on Windows.

ESCAPES = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[@-_=>]|\r")


class Terminal:
    def __init__(self, args, env, cwd):
        self.raw, self.lock, self.mark = b"", threading.Lock(), 0
        (self._windows if WINDOWS else self._unix)(args, env, cwd)
        threading.Thread(target=self._read, daemon=True).start()

    def _unix(self, args, env, cwd):
        import fcntl
        import pty
        import struct
        import termios
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 200, 0, 0))
        self.proc = subprocess.Popen(args, stdin=slave, stdout=slave, stderr=slave, env=dict(env, TERM="xterm"),
                                     cwd=cwd, start_new_session=True)
        os.close(slave)
        self.rfd = self.wfd = master

    def _windows(self, args, env, cwd):
        import ctypes as c
        import msvcrt
        from ctypes import wintypes as w

        class Startup(c.Structure):
            _fields_ = [("cb", w.DWORD), ("r", w.LPWSTR), ("desktop", w.LPWSTR), ("title", w.LPWSTR)] + [
                (n, w.DWORD) for n in ("x", "y", "xs", "ys", "xc", "yc", "fill", "flags")] + [
                ("show", w.WORD), ("cb2", w.WORD), ("r2", c.c_void_p),
                ("i", w.HANDLE), ("o", w.HANDLE), ("e", w.HANDLE), ("attributes", c.c_void_p)]

        class Info(c.Structure):
            _fields_ = [("process", w.HANDLE), ("thread", w.HANDLE), ("pid", w.DWORD), ("tid", w.DWORD)]

        class Size(c.Structure):
            _fields_ = [("x", c.c_short), ("y", c.c_short)]

        k = c.WinDLL("kernel32", use_last_error=True)
        k.CreatePseudoConsole.argtypes = [Size, w.HANDLE, w.HANDLE, w.DWORD, c.POINTER(c.c_void_p)]
        k.UpdateProcThreadAttribute.argtypes = [c.c_void_p, w.DWORD, c.c_size_t, c.c_void_p, c.c_size_t,
                                                c.c_void_p, c.c_void_p]
        k.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
        k.GetExitCodeProcess.argtypes = [w.HANDLE, c.POINTER(w.DWORD)]
        k.TerminateProcess.argtypes = [w.HANDLE, w.UINT]
        k.ClosePseudoConsole.argtypes = [c.c_void_p]
        k.CloseHandle.argtypes = [w.HANDLE]
        pipes = [w.HANDLE() for _ in range(4)]
        need(k.CreatePipe(c.byref(pipes[0]), c.byref(pipes[1]), None, 0)
             and k.CreatePipe(c.byref(pipes[2]), c.byref(pipes[3]), None, 0), "no pipe for the test's console")
        self.pc = c.c_void_p()
        need(k.CreatePseudoConsole(Size(200, 50), pipes[0], pipes[3], 0, c.byref(self.pc)) == 0,
             "this Windows has no pseudo-console (it needs version 1809 or later)")
        size = c.c_size_t()
        k.InitializeProcThreadAttributeList(None, 1, 0, c.byref(size))
        self.attributes = c.create_string_buffer(size.value)
        need(k.InitializeProcThreadAttributeList(self.attributes, 1, 0, c.byref(size))
             and k.UpdateProcThreadAttribute(self.attributes, 0, 0x20016, self.pc, c.sizeof(c.c_void_p), None, None),
             "no attribute list for the test's console")
        si, pi = Startup(), Info()
        si.cb, si.attributes = c.sizeof(si), c.addressof(self.attributes)
        si.flags = 0x100  # empty standard handles, or crab would get this script's own
        block = c.create_unicode_buffer("".join(f"{a}={b}\0" for a, b in sorted(env.items())) + "\0")
        line = c.create_unicode_buffer(subprocess.list2cmdline([str(a) for a in args]))
        need(k.CreateProcessW(None, line, None, None, False, 0x80000 | 0x400, block, str(cwd), c.byref(si), c.byref(pi)),
             f"crab does not start (Windows error {c.get_last_error()})")
        k.CloseHandle(pipes[0])
        k.CloseHandle(pipes[3])
        k.CloseHandle(pi.thread)
        self.k, self.process, self.dword = k, pi.process, w.DWORD
        self.wfd = msvcrt.open_osfhandle(pipes[1].value, 0)
        self.rfd = msvcrt.open_osfhandle(pipes[2].value, os.O_RDONLY)

    def _read(self):
        while True:
            try:
                part = os.read(self.rfd, 65536)
            except OSError:
                return
            if not part:
                return
            with self.lock:
                self.raw += part

    def text(self):
        with self.lock:
            return ESCAPES.sub("", self.raw.decode("utf-8", "replace"))

    def code(self):
        """The exit code, or None while crab runs."""
        if not WINDOWS:
            return self.proc.poll()
        if self.k.WaitForSingleObject(self.process, 0) != 0:
            return None
        import ctypes
        code = self.dword()
        self.k.GetExitCodeProcess(self.process, ctypes.byref(code))
        return code.value

    def send(self, line):
        self.mark = len(self.text())
        os.write(self.wfd, (line + ("\r" if WINDOWS else "\n")).encode())

    def wait(self, pattern, what, seconds=WAIT):
        """The new text up to a match of `pattern`."""
        end = time.time() + seconds
        while True:
            over = self.code() is not None or time.time() > end
            new = self.text()[self.mark:]
            if re.search(pattern, new, re.I | re.S):
                return new
            if over:
                state = "crab stopped" if self.code() is not None else f"{seconds} s passed"
                raise Fault(f"{what}: {state}. Last on screen: {brief(new[-300:])}")
            time.sleep(0.05)

    def quit(self):
        self.send("quit")
        end = time.time() + 15
        while self.code() is None and time.time() < end:
            time.sleep(0.05)
        need(self.code() is not None, "`quit` does not end the console within 15 s")
        need(self.code() == 0, f"the console ends with exit code {self.code()}")

    def close(self):
        if self.code() is None:
            self.k.TerminateProcess(self.process, 1) if WINDOWS else self.proc.kill()
        if WINDOWS:
            self.k.ClosePseudoConsole(self.pc)


# One start of crab.

class Result:
    def __init__(self, code, out, err, seconds):
        self.code, self.out, self.err, self.seconds = code, out, err, seconds


class Stranger:
    """A program folder and a new, empty home."""

    def __init__(self, a, app, root, log):
        self.a, self.app, self.root, self.log, self.homes = a, app, root, log, 0
        self.exe = app / ("crab.exe" if WINDOWS else "crab")
        self.free = {}
        for ext in ("kwg", "klv2"):
            p = LISTS / f"ENABLE.{ext}"
            if p.is_file():
                self.free[f"NWL23.{ext}"] = p.read_bytes()
        self.sites = []
        self.new_home()

    def new_home(self):
        self.homes += 1
        self.path = "/usr/bin:/bin:/usr/sbin:/sbin"
        self.home = self.root / f"home {self.homes}"
        for d in ("AppData/Local", "AppData/Roaming", "tmp") if WINDOWS else ("tmp",):
            (self.home / d).mkdir(parents=True)

    def site(self, mode="good", delay=0.0):
        if self.a.real:
            return None
        need(len(self.free) == 2, f"{LISTS} has no ENABLE.kwg and ENABLE.klv2")
        s = Site(self.free, mode, delay)
        self.sites.append(s)
        return s

    def env(self, site="none"):
        """`site`: a Site, "none" for no network, None for this computer's own."""
        h = self.home
        if WINDOWS:
            s = os.environ["SystemRoot"]
            env = {"SystemRoot": s, "windir": s, "SystemDrive": s[:2], "ComSpec": s + r"\System32\cmd.exe",
                   "PATHEXT": ".COM;.EXE;.BAT;.CMD",
                   "PATH": ";".join([s + r"\System32", s, s + r"\System32\WindowsPowerShell\v1.0"]),
                   "USERPROFILE": str(h), "LOCALAPPDATA": str(h / "AppData" / "Local"),
                   "APPDATA": str(h / "AppData" / "Roaming"), "TEMP": str(h / "tmp"), "TMP": str(h / "tmp"),
                   "NUMBER_OF_PROCESSORS": str(os.cpu_count() or 1)}
        else:
            env = {"HOME": str(h), "PATH": self.path, "TMPDIR": str(h / "tmp")}
        if site == "none":
            if not self.a.isolated and not self.a.real:
                with socket.socket() as probe:  # a port that nothing listens on
                    probe.bind(("127.0.0.1", 0))
                    closed = "http://127.0.0.1:%d" % probe.getsockname()[1]
                env.update(CRAB_LEXICON_URL=closed, CRAB_WEIGHTS_URL=closed)
        elif site is not None:
            env.update(CRAB_LEXICON_URL=site.url, CRAB_WEIGHTS_URL=site.url)
        return env

    def command(self, args):
        return self.a.runner.split() + [str(self.exe)] + list(args)

    def popen(self, args, site, **kw):
        return subprocess.Popen(self.command(args), env=self.env(site), cwd=str(self.home), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)

    def note(self, args, r):
        if self.log:
            with open(self.log, "a", encoding="utf-8") as f:
                f.write(f"\n$ crab {' '.join(args)}\n[exit {r.code}, {r.seconds:.1f} s]\n{r.out}\n[stderr]\n{r.err}\n")

    def run(self, args, site="none", text="", seconds=WAIT):
        t = time.time()
        p = self.popen(args, site)
        try:
            out, err = p.communicate(text.encode(), timeout=seconds)
        except subprocess.TimeoutExpired:
            p.kill()
            out, err = p.communicate()
            self.note(args, Result("killed", out.decode("utf-8", "replace"), err.decode("utf-8", "replace"), seconds))
            raise Fault(f"`crab {args[0] if args else ''}` still ran after {seconds} s") from None
        r = Result(p.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"), time.time() - t)
        self.note(args, r)
        for sign in ("panicked at", "RUST_BACKTRACE"):
            need(sign not in r.err, f"`crab {args[0] if args else ''}` crashed: {brief(r.err)}")
        return r

    def good(self, args, site, text="", want=None):
        """Run, and fail unless it ends with 0, an answer on stdout and `want` in it."""
        name = "`crab " + " ".join(args)[:40] + "`"
        r = self.run(args, site, text)
        need(r.code == 0, f"{name} ends with exit code {r.code}: {brief(r.err or r.out)}")
        need(r.out.strip(), f"{name} writes no answer on stdout")
        need(want is None or re.search(want, r.out, re.I), f"{name}: no {want!r} in the answer: {brief(r.out)}")
        return r

    @contextlib.contextmanager
    def terminal(self, args, site="none"):
        t = Terminal(self.command(args), self.env(site), str(self.home))
        try:
            yield t
        finally:
            t.close()
            if self.log:
                with open(self.log, "a", encoding="utf-8") as f:
                    f.write(f"\n$ crab {' '.join(args)}   (on a terminal)\n{t.text()}\n")

    def files(self):
        return {p.name: p for p in self.home.rglob("*") if p.is_file()}

    def fetched(self):
        """NWL23 is in the home folder, whole, and nothing half-finished lies beside it."""
        have = self.files()
        for name in ("NWL23.kwg", "NWL23.klv2"):
            need(name in have, f"{name} is not in the home folder after the fetch (there: {sorted(have) or 'nothing'})")
            if not self.a.real:
                need(have[name].read_bytes() == self.free[name], f"{name} on disk is not the file that was sent")
        left = [n for n in have if n.endswith((".part", ".tmp"))]
        need(not left, f"unfinished files stay behind: {left}")


# The checks. The first six are the points that make a release complete.

CHECKS = []


def check(name, title, real=False):
    def add(f):
        CHECKS.append((name, title, f, real))
        return f
    return add


# On a terminal the console asks for the next line with this at the end.
MOVE = r"\b(1[0-5]|[1-9])[A-O]\b|\b[A-O](1[0-5]|[1-9])\b|exch|ex\.|pass"


def play_a_game(t):
    """A game from its start: a hint, a move, Crab's reply, save and load."""
    t.send("new first time 1s seed 1")
    t.wait(r"to move|your (turn|move)|bag", "`new` starts no game")
    t.send("hint 1s")
    t.wait(r"commit 1", "`hint` shows no move")
    t.send("commit 1")
    t.wait(r"Crab (plays|exchanges|passes)", "Crab does not answer a move")
    t.send("save game.gcg")
    t.wait(r"Saved in", "`save` writes no game")
    t.send("load game.gcg")
    t.wait(r"loaded \d+ turns", "`load` does not open the game just saved")


@check("console", "crab in a terminal greets, fetches the word list, plays a game, saves and loads it", real=True)
def console(s):
    with s.terminal([], s.site(delay=1)) as t:
        t.wait(r"crab \d+\.\d+\.\d+", "no greeting")
        t.wait(r"NWL23.*crab>", "nothing on screen names the word list")
        s.fetched()
        t.send("check quiz zzzqx")
        new = t.wait(r"zzzqx.*zzzqx.*crab>", "`check quiz zzzqx` gives no verdict")
        need(re.search(r"\b(no|not|invalid|phony)\b", new, re.I), f"`check` does not call ZZZQX wrong: {brief(new)}")
        play_a_game(t)
        t.send("cgp " + CGP)
        t.send("play 1000")
        t.wait(MOVE, "`play 1000` shows no move")
        t.quit()


@check("commands", "each command works the first time, on a computer without word lists", real=True)
def commands(s):
    first = [(["analyze", "--movetime", "1000", "--cgp", CGP], r"\d"),
             (["check", "quiz"], r"quiz"),
             (["anagram", "quiz"], r"quiz"),
             (["fetch", "NWL23"], None),
             (["selfplay", "--movetime", "100ms", "--seed", "1", "--out", "g.gcg"], None)]
    for args, want in first[:1] if s.a.real else first:
        s.new_home()
        s.good(args, s.site(), want=want)
        s.fetched()
    if not s.a.real:  # the game that selfplay just wrote
        s.good(["review", "g.gcg", "--movetime", "100ms"], s.site())
    for args in (["lexica"], ["--help"], ["--version"]):
        s.good(args, s.site())
    r = s.run(["chekc"])
    need(r.code == 2 and "SEED" not in r.err, f"a typing error (`crab chekc`) gives exit code {r.code}: {brief(r.err)}")


SIU = re.compile(r"(id|option|capability|results|info|bestmove|scores|gen|sim|pv|siuok|readyok|\s*$)\b|$")


class Talk:
    """A protocol session: send a line, wait for its answer."""

    def __init__(self, s, mode, site):
        self.name, self.p, self.lines, self.times = mode, s.popen([mode], site), [], []
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self.p.stderr.read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            self.times.append(time.time())
            self.lines.append(line.decode("utf-8", "replace").rstrip())

    def say(self, text, answer):
        """Seconds until a line that matches `answer`, and that line."""
        seen, start = len(self.lines), time.time()
        self.p.stdin.write((text + "\n").encode())
        self.p.stdin.flush()
        while time.time() < start + WAIT:
            for i in range(seen, len(self.lines)):
                if re.match(answer, self.lines[i]):
                    return self.times[i] - start, self.lines[i]
            time.sleep(0.02)
        raise Fault(f"{self.name}: no {answer} within {WAIT} s after {text[:60]!r}: {brief(' / '.join(self.lines[seen:]))}")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.p.kill()


def on_time(what, took, move):
    need(took < 4, f"{what}: a turn of 1 s took {took:.1f} s after the engine said that it was ready")
    need(re.search(MOVE, move, re.I) and "static-fallback" not in move, f"{what}: no searched move in {move[:300]!r}")


@check("protocols", "SIU, NDJSON and the bot fetch before the clock runs, and keep stdout clean")
def protocols(s):
    with Talk(s, "siu", s.site(delay=3)) as t:
        t.say("siu", "siuok")
        t.say("isready", "readyok")
        s.fetched()
        t.say("position cgp " + OPENING + "\nisready", "readyok")
        on_time("SIU", *t.say("go auto movetime 1000", "bestmove"))
        odd = [x for x in t.lines if not SIU.match(x)]
        need(not odd, f"SIU: lines on stdout that are no SIU: {odd[:2]}")

    s.new_home()
    with Talk(s, "json", s.site(delay=3)) as t:
        ready = r'.*"type":"readyok"'
        t.say('{"cmd":"isready"}', ready)
        s.fetched()
        t.say(json.dumps({"cmd": "position", "cgp": OPENING}) + '\n{"cmd":"isready"}', ready)
        on_time("NDJSON", *t.say('{"cmd":"play","movetime":1000}', r'.*"type":"turn"'))
        for line in t.lines:
            try:
                need(json.loads(line)["type"] != "error", f"NDJSON: {line[:300]}")
            except (ValueError, KeyError, TypeError):
                raise Fault(f"NDJSON: a line on stdout that is no message: {line[:200]!r}") from None

    s.new_home()
    with Talk(s, "bot", s.site(delay=3)) as t:
        # No handshake: its first turn waits for the fetch, the clock of the second runs alone.
        t.say(f"static 1000 86 {OPENING}", "ARENA_END")
        s.fetched()
        took, _ = t.say(f"static 1000 86 {OPENING}", "ARENA_END")
        need(t.lines[0].startswith("1:"), f"bot: the answer starts with something else: {t.lines[0][:200]!r}")
        need(took < 4, f"bot: a turn of 1 s took {took:.1f} s")


WAYS = (("crab import", r"crab import"),)


def named_ways(what, text):
    missing = [name for name, p in WAYS if not re.search(p, text)]
    need(not missing, f"{what} without a network does not name {', '.join(missing)}: {brief(text)}")


@check("offline", "without a network the console and the commands say what to do")
def offline(s):
    with s.terminal([]) as t:
        t.wait(r"needs the internet once", "the console does not say that it needs the internet")
        t.send("")
        t.wait(r"needs the internet once", "Enter does not try again")
        t.quit()
    r = s.run(["analyze", "--movetime", "1000", "--cgp", CGP])
    need(r.code == 3 and not r.out.strip(), f"analyze gives exit code {r.code}, not 3, or an answer: {brief(r.out or r.err)}")
    named_ways("analyze", r.err)
    r = s.run(["bot"], text=f"static 1000 86 {OPENING}\n")
    need(r.code == 3 and not r.out.strip(), f"bot gives exit code {r.code}, not 3, or an answer: {brief(r.out or r.err)}")
    r = s.run(["siu"], text="siu\nisready\nquit\n")
    need("info string error" in r.out, f"SIU: isready without a word list reports no error: {brief(r.out[-300:])}")
    r = s.run(["json"], text=json.dumps({"cmd": "position", "cgp": CGP}) + "\n")
    need("data-not-found" in r.out, f"NDJSON: position without a word list is no data-not-found: {brief(r.out)}")


@check("import", "your own word list works: crab import words.txt")
def own_list(s):
    words = "ab ad ae ai an ar as at en er es et in is it na ne re sir sit stir tin tire tires train trains retains".split()
    (s.home / "words é.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
    s.good(["import", "words é.txt", "--name", "CLUB"], "none")
    r = s.good(["check", "retains", "--lexicon", "CLUB"], "none", want="retains")
    need(not re.search(r"\b(not|invalid|phony)\b", r.out, re.I), f"RETAINS is in the list but: {brief(r.out)}")
    s.good(["analyze", "--movetime", "1000", "--lexicon", "CLUB", "--cgp", OPENING], "none", want="retains")


INSTALL = re.compile(r"\binstall(?:ing|ed|s)?\b[^.]{0,80}\b(?:Macondo|MAGPIE)\b", re.I | re.S)


@check("texts", "nothing tells anyone to install Macondo or MAGPIE")
def texts(s):
    for args in (["--help"], ["analyze", "--movetime", "10", "--cgp", CGP], ["doctor"], ["lexica"]):
        r = s.run(args)
        m = INSTALL.search(r.out + "\n" + r.err)
        need(not m, f"`crab {args[0]}` says {brief(m.group(0)) if m else ''!r}")
    # A page may say it only in a section headed so, about using Crab inside Macondo or beside it.
    for name in ("README.md", "docs/cli.md", "docs/api/README.md", "docs/api/siu.md", "docs/api/ndjson.md"):
        page = s.app / name
        need(page.is_file(), f"the zip has no {name}")
        for part in re.split(r"(?m)^(?=#+ )", page.read_text(encoding="utf-8")):
            m = INSTALL.search(part)
            need(not m or re.match(r"#+ .*(Macondo|MAGPIE)", part), f"{name} says {brief(m.group(0)) if m else ''!r}")


# The hard cases.

@check("webpage", "a network that answers every address with a web page")
def webpage(s):
    r = s.run(["analyze", "--movetime", "1000", "--cgp", CGP], s.site("page"))
    need(r.code == 3 and not r.out.strip(), f"analyze gives exit code {r.code}, not 3, or an answer: {brief(r.out or r.err)}")
    named_ways("analyze", r.err)
    need("<html" not in r.err.lower(), "the web page is printed")
    left = [n for n in s.files() if n.startswith("NWL23") or n.startswith(".NWL23")]
    need(not left, f"the web page is kept as {left}")
    with s.terminal([], s.site("page")) as t:
        t.wait(r"Enter to try again", "the console does not say how to try again")
        t.quit()


@check("half", "a download that stops halfway, then a good one")
def half(s):
    r = s.run(QUICK, s.site("half"))
    need(r.code == 3, f"half a file gives exit code {r.code}, not 3: {brief(r.err)}")
    left = [n for n in s.files() if "NWL23" in n]
    need(not left, f"half a file is kept as {left}")
    s.good(QUICK, s.site())
    s.fetched()


@check("bare", "a system with no downloader at all")
def bare(s):
    if WINDOWS:
        raise Skip("curl.exe and PowerShell are part of Windows")
    s.path = str(s.home)  # holds no program
    r = s.run(["analyze", "--movetime", "1000", "--cgp", CGP], s.site())
    if r.code != 0:
        need(r.code == 3 and re.search(r"install curl", r.err, re.I), f"no word on what to install: {brief(r.err)}")
        named_ways("analyze", r.err)
    with s.terminal([], s.site()) as t:
        t.wait(r"NWL23.*ready|Enter to try again", "the console has no word list and does not say what to do")
        t.quit()


@check("twice", "two first starts at once")
def twice(s):
    site = s.site(delay=2)
    both = [s.popen(QUICK, site) for _ in range(2)]
    for i, p in enumerate(both, 1):
        try:
            out, err = p.communicate(timeout=WAIT)
        except subprocess.TimeoutExpired:
            for q in both:
                q.kill()
            raise Fault(f"start {i} of 2 still ran after {WAIT} s") from None
        need(p.returncode == 0 and out.strip(),
             f"start {i} of 2 ends with exit code {p.returncode}: {brief(err.decode('utf-8', 'replace'))}")
    s.fetched()


@check("guest", "each file is fetched once, by name of the program")
def guest(s):
    site = s.site()
    for _ in range(2):
        s.good(QUICK, site)
    gets = [n for m, n, _ in site.seen if m == "GET" and n.startswith("NWL23")]
    need(sorted(gets) == ["NWL23.klv2", "NWL23.kwg"], f"two starts asked for {gets}")
    agents = {a for _, n, a in site.seen if n.startswith("NWL23")}
    need(all(re.match(r"crab/\d", a) for a in agents), f"User-Agent is {agents}")


@check("readonly", "a program folder that cannot be written")
def readonly(s):
    folders = [s.app] + [p for p in s.app.rglob("*") if p.is_dir()]
    if WINDOWS:
        me = f"{os.environ['USERDOMAIN']}\\{os.environ['USERNAME']}"
        subprocess.run(["icacls", str(s.app), "/deny", f"{me}:(OI)(CI)(WD,AD,WEA,WA)"], check=True, capture_output=True)
    else:
        for d in folders:
            d.chmod(0o555)
    try:
        try:
            (s.app / "probe").write_text("x")
            raise Fault("the test could not make the folder read-only (is this the administrator?)")
        except OSError:
            pass
        s.good(QUICK, s.site())
    finally:
        if WINDOWS:
            subprocess.run(["icacls", str(s.app), "/remove:d", me], check=True, capture_output=True)
        else:
            for d in folders:
                d.chmod(0o755)


@check("pipe", "a reader that is slow, or leaves early, or never reads stderr")
def pipe(s):
    args = ["analyze", "--movetime", "2000", "--multipv", "50", "--json", "--cgp", CGP]
    whole = s.good(args, s.site()).out.splitlines()
    p = s.popen(args, s.site())
    time.sleep(5)  # its output waits in a pipe that nobody empties
    out, _ = p.communicate(timeout=WAIT)
    need(p.returncode == 0, f"a slow reader: exit code {p.returncode}")
    need(out.endswith(b"\n") and len(whole) > 0 and out.strip(), "a slow reader gets a cut answer")

    p = s.popen(args, s.site())
    p.stdout.readline()
    p.stdout.close()
    try:
        err = p.stderr.read().decode("utf-8", "replace")
        p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        p.kill()
        raise Fault("a reader that leaves: crab still runs after 20 s") from None
    need("panicked" not in err, f"a reader that leaves: crab crashes: {brief(err)}")

    s.new_home()
    p = s.popen(["siu"], s.site(delay=3))  # nobody reads its stderr, not even the progress of the fetch
    answer = []
    threading.Thread(target=lambda: answer.extend(p.stdout), daemon=True).start()
    try:
        p.stdin.write(b"siu\nisready\nquit\n")
        p.stdin.flush()
        p.wait(timeout=WAIT)
    except subprocess.TimeoutExpired:
        raise Fault("SIU hangs when nobody reads its stderr") from None
    finally:
        p.kill()
    time.sleep(0.2)
    need(any(x.startswith(b"readyok") for x in answer), "SIU gives no readyok when nobody reads its stderr")


# Running them.

def site_is_up():
    """Whether the real site has NWL23 now, by its own header."""
    import ssl
    plain = ssl.create_default_context()
    plain.check_hostname, plain.verify_mode = False, ssl.CERT_NONE  # a probe: nothing it returns is used
    try:
        q = urllib.request.Request(SITE + "NWL23.kwg", method="HEAD", headers={"User-Agent": "crab-first-run"})
        with urllib.request.urlopen(q, timeout=30, context=plain) as r:
            return bool(r.headers.get("x-amz-meta-sha256"))
    except OSError:
        return False


def in_docker(a):
    """Run this script inside a plain container, as a normal user."""
    platform = ["--platform", a.docker_platform] if a.docker_platform else []
    tag = "crab-first-run:" + re.sub(r"[^a-z0-9.]+", "-", f"{a.docker}-{a.docker_platform}-{a.tool}".lower())
    recipe = (f"FROM {a.docker}\nRUN apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 "
              f"ca-certificates {a.tool} >/dev/null && useradd -m stranger\nUSER stranger\nWORKDIR /home/stranger\n")
    subprocess.run(["docker", "build", "-q", *platform, "-t", tag, "-"], input=recipe.encode(), check=True,
                   stdout=subprocess.DEVNULL)
    here, name = Path(__file__).resolve(), f"crab-first-run-{os.getpid()}"
    log = ["-v", f"{Path(a.log).resolve()}:/log"] if a.log else []
    if a.log:
        Path(a.log).mkdir(parents=True, exist_ok=True)
        os.chmod(a.log, 0o777)
    inside = ["--only", a.only] if a.only else []
    inside += (["--log", "/log"] if a.log else []) + (["--real"] if a.real else ["--isolated"])
    return subprocess.run(["docker", "run", "--rm", "--init", "--name", name, *platform,
                           *([] if a.real else ["--network", "none"]),
                           "-v", f"{here}:/t/first_run.py:ro", "-v", f"{LISTS}:/t/lexica:ro", "-v", f"{Path(a.zip).resolve()}:/t/{Path(a.zip).name}:ro",
                           *log, tag, "python3", "-I", "/t/first_run.py", f"/t/{Path(a.zip).name}", *inside]).returncode


def unpack(path, to):
    """As unzip does: the executable bit comes from the archive."""
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            out = Path(z.extract(info, to))
            if out.is_file() and info.external_attr >> 16:
                out.chmod(stat.S_IMODE(info.external_attr >> 16))
    inside = list(Path(to).iterdir())
    need(len(inside) == 1 and inside[0].is_dir(), f"the zip does not hold one folder but {[p.name for p in inside]}")
    return inside[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip")
    ap.add_argument("--docker", default="", metavar="IMAGE")
    ap.add_argument("--docker-platform", default="", metavar="linux/arm64")
    ap.add_argument("--with", dest="tool", choices=("wget", "curl"), default="wget", help="the container's downloader")
    ap.add_argument("--real", action="store_true", help="fetch from the real site; skip it if that site is down")
    ap.add_argument("--isolated", action="store_true", help="this system has no network (set by --docker)")
    ap.add_argument("--runner", default="", help="a program that starts crab, such as an emulator")
    ap.add_argument("--only", default="")
    ap.add_argument("--log", default="", metavar="DIR")
    a = ap.parse_args()
    if a.docker:
        sys.exit(in_docker(a))
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    names = [c[0] for c in CHECKS]
    only = [n for n in a.only.split(",") if n]
    if set(only) - set(names):
        sys.exit(f"no such check: {sorted(set(only) - set(names))}; there are {', '.join(names)}")
    if a.real and not site_is_up():
        line = f"{SITE} does not answer with NWL23.kwg now, so the real fetch is NOT tested"
        print(f"::warning::{line}" if os.environ.get("GITHUB_ACTIONS") else f"skip  {line}")
        return
    chosen = [c for c in CHECKS if (not only or c[0] in only) and (c[3] or not a.real)]
    log = Path(a.log).resolve() if a.log else None
    if log:
        log.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="crab first run é 語 "))
    failed = skipped = 0
    try:
        print(f"{Path(a.zip).name} on {sys.platform}")
        for name, title, test, _ in chosen:
            t = time.time()
            folder = root / name
            folder.mkdir()
            s = None
            try:
                (folder / "program é 語").mkdir()
                app = unpack(a.zip, folder / "program é 語")
                s = Stranger(a, app, folder, log and log / f"{name}.txt")
                test(s)
                line = f"pass  {name:10} {title}"
            except Skip as e:
                line = f"skip  {name:10} {title}: {e}"
            except Fault as e:
                line = f"FAIL  {name:10} {title}: {e}"
            except Exception as e:  # also a fault of this script: never a pass
                line = f"FAIL  {name:10} {title}: {type(e).__name__} {e}"
            failed += line.startswith("FAIL")
            skipped += line.startswith("skip")
            print(f"{line} ({time.time() - t:.0f} s)", flush=True)
            for x in s.sites if s else []:
                x.shutdown()
                x.server_close()
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"{len(chosen) - failed - skipped} of {len(chosen) - skipped} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    main()
