"""Macondo 1.0 driving Crab as its engine, end to end.

Macondo's shell and desktop app start whatever SIU engine the `zig-engine`
setting or $MACONDO_ZIG_ENGINE names, with no arguments. This builds
Macondo's shell from a checkout (`go build ./cmd/shell`), points it at crab,
and runs a Lua script of real commands: load a CGP, gen, sim, endgame and
peg. It then checks what Macondo printed, its exit
status, and that the SIU trace is Crab's. `infer` is covered by the desktop
app's TestInfer. Optionally (`--gui-tests`) it
also runs the desktop app's own service tests (gui/*_test.go) against crab.
Those tests use Macondo's default config, whose lexicon is NWL23. With any
other test lexicon (CI's public-domain NWLCI), its files are served to the
desktop app and to crab under the name NWL23, in a data folder of their own,
so the tests run in CI without NWL23 data. Recorded plays the word list
lacks are placed as phonies, as Crab places any phony that stood.

    python macondo_e2e.py --macondo path/to/macondo [--gui-tests]

Needs Go, $CRAB_BIN and $CRAB_DATA. The Macondo checkout should be at the
pinned commit (MACONDO_PINNED below): d09cb13, shortly after the v1.0.7
tag (25957b0e).
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from crabproc import BAG3, ENDGAME, LEXICON, MIDGAME, OPENING, crab_bin

MACONDO_PINNED = "d09cb1305d86d3f2ead9edddc43c8be6814cc1f7"

# Diagnostics can carry Macondo's config or a host's environment. Every line
# this script prints, saves or records as a failure is sanitized before
# anything cuts it: tool output is sanitized as it is captured (run_text,
# the shell's output, the bot's log), print() sanitizes again, and cuts
# (head, tail) fall on line boundaries. Raw output is used only for
# comparisons (checkout_state) and is never printed.
#
# Redaction is by whole line: nothing inside a line is rewritten. After
# CRLF and CR become LF, a line becomes `<redacted line>` when it holds
#   - a secret the harness knows of (length 6 or more): the value of each
#     environment variable with a secret-like name, and the user and
#     password of any URL in the environment, from os.environ and from each
#     environment the harness builds (remember_secrets). A known value is
#     also found when line breaks split it, and in part (6 characters or
#     more) at a line's end or start, as output cut upstream leaves it;
#   - URL userinfo (`//user:password@`, `//token@`);
#   - a secret-like key (KEYS: token, password, passwd, pwd, passphrase,
#     secret, api key, auth, credential, creds, cookie, nkey, jwt, private
#     key or access key), in any case, as any part of a word;
#   - the word Basic or Bearer, in any case.
# A redacted line that ends at its key, its separator or its auth scheme
# also takes the next line that is not blank (and the blank ones between). One that leaves a quote open takes every line
# up to the one that closes it, or the rest of the text. Every match is
# against the original text, never the redacted one.
SECRET_NAME = re.compile(r"(?i)api[-_]?key|token|secret|pass(?:word|wd)?|auth|credential|creds|cookie|"
                         r"nkey|jwt|private[-_]?key|(?:^|_)key$")
MIN_SECRET = 6
_SECRETS: set[str] = set()
KEYS = r"token|passw(?:or)?d|pwd|passphrase|secret|api[-_ ]?key|auth|credential|creds|cookie|nkey|jwt|private[-_ ]?key|access[-_ ]?key"
SECRET_KEY = re.compile("(?i)" + KEYS)
AUTH_WORD = re.compile(r"(?i)\b(?:basic|bearer)\b")
USERINFO = re.compile(r"//[^/\s@]+@")
DANGLING = re.compile(r"""(?ix)(?:
    (?:""" + KEYS.replace(" ", "\\ ") + r""")[\w.-]*["']?[ \t]*[:=]?[ \t]*
  | [:=][ \t]*
  | \b(?:basic|bearer)[ \t]* )$""")
REDACTED = "<redacted line>"


def remember_secrets(env) -> None:
    """Add the secret values of an environment to the known secrets."""
    for name, value in env.items():
        if not value:
            continue
        if SECRET_NAME.search(name) and len(value) >= MIN_SECRET:
            _SECRETS.add(value)
        for m in re.finditer(r"(?i)[a-z][a-z0-9+.-]*://([^/\s@]+)@", value):
            info = m.group(1)
            for part in (info, *info.split(":", 1)):
                if len(part) >= MIN_SECRET:
                    _SECRETS.add(part)


def _open_quote(line: str) -> str:
    """The quote character a line leaves open, if any (escaped quotes do not count)."""
    bare = re.sub(r"\\.", "", line)
    for q in "\"'":
        if bare.count(q) % 2:
            return q
    return ""


def _secret_lines(text: str, lines: list[str]) -> set[int]:
    """Indices of lines that hold a known secret, whole, split or in part."""
    hit = set()
    if not _SECRETS:
        return hit
    starts = [0]
    for line in lines[:-1]:
        starts.append(starts[-1] + len(line) + 1)

    for secret in _SECRETS:
        split = re.compile(r"(?:\n[ \t]*)?".join(map(re.escape, secret)))
        for m in split.finditer(text):
            first = bisect.bisect_right(starts, m.start()) - 1
            last = bisect.bisect_right(starts, max(m.end() - 1, m.start())) - 1
            hit.update(range(first, last + 1))
        heads = tuple(secret[:k] for k in range(MIN_SECRET, len(secret)))
        tails = tuple(secret[-k:] for k in range(MIN_SECRET, len(secret)))
        if heads:
            for i, line in enumerate(lines):
                if line.rstrip().endswith(heads) or line.lstrip().startswith(tails):
                    hit.add(i)
    return hit


def sanitize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    hit = _secret_lines(text, lines)
    out, i, force = [], 0, False
    while i < len(lines):
        line = lines[i]
        i += 1
        if not (force or i - 1 in hit or USERINFO.search(line) or SECRET_KEY.search(line)
                or AUTH_WORD.search(line)):
            out.append(line)
            continue
        out.append(REDACTED)
        if force and not line.strip():
            continue  # a blank line before a dangling key's value
        force = False
        q = _open_quote(line)
        while q and i < len(lines):
            line = lines[i]  # inside the open quote
            i += 1
            out.append(REDACTED)
            if _open_quote(line) == q:
                q = ""
        # A line that ends at its key, separator or scheme gives its value
        # to the next line that is not blank, which is redacted in turn
        # under the same rules.
        force = bool(DANGLING.search(line))
    return "\n".join(out)


def _cut(lines: list[str], n: int) -> list[str]:
    kept, size = [], 0
    for line in lines:
        if size + len(line) + 1 > n and kept:
            break
        if len(line) + 1 > n:
            break
        kept.append(line)
        size += len(line) + 1
    return kept


def head(text: str, n: int) -> str:
    """The first whole lines, about n characters, cut only after sanitizing."""
    lines = sanitize(text).split("\n")
    kept = _cut(lines, n)
    cut = len(lines) - len(kept)
    return "\n".join(kept) + (f"\n[{cut} more lines cut]" if cut else "")


def tail(text: str, n: int) -> str:
    """The last whole lines, about n characters, cut only after sanitizing."""
    lines = sanitize(text).split("\n")
    kept = _cut(lines[::-1], n)[::-1]
    cut = len(lines) - len(kept)
    return (f"[{cut} earlier lines cut]\n" if cut else "") + "\n".join(kept)


remember_secrets(os.environ)


def run_text(args, **kwargs) -> subprocess.CompletedProcess:
    """subprocess.run with text output, sanitized before any caller reads it."""
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", **kwargs)
    r.stdout, r.stderr = sanitize(r.stdout or ""), sanitize(r.stderr or "")
    return r


def go_build(args, **kwargs) -> None:
    """`go build`, its output sanitized; a failure raises with the tail of it."""
    r = run_text(["go", "build", *args], **kwargs)
    if r.returncode != 0:
        raise RuntimeError(f"go build {' '.join(map(str, args))}: exit {r.returncode}: "
                           + tail(r.stdout + r.stderr, 1500))


def print(*args, **kwargs):  # noqa: A001 - every diagnostic is sanitized
    import builtins
    builtins.print(*(sanitize(str(a)) for a in args), **kwargs)


ANSI = re.compile(r"\x1b\[[0-9;]*m")
# The endgame's opponent holds the unseen tiles; Macondo's shell wants them
# written to replay the solved line.
ENDGAME_FULL = ENDGAME.replace("DELNORS/ ", "DELNORS/AOV? ")

GUI_TESTS = ["TestGoingOut", "TestLoadAndMoves", "TestKnownMoves", "TestSimReportCounts",
             "TestSimExtra", "TestSimLeafBag",
             "TestSimDealsPhonyTiles", "TestEndgame", "TestEndgamePlayed"]
# TestSim counts the candidates of a sim that asks for three plus the move
# played (SIU's `also`), expecting the played move among NWL23's static
# top three. Under another lexicon it is a fourth line, as SIU says, so the
# test runs on NWL23 only.
if LEXICON == "NWL23":
    GUI_TESTS.append("TestSim")
# The read panel (go infer and its result queries). TestSimRead,
# TestSimFromRead, TestSimCompare and TestInferAfterPhony test Macondo's own
# mini-sim read (its sim counts, a read reused by a sim, two-turn reads
# across a phony), which Crab's rack-model read does not reproduce.
GUI_TESTS.append("TestInfer")


def lua(lex: str) -> str:
    def load(p):
        return f"macondo.load('cgp {p} -lex {lex} -ld english')"
    return "\n".join([
        'local macondo = require("macondo")',
        load(OPENING), 'print("== gen opening"); print(macondo.gen("5"))',
        load(MIDGAME), 'print("== gen midgame"); print(macondo.gen("6"))',
        'print("== sim midgame"); print(macondo.sim("-plies 2 -stop 99 -stopcap 300"))',
        load(BAG3), 'print("== sim bag3"); print(macondo.gen("4")); print(macondo.sim("-plies 2 -stop 95 -stopcap 200"))',
        'print("== peg bag3"); print(macondo.peg("-maxtime 3"))',
        load(ENDGAME_FULL), 'print("== endgame"); print(macondo.endgame("-plies 6 -maxtime 5"))',
        'print("== done")',
    ]) + "\n"


def sections(text: str) -> dict[str, str]:
    out, cur = {}, None
    for line in ANSI.sub("", text).splitlines():
        if line.startswith("== "):
            cur = line[3:].strip()
            out[cur] = ""
        elif cur:
            out[cur] += line + "\n"
    return out


def engine_copy(tmp: Path) -> str:
    """Macondo runs its engine with no arguments, so crab must be named crab."""
    src = Path(crab_bin())
    name = "crab.exe" if os.name == "nt" else "crab"
    if src.name.lower() == name:
        return str(src)
    dst = tmp / name
    shutil.copy(src, dst)
    return str(dst)


# Crab with another word where a search says why it ended, as a later Crab may
# have one: Macondo has to read the lines all the same.
LATER_CRAB = """#!{python}
import re, subprocess, sys
p = subprocess.Popen([{crab!r}, *sys.argv[1:]], stdout=subprocess.PIPE)
for line in p.stdout:
    sys.stdout.buffer.write(re.sub(rb"(x-crab-stop |info sim status )[a-z]+", rb"\\1unsettled", line))
    sys.stdout.buffer.flush()
sys.exit(p.wait())
"""


def later_crab(tmp: Path, crab: str) -> str:
    """That Crab as a program without arguments: the script itself, or on
    Windows a command file that starts it, as `crab setup macondo` writes one."""
    path = tmp / "later" / "crab"
    path.parent.mkdir()
    path.write_text(LATER_CRAB.format(python=sys.executable, crab=crab), encoding="utf-8")
    if os.name == "nt":
        start = path.with_suffix(".cmd")
        start.write_text(f'@echo off\n"{sys.executable}" "{path}"\n', encoding="utf-8")
        return str(start)
    path.chmod(0o755)
    return str(path)


def data_dir(macondo: Path, tmp: Path) -> Path:
    """Macondo's own data folder with the test lexicon's files added."""
    d = tmp / "data"
    shutil.copytree(macondo / "data", d, ignore=shutil.ignore_patterns("*.kwg", "*.klv2", "*.wmp"))
    for root in os.environ["CRAB_DATA"].split(";"):
        lex = Path(root) / "lexica"
        for f in list(lex.glob(f"{LEXICON}.*")) + list((lex / "gaddag").glob(f"{LEXICON}.*")):
            rel = f.relative_to(Path(root))
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, d / rel)
    return d


def gui_data_dir(data: Path, tmp: Path) -> Path:
    """The data folder for the desktop app's tests: `data` with the test
    lexicon's files also under the name NWL23, the default those tests use."""
    if LEXICON == "NWL23":
        return data
    d = tmp / "gui-data"
    shutil.copytree(data, d)
    for f in list(d.rglob(f"{LEXICON}.*")):
        f.rename(f.with_name("NWL23" + f.name[len(LEXICON):]))
    return d


# Children this script starts run in their own process group on POSIX (and
# under taskkill /T on Windows), so killing one ends what it started too: the
# shell's and the bot's crab engines.
GROUP = {} if os.name == "nt" else {"start_new_session": True}


def kill_tree(proc: subprocess.Popen, wait: float = 10.0) -> None:
    """End a child and everything it started, then wait for it. A child that
    survives the kill raises, so a leak is never silent."""
    if proc.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            import signal
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    try:
        proc.wait(timeout=wait)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=wait)


def free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_until(ready, seconds: float, what: str, procs=()) -> None:
    """Poll `ready` until it holds, failing at the deadline or when a process
    it depends on has exited."""
    import time
    deadline = time.monotonic() + seconds
    while not ready():
        for p in procs:
            if p.poll() is not None:
                raise RuntimeError(f"{what}: {p.args[0]} exited with {p.returncode}")
        if time.monotonic() > deadline:
            raise RuntimeError(f"{what}: not ready after {seconds:.0f} s")
        time.sleep(0.1)


def port_open(port: int) -> bool:
    import socket
    with socket.socket() as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def nats_subscribed(monitor: int, subject: str) -> bool:
    """Whether some client subscribes to `subject`, from nats-server's
    monitor (/subsz?subs=1). The server's own internal subscriptions do not
    count: only an exact subject match does."""
    import json
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{monitor}/subsz?subs=1&limit=4096", timeout=1) as r:
            subs = json.load(r).get("subscriptions_list") or []
    except (OSError, ValueError):
        return False
    return any(s.get("subject") == subject for s in subs)


def sent_positions(log: Path) -> list[tuple[str, str]]:
    """(on-turn rack, scores) of every `position cgp` the bot sent crab, from
    its SIU trace."""
    out = []
    if log.exists():
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if "> position cgp " in line:
                fields = line.split("> position cgp ", 1)[1].split()
                out.append((fields[1].split("/")[0], fields[2]))
    return out


# Bot cases: fully replayable histories (bot-*.gcg: the features fixtures with
# the withdrawn phony replaced by a pass), and the position Macondo's bot must
# hand crab: bob to move with AEIRSUV at 11 to 66.
BOT_FIXTURES = ["bot-macondo-dialect.gcg", "bot-features.gcg"]
BOT_RACKS = ",AEIRSUV"
BOT_RACK, BOT_SCORES, BOT_TURN = "AEIRSUV", "11/66", 8
# Replies the client's legality check must accept or refuse, from that
# position (bob's AEIRSUV, 11 to 66, a full bag): (move, accepted). The
# placement is legal in NWL23 and in the CI lexicon alike.
BOT_CHECKS = [
    ("EXCHANGE - AEI 0", True),
    ("PASS - - 0", True),
    ("EXCHANGE - ZZ 0", False),     # tiles not on the rack
    ("EXCHANGE - AEI 3", False),    # an exchange that scores
    ("PASS - - 5", False),          # a pass that scores
    ("TILE_PLACEMENT_MOVE F6 ZA.U 15", False),  # a tile not on the rack
]


def woogles_bot(macondo: Path, nats_server: str, tmp: Path, env: dict) -> list[str]:
    """liwords' side of a bot move: a BotRequest on NATS subject bot.commands,
    answered by Macondo's bot server (cmd/bot) with crab as its engine.

    Nothing is written into the Macondo checkout: the client is built from
    this folder's woogles_bot/main.go by file name, with the checkout as the
    working directory so that it uses Macondo's module."""
    fails = []
    exe = ".exe" if os.name == "nt" else ""
    client, botexe = tmp / f"crabbotclient{exe}", tmp / f"macondo-bot{exe}"
    source = Path(__file__).resolve().with_name("woogles_bot") / "main.go"
    go_build(["-o", str(client), str(source)], cwd=macondo, env=env)
    go_build(["-o", str(botexe), "./cmd/bot"], cwd=macondo, env=env)
    port, monitor = free_port(), free_port()
    url = f"nats://127.0.0.1:{port}"
    log = tmp / "bot-siu.log"
    benv = dict(env, MACONDO_NATS_URL=url, MACONDO_SIU_LOG=str(log))
    remember_secrets(benv)
    procs = []
    try:
        nats = subprocess.Popen([nats_server, "-a", "127.0.0.1", "-p", str(port), "-m", str(monitor)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **GROUP)
        procs.append(nats)
        wait_until(lambda: port_open(port) and port_open(monitor), 20, "nats-server", [nats])
        botlog = open(tmp / "bot.out", "w", encoding="utf-8")
        bot = subprocess.Popen([str(botexe)], cwd=tmp, env=benv, stdout=botlog, stderr=subprocess.STDOUT, **GROUP)
        botlog.close()
        procs.append(bot)
        # Ready once the bot itself subscribes to bot.commands (bot/bot.go).
        wait_until(lambda: nats_subscribed(monitor, "bot.commands"), 60, "Macondo's bot server", [bot])
        # The legality check itself, on legal and illegal replies (no NATS).
        gcg = tmp / BOT_FIXTURES[0]
        gcg.write_text((Path(__file__).with_name("fixtures") / BOT_FIXTURES[0]).read_text().replace("LEXICON", LEXICON))
        for move, accepted in BOT_CHECKS:
            fail = check_control(client, gcg, move, accepted, tmp, benv)
            if fail:
                fails.append(fail)
        n = 0
        for fixture in BOT_FIXTURES:
            gcg = tmp / fixture
            gcg.write_text((Path(__file__).with_name("fixtures") / fixture).read_text().replace("LEXICON", LEXICON))
            for botcode in ["HASTY_BOT", "LEVEL1_PROBABILISTIC"]:
                n += 1
                name = f"woogles bot {fixture} {botcode}"
                before = len(sent_positions(log))
                r = run_text([str(client), "-nats", url, "-gcg", str(gcg), "-lexicon", LEXICON,
                              "-racks", BOT_RACKS, "-bot", botcode, "-request", f"crab-e2e-{n}",
                              "-expect", f"bob {BOT_RACK} {BOT_SCORES} {BOT_TURN}"],
                             cwd=tmp, env=benv, timeout=120)
                lines = r.stdout.splitlines()
                move = next((l for l in lines if l.startswith(("MOVE", "FAIL"))), tail(r.stdout + r.stderr, 300))
                print(f"{name}: {move}")
                if r.returncode != 0 or not move.startswith("MOVE "):
                    fails.append(f"{name}: exit {r.returncode}: {move}")
                    continue
                # The same reply with a wrong score must be refused.
                m = re.match(r"MOVE type=TILE_PLACEMENT_MOVE position=(\S+) tiles=(\S+) score=(-?\d+)", move)
                if m and n == 1:
                    wrong = f"TILE_PLACEMENT_MOVE {m[1]} {m[2]} {int(m[3]) + 1}"
                    fail = check_control(client, gcg, wrong, False, tmp, benv)
                    if fail:
                        fails.append(fail)
                sent = sent_positions(log)[before:]
                if not sent:
                    fails.append(f"{name}: the bot sent crab no position")
                elif sorted(sent[-1][0]) != sorted(BOT_RACK) or sent[-1][1] != BOT_SCORES:
                    fails.append(f"{name}: the bot sent crab rack {sent[-1][0]} at {sent[-1][1]}, "
                                 f"not {BOT_RACK} at {BOT_SCORES}")
    except (RuntimeError, subprocess.SubprocessError) as e:
        fails.append(f"woogles bot: {e}")
    finally:
        for p in reversed(procs):
            try:
                kill_tree(p)
            except subprocess.SubprocessError as e:
                fails.append(f"woogles bot: {p.args[0]} survived its kill: {e}")
        if fails and (tmp / "bot.out").exists():
            # Sanitized whole, then cut (Macondo logs its config).
            text = sanitize((tmp / "bot.out").read_text(encoding="utf-8", errors="replace"))
            print("---- Macondo bot output\n" + tail(text, 1500))
    return fails


REFUSED = "FAIL illegal move:"


def control_outcome(r: subprocess.CompletedProcess) -> tuple[str, str]:
    """Classify a `-check` run: ("accepted" | "refused" | "broken", verdict line).

    Accepted needs the replay preflight and an OK on exit 0. Refused needs
    the preflight and the checker's own verdict, `FAIL illegal move: ...`, on
    exit 1. Anything else (a crash, a failed replay or -expect, a bad -check
    argument) is broken, and fails the control whichever way it was meant to go.
    """
    lines = r.stdout.splitlines()
    verdict = next((l for l in lines if l.startswith(("OK", "FAIL"))), "")
    preflight = any(l.startswith("PREFLIGHT ") for l in lines)
    if preflight and r.returncode == 0 and verdict == "OK":
        return "accepted", verdict
    if preflight and r.returncode == 1 and verdict.startswith(REFUSED):
        return "refused", verdict
    return "broken", verdict or f"exit {r.returncode}: " + tail(r.stdout + r.stderr, 300)


def check_control(client, gcg, move: str, accepted: bool, tmp, env) -> str | None:
    """Run one legality control; a failure message, or None when it went as meant."""
    r = run_text([str(client), "-gcg", str(gcg), "-lexicon", LEXICON, "-racks", BOT_RACKS,
                  "-expect", f"bob {BOT_RACK} {BOT_SCORES} {BOT_TURN}", "-check", move],
                 cwd=tmp, env=env, timeout=60)
    outcome, verdict = control_outcome(r)
    print(f"woogles bot check {move!r}: {outcome}: {verdict}")
    want = "accepted" if accepted else "refused"
    if outcome != want:
        return f"woogles bot check {move!r}: {outcome}, not {want}: {verdict}"
    return None


def run_raw(args) -> subprocess.CompletedProcess:
    """Unsanitized output, for comparisons only: never print it."""
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")


def checkout_state(macondo: Path) -> str:
    """The checkout's raw `git status --porcelain --ignored`.

    The checkout is the caller's: a run must leave it as it found it. This
    script writes nothing under it; this status is a second line of
    defence. It cannot see a file made and removed inside an ignored
    folder, so it is no proof on its own. The comparison uses the raw text
    (a sanitized one would hide a rename from token=old to token=new); only
    the failure message is sanitized.
    """
    r = run_raw(["git", "-C", str(macondo), "status", "--porcelain", "--ignored"])
    if r.returncode != 0:
        raise SystemExit(sanitize(f"FAIL the Macondo checkout must be a git checkout, so that the run can show "
                                  f"it left it as it found it: git status: {r.stderr.strip()}"))
    return r.stdout


# The shell's move listing (`macondo.gen`): "  1:  H2 RETAINS   66  66.00".
GEN_LINE = re.compile(r"^\s*\d+:\s+\S+\s+\S+.*\s-?\d+\s+-?\d+\.\d+\s*$", re.M)
# The section's listing: how many moves the script asks gen for.
GEN_COUNTS = {"gen opening": 5, "gen midgame": 6, "sim bag3": 4}
# The shell's pre-endgame table (`macondo.peg`): a winner, then a row per
# play valued, "<play>  <wins>  <%win>  <spread>  <outcomes>", the outcomes
# grouped by result.
PEG_ROW = re.compile(r"^\s*\S+ \S+\s+\d+(\.\d)?\s+\d+\.\d\d\s", re.M)


def check_shell(out: dict[str, str]) -> list[str]:
    """Every section present and with real content: listed moves, a sim
    winner, an exact endgame solve, and a pre-endgame's winner and table."""
    fails = []
    for name in ["gen opening", "gen midgame", "sim midgame", "sim bag3", "peg bag3", "endgame", "done"]:
        if name not in out:
            fails.append(f"missing section {name!r}")
    for name, body in out.items():
        bad = [l for l in body.splitlines() if "ERROR" in l]
        if bad or "engine is gone" in body:
            fails.append(f"{name}: {tail(body.strip(), 300)}")
    for name, n in GEN_COUNTS.items():
        if name in out and len(GEN_LINE.findall(out[name])) != n:
            fails.append(f"{name}: expected {n} listed moves, got {len(GEN_LINE.findall(out[name]))}")
    for name in ["sim midgame", "sim bag3"]:
        if name in out and not re.search(r"^Sim winner:[ \t]+\S+", out[name], re.M):
            fails.append(f"{name}: no 'Sim winner: <move>' line")
    if "peg bag3" in out and not (re.search(r"^Winner:[ \t]+\S+", out["peg bag3"], re.M) and PEG_ROW.search(out["peg bag3"])):
        fails.append(f"peg bag3: no winner and valued play: {tail(out['peg bag3'].strip(), 300)}")
    # Macondo writes the same heading for a value cut short, marked
    # "(estimated at the search's depth)": only "(exact)" is a solve.
    if "endgame" in out and not (re.search(r"^Best move:[ \t]+\S+", out["endgame"], re.M)
                                 and re.search(r"^Best sequence has a spread difference \(value\) of [+-]\d+ \(exact\)$",
                                               out["endgame"], re.M)):
        fails.append(f"endgame: no exact solve: {tail(out['endgame'].strip(), 300)}")
    return fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--macondo", required=True, type=Path, help="a Macondo checkout")
    ap.add_argument("--gui-tests", action="store_true",
                    help="also run the desktop app's service tests (NWL23, or the test lexicon served as NWL23)")
    ap.add_argument("--keep", type=Path, help="write the shell transcript here")
    ap.add_argument("--nats-server", help="a nats-server executable: also run Woogles' bot interface (cmd/bot over NATS)")
    ap.add_argument("--timeout", type=float, default=240, help="seconds for the whole shell script")
    a = ap.parse_args()
    rev = run_text(["git", "-C", str(a.macondo), "rev-parse", "HEAD"])
    if rev.returncode == 0 and rev.stdout.strip() != MACONDO_PINNED:
        print(f"warning: Macondo is at {rev.stdout.strip()}, not the pinned {MACONDO_PINNED}", file=sys.stderr)
    before = checkout_state(a.macondo)  # raw, compared only
    fails = []
    try:
        run_all(a, fails)
    finally:
        if checkout_state(a.macondo) != before:
            fails.append("the Macondo checkout changed during the run (git status --porcelain --ignored)")
    for f in fails:
        print("FAIL", f)
    print("macondo e2e:", "ok" if not fails else f"{len(fails)} failures")
    sys.exit(1 if fails else 0)


def run_all(a, fails: list) -> None:
    """The shell script, then the bot and the desktop app's tests."""
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        env = dict(os.environ, CGO_ENABLED="0")
        shell = tmp / ("macondo.exe" if os.name == "nt" else "macondo")
        go_build(["-o", str(shell), "./cmd/shell"], cwd=a.macondo, env=env)
        data = data_dir(a.macondo, tmp)
        env.update(MACONDO_ZIG_ENGINE=engine_copy(tmp), MACONDO_DATA_PATH=str(data),
                   MACONDO_SIU_LOG=str(tmp / "siu.log"))
        remember_secrets(env)
        script = tmp / "e2e.lua"
        script.write_text(lua(LEXICON))

        def run_shell(env: dict, what: str) -> tuple[str, int]:
            proc = subprocess.Popen([str(shell), "script", str(script)], cwd=tmp, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", **GROUP)
            try:
                text, _ = proc.communicate(timeout=a.timeout)
            except subprocess.TimeoutExpired:
                kill_tree(proc)
                text, _ = proc.communicate(timeout=30)
                fails.append(f"{what}: no result within {a.timeout} s (a search that never ends?)")
            return text, proc.returncode

        text, code = run_shell(env, "shell")
        if a.keep:
            log = tmp / "siu.log"
            trace = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
            a.keep.write_text(sanitize(ANSI.sub("", text) + "\n---- SIU trace ----\n" + trace), encoding="utf-8")
        text = sanitize(text)  # before sections() and every cut below
        out = sections(text)
        fails += [f"shell: {f}" for f in check_shell(out)]
        if code != 0:
            fails.append(f"shell: exit {code}")
        # The engine Macondo ran was this crab.
        log = tmp / "siu.log"
        trace = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        if not re.search(r"< id name Crab \S+", trace):
            fails.append("shell: the SIU trace has no 'id name Crab' (another engine ran?)")
        what = "shell, an unknown stop reason"
        seen = tmp / "siu-later.log"
        later = later_crab(tmp, env["MACONDO_ZIG_ENGINE"])
        failed = len(fails)
        text, code = run_shell(dict(env, MACONDO_ZIG_ENGINE=later, MACONDO_SIU_LOG=str(seen)), what)
        fails += [f"{what}: {f}" for f in check_shell(sections(sanitize(text)))]
        trace = seen.read_text(encoding="utf-8", errors="replace") if seen.exists() else ""
        for said in ["x-crab-stop unsettled depth", "info sim status unsettled"]:
            if said not in trace:
                fails.append(f"{what}: Macondo was never sent {said!r}")
        if code != 0:
            fails.append(f"{what}: exit {code}")
        print(f"{what}: {'ok' if len(fails) == failed else 'FAILED'}")
        for name, body in out.items():
            print(f"---- {name}\n{head(body.strip(), 1500)}")
        if a.nats_server:
            fails += woogles_bot(a.macondo, a.nats_server, tmp, env)
        if a.gui_tests:
            gui = a.macondo / "gui"
            # The app embeds frontend/dist (gui/main.go), which only a
            # frontend build makes. When the checkout has none, a Go build
            # overlay supplies a placeholder index.html from the temp folder,
            # so nothing is ever written into the caller's checkout.
            args = ["go", "test", "-tags", "purego", "-count=1", "-timeout", "600s"]
            index = gui / "frontend" / "dist" / "index.html"
            if not index.exists():
                placeholder = tmp / "gui-dist-index.html"
                placeholder.write_text("<html></html>")
                overlay = tmp / "gui-overlay.json"
                overlay.write_text(json.dumps({"Replace": {str(index.resolve()): str(placeholder.resolve())}}))
                args += ["-overlay", str(overlay)]
            gdata = str(gui_data_dir(data, tmp))
            genv = dict(env, MACONDO_DATA_PATH=gdata, CRAB_DATA=gdata)
            remember_secrets(genv)
            # Wails v3 builds without cgo only with the purego tag
            # (internal/buildguard): needed on Linux, harmless elsewhere.
            g = run_text(args + ["-run", "^(" + "|".join(GUI_TESTS) + ")$", "-v", "."],
                         cwd=gui, env=genv, timeout=700)
            # Top-level tests only; a subtest's line names TestX/sub.
            results = [(v, n) for v, n in re.findall(r"^--- (PASS|FAIL|SKIP): (\S+)", g.stdout, re.M) if "/" not in n]
            for verdict, name in results:
                print(f"gui {verdict} {name}")
                if verdict == "FAIL":
                    fails.append(f"gui: {name}")
            # Every test asked for ran exactly once and passed.
            for name in GUI_TESTS:
                verdicts = [v for v, n in results if n == name]
                if verdicts != ["PASS"]:
                    fails.append(f"gui: {name}: {verdicts or 'did not run'}")
            if results and g.returncode != 0 and all(v == "PASS" for v, _ in results):
                fails.append(f"gui: go test exit {g.returncode} with every test passed\n" + tail(g.stdout, 1500))
            if any(v == "FAIL" for v, _ in results):
                # The failing assertions, without Macondo's trace log.
                said = [l for l in sanitize(g.stdout).split("\n")
                        if re.search(r"_test\.go:\d+:|^\s*--- FAIL|panic:", l)]
                print("---- failing go test lines\n" + head("\n".join(said), 3000))
            if not results:
                fails.append("gui: no test ran\n" + tail(g.stdout, 1500) + tail(g.stderr, 1500))
if __name__ == "__main__":
    main()
