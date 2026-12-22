"""Drive a crab process line by line, for the conformance tests.

Standard library only. The engine command comes from $CRAB_BIN (default:
`crab` on PATH). Word lists come from $CRAB_DATA, as crab reads it, and
the lexicon to test with from $CRAB_TEST_LEXICON (default NWL23).
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
import time

LEXICON = os.environ.get("CRAB_TEST_LEXICON", "NWL23")


def crab_bin() -> str:
    exe = os.environ.get("CRAB_BIN") or shutil.which("crab")
    if not exe:
        raise SystemExit("set CRAB_BIN to the crab binary")
    return exe


class Crab:
    """One crab process. `send` writes a line; `read` waits for the next."""

    def __init__(self, *args: str, env: dict | None = None):
        full_env = merged_env(env)
        self.proc = subprocess.Popen(
            [crab_bin(), *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=full_env,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.stderr: list[str] = []
        self.transcript: list[str] = []
        self._threads = [threading.Thread(target=self._pump, args=(self.proc.stdout, self.lines), daemon=True),
                         threading.Thread(target=self._drain, daemon=True)]
        for t in self._threads:
            t.start()

    def _pump(self, stream, q):
        for line in stream:
            q.put(line.rstrip("\r\n"))
        q.put(None)

    def _drain(self):
        for line in self.proc.stderr:
            self.stderr.append(line.rstrip("\r\n"))

    def send(self, line: str) -> None:
        self.transcript.append("> " + line)
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    def send_json(self, obj) -> None:
        self.send(json.dumps(obj, separators=(",", ":")))

    def read(self, timeout: float = 10.0) -> str | None:
        """The next line, or None at end of output. Raises TimeoutError."""
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"no output within {timeout}s; transcript tail: {self.transcript[-6:]}")
        if line is not None:
            self.transcript.append("< " + line)
        return line

    def read_until(self, pred, timeout: float = 10.0) -> list[str]:
        """Lines up to and including the first for which pred(line) holds."""
        out = []
        deadline = time.monotonic() + timeout
        while True:
            # A hard deadline, also against an engine that never stops
            # writing other lines.
            if time.monotonic() >= deadline:
                raise TimeoutError(f"no expected line within {timeout}s; transcript tail: {self.transcript[-6:]}")
            line = self.read(max(0.01, deadline - time.monotonic()))
            if line is None:
                raise EOFError(f"output ended before the expected line; got {out[-6:]}")
            out.append(line)
            if pred(line):
                return out

    def read_json(self, timeout: float = 10.0) -> dict:
        line = self.read(timeout)
        if line is None:
            raise EOFError("output ended")
        return json.loads(line)

    def quiet(self, seconds: float) -> list[str]:
        """Lines that arrive within `seconds` (expecting few or none)."""
        out = []
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                line = self.lines.get(timeout=max(0.01, deadline - time.monotonic()))
            except queue.Empty:
                break
            if line is None:
                break
            self.transcript.append("< " + line)
            out.append(line)
        return out

    def close(self, timeout: float = 10.0) -> int:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            return self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise
        finally:
            self._release()

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self._release()

    def _release(self) -> None:
        """Once crab has exited: let the readers reach EOF, then close the pipes."""
        if self.proc.poll() is None:
            return
        for t in self._threads:
            t.join(timeout=5)
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            try:
                stream.close()
            except (OSError, ValueError):
                pass

    def panicked(self) -> bool:
        """A Rust panic, as distinct from a reported error."""
        return any("panicked at" in l for l in self.stderr) or self.proc.returncode == 101


def merged_env(env: dict | None) -> dict:
    """os.environ with `env` applied; a value of None removes the variable."""
    full = dict(os.environ)
    for k, v in (env or {}).items():
        if v is None:
            full.pop(k, None)
        else:
            full[k] = v
    return full


def run(*args: str, stdin: str = "", timeout: float = 60.0, env: dict | None = None,
        exe: str | None = None, cwd: str | None = None) -> subprocess.CompletedProcess:
    full_env = merged_env(env)
    return subprocess.run([exe or crab_bin(), *args], input=stdin, capture_output=True, text=True,
                          encoding="utf-8", timeout=timeout, env=full_env, cwd=cwd)


# Real positions. They are legal under NWL23 and under the CI lexicon (the
# public-domain ENABLE list, tools/conformance/ci_lexicon.py), so the same
# tests run locally on NWL23 and in CI without copyrighted data.
EMPTY = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15"
OPENING = f"{EMPTY} AEINRST/ 0/0 0"
# crab_arena/fixtures/search42.json, game 0 (NWL23 self-play), turns 7, 22, 23.
MIDGAME = "15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/2INJERA2NO3/2TOONS3DE3/15/15/15 AENRTVY/ 63/156 0"
BAG3 = ("5PLEWS4C/9CHINTZ/9R4A/9I1G2R/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/"
        "F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E13I BBEEIOW/ 344/327 0")
ENDGAME = ("5PLEWS4C/9CHINTZ/3WEBBIER4A/9I1G2R/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/"
           "F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E13I DELNORS/ 327/362 0")
# Game 1, turn 17: seven tiles in the bag.
BAG7 = ("15/15/2G12/WHIZ11/2M12/2M12/2I3FEU1G2C1/1FE2TATTlED1L1/SO4NAE1R1HO1/UP3JO3U1AYE/"
        "A2TOON3N1I1X/STROKE1QINDAR1C/I6U4I1E/V6E4E1L/E2DALLYING1R1S AAEIIRW/ 298/408 0")
# Game 1, turn 19: one tile in the bag, eight unseen.
BAG1 = ("15/15/2G12/WHIZ1B9/2MARIA8/2M2B9/2I3FEU1G2C1/1FE2TATTlED1L1/SO4NAE1R1HO1/UP3JO3U1AYE/"
        "A2TOON3N1I1X/STROKE1QINDAR1C/I6U4I1E/V6E4E1L/E2DALLYING1R1S DEINOSW/ 323/421 0")

# A positive control for "the player answered, not a fallback": the endgame
# after turn 23's SOLDER, A to move with AOV? against L. It solves in
# milliseconds on NWL23 and on the CI lexicon (best 4A.ArVO for 24, final
# spread +25), so a turn's grant never runs out on a loaded machine.
QUICK_END = ENDGAME.replace("E13I DELNORS/ 327/362", "E3SNORED4I AOV?/L 362/363")
QUICK_END_BEST = "4A.ArVO"
assert QUICK_END != ENDGAME

def cgp(position: str) -> str:
    return f"{position} -lex {LEXICON}"
