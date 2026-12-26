"""A Python client for Crab's NDJSON protocol, version 1 (docs/api/ndjson.md).

Standard library only, Python 3.9+. It starts `crab json` as a child
process and speaks the protocol for you:

    from crab_client import Crab

    with Crab(lexicon="NWL23") as crab:
        crab.position(cgp="15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 -lex NWL23")
        for msg in crab.go(movetime=2000, top=3):
            print(msg["type"], msg["best"])
        print(crab.play(movetime=1000)["move"])

It asks for `best`, the best engine this computer can run: `crab.set()["engine"]`
says which that is, and every answer names the engine that worked it out. To choose
yourself, name one: `Crab(engine="v2")`.

Messages are plain dicts, exactly as the schema describes them. Unknown
fields are kept and never rejected, as the compatibility rules require.
"""
from __future__ import annotations

import collections
import itertools
import json
import queue
import re
import shutil
import subprocess
import threading
from typing import Iterator, Optional, Sequence, Union

PROTOCOL_VERSION = 1
# Replies that end a request: after one of them its queue is dropped.
FINAL = {"readyok", "settings", "position", "gen", "bestmove", "turn"}


class CrabError(Exception):
    """An `error` message: `code` is stable, `message` is for people."""

    def __init__(self, code: str, message: str, reply: dict):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.reply = code, message, reply


class TransportError(EOFError):
    """crab exited, or wrote something that is not an NDJSON message. Every
    pending and later call raises it."""


class Crab:
    """One `crab json` child process.

    One reader thread reads every message and routes it by `id` to the
    request that sent it, so requests may overlap (an `isready` or `stop`
    while a `go` runs) and no reply is lost. Ids are assigned here; a
    request never names its own. A message without an id (Crab writes one
    only for a request it could not read) goes to the only pending request
    when there is exactly one, and is kept in `unrouted` otherwise.

    `timeout` is an inactivity limit: how long a call waits for the next
    message of its request, not for the whole request. If startup fails in
    any way, the child is killed and reaped before the error is raised.

    `engine` is `best`, `v2` or `hybrid`. A Crab before 0.2.3 does not know
    `best` and plays crab-deep-v2; so does every Crab with `engine=None`,
    which asks for nothing.
    """

    def __init__(self, exe: Optional[Union[str, Sequence[str]]] = None, lexicon: Optional[str] = None,
                 data: Optional[str] = None, threads: Optional[int] = None, engine: Optional[str] = "best",
                 timeout: float = 120.0):
        if exe is None:
            exe = shutil.which("crab")
            if not exe:
                raise FileNotFoundError("crab not found on PATH; pass exe=")
        # A list is a command prefix (for example an interpreter and script).
        args = [exe] if isinstance(exe, str) else list(exe)
        args.append("json")
        # `best` is asked for after the hello, whose version says whether crab knows it.
        for flag, value in [("--lexicon", lexicon), ("--data", data), ("--threads", threads),
                            ("--engine", None if engine == "best" else engine)]:
            if value is not None:
                args += [flag, str(value)]
        self.timeout = timeout
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._queues: "dict[object, queue.Queue]" = {}
        self._dead: Optional[str] = None
        self.unrouted: "queue.Queue[dict]" = queue.Queue()
        self.stderr: "collections.deque[str]" = collections.deque(maxlen=200)
        self._proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._threads = [threading.Thread(target=self._pump, daemon=True),
                         threading.Thread(target=self._drain, daemon=True)]
        try:
            with self._lock:
                self._queues["hello"] = hello_q = queue.Queue()
            for t in self._threads:
                t.start()
            self.hello = self._take(hello_q)
            if self.hello.get("type") != "hello" or self.hello.get("protocol_version") != PROTOCOL_VERSION:
                raise RuntimeError(f"not a crab NDJSON v{PROTOCOL_VERSION} engine: {self.hello}")
            version = re.match(r"(\d+)\.(\d+)\.(\d+)", self.hello.get("version", ""))
            if engine == "best" and version and tuple(map(int, version.groups())) >= (0, 2, 3):
                self.set(engine="best")
        except BaseException:
            self._shutdown(quit_first=False)
            raise
        finally:
            with self._lock:
                self._queues.pop("hello", None)

    # Transport.
    def _pump(self):
        reason = "crab exited"
        try:
            for raw in self._proc.stdout:
                text = raw.decode("utf-8").strip()
                if not text:
                    continue
                msg = json.loads(text)
                if not isinstance(msg, dict):
                    raise ValueError(f"not a JSON object: {text[:200]}")
                self._route(msg)
        except (ValueError, UnicodeDecodeError) as e:
            reason = f"crab wrote invalid NDJSON: {e}"
        except OSError as e:
            reason = f"reading crab failed: {e}"
        finally:
            with self._lock:
                self._dead = reason
                waiting = list(self._queues.values())
            for q in waiting:
                q.put(None)

    def _route(self, msg: dict):
        with self._lock:
            if msg.get("type") == "hello" and "hello" in self._queues:
                q = self._queues["hello"]
            elif "id" in msg:
                q = self._queues.get(msg["id"])
            else:
                pending = [k for k in self._queues if k != "hello"]
                q = self._queues[pending[0]] if len(pending) == 1 else None
        (q or self.unrouted).put(msg)

    def _drain(self):
        try:
            for raw in self._proc.stderr:
                # At most 200 lines of at most 4096 characters each.
                self.stderr.append(raw[:16384].decode("utf-8", "replace").rstrip("\r\n")[:4096])
        except OSError:
            pass

    def _take(self, q: "queue.Queue") -> dict:
        try:
            msg = q.get(timeout=self.timeout)
        except queue.Empty:
            raise TimeoutError(f"no message from crab within {self.timeout} s") from None
        if msg is None:
            raise TransportError(f"{self._dead}: " + " | ".join(list(self.stderr)[-5:]))
        return msg

    def send(self, cmd: str, **fields) -> int:
        """Send a request and return its id. Replies carry the same id."""
        if "id" in fields:
            raise ValueError("the client assigns request ids; do not pass id")
        fields = {k: v for k, v in fields.items() if v is not None}
        with self._lock:
            if self._dead:
                raise TransportError(self._dead)
            rid = next(self._ids)
            # Serialized before the request is registered: a value JSON cannot
            # carry (an object, NaN, infinity) raises here and leaves nothing
            # pending.
            line = (json.dumps({"cmd": cmd, "id": rid, **fields}, separators=(",", ":"), allow_nan=False)
                    + "\n").encode("utf-8")
            self._queues[rid] = queue.Queue()
        try:
            self._proc.stdin.write(line)
            self._proc.stdin.flush()
        except BaseException as e:
            self._forget(rid)
            if isinstance(e, (OSError, ValueError)):
                raise TransportError(f"writing to crab failed: {e}") from None
            raise
        return rid

    def _forget(self, rid: int):
        with self._lock:
            self._queues.pop(rid, None)

    def replies(self, rid: int, allow: Sequence[str] = ()) -> Iterator[dict]:
        """Messages for request `rid`, in order, ending with its final reply.
        An error raises CrabError, unless its code is in `allow`."""
        with self._lock:
            q = self._queues.get(rid)
        if q is None:
            raise KeyError(f"no pending request {rid}")
        try:
            while True:
                msg = self._take(q)
                if msg.get("type") == "error" and msg.get("code") not in allow:
                    raise CrabError(msg.get("code", "?"), msg.get("message", ""), msg)
                yield msg
                if msg.get("type") in FINAL:
                    return
        finally:
            self._forget(rid)

    def _one(self, cmd: str, kind: str, **fields) -> dict:
        rid = self.send(cmd, **fields)
        for msg in self.replies(rid):
            if msg.get("type") == kind:
                return msg
        raise TransportError(f"{cmd} ended without a {kind}")

    # Commands.
    def isready(self) -> dict:
        return self._one("isready", "readyok")

    def set(self, **settings) -> dict:
        return self._one("set", "settings", **settings)

    def position(self, cgp: Optional[str] = None, gcg: Optional[str] = None, gcg_path: Optional[str] = None,
                 turn: Optional[int] = None) -> dict:
        return self._one("position", "position", cgp=cgp, gcg=gcg, gcg_path=gcg_path, turn=turn)

    def gen(self, top: int = 10) -> list:
        return self._one("gen", "gen", top=top)["moves"]

    def go(self, **params) -> Iterator[dict]:
        """Yields each `info`, then the one `bestmove`."""
        rid = self.send("go", **params)
        for msg in self.replies(rid):
            if msg.get("type") in ("info", "bestmove"):
                yield msg

    def analyse(self, **params) -> dict:
        """The final `bestmove` report of a `go`."""
        last = None
        for last in self.go(**params):
            pass
        return last

    def play(self, movetime: Optional[int] = None, seed: Optional[int] = None, *, time: Optional[int] = None,
             inc: Optional[int] = None, basetime: Optional[int] = None) -> dict:
        """The engine's own turn: a `turn` message (`fallback` true after a failed search).

        In ms: `movetime` for this move at most (5000 if no `time` is given
        either), or the player's clock, `time` left now and `inc` a move."""
        rid = self.send("play", movetime=movetime, time=time, inc=inc, basetime=basetime, seed=seed)
        # A failed turn sends `turn-failed` and then a fallback turn.
        for msg in self.replies(rid, allow=("turn-failed",)):
            if msg.get("type") == "turn":
                return msg
        raise TransportError("play ended without a turn")

    def stop(self) -> None:
        """Ask the running `go` or `play` to end. It answers on its own id."""
        with self._lock:
            if self._dead:
                raise TransportError(self._dead)
        try:
            self._proc.stdin.write(b'{"cmd":"stop"}\n')
            self._proc.stdin.flush()
        except OSError as e:
            raise TransportError(f"writing to crab failed: {e}") from None

    def close(self) -> int:
        """Quit, then kill crab if it has not exited within 10 s; reap it,
        close its pipes and join the reader threads. Never blocks on crab's
        input: `quit` is written from a helper thread, and if crab is not
        reading (its input pipe full) it is killed after 2 s. Returns the exit
        status."""
        return self._shutdown(quit_first=True)

    def _shutdown(self, quit_first: bool) -> int:
        p = self._proc

        def say_quit():
            try:
                if quit_first and p.poll() is None:
                    p.stdin.write(b'{"cmd":"quit"}\n')
                    p.stdin.flush()
                p.stdin.close()
            except (OSError, ValueError):
                pass

        writer = threading.Thread(target=say_quit, daemon=True)
        writer.start()
        writer.join(timeout=2)
        if (writer.is_alive() or not quit_first) and p.poll() is None:
            p.kill()
        try:
            code = p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            code = p.wait()
        # Killed, crab's end of the pipes is gone, so a stuck write fails now.
        writer.join(timeout=5)
        for t in self._threads:
            if t.is_alive():
                t.join(timeout=5)
        for stream in (p.stdin, p.stdout, p.stderr):
            try:
                stream.close()
            except (OSError, ValueError):
                # Unflushed input to a dead crab: drop it, close the file.
                raw = getattr(stream, "raw", None)
                if raw is not None:
                    try:
                        raw.close()
                    except OSError:
                        pass
        return code

    def __enter__(self) -> "Crab":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
