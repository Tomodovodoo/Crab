"""The Python NDJSON client (tools/crabclient/crab_client.py) against crab,
running the example in docs/api/library.md."""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

from crabproc import ENDGAME, LEXICON, MIDGAME, OPENING, cgp, crab_bin

# The client lives in tools/crabclient; $CRAB_CLIENT_DIR overrides that when
# the tests run from a copy outside the repository.
sys.path.insert(0, os.environ.get("CRAB_CLIENT_DIR") or str(Path(__file__).resolve().parents[1] / "crabclient"))
from crab_client import Crab, CrabError  # noqa: E402


class Client(unittest.TestCase):
    def setUp(self):
        self.crab = Crab(exe=crab_bin(), lexicon=LEXICON)

    def tearDown(self):
        self.assertEqual(self.crab.close(), 0)

    def test_library_example(self):
        self.crab.position(cgp=cgp(OPENING))
        msgs = list(self.crab.go(movetime=1500, top=3))
        self.assertEqual(msgs[-1]["type"], "bestmove")
        self.assertTrue(all(m["type"] == "info" for m in msgs[:-1]))
        turn = self.crab.play(movetime=1000)
        self.assertIn("move", turn)

    def test_analyse_and_gen(self):
        self.crab.position(cgp=cgp(MIDGAME))
        self.assertEqual(len(self.crab.gen(top=4)), 4)
        b = self.crab.analyse(iterations=100, top=2)
        self.assertEqual(b["stop"], "iterations")

    def test_endgame(self):
        self.crab.position(cgp=cgp(ENDGAME))
        b = self.crab.analyse(movetime=10000)
        self.assertEqual(b["phase"], "endgame")

    def test_the_engine_is_the_best_unless_one_is_named(self):
        # The set below changes nothing if the client has asked for it.
        self.assertEqual(self.crab.set()["engine"], self.crab.set(engine="best")["engine"])
        for engine in ["v2", None]:
            with self.subTest(engine=engine), Crab(exe=crab_bin(), lexicon=LEXICON, engine=engine) as crab:
                self.assertEqual(crab.set()["engine"], "crab-deep-v2")

    def test_errors_raise_with_code(self):
        with self.assertRaises(CrabError) as e:
            self.crab.position(cgp="not a cgp")
        self.assertEqual(e.exception.code, "bad-position")
        self.assertEqual(self.crab.isready()["type"], "readyok")


def alive(pid: int) -> bool:
    import subprocess
    if os.name == "nt":
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
        return str(pid) in r.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class Routing(unittest.TestCase):
    """Replies are routed by id: overlapping requests lose nothing."""

    def setUp(self):
        self.crab = Crab(exe=crab_bin(), lexicon=LEXICON)

    def tearDown(self):
        self.assertEqual(self.crab.close(), 0)

    def test_two_isready_read_out_of_order(self):
        a, b = self.crab.send("isready"), self.crab.send("isready")
        self.assertEqual(next(self.crab.replies(b))["id"], b)
        self.assertEqual(next(self.crab.replies(a))["id"], a)

    def test_isready_during_a_search_keeps_the_bestmove(self):
        self.crab.position(cgp=cgp(MIDGAME))
        g = self.crab.send("go", iterations=200, top=2)
        r = self.crab.send("isready")
        self.assertEqual(next(self.crab.replies(r))["type"], "readyok")
        final = [m for m in self.crab.replies(g)][-1]
        self.assertEqual((final["type"], final["id"]), ("bestmove", g))

    def test_play_beside_isready(self):
        self.crab.position(cgp=cgp(MIDGAME))
        self.crab.isready()
        p = self.crab.send("play", movetime=300)
        r = self.crab.send("isready")
        self.assertEqual(next(self.crab.replies(r))["type"], "readyok")
        turns = [m for m in self.crab.replies(p, allow=("turn-failed",)) if m["type"] == "turn"]
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["id"], p)

    def test_an_unsendable_value_leaves_nothing_pending(self):
        # A value JSON cannot carry raises before anything is registered or
        # sent, so the next request is answered as usual.
        self.crab.position(cgp=cgp(MIDGAME))
        with self.assertRaises(TypeError):
            self.crab.send("go", iterations=object())
        with self.assertRaises(ValueError):
            self.crab.send("go", stopcondition=float("nan"))
        self.assertEqual(self.crab.isready()["type"], "readyok")
        self.assertTrue(self.crab.unrouted.empty())

    def test_a_supplied_id_is_refused(self):
        with self.assertRaises(ValueError):
            self.crab.send("isready", id="usr")

    def test_recovers_after_a_timeout(self):
        self.crab.position(cgp=cgp(MIDGAME))
        self.crab.timeout = 0.05
        g = self.crab.send("go", iterations=100000)
        with self.assertRaises(TimeoutError):
            for m in self.crab.replies(g):
                if m["type"] == "bestmove":
                    break
        self.crab.timeout = 60
        self.crab.stop()
        self.assertEqual(self.crab.isready()["type"], "readyok")


class Failures(unittest.TestCase):
    """Against a fake child (fixtures/fake_crab.py): startup failures kill
    and reap it; transport failures reach the caller; close always ends."""

    def fake(self, mode: str, timeout: float = 5.0):
        import tempfile
        d = tempfile.mkdtemp(prefix="crab-fake-")
        self.addCleanup(__import__("shutil").rmtree, d, True)
        pidfile = os.path.join(d, "pid")
        cmd = [sys.executable, str(Path(__file__).with_name("fixtures") / "fake_crab.py"), mode, pidfile]
        return cmd, pidfile, timeout

    def pid(self, pidfile: str) -> int:
        import time
        for _ in range(100):
            text = Path(pidfile).read_text() if os.path.exists(pidfile) else ""
            if text:
                return int(text)
            time.sleep(0.05)
        self.fail("the fake child never started")

    def test_silent_startup_times_out_and_reaps(self):
        cmd, pidfile, _ = self.fake("silent")
        # Long enough for the fake child to start and write its pid on a
        # loaded machine (Python's own startup can take a second at Idle).
        with self.assertRaises(TimeoutError):
            Crab(exe=cmd, timeout=3.0)
        self.assertFalse(alive(self.pid(pidfile)))

    def test_bad_hello_reaps(self):
        cmd, pidfile, _ = self.fake("badhello")
        with self.assertRaises(RuntimeError):
            Crab(exe=cmd, timeout=5.0)
        self.assertFalse(alive(self.pid(pidfile)))

    def test_a_stop_reason_of_a_later_crab_is_kept(self):
        from unittest import mock
        with Crab(exe=crab_bin(), lexicon=LEXICON) as crab:
            crab.position(cgp=cgp(ENDGAME))
            real = crab.analyse(movetime=2000)
        self.assertIsInstance(real["stop"], str)
        for word in ["unsettled", "a-word-of-a-later-crab"]:
            with self.subTest(word=word):
                cmd, _, _ = self.fake("replay")
                with mock.patch.dict(os.environ, FAKE_CRAB_REPLY=json.dumps(dict(real, stop=word))):
                    with Crab(exe=cmd, timeout=30.0) as crab:
                        got = crab.analyse(movetime=1)
                        self.assertEqual((got["stop"], got["best"]), (word, real["best"]))
                        self.assertEqual(crab.isready()["type"], "readyok")

    def test_best_is_not_asked_of_a_crab_that_does_not_know_it(self):
        # The fake's hello has no version, and it never answers a `set`.
        cmd, _, _ = self.fake("deaf")
        with Crab(exe=cmd, timeout=30.0) as crab:
            self.assertEqual(crab.isready()["type"], "readyok")

    def test_malformed_output_and_bad_utf8_reach_the_caller(self):
        from crab_client import TransportError
        for mode in ["malformed", "badutf8"]:
            with self.subTest(mode=mode):
                cmd, pidfile, _ = self.fake(mode)
                c = Crab(exe=cmd, timeout=5.0)
                with self.assertRaises(TransportError):
                    c.isready()
                c.close()
                self.assertFalse(alive(self.pid(pidfile)))

    def test_stderr_flood_is_bounded(self):
        cmd, pidfile, _ = self.fake("flood")
        c = Crab(exe=cmd, timeout=30.0)
        self.assertEqual(c.isready()["type"], "readyok")
        self.assertLessEqual(len(c.stderr), 200)
        self.assertEqual(c.close(), 0)

    def test_close_does_not_block_when_crab_stops_reading(self):
        # A child that never reads its input: once the pipe is full every
        # write blocks. close() must still return promptly and reap it.
        import threading
        import time
        cmd, pidfile, _ = self.fake("noread")
        c = Crab(exe=cmd, timeout=5.0)
        big = "x" * 65536

        def flood():
            try:
                while True:
                    c.send("isready", pad=big)
            except Exception:
                pass

        threading.Thread(target=flood, daemon=True).start()
        time.sleep(1.5)  # long enough to fill any pipe buffer
        t = time.monotonic()
        c.close()
        self.assertLess(time.monotonic() - t, 10)
        self.assertFalse(alive(self.pid(pidfile)))

    def test_an_ignored_quit_is_killed(self):
        import time
        cmd, pidfile, _ = self.fake("deaf")
        c = Crab(exe=cmd, timeout=5.0)
        c.isready()
        t = time.monotonic()
        c.close()
        self.assertLess(time.monotonic() - t, 20)
        self.assertFalse(alive(self.pid(pidfile)))


if __name__ == "__main__":
    unittest.main()
