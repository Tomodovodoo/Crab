"""The `crab` command line: exit codes, flags and environment (docs/api/cli.md)."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from crabproc import LEXICON, MIDGAME, cgp, crab_bin, run

OK, RUNTIME, USAGE, DATA, WEIGHTS = 0, 1, 2, 3, 4

# A folder of this module's own, removed when it ends: a copy of crab with
# nothing beside it (no data/, no weights/), an empty home, and an empty
# working directory, so a run sees no word lists or weights by accident.
ISOLATED: tempfile.TemporaryDirectory | None = None


def setUpModule():
    global ISOLATED
    ISOLATED = tempfile.TemporaryDirectory(prefix="crab-cli-")
    root = Path(ISOLATED.name)
    for d in ["bin", "home", "work", "weights"]:
        (root / d).mkdir()
    shutil.copy2(crab_bin(), root / "bin" / Path(crab_bin()).name)


def tearDownModule():
    if ISOLATED is not None:
        ISOLATED.cleanup()


def isolated() -> dict:
    """run() arguments for the isolated copy: its binary and working folder."""
    root = Path(ISOLATED.name)
    return {"exe": str(root / "bin" / Path(crab_bin()).name), "cwd": str(root / "work")}


def data_pair(dirs: str, lexicon: str = LEXICON) -> tuple[Path, Path] | None:
    """The word graph and leaves crab loads from these data folders (cli.md,
    Word lists): the first folder holding both, each at its first layout."""
    # Folders are separated by ';' on every platform, as crab splits them.
    for d in filter(None, (x.strip() for x in dirs.split(";"))):
        root = Path(d)
        kwg = [root / "lexica" / "gaddag" / f"{lexicon}.kwg", root / "lexica" / f"{lexicon}.kwg"]
        klv = [root / "lexica" / f"{lexicon}.klv2", root / "lexica" / "gaddag" / f"{lexicon}.klv2",
               root / "strategy" / lexicon / "leaves.klv2"]
        k = next((p for p in kwg if p.is_file()), None)
        l = next((p for p in klv if p.is_file()), None)
        if k and l:
            return k, l
    return None


def no_data_env() -> dict:
    """An environment in which crab can find no word lists or weights."""
    empty = str(Path(ISOLATED.name) / "home")
    return {"CRAB_DATA": empty, "APPDATA": empty, "LOCALAPPDATA": empty, "XDG_CONFIG_HOME": empty,
            "XDG_DATA_HOME": empty, "XDG_CACHE_HOME": empty, "HOME": empty, "USERPROFILE": empty,
            "PATH": os.environ.get("SystemRoot", ""),
            # Explicit word-list and weights paths from the shell would
            # bypass the search.
            "CRAB_KWG": None, "CRAB_KLV": None, "CRAB_SPATIAL_LEAF_MODEL": None,
            "CRAB_WEIGHTS_DIR": str(Path(ISOLATED.name) / "weights"), "CRAB_OFFLINE": "1"}


class ExitCodes(unittest.TestCase):
    def test_version(self):
        r = run("--version")
        self.assertEqual(r.returncode, OK)
        self.assertRegex(r.stdout, r"^crab \S+")

    def test_help(self):
        r = run("--help")
        self.assertEqual(r.returncode, OK)
        self.assertIn("siu", r.stdout)

    def test_version_and_help_aliases(self):
        # cli.md: version and help have their aliases; -V is not one.
        for args, code in [(("version",), OK), (("-h",), OK), (("help",), OK), (("-V",), USAGE)]:
            with self.subTest(args=args):
                self.assertEqual(run(*args).returncode, code)

    def test_an_unknown_command_is_a_usage_error(self):
        # cli.md: under the name crab; a research build takes it for one of its own.
        r = run("no-such-mode")
        self.assertEqual(r.returncode, USAGE, r.stderr)
        self.assertIn("crab help", r.stderr)

    def test_repl_on_a_pipe_reads_its_first_line(self):
        r = run("repl", stdin="siu\nquit\n")
        self.assertEqual(r.returncode, OK, r.stderr)
        self.assertIn("id protocol siu 0.3", r.stdout.splitlines())

    def test_engine_full_names(self):
        for name in ["crab-deep-v2", "v2"]:
            with self.subTest(name=name):
                self.assertEqual(run("siu", "--engine", name, stdin="siu\nquit\n").returncode, OK)

    def test_unknown_flag_is_usage(self):
        for args in [("json", "--no-such-flag"), ("siu", "--bogus", "1"), ("repl", "--lexicon")]:
            with self.subTest(args=args):
                r = run(*args, stdin="")
                self.assertEqual(r.returncode, USAGE, r.stderr)
                self.assertRegex(r.stderr, r"^crab: error: ")

    def test_bad_flag_value_is_usage(self):
        for args in [("json", "--threads", "0"), ("json", "--threads", "many"), ("json", "--rack-model", "psychic"),
                     ("json", "--engine", "deep-blue")]:
            with self.subTest(args=args):
                self.assertEqual(run(*args, stdin="").returncode, USAGE)

    def test_analyze_rejects_unknown_flags(self):
        r = run("analyze", "--cgp", cgp(MIDGAME), "--movetimes", "100")
        self.assertEqual(r.returncode, USAGE, r.stderr)

    def test_opponent_pins(self):
        # cli.md, Opponent tiles: a bad tile string is usage before any data
        # loads; pins that do not fit the position are a runtime error.
        for args in [("--opp-kept", "1"), ("--opp-known", "AAAAAAAA")]:
            with self.subTest(args=args):
                r = run("analyze", "--cgp", cgp(MIDGAME), "--movetime", "100", *args, env=no_data_env(), **isolated())
                self.assertEqual(r.returncode, USAGE, r.stderr)
                self.assertNotIn("data-not-found", r.stderr)
        r = run("analyze", "--cgp", cgp(MIDGAME) + " -lm 12C.TOONS 45", "--movetime", "100", "--opp-kept", "AAA")
        self.assertEqual(r.returncode, RUNTIME, r.stderr)
        self.assertIn("bad-position opponent-pins: 3 kept tiles pinned (AAA), but the opponent kept at most 2 through "
                      "their last move", r.stderr)

    def test_data_not_found_at_startup(self):
        r = run("analyze", "--cgp", cgp(MIDGAME), "--movetime", "100", env=no_data_env(), **isolated())
        self.assertEqual(r.returncode, DATA, r.stderr)
        self.assertIn("data-not-found", r.stderr)
        self.assertEqual(r.stdout, "")

    def test_bot_loads_its_lexicon_before_its_first_row(self):
        r = run("bot", "--lexicon", LEXICON, stdin="", env=no_data_env(), **isolated())
        self.assertEqual(r.returncode, DATA, r.stderr)
        self.assertIn("data-not-found", r.stderr)

    def test_word_lists_named_directly_need_both_stems(self):
        # cli.md, Word lists: CRAB_KWG with CRAB_KLV, both named for the
        # lexicon, come after --data and before CRAB_DATA.
        found = data_pair(os.environ.get("CRAB_DATA", ""))
        self.assertIsNotNone(found, "no complete word-list pair in CRAB_DATA")
        # Copied under the lexicon's stems: Macondo's leaves are
        # strategy/<LEX>/leaves.klv2.
        work = Path(ISOLATED.name) / "work"
        kwg, klv, other = work / f"{LEXICON}.kwg", work / f"{LEXICON}.klv2", work / "OTHER.klv2"
        shutil.copy2(found[0], kwg)
        shutil.copy2(found[1], klv)
        shutil.copy2(found[1], other)
        args = ("analyze", "--cgp", cgp(MIDGAME), "--worlds", "2", "--movetime", "2000")
        r = run(*args, env=dict(no_data_env(), CRAB_KWG=str(kwg), CRAB_KLV=str(klv)), **isolated())
        self.assertEqual(r.returncode, OK, r.stderr)
        r = run(*args, env=dict(no_data_env(), CRAB_KWG=str(kwg), CRAB_KLV=str(other)), **isolated())
        self.assertEqual(r.returncode, DATA, r.stderr)

    def test_json_loads_data_lazily(self):
        # hello first, then data-not-found as an error line; the session goes on.
        stdin = json.dumps({"cmd": "position", "cgp": cgp(MIDGAME)}) + "\n" + '{"cmd":"isready"}\n{"cmd":"quit"}\n'
        r = run("json", "--lexicon", LEXICON, stdin=stdin, env=no_data_env(), **isolated())
        self.assertEqual(r.returncode, OK, r.stderr)
        msgs = [json.loads(l) for l in r.stdout.splitlines() if l.strip()]
        self.assertEqual([m["type"] for m in msgs], ["hello", "error", "readyok"])
        self.assertEqual(msgs[1]["code"], "data-not-found")

    def test_usage_is_checked_before_data(self):
        r = run("analyze", "--cgp", cgp(MIDGAME), "--movetimes", "100", env=no_data_env(), **isolated())
        self.assertEqual(r.returncode, USAGE, r.stderr)

    def test_siu_loads_data_lazily(self):
        # SIU reports missing data as a protocol error and stays up.
        r = run("siu", stdin=f"siu\nposition cgp {cgp(MIDGAME)}\nisready\nquit\n", env=no_data_env(), **isolated())
        self.assertEqual(r.returncode, OK, r.stderr)
        self.assertIn("info string error data-not-found", r.stdout)
        self.assertTrue(r.stdout.rstrip().endswith("readyok"))

    def test_weights_unavailable(self):
        # Interactive modes fall back to crab-deep-v2 on the CPU when the
        # hybrid's weights are missing; an explicitly named weights file
        # that is missing is a weights error (exit 4).
        # The word lists stay findable (CRAB_DATA); no weights anywhere: an
        # empty store and user cache, nothing beside the isolated binary.
        empty = str(Path(ISOLATED.name) / "weights")
        cache = str(Path(ISOLATED.name) / "home")
        env = {"CRAB_OFFLINE": "1", "CRAB_WEIGHTS_DIR": empty, "CRAB_SPATIAL_LEAF_MODEL": None,
               "LOCALAPPDATA": cache, "XDG_CACHE_HOME": cache}
        r = run("analyze", "--engine", "hybrid", "--cgp", cgp(MIDGAME), "--movetime", "1000", env=env, **isolated())
        self.assertEqual(r.returncode, OK, r.stderr)
        self.assertIn("playing crab-deep-v2 on the CPU instead", r.stderr)
        env = dict(env, CRAB_SPATIAL_LEAF_MODEL=os.path.join(empty, "missing.bin"))
        r = run("analyze", "--engine", "hybrid", "--cgp", cgp(MIDGAME), "--movetime", "100", env=env, **isolated())
        self.assertEqual(r.returncode, WEIGHTS, r.stderr)
        # --weights names the file as CRAB_SPATIAL_LEAF_MODEL does: exit 4
        # at startup, whatever the engine.
        env = dict(env, CRAB_SPATIAL_LEAF_MODEL=None)
        for engine in ["hybrid", "v2"]:
            with self.subTest(weights=engine):
                r = run("analyze", "--engine", engine, "--weights", os.path.join(empty, "missing.bin"),
                        "--cgp", cgp(MIDGAME), "--movetime", "100", env=env, **isolated())
                self.assertEqual(r.returncode, WEIGHTS, r.stderr)
                self.assertIn("x-crab-weights-unavailable --weights", r.stderr)

    def test_analyze_json_validates(self):
        from test_ndjson import OUTPUT
        r = run("analyze", "--cgp", cgp(MIDGAME), "--movetime", "800", "--json")
        self.assertEqual(r.returncode, OK, r.stderr)
        lines = [json.loads(l) for l in r.stdout.splitlines() if l.strip()]
        self.assertEqual(lines[-1]["type"], "bestmove")
        for m in lines:
            errs = list(OUTPUT.iter_errors(m))
            self.assertFalse(errs, errs[:1])

    def test_quit_and_eof_exit_zero(self):
        self.assertEqual(run("siu", stdin="siu\nquit\n").returncode, OK)
        self.assertEqual(run("siu", stdin="siu\n").returncode, OK)
        self.assertEqual(run("json", "--lexicon", LEXICON, stdin="").returncode, OK)

    def test_stderr_has_no_panic(self):
        r = run("siu", stdin="siu\nposition cgp \x00\ngo\nquit\n")
        self.assertNotIn("panicked", r.stderr)
        self.assertFalse(re.search(r"^thread '.*' panicked", r.stderr, re.M))


class Bot(unittest.TestCase):
    def test_a_row_takes_a_time_per_move_or_a_clock(self):
        # cli.md, Time: one reply a row, its clock before ARENA_END.
        rows = ["200", "time=5000,inc=100,basetime=5000,movetime=250", "time=-1", "inc=5", "soon"]
        r = run("bot", "--lexicon", LEXICON, stdin="".join(f"mc {t} 56 {cgp(MIDGAME)}\n" for t in rows))
        self.assertEqual(r.returncode, OK, r.stderr)
        self.assertIn("crab: ready: crab-deep-v2", r.stderr)
        replies = r.stdout.split("ARENA_END")[:-1]
        self.assertEqual(len(replies), len(rows), r.stdout)
        for reply, limit in zip(replies, [200, 250, 2]):
            clock = reply.strip().splitlines()[-1].split()
            self.assertEqual((clock[0], clock[3]), ("ARENA_CLOCK", "limit"), reply)
            self.assertLessEqual(int(clock[4]), limit)
        for reply in replies[3:]:
            self.assertIn("ERROR: expected TIME", reply)

    def test_history_past_the_end_is_not_played(self):
        # formats.md, Finished games: six scoreless turns, then a play in the
        # bot's history form. The bot refuses it and plays nothing.
        t24 = ("5PLEWS4C/9CHINTZ/3WEBBIER4A/9I1G2R/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/"
               "F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E3SOLDER4I AOV?/N 362/363 6")
        # The bot loads its word lists at startup, from --lexicon.
        r = run("bot", "--lexicon", LEXICON, stdin=f"mc 20 0 {cgp(t24)}|D3 .O|N\n")
        self.assertEqual(r.returncode, OK, r.stderr)
        lines = [l for l in r.stdout.splitlines() if l.strip()]
        self.assertTrue(any("game-over" in l for l in lines), r.stdout)
        self.assertFalse([l for l in lines if "game-over" not in l and l != "ARENA_END"], r.stdout)


if __name__ == "__main__":
    unittest.main()
