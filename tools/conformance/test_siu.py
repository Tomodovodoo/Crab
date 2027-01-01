"""Crab's SIU 0.3 behaviour, as docs/api/siu.md states it.

These checks add to the open-protocols suite (siu/conformance), which runs
separately. They cover what that suite leaves out and what hosts were found
to depend on: Macondo 1.0's handshake options and private go parameters,
endgame limits, stop latency, the x-crab- naming rule, `eq` semantics,
`also`, `ignored` notices and seeds.

    CRAB_BIN=path/to/crab CRAB_DATA=path/to/data python -m unittest -v test_siu
"""
from __future__ import annotations

import os
import re
import time
import unittest

from crabproc import BAG1, BAG3, BAG7, ENDGAME, LEXICON, MIDGAME, OPENING, QUICK_END, QUICK_END_BEST, Crab, cgp

# Keys SIU 0.3 defines for each info kind (siu.md section 7). Crab's own
# keys must start with x-crab-.
SIU_KEYS = {
    "progress": {"time", "nodes", "nps", "iters", "wp", "eq", "best", "depth", "spread", "endgames", "points"},
    "sim": {"move", "score", "leave", "wp", "wpse", "eq", "eqse", "iters", "endgames", "endgamewp", "rollouttime",
            "pruned", "status", "rollouts", "time", "threads"},
    "gen": {"move", "score", "eq", "leave"},
    "endgame": {"depth", "move", "spread", "exact", "nodes", "time", "line", "rank"},
}
PLY_KEY = re.compile(r"^ply\d+(score|sd|bingo|iters|searched)$")
SIU_OPTIONS = {"datapath", "endgamehash", "lexicon", "letterdistribution", "leaves", "winpcttable",
               "challengerule", "variant", "threads", "model"}
# Options Macondo 1.0 sets on any engine it starts (shell, GUI, bot, Lambda).
MACONDO_OPTIONS = {"fullracks"}
MOVE = re.compile(r"^(pass|ex\.(\d|[A-Z?]+)(\.[A-Z?]*)?|phony\.\S+|([1-9]|1[0-5])[A-O]\.\S+|[A-O]([1-9]|1[0-5])\.\S+)$")


def info_fields(line: str) -> tuple[str, dict[str, str], list[str]]:
    """(kind, key/value pairs, trailing list) of an `info` line."""
    words = line.split()
    assert words[0] == "info", line
    kind, rest = words[1], words[2:]
    pairs, tail = {}, []
    i = 0
    while i < len(rest):
        if rest[i] == "line":
            tail = rest[i + 1:]
            break
        pairs[rest[i]] = rest[i + 1] if i + 1 < len(rest) else ""
        i += 2
    return kind, pairs, tail


def is_bestmove(line: str) -> bool:
    return line.startswith("bestmove ")


def ignored(lines: list[str]) -> set[str]:
    return {l.split()[3] for l in lines if l.startswith("info string ignored ") and len(l.split()) > 3}


class Session:
    """A crab SIU session after the handshake and a Macondo-style setup."""

    def __init__(self, macondo: bool = True, engine: str | None = None):
        self.e = Crab("siu")
        self.e.send("siu")
        self.handshake = self.e.read_until(lambda l: l == "siuok")
        if macondo:
            for name, value in [("Threads", "4"), ("EndgameHash", "256"), ("FullRacks", "true")]:
                self.e.send(f"setoption name {name} value {value}")
        if engine:
            self.e.send(f"setoption name X-Crab-Engine value {engine}")
        self.e.send(f"setoption name Lexicon value {LEXICON}")
        self.e.send("isready")
        self.setup = self.e.read_until(lambda l: l == "readyok")

    def position(self, position: str, moves: str = "") -> list[str]:
        self.e.send(f"position cgp {cgp(position)}" + (f" moves {moves}" if moves else ""))
        self.e.send("isready")
        return self.e.read_until(lambda l: l == "readyok", timeout=30)

    def go(self, args: str, timeout: float = 30) -> list[str]:
        self.e.send("go " + args)
        return self.e.read_until(lambda l: is_bestmove(l) or l.startswith("info string error"), timeout=timeout)

    def close(self):
        self.e.send("quit")
        try:
            self.e.close()
        finally:
            self.e.kill()
        assert not self.e.panicked(), self.e.stderr[-5:]


class Handshake(unittest.TestCase):
    def test_identity_and_capabilities(self):
        s = Session(macondo=False)
        lines = s.handshake
        self.assertTrue(any(re.fullmatch(r"id name Crab \S+", l) for l in lines), lines)
        self.assertIn("id protocol siu 0.3", lines)
        caps = next(l for l in lines if l.startswith("capability ")).split()[1:]
        for cap in ["gen", "sim", "infer", "endgame", "peg", "auto", "stream", "stop", "seed", "top"]:
            self.assertIn(cap, caps)
        s.close()

    def test_option_names_are_siu_macondo_or_x_crab(self):
        s = Session(macondo=False)
        names = [re.match(r"option name (.+?) type ", l).group(1) for l in s.handshake if l.startswith("option ")]
        for n in names:
            low = n.lower()
            self.assertTrue(low in SIU_OPTIONS or low in MACONDO_OPTIONS or low.startswith("x-crab-"), n)
        self.assertIn("FullRacks", names)
        s.close()

    def test_macondo_handshake_has_no_error(self):
        # Exactly what Macondo 1.0's shell and GUI send (shell/engine.go, gui/engine.go).
        s = Session(macondo=True)
        self.assertFalse([l for l in s.setup if "error" in l], s.setup)
        s.close()

    def test_macondo_bot_and_web_options_have_no_error(self):
        s = Session(macondo=False)
        for name, value in [("WordMaps", "false"), ("RackTables", "false"), ("WordMapBudgetMB", "64"),
                            ("FullRacks", "true"), ("KWGPathPrefix", "")]:
            s.e.send(f"setoption name {name} value {value}")
        s.e.send("isready")
        got = s.e.read_until(lambda l: l == "readyok")
        self.assertFalse([l for l in got if "error" in l], got)
        s.close()

    def test_option_values_as_documented(self):
        # siu.md, Options: EndgameHash takes any value, FullRacks its
        # spellings, and Macondo's other options are named ignored.
        s = Session(macondo=False)
        sent = [("EndgameHash", "bogus", "ignored option endgamehash")]
        sent += [("FullRacks", v, None) for v in ["1", "on", "yes", "TRUE"]]
        sent += [("FullRacks", v, "ignored option fullracks") for v in ["0", "off", "no"]]
        sent += [(n, "1", f"ignored option {n.lower()}") for n in ["WordMapMaxMB", "PreEndgameTable", "ModelVersion",
                 "TritonURL", "TritonCompression", "OnnxRuntimeLib", "OnnxThreads", "ZobristFile", "Colour"]]
        for name, value, note in sent:
            with self.subTest(option=name, value=value):
                s.e.send(f"setoption name {name} value {value}")
                s.e.send("isready")
                got = s.e.read_until(lambda l: l == "readyok")[:-1]
                self.assertEqual(got, [f"info string {note}"] if note else [], got)
        s.e.send("setoption name FullRacks value maybe")
        s.e.send("isready")
        self.assertTrue(s.e.read_until(lambda l: l == "readyok")[0].startswith("info string error bad-option fullracks"))
        s.close()

    def test_rack_model_grammar(self):
        # siu.md, Options: T is a plain decimal; anything else is bad-option
        # and leaves the setting unchanged.
        s = Session(macondo=False)
        s.e.send("setoption name X-Crab-RackModel value bayesian:.5")
        for bad in ["1e2", "bayesian:1e2", "bayesian:+3", "bayesian:3.", "bayesian:", "bayesian:0"]:
            s.e.send(f"setoption name X-Crab-RackModel value {bad}")
        s.e.send("isready")
        got = s.e.read_until(lambda l: l == "readyok")
        self.assertEqual(len([l for l in got if l.startswith("info string error bad-option")]), 6, got)
        # Provenance names what dealt the tiles: the read needs a last move.
        for position, model in [(PINNED, "bayesian:0.5"), (MIDGAME, "uniform")]:
            s.position(position)
            got = s.go("gen top 1")
            prov = next(l for l in got if l.startswith("info string provenance "))
            self.assertIn(f"x-crab-rackmodel={model}", prov.split())
        s.close()

    def test_the_engine_is_said_when_it_is_used(self):
        # siu.md, Options: one line on stderr says what `best` is, and none
        # where the program names an engine.
        for engine, lines in [("best", 1), ("crab-deep-v2", 0)]:
            with self.subTest(engine=engine):
                s = Session(macondo=False, engine=engine)
                s.position(PINNED)
                self.assertTrue(is_bestmove(s.go("auto movetime 300")[-1]))
                s.close()
                said = [l for l in s.e.stderr if l.startswith("crab: the engine is ")]
                self.assertEqual(len(said), lines, s.e.stderr)

    def test_unknown_option_is_bad_option(self):
        s = Session(macondo=False)
        s.e.send("setoption name NoSuchOption value 1")
        s.e.send("isready")
        got = s.e.read_until(lambda l: l == "readyok")
        self.assertTrue(any(l.startswith("info string error bad-option") for l in got), got)
        s.close()

    def test_ucgi_is_not_a_command(self):
        s = Session(macondo=False)
        s.e.send("ucgi")
        s.e.send("isready")
        got = s.e.read_until(lambda l: l == "readyok")
        self.assertTrue(any(l.startswith("info string error unknown-command") for l in got), got)
        s.close()


class Searches(unittest.TestCase):
    def setUp(self):
        self.s = Session()

    def tearDown(self):
        self.s.close()

    def test_go_before_position_is_refused(self):
        got = self.s.go("gen top 1", timeout=10)
        self.assertTrue(got[-1].startswith("info string error no-position"), got)
        self.assertFalse(self.s.e.quiet(0.5))

    def test_gen_lines_all_carry_eq_also_included(self):
        self.s.position(MIDGAME)
        # The worst-ranked of a wider list, added with `also`.
        wide = self.s.go("gen top 40")
        extra = [info_fields(l)[1]["move"] for l in wide if l.startswith("info gen ")][-1]
        got = self.s.go(f"gen top 2 also {extra}")
        gens = [info_fields(l)[1] for l in got if l.startswith("info gen ")]
        self.assertEqual(len(gens), 3, got)
        self.assertEqual(gens[-1]["move"], extra)
        for g in gens:
            self.assertIn("eq", g)
            float(g["eq"])
            self.assertTrue(MOVE.match(g["move"]), g)

    def test_provenance_before_first_result_with_prefixed_keys(self):
        self.s.position(MIDGAME)
        got = self.s.go("sim iterations 100 top 2")
        first_result = next(i for i, l in enumerate(got) if l.startswith(("info sim", "info progress", "bestmove")))
        prov = [i for i, l in enumerate(got) if l.startswith("info string provenance ")]
        self.assertTrue(prov and prov[0] < first_result, got[:5])
        keys = dict(kv.split("=", 1) for kv in got[prov[0]].split()[3:])
        self.assertTrue(keys["engine"].startswith("Crab/"))
        self.assertEqual(keys["lexicon"], LEXICON)
        for k in keys:
            self.assertTrue(k in {"engine", "leaves", "winpct", "lexicon", "model"} or k.startswith("x-crab-"), k)

    def test_info_keys_are_siu_or_x_crab(self):
        self.s.position(MIDGAME)
        got = self.s.go("sim iterations 200 top 3")
        self.assertTrue(any(l.startswith("info sim move ") for l in got), got[-3:])
        for l in got:
            if not l.startswith("info ") or l.startswith("info string"):
                continue
            kind, pairs, _ = info_fields(l)
            self.assertTrue(kind in SIU_KEYS or kind.startswith("x-crab-"), l)
            for k in pairs:
                self.assertTrue(k in SIU_KEYS.get(kind, set()) or PLY_KEY.match(k) or k.startswith("x-crab-"),
                                f"{k} in {l}")

    def test_x_crab_interval(self):
        self.s.position(MIDGAME)
        got = self.s.go("sim movetime 1200 top 1 x-crab-interval 100")
        self.assertTrue(is_bestmove(got[-1]), got[-3:])
        self.assertGreaterEqual(len([l for l in got if l.startswith("info progress ")]), 5)

    def test_eq_is_spread_gain(self):
        # MIDGAME: the mover trails 63 to 156. eq is the spread gained from
        # now (Macondo's sim equity); x-crab-spread the final spread.
        self.s.position(MIDGAME)
        got = self.s.go("sim iterations 300 top 3")
        sims = [info_fields(l)[1] for l in got if l.startswith("info sim move ")]
        self.assertTrue(sims)
        for p in sims[-3:]:
            eq, final = float(p["eq"]), float(p["x-crab-spread"])
            self.assertAlmostEqual(final - eq, 63 - 156, delta=0.01, msg=p)
            self.assertGreater(eq, -60, p)

    def test_macondo_sim_parameters(self):
        # As Macondo's shell sends a sim (shell/sim.go), and the GUI's extras.
        self.s.position(MIDGAME)
        args = ("sim seed 5 top 3 depth 2 stopcondition 95 cap 150 leafbag 7 bestcap 0 cycle 1 "
                "leaves 0 useinference inferbudget 100 infertaucap 0.1 inferiterations 200")
        got = self.s.go(args, timeout=60)
        self.assertTrue(is_bestmove(got[-1]), got[-3:])
        for p in ["leafbag", "bestcap", "cycle", "infertaucap", "inferiterations"]:
            self.assertIn(p, ignored(got))

    def test_macondo_endgame_parameters_end_within_movetime(self):
        # Macondo's shell: `go endgame depth 6 movetime 10000 id`. It must end.
        self.s.position(ENDGAME)
        start = time.monotonic()
        got = self.s.go("endgame depth 6 movetime 2000 id", timeout=8)
        self.assertTrue(is_bestmove(got[-1]), got[-3:])
        self.assertLess(time.monotonic() - start, 4.0)
        self.assertIn("id", ignored(got))

    def test_endgame_exact_line(self):
        self.s.position(ENDGAME)
        got = self.s.go("endgame movetime 20000", timeout=30)
        finals = [info_fields(l) for l in got if l.startswith("info endgame ")]
        self.assertTrue(finals, got)
        _, pairs, line = finals[-1]
        self.assertIn(pairs["exact"], {"0", "1"})
        self.assertEqual(line[0], pairs["move"])
        self.assertEqual(got[-1], "bestmove " + pairs["move"])
        self.assertIn(pairs["x-crab-field"], {"all", "partial"})
        self.assertIn(pairs["x-crab-ranking"], {"proved", "partial"})
        if pairs["x-crab-ranking"] == "proved":
            self.assertEqual(pairs["x-crab-field"], "all")
            self.assertEqual(pairs["exact"], "1")
        # Macondo looks at every word, not every second one, and keeps what
        # follows the last `exact` or `depth`: the reason, which may be either
        # word, must come before both keys.
        words = [l for l in got if l.startswith("info endgame ")][-1].split(" line ")[0].split()
        after = [b for a, b in zip(words, words[1:]) if a == "exact"]
        self.assertEqual(after[-1], pairs["exact"], words)
        self.assertLess(words.index("x-crab-stop"), words.index("depth"), words)

    def test_no_worlds_at_an_empty_bag(self):
        self.s.position(ENDGAME)
        for args in ["endgame iterations 100", "endgame stopcondition 95", "auto iterations 100"]:
            got = self.s.go(args)
            self.assertTrue(got[-1].startswith("info string error bad-go"), (args, got))
            self.assertFalse([l for l in got if l.startswith("info string provenance")], got)

    def test_woogles_lambda_bot_turn(self):
        # Woogles' BestBot runs in Macondo's Lambda (cmd/lambda/zig.go), which
        # sends `go auto [inferbudget 0] [leafbag n] movetime <ms>`.
        self.s.position(MIDGAME)
        got = self.s.go("auto inferbudget 0 leafbag 7 movetime 1500", timeout=20)
        self.assertTrue(is_bestmove(got[-1]), got[-3:])
        self.assertTrue(MOVE.match(got[-1].split()[1]), got[-1])

    def reports(self, go, option=None):
        """The lines of a turn by kind: progress, moves, leaves, stages."""
        if option:
            self.s.e.send("setoption name " + option)
        got = self.s.go("auto movetime 1200 " + go, timeout=20)
        self.assertTrue(is_bestmove(got[-1]), got[-3:])
        # The protocol's own rules: who searches comes before any result, and
        # an info line is a kind and then pairs.
        who = [i for i, l in enumerate(got) if l.startswith("info string provenance ")]
        first = [i for i, l in enumerate(got) if l.startswith(("info sim ", "info infer "))]
        self.assertTrue(who and (not first or who[0] < first[0]), got)
        for l in got:
            if l.startswith("info ") and not l.startswith("info string "):
                keys = l.split()[2::2]
                self.assertTrue(len(l.split()) % 2 == 0 and all(re.match(r"[a-z][a-z0-9_-]*$", k) for k in keys), l)
        heads = ("info progress ", "info sim move ", "info infer leave ", "info x-crab-stage name ")
        return got, [[l for l in got if l.startswith(h)] for h in heads]

    def test_a_turn_reports_what_it_is_asked_for(self):
        self.s.position(MIDGAME)
        # By default the progress line alone.
        got, (progress, moves, leaves, stages) = self.reports("x-crab-interval 300")
        self.assertGreaterEqual(len(progress), 3, got)
        self.assertFalse(moves or leaves or stages, got)
        last = progress[-1].split()
        last = dict(zip(last[2::2], last[3::2]))
        self.assertEqual(last["best"], got[-1].split()[1], got)
        self.assertTrue(0 <= float(last["wp"]) <= 100, last)
        # `top` adds that many moves to each set; the last follows a status
        # line, where a reader of a sim looks for it.
        got, (progress, moves, leaves, stages) = self.reports("x-crab-interval 300 top 2")
        self.assertTrue(moves and not leaves and not stages, got)
        status = [i for i, l in enumerate(got) if l.startswith("info sim status ")]
        self.assertEqual(len(status), 1, got)
        final = [l.split() for l in got[status[0]:] if l.startswith("info sim move ")]
        self.assertEqual(len(final), 2, got)
        self.assertEqual(final[0][3], got[-1].split()[1], got)
        value = dict(zip(progress[-1].split()[2::2], progress[-1].split()[3::2]))["wp"]
        self.assertEqual(dict(zip(final[0][4::2], final[0][5::2]))["wp"], value, "one value for one move")
        size = 0
        for l in got:
            size = 0 if l.startswith("info progress ") else size + l.startswith("info sim move ")
            self.assertLessEqual(size, 2, got)
        # All of it, for one turn and for the session.
        got, (_, moves, _, stages) = self.reports("x-crab-info full")
        self.assertTrue(moves and stages, got)
        for m in moves:
            keys = dict(zip(m.split()[4::2], m.split()[5::2]))
            self.assertTrue(MOVE.match(m.split()[3]) and int(keys["iters"]) > 0 and keys["leave"], m)
        got, (_, moves, _, stages) = self.reports("", option="X-Crab-Info value full")
        self.assertTrue(moves and stages, got)
        # Nothing, each way to say so. A `top` it has no use for is said.
        got, kinds = self.reports("x-crab-info quiet top 3")
        self.assertFalse(any(kinds), got)
        self.assertIn("info string ignored top", got)
        got, kinds = self.reports("x-crab-interval 0")
        self.assertFalse(any(kinds), got)
        got, kinds = self.reports("", option="X-Crab-Interval value 0")
        self.assertFalse(any(kinds), got)
        # The names of 0.2.5.
        got, (_, moves, _, _) = self.reports("x-crab-live 100")
        self.assertTrue(moves, got)
        got, (_, moves, _, _) = self.reports("", option="X-Crab-Live value 1000")
        self.assertTrue(moves, got)
        self.s.e.send("setoption name X-Crab-Info value progress")
        self.s.e.send("go auto x-crab-info loud")
        self.assertTrue(self.s.e.read_until(lambda l: l.startswith("info string error bad-go x-crab-info"), timeout=5))

    def test_unknown_parameter_refuses_go(self):
        self.s.position(MIDGAME)
        got = self.s.go("sim bogus 3")
        self.assertTrue(got[-1].startswith("info string error bad-go bogus"), got)
        self.assertFalse([l for l in self.s.e.quiet(0.5) if is_bestmove(l)])

    def test_stop_ends_unlimited_sim_promptly_with_one_bestmove(self):
        self.s.position(MIDGAME)
        self.s.e.send("go sim top 1")
        time.sleep(1.0)
        self.s.e.send("isready")
        got = self.s.e.read_until(lambda l: l == "readyok", timeout=5)
        self.assertFalse([l for l in got if is_bestmove(l)], "isready must not end the search")
        self.s.e.send("position cgp " + cgp(OPENING))
        busy = self.s.e.read_until(lambda l: l.startswith("info string error busy"), timeout=5)[-1]
        self.assertEqual(busy, "info string error busy")
        t = time.monotonic()
        self.s.e.send("stop")
        got = self.s.e.read_until(is_bestmove, timeout=5)
        self.assertLess(time.monotonic() - t, 1.0)
        self.assertEqual(len([l for l in got + self.s.e.quiet(0.5) if is_bestmove(l)]), 1)

    def test_stop_ends_endgame_promptly(self):
        self.s.position(ENDGAME)
        self.s.e.send("go endgame")
        time.sleep(0.3)
        t = time.monotonic()
        self.s.e.send("stop")
        self.s.e.read_until(is_bestmove, timeout=5)
        self.assertLess(time.monotonic() - t, 1.0)

    def test_auto_says_its_mode_and_plays(self):
        # siu.md, Output: a game turn writes its mode first, then its provenance
        # before its results and bestmove. After `isready` the player is loaded,
        # so the turn is the player's own and not the still-loading fallback.
        # The position is a positive control that solves in milliseconds, so
        # the assertion holds on a loaded machine; static-fallback cases are
        # tested on short deadlines elsewhere.
        self.s.position(QUICK_END)
        got = self.s.go("auto movetime 3000", timeout=30)
        mode = next(i for i, l in enumerate(got) if l.startswith("info string mode "))
        prov = [i for i, l in enumerate(got) if l.startswith("info string provenance ")]
        self.assertEqual(len(prov), 1, got)
        self.assertLess(mode, prov[0])
        self.assertTrue(is_bestmove(got[-1]) and prov[0] < len(got) - 1, got)
        keys = dict(kv.split("=", 1) for kv in got[prov[0]].split()[3:])
        self.assertEqual(keys["x-crab-player"], "crab-deep-v2")
        self.assertFalse([l for l in got if "still loading" in l], got)
        self.assertEqual(got[-1], f"bestmove {QUICK_END_BEST}")

    def test_isready_before_position_loads_the_player(self):
        # siu.md, Loading: the session's isready (sent before any position)
        # read the lexicon and built the player, so a position and go sent
        # together find it loaded: the player answers, not the fallback.
        self.s.e.send("position cgp " + cgp(QUICK_END))
        got = self.s.go("auto movetime 3000", timeout=30)
        prov = next(l for l in got if l.startswith("info string provenance "))
        self.assertIn("x-crab-player=crab-deep-v2", prov.split(), got)
        self.assertEqual(got[-1], f"bestmove {QUICK_END_BEST}")

    def test_static_answers_are_named_static_fallback(self):
        # siu.md, auto: an answer that is only the best static move is named
        # static-fallback, and its trace gives the reason. Whichever way each
        # of these turns ends, name and trace must agree.
        reasons = ("the player was still loading at the deadline", "stopped before the player finished",
                   "the player ran past its deadline", "the turn failed")
        self.s.position(MIDGAME)
        turns = [self.s.go("auto movetime 1", timeout=10)]
        self.s.e.send("go auto movetime 5000")
        time.sleep(0.05)
        self.s.e.send("stop")
        turns.append(self.s.e.read_until(is_bestmove, timeout=10))
        for got in turns:
            prov = next(l for l in got if l.startswith("info string provenance "))
            player = dict(kv.split("=", 1) for kv in prov.split()[3:])["x-crab-player"]
            trace = next(l for l in got if l.startswith("info string trace "))[len("info string trace "):]
            self.assertIn(player, {"crab-deep-v2", "static-fallback"}, got)
            self.assertEqual(player == "static-fallback", trace.startswith(("the best static move", "the turn failed")), got)
            if player == "static-fallback":
                self.assertTrue(any(r in trace for r in reasons), trace)

    def clocked(self, args: str) -> dict:
        got = self.s.go("auto " + args, timeout=30)
        self.assertTrue(is_bestmove(got[-1]) and MOVE.match(got[-1].split()[1]), got)
        line = [l.split()[2:] for l in got if l.startswith("info x-crab-turn ")]
        self.assertEqual(len(line), 1, got)
        keys = dict(zip(line[0][::2], line[0][1::2]))
        self.assertEqual(list(keys), ["score", "grant", "limit", "time", "loading", "waiting", "stop"], got)
        return {k: v if k == "stop" else int(v) for k, v in keys.items()}

    def test_game_clock(self):
        # siu.md, Clocks and Clock report.
        self.s.position(MIDGAME)
        self.assertEqual(self.clocked("movetime 200")["limit"], 200)
        plain = self.clocked("x-crab-time 5000")
        self.assertTrue(0 < plain["grant"] <= plain["limit"] <= 5000, plain)
        richer = self.clocked("x-crab-time 5000 x-crab-inc 1000 x-crab-basetime 60000")
        self.assertGreater(richer["grant"], plain["grant"])
        self.assertEqual(self.clocked("x-crab-time 1500000 x-crab-inc 5000 movetime 150")["limit"], 150)
        for down in ["0", "-3000"]:
            self.assertLessEqual(self.clocked(f"x-crab-time {down}")["limit"], 2)
        for huge in ["18446744073709551616", "9" * 60]:
            capped = self.clocked(f"x-crab-time {huge} x-crab-inc {huge} movetime 50")
            self.assertEqual(capped["limit"], 50)

    def test_bad_clocks_refuse_the_go(self):
        self.s.position(MIDGAME)
        for args in ["auto x-crab-inc 5", "auto x-crab-basetime 5", "auto x-crab-time", "auto x-crab-time soon",
                     "auto x-crab-time 1.5", "auto x-crab-time 9 x-crab-inc -1", "auto movetime -1", "sim x-crab-time 900"]:
            got = self.s.go(args, timeout=10)
            self.assertTrue(got[-1].startswith("info string error bad-go"), (args, got))

    def test_stop_plays_the_best_so_far_and_frees_the_player(self):
        # siu.md, Partial answers: the stopped turn plays its search's leader,
        # and that search does not hold up the next turn. A turn may settle
        # before the stop comes, or a slow machine may have no leader yet:
        # then the next position is tried, in the second case with more time.
        wait, tried = 0.3, []
        for position in [MIDGAME, OPENING, *(OPENING.replace("AEINRST", rack) for rack in ["EEILNOR", "ACDEGIO", "AEELNRU"])]:
            self.s.position(position)
            self.s.e.send("go auto movetime 60000")
            time.sleep(wait)
            self.s.e.send("stop")
            got = self.s.e.read_until(is_bestmove, timeout=5)
            if any(l.startswith("info string trace stopped: the search's leader so far") for l in got):
                break
            tried.append(got)
            if got[-2].endswith(" stop stop"):
                wait *= 2
        else:
            self.fail(f"no turn was stopped with a leader: {tried}")
        self.assertTrue(got[-2].endswith(" stop stop"), got)
        after = self.clocked("movetime 3000")
        self.assertLess(after["waiting"], 2500, after)

    def test_turn_sent_without_isready_still_answers(self):
        # A `go` straight after `position` may find the player still loading:
        # the turn must still end, on time, with one legal bestmove.
        self.s.e.send("position cgp " + cgp(MIDGAME))
        t = time.monotonic()
        got = self.s.go("auto movetime 300", timeout=10)
        self.assertLess(time.monotonic() - t, 3.0)
        self.assertTrue(is_bestmove(got[-1]) and MOVE.match(got[-1].split()[1]), got)
        self.assertEqual(len([l for l in got if l.startswith("info string provenance ")]), 1, got)

    def test_same_seed_same_result(self):
        self.s.position(MIDGAME)
        runs = []
        for _ in range(2):
            got = self.s.go("sim iterations 150 top 3 seed 11 threads 1", timeout=60)
            status = max(i for i, l in enumerate(got) if l.startswith("info sim status "))
            runs.append([l for l in got[status + 1:] if l.startswith("info sim move ")])
        self.assertEqual(runs[0], runs[1])

    def test_partial_rack_gen_lists_known_tiles_and_searches_refuse(self):
        # siu.md, Partial racks. Macondo's desktop app (gui/game_test.go,
        # TestKnownMoves) sends three known tiles with a full bag and lists
        # the moves of those tiles alone.
        board = "15/15/15/15/15/15/15/6WIND5/15/15/15/15/15/15/15"
        self.s.e.send(f"position cgp {board} OOX/ 0/16 0 lex {LEXICON}; ld english;")
        self.s.e.send("isready")
        got = self.s.e.read_until(lambda l: l == "readyok")
        self.assertFalse([l for l in got if "error" in l], got)
        got = self.s.go("gen top 40")
        self.assertTrue(is_bestmove(got[-1]), got)
        moves = [info_fields(l)[1]["move"] for l in got if l.startswith("info gen ")]
        self.assertTrue(moves, got)
        for m in moves:
            if m == "pass":
                continue
            placed = m.split(".", 1)[1] if not m.startswith("ex.") else m[3:]
            placed = re.sub(r"\([^)]*\)", "", placed).upper()
            for t in set(placed):
                self.assertLessEqual(placed.count(t), "OOX".count(t), m)
        for args in ["sim iterations 20", "auto movetime 300"]:
            got = self.s.go(args)
            self.assertTrue(got[-1].startswith("info string error bad-position no-rack"), (args, got))
            self.assertFalse([l for l in self.s.e.quiet(0.5) if is_bestmove(l)], args)

    def test_partial_rack_at_bag_0_from_history_refuses_endgame(self):
        # siu.md, Partial racks. search42 game 0 turn 22 (bag 3), then
        # WEBBIE(R) draws the last three tiles and SOLDER replies: the mover
        # holds four tiles, so `rack.O` names only part of the rack, even
        # with the bag empty. A bare bag-0 CGP stays a whole rack.
        t22 = BAG3.replace("BBEEIOW/ ", "BBEEIOW/DELNORS ")
        self.s.e.send(f"position cgp {cgp(t22)} moves 3D.WEBBIE(R) 15E.SOLDER rack.O")
        self.s.e.send("isready")
        got = self.s.e.read_until(lambda l: l == "readyok")
        self.assertFalse([l for l in got if "error" in l], got)
        got = self.s.go("endgame movetime 1000")
        self.assertTrue(got[-1].startswith("info string error bad-position no-rack"), got)
        self.assertFalse([l for l in self.s.e.quiet(0.5) if is_bestmove(l)])
        # formats.md: the export carries the true size and reloads partial;
        # without the marker it is a bare bag-0 CGP, a whole rack.
        self.s.e.send("x-crab-cgp")
        exported = self.s.e.read_until(lambda l: "x-crab-rack-size" in l)[-1]
        self.assertTrue(exported.endswith(" -x-crab-rack-size 4"), exported)
        self.s.position(exported)
        got = self.s.go("endgame movetime 1000", timeout=20)
        self.assertTrue(got[-1].startswith("info string error bad-position no-rack"), got)
        self.s.position(exported[: -len(" -x-crab-rack-size 4")])
        got = self.s.go("endgame movetime 1000", timeout=20)
        self.assertTrue(is_bestmove(got[-1]), got[-3:])
        self.s.position(ENDGAME)
        got = self.s.go("endgame movetime 1000", timeout=20)
        self.assertTrue(is_bestmove(got[-1]), got[-3:])

    def test_rack_sizes_the_history_or_marker_cannot_hold_are_refused(self):
        # formats.md, Rack sizes: each of these is bad-position at `position`.
        t22 = BAG3.replace("BBEEIOW/ ", "BBEEIOW/DELNORS ")
        sized = ("5PLEWS4C/9CHINTZ/3WEBBIER4A/9I1G2R/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/"
                 "F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E3SOLDER4I O/N 362/363 0")
        bad = {
            "rack. over the history (five where four)": f"{cgp(t22)} moves 3D.WEBBIE(R) 15E.SOLDER rack.AOV?E",
            "marked rack over its size": cgp(sized.replace(" O/N ", " AOV?E/N ")) + " -x-crab-rack-size 4",
            "rack in move text over the history": cgp(BAG3) + " moves 3D.WEBBIE(R) 15E.SOLDER D3.(W)O.ANOV? pass",
            "size under seven with tiles in the bag": cgp(BAG3.replace("BBEEIOW/ ", "B/ ")) + " -x-crab-rack-size 1",
            "size the unseen tiles cannot hold": cgp(sized) + " -x-crab-rack-size 7",
        }
        for name, text in bad.items():
            with self.subTest(name):
                self.s.e.send(f"position cgp {text}")
                self.s.e.send("isready")
                got = self.s.e.read_until(lambda l: l == "readyok")
                self.assertTrue([l for l in got if l.startswith("info string error bad-position")], got)
                if name != "size under seven with tiles in the bag" and name != "size the unseen tiles cannot hold":
                    self.assertTrue([l for l in got if "rack-too-big" in l], (name, got))
        # The eighth check's case: B alone with three in the bag once listed
        # an illegal ex.B. Refused, it lists nothing and searches nothing.
        self.s.e.send("position cgp " + bad["size under seven with tiles in the bag"])
        got = self.s.go("gen top 60")
        self.assertFalse([l for l in got if "ex.B" in l or is_bestmove(l)], got)

    # siu.md, Errors: a finished game is `bad-position game-over: <why>`
    # (macondo-zig's form).
    GAME_OVER = "info string error bad-position game-over:"
    # search42 game 0 at an empty bag: A to move with AOV?, B holding N.
    T24 = ("5PLEWS4C/9CHINTZ/3WEBBIER4A/9I1G2R/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/"
           "F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E3SOLDER4I AOV?/N 362/363 0")

    def assert_game_over(self, args: str):
        got = self.s.go(args, timeout=20)
        self.assertTrue(got[-1].startswith(self.GAME_OVER), (args, got))
        self.assertFalse([l for l in got + self.s.e.quiet(0.3) if is_bestmove(l)], args)

    def test_game_over_after_going_out(self):
        # formats.md, Finished games: A goes out with 4A.ArVO. The position
        # loads; every mode refuses; the export marks it and reloads over.
        self.s.e.send(f"position cgp {cgp(self.T24)} -x-crab-rack-size 4 moves 4A.ArVO")
        self.s.e.send("isready")
        got = self.s.e.read_until(lambda l: l == "readyok")
        self.assertFalse([l for l in got if "error" in l], got)
        for args in ["gen top 5", "endgame movetime 300", "auto movetime 100"]:
            self.assert_game_over(args)
        self.s.e.send("x-crab-cgp")
        over = self.s.e.read_until(lambda l: "x-crab-opponent-rack-size" in l)[-1]
        self.assertTrue(over.endswith(" -x-crab-opponent-rack-size 0"), over)
        self.s.position(over)
        self.assert_game_over("gen top 5")
        # Bare, the same position is over by Macondo's convention (bag 0, the
        # mover holding every unseen tile), and exports with the marker.
        bare = over[: -len(" -x-crab-opponent-rack-size 0")]
        self.s.position(bare)
        self.assert_game_over("endgame movetime 300")
        self.s.e.send("x-crab-cgp")
        self.assertEqual(self.s.e.read_until(lambda l: "x-crab-opponent-rack-size" in l)[-1], over)
        # No turn after the end.
        self.s.e.send(f"position cgp {cgp(self.T24)} -x-crab-rack-size 4 moves 4A.ArVO pass")
        self.s.e.send("isready")
        got = self.s.e.read_until(lambda l: l == "readyok")
        self.assertTrue([l for l in got if l.startswith(self.GAME_OVER)], got)
        # A turn-loss flag on the move that goes out: still over there, and
        # no mover size 0 is written.
        self.s.e.send(f"position cgp {cgp(self.T24)} -x-crab-rack-size 4 moves 4A.ArVO.AOV?.0.1")
        self.s.e.send("x-crab-cgp")
        flagged = self.s.e.read_until(lambda l: "x-crab-opponent-rack-size" in l or l.startswith("info string error"))[-1]
        self.assertTrue(flagged.endswith(" -x-crab-opponent-rack-size 0"), flagged)
        self.assertNotIn("-x-crab-rack-size 0", flagged)
        self.assert_game_over("gen top 1")
        for bad in [over.replace("rack-size 0", "rack-size 1"), over + " -x-crab-opponent-rack-size 0"]:
            self.s.e.send(f"position cgp {cgp(bad)}")
            self.s.e.send("isready")
            got = self.s.e.read_until(lambda l: l == "readyok")
            self.assertTrue([l for l in got if l.startswith("info string error bad-position")], (bad, got))

    def test_game_over_after_six_scoreless_turns(self):
        # Four scoreless turns, then two passes: the sixth ends the game.
        self.s.e.send(f"position cgp {cgp(MIDGAME.replace(' 63/156 0', ' 63/156 4'))} moves pass pass")
        self.s.e.send("isready")
        got = self.s.e.read_until(lambda l: l == "readyok")
        self.assertFalse([l for l in got if "error" in l], got)
        for args in ["gen top 5", "sim iterations 20", "auto movetime 100"]:
            self.assert_game_over(args)
        self.s.position(MIDGAME.replace(" 63/156 0", " 63/156 6"))
        self.assert_game_over("gen top 1")
        # A seventh scoreless turn is a turn after the end.
        self.s.e.send(f"position cgp {cgp(MIDGAME.replace(' 63/156 0', ' 63/156 6'))} moves pass")
        self.s.e.send("isready")
        got = self.s.e.read_until(lambda l: l == "readyok")
        self.assertTrue([l for l in got if l.startswith(self.GAME_OVER)], got)

    def test_racks_over_seven_and_an_empty_rack_given_whole(self):
        # formats.md: a rack of eight is rack-too-big from every source; an
        # unknown rack given whole fixes its size.
        for text in [cgp(MIDGAME.replace("AENRTVY/", "AENRTVYU/")), cgp(MIDGAME) + " moves rack.AENRTVYU"]:
            with self.subTest(text=text[-40:]):
                self.s.e.send(f"position cgp {text}")
                self.s.e.send("isready")
                got = self.s.e.read_until(lambda l: l == "readyok")
                self.assertTrue([l for l in got if l.startswith("info string error bad-position rack-too-big")], got)
        unknown = self.T24.replace(" AOV?/N ", " /N ")
        self.s.e.send(f"position cgp {cgp(unknown)} moves rack.O")
        self.s.e.send("x-crab-cgp")
        got = self.s.e.read_until(lambda l: " O/N " in l or l.startswith("info string error"))
        self.assertTrue(got[-1].endswith(" -x-crab-rack-size 1"), got)

    def test_a_cgp_rack_fixes_the_size_for_rack(self):
        # formats.md, Rack sizes: after WEBBIE(R), SOLDER and a pass, B holds
        # N alone. The export carries the size; marked or bare, the CGP's
        # rack fixes it, so `rack.AN` is rack-too-big and the plain position
        # solves.
        t22 = BAG3.replace("BBEEIOW/ ", "BBEEIOW/DELNORS ")
        self.s.e.send(f"position cgp {cgp(t22)} moves 3D.WEBBIE(R) 15E.SOLDER pass")
        self.s.e.send("isready")
        self.s.e.read_until(lambda l: l == "readyok")
        self.s.e.send("x-crab-cgp")
        one = self.s.e.read_until(lambda l: " N/O " in l)[-1]
        self.assertTrue(one.endswith(" -x-crab-rack-size 1"), one)
        for text in [one, one[: -len(" -x-crab-rack-size 1")]]:
            with self.subTest(text=text[-30:]):
                self.s.e.send(f"position cgp {cgp(text)} moves rack.AN")
                self.s.e.send("isready")
                got = self.s.e.read_until(lambda l: l == "readyok")
                self.assertTrue([l for l in got if l.startswith("info string error bad-position rack-too-big")], got)
                self.s.position(text)
                got = self.s.go("endgame movetime 2000", timeout=20)
                self.assertTrue(is_bestmove(got[-1]), got[-3:])

    def test_markers_given_twice_and_opponent_tiles_beyond_the_size(self):
        five = ("5PLEWS4C/9CHINTZ/3WEBBIER4A/9I1G2R/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/"
                "F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E3SOLDER4I O/N 362/363 0")
        cases = {
            f"{five} -x-crab-rack-size 4 -x-crab-rack-size 1": "bad-position x-crab-rack-size given twice",
            f"{five} -x-crab-rack-size 4 -x-crab-rack-size 4": "bad-position x-crab-rack-size given twice",
            five.replace(" O/N ", " O/AN ") + " -x-crab-rack-size 4": "bad-position rack-too-big",
        }
        for text, want in cases.items():
            with self.subTest(want=want, text=text[-40:]):
                self.s.e.send(f"position cgp {cgp(text)}")
                self.s.e.send("isready")
                got = self.s.e.read_until(lambda l: l == "readyok")
                self.assertTrue([l for l in got if l.startswith(f"info string error {want}")], got)

    def test_who_analyses(self):
        # siu.md, Who analyses. With the hybrid selected, a request of less than
        # 400 ms goes to the classical analyser and says so; nothing here needs the
        # hybrid's weights, so it runs on any build.
        self.s.e.send("setoption name X-Crab-Engine value crab-deep-hybrid")
        self.s.position(MIDGAME)
        got = self.s.go("sim movetime 300 iterations 2 top 2", timeout=30)
        self.assertTrue(is_bestmove(got[-1]), got[-3:])
        self.assertIn("X-Crab-Engine", ignored(got))
        prov = next(l for l in got if l.startswith("info string provenance "))
        self.assertIn("x-crab-player=anytime-analysis", prov.split())
        self.assertNotIn("x-crab-search=", prov)
        self.s.e.send("setoption name X-Crab-Engine value crab-deep-v2")
        # go auto with iterations is an analysis, movetime or not.
        got = self.s.go("auto movetime 500 iterations 3", timeout=30)
        self.assertTrue([l for l in got if l.startswith("info sim status ")], got)
        self.assertFalse([l for l in got if l.startswith("info x-crab-turn ")], got)
        # SIU has no infinite.
        got = self.s.go("sim infinite", timeout=10)
        self.assertTrue(got[-1].startswith("info string error bad-go infinite"), got)

    def test_racknet_is_in_every_build(self):
        self.s.e.send("setoption name X-Crab-RackModel value racknet")
        self.s.position(PINNED)
        got = self.s.go("sim iterations 20 top 1", timeout=30)
        self.assertTrue(is_bestmove(got[-1]), got[-3:])
        prov = next(l for l in got if l.startswith("info string provenance "))
        self.assertIn("x-crab-rackmodel=racknet", prov.split())

    def test_endgame_counts_never_claim_more_than_was_proved(self):
        # siu.md: endgames counts searches within a node cap, proved those
        # that finished; a capped sample proves nothing about the ranking.
        self.s.position(BAG3)
        got = self.s.go("sim iterations 3 movetime 1500 top 2", timeout=30)
        sims = [info_fields(l)[1] for l in got if l.startswith("info sim move ")]
        self.assertTrue(sims, got)
        for f in sims:
            if "endgames" in f:
                self.assertLessEqual(int(f["x-crab-endgamesproved"]), int(f["endgames"]), f)

    def test_last_move_phony_in_cgp(self):
        # The GUI writes this after a play is challenged off.
        board = "15/5V9/4JO9/4AX9/4V10/4E10/2GALE9/3WINDY7/4N10/1DONATES7/15/15/15/15/15"
        self.s.e.send(f"position cgp {board} AAEINRU/ILT 148/55 1 -lex {LEXICON} -lm phony.4B.TIL(AX) 0")
        self.s.e.send("isready")
        got = self.s.e.read_until(lambda l: l == "readyok")
        self.assertFalse([l for l in got if "error" in l], got)

    def test_last_move_with_unmarked_through_tiles(self):
        # Macondo writes `lm H7.bIT 2` (the I was already on the board) for a
        # play read from a GCG in the spec's dialect. CGP's older form: the
        # position must still be accepted.
        board = "15/15/15/15/15/15/7b7/3RETAINS5/7T7/15/15/15/15/15/15"
        self.s.e.send(f"position cgp {board} ADEELNO/ 66/2 0 lex {LEXICON}; ld english; lm H7.bIT 2;")
        self.s.e.send("isready")
        got = self.s.e.read_until(lambda l: l == "readyok")
        self.assertFalse([l for l in got if "error" in l], got)
        got = self.s.go("gen top 1")
        self.assertTrue(is_bestmove(got[-1]), got)

    def test_debug_listing_and_parameter_notes(self):
        # siu.md: x-crab-gen writes eq; cutoff takes a value; cap is
        # ignored at an empty bag; rack. naming tiles the pool lacks is
        # bad-tiles.
        self.s.position(MIDGAME)
        self.s.e.send("x-crab-gen")
        got = self.s.e.read_until(lambda l: l.startswith("x-crab-genok"))
        self.assertRegex(got[0], r"^move \S+ score -?\d+ eq -?\d+\.\d{3}$")
        got = self.s.go("sim iterations 2 top 1 cutoff 5")
        self.assertIn("cutoff", ignored(got))
        self.assertTrue(is_bestmove(got[-1]), got[-3:])
        self.s.position(ENDGAME)
        got = self.s.go("endgame movetime 300 cap 50")
        self.assertIn("cap", ignored(got))
        self.s.e.send(f"position cgp {cgp(OPENING)} moves rack.QQ")
        self.s.e.send("isready")
        got = self.s.e.read_until(lambda l: l == "readyok")
        self.assertTrue(any(l.startswith("info string error bad-tiles") for l in got), got)

    def test_x_crab_cgp_is_the_bare_record(self):
        # formats.md, Writing: no -lex, no -lm.
        board = "15/15/15/15/15/15/15/3RETAINS5/15/15/15/15/15/15/15"
        self.s.e.send(f"position cgp {board} ADEELNO/ 0/66 0 -lex {LEXICON} -lm 8D.RETAINS 66")
        self.s.e.send("x-crab-cgp")
        line = self.s.e.read_until(lambda l: l.startswith(board) or l.startswith("info string error"))[-1]
        self.assertEqual(line, f"{board} ADEELNO/ 0/66 0")

    def test_moves_carry_a_rack_challenge_points_and_a_lost_turn(self):
        # formats.md, Moves: <coord>.<tiles>.<rack>.<points>.<turnloss>.
        empty = "/".join(["15"] * 15)
        for move, scores in [("8D.RETAINS.AEINRST.5", "0/71"), ("8D.RETAINS..5.1", "71/0")]:
            with self.subTest(move=move):
                self.s.e.send(f"position cgp {empty} AEINRST/ 0/0 0 -lex {LEXICON} moves {move}")
                self.s.e.send("x-crab-cgp")
                line = self.s.e.read_until(lambda l: "RETAINS" in l or l.startswith("info string error"))[-1]
                self.assertEqual(line.split()[2], scores, line)

    def test_depth_is_honoured_or_reported_ignored(self):
        # Same seed and worlds at depth 1 and 6: an honoured depth changes the
        # values; an unhonoured one must say `ignored depth`. Per-ply keys,
        # when present, must stop at the depth asked for.
        self.s.position(MIDGAME)
        runs = []
        for depth in [1, 6]:
            got = self.s.go(f"sim iterations 200 top 1 seed 3 threads 1 depth {depth}", timeout=60)
            if "depth" in ignored(got):
                return
            final = [info_fields(l)[1] for l in got if l.startswith("info sim move ")][-1]
            plies = {k for k in final if PLY_KEY.match(k)}
            if plies:
                self.assertIn(f"ply{depth}score", plies)
                self.assertNotIn(f"ply{depth + 1}score", plies)
            runs.append(float(final["eq"]))
        self.assertNotAlmostEqual(runs[0], runs[1], places=3)



def ply_stats(pairs: dict[str, str]) -> dict[int, dict[str, float]]:
    """{k: {score, sd, bingo, iters}} from an `info sim move` line's ply keys."""
    out: dict[int, dict[str, float]] = {}
    for key, value in pairs.items():
        m = re.match(r"^ply(\d+)(score|sd|bingo|iters)$", key)
        if m:
            out.setdefault(int(m[1]), {})[m[2]] = float(value)
    return out


class Results(unittest.TestCase):
    """Per-ply sim keys and the `result` queries after a sim (siu.md section 8)."""

    def setUp(self):
        self.s = Session()

    def tearDown(self):
        self.s.close()

    def result(self, args: str) -> list[str]:
        self.s.e.send("result " + args)
        got = self.s.e.read_until(lambda l: l == "resultok", timeout=30)
        return got[:-1]

    def sim(self, args: str = "sim iterations 300 top 3 seed 4") -> tuple[list[dict[str, str]], str]:
        self.s.position(MIDGAME)
        got = self.s.go(args, timeout=120)
        self.assertTrue(is_bestmove(got[-1]), got[-3:])
        status = [l for l in got if l.startswith("info sim status ")]
        final = got[got.index(status[-1]) + 1:-1]
        return [info_fields(l)[1] for l in final if l.startswith("info sim move ")], got[-1].split()[1]

    def test_handshake_lists_the_results(self):
        self.assertIn("results heatmap scores lanes followups tiles leave leaves leavetiles outcomes pegtiles", self.s.handshake)

    def test_no_result_before_a_search_and_after_position(self):
        self.s.position(MIDGAME)
        self.assertTrue(self.result("heatmap 10F.YEN 1")[0].startswith("info string error no-result"))
        self.assertTrue(self.result("tiles")[0].startswith("info string error no-result"))
        self.assertTrue(self.result("pegtiles x")[0].startswith("info string error no-result"))
        self.assertTrue(self.result("nosuchresult")[0].startswith("info string error unsupported-result"))
        moves, best = self.sim()
        self.assertTrue(self.result(f"heatmap {best} 1")[0].startswith("info heatmap "))
        self.s.position(MIDGAME)
        self.assertTrue(self.result(f"heatmap {best} 1")[0].startswith("info string error no-result"))

    def test_ply_keys(self):
        moves, _ = self.sim()
        for p in moves:
            plies = ply_stats(p)
            # Five replies at the midgame's six plies, all reached.
            self.assertEqual(sorted(plies), [1, 2, 3, 4, 5], p)
            self.assertEqual(plies[1]["iters"], float(p["iters"]), p)
            for k, st in plies.items():
                self.assertTrue(0 <= st["bingo"] <= 100 and st["sd"] >= 0, p)
                self.assertLessEqual(st["iters"], plies[1]["iters"], p)
            self.assertGreater(plies[1]["score"], 0, p)

    def test_results_agree_with_the_sim(self):
        moves, best = self.sim()
        top = next(p for p in moves if p["move"] == best)
        plies = ply_stats(top)
        for ply in (1, 2):
            n = int(plies[ply]["iters"])
            heat = self.result(f"heatmap {best} {ply}")
            self.assertEqual(len(heat), 1, heat)
            words = heat[0].split()
            self.assertEqual(words[:8], ["info", "heatmap", "move", best, "ply", str(ply), "total", str(n)], heat)
            counts = [int(c) for c in words[words.index("counts") + 1:]]
            self.assertEqual(len(counts), 225)
            self.assertTrue(all(0 <= c <= n for c in counts) and max(counts) > 0, heat)
            scores = self.result(f"scores {best} {ply}")[0].split()
            pairs = [tuple(map(int, c.split(":"))) for c in scores[scores.index("counts") + 1:]]
            self.assertEqual(sum(c for _, c in pairs), n, scores)
            self.assertEqual([sc for sc, _ in pairs], sorted({sc for sc, _ in pairs}))
            lanes = self.result(f"lanes {best} {ply}")
            summary = info_fields(lanes[-1])[1]
            self.assertTrue(lanes[-1].startswith("info lanes "), lanes)
            self.assertEqual(int(summary["total"]), n)
            self.assertEqual(int(summary["placements"]) + int(summary["single"]) + int(summary["scoreless"]), n)
            rows = [info_fields(l)[1] for l in lanes[:-1]]
            self.assertTrue(rows, lanes)
            self.assertEqual(sum(int(r["count"]) for r in rows), int(summary["placements"]))
            counts = [int(r["count"]) for r in rows]
            self.assertEqual(counts, sorted(counts, reverse=True))
            for r, line in zip(rows, lanes):
                self.assertRegex(line, r" lane ([1-9]|1[0-5]|[A-O]) ")
                self.assertRegex(r["best"], MOVE)
                self.assertLessEqual(float(r["meanscore"]), int(r["maxscore"]))
            follow = self.result(f"followups {best} {ply}")
            tail = info_fields(follow[-1])[1]
            self.assertTrue(follow[-1].startswith("info followups "), follow)
            rows = [info_fields(l)[1] for l in follow[:-1]]
            self.assertLessEqual(len(rows), 64)
            self.assertEqual(sum(int(r["count"]) for r in rows) + int(tail["other"]), int(tail["total"]))
            self.assertEqual(int(tail["total"]), n)
            counts = [int(r["count"]) for r in rows]
            self.assertEqual(counts, sorted(counts, reverse=True))
            for r in rows:
                self.assertRegex(r["reply"], MOVE)
                self.assertIn(r["bingo"], ("0", "1"))
        self.assertTrue(self.result(f"heatmap {best} 3")[0].startswith("info string error no-result"))
        # The opponent's racks, at the leader's worlds: seven tiles each.
        tiles = self.result("tiles")
        racks = int(info_fields(tiles[-1])[1]["racks"])
        self.assertEqual(racks, int(top["iters"]))
        rows = [info_fields(l)[1] for l in tiles[:-1]]
        self.assertEqual(sum(int(r["count"]) for r in rows), 7 * racks)
        for r in rows:
            self.assertTrue(0 < int(r["present"]) <= racks and int(r["count"]) >= int(r["present"]), r)

    def test_moves_not_simmed_are_refused(self):
        moves, best = self.sim("sim iterations 100 top 64 candidates 3 seed 4")
        simmed = {p["move"] for p in moves}
        self.s.e.send("go gen top 40")
        gen = self.s.e.read_until(is_bestmove)
        other = next(info_fields(l)[1]["move"] for l in gen if l.startswith("info gen move ")
                     and info_fields(l)[1]["move"] not in simmed)
        # A gen is a search: it replaced the sim's summary.
        self.assertTrue(self.result(f"heatmap {best} 1")[0].startswith("info string error no-result"))
        moves, best = self.sim("sim iterations 100 top 64 candidates 3 seed 4")
        self.assertTrue(self.result(f"heatmap {other} 1")[0].startswith("info string error bad-move"))
        self.assertTrue(self.result("heatmap 8Z.QQQ 1")[0].startswith("info string error bad-move"))
        self.assertTrue(self.result(f"heatmap {best} x")[0].startswith("info string error no-result"))

    def test_plies_end_where_the_bag_empties_even_with_depth(self):
        # With `depth`, a bag-3 rollout plays on past the
        # empty bag; its plies must still end at the move that empties it.
        # A candidate that empties the bag reaches no ply at all.
        self.s.position(BAG3)
        gen = self.s.go("gen top 60")
        moves = [info_fields(l)[1] for l in gen if l.startswith("info gen move ")]
        # The rack is seven tiles: a move placing three or more empties a
        # bag of three.
        emptying = [m["move"] for m in moves if 7 - len(m["leave"].replace("-", "")) >= 3]
        self.assertTrue(emptying, gen[-3:])
        cases = [emptying[0]] + (["3D.WEBBIE(R)"] if LEXICON == "NWL23" else [])
        for m in cases:
            with self.subTest(move=m):
                got = self.s.go(f"sim iterations 4 top 1 seed 4 depth 2 only {m}", timeout=60)
                self.assertTrue(is_bestmove(got[-1]), got[-3:])
                final = [info_fields(l)[1] for l in got if l.startswith("info sim move ")][-1]
                self.assertEqual(ply_stats(final), {}, final)
                self.assertTrue(self.result(f"scores {m} 1")[0].startswith("info string error no-result"))

    def test_results_survive_a_data_path_change(self):
        # A later DataPath (or Lexicon) change replaces the
        # engine's word lists; every query still answers from the sim kept.
        moves, best = self.sim("sim iterations 2 candidates 1 top 1 seed 7")
        self.s.e.send("setoption name DataPath value <empty>")
        scores = self.result(f"scores {best} 1")
        self.assertTrue(scores[0].startswith("info scores "), scores)
        self.assertTrue(self.result("tiles")[-1].startswith("info tiles racks 2"))
        self.s.position(MIDGAME)
        self.assertTrue(self.result("tiles")[0].startswith("info string error no-result"))

    def test_same_seed_same_summary_on_any_thread_count(self):
        answers = []
        for threads in (1, 3):
            moves, best = self.sim(f"sim iterations 200 top 3 seed 9 threads {threads}")
            answers.append(([{k: v for k, v in p.items() if PLY_KEY.match(k) or k == "move"} for p in moves],
                            self.result(f"heatmap {best} 2"), self.result(f"followups {best} 1"), self.result("tiles")))
        self.assertEqual(answers[0], answers[1])



# MIDGAME after the opponent's 12C TOONS for 45: they kept two tiles.
# MIDGAME after the opponent's TOONS: they kept 2 tiles and drew 5. Z is
# unseen, E six times and A six times; the board holds the one Q.
PINNED = f"{MIDGAME} -lm 12C.TOONS 45"
CONDITIONED = "info string x-crab-known-opponent-tiles conditioned: every world deals them to the opponent"


class OpponentPins(unittest.TestCase):
    """X-Crab-Opp-Kept, -Drawn and -Known (cli.md, Opponent tiles)."""

    def setUp(self):
        self.s = Session(macondo=False)

    def tearDown(self):
        self.s.close()

    def pin(self, which: str, tiles: str) -> list[str]:
        """The error lines of one pin."""
        self.s.e.send(f"setoption name X-Crab-Opp-{which} value {tiles}")
        self.s.e.send("isready")
        return [l for l in self.s.e.read_until(lambda l: l == "readyok") if l.startswith("info string error")]

    def shown(self, args: str = "sim iterations 30 top 1 seed 1") -> list[str]:
        got = self.s.go(args, timeout=120)
        self.assertTrue(is_bestmove(got[-1]), got[-3:])
        return [l for l in got if l.startswith("info string x-crab-opp-rack ") or l == CONDITIONED]

    def refused(self, which: str, tiles: str, why: str):
        errors = self.pin(which, tiles)
        self.assertEqual(len(errors), 1, errors)
        self.assertTrue(errors[0].startswith("info string error bad-position opponent-pins: " + why), errors)

    def test_declared(self):
        for which in ("Kept", "Drawn", "Known"):
            self.assertIn(f"option name X-Crab-Opp-{which} type string default <empty>", self.s.handshake)

    def test_a_pin_needs_a_position(self):
        errors = self.pin("Kept", "Z")
        self.assertEqual(len(errors), 1, errors)
        self.assertTrue(errors[0].startswith("info string error no-position"), errors)

    def test_kept_drawn_and_known_are_shown(self):
        self.s.position(PINNED)
        self.assertEqual(self.pin("Kept", "z") + self.pin("Drawn", "E"), [])
        self.assertEqual(self.shown(), [CONDITIONED, "info string x-crab-opp-rack 2 kept [Z + 1?], 5 drawn [E + 4?]"])
        self.assertEqual(self.pin("Known", "A"), [])
        self.assertEqual(self.shown()[-1], "info string x-crab-opp-rack 2 kept [Z + 1?], 5 drawn [E + 4?], known [A]")
        # `go gen` shows nothing.
        self.assertEqual(self.shown("gen top 1"), [])

    def test_pins_that_do_not_fit_are_refused_and_change_nothing(self):
        self.s.position(PINNED)
        self.refused("Kept", "AAA", "3 kept tiles pinned (AAA), but the opponent kept at most 2 through their last move")
        self.refused("Drawn", "EEEEEE", "6 drawn tiles pinned (EEEEEE), but the opponent drew at most 5 after their last move")
        self.refused("Known", "Q", "the pinned tiles Q are not all unseen (unseen: ")
        self.assertEqual(self.pin("Known", "AAAAA"), [])
        self.refused("Drawn", "EEE", "8 tiles pinned (AAAAAEEE), but the opponent holds 7")
        self.assertEqual(self.shown()[-1], "info string x-crab-opp-rack 2 kept [2?], 5 drawn [5?], known [AAAAA]")

    def test_a_pass_draws_nothing(self):
        self.s.position(f"{MIDGAME} -lm pass 0")
        self.refused("Drawn", "A", "1 drawn tiles pinned (A), but the opponent drew at most 0 after their last move")

    def test_with_no_last_move_kept_and_drawn_count_as_known(self):
        self.s.position(MIDGAME)
        self.assertEqual(self.pin("Kept", "Z"), [])
        self.assertEqual(self.shown()[-1],
                         "info string x-crab-opp-rack 7 tiles [Z + 6?] (no last move: kept and drawn tiles count as known)")

    def test_moves_start_from_the_cgp_without_pins(self):
        # `position … moves` parses a fresh CGP.
        self.s.position(PINNED)
        self.assertEqual(self.pin("Kept", "Z"), [])
        # The passer's rack may now be known; the pinned Z is not carried.
        self.s.position(PINNED, "pass rack.AEEIIOU")
        shown = [l for l in self.shown() if l.startswith("info string x-crab-opp-rack ")]
        self.assertFalse([l for l in shown if "Z" in l], shown)

    def test_infer_refuses_pinned_tiles_before_any_display(self):
        # No display, the refusal.
        self.s.position(PINNED)
        self.assertEqual(self.pin("Kept", "Z"), [])
        got = self.s.go("infer seed 1 top 1")
        self.assertTrue(got[-1].startswith("info string error cannot-infer opponent-tiles-known"), got[-3:])
        self.assertFalse([l for l in got if l.startswith("info string x-crab-opp-rack ") or l == CONDITIONED], got)

    def test_a_new_position_and_empty_clear_the_pins(self):
        self.s.position(MIDGAME)
        self.assertEqual(self.pin("Kept", "Z"), [])
        self.s.position(MIDGAME)
        self.assertEqual(self.shown(), [])
        self.assertEqual(self.pin("Known", "Z"), [])
        self.assertEqual(self.pin("Known", "<empty>"), [])
        self.assertEqual(self.shown(), [])


READ = f"{MIDGAME} -lex {LEXICON} -lm 12C.TOONS 45"
# An empty board, no rack known, and the opponent opens 8H OX (ZA in the
# open-protocols suite; ENABLE, the CI lexicon, lacks ZA).
OPENED = f"{'/'.join(['15'] * 15)} / 0/0 0 -lex {LEXICON} moves 8H.OX"


class Infer(unittest.TestCase):
    """`go infer` and the read's `result` queries (siu.md, Infer)."""

    def setUp(self):
        self.s = Session()

    def tearDown(self):
        self.s.close()

    def result(self, args: str) -> list[str]:
        self.s.e.send("result " + args)
        return self.s.e.read_until(lambda l: l == "resultok", timeout=30)[:-1]

    def read(self, args: str = "seed 3 top 5", position: str | None = READ) -> tuple[dict[str, str], list[dict[str, str]], list[str]]:
        if position is not None:
            self.s.e.send(f"position cgp {position}")
        self.s.e.send("isready")
        self.s.e.read_until(lambda l: l == "readyok", timeout=30)
        got = self.s.go("infer " + args, timeout=120)
        self.assertEqual(got[-1], "bestmove none", got[-3:])
        summary = next(info_fields(l)[1] for l in got if l.startswith("info infer leaves "))
        leaves = [dict(info_fields(l)[1], leave=l.split()[3]) for l in got if l.startswith("info infer leave ")]
        return summary, leaves, got

    def test_declared(self):
        caps = next(l for l in self.s.handshake if l.startswith("capability "))
        self.assertIn(" infer ", caps + " ")
        self.assertIn("results heatmap scores lanes followups tiles leave leaves leavetiles outcomes pegtiles", self.s.handshake)

    def test_nothing_to_read_is_refused_without_bestmove(self):
        self.s.position(OPENING)
        got = self.s.go("infer")
        self.assertTrue(got[-1].startswith("info string error cannot-infer no-last-move"), got)
        self.assertFalse(any(is_bestmove(l) for l in got))
        self.assertEqual(self.s.e.quiet(0.5), [])

    def test_a_read_and_its_lines(self):
        for model in ("bayesian", "racknet"):
            with self.subTest(model=model):
                summary, leaves, got = self.read(f"seed 3 top 5 x-crab-model {model}")
                self.assertTrue(got[0].startswith("info string provenance ") and "x-crab-rackmodel=" in got[0], got[0])
                self.assertEqual(summary["kept"], "2")
                self.assertTrue(summary["x-crab-model"].startswith(model), summary)
                self.assertGreater(int(summary["leaves"]), 0)
                self.assertEqual(len(leaves), min(5, int(summary["leaves"])))
                self.assertEqual([int(l["rank"]) for l in leaves], list(range(1, len(leaves) + 1)))
                probs = [float(l["prob"]) for l in leaves]
                self.assertEqual(probs, sorted(probs, reverse=True))
                for l in leaves:
                    self.assertEqual(len(l["leave"]), 2, l)
                    self.assertTrue(0 < float(l["prob"]) <= 1 and 0 < float(l["prior"]) <= 1, l)
                if model == "bayesian":
                    self.assertTrue(all("measured" in l and "likelihood" in l for l in leaves), leaves)
                    self.assertEqual(summary["x-crab-coverage-exact"], "0")
                else:
                    self.assertTrue(all("x-crab-proposal" in l for l in leaves), leaves)
                    self.assertEqual(summary["x-crab-coverage-exact"], "1")
                    self.assertLessEqual(float(summary["x-crab-coverage"]), 1 + 1e-9)

    def test_probabilities_sum_to_one_and_queries_agree(self):
        summary, leaves, _ = self.read()
        n = int(summary["leaves"])
        everything = self.result("leaves top 1000000")
        matched = info_fields(everything[-1])
        self.assertTrue(everything[-1].startswith("info infer matched "), everything[-1])
        self.assertEqual(int(everything[-1].split()[3]), n)
        self.assertAlmostEqual(float(matched[1]["prob"]), 1.0, delta=1e-6 + 5e-7 * n)
        self.assertAlmostEqual(sum(float(info_fields(l)[1]["prob"]) for l in everything[:-1]), 1.0, delta=1e-6 + 5e-7 * n)
        # contains: each line holds the tile; the matched mass is theirs.
        tile = leaves[0]["leave"][0]
        some = self.result(f"leaves contains {tile} top 3")
        self.assertLessEqual(len(some) - 1, 3)
        for l in some[:-1]:
            self.assertIn(tile, l.split()[3])
        self.assertLessEqual(float(info_fields(some[-1])[1]["prob"]), 1.0 + 1e-9)
        # A leave in the read and one they cannot have kept.
        both = self.result(f"leave {leaves[0]['leave']} QQQQ")
        self.assertEqual(len(both), 2)
        self.assertEqual(info_fields(both[0])[1]["rank"], "1")
        self.assertTrue(both[1].endswith("excluded impossible"), both[1])
        # Each tile's chance, and its expected count, which no chance exceeds.
        for l in self.result("leavetiles"):
            f = info_fields(l)[1]
            self.assertTrue(l.startswith("info infer leavetile "), l)
            self.assertTrue(0 < float(f["prob"]) <= 1 + 1e-9 and float(f["expected"]) >= float(f["prob"]) - 1e-9, l)
        # A search since, and the read is gone.
        self.s.go("gen")
        self.assertTrue(self.result("leavetiles")[0].startswith("info string error no-result"))

    def test_a_read_needs_no_rack_of_the_movers_own(self):
        # The open-protocols suite's read: an empty board, no rack known,
        # the opponent opens 8H OX. They kept five tiles; the mover's
        # unknown seven are part of the pool they drew from.
        summary, leaves, _ = self.read("seed 2 top 3", position=OPENED)
        self.assertEqual(summary["kept"], "5")
        self.assertTrue(leaves and all(len(l["leave"]) == 5 for l in leaves), leaves)

    def test_a_partial_or_unknown_mover_rack_keeps_the_last_move(self):
        # -lm stands whatever the mover's rack shows.
        for rack in ["", "AE"]:
            with self.subTest(rack=rack):
                summary, _, _ = self.read("seed 3 top 3", position=READ.replace("AENRTVY/", f"{rack}/"))
                self.assertEqual(summary["kept"], "2")

    def test_an_empty_bag_or_known_tiles_are_refused(self):
        # After a play that empties the bag (M5 WEB on
        # NWL23; here the first legal play of three tiles or more) the
        # opponent's rack is known; at bag 0 a pass leaves nothing to read.
        self.s.position(BAG3)
        self.s.e.send("x-crab-gen")
        listed = self.s.e.read_until(lambda l: l.startswith("x-crab-genok"))
        empties = next(m for m in (l.split()[1] for l in listed if l.startswith("move "))
                       if "." in m and len(re.sub(r"\(.*?\)", "", m.split(".", 1)[1])) >= 3)
        for position, code in [(f"{cgp(BAG3)} moves {empties}", "opponent-tiles-known"), (f"{cgp(ENDGAME)} -lm pass 0", "bag-empty")]:
            with self.subTest(code=code):
                self.s.e.send(f"position cgp {position}")
                got = self.s.go("infer")
                self.assertTrue(got[-1].startswith(f"info string error cannot-infer {code}"), got[-3:])
                self.assertEqual(self.s.e.quiet(0.3), [])

    def test_a_pass_reads_its_seven_tiles_unweighted(self):
        summary, leaves, _ = self.read("seed 3 top 3 x-crab-model bayesian", position=f"{cgp(MIDGAME)} -lm pass 0")
        self.assertEqual(summary["kept"], "7")
        self.assertTrue(leaves and all(l.get("x-crab-unweighted") == "1" for l in leaves), leaves)

    def test_a_sim_that_infers_answers_the_leave_queries(self):
        # After go sim useinference.
        self.s.e.send(f"position cgp {READ}")
        got = self.s.go("sim iterations 4 top 1 seed 5 useinference", timeout=60)
        self.assertTrue(is_bestmove(got[-1]), got[-3:])
        everything = self.result("leaves top 3")
        self.assertTrue(everything[-1].startswith("info infer matched "), everything)
        self.assertEqual(len(everything), 4)
        self.assertEqual(self.result("leaves top 3"), everything, "the same read on a second query")
        self.assertTrue(self.result("leavetiles")[0].startswith("info infer leavetile "))
        # A uniform sim has no read (bayesian is the default model).
        self.s.e.send("setoption name X-Crab-RackModel value uniform")
        self.s.go("sim iterations 4 top 1 seed 5")
        self.assertTrue(self.result("leaves")[0].startswith("info string error no-result"))

    def test_the_movers_rack_known_or_not_gives_the_same_likelihood(self):
        # The mover's hidden tiles are in the pool, not the
        # bag, so alternatives illegal at bag 3 stay illegal. Every leave
        # both reads list must have the same likelihood, whichever were
        # sampled.
        base = f"{cgp(BAG3.replace('BBEEIOW/', '/'))} moves 9M.(A)W"
        psi = []
        for rack in ["", " rack.DELNORS"]:
            with self.subTest(rack=rack):
                self.read("seed 1 threads 2 x-crab-model bayesian x-crab-draws 8192", position=base + rack)
                lines = self.result("leaves top 1000000")[:-1]
                self.assertTrue(all(" likelihood " in l for l in lines), lines[:3])
                psi.append({l.split()[3]: info_fields(l)[1]["likelihood"] for l in lines})
        common = set(psi[0]) & set(psi[1])
        self.assertGreater(len(common), 10, (len(psi[0]), len(psi[1])))
        self.assertEqual({k: psi[0][k] for k in common}, {k: psi[1][k] for k in common})

    def test_a_timed_read_ends_on_time_with_scored_leaves(self):
        # Blocks are drawn and scored whole, and the deadline
        # is checked between and inside them.
        cases = [(OPENED, "bayesian", 100), (f"{cgp(OPENING)} -lm pass 0", "racknet", 300)]
        for position, model, ms in cases:
            with self.subTest(model=model):
                self.s.e.send(f"position cgp {position}")
                self.s.e.send("isready")
                self.s.e.read_until(lambda l: l == "readyok", timeout=30)
                t = time.monotonic()
                got = self.s.go(f"infer seed 1 threads 1 x-crab-model {model} x-crab-draws 1000000 movetime {ms}", timeout=30)
                elapsed = time.monotonic() - t
                self.assertEqual(got[-1], "bestmove none", got[-3:])
                self.assertLess(elapsed, ms / 1000 + 0.4, f"{elapsed:.3f} s")
                self.assertIn("info infer status movetime", got)
                summary = next(info_fields(l)[1] for l in got if l.startswith("info infer leaves "))
                self.assertGreater(int(summary["leaves"]), 0, summary)
                self.assertLess(int(summary["x-crab-draws"]), 1000000)
                if summary["x-crab-coverage-exact"] == "0":
                    self.assertEqual(int(summary["x-crab-scored"]), int(summary["leaves"]) + int(summary["x-crab-ruledout"]))
                    self.assertGreaterEqual(float(summary["x-crab-coverage-raw"]), 0)
                    self.assertLessEqual(float(summary["x-crab-coverage"]), 1)
                # Every leave a completed draw landed on is listed.
                first = next(l for l in got if l.startswith("info infer leave ")).split()[3]
                self.assertIn(" rank 1 ", self.result(f"leave {first}")[0])

    def test_a_long_listing_keeps_the_time_bound(self):
        # `top` past the deadline or a stop cuts the
        # listing, not the clock; result leaves still has the whole read.
        # A read that outlasts both (five kept tiles, one thread), so each
        # lands while it runs and the listing stops at its first check.
        for args, stop_at in [("movetime 1000", None), ("", 1.0)]:
            with self.subTest(args=args or "stop"):
                self.s.e.send(f"position cgp {OPENED}")
                self.s.e.send("isready")
                self.s.e.read_until(lambda l: l == "readyok", timeout=30)
                t = time.monotonic()
                self.s.e.send(f"go infer seed 1 threads 1 x-crab-model bayesian x-crab-draws 1000000 top 1000000 {args}")
                if stop_at:
                    time.sleep(stop_at)
                    self.s.e.send("stop")
                got = self.s.e.read_until(is_bestmove, timeout=60)
                self.assertLess(time.monotonic() - t, 1.0 + 0.5, got[-2:])
                self.assertEqual(got[-1], "bestmove none")
                summary = next(info_fields(l)[1] for l in got if l.startswith("info infer leaves "))
                listed = sum(l.startswith("info infer leave ") for l in got)
                if int(summary["leaves"]) > 1024:
                    self.assertEqual(listed, 1024)
                    self.assertTrue(any(l.startswith("info string x-crab-listing-cut 1024 of ") for l in got), got[-3:])
                everything = self.result("leaves top 1000000")
                self.assertEqual(int(everything[-1].split()[3]), int(summary["leaves"]))

    def test_same_seed_same_read(self):
        a = self.read("seed 8 top 20")[2]
        b = self.read("seed 8 top 20")[2]
        self.assertEqual(a, b)
        c = self.read("seed 9 top 20")[2]
        self.assertNotEqual(a, c)

    def test_macondo_parameters_are_named_ignored(self):
        # The desktop app's read (gui/infer.go, inferArgs).
        _, _, got = self.read("seed 5 top 3 keep 1 budget 200 threads 2 taucap 0 iterations 1 plays 1 plies 1 rounds 0")
        for p in ["budget", "taucap", "iterations", "plays", "plies", "rounds"]:
            self.assertIn(p, ignored(got))
        self.assertNotIn("keep", ignored(got))

    def test_stop_ends_a_long_read_with_its_status(self):
        # Five kept tiles from a near-full pool: many distinct leaves to
        # score, on one thread, so the read outlasts the stop.
        self.s.e.send(f"position cgp {OPENED}")
        self.s.e.send("go infer seed 1 threads 1 x-crab-model bayesian x-crab-draws 1000000")
        time.sleep(0.5)
        t = time.monotonic()
        self.s.e.send("stop")
        got = self.s.e.read_until(is_bestmove, timeout=10)
        self.assertLess(time.monotonic() - t, 3.0)
        self.assertIn("info infer status stopped", got)
        self.assertEqual(got[-1], "bestmove none")



class Peg(unittest.TestCase):
    """`go peg` and its `result` queries (siu.md, Peg)."""

    def setUp(self):
        self.s = Session()

    def tearDown(self):
        self.s.close()

    def result(self, args: str) -> list[str]:
        self.s.e.send("result " + args)
        return self.s.e.read_until(lambda l: l == "resultok", timeout=30)[:-1]

    def peg(self, position: str, args: str, timeout: float = 60) -> tuple[dict[str, str], list[dict[str, str]], list[str]]:
        self.s.position(position)
        got = self.s.go("peg " + args, timeout=timeout)
        self.assertTrue(is_bestmove(got[-1]), got[-3:])
        status = next(info_fields(l)[1] for l in got if l.startswith("info peg status "))
        moves = [info_fields(l)[1] for l in got if l.startswith("info peg move ")]
        self.check_status(status, moves)
        return status, moves, got

    def check_status(self, status: dict[str, str], moves: list[dict[str, str]]):
        # `done` only when the search ended on its own or
        # on its passes, after at least one; a move it set aside is cut
        # `bound` then, and only then. A clock or a stop cuts with `time`.
        done = status["status"] == "done"
        if done:
            self.assertGreaterEqual(int(status["depth"]), 1, status)
        else:
            self.assertIn(status["status"], ("movetime", "stopped"), status)
        for m in moves:
            if m.get("x-crab-cut") in ("bound", "time"):
                self.assertEqual(m["x-crab-cut"], "bound" if done else "time", (status, m))

    def check_counts(self, status: dict[str, str], moves: list[dict[str, str]]):
        population = int(status["x-crab-population"])
        valued = [m for m in moves if "cut" not in m]
        self.assertTrue(valued, moves)
        for m in valued:
            n = int(m["win"]) + int(m["draw"]) + int(m["loss"])
            self.assertLessEqual(n, population, m)
            self.assertEqual(int(m["x-crab-proved"]) + int(m["x-crab-unproved"]), n, m)
            self.assertEqual(float(m["points"]), int(m["win"]) + int(m["draw"]) / 2, m)
        self.assertEqual(int(status["orderings"]), sum(int(valued[0][k]) for k in ("win", "draw", "loss")))
        self.assertEqual(status["x-crab-exhaustive"], "1" if int(status["orderings"]) == population else "0")
        for m in moves:
            if "cut" in m:
                self.assertEqual(set(m), {"move", "cut", "x-crab-cut"}, m)
                self.assertIn(m["x-crab-cut"], ("screen", "bound", "time"), m)

    def test_declared(self):
        caps = next(l for l in self.s.handshake if l.startswith("capability ")).split()
        self.assertIn("peg", caps)

    def test_bag_one_values_every_last_tile(self):
        status, moves, got = self.peg(BAG1, "movetime 3000 top 4")
        self.assertTrue(got[0].startswith("info string provenance ") and "x-crab-search=peg" in got[0], got[0])
        # Eight unseen tiles, one of which is left in the bag.
        self.assertEqual(status["x-crab-population"], "8")
        self.assertIn(status["status"], ("done", "movetime"))
        self.check_counts(status, moves)
        self.assertEqual(len(moves), 4)
        self.assertEqual(got[-1].split()[1], moves[0]["move"])
        self.assertEqual(status["x-crab-exhaustive"], "1")

    def test_bag_three_counts_outcomes_and_tiles(self):
        status, moves, got = self.peg(BAG3, "movetime 4000 outcomes")
        # 10 unseen, 3 in the bag: 10 * 9 * 8 orderings.
        self.assertEqual(status["x-crab-population"], "720")
        self.check_counts(status, moves)
        self.assertEqual(got[-1].split()[1], moves[0]["move"])
        best = moves[0]["move"]
        streamed = [l for l in got if l.startswith(f"info outcome move {best} ")]
        queried = self.result(f"outcomes {best}")
        self.assertEqual(streamed, queried)
        totals = {"win": 0, "draw": 0, "loss": 0}
        for l in queried:
            words = l.split()
            self.assertEqual(words[:4], ["info", "outcome", "move", best], l)
            self.assertEqual((words[4], words[6], words[8]), ("bag", "outcome", "count"), l)
            totals[words[7]] += int(words[9])
        self.assertEqual(totals, {k: int(moves[0][k]) for k in totals})
        tiles = self.result(f"pegtiles {best}")
        self.assertTrue(tiles and all(l.startswith(f"info pegtile move {best} tile ") for l in tiles), tiles)
        cut = next((m["move"] for m in moves if "cut" in m), None)
        if cut:
            self.assertTrue(self.result(f"outcomes {cut}")[0].startswith("info string error no-result"))
        # A new position forgets the pre-endgame.
        self.s.position(BAG3)
        self.assertTrue(self.result(f"outcomes {best}")[0].startswith("info string error no-result"))

    def test_top_also_and_only(self):
        self.s.position(BAG3)
        self.s.e.send("x-crab-gen")
        listed = [l.split()[1] for l in self.s.e.read_until(lambda l: l.startswith("x-crab-genok")) if l.startswith("move ")]
        last = listed[-1]
        status, moves, _ = self.peg(BAG3, f"movetime 2000 top 1 also {last}")
        self.assertEqual([m["move"] for m in moves][1:], [last])
        self.assertNotIn("cut", moves[1])
        status, moves, _ = self.peg(BAG3, f"movetime 2000 only {listed[0]} {listed[1]}")
        self.assertEqual(sorted(m["move"] for m in moves), sorted(listed[:2]))

    def test_refusals(self):
        for position, args, error in [
            (ENDGAME, "movetime 100", "bad-position"),
            (MIDGAME, "movetime 100", "bad-position"),
            (f"{BAG3.rsplit(' ', 3)[0]} BBEEIOW/ADENORS 344/327 0", "movetime 100", "bad-position opponent-tiles-known"),
            (BAG3, "only 8D.ZZZ", "bad-move"),
            (BAG3, "eventuality ABC", "bad-go"),
            (BAG3, "depth 0", "bad-go"),
        ]:
            with self.subTest(args=args, error=error):
                self.s.e.send(f"position cgp {cgp(position)}")
                got = self.s.go("peg " + args)
                self.assertTrue(got[-1].startswith(f"info string error {error}"), got[-3:])
                self.assertEqual(self.s.e.quiet(0.3), [])

    def test_macondo_parameters_are_named_ignored(self):
        # Macondo's shell and app send these (with their arity).
        _, _, got = self.peg(BAG3, "movetime 1500 depth 4 cutoff id endgameid model practical maxtilesleft 1 nested 1 skiploss notiebreak skipdeeppass")
        self.assertEqual(ignored(got), {"cutoff", "id", "endgameid", "model", "maxtilesleft", "nested", "skiploss", "notiebreak", "skipdeeppass"})

    def listed(self, position: str) -> list[str]:
        self.s.position(position)
        self.s.e.send("x-crab-gen")
        return [l.split()[1] for l in self.s.e.read_until(lambda l: l.startswith("x-crab-genok")) if l.startswith("move ")]

    def test_more_moves_than_the_screen_takes(self):
        # 65 moves for `only` (the screen takes 64) panicked.
        listed = self.listed(BAG3)[:65]
        self.assertEqual(len(listed), 65)
        status, moves, got = self.peg(BAG3, "movetime 2000 only " + " ".join(listed))
        self.assertFalse(any(l.startswith("info string error") for l in got), got[-3:])
        self.assertEqual(sorted(m["move"] for m in moves), sorted(listed))
        # Cut by its clock with nothing valued, this said
        # `done`, depth 0, and cut every move `bound`.
        if int(status["orderings"]) == 0:
            self.assertEqual(status["status"], "movetime", status)

    def test_a_lone_move_is_valued(self):
        # One move, a pass cap and no clock: valued, and done.
        one = next(m for m in self.listed(BAG3) if "." in m and len(re.sub(r"\(.*?\)", "", m.split(".", 1)[1])) >= 3)
        status, moves, _ = self.peg(BAG3, f"only {one} depth 1")
        self.assertEqual(status["status"], "done", status)
        self.assertEqual([m["move"] for m in moves], [one])
        self.assertGreater(int(status["orderings"]), 0, status)
        self.check_counts(status, moves)

    def test_every_requested_move_is_reported_at_bag_one(self):
        # `also` beside `only` was dropped at bag 1.
        listed = self.listed(BAG1)
        status, moves, _ = self.peg(BAG1, f"movetime 1500 only {listed[0]} also {listed[-1]}")
        self.assertEqual(sorted(m["move"] for m in moves), sorted([listed[0], listed[-1]]))

    def test_many_quick_orderings_answer_on_time(self):
        # Five scoreless turns, so every ordering ends at once;
        # merging them was quadratic.
        position = BAG7[: -len(" 0")] + " 5"
        t = time.monotonic()
        status, moves, _ = self.peg(position, "movetime 300 top 1 only pass ex.A")
        self.assertLess(time.monotonic() - t, 1.0)
        self.assertGreater(int(status["orderings"]), 0, status)

    def test_a_lone_sampled_move_ends_on_its_own(self):
        # With no rival and no clock, a sampled search of one
        # move never ended.
        position = BAG7[: -len(" 0")] + " 5"
        status, moves, _ = self.peg(position, "only pass threads 4", timeout=60)
        self.assertEqual(status["status"], "done", status)
        self.assertEqual(status["x-crab-exhaustive"], "0", status)
        self.check_counts(status, moves)

    def test_every_sampled_ordering_counts_and_a_stop_is_prompt(self):
        # Past the most kept, new orderings fell out of the
        # counts while repeats of kept ones did not. Every one counts in the
        # totals; only the outcome table leaves the unkept out. And a stop
        # after many samples came 3.7 s late.
        position = BAG7[: -len(" 0")] + " 5"
        self.s.position(position)
        self.s.e.send("go peg only pass ex.A threads 4")
        time.sleep(4)
        t = time.monotonic()
        self.s.e.send("stop")
        got = self.s.e.read_until(is_bestmove, timeout=20)
        self.assertLess(time.monotonic() - t, 0.5)
        status = next(info_fields(l)[1] for l in got if l.startswith("info peg status "))
        moves = [info_fields(l)[1] for l in got if l.startswith("info peg move ")]
        self.check_status(status, moves)
        self.check_counts(status, moves)
        first = moves[0]
        rows = self.result(f"outcomes {first['move']}")
        listed = sum(int(info_fields(l)[1]["count"]) for l in rows if l.startswith("info outcome "))
        uncounted = int(status.get("x-crab-uncounted", "0"))
        self.assertEqual(listed + uncounted, int(status["orderings"]), status)

    def test_an_exchange_draws_its_tiles(self):
        # An exchange's tile rows were empty.
        status, moves, _ = self.peg(BAG7, "movetime 1500 only ex.A")
        self.assertEqual(moves[0]["move"], "ex.A")
        tiles = self.result("pegtiles ex.A")
        self.assertTrue(tiles and all(l.startswith("info pegtile move ex.A tile ") for l in tiles), tiles)
        # One tile drawn per ordering: the rows add up to the orderings.
        n = sum(int(info_fields(l)[1][k]) for l in tiles for k in ("win", "draw", "loss"))
        self.assertEqual(n, sum(int(moves[0][k]) for k in ("win", "draw", "loss")))

    def test_stop_during_the_screen(self):
        # The screen waited out its 2 s.
        self.s.position(BAG7)
        self.s.e.send("go peg top 1")
        time.sleep(0.3)
        t = time.monotonic()
        self.s.e.send("stop")
        got = self.s.e.read_until(is_bestmove, timeout=10)
        self.assertLess(time.monotonic() - t, 0.5)
        self.assertTrue(any(l.startswith("info peg status stopped ") for l in got), got[-3:])

    @unittest.skipUnless(os.environ.get("CRAB_SECOND_DATA"), "CRAB_SECOND_DATA=<folder>;<lexicon> names a second word list")
    def test_a_new_word_graph_gets_a_new_table(self):
        # Bag-one solves kept move lists of the last word
        # graph. The same `go peg` after a switch answers as a fresh process.
        folder, lexicon = os.environ["CRAB_SECOND_DATA"].split(";")
        board = BAG1.replace(" 323/421 ", " 420/421 ")

        def listing(session: Session, lex: str) -> list[str]:
            session.e.send(f"position cgp {board} -lex {lex}")
            session.e.send("x-crab-gen")
            return [l.split()[1] for l in session.e.read_until(lambda l: l.startswith("x-crab-genok")) if l.startswith("move ")]

        def proved(session: Session, lex: str, move: str) -> list[str]:
            session.e.send(f"position cgp {board} -lex {lex}")
            got = session.go(f"peg only {move} outcomes movetime 3000 threads 1", timeout=60)
            self.assertTrue(is_bestmove(got[-1]), got[-3:])
            return sorted(l for l in got if l.startswith("info outcome ") and "x-crab-proved 1" in l)

        fresh = Session()
        try:
            fresh.e.send(f"setoption name DataPath value {folder}")
            fresh.e.send(f"setoption name Lexicon value {lexicon}")
            both = [m for m in listing(fresh, lexicon) if m in set(listing(self.s, LEXICON))]
            self.assertTrue(both)
            # The reviewer's repro move, where both word lists have it.
            move = "13G.D(U)NES" if "13G.D(U)NES" in both else both[0]
            alone = proved(fresh, lexicon, move)
        finally:
            fresh.close()
        proved(self.s, LEXICON, move)
        self.s.e.send(f"setoption name DataPath value {folder}")
        self.s.e.send(f"setoption name Lexicon value {lexicon}")
        self.assertEqual(proved(self.s, lexicon, move), alone)

    def test_movetime_and_stop(self):
        for position in (BAG1, BAG3):
            with self.subTest(position=position[:10]):
                self.s.position(position)
                t = time.monotonic()
                got = self.s.go("peg movetime 1000 top 1")
                self.assertLess(time.monotonic() - t, 2.0)
                self.assertTrue(is_bestmove(got[-1]), got[-3:])
                self.s.e.send("go peg top 1")
                time.sleep(2.5)
                t = time.monotonic()
                self.s.e.send("stop")
                got = self.s.e.read_until(is_bestmove, timeout=10)
                self.assertLess(time.monotonic() - t, 1.0)
                self.assertTrue(any(l.startswith("info peg status stopped ") for l in got), got[-3:])
                self.s.e.send("isready")
                self.s.e.read_until(lambda l: l == "readyok", timeout=2)


if __name__ == "__main__":
    unittest.main()
