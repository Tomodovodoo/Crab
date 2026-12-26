"""`crab json` against docs/api/ndjson.md and its JSON Schemas.

Every line crab writes in these tests is validated against
docs/api/schema/ndjson-v1/output.schema.json, and every request sent is
first validated against request.schema.json, so the tests cannot drift
from the published schema. Needs the `jsonschema` package.

    CRAB_BIN=... CRAB_DATA=... python -m unittest -v test_ndjson
"""
from __future__ import annotations

import json
import time
import unittest
from pathlib import Path

import jsonschema

from crabproc import BAG3, QUICK_END, QUICK_END_BEST, ENDGAME, LEXICON, MIDGAME, OPENING, Crab, cgp

SCHEMA = Path(__file__).resolve().parents[2] / "docs" / "api" / "schema" / "ndjson-v1"
OUTPUT = jsonschema.Draft202012Validator(json.loads((SCHEMA / "output.schema.json").read_text()))
REQUEST = jsonschema.Draft202012Validator(json.loads((SCHEMA / "request.schema.json").read_text()))
CODES = set(json.loads((SCHEMA / "codes.json").read_text())["error_codes"])


class Json:
    def __init__(self):
        self.e = Crab("json", "--lexicon", LEXICON)
        self.messages: list[dict] = []
        self.hello = self.read()

    def read(self, timeout: float = 30) -> dict:
        line = self.e.read(timeout)
        if line is None:
            raise EOFError(f"crab json ended: {self.e.stderr[-5:]}")
        msg = json.loads(line)
        errors = sorted(OUTPUT.iter_errors(msg), key=str)
        assert not errors, f"{line}\n -> {errors[0].message} at {list(errors[0].path)}"
        if msg["type"] == "error":
            assert msg["code"] in CODES, msg
        self.messages.append(msg)
        return msg

    def send(self, obj: dict, valid: bool = True) -> None:
        if valid:
            errors = list(REQUEST.iter_errors(obj))
            assert not errors, f"test sends an invalid request {obj}: {errors[0].message}"
        self.e.send_json(obj)

    def until(self, kind: str, timeout: float = 30) -> list[dict]:
        out = []
        deadline = time.monotonic() + timeout
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"no {kind} within {timeout}s; last {out[-3:]}")
            m = self.read(max(0.05, deadline - time.monotonic()))
            out.append(m)
            if m["type"] in (kind, "error"):
                return out

    def ask(self, obj: dict, kind: str, timeout: float = 30) -> dict:
        self.send(obj)
        got = self.until(kind, timeout)
        assert got[-1]["type"] == kind, got[-1]
        return got[-1]

    def error(self, obj, code: str, raw: str | None = None) -> dict:
        if raw is not None:
            self.e.send(raw)
        else:
            self.send(obj, valid=False)
        m = self.until("error")[-1]
        assert m["type"] == "error" and m["code"] == code, (obj or raw, m)
        return m

    def close(self) -> int:
        self.send({"cmd": "quit"})
        code = self.e.close()
        assert not self.e.panicked(), self.e.stderr[-5:]
        return code


class Session(unittest.TestCase):
    def setUp(self):
        self.j = Json()

    def tearDown(self):
        self.assertEqual(self.j.close(), 0)

    def test_hello_first(self):
        h = self.j.hello
        self.assertEqual(h["type"], "hello")
        self.assertEqual(h["protocol_version"], 1)
        self.assertEqual(h["lexicon"], LEXICON)
        for c in ["isready", "set", "position", "gen", "go", "play", "stop", "quit"]:
            self.assertIn(c, h["commands"])

    def test_no_engine_named_is_crab_deep_v2_and_settings_say_the_best(self):
        # ndjson.md, section 6: the default stays within version 1.
        self.assertEqual(self.j.ask({"cmd": "set"}, "settings")["engine"], "crab-deep-v2")
        self.assertIn(self.j.ask({"cmd": "set", "engine": "best"}, "settings")["engine"], self.j.hello["engines"])
        self.assertEqual(self.j.ask({"cmd": "set", "engine": "crab-deep-v2"}, "settings")["engine"], "crab-deep-v2")

    def test_isready(self):
        self.assertEqual(self.j.ask({"cmd": "isready"}, "readyok")["type"], "readyok")

    def test_id_is_echoed_on_every_message_of_a_go(self):
        self.j.ask({"cmd": "position", "cgp": cgp(MIDGAME), "id": "p"}, "position")
        self.j.send({"cmd": "go", "movetime": 1200, "top": 3, "interval_ms": 200, "id": 42})
        got = self.j.until("bestmove")
        self.assertTrue(all(m.get("id") == 42 for m in got), got)
        self.assertEqual(got[-1]["type"], "bestmove")
        self.assertGreaterEqual(len(got), 3)
        b = got[-1]
        self.assertEqual(b["stop"], "movetime")
        self.assertEqual(b["best"], b["lines"][0]["move"])
        self.assertLessEqual(len(b["lines"]), 3)

    def test_spread_fields(self):
        self.j.ask({"cmd": "position", "cgp": cgp(MIDGAME)}, "position")
        b = self.j.ask({"cmd": "go", "iterations": 200, "top": 3}, "bestmove", timeout=60)
        for l in b["lines"]:
            self.assertAlmostEqual(l["final_spread"] - l["spread_gain"], 63 - 156, delta=0.01)
        self.assertEqual(b["stop"], "iterations")

    def test_position_reply(self):
        p = self.j.ask({"cmd": "position", "cgp": cgp(MIDGAME)}, "position")
        self.assertEqual(p["rack"], "AENRTVY")
        self.assertEqual(p["scores"], [63, 156])
        self.assertEqual(p["lexicon"], LEXICON)
        self.assertIn(f"-lex {LEXICON}", p["cgp"])

    def test_gen(self):
        self.j.ask({"cmd": "position", "cgp": cgp(OPENING)}, "position")
        g = self.j.ask({"cmd": "gen", "top": 5}, "gen")
        self.assertEqual(len(g["moves"]), 5)
        eqs = [m["static_equity"] for m in g["moves"]]
        self.assertEqual(eqs, sorted(eqs, reverse=True))

    def test_endgame_go(self):
        self.j.ask({"cmd": "position", "cgp": cgp(ENDGAME)}, "position")
        b = self.j.ask({"cmd": "go", "movetime": 10000, "top": 2}, "bestmove", timeout=30)
        self.assertEqual(b["phase"], "endgame")
        self.assertTrue(all(isinstance(m, str) for m in b["lines"][0]["pv"]))
        if b["best_proved"]:
            self.assertTrue(b["complete_field"])
            # The best move is proved before the others have their own values.
            self.assertTrue(b["lines"][0]["exact"])
            self.assertTrue(all(l["exact"] != l["no_better"] for l in b["lines"]))
        # At an empty bag `exact` has the margin in it.
        self.assertTrue(all(l["exact"] == l["spread_exact"] <= l["win_exact"] for l in b["lines"]))
        self.assertEqual(b["stop"] == "exact", b["done"])
        if b["done"]:
            self.assertTrue(all(l["exact"] for l in b["lines"]))
        for l in b["lines"]:
            self.assertTrue(l["valued"])
            self.assertIsNotNone(l["spread_gain"])

    def test_no_worlds_at_an_empty_bag(self):
        self.j.ask({"cmd": "position", "cgp": cgp(ENDGAME)}, "position")
        self.j.error({"cmd": "go", "iterations": 100}, "bad-request")
        self.j.error({"cmd": "go", "stopcondition": 95}, "bad-request")
        self.assertEqual([m for m in self.j.e.quiet(0.5)], [])

    def test_v2_lines_carry_numbers(self):
        self.j.ask({"cmd": "position", "cgp": cgp(MIDGAME)}, "position")
        b = self.j.ask({"cmd": "go", "iterations": 100, "top": 3}, "bestmove", timeout=60)
        for l in b["lines"]:
            for k in ["win_se", "gap_se", "spread_gain", "final_spread", "spread_se"]:
                self.assertIsInstance(l[k], (int, float), (k, l))
            self.assertLessEqual(l["iterations"], b["work"])

    def test_lines_carry_per_ply_stats(self):
        # Five replies at the midgame's six plies; the reply reached on
        # every rollout. An empty bag has none.
        self.j.ask({"cmd": "position", "cgp": cgp(MIDGAME)}, "position")
        b = self.j.ask({"cmd": "go", "iterations": 100, "top": 3, "seed": 2}, "bestmove", timeout=60)
        for l in b["lines"]:
            self.assertEqual([p["ply"] for p in l["plies"]], [1, 2, 3, 4, 5], l)
            self.assertEqual(l["plies"][0]["iters"], l["iterations"])
            self.assertGreater(l["plies"][0]["score"], 0)
        self.j.ask({"cmd": "position", "cgp": cgp(QUICK_END)}, "position")
        b = self.j.ask({"cmd": "go", "movetime": 3000}, "bestmove", timeout=30)
        self.assertEqual(b["lines"][0]["plies"], [])
        # Every line carries plies, so the schema requires it.
        bare = dict(b, lines=[{k: v for k, v in l.items() if k != "plies"} for l in b["lines"]])
        self.assertTrue(list(OUTPUT.iter_errors(bare)))

    def test_stop_and_busy(self):
        self.j.ask({"cmd": "position", "cgp": cgp(MIDGAME)}, "position")
        self.j.send({"cmd": "go", "infinite": True, "interval_ms": 200})
        time.sleep(0.6)
        self.j.send({"cmd": "isready"})
        self.j.send({"cmd": "gen"})
        got = self.j.until("error")
        self.assertEqual(got[-1]["code"], "busy")
        self.assertIn("readyok", [m["type"] for m in got])
        t = time.monotonic()
        self.j.send({"cmd": "stop"})
        got = self.j.until("bestmove", timeout=5)
        self.assertLess(time.monotonic() - t, 1.0)
        self.assertEqual(got[-1]["stop"], "stop")

    def test_play_runs_in_background_and_ends_with_one_turn(self):
        # A positive control that solves in milliseconds, so the player
        # answers whatever else the machine is doing.
        self.j.ask({"cmd": "position", "cgp": cgp(QUICK_END)}, "position")
        self.j.ask({"cmd": "isready"}, "readyok", timeout=60)
        self.j.send({"cmd": "play", "movetime": 3000, "id": "t"})
        self.j.send({"cmd": "isready", "id": "during"})
        got = self.j.until("turn", timeout=40)
        # A barrier after the turn: anything else the play wrote is read
        # before its readyok.
        self.j.send({"cmd": "isready", "id": "after"})
        while not (got[-1]["type"] == "readyok" and got[-1].get("id") == "after"):
            got.append(self.j.read(30))
        turns = [m for m in got if m["type"] == "turn"]
        self.assertEqual(len(turns), 1, got)
        self.assertEqual(turns[0].get("id"), "t")
        self.assertIn("during", [m.get("id") for m in got if m["type"] == "readyok"])
        self.assertFalse(turns[0]["fallback"], turns[0])
        self.assertEqual((turns[0]["engine"], turns[0]["move"]), ("crab-deep-v2", QUICK_END_BEST), turns[0])

    def test_play_on_a_game_clock(self):
        # ndjson.md, play: a clock, a cap on it, a flag that is down.
        self.j.ask({"cmd": "position", "cgp": cgp(MIDGAME)}, "position")
        self.j.ask({"cmd": "isready"}, "readyok", timeout=60)
        for fields, limit in [({"movetime": 200}, 200), ({"time": 5000, "inc": 100, "basetime": 60000}, 5000),
                              ({"time": 1500000, "movetime": 150}, 150), ({"time": 0}, 2), ({"time": -4000}, 2),
                              ({"time": 2 ** 64 - 1, "inc": 2 ** 64 - 1, "movetime": 50}, 50)]:
            clock = self.j.ask({"cmd": "play", **fields}, "turn", timeout=30)["clock"]
            self.assertTrue(clock["grant_ms"] <= clock["limit_ms"] <= limit, (fields, clock))
        for bad in [{"inc": 5}, {"basetime": 5}, {"time": 1.5}, {"time": "9"}, {"time": 9, "inc": -1}, {"movetime": 0}]:
            self.assertTrue(list(REQUEST.iter_errors({"cmd": "play", **bad})), bad)
            self.j.error({"cmd": "play", **bad}, "bad-request")

    def test_cap_zero_endgames_are_static_and_a_small_endgame_proves(self):
        # ndjson.md: at level 0 (node_cap 0) a bag-3 sim plays every endgame
        # out with static moves; it proves nothing and claims nothing.
        self.j.ask({"cmd": "position", "cgp": cgp(BAG3)}, "position")
        b = self.j.ask({"cmd": "go", "iterations": 3, "top": 2, "max_level": 0}, "bestmove", timeout=60)
        self.assertEqual((b["level"], b["node_cap"]), (0, 0), b)
        self.assertFalse(b["best_proved"])
        for line in b["lines"]:
            self.assertEqual(line["proved"], 0, line)
            self.assertFalse(line["exact"], line)
        # The positive control: a bag-0 endgame that solves at once is
        # proved, move and value.
        self.j.ask({"cmd": "position", "cgp": cgp(QUICK_END)}, "position")
        b = self.j.ask({"cmd": "go", "movetime": 5000}, "bestmove", timeout=60)
        self.assertTrue(b["best_proved"], b)
        self.assertTrue(b["lines"][0]["exact"])
        self.assertEqual(b["lines"][0]["move"], QUICK_END_BEST)
        self.assertEqual(b["lines"][0]["final_spread"], 25)

    def test_set(self):
        s = self.j.ask({"cmd": "set", "threads": 2, "rack_model": "bayesian:2.5"}, "settings")
        self.assertEqual(s["threads"], 2)
        self.assertEqual(s["engine"], "crab-deep-v2")


class Errors(unittest.TestCase):
    """Every malformed request gets its documented code, and the session goes on."""

    def setUp(self):
        self.j = Json()

    def tearDown(self):
        self.j.ask({"cmd": "isready"}, "readyok")
        self.assertEqual(self.j.close(), 0)

    def test_codes(self):
        j = self.j
        j.error(None, "bad-json", raw="{not json")
        j.error(None, "bad-json", raw="[1,2]")
        j.error(None, "bad-json", raw="position cgp " + cgp(OPENING))
        j.error({"nocmd": 1}, "bad-request")
        j.error({"cmd": "frobnicate"}, "unknown-command")
        j.error({"cmd": "isready", "protocol_version": 2}, "unsupported-protocol-version")
        j.error({"cmd": "go", "movetime": 100}, "no-position")
        j.error({"cmd": "gen"}, "no-position")
        j.error({"cmd": "position", "cgp": "nonsense"}, "bad-position")
        j.error({"cmd": "position", "cgp": "15/15 A/ 0/0 0"}, "bad-position")
        j.error({"cmd": "position"}, "bad-request")
        j.error({"cmd": "position", "cgp": cgp(OPENING), "gcg": "x"}, "bad-request")
        j.error({"cmd": "position", "cgp": f"{OPENING} -lex {LEXICON} -bdn SuperCrosswordGame"}, "unsupported-variant")
        j.ask({"cmd": "position", "cgp": cgp(MIDGAME)}, "position")
        j.error({"cmd": "go", "movetime": 100, "worlds": 5}, "bad-request")
        j.error({"cmd": "go", "movetime": "soon"}, "bad-request")
        j.error({"cmd": "go", "infinite": True, "movetime": 100}, "bad-request")
        j.error({"cmd": "go", "movetime": 100, "only": ["8D.XYZZY"]}, "bad-move")
        j.error({"cmd": "go", "movetime": 100, "also": ["not-a-move"]}, "bad-move")
        j.error({"cmd": "set", "threads": 0}, "bad-option")
        j.error({"cmd": "set", "rack_model": "psychic"}, "bad-option")
        before = j.ask({"cmd": "set", "rack_model": "bayesian:.5"}, "settings")
        for bad in ["1e2", "bayesian:1e2", "bayesian:+3", "bayesian:3."]:
            j.error({"cmd": "set", "rack_model": bad}, "bad-option")
            self.assertTrue(list(REQUEST.iter_errors({"cmd": "set", "rack_model": bad})), bad)
        self.assertEqual(j.ask({"cmd": "set", "threads": before["threads"]}, "settings")["rack_model"], "bayesian:0.5")
        j.error({"cmd": "set", "threads": "four"}, "bad-request")
        j.error({"cmd": "set", "lexicon": "NOSUCHLEX"}, "data-not-found")

    def test_integer_bounds_and_codes_as_documented(self):
        # ndjson.md, Envelope and Errors (REVIEW-477 item 8).
        j = self.j
        # An id Crab cannot read: bad-request without an id. The schema
        # refuses the out-of-range ones too; 1.0 it cannot.
        for raw, schema_refuses in [('{"cmd":"isready","id":18446744073709551616}', True),
                                    ('{"cmd":"isready","id":-9223372036854775809}', True),
                                    ('{"cmd":"isready","id":1.0}', False)]:
            with self.subTest(raw=raw):
                m = j.error(None, "bad-request", raw=raw)
                self.assertNotIn("id", m)
                self.assertEqual(bool(list(REQUEST.iter_errors(json.loads(raw)))), schema_refuses)
        self.assertEqual(j.ask({"cmd": "isready", "id": 18446744073709551615}, "readyok")["id"], 18446744073709551615)
        # Zero temperature: the schema and Crab both refuse it.
        j.error({"cmd": "set", "rack_model": "bayesian:0", "id": 1}, "bad-option")
        self.assertTrue(list(REQUEST.iter_errors({"cmd": "set", "rack_model": "bayesian:0.0"})))
        self.assertFalse(list(REQUEST.iter_errors({"cmd": "set", "rack_model": "bayesian:0.5"})))
        # Wrong type, bad-request; right type but unusable, bad-option.
        j.error({"cmd": "set", "threads": -1}, "bad-request")
        j.error({"cmd": "set", "threads": 0}, "bad-option")
        j.ask({"cmd": "position", "cgp": cgp(MIDGAME)}, "position")
        j.error({"cmd": "go", "seed": 18446744073709551616, "iterations": 1}, "bad-request")
        self.assertTrue(list(REQUEST.iter_errors({"cmd": "go", "seed": 18446744073709551616})))
        b = j.ask({"cmd": "go", "seed": 18446744073709551615, "iterations": 2, "top": 1}, "bestmove", timeout=60)
        self.assertEqual(b["stop"], "iterations")

    def test_a_depth_limited_endgame_stops_on_depth_unproved(self):
        # ndjson.md, bestmove stop: max_level 0 at an empty bag ends on depth
        # with a line that proves nothing.
        self.j.ask({"cmd": "position", "cgp": cgp(ENDGAME)}, "position")
        b = self.j.ask({"cmd": "go", "max_level": 0, "movetime": 3000}, "bestmove", timeout=60)
        self.assertEqual(b["stop"], "depth", b)
        self.assertFalse(b["best_proved"])
        self.assertTrue(b["lines"][0]["pv"], b["lines"][0])



class OppRack(unittest.TestCase):
    """`position`'s `opp_rack` (ndjson.md; cli.md, Opponent tiles)."""

    # The opponent just played TOONS: they kept 2 tiles and drew 5.
    PINNED = cgp(MIDGAME) + " -lm 12C.TOONS 45"

    def setUp(self):
        self.j = Json()

    def tearDown(self):
        self.assertEqual(self.j.close(), 0)

    def test_pins_are_echoed_with_their_display(self):
        p = self.j.ask({"cmd": "position", "cgp": self.PINNED, "opp_rack": {"kept": "z", "drawn": "E"}}, "position")
        self.assertEqual(p["opp_rack"], {"kept": "Z", "drawn": "E", "known": ""})
        self.assertEqual(p["opp_rack_summary"], "2 kept [Z + 1?], 5 drawn [E + 4?]")
        # Echoed canonically: upper case, in order, the blank as ? last.
        p = self.j.ask({"cmd": "position", "cgp": self.PINNED, "opp_rack": {"known": "_ea"}}, "position")
        self.assertEqual(p["opp_rack"], {"kept": "", "drawn": "", "known": "AE?"})
        self.assertEqual(p["opp_rack_summary"], "2 kept [2?], 5 drawn [5?], known [AE?]")
        p = self.j.ask({"cmd": "position", "cgp": cgp(MIDGAME), "opp_rack": {"known": "Z"}}, "position")
        self.assertEqual(p["opp_rack_summary"], "7 tiles [6?] (no last move: kept and drawn tiles count as known), known [Z]")
        # A position without opp_rack has none.
        p = self.j.ask({"cmd": "position", "cgp": self.PINNED}, "position")
        self.assertNotIn("opp_rack", p)
        self.assertNotIn("opp_rack_summary", p)

    def test_a_bad_opp_rack_is_a_bad_request(self):
        m = self.j.error({"cmd": "position", "cgp": self.PINNED, "opp_rack": {"held": "A"}}, "bad-request")
        self.assertIn("unknown field opp_rack.held", m.get("message", ""))
        self.j.error({"cmd": "position", "cgp": self.PINNED, "opp_rack": "Z"}, "bad-request")
        # The schema refuses a pin too long and a pin with a bad letter, as
        # crab does; it takes the blank spellings crab reads.
        for tiles, bad in [("AAAAAAAA", True), ("1", True), ("a.?_", False)]:
            refused = bool(list(REQUEST.iter_errors({"cmd": "position", "cgp": self.PINNED, "opp_rack": {"kept": tiles}})))
            self.assertEqual(refused, bad, tiles)
        self.j.error({"cmd": "position", "cgp": self.PINNED, "opp_rack": {"kept": "AAAAAAAA"}}, "bad-position")
        self.j.error({"cmd": "position", "cgp": self.PINNED, "opp_rack": {"kept": "1"}}, "bad-position")

    def test_pins_that_do_not_fit_keep_the_previous_position(self):
        self.j.ask({"cmd": "position", "cgp": cgp(OPENING)}, "position")
        before = self.j.ask({"cmd": "gen", "top": 3}, "gen")["moves"]
        m = self.j.error({"cmd": "position", "cgp": self.PINNED, "opp_rack": {"kept": "AAA"}}, "bad-position")
        self.assertIn("opponent-pins: 3 kept tiles pinned (AAA), but the opponent kept at most 2 through their last move",
                      m.get("message", ""))
        self.assertEqual(self.j.ask({"cmd": "gen", "top": 3}, "gen")["moves"], before)

if __name__ == "__main__":
    unittest.main()
