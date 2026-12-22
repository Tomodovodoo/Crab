"""CGP and GCG conformance (docs/api/formats.md), through `crab json`.

GCG: two fixtures of one game, in the spec's dialect (fixtures/features.gcg)
and Macondo's (fixtures/macondo-dialect.gcg: `.` for played-through tiles,
`#character-encoding`, a count-only exchange). Every turn's position must
match the hand-checked expectation below. That covers blanks, an exchange, a
pass, a phony played and withdrawn, a challenge bonus and notes.

CGP: every position crab writes reads back to itself, and the CGP spec's
own forms (dash and semicolon operations, `-lm` with through tiles and its
score, `-oru`, known opponent tiles, lowercase blanks) are read as the spec
says.
"""
from __future__ import annotations

import unittest
from pathlib import Path

from crabproc import EMPTY, LEXICON, MIDGAME
from test_ndjson import Json

FIXTURES = Path(__file__).with_name("fixtures")


def rows(**filled: str) -> str:
    """A CGP board: rows given by number (r7="7b7"), the rest empty."""
    return "/".join(filled.get(f"r{i}", "15") for i in range(1, 16))


B1 = rows()
B2 = rows(r8="3RETAINS5")
B5 = rows(r7="7b7", r8="3RETAINS5", r9="7T7")
B7 = rows(r7="7b7", r8="3RETAINS5", r9="7T1OE4")

# turn: (board, rack on turn, scores [on turn, other], scoreless turns, bag)
EXPECTED = {
    # Racks compare as multisets: CGP fixes no tile order.
    1: (B1, "AEINRST", [0, 0], 0, 86),
    2: (B2, "AEIOQUU", [0, 66], 0, 79),
    3: (B2, "ADEELNO", [66, 0], 1, 79),
    4: (B2, "?AEIORT", [0, 66], 2, 79),
    5: (B5, "ADEELNO", [66, 2], 0, 77),
    6: (B5, "AEIORUV", [2, 66], 1, 77),
    7: (B7, "ADEELNO", [66, 11], 0, 75),
    # After the last move (a pass) the mover's rack is unknown, but the
    # history still fixes the bag.
    8: (B7, "", [11, 66], 1, 75),
}


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8").replace("LEXICON", LEXICON)


def fields(cgp: str) -> tuple[str, str, list[int], int]:
    board, racks, scores, zeros = cgp.split()[:4]
    return board, racks.split("/")[0], [int(s) for s in scores.split("/")], int(zeros)


class Gcg(unittest.TestCase):
    def setUp(self):
        self.j = Json()

    def tearDown(self):
        self.assertEqual(self.j.close(), 0)

    def check(self, name: str):
        text = fixture(name)
        for turn, (board, rack, scores, zeros, bag) in EXPECTED.items():
            with self.subTest(fixture=name, turn=turn):
                p = self.j.ask({"cmd": "position", "gcg": text, "turn": turn}, "position")
                self.assertEqual(p["turns"], 7)
                self.assertEqual(p["turn"], turn)
                b, r, s, z = fields(p["cgp"])
                self.assertEqual(b, board)
                self.assertEqual(sorted(r), sorted(rack))
                self.assertEqual(s, scores)
                self.assertEqual(p["scores"], scores)
                self.assertEqual(z, zeros)
                self.assertEqual(p["bag"], bag)
                self.assertEqual(p["lexicon"], LEXICON)

    def test_spec_dialect(self):
        self.check("features.gcg")

    def test_macondo_dialect(self):
        self.check("macondo-dialect.gcg")

    def test_gcg_path(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "features.gcg"
            path.write_text(fixture("features.gcg"), encoding="utf-8")
            p = self.j.ask({"cmd": "position", "gcg_path": str(path), "turn": 2}, "position")
        self.assertEqual(fields(p["cgp"])[0], B2)

    def test_turn_out_of_range(self):
        self.j.error({"cmd": "position", "gcg": fixture("features.gcg"), "turn": 9}, "bad-position")

    def test_unknown_lexicon_pragma(self):
        text = fixture("features.gcg").replace(f"#lexicon {LEXICON}", "#lexicon NOSUCHLEX")
        self.j.error({"cmd": "position", "gcg": text}, "data-not-found")

    def test_lexicon_pragma_missing_uses_session_lexicon(self):
        text = "\n".join(l for l in fixture("features.gcg").splitlines() if not l.startswith("#lexicon"))
        p = self.j.ask({"cmd": "position", "gcg": text, "turn": 2}, "position")
        self.assertEqual(p["lexicon"], LEXICON)

    def test_validation(self):
        # formats.md, GCG validation: a broken tile play is bad-move, any
        # other broken event bad-position, each naming its GCG line.
        good = fixture("features.gcg")
        cases = {
            "through tile disagrees": ("H7 bIT +2", "H7 bAT +2", "bad-move"),
            "parenthesis on an empty square": ("8D RETAINS +66", "8D (R)ETAINS +66", "bad-move"),
            "dot on an empty square": ("8D RETAINS +66", "8D .ETAINS +66", "bad-move"),
            "unpaired parenthesis": ("H7 bIT +2", "H7 b(IT +2", "bad-move"),
            "nested parentheses": ("H7 bIT +2", "H7 b((I))T +2", "bad-move"),
            "off the board": ("9J OE +4", "9O OE +4", "bad-move"),
            "scoring pass": ("- +0 66", "- +5 71", "bad-position"),
            "scoring exchange": ("-QUU +0 0", "-QUU +3 3", "bad-position"),
            "count exchange larger than rack": ("-QUU +0 0", "-8 +0 0", "bad-position"),
        }
        for name, (old, new, code) in cases.items():
            with self.subTest(name):
                self.assertEqual(good.count(old), 1, old)
                m = self.j.error({"cmd": "position", "gcg": good.replace(old, new), "turn": 1}, code)
                self.assertIn("GCG line", m["message"])
        # The forms the rules allow.
        for old, new in [("H7 bIT +2", "H7 b(I)T +2"), ("H7 bIT +2", "H7 b.T +2"), ("-QUU +0 0", "-3 +0 0")]:
            with self.subTest(allowed=new):
                p = self.j.ask({"cmd": "position", "gcg": good.replace(old, new), "turn": 5}, "position")
                self.assertEqual(fields(p["cgp"])[0], B5)

    def test_rack_over_its_history_size(self):
        # formats.md, Rack sizes. fixtures/overB.gcg plays search42 game 0 to
        # an empty bag; B kept one tile (N) after SOLDER, and #rack2 says NO.
        over_b = fixture("overB.gcg")
        m = self.j.error({"cmd": "position", "gcg": over_b, "turn": 26}, "bad-position")
        self.assertIn("rack-too-big", m["message"])
        # The opponent's seat: A to move with AOV? (four, as the history
        # leaves), B again given NO.
        over_a = over_b.replace(">A: AOV? - +0 362\n#rack2 NO\n", "#rack1 AOV?\n#rack2 NO\n")
        self.j.error({"cmd": "position", "gcg": over_a, "turn": 25}, "bad-position")
        # The real racks load, and the endgame is searched.
        self.j.ask({"cmd": "position", "gcg": over_b.replace("#rack2 NO", "#rack2 N"), "turn": 26}, "position")
        self.assertTrue(self.j.ask({"cmd": "go", "movetime": 500}, "bestmove", timeout=30)["lines"])

    # One opening, A's RETAINS for 66; B is on turn at turn 2.
    OPENED = "#player1 A A\n#player2 B B\n>A: AEINRST 8D RETAINS +66 66\n"

    def at(self, text: str, turn: int) -> dict:
        return self.j.ask({"cmd": "position", "gcg": text, "turn": turn}, "position")

    def test_final_rack_pragmas_are_used_and_checked(self):
        # formats.md, GCG: #rack2 is B's rack after the record, here B's
        # rack on turn; #rack1 is A's, the opponent's known tiles.
        self.assertEqual(sorted(fields(self.at(self.OPENED + "#rack2 ADEILNO\n", 2)["cgp"])[1]), sorted("ADEILNO"))
        self.assertEqual(self.at(self.OPENED + "#rack1 ABC\n", 2)["cgp"].split()[1], "/ABC")
        # Checked whatever turn is asked for.
        self.j.error({"cmd": "position", "gcg": self.OPENED + "#rack2 ZZZ\n", "turn": 1}, "bad-position")

    def test_totals_and_play_scores_are_checked(self):
        m = self.j.error({"cmd": "position", "gcg": self.OPENED.replace("+66 66", "+66 65"), "turn": 2}, "bad-position")
        self.assertIn("GCG line 3", m["message"])
        # A phony's score too, whether it stood or was withdrawn.
        for tail in ["", ">B: ADEELNO -- -5 0\n"]:
            with self.subTest(withdrawn=bool(tail)):
                m = self.j.error({"cmd": "position", "gcg": self.OPENED + ">B: ADEELNO H7 DI +5 5\n" + tail, "turn": 3}, "bad-position")
                self.assertIn("GCG line 4", m["message"])
        withdrawn = self.at(self.OPENED + ">B: ADEELNO H7 DI +3 3\n>B: ADEELNO -- -3 0\n", 3)
        self.assertTrue(withdrawn["cgp"].endswith("-lm pass 0"), withdrawn["cgp"])

    def test_end_of_game_points_add_no_turn(self):
        p = self.at(self.OPENED + ">A: (Z) +20 86\n", 2)
        self.assertEqual((p["turns"], p["scores"]), (1, [0, 86]))

    def test_a_count_only_exchange_records_its_count(self):
        p = self.at(self.OPENED + ">B: ADEELNO -4 +0 0\n", 3)
        self.assertTrue(p["cgp"].endswith("-lm ex.4 0"), p["cgp"])

    @unittest.skipUnless(LEXICON == "NWL23", "the year-in-full name exists for NWL23")
    def test_a_lexicon_year_in_full_is_named_as_the_word_lists(self):
        self.assertEqual(self.at("#lexicon NWL2023\n" + self.OPENED, 2)["lexicon"], "NWL23")

    def test_analysis_after_gcg(self):
        self.j.ask({"cmd": "position", "gcg": fixture("features.gcg"), "turn": 6}, "position")
        b = self.j.ask({"cmd": "go", "iterations": 50, "top": 2}, "bestmove", timeout=60)
        self.assertTrue(b["lines"])


class Cgp(unittest.TestCase):
    def setUp(self):
        self.j = Json()

    def tearDown(self):
        self.assertEqual(self.j.close(), 0)

    def pos(self, text: str) -> dict:
        return self.j.ask({"cmd": "position", "cgp": text}, "position")

    def round_trip(self, text: str) -> dict:
        p = self.pos(text)
        q = self.pos(p["cgp"])
        self.assertEqual(q["cgp"], p["cgp"])
        return p

    def test_round_trips(self):
        for text in [
            f"{MIDGAME} -lex {LEXICON}",
            f"{B7} ADEELNO/ 66/11 0 -lex {LEXICON}",
            f"{B7} ADEELNO/QU 66/11 0 -lex {LEXICON}",
            f"{B5} ?AEIORU/ 2/66 1 -lex {LEXICON}",
        ]:
            with self.subTest(cgp=text):
                self.round_trip(text)

    def test_blank_on_board_is_lowercase(self):
        p = self.round_trip(f"{B5} AEIORUV/ 2/66 1 -lex {LEXICON}")
        self.assertIn("7b7", p["cgp"])

    def test_semicolon_and_dash_forms_agree(self):
        dash = self.pos(f"{MIDGAME} -lex {LEXICON} -bdn CrosswordGame -ld english")
        semi = self.pos(f"{MIDGAME} lex {LEXICON}; bdn CrosswordGame; ld english;")
        self.assertEqual(dash["cgp"], semi["cgp"])

    def test_last_move_with_through_tiles_and_score(self):
        # The CGP spec's own example 3.
        board = rows(r8="6SCATTER2")
        p = self.pos(f"{board} AEINRST/ 0/20 0 -lex {LEXICON} -lm 8G.S(CAT)TER 10")
        self.assertIn("-lm 8G.S(CAT)TER 10", p["cgp"])
        # A last move whose score disagrees with the board is dropped, never a
        # reason to refuse the position (formats.md).
        p = self.pos(f"{board} AEINRST/ 0/20 0 -lex {LEXICON} -lm 8G.S(CAT)TER 11")
        self.assertNotIn("-lm", p["cgp"])
        self.assertEqual(p.get("ignored"), ["lm"])

    def test_last_move_exchange_pass_phony(self):
        # Each is kept, as Crab holds it: an exchange as its count, a
        # withdrawn phony (its tiles off the board) as a pass.
        for lm, written in [("ex.2", "ex.2 0"), ("ex.?EI", "ex.3 0"), ("pass", "pass 0"), ("phony.12A.QIS", "pass 0")]:
            with self.subTest(lm=lm):
                p = self.pos(f"{rows(r8='6SCATTER2')} AEINRST/ 0/20 1 -lex {LEXICON} -lm {lm}")
                self.assertNotIn("ignored", p)
                self.assertTrue(p["cgp"].endswith(f"-lm {written}"), p["cgp"])

    def test_unknown_operations_are_skipped(self):
        p = self.pos(f"{rows()} AEINRST/ 0/0 0 -lex {LEXICON} -zzz 5 -qq")
        self.assertEqual(p["cgp"], f"{rows()} AEINRST/ 0/0 0 -lex {LEXICON}")
        self.assertNotIn("ignored", p)

    def test_history_forms_are_not_moves_to_search(self):
        self.pos(f"{rows(r8='3RETAINS5')} ADEELNO/ 0/66 0 -lex {LEXICON}")
        for move in ["ex.4", "phony.12A.QIS"]:
            with self.subTest(move=move):
                self.j.error({"cmd": "go", "only": [move], "iterations": 1}, "bad-move")

    def test_known_opponent_tiles_and_oru(self):
        # MIDGAME has no X or Z on the board, so the opponent may hold both.
        p = self.pos(f"{MIDGAME.replace('AENRTVY/', 'AENRTVY/XZ')} -lex {LEXICON}")
        self.assertEqual(p["cgp"].split()[1], "AENRTVY/XZ")
        p = self.pos(f"{MIDGAME.replace('AENRTVY/', 'AENRTVY/XZ')} -lex {LEXICON} -oru")
        self.assertEqual(p["cgp"].split()[1], "AENRTVY/")

    def test_opponent_tiles_must_be_unseen(self):
        # MIDGAME's only Q is on the board.
        self.j.error({"cmd": "position", "cgp": f"{MIDGAME.replace('AENRTVY/', 'AENRTVY/Q')} -lex {LEXICON}"},
                     "bad-position")

    def test_rack_size_marker(self):
        # formats.md, x-crab-rack-size: a rack named in part reloads partial
        # (gen lists the known tiles, a search refuses); bad sizes refuse.
        text = f"{EMPTY} AE/ 0/0 0 -lex {LEXICON} -x-crab-rack-size 7"
        p = self.pos(text)
        self.assertIn("-x-crab-rack-size 7", p["cgp"])
        self.assertEqual(self.pos(p["cgp"])["cgp"], p["cgp"])
        self.j.ask({"cmd": "gen", "top": 3}, "gen")
        self.j.error({"cmd": "go", "movetime": 100}, "bad-position")
        # 0 and 8 are off the scale, 1 is under the two tiles named, x is no
        # number, and 2 is under seven with tiles in the bag (racks refill).
        for n in ["0", "8", "1", "x", "2"]:
            with self.subTest(size=n):
                self.j.error({"cmd": "position", "cgp": f"{EMPTY} AE/ 0/0 0 -lex {LEXICON} -x-crab-rack-size {n}"},
                             "bad-position")
        self.assertNotIn("x-crab-rack-size", self.pos(f"{EMPTY} AEINRST/ 0/0 0 -lex {LEXICON}")["cgp"])

    def test_finished_games_and_size_rules_in_ndjson(self):
        # formats.md, Finished games and Rack sizes, over NDJSON: a finished
        # game loads and every command on it is game-over; O/AN at size 4
        # is bad-position.
        over = ("5PLEWS4C/9CHINTZ/3WEBBIER4A/9I1G2R/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/"
                "F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E3SOLDER4I O/N 362/363 0")
        for text in [f"{MIDGAME[:-2]} 6 -lex {LEXICON}"]:
            self.pos(text)
            self.j.error({"cmd": "gen", "top": 3}, "game-over")
            self.j.error({"cmd": "go", "movetime": 100}, "game-over")
            self.j.error({"cmd": "play", "movetime": 100}, "game-over")
        self.j.error({"cmd": "position", "cgp": over.replace(" O/N ", " O/AN ") + f" -lex {LEXICON} -x-crab-rack-size 4"},
                     "bad-position")
        # A rack of eight.
        m = self.j.error({"cmd": "position", "cgp": f"{EMPTY} AEINRSTU/ 0/0 0 -lex {LEXICON}"}, "bad-position")
        self.assertIn("rack-too-big", m["message"])

    def test_no_turn_after_the_end_in_a_gcg(self):
        # formats.md, Finished games: an event after either ending refuses
        # the GCG. Seven passes in a row; and overB.gcg with A going out by
        # ArVO, then a pass by B.
        seven = "#player1 A A\n#player2 B B\n" + ">A: AEINRST - +0 0\n>B: AEINRST - +0 0\n" * 3 + ">A: AEINRST - +0 0\n"
        m = self.j.error({"cmd": "position", "gcg": seven}, "game-over")
        self.assertIn("GCG line 9", m["message"])
        six = "#player1 A A\n#player2 B B\n" + ">A: AEINRST - +0 0\n>B: AEINRST - +0 0\n" * 3
        self.pos_gcg(six, 7)
        self.j.error({"cmd": "gen", "top": 1}, "game-over")
        # A goes out with ArVO (24, to 386); a pass by B after it.
        out = fixture("overB.gcg").replace(">A: AOV? - +0 362\n#rack2 NO\n", ">A: AOV? 4A ArVO +24 386\n")
        p = self.pos_gcg(out, 26)
        self.assertEqual(p["turns"], 25)
        self.j.error({"cmd": "gen", "top": 1}, "game-over")
        self.j.error({"cmd": "position", "gcg": out + ">B: N - +0 363\n"}, "game-over")

    def pos_gcg(self, text: str, turn: int) -> dict:
        return self.j.ask({"cmd": "position", "gcg": text, "turn": turn}, "position")

    def test_bad_cgps(self):
        for text in [
            "",
            "15/15/15 A/ 0/0 0",                       # too few rows
            f"{EMPTY} AEINRSTX/ 0/0 0",                # rack of eight
            f"{EMPTY} QQ/ 0/0 0",                      # more Qs than the bag holds
            f"{EMPTY} AEINRST/ zero/0 0",              # score not a number
            f"{EMPTY} AEINRST/A/B 0/0/0 0",            # three players
            f"{EMPTY.replace('15', '16', 1)} A/ 0/0 0",  # row too long
        ]:
            with self.subTest(cgp=text):
                m = self.j.error({"cmd": "position", "cgp": text} if text else {"cmd": "position", "cgp": " "},
                                 "unsupported-variant" if "/A/B" in text else "bad-position")
                self.assertTrue(m["message"])


if __name__ == "__main__":
    unittest.main()
