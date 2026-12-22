"""The conformance harness's own hygiene.

macondo_e2e.py prints and saves Macondo's output when a step fails, and that
output can hold a host's config: any line that may hold a secret is
redacted whole, before any cut, and cuts fall on line boundaries.
Its bot legality controls count a refusal only on the checker's own verdict.
These are synthetic values only.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("macondo_e2e", Path(__file__).with_name("macondo_e2e.py"))
e2e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e2e)


R = "<redacted line>"


class Sanitize(unittest.TestCase):
    SECRET = "S3cr3tV4lue"
    CASES = [
        "api-key:{s}",
        "openai-api-key:{s} gemini-model:x",
        "token: {s}",
        "Token:{s}",
        "MACONDO_NATS_TOKEN={s}",
        '{{"api_key": "{s}"}}',
        "{{'woogles-api-key': '{s}'}}",
        "password={s}",
        "Authorization: Bearer {s}",
        "Authorization: Basic {s}",
        "authorization=basic {s}==",
        '-H "Authorization: Basic {s}"',
        "Basic {s}",
        "bearer {s}",
        "nats://user:{s}@127.0.0.1:4222",
        "https://{s}@example.invalid/x",
        # Found leaking by the second re-check (cec4bcdf).
        "token=\n{s}",
        "token:\r\n    {s}",
        '{{"password":\n"{s}"}}',
        'token="{s}',
        "token='{s} and more",
        'Authorization: Basic "{s}"',
        "Authorization: Bearer '{s}'",
        'Authorization: "Bearer {s}"',
        'Bearer "{s}"',
        "basic '{s}'",
        # Found leaking by the third re-check (49b48241).
        'token=\npassword="{s}"',
        'token=\n\npassword="{s}"',
        '{{"token":\n\n  \n"{s}"}}',
        "secret\n=\n{s}",
        'Bearer abc\\"{s}\\"',
        "Bearer x\\'{s}",
        "Authorization: Basic\r\n{s}",
        "Basic\r\n{s}",
        "bearer\r\n  {s}",
        "Bearer {s}",
        # Keys the line pattern lacked at ee901225.
        "pwd={s}",
        "passphrase={s}",
        '{{"auth": "{s}"}}',
        "private_key: {s}",
        "access_key={s}",
        "private key:\n{s}",
        "AWS_ACCESS_KEY_ID=\r\n{s}",
    ]
    # Values with spaces: every word of the secret must go.
    SPACED = [
        'password="correct horse {s} staple"',
        "password='correct horse {s} staple'",
        '{{"password": "correct horse {s} staple"}}',
        '{{"password": "a \\" quote {s} inside"}}',
        "password: correct horse {s} staple",
        "MACONDO_SECRET = correct horse {s}",
        'password="correct horse\n{s} staple"',
    ]

    def test_every_form_is_redacted(self):
        for case in self.CASES:
            with self.subTest(case=case):
                out = e2e.sanitize(case.format(s=self.SECRET))
                self.assertNotIn(self.SECRET, out)
                self.assertTrue(set(out.split("\n")) <= {R, ""}, out)

    def test_spaced_values_are_redacted_whole(self):
        for case in self.SPACED:
            with self.subTest(case=case):
                out = e2e.sanitize(case.format(s=self.SECRET))
                for word in ("correct", "horse", self.SECRET, "staple", "quote", "inside"):
                    self.assertNotIn(word, out)
                self.assertIn(R, out)

    def test_bare_bearer(self):
        self.assertEqual(e2e.sanitize("Bearer abc"), R)
        self.assertEqual(e2e.sanitize("sent with BEARER abc ok"), R)

    def test_whole_lines_only_and_neighbours_kept(self):
        text = f"kept above\nlevel=info token={self.SECRET} msg=ready\nkept below"
        self.assertEqual(e2e.sanitize(text), f"kept above\n{R}\nkept below")

    def test_dangling_key_takes_the_next_line(self):
        for text in [f"token=\n{self.SECRET}\nkept", f"password:\r\n{self.SECRET}\r\nkept",
                     f"Authorization: Bearer\n{self.SECRET}\nkept"]:
            with self.subTest(text=text):
                self.assertEqual(e2e.sanitize(text), f"{R}\n{R}\nkept")

    def test_open_quote_takes_lines_until_it_closes(self):
        text = f'token="{self.SECRET}\nstill inside" here\nkept'
        self.assertEqual(e2e.sanitize(text), f"{R}\n{R}\nkept")
        text = f'password="{self.SECRET}\nno close\nnor here'
        self.assertEqual(e2e.sanitize(text), f"{R}\n{R}\n{R}")

    def test_ordinary_text_is_kept(self):
        for text in ["bestmove 8D.RETAINS", "nats://127.0.0.1:4222", "MOVE score=72",
                     "--- PASS: TestKnownMoves (0.31s)", "woogles bot check 'PASS - - 0': accepted: OK",
                     "PREFLIGHT bob AEIRSUV 11/66 8", "Sim winner: 8D RETAINS"]:
            self.assertEqual(e2e.sanitize(text), text)

    def test_key_inside_a_word_is_redacted(self):
        # By design: a key anywhere in a word redacts the line ("tokens").
        self.assertEqual(e2e.sanitize("tokens left 5"), R)

    def test_sanitize_is_stable(self):
        for case in self.CASES + self.SPACED:
            once = e2e.sanitize(case.format(s=self.SECRET))
            self.assertEqual(e2e.sanitize(once), once)

    def test_cuts_fall_on_lines_after_sanitizing(self):
        lines = [f"line {i}" for i in range(200)]
        text = "\n".join(lines[:100] + [f"token: {self.SECRET}"] + lines[100:])
        for cut in (e2e.tail(text, 1500), e2e.head(text, 1500), e2e.tail(text, 30), e2e.head(text, 30)):
            self.assertNotIn(self.SECRET[:4], cut)
            for line in cut.split("\n"):
                self.assertTrue(line in lines or line == R or re.fullmatch(r"\[\d+ (more|earlier) lines cut\]", line),
                                line)
        self.assertIn(R, e2e.head(text, 1500))
        self.assertNotIn("horse", e2e.head("password: correct horse " + self.SECRET + " staple", 20))

    def test_captured_output_is_sanitized(self):
        code = f"import sys; print('Authorization: Basic {self.SECRET}'); " \
               f"print('password=\"a b {self.SECRET}\"', file=sys.stderr)"
        r = e2e.run_text([sys.executable, "-c", code])
        self.assertNotIn(self.SECRET, r.stdout + r.stderr)
        self.assertIn(R, r.stdout)
        self.assertIn(R, r.stderr)

    def test_no_raw_cut_of_output(self):
        # Every cut of captured text goes through head() or tail(), and
        # every capture through run_text(), so none can bypass sanitize().
        src = Path(e2e.__file__).read_text(encoding="utf-8")
        body = src.split("def run_text", 1)[1].split("\n", 3)[3]
        self.assertEqual(re.findall(r"\[-\d+:\]|\[:\d{3,}\]", body), [])
        # One raw capture, run_raw, used once: by checkout_state, to compare.
        self.assertEqual(len(re.findall(r"capture_output=True", body)), 1)
        self.assertIn("def run_raw(", body.split("capture_output=True")[0].rsplit("\ndef ", 1)[1].join(["\ndef ", ""]))
        uses = [m.start() for m in re.finditer(r"run_raw\(\[", body)]
        self.assertEqual(len(uses), 1)
        self.assertIn("def checkout_state(", body[:uses[0]].rsplit("\ndef ", 1)[1].join(["\ndef ", ""]))


class KnownValues(unittest.TestCase):
    """Secrets the harness knows of redact their lines, with no key or scheme in sight."""
    SECRET = "Xq7plainvalue9"

    def setUp(self):
        self.saved = set(e2e._SECRETS)
        e2e.remember_secrets({"CRAB_E2E_FAKE_TOKEN": self.SECRET,
                              "MACONDO_NATS_URL": "nats://natsuser:Pw9synthetic@127.0.0.1:4222",
                              "OTHER_NATS_URL": "nats://user:pass@host:4222",
                              "CRAB_DATA": "C:/data", "SHORT_TOKEN": "ab"})

    def tearDown(self):
        e2e._SECRETS.clear()
        e2e._SECRETS.update(self.saved)

    def test_value_anywhere(self):
        text = f"before\nconnected; the value {self.SECRET} appears bare\nafter"
        self.assertEqual(e2e.sanitize(text), f"before\n{R}\nafter")

    def test_split_across_lines(self):
        for text in [f"a\n{self.SECRET[:5]}\n{self.SECRET[5:]}\nb", f"a\r\n{self.SECRET[:3]}\r\n   {self.SECRET[3:]}\r\nb",
                     f"a\n{self.SECRET[:3]}\n{self.SECRET[3:8]}\n{self.SECRET[8:]}\nb"]:
            with self.subTest(text=text):
                out = e2e.sanitize(text)
                self.assertNotIn(self.SECRET[:3], out)
                self.assertNotIn(self.SECRET[-3:], out)
                self.assertTrue(out.startswith("a\n") and out.endswith("\nb"), out)

    def test_partial_at_the_edges(self):
        # Output an upstream tool already cut: a prefix ends a line, a suffix starts one.
        self.assertEqual(e2e.sanitize("log line ends with " + self.SECRET[:6]), R)
        self.assertEqual(e2e.sanitize(self.SECRET[-6:] + " begins this text"), R)
        # A cut value followed by a newline.
        self.assertEqual(e2e.sanitize(f"cut at {self.SECRET[:7]}\r\nnext kept"), f"{R}\nnext kept")
        self.assertEqual(e2e.sanitize(f"first kept\n{self.SECRET[-7:]} rest"), f"first kept\n{R}")

    def test_url_credentials_from_the_environment(self):
        out = e2e.sanitize("bot: user natsuser with Pw9synthetic refused")
        self.assertEqual(out, R)

    def test_short_known_values_do_not_rewrite_lines(self):
        # user:pass is registered; "pass" is too short to remember, and no
        # line is ever rewritten inside: password= redacts the whole line.
        self.assertEqual(e2e.sanitize('password="FAKEVALUE"'), R)
        self.assertEqual(e2e.sanitize("a user passed the gate"), "a user passed the gate")

    def test_ordinary_values_are_not_secrets(self):
        self.assertEqual(e2e.sanitize("CRAB_DATA is C:/data; ab"), "CRAB_DATA is C:/data; ab")


class CheckoutState(unittest.TestCase):
    """checkout_state compares raw status: sanitizing would hide this rename."""

    def test_rename_of_a_secret_looking_name_is_seen(self):
        with tempfile.TemporaryDirectory() as t:
            env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
            subprocess.run(["git", "init", "-q", t], check=True, env=env)
            old, new = Path(t, "token=old.txt"), Path(t, "token=new.txt")
            old.write_text("x")
            before = e2e.checkout_state(Path(t))
            old.rename(new)
            after = e2e.checkout_state(Path(t))
            self.assertEqual(e2e.sanitize(before), e2e.sanitize(after))  # what a sanitized compare would see
            self.assertNotEqual(before, after)


def done(stdout: str, code: int, stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], code, stdout, stderr)


class Controls(unittest.TestCase):
    """A control counts only on the checker's own verdict after its preflight."""
    PRE = "PREFLIGHT bob AEIRSUV 11/66 8\n"

    def test_accepted(self):
        self.assertEqual(e2e.control_outcome(done(self.PRE + "OK\n", 0))[0], "accepted")

    def test_refused(self):
        r = done(self.PRE + 'FAIL illegal move: an exchange scored 3\n', 1)
        self.assertEqual(e2e.control_outcome(r), ("refused", "FAIL illegal move: an exchange scored 3"))

    def test_broken(self):
        cases = {
            "crash": done(self.PRE, 2, "panic: runtime error: index out of range\ngoroutine 1 [running]:"),
            "crash before preflight": done("", 2, "panic: nil map"),
            "failed replay": done("FAIL replay: PlayToTurn: the word RETAINSEL is phony\n", 1),
            "wrong position": done('FAIL the bot would search "bob AEI 0/0 1", not the expected "x"\n', 1),
            "bad check argument": done(self.PRE + 'FAIL -check score "x"\n', 1),
            "illegal verdict, no preflight": done("FAIL illegal move: an exchange scored 3\n", 1),
            "illegal verdict, odd exit": done(self.PRE + "FAIL illegal move: x\n", 2),
            "OK on a failing exit": done(self.PRE + "OK\n", 1),
            "nothing": done("", 0),
        }
        for name, r in cases.items():
            with self.subTest(name=name):
                self.assertEqual(e2e.control_outcome(r)[0], "broken")



# What Macondo's shell prints for the e2e script (cut from a real NWL23 run).
SHELL = """== gen opening
     Move                Leave  Score Equity
  1:  H2 ANESTRI                   66  66.00
  2:  H2 ANTSIER                   66  66.00
  3:  H2 NASTIER                   66  66.00
  4:  H2 RATINES                   66  66.00
  5:  H2 RETAINS                   66  66.00
== gen midgame
     Move                Leave  Score Equity
  1: 10F Y(I)N           AERTV     30  38.18
  2:  M9 NERVY           AT        34  36.36
  3:  C8 VAN(IT)Y        ERT       26  33.68
  4: F11 (EN)VY          AENRT     18  33.63
  5: M12 VARY            ENT       27  31.88
  6: M12 NAVY            ERT       24  31.68
== sim midgame
Sim winner: 10F Y.N
== sim bag3
  1:  M5 WEB             BEIO      27  24.13
  2:  M4 OWIE            BBE       23  18.39
  3:  3D WEBBIE(R)       O         18  16.52
  4:  2C BIBE            EOW       16  14.40
Sim winner:  3D WEBBIE.
== peg bag3
Winner:  3D WEBBIE.
Play                Wins    %Win    Spread   Outcomes                          
 3D WEBBIE(R)       103.5   39.96            👍: [?AL] [?AN] [ADS] 👎: [?LN] [?LO] [OSV]  
 M4 OWE             99.0    38.22            👍: [?AL] [?AN] 🤝: [AEN] 👎: [?LN] [OSV]  
 N4 EBB             ---     ---                                              ❌ 
❌ marks plays cut off early
[] brackets indicate order does not matter
== endgame
Best sequence has a spread difference (value) of +10 (exact)
Best move: 15E SNORED
== done
"""


class ShellChecks(unittest.TestCase):
    """REVIEW-477 item 11: a run passes only on real content in every section."""

    def test_a_real_run_passes(self):
        self.assertEqual(e2e.check_shell(e2e.sections(SHELL)), [])

    def test_incomplete_runs_fail(self):
        out = e2e.sections(SHELL)
        broken = {
            "gen body ERROR": ("gen opening", "ERROR: no engine\n"),
            "gen with fewer moves": ("gen midgame", "\n".join(out["gen midgame"].splitlines()[:4]) + "\n"),
            "sim without a winner": ("sim midgame", "Sim winner:\n"),
            "a winner only on the next line": ("sim bag3", "Sim winner:\n  3D WEBBIE.\n"),
            "an empty peg": ("peg bag3", ""),
            "a peg error": ("peg bag3", "ERROR: siuengine: the engine refused: bad-go peg\n"),
            "a peg with no winner": ("peg bag3", out["peg bag3"].replace("Winner:  3D WEBBIE.", "Winner:")),
            "a peg with every play cut": ("peg bag3", "\n".join(l for l in out["peg bag3"].splitlines() if "WEBBIE(R)" not in l and "OWE" not in l)),
            "a failed endgame": ("endgame", "failed\n"),
            "an endgame cut short": ("endgame", out["endgame"].replace("(exact)", "(estimated at the search's depth)")),
            "an endgame without its best move": ("endgame", out["endgame"].replace("Best move: 15E SNORED", "Best move:")),
        }
        for name, (section, body) in broken.items():
            with self.subTest(name=name):
                self.assertTrue(e2e.check_shell(dict(out, **{section: body})), name)
        for gone in ["done", "endgame"]:
            with self.subTest(missing=gone):
                self.assertTrue(e2e.check_shell({k: v for k, v in out.items() if k != gone}))



class DataPair(unittest.TestCase):
    """test_cli finds the word lists the way crab does (cli.md, Word lists)."""

    def test_the_first_complete_folder_and_each_layout(self):
        import test_cli
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            def touch(*parts):
                p = root.joinpath(*parts)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"x")
                return p
            missing, half, macondo = root / "missing", root / "half", root / "macondo"
            touch("half", "lexica", "gaddag", "LEX.kwg")
            kwg = touch("macondo", "lexica", "gaddag", "LEX.kwg")
            klv = touch("macondo", "strategy", "LEX", "leaves.klv2")
            dirs = f"{missing};{half} ; {macondo}"
            self.assertEqual(test_cli.data_pair(dirs, "LEX"), (kwg, klv))
            # lexica/LEX.klv2 comes before Macondo's leaves.
            first = touch("macondo", "lexica", "LEX.klv2")
            self.assertEqual(test_cli.data_pair(dirs, "LEX"), (kwg, first))
            self.assertIsNone(test_cli.data_pair(f"{missing};{half}", "LEX"))


class Registries(unittest.TestCase):
    """REVIEW-477 item 12: every list of codes agrees, so a missing or extra
    code fails here even if the fuzzer never provokes it."""
    ROOT = Path(__file__).resolve().parents[2]

    def rust_array(self, file: str, name: str) -> list[str]:
        text = (self.ROOT / file).read_text(encoding="utf-8")
        body = re.search(rf"const {name}: \[&str; (\d+)\] = \[(.*?)\];", text, re.S)
        self.assertIsNotNone(body, f"{name} in {file}")
        items = re.findall(r'"([^"]+)"', body[2])
        self.assertEqual(len(items), int(body[1]))
        return items

    def test_siu_codes(self):
        import fuzz
        rust = self.rust_array("crab_arena/src/cli/siu.rs", "CODES")
        self.assertEqual(set(rust), fuzz.SIU_CODES)
        siu = (self.ROOT / "docs/api/siu.md").read_text(encoding="utf-8")
        table = set(re.findall(r"^\| `(x-crab-[a-z-]+)` \|", siu[siu.index("## Errors"):siu.index("## Debug commands")], re.M))
        self.assertEqual(table, fuzz.X_CRAB_CODES)

    def test_ndjson_codes_and_commands(self):
        import json
        codes = json.loads((self.ROOT / "docs/api/schema/ndjson-v1/codes.json").read_text(encoding="utf-8"))
        self.assertEqual(self.rust_array("crab_arena/src/cli/json.rs", "CODES"), codes["error_codes"])
        self.assertEqual(self.rust_array("crab_arena/src/cli/json.rs", "COMMANDS"), codes["commands"])


if __name__ == "__main__":
    unittest.main()
