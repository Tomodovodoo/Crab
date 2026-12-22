"""Protocol fuzzer for `crab siu` and `crab json`.

Feeds seeded malformed and mutated commands and checks, after every one:
- crab is still alive and answers `isready` (it neither hung nor exited);
- every error it reports carries a documented code (docs/api/siu.md and
  docs/api/schema/ndjson-v1/codes.json);
- in json mode every line it writes validates against the output schema;
- at the end `quit` exits 0, and stderr shows no Rust panic.

    python fuzz.py --mode siu --iterations 2000 --seed 1
"""
from __future__ import annotations

import argparse
import json
import random
import sys

from crabproc import BAG3, ENDGAME, LEXICON, MIDGAME, OPENING, Crab, cgp

SIU_CODES = {"unknown-command", "bad-position", "bad-move", "bad-go", "bad-option", "unsupported-mode",
             "unsupported-result", "no-position", "busy", "no-result", "bad-tiles", "cannot-infer",
             "data-not-found", "unsupported-variant"}
# Crab's own, the table in docs/api/siu.md (Errors). Any other x-crab- code
# is undocumented.
X_CRAB_CODES = {"x-crab-data-invalid", "x-crab-data-read-failed", "x-crab-weights-unavailable",
                "x-crab-unsupported-rack-model", "x-crab-turn-failed", "x-crab-internal"}

POSITIONS = [OPENING, MIDGAME, BAG3, ENDGAME]
GO_WORDS = ["gen", "sim", "endgame", "auto", "infer", "peg", "movetime", "iterations", "candidates", "top", "seed",
            "threads", "depth", "stopcondition", "useinference", "firstwin", "only", "also", "x-crab-interval",
            "x-crab-time", "x-crab-inc", "x-crab-basetime",
            "cap", "leafbag", "id", "bogus"]
VALUES = ["0", "1", "-1", "7", "50", "99.9", "100", "1e9", "18446744073709551616", "abc", "", "nan", "8D.RETAINS",
          "pass", "ex.ABC", "ex.4", "phony.8D.RETAINS", "H8.(Q)I", "8G.S(CAT)TER", "rack.AEI", "8D.", ".", "?"]
JUNK = ["\x00", "\x7f", "é", "ß", "⊖", "\t", "​", "(", ")", "[", "]", "/", ";", "-", "=", "|", "\\", "\"", "{"]


def mutate(rng: random.Random, line: str) -> str:
    words = line.split(" ")
    for _ in range(rng.randint(1, 3)):
        op = rng.randrange(8)
        if op == 0 and words:
            del words[rng.randrange(len(words))]
        elif op == 1:
            words.insert(rng.randrange(len(words) + 1), rng.choice(VALUES + GO_WORDS))
        elif op == 2 and words:
            i = rng.randrange(len(words))
            w = words[i]
            if w:
                j = rng.randrange(len(w))
                words[i] = w[:j] + rng.choice(JUNK) + w[j + 1:]
        elif op == 3 and len(words) > 1:
            i, j = rng.randrange(len(words)), rng.randrange(len(words))
            words[i], words[j] = words[j], words[i]
        elif op == 4:
            words = words[: rng.randrange(len(words) + 1)]
        elif op == 5 and words:
            i = rng.randrange(len(words))
            words[i] = words[i] * rng.randint(2, 50)
        elif op == 6:
            words.append("".join(rng.choice(JUNK) for _ in range(rng.randint(1, 20))))
        else:
            words = [w.upper() if rng.random() < 0.5 else w for w in words]
    return " ".join(words).replace("\n", " ").replace("\r", " ")


def siu_seed_lines(rng: random.Random) -> list[str]:
    p = rng.choice(POSITIONS)
    return [
        f"position cgp {cgp(p)}",
        f"position cgp {cgp(p)} moves pass",
        f"go {rng.choice(['gen', 'sim', 'endgame', 'peg', 'auto'])} movetime 50 top 3",
        "go sim iterations 20 seed 3 also 8D.RETAINS",
        "setoption name Threads value 2",
        "setoption name Lexicon value " + LEXICON,
        "setoption name X-Crab-RackModel value bayesian:2",
        "result heatmap 8D.RETAINS 1",
        "siunewgame",
        "x-crab-cgp",
        "x-crab-gen",
    ]


def documented_siu(line: str) -> bool:
    words = line.split()
    if words[:3] != ["info", "string", "error"]:
        return True
    # An error line must name a code, and a documented one.
    return len(words) >= 4 and (words[3] in SIU_CODES or words[3] in X_CRAB_CODES)


def fuzz_siu(iterations: int, seed: int, verbose: bool = False) -> list[str]:
    rng = random.Random(seed)
    e = Crab("siu")
    failures: list[str] = []
    e.send("siu")
    e.read_until(lambda l: l == "siuok")
    e.send(f"setoption name Lexicon value {LEXICON}")
    for i in range(iterations):
        base = rng.choice(siu_seed_lines(rng))
        line = mutate(rng, base) if rng.random() < 0.9 else base
        e.send(line)
        e.send("stop")
        e.send("isready")
        try:
            got = e.read_until(lambda l: l == "readyok", timeout=20)
        except (TimeoutError, EOFError) as err:
            failures.append(f"#{i} {line!r}: no readyok ({err})")
            break
        for l in got:
            if not documented_siu(l):
                failures.append(f"#{i} {line!r}: undocumented error {l!r}")
        if verbose:
            print(i, repr(line), got[:-1][-2:], file=sys.stderr)
    e.send("quit")
    try:
        code = e.close(20)
        if code != 0:
            failures.append(f"exit status {code}")
    except Exception as err:  # noqa: BLE001
        failures.append(f"quit: {err}")
    if e.panicked():
        failures.append("panic: " + " | ".join(e.stderr[-5:]))
    return failures


def json_seeds(rng: random.Random) -> list[dict]:
    p = rng.choice(POSITIONS)
    return [
        {"cmd": "position", "cgp": cgp(p)},
        {"cmd": "go", "movetime": 50, "top": 2},
        {"cmd": "go", "iterations": 10, "seed": 2, "also": ["8D.RETAINS"]},
        {"cmd": "gen", "top": 3},
        {"cmd": "set", "threads": 2, "rack_model": "uniform"},
        {"cmd": "position", "gcg": "#player1 a A\n#player2 b B\n>a: AEINRST 8D RETAINS +66 66\n", "turn": 2},
        {"cmd": "play", "movetime": 50},
        {"cmd": "play", "time": 1000, "inc": 10, "movetime": 50},
        {"cmd": "isready", "id": "x"},
    ]


def mutate_json(rng: random.Random, obj: dict) -> str:
    obj = json.loads(json.dumps(obj))
    op = rng.randrange(9)
    keys = list(obj)
    if op == 0 and keys:
        obj.pop(rng.choice(keys))
    elif op == 1:
        obj[rng.choice(["movetime", "top", "cgp", "turn", "only", "id", "protocol_version", "zzz", "cmd"])] = \
            rng.choice([None, -1, 0, 1.5, 10**30, "", "x", [], {}, True, ["?"], "8D.RETAINS"])
    elif op == 2 and keys:
        k = rng.choice(keys)
        if isinstance(obj[k], str):
            obj[k] = mutate(rng, obj[k])
    elif op == 3:
        text = json.dumps(obj)
        cut = rng.randrange(len(text))
        return text[:cut]
    elif op == 4:
        return json.dumps(rng.choice([[], 1, "go", None, [obj]]))
    elif op == 5:
        return mutate(rng, json.dumps(obj))
    elif op == 6:
        obj["cmd"] = rng.choice(["GO", "go ", "", "position2", 7, None])
    elif op == 7:
        return json.dumps(obj) + rng.choice(["}", "{", " trailing", "\x00"])
    return json.dumps(obj)


def is_fz_readyok(line: str) -> bool:
    """The barrier's own reply: type readyok with id "fz", parsed."""
    try:
        m = json.loads(line)
    except ValueError:
        return False
    return isinstance(m, dict) and m.get("type") == "readyok" and m.get("id") == "fz"


def fuzz_json(iterations: int, seed: int, verbose: bool = False) -> list[str]:
    from test_ndjson import CODES, OUTPUT
    rng = random.Random(seed)
    e = Crab("json", "--lexicon", LEXICON)
    failures: list[str] = []

    def check(line: str, ctx: str):
        try:
            m = json.loads(line)
        except ValueError:
            failures.append(f"{ctx}: not JSON {line!r}")
            return None
        errs = list(OUTPUT.iter_errors(m))
        if errs:
            failures.append(f"{ctx}: schema {errs[0].message} in {line[:200]}")
        if m.get("type") == "error" and m.get("code") not in CODES:
            failures.append(f"{ctx}: undocumented code {m.get('code')}")
        return m

    check(e.read(30) or "", "hello")
    for i in range(iterations):
        line = mutate_json(rng, rng.choice(json_seeds(rng)))
        e.send(line)
        e.send('{"cmd":"stop"}')
        e.send('{"cmd":"isready","id":"fz"}')
        try:
            got = e.read_until(is_fz_readyok, timeout=20)
        except (TimeoutError, EOFError) as err:
            failures.append(f"#{i} {line!r}: no readyok ({err})")
            break
        for l in got:
            check(l, f"#{i} {line!r}")
        if verbose:
            print(i, repr(line), got[-2:], file=sys.stderr)
    e.send('{"cmd":"quit"}')
    try:
        code = e.close(20)
        if code != 0:
            failures.append(f"exit status {code}")
    except Exception as err:  # noqa: BLE001
        failures.append(f"quit: {err}")
    if e.panicked():
        failures.append("panic: " + " | ".join(e.stderr[-5:]))
    return failures


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["siu", "json", "both"], default="both")
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    failures = []
    if a.mode in ("siu", "both"):
        failures += [f"siu {f}" for f in fuzz_siu(a.iterations, a.seed, a.verbose)]
    if a.mode in ("json", "both"):
        failures += [f"json {f}" for f in fuzz_json(a.iterations, a.seed, a.verbose)]
    for f in failures[:50]:
        print("FAIL", f)
    print(f"{len(failures)} failures, {a.iterations} iterations per mode, seed {a.seed}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
