"""Run the open-protocols SIU conformance suite against crab.

The suite's own positions use lexica Crab's CI cannot have (CSW21, OSPD1,
NWL20). This writes substitutes in the suite's format: the same modes, on
real NWL23 positions from crab_arena/fixtures/search42.json, tagged with the
test lexicon ($CRAB_TEST_LEXICON). Crab does not check the words already on
the board, so the positions serve under the CI lexicon too.

    python run_open_protocols.py --open-protocols path/to/open-protocols
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from crabproc import BAG3, ENDGAME, LEXICON, MIDGAME, OPENING, crab_bin

PINNED = "ecc7871f4d54f85f30f439287ea015fe34b76572"

POSITIONS = [
    {"id": "opening-empty-board", "cgp": OPENING, "bag": 86, "modes": ["gen", "sim", "auto"],
     "source": "constructed: empty board, on-turn rack only"},
    {"id": "infer-after-opening-play", "cgp": "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0",
     "moves": ["8H.OX"], "bag": 86, "modes": ["infer"],
     "source": "the suite's own, opening OX for ZA, which ENABLE (the CI lexicon) lacks"},
    {"id": "midgame", "cgp": MIDGAME, "bag": 56, "modes": ["gen", "sim", "auto"], "source": "search42 game 0 turn 7"},
    {"id": "pre-endgame-three-in-bag", "cgp": BAG3, "bag": 3, "modes": ["gen", "sim", "peg", "auto"],
     "source": "search42 game 0 turn 22"},
    {"id": "endgame-empty-bag", "cgp": ENDGAME, "bag": 0, "modes": ["gen", "endgame", "auto"],
     "source": "search42 game 0 turn 23"},
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--open-protocols", required=True, type=Path)
    ap.add_argument("--movetime", type=int, default=1000)
    ap.add_argument("--timeout", type=float, default=15)
    a = ap.parse_args()
    head = subprocess.run(["git", "-C", str(a.open_protocols), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.returncode == 0 and head.stdout.strip() != PINNED:
        print(f"warning: open-protocols is at {head.stdout.strip()}, not the pinned {PINNED}", file=sys.stderr)
    suite = a.open_protocols / "siu" / "conformance"
    with tempfile.TemporaryDirectory() as tmp:
        pos = Path(tmp) / "positions.json"
        pos.write_text(json.dumps({"_comment": "Crab substitutes, see run_open_protocols.py",
                                   "positions": [dict(p, lexicon=LEXICON) for p in POSITIONS]}, indent=1))
        r = subprocess.run([sys.executable, str(suite / "siu_conformance.py"), "--positions", str(pos),
                            "--movetime", str(a.movetime), "--timeout", str(a.timeout), "--", crab_bin(), "siu"])
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
