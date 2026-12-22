"""Build the conformance tests' lexicon from the public-domain ENABLE list.

NWL23 and CSW24 may not be redistributed, so CI cannot use them. ENABLE's
authors placed it in the public domain; its release notice credits them and
records the dedication: https://sources.debian.org/src/scowl/6-2/r/enable/README/.
The pinned copy below is dolph/dictionary's mirror, checked by SHA-256. This makes
`NWLCI.kwg` and `NWLCI.klv2` from ENABLE (enable1.txt, public domain) with
MAGPIE's converter. The name starts with NWL only so that MAGPIE and Macondo
infer the English tile distribution from it. The leave file values every
leave at 0, except one, so that it is a valid KLV2.

    python ci_lexicon.py --magpie path/to/magpie --out data [--words enable1.txt]

The result is a data folder in Macondo's layout (`lexica/gaddag/NWLCI.kwg`,
`lexica/NWLCI.klv2`), which Crab, Macondo and MAGPIE all read.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

ENABLE_URL = "https://raw.githubusercontent.com/dolph/dictionary/233d25a56b9ac8bef906916ccf091a976995cce0/enable1.txt"
ENABLE_SHA256 = "3f16130220645692ed49c7134e24a18504c2ca55b3c012f7290e3e77c63b1a89"
NAME = "NWLCI"

# The standard board and the English distribution, in MAGPIE's data formats.
LAYOUT = (
    "7, 7\n=  '   =   '  =\n -   \"   \"   - \n  -   ' '   -  \n'  -   '   -  '\n    -     -    \n"
    " \"   \"   \"   \" \n  '   ' '   '  \n=  '   -   '  =\n  '   ' '   '  \n \"   \"   \"   \" \n"
    "    -     -    \n'  -   '   -  '\n  -   ' '   -  \n -   \"   \"   - \n=  '   =   '  ="
)
# letter, count, points, vowel
DIST = [("?", 2, 0, 0)] + [
    (c, n, p, v) for c, n, p, v in zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        [9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1],
        [1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10],
        [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    )
]


def words(path: Path | None, cache: Path) -> list[str]:
    if path is None:
        path = cache / "enable1.txt"
        if not path.exists():
            with urllib.request.urlopen(ENABLE_URL, timeout=60) as r:
                path.write_bytes(r.read())
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != ENABLE_SHA256:
        raise SystemExit(f"{path}: sha256 {digest}, expected {ENABLE_SHA256}")
    return [w.strip().upper() for w in data.decode("ascii").splitlines() if 2 <= len(w.strip()) <= 15]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--magpie", required=True, help="the magpie executable")
    ap.add_argument("--out", required=True, type=Path, help="data folder to write")
    ap.add_argument("--words", type=Path, help="enable1.txt (downloaded and checked if absent)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        (root / "layouts").mkdir(parents=True)
        (root / "letterdistributions").mkdir()
        (root / "lexica").mkdir()
        (root / "layouts" / "standard15.txt").write_text(LAYOUT, newline="\n")
        (root / "letterdistributions" / "english.csv").write_text(
            "".join(f"{c},{c.lower() if c != '?' else '?'},{n},{p},{v}\n" for c, n, p, v in DIST), newline="\n")
        (root / "letterdistributions" / "english").write_text(
            "".join(f"{c},{n},{p},{v}\n" for c, n, p, v in DIST), newline="\n")
        ws = words(a.words, a.out)
        (root / "lexica" / f"{NAME}.txt").write_text("\n".join(ws) + "\n", newline="\n")
        (root / "lexica" / f"{NAME}.csv").write_text("AEINST,1.5\n", newline="\n")
        for kind in ["text2kwg", "csv2klv"]:
            r = subprocess.run([a.magpie, "convert", kind, NAME, "-path", str(root)], capture_output=True, text=True)
            if r.returncode != 0 or "error" in (r.stdout + r.stderr).lower():
                raise SystemExit(f"magpie convert {kind}: {r.returncode}\n{r.stdout}\n{r.stderr}")
        (a.out / "lexica" / "gaddag").mkdir(parents=True, exist_ok=True)
        shutil.copy(root / "lexica" / f"{NAME}.kwg", a.out / "lexica" / "gaddag" / f"{NAME}.kwg")
        shutil.copy(root / "lexica" / f"{NAME}.kwg", a.out / "lexica" / f"{NAME}.kwg")
        shutil.copy(root / "lexica" / f"{NAME}.klv2", a.out / "lexica" / f"{NAME}.klv2")
    print(f"{NAME}: {len(ws)} words -> {a.out}")


if __name__ == "__main__":
    main()
