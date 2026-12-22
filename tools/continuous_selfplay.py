"""Runs the self-play training of CrabNet: play games, train, check, swap the network in.

This does not run from a public checkout. It expects the games that our first network
("gen0") played, in the cache folder, and that network itself. docs/training.md explains
the method and says which parts work.

Commands
  seed ROOT                 take gen0's games as the starting games, and set some aside
                            for validation and for a fixed test file (the archive).
  baseline ROOT             score gen0 on the archive. Later networks are compared with it.
  run ROOT                  play, train after every N games, check the new network, use it.

The loop owns GPU 0. It launches only its own processes and stops only those.
Every split is by source game: a suffix game inherits its source's split.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pipeline_config

HOME = Path.home()
# The cache and the NWL23 files, resolved as tools/pipeline_config.py documents:
# CRAB_KWG/CRAB_KLV, CRAB_DATA, <cache>/pipeline.toml, Macondo or MAGPIE data, <cache>/NWL23.
CACHE = pipeline_config.cache()
try:
    KWG, KLV, DATA_SOURCE = pipeline_config.nwl23()
    DATA_ERROR = None
except FileNotFoundError as missing:
    KWG = KLV = DATA_SOURCE = None
    DATA_ERROR = str(missing)


def require_data() -> None:
    """Stop with the resolver's message when no NWL23 files were found."""
    if DATA_ERROR:
        sys.exit(DATA_ERROR)
GEN0 = CACHE / "hill1-2460a7b0" / "fit" / "gen0-ema.bin"
GEN0_SHA = "60b3a2d5ff07476d75a8b0b32d1c52e111a0d0c9fd202d6d46737862a3667548"
SERIES = CACHE / "searching-teacher-series" / "waves"
SEED_WAVES = range(7, 37)
# Rung-2 gen0 waves use a different search shape, so they never train. Their played
# lines and settled outcomes are valid archive labels for the floor.
ARCHIVE_ONLY_WAVES = range(1, 7)
TARGET = CACHE / "continuous-selfplay-target" / "release"
TORCH_LIB = HOME / "AppData" / "Local" / "Programs" / "Python" / "Python314" / "Lib" / "site-packages" / "torch" / "lib"

HOLDOUT_PERCENT = 5          # rolling eval, by source game
ARCHIVE_BUCKET = range(5, 10)  # seed-wave sources reserved for the frozen archive
ARCHIVE_PER_BAND = 1700      # five bands -> about 8.5k positions
BANDS = ("0", "2-7", "8-14", "15-30", "31+")

# Sanity floor. A checkpoint becomes the actor only if its archive outcome log loss
# and proof-row log loss are each no more than FLOOR_MARGIN_NATS worse than gen0's.
# Justification (confirmed by `baseline`): the gap between gen0 and a constant 0.5
# predictor on the archive is several tenths of a nat, while the game-clustered SE of
# a paired difference on ~8.5k positions is under 0.005. 0.03 nats is about six SE
# above noise and well under a quarter of the constant-predictor gap, so it only trips
# on a broken net, never on ordinary drift between updates.
FLOOR_MARGIN_NATS = 0.03

MEMORY_LIMIT_MIB = 7.0 * 1024


# Continuous checkpoints are named by the loop games registered before their fit started.
# genN is reserved for milestones promoted by head-to-head games; gen0 keeps its name.
LEGACY_NAMES = {0: "gen0"}


def ckpt_name(games: int) -> str:
    return f"ckpt-{games:06d}g"


def complete_jsonl(path: Path) -> list[dict]:
    """Rows of a JSONL file another process is appending to: only lines ended by a newline,
    so a half-written last line is skipped rather than parsed."""
    text = path.read_text(errors="replace")
    return [json.loads(line) for line in text[:text.rfind(chr(10)) + 1].splitlines() if line.strip()]


def legacy_names(root: Path) -> dict[int, str]:
    """Games-played names of actors promoted before the supervisor stored names: the loop games
    registered in buffer.jsonl up to each fit's start line in loop.log."""
    names = dict(LEGACY_NAMES)
    try:
        starts = {}
        for line in (root / "loop.log").read_text(errors="replace").splitlines():
            parts = line.split()
            if len(parts) > 3 and parts[1] == "fit" and parts[3] == "started":
                starts[int(parts[2])] = parts[0]
        gens = {}
        for r in complete_jsonl(root / "swaps.jsonl"):
            gens[r["fit"]] = r["candidate_generation"]
        times = sorted(e["time"] for e in complete_jsonl(root / "buffer.jsonl")
                       if str(e.get("origin", "")).startswith("b"))
    except OSError:
        return names
    for fit, gen in gens.items():
        if gen not in names and fit in starts:
            names[gen] = ckpt_name(bisect.bisect_right(times, starts[fit]))
    return names


def name_of(actor: dict, names: dict[int, str] | None = None) -> str:
    return actor.get("name") or (names or LEGACY_NAMES).get(actor["generation"], f"gen{actor['generation']}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bucket(source: int) -> int:
    return int(hashlib.sha256(f"continuous-split:{source}".encode()).hexdigest()[:8], 16) % 100


def split_of(source: int, seed_wave: bool) -> str:
    b = bucket(source)
    if b < HOLDOUT_PERCENT:
        return "holdout"
    if seed_wave and b in ARCHIVE_BUCKET:
        return "archive"
    return "train"


def band(bag: int) -> str:
    if bag == 0:
        return "0"
    if bag <= 7:
        return "2-7"
    if bag <= 14:
        return "8-14"
    if bag <= 30:
        return "15-30"
    return "31+"


# Called with a message whenever a file operation needed a retry. The supervisor points it at its log.
on_retry = None


def retry_shared(op, what: str, tries: int = 10, wait: float = 0.2):
    """Run op, retrying on PermissionError. On Windows a reader that opened the file without
    FILE_SHARE_DELETE (plain Python open, as the dashboard does) blocks os.replace onto it while
    it holds the handle, so the writer waits up to about 2 s instead of crashing."""
    for attempt in range(1, tries + 1):
        try:
            result = op()
        except PermissionError:
            if attempt == tries:
                raise
            time.sleep(wait)
            continue
        if attempt > 1 and on_retry is not None:
            on_retry(f"{what} succeeded on try {attempt} after PermissionError")
        return result


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1))
    retry_shared(lambda: os.replace(tmp, path), f"replace {path.name}")


def append_jsonl(path: Path, value) -> None:
    line = json.dumps(value) + "\n"

    def op():
        with open(path, "a") as f:
            f.write(line)
    retry_shared(op, f"append {path.name}")


def game_source(manifest: dict) -> int:
    entry = manifest.get("entry")
    return int(entry["source_seed"]) if entry else int(manifest["seed"])


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------- seeding

def seed(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    buffer = root / "buffer.jsonl"
    if buffer.exists():
        sys.exit("buffer already seeded")
    entries, archive_games = [], []
    for wave in SEED_WAVES:
        raw = SERIES / str(wave) / "raw"
        if not (SERIES / str(wave) / "generation.json").exists():
            print(f"skip wave {wave}: no completed generation receipt")
            continue
        for d in sorted(raw.glob("game-*")):
            mf = d / "manifest.json"
            if not mf.exists():
                continue
            m = json.loads(mf.read_text())
            if m.get("rung") != 4 or m.get("checkpoint") != GEN0_SHA:
                continue
            src = game_source(m)
            s = split_of(src, True)
            e = {"dir": str(d), "seed": m["seed"], "source": src, "split": s, "origin": f"wave{wave}",
                 "actor": GEN0_SHA, "stream": "suffix" if m.get("entry") else "whole"}
            if s == "archive":
                archive_games.append(e)
            else:
                entries.append(e)
    for wave in ARCHIVE_ONLY_WAVES:
        for d in sorted((SERIES / str(wave) / "raw").glob("game-*")):
            mf = d / "manifest.json"
            if not mf.exists():
                continue
            m = json.loads(mf.read_text())
            if m.get("checkpoint") != GEN0_SHA:
                continue
            archive_games.append({"dir": str(d), "source": game_source(m)})
    # Frozen archive: stratified by band, played-line rows labelled with settled or exact outcomes.
    rng = random.Random(20261208)
    pools = {b: [] for b in BANDS}
    for e in archive_games:
        for line in open(Path(e["dir"]) / "searched.jsonl"):
            r = json.loads(line)
            if not r["played"] or r["root_bag"] == 1:
                continue
            r["source_seed"] = e["source"]
            pools[band(r["root_bag"])].append(r)
    archive = []
    for b in BANDS:
        rng.shuffle(pools[b])
        archive.extend(pools[b][:ARCHIVE_PER_BAND])
    rng.shuffle(archive)
    apath = root / "archive.jsonl"
    with open(apath, "w") as f:
        for r in archive:
            f.write(json.dumps(r) + "\n")
    with open(buffer, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    counts = {}
    for e in entries:
        counts[e["split"]] = counts.get(e["split"], 0) + 1
    meta = {"created": utc(), "seed_waves": [SEED_WAVES.start, SEED_WAVES.stop - 1], "games": counts,
            "archive_games": len(archive_games), "archive_rows": len(archive),
            "archive_rows_by_band": {b: min(len(pools[b]), ARCHIVE_PER_BAND) for b in BANDS},
            "archive_sha256": sha256(apath), "holdout_percent": HOLDOUT_PERCENT,
            "archive_sources": "rung-2 waves 1-6 (never trained) plus rung-4 bucket 5-9",
            "split_rule": "sha256('continuous-split:'+source) mod 100: <5 holdout, 5-9 archive (seed waves only), else train"}
    write_json(root / "seed.json", meta)
    print(json.dumps(meta, indent=1))


def append_waves(root: Path, waves: list[int]) -> None:
    """Add games that gen0 finished after `seed` to the buffer.
    Archive-bucket sources stay out of training; the frozen archive is not changed."""
    known = {json.loads(l)["dir"] for l in open(root / "buffer.jsonl")}
    added = skipped = 0
    for wave in waves:
        if not (SERIES / str(wave) / "generation.json").exists():
            print(f"skip wave {wave}: no completed generation receipt")
            continue
        for d in sorted((SERIES / str(wave) / "raw").glob("game-*")):
            mf = d / "manifest.json"
            if str(d) in known or not mf.exists():
                continue
            m = json.loads(mf.read_text())
            if m.get("rung") != 4 or m.get("checkpoint") != GEN0_SHA:
                continue
            src = game_source(m)
            s = split_of(src, True)
            if s == "archive":
                skipped += 1
                continue
            append_jsonl(root / "buffer.jsonl", {"dir": str(d), "seed": m["seed"], "source": src, "split": s,
                                                 "origin": f"wave{wave}", "actor": GEN0_SHA,
                                                 "stream": "suffix" if m.get("entry") else "whole"})
            added += 1
    print(json.dumps({"added": added, "archive_bucket_skipped": skipped}))


def env() -> dict:
    e = dict(os.environ)
    e["PATH"] = f"{TORCH_LIB};{e['PATH']}"
    return e


IDLE = 0x00000040
BELOW_NORMAL = 0x00004000


def baseline(root: Path, checkpoint: Path = GEN0, name: str = "gen0") -> dict:
    require_data()
    out = root / f"archive-eval-{name}.json"
    subprocess.run([str(TARGET / "searched-fit.exe"), "--continuous-eval", str(KWG), str(KLV), str(checkpoint),
                    str(root / "archive.jsonl"), str(out)], check=True, env=env(), creationflags=BELOW_NORMAL,
                   stdout=subprocess.DEVNULL)
    return json.loads(out.read_text())


if __name__ == "__main__":
    cmd, rootarg = sys.argv[1], Path(sys.argv[2])
    if cmd == "seed":
        seed(rootarg)
    elif cmd == "append":
        append_waves(rootarg, [int(w) for w in sys.argv[3:]])
    elif cmd == "baseline":
        r = baseline(rootarg, Path(sys.argv[3]) if len(sys.argv) > 3 else GEN0, sys.argv[4] if len(sys.argv) > 4 else "gen0")
        print(json.dumps(r["metrics"], indent=1))
    elif cmd == "run":
        require_data()
        from continuous_loop import run  # noqa: E402
        run(rootarg)
    else:
        sys.exit(__doc__)
