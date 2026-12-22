"""Summaries of the continuous self-play loop.

  python tools/continuous_report.py ROOT swap         latest swap record, compact
  python tools/continuous_report.py ROOT window MIN   throughput over the last MIN minutes
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from continuous_loop import Loop  # noqa: E402
from continuous_selfplay import legacy_names  # noqa: E402


def cname(r: dict, names: dict) -> str:
    return r.get("candidate_name") or names.get(r["candidate_generation"], f"gen{r['candidate_generation']}")


def paired(r: dict) -> str:
    """Parent against new checkpoint on the same rolling-holdout games, and fit seconds."""
    p, h = (r.get("parent_holdout") or {}).get("pooled"), (r.get("holdout") or {}).get("pooled")
    if not p or not h:
        return ""
    return (f"; paired holdout Brier {h['brier'] - p['brier']:+.4f}, LL {h['log_loss'] - p['log_loss']:+.4f}"
            f"; fit {r.get('fit_seconds') or 0:.0f} s")


def bands(m: dict | None) -> str:
    if not m:
        return "n/a"
    return "; ".join(f"{b} Brier {v['brier']:.4f} LL {v['log_loss']:.4f} (n={v['rows']})" for b, v in m["by_band"].items())


def main() -> None:
    root, what = Path(sys.argv[1]), sys.argv[2]
    if what == "swap":
        lines = (root / "swaps.jsonl").read_text().splitlines()
        r = json.loads(lines[-1])
        w = r["window"] or {}
        c = r["checks"]
        print(f"Swap to {cname(r, legacy_names(root))} (fit {r['fit']}), swap {r['swap_seconds']:.0f} s.")
        if not w:
            print("No window stats (record rebuilt after a crash).")
        else:
            print(f"Window {w['hours']:.2f} h: {w['games_per_hour']:.0f} games/h ({w['whole']} whole, {w['suffix']} suffix), "
                  f"{w['rows_per_hour']:.0f} rows/h, GPU {w['gpu_util_mean_pct'] or 0:.0f}%, CPU {w['cpu_mean_pct'] or 0:.0f}%, "
                  f"GPU memory peak: loop processes {w['loop_gpu_memory_peak_mib']:.0f} MiB, "
                  f"whole card {w.get('card_memory_peak_mib', 0):.0f} MiB.")
        print(f"Floor: archive LL {c['archive_log_loss'][0]:.4f} vs gen0 {c['archive_log_loss'][1]:.4f}; "
              f"proof LL {c['proof_log_loss'][0]:.4f} vs gen0 {c['proof_log_loss'][1]:.4f}; engine {r['engine']}.")
        print(f"Fit {r['fit_seconds']:.0f} s at {r['examples_s']:.0f} ex/s on {r['slice_rows']} rows.")
        print(f"Rolling eval before: {bands(r.get('parent_holdout'))}")
        print(f"Rolling eval after:  {bands(r.get('holdout'))}")
    elif what == "line":
        # One line per swap: gen, archive LL vs gen0 and previous actor, holdout Brier pooled
        # and at bag 0, games/hour since the last swap, whole-card peak.
        swaps = [json.loads(l) for l in (root / "swaps.jsonl").read_text().splitlines()]
        g0 = json.loads((root / "archive-eval-gen0.json").read_text())["metrics"]["pooled"]["log_loss"]
        names = legacy_names(root)
        for i, r in enumerate(swaps[-int(sys.argv[3]) if len(sys.argv) > 3 else -1:]):
            idx = swaps.index(r)
            prev = swaps[idx - 1]["checks"]["archive_log_loss"][0] if idx > 0 else g0
            ll = r["checks"]["archive_log_loss"][0]
            h = r["holdout"]
            w = r["window"]
            # A swap record rebuilt after a supervisor crash has no window stats.
            window = (f"{w['games_per_hour']:.0f} games/h since last swap; card peak {w.get('card_memory_peak_mib', 0):.0f} MiB"
                      if w else "no window stats (record rebuilt after a crash)")
            print(f"{cname(r, names)}: archive LL {ll:.4f} (gen0 {g0:.4f}, {ll - g0:+.4f}; prev {prev:.4f}, {ll - prev:+.4f}); "
                  f"holdout Brier {h['pooled']['brier']:.4f}, bag0 {h['by_band'].get('0', {}).get('brier', float('nan')):.4f}; "
                  + window + paired(r))
    elif what == "window":
        minutes = float(sys.argv[3])
        loop = Loop.__new__(Loop)
        loop.root = root
        now = time.time()
        print(json.dumps(loop.window_report(now - minutes * 60, now), indent=1))


if __name__ == "__main__":
    main()
