"""The continuous self-play loop. Started through `continuous_selfplay.py run ROOT`.

Settings live in ROOT/loop.json and are re-read every poll, so throughput knobs
(workers, fast budget, block length) apply at the next block without a restart.
Files under ROOT that steer or report: STOP (stop at once; also written when GPU memory
runs out), PAUSE (finish the running games, then wait; you or the loop make it), PAUSE.eval
(a test match has the GPU), FAULT-*.json (something failed) and FLOOR-*.json (a new network
did not pass the check).
"""
from __future__ import annotations

import calendar
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import continuous_selfplay
from continuous_selfplay import (BELOW_NORMAL, FLOOR_MARGIN_NATS, GEN0, GEN0_SHA, KLV, KWG, MEMORY_LIMIT_MIB, ckpt_name, name_of,
                                 SERIES, TARGET, append_jsonl, baseline, env, sha256, split_of, utc, write_json)

DEFAULTS = {
    "workers": 24,
    "streams": 3,               # producer processes kept live at once (each runs "workers" games)
    "threads": 12,
    "pin": True,
    "natural_shape": True,
    "producer_env": {"CRAB_BROKER_FILL_US": "2000", "CRAB_BROKER_PIPELINE": "1"},
    "batch": 128,
    "explore_turns": 4,
    "explore_margin": 0.02,
    "suffix_share": 0.25,       # of games
    "suffixes_per_source": 8,
    "entry_bag": 20,
    "block_minutes": 20,
    "block_games": 3000,        # seed allowance per block; blocks end by time or swap
    "stagger": False,           # True: hold the next block until the old one is below half its workers
    "fit_games": 2500,
    "fit_at_start": True,
    "hold_swaps": False,
    "fit_exclusive": False,
    "fit_streams": 2,           # producer processes allowed while a fit or floor check runs     # True: drain producers before a fit and resume after the floor        # True: a passing candidate waits in state["held"] until this is cleared       # first update on the seed buffer as soon as the loop starts
    "fit_passes": 1,
    "fit_lr": 1e-4,
    "fit_slice_rows": 60000,
    "fit_recent_games": 2500,      # half the slice from the newest games
    "fit_recent_fraction": 0.5,
    "buffer_games": 75000,
    "holdout_eval_games": 400,
    "floor_engine_seconds": 120,
}
WHOLE_BASE = 7_300_000_000_000_000


BIN_DIR = [str(TARGET)]  # replaced from loop.json "bin_dir" at every poll


def exe(name: str) -> list[str]:
    """The release binary, or a Python stand-in under CRAB_LOOP_FAKE for dry runs off the card."""
    fake = os.environ.get("CRAB_LOOP_FAKE")
    if fake:
        return [sys.executable, str(Path(fake) / f"{name}.py")]
    return [str(Path(BIN_DIR[0]) / f"{name}.exe")]
POLL = 5


def stagger_ready(blocks: list[dict], status, stagger: bool) -> bool:
    """A new block may start unless stagger is on and some DRAINING block still has
    more than half its workers busy. Live blocks never hold back a new stream."""
    if not stagger:
        return True
    for b in blocks:
        if "drain_at" not in b:
            continue
        s = status(b)
        if s and s.get("active_workers", 0) > s.get("workers", 1) / 2:
            return False
    return True


class Adopted:
    """A producer block started by an earlier supervisor, tracked by PID."""

    def __init__(self, pid: int, out: Path):
        import psutil
        self.pid, self.out = pid, out
        self.p = psutil.Process(pid)
        self.returncode = None

    def poll(self):
        if self.returncode is None and not self.p.is_running():
            self.returncode = 0 if list(self.out.glob("receipt-*.json")) else 1
        return self.returncode

    def kill(self):
        try:
            self.p.kill()
        except Exception:  # noqa: BLE001
            pass


class Loop:
    def __init__(self, root: Path):
        self.root = root
        self.state_path = root / "state.json"
        self.stop = root / "STOP"
        self.pause = root / "PAUSE"
        self.eval_pause = root / "PAUSE.eval"
        if not (root / "loop.json").exists():
            write_json(root / "loop.json", DEFAULTS)
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {
            "actor": {"generation": 0, "path": str(GEN0), "sha256": GEN0_SHA, "since": utc()},
            "actors": [{"generation": 0, "path": str(GEN0), "sha256": GEN0_SHA, "since": utc()}],
            "block": 0, "next_seed": WHOLE_BASE, "games": 0, "games_at_last_fit": 0, "fits": 0,
            "last_swap_unix": time.time(), "floor_failures": 0, "started_fit_at_start": False}
        (root / "actors").mkdir(exist_ok=True)
        (root / "games").mkdir(exist_ok=True)
        (root / "fits").mkdir(exist_ok=True)
        self.known = {json.loads(l)["dir"] for l in open(root / "buffer.jsonl")}
        self.blocks: list[dict] = []   # running producer blocks
        self.fit: dict | None = None
        self.floor: dict | None = None
        self.gen0_archive = json.loads((root / "archive-eval-gen0.json").read_text())["metrics"]["pooled"]
        self.log = open(root / "loop.log", "a", buffering=1)
        continuous_selfplay.on_retry = self.say
        self.adopt()

    def adopt(self) -> None:
        """Take over producer blocks that an earlier supervisor left running."""
        import psutil
        path = self.root / "blocks.jsonl"
        if not path.exists():
            return
        for line in path.read_text().splitlines():
            b = json.loads(line)
            try:
                p = psutil.Process(b["pid"])
                alive = p.is_running() and b["dir"].lower() in " ".join(p.cmdline()).lower()
            except Exception:  # noqa: BLE001
                alive = False
            if alive:
                b["proc"] = Adopted(b["pid"], Path(b["dir"]))
                if (Path(b["dir"]) / "DRAIN").exists():
                    b["drain_at"] = time.time()
                self.blocks.append(b)
                self.say(f"adopted running block {b['block']} pid {b['pid']}")

    # -------------------------------------------------------------- utilities
    def cfg(self) -> dict:
        c = dict(DEFAULTS)
        c.update(json.loads((self.root / "loop.json").read_text()))
        BIN_DIR[0] = c.get("bin_dir") or str(TARGET)
        return c

    def say(self, msg: str) -> None:
        self.log.write(f"{utc()} {msg}\n")

    def save(self) -> None:
        write_json(self.state_path, self.state)

    def flag(self, kind: str, body: dict) -> None:
        body = {"time": utc(), **body}
        write_json(self.root / f"{kind}-{int(time.time())}.json", body)
        append_jsonl(self.root / "events.jsonl", {"kind": kind, **body})
        if kind in ("FAULT", "FLOOR"):
            # One line per alert; a watcher can follow this file.
            with open(self.root / "faults.log", "a") as f:
                f.write(f"{body['time']} {kind} {json.dumps(body)[:600]}" + chr(10))
        self.say(f"{kind}: {json.dumps(body)[:400]}")

    # -------------------------------------------------------------- producer blocks
    def roster(self, n: int) -> list[str]:
        """Newest completed whole games, loop games first, then the gen0 seed waves."""
        whole = []
        for line in open(self.root / "buffer.jsonl"):
            e = json.loads(line)
            if e["stream"] == "whole" and e["split"] != "archive":
                whole.append(e["dir"])
        return whole[-n:][::-1]

    def launch(self) -> None:
        c = self.cfg()
        self.state["block"] += 1
        b = self.state["block"]
        out = self.root / "games" / f"b{b:05d}"
        out.mkdir(parents=True, exist_ok=True)
        games = c["block_games"]
        suffix = int(round(games * c["suffix_share"]))
        sources = -(-suffix // c["suffixes_per_source"])
        roster = self.roster(sources)
        suffix = min(suffix, len(roster) * c["suffixes_per_source"])
        whole = games - suffix
        (out / "roster.json").write_text(json.dumps(roster))
        first = self.state["next_seed"]
        self.state["next_seed"] += games
        actor = self.state["actor"]
        args = exe("searched-produce") + ["--continuous", str(KWG), str(KLV), actor["path"], str(out),
                str(b), str(first), str(games), str(c["workers"]), str(c["batch"]),
                "--whole", str(whole),
                "--explore-turns", str(c["explore_turns"]), "--explore-margin", str(c["explore_margin"]),
                "--drain-file", str(out / "DRAIN"), "--status-file", str(out / "status.json"),
                "--seconds", str(int(c["block_minutes"] * 60)), "--threads", str(c["threads"]),
                "--pin", "true" if c["pin"] else "false",
                "--natural-shape", "true" if c["natural_shape"] else "false"]
        if suffix:
            args += ["--entry-roster", str(out / "roster.json"), "--entry-bag", str(c["entry_bag"]),
                     "--suffixes", str(c["suffixes_per_source"])]
        e = env()
        e["CRAB_SCORER_STOP_FILE"] = str(self.stop)
        e.update({k: str(v) for k, v in c["producer_env"].items()})
        proc = subprocess.Popen(args, env=e, stdout=open(out / "producer.out", "ab"),
                                stderr=open(out / "producer.err", "ab"))
        block = {"block": b, "dir": str(out), "pid": proc.pid, "proc": proc, "actor": actor["generation"],
                 "actor_sha256": actor["sha256"], "start": time.time(), "first": first, "whole": whole,
                 "suffix": suffix, "settings": {k: c[k] for k in ("workers", "threads", "pin", "natural_shape", "producer_env", "batch",
                                                               "explore_turns")} | {"budget": "classes by bag band (searched-produce CLASSES/MIX)"}}
        self.blocks.append(block)
        append_jsonl(self.root / "blocks.jsonl", {k: v for k, v in block.items() if k != "proc"} | {"time": utc()})
        self.save()
        self.say(f"launched block {b} pid {proc.pid} actor {name_of(actor)} whole {whole} suffix {suffix}")

    def status(self, block: dict) -> dict:
        try:
            return json.loads((Path(block["dir"]) / "status.json").read_text())
        except (OSError, ValueError):
            return {}

    def drain(self, block: dict) -> None:
        p = Path(block["dir"]) / "DRAIN"
        if not p.exists():
            p.write_text(utc())
            block["drain_at"] = time.time()
            self.say(f"drain block {block['block']}")

    def register(self) -> int:
        new = 0
        # The newest block directories, including blocks started by an earlier supervisor.
        dirs = sorted((self.root / "games").glob("b*"))[-6:]
        for bdir in dirs:
            block = {"block": int(bdir.name[1:]), "dir": str(bdir)}
            for d in bdir.glob("game-*"):
                key = str(d)
                if key in self.known or not (d / "manifest.json").exists():
                    continue
                m = json.loads((d / "manifest.json").read_text())
                entry = m.get("entry")
                src = int(entry["source_seed"]) if entry else int(m["seed"])
                if entry:
                    # Suffix games inherit their source's split; seed-wave sources keep theirs.
                    split = self.source_split(src, entry.get("source_game", ""))
                else:
                    split = split_of(src, False)
                append_jsonl(self.root / "buffer.jsonl", {"dir": key, "seed": m["seed"], "source": src, "split": split,
                                                          "origin": f"b{block['block']}", "actor": m["checkpoint"],
                                                          "stream": "suffix" if entry else "whole", "rows": m["rows"],
                                                          "turns": m["turns"], "time": utc()})
                self.known.add(key)
                new += 1
        self.state["games"] += new
        return new

    def source_split(self, src: int, source_game: str) -> str:
        seed_wave = str(SERIES) .lower() in source_game.lower()
        s = split_of(src, seed_wave)
        return "holdout" if s == "archive" else s  # never train on an archive source's suffix

    # -------------------------------------------------------------- fit, floor, swap
    def start_fit(self) -> None:
        c = self.cfg()
        entries = [json.loads(l) for l in open(self.root / "buffer.jsonl")]
        train = [e["dir"] for e in entries if e["split"] == "train"][-c["buffer_games"]:]
        holdout = [e["dir"] for e in entries if e["split"] == "holdout"][-c["holdout_eval_games"]:]
        n = self.state["fits"] + 1
        gen = self.state["actor"]["generation"] + 1
        fdir = self.root / "fits" / f"fit{n:04d}"
        fdir.mkdir(parents=True, exist_ok=True)
        state = self.state["actor"].get("state")
        config = {"parent": self.state["actor"]["path"], "kwg": str(KWG), "klv": str(KLV), "train": train,
                  **({"parent_state": state} if state and Path(state).exists() else {}),
                  "holdout": holdout, "archive": str(self.root / "archive.jsonl"), "lr": c["fit_lr"],
                  "passes": c["fit_passes"], "slice_rows": c["fit_slice_rows"],
                  "recent_games": c["fit_recent_games"], "recent_fraction": c["fit_recent_fraction"], "seed": 7_000 + n, "generation": gen}
        write_json(fdir / "config.json", config)
        proc = subprocess.Popen(exe("searched-fit") + ["--continuous-fit", str(fdir / "config.json"),
                                 str(fdir / "out")], env=env(), stdout=open(fdir / "fit.out", "ab"),
                                stderr=open(fdir / "fit.err", "ab"), creationflags=BELOW_NORMAL)
        self.fit = {"n": n, "gen": gen, "dir": fdir, "proc": proc, "start": time.time(), "games": self.state["games"]}
        self.state["games_at_last_fit"] = self.state["games"]
        self.state["fits"] = n
        self.save()
        self.say(f"fit {n} started pid {proc.pid}: {len(train)} train games, {len(holdout)} holdout games")

    def finish_fit(self) -> None:
        f, self.fit = self.fit, None
        rc = f["proc"].returncode
        report_path = f["dir"] / "out" / "report.json"
        if rc != 0 or not report_path.exists():
            self.state["floor_failures"] += 1
            self.flag("FLOOR", {"fit": f["n"], "result": "fail", "reason": f"fit exited {rc} (non-finite output or fault)",
                                "actor_kept": self.state["actor"]["generation"]})
            self.save()
            return
        report = json.loads(report_path.read_text())
        arch = report["archive"]["pooled"]
        g0 = self.gen0_archive
        checks = {
            "archive_log_loss": [arch["log_loss"], g0["log_loss"], arch["log_loss"] <= g0["log_loss"] + FLOOR_MARGIN_NATS],
            "proof_log_loss": [arch["proof_log_loss"], g0["proof_log_loss"],
                               arch["proof_log_loss"] <= g0["proof_log_loss"] + FLOOR_MARGIN_NATS],
        }
        ema = f["dir"] / "out" / "ema.bin"
        self.floor = {"fit": f, "report": report, "checks": checks, "ema": ema, "start": time.time()}
        if not all(v[2] for v in checks.values()):
            self.end_floor(False, "archive floor")
            return
        # Engine check: the actor loads and plays two short deals without fault.
        edir = self.root / "floor" / f"fit{f['n']:04d}"
        edir.mkdir(parents=True, exist_ok=True)
        roster = self.roster(2)
        (edir / "roster.json").write_text(json.dumps(roster))
        c = self.cfg()
        args = exe("searched-produce") + ["--continuous", str(KWG), str(KLV), str(ema), str(edir / "games"),
                "1", str(9_300_000_000_000_000 + f["n"] * 10), "2", "2", "128", "--whole", "0",
                "--entry-roster", str(edir / "roster.json"), "--entry-bag", str(c["entry_bag"]), "--suffixes", "1",
                "--seconds", str(c["floor_engine_seconds"]), "--pin", "false"]
        e = env()
        e["CRAB_SCORER_STOP_FILE"] = str(self.stop)
        self.floor["engine"] = subprocess.Popen(args, env=e, stdout=open(edir / "engine.out", "ab"),
                                                stderr=open(edir / "engine.err", "ab"))
        self.floor["engine_dir"] = edir

    def poll_floor(self) -> None:
        p = self.floor["engine"]
        if p.poll() is None:
            return
        games = list((self.floor["engine_dir"] / "games").glob("game-*"))
        ok = p.returncode == 0 and len(games) == 2
        self.floor["engine_result"] = {"returncode": p.returncode, "games": len(games),
                                       "seconds": time.time() - self.floor["start"]}
        self.end_floor(ok, None if ok else "engine check")

    def end_floor(self, ok: bool, reason: str | None) -> None:
        fl, self.floor = self.floor, None
        f, report = fl["fit"], fl["report"]
        record = {"fit": f["n"], "candidate_generation": f["gen"], "result": "pass" if ok else "fail", "reason": reason,
                  "checks": fl["checks"], "engine": fl.get("engine_result"), "fit_seconds": report.get("fit_seconds"),
                  "examples_s": report.get("examples_s"), "slice_rows": report.get("slice_rows"),
                  "holdout": report.get("holdout"), "parent_holdout": report.get("parent_holdout"),
                  "ema_sha256": report.get("ema_sha256")}
        if not ok:
            self.state["floor_failures"] += 1
            record["actor_kept"] = self.state["actor"]["generation"]
            self.flag("FLOOR", record)
            self.save()
            return
        if self.cfg()["hold_swaps"]:
            self.state["held"] = {"fl_ema": str(fl["ema"]), "fit": {"n": f["n"], "gen": f["gen"], "games": f["games"]}, "record": record}
            self.flag("HELD", record)
            self.save()
            return
        self.promote(fl["ema"], f, record)

    def promote(self, ema, f: dict, record: dict) -> None:
        name = ckpt_name(f.get("games", self.state["games"]))
        dest = self.root / "actors" / f"{name}.bin"
        shutil.copyfile(ema, dest)
        state_src = Path(ema).with_name("state.bin")
        state_dest = dest.with_suffix(".state")
        if state_src.exists():
            shutil.copyfile(state_src, state_dest)
        prev = self.state["actor"]
        actor = {"generation": f["gen"], "name": name, "path": str(dest), "sha256": sha256(dest), "since": utc(), "parent": prev["generation"],
                 "fit": f["n"], "state": str(state_dest) if state_dest.exists() else None}
        self.state["actor"] = actor
        self.state["actors"].append(actor)
        record["candidate_name"], record["parent_name"] = name, name_of(prev)
        record["swap_requested"] = utc()
        append_jsonl(self.root / "floor.jsonl", record)
        self.say(f"floor pass fit {f['n']}: actor {name}")
        self.swap(record)

    def swap(self, record: dict) -> None:
        swap_start = time.time()
        window = self.window_report(self.state.get("last_swap_unix", swap_start), swap_start)
        for b in self.blocks:
            self.drain(b)
        self.pending_swap = {"start": swap_start, "record": record, "window": window}
        self.state["last_swap_unix"] = swap_start
        self.save()

    # -------------------------------------------------------------- reporting
    def window_report(self, t0: float, t1: float) -> dict:
        games = rows = whole = suffix = turns = evals = 0
        for line in open(self.root / "buffer.jsonl"):
            e = json.loads(line)
            if not e.get("time"):
                continue
            t = calendar.timegm(time.strptime(e["time"], "%Y-%m-%dT%H:%M:%SZ"))
            if t0 <= t < t1:
                games += 1
                rows += e.get("rows", 0)
                turns += e.get("turns", 0)
                whole += e["stream"] == "whole"
                suffix += e["stream"] == "suffix"
        hours = max(t1 - t0, 1) / 3600
        mem_peak = cpu_sum = cpu_n = card_peak = 0
        try:
            for r in csv.reader(open(self.root / "memory.csv")):
                ts = calendar.timegm(time.strptime(r[0][:19], "%Y-%m-%dT%H:%M:%S"))
                if t0 <= ts < t1:
                    mem_peak = max(mem_peak, int(r[1]))
                    if len(r) > 4 and r[4]:
                        card_peak = max(card_peak, float(r[4]))
                    cpu_sum += float(r[2])
                    cpu_n += 1
        except OSError:
            pass
        util_sum = util_n = 0
        try:
            for r in csv.reader(open(self.root / "gpu.csv")):
                ts = time.mktime(time.strptime(r[0].strip()[:19], "%Y/%m/%d %H:%M:%S"))
                if t0 <= ts < t1:
                    util_sum += float(r[1])
                    util_n += 1
        except (OSError, ValueError, IndexError):
            pass
        return {"hours": hours, "games": games, "whole": whole, "suffix": suffix, "games_per_hour": games / hours,
                "rows_per_hour": rows / hours, "turns": turns, "gpu_util_mean_pct": util_sum / util_n if util_n else None,
                "cpu_mean_pct": cpu_sum / cpu_n if cpu_n else None, "loop_gpu_memory_peak_mib": mem_peak / 2**20,
                "card_memory_peak_mib": card_peak}

    # -------------------------------------------------------------- main loop
    def kill_all(self) -> None:
        for b in self.blocks:
            if b["proc"].poll() is None:
                b["proc"].kill()
        if self.fit and self.fit["proc"].poll() is None:
            self.fit["proc"].kill()
        if self.floor and self.floor.get("engine") and self.floor["engine"].poll() is None:
            self.floor["engine"].kill()

    def run(self) -> None:
        self.finished: list[dict] = []
        self.pending_swap = None
        sampler = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                    str(Path(__file__).with_name("continuous_memory.ps1")), "-Root", str(self.root),
                                    "-Supervisor", str(os.getpid()), "-Stop", str(self.stop),
                                    "-LimitMiB", str(MEMORY_LIMIT_MIB)], creationflags=BELOW_NORMAL)
        gpu = subprocess.Popen(["nvidia-smi", "--id=0", "--query-gpu=timestamp,utilization.gpu,memory.used",
                                "--format=csv,noheader,nounits", "-lms", "1000"],
                               stdout=open(self.root / "gpu.csv", "ab"), creationflags=BELOW_NORMAL)
        write_json(self.root / "supervisor.json", {"pid": os.getpid(), "sampler": sampler.pid, "gpu_sampler": gpu.pid,
                                                   "started": utc()})
        self.say(f"supervisor {os.getpid()} up; actor {name_of(self.state['actor'])}")
        try:
            while True:
                if self.stop.exists():
                    self.kill_all()
                    self.flag("FAULT", {"reason": "memory stop file", "detail": self.stop.read_text()})
                    return
                self.step()
                time.sleep(POLL)
        except Exception as exc:  # noqa: BLE001
            self.flag("FAULT", {"reason": f"supervisor exception {exc!r}"})
            self.kill_all()
            raise
        finally:
            sampler.kill()
            gpu.kill()

    def step(self) -> None:
        c = self.cfg()
        paused = self.pause.exists() or self.eval_pause.exists()
        # Reap finished blocks.
        for b in list(self.blocks):
            rc = b["proc"].poll()
            if rc is None:
                continue
            self.blocks.remove(b)
            self.finished.append(b)
            self.say(f"block {b['block']} exited {rc}")
            if rc != 0 and not self.stop.exists():
                self.flag("FAULT", {"reason": f"producer block {b['block']} exited {rc}",
                                    "stderr_tail": (Path(b["dir"]) / "producer.err").read_text(errors="replace")[-1500:]})
                recent = [x for x in self.finished[-3:] if x["proc"].returncode != 0]
                if len(recent) >= 3:
                    self.flag("FAULT", {"reason": "three failed blocks in a row; loop paused"})
                    self.pause.write_text(utc())
        self.register()
        self.finished = self.finished[-4:]
        due = self.state["games"] - self.state["games_at_last_fit"] >= c["fit_games"]
        if c["fit_at_start"] and not self.state.get("started_fit_at_start"):
            due = True
        due = due and not self.state.get("held")
        exclusive = c["fit_exclusive"] and bool(self.fit or self.floor or due)
        if paused or exclusive:
            for b in self.blocks:
                self.drain(b)
        # Block rotation by time, and staggered start of the next block.
        live = [b for b in self.blocks if "drain_at" not in b]
        for b in live:
            if time.time() - b["start"] > c["block_minutes"] * 60 - 30:
                self.drain(b)
        live = [b for b in self.blocks if "drain_at" not in b]
        # Card memory: at most streams+1 producer processes, and only streams while a fit or floor runs.
        cap = c["fit_streams"] if (self.fit or self.floor) else c["streams"] + 1
        # During a fit, drain the newest surplus block so the card holds at most fit_streams producers.
        if (self.fit or self.floor) and len(live) > c["fit_streams"]:
            for b in sorted(live, key=lambda b: b["start"])[c["fit_streams"]:]:
                self.drain(b)
            live = [b for b in self.blocks if "drain_at" not in b]
        if len(live) < c["streams"] and len(self.blocks) < cap and not paused and not exclusive:
            if stagger_ready(self.blocks, self.status, c["stagger"]):
                self.launch()
                if self.pending_swap:
                    ps, self.pending_swap = self.pending_swap, None
                    rec = {**ps["record"], "swap_seconds": time.time() - ps["start"], "window": ps["window"]}
                    append_jsonl(self.root / "swaps.jsonl", rec)
                    write_json(self.root / f"SWAP-{int(time.time())}.json", rec)
                    self.say(f"swap complete in {rec['swap_seconds']:.1f}s")
        held = self.state.get("held")
        if held and not c["hold_swaps"]:
            self.state.pop("held")
            self.promote(Path(held["fl_ema"]), held["fit"], held["record"])
        # Fit when enough new games have arrived (on a drained card in exclusive mode).
        if self.fit is None and self.floor is None and not paused and due                 and not (c["fit_exclusive"] and self.blocks):
            self.state["started_fit_at_start"] = True
            self.start_fit()
        if self.fit and self.fit["proc"].poll() is not None:
            self.finish_fit()
        if self.floor and self.floor.get("engine"):
            self.poll_floor()
        self.save()


def run(root: Path) -> None:
    Loop(root).run()
