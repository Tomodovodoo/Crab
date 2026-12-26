"""Time how fast crab answers `stop` during SIU analysis (standard library only).

    python tools/release/stop_latency.py CRAB --data DIR [--threads 6] [--trials 10]
        [--after-ms 3000] [--cgp CGP]

For each trial it sends `go sim movetime 600000 x-crab-interval 200`, waits
--after-ms, sends `stop` and times the interval until the `bestmove` line.
It prints one JSON object: the settings, crab's --version, and every sample
in milliseconds. The default position is the CLI guide's example (bag 66).
"""

import argparse
import json
import queue
import statistics
import subprocess
import threading
import time

EXAMPLE = "15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/6R3NO3/10DE3/15/15/15 AEEIJNR/ 37/111 0 -lex NWL23"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crab")
    ap.add_argument("--data", required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--engine", default="v2", help="v2 (the CPU engine) or hybrid")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--after-ms", type=int, default=3000)
    ap.add_argument("--cgp", default=EXAMPLE)
    a = ap.parse_args()

    version = subprocess.run([a.crab, "--version"], capture_output=True, text=True).stdout.strip()
    p = subprocess.Popen([a.crab, "siu", "--engine", a.engine, "--threads", str(a.threads), "--data", a.data],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    lines = queue.Queue()
    threading.Thread(target=lambda: [lines.put((time.perf_counter(), l.rstrip())) for l in p.stdout],
                     daemon=True).start()

    def send(s):
        p.stdin.write(s + "\n")
        p.stdin.flush()

    def until(prefix, timeout=120):
        end = time.perf_counter() + timeout
        while True:
            t, line = lines.get(timeout=max(0.1, end - time.perf_counter()))
            if line.startswith(prefix):
                return t, line
            if "error" in line.split()[:3]:
                raise SystemExit(f"crab answered: {line}")

    send("siu")
    until("siuok")
    send("position cgp " + a.cgp)
    send("isready")
    until("readyok")
    samples, moves = [], []
    for _ in range(a.trials):
        send("go sim movetime 600000 x-crab-interval 200")
        until("info progress")
        time.sleep(a.after_ms / 1000)
        while not lines.empty():
            lines.get_nowait()
        t0 = time.perf_counter()
        send("stop")
        t1, line = until("bestmove")
        samples.append(round((t1 - t0) * 1000, 2))
        moves.append(line.split()[1] if len(line.split()) > 1 else "")
    send("quit")
    p.wait(timeout=30)
    print(json.dumps({
        "crab": version, "threads": a.threads, "trials": a.trials, "after_ms": a.after_ms, "cgp": a.cgp,
        "stop_to_bestmove_ms": samples, "median_ms": statistics.median(samples), "max_ms": max(samples),
        "bestmoves": sorted(set(moves)),
    }, indent=2))


if __name__ == "__main__":
    main()
