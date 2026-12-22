# Stop latency

How long `crab` takes to answer `stop` while the CPU engine analyses a position
over SIU. The raw result is [`stop-latency.json`](stop-latency.json).

```powershell
python -I tools/release/stop_latency.py crab.exe --data DIR --threads 6 --trials 10 --after-ms 3000
```

For each trial, the script sends `go sim movetime 600000 x-crab-interval 200`.
After the first progress line it waits 3 s, sends `stop`, and times the
interval until `bestmove`. The position is the
first example of the [command-line guide](../cli.md#over-siu), with 66 tiles in the
bag.

The result for crab 0.1.0, CPU build:

- Machine: Ryzen 9 5900X, Windows 10.
- Crab had six logical processors and the lowest priority.
- Other programs kept about 13 to 15 logical processors busy.
- Samples (ms): 4.21, 3.22, 2.82, 2.73, 3.57, 2.78, 2.67, 2.89, 2.96, 3.20.
- Median 2.9 ms, maximum 4.2 ms.

The engine answers `stop` after the world in progress finishes. A world can
take longer late in the game, where rollouts end in capped endgame solves, so
these figures apply to this midgame position only.
