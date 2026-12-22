# Use Crab with other programs

Crab runs as a separate program that others start and talk to. It speaks **SIU
0.3**, the protocol of Macondo 1.0, and a **JSON protocol** with a Python
client. It reads the usual **GCG** and **CGP** formats and the `.kwg` and
`.klv2` word lists of Macondo and MAGPIE.

The full descriptions of the protocols and formats are in
[api/README.md](api/README.md).

## Which programs work

| Program | Engine interface | Works with Crab? | Shared formats |
| --- | --- | --- | --- |
| **Macondo 1.0 shell** | SIU 0.3 child process (`siuengine`) | **Yes** (`setconfig zig-engine` or `MACONDO_ZIG_ENGINE`) | CGP, GCG, KWG/KLV2 |
| **Macondo 1.0 desktop app** | SIU 0.3 child process | **Yes** (same setting) | CGP, GCG, Woogles / cross-tables imports |
| **Woogles (liwords) bots** | Protobuf `BotRequest`/`BotResponse` on NATS via Macondo `cmd/bot` and `cmd/lambda` | **Self-hosted liwords: yes** (`MACONDO_ZIG_ENGINE`). **woogles.io: no** (bot accounts are internal) | Macondo `GameHistory`, CGP |
| **Woogles analysis board / macondo-web** | An engine inside the browser | No. A browser cannot start a program such as Crab | GCG, CGP |
| **open-protocols SIU suite** | SIU 0.3 child process | **Yes** | CGP |
| **MAGPIE** | Own shell and C API (`libmagpie`) | MAGPIE cannot start other engines. It shares word lists and formats with Crab | CGP, GCG, KWG/KLV2 |
| **wolges** | SIU 0.3 engine (`shell --siu`) | It is an engine too. Useful to compare answers | CGP, GCG, KWG/KLV2 |
| **Quackle 1.1** | In-process C++ library | Cannot start other engines | GCG (Crab reads Quackle GCGs) |
| **cross-tables.com** | Web site and GCG downloads | No engine interface | GCG (Crab reads its GCGs) |

## Macondo 1.0

Macondo 1.0 has its engine in a separate program and starts it without
arguments. The setting `zig-engine`, or the environment variable
`MACONDO_ZIG_ENGINE`, says which program. Point it at Crab and the shell, the
desktop app and the bot server all use Crab.

### Set-up

1. Install [Macondo 1.0](https://github.com/domino14/macondo/releases) and let
   it download its word lists. Crab finds them by itself.
2. Unzip Crab anywhere. Keep the name `crab` or `crab.exe`: under that name
   Crab knows by itself that it must speak SIU.
3. In Macondo's shell, on Windows:

   ```text
   setconfig zig-engine 'C:\path\to\crab.exe'
   ```

   On Linux and macOS:

   ```text
   setconfig zig-engine /path/to/crab
   ```

   Keep the single quotes on Windows. Without them Macondo's shell removes the
   backslashes.

   In place of this you can set the environment variable `MACONDO_ZIG_ENGINE`
   to the same path, without quotes in it.
4. Restart Macondo. The engine panel of the desktop app now shows
   `Crab 0.1.0`.

To go back to Macondo's own engine, type `setconfig zig-engine ""`, and unset
`MACONDO_ZIG_ENGINE` if you set it.

### Use the GPU engine in Macondo

Macondo starts its engine without arguments, so it always gets Crab's CPU
engine. To get the GPU engine, make a small file that starts Crab with the
right option, and point Macondo at that file.

On Windows, make `crab-gpu.cmd` beside `crab.exe`, with this line in it:

```text
@"%~dp0crab.exe" siu --engine hybrid
```

Then type in Macondo's shell:

```text
setconfig zig-engine 'C:\path\to\crab-gpu.cmd'
```

On Linux, make a file `crab-gpu` with these two lines, and run
`chmod +x crab-gpu`:

```sh
#!/bin/sh
exec /path/to/crab siu --engine hybrid
```

You need the `-cuda` download and the
[CUDA libraries](cli.md#cuda-runtime-libraries). If something is missing, Crab
says so on stderr and plays its CPU engine.

A program that speaks SIU itself can also send
`setoption name X-Crab-Engine value crab-deep-hybrid`. The other options are in
[api/siu.md](api/siu.md#options).

### What works in Macondo

| In Macondo | With Crab |
| --- | --- |
| Load a CGP or GCG, list moves (`gen`) | Works |
| Simulate (`sim`), with win chance, equity and iterations | Works |
| Details of a simulation: table for each ply, heat map, tile and play counts | Works |
| Guess the opponent's tiles (`infer`), and simulate with that guess | Works |
| Pre-endgame (`peg`), 1 to 7 tiles in the bag | Works. It says how many tile orders it looked at, and for how many the result is proved |
| Endgame (`endgame`), empty bag | Works |
| Weaker bots that know only common words | Crab ignores this and plays at full strength |

If Macondo asks for something that Crab does not know, it shows an error
message and goes on. [api/siu.md](api/siu.md) describes every answer.

### A bot on your own Woogles server

You cannot attach a bot to woogles.io: its bot accounts are internal. On your
own [liwords](https://github.com/woogles-io/liwords) server you can, because
Macondo's bot server plays there and starts the engine you choose:

1. Start `liwords` and make a bot account with
   `scripts/utilities/register-bot.sh`.
2. In a checkout of Macondo, start the bot server with Crab:

   ```sh
   MACONDO_NATS_URL=nats://localhost:4222 MACONDO_DATA_PATH=/path/to/data MACONDO_ZIG_ENGINE=/path/to/crab go run ./cmd/bot
   ```

3. Bots that simulate run in Macondo's `cmd/lambda`. Give it the same
   `MACONDO_ZIG_ENGINE`.

Macondo's bot server does not report an error when it cannot replay a game's
history, for example after a phony was taken back. It then plays from an earlier
turn. Check the history before you send it.

## MAGPIE

[MAGPIE](https://github.com/jvc56/MAGPIE) cannot start Crab, but the two share
files:

- Crab finds MAGPIE's data folder by itself (`%LOCALAPPDATA%\MAGPIE\data` on
  Windows, `~/.magpie/data` on Linux and macOS, or `data` beside a `magpie`
  program on `PATH`).
- The console of Crab takes many of MAGPIE's commands: `load`, `cgp`, `goto`,
  `next`, `previous`, `rack`, `generate`, `simulate`, `endgame`, `peg`,
  `-threads N` and `-tlim S`. See [the list](cli.md#crab-repl).
- You can copy a CGP from one to the other. The CGP that `show` prints in Crab
  has no lexicon and no last move, so add `-lex` and `-lm` yourself if you need
  them.

## Game files and positions

### GCG

Crab reads GCG files from Woogles, Macondo, Quackle and cross-tables.com, with
plays, exchanges, passes, phonies that were taken back, challenge points, time
penalties and the points for leftover tiles. It checks the score of every play
against the board.

The `#lexicon` line chooses the word list (`NWL2023` means `NWL23`). Files from
cross-tables.com often lack it. Then pass `--lexicon CSW24`, or Crab uses NWL23.

```sh
crab analyze --gcg game.gcg --turn 12 --movetime 15000
```

To step through a game:

```text
$ crab repl
crab> load game.gcg
crab> goto 12
crab> infinite
crab> stop
```

### CGP

A CGP is one line with the board, the racks, the scores and the number of
scoreless turns. Macondo, MAGPIE, wolges and Woogles use it too. You can add:

- `-lex CSW24`, the lexicon;
- `-lm MOVE SCORE`, the opponent's last move, which Crab uses to guess their
  tiles;
- `-oru`, to ignore the opponent's rack when the CGP has one.

The older form with semicolons (`lex NWL23;`) works too. The exact rules are in
[api/formats.md](api/formats.md).

## Python client quickstart

[`tools/crabclient/crab_client.py`](../tools/crabclient/crab_client.py) is a
Python client. It needs Python 3.9 or later and nothing else. Run this in the
root of the repository, with `crab` on your `PATH`:

```python
from tools.crabclient.crab_client import Crab, CrabError, TransportError

CGP = (
    "15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/6R3NO3/"
    "10DE3/15/15/15 AEEIJNR/ 37/111 0 -lex NWL23"
)

with Crab(lexicon="NWL23", threads=6) as crab:
    # Load a position from CGP (or gcg_path="game.gcg", turn=9)
    pos = crab.position(cgp=CGP)
    print(f"bag={pos['bag']} rack={pos['rack']} scores={pos['scores']}")

    # Static top moves
    for row in crab.gen(top=5):
        print(row["move"], row["score"], row["static_equity"])

    # Stream anytime analysis updates, then read the final bestmove report
    for msg in crab.go(movetime=3000, top=3, interval_ms=500):
        best = msg["lines"][0]
        print(msg["type"], best["move"], f"win={best['win']:.3f}", f"iters={best['iterations']}")

    # Or wait directly for the final bestmove report
    final = crab.analyse(movetime=2000, top=5)
    print("best:", final["best"])

    # Ask the active engine for its game move
    turn = crab.play(movetime=2000)
    print("play:", turn["move"], "score:", turn["score"])
```

- `Crab(...)` also takes `exe="/path/to/crab"`, `data`, `engine` (`"v2"` or
  `"hybrid"`) and `timeout`, the longest wait for a message in seconds (120).
- An error from Crab raises `CrabError`. If Crab stops, the client raises
  `TransportError`. The last lines that Crab wrote to stderr are in
  `crab.stderr`.
- You can call `crab.stop()` from another thread while `crab.go(infinite=True)`
  runs. At the end of the `with` block the client stops Crab.

[api/library.md](api/library.md) has the details.
