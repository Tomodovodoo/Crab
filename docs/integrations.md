# Use Crab with other programs

You need none of the programs on this page to use Crab. Crab gets its own word
lists and has its own console, commands and game review. This page is for people
who want Crab as the engine inside another program, or who want to call it from
their own code.

Crab runs as a separate program that others start and talk to. It speaks **SIU
0.3**, the engine protocol of Macondo 1.0, and a **JSON protocol** with a Python
client. It reads the usual **GCG** and **CGP** formats and word lists in the
`.kwg` and `.klv2` formats.

The full descriptions of the protocols and formats are in
[api/README.md](api/README.md).

## Which programs work

| Program | Can it use Crab as its engine? | What the two share |
| --- | --- | --- |
| **Macondo 1.0**, desktop app and shell | **Yes**, one command: [`crab setup macondo`](#macondo-10) | CGP, GCG, KWG/KLV2 |
| **Your own Woogles (liwords) server** | **Yes**, through Macondo's [bot server](#a-bot-on-your-own-woogles-server) | Macondo's `GameHistory`, CGP |
| **woogles.io** | No. Its bot accounts are internal, and its analysis board runs inside the browser | Direct URL review (`crab review https://woogles.io/game/ID`), GCG, CGP |
| **Any program that speaks SIU 0.3** | **Yes**: start `crab siu` (or `crab` with no arguments) | CGP, standard SIU `option` controls |
| **MAGPIE** | No. It cannot start other engines | CGP, GCG, KWG/KLV2 |
| **wolges** | No. It is an engine too, and speaks SIU, so you can compare answers | CGP, GCG, KWG/KLV2 |
| **Quackle 1.1** | No. Its engine is built in (no external engine plugin) | GCG (`crab review game.gcg`) |
| **cross-tables.com** | No. It is a web site | GCG (`crab review game.gcg`) |

**If you play a match with Crab, name the engine**: `--engine v2` or `--engine hybrid` on the
command line, `X-Crab-Engine` in SIU, `"engine"` in JSON. Started by hand, Crab takes the best engine
it can run; a program that names none gets the engine its protocol promises: the best one in SIU,
`crab-deep-v2` in JSON. The best one may change from the CPU engine to the GPU engine during the
first turns.

## Macondo 1.0

[Macondo](https://github.com/domino14/macondo) is a Scrabble program with a
shell, a desktop app and its own engine. It keeps that engine in a separate
program, and one setting says which. Point the setting at Crab, and the shell,
the desktop app and the bot server all use Crab.

### Set-up

1. Have Macondo 1.0 installed, from its
   [releases page](https://github.com/domino14/macondo/releases).
2. Unzip Crab anywhere and run:

   ```sh
   crab setup macondo
   ```

   (Or double-click `crab` and type `setup macondo` in the console.)
3. Restart Macondo. Both the desktop app and the shell now use Crab, and the
   engine panel of the desktop app shows `Crab` and its version.

`crab setup macondo` writes only the `zig-engine` line in Macondo's
`config.yaml`, leaving your other settings and API keys untouched. To check the
current setting or switch back to Macondo's own engine:

```sh
crab setup macondo --status
crab setup macondo --undo
```

Macondo tells Crab where its own word lists are, and Crab reads those first.

<details>
<summary>Manual set-up (Macondo shell or environment variable)</summary>

Keep the name `crab` or `crab.exe` (under that name Crab auto-detects SIU when
started without arguments), then in Macondo's shell:

```text
# Windows — keep the single quotes so Macondo's shell keeps backslashes
setconfig zig-engine 'C:\path\to\crab.exe'

# Linux and macOS
setconfig zig-engine /path/to/crab
```

Or set the environment variable `MACONDO_ZIG_ENGINE` to the same path (without
quotes). To go back: `setconfig zig-engine ""` and unset `MACONDO_ZIG_ENGINE`.

</details>

### Use the GPU engine in Macondo

With the `-cuda` download and the [CUDA libraries](cli.md#cuda-runtime-libraries)
(`crab setup gpu`), Crab plays its moves in Macondo with the GPU engine by itself, if the
word list is NWL23. It simulates with it too, with 8 or more tiles in the bag. The table for each
ply, the heat map, and the tile and play counts come from simulations that the CPU runs beside it.

The GPU engine looks as far ahead as it needs. The number of plies that you give Macondo
(`sim -plies 2`) says how far the table goes. With `crab setup macondo --cpu` the CPU engine
simulates exactly that many.

So the Equity column is not what it is with that number of plies. It is the change you can expect in
the score difference after as many moves by your opponent as by you. With 2 plies it would count
your next move and not the answer to it, which makes it some 40 points higher for every move. Compare
the moves with each other, not with a simulation by another engine. Iters is smaller too: one
simulation by the GPU engine is worth many of the CPU's.

In the first five to fifteen seconds the GPU engine loads. Until then the CPU engine plays. A
simulation that begins then with a stopping condition or a number of iterations is the CPU engine's
to its end, with the number of plies that you gave. Any other goes on with the GPU engine when it is
ready.

With another word list you have to name the GPU engine:

```sh
crab setup macondo --gpu
```

(Or `setup macondo gpu` in the console.) That creates a small launcher script in
Crab's data folder running `crab siu --engine hybrid` and points Macondo's
`zig-engine` at it. Restart Macondo to switch; `crab setup macondo --cpu`
does the same for Crab's CPU engine, and `crab setup macondo --undo` returns to
Macondo's own engine. If something is missing at run time, Crab says so on
stderr and plays its CPU engine.

If you prefer to create the wrapper yourself, put `@"%~dp0crab.exe" siu --engine hybrid`
in `crab-gpu.cmd` on Windows (or `#!/bin/sh` + `exec /path/to/crab siu --engine hybrid`
with `chmod +x` on Linux) and point `zig-engine` at it.

A program that speaks SIU itself can also switch engines inside one session via
`setoption name X-Crab-Engine value crab-deep-hybrid` (or `hybrid` / `v2`),
advertised in the SIU handshake as a standard `combo` option. The other options
are in [api/siu.md](api/siu.md#options).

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
files and commands:

- If you have MAGPIE, Crab can read the word lists in its data folder
  ([where Crab looks](cli.md#where-crab-looks-for-word-lists)).
- Crab's console takes many of MAGPIE's commands: `load`, `cgp`, `goto`, `next`,
  `previous`, `rack`, `generate`, `simulate`, `endgame`, `peg`, `-threads N` and
  `-tlim S`. See [the list](cli.md#the-console).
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
  tiles. Always add it: without it Crab deals those tiles at random, and says so;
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

    # Or on its game clock: five minutes left, two seconds added per move
    turn = crab.play(time=300_000, inc=2_000)
    print("play:", turn["move"], "after", turn["clock"]["elapsed_ms"], "ms")
```

- `Crab(...)` also takes `exe="/path/to/crab"`, `data`, `engine` (`"v2"` or
  `"hybrid"`; the default is `"best"`, the best engine this computer can run) and `timeout`, the longest wait for a message in seconds (120).
- An error from Crab raises `CrabError`. If Crab stops, the client raises
  `TransportError`. The last lines that Crab wrote to stderr are in
  `crab.stderr`.
- You can call `crab.stop()` from another thread while `crab.go(infinite=True)`
  runs. At the end of the `with` block the client stops Crab.

[api/library.md](api/library.md) has the details.
