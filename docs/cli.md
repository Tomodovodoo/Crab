# Command-line guide

Crab is one program: `crab` on Linux and macOS, `crab.exe` on Windows. The name
is the same in the CPU and GPU downloads. It has an interactive console, a
command that analyses one position, two protocols for other programs, and a
speed test.

The full descriptions of the protocols and file formats are in
[api/siu.md](api/siu.md), [api/ndjson.md](api/ndjson.md) and
[api/formats.md](api/formats.md). Words such as *equity*, *leave* and *world*
are explained in [architecture.md](architecture.md).

## Modes

```text
crab [MODE] [--data DIR] [--lexicon NWL23] [--threads N]
     [--rack-model uniform|racknet|bayesian[:T]]
     [--engine v2|hybrid] [--weights FILE]
crab bench [--data DIR | --kwg FILE --klv FILE] [--threads N] [--scale N]
crab --version | version
crab --help | -h | help
```

The mode must be the first argument. The options come after it.

| Mode | Purpose |
| --- | --- |
| `repl` | Interactive console (default when stdin is a terminal) |
| `analyze` | Analyse one position from a CGP or GCG |
| `siu` | SIU 0.3, the protocol that Macondo uses, on stdin and stdout |
| `json` | One JSON object per line in and out, for scripts |
| `bot` | Line protocol (`MODE MS BAG CGP`) for match runners |
| `bench` | Speed test on fixed NWL23 positions |
| `version`, `--version` | Print `crab <version> (champion crab-deep-v2)` and exit. The "champion" is the default engine |
| `help`, `--help`, `-h` | Print a summary of the options and exit |

### Without a mode

If you start `crab` without a mode in a terminal, you get the console (`repl`).
If its input comes from another program or a file, Crab reads the first line to
choose:

- a line that starts with `{` starts `json`;
- a line of at least four words, of which the second and third are whole
  numbers, starts `bot`;
- a line that starts with `siu`, `isready`, `setoption`, `position`, `go`,
  `siunewgame` or `quit` starts `siu`;
- anything else starts the console without prompts.

So Macondo can start `crab` without arguments. This works only while the file
is called `crab` or `crab.exe`. Under another name, give the mode yourself.

## Shared options

These work with every mode except `bench`, `version` and `help`. Crab checks
them before it reads any file.

| Option | Values and default | Meaning |
| --- | --- | --- |
| `--data DIR` | One or more folders, separated by `;`. With more than one, put quotes around them. By default Crab looks for them itself | Where the word lists are. See [below](#data-discovery-word-lists) |
| `--lexicon NAME` | Default `NWL23` | The lexicon for positions that do not name one. The `-lex` of a CGP and the `#lexicon` of a GCG go first |
| `--threads N` | `1` to `256`. Default: half of the logical processors, at most 32 | Threads for the search |
| `--rack-model MODEL` | `bayesian[:T]` (default, T = 3), `racknet`, `uniform` | How Crab guesses the opponent's tiles. See [below](#opponent-rack-models---rack-model) |
| `--engine ENGINE` | `v2` / `crab-deep-v2` (default), `hybrid` / `crab-deep-hybrid` | `v2` runs on the CPU, `hybrid` on the GPU. See [below](#engines---engine) |
| `--weights FILE` | Path. Default: `crab-net-v1.bin`, which Crab downloads | Another CrabNet file for `--engine hybrid`. Crab does not check it against the published hash. If it cannot be read, Crab stops with exit code 4 |

## Exit codes

When Crab cannot start or finish, it prints `crab: error: <code> <detail>` on
stderr and stops with one of these codes:

| Exit code | Meaning | Error codes |
| --- | --- | --- |
| `0` | Success | |
| `1` | Any other error, such as a position that Crab cannot read | `x-crab-internal` and others |
| `2` | An unknown option, or a wrong or missing value | `usage` |
| `3` | The word lists are missing or damaged | `data-not-found`, `x-crab-data-read-failed`, `x-crab-data-invalid` |
| `4` | The network file that you gave cannot be loaded. The match commands of `crab-arena` also use it when they have no GPU, no CrabNet file or no RackNet that fits the word lists | `x-crab-weights-unavailable` |

Inside `repl`, `siu` and `json`, a wrong command gives an error message and the
session goes on. `crab bench` uses exit code `1` for every error.

## Data discovery (word lists)

Crab ships no word lists. NWL23 is copyright NASPA, and CSW24 is copyright
Collins and WESPA. For each lexicon Crab needs two files: a word graph such as
`NWL23.kwg`, and a leave file such as `NWL23.klv2`, which gives the value of
the tiles you keep. Macondo and MAGPIE both install them.

Crab looks in these places, in this order, and uses the first place that has
both files:

1. `--data DIR`
2. The environment variables `CRAB_KWG` and `CRAB_KLV`, each the path of one
   file. Set both. The file names must be the name of the lexicon, such as
   `NWL23.kwg` and `NWL23.klv2`
3. The environment variable `CRAB_DATA`, with one or more folders separated by
   `;`
4. Crab's config file:
   - Windows: `%APPDATA%\crab\config.toml`
   - macOS: `~/Library/Application Support/crab/config.toml`
   - Linux: `$XDG_CONFIG_HOME/crab/config.toml` or `~/.config/crab/config.toml`


   The line in it is `data = "FOLDER"`
5. A `data` folder beside `crab`, then one in the current folder
6. Macondo 1.0's `data-path` from `<config>/macondo/config.yaml`, then its
   default data folder:
   - Windows: `%LOCALAPPDATA%\Macondo\data`
   - macOS: `~/Library/Application Support/Macondo/data`
   - Linux: `$XDG_DATA_HOME/macondo/data` or `~/.local/share/macondo/data`
7. MAGPIE's data folder (`%LOCALAPPDATA%\MAGPIE\data` on Windows,
   `~/.magpie/data` on Linux/macOS), then a `data` folder beside, or one level
   above, a `magpie` or `macondo` program on `PATH`

A program that speaks SIU can send Crab a folder with the `DataPath` option.
Macondo does. That folder then takes the place of `--data` and goes before
everything else in this list.

In each folder Crab looks for the files in this order:

- the word graph: `lexica/gaddag/<LEX>.kwg`, then `lexica/<LEX>.kwg`;
- the leave file: `lexica/<LEX>.klv2`, then `lexica/gaddag/<LEX>.klv2`, then
  `strategy/<LEX>/leaves.klv2`.

If it finds nothing, `analyze` and `bot` list every place they looked and stop
with exit code `3`. `repl`, `siu` and `json` report the error and go on.

Crab plays any English lexicon on the standard board. The formula that turns
scores into win chances was fitted on NWL23 games, and CrabNet was trained on
NWL23 only. Take win chances with other lexicons as rough.

## Engines (`--engine`)

### `v2` or `crab-deep-v2` (default)

This engine runs on the CPU.

When it plays a game turn (`play`, `bot`, `go auto` in SIU, `play` in JSON), it
drops weak moves on the way and stops when its time ends or one move is clearly
best.

When it analyses (`analyze`, `sim`, `go sim`, `go` in JSON), it keeps every
move in the list. It starts with the 64 moves with the highest equity, or all
moves when the bag is empty, and compares them in the same sampled worlds. The
longer it runs, the smaller the errors get. How deep it looks depends on the
tiles in the bag:

- **31 or more:** six plies, whatever the time.
- **8 to 30:** six plies first. When the best moves have been compared in
  enough worlds, Crab plays each world to the empty bag and solves the endgame,
  with a limit that grows from 16,000 to 8 million nodes.
- **1 to 7:** every world is played to the empty bag, and then solved with the
  same growing limits.
- **0:** an exact solver looks at every legal move, deeper in each round. Crab
  marks a value as exact only when its search finished.

### `hybrid` or `crab-deep-hybrid`

This engine needs an NVIDIA GPU and a `-cuda` download, or your own build with
`--features spatial`. It uses CrabNet to judge positions at the end of each
rollout. With 7 or fewer tiles in the bag it plays exactly like
`crab-deep-v2`.

When it analyses with 8 or more tiles in the bag, it repeats its search with
more time each round: 0.5 s, 1 s, 2 s and so on, up to 60 s. It reports each
finished round. It estimates the chance to win but not the point difference, so
that column shows `-`, and is `null` in JSON.

Some requests run on the CPU analysis instead: a list of moves (`--moves`),
`--worlds`, `--width`, `--max-level`, a stop condition, or tiles that you know
the opponent has. In SIU, Crab then says `info string ignored X-Crab-Engine`.

## Opponent rack models (`--rack-model`)

Crab does not know the opponent's tiles, so it draws them at random many times.
This option chooses how. The models other than `uniform` use the opponent's
last move, which Crab reads from a GCG file, from `-lm` in a CGP, or from the
moves that Macondo sends.

| Value | What it does |
| --- | --- |
| `uniform` | Every unseen tile is equally likely |
| `racknet` | RackNet draws the tiles that the opponent kept. One world in twenty is an ordinary random draw, in case RackNet is wrong |
| `bayesian` or `bayesian:T` (default) | Draws in the same way, corrects for that one in twenty, and gives more weight to racks for which the opponent's move was a good one. `T` says how strict it is, in points of equity. The default is 3, and a lower number is stricter |

RackNet learned from NWL23 games. It works with the `NWL23.kwg` and `NWL23.klv2`
that Macondo and MAGPIE install, also when you mix them:

| Word lists | RackNet v2 file | `crab` uses | Match commands of `crab-arena` |
| --- | --- | --- | --- |
| NWL23 from Macondo or MAGPIE | found | RackNet v2 | run |
| The same | not found | RackNet v1, a small model inside `crab` | stop with exit code `4`, unless you pass `--allow-racknet-v1` or `--allow-cpu-fallback` |
| Any other, such as CSW24 or an NWL23 file that you made yourself | either | equally likely tiles, in place of RackNet | the same |

In the last two cases Crab prints one of these lines on stderr, once. Neither
is an error:

- `crab: no RackNet V2 weights for this lexicon; racknet, and bayesian's proposal, run the built-in V1 model`
- `crab: RackNet works only with the NWL23 files of Macondo or MAGPIE, and these word lists are others; bayesian guesses the opponent's tiles from their last move only, and racknet deals random racks`

With other word lists, `bayesian` starts from racks that are all equally likely,
and an exchange tells it nothing. We have not measured how much strength that
costs.

### How `bayesian` works

The search starts at once and two other threads weigh the racks while it runs.
For each rack, Crab compares the opponent's move with the best move that the
rack allowed. After 256 different racks it reuses those it has. The weights
count in every average that Crab reports. They are flattened when a few racks
would otherwise decide everything. An exchange or a pass gives no weights, so
then the racks come from RackNet alone.

### Pinning the opponent's tiles

You can tell Crab about tiles you know. Write them as letters, with `?` for a
blank.

| Tiles | `crab analyze` | Console | JSON `position` | SIU |
| --- | --- | --- | --- | --- |
| Kept through their last move | `--opp-kept TILES` | `opp kept TILES` | `"opp_rack":{"kept":"..."}` | `setoption name X-Crab-Opp-Kept value TILES` |
| Drawn after their last move | `--opp-drawn TILES` | `opp drawn TILES` | `"opp_rack":{"drawn":"..."}` | `setoption name X-Crab-Opp-Drawn value TILES` |
| On the rack, either way | `--opp-known TILES` | `opp known TILES` | `"opp_rack":{"known":"..."}` | `setoption name X-Crab-Opp-Known value TILES` |

- Crab deals these tiles in every world and guesses the rest with the same rack
  model.
- They count for the current position only. A new position clears them, and so
  does `opp clear` in the console. Tiles in the opponent's rack field of a CGP
  count as known.
- Crab refuses tiles that are impossible, such as more tiles kept than the
  opponent can have kept, with `bad-position opponent-pins: <reason>`. A
  spelling error in an `--opp-` option gives exit code `2`.
- If Crab cannot read a last move, kept and drawn tiles count as known. When
  the bag is empty the opponent has every unseen tile, and these options do
  nothing.
- With known tiles, game turns also use the CPU analysis. `crab bot` is the
  exception and plays as usual.
- SIU answers with `info string x-crab-opp-rack ...`, and the console prints
  `Opp rack: ...`. In JSON, `opp_rack` and `opp_rack_summary` show what Crab
  used, and `rack_approximate` says whether the guess is an approximation.

## Network files, CUDA and what happens without them

### Network files

The download does not contain the networks. Crab fetches each one when it first
needs it, from the address in
[`crab_arena/weights.json`](../crab_arena/weights.json):

- `crab-racknet-v2.bin`, 876 KB, for the default rack model;
- `crab-net-v1.bin`, 17.8 MB, for `--engine hybrid`.

It looks for a file in these places, in this order:

1. The file you name with `--weights` or `CRAB_SPATIAL_LEAF_MODEL` (CrabNet) or
   with `CRAB_RACKNET_MODEL` (RackNet). Crab does not check it against the
   published hash
2. The folder in `CRAB_WEIGHTS_DIR`, if you set it. Crab then does not use the
   cache folder in point 4
3. A `weights` folder beside `crab`
4. The cache folder:
   - Windows: `%LOCALAPPDATA%\crab\weights`
   - macOS: `~/Library/Caches/crab/weights`
   - Linux: `$XDG_CACHE_HOME/crab/weights` or `~/.cache/crab/weights`

If the file is not there, Crab downloads it with `curl`, `wget` or PowerShell,
checks its length and SHA-256 hash, and saves it. The messages about it go to
stderr.

| Environment variable | What it does |
| --- | --- |
| `CRAB_WEIGHTS_DIR` | Folder to look in and save to |
| `CRAB_WEIGHTS_URL` | Another address with the same files (`https://` or `file://`) |
| `CRAB_OFFLINE=1` | No downloads |
| `CRAB_SPATIAL_LEAF_MODEL` | Path of a CrabNet file |
| `CRAB_RACKNET_MODEL` | Path of a RackNet v2 file |

### CUDA runtime libraries

The GPU engine needs an NVIDIA driver with CUDA 12.6 or later (driver 560 or
newer) and these libraries, which are not in the download:

| Library | Windows | Linux | Source |
| --- | --- | --- | --- |
| CUDA driver | `nvcuda.dll` | `libcuda.so.1` | NVIDIA display driver (560+) |
| NVRTC | `nvrtc64_120_0.dll`, `nvrtc-builtins64_12*.dll` | `libnvrtc.so.12`, `libnvrtc-builtins.so.12.*` | CUDA Toolkit 12.x |
| cuBLAS | `cublas64_12.dll`, `cublasLt64_12.dll` | `libcublas.so.12`, `libcublasLt.so.12` | CUDA Toolkit 12.x |
| cuDNN 9 (9.10+ 9.x) | `cudnn*64_9.dll` | `libcudnn*.so.9` | cuDNN 9 for CUDA 12 |

Where to put them:

- **Windows:** in the folder holding `crab.exe`, or in any folder on `PATH`.
- **Linux:** on `LD_LIBRARY_PATH` or in a system library path known to
  `ldconfig` (e.g. `/usr/local/cuda/lib64`). A library beside `crab` is **not**
  searched on Linux.

Ways to install them:

- **NVIDIA installers:** CUDA Toolkit 12.x + cuDNN 9 for CUDA 12.
- **Python packages:**
  `pip install nvidia-cuda-nvrtc-cu12 nvidia-cublas-cu12 nvidia-cudnn-cu12`
  (add `site-packages/nvidia/*/bin` on Windows or `site-packages/nvidia/*/lib`
  on Linux to the search path; a CUDA 12 PyTorch `torch/lib` also provides them).
- **Debian / Ubuntu (NVIDIA CUDA repo):**
  `sudo apt install cuda-nvrtc-12-6 libcublas-12-6 libcudnn9-cuda-12`.

Crab looks for the main file of each library when it starts. If a smaller file
that belongs to it is missing, the error comes later, when the GPU search
starts.

### Fallback behaviour

The default engine never touches the GPU. This is what `--engine hybrid` does
when something is missing:

- **No GPU, no CUDA library, or a CPU download.** Crab prints one line on
  stderr and plays `crab-deep-v2` on the CPU:

  ```text
  crab: crab-deep-hybrid needs a CUDA GPU, but <reason>; playing crab-deep-v2 on the CPU instead
  ```

  The reason is one of these:
  - `this build has no CUDA support`
  - `no NVIDIA driver (nvcuda) was found`
  - `the NVIDIA driver supports CUDA <major>.<minor>, and 12.6 is needed`
  - `the CUDA driver did not start (<error>)`
  - `no CUDA device is visible`
  - `the NVRTC runtime library (nvrtc64_120_0) was not found`
  - `the cuBLAS library (cublas64_12) was not found`
  - `the cuDNN 9 library was not found`

- **A GPU, but no CrabNet file.** The download failed, `CRAB_OFFLINE=1` stops
  it, or the file is damaged. Crab prints one line and plays `crab-deep-v2`:

  ```text
  crab: crab-deep-hybrid's weights are not available (<reason>); playing crab-deep-v2 on the CPU instead
  ```

- **The GPU stops working during a session**, for example after a driver reset
  or when the computer wakes up. `crab-deep-v2` finishes the turn in the time
  that is left and plays all later turns. Crab does not use the GPU again until
  you restart it. It prints once on stderr:

  ```text
  crab: the GPU search failed (<reason>); playing crab-deep-v2 on the CPU until Crab is restarted
  ```

  The first answer after the failure also says so: a line starting
  `info string x-crab-gpu-failed` in SIU, a `notice` in NDJSON, and
  `x-crab-gpu-failed` in the trace of a shell turn. `crab bot` replies carry
  only the move, so there stderr is the only sign.

- **How a program can see it.** Game turns in SIU carry
  `x-crab-fallback=no-cuda`, `x-crab-fallback=weights-unavailable` or
  `x-crab-fallback=gpu-failed`, and JSON names the engine that played. An
  analysis in SIU does not always carry that tag, but
  `x-crab-player=anytime-analysis` shows that it ran on the CPU.

Crab does not fall back in these cases:

- A file that you name with `--weights` or `CRAB_SPATIAL_LEAF_MODEL` cannot be
  read or loaded. Crab stops with exit code `4` or reports
  `x-crab-weights-unavailable`.
- A match of `crab-arena` loses its GPU. The match ends with an error.
  `--allow-cpu-fallback` only helps when there is no GPU at the start.

## The modes in detail

### `crab analyze`

Analyses one position. The clock starts when everything is loaded.

```sh
crab analyze --cgp "<CGP>" [OPTIONS]
crab analyze --gcg FILE [--turn N] [OPTIONS]
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--cgp CGP` | | The position. Give this or `--gcg` |
| `--gcg FILE` | | A game file |
| `--turn N` | `1` | The turn in the game file. The first turn is 1 |
| `--movetime MS` | `10000`, or no limit with `--worlds` | Time in milliseconds |
| `--worlds N` | | Stop when the best move has been tried in this many worlds. Not for an empty bag |
| `--multipv N` | `5` | Number of moves that the search tries to tell apart, and prints |
| `--show N` | as `--multipv` | Number of moves to print |
| `--width N` | `64`, or all moves at an empty bag | Number of moves to start with, by equity |
| `--moves LIST` | | Analyse only these moves, separated by commas, such as `"8D.WORD,ex.ABC"` |
| `--opp-kept`, `--opp-drawn`, `--opp-known` | | [Tiles that the opponent has](#pinning-the-opponents-tiles) |
| `--seed N` | `1` | Start of the random numbers |
| `--interval MS` | `1000` | Time between reports, from 50 to 60000 |
| `--max-level N` | | Do not look deeper than this level |
| `--json` | off | Print JSON lines in place of tables |

The shared options work here too.

### `crab repl`

The console. It looks like those of Macondo and MAGPIE. You can shorten the
longer commands to two letters or more. Write a move as `8G SCATTER`, `8G S...TER`,
`8G.S(CAT)TER`, `ex.ABC` for an exchange or `pass`. The row first means across,
the column first means down.

| Command | Aliases | What it does |
| --- | --- | --- |
| `cgp <CGP>` | `position [cgp] <CGP>` | Set the current position from a CGP string |
| `load <file.gcg>` | `load cgp <CGP>` | Load a GCG game (starts at turn 1) or a CGP |
| `goto <n>\|start\|end` | `turn <n>` | Jump to before turn `n` (1-based), `start`, or `end` (after last move) |
| `next` | `n` | Step forward one turn in the loaded game |
| `prev` | `previous`, `p` | Step back one turn in the loaded game |
| `rack <TILES>` | `r <TILES>` | Replace the mover's rack (`?`, `.` or `_` for a blank) |
| `opp [kept\|drawn\|known TILES]` | `opp clear` | Show, set or clear the tiles that you know the opponent has |
| `show` | `s` | Print the board, racks, scores, bag, CGP and word lists |
| `gen [n]` | `generate [n]`, `g [n]` | List the `n` moves with the highest equity (default `15`) |
| `sim [opts]` | `simulate`, `analyze` | Analyse. Options: `movetime MS`, `worlds N`, `multipv N`, `seed N`, `only MOVES` or `also MOVES`. Put the moves last. Without a limit it runs until `stop` |
| `infinite [opts]` | | The same, and always runs until `stop` |
| `endgame [opts]` | | The same, for an empty bag |
| `peg [opts]` | | The same, for 1 to 7 tiles in the bag |
| `stop` | | Stop a running analysis and print its final table and `best:` move |
| `play [ms]` | `bot [ms]` | Let the engine play a move in `ms` milliseconds (default `5000`) |
| `commit <move>` | `add <move>` | Play a move on the board |
| `set threads N` | `-threads N` | Set the number of threads |
| `set rackmodel M` | `set rack-model M` | Set the opponent rack model |
| `set multipv N` | | Set how many moves to show (default `8`) |
| `set interval MS` | | Set the time between reports in milliseconds (default `1000`) |
| `set tlim S` | `-tlim S` | Set a time limit for `sim` in seconds |
| `help` | `h`, `?` | Print command summary |
| `quit` | `exit`, `q` | Stop any active search and exit |

While an analysis runs, only `stop`, `help`, `show` and `quit` work. When the
commands come from a file, a `sim` with a limit finishes before Crab reads the
next line.

### `crab siu`

SIU 0.3 on stdin and stdout, for Macondo and other programs that start an
engine. It supports `gen sim infer endgame peg auto stream stop seed top`, and
these options: `Threads`, `DataPath`, `EndgameHash`, `Lexicon`,
`LetterDistribution`, `FullRacks`, `X-Crab-RackModel`, `X-Crab-Engine`,
`X-Crab-Opp-Kept`, `X-Crab-Opp-Drawn` and `X-Crab-Opp-Known`. Crab answers
options and parameters that it does not use with `info string ignored ...`.

The clock of a search starts when the command arrives. Send `isready` after
`position` if you want everything loaded first. [api/siu.md](api/siu.md)
describes every command, and [integrations.md](integrations.md) the set-up in
Macondo.

### `crab json`

One JSON object per line in and out. Crab first prints a `hello` object. It
then takes `isready`, `set`, `position`, `gen`, `go`, `play`, `stop` and
`quit`. Every answer has `protocol_version: 1` and repeats the `id` of the
request. [api/ndjson.md](api/ndjson.md) describes the messages, and
[integrations.md](integrations.md#python-client-quickstart) shows the Python
client.

### `crab bot`

A small line protocol for programs that run matches: `MODE MS BAG CGP` or
`MODE MS BAG PRIOR_CGP|PLAY|RACK`. The answer looks like Macondo's output and
ends with `ARENA_END`. `MS` is the time for the search. Loading is not counted.

### `crab bench`

Runs the same work on fixed NWL23 positions every time and prints how fast each
part was. It also prints a signature, a number that depends only on the results.
The signature must be the same on every computer and with every number of
threads. Another leave file gives another signature. Both known values are in
[benchmarks.md](benchmarks.md#speed-test).

```sh
crab bench --data /path/to/data --threads 6
crab bench --kwg /path/to/NWL23.kwg --klv /path/to/NWL23.klv2 --threads 6 --scale 2
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--data DIR` | `$CRAB_DATA` | The folder with `lexica/gaddag/NWL23.kwg` and `lexica/NWL23.klv2` or `lexica/gaddag/NWL23.klv2` |
| `--kwg FILE` | from `--data` | The word graph |
| `--klv FILE` | from `--data` | The leave file |
| `--threads N` | `6` | Number of threads |
| `--scale N` | `1` | Do this many times the work |

`bench` does not look for word lists by itself. Pass `--data`, or `--kwg` and
`--klv`, or set `CRAB_DATA`.

## Examples

An analysis without a time limit runs until you say `stop`. It answers a few
milliseconds after that, or later when it is solving an endgame
([measurements](release/STOP-LATENCY.md)).

In a game turn, Crab plays the best move that its search has found when the time
runs out ([details](api/siu.md#partial-answers)).

### In the console

```text
$ crab repl --threads 6
crab 0.1.0 (champion crab-deep-v2), lexicon NWL23 unless a position names one. Type help.
crab> load game.gcg
loaded 26 turns
crab> goto 9
crab> opp kept Q
Opp rack: 4 kept [Q + 3?], 3 drawn [3?]
crab> infinite multipv 4
analysing; type stop to end
sim level 0 plies 6  1.0s  27800 rollouts
  #  move                 score leave      win%    ±se   spread    ±se   worlds  proof
  1  A8 AROINT               30 L         83.61   0.19    60.98   0.59     6097
  2  A6 TALION               27 R         83.32   0.16    58.77   0.58     6097
  3  A6 TAILOR               27 N         83.25   0.17    58.32   0.57     6097
  4  A5 RIALTO               27 N         83.18   0.17    58.67   0.58     6097
crab> stop
stopped: stop
best: A8 AROINT
```

### One position

```sh
# Turn 9 of a game, 15 seconds, when you know that the opponent kept the Q
crab analyze --threads 6 --opp-kept Q --gcg game.gcg --turn 9 --movetime 15000

# Compare two moves in 20,000 worlds
crab analyze --threads 6 --cgp "<CGP>" --moves "8G.S(CAT)TER,ex.ABC" --worlds 20000
```

### Over SIU

Without a limit, `go sim` runs until `stop`. `go auto` without a limit takes 10
seconds.

```text
siu
position cgp 15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/6R3NO3/10DE3/15/15/15 AEEIJNR/ 37/111 0 -lex NWL23
isready
go sim top 3 x-crab-interval 500
... (streams info progress and info sim move lines every 500 ms) ...
stop
... (emits final info sim status, info sim move lines and bestmove) ...
quit
```

### Over JSON

Set `"infinite": true`, and send `{"cmd":"stop"}` when you have seen enough:

```json
{"cmd":"position","cgp":"15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/6R3NO3/10DE3/15/15/15 AEEIJNR/ 37/111 0 -lex NWL23","id":1}
{"cmd":"go","infinite":true,"top":3,"interval_ms":500,"id":2}
{"cmd":"stop"}
{"cmd":"quit"}
```
