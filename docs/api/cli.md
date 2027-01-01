# The `crab` command line

```
crab [MODE] [OPTIONS]
crab --version | version
crab --help | -h | help
```

This page is for programs that start Crab. It covers the modes with a protocol, and the options,
word lists, exit codes and environment that all commands share. The commands for people, such as
`crab sim` and `crab review`, are in the [command-line guide](../cli.md). Their `--json` output uses
the messages of [ndjson.md](ndjson.md) where one fits.

One executable holds everything. Called `crab`, or given a command as its first argument, it is the
program that these pages describe. An unknown command ends it with exit status 2. Under any other
name, such as `crab-arena`, a first argument that is no command here runs Crab's research commands,
which are not part of this interface.

## Modes

| Mode | Protocol | Reference |
| --- | --- | --- |
| `siu` | SIU 0.3 on stdin and stdout | [siu.md](siu.md) |
| `json` | NDJSON protocol version 1 | [ndjson.md](ndjson.md) |
| `repl` | The console, for people. Its output is not a stable interface | [The console](../cli.md#the-console) |
| `analyze` | One analysis, then exit | below |
| `bot` | Crab's match-runner line protocol (`MODE TIME BAG CGP`, [`crab bot`](../cli.md#crab-bot)), for `crab_arena`'s own runners. Its output is not a stable interface, but a history past the end of the game is refused with `game-over` and never played | `crab_arena/src/cli/bot.rs` |

With no mode, or with `repl`, `crab` opens the console (the REPL) when stdin is a
terminal. Otherwise (`crab repl` included) it reads the first line and
decides: a line starting `{` selects `json`, an SIU
command (`siu`, `isready`, `setoption`, `position`, `go`, `siunewgame`,
`quit`) selects `siu`, and `MODE TIME BAG CGP` selects `bot`. Anything else
selects the REPL. A host should name the mode. Macondo starts its engine with
no arguments, which is why sniffing exists.

## Options

They apply to every mode, and may come in any order after the mode.

| Option | Default | Meaning |
| --- | --- | --- |
| `--data DIR[;DIR...]` | | Word list folders, searched first ([Word lists](#word-lists)) |
| `--lexicon LEX` | `NWL23` | The lexicon for positions that do not name one |
| `--threads N` | one a core (all but one core where a core runs one thread), at most 64 | 1–256 |
| `--rack-model MODEL` | `bayesian` (temperature 3) | [Rack models](#rack-models) |
| `--engine best\|v2\|hybrid` | `best`; `v2` in `crab json` | The player: `crab-deep-v2` (CPU), or `crab-deep-hybrid` (a CUDA build and its weights). `best` is the hybrid where it can run at once, without a download, and the word list is NWL23, and else `crab-deep-v2`; one line on stderr says which. The full names are accepted too. Before 0.2.3 the default was `v2` |
| `--weights FILE` | | The hybrid's weights from this file instead of the store ([Weights](#weights)), as `CRAB_SPATIAL_LEAF_MODEL` names them. A file that is not there or not readable exits 4 at startup, in every mode and with either engine |

`crab analyze` also takes:

| Option | Meaning |
| --- | --- |
| `--cgp CGP` | The position |
| `--gcg FILE` and `--turn N` | A game, and the turn to analyse ([formats.md](formats.md#gcg)) |
| `--movetime MS` | Search time (default 10000 when neither this nor `--worlds` is given) |
| `--worlds N` | Stop once the leader has N rollouts: first-level ones unless `--max-level` is given |
| `--multipv N` | Lines to analyse closely (default 5) |
| `--show N` | Lines to print (default `--multipv`) |
| `--moves M,M,...` | Analyse only these moves, in SIU or GCG notation |
| `--width N` | Candidates taken from the static ranking (default 64; at an empty bag every legal move) |
| `--seed N` | World seed (default 1) |
| `--interval MS` | Report interval (default 1000) |
| `--max-level N` | Highest analysis level |
| `--json` | Write NDJSON `info` and `bestmove` messages ([ndjson.md](ndjson.md)) instead of a table |
| `--opp-kept TILES`, `--opp-drawn TILES`, `--opp-known TILES` | Pin tiles of the opponent's rack ([Opponent tiles](#opponent-tiles)). A bad tile string exits 2 before any data loads; pins that do not fit the position exit 1 with `bad-position opponent-pins: …` |

An option crab does not know, a missing value, or an invalid value ends crab
with exit status 2 before it reads any input.

## Time

Every mode that plays a turn takes the same three clocks, in whole ms: a time
for this move, the player's game clock with an optional increment, or both,
where the time per move is a cap. One allocator divides a game clock on every
interface.

| | SIU `go auto` | NDJSON `play` | REPL `play` | `bot` TIME |
| --- | --- | --- | --- | --- |
| Time per move | `movetime 5000` | `"movetime":5000` | `5000` or `movetime 5000` | `5000` or `movetime=5000` |
| Left on the clock | `x-crab-time 300000` | `"time":300000` | `time 300000` | `time=300000` |
| Increment | `x-crab-inc 2000` | `"inc":2000` | `inc 2000` | `inc=2000` |
| Starting clock (optional) | `x-crab-basetime 300000` | `"basetime":300000` | `basetime 300000` | `basetime=300000` |
| None given | 10000 ms | 5000 ms | 5000 ms | refused |
| Ready to play | `readyok` after `isready` | `readyok` after `isready` | `ready: …` after `ready` | `crab: ready: …` on stderr |
| Report | `info x-crab-turn …` | `"clock":{…}` | last line of the answer | `ARENA_CLOCK …` |

- A turn's time runs from the moment its command arrives. Loading counts
  against it, and the report says how much it took. The REPL is the
  exception: it loads first, says so, and starts the clock when it is ready.
- A flag that is down (`time` zero or negative) is answered at once. Other
  negative numbers, fractions, words, and an increment or a starting clock
  without a clock are refused. Numbers above 10^12 are read as 10^12.
- The answer comes when it is due, with the best move the search has found by
  then, or the best static move if there is none.
  [Partial answers](siu.md#partial-answers) and the
  [clock report](siu.md#clock-report) have the details.

## Exit codes

| Status | Meaning |
| --- | --- |
| 0 | Success. `quit` and the end of input both end a session with 0 |
| 1 | A runtime error outside a protocol session |
| 2 | Usage: an unknown command or option, a missing or invalid option value |
| 3 | A word list that is not on this computer and cannot be fetched, or is unreadable or invalid, in a command that needs one (for the lexicon the position names, or `--lexicon` when it names none) or in `bot` (`--lexicon`, before its first row) |
| 4 | A weights file named explicitly (`CRAB_SPATIAL_LEAF_MODEL`) is missing, or `crab fetch` cannot get a network file. Crab's research match commands also exit 4 when the hybrid's weights are unavailable, unless given `--allow-cpu-fallback` |
| 5 | `crab check`: at least one word is not valid |
| 130 | `crab review`, ended with Ctrl-C |

On any status other than 0, crab writes `crab: error: <code> <detail>` to
stderr. The code is the one the protocols use (`data-not-found`,
`weights-unavailable`, ...). For `data-not-found` the text says why the list
could not be fetched and what to do. Inside an SIU or NDJSON session, errors are protocol
messages and never end the process. `crab siu` and `crab json` load word
lists lazily, at the first `isready`, or position or setting that names a lexicon, so a
missing lexicon is a protocol error there (`info string error
data-not-found`, or an NDJSON `error`), not exit status 3. The REPL also
loads lazily and reports a missing lexicon as a message, exiting 0. Options
are checked before anything is loaded, so a usage error is always status 2.

## Environment

| Variable | Meaning |
| --- | --- |
| `CRAB_DATA` | Word list folders, `;`-separated, searched after `--data` |
| `CRAB_KWG`, `CRAB_KLV` | A `.kwg` and `.klv2` named directly, used as a pair when both file stems are the lexicon asked for ([Word lists](#word-lists)) |
| `CRAB_WEIGHTS_DIR` | Where the hybrid's verified weights are looked for and saved to, in place of the user cache ([Weights](#weights)) |
| `CRAB_WEIGHTS_URL` | Download base URL for the weights (default: the release named in `crab_arena/weights.json`) |
| `CRAB_OFFLINE` | Any value except empty or `0`: never fetch anything, word lists and weights alike |
| `CRAB_LEXICA_DIR` | Crab's own folder of word lists, in place of the user's data folder |
| `CRAB_LEXICON_URL` | Another address with the published `LEX.kwg` and `LEX.klv2` files, `https://` or `file://` |
| `CRAB_GPU_DIR` | Where `crab setup gpu` puts NVIDIA's libraries, and where Crab looks for them first |
| `CRAB_SPATIAL_LEAF_MODEL` | A checkpoint file for the hybrid, used instead of the verified release weights. Provenance names it by its SHA-256 prefix (`model=<sha8>`) |
| `CRAB_SECOND_LEAF_MODEL` | A second checkpoint that long hybrid analyses judge positions with, used instead of `crab-net-2-v1.bin`, which the first long analysis fetches in the background if the hybrid was named. Without either they use one net |
| `APPDATA`, `LOCALAPPDATA`, `XDG_CONFIG_HOME`, `XDG_CACHE_HOME`, `XDG_DATA_HOME`, `HOME`, `USERPROFILE` | Where the config file, Crab's own folders, the caches and other programs' word lists are, as each system keeps them |

Other `CRAB_*` variables in the source belong to research commands and tests.
They do not affect the modes on this page.

## Word lists

For lexicon `LEX`, Crab needs a word graph `LEX.kwg` and leave values `LEX.klv2`. The program
contains neither. It takes the first place that holds both, in this order:

1. `--data`. SIU's `DataPath` replaces it for the session, and setting it
   drops the loaded data and the position;
2. `$CRAB_KWG` with `$CRAB_KLV`, when both files' stems are the lexicon
   (`NWL23.kwg` and `NWL23.klv2` for `NWL23`); otherwise both are ignored;
3. `$CRAB_DATA`;
4. `data = "DIR"` in the config file: `%APPDATA%\crab\config.toml` on
   Windows, `~/Library/Application Support/crab/config.toml` on macOS,
   `$XDG_CONFIG_HOME/crab/config.toml` (or `~/.config/...`) on Linux;
5. `data/` beside the executable, then `./data`;
6. Crab's own folder: `$CRAB_LEXICA_DIR`, else `%LOCALAPPDATA%\crab\lexica`,
   `~/Library/Application Support/crab/lexica`, or `$XDG_DATA_HOME/crab/lexica`
   (`~/.local/share/crab/lexica`);
7. the data folder of an installed Macondo (its config's `data-path`, then its default
   folder) or MAGPIE, and `data/` beside a `macondo` or `magpie` on `PATH` or one level up.

In Crab's own folder the two files lie side by side. In the others Crab looks for
`lexica/gaddag/LEX.kwg` or `lexica/LEX.kwg`, and
`lexica/LEX.klv2`, `lexica/gaddag/LEX.klv2` or `strategy/LEX/leaves.klv2`.

**Fetching.** If no place has the lexicon and it is a published one (`NWL23`, `NWL20`, `NWL18`,
`CSW24`, `CSW21`, `CSW19`, `ECWL`, or a later edition of NWL or CSW), Crab fetches both files once from
woogles.io into its own folder and checks their SHA-256. This happens in every mode. A host should know
three things:

- **When.** At the first `isready`, or the first position or setting that names the lexicon. It takes a few
  seconds, once per computer. No turn's clock includes it: a clock starts when the fetch has ended.
- **What Crab says.** SIU gets `info string x-crab-lexica <text>` lines. NDJSON and `bot` say it on stderr only.
- **When it fails.** The answer is `data-not-found`, with the reason. Crab never plays with
  another lexicon than the one asked for. A failed fetch is not tried again for a minute.

`crab fetch LEX` fetches ahead of time, and `CRAB_OFFLINE=1` turns fetching off. Who owns these lists is
in [the guide](../cli.md#word-lists).

**A word list without `LEX.klv2`**, such as one from `crab import`, plays with general leave values until
`crab leaves LEX` makes its own.

## Rack models

How sampled worlds deal the opponent's unknown tiles. Every mode runs
`bayesian` unless told otherwise; `uniform` stays available.

| Model | Meaning |
| --- | --- |
| `uniform` | Uniformly from the unseen tiles |
| `bayesian[:T]` | The default. RackNet's proposal of what the opponent kept after their last move, reweighed while the search runs by how likely that move was from each rack (a softmax over their candidate moves at temperature T, 3 by default). The proposal is RackNet V2 where its weights match the word lists (manifest key `racknet`), else V1. Both need NWL23 as Crab downloads it, or the NWL23 files of Macondo or MAGPIE. With other files the reweighing starts from uniform draws of the unseen tiles. A fallback is reported once on stderr. T is a plain positive decimal (`3`, `0.5`, `.5`) |
| `racknet` | The learned rack model, with uniform deals mixed in 5% of the time. RackNet V2 is a download, V1 is built in, and both need NWL23 as Crab downloads it, or the NWL23 files of Macondo or MAGPIE. With other files every deal is uniform |

Known opponent tiles (a CGP's opponent rack field, and the pins below) are
dealt in every world, whatever the model.

Any other spelling (`1e2`, `+3`, `3.`, `bayesian:`) is refused: `--rack-model`
exits 2, SIU's `X-Crab-RackModel` and NDJSON's `rack_model` get `bad-option`,
and the setting stays as it was.

## Opponent tiles

Three pins say what is known of the opponent's rack, with one meaning on
every interface. The opponent kept k tiles through their last move and drew
d after it: after parting with p tiles (a play or an exchange; 0 for a pass)
they drew d = min(p, max(0, r + p − 7)), r their rack size now, and kept
k = r − d. A pass draws nothing, and a refill that empties the bag (six
tiles played from a bag of three) leaves one kept and three drawn.

| Pin | The tiles are | CLI (`analyze`) | REPL | NDJSON `position` | SIU |
| --- | --- | --- | --- | --- | --- |
| kept | among the k kept | `--opp-kept TILES` | `opp kept TILES` | `"opp_rack":{"kept":"..."}` | `setoption name X-Crab-Opp-Kept value TILES` |
| drawn | among the d drawn | `--opp-drawn TILES` | `opp drawn TILES` | `"opp_rack":{"drawn":"..."}` | `setoption name X-Crab-Opp-Drawn value TILES` |
| known | on the rack, kept or drawn | `--opp-known TILES` | `opp known TILES` | `"opp_rack":{"known":"..."}` | `setoption name X-Crab-Opp-Known value TILES` |

- **Tiles.** Each pin is up to seven physical tiles, `A`–`Z` in any case
  and `?`, `.` or `_` for a blank. Pins are echoed and shown canonically:
  upper case, in alphabetical order, blanks as `?` last (`za_` is `AZ?`).
  A CGP's opponent rack field counts as known tiles besides the known pin.
- **Lifetime.** Pins belong to one position: any new position (SIU and
  NDJSON `position`, the REPL's `cgp`, `load`, `goto`, `next` and `prev`)
  starts with none. The REPL's `commit` plays a move on and moves the
  pinned tiles into the new mover's known rack. SIU's `position … moves`
  starts from the CGP it is given, so the position it reaches has no pins
  until they are set again. The REPL's
  `opp kept|drawn|known` with no tiles unpins that one, `opp clear` unpins
  all, and `opp` shows them; SIU unpins with an empty value or `<empty>`.
- **Searches.** Every rack model deals the pins exactly: `uniform` as it
  deals a CGP's known tiles, `racknet` and `bayesian` from their posterior
  given the pins, with their 5% uniform share dealing the pinned tiles plus
  a uniform draw of the rest. A position with known opponent tiles and
  tiles in the bag is analysed and played by the classical analyser
  (`x-crab-player=anytime-analysis`). With the bag empty the pins are
  checked but change nothing, since the opponent holds every unseen tile.
- **No last move.** Without one (a bare CGP), kept and drawn are bounded
  only by the rack size and count as known.
- **Display.** One string on every interface: SIU's `info string
  x-crab-opp-rack <display>`, NDJSON's `opp_rack_summary`, the REPL's
  `Opp rack: <display>`. SIU writes it, after `info string
  x-crab-known-opponent-tiles conditioned: …`, on `go sim` and `go auto`
  while the bag holds tiles. `go gen` writes neither line, `go infer`
  refuses the position (`cannot-infer opponent-tiles-known`) before any,
  and `go endgame` runs only with the bag empty, where nothing is shown.
  The display reads:
  - `5 kept [Q + 4?], 2 drawn [Z + 1?]`, then `, known [E]` when tiles are
    known either way. A side with nothing pinned shows `[n?]`, one with
    every tile pinned just the tiles;
  - `7 tiles [Z + 6?] (no last move: kept and drawn tiles count as known)`;
  - nothing when nothing is known or the bag is empty (the REPL says
    `Opp rack: nothing pinned`).
- **Refusals.** Pins that do not fit are refused with `bad-position
  opponent-pins: <why>` and change nothing; changing the mover's rack so
  that a pinned tile is no longer unseen is refused the same way:
  - `the pinned tiles JKQXZZ? are not all unseen (unseen: <tiles>)`;
  - `6 kept tiles pinned (AAAAAA), but the opponent kept at most 5 through their last move`;
  - `3 drawn tiles pinned (AAA), but the opponent drew at most 2 after their last move`,
    and after a pass `1 drawn tiles pinned (A), but the opponent drew at most 0 after their last move`;
  - `8 tiles pinned (AAAAABBC), but the opponent holds 7`.
  A pin of more than seven tiles is `bad-position rack-too-big: <n> tiles in
  <TILES>`, and a bad letter a `bad-position` from the rack reader (on the
  command line, both exit 2). SIU refuses a pin before any position with
  `no-position`.

## Weights

The default rack model downloads RackNet V2 (`crab-racknet-v2.bin`) on first
use, and `crab-deep-hybrid` downloads CrabNet (`crab-net-v1.bin`). Both are
listed in `crab_arena/weights.json` with their size and SHA-256. Without
RackNet V2, Crab uses the built-in V1. The rest of this section is about
CrabNet; RackNet V2 is looked for in the same places.
Crab looks for it in `weights/` beside the executable and in one store:
`CRAB_WEIGHTS_DIR` when it is set (searched first), otherwise the user cache
(`%LOCALAPPDATA%\crab\weights`, `~/Library/Caches/crab/weights`,
`$XDG_CACHE_HOME/crab/weights`). If neither has it, crab downloads it over
HTTPS on first use into that store and checks its hash. Provenance names a
checkpoint by the first eight hex digits of its SHA-256 (`model=<sha8>`). With
`CRAB_OFFLINE` set it does not download. When the weights cannot be had
(not found offline, a failed download, a bad checksum) or no CUDA device is
present, the modes on this page play `crab-deep-v2` on the CPU instead. For
missing weights they print `crab: crab-deep-hybrid's weights are not
available (<why>); playing crab-deep-v2 on the CPU instead` once on stderr.
The exit status stays 0. In SIU a game turn's provenance carries
`x-crab-player=crab-deep-v2 x-crab-fallback=weights-unavailable` or
`x-crab-fallback=no-cuda`. A GPU that fails during a session leaves the rest of
it to `crab-deep-v2` too, tagged `x-crab-fallback=gpu-failed`, and so are the turns that began
while a GPU engine chosen by `best` was loading, tagged `x-crab-fallback=gpu-loading`
([../cli.md](../cli.md#fallback-behaviour)). An analysis is crab-deep-v2's classical analyser
and reports `x-crab-player=anytime-analysis` without a fallback tag, except
an analysis that started while the player was still building, which carries
the tag at its end, or from the start if it has a number of iterations or a
stop condition and `best` chose the engine ([siu.md](siu.md#output)).
