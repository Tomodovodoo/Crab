# How the networks were trained

Crab uses two learned models:

- **CrabNet** judges board positions for the GPU engine, `crab-deep-hybrid`.
- **RackNet** guesses which tiles the opponent kept. Both engines use it.

Both were trained with the Rust code in this repository, and CrabNet also with
its own CUDA kernels. Neither needs Python or a deep-learning framework.

## What you can and cannot do today

The training code is public, but **you cannot yet retrain
CrabNet from a public checkout by following steps**. The programs still expect
files and a machine set-up from our own training runs. A portable version is
planned for a later release.

| Step | From a public checkout |
| --- | --- |
| Build every training program | Works |
| Load your own CrabNet or RackNet file in `crab` | Works |
| Score a CrabNet checkpoint on a file of positions (`searched-fit --continuous-eval`) | Works, on an NVIDIA GPU |
| Fit RackNet from your own game records | Works, but you must write the records in the format that the program reads |
| Generate the first CrabNet training games (`gen0-produce`) | Windows only, NWL23 only, with fixed sets of deals |
| Train the first CrabNet (`gen0-fit`) | Does not work: it needs a `sizing.json` file from our own speed tests |
| Run self-play training (`tools/continuous_selfplay.py`) | Does not work: it needs our starting games and our first checkpoint |

The programs that need Windows bind themselves to fixed processor cores and
stop on other systems. The CrabNet training programs, `--continuous-eval` too,
accept only the two NWL23 files that we used: Macondo's `NWL23.kwg` with
MAGPIE's `NWL23.klv2`. Their hashes are in
[benchmarks.md](benchmarks.md#word-list-files).

## Build

You need Rust 1.98 or later. The CUDA toolkit is not needed to build. To train
or score CrabNet you need an NVIDIA GPU and the
[CUDA run-time libraries](cli.md#cuda-runtime-libraries).

```sh
cargo build --release --locked --manifest-path crab_arena/Cargo.toml --features stage2,training-data --bin crab-arena --bin gen0-produce --bin gen0-fit --bin searched-produce --bin searched-fit
cargo build --release --locked --manifest-path crab-core/Cargo.toml --example racknet --features joint-leaf
```

The programs are written to `crab_arena/target/release/` and
`crab-core/target/release/examples/`.

## CrabNet

### The model

CrabNet has 4,458,660 parameters in a 17.8 MB file. Its input is a position in
the middle of a simulated game, seen by the player who just moved, before that
player draws new tiles:

- 272 numbers for each square: tiles, blanks, premium squares, which letters
  fit there, and how well the kept tiles and the unseen tiles fit;
- 64 numbers for the whole position: kept tiles, unseen tiles, scores, tiles in
  the bag and the count of scoreless turns;
- 128 numbers about the simulated game so far.

The network has 11 layers. Some look at neighbouring squares, some look along
whole rows and columns, and one looks at the whole board at once. The output is
a probability for each final point difference from -129 to +129. Crab adds
these up to get the chance to win.

### Stage 1: a first network from fast games

`gen0-produce` plays whole games with a simple rule: take the move with the
best score plus value of the tiles kept. On one in five turns it picks another
good move at random, so that the network sees more kinds of position. It also
plays short side lines, because the search asks for positions inside simulated
games. Each position is labelled with the final point difference, or with the
exact result when a later empty-bag position was solved.

`gen0-fit` trains on those positions: four passes, 256 positions from
different games in each step, AdamW with a peak learning rate of 3e-4, and a
running average of the weights. Every position is also shown with rows and
columns swapped.

### Stage 2: self-play

After that, the engine learns from its own games in one continuous loop:

1. **Play.** The current engine plays many games at once. With 8 or more tiles
   in the bag every turn looks at least four plies ahead. A quarter of the
   games start from the middle of an earlier game, with 20 tiles in the bag, to
   get more late positions.
2. **Train.** After every 2,500 new games the network trains on about 60,000
   positions. Half come from the newest games and half from the last 75,000.
   The label is the real result of the game, or the exact value where the
   empty-bag solver finished.
3. **Check and swap.** The new network replaces the old one if its outputs are
   valid, if its error on a fixed set of positions has not grown by more than
   0.03 nats against the first network, and if it plays two test deals without
   an error. No match result is needed to pass.

Two extra outputs help during training and are not in the published file. They
learn from results with some of the luck of the tile draws removed.

### Keep training and test games apart

A seed decides the order of the tiles in a game. Use separate seed ranges for
training, for validation and for matches. If a deal appears in two of them, the
test is no longer fair. The training code splits by seed for this reason.

### Try a checkpoint

A checkpoint is one file with the weights. Load it with `--weights`:

```sh
crab analyze --engine hybrid --weights my-checkpoint.bin --movetime 5000 --cgp "15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/6R3NO3/10DE3/15/15/15 AEEIJNR/ 37/111 0"
```

`searched-fit --continuous-eval` measures a checkpoint on a file of recorded
positions, one JSON object per line, as `searched-produce --continuous` writes
them:

```sh
searched-fit --continuous-eval NWL23.kwg NWL23.klv2 my-checkpoint.bin positions.jsonl report.json
```

The report gives the error of the win chance (Brier score and log loss), the
error of the point difference, and how well the predicted chances match what
happened, for each range of tiles in the bag.

These numbers find mistakes. They do not tell you which network plays better.
For that, play paired games: every deal twice, with the seats swapped.
[benchmarks.md](benchmarks.md) explains how we do it.

## RackNet

RackNet looks at the board, the unseen tiles and the opponent's last move, and
gives a probability for every set of tiles that the opponent may have kept. It
runs on the CPU.

### The model

The published file, RackNet V2, has 219,036 parameters in 876 KB. It deals the
kept tiles one at a time. For each tile it starts from the exact chance of a
random draw and multiplies it by a learned correction. If all corrections are
1, the result is an ordinary random draw.

RackNet V1 is an older model with 976 numbers, built into the program. Crab
uses it when the V2 file is not available.

Both were trained with Macondo's `NWL23.kwg`, which is also the file that Crab
downloads, and MAGPIE's `NWL23.klv2`. They also run with the leave file that Crab
downloads and with MAGPIE's word graph, and with no other lists. The RackNet file
stores the hashes of the files it was trained with, and Crab checks them.
[The command-line guide](cli.md#opponent-rack-models---rack-model) explains what
happens with other lists.

### Fit your own

The program is `racknet` in `crab-core/examples/racknet.rs`. It reads two
files: `OPPONENTS`, turns of other engines, and `BUFFER`, games that Crab
played against itself. Either may be empty, as long as the other holds enough
games. The structures at the top of the source file give the fields of each
line. Turns marked `test` and games marked `holdout` are kept for the final
measurement. One deal in ten of the rest is kept for validation.

| Command | What it does |
| --- | --- |
| `racknet export KWG KLV OPPONENTS BUFFER GAMES SHARDS` | Turns game records into training files |
| `racknet gradcheck KLV SHARDS` | Checks the training mathematics |
| `racknet fit2 KWG KLV SHARDS OUT EPOCHS ROWS_PER_EPOCH EXTERNAL_WEIGHT DECAY` | Trains, and stores the hashes of both word files in the result |
| `racknet alpha KLV SHARDS IN OUT` | Sets how strongly the corrections count, on the validation games |
| `racknet eval2 KWG KLV OPPONENTS BUFFER GAMES OUT_DIR WEIGHTS WITH_STATIC` | Measures the result on games that were not used for training |
| `racknet bench2 KWG KLV OPPONENTS BUFFER GAMES OUT_DIR N WEIGHTS` | Measures its speed |

To use your file, set `CRAB_RACKNET_MODEL` to its path. This is also the way to
get RackNet for another lexicon or another leave file.

The results of the published file are in
[benchmarks.md](benchmarks.md#guessing-the-opponents-tiles).

## More

- [Architecture](architecture.md): how the search uses both models.
- [Benchmarks](benchmarks.md): results and how to repeat them.
