# How Crab chooses a move

This page explains what Crab does on a turn, and where it is weak. It assumes that you
know Scrabble. A few words come back often:

- **Bag**: the tiles that nobody has drawn yet. How many are left decides how Crab
  searches.
- **Leave**: the tiles that stay on a rack after a move.
- **Equity**: the points of a move, plus the average value of its leave, plus a small
  value for how many tiles it plays with this many tiles in the bag.
- **World**: one guess at everything hidden, that is, the opponent's rack and the order
  of the bag.
- **Rollout**: playing a few moves ahead in one world.
- **Match points**: 1 for a win, one half for a tie, 0 for a loss. Crab picks the move with
  the most match points on average, not the most points on the board.

## Overview

| Tiles in the bag | `crab-deep-v2` (CPU) | `crab-deep-hybrid` (GPU) |
| --- | --- | --- |
| 31 or more | Rollouts of six moves, judged by a win formula | Rollouts of four moves, judged by the network, with a first check on the CPU |
| 15 to 30 | The same | The same as the CPU engine |
| 8 to 14 | The same | Rollouts of six moves, judged by the network |
| 5 to 7 | Rollouts, then a second stage with endgames | The same as the CPU engine |
| 1 to 4 | Compares every move against every rack the opponent can have | The same as the CPU engine |
| 0 | Solves the endgame | The same as the CPU engine |

This is what Crab does when it has to play a move. When you ask it to analyse a position,
it uses [another search](#analysis-without-a-time-limit) that never drops a move.

## Finding moves

Crab reads a word graph (`.kwg`) and a leave table (`.klv2`), the formats of
[wolges](https://github.com/andy-k/wolges) that Macondo and MAGPIE also use. It
[fetches them](cli.md#word-lists) by itself, or makes them from your own word list.

- To list every legal move, Crab walks the word graph from each square where a word can
  start or connect.
- Inside a rollout it needs only the move with the highest equity. A second index, keyed by
  sets of letters, finds that move. Crab first works out the most that each spot on the
  board can give, and skips spots that cannot beat the best move so far.
- The part of equity that depends on the number of tiles played is a table, fitted to the
  moves that strong engines played (`crab-core/src/movegen/tiles_left.rs`). Exchanges and
  passes get no such value.

The numbers in equity and in the win formulas are in `crab-core/src/tuned.rs`. They are fitted
to recorded games, and a new fit is kept only if it predicts other games better.

## Eight or more tiles in the bag

### The CPU engine

1. Crab takes the 64 legal moves with the highest equity.
2. It plays each move ahead six moves in sampled worlds. All replies are the move with the
   highest equity. At the end of a rollout, a formula turns the score difference, the
   leaves, the size of the bag and the turn into a chance of winning.
3. All moves are compared in the same worlds, so luck hits them alike. Crab drops the
   weaker half in steps and spends the time it saves on the rest. It stops early when one
   move is clearly best, or when more time can no longer gain anything that matters.
4. A move's equity counts as much as 40 worlds in every comparison. So a handful of worlds
   cannot overrule it, and thousands can. When time is too short to try every move in at
   least four worlds, Crab first drops the half with the lowest value so far.

The amount of work decides the result, not the number of threads: with a fixed number of
worlds, Crab gives the same answer on any number of threads.

### The GPU engine

The network, CrabNet, looks at a position at the end of a rollout and estimates who wins. It
does not suggest moves. All moves come from the move generator.

At 31 or more tiles in the bag:

1. The CPU plays the 64 moves ahead in 192 worlds, as above, and keeps the best 32.
2. The remaining moves get rollouts of four moves. At each reply, the network compares a few
   candidates (four at the first reply, two later), and the best one is played. The player to
   reply sees only what a real player would see.
3. The CPU plays the same moves ahead without the network, in eight times as many worlds.
   Crab uses the difference to cancel part of the luck in the network's results.

At 8 to 14 tiles in the bag, the engine uses rollouts of six moves. The replies are the
moves with the highest equity, and the network judges the end.

At 15 to 30 tiles in the bag, the CPU engine's search plays. On 93 positions from the GPU
engine's own games where the two chose differently, the CPU engine's move was worth more.

The network needs some time before it helps: about 1 second at 31 or more tiles and 0.3
seconds at 8 to 14, on 12 threads and an RTX 3070 Ti. Crab measures this on its own turns.
It gives a shorter turn to the CPU engine's search.

### CrabNet

CrabNet has 4.5 million numbers. It sees the board as 15 × 15 squares, each with 272
features: tiles, bonus squares, which letters fit there, and how well the known and unseen
tiles fit. It also sees the scores, the size of the bag and the leave of the player who moved.
Its eleven layers mix convolutions, attention along rows and columns, and board-wide
averages. The output is a probability for each final score difference from -129 to +129.
The chance of winning follows from that. [training.md](training.md) explains how it was trained.

## Five to seven tiles in the bag

Both engines do the same here, in two stages. Each may use half of the turn's time.

1. The search of the CPU engine compares up to 64 moves, six moves deep.
2. The best six go to a second stage. It plays each of them out until the bag is empty, in
   the same draws, and searches the endgame that follows. Each endgame search stops after
   768 positions. If it has not finished by then, its best estimate counts.

The search keeps a lower and an upper bound for each of the six moves. It drops a move as
soon as the bounds show that it cannot be the best.

## One to four tiles in the bag

Few racks are possible now, so Crab stops sampling. It compares every legal move against
every rack that the opponent can have (`crab-core/src/player/pre_endgame.rs`).

- **What each player knows.** The opponent sees the board and their own rack, not the bag and
  not the tiles that Crab kept. So for each rack they get one best reply, whatever is in the
  bag. Crab's own later moves follow the same rule. Once the bag is empty, both play
  perfectly.
- **It works in passes.** The first pass plays each game out with the moves of highest
  equity. Later passes search the replies and the endgames, further each time. The most
  promising moves go first. Only a proof drops a move.
- **It ends by itself** when it has proved that no other move is better, or when the turn's
  time ends. Then the move with the best estimate is played.

An analysis and `go peg` use the same solver.

## An empty bag

Now both racks are known, and Crab can solve the position. It first searches for the result,
win, tie or loss, and then for the exact score. It remembers positions it has seen during
the game.

If the search finishes, the value is exact and Crab says so. If the time runs out, Crab plays
the best move of its deepest finished search and marks the value as an estimate.

## How long a turn takes

In a game with a clock, one routine decides what every turn may use, for both engines and
every protocol (`crab-core/src/player/clock.rs`). It looks at the time left, the increment,
the tiles in the bag and on the rack, and the score.

- **Late turns get more.** A turn at 1 to 4 tiles in the bag counts ten times as much as a
  turn in the opening, one at 8 tiles five times, and one with an empty bag three times.
- **Decided games get less**, down to a fifth, once the score difference is larger than the
  tiles that are left usually make up.
- **Two limits.** A search stops when its move is settled, and otherwise at a target. The
  empty-bag solver and the solver for 1 to 4 tiles may go on to a second, later limit when
  more time could still change the move.
- **A reserve** of 200 ms is kept back for answers that arrive late, or a twentieth of the
  starting clock if that is more, up to two seconds.

The usual target per turn, from a replay of 768 games of one match, and the part of the clock
that is left at the end:

| Clock | 31+ | 15–30 | 8–14 | 5–7 | 1–4 | Empty | Left over |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 s | 42 ms | 53 ms | 89 ms | 162 ms | 208 ms | 106 ms | 43% |
| 5 s | 277 ms | 332 ms | 547 ms | 990 ms | 1.3 s | 636 ms | 32% |
| 60 s | 3.4 s | 4.1 s | 6.7 s | 12.2 s | 15.6 s | 7.8 s | 31% |
| 5 min + 3 s | 19.8 s | 24 s | 39 s | 70 s | 90 s | 45 s | 33% |
| 25 min | 89 s | 106 s | 174 s | 315 s | 404 s | 201 s | 29% |

## Guessing the opponent's tiles

What the opponent played says something about what they kept. `--rack-model` chooses how
Crab uses that when it samples worlds.

| Model | How the opponent's kept tiles are drawn |
| --- | --- |
| `uniform` | Every unseen tile is equally likely |
| `racknet` | From RackNet, a small network that learned from games which tiles players keep after a move |
| `bayesian` (default) | From RackNet, and then weighed by the opponent's last move |

The tiles that the opponent drew after their move are always random.

**The default.** For each rack that Crab draws, it asks how well the opponent's last move
fits. If a much better move was possible with that rack, the rack becomes less likely.
Crab assumes that a player's chance of choosing a move falls as the move loses equity
(`bayesian:3` sets how fast, in points). Two extra threads do this while the search runs, so
the search starts at once. After a number of different racks Crab stops scoring new ones and
draws from those it has: 256 on a turn of half a second or less, rising with the time to
8,192 on a turn of 16 seconds.

With 14 tiles in the bag or fewer, a move says less about the leave. There the weighing
counts for a part only, and RackNet for the rest: 30% at 1 to 4 tiles, 40% at 5 to 7, 50% at 8
to 10 and 65% at 11 to 14.

After an exchange or a pass, there is no such weighing. Then the default is RackNet alone.

**RackNet and the word lists.** RackNet learned from NWL23 games. It runs with the NWL23
files that Crab downloads, with those of Macondo and MAGPIE, and with no others:

| Word lists | RackNet v2 file | Play and analysis | Match commands of `crab-arena` |
| --- | --- | --- | --- |
| NWL23, as Crab downloads it or from Macondo or MAGPIE | found | RackNet v2 | run |
| The same | not found | RackNet v1, a much smaller model inside `crab` | stop with exit code 4 unless you pass `--allow-racknet-v1` or `--allow-cpu-fallback` |
| Any other, such as CSW24 or your own list | either | no RackNet: racks start equally likely | the same |

[benchmarks.md](benchmarks.md#guessing-the-opponents-tiles) shows how good these guesses are.

**Tiles you know.** You can tell Crab which tiles the opponent kept, drew or has. Crab then
deals those tiles in every world and guesses the rest with the same model.
[cli.md](cli.md#pinning-the-opponents-tiles) gives the commands.

## Analysis without a time limit

A game turn drops moves on the way, and more time after that cannot bring them back. An
analysis (`crab analyze`, or `sim` and `infinite` in the console) works differently:

- **No move is dropped.** Every candidate stays in. The best ones get the most worlds, and
  each of the others gets at least 1/32 as many as the leader, so a move that was
  underrated can climb back. In a long run the list grows from 64 moves to 256 and then
  1,024.
- **It looks further as time passes.** At 5 or more tiles in the bag it starts with six
  moves ahead (at 5 to 7 tiles, to the end of the game). When more of that no longer tells
  the best moves apart, those are played to the end of the game, with both players searching
  their replies. There are three such levels, each more careful than the last. All worlds of
  all levels count toward one value, so a longer run builds on a shorter one.
- **At 1 to 4 tiles** it is the solver described above, and it can end by itself.
- **At an empty bag** every legal move is solved, with limits that grow each round.
- **The errors it prints are honest.** They include the levels that it has not played yet and
  what it does not know about the opponent's rack.
- **It says what is proved.** `exact` marks a move whose value is proved. The best
  move is proved only when every legal move has an exact value.
- **It stops at once.** `stop` ends the search and prints the latest full result.
  [In one test](release/STOP-LATENCY.md) that took 3 to 4 milliseconds.

With `--engine hybrid` and at least eight tiles in the bag, the CPU analysis opens and
answers while the network loads. Then the network takes over with one search that goes on
until its time, a limit or `stop` ends it. It drops no moves either, and reports the chance of
winning and the expected score. It keeps the depth of the GPU engine's game search however long
it runs: more time gives more worlds.

## Known limits

- **Five to seven tiles in the bag is the weakest part.** The second stage compares only six
  moves. Its endgame searches stay at 768 positions, however much time is left, unless
  all six moves empty the bag. When a move leaves tiles in the bag, the opponent's
  reply in that stage is chosen from two moves with a very short search. So Crab can
  overrate moves that leave a few tiles.
- **Three or four tiles in the bag often cannot be solved in a game turn.** Crab then plays
  the best estimate and says that it is not proved.
- **The guess about the opponent's tiles is worst late in the game.** With few tiles left,
  good players choose moves for other reasons than equity.
- **The win formulas are fitted to NWL23 games.** With other lexica, treat the chance of
  winning as approximate. CrabNet's searches keep an older formula with three steps, because
  the network was trained with it.
- **CrabNet and RackNet know only NWL23.**
- **Crab does not think during the opponent's turn.**

## The source code

| Folder | Contents |
| --- | --- |
| `crab-core/` | Rules, move generation, the CPU engine, endgames, the guess about the opponent's tiles, analysis |
| `crab_inference/` | CrabNet on CUDA: running it and training it |
| `crab_arena/` | The `crab` program, the GPU engine, matches between engines, and the training programs |
| `crab_train/` | Older training code. The engine does not use it |
| `docs/api/`, `tools/crabclient/` | The protocols and the Python client |
| `tools/conformance/` | Tests of the protocols against Macondo and the public SIU test suite |
| `tools/release/` | Packaging |

Much of `crab_arena` is research code. Its comments and commands sometimes mention scripts
and notes that are not in this repository.
