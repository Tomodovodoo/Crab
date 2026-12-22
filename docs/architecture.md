# How Crab chooses a move

This page explains what Crab does on a turn, and where it is weak. It assumes that you
know Scrabble. A few words come back often:

- **Bag**: the tiles that nobody has drawn yet. How many are left decides how Crab
  searches.
- **Leave**: the tiles that stay on a rack after a move.
- **Equity**: the points of a move plus the average value of its leave.
- **World**: one guess at everything hidden, that is, the opponent's rack and the order
  of the bag.
- **Rollout**: playing a few moves ahead in one world.
- **Match points**: 1 for a win, one half for a tie, 0 for a loss. Crab picks the move with
  the most match points on average, not the most points on the board.

## Overview

| Tiles in the bag | `crab-deep-v2` (CPU) | `crab-deep-hybrid` (GPU) |
| --- | --- | --- |
| 15 or more | Rollouts of six moves, judged by a win formula | Rollouts of four moves, judged by the network, with a first check on the CPU |
| 8 to 14 | The same | Rollouts of six moves, judged by the network |
| 2 to 7 | Rollouts, then a second stage with endgames | The same as the CPU engine |
| 1 | Tries each tile that can be the last one | The same as the CPU engine |
| 0 | Solves the endgame | The same as the CPU engine |

This is what Crab does when it has to play a move. When you ask it to analyse a position,
it uses [another search](#analysis-without-a-time-limit) that never drops a move.

## Finding moves

Crab reads a word graph (`.kwg`) and a leave table (`.klv2`), the formats of
[wolges](https://github.com/andy-k/wolges) that Macondo and MAGPIE also use.

- To list every legal move, Crab walks the word graph from each square where a word can
  start or connect.
- Inside a rollout it needs only the move with the highest equity. A second index, keyed by
  sets of letters, finds that move. Crab first works out the most that each spot on the
  board can give, and skips spots that cannot beat the best move so far.

## Eight or more tiles in the bag

### The CPU engine

1. Crab takes the 64 legal moves with the highest equity.
2. It plays each move ahead six moves in sampled worlds. All replies are the move with the
   highest equity. At the end of a rollout, a formula turns the score difference, the
   size of the bag and the turn into a chance of winning.
3. All moves are compared in the same worlds, so luck hits them alike. Crab drops the
   weaker half in steps and spends the time it saves on the rest. It stops early when one
   move is clearly best.

The amount of work decides the result, not the number of threads: with a fixed number of
worlds, Crab gives the same answer on any number of threads.

### The GPU engine

The network, CrabNet, looks at a position at the end of a rollout and estimates who wins. It
does not suggest moves. All moves come from the move generator.

At 15 or more tiles in the bag:

1. The CPU plays the 64 moves ahead in 192 worlds, as above, and keeps the best 32.
2. The remaining moves get rollouts of four moves. At each reply, the network compares a few
   candidates (four at the first reply, two later), and the best one is played. The player to
   reply sees only what a real player would see.
3. The CPU plays the same moves ahead without the network, in eight times as many worlds.
   Crab uses the difference to cancel part of the luck in the network's results.

At 8 to 14 tiles in the bag, the engine uses rollouts of six moves. The replies are the
moves with the highest equity, and the network judges the end.

In a game with a clock, the engine divides its time itself. The plan is written for 60
seconds a player and scales with the clock the game started on.

### CrabNet

CrabNet has 4.5 million numbers. It sees the board as 15 × 15 squares, each with 272
features: tiles, bonus squares, which letters fit there, and how well the known and unseen
tiles fit. It also sees the scores, the size of the bag and the leave of the player who moved.
Its eleven layers mix convolutions, attention along rows and columns, and board-wide
averages. The output is a probability for each final score difference from -129 to +129.
The chance of winning follows from that. [training.md](training.md) explains how it was trained.

## Two to seven tiles in the bag

Both engines do the same here, in two stages. Each may use half of the turn's time.

1. The search of the CPU engine compares up to 64 moves, six moves deep.
2. The best six go to a second stage. It plays each of them out until the bag is empty, in
   the same draws, and searches the endgame that follows. Each endgame search stops after
   768 positions. If it has not finished by then, its best estimate counts.

The search keeps a lower and an upper bound for each of the six moves. It drops a move as
soon as the bounds show that it cannot be the best.

## One tile in the bag

Crab tries each tile that can be the last one. For the 16 moves with the highest equity, and
for a pass, it works out what follows each draw and searches the endgames. In the time that
is left it checks the other legal moves, and switches if it can prove that one is better.

## An empty bag

Now both racks are known, and Crab can solve the position. It first searches for the result,
win, tie or loss, and then for the exact score. It remembers positions it has seen during
the game.

If the search finishes, the value is exact and Crab says so. If the time runs out, Crab plays
the best move of its deepest finished search and marks the value as an estimate.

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
the search starts at once. After 256 different racks Crab stops scoring new ones and draws
from those it has.

After an exchange or a pass, there is no such weighing. Then the default is RackNet alone.

**RackNet and the word lists.** RackNet learned from NWL23 games. It runs with the NWL23
files that Macondo and MAGPIE install, and with no others:

| Word lists | RackNet v2 file | Play and analysis | Match commands of `crab-arena` |
| --- | --- | --- | --- |
| NWL23 from Macondo or MAGPIE | found | RackNet v2 | run |
| NWL23 from Macondo or MAGPIE | not found | RackNet v1, a much smaller model inside `crab` | stop with exit code 4 unless you pass `--allow-racknet-v1` or `--allow-cpu-fallback` |
| Any other, such as CSW24 | either | no RackNet: racks start equally likely | the same |

[benchmarks.md](benchmarks.md#guessing-the-opponents-tiles) shows how good these guesses are.

**Tiles you know.** You can tell Crab which tiles the opponent kept, drew or has. Crab then
deals those tiles in every world and guesses the rest with the same model.
[cli.md](cli.md#pinning-the-opponents-tiles) gives the commands.

## Analysis without a time limit

A game turn drops moves on the way, and more time after that cannot bring them back. An
analysis (`crab analyze`, or `sim` and `infinite` in the console) works differently:

- **No move is dropped.** Every candidate stays in. The best ones get the most worlds, and
  each of the others gets at least 1/32 as many as the leader, so a move that was
  underrated can climb back.
- **It looks further as time passes**, depending on the bag:
  - 31 or more tiles: always six moves ahead. More time gives more worlds.
  - 8 to 30 tiles: six moves ahead at first. Once the leader is clear, or has 50,000 worlds,
    rollouts go on until the bag is empty and the endgame is searched. The limit on
    each endgame search grows from 16,000 to 8 million positions.
  - 1 to 7 tiles: rollouts run to the end from the start, with the same growing limits.
  - Empty bag: every legal move is solved, with limits that grow each round.
- **It says what is proved.** `exact` marks a move whose value is proved. The best
  move is proved only when every legal move has an exact value.
- **It stops at once.** `stop` ends the search and prints the latest full result.
  [In one test](release/STOP-LATENCY.md) that took 3 to 4 milliseconds.

With `--engine hybrid` and at least eight tiles in the bag, an analysis repeats the GPU
engine's game search with more and more time instead. That search does drop moves, and it
reports the chance of winning only, without the expected score.

## Known limits

- **Two to seven tiles in the bag is the weakest part.** The second stage compares only six
  moves. Its endgame searches stay at 768 positions, however much time is left, unless
  all six moves empty the bag. When a move leaves tiles in the bag, the opponent's
  reply in that stage is chosen from two moves with a very short search. So Crab can
  overrate moves that leave a few tiles.
- **The guess about the opponent's tiles is not used everywhere.** At two to seven tiles in
  the bag only the first stage uses it. At one tile in the bag Crab does not use it at all.
- **The guess is worst late in the game.** The weighing by the last move uses one setting for
  the whole game. With few tiles left, good players choose moves for other reasons than
  equity, and then it can be worse than an even guess. Nothing in the default
  model guarantees a minimum share of evenly drawn racks.
- **It rarely stops early.** Once the default model has its 256 racks, Crab treats its
  error as larger than it is. The CPU engine then mostly uses its full time, and an
  analysis at 8 to 30 tiles in the bag usually waits for the 50,000 worlds before it
  looks further.
- **The win formula is simple.** It has one setting for 1 to 7 tiles in the bag, one for 8 to
  30 and one for 31 or more, so its estimates jump at those borders. It was fitted to NWL23
  games. With other lexica, treat the chance of winning as approximate.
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
