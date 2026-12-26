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
| 15 or more | Rollouts of six moves, judged by a win formula. In a longer turn, better ones for the last few moves | The CPU engine's rollouts, and beside them rollouts of four moves, judged by the network |
| 8 to 14 | Rollouts of six moves, judged by a win formula | Rollouts of six moves, judged by the network and the formula |
| 5 to 7 | Plays the moves out to the end of the game, the close ones with better replies and endgames | The same as the CPU engine |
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
- The leave in equity is the value in the leave table, a little higher or lower for each
  letter kept. There is one set of these corrections for up to 11 tiles in the bag, one for
  12 to 40 and one for more. They hold for the two NWL23 tables that MAGPIE and Macondo
  publish, and any other is used as it is. The networks and the win formulas read the table's
  own values.

The numbers in equity and in the win formulas are in `crab-core/src/tuned.rs`. They are fitted
to recorded games, and a new fit is kept only if it predicts other games better.

## Eight or more tiles in the bag

### The CPU engine

1. Crab takes the 64 legal moves with the highest equity.
2. It plays each move ahead six moves in sampled worlds. All replies are the move with the
   highest equity. At the end of a rollout, a formula turns the score difference, the
   leaves, the size of the bag and the turn into a chance of winning. A rollout stops
   sooner when the bag runs out. The player to move then makes its best static move, and
   another formula judges the score difference and the tiles that both sides still hold
   (`crab-core/src/player/match_expectation/first_empty.rs`). It is fitted to 350,000 such
   endings that Crab's solver judged.
3. All moves are compared in the same worlds, so luck hits them alike. Crab drops the
   weaker half in steps and spends the time it saves on the rest. It stops early when one
   move is clearly best, or when more time can no longer gain anything that matters.
4. A move's equity counts as much as 40 worlds in every comparison. So a handful of worlds
   cannot overrule it, and thousands can. When time is too short to try every move in at
   least four worlds, Crab first drops the half with the lowest value so far.
5. After some thousands of worlds, luck is a smaller problem than what the rollouts get
   wrong: they stop after six moves, and both sides pick replies by equity alone. So when few
   moves are still close and enough of the turn is left, Crab spends the rest on better worlds
   for those moves only (`crab-core/src/player/finalists.rs`,
   `crab-core/src/player/analysis/deeper.rs`). It plays the same line further, below 31 tiles
   to its end, or searches one of its replies, and adds what that changes to what it knew. A
   change counts for less as long as few worlds support it. A short turn never gets this far.

The amount of work decides the result, not the number of threads: with a fixed number of
worlds, Crab gives the same answer on any number of threads.

### The GPU engine

The network, CrabNet, looks at a position at the end of a rollout and estimates who wins. It
does not suggest moves. All moves come from the move generator.

This engine has two judges: the network, and the CPU engine's rollouts with their win
formula. They are not wrong about the same moves, so Crab decides on a value made of both. The
cuts, the move that is played and the leader shown on the way all use it
(`crab-core/src/player/cutoff/judges.rs`).

At 15 or more tiles in the bag:

1. The CPU plays the 64 moves ahead in 192 worlds, as above, and keeps the best 32.
2. The remaining moves get rollouts of four moves. At each reply, the network compares a few
   candidates (four at the first reply, two later), and the best one is played. The player to
   reply sees only what a real player would see. The two players draw from opposite ends of
   the bag, so a move that takes more tiles does not change what the opponent draws. That
   makes two moves easier to compare.
3. The CPU plays the same moves ahead without the network, in eight times as many worlds.
   Crab uses the difference to cancel part of the luck in the network's results.
4. Until the turn ends, the rollouts of step 1 go on for the moves that are left. They run
   whenever the network's search waits for the graphics card. Once eight moves or fewer are
   left and the CPU has seen them in 1,500 worlds, it plays them in better worlds, as the CPU
   engine does at the end of a longer turn.

How much each judge counts here depends on two things:

- **The bag.** With up to 22 tiles each counts for half. With more tiles the network counts for
  more, up to 70% at 38. The network is the better judge of a single position, but its
  rollouts are two moves shorter. That matters most with a middling bag.
- **How much it has seen.** A judge that has seen a move in only a few worlds counts for less.
  300 of the network's worlds weigh as much as 1,500 of the CPU's. The better worlds can
  make the CPU's judgement count for up to twice as much. As in the CPU engine, a
  move's equity counts for as much as 40 worlds.

At 8 to 14 tiles in the bag, the engine uses rollouts of six moves, and the replies are the
moves with the highest equity. Those are the rollouts of the CPU engine. So both judges look
at the end of every one of them, and no second set is needed. There the network counts for
85%, 75% and 65% with 1, 4 and 8 or more tiles left. Many of these rollouts stop earlier, where
the bag runs out. The CPU engine has a good formula for that point, so each counts for half.

The network needs some time before it helps: about 1 second at 15 or more tiles and 0.3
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

Both engines do the same here (`crab-core/src/player/late_mid.rs`). Crab plays every move out to
the end of the game, all of them in the same worlds: one rack for the opponent and one order of
the bag. A turn compares 100 to 1,000 moves, more when it has more time.

- **It starts cheap.** The first worlds are played with the moves of highest equity, and a
  curve fitted to solved endings judges how they end.
- **Close moves get better worlds.** There are three more levels. Each measures, in fewer
  worlds, what better replies and solved endgames change against the level before it, with up
  to 1,000, 4,000 and 32,000 positions for one endgame. If an endgame is not finished by then,
  its best estimate counts.
- **A reply is chosen fairly.** The player who replies sees the board and their own rack, not
  the bag or the other rack. So the same reply is played in every world that looks the same to
  them.
- **The work goes where it can change the choice.** After every round Crab works out what each
  rival could still cost, and spends the next round on the moves and levels that lower this
  most. No move is dropped.
- **It ends by itself** when no other move is expected to be worth 0.001 points of a hundred
  more. This is an estimate, not a proof.

A turn too short for 20,000 such games uses rollouts of six moves instead. The best six moves
then go to a second stage that plays them out until the bag is empty and searches the endgames.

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
every protocol (`crab-core/src/player/clock.rs`). It looks at the time left, the increment and
the tiles in the bag and on the rack. Time that is left when the game ends was wasted, so it
keeps back only what the later turns will probably use.

- **Late turns get more.** A turn at 1 to 4 tiles in the bag counts eight times as much as a
  turn in the opening, one at 8 tiles four times.
- **Little is kept for turns that end by themselves.** With an empty bag the result is usually
  proved in a few milliseconds, and a proof at one or two tiles often comes early too. Those
  turns can still have much time, but the ones before them do not save for it.
- **What a turn did not use goes to the next ones.** Every turn divides the time that is left
  afresh. The last turn with tiles in the bag may take nearly all of it.
- **A decided game is no reason to save.** A turn gets the same time whatever the score.
- **A clear lead does not end a turn.** The search goes on to its target, with better rollouts
  for the best few moves. Only a proof, a solved ending or a single legal move ends it sooner.
- **Two limits.** The target is where a search stops. The
  empty-bag solver and the solver for 1 to 4 tiles may go on to a second, later limit when
  more time could still change the move.
- **A reserve** of 200 ms is kept back for answers that arrive late, or a twentieth of the
  starting clock if that is more, up to two seconds.

The usual target per turn, from a replay of 290 games of one match, and the part of the clock
that is left at the end: in the typical game, and in the one game in ten with the most:

| Clock | 31+ | 15–30 | 8–14 | 5–7 | 1–4 | Empty | Left over | One in ten |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 s | 40 ms | 69 ms | 114 ms | 162 ms | 150 ms | 28 ms | 23% | 34% |
| 5 s | 0.3 s | 0.5 s | 0.7 s | 1 s | 0.8 s | 0.1 s | 8% | 23% |
| 60 s | 4.1 s | 6.2 s | 8.2 s | 10 s | 8 s | 1 s | 5% | 20% |
| 5 min + 3 s | 27 s | 38 s | 39 s | 39 s | 27 s | 9 s | 5% | 20% |
| 10 min | 50 s | 71 s | 66 s | 66 s | 46 s | 5 s | 2% | 15% |

The replay lets a turn that was still searching when its time ran out use any time it is given.
On the longest clocks some of those would end by themselves, and more would be left.

Some time is always left. Nobody knows in advance which turn is the last, and a proof can end
that turn at once. On clocks of a few seconds the reserve is most of it.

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
Crab assumes that a player's chance of choosing a move falls as the move loses equity. How
fast is fitted for each size of the bag to what players of recorded games really kept
(`crab-core/src/tuned.rs`): from 1.25 points in the first turns to 4.5 at 5 to 7 tiles.
`bayesian:3` leaves that as it is, and `bayesian:6` trusts the move half as much. Two extra threads do this while the search runs, so
the search starts at once. After a number of different racks Crab stops scoring new ones and
draws from those it has: 256 on a turn of half a second or less, rising with the time to
8,192 on a turn of 16 seconds.

The weighing counts for a part, and RackNet for the rest. The part is fitted too: 98% in the
first turns, down to 30% at 1 to 4 tiles, where a move says less about the leave.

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
  the others keep getting some, so a move that was underrated can climb back. In a long run
  the list grows from 64 moves to every legal one, the most promising first. That takes
  about a minute.
- **It has many ways to judge a move.** With 15 or more tiles in the bag it starts with six
  moves ahead, both players making their best static move. Then it measures what better play
  would change: the game played to its end, the opponent's reply searched, our next move
  searched and the one or two after it, the last tiles searched and solved. After that it
  searches every reply again with twice the moves on twice the deals, and so on. It compares
  the better and the plainer way to play on the same draws, so it needs few worlds to see a
  difference. All of it counts toward one value, so a longer run builds on a shorter one.
  The players draw from opposite ends of the bag here too.
- **It always does what helps most.** More worlds, another way to judge the same move, a move
  not looked at yet: each piece of work has a price, and each is expected to make the choice
  better by so much. Crab does the one that helps most for its price, again and again
  (`crab-core/src/player/next.rs`). There is no last step, so an analysis goes on getting
  better until you stop it, and it uses no more memory after an hour than after a minute.
- **At 5 to 14 tiles** it is the search a turn has at 5 to 7, without an end: every world is
  played to the end of the game, and with time the replies are searched ever more carefully
  and the endgames solved.
- **At 1 to 4 tiles** it is the solver described above, and it can end by itself.
- **At an empty bag** the best move is solved first, which proves that no other is better. Then every
  other legal move is, the likeliest first, with limits that grow each round.
- **The errors it prints cover chance, and only part of what is still open.** A longer analysis can
  change the difference between two moves by more than its error: in one position it changed by
  nearly three errors between 45 seconds and five minutes.
- **It says what is proved.** `win_exact` marks a move whose win, draw or loss is proved for
  every way the hidden tiles can lie, `spread_exact` one whose final spread is solved too. The best
  move can be proved before the others have an exact value of their own.
- **It stops at once.** `stop` ends the search and prints the latest full result.
  [In one test](release/STOP-LATENCY.md) that took 3 to 4 milliseconds.

With `--engine hybrid` and at least eight tiles in the bag, the CPU analysis opens and
answers while the network loads. Then the network takes over with one search that goes on
until its time, a limit or `stop` ends it. It drops no moves either, and reports the chance of
winning and the expected score.

More worlds only remove noise, and after some seconds little noise is left. So when an analysis
on the GPU may take 20 seconds or more, it goes on differently once the best moves' values are
steady, or after 20 seconds. From then on it asks one question again and again: which piece of
work is most likely to show that another move is better, for the time it takes? The pieces are:

- **More worlds** for the best move and those close behind it.
- **Another way to judge them.** The network also sees the board with rows and columns
  exchanged, and a second network judges it if you have one (see
  [cli.md](cli.md#network-files)). The game is played two moves further, and two more after
  that. More replies are compared, twice as many each time. Replies are tried on a number of
  deals first, twice as many each time. The game is played until the bag is empty and the
  ending is solved. Each way is compared with the one before it on the same draws, so it needs
  few worlds to see a difference.
- **A move that nobody has looked at yet**, until every legal move is in the list.

Crab notices during the analysis how much each way changes the values in this position, and
spends its time accordingly. A small part always goes to the moves that look worse and to ways
it has not tried. There is no last step: the graphics card works until you stop the analysis.

The whole CPU analysis above runs beside the network as a second judge. Each move's value is the
word of both, and each counts by its noise and by how far it may be from the truth. That distance
is in the error that Crab prints from the start. It gets smaller as more ways have been tried, but
never reaches zero.

In the output, `x-crab-level` 2 and higher mark this phase: it counts the ways in which the best
move has been judged. An analysis with a number of iterations does not enter it, because it
always gives the same result.

## Known limits

- **With five to seven tiles in the bag nothing is proved.** The chance of winning that Crab
  gives there is an estimate. Most of its worlds are played out with simple moves, and only a
  small part gets searched replies and solved endgames. A move that leaves one tile can be shown
  too high: in one case Crab said 41.5% where 27.5% was true.
- **Three or four tiles in the bag often cannot be solved in a game turn.** Crab then plays
  the best estimate and says that it is not proved.
- **The guess about the opponent's tiles is worst late in the game.** With few tiles left,
  good players choose moves for other reasons than equity.
- **The win formulas are fitted to NWL23 games.** With other lexica, treat the chance of
  winning as approximate. CrabNet itself gets an older formula with three steps as input,
  because it was trained with it.
- **CrabNet and RackNet know only NWL23.** Nobody has measured the GPU engine with another word
  list, so there Crab takes the CPU engine unless you name the other.
- **An analysis over SIU, so also in Macondo, runs on the CPU engine** unless you name the GPU
  engine. Only the CPU engine has the figures for each ply and the result tables.
- **Crab does not think during the opponent's turn.**
- **While the GPU engine loads, a long analysis stands still.** With 8 or more tiles in the bag, in
  the console or in JSON, it shows only its first quick look until the engine is there. If its time
  ends before that, the quick look is the answer. Turns are played in full by the CPU engine.
- **A change during that load waits for its end.** Set the threads and the word list before the
  first `isready`: after a change Crab may be ready only when the load it began has ended.
- **A very short endgame analysis can miss its search.** With a limit of less than a second on a
  busy computer it can show a move that it has not searched.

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
