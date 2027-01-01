# Changelog

## 0.2.7

### For programs that play with Crab

- **A turn now sends one short line a second, and more only if you ask.** The line has the best move so far,
  its win chance and the time. 0.2.6 sent up to 31 lines each time.
  - `go auto top 3` adds the 3 best moves.
  - `go auto x-crab-info full` adds the 5 best moves, the 5 likeliest sets of tiles the opponent kept, and
    the time each search took. `x-crab-info quiet` sends only the answer.
  - `setoption name X-Crab-Info value full` does it for every turn, and so does starting with
    `crab siu --live`, which suits a broadcast.
  - [Turn reports](docs/api/siu.md#turn-reports)
- **Fixed: `top` did nothing on a turn.** It now sets how many moves are shown.
- **Fixed: Macondo's reader found no final moves in a turn's report.** The status line it looks for was missing.
- **Changed from 0.2.6:** a move the search has dropped is marked `pruned 1`, as the SIU standard has it, and
  no longer `x-crab-racing 0`.

## 0.2.6

### For programs that play with Crab

- **Every turn now shows what Crab thinks, without being asked.** About once a second `go auto` sends its
  best moves with their win chance and its guess of the opponent's tiles, and at the end the win chance of
  the move it plays and the time each search took. They are the lines of `go sim` and `go infer`, so a
  program that can read those can read a turn. `setoption name X-Crab-Interval value 0` turns it off.
  [Turn reports](docs/api/siu.md#turn-reports)
- **Changed from 0.2.5:** the lines that began with `info x-crab-live` are gone. `crab siu --live` still
  starts Crab, but is no longer needed.

## 0.2.5

### Playing and analysing

- **One command for the best play: `crab setup best`.** It gets the word list, all network files and, for
  an NVIDIA card, its libraries, tests the card, and says how to start Crab. After that nothing needs to
  be set.
- **Crab uses up to 64 threads by itself.** It stopped at 32, so a processor with 64 cores ran at half.
  Nobody has measured how much stronger it plays with more than 32.

### See what Crab thinks while it plays

Start Crab with:

```
crab siu --live
```

With every move it now sends, once a second, the best moves with their win chance and its guess of the
opponent's tiles, which gets better while it thinks. At the end come the win chance of the move it played
and the time each search took. `--live 500` makes it twice a second. Without `--live` nothing changes. It
took less than 1% of the search's time when we measured it.

`crab siu` is what you enter as the engine in another program, such as Macondo or a stream's own tool.
That program has to show the new lines. For the people who write one: the lines of 0.2.5 are in
[its guide](https://github.com/Tomodovodoo/Crab/blob/v0.2.5/docs/api/siu.md#live-turns)

## 0.2.4

### Playing and analysing

- **In Macondo and other SIU programs, analyses use the best engine too.** With 8 or more tiles in the
  bag, a simulation now runs on the GPU engine where Crab plays with it, with NWL23. The win chances
  are that engine's. The table for each ply, the heat map and the other counts come from simulations
  that the CPU runs beside it. For the CPU engine alone, as before, run `crab setup macondo --cpu`.
- **Macondo's Equity column shows other figures for the same moves, and Iters is much smaller.** The
  number of plies you give Macondo no longer sets how far such a simulation looks. Equity is now the
  change you can expect in the score difference after as many moves by your opponent as by you. With 2
  plies it counted your next move and not the answer to it. So one move had 36.48 there and has -4.71
  now, and all the others went down like it. Compare the moves with each other, as before.
- **While the GPU engine loads, an analysis is a full one.** Until now it showed only its first quick
  look with 8 or more tiles in the bag, and that was the answer if the time ended before the engine
  was there. A simulation that starts during the load goes on with the GPU engine when that is ready.
  One with a number of iterations or a stopping condition, as Macondo's usually have, stays on the CPU
  engine and ends as soon as it used to, unless you named the GPU engine.
- **A turn that was stopped at once, or met a stall of the computer, no longer keeps the GPU engine
  out of the turns after it.** With 8 to 14 tiles in the bag, its few simulations were taken for the
  speed of your card, and many of the next turns went to the CPU engine.

- **RackNet guesses the opponent's tiles with Collins and other word lists too.** Crab switched it off
  for every list but NWL23. It learned from NWL23 games, but it uses the leave values of the list you
  play with. How much better Crab plays Collins with it has not been measured.
- **The first move of a game goes across.** Crab usually played it down (`H7 QAT`). That is allowed and
  worth the same, but some programs only take a first move across (`8G QAT`).

### For programs that read Crab's analysis

- **`depth` in `go sim`** no longer sends an analysis to the CPU engine. The GPU engine looks as far
  ahead as it needs, says `info string ignored depth`, and gives the `ply<k>` figures as far as
  `depth`. With `X-Crab-Engine crab-deep-v2` it is the length of every simulation, as before. So `eq`
  is another figure than before for a `go sim` with a `depth`.
- **`threads` in an analysis** no longer loads the GPU engine again. It is the number of the CPU's part
  there. The simulations with the network use the threads of the session (`Threads`).
- **`x-crab-fallback=gpu-loading`** can now be in the provenance of an analysis too: of one with
  `iterations`, `cap` or `stopcondition` that began while a GPU engine loaded that nobody named.
- **The GPU engine's lines have figures for each ply**, in SIU and in JSON (`plies`, empty until now),
  and `result` answers after its analyses. `ply<k>iters` counts the CPU's simulations there, not the
  worlds in `iters`.
- **A move added with `also` gets as many worlds as the leader** from the GPU engine too, and in a long
  analysis from the CPU engine, where it fell behind once the search went deeper. Macondo's desktop
  app uses it for the move that was played.

### Known limits

- With 5 to 7 tiles in the bag, a move that leaves one tile can be shown too high, in one case 41.5%
  where 27.5% was true.
- With 5 to 7 tiles in the bag the win chance is too high on average. Over 850 games of 0.2.0 to 0.2.2
  Crab said 54.6% there and won 48.8%. With more tiles, and with the bag empty, it was right within
  the error. This version does not change that.
- Nobody has measured the GPU engine with another word list than NWL23. Crab takes the CPU engine
  there unless you name the other.
- In Macondo's desktop app a simulation on the GPU engine can take longer than before. Nobody has
  measured how much.
- An analysis of less than 0.4 seconds runs on the CPU engine, also when you name the GPU engine, and
  its answer does not say so. Nobody has compared the two engines in an analysis of less than a second.
- If you name the GPU engine and start a simulation with a number of iterations or a stopping
  condition while it loads, that simulation waits for it.
- If you change the threads or the word list while it loads, Crab may be ready only when the load
  has ended. Set them before the first `isready`.
- A game turn (`go auto`) with another number of `threads` than the session's loads the GPU engine
  again. Set `Threads` for the session instead.

## 0.2.3

### Playing and analysing

- **Crab takes the best engine your computer can run.** Until now the GPU engine had to be asked for
  with `--engine hybrid`, also after `crab setup gpu`. Now it is used wherever it is ready, one line
  says which engine it is, and what the GPU engine still lacks if there is a card for it. An engine you
  name always wins: `--engine v2` is the CPU engine. For other word lists than NWL23 Crab still takes
  the CPU engine by itself.
- **If you chose the CPU engine for Macondo with `crab setup macondo --cpu`, run that again.** 0.2.2
  did not write the choice down, so Macondo now gets the best engine.
- **A single command waits for the GPU engine**, five to fifteen seconds, if it uses it. Name
  `--engine v2` in a script that starts Crab many times.
- **An analysis with 18 or more tiles in the bag compares its moves more fairly.** It looks for
  better replies in the lines after each move. How many it looked for could depend on how many tiles
  the move itself used, so the gap between a short and a long move could be out by up to two or three
  points of win chance, however long the analysis ran. Now every move gets as many. The gaps are
  truer; it does not find better moves by it. The last stage of a game turn searches replies as
  before.
- **A turn with 18 to 21 tiles in the bag uses all of its last stage.** When every move still in
  question left 14 tiles or fewer, nearly all of that stage went to the leading move alone, and its
  rivals were hardly looked at any further. The turn was never late and the move never illegal. In
  our 200 games of 24 December, played again afterwards, that was so in 7 of 198 turns with 15 to 22
  tiles in the bag. The mended version chose the same moves there.

### For programs that read Crab's analysis

- **`best` is a new name for an engine**: the best one this computer can run. It is the default in
  SIU, and so in Macondo, also where you set that up before, and in the bot. A program that wants
  the CPU engine as before sets `X-Crab-Engine` to `crab-deep-v2`. An analysis in SIU stays the CPU
  engine's, with its figures for each ply and its result tables, unless you name the GPU engine.
- **`crab json` keeps `crab-deep-v2` as its default.** The commands with `--json` (`analyze`, `sim`,
  `play`, `review`) use `best` unless you name an engine. In `crab json`, to ask for the best engine, send
  `{"cmd":"set","engine":"best"}` or start `crab json --engine best`; the `settings`
  answer says which one it is. The Python client asks for `best` unless you name an engine.
- **`isready` does not wait for a GPU engine that Crab chose.** It answers as soon as
  before: the CPU engine plays the first seconds, until the GPU engine has loaded. Every answer names
  its engine, and a notice says when it changes (`x-crab-gpu-ready`, `x-crab-gpu-not-loaded`). An
  engine that you name is waited for. **If you play a match, name the engine.**
- **`unsettled`** is a new reason why an analysis ended, with 1 to 4 tiles in the bag: every other move
  is proved lost, and the search could not settle what the best one still saves. 0.2.2 gave `stop`
  there. `go peg` now says `done`, and no longer `movetime`. New reasons can appear: treat one you do
  not know as "stopped before the end".
- **Some level numbers of an analysis mean another step than in 0.2.2** (`level` in JSON, `x-crab-level`
  in SIU, `--max-level`), with 18 to 21 and 26 to 29 tiles in the bag. A run with a highest level set
  may stop at another step.
- **`x-crab-stop`** now stands before `depth` in SIU's `info endgame` lines. Its value can be the word
  `depth`, which Macondo could take for the key.

### Known limits

- With 5 to 7 tiles in the bag, a move that leaves one tile can be shown too high, in one case 41.5%
  where 27.5% was true.
- With 5 to 7 tiles in the bag the win chance is too high on average. Over 850 games of 0.2.0 to 0.2.2
  Crab said 54.6% there and won 48.8%. With more tiles, and with the bag empty, it was right within
  the error. This version does not change that.
- Nobody has measured the GPU engine with another word list than NWL23. Crab takes the CPU engine
  there unless you name the other.
- An analysis over SIU, so also in Macondo, runs on the CPU engine (`crab-deep-v2`) unless you name
  the GPU engine. Only the CPU engine has the figures for each ply and the result tables.
- An analysis of less than 0.4 seconds runs on the CPU engine, also when you name the GPU engine, and
  its answer does not say so.
- While the GPU engine loads, an analysis in the console or in JSON with 8 or more tiles in the bag
  shows only its first quick look. If its time ends before that, the quick look is the answer.
- If you change the threads or the word list during that load, Crab may be ready only when the load
  has ended. Set them before the first `isready`.

## 0.2.2

Crab analyses endgames much faster, uses more of its clock, and no longer forgets the opponent's
last move in some analyses. How it plays against other engines is in the
[release notes](https://github.com/Tomodovodoo/Crab/releases/tag/v0.2.2).

### Playing and analysing

- **An endgame analysis is much faster.** With the bag empty it now uses the solver that Crab plays
  its own turns with, and works on the best move first. Over 40 endings it proved the best move in
  0.02 seconds in the middle case, where 0.2.1 took 1.1. Within ten seconds it proved all 40, and
  0.2.1 proved 25.
- **An analysis with 8 to 14 tiles in the bag no longer loses the opponent's last move.** 0.2.0 and 0.2.1
  could lose what that move says about the opponent's tiles and deal them at random, without saying
  so. It happened to the CPU's part of a long analysis on the GPU, and to an analysis asked for while
  the word list was still loading. Moves that Crab plays in a game were not affected.
- **Crab says when it does not know the opponent's last move.** It guesses their tiles from that move.
  For a position without it, every turn and every analysis now tells you that the tiles are dealt at
  random. Load the game, or add the move to the position with `-lm`.
- **Crab uses more of its clock.** A turn no longer ends early because one move is far ahead, and
  less time is kept for turns that need little. In games of 60 seconds about a quarter of the time
  was left over; in our six test games it is now about a tenth.
- **The last stage of a longer turn gets further.** With 8 to 17 tiles in the bag it played about
  one and a half times as many games in the same time, in a few test turns.
- **At 5 to 7 tiles in the bag a turn that is cut off no longer jumps to a new move** that it had
  hardly looked at. The move before it stays until the new one is checked as well as its rivals.
- **Decided games are played for points**, where that gives up no chance to win.
- **A lost ending with one tile in the bag gets a last look.** When every other move is proved lost,
  Crab now solves the draws from which the last one could still win. If those are lost too, it plays
  for the best score.
- **A turn that goes wrong keeps what it had found.** When the GPU fails, a search fails or the
  networks are still loading, Crab answers with the best move it had worked out, and no longer with
  the best-looking one.
- `crab bench` prints another signature than 0.2.1, because the engine plays other moves.
- **Macondo's shell shows a solved endgame as exact.** When Crab had solved every move in time, it
  showed the right line and called it "estimated at the search's depth". Older versions do that too.

### For programs that read Crab's analysis

- **`x-crab-stop`** now stands before the move in SIU's `info endgame` lines, no longer at their end.
- **`x-crab-no-last-move`** is a new notice, in JSON and in SIU, for a position without the opponent's
  last move. Send that move with every position.
- **`rack_model`** is new in each report and turn: what dealt the opponent's tiles. In SIU,
  `x-crab-rackmodel` in the provenance line now means the same, and no longer the model that is set.
- **`win_exact`** is new in each line (SIU `x-crab-winexact 1`): the win, draw or loss is proved.
- **`spread_exact`** is new in each line (SIU `x-crab-spreadexact 1`): the final spread is solved. With
  tiles in the bag that never happens. New programs should read these two. `exact` keeps its meaning,
  and with tiles in the bag it never spoke for the spread.
- **`no_better`** is new in each line: with the bag empty, the move is proved no better than the best
  one, while its own value is still an estimate.
- **`best_proved`** can come sooner with the bag empty: as soon as the best move and its margin are
  proved, and not only when every move is solved. `done` still waits for all of them.

### Known limits

- With 18 or more tiles in the bag, a rollout can search the opponent's reply and leave your own
  answer to static play. A fix is being tested; it did not change a move in 28 test turns.
- An analysis of a fraction of a second at 8 to 14 tiles, on few threads, can end before the
  opponent's last move is read. It then deals their tiles at random, and still names the usual model.
- An analysis at 8 to 14 tiles that is stopped right after it began, on a slow or busy computer, can
  take a second or two to stop.
- With 1 to 4 tiles in the bag, when every other move is proved lost, an analysis may end without
  calling the best move proved. It then gives `stop` as the reason, though nobody stopped it.

## 0.2.1

One fix, for a fault that came with 0.2.0. If you use Crab for endgames, take this version.

- **A proved endgame margin is right again.** With the bag empty, one player stuck with a last tile
  and the other holding on to two, 0.2.0 could call a margin proved that was too high. We tried 899
  made-up endings of that kind, and about one in seven came out wrong, those we looked at closely by
  14 to 29 points. In a game Crab could lose points by it; we know of no game that it lost. In 471
  endings of our match between 0.2.0 and 0.1.0 it changed nothing. 0.1.1 does not have the fault.
- `crab bench` prints the same signature as 0.2.0.

## 0.2.0

Crab plays better. With the GPU engine and 60 seconds a side, 0.2.0 scored 55.7% (standard error
2.5) against 0.1.0 over 290 games. We ended that match early, while 0.2.0 was ahead, so the true
lead may be a little smaller.

### Playing and analysing

- **The GPU engine decides on two judges together**, its network and the CPU engine's rollouts,
  at every bag of 8 tiles or more. It now also searches with the network at 15 to 30 tiles.
- **The guess about the opponent's tiles is better.** How much a move says about the tiles kept
  is now fitted to recorded games, for each size of the bag.
- **The CPU engine judges the end of the bag better.** When a rollout runs the bag out, Crab now
  looks at the tiles both sides are left with. That matters most from 8 to 14 tiles in the bag.
- **Longer turns end with better rollouts.** With eight or more tiles in the bag, once only a few
  moves are still close, the CPU engine no longer plays more of the same rollouts for them. It
  plays longer ones and searches replies in them.
- In an analysis each player draws from their own end of the bag, so the difference between two
  moves settles sooner.
- **An analysis goes on getting better until you stop it**, on the CPU and on the GPU. It used to
  run out of things to do, on the GPU after some seconds. Now it always does what is most likely to
  improve the choice: play out more games, look further ahead, compare more replies, solve more
  endings, or try a move it has not looked at yet. The progress line shows how far it has come. An
  hour takes no more memory than a minute. It ends by itself only with four tiles or fewer in the
  bag, once the result is proved.
- **An endgame analysis that runs out of time answers with the best it has worked out.** With less
  than a second it could answer with a move it had not searched, and `crab review` could skip an
  endgame turn.

### Using it

- **`crab setup macondo` makes Macondo 1.0 use Crab**, in its desktop app and its shell. Add
  `--gpu` for the GPU engine, and `--undo` to go back to Macondo's own. In the console it is
  `setup macondo`.
- Long analyses on the GPU use a second network beside CrabNet. Crab fetches it by itself during
  the first one (18 MB), without making you wait, and `crab setup gpu` brings it along.
- An analysis on the GPU with a set number of iterations (`go sim iterations 5000`) no longer hangs
  when three moves are about equally good. In 0.1.1 it can. Use `movetime` instead of `iterations`
  there.
- By default Crab uses one search thread for each core of the processor. On processors that run
  one thread a core it used only half of them.
- `crab bench` prints another signature than 0.1.1, because the engine plays other moves.

### Known limits

- With a limit of less than a second on a busy computer, an endgame analysis can still show a move
  that it has not searched.
- The build that played the match against 0.1.0 is a little older than this release. It did not have
  the analysis that goes on until you stop it, and the last stage of its turns worked differently.
  See [the benchmarks](docs/benchmarks.md#version-020-against-010).

## 0.1.1

Crab now needs no other program. Unzip it, start it and play.

### What you can do now

- **Start without installing anything else.** Crab fetches the NWL23 word list by itself. The
  first start needs the internet once for that (8.6 MB), and after it Crab works offline.
  `crab fetch CSW24` gets another one, and `crab lexica`
  shows what you have. Crab still contains no NWL or CSW list.
- **Play a game against Crab** in the console: with a time for each move or a tournament
  clock, with or without challenges, and with `hint`, `undo`, a score sheet, and `save` and
  `load`. You can also enter a game between two other people.
- **Review a game** with `crab review game.gcg`, or `review` in the console. Each turn shows the
  best moves and what the played one cost, and a summary counts each player's mistakes. A game
  on Woogles loads by its address.
- **Do everything from a terminal in one line:** `gen`, `sim`, `endgame`, `peg`, `infer`,
  `show`, `play`, `selfplay`, `check` and `anagram`, each also with `--json`. `crab help` lists
  them. `crab analyze` works as before.
- **Set up the GPU engine** with `crab setup gpu`. It fetches the NVIDIA libraries that you had
  to install by hand before. `crab doctor` says what is there, what is missing and what repairs
  it.

### Playing

- **Much stronger on short clocks.** A turn now starts from each move's equity and lets the
  sampled worlds overrule it only when there are enough of them. In fast games against the
  Crab that played the published match, the CPU engine scored 87.6% (standard error 1.5) at 1 second a game and
  62.0% (2.3) at 5 seconds, over 240 deals each. We have no result for longer games.
  [docs/benchmarks.md](docs/benchmarks.md#version-011-against-the-older-crab) has the details.
- **One turn clock for every engine and protocol.** It knows the time left, the increment, the
  bag and the score, and can take over a game at any point. Late turns get more time than
  before.
- **A solver for 1 to 4 tiles in the bag.** It compares every legal move against every rack
  that the opponent can have, and stops when the best move is proved.
- **Better equity.** It now counts how many tiles a move plays at this point of the game.
- The GPU engine gives turns at 15 to 30 tiles in the bag, and turns too short for the network,
  to the CPU engine's search.
- The guess about the opponent's tiles is also used at 7 tiles in the bag or fewer.

### Analysis

- A longer analysis builds on a shorter one. All worlds count toward one value, and the errors
  include what has not been searched yet.
- Analysis with the GPU engine is one search that goes on, drops no moves, and also gives the
  expected score. It takes a list of moves, a width and known tiles.
- From 20 seconds on, analysis with the GPU engine also uses the CPU engine's analysis, and the
  network looks at each position in more ways.
- Every analysis is answered at its time limit or its `stop`, whatever it is doing.

### For programs that use Crab

- `go auto` in SIU, `play` in JSON and `crab bot` take a game clock, and each answer says what
  the turn did with its time.
- `isready` waits for a word list that is still being fetched, so no turn's clock pays for it.
- `crab bench` prints another signature than 0.1.0, because the engine plays other moves.
- Commands, options and output that worked in 0.1.0 still work.

### Also new

- `crab import` makes a word list from a text file, and `crab leaves` works out its leave
  values.

## 0.1.0

The first public version.

### Playing and analysing

- **A CPU engine**, `crab-deep-v2`, for Windows, Linux and macOS. This is the
  default.
- **A GPU engine**, `crab-deep-hybrid`, for NVIDIA cards on Windows and Linux.
  With 8 or more tiles in the bag it judges positions with a neural network,
  CrabNet.
- **Exact endgames.** With an empty bag, Crab solves the position when the time
  allows, and says so.
- **Guesses about the opponent's tiles.** Crab uses the opponent's last move and
  a small network, RackNet. You can also tell it which tiles the opponent kept,
  drew or has.
- **Analysis without a time limit.** It keeps looking at every move until you
  say `stop`.
- **Turn clocks from very short to long.** When the clock runs out, Crab plays
  the best move it has found so far.
- If the GPU stops working during a session, Crab goes on with the CPU engine.

### Using it

- Works as the engine of Macondo 1.0, in its shell and its desktop app: move
  lists, simulations with details, guesses about the opponent's tiles,
  pre-endgames and endgames.
- An interactive console, a command that analyses one position, and a speed
  test.
- A JSON protocol for other programs, with a Python client.
- Reads CGP positions, GCG games, and the word lists that Macondo and MAGPIE
  install.
- Downloads its two network files on first use and checks them.

### Known limits

- RackNet works only with the NWL23 files of Macondo and MAGPIE. With other word
  lists, such as CSW24, Crab guesses the opponent's tiles from their last move
  only.
- CrabNet was trained on NWL23 only.
- The GPU engine does not run on macOS or on AMD cards.
- The training code is included, but you cannot yet retrain CrabNet from it
  without our own files. [docs/training.md](docs/training.md) says what works.
