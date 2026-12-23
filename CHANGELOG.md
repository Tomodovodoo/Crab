# Changelog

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
