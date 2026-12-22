# Changelog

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
