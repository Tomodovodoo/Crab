# Changelog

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
