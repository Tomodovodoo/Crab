# Crab

Crab is a program that plays Scrabble and analyses it. Play a game against it, ask it
for the best move in a position, or let it go through one of your games and show what each
mistake cost.

It is one program for Windows, macOS and Linux, and it needs nothing else. It fetches its
word list by itself.

## Start

**1. Download** the zip for your computer and unzip it.

| Your computer | Download |
| --- | --- |
| Windows | [windows-x86_64-v3.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-windows-x86_64-v3.zip) |
| Mac with an Apple chip (M1 or later) | [osx-arm64.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-osx-arm64.zip) |
| Linux | [linux-x86_64-v3.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-linux-x86_64-v3.zip) |

These Windows and Linux files need a PC from about 2015 or later. There are [other
files](#other-downloads) for older PCs, for Arm and for NVIDIA graphics cards.

**2. Start it.**

- **Windows:** open the unzipped folder and double-click `crab.exe`. If Windows says that it
  protected your PC, choose **More info**, then **Run anyway**. Windows says that about
  programs without a paid certificate, and Crab has none.
- **Mac:** double-click `crab`. If macOS refuses to open it, go to **System Settings >
  Privacy & Security**, choose **Open Anyway**, and double-click `crab` again.
- **Linux:** open a terminal in the folder and type `./crab`.

A window with text opens, and Crab waits at `crab>` for you to type. The first start
needs the internet once, to fetch the word list NWL23 (8.6 MB). After that Crab works offline.

**3. Type `new` and press Enter.** That starts a game. `help` shows what else there is, and
`quit` leaves.

## Play a game

`new` deals the tiles, and either you or Crab begins. To play a word, type its first square and
the word:

```text
crab> 8H WORD
```

`8H WORD` goes across from row 8, column H. `H8 WORD` goes down from the same square. `ex ABC`
exchanges those tiles, and `pass` passes. Crab answers with its own move and shows the board.
`hint` shows what Crab would do with your tiles:

```text
    You: E E O R R T U
crab> hint
Crab looks at these tiles for 3 seconds.
  1  H2 REROUTE           66  keeps nothing wins 70%
  2  H4 REROUTE           66  keeps nothing wins 70%
  3  8D REROUTE           66  keeps nothing wins 70%
commit 1 plays the first of them.
```

`undo` takes a move back, and `save my-game.gcg` keeps the game. `new clock 25m` plays with a
tournament clock. `new hand Ann Bob` follows a game between two people, with you typing the moves
of both.

## Analyse a position

Load a game and go to a turn, then let Crab study it:

```text
crab> load my-game.gcg
crab> goto 5
crab> sim 10s
```

Without a time, `sim` goes on until you type `stop`. It lists the best moves with their chance to
win (`win%`), the margin they lead to (`spread`), and the error of each. With an empty bag it finds
the best move for certain, if there is time enough.

For a position without a game, type `new hand`, enter the moves and the tiles, or paste a CGP, the
one-line format of other Scrabble programs, after `cgp`.

## Review a game

With a game loaded, type `review`. Crab goes through every turn and shows better moves and what
yours cost. This takes about two minutes. At the end you get a summary:

```text
turn 5  Ann  EEFIISU  40-68, 68 in the bag
  played 10F FEUS 26
  win 33.6%, spread -52.9; it costs 5.2% and 10.1 points: a medium mistake
  1. 2I IF                  30  EEISU     38.8%   -42.7
  2. 2I EF                  30  EIISU     36.2%   -48.0
  3. 7F FIREE                9  EISU      36.0%   -48.7
```

Crab reads GCG files, which Woogles, Macondo, Quackle and cross-tables.com write. It also loads a
Woogles game by its address: `load https://woogles.io/game/...`.

## Word lists

Crab contains no NWL and no CSW word list. Those lists have owners: NWL belongs to NASPA, and
CSW to Collins. When Crab needs one, your own computer fetches it from woogles.io, where
Woogles publishes these files, and keeps it. Crab's license does not cover them.

NWL23 is the default. Type `lexicon CSW24` for another list. Crab also knows CSW21, CSW19, NWL20
and NWL18. It knows NWL23 best, so take its win percentages with other lists as rough.
[More about word lists](docs/cli.md#word-lists)

## From a terminal

Everything also works as one line in a terminal. Open one in Crab's folder (on Windows:
click in the address bar of the folder, type `cmd` and press Enter):

```sh
crab play
crab review my-game.gcg
crab sim my-game.gcg --turn 5 --movetime 10s
crab check QI ZA
crab anagram "AEINST?"
```

In PowerShell type `.\crab` in place of `crab`, and on Mac and Linux `./crab`. `crab help`
lists all commands, and [docs/cli.md](docs/cli.md) explains each with an example.

## The GPU engine

Crab has two engines. The normal one, `crab-deep-v2`, runs on every computer. The other,
`crab-deep-hybrid`, adds a neural network and needs an NVIDIA graphics card with driver 560 or
newer.

1. Download the zip that ends in `-cuda` from [the list below](#other-downloads).
2. Run `crab setup gpu`. It shows NVIDIA's terms, asks, and fetches the NVIDIA libraries that
   the engine needs (942 MB).
3. Start Crab with `crab --engine hybrid`, or type `engine hybrid` in the console.

`crab doctor` says what is missing if it does not work. Without a usable card Crab says so and
plays with its normal engine.

## Use Crab from other programs

Programs can start Crab and talk to it, over the engine protocol SIU 0.3 or in JSON lines, and there
is a Python client. [Macondo](https://github.com/domino14/macondo), for example, can use Crab as its
engine. [docs/integrations.md](docs/integrations.md) shows how.

## Results

**These games were played by the engine of version 0.1.0.** Version 0.1.1 has another engine,
and that one has not played Macondo or MAGPIE.

<!-- match-results:start -->
The GPU engine played 604 games against each of two other strong engines, both at their strong settings. Each player had 60 seconds for the whole game. Every deal was played twice, with the seats swapped.

| Opponent | Crab's score as played | Wins / ties / losses | With replays |
| --- | ---: | ---: | ---: |
| Macondo v1.0.8 | **53.1%** (49.8% to 56.4%) | 317 / 7 / 280 | 52.6% (49.3% to 55.9%) |
| MAGPIE `8abfaab9` | **51.8%** (48.4% to 55.2%) | 312 / 2 / 290 | 51.8% (48.4% to 55.2%) |

The score counts a win as 1 and a tie as one half. The range in brackets is the 95% interval.
Against Macondo v1.0.8 the interval includes an even score, so this match does not show which engine is stronger.
Against MAGPIE the interval includes an even score, so this match does not show which engine is stronger.

Other programs were also using this computer during part of the match, and at times they slowed Crab. In 23 deals Crab did not finish the first step of its search on at least one turn. "With replays" uses a second playing of those deals.
<!-- match-results:end -->

In fast games against the Crab that played this match, the normal engine of 0.1.1 scored 87.6%
(standard error 1.5) at 1 second a side, and 62.0% (2.3) at 5 seconds, over 240 deals each. We
have no result for longer games. [docs/benchmarks.md](docs/benchmarks.md) has all results, the settings
and the commands to play such games yourself.

## Other downloads

| Computer | Download |
| --- | --- |
| Windows, any 64-bit PC | [windows-x86_64.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-windows-x86_64.zip) |
| Windows with an NVIDIA card | [windows-x86_64-cuda.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-windows-x86_64-cuda.zip) |
| Linux, any 64-bit PC | [linux-x86_64.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-linux-x86_64.zip) |
| Linux with an NVIDIA card: Ubuntu 22.04, Debian 12 or newer | [linux-x86_64-cuda.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-linux-x86_64-cuda.zip) |
| Linux on 64-bit Arm | [linux-aarch64.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-linux-aarch64.zip) |

There is no zip for a Mac with an Intel chip: build Crab from source. The [release
page](https://github.com/Tomodovodoo/Crab/releases/tag/v0.1.1) has `SHA256SUMS`, the checksum of
each zip.

### Build from source

You need Rust 1.98 or later.

```sh
git clone https://github.com/Tomodovodoo/Crab
cd Crab
cargo build --release --locked --manifest-path crab_arena/Cargo.toml --bin crab-arena
```

Rename `crab_arena/target/release/crab-arena` to `crab`. `--features spatial` adds the
GPU engine, and does not need the CUDA toolkit.

## More

- [docs/cli.md](docs/cli.md): the console, every command and every setting
- [docs/integrations.md](docs/integrations.md): Crab inside other programs, and the Python client
- [docs/api](docs/api/README.md): the protocols and file formats in full
- [docs/benchmarks.md](docs/benchmarks.md): results and speed
- [docs/architecture.md](docs/architecture.md): how Crab chooses a move, and [where it is
  weak](docs/architecture.md#known-limits)
- [docs/training.md](docs/training.md): how the networks were trained, and why you cannot yet
  retrain them from this repository alone
- [CHANGELOG.md](CHANGELOG.md): what changed in each version

## License

Crab is available under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), whichever you
prefer. Unless you say otherwise, anything you contribute to Crab is licensed the same way.
Each zip lists the licenses of the Rust libraries it contains in `THIRD-PARTY-NOTICES.txt`.
The word lists have [their own terms](#word-lists).

## Acknowledgements

The word graph and leave table formats come from Andy Kurnia's
[wolges](https://github.com/andy-k/wolges). The engine protocol follows César Del Solar's
[Macondo](https://github.com/domino14/macondo). Macondo and
[MAGPIE](https://github.com/jvc56/MAGPIE), by Josh Castellano and contributors, were Crab's
opponents throughout its development.
