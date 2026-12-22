# Crab

Crab is a Scrabble engine written in Rust. It plays games and analyses
positions, and it comes as one executable, `crab`, for Linux, Windows and macOS.

- It has two engines. `crab-deep-v2` runs on the CPU and is the default.
  `crab-deep-hybrid` adds a neural network and needs an NVIDIA GPU.
- It works as the engine behind Macondo's shell and desktop app.
- It analyses for as long as you let it, and shows its best moves as it goes.
- It solves the endgame exactly when it has time to finish the search, and
  says which values are proved.
- You can use it from a console, from the command line, or from your own program.

Crab plays English lexica on the standard 15×15 board. It does not include any
word lists. See [Word lists](#word-lists).

## Use Crab in Macondo

1. Install [Macondo 1.0](https://github.com/domino14/macondo/releases) and start
   it once, so that it downloads its word lists.
2. Download a Crab zip from [Downloads](#downloads) and unzip it. Keep the name
   `crab` (`crab.exe` on Windows). Macondo starts its engine without arguments,
   and Crab uses its name to know that it should listen for Macondo.
3. In Macondo's shell, type this with your own path:

   ```text
   setconfig zig-engine /path/to/crab
   ```

   On Windows, put the path in single quotes: `setconfig zig-engine 'C:\crab\crab.exe'`.
   The environment variable `MACONDO_ZIG_ENGINE` does the same job.
4. Close Macondo and start it again. The desktop app's engine panel now shows
   `Crab 0.1.0`. Crab finds Macondo's word lists by itself.

To go back to Macondo's own engine, type `setconfig zig-engine ""` and restart.

This gives you the CPU engine. [Use the GPU engine in
Macondo](docs/integrations.md#use-the-gpu-engine-in-macondo) shows how to switch.

## Try it on its own

Unzip the download and open a terminal in its folder. On macOS, run
`xattr -d com.apple.quarantine crab` once. On Windows, choose **More info**, then
**Run anyway**, if SmartScreen stops it.

```sh
./crab
```

This starts the console. Type `help` to see what it can do, and `quit` to leave.

```sh
./crab analyze --movetime 10000 --multipv 5 --cgp "15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/6R3NO3/10DE3/15/15/15 AEEIJNR/ 37/111 0"
./crab analyze --gcg game.gcg --turn 12 --movetime 15000
```

The first line analyses one position for ten seconds and prints the best five
moves. The position is in CGP, the text format Macondo also uses. The second line
analyses turn 12 of a game file in GCG format, as Woogles, Macondo, Quackle and
cross-tables.com export them. On Windows, type `.\crab.exe` instead of `./crab`.

## Benchmarks

<!-- match-results:start -->
The GPU engine played 604 games against each of two other strong engines, both at their strong settings. Each player had 60 seconds for the whole game. Every deal was played twice, with the seats swapped.

| Opponent | Crab's score as played | Wins / ties / losses | With replays |
| --- | ---: | ---: | ---: |
| Macondo v1.0.8 | **53.1%** (49.8% to 56.4%) | 317 / 7 / 280 | 52.6% (49.3% to 55.9%) |
| MAGPIE `8abfaab9` | **51.8%** (48.4% to 55.2%) | 312 / 2 / 290 | 51.8% (48.4% to 55.2%) |

The score counts a win as 1 and a tie as one half. The range in brackets is the 95% interval.
Against Macondo v1.0.8 the interval includes an even score, so this match does not show which engine is stronger.
Against MAGPIE the interval includes an even score, so this match does not show which engine is stronger.

Of its 60 seconds, Crab used on average 41 seconds a game against Macondo, which used 17, and 41 seconds a game against MAGPIE, which used 30. Our match runner sets the opponents' time for each move. Another way of spending their 60 seconds could make them stronger.
Other programs were also using this computer during part of the match, and at times they slowed Crab. In 102 of the 604 deals Crab's own work ran clearly slower than usual (its GPU batches took over 15% longer than the match's median, or its CPU batches over three times as long). In 23 deals Crab did not finish the first step of its search on at least one turn. We replayed those deals once, after the match, and the "with replays" figures use the replay instead.
<!-- match-results:end -->

The default CPU engine has not played these versions, so it has no result here.
[docs/benchmarks.md](docs/benchmarks.md) has the full results, the settings and
the commands to play such games yourself.

## Word lists

NWL23 belongs to NASPA, and CSW24 belongs to Collins and WESPA, so Crab does not
include them. It reads the same two files as Macondo and
[MAGPIE](https://github.com/jvc56/MAGPIE): a word graph (`NWL23.kwg`) and a table
of leave values (`NWL23.klv2`). A leave is what stays on your rack after a move.

If Macondo 1.0 or MAGPIE is installed, Crab finds their data folder by itself.
If not, point Crab at a data folder with `--data`:

```sh
./crab --data /path/to/data
```

To set it for good, put the folder in the environment variable `CRAB_DATA`.

NWL23 is the default. Use `--lexicon CSW24` for another lexicon. Two things are
fitted to NWL23 only: the conversion from score to win percentage, and the neural
networks. With other lexica, treat win percentages as approximate.
[docs/cli.md](docs/cli.md#data-discovery-word-lists) lists every place Crab looks.

## The GPU engine

`crab-deep-hybrid` is in the `-cuda` downloads. It needs:

- an NVIDIA GPU with driver 560 or newer (CUDA 12.6);
- three CUDA 12 libraries, NVRTC, cuBLAS and cuDNN 9, which the zip does not
  include. [docs/cli.md](docs/cli.md#cuda-runtime-libraries) says where to get them.

Start it with `--engine hybrid`:

```sh
./crab analyze --engine hybrid --movetime 10000 --cgp "..."
```

The GPU engine uses its network while at least eight tiles are in the bag. After
that it plays like the CPU engine. If there is no usable GPU, or if the GPU fails
during a session, Crab says so and goes on with the CPU engine.

## Files Crab downloads

Crab has two network files. It downloads each one when it first needs it, checks
its size and SHA-256, and keeps it.

| File | Size | Used for |
| --- | --- | --- |
| `crab-net-v1.bin` | 17.8 MB | CrabNet, the network of the GPU engine. It estimates who wins from a position |
| `crab-racknet-v2.bin` | 0.9 MB | RackNet, which guesses what the opponent kept after their last move. Both engines use it |

The files come from the [release](https://github.com/Tomodovodoo/Crab/releases) that
[`crab_arena/weights.json`](crab_arena/weights.json) names. Set `CRAB_OFFLINE=1`
to stop downloads.

### RackNet and your word lists

RackNet works with the NWL23 files that Macondo and MAGPIE install.

| Word lists | How Crab guesses the opponent's tiles |
| --- | --- |
| NWL23 from Macondo or MAGPIE | RackNet and the opponent's last move. If the RackNet file cannot be downloaded, a smaller RackNet inside `crab` takes its place |
| Any other, such as CSW24 | The opponent's last move only, starting from an even guess. An exchange tells it nothing |

In the second case Crab prints one line about it and plays on. We have not measured how
much strength it costs.

## Downloads

Get the zip for your computer from the
[releases page](https://github.com/Tomodovodoo/Crab/releases). The program is
called `crab` in every zip.

| Platform | Archive |
| --- | --- |
| Windows, most PCs since 2015 (AVX2) | `crab-v<version>-windows-x86_64-v3.zip` |
| Windows, any 64-bit PC | `crab-v<version>-windows-x86_64.zip` |
| Windows with an NVIDIA GPU | `crab-v<version>-windows-x86_64-cuda.zip` |
| Linux, most PCs since 2015 (AVX2) | `crab-v<version>-linux-x86_64-v3.zip` |
| Linux, any 64-bit PC | `crab-v<version>-linux-x86_64.zip` |
| Linux with an NVIDIA GPU | `crab-v<version>-linux-x86_64-cuda.zip` |
| Linux on 64-bit Arm | `crab-v<version>-linux-aarch64.zip` |
| macOS on Apple silicon | `crab-v<version>-osx-arm64.zip` |

To check a download, put `SHA256SUMS` from the same page beside it. On Linux:

```sh
sha256sum -c SHA256SUMS --ignore-missing
```

On macOS:

```sh
shasum -a 256 -c SHA256SUMS --ignore-missing
```

On Windows, run `Get-FileHash` on the zip in PowerShell and compare the result with its
line in `SHA256SUMS`.

### Build from source

You need Rust 1.98 or later.

```sh
git clone https://github.com/Tomodovodoo/Crab
cd Crab
cargo build --release --locked --manifest-path crab_arena/Cargo.toml --bin crab-arena
```

Then rename `crab_arena/target/release/crab-arena` to `crab`. Add
`--features spatial` for the GPU engine. You do not need the CUDA toolkit to
build it.

## Limits of this version

- With two to seven tiles in the bag, Crab does not search deeply enough to be
  sure of its move, and more time helps little.
  [docs/architecture.md](docs/architecture.md#known-limits) explains this and
  other limits.
- You cannot yet retrain the networks from this repository alone.
  [docs/training.md](docs/training.md) says which parts work.
- The Rust crates have no stable API. Programs should use one of the two
  protocols in [docs/api](docs/api/README.md).

## Documentation

- [docs/cli.md](docs/cli.md): every command, option and exit code
- [docs/integrations.md](docs/integrations.md): Macondo, Woogles bots, MAGPIE,
  file formats and the Python client
- [docs/api/README.md](docs/api/README.md): the protocols SIU 0.3 and NDJSON v1
- [docs/benchmarks.md](docs/benchmarks.md): match results and speed
- [docs/architecture.md](docs/architecture.md): how Crab chooses a move
- [docs/training.md](docs/training.md): how the networks were trained
- [CHANGELOG.md](CHANGELOG.md): what changed in each version

## License

Crab is available under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE),
whichever you prefer. Unless you say otherwise, anything you contribute to Crab
is licensed the same way. Each zip lists the licenses of the Rust libraries it
contains in `THIRD-PARTY-NOTICES.txt`.

## Acknowledgements

The word graph and leave table formats come from Andy Kurnia's
[wolges](https://github.com/andy-k/wolges). The engine protocol and data folder
layout follow César Del Solar's [Macondo](https://github.com/domino14/macondo).
Macondo and [MAGPIE](https://github.com/jvc56/MAGPIE), by Josh Castellano and
contributors, were Crab's opponents throughout its development.
