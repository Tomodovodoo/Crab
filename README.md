# Crab

Crab is an engine that plays Scrabble, really well. Play a game against it, ask it
for the best move in a position, or let it go through one of your games and show what each
mistake cost.

Its architecture is split up, and it can run with and without the neural net.
It improves on the speed and accuracy of rack inference beyond Bayesian belief by introducing
RackNet, a net to best estimate rack content which improves with the model's own search.

v0.1 was created as a steered autoresearch project with implementations and orchestration by
Astra 6.3, Gemini 4 Neon, Fable 5.2, and Opus 5.6. Additionally, it was trained on a single
RTX 3070 Ti for ~3 weeks of experimentation, though most gains were exhausted after a few hours.

## Use Crab from other programs

Programs can start Crab and talk to it over the engine protocol SIU 0.3 or in JSON lines, and
there is a Python client.

### 1. Download

Download the zip for your computer and unzip it. Keep the executable named `crab` or `crab.exe`
— under that name, Crab automatically speaks SIU or JSON when started by another program. (If
Windows SmartScreen or macOS Gatekeeper blocks the unsigned binary on first run, allow it once.)

| Your computer | Download |
| --- | --- |
| Windows (PC from ~2015+) | [windows-x86_64-v3.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-windows-x86_64-v3.zip) |
| Mac (Apple silicon, M1 or later) | [osx-arm64.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-osx-arm64.zip) |
| Linux (PC from ~2015+) | [linux-x86_64-v3.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-linux-x86_64-v3.zip) |

Need older PCs, Linux Arm, or an NVIDIA GPU build? See [Other downloads](#other-downloads).

### 2. Connect to your Scrabble software

| Software | Drop-in engine? | Easiest way to use Crab |
| --- | --- | --- |
| **[Macondo 1.0](https://github.com/domino14/macondo)** (desktop app & shell) | **Yes** (SIU 0.3) | Point `zig-engine` at `crab` (below) and restart Macondo |
| **Any SIU 0.3 front end** | **Yes** (SIU 0.3) | Point it at `crab` (or `crab siu`); exposes `X-Crab-Engine` (`crab-deep-v2` / `crab-deep-hybrid`) in SIU engine options |
| **[Woogles.io](https://woogles.io)** | Live site: no (WASM/server)<br>Self-hosted `liwords`: **Yes** | Review any Woogles game by URL: `crab review https://woogles.io/game/ID`<br>Self-hosted: set `MACONDO_ZIG_ENGINE` on Macondo's bot server |
| **[Quackle](https://github.com/quackle/quackle)** | No (built-in C++ engine) | Export `.gcg` from Quackle → `crab review game.gcg` |
| **[MAGPIE](https://github.com/jvc56/MAGPIE)** | No (engine, not a host) | Shares `.kwg`/`.klv2` word lists, CGP/GCG, and MAGPIE-style console commands |
| **[cross-tables.com](https://www.cross-tables.com)** | No (web archive) | Download `.gcg` → `crab review game.gcg` |
| **Scripts & custom tools** | **Yes** (JSON / Python) | `crab json`, or [`tools/crabclient/crab_client.py`](tools/crabclient/crab_client.py) (Python 3.9+, zero deps) |

### Slot into Macondo 1.0

Point Macondo's `zig-engine` setting at the unzipped Crab binary and restart Macondo:

```text
# Windows (in Macondo's shell — keep the single quotes)
setconfig zig-engine 'C:\path\to\crab.exe'

# Linux and macOS
setconfig zig-engine /path/to/crab
```

Or set `MACONDO_ZIG_ENGINE` to the same path (without quotes). Macondo's desktop app then shows
`Crab` in its engine panel and shares its own word lists with Crab. To switch back:
`setconfig zig-engine ""`.

[docs/integrations.md](docs/integrations.md) has the full integration guide: Macondo set-up, the
GPU engine wrapper, self-hosted Woogles (`liwords`) bots, MAGPIE interoperability, and the Python
client quickstart.

## GPU engine (optional)

Crab has two engines: the default CPU engine (`crab-deep-v2`) runs everywhere, and the GPU engine
(`crab-deep-hybrid`) adds CrabNet on an NVIDIA GPU (driver 560 or newer).

1. Download the `-cuda` zip from [Other downloads](#other-downloads).
2. Run `crab setup gpu` once to accept NVIDIA's terms and fetch the CUDA runtime libraries (942 MB).
3. Start with `crab --engine hybrid` — or in Macondo, point `zig-engine` at a one-line wrapper
   running `crab siu --engine hybrid` ([instructions](docs/integrations.md#use-the-gpu-engine-in-macondo)).

Run `crab doctor` if anything is missing; without a usable GPU, Crab falls back to the CPU engine.

## Word lists

Crab contains no NWL and no CSW word list — NWL belongs to NASPA and CSW to Collins, and Crab's
license does not cover them. When Crab needs a list (and Macondo does not supply one), your
computer fetches it once from woogles.io and works offline after that.

NWL23 is the default. Pass `--lexicon CSW24` (or `lexicon CSW24` in the console) for another list;
Crab also knows CSW21, CSW19, NWL20, and NWL18. Both networks and the win formulas were fitted on
NWL23, so take win percentages on other lists as rough. [More about word lists](docs/cli.md#word-lists)

## Standalone use

Run `crab` on its own to play, analyse positions, or review GCG and Woogles games from the
interactive console or CLI. Type `crab help` or see [docs/cli.md](docs/cli.md).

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
(standard error 1.5) at 1 second a side, and 62.0% (2.3) at 5 seconds, over 240 deals each.
[docs/benchmarks.md](docs/benchmarks.md) has all results, settings, and commands.

## Other downloads

| Computer | Download |
| --- | --- |
| Windows, any 64-bit PC | [windows-x86_64.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-windows-x86_64.zip) |
| Windows with an NVIDIA card | [windows-x86_64-cuda.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-windows-x86_64-cuda.zip) |
| Linux, any 64-bit PC | [linux-x86_64.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-linux-x86_64.zip) |
| Linux with an NVIDIA card (Ubuntu 22.04, Debian 12 or newer) | [linux-x86_64-cuda.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-linux-x86_64-cuda.zip) |
| Linux on 64-bit Arm | [linux-aarch64.zip](https://github.com/Tomodovodoo/Crab/releases/download/v0.1.1/crab-v0.1.1-linux-aarch64.zip) |

Intel Macs: build from source. Checksums (`SHA256SUMS`) are on the
[release page](https://github.com/Tomodovodoo/Crab/releases/tag/v0.1.1).

### Build from source

Requires Rust 1.98 or later (`--features spatial` adds the GPU engine without needing the CUDA toolkit):

```sh
git clone https://github.com/Tomodovodoo/Crab
cd Crab
cargo build --release --locked --manifest-path crab_arena/Cargo.toml --bin crab-arena
```

Rename `crab_arena/target/release/crab-arena` to `crab`.

## Docs

- [docs/integrations.md](docs/integrations.md): Macondo, SIU 0.3, JSON lines, and the Python client
- [docs/cli.md](docs/cli.md): console, CLI commands, and settings
- [docs/api](docs/api/README.md): protocol and file-format specs
- [docs/benchmarks.md](docs/benchmarks.md): match results and speed
- [docs/architecture.md](docs/architecture.md): how Crab searches and [known limits](docs/architecture.md#known-limits)
- [docs/training.md](docs/training.md): how CrabNet and RackNet were trained
- [CHANGELOG.md](CHANGELOG.md): release history

## License & Acknowledgements

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) (each zip includes
`THIRD-PARTY-NOTICES.txt`; word lists have [their own terms](#word-lists)).

The word graph and leave table formats come from Andy Kurnia's
[wolges](https://github.com/andy-k/wolges). The engine protocol follows César Del Solar's
[Macondo](https://github.com/domino14/macondo). Macondo and
[MAGPIE](https://github.com/jvc56/MAGPIE), by Josh Castellano and contributors, were Crab's
opponents throughout development.
