# Crab

Built to be the strongest Scrabble engine. Written in Rust with an optional neural net.

[![Red letter tiles spell CRAB on the board. Download the 70-second film.](https://raw.githubusercontent.com/Tomodovodoo/Crab/main/assets/crab.gif)](https://github.com/Tomodovodoo/Crab/releases/download/v0.2.3/crab-promo.mp4)

**[▶ Crab in 70 seconds · MP4](https://github.com/Tomodovodoo/Crab/releases/download/v0.2.3/crab-promo.mp4)** · [Releases](https://github.com/Tomodovodoo/Crab/releases/latest) · [Play](docs/cli.md#the-console) · [Docs](docs/cli.md) · [Macondo & API](docs/integrations.md)

## Match results

Crab v0.2.2 (GPU) played each deal from both seats against CPU opponents. Each player had 60 seconds per game.

| Opponent | Wins / draws / losses | Crab’s score | 95% interval |
| :--- | ---: | ---: | ---: |
| Macondo v1.0.8 | 466 / 4 / 432 | 51.9% | 49.2–54.6% |
| MAGPIE `8abfaab9` | 463 / 6 / 433 | 51.7% | 49.0–54.3% |
| **1,804 games** | **929 / 10 / 865** | **51.8%** | **49.8–53.8%** |

All three intervals include 50%. [Full results and settings](docs/benchmarks.md#version-022-against-macondo-and-magpie)

## Quickstart

1. Download the ZIP for your computer below and extract it.
2. Run `crab` and type `new first`. The first game downloads the [word list](docs/cli.md#word-lists).
3. Type `hint` to see three moves, then `commit 1` to play the top choice.

<details>
<summary>Direct downloads · v0.2.6</summary>

- Windows · [x64](https://github.com/Tomodovodoo/Crab/releases/download/v0.2.6/crab-v0.2.6-windows-x86_64.zip) · [x64 v3](https://github.com/Tomodovodoo/Crab/releases/download/v0.2.6/crab-v0.2.6-windows-x86_64-v3.zip) · [CUDA](https://github.com/Tomodovodoo/Crab/releases/download/v0.2.6/crab-v0.2.6-windows-x86_64-cuda.zip)
- macOS · [Apple silicon](https://github.com/Tomodovodoo/Crab/releases/download/v0.2.6/crab-v0.2.6-osx-arm64.zip)
- Linux · [x64](https://github.com/Tomodovodoo/Crab/releases/download/v0.2.6/crab-v0.2.6-linux-x86_64.zip) · [x64 v3](https://github.com/Tomodovodoo/Crab/releases/download/v0.2.6/crab-v0.2.6-linux-x86_64-v3.zip) · [Arm64](https://github.com/Tomodovodoo/Crab/releases/download/v0.2.6/crab-v0.2.6-linux-aarch64.zip) · [CUDA](https://github.com/Tomodovodoo/Crab/releases/download/v0.2.6/crab-v0.2.6-linux-x86_64-cuda.zip)

</details>

[How Crab searches](docs/architecture.md) · [Training](docs/training.md) · [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE)
