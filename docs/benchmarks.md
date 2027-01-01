# Benchmarks

This page has seven measurements: a long match of 0.2.2 against Macondo and MAGPIE, an earlier one of
0.1.0, a small one of 0.2.2, games of 60 seconds a side between Crab 0.2.0 and 0.1.0, fast games
between 0.1.1 and 0.1.0, how well Crab guesses the opponent's tiles, and the speed test built into
`crab`.

**Which version?** Each version plays other moves than the one before it. Two versions have played a
long match against Macondo and MAGPIE: [0.2.2](#version-022-against-macondo-and-magpie) and
[0.1.0](#games-against-macondo-and-magpie). For the versions between there are only games against an
older Crab: [0.2.0 against 0.1.0](#version-020-against-010) and
[0.1.1 against 0.1.0](#version-011-against-the-older-crab).

Everything was measured on one computer: a Ryzen 9 5900X (12 cores, 24 threads)
with an RTX 3070 Ti (8 GB), on Windows 10.

## Version 0.2.2 against Macondo and MAGPIE

Version 0.2.2, as it can be downloaded, played 451 deals against each of the two engines, from 24 to
26 December 2026. It used the GPU engine, `crab-deep-hybrid`. Every deal was played twice with the
seats swapped, so that is 902 games an opponent. Both opponents got the same deals.

| Opponent | Won / drawn / lost | Score | 95% range | With the luck of the draw taken out | 95% range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Macondo v1.0.8 | 466 / 4 / 432 | 51.9% | 49.2% to 54.6% | 50.9% | 48.7% to 53.1% |
| MAGPIE `8abfaab9` | 463 / 6 / 433 | 51.7% | 49.0% to 54.3% | 50.4% | 48.4% to 52.4% |
| Both together | 929 / 10 / 865 | 51.8% | 49.8% to 53.8% | 50.6% | 49.1% to 52.2% |

**The match does not show which engine is stronger.** Every range includes an even score, by either way
of counting. Against the two together the range goes from about one point worse to about two points
better.

- **The rules were fixed before the first game:** the programs, the deals, the end by the clock and
  not by the score, the figure that decides (the luck of the draw taken out), and that "stronger"
  needs the whole range to lie above 50%.
- **How the luck is taken out.** For each draw we ask how good the drawn tiles are on that board: the
  best plain move they allow, after the best plain move of the other side. We compare that with 1,000
  other draws from the same bag, and take off 0.68 of the difference. On average this changes nothing;
  it makes the error smaller. The method was chosen on older games. The simpler method of the match
  below gives 51.8% (49.4% to 54.2%) against Macondo and 51.2% (49.1% to 53.4%) against MAGPIE.
- **Settings** as in the match of 0.1.0 [below](#settings): 60 seconds a player for the whole game, 12
  threads each, one game at a time, NWL23 with MAGPIE's leave table for Crab, and the same programs
  and strong settings for Macondo and MAGPIE. The computer had nothing else to do, apart from
  the usual background programs and a few minutes of other work.
- **How much of the clock.** Crab used 55 seconds a game, Macondo 15 and MAGPIE 28. Our match runner
  sets the opponents' time for each move, as [below](#settings). Another way of spending their 60
  seconds could make them stronger. Crab also had the graphics card, which the other two do not use.
- **Checks.** No game was lost on time and none was played again. A separate program replayed every
  game. An AI agent that had not run the match then replayed all games with code of its own and did
  the sums again.
- **The luck.** Over this match and the one of 0.1.0 together, taking the luck out costs Crab 1.3
  points (standard error 0.5). We found no fault in the method, and with made-up draws it is right on
  average, so we take it for luck.
- **Not to be read from it:** that 0.2.2 is better or worse than 0.1.0. The deals differ, and the two
  results lie well within each other's error.

## Games against Macondo and MAGPIE

These results belong to version 0.1.0. `crab-deep-hybrid`, the GPU engine, played 302
deals against each opponent.

<!-- match-results:start -->
| Opponent | Figure | Crab's score | Luck-adjusted score | Wins / ties / losses | Deals won / even / lost | Elo difference |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Macondo v1.0.8 | As played | 53.1% (49.8% to 56.4%) | 52.5% (49.7% to 55.3%) | 317 / 7 / 280 | 63 / 192 / 47 | +21 (-2 to +45) |
| Macondo v1.0.8 | With replays | 52.6% (49.3% to 55.9%) | 52.1% (49.3% to 54.9%) | 314 / 7 / 283 | 61 / 193 / 48 | +18 (-5 to +41) |
| MAGPIE `8abfaab9` | As played | 51.8% (48.4% to 55.2%) | 51.5% (48.6% to 54.3%) | 312 / 2 / 290 | 62 / 189 / 51 | +13 (-11 to +37) |
| MAGPIE `8abfaab9` | With replays | 51.8% (48.4% to 55.2%) | 51.5% (48.7% to 54.4%) | 312 / 2 / 290 | 62 / 189 / 51 | +13 (-11 to +37) |

Against Macondo v1.0.8 the interval includes an even score, so this match does not show which engine is stronger.
Against MAGPIE the interval includes an even score, so this match does not show which engine is stronger.

Of its 60 seconds, Crab used on average 41 seconds a game against Macondo, which used 17, and 41 seconds a game against MAGPIE, which used 30. Our match runner sets the opponents' time for each move. Another way of spending their 60 seconds could make them stronger.
Other programs were also using this computer during part of the match, and at times they slowed Crab. In 102 of the 604 deals Crab's own work ran clearly slower than usual (its GPU batches took over 15% longer than the match's median, or its CPU batches over three times as long). In 23 deals Crab did not finish the first step of its search on at least one turn. We replayed those deals once, after the match, and the "with replays" figures use the replay instead.
<!-- match-results:end -->

The default CPU engine, `crab-deep-v2`, has not played these programs. There is no
result for it, and no result at other time limits.

### How to read the table

- A **deal** fixes the order of the tiles. Each deal is played twice with the seats
  swapped, so both engines get the same luck. The deal is the unit for the error
  estimates, because its two games are not independent.
- **Crab's score** counts a win as 1 and a tie as one half. The range in brackets is
  the 95% interval.
- The **luck-adjusted score** removes part of the luck of drawing tiles. It measures
  each draw by the average value of the leaves it gives, and subtracts the part that
  came from chance. The adjustment is zero on average and makes the error smaller.
- **As played** uses every game as it happened. **With replays** replaces the deals in
  which Crab did not finish the first step of its search in time. Only Crab was
  checked for this, so replays can only lean in Crab's favour.
- Before the match we chose the luck-adjusted score with replays as our main figure.
  We lead with the plain score as played, because it needs the least explanation.

### Settings

| | Crab | Macondo | MAGPIE |
| --- | --- | --- | --- |
| Version | a build from the day before the release, see below | [v1.0.8](https://github.com/domino14/macondo/releases/tag/v1.0.8) | commit [`8abfaab9`](https://github.com/jvc56/MAGPIE/commit/8abfaab95bef13e1c1da343d8c336957e3734e0d), 19 December 2026 |
| Compiler | Rust 1.98, release build with `--features spatial` | Zig 0.17.1, `ReleaseFast`, `-Dcpu=native` | GCC 15.2.0, `BUILD=no_pgo_release` |
| Threads | 12 | 12 | 12 |
| GPU | yes | no | no |
| Play | the default settings with `--engine hybrid` | `go auto` with inference on | simulation, pre-endgame and endgame, with inference on |

- **Clock.** Each player had 60 seconds for the whole game. The clock ran for the
  whole turn, not only the search. No game was lost on time: the checker refuses such
  a game.
- **Time per move.** Crab divides its own clock. Macondo and MAGPIE get a time for each
  move from our match runner:
  `3 × remaining time / (4 × (tiles in the bag / 9, rounded up, + 4))`. That is about
  3.2 seconds for the first move. An engine may stop earlier when its choice is clear.
- **Macondo's play.** It simulates 100 candidate moves, five moves deep while at least
  eight tiles are in the bag and deeper after that. It solves the position with one tile in the
  bag and the endgame. Its neural options were off.
- **MAGPIE's play.** It simulates 100 candidate moves in the same way, and guesses the
  opponent's tiles after they play five or six tiles. It uses its pre-endgame solver at one to
  four tiles in the bag and its endgame solver after that.
- **Machine.** One game ran at a time, on 12 of the 24 logical processors.
- **Checks.** A separate program replayed every game from the recorded tile order. It
  checked every move, score and clock.

**The Crab that played.** The match started before version 0.1.0 was final. It used
development build `5068980c`. Version 0.1.0 adds three fixes: it uses the clock better in
games that are not 60 seconds long, it carries on when the GPU fails, and RackNet accepts
the NWL23 files of both Macondo and MAGPIE. None of them changes play in a 60-second game
with the files below.

### Word list files

All three players used NWL23. Woogles, for Macondo, and MAGPIE each publish a word graph and a leave
table for it, under the same names. The two word graphs hold the same words of up to 15
letters. The leave tables differ.

| File | SHA-256 | Used by |
| --- | --- | --- |
| `NWL23.kwg`, Macondo's word graph, which Crab now downloads | `950492fe8d4c75ad5e595c756d10c5ec671a711fe5b21a5dd05eef63b21d688f` | Crab, Macondo |
| `NWL23.kwg`, MAGPIE's word graph | `3e74af981fdd974e107283f686da0fe4b7ec84ad0d825d444330c338c33b91ba` | MAGPIE |
| `NWL23.klv2`, MAGPIE's leave table | `8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03` | Crab, MAGPIE |
| `NWL23.klv2`, Macondo's leave table, which Crab now downloads | `c9526d6e2e4bd7735e9542dc257a337064ee776048c81773625c4bbfb18cb02a` | Macondo |

Crab works with the files of either program. With Macondo's leave table it values some
leaves a little differently than in this match. We have not measured the difference in
strength.

### Play such a game yourself

Build Crab with the match and audit programs, and each opponent from its own repository:

```sh
# Crab, in its repository
cargo build --release --locked --manifest-path crab_arena/Cargo.toml \
  --features spatial --bin crab-arena --bin audit

# Macondo v1.0.8, in its zigcore folder
zig build -Doptimize=ReleaseFast -Dcpu=native -Dversion=v1.0.8 -p ..

# MAGPIE, in its repository
make CC=gcc BUILD=no_pgo_release magpie
```

One command plays one deal, both seats. `CRAB_KWG` and `CRAB_KLV` are the two NWL23
files. The `1` after the word graph is the seed, which decides the order of the tiles. Use
any whole number:

```sh
export CRAB_SPATIAL_LEAF_MODEL=/path/to/crab-net-v1.bin
export CRAB_RACKNET_MODEL=/path/to/crab-racknet-v2.bin

crab-arena run deal-macondo.json "$CRAB_KWG" 1 60000 \
  crab-deep-hybrid "$CRAB_KLV" \
  macondo-siu /path/to/macondo-zig /path/to/macondo-data strong 12/12

crab-arena run deal-magpie.json "$CRAB_KWG" 1 60000 \
  crab-deep-hybrid "$CRAB_KLV" \
  magpie /path/to/magpie /path/to/magpie-data strong 12/12

audit deal-macondo.json "$CRAB_KWG"
```

`60000` is the clock in milliseconds. The program does not overwrite a file, so give
each deal a new name. For the CPU engine, write `crab-deep-v2` instead of
`crab-deep-hybrid`.

## A smaller match of version 0.2.2

Before its release, version 0.2.2 played with the GPU engine, `crab-deep-hybrid`, and 60 seconds a side for the whole
game. Every deal was played twice with the seats swapped. The 0.1.0 side is the build of the match
above, `5068980c`.

| Opponent | Deals | Score | Standard error | Luck-adjusted score | Standard error | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Macondo v1.0.8 | 50 | 49.5% | 4.3 | 48.3% | 3.3 | 49 / 1 / 50 |
| MAGPIE `8abfaab9` | 50 | 48.0% | 4.9 | 49.6% | 4.0 | 48 / 0 / 52 |
| Crab 0.1.0 | 49 | 53.1% | 4.9 | 51.1% | 3.9 | 52 / 0 / 46 |

- **This is a small match.** The [longer one](#version-022-against-macondo-and-magpie) says more about
  Macondo and MAGPIE.
- **Do not set these scores beside those of 0.1.0 above.** Here two games ran at once on one
  computer, with 6 threads for each side and one GPU for both, so Crab's network ran at about
  three quarters of its speed. The match of 0.1.0 had 12 threads a side and the computer to itself.
- **The deals.** Against Macondo and MAGPIE they are the first 50 of the 302 deals above. On those
  50, 0.1.0 had scored 46.5% and 46.0%.
- **How much of the clock.** Crab used 55 seconds a game, Macondo 22 and MAGPIE 39.
- **Checks.** No game was lost on time. One deal against 0.1.0 is left out: its second game did not
  start, while other programs filled the computer.
- **The build.** The program that played was built shortly before the release. The changes after it
  are only in what an endgame analysis shows.

## Version 0.2.0 against 0.1.0

Version 0.2.0 played the build of 0.1.0 that played the match above, `5068980c`. Both sides ran
the GPU engine, `crab-deep-hybrid`, with the same networks. Each side had 60 seconds for the whole
game, and every deal was played twice with the seats swapped.

| Deals | Figure | Score of 0.2.0 | Standard error | Wins / ties / losses | Deals won / even / lost |
| ---: | --- | ---: | ---: | ---: | ---: |
| 145 | As played | 55.7% | 2.5 | 161 / 1 / 128 | 35 / 92 / 18 |
| 145 | Luck-adjusted | 56.0% | 2.1 | | |

- **We stopped the match early.** We had planned 300 deals and stopped after 145, when we had
  seen that 0.2.0 was ahead. Stopping at a good moment makes a lead look a little larger than it
  is, so the true lead may be a little smaller.
- **Two games ran at a time and shared one GPU**, with 6 threads for each side. Each engine got a
  little over half of the network's speed that it has with the GPU to itself. So these figures
  cannot be compared with the match against Macondo and MAGPIE, where one game ran at a time.
- **It says nothing about other programs or the CPU engine.** Version 0.2.0 has not played Macondo
  or MAGPIE, and a gain against an older Crab need not be a gain of the same size against them.
  The default CPU engine, `crab-deep-v2`, did not play in this match.
- **Conditions.** Our own computer, NWL23 with MAGPIE's leave table for both sides. No game was
  lost on time, and neither engine failed in a game. Other programs used the computer during
  parts of the match. They slowed both sides about equally.
- **How much of the clock.** On average 0.2.0 used 43 seconds a game and 0.1.0 used 42.
- **The build.** The 0.2.0 side was a build from the day before the release. It did not have the
  analysis that goes on until you stop it. The last stage of a turn, with eight or more tiles in
  the bag, was changed after the match too. That stage compares the last few moves with longer
  rollouts. In 80 test turns of 1 to 60 seconds with the changed engine none was late, but it has
  not played a match.

## Version 0.1.1 against the older Crab

Version 0.1.1 has a changed CPU engine. We played it against the build that played the match
above, `5068980c`. Both sides ran `crab-deep-v2` with one thread, and every deal was played
twice with the seats swapped.

| Clock for the whole game | Deals | Score of the new engine | Standard error |
| --- | ---: | ---: | ---: |
| 1 second | 240 | 87.6% | 1.5 |
| 5 seconds | 240 | 62.0% | 2.3 |

- **These are fast games.** On the 1-second clock the older engine had time for three to six
  sampled worlds a turn, and played the move that happened to do best in them. The new engine
  starts from each move's equity. The gain is smaller at 5 seconds, and we have no result for
  longer games.
- **It says nothing about other programs.** A gain against an older Crab need not be a gain of
  the same size against Macondo or MAGPIE.
- **The builds.** The new side was a build from a few hours before the release. Version 0.1.0
  had two small repairs that the older side lacked, both for turns with almost no time
  left.
- **Conditions.** Our own computer, twelve games at a time on twelve cores, NWL23. No game was
  lost on time.

## Network files

| Network | File | Size | SHA-256 |
| --- | --- | --- | --- |
| CrabNet v1 | `crab-net-v1.bin` | 17,834,696 bytes, 4,458,660 numbers | `dae89e43fc681dc8d3ba432cfbc9162b418a8d8b1b93c46c2f7564f9fc433f8b` |
| RackNet v2 | `crab-racknet-v2.bin` | 876,252 bytes, 219,036 numbers | `fba37bfe8056e08ac72d7585652eaf1cb10cf57a79ce2cd48862d706468480d0` |
| RackNet v1 | inside `crab` | 976 numbers | |

Both files were trained on NWL23. The release that
[`crab_arena/weights.json`](../crab_arena/weights.json) names holds them.

## Guessing the opponent's tiles

After each move, Crab estimates which tiles the opponent kept.
[architecture.md](architecture.md#guessing-the-opponents-tiles) explains the models.
This test asks how likely each model thought the tiles that the opponent really kept.
The unit is bits per move, and lower is better. One bit less means that the model gave the true
tiles twice the probability.

The moves come from games that were not used for training. All use NWL23 with MAGPIE's
leave table. Standard errors are in brackets.

**Models on their own.** 21,645 moves from 1,661 deals:

| Who moved | Moves | Even guess | Leave values only | RackNet v1 | RackNet v2 | Last-move score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Macondo | 4,492 | 9.72 | 9.57 | 9.02 | 8.91 | 8.67 |
| MAGPIE | 3,586 | 9.61 | 9.49 | 8.92 | 8.79 | 8.59 |
| Macondo's neural player | 1,322 | 9.82 | 9.68 | 8.97 | 8.87 | 8.64 |
| Crab against itself | 12,245 | 9.07 | 8.95 | 8.39 | 8.26 | 8.20 |
| **All** | **21,645** | **9.34** | **9.21** | **8.64** | **8.52** | **8.39** |

"Last-move score" asks how well the move fits each possible rack. It takes too long to
work out for every rack before a search starts. RackNet v2 beats v1 by 0.116 bits
(0.007) and trails the last-move score by 0.137 (0.011).

**The default model.** `bayesian`, the default, draws racks from RackNet v2 and weighs
them by the last-move score while the search runs. On 512 of these moves, 128 from each
source, with 1,024 sampled racks for each move:

| Who moved | Even guess | RackNet v2 | Default | Default minus RackNet v2 |
| --- | ---: | ---: | ---: | ---: |
| Macondo | 9.96 | 9.20 | 8.99 | -0.21 (0.10) |
| MAGPIE | 9.44 | 8.52 | 8.04 | -0.48 (0.08) |
| Macondo's neural player | 9.87 | 8.78 | 8.55 | -0.23 (0.09) |
| Crab against itself | 9.07 | 8.48 | 8.37 | -0.10 (0.17) |
| **All** | **9.58** | **8.74** | **8.49** | **-0.25 (0.06)** |

The gain depends on how many tiles are left in the bag:

| Tiles in the bag | Moves | Default minus RackNet v2 |
| --- | ---: | ---: |
| 31 or more | 263 | -0.43 (0.07) |
| 15 to 30 | 121 | -0.19 (0.12) |
| 8 to 14 | 63 | -0.26 (0.14) |
| 1 to 7 | 65 | +0.35 (0.26) |

With seven tiles or fewer in the bag, the default looks worse than RackNet alone, but
65 moves are too few to be sure.

**With Macondo's leave table.** RackNet was trained with MAGPIE's leave table. With
Macondo's it guesses as well. On the 21,645 moves above, RackNet v2 scores 8.525 bits with
Macondo's table and 8.524 with MAGPIE's. On the 576 exchanges among them it scores 6.617
and 6.614, where an even guess scores 8.262.

These figures do not say how many games a better guess wins. We have not played the
default against `uniform`.

**Time.** On one core, with other work running on the computer, RackNet v2 took 0.43 ms
for a typical move and 0.98 ms at the 95th percentile (2,048 moves). The default adds no
wait before the search. It scores racks on two extra threads, and the search sometimes
waits for them. In a test of the GPU engine on 48 positions, those waits took 0.04% of
the time at 31 or more tiles in the bag, 0.08% at 15 to 30, and 1.91% at 8 to 14. The
longest was 30 ms.

## Speed test

`crab bench` does a fixed amount of work on 88 built-in NWL23 positions and prints how
fast it went. It also prints a signature, a number made from all the results. The
signature does not depend on the speed of the computer or the number of threads, so it
shows whether a build computes the same thing as this version.

```sh
crab bench --kwg /path/to/NWL23.kwg --klv /path/to/NWL23.klv2 --threads 6
```

| Leave table | Signature of 0.2.4 and 0.2.5 | Signature of 0.2.2 and 0.2.3 | Signature of 0.2.0 and 0.2.1 | Signature of 0.1.1 | Signature of 0.1.0 |
| --- | --- | --- | --- | --- | --- |
| The `NWL23.klv2` that Crab downloads, also Macondo's (`c9526d6e…`) | `f9a067d8ca945511` | `b52f5bbdfd5e6bcd` | `b802f9d8d341650e` | `7bcc722d5658343d` | `829b36e2ad13bfbf` |
| MAGPIE's `NWL23.klv2` (`8ff8db0d…`) | `b5d07a7e50e63259` | `cb82d504b7f7fdaa` | `f4c297229a02a4c1` | `394ef06925defdd1` | `425cb223d41d258f` |

Any other file gives another signature. `--scale N` multiplies the work, and changes
the signature too.

The rates are from version 0.1.0:

<!-- bench-rates:start -->
| Workload | Positions | What it does | Rate |
| --- | ---: | --- | ---: |
| `movegen` | 64 | All legal moves for a position's rack and 63 random racks | 3,806,486 moves/s |
| `d6-rollouts` | 32 | Simulated continuations of four and six moves, 15 or more tiles in the bag | 37,360 rollouts/s |
| `d6-search` | 48 | The CPU engine's own search, 8 or more tiles in the bag | 35,626 worlds/s |
| `peg-native` | 16 | A two-move search of 16 candidates, 2 to 7 tiles in the bag. The engine itself searches six moves deep over up to 64 candidates there, so this row tracks shared code, not the engine's speed | 122,667 worlds/s |
| `peg-refine` | 16 | The second stage of the search at 2 to 7 tiles in the bag | 207,581 nodes/s |
| `k422-rollouts` | 32 | The GPU engine's simulated continuations, scored on the CPU | 27,405 branches/s |
| `six-ply` | 16 | The GPU engine's search at 8 to 14 tiles in the bag, scored on the CPU | 31,748 rollouts/s |
| `endgame` | 24 | Endgames with an empty bag, one thread | 489,984 nodes/s |

The whole run took 10.0 seconds on a Ryzen 9 5900X with 6 threads.
<!-- bench-rates:end -->
