# Crab's SIU 0.3 interface

`crab siu`, or `crab` started with no arguments on a pipe whose first line is
an SIU command, is an engine for the SIU protocol, draft 0.3
([woogles-io/open-protocols `siu/siu.md`][siu], commit `ecc7871f`). This page
says exactly what Crab implements. Where it says nothing, Crab follows the
spec. Crab has no deviations from SIU 0.3. What the spec leaves to the
engine is listed under [Engine choices](#engine-choices). Every name Crab
adds starts with `x-crab-` (`X-Crab-` for options).

[siu]: https://github.com/woogles-io/open-protocols/blob/ecc7871f4d54f85f30f439287ea015fe34b76572/siu/siu.md

## Handshake

```
> siu
< id name Crab 0.2.7
< id author Crab authors
< id protocol siu 0.3
< capability gen sim infer endgame peg auto stream stop seed top
< results heatmap scores lanes followups tiles leave leaves leavetiles outcomes pegtiles
< option name Threads type spin default <one a core> min 1 max 256
< option name DataPath type string default <empty>
< option name EndgameHash type spin default 80 min 1 max 65536
< option name Lexicon type string default NWL23
< option name LetterDistribution type string default english
< option name FullRacks type check default true
< option name X-Crab-RackModel type string default bayesian:3
< option name X-Crab-Engine type combo default best var best var crab-deep-v2 var crab-deep-hybrid
< option name X-Crab-Opp-Kept type string default <empty>
< option name X-Crab-Opp-Drawn type string default <empty>
< option name X-Crab-Opp-Known type string default <empty>
< siuok
```

Crab loads nothing before `siuok`. It reads its word lists at the first
`isready` or `position` (or the first `setoption name Lexicon`), so a host may send `quit`
straight after the handshake to learn the options.

**A word list that is not on this computer.** Crab then fetches it, once per computer
([cli.md](cli.md#word-lists)), and says so with `info string x-crab-lexica <text>`. `isready` waits
for it, and no turn's clock includes it. When it cannot be had, `isready` writes `info string error
data-not-found ...` before `readyok`.

**Loading and `isready`.** `position` reads the word lists before it answers,
then builds the player in the background, so the reader stays free. `isready`
waits for the player the current settings need, keyed by engine, leave file
and threads, and answers `readyok` when it is loaded. The GPU engine takes five
to fifteen seconds. If your program did not name it but `best` chose it, `isready`
does not wait for it: crab-deep-v2 plays until it has loaded, with
`x-crab-fallback=gpu-loading` in the provenance. An analysis with `iterations`, `cap` or
`stopcondition` that begins during the load is crab-deep-v2's to its end, with the same mark. Any
other, also one with `movetime` alone, begins on the CPU and goes on with the network when it is
there. Name the engine, and `isready` waits for it, and so does an analysis with `iterations`, `cap`
or `stopcondition`. An `isready` sent before any
`position` first reads the session's word lists (the `Lexicon` option),
so a `position` and `go` sent together after `readyok` find them loaded. As in
UCI, a host should send `isready` after the first `position` of a game, and
after changing `X-Crab-Engine`, before it starts a clocked `go`. A `go` sent
while the player is still loading waits for it only up to its own deadline
([Output, auto](#output)), and an analysis shows the best static move until the
word list is ready to search with. Macondo 1.0's siuengine, which its shell, desktop
app, bots and Lambda share, already sends `isready` after every `position`
(siuengine/engine.go, `setPosition`).

**RackNet.** With a rack model that uses RackNet V2 (the default `bayesian`,
whose proposal it is, or `racknet`), the weights start resolving in the
background after `siuok`, which may mean a download. `isready` also waits
for them. A turn or search sent before they are ready never waits: it deals
from the fallback (the built-in V1 model on NWL23, otherwise uniform worlds
for `racknet` or the physical prior for `bayesian`), its trace ends with
`x-crab-racknet-resolving`, and a turn adds `info string
x-crab-racknet-resolving …`. A `go sim` adds that line after each progress
report from then on and as the last line before `bestmove`. The next turn
after they resolve uses V2.

**Clocks.** Every time a `go` states runs from the moment its line arrives
on standard input, not from when Crab finishes the command before it. Time
spent loading the word lists or the player counts against the turn, and the
turn's answer says how much that was ([Clock report](#clock-report)). Send
`isready` first and it is nothing.

SIU leaves clocks to the front end. A host that plays a game can still hand
Crab its clock, in `go auto`:

```
go auto x-crab-time 300000 x-crab-inc 2000
go auto x-crab-time 300000 movetime 20000
```

| Parameter | Meaning, in ms |
| --- | --- |
| `movetime <ms>` | The most this move may take. Alone, Crab uses it all unless its move is proved, or the only one, sooner |
| `x-crab-time <ms>` | What is left on the player's clock now, as UCI's `wtime`: this move's increment is not in it yet. Zero or a negative number (overtime) is a flag that is down, and Crab answers at once |
| `x-crab-inc <ms>` | What the clock gains after each of the player's moves, as UCI's `winc`. Needs `x-crab-time` |
| `x-crab-basetime <ms>` | The clock the game started on. Optional, and needs `x-crab-time`. Crab divides the time that is left; the starting clock only sizes what it holds back |

With `x-crab-time` Crab decides itself how long the move is worth, and never
plans past what is left. With `movetime` beside it, `movetime` is a cap.
Any whole number is accepted, and one above 10^12 (31 years) is read as that.
Anything else (`1.5`, `soon`, a negative `movetime` or increment, an
increment with no clock) gets `bad-go` and no search. `go auto` with
`iterations`, `stopcondition`, `only` or `also` takes the same clock: the
analysis then gets the time a turn would. The other modes take `movetime`
only.

**Capabilities.** The modes are `gen`, `sim`, `infer`, `endgame`, `peg` and
`auto`; the behaviour flags are `stream`, `stop`, `seed` and `top`. The
`results` line lists the queries answered after a sim, a read or a
pre-endgame ([Results](#results)).

## Options

| Option | Values | Meaning |
| --- | --- | --- |
| `Threads` | 1–256 | Search threads. A value outside the range gets `bad-option` |
| `DataPath` | `;`-separated folders | Where to find `<LEX>.kwg` and `<LEX>.klv2`, in the layout that [cli.md](cli.md#word-lists) describes. Setting it drops the loaded data |
| `Lexicon` | a lexicon code | The lexicon for positions without `-lex`. Crab loads it at once, fetches it if need be, and answers `data-not-found` if it cannot be had |
| `LetterDistribution` | `english` | Anything else gets `bad-option` |
| `EndgameHash` | 1–65536 declared | Any value is accepted, unchecked. Crab sizes its own tables, so a value gets `info string ignored option endgamehash` |
| `FullRacks` | `true`, `false` (also `1`/`0`, `on`/`off`, `yes`/`no`) | Macondo's option: the opponent holds a full rack of unknown tiles, which is always Crab's model. A false value gets `info string ignored option fullracks`; any other spelling gets `bad-option` |
| `X-Crab-RackModel` | `uniform`, `bayesian`, `bayesian:<T>`, `racknet` | How sampled worlds deal the opponent's rack ([cli.md](cli.md#rack-models)). `<T>` is a plain decimal (`3`, `0.5`, `.5`); any other spelling, such as `1e2`, `+3` or `3.`, gets `bad-option` and leaves the setting unchanged. `racknet` is the learned rack model. Crab downloads its V2 file on first use and has a small V1 model built in. Both need NWL23 as Crab downloads it, or the NWL23 files of Macondo or MAGPIE |
| `X-Crab-Engine` | `best` (the default), `crab-deep-v2`, `crab-deep-hybrid` (also `v2`/`cpu`, `hybrid`/`gpu`) | The player for `go auto`, and for analysis at bag 8 and above where the hybrid is named. `best` is the hybrid where it can run at once, without a download, and the word list is NWL23, and else crab-deep-v2; the provenance names it, and one line on stderr. Before 0.2.3 the default was `crab-deep-v2`: set that if your program needs it. Declared as a `combo` option for hosts with an engine-option UI. The hybrid needs a CUDA build and its verified weights |
| `X-Crab-Info` | `quiet`, `progress` (default), `full` | What a game turn [reports](#turn-reports) while it searches. Added in 0.2.7 |
| `X-Crab-Interval` | `0`, or 50–60000, default `1000` | Ms between the reports of a game turn and of an analysis that names no `x-crab-interval`. `0` is taken as `quiet` |
| `X-Crab-Opp-Kept`, `X-Crab-Opp-Drawn`, `X-Crab-Opp-Known` | up to seven tiles, `A`–`Z` in any case and `?`, `.` or `_` for a blank | Pin tiles of the opponent's rack: kept through their last move, drawn after it, or held either way ([cli.md](cli.md#opponent-tiles)). They need a position (`no-position` otherwise) and apply to it; a new `position` clears all three. An empty value or `<empty>` unpins. Pins that do not fit get `bad-position opponent-pins: …` and change nothing. While the bag holds tiles, `go sim` and `go auto` on a position with known opponent tiles write `info string x-crab-opp-rack <display>` after `info string x-crab-known-opponent-tiles conditioned: …`. `go gen` writes neither line, `go infer` refuses the position with `cannot-infer opponent-tiles-known`, and `go endgame` (an empty bag) shows nothing |

These options are accepted with `info string ignored option <name>`, so that
hosts written for other engines never fail the handshake: `Leaves`,
`WinPctTable`, `ChallengeRule`, `Variant` (except `classic`, which is
silent), `Model`, `KWGPathPrefix`, and Macondo's `WordMaps`, `RackTables`,
`WordMapBudgetMB`, `WordMapMaxMB`, `PreEndgameTable`, `ModelVersion`,
`TritonURL`, `TritonCompression`, `OnnxRuntimeLib`, `OnnxThreads`,
`ZobristFile` and `Colour`. Any value is taken; an empty one silently. Any
other option name gets `info string error bad-option <name>`. Option names
are case-insensitive. `<empty>` as a value means empty.

## Positions

`position cgp <cgp> [moves <move> ... [rack.<tiles>]]` and `siunewgame`
follow the spec. The CGP rules are in [formats.md](formats.md#cgp).
`moves` plays each move on the position in turn, and `rack.<tiles>`, last,
sets the on-turn rack. A Macondo extension, `position cgp <cgp> earlier
<cgp>` (the position two turns back, which Macondo's inference reads), is
accepted, and the `earlier` part is ignored.

**Give the opponent's last move with every position.** Crab guesses from it
which tiles they kept. Any of these does:

- the position before their move, and the move:
  `position cgp <cgp> moves 8G.S(CAT)TER rack.AEINRST`;
- the position after it with `-lm`:
  `position cgp <cgp> -lex NWL23 -lm 8G.S(CAT)TER 10`. An exchange of three
  tiles is `-lm ex.3 0`, a pass `-lm pass 0`.

Without it the opponent's tiles are dealt at random, which makes Crab weaker.
Every turn and every analysis then says so once, with `info string
x-crab-no-last-move …`, and its provenance has `x-crab-rackmodel=uniform`.
It is not said where nothing is lost: on an empty board, with an empty bag,
under the rack model `uniform`, or when tiles of the opponent are known.

**Partial racks.** A CGP rack is the whole rack when it holds seven tiles, or
every tile left once the bag is empty. A shorter rack with tiles in the bag
holds only the tiles known to be on it, the rest hidden: Macondo's desktop
app sends one to list the moves of the known tiles. A rack set with
`rack.<tiles>` after `moves` is also partial when the moves prove the mover
holds more tiles than it names, even with the bag empty: after a play draws
the bag's last tiles, `rack.O` names only one of the tiles held. Crab's CGP
export of a partial rack (`x-crab-cgp`, NDJSON's `cgp`) carries
`-x-crab-rack-size <n>`, the mover's true rack size, and reloads as partial
([formats.md](formats.md#cgp)). A bare bag-0 CGP is a whole rack. A
position no game could reach (a rack over its history's size, a size under
seven with tiles in the bag) is refused at `position`
([formats.md](formats.md#rack-sizes)).

| Mode | On a partial rack |
| --- | --- |
| `go gen` | Lists the legal moves of the known tiles alone. An exchange is listed only when the true bag (the hidden tiles counted on the rack, not in the bag) holds at least seven |
| `go sim`, `go endgame`, `go auto` | `info string error bad-position no-rack`, and no `bestmove`. `rack.<tiles>` after `moves` gives the whole rack |

## go

| Parameter | Modes | Crab |
| --- | --- | --- |
| `movetime <ms>` | all | Honoured. `go gen` answers at once whatever it says. Without it `go peg` runs until it is done or stopped |
| `x-crab-time <ms>`, `x-crab-inc <ms>`, `x-crab-basetime <ms>` | auto | The player's game clock ([Clocks](#handshake)). In any other mode, `bad-go` |
| `iterations <n>` | sim, auto | The leader's rollouts, all at level 0. With an empty bag (`go endgame`, or `go auto` at bag 0) it gets `bad-go`: an exact endgame search has no worlds |
| `candidates <n>` | sim | 1–64. A larger value is clamped to 64 with `info string ignored candidates` |
| `top <n>` | gen, sim, endgame, peg | Honoured (default 1 for gen and endgame, all for sim and peg) |
| `stopcondition <pct>` | sim | 50 ≤ pct < 100. At an empty bag it gets `bad-go`, as `iterations` does. Stops once every other move trails the leader by the one-sided normal quantile of pct in paired sampling errors on common worlds |
| `seed <n>` | sim, peg, auto | The same seed, build and `threads` give the same worlds. The result repeats only at fixed work (`iterations`, no `movetime`): under `movetime` how much work is done, and so the result, depends on the machine and its load |
| `threads <n>` | all | This search's threads, clamped to 1–256 (`ignored threads` when clamped). In an analysis by `crab-deep-hybrid` it is the number of the CPU's part, and the ply figures take one more; the simulations with the network use the session's (`Threads`), so that the engine is not loaded again. A game turn with another number than the session's does load its player again |
| `only <m> ...`, `also <m> ...` | gen, sim, endgame, peg, auto | Honoured. They make `go auto` an analysis ([Who analyses](#who-analyses)). In `go sim` with tiles in the bag, a move named with `also` gets as many rollouts as the move with the most, however far behind it is; `crab-deep-hybrid` did not do that before 0.2.4. In `go peg` every move given is reported, valued or `cut 1` with its reason ([Peg](#peg)) |
| `depth <n>` | sim | Rollout plies after the candidate (ply 1 is the opponent's reply), n ≥ 1. The hybrid looks as far ahead as it needs, so `eq` does not depend on it: there it says how far the `ply<k>` keys go, and Crab answers `info string ignored depth`, with a line `info string x-crab-depth ...` that says so to people |
| `depth <n>` | peg | Crab's passes: the first valuation, then each deeper solve of the endgames, n ≥ 1 ([Peg](#peg)). Not the plies of Macondo's endgames |
| `outcomes` | peg | Lists each move's orderings before `bestmove` ([Peg](#peg)) |
| `depth <n>` | endgame | `info string ignored depth`. Crab's endgame search has no depth limit: it deepens until the value is exact or `movetime` or `stop` ends it, and a value cut short is not exact |
| `useinference` | sim | Deals the opponent's rack from Crab's last-move inference (`bayesian:3`) unless a Bayesian model is already set |
| `firstwin` | endgame | `info string ignored firstwin` |
| `x-crab-info <level>` | auto | `quiet`, `progress` or `full`: what this turn [reports](#turn-reports), whatever the option `X-Crab-Info` says. An analysis ignores it, and says so |
| `x-crab-interval <ms>` | auto, sim, endgame | Time between progress reports (default 1000, SIU's "about once a second", or the option `X-Crab-Interval`), clamped to 50–60000. `0` keeps a game turn quiet and gives an analysis the default |

With no mode, `auto` is assumed. `go auto` with only `movetime` or a game
clock, or with no limit at all, plays the engine's own turn as in a game
(10000 ms by default). It says `info string mode sim` or `info string mode
endgame`, reports as it searches ([Turn reports](#turn-reports)), then writes
`info x-crab-turn score <points> …` ([Clock
report](#clock-report)) and `bestmove`. `go auto` with
`iterations`, `stopcondition`, `only` or `also`, with or without `movetime`,
is an analysis instead: it runs what `go sim` (bag ≥ 1) or `go endgame`
(bag 0) would, honours every limit given, and writes `info sim` or
`info endgame` lines. SIU has no `infinite` parameter (`go sim infinite` gets
`bad-go infinite`): `go sim` with no limit runs until `stop`.

### Who analyses

The table says which player a request selects. The provenance line
([Output](#output)) says which one produced the result, and the two can
differ, as the last rows say.

| Request | Player |
| --- | --- |
| `go gen` | No player: the static move list |
| A game turn (`go auto` with only `movetime` or a game clock, or no limit) | The `X-Crab-Engine` player. With the CGP naming opponent tiles and tiles in the bag, the classical analyser plays the turn, dealing those tiles in every world |
| `go endgame`, and any analysis at bag 0 | The classical endgame search |
| An analysis at bags 1–7 | The classical analyser |
| An analysis at bag 8 or more, `X-Crab-Engine crab-deep-v2` | The classical analyser |
| An analysis at bag 8 or more, `X-Crab-Engine crab-deep-hybrid`, or `best` where that is the hybrid | The hybrid (`x-crab-search=crab-deep-hybrid`), opened by the classical analyser. It takes every limit, `only`, `also`, `candidates` and known opponent tiles, and has the `ply<k>` keys and the tables for `result` too. Up to 0.2.3 `best` analysed with the classical analyser over SIU |
| The same with a `movetime` under 400 | The classical analyser, with `info string ignored X-Crab-Engine` if the hybrid was named |
| The hybrid selected, its player still building | The classical analyser with all its levels, until the build is done. If the time or `stop` comes first, its table is the answer |
| The hybrid selected, its build resolving to `crab-deep-v2` (no usable GPU) | The classical analyser goes on to the end |

`go sim` at an empty bag and `go endgame` with tiles in the bag get
`bad-position`.

**Macondo's own parameters.** Macondo 1.0's shell, desktop app and bots send
their engine's private parameters to whatever engine they start. Crab reads
each with its arity and answers `info string ignored <param>`, so that those
hosts work unchanged:

| Takes a value | `bestcap cycle inferbudget infertime infertau infertaucap inferiterations carry carrybag leaves leafbag leafplies leafmargin leafenum leafenumplies leafenumclose leafnodes summaries log stable commonwords twos trace softmax wordcost longcost findslope cutoff` |
| --- | --- |
| **Flag** | `lastread winout noforcedpass noprecisepure nosureout alldepths id noheur nolists magpieorder goorder nofirstreply nosibling nolazyorder nocap abdada pvsplit gooutreply nopruned noaspiration nooutreply nokeepone noshortcuts checklists` |
| **Honoured** | `cap <n>`: Macondo's per-play rollout cap, read as `iterations <n>` when `iterations` is not given. At an empty bag, where nothing rolls out, it gets `info string ignored cap` |

`commonwords`, `twos`, `softmax`, `wordcost`, `longcost` and `findslope`
select Macondo's weakened bots. Crab cannot play those bots, and the
`ignored` line says so: a host that needs them must use macondo-zig.

Any other parameter refuses the `go` with `info string error bad-go
<param>`.

## Output

Every search writes one provenance line:

```
info string provenance engine=Crab/<version> leaves=<klv2 file> winpct=crab-nwl23-logistic lexicon=<LEX> x-crab-rackmodel=<model> x-crab-player=<player> [model=<sha256 prefix>] [x-crab-fallback=weights-unavailable|no-cuda|gpu-failed|gpu-loading]
```

An analysis (`go gen`, `go sim`, `go endgame`, and `go auto` with
`iterations`, `stopcondition`, `only` or `also`) writes it before its first
result, except a hybrid analysis whose player is still building: its
opening can stream first ([Who analyses](#who-analyses)). A game
turn (`go auto` with `movetime`, a game clock or no limit) writes it at the turn's end, just
before `bestmove`, because the player may still be loading when the turn
starts; the turn's `info string mode` and any notes still come first.

`x-crab-rackmodel` is what dealt the opponent's tiles: the rack model that is
set, or `uniform` where it had no last move to read
([Positions](#positions)). After an exchange or a pass RackNet still reads how
many tiles were kept and on which board. After a bingo, or an exchange of all
seven tiles, nothing was kept, so every unseen tile is equally likely and
`uniform` is right.

`x-crab-player` is the player that produced the result:

| Search | Provenance |
| --- | --- |
| A game turn the player answered | `x-crab-player=crab-deep-v2`, or `x-crab-player=crab-deep-hybrid model=<sha8>`: the `X-Crab-Engine` setting |
| A game turn whose CGP names known opponent tiles | `x-crab-player=anytime-analysis` (the game players assume a hidden rack) |
| Any answer that is only the best static move | `x-crab-player=static-fallback`; the trace says why ([auto](#output)) |
| A game turn with `X-Crab-Engine crab-deep-hybrid` but without its weights, or without a CUDA device | `x-crab-player=crab-deep-v2 x-crab-fallback=weights-unavailable` or `x-crab-fallback=no-cuda`: crab-deep-v2 played on the CPU, and the session goes on |
| An analysis with `X-Crab-Engine crab-deep-hybrid` but without its weights or a CUDA device | `x-crab-player=anytime-analysis`, with no `x-crab-search` and no fallback tag: crab-deep-v2's analyser is the classical one. An analysis that started while the player was still building names it when it ends, and only that answer carries the tag: `x-crab-player=anytime-analysis x-crab-fallback=no-cuda` (or `weights-unavailable`) |
| A game turn with `X-Crab-Engine best` that began while the GPU engine was loading | `x-crab-player=crab-deep-v2 x-crab-fallback=gpu-loading`: crab-deep-v2 played the whole turn, and the GPU engine plays from the first turn after it has loaded |
| An analysis with `iterations`, `cap` or `stopcondition`, and `X-Crab-Engine best`, that began while the GPU engine was loading | `x-crab-player=anytime-analysis x-crab-fallback=gpu-loading`: the whole analysis is the classical one, with `depth` as it was asked for |
| A game turn with `X-Crab-Engine crab-deep-hybrid` in or after which the GPU failed | `x-crab-player=crab-deep-v2 x-crab-fallback=gpu-failed`: crab-deep-v2 took the time that was left, and plays until Crab is restarted |
| A hybrid analysis during which the GPU failed | A second provenance line in the final answer, `x-crab-player=anytime-analysis x-crab-fallback=gpu-failed`: the classical analyser took the time that was left. If it had not yet valued its leader on 512 worlds, the hybrid's last table is the answer, under the hybrid's name. Later analyses carry no tag |
| A hybrid analysis that ended before the hybrid's first wave | A second provenance line, `x-crab-player=anytime-analysis`: the table is the classical opening's |
| An analysis by the hybrid (`X-Crab-Engine crab-deep-hybrid`, bag 8 and above) | `x-crab-player=anytime-analysis model=<sha8> x-crab-search=crab-deep-hybrid` |
| Every other analysis | `x-crab-player=anytime-analysis` |

Every analysis is the anytime analysis on the wire. `x-crab-search` names
the search behind it when that is not the classical analyser, and `model=`
names the hybrid's checkpoint. The provenance names the player that
actually searched: a hybrid analysis whose build resolved to `crab-deep-v2`
has no `model=` or `x-crab-search`. While the hybrid's player is still
building, the classical analyser searches and is named first. If the hybrid
gives the answer, a second provenance line before the final lines says so: the
last one counts.

**gen.** `info gen move <m> score <n> eq <x> leave <tiles>`, best first,
then any `also` moves outside the top. `eq` is static equity: score plus
leave value, plus fitted points for the number of tiles a placement plays
at this bag.

**sim.** These lines are written as soon as the first worlds are in, then
every `x-crab-interval`, then once more after the status line:

```
info progress time <ms> nodes <n> nps <n> iters <n> wp <x> eq <x> best <m> x-crab-moves <n> x-crab-plies <n> x-crab-replies <n> x-crab-deals <n> x-crab-level <k> [x-crab-nodecap <n>]
info sim move <m> score <n> leave <tiles> wp <x> wpse <x> eq <x> eqse <x> x-crab-spread <x> iters <n> x-crab-gapse <x> x-crab-level <k> [x-crab-unvalued 1] [endgames <n> x-crab-endgamesproved <n>] [x-crab-winexact 1] [x-crab-spreadexact 1] [ply<k>score <x> ply<k>sd <x> ply<k>bingo <x> ply<k>iters <n> ...]
info sim status <iterations|movetime|threshold|stop|exact|depth|unsettled|error> iters <n> rollouts <n> time <ms> threads <n> x-crab-level <k>
```

| Key | Meaning |
| --- | --- |
| `wp`, `wpse` | Win % for the mover (a draw counts half): the leader's, less the move's paired gap to it. `wpse` is its standard error, counting sampling noise, what deeper levels may still change and the finite read of the opponent's rack |
| `eq`, `eqse` | Expected spread gain: the mover's expected final spread minus the spread now, scored at the rollout horizon with leave values where a rollout stops before the end. This is the quantity Macondo reports as sim equity. The horizon is `depth` plies after the move. Without a `depth`, and wherever `crab-deep-hybrid` searches, the opponent has as many moves before it as the mover, unless the game ends first. An even `depth` gives the mover one more, and so higher figures for every move: 36.48 at `depth 2` for one that has -4.71 from the hybrid. Compare `eq` within one answer |
| `iters` | Worlds this move was valued on, all levels together; at bags 1 to 4 the opponent's racks priced. `rollouts` on the status line, and `nodes` on the progress line, are the sum over every move |
| `x-crab-unvalued 1` | No world has valued this move yet: its `wp` and `eq` are the static fallback (50 and its static equity), placeholders and not estimates |
| `x-crab-spread` | The mover's expected final spread: the spread now plus `eq` |
| `x-crab-gapse` | Standard error of the paired difference in win % to the leader (0 for the leader), counting what `wpse` counts. The first line keeps its place until another leads it by one paired sampling error (at bags 5 to 14 by 0.5, if that is less), so a line below it can show a slightly higher `wp` |
| `x-crab-level` | The deepest analysis level the leader has worlds at ([how it deepens](../architecture.md#analysis-without-a-time-limit)); at bags 1 to 4 the passes the solver finished |
| `x-crab-moves`, `x-crab-plies`, `x-crab-replies`, `x-crab-deals` | How far the analysis has gone, all of which grows for as long as it runs: the moves with worlds of their own, the longest line the leader was judged on (0: to the end of the game), and where a reply was searched the most replies tried and the most deals for one of them (0 while replies are static) |
| `ply<k>score`, `ply<k>sd`, `ply<k>bingo`, `ply<k>iters` | For each ply k after the move (1 is the opponent's reply) that any of its rollouts reached, up to ply 8: the mean score of the move made there, its sample standard deviation, the share of bingos in %, and how many of the move's `iters` rollouts reached it. They cover the level-0 worlds among `iters`. At level 0 of bags 8 and up a rollout's plies are its replies (five at the default six plies, `depth` of them with `depth`). Where a rollout empties the bag, its plies end at the move that empties it: the endgame after it counts no ply, so no `ply<k>searched` is written. A move whose rollouts end the game sooner reaches fewer plies. The hybrid's come from the CPU's lines beside it (below). The searches of bags 1 to 7 write none, unless a depth, a level, `iterations` or a `stopcondition` asks for rollouts |
| `endgames`, `x-crab-endgamesproved` | Rollouts whose endgame was searched under a node cap (levels 1 and up); of those, how many had their win, draw or loss proved. The others were played out with static moves. At bags 1 to 4 the opponent's racks priced, and how many of them the proved part of the result amounts to. Neither count makes a value or the ranking exact |
| `x-crab-winexact 1` | `wp` is proved for every way the hidden tiles can lie. Added in 0.2.2 |
| `x-crab-spreadexact 1` | `eq` and `x-crab-spread` are solved. It never appears with tiles in the bag. Added in 0.2.2 |

When the provenance says `x-crab-search=crab-deep-hybrid`, `x-crab-level 0` is
the classical opening and `x-crab-level 1` the net's own search. (While the
player loads, the classical analysis counts its own levels.) An analysis
that may take 20 seconds or more goes on without an end once its leading
moves are steady, or after 20 seconds: the classical analysis then runs beside
the net, every value is both judges' word, and the net judges moves in more and
more ways ([how](../architecture.md#analysis-without-a-time-limit)).
`x-crab-level` is 2 or more there: the number of ways the leader has been judged
in, which keeps rising. The list can grow to every legal move. At level 1
`iters` is the worlds the net valued the move on, and `iterations` limits
those. From level 2 on it is the worlds of all ways and of the classical
analysis together. `rollouts` and `nodes` sum over every move and all levels.
`endgames` and `x-crab-endgamesproved` count the classical analysis's. `wpse`
and `x-crab-gapse` include how far the judges may be from the truth, so they
shrink as more ways are tried and never reach zero. Each line's
`wp` is the leader's less the paired gap, so the order and the values agree. A
rival takes the first place once it leads by 0.2 or by one standard error,
whichever is less. `eq` is the spread at the rollout's horizon with leave
values, as in the classical analysis: the net itself values win % only.

The hybrid's first player build takes five to fifteen seconds after the first
`position`. Analysis, `stop` and `isready` are answered throughout.

The net's own lines keep no account of the moves played in them. The `ply<k>`
keys and the tables for `result` come from the CPU's lines: static play from the
same deals, on one thread beside the net until the leading move has 4,000 of
them, and in a long analysis those of the classical analysis. So `ply<k>iters`
counts these lines and not worlds of `iters`. A move that joined the list later
has no such keys until the CPU has lines of it. `depth <n>` says how far the
keys go, from 1 to 8 plies, and nothing else.

**endgame.** `info progress time <ms> nodes <n> nps <n> depth <d> spread <n>
best <m>`, then after each level

```
info endgame [rank <k>] [x-crab-stop <reason>] depth <d> move <m> spread <n> exact <0|1> nodes <n> time <ms> x-crab-field <all|partial> x-crab-ranking <proved|partial> [x-crab-winexact 1] [x-crab-spreadexact 1] line <m> ...
```

With `top` above 1 or with `also`, ranked lines follow the best one.

| Key | Meaning |
| --- | --- |
| `spread` | The change in the mover's spread to the end of the game |
| `depth` | The plies of this move's deepest finished search. 0 means none finished yet, and `spread` is then the static fallback |
| `exact 1` | This move's own value is proved |
| `x-crab-field all` | Every legal move is in the list and has been searched |
| `x-crab-winexact 1`, `x-crab-spreadexact 1` | The win, draw or loss of the move is proved; its spread is solved. The first can come before the second, and `exact 1` stands for both. Added in 0.2.2 |
| `x-crab-ranking proved` | The first line is proved the best of all legal moves. Another line with `exact 0` is then no better, and its `spread` an estimate. `partial` means the first is only the best so far: a proved win if there is one, else the highest `spread` |
| `x-crab-stop` | On the last lines, why the search ended: `exact`, `movetime`, `stop`, `depth` or `error`. New reasons can appear, here and in `info sim status`: take one you do not know as "stopped before the end" |

**auto.** A game turn writes `info string mode <sim|endgame>` and its notes
when it starts, then [reports](#turn-reports) as it searches. The provenance
line comes before the first report. A second one comes at the end only if another
player gave the answer than the one that searched at first (or its tiles were dealt
otherwise), so the last one counts. Then it writes `info string trace
<text>` (for people), `info x-crab-turn score <n>` with its [clock
report](#clock-report), then `bestmove`. A turn ends in one of these ways:

| Outcome | Provenance | Trace |
| --- | --- | --- |
| Moved: the player chose the move | The player's name | The player's own trace |
| Loading: the player was still loading when less than a quarter of the grant was left | `anytime-analysis` | `the search's leader so far: …; the player was still loading when less than a quarter of the turn was left`. The CPU's analysis searches while a player loads |
| Loading: the player came in time, but looked at too little to overrule what the analysis had found | `anytime-analysis` | `the search's leader so far: …; the player, loaded late, looked at too little to overrule it (<player trace>)` |
| Loading: the player came too late, before the analysis had valued a move | `static-fallback` | `the best static move: the player was still loading at the deadline` |
| Stopped: `stop` came after the search had published a leader | The player's name | `stopped: the search's leader so far: …` ([Partial answers](#partial-answers)) |
| Stopped: `stop` came before that | `static-fallback` | `the best static move: stopped before the player finished` |
| Partial: the player ran past its deadline after its search had published a leader | The player's name | `x-crab-partial the search's leader at the deadline: …` ([Partial answers](#partial-answers)) |
| Overran: the player ran past its deadline before its search published a leader | `static-fallback` | `the best static move: the player ran past its deadline; late turns this session: partial=<n> overran=<n>` |
| Overran: the player answered without valuing a single world | `static-fallback` | `the best static move: the player ran past its deadline: no world finished in time (<player trace>)`. The move is the player's unsearched first choice |
| Overran: the same, after an earlier part of the turn had published a leader (the GPU failed) | The player's name | `the search's leader so far: …; the player ran past its deadline: …` |
| Overran: the time was spent before the search could start | `static-fallback` | `the best static move: the player ran past its deadline: the grant was spent before it could search` |
| Busy: an earlier, stopped search was still finishing at the deadline | `static-fallback` | `the best static move: x-crab-busy a stopped search was still finishing at the deadline: …`, after `info string x-crab-busy …`. A turn whose clock outlasts the stopped search waits for it and searches |
| Failed: the search failed after it had published a leader | The player's name | `the turn failed: the search's leader so far: …`, after `info string error x-crab-turn-failed <reason>` |
| Failed: the search failed before that | `static-fallback` | `the turn failed: the best static move`, after the same line |

A GPU failure is not a failed turn: crab-deep-v2 finishes the search on the
time that is left. The first answer after it, a turn or an analysis, adds
`info string x-crab-gpu-failed …`, and that turn's trace ends with
`x-crab-gpu-failed`.

Where `best` chose the GPU engine and crab-deep-v2 played until it had loaded, the
first answer that the GPU engine works out adds `info string x-crab-gpu-ready …`. If it
could not be loaded, the next answer adds `info string x-crab-gpu-not-loaded …`, and
crab-deep-v2 goes on with `x-crab-fallback=weights-unavailable`. A turn's trace ends with
the same word.

Under a rack model that reads the last move, a last move no drawn rack
could have played leaves no posterior. This happens with a phony that
stood, or a move off the lexicon. The turn then deals from the proposal at
equal weight and never freezes its posterior. Its trace carries the token
`x-crab-belief-impossible-last-move` (anywhere in the trace, not
necessarily last), and the turn adds `info string
x-crab-belief-impossible-last-move …`.

With opponent tiles known and tiles in the bag, the classical analyser plays
the turn, conditioned on those tiles, and writes `info string
x-crab-known-opponent-tiles conditioned: every world deals them to the
opponent` with its notes. It ends in the same ways, with
`x-crab-player=anytime-analysis` where the table says the player's name. When
no world valued any move in time, the trace is `the best static move: no
world finished in time`.

Traces are for people and may change; hosts should read the provenance.

### Clock report

A turn says what it did with its time, in ms from the arrival of its `go`:

```
info x-crab-turn score <n> grant <ms> limit <ms> time <ms> loading <ms> waiting <ms> stop <reason>
```

| Key | Meaning |
| --- | --- |
| `grant` | How long Crab meant the search to run. It may run on towards `limit` while more time could still change the move |
| `limit` | When the answer was due: `movetime`, or the most the game clock allows this move |
| `time` | When it answered |
| `loading` | Of that, how long until the word lists and the player were loaded |
| `waiting` | Then, how long until an earlier, stopped search had ended |
| `stop` | Why it ended: `time` (the search ran to its grant), `done` (the search ended by itself), `late` (the search had not returned at the limit), `stop`, `loading`, `busy` or `spent` (the time went on loading, on an earlier search, or before the turn began), `error`. New values may be added |

### Turn reports

A game turn says how it is doing about once in `x-crab-interval`, and once more just before it ends.
What it says is up to you, for one turn (`x-crab-info`) or for all (`X-Crab-Info`):

| Level | The turn reports |
| --- | --- |
| `quiet` | Nothing but its answer |
| `progress` (default) | One `info progress` line: the best move so far and its win chance |
| `full` | Also its 5 best moves, the 5 likeliest leaves of the opponent, and at the end the searches that took part |

`top <n>` sets how many moves, and with `full` also how many leaves. With `progress` it adds the moves, and
`quiet` ignores it. `crab siu --live [<ms>]` starts Crab with `full`.

```
info progress time <ms> nodes <n> nps <n> [iters <n> wp <x>] best <m> x-crab-search <name> [x-crab-proved 1]
info sim move <m> score <n> leave <tiles> wp <x> iters <n> [pruned 1]
info infer leave <tiles> prob <p> rank <r> x-crab-scored <n>
```

Every `info progress` begins a new set that takes the place of the last one. The last set has the move that
is played as `best`, with its win chance. If it has moves, `info sim status <reason> iters <n> time <ms>`
comes before them, as at the end of a `go sim`; the reason is `movetime`, `done`, `stop` or `error`. After
it come the searches:

```
info x-crab-stage name <name> from <ms> to <ms>
```

| Key | Meaning |
| --- | --- |
| `nodes` | The samples of all moves, over the searches of the turn so far |
| `wp` | The win chance in %, as the search counts it at that moment |
| `pruned 1` | The search has dropped the move, so its `wp` is an old one. The best move comes first and then those not dropped, once they have 16 samples (one in `finalists` and `pre-endgame`). They can be from the search before the one that `x-crab-search` names |
| `prob`, `x-crab-scored` | How likely it is that the opponent kept these tiles, from 0 to 1, and how many leaves were weighed so far. At most 15 are shown. It changes while the search weighs more. There are none after an exchange or a pass, without a last move, or with `uniform` and `racknet` |
| `x-crab-search`, `x-crab-stage` | `screen`, `race`, `reply-halving`, `finalists`, `late-mid`, `peg`, `one-tile`, `pre-endgame`, `endgame`, `analysis`. New names may be added |

There is no `eq`: a turn decides by win chance and keeps no spread. With few tiles in the bag the searches
prove moves, and show fewer of them or none. For every figure of a position, use `go sim`.

Since 0.2.7. Version 0.2.6 always sent up to 15 moves and 15 leaves, with `x-crab-racing 0` for `pruned 1`:
ask for `full` and `top 15`. In 0.2.5 a turn reported only when asked, in lines of its own (`info
x-crab-live`), which are gone. Its `x-crab-live <ms>` and `X-Crab-Live` now mean `full` at that interval.

### Partial answers

A turn's search runs until a little before its answer is due: the reserve
is 5% of the time, between 1 and 20 ms (half of it below 2 ms). While it
runs, the search publishes its current leader. Every native search does this:
the race, the hybrid's pipelined and halving searches, the pre-endgame solver
(bags 1 to 4) and refinement (bags 5 to 7), and the endgame solver. If the player has not
answered 2 ms before the answer is due, Crab plays the leader the search last
published. This answer is the partial answer. It is not a static fallback: the provenance names the
player that searched, and the trace reads

```
x-crab-partial the search's leader at the deadline: source=<source> rounds=<n> samples=<n> value=<x>; late turns this session: partial=<n> overran=<n>
```

| Field | Meaning |
| --- | --- |
| `source` | The search that published the leader: `race`, `reply-halving`, `pre-endgame`, `peg`, `endgame` or `analysis` |
| `rounds` | How far that search had got: rounds or waves for `race` and `reply-halving`, finished passes for `pre-endgame`, compared pairs for `peg`, finished depth for `endgame` |
| `samples` | Worlds that valued the leader (opponent racks for `pre-endgame`, pairs for `peg`, 0 for `endgame`) |
| `value` | The source's own estimate for the leader, on that source's scale. Compare it only with other values from the same source |
| `partial`, `overran` | Late turns in this session so far, this turn included. `partial` counts turns answered with a published leader. `overran` counts late turns whose search published nothing, which are answered with the best static move |

The published leader is always a move the player itself could play. The
pre-endgame solver publishes a pass only once the replies to it were
searched against every rack the opponent can hold. A move the solver has
proved displaces any unproved one. An unproved move never displaces a
proved one.

At the deadline Crab stops taking leaders and answers. A search result
that arrives after the deadline is thrown away, even when it is complete:
the answer is what the search had by the deadline. A turn that ends without
a published leader is answered with the best static move, as before.
`stop` ends a turn the same way: at once, with the leader published so far.
Either way the search is told that the turn was answered and ends within its
current wave of worlds, so the next turn finds the player free.
Publishing never changes what a search computes: the search writes its
leader but never reads it back, so fixed-work results are the same with it
as without it.

**bestmove.** Exactly one `bestmove` ends every `go` that started, on its
limit, on `stop`, or when every value is exact. An analysis whose worlds in
progress are not done 20 ms after its `movetime` or a `stop` is
answered then with its latest report, and `result` has nothing to show for it. A refused `go` gets one
error line and no `bestmove`.

### Infer

`go infer` reads the leave the opponent kept with their last move, from the
rack model Crab deals worlds from:

```
go infer [seed <n>] [top <n>] [movetime <ms>] [threads <n>] [x-crab-model racknet|bayesian[:T]] [x-crab-draws <n>]
< info string provenance ... x-crab-rackmodel=<model> x-crab-player=rack-read
< [info infer status <stopped|movetime>]
< info infer leaves <n> kept <k> x-crab-model <model> x-crab-proposal <racknet-v2|racknet-v1|uniform> x-crab-draws <n> x-crab-scored <n> x-crab-effective <x> x-crab-coverage <x> [x-crab-coverage-raw <x>] x-crab-coverage-exact <0|1> x-crab-ruledout <n>
< info infer leave <tiles> prob <p> rank <r> prior <p> likelihood <x> measured <n>
< info infer leave <tiles> prob <p> rank <r> prior <p> x-crab-proposal <q> x-crab-drawn <n> x-crab-unweighted 1
< bestmove none
```

- **The model.** `x-crab-model`, else `X-Crab-RackModel` when it is
  `racknet` or `bayesian`, else `bayesian` at its default temperature.
  - The proposal is racknet's model for the lexicon, as worlds are dealt:
    RackNet V2 where its weights match the word lists and leave values, the
    built-in V1 on NWL23, and the physical (uniform) leave prior elsewhere.
    `x-crab-proposal` names it. The uniform share (5%) is mixed in, as in
    every deal. While RackNet V2 is still resolving ([RackNet](#handshake)
    above), a read does not wait: it uses the fallback proposal, and
    `info string x-crab-racknet-resolving …` comes last before `bestmove`
    (and at the end of a `result` answer from that read).
  - `racknet`: the leave law is the proposal itself. Each leave line gives
    the proposal's probability `x-crab-proposal`.
  - `bayesian`: the posterior the live search weighs worlds by (SNIS): the
    physical prior times the likelihood of the move seen, under the static
    choice model at temperature T. Each leave line gives its `prior` and
    `likelihood` (relative). Up to bag 14 the posterior is mixed with the
    proposal in the shares the search uses (the static read has 0.3 at bags
    1 to 4, 0.4 at 5 to 7, 0.5 at 8 to 10, 0.65 at 11 to 14), so `prob` is
    not proportional to `prior` times `likelihood` there. After an exchange or a pass the move carries no
    likelihood, and the read is the proposal's (`x-crab-unweighted 1`), as
    SNIS gives such worlds weight one.
  - The target is the one the live search samples, but the estimators
    differ. A read values each drawn leave under the target exactly, with
    no tempering. The search estimates the same posterior from its worlds,
    and also tempers their weights to keep an effective-sample-size floor
    and freezes its particles, so a sim's finite sample can lean
    differently from the read.
- **The leaves.** The read draws `x-crab-draws` leaves (default 2048) from
  the proposal, seeded by `seed` (default 1), and values each distinct leave
  exactly.
  - `leaves <n>` counts the leaves listed. `prob` is normalised over them,
    so the listed probabilities sum to 1.
  - `x-crab-coverage` is how much of the whole law they hold. Under
    `racknet` it is exact (`x-crab-coverage-exact 1`). Under `bayesian` it
    is an importance-sampling ratio of sample means, which can exceed 1:
    `x-crab-coverage` shows it capped at 1 and `x-crab-coverage-raw` gives
    the ratio itself, so `1 - x-crab-coverage` only estimates the missing
    mass. `x-crab-effective` is the draws' effective sample size under the
    target; the fewer, the looser both figures.
  - `measured <n>` and `x-crab-drawn <n>` say how many draws landed on the
    leave. `x-crab-ruledout` counts drawn leaves the move rules out
    (likelihood 0).
- **Limits.** The same `seed`, `x-crab-draws` and lexicon give the same
  read on any number of threads. A read draws and scores in blocks, 64
  draws first, doubling to 1024. `movetime` and `stop` end it between
  blocks or partway through one, whose draws are then dropped; the first
  block always completes. `info infer status movetime|stopped` then comes
  first, and the read is that of the completed blocks: the same as asking
  for `x-crab-draws` of that many, every listed leave scored. They also cut
  a long listing (a large `top`) short while it is written: `info string
  x-crab-listing-cut <k> of <n> leaves listed …` then comes before
  `bestmove none`, and `result leaves` still lists the whole read.
- **No rack needed.** A read needs only the last move (a GCG, `-lm`, or
  `moves` after the CGP) and the tiles the mover cannot see. With the
  mover's rack unknown or known in part, as in `position cgp <empty board>
  / 0/0 0 moves 8H.ZA`, the mover's unknown tiles are in the pool the
  opponent's rack is read from, but not in the bag: which alternatives were
  legal (an exchange needs seven in the bag) and how many tiles the
  opponent drew follow the true bag, so the read is the same as with the
  rack known.
- **Macondo's parameters.** `budget`, `tau`, `taucap`, `iterations`,
  `plays`, `plies` and `rounds` (its mini-sim read) are answered
  `info string ignored <p>`, as are the other Macondo parameters below. `keep`
  is taken: every read is kept for `result` queries.
- **Refusals,** each one error line and no `bestmove`:
  - `cannot-infer no-last-move`: the position has no last move (give a GCG,
    `-lm` or `moves`).
  - `cannot-infer move-not-supported`: the last move kept nothing (a bingo,
    an exchange of seven).
  - `cannot-infer bag-empty`: the bag is empty after it, whatever the
    last move (a pass at bag 0 included): the opponent holds every unseen
    tile the mover does not.
  - `cannot-infer last-move-mismatch`: the opponent's rack is not a full
    seven, or the unseen tiles do not follow from the move.
  - `cannot-infer opponent-tiles-known`: some of the opponent's tiles are
    known (X-Crab-Opp pins, the CGP's opponent rack, or tiles the history
    shows they kept, as after `moves` that empty the bag); a read does not
    condition on them yet.

`go sim useinference` does not reuse a read: the sim deals from the same
posterior live, by SNIS. After a sim whose worlds infer (`useinference`, or
`X-Crab-RackModel` `racknet` or `bayesian`), `result leave`, `leaves` and
`leavetiles` answer from a read of the same model on the sim's position,
with its seed and `x-crab-draws` 2048, made at the first such query
([Results](#results)). It reads from the proposal the sim's worlds were
dealt from: the fallback if RackNet V2 was still resolving then, even if it
has arrived since. After a uniform sim they get `no-result`.

### Peg

`go peg` is the pre-endgame search Crab plays at bags 1 to 7, with every
move's result on every ordering of the unseen tiles it valued:

```
go peg [movetime <ms>] [depth <n>] [top <n>] [threads <n>] [seed <n>] [only <m> ...] [also <m> ...] [outcomes]
< info string provenance ... x-crab-player=crab-deep-v2 x-crab-search=peg
< [info pegplay depth <d> move <m> points <p> win <n> draw <n> loss <n> x-crab-proved <k> x-crab-unproved <k>]
< [info peg depth <d> endgames <n> time <ms> best <m> points <p>]
< info peg status <done|movetime|stopped> depth <d> endgames <n> time <ms> orderings <n> x-crab-population <n> x-crab-exhaustive <0|1> [x-crab-uncounted <n>]
< info peg move <m> points <p> win <n> draw <n> loss <n> x-crab-proved <k> x-crab-unproved <k>
< info peg move <m> cut 1 x-crab-cut <screen|bound|time>
< [info outcome move <m> bag <tiles> outcome <win|draw|loss> count <n> x-crab-proved <0|1> [x-crab-any-order 1]]
< bestmove <m>
```

- **The search.** Nothing in it is changed for `go peg`: it hands back the
  values it already reads.
  - Bags 1 to 4: the pre-endgame solver every turn there uses, over every
    legal move and every opponent rack, at rising effort until the best move
    is proved. Each player answers with one move for all the draws they
    cannot tell apart, and an empty bag is played out perfectly. The rack
    model weighs the opponent's racks in the choice of move; the orderings
    below are physical draws. `only` (with `also`) limits the moves compared.
  - Bags 5 to 7: crab-deep-v2's screen (its six-ply search, on half the
    time and at most 2 seconds), then its PEG comparison of the six
    finalists over ordered draws of the bag. With `only`, the same screen
    ranks the moves given and all of them are finalists; past 64 moves (the
    screen's most) they are taken in static order, unscreened. Moves given
    with `also` are finalists besides. A lone finalist is valued over the
    orderings with no rival to race. On sampled orderings it ends once its
    points per ordering is known to one percentage point at four standard
    errors (the comparison's own margin), looked at after 24, 48, 96, …
    samples.
- **The moves.** The move played comes first, then the other valued moves
  by points per ordering, then those cut. `points` is wins plus half the
  draws, over the orderings that move was valued over:
  - `win`, `draw` and `loss` count orderings with multiplicity, each
    physical tile apart (so 8 unseen tiles and one in the bag are 8
    orderings, and 10 unseen with 3 in the bag 720).
  - `x-crab-proved` of them have a proved result (the endgame solve
    finished, or the game ended); `x-crab-unproved` have a played-out
    estimate.
  - Moves can be valued over different numbers of orderings. A move set
    aside stops being valued, and keeps the orderings it had. At bags 1 to 4
    a move behind the others can still be on a quick look at a few racks.
  - `cut 1`: never valued, and `x-crab-cut` says why: `screen` (at bags 5
    to 7, a move of the screen that is not a finalist), `bound` (the search
    set it aside, as one that could not be best) or `time` (`movetime` or
    `stop` ended the search first). Every move of `only` and `also` is
    reported, valued or cut.
  - `top` shows the first n moves (all by default), and the `also` moves.
- **The status.**
  - `orderings` is the orderings the move played was valued over, and
    `x-crab-population` all orderings of the unseen tiles.
    `x-crab-exhaustive 1` when they are equal. Otherwise, at bags 5 to 7
    the counts are over a uniform sample of orderings, and at bags 1 to 4
    over the orderings reached before the search ended.
  - `done`: the search ended on its own, or after `depth`'s passes, with at
    least one pass finished. `movetime` or `stopped`: its deadline (kept a
    little inside `movetime`) or `stop` cut it short, and the lines are its
    latest values. A move is cut `bound` only in a `done` search, and
    `time` only in one cut short.
  - `depth` counts the passes finished: at bags 1 to 4 the solver's passes
    of rising effort, at bags 5 to 7 the first valuation of the orderings,
    then each deeper solve of their endgames (when every finalist empties
    the bag). At bags 5 to 7 the one pass ends only when
    the comparison is decided, so a timed search there says `depth 0`.
  - `endgames` counts the empty-bag searches run.
  - At bags 5 to 7, the tiles of at most 65,536 distinct sampled orderings
    are kept for `outcomes` and `pegtiles`. Every sampled ordering counts in
    `win`, `draw`, `loss`, `points`, `x-crab-proved` and `orderings`;
    `x-crab-uncounted` says how many are in no `outcomes` or `pegtile` line.
- **Progress.** After each pass but the last, the moves so far as Macondo's
  `info pegplay depth <d>` lines, then `info peg depth`, whose `endgames`
  counts the orderings valued so far over all moves.
- **Orderings.** `outcomes`, or `result outcomes <m>` afterwards, lists a
  move's orderings, one line per group with the same tiles and result, the
  tiles in the order they are drawn (`?` the blank). When a move at bags 1
  to 4, or every finalist at bags 5 to 7, empties the bag, the order of the
  draw cannot matter: then each line is a set of tiles, sorted, with
  `x-crab-any-order 1`, and its `count` is all orderings of that set.
- **Limits.** `movetime` runs from the `go` line's arrival; without it the
  search runs until done or `stop`. `stop` ends it within about 0.1 s, in
  the screen too, which starts no wave once stopped. `depth <n>` stops after
  n passes; it is Crab's passes, not the plies of Macondo's endgames.
- **Macondo's parameters.** `cutoff`, `id`, `endgameid`, `notiebreak`,
  `skiploss`, `skipdeeppass`, `nested <n>`, `model <m>` and
  `maxtilesleft <n>` (and the other Macondo parameters below) are answered
  `info string ignored <p>`.
- **Refusals,** each one error line and no `bestmove`:
  - `bad-position` with fewer than 1 or more than 7 tiles in the bag;
  - `bad-position opponent-tiles-known`: some of the opponent's tiles are
    known (X-Crab-Opp pins, the CGP's opponent rack, or the history); the
    search values every ordering of the unseen tiles and does not condition
    on them yet;
  - `bad-go eventuality`: Crab does not explain an ordering yet;
  - `bad-move` for a move of `only` or `also` that is not legal.

## Errors

`info string error <code> [<detail>]`. Crab uses the spec's codes
`unknown-command`, `bad-position`, `bad-move`, `bad-go`, `bad-option`,
`unsupported-mode`, `unsupported-result`, `no-position`, `busy`, `no-result`,
`bad-tiles`, `cannot-infer` and `data-not-found`, plus `unsupported-variant` (Macondo's code: a board,
distribution, bingo bonus, exchange limit, variant or player count Crab does
not play) and these of its own. A finished game (a player went out, or six
scoreless turns) still loads with `position`; `go` in any mode then answers
`info string error bad-position game-over: <why>`, the form macondo-zig
uses, and no `bestmove` ([formats.md](formats.md#finished-games)).

Crab's own codes:

| Code | When |
| --- | --- |
| `x-crab-data-invalid` | A word list or leave file is corrupt |
| `x-crab-data-read-failed` | A word list or leave file cannot be read |
| `x-crab-weights-unavailable` | The hybrid's weights cannot be found, fetched or verified |
| `x-crab-unsupported-rack-model` | Reserved for a rack model a build lacks. Every build has `racknet`, so Crab does not write it now |
| `x-crab-turn-failed` | A `go auto` turn search failed. Crab then sends `bestmove` with the search's leader so far, or before there is one the best move by static equity, so the host neither hangs nor loses the turn. It sends `pass` only when no other move is legal |
| `x-crab-internal` | A bug. Please report it with the session that caused it |

While a search runs, any command other than `stop`, `isready` and `quit`
gets `info string error busy` and is dropped. `stop` while idle is
ignored.

## Debug commands

`x-crab-gen` lists every legal move, best first by static equity
(`move <m> score <n> eq <x>` lines, then `x-crab-genok count <n>`).
`x-crab-cgp` prints the current position as a bare CGP, without `-lex` or
`-lm` ([formats.md](formats.md#cgp)).

## Engine choices

SIU leaves these to the engine:

- **Win %** comes from Crab's own NWL23 logistic fit of match points
  (`winpct=crab-nwl23-logistic`). On other lexica treat it as approximate.
- **Search.** A sim is Crab's anytime analyser. All moves share common,
  prefix-paired worlds, and no move is pruned for good
  ([how it deepens](../architecture.md#analysis-without-a-time-limit)). With one to four tiles in the bag it is the
  pre-endgame solver, which prices every legal move against every rack the
  opponent can hold and ends by itself (`exact`) once the best is proved; with
  `iterations`, `stopcondition` or `depth` it samples worlds there too.
  `x-crab-ranking proved` (bag 0) says the first line is the best of all legal
  moves; the order of the others may still change. `go peg` counts
  orderings of the bag ([Peg](#peg)).
- **Threads** default to one a core, or all cores but one where a core runs one thread.
- **End of input** acts like `quit`, except that a search with a limit runs
  to its limit and writes its `bestmove` first.

## Results

After a sim by the classical analyser, Crab keeps each candidate's rollout
summaries until the next `position`, `go` or `siunewgame`, and answers the
`result` queries of SIU section 8 from them. Every answer ends with
`resultok`.

```
> result heatmap <m> <ply>
< info heatmap move <m> ply <k> total <n> counts <225 counts, row by row>
> result scores <m> <ply>
< info scores move <m> ply <k> total <n> counts <score>:<n> ...
> result lanes <m> <ply>
< info lane move <m> ply <k> lane <row 1-15 | column A-O> count <n> meanscore <x> maxscore <n> bingos <n> best <move>
< info lanes move <m> ply <k> total <n> placements <n> single <n> scoreless <n>
> result followups <m> <ply>
< info followup move <m> ply <k> reply <move> count <n> score <n> bingo <0|1>
< info followups move <m> ply <k> total <n> other <n>
> result tiles
< info tiles tile <t> present <n> count <n>
< info tiles racks <n>
```

- `<m>` is a candidate of the last sim, in SIU notation; `<ply>` is 1 (the
  opponent's reply) or 2 (the move after it). Plies 1 and 2 are summarized.
- The summaries cover the worlds the final `info sim move` lines report:
  each candidate's `iters` rollouts. So `total` is that
  ply's `ply<k>iters`, the `scores` counts sum to it, and so do `placements`,
  `single` and `scoreless` (moves of two tiles or more, of one tile, and
  passes and exchanges).
- `heatmap`: for each square, how many of those moves placed a new tile
  there.
- `scores`: the moves at that ply by score, lowest first; scores no move made
  are left out.
- `lanes`: one line per row or column that moves of two tiles or more were
  made in, most moves first (ties: rows, then columns, in board order).
  `best` is the first such move in world order that made the lane's best
  score.
- `followups`: the moves made at that ply, most frequent first (ties: first
  seen first), at most 64 lines. `score` and `bingo` are as the move was the
  first time. The table holds 512 distinct moves; moves first seen after it
  is full, and moves past the 64 listed, are counted in `other`, so `total`
  stays exact.
- `tiles`: over the opponent's racks dealt in the leader's worlds (the
  first `info sim move` line), in how many racks each tile was, and how
  many of it there were in all, for each tile that was in one at least.
  `?` is the blank. `racks` is the leader's `ply1iters`.
- Every query is a pure function of the seed and the worlds run: the same
  `seed` and limits give the same answers on any number of threads.
- Under `X-Crab-RackModel bayesian`, where worlds carry importance weights,
  the per-ply figures and every count here are over the rollouts run,
  unweighted, and `tiles` counts the racks as they were drawn from the
  proposal. The weighted values are `wp` and `eq`.

Refusals, each followed by `resultok`:

| Answer | When |
| --- | --- |
| `info string error unsupported-result <kind>` | A kind not on the `results` line |
| `info string error no-result` | No sim is kept (none run, or a `position`, `go` or `siunewgame` since, or the last search was a `gen` or an endgame); a ply that is not 1 or 2; no rollout reached the ply |
| `info string error bad-move <m>` | `<m>` is unreadable or illegal here, was not a candidate of the last sim, or came into a long analysis too late to have figures |

After a read (`go infer`), or a sim whose worlds infer ([Infer](#infer)),
until the next `position`, `go` or `siunewgame`:

```
> result leave <tiles> [<tiles> ...]
< info infer leave <tiles> prob <p> rank <r> ...      (a leave the read lists)
< info infer leave <tiles> excluded <impossible|ruled-out|negligible>
> result leaves [contains <tiles>] [top <n>]
< info infer leave <tiles> prob <p> rank <r> ...
< info infer matched <n> prob <p>
> result leavetiles
< info infer leavetile <t> prob <p> expected <x>
```

- `leave`: each leave as the read's line, whatever its rank. One not listed
  says why: `impossible` (not `kept` tiles from the unseen pool),
  `ruled-out` (drawn, and the move rules it out) or `negligible` (possible,
  but no completed draw landed on it: its mass is what `1 - x-crab-coverage`
  estimates). `-` is
  the empty leave.
- `leaves`: the likeliest listed leaves holding the tiles of `contains`
  (all of them without it), `top` of them (default 20), then how many
  listed leaves hold them and their probability in all.
- `leavetiles`: for each tile a listed leave holds, the probability that
  the opponent kept one at least, and how many they kept on average.
- With no read kept the answer is `no-result`; tiles that cannot be read are
  `bad-tiles`.

After a pre-endgame (`go peg`), until the next `position`, `go` or
`siunewgame`:

```
> result outcomes <m>
< info outcome move <m> bag <tiles> outcome <win|draw|loss> count <n> x-crab-proved <0|1> [x-crab-any-order 1]
> result pegtiles <m>
< info pegtile move <m> tile <t> win <n> draw <n> loss <n>
```

- `outcomes`: the move's orderings, as `go peg outcomes` lists them
  ([Peg](#peg)). Their counts add up to the move's `win`, `draw` and `loss`.
- `pegtiles`: the move's orderings by each tile the player draws after it
  (the first tiles of the ordering, as many as the move places or
  exchanges), an
  ordering counted once for each different tile it draws, in tile order.
- With no pre-endgame kept the answer is `no-result`, as it is for a move
  that was cut; a move the pre-endgame did not search is `bad-move`.

The NDJSON protocol carries the per-ply figures as each line's `plies`
([ndjson.md](ndjson.md)); its `result` queries are not part of v1.

## Roadmap

Nothing is scheduled. Each change adds conformance tests and updates this
page.

## Conformance

`tools/conformance/` holds the tests that check this page against real
output. They run in CI on every change to the CLI ([README](README.md#tests)):

- the open-protocols SIU suite at the pinned commit;
- `test_siu.py`, the behaviour above;
- `macondo_e2e.py`, Macondo's own shell and desktop-app code driving Crab;
- `fuzz.py`, malformed input in both protocols.
