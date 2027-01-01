# Crab NDJSON protocol, version 1

`crab json` reads one JSON object per line on stdin and writes one JSON object
per line on stdout. It carries the same analysis as SIU ([siu.md](siu.md)) in
a form that needs no line parser. The machine-readable definition is the JSON
Schema in [schema/ndjson-v1/](schema/ndjson-v1/). Where this page and the
schema disagree, the schema governs and the page is a bug.

## 1. Transport

- UTF-8. One JSON object per line, ended by `\n`; `\r\n` is accepted on input.
  Blank input lines are skipped.
- stdout carries only protocol messages. Logs and warnings go to stderr.
- The engine reads input at all times, also while a search runs.
- Input lines must be JSON objects. There is no text form.
- Every number Crab writes is finite: never `NaN` or `Infinity`. A number
  field is `null` only where the field's description says so (a value the
  search did not measure).

## 2. Envelope

Every request is an object with a `cmd` string. It may carry:

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string or integer | Echoed unchanged on every message the request causes, including each `info` and the `bestmove` of a `go`. An integer id lies in −2^63 … 2^64−1. One Crab cannot read (out of that range, or `1.0`) gets `bad-request` without an `id`, since there is none to echo |
| `protocol_version` | integer | If present, it must be `1`. Any other value gets `unsupported-protocol-version` |

Every message Crab writes is an object with a `type` string and
`"protocol_version": 1`, plus `id` when the request that caused it had one.

**Integers.** Every integer field is written as a plain integer: no decimal
point or exponent (`1.0` and `1e3` are refused with `bad-request`). Counts,
times and seeds are unsigned, up to 2^64−1. JSON Schema counts `1.0` as an
integer, so request.schema.json cannot refuse it; Crab does.

Crab rejects any field a command does not define with `bad-request`, naming
the field. A client that sends a field from a later protocol version learns at
once that this engine does not know it, rather than getting a search that
silently ignored it.

## 3. Session

When it starts, Crab writes `hello` before it reads anything:

```json
{"type":"hello","protocol_version":1,"engine":"crab","version":"0.2.4","champion":"crab-deep-v2","lexicon":"NWL23","engines":["crab-deep-v2","crab-deep-hybrid"],"commands":["isready","set","position","gen","go","play","stop","quit"]}
```

`crab json` loads no word lists before `hello`. A lexicon is loaded the first
time a `position` (through its CGP `-lex`, its GCG `#lexicon`, or else the
session lexicon) or a `set` names it. A published lexicon that is not on this
computer is fetched then, once, which takes a few seconds and is reported on stderr
([cli.md](cli.md#word-lists)). If it cannot be had, that
request gets an `error` with code `data-not-found`, and the session goes on.

The session holds the settings, the current position and at most one running
search (`go` or `play`). While a search runs, `isready`, `stop` and `quit`
are served and any other command gets `busy`.

## 4. Commands

### isready

`{"cmd":"isready"}` → `{"type":"readyok"}`, after every earlier line has
been processed. While a search runs it is answered at once. Otherwise it
first loads the game player the settings need (keyed by `engine`, leave file
and `threads`), as UCI engines load on `isready`. It does not wait for a GPU engine
that `best` chose: `crab-deep-v2` plays until that one has loaded, and `turn` names who
played. Sent before any
`position`, it also reads the session's word lists, and fetches them if need be. A host should send
it after the first `position` of a game, and after changing `engine`, before
a clocked `play`: a `play` whose time runs out while the player is
still loading answers what the CPU's analysis found meanwhile. With a rack model that uses
RackNet V2 (the default `bayesian`, or `racknet`), it also waits for those
weights, which start resolving in the background after `hello` (a `set`
applies its `rack_model` before anything resolves, so a uniform session never
does). A `play` sent before they are ready deals from the fallback and says so:
its `turn` carries `"notice"` (`x-crab-racknet-resolving …`), and its trace
ends with `x-crab-racknet-resolving`.

### set

```json
{"cmd":"set","threads":8,"rack_model":"bayesian:3","engine":"crab-deep-v2","lexicon":"CSW24"}
```

Every field is optional. The reply is `settings`, the full current settings:

```json
{"type":"settings","protocol_version":1,"threads":8,"rack_model":"bayesian:3","engine":"crab-deep-v2","lexicon":"CSW24"}
```

| Field | Values |
| --- | --- |
| `threads` | integer 1–256 |
| `rack_model` | `bayesian` (the default) or `bayesian:<T>` with T > 0 (3 when it is left out), `racknet`, `uniform`. T is a plain decimal (`3`, `0.5`, `.5`), never `1e2`, `+3` or `3.` |
| `engine` | `crab-deep-v2` (the default), `crab-deep-hybrid` or, since 0.2.3, `best`: the best engine this computer can run ([cli.md](../cli.md#the-two-engines)), which is `crab-deep-v2` for every word list but NWL23. `engine` in `settings` names the one it is. `crab json --engine best` asks for it from the start |
| `lexicon` | a lexicon code whose `.kwg` and `.klv2` Crab can find or fetch ([cli.md](cli.md#word-lists)) |

An invalid value gets `bad-option`, and nothing is changed. `racknet` is in
every build. A lexicon that can be neither found nor fetched gets `data-not-found`.

### position

Exactly one of the following:

| Field | Meaning |
| --- | --- |
| `cgp` | A CGP string ([formats.md](formats.md#cgp)) |
| `gcg` | The text of a GCG file ([formats.md](formats.md#gcg)) |
| `gcg_path` | A path to a GCG file, read by the engine |

**Give the opponent's last move with every position.** Crab guesses from it
which tiles they kept. A game (`gcg`, `gcg_path`) has it. A `cgp` needs `-lm`:
`-lm 8G.S(CAT)TER 10`, `-lm ex.3 0` for an exchange of three tiles, or
`-lm pass 0`. Without it the opponent's tiles are dealt at random, which makes
Crab weaker, and every `turn` and `bestmove` says so with a `"notice"`
starting `x-crab-no-last-move`. It is not said where nothing is lost: on an
empty board, with an empty bag, under the rack model `uniform`, or when tiles
of the opponent are known.

With `gcg` or `gcg_path`, `turn` (an integer ≥ 1, default 1) picks the
position before that turn's move. `turn` = number of turns + 1 is the
position after the last move.

`opp_rack`, optional, pins tiles of the opponent's rack for this position:
`{"kept":"Q","drawn":"Z","known":"E"}`, each field optional, up to seven
tiles (`A`–`Z` in any case, `?`, `.` or `_` a blank), meaning what it means on every
interface ([cli.md](cli.md#opponent-tiles)). A field other than these three
is `bad-request unknown field opp_rack.<field>`, and an `opp_rack` that is
not an object `bad-request`. The position and its pins change together:
pins that do not fit are `bad-position opponent-pins: …`, and the previous
position stays. A `position` without `opp_rack` has no pins. The reply:

```json
{"type":"position","protocol_version":1,"cgp":"15/.../15 AEINRST/ 0/0 0 -lex NWL23","lexicon":"NWL23","bag":86,"rack":"AEINRST","scores":[0,0],"turns":24,"turn":1}
```

`scores` is [player on turn, opponent]. `turns` and `turn` are present only
for GCG input. With pins set, the reply adds them canonically (upper case, in
alphabetical order, blanks as `?` last, so `za_` comes back `AZ?`), a CGP's
opponent tiles not included, and whenever something is known of the
opponent's rack while the bag holds tiles, the display string:

```json
{"type":"position","protocol_version":1,"cgp":"... -lm 8G.AT 4","lexicon":"NWL23","bag":84,"rack":"EIRSTUV","scores":[0,4],"opp_rack":{"kept":"Q","drawn":"Z","known":""},"opp_rack_summary":"5 kept [Q + 4?], 2 drawn [Z + 1?]"}
```
 `ignored`, when present, lists the CGP operations Crab dropped
(today only `lm`, a last move it could not reconcile with the board,
[formats.md](formats.md#cgp)). A CGP whose `-lex` names another lexicon switches the session
to that lexicon, loading it on first use.

### gen

`{"cmd":"gen","top":10}` lists the best `top` moves (default 10, minimum 1)
by static equity, best first:

```json
{"type":"gen","protocol_version":1,"moves":[{"move":"8D.RETAINS","gcg":"8D RETAINS","score":66,"static_equity":66.0,"leave":""}]}
```

### go

This starts an analysis of the current position.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `movetime` | integer ms ≥ 1 | | Stop after this long |
| `iterations` | integer ≥ 1 | | Stop once the leader has this many rollouts: level 0 ones unless `max_level` is given. Refused at an empty bag |
| `stopcondition` | number, 50 ≤ x < 100 | | Stop once the leader is this % certain against every other move (SIU `stopcondition`) |
| `infinite` | `true` | | Run until `stop` |
| `top` | integer ≥ 1 | 5 | Lines reported per message |
| `only` | array of SIU moves | | Analyse only these |
| `also` | array of SIU moves | | Add these to the engine's candidates and report them whatever `top` says |
| `seed` | integer ≥ 0 | 1 | Same seed, build and thread count ⇒ same worlds. The result repeats only at fixed work (`iterations`, no `movetime`) |
| `interval_ms` | integer 50–60000 | 400 | Time between `info` messages; the first worlds are reported as soon as they are in |
| `max_level` | integer ≥ 0 | | Highest analysis level ([how it deepens](../architecture.md#analysis-without-a-time-limit)) |

`movetime`, `iterations` and `stopcondition` combine: the first one reached
ends the search. `infinite` excludes the other three. With none of the four,
`movetime` is 10000. At an empty bag the analysis is an exact endgame
search, which has no worlds: `iterations` and `stopcondition` there get
`bad-request` before any output.

Which player analyses follows SIU's [Who analyses](siu.md#who-analyses)
table, with `max_level` also routing to the classical analyser, and
`infinite` meaning no limit.

A refused `go` (no position, a bad field, an illegal move in `only` or
`also`) gets one `error` and no `bestmove`. A `go` that starts writes `info`
messages every `interval_ms` (at an empty bag also after each level, and as
soon as more is proved of the best move), then
exactly one `bestmove` when it ends, on `stop`, at a limit, or when every
line is exact.

`info` and `bestmove` carry the same report:

| Field | Type | Meaning |
| --- | --- | --- |
| `phase` | string | `sim` (bag 8+), `peg-mc` (bag 1–4: every move against every rack the opponent can hold; bag 5–7, or with `iterations`, `stopcondition` or `max_level`: sampled worlds played to the end), `endgame` (bag 0). New values may be added |
| `level` | integer | The deepest analysis level the leader has worlds at; at bags 1–4 the passes the solver finished |
| `search` | string | Whose numbers these are: `crab-deep-hybrid` for the net's search (level 1, and level 2 and up when a long analysis [goes on without an end](../architecture.md#analysis-without-a-time-limit), with the classical one as its second judge), else `anytime-analysis`, the classical search, which also opens a hybrid analysis (level 0) |
| `rack_model` | string | What dealt the opponent's tiles: the `rack_model` that is set, or `uniform` where it had no last move to read or that move kept nothing. A `turn` has it too. Added in 0.2.2: absent in older output |
| `plies` | integer | The most plies that any level up to this one plays. 0 means whole games. On `crab-deep-hybrid` lines, the longest line the leader has been judged on: the hybrid's playing depth, and more in a long analysis |
| `node_cap` | integer | The endgame node cap at this level. 0 means no endgame search |
| `reach` | object | How far the analysis has gone, all of which grows for as long as it runs: `moves`, the moves with worlds of their own; `plies`, the longest line the leader was judged on (0: to the end of the game); `replies` and `deals`, the most replies tried where a reply was searched and the most deals for one of them (0 while replies are static) |
| `elapsed_ms` | integer | Since the `go` |
| `work` | integer | Rollouts or endgame solves, all levels together (cumulative). On `crab-deep-hybrid` lines, the opening's rollouts are in it |
| `nodes` | integer | Endgame positions searched (phase `endgame`), else 0 |
| `done` | boolean | `best` is proved the best of the moves ranked, however the hidden tiles lie; more time changes nothing. At an empty bag: every line is `exact` |
| `complete_field` | boolean | Every legal move is among the moves ranked (not only a shortlist) |
| `best_proved` | boolean | `best` is proved the best of all legal moves. With `complete_field` it is true whenever `done` is. At an empty bag it comes sooner, and the search goes on for the values of the other moves. Otherwise `best` is only the best of the moves valued so far |
| `rack_approximate` | boolean | The worlds come from pinned rack-model splits, and at least one split's mass was estimated by importance sampling or fell back instead of being summed exactly. False without pins |
| `stop` | string or null | `null` in `info`. In `bestmove`, why it ended: `movetime`, `iterations`, `threshold`, `stop`, `exact` (proved; at bags 1–4 perhaps only for the read of the opponent's last move, when `best_proved` is false), `depth` (a search held to `max_level` finished its last level; at an empty bag its `pv` is that level's line, not a proof unless `best_proved`), `unsettled` (bags 1–4: every other move is proved lost, and the search could not settle whether the best one is), or `error` (the search failed: the one line is the best static move, unvalued, and no `error` message is written). New values may be added |
| `best` | SIU move | `lines[0].move` |
| `lines` | array | The best `top` moves, best first, then any `also` moves not among them |

Each line:

| Field | Type | Meaning |
| --- | --- | --- |
| `rank` | integer | 1 = best |
| `move` | string | SIU notation |
| `gcg` | string | GCG notation (`8D RETAINS`, `-ABC`, `-`) |
| `score` | integer | Points the move scores |
| `leave` | string | Tiles kept, `""` for none, `?` for a blank |
| `static_equity` | number | Score plus leave value, plus fitted points for the number of tiles a placement plays at this bag |
| `win` | number 0–1 | Expected match points for the mover (a win 1, a draw ½): the leader's, less the move's paired gap to it |
| `win_se` | number or null | Standard error of `win`: sampling noise, what deeper levels may still change and the finite read of the opponent's rack. On `crab-deep-hybrid` lines, sampling noise and how far the judges may be from the truth |
| `gap_se` | number or null | The same for the paired difference in `win` to the leader (0 for the leader) |
| `spread_gain` | number or null | Expected change in the mover's spread from now to the end of the game, or to the rollout horizon with leave values. This is Macondo's sim equity and SIU's `eq` |
| `final_spread` | number or null | Expected final spread for the mover: the current spread plus `spread_gain` |
| `spread_se` | number or null | Sampling error of `spread_gain`; `null` at bags 1–7 |
| `iterations` | integer | Worlds this move was valued on, all levels together; at bags 1–4 the opponent's racks priced, at 5–7 racks times levels |
| `valued` | boolean | False while no world or solve has valued the move: its `win` is then 0.5 and its `spread_gain` its static equity, a placeholder |
| `depth` | integer | Phase `endgame`: the plies of this move's deepest finished search (0: none finished yet) |
| `endgames` | integer | Of those worlds, how many had their endgame searched under a node cap. One the cap stopped was played out with static moves. At bags 1–4 the racks priced |
| `proved` | integer | Of those, how many had their win, draw or loss proved. At bags 1–4 the proved part of the result, in racks. Neither count makes `win` or the ranking exact: only `best_proved` says the ranking is |
| `exact` | boolean | At an empty bag: the endgame is solved, margin included. With tiles in the bag: the win, draw or loss of this move is proved for every way the hidden tiles can lie, which says nothing about `final_spread`. New programs should read `win_exact` and `spread_exact` |
| `win_exact` | boolean | The win, draw or loss of this move is proved for every way the hidden tiles can lie. With tiles in the bag it equals `exact`; at an empty bag it can be true while `exact` is false, because the spread is not solved yet. Added in 0.2.2: absent in older output |
| `spread_exact` | boolean | `final_spread` is solved. With tiles in the bag it is always false. Added in 0.2.2: absent in older output |
| `no_better` | boolean | Phase `endgame`: the move is proved to be no better than `best`, while its own value is still an estimate (`exact` is false). It may appear from the first report with `best_proved` on, and goes when the line becomes `exact`. The order of such lines among themselves is only an estimate |
| `pv` | array of SIU moves | Phase `endgame`: the solved line after this move, else `[]` |
| `plies` | array of objects | Sampled bag: for each ply after this move (1 is the opponent's reply) that a rollout reached, up to ply 8, `{ply, iters, score, sd, bingo}`: how many rollouts reached it, the mean score made there, its sample standard deviation, and the share of bingos in %. The same figures as SIU's `ply<k>` keys ([siu.md](siu.md#output)). On `crab-deep-hybrid` lines they come from the CPU's lines beside the network. `[]` at an empty bag; up to 0.2.3 also on `crab-deep-hybrid` lines |

The five `null`-able fields are `null` when a search did not measure them. No
search leaves them out today. Unvalued lines (`valued` false) carry the static
fallback.

### play

`{"cmd":"play","movetime":5000,"seed":1}` plays the engine's own turn, as in a
game, with the `engine` setting. It runs in the background like `go`: `stop`
ends it early, with the best move its search had found, and it ends with
exactly one `turn`.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `movetime` | integer ms ≥ 1 | 5000 without `time` | The most this move may take |
| `time` | integer ms | | What is left on the player's clock now, before this move's increment. Zero or less is a flag that is down: Crab answers at once |
| `inc` | integer ms ≥ 0 | 0 | What the clock gains after each of the player's moves. Needs `time` |
| `basetime` | integer ms ≥ 0 | | The clock the game started on. Optional, and needs `time`. Crab divides the time that is left; the starting clock only sizes what it holds back |
| `seed` | integer ≥ 0 | 1 | As in `go` |

`{"cmd":"play","time":300000,"inc":2000}` leaves it to Crab how long the move
is worth, never past what is left. With `movetime` beside `time`, `movetime`
is a cap. A time above 10^12 is read as 10^12 (31 years). Every time runs from
the moment the line arrives, loading included.

The `engine` of the `turn` is the player that chose the move:
`crab-deep-v2`, `crab-deep-hybrid`, `anytime-analysis` when the CGP names
known opponent tiles (the game players assume a hidden rack, so Crab's
analyser plays that turn instead) or the player was loading for most of the
turn, or `static-fallback` when the answer is
only the best static move. A static answer has `"fallback":true`, and its
`trace` gives the reason: the player was still loading at the deadline, it
was stopped before it finished, it ran past its deadline (also when no world
finished in time, or the grant was spent before it could search), or the
search failed ([siu.md](siu.md#output) lists every outcome). A turn whose
search ran past its deadline, but had already published a leader, plays
that leader with the searching player's `engine` and `"fallback":false`.
Its `trace` starts with `x-crab-partial`
([siu.md](siu.md#partial-answers)):

```json
{"type":"turn","protocol_version":1,"engine":"crab-deep-v2","move":"8D.RETAINS","gcg":"8D RETAINS","score":66,"fallback":false,"trace":"...","clock":{"grant_ms":4980,"limit_ms":5000,"elapsed_ms":4981,"loading_ms":0,"waiting_ms":0,"stop":"time"}}
```

`clock` says what the turn did with its time, in ms from the arrival of the
`play`: `grant_ms`, how long Crab meant the search to run; `limit_ms`, when
the answer was due; `elapsed_ms`, when it answered; `loading_ms`, how long
until the word lists and the player were loaded; `waiting_ms`, how long then
until an earlier, stopped search had ended; and `stop`, why it ended. The
values of `stop` are those of SIU's [clock report](siu.md#clock-report).

A turn sent while an earlier, stopped search is still finishing waits for it
within its own clock. If that search is still running at the deadline, the
turn answers with the best static move, `"engine":"static-fallback"`,
`"fallback":true` and a `"notice"` starting `x-crab-busy`. It is never an
error.

A turn whose rack model found no drawn rack that could have played the last
move (a phony that stood, or a move off the lexicon) carries a `"notice"`
starting `x-crab-belief-impossible-last-move`. It dealt from the proposal at
equal weight. A `turn` or `bestmove` about a position without the opponent's
last move carries one starting `x-crab-no-last-move` ([position](#position)).
Several notices are joined by `; `.

If the GPU fails, `crab-deep-v2` finishes the search on the time that is left
and plays until Crab is restarted: `engine` is `crab-deep-v2` on every later
turn, and the first `turn` or `bestmove` after the failure carries a
`"notice"` starting `x-crab-gpu-failed`. This is not a failed turn.

Where `best` chose the GPU engine and `crab-deep-v2` played until it had loaded, the first
`turn` or `bestmove` that the GPU engine works out carries a notice starting
`x-crab-gpu-ready`. If it could not be loaded, the next one carries a notice starting
`x-crab-gpu-not-loaded`, and `crab-deep-v2` goes on.

If the turn search fails, Crab writes an `error` with code `turn-failed`,
then a `turn` with the search's leader so far or, before there is one, with
`"engine":"static-fallback"` and `"fallback":true` holding the best static
move. That is a pass only when no other move is legal. A host bot therefore never hangs and
never gives away a turn because of an engine fault. `trace` is free text for
people, never to be parsed.

### stop

`{"cmd":"stop"}` ends the running `go` or `play`, which then writes its
`bestmove` or `turn`. With nothing running it is ignored, with no reply.

### quit

`{"cmd":"quit"}` stops any search and exits with status 0. It writes nothing
more. The end of input acts as `quit`, except that a search with a limit runs
to its limit first.

## 5. Errors

```json
{"type":"error","protocol_version":1,"code":"bad-position","message":"the rack holds tiles the board and bag cannot"}
```

`code` is stable within a protocol version. `message` is for people and may
change. An error carries the request's `id` when it has one Crab could read.
Which code a malformed request gets, where the schema alone would say
`bad-request`:

- an `id` Crab cannot read: `bad-request`, without an `id`;
- a `cmd` this version lacks: `unknown-command`;
- a `protocol_version` other than 1: `unsupported-protocol-version`;
- any command but `isready`, `stop` and `quit` during a search: `busy`;
- a `set` value of the right JSON type that Crab cannot use: `bad-option`
  (`threads` 0, `rack_model` `bayesian:0`, an unknown `engine`); one of the
  wrong type is `bad-request` (`threads` −1 is not an unsigned integer).

Codes:

| Code | When |
| --- | --- |
| `bad-json` | The line is not a JSON object |
| `bad-request` | `cmd` is missing; a field is unknown, has the wrong type or is out of range; fields conflict. Any request that request.schema.json rejects gets this code, except as `bad-option` says |
| `unknown-command` | `cmd` is not a command of this version |
| `unsupported-protocol-version` | `protocol_version` is not 1 |
| `no-position` | `gen`, `go` or `play` before a `position` |
| `bad-position` | The CGP or GCG cannot be read, breaks the tile counts, or `turn` is out of range |
| `bad-move` | A move in `only` or `also` cannot be read, or is not legal here |
| `bad-option` | `set` got a value of the right JSON type that Crab cannot use (`threads` 0, an unknown `rack_model`) |
| `busy` | A command other than `isready`, `stop` or `quit` while a search runs |
| `unsupported-variant` | A board, distribution, bingo bonus, exchange limit, variant or player count Crab does not play |
| `unsupported-rack-model` | Reserved for a rack model a build lacks. Every build has `racknet`, so Crab does not write it now |
| `data-not-found` | The lexicon is not on this computer and could not be fetched |
| `data-invalid` | A word list or leave file is corrupt |
| `data-read-failed` | A word list or leave file cannot be read |
| `weights-unavailable` | The hybrid's network weights cannot be found, fetched or verified |
| `turn-failed` | A `play` search failed. A `turn` follows all the same |
| `internal` | A bug. Please report it with the input that caused it |
| `game-over` | `gen`, `go` or `play` on a finished game: a player went out, or six scoreless turns ended it ([formats.md](formats.md#finished-games)). The position itself loads. A GCG with a turn after the end is refused at `position` with this code |

After an error the session goes on: no error ends it.

## 6. Compatibility rules

`protocol_version` is an integer. Within version 1, Crab may:

- add fields to any message it writes;
- add message types;
- add error codes, `phase` values and `stop` values;
- add optional request fields, values that a request field takes, and commands. A client
  must check `hello` (`version`, `commands`) before it uses one.

Any other change raises the version: removing or renaming a field, message,
command or code; changing a field's type, unit or meaning; changing a
default; or making an optional request field required.

Clients must ignore fields and message types they do not know, treat an
unknown error code as a failure of the request that caused it, and treat an
unknown `phase` as an opaque string. New `stop` reasons can appear: treat one you do
not know as "stopped before the end". A Crab release that speaks a
new version keeps version 1 available for at least one minor release behind
`crab json --protocol-version 1`. That flag arrives with version 2. Version 1
is the only version today.

## 7. Example

```
> {"cmd":"position","cgp":"15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 -lex NWL23","id":1}
< {"type":"position","protocol_version":1,"id":1,"cgp":"15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 -lex NWL23","lexicon":"NWL23","bag":86,"rack":"AEINRST","scores":[0,0]}
> {"cmd":"go","movetime":2000,"top":3,"id":2}
< {"type":"info","protocol_version":1,"id":2,"phase":"sim","level":0,...,"stop":null,"best":"8D.RETAINS","lines":[...]}
< {"type":"bestmove","protocol_version":1,"id":2,"phase":"sim",...,"stop":"movetime","best":"8D.RETAINS","lines":[...]}
> {"cmd":"quit"}
```
