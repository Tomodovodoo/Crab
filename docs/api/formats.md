# Positions, games and moves

Crab reads positions as CGP and games as GCG. It writes moves in SIU
notation, and in GCG notation where a host needs it (`gcg` in NDJSON).
`tools/conformance/test_formats.py` checks everything on this page.

Crab plays the two-player English game: the 15×15 `CrosswordGame` board, the
English distribution (100 tiles, two blanks), a 50-point bingo bonus, and an
exchange limit of 7. Anything else is refused with `unsupported-variant`.

## CGP

The [CGP spec][cgp] (open-protocols commit `ecc7871f`). Crab reads:

| Field | Crab |
| --- | --- |
| Board | 15 rows of 15, `/`-separated. Digits are empty runs, uppercase letters are tiles, lowercase letters are blanks |
| Racks | `onturn/opponent`. `?` is a blank. A third rack gets `unsupported-variant` |
| Opponent rack | The tiles known to be on it, always dealt to the opponent in every sampled world (SIU 0.3 §2). Empty means none are known. With the bag empty, the opponent holds every unseen tile, whatever is written |
| Scores | `onturn/opponent`, integers |
| Zero turns | The count of consecutive scoreless turns |

Each operation may use the dash form (`-lex NWL23 -lm 8G.S(CAT)TER 10`) or
the deprecated semicolon form (`lex NWL23; lm 8G.S(CAT)TER 10;`). A record
uses one form or the other.

| Operation | Crab |
| --- | --- |
| `lex` | Selects the lexicon, loading it on first use. It wins over the session's lexicon for this position |
| `lm` | The last move: `<coord>.<tiles>` with through tiles in parentheses, `ex.<tiles>`, `ex.<n>`, `pass`, or `phony.<coord>.<tiles>`. The optional score is checked against the board. A phony is taken as a scoreless turn. Through tiles written without parentheses (the older form, which Macondo still writes for some plays) are worked out from the score. An `lm` that cannot be read, does not match the board, or whose score matches no reading is dropped: the position is accepted without a last move, and Crab says so (`info string ignored lm` in SIU, `"ignored": ["lm"]` in NDJSON). An `lm` alone never refuses a position |
| `oru` | The opponent's rack is ignored |
| `ld` | Must be `english` |
| `bdn` | Must be `CrosswordGame` |
| `bb`, `etl`, `var` | Must be `50`, `7` and `classic` |
| `cr`, `gid`, `mcnz`, `ti`, `tmr`, `to` | Read and ignored: they do not change the analysis |
| Any other operation | Skipped without a notice, as the CGP spec lets readers do |
| `x-crab-rack-size <n>` | Crab's own: the on-turn player holds n tiles, of which the rack field names those known. With n above the rack's count the rack is partial ([siu.md](siu.md#positions)). n must follow the [rack-size rules](#rack-sizes): 1–7, at least the tiles named, under 7 only with the bag empty, and within the unseen tiles. Other readers ignore it, as the CGP spec lets them |
| `x-crab-opponent-rack-size 0` | Crab's own: the opponent (who just moved) went out, so the game is over ([Finished games](#finished-games)). Only 0 is accepted, and only with the opponent's rack field empty |

Each of Crab's markers may appear once; a second gets `bad-position ...
given twice`.

A position is refused with `bad-position` when a field is missing or
malformed, when a row is not 15 squares, or when the board and racks hold
more of a tile than the bag has. A rack of more than seven tiles, from any
source (a CGP rack, a GCG rack, SIU `rack.`), is `bad-position rack-too-big`.

**Writing.** Crab writes the board, the racks with the blank as `?`, the
scores and the zero count. It then writes `-lex <LEX>`, and `-lm <move>
<score>` when the last move is known. The last move is written as Crab holds
it: an exchange as its count (`-lm ex.QUU 0` reads back as `-lm ex.3 0`,
the mover never sees the tiles) and a challenged-off phony as `pass`. Whenever the mover's known size is
under seven, whole rack or not, and whenever the rack names fewer tiles than
the mover holds (an unknown rack included), the record carries
`-x-crab-rack-size <n>`, the mover's true rack size, so the export reloads
with the same size. A size of 0 is never written: a mover with no tiles means
the other player went out, which the zero opponent marker records. A finished game whose opponent went out carries
`-x-crab-opponent-rack-size 0`. Every CGP Crab
writes reads back to itself. Tile order within a rack is not significant.

NDJSON's `cgp` (in `position` replies) is this full record. SIU's
`x-crab-cgp` prints the bare record: the fields and Crab's two size markers,
without `-lex` or `-lm`. Loaded in another session it takes that session's
lexicon and has no last move; add `-lex` to keep the lexicon.

A bare CGP with no `x-crab-rack-size` keeps Macondo's convention: with the
bag empty the mover's rack is whole and the opponent holds every other unseen
tile, so a bag-0 endgame CGP is always accepted.

### Rack sizes

A rack's size is fixed when the history gives it: moves played from a known
position (SIU `moves`), a GCG, `x-crab-rack-size`, or the CGP's own rack (its
count, or seven when it is partial), which fixes the size for a later SIU
`rack.` in that position. An empty rack is unknown and fixes nothing until
it is given whole: `/N` at bag 0, then `rack.O`, fixes the mover at one tile
(the export is `O/N ... -x-crab-rack-size 1`) and a larger rack after it is
`rack-too-big`. For
either seat, Crab then refuses a position that no game could reach:

| Rule | Refused with |
| --- | --- |
| A rack names more tiles than its fixed size: GCG `#rack1`/`#rack2`, a rack on an event line, the rack in a move's text (`D3.(W)O.ANOV?`), or a marked CGP rack | `bad-position rack-too-big` |
| SIU's `rack.<tiles>` names more tiles than the history or the CGP's rack leaves (bag-0 `N/O`, then `rack.AN`) | `bad-position rack-too-big` |
| The opponent's known tiles are more than the tiles the mover's size leaves for their rack (`O/AN` with `-x-crab-rack-size 4` at bag 0) | `bad-position rack-too-big` |
| `x-crab-rack-size` outside 1–7, or below the tiles named | `bad-position` |
| A fixed size under 7 while the bag holds tiles: racks always refill to seven | `bad-position` |
| The two racks hold more tiles than are unseen | `bad-position` |

A rack is never clamped to fit. `bad-tiles` is kept for tiles the pool
cannot supply.

### Finished games

A game is over when the player who just moved went out, or after six
scoreless turns in a row (the CGP's zero-turn count, or the history). A
player went out when:

- the history fixes their rack at zero tiles with the bag empty (a GCG, SIU
  `moves`, a move that ends the game even with a turn-loss flag), or
- the CGP says so with `-x-crab-opponent-rack-size 0`, or
- a bare CGP has an empty bag and the mover's whole rack holds every unseen
  tile, so the opponent's inferred rack is empty (`N/ 363/386 0` after
  `4A.ArVO`), by Macondo's convention.

A finished game still loads and replays, and its export writes the empty
rack with `-x-crab-opponent-rack-size 0` when a player went out. Listing,
searching or playing on it is refused: SIU answers `bad-position game-over:
<why>`, NDJSON `game-over`.

No turn comes after the end. A GCG with any event after either ending (a
pass after a player went out, a seventh scoreless turn) is refused at
`position`, naming the GCG line, and so are SIU `moves` past the end. NDJSON
`play` on a finished game is refused, and the bot never plays a history past
the end. NDJSON answers `game-over`; SIU answers `bad-position game-over:
<why>`.

[cgp]: https://github.com/woogles-io/open-protocols/blob/ecc7871f4d54f85f30f439287ea015fe34b76572/cgp/README.md

## GCG

The [GCG format][gcg] (John Chew, version 1.3), in both the spec's dialect and
Macondo's (which Woogles writes). The text is read as UTF-8. A file
(`gcg_path`, `crab analyze --gcg`) is decoded leniently: bytes that are not
UTF-8, such as Latin-1 names from older programs, become U+FFFD. A
`#character-encoding` line other than `UTF-8` gets `bad-position`.

| Line | Crab |
| --- | --- |
| `#player1 <nick> <name>`, `#player2 ...` | Names; events are matched to seats by nickname |
| `#lexicon <LEX>` | Selects the lexicon. An edition written with the year in full is named as the word lists are: `NWL2023` is `NWL23`, `CSW2024` is `CSW24`. A lexicon whose data cannot be found gets `data-not-found`. Without the pragma (cross-tables files often lack it) the session's lexicon is used |
| `#character-encoding UTF-8` | Accepted as the first line |
| `#rack1 <tiles>`, `#rack2 <tiles>` | The player's rack at the end of the record, as Macondo and Woogles write it. It is that player's rack in the position after the last event: the mover's rack, or the opponent's known tiles. It is checked against the history at whatever turn is requested (`bad-position`, `rack-too-big`) |
| `#note`, `#title`, `#description`, `#id`, and any other pragma | Ignored |
| `>nick: RACK 8D WORD +s t` | A tile play. Number first means horizontal, letter first vertical. Through tiles may be written as the letters (spec), as `.` (Macondo), or in parentheses (CGP style). Lowercase letters are blanks |
| `>nick: RACK - +0 t` | A pass, or a lost challenge under single or void rules |
| `>nick: RACK -TILES +0 t` | An exchange of known tiles |
| `>nick: RACK -n +0 t` | An exchange of n unknown tiles. The position records the count (`-lm ex.n`), not which tiles |
| `>nick: RACK -- -s t` | The previous play was challenged off: its tiles leave the board, its score is taken back, and the turn counts as scoreless |
| `>nick: RACK (challenge) +b t` | A challenge bonus for the play that stood |
| `>nick: (TILES) +s t`, `>nick: RACK (TILES) -s t`, `>nick: RACK (time) -s t` | End-of-game rack points and time penalties. They add no turn, and change the scores of the position after the last move: `>A: (Z) +20 86` after A's 66 gives that position `[0, 86]` |

**Validation.** Each event is checked against the board it is played on. A
tile play that breaks the first three rules gets `bad-move`, and a pass or
exchange that breaks the last two gets `bad-position`; either message names
the GCG line:

- Through tiles must be the board's. A square written as a letter that is
  already occupied must hold that letter (a blank matches its letter in
  either case); a square written as `.` or inside parentheses must be
  occupied. A letter on an empty square is a tile the play places.
- Parentheses must pair and cannot nest.
- The word must stay on the board, and every character must be a letter,
  `.` or a parenthesis.
- A pass and an exchange score `+0`. Any other score gets `bad-position`.
- An exchange needs at least seven tiles in the bag, and exchanges one to
  seven tiles. A count-only exchange (`-n`) must also fit the rack: n no
  larger than the tiles on the event line's rack.
- Every tile play's score is checked against the board, a phony's too
  (`H7 DI scores 3, recorded 5`), and so is every cumulative total (`GCG
  total 65 for A, the moves give 66`). Either gets `bad-position`, naming
  the line.

A play that is not a word in the lexicon is placed as recorded, with its
score, so phonies that stood replay correctly. Every turn becomes a position
before its move, with the mover's rack from the event line, and one more
position follows the last move.

**Turn numbers.** In NDJSON `position` and in `crab analyze --turn`, turn 1
is the position before the first move, and turn n + 1 is the position after
the last of n moves. A turn outside 1 … n + 1 gets `bad-position`.

[gcg]: https://www.poslfit.com/scrabble/gcg/

## Moves

**SIU notation** is what every Crab protocol writes and what `only`, `also`
and `moves` read. It is SIU 0.3 §2, the same as CGP's `lm`:

| Move | Form | Example |
| --- | --- | --- |
| Tile play | `<coord>.<tiles>` | `8D.RETAINS`, `H7.b(I)T`, `8G.S(CAT)TER` |
| Exchange | `ex.<tiles>`, or `ex.<n>` | `ex.QUU`, `ex.?EI`, `ex.4` |
| Pass | `pass` | |
| Challenged off | `phony.<coord>.<tiles>` | `phony.8D.(RETAINS)EL` |

Coordinates: rows are numbered 1–15 and columns lettered A–O. Number first is
horizontal (`8D`) and letter first is vertical (`H7`). Tiles already on the
board are written in parentheses, and consecutive ones share a pair. A
blank is the lowercase letter it stands for, and a blank exchanged is `?`.
The through-tile rules of [GCG validation](#gcg) apply to every move Crab
reads, in `only`, `also`, `moves` and CGP's `lm`; a move that breaks them gets
`bad-move` (or, in `lm`, is dropped with `ignored lm`).
In `only`, `also` and `moves` Crab reads only this form: unmarked through
tiles, `.` placeholders and `exch.` get `bad-move`. CGP's `lm` also takes
unmarked through tiles, worked out from the score ([CGP](#cgp)). Crab writes
uppercase column letters and reads either case.

Moves to search and moves of a history are not the same set. `only` and
`also` take moves the mover can make: a tile play, `ex.<tiles>` or `pass`.
`ex.<n>` and `phony.` describe a turn already played, so they are history
forms, read in SIU `moves` and CGP's `lm`; in `only` or `also` they get
`bad-move`. A move in SIU `moves` may carry suffixes:

| Form | Meaning |
| --- | --- |
| `<coord>.<tiles>.<rack>` | The mover's rack before the play |
| `<coord>.<tiles>.<rack>.<points>` | Challenge points the play earned (the rack may be empty: `8D.RETAINS..5`) |
| `<coord>.<tiles>.<rack>.<points>.1` | The opponent lost their turn to a challenge (`0` or empty: no) |
| `ex.<tiles>.<rack>` | The mover's rack before the exchange |

**GCG notation** (NDJSON's `gcg` field, the REPL): `8D RETAINS`,
`H7 bIT`, `-QUU` for an exchange and `-` for a pass.

## Lexica

Crab reads `.kwg` word graphs and `.klv2` leave files, the formats of wolges that Macondo
and MAGPIE also use. It fetches the published lists by itself ([cli.md](cli.md#word-lists)). The lexicon code is the file
stem: `NWL23.kwg` gives `NWL23`. Codes are case-insensitive, ASCII letters,
digits, `_` and `-`.
