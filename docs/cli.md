# Command-line guide

Start `crab` with nothing after it and you get the [console](#the-console), where you
play and analyse. Every other command on this page is one line in a terminal: it does
one thing and stops.

Words such as *equity*, *leave* and *world* are explained in
[architecture.md](architecture.md). Programs that start Crab find the exact protocols in
[api/README.md](api/README.md).

## Typing a command

Open a terminal in the folder with Crab:

- **Windows:** open the folder, click in the address bar, type `cmd` and press Enter.
- **Mac:** right-click the folder and choose **New Terminal at Folder**.
- **Linux:** most file managers have **Open in Terminal** in the right-click menu.

This page writes `crab`. What you type depends on the terminal:

| Terminal | Type |
| --- | --- |
| Windows Command Prompt | `crab` |
| Windows PowerShell | `.\crab` |
| Mac and Linux | `./crab` |

Put double quotes around anything with spaces, commas or a `?`, such as a position or a
rack with a blank. The examples do that, and work in all three. If you keep Crab in a
folder on your `PATH`, plain `crab` works everywhere.

## All commands

| Command | What it does |
| --- | --- |
| `crab` | Opens the [console](#the-console): play, load and analyse games |
| **Look at a position** | |
| [`crab gen`](#crab-gen) | The best moves by score and leave, at once |
| [`crab sim`](#crab-sim) | Studies a position: win chance and spread of the best moves |
| [`crab endgame`](#crab-endgame) | Solves a position with an empty bag |
| [`crab peg`](#crab-peg) | One to seven tiles in the bag |
| [`crab infer`](#crab-infer) | What the opponent's last move says about their tiles |
| [`crab show`](#crab-show) | Draws the board, or lists a game's turns |
| [`crab analyze`](#crab-analyze) | As `sim`, with the options of Crab 0.1.0 |
| **Whole games** | |
| [`crab review`](#crab-review) | Goes through a game: the best moves, what each played move cost, a summary |
| [`crab play`](#crab-play) | A new game in the console, or Crab's move in a position |
| [`crab selfplay`](#crab-selfplay) | Crab against itself, saved as game files |
| **Words** | |
| [`crab check`](#crab-check) | Is each of these a word? |
| [`crab anagram`](#crab-anagram) | The words in these tiles |
| **Word lists and set-up** | |
| [`crab fetch`, `lexica`, `import`, `leaves`](#word-lists) | Get, show or make word lists |
| [`crab doctor`](#crab-doctor) | What is installed, what is missing, and what repairs it |
| [`crab setup gpu`](#crab-setup-gpu) | Fetches NVIDIA's libraries for the GPU engine |
| [`crab bench`](#crab-bench) | A speed test |
| **For other programs** | |
| [`crab siu`](#crab-siu), [`crab json`](#crab-json), [`crab bot`](#crab-bot) | Three protocols on standard input and output |

`crab help` prints this list, and `crab help review` explains one command.
`crab --version` prints the version.

### How to name a position

`gen`, `sim`, `endgame`, `peg`, `infer`, `show` and `play` take a position in one of these
ways:

- **A CGP**, in quotes. It is one line with the board, the racks with the player to move
  first, the scores, and the number of turns in a row that scored nothing.
  [api/formats.md](api/formats.md) has the rules. `cgp` in the console writes one for you.
- **A game file and a turn**: `game.gcg --turn 12` is the position before turn 12.
- **A game on Woogles and a turn**: `https://woogles.io/game/ID --turn 12`.
- **`-`** reads either of the first two from standard input.

With any of them, `--rack TILES` gives the tiles of the player to move when the game does
not record them, and `--opp-known TILES` says [what you know of the other
rack](#pinning-the-opponents-tiles).

For a game from cross-tables.com, click **Download .gcg** on its page and give Crab the
file.

Times are written `10s`, `1m` or `5000` (milliseconds). `--json` prints JSON lines in place of
tables, for scripts. `--lexicon NAME` chooses the word list, and here it wins over the one that
a position names.

### `crab gen`

Lists the best moves by equity, which is the score plus the value of the tiles you keep. There
is no search, so it answers at once. `--top N` sets how many (15).

```sh
crab gen "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0" --top 5
```

### `crab sim`

Studies a position. It plays the best moves out in many sampled worlds and compares them. Give
the opponent's last move with a position (`-lm`), or load the game: Crab guesses their tiles from
it, and without it deals them at random and says so under the table.

```sh
crab sim "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINQT?/ 0/0 0" --movetime 5s
```

```text
sim level 1 whole games, node cap 3000  5.0s  13415 rollouts
  #  move                 score leave      win%    ±se   spread    ±se   worlds  proof
  1  H4 QuINATE             100           83.65   1.75    72.42   2.28     1563  71% of 388
  2  8D QuINATE             100           83.34   0.72    73.35   2.27     1561  70% of 386
  3  H6 QuINATE              82           77.17   1.03    52.95   1.83     1227  79% of 52
```

The first line says how far the search has gone: how many moves it looked at, how long its
lines are, and how many replies it tried in them on how many deals of the unseen tiles. All of
that grows for as long as it runs.

`win%` is the chance to win after the move, and `spread` the expected margin at the end of the
game. The `±se` after each is its error. When two moves differ by less than that, the search
cannot tell them apart yet. `leave` is what stays on your rack. `proof` says how many
endgames Crab solved for the move, and what part of them is proved. `win exact` means that the
`win%` is proved for every way the hidden tiles can lie, with the `spread` still an estimate.
`exact` means that the `spread` is solved too.

| Option | Default | Meaning |
| --- | --- | --- |
| `--movetime TIME` | `10s` | How long to search |
| `--infinite` | | Search until you press Ctrl-C, then show the result |
| `--worlds N` | | Stop when the best move has been tried in this many worlds |
| `--top N` | `5` | How many moves to show |
| `--moves M,M` | | Compare only these moves, such as `--moves "8D.WORD,ex.ABC"` |
| `--also M,M` | | Add these moves to Crab's own list |
| `--progress` | | Show the table every second |
| `--plies N`, `--width N`, `--seed N` | | How many moves ahead to play, how many moves to start with, and the start of the random numbers |

### `crab endgame`

Solves a position with an empty bag. It ends when the result is proved, or after 30 seconds
(`--movetime`). `--top` and `--moves` work as in `sim`.

```sh
crab endgame "JUN2OILED1B3/1PARENTAL2R3/4I3KORAI2/4G2V3W3/4H2E3N3/EIGHTEEN7/4V1DUCI5/GLAMOR1E2T4/1I2S2STEROID1/1FA7U1FAN/1ED7S4/1WO7T4/MAZELtOv1OY4/AYE6N5/X7TORQUES ABP/ 384/405 0" --top 4
```

```text
  #  move                 score leave      win%    ±se   spread    ±se   worlds  proof
  1  C1 NAB                  10 AP       100.00   0.00     1.00   0.00        1  exact
     line: 12K.(T)IC 6J.PA
  2  C1 NAP                  10 AB       100.00   0.00     1.00   0.00        1  exact
  3  O12 BAPS                11           50.00   0.00     0.00   0.00        1  exact
  4  6J BA                   20 P          0.00   0.00    -1.00   0.00        1  exact
every legal move solved exactly: the first is the best move
```

This player is 21 points behind and still wins by one, but not with the highest score.

### `crab peg`

For one to seven tiles in the bag. It counts for each move how many of the possible draws win.
`--outcomes` shows the result of the best move for each tile you may draw. It stops when it is
done, or after 30 seconds (`--movetime`). `--top` (10), `--moves` and `--also` work as in `sim`.
With five to seven tiles in the bag, the opponent's last move helps to choose the moves that are
compared, but the comparison itself takes every rack as equally likely.

```sh
crab peg "11QUID/11U3/8JIAOS2/POGEY2C3T3/4ASTHENIA1T1/RYU4U5W1/1ODEA1ARF4I1/1MOLDABLE2V1N1/7sHOOING1/9Z1L1EL/9O1E2I/FAKER2M1N1R2T/3WEBPAGEs3T/7R6E/7C6N DEENORS/ 361/402 0" --top 4
```

```text
1 in the bag, 8 of 8 orders of the unseen tiles  17.4 s
  #  move                 score    win%      wins   draws   losses  proved
  1  15F ENCODERS            62   87.50         7       0        1  100%
  2  15F NECROSED            62   87.50         7       0        1  100%
  3  15F SECONDER            62   87.50         7       0        1  100%
  4  D3 OE                    2   12.50         1       0        7  75%
```

### `crab infer`

Shows what the opponent's last move says about the tiles they kept. A CGP must name that move
with `-lm`. A game file has it.

```sh
crab infer "15/12N2/11TO2/11EW2/9EME3/9GID3/7K1OX4/7O2E4/7JEER4/6TIRL5/15/15/15/15/15 AAEEQST/ 65/95 0 -lm M2.NOW 21" --top 8
```

It lists the most likely leaves, and the tiles that the move says most about: here the
opponent holds an N with a chance of 57%, where a random draw gives 27%.

### `crab show`

Draws a position. For a game file without `--turn` it lists the turns, so that you know which
number to give the other commands.

```sh
crab show "15/15/15/15/15/15/15/3RETINAS5/15/15/15/15/15/15/15 AEINRST/ 0/64 0"
```

### `crab analyze`

The analysis command of version 0.1.0, which `sim` has replaced. It is there for scripts, and
its options have not changed. A position needs the opponent's last move (`-lm`) here too: without
it Crab deals their tiles at random, and says so.

```sh
crab analyze --cgp "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0" --movetime 3000
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--cgp CGP` | | The position. Give this or `--gcg` |
| `--gcg FILE` | | A game file |
| `--turn N` | `1` | The turn in the game file. The first turn is 1 |
| `--movetime MS` | `10000`, or no limit with `--worlds` | Time in milliseconds |
| `--worlds N` | | Stop when the best move has been tried in this many worlds. They are worlds of the first level, unless you give `--max-level`. Not for an empty bag |
| `--multipv N` | `5` | Number of moves that the search tries to tell apart, and prints |
| `--show N` | as `--multipv` | Number of moves to print |
| `--width N` | `64`, or all moves at an empty bag | Number of moves to start with, by equity |
| `--moves LIST` | | Analyse only these moves, separated by commas, such as `"8D.WORD,ex.ABC"` |
| `--opp-kept`, `--opp-drawn`, `--opp-known` | | [What you know of the other rack](#pinning-the-opponents-tiles) |
| `--seed N` | `1` | Start of the random numbers |
| `--interval MS` | `1000` | Time between reports, from 50 to 60000. The first one comes as soon as there are worlds |
| `--max-level N` | | Do not look deeper than this level, `0` to `3`. At 1 to 4 tiles in the bag it chooses sampled worlds in place of the solver |
| `--json` | off | Print JSON lines in place of tables |

### `crab review`

Goes through a whole game. For each turn it shows Crab's best moves and what the played move
cost against the first of them. At the end it adds up each player's mistakes.

```sh
crab selfplay --seed 1 --out game.gcg
crab review game.gcg --movetime 2s
```

The first line only makes a game to look at. With a game of your own you need the second. A part of
the answer for another game:

```text
turn 5  Ann  EEFIISU  40-68, 68 in the bag
  played 10F FEUS 26
  win 33.6%, spread -52.9; it costs 5.2% and 10.1 points: a medium mistake
  1. 2I IF                  30  EEISU     38.8%   -42.7
  2. 2I EF                  30  EIISU     36.2%   -48.0
  3. 7F FIREE                9  EISU      36.0%   -48.7
...
summary
  player  turns  best move  small  medium  large  cost a turn
  Ann        12          2      0       1      0  1.1% and 0.6 points
biggest mistakes
  turn 5   Ann     10F FEUS, best 2I IF 30: 5.2% and 10.1 points
every word is valid in NWL23
```

The game is a GCG file, a game on Woogles (`crab review https://woogles.io/game/ID`), or `-` for
standard input. Woogles, Macondo, Quackle and cross-tables.com all write GCG files.

The cost is in two numbers: the win chance that the move gave away, and the points it gave away in
the expected final margin. A small mistake costs 1% or more, a medium one 4%, a large one 10%.
**Too close to call** means that the difference is smaller than the error of the search. More time a
turn makes that error smaller.

| Option | Default | Meaning |
| --- | --- | --- |
| `--movetime TIME` | `5s` | Time for each turn. A game of 25 turns takes about two minutes |
| `--player NAME` | both | Only this player's turns. `1` or `2` is who went first or second |
| `--from N`, `--to N` | | Only these turns |
| `--top N` | `3` | How many of the best moves to show |

Ctrl-C ends the review with the summary of the turns done, and exit code 130.

### `crab play`

`crab play` opens the console with a new game. What you can type after `new` you can also give
here:

```sh
crab play first time 2s
```

With a position it prints the move that Crab would play in a game, and stops:

```sh
crab play "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINQT?/ 0/0 0" --movetime 2s
```

`--movetime TIME` is the time for the move (5 seconds). `--time 5m --inc 10s` gives Crab a game
clock in its place: what is left on it, and what each move adds.

### `crab selfplay`

Lets Crab play against itself and saves each game as a GCG file.

```sh
crab selfplay --seed 1 --out game.gcg
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--games N` | `1` | How many games |
| `--movetime TIME` | `1s` | Time for each move |
| `--seed N` | from the clock | The order of the tiles in the first game. The next game has N+1 |
| `--out PATH` | this folder | A `.gcg` file for one game, or a folder |
| `--engine`, `--vs` | `best` | Who plays first and second in the first game, `best`, `v2` or `hybrid`. They take turns |

### `crab check`

Says for each word if it is in the word list.

```sh
crab check QI ZA ZYX
```

```text
QI   valid in NWL23
ZA   valid in NWL23
ZYX  not valid in NWL23
```

The exit code is 0 when all are valid and 5 when one is not.

### `crab anagram`

Finds the words in up to 15 tiles, with `?` for a blank. The letter of a blank is small in the
answer. `--shorter` adds words that do not use every tile.

```sh
crab anagram "AEINST?"
```

## The console

The console is a whole Scrabble program in one window. Double-click the program or start `crab`
without a command. `crab play` starts it with a new game. `crab game.gcg`, or a GCG file dropped on the program, opens that game. `help` shows
five things to try, and `help NAME` explains one command.

To play, type the square and the word: `8D WORD` goes across from row 8, column D, `D8 WORD`
down from the same square. `8D.WORD`, `WORD 8D` and small letters work too. `ex ABC` exchanges
tiles and `pass` passes. A small letter in a word of capitals is a blank. If you hold a blank
and lack a letter, Crab uses the blank by itself.

### Commands

| Command | Also | What it does |
| --- | --- | --- |
| `new [first\|second\|random]` | `play` on an empty board | A game against Crab. `time 2s` is its time for a move (5 s), `clock 25m` or `clock 5m+10s` gives both players a clock, `rule double` sets the challenge rule, `name N` your name, `lexicon L` the word list |
| `new hand [NAME NAME]` | | A game that you enter for both sides. The first name starts |
| `rack TILES` | `r` | The tiles of the player to move, in a game entered by hand or in a position. `rack +ABC` adds to those that player kept |
| `hint [T] [N]` | | The `N` best moves (3) after `T` (3 s), with what they keep and how often they win |
| `undo` | `takeback` | Take back your last move and Crab's answer, or one turn of a game entered by hand |
| `challenge` | | Take the last play off if a word is not on the list. If all are good, the rule says what it costs |
| `resign` | `giveup` | Give up the game |
| `sheet` | `history`, `moves` | Every turn with rack, play and score. Crab's tiles stay hidden until the game is over |
| `save [FILE]` | | Write the game as GCG, or a position as CGP |
| `load GAME` | `open` | Open a GCG file or a woogles.io address. A game against Crab that was not over goes on |
| `commit MOVE\|N` | `add` | Play a move, or number `N` of the last `gen`, `sim`, `hint` or `play` |
| `goto N\|start\|end`, `next`, `prev` | `turn N`, `n`, `p` | Step through the game. A move typed at an earlier turn of a loaded game starts a new line there |
| `show` | `s`, `board` | The board |
| `cgp [CGP]` | `position` | Set up a position, or write the one on the board |
| `gen [N]`, `sim [T]`, `infinite`, `endgame [T]`, `peg [T]` | `g`, `analyze` | List or study the moves |
| `play [T]` | `bot` | Crab's own move for this position, with its reason. The board stays as it is |
| `opp kept\|drawn\|known TILES`, `opp clear` | | [What you know of the other rack](#pinning-the-opponents-tiles) |
| `stop` | | End an analysis, or make Crab play its move now |
| `set` | `settings` | Show all settings |
| `lexicon NAME`, `engine best\|v2\|hybrid`, `threads N`, `time T`, `rule R`, `name N`, `color on\|off` | `set lexicon NAME` ... | Change one, at once |
| `set rackmodel M`, `set multipv N`, `set interval MS`, `set tlim S` | `-threads N`, `-tlim S` | Settings for `sim` |
| `check`, `anagram`, `infer`, `review`, `lexica`, `fetch`, `import`, `leaves`, `doctor`, `setup gpu` | | The same as the [commands](#all-commands) of `crab` |
| `ready` | `isready` | Load everything now |
| `quit` | `exit`, `q` | Leave. Crab asks once if the game is not saved |

### Challenges and the end of a game

Challenge rules: `void` (only words on the list can be played; the default against Crab),
`single` (a wrong challenge costs nothing), `double` (it costs the turn; the default for games
entered by hand), `5` and `10` (it gives the other player points). With any rule but `void`,
Crab challenges every word of yours that is not on the list.

The end of a game is added up as in tournaments: the player who goes out gets twice the tiles
left on the other rack, six turns in a row without points cost both players the tiles they
hold, and each minute over the clock costs ten points.

### Files

`save` writes GCG in UTF-8 with `#lexicon`, a dot for each tile that was on the
board, `(challenge)` and `--` for challenges, and the points at the end. A game against Crab
that is not over has both racks in it (`#rack1`, `#rack2`) and a `#note` from which Crab goes
on; the tiles still in the bag are shuffled again. An exchange of tiles that nobody saw is
written as a number (`-3`), as the format says. Some programs refuse that without a rack.

### Colours and scripts

In a terminal the board has colours if the window can show them (`color off`, or `NO_COLOR=1`
in the environment, turns them off) and errors are plain sentences. When the commands come
from a file or another program there are no prompts and no colours, the board has the layout
of 0.1.0 with its CGP below it, an error starts with `error:` and its code, and each `sim`
with a limit, `hint`, `play` and move of Crab's finishes before the next line is read.

## Options that every command takes

These also work for the console, `siu`, `json` and `bot`. Crab checks them before it reads or
fetches anything.

| Option | Values and default | Meaning |
| --- | --- | --- |
| `--lexicon NAME` | `NWL23` | The [word list](#word-lists). For `analyze`, `siu`, `json` and `bot`, the list that a position names goes first |
| `--threads N` | `1` to `256`. Default: one a core, or all cores but one on processors that run one thread a core. At most 64 by itself | Threads for the search |
| `--engine ENGINE` | `best` (default; `v2` in `crab json`), `v2` or `hybrid` | The [CPU engine or the GPU engine](#the-two-engines). `best` takes the best one this computer can run. The full names `crab-deep-v2` and `crab-deep-hybrid` work too |
| `--rack-model MODEL` | `bayesian[:T]` (default, T = 3), `racknet`, `uniform` | How Crab [guesses the opponent's tiles](#opponent-rack-models---rack-model) |
| `--data DIR` | One or more folders, separated by `;`, in quotes | Look for word lists [here first](#where-crab-looks-for-word-lists) |
| `--weights FILE` | `crab-net-v1.bin`, which Crab downloads | Another CrabNet file for the GPU engine. Crab does not check it against the published hash |

## Word lists

**Crab contains no NWL and no CSW.** Those lists have owners, and Crab's license does not
cover them. The first time you need one, your own computer fetches it from woogles.io,
where Woogles publishes these files for its site and for Macondo. Crab then prints the
name, the size, the address and the owner. It checks the SHA-256 of what arrives, keeps the
list and does not ask again. So the first start needs the internet once, and after that Crab works
offline.

| Name | What it is | Whose it is |
| --- | --- | --- |
| `NWL23` (the default), `NWL20`, `NWL18` | The tournament lists of North America | NASPA, the North American Word Game Players Association |
| `CSW24`, `CSW21`, `CSW19` | Collins Scrabble Words, used in most of the world outside North America | Collins, an imprint of HarperCollins Publishers. WESPA publishes it for tournaments |
| `ECWL` | Common English Lexicon, a shorter list | Fj00, its author |

Use another list with `--lexicon CSW24`, or `lexicon CSW24` in the console. Crab fetches it
if it is not there. When a position or a game file names a list, Crab uses that one, unless you
give `--lexicon`.

NWL23 is the list that Crab knows best. The formula that turns scores into win chances was
fitted on NWL23 games, and both networks learned from NWL23 games only. Take win chances
with other lists as rough.

### `crab fetch`

Fetches word lists now, so that you have them before you are without a network.

```sh
crab fetch CSW24
```

Without a name it fetches NWL23. You can give several names. `--again` fetches a list anew
that is already there. `crab fetch crab-net racknet` fetches the two [network
files](#network-files).

### `crab lexica`

Shows the word lists on this computer, where each is, and which ones Crab can fetch.

```sh
crab lexica
```

### `crab import`

Makes a word list of your own from a text file with one word on each line. Upper or lower
case, empty lines and a definition after the word are all fine.

```sh
crab import words.txt --name CLUB
crab --lexicon CLUB
```

Without `--name`, the list gets the name of the file. It cannot have the name of a
published list.

### `crab leaves`

Works out leave values for your own word list. They say what the tiles you keep after a move are
worth. Crab plays fast games against itself for five minutes, or as many as you give, from 1 to
10.

```sh
crab leaves CLUB --minutes 5
```

Until you do this, Crab plays your list with general leave values. The published lists
come with values of their own.

### Where Crab looks for word lists

You need this only if you already have word lists and want Crab to use them. For each list
Crab needs a word graph (`NWL23.kwg`) and a table of leave values (`NWL23.klv2`), which says
what the tiles you keep are worth. It takes the first place that has both:

1. The folder in `--data DIR`. Several folders are separated by `;`
2. The two files in the environment variables `CRAB_KWG` and `CRAB_KLV`. Set both. Each file
   must have the name of the list, such as `NWL23.kwg` and `NWL23.klv2`
3. The folder in the environment variable `CRAB_DATA`
4. The folder in Crab's config file, on a line `data = "FOLDER"`:
   - Windows: `%APPDATA%\crab\config.toml`
   - macOS: `~/Library/Application Support/crab/config.toml`
   - Linux: `$XDG_CONFIG_HOME/crab/config.toml` or `~/.config/crab/config.toml`
5. The folder `data` beside the program, then `data` in the current folder
6. Crab's own folder, where everything goes that it fetches, imports or makes:
   - Windows: `%LOCALAPPDATA%\crab\lexica`
   - macOS: `~/Library/Application Support/crab/lexica`
   - Linux: `$XDG_DATA_HOME/crab/lexica` or `~/.local/share/crab/lexica`
7. The data folder of Macondo or of MAGPIE, if you happen to have one

If no place has the list, Crab fetches it. If only the word graph is there, Crab uses
general leave values and says so.

In Crab's own folder the files lie side by side. In every other folder Crab looks for
`lexica/gaddag/NWL23.kwg` or `lexica/NWL23.kwg`, and for `lexica/NWL23.klv2`,
`lexica/gaddag/NWL23.klv2` or `strategy/NWL23/leaves.klv2`.

| Environment variable | What it does |
| --- | --- |
| `CRAB_LEXICA_DIR` | Another place for Crab's own folder |
| `CRAB_LEXICON_URL` | Another address with the same files (`https://` or `file://`) |
| `CRAB_OFFLINE=1` | Crab fetches nothing |

If a list cannot be fetched, Crab says why, with the error `data-not-found`. It never uses another
list than the one asked for. For a computer that is never online, download the two files of the
list with a browser on another one, from the address in that message, and put them in Crab's own
folder.

To fetch, Crab uses `curl` or `wget`, else PowerShell on Windows and Python 3 on other
systems. Every desktop system has one of them. On a very bare Linux, `sudo apt install curl`
helps.

## The two engines

Unless you name an engine, Crab takes the best one this computer can run: the GPU engine when this is
a `-cuda` build and the graphics card, NVIDIA's libraries and the network file are there, and else the
CPU engine. For any word list but NWL23 it is always the CPU engine, because the network of the GPU
engine was never measured on another one; name `hybrid` to use it there all the same. Crab only
looks, and fetches nothing for it. One line on stderr says which engine it took:

```text
crab: the engine is crab-deep-v2, on the processor. The GPU engine is stronger, but its network file is not here: run `crab setup gpu`
```

An engine that you name always wins: `--engine v2` or `--engine hybrid`, `engine v2` in the console,
`X-Crab-Engine` in SIU, `"engine"` in JSON. A program that wants what Crab did up to 0.2.2 names
`crab-deep-v2`. `crab json` plays `crab-deep-v2` unless the program asks for `best`: its protocol
[promises that](api/ndjson.md#6-compatibility-rules).

The GPU engine needs five to fifteen seconds to load. If you did not name it, a session does not
wait for it: the CPU engine plays the turns that begin before it is there. In SIU and JSON every
answer says which engine worked it out, and one notice says when the GPU engine takes over, or that
it could not be loaded. A game in the console does not say it. `crab bot` cannot say so in its
replies, so it waits, for the word list that it starts with.

A single command (`analyze`, `sim`, `play`, `selfplay`, `review`) waits for the GPU engine before its
clock starts. `endgame`, `peg`, and an analysis that the CPU engine does in any case do not wait:
with fewer than 8 tiles in the bag, with `--plies` or `--max-level`, or in less than 0.4 seconds. A
script that starts Crab many times names `--engine v2`.

### `v2` or `crab-deep-v2`

This engine runs on the CPU.

When it plays a game turn (a game in the console, `play`, `bot`, `go auto` in SIU, `play` in JSON), it
drops weak moves on the way and stops when its time ends or one move is clearly
best.

When it analyses (`sim`, `analyze`, `review`, `go sim` in SIU, `go` in JSON), it keeps every
move in the list. It starts with the 64 moves with the highest equity, or all
moves when the bag is empty, and compares them in the same sampled worlds. The
longer it runs, the smaller the errors get. The error covers chance and only part of
what a longer run may still change. How deep it looks depends on the tiles in the bag:

- **15 or more:** six plies first, with the best static move for both players. Then
  it measures what better play changes, step by step: the game played to its
  end, searched replies, solved endgames. The worlds of all levels count toward
  one value, so a longer run builds on a shorter one. The list also grows from 64
  moves to every legal move, unless you give a width or a list of moves.
- **5 to 14:** the search that a turn uses at 5 to 7, without its deadline. Every
  line is played to the end of the game. With time, replies are searched and
  endgames solved.
- **1 to 4:** a solver compares every legal move against every rack that the
  opponent can have. It stops by itself when the best move is proved. If every other
  move is proved lost, it first solves the draws from which the last one could still win,
  until one is not lost. That last step has no limit, so an analysis without a time limit
  can go on for minutes there. Until it is over, Crab does not call the move proved. Now and
  then the search cannot settle those draws at all. It then ends with `unsettled` as the
  reason: the move is the best, but how much it saves is an estimate.
- **0:** an exact solver finds the best move first and then solves every other legal move, deeper
  in each round. Crab marks a value as exact only when its search finished. `no better` marks a
  move that is proved no better than the first while its own value is still an estimate.

### `hybrid` or `crab-deep-hybrid`

This engine needs an NVIDIA graphics card. [The GPU engine](#the-gpu-engine) says how to set it
up. It uses CrabNet to judge positions at the end of each
rollout, together with `crab-deep-v2`'s own rollouts and win formula. In a game,
`crab-deep-v2`'s search plays its turns at 7 or fewer tiles in the bag, and
whenever a turn is too short for the network on this machine. The trace then says
`search=deep`, with `handed-over=short` at 8 or more tiles.

At 8 or more tiles in the bag, the trace of either engine's turn gives the `value` of the
move that was played, that of the `second` best, and the standard error of the difference
(`gap-se`), all in match points. At 15 or more, the GPU engine adds what each judge made of
the move (`net-value`, `cpu-value`), how much the network counted (`net-part`) and in how
many worlds the CPU had seen it (`cpu-worlds`). `deeper-worlds` counts the better worlds that
the last few moves got.

When it analyses with 8 or more tiles in the bag, the CPU analysis opens and
answers while the network loads. If Crab chose the engine itself, an analysis with a number of
worlds or a threshold that begins during the load is the CPU's alone. Then one search with the network goes on until
its time, `stop`, a number of worlds or a threshold ends it. Its figures mean the
same as those of the CPU analysis, and it takes a list of moves, a width and the
opponent's known tiles too. The output names the search:
`x-crab-search=crab-deep-hybrid` in SIU, `"search"` in JSON, and a line
`searched by` in the tables.

The network's own lines are not counted ply by ply. The mean score and the share of bingos at
each ply, and SIU's heat map and other tables, come from simulations that the CPU runs beside it.

These requests run on the CPU analysis instead: a time under 400 ms, `--plies` and
`--max-level`. In SIU, Crab then says `info string ignored X-Crab-Engine`. SIU's `depth` does not:
the GPU engine looks as far ahead as it needs, and `depth` says how many plies the figures go.
The expected spread is therefore that of the engine's own simulations, whatever `depth` says.

## Opponent rack models (`--rack-model`)

Crab does not know the opponent's tiles, so it draws them at random many times.
This option chooses how. The models other than `uniform` use the opponent's
last move, which Crab reads from a GCG file, from `-lm` in a CGP, or from the
moves that Macondo sends.

| Value | What it does |
| --- | --- |
| `uniform` | Every unseen tile is equally likely |
| `racknet` | RackNet draws the tiles that the opponent kept. One world in twenty is an ordinary random draw, in case RackNet is wrong |
| `bayesian` or `bayesian:T` (default) | Draws in the same way, corrects for that one in twenty, and gives more weight to racks for which the opponent's move was a good one. How strict it is, is fitted for each size of the bag to recorded games. The default `T`, 3, leaves that as it is. A lower number is stricter, and 6 trusts the move half as much |

RackNet learned from NWL23 games. It reads the leave values of the word list you use, so it works
with other lists too. How good its guesses are there, nobody has measured:

| Word lists | RackNet v2 file | `crab` uses | Match commands of `crab-arena` |
| --- | --- | --- | --- |
| NWL23, as Crab downloads it or from Macondo or MAGPIE | found | RackNet v2 | run |
| The same | not found | RackNet v1, a small model inside `crab` | stop with exit code `4`, unless you pass `--allow-racknet-v1` or `--allow-cpu-fallback` |
| Any other, such as CSW24 or your own list | found | RackNet v2 | run |
| The same | not found | equally likely tiles, in place of RackNet | stop with exit code 4, unless you pass `--allow-racknet-v1` or `--allow-cpu-fallback` |

Without the file Crab prints one of these lines on stderr, once. Neither
is an error:

- `crab: the RackNet file is not here; the smaller RackNet inside crab guesses the opponent's tiles`
- `crab: the RackNet file is not here, and the smaller RackNet inside crab knows only NWL23; crab guesses the opponent's tiles from their last move alone`

With another word list and no RackNet file, `bayesian` starts from racks that are all equally
likely, and an exchange tells it nothing. `racknet` then deals random racks.

### How `bayesian` works

The search starts at once and two other threads weigh the racks while it runs.
For each rack, Crab compares the opponent's move with the best move that the
rack allowed. After a number of different racks it reuses those it has: 256 on a
short turn, up to 8,192 on a turn of 16 seconds. The weights count for a part and
RackNet for the rest: nearly all in the first turns, 30% at 1 to 4 tiles. The
weights count in every average that Crab reports. They are flattened when a few racks
would otherwise decide everything. An exchange or a pass gives no weights, so
then the racks come from RackNet alone.

### Pinning the opponent's tiles

You can tell Crab about tiles you know. Write them as letters, with `?` for a
blank.

| Tiles | In a terminal | Console | JSON `position` | SIU |
| --- | --- | --- | --- | --- |
| Kept through their last move | `--opp-kept TILES` | `opp kept TILES` | `"opp_rack":{"kept":"..."}` | `setoption name X-Crab-Opp-Kept value TILES` |
| Drawn after their last move | `--opp-drawn TILES` | `opp drawn TILES` | `"opp_rack":{"drawn":"..."}` | `setoption name X-Crab-Opp-Drawn value TILES` |
| On the rack, either way | `--opp-known TILES` | `opp known TILES` | `"opp_rack":{"known":"..."}` | `setoption name X-Crab-Opp-Known value TILES` |

- Crab deals these tiles in every world and guesses the rest with the same rack
  model.
- They count for the current position only. A new position clears them, and so
  does `opp clear` in the console. Tiles in the opponent's rack field of a CGP
  count as known.
- Crab refuses tiles that are impossible, such as more tiles kept than the
  opponent can have kept, with `bad-position opponent-pins: <reason>`. A
  spelling error in an `--opp-` option gives exit code `2`.
- If Crab cannot read a last move, kept and drawn tiles count as known. When
  the bag is empty the opponent has every unseen tile, and these options do
  nothing.
- With known tiles, game turns also use the CPU analysis. `crab bot` is the
  exception and plays as usual.
- SIU answers with `info string x-crab-opp-rack ...`, and the console prints
  `Opp rack: ...`. In JSON, `opp_rack` and `opp_rack_summary` show what Crab
  used, and `rack_approximate` says whether the guess is an approximation.

## The GPU engine

`crab-deep-hybrid` is a second engine, with a neural network. It needs an NVIDIA graphics
card, a `-cuda` zip, and three NVIDIA libraries that `crab setup gpu` fetches. Once they are there,
Crab plays with it by itself.

### `crab setup best`

Gets everything for Crab's best play on this computer: NWL23, RackNet, and, with an NVIDIA card and
the `-cuda` zip, NVIDIA's libraries and both CrabNets, as `crab setup gpu` does. Then it says which
engine and how many threads Crab will use, and how another program starts it.

```sh
crab setup best
```

There is nothing to set after that: Crab takes the best engine and a thread for each core by itself.
`--yes` accepts NVIDIA's terms without a question. On a computer with an NVIDIA card, the version of
Crab without the GPU engine fetches nothing and says which zip to get.

### `crab setup gpu`

Fetches NVIDIA's libraries NVRTC, cuBLAS and cuDNN from NVIDIA's own packages on PyPI. It needs
the `-cuda` zip: the other versions of Crab say where to get that one.

```sh
crab setup gpu
```

It first shows what it will fetch, how much that is and NVIDIA's terms, and asks. It is a
download of 942 MB, and 1.4 GB on disk. CrabNet, the engine's own network, comes with it (18 MB),
and so does the second network that long analyses use (18 MB).
Crab checks every file, tests the engine on your card, and says whether it works. If the download
stops, run the command again and it goes on where it was.

| Option | Meaning |
| --- | --- |
| `--yes` | Accept NVIDIA's terms without a question, for scripts |
| `--from DIR` | Take the packages from a folder, for a computer without a network |

The graphics driver is the one thing Crab does not fetch. It must be version 560 or newer:
[nvidia.com/drivers](https://www.nvidia.com/drivers). The libraries go to
`%LOCALAPPDATA%\crab\gpu` on Windows and `~/.local/share/crab/gpu` on Linux.
`CRAB_GPU_DIR` names another folder. Nothing else on your computer changes.

### `crab setup macondo`

Configures [Macondo 1.0](https://github.com/domino14/macondo) (desktop app and shell) to use
Crab as its engine by setting `zig-engine` in Macondo's `config.yaml` while leaving every
other setting untouched.

```sh
crab setup macondo          # the best engine this computer runs
crab setup macondo --cpu    # always the CPU engine (crab-deep-v2)
crab setup macondo --gpu    # always the GPU engine (crab-deep-hybrid)
crab setup macondo --status # show which engine Macondo is configured to use
crab setup macondo --undo   # switch Macondo back to its own built-in engine
```

| Option | Meaning |
| --- | --- |
| `--cpu`, `--gpu`, `--engine best\|v2\|hybrid` | Always use Crab's CPU or GPU engine, with a small launcher script in Crab's data folder. `--gpu` requires a `-cuda` build. The default, `best`, takes the best one |
| `--rack-model MODEL` | Override the opponent rack model (`bayesian[:T]`, `racknet`, `uniform`) |
| `--undo` | Remove `zig-engine` from Macondo's `config.yaml` and delete Crab's launcher script |
| `--status` | Print Macondo's config path and currently configured engine |
| `--config FILE` | Edit a specific `config.yaml` instead of Macondo's default location |

The same commands work inside the console as `setup macondo`, `setup macondo gpu`,
`setup macondo status`, and `setup macondo undo`.

### `crab doctor`

Shows what Crab has and what it misses: the word lists, the networks, the graphics card and
its libraries, Macondo 1.0 wiring (when Macondo is installed), the folders it writes to, and
the addresses it fetches from. A line with `FIX` ends with the command that repairs it.

```sh
crab doctor
```

`--json` prints the same as one JSON object. The exit code is 0 when nothing is wrong, and 1
when there is something to repair.

### CUDA runtime libraries

You need this only if you do not want to use `crab setup gpu`. The GPU engine also takes
these libraries when they are already on your computer:

| Library | Windows | Linux |
| --- | --- | --- |
| CUDA driver, with the graphics driver 560 or newer | `nvcuda.dll` | `libcuda.so.1` |
| NVRTC, from CUDA 12 | `nvrtc64_120_0.dll`, `nvrtc-builtins64_12*.dll` | `libnvrtc.so.12`, `libnvrtc-builtins.so.12.*` |
| cuBLAS, from CUDA 12 | `cublas64_12.dll`, `cublasLt64_12.dll` | `libcublas.so.12`, `libcublasLt.so.12` |
| cuDNN 9 for CUDA 12, 9.10 or a later 9 | `cudnn*64_9.dll` | `libcudnn*.so.9` |

On Windows they must be beside `crab.exe` or in a folder on `PATH`. On Linux they must be on
`LD_LIBRARY_PATH` or in a folder that `ldconfig` knows, such as `/usr/local/cuda/lib64`. A
library beside `crab` is not found on Linux.

They come with NVIDIA's installers of the CUDA Toolkit 12 and cuDNN 9, with
`pip install nvidia-cuda-nvrtc-cu12 nvidia-cublas-cu12 nvidia-cudnn-cu12`, or on Debian and
Ubuntu from NVIDIA's CUDA repository with
`sudo apt install cuda-nvrtc-12-6 libcublas-12-6 libcudnn9-cuda-12`.

### Fallback behaviour

The CPU engine never touches the GPU. This is what `--engine hybrid` does when something is
missing:

- **No GPU, no CUDA library, or a zip without `-cuda`.** Crab prints one line on
  stderr and plays `crab-deep-v2` on the CPU:

  ```text
  crab: crab-deep-hybrid needs a CUDA GPU, but <reason>; playing crab-deep-v2 on the CPU instead
  ```

  The reason is one of these:
  - `this build has no CUDA support`
  - `no NVIDIA driver (nvcuda) was found`
  - `the NVIDIA driver supports CUDA <major>.<minor>, and 12.6 is needed`
  - `the CUDA driver did not start (<error>)`
  - `no CUDA device is visible`
  - `the NVRTC runtime library (nvrtc64_120_0) was not found`, or the same for
    cuBLAS or cuDNN 9. `crab setup gpu` fetches them

- **A GPU, but no CrabNet file.** The download failed, `CRAB_OFFLINE=1` stops
  it, or the file is damaged. Crab prints one line and plays `crab-deep-v2`:

  ```text
  crab: crab-deep-hybrid's weights are not available (<reason>); playing crab-deep-v2 on the CPU instead
  ```

- **The GPU stops working during a session**, for example after a driver reset
  or when the computer wakes up. `crab-deep-v2` finishes the turn in the time
  that is left and plays all later turns. Crab does not use the GPU again until
  you restart it. It prints once on stderr:

  ```text
  crab: the GPU search failed (<reason>); playing crab-deep-v2 on the CPU until Crab is restarted
  ```

  The first answer after the failure also says so: a line starting
  `info string x-crab-gpu-failed` in SIU, a `notice` in NDJSON, and
  `x-crab-gpu-failed` in the trace of a shell turn. `crab bot` replies carry
  only the move, so there stderr is the only sign.

- **How a program can see it.** Game turns in SIU carry
  `x-crab-fallback=no-cuda`, `x-crab-fallback=weights-unavailable`,
  `x-crab-fallback=gpu-failed` or, in the first seconds of a session,
  `x-crab-fallback=gpu-loading`, and JSON names the engine that played. An
  analysis in SIU does not always carry such a tag, but
  `x-crab-player=anytime-analysis` shows that it ran on the CPU.

Crab does not fall back in these cases:

- A file that you name with `--weights` or `CRAB_SPATIAL_LEAF_MODEL` cannot be
  read. Crab stops with exit code `4`.
- Such a file can be read but is no network that Crab can load, and you named the GPU engine. Crab
  reports `x-crab-weights-unavailable`. If you did not name the engine, the CPU engine goes on, and
  one line on stderr says so.
- A match of `crab-arena` loses its GPU. The match ends with an error.
  `--allow-cpu-fallback` only helps when there is no GPU at the start.

## Network files

The zip does not contain Crab's two networks. Crab fetches each one when it first
needs it, from the address in
[`crab_arena/weights.json`](../crab_arena/weights.json):

- `crab-racknet-v2.bin`, 0.9 MB. This is RackNet, which guesses what the opponent kept. Both
  engines use it;
- `crab-net-v1.bin`, 17.8 MB. This is CrabNet, the network of the GPU engine. It estimates who
  wins from a position.

It looks for a file in these places, in this order:

1. The file you name with `--weights` or `CRAB_SPATIAL_LEAF_MODEL` (CrabNet) or
   with `CRAB_RACKNET_MODEL` (RackNet). Crab does not check it against the
   published hash
2. The folder in `CRAB_WEIGHTS_DIR`, if you set it. Crab then does not use the
   cache folder in point 4
3. A `weights` folder beside `crab`
4. The cache folder:
   - Windows: `%LOCALAPPDATA%\crab\weights`
   - macOS: `~/Library/Caches/crab/weights`
   - Linux: `$XDG_CACHE_HOME/crab/weights` or `~/.cache/crab/weights`

If the file is not there, Crab downloads it, checks its length and SHA-256 hash, and saves it.
`crab fetch crab-net racknet` does that now. The messages about it go to stderr. If RackNet
cannot be had, a smaller RackNet inside `crab` takes its place.

A second CrabNet, `crab-net-2-v1.bin` (17.8 MB), is optional. Long analyses with the GPU engine
use it beside the first. `crab setup gpu` and `crab fetch crab-net-2` fetch it. If it is not there
and you named the GPU engine, Crab fetches it in the background during the first such analysis and
uses it from the next one on. You do not have to wait for it, and without it Crab goes on with one
network. An engine that Crab chose by itself fetches nothing.
`CRAB_SECOND_LEAF_MODEL` names another file for it.

| Environment variable | What it does |
| --- | --- |
| `CRAB_WEIGHTS_DIR` | Folder to look in and save to |
| `CRAB_WEIGHTS_URL` | Another address with the same files (`https://` or `file://`) |
| `CRAB_OFFLINE=1` | No downloads |
| `CRAB_SPATIAL_LEAF_MODEL` | Path of a CrabNet file |
| `CRAB_SECOND_LEAF_MODEL` | Path of a second CrabNet file, for long analyses |
| `CRAB_RACKNET_MODEL` | Path of a RackNet v2 file |

## For other programs

Programs can start Crab and talk to it on standard input and output.
[integrations.md](integrations.md) shows how to connect Macondo and others, and has a quick start
for the Python client.

### `crab siu`

SIU 0.3 on stdin and stdout, for programs that start an engine, such as Macondo. It supports `gen sim infer endgame peg auto stream stop seed top`, and
these options: `Threads`, `DataPath`, `EndgameHash`, `Lexicon`,
`LetterDistribution`, `FullRacks`, `X-Crab-RackModel`, `X-Crab-Engine`,
`X-Crab-Info`, `X-Crab-Interval`,
`X-Crab-Opp-Kept`, `X-Crab-Opp-Drawn` and `X-Crab-Opp-Known`. Crab answers
options and parameters that it does not use with `info string ignored ...`.

During a turn Crab sends its best move so far and its win chance about once a second. For a broadcast, start
it with `crab siu --live` (or `--live 500` for twice a second): every turn then also shows its best moves, its
guess of the opponent's tiles and the time each search took ([turn reports](api/siu.md#turn-reports)).

The clock of a search starts when the command arrives. Send `isready` after
`position` if you want everything loaded first. `go auto` also takes a game
clock, `x-crab-time <ms>` with `x-crab-inc <ms>`, and then decides itself how
long the turn takes. `go infer` reads the opponent's last leave from the rack
model. [api/siu.md](api/siu.md) describes every command, and
[integrations.md](integrations.md) the set-up in Macondo.

#### Over SIU

Without a limit, `go sim` runs until `stop`. `go auto` without a limit takes 10
seconds.

```text
siu
position cgp 15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/6R3NO3/10DE3/15/15/15 AEEIJNR/ 37/111 0 -lex NWL23
isready
go sim top 3 x-crab-interval 500
... (streams info progress and info sim move lines every 500 ms) ...
stop
... (emits final info sim status, info sim move lines and bestmove) ...
quit
```

### `crab json`

One JSON object per line in and out. Crab first prints a `hello` object. It
then takes `isready`, `set`, `position`, `gen`, `go`, `play`, `stop` and
`quit`. Every answer has `protocol_version: 1` and repeats the `id` of the
request. [api/ndjson.md](api/ndjson.md) describes the messages, and
[integrations.md](integrations.md#python-client-quickstart) shows the Python
client.

#### Over JSON

Set `"infinite": true`, and send `{"cmd":"stop"}` when you have seen enough:

```json
{"cmd":"position","cgp":"15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/6R3NO3/10DE3/15/15/15 AEEIJNR/ 37/111 0 -lex NWL23","id":1}
{"cmd":"go","infinite":true,"top":3,"interval_ms":500,"id":2}
{"cmd":"stop"}
{"cmd":"quit"}
```

### `crab bot`

A small line protocol for programs that run matches: `MODE TIME BAG CGP` or
`MODE TIME BAG PRIOR_CGP|PLAY|RACK`. `TIME` is the milliseconds for this move, or
the player's game clock, such as `time=300000,inc=2000`
([api/cli.md](api/cli.md#time)). The answer looks like Macondo's output, with a
line `ARENA_CLOCK` that says where the time went
([clock report](api/siu.md#clock-report)), and ends with `ARENA_END`.

Give the opponent's last move with every position: `-lm MOVE SCORE` in the CGP, or the form with
`PRIOR_CGP|PLAY|RACK`. Without it Crab deals their tiles at random and plays weaker. It then writes
`crab: x-crab-no-last-move ...` on stderr, once a session.

Crab loads the word lists and the player when it starts, and writes
`crab: ready: ...` on stderr when it is done. The clock runs from the moment a
line arrives, also if something is still loading.

### Without a command

If you start `crab` without a command in a terminal, you get the console, as with
`crab repl`.
If its input comes from another program or a file, Crab reads the first line to
choose:

- a line that starts with `{` starts `json`;
- a line of at least four words, of which the second is a time (`5000` or
  `time=300000,inc=2000`) and the third a whole number, starts `bot`;
- a line that starts with `siu`, `isready`, `setoption`, `position`, `go`,
  `siunewgame` or `quit` starts `siu`;
- anything else starts the console without prompts.

So a program such as Macondo can start `crab` without arguments. This works only while the file
is called `crab` or `crab.exe`. Under another name, give the command yourself.

## `crab bench`

Runs the same work on fixed NWL23 positions every time and prints how fast each part was. It
also prints a signature, a number that depends only on the results. The signature must be the
same on every computer and with every number of threads. Another leave file gives another
signature. [benchmarks.md](benchmarks.md#speed-test) has the known values.

```sh
crab bench
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--threads N` | `6` | Number of threads |
| `--scale N` | `1` | Do this many times the work |
| `--data DIR` | [the usual places](#where-crab-looks-for-word-lists) | A folder with the NWL23 files |
| `--kwg FILE`, `--klv FILE` | | The two files by name |

## Exit codes

When a command cannot do its work, Crab prints `crab: error: <code> <detail>` on stderr and
stops with one of these codes:

| Exit code | Meaning | Error codes |
| --- | --- | --- |
| `0` | Success | |
| `1` | Any other error, such as a position that Crab cannot read. For `doctor`: something to repair | `x-crab-internal` and others |
| `2` | An unknown command or option, or a wrong or missing value | `usage` |
| `3` | The word list is not here and cannot be fetched, or it is damaged | `data-not-found`, `x-crab-data-read-failed`, `x-crab-data-invalid` |
| `4` | A network file cannot be had or loaded. The match commands of `crab-arena` also use it when they have no GPU, no CrabNet file or no RackNet that fits the word lists | `x-crab-weights-unavailable` |
| `5` | `check`: at least one word is not valid | |
| `130` | `review`, ended with Ctrl-C | |

Inside the console, `siu` and `json`, a wrong command gives an error message and the session
goes on.
