//! The console's help: a start page, one page per command, and what to say
//! about a word it does not know.

/// Name, one line, page. The order is the order of the start page's list.
pub type Page = (&'static str, &'static str, &'static str);

const START: &str = "\
Five things to try:

  new                  play a game against Crab
  hint                 see what Crab would do with your tiles
  new hand Ann Bob     follow a game at a table, both sides
  load game.gcg        open a saved game, then n and p step through it
  check ZA QUIZIFY     ask whether these are words

To play, type the square and the word. 8D WORD goes across from row 8,
column D. D8 WORD goes down from the same square. ex ABC exchanges tiles,
pass passes. A small letter is a blank: 8D WoRD.

The commands:

";

const GROUPS: [(&str, &[&str]); 5] = [
    ("Play", &["new", "hint", "undo", "challenge", "resign", "commit", "save"]),
    ("Look", &["show", "sheet", "load", "goto", "next", "prev", "cgp"]),
    ("Study", &["gen", "sim", "infinite", "endgame", "peg", "play", "rack", "opp", "stop"]),
    ("Settings", &["set", "lexicon", "engine", "threads", "time", "rule", "name", "color", "ready"]),
    ("Else", &["help", "quit"]),
];

pub const PAGES: &[Page] = &[
    ("new", "start a game", "\
new [first|second|random] [time T | clock T[+T]] [rule R] [name N]
new hand [NAME NAME] [rule R]

The first form is a game against Crab. Both racks come from one shuffled bag.
Crab sees the board, the score and its own tiles, and nothing of yours.

  new                      Crab takes 5 seconds a move, chance picks who starts
  new first time 2s        you start, Crab takes 2 seconds a move
  new clock 25m            25 minutes each for the game, 10 points off for each
                           minute over
  new clock 5m+10s         5 minutes each, and 10 seconds more after every move
  new rule double          words off the list can be played, and challenged
  new lexicon CSW24 name Ann

The second form follows a game that others play. You type the moves of both
sides, and the racks as far as you know them.

  new hand Ann Bob         Ann starts
  rack AEINRST             Ann's tiles, if you know them
  8D RETAINS               Ann's play
  ex 3                     Bob exchanges three tiles"),
    ("hint", "what Crab would play with your tiles", "\
hint [T] [N]

Crab studies your position for T (3 seconds) and shows the N best moves (3).
The percentage is how often Crab expects you to win after the move.
commit 1 plays the first of them. On a clock, the time is yours.

  hint
  hint 10s 5"),
    ("undo", "take the last turn back", "\
undo

Takes back your last move, and Crab's answer to it. You get the same tiles
again. In a game entered by hand it takes back one turn. After resign, the
game goes on."),
    ("challenge", "challenge the last play", "\
challenge

Takes the last play off the board if one of its words is not on the word
list. If all are good, the game's rule says what the challenge costs:

  single   nothing
  double   your next turn
  5, 10    points for the player you challenged

A game against Crab starts with rule void: a word that is not on the list
cannot be played, so nobody challenges. new rule double, or rule double during
the game, turns challenges on. Crab then challenges every bad word of yours."),
    ("resign", "give up the game", "\
resign

Also: give up. You lose the game, whatever the score is. In a game entered by
hand it is the player to move who gives up."),
    ("commit", "play a move", "\
commit MOVE | N

You can leave the word commit out and type the move.

  8D WORD        across from row 8, column D. 8D.WORD is the same
  D8 WORD        down from the same square
  8D WoRD        the O is a blank. If you hold a blank and lack a letter, Crab
                 uses the blank by itself
  8G S...TER     a dot, or the letter, for each tile that is on the board
  ex ABC         exchange A, B and C. At a table, ex 3 when you did not see them
  pass
  commit 2       the second move of the last gen, sim or hint

In the middle of a loaded game a move starts a new line from there. The file
stays as it is."),
    ("save", "write the game to a file", "\
save [FILE]

Writes a GCG file, which most Scrabble programs read. Without a name Crab
picks one in the folder where it runs. A position without a game becomes a
CGP file.

  save friday.gcg
  save C:\\games\\friday.gcg

You can save a game at any time and go on with it after load. The file of a
game against Crab has Crab's tiles in it as well, so do not peek."),
    ("load", "open a game", "\
load FILE

Opens a GCG file. You can also drag the file into this window. next and prev
step through it. A game that you were playing or entering goes on where it was.

  load friday.gcg
  load https://woogles.io/game/ID
  load cgp CGP     set up a position, as cgp does"),
    ("show", "the board", "\
show

  =  triple word      \"  triple letter
  -  double word      '  double letter      *  the centre

A small letter on the board is a blank. Beside it: the scores, the tiles of
the player to move, how many tiles are in the bag, and the tiles that player
has not seen, with how many there are of each."),
    ("sheet", "the score sheet", "\
sheet

Every turn so far with the rack, the play and the score. Also: history."),
    ("goto", "go to a turn of the game", "\
goto N | start | end

Shows the position before turn N. Also: turn N."),
    ("next", "one turn forward", "next\n\nAlso: n. Shows the position one turn later."),
    ("prev", "one turn back", "prev\n\nAlso: p. Shows the position one turn earlier. It takes nothing back: undo does."),
    ("cgp", "set up a position, or write it", "\
cgp [CGP]

A CGP is a position in one line: the board, the racks with the player to move
first, the scores, and the number of turns in a row that scored nothing.
Without one, cgp writes the position on the board.

  cgp 15/15/15/15/15/15/15/6QUIZ5/15/15/15/15/15/15/15 AEINRST/ 0/44 0"),
    ("gen", "list the moves", "\
gen [N]

The N best moves (15) by points plus the value of the tiles kept. No search,
so it answers at once."),
    ("sim", "study the position", "\
sim [T] [worlds N] [multipv N] [only MOVE ...] [also MOVE ...]

Plays the best moves against many hands the opponent could hold and compares
them. T is the time: 10s, 2m, or a plain number of milliseconds. Without it,
sim goes on until stop. Also: analyze.

  sim 10s
  sim 30s only 8D.WORD ex.ABC     compare these moves
  sim 10s also 8D.WORD            the usual moves and this one
  sim 10s multipv 3               show three lines

win% is the chance to win, spread the expected margin at the end, and the
column after each its error."),
    ("infinite", "study until you type stop", "infinite\n\nsim without a time limit."),
    ("endgame", "solve the end of the game", "endgame [T]\n\nThe same as sim, for a position with an empty bag."),
    ("peg", "study the last tiles in the bag", "peg [T]\n\nThe same as sim, for a position with one to seven tiles in the bag."),
    ("play", "Crab's own move for this position", "\
play [T]
play time MS [inc MS] [basetime MS] [movetime MS]

Crab chooses as it does in a game, and shows its move with the reason. The
board stays as it is; commit 1 plays the move. T is the time (5 seconds). The
second form gives Crab a game clock: what is left on it, what each move adds,
what it started with, and a limit for this move.

play MOVE plays that move, as commit does. play without a position starts a
new game."),
    ("rack", "set the tiles of the player to move", "\
rack TILES

? is a blank. In a game entered by hand, Crab remembers the tiles a player
kept. rack +ABC adds the new ones to them.

  rack AEINRS?"),
    ("opp", "say what you know of the other rack", "\
opp kept|drawn|known TILES
opp clear

For the next analysis: tiles the opponent kept in the last move, drew after
it, or holds in any case. opp shows what is set. A new position forgets it.

  opp known Q"),
    ("stop", "end what is running", "stop\n\nEnds an analysis and shows its result. While Crab thinks about a move, it makes\nCrab play the best move it has."),
    ("set", "see or change the settings", "\
set
set NAME VALUE

Without a name it shows all settings. Each also works without set: threads 4.

  lexicon NWL23      the word list
  engine ENGINE      best, v2 or hybrid
  threads N          processor threads for the search
  time T             Crab's time for a move in a game without a clock
  rule R             void, single, double, 5 or 10
  name N             your name on the score sheet
  color on|off
  rackmodel M        how Crab guesses the other rack: bayesian, racknet, uniform
  multipv N          lines that sim shows
  interval MS        how often sim shows them
  tlim S             a time limit for every sim, in seconds"),
    ("lexicon", "change the word list", "\
lexicon NAME

  lexicon CSW24

It counts from now on, also in the game on the board. Crab fetches a list it
does not have yet."),
    ("engine", "change the engine", "\
engine best | v2 | hybrid

v2 runs on the processor. hybrid runs on an NVIDIA graphics card, and plays as
v2 if it finds none. best, which it is unless you choose, takes the best one
this computer can run. For other word lists than NWL23 that is v2."),
    ("threads", "how many processor threads to use", "threads N\n\n1 to 256. More than your processor has does not help."),
    ("time", "Crab's time for a move", "time T\n\n  time 10s\n\nFor games without a clock. It counts from Crab's next move."),
    ("rule", "the challenge rule", "\
rule void | single | double | 5 | 10

What a wrong challenge costs. void: no challenges, and only words on the list
can be played. help challenge has the others."),
    ("name", "your name on the score sheet", "name NAME"),
    ("color", "colours on or off", "color on | off\n\nCrab uses colours when the window can show them. NO_COLOR=1 in the environment\nturns them off for good."),
    ("ready", "wait until everything is loaded", "ready\n\nLoads the word list and the engine now, not at the first move, and says which\nengine plays."),
    ("help", "this page, or help COMMAND", "help\nhelp COMMAND\nhelp all"),
    ("quit", "leave", "quit\n\nAlso: exit. If the game is not saved, Crab asks once."),
];

/// The word lists, whose commands are `crab fetch` and `crab lexica`.
pub const LISTS: &[Page] = &[
    ("lexica", "the word lists on this computer", "\
lexica

Shows the word lists that are here, where each is, and those that Crab can
fetch. lexicon NAME plays with one."),
    ("fetch", "get a word list", "\
fetch [NAME ...]

Downloads a published word list from woogles.io and keeps it on this computer.
Without a name it is NWL23. Crab does this by itself when it needs a list, so
you only type it after a start without a network, or to have a list ready.

  fetch CSW24
  lexicon CSW24"),
];

/// Every group of commands, those of other parts of `crab` among them.
fn groups(more: &[Page]) -> Vec<(&'static str, Vec<&'static str>)> {
    let mut all: Vec<_> = GROUPS.iter().map(|(title, names)| (*title, names.to_vec())).collect();
    if !more.is_empty() {
        all.insert(3, ("More", more.iter().map(|p| p.0).collect()));
    }
    all
}

/// `help`: the start page. It fits a small window.
pub fn start(more: &[Page]) -> String {
    let mut s = START.to_string();
    for (title, names) in groups(more) {
        s += &format!("  {title:<9} {}\n", names.join(" "));
    }
    s + "\nhelp new explains new, and so on. help all has a line for each command."
}

/// `help all`: every command in one line.
pub fn all(more: &[Page]) -> String {
    let mut s = String::new();
    for (title, names) in groups(more) {
        s += &format!("{title}\n");
        for p in names.iter().filter_map(|name| PAGES.iter().chain(more).find(|p| p.0 == *name)) {
            s += &format!("  {:<10} {}\n", p.0, p.1);
        }
    }
    s.trim_end().to_string()
}

pub fn page(name: &str, more: &[Page]) -> Option<String> {
    PAGES.iter().chain(more).find(|p| p.0 == name).map(|p| p.2.to_string())
}

/// How many letters to change, add, drop or swap to turn `a` into `b`.
fn distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut d = vec![vec![0; b.len() + 1]; a.len() + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for j in 0..=b.len() {
        d[0][j] = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let swap = usize::from(a[i - 1] != b[j - 1]);
            d[i][j] = (d[i - 1][j] + 1).min(d[i][j - 1] + 1).min(d[i - 1][j - 1] + swap);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                d[i][j] = d[i][j].min(d[i - 2][j - 2] + 1);
            }
        }
    }
    d[a.len()][b.len()]
}

/// The command `word` was probably meant to be.
pub fn guess<'a>(word: &str, names: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let most = if word.chars().count() < 6 { 1 } else { 2 };
    names.map(|n| (distance(word, n), n)).filter(|&(d, n)| d <= most && d < n.len()).min_by_key(|&(d, _)| d).map(|(_, n)| n)
}
