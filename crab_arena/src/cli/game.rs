//! A whole game: played against Crab, entered by hand at a table, or loaded
//! from a GCG file. It keeps the score, the draws, the challenges and the end
//! of the game, takes turns back, and writes GCG.
//!
//! Crab's own turn gets [`Game::position`], which holds Crab's tiles, the
//! board and what the other player has shown. The bag and the player's rack
//! stay in here.
use super::position::{self, Position, Turn, count, gcg_move, parse_rack, placement_from, rack_text, siu_move};
use anyhow::{Result, anyhow, bail, ensure};
use crab_core::{
    Rack,
    lanes::placed_tiles,
    movegen::{Action, Kwg},
    referee::{BagReplay, Board, DISTRIBUTION, Placed, PublicMove, Tile, VALUES, premium, score},
};
use std::{
    cell::RefCell,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

/// `Ann plays ...`, but `You play ...`.
pub fn says(name: &str, does: &str) -> String {
    const YOU: [(&str, &str); 7] = [("plays", "play"), ("passes", "pass"), ("exchanges", "exchange"), ("gets", "get"), ("wins", "win"), ("loses", "lose"), ("takes", "take")];
    if name == YOURSELF
        && let Some((verb, you)) = YOU.iter().find(|(verb, _)| does.starts_with(verb))
    {
        return format!("{name} {you}{}", &does[verb.len()..]);
    }
    format!("{name} {does}")
}

/// The person at the console, until they give a name.
pub const YOURSELF: &str = "You";

/// What a player does with a turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Move {
    Place(Action, i32),
    Exchange(Rack),
    /// An exchange at the table: how many tiles, not which.
    Count(u8),
    Pass,
}

impl Move {
    /// The generator's move with its score.
    pub fn of(action: Action, points: i32) -> Self {
        match action {
            Action::Place(_) => Move::Place(action, points),
            Action::Exchange(r) => Move::Exchange(r),
            Action::Pass => Move::Pass,
        }
    }

    fn points(&self) -> i32 {
        if let Move::Place(_, p) = self { *p } else { 0 }
    }

    /// The tiles it takes from the rack, as far as they are known.
    fn used(&self) -> Rack {
        match self {
            Move::Place(action, _) => action.consumed(),
            Move::Exchange(r) => *r,
            _ => [0; 27],
        }
    }

    /// `8D WORD`, `-ABC`, `-3` or `-`, as a GCG has it: a dot for each tile
    /// that was on the board.
    fn gcg(&self, board: &Board) -> String {
        match self {
            Move::Place(action, _) => {
                let mut through = false;
                let mut text = String::new();
                for c in siu_move(*action, board).replacen('.', " ", 1).chars() {
                    match c {
                        '(' => through = true,
                        ')' => through = false,
                        _ => text.push(if through { '.' } else { c }),
                    }
                }
                text
            }
            Move::Exchange(r) => format!("-{}", rack_text(r)),
            Move::Count(n) => format!("-{n}"),
            Move::Pass => "-".into(),
        }
    }

    /// `plays 8D WORD for 24`, `exchanges ABC`, `exchanges 3 tiles`, `passes`.
    pub fn told(&self, board: &Board) -> String {
        match self {
            Move::Place(action, points) => format!("plays {} for {points}", gcg_move(*action, board)),
            Move::Exchange(r) => format!("exchanges {}", rack_text(r)),
            Move::Count(1) => "exchanges 1 tile".into(),
            Move::Count(n) => format!("exchanges {n} tiles"),
            Move::Pass => "passes".into(),
        }
    }

    /// The same without the tiles that went back to the bag.
    pub fn hidden(self) -> Self {
        if let Move::Exchange(r) = self { Move::Count(count(&r) as u8) } else { self }
    }
}

/// What an unsuccessful challenge costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// No challenges: a word off the list cannot be played.
    Void,
    /// Nothing.
    Single,
    /// The challenger's turn.
    Double,
    /// Points for the player who was challenged.
    Points(u8),
}

impl Rule {
    pub fn parse(text: &str) -> Result<Self> {
        let low = text.to_ascii_lowercase();
        Ok(match low.trim_end_matches("points").trim_end_matches("point").trim_end_matches("pt").trim_end_matches('-') {
            "void" | "none" | "off" => Rule::Void,
            "single" | "free" => Rule::Single,
            "double" => Rule::Double,
            "5" | "five" => Rule::Points(5),
            "10" | "ten" => Rule::Points(10),
            _ => bail!("the challenge rules are void, single, double, 5 and 10, not {text}"),
        })
    }

    pub fn name(self) -> String {
        match self {
            Rule::Void => "void".into(),
            Rule::Single => "single".into(),
            Rule::Double => "double".into(),
            Rule::Points(n) => n.to_string(),
        }
    }

    pub fn told(self) -> &'static str {
        match self {
            Rule::Void => "only words on the list can be played",
            Rule::Single => "a wrong challenge costs nothing",
            Rule::Double => "a wrong challenge costs the turn",
            Rule::Points(5) => "a wrong challenge gives the other player 5 points",
            Rule::Points(_) => "a wrong challenge gives the other player 10 points",
        }
    }
}

/// Two clocks, in ms.
#[derive(Clone, Copy, Debug)]
pub struct Clock {
    pub base: u64,
    pub inc: u64,
    left: [i64; 2],
}

impl Clock {
    pub fn new(base: u64, inc: u64) -> Self {
        Self { base, inc, left: [base as i64; 2] }
    }

    /// What a player who ran over loses: ten points for each minute begun.
    fn penalty(&self, seat: usize) -> i32 {
        let over = -self.left[seat];
        if over > 0 { 10 * ((over + 59_999) / 60_000) as i32 } else { 0 }
    }
}

fn clock_text(ms: i64) -> String {
    let s = ms.abs() / 1000;
    format!("{}{}:{:02}", if ms < 0 { "-" } else { "" }, s / 60, s % 60)
}

/// The game between two turns, by seat.
#[derive(Clone, Debug)]
struct State {
    seat: usize,
    board: Board,
    scores: [i32; 2],
    scoreless: u8,
    last: Option<(PublicMove, i32)>,
    sizes: [u8; 2],
    /// Each rack: whole in a dealt game, else what is known of it.
    racks: [Rack; 2],
    /// Tiles a player showed in a phony and still holds.
    shown: [Rack; 2],
    /// The bag of a dealt game.
    bag: Option<BagReplay>,
}

fn minus(from: &Rack, tiles: &Rack) -> Rack {
    std::array::from_fn(|t| from[t].saturating_sub(tiles[t]))
}

fn most(a: &Rack, b: &Rack) -> Rack {
    std::array::from_fn(|t| a[t].max(b[t]))
}

fn holds(rack: &Rack, tiles: &Rack) -> bool {
    rack.iter().zip(tiles).all(|(h, t)| t <= h)
}

/// What a rack counts for at the end of the game.
fn value(rack: &Rack) -> i32 {
    rack.iter().zip(VALUES).map(|(&n, v)| i32::from(n) * i32::from(v)).sum()
}

fn on_board(board: &Board) -> Rack {
    let mut n = [0; 27];
    for t in board.iter().flatten() {
        n[if t.blank { 26 } else { usize::from(t.letter) }] += 1;
    }
    n
}

impl State {
    fn new() -> Self {
        Self { seat: 0, board: [None; 225], scores: [0; 2], scoreless: 0, last: None, sizes: [7; 2], racks: [[0; 27]; 2], shown: [[0; 27]; 2], bag: None }
    }

    fn in_bag(&self) -> usize {
        100usize.saturating_sub(count(&on_board(&self.board)) + self.sizes.iter().map(|&n| usize::from(n)).sum::<usize>())
    }

    fn whole(&self, seat: usize) -> bool {
        count(&self.racks[seat]) == usize::from(self.sizes[seat])
    }

    /// What the player held for a move that used `used`.
    fn held(&self, used: &Rack) -> Rack {
        let rack = &self.racks[self.seat];
        if self.whole(self.seat) { *rack } else { most(rack, used) }
    }

    fn after(&self, mv: &Move) -> Self {
        let mut next = self.clone();
        let me = self.seat;
        let used = mv.used();
        let leave = if matches!(mv, Move::Count(_)) { [0; 27] } else { minus(&self.held(&used), &used) };
        next.racks[me] = leave;
        let public = match mv {
            Move::Place(Action::Place(slots), _) => {
                let placed = tiles_of(slots);
                for p in &placed {
                    next.board[usize::from(p.square)] = Some(p.tile);
                }
                next.shown[me] = minus(&self.shown[me], &used);
                next.sizes[me] = (usize::from(self.sizes[me]).saturating_sub(placed.len()) + placed.len().min(self.in_bag())) as u8;
                PublicMove::Place(placed)
            }
            Move::Exchange(_) | Move::Count(_) => {
                next.shown[me] = [0; 27];
                PublicMove::Exchange(if let Move::Count(n) = mv { *n } else { count(&used) as u8 })
            }
            _ => PublicMove::Pass,
        };
        if let Some(bag) = &mut next.bag {
            // Draw first; the exchanged tiles go back afterwards.
            let drawn = bag.draw(count(&used));
            if let Move::Exchange(r) = mv {
                bag.put_back(r);
            }
            next.racks[me] = std::array::from_fn(|t| leave[t] + drawn[t]);
        }
        next.scores[me] += mv.points();
        next.scoreless = if mv.points() == 0 { self.scoreless + 1 } else { 0 };
        next.last = Some((public, mv.points()));
        next.seat = 1 - me;
        next.deduce();
        next
    }

    /// With the bag empty and one rack known, the other is what is left.
    fn deduce(&mut self) {
        if self.bag.is_some() || self.in_bag() > 0 {
            return;
        }
        let left = minus(&DISTRIBUTION, &on_board(&self.board));
        for seat in 0..2 {
            if !self.whole(seat) && self.whole(1 - seat) && holds(&left, &self.racks[1 - seat]) {
                self.racks[seat] = minus(&left, &self.racks[1 - seat]);
            }
        }
    }

    /// The position of the player to move. `blind`: without their tiles.
    fn position(&self, names: &[String; 2], blind: bool) -> Position {
        let (me, you) = (self.seat, 1 - self.seat);
        Position::from_parts(
            self.board,
            [if blind { [0; 27] } else { self.racks[me] }, self.shown[you]],
            [Some(self.sizes[me]), Some(self.sizes[you])],
            [self.scores[me], self.scores[you]],
            self.scoreless,
            self.last.clone(),
            [names[me].clone(), names[you].clone()],
        )
    }
}

fn tiles_of(slots: &[u16; 7]) -> Vec<Placed> {
    placed_tiles(slots).map(|(square, byte)| Placed { square: square as u8, tile: Tile { letter: (byte & 127) - 1, blank: byte & 128 != 0 } }).collect()
}

/// The words a placement makes, the main word first, and its score.
pub fn words_made(board: &Board, action: Action) -> Result<(Vec<String>, i32)> {
    let Action::Place(slots) = action else { bail!("no tiles are placed") };
    let words = RefCell::new(Vec::new());
    let points = score(board, &tiles_of(&slots), |w| {
        words.borrow_mut().push(String::from_utf8_lossy(w).into_owned());
        true
    })
    .map_err(|e| anyhow!("{}", match e {
        "missed center" => "the first word must cover the centre square, 8H",
        "gap" => "the tiles must be in one line without a gap",
        "disconnected or no word" => "it must touch a tile on the board and make a word of two letters or more",
        other => other,
    }))?;
    Ok((words.into_inner(), points))
}

/// The words of a placement that the list does not have.
pub fn phonies(board: &Board, action: Action, kwg: &Kwg) -> Vec<String> {
    words_made(board, action).map(|(w, _)| w).unwrap_or_default().into_iter().filter(|w| !kwg.contains_word(w.as_bytes())).collect()
}

/// `8D`, `H8`.
fn is_square(text: &str) -> bool {
    position::parse_coord(text).is_ok()
}

/// Whether a line is a move and not a command.
pub fn looks_like_move(line: &str) -> bool {
    let words: Vec<&str> = line.split_whitespace().collect();
    let Some(&typed) = words.first() else { return false };
    let first = typed.to_ascii_lowercase();
    match first.as_str() {
        "pass" | "-" | "(pass)" => return words.len() == 1,
        "ex" | "exch" | "exchange" => return true,
        _ => {}
    }
    if first.starts_with("ex.") || first.starts_with("exch.") {
        return true;
    }
    if let Some(tiles) = typed.strip_prefix('-') {
        return words.len() == 1 && tiles.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'?');
    }
    match first.split_once('.') {
        Some((square, _)) => is_square(square),
        None => words.len() == 2 && (is_square(&first) || (is_square(words[1]) && first.bytes().all(|b| b.is_ascii_alphabetic()))),
    }
}

/// Read a move as people write it: `8D WORD`, `8D.WORD`, `WORD 8D`, `ex ABC`,
/// `ex 3`, `pass`, in any case. A blank is a small letter in a word that is
/// otherwise in capitals, or the tile the rack lacks. `rack` is what is known
/// of the rack and `size` how many tiles it holds.
pub fn read_move(text: &str, board: &Board, rack: &Rack, size: usize) -> Result<Move> {
    let text = text.trim();
    let low = text.to_ascii_lowercase();
    if matches!(low.as_str(), "pass" | "-" | "(pass)") {
        return Ok(Move::Pass);
    }
    let whole = count(rack) == size;
    let fits = |need: &Rack| if whole { holds(rack, need) } else { count(&most(rack, need)) <= size };
    ensure!(!matches!(low.as_str(), "ex" | "exch" | "exchange"), "bad-move exchange which tiles? ex ABC");
    for prefix in ["exchange ", "exch.", "exch ", "ex.", "ex ", "-"] {
        let Some(tiles) = low.strip_prefix(prefix) else { continue };
        let tiles: String = tiles.split_whitespace().collect();
        ensure!(!tiles.is_empty(), "bad-move exchange which tiles? ex ABC");
        if let Ok(n) = tiles.parse::<u8>() {
            ensure!((1..=7).contains(&n), "bad-move an exchange is of one to seven tiles");
            return Ok(if whole && usize::from(n) == size { Move::Exchange(*rack) } else { Move::Count(n) });
        }
        let r = parse_rack(&tiles.to_ascii_uppercase())?;
        ensure!(fits(&r), "bad-move the rack {} does not hold {}", rack_text(rack), rack_text(&r));
        return Ok(Move::Exchange(r));
    }
    // The square first; `WORD 8D` is turned round.
    let mut words: Vec<&str> = text.splitn(2, |c: char| c.is_whitespace() || c == '.').map(str::trim).collect();
    if words.len() == 2 && !is_square(words[0]) && is_square(words[1]) {
        words.swap(0, 1);
    }
    let [square, word] = words[..] else { bail!("bad-move {text}: write the square and the word, as in 8D WORD") };
    ensure!(is_square(square), "bad-move {text}: {square} is not a square. 8D is row 8 from column D across, D8 is the same square down");
    let read = |word: &str| placement_from(&format!("{square}.{word}"), board);
    let mut action = read(word)?;
    if !word.bytes().any(|b| b.is_ascii_uppercase()) {
        // All small letters: blanks where that can be, in a move whose square
        // has a capital. Else the player types without capitals.
        let blanks = action.consumed();
        if text == low || blanks[26] > 2 || !fits(&blanks) {
            action = read(&word.to_ascii_uppercase())?;
        }
    }
    if !fits(&action.consumed()) {
        action = with_blanks(action, board, rack, size)?;
    }
    let (_, points) = words_made(board, action).map_err(|e| anyhow!("bad-move {text}: {e}"))?;
    Ok(Move::Place(action, points))
}

/// `action` with a blank for each letter the rack lacks, placed where it
/// costs the fewest points.
fn with_blanks(action: Action, board: &Board, rack: &Rack, size: usize) -> Result<Action> {
    let Action::Place(slots) = action else { return Ok(action) };
    ensure!(count(rack) == size, "bad-move the rack {} and this word make more than {size} tiles", rack_text(rack));
    let n = slots.iter().take_while(|&&s| s != 0).count();
    let mut best: Option<(i32, Action)> = None;
    for mask in 1u32..1 << n {
        let mut s = slots;
        for (i, slot) in s.iter_mut().enumerate().take(n) {
            if mask >> i & 1 == 1 {
                *slot |= 32;
            }
        }
        let a = Action::Place(s);
        if holds(rack, &a.consumed())
            && let Ok((_, points)) = words_made(board, a)
            && best.is_none_or(|(p, _)| points > p)
        {
            best = Some((points, a));
        }
    }
    best.map(|(_, a)| a).ok_or_else(|| {
        let need = action.consumed();
        let lacks: Vec<&str> = (0..27).filter(|&t| need[t] > rack[t]).map(|t| if t == 26 { "blank" } else { &LETTER_NAMES[t..=t] }).collect();
        anyhow!("bad-move the rack {} does not have the {}", rack_text(rack), lacks.join(", "))
    })
}

const LETTER_NAMES: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";

#[derive(Clone)]
struct Record {
    before: State,
    mv: Move,
    /// The turn's lines in a GCG.
    lines: Vec<String>,
}

impl Record {
    fn withdrawn(&self) -> bool {
        self.lines.iter().any(|l| l.starts_with('>') && l.split_whitespace().any(|w| w == "--"))
    }

    fn challenged(&self) -> bool {
        self.withdrawn() || self.lines.iter().any(|l| l.contains("(challenge)"))
    }
}

#[derive(Clone)]
struct Over {
    why: String,
    lines: Vec<String>,
    scores: [i32; 2],
    /// Set when a player gave up: the score decides otherwise.
    winner: Option<usize>,
}

#[derive(Clone)]
pub struct Game {
    pub names: [String; 2],
    nicks: [String; 2],
    pub lexicon: String,
    /// The seat Crab plays, in a game against it.
    pub crab: Option<usize>,
    /// Someone enters this game by hand, as it is played.
    pub hand: bool,
    pub rule: Rule,
    /// Crab's time for a move, in ms, when there is no clock.
    pub think: u64,
    pub clock: Option<Clock>,
    /// Since when the clock of the player to move runs.
    since: Option<Instant>,
    /// Crab is choosing a move on another thread.
    pub thinking: bool,
    /// Lines of the file's head that Crab only keeps: a title, a description.
    head: Vec<String>,
    turns: Vec<Record>,
    state: State,
    over: Option<Over>,
    /// Another number after every change.
    pub version: u64,
    /// The file it was saved to or loaded from, and the version there.
    pub file: Option<PathBuf>,
    pub saved: Option<u64>,
}

fn stamp() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// GCG nicknames: no spaces, no colon, and not both the same.
fn nicknames(names: &[String; 2]) -> [String; 2] {
    let mut nicks = [0, 1].map(|seat| {
        let n: String = names[seat].chars().filter(|c| !c.is_whitespace() && !matches!(c, ':' | '>' | '#')).collect();
        if n.is_empty() { format!("player{}", seat + 1) } else { n }
    });
    if nicks[0] == nicks[1] {
        nicks[1] += "2";
    }
    nicks
}

impl Game {
    fn start(names: [String; 2], lexicon: &str, rule: Rule, state: State) -> Self {
        Self {
            nicks: nicknames(&names), names, lexicon: lexicon.into(), crab: None, hand: false, rule, think: 5_000, clock: None, since: None, thinking: false,
            head: Vec::new(), turns: Vec::new(), state, over: None, version: stamp(), file: None, saved: None,
        }
    }

    /// A new game with both racks dealt from a bag that `seed` shuffled.
    /// `names[0]` starts.
    pub fn deal(names: [String; 2], lexicon: &str, rule: Rule, seed: u64) -> Self {
        let (bag, racks) = BagReplay::new(seed);
        Self::start(names, lexicon, rule, State { racks, bag: Some(bag), ..State::new() })
    }

    /// A game at a table, entered by hand. `names[0]` starts.
    pub fn by_hand(names: [String; 2], lexicon: &str, rule: Rule) -> Self {
        Self { hand: true, ..Self::start(names, lexicon, rule, State::new()) }
    }

    /// Read a GCG file. A game that was saved before its end goes on. In one
    /// against Crab, the tiles still in the bag are shuffled again with `seed`.
    #[cfg(test)]
    pub fn from_gcg(text: &str, kwg: &Kwg, lexicon: &str, seed: u64) -> Result<Self> {
        let turns = position::load_gcg(text, kwg)?;
        Self::of_turns(text, &turns, lexicon, seed)
    }

    /// `from_gcg` for a file that `load_gcg` has read.
    pub fn of_turns(text: &str, turns: &[Turn], lexicon: &str, seed: u64) -> Result<Self> {
        let end = turns.last().ok_or_else(|| anyhow!("bad-position the game has no moves"))?;
        let [mover, other] = end.before.names.clone();
        let names = if end.seat == 0 { [mover, other] } else { [other, mover] };
        let mut game = Self::start(names, lexicon, Rule::Double, State::new());
        let options = text.lines().find_map(|l| l.trim().strip_prefix(OPTIONS)).unwrap_or("");
        for line in text.lines().map(str::trim).take_while(|l| !l.starts_with('>')) {
            if let Some(rest) = line.strip_prefix("#player1 ").or_else(|| line.strip_prefix("#player2 ")) {
                game.nicks[usize::from(line.starts_with("#player2"))] = rest.split_whitespace().next().unwrap_or("").to_string();
            } else if !line.is_empty() && !["#character-encoding", "#lexicon", "#rack1", "#rack2"].iter().any(|k| line.starts_with(k)) {
                game.head.push(line.to_string());
            }
        }
        let mut racks = [[0; 27]; 2];
        for t in turns {
            let (me, p) = (t.seat, &t.before);
            let known = p.racks();
            for (seat, rack) in [(me, known[0]), (1 - me, known[1])] {
                if count(&rack) > 0 {
                    racks[seat] = rack;
                }
            }
            let sizes = p.rack_sizes()?;
            let state = State {
                seat: me, board: p.board, scores: if me == 0 { p.scores } else { [p.scores[1], p.scores[0]] }, scoreless: p.scoreless, last: p.last.clone(),
                sizes: if me == 0 { sizes } else { [sizes[1], sizes[0]] }, racks, shown: [[0; 27]; 2], bag: None,
            };
            if t.lines.is_empty() {
                game.state = state;
                game.state.deduce();
                break;
            }
            let mv = match t.played {
                Some((action, points)) => Move::of(action, points),
                // `ex.3`: a count.
                None => Move::Count(t.text.trim_start_matches("ex.").parse().unwrap_or(1)),
            };
            let record = Record { before: state, mv, lines: t.lines.iter().filter(|l| !l.starts_with(OPTIONS)).cloned().collect() };
            racks = if record.withdrawn() { record.before.racks } else { record.before.after(&mv).racks };
            game.turns.push(record);
        }
        if end.before.game_over().is_some() {
            // The points for the tiles left are in the file, with its last
            // move.
            game.over = Some(Over { why: "The game is over".into(), lines: Vec::new(), scores: game.state.scores, winner: None });
        } else if !options.is_empty() {
            game.resume(options, seed);
        }
        game.saved = Some(game.version);
        Ok(game)
    }

    /// Go on with a game from its options line.
    fn resume(&mut self, options: &str, seed: u64) {
        if !options.contains("seat=") {
            self.hand = true;
            self.rule = options.split_whitespace().find_map(|w| Rule::parse(w.strip_prefix("rule=")?).ok()).unwrap_or(self.rule);
            return;
        }
        let s = &self.state;
        let held: Rack = std::array::from_fn(|t| s.racks[0][t] + s.racks[1][t]);
        let unseen = minus(&minus(&DISTRIBUTION, &on_board(&s.board)), &held);
        if !(s.whole(0) && s.whole(1)) || count(&unseen) != s.in_bag() {
            return;
        }
        let (mut left, mut base, mut inc) = ([None; 2], 0, 0);
        for (key, v) in options.split_whitespace().filter_map(|w| w.split_once('=')) {
            let number = v.parse::<i64>().ok();
            match key {
                "seat" => self.crab = number.filter(|n| (1..=2).contains(n)).map(|n| n as usize - 1),
                "rule" => self.rule = Rule::parse(v).unwrap_or(self.rule),
                "think" => self.think = number.map_or(self.think, |n| n.max(1) as u64),
                "clock" => base = number.unwrap_or(0),
                "inc" => inc = number.unwrap_or(0).max(0),
                "left1" => left[0] = number,
                "left2" => left[1] = number,
                _ => {}
            }
        }
        if base > 0 {
            self.clock = Some(Clock { base: base as u64, inc: inc as u64, left: left.map(|l| l.unwrap_or(base)) });
        }
        if self.crab.is_some() {
            self.state.bag = Some(BagReplay::from_unseen(unseen, seed));
        }
    }

    /// How many turns were played.
    pub fn len(&self) -> usize {
        self.turns.len()
    }

    /// Someone other than Crab has moved: there is something to lose.
    pub fn has_moves(&self) -> bool {
        self.turns.iter().any(|t| self.crab != Some(t.before.seat))
    }

    pub fn is_over(&self) -> bool {
        self.over.is_some()
    }

    /// Whose turn it is: 0 or 1.
    pub fn seat(&self) -> usize {
        self.state.seat
    }

    pub fn board(&self) -> &Board {
        &self.state.board
    }

    /// What is known of the rack of the player to move.
    pub fn rack(&self) -> Rack {
        self.state.racks[self.state.seat]
    }

    pub fn scores(&self) -> [i32; 2] {
        self.over.as_ref().map_or(self.state.scores, |o| o.scores)
    }

    /// It is Crab's turn.
    pub fn crabs_turn(&self) -> bool {
        self.over.is_none() && self.crab == Some(self.state.seat)
    }

    /// The tiles of `seat` are a secret: it is Crab, and the game goes on.
    fn secret(&self, seat: usize) -> bool {
        self.over.is_none() && self.crab == Some(seat)
    }

    /// The position for the player to move, with that player's tiles.
    pub fn position(&self) -> Position {
        self.state.position(&self.names, false)
    }

    /// Every turn as the person at the console may see it, then the position
    /// now.
    pub fn view(&self) -> Vec<Turn> {
        let mut out: Vec<Turn> = self.turns.iter().map(|r| {
            let blind = self.secret(r.before.seat);
            let mv = if blind { r.mv.hidden() } else { r.mv };
            let (played, text) = match mv {
                Move::Place(a, p) => (Some((a, p)), siu_move(a, &r.before.board)),
                Move::Exchange(x) => (Some((Action::Exchange(x), 0)), format!("ex.{}", rack_text(&x))),
                Move::Count(n) => (None, format!("ex.{n}")),
                Move::Pass => (Some((Action::Pass, 0)), "pass".into()),
            };
            Turn { before: r.before.position(&self.names, blind), played, text, seat: r.before.seat, lines: if blind { Vec::new() } else { r.lines.clone() } }
        }).collect();
        let me = self.state.seat;
        let mut now = self.state.position(&self.names, self.secret(me));
        let scores = self.scores();
        now.scores = [scores[me], scores[1 - me]];
        out.push(Turn { before: now, played: None, text: String::new(), seat: me, lines: Vec::new() });
        out
    }

    fn touch(&mut self) {
        self.version = stamp();
    }

    /// Go back to the position before turn `n` (0-based) and drop what
    /// follows it.
    pub fn cut(&mut self, n: usize) {
        if n < self.turns.len() {
            self.state = self.turns[n].before.clone();
            self.turns.truncate(n);
            self.over = None;
            self.touch();
        }
    }

    /// The rack of the player to move, in a game entered by hand.
    pub fn set_rack(&mut self, rack: Rack) {
        if self.rack() != rack {
            self.state.racks[self.state.seat] = rack;
            self.touch();
        }
    }

    pub fn read(&self, text: &str) -> Result<Move> {
        let s = &self.state;
        let mv = read_move(text, &s.board, &s.racks[s.seat], usize::from(s.sizes[s.seat]))?;
        ensure!(self.crab.is_none() || !matches!(mv, Move::Count(_)), "bad-move which tiles go back? Name them, as in ex ABC");
        Ok(mv)
    }

    /// Play a move for whoever is to move. Its words are not checked here.
    pub fn play(&mut self, mv: Move) -> Result<()> {
        if let Some(o) = &self.over {
            bail!("the game is over. {}. Type new for another one, or undo to take a turn back", o.why);
        }
        let s = &self.state;
        if matches!(mv, Move::Exchange(_) | Move::Count(_)) {
            ensure!(s.in_bag() >= 7, "bad-move an exchange needs seven tiles in the bag, and there {} {}", if s.in_bag() == 1 { "is" } else { "are" }, s.in_bag());
        }
        let next = s.after(&mv);
        // Every tile accounted for, before anything changes.
        next.position(&self.names, false).check()?;
        let me = s.seat;
        let held = match mv {
            // A file with more tiles going back than it knows of is refused.
            Move::Count(n) if usize::from(n) > count(&s.racks[me]) => [0; 27],
            _ => s.held(&mv.used()),
        };
        let line = event(&self.nicks[me], &held, &mv.gcg(&s.board), mv.points(), next.scores[me]);
        self.turns.push(Record { before: s.clone(), mv, lines: vec![line] });
        self.state = next;
        self.settle();
        self.touch();
        Ok(())
    }

    /// Add up the end of the game, if this is the end.
    fn settle(&mut self) {
        let s = &self.state;
        let out = 1 - s.seat;
        let mut scores = s.scores;
        let mut lines = Vec::new();
        let mut why;
        if s.sizes[out] == 0 && s.in_bag() == 0 {
            let left = s.racks[s.seat];
            let points = 2 * value(&left);
            scores[out] += points;
            lines.push(event(&self.nicks[out], &[0; 27], &format!("({})", rack_text(&left)), points, scores[out]));
            why = format!("{} went out. The tiles left on the other rack, {}, count double: {points} points", self.names[out], rack_text(&left));
        } else if s.scoreless >= 6 {
            why = "Six turns in a row scored nothing. Both players lose the tiles they hold".to_string();
            for seat in [s.seat, out] {
                if s.whole(seat) {
                    let points = value(&s.racks[seat]);
                    scores[seat] -= points;
                    lines.push(event(&self.nicks[seat], &s.racks[seat], &format!("({})", rack_text(&s.racks[seat])), -points, scores[seat]));
                } else {
                    why += &format!(". Crab does not know the tiles of {}, so take those off yourself", self.names[seat]);
                }
            }
        } else {
            return;
        }
        if let Some(clock) = &self.clock {
            for seat in 0..2 {
                let points = clock.penalty(seat);
                if points > 0 {
                    scores[seat] -= points;
                    lines.push(event(&self.nicks[seat], &s.racks[seat], "(time)", -points, scores[seat]));
                    why += &format!(". {} ran over the time: {points} points off", self.names[seat]);
                }
            }
        }
        self.over = Some(Over { why, lines, scores, winner: None });
    }

    /// Challenge the last play. The answer says what came of it.
    pub fn challenge(&mut self, kwg: &Kwg) -> Result<String> {
        ensure!(self.rule != Rule::Void, "this game has no challenges: only words on the list can be played. `rule double` turns challenges on");
        let Some(record) = self.turns.last() else { bail!("there is no play to challenge yet") };
        let Move::Place(action, points) = record.mv else { bail!("the last turn placed no tiles, so there is nothing to challenge") };
        ensure!(!record.challenged(), "the last play was challenged already");
        ensure!(self.over.as_ref().is_none_or(|o| o.winner.is_none() && !o.lines.is_empty()), "the game is over");
        let who = record.before.seat;
        let bad = phonies(&record.before.board, action, kwg);
        let (player, other) = (self.names[who].clone(), self.names[1 - who].clone());
        let answer = if bad.is_empty() {
            let (words, _) = words_made(&record.before.board, action)?;
            let good = format!("{} {} good", words.join(", "), if words.len() == 1 { "is" } else { "are" });
            match self.rule {
                Rule::Points(n) => {
                    self.over = None;
                    self.state.scores[who] += i32::from(n);
                    let line = event(&self.nicks[who], &self.state.racks[who], "(challenge)", i32::from(n), self.state.scores[who]);
                    self.turns.last_mut().expect("a play").lines.push(line);
                    self.settle();
                    format!("{good}. {}.", says(&player, &format!("gets {n} points")))
                }
                Rule::Double if self.over.is_none() => {
                    self.play(Move::Pass)?;
                    format!("{good}. {}.", says(&other, "loses the turn"))
                }
                _ => format!("{good}. The play stands."),
            }
        } else {
            let used = action.consumed();
            let mut back = record.before.clone();
            back.racks[who] = back.held(&used);
            back.shown[who] = most(&back.shown[who], &used);
            back.scoreless += 1;
            back.last = Some((PublicMove::Pass, 0));
            back.seat = 1 - who;
            let line = event(&self.nicks[who], &back.racks[who], "--", -points, back.scores[who]);
            self.turns.last_mut().expect("a play").lines.push(line);
            self.state = back;
            self.over = None;
            self.settle();
            format!("{} {} not in {}. {}.", bad.join(", "), if bad.len() == 1 { "is" } else { "are" }, self.lexicon, says(&player, "takes the tiles back and scores nothing").replace("scores", if player == YOURSELF { "score" } else { "scores" }))
        };
        self.touch();
        Ok(answer)
    }

    /// Take back the last turn; against Crab, your own last turn and what
    /// followed it.
    pub fn undo(&mut self) -> Result<String> {
        if self.over.as_ref().is_some_and(|o| o.winner.is_some()) {
            self.over = None;
            self.touch();
            return Ok("The game goes on.".into());
        }
        let Some(n) = self.turns.iter().rposition(|r| self.crab != Some(r.before.seat)) else { bail!("there is no turn to take back") };
        let r = &self.turns[n];
        let told = format!("Taken back: {}.", says(&self.names[r.before.seat], &r.mv.told(&r.before.board)));
        self.cut(n);
        self.start_clock();
        Ok(told)
    }

    /// The player `seat` gives up.
    pub fn resign(&mut self, seat: usize) -> Result<()> {
        ensure!(self.over.is_none(), "the game is over already");
        self.over = Some(Over {
            why: format!("{} gave up", self.names[seat]), lines: vec![format!("#note {} resigned.", self.nicks[seat])], scores: self.state.scores, winner: Some(1 - seat),
        });
        self.touch();
        Ok(())
    }

    /// Why the game ended, and who won.
    pub fn result(&self) -> Option<String> {
        let o = self.over.as_ref()?;
        let [a, b] = o.scores;
        let line = match o.winner {
            Some(w) => says(&self.names[w], "wins"),
            None if a == b => format!("It is a draw, {a} all"),
            None => says(&self.names[usize::from(b > a)], &format!("wins {}-{}", a.max(b), a.min(b))),
        };
        Some(format!("{}. {line}.", o.why))
    }

    // ---- the clock ----

    /// The clock of the player to move starts now.
    pub fn start_clock(&mut self) {
        self.since = Some(Instant::now());
    }

    /// Charge the player to move for a turn that ended at `at`.
    pub fn stop_clock(&mut self, at: Instant) {
        let spent = self.since.take().map_or(Duration::ZERO, |s| at.saturating_duration_since(s));
        self.charge(spent);
    }

    /// The clock goes on as it ran in `before`.
    pub fn resume_clock(&mut self, before: &Self) {
        self.since = before.since;
    }

    pub fn charge(&mut self, spent: Duration) {
        let seat = self.state.seat;
        if let Some(c) = &mut self.clock {
            c.left[seat] += c.inc as i64 - spent.as_millis() as i64;
        }
    }

    /// What Crab may use for this move.
    pub fn time(&self) -> super::clock::Stated {
        match (&self.clock, self.crab) {
            (Some(c), Some(seat)) => super::clock::Stated { time: Some(c.left[seat].max(0) as u64), inc: Some(c.inc), basetime: Some(c.base), movetime: None },
            _ => super::clock::Stated { movetime: Some(self.think), ..Default::default() },
        }
    }

    // ---- GCG ----

    /// The game as a GCG file. A game against Crab that is not over has both
    /// racks in it, so that it can go on.
    pub fn gcg(&self) -> String {
        let mut s = String::from("#character-encoding UTF-8\n");
        for seat in 0..2 {
            s += &format!("#player{} {} {}\n", seat + 1, self.nicks[seat], self.names[seat]);
        }
        for line in &self.head {
            s += &format!("{line}\n");
        }
        s += &format!("#lexicon {}\n", self.lexicon);
        for line in self.turns.iter().flat_map(|t| &t.lines).chain(self.over.iter().flat_map(|o| &o.lines)) {
            s += &format!("{line}\n");
        }
        if let (Some(crab), None) = (self.crab, &self.over) {
            s += &format!("{OPTIONS} seat={} rule={} think={}", crab + 1, self.rule.name(), self.think);
            if let Some(c) = &self.clock {
                s += &format!(" clock={} inc={} left1={} left2={}", c.base, c.inc, c.left[0], c.left[1]);
            }
            s.push('\n');
        } else if self.hand && self.over.is_none() {
            s += &format!("{OPTIONS} rule={}\n", self.rule.name());
        }
        if self.over.is_none() {
            for seat in 0..2 {
                if count(&self.state.racks[seat]) > 0 {
                    s += &format!("#rack{} {}\n", seat + 1, rack_text(&self.state.racks[seat]));
                }
            }
        }
        s
    }

    // ---- what the screen shows ----

    /// Every turn with its score, one line each.
    pub fn sheet(&self) -> String {
        if self.turns.is_empty() {
            return "No turn has been played yet.".into();
        }
        let wide = self.names.iter().map(|n| n.chars().count()).max().unwrap_or(0).clamp(4, 16);
        let mut s = format!("  #  {:<wide$}  {:<8} {:<20} {:>5} {:>6}\n", "", "rack", "play", "score", "total");
        for (i, t) in self.turns.iter().enumerate() {
            let seat = t.before.seat;
            let after = self.turns.get(i + 1).map_or(&self.state, |n| &n.before);
            let secret = self.secret(seat);
            let mut what = match if secret { t.mv.hidden() } else { t.mv } {
                Move::Place(a, _) => gcg_move(a, &t.before.board),
                Move::Exchange(r) => format!("ex {}", rack_text(&r)),
                Move::Count(n) => format!("ex {n}"),
                Move::Pass => "pass".into(),
            };
            if t.withdrawn() {
                what += " (off)";
            }
            let name: String = self.names[seat].chars().take(wide).collect();
            s += &format!(
                "{:>3}  {name:<wide$}  {:<8} {what:<20} {:>+5} {:>6}\n",
                i + 1, if secret { "?".into() } else { rack_text(&t.before.held(&t.mv.used())) },
                after.scores[seat] - t.before.scores[seat], after.scores[seat]
            );
        }
        s += &self.result().unwrap_or_default();
        s.trim_end().to_string()
    }

    /// The board with the score, the clocks, the rack and the tiles left:
    /// your side of a game against Crab, else that of the player to move.
    pub fn screen(&self, color: bool) -> String {
        let s = &self.state;
        let seat = self.crab.map_or(s.seat, |c| 1 - c);
        let clocks = self.clock.map(|c| {
            [0, 1].map(|k| {
                let running = if k == s.seat && self.over.is_none() { self.since.map_or(0, |t| t.elapsed().as_millis() as i64) } else { 0 };
                clock_text(c.left[k] - running)
            })
        });
        let notes = self.turns.iter().enumerate().skip(self.turns.len().saturating_sub(4)).map(|(k, t)| {
            let mv = if self.secret(t.before.seat) { t.mv.hidden() } else { t.mv };
            format!("{:>2} {}{}", k + 1, says(&self.names[t.before.seat], &mv.told(&t.before.board)), if t.withdrawn() { ", off" } else { "" })
        }).collect();
        draw(&s.board, &Face {
            names: self.names.clone(), scores: self.scores(), to_move: self.over.is_none().then_some(s.seat), clocks,
            whose: self.names[seat].clone(), rack: s.racks[seat], size: usize::from(s.sizes[seat]), bag: s.in_bag(), fresh: fresh(&s.last), notes,
        }, color)
    }
}

/// How Crab marks a game that can go on: in a note, because
/// programs that check a file refuse a line they do not know.
const OPTIONS: &str = "#note Crab can go on with this game:";

/// `>nick: RACK WHAT +points total`.
fn event(nick: &str, rack: &Rack, what: &str, points: i32, total: i32) -> String {
    let rack = rack_text(rack);
    format!(">{nick}: {rack}{}{what} {points:+} {total}", if rack.is_empty() { "" } else { " " })
}

/// The squares of the last play.
fn fresh(last: &Option<(PublicMove, i32)>) -> Vec<u8> {
    match last {
        Some((PublicMove::Place(p), _)) => p.iter().map(|p| p.square).collect(),
        _ => Vec::new(),
    }
}

/// What stands beside the board.
pub struct Face {
    /// In the order they are written.
    pub names: [String; 2],
    pub scores: [i32; 2],
    pub to_move: Option<usize>,
    pub clocks: Option<[String; 2]>,
    /// Whose rack is shown, its known tiles, and how many it holds.
    pub whose: String,
    pub rack: Rack,
    pub size: usize,
    pub bag: usize,
    /// The squares of the last play.
    pub fresh: Vec<u8>,
    pub notes: Vec<String>,
}

impl Face {
    /// For a position whose player to move sits at `seat`.
    pub fn of(pos: &Position, seat: usize) -> Self {
        let [me, you] = pos.names.clone();
        let [mine, yours] = pos.scores;
        Self {
            whose: me.clone(),
            names: if seat == 0 { [me, you] } else { [you, me] },
            scores: if seat == 0 { [mine, yours] } else { [yours, mine] },
            to_move: pos.game_over().is_none().then_some(seat), clocks: None, rack: pos.racks()[0],
            size: pos.rack_sizes().map_or(7, |s| usize::from(s[0])), bag: pos.bag().unwrap_or(0), fresh: fresh(&pos.last), notes: Vec::new(),
        }
    }
}

/// The board, sixteen lines, with `face` to its right; at most 80 columns.
/// Premium squares are `=` triple word, `-` double word, `"` triple letter
/// and `'` double letter, with or without colour.
pub fn draw(board: &Board, face: &Face, color: bool) -> String {
    let bold = |t: &str| if color { format!("\x1b[1m{t}\x1b[0m") } else { t.to_string() };
    let short = |n: &str| n.chars().take(18).collect::<String>();
    let mut side: Vec<String> = Vec::new();
    for k in 0..2 {
        let clock = face.clocks.as_ref().map_or(String::new(), |c| format!("  {:>6}", c[k]));
        let row = format!("{} {:<18} {:>4}{clock}", if face.to_move == Some(k) { '>' } else { ' ' }, short(&face.names[k]), face.scores[k]);
        side.push(if face.to_move == Some(k) { bold(&row) } else { row });
    }
    side.push(String::new());
    let known = count(&face.rack);
    let tiles = rack_text(&face.rack).chars().map(|c| c.to_string()).collect::<Vec<_>>().join(" ");
    side.push(format!("{}: {}", short(&face.whose), match known {
        0 if face.size == 0 => "no tiles left".into(),
        0 => "tiles not known".into(),
        k if k < face.size => format!("{tiles} and {} more", face.size - k),
        _ => bold(&tiles),
    }));
    // What this player cannot see: the bag and the other rack.
    let unseen = minus(&minus(&DISTRIBUTION, &on_board(board)), &face.rack);
    side.push(format!("{} in the bag. Tiles not seen:", face.bag));
    let mut line = String::new();
    for (&n, &c) in unseen.iter().zip(position::LETTERS).filter(|(n, _)| **n > 0) {
        let part = format!("{}{n} ", char::from(c));
        if line.len() + part.len() > 42 {
            side.push(std::mem::take(&mut line));
        }
        line += &part;
    }
    side.push(line);
    side.push(String::new());
    side.extend(face.notes.iter().map(|n| n.chars().take(42).collect::<String>()));
    let mut s = String::from("    A B C D E F G H I J K L M N O\n");
    for r in 0..15 {
        s += &format!("{:>2}  ", r + 1);
        for sq in 15 * r..15 * r + 15 {
            let (ch, paint) = match board[sq] {
                Some(t) => (
                    char::from(if t.blank { b'a' } else { b'A' } + t.letter),
                    match (t.blank, face.fresh.contains(&(sq as u8))) {
                        (false, false) => "30;43",
                        (true, false) => "31;43",
                        (false, true) => "1;30;103",
                        (true, true) => "1;31;103",
                    },
                ),
                None => match premium(sq as u8) {
                    (_, 3) => ('=', "97;41"),
                    (_, 2) => (if sq == 112 { '*' } else { '-' }, "97;45"),
                    (3, _) => ('"', "97;44"),
                    (2, _) => ('\'', "30;46"),
                    _ => ('.', ""),
                },
            };
            s += &if color && !paint.is_empty() { format!("\x1b[{paint}m{ch} \x1b[0m") } else { format!("{ch} ") };
        }
        let beside = side.get(r).map_or("", String::as_str);
        if !beside.is_empty() {
            s += &format!("   {beside}");
        }
        s.push('\n');
    }
    s.lines().map(|l| l.trim_end_matches(' ')).chain(side.iter().skip(15).map(String::as_str)).collect::<Vec<_>>().join("\n")
}

/// `10`, `10s`, `500ms`, `2m`, `1:30`, in ms; a bare number is in `unit` ms.
pub fn duration(text: &str, unit: u64) -> Result<u64> {
    let bad = || anyhow!("{text} is not a time: write 10s, 500ms, 25m or 1:30");
    let low = text.to_ascii_lowercase();
    if let Some((m, s)) = low.split_once(':') {
        let (m, s): (u64, u64) = (m.parse().map_err(|_| bad())?, s.parse().map_err(|_| bad())?);
        ensure!(m < 1440 && s < 60 && m + s > 0, bad());
        return Ok((60 * m + s) * 1000);
    }
    let digits = low.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    let unit = match &low[digits.len()..] {
        "" => unit,
        "ms" => 1,
        "s" | "sec" => 1000,
        "m" | "min" => 60_000,
        _ => return Err(bad()),
    };
    let ms = digits.parse::<f64>().map_err(|_| bad())? * unit as f64;
    ensure!(ms.is_finite() && (1. ..=86_400_000.).contains(&ms), bad());
    Ok(ms as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The free word list, which is in the repository.
    fn kwg() -> Kwg {
        Kwg::from_bytes(&std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/lexica/ENABLE.kwg")).unwrap()).unwrap()
    }

    fn names() -> [String; 2] {
        ["Ann".into(), "Bob".into()]
    }

    fn hand(rule: Rule, moves: &[&str]) -> Game {
        let mut g = Game::by_hand(names(), "ENABLE", rule);
        for m in moves {
            match m.strip_prefix("rack ") {
                Some(r) => g.set_rack(parse_rack(r).unwrap()),
                None => g.play(g.read(m).unwrap_or_else(|e| panic!("{m}: {e:#}"))).unwrap_or_else(|e| panic!("{m}: {e:#}")),
            }
        }
        g
    }

    /// The file reads back as the same game, and writes the same file.
    fn round_trip(g: &Game, kwg: &Kwg) -> Game {
        let text = g.gcg();
        let back = Game::from_gcg(&text, kwg, "ENABLE", 1).unwrap_or_else(|e| panic!("{e:#}\n{text}"));
        assert_eq!((back.gcg(), back.scores(), back.seat(), back.is_over()), (text, g.scores(), g.seat(), g.is_over()));
        back
    }

    #[test]
    fn moves_are_read_as_people_write_them() {
        let g = hand(Rule::Double, &["8G CAT"]);
        let read = |t: &str, rack: &str| read_move(t, g.board(), &parse_rack(rack).unwrap(), 7).map(|m| m.gcg(g.board()));
        for t in ["8F SCAT", "8F.SCAT", "8f scat", "SCAT 8F", "8F S...", "8F.S(CAT)", "  8f   scat "] {
            assert_eq!(read(t, "AEINRST").unwrap(), "8F S...", "{t}");
        }
        // The rack has no S, so its blank is one; the best square for it.
        assert_eq!(read("8f scat", "AEINRT?").unwrap(), "8F s...");
        assert_eq!(read("9C TATTErS", "AETTTR?").map_err(|e| e.to_string()).unwrap_err(), "bad-move the rack AERTTT? does not have the S");
        assert_eq!(read("H7 PAS", "PSXXXXX").unwrap(), "H7 P.S");
        for (t, want) in [("ex ab", "-AB"), ("EXCH AB", "-AB"), ("-AB", "-AB"), ("ex 3", "-3"), ("ex 7", "-ABEINRS"), ("Pass", "-"), ("-", "-")] {
            assert_eq!(read(t, "ABEINRS").unwrap(), want, "{t}");
        }
        for t in ["8P CAT", "8F", "8F DOGS", "1A CAT", "ex Z", "8F S.T."] {
            assert!(read(t, "ABEINRS").is_err(), "{t}");
        }
        for (line, yes) in [("8D WORD", true), ("word 8d", true), ("h8.word", true), ("ex abc", true), ("-ABC", true), ("pass", true), ("-tlim 5", false), ("8D", false), ("two words", false)] {
            assert_eq!(looks_like_move(line), yes, "{line}");
        }
    }

    #[test]
    fn challenges_follow_the_rule_and_the_file_reads_back() {
        let kwg = kwg();
        // A phony comes off, and its tiles stay with the player.
        let mut g = hand(Rule::Double, &["rack CATXYZQ", "8G CATX"]);
        assert!(g.challenge(&kwg).unwrap().starts_with("CATX is not in ENABLE"));
        assert_eq!((g.scores(), g.seat(), g.len()), ([0, 0], 1, 1));
        assert!(g.gcg().contains(">Ann: ACQTXYZ -- -"), "{}", g.gcg());
        round_trip(&g, &kwg);
        // A good word: the challenger's turn, five points, or nothing.
        for (rule, seat, extra, turns) in [(Rule::Double, 0, 0, 2), (Rule::Points(5), 1, 5, 1), (Rule::Single, 1, 0, 1)] {
            let mut g = hand(rule, &["rack CATXYZQ", "8G CAT"]);
            let before = g.scores()[0];
            g.challenge(&kwg).unwrap();
            assert_eq!((g.seat(), g.scores()[0] - before, g.len()), (seat, extra, turns), "{rule:?}");
            round_trip(&g, &kwg);
        }
        assert!(hand(Rule::Void, &["8G CAT"]).challenge(&kwg).is_err());
        // Unknown racks, a count, a pass from a rack nobody saw.
        let g = hand(Rule::Double, &["8G CAT", "ex 3", "8F SCAT", "rack QZ", "ex 3", "pass"]);
        round_trip(&g, &kwg);
        // Six scoreless turns: known racks are taken off.
        let g = hand(Rule::Double, &["rack AAAAAAA", "pass", "rack EEEEEEQ", "pass", "pass", "pass", "pass", "pass"]);
        assert_eq!((g.scores(), g.is_over()), ([-7, -16], true));
        round_trip(&g, &kwg);
    }

    /// Whole games, both sides played by the best static move or a random
    /// one: every tile is there at every turn, the end is added up, and each
    /// file reads back, in the middle of the game too.
    #[test]
    fn dealt_games_count_every_tile_and_read_back() {
        let kwg = kwg();
        for seed in 0..12u64 {
            let mut g = Game::deal(names(), "ENABLE", Rule::Void, seed);
            g.crab = Some(1);
            let mut n = seed;
            while !g.is_over() {
                let s = &g.state;
                let bag = s.bag.as_ref().unwrap().tiles().len();
                assert_eq!(bag, s.in_bag());
                assert_eq!(bag + count(&on_board(&s.board)) + count(&s.racks[0]) + count(&s.racks[1]), 100);
                // Crab's position never has the other rack in it.
                assert_eq!(g.position().racks()[1], [0; 27]);
                assert_eq!(g.position().bag().unwrap(), bag);
                let mut legal = g.position().legal(&kwg).unwrap();
                legal.sort_by_key(|&(_, p)| -p);
                n = n.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let k = if n >> 60 < 13 { 0 } else { (n >> 33) as usize % legal.len() };
                let (a, p) = legal[k];
                let mv = Move::of(a, p);
                // The move as a person types it is the same move.
                let typed = gcg_move(a, g.board());
                assert_eq!(g.read(&typed).unwrap().gcg(g.board()), mv.gcg(g.board()), "{typed}");
                g.play(mv).unwrap();
                if g.len() == 9 {
                    let back = round_trip(&g, &kwg);
                    assert_eq!((back.crab, back.state.racks, back.state.in_bag()), (Some(1), g.state.racks, g.state.in_bag()));
                }
            }
            let out = (0..2).find(|&k| g.state.sizes[k] == 0);
            let raw = g.state.scores;
            if let Some(k) = out {
                assert_eq!(g.scores()[k] - raw[k], 2 * value(&g.state.racks[1 - k]));
            }
            round_trip(&g, &kwg);
            // A turn taken back is the turn that was there.
            let (scores, turns) = (g.scores(), g.len());
            let last = g.turns.iter().rposition(|r| r.before.seat == 0).unwrap();
            let again: Vec<Move> = g.turns[last..].iter().map(|r| r.mv).collect();
            g.undo().unwrap();
            assert!(!g.is_over() && g.seat() == 0 && g.len() == last);
            for mv in again {
                g.play(mv).unwrap();
            }
            assert_eq!((g.scores(), g.len()), (scores, turns));
        }
    }

    #[test]
    fn a_clock_that_runs_out_costs_ten_points_a_minute() {
        let mut g = Game::deal(names(), "ENABLE", Rule::Void, 3);
        g.clock = Some(Clock::new(60_000, 0));
        g.charge(Duration::from_millis(121_000));
        for _ in 0..6 {
            g.play(Move::Pass).unwrap();
        }
        let racks = g.state.racks;
        assert_eq!(g.scores(), [-20 - value(&racks[0]), -value(&racks[1])]);
        round_trip(&g, &kwg());
        for (text, ms) in [("10", 10_000), ("500ms", 500), ("2m", 120_000), ("1:30", 90_000), ("2.5s", 2_500)] {
            assert_eq!(duration(text, 1000).unwrap(), ms, "{text}");
        }
        assert!(duration("soon", 1000).is_err() && duration("0", 1000).is_err() && duration("-5", 1000).is_err());
    }
}
