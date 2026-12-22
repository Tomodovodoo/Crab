//! Positions for the command line: CGP and GCG in, SIU move notation out.
//! A position is always from the side to move: index 0 is the mover.
use anyhow::{Context, Result, anyhow, bail, ensure};
use crab_core::{
    Observation, Player, Rack,
    belief::{pins::{Pins, Shape}, single::plus},
    movegen::{Action, Kwg},
    player::View,
    referee::{Board, DISTRIBUTION, Draw, Placed, Public, PublicMove, Tile, scalar_board, score},
};

pub const LETTERS: &[u8; 27] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ?";

#[derive(Clone, Debug)]
pub struct Position {
    pub board: Board,
    /// Mover's rack, then what is known of the opponent's.
    racks: [Rack; 2],
    /// Mover first.
    pub scores: [i32; 2],
    pub scoreless: u8,
    /// The opponent's last move as the mover saw it, for rack inference.
    pub last: Option<(PublicMove, i32)>,
    /// Player names, mover first, when known (GCG).
    pub names: [String; 2],
    /// What reading the position left out, as `info string ignored <it>`
    /// names it (a last move that cannot be read: `lm`).
    pub ignored: Vec<String>,
    /// The mover's rack is known only in part (`racks[0]` is some of its
    /// tiles): after a move whose mover then drew unknown tiles, or a pass
    /// by an opponent whose rack was known only in part. The rest of the
    /// rack is not in the bag. Nothing searches such a position until
    /// `rack.` completes it. Private: only `from_parts`, `with_rack` and
    /// `play` set it, so every entry point gets the same rule.
    partial: bool,
    /// How many tiles each rack holds (mover first) when the history fixes
    /// it: moves played from a known position, a GCG, or an export's
    /// `-x-crab-rack-size`. `None` for a bare CGP, which keeps Macondo's
    /// convention (at bag 0 the opponent holds the unseen tiles).
    sizes: [Option<u8>; 2],
    /// What the analyst pinned of the opponent's rack beyond the CGP's
    /// opponent field: tiles kept through their last move, drawn after it,
    /// or held either way. A new position starts with none.
    pins: Pins,
}

/// A rack error with `code` in front, unless it already names one (a rack
/// over seven is bad-position rack-too-big from every source).
fn rack_err(e: anyhow::Error, code: &str) -> anyhow::Error {
    let t = format!("{e:#}");
    if t.starts_with("bad-position") { anyhow!(t) } else { anyhow!("{code} {t}") }
}

pub fn parse_rack(text: &str) -> Result<Rack> {
    // Checked before counting: a count past 255 would wrap.
    ensure!(text.len() <= 7, "bad-position rack-too-big: {} tiles in {text}", text.len());
    let mut rack = [0u8; 27];
    for b in text.bytes() {
        let i = match b {
            b'?' | b'.' | b'_' => 26,
            b'A'..=b'Z' => usize::from(b - b'A'),
            b'a'..=b'z' => usize::from(b - b'a'),
            _ => bail!("bad tile {:?} in rack {text}", char::from(b)),
        };
        rack[i] += 1;
    }
    Ok(rack)
}

/// A CGP's operations: each opcode with its operands. In the dash form an
/// operand runs to the next token that is a dash followed by a letter.
pub fn operations(text: &str) -> Vec<(String, Vec<String>)> {
    let text = text.trim();
    if text.is_empty() {
        return Vec::new();
    }
    let dash = |t: &str| t.len() > 1 && t.starts_with('-') && t.as_bytes()[1].is_ascii_alphabetic();
    let mut ops: Vec<(String, Vec<String>)> = Vec::new();
    if text.split_whitespace().next().is_some_and(dash) {
        for t in text.split_whitespace() {
            if dash(t) {
                ops.push((t[1..].to_ascii_lowercase(), Vec::new()));
            } else if let Some(last) = ops.last_mut() {
                last.1.push(t.to_string());
            }
        }
    } else {
        for part in text.split(';') {
            let mut words = part.split_whitespace();
            if let Some(op) = words.next() {
                ops.push((op.to_ascii_lowercase(), words.map(str::to_string).collect()));
            }
        }
    }
    ops
}

/// The lexicon a CGP names, if any.
pub fn cgp_lexicon(text: &str) -> Option<String> {
    let rest: Vec<&str> = text.split_whitespace().skip(4).collect();
    operations(&rest.join(" ")).into_iter().find(|(op, _)| op == "lex").and_then(|(_, a)| a.first().map(|l| l.to_ascii_uppercase()))
}

pub fn rack_text(rack: &Rack) -> String {
    rack.iter()
        .zip(LETTERS)
        .flat_map(|(&n, &c)| std::iter::repeat_n(char::from(c), n.into()))
        .collect()
}

pub fn count(rack: &Rack) -> usize {
    rack.iter().map(|&n| usize::from(n)).sum()
}

/// `parse_board`, for tests.
#[cfg(test)]
pub fn parse_board_for_test(text: &str) -> Result<Board> {
    parse_board(text)
}

fn parse_board(text: &str) -> Result<Board> {
    let mut board = [None; 225];
    let rows: Vec<&str> = text.split('/').collect();
    ensure!(rows.len() == 15, "a CGP board has fifteen rows");
    for (r, row) in rows.iter().enumerate() {
        let (mut c, mut run) = (0usize, 0usize);
        for b in row.bytes() {
            if b.is_ascii_digit() {
                // Checked against the row as it is read: no wrap.
                run = run * 10 + usize::from(b - b'0');
                ensure!(c + run <= 15, "CGP row {row} is not fifteen squares");
                continue;
            }
            c += std::mem::take(&mut run);
            ensure!(c < 15 && b.is_ascii_alphabetic(), "bad CGP row {row}");
            board[15 * r + c] = Some(Tile { letter: b.to_ascii_uppercase() - b'A', blank: b.is_ascii_lowercase() });
            c += 1;
        }
        ensure!(c + run == 15, "CGP row {row} is not fifteen squares");
    }
    Ok(board)
}

pub fn board_text(board: &Board) -> String {
    let rows: Vec<String> = board
        .chunks_exact(15)
        .map(|row| {
            let mut text = String::new();
            let mut run = 0;
            for cell in row {
                match cell {
                    Some(t) => {
                        if run > 0 {
                            text.push_str(&run.to_string());
                            run = 0;
                        }
                        text.push(char::from(if t.blank { b'a' } else { b'A' } + t.letter));
                    }
                    None => run += 1,
                }
            }
            if run > 0 {
                text.push_str(&run.to_string());
            }
            text
        })
        .collect();
    rows.join("/")
}

impl Position {
    /// `board rack0/rack1 score0/score1 zeros [operations]`, operations in
    /// the dash form (`-lex NWL23 -lm 8G.S(CAT)TER 10`) or the deprecated
    /// semicolon form (`lex NWL23; lm 8G.S(CAT)TER 10;`).
    pub fn from_cgp(text: &str, kwg: &Kwg) -> Result<Self> {
        let mut fields = text.split_whitespace();
        let board = parse_board(fields.next().context("empty CGP")?)?;
        let racks = fields.next().context("CGP has no racks")?;
        let (r0, r1) = racks.split_once('/').context("CGP racks need a /")?;
        ensure!(!r1.contains('/'), "unsupported-variant two players only");
        let scores = fields.next().context("CGP has no scores")?;
        let (s0, s1) = scores.split_once('/').context("CGP scores need a /")?;
        let zeros = fields.next().context("CGP has no scoreless count")?;
        let mut pos = Self::from_parts(
            board,
            [parse_rack(r0)?, parse_rack(r1)?],
            [None, None],
            [s0.parse().context("score")?, s1.parse().context("score")?],
            zeros.trim_end_matches(';').parse().context("scoreless turns")?,
            None,
            ["player1".into(), "player2".into()],
        );
        let rest: Vec<&str> = fields.collect();
        let mut lm: Option<(String, Option<String>)> = None;
        // Crab's size markers may each appear once.
        let mut marked = [false; 2];
        for (op, args) in operations(&rest.join(" ")) {
            let arg = args.first().map(String::as_str).unwrap_or("");
            match op.as_str() {
                "ld" => ensure!(arg.eq_ignore_ascii_case("english"), "unsupported-variant distribution {arg}"),
                "bdn" => ensure!(arg.eq_ignore_ascii_case("CrosswordGame"), "unsupported-variant board {arg}"),
                "var" => ensure!(arg.eq_ignore_ascii_case("classic"), "unsupported-variant {arg}"),
                "bb" => ensure!(arg == "50", "unsupported-variant bingo bonus {arg}"),
                "etl" => ensure!(arg == "7", "unsupported-variant exchange limit {arg}"),
                "oru" => pos.racks[1] = [0; 27],
                // Crab's own export of a rack known only in part.
                "x-crab-rack-size" => {
                    ensure!(!std::mem::replace(&mut marked[0], true), "bad-position x-crab-rack-size given twice");
                    let n: u8 = arg.parse().ok().filter(|n| (1..=7).contains(n)).with_context(|| format!("bad-position x-crab-rack-size {arg}"))?;
                    ensure!(usize::from(n) >= count(&pos.racks[0]), "bad-position rack-too-big: x-crab-rack-size {n}, but the rack holds {}", count(&pos.racks[0]));
                    pos.sizes[0] = Some(n);
                }
                // Crab's own: the opponent went out (0), from an export.
                "x-crab-opponent-rack-size" => {
                    ensure!(!std::mem::replace(&mut marked[1], true), "bad-position x-crab-opponent-rack-size given twice");
                    ensure!(arg == "0", "bad-position x-crab-opponent-rack-size {arg}: only 0 (the opponent went out)");
                    ensure!(count(&pos.racks[1]) == 0, "bad-position x-crab-opponent-rack-size 0 with the opponent's tiles known");
                    pos.sizes[1] = Some(0);
                }
                // The last move only informs rack inference: one that cannot
                // be read is left out, never a reason to refuse the position.
                "lm" => lm = Some((arg.to_string(), args.get(1).cloned())),
                // lex is read by the caller to pick the data; the rest
                // (gid, cr, tmr, ti, to, ...) do not change the analysis.
                _ => {}
            }
        }
        pos.partial = !pos.rack_whole();
        // The rack as given fixes the mover's size for a later `rack.` in
        // this position (seven when it is known only in part); an empty
        // rack is unknown and fixes nothing.
        if pos.sizes[0].is_none() && count(&pos.racks[0]) > 0 {
            pos.sizes[0] = pos.mover_size().ok().map(|n| n as u8);
        }
        pos.check()?;
        if let Some((text, points)) = lm {
            match pos.read_last_move(&text, points.as_deref(), kwg) {
                Ok(last) => pos.last = Some(last),
                Err(_) => pos.ignored.push("lm".into()),
            }
        }
        Ok(pos)
    }

    /// A CGP's `lm` with its optional score, checked against this position:
    /// the board shows it, the score agrees, and the tile counts can explain
    /// it. A play written without parentheses whose score disagrees may have
    /// left its through tiles unmarked (older records): the placed squares
    /// are then the ones that give the score.
    fn read_last_move(&self, text: &str, points: Option<&str>, kwg: &Kwg) -> Result<(PublicMove, i32)> {
        let points = points.map(|p| p.trim_end_matches(';').parse::<i32>()).transpose().map_err(|_| anyhow!("bad score"))?;
        let mut read = self.last_move_on_board(text, kwg);
        let unmarked = !text.contains('(') && !text.starts_with("ex.") && !text.starts_with("phony.") && text != "pass";
        let retry = match (&read, points) {
            (Ok((_, scored)), Some(want)) => *scored != want,
            (Err(_), Some(_)) => unmarked,
            _ => false,
        };
        if retry {
            let want = points.unwrap_or(0);
            read = if unmarked {
                self.unmarked_last_move(text, want, kwg).ok_or_else(|| anyhow!("no reading scores {want}"))
            } else {
                Err(anyhow!("the score is not {want}"))
            };
        }
        let (mv, scored) = read?;
        if let PublicMove::Exchange(n) = mv {
            ensure!((1..=7).contains(&n) && self.bag()? >= 7, "no exchange here");
        }
        // The tile counts must explain it, as rack inference will read it.
        // A mover's rack known in part or not at all hides tiles that are
        // unseen but neither the opponent's nor the bag's.
        let mut with = self.clone();
        with.last = Some((mv.clone(), scored));
        let public = with.public();
        let own = Player { rack: with.racks[0], private_history: Vec::<Draw>::new() };
        crab_core::belief::LastMove::of_hiding(&with.observation_any(&public, &own)?, with.hidden()?).map_err(|e| anyhow!("{e:?}"))?;
        Ok((mv, scored))
    }

    /// Which of an unmarked last move's squares were placed: the subsets of
    /// at most seven that give `points`, the largest first.
    fn unmarked_last_move(&self, text: &str, points: i32, kwg: &Kwg) -> Option<(PublicMove, i32)> {
        let (coord, tiles) = text.split_once('.')?;
        let all = main_word_upto(coord, tiles, &self.board, true, 15).ok()?;
        let n = all.len();
        let mut best: Option<Vec<Placed>> = None;
        for mask in 1u32..(1 << n) {
            let k = mask.count_ones() as usize;
            if k > 7 || best.as_ref().is_some_and(|b| b.len() >= k) {
                continue;
            }
            let placed: Vec<Placed> = (0..n).filter(|i| mask & (1 << i) != 0).map(|i| all[i]).collect();
            let mut before = self.board;
            for p in &placed {
                before[usize::from(p.square)] = None;
            }
            if score(&before, &placed, |w| kwg.contains_word(w)).is_ok_and(|s| s == points) && board_is_legal(&before, kwg) {
                best = Some(placed);
            }
        }
        best.map(|p| (PublicMove::Place(p), points))
    }

    /// The tiles nobody has seen from the mover's chair.
    pub fn unseen(&self) -> Result<Rack> {
        let mut unseen = DISTRIBUTION;
        for t in self.board.iter().flatten() {
            let i = if t.blank { 26 } else { usize::from(t.letter) };
            unseen[i] = unseen[i].checked_sub(1).context("the board holds more tiles than the bag has")?;
        }
        for (n, &held) in unseen.iter_mut().zip(&self.racks[0]) {
            *n = n.checked_sub(held).context("the rack holds tiles the board and bag cannot")?;
        }
        Ok(unseen)
    }

    /// Unseen tiles that are on the mover's own rack: its unknown part.
    fn hidden(&self) -> Result<usize> {
        if !self.partial {
            return Ok(0);
        }
        let unseen = count(&self.unseen()?);
        Ok(match self.sizes[0] {
            Some(n) => usize::from(n).saturating_sub(count(&self.racks[0])),
            None => (7 - count(&self.racks[0]).min(7)).min(unseen),
        })
    }

    pub fn opponent_rack_size(&self) -> Result<usize> {
        let left = count(&self.unseen()?).saturating_sub(self.hidden()?);
        Ok(match self.sizes[1] {
            // Never clamped: `check` refuses a size the unseen tiles cannot
            // hold.
            Some(n) => usize::from(n),
            None => left.min(7),
        })
    }

    /// The mover's rack size: fixed by the history, or what the rack and its
    /// unknown part hold.
    fn mover_size(&self) -> Result<usize> {
        Ok(match self.sizes[0] {
            Some(n) => usize::from(n),
            None => count(&self.racks[0]) + self.hidden()?,
        })
    }

    /// How many tiles each rack holds, mover first.
    pub fn rack_sizes(&self) -> Result<[u8; 2]> {
        Ok([self.mover_size()? as u8, self.opponent_rack_size()? as u8])
    }

    pub fn bag(&self) -> Result<usize> {
        let unseen = count(&self.unseen()?);
        let racks = self.hidden()? + self.opponent_rack_size()?;
        unseen.checked_sub(racks).with_context(|| format!("bad-position the racks hold {racks} unseen tiles, but only {unseen} are unseen"))
    }

    /// The one way to make a position from its parts (CGP, GCG): whether the
    /// mover's rack is whole follows `rack_whole`, and the bag is what the
    /// board, the distribution and the known racks leave.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        board: Board, racks: [Rack; 2], sizes: [Option<u8>; 2], scores: [i32; 2], scoreless: u8, last: Option<(PublicMove, i32)>, names: [String; 2],
    ) -> Self {
        let mut pos = Self { board, racks, scores, scoreless, last, names, ignored: Vec::new(), partial: false, sizes, pins: Pins::default() };
        pos.partial = !pos.rack_whole();
        pos
    }

    /// The racks as known: the mover's, then the opponent's known tiles.
    pub fn racks(&self) -> [Rack; 2] {
        self.racks
    }

    /// This position with nothing known of the opponent's rack.
    pub fn without_opponent_tiles(&self) -> Self {
        let mut next = self.clone();
        next.racks[1] = [0; 27];
        next.pins = Pins::default();
        next
    }

    /// The analyst's pins, as set.
    pub fn pins(&self) -> Pins {
        self.pins
    }

    /// This position with `pins` in place of its pins, checked.
    pub fn with_pins(&self, pins: Pins) -> Result<Self> {
        let mut next = self.clone();
        next.pins = pins;
        next.check()?;
        Ok(next)
    }

    /// Everything known of the opponent's rack while the bag holds tiles:
    /// the pins, with the CGP's opponent tiles among the known ones. With
    /// the bag empty the opponent holds every unseen tile, and nothing is
    /// pinned.
    pub fn opponent_pins(&self) -> Pins {
        if self.bag().is_ok_and(|b| b > 0) {
            let mut p = self.pins;
            p.known = std::array::from_fn(|t| p.known[t] + self.racks[1][t]);
            p
        } else {
            Pins::default()
        }
    }

    /// How the opponent's rack was made, when the last move says: tiles
    /// kept through it and drawn after it. Nothing with the bag empty or no
    /// last move to read.
    pub fn opponent_shape(&self) -> Option<Shape> {
        let own = Player { rack: self.racks[0], private_history: Vec::<Draw>::new() };
        let public = self.public();
        let obs = self.observation_any(&public, &own).ok()?;
        crab_core::belief::LastMove::of(&obs).ok().flatten().map(|last| Shape::of(&last))
    }

    /// How many tiles the opponent kept through their last move and drew
    /// after it, from the public move and their rack size alone, for
    /// checking pins whether or not inference can read the move. After
    /// parting with p tiles (a play or exchange) they hold r: while the bag
    /// had tiles their rack before the move was seven, so they drew
    /// r + p - 7; when it had none they drew nothing and held r + p, which
    /// is at most seven. Either way drawn = (r + p) - 7 floored at zero, and
    /// kept = r - drawn, exactly. A pass draws nothing. Nothing before any
    /// last move.
    pub fn opponent_bounds(&self) -> Option<Shape> {
        let parted = match &self.last.as_ref()?.0 {
            PublicMove::Place(tiles) => tiles.len(),
            PublicMove::Exchange(n) => usize::from(*n),
            PublicMove::Pass => 0,
        };
        let r = self.opponent_rack_size().ok()?;
        let drawn = (r + parted).saturating_sub(7).min(parted);
        Some(Shape { kept: r - drawn, drawn })
    }

    /// What is known of the opponent's rack, for display:
    /// `4 kept [Q + 3?], 3 drawn [3?]`, then `, known [AE]` for tiles of
    /// either source. Nothing when nothing is known.
    pub fn opponent_summary(&self) -> Option<String> {
        let p = self.opponent_pins();
        if p.is_empty() {
            return None;
        }
        let part = |tiles: &Rack, n: usize| {
            let unknown = n.saturating_sub(count(tiles));
            match (count(tiles), unknown) {
                (0, u) => format!("{u}?"),
                (_, 0) => rack_text(tiles),
                (_, u) => format!("{} + {u}?", rack_text(tiles)),
            }
        };
        let mut text = match self.opponent_shape() {
            Some(s) => format!("{} kept [{}], {} drawn [{}]", s.kept, part(&p.kept, s.kept), s.drawn, part(&p.drawn, s.drawn)),
            None => {
                let n = self.opponent_rack_size().unwrap_or(7);
                format!("{n} tiles [{}] (no last move: kept and drawn tiles count as known)", part(&plus(&p.kept, &p.drawn), n.saturating_sub(count(&p.known))))
            }
        };
        if count(&p.known) > 0 {
            text += &format!(", known [{}]", rack_text(&p.known));
        }
        Some(text)
    }

    /// This position with the mover's rack given as it stands (`rack.`, the
    /// REPL's `rack`, the bot's rack): whole or partial by `rack_whole`.
    pub fn with_rack(&self, rack: Rack) -> Result<Self> {
        let mut next = self.clone();
        next.racks[0] = rack;
        if let Some(n) = self.sizes[0] {
            ensure!(count(&rack) <= usize::from(n), "bad-position rack-too-big: the mover holds {n} tiles, not {}", count(&rack));
        }
        next.partial = !next.rack_whole();
        // A rack of no fixed size that is whole now fixes it, as a CGP's
        // own rack does.
        if next.sizes[0].is_none() && !next.partial && count(&rack) > 0 {
            next.sizes[0] = Some(count(&rack) as u8);
        }
        next.check()?;
        Ok(next)
    }

    /// A rack given as it stands (CGP, GCG, `rack.`) is whole when it holds
    /// as many tiles as the history says the mover has. With no history
    /// (a bare CGP): seven tiles, or every tile left when the bag is empty
    /// (at most seven unseen beside it, Macondo's convention); a shorter
    /// rack with tiles in the bag is only the tiles known to be held.
    fn rack_whole(&self) -> bool {
        match self.sizes[0] {
            Some(n) => count(&self.racks[0]) == usize::from(n),
            None => count(&self.racks[0]) == 7 || self.unseen().is_ok_and(|u| count(&u) <= 7),
        }
    }

    /// The mover's whole rack must be known to list or search moves.
    /// Why the game is over, if it is: six scoreless turns, or the player
    /// who just moved went out (their rack, fixed by the history, is empty
    /// with the bag empty).
    pub fn game_over(&self) -> Option<String> {
        if self.scoreless >= 6 {
            return Some(format!("{} scoreless turns in a row ended it", self.scoreless));
        }
        self.opponent_out().then(|| "the player who just moved went out".to_string())
    }

    /// The player who just moved holds no tiles with the bag empty: fixed
    /// by the history (or Crab's marker), or, for a bare CGP, by Macondo's
    /// convention (a whole mover rack holds every unseen tile).
    fn opponent_out(&self) -> bool {
        match self.sizes[1] {
            Some(n) => n == 0,
            None => {
                !self.partial
                    && count(&self.racks[0]) > 0
                    && self.bag().is_ok_and(|b| b == 0)
                    && self.opponent_rack_size().is_ok_and(|n| n == 0)
            }
        }
    }

    /// Nothing is listed, searched or played once the game is over.
    pub fn live(&self) -> Result<()> {
        match self.game_over() {
            // SIU's answer, as macondo-zig gives it; NDJSON reads the
            // `game-over:` prefix as its own code.
            Some(why) => bail!("bad-position game-over: {why}"),
            None => Ok(()),
        }
    }

    pub fn whole_rack(&self) -> Result<()> {
        self.live()?;
        ensure!(count(&self.racks[0]) > 0, "bad-position no-rack: the mover's rack is unknown");
        ensure!(
            !self.partial,
            "bad-position no-rack: only {} of the mover's tiles are known ({}); give the whole rack with rack.<tiles>",
            count(&self.racks[0]), rack_text(&self.racks[0])
        );
        Ok(())
    }

    /// Every tile accounted for: racks of at most seven, nothing held or
    /// placed beyond the distribution, the opponent's known tiles among the
    /// unseen, and a last exchange only from a bag that allowed one.
    pub fn check(&self) -> Result<()> {
        // A finished game is a position too (it loads and replays); `live`
        // refuses to list, search or play on it.
        ensure!(count(&self.racks[0]) <= 7, "bad-position rack-too-big: the mover holds {} tiles", count(&self.racks[0]));
        ensure!(count(&self.racks[1]) <= 7, "bad-position rack-too-big: the opponent holds {} tiles", count(&self.racks[1]));
        let unseen = self.unseen().map_err(|e| anyhow!("bad-position bad-tiles: {e:#}"))?;
        for (u, k) in unseen.iter().zip(&self.racks[1]) {
            ensure!(k <= u, "bad-position bad-tiles: the opponent's known tiles are not unseen");
        }
        // A rack never holds more than the history says it does, and both
        // racks fit within the unseen tiles with a bag of zero or more.
        for (seat, who) in [(0, "mover"), (1, "opponent")] {
            if let Some(n) = self.sizes[seat] {
                ensure!(
                    count(&self.racks[seat]) <= usize::from(n),
                    "bad-position rack-too-big: the history leaves the {who} {n} tiles, not {} ({})",
                    count(&self.racks[seat]), rack_text(&self.racks[seat])
                );
            }
        }
        let bag = self.bag()?;
        // The opponent's known tiles fit the tiles left for their rack once
        // the mover's (marked or fixed) size is taken out.
        ensure!(
            count(&self.racks[1]) <= self.opponent_rack_size()?,
            "bad-position rack-too-big: the opponent's known tiles {} are more than the {} left for their rack",
            rack_text(&self.racks[1]), self.opponent_rack_size()?
        );
        // A player always refills to seven while the bag has tiles, so a
        // smaller known size (Crab's -x-crab-rack-size, or the history)
        // needs an empty bag.
        for (seat, who) in [(0, "mover"), (1, "opponent")] {
            if let Some(n) = self.sizes[seat] {
                ensure!(n <= 7, "bad-position the {who}'s rack size {n} is more than seven");
                ensure!(n == 7 || bag == 0, "bad-position the {who} holds {n} tiles with {bag} in the bag: racks refill to seven");
            }
        }
        if let Some((PublicMove::Exchange(n), _)) = &self.last {
            ensure!((1..=7).contains(n), "bad-position bad-last-move exchange of {n}");
            ensure!(self.bag()? >= 7, "bad-position bad-last-move exchange with {} in the bag", self.bag()?);
        }
        // The pins and the CGP's opponent tiles fit what the opponent
        // kept, drew and holds.
        if !self.pins.is_empty() {
            let mut all = self.pins;
            all.known = plus(&all.known, &self.racks[1]);
            crab_core::belief::pins::check(&all, &self.unseen()?, self.opponent_rack_size()?, self.opponent_bounds())
                .map_err(|why| anyhow!("bad-position opponent-pins: {why}"))?;
        }
        Ok(())
    }

    /// The CGP. A rack known only in part carries `-x-crab-rack-size N`
    /// (the mover's true rack size), which a reload honours, so the export
    /// stays partial; other readers ignore the operation.
    pub fn cgp(&self) -> String {
        let mut text = format!(
            "{} {}/{} {}/{} {}",
            board_text(&self.board),
            rack_text(&self.racks[0]),
            rack_text(&self.racks[1]),
            self.scores[0],
            self.scores[1],
            self.scoreless
        );
        // The mover's size when the plain fields lose it: a rack known only
        // in part, or a known size under seven.
        // Never a size of 0: a finished game says so with the opponent's
        // marker, and a live mover holds tiles.
        if self.partial || self.sizes[0].is_some_and(|n| n < 7) {
            if let Ok(n) = self.mover_size().map(|n| n.min(7)) {
                if n > 0 {
                    text += &format!(" -x-crab-rack-size {n}");
                }
            }
        }
        // A player who went out: the empty rack would read as unknown.
        if self.opponent_out() {
            text += " -x-crab-opponent-rack-size 0";
        }
        text
    }

    /// The CGP with its lexicon and, when known, the last move:
    /// `... -lex NWL23 -lm 8G.S(CAT)TER 10`.
    pub fn cgp_with(&self, lexicon: &str) -> String {
        let mut text = format!("{} -lex {lexicon}", self.cgp());
        match &self.last {
            Some((PublicMove::Place(placed), points)) => {
                let mut before = self.board;
                for p in placed {
                    before[usize::from(p.square)] = None;
                }
                let action = from_referee(crab_core::referee::Action::Place(placed.clone()));
                text += &format!(" -lm {} {points}", siu_move(action, &before));
            }
            Some((PublicMove::Exchange(n), _)) => text += &format!(" -lm ex.{n} 0"),
            Some((PublicMove::Pass, _)) => text += " -lm pass 0",
            None => {}
        }
        text
    }

    pub fn scalar(&self) -> [u8; 225] {
        scalar_board(&self.board)
    }

    pub fn public(&self) -> Public {
        Public {
            board: self.board,
            scores: self.scores,
            turn: 0,
            scoreless: self.scoreless,
            terminal: false,
            history: self.last.clone().into_iter().collect(),
        }
    }

    /// The mover's view, with the last move when the tile counts allow an
    /// inference from it.
    /// The top `n` moves by static equity, as a listing shows them: of the
    /// known tiles alone for a rack known only in part, and with no
    /// exchange when fewer than seven tiles are in the true bag (the
    /// generator's view counts the unknown tiles as unseen).
    pub fn listing(&self, kwg: &Kwg, klv: &crab_core::klv::Klv, n: usize) -> Result<Vec<crab_core::player::Candidate>> {
        let view = self.listing_view()?;
        let bag = self.bag()?;
        let mut rows = crab_core::player::static_field(kwg, klv, &view, if bag >= 7 { n } else { usize::MAX >> 1 });
        rows.retain(|c| bag >= 7 || !matches!(c.action, Action::Exchange(_)));
        rows.truncate(n);
        Ok(rows)
    }

    /// Searches need the whole rack (no-rack otherwise).
    pub fn view(&self) -> Result<View> {
        self.whole_rack()?;
        self.listing_view()
    }

    /// The view a move listing reads: the known tiles alone when the rack is
    /// known only in part, with the true bag (the unknown tiles are on the
    /// rack, not in the bag), so an exchange is listed only with seven or
    /// more in it. Never for a search.
    pub fn listing_view(&self) -> Result<View> {
        self.live()?;
        ensure!(count(&self.racks[0]) > 0, "bad-position no-rack: the mover's rack is unknown");
        let own = Player { rack: self.racks[0], private_history: Vec::<Draw>::new() };
        let mut public = self.public();
        // A last move the tile counts cannot explain is dropped, not fatal.
        if crab_core::belief::LastMove::of(&self.observation_any(&public, &own)?).is_err() {
            public.history.clear();
        }
        let obs = self.observation_any(&public, &own)?;
        Ok(View::of(&obs))
    }

    /// What a read of the opponent's last leave sees (`go infer`): the
    /// listing view, also when the mover's rack is unknown. A read needs
    /// only the last move and the tiles the mover cannot see, which then
    /// include the mover's own unknown tiles, as Macondo's reads do: to the
    /// read they are bag, the pool the opponent's rack was drawn from.
    pub fn read_view(&self) -> Result<View> {
        self.live()?;
        let own = Player { rack: self.racks[0], private_history: Vec::<Draw>::new() };
        let public = self.public();
        let last = crab_core::belief::LastMove::of_hiding(&self.observation_any(&public, &own)?, self.hidden()?).ok().flatten();
        // The view's own reading of the history assumes a whole rack, so it
        // is built without it and given the last move read above.
        let bare = Public { history: Vec::new(), ..public };
        Ok(View { last, ..View::of(&self.observation_any(&bare, &own)?) })
    }

    /// Whether any of the opponent's tiles are known: pins, the CGP's
    /// opponent rack, or tiles the history shows they kept. Unlike
    /// `opponent_pins`, also with the bag empty.
    pub fn knows_opponent_rack(&self) -> bool {
        !self.pins.is_empty() || self.racks[1].iter().any(|&n| n > 0)
    }

    /// What a search sees. Every search reads the position through here or
    /// `view`, so a rack known only in part is refused (no-rack) whatever
    /// the interface.
    pub fn observation<'a>(&self, public: &'a Public, own: &'a Player<Vec<Draw>>) -> Result<Observation<'a, Public, Vec<Draw>>> {
        self.whole_rack()?;
        self.observation_any(public, own)
    }

    /// `observation` without the whole-rack check, for reading a last move
    /// only; the bag leaves out the mover's unknown tiles.
    fn observation_any<'a>(&self, public: &'a Public, own: &'a Player<Vec<Draw>>) -> Result<Observation<'a, Public, Vec<Draw>>> {
        Ok(Observation {
            public,
            own,
            unseen: self.unseen()?,
            opponent_rack_size: self.opponent_rack_size()?,
            bag_size: self.bag()?,
        })
    }

    /// Every legal action with its score, as the generator gives them: of
    /// the known tiles alone when the rack is known only in part (a move
    /// listing; searches refuse such a rack in `view`). No exchange with
    /// fewer than seven in the true bag.
    pub fn legal(&self, kwg: &Kwg) -> Result<Vec<(Action, i32)>> {
        self.live()?;
        ensure!(count(&self.racks[0]) > 0, "bad-position no-rack: the mover's rack is unknown");
        let bag = self.bag()?;
        Ok(crab_core::movegen::generate(kwg, &self.scalar(), &[self.racks[0]], bag)
            .into_iter()
            // No exchange with fewer than seven tiles in the bag, whatever
            // the generator was told.
            .filter(|m| bag >= 7 || !matches!(m.action, Action::Exchange(_)))
            .map(|m| (m.action, m.score))
            .collect())
    }

    /// Read a move in SIU, GCG or dotted notation and find it among the
    /// legal moves.
    pub fn find_move(&self, text: &str, kwg: &Kwg) -> Result<(Action, i32)> {
        let wanted = normalize(text, &self.board)?;
        self.legal(kwg)?
            .into_iter()
            .find(|&(a, _)| canonical(a, &self.board) == wanted)
            .ok_or_else(|| anyhow!("bad-move {text}"))
    }

    /// Play the mover's move: the opponent moves next. The drawn tiles are
    /// unknown, so the new mover's rack is what is known of it.
    pub fn play(&self, action: Action, points: i32) -> Self {
        let mut next = self.clone();
        let public_move = match action {
            Action::Place(slots) => {
                let placed: Vec<Placed> = crab_core::lanes::placed_tiles(&slots)
                    .map(|(square, byte)| Placed {
                        square: square as u8,
                        tile: Tile { letter: (byte & 127) - 1, blank: byte & 128 != 0 },
                    })
                    .collect();
                for p in &placed {
                    next.board[usize::from(p.square)] = Some(p.tile);
                }
                PublicMove::Place(placed)
            }
            Action::Exchange(r) => PublicMove::Exchange(r.iter().sum()),
            Action::Pass => PublicMove::Pass,
        };
        // The new mover holds what was known of their rack, in full only
        // when all of it was known; the player who just moved kept tiles the
        // new mover cannot see.
        // Pinned tiles are on the opponent's rack too.
        let theirs = plus(&self.racks[1], &self.pins.total());
        let whole = self.opponent_rack_size().is_ok_and(|n| count(&theirs) >= n);
        // Rack sizes follow the history: the mover drew as many as they
        // placed, as far as the bag allowed.
        let placed = match action {
            Action::Place(slots) => crab_core::lanes::placed_tiles(&slots).count(),
            _ => 0,
        };
        let mover_after = self.mover_size().ok().zip(self.bag().ok()).map(|(n, bag)| (n - placed.min(n) + placed.min(bag)) as u8);
        let opponent = self.opponent_rack_size().ok().map(|n| n as u8);
        next.sizes = [opponent, mover_after];
        next.racks = [theirs, [0; 27]];
        next.pins = Pins::default();
        next.partial = !whole;
        next.scores = [self.scores[1], self.scores[0] + points];
        next.scoreless = if points == 0 { self.scoreless + 1 } else { 0 };
        next.last = Some((public_move, points));
        next.names = [self.names[1].clone(), self.names[0].clone()];
        next
    }

    /// The `lm` move of a CGP: tiles already on this board, played by the
    /// opponent just before this position; `phony.<coord>.<tiles>` for one
    /// challenged off (not on the board, worth nothing).
    fn last_move_on_board(&self, text: &str, kwg: &Kwg) -> Result<(PublicMove, i32)> {
        let bad = |why: &str| anyhow!("bad-position bad-last-move {text}{why}");
        if text == "pass" {
            return Ok((PublicMove::Pass, 0));
        }
        if let Some(tiles) = text.strip_prefix("ex.") {
            let n = match tiles.parse::<u8>() {
                Ok(n) => n,
                Err(_) => {
                    ensure!(tiles.bytes().all(|b| b.is_ascii_uppercase() || b == b'?'), bad(""));
                    count(&parse_rack(tiles).map_err(|_| bad(""))?).min(255) as u8
                }
            };
            ensure!((1..=7).contains(&n), bad(": an exchange is of one to seven tiles"));
            return Ok((PublicMove::Exchange(n), 0));
        }
        if let Some(rest) = text.strip_prefix("phony.") {
            let (coord, tiles) = rest.split_once('.').ok_or_else(|| bad(""))?;
            main_word(coord, tiles, &self.board, false).map_err(|_| bad(": the phony's squares are not free"))?;
            return Ok((PublicMove::Pass, 0));
        }
        let (coord, tiles) = text.split_once('.').ok_or_else(|| bad(""))?;
        let placed = main_word(coord, tiles, &self.board, true).map_err(|_| bad(": the board does not show it"))?;
        let mut before = self.board;
        for p in &placed {
            before[usize::from(p.square)] = None;
        }
        let points = score(&before, &placed, |w| kwg.contains_word(w)).map_err(|e| bad(&format!(": {e}")))?;
        Ok((PublicMove::Place(placed), points))
    }
}

/// A board a game could have reached: empty, or covering the centre with
/// every run of two or more tiles a word and no tile standing alone.
fn board_is_legal(board: &Board, kwg: &Kwg) -> bool {
    if board.iter().all(Option::is_none) {
        return true;
    }
    if board[112].is_none() {
        return false;
    }
    let mut in_word = [false; 225];
    for down in [false, true] {
        for line in 0..15 {
            let at = |i: usize| if down { i * 15 + line } else { line * 15 + i };
            let mut i = 0;
            while i < 15 {
                if board[at(i)].is_none() {
                    i += 1;
                    continue;
                }
                let start = i;
                let mut word = Vec::new();
                while i < 15 && let Some(t) = board[at(i)] {
                    word.push(b'A' + t.letter);
                    i += 1;
                }
                if word.len() >= 2 {
                    if !kwg.contains_word(&word) {
                        return false;
                    }
                    for j in start..i {
                        in_word[at(j)] = true;
                    }
                }
            }
        }
    }
    (0..225).all(|q| board[q].is_none() || in_word[q])
}

fn tile_char(t: Tile) -> char {
    char::from(if t.blank { b'a' } else { b'A' } + t.letter)
}

/// Squares a coordinate covers, with each square's letter or `None` for a
/// tile already on the board (written in parentheses).
/// The squares a written play covers, each with its letter and whether the
/// play puts a tile there, checked against `board`: through tiles, in
/// parentheses or as letters or `.` on occupied squares, must be the board's;
/// parentheses must pair, and the word must stay on the board.
fn squares_of(text: &str, board: &Board) -> Result<Vec<(usize, char, bool)>> {
    let (coord, word) = text.split_once('.').or_else(|| text.split_once(' ')).context("bad-move: expected COORD.WORD")?;
    let (row, col, down) = parse_coord(coord)?;
    let mut out = Vec::new();
    let mut through = false;
    for ch in word.chars() {
        match ch {
            '(' => {
                ensure!(!through, "bad-move {text}: nested parentheses");
                through = true;
                continue;
            }
            ')' => {
                ensure!(through, "bad-move {text}: unpaired parenthesis");
                through = false;
                continue;
            }
            _ => {}
        }
        let i = out.len();
        let (r, c) = if down { (row + i, col) } else { (row, col + i) };
        ensure!(r < 15 && c < 15, "bad-move {text}: off the board");
        let sq = r * 15 + c;
        ensure!(ch == '.' || ch.is_ascii_alphabetic(), "bad-move {text}: {ch:?} is not a tile");
        match board[sq] {
            Some(on) => ensure!(
                ch == '.' || ch.eq_ignore_ascii_case(&tile_char(on)),
                "bad-move {text}: the board has {} where it shows {ch}", tile_char(on)
            ),
            None => ensure!(!through && ch != '.', "bad-move {text}: no tile on the board under {ch}"),
        }
        out.push((sq, ch, board[sq].is_none()));
    }
    ensure!(!through, "bad-move {text}: unpaired parenthesis");
    Ok(out)
}

/// `8D` (row first: across) or `D8` (column first: down).
pub fn parse_coord(coord: &str) -> Result<(usize, usize, bool)> {
    let c = coord.to_ascii_uppercase();
    let digits: String = c.chars().filter(char::is_ascii_digit).collect();
    let letters: String = c.chars().filter(char::is_ascii_alphabetic).collect();
    ensure!(letters.len() == 1 && !digits.is_empty() && digits.len() + 1 == c.len(), "bad-move: coordinate {coord}");
    let row: usize = digits.parse::<usize>()?.checked_sub(1).context("bad-move: row 0")?;
    let col = usize::from(letters.as_bytes()[0] - b'A');
    ensure!(row < 15 && col < 15, "bad-move: coordinate {coord}");
    Ok((row, col, c.starts_with(|ch: char| ch.is_ascii_alphabetic())))
}

/// SIU notation: `8G.S(CAT)TER`, `ex.ABC`, `pass`.
pub fn siu_move(action: Action, board: &Board) -> String {
    match action {
        Action::Pass => "pass".into(),
        Action::Exchange(r) => format!("ex.{}", rack_text(&r)),
        Action::Place(slots) => {
            let placed: Vec<(usize, char)> = crab_core::lanes::placed_tiles(&slots)
                .map(|(sq, byte)| (sq, char::from(if byte & 128 != 0 { b'a' } else { b'A' } + (byte & 127) - 1)))
                .collect();
            let (first, last) = (placed[0].0, placed[placed.len() - 1].0);
            // A single tile reads along the longer word it makes.
            let down = if first == last {
                let horiz = |s: usize| board[s].is_some();
                let left = first % 15 > 0 && horiz(first - 1);
                let right = first % 15 < 14 && horiz(first + 1);
                let up = first >= 15 && horiz(first - 15);
                let below = first + 15 < 225 && horiz(first + 15);
                !(left || right) && (up || below)
            } else {
                first % 15 == last % 15
            };
            let step = if down { 15 } else { 1 };
            // Extend over tiles already on the board at both ends.
            let mut start = first;
            while (if down { start >= 15 } else { start % 15 > 0 }) && board[start - step].is_some() {
                start -= step;
            }
            let mut end = last;
            while (if down { end + 15 < 225 } else { end % 15 < 14 }) && board[end + step].is_some() {
                end += step;
            }
            let mut word = String::new();
            let mut open = false;
            for sq in (start..=end).step_by(step) {
                match placed.iter().find(|p| p.0 == sq) {
                    Some(&(_, ch)) => {
                        if open {
                            word.push(')');
                            open = false;
                        }
                        word.push(ch);
                    }
                    None => {
                        if !open {
                            word.push('(');
                            open = true;
                        }
                        word.push(board[sq].map(tile_char).unwrap_or('?'));
                    }
                }
            }
            if open {
                word.push(')');
            }
            let (row, col) = (start / 15 + 1, char::from(b'A' + (start % 15) as u8));
            if down { format!("{col}{row}.{word}") } else { format!("{row}{col}.{word}") }
        }
    }
}

/// A rollout's move as SIU writes it, from the spelling recorded on the
/// board it was made on (`result followups`, `result lanes`): the same text
/// `siu_move` writes on that board.
pub fn siu_ply_move(m: &crab_core::player::plystats::PlyMove) -> String {
    let Some(sp) = m.spelled else { return siu_move(m.action, &[None; 225]) };
    let ch = |b: u8| char::from(if b & 128 != 0 { b'a' } else { b'A' } + (b & 127) - 1);
    let mut word = String::new();
    let mut open = false;
    for k in 0..usize::from(sp.len) {
        let new = sp.new >> k & 1 == 1;
        if new == open {
            word.push(if open { ')' } else { '(' });
            open = !open;
        }
        word.push(ch(sp.tiles[k]));
    }
    if open {
        word.push(')');
    }
    let start = usize::from(sp.start);
    let (row, col) = (start / 15 + 1, char::from(b'A' + (start % 15) as u8));
    if sp.down { format!("{col}{row}.{word}") } else { format!("{row}{col}.{word}") }
}

/// Board bytes (1..=26, bit 7 for a blank), as crab-core keeps a board.
#[cfg(test)]
pub fn board_bytes(board: &Board) -> [u8; 225] {
    let mut out = [0u8; 225];
    for (o, t) in out.iter_mut().zip(board) {
        if let Some(t) = t {
            *o = (t.letter + 1) | if t.blank { 128 } else { 0 };
        }
    }
    out
}

/// GCG notation for the same move: `8G SCATTER`, `-ABC`, `-`.
pub fn gcg_move(action: Action, board: &Board) -> String {
    match action {
        Action::Pass => "-".into(),
        Action::Exchange(r) => format!("-{}", rack_text(&r)),
        Action::Place(_) => siu_move(action, board).replacen('.', " ", 1).replace(['(', ')'], ""),
    }
}

/// A comparable key: coordinate, then the letters of newly placed tiles at
/// their squares; or the exchanged tiles; or pass.
fn canonical(action: Action, board: &Board) -> String {
    match action {
        Action::Pass => "pass".into(),
        Action::Exchange(r) => format!("ex.{}", rack_text(&r)),
        Action::Place(slots) => {
            let mut tiles: Vec<(usize, char)> = crab_core::lanes::placed_tiles(&slots)
                .map(|(sq, byte)| (sq, char::from(if byte & 128 != 0 { b'a' } else { b'A' } + (byte & 127) - 1)))
                .collect();
            tiles.sort();
            let _ = board;
            tiles.iter().map(|(s, c)| format!("{s}{c}")).collect::<Vec<_>>().join(",")
        }
    }
}

/// Accept `8G.S(CAT)TER`, `8G.SCATTER` with through letters bare or as
/// dots, `8G SCATTER`, `ex.ABC`, `-ABC`, `exch ABC`, `pass`, `-`.
fn normalize(text: &str, board: &Board) -> Result<String> {
    let t = text.trim();
    if matches!(t.to_ascii_lowercase().as_str(), "pass" | "-" | "(pass)") {
        return Ok("pass".into());
    }
    for prefix in ["ex.", "exch.", "exch ", "ex ", "-"] {
        if let Some(tiles) = t.strip_prefix(prefix) {
            ensure!(!tiles.is_empty() && !tiles.bytes().all(|b| b.is_ascii_digit()), "bad-move: exchange tiles");
            return Ok(format!("ex.{}", rack_text(&parse_rack(&tiles.to_ascii_uppercase())?)));
        }
    }
    let t = t.replacen(' ', ".", 1);
    let tiles: Vec<(usize, char)> = squares_of(&t, board)?.into_iter().filter(|s| s.2).map(|(sq, ch, _)| (sq, ch)).collect();
    ensure!(!tiles.is_empty(), "bad-move: {text} places no tile");
    Ok(tiles.iter().map(|(s, c)| format!("{s}{c}")).collect::<Vec<_>>().join(","))
}

/// One turn of a loaded game: the position before the move, and the move.
#[derive(Clone, Debug)]
pub struct Turn {
    pub before: Position,
    /// The move, when its tiles are known (not an exchange given as a count).
    pub played: Option<(Action, i32)>,
    /// The move as recorded; empty for the position after the last move.
    pub text: String,
    /// Who is to move: 0 for `#player1`, 1 for `#player2`.
    pub seat: usize,
    /// The file's lines for this turn: the move, then what followed it (a
    /// challenge, notes, the points at the end of the game).
    pub lines: Vec<String>,
}

/// A GCG file's text. Files from older programs may write names in
/// Latin-1; only names can hold such bytes, so they are read lossily.
pub fn read_gcg(path: &str) -> Result<String> {
    let bytes = std::fs::read(path).map_err(|e| anyhow!("bad-position cannot read {path}: {e}"))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// A GCG `#lexicon`, named the way the word lists are: editions written
/// with the year in full (`NWL2023`, `CSW2024`) become `NWL23`, `CSW24`.
pub fn gcg_lexicon(text: &str) -> Option<String> {
    let lex = text.lines().find_map(|l| l.trim().strip_prefix("#lexicon"))?.trim().to_ascii_uppercase();
    if lex.is_empty() {
        return None;
    }
    let digits = lex.len() - lex.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    Some(if digits == 4 && lex[lex.len() - 4..].starts_with("20") {
        format!("{}{}", &lex[..lex.len() - 4], &lex[lex.len() - 2..])
    } else {
        lex
    })
}

/// A GCG rack: `_` (version 1.3) is a tile nobody saw, not a blank.
fn gcg_rack(text: &str) -> Result<Rack> {
    parse_rack(&text.replace('_', "")).map_err(|e| rack_err(e, "bad-position"))
}

/// `+12`, `-5`, `12`.
fn signed(field: Option<&&str>, what: &str) -> Result<i32> {
    let f = field.with_context(|| format!("bad-position GCG event without {what}"))?;
    f.trim_start_matches('+').parse::<i32>().map_err(|_| anyhow!("bad-position GCG {what} {f}"))
}

/// A GCG file replayed on the board. Each move becomes a turn whose position
/// has the mover's rack from the event line; the last turn is the state after
/// every event, end-of-game ones included. Recorded scores and totals must
/// agree with the board.
pub fn load_gcg(text: &str, kwg: &Kwg) -> Result<Vec<Turn>> {
    let mut names = [String::from("player1"), String::from("player2")];
    let mut nick = [String::new(), String::new()];
    let mut final_racks: [Option<Rack>; 2] = [None, None];
    let mut board: Board = [None; 225];
    let mut scores = [0i32; 2];
    let mut scoreless = 0u8;
    let mut last: Option<(PublicMove, i32)> = None;
    let mut turns: Vec<Turn> = Vec::new();
    // The state before the last placement, restored if it is withdrawn.
    let mut before_play: Option<(usize, Board, [i32; 2], u8, Option<(PublicMove, i32)>, [u8; 2])> = None;
    // Each seat's rack size, by seat: seven, less what each placement used
    // beyond what the bag could refill.
    let mut sizes = [7u8; 2];
    let mut next_seat = 0usize;
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        let at = |e: anyhow::Error| anyhow!("{e:#} (GCG line {})", n + 1);
        if let Some(rest) = line.strip_prefix("#player1 ").or_else(|| line.strip_prefix("#player2 ")) {
            let seat = usize::from(line.starts_with("#player2"));
            let mut parts = rest.splitn(2, ' ');
            nick[seat] = parts.next().unwrap_or("").to_string();
            names[seat] = parts.next().unwrap_or(&nick[seat]).trim().to_string();
            continue;
        }
        if let Some(enc) = line.strip_prefix("#character-encoding") {
            let enc = enc.trim().to_ascii_uppercase();
            ensure!(matches!(enc.as_str(), "UTF-8" | "UTF8"), "bad-position GCG character encoding {enc}: only UTF-8 is read");
            continue;
        }
        if let Some(rest) = line.strip_prefix("#rack1 ").or_else(|| line.strip_prefix("#rack2 ")) {
            let seat = usize::from(line.starts_with("#rack2"));
            final_racks[seat] = Some(gcg_rack(rest.trim()).map_err(at)?);
            continue;
        }
        let Some(event) = line.strip_prefix('>') else {
            if let Some(turn) = turns.last_mut().filter(|_| !line.is_empty()) {
                turn.lines.push(line.to_string());
            }
            continue;
        };
        let (who, rest) = event.split_once(':').context("bad-position GCG event without a colon").map_err(at)?;
        let who = who.trim();
        let seat = if who == nick[1] && nick[1] != nick[0] { 1 } else if who == nick[0] { 0 } else { next_seat };
        let mut fields: Vec<&str> = rest.split_whitespace().collect();
        ensure!(!fields.is_empty(), "bad-position empty GCG event (GCG line {})", n + 1);
        // A pass, an exchange or a withdrawal from a rack nobody saw.
        if fields[0].starts_with('-') {
            fields.insert(0, "");
        }
        let check_total = |scores: &[i32; 2], field: Option<&&str>| -> Result<()> {
            if let Some(t) = field {
                let total: i32 = t.parse().map_err(|_| anyhow!("bad-position GCG total {t}"))?;
                ensure!(total == scores[seat], "bad-position GCG total {total} for {who}, the moves give {}", scores[seat]);
            }
            Ok(())
        };
        // Events that move no tiles: end-of-game rack points `(TILES) +n`,
        // and `RACK (challenge) +n`, `RACK (time) -n`, `RACK (TILES) -n`.
        let special = if fields[0].starts_with('(') { Some(1) } else if fields.get(1).is_some_and(|f| f.starts_with('(')) { Some(2) } else { None };
        if let Some(k) = special {
            scores[seat] += signed(fields.get(k), "points").map_err(at)?;
            check_total(&scores, fields.get(k + 1)).map_err(at)?;
            if let Some(turn) = turns.last_mut() {
                turn.lines.push(line.to_string());
            }
            continue;
        }
        let rack = gcg_rack(fields[0]).map_err(at)?;
        let what = fields.get(1).copied().unwrap_or("-");
        if what == "--" {
            // The last placement came off the board: its turn scored nothing.
            let (owner, b, sc, zeros, prior, sz) = before_play.take().context("bad-position withdrawn phony without a play").map_err(at)?;
            ensure!(owner == seat, "bad-position {who} withdrew the other player's play (GCG line {})", n + 1);
            board = b;
            scores = sc;
            sizes = sz;
            scoreless = zeros + 1;
            let _ = prior;
            last = Some((PublicMove::Pass, 0));
            check_total(&scores, fields.get(3)).map_err(at)?;
            if let Some(turn) = turns.last_mut() {
                turn.lines.push(line.to_string());
            }
            continue;
        }
        let pos = Position::from_parts(
            board, [rack, [0; 27]], [Some(sizes[seat]), Some(sizes[1 - seat])], [scores[seat], scores[1 - seat]], scoreless, last.clone(),
            [names[seat].clone(), names[1 - seat].clone()],
        );
        pos.check().map_err(at)?;
        // No turn after the game has ended (withdrawals and end-of-game
        // points are settled above).
        pos.live().map_err(at)?;
        before_play = None;
        // A pass or an exchange scores nothing.
        let zero = |k: usize| -> Result<()> {
            if fields.get(k).is_some() {
                let p = signed(fields.get(k), "score")?;
                ensure!(p == 0, "bad-position {who} scored {p} on a turn that places no tile (GCG line {})", n + 1);
            }
            Ok(())
        };
        let (played, public, points, label, total_at) = if what == "-" {
            zero(2).map_err(at)?;
            (Some((Action::Pass, 0)), PublicMove::Pass, 0, "pass".to_string(), 3)
        } else if let Some(tiles) = what.strip_prefix('-') {
            let bag = pos.bag().map_err(at)?;
            ensure!(bag >= 7, "bad-position {who} exchanged with {bag} in the bag (GCG line {})", n + 1);
            if tiles.bytes().all(|b| b.is_ascii_digit()) {
                // A count only: which tiles went back is not recorded.
                let k: u8 = tiles.parse().map_err(|_| anyhow!("bad-position exchange {what}")).map_err(at)?;
                ensure!((1..=7).contains(&k), "bad-position exchange of {k} (GCG line {})", n + 1);
                ensure!(count(&rack) == 0 || usize::from(k) <= count(&rack), "bad-position {who} exchanged {k} tiles from a rack of {} (GCG line {})", count(&rack), n + 1);
                zero(2).map_err(at)?;
                (None, PublicMove::Exchange(k), 0, format!("ex.{k}"), 3)
            } else {
                let r = parse_rack(tiles).map_err(|e| rack_err(e, "bad-position")).map_err(at)?;
                ensure!(rack.iter().zip(&r).all(|(h, x)| x <= h), "bad-position {who} exchanged tiles not on the rack (GCG line {})", n + 1);
                zero(2).map_err(at)?;
                (Some((Action::Exchange(r), 0)), PublicMove::Exchange(count(&r) as u8), 0, format!("ex.{}", rack_text(&r)), 3)
            }
        } else {
            let word = fields.get(2).context("bad-position GCG play without a word").map_err(at)?;
            let text = format!("{what} {word}");
            let recorded = signed(fields.get(3), "score").map_err(at)?;
            let key = normalize(&text, &board).map_err(at)?;
            let found = pos.legal(kwg)?.into_iter().find(|&(a, _)| canonical(a, &board) == key);
            let (action, points) = match found {
                Some((a, p)) => {
                    ensure!(p == recorded, "bad-position {text} scores {p}, recorded {recorded} (GCG line {})", n + 1);
                    (a, p)
                }
                // A phony: placed as recorded, to be withdrawn or kept. Only
                // the dictionary is relaxed: the squares, the rack and the
                // score must hold as for any play.
                None => {
                    let a = placement_from(&text, &board).map_err(at)?;
                    let Action::Place(slots) = a else { unreachable!() };
                    let placed: Vec<Placed> = crab_core::lanes::placed_tiles(&slots)
                        .map(|(sq, byte)| Placed { square: sq as u8, tile: Tile { letter: (byte & 127) - 1, blank: byte & 128 != 0 } })
                        .collect();
                    ensure!(rack.iter().zip(a.consumed()).all(|(h, x)| x <= *h), "bad-position {text}: {who} does not hold those tiles (GCG line {})", n + 1);
                    let p = score(&board, &placed, |_| true).map_err(|e| anyhow!("bad-position {text}: {e} (GCG line {})", n + 1))?;
                    ensure!(p == recorded, "bad-position {text} scores {p}, recorded {recorded} (GCG line {})", n + 1);
                    (a, recorded)
                }
            };
            before_play = Some((seat, board, scores, scoreless, last.clone(), sizes));
            (Some((action, points)), PublicMove::Pass, points, siu_move(action, &board), 4)
        };
        turns.push(Turn { before: pos.clone(), played, text: label, seat, lines: vec![line.to_string()] });
        match played {
            Some((action, p)) => {
                let after = pos.play(action, p);
                if let Some(size) = after.sizes[1] {
                    sizes[seat] = size;
                }
                board = after.board;
                last = after.last.clone();
                scoreless = after.scoreless;
            }
            None => {
                scoreless += 1;
                last = Some((public, 0));
            }
        }
        scores[seat] += points;
        check_total(&scores, fields.get(total_at)).map_err(at)?;
        next_seat = 1 - seat;
    }
    // The state after every event, the next player to move.
    if !turns.is_empty() {
        let mover = next_seat;
        let end = Position::from_parts(
            board,
            [final_racks[mover].unwrap_or([0; 27]), final_racks[1 - mover].unwrap_or([0; 27])],
            [Some(sizes[mover]), Some(sizes[1 - mover])],
            [scores[mover], scores[1 - mover]],
            scoreless,
            last,
            [names[mover].clone(), names[1 - mover].clone()],
        );
        // A finished game loads too; `live` refuses to search it.
        end.check()?;
        turns.push(Turn { before: end, played: None, text: String::new(), seat: mover, lines: Vec::new() });
    }
    Ok(turns)
}

/// A move read strictly in SIU notation.
#[derive(Clone, Debug)]
pub enum SiuMove {
    /// A tile play, with the mover's rack when given, challenge points won
    /// and whether the opponent lost a turn.
    Place { action: Action, placed: Vec<Placed>, rack: Option<Rack>, bonus: i32, turn_lost: bool },
    Exchange(Rack, Option<Rack>),
    ExchangeCount(u8),
    Pass,
    /// A play challenged off the board: nothing changes but a zero turn.
    Phony,
}

/// The tiles a main word places: `tiles` in CGP's `lm` notation starting at
/// `coord`, through tiles in parentheses checked against `board`. With
/// `shown`, the board already holds the placed tiles (a CGP's last move);
/// without, their squares must be empty. The word must be the whole word.
fn main_word(coord: &str, tiles: &str, board: &Board, shown: bool) -> Result<Vec<Placed>> {
    main_word_upto(coord, tiles, board, shown, 7)
}

/// `main_word` allowing up to `most` placed tiles: an unmarked last move
/// shows its through tiles as placed, so up to fifteen squares are read and
/// the placement recovered from them is held to seven.
fn main_word_upto(coord: &str, tiles: &str, board: &Board, shown: bool, most: usize) -> Result<Vec<Placed>> {
    let bad = || anyhow!("bad-move {coord}.{tiles}");
    let (row, col, down) = parse_coord(coord).map_err(|_| bad())?;
    let step = if down { 15 } else { 1 };
    let mut sq = row * 15 + col;
    let mut through = false;
    let mut placed = Vec::new();
    let mut length = 0;
    let first = sq;
    for ch in tiles.chars() {
        match ch {
            '(' if !through => { through = true; continue; }
            ')' if through => { through = false; continue; }
            _ => {}
        }
        ensure!(ch.is_ascii_alphabetic(), bad());
        ensure!(sq < 225 && (down || sq / 15 == row), bad());
        let on = board[sq];
        let tile = Tile { letter: ch.to_ascii_uppercase() as u8 - b'A', blank: ch.is_ascii_lowercase() };
        if through {
            ensure!(on.is_some_and(|t| tile_char(t).eq_ignore_ascii_case(&ch)), bad());
        } else {
            if shown {
                ensure!(on.is_some_and(|t| tile_char(t) == ch), bad());
            } else {
                ensure!(on.is_none(), bad());
            }
            placed.push(Placed { square: sq as u8, tile });
        }
        length += 1;
        sq += step;
    }
    ensure!(!through && !placed.is_empty() && placed.len() <= most, bad());
    // The whole main word: no tile just before it or just after it.
    let last = first + (length - 1) * step;
    let before = if down { first.checked_sub(15) } else { (first % 15 > 0).then(|| first - 1) };
    let after = if down { (last + 15 < 225).then_some(last + 15) } else { (last % 15 < 14).then_some(last + 1) };
    ensure!(before.is_none_or(|b| board[b].is_none()) && after.is_none_or(|a| board[a].is_none()), bad());
    Ok(placed)
}

/// `<coord>.<tiles>[.<rack>[.<challpts>[.<turnloss>]]]`, `ex.<tiles>[.<rack>]`,
/// `ex.<n>`, `pass`, `phony.<coord>.<tiles>`. Through tiles must be in
/// parentheses and the tiles must be the whole main word; anything else is
/// `bad-move`.
pub fn read_siu(text: &str, board: &Board) -> Result<SiuMove> {
    let bad = || anyhow!("bad-move {text}");
    let rack_field = |f: Option<&str>| -> Result<Option<Rack>> {
        match f {
            None | Some("") => Ok(None),
            Some(r) => {
                // Letters are checked here; a rack over seven is the same
                // rack-too-big from parse_rack as from every other source.
                ensure!(r.bytes().all(|b| b.is_ascii_uppercase() || b == b'?'), bad());
                Ok(Some(parse_rack(r)?))
            }
        }
    };
    if text == "pass" {
        return Ok(SiuMove::Pass);
    }
    if let Some(rest) = text.strip_prefix("phony.") {
        let mut parts = rest.split('.');
        let (coord, tiles) = (parts.next().ok_or_else(bad)?, parts.next().ok_or_else(bad)?);
        ensure!(parts.next().is_none(), bad());
        main_word(coord, tiles, board, false).map_err(|_| bad())?;
        return Ok(SiuMove::Phony);
    }
    if let Some(rest) = text.strip_prefix("ex.") {
        let mut parts = rest.split('.');
        let tiles = parts.next().unwrap_or("");
        if let Ok(n) = tiles.parse::<u8>() {
            ensure!((1..=7).contains(&n) && parts.next().is_none(), bad());
            return Ok(SiuMove::ExchangeCount(n));
        }
        ensure!((1..=7).contains(&tiles.len()) && tiles.bytes().all(|b| b.is_ascii_uppercase() || b == b'?'), bad());
        let exchanged = parse_rack(tiles)?;
        let rack = rack_field(parts.next())?;
        ensure!(parts.next().is_none(), bad());
        ensure!(rack.is_none_or(|r| r.iter().zip(&exchanged).all(|(h, x)| x <= h)), "bad-move {text}: exchanges tiles not on the rack");
        return Ok(SiuMove::Exchange(exchanged, rack));
    }
    let mut parts = text.split('.');
    let (coord, tiles) = (parts.next().ok_or_else(bad)?, parts.next().ok_or_else(bad)?);
    let placed = main_word(coord, tiles, board, false).map_err(|_| bad())?;
    let rack = rack_field(parts.next())?;
    let bonus = match parts.next() {
        None | Some("") => 0,
        Some(p) => p.parse::<i32>().ok().filter(|p| *p >= 0).ok_or_else(bad)?,
    };
    let turn_lost = match parts.next() {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err(bad()),
    };
    ensure!(parts.next().is_none(), bad());
    if let Some(r) = rack {
        let mut need = [0u8; 27];
        for p in &placed {
            need[if p.tile.blank { 26 } else { usize::from(p.tile.letter) }] += 1;
        }
        ensure!(r.iter().zip(&need).all(|(h, x)| x <= h), "bad-move {text}: places tiles not on the rack");
    }
    Ok(SiuMove::Place {
        action: from_referee(crab_core::referee::Action::Place(placed.clone())),
        placed,
        rack,
        bonus,
        turn_lost,
    })
}

impl Position {
    /// The mover's own move in SIU notation, found among the legal moves.
    pub fn find_siu(&self, text: &str, kwg: &Kwg) -> Result<(Action, i32)> {
        let action = match read_siu(text, &self.board)? {
            SiuMove::Place { action, .. } => action,
            SiuMove::Exchange(r, _) => Action::Exchange(r),
            SiuMove::Pass => Action::Pass,
            _ => bail!("bad-move {text}"),
        };
        let key = canonical(action, &self.board);
        self.legal(kwg)?
            .into_iter()
            .find(|&(a, _)| canonical(a, &self.board) == key)
            .ok_or_else(|| anyhow!("bad-move {text}"))
    }

    /// Play a move given in SIU notation by whoever is on turn, rack known or
    /// not, scoring it on the board.
    pub fn apply_siu(&self, text: &str, kwg: &Kwg) -> Result<Self> {
        if let Some(tiles) = text.strip_prefix("rack.") {
            let mut next = self.clone();
            next.racks[0] = parse_rack(tiles).map_err(|e| rack_err(e, "bad-tiles"))?;
            ensure!(count(&next.racks[0]) <= 7, "bad-tiles rack.{tiles} holds {} tiles", count(&next.racks[0]));
            // It completes a rack known in part, and must hold that part.
            ensure!(
                self.racks[0].iter().zip(&next.racks[0]).all(|(k, r)| k <= r),
                "bad-tiles rack.{tiles} lacks known tiles {}", rack_text(&self.racks[0])
            );
            // Whole only with seven tiles, or every tile left when fewer
            // than seven remain beside the opponent's rack; otherwise the
            // rack is still known in part.
            next = next.with_rack(next.racks[0])?;
            next.unseen().map_err(|e| anyhow!("bad-tiles {tiles}: {e:#}"))?;
            next.check()?;
            return Ok(next);
        }
        // No move after the game has ended.
        self.live()?;
        // A rack known in full must hold what the move uses. A rack of seven,
        // or any rack with the bag empty, is the whole rack; fewer tiles may
        // be only the ones the mover is known to hold.
        let held = count(&self.racks[0]);
        let known = !self.partial && (held == 7 || (held > 0 && self.bag()? == 0));
        // The most tiles the mover can hold: what the history says, or seven.
        let room = self.sizes[0].map_or(7, usize::from);
        // A rack known in full must hold what the move uses; one known in
        // part must have room for the known tiles and the move's together.
        let holds = |need: &Rack| {
            if known {
                self.racks[0].iter().zip(need).all(|(h, x)| x <= h)
            } else {
                self.racks[0].iter().zip(need).map(|(&h, &x)| usize::from(h.max(x))).sum::<usize>() <= room
            }
        };
        // A rack given with the move must hold every tile known to be on it.
        let consistent = |r: &Rack| if known { *r == self.racks[0] } else { self.racks[0].iter().zip(r).all(|(k, h)| k <= h) };
        // What the mover is still known to hold after using `used`: it
        // stays known as the next mover's opponent's tiles, and comes back
        // as the rack when the turn returns.
        let keep = |rack: Rack, used: &Rack| {
            let mut leave = rack;
            for (k, u) in leave.iter_mut().zip(used) {
                *k = k.saturating_sub(*u);
            }
            leave
        };
        let next = match read_siu(text, &self.board)? {
            SiuMove::Place { action, placed, rack, bonus, turn_lost } => {
                let mut need = [0u8; 27];
                for p in &placed {
                    need[if p.tile.blank { 26 } else { usize::from(p.tile.letter) }] += 1;
                }
                ensure!(holds(&need), "bad-move {text}: places tiles the known rack does not hold");
                if let Some(r) = rack {
                    ensure!(count(&r) <= room, "bad-position rack-too-big: {text} gives the mover {} tiles; the history leaves {room}", count(&r));
                    ensure!(consistent(&r), "bad-move {text}: its rack is not the known rack");
                }
                let points = score(&self.board, &placed, |w| kwg.contains_word(w)).map_err(|e| anyhow!("bad-move {text}: {e}"))?;
                let leave = keep(rack.unwrap_or(self.racks[0]), &need);
                let mut next = self.play(action, points);
                next.racks[1] = leave;
                // Challenge points go to the player who moved; a lost turn
                // is the opponent's pass.
                next.scores[1] += bonus;
                // A move that ended the game ends it: no turn is lost after.
                if turn_lost && next.game_over().is_none() {
                    let theirs = next.racks[0];
                    next = next.play(Action::Pass, 0);
                    next.racks[1] = theirs;
                }
                next
            }
            SiuMove::Exchange(r, rack) => {
                ensure!(self.bag()? >= 7, "bad-move {text}: no exchange with {} in the bag", self.bag()?);
                ensure!(holds(&r), "bad-move {text}: exchanges tiles the known rack does not hold");
                if let Some(rack) = rack {
                    ensure!(count(&rack) <= room, "bad-position rack-too-big: {text} gives the mover {} tiles; the history leaves {room}", count(&rack));
                    ensure!(consistent(&rack), "bad-move {text}: its rack is not the known rack");
                }
                let mut next = self.play(Action::Exchange(r), 0);
                next.racks[1] = keep(rack.unwrap_or(self.racks[0]), &r);
                next
            }
            SiuMove::ExchangeCount(n) => {
                ensure!(self.bag()? >= 7, "bad-move {text}: no exchange with {} in the bag", self.bag()?);
                let mut next = self.play(Action::Pass, 0);
                next.last = Some((PublicMove::Exchange(n), 0));
                next.racks[1] = [0; 27];
                next
            }
            SiuMove::Pass | SiuMove::Phony => {
                let mut next = self.play(Action::Pass, 0);
                next.racks[1] = self.racks[0];
                next
            }
        };
        // A move whose tiles the board and racks cannot hold is refused here,
        // not by a search later.
        next.check().map_err(|e| anyhow!("bad-move {text}: {e:#}"))?;
        Ok(next)
    }
}

/// The referee's action as the generator writes it.
pub fn from_referee(a: crab_core::referee::Action) -> Action {
    match a {
        crab_core::referee::Action::Pass => Action::Pass,
        crab_core::referee::Action::Exchange(r) => Action::Exchange(r),
        crab_core::referee::Action::Place(mut v) => {
            v.sort_by_key(|p| p.square);
            let mut slots = [0u16; 7];
            for (slot, p) in slots.iter_mut().zip(&v) {
                *slot = ((u16::from(p.square) + 1) << 6) | if p.tile.blank { 32 } else { 0 } | u16::from(p.tile.letter);
            }
            Action::Place(slots)
        }
    }
}

/// A placement from text without checking words, for a phony that stood.
pub fn placement_from(text: &str, board: &Board) -> Result<Action> {
    let mut slots = [0u16; 7];
    let mut k = 0;
    for (sq, ch, placed) in squares_of(&text.replacen(' ', ".", 1), board)? {
        if !placed {
            continue;
        }
        ensure!(k < 7, "bad-move: more than seven tiles");
        let blank = ch.is_ascii_lowercase();
        let letter = (ch.to_ascii_uppercase() as u8 - b'A') as u16;
        slots[k] = ((sq as u16 + 1) << 6) | if blank { 32 } else { 0 } | letter;
        k += 1;
    }
    ensure!(k > 0, "bad-move: no tile placed");
    Ok(Action::Place(slots))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn siu_reading_is_strict() {
        let board = parse_board("15/15/15/15/15/15/15/7CAT5/15/15/15/15/15/15/15").unwrap();
        assert!(matches!(read_siu("8G.S(CAT)TER", &board).unwrap(), SiuMove::Place { .. }));
        assert!(matches!(read_siu("8G.S(CAT)TER.ACEERST", &board).unwrap(), SiuMove::Place { .. }));
        // Through tiles unmarked or dotted, a word cut short, exch.
        for bad in ["8G.SCATTER", "8G.S...TER", "8H.(CA)", "exch.ABC", "8G.S(CAT", "8G.S(COT)TER"] {
            assert!(read_siu(bad, &board).is_err(), "{bad}");
        }
        assert!(matches!(read_siu("ex.4", &board).unwrap(), SiuMove::ExchangeCount(4)));
        assert!(matches!(read_siu("ex.A?", &board).unwrap(), SiuMove::Exchange(..)));
        assert!(matches!(read_siu("pass", &board).unwrap(), SiuMove::Pass));
        assert!(matches!(read_siu("phony.H11.MAZEY", &board).unwrap(), SiuMove::Phony));
    }

    #[test]
    fn siu_notation_marks_played_through_tiles() {
        let board = parse_board("15/15/15/15/15/15/15/7CAT5/15/15/15/15/15/15/15").unwrap();
        // S at 8G, then CAT through, then TER.
        let sq = |r: usize, c: usize| ((r * 15 + c + 1) as u16) << 6;
        let slots = [sq(7, 6) | 18, sq(7, 10) | 19, sq(7, 11) | 4, sq(7, 12) | 17, 0, 0, 0];
        assert_eq!(siu_move(Action::Place(slots), &board), "8G.S(CAT)TER");
        assert_eq!(gcg_move(Action::Place(slots), &board), "8G SCATTER");
        assert_eq!(normalize("8G.S(CAT)TER", &board).unwrap(), canonical(Action::Place(slots), &board));
        assert_eq!(normalize("8G SCATTER", &board).unwrap(), canonical(Action::Place(slots), &board));
        assert_eq!(normalize("8G S...TER", &board).unwrap(), canonical(Action::Place(slots), &board));
        let mut r = [0u8; 27];
        r[0] = 1;
        r[26] = 1;
        assert_eq!(siu_move(Action::Exchange(r), &board), "ex.A?");
        assert_eq!(normalize("ex.A?", &board).unwrap(), "ex.A?");
        assert_eq!(normalize("-", &board).unwrap(), "pass");
    }
}
