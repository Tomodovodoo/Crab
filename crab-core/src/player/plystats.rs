//! What an analysis's rollouts did after each candidate, ply by ply: SIU's
//! per-ply sim keys (`ply<k>score`, `ply<k>sd`, `ply<k>bingo`,
//! `ply<k>iters`) and the `result` queries behind a sim's details (heat map,
//! scores, lanes, follow-ups and the opponent's tiles).
//!
//! Ply 1 is the opponent's reply to the candidate. A worker records a
//! [`Trace`] beside each rollout's outcome; the analysis folds it into the
//! candidate's [`ArmStats`] on the main thread, in world order, for exactly
//! the worlds it keeps. Recording reads moves and boards only: it never
//! touches a random stream, so no move and no value changes.
//!
//! At late levels a rollout's plies end where the bag empties. The endgame
//! after it, solved or played out, adds no ply: the solver returns a value
//! without a line, so no `ply<k>searched` is counted.
use crate::movegen::Action;
use std::collections::HashMap;

/// A multiplicative hasher for the follow-up tables: the fold runs on the
/// analysis's main thread between waves, so it must be cheap. Output order
/// never depends on it (ties go by first sight).
#[derive(Default, Clone, Copy)]
pub struct Fold(u64);
impl std::hash::Hasher for Fold {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut w = [0u8; 8];
            w[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(w));
        }
    }
    fn write_u16(&mut self, n: u16) {
        self.write_u64(u64::from(n));
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517cc1b727220a95);
    }
}
type FoldMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<Fold>>;

/// Plies with score statistics (`ply1` to `ply8`).
pub const TRACE_PLIES: usize = 8;
/// Plies with tables for `result` queries: the reply and the move after it.
pub const SUMMARY_PLIES: usize = 2;
/// Distinct moves a follow-up table holds; later new moves go to `other`.
pub const FOLLOWUP_TABLE: usize = 512;
/// Room a follow-up table takes at its first move, so the fold rarely
/// rehashes; it grows past this only on positions with many distinct
/// replies, up to `FOLLOWUP_TABLE`.
const FOLLOWUP_RESERVE: usize = 128;
/// Scores a histogram holds at its first move (scores above grow it once).
const SCORES_RESERVE: usize = 160;

/// A placement as the board spelled it before the move: the word's first
/// square, its direction and length, the tiles along it (the new ones
/// included) and which of them are new. A writer renders it as SIU or GCG
/// notation without the board.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Spelled {
    pub start: u8,
    pub down: bool,
    pub len: u8,
    /// Board bytes along the word: 1..=26, bit 7 for a blank.
    pub tiles: [u8; 15],
    /// Bit k: the k-th square of the word is new.
    pub new: u16,
}

impl Spelled {
    /// The word `slots` makes on `board`, the board before the move. A
    /// single tile reads along the longer word it makes, as SIU writes it:
    /// down only when it touches nothing across and something down.
    pub fn of(slots: &[u16; 7], board: &[u8; 225]) -> Spelled {
        let mut placed = [(0usize, 0u8); 7];
        let mut n = 0;
        for p in crate::lanes::placed_tiles(slots) {
            placed[n] = p;
            n += 1;
        }
        let placed = &placed[..n];
        let (first, last) = (placed[0].0, placed[n - 1].0);
        let down = if first == last {
            let on = |s: usize| board[s] != 0;
            let left = first % 15 > 0 && on(first - 1);
            let right = first % 15 < 14 && on(first + 1);
            let up = first >= 15 && on(first - 15);
            let below = first + 15 < 225 && on(first + 15);
            !(left || right) && (up || below)
        } else {
            first % 15 == last % 15
        };
        let step = if down { 15 } else { 1 };
        let mut start = first;
        while (if down { start >= 15 } else { start % 15 > 0 }) && board[start - step] != 0 {
            start -= step;
        }
        let mut end = last;
        while (if down { end + 15 < 225 } else { end % 15 < 14 }) && board[end + step] != 0 {
            end += step;
        }
        let mut out = Spelled { start: start as u8, down, ..Spelled::default() };
        for (k, sq) in (start..=end).step_by(step).enumerate() {
            match placed.iter().find(|p| p.0 == sq) {
                Some(&(_, byte)) => {
                    out.tiles[k] = byte;
                    out.new |= 1 << k;
                }
                None => out.tiles[k] = board[sq],
            }
            out.len = k as u8 + 1;
        }
        out
    }

    /// The row (0..15) or column (15..30) the word lies in.
    pub fn lane(&self) -> usize {
        if self.down { 15 + usize::from(self.start) % 15 } else { usize::from(self.start) / 15 }
    }
}

/// One move of a rollout at a summarized ply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlyMove {
    pub action: Action,
    pub score: i32,
    /// Present for placements.
    pub spelled: Option<Spelled>,
}

impl PlyMove {
    pub fn tiles(&self) -> usize {
        match self.action {
            Action::Place(slots) => slots.iter().take_while(|&&s| s != 0).count(),
            _ => 0,
        }
    }
    pub fn bingo(&self) -> bool {
        self.tiles() == 7
    }
}

/// What one rollout did after its candidate: the score and bingo flag of
/// each ply it reached (up to [`TRACE_PLIES`]) and the moves of the first
/// [`SUMMARY_PLIES`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Trace {
    pub reached: u8,
    pub score: [i16; TRACE_PLIES],
    /// Bit k: the move at ply k + 1 was a bingo.
    pub bingo: u8,
    pub moves: [Option<PlyMove>; SUMMARY_PLIES],
}

impl Trace {
    /// Records the move about to be made at 0-based ply `k`, on the board
    /// before it.
    #[inline]
    pub fn record(&mut self, k: usize, action: Action, score: i32, board: &[u8; 225]) {
        if k >= TRACE_PLIES {
            return;
        }
        self.reached = k as u8 + 1;
        self.score[k] = score.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        if let Action::Place(slots) = action
            && slots[6] != 0
        {
            self.bingo |= 1 << k;
        }
        // Only the summarized plies keep the move and its spelling.
        if k < SUMMARY_PLIES {
            let spelled = match action {
                Action::Place(slots) => Some(Spelled::of(&slots, board)),
                _ => None,
            };
            self.moves[k] = Some(PlyMove { action, score, spelled });
        }
    }
}

/// Integer sums of one ply's scores, so means and deviations do not depend
/// on the order worlds are folded.
#[derive(Clone, Copy, Debug, Default)]
pub struct PlySums {
    pub n: u64,
    pub sum: i64,
    pub squares: i64,
    pub bingos: u64,
}

/// A ply's figures on a report line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlyStat {
    /// 1: the opponent's reply.
    pub ply: usize,
    /// Rollouts that reached this ply.
    pub iters: u64,
    pub score: f64,
    /// Sample standard deviation of the score (0 for one rollout).
    pub sd: f64,
    /// Share of bingos, in %.
    pub bingo: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Lane {
    pub count: u64,
    pub total: i64,
    pub max: i32,
    pub bingos: u64,
    /// The first move with the lane's best score.
    pub best: Option<PlyMove>,
}

#[derive(Clone, Copy, Debug)]
pub struct Followup {
    pub first: PlyMove,
    pub count: u64,
    /// Order of first sight, for ties.
    pub seen: u32,
}

/// The tables of one summarized ply.
#[derive(Clone, Debug)]
pub struct Tables {
    /// Rollouts that reached this ply.
    pub total: u64,
    /// Per square, moves that placed a new tile there.
    pub heat: [u32; 225],
    /// Moves by score (index: score).
    pub scores: Vec<u64>,
    pub lanes: [Lane; 30],
    pub placements: u64,
    pub single: u64,
    pub scoreless: u64,
    /// Keyed by the move and its spelling: at ply 2 the same new tiles can
    /// make different words on different boards (`8H.(A)T`, `8G.(BA)T`).
    pub followups: FoldMap<(Action, Option<Spelled>), Followup>,
    /// Moves not tabled (the table was full when they first came).
    pub other: u64,
}

impl Default for Tables {
    fn default() -> Self {
        Self {
            total: 0,
            heat: [0; 225],
            scores: Vec::new(),
            lanes: [Lane::default(); 30],
            placements: 0,
            single: 0,
            scoreless: 0,
            followups: FoldMap::default(),
            other: 0,
        }
    }
}

impl Tables {
    fn add(&mut self, m: &PlyMove) {
        self.total += 1;
        let score = m.score.max(0) as usize;
        if self.scores.len() <= score {
            // One allocation covers nearly every score; a rare higher one
            // grows it once.
            self.scores.resize((score + 1).max(SCORES_RESERVE), 0);
        }
        self.scores[score] += 1;
        if let Action::Place(slots) = m.action {
            for (sq, _) in crate::lanes::placed_tiles(&slots) {
                self.heat[sq] += 1;
            }
        }
        match (m.tiles(), m.spelled) {
            (0, _) => self.scoreless += 1,
            (1, _) => self.single += 1,
            (_, Some(sp)) => {
                self.placements += 1;
                let lane = &mut self.lanes[sp.lane()];
                lane.count += 1;
                lane.total += i64::from(m.score);
                lane.bingos += u64::from(m.bingo());
                if lane.best.is_none() || m.score > lane.max {
                    lane.max = m.score;
                    lane.best = Some(*m);
                }
            }
            // Placements always carry their spelling at summarized plies.
            (_, None) => self.placements += 1,
        }
        let seen = self.followups.len();
        let key = (m.action, m.spelled);
        if let Some(f) = self.followups.get_mut(&key) {
            f.count += 1;
        } else if seen < FOLLOWUP_TABLE {
            if seen == 0 {
                self.followups.reserve(FOLLOWUP_RESERVE);
            }
            self.followups.insert(key, Followup { first: *m, count: 1, seen: seen as u32 });
        } else {
            self.other += 1;
        }
    }

    /// The tabled follow-ups, most frequent first, ties in order of first
    /// sight.
    pub fn ranked_followups(&self) -> Vec<&Followup> {
        let mut v: Vec<&Followup> = self.followups.values().collect();
        v.sort_by(|a, b| b.count.cmp(&a.count).then(a.seen.cmp(&b.seen)));
        v
    }
}

/// Everything one candidate's kept rollouts did after it, at one level.
#[derive(Clone, Debug, Default)]
pub struct ArmStats {
    pub plies: [PlySums; TRACE_PLIES],
    pub tables: [Tables; SUMMARY_PLIES],
    /// The opponent's racks at their reply: in how many each tile was, and
    /// how many of it in all.
    pub present: [u64; 27],
    pub count: [u64; 27],
    pub racks: u64,
}

impl ArmStats {
    /// Folds one kept rollout and the opponent's rack it dealt.
    pub fn add(&mut self, t: &Trace, theirs: &crate::Rack) {
        for k in 0..usize::from(t.reached) {
            let s = i64::from(t.score[k]);
            let p = &mut self.plies[k];
            p.n += 1;
            p.sum += s;
            p.squares += s * s;
            p.bingos += u64::from(t.bingo >> k & 1);
        }
        for (k, m) in t.moves.iter().enumerate() {
            if let Some(m) = m {
                self.tables[k].add(m);
            }
        }
        for (tile, &n) in theirs.iter().enumerate() {
            self.present[tile] += u64::from(n > 0);
            self.count[tile] += u64::from(n);
        }
        self.racks += 1;
    }

    /// Per-ply figures, from ply 1 to the last ply any rollout reached.
    pub fn stats(&self) -> Vec<PlyStat> {
        self.plies
            .iter()
            .take_while(|p| p.n > 0)
            .enumerate()
            .map(|(k, p)| {
                let n = p.n as f64;
                let mean = p.sum as f64 / n;
                let var = if p.n > 1 {
                    ((p.squares as f64) - (p.sum as f64) * mean).max(0.) / (n - 1.)
                } else {
                    0.
                };
                PlyStat { ply: k + 1, iters: p.n, score: mean, sd: var.sqrt(), bingo: 100. * p.bingos as f64 / n }
            })
            .collect()
    }
}

/// A finished analysis's summaries, for `result` queries: each candidate's
/// stats at the level its report shows.
#[derive(Clone, Debug, Default)]
pub struct Summary {
    pub arms: Vec<(Action, ArmStats)>,
    /// The candidate whose rollouts `result tiles` reads: the leader.
    pub leader: usize,
}

impl Summary {
    pub fn arm(&self, action: Action) -> Option<&ArmStats> {
        self.arms.iter().find(|a| a.0 == action).map(|a| &a.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(square: usize, tile: u8) -> u16 {
        ((square as u16 + 1) << 6) | u16::from(tile - 1)
    }

    #[test]
    fn spelling_extends_over_board_tiles() {
        let mut board = [0u8; 225];
        // A on 8H (row 7, col 7); play B at 8G and C at 8I: (A) in between.
        board[7 * 15 + 7] = 1;
        let mut slots = [0u16; 7];
        slots[0] = slot(7 * 15 + 6, 2);
        slots[1] = slot(7 * 15 + 8, 3);
        let sp = Spelled::of(&slots, &board);
        assert_eq!((sp.start, sp.down, sp.len), ((7 * 15 + 6) as u8, false, 3));
        assert_eq!(&sp.tiles[..3], &[2, 1, 3]);
        assert_eq!(sp.new, 0b101);
        assert_eq!(sp.lane(), 7);
        // One tile under A reads down.
        let mut one = [0u16; 7];
        one[0] = slot(8 * 15 + 7, 4);
        let sp = Spelled::of(&one, &board);
        assert!(sp.down);
        assert_eq!((sp.start, sp.len, sp.new), ((7 * 15 + 7) as u8, 2, 0b10));
        assert_eq!(sp.lane(), 15 + 7);
    }

    /// The added cost per rollout: recording a midgame rollout's five
    /// replies (two of them spelled) and folding the trace. Compare with the
    /// rollout's own cost (about 200 us on one thread at the NWL23
    /// midgame): `cargo test --release -p crab-core plystats -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing"]
    fn recording_costs_little_next_to_a_rollout() {
        // Realistic folding: 64 arms, replies drawn from 600 distinct
        // placements with a Zipf-like spread (so tables grow to hundreds of
        // entries and some hit the cap), scores from 0 to 150, and the arms'
        // tables starting empty, so their growth is in the time.
        let mut board = [0u8; 225];
        for (k, sq) in (7 * 15 + 3..7 * 15 + 10).enumerate() {
            board[sq] = 1 + k as u8;
        }
        let reply = |r: u64| -> [u16; 7] {
            let mut slots = [0u16; 7];
            let row = 1 + (r % 5) as usize;
            let col = (r / 5 % 11) as usize;
            for k in 0..(2 + r % 4) as usize {
                slots[k] = slot(row * 15 + col + k, 1 + ((r + k as u64) % 26) as u8);
            }
            slots
        };
        let mut arms = vec![ArmStats::default(); 64];
        let n = 2_000_000u64;
        let mut x = 0x9e3779b97f4a7c15u64;
        let t = std::time::Instant::now();
        for w in 0..n {
            let mut tr = Trace::default();
            for k in 0..5 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                // Zipf-like: small indices far more often than large ones.
                let u = (x >> 11) as f64 / (1u64 << 53) as f64;
                let r = (600f64.powf(u * u) as u64).min(599);
                tr.record(k, Action::Place(reply(r)), (x >> 40) as i32 % 151, std::hint::black_box(&board));
            }
            arms[(w % 64) as usize].add(std::hint::black_box(&tr), &[1; 27]);
        }
        let ns = t.elapsed().as_nanos() as f64 / n as f64;
        let sizes: Vec<usize> = arms.iter().map(|a| a.tables[0].followups.len()).collect();
        eprintln!(
            "record 5 plies + fold: {ns:.0} ns a rollout; ply-1 tables hold {}..{} moves",
            sizes.iter().min().unwrap(), sizes.iter().max().unwrap()
        );
        assert!(ns < 2_000., "{ns} ns");
    }

    #[test]
    fn followups_keep_words_apart_that_share_new_tiles() {
        // The same new T, on boards where it makes (A)T and (BA)T: two moves.
        let mut t = Tables::default();
        let mut slots = [0u16; 7];
        slots[0] = slot(7 * 15 + 8, 20);
        let a = Spelled { start: (7 * 15 + 7) as u8, len: 2, ..Spelled::default() };
        let b = Spelled { start: (7 * 15 + 6) as u8, len: 3, ..Spelled::default() };
        for sp in [a, b, a] {
            t.add(&PlyMove { action: Action::Place(slots), score: 2, spelled: Some(sp) });
        }
        let ranked = t.ranked_followups();
        assert_eq!(ranked.len(), 2);
        assert_eq!((ranked[0].count, ranked[1].count), (2, 1));
        assert_eq!(ranked[0].first.spelled, Some(a));
    }

    #[test]
    fn sums_give_mean_sd_and_bingos() {
        let mut a = ArmStats::default();
        let board = [0u8; 225];
        for score in [10, 20, 30] {
            let mut t = Trace::default();
            t.record(0, Action::Pass, score, &board);
            a.add(&t, &[0; 27]);
        }
        let s = a.stats();
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].iters, 3);
        assert!((s[0].score - 20.).abs() < 1e-12);
        assert!((s[0].sd - 10.).abs() < 1e-12);
        assert_eq!(a.tables[0].scoreless, 3);
        assert_eq!(a.tables[0].followups[&(Action::Pass, None)].count, 3);
        assert_eq!(a.tables[0].scores[10] + a.tables[0].scores[20] + a.tables[0].scores[30], 3);
    }
}
