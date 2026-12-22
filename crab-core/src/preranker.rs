//! A cheap, game-state-aware candidate pre-ranker.
//!
//! Static score plus leave orders candidates by immediate points and the KLV
//! value of the kept tiles. The pre-ranker rescores those same candidates with
//! a small per-bag-band model over features of the move in its position:
//! score, leave, static rank, tiles played, bag size after the draw, leave
//! balance against the unseen pool, board openness, premium squares opened or
//! covered, triple-word access, bingo lanes and the score differential.
//!
//! It only orders candidates that a search then values. It never chooses a
//! move on its own. Feature extraction costs about 0.6 µs per move.
//!
//! Offline only: graded on wide-list search labels, it did not
//! beat static order on held-out value loss, and the live root and reply
//! orderings it could serve have ceilings near zero.
//! `crab-arena preranker-fit` fits and grades it.
use crate::{
    Rack,
    klv::Klv,
    movegen::Action,
    referee::{VALUES, premium},
};

/// Bag bands: 31+, 15-30, 8-14, 0-7 tiles in the bag before the move.
pub const BANDS: usize = 4;

pub fn band(bag: usize) -> usize {
    match bag {
        31.. => 0,
        15..=30 => 1,
        8..=14 => 2,
        _ => 3,
    }
}

pub const BAND_NAMES: [&str; BANDS] = ["31+", "15-30", "8-14", "0-7"];

/// Feature names in vector order. The model weights align to these.
pub const NAMES: [&str; FEATURES] = [
    "score",
    "leave",
    "log_static_rank",
    "tiles_played",
    "bingo",
    "exchange",
    "exchanged",
    "pass",
    "bag_after",
    "empties_bag",
    "bag_after_1_6",
    "leave_size",
    "leave_vowels",
    "vowel_balance_sq",
    "leave_duplicates",
    "duplicate_draws",
    "leave_points",
    "q_without_u",
    "blank_kept",
    "s_kept",
    "blank_played",
    "s_played",
    "draw_value",
    "net_hooks",
    "word_premiums_opened",
    "letter_premiums_opened",
    "triple_lines_opened",
    "word_premiums_covered",
    "bingo_lanes",
    "spread_x_hooks",
    "spread_x_triples",
    "spread_x_lanes",
    "spread_x_score",
    "spread_x_tiles",
    "empties_x_leave_points",
    "leave_consonants",
    "bag_x_leave",
    "unseen_power_x_draws",
];
pub const FEATURES: usize = 38;

const VOWELS: [usize; 5] = [0, 4, 8, 14, 20];
const TRIPLES: [usize; 8] = [0, 7, 14, 105, 119, 210, 217, 224];

fn neighbours(q: usize) -> impl Iterator<Item = usize> {
    let (r, c) = (q / 15, q % 15);
    [
        (c > 0).then(|| q - 1),
        (c < 14).then(|| q + 1),
        (r > 0).then(|| q - 15),
        (r < 14).then(|| q + 15),
    ]
    .into_iter()
    .flatten()
}

const FULL: u16 = (1 << 15) - 1;

/// Occupancy by row (bit = column) and by column (bit = row).
#[derive(Clone, Copy)]
struct Bits {
    rows: [u16; 15],
    cols: [u16; 15],
}

impl Bits {
    fn of(board: &[u8; 225]) -> Self {
        let mut b = Self { rows: [0; 15], cols: [0; 15] };
        for q in (0..225).filter(|&q| board[q] != 0) {
            b.set(q);
        }
        b
    }

    fn set(&mut self, q: usize) {
        let (r, c) = (q / 15, q % 15);
        self.rows[r] |= 1 << c;
        self.cols[c] |= 1 << r;
    }

    fn occupied(&self, q: usize) -> bool {
        self.rows[q / 15] >> (q % 15) & 1 != 0
    }

    /// Empty squares of line `i` (rows, or columns when `lines` is `cols`)
    /// with an occupied orthogonal neighbour.
    fn hooked_in(lines: &[u16; 15], i: usize) -> u16 {
        let m = lines[i];
        let mut near = (m << 1 | m >> 1) & FULL;
        if i > 0 {
            near |= lines[i - 1];
        }
        if i < 14 {
            near |= lines[i + 1];
        }
        !m & near & FULL
    }

    fn hooked(&self, q: usize) -> bool {
        Self::hooked_in(&self.rows, q / 15) >> (q % 15) & 1 != 0
    }

    /// Rows and columns holding an empty run of at least seven squares that
    /// touches a tile, where a seven-tile play could fit.
    fn lanes(&self) -> u32 {
        let mut lanes = 0;
        for lines in [&self.rows, &self.cols] {
            for i in 0..15 {
                let hooks = Self::hooked_in(lines, i);
                let mut empty = !lines[i] & FULL;
                while empty != 0 {
                    let start = empty.trailing_zeros();
                    let run = (!(empty >> start)).trailing_zeros();
                    let mask = (((1u32 << run) - 1) << start) as u16;
                    lanes += u32::from(run >= 7 && hooks & mask != 0);
                    empty &= !mask;
                }
            }
        }
        lanes
    }

    /// Empty triple-word squares a play could reach: a tile at most seven
    /// squares away in the same row or column, with nothing between.
    fn triples(&self) -> u32 {
        // Every triple sits at row or column 0, 7 or 14, so a seven-square
        // window on each side covers the board edge to edge.
        let window = |at: usize| -> u16 {
            let lo = at.saturating_sub(7);
            let hi = (at + 7).min(14);
            ((((1u32 << (hi - lo + 1)) - 1) << lo) as u16) & !(1 << at)
        };
        TRIPLES
            .iter()
            .filter(|&&q| {
                let (r, c) = (q / 15, q % 15);
                !self.occupied(q) && (self.rows[r] & window(c) != 0 || self.cols[c] & window(r) != 0)
            })
            .count() as u32
    }
}

/// Values each single tile, blank last, under the KLV.
pub fn single_tile_values(klv: &Klv) -> [f32; 27] {
    std::array::from_fn(|t| {
        let mut r = [0; 27];
        r[t] = 1;
        klv.leave_value(&r)
    })
}

/// Everything about the position that every candidate shares.
#[derive(Clone)]
pub struct Position {
    pub board: [u8; 225],
    pub rack: Rack,
    pub unseen: Rack,
    pub bag: usize,
    /// The mover's score minus the opponent's, in hundreds of points, clamped.
    pub spread: f32,
    bits: Bits,
    triples: u32,
    lanes: u32,
    unseen_total: f32,
    vowel_share: f32,
    /// Mean single-tile leave value of an unseen tile.
    pool_quality: f32,
    /// Share of unseen tiles that are blanks or S.
    power_share: f32,
}

impl Position {
    pub fn new(
        singles: &[f32; 27],
        board: &[u8; 225],
        rack: &Rack,
        unseen: &Rack,
        opponent_rack_size: usize,
        scores: [i32; 2],
    ) -> Self {
        let total: usize = unseen.iter().map(|&n| usize::from(n)).sum();
        let bag = total.saturating_sub(opponent_rack_size);
        let unseen_total = total.max(1) as f32;
        let vowels: u32 = VOWELS.iter().map(|&v| u32::from(unseen[v])).sum();
        let quality: f32 = unseen
            .iter()
            .zip(singles)
            .map(|(&n, &v)| f32::from(n) * v)
            .sum::<f32>()
            / unseen_total;
        Self {
            board: *board,
            rack: *rack,
            unseen: *unseen,
            bag,
            spread: ((scores[0] - scores[1]) as f32 / 100.).clamp(-3., 3.),
            bits: Bits::of(board),
            triples: Bits::of(board).triples(),
            lanes: Bits::of(board).lanes(),
            unseen_total,
            vowel_share: vowels as f32 / unseen_total,
            pool_quality: quality,
            power_share: f32::from(unseen[18] + unseen[26]) / unseen_total,
        }
    }

    pub fn band(&self) -> usize {
        band(self.bag)
    }

    /// The feature vector for one legal candidate. `leave_value` is the
    /// static leave term the candidate's equity used; `rank` is its 0-based
    /// position in static order.
    pub fn features(
        &self,
        action: Action,
        score: i32,
        leave_value: f32,
        rank: usize,
    ) -> [f32; FEATURES] {
        let used = action.consumed();
        let leave: Rack = std::array::from_fn(|i| self.rack[i].saturating_sub(used[i]));
        let (played, exchanged, pass) = match action {
            Action::Place(_) => (used.iter().map(|&n| u32::from(n)).sum::<u32>(), 0, false),
            Action::Exchange(t) => (0, t.iter().map(|&n| u32::from(n)).sum::<u32>(), false),
            Action::Pass => (0, 0, true),
        };
        let bag = self.bag as u32;
        let draws = played.min(bag) + exchanged;
        let bag_after = bag - played.min(bag);
        let empties = played > 0 && played >= bag && bag > 0;
        let leave_size: u32 = leave.iter().map(|&n| u32::from(n)).sum();
        let leave_vowels: u32 = VOWELS.iter().map(|&v| u32::from(leave[v])).sum();
        let leave_consonants = leave_size - leave_vowels - u32::from(leave[26]);
        let expected_vowels = leave_vowels as f32 + draws as f32 * self.vowel_share;
        let duplicates: u32 = leave.iter().map(|&n| u32::from(n.saturating_sub(1))).sum();
        let duplicate_draws: f32 = leave
            .iter()
            .zip(self.unseen)
            .filter(|&(&n, _)| n > 0)
            .map(|(_, u)| f32::from(u))
            .sum::<f32>()
            / self.unseen_total
            * draws as f32;
        let leave_points: u32 = leave
            .iter()
            .zip(VALUES)
            .map(|(&n, v)| u32::from(n) * u32::from(v))
            .sum();

        // Board change around the placed tiles.
        let (mut net_hooks, mut word_open, mut letter_open, mut word_covered) = (0i32, 0, 0, 0);
        let (mut triples, mut lanes) = (self.triples, self.lanes);
        if let Action::Place(slots) = action {
            let mut after = self.bits;
            let mut squares = [0usize; 7];
            let mut placed = 0;
            for slot in slots.into_iter().take_while(|&s| s != 0) {
                let q = usize::from((slot >> 6) - 1);
                squares[placed] = q;
                placed += 1;
                after.set(q);
                if self.bits.hooked(q) {
                    net_hooks -= 1;
                }
                if premium(q as u8).1 > 1 {
                    word_covered += 1;
                }
            }
            let mut seen = [0usize; 28];
            let mut n = 0;
            for &q in &squares[..placed] {
                for m in neighbours(q) {
                    if after.occupied(m) || self.bits.hooked(m) || seen[..n].contains(&m) {
                        continue;
                    }
                    seen[n] = m;
                    n += 1;
                    net_hooks += 1;
                    let (letter, word) = premium(m as u8);
                    word_open += u32::from(word > 1) * u32::from(word);
                    letter_open += u32::from(letter > 1);
                }
            }
            triples = after.triples();
            lanes = after.lanes();
        }
        let triples = triples as f32 - self.triples as f32;
        let lanes = lanes as f32 - self.lanes as f32;
        let hooks = net_hooks as f32 / 10.;
        let s = self.spread;
        let tiles = played as f32 / 7.;
        [
            score as f32 / 50.,
            leave_value / 20.,
            (1. + rank as f32).ln(),
            tiles,
            f32::from(played == 7),
            f32::from(exchanged > 0),
            exchanged as f32 / 7.,
            f32::from(pass),
            bag_after.min(14) as f32 / 14.,
            f32::from(empties),
            f32::from((1..=6).contains(&bag_after)),
            leave_size as f32 / 7.,
            leave_vowels as f32 / 7.,
            (expected_vowels - 2.9).powi(2) / 4.,
            duplicates as f32 / 3.,
            duplicate_draws / 2.,
            leave_points as f32 / 10.,
            f32::from(leave[16] > 0 && leave[20] == 0),
            f32::from(leave[26]),
            f32::from(leave[18]),
            f32::from(used[26] > 0),
            f32::from(used[18]),
            draws as f32 * self.pool_quality / 10.,
            hooks,
            word_open as f32 / 3.,
            letter_open as f32 / 5.,
            triples / 2.,
            word_covered as f32,
            lanes / 3.,
            s * hooks,
            s * triples / 2.,
            s * lanes / 3.,
            s * score as f32 / 50.,
            s * tiles,
            f32::from(empties) * leave_points as f32 / 10.,
            leave_consonants as f32 / 7.,
            self.bag.min(14) as f32 / 14. * leave_value / 20.,
            self.power_share * draws as f32,
        ]
    }
}

/// Per-band linear weights, or a per-band one-hidden-layer network.
#[derive(Clone, Debug)]
pub enum Model {
    Linear([[f32; FEATURES]; BANDS]),
    Mlp(Vec<Mlp>),
}

#[derive(Clone, Debug)]
pub struct Mlp {
    /// hidden x FEATURES, row major.
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    /// A linear skip term so the network starts from the linear ranker.
    pub skip: [f32; FEATURES],
}

impl Mlp {
    pub fn hidden(&self) -> usize {
        self.b1.len()
    }
    pub fn eval(&self, x: &[f32; FEATURES]) -> f32 {
        let mut out: f32 = self.skip.iter().zip(x).map(|(w, v)| w * v).sum();
        for h in 0..self.hidden() {
            let row = &self.w1[h * FEATURES..(h + 1) * FEATURES];
            let a: f32 = self.b1[h] + row.iter().zip(x).map(|(w, v)| w * v).sum::<f32>();
            out += self.w2[h] * a.tanh();
        }
        out
    }
}

impl Model {
    pub fn score(&self, band: usize, x: &[f32; FEATURES]) -> f32 {
        match self {
            Model::Linear(w) => w[band].iter().zip(x).map(|(w, v)| w * v).sum(),
            Model::Mlp(nets) => nets[band].eval(x),
        }
    }
}

/// A fitted pre-ranker bound to its leave table.
pub struct Preranker {
    pub model: Model,
    pub singles: [f32; 27],
}

impl Preranker {
    pub fn new(model: Model, klv: &Klv) -> Self {
        Self {
            model,
            singles: single_tile_values(klv),
        }
    }

    pub fn position(
        &self,
        board: &[u8; 225],
        rack: &Rack,
        unseen: &Rack,
        opponent_rack_size: usize,
        scores: [i32; 2],
    ) -> Position {
        Position::new(&self.singles, board, rack, unseen, opponent_rack_size, scores)
    }

    /// Reorders `moves` (action, score, static equity), given in static order,
    /// best pre-ranker score first. Ties keep static order.
    pub fn rerank<T>(
        &self,
        position: &Position,
        moves: Vec<T>,
        key: impl Fn(&T) -> (Action, i32, f32),
    ) -> Vec<T> {
        let band = position.band();
        let mut scored: Vec<(f32, usize, T)> = moves
            .into_iter()
            .enumerate()
            .map(|(rank, m)| {
                let (action, score, equity) = key(&m);
                let x = position.features(action, score, equity - score as f32, rank);
                (self.model.score(band, &x), rank, m)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        scored.into_iter().map(|(_, _, m)| m).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hooked(board: &[u8; 225], q: usize) -> bool {
        board[q] == 0 && neighbours(q).any(|n| board[n] != 0)
    }

/// Empty triple-word squares a play could reach: hooked, or in line with a
/// tile at most seven squares away across empty squares.
fn open_triples(board: &[u8; 225]) -> u32 {
    let mut open = 0;
    for &q in &TRIPLES {
        if board[q] != 0 {
            continue;
        }
        let (r, c) = ((q / 15) as i32, (q % 15) as i32);
        let reach = [(0, 1), (0, -1), (1, 0), (-1, 0)].iter().any(|&(dr, dc)| {
            (1..=7).find_map(|step| {
                let (rr, cc) = (r + dr * step, c + dc * step);
                if !(0..15).contains(&rr) || !(0..15).contains(&cc) {
                    return Some(false);
                }
                (board[(rr * 15 + cc) as usize] != 0).then_some(true)
            }) == Some(true)
        });
        open += u32::from(reach);
    }
    open
}

/// Rows and columns holding an empty run of at least seven squares that
/// touches a tile, where a seven-tile play could fit.
fn bingo_lanes(board: &[u8; 225]) -> u32 {
    let mut lanes = 0;
    for line in 0..30 {
        let at = |i: usize| if line < 15 { line * 15 + i } else { i * 15 + line - 15 };
        let (mut run, mut touch) = (0, false);
        for i in 0..=15 {
            if i < 15 && board[at(i)] == 0 {
                run += 1;
                touch |= hooked(board, at(i));
                continue;
            }
            if run >= 7 && touch {
                lanes += 1;
            }
            (run, touch) = (0, false);
        }
    }
    lanes
}

    #[test]
    fn bitboards_match_the_scalar_reference() {
        // Anchor both implementations on the empty board and one centre tile.
        let mut small = [0u8; 225];
        assert_eq!(bingo_lanes(&small), 0);
        assert_eq!(open_triples(&small), 0);
        // Row 7 and column 7 each split into two runs of seven that touch the
        // centre; the rows and columns beside it hold a full run of fifteen.
        small[112] = 1;
        assert_eq!(bingo_lanes(&small), 8);
        // Centre reaches (7,0), (7,14), (0,7) and (14,7) at distance seven.
        assert_eq!(open_triples(&small), 4);
        let mut rng = crate::player::Rng::new(9);
        for trial in 0..2000 {
            let mut board = [0u8; 225];
            let fill = 1 + trial % 60;
            for _ in 0..fill {
                board[rng.below(225)] = 1 + rng.below(26) as u8;
            }
            let bits = Bits::of(&board);
            assert_eq!(bits.lanes(), bingo_lanes(&board), "trial {trial}");
            assert_eq!(bits.triples(), open_triples(&board), "trial {trial}");
            for q in 0..225 {
                assert_eq!(bits.hooked(q), hooked(&board, q));
            }
        }
    }

}
