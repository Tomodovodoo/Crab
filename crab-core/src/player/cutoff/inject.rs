//! Bucketed root-candidate injection for lopsided late turns.
//!
//! A static score-plus-leave shortlist rarely holds the plays a clear leader or a clear
//! trailer needs. When the mover is ahead, add the best board-closing or stuck-tile plays
//! and the best plays that put down many tiles. When behind, add the best exchanges and
//! the best board-opening or high-leave plays. Every bucket comes from one generation
//! pass and is ranked by score plus leave. No net calls.
use crate::{
    movegen::Action,
    player::{Candidate, View, count},
    referee::premium,
};

/// Board-closing or stuck-tile plays added when ahead.
pub const AHEAD_CLOSING: usize = 4;
/// High-tile-count plays added when ahead.
pub const AHEAD_TILES: usize = 2;
/// Exchanges added when behind.
pub const BEHIND_EXCHANGES: usize = 3;
/// Board-opening or high-leave plays added when behind.
pub const BEHIND_OPENING: usize = 4;
/// A play with at least this many tiles counts as high tile count.
pub const HIGH_TILES: usize = 5;
/// A leave worth at least this many points counts as high leave.
pub const HIGH_LEAVE: f32 = 10.;
/// Injection runs at this bag size or below.
pub const MAX_BAG: usize = 14;
/// Generation width for the buckets. Covers every legal play in nearly all positions.
pub const WIDE: usize = 4096;

/// Rack indices of Q, Z, J and X.
const STUCK: [usize; 4] = [16, 25, 9, 23];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stance {
    Ahead,
    Behind,
}

impl Stance {
    /// Ahead at 0.75 or more, behind at 0.25 or less.
    pub fn of(win_prob: f64) -> Option<Self> {
        if win_prob >= 0.75 {
            Some(Self::Ahead)
        } else if win_prob <= 0.25 {
            Some(Self::Behind)
        } else {
            None
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Ahead => "ahead",
            Self::Behind => "behind",
        }
    }
}

/// Spread scale by bag: the spread that is one logistic unit of win probability.
const SPREAD_SCALE: [(usize, f64); 4] = [(31, 80.), (15, 60.), (8, 40.), (0, 25.)];

/// Static win probability from the mover's spread and the bag, for turns with no
/// earlier searched root value.
pub fn static_win_prob(spread: i32, bag: usize) -> f64 {
    let scale = SPREAD_SCALE.iter().find(|(low, _)| bag >= *low).map_or(25., |s| s.1);
    1. / (1. + (-1.7 * f64::from(spread) / scale).exp())
}

/// Weighted count of empty double- and triple-word squares that a play could reach:
/// a tile lies within seven squares along the row or column with only empty squares
/// between. Triple-word squares weigh three.
pub fn open_lanes(board: &[u8; 225]) -> u32 {
    let mut total = 0;
    for q in 0..225usize {
        if board[q] != 0 {
            continue;
        }
        let (_, word) = premium(q as u8);
        if word < 2 {
            continue;
        }
        let (r, c) = ((q / 15) as i32, (q % 15) as i32);
        let reachable = [(0, 1), (0, -1), (1, 0), (-1, 0)].iter().any(|&(dr, dc)| {
            (1..=7).find_map(|d| {
                let (rr, cc) = (r + dr * d, c + dc * d);
                if !(0..15).contains(&rr) || !(0..15).contains(&cc) {
                    return Some(false);
                }
                (board[(rr * 15 + cc) as usize] != 0).then_some(true)
            }) == Some(true)
        });
        if reachable {
            total += if word >= 3 { 3 } else { 1 };
        }
    }
    total
}

fn after(board: &[u8; 225], action: Action) -> [u8; 225] {
    let mut b = *board;
    if let Action::Place(slots) = action {
        for s in slots.into_iter().take_while(|&s| s != 0) {
            b[usize::from(s >> 6) - 1] = 1;
        }
    }
    b
}

fn tiles(action: Action) -> usize {
    match action {
        Action::Place(slots) => slots.iter().take_while(|&&s| s != 0).count(),
        _ => 0,
    }
}

/// Add the stance's buckets to `field` from `wide`, the static shortlist of
/// the same position in descending order. Returns the actions added, in order.
pub fn inject(view: &View, wide: &[Candidate], field: &mut Vec<Candidate>, stance: Stance) -> Vec<Action> {
    let before = open_lanes(&view.board);
    let left = crate::movegen::tiles_left::by_played(count(&view.unseen) - view.opponent_rack_size);
    let places = || wide.iter().filter(|c| matches!(c.action, Action::Place(_)));
    let lanes = |c: &Candidate| open_lanes(&after(&view.board, c.action));
    let buckets: [(Vec<&Candidate>, usize); 2] = match stance {
        Stance::Ahead => {
            let most = places().map(|c| tiles(c.action)).max().unwrap_or(0).min(HIGH_TILES);
            [
                (
                    places()
                        .filter(|c| {
                            let used = c.action.consumed();
                            STUCK.iter().any(|&t| used[t] > 0) || lanes(c) < before
                        })
                        .collect(),
                    AHEAD_CLOSING,
                ),
                (places().filter(|c| most > 1 && tiles(c.action) >= most).collect(), AHEAD_TILES),
            ]
        }
        Stance::Behind => [
            (wide.iter().filter(|c| matches!(c.action, Action::Exchange(_))).collect(), BEHIND_EXCHANGES),
            (
                places()
                    .filter(|c| c.prior - left[tiles(c.action)] - c.score as f32 >= HIGH_LEAVE || lanes(c) > before)
                    .collect(),
                BEHIND_OPENING,
            ),
        ],
    };
    let mut added = Vec::new();
    for (bucket, quota) in buckets {
        let mut taken = 0;
        for c in bucket {
            if taken == quota {
                break;
            }
            if field.iter().any(|f| f.action == c.action) {
                // Already a candidate: it fills the bucket without adding a root.
                taken += 1;
                continue;
            }
            field.push(c.clone());
            added.push(c.action);
            taken += 1;
        }
    }
    added
}

/// Whether a turn at `bag` with this win probability takes injection.
pub fn stance_for(view: &View, win_prob: f64) -> Option<Stance> {
    let bag = count(&view.unseen) - view.opponent_rack_size;
    (bag <= MAX_BAG).then(|| Stance::of(win_prob)).flatten()
}
