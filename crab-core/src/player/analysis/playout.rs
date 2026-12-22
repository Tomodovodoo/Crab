//! One world of an analysis, played from a root move to its value.
use super::{Inner, Rule, mix};
use crate::{
    Rack,
    klv::Klv,
    lanes::LaneSet,
    movegen::{Action, Kwg, Prepared, words},
    player::{DrawBag, Rng, State, View, count, endgame::v2, leave_term, match_expectation, plystats::Trace},
};
use std::{
    cell::RefCell,
    cmp::Ordering as Order,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

/// When a playout must end: its world is then dropped.
#[derive(Clone, Copy)]
pub(super) struct Until<'a> {
    pub stop: &'a AtomicBool,
    pub deadline: Instant,
}

impl Until<'_> {
    pub fn over(&self) -> bool {
        self.stop.load(Ordering::Relaxed) || Instant::now() >= self.deadline
    }
}

/// A playout's result for the root mover.
pub(super) struct Outcome {
    pub mp: f64,
    pub spread: f64,
    /// It reached an empty bag under a node cap, and the result from there
    /// was proved.
    pub endgame: bool,
    pub proved: bool,
    /// Work in static moves (20 to 45 us each), counted and not timed, so
    /// what an analysis does next never depends on the machine.
    pub cost: f64,
    pub trace: Trace,
}

/// Static moves that take as long as one endgame node, which generates a
/// move list, and one of its leaves, which does not.
const NODE: f64 = 0.4;
const LEAF: f64 = 0.02;

/// Match points static equity promises each move: `margin` is the mover's
/// lead, `equity` each move's score plus leave. Over 192 recorded roots the
/// searched gaps between moves were about 0.9 times the curve's at bags 15
/// and up, and 1.1 times at 8 to 14.
pub(super) fn static_values(margin: i32, bag: usize, equity: impl Iterator<Item = f32>) -> Vec<f64> {
    equity
        .map(|e| match_expectation::win(f64::from(margin) + f64::from(e), bag.max(1), 1, false))
        .collect()
}

/// How far six-ply rollouts stray from static equity's ranking, in match
/// points in an even game: the review's residuals (0.020 at bags 31 and up,
/// 0.031 at 15 to 30) widened by half, and guesses in line with them below.
pub(super) fn static_spread(bag: usize) -> f64 {
    match bag {
        31.. => 0.03,
        15..=30 => 0.045,
        8..=14 => 0.055,
        _ => 0.08,
    }
}

thread_local! {
    /// Each worker's endgame table and its size, cleared before every solve:
    /// what a node cap proves must not depend on earlier worlds.
    static TABLE: RefCell<Option<(usize, v2::Table)>> = const { RefCell::new(None) };
}

/// The game from an empty bag on: its result proved within `cap` nodes, or
/// played out with static moves after the solver's best one.
fn finish(kwg: &Kwg, klv: &Klv, state: &mut State<'_>, cap: u64, until: Until<'_>, cost: &mut f64) -> (Option<Order>, f64) {
    let me = state.turn;
    let sign = |s: &State<'_>| f64::from(s.scores[0] - s.scores[1]);
    let mut first = None;
    if cap > 0 {
        let buckets = (cap as usize / 4).clamp(1 << 12, 1 << 16).next_power_of_two();
        let r = TABLE.with_borrow_mut(|slot| {
            if slot.as_ref().is_none_or(|t| t.0 != buckets) {
                *slot = Some((buckets, v2::Table::new(buckets)));
            }
            let table = &slot.as_ref().expect("table").1;
            table.clear();
            v2::solve_wdl_stop_in(table, kwg, &state.reply_view(), until.deadline, cap, until.stop)
        });
        *cost += 1. + NODE * r.nodes as f64 + LEAF * r.leaves as f64;
        if let Some(mine) = r.wdl {
            let (won, estimate) = if me == 0 { (mine, r.estimate) } else { (mine.reverse(), -r.estimate) };
            // The spread is the search's estimate, on the proved side of zero.
            let spread = match won {
                Order::Greater => estimate.max(1),
                Order::Less => estimate.min(-1),
                Order::Equal => 0,
            };
            return (Some(won), f64::from(spread));
        }
        if r.depth > 0 {
            first = Some(r.best);
        }
    }
    let mut unused = Rng::new(0);
    while !state.terminal {
        let (action, score) = first.take().unwrap_or_else(|| {
            *cost += 1.;
            crate::player::best(kwg, klv, state)
        });
        state.play(action, score, &mut unused);
    }
    (None, sign(state))
}

/// Play on from `state` under `rule`. `leaves` holds what each seat kept at
/// its last move and `first` the reply already found for a static opponent.
#[allow(clippy::too_many_arguments)]
pub(super) fn playout(
    kwg: &Kwg,
    klv: &Klv,
    mut state: State<'_>,
    mut leaves: [Rack; 2],
    rng: &mut Rng,
    mut first: Option<(Action, i32)>,
    rule: Rule,
    seed: u64,
    until: Until<'_>,
) -> Outcome {
    let (plies, inner, cap) = match rule {
        // A rule counts the root move.
        Rule::Plies(p) => (p - 1, None, None),
        Rule::Game { replies, cap } => (200, replies, Some(cap)),
    };
    let mut trace = Trace::default();
    let mut cost = 0.;
    let mut ply = 0;
    while !state.terminal && ply < plies && !(cap.is_some() && state.bag.is_empty()) {
        let (action, score) = first.take().unwrap_or_else(|| match inner {
            Some(inner) if (1..=inner.bag).contains(&state.bag.len()) => {
                reply(kwg, klv, &state, inner, mix(seed ^ (ply as u64 + 1).wrapping_mul(0x2545f4914f6cdd1d)), until, &mut cost)
            }
            _ => {
                cost += 1.;
                crate::player::best(kwg, klv, &state)
            }
        });
        if inner.is_some() && until.over() {
            break;
        }
        // The plies reported end at the move that empties the bag, whatever
        // the rule plays on to.
        if !state.bag.is_empty() {
            trace.record(ply, action, score, &state.board);
        }
        let actor = state.turn;
        // Nothing reads the board after a cut-off rollout's last ply.
        leaves[actor] = if cap.is_none() && ply + 1 == plies {
            state.advance(action, score, action.consumed(), rng)
        } else {
            state.play(action, score, rng)
        };
        ply += 1;
    }
    let (mut endgame, mut proved) = (false, None);
    let spread = match cap {
        Some(cap) if !state.terminal && state.bag.is_empty() => {
            endgame = cap > 0;
            let (result, spread) = finish(kwg, klv, &mut state, cap, until, &mut cost);
            proved = result;
            spread
        }
        _ => state.value(klv, 0, &leaves),
    };
    Outcome {
        mp: match proved {
            Some(_) => match_expectation::value(spread, 0, 0, true),
            None if state.terminal || state.bag.is_empty() => match_expectation::value(spread, state.bag.len(), state.turn, state.terminal),
            None => state.match_points(klv, &leaves),
        },
        spread,
        endgame,
        proved: proved.is_some(),
        cost: cost.max(1.),
        trace,
    }
}

/// A searching player's move, from what that player can see: its own rack
/// and the pool of tiles it cannot. Its best static moves are played on
/// common deals of that pool, two replies ahead or, with seven or fewer
/// tiles in the bag, to the end of the game. Their results move the static
/// ranking only as far as so few deals can be trusted, so the player is
/// never worse than its static self by the luck of eight deals.
fn reply(kwg: &Kwg, klv: &Klv, state: &State<'_>, inner: Inner, seed: u64, until: Until<'_>, cost: &mut f64) -> (Action, i32) {
    let view = state.reply_view();
    let bag = state.bag.len();
    *cost += 3.;
    let field = words::top_k(&state.prepared, kwg.word_map(), &view.rack, bag, leave_term(klv, None), inner.width);
    let top = (field[0].action, field[0].score);
    let values = static_values(view.scores[0] - view.scores[1], bag, field.iter().map(|c| c.equity));
    let scale = scale(values[0]);
    let spread = static_spread(bag) * scale;
    // Moves the static gap already rules out are not played.
    let live = values.iter().take_while(|&&v| values[0] - v < 3. * spread).count();
    if live < 2 {
        return top;
    }
    let after: Vec<_> = field[..live].iter().map(|c| afterboard(kwg, &state.board, &state.prepared, c.action)).collect();
    let pool = tiles(&view.unseen);
    let mut sums = vec![(0f64, 0f64); live];
    let deep = if bag <= 7 { usize::MAX } else { 2 };
    for deal in 0..inner.worlds {
        let mut rng = Rng::new(mix(seed ^ (deal as u64 + 1).wrapping_mul(0xd1342543de82ef95)));
        let (theirs, draws) = deal_uniform(&pool, view.opponent_rack_size, &mut rng);
        let stream = rng.next();
        let mut replies = words::CommonReplies::new(&theirs, klv);
        let mut base = 0.;
        for (i, (c, (board, prepared, dirty))) in field.iter().zip(&after).enumerate() {
            if until.over() {
                return top;
            }
            let mut rng = Rng(stream);
            let mut s = root(kwg, &view, *board, prepared.clone(), theirs, draws);
            let mut leaves = [[0; 27]; 2];
            leaves[0] = s.advance(c.action, c.score, c.action.consumed(), &mut rng);
            let mut ply = 0;
            while !s.terminal && ply < deep {
                let (action, score) = if ply == 0 && !s.bag.is_empty() {
                    let r = replies.best(&s.prepared, s.bag.len(), dirty.0);
                    (r.action, r.score)
                } else {
                    crate::player::best(kwg, klv, &s)
                };
                *cost += 1.;
                let actor = s.turn;
                leaves[actor] = if ply + 1 == deep {
                    s.advance(action, score, action.consumed(), &mut rng)
                } else {
                    s.play(action, score, &mut rng)
                };
                ply += 1;
            }
            let x = s.match_points(klv, &leaves);
            if i == 0 {
                base = x;
            }
            sums[i].0 += x - base;
            sums[i].1 += (x - base).powi(2);
        }
    }
    // One noise figure for the field, steadied by what such deals usually show.
    let n = inner.worlds as f64;
    let seen: f64 = sums[1..].iter().map(|(s, q)| q - s * s / n).sum();
    let noise = (8. * (0.15 * scale).powi(2) + seen) / (8. + (n - 1.) * (live - 1) as f64) / n;
    let trust = spread * spread / (spread * spread + noise);
    let gain = |i: usize| {
        let guess = values[i] - values[0];
        guess + trust * (sums[i].0 / n - guess)
    };
    let mut best = 0;
    for i in 1..live {
        if gain(i) > gain(best) {
            best = i;
        }
    }
    (field[best].action, field[best].score)
}

/// How much of an even game's uncertainty is left at a winning chance `p`:
/// match-point errors shrink toward a decided game.
pub(super) fn scale(p: f64) -> f64 {
    (4. * p * (1. - p)).clamp(0.05, 1.)
}

/// The board after a root move, its cross-checks, and the lanes it changed.
pub(super) type Afterboard<'k> = ([u8; 225], Prepared<'k>, LaneSet);

pub(super) fn afterboard<'k>(kwg: &'k Kwg, board: &[u8; 225], prepared: &Prepared<'k>, action: Action) -> Afterboard<'k> {
    let (mut board, mut prepared) = (*board, prepared.clone());
    let dirty = match action {
        Action::Place(slots) => State::place(kwg, &mut board, &mut prepared, &slots),
        _ => LaneSet::default(),
    };
    (board, prepared, dirty)
}

/// The mover of `view` to play in one world, on a board already prepared.
pub(super) fn root<'k>(kwg: &'k Kwg, view: &View, board: [u8; 225], prepared: Prepared<'k>, theirs: Rack, bag: DrawBag) -> State<'k> {
    State {
        kwg,
        board,
        prepared,
        racks: [view.rack, theirs],
        bag,
        scores: view.scores,
        turn: 0,
        scoreless: view.scoreless,
        terminal: false,
    }
}

/// A multiset as a list of tiles.
pub(super) fn tiles(rack: &Rack) -> Vec<u8> {
    let mut out = Vec::with_capacity(count(rack));
    for (tile, &n) in rack.iter().enumerate() {
        out.extend(std::iter::repeat_n(tile as u8, usize::from(n)));
    }
    out
}

/// A uniform deal of the unseen tiles: the other rack and the ordered bag.
pub(super) fn deal_uniform(pool: &[u8], held: usize, rng: &mut Rng) -> (Rack, DrawBag) {
    let mut tiles = [0u8; 100];
    let tiles = &mut tiles[..pool.len()];
    tiles.copy_from_slice(pool);
    rng.shuffle(tiles);
    let (held, rest) = tiles.split_at(held);
    let mut rack = [0u8; 27];
    for &t in held {
        rack[usize::from(t)] += 1;
    }
    (rack, DrawBag::new(rest))
}
