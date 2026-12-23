//! One rollout of a race: a root move in a sampled world, then a reply at
//! every ply up to the horizon. It owns the position it starts from, so that a
//! thread may still be at work when its race has left.
use super::{PrefetchedReplies, PreparedMenu, PublicReplies, greedy, greedy::Deal};
use crate::{
    Rack,
    klv::Klv,
    lanes::{LaneSet, placed_tiles},
    movegen::{
        Action, Cell, Kwg, Prepared,
        words::{Replies, ReplyMap},
    },
    player::{
        Candidate, Rng, State, View, best, count, match_expectation, midgame,
        pre_endgame::state::{Finder, Ground, Statics, Tiles},
    },
};
use std::{
    sync::{Arc, OnceLock, atomic::{AtomicU64, Ordering::Relaxed}},
    time::Instant,
};

pub(super) type FirstReply<'a> = &'a (dyn Fn(usize, &Prepared<'_>, &Rack, usize) -> (Action, i32) + Sync);

/// Who picks the replies, where it is not the best static move.
#[derive(Clone, Copy)]
pub(super) enum Steer<'a> {
    Static,
    Searched(PublicReplies<'a>),
    /// Only the first reply, on eligible afterboards.
    First(FirstReply<'a>),
    Prefetched(&'a dyn PrefetchedReplies),
    Map(&'a ReplyMap),
}

/// A root move and the board it leaves.
struct Root {
    action: Action,
    score: i32,
    used: Rack,
    board: [u8; 225],
    cells: [[Cell; 225]; 2],
    /// Lanes that differ from the root's.
    dirty: LaneSet,
}

/// The root's board, and the lists of its lanes' plays that the threads of a
/// race make together.
struct Common {
    view: View,
    cells: [[Cell; 225]; 2],
    statics: OnceLock<Statics>,
    /// Rollouts played by all threads.
    played: AtomicU64,
}

/// Rollouts of a race before its threads go over to boards of their own. The
/// lists cost more than they save in a race that ends after a few hundred.
/// Tests go over at once: there every move is held against `player::best`.
const PAYS: u64 = if cfg!(test) { 0 } else { 256 };

/// What a thread keeps from one rollout to the next.
pub(super) enum Hand<'t> {
    /// What is known of the root's lanes, by rack.
    Racks(Replies),
    /// One board, played forward and taken back, and the static moves on it.
    Board(Box<(Ground<'t>, Finder<'t>)>),
}

impl<'t> Hand<'t> {
    pub(super) fn lend(&mut self) -> Lent<'_, 't> {
        match self {
            Hand::Racks(replies) => Lent::Racks(replies),
            Hand::Board(pair) => {
                let (ground, finder) = &mut **pair;
                Lent::Board(ground, finder)
            }
        }
    }
}

/// A thread's hand, for one rollout.
pub(super) enum Lent<'h, 't> {
    Nothing,
    Racks(&'h mut Replies),
    Board(&'h mut Ground<'t>, &'h mut Finder<'t>),
}

/// The mover's static move, with the board on the ground.
#[cfg_attr(not(test), allow(unused_variables))]
fn found<'t>(state: &State<'_>, klv: &Klv, ground: &mut Ground<'t>, finder: &mut Finder<'t>) -> (Action, i32) {
    let [rack, theirs] = [state.turn, 1 - state.turn].map(|seat| Tiles::of(&state.racks[seat]));
    let row = finder.reply(ground, rack, theirs, state.bag.len());
    #[cfg(test)]
    assert_eq!(row, best(state.kwg, klv, state));
    row
}

#[derive(Clone)]
pub(super) struct Rollouts<'a> {
    kwg: Kwg,
    klv: Klv,
    rack: Rack,
    scores: [i32; 2],
    scoreless: u8,
    /// All deals for a move have the same public afterboard.
    roots: Arc<[Root]>,
    /// Set by `share`.
    common: Option<Arc<Common>>,
    seed: u64,
    plies: usize,
    steer: Steer<'a>,
    /// Each seat refills from its own end of the shuffled bag.
    pub seat_draws: bool,
    /// Offline calibration of the sampled state at the horizon.
    pub weights: Option<[f64; 20]>,
    /// Price a line on crab-deep-v2's own curve.
    pub own_curve: bool,
    /// A line stops as the bag runs out: static moves are a poor ending. See
    /// [`match_expectation::first_empty`].
    pub ends_empty: bool,
    /// Keep the moves of the line.
    pub history: bool,
    /// Keep the last reply as its player saw the board.
    pub public_afterboard: bool,
}

/// Where a rollout stopped.
pub(super) struct End<'s> {
    pub state: State<'s>,
    pub kept: [Rack; 2],
    pub draws: Rng,
    pub history: greedy::BranchHistory,
    pub last: Option<super::LastPlay>,
    /// The mover's static move, if known, where the bag has just run out.
    closing: Option<(Action, i32)>,
    /// The root seat's spread with what the racks are worth.
    pub base: f64,
}

impl<'a> Rollouts<'a> {
    pub(super) fn new(kwg: &Kwg, klv: &Klv, view: &View, field: &[Candidate], seed: u64, plies: usize, steer: Steer<'a>) -> Self {
        let prepared = Prepared::new(kwg, &view.board);
        let roots = field.iter().map(|c| {
            let (mut board, mut child) = (view.board, prepared.clone());
            let dirty = match c.action {
                Action::Place(slots) => State::place(kwg, &mut board, &mut child, &slots),
                _ => LaneSet::default(),
            };
            Root { action: c.action, score: c.score, used: c.action.consumed(), board, cells: child.cells, dirty }
        }).collect();
        Self {
            kwg: kwg.clone(),
            klv: klv.clone(),
            rack: view.rack,
            scores: view.scores,
            scoreless: view.scoreless,
            roots,
            common: None,
            seed,
            plies,
            steer,
            seat_draws: false,
            weights: None,
            own_curve: false,
            ends_empty: false,
            history: false,
            public_afterboard: false,
        }
    }

    /// Lets the threads find static moves together, from the plays of each
    /// lane. That is for lines of which only `value` is read.
    pub(super) fn share(&mut self, view: &View) {
        let plain = matches!(self.steer, Steer::Static) && self.own_curve && self.weights.is_none() && !self.history && !self.public_afterboard;
        if plain && Statics::fits(view) {
            self.common = Some(Arc::new(Common {
                view: view.clone(),
                cells: Prepared::new(&self.kwg, &view.board).cells,
                statics: OnceLock::new(),
                played: AtomicU64::new(0),
            }));
        }
    }

    /// Gives a thread that goes rack by rack a board, once that pays.
    pub(super) fn equip<'t>(&'t self, hand: &mut Hand<'t>) {
        if let Hand::Racks(_) = hand
            && let Some(common) = &self.common
            && common.played.load(Relaxed) >= PAYS
        {
            let statics = common.statics.get_or_init(|| Statics::new(&common.view));
            let prepared = Prepared::from_cells(&self.kwg, common.cells);
            *hand = Hand::Board(Box::new((
                Ground::new(&self.kwg, &self.klv, &common.view.board, &prepared, statics),
                Finder::new(&self.klv, statics),
            )));
        }
    }

    /// Notes that `n` more rollouts were played.
    pub(super) fn played(&self, n: usize) {
        if let Some(common) = &self.common {
            common.played.fetch_add(n as u64, Relaxed);
        }
    }

    /// The same rollouts without a tie to the caller, if none of its data
    /// picks replies.
    pub(super) fn freed(&self) -> Option<Rollouts<'static>> {
        matches!(self.steer, Steer::Static).then(|| Rollouts {
            kwg: self.kwg.clone(),
            klv: self.klv.clone(),
            rack: self.rack,
            scores: self.scores,
            scoreless: self.scoreless,
            roots: self.roots.clone(),
            common: self.common.clone(),
            seed: self.seed,
            plies: self.plies,
            steer: Steer::Static,
            seat_draws: self.seat_draws,
            weights: self.weights,
            own_curve: self.own_curve,
            ends_empty: self.ends_empty,
            history: self.history,
            public_afterboard: self.public_afterboard,
        })
    }

    /// Plays root move `i` in world `number`. None once `over` says that the
    /// time is up, which it must from `until` on.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn play(
        &self, deal: &Deal, number: u64, menu: Option<&PreparedMenu>, i: usize,
        until: Instant, over: impl Fn() -> bool, hand: Lent<'_, '_>,
    ) -> Option<End<'_>> {
        crate::profile_scope!(Tree);
        let (kwg, klv, plies) = (&self.kwg, &self.klv, self.plies);
        let (rack, bag, common, use_model) = deal;
        let root = &self.roots[i];
        let (mut replies, mut table) = match hand {
            Lent::Nothing => (None, None),
            Lent::Racks(replies) => (Some(replies), None),
            Lent::Board(ground, finder) => {
                ground.back_to(0);
                ground.push(root.action);
                (None, Some((ground, finder)))
            }
        };
        // Then `state` has the racks and the bag, and only tests its board.
        let bare = table.is_some() && !cfg!(test);
        let mut state = State {
            kwg,
            board: root.board,
            prepared: Prepared::from_cells(kwg, root.cells),
            racks: [self.rack, *rack],
            bag: *bag,
            scores: self.scores,
            turn: 0,
            scoreless: self.scoreless,
            terminal: false,
        };
        let mut draws = Rng::new(*common);
        let mut kept = [[0; 27]; 2];
        kept[0] = state.advance(root.action, root.score, root.used, &mut draws);
        let mut history = greedy::BranchHistory::default();
        if self.history {
            history.push(0, root.action, root.score);
        }
        let mut last = None;
        // Inner re-deals use an ordinal stream. Never seed a public reply
        // from a private refill, bag permutation or exchange stream.
        let mut policy_seeds = Rng::new((self.seed ^ 0x40c309d4deaf9ef5).wrapping_add(number));
        // Every cached board descends from this turn's root. The union of
        // its edits and ours covers every lane that can differ, at any ply.
        let mut changed = root.dirty.0;
        for ply in 1..plies {
            if over() {
                return None;
            }
            if state.terminal || self.ends_empty && state.bag.is_empty() {
                break;
            }
            // Root seat already drew from the back. Reorient on each handoff,
            // including a pass. Uniform insertion after an exchange is unchanged.
            if self.seat_draws {
                state.bag.reverse();
            }
            let first = ply == 1 && state.bag.len() >= 8 && state.scoreless < 5;
            let supplied = match self.steer {
                Steer::Searched(replies)
                    if !state.bag.is_empty() && !matches!(replies.policy, midgame::ReplySearch::Static) =>
                {
                    Some(midgame::decision(kwg, klv, &state.reply_view(), policy_seeds.next(), until, replies.policy)?)
                }
                Steer::First(reply) if first => {
                    Some(reply(i, &state.prepared, &state.racks[state.turn], state.bag.len()))
                }
                Steer::Prefetched(p) if first => menu.and_then(|m| m[i]).map(|(action, score, changed)| {
                    p.consumed(changed);
                    (action, score)
                }),
                _ => None,
            };
            let plane = match self.steer {
                Steer::Map(map) => map.at(state.scores[state.turn] - state.scores[1 - state.turn], state.bag.len()),
                _ => None,
            };
            let (a, s) = crate::profiled!(Replies, match supplied {
                Some(mv) => mv,
                _ if let Some(plane) = plane => {
                    let rack = &state.racks[state.turn];
                    let replies = replies.as_deref_mut().expect("a race with a reply map keeps tables");
                    let winner = replies.best_mapped(&state.prepared, rack, state.bag.len(), klv, plane);
                    (winner.action, winner.score)
                }
                _ if let Some((ground, finder)) = &mut table => found(&state, klv, ground, finder),
                _ if !state.bag.is_empty() && let Some(replies) = replies.as_deref_mut() => {
                    let rack = &state.racks[state.turn];
                    let winner = replies.best(&state.prepared, rack, state.bag.len(), klv, changed);
                    #[cfg(test)]
                    assert_eq!((winner.action, winner.score), best(kwg, klv, &state));
                    (winner.action, winner.score)
                }
                _ => best(kwg, klv, &state),
            });
            if self.public_afterboard && ply + 1 == plies && state.bag.len() >= 8 && state.scoreless < 5 {
                last = Some((state.reply_view(), a, s));
            }
            let seat = state.turn;
            if self.history {
                history.push(seat, a, s);
            }
            if let Some((ground, _)) = &mut table {
                ground.push(a);
            }
            if let Action::Place(slots) = a && !bare {
                if ply + 1 < plies || *use_model || self.ends_empty && count(&a.consumed()) >= state.bag.len() {
                    changed |= State::place(kwg, &mut state.board, &mut state.prepared, &slots).0;
                } else if self.weights.is_some() {
                    for (square, tile) in placed_tiles(&slots) {
                        state.board[square] = tile;
                    }
                }
            }
            kept[seat] = state.advance(a, s, a.consumed(), &mut draws);
        }
        let base = state.value(klv, 0, &kept);
        let closing = match &mut table {
            Some((ground, finder)) if self.ends_empty && !state.terminal && state.bag.is_empty() => Some(found(&state, klv, ground, finder)),
            _ => None,
        };
        Some(End { state, kept, draws, history, last, closing, base })
    }

    /// The root seat's match points where a rollout stopped.
    pub(super) fn value(&self, end: &End<'_>) -> f64 {
        let End { state, kept, base, closing, .. } = end;
        match &self.weights {
            Some(weights) if !state.terminal => {
                debug_assert_eq!(state.turn, 0);
                let x = match_expectation::state_features(*base, state.bag.len(), &state.racks[0], &state.racks[1], &state.board);
                let odds: f64 = x.iter().zip(weights).map(|(a, b)| a * b).sum();
                1. / (1. + (-odds).exp())
            }
            _ if self.ends_empty && state.bag.is_empty() && !state.terminal => match *closing {
                Some(row) => state.first_empty_by(row, None),
                None => state.first_empty(&self.klv, None),
            },
            _ if self.own_curve => state.match_points(&self.klv, kept),
            _ => match_expectation::value(*base, state.bag.len(), state.turn, state.terminal),
        }
    }
}
