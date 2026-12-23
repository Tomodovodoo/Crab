//! The one time manager. Every player and every caller asks it what a turn may
//! spend: a 1-second game, 25 minutes with an increment, or a fixed time per
//! move.
//!
//! Time left over at the end of a game is worth nothing, so it keeps back only
//! what the turns still to come are likely to use. Turns share the time left by
//! their weight, but one that tends to end by itself, on a proof, is planned at
//! less than its share. What a turn does not use goes to the ones after it: the
//! rule starts afresh from the time left each turn, keeps no state, and can take
//! over a game anywhere. A starting clock, where the caller knows one, only
//! makes the reserve larger.
//!
//! ```text
//! let deadline = Clock::game(remaining, increment).grant(&view).starting(start);
//! ```
//!
//! How a search reads a [`Deadline`]: it stops as soon as its move is proved or
//! the only one, at `target` otherwise, and at `hard` if more time could still
//! change the move. [`Deadline::until`] is that rule. A leader far ahead is no
//! reason to stop: noise is not all that can be wrong, and at the end of a game
//! the time is lost.
use super::View;
use std::time::{Duration, Instant};

/// A player's clock as its turn begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clock {
    /// Time left for this turn and every later one.
    pub remaining: Duration,
    /// Time added after each of the player's moves.
    pub increment: Duration,
    /// The clock the game started on, where known. It only sizes the reserve.
    pub initial: Option<Duration>,
    /// The most this one turn may take, where the rules set that.
    pub cap: Option<Duration>,
    /// What a turn may still cost once its deadline has passed: a late
    /// return, a slow pipe, a loaded machine.
    pub overhead: Duration,
}

/// What the allocator needs to know about the position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Situation {
    /// Tiles in the bag.
    pub bag: usize,
    /// Tiles on the mover's rack.
    pub rack: usize,
}

/// What a turn may spend, from its start. `target <= hard`, and both are above
/// zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grant {
    pub target: Duration,
    pub hard: Duration,
}

/// A grant on the wall clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Deadline {
    pub start: Instant,
    pub target: Instant,
    pub hard: Instant,
}

/// The default `Clock::overhead`. In the 15 December speed match no turn at
/// bags 8 and up came back more than 13 ms late, and none below more than
/// 79 ms, over 9,284 turns that ran on code still in use.
pub const OVERHEAD: Duration = Duration::from_millis(100);
/// A game holds back room for two late turns, and a longer one a twentieth of
/// its clock, up to two seconds. On an overloaded machine the same search came
/// back up to 1.16 s late.
const RESERVE: (u32, Duration) = (20, Duration::from_secs(2));
/// What each later turn costs beyond its search.
const LATER_TURN: Duration = Duration::from_millis(10);
/// The least a turn is given, on a fallen clock too.
const LEAST: Duration = Duration::from_micros(100);

/// A turn's weight by tiles in the bag, linear between knots. Time measured
/// close to worthless at bags 8 and up, and buys proofs at bags 1 to 4.
const WEIGHTS: [(f64, f64); 6] = [(0., 3.), (1., 8.), (4., 8.), (8., 4.), (20., 2.), (40., 1.)];
/// The player's turns to come: one per 7.7 tiles in the bag less the four that
/// go before the next one, and 1.6 with the bag empty (768 recorded games).
/// Whether the game is decided does not count: later turns are decided too then,
/// and saving for them buys nothing.
const PER_TILE: f64 = 0.13;
const NEXT_TURN: usize = 4;
const EMPTY_BAG: f64 = 1.6;
/// Later turns are planned three tenths below their weight: a game can end
/// without them, and time spent now is not left over.
const LATER: f64 = 0.7;
/// The weight of a second or later turn with the bag empty. In 290 games of 60
/// seconds they took 1 ms in the middle and under 1 s together at most, but
/// after a first one without a result they need time too.
const REPEAT: f64 = 1.;
/// How much more a turn may weigh when it is not settled at its target.
const STRETCH: f64 = 2.;

/// The seconds beyond which a turn is more and more likely to have ended by
/// itself. Read off the same 290 games. With an empty bag 95% of the results
/// were proved in 0.15 s, but one in ten took 0.7 s or more for the best spread
/// and one in a hundred 10 s. At one tile three quarters ended within 1.4 s, at
/// two a third within 14 s, at three and four none. From 5 to 14 tiles a third
/// ended early, half of those within 3 s. A clear lead ended a turn then and
/// does not now, but planned so less is left over than with their full share.
fn ends(bag: usize) -> f64 {
    match bag {
        0 => 0.25,
        1 => 1.,
        2 | 5..=ENDS_TO => 15.,
        _ => f64::INFINITY,
    }
}
/// The most tiles at which turns end by themselves.
const ENDS_TO: usize = 14;

/// What a later turn of this share is planned to use: all of a short one, and
/// about the root of the share times `ends` where it is far beyond that.
fn planned(share: f64, ends: f64) -> f64 {
    share / (1. + share / ends).sqrt()
}

impl Clock {
    /// A game clock, with or without an increment.
    pub fn game(remaining: Duration, increment: Duration) -> Self {
        Self { remaining, increment, initial: None, cap: None, overhead: OVERHEAD }
    }

    /// A fixed time for each move.
    pub fn per_move(time: Duration) -> Self {
        Self::game(Duration::MAX, Duration::ZERO).capped(Some(time))
    }

    pub fn started_at(self, initial: Duration) -> Self {
        Self { initial: Some(initial), ..self }
    }

    pub fn capped(self, cap: Option<Duration>) -> Self {
        Self { cap, ..self }
    }

    pub fn with_overhead(self, overhead: Duration) -> Self {
        Self { overhead, ..self }
    }

    /// What this turn may spend: above zero even on a fallen clock, and never
    /// more than is left after the reserve.
    pub fn grant(&self, now: impl Into<Situation>) -> Grant {
        let now = now.into();
        let turns = now.to_come();
        let increment = self.increment.as_secs_f64();
        let start = self.initial.unwrap_or_default().max(self.remaining);
        let reserve = self.overhead.saturating_mul(2).max((start / RESERVE.0).min(RESERVE.1)).as_secs_f64()
            + turns * (LATER_TURN.as_secs_f64() - increment).max(0.);
        let left = after_reserve(self.remaining.as_secs_f64(), reserve);
        let most = self.cap.map_or(f64::INFINITY, |cap| (cap - self.overhead.min(cap / 4)).as_secs_f64()).min(left);
        let pool = left + turns * increment;
        let weight = by_bag(now.bag);
        let share = |weight: f64| {
            let time = now.share(weight, pool).min(most);
            Duration::try_from_secs_f64(time).unwrap_or(Duration::MAX).max(LEAST)
        };
        Grant { target: share(weight), hard: share(STRETCH * weight) }
    }
}

/// `time` less `reserve`. Once that would leave under a fifth of the time, it
/// fades out instead, so a short clock still searches a little and what is
/// left outlasts many more late turns.
fn after_reserve(time: f64, reserve: f64) -> f64 {
    let ratio = time / reserve;
    if ratio > 1.25 { time - reserve } else { reserve / 4. * (ratio / 1.25).powi(5) }
}

impl Situation {
    /// The mover's turns expected after this one.
    fn to_come(self) -> f64 {
        if self.bag == 0 {
            // Few games last beyond the turn that plays out.
            return 0.1 + 0.1 * self.rack as f64;
        }
        PER_TILE * self.bag.saturating_sub(NEXT_TURN) as f64 + EMPTY_BAG
    }

    /// This turn's part of `pool` at `weight`: the level at which it and what
    /// is planned for the later turns take up all of it.
    fn share(self, weight: f64, pool: f64) -> f64 {
        let tiles = self.bag.saturating_sub(NEXT_TURN);
        let steady: f64 = (ENDS_TO + 1..=tiles).map(by_bag).sum();
        let needed = |level: f64| {
            let later = if self.bag == 0 {
                self.to_come() * REPEAT * level
            } else {
                let turn = |bag| planned(by_bag(bag) * level, ends(bag));
                let ending: f64 = (1..=tiles.min(ENDS_TO)).map(turn).sum();
                LATER * (PER_TILE * (steady * level + ending) + turn(0))
            };
            weight * level + later
        };
        let (mut low, mut high) = (0., pool / weight);
        for _ in 0..40 {
            let level = (low + high) / 2.;
            if needed(level) > pool { high = level } else { low = level }
        }
        weight * low
    }
}

fn by_bag(bag: usize) -> f64 {
    let bag = bag as f64;
    let after = WEIGHTS.partition_point(|&(knot, _)| knot <= bag);
    let (low, a) = WEIGHTS[after - 1];
    WEIGHTS.get(after).map_or(a, |&(high, b)| a + (b - a) * (bag - low) / (high - low))
}

impl From<&View> for Situation {
    fn from(view: &View) -> Self {
        let count = |rack: &crate::Rack| rack.iter().map(|&n| usize::from(n)).sum::<usize>();
        Self {
            bag: count(&view.unseen) - view.opponent_rack_size,
            rack: count(&view.rack),
        }
    }
}

impl Grant {
    /// The grant of a turn that began at `start`.
    pub fn starting(self, start: Instant) -> Deadline {
        // A fixed time per move can be longer than an Instant holds.
        let at = |time: Duration| start.checked_add(time).unwrap_or(start + Duration::from_secs(1 << 30));
        Deadline { start, target: at(self.target), hard: at(self.hard) }
    }
}

impl Deadline {
    /// How long a search may run: to `hard` while its move is still open, else
    /// to `target`. A search whose move is proved stops without asking.
    pub fn until(&self, open: bool) -> Instant {
        if open { self.hard } else { self.target }
    }
}

/// A search to one fixed moment.
impl From<Instant> for Deadline {
    fn from(until: Instant) -> Self {
        Self { start: Instant::now(), target: until, hard: until }
    }
}

#[cfg(test)]
mod tests;
