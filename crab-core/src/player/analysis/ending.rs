//! What an empty bag is worth once it is played out or solved from there.
use crate::{
    klv::Klv,
    movegen::{Action, Kwg},
    player::{Rng, State, best, endgame::v2, late_mid},
};
use std::{cmp::Ordering, sync::atomic::AtomicBool, time::Instant};

/// An empty bag played out with static moves on both sides.
pub(in crate::player) struct Played {
    /// The first seat's chance and final spread.
    pub p: f64,
    pub spread: i32,
    pub moves: usize,
    pub first: (Action, i32),
}

/// Plays `s`, a game that is not over, out: `best` says the static move of a
/// position and `play` makes it.
pub(in crate::player) fn played_by<S>(mut s: S, state: impl Fn(&S) -> &State<'_>, mut step: impl FnMut(&mut S, &mut Rng) -> (Action, i32)) -> Played {
    let (me, mut rng) = (state(&s).turn, Rng::new(0));
    let first = step(&mut s, &mut rng);
    let (mut moves, out) = (1, state(&s).terminal);
    while !state(&s).terminal {
        step(&mut s, &mut rng);
        moves += 1;
    }
    let spread = state(&s).scores[0] - state(&s).scores[1];
    let mine = if me == 0 { spread } else { -spread };
    // Going out at once with the lead is a win whatever the other side holds.
    let p = if out && mine > 0 { 1. } else { late_mid::chance(mine) };
    Played { p: if me == 0 { p } else { 1. - p }, spread, moves, first }
}

pub(in crate::player) fn played(kwg: &Kwg, klv: &Klv, s: &State<'_>) -> Played {
    played_by(s.clone(), |s| s, |s, rng| {
        let row = best(kwg, klv, s);
        s.play(row.0, row.1, rng);
        row
    })
}

pub(in crate::player) struct Solved {
    /// The first seat's chance and final spread.
    pub p: f64,
    pub spread: i32,
    /// The result is proved.
    pub proved: bool,
    pub nodes: u64,
}

/// The same under `cap` nodes of the endgame solver, where `known`, the chance
/// and spread of static play, leaves the ending open. None when it was cut
/// short.
pub(in crate::player) fn solved(kwg: &Kwg, s: &State<'_>, known: (f64, i32), cap: u64, stops: [Option<&AtomicBool>; 3], deadline: Instant) -> Option<Solved> {
    let seen = |p: f64, spread: i32| if s.turn == 0 { (p, spread) } else { (1. - p, -spread) };
    let (mine, spread) = seen(known.0, known.1);
    if !(0.015..0.99).contains(&mine) {
        return Some(Solved { p: known.0, spread: known.1, proved: false, nodes: 0 });
    }
    let view = s.reply_view();
    let all = std::array::from_fn(|t| view.rack[t] + view.unseen[t]);
    let r = v2::Leaves::new(kwg, &all).solve(&view, &s.prepared, cap, deadline, stops)?;
    // The spread is the solve's estimate, on the proved side of zero.
    let (mine, spread) = match r.wdl {
        Some(Ordering::Greater) => (1., r.estimate.max(1)),
        Some(Ordering::Less) => (0., r.estimate.min(-1)),
        Some(Ordering::Equal) => (0.5, 0),
        None => (late_mid::chance_searched(spread, r.estimate, cap), r.estimate),
    };
    let (p, spread) = seen(mine, spread);
    Some(Solved { p, spread, proved: r.wdl.is_some(), nodes: r.nodes })
}
