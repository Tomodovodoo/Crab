//! A play-out: static moves from any position to the end of the game, on a
//! board that the worker plays forward and takes back.
use super::{BAGS, Worker, chance, result};
use crate::{
    Rack,
    movegen::Action,
    player::{
        Rng,
        match_expectation::first_empty,
        pre_endgame::state::{MOST, Stand, Tiles},
    },
};
use std::sync::atomic::Ordering::Relaxed;

const _: () = assert!(MOST == *BAGS.end());

pub(super) struct Seat {
    pub rack: Rack,
    pub scores: [i32; 2],
    pub scoreless: u8,
}

impl Seat {
    /// The position after `row` with the other rack and the draw order (last
    /// tile first) known. Seat 0 is the player who made the move.
    pub fn after(&self, row: (Action, i32), theirs: &Rack, bag: &[u8]) -> Stand {
        let mut s = Stand {
            racks: [Tiles::of(&self.rack), Tiles::of(theirs)],
            bag: [0; MOST],
            left: bag.len() as u8,
            turn: 0,
            scoreless: self.scoreless,
            terminal: false,
            scores: self.scores,
        };
        s.bag[..bag.len()].copy_from_slice(bag);
        s.play_with(row, &mut Rng::new(u64::from(bag[0])));
        s.turn_round();
        s
    }
}

/// Plays a move and turns the bag round, so that each seat draws from an end
/// of its own. What one seat draws then does not hang on how many tiles the
/// other's moves took: two root moves share more of a world, and the
/// difference between them has less luck in it.
pub(super) fn step(s: &mut Stand, row: (Action, i32)) {
    s.play(row);
    s.turn_round();
}

impl Worker<'_> {
    /// Plays static moves to the end: seat 0's chance and final spread. The
    /// ground stands at `s` on entry and on return.
    pub(super) fn settle(&mut self, s: &Stand) -> (f64, i32) {
        let (spread, first) = self.play_out(s);
        let value = first.map_or(result(spread), |f| f.seen(f.chance(spread)));
        (value, spread)
    }

    /// The same, with the chance by the curve fitted to solved endings, which
    /// reads the first empty bag and what static play makes of it. On match
    /// positions at 5 to 7 tiles it misjudges a gap between two good moves by
    /// 5.6 points of 100, the final spread alone by 7.8.
    pub(super) fn judge(&mut self, s: &Stand) -> (f64, i32) {
        let (spread, first) = self.play_out(s);
        let value = first.map_or(result(spread), |f| f.seen(first_empty(f.lead, &f.left.rack(), &f.theirs.rack(), Some(f.chance(spread)))));
        (value, spread)
    }

    fn play_out(&mut self, s: &Stand) -> (i32, Option<First>) {
        self.shared.playouts.fetch_add(1, Relaxed);
        let (mut s, depth) = (*s, self.ground.depth());
        let mut first = None;
        while !s.terminal {
            let row = self.finder.best(&mut self.ground, &s);
            if s.left == 0 && first.is_none() {
                let me = s.me();
                first = Some(First { me, lead: s.margin() + row.1, left: s.racks[me] - Tiles::used(row.0), theirs: s.racks[1 - me] });
            }
            self.ground.push(row.0);
            step(&mut s, row);
        }
        self.ground.back_to(depth);
        (s.scores[0] - s.scores[1], first)
    }
}

/// The first empty bag of a line after its mover's static move.
struct First {
    me: usize,
    /// The mover's lead, what it then holds, and the other rack.
    lead: i32,
    left: Tiles,
    theirs: Tiles,
}

impl First {
    /// The mover's chance by the final spread of static play.
    fn chance(&self, spread: i32) -> f64 {
        let mine = if self.me == 0 { spread } else { -spread };
        if self.left.is_empty() && mine > 0 { 1. } else { chance(mine) }
    }

    fn seen(&self, p: f64) -> f64 {
        if self.me == 0 { p } else { 1. - p }
    }
}
