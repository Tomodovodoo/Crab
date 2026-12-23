//! Doors into the late-game solvers for `examples/late_bench.rs`. Nothing in
//! play calls them.
use super::{DrawBag, Rng, State, View, best, endgame::v2};
use crate::{
    klv::Klv,
    movegen::{Action, Kwg, Prepared},
};
use std::time::{Duration, Instant};

/// Frees what finished solvers left behind for the next, so that a measured
/// run starts from the same state every time.
pub fn cold() {
    v2::cool();
    super::pre_endgame::cool();
}

/// One pre-endgame worker's empty-bag solver. Its pool is what the turn's
/// must hold as far as the solves so far tell; past any turn's size, it
/// starts again from the next solve.
pub struct Short<'k> {
    kwg: &'k Kwg,
    solver: Option<v2::Leaves<'k>>,
    pool: crate::Rack,
    far: Instant,
}

impl<'k> Short<'k> {
    pub fn new(kwg: &'k Kwg) -> Self {
        Self { kwg, solver: None, pool: [0; 27], far: Instant::now() + Duration::from_secs(1 << 30) }
    }
    /// As the pre-endgame search asks: `prepared` holds the view's cells.
    pub fn solve(&mut self, view: &View, prepared: &Prepared<'k>, cap: u64) -> v2::Solution {
        let tiles: crate::Rack = std::array::from_fn(|t| view.rack[t] + view.unseen[t]);
        if self.solver.is_none() || (0..27).any(|t| tiles[t] > self.pool[t]) {
            let both: crate::Rack = std::array::from_fn(|t| tiles[t].max(self.pool[t]));
            self.pool = if super::count(&both) <= 21 { both } else { tiles };
            self.solver = Some(v2::Leaves::new(self.kwg, &self.pool));
        }
        let solver = self.solver.as_mut().expect("just made");
        solver.solve(view, prepared, cap, self.far, [None; 3]).expect("nothing stops it")
    }
}

/// A position with the unseen tiles dealt in one fixed way.
pub struct Table<'k>(State<'k>);

impl<'k> Table<'k> {
    pub fn new(kwg: &'k Kwg, view: &View, seed: u64) -> Self {
        let mut unseen: Vec<u8> =
            view.unseen.iter().enumerate().flat_map(|(t, &n)| std::iter::repeat_n(t as u8, n.into())).collect();
        Rng::new(seed).shuffle(&mut unseen);
        let bag = unseen.split_off(view.opponent_rack_size);
        let mut theirs = [0; 27];
        for t in unseen {
            theirs[usize::from(t)] += 1;
        }
        Self(State {
            kwg,
            board: view.board,
            prepared: Prepared::new(kwg, &view.board),
            racks: [view.rack, theirs],
            bag: DrawBag::new(&bag),
            scores: view.scores,
            turn: 0,
            scoreless: view.scoreless,
            terminal: false,
        })
    }
    /// The static move of every rollout.
    pub fn best(&self, klv: &Klv) -> (Action, i32) {
        best(self.0.kwg, klv, &self.0)
    }
    /// The same move, from every legal one valued by itself.
    pub fn exhaustive(&self, klv: &Klv) -> (Action, i32) {
        let s = &self.0;
        let other = s.bag.is_empty().then_some(&s.racks[1]);
        let top = crate::movegen::best::exhaustive(&s.prepared, &s.racks[0], s.bag.len(), super::static_term(klv.statics(s.bag.len()), other));
        (top.action, top.score)
    }
    /// Static moves to the end: the mover's final spread and the moves made.
    pub fn play_out(&self, klv: &Klv) -> (i32, u32) {
        let mut s = self.0.clone();
        let mut moves = 0;
        while !s.terminal {
            let (action, score) = best(s.kwg, klv, &s);
            s.play(action, score, &mut Rng::new(0));
            moves += 1;
        }
        (s.scores[0] - s.scores[1], moves)
    }
}
