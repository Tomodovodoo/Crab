//! A zero-mean control at each physical refill. Once the policy commits to
//! the action, compare the replenished rack's best equity on its new board
//! with an equally large refill taken from another part of the ordered bag.
//! Conditional on the playing history, remaining multiset, action and offset, the two
//! rack distributions are exchangeable. Their antisymmetric difference has
//! zero expectation even when the two groups of tiles overlap.
use super::super::{DrawBag, Rng, State, count, match_expectation};
use crate::{
    Rack,
    klv::Klv,
    movegen::{Action, words},
};

pub(super) struct Credit {
    rng: Rng,
    pub delta: f64,
}

impl Credit {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: Rng::new(seed),
            delta: 0.,
        }
    }

    pub fn observe(&mut self, before: DrawBag, kept: Rack, state: &State<'_>, klv: &Klv) {
        let actor = 1 - state.turn;
        let actual = state.racks[actor];
        let drawn = count(&actual) - count(&kept);
        if drawn == 0 || drawn == before.len() || state.terminal {
            return;
        }
        // The actual refill takes the last 'drawn' tiles. Sample a disjoint
        // block where possible. Otherwise the first block minimizes overlap.
        let offset = self.rng.below(before.len().saturating_sub(2 * drawn) + 1);
        let mut alternate = kept;
        for &tile in &before[offset..offset + drawn] {
            alternate[tile as usize] += 1;
        }
        if alternate == actual {
            return;
        }
        let equity =
            |r: &Rack| f64::from(words::best_klv(&state.prepared, r, state.bag.len(), klv).equity);
        let diff = (equity(&actual) - equity(&alternate)) * if actor == 0 { 0.5 } else { -0.5 };
        let margin = f64::from(state.scores[0] - state.scores[1]);
        let mp = |m| match_expectation::value(m, state.bag.len(), state.turn, false);
        self.delta += 0.5 * (mp(margin + diff) - mp(margin - diff));
    }
}

/// Reading a counterfactual bag block never alters the selectors or draw stream.
pub(super) fn play(
    state: &mut State<'_>,
    action: (Action, i32),
    draws: &mut Rng,
    klv: &Klv,
    credit: &mut Option<Credit>,
) -> Rack {
    if let Some(c) = credit {
        let before = state.bag;
        let kept = state.play(action.0, action.1, draws);
        c.observe(before, kept, state, klv);
        kept
    } else {
        state.play(action.0, action.1, draws)
    }
}
