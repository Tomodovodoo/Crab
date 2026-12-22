//! Advance physical games to their next public decision. A batch evaluator
//! receives only the acting seats' information and independent policy seeds.
use super::{
    super::{State, best, endgame, searched_settlement::Fork},
    Candidate, Klv, PublicDecision, ReplySearch, Rng, decision, refill,
};
use crate::{
    belief::{LastMove, Seen},
    movegen::Action,
};
use std::time::Instant;

#[derive(Clone, Copy)]
pub(super) struct Outcome {
    pub mp: f64,
    pub empty: Option<bool>,
}

pub(super) enum Step {
    Query(PublicDecision),
    Complete,
    Interrupted,
}

pub(super) struct Trajectory<'k> {
    state: State<'k>,
    draws: Rng,
    policy: Rng,
    last: Action,
    credit: Option<refill::Credit>,
    pub outcome: Option<Outcome>,
}

impl<'k> Trajectory<'k> {
    pub fn new(
        fork: Fork<'k>,
        c: &Candidate,
        klv: &Klv,
        policy_seed: u64,
        auxiliary: Option<u64>,
    ) -> Self {
        Self::with_keeps(fork, c, klv, policy_seed, auxiliary).0
    }

    pub fn with_keeps(
        fork: Fork<'k>,
        c: &Candidate,
        klv: &Klv,
        policy_seed: u64,
        auxiliary: Option<u64>,
    ) -> (Self, [crate::Rack; 2]) {
        let (state, draws) = fork.into_state();
        let mut kept = state.racks;
        let mut path = Self {
            state,
            draws,
            policy: Rng::new(policy_seed),
            last: c.action,
            credit: auxiliary.map(refill::Credit::new),
            outcome: None,
        };
        kept[0] = path.play((c.action, c.score), klv);
        (path, kept)
    }

    pub fn play(&mut self, reply: (Action, i32), klv: &Klv) -> crate::Rack {
        self.last = reply.0;
        refill::play(
            &mut self.state,
            reply,
            &mut self.draws,
            klv,
            &mut self.credit,
        )
    }

    /// Add a common static ply after four public replies so the physical
    /// cutoff is at the same depth and to-move parity as native D6. Its refill
    /// is private to the valuation and never changes the playing trajectory.
    pub fn cutoff_after_one(&self, klv: &Klv, mut kept: [crate::Rack; 2]) -> [f64; 2] {
        use super::super::match_expectation;
        let mut s = self.state.clone();
        if !s.terminal {
            let seat = s.turn;
            let (a, score) = best(s.kwg, klv, &s);
            kept[seat] = s.play(a, score, &mut Rng::new(self.draws.0));
        }
        let margin = s.value(klv, 0, &kept);
        let native = match_expectation::value(margin, s.bag.len(), s.turn, s.terminal);
        let state = if s.terminal {
            native
        } else {
            match_expectation::state_value(margin, s.bag.len(), s.turn, &s.racks, &s.board)
        };
        [native, state]
    }

    pub fn static_action(&self, klv: &Klv) -> (Action, i32) {
        best(self.state.kwg, klv, &self.state)
    }

    pub fn next(&mut self, klv: &Klv, deadline: Instant, include_last: bool) -> Step {
        if self.outcome.is_some() {
            return Step::Complete;
        }
        if Instant::now() >= deadline {
            return Step::Interrupted;
        }
        let mut first_empty = None;
        if !self.state.terminal {
            if !self.state.bag.is_empty() {
                let mut view = self.state.reply_view();
                if include_last {
                    let seen = match self.last {
                        Action::Place(_) => Seen::Place(self.last, self.last.consumed()),
                        Action::Exchange(tiles) => Seen::Exchange(tiles.iter().sum()),
                        Action::Pass => Seen::Pass,
                    };
                    view.last = Some(
                        LastMove::rewind(view.board, view.unseen, self.state.bag.len(), seen, 0)
                            .expect("physical trajectory conserves tiles"),
                    );
                }
                return Step::Query(PublicDecision {
                    view,
                    seed: self.policy.next(),
                });
            }
            let mut solver = endgame::Search::new(self.state.kwg, deadline);
            while !self.state.terminal {
                if Instant::now() >= deadline {
                    return Step::Interrupted;
                }
                let proof = solver.match_run::<true>(&self.state.reply_view(), 256);
                // A wall-truncated empty search can return a different fallback
                // move from the fixed 256-node policy, even if that move goes out.
                if Instant::now() >= deadline {
                    return Step::Interrupted;
                }
                first_empty.get_or_insert(proof.outcome.is_some());
                if let Some(wdl) = proof.outcome {
                    let root = if self.state.turn == 0 {
                        wdl
                    } else {
                        wdl.reverse()
                    };
                    self.outcome = Some(Outcome {
                        mp: 0.5 * f64::from(1 + root as i32),
                        empty: first_empty,
                    });
                    return Step::Complete;
                }
                let action = if proof.depth > 0 {
                    proof.best
                } else {
                    best(self.state.kwg, klv, &self.state)
                };
                self.play(action, klv);
            }
        }
        let spread = self.state.scores[0] - self.state.scores[1];
        self.outcome = Some(Outcome {
            mp: 0.5 * f64::from(1 + spread.signum()),
            empty: first_empty,
        });
        Step::Complete
    }

    /// Terminal MP for a public verification deal. Empty-bag play uses the
    /// same bounded WDL procedure as the outer forecast.
    pub fn greedy_return(mut self, klv: &Klv, deadline: Instant) -> Option<f64> {
        while !self.state.terminal && !self.state.bag.is_empty() {
            if Instant::now() >= deadline {
                return None;
            }
            let action = best(self.state.kwg, klv, &self.state);
            self.play(action, klv);
        }
        match self.next(klv, deadline, false) {
            Step::Complete => Some(self.outcome?.mp),
            Step::Interrupted => None,
            Step::Query(_) => unreachable!("depleted or terminal position"),
        }
    }

    pub fn controlled_return(mut self, klv: &Klv, deadline: Instant) -> Option<[f64; 2]> {
        loop {
            match self.next(klv, deadline, false) {
                Step::Complete => {
                    let mp = self.outcome?.mp;
                    return Some([mp, mp - self.credit?.delta]);
                }
                Step::Interrupted => return None,
                Step::Query(q) => {
                    let a = decision(
                        self.state.kwg,
                        klv,
                        &q.view,
                        q.seed,
                        deadline,
                        ReplySearch::Narrow,
                    )?;
                    self.play(a, klv);
                }
            }
        }
    }
}
