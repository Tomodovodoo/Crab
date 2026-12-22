//! Nested terminal settlements conditional on an actual searched prefix.
use super::{Fork, Klv, Policy, Prepared, Rng, State, Trace, TurnDraws, View, searched_reply};
use crate::{Rack, movegen::Action};

pub struct SearchedPrefix<'a> {
    state: State<'a>,
    draws: Rng,
    trace: Trace,
    inner: u64,
}

impl<'a> Fork<'a> {
    /// Begin after the forced candidate. Both seats use their own public view on later turns.
    pub fn searched_prefix(&self, inner: u64) -> SearchedPrefix<'a> {
        assert!(inner > 0 && self.state.turn == 1);
        SearchedPrefix {
            state: self.state.clone(),
            draws: Rng::new(self.draws),
            trace: Trace {
                leaves: [self.last_kept, self.state.racks[1]],
                plies: 0,
                four: None,
            },
            inner,
        }
    }
}

impl SearchedPrefix<'_> {
    /// Freeze a sampled nonterminal D4/D6 cutoff before a factual
    /// continuation. Seat zero is the root player in this sampled world.
    pub fn cutoff_referee(
        &self,
        history: Vec<(crate::referee::PublicMove, i32)>,
    ) -> (crate::referee::Referee, [Rack; 2]) {
        use crate::referee::{Public, Referee, Tile};
        assert!(!self.state.terminal);
        let public = Public {
            board: self.state.board.map(|c| {
                (c != 0).then(|| Tile { letter: (c & 127) - 1, blank: c & 128 != 0 })
            }),
            scores: self.state.scores,
            turn: self.state.turn,
            scoreless: self.state.scoreless,
            terminal: false,
            history,
        };
        let game = Referee::from_rollout(public, self.state.racks, self.state.bag.to_vec(), self.draws.0);
        (game, self.trace.leaves)
    }

    /// Follow the same score-plus-KLV policy as the native physical rollout.
    pub fn advance_greedy(&mut self, klv: &Klv) -> Option<(Action, i32)> {
        if self.state.bag.is_empty() {
            return None;
        }
        self.advance_greedy_through_empty(klv)
    }

    /// Follow the fixed-depth native rollout, including its empty-bag static policy.
    pub fn advance_greedy_through_empty(&mut self, klv: &Klv) -> Option<(Action, i32)> {
        if self.state.terminal {
            return None;
        }
        let action = super::best(self.state.kwg, klv, &self.state);
        self.trace.play(&mut self.state, action, &mut self.draws, klv);
        Some(action)
    }

    /// Preserve physical racks and bag order, coupling future exchange draws
    /// across the siblings independently of the prefix exchange stream.
    pub fn searched_tail(&self, klv: &Klv, nodes: u64, exchanges: u64) -> Result<super::Settlement, &'static str> {
        let trace = Trace { leaves: self.trace.leaves, plies: self.trace.plies, four: self.trace.four };
        Fork::finish_trace(self.state.clone(), Rng::new(exchanges), trace, klv, Policy::Searched,
            self.inner, nodes, None, None)
    }

    /// Delegate the empty-bag finish to the same solver as an uninterrupted settlement.
    pub fn advance(&mut self, klv: &Klv) -> Option<(Action, i32)> {
        self.advance_policy(klv, Policy::Searched)
    }

    fn advance_policy(&mut self, klv: &Klv, policy: Policy) -> Option<(Action, i32)> {
        if self.state.terminal || self.state.bag.is_empty() {
            return None;
        }
        let action = searched_reply(&self.state, klv, self.inner, self.trace.plies, policy);
        self.trace
            .play(&mut self.state, action, &mut self.draws, klv);
        Some(action)
    }

    /// Grade exactly the same pre-depletion replies as SearchedWide. At
    /// the first empty position, prove W/D/L directly. If the cap runs out,
    /// settle that position with the original 32,768-node spread policy.
    pub fn wide_match_grade(
        mut self,
        klv: &Klv,
        nodes: u64,
    ) -> Result<(f64, Option<bool>), &'static str> {
        while self.advance_policy(klv, Policy::SearchedWide).is_some() {}
        if self.is_terminal() {
            return Ok((self.native_mp(klv), None));
        }
        let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let proof =
            super::endgame::solve_match_capped(self.state.kwg, &self.next_view(), until, nodes);
        if std::time::Instant::now() >= until {
            return Err("WDL wall guard invalidated sample");
        }
        if let Some(outcome) = proof.outcome {
            let root = if self.next_seat() == 0 {
                outcome
            } else {
                outcome.reverse()
            };
            return Ok((0.5 * f64::from(root as i32 + 1), Some(true)));
        }
        let spread = self.terminal_spread(klv, 32_768, None)?;
        Ok((0.5 * f64::from(spread.signum() + 1), Some(false)))
    }

    /// Apply an authenticated searched reply from the original settlement tape.
    /// The caller verifies membership in the generated menu or the source receipt.
    pub fn play_recorded(&mut self, action: (Action, i32), klv: &Klv) {
        assert!(!self.state.terminal);
        self.trace
            .play(&mut self.state, action, &mut self.draws, klv);
    }

    /// Privileged cutoff information, never passed to a simulated decision maker.
    pub fn racks(&self) -> &[Rack; 2] {
        &self.state.racks
    }

    pub fn next_seat(&self) -> usize {
        self.state.turn
    }

    pub fn baseline_spread(&self, klv: &Klv) -> f64 {
        self.state.value(klv, 0, &self.trace.leaves)
    }

    /// Root match points for a physical branch that ended or emptied the bag.
    /// The bool records whether an actual finish or bounded WDL proof supplied the value.
    pub fn boundary_value(
        &self,
        lex: &crate::movegen::Kwg,
        klv: &Klv,
        until: std::time::Instant,
    ) -> (f64, bool) {
        if self.is_terminal() {
            return (self.native_mp(klv), true);
        }
        assert_eq!(self.bag_tiles(), 0);
        let proof = super::endgame::solve_match_capped(lex, &self.next_view(), until, 256);
        if let Some(wdl) = proof.outcome {
            let next = match wdl {
                std::cmp::Ordering::Greater => 1.,
                std::cmp::Ordering::Equal => 0.5,
                std::cmp::Ordering::Less => 0.,
            };
            return (
                if self.next_seat() == 0 {
                    next
                } else {
                    1. - next
                },
                true,
            );
        }
        (self.native_mp(klv), false)
    }

    pub fn next_view(&self) -> View {
        self.state.reply_view()
    }

    pub fn board(&self) -> &Prepared<'_> {
        &self.state.prepared
    }

    pub fn is_terminal(&self) -> bool {
        self.state.terminal
    }

    pub fn bag_tiles(&self) -> usize {
        self.state.bag.len()
    }

    pub fn replies(&self) -> u64 {
        self.trace.plies
    }

    /// Score from the forced root mover's perspective, using both actual pre-refill leaves.
    pub fn native_mp(&self, klv: &Klv) -> f64 {
        super::super::match_expectation::value(
            self.state.value(klv, 0, &self.trace.leaves),
            self.state.bag.len(),
            self.state.turn,
            self.state.terminal,
        )
    }

    /// Preserve both physical racks, the board, turn, scores, leaves and search-ply index.
    /// With new seeds the remaining bag is a uniform order of the same physical multiset
    /// and later exchanges have a fresh stream. Siblings use common seeds.
    pub fn terminal_spread(
        &self,
        klv: &Klv,
        nodes: u64,
        seeds: Option<[u64; 2]>,
    ) -> Result<i32, &'static str> {
        let mut state = self.state.clone();
        let mut draws = Rng::new(self.draws.0);
        if let Some([bag, exchanges]) = seeds {
            TurnDraws::new(bag).arrange(0, &mut state.bag);
            draws = Rng::new(exchanges);
        }
        let trace = Trace {
            leaves: self.trace.leaves,
            plies: self.trace.plies,
            four: self.trace.four,
        };
        Ok(Fork::finish_trace(
            state,
            draws,
            trace,
            klv,
            Policy::Searched,
            self.inner,
            nodes,
            None,
            None,
        )?
        .spread)
    }

    pub fn kept(&self) -> &[Rack; 2] {
        &self.trace.leaves
    }
}

/// Stop ply is the number of replies after the forced move at the first terminal
/// or empty-bag state. Terminal takes precedence when both occur together.
pub struct ReplyTape {
    pub replies: Vec<(Action, i32)>,
    pub stop: Option<(u64, bool)>,
    pub fingerprints: Option<Vec<[u8; 32]>>,
}

impl ReplyTape {
    pub(super) fn new(sample: bool) -> Self {
        Self {
            replies: Vec::with_capacity(3),
            stop: None,
            fingerprints: sample.then(|| Vec::with_capacity(4)),
        }
    }

    pub(super) fn observe(
        &mut self,
        state: &State<'_>,
        trace: &Trace,
        draws: &Rng,
        action: Option<(Action, i32)>,
    ) {
        if self.stop.is_some() {
            return;
        }
        if trace.plies <= 3 {
            if let Some(a) = action {
                self.replies.push(a);
            }
            if let Some(hashes) = &mut self.fingerprints {
                hashes.push(fingerprint(state, trace, draws));
            }
        }
        if state.terminal || state.bag.is_empty() {
            self.stop = Some((trace.plies, state.terminal));
        }
    }
}

fn fingerprint(state: &State<'_>, trace: &Trace, draws: &Rng) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(b"crab-searched-prefix-state-v1");
    hash.update(state.board);
    for seat in 0..2 {
        hash.update(state.racks[seat]);
        hash.update(trace.leaves[seat]);
        hash.update(state.scores[seat].to_le_bytes());
    }
    hash.update([
        state.turn as u8,
        state.scoreless,
        state.terminal as u8,
        state.bag.len() as u8,
    ]);
    hash.update(&state.bag[..]);
    hash.update(draws.0.to_le_bytes());
    hash.update(trace.plies.to_le_bytes());
    hash.finalize().into()
}

impl SearchedPrefix<'_> {
    pub fn physical_digest(&self) -> [u8; 32] {
        fingerprint(&self.state, &self.trace, &self.draws)
    }
}
