use super::{
    Candidate, FixedObjective, Prepared, Rng, State, View, best, endgame, search_fixed_scored,
    shortlist,
};
use crate::{
    klv::Klv,
    movegen::{Action, Kwg},
};
use std::time::{Duration, Instant};
pub mod refill_search;
mod turn_draws;
pub use turn_draws::TurnDraws;
mod prefix;
pub use prefix::{ReplyTape, SearchedPrefix};

/// All spreads are actual terminal scores in the root mover's perspective.
pub struct Settlement {
    pub spread: i32,
    /// Root-relative spread including pre-refill leave values after four replies.
    /// Earlier game ends use their settled spread and actual number of replies.
    pub reply_four: Horizon,
    pub first_reply: Option<(Action, i32)>,
    pub empty_proved: Option<bool>,
    pub empty_nodes: u64,
    pub reply_changes: usize,
}

#[derive(Clone, Copy)]
pub struct Horizon {
    pub margin: f64,
    pub plies: u8,
    pub terminal: bool,
}

struct Trace {
    leaves: [crate::Rack; 2],
    plies: u64,
    four: Option<Horizon>,
}
impl Trace {
    fn play(&mut self, state: &mut State<'_>, action: (Action, i32), draws: &mut Rng, klv: &Klv) {
        let seat = state.turn;
        self.leaves[seat] = state.play(action.0, action.1, draws);
        self.plies += 1;
        if self.four.is_none() && (state.terminal || self.plies == 4) {
            self.four = Some(Horizon {
                margin: state.value(klv, 0, &self.leaves),
                plies: self.plies as u8,
                terminal: state.terminal,
            });
        }
    }
}

#[derive(Clone, Copy)]
pub enum Policy {
    Greedy,
    Endgame,
    Searched,
    /// Wider, four-ply reply search for independent decision diagnostics.
    SearchedWide,
    /// Force the first static reply, then use the same searched policy and
    /// per-ply inner seeds as the unforced arm. Intervene on one decision.
    StaticFirst,
}

/// A sampled, complete world. Only reply_view exposes a player's information.
pub struct Fork<'a> {
    state: State<'a>,
    draws: u64,
    last_kept: crate::Rack,
}
/// Physical deals for a fixed public position. Every candidate shares the
/// sampled rack, ordered bag and exchange stream.
pub struct Deals<'a> {
    lex: &'a Kwg,
    view: &'a View,
    prepared: Prepared<'a>,
    pool: Vec<u8>,
    fixed_rack: Option<crate::Rack>,
    posterior: Option<Posterior<'a>>,
}
enum Posterior<'a> {
    Kept(Box<crate::belief::kept::LeaveLaw<'a>>),
    /// Shared with the thread that plays a turn's last moves on.
    Root(std::sync::Arc<crate::belief::RootBelief>),
}
pub struct Deal {
    pub responder: crate::Rack,
    bag: Vec<u8>,
    exchanges: u64,
}
impl Deal {
    pub(super) fn rollout(self) -> (crate::Rack, super::DrawBag, u64) {
        (self.responder, super::DrawBag::new(&self.bag), self.exchanges)
    }
    /// Physical racks after applying a legal candidate in this deal. The bag
    /// draws from its end. Exchanges return tiles after taking replacements.
    pub fn refilled_racks(&self, kept: crate::Rack, used: usize) -> [crate::Rack; 2] {
        let mut rack = kept;
        for &tile in self.bag.iter().rev().take(used) {
            rack[usize::from(tile)] += 1;
        }
        [rack, self.responder]
    }

    /// Hold the responder's sampled rack fixed. Give all candidate moves
    /// the same independent pre-action bag permutation and exchange tape.
    pub fn resample_bag(&self, seed: u64) -> Self {
        self.resample_refills(seed, &[])
    }

    /// Retain the unordered rack refill for each nominated draw count. Common
    /// candidates see the same prefix and everything beyond it is resampled.
    pub fn resample_refills(&self, seed: u64, sizes: &[usize]) -> Self {
        let mut rng = Rng::new(seed);
        let mut bag = self.bag.clone();
        let mut end = bag.len();
        for count in sizes.iter().copied().chain(std::iter::once(bag.len())) {
            let start = bag.len() - count.min(bag.len());
            assert!(start <= end, "refill counts must be sorted");
            bag[start..end].sort_unstable();
            rng.shuffle(&mut bag[start..end]);
            end = start;
        }
        Self {
            responder: self.responder,
            bag,
            exchanges: rng.next(),
        }
    }
}
impl<'a> Deals<'a> {
    pub fn new(lex: &'a Kwg, v: &'a View) -> Self {
        let pool = v
            .unseen
            .iter()
            .enumerate()
            .flat_map(|(t, n)| std::iter::repeat_n(t as u8, *n as usize))
            .collect();
        Self {
            lex,
            view: v,
            prepared: Prepared::new(lex, &v.board),
            pool,
            fixed_rack: None,
            posterior: None,
        }
    }
    /// Retrospective value-of-information experiment. Only the ordered bag
    /// and subsequent exchange draws remain random after fixing this rack.
    pub fn conditioned(lex: &'a Kwg, v: &'a View, held: crate::Rack) -> Self {
        assert_eq!(super::count(&held), v.opponent_rack_size);
        assert!(held.iter().zip(v.unseen).all(|(&h, n)| h <= n));
        let mut result = Self::new(lex, v);
        result.fixed_rack = Some(held);
        result
    }
    /// Condition only the tiles retained on the opponent's last placement.
    pub fn after_placement(lex: &'a Kwg, v: &'a View, head: &'a crate::belief::kept::Head) -> Option<Self> {
        let crate::belief::Seen::Place(_, used) = &v.last.as_ref()?.seen else {return None};
        let m = 7usize.checked_sub(super::count(used))?;
        if m == 0 || v.opponent_rack_size != 7 { return None }
        let mut deals = Self::new(lex, v);
        deals.posterior = Some(Posterior::Kept(Box::new(crate::belief::kept::LeaveLaw::new(head,v.unseen,m))));
        Some(deals)
    }
    /// Prepare once before the race. None selects the original uniform
    /// path, preserving its RNG stream even on openings and bingos.
    pub fn with_belief(
        lex: &'a Kwg, klv: &Klv, v: &'a View, mode: crate::belief::RackBelief,
        seed: u64, deadline: Instant,
    ) -> Option<Self> {
        let posterior = Posterior::Root(std::sync::Arc::new(crate::belief::RootBelief::prepare(
            lex, klv, v, mode, seed, deadline,
        )?));
        let mut deals = Self::new(lex, v);
        deals.posterior = Some(posterior);
        Some(deals)
    }
    /// A deal and its traced leave. Unweighted posteriors trace ratio zero
    /// and deal exactly as `sample`.
    pub fn sample_traced(&self, seed: u64) -> (Deal, crate::belief::snis::TracedLeave) {
        if let Some(Posterior::Root(b)) = &self.posterior && b.weighted() {
            let mut rng = Rng::new(seed);
            let t = b.sample_traced(&mut rng);
            return (self.with_responder(t.rack, rng.next()), t);
        }
        let deal = self.sample(seed);
        let t = crate::belief::snis::TracedLeave { rack: deal.responder, leave: [0; 27], log_ratio: 0., scored: false };
        (deal, t)
    }

    /// The read of the opponent's rack these deals come from, if a rack
    /// model made one.
    pub fn belief(&self) -> Option<std::sync::Arc<crate::belief::RootBelief>> {
        match &self.posterior {
            Some(Posterior::Root(b)) => Some(b.clone()),
            _ => None,
        }
    }

    /// The live likelihood scorer when the posterior is weighted.
    pub fn weigher<'b>(&'b self, klv: &'b Klv, threads: usize) -> Option<crate::belief::snis::Weigher<'b>> {
        match &self.posterior {
            Some(Posterior::Root(b)) => b.weigher(self.lex, klv, threads),
            _ => None,
        }
    }

    pub fn sample(&self, seed: u64) -> Deal {
        let mut rng = Rng::new(seed);
        if let Some(rack) = self.fixed_rack {
            return self.with_responder(rack, seed);
        }
        if let Some(posterior) = &self.posterior {
            let rack = match posterior {
                Posterior::Kept(law) => law.sample_rack(self.view.opponent_rack_size, &mut rng),
                Posterior::Root(b) => b.sample(&mut rng),
            };
            return self.with_responder(rack, rng.next());
        }
        let mut pool = self.pool.clone();
        rng.shuffle(&mut pool);
        let bag = pool.split_off(self.view.opponent_rack_size);
        let mut responder = [0; 27];
        for t in pool {
            responder[t as usize] += 1;
        }
        Deal {
            responder,
            bag,
            exchanges: rng.next(),
        }
    }

    /// Price a root under an inferred responder rack. The ordered bag is a
    /// fresh uniform permutation of exactly the other unseen physical tiles.
    pub fn with_responder(&self, responder: crate::Rack, seed: u64) -> Deal {
        assert_eq!(super::count(&responder), self.view.opponent_rack_size);
        let mut rng = Rng::new(seed);
        let bag = super::draw_bag(&self.view.unseen, &responder, &mut rng);
        Deal { responder, bag: bag.to_vec(), exchanges: rng.next() }
    }

    pub fn sample_with_belief(&self, belief: Option<&crate::belief::Belief>, seed: u64) -> Deal {
        if let Some(belief) = belief {
            let mut rng = Rng::new(seed);
            if let Some(rack) = belief.sample(&mut rng) {
                return self.with_responder(rack, rng.next());
            }
        }
        self.sample(seed)
    }
    /// A known final one- or two-tile bag, drawn from the end. No exchanges remain.
    pub fn final_order(&self, bag: &[u8]) -> Option<Deal> {
        if bag.len() > 2 { return None; }
        self.no_exchange_order(bag)
    }

    /// A complete ordered bag small enough that no later exchange is legal.
    pub fn no_exchange_order(&self, bag: &[u8]) -> Option<Deal> {
        if !(1..=6).contains(&bag.len())
            || self.pool.len() != self.view.opponent_rack_size + bag.len()
        {
            return None;
        }
        let mut responder = self.view.unseen;
        for &tile in bag {
            let count = responder.get_mut(usize::from(tile))?;
            *count = count.checked_sub(1)?;
        }
        Some(Deal {
            responder,
            bag: bag.to_vec(),
            exchanges: 0,
        })
    }
    pub fn fork(&self, deal: &Deal) -> Fork<'a> {
        let v = self.view;
        Fork {
            state: State {
                kwg: self.lex,
                board: v.board,
                prepared: self.prepared.clone(),
                racks: [v.rack, deal.responder],
                bag: super::DrawBag::new(&deal.bag),
                scores: v.scores,
                turn: 0,
                scoreless: v.scoreless,
                terminal: false,
            },
            draws: deal.exchanges,
            last_kept: v.rack,
        }
    }
}
impl<'a> Fork<'a> {
    pub fn play(&self, c: &Candidate) -> Self {
        let mut state = self.state.clone();
        let mut draws = Rng::new(self.draws);
        let last_kept = state.play(c.action, c.score, &mut draws);
        Self {
            state,
            draws: draws.0,
            last_kept,
        }
    }
    pub fn reply_view(&self) -> Option<View> {
        (!self.state.terminal).then(|| self.state.reply_view())
    }
    pub fn static_reply(&self, klv: &Klv) -> Option<(Action, i32)> {
        (!self.state.terminal).then(|| best(self.state.kwg, klv, &self.state))
    }
    pub fn terminal_spread(&self) -> Option<i32> {
        self.state
            .terminal
            .then(|| self.state.scores[0] - self.state.scores[1])
    }
    pub(super) fn into_state(self) -> (State<'a>, Rng) {
        (self.state, Rng::new(self.draws))
    }

    /// Native D6 and the actual greedy settlement on the same physical game.
    /// Both observe the same exchanges and keep the acting rack before refill.
    pub(super) fn greedy_pair(self, klv: &Klv, deadline: Instant) -> Option<[f64; 2]> {
        let mut leaves = [self.last_kept, self.state.racks[1]];
        let (mut state, mut draws) = self.into_state();
        let mut replies = 0;
        let mut d6 = None;
        while !state.terminal {
            if Instant::now() >= deadline {
                return None;
            }
            let (action, score) = best(state.kwg, klv, &state);
            let seat = state.turn;
            leaves[seat] = state.play(action, score, &mut draws);
            replies += 1;
            if replies == 5 {
                d6 = Some(super::match_expectation::value(
                    state.value(klv, 0, &leaves),
                    state.bag.len(),
                    state.turn,
                    state.terminal,
                ));
            }
        }
        let settled = 0.5 * f64::from(1 + (state.scores[0] - state.scores[1]).signum());
        Some([d6.unwrap_or(settled), settled])
    }

    /// Native match expectation after the forced root and the specified number of static replies.
    pub fn cutoff(&self, klv: &Klv, plies: usize) -> f64 {
        self.cutoff_with_reply(klv, plies, None)
    }
    /// Evaluate a reply chosen from the responding player's information on the
    /// original physical deal. Later replies use the ordinary cutoff policy.
    pub fn cutoff_with_reply(&self, klv: &Klv, plies: usize, reply: Option<(Action, i32)>) -> f64 {
        self.cutoff_objective(klv, plies, reply, FixedObjective::MatchExpectation)
    }
    pub(super) fn cutoff_objective(&self, klv: &Klv, plies: usize, reply: Option<(Action, i32)>,
                                   objective: FixedObjective) -> f64 {
        assert_eq!(self.state.turn, 1);
        let mut rng = Rng::new(self.draws);
        self.state
            .clone()
            .finish_rollout(
                klv,
                [self.last_kept, self.state.racks[1]],
                &mut rng,
                plies,
                None,
                reply,
                objective,
            )
            .unwrap()
    }
    /// Offline diagnostic on a single greedy trajectory: native D2/D6/D8 and
    /// D6 with the native logit coefficients interpolated between bag bands.
    /// Depth includes the forced root. Earlier terminal positions carry forward.
    pub fn cutoff_panel(&self, klv: &Klv) -> [f64; 4] {
        assert_eq!(self.state.turn, 1);
        let mut state = self.state.clone();
        let mut rng = Rng::new(self.draws);
        let mut leaves = [self.last_kept, state.racks[1]];
        let mut values = [0.; 4];
        for depth in 2..=8 {
            if !state.terminal {
                let seat = state.turn;
                let (action, score) = best(state.kwg, klv, &state);
                leaves[seat] = state.play(action, score, &mut rng);
            }
            let index = match depth {
                2 => 0,
                6 => 1,
                8 => 2,
                _ => continue,
            };
            let margin = state.value(klv, 0, &leaves);
            let bag = state.bag.len();
            values[index] =
                super::match_expectation::value(margin, bag, state.turn, state.terminal);
            if depth == 6 {
                values[3] = values[1];
                if !state.terminal && bag > 0 {
                    // Centers of the native 0, 1..7, 8..30 and 31..86 bag bands.
                    let knots = [0., 4., 19., 58.5];
                    let x = (bag as f64).min(knots[3]);
                    let hi = knots.partition_point(|k| *k < x);
                    let lo = hi - 1;
                    let mix = (x - knots[lo]) / (knots[hi] - knots[lo]);
                    let odds = |k: usize| {
                        let [bias, slope] =
                            super::match_expectation::coefficients(knots[k] as usize, state.turn);
                        bias + slope * margin / 50.
                    };
                    values[3] = 1. / (1. + (-((1. - mix) * odds(lo) + mix * odds(hi))).exp());
                }
            }
        }
        values
    }
    /// Native logistic location, scale and raw cutoff margin on this deal.
    /// A completed game is a point mass (zero scale).
    pub fn cutoff_logistic(&self, klv: &Klv, replies: usize) -> (f64, f64, f64) {
        let (margin, bag, turn, terminal) = self.cutoff_margin(klv, replies);
        if terminal {
            return (margin, 0., margin);
        }
        let [bias, slope] = super::match_expectation::coefficients(bag, turn);
        let scale = 50. / slope;
        (margin + bias * scale, scale, margin)
    }

    /// Greedy cutoff spread with the pre-refill leaves, bag size, mover and settlement flag.
    pub fn cutoff_margin(&self, klv: &Klv, replies: usize) -> (f64, usize, usize, bool) {
        assert_eq!(self.state.turn, 1);
        let mut draws = Rng::new(self.draws);
        let mut state = self.state.clone();
        let mut keeps = [self.last_kept, state.racks[1]];
        for _ in 0..replies {
            if state.terminal {
                break;
            }
            let seat = state.turn;
            let (a, score) = best(state.kwg, klv, &state);
            keeps[seat] = state.play(a, score, &mut draws);
        }
        let margin = state.value(klv, 0, &keeps);
        (margin, state.bag.len(), state.turn, state.terminal)
    }
    /// Compare successive horizons on one physical deal. Each simulated player
    /// prices its replies on independent samples of its own public view.
    pub fn response_horizons(&self, klv: &Klv, searched: bool) -> [f64; 6] {
        let mut state = self.state.clone();
        let mut leaves = [self.last_kept, state.racks[1]];
        let mut draws = Rng::new(self.draws);
        std::array::from_fn(|ply| {
            if !state.terminal {
                let seat = state.turn;
                let (a, s) = if searched && !state.bag.is_empty() {
                    searched_reply(&state, klv, 8, ply as u64, Policy::Searched)
                } else {
                    best(state.kwg, klv, &state)
                };
                leaves[seat] = state.play(a, s, &mut draws);
            }
            super::match_expectation::value(
                state.value(klv, 0, &leaves),
                state.bag.len(),
                state.turn,
                state.terminal,
            )
        })
    }
    pub fn settle(
        &self,
        klv: &Klv,
        arm: Policy,
        inner: u64,
        nodes: u64,
    ) -> Result<Settlement, &'static str> {
        self.settle_with_draws(klv, arm, inner, nodes, None)
    }

    /// Optional chance coupling changes how the physical refills of sibling
    /// continuations are paired. Each actor still searches its own public view.
    pub fn settle_with_draws(
        &self, klv: &Klv, arm: Policy, inner: u64, nodes: u64,
        tape: Option<&mut TurnDraws>,
    ) -> Result<Settlement, &'static str> {
        let trace = Trace {
            leaves: [self.last_kept, self.state.racks[1]],
            plies: 0,
            four: None,
        };
        Self::finish_trace(self.state.clone(), Rng::new(self.draws), trace, klv, arm, inner, nodes, tape, None)
    }

    /// Observe the same searched settlement, before empty-bag solver actions.
    pub fn settle_recorded(
        &self, klv: &Klv, inner: u64, nodes: u64, fingerprints: bool,
    ) -> Result<(Settlement, ReplyTape), &'static str> {
        let mut record = ReplyTape::new(fingerprints);
        let trace = Trace { leaves: [self.last_kept, self.state.racks[1]], plies: 0, four: None };
        let settled = Self::finish_trace(self.state.clone(), Rng::new(self.draws), trace,
            klv, Policy::Searched, inner, nodes, None, Some(&mut record))?;
        Ok((settled, record))
    }

    fn finish_trace(
        mut state: State<'a>, mut draws: Rng, mut trace: Trace, klv: &Klv, arm: Policy,
        inner: u64, nodes: u64, mut tape: Option<&mut TurnDraws>, mut record: Option<&mut ReplyTape>,
    ) -> Result<Settlement, &'static str> {
        assert!(inner > 0 && nodes > 0);
        let lex = state.kwg;
        let mut result = Settlement {
            spread: 0,
            reply_four: Horizon {
                margin: f64::from(state.scores[0] - state.scores[1]),
                plies: 0,
                terminal: state.terminal,
            },
            empty_proved: None,
            first_reply: None,
            empty_nodes: 0,
            reply_changes: 0,
        };
        if let Some(r) = record.as_deref_mut() {
            r.observe(&state, &trace, &draws, None);
        }
        while !state.terminal {
            let ply = trace.plies;
            let greedy = best(lex, klv, &state);
            let action = if matches!(arm, Policy::StaticFirst) && ply == 0 {
                greedy
            } else if !matches!(arm, Policy::Greedy) && state.bag.is_empty() {
                let until = Instant::now() + Duration::from_secs(30);
                let proof = endgame::run::<true>(lex, &state.reply_view(), until, nodes);
                if Instant::now() >= until {
                    return Err("endgame wall guard invalidated sample");
                }
                result.empty_proved.get_or_insert(proof.solved);
                result.empty_nodes += proof.nodes;
                if proof.solved {
                    if ply == 0 {
                        result.first_reply = Some(proof.pv[0]);
                    }
                    let sign = if state.turn == 0 { 1 } else { -1 };
                    for &action in &proof.pv {
                        trace.play(&mut state, action, &mut draws, klv);
                    }
                    assert!(
                        state.terminal && state.scores[0] - state.scores[1] == sign * proof.spread
                    );
                    break;
                }
                if proof.depth > 0 { proof.pv[0] } else { greedy }
            } else if matches!(arm, Policy::Searched | Policy::StaticFirst | Policy::SearchedWide) {
                let chosen = searched_reply(&state, klv, inner, ply, arm);
                result.reply_changes += usize::from(chosen.0 != greedy.0);
                chosen
            } else {
                greedy
            };
            if ply == 0 {
                result.first_reply = Some(action);
            }
            if let Some(tape) = tape.as_deref_mut() {
                tape.arrange(ply as usize, &mut state.bag);
            }
            trace.play(&mut state, action, &mut draws, klv);
            if let Some(r) = record.as_deref_mut() {
                r.observe(&state, &trace, &draws, Some(action));
            }
        }
        if let Some(h) = trace.four {
            result.reply_four = h;
        }
        result.spread = state.scores[0] - state.scores[1];
        Ok(result)
    }
}

fn searched_reply(
    state: &State<'_>,
    klv: &Klv,
    inner: u64,
    ply: u64,
    arm: Policy,
) -> (Action, i32) {
    let (width, depth) = if matches!(arm, Policy::SearchedWide) {
        (12, 4)
    } else {
        (4, 2)
    };
    let view = state.reply_view();
    let field = shortlist(state.kwg, klv, &view, width);
    // Neither hidden rack nor ordered bag seeds the acting player's search.
    let choice = search_fixed_scored(
        state.kwg,
        klv,
        &view,
        inner,
        depth,
        0x657870657274u64.wrapping_add(ply),
        field,
        FixedObjective::MatchExpectation,
    );
    (choice.action, choice.score)
}
