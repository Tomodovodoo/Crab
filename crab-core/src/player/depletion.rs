//! Physical-prior comparison of native finalists. Finite-deal bounds are
//! for their match-point difference with optimal subsequent play. A branch
//! with a fixed pre-depletion policy retains the bound against the player who used it.
mod parallel;
// It prices through `cutoff`, which is gated the same way.
#[cfg(feature = "joint-leaf")]
pub mod first_empty;
mod reply_menu;
pub use reply_menu::{ReplyMenuEstimate, compare_reply_menus};
mod drains;
pub(super) mod last_refill;
pub use drains::{DrainComparison, compare_draining_finalists, compare_peg_nominee};

use super::{
    Candidate, Choice, Config, Rng, State, View, best, count, endgame, search_expected_match,
    shortlist,
};
use crate::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg, Prepared},
};
use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, Ordering as AtomicOrdering},
    time::{Duration, Instant},
};

pub struct Decision {
    pub action: Action,
    pub score: i32,
    pub screened: u64,
    pub worlds: usize,
    /// Completed incumbent/challenger pairs across all challengers.
    pub total_pairs: usize,
    pub reply_solves: u64,
    pub reply_proofs: u64,
    pub pruned: usize,
    pub deepened: usize,
    pub population: Option<usize>,
    pub bounds: [f64; 2],
    pub estimated_delta: f64,
    pub switched: bool,
    pub nodes: u64,
    pub solves: usize,
    pub proofs: usize,
    pub witnesses: usize,
    pub cache_hits: usize,
    pub exact_branches: usize,
    pub finalists: usize,
    pub selected_rank: usize,
    pub completed: bool,
}

/// One valued deal of a reported PEG: the drawn tiles as `DrawBag` holds
/// them (the last is drawn first), how many physical orderings it stands
/// for, and each finalist's settled value on it: the root mover's match
/// points (0, 0.5 or 1) and whether that value is proved, by finalist rank.
#[derive(Clone, Debug)]
pub struct Valued {
    pub draw: Vec<u8>,
    pub weight: usize,
    pub rows: Vec<Option<(f64, bool)>>,
}

/// A PEG run for `go peg` (crab's SIU): the same comparison as live play,
/// which also gives back every finalist's value on every deal it priced.
/// Nothing here changes a decision. In play no report is passed.
pub struct Report<'c> {
    /// Ends the search as its deadline does.
    pub cancel: Option<&'c AtomicBool>,
    /// The most passes to run: the first valuation, then each deeper solve
    /// of the deals' empty-bag positions. None: until done or the deadline.
    pub passes: Option<usize>,
    /// Called as each pass but the last ends, with the passes finished and
    /// the deals so far.
    pub on_pass: Option<&'c mut dyn FnMut(usize, &[Valued])>,
    /// Filled: the deals priced, each credited once. A sampled deal drawn
    /// again with the same values adds to its weight; at most
    /// [`Report::KEPT`] are kept.
    pub deals: Vec<Valued>,
    /// Sampled deals valued past the most kept: they inform the comparison,
    /// but are in no `deals` entry.
    pub uncounted: u64,
    /// Those deals' weight by finalist, result (0 loss, 1 draw, 2 win) and
    /// whether it was proved, so every valued deal counts in the totals.
    pub unkept: Vec<[[u64; 2]; 3]>,
    sampled: HashMap<(Vec<u8>, Vec<u8>), usize>,
    kept: usize,
    /// Every move drains the bag, so a deal is an unordered set of tiles
    /// and stands for `weight` times `bag!` orderings.
    pub unordered: bool,
    /// All deals were enumerated (bags up to 4, or every move draining).
    pub exhaustive: bool,
    pub passes_done: usize,
    /// The search finished on its own, not on its deadline or `cancel`.
    pub finished: bool,
}

impl<'c> Report<'c> {
    pub fn new(cancel: Option<&'c AtomicBool>, passes: Option<usize>, on_pass: Option<&'c mut dyn FnMut(usize, &[Valued])>) -> Self {
        Self { cancel, passes, on_pass, deals: Vec::new(), uncounted: 0, unkept: Vec::new(), sampled: HashMap::new(), kept: Self::KEPT, unordered: false, exhaustive: false, passes_done: 0, finished: false }
    }

    /// The most distinct sampled deals kept.
    pub const KEPT: usize = 1 << 16;

    /// A sampled deal, merged with an earlier one of the same draw and values.
    fn sample(&mut self, v: Valued) {
        let code = v.rows.iter().map(|r| r.map_or(255, |(x, p)| (x * 4.).round() as u8 + u8::from(p))).collect();
        let key = (v.draw.clone(), code);
        if let Some(&i) = self.sampled.get(&key) {
            self.deals[i].weight += v.weight;
        } else if self.deals.len() < self.kept {
            self.sampled.insert(key, self.deals.len());
            self.deals.push(v);
        } else {
            self.uncounted += v.weight as u64;
            self.unkept.resize(self.unkept.len().max(v.rows.len()), [[0; 2]; 3]);
            for (t, row) in self.unkept.iter_mut().zip(&v.rows) {
                if let &Some((x, proved)) = row {
                    t[((x * 2.).round() as usize).min(2)][usize::from(proved)] += v.weight as u64;
                }
            }
        }
    }
}

/// `refine_replies` for `go peg`, always on the parallel comparison live play
/// uses with more than one thread, filling `report`.
#[allow(clippy::too_many_arguments)]
pub fn refine_reported(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    baseline: Choice,
    seed: u64,
    deadline: Instant,
    threads: usize,
    max_finalists: usize,
    report: &mut Report<'_>,
) -> Decision {
    refine_inner(kwg, klv, v, baseline, seed, deadline, threads, max_finalists, false, None, false, None, Some(report))
}

// All physical ordered prefixes are equiprobable. Different serial numbers
// of the same letter map to the same tile type in the resulting world.
pub(super) fn decode(mut id: usize, pool: &[u8], bag: usize) -> (Rack, Vec<u8>) {
    let mut pool = pool.to_vec();
    let mut draws = Vec::with_capacity(bag);
    for _ in 0..bag {
        let at = id % pool.len();
        id /= pool.len();
        draws.push(pool.swap_remove(at));
    }
    let mut held = [0; 27];
    for tile in pool {
        held[tile as usize] += 1;
    }
    (held, draws)
}

#[derive(Hash, PartialEq, Eq)]
struct Position {
    board: [u8; 225],
    own: Rack,
    unseen: Rack,
    scores: [i32; 2],
    scoreless: u8,
    turn: usize,
    bag: usize,
}

impl Position {
    fn of(state: &State<'_>) -> Self {
        let me = state.turn;
        let mut unseen = state.racks[1 - me];
        for &tile in state.bag.iter() {
            unseen[tile as usize] += 1;
        }
        Self {
            board: state.board,
            own: state.racks[me],
            unseen,
            scores: state.scores,
            scoreless: state.scoreless,
            turn: me,
            bag: state.bag.len(),
        }
    }

    fn view(&self) -> View {
        View {
            board: self.board,
            rack: self.own,
            unseen: self.unseen,
            opponent_rack_size: count(&self.unseen) - self.bag,
            scores: [self.scores[self.turn], self.scores[1 - self.turn]],
            scoreless: self.scoreless,
            last: None,
        }
    }
}

#[derive(Clone, Copy)]
struct Outcome {
    estimate: f64,
    bounds: [f64; 2],
}

fn utility(spread: i32) -> f64 {
    f64::from(spread.signum() + 1) * 0.5
}

impl Outcome {
    fn terminal(state: &State<'_>) -> Self {
        let value = utility(state.scores[0] - state.scores[1]);
        Self {
            estimate: value,
            bounds: [value; 2],
        }
    }
}

struct Search<'a> {
    solver: endgame::Search<'a>,
    // Empty-bag leaves solved by endgame::v2 on this table instead of v1.
    v2: Option<endgame::v2::Table>,
    klv: &'a Klv,
    deadline: Instant,
    node_cap: u64,
    search_replies: bool,
    reply_solves: u64,
    reply_proofs: u64,
    // These caches are local to one search and its fixed private policy.
    replies: HashMap<Position, (Action, i32)>,
    empty: HashMap<Position, Outcome>,
    // `go peg`'s stop: ends the search as its deadline does. None in play.
    cancel: Option<&'a AtomicBool>,
}

// The responder sees its own rack, the public board and the unseen pool.
// All candidates share the same inner deals. A fresh solver per information
// set makes the fixed-work policy independent of the calling outer world.
fn continuation_reply(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    deadline: Instant,
) -> Option<((Action, i32), u64, u64)> {
    let bag = count(&v.unseen) - v.opponent_rack_size;
    debug_assert!((1..=4).contains(&bag));
    let candidates = shortlist(kwg, klv, v, 4);
    let first = (candidates[0].action, candidates[0].score);
    if candidates.len() == 1 {
        return Some((first, 0, 0));
    }
    let mut rng = Rng::new(0x9e1b4a653ab);
    let mut worlds = Vec::new();
    if bag == 1 {
        worlds.extend(
            super::one_tile::deals(v.unseen)
                .map(|(tile, n, held)| (held, vec![tile], i32::from(n))),
        );
    } else {
        let pool: Vec<_> = v
            .unseen
            .iter()
            .enumerate()
            .flat_map(|(t, &n)| std::iter::repeat_n(t as u8, n as usize))
            .collect();
        let total: usize = (0..bag).map(|i| pool.len() - i).product();
        let mut unique = Vec::new();
        while unique.len() < total.min(6) {
            let id = rng.below(total);
            if unique.contains(&id) {
                continue;
            }
            unique.push(id);
            let (held, tiles) = decode(id, &pool, bag);
            worlds.push((held, tiles, 1));
        }
    }
    let prepared = Prepared::new(kwg, &v.board);
    let mut solver = endgame::Search::new(kwg, deadline);
    let mut tally = vec![(0, 0); candidates.len()];
    let (mut solves, mut proofs) = (0, 0);
    for (held, tiles, mass) in worlds {
        let initial = State {
            kwg,
            prepared: prepared.clone(),
            board: v.board,
            racks: [v.rack, held],
            bag: super::DrawBag::new(&tiles),
            scores: v.scores,
            turn: 0,
            scoreless: v.scoreless,
            terminal: false,
        };
        for (i, c) in candidates.iter().enumerate() {
            if Instant::now() >= deadline {
                return None;
            }
            let mut s = initial.clone();
            s.play(c.action, c.score, &mut rng);
            while !s.terminal && !s.bag.is_empty() {
                let row = best(kwg, klv, &s);
                s.play(row.0, row.1, &mut rng);
            }
            let mut value = None;
            if !s.terminal {
                let proof = solver.match_run::<true>(&Position::of(&s).view(), 256);
                solves += 1;
                if let Some(w) = proof.outcome {
                    proofs += 1;
                    let sign = if s.turn == 0 { 1 } else { -1 };
                    value = Some((sign * w as i32, sign * proof.spread_estimate));
                } else if proof.depth > 0 {
                    s.play(proof.best.0, proof.best.1, &mut rng);
                }
            }
            let (wdl, margin) = if let Some(v) = value {
                v
            } else {
                while !s.terminal {
                    if Instant::now() >= deadline {
                        return None;
                    }
                    let row = best(kwg, klv, &s);
                    s.play(row.0, row.1, &mut rng);
                }
                let margin = s.scores[0] - s.scores[1];
                (margin.signum(), margin)
            };
            tally[i].0 += mass * wdl;
            tally[i].1 += mass * margin;
        }
    }
    if Instant::now() >= deadline {
        return None;
    }
    let i = (0..candidates.len())
        .max_by_key(|&i| (tally[i], std::cmp::Reverse(i)))
        .unwrap();
    Some(((candidates[i].action, candidates[i].score), solves, proofs))
}

impl<'a> Search<'a> {
    fn new(kwg: &'a Kwg, klv: &'a Klv, deadline: Instant, search_replies: bool, leaf_v2: bool) -> Self {
        Self {
            solver: endgame::Search::new(kwg, deadline),
            v2: leaf_v2.then(|| endgame::v2::Table::new(1 << 17)),
            klv,
            deadline,
            node_cap: 768,
            search_replies,
            reply_solves: 0,
            reply_proofs: 0,
            replies: HashMap::new(),
            empty: HashMap::new(),
            cancel: None,
        }
    }

    /// Stop when `flag` is set, as at the deadline (its empty-bag solves too).
    fn cancelled_by(mut self, flag: Option<&'a AtomicBool>) -> Self {
        if let Some(flag) = flag {
            self.solver.cancel_on(flag);
        }
        self.cancel = flag;
        self
    }

    fn over(&self) -> bool {
        Instant::now() >= self.deadline || self.cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed))
    }

    fn reply(&mut self, state: &State<'_>) -> Option<(Action, i32)> {
        let key = Position::of(state);
        if let Some(&m) = self.replies.get(&key) {
            return Some(m);
        }
        // A small information-set search: fresh hypothetical deals conditional
        // on this mover's observations. No conditioning on the outer deal id.
        let v = key.view();
        if self.search_replies && key.bag <= 4 {
            let (row, solves, proofs) = continuation_reply(state.kwg, self.klv, &v, self.deadline)?;
            self.reply_solves += solves;
            self.reply_proofs += proofs;
            if self.replies.len() < 8192 {
                self.replies.insert(key, row);
            }
            return Some(row);
        }
        if key.bag == 1 {
            let decision =
                super::one_tile::search(state.kwg, self.klv, &v, self.deadline, Some(32));
            if self.over() || decision.match_points.is_none() {
                return None;
            }
            let m = (decision.action, decision.score);
            if self.replies.len() < 8192 {
                self.replies.insert(key, m);
            }
            return Some(m);
        }
        let candidates = shortlist(state.kwg, self.klv, &v, 2);
        let m = if candidates.len() == 1 {
            (candidates[0].action, candidates[0].score)
        } else {
            let cfg = Config {
                max_rounds: 4,
                plies: 1,
                ..Default::default()
            };
            let c = search_expected_match(
                state.kwg,
                self.klv,
                &v,
                &cfg,
                self.deadline,
                0x9e1b4a653ab,
                candidates,
            );
            if c.rounds != 4 {
                return None;
            }
            (c.action, c.score)
        };
        if self.replies.len() < 8192 {
            self.replies.insert(key, m);
        }
        Some(m)
    }

    fn depleted(&mut self, mut s: State<'_>, d: &mut Work) -> Option<Outcome> {
        let key = Position::of(&s);
        if let Some(&o) = self.empty.get(&key) {
            d.cache_hits += 1;
            return Some(o);
        }
        let actor = s.turn;
        let mut rng = Rng::new(0);
        let m = best(s.kwg, self.klv, &s);
        let mut witness = s.clone();
        witness.play(m.0, m.1, &mut rng);
        let mut bounds = [0., 1.];
        if witness.terminal {
            let w = Outcome::terminal(&witness).estimate;
            bounds[actor] = w; // root mover maximizes, opponent minimizes.
        }
        let o = if bounds[0] == bounds[1] {
            d.witnesses += 1;
            Outcome {
                estimate: bounds[0],
                bounds,
            }
        } else {
            let proof = match &self.v2 {
                Some(table) => {
                    let r = endgame::v2::solve_wdl_in(table, s.kwg, &key.view(), self.deadline, self.node_cap);
                    endgame::MatchOutcome {
                        best: r.best,
                        spread_estimate: r.estimate,
                        outcome: r.wdl,
                        nodes: r.nodes,
                        depth: r.depth,
                    }
                }
                None => self.solver.match_run::<true>(&key.view(), self.node_cap),
            };
            d.solves += 1;
            d.nodes += proof.nodes;
            if self.over() {
                return None;
            }
            if let Some(outcome) = proof.outcome {
                d.proofs += 1;
                let value = utility(if actor == 0 {
                    outcome
                } else {
                    outcome.reverse()
                } as i32);
                Outcome {
                    estimate: value,
                    bounds: [value; 2],
                }
            } else {
                let first = if proof.depth > 0 { proof.best } else { m };
                s.play(first.0, first.1, &mut rng);
                while !s.terminal {
                    if self.over() {
                        return None;
                    }
                    let m = best(s.kwg, self.klv, &s);
                    s.play(m.0, m.1, &mut rng);
                }
                Outcome {
                    estimate: Outcome::terminal(&s).estimate.clamp(bounds[0], bounds[1]),
                    bounds,
                }
            }
        };
        if self.empty.len() < 16384 {
            self.empty.insert(key, o);
        }
        Some(o)
    }

    fn branch(
        &mut self,
        mut s: State<'_>,
        c: &Candidate,
        seed: u64,
        d: &mut Work,
    ) -> Option<Outcome> {
        let mut rng = Rng::new(seed);
        s.play(c.action, c.score, &mut rng);
        let mut restricted = [false; 2];
        let mut fixed_response = false;
        while !s.terminal && !s.bag.is_empty() {
            if self.over() {
                return None;
            }
            let m = self.reply(&s)?;
            if !self.search_replies
                && !restricted.contains(&true)
                && !matches!(c.action, Action::Exchange(_))
                && matches!(m.0, Action::Place(slots) if slots.iter().take_while(|&&v| v != 0).count() >= s.bag.len())
            {
                // At bag >= 2 reply() only accepts the completed four-world
                // public policy (or the only legal move). Bag-one search can
                // stop at intermediate budgets. Only credit its move when
                // the deterministic public static policy also plays it.
                fixed_response = s.bag.len() > 1 || m == best(s.kwg, self.klv, &s);
            }
            restricted[s.turn] = true;
            s.play(m.0, m.1, &mut rng);
        }
        let mut o = if s.terminal {
            Outcome::terminal(&s)
        } else {
            self.depleted(s, d)?
        };
        if self.search_replies {
            o.bounds = super::last_draw::restrict(o.bounds, restricted, [0., 1.]);
        } else if fixed_response {
            // Only the opponent selected a continuation before depletion.
            // It can commit to that public response against every root draw.
            o.bounds[0] = 0.;
        } else if restricted.contains(&true) {
            o.bounds = [0., 1.];
        }
        Some(o)
    }
}

#[cfg(test)]
fn choose(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    deadline: Instant,
) -> Decision {
    let now = Instant::now();
    let budget = deadline.saturating_duration_since(now);
    let bag = count(&v.unseen) - v.opponent_rack_size;
    assert!((2..=7).contains(&bag));
    let baseline = search_expected_match(
        kwg,
        klv,
        v,
        &Config::default(),
        now + budget / 2,
        seed,
        candidates,
    );
    refine(kwg, klv, v, baseline, seed, deadline)
}

pub fn refine(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    baseline: Choice,
    seed: u64,
    deadline: Instant,
) -> Decision {
    refine_parallel(kwg, klv, v, baseline, seed, deadline, 1, 2)
}

// Each worker owns its empty-bag solver and caches. Within a worker all
// challengers share the same incumbent evaluation on each hidden world.
pub fn refine_parallel(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    baseline: Choice,
    seed: u64,
    deadline: Instant,
    threads: usize,
    max_finalists: usize,
) -> Decision {
    refine_replies(
        kwg,
        klv,
        v,
        baseline,
        seed,
        deadline,
        threads,
        max_finalists,
        false,
    )
}

pub fn refine_replies(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    baseline: Choice,
    seed: u64,
    deadline: Instant,
    threads: usize,
    max_finalists: usize,
    search_replies: bool,
) -> Decision {
    refine_conditioned(
        kwg,
        klv,
        v,
        baseline,
        seed,
        deadline,
        threads,
        max_finalists,
        search_replies,
        None,
    )
}

/// `refine_replies` with empty-bag leaves solved by endgame::v2 (same node
/// cap schedule, v2 node counting). No caller uses it yet.
#[allow(clippy::too_many_arguments)]
pub fn refine_replies_v2(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    baseline: Choice,
    seed: u64,
    deadline: Instant,
    threads: usize,
    max_finalists: usize,
    search_replies: bool,
) -> Decision {
    refine_inner(kwg, klv, v, baseline, seed, deadline, threads, max_finalists, search_replies, None, true, None, None)
}

/// Fix only the root responder rack in a retrospective replay. Subsequent
/// players continue to select their replies from their own observations.
pub fn refine_conditioned(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    baseline: Choice,
    seed: u64,
    deadline: Instant,
    threads: usize,
    max_finalists: usize,
    search_replies: bool,
    fixed_rack: Option<Rack>,
) -> Decision {
    refine_inner(kwg, klv, v, baseline, seed, deadline, threads, max_finalists, search_replies, fixed_rack, false, None, None)
}

/// Replay the native six-finalist PEG player. Stop after a fixed number of
/// ordered worker batches, including any deeper passes, or a natural stop.
/// Stable assignment is necessary because bounded solves reuse worker caches.
pub fn refine_fixed(
    kwg: &Kwg, klv: &Klv, v: &View, baseline: Choice, seed: u64,
    deadline: Instant, threads: usize, batches: std::num::NonZeroUsize,
) -> Decision {
    refine_inner(kwg, klv, v, baseline, seed, deadline, threads, 6, false, None, false, Some(batches.get()), None)
}

#[allow(clippy::too_many_arguments)]
fn refine_inner(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    baseline: Choice,
    seed: u64,
    deadline: Instant,
    threads: usize,
    max_finalists: usize,
    search_replies: bool,
    fixed_rack: Option<Rack>,
    leaf_v2: bool,
    batch_limit: Option<usize>,
    report: Option<&mut Report<'_>>,
) -> Decision {
    crate::profile_scope!(Peg, Tree);
    let now = Instant::now();
    let bag = count(&v.unseen) - v.opponent_rack_size;
    assert!((2..=7).contains(&bag));
    let mut d = Decision {
        action: baseline.action,
        score: baseline.score,
        screened: baseline.rounds,
        worlds: 0,
        total_pairs: 0,
        reply_solves: 0,
        reply_proofs: 0,
        pruned: 0,
        deepened: 0,
        population: None,
        bounds: [-1., 1.],
        estimated_delta: 0.,
        switched: false,
        nodes: 0,
        solves: 0,
        proofs: 0,
        witnesses: 0,
        cache_hits: 0,
        exact_branches: 0,
        finalists: baseline.candidates.len().min(max_finalists.max(1)),
        selected_rank: 0,
        completed: false,
    };
    let wide = max_finalists > 2;
    let guard = if wide {
        (deadline.saturating_duration_since(now) / 50)
            .clamp(Duration::from_millis(8), Duration::from_millis(80))
    } else {
        Duration::from_millis(8)
    };
    let stop = deadline.checked_sub(guard).unwrap_or(now);
    // In play there is nothing to refine without a rival and a screen;
    // `go peg` still values its one move.
    if (report.is_none() && (baseline.candidates.len() < 2 || baseline.rounds == 0)) || baseline.candidates.is_empty() || Instant::now() >= stop {
        return d;
    }
    let candidates = &baseline.candidates[..d.finalists];
    let (races, work) = if threads > 1 || fixed_rack.is_some() || batch_limit.is_some() || report.is_some() {
        parallel::compare(
            kwg,
            klv,
            v,
            candidates,
            seed,
            stop,
            threads,
            wide,
            search_replies,
            fixed_rack,
            leaf_v2,
            batch_limit,
            report,
        )
    } else {
        let ranks: Vec<_> = (1..candidates.len()).collect();
        compare(
            kwg,
            klv,
            v,
            candidates,
            &ranks,
            seed,
            stop,
            wide,
            search_replies,
            leaf_v2,
        )
    };
    let mut best = f64::NEG_INFINITY;
    d.completed = true;
    d.nodes = work.nodes;
    d.reply_solves = work.reply_solves;
    d.reply_proofs = work.reply_proofs;
    d.solves = work.solves;
    d.proofs = work.proofs;
    d.witnesses = work.witnesses;
    d.cache_hits = work.cache_hits;
    d.deepened = work.deepened;
    for r in races {
        d.total_pairs += r.samples.n as usize;
        d.pruned += usize::from(r.pruned);
        d.completed &= r.bounds[0] == r.bounds[1];
        let merit = r.merit(candidates.len());
        // Prefer certified improvements to heuristic estimates. Keep the
        // most competitive inspected rival for diagnostics on retention.
        if merit > best {
            best = merit;
            d.switched = merit > 0.;
            d.selected_rank = if d.switched { r.rank } else { 0 };
            d.worlds = r.samples.n as usize;
            d.exact_branches = r.exact;
            d.population = r.population;
            d.bounds = r.bounds;
            d.estimated_delta = if r.samples.n == 0 {
                0.
            } else {
                r.samples.mean()
            };
        }
    }
    d.action = candidates[d.selected_rank].action;
    d.score = candidates[d.selected_rank].score;
    d
}

#[derive(Default)]
struct Work {
    reply_solves: u64,
    reply_proofs: u64,
    nodes: u64,
    solves: usize,
    proofs: usize,
    witnesses: usize,
    cache_hits: usize,
    deepened: usize,
}

impl Work {
    fn include(&mut self, other: Self) {
        self.nodes += other.nodes;
        self.solves += other.solves;
        self.proofs += other.proofs;
        self.witnesses += other.witnesses;
        self.cache_hits += other.cache_hits;
        self.deepened += other.deepened;
        self.reply_solves += other.reply_solves;
        self.reply_proofs += other.reply_proofs;
    }
}
// After a placement, permuting the tiles drawn by the mover cannot change
// its rack. If the first responder drains the remainder, its refill is also
// unordered. In each such class the postdraw board and both racks are fixed.
struct DrawClasses {
    take: usize,
    total: usize,
    limits: [f64; 2],
    seen: HashMap<[u8; 7], ([f64; 2], usize)>,
}

impl DrawClasses {
    fn for_candidates(
        v: &View,
        candidates: &[Candidate],
        bag: usize,
        unordered: bool,
        searched: bool,
    ) -> Vec<Option<Self>> {
        candidates
            .iter()
            .map(|c| {
                let take = match c.action {
                    Action::Place(slots) => slots.iter().take_while(|&&v| v != 0).count().min(bag),
                    Action::Pass => 0,
                    Action::Exchange(_) => return None,
                };
                (!unordered && (take == bag || !searched))
                    .then(|| DrawClasses::new(count(&v.unseen), bag, take))
            })
            .collect()
    }

    fn new(unseen: usize, bag: usize, take: usize) -> Self {
        let combinations = |n: usize, k: usize| (0..k).fold(1, |v, i| v * (n - i) / (i + 1));
        let total = combinations(unseen, bag) * combinations(bag, take);
        Self {
            take,
            total,
            limits: [0., total as f64],
            seen: HashMap::new(),
        }
    }

    fn key(&self, bag: &[u8]) -> [u8; 7] {
        let mut key = [0; 7];
        key[..bag.len()].copy_from_slice(bag);
        // DrawBag::pop removes from the end of the array.
        let (rest, own) = key[..bag.len()].split_at_mut(bag.len() - self.take);
        rest.sort_unstable();
        own.sort_unstable();
        key
    }

    fn exact_outcome(&self, bag: &[u8]) -> Option<Outcome> {
        // A draining root reaches the same perfect-information position
        // for all orders. A partial policy bound need not price the same reply.
        if self.take != bag.len() {
            return None;
        }
        let &(bounds, _) = self.seen.get(&self.key(bag))?;
        (bounds[0] == bounds[1]).then_some(Outcome {
            bounds,
            estimate: bounds[0],
        })
    }

    fn observe(&mut self, mut unseen: Rack, bag: &[u8], bounds: [f64; 2]) {
        if bounds == [0., 1.] {
            return;
        }
        let key = self.key(bag);
        let (prior, mass) = self.seen.entry(key).or_insert_with(|| {
            let (rest, own) = key[..bag.len()].split_at(bag.len() - self.take);
            let ways = draw_mass(unseen, own, true);
            for &t in own {
                unseen[usize::from(t)] -= 1;
            }
            ([0., 1.], ways * draw_mass(unseen, rest, true))
        });
        let tighter = [prior[0].max(bounds[0]), prior[1].min(bounds[1])];
        debug_assert!(tighter[0] <= tighter[1]);
        for j in 0..2 {
            self.limits[j] += *mass as f64 * (tighter[j] - prior[j]);
        }
        *prior = tighter;
    }
}

fn difference(incumbent: Option<&DrawClasses>, rival: Option<&DrawClasses>) -> [f64; 2] {
    let limits =
        |arm: Option<&DrawClasses>| arm.map_or(([0., 1.], 1.), |c| (c.limits, c.total as f64));
    let (a, n) = limits(incumbent);
    let (b, m) = limits(rival);
    // Counts and half-points fit exactly in f64, including these products.
    std::array::from_fn(|j| (b[j] * n - a[1 - j] * m) / (n * m))
}

struct Race {
    rank: usize,
    samples: super::Tally,
    limits: [f64; 2],
    bounds: [f64; 2],
    population: Option<usize>,
    covered: usize,
    exact: usize,
    dropped: bool,
    retention: [f64; 6],
    pruned: bool,
}

impl Race {
    fn new(rank: usize, population: Option<usize>) -> Self {
        Self {
            rank,
            samples: Default::default(),
            limits: [0.; 2],
            bounds: [-1., 1.],
            population,
            covered: 0,
            exact: 0,
            dropped: false,
            retention: [1.; 6],
            pruned: false,
        }
    }

    fn check_retention(&mut self, diff: f64, rivals: usize) {
        // Frozen sampled branch utilities use a one-percentage-point practical
        // margin. With replacement, under that null the next observation
        // has mean >= .01. For a finite population sampled in random
        // order, subtract the mass already observed from the null total.
        // This retention test never contributes to game-theoretic bounds.
        let target = self.population.map_or(0.01, |n| {
            (0.01 * n as f64 - self.samples.sum) / (n - self.samples.n as usize) as f64
        });
        if target > -1. {
            if target >= 1. {
                self.pruned = target > 1. || diff < 1.;
            } else {
                for (e, fraction) in self
                    .retention
                    .iter_mut()
                    .zip([1., 0.5, 0.25, 0.125, 0.0625, 0.03125])
                {
                    *e *= 1. + fraction * (target - diff) / (1. - target);
                }
                self.pruned = self.retention.iter().sum::<f64>() >= 1200. * rivals as f64;
            }
        }
    }

    fn observe(
        &mut self,
        incumbent: Outcome,
        other: Outcome,
        mass: usize,
        wide: bool,
        check_retention: bool,
        rivals: usize,
    ) {
        let diff = other.estimate - incumbent.estimate;
        if check_retention {
            self.check_retention(diff, rivals);
        }
        self.samples.n += 1;
        self.samples.sum += diff;
        self.samples.squares += diff * diff;
        self.exact += [incumbent, other]
            .iter()
            .filter(|o| o.bounds[0] == o.bounds[1])
            .count();
        if let Some(n) = self.population {
            if mass > 0 {
                self.covered += mass;
                self.limits[0] += mass as f64 * (other.bounds[0] - incumbent.bounds[1]);
                self.limits[1] += mass as f64 * (other.bounds[1] - incumbent.bounds[0]);
                let missing = (n - self.covered) as f64;
                self.bounds = [
                    (self.limits[0] - missing) / n as f64,
                    (self.limits[1] + missing) / n as f64,
                ];
            }
            self.dropped = self.bounds[0] > 0. || self.bounds[1] <= 0.;
        }
        let n = self.samples.n;
        if wide && n >= 24 && n % 24 == 0 && (n / 24).is_power_of_two() {
            // Only prune a heuristic challenger on strong paired evidence.
            let upper = self.samples.mean() + 4. * self.samples.standard_error() + 4. / n as f64;
            self.pruned |= upper < 0.;
        }
        self.dropped |= self.pruned;
    }

    fn reprice(&mut self, before: [Outcome; 2], after: [Outcome; 2], mass: usize) {
        let delta = |[a, b]: [Outcome; 2]| b.estimate - a.estimate;
        let (x, y) = (delta(before), delta(after));
        self.samples.sum += mass as f64 * (y - x);
        self.samples.squares += mass as f64 * (y * y - x * x);
        for j in 0..2 {
            let bound = |[a, b]: [Outcome; 2]| b.bounds[j] - a.bounds[1 - j];
            self.limits[j] += mass as f64 * (bound(after) - bound(before));
            self.bounds[j] = self.limits[j] / self.population.unwrap() as f64;
        }
        for (a, b) in before.into_iter().zip(after) {
            if a.bounds[0] != a.bounds[1] && b.bounds[0] == b.bounds[1] {
                self.exact += mass;
            }
        }
        self.dropped = self.bounds[0] > 0. || self.bounds[1] <= 0.;
    }

    fn constrain(&mut self, classes: &[Option<DrawClasses>]) {
        let bounds = difference(classes[0].as_ref(), classes[self.rank].as_ref());
        self.bounds[0] = self.bounds[0].max(bounds[0]);
        self.bounds[1] = self.bounds[1].min(bounds[1]);
        debug_assert!(self.bounds[0] <= self.bounds[1]);
        self.dropped |= self.bounds[0] > 0. || self.bounds[1] <= 0.;
    }

    fn merit(&self, finalists: usize) -> f64 {
        if self.bounds[0] > 0. {
            return 1. + self.bounds[0];
        }
        if self.pruned || self.samples.n < 12 || self.bounds[1] <= 0. {
            return -2.;
        }
        let z = (4. + 2. * ((finalists - 1) as f64).ln()).sqrt();
        self.samples.mean() - 0.01 - z * self.samples.standard_error()
    }
}

#[allow(clippy::too_many_arguments)]
/// PEG's selection so far, posted for a caller answering by a deadline
/// (player::published): the rival with the best merit if that merit is
/// positive, else the incumbent, as `refine_inner` will choose. Read only.
fn post_selection(v: &View, candidates: &[Candidate], races: &[Race]) {
    if !crate::player::published::wanted() {
        return;
    }
    let (mut best, mut rank, mut pairs) = (f64::NEG_INFINITY, 0, 0);
    for r in races {
        let merit = r.merit(candidates.len());
        if merit > best {
            best = merit;
            rank = if merit > 0. { r.rank } else { 0 };
            pairs = r.samples.n;
        }
    }
    let c = &candidates[rank];
    crate::player::published::post(v, crate::player::published::Leader {
        action: c.action, score: c.score, source: "peg", rounds: pairs, samples: pairs, mean: best, proven: false,
    });
}

fn compare(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    candidates: &[Candidate],
    ranks: &[usize],
    seed: u64,
    stop: Instant,
    wide: bool,
    search_replies: bool,
    leaf_v2: bool,
) -> (Vec<Race>, Work) {
    let bag = count(&v.unseen) - v.opponent_rack_size;
    let mut search = Search::new(kwg, klv, stop, search_replies, leaf_v2);
    let mut pool: Vec<_> = v
        .unseen
        .iter()
        .enumerate()
        .flat_map(|(i, &n)| std::iter::repeat_n(i as u8, n as usize))
        .collect();
    let mut rng = Rng::new(seed ^ 0xcf167b3d20ed);
    let unordered = wide && std::iter::once(0).chain(ranks.iter().copied()).all(|i| {
        matches!(candidates[i].action, Action::Place(slots) if slots.iter().filter(|&&x| x!=0).count() >= bag)
    });
    // If every move exhausts the bag, only the subset of physical tiles
    // matters. There are at most C(14,7) such deals.
    let mut ids: Vec<usize> = if unordered {
        (0usize..1 << pool.len())
            .filter(|mask| mask.count_ones() as usize == bag)
            .collect()
    } else if bag <= 4 {
        let n = (0..bag).map(|i| pool.len() - i).product::<usize>();
        (0..n).collect()
    } else {
        Vec::new()
    };
    let population = (!ids.is_empty()).then_some(ids.len());
    let mut classes = DrawClasses::for_candidates(v, candidates, bag, unordered, search_replies);
    let mut races: Vec<_> = ranks
        .iter()
        .map(|&rank| Race::new(rank, population))
        .collect();
    let prepared = Prepared::new(kwg, &v.board);
    let world = |held, bag: Vec<u8>| State {
        kwg,
        board: v.board,
        prepared: prepared.clone(),
        racks: [v.rack, held],
        bag: super::DrawBag::new(&bag),
        scores: v.scores,
        turn: 0,
        terminal: false,
        scoreless: v.scoreless,
    };
    let mut cached: HashMap<Vec<u8>, Vec<Option<Outcome>>> = HashMap::new();
    let mut work = Work::default();
    'worlds: while Instant::now() < stop && races.iter().any(|r| !r.dropped) {
        let (held, draws) = if population.is_some() {
            if ids.is_empty() {
                break;
            }
            let at = rng.below(ids.len());
            let id = ids.swap_remove(at);
            if unordered {
                let mut held = v.unseen;
                let mut draws = Vec::with_capacity(bag);
                for (slot, &tile) in pool.iter().enumerate() {
                    if id & (1 << slot) != 0 {
                        draws.push(tile);
                        held[tile as usize] -= 1;
                    }
                }
                (held, draws)
            } else {
                decode(id, &pool, bag)
            }
        } else {
            rng.shuffle(&mut pool);
            let (draw, hold) = pool.split_at(bag);
            let mut rack = [0; 27];
            for &t in hold {
                rack[t as usize] += 1;
            }
            (rack, draw.to_vec())
        };
        let world = world(held, draws.clone());
        let random = rng.next();
        // At bags <=4 no exchange is possible. A fixed ordered letter draw
        // fixes both private racks and all refills. When all actions deplete
        // immediately, permutations of that draw also have identical children.
        let mut temporary;
        let rows = if population.is_some() {
            cached
                .entry(draws.clone())
                .or_insert_with(|| vec![None; 1 + races.len()])
        } else {
            temporary = vec![None; 1 + races.len()];
            &mut temporary
        };
        let fresh = rows[0].is_none();
        let physical_mass = if !wide {
            1
        } else if fresh && population.is_some() {
            draw_mass(v.unseen, &draws, unordered)
        } else {
            0
        };
        let mut get =
            |slot: usize, rank: usize, classes: &[Option<DrawClasses>]| -> Option<Outcome> {
                if let Some(o) = rows[slot] {
                    work.cache_hits += 1;
                    return Some(o);
                }
                if let Some(o) = classes[rank].as_ref().and_then(|c| c.exact_outcome(&draws)) {
                    work.cache_hits += 1;
                    rows[slot] = Some(o);
                    return Some(o);
                }
                rows[slot] = search.branch(world.clone(), &candidates[rank], random, &mut work);
                rows[slot]
            };
        let Some(incumbent) = get(0, 0, &classes) else {
            break;
        };
        if let Some(c) = &mut classes[0] {
            c.observe(v.unseen, &draws, incumbent.bounds);
        }
        for (i, r) in races.iter_mut().enumerate().filter(|(_, r)| !r.dropped) {
            let Some(other) = get(i + 1, r.rank, &classes) else {
                break 'worlds;
            };
            if let Some(c) = &mut classes[r.rank] {
                c.observe(v.unseen, &draws, other.bounds);
            }
            r.observe(
                incumbent,
                other,
                physical_mass,
                wide,
                wide && !unordered,
                candidates.len() - 1,
            );
            r.constrain(&classes);
        }
        post_selection(v, candidates, &races);
    }
    // For immediate depletion, every remaining ambiguity is an empty-bag
    // search problem. After covering the physical population, revisit each
    // distinct deal at increasing depth and replace its old contribution.
    // Repeated searches add no independent samples.
    if unordered
        && races
            .iter()
            .filter(|r| !r.dropped)
            .all(|r| Some(r.samples.n as usize) == population)
        && Instant::now() < stop
    {
        let mut entries: Vec<_> = cached.into_iter().collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        while races.iter().any(|r| !r.dropped) && Instant::now() < stop {
            search.node_cap = search.node_cap.saturating_mul(4);
            search.empty.retain(|_, o| o.bounds[0] == o.bounds[1]);
            for (draws, rows) in &mut entries {
                if Instant::now() >= stop {
                    break;
                }
                let mass = draw_mass(v.unseen, draws, true);
                let mut held = v.unseen;
                for &t in draws.iter() {
                    held[t as usize] -= 1;
                }
                let world = world(held, draws.clone());
                let old = rows.clone();
                for (i, &rank) in std::iter::once(&0).chain(ranks).enumerate() {
                    if i > 0 && races[i - 1].dropped {
                        continue;
                    }
                    let prev = rows[i].expect("fully sampled active deal");
                    if prev.bounds[0] == prev.bounds[1] {
                        continue;
                    }
                    if let Some(next) =
                        search.branch(world.clone(), &candidates[rank], 0, &mut work)
                    {
                        rows[i] = Some(next);
                        work.deepened += 1;
                    }
                }
                for (i, race) in races.iter_mut().enumerate().filter(|(_, r)| !r.dropped) {
                    let before = [old[0].unwrap(), old[i + 1].unwrap()];
                    let after = [rows[0].unwrap(), rows[i + 1].unwrap()];
                    race.reprice(before, after, mass);
                }
                post_selection(v, candidates, &races);
                if races.iter().all(|r| r.dropped) {
                    break;
                }
            }
        }
    }
    work.reply_solves = search.reply_solves;
    work.reply_proofs = search.reply_proofs;
    (races, work)
}

fn draw_mass(mut stock: Rack, draws: &[u8], unordered: bool) -> usize {
    let mut mass = 1;
    let mut counts = [0usize; 27];
    for &tile in draws {
        let i = tile as usize;
        mass *= stock[i] as usize;
        stock[i] -= 1;
        counts[i] += 1;
    }
    if unordered {
        mass /= counts
            .iter()
            .map(|&c| (1..=c).product::<usize>())
            .product::<usize>();
    }
    mass
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deals_past_the_most_kept_still_count() {
        // A new draw past the cap fell out of the totals.
        let mut r = Report::new(None, None, None);
        r.kept = 1;
        let v = |t: u8, x: f64, proved: bool| Valued { draw: vec![t], weight: 1, rows: vec![Some((x, proved)), None] };
        for d in [v(0, 1., true), v(0, 1., true), v(1, 0., false), v(2, 0.5, true), v(0, 0., true)] {
            r.sample(d);
        }
        assert_eq!(r.deals.len(), 1);
        assert_eq!(r.deals[0].weight, 2);
        assert_eq!(r.uncounted, 3);
        assert_eq!(r.unkept, vec![[[1, 1], [0, 1], [0, 0]], [[0; 2]; 3]]);
    }
    use std::fs;

    #[test]
    fn ordered_physical_mass_and_hidden_rack() {
        let tiles = [0, 0, 1, 26, 26];
        for bag in 2..=4 {
            let total = (0..bag).map(|i| tiles.len() - i).product();
            let mut counts = HashMap::new();
            for id in 0..total {
                let (mut held, draws) = decode(id, &tiles, bag);
                for &t in &draws {
                    held[t as usize] += 1;
                }
                assert_eq!((held[0], held[1], held[26]), (2, 1, 2));
                *counts.entry(draws).or_insert(0) += 1;
            }
            for (draws, mass) in counts {
                let mut stock = [0; 27];
                stock[0] = 2;
                stock[1] = 1;
                stock[26] = 2;
                let mut expected = 1;
                assert_eq!(draw_mass(stock, &draws, false), mass);
                for t in draws {
                    expected *= stock[t as usize] as usize;
                    stock[t as usize] -= 1;
                }
                assert_eq!(mass, expected);
            }
            let mut subsets = HashMap::new();
            for mask in 0usize..1 << tiles.len() {
                if mask.count_ones() as usize == bag {
                    let draws: Vec<_> = tiles
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &t)| (mask & (1 << i) != 0).then_some(t))
                        .collect();
                    *subsets.entry(draws).or_insert(0usize) += 1;
                }
            }
            for (draws, mass) in subsets {
                let mut stock = [0; 27];
                stock[0] = 2;
                stock[1] = 1;
                stock[26] = 2;
                assert_eq!(draw_mass(stock, &draws, true), mass);
            }
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn distinguishes_information_sets_and_certifies_finite_comparison() {
        let lex = Kwg::from_bytes(&fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        let klv = Klv::from_bytes(&fs::read(std::env::var("CRAB_KLV").unwrap()).unwrap()).unwrap();
        lex.word_map();
        let mut v = View {
            board: [0; 225],
            rack: [0; 27],
            unseen: [0; 27],
            opponent_rack_size: 1,
            scores: [0; 2],
            scoreless: 5,
            last: None,
        };
        v.rack[0] = 2;
        v.unseen[16] = 1;
        v.unseen[21] = 2;
        let candidates = shortlist(&lex, &klv, &v, usize::MAX);
        let pass = candidates
            .iter()
            .find(|c| c.action == Action::Pass)
            .unwrap();
        let play = candidates
            .iter()
            .find(|c| matches!(c.action, Action::Place(_)))
            .unwrap();
        let two = vec![pass.clone(), play.clone()];
        let expired = choose(&lex, &klv, &v, two.clone(), 37, Instant::now());
        assert_eq!((expired.action, expired.worlds), (Action::Pass, 0));
        let d = choose(
            &lex,
            &klv,
            &v,
            two,
            37,
            Instant::now() + Duration::from_millis(300),
        );
        eprintln!(
            "hand-enumerated PEG pairs={} bounds={:?} exact-branches={}",
            d.worlds, d.bounds, d.exact_branches
        );
        assert_eq!(d.population, Some(6));
        assert!(d.bounds[0] > 0. || d.bounds[1] <= 0.);
        assert_eq!(d.action, Action::Pass);
        assert!(d.exact_branches > 0);
        let signed = if d.switched { 2. / 3. } else { -2. / 3. };
        assert!(d.bounds[0] <= signed && signed <= d.bounds[1]);
        // Symmetric opening placements tie in every physical deal. The bound
        // cannot certify that tie until all six ordered deals are covered.
        let equivalent: Vec<_> = candidates
            .iter()
            .filter(|c| matches!(c.action, Action::Place(_)) && c.score == play.score)
            .take(2)
            .cloned()
            .collect();
        let tied = choose(
            &lex,
            &klv,
            &v,
            equivalent.clone(),
            37,
            Instant::now() + Duration::from_millis(300),
        );
        assert!(tied.population.is_some());
        assert!(tied.completed);
        assert!(tied.worlds <= 6);
        assert_eq!(tied.exact_branches, 2 * tied.worlds);
        assert_eq!(tied.bounds, [0., 0.]);
        for threads in [1, 3, 12] {
            let mut finalists = equivalent.clone();
            finalists.push(pass.clone());
            let baseline = Choice {
                action: finalists[0].action,
                score: finalists[0].score,
                candidates: finalists,
                rounds: 64,
                challenge: None,
                belief: None,
            };
            let wide = refine_parallel(
                &lex,
                &klv,
                &v,
                baseline,
                37,
                Instant::now() + Duration::from_secs(2),
                threads,
                6,
            );
            assert_eq!((wide.action, wide.selected_rank), (Action::Pass, 2));
            assert!(wide.bounds[0] > 0. && wide.bounds[0] <= 2. / 3. && wide.bounds[1] >= 2. / 3.);
            assert!(wide.total_pairs >= wide.worlds);
        }
        let mut world = State {
            kwg: &lex,
            board: v.board,
            prepared: Prepared::new(&lex, &v.board),
            racks: [v.rack, [0; 27]],
            bag: crate::player::DrawBag::new(&[21, 21]),
            scores: v.scores,
            turn: 0,
            terminal: false,
            scoreless: 0,
        };
        world.racks[1][16] = 1;
        let mut other = world.clone();
        other.racks[1][16] = 0;
        other.racks[1][21] = 1;
        other.bag[1] = 16;
        assert!(Position::of(&world) == Position::of(&other));
        let deadline = Instant::now() + Duration::from_secs(1);
        let mut s = Search {
            solver: endgame::Search::new(&lex, deadline),
            v2: None,
            klv: &klv,
            deadline,
            node_cap: 768,
            search_replies: true,
            reply_solves: 0,
            reply_proofs: 0,
            replies: HashMap::new(),
            empty: HashMap::new(),
            cancel: None,
        };
        assert_eq!(s.reply(&world).unwrap(), s.reply(&other).unwrap());
        assert_eq!(s.replies.len(), 1);
        let mut last_a = world.clone();
        let mut last_b = other.clone();
        last_a.bag = super::super::DrawBag::new(&last_a.bag[1..]);
        last_b.bag = super::super::DrawBag::new(&last_b.bag[1..]);
        assert!(Position::of(&last_a) == Position::of(&last_b));
        assert_eq!(s.reply(&last_a).unwrap(), s.reply(&last_b).unwrap());
        assert_eq!(s.replies.len(), 2);
        other.scoreless += 1;
        assert!(Position::of(&world) != Position::of(&other));
        other.scoreless = 0;
        other.scores[0] += 1;
        assert!(Position::of(&world) != Position::of(&other));
        other.scores = world.scores;
        other.racks[0][0] -= 1;
        assert!(Position::of(&world) != Position::of(&other));
    }
}
