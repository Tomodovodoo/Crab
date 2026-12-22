//! A read of the leave the opponent kept with their last move (SIU's
//! `go infer`), from the same rack models the search deals worlds from.
//!
//! The proposal is `racknet`'s model for the lexicon (`multiset::choose_model`):
//! RackNet V2 where its weights match the lexicon, the built-in V1 on NWL23,
//! and the physical prior elsewhere, always mixed with the uniform share
//! `snis::EPSILON`, exactly as worlds are dealt. A read draws leaves from it
//! and scores each distinct leave exactly:
//!
//! - `racknet`: the leave law is the proposal itself, q(L).
//! - `bayesian`: the SNIS target, prior(L) Psi(L), with the physical prior
//!   and the static choice model's likelihood the live search weighs worlds
//!   by, mixed up to bag 14 with q(L) in the search's shares
//!   (`snis::static_share`). After an exchange or a pass the move carries no likelihood and the
//!   target is the proposal, as SNIS gives such worlds weight one.
//!
//! The listed leaves are those drawn, their probabilities normalised over
//! the list. `coverage` says how much of the whole law they hold: exact
//! under `racknet` (q is normalised), an importance-sampling estimate under
//! `bayesian`.
use super::{
    LastMove, LeaveModel, Policy, RackBelief, Seen, Settings, count, informative, multiset, racknet, snis,
};
use crate::{Rack, klv::Klv, movegen::Kwg, player::Rng};
use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

/// Leaves drawn by default.
pub const DRAWS: usize = 2048;

/// Why a position has nothing to read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unreadable {
    /// No last move is known (no history, no `-lm`).
    NoLastMove,
    /// The last move kept nothing: a bingo or an exchange of seven.
    NothingKept,
    /// The bag is empty after the move, so the opponent's rack is known.
    BagEmpty,
    /// The opponent's rack is not a full seven, or the position's unseen
    /// tiles do not follow from the move.
    Mismatch,
}

impl Unreadable {
    pub fn code(self) -> &'static str {
        match self {
            Self::NoLastMove => "no-last-move",
            Self::NothingKept => "move-not-supported",
            Self::BagEmpty => "bag-empty",
            Self::Mismatch => "last-move-mismatch",
        }
    }
}

/// The last move a read can explain, or why not; the same rule as the
/// search's (`informative`).
pub fn readable(v: &crate::player::View) -> Result<&LastMove, Unreadable> {
    let last = v.last.as_ref().ok_or(Unreadable::NoLastMove)?;
    if last.draws() == 7 {
        return Err(Unreadable::NothingKept);
    }
    if count(&v.unseen) <= 7 {
        return Err(Unreadable::BagEmpty);
    }
    informative(v, RackBelief::RackNet).ok_or(Unreadable::Mismatch)
}

/// One leave of a read.
#[derive(Clone, Copy, Debug)]
pub struct Leave {
    pub leave: Rack,
    /// Normalised over the read's leaves.
    pub prob: f64,
    /// How many of the draws were this leave.
    pub draws: u32,
    /// ln of the physical (uniform) prior of the leave.
    pub log_prior: f64,
    /// ln q(L), the proposal's density, uniform share included.
    pub log_q: f64,
    /// ln Psi(L), when the move carries a likelihood (`bayesian`, a placement).
    pub log_psi: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Read {
    /// `racknet` or `bayesian:T`.
    pub model: RackBelief,
    /// The proposal's model for this lexicon.
    pub proposal: multiset::Choice,
    /// Tiles kept through the move, the leave size.
    pub kept: usize,
    /// The pool the leave came from.
    pub pool: Rack,
    /// In order of first draw. `ranked` and `top` give them most likely
    /// first (ties in draw order), `find` one's rank.
    pub leaves: Vec<Leave>,
    /// The whole ranking, made at the first `ranked`.
    order: std::sync::OnceLock<Vec<u32>>,
    /// Drawn leaves whose likelihood is zero: the move rules them out.
    pub ruled_out: Vec<Rack>,
    pub draws: usize,
    /// Distinct leaves scored (likelihood computed).
    pub scored: usize,
    /// Effective sample size of the draws under the target.
    pub ess: f64,
    /// Mass of the whole law the listed leaves hold.
    pub coverage: f64,
    /// `coverage` is exact (q is normalised), not estimated.
    pub coverage_exact: bool,
    /// The move's likelihood was applied (`bayesian` after a placement).
    pub weighted: bool,
    pub temperature: Option<f32>,
    /// `Some("movetime")` or `Some("stop")` when scoring was cut short;
    /// the leaves are those scored by then.
    pub status: Option<&'static str>,
    /// RackNet V2 was still resolving, so `proposal` is its fallback.
    pub resolving: bool,
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn log_sum_exp(xs: impl Iterator<Item = f64>) -> f64 {
    let xs: Vec<f64> = xs.collect();
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if m == f64::NEG_INFINITY {
        return m;
    }
    m + xs.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
}

/// Read the opponent's leave. `model` is `RackNet` or `BayesianSnis(T)`;
/// any other model reads as `bayesian` at the default temperature.
/// `proposal`, when given, is the proposal to read from and whether it was
/// a fallback while RackNet V2 resolved; else the lexicon's choice now.
#[allow(clippy::too_many_arguments)]
pub fn read(
    lex: &Kwg,
    klv: &Klv,
    v: &crate::player::View,
    model: RackBelief,
    seed: u64,
    draws: usize,
    threads: usize,
    deadline: Option<Instant>,
    stop: &AtomicBool,
    proposal: Option<(multiset::Choice, bool)>,
) -> Result<Read, Unreadable> {
    let last = readable(v)?;
    let model = match model {
        RackBelief::RackNet => RackBelief::RackNet,
        RackBelief::BayesianSnis(t) => RackBelief::BayesianSnis(t),
        _ => RackBelief::BayesianSnis(Settings::default().policy.temperature),
    };
    // RackNet V2 still resolving in the background: the read uses the
    // fallback proposal rather than wait, as every deal does, and says so.
    // A read of a sim's worlds is given the proposal that sim dealt from.
    let (proposal, resolving) = proposal.unwrap_or_else(|| {
        let pending = multiset::resolving();
        let choice = super::racknet_choice(lex, klv);
        (choice, pending && choice != multiset::Choice::V2)
    });
    let spread = v.scores[1] - v.scores[0] - racknet::points(last);
    let law: Box<dyn LeaveModel> = match proposal {
        multiset::Choice::V2 => Box::new(multiset::Law::predict(lex, klv, last, spread, None).expect("matching V2 weights")),
        multiset::Choice::V1 => Box::new(racknet::Law::predict(lex, klv, last, spread)),
        multiset::Choice::Uniform => {
            let mut pool = last.unseen;
            for (n, k) in pool.iter_mut().zip(last.placed()) {
                *n -= k;
            }
            Box::new(snis::Uniform { pool, k: 7 - last.draws() })
        }
    };
    let pool = *law.pool();
    let k = law.kept_size();
    let none = [0u8; 27];
    let weighted = matches!(model, RackBelief::BayesianSnis(_)) && matches!(last.seen, Seen::Place(..));
    let temperature = match model {
        RackBelief::BayesianSnis(t) => Some(t),
        _ => None,
    };
    let likelihood = weighted.then(|| {
        let mut policy: Policy = Settings::default().policy;
        policy.temperature = temperature.expect("bayesian");
        snis::Likelihood::new(lex, klv, last, policy, false)
    });
    let workers = rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build().expect("read workers");
    let late = || stop.load(Ordering::Relaxed) || deadline.is_some_and(|d| Instant::now() >= d);
    // Draws come in blocks, each drawn and scored in full before the next:
    // 64 draws first, doubling to 1024. Between blocks, and inside one
    // every 64 draws or leaves, the read stops on the deadline or `stop`;
    // a block cut short is dropped whole, so what is reported is the
    // completed blocks, a smaller read of the same draws. The first block
    // always completes, so every read lists leaves.
    let mut rng = Rng::new(mix(seed ^ 0x6a09e667f3bcc909));
    let mut entries: Vec<Entry> = Vec::new();
    let mut index: HashMap<Rack, usize> = HashMap::new();
    let (mut done, mut size, mut status) = (0usize, 64usize, None);
    let total = draws.max(1);
    while done < total {
        let first = done == 0;
        let cut = || !first && late();
        if cut() {
            status = Some(if stop.load(Ordering::Relaxed) { "stop" } else { "movetime" });
            break;
        }
        let n = size.min(total - done);
        // This block's draws: counts of known leaves, and leaves new to it.
        let mut hits: HashMap<usize, u32> = HashMap::new();
        let mut fresh: Vec<(Rack, u32)> = Vec::new();
        let mut fresh_at: HashMap<Rack, usize> = HashMap::new();
        let mut aborted = false;
        for i in 0..n {
            if i > 0 && i % 64 == 0 && cut() {
                aborted = true;
                break;
            }
            // Drawn as worlds are dealt: the uniform share, else the model.
            let leave = if (rng.next() >> 11) as f64 / ((1u64 << 53) as f64) < snis::EPSILON {
                snis::draw_split(&pool, k, k, &mut rng).0
            } else {
                law.sample_rest(&none, &none, &mut rng).0
            };
            if let Some(&at) = index.get(&leave) {
                *hits.entry(at).or_insert(0) += 1;
            } else if let Some(&at) = fresh_at.get(&leave) {
                fresh[at].1 += 1;
            } else {
                fresh_at.insert(leave, fresh.len());
                fresh.push((leave, 1));
            }
        }
        // The new leaves' exact terms.
        let mut scored: Vec<Entry> = Vec::with_capacity(fresh.len());
        if !aborted {
            for (j, &(leave, count)) in fresh.iter().enumerate() {
                if j > 0 && j % 64 == 0 && cut() {
                    aborted = true;
                    break;
                }
                let log_prior = snis::log_uniform(&pool, &leave);
                let log_q = snis::log_mix(law.log_q_rest(&none, &none, &leave), log_prior);
                scored.push(Entry { leave, count, log_prior, log_q, log_psi: None });
            }
        }
        if !aborted && let Some(likelihood) = &likelihood {
            let psi: Vec<Option<f64>> = workers.install(|| {
                use rayon::prelude::*;
                scored.par_iter().map(|e| if cut() { None } else { Some(likelihood.log_psi(&e.leave)) }).collect()
            });
            aborted = psi.iter().any(Option::is_none);
            for (e, p) in scored.iter_mut().zip(psi) {
                e.log_psi = p;
            }
        }
        if aborted {
            status = Some(if stop.load(Ordering::Relaxed) { "stop" } else { "movetime" });
            break;
        }
        for (at, c) in hits {
            entries[at].count += c;
        }
        for e in scored {
            index.insert(e.leave, entries.len());
            entries.push(e);
        }
        done += n;
        size = (size * 2).min(1024);
    }
    // The target's log mass of each leave: prior times likelihood when the
    // move is weighed, mixed with the proposal as the search mixes them,
    // else the proposal; -inf for one the move rules out. The likelihood's
    // part is normalised by its mean importance weight over the draws. A
    // move no drawn leave could have played has none, and rules out them all.
    let posterior = |e: &Entry| e.log_prior + e.log_psi.expect("scored");
    let share = snis::static_share(last.bag_after(), proposal != multiset::Choice::Uniform);
    let log_static = if weighted && share < 1. {
        log_sum_exp(entries.iter().map(|e| f64::from(e.count).ln() + posterior(e) - e.log_q)) - (done.max(1) as f64).ln()
    } else {
        f64::NEG_INFINITY
    };
    let target = |e: &Entry| {
        if !weighted {
            e.log_q
        } else if log_static == f64::NEG_INFINITY {
            posterior(e)
        } else {
            log_sum_exp([share.ln() + posterior(e) - log_static, (1. - share).ln() + e.log_q].into_iter())
        }
    };
    let listed: Vec<&Entry> = entries.iter().filter(|e| target(e).is_finite()).collect();
    let ruled_out: Vec<Rack> = entries.iter().filter(|e| target(e) == f64::NEG_INFINITY).map(|e| e.leave).collect();
    let log_total = log_sum_exp(listed.iter().map(|e| target(e)));
    // Importance weights of the draws, by leave: w = target / q, each
    // leave's weight counted once per draw of it.
    let log_w: Vec<(f64, f64)> = entries.iter().map(|e| ((f64::from(e.count)).ln(), target(e) - e.log_q)).collect();
    let ess = {
        let m = log_w.iter().map(|&(_, w)| w).fold(f64::NEG_INFINITY, f64::max);
        if m == f64::NEG_INFINITY {
            0.
        } else {
            let (s, s2) = log_w.iter().fold((0., 0.), |(s, s2), &(ln_n, w)| {
                let x = (w - m).exp();
                let n = ln_n.exp();
                (s + n * x, s2 + n * x * x)
            });
            s * s / s2
        }
    };
    let (coverage, coverage_exact) = if weighted {
        // Z estimated as the mean importance weight; the list holds
        // sum(target) / Z of the posterior. A ratio of estimates: it can
        // pass 1.
        let log_z = log_sum_exp(log_w.iter().map(|&(ln_n, w)| ln_n + w)) - (done.max(1) as f64).ln();
        (if log_total.is_finite() { (log_total - log_z).exp() } else { 0. }, false)
    } else {
        (log_sum_exp(listed.iter().map(|e| e.log_q)).exp(), true)
    };
    let leaves: Vec<Leave> = listed
        .iter()
        .map(|e| Leave {
            leave: e.leave,
            prob: (target(e) - log_total).exp(),
            draws: e.count,
            log_prior: e.log_prior,
            log_q: e.log_q,
            log_psi: e.log_psi,
        })
        .collect();
    // Left in draw order: ranking them all is for `result` queries, and a
    // read's own answer takes only its `top` (`Read::top`).
    Ok(Read {
        model,
        proposal,
        kept: k,
        pool,
        leaves,
        ruled_out,
        draws: done,
        scored: if weighted { entries.len() } else { 0 },
        ess,
        coverage,
        coverage_exact,
        weighted,
        temperature,
        status,
        resolving,
        order: std::sync::OnceLock::new(),
    })
}

/// A distinct leave of a read, in first-draw order.
struct Entry {
    leave: Rack,
    count: u32,
    log_prior: f64,
    log_q: f64,
    log_psi: Option<f64>,
}

impl Read {
    /// A leave the opponent could have kept: `kept` tiles from the pool.
    pub fn possible(&self, leave: &Rack) -> bool {
        count(leave) == self.kept && leave.iter().zip(&self.pool).all(|(l, p)| l <= p)
    }

    /// Most likely first, ties in draw order.
    fn before(&self, a: u32, b: u32) -> std::cmp::Ordering {
        let (x, y) = (&self.leaves[a as usize], &self.leaves[b as usize]);
        y.prob.total_cmp(&x.prob).then(a.cmp(&b))
    }

    /// Every listed leave's index, most likely first.
    pub fn ranked(&self) -> &[u32] {
        self.order.get_or_init(|| {
            let mut order: Vec<u32> = (0..self.leaves.len() as u32).collect();
            order.sort_unstable_by(|&a, &b| self.before(a, b));
            order
        })
    }

    /// The `k` most likely leaves' indices, in order, without ranking the
    /// rest: a read's answer costs the list, not the sort.
    pub fn top(&self, k: usize) -> Vec<u32> {
        if let Some(order) = self.order.get() {
            return order[..k.min(order.len())].to_vec();
        }
        let mut order: Vec<u32> = (0..self.leaves.len() as u32).collect();
        if k < order.len() {
            order.select_nth_unstable_by(k, |&a, &b| self.before(a, b));
            order.truncate(k);
        }
        order.sort_unstable_by(|&a, &b| self.before(a, b));
        order
    }

    /// Rank (1-based) and line of a listed leave, counted without a sort.
    pub fn find(&self, leave: &Rack) -> Option<(usize, &Leave)> {
        let at = self.leaves.iter().position(|l| l.leave == *leave)? as u32;
        let rank = (0..self.leaves.len() as u32).filter(|&i| self.before(i, at).is_lt()).count() + 1;
        Some((rank, &self.leaves[at as usize]))
    }

    /// For each tile some listed leave holds: the probability the opponent
    /// kept one at least, and how many they kept on average.
    pub fn tiles(&self) -> Vec<(usize, f64, f64)> {
        (0..27)
            .filter_map(|t| {
                let (mut held, mut expected) = (0., 0.);
                for l in &self.leaves {
                    if l.leave[t] > 0 {
                        held += l.prob;
                        expected += l.prob * f64::from(l.leave[t]);
                    }
                }
                (held > 0.).then_some((t, held, expected))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Seat, player::View, referee::Referee};

    /// Positions from static self-play on NWL23 whose last move a read can
    /// explain: placements, and an exchange where one occurs.
    fn views(lex: &Kwg, klv: &Klv) -> Vec<View> {
        let mut out = Vec::new();
        for seed in [5u64, 13] {
            let mut game = Referee::new(seed);
            for ply in 0..12 {
                let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
                if obs.bag_size == 0 || obs.public.terminal {
                    break;
                }
                let view = View::of(&obs);
                if ply >= 2 && readable(&view).is_ok() {
                    out.push(view.clone());
                }
                let action = crate::player::static_choice(lex, klv, &view).action.try_into().unwrap();
                game.play(action, |w| lex.contains_word(w)).unwrap();
            }
        }
        out
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn reads_are_normalised_possible_seeded_and_stoppable() {
        let read_file = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read_file("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read_file("CRAB_KLV")).unwrap();
        let go = AtomicBool::new(false);
        let views = views(&lex, &klv);
        assert!(views.len() >= 8, "{} readable positions", views.len());
        for v in &views {
            for model in [RackBelief::RackNet, RackBelief::BayesianSnis(1.0)] {
                let r = read(&lex, &klv, v, model, 7, 1500, 2, None, &go, None).unwrap();
                assert_eq!(r.status, None);
                assert_eq!(r.draws, 1500);
                assert!(!r.leaves.is_empty());
                let total: f64 = r.leaves.iter().map(|l| l.prob).sum();
                assert!((total - 1.).abs() < 1e-9, "{total}");
                let ranked = r.ranked();
                assert!(ranked.windows(2).all(|w| r.leaves[w[0] as usize].prob >= r.leaves[w[1] as usize].prob));
                // The partial top and the rank count agree with the ranking.
                assert_eq!(r.top(5), ranked[..5.min(ranked.len())]);
                let fresh = read(&lex, &klv, v, model, 7, 1500, 2, None, &go, None).unwrap();
                assert_eq!(fresh.top(7), ranked[..7.min(ranked.len())]);
                for (rank, &i) in ranked.iter().enumerate().take(20) {
                    assert_eq!(fresh.find(&r.leaves[i as usize].leave).map(|(k, _)| k), Some(rank + 1));
                }
                assert!(r.leaves.iter().all(|l| r.possible(&l.leave)));
                assert!(r.ruled_out.iter().all(|l| r.find(l).is_none()));
                let drawn: u32 = r.leaves.iter().map(|l| l.draws).sum();
                assert!(drawn as usize <= r.draws);
                assert!(r.coverage > 0. && r.ess > 0., "{} {}", r.coverage, r.ess);
                let placement = matches!(v.last.as_ref().unwrap().seen, Seen::Place(..));
                match model {
                    RackBelief::RackNet => {
                        assert!(!r.weighted && r.coverage_exact && r.coverage <= 1. + 1e-9);
                        assert!(r.leaves.iter().all(|l| l.log_psi.is_none()));
                        assert!(r.ruled_out.is_empty());
                        // The racknet probability is the proposal's.
                        for l in &r.leaves {
                            assert!((l.prob - (l.log_q).exp() / r.coverage).abs() < 1e-9);
                        }
                    }
                    _ => {
                        assert_eq!(r.weighted, placement);
                        assert!(!r.coverage_exact || !placement);
                        assert_eq!(r.scored > 0, placement);
                    }
                }
                // Each tile's held probability is at most one and its mean
                // count at most the leave size.
                for (_, held, mean) in r.tiles() {
                    assert!(held <= 1. + 1e-9 && mean <= r.kept as f64 + 1e-9);
                }
                let again = read(&lex, &klv, v, model, 7, 1500, 1, None, &go, None).unwrap();
                let key = |r: &Read| r.leaves.iter().map(|l| (l.leave, l.prob.to_bits(), l.draws)).collect::<Vec<_>>();
                assert_eq!(key(&r), key(&again), "the seed fixes the read at any thread count");
            }
        }
        // A stop or a deadline already past still completes the first block
        // of 64 draws, scored, and reads no further.
        for model in [RackBelief::RackNet, RackBelief::BayesianSnis(1.0)] {
            let stop = AtomicBool::new(true);
            let r = read(&lex, &klv, &views[0], model, 7, 5000, 1, None, &stop, None).unwrap();
            assert_eq!((r.status, r.draws), (Some("stop"), 64));
            assert!(!r.leaves.is_empty());
            let r = read(&lex, &klv, &views[0], model, 7, 5000, 1, Some(Instant::now()), &go, None).unwrap();
            assert_eq!((r.status, r.draws), (Some("movetime"), 64));
            // The completed blocks are a smaller read of the same draws.
            let whole = read(&lex, &klv, &views[0], model, 7, 64, 2, None, &go, None).unwrap();
            let key = |r: &Read| r.leaves.iter().map(|l| (l.leave, l.prob.to_bits(), l.draws)).collect::<Vec<_>>();
            assert_eq!(key(&r), key(&whole));
        }
    }
}
