//! What the opponent's last move says about their whole rack at bags 1 to 14,
//! as one weight per rack.
//!
//! The searches of these bags go through the hidden racks instead of sampling
//! them, so they need the belief as a table: [`RackWeights::weight`] is a
//! rack's count of physical subsets of the unseen pool times
//! [`RackWeights::ratio`], how much likelier the belief makes that rack than
//! a uniform draw does. Under a uniform belief every ratio is exactly one
//! and every weight exactly the physical count.
//!
//! The opponent kept k tiles L through the last move and then refilled
//! uniformly. With r(L) = P(L) / P_unif(L), Bayes gives for a rack R
//!
//! ```text
//! P(R) / P_unif(R) = mean of r(L) over the C(7, k) physical k-subsets L of R
//! ```
//!
//! because ways(U, L) ways(U - L, R - L) = ways(U, R) ways(R, L). At most
//! 3,432 racks and leaves exist up to bag 7, and 116,280 draws at bag 14, many
//! of them alike, so the sums run over all of them. Only the static read
//! stops at [`snis::MOST_SCORED`] leaves, RackNet's likeliest first; the rest
//! get the average of those. P(L) is the target the search's own worlds follow at this bag
//! (`snis::static_share`): the static read of a placement mixed with
//! RackNet, whose uniform share keeps every rack possible. Exchanges and
//! passes are read by RackNet alone, as in the search.
//!
//! Every ratio is a multiple of 2^-16, so sums of weights, of half points
//! under weights and of their differences are exact in f64. A bound computed
//! from them is compared without rounding error.
//!
//! A value or a bound that adds draws up under these weights speaks for the
//! belief, not for every draw. Only a result that is the same on every rack
//! holds whatever the opponent has; no weight is ever zero for a rack the
//! pins allow, so "wins on all of them" keeps that meaning.
use super::{
    LastMove, LeaveModel, RackBelief, Seen, Settings, count, informative, multiset, pins::Pins, racknet, racknet_choice,
    single::{binomial, leaves, minus, plus},
    snis, ways,
};
use crate::{
    Rack,
    klv::Klv,
    movegen::Kwg,
    player::{Rng, View},
};
use std::{
    collections::HashMap,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    },
    time::Instant,
};

/// The largest bag whose opponent racks are enumerated.
pub const MOST_BAG: usize = 14;
/// Ratios are whole multiples of one over this.
const UNITS: f64 = 65536.;

/// What the weights rest on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Basis {
    /// Every physical draw counts once: no last move to read, or a uniform
    /// belief was asked for.
    Physical,
    /// The search's belief in full.
    Belief,
    /// RackNet alone, for a placement the static read could not be used on:
    /// no rack could have played it (a phony that stood), or the clock
    /// ended before any leave was scored.
    Proposal,
}

/// The relative weight of every full rack the opponent can hold now.
#[derive(Clone, Debug)]
pub struct RackWeights {
    unseen: Rack,
    size: usize,
    pinned: Rack,
    /// By rack, for every rack the unseen tiles and the pins allow. None:
    /// each of them has ratio one.
    ratios: Option<HashMap<Rack, f64>>,
    total: f64,
    basis: Basis,
}

impl RackWeights {
    /// Every rack at its physical count.
    pub fn uniform(v: &View) -> Self {
        Self::physical_with(v, &[0; 27])
    }

    fn physical_with(v: &View, pinned: &Rack) -> Self {
        let free = count(&v.unseen) - count(pinned);
        Self {
            unseen: v.unseen,
            size: v.opponent_rack_size,
            pinned: *pinned,
            ratios: None,
            total: binomial(free, v.opponent_rack_size - count(pinned)),
            basis: Basis::Physical,
        }
    }

    /// The weights under `mode`, read from `v.last`. Uniform when the mode
    /// is, when there is no move to read, and past [`MOST_BAG`]. `pins` must
    /// have passed `pins::check`; a rack without them weighs zero.
    ///
    /// Costs up to 8,192 static rackings (some 0.05 ms each), and at bag 14
    /// as much again for RackNet and the table, all of it spread over
    /// `threads`; under 5 ms at bags 1 to 3. Past `until` it goes on with
    /// what it has: the leaves scored, RackNet's read without the static one,
    /// or uniform. With a deadline it does not meet, the result is the same
    /// for every thread count.
    pub fn of(
        lex: &Kwg, klv: &Klv, v: &View, mode: RackBelief, pins: Option<&Pins>, until: Instant, threads: usize,
    ) -> Self {
        let none = Pins::default();
        let pins = pins.unwrap_or(&none);
        let physical = Self::physical_with(v, &pins.total());
        let bag = count(&v.unseen) - v.opponent_rack_size;
        let Some(last) = informative(v, mode).filter(|_| bag <= MOST_BAG && mode != RackBelief::SnisUnit) else {
            return physical;
        };
        let spread = v.scores[1] - v.scores[0] - racknet::points(last);
        let (law, learned): (Arc<dyn LeaveModel>, bool) = match racknet_choice(lex, klv) {
            multiset::Choice::V2 => match multiset::Law::predict(lex, klv, last, spread, None) {
                Some(law) => (Arc::new(law), true),
                None => return physical,
            },
            multiset::Choice::V1 => (Arc::new(racknet::Law::predict(lex, klv, last, spread)), true),
            multiset::Choice::Uniform => (Arc::new(snis::Uniform { pool: v.unseen, k: 7 - last.draws() }), false),
        };
        let kept = Arc::new(leaves(&v.unseen, law.kept_size()));
        let chunks = kept.len().div_ceil(CHUNK);
        let log_p = in_parallel(chunks, threads, Some(until), (law.clone(), kept.clone()), |(law, kept), next, put| {
            while let Some(i) = next() {
                put(i, law.log_p_many(&kept[i * CHUNK..kept.len().min((i + 1) * CHUNK)]));
            }
        });
        if log_p.len() < chunks {
            return physical;
        }
        let uniform: Vec<f64> = kept.iter().map(|l| snis::log_uniform(&v.unseen, l)).collect();
        let proposal: Vec<f64> = log_p.concat().iter().zip(&uniform).map(|(q, u)| (snis::log_mix(*q, *u) - u).exp()).collect();
        let (mut ratio, mut basis) = (proposal, Basis::Belief);
        let share = match mode {
            RackBelief::BayesianSnis(_) | RackBelief::Bayesian(_) if matches!(last.seen, Seen::Place(..)) => snis::static_share(last.bag, learned),
            _ => 0.,
        };
        if share > 0. {
            let prior: Vec<f64> = uniform.iter().map(|u| u.exp()).collect();
            match static_ratios(lex, klv, last, mode, &kept, &prior, &ratio, until, threads) {
                Some(read) => ratio.iter_mut().zip(read).for_each(|(p, s)| *p = share * s + (1. - share) * *p),
                None => basis = Basis::Proposal,
            }
        } else if !learned {
            // Nothing but the physical prior reads this move.
            return physical;
        }
        let ratio: HashMap<Rack, f64> = kept.iter().copied().zip(ratio).collect();
        Self::from_leaves(v, pins, law.kept_size(), basis, threads, move |l| ratio[l])
    }

    /// The weights of `r(L)`, the relative likelihood of each kept leave
    /// against a uniform draw, on any scale.
    fn from_leaves(v: &View, pins: &Pins, k: usize, basis: Basis, threads: usize, r: impl Fn(&Rack) -> f64 + Send + Sync + 'static) -> Self {
        let mut w = Self::physical_with(v, &pins.total());
        let free = minus(&v.unseen, &w.pinned).expect("pins are unseen");
        // The other kept tiles come from the rack without its kept and drawn
        // pins; a tile pinned as only known may be either.
        let either = k - count(&pins.kept);
        let rests = leaves(&free, w.size - count(&w.pinned));
        let chunks = rests.len().div_ceil(CHUNK);
        let job = (rests, free, w.pinned, (either, pins.known, pins.kept), r);
        let mut racks: Vec<(Rack, f64, f64)> = in_parallel(chunks, threads, None, job, |(rests, free, pinned, (either, known, kept), r), next, put| {
            while let Some(i) = next() {
                put(i, rests[i * CHUNK..rests.len().min((i + 1) * CHUNK)].iter().map(|rest| {
                    let rack = plus(rest, pinned);
                    let open = plus(rest, known);
                    let sum: f64 = subsets(&open, *either).iter().map(|(l, n)| n * r(&plus(l, kept))).sum();
                    (rack, ways(free, rest), sum)
                }).collect::<Vec<_>>());
            }
        }).concat();
        let mass: f64 = racks.iter().map(|(_, n, s)| n * s).sum();
        if !(mass > 0. && mass.is_finite()) {
            return w;
        }
        let scale = w.total / mass;
        w.total = 0.;
        for (_, n, s) in &mut racks {
            *s = (*s * scale * UNITS).round().max(1.) / UNITS;
            w.total += *n * *s;
        }
        w.ratios = Some(racks.into_iter().map(|(rack, _, s)| (rack, s)).collect());
        w.basis = basis;
        w
    }

    /// Weights proportional to physical count times `r(rack)`, for tests of
    /// the solvers that take them.
    #[cfg(test)]
    pub(crate) fn given(v: &View, r: impl Fn(&Rack) -> f64 + Send + Sync + 'static) -> Self {
        Self::from_leaves(v, &Pins::default(), v.opponent_rack_size, Basis::Belief, 1, r)
    }

    /// How much likelier the belief makes this rack than a uniform draw:
    /// one for every rack when the belief is uniform, zero for a rack the
    /// unseen tiles or the pins rule out.
    pub fn ratio(&self, rack: &Rack) -> f64 {
        match &self.ratios {
            Some(r) => r.get(rack).copied().unwrap_or(0.),
            None => f64::from(self.physical(rack) > 0.),
        }
    }

    /// The physical ways to hold this rack: subsets of the unseen tiles,
    /// the pinned copies among them.
    pub fn physical(&self, rack: &Rack) -> f64 {
        let held = minus(rack, &self.pinned).zip(minus(&self.unseen, &self.pinned));
        match held {
            Some((rest, free)) if count(rack) == self.size && minus(&free, &rest).is_some() => ways(&free, &rest),
            _ => 0.,
        }
    }

    /// `physical * ratio`: the rack's relative weight, exactly its physical
    /// count under a uniform belief. The weights sum to [`Self::total`].
    pub fn weight(&self, rack: &Rack) -> f64 {
        self.physical(rack) * self.ratio(rack)
    }

    /// `weight` as a whole number, for tallies in integers: the physical
    /// count itself under a uniform belief, 2^16 times the weight otherwise.
    pub fn units(&self, rack: &Rack) -> i64 {
        (self.weight(rack) * if self.is_uniform() { 1. } else { UNITS }) as i64
    }

    /// The sum of every rack's weight: exactly C(unseen, rack size) when
    /// uniform, and that up to rounding under a belief.
    pub fn total(&self) -> f64 {
        self.total
    }

    /// Every rack with its weight, in tile order.
    pub fn racks(&self) -> Vec<(Rack, f64)> {
        let free = minus(&self.unseen, &self.pinned).expect("pins are unseen");
        leaves(&free, self.size - count(&self.pinned))
            .iter()
            .map(|rest| {
                let rack = plus(rest, &self.pinned);
                (rack, self.weight(&rack))
            })
            .collect()
    }

    /// Every ratio is one: a result under these weights is a result over
    /// the physical draws.
    pub fn is_uniform(&self) -> bool {
        self.ratios.is_none()
    }

    pub fn basis(&self) -> Basis {
        self.basis
    }

    /// How a trace names what a result under these weights is about.
    pub fn label(&self) -> &'static str {
        match self.basis {
            Basis::Physical => "every-draw-alike",
            Basis::Belief => "rack-belief",
            Basis::Proposal => "rack-belief-without-static",
        }
    }

    /// Racks to draw from, by weight.
    pub fn sampler(&self) -> Sampler {
        let mut total = 0.;
        Sampler(self.racks().into_iter().map(|(rack, w)| { total += w; (total, rack) }).collect())
    }
}

/// Draws whole racks by weight.
pub struct Sampler(Vec<(f64, Rack)>);

impl Sampler {
    pub fn draw(&self, rng: &mut Rng) -> Rack {
        let total = self.0.last().expect("some rack").0;
        let target = (rng.next() >> 11) as f64 / (1u64 << 53) as f64 * total;
        self.0[self.0.partition_point(|p| p.0 <= target).min(self.0.len() - 1)].1
    }
}

/// Every multiset of `size` tiles of a rack, with its physical copies.
fn subsets(rack: &Rack, size: usize) -> Vec<(Rack, f64)> {
    let mut out = vec![([0u8; 27], 0usize, 1.)];
    for t in (0..27).filter(|&t| rack[t] > 0) {
        for i in 0..out.len() {
            let (base, held, n) = out[i];
            for more in 1..=rack[t].min((size - held) as u8) {
                let mut l = base;
                l[t] = more;
                out.push((l, held + usize::from(more), n * binomial(rack[t].into(), more.into())));
            }
        }
    }
    out.into_iter().filter(|x| x.1 == size).map(|(l, _, n)| (l, n)).collect()
}

/// Leaves or racks valued per claim.
const CHUNK: usize = 128;

/// The static read's P(L) / P_unif(L) for each leave: one for the leaves it
/// did not get to by `until` or left out as the least likely by `learned`,
/// RackNet's ratios. None when no leave looked at could have played the move.
#[allow(clippy::too_many_arguments)]
fn static_ratios(
    lex: &Kwg, klv: &Klv, last: &LastMove, mode: RackBelief, kept: &Arc<Vec<Rack>>, prior: &[f64], learned: &[f64], until: Instant, threads: usize,
) -> Option<Vec<f64>> {
    let mut policy = Settings::default().policy;
    if let RackBelief::BayesianSnis(t) | RackBelief::Bayesian(t) = mode {
        policy.temperature = t;
    }
    let mut order: Vec<usize> = (0..kept.len()).collect();
    order.sort_by(|&i, &j| (learned[j] * prior[j]).total_cmp(&(learned[i] * prior[i])).then(i.cmp(&j)));
    order.truncate(snis::MOST_SCORED);
    let order = Arc::new(order);
    let job = (lex.clone(), klv.clone(), last.clone(), policy, kept.clone(), order.clone());
    let scored = in_parallel(order.len(), threads, Some(until), job, |(lex, klv, last, policy, kept, order), next, put| {
        let likelihood = snis::Likelihood::new(lex, klv, last, *policy, false);
        while let Some(at) = next() {
            put(at, likelihood.log_psi(&kept[order[at]]).exp());
        }
    });
    let all = scored.len() == kept.len();
    let mut psi = vec![None; kept.len()];
    order.iter().zip(scored).for_each(|(&i, s)| psi[i] = Some(s));
    let (mut mean, mut looked) = (0., 0.);
    for (s, p) in psi.iter().zip(prior) {
        if let Some(s) = s {
            mean += s * p;
            looked += p;
        }
    }
    if !all {
        mean /= looked;
    }
    (mean > 0.).then(|| psi.iter().map(|s| s.map_or(1., |s| s / mean)).collect())
}

/// What a thread does for [`in_parallel`]: it asks for places until there are
/// no more, and hands in the result of each.
type Work<J, T> = fn(&J, &mut dyn FnMut() -> Option<usize>, &mut dyn FnMut(usize, T));

/// A job and its results, owned by all who work on it.
struct Shared<J, T> {
    job: J,
    work: Work<J, T>,
    until: Option<Instant>,
    next: AtomicUsize,
    late: AtomicBool,
    done: Box<[OnceLock<T>]>,
}

impl<J, T> Shared<J, T> {
    fn run(&self) {
        let mut claim = || {
            if self.late.load(Relaxed) || self.until.is_some_and(|u| Instant::now() >= u) {
                self.late.store(true, Relaxed);
                return None;
            }
            Some(self.next.fetch_add(1, Relaxed)).filter(|&i| i < self.done.len())
        };
        (self.work)(&self.job, &mut claim, &mut |i, v| _ = self.done[i].set(v));
    }
}

/// Helpers get no processor for two seconds.
#[cfg(test)]
static ASLEEP: AtomicBool = AtomicBool::new(false);

/// The results of 0..n in order, by up to `threads` threads. The first few of
/// them if `until` passed before the last one started. The caller is one of
/// the threads and waits for none: on a full machine a helper may not run for
/// seconds. What one has claimed and not handed in, the caller does again.
fn in_parallel<J: Send + Sync + 'static, T: Clone + Send + Sync + 'static>(
    n: usize, threads: usize, until: Option<Instant>, job: J, work: Work<J, T>,
) -> Vec<T> {
    let shared = Arc::new(Shared {
        job, work, until, next: AtomicUsize::new(0), late: AtomicBool::new(false), done: (0..n).map(|_| OnceLock::new()).collect(),
    });
    for _ in 1..threads.min(n) {
        let shared = shared.clone();
        // Without this one the others do.
        _ = std::thread::Builder::new().spawn(move || {
            #[cfg(test)]
            if ASLEEP.load(Relaxed) {
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
            shared.run();
        });
    }
    shared.run();
    let claimed = &shared.done[..shared.next.load(Relaxed).min(n)];
    let mut missing = (0..claimed.len()).filter(|&i| claimed[i].get().is_none()).peekable();
    if missing.peek().is_some() {
        work(&shared.job, &mut || missing.next(), &mut |i, v| _ = claimed[i].set(v));
    }
    claimed.iter().map(|v| v.get().expect("done by one or the other").clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rack(tiles: &[(usize, u8)]) -> Rack {
        let mut r = [0; 27];
        tiles.iter().for_each(|&(t, n)| r[t] = n);
        r
    }

    fn view(unseen: Rack) -> View {
        View { board: [0; 225], rack: [0; 27], unseen, opponent_rack_size: 7, scores: [0; 2], scoreless: 0, last: None }
    }

    /// Ten unseen tiles with repeats and a blank: bag three.
    fn stock() -> Rack {
        rack(&[(0, 3), (4, 2), (18, 2), (19, 1), (25, 1), (26, 1)])
    }

    /// Every physical tile its own copy: the tile types behind bits.
    fn copies(unseen: &Rack) -> Vec<usize> {
        unseen.iter().enumerate().flat_map(|(t, &n)| std::iter::repeat_n(t, n.into())).collect()
    }

    fn of_bits(tiles: &[usize], bits: u32) -> Rack {
        let mut r = [0; 27];
        tiles.iter().enumerate().filter(|(i, _)| bits & (1 << i) != 0).for_each(|(_, &t)| r[t] += 1);
        r
    }

    fn skew(l: &Rack) -> f64 {
        0.05 + 1.7 * f64::from(l[26]) + 0.4 * f64::from(l[0]) * f64::from(l[0]) + 0.3 * f64::from(l[18])
    }

    /// The caller has every result while its helpers do not run, and a late
    /// one has the first few.
    #[test]
    fn a_caller_waits_for_no_helper() {
        struct Awake;
        impl Drop for Awake {
            fn drop(&mut self) {
                ASLEEP.store(false, Relaxed);
            }
        }
        ASLEEP.store(true, Relaxed);
        let _awake = Awake;
        let squares = |until| in_parallel(1000, 4, until, 3usize, |add, next, put| {
            while let Some(i) = next() {
                put(i, i * i + add);
            }
        });
        let begun = Instant::now();
        assert!(squares(None).into_iter().eq((0..1000).map(|i| i * i + 3)));
        assert!(squares(Some(begun)).is_empty());
        assert!(begun.elapsed() < std::time::Duration::from_millis(1500), "{:?}", begun.elapsed());
    }

    /// Whatever a helper has claimed and kept is done again.
    #[test]
    fn what_a_helper_keeps_is_done_again() {
        static KEPT: AtomicUsize = AtomicUsize::new(usize::MAX);
        let all = in_parallel(64, 2, None, std::thread::current().id(), |caller, next, put| {
            while let Some(i) = next() {
                if std::thread::current().id() != *caller {
                    KEPT.store(i, Relaxed);
                    std::thread::sleep(std::time::Duration::from_secs(2));
                } else if KEPT.load(Relaxed) == usize::MAX && i < 60 {
                    // Until the helper has one.
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                put(i, i);
            }
        });
        assert!(all.into_iter().eq(0..64));
    }

    #[test]
    fn a_uniform_belief_is_the_physical_count_exactly() {
        let v = view(stock());
        for w in [RackWeights::uniform(&v), RackWeights::from_leaves(&v, &Pins::default(), 4, Basis::Belief, 1, |_| 0.37)] {
            let racks = w.racks();
            let mut total = 0.;
            for (r, x) in &racks {
                assert_eq!((w.ratio(r), *x), (1., ways(&v.unseen, r)));
                total += x;
            }
            assert_eq!((total, w.total()), (120., 120.), "C(10, 7)");
        }
        let w = RackWeights::uniform(&v);
        assert!(w.is_uniform());
        assert_eq!(w.weight(&rack(&[(0, 4), (4, 2), (18, 1)])), 0., "four of three As");
        assert_eq!(w.weight(&rack(&[(0, 3), (4, 2)])), 0., "five tiles");
    }

    /// Against the physical process: k kept copies by skewed likelihood,
    /// then every refill alike, with and without pins.
    #[test]
    fn weights_are_the_two_stage_draw_with_and_without_pins() {
        let v = view(stock());
        let tiles = copies(&v.unseen);
        let pinned = |kept: &[(usize, u8)], drawn: &[(usize, u8)], known: &[(usize, u8)]| Pins { kept: rack(kept), drawn: rack(drawn), known: rack(known) };
        for (k, pins) in [
            (4, Pins::default()),
            (7, Pins::default()),
            (2, Pins::default()),
            (4, pinned(&[(26, 1)], &[], &[])),
            (4, pinned(&[(0, 1)], &[(0, 1)], &[])),
            (5, pinned(&[(4, 1)], &[(19, 1)], &[(0, 2)])),
        ] {
            // The pinned tiles are given copies: the first ones of a type.
            let mut taken = 0u32;
            let mut pick = |r: &Rack| {
                let mut bits = 0;
                for t in 0..27 {
                    for _ in 0..r[t] {
                        let i = (0..tiles.len()).find(|&i| tiles[i] == t && taken & (1 << i) == 0).unwrap();
                        taken |= 1 << i;
                        bits |= 1 << i;
                    }
                }
                bits
            };
            let (kept, drawn, known) = (pick(&pins.kept), pick(&pins.drawn), pick(&pins.known));
            let mut want: HashMap<Rack, f64> = HashMap::new();
            for held in (0..1u32 << tiles.len()).filter(|b| b.count_ones() == 7) {
                for leave in (0..1u32 << tiles.len()).filter(|b| b.count_ones() as usize == k && b & !held == 0) {
                    if kept & !leave == 0 && drawn & leave == 0 && (drawn | known) & !held == 0 {
                        *want.entry(of_bits(&tiles, held)).or_default() += skew(&of_bits(&tiles, leave));
                    }
                }
            }
            let w = RackWeights::from_leaves(&v, &pins, k, Basis::Belief, 3, skew);
            let mass: f64 = want.values().sum();
            assert_eq!(w.racks().len(), want.len(), "k {k} {pins:?}");
            let sum: f64 = w.racks().iter().map(|r| r.1).sum();
            assert_eq!(sum, w.total());
            for (r, x) in w.racks() {
                let (got, exact) = (x / w.total(), want[&r] / mass);
                assert!((got - exact).abs() < 1e-4 * exact.max(1e-3), "k {k} {pins:?} {r:?}: {got} {exact}");
                assert_eq!((w.ratio(&r) * UNITS).fract(), 0.);
            }
            // Drawn racks follow the weights.
            let (sampler, mut rng, mut blanks) = (w.sampler(), Rng::new(7), 0.);
            for _ in 0..20_000 {
                blanks += f64::from(sampler.draw(&mut rng)[26]) / 20_000.;
            }
            let exact: f64 = want.iter().map(|(r, x)| f64::from(r[26]) * x / mass).sum();
            assert!((blanks - exact).abs() < 0.02, "k {k}: {blanks} {exact}");
        }
    }

    /// On real positions at bags 1 to 14: the weights are the sum over every
    /// kept leave of the search's own target, on any thread count; and with
    /// nothing to read, a phony, an exchange, a pass or no time they fall
    /// back as documented.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn real_last_moves_weigh_racks_by_the_search_target() {
        use crate::{Seat, referee::Referee};
        use std::time::Duration;
        let file = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&file("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&file("CRAB_KLV")).unwrap();
        multiset::install_from_env();
        let far = || Instant::now() + Duration::from_secs(600);
        let mode = RackBelief::searched_default();
        lex.word_map();
        let mut bags = std::collections::BTreeSet::new();
        let (mut phonies, mut exact_at) = (0, Vec::new());
        for seed in 1..60u64 {
            if bags.len() >= 11 { break }
            let mut game = Referee::new(seed);
            for ply in 0.. {
                let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
                if obs.bag_size == 0 || obs.public.terminal { break }
                let v = View::of(&obs);
                if obs.bag_size <= MOST_BAG && informative(&v, mode).is_some() && matches!(v.last.as_ref().unwrap().seen, Seen::Place(..)) && bags.insert(obs.bag_size) {
                    let start = Instant::now();
                    let w = RackWeights::of(&lex, &klv, &v, mode, None, far(), 4);
                    eprintln!("bag {} racks {} in {:?}", obs.bag_size, w.racks().len(), start.elapsed());
                    assert_eq!(w.basis(), Basis::Belief);
                    assert!((w.total() / binomial(count(&v.unseen), 7) - 1.).abs() < 1e-3);
                    let one = RackWeights::of(&lex, &klv, &v, mode, None, far(), 1);
                    assert!(w.racks() == one.racks(), "thread counts disagree");
                    // The search's proposal and likelihood, leave by leave.
                    let last = v.last.as_ref().unwrap();
                    let spread = v.scores[1] - v.scores[0] - racknet::points(last);
                    let law: Box<dyn LeaveModel> = match racknet_choice(&lex, &klv) {
                        multiset::Choice::V2 => Box::new(multiset::Law::predict(&lex, &klv, last, spread, None).unwrap()),
                        _ => Box::new(racknet::Law::predict(&lex, &klv, last, spread)),
                    };
                    let likelihood = snis::Likelihood::new(&lex, &klv, last, Settings::default().policy, false);
                    let a = snis::static_share(last.bag, true);
                    let mut all = leaves(&v.unseen, law.kept_size());
                    // More are not all scored, and take a while here.
                    if all.len() > 2500 {
                        all.clear();
                    }
                    let prior = |l: &Rack| snis::log_uniform(&v.unseen, l).exp();
                    let z: f64 = all.iter().map(|l| prior(l) * likelihood.log_psi(l).exp()).sum();
                    let target: Vec<f64> = all.iter().map(|l| a * prior(l) * likelihood.log_psi(l).exp() / z
                        + (1. - a) * (0.95 * law.log_p(l).exp() + 0.05 * prior(l))).collect();
                    assert!(all.is_empty() || (target.iter().sum::<f64>() - 1.).abs() < 1e-6);
                    exact_at.extend((!all.is_empty()).then_some(obs.bag_size));
                    for (r, x) in w.racks().iter().step_by(17.max(w.racks().len() / 100)).filter(|_| !all.is_empty()) {
                        let exact: f64 = all.iter().zip(&target).filter_map(|(l, p)| {
                            let left = minus(&v.unseen, l)?;
                            Some(p * ways(&left, &minus(r, l)?) / binomial(count(&left), 7 - law.kept_size()))
                        }).sum();
                        assert!((x / w.total() / exact - 1.).abs() < 2e-3, "{r:?}: {} {exact}", x / w.total());
                    }
                    // No time, no move, a uniform belief.
                    let mut blank = v.clone();
                    blank.last = None;
                    for w in [RackWeights::of(&lex, &klv, &v, mode, None, Instant::now(), 4),
                        RackWeights::of(&lex, &klv, &blank, mode, None, far(), 4),
                        RackWeights::of(&lex, &klv, &v, RackBelief::Uniform, None, far(), 4)] {
                        assert!(w.is_uniform() && w.basis() == Basis::Physical);
                    }
                    // A phony that stood: the same squares, the letters turned
                    // round. No rack explains it, and none is ruled out.
                    let mut phony = v.clone();
                    let Seen::Place(crate::movegen::Action::Place(slots), _) = &mut phony.last.as_mut().unwrap().seen else { unreachable!() };
                    let n = slots.iter().take_while(|s| **s != 0).count();
                    let letters: Vec<u16> = slots[..n].iter().map(|s| s & 63).collect();
                    (0..n).for_each(|i| slots[i] = slots[i] & !63 | letters[(i + 1) % n]);
                    let w = RackWeights::of(&lex, &klv, &phony, mode, None, far(), 4);
                    assert!(!w.is_uniform() && w.racks().iter().all(|r| r.1 > 0.));
                    phonies += usize::from(w.basis() == Basis::Proposal);
                    // A pass kept all seven tiles.
                    let mut passed = v.clone();
                    passed.last = Some(LastMove::new(v.board, v.unseen, obs.bag_size, Seen::Pass).unwrap());
                    let w = RackWeights::of(&lex, &klv, &passed, mode, None, far(), 4);
                    assert!(w.basis() == Basis::Belief && !w.is_uniform());
                    // An exchange is legal, and read, from bag seven on.
                    if obs.bag_size >= 7 {
                        passed.last = Some(LastMove::new(v.board, v.unseen, obs.bag_size, Seen::Exchange(3)).unwrap());
                        assert!(!RackWeights::of(&lex, &klv, &passed, mode, None, far(), 4).is_uniform());
                    }
                }
                let action = crate::player::static_choice(&lex, &klv, &v).action.try_into().unwrap();
                game.play(action, |w| lex.contains_word(w)).unwrap();
            }
        }
        assert!(bags.len() >= 11 && phonies >= 3, "{bags:?} {phonies}");
        assert!(exact_at.iter().any(|&b| b > 7) && exact_at.iter().any(|&b| b <= 7), "{exact_at:?}");
    }
}
