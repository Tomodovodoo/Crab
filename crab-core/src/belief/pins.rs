//! What an analyst knows of the opponent's rack, applied to every rack model.
//!
//! The opponent kept `k` tiles L from before their last move and drew `d`
//! from the bag. U is the unseen pool. The analyst may pin three multisets
//! of physical tiles: K, known to be among the kept tiles; D, known to be
//! among the drawn ones; and A, known to be on the rack from either source.
//!
//! With U' = U - K - D, the other kept tiles L' come from U' with weight
//! prod C(U'_t, L'_t) * Psi(K + L'), where Psi is 1 for the uniform model,
//! exp(sum theta) for RackNet and the move likelihood for the Bayesian
//! model. The other d - |D| drawn tiles come uniformly from what the bag
//! held without them: U' - L' (the Bayesian model keeps an exchange's hidden
//! discards out of it). A known tile is kept or drawn: each split
//! A = A_K + A_D is the pin pair (K + A_K, D + A_D), weighted by its exact
//! probability, which is the ways to choose which physical copies of A were
//! kept, times the pinned law's normalizer, times the chance that the drawn
//! pins were all among the tiles drawn.
//!
//! Every model keeps the same uniform share as without pins, and that share
//! is pinned too: the pinned tiles plus a uniform draw of the rest.
use super::{
    Belief, LastMove, RackBelief, ROOT_HYPOTHESES, Seen, Settings, UNIFORM_SHARE, count, infer_pinned, informative,
    physical_probability, racknet,
    single::{binomial, leaves, minus, plus},
    PinPair,
};
use crate::{Rack, klv::Klv, movegen::Kwg, player::{Rng, View}};
use std::time::Instant;

const LETTERS: &[u8; 27] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ?";

fn text(rack: &Rack) -> String {
    rack.iter().enumerate().flat_map(|(t, &n)| std::iter::repeat_n(char::from(LETTERS[t]), n.into())).collect()
}

/// Tiles known to be on the opponent's rack.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pins {
    /// Kept from before their last move.
    pub kept: Rack,
    /// Drawn after their last move.
    pub drawn: Rack,
    /// On the rack, kept or drawn.
    pub known: Rack,
}

impl Pins {
    pub fn is_empty(&self) -> bool {
        count(&self.total()) == 0
    }

    pub fn total(&self) -> Rack {
        plus(&plus(&self.kept, &self.drawn), &self.known)
    }
}

/// How the opponent's rack was made: tiles kept through their last move,
/// and tiles drawn after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub kept: usize,
    pub drawn: usize,
}

impl Shape {
    /// The shape a last move fixes while the bag still holds tiles.
    pub fn of(last: &LastMove) -> Self {
        let parted = match &last.seen {
            Seen::Place(_, used) => count(used),
            Seen::Exchange(n) => usize::from(*n),
            Seen::Pass => 0,
        };
        Self { kept: 7 - parted, drawn: last.draws() }
    }
}

/// Why the pins cannot hold: not all unseen, or more kept, drawn or in all
/// than the opponent's rack has. `shape` gives the most tiles the last move
/// lets the opponent have kept and drawn (exact while the bag holds tiles,
/// bounds once it is empty); with none (no last move), kept and drawn pins
/// are bounded only by the rack, as is the total always.
pub fn check(pins: &Pins, unseen: &Rack, rack: usize, shape: Option<Shape>) -> Result<(), String> {
    let all = pins.total();
    if minus(unseen, &all).is_none() {
        return Err(format!("the pinned tiles {} are not all unseen (unseen: {})", text(&all), text(unseen)));
    }
    if let Some(s) = shape {
        let (k, d) = (count(&pins.kept), count(&pins.drawn));
        if k > s.kept {
            return Err(format!("{k} kept tiles pinned ({}), but the opponent kept at most {} through their last move", text(&pins.kept), s.kept));
        }
        if d > s.drawn {
            return Err(format!("{d} drawn tiles pinned ({}), but the opponent drew at most {} after their last move", text(&pins.drawn), s.drawn));
        }
    }
    let n = count(&all);
    let size = shape.map_or(rack, |s| (s.kept + s.drawn).min(rack));
    if n > size {
        return Err(format!("{n} tiles pinned ({}), but the opponent holds {size}", text(&all)));
    }
    Ok(())
}

/// A rack model with an exact density over kept leaves that can propose the
/// other kept tiles given kept pins natively (RackNet V2's decoder). The
/// shared interface of pins, SNIS and RackNet V2, re-exported as
/// `belief::LeaveModel`. Racks are `[u8; 27]` tile counts (A..Z, then the
/// blank); a leave is the tiles kept through the last move.
pub trait LeaveModel: Send + Sync {
    /// k: the tiles kept through the last move.
    fn kept_size(&self) -> usize;
    /// U: the pool the kept tiles came from.
    fn pool(&self) -> &Rack;
    /// ln P(L) for a whole kept leave under the unpinned model, a multiset
    /// probability (its physical copies counted, as a DP law's are).
    fn log_p(&self, leave: &Rack) -> f64;
    /// `log_p` of many whole leaves at once, for the exact split sums.
    /// RackNet V2 answers with `Law::log_q_many`, caching decoder steps by
    /// canonical prefix.
    fn log_p_many(&self, leaves: &[Rack]) -> Vec<f64> {
        leaves.iter().map(|l| self.log_p(l)).collect()
    }
    /// One draw of the other kept tiles, `(L', ln q(L' | kept, avoid))`.
    ///
    /// - L' is a multiset of exactly `kept_size() - |kept|` tiles inside
    ///   `pool() - kept - avoid`: `kept` is already in the leave, and no
    ///   tile of `avoid` (the drawn pins) is used. L' alone, without `kept`.
    /// - ln q is the finite log density `log_q_rest(kept, avoid, L')` of the
    ///   draw, normalized over every L' of the split.
    /// - It always returns a draw; there is no `None`. The callers pass
    ///   only pins that `pins::check` accepted, which leaves
    ///   `pool() - kept - avoid` at least `kept_size() - |kept|` tiles, so
    ///   some L' exists. A model whose proposal gives that whole support no
    ///   mass breaks the contract and may panic.
    /// - It consumes `rng` only; the same stream gives the same draw.
    fn sample_rest(&self, kept: &Rack, avoid: &Rack, rng: &mut Rng) -> (Rack, f64);
    /// ln q(L' | kept, avoid): the density `sample_rest` draws from,
    /// normalized within the split; -inf off its support.
    fn log_q_rest(&self, kept: &Rack, avoid: &Rack, rest: &Rack) -> f64;
    /// Leaves of one split this model sums exactly; past it the split's
    /// mass is estimated from `MASS_SAMPLES` proposal draws. RackNet V2
    /// answers `multiset::EXACT_SPLIT`.
    fn exact_split(&self) -> u64 {
        EXACT_SPLIT
    }
    /// ln of L''s target mass within the split (kept, avoid), unnormalized
    /// across splits: its sum over L' is the split's mass, the model's
    /// probability that the `kept` physical tiles were kept and the `avoid`
    /// ones were not. The pinned law of L' is this mass, normalized.
    ///
    /// The default reads the model's joint, counting physical copies:
    /// ln P(K + L') + ln C(U', L') - ln C(U, K + L'). It is right for any
    /// model whose `log_p` is a normalized law over leaves, RackNet V1's DP
    /// and V2 included: split masses come from
    /// the joint, never from `log_q_rest`, which sums to one in every split.
    /// Override it only for a model that has the pinned event's mass some
    /// other way. Every value must be finite, or -inf for no mass: a split
    /// where a NaN or +inf is seen keeps only its prior mass and a uniform
    /// target (an estimated split sees only the leaves it draws).
    fn log_mass_rest(&self, kept: &Rack, avoid: &Rack, rest: &Rack) -> f64 {
        self.log_mass_rest_many(kept, avoid, std::slice::from_ref(rest))[0]
    }
    /// `log_mass_rest` of many L' in one split, through `log_p_many`. A
    /// model that overrides one of the two overrides both.
    fn log_mass_rest_many(&self, kept: &Rack, avoid: &Rack, rests: &[Rack]) -> Vec<f64> {
        let Some(pool) = minus(self.pool(), kept).and_then(|p| minus(&p, avoid)) else { return vec![f64::NEG_INFINITY; rests.len()] };
        let fulls: Vec<Rack> = rests.iter().map(|l| plus(kept, l)).collect();
        self.log_p_many(&fulls)
            .into_iter()
            .zip(rests.iter().zip(&fulls))
            // A leave the split's pool cannot hold has no mass.
            .map(|(log_p, (l, full))| match minus(&pool, l) {
                Some(_) => log_p + super::ways(&pool, l).ln() - super::ways(self.pool(), full).ln(),
                None => f64::NEG_INFINITY,
            })
            .collect()
    }
}

/// Leaves a split's mass is summed over exactly; past it, an importance
/// estimate from `MASS_SAMPLES` proposal draws.
pub const EXACT_SPLIT: u64 = 20_000;
pub const MASS_SAMPLES: usize = 32;
/// Redraws of an estimate that came out zero or not finite.
pub const MASS_RETRIES: u32 = 3;

/// The pinned law of L' within a split: exactly enumerated, or the
/// model's proposal with an estimated normalizer.
enum Rest {
    /// Every L' with its cumulative target mass (normalized), and each
    /// one's own mass.
    Exact(Vec<(f64, Rack)>, std::collections::HashMap<Rack, f64>),
    /// ln Z, estimated: draws come from the proposal, the model's own
    /// conditional (`sample_rest`), which for a learned conditional such as
    /// RackNet V2's is not the exact conditional of its joint `log_p`.
    /// Without SNIS the split's law is that learned conditional; SNIS,
    /// weighting by `Traced::target / Traced::q_mix`, corrects it.
    Estimated(f64),
    /// A fallback for a split whose model estimate failed: L' is drawn
    /// uniformly (hypergeometric) from U', with ln Z estimated from many
    /// such draws (`model`: the target is still the model's mass), or, as
    /// a last resort, the split's prior mass with a uniform target.
    Uniform { log_z: f64, model: bool },
}

/// Leaves an estimated split's fallback still sums exactly.
pub const FALLBACK_EXACT: u64 = 200_000;
/// Uniform draws of the fallback estimate.
pub const FALLBACK_SAMPLES: usize = 4096;

/// A model log mass the deal can use: finite, or -inf for no mass.
fn usable(log_m: f64) -> bool {
    log_m.is_finite() || log_m == f64::NEG_INFINITY
}

/// The uniform (hypergeometric) density of L' over U'.
fn hypergeometric(pool: &Rack, rest: &Rack) -> f64 {
    match minus(pool, rest) {
        Some(_) => super::ways(pool, rest) / binomial(count(pool), count(rest)),
        None => 0.,
    }
}

/// One way the known tiles split between kept and drawn, with its law.
enum Split {
    /// A LeaveModel: kept and avoided pins, U' and the law of L'.
    Model { fixed: Rack, kept: Rack, avoid: Rack, pool: Rack, model: std::sync::Arc<dyn LeaveModel>, draws: usize, rest: Rest, unif: usize },
    /// RackNet: the other kept tiles' exact pinned law over U', and the
    /// pins it holds.
    Law { fixed: Rack, law: racknet::Law, draws: usize, unif: usize },
    /// Bayesian: weighted leaves (pins included) with their refill pools.
    Belief(Belief),
}

/// The opponent's rack given pins, for one root.
pub struct PinnedRack {
    /// Every pinned tile, the unseen tiles left beside them, and the rack
    /// size: the uniform deal.
    fixed: Rack,
    rest: Vec<u8>,
    rest_rack: Rack,
    size: usize,
    /// The model's splits with cumulative weights; empty when the model
    /// reads nothing (uniform, or no informative last move).
    splits: Vec<(f64, Split)>,
    /// Some split mass was estimated, not summed: without SNIS the deal is
    /// approximate.
    approximate: bool,
    /// Every split under the physical uniform pinned law, with cumulative
    /// exact masses: the joint space (split, L') of `Traced::joint`.
    unif: Vec<UniformSplit>,
}

/// One split under the uniform pinned law: L' is a hypergeometric draw of
/// `size` tiles from `pool` (U'), then `draws` refill tiles from the rest.
struct UniformSplit {
    cumulative: f64,
    kept: Rack,
    avoid: Rack,
    pool: Rack,
    size: usize,
    draws: usize,
}

/// A traced world's draw in the joint space of (split, L'), for SNIS with a
/// leave likelihood Psi: W = exp(log_prior_joint - log_q_joint) * Psi(leave).
/// The refill given (split, L') is uniform under both laws and cancels.
#[derive(Clone, Copy, Debug)]
pub struct Joint {
    /// K_split + L': the kept leave actually sampled.
    pub leave: Rack,
    /// ln[(1 - e) P_model(split) q_rest(L' | split) + e P_unif(split, L')],
    /// e = UNIFORM_SHARE: the sampler's density of (split, L'), with the
    /// model's split masses as used (estimated ones included).
    pub log_q_joint: f64,
    /// ln P_unif(split, L'): the physical uniform pinned law, exact split
    /// masses and a hypergeometric L'.
    pub log_prior_joint: f64,
}

/// One traced world: the rack and the densities SNIS folds into its
/// proposal mixture.
#[derive(Clone, Copy, Debug)]
pub struct Traced {
    pub rack: Rack,
    /// The chosen component's probability: the uniform share, or the
    /// model share times the chosen split's (possibly estimated) mass.
    pub split_probability: f64,
    /// The sampler's density of this rack, over every component and split:
    /// `PinnedRack::probability`.
    pub q_mix: f64,
    /// The pinned model posterior's density of this rack, without the
    /// uniform share: `PinnedRack::target_probability`, exact up to one
    /// constant when split masses were estimated.
    pub target: f64,
    /// This world's deal is not exact without SNIS: its split sampled the
    /// model's own conditional, or some split's mass was estimated, which
    /// skews which split is chosen. False for a uniform or table sample
    /// when every mass was summed.
    pub approximate: bool,
    /// The draw in the joint space of (split, L'); `None` when the deal has
    /// no such space (no model, or Bayesian particle splits).
    pub joint: Option<Joint>,
}

/// Every split of `known` into a kept part, with the ways to choose which
/// physical copies are kept.
fn splits(known: &Rack) -> Vec<(Rack, f64)> {
    let mut out = vec![([0u8; 27], 1.)];
    for t in 0..27 {
        if known[t] == 0 {
            continue;
        }
        out = out
            .into_iter()
            .flat_map(|(r, w)| {
                (0..=known[t]).map(move |j| {
                    let mut r = r;
                    r[t] = j;
                    (r, w * binomial(known[t].into(), j.into()))
                })
            })
            .collect();
    }
    out
}

/// The pin pairs (kept, drawn) of every split of the known tiles that fits
/// the shape, with its count of physical choices.
pub(crate) fn ways(pins: &Pins, shape: Shape) -> Vec<(Rack, Rack, f64)> {
    splits(&pins.known)
        .into_iter()
        .filter_map(|(a_kept, w)| {
            let kept = plus(&pins.kept, &a_kept);
            let drawn = plus(&pins.drawn, &minus(&pins.known, &a_kept).unwrap());
            (count(&kept) <= shape.kept && count(&drawn) <= shape.drawn).then_some((kept, drawn, w))
        })
        .collect()
}

/// Probability that `m` given physical tiles are all among `d` drawn from a
/// bag of `bag`.
fn all_drawn(m: usize, d: usize, bag: usize) -> f64 {
    if m > d {
        return 0.;
    }
    (0..m).map(|i| (d - i) as f64 / (bag - i) as f64).product()
}

impl PinnedRack {
    /// The pinned rack under `mode`. `pins` must pass `check` against the
    /// view. Inference shares `deadline` as the unpinned root does.
    pub fn prepare(lex: &Kwg, klv: &Klv, v: &View, mode: RackBelief, pins: &Pins, seed: u64, deadline: Instant) -> Self {
        Self::prepare_with(lex, klv, v, mode, pins, seed, deadline, ROOT_HYPOTHESES)
    }

    /// `prepare` with the Bayesian model's rack limit, shared by the splits.
    #[allow(clippy::too_many_arguments)]
    fn prepare_with(lex: &Kwg, klv: &Klv, v: &View, mode: RackBelief, pins: &Pins, seed: u64, deadline: Instant, max_racks: usize) -> Self {
        let mut me = Self::uniform_only(&v.unseen, v.opponent_rack_size, pins);
        // SNIS over pins needs this sampler's joint (split, L') densities;
        // until then a weighted mode deals its unweighted counterpart here:
        // the exact pinned Bayesian law, or the bare proposal.
        let mode = match mode {
            RackBelief::BayesianSnis(t) => RackBelief::Bayesian(t),
            RackBelief::SnisUnit => RackBelief::RackNet,
            other => other,
        };
        let Some(last) = informative(v, mode) else { return me };
        let shape = Shape::of(last);
        let ways = ways(pins, shape);
        match mode {
            RackBelief::Uniform => return me,
            RackBelief::BayesianSnis(_) | RackBelief::SnisUnit => unreachable!("mapped to unweighted modes above"),
            RackBelief::RackNet => {
                let spread = v.scores[1] - v.scores[0] - racknet::points(last);
                match super::racknet_choice(lex, klv) {
                    super::multiset::Choice::V2 => {
                        let law = super::multiset::Law::predict(lex, klv, last, spread, None).expect("matching V2 weights");
                        me.add_model(std::sync::Arc::new(law), shape, ways, seed);
                    }
                    super::multiset::Choice::V1 => me.add_law(&racknet::Law::predict(lex, klv, last, spread), shape, ways),
                    super::multiset::Choice::Uniform => {}
                }
            }
            RackBelief::Bayesian(temperature) => {
                let mut settings = Settings::default();
                settings.policy.temperature = temperature;
                settings.max_racks = (max_racks / ways.len().max(1)).max(256);
                let now = Instant::now();
                let span = deadline.saturating_duration_since(now).mul_f32(settings.share);
                // The bag the drawn tiles came from: the pool without the
                // whole rack before the move.
                let bag = count(&last.unseen) - 7;
                let n = ways.len();
                let mut total = 0.;
                for (i, (kept, drawn, w)) in ways.into_iter().enumerate() {
                    let until = now + span.mul_f64((i + 1) as f64 / n as f64);
                    let pins = PinPair { kept: &kept, drawn: &drawn };
                    let split_seed = seed ^ (i as u64).wrapping_mul(0x9e3779b97f4a7c15);
                    let (belief, evidence) = infer_pinned(lex, klv, last, &settings, until, split_seed, pins);
                    let weight = w * evidence * all_drawn(count(&drawn), shape.drawn, bag);
                    if belief.effective > 0. && weight > 0. && weight.is_finite() {
                        total += weight;
                        me.splits.push((total, Split::Belief(belief)));
                    }
                }
            }
        }
        me
    }

    /// The pinned tiles and a uniform deal of the rest of a rack of `size`.
    pub fn uniform_only(unseen: &Rack, size: usize, pins: &Pins) -> Self {
        let fixed = pins.total();
        let rest_rack = minus(unseen, &fixed).expect("checked pins are unseen");
        // In tile order, as the known-tiles deal has always been drawn.
        let rest = rest_rack.iter().enumerate().flat_map(|(t, &n)| std::iter::repeat_n(t as u8, n.into())).collect();
        Self { fixed, rest, rest_rack, size, splits: Vec::new(), approximate: false, unif: Vec::new() }
    }

    /// The uniform pinned law's splits over `u` with `k` kept: each the
    /// physical split count, C(|U'|, k') / C(|U|, k), and the drawn pins'
    /// chance. Returns each way's index among them.
    fn set_uniform(&mut self, u: &Rack, k: usize, shape: Shape, ways: &[(Rack, Rack, f64)]) -> Vec<Option<usize>> {
        self.unif.clear();
        let bag = count(u) - k;
        let mut total = 0.;
        ways.iter()
            .map(|(kept, avoid, w)| {
                let pool = minus(u, kept).and_then(|p| minus(&p, avoid))?;
                let size = k.checked_sub(count(kept))?;
                let mass = w * binomial(count(&pool), size) / binomial(count(u), k) * all_drawn(count(avoid), shape.drawn, bag);
                (mass > 0.).then(|| {
                    total += mass;
                    self.unif.push(UniformSplit { cumulative: total, kept: *kept, avoid: *avoid, pool, size, draws: shape.drawn - count(avoid) });
                    self.unif.len() - 1
                })
            })
            .collect()
    }

    /// RackNet's splits: each pinned DP law, weighted by its exact
    /// normalizer ratio.
    pub fn add_law(&mut self, law: &racknet::Law, shape: Shape, ways: Vec<(Rack, Rack, f64)>) {
        // The model's bag: the pool without the kept tiles.
        let bag = count(law.pool()) - law.kept_size();
        let index = self.set_uniform(law.pool(), law.kept_size(), shape, &ways);
        let mut total = 0.;
        for (i, (kept, drawn, w)) in ways.into_iter().enumerate() {
            let Some(unif) = index[i] else { continue };
            let Some((pinned, ratio)) = law.pinned(&kept, &drawn) else { continue };
            let weight = w * ratio * all_drawn(count(&drawn), shape.drawn, bag);
            if !weight.is_finite() {
                self.approximate = true;
            } else if weight > 0. {
                total += weight;
                let draws = shape.drawn - count(&drawn);
                self.splits.push((total, Split::Law { fixed: plus(&kept, &drawn), law: pinned, draws, unif }));
            }
        }
        self.no_model_left();
    }

    /// A LeaveModel's splits, each weighted by its mass, the sum over L' of
    /// `log_mass_rest` (exponentiated). A split whose support is summed
    /// samples L' from the exact table, the joint's own conditional; past
    /// the limit it samples the model's conditional (see `Rest`). Exact up to
    /// the model's `exact_split` leaves, else estimated from `MASS_SAMPLES` draws.
    pub fn add_model(&mut self, model: std::sync::Arc<dyn LeaveModel>, shape: Shape, ways: Vec<(Rack, Rack, f64)>, seed: u64) {
        let exact = model.exact_split();
        self.add_model_with(model, shape, ways, seed, exact, FALLBACK_EXACT)
    }

    /// One split summed exactly: its mass (zero when the model gives it
    /// none) and its table.
    fn summed(model: &dyn LeaveModel, kept: &Rack, avoid: &Rack, pool: &Rack, k: usize) -> (f64, Rest) {
        let mut cumulative = 0.;
        let all = leaves(pool, k);
        let masses = model.log_mass_rest_many(kept, avoid, &all);
        // A mass that is not a number, or +inf, makes the whole sum unusable.
        if !masses.iter().all(|&m| usable(m)) {
            return (f64::NAN, Rest::Exact(Vec::new(), Default::default()));
        }
        let table: Vec<_> = all
            .into_iter()
            .zip(masses)
            .filter_map(|(l, log_m)| {
                let m = log_m.exp();
                (m > 0.).then(|| {
                    cumulative += m;
                    (cumulative, l)
                })
            })
            .collect();
        let mass = cumulative;
        let mut previous = 0.;
        let each = table.iter().map(|&(c, l)| { let m = (c - previous) / mass; previous = c; (l, m) }).collect();
        (mass, Rest::Exact(table.into_iter().map(|(c, l)| (c / mass, l)).collect(), each))
    }

    /// A split whose model estimate failed, kept in the support: summed
    /// when small enough, else estimated from uniform draws of L', else
    /// given its prior mass (the uniform pinned law's) with a uniform
    /// target. Never dropped while its prior mass is positive.
    #[allow(clippy::too_many_arguments)]
    fn fallback(model: &dyn LeaveModel, kept: &Rack, avoid: &Rack, pool: &Rack, k: usize, u: &Rack, rng: &mut Rng, fallback_exact: u64) -> (f64, Rest) {
        if super::single::distinct(pool, k) <= fallback_exact {
            let (mass, rest) = Self::summed(model, kept, avoid, pool, k);
            // Zero is exact: the model gives the split no mass.
            if mass.is_finite() {
                return (mass, rest);
            }
        } else {
            let draws: Vec<Rack> = (0..FALLBACK_SAMPLES).map(|_| super::single::draw(pool, k, rng)).collect();
            let masses = model.log_mass_rest_many(kept, avoid, &draws);
            // A model mass that is not finite (or -inf) anywhere it was
            // read keeps no model target.
            if masses.iter().all(|&m| usable(m)) {
                let mass = masses.into_iter().zip(&draws).map(|(log_m, l)| log_m.exp() / hypergeometric(pool, l)).sum::<f64>()
                    / FALLBACK_SAMPLES as f64;
                if mass > 0. && mass.is_finite() {
                    return (mass, Rest::Uniform { log_z: mass.ln(), model: true });
                }
            }
        }
        Self::prior(model, pool, k, u)
    }

    /// The last fallback: the split's mass under the uniform pinned law,
    /// C(|U'|, k') / C(|U|, k), with a uniform target, for a split whose
    /// model mass is unusable.
    fn prior(model: &dyn LeaveModel, pool: &Rack, k: usize, u: &Rack) -> (f64, Rest) {
        let prior = binomial(count(pool), k) / binomial(count(u), model.kept_size());
        (prior, Rest::Uniform { log_z: prior.ln(), model: false })
    }

    #[allow(clippy::too_many_arguments)]
    fn add_model_with(&mut self, model: std::sync::Arc<dyn LeaveModel>, shape: Shape, ways: Vec<(Rack, Rack, f64)>, seed: u64, exact: u64, fallback_exact: u64) {
        let u = *model.pool();
        let bag = count(&u) - model.kept_size();
        let index = self.set_uniform(&u, model.kept_size(), shape, &ways);
        let mut total = self.splits.last().map_or(0., |s| s.0);
        for (i, (kept, avoid, w)) in ways.into_iter().enumerate() {
            let Some(unif) = index[i] else { continue };
            let (Some(pool), Some(k)) = (minus(&u, &kept).and_then(|p| minus(&p, &avoid)), model.kept_size().checked_sub(count(&kept))) else { continue };
            let mut rng = Rng::new(seed ^ 0x2545f4914f6cdd1d ^ (i as u64).wrapping_mul(0x9e3779b97f4a7c15));
            let (mass, rest) = if super::single::distinct(&pool, k) <= exact {
                match Self::summed(model.as_ref(), &kept, &avoid, &pool, k) {
                    (mass, rest) if mass.is_finite() => (mass, rest),
                    // A mass that is NaN or overflows somewhere in the sum:
                    // the model is unusable here, so the split keeps its
                    // prior mass and a uniform target.
                    _ => {
                        self.approximate = true;
                        Self::prior(model.as_ref(), &pool, k, &u)
                    }
                }
            } else {
                self.approximate = true;
                // An estimate that is zero or not finite is drawn again,
                // with twice the draws, up to `MASS_RETRIES` times; then the
                // split falls back (`fallback`), never out of the support.
                let mut mass = f64::NAN;
                for attempt in 0..=MASS_RETRIES {
                    let draws_now = MASS_SAMPLES << attempt;
                    let (draws, log_q): (Vec<Rack>, Vec<f64>) = (0..draws_now).map(|_| model.sample_rest(&kept, &avoid, &mut rng)).unzip();
                    let masses = model.log_mass_rest_many(&kept, &avoid, &draws);
                    if !masses.iter().all(|&m| usable(m)) {
                        // An unusable model mass: no retry repairs it.
                        mass = f64::NAN;
                        break;
                    }
                    mass = masses.into_iter().zip(log_q).map(|(log_m, log_q)| (log_m - log_q).exp()).sum::<f64>() / draws_now as f64;
                    if mass > 0. && mass.is_finite() {
                        break;
                    }
                }
                if mass > 0. && mass.is_finite() {
                    (mass, Rest::Estimated(mass.ln()))
                } else {
                    Self::fallback(model.as_ref(), &kept, &avoid, &pool, k, &u, &mut rng, fallback_exact)
                }
            };
            let weight = w * mass * all_drawn(count(&avoid), shape.drawn, bag);
            if !weight.is_finite() {
                // Not a mass the deal can use: left out, and flagged.
                self.approximate = true;
            } else if weight > 0. {
                total += weight;
                let draws = shape.drawn - count(&avoid);
                self.splits.push((total, Split::Model { fixed: plus(&kept, &avoid), kept, avoid, pool, model: model.clone(), draws, rest, unif }));
            }
        }
        self.no_model_left();
    }

    /// Every split left out (no mass, or none the deal could use): the deal
    /// is the uniform pinned law, not the model's, and says so.
    fn no_model_left(&mut self) {
        if self.splits.is_empty() && !self.unif.is_empty() {
            self.approximate = true;
        }
    }

    /// Some split mass was estimated: the deal is exact only once SNIS
    /// reweights it with `sample_traced`'s densities.
    pub fn approximate(&self) -> bool {
        self.approximate
    }

    /// The RackNet shape a last move gives, and every split of the pins
    /// that fits it: what `add_law` takes.
    pub fn law_splits(last: &LastMove, pins: &Pins) -> (Shape, Vec<(Rack, Rack, f64)>) {
        let shape = Shape::of(last);
        (shape, ways(pins, shape))
    }

    /// Whether a rack model shapes the deal, beyond the pinned tiles.
    pub fn informed(&self) -> bool {
        !self.splits.is_empty()
    }

    /// The pinned tiles and a uniform draw of the rest.
    fn uniform(&self, rng: &mut Rng) -> Rack {
        let mut pool = self.rest.clone();
        let mut rack = self.fixed;
        for i in 0..self.size.saturating_sub(count(&self.fixed)).min(pool.len()) {
            let j = i + rng.below(pool.len() - i);
            pool.swap(i, j);
            rack[usize::from(pool[i])] += 1;
        }
        rack
    }

    /// One world's opponent rack. With a model's splits (RackNet or a
    /// LeaveModel) it is drawn in the joint space of (split, L') exactly as
    /// `sample_traced` draws it, from the same random numbers, so the traced
    /// and untraced paths deal the same worlds. Otherwise: the pinned tiles
    /// and a uniform deal of the rest (as known CGP tiles have always been
    /// dealt), or the Bayesian particles behind the uniform share.
    pub fn sample(&self, rng: &mut Rng) -> Rack {
        if self.joint_space() {
            return self.draw_joint(rng).3;
        }
        let Some(&(total, _)) = self.splits.last() else { return self.uniform(rng) };
        if (rng.next() >> 11) as f64 / ((1u64 << 53) as f64) < UNIFORM_SHARE {
            return self.uniform(rng);
        }
        let target = (rng.next() >> 11) as f64 / ((1u64 << 53) as f64) * total;
        let at = self.splits.partition_point(|s| s.0 <= target).min(self.splits.len() - 1);
        match &self.splits[at].1 {
            Split::Belief(b) => b.sample(rng).expect("positive posterior mass"),
            // Model splits always have the joint space.
            Split::Law { .. } | Split::Model { .. } => unreachable!("model splits are drawn in the joint space"),
        }
    }

    /// The deal has a joint space of (split, L'): model splits, which
    /// always come with the uniform pinned law's splits, and no particles.
    fn joint_space(&self) -> bool {
        !self.unif.is_empty() && self.splits.iter().all(|s| !matches!(s.1, Split::Belief(_)))
    }

    /// `sample`, with the densities SNIS needs: the chosen component's
    /// probability, and the sampler's and the target's densities of the
    /// rack over every component. Its rack is `sample`'s, from the same
    /// random numbers.
    pub fn sample_traced(&self, rng: &mut Rng) -> Traced {
        if self.joint_space() { self.traced_joint(rng) } else { self.traced_rack(rng) }
    }

    /// The draw in the joint space: the uniform share or a model split
    /// (with every model split left out, the uniform pinned law alone),
    /// then L', then the refill. Returns the uniform split's index, L', the
    /// model split chosen (`None` for the uniform share) and the rack.
    fn draw_joint(&self, rng: &mut Rng) -> (usize, Rack, Option<usize>, Rack) {
        let unit = |rng: &mut Rng| (rng.next() >> 11) as f64 / ((1u64 << 53) as f64);
        let share = self.model_share();
        let total = self.splits.last().map_or(0., |s| s.0);
        let unif_total = self.unif.last().unwrap().cumulative;
        let (i, rest, at) = if share == 0. || unit(rng) < UNIFORM_SHARE {
            let x = unit(rng) * unif_total;
            let i = self.unif.partition_point(|s| s.cumulative <= x).min(self.unif.len() - 1);
            (i, super::single::draw(&self.unif[i].pool, self.unif[i].size, rng), None)
        } else {
            let x = unit(rng) * total;
            let at = self.splits.partition_point(|s| s.0 <= x).min(self.splits.len() - 1);
            let (i, l) = match &self.splits[at].1 {
                Split::Law { law, unif, .. } => (*unif, law.sample_kept(rng)),
                Split::Model { kept, avoid, pool, model, rest, unif, .. } => (*unif, match rest {
                    Rest::Exact(table, _) => {
                        let u = unit(rng);
                        table[table.partition_point(|e| e.0 <= u).min(table.len() - 1)].1
                    }
                    Rest::Estimated(_) => model.sample_rest(kept, avoid, rng).0,
                    Rest::Uniform { .. } => super::single::draw(pool, model.kept_size() - count(kept), rng),
                }),
                Split::Belief(_) => unreachable!("no joint space with particle splits"),
            };
            (i, l, Some(at))
        };
        let us = &self.unif[i];
        let mut rack = plus(&plus(&us.kept, &us.avoid), &rest);
        let mut left = minus(&us.pool, &rest).unwrap();
        for _ in 0..us.draws {
            let mut j = rng.below(count(&left));
            let t = (0..27).find(|&t| if j < usize::from(left[t]) { true } else { j -= usize::from(left[t]); false }).unwrap();
            left[t] -= 1;
            rack[t] += 1;
        }
        (i, rest, at, rack)
    }

    /// `draw_joint` with its trace.
    fn traced_joint(&self, rng: &mut Rng) -> Traced {
        let (i, rest, at, rack) = self.draw_joint(rng);
        let share = self.model_share();
        let total = self.splits.last().map_or(0., |s| s.0);
        let unif_total = self.unif.last().unwrap().cumulative;
        let us = &self.unif[i];
        let (q, prior) = self.joint_density(i, &rest);
        let previous_unif = if i == 0 { 0. } else { self.unif[i - 1].cumulative };
        let (split_probability, approximate) = match at {
            None => ((1. - share) * (us.cumulative - previous_unif) / unif_total, self.approximate),
            Some(at) => {
                let previous = if at == 0 { 0. } else { self.splits[at - 1].0 };
                let native = matches!(&self.splits[at].1, Split::Model { rest: Rest::Estimated(_) | Rest::Uniform { .. }, .. });
                (share * (self.splits[at].0 - previous) / total, native || self.approximate)
            }
        };
        Traced {
            rack,
            split_probability,
            q_mix: self.probability(&rack),
            target: self.target_probability(&rack),
            approximate,
            joint: Some(Joint { leave: plus(&us.kept, &rest), log_q_joint: q.ln(), log_prior_joint: prior.ln() }),
        }
    }

    /// The sampler's and the uniform pinned law's densities of (split i, L').
    fn joint_density(&self, i: usize, rest: &Rack) -> (f64, f64) {
        let us = &self.unif[i];
        let previous_unif = if i == 0 { 0. } else { self.unif[i - 1].cumulative };
        let prior = (us.cumulative - previous_unif) / self.unif.last().unwrap().cumulative
            * super::ways(&us.pool, rest) / binomial(count(&us.pool), us.size);
        let total = self.splits.last().map_or(0., |s| s.0);
        let mut previous = 0.;
        let mut model = 0.;
        for (cumulative, split) in &self.splits {
            let w = (cumulative - previous) / total;
            previous = *cumulative;
            model += match split {
                Split::Law { law, unif, .. } if *unif == i => w * law.probability(rest),
                Split::Model { kept, avoid, pool, model, rest: law, unif, .. } if *unif == i => w * match law {
                    Rest::Exact(_, each) => each.get(rest).copied().unwrap_or(0.),
                    Rest::Estimated(_) => model.log_q_rest(kept, avoid, rest).exp(),
                    Rest::Uniform { .. } => hypergeometric(pool, rest),
                },
                _ => 0.,
            };
        }
        let share = self.model_share();
        (share * model + (1. - share) * prior, prior)
    }

    /// The sampler's model share: 1 - UNIFORM_SHARE, or none when no model
    /// split is left.
    fn model_share(&self) -> f64 {
        if self.splits.is_empty() { 0. } else { 1. - UNIFORM_SHARE }
    }

    /// `sample` with the rack-level densities only.
    fn traced_rack(&self, rng: &mut Rng) -> Traced {
        let before = rng.clone();
        let rack = self.sample(rng);
        // Which component `sample` chose, replayed on a copy of the stream.
        let mut replay = before;
        let (split_probability, approximate) = match self.splits.last() {
            None => (1., self.approximate),
            Some(&(total, _)) => {
                if (replay.next() >> 11) as f64 / ((1u64 << 53) as f64) < UNIFORM_SHARE {
                    // Estimated masses skew the split choice whatever the
                    // component, so the flag is the root's.
                    (UNIFORM_SHARE, self.approximate)
                } else {
                    let target = (replay.next() >> 11) as f64 / ((1u64 << 53) as f64) * total;
                    let at = self.splits.partition_point(|s| s.0 <= target).min(self.splits.len() - 1);
                    let previous = if at == 0 { 0. } else { self.splits[at - 1].0 };
                    // A table sample is exact; a native-conditional one is not.
                    let native = matches!(&self.splits[at].1, Split::Model { rest: Rest::Estimated(_) | Rest::Uniform { .. }, .. });
                    ((1. - UNIFORM_SHARE) * (self.splits[at].0 - previous) / total, native || self.approximate)
                }
            }
        };
        Traced { rack, split_probability, q_mix: self.probability(&rack), target: self.target_probability(&rack), approximate, joint: None }
    }


    fn split_mixture(&self, rack: &Rack, proposal: bool) -> Option<f64> {
        let &(total, _) = self.splits.last()?;
        let mut sum = 0.;
        let mut previous = 0.;
        for (cumulative, split) in &self.splits {
            let w = (cumulative - previous) / total;
            previous = *cumulative;
            sum += w * match split {
                Split::Model { .. } => model_rack(split, rack, proposal),
                _ => self.split_probability_of(split, rack),
            };
        }
        Some(sum)
    }

    /// The exact chance that `sample` deals `rack`: the sampler's density,
    /// over the uniform share and every model split as sampled (an
    /// estimated split draws from the model's own conditional).
    pub fn probability(&self, rack: &Rack) -> f64 {
        let uniform = self.uniform_probability(rack);
        match self.model_probability(rack) {
            None => uniform,
            Some(model) => (1. - UNIFORM_SHARE) * model + UNIFORM_SHARE * uniform,
        }
    }

    /// The pinned model posterior's density of `rack`, without the uniform
    /// share, which is a robustness weight of the sampler and not part of
    /// the posterior. Exact and normalized when every split mass was
    /// summed; with estimated masses it is the posterior times one constant
    /// (true over estimated total mass), the same for every rack, so
    /// self-normalized weights `target / probability` recover the exact
    /// posterior. With no model split, the uniform pinned law.
    pub fn target_probability(&self, rack: &Rack) -> f64 {
        self.split_mixture(rack, false).unwrap_or_else(|| self.uniform_probability(rack))
    }

    /// The uniform share's chance of `rack`.
    pub fn uniform_probability(&self, rack: &Rack) -> f64 {
        match minus(rack, &self.fixed) {
            Some(rest) if count(rack) == self.size => physical_probability(&self.rest_rack, &rest),
            _ => 0.,
        }
    }

    /// The model share's chance of dealing `rack` (the sampler's, without
    /// the uniform share), when a model shapes the deal. It is the
    /// posterior's exactly when every split mass was summed.
    pub fn model_probability(&self, rack: &Rack) -> Option<f64> {
        self.split_mixture(rack, true)
    }

    /// One split's chance of `rack`: its exact pinned law.
    fn split_probability_of(&self, split: &Split, rack: &Rack) -> f64 {
            match split {
                Split::Law { fixed, law, draws, .. } => match minus(rack, fixed) {
                    None => 0.,
                    Some(free) => leaves(&free, law.kept_size())
                        .iter()
                        .map(|l| {
                            let drawn = minus(&free, l).unwrap();
                            if count(&drawn) != *draws {
                                return 0.;
                            }
                            // A leave the pool cannot hold has no chance.
                            let Some(left) = minus(law.pool(), l) else { return 0. };
                            law.probability(l) * physical_probability(&left, &drawn)
                        })
                        .sum(),
                },
                Split::Belief(b) => b.rack_probability(rack).unwrap_or(0.),
                Split::Model { .. } => model_rack(split, rack, false),
            }
    }
}

/// A LeaveModel split's density of `rack`, summed over the L' it can hold:
/// the proposal's (`proposal`) or the pinned target's. Exact splits sample
/// the target, so both are the target there.
fn model_rack(split: &Split, rack: &Rack, proposal: bool) -> f64 {
    let Split::Model { fixed, kept, avoid, pool, model, draws, rest, .. } = split else { unreachable!() };
    let Some(free) = minus(rack, fixed) else { return 0. };
    leaves(&free, model.kept_size() - count(kept))
        .iter()
        .map(|l| {
            let drawn = minus(&free, l).unwrap();
            if count(&drawn) != *draws {
                return 0.;
            }
            let Some(left) = minus(pool, l) else { return 0. };
            let target = || model.log_mass_rest(kept, avoid, l);
            let law = match rest {
                Rest::Exact(_, each) => each.get(l).copied().unwrap_or(0.),
                Rest::Estimated(_) if proposal => model.log_q_rest(kept, avoid, l).exp(),
                Rest::Estimated(log_z) => (target() - log_z).exp(),
                Rest::Uniform { .. } if proposal => hypergeometric(pool, l),
                Rest::Uniform { log_z, model: true } => (target() - log_z).exp(),
                Rest::Uniform { model: false, .. } => hypergeometric(pool, l),
            };
            law * physical_probability(&left, &drawn)
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::belief::{Policy, Predictor, Scored, ways as multiset_ways};
    use std::collections::BTreeMap;

    /// Physical tiles of `pool`, one label each, in tile order.
    fn labels(pool: &Rack) -> Vec<usize> {
        pool.iter().enumerate().flat_map(|(t, &n)| std::iter::repeat_n(t, n.into())).collect()
    }

    fn multiset(labels: &[usize], mask: u32) -> Rack {
        let mut r = [0; 27];
        for (i, &t) in labels.iter().enumerate() {
            if mask & (1 << i) != 0 {
                r[t] += 1;
            }
        }
        r
    }

    /// Masks of the given physical copies: per tile, the first `skip` copies
    /// are passed over and the next `take` chosen.
    fn copies(labels: &[usize], skip: &Rack, take: &Rack) -> u32 {
        let mut seen = [0u8; 27];
        let mut mask = 0;
        for (i, &t) in labels.iter().enumerate() {
            if seen[t] >= skip[t] && seen[t] < skip[t] + take[t] {
                mask |= 1 << i;
            }
            seen[t] += 1;
        }
        mask
    }

    /// Masks of `pins` as physical tiles: kept, drawn, then known copies of
    /// each tile, after `skip` copies (the tiles a move placed).
    fn pin_masks(labels: &[usize], skip: &Rack, pins: &Pins) -> (u32, u32, u32) {
        let k = copies(labels, skip, &pins.kept);
        let skip = plus(skip, &pins.kept);
        let d = copies(labels, &skip, &pins.drawn);
        let skip = plus(&skip, &pins.drawn);
        (k, d, copies(labels, &skip, &pins.known))
    }

    fn subsets(within: u32, size: u32) -> impl Iterator<Item = u32> {
        let mut s = within;
        let mut done = false;
        std::iter::from_fn(move || loop {
            if done {
                return None;
            }
            let here = s;
            if s == 0 {
                done = true;
            } else {
                s = (s - 1) & within;
            }
            if here.count_ones() == size {
                return Some(here);
            }
        })
    }

    /// Six binomial SEs of a frequency from `n` draws at probability `p`
    /// (clamped: rounding can put a certain rack a hair above one), plus a
    /// floor.
    fn six_se(p: f64, n: f64) -> f64 {
        let p = p.clamp(0., 1.);
        6. * (p * (1. - p) / n).sqrt() + 2e-4
    }

    fn normalized(mut m: BTreeMap<Rack, f64>) -> BTreeMap<Rack, f64> {
        let total: f64 = m.values().sum();
        m.values_mut().for_each(|v| *v /= total);
        m
    }

    /// Physical enumeration of the tilted law: keep `k` physical tiles
    /// with weight psi(multiset), draw `d` of the rest uniformly, keep the
    /// worlds where the pinned copies are kept, drawn and held.
    fn brute_law(pool: &Rack, k: u32, d: u32, psi: impl Fn(&Rack) -> f64, pins: &Pins) -> BTreeMap<Rack, f64> {
        let labels = labels(pool);
        let all = (1u32 << labels.len()) - 1;
        let (km, dm, am) = pin_masks(&labels, &[0; 27], pins);
        let mut out = BTreeMap::new();
        for kept in subsets(all, k) {
            let w = psi(&multiset(&labels, kept));
            for drawn in subsets(all & !kept, d) {
                if km & !kept == 0 && dm & !drawn == 0 && am & !(kept | drawn) == 0 {
                    *out.entry(multiset(&labels, kept | drawn)).or_insert(0.) += w;
                }
            }
        }
        normalized(out)
    }

    fn rack(text: &str) -> Rack {
        let mut r = [0; 27];
        for b in text.bytes() {
            r[if b == b'?' { 26 } else { usize::from(b - b'A') }] += 1;
        }
        r
    }

    fn pins(kept: &str, drawn: &str, known: &str) -> Pins {
        Pins { kept: rack(kept), drawn: rack(drawn), known: rack(known) }
    }

    fn assert_matches(case: &str, want: &BTreeMap<Rack, f64>, got: impl Fn(&Rack) -> f64, support: &[Rack]) {
        let mut sum = 0.;
        for r in support {
            let g = got(r);
            let w = want.get(r).copied().unwrap_or(0.);
            assert!((g - w).abs() < 1e-12, "{case}: rack {} brute {w} pinned {g}", text(r));
            sum += g;
        }
        assert!((sum - 1.).abs() < 1e-12, "{case}: mass {sum}");
    }

    #[test]
    fn pinned_racknet_law_matches_physical_enumeration() {
        let pool = rack("AAAEESSS?QZ");
        let (k, d) = (4usize, 3usize);
        let mut theta = [[0.; 8]; 27];
        let mut rng = Rng::new(5);
        for row in theta.iter_mut() {
            for e in row.iter_mut().take(k + 1).skip(1) {
                *e = (rng.next() % 2000) as f64 / 1000. - 1.;
            }
        }
        let law = racknet::Law::new(pool, k, theta);
        let psi = |l: &Rack| (0..27).map(|t| theta[t][l[t] as usize]).sum::<f64>().exp();
        let shape = Shape { kept: k, drawn: d };
        let support = leaves(&pool, 7);
        for p in [
            pins("", "", ""), pins("S", "", ""), pins("", "A", ""), pins("", "", "E"), pins("S", "A", "E"),
            pins("", "", "AS"), pins("SS", "", "?"), pins("", "AAE", ""), pins("Q", "", "AA"), pins("", "Z", "SSE"),
            pins("AE", "S", "SA"), pins("", "", "AAAS"), pins("SSS?", "", ""), pins("", "", "AAESS?Q"),
        ] {
            let case = format!("kept {} drawn {} known {}", text(&p.kept), text(&p.drawn), text(&p.known));
            check(&p, &pool, 7, Some(shape)).unwrap_or_else(|e| panic!("{case}: {e}"));
            let mut pinned = PinnedRack::uniform_only(&pool, 7, &p);
            pinned.add_law(&law, shape, ways(&p, shape));
            let model = brute_law(&pool, k as u32, d as u32, psi, &p);
            assert_matches(&case, &model, |r| pinned.model_probability(r).unwrap(), &support);
            let uniform = brute_law(&pool, k as u32, d as u32, |_| 1., &p);
            assert_matches(&case, &uniform, |r| pinned.uniform_probability(r), &support);
            // The sampler draws that law.
            let n = 40_000;
            let mut seen = BTreeMap::new();
            let mut rng = Rng::new(17);
            for _ in 0..n {
                let r = pinned.sample(&mut rng);
                assert_eq!(count(&r), 7, "{case}");
                assert!(minus(&r, &p.total()).is_some() && minus(&pool, &r).is_some(), "{case}");
                *seen.entry(r).or_insert(0u32) += 1;
            }
            for r in &support {
                let want = pinned.probability(r);
                let freq = f64::from(*seen.get(r).unwrap_or(&0)) / f64::from(n);
                assert!((want - freq).abs() < six_se(want, f64::from(n)), "{case}: {} {want} {freq}", text(r));
            }
        }
    }

    /// RackNet V1 as a LeaveModel: its law, and a proposal that is another
    /// DP law (the target's own when `tilt` is zero).
    struct V1 {
        law: racknet::Law,
        proposal: racknet::Law,
    }

    impl LeaveModel for V1 {
        fn kept_size(&self) -> usize {
            self.law.kept_size()
        }
        fn pool(&self) -> &Rack {
            self.law.pool()
        }
        fn log_p(&self, leave: &Rack) -> f64 {
            self.law.probability(leave).ln()
        }
        fn log_p_many(&self, leaves: &[Rack]) -> Vec<f64> {
            // Batched, as V2's prefix-cached decoder answers.
            leaves.iter().map(|l| self.law.probability(l).ln()).collect()
        }
        fn sample_rest(&self, kept: &Rack, avoid: &Rack, rng: &mut Rng) -> (Rack, f64) {
            let (q, _) = self.proposal.pinned(kept, avoid).unwrap();
            let l = q.sample_kept(rng);
            (l, q.probability(&l).ln())
        }
        fn log_q_rest(&self, kept: &Rack, avoid: &Rack, rest: &Rack) -> f64 {
            self.proposal.pinned(kept, avoid).unwrap().0.probability(rest).ln()
        }
    }

    /// A native conditional (as RackNet V2's decoder): L' follows its own
    /// law given the pins, and each split's mass is its own `z`, not a
    /// Bayes ratio of `log_p`.
    struct Native {
        v1: V1,
    }

    impl Native {
        fn z(kept: &Rack, avoid: &Rack) -> f64 {
            1. + kept.iter().enumerate().map(|(t, &n)| (t % 5) as f64 * f64::from(n)).sum::<f64>() / 3. + count(avoid) as f64 / 7.
        }
    }

    impl LeaveModel for Native {
        fn kept_size(&self) -> usize { self.v1.kept_size() }
        fn pool(&self) -> &Rack { self.v1.pool() }
        fn log_p(&self, _: &Rack) -> f64 { unreachable!("a native model's split mass does not read log_p") }
        fn sample_rest(&self, kept: &Rack, avoid: &Rack, rng: &mut Rng) -> (Rack, f64) { self.v1.sample_rest(kept, avoid, rng) }
        fn log_q_rest(&self, kept: &Rack, avoid: &Rack, rest: &Rack) -> f64 { self.v1.log_q_rest(kept, avoid, rest) }
        fn log_mass_rest(&self, kept: &Rack, avoid: &Rack, rest: &Rack) -> f64 {
            Self::z(kept, avoid).ln() + self.log_q_rest(kept, avoid, rest)
        }
        fn log_mass_rest_many(&self, kept: &Rack, avoid: &Rack, rests: &[Rack]) -> Vec<f64> {
            rests.iter().map(|l| self.log_mass_rest(kept, avoid, l)).collect()
        }
    }

    #[test]
    fn a_native_conditional_weighs_splits_by_its_own_mass() {
        let pool = rack("AAAEESSS?QZ");
        let (k, d) = (4usize, 3usize);
        let shape = Shape { kept: k, drawn: d };
        let support = leaves(&pool, 7);
        let bag = count(&pool) - k;
        for p in [pins("", "", "AS"), pins("Q", "", "AE"), pins("", "Z", "SSE")] {
            let model = std::sync::Arc::new(Native { v1: V1 { law: racknet::Law::new(pool, k, thetas(k, 5)), proposal: racknet::Law::new(pool, k, thetas(k, 9)) } });
            // The law by hand: splits by w * z * drawn chance, L' by the
            // proposal, then the refill.
            let splits = ways(&p, shape);
            let weight = |(kept, avoid, w): &(Rack, Rack, f64)| w * Native::z(kept, avoid) * all_drawn(count(avoid), d, bag);
            let total: f64 = splits.iter().map(weight).sum();
            for limit in [EXACT_SPLIT, 0] {
                let mut r = PinnedRack::uniform_only(&pool, 7, &p);
                r.add_model_with(model.clone(), shape, splits.clone(), 3, limit, FALLBACK_EXACT);
                for rack in &support {
                    let want: f64 = splits.iter().map(|s| {
                        let (kept, avoid, _) = s;
                        let fixed = plus(kept, avoid);
                        let Some(free) = minus(rack, &fixed) else { return 0. };
                        let u2 = minus(&minus(&pool, kept).unwrap(), avoid).unwrap();
                        weight(s) / total * leaves(&free, k - count(kept)).iter().map(|l| {
                            let drawn = minus(&free, l).unwrap();
                            if count(&drawn) != d - count(avoid) { return 0. }
                            model.log_q_rest(kept, avoid, l).exp() * physical_probability(&minus(&u2, l).unwrap(), &drawn)
                        }).sum::<f64>()
                    }).sum();
                    let got = r.model_probability(rack).unwrap();
                    assert!((got - want).abs() < 1e-9, "limit {limit}: {} want {want} got {got}", text(rack));
                }
            }
        }
    }

    fn thetas(k: usize, seed: u64) -> racknet::Energies {
        let mut theta = [[0.; 8]; 27];
        let mut rng = Rng::new(seed);
        for row in theta.iter_mut() {
            for e in row.iter_mut().take(k + 1).skip(1) {
                *e = (rng.next() % 2000) as f64 / 1000. - 1.;
            }
        }
        theta
    }

    #[test]
    fn a_leave_model_split_is_the_dp_split_when_summed_and_unbiased_when_estimated() {
        leave_model_split(2, 200, 3_000, 40);
    }

    #[test]
    #[ignore = "full size, for the release gate: about a minute in debug"]
    fn a_leave_model_split_is_the_dp_split_when_summed_and_unbiased_when_estimated_full() {
        leave_model_split(5, 2000, 60_000, 400);
    }

    /// `cases` pin cases, `traced` exact-path draws, `n` estimated-path
    /// draws, `seeds` S=32 mass estimates; the bounds scale with each.
    fn leave_model_split(cases: usize, traced: usize, n: u32, seeds: u64) {
        let pool = rack("AAAEESSS?QZ");
        let (k, d) = (4usize, 3usize);
        let shape = Shape { kept: k, drawn: d };
        let law = racknet::Law::new(pool, k, thetas(k, 5));
        let support = leaves(&pool, 7);
        for p in [pins("", "", "AS"), pins("S", "A", "E"), pins("", "", ""), pins("Q", "", "AA"), pins("AE", "S", "SA")].into_iter().take(cases) {
            let case = format!("kept {} drawn {} known {}", text(&p.kept), text(&p.drawn), text(&p.known));
            let mut dp = PinnedRack::uniform_only(&pool, 7, &p);
            dp.add_law(&law, shape, ways(&p, shape));
            // Summed exactly: the DP's law, whatever the proposal.
            let model = std::sync::Arc::new(V1 { law: racknet::Law::new(pool, k, thetas(k, 5)), proposal: racknet::Law::new(pool, k, thetas(k, 9)) });
            let mut exact = PinnedRack::uniform_only(&pool, 7, &p);
            exact.add_model(model.clone(), shape, ways(&p, shape), 1);
            assert!(!exact.approximate(), "{case}");
            let mut rng = Rng::new(2);
            for r in &support {
                let (a, b) = (dp.model_probability(r).unwrap(), exact.model_probability(r).unwrap());
                assert!((a - b).abs() < 1e-12, "{case}: {} dp {a} model {b}", text(r));
            }
            for _ in 0..traced {
                let t = exact.sample_traced(&mut rng);
                // Summed: the model share deals the posterior exactly.
                assert!((t.q_mix - exact.probability(&t.rack)).abs() < 1e-12, "{case}");
                assert!((t.target - exact.model_probability(&t.rack).unwrap()).abs() < 1e-12, "{case}");
                assert!(!t.approximate, "{case}");
            }
            // Estimated: flagged, the sampler follows its own density
            // (`probability`), and SNIS weights target / q_mix recover the
            // posterior, enumerated independently: the physical law with
            // the kept tiles weighted by exp(theta).
            let mut estimated = PinnedRack::uniform_only(&pool, 7, &p);
            estimated.add_model_with(model, shape, ways(&p, shape), 1, 0, FALLBACK_EXACT);
            assert!(estimated.approximate(), "{case}");
            let theta = thetas(k, 5);
            let posterior = brute_law(&pool, k as u32, d as u32, |l| (0..27).map(|t| theta[t][l[t] as usize]).sum::<f64>().exp(), &p);
            let q_total: f64 = support.iter().map(|r| estimated.probability(r)).sum();
            assert!((q_total - 1.).abs() < 1e-9, "{case}: {q_total}");
            let mut seen = BTreeMap::new();
            let mut weighted = BTreeMap::new();
            let (mut weights, mut squares) = (0., 0.);
            for _ in 0..n {
                let t = estimated.sample_traced(&mut rng);
                assert!(t.approximate && t.split_probability > 0. && t.q_mix > 0., "{case}");
                assert!((estimated.probability(&t.rack) - t.q_mix).abs() <= 1e-15 * t.q_mix, "{case}");
                *seen.entry(t.rack).or_insert(0u32) += 1;
                *weighted.entry(t.rack).or_insert(0.) += t.target / t.q_mix;
                weights += t.target / t.q_mix;
                squares += (t.target / t.q_mix).powi(2);
            }
            let effective = weights * weights / squares;
            for r in &support {
                let q = estimated.probability(r);
                let freq = f64::from(*seen.get(r).unwrap_or(&0)) / f64::from(n);
                assert!((q - freq).abs() < six_se(q, f64::from(n)), "{case}: {} q {q} freq {freq}", text(r));
            }
            for r in &support {
                let want = posterior.get(r).copied().unwrap_or(0.);
                let got = weighted.get(r).copied().unwrap_or(0.) / weights;
                assert!((want - got).abs() < 6. * (want.clamp(0., 1.) / effective).sqrt() + 2e-3, "{case}: {} SNIS {got} target {want}", text(r));
            }
        }
        // The S=32 split mass is unbiased: over many seeds its mean is the
        // summed mass, on a pool too large to sum in play.
        let big = rack("AAAAAAAAABBCCDDDDEEEEEEEEEEEEFFGGGHHIIIIIIIIIJKLLLLMMNNNNNNOOOOOOOOPPQRRRRRRSSSSTTTTTTUUUUVVWWXYYZ??");
        let k = 5;
        let shape = Shape { kept: k, drawn: 2 };
        let model = std::sync::Arc::new(V1 { law: racknet::Law::new(big, k, thetas(k, 7)), proposal: racknet::Law::new(big, k, thetas(k, 8)) });
        let p = pins("E", "", "");
        let (_, ratio) = model.law.pinned(&p.kept, &p.drawn).unwrap();
        assert!(super::super::single::distinct(&minus(&big, &p.kept).unwrap(), k - 1) > EXACT_SPLIT / 8);
        let mut sum = 0.;
        let mut squares = 0.;
        for seed in 0..seeds {
            let mut r = PinnedRack::uniform_only(&big, 7, &p);
            r.add_model_with(model.clone(), shape, ways(&p, shape), seed, 0, FALLBACK_EXACT);
            let mass = r.splits[0].0;
            sum += mass;
            squares += mass * mass;
        }
        let mean = sum / seeds as f64;
        let se = ((squares / seeds as f64 - mean * mean) / seeds as f64).sqrt();
        assert!((mean - ratio).abs() < 4. * se + 1e-12, "mean {mean} exact {ratio} se {se}");
    }

    #[test]
    fn joint_weights_recover_the_pinned_posterior_of_a_leave_likelihood() {
        joint_weights(1, 3_000);
    }

    #[test]
    #[ignore = "full size, for the release gate: minutes in debug"]
    fn joint_weights_recover_the_pinned_posterior_of_a_leave_likelihood_full() {
        joint_weights(5, 120_000);
    }

    /// `cases` pin cases, `n` traced draws per sampler; the bound scales
    /// with the effective sample size.
    fn joint_weights(cases: usize, n: usize) {
        // SNIS on (split, L'): the prior is the physical uniform pinned law,
        // Psi a known leave likelihood, the proposal the model mixture.
        let pool = rack("AAAEESSS?QZ");
        let (k, d) = (4usize, 3usize);
        let shape = Shape { kept: k, drawn: d };
        let phi: [f64; 27] = std::array::from_fn(|t| ((t * 7) % 11) as f64 / 10. - 0.5);
        let psi = |l: &Rack| (0..27).map(|t| phi[t] * f64::from(l[t])).sum::<f64>().exp();
        let support = leaves(&pool, 7);
        for p in [pins("Q", "Z", "AE"), pins("", "", "AS"), pins("", "", ""), pins("S", "", ""), pins("", "A", "SSE")].into_iter().take(cases) {
            let case = format!("kept {} drawn {} known {}", text(&p.kept), text(&p.drawn), text(&p.known));
            let want = brute_law(&pool, k as u32, d as u32, psi, &p);
            let model = std::sync::Arc::new(V1 { law: racknet::Law::new(pool, k, thetas(k, 5)), proposal: racknet::Law::new(pool, k, thetas(k, 9)) });
            let mut law = PinnedRack::uniform_only(&pool, 7, &p);
            law.add_law(&racknet::Law::new(pool, k, thetas(k, 5)), shape, ways(&p, shape));
            let mut exact = PinnedRack::uniform_only(&pool, 7, &p);
            exact.add_model(model.clone(), shape, ways(&p, shape), 1);
            let mut estimated = PinnedRack::uniform_only(&pool, 7, &p);
            estimated.add_model_with(model, shape, ways(&p, shape), 1, 0, FALLBACK_EXACT);
            for (name, r) in [("law", &law), ("exact", &exact), ("estimated", &estimated)] {
                let case = format!("{case}, {name}");
                // Both joint densities are normalized over (split, L').
                let (mut q_sum, mut prior_sum) = (0., 0.);
                for (i, us) in r.unif.iter().enumerate() {
                    for l in leaves(&us.pool, us.size) {
                        let (q, prior) = r.joint_density(i, &l);
                        q_sum += q;
                        prior_sum += prior;
                    }
                }
                assert!((q_sum - 1.).abs() < 1e-9 && (prior_sum - 1.).abs() < 1e-9, "{case}: q {q_sum} prior {prior_sum}");
                // The prior's rack law is the uniform pinned law.
                let mut rng = Rng::new(31);
                let mut got = BTreeMap::new();
                let (mut sum, mut squares) = (0., 0.);
                for _ in 0..n {
                    let t = r.sample_traced(&mut rng);
                    let j = t.joint.unwrap_or_else(|| panic!("{case}: no joint"));
                    assert!(minus(&t.rack, &j.leave).is_some() && minus(&j.leave, &p.kept).is_some(), "{case}");
                    let w = (j.log_prior_joint - j.log_q_joint).exp() * psi(&j.leave);
                    *got.entry(t.rack).or_insert(0.) += w;
                    sum += w;
                    squares += w * w;
                }
                let effective = sum * sum / squares;
                assert!(effective > n as f64 / 20., "{case}: effective {effective}");
                for rack in &support {
                    let w = want.get(rack).copied().unwrap_or(0.);
                    let g = got.get(rack).copied().unwrap_or(0.) / sum;
                    assert!((g - w).abs() < 6. * (w.clamp(0., 1.) / effective).sqrt() + 2e-3, "{case}: {} SNIS {g} posterior {w}", text(rack));
                }
            }
        }
    }

    #[test]
    fn impossible_racks_have_no_chance_and_never_panic() {
        let pool = rack("AAAEESSS?QZ");
        let shape = Shape { kept: 4, drawn: 3 };
        let law = racknet::Law::new(pool, 4, [[0.3; 8]; 27]);
        for p in [pins("", "", ""), pins("S", "A", ""), pins("", "", "Q")] {
            let mut pinned = PinnedRack::uniform_only(&pool, 7, &p);
            pinned.add_law(&law, shape, ways(&p, shape));
            // A tile the pool lacks, a fourth A, a short rack, an empty one.
            for r in ["AAESSXQ", "AAAAESQ", "AES", "", "AAAEESSS"] {
                let r = rack(r);
                assert_eq!(pinned.probability(&r), 0., "{}", text(&r));
                assert_eq!(pinned.model_probability(&r), Some(0.), "{}", text(&r));
            }
        }
    }

    /// A model whose masses always fail: NaN under estimation, nothing when
    /// summed.
    struct Broken {
        v1: V1,
        nan: bool,
    }

    impl LeaveModel for Broken {
        fn kept_size(&self) -> usize { self.v1.kept_size() }
        fn pool(&self) -> &Rack { self.v1.pool() }
        fn log_p(&self, _: &Rack) -> f64 { if self.nan { f64::NAN } else { f64::NEG_INFINITY } }
        fn sample_rest(&self, kept: &Rack, avoid: &Rack, rng: &mut Rng) -> (Rack, f64) { self.v1.sample_rest(kept, avoid, rng) }
        fn log_q_rest(&self, kept: &Rack, avoid: &Rack, rest: &Rack) -> f64 { self.v1.log_q_rest(kept, avoid, rest) }
    }

    #[test]
    fn a_failed_split_mass_keeps_the_deal_flagged_with_joint_densities() {
        let pool = rack("AAAEESSS?QZ");
        let (k, d) = (4usize, 3usize);
        let shape = Shape { kept: k, drawn: d };
        let p = pins("S", "", "AE");
        for (nan, limit) in [(true, 0), (false, 0), (false, EXACT_SPLIT)] {
            let model = std::sync::Arc::new(Broken { v1: V1 { law: racknet::Law::new(pool, k, thetas(k, 5)), proposal: racknet::Law::new(pool, k, thetas(k, 9)) }, nan });
            let mut r = PinnedRack::uniform_only(&pool, 7, &p);
            r.add_model_with(model, shape, ways(&p, shape), 1, limit, FALLBACK_EXACT);
            let case = format!("nan {nan} limit {limit}");
            // NaN masses fall back to the splits' prior masses and stay in
            // the support; zero masses are exact and leave the uniform law.
            assert!(r.approximate() && r.informed() == nan, "{case}");
            assert_eq!(r.splits.len(), if nan { r.unif.len() } else { 0 }, "{case}");
            let mut rng = Rng::new(4);
            for _ in 0..500 {
                let t = r.sample_traced(&mut rng);
                assert!(t.approximate, "{case}");
                let j = t.joint.unwrap_or_else(|| panic!("{case}: no joint"));
                // The uniform pinned law alone: q is the prior.
                assert!((j.log_q_joint - j.log_prior_joint).abs() < 1e-12 && j.log_prior_joint.is_finite(), "{case}");
                assert!((t.q_mix - r.uniform_probability(&t.rack)).abs() <= 1e-12 * t.q_mix && t.split_probability > 0., "{case}");
            }
        }
    }

    /// V1 whose own proposal fails for every split that keeps an A: its
    /// draws carry an infinite density, so their importance weights vanish.
    struct Faulty {
        v1: V1,
    }

    impl LeaveModel for Faulty {
        fn kept_size(&self) -> usize { self.v1.kept_size() }
        fn pool(&self) -> &Rack { self.v1.pool() }
        fn log_p(&self, leave: &Rack) -> f64 { self.v1.log_p(leave) }
        fn sample_rest(&self, kept: &Rack, avoid: &Rack, rng: &mut Rng) -> (Rack, f64) {
            let (l, log_q) = self.v1.sample_rest(kept, avoid, rng);
            (l, if kept[0] > 0 { f64::INFINITY } else { log_q })
        }
        fn log_q_rest(&self, kept: &Rack, avoid: &Rack, rest: &Rack) -> f64 {
            if kept[0] > 0 { f64::INFINITY } else { self.v1.log_q_rest(kept, avoid, rest) }
        }
    }

    #[test]
    fn a_split_whose_estimate_fails_stays_in_the_support() {
        // Splits keeping an A fail their estimate; they fall back (summed,
        // then uniform draws) and the posterior keeps its full support.
        let pool = rack("AAAEESSS?QZ");
        let (k, d) = (4usize, 3usize);
        let shape = Shape { kept: k, drawn: d };
        let p = pins("S", "", "AE");
        let theta = thetas(k, 5);
        let posterior = brute_law(&pool, k as u32, d as u32, |l| (0..27).map(|t| theta[t][l[t] as usize]).sum::<f64>().exp(), &p);
        let support = leaves(&pool, 7);
        for fallback_exact in [FALLBACK_EXACT, 0] {
            let case = format!("fallback exact {fallback_exact}");
            let model = std::sync::Arc::new(Faulty { v1: V1 { law: racknet::Law::new(pool, k, theta), proposal: racknet::Law::new(pool, k, thetas(k, 9)) } });
            let mut r = PinnedRack::uniform_only(&pool, 7, &p);
            r.add_model_with(model, shape, ways(&p, shape), 1, 0, fallback_exact);
            assert!(r.approximate(), "{case}");
            assert_eq!(r.splits.len(), r.unif.len(), "{case}: a split left the support");
            let fallen = r.splits.iter().filter(|s| matches!(&s.1, Split::Model { kept, rest: Rest::Exact(..) | Rest::Uniform { model: true, .. }, .. } if kept[0] > 0)).count();
            assert_eq!(fallen, 2, "{case}");
            for rack in &support {
                if posterior.get(rack).is_some_and(|&w| w > 0.) {
                    assert!(r.probability(rack) > 0. && r.target_probability(rack) > 0., "{case}: {} lost", text(rack));
                }
            }
            let n = 6_000;
            let mut rng = Rng::new(8);
            let (mut sum, mut squares) = (0., 0.);
            let mut got = BTreeMap::new();
            for _ in 0..n {
                let t = r.sample_traced(&mut rng);
                assert!(t.approximate && (r.probability(&t.rack) - t.q_mix).abs() <= 1e-15 * t.q_mix, "{case}");
                let w = t.target / t.q_mix;
                *got.entry(t.rack).or_insert(0.) += w;
                sum += w;
                squares += w * w;
            }
            let effective = sum * sum / squares;
            for rack in &support {
                let want = posterior.get(rack).copied().unwrap_or(0.);
                let g = got.get(rack).copied().unwrap_or(0.) / sum;
                assert!((g - want).abs() < 6. * (want.clamp(0., 1.) / effective).sqrt() + 2e-3, "{case}: {} SNIS {g} posterior {want}", text(rack));
            }
        }
    }

    /// V1 with a NaN mass on one whole leave.
    struct Spiked {
        v1: V1,
        at: Rack,
    }

    impl LeaveModel for Spiked {
        fn kept_size(&self) -> usize { self.v1.kept_size() }
        fn pool(&self) -> &Rack { self.v1.pool() }
        fn log_p(&self, leave: &Rack) -> f64 { if *leave == self.at { f64::NAN } else { self.v1.log_p(leave) } }
        fn sample_rest(&self, kept: &Rack, avoid: &Rack, rng: &mut Rng) -> (Rack, f64) { self.v1.sample_rest(kept, avoid, rng) }
        fn log_q_rest(&self, kept: &Rack, avoid: &Rack, rest: &Rack) -> f64 { self.v1.log_q_rest(kept, avoid, rest) }
    }

    #[test]
    fn a_single_nan_leave_sends_its_split_to_the_prior() {
        // SSQZ is a leave of the split keeping S alone (the known AE drawn);
        // every other split keeps an A or an E.
        let pool = rack("AAAEESSS?QZ");
        let (k, d) = (4usize, 3usize);
        let shape = Shape { kept: k, drawn: d };
        let p = pins("S", "", "AE");
        let model = std::sync::Arc::new(Spiked { v1: V1 { law: racknet::Law::new(pool, k, thetas(k, 5)), proposal: racknet::Law::new(pool, k, thetas(k, 9)) }, at: rack("SSQZ") });
        for (exact, fallback_exact) in [(EXACT_SPLIT, FALLBACK_EXACT), (0, FALLBACK_EXACT), (0, 0)] {
            let case = format!("exact {exact} fallback {fallback_exact}");
            let mut r = PinnedRack::uniform_only(&pool, 7, &p);
            r.add_model_with(model.clone(), shape, ways(&p, shape), 1, exact, fallback_exact);
            assert!(r.approximate() && r.splits.len() == r.unif.len(), "{case}");
            if exact > 0 {
                let spiked: Vec<_> = r.splits.iter().filter(|s| matches!(&s.1, Split::Model { kept, avoid, .. } if *kept == rack("S") && *avoid == rack("AE"))).collect();
                assert_eq!(spiked.len(), 1, "{case}");
                assert!(matches!(&spiked[0].1, Split::Model { rest: Rest::Uniform { model: false, .. }, .. }), "{case}: not the prior");
            }
            // No split keeps a model target over the NaN leave.
            for s in &r.splits {
                if let Split::Model { kept, avoid, rest: Rest::Exact(..) | Rest::Estimated(_) | Rest::Uniform { model: true, .. }, .. } = &s.1 {
                    assert!(!(*kept == rack("S") && *avoid == rack("AE")) || exact == 0, "{case}");
                }
            }
            let mut total = 0.;
            for rack in leaves(&pool, 7) {
                let (q, t) = (r.probability(&rack), r.target_probability(&rack));
                assert!(q.is_finite() && t.is_finite() && q >= 0. && t >= 0., "{case}: {} q {q} target {t}", text(&rack));
                total += q;
            }
            assert!((total - 1.).abs() < 1e-9, "{case}: {total}");
        }
        // The case uniform draws would miss: an exactly summable split
        // whose NaN leave keeps three single tiles, about one draw in
        // 26,000. It goes to the prior at once, never to a model target.
        let big = rack("AAAABBBBCCCCDDDDEEEEFFFFGGGGHHHHIIIIJJJJKKKKLLLLMMMMQXZ?");
        let p = pins("A", "", "");
        let model = std::sync::Arc::new(Spiked { v1: V1 { law: racknet::Law::new(big, k, thetas(k, 5)), proposal: racknet::Law::new(big, k, thetas(k, 9)) }, at: rack("AQXZ") });
        let mut r = PinnedRack::uniform_only(&big, 7, &p);
        r.add_model_with(model, shape, ways(&p, shape), 1, EXACT_SPLIT, FALLBACK_EXACT);
        assert!(r.approximate() && r.splits.len() == 1);
        assert!(matches!(&r.splits[0].1, Split::Model { rest: Rest::Uniform { model: false, .. }, .. }), "not the prior");
        for held in ["AQXZBCD", "AQXZ?BB", "AABCDEF", "ABCDEFG"] {
            let t = r.target_probability(&rack(held));
            assert!(t.is_finite() && t > 0., "{held}: target {t}");
        }
    }

    #[test]
    fn sample_and_sample_traced_deal_the_same_worlds() {
        // Same rack and same random numbers consumed, seed by seed, on every
        // branch: RackNet, summed, estimated, both fallbacks, every split
        // left out, and the pinned uniform deal.
        let pool = rack("AAAEESSS?QZ");
        let (k, d) = (4usize, 3usize);
        let shape = Shape { kept: k, drawn: d };
        let p = pins("S", "", "AE");
        let v1 = || V1 { law: racknet::Law::new(pool, k, thetas(k, 5)), proposal: racknet::Law::new(pool, k, thetas(k, 9)) };
        let mut deals: Vec<(&str, PinnedRack)> = Vec::new();
        let mut law = PinnedRack::uniform_only(&pool, 7, &p);
        law.add_law(&racknet::Law::new(pool, k, thetas(k, 5)), shape, ways(&p, shape));
        deals.push(("racknet", law));
        let mut exact = PinnedRack::uniform_only(&pool, 7, &p);
        exact.add_model(std::sync::Arc::new(v1()), shape, ways(&p, shape), 1);
        deals.push(("summed", exact));
        let mut estimated = PinnedRack::uniform_only(&pool, 7, &p);
        estimated.add_model_with(std::sync::Arc::new(v1()), shape, ways(&p, shape), 1, 0, FALLBACK_EXACT);
        deals.push(("estimated", estimated));
        for (name, fallback_exact) in [("summed fallback", FALLBACK_EXACT), ("uniform-draw fallback", 0)] {
            let mut r = PinnedRack::uniform_only(&pool, 7, &p);
            r.add_model_with(std::sync::Arc::new(Faulty { v1: v1() }), shape, ways(&p, shape), 1, 0, fallback_exact);
            deals.push((name, r));
        }
        let mut dropped = PinnedRack::uniform_only(&pool, 7, &p);
        dropped.add_model_with(std::sync::Arc::new(Broken { v1: v1(), nan: false }), shape, ways(&p, shape), 1, 0, FALLBACK_EXACT);
        assert!(!dropped.informed());
        deals.push(("every split left out", dropped));
        deals.push(("uniform", PinnedRack::uniform_only(&pool, 7, &p)));
        for (name, r) in &deals {
            let mut uniform_share = 0;
            for seed in 0..400 {
                let (mut a, mut b) = (Rng::new(seed), Rng::new(seed));
                let plain = r.sample(&mut a);
                let traced = r.sample_traced(&mut b);
                assert_eq!(plain, traced.rack, "{name}: seed {seed}");
                assert_eq!(a.next(), b.next(), "{name}: seed {seed} consumed different numbers");
                uniform_share += usize::from(r.informed() && traced.split_probability <= UNIFORM_SHARE);
            }
            // The 5% uniform branch was taken, where there is one.
            assert!(!r.informed() || uniform_share > 0, "{name}");
        }
    }

    #[test]
    fn pins_are_checked_against_the_pool_and_the_shape() {
        let pool = rack("AAAEESSS?QZ");
        let shape = Some(Shape { kept: 4, drawn: 3 });
        assert!(check(&pins("Q", "Z", "?"), &pool, 7, shape).is_ok());
        let err = |p: Pins, shape| check(&p, &pool, 7, shape).unwrap_err();
        assert!(err(pins("QQ", "", ""), shape).contains("not all unseen"));
        assert!(err(pins("", "X", ""), shape).contains("not all unseen"));
        assert!(err(pins("Q", "", "Q"), shape).contains("not all unseen"));
        assert!(err(pins("AAES?", "", ""), shape).contains("kept at most 4 through"));
        assert!(err(pins("", "AAES", ""), shape).contains("drew at most 3 after"));
        // Bounds at an empty bag: a pass drew nothing; the total stays
        // within the rack even when the bounds add to more.
        assert!(err(pins("", "A", ""), Some(Shape { kept: 5, drawn: 0 })).contains("drew at most 0 after"));
        assert!(check(&pins("AA", "SS", ""), &pool, 4, Some(Shape { kept: 4, drawn: 3 })).is_ok());
        assert!(check(&pins("AAE", "SS", ""), &pool, 4, Some(Shape { kept: 4, drawn: 3 })).unwrap_err().contains("holds 4"));
        assert!(err(pins("AAE", "SSS", "?Q"), shape).contains("holds 7"));
        // Without a last move only the rack bounds them.
        assert!(check(&pins("AAES?", "", ""), &pool, 7, None).is_ok());
        assert!(err(pins("AAES?", "SSQ", ""), None).contains("holds 7"));
    }

    #[test]
    fn uniform_pins_deal_as_known_tiles_always_have() {
        // The old known-tile deal: the tiles, then a partial shuffle of the
        // rest in tile order.
        let pool = rack("AAAEESSS?QZRT");
        let p = pins("S", "A", "Q");
        let pinned = PinnedRack::uniform_only(&pool, 7, &p);
        let known = p.total();
        let rest: Vec<u8> = labels(&minus(&pool, &known).unwrap()).into_iter().map(|t| t as u8).collect();
        let (mut a, mut b) = (Rng::new(9), Rng::new(9));
        for _ in 0..200 {
            let mut tiles = rest.clone();
            let mut want = known;
            for i in 0..4 {
                let j = i + b.below(tiles.len() - i);
                tiles.swap(i, j);
                want[usize::from(tiles[i])] += 1;
            }
            assert_eq!(pinned.sample(&mut a), want);
        }
    }

    /// Physical enumeration of the Bayesian model: every physical rack
    /// before the move, the seen move's chance under the static policy
    /// (each physical copy of the parted tiles equally likely), a uniform
    /// physical refill from the bag before the move, and the pins.
    fn brute_bayes(lex: &Kwg, klv: &Klv, last: &LastMove, policy: &Policy, pins: &Pins) -> BTreeMap<Rack, f64> {
        let labels = labels(&last.unseen);
        let all = (1u32 << labels.len()) - 1;
        let placed = last.placed();
        let played = copies(&labels, &[0; 27], &placed);
        let (km, dm, am) = pin_masks(&labels, &placed, pins);
        let predictor = Predictor::new(lex, klv, last);
        let mut scored = Scored::default();
        let mut out = BTreeMap::new();
        for r in subsets(all, 7) {
            if played & !r != 0 {
                continue;
            }
            let held = multiset(&labels, r);
            predictor.score(&held, &mut scored);
            for (gone, equity) in &scored.seen {
                let p = policy.probability(&scored.equities, *equity) / multiset_ways(&held, gone);
                let parted: Vec<u32> = if scored.hidden {
                    subsets(r, count(gone) as u32).filter(|&x| multiset(&labels, x) == *gone).collect()
                } else {
                    vec![played]
                };
                for x in parted {
                    let kept = r & !x;
                    for drawn in subsets(all & !r, last.draws() as u32) {
                        if km & !kept == 0 && dm & !drawn == 0 && am & !(kept | drawn) == 0 {
                            *out.entry(multiset(&labels, kept | drawn)).or_insert(0.) += p;
                        }
                    }
                }
            }
        }
        normalized(out)
    }

    /// A real late NWL23 position, its view and the last move, and an
    /// exchange of two from a bag of seven on the same board.
    fn late_views(lex: &Kwg, klv: &Klv) -> Vec<View> {
        use crate::{Seat, referee::Referee};
        let mut views = Vec::new();
        for seed in [3u64, 8, 21] {
            let mut game = Referee::new(seed);
            for ply in 0.. {
                let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
                if obs.bag_size == 0 || obs.public.terminal {
                    break;
                }
                let view = View::of(&obs);
                if obs.bag_size <= 3 && informative(&view, RackBelief::RackNet).is_some() {
                    // Fourteen unseen tiles on this board: seven to the
                    // opponent, seven in the bag, then an exchange of two.
                    let mut exchange = view.clone();
                    let mut unseen = view.unseen;
                    let mut extra = view.rack;
                    for _ in 0..(14 - count(&unseen)) {
                        let t = (0..27).find(|&t| extra[t] > 0).unwrap();
                        extra[t] -= 1;
                        unseen[t] += 1;
                    }
                    if count(&unseen) == 14 {
                        exchange.unseen = unseen;
                        exchange.last = Some(LastMove::new(view.board, unseen, 7, Seen::Exchange(2)).unwrap());
                        views.push(exchange);
                    }
                    views.push(view);
                    break;
                }
                let action = crate::player::static_choice(lex, klv, &view).action.try_into().unwrap();
                game.play(action, |w| lex.contains_word(w)).unwrap();
            }
        }
        views
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn pinned_models_match_physical_enumeration_on_real_positions() {
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let far = Instant::now() + std::time::Duration::from_secs(3600);
        let views = late_views(&lex, &klv);
        assert!(views.len() >= 4, "{} views", views.len());
        let (mut exchanges, mut ran, mut kinds) = (0, 0, [0; 3]);
        for v in &views {
            let last = v.last.as_ref().unwrap();
            exchanges += usize::from(matches!(last.seen, Seen::Exchange(_)));
            let shape = Shape::of(last);
            let tiles = labels(&v.unseen);
            let pick = |i: usize| { let mut r = [0; 27]; r[tiles[i % tiles.len()]] += 1; r };
            // Pins of every kind and the splits of known tiles.
            let mut cases = vec![Pins::default(), Pins { known: pick(0), ..Pins::default() }, Pins { known: plus(&pick(2), &pick(5)), ..Pins::default() }];
            if shape.kept > 0 {
                cases.push(Pins { kept: pick(1), ..Pins::default() });
                cases.push(Pins { kept: pick(3), known: pick(6), ..Pins::default() });
            }
            if shape.drawn > 0 {
                cases.push(Pins { drawn: pick(4), ..Pins::default() });
                cases.push(Pins { kept: if shape.kept > 0 { pick(1) } else { [0; 27] }, drawn: pick(4), known: pick(7), ..Pins::default() });
            }
            for p in cases {
                if check(&p, &v.unseen, 7, Some(shape)).is_err() {
                    continue;
                }
                let case = format!("{:?} kept {} drawn {} known {}", last.seen, text(&p.kept), text(&p.drawn), text(&p.known));
                ran += 1;
                for (n, r) in kinds.iter_mut().zip([p.kept, p.drawn, p.known]) {
                    *n += usize::from(count(&r) > 0);
                }
                let support: Vec<Rack> = leaves(&v.unseen, 7).into_iter().filter(|r| minus(r, &p.total()).is_some()).collect();
                let bayes = PinnedRack::prepare_with(&lex, &klv, v, RackBelief::Bayesian(3.), &p, 11, far, 1 << 20);
                assert!(bayes.splits.iter().all(|s| matches!(&s.1, Split::Belief(b) if b.enumerated)), "{case}");
                let mut policy = Settings::default().policy;
                policy.temperature = 3.;
                let want = brute_bayes(&lex, &klv, last, &policy, &p);
                let mut sum = 0.;
                for r in &support {
                    let got = bayes.model_probability(r).unwrap();
                    let w = want.get(r).copied().unwrap_or(0.);
                    assert!((got - w).abs() < 1e-9 * w.max(1e-3), "{case}: {} brute {w} pinned {got}", text(r));
                    sum += got;
                }
                assert!((sum - 1.).abs() < 1e-9, "{case}: {sum}");
                // RackNet on the same root: a law over the same support that
                // conserves tiles and agrees with its sampler.
                let net = PinnedRack::prepare(&lex, &klv, v, RackBelief::RackNet, &p, 11, far);
                assert!(net.informed(), "{case}");
                let total: f64 = support.iter().map(|r| net.probability(r)).sum();
                assert!((total - 1.).abs() < 1e-9, "{case}: {total}");
                let mut rng = Rng::new(3);
                for _ in 0..2000 {
                    for model in [&bayes, &net] {
                        let r = model.sample(&mut rng);
                        assert!(count(&r) == 7 && minus(&r, &p.total()).is_some() && minus(&v.unseen, &r).is_some(), "{case}");
                        assert!(model.probability(&r) > 0., "{case}");
                    }
                }
            }
        }
        println!("{} views, {exchanges} exchanges, {ran} pin cases (kept {}, drawn {}, known {})", views.len(), kinds[0], kinds[1], kinds[2]);
        assert!(exchanges > 0 && ran >= 20 && kinds.iter().all(|&n| n >= 5));
    }
}
