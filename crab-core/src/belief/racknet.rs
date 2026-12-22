//! A tilted hypergeometric distribution over legal kept multisets. One
//! shared MLP scores the possible counts of each letter. The normalized
//! suffix table is computed once per root and reused for all worlds.
use super::{
    LastMove, Seen, count, physical_probability,
    single::{binomial, minus},
};
use crate::{
    Rack,
    klv::Klv,
    lanes::placed_tiles,
    movegen::{Action, Kwg, Prepared, best},
    player::Rng,
    referee::{self, Tile, VALUES},
};

pub const INPUTS: usize = 26;
pub const HIDDEN: usize = 16;
pub const OUTPUT: usize = (27 + INPUTS) * HIDDEN;
pub const PARAMETERS: usize = OUTPUT + 7 * HIDDEN;
pub type Weights = [f32; PARAMETERS];
pub type Energies = [[f64; 8]; 27];
// Learned weights, compiled in on purpose: the only learned data in the source
// tree (README, "Network weights"). Every larger network is a release asset.
static WEIGHTS: Weights = include!("racknet_weights.in");
/// The published NWL23 files, by SHA-256: the one list of files V1 and V2
/// accept. Both word graphs hold the same words of up to 15 letters, all
/// that fit on the board. The two leave tables were fitted apart. V1 and the
/// released V2 were fitted on the first of each.
/// `NWL23.kwg` as Macondo and as MAGPIE publish it.
pub const NWL23_KWG_SHA256: [[u8; 32]; 2] = [
    hex32("950492fe8d4c75ad5e595c756d10c5ec671a711fe5b21a5dd05eef63b21d688f"),
    hex32("3e74af981fdd974e107283f686da0fe4b7ec84ad0d825d444330c338c33b91ba"),
];
/// `NWL23.klv2` as MAGPIE and as Macondo publish it.
pub const NWL23_KLV_SHA256: [[u8; 32]; 2] = [
    hex32("8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"),
    hex32("c9526d6e2e4bd7735e9542dc257a337064ee776048c81773625c4bbfb18cb02a"),
];

/// Published NWL23 files, in any combination.
pub fn published_nwl23(kwg: &[u8; 32], klv: &[u8; 32]) -> bool {
    NWL23_KWG_SHA256.contains(kwg) && NWL23_KLV_SHA256.contains(klv)
}

/// 64 hex digits as 32 bytes; panics (at compile time for constants) on bad input.
pub const fn hex32(s: &str) -> [u8; 32] {
    const fn nibble(c: u8) -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => panic!("not a hex digit"),
        }
    }
    let b = s.as_bytes();
    assert!(b.len() == 64, "expected 64 hex digits");
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = nibble(b[2 * i]) << 4 | nibble(b[2 * i + 1]);
        i += 1;
    }
    out
}

/// Recover the public play score from the packed move. The referee checked
/// the words when played.
pub fn points(last: &LastMove) -> i32 {
    let Seen::Place(action, _) = last.seen else {
        return 0;
    };
    let board = last.board.map(|v| {
        (v != 0).then(|| Tile {
            letter: (v & 127) - 1,
            blank: v & 128 != 0,
        })
    });
    let referee::Action::Place(placed) = action.try_into().expect("legal placement") else {
        unreachable!()
    };
    referee::score(&board, &placed, |_| true).expect("legal observed placement")
}

pub struct Features {
    pub pool: Rack,
    pub k: usize,
    pub local: [[f32; INPUTS]; 27],
    /// Best static equity with the shown tiles plus one more of each tile.
    pub alternative: [f32; 27],
    /// The play's points.
    pub score: f32,
}
impl Features {
    /// Spread is in the opponent's orientation just before the play.
    pub fn new(lex: &Kwg, klv: &Klv, last: &LastMove, spread: i32) -> Self {
        Self::with_prepared(&Prepared::new(lex, &last.board), klv, last, spread)
    }

    /// As `new`, reusing the pre-move board's cross-checks.
    pub fn with_prepared(pre: &Prepared<'_>, klv: &Klv, last: &LastMove, spread: i32) -> Self {
        let shown = last.placed();
        let pool = minus(&last.unseen, &shown).unwrap();
        let k = 7 - last.draws();
        let n = count(&shown);
        let vowels = [0, 4, 8, 14, 20];
        let score = points(last) as f32;
        let mut geometry = [[0.; 4]; 27];
        let mut premium = 0.;
        let mut radius = 0.;
        if let Seen::Place(Action::Place(slots), _) = &last.seen {
            for (q, v) in placed_tiles(slots) {
                let t = if v & 128 != 0 { 26 } else { v as usize - 1 };
                let (lm, wm) = referee::premium(q as u8);
                radius += ((q / 15).abs_diff(7) + (q % 15).abs_diff(7)) as f32;
                premium += f32::from(lm + wm - 2);
                geometry[t][0] += (q / 15) as f32 / 14.;
                geometry[t][1] += (q % 15) as f32 / 14.;
                geometry[t][2] += f32::from(lm - 1) / 2.;
                geometry[t][3] += f32::from(wm - 1) / 2.;
            }
        }
        let pool_size = count(&pool);
        let shown_vowels = vowels.iter().map(|&i| shown[i]).sum::<u8>();
        let remaining_vowels = vowels.iter().map(|&i| pool[i]).sum::<u8>();
        let mut local = [[0.; INPUTS]; 27];
        let mut alternatives = [0f32; 27];
        for t in 0..27 {
            if pool[t] == 0 || k == 0 {
                continue;
            }
            // Could they have scored more with this additional letter?
            let mut rack = shown;
            rack[t] += 1;
            let mut one = [0; 27];
            one[t] = 1;
            let single = klv.leave_value(&one);
            let alternative = best::best(&pre, &rack, 0, |r| klv.leave_value(r));
            alternatives[t] = alternative.equity;
            let regret = (alternative.equity - score - single).clamp(0., 60.);
            let [row, col, lm, wm] = geometry[t];
            local[t] = [
                n as f32 / 7.,
                k as f32 / 7.,
                pool_size as f32 / 93.,
                f32::from(matches!(last.seen, Seen::Exchange(_))),
                f32::from(matches!(last.seen, Seen::Pass)),
                score / 50.,
                shown_vowels as f32 / 4.,
                shown[26] as f32,
                shown[t] as f32,
                pool[t] as f32 / 6.,
                VALUES[t] as f32 / 10.,
                single / 10.,
                f32::from(vowels.contains(&t)),
                regret / 20.,
                (regret / 5.).min(1.),
                pre.best_single_out(t as u8)
                    .map_or(0., |(_, s)| s as f32 / 40.),
                spread.clamp(-200, 200) as f32 / 100.,
                match last.seen {
                    Seen::Exchange(x) => x as f32 / 7.,
                    _ => 0.,
                },
                remaining_vowels as f32 / pool_size as f32,
                row,
                col,
                lm,
                wm,
                radius / (14 * n.max(1)) as f32,
                premium / 6.,
                pool[t] as f32 / referee::DISTRIBUTION[t] as f32,
            ];
        }
        Self { pool, k, local, alternative: alternatives, score }
    }

    pub fn forward(&self, w: &Weights, hidden: &mut [[f32; HIDDEN]; 27]) -> Law {
        Law::new(self.pool, self.k, self.energies(w, hidden))
    }

    fn energies(&self, w: &Weights, hidden: &mut [[f32; HIDDEN]; 27]) -> Energies {
        let mut theta = [[0.; 8]; 27];
        for t in 0..27 {
            if self.pool[t] == 0 {
                continue;
            }
            let h = &mut hidden[t];
            h.copy_from_slice(&w[t * HIDDEN..(t + 1) * HIDDEN]);
            for (i, &x) in self.local[t].iter().enumerate() {
                if x == 0. {
                    continue;
                }
                let start = (27 + i) * HIDDEN;
                for j in 0..HIDDEN {
                    h[j] += x * w[start + j];
                }
            }
            for z in h.iter_mut() {
                *z = z.max(0.);
            }
            // Zero copies fix the energy origin. Each further copy has an
            // independent learned increment, without a quadratic restriction.
            for c in 1..=self.k.min(self.pool[t] as usize) {
                let start = OUTPUT + (c - 1) * HIDDEN;
                let delta: f32 = (0..HIDDEN).map(|j| h[j] * w[start + j]).sum();
                theta[t][c] = theta[t][c - 1] + f64::from(delta);
            }
        }
        theta
    }
}

/// One calibration per kept count, plus a shared exchange calibration.
/// The two terms are the neural energy and the marginal log likelihood
/// ratio of the observed choice versus keeping zero copies of this tile.
pub type Blend = [[f64; 2]; 8];

/// Moves the probe racks of [`Combined`] list before they end: all 32 racks
/// after most plays, nearly all after an opening with one blank, and eight or
/// so after one with both.
const PROBE_MOVES: usize = 1 << 18;

pub struct Combined {
    pool: Rack,
    k: usize,
    pub group: usize,
    pub neural: Energies,
    pub choice: Energies,
    /// Racks the choice was read from.
    pub probes: u32,
}

impl Combined {
    pub fn new(lex: &Kwg, klv: &Klv, last: &LastMove, spread: i32) -> Self {
        use super::{Predictor, Scored, Settings, ways};
        let features = Features::new(lex, klv, last, spread);
        let neural = features.energies(&WEIGHTS, &mut [[0.; HIDDEN]; 27]);
        let policy = Settings::default().policy;
        let predictor = Predictor::new(lex, klv, last);
        let mut scored = Scored::default();
        // The same deterministic probes in training and play, independent
        // of the search RNG and of the hidden truth. Enumerate small pools.
        let h = last.hypotheses(32, &mut Rng::new(0x61219));
        let mut prior = [[0.; 8]; 27];
        let mut post = [[0.; 8]; 27];
        let mut total = 0.;
        // A play that shows both blanks can make every probe list tens of
        // thousands of moves: the probes end at a count of those, not of
        // racks, so that no search waits long for its first world.
        let (mut probes, mut listed) = (0u32, 0);
        for (rack, proposal) in &h.racks {
            if listed >= PROBE_MOVES {
                break;
            }
            predictor.score(rack, &mut scored);
            probes += 1;
            listed += scored.equities.len();
            for (gone, equity) in &scored.seen {
                let p = proposal * scored.part(&policy, rack, gone, *equity);
                // Pair the posterior with the same probes before scoring,
                // integrating hidden discards under uniform physical choice.
                let q = if scored.hidden {
                    proposal * ways(rack, gone) / binomial(7, last.draws())
                } else {
                    *proposal
                };
                total += p;
                for t in 0..27 {
                    let c = (rack[t] - gone[t]) as usize;
                    prior[t][c] += q;
                    post[t][c] += p;
                }
            }
        }
        let mut choice = [[0.; 8]; 27];
        if total > 0. {
            let scale = f64::from(probes) / total;
            // Both histograms are in proposal counts. An unseen count
            // backs off to neutral evidence, with stronger shrinkage on
            // rare counts. The DP still covers every physically legal leave.
            let smooth = if h.enumerated && probes as usize == h.racks.len() { 0. } else { 0.25 };
            for t in 0..27 {
                let ll = |j: usize| {
                    if prior[t][j] == 0. {
                        return 0.;
                    }
                    ((post[t][j] * scale + smooth) / (prior[t][j] / h.mass + smooth)).ln()
                };
                let zero = ll(0);
                for j in 1..=features.k.min(features.pool[t] as usize) {
                    choice[t][j] = ll(j) - zero;
                }
            }
        }
        let group = if matches!(last.seen, Seen::Exchange(_)) {
            0
        } else {
            features.k
        };
        Self {
            pool: features.pool,
            k: features.k,
            group,
            neural,
            choice,
            probes,
        }
    }

    pub fn law(&self, blend: &Blend) -> Law {
        let [a, b] = blend[self.group];
        let mut theta = [[0.; 8]; 27];
        for t in 0..27 {
            for j in 1..=self.k.min(self.pool[t] as usize) {
                theta[t][j] = a * self.neural[t][j] + b * self.choice[t][j];
            }
        }
        Law::new(self.pool, self.k, theta)
    }
}

pub struct Law {
    pub pool: Rack,
    pub k: usize,
    coeff: Energies,
    suffix: [[f64; 8]; 28],
}

impl Law {
    pub fn predict(lex: &Kwg, klv: &Klv, last: &LastMove, spread: i32) -> Self {
        static BLEND: Blend = include!("racknet_blend.in");
        if matches!(last.seen, Seen::Pass) {
            return Self::neural(lex, klv, last, spread);
        }
        Combined::new(lex, klv, last, spread).law(&BLEND)
    }

    pub fn neural(lex: &Kwg, klv: &Klv, last: &LastMove, spread: i32) -> Self {
        Features::new(lex, klv, last, spread).forward(&WEIGHTS, &mut [[0.; HIDDEN]; 27])
    }
    pub fn new(pool: Rack, k: usize, theta: Energies) -> Self {
        let mut law = Self {
            pool,
            k,
            coeff: [[0.; 8]; 27],
            suffix: [[0.; 8]; 28],
        };
        law.suffix[27][0] = 1.;
        for t in (0..27).rev() {
            let limit = k.min(pool[t] as usize);
            for j in 0..=limit {
                law.coeff[t][j] = binomial(pool[t] as usize, j) * theta[t][j].exp();
            }
            for r in 0..=k {
                law.suffix[t][r] = (0..=r.min(limit)).map(|j| law.mass(t, r, j)).sum();
            }
        }
        law
    }
    pub fn probability(&self, kept: &Rack) -> f64 {
        if count(kept) != self.k || minus(&self.pool, kept).is_none() {
            return 0.;
        }
        (0..27)
            .map(|t| self.coeff[t][kept[t] as usize])
            .product::<f64>()
            / self.suffix[0][self.k]
    }
    pub fn mixed_probability(&self, kept: &Rack) -> f64 {
        if count(kept) != self.k {
            return 0.;
        }
        (1. - super::UNIFORM_SHARE) * self.probability(kept)
            + super::UNIFORM_SHARE * physical_probability(&self.pool, kept)
    }
    /// Tiles kept, and the pool they came from.
    pub fn kept_size(&self) -> usize {
        self.k
    }
    pub fn pool(&self) -> &Rack {
        &self.pool
    }
    /// This law given that `kept` physical tiles were kept and `avoid`
    /// physical tiles were not: the law of the other kept tiles over
    /// `pool - kept - avoid`, with each count's energy read at its full kept
    /// count, and the probability of the event (the ratio of normalizers).
    /// `None` when the pins do not fit the pool or the keep.
    pub fn pinned(&self, kept: &Rack, avoid: &Rack) -> Option<(Self, f64)> {
        let pool = minus(&minus(&self.pool, kept)?, avoid)?;
        let k = self.k.checked_sub(count(kept))?;
        let mut theta = [[0.; 8]; 27];
        for t in 0..27 {
            for j in 0..=k.min(pool[t] as usize) {
                let at = kept[t] as usize + j;
                let c = binomial(self.pool[t] as usize, at);
                theta[t][j] = if c > 0. { (self.coeff[t][at] / c).ln() } else { f64::NEG_INFINITY };
            }
        }
        let law = Self::new(pool, k, theta);
        let ratio = law.suffix[0][k] / self.suffix[0][self.k];
        Some((law, ratio))
    }
    fn mass(&self, t: usize, r: usize, j: usize) -> f64 {
        self.coeff[t][j] * self.suffix[t + 1][r - j]
    }
    pub fn sample_kept(&self, rng: &mut Rng) -> Rack {
        let mut rack = [0; 27];
        let mut r = self.k;
        for t in 0..27 {
            if r == 0 {
                break;
            }
            let limit = r.min(self.pool[t] as usize);
            if limit == 0 {
                continue;
            }
            let mut u = (rng.next() >> 11) as f64 / (1u64 << 53) as f64 * self.suffix[t][r];
            for j in 0..=limit {
                u -= self.mass(t, r, j);
                if u < 0. || j == limit {
                    rack[t] = j as u8;
                    r -= j;
                    break;
                }
            }
        }
        debug_assert_eq!(r, 0);
        rack
    }
    pub fn sample_rack(&self, rng: &mut Rng) -> Rack {
        let kept = self.sample_kept(rng);
        self.refill(kept, rng)
    }
    /// Draw the replacements uniformly from the complement of the keep.
    pub fn refill(&self, kept: Rack, rng: &mut Rng) -> Rack {
        // A uniformly hidden discard conditional on the keep gives this
        // same marginal refill law when replacements precede its return.
        let mut rack = kept;
        for n in self.k..7 {
            let mut i = rng.below(count(&self.pool) - n);
            for (t, k) in rack.iter_mut().enumerate() {
                let left = (self.pool[t] - *k) as usize;
                if i < left {
                    *k += 1;
                    break;
                }
                i -= left;
            }
        }
        rack
    }
    /// Exact NLL derivative for each entry of the energy table.
    pub fn gradient(&self, kept: &Rack) -> Energies {
        let mut g = [[0.; 8]; 27];
        let mut reach = [0.; 8];
        reach[self.k] = 1.;
        for t in 0..27 {
            g[t][kept[t] as usize] -= 1.;
            let mut next = [0.; 8];
            for (r, &p) in reach[..=self.k].iter().enumerate() {
                if p == 0. {
                    continue;
                }
                for j in 0..=r.min(self.pool[t] as usize) {
                    let q = p * self.mass(t, r, j) / self.suffix[t][r];
                    next[r - j] += q;
                    g[t][j] += q;
                }
            }
            reach = next;
        }
        g
    }
}

/// The exact DP law as an SNIS proposal: the production impl of the shared
/// trait. Pins read the exact pinned DP; the unpinned path draws exactly as
/// `sample_kept`.
impl super::LeaveModel for Law {
    fn kept_size(&self) -> usize { self.k }
    fn pool(&self) -> &Rack { &self.pool }
    fn log_p(&self, leave: &Rack) -> f64 { self.probability(leave).ln() }
    fn sample_rest(&self, kept: &Rack, avoid: &Rack, rng: &mut Rng) -> (Rack, f64) {
        if kept == &[0; 27] && avoid == &[0; 27] {
            let leave = self.sample_kept(rng);
            return (leave, self.probability(&leave).ln());
        }
        let (law, _) = self.pinned(kept, avoid).expect("pins fit the pool");
        let rest = law.sample_kept(rng);
        (rest, law.probability(&rest).ln())
    }
    fn log_q_rest(&self, kept: &Rack, avoid: &Rack, rest: &Rack) -> f64 {
        if kept == &[0; 27] && avoid == &[0; 27] {
            return self.probability(rest).ln();
        }
        self.pinned(kept, avoid).map_or(f64::NEG_INFINITY, |(law, _)| law.probability(rest).ln())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::belief::{physical_probability, single::leaves};

    fn pool() -> Rack {
        let mut p = [0; 27];
        p[0] = 3;
        p[4] = 2;
        p[18] = 3;
        p[26] = 1;
        p
    }

    /// An opponent's best opening with these tiles, and an observer who
    /// holds AEINRST.
    fn opening(kwg: &Kwg, tiles: &[usize]) -> LastMove {
        let mut used = [0; 27];
        tiles.iter().for_each(|&t| used[t] += 1);
        let mut top = None;
        for lane in 0..30 {
            Prepared::new(kwg, &[0; 225]).walk_lane(lane, used, |a, s, left: Rack| {
                if left == [0; 27] && top.is_none_or(|(_, b)| s > b) {
                    top = Some((a, s));
                }
            });
        }
        let mut unseen = referee::DISTRIBUTION;
        [0, 4, 8, 13, 17, 18, 19].iter().for_each(|&t| unseen[t] -= 1);
        LastMove::new([0; 225], unseen, 86, Seen::Place(top.unwrap().0, used)).unwrap()
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_play_with_both_blanks_is_read_from_fewer_racks_and_scored_the_same() {
        use crate::belief::{Predictor, Scored};
        let (Ok(kwg), Ok(klv)) = (std::env::var("CRAB_KWG"), std::env::var("CRAB_KLV")) else { return };
        let kwg = Kwg::from_bytes(&std::fs::read(kwg).unwrap()).unwrap();
        let klv = Klv::from_bytes(&std::fs::read(klv).unwrap()).unwrap();
        for (tiles, racks) in [(&[26, 26][..], 4..17), (&[26, 18][..], 24..33), (&[4, 8, 17, 18][..], 32..33)] {
            let last = opening(&kwg, tiles);
            let c = Combined::new(&kwg, &klv, &last, 0);
            assert!(racks.contains(&c.probes), "{tiles:?}: {} racks", c.probes);
            // Every move of a rack, with the leave value looked up anew.
            let (predictor, prepared, mut scored) = (Predictor::new(&kwg, &klv, &last), Prepared::new(&kwg, &last.board), Scored::default());
            for (rack, _) in &last.hypotheses(3, &mut Rng::new(7)).racks {
                predictor.score(rack, &mut scored);
                let mut plain = Vec::new();
                for lane in 0..30 {
                    prepared.walk_lane(lane, *rack, |_, score, leave: Rack| plain.push((score as f32 + klv.leave_value(&leave)).to_bits()));
                }
                assert!(plain.len() > 100 && !scored.seen.is_empty());
                assert_eq!(scored.equities.iter().take(plain.len()).map(|e| e.to_bits()).collect::<Vec<_>>(), plain);
            }
        }
    }

    #[test]
    fn sampled_refill_matches_marginalizing_every_feasible_keep() {
        let p = pool();
        let mut theta = [[0.; 8]; 27];
        theta[0][1] = -0.5;
        theta[0][2] = -1.6;
        theta[26][1] = 1.7;
        let law = Law::new(p, 3, theta);
        let mut rng = Rng::new(0x181);
        let mut observed = std::collections::BTreeMap::new();
        for _ in 0..30000 {
            let rack = law.sample_rack(&mut rng);
            assert_eq!(count(&rack), 7);
            assert!(minus(&p, &rack).is_some());
            *observed.entry(rack).or_insert(0) += 1;
        }
        let mut sum = 0.;
        for rack in leaves(&p, 7) {
            let expected = leaves(&rack, 3)
                .iter()
                .map(|l| {
                    law.probability(l)
                        * physical_probability(&minus(&p, l).unwrap(), &minus(&rack, l).unwrap())
                })
                .sum::<f64>();
            sum += expected;
            let freq = f64::from(*observed.get(&rack).unwrap_or(&0)) / 30000.;
            assert!(
                (expected - freq).abs() < 6. * (expected * (1. - expected) / 30000.).sqrt() + 1e-4
            );
        }
        assert!((sum - 1.).abs() < 1e-12);

        // Merged case: normalized_with_duplicates_blanks_and_all_keep_sizes
        {
                let p = pool();
                for k in 0..=7 {
                    let law = Law::new(p, k, [[0.; 8]; 27]);
                    let mut sum = 0.;
                    for l in leaves(&p, k) {
                        let mass = law.probability(&l);
                        assert!((mass - physical_probability(&p, &l)).abs() < 1e-12);
                        sum += mass;
                    }
                    assert!((sum - 1.).abs() < 1e-12);
                }
        }

        // Merged case: exact_gradient_agrees_with_central_differences
        {
                let p = pool();
                let mut target = [0; 27];
                target[0] = 2;
                target[18] = 1;
                target[26] = 1;
                let params: Energies =
                    std::array::from_fn(|i| std::array::from_fn(|j| (i * j * j) as f64 / 70.));
                let g = Law::new(p, 4, params).gradient(&target);
                for i in 0..27 {
                    for c in 0..=p[i] as usize {
                        let loss = |delta| {
                            let mut x = params;
                            x[i][c] += delta;
                            -Law::new(p, 4, x).probability(&target).ln()
                        };
                        let numerical = (loss(1e-5) - loss(-1e-5)) / 2e-5;
                        assert!((g[i][c] - numerical).abs() < 1e-7, "parameter {i} {c}");
                    }
                }
        }


        // Merged case: traced_proposal_draws_exactly_as_the_racknet_belief
        // (a traced SNIS world consumes the RNG exactly as the racknet belief)
        {
        use crate::belief::{LastMove, UNIFORM_SHARE, snis::Proposal, single::draw};
        let p = pool();
        let mut theta = [[0.; 8]; 27];
        theta[0][1] = 0.8;
        theta[26][1] = -1.1;
        let last = LastMove::new([0; 225], p, 2, Seen::Pass).unwrap();
        let proposal = Proposal::new(Box::new(Law::new(p, 3, theta)), &last);
        let law = Law::new(p, 3, theta);
        let mut uniform = 0;
        for seed in 0..4000 {
            let (mut a, mut b) = (Rng::new(seed), Rng::new(seed));
            let traced = proposal.sample(&mut a);
            let rack = if (b.next() >> 11) as f64 / ((1u64 << 53) as f64) < UNIFORM_SHARE {
                uniform += 1;
                draw(&p, 7, &mut b)
            } else {
                law.sample_rack(&mut b)
            };
            assert_eq!(traced.rack, rack);
            assert_eq!(a.next(), b.next());
            assert_eq!(count(&traced.leave), 3);
            assert!(minus(&traced.rack, &traced.leave).is_some());
        }
        assert!(uniform > 100);
        // A frozen posterior's world keeps a scored leave and a whole rack.
        let mut book = crate::belief::snis::WorldBook::default();
        let mut rng = Rng::new(5);
        let worlds: Vec<_> = (0..64).map(|_| proposal.sample(&mut rng)).collect();
        let early: Vec<_> = worlds.iter().map(|w| w.leave).collect();
        book.record(&worlds, &vec![0.; 64]);
        let particles = book.freeze();
        for _ in 0..500 {
            let t = proposal.sample_particle(&particles, &mut rng);
            assert!(early.contains(&t.leave) && !t.scored);
            assert_eq!(count(&t.rack), 7);
            assert!(minus(&t.rack, &t.leave).is_some() && minus(&p, &t.rack).is_some());
        }
        }
    }
}
