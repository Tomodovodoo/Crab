//! Paired top-two allocation for a single frozen root field.
use super::{Candidate, Evaluation, PipelineTiming};
use crate::{klv::Klv, movegen::{Kwg, words::ReplyMap}, player::{Choice, View}};
use std::{sync::OnceLock, time::{Duration, Instant}};

/// A player may spend up to three ordinary grants on a contested turn. The
/// caller's absolute dispatch deadline always takes precedence.
#[derive(Clone, Copy)]
pub struct TurnClock {
    soft: Instant,
    hard: Instant,
    price_per_second: f64,
}

impl TurnClock {
    pub fn new(start: Instant, remaining: Duration, bag: usize, price_per_second: f64) -> Self {
        assert!(price_per_second.is_finite() && price_per_second > 0.);
        let turns = 4. + bag.div_ceil(9) as f64;
        let spendable = remaining.saturating_sub(Duration::from_millis(100));
        let ordinary = remaining.mul_f64(0.75 / turns).min(spendable);
        Self {
            soft: start + ordinary,
            hard: start + ordinary.saturating_mul(3).min(spendable),
            price_per_second,
        }
    }

    pub fn deadline(self) -> Instant { self.hard }
}

#[derive(Clone, Copy)]
pub struct Options<'a> {
    pub clock: Option<TurnClock>,
    pub replies: Option<&'a ReplyMap>,
    /// Deals per adaptive decision, independent of CPU workers and device rows.
    pub packet: std::num::NonZeroU16,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Self { clock: None, replies: None, packet: std::num::NonZeroU16::new(32).unwrap() }
    }
}

impl Options<'_> {
    /// Two finalists generate two branches per deal. Freeze their identities
    /// for two production blocks so the second can be built during inference
    /// on the first. Finite-work replays retain the registered 32-deal cadence.
    pub fn for_device(world_limit: u64, batch: usize) -> Self {
        let mut options = Self::default();
        if world_limit == u64::MAX {
            let rows = u16::try_from(batch).unwrap_or(u16::MAX);
            options.packet = options.packet.max(std::num::NonZeroU16::new(rows)
                .expect("device batch must be positive"));
        }
        options
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stop {
    #[default]
    Deadline,
    DealLimit,
    OnlyCandidate,
    Separated,
    ClockPrice,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    pub stop: Stop,
    pub full_deals: u64,
    pub pair_deals: u64,
    pub packets: u64,
    /// Distinct arms that completed at least one post-scout deal as challenger.
    pub challengers: usize,
    /// Accepted packets whose predicted finish crosses the soft grant.
    pub extension_packets: u64,
    /// Largest directly observed rival-minus-winner gap on shared deals.
    pub closest_rival: Option<Comparison>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Comparison {
    /// Indices in the caller's original field.
    pub winner: usize,
    pub rival: usize,
    pub shared_deals: u64,
    pub rival_minus_winner: f64,
    pub standard_error: Option<f64>,
}

/// Native D6 rollout and a supplied admission field. A finite limit counts
/// physical deals, including scout deals shared by the whole field.
pub fn search(lex: &Kwg, klv: &Klv, view: &View, field: Vec<Candidate>, seed: u64,
    until: Instant, limit: u64, workers: &rayon::ThreadPool, options: Options<'_>,
) -> (Choice, Report) {
    let report = OnceLock::new();
    let timing = PipelineTiming::default();
    let choice = super::search_batched_timed(lex, klv, view, field, seed, until, limit,
        workers, super::DEEP, Evaluation::TopTwo(options, &report), Some(&timing),
        |_, _| (), |_, _, _, _| unreachable!());
    (choice, report.into_inner().expect("native allocator produced its receipt"))
}

#[derive(Default, Clone, Copy)]
struct Gap {
    n: u64,
    mean: f64,
    m2: f64,
}

impl Gap {
    fn add(&mut self, difference: f64) {
        self.n += 1;
        let delta = difference - self.mean;
        self.mean += delta / self.n as f64;
        self.m2 += delta * (difference - self.mean);
    }

    fn variance(self) -> f64 {
        self.m2.max(0.) / (self.n - 1) as f64
    }
}

pub(super) struct Evidence {
    k: usize,
    live: Vec<bool>,
    retirement: Vec<Retirement>,
    scout_leader: usize,
    scout_prior_variance: f64,
    // At (j,i), i < j, store the distribution of Y_j - Y_i.
    gaps: Vec<Gap>,
}

/// Under the null that this arm is optimal, any opponent chosen before the
/// deal has conditional expected advantage <= 0. Bet only past information.
#[derive(Clone, Copy, Default)]
struct Retirement {
    sum: f64,
    sum_squares: f64,
    log_wealth: f64,
}

impl Retirement {
    fn observe(&mut self, disadvantage: f64) {
        let stake = ((0.5 + self.sum) / (1. + self.sum_squares)).clamp(0., 0.9);
        self.log_wealth += (stake * disadvantage).ln_1p();
        self.sum += disadvantage;
        self.sum_squares += disadvantage * disadvantage;
    }
}

pub const SCOUT: u64 = 8;

impl Evidence {
    pub(super) fn new(k: usize) -> Self {
        Self { k, live: vec![true; k], retirement: vec![Retirement::default(); k],
            scout_leader: 0, scout_prior_variance: 1.,
            gaps: vec![Gap::default(); k * (k - 1) / 2] }
    }

    fn index(a: usize, b: usize) -> usize {
        let (lo, hi) = (a.min(b), a.max(b));
        hi * (hi - 1) / 2 + lo
    }

    pub(super) fn observe(&mut self, arms: &[usize], value: impl Fn(usize) -> f64) {
        for (x, &a) in arms.iter().enumerate() {
            if arms.len() > 1 {
                // The first input arm is the scout reference. On finalist
                // deals each arm bets against the other. Neither reference
                // depends on a value from the current deal.
                let reference = usize::from(x == 0);
                self.retirement[a].observe(value(reference) - value(x));
            }
            for (y, &b) in arms[..x].iter().enumerate() {
                let d = value(x) - value(y);
                self.gaps[Self::index(a, b)].add(if a > b { d } else { -d });
            }
        }
        if arms.len() == self.k && self.k >= 2 && self.gaps[0].n == SCOUT {
            // One pseudo-observation at the field's observed paired scale.
            // Keep a minimum scale equal to a unit shock diluted over the
            // scout plus one deal. This is a scheduling heuristic only.
            let pooled = self.gaps.iter().map(|g| g.variance()).sum::<f64>()
                / self.gaps.len() as f64;
            self.scout_prior_variance = pooled.max(1. / ((SCOUT + 1) as f64).powi(2));
        }
        if arms.len() == self.k && self.k > 2 {
            let anchor = arms[0];
            let mut best = 0.;
            self.scout_leader = anchor;
            for &i in &arms[1..] {
                let gap = self.against(i, anchor).mean;
                if gap > best {
                    best = gap;
                    self.scout_leader = i;
                }
            }
        }
    }

    fn against(&self, rival: usize, arm: usize) -> Gap {
        let mut g = self.gaps[Self::index(rival, arm)];
        if rival < arm { g.mean = -g.mean; }
        g
    }

    fn worst_rival(&self, arm: usize, live_only: bool) -> Option<(usize, Gap)> {
        let mut worst: Option<(usize, Gap)> = None;
        for i in 0..self.k {
            if i == arm || (live_only && !self.live[i]) { continue; }
            let candidate = self.against(i, arm);
            if worst.is_none_or(|(_, g)| candidate.mean > g.mean) { worst = Some((i, candidate)); }
        }
        worst
    }

    // Prim's maximum spanning tree, weighted by number of joint deals.
    // A weaker edge cannot replace a stronger one on a cycle. On ties
    // retain the earlier parent, initially the full-field scout leader.
    fn scores(&self) -> Vec<f64> {
        let root = self.scout_leader;
        let mut scores = vec![0.; self.k];
        let mut visited = vec![false; self.k];
        let mut parent = vec![root; self.k];
        let mut weight = vec![0; self.k];
        let mut next = root;
        for _ in 1..self.k {
            visited[next] = true;
            let mut child = None;
            for i in 0..self.k {
                if visited[i] { continue; }
                let n = self.against(i, next).n;
                if n > weight[i] {
                    weight[i] = n;
                    parent[i] = next;
                }
                if child.is_none_or(|j: usize| weight[i] > weight[j]) {
                    child = Some(i);
                }
            }
            let i = child.expect("a spanning tree has an unvisited vertex");
            scores[i] = scores[parent[i]] + self.against(i, parent[i]).mean;
            next = i;
        }
        scores
    }

    pub(super) fn order(&self) -> Vec<usize> {
        let scores = self.scores();
        let mut order: Vec<_> = (0..self.k).collect();
        order.sort_by(|&a, &b| self.live[b].cmp(&self.live[a])
            .then_with(|| scores[b].partial_cmp(&scores[a]).unwrap()));
        order
    }

    pub(super) fn comparison(&self, winner: usize) -> Option<Comparison> {
        self.worst_rival(winner, true).or_else(|| self.worst_rival(winner, false)).map(|(rival, gap)| {
            Comparison { winner, rival, shared_deals: gap.n, rival_minus_winner: gap.mean,
                standard_error: (gap.n > 1).then(|| (gap.variance() / gap.n as f64).sqrt()) }
        })
    }

    /// Ville's inequality protects a fixed optimal arm at level 0.05 across
    /// the whole turn. Stopping with one survivor inherits that guarantee.
    pub(super) fn prune(&mut self, changed: &[usize]) {
        let mut remaining = self.live.iter().filter(|&&live| live).count();
        for &i in changed {
            if remaining > 1 && self.live[i] && self.retirement[i].log_wealth >= 20f64.ln() {
                self.live[i] = false;
                remaining -= 1;
            }
        }
    }

    pub(super) fn select(&self, deals: u64, packet: u64,
        clock_cost: Option<f64>,
    ) -> Result<[usize; 2], Stop> {
        let scores = self.scores();
        let leader = (0..self.k).filter(|&i| self.live[i]).reduce(|a, b| {
            if scores[b] > scores[a] { b } else { a }
        }).expect("at least one live arm");
        let mut challenger = None;
        let mut highest = f64::NEG_INFINITY;
        for i in 0..self.k {
            if i == leader || !self.live[i] { continue; }
            let g = self.against(i, leader);
            debug_assert!(g.n >= 2);
            let gap = scores[i] - scores[leader];
            let n = g.n as f64;
            let se = (g.m2.max(0.) + self.scout_prior_variance).sqrt() / n;
            let priority = if clock_cost.is_some() {
                let movement = se * (packet as f64 / (n + packet as f64)).sqrt();
                // Upper estimate for the normal one-step knowledge gradient:
                // E[(sZ-|gap|)+] <= s phi(|gap|/s).
                movement * (-0.5 * (gap / movement).powi(2)).exp()
                    / (2. * std::f64::consts::PI).sqrt()
            } else {
                gap + (2. * (1. + deals as f64).ln()).sqrt() * se
            };
            if priority > highest {
                highest = priority;
                challenger = Some(i);
            }
        }
        let other = challenger.ok_or(Stop::Separated)?;
        if clock_cost.is_some_and(|cost| highest <= cost) {
            return Err(Stop::ClockPrice);
        }
        Ok([leader, other])
    }
}

impl TurnClock {
    pub(super) fn packet_cost(self, now: Instant, seconds: f64) -> Option<f64> {
        (now + Duration::from_secs_f64(seconds) >= self.soft)
            .then_some(self.price_per_second * seconds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuous_scout_keeps_packets_on_close_finalists() {
        let arms: Vec<_> = (0..64).collect();
        let mut e = Evidence::new(arms.len());
        // Trial contrasts to arm zero have sample SD 0.064 in the scout.
        // Add common variation to the level of every return on the deal.
        let value = |deal: u64, arm: usize| {
            let level = if deal % 4 < 2 { 0.65 } else { 0.55 };
            if arm == 0 { return level; }
            let contrast = if (arm as u64 + deal) % 2 == 0 { 0.06 } else { -0.06 };
            let deficit = if arm == 1 { 0.002 } else { 0.20 };
            level + contrast - deficit
        };
        for deal in 0..SCOUT { e.observe(&arms, |i| value(deal, i)); }
        e.prune(&arms);
        assert!(e.live.iter().all(|&live| live));
        let pair = e.select(SCOUT, 128, None).unwrap();
        assert_eq!(pair, [0, 1]);
        for deal in SCOUT..SCOUT + 128 { e.observe(&pair, |i| value(deal, pair[i])); }
        e.prune(&pair);
        let n = SCOUT + 128;
        // Both allocation and extension used to prefer a 0.20-MP loser.
        assert_eq!(e.select(n, 128, None), Ok(pair));
        assert_eq!(e.select(n, 128, Some(0.00005)), Ok(pair));
        assert_eq!(e.select(n, 128, Some(0.002)), Err(Stop::ClockPrice));

        // Merged case: paired_differences_cancel_common_shocks_and_reverse_sign
        {
                let mut e = Evidence::new(3);
                for i in 0..SCOUT {
                    let shock = if i % 2 == 0 { 0. } else { 0.5 };
                    let row = [shock, shock + 0.25, shock + 0.125];
                    e.observe(&[0, 1, 2], |j| row[j]);
                }
                // A different pair saw exclusively low-valued deals. Its best move
                // still beats the unobserved third arm on their shared scout.
                for _ in 0..64 {
                    e.observe(&[1, 0], |j| [0.25, 0.][j]);
                }
                assert_eq!(e.order(), [1, 2, 0]);
                assert_eq!(e.against(0, 1).mean, -0.25);
                assert_eq!(e.against(1, 0).variance(), 0.);
                assert_eq!(e.comparison(1), Some(Comparison { winner: 1, rival: 2,
                    shared_deals: SCOUT, rival_minus_winner: -0.125, standard_error: Some(0.) }));
                assert_eq!(e.select(72, 32, None), Ok([1, 2]));
                assert_eq!(e.select(72, 32, Some(1.)), Err(Stop::ClockPrice));
        }

        // Merged case: scout_edge_cannot_reverse_a_heavily_sampled_finalist_pair
        {
                let (b, c, a) = (0, 1, 2);
                let mut e = Evidence::new(3);
                for i in 0..SCOUT {
                    let noise = if i % 2 == 0 { 0.35 } else { -0.35 };
                    e.observe(&[b, c, a], |j| [0.50, 0.45, 0.41 + noise][j]);
                }
                e.prune(&[b, c, a]);
                assert_eq!(e.select(SCOUT, 32, None), Ok([b, a]));
                // Replay the reported edge history. The search is free to revisit
                // C earlier; a deadline here must nevertheless reflect the B/A tape.
                for i in 0..1000 {
                    let noise = if i % 2 == 0 { 0.40 } else { -0.40 };
                    e.observe(&[b, a], |j| [0.50, 0.52 + noise][j]);
                }
                e.prune(&[b, a]);
                assert!(e.live.iter().all(|&live| live));
                assert!(e.against(c, a).mean > e.against(a, b).mean);
                assert!(e.against(a, b).mean > 0.);
                assert_eq!(e.order(), [a, b, c]);
                assert_eq!(e.select(SCOUT + 1000, 32, None), Ok([a, c]));
        }

        // Merged case: strong_scout_reference_retires_dominated_arms_at_full_width
        {
                let arms: Vec<_> = (0..64).collect();
                let mut e = Evidence::new(arms.len());
                for _ in 0..SCOUT {
                    e.observe(&arms, |i| if i == 0 { 0.95 } else { 0.05 });
                }
                e.prune(&arms);
                assert!(e.live[0]);
                assert_eq!(e.select(SCOUT, 32, None), Err(Stop::Separated));
        }

        // Merged case: identical_paired_values_never_fund_retirement
        {
                let mut e = Evidence::new(2);
                for i in 0..128 {
                    e.observe(&[1, 0], |_| (i % 2) as f64);
                    e.prune(&[1, 0]);
                }
                assert_eq!(e.select(128, 32, None), Ok([0, 1]));
        }

        // Merged case: fair_sign_tapes_respect_the_anytime_retirement_budget
        {
                let paths = 1u32 << 12;
                let mut crossings = 0;
                for path in 0..paths {
                    let mut bet = Retirement::default();
                    for bit in 0..12 {
                        let d = if path & (1 << bit) == 0 { -1. } else { 1. };
                        bet.observe(d);
                        if bet.log_wealth >= 20f64.ln() {
                            crossings += 1;
                            break;
                        }
                    }
                }
                assert!(crossings > 0 && crossings * 20 <= paths);
        }

        // Merged case: clock_prices_only_packets_extending_past_the_soft_grant
        {
                let start = Instant::now();
                let clock = TurnClock::new(start, Duration::from_secs(60), 45, 0.01);
                assert_eq!(clock.deadline() - start, Duration::from_secs(15));
                assert_eq!(clock.packet_cost(start, 1.), None);
                assert_eq!(clock.packet_cost(start + Duration::from_secs(4), 1.), Some(0.01));
                let spent = TurnClock::new(start, Duration::from_millis(80), 0, 0.01);
                assert_eq!(spent.deadline(), start);
        }

    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn recorded_reply_map_matches_every_legal_action_and_common_scout_matches_d6() {
        use crate::{movegen::{Action, Prepared, words::CommonReplies}, referee::DISTRIBUTION};
        let load = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&load("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&load("CRAB_KLV")).unwrap();
        // cross-tables:55256 ply 1, tools/fixtures/position.json.
        let mut v = View { board: [0; 225], rack: [0; 27], unseen: DISTRIBUTION,
            opponent_rack_size: 7, scores: [0, 20], scoreless: 0, last: None };
        for (i, c) in b"GABY".iter().copied().enumerate() {
            v.board[(6 + i) * 15 + 7] = c - b'A' + 1;
            v.unseen[usize::from(c - b'A')] -= 1;
        }
        for c in b"AEFHUUY".iter().copied() {
            v.rack[usize::from(c - b'A')] += 1;
            v.unseen[usize::from(c - b'A')] -= 1;
        }
        let board = Prepared::new(&lex, &v.board);
        let credits = std::array::from_fn(|q| ((q * 11) % 17) as i8 - 8);
        let map = ReplyMap::new([credits, [0; 225], credits.map(|v| -v)], 10, 2);
        assert!(map.at(10, 82).is_none());
        assert!(map.at(-30, 1).is_none());
        let mut blank = v.rack;
        blank[0] -= 1;
        blank[26] += 1;
        for rack in [v.rack, blank] {
            let replies = CommonReplies::new(&rack, &klv);
            for bag in [6, 82] {
                for sign in [-1, 1] {
                    let plane = map.at(20 * sign, bag).unwrap();
                    let best = replies.best_mapped(&board, bag, plane);
                    let mut reference = Vec::new();
                    crate::player::evaluate(&lex, &klv, &v.board, &rack, bag, None, |action, score, raw| {
                        let credit: i32 = match action {
                            Action::Place(slots) => crate::lanes::placed_tiles(&slots)
                                .map(|(q, _)| -sign * i32::from(credits[q])).sum(),
                            _ => 0,
                        };
                        // This plane has at least seven +8 squares of either sign.
                        reference.push((raw - (56 - credit) as f32 * 0.25, action, score));
                    });
                    reference.sort_by(|a,b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    assert_eq!((best.equity, best.action, best.score), reference[0]);
                }
            }
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let field = crate::player::shortlist(&lex, &klv, &v, 4);
        let deadline = Instant::now() + Duration::from_secs(60);
        let native = crate::player::cutoff::search_deep_field(&lex, &klv, &v, field.clone(),
            7159, deadline, SCOUT, &pool);
        let (scout, report) = search(&lex, &klv, &v, field, 7159, deadline, SCOUT,
            &pool, Options::default());
        assert_eq!((report.full_deals, report.pair_deals), (SCOUT, 0));
        for (a, b) in scout.candidates.iter().zip(native.candidates) {
            assert_eq!((a.action, a.mean.to_bits(), a.samples), (b.action, b.mean.to_bits(), SCOUT));
        }
    }
}
