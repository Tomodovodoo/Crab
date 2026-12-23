//! Cumulative paired-SE racing on one common-world stream.
//!
//! The whole field plays a warmup block of common worlds. Each later round gives the
//! survivors the next unseen block from the same stream, so no world is scored twice
//! and every comparison is paired. After a round, an arm whose paired deficit to the
//! leader exceeds `z` standard errors is cut. The cut is never gentler than successive
//! halving at the same round, so the race can only cut harder or stop sooner.
use super::{
    Horizon, InFlight, Leaf, Scorer, Slots, Valuation,
    reply::{self, Outcome, ReplySearch},
};
use crate::{
    klv::Klv,
    movegen::Kwg,
    player::{Candidate, Choice, View, cutoff::PipelineTiming},
};
use std::{sync::atomic::Ordering::Relaxed, time::Instant};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RaceRule {
    /// Net-evaluation cap for the whole turn.
    pub cap: u64,
    /// Share of the cap the warmup may spend on the full field. Later rounds play
    /// blocks of the same number of worlds.
    pub warmup_share: f64,
    /// Prune when the leader's paired lead exceeds `z` standard errors.
    pub z: f64,
    /// Stop when the leader's lead over the runner-up exceeds this many standard errors.
    pub stop_se: f64,
    /// No arm is pruned on fewer common worlds.
    pub min_prune_worlds: usize,
    /// Below this, every pair uses the variance pooled over all live pairs.
    pub pair_se_worlds: usize,
    /// The early stop needs at least this many common worlds.
    pub early_stop_worlds: usize,
    /// Floor on the per-world standard deviation of a paired difference, in MP.
    pub sd_floor: f64,
    /// Stop after this many rounds. Diagnostics only; play leaves it unset.
    pub max_rounds: Option<u32>,
}

impl RaceRule {
    pub const fn self_play(cap: u64) -> Self {
        Self {
            cap,
            warmup_share: 0.5,
            z: 1.75,
            stop_se: 3.,
            min_prune_worlds: 4,
            pair_se_worlds: 8,
            early_stop_worlds: 8,
            sd_floor: 0.05,
            max_rounds: None,
        }
    }

    pub const fn match_play(cap: u64) -> Self {
        let mut rule = Self::self_play(cap);
        rule.z = 2.;
        rule
    }

    /// Worlds per block for `arms` candidates at `branch_cost` evaluations each.
    pub fn block_worlds(&self, arms: usize, branch_cost: u64) -> u64 {
        let share = (self.cap as f64 * self.warmup_share) as u64;
        (share / (arms as u64 * branch_cost).max(1)).max(1)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct RaceReport {
    pub block_worlds: u64,
    /// Common worlds the leader played.
    pub worlds: u64,
    pub rounds: u32,
    pub survivors: usize,
    pub early_stop: bool,
    pub evaluations: u64,
    /// Mean over arms of the per-world variance of the leader-minus-arm difference
    /// on the warmup block. Compares world-dealing schemes on the same positions.
    pub warmup_pair_variance: f64,
}

fn moments(d: impl Iterator<Item = f64>) -> (f64, f64) {
    let (mut n, mut mean, mut m2) = (0., 0., 0.);
    for x in d {
        n += 1.;
        let delta = x - mean;
        mean += delta / n;
        m2 += delta * (x - mean);
    }
    (mean, if n > 1. { m2 / (n - 1.) } else { 0. })
}

/// The leader by mean (ties to the lower index, so the same seed gives the same
/// leader), each other arm's paired lead mean and variance, and their pooled variance.
fn paired(values: &[Vec<f64>], live: &[usize]) -> (usize, Vec<(usize, f64, f64)>, f64) {
    let w = values[live[0]].len();
    debug_assert!(live.iter().all(|&i| values[i].len() == w));
    let mean = |i: usize| values[i].iter().sum::<f64>() / w as f64;
    let leader = live
        .iter()
        .copied()
        .reduce(|a, b| if mean(b) > mean(a) { b } else { a })
        .unwrap();
    let pairs: Vec<(usize, f64, f64)> = live
        .iter()
        .filter(|&&i| i != leader)
        .map(|&i| {
            let (m, v) = moments(values[leader].iter().zip(&values[i]).map(|(a, b)| a - b));
            (i, m, v)
        })
        .collect();
    let pooled = pairs.iter().map(|p| p.2).sum::<f64>() / pairs.len().max(1) as f64;
    (leader, pairs, pooled)
}

/// One cut after a round. `values[arm]` holds that arm's root MP per common world, and
/// every live arm has the same count. Returns the survivors in index order and
/// whether to stop.
pub(super) fn cut(values: &[Vec<f64>], live: &[usize], rule: &RaceRule) -> (Vec<usize>, bool) {
    if live.len() <= 1 {
        return (live.to_vec(), true);
    }
    let w = values[live[0]].len();
    let (leader, pairs, pooled) = paired(values, live);
    let se = |var: f64| {
        let var = if w >= rule.pair_se_worlds { var } else { pooled };
        var.sqrt().max(rule.sd_floor) / (w as f64).sqrt()
    };
    let mut survivors: Vec<(usize, f64)> = vec![(leader, 0.)];
    for &(i, lead, var) in &pairs {
        if w < rule.min_prune_worlds || lead <= rule.z * se(var) {
            survivors.push((i, lead));
        }
    }
    // Never keep more than successive halving would at this round.
    let halving = if live.len() > 2 { live.len().div_ceil(2) } else { live.len() };
    survivors.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    survivors.truncate(halving);
    let stop = survivors.len() == 1
        || (w >= rule.early_stop_worlds && {
            let &(runner, lead) = &survivors[1];
            let var = pairs.iter().find(|p| p.0 == runner).unwrap().2;
            lead > rule.stop_se * se(var)
        });
    let mut kept: Vec<usize> = survivors.into_iter().map(|s| s.0).collect();
    kept.sort_unstable();
    (kept, stop)
}

/// Race `field` on common worlds within `rule.cap` net evaluations. Same seed, same
/// worlds, same move. The report lands in `slots.race`.
pub(super) fn search<T: Send, S: Scorer<T>>(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    mut field: Vec<Candidate>,
    seed: u64,
    until: Instant,
    rule: RaceRule,
    workers: &rayon::ThreadPool,
    horizon: Horizon,
    batch: usize,
    valuation: Valuation,
    slots: &mut Slots<S>,
    timing: &PipelineTiming,
    encode: impl Fn(Leaf<'_, '_>) -> T + Sync,
    settings: ReplySearch,
) -> Result<Choice, String> {
    if field.is_empty() || batch == 0 {
        return Err("empty field or zero device batch".into());
    }
    if settings.schedule.is_some() {
        return Err("the race runs one fixed depth".into());
    }
    if !(rule.z > 0. && rule.stop_se > 0. && rule.warmup_share > 0. && rule.warmup_share <= 1.) {
        return Err("invalid race rule".into());
    }
    for candidate in &mut field {
        candidate.samples = 0;
        candidate.mean = 0.;
    }
    if view.board == [0; 225] {
        crate::player::cutoff::retain_distinct_openings(&mut field);
    }
    if let Some(trace) = &mut slots.trace {
        trace.clear();
    }
    slots.depth_rounds.clear();
    slots.race = None;
    if slots.root_belief.as_ref().is_some_and(|b| b.weighted()) {
        return Err("a weighted rack belief needs successive halving".into());
    }
    let known = slots.known_opponent.unwrap_or([0; 27]);
    let (bag, mut stream) = super::teacher::root_stream(view, known, seed, slots.root_belief.as_deref())?;
    let depth = horizon.plies(bag);
    let branch_cost = settings.max_evaluations(depth, bag) as u64;
    if field.len() as u64 * branch_cost > rule.cap {
        return Err(format!(
            "race needs at least {} net evaluations for {} candidates",
            field.len() as u64 * branch_cost,
            field.len()
        ));
    }
    let block = rule.block_worlds(field.len(), branch_cost);
    let mut pipe = InFlight {
        paired_stopping: false,
        scorer: &mut slots.scorer,
        busy: &mut slots.busy,
        event_wait: slots.event_wait,
        origin: Instant::now(),
        trace: slots.trace.as_mut(),
        valuation,
        error: None,
        snis: None,
    };
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); field.len()];
    let mut live: Vec<usize> = (0..field.len()).collect();
    let mut report = RaceReport { block_worlds: block, ..RaceReport::default() };
    let mut spent = 0u64;
    let mut stop = live.len() == 1;
    'rounds: while !stop {
        let round_cost = live.len() as u64 * block * branch_cost;
        let round_start = spent;
        if rule.cap - spent < round_cost || Instant::now() >= until {
            break;
        }
        let candidates: Vec<_> = live.iter().map(|&i| field[i].clone()).collect();
        let mut done = 0;
        while done < block {
            let wave = (block - done).min(batch.div_ceil(live.len()).max(1) as u64);
            let deals: Vec<_> = stream.by_ref().take(wave as usize).collect();
            let mover_mp = |p: &f32| f64::from(*p);
            let mut score = |rows: &[T]| -> Result<Vec<f32>, String> {
                let mut values = Vec::with_capacity(rows.len());
                let mut packet = Vec::new();
                for chunk in rows.chunks(batch) {
                    if !pipe.drain(0, until, &mut packet)? || Instant::now() >= until {
                        return Ok(Vec::new());
                    }
                    if spent + chunk.len() as u64 > rule.cap {
                        return Err("race exceeded its net-evaluation cap".into());
                    }
                    pipe.submit(0, chunk)?;
                    spent += chunk.len() as u64;
                    timing.submitted_neural.fetch_add(chunk.len() as u64, Relaxed);
                    timing.submitted_batches.fetch_add(1, Relaxed);
                    if !pipe.drain(0, until, &mut packet)? {
                        return Ok(Vec::new());
                    }
                    if packet.len() != chunk.len() || !packet.iter().all(|p| (0.0..=1.0).contains(p)) {
                        return Err("invalid reply scorer output".into());
                    }
                    values.extend_from_slice(&packet);
                }
                Ok(values)
            };
            let rows = reply::batch(
                kwg,
                klv,
                view,
                &candidates,
                &deals,
                known,
                depth,
                settings,
                Some(timing),
                slots.root_exchanges,
                valuation,
                workers,
                until,
                slots.cutoff_observer.as_deref(),
                &encode,
                &mut score,
                &mover_mp,
            )?;
            let Some(rows) = rows else {
                // Out of time mid-block: drop the partial block so arms stay paired.
                for &i in &live {
                    values[i].truncate(report.worlds as usize);
                }
                break 'rounds;
            };
            if rows.len() != live.len() * deals.len() {
                return Err("incomplete common reply worlds".into());
            }
            for (row, &i) in rows.into_iter().zip(live.iter().cycle()) {
                values[i].push(row.root_mp(&mover_mp));
                let counter = match row {
                    Outcome::Leaf { .. } => &timing.committed_neural,
                    Outcome::Settled(_) => &timing.committed_terminal,
                    Outcome::Empty { proved: true, .. } => &timing.committed_empty_proof,
                    Outcome::Empty { proved: false, .. } => &timing.committed_empty_native,
                };
                counter.fetch_add(1, Relaxed);
            }
            done += wave;
        }
        report.worlds += block;
        report.rounds += 1;
        slots.depth_rounds.push(reply::DepthRound {
            reply_k: settings.k,
            later_k: settings.later_k,
            candidates: live.len(),
            plies: depth,
            rollouts: block * live.len() as u64,
            evaluations: 0,
        });
        if report.rounds == 1 && live.len() > 1 {
            report.warmup_pair_variance = paired(&values, &live).2;
        }
        let (kept, halt) = cut(&values, &live, &rule);
        live = kept;
        // A round whose branches all settled used no evaluations, so the cap cannot end
        // the race. Its comparison is complete; more worlds would only loop to the deadline.
        stop = halt || spent == round_start || rule.max_rounds.is_some_and(|m| report.rounds >= m);
    }
    if report.rounds == 0 && field.len() > 1 {
        return Err("race finished no common block".into());
    }
    for (candidate, v) in field.iter_mut().zip(&values) {
        candidate.samples = v.len() as u64;
        candidate.mean = if v.is_empty() { 0. } else { v.iter().sum::<f64>() / v.len() as f64 };
    }
    report.survivors = live.len();
    report.early_stop = stop;
    report.evaluations = spent;
    let mut alive = vec![false; field.len()];
    for &i in &live {
        alive[i] = true;
    }
    // Survivors first, then deeper arms, then by mean; ties keep the shortlist order.
    let mut ranked: Vec<_> = alive.into_iter().zip(field).enumerate().collect();
    ranked.sort_by(|(ia, a), (ib, b)| {
        b.0.cmp(&a.0)
            .then(b.1.samples.cmp(&a.1.samples))
            .then(b.1.mean.total_cmp(&a.1.mean))
            .then(ia.cmp(ib))
    });
    let field: Vec<Candidate> = ranked.into_iter().map(|(_, (_, c))| c).collect();
    slots.race = Some(report);
    Ok(Choice {
        action: field[0].action,
        score: field[0].score,
        candidates: field,
        rounds: report.worlds,
        challenge: None,
        belief: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule() -> RaceRule {
        RaceRule::self_play(8192)
    }

    #[test]
    fn early_stop_after_eight_worlds_with_a_clear_leader() {
        let a: Vec<f64> = (0..8).map(|j| 0.7 + 0.02 * (j % 2) as f64).collect();
        let b: Vec<f64> = (0..8).map(|j| 0.5 + 0.02 * (j % 3) as f64).collect();
        let (kept, stop) = cut(&[a.clone(), b.clone()], &[0, 1], &rule());
        assert!(stop);
        assert_eq!(kept, vec![0]);
        // Noisy, overlapping arms keep racing.
        let c: Vec<f64> = (0..8).map(|j| if j % 2 == 0 { 0.9 } else { 0.3 }).collect();
        let d: Vec<f64> = (0..8).map(|j| if j % 2 == 0 { 0.2 } else { 0.9 }).collect();
        let (kept, stop) = cut(&[c, d], &[0, 1], &rule());
        assert_eq!(kept, vec![0, 1]);
        assert!(!stop);

        // Merged case: nothing_is_pruned_before_four_worlds_except_by_halving
        {
                let values = vec![vec![0.9; 3], vec![0.1; 3], vec![0.5; 3], vec![0.2; 3]];
                let (kept, stop) = cut(&values, &[0, 1, 2, 3], &rule());
                assert_eq!(kept, vec![0, 2]);
                assert!(!stop);
        }

        // Merged case: a_clear_loser_is_pruned_and_a_close_rival_survives
        {
                let w = 6;
                let lead: Vec<f64> = (0..w).map(|j| 0.6 + 0.01 * (j % 2) as f64).collect();
                let close: Vec<f64> = (0..w).map(|j| 0.6 - 0.01 * (j % 3) as f64).collect();
                let far = vec![0.2; w];
                let (kept, stop) = cut(&[lead, close, far], &[0, 1, 2], &rule());
                assert_eq!(kept, vec![0, 1]);
                assert!(!stop, "early stop needs eight worlds");
        }

    }

    #[derive(Default)]
    struct Identity {
        rows: [Vec<f32>; 2],
        evaluations: u64,
    }

    impl Scorer<f32> for Identity {
        fn submit(&mut self, slot: usize, rows: &[f32]) -> Result<(), String> {
            assert!(self.rows[slot].is_empty());
            self.rows[slot].extend(rows);
            self.evaluations += rows.len() as u64;
            Ok(())
        }
        fn ready(&mut self, _: usize) -> Result<bool, String> {
            Ok(true)
        }
        fn collect(&mut self, slot: usize, out: &mut Vec<f32>) -> Result<(), String> {
            out.append(&mut self.rows[slot]);
            Ok(())
        }
    }

    /// Real NWL23 positions from static-best self-play at bags 8-86. The native match
    /// point proxy stands in for the network. Checks: same seed, same move and report;
    /// the cap holds; the race never keeps more arms than halving; injection adds only
    /// distinct generated plays and the wide list's prefix is the usual field. Prints
    /// the warmup paired variance with one- and two-ended draws.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn race_and_injection_on_real_positions() {
        use crate::{
            Seat,
            player::{
                cutoff::{self, inject},
                shortlist, static_choice,
            },
            referee::Referee,
        };
        use std::time::Duration;
        let load = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&load("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&load("CRAB_KLV")).unwrap();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let base = ReplySearch::new(4, "every").unwrap().with_later_k(Some(2)).unwrap();
        let (mut positions, mut injected, mut triggered) = (0, 0, 0);
        let mut variance = [0f64; 2];
        let mut evaluations = [0u64; 2];
        for game_seed in 0..6u64 {
            let mut game = Referee::new(9_100 + game_seed);
            loop {
                let obs = game.observation(Seat::First);
                if obs.public.terminal || obs.bag_size < 8 {
                    break;
                }
                let seat = if obs.public.turn == 0 { Seat::First } else { Seat::Second };
                let view = View::of(&game.observation(seat));
                let field: Vec<_> = cutoff::deep_candidates(&lex, &klv, &view).into_iter().take(24).collect();
                let rule = RaceRule::self_play(2048);
                let seed = game_seed << 8 | u64::from(obs.public.scores[0].unsigned_abs() % 251);
                let run = |field: Vec<Candidate>, two_ended: bool, budget: super::super::ReplyBudget| {
                    let timing = PipelineTiming::default();
                    let mut slots = Slots::new(Identity::default());
                    let c = super::super::search_reply_halving(
                        &lex, &klv, &view, field, seed, Instant::now() + Duration::from_secs(600), budget, &workers,
                        Horizon::FourFromBag(0), 128, Valuation::ModelWithEmptyLeaves, &mut slots, &timing,
                        |leaf| leaf.native_mp, base.with_two_ended(two_ended),
                    )
                    .unwrap();
                    (c, slots.race, slots.scorer().evaluations, slots.depth_rounds.clone())
                };
                for two_ended in [false, true] {
                    let (a, ra, ea, rounds) = run(field.clone(), two_ended, super::super::ReplyBudget::Race(rule));
                    let (b, rb, eb, _) = run(field.clone(), two_ended, super::super::ReplyBudget::Race(rule));
                    assert_eq!((a.action, ra, ea), (b.action, rb, eb), "same seed, same move");
                    let report = ra.unwrap();
                    assert!(ea <= 2048 && report.evaluations == ea && report.rounds >= 1);
                    assert!(a.candidates[0].samples == report.worlds);
                    for pair in rounds.windows(2) {
                        assert!(pair[1].candidates <= pair[0].candidates.div_ceil(2).max(2));
                    }
                    variance[usize::from(two_ended)] += report.warmup_pair_variance;
                    evaluations[usize::from(two_ended)] += ea;
                }
                if obs.bag_size <= inject::MAX_BAG {
                    let wide = shortlist(&lex, &klv, &view, inject::WIDE);
                    assert!(wide.iter().zip(&field).all(|(a, b)| a.action == b.action));
                    for stance in [inject::Stance::Ahead, inject::Stance::Behind] {
                        let mut widened = field.clone();
                        let added = inject::inject(&view, &wide, &mut widened, stance);
                        assert!(added.len() <= 7 && widened.len() == field.len() + added.len());
                        for a in &added {
                            assert!(!field.iter().any(|c| c.action == *a) && wide.iter().any(|c| c.action == *a));
                        }
                        triggered += 1;
                        injected += added.len();
                        let (c, r, e, _) = run(widened.clone(), true, super::super::ReplyBudget::Race(rule));
                        assert!(e <= 2048 && r.is_some() && c.candidates.len() == field.len() + added.len());
                        // The shipped default: halving on the widened field.
                        let (c, r, e, _) = run(widened, true, super::super::ReplyBudget::Evaluations(2048));
                        assert!(e <= 2048 && r.is_none() && c.candidates.len() == field.len() + added.len());
                    }
                }
                positions += 1;
                let best = static_choice(&lex, &klv, &view);
                game.play(best.action.try_into().unwrap(), |w| lex.contains_word(w)).unwrap();
            }
        }
        eprintln!(
            "positions={positions} warmup-pair-variance one-ended={:.5} two-ended={:.5} ratio={:.3} evals/turn one={:.0} two={:.0} injection turns={triggered} added/turn={:.2}",
            variance[0] / positions as f64,
            variance[1] / positions as f64,
            variance[1] / variance[0],
            evaluations[0] as f64 / positions as f64,
            evaluations[1] as f64 / positions as f64,
            injected as f64 / triggered.max(1) as f64
        );
        assert!(positions > 30);
    }

}

