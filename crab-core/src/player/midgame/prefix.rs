//! Spend public-information search on the replies closest to the root.
//! A calibrated cutoff and the completed game price exactly the same prefix.
use super::{
    super::{FixedObjective, Tally, count, searched_settlement::Fork},
    Candidate, Deals, Klv, Kwg, ReplySearch, Rng, Step, Trajectory, View, decision,
};
use crate::belief::Belief;
use rayon::prelude::*;
use std::time::{Duration, Instant};

/// Keep native finalists and add moves proposed under a searched first
/// counter and a state-conditioned D6 cutoff. Every original row is eligible.
pub fn admit(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    field: &[Candidate],
    belief: Option<&Belief>,
    seed: u64,
    until: Instant,
    pool: &rayon::ThreadPool,
) -> Vec<usize> {
    let mut selected: Vec<_> = (0..field.len().min(4)).collect();
    if field.len() <= 4 {
        return selected;
    }
    let deals = Deals::new(lex, v);
    let mut rng = Rng::new(seed ^ 0x31f641955359e21b);
    let mut rows: Vec<_> = (0..field.len()).collect();
    let mut totals = vec![Tally::default(); field.len()];
    for (rounds, remaining) in [(8, 16), (16, 4)] {
        for _ in 0..rounds {
            if Instant::now() >= until {
                break;
            }
            let deal = deals.sample_with_belief(belief, rng.next());
            let policy_seed = rng.next();
            let scores = pool.install(|| {
                rows.par_iter()
                    .map(|&i| {
                        if Instant::now() >= until {
                            return None;
                        }
                        let child = deals.fork(&deal).play(&field[i]);
                        let reply = match child.reply_view() {
                            Some(view) if count(&view.unseen) > view.opponent_rack_size => Some(
                                decision(lex, klv, &view, policy_seed, until, ReplySearch::Narrow)?,
                            ),
                            _ => None,
                        };
                        Some(child.cutoff_objective(
                            klv,
                            5,
                            reply,
                            FixedObjective::StateExpectation,
                        ))
                    })
                    .collect::<Option<Vec<_>>>()
            });
            let Some(scores) = scores else { break };
            for (&i, value) in rows.iter().zip(scores) {
                totals[i].observe(value);
            }
        }
        if rows.iter().any(|&i| totals[i].n == 0) {
            return selected;
        }
        rows.sort_by(|&a, &b| {
            totals[b]
                .mean()
                .total_cmp(&totals[a].mean())
                .then(a.cmp(&b))
        });
        rows.truncate(remaining);
    }
    for i in rows {
        if !selected.contains(&i) {
            selected.push(i);
        }
    }
    selected
}

pub struct PrefixContest {
    pub worlds: u64,
    /// Native cutoff, state-conditioned cutoff, and terminal MP, in that order.
    pub ranks: [usize; 3],
    /// Paired differences versus the original incumbent.
    pub gaps: Vec<[f64; 3]>,
    pub errors: Vec<[Option<f64>; 3]>,
    /// Sum over timed branches. Prefix includes the cutoff, suffix starts there.
    pub work: [Duration; 2],
    pub empty: usize,
    pub unresolved: usize,
}

struct Value {
    price: [f64; 3],
    work: [Duration; 2],
    empty: Option<bool>,
}

fn play(
    lex: &Kwg,
    klv: &Klv,
    fork: Fork<'_>,
    root: &Candidate,
    seed: u64,
    until: Instant,
    first: ReplySearch,
    later: ReplySearch,
) -> Option<Value> {
    let start = Instant::now();
    let (mut path, mut kept) = Trajectory::with_keeps(fork, root, klv, seed, None);
    let mut cut = None;
    for replies in 0usize.. {
        match path.next(klv, until, false) {
            Step::Interrupted => return None,
            Step::Complete => {
                let now = Instant::now();
                let end = path.outcome?;
                let (leaf, boundary) = cut.unwrap_or(([end.mp; 2], now));
                return Some(Value {
                    price: [leaf[0], leaf[1], end.mp],
                    work: [boundary - start, now - boundary],
                    empty: end.empty,
                });
            }
            Step::Query(q) => {
                if replies == 4 {
                    cut = Some((path.cutoff_after_one(klv, kept), Instant::now()));
                }
                let policy = if replies < 4 { first } else { later };
                let action = if matches!(policy, ReplySearch::Static) {
                    path.static_action(klv)
                } else {
                    decision(lex, klv, &q.view, q.seed, until, policy)?
                };
                kept[(replies + 1) % 2] = path.play(action, klv);
            }
        }
    }
    unreachable!()
}

/// The inner selectors always re-deal from their own information. A root
/// posterior changes only the distribution of the original physical deals.
pub fn compare(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    field: &[Candidate],
    belief: Option<&Belief>,
    seed: u64,
    max_worlds: u64,
    until: Instant,
    pool: &rayon::ThreadPool,
    first: ReplySearch,
    later: ReplySearch,
    subtract_first: Option<ReplySearch>,
) -> PrefixContest {
    assert!(!field.is_empty());
    let k = field.len();
    let mut out = PrefixContest {
        worlds: 0,
        ranks: [0; 3],
        gaps: vec![[0.; 3]; k],
        errors: vec![[None; 3]; k],
        work: [Duration::ZERO; 2],
        empty: 0,
        unresolved: 0,
    };
    let mut moments = vec![[Tally::default(); 3]; k];
    let deals = Deals::new(lex, v);
    let width = (2 * pool.current_num_threads() / k).max(1) as u64;
    while out.worlds < max_worlds && Instant::now() < until {
        let stop = out.worlds.saturating_add(width).min(max_worlds);
        let tape: Vec<_> = (out.worlds..stop)
            .map(|i| {
                let mut rng = Rng::new((seed ^ 0xab543c830f1791d2).wrapping_add(i));
                (deals.sample_with_belief(belief, rng.next()), rng.next())
            })
            .collect();
        let results = pool.install(|| {
            (0..k * tape.len())
                .into_par_iter()
                .map(|i| {
                    let (deal, s) = &tape[i / k];
                    let mut value = play(
                        lex,
                        klv,
                        deals.fork(deal),
                        &field[i % k],
                        *s,
                        until,
                        first,
                        later,
                    )?;
                    if let Some(low) = subtract_first {
                        let base = play(
                            lex,
                            klv,
                            deals.fork(deal),
                            &field[i % k],
                            *s,
                            until,
                            low,
                            later,
                        )?;
                        for (high, cheap) in value.price.iter_mut().zip(base.price) {
                            *high -= cheap;
                        }
                        for (work, extra) in value.work.iter_mut().zip(base.work) {
                            *work += extra;
                        }
                    }
                    Some(value)
                })
                .collect::<Vec<_>>()
        });
        for row in results.chunks_exact(k) {
            if row.iter().any(Option::is_none) {
                break;
            }
            let base = row[0].as_ref().unwrap();
            for (a, v) in row.iter().enumerate() {
                let v = v.as_ref().unwrap();
                for (j, t) in moments[a].iter_mut().enumerate() {
                    t.observe(v.price[j] - base.price[j]);
                }
                for (sum, dt) in out.work.iter_mut().zip(v.work) {
                    *sum += dt;
                }
                out.empty += usize::from(v.empty.is_some());
                out.unresolved += usize::from(v.empty == Some(false));
            }
            out.worlds += 1;
        }
        if out.worlds < stop {
            break;
        }
    }
    for (a, arm) in moments.iter().enumerate() {
        for (j, t) in arm.iter().enumerate() {
            if t.n == 0 {
                continue;
            }
            out.gaps[a][j] = t.mean();
            out.errors[a][j] = (t.n > 1).then(|| t.standard_error());
            if t.n >= 8 && t.mean() > t.standard_error() && t.mean() > out.gaps[out.ranks[j]][j] {
                out.ranks[j] = a;
            }
        }
    }
    out
}

/// Combine an independently sampled cheap-policy mean with the paired change
/// from searching tactical counters at the first four replies. Both stages
/// keep their full outer deal independent of each simulated public selector.
pub fn corrected(
    initial: &PrefixContest,
    delta: &PrefixContest,
) -> ([usize; 3], Vec<[f64; 3]>, Vec<[Option<f64>; 3]>) {
    assert_eq!(initial.gaps.len(), delta.gaps.len());
    let mut ranks = [0; 3];
    let mut gaps = initial.gaps.clone();
    let mut errors = initial.errors.clone();
    if initial.worlds < 8 || delta.worlds < 8 {
        return (initial.ranks, gaps, errors);
    }
    for i in 0..gaps.len() {
        for j in 0..3 {
            gaps[i][j] += delta.gaps[i][j];
            errors[i][j] = initial.errors[i][j]
                .zip(delta.errors[i][j])
                .map(|(a, b)| a.hypot(b));
            if errors[i][j].is_some_and(|s| gaps[i][j] > s) && gaps[i][j] > gaps[ranks[j]][j] {
                ranks[j] = i;
            }
        }
    }
    (ranks, gaps, errors)
}
