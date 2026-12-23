//! Native controls for the timed four-ply reply search.
use crate::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg, Prepared, words::CommonReplies},
    player::{Candidate, DrawBag, FixedObjective, Rng, State, View},
};
use rayon::prelude::*;
use std::time::Instant;

pub(super) const MULTIPLE: usize = 8;
// Estimated on pilot worlds only. Frozen before ranking the candidates.
const BETA: f64 = 0.8226;

#[derive(Default, Debug)]
pub struct ControlStats {
    pub screen: usize,
    pub screen_us: u128,
    pub width: usize,
    /// Rollouts of the screen and of the controls.
    pub native_branches: usize,
    /// Completed waves of net rollouts, and the time from the screen to the
    /// end of the last of them, or of the search when none completed.
    pub waves: u32,
    pub waves_us: u128,
    /// The CPU's own rollouts beside the net's, all arms together, and the
    /// worlds they gave the move that was played, the screen's included.
    pub cpu_rollouts: usize,
    pub cpu_worlds: u64,
    /// Better worlds the CPU gave the last few moves (`player::finalists`).
    pub deeper_worlds: u64,
    /// The net's part in that move's value, each judge's own value of it, and
    /// the standard error of its gap to the next move.
    pub net_part: f64,
    pub net_value: f64,
    pub cpu_value: f64,
    pub gap_se: f64,
}

impl ControlStats {
    pub const BETA: f64 = BETA;
    pub const MULTIPLE: usize = MULTIPLE;
    pub const SCREEN: usize = 192;
}

/// Which rollout a price is, and its column.
#[derive(Clone, Copy)]
pub(super) enum Stage {
    /// Column 1: crab-deep-v2's own, six plies ended by its curve.
    Screen,
    /// Column 0: the net's control variate, four plies ended by the older
    /// formula the net was trained on, which `BETA` was fitted to.
    Control,
}

/// A pool for the wave's native controls beside the reply workers, one per
/// worker count, at normal priority: every wave joins its control job, so a
/// control thread the scheduler holds back holds the wave (below normal, a
/// loaded processor held them for seconds). Values do not depend on the pool.
pub(super) fn pool(threads: usize) -> &'static rayon::ThreadPool {
    use std::{collections::HashMap, sync::{Mutex, OnceLock}};
    static POOLS: OnceLock<Mutex<HashMap<usize, &'static rayon::ThreadPool>>> = OnceLock::new();
    let mut pools = POOLS.get_or_init(Default::default).lock().expect("control pools");
    pools.entry(threads.max(1)).or_insert_with(|| {
        Box::leak(Box::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads.max(1))
                .thread_name(|i| format!("crab-control-{i}"))
                .build()
                .expect("control pool"),
        ))
    })
}


/// Deal-major prices in the root mover's orientation, in the stage's column.
/// The other column is zero. A deal shares one responder rack across its
/// alternative root plays. None when `until` came first.
pub(super) fn prices(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    arms: &[Candidate],
    deals: &[(Rack, DrawBag, u64)],
    pool: &rayon::ThreadPool,
    until: Instant,
    stage: Stage,
) -> Option<Vec<[f64; 2]>> {
    prices_while(lex, klv, view, arms, deals, pool, &|| Instant::now() < until, stage)
}

/// The same for as long as `go` says so. It is asked before every rollout.
pub(super) fn prices_while(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    arms: &[Candidate],
    deals: &[(Rack, DrawBag, u64)],
    pool: &rayon::ThreadPool,
    go: &(dyn Fn() -> bool + Sync),
    stage: Stage,
) -> Option<Vec<[f64; 2]>> {
    if !go() {
        return None;
    }
    let len = arms.len();
    let (column, later, objective) = match stage {
        Stage::Screen => (1, 4, FixedObjective::WinCurve { ends_empty: true }),
        Stage::Control => (0, 2, FixedObjective::MatchExpectation),
    };
    let prepared = Prepared::new(lex, &view.board);
    let roots: Vec<_> = arms
        .iter()
        .map(|arm| {
            let mut board = view.board;
            let mut child = prepared.clone();
            let dirty = if let Action::Place(slots) = arm.action {
                State::place(lex, &mut board, &mut child, &slots).0
            } else {
                0
            };
            (board, child, arm.action.consumed(), dirty)
        })
        .collect();
    // Bound a job on the usual wide fields so one slow blank rack need not
    // hold up the whole screen. A chunk must never span two physical deals.
    let chunk = if len.is_multiple_of(8) { 8 } else { len };
    let mut values = vec![[0.; 2]; len * deals.len()];
    #[cfg(feature = "search-profile")]
    let source = crate::search_profile::group();
    crate::profile_scope!(WaitPool);
    pool.install(|| {
        values
            .par_chunks_mut(chunk)
            .enumerate()
            .try_for_each(|(block, row)| {
                crate::profile_scope!(in source, Tree);
                let start = block * chunk;
                let (other, bag, stream) = deals[start / len];
                let mut replies = CommonReplies::new(&other, klv);
                for (p, i) in row.iter_mut().zip(start % len..) {
                    if !go() {
                        return None;
                    }
                    let arm = &arms[i];
                    let (board, child, used, dirty) = &roots[i];
                    let mut s = State {
                        kwg: lex,
                        board: *board,
                        prepared: child.clone(),
                        racks: [view.rack, other],
                        bag,
                        scores: view.scores,
                        turn: 0,
                        scoreless: view.scoreless,
                        terminal: false,
                    };
                    let mut rng = Rng::new(stream);
                    let mut keeps = [s.advance(arm.action, arm.score, *used, &mut rng), [0; 27]];
                    if !s.terminal {
                        // A root of 8 tiles or more, before a draw of at most 7.
                        debug_assert!(!s.bag.is_empty());
                        let mv = crate::profiled!(
                            Replies,
                            replies.best(&s.prepared, s.bag.len(), *dirty)
                        );
                        #[cfg(test)]
                        assert_eq!((mv.action, mv.score), crate::player::best(lex, klv, &s));
                        keeps[1] = s.play(mv.action, mv.score, &mut rng);
                    }
                    // The last price needs no board or cross-check updates.
                    p[column] = crate::profiled!(
                        Replies,
                        s.finish_rollout(klv, keeps, &mut rng, later, None, None, objective)
                    )?;
                    #[cfg(feature = "search-profile")]
                    crate::search_profile::control_finished(source);
                }
                Some(())
            })
    })?;
    Some(values)
}

/// Native prices of a frozen field for an offline label study, dealt from the
/// stream that `teacher::reply_worlds` uses for the same seed.
pub struct NativeField {
    /// [D4, D6] per deal and arm, deal-major, for the first `keep` deals.
    pub kept: Vec<[f64; 2]>,
    /// [D4, D6] means per arm over every deal. D4 is zero for a screen.
    pub mean: Vec<[f64; 2]>,
}

/// `screen` reproduces the search's D6 screen prices. Otherwise both the D4
/// control and D6 are read. Needs a root bag of at least 15.
pub fn native_field(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    arms: &[Candidate],
    seed: u64,
    deals: usize,
    keep: usize,
    screen: bool,
    pool: &rayon::ThreadPool,
) -> Result<NativeField, String> {
    let (bag, stream) = super::teacher::deal_stream(view, [0; 27], seed)?;
    if bag < 15 || arms.is_empty() || deals == 0 || keep > deals {
        return Err("native field needs 15 tiles in the bag, arms and deals".into());
    }
    let until = Instant::now() + std::time::Duration::from_secs(3600);
    let (mut kept, mut mean) = (Vec::new(), vec![[0.; 2]; arms.len()]);
    let mut stream = stream.take(deals);
    loop {
        let wave: Vec<_> = stream.by_ref().take(32).collect();
        if wave.is_empty() {
            break;
        }
        let price = |stage| prices(lex, klv, view, arms, &wave, pool, until, stage).ok_or("native field timed out");
        let mut rows = price(Stage::Screen)?;
        if !screen {
            for (row, control) in rows.iter_mut().zip(price(Stage::Control)?) {
                row[0] = control[0];
            }
        }
        for (i, p) in rows.iter().enumerate() {
            for (total, x) in mean[i % arms.len()].iter_mut().zip(p) {
                *total += x / deals as f64;
            }
        }
        let room = (keep * arms.len()).saturating_sub(kept.len());
        kept.extend(rows.into_iter().take(room));
    }
    Ok(NativeField { kept, mean })
}

/// The seed of the search's D6 screen for a turn's search seed.
pub fn screen_seed(seed: u64) -> u64 {
    seed ^ 0x37a1_902b_5c21_2af3
}

/// Only the first block is shared with the neural comparisons. The rest are
/// additional cheap worlds. Never reuse deals from the screening stage here.
pub(super) fn adjustment(prices: &[[f64; 2]], width: usize, n: usize) -> Vec<f64> {
    assert_eq!(prices.len(), width * n * MULTIPLE);
    (0..width)
        .map(|i| {
            let (mut common, mut all) = (0., 0.);
            for (j, p) in prices[i..].iter().step_by(width).enumerate() {
                if j < n {
                    common += p[0];
                }
                all += p[0];
            }
            BETA * (all / (n * MULTIPLE) as f64 - common / n as f64)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The calling thread's priority: 0 is normal.
    #[cfg(windows)]
    fn priority() -> i32 {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> isize;
            fn GetThreadPriority(thread: isize) -> i32;
        }
        unsafe { GetThreadPriority(GetCurrentThread()) }
    }

    /// Every control and SNIS scorer thread runs at normal priority: a wave
    /// joins their work, and below normal a loaded processor held them, and
    /// the wave, for seconds.
    #[cfg(windows)]
    #[test]
    fn control_and_snis_threads_run_at_normal_priority() {
        for threads in [1, 2, 6] {
            assert!(pool(threads).broadcast(|_| priority()).iter().all(|&p| p == 0), "control pool of {threads}");
            assert!(crate::belief::snis::pool(threads).broadcast(|_| priority()).iter().all(|&p| p == 0), "snis pool of {threads}");
        }
    }

    #[test]
    fn pairs_stay_aligned() {
        let mut v = [[0.25, 0.5], [0.5, 0.25]].repeat(16);
        assert_eq!(adjustment(&v, 2, 2), vec![0., 0.]);
        v[0][0] = 0.75;
        v[3][0] = 0.;
        assert_eq!(adjustment(&v, 2, 2), vec![-BETA * 0.21875, BETA * 0.21875]);
    }

    /// The screen's prices, and so the CPU's side of a turn, are the rollouts
    /// of crab-deep-v2's own search on the same deals, for any part of the
    /// field. A root move that ends the game has one price in both stages.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn the_screen_prices_are_the_cpu_engines_rollouts() {
        use crate::{Seat, player::{cutoff, points}, referee::Referee};
        let load = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&load("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&load("CRAB_KLV")).unwrap();
        let mut view = View::of(&Referee::new(55256).observation(Seat::First));
        let mut field = cutoff::deep_candidates(&lex, &klv, &view);
        field.truncate(8);
        let deals: Vec<_> = super::super::teacher::root_stream(&view, [0; 27], 71, None).unwrap().1.take(12).collect();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let until = Instant::now() + std::time::Duration::from_secs(60);
        let rows = prices(&lex, &klv, &view, &field, &deals, &pool, until, Stage::Screen).unwrap();
        let search = cutoff::search_deep_field(&lex, &klv, &view, field.clone(), 71, until, 12, &pool);
        for (i, arm) in field.iter().enumerate() {
            let mean = rows.iter().skip(i).step_by(8).map(|p| p[1]).sum::<f64>() / 12.;
            let theirs = search.candidates.iter().find(|c| c.action == arm.action).unwrap();
            assert!(theirs.samples == 12 && (theirs.mean - mean).abs() < 1e-12, "{} against {mean}", theirs.mean);
        }
        view.scoreless = 5;
        (field[0].action, field[0].score) = (Action::Pass, 0);
        for (stage, column) in [(Stage::Control, 0), (Stage::Screen, 1)] {
            let full = prices(&lex, &klv, &view, &field, &deals, &pool, until, stage).unwrap();
            let part = prices(&lex, &klv, &view, &field[..5], &deals, &pool, until, stage).unwrap();
            for (i, (other, _, _)) in deals.iter().enumerate() {
                let settled = f64::from((points(other) - points(&view.rack)).signum() + 1) / 2.;
                assert_eq!(full[i * 8][column], settled);
                assert_eq!(full[i * 8..i * 8 + 5], part[i * 5..i * 5 + 5]);
                assert!(full[i * 8..i * 8 + 8].iter().all(|p| p[1 - column] == 0.));
            }
        }
        assert!(prices(&lex, &klv, &view, &field, &deals, &pool, Instant::now(), Stage::Screen).is_none());
    }

    /// Players who draw from their own ends see other worlds of the same law:
    /// no gap between two moves changes, but it varies less.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn own_ends_change_the_noise_and_not_the_gaps() {
        const ARMS: usize = 4;
        let load = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&load("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&load("CRAB_KLV")).unwrap();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let until = Instant::now() + std::time::Duration::from_secs(600);
        let (mut z2, mut gaps, mut all) = (0., 0, [0.; 2]);
        for band in ["high", "mid", "low"] {
            let mut noise = [0.; 2];
            for (view, seed) in super::super::bench::roots(band).into_iter().take(6) {
                let field = crate::player::shortlist(&lex, &klv, &view, ARMS);
                // Worlds of their own for each way, so that the two means are independent.
                let mut deals = super::super::teacher::deal_stream(&view, [0; 27], seed).unwrap().1;
                let runs = [false, true].map(|own| {
                    let deals: Vec<_> = deals.by_ref().take(1536)
                        .map(|(rack, bag, seed)| (rack, if own { bag.own_ends() } else { bag }, seed)).collect();
                    let v = prices(&lex, &klv, &view, &field, &deals, &pool, until, Stage::Screen).unwrap();
                    std::array::from_fn::<_, { ARMS - 1 }, _>(|j| {
                        let gaps: Vec<_> = v.chunks(ARMS).map(|w| w[j + 1][1] - w[0][1]).collect();
                        let n = gaps.len() as f64;
                        let mean = gaps.iter().sum::<f64>() / n;
                        (mean, gaps.iter().map(|g| (g - mean).powi(2)).sum::<f64>() / (n - 1.) / n)
                    })
                });
                for (a, b) in runs[0].iter().zip(&runs[1]) {
                    let z = (a.0 - b.0) / (a.1 + b.1 + 1e-12).sqrt();
                    assert!(z.abs() < 5., "{band}: gap {} against {}", a.0, b.0);
                    z2 += z * z;
                    gaps += 1;
                    noise[0] += a.1;
                    noise[1] += b.1;
                }
            }
            println!("own ends, {band}: variance of a gap {:.3} of the shared end's", noise[1] / noise[0]);
            all = [all[0] + noise[0], all[1] + noise[1]];
        }
        println!("own ends: {gaps} gaps, mean z squared {:.2}, variance {:.3}", z2 / gaps as f64, all[1] / all[0]);
        assert!(all[1] < all[0]);
    }
}
