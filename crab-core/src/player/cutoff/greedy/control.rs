//! Native controls for the timed four-ply reply search.
use crate::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg, Prepared, words::CommonReplies},
    player::{Candidate, DrawBag, FixedObjective, Rng, State, View, best, match_expectation},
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
    pub native_branches: usize,
    pub protected: usize,
    /// Completed waves of net rollouts, and the time from the screen to the
    /// end of the last of them, or of the search when none completed.
    pub waves: u32,
    pub waves_us: u128,
}

impl ControlStats {
    pub const BETA: f64 = BETA;
    pub const MULTIPLE: usize = MULTIPLE;
    pub const SCREEN: usize = 192;
}

#[derive(Clone, Copy)]
pub(super) enum Stage {
    /// Rank the full field by D6, even if it has only two arms.
    Screen,
    /// Correct with D4. D6 protects a leader only at a subsequent halving cut.
    Search,
    /// Correct with D4 alone: an analysis that cuts nothing protects nothing.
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


/// Deal-major [D4, D6] in the root mover's orientation. An unused column is
/// zero. A deal shares one responder rack across its alternative root plays.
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
    if Instant::now() >= until {
        return None;
    }
    let len = arms.len();
    let four = !matches!(stage, Stage::Screen);
    let six = match stage {
        Stage::Screen => true,
        Stage::Search => len > 2,
        Stage::Control => false,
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
                    if Instant::now() >= until {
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
                        assert_eq!((mv.action, mv.score), best(lex, klv, &s));
                        keeps[1] = s.play(mv.action, mv.score, &mut rng);
                    }
                    if four && six {
                        // Read D4 on the way to D6, keeping the same draws.
                        for _ in 3..=4 {
                            if s.terminal {
                                break;
                            }
                            let (action, score) = crate::profiled!(Replies, best(lex, klv, &s));
                            let mover = s.turn;
                            keeps[mover] = s.play(action, score, &mut rng);
                        }
                        p[0] = match_expectation::value(
                            s.value(klv, 0, &keeps),
                            s.bag.len(),
                            s.turn,
                            s.terminal,
                        );
                    }
                    // The last price needs no board or cross-check updates.
                    let remaining = if four { 2 } else { 4 };
                    let last = crate::profiled!(
                        Replies,
                        s.finish_rollout(
                            klv,
                            keeps,
                            &mut rng,
                            remaining,
                            None,
                            None,
                            FixedObjective::MatchExpectation,
                        )
                    )?;
                    if six {
                        p[1] = last;
                    } else {
                        p[0] = last;
                    }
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
    let stage = || if screen { Stage::Screen } else { Stage::Search };
    if !screen && arms.len() <= 2 {
        return Err("a pair has no D6 price outside the screen".into());
    }
    let until = Instant::now() + std::time::Duration::from_secs(3600);
    let (mut kept, mut mean) = (Vec::new(), vec![[0.; 2]; arms.len()]);
    let mut stream = stream.take(deals);
    loop {
        let wave: Vec<_> = stream.by_ref().take(32).collect();
        if wave.is_empty() {
            break;
        }
        let rows = prices(lex, klv, view, arms, &wave, pool, until, stage())
            .ok_or("native field timed out")?;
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
pub(super) fn adjustment(prices: &[[f64; 2]], width: usize, n: usize) -> Vec<[f64; 2]> {
    assert_eq!(prices.len(), width * n * MULTIPLE);
    (0..width)
        .map(|i| {
            let mut common = 0.;
            let mut all = 0.;
            let mut six = 0.;
            for (j, p) in prices[i..].iter().step_by(width).enumerate() {
                if j < n {
                    common += p[0];
                }
                all += p[0];
                six += p[1];
            }
            [
                BETA * (all / (n * MULTIPLE) as f64 - common / n as f64),
                six,
            ]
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
        let flat = adjustment(&v, 2, 2);
        assert_eq!(flat, vec![[0., 8.], [0., 4.]]);
        v[0][0] = 0.75;
        v[3][0] = 0.;
        assert_eq!(
            adjustment(&v, 2, 2),
            vec![[-BETA * 0.21875, 8.], [BETA * 0.21875, 4.]]
        );
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn screen_and_final_pair_reproduce_the_columns_they_consume() {
        use crate::{
            Seat,
            player::{points, shortlist},
            referee::Referee,
        };
        let load = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&load("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&load("CRAB_KLV")).unwrap();
        let mut view = View::of(&Referee::new(55256).observation(Seat::First));
        let mut field = shortlist(&lex, &klv, &view, 8);
        assert_eq!(field.len(), 8);
        // Include a root settlement alongside placements. Its two prices
        // must agree even if the remaining turns never take place.
        view.scoreless = 5;
        field[0].action = Action::Pass;
        field[0].score = 0;
        let deals: Vec<_> = super::super::teacher::deal_stream(&view, [0; 27], 71)
            .unwrap()
            .1
            .take(12)
            .collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let until = Instant::now() + std::time::Duration::from_secs(30);
        let price =
            |n, stage| prices(&lex, &klv, &view, &field[..n], &deals, &pool, until, stage).unwrap();
        let full = price(8, Stage::Search);
        let cut = price(5, Stage::Search);
        let pair = price(2, Stage::Search);
        let screen = price(2, Stage::Screen);
        for (i, (other, _, _)) in deals.iter().enumerate() {
            let settled = f64::from((points(other) - points(&view.rack)).signum() + 1) / 2.;
            assert_eq!(full[i * 8], [settled; 2]);
            assert_eq!(&full[i * 8..i * 8 + 5], &cut[i * 5..i * 5 + 5]);
            for j in 0..2 {
                let [d4, d6] = full[i * 8 + j];
                assert_eq!(pair[i * 2 + j], [d4, 0.]);
                assert_eq!(screen[i * 2 + j], [0., d6]);
            }
        }
        assert!(
            prices(
                &lex,
                &klv,
                &view,
                &field,
                &deals,
                &pool,
                Instant::now(),
                Stage::Search
            )
            .is_none()
        );
    }
}
