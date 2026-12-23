//! Measurements on recorded positions, run by hand: each prints one JSON
//! line per position. `CRAB_LATE_VIEWS` names the positions, `CRAB_LEXICA` the
//! folder of the lexicon.
use super::*;
use super::field::{answer, loss};
use crate::player::{DrawBag, State, best, pre_endgame::state::Tiles};
use serde_json::{Value as Json, json};
use std::sync::atomic::AtomicUsize;

/// A worker's stop flag that nobody sets.
static NEVER: AtomicBool = AtomicBool::new(false);

/// Held by every test that searches: they share what stands below.
static SEARCHING: Mutex<()> = Mutex::new(());
fn alone() -> std::sync::MutexGuard<'static, ()> {
    SEARCHING.lock().unwrap_or_else(|p| p.into_inner())
}

/// Threads of all crews still there.
static AT_WORK: AtomicUsize = AtomicUsize::new(0);
pub(super) struct AtWork;
impl AtWork {
    pub(super) fn enter() -> Self {
        AT_WORK.fetch_add(1, Relaxed);
        Self
    }
}
impl Drop for AtWork {
    fn drop(&mut self) {
        AT_WORK.fetch_sub(1, Relaxed);
    }
}

/// Whether the thread with a pass's sixth task sleeps for three seconds:
/// what a full machine does to a thread it does not run.
static DAWDLE: AtomicBool = AtomicBool::new(false);
pub(super) fn dawdle(task: usize) {
    if task == 5 && DAWDLE.load(Relaxed) {
        std::thread::sleep(Duration::from_secs(3));
    }
}

/// A turn whose clock runs out on a settled question overrules what was held as
/// one that ended by itself does. On an open question it does not.
#[test]
fn a_clock_that_runs_out_on_a_settled_question_overrules_too() {
    let _alone = alone();
    let (kwg, view) = small();
    let klv = crate::leaves::fallback();
    let before = published::Leader { action: Action::Pass, score: 0, source: "analysis", rounds: 3, samples: 1 << 40, mean: 0.5, proven: false };
    let first = solve(&kwg, &klv, &view, &Settings { threads: 2, passes: Some(3), ..Default::default() }, |_| ());
    let (mut open, mut settled) = (0, 0);
    for rival in 1..first.lines.len() {
        for pass in 1..12 {
            let only = vec![first.lines[0].action, first.lines[rival].action];
            let board = std::sync::Arc::new(published::Board::for_root(&view));
            *CUT.lock().unwrap() = Some((pass, 16));
            let (r, held) = published::with(&board, || {
                published::post(&view, before);
                published::hold(|l| l.samples);
                let deadline = Some(Deadline::from(Instant::now() + Duration::from_secs(60)));
                let r = solve(&kwg, &klv, &view, &Settings { threads: 2, only, deadline, ..Default::default() }, |_| ());
                (r, published::held())
            });
            *CUT.lock().unwrap() = None;
            if r.finished {
                break;
            }
            // The leader's gap is 0, whatever is played.
            let lead = r.lines.iter().find(|l| l.gap == 0.).expect("a leader");
            let caught_up = field::caught_up(&lead.cells, &field::most(r.lines.iter().map(|l| l.cells)));
            if r.doubt > TUNING.settled {
                open += 1;
                assert_eq!(held, Some(before), "{} open", r.doubt);
            } else if caught_up {
                settled += 1;
                assert!(held.is_none() && board.latest().unwrap().action == r.best().action, "{} open, {held:?}", r.doubt);
            }
        }
    }
    assert!(open > 0 && settled > 0, "{open} turns cut on an open question, {settled} on a settled one");
}

/// The pass, and how many sixteenths of its tasks, after which a search ends
/// as if its clock had cut it there: the same end on any machine.
static CUT: Mutex<Option<(usize, usize)>> = Mutex::new(None);
pub(super) fn cut(pass: usize, mut work: Vec<Task>, over: &mut bool) -> Vec<Task> {
    if let Some((at, part)) = *CUT.lock().unwrap_or_else(|p| p.into_inner())
        && at == pass
    {
        work.truncate(work.len() * part / 16);
        *over = true;
    }
    work
}

/// CAT in the middle, A, C, S and V to play and five tiles in the bag.
fn small() -> (Kwg, View) {
    let kwg = Kwg::from_bytes(&crate::movegen::build::kwg_bytes(["CAT", "CATS", "SAC", "SACS", "TA", "AT", "AA"]).unwrap()).unwrap();
    kwg.word_map();
    let mut view = View { board: [0; 225], rack: [0; 27], unseen: [0; 27], opponent_rack_size: 7, scores: [0; 2], scoreless: 0, last: None };
    [3, 1, 20].iter().enumerate().for_each(|(i, &t)| view.board[7 * 15 + 6 + i] = t);
    [(0, 1), (2, 1), (18, 1), (21, 1)].iter().for_each(|&(t, n)| view.rack[t] = n);
    [(0, 2), (4, 2), (13, 2), (18, 2), (19, 2), (21, 2)].iter().for_each(|&(t, n)| view.unseen[t] = n);
    (kwg, view)
}

/// A turn that ends because its question is settled is played, whatever an
/// analysis of more worlds had found before it. One that is cut short is not.
#[test]
fn a_settled_turn_overrules_what_was_held() {
    let _alone = alone();
    let (kwg, view) = small();
    let klv = crate::leaves::fallback();
    let before = published::Leader { action: Action::Pass, score: 0, source: "analysis", rounds: 3, samples: 1 << 40, mean: 0.5, proven: false };
    let run = |settings: Settings| {
        let board = std::sync::Arc::new(published::Board::for_root(&view));
        published::with(&board, || {
            published::post(&view, before);
            published::hold(|l| l.samples);
            let r = solve(&kwg, &klv, &view, &settings, |_| ());
            (r, published::held(), board.latest().unwrap())
        })
    };
    let (cut, held, _) = run(Settings { threads: 2, passes: Some(1), ..Default::default() });
    assert!(!cut.finished && held == Some(before));
    // One move has no rival, so its first pass settles it.
    let only = vec![cut.best().action];
    let (r, held, latest) = run(Settings { threads: 2, only, deadline: Some(Deadline::from(Instant::now() + Duration::from_secs(20))), ..Default::default() });
    assert!(r.finished, "{:?}", r.passes);
    let best = r.best();
    assert!(held.is_none() && latest.source == "late-mid" && latest.action == best.action, "{latest:?}");
    assert_eq!(latest.samples, best.cells.iter().sum::<usize>() as u64);
}

#[test]
fn a_panic_stops_a_thread_in_its_task() {
    let _alone = alone();
    let (kwg, view) = small();
    crate::player::crew::linger::stops(|| _ = solve(&kwg, &crate::leaves::fallback(), &view, &Settings { threads: 3, ..Default::default() }, |_| ()));
}

/// Racks and splits without a lexicon.
#[test]
fn worlds_and_splits_are_even() {
    let mut unseen = [0; 27];
    [(0, 3), (4, 2), (13, 2), (18, 2), (21, 1), (25, 1), (26, 1)].iter().for_each(|&(t, n): &(usize, u8)| unseen[t] = n);
    // Every tile of the pool is in every place once in a block.
    let mut splits = Splits::new(&unseen, 5, 9);
    for _ in 0..3 {
        let mut places = [[0u8; 27]; 5];
        for _ in 0..12 {
            let (theirs, bag) = splits.next();
            assert_eq!(count(&theirs), 7);
            let mut all = theirs;
            bag[..5].iter().for_each(|&t| all[usize::from(t)] += 1);
            assert_eq!(all, unseen);
            places.iter_mut().zip(bag).for_each(|(p, t)| p[usize::from(t)] += 1);
        }
        assert!(places.iter().all(|p| *p == unseen));
    }
    // Racks come by weight, evenly from the start: 792 physical ones.
    let view = View { board: [0; 225], rack: [0; 27], unseen, opponent_rack_size: 7, scores: [0; 2], scoreless: 0, last: None };
    let worlds = Worlds::new(&view, None, 3);
    assert_eq!(RackWeights::uniform(&view).racks().iter().map(|r| r.1).sum::<f64>(), 792.);
    for n in [64, 512] {
        let blanks: usize = (0..n).map(|at| {
            let w = worlds.at(at);
            let mut all = w.theirs;
            w.bag[..5].iter().for_each(|&t| all[usize::from(t)] += 1);
            assert_eq!(all, unseen, "world {at}");
            usize::from(w.theirs[26])
        }).sum();
        // The opponent holds the blank in 7 of 12.
        assert!((blanks as f64 - n as f64 * 7. / 12.).abs() <= 2., "{blanks} of {n}");
    }
}

#[test]
fn chances_and_losses_are_in_order() {
    assert!((-140..80).all(|s| chance(s) <= chance(s + 1)));
    assert_eq!((chance(-1000), chance(1000)), (0., 1.));
    assert!((loss(0., 1.) - 0.3989).abs() < 1e-3 && loss(3., 1.) < 1e-3 && loss(0.1, 0.) == 0.);
    assert!((loss(-2., 1e-4) - 2.).abs() < 1e-6, "a move sure to be better by two");
    // An early lead of three errors is not settled yet.
    assert!(!certain(doubt(0.19, 0.065 * 0.065)) && certain(doubt(0.6, 0.065 * 0.065)));
    // A clear lead is no end, on a clock either.
    assert!(done(1, 0., true, false) && !done(1, TUNING.settled, true, false) && !done(1, 0., true, true) && !done(0, 0., true, false));
    // Nor is a leader that has not caught up.
    assert!(!done(1, 0., false, false));
    // The clock ran out on a settled question, or on an open one.
    assert!(settles(false, true, TUNING.settled, true) && !settles(false, true, 2. * TUNING.settled, true) && settles(true, true, 2. * TUNING.settled, true));
    // Work was all there was, or the leader still had to catch up.
    assert!(!settles(false, false, 0., true) && !settles(false, true, 0., false) && !settles(true, true, 0., false));
    // More racks leave less open.
    assert!((1..50).all(|n| left_open(0.0025, 0.02, n + 1) < left_open(0.0025, 0.02, n)));
}

/// A move that lies `gap` behind, give or take `error`, after these racks at
/// the levels of a turn.
fn claim(gap: f64, error: f64, cells: [usize; TURN]) -> Claim {
    Claim { gap, error, cells: std::array::from_fn(|l| cells.get(l).copied().unwrap_or(0)) }
}

/// A new leader (0) is played once it was tried on half the racks of the move
/// before it (1). Until then that one is, unless it lies too far behind.
#[test]
fn a_new_leader_is_played_once_it_has_caught_up() {
    let of = |racks: [usize; TURN], behind: f64, third: Claim| answer(&[claim(0., 0., racks), claim(behind, 0.01, [900, 90, 8, 4]), third], 0, 1);
    let third = claim(0.022, 0.01, [600, 60, 6, 4]);
    // Level by level: racks at one do not stand in for those at another.
    for racks in [[900, 90, 8, 0], [900, 90, 3, 4], [900, 44, 8, 4], [449, 90, 8, 4], [1_200, 40, 12, 8]] {
        assert_eq!(of(racks, 0.02, third), 1, "{racks:?}");
        assert_eq!(of(racks, 0.03, third), 1, "{racks:?}");
        // Over three errors behind: the best that has caught up, if one is near.
        assert_eq!(of(racks, 0.031, third), 2, "{racks:?}");
        assert_eq!(of(racks, 0.031, claim(0.022, 0.01, [600, 60, 6, 0])), 0, "{racks:?}");
        assert_eq!(of(racks, 0.031, claim(0.04, 0.01, [900, 90, 8, 4])), 0, "{racks:?}");
    }
    // One look behind, and half. The move before it no longer counts.
    for racks in [[900, 90, 8, 4], [600, 60, 6, 4], [450, 45, 4, 2]] {
        assert_eq!(of(racks, 0.001, third), 0, "{racks:?}");
    }
    // Nothing was tried yet.
    assert_eq!(answer(&[claim(0., 0., [0; TURN]), claim(0., 0.1, [0; TURN])], 0, 1), 0);
}

/// While the answer waits for the leader to catch up, another move takes its
/// place for points only if it is as good, no better, and was asked as much.
#[test]
fn points_bring_no_new_leader_back() {
    use super::points::as_good;
    let give = crate::player::even::GIVE;
    // The answer leads: as before, whoever is close.
    assert!(as_good(give, true, false) && as_good(0., true, true) && !as_good(2. * give, true, true));
    // It does not: the new leader, a move that looks better, and one level with it.
    assert!(!as_good(-0.0378, false, false) && !as_good(-0.0373, false, true) && as_good(-give / 2., false, true));
    assert!(!as_good(0., false, false) && as_good(give, false, true) && !as_good(2. * give, false, true));
}

/// A leader that has to catch up has work before anything else, also where no
/// rival is worth another question. Then the plan is empty.
#[test]
fn the_plan_lets_a_leader_catch_up_first() {
    let standing = |gap: f64, cells: [usize; 2]| Standing { gap, noise: [0.2; DEPTH], cells: std::array::from_fn(|l| cells.get(l).copied().unwrap_or(0)), cost: [1.; DEPTH] };
    let work = |moves: &[Standing]| Plan { moves, lead: 0, apart: [1e-4; DEPTH], first: [8, 6, 4, 4, 4, 4, 4, 4, 4, 4], top: 1, opening: false }.spend(500.).0;
    let moves = [standing(0., [600, 0]), standing(0.9, [900, 40])];
    let cells = work(&moves);
    assert_eq!((cells[0][..2].to_vec(), cells[1]), (vec![900, 40], moves[1].cells));
    let moves = [standing(0., [900, 40]), standing(0.9, [900, 40])];
    assert!(work(&moves).iter().zip(&moves).all(|(c, m)| *c == m.cells));
}

/// The first five moves of position 27 as they stood when the clock cut the
/// turn at 13 seconds. The leader, J7 with the Q, won 21% of 200 worlds. The
/// one before it, N15 with the Q, won 48%: it is fourth here.
#[test]
fn position_27_plays_the_leader_before_the_new_one() {
    let moves = [
        claim(0., 0., [3_084, 40, 135, 0]),
        claim(0.00011, 0.03598, [10_432, 202, 135, 0]),
        claim(0.00055, 0.03152, [10_432, 303, 135, 0]),
        claim(0.03780, 0.03177, [10_432, 454, 135, 0]),
        claim(0.03998, 0.03386, [10_432, 454, 135, 0]),
    ];
    assert_eq!(answer(&moves, 0, 3), 3);
}

/// Racks past the first thousand are summed up in blocks, in whatever order
/// they come, and a block counts once it is complete.
#[test]
fn racks_in_blocks_say_what_the_racks_say() {
    let mut arm = Arm { steps: Default::default(), mean: [0.; DEPTH], gap: 0., noise: [0.; DEPTH] };
    let all: Vec<[f32; 2]> = (0..5_000).map(|at| [(at % 7) as f32, 1.]).collect();
    arm.add(0, 3_000, &all[3_000..]);
    arm.add(0, 0, &all[..2_999]);
    // Rack 2,999 is missing, and with it 2,996 to 2,998.
    assert_eq!(arm.cells()[0], 4_996);
    arm.add(0, 2_999, &all[2_999..3_000]);
    assert_eq!(arm.cells()[0], 5_000);
    let sum = arm.known(0).fold([0.; 2], |s, (_, _, x)| [s[0] + x[0], s[1] + x[1]]);
    assert_eq!(sum, [all.iter().map(|x| f64::from(x[0])).sum(), 5_000.]);
    // Every level of an analysis tries more than the one before.
    assert!((1..DEPTH).all(|l| care(l).0 > care(l - 1).0 && care(l).1 > care(l - 1).1 && care(l).2 >= care(l - 1).2));
}

/// An analysis is never settled, and something is always done.
#[test]
#[ignore = "set CRAB_LEXICA and CRAB_LATE_VIEWS"]
fn an_analysis_goes_on_until_it_is_stopped() {
    let _alone = alone();
    let (kwg, klv) = files();
    for bag in [5, 9, 13] {
        let case = cases().into_iter().find(|c| c.bag == bag).unwrap();
        let stop = AtomicBool::new(false);
        let mut seen: Vec<(Duration, u64)> = Vec::new();
        let r = solve(&kwg, &klv, &case.view, &Settings { threads: 3, endless: true, whole: true, stop: Some(&stop), ..Default::default() }, |r| {
            seen.push((r.elapsed, r.playouts));
            stop.store(r.elapsed > Duration::from_secs(4), Relaxed);
        });
        let gap = seen.windows(2).map(|w| w[1].0 - w[0].0).max().unwrap();
        println!("bag {bag}: {} reports, at most {gap:?} apart, {} play-outs, racks by level {:?}, doubt {:.1e}", seen.len(), r.playouts, r.best().cells, r.doubt);
        assert!(!r.finished && r.elapsed < Duration::from_secs(8));
        // On a full machine a thread may wait long for a processor.
        assert!(gap < Duration::from_secs(2) && seen.windows(2).filter(|w| w[1].1 <= w[0].1).count() * 10 < seen.len(), "{seen:?}");
        assert!(r.best().cells[1] > 0, "{:?}", r.best().cells);
    }
}

/// A turn with time to spare looks past the hundred best static moves, which
/// with a blank can be one bingo in many spellings.
#[test]
fn a_long_turn_compares_more_moves() {
    let place = |n: usize, at: usize| Action::Place(std::array::from_fn(|i| if i < n { (at * 8 + i + 1) as u16 } else { 0 }));
    let rows: Vec<Row> = (0..2_000).map(|at| (place(if at < 10 || at == 122 { 5 } else { 7 }, at), 0, -(at as f32))).collect();
    let turn = |ms, threads| {
        let deadline = Deadline::from(Instant::now() + Duration::from_millis(ms));
        field::choose(rows.clone(), field::width(threads, Some(&deadline)))
    };
    let (short, long) = (turn(500, 4), turn(10_000, 6));
    assert_eq!((short.len(), long.len()), (100, 1_000));
    assert!(!short.contains(&rows[122]) && long.contains(&rows[122]));
    assert_eq!(field::width(6, None), 100);
}

/// While the search may not end, its plan has work: for rivals level, close
/// and far behind, on few racks and on many. The first line is a rival the
/// plan by a normal's tails had done with.
#[test]
fn the_plan_has_work_until_the_search_may_end() {
    assert!(certain(loss(0.105, left_open(0.01, 0.2, 160))) && !certain(doubt(0.105, left_open(0.01, 0.2, 160))));
    for gap in [0., 0.001, 0.01, 0.03, 0.105, 0.2, 0.4] {
        for racks in [8, 40, 160, 640, 10_000, 100_000] {
            let standing = |gap| Standing { gap, noise: [0.2; DEPTH], cells: std::array::from_fn(|l| if l == 0 { racks } else { 0 }), cost: [1.; DEPTH] };
            let moves = [standing(0.), standing(gap)];
            let plan = Plan { moves: &moves, lead: 0, apart: [0.01; DEPTH], first: [8; DEPTH], top: 0, opening: false };
            let (cells, _) = plan.spend(500.);
            assert!(cells[1][0] > racks || certain(doubt(gap, plan.variance(1, &moves[1].cells))), "{gap} behind on {racks} racks: no work, and the search may not end");
        }
    }
}

/// A search on a clock that ends by itself has no doubt left, by the line its
/// plan reads.
#[test]
fn a_search_that_ends_by_itself_is_certain() {
    let _alone = alone();
    let (kwg, view) = small();
    let klv = crate::leaves::fallback();
    let first = solve(&kwg, &klv, &view, &Settings { threads: 2, passes: Some(3), ..Default::default() }, |_| ());
    // The best move and the worst, which is well behind.
    let only = vec![first.lines[0].action, first.lines.last().unwrap().action];
    let r = solve(&kwg, &klv, &view, &Settings { threads: 2, only, deadline: Some(Deadline::from(Instant::now() + Duration::from_secs(30))), ..Default::default() }, |_| ());
    assert!(r.finished && certain(r.doubt), "finished {}, doubt {:e}, gap {} ({})", r.finished, r.doubt, r.lines[1].gap, r.lines[1].gap_se);
}

/// A search stopped before its first play-out answers the static move: not a
/// pass, and not a move that empties the bag because deeper levels favour it.
#[test]
#[ignore = "set CRAB_LEXICA and CRAB_LATE_VIEWS"]
fn no_time_is_the_static_move() {
    let _alone = alone();
    let (kwg, klv) = files();
    let over = AtomicBool::new(true);
    for case in cases().into_iter().filter(|c| BAGS.contains(&c.bag)).take(60) {
        let r = solve(&kwg, &klv, &case.view, &Settings { threads: 1, stop: Some(&over), ..Default::default() }, |_| {});
        assert_eq!((r.playouts, r.best().action, r.best().score), (0, unsearched_move(&kwg, &klv, &case.view).0, unsearched_move(&kwg, &klv, &case.view).1), "{}", case.at);
    }
}

/// A turn without room for the play-outs asked for is handed back early, and
/// one with room is not. The threads of the first are gone soon after, so
/// that they take no processor from the caller's other search.
#[test]
#[ignore = "set CRAB_LEXICA and CRAB_LATE_VIEWS"]
fn a_short_turn_is_handed_back() {
    let _alone = alone();
    let (kwg, klv) = files();
    let case = cases().into_iter().find(|c| c.bag == 7 && (c.view.scores[0] - c.view.scores[1]).abs() < 10).unwrap();
    let run = |threads, least| {
        let deadline = Some(Deadline::from(Instant::now() + Duration::from_secs(4)));
        solve(&kwg, &klv, &case.view, &Settings { threads, deadline, least, ..Default::default() }, |_| {})
    };
    for threads in [1, 4] {
        while AT_WORK.load(Relaxed) > 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        let handed = run(threads, Some(u64::MAX));
        let back = Instant::now();
        assert!(handed.short && handed.elapsed < Duration::from_secs(1), "{:?}", handed.elapsed);
        while AT_WORK.load(Relaxed) > 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        println!("{threads} threads: handed back after {:?}, all gone {:?} later", handed.elapsed, back.elapsed());
        assert!(back.elapsed() < Duration::from_secs(1), "{:?}", back.elapsed());
    }
    assert!(!run(1, Some(1)).short && !run(1, None).short);
    // The thread that goes on with the turn is an ordinary one again, and
    // stays ahead only where the move comes from here.
    #[cfg(windows)]
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let board = Arc::new(published::Board::for_root(&case.view));
            published::with(&board, || {
                let before = Ahead::now();
                assert!(run(4, Some(u64::MAX)).short);
                assert_eq!(Ahead::now(), before);
                assert!(!run(4, None).short && Ahead::now() > before);
            });
        });
    });
    let soon = |ms| Deadline::from(Instant::now() + Duration::from_millis(ms));
    assert!(BAGS.into_iter().all(|bag| !has_time(bag, 12, &soon(30)) && has_time(bag, 12, &soon(3_000))));
}

/// At the deadline, on a stop and when the turn is handed back, whatever the
/// threads are doing. The late ones leave the next search alone.
#[test]
#[ignore = "set CRAB_LEXICA and CRAB_LATE_VIEWS"]
fn answers_on_time_with_a_thread_missing() {
    let _alone = alone();
    let (kwg, klv) = files();
    let ms = Duration::from_millis;
    for case in chosen().into_iter().take(2) {
        let run = |settings: Settings| solve(&kwg, &klv, &case.view, &settings, |_| {});
        let fixed = || {
            let r = run(Settings { threads: 3, passes: Some(2), ..Default::default() });
            r.lines.iter().map(|l| (l.action, l.win.to_bits(), l.gap.to_bits(), l.cells)).collect::<Vec<_>>()
        };
        let before = fixed();
        let in_time = |what: &str, start: Instant, due: Duration| {
            let took = start.elapsed();
            println!("{what}: due after {due:?}, back after {took:?}");
            assert!(took < due + ms(1_000), "{what}: {took:?} instead of {due:?}");
        };
        for threads in [1, 3] {
            DAWDLE.store(true, Relaxed);
            let start = Instant::now();
            let r = run(Settings { threads, deadline: Some(Deadline::from(start + ms(300))), ..Default::default() });
            in_time("deadline", start, ms(300));
            assert!(!r.finished && !r.short);
            let start = Instant::now();
            let r = run(Settings { threads, deadline: Some(Deadline::from(start + ms(2_400))), least: Some(u64::MAX), ..Default::default() });
            in_time("handed back", start, ms(300));
            assert!(r.short);
            let told = AtomicBool::new(false);
            std::thread::scope(|scope| {
                // On a full machine this thread wakes late too: time counts
                // from the stop, not from when it was planned.
                let teller = scope.spawn(|| {
                    std::thread::sleep(ms(300));
                    let at = Instant::now();
                    told.store(true, Relaxed);
                    at
                });
                run(Settings { threads, stop: Some(&told), ..Default::default() });
                let back = Instant::now();
                let late = back.saturating_duration_since(teller.join().unwrap());
                println!("stop: back {late:?} after it");
                assert!(late < ms(1_000), "stop: back {late:?} after it");
            });
            DAWDLE.store(false, Relaxed);
            assert_eq!(fixed(), before);
        }
    }
}

/// The same report from the same passes on any number of threads, and a
/// reply that does not know the bag.
#[test]
#[ignore = "set CRAB_LEXICA and CRAB_LATE_VIEWS"]
fn fixed_passes_and_blind_replies() {
    let _alone = alone();
    let (kwg, klv) = files();
    for case in chosen().into_iter().take(3) {
        let run = |threads| {
            let r = solve(&kwg, &klv, &case.view, &Settings { threads, passes: Some(4), ..Default::default() }, |_| {});
            r.lines.iter().map(|l| (l.action, l.win.to_bits(), l.gap.to_bits(), l.gap_se.to_bits(), l.cells)).collect::<Vec<_>>()
        };
        assert_eq!(run(1), run(3));
        let shared = Shared::new(&case.view);
        let mut worker = worker(&kwg, &klv, &shared, &case.view);
        let root = root_of(&kwg, &klv, &case.view, 5);
        let row = *root.rows.iter().find(|r| (1..root.bag).contains(&takes(r.0))).unwrap();
        let world = root.worlds.at(0);
        let s = root.seat.after((row.0, row.1), &world.theirs, &world.bag[..root.bag]);
        worker.ground.push(row.0);
        let reply = worker.reply(&s, 1).unwrap();
        // The same view with our rack and the bag dealt anew.
        let mut other = s;
        let left = usize::from(s.left);
        let mut pool: Vec<u8> = s.racks[0].rack().iter().enumerate().flat_map(|(t, &n)| std::iter::repeat_n(t as u8, n.into())).chain(s.bag[..left].iter().copied()).collect();
        pool.reverse();
        let (held, bag) = pool.split_at(pool.len() - left);
        other.racks[0] = held.iter().fold(Tiles::default(), |sum, &t| sum + Tiles::one(t));
        other.bag[..left].copy_from_slice(bag);
        let fresh = Shared::new(&case.view);
        let mut second = self::worker(&kwg, &klv, &fresh, &case.view);
        second.ground.push(row.0);
        assert_eq!(second.reply(&other, 1), Some(reply));
    }
}

/// Static play on the workers' board from every bag: the moves, racks, draws
/// and scores of `player::best` and `State`, exchanges included.
#[test]
#[ignore = "requires the NWL23 files"]
fn play_outs_are_the_static_policys() {
    let _alone = alone();
    let (kwg, klv) = files();
    let mut rng = Rng::new(3);
    let mut exchanges = 0;
    for bag in BAGS {
        for case in cases().into_iter().filter(|c| c.bag == bag).take(env("N", 4)) {
            let shared = Shared::new(&case.view);
            let mut worker = worker(&kwg, &klv, &shared, &case.view);
            let root = root_of(&kwg, &klv, &case.view, 9);
            for at in 0..env("EACH", 40) {
                // Any move of the first ones, and now and then the last: an
                // exchange or a pass.
                let n = root.rows.len();
                let row = root.rows[if at % 8 == 0 { n - 1 - rng.below(n.min(100)) } else { rng.below(n.min(30)) }];
                let world = root.worlds.at(at);
                let mut old = State {
                    kwg: &kwg, board: case.view.board, prepared: Prepared::new(&kwg, &case.view.board), racks: [case.view.rack, world.theirs],
                    bag: DrawBag::new(&world.bag[..bag]), scores: case.view.scores, turn: 0, scoreless: case.view.scoreless, terminal: false,
                };
                old.play(row.0, row.1, &mut Rng::new(world.bag[0].into()));
                old.bag.reverse();
                worker.ground.push(row.0);
                let mut new = root.seat.after((row.0, row.1), &world.theirs, &world.bag[..bag]);
                loop {
                    let left = usize::from(new.left);
                    assert_eq!((new.scores, new.me(), new.scoreless, new.terminal, &new.bag[..left]), (old.scores, old.turn, old.scoreless, old.terminal, &old.bag[..]));
                    assert_eq!((new.racks.map(Tiles::rack), worker.ground.plate.tiles), (old.racks, old.board));
                    if old.terminal {
                        break;
                    }
                    let next = best(&kwg, &klv, &old);
                    assert_eq!(worker.finder.best(&mut worker.ground, &new), next, "bag {bag}, world {at}");
                    exchanges += usize::from(matches!(next.0, Action::Exchange(_)));
                    old.play(next.0, next.1, &mut Rng::new(0));
                    old.bag.reverse();
                    worker.ground.push(next.0);
                    step(&mut new, next);
                }
                worker.ground.back_to(0);
            }
        }
    }
    println!("{exchanges} exchanges");
}

fn worker<'a>(kwg: &'a Kwg, klv: &'a Klv, shared: &'a Shared, view: &View) -> Worker<'a> {
    let prepared = Prepared::new(kwg, &view.board);
    Worker::new(kwg, klv, shared, &tiles_of(view), &view.board, &prepared, Instant::now() + Duration::from_secs(1 << 20), &NEVER)
}

fn files() -> (Kwg, Klv) {
    let dir = std::env::var("CRAB_LEXICA").expect("CRAB_LEXICA: the folder of NWL23.kwg and NWL23.klv2");
    let read = |name: &str| std::fs::read(format!("{dir}/{name}")).unwrap();
    let kwg = Kwg::from_bytes(&read("NWL23.kwg")).unwrap();
    kwg.word_map();
    (kwg, Klv::from_bytes(&read("NWL23.klv2")).unwrap())
}

struct Case {
    at: usize,
    bag: usize,
    view: View,
    played: String,
}

fn cases() -> Vec<Case> {
    let path = std::env::var("CRAB_LATE_VIEWS").expect("CRAB_LATE_VIEWS: recorded positions, one JSON object a line");
    let n = |x: &Json| x.as_i64().unwrap();
    let rack = |x: &Json| -> Rack { std::array::from_fn(|i| n(&x[i]) as u8) };
    std::fs::read_to_string(path).unwrap().lines().enumerate().map(|(at, l)| {
        let v: Json = serde_json::from_str(l).unwrap();
        let view = View {
            board: std::array::from_fn(|i| n(&v["board"][i]) as u8),
            rack: rack(&v["rack"]),
            unseen: rack(&v["unseen"]),
            opponent_rack_size: n(&v["opp"]) as usize,
            scores: [n(&v["scores"][0]) as i32, n(&v["scores"][1]) as i32],
            scoreless: n(&v["scoreless"]) as u8,
            last: None,
        };
        Case { at, bag: n(&v["bag"]) as usize, view, played: v["played"].as_str().unwrap_or("").into() }
    }).collect()
}

fn tiles_of(view: &View) -> Rack {
    std::array::from_fn(|t| view.rack[t] + view.unseen[t])
}

fn env(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// The recorded positions asked for: BAG, MARGIN, SKIP and N.
fn chosen() -> Vec<Case> {
    let (bag, margin) = (env("BAG", 0), env("MARGIN", 60) as i32);
    cases()
        .into_iter()
        .filter(|c| if bag == 0 { (5..=7).contains(&c.bag) } else { c.bag == bag })
        .filter(|c| (c.view.scores[0] - c.view.scores[1]).abs() <= margin)
        .skip(env("SKIP", 0))
        .take(env("N", 8))
        .collect()
}

/// A move as the arena writes it: "11I IgNATIA 77", "K4 W.V 20", "-EEI 0".
fn parse(text: &str) -> Option<Action> {
    let mut parts = text.split_whitespace();
    let (at, word) = (parts.next()?, parts.next()?);
    if let Some(tiles) = at.strip_prefix('-') {
        let mut out = [0; 27];
        tiles.bytes().for_each(|b| out[if b == b'?' { 26 } else { usize::from(b - b'A') }] += 1);
        return Some(if tiles.is_empty() { Action::Pass } else { Action::Exchange(out) });
    }
    let across = at.as_bytes()[0].is_ascii_digit();
    let row: usize = at.chars().filter(char::is_ascii_digit).collect::<String>().parse().ok()?;
    let column = usize::from(at.bytes().find(u8::is_ascii_uppercase)? - b'A');
    let start = (row - 1) * 15 + column;
    let mut slots = [0; 7];
    let mut n = 0;
    for (i, b) in word.bytes().enumerate().filter(|x| x.1 != b'.') {
        let q = start + i * if across { 1 } else { 15 };
        slots[n] = ((q + 1) << 6) as u16 | if b.is_ascii_lowercase() { 32 } else { 0 } | u16::from(b.to_ascii_uppercase() - b'A');
        n += 1;
    }
    Some(Action::Place(slots))
}

fn text(action: Action, score: i32) -> String {
    match action {
        Action::Place(slots) => {
            let mut out = String::new();
            for s in slots.into_iter().take_while(|&s| s != 0) {
                let q = (s >> 6) as usize - 1;
                out += &format!("{}{}{} ", (b'A' + (q % 15) as u8) as char, q / 15 + 1, (if s & 32 != 0 { b'a' } else { b'A' } + (s & 31) as u8) as char);
            }
            out + &score.to_string()
        }
        Action::Exchange(r) => format!("-{} 0", r.iter().enumerate().flat_map(|(t, &n)| std::iter::repeat_n(if t == 26 { '?' } else { (b'A' + t as u8) as char }, n.into())).collect::<String>()),
        Action::Pass => "- 0".into(),
    }
}

fn root_of(kwg: &Kwg, klv: &Klv, view: &View, seed: u64) -> Root {
    let bag = count(&view.unseen) - view.opponent_rack_size;
    let prepared = Prepared::new(kwg, &view.board);
    let rows = crate::movegen::words::top_k_klv(&prepared, &view.rack, bag, klv, usize::MAX)
        .into_iter().map(|m| (m.action, m.score, m.equity)).collect();
    Root {
        seat: Seat { rack: view.rack, scores: view.scores, scoreless: view.scoreless },
        seat_board: view.board,
        cells: prepared.cells,
        bag,
        worlds: Worlds::new(view, None, seed),
        rows,
    }
}

/// `f` on 0..n over THREADS threads, each with its own worker; answers in order.
fn spread_out<'a, T: Send>(kwg: &'a Kwg, klv: &'a Klv, shared: &'a Shared, view: &View, n: usize, f: impl Fn(&mut Worker<'a>, usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let mut all: Vec<(usize, T)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..env("THREADS", 4)).map(|_| scope.spawn(|| {
            let mut worker = worker(kwg, klv, shared, view);
            let mut out = Vec::new();
            loop {
                let i = next.fetch_add(1, Relaxed);
                if i >= n {
                    return out;
                }
                out.push((i, f(&mut worker, i)));
            }
        })).collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    all.sort_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}

/// For replies met after root moves: every candidate's value on many splits.
#[test]
#[ignore = "a measurement"]
fn dump_replies() {
    let (kwg, klv) = files();
    let cases = chosen();
    let (field, tries) = (env("FIELD", 16), env("SPLITS", 96));
    for (first, case) in cases.iter().enumerate() {
    let shared = Shared::new(&case.view);
    let rows = spread_out(&kwg, &klv, &shared, &case.view, env("EACH", 6), |w, job| {
        let job = first + job * cases.len();
        let root = root_of(&kwg, &klv, &case.view, 1);
        let mut rng = Rng::new(job as u64);
        // A root move near the top that leaves tiles, then maybe one reply.
        let open: Vec<_> = root.rows.iter().take(40).filter(|r| takes(r.0) < root.bag).take(12).collect();
        if open.is_empty() {
            return None;
        }
        let row = open[rng.below(open.len())];
        let world = root.worlds.at(job);
        w.ground.back_to(0);
        w.ground.push(row.0);
        let mut s = root.seat.after((row.0, row.1), &world.theirs, &world.bag[..root.bag]);
        if rng.below(4) == 0 && !s.terminal {
            let row = w.finder.best(&mut w.ground, &s);
            w.ground.push(row.0);
            s.play_with(row, &mut rng);
        }
        if s.terminal || s.left == 0 {
            return None;
        }
        let me = s.me();
        let pool = (s.racks[1 - me] + s.bag()).rack();
        let seat = Seat { rack: s.racks[me].rack(), scores: [s.scores[me], s.scores[1 - me]], scoreless: s.scoreless };
        let bag = usize::from(s.left);
        let field = w.field(&seat.rack, bag, field);
        let mut splits = Splits::new(&pool, bag, job as u64 + 77);
        let mut values = vec![Vec::new(); field.len()];
        for _ in 0..tries {
            let (theirs, order) = splits.next();
            for (i, f) in field.iter().enumerate() {
                w.ground.push(f.0);
                let (p, spread) = w.judge(&seat.after((f.0, f.1), &theirs, &order[..bag]));
                w.ground.pop();
                values[i].push(json!([(p * 1000.).round() as i32, spread]));
            }
        }
        Some(json!({"at": case.at, "root_bag": case.bag, "bag": bag, "pool": count(&pool), "margin": seat.scores[0] - seat.scores[1],
            "equity": field.iter().map(|f| f.2).collect::<Vec<_>>(), "takes": field.iter().map(|f| takes(f.0)).collect::<Vec<_>>(), "values": values}))
    });
    rows.into_iter().flatten().for_each(|r| println!("REPLY {r}"));
    }
}

/// Root moves on common worlds: each level's step, rack by rack.
#[test]
#[ignore = "a measurement"]
fn dump_arms() {
    let (kwg, klv) = files();
    let cells: [usize; DEPTH] = std::array::from_fn(|l| env(&format!("L{l}"), [128, 24].get(l).copied().unwrap_or(0)));
    for case in chosen() {
        let shared = Shared::new(&case.view);
        let root = root_of(&kwg, &klv, &case.view, 1);
        let mut arms: Vec<usize> = (0..root.rows.len().min(env("ARMS", 6))).collect();
        for t in 1..=7 {
            arms.extend((0..root.rows.len()).filter(|&i| takes(root.rows[i].0) == t).take(1));
        }
        arms.sort_unstable();
        arms.dedup();
        let mut jobs = Vec::new();
        for level in (0..DEPTH).rev() {
            jobs.extend((0..cells[level]).flat_map(|at| arms.iter().map(move |&arm| (level, arm, at))));
        }
        let out = spread_out(&kwg, &klv, &shared, &case.view, jobs.len(), |w, i| {
            let (level, arm, at) = jobs[i];
            let row = root.rows[arm];
            let start = Instant::now();
            w.ground.push(row.0);
            let step = w.cell(&root, (row.0, row.1), at, level).unwrap();
            w.ground.pop();
            (step, start.elapsed().as_micros() as u64)
        });
        let rows: Vec<_> = arms.iter().map(|&arm| {
            let steps: Vec<Vec<_>> = (0..DEPTH).map(|l| jobs.iter().zip(&out).filter(|(j, _)| j.0 == l && j.1 == arm).map(|(_, o)| ((o.0[0] * 1000.).round() as i32, o.0[1].round() as i32)).collect()).collect();
            let time: Vec<u64> = (0..DEPTH).map(|l| jobs.iter().zip(&out).filter(|(j, _)| j.0 == l && j.1 == arm).map(|(_, o)| o.1).sum()).collect();
            json!({"move": text(root.rows[arm].0, root.rows[arm].1), "takes": takes(root.rows[arm].0), "equity": root.rows[arm].2, "steps": steps, "us": time})
        }).collect();
        println!("ARMS {}", json!({"at": case.at, "bag": case.bag, "margin": case.view.scores[0] - case.view.scores[1], "legal": root.rows.len(),
            "playouts": shared.playouts.load(Relaxed), "replies": shared.searched.load(Relaxed), "solves": shared.solves.load(Relaxed), "nodes": shared.nodes.load(Relaxed), "arms": rows}));
    }
}

/// The search itself on recorded positions, for MS milliseconds or PASSES.
#[test]
#[ignore = "a measurement"]
fn bench() {
    let (kwg, klv) = files();
    let passes = env("PASSES", 0);
    for case in chosen() {
        let start = Instant::now();
        let deadline = (passes == 0).then(|| Deadline::from(start + Duration::from_millis(env("MS", 1000) as u64)));
        // WIDTH: as many moves as that, whatever the time.
        let only = match env("WIDTH", 0) {
            0 => Vec::new(),
            n => field::choose(root_of(&kwg, &klv, &case.view, 0).rows, n).iter().map(|r| r.0).collect(),
        };
        let settings = Settings { threads: env("THREADS", 4), deadline, passes: (passes > 0).then_some(passes), max_level: env("LEVEL", TURN - 1), only, ..Default::default() };
        let mut path = Vec::new();
        let r = solve(&kwg, &klv, &case.view, &settings, |r| path.push(json!([r.elapsed.as_millis() as u64, text(r.best().action, r.best().score), (r.doubt * 1e5).round() / 1e5])));
        let lines: Vec<_> = r.lines.iter().take(6).map(|l| json!([text(l.action, l.score), (l.win * 1e4).round() / 1e4, (l.gap * 1e4).round() / 1e4, (l.gap_se * 1e4).round() / 1e4, l.cells])).collect();
        let played = parse(&case.played);
        println!("BENCH {}", json!({"at": case.at, "bag": case.bag, "margin": case.view.scores[0] - case.view.scores[1], "played": case.played,
            "same": played == Some(r.best().action), "choice": text(r.best().action, r.best().score),
            "played_rank": r.lines.iter().position(|l| Some(l.action) == played), "ms": r.elapsed.as_millis() as u64, "passes": r.passes, "finished": r.finished, "doubt": r.doubt, "work": r.work,
            "playouts": r.playouts, "replies": r.replies, "solves": r.solves, "nodes": r.nodes, "legal": r.lines.len(), "lines": lines, "path": path}));
    }
}

/// Prices moves on fresh common worlds, each level's step on its own number
/// of racks: the judge between choices. JOBS names lines {"at", "moves"}.
#[test]
#[ignore = "a measurement"]
fn judge() {
    let (kwg, klv) = files();
    let cases = cases();
    let cells: [usize; DEPTH] = std::array::from_fn(|l| env(&format!("L{l}"), [2048, 128].get(l).copied().unwrap_or(0)));
    let jobs: Vec<Json> = std::fs::read_to_string(std::env::var("JOBS").unwrap()).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    for job in jobs.iter().skip(env("SKIP", 0)).take(env("N", usize::MAX)) {
        let case = &cases[job["at"].as_u64().unwrap() as usize];
        let shared = Shared::new(&case.view);
        let root = root_of(&kwg, &klv, &case.view, 0x5eed_0000_0000_0077 ^ (env("SEED", 0) as u64) << 20);
        let moves: Vec<&str> = job["moves"].as_array().unwrap().iter().map(|m| m.as_str().unwrap()).collect();
        let rows: Vec<_> = moves.iter().map(|m| *root.rows.iter().find(|r| text(r.0, r.1) == **m || parse(m) == Some(r.0)).expect("a legal move")).collect();
        let mut tasks = Vec::new();
        for level in (0..DEPTH).rev() {
            tasks.extend((0..cells[level]).flat_map(|at| (0..rows.len()).map(move |m| (level, m, at))));
        }
        let start = Instant::now();
        let out = spread_out(&kwg, &klv, &shared, &case.view, tasks.len(), |w, i| {
            let (level, m, at) = tasks[i];
            w.ground.push(rows[m].0);
            let step = w.cell(&root, (rows[m].0, rows[m].1), at, level).unwrap()[0];
            w.ground.pop();
            step
        });
        let steps: Vec<Vec<Vec<f64>>> = (0..rows.len()).map(|m| (0..DEPTH).map(|l| tasks.iter().zip(&out).filter(|(t, _)| t.0 == l && t.1 == m).map(|(_, x)| (f64::from(*x) * 1e4).round() / 1e4).collect()).collect()).collect();
        println!("JUDGE {}", json!({"at": case.at, "bag": case.bag, "moves": moves, "steps": steps, "ms": start.elapsed().as_millis() as u64,
            "playouts": shared.playouts.load(Relaxed), "replies": shared.searched.load(Relaxed), "solves": shared.solves.load(Relaxed), "nodes": shared.nodes.load(Relaxed)}));
    }
}

/// What crab-deep-v2 plays today at the same budget: the six-ply screen on
/// half the time, then the refinement of its six finalists. From 8 tiles in
/// the bag on, the race alone.
#[cfg(feature = "joint-leaf")]
#[test]
#[ignore = "a measurement"]
fn today() {
    let (kwg, klv) = files();
    let threads = env("THREADS", 4);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    for case in chosen() {
        let start = Instant::now();
        let budget = Duration::from_millis(env("MS", 1000) as u64);
        let seed = 0x1234_5678 ^ case.at as u64;
        let race = if case.bag > 7 { budget } else { budget / 2 };
        let (screen, _) = crate::player::cutoff::search_deep_traced_with_deals(&kwg, &klv, &case.view, seed, start + race, u64::MAX, &pool, None, None);
        if case.bag > 7 {
            println!("TODAY {}", json!({"at": case.at, "bag": case.bag, "margin": case.view.scores[0] - case.view.scores[1], "played": case.played,
                "same": parse(&case.played) == Some(screen.action), "choice": text(screen.action, screen.score), "ms": start.elapsed().as_millis() as u64,
                "worlds": screen.candidates.iter().map(|c| c.samples).sum::<u64>()}));
            continue;
        }
        let d = crate::player::depletion::refine_replies(&kwg, &klv, &case.view, &RackWeights::uniform(&case.view), screen, seed, start + budget, threads, 6, false);
        println!("TODAY {}", json!({"at": case.at, "bag": case.bag, "margin": case.view.scores[0] - case.view.scores[1], "played": case.played,
            "same": parse(&case.played) == Some(d.action), "choice": text(d.action, d.score), "ms": start.elapsed().as_millis() as u64, "switched": d.switched}));
    }
}

/// First empty-bag positions of static lines with what static play makes of
/// them and what a solve does: the data behind [`chance`].
#[test]
#[ignore = "a measurement"]
fn dump_ends() {
    let (kwg, klv) = files();
    let each = env("EACH", 60);
    for case in chosen() {
        let shared = Shared::new(&case.view);
        let root = root_of(&kwg, &klv, &case.view, 11);
        let rows = spread_out(&kwg, &klv, &shared, &case.view, each, |w, at| {
            let mut rng = Rng::new((case.at * 1000 + at) as u64);
            let row = root.rows[rng.below(root.rows.len().min(24))];
            let world = root.worlds.at(at);
            let mut s = State {
                kwg: &kwg, board: case.view.board, prepared: Prepared::new(&kwg, &case.view.board), racks: [case.view.rack, world.theirs],
                bag: DrawBag::new(&world.bag[..root.bag]), scores: case.view.scores, turn: 0, scoreless: case.view.scoreless, terminal: false,
            };
            s.play(row.0, row.1, &mut Rng::new(world.bag[0].into()));
            while !s.terminal && !s.bag.is_empty() {
                let (a, b) = best(&kwg, &klv, &s);
                s.play(a, b, &mut Rng::new(0));
            }
            if s.terminal {
                return None;
            }
            let start = s.clone();
            let me = s.turn;
            let (mut plies, mut first, mut second) = (0, 0, 0);
            while !s.terminal {
                let (a, b) = best(&kwg, &klv, &s);
                if plies == 0 { first = b }
                if plies == 1 { second = b }
                s.play(a, b, &mut Rng::new(0));
                plies += 1;
            }
            let out = [0, 1].map(|k| i32::from(count(&s.racks[if k == 0 { me } else { 1 - me }]) == 0));
            let played = s.scores[me] - s.scores[1 - me];
            let r = w.solver.solve(&start.reply_view(), &start.prepared, env("CAP", 16_000) as u64, w.hard, [None; 3]).unwrap();
            let (mine, theirs) = (start.racks[me], start.racks[1 - me]);
            Some(vec![case.bag as i32, start.scores[me] - start.scores[1 - me], played, plies, first, second, out[0], out[1],
                count(&mine) as i32, count(&theirs) as i32, crate::player::points(&mine), crate::player::points(&theirs),
                mine[26].into(), theirs[26].into(), mine[18].into(), theirs[18].into(),
                r.wdl.map_or(-1, |o| 1 + o as i32), r.estimate, r.nodes as i32, me as i32])
        });
        rows.into_iter().flatten().for_each(|r| println!("END {}", r.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")));
    }
}

/// How long a turn's list of moves takes, with the rack given and with two
/// blanks in it.
#[test]
#[ignore = "a measurement"]
fn list_time() {
    let (kwg, klv) = files();
    for case in chosen() {
        let mut line = Vec::new();
        for blanks in [case.view.rack[26], 2] {
            let mut view = case.view.clone();
            while view.rack[26] < blanks {
                let t = (0..26).find(|&t| view.rack[t] > 0).unwrap();
                view.rack[t] -= 1;
                view.rack[26] += 1;
            }
            let start = Instant::now();
            let n = root_of(&kwg, &klv, &view, 0).rows.len();
            line.push(json!([blanks, n, start.elapsed().as_micros() as u64]));
        }
        println!("LIST {}", json!({"at": case.at, "list": line}));
    }
}
