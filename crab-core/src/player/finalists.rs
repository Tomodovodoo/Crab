//! The last few moves of a turn with eight tiles in the bag and up.
//!
//! The race of six-ply worlds ([`super::cutoff`]) tells most moves apart in a
//! fraction of a longer turn. What is left between the last few is no longer
//! noise but what those worlds get wrong: static replies, and a guess where
//! they stop. So once few moves are left and their gaps are known better than
//! that, the race hands them over ([`Turn::look`]) and the rest of the turn
//! goes to what better play changes, measured on common worlds
//! ([`super::analysis::deeper`]) and added to what the race knows, each part
//! shrunk by its own noise. A turn too short for this never gets here and
//! plays as it did.
//!
//! The work is done on a thread of its own, which owns all it needs. The turn
//! waits for news and never for the thread ([`Finalists`]): it leaves at its
//! deadline with the last judgement that came in. The news comes as the
//! answers of a [`Crew`] do, by one atomic step, so a thread stopped anywhere
//! does not hold up the turn either.
use super::{
    Candidate, View,
    analysis::{RackSampler, deeper::{Deals, Deeper, Judged, Known}},
    count,
    crew::{Ahead, Crew, Desk, behind_the_rest},
    cutoff::{StopReason, prior::{STAKE, at_stake}},
    published,
};
use crate::{belief::{RootBelief, snis}, klv::Klv, movegen::{Action, Kwg}};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

/// The bags whose last moves are played on: below them the late middle game
/// plays every line to its end anyway.
pub const LEAST_BAG: usize = 8;
/// The most moves handed over. Most of the work goes to the few that may
/// still win.
pub const MOST: usize = 8;
/// The fewest, where there are as many: a turn does not end because its leader
/// is far ahead. That says how little noise is left in six-ply worlds, not
/// whether they are right, and the time is lost if nobody uses it.
pub(super) const FEWEST: usize = 3;

/// What six-ply worlds leave open of a gap between two moves (variance), as
/// far as a turn can measure it, when the better one wins with chance `win`:
/// errors shrink in a decided game. Playing the same static lines on to the
/// end moves a gap by 0.6 to 0.8 points of 100 at 31 tiles and up. Below,
/// what an empty bag is worth is read with an error of about 1 to 2 at 15 to
/// 27 and of 2.9 at 8 to 14 ([`super::match_expectation::first_empty`]), and
/// static play to the end takes some of it away. Better replies add a little.
pub(super) fn open(bag: usize, win: f64) -> f64 {
    let even: f64 = match bag {
        31.. => 0.010,
        15..=30 => 0.013,
        _ => 0.025,
    };
    (even * (4. * win * (1. - win)).clamp(0.05, 1.)).powi(2)
}

/// The noise of a gap at which six-ply worlds have done their part, as a
/// share of what they leave open. It falls once a turn has more left than
/// `AMPLE` static moves for each move: then the better worlds get so far that
/// noise in the six-ply part would be most of the error. Looks lie a factor of
/// two in worlds apart, so on average a race stops at 0.7 of this.
const QUIET: f64 = 0.35;
const AMPLE: f64 = 100_000.;
/// Match points a move may still be worth, on average, and be let go.
const SAFE: f64 = STAKE / 4.;
/// Static moves a turn must have left, so that it can measure at least half
/// of what is open between the best three moves.
pub(super) const LEAST_WORK: f64 = 90_000.;
/// Fewer worlds do not know their own noise.
const LEAST_WORLDS: u64 = 192;

/// What the race knows of a move at a look.
#[derive(Clone, Copy, Debug)]
pub(super) struct Standing {
    pub arm: usize,
    pub value: f64,
    /// Sampling variance of its paired gap to the leader, 0 for the leader.
    pub noise: f64,
}

/// The part of a turn the race leaves to its last moves.
#[derive(Default)]
pub(super) struct Turn {
    bag: usize,
    /// The moves handed over, the leader first, by the race's numbers.
    pub handed: Vec<Standing>,
    /// Moves the last look let go: neither noise nor what is open can bring
    /// them back. Only in a turn long enough to hand over.
    pub gone: Vec<usize>,
}

impl Turn {
    /// None where the race goes on to the end of the turn.
    pub fn of(view: &View) -> Option<Self> {
        let bag = count(&view.unseen) - view.opponent_rack_size;
        (bag >= LEAST_BAG).then(|| Self { bag, ..Self::default() })
    }

    /// Whether the race has done its part after `worlds` worlds, and why.
    /// `standing` holds the moves still in it, the leader among them, and
    /// `work` is what the turn has left, in static moves of all threads, of
    /// which a move takes `each` in one world. None: more six-ply worlds.
    pub fn look(&mut self, leader: usize, standing: impl Iterator<Item = Standing>, worlds: u64, each: f64, work: f64) -> Option<StopReason> {
        self.gone.clear();
        if worlds < LEAST_WORLDS {
            return None;
        }
        let all: Vec<Standing> = standing.collect();
        let top = all.iter().find(|s| s.arm == leader).expect("the leader is in the race").value;
        let open = open(self.bag, top);
        let (mut last, mut gone): (Vec<Standing>, Vec<Standing>) =
            all.into_iter().partition(|s| s.arm == leader || at_stake(top - s.value, (s.noise + open).sqrt()) > SAFE);
        gone.sort_by(|a, b| b.value.total_cmp(&a.value).then(a.arm.cmp(&b.arm)));
        // Only the noise of moves still at stake is worth waiting for.
        let noise = last.iter().map(|s| s.noise).fold(0., f64::max);
        last.extend(gone.drain(..FEWEST.saturating_sub(last.len()).min(gone.len())));
        let quiet = QUIET * open * (AMPLE * last.len() as f64 / work).min(1.);
        let loud = noise / quiet;
        // Six-ply worlds until the gaps are quiet, and then the rest.
        let until_quiet = (loud - 1.).max(0.) * worlds as f64 * each * last.len() as f64;
        if work < until_quiet + LEAST_WORK {
            return None;
        }
        self.gone = gone.iter().map(|s| s.arm).collect();
        if last.len() == 1 {
            // No other move.
            return Some(StopReason::OnlyCandidate);
        }
        // Too many: a few more worlds may tell some of them apart.
        if loud > if last.len() > MOST { QUIET } else { 1. } {
            return None;
        }
        last.sort_by(|a, b| (b.arm == leader).cmp(&(a.arm == leader)).then(b.value.total_cmp(&a.value)).then(a.arm.cmp(&b.arm)));
        last.truncate(MOST);
        self.handed = last;
        Some(StopReason::HandedOver)
    }
}

/// What a search leaves behind for those who play its moves on.
fn known(standing: &[Standing]) -> Vec<Known> {
    let rivals = (standing.len() - 1).max(1) as f64;
    let ours = standing.iter().map(|s| s.noise / 2.).sum::<f64>() / rivals;
    standing.iter().map(|s| Known { value: s.value, noise: if s.noise == 0. { ours } else { s.noise / 2. } }).collect()
}

/// What the thread that plays moves on works with, all of it its own.
struct Job {
    kwg: Kwg,
    klv: Klv,
    view: View,
    moves: Vec<(Action, i32)>,
    known: Vec<Known>,
    belief: Option<Arc<RootBelief>>,
    seed: u64,
    threads: usize,
    until: Instant,
    waves: Option<usize>,
    gate: Option<Arc<dyn Fn() + Send + Sync>>,
    stop: Arc<AtomicBool>,
}

/// The moves as judged after one more wave. None: there will be no more.
type News = Option<Vec<Judged>>;

impl Job {
    /// Work of the first wave, small so that a turn on a busy machine hears
    /// something, and the share of all work so far a later one adds.
    const OPENING: f64 = 10_000.;
    const GROWTH: f64 = 0.25;

    fn work(&self, desk: &Desk<(), News>) {
        // Should it panic, the turn plays what it has heard.
        _ = catch_unwind(AssertUnwindSafe(|| self.play_on(desk)));
        desk.tell((0, None));
    }

    fn play_on(&self, desk: &Desk<(), News>) {
        let sampler: &RackSampler = &|world, rng| self.belief.as_ref().map(|b| b.sample_world(world, rng));
        let weigher = self.belief.as_ref().and_then(|b| b.weigher(&self.kwg, &self.klv, snis::threads()));
        let deals = Deals {
            sampler: self.belief.is_some().then_some(sampler), weigher: weigher.as_ref(), gate: self.gate.as_ref().map(|g| &**g as &(dyn Fn() + Sync)),
        };
        // Threads of its own: a wave holds all of them to its end, and a turn
        // that has left must not wait for that. Beside another search they
        // also come after its threads.
        let beside = self.gate.is_some();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(self.threads)
            .start_handler(move |_| if beside { behind_the_rest() }).build().expect("a pool");
        let mut deeper = Deeper::new(&self.kwg, &self.klv, &self.view, &self.moves, deals, self.seed);
        deeper.know(&self.known);
        let mut work = Self::OPENING;
        let mut spent = 0.;
        for wave in 0..self.waves.unwrap_or(usize::MAX) {
            let more = deeper.wave(&workers, &self.stop, Some(self.until), work);
            spent += work;
            work = work.max(spent * Self::GROWTH);
            desk.tell((wave, Some(deeper.judged())));
            if !more || self.stop.load(Relaxed) || Instant::now() >= self.until {
                break;
            }
        }
    }
}

/// A few moves being played on, and what is known of them so far.
pub struct Finalists {
    crew: Crew<(), News>,
    judged: Vec<Judged>,
    /// There will be no more news.
    over: bool,
    stop: Arc<AtomicBool>,
}

impl Drop for Finalists {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
    }
}

impl Finalists {
    /// Waves end so long before the turn does, at most, for their news to
    /// arrive.
    const EARLY: Duration = Duration::from_millis(8);

    /// Plays `moves` on, on `threads` threads, until `until`, the last of
    /// `waves` or a drop. `known` is what the caller's six-ply worlds say of
    /// each, `belief` the frozen read of the opponent's rack they were dealt
    /// by. Every thread calls `gate` before each world: it may wait there
    /// while the processors are needed elsewhere.
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        kwg: &Kwg, klv: &Klv, view: &View, moves: Vec<(Action, i32)>, known: Vec<Known>, belief: Option<Arc<RootBelief>>,
        seed: u64, threads: usize, until: Instant, waves: Option<usize>, gate: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let until = until - Self::EARLY.min(until.saturating_duration_since(Instant::now()) / 16);
        // Only the thread keeps it, so its end is not on the caller's clock.
        let job = Arc::new(Job {
            kwg: kwg.clone(), klv: klv.clone(), view: view.clone(), moves, known, belief, seed, threads, until, waves, gate, stop: stop.clone(),
        });
        Self { crew: Crew::start(1, &job, Job::work), judged: Vec::new(), over: false, stop }
    }

    /// Whether there was a judgement in it.
    fn hear(&mut self, news: News) -> bool {
        self.over |= news.is_none();
        news.map(|judged| self.judged = judged).is_some()
    }

    /// Waits for news, until `until` at most, and says whether some came.
    /// None: there will be no more.
    fn wait(&mut self, until: Instant) -> Option<bool> {
        if self.over {
            return None;
        }
        match self.crew.next(until, || Instant::now() >= until) {
            Some((_, news)) => self.hear(news).then_some(true),
            None => Some(false),
        }
    }

    /// The moves, best first, as judged by now. Empty before the first wave.
    /// Never waits.
    pub fn judged(&mut self) -> &[Judged] {
        for (_, news) in self.crew.all() {
            self.hear(news);
        }
        &self.judged
    }
}

/// A move played on, for the record and for those who weigh it further.
#[derive(Clone, Copy, Debug)]
pub struct Finalist {
    pub action: Action,
    pub score: i32,
    /// Match points, 0 to 1, the six-ply worlds corrected.
    pub value: f64,
    /// Six-ply value before that.
    pub before: f64,
    /// What it is behind the first one, and the standard error of that with
    /// all that is still open.
    pub gap: f64,
    pub se: f64,
    /// Deeper worlds.
    pub worlds: u64,
}

/// Plays the handed moves on for the rest of the turn: `field` holds the
/// race's moves by number. The candidates, which are the same moves ranked,
/// come back with the best first.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish(
    kwg: &Kwg, klv: &Klv, view: &View, field: &[Action], candidates: &mut Vec<Candidate>, handed: &[Standing],
    belief: Option<Arc<RootBelief>>, seed: u64, threads: usize, until: Instant, waves: Option<usize>,
) -> Vec<Finalist> {
    let raced: Vec<Candidate> = handed.iter().map(|h| {
        candidates.iter().find(|c| c.action == field[h.arm]).expect("a move of the race").clone()
    }).collect();
    let moves = raced.iter().map(|c| (c.action, c.score)).collect();
    let mut going = Finalists::start(kwg, klv, view, moves, known(handed), belief, seed, threads, until, waves, None);
    // This thread only waits, and must not be late.
    let _ahead = Ahead::to_the_answer(view);
    // The longest without a look at the caller's stop.
    const DEAF: Duration = Duration::from_millis(20);
    while Instant::now() < until && !published::answered() {
        match going.wait(until.min(Instant::now() + DEAF)) {
            None => break,
            Some(false) => continue,
            Some(true) => {}
        }
        if published::wanted() {
            let lead = &going.judged[0];
            let c = &raced[lead.at];
            published::post(view, published::Leader {
                action: c.action, score: c.score, source: "finalists", rounds: lead.worlds, samples: c.samples, mean: lead.value, proven: false,
            });
            let rounds = lead.worlds;
            published::table(view, "finalists", rounds, || going.judged.iter().map(|j| published::Row {
                action: raced[j.at].action, score: raced[j.at].score, win: j.value, samples: j.worlds, racing: true,
            }).collect());
        }
    }
    let lines: Vec<Finalist> = going.judged().iter().map(|j| {
        let c = &raced[j.at];
        Finalist { action: c.action, score: c.score, value: j.value, before: handed[j.at].value, gap: j.gap, se: j.se, worlds: j.worlds }
    }).collect();
    if !lines.is_empty() {
        candidates.retain(|c| lines.iter().all(|l| l.action != c.action));
        candidates.splice(0..0, going.judged.iter().map(|j| Candidate { mean: j.value, ..raced[j.at].clone() }));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::{Rng, cutoff::greedy::bench::roots, shortlist};

    /// The moves of a race: gap to the first, and that gap's standard error.
    fn race(gaps: &[(f64, f64)]) -> impl Iterator<Item = Standing> {
        let top = 0.5;
        gaps.iter().enumerate().map(move |(arm, &(gap, se))| Standing { arm, value: top - gap, noise: se * se })
    }

    #[test]
    fn the_race_hands_over_few_close_moves_once_noise_is_small_and_time_is_left() {
        let look = |gaps: &[(f64, f64)], worlds, work| {
            let mut t = Turn { bag: 40, ..Turn::default() };
            let stop = t.look(0, race(gaps), worlds, 5., work);
            (stop, t.handed.iter().map(|s| s.arm).collect::<Vec<_>>(), t.gone)
        };
        let on = || (None, vec![], vec![]);
        // Two close moves and one far behind.
        let close = [(0., 0.), (0.004, 0.003), (0.002, 0.003), (0.08, 0.003)];
        assert_eq!(look(&close, 3072, 2e5), (Some(StopReason::HandedOver), vec![0, 2, 1], vec![3]));
        // A long turn first brings the noise further down.
        assert_eq!(look(&close, 3072, 1e7), (None, vec![], vec![3]));
        // A turn too short for what comes after changes nothing, however
        // clear a move is; nor do the first worlds.
        assert_eq!(look(&close, 3072, 8e4), on());
        assert_eq!(look(&close, 96, 1e6), on());
        // Still too much noise: the race goes on without the hopeless one, if
        // there will be time.
        let loud = [(0., 0.), (0.004, 0.01), (0.005, 0.01), (0.08, 0.01)];
        assert_eq!(look(&loud, 384, 1e6), (None, vec![], vec![3]));
        assert_eq!(look(&loud, 384, 6e4), on());
        // Too many moves are told apart a little longer.
        let many = |se| [[(0., 0.)].as_slice(), &[(0.004, se); MOST + 1]].concat();
        assert_eq!(look(&many(0.004), 3072, 3e5), on());
        assert_eq!(look(&many(0.002), 12288, 3e5), (Some(StopReason::HandedOver), (0..MOST).collect(), vec![]));
        // Nothing that is open can cost the leader its place: the time goes to
        // the nearest rivals all the same.
        assert_eq!(look(&[(0., 0.), (0.08, 0.003), (0.1, 0.003), (0.09, 0.003)], 3072, 2e5), (Some(StopReason::HandedOver), vec![0, 1, 3], vec![2]));
        // Their noise is no reason to wait.
        assert_eq!(look(&[(0., 0.), (0.08, 0.01), (0.1, 0.01)], 3072, 2e5), (Some(StopReason::HandedOver), vec![0, 1, 2], vec![]));
        assert_eq!(look(&[(0., 0.)], 3072, 1e6), (Some(StopReason::OnlyCandidate), vec![], vec![]));
        // Late positions belong to other searches.
        let mut view = roots("mid").remove(0).0;
        assert!(Turn::of(&view).is_some());
        let spare = count(&view.unseen) - view.opponent_rack_size - (LEAST_BAG - 1);
        for _ in 0..spare {
            *view.unseen.iter_mut().max().unwrap() -= 1;
        }
        assert!(Turn::of(&view).is_none());
    }

    fn data() -> (Kwg, Klv) {
        let read = |key| std::fs::read(std::env::var(key).expect("CRAB_KWG and CRAB_KLV name the word list")).expect("its file");
        (Kwg::from_bytes(&read("CRAB_KWG")).unwrap(), Klv::from_bytes(&read("CRAB_KLV")).unwrap())
    }

    /// Close standings for the first moves of a static ranking.
    fn handed(kwg: &Kwg, klv: &Klv, view: &View, n: usize) -> (Vec<Action>, Vec<Candidate>, Vec<Standing>) {
        let field: Vec<Candidate> = shortlist(kwg, klv, view, 8).into_iter().map(|c| Candidate { samples: 3072, mean: 0.5, ..c }).collect();
        let standing = race(&[(0., 0.), (0.001, 0.003), (0.002, 0.003), (0.003, 0.003)][..n]).collect();
        (field.iter().map(|c| c.action).collect(), field, standing)
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn fixed_work_gives_one_answer_on_any_number_of_threads() {
        let (kwg, klv) = data();
        for band in ["high", "mid"] {
            let (view, seed) = roots(band).remove(3);
            let (field, all, standing) = handed(&kwg, &klv, &view, 3);
            let far = Instant::now() + Duration::from_secs(3600);
            let answers = [1, 5].map(|threads| {
                let mut candidates = all.clone();
                let lines = finish(&kwg, &klv, &view, &field, &mut candidates, &standing, None, seed, threads, far, Some(3));
                assert_eq!((lines.len(), candidates.len()), (3, all.len()));
                assert_eq!((candidates[0].action, candidates[0].mean), (lines[0].action, lines[0].value));
                assert!(lines[0].worlds > 0 && lines.iter().all(|l| l.se.is_finite() && (0. ..=1.).contains(&l.value)));
                lines.iter().map(|l| (l.action, l.value.to_bits(), l.gap.to_bits(), l.se.to_bits(), l.worlds)).collect::<Vec<_>>()
            });
            assert_eq!(answers[0], answers[1]);
        }
    }

    /// A leader far ahead is no reason to end the turn.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_clear_lead_is_played_on_until_the_end() {
        let (kwg, klv) = data();
        kwg.word_map();
        let (view, seed) = roots("mid").remove(3);
        let (field, mut candidates, _) = handed(&kwg, &klv, &view, 3);
        let standing: Vec<Standing> = race(&[(0., 0.), (0.4, 0.0005), (0.45, 0.0005)]).collect();
        let (from, time) = (Instant::now(), Duration::from_millis(1_500));
        let lines = finish(&kwg, &klv, &view, &field, &mut candidates, &standing, None, seed, 4, from + time, None);
        assert!(from.elapsed() > time - Duration::from_millis(100), "{:?}, {lines:?}", from.elapsed());
    }

    /// Two bingos with 18 to 21 tiles in the bag: both leave fourteen or
    /// fewer, so the first searched reply is never due and that level has
    /// nothing to do. It once cost nothing, was the best buy for ever, and
    /// only the leader got more worlds.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_level_with_nothing_to_do_does_not_starve_the_rival() {
        let (kwg, klv) = data();
        let (view, seed) = roots("mid").remove(3);
        let (field, mut candidates, standing) = handed(&kwg, &klv, &view, 2);
        let bag = count(&view.unseen) - view.opponent_rack_size;
        assert!((18..=21).contains(&bag) && field[..2].iter().all(|a| bag - count(&a.consumed()) <= 14), "{bag} tiles");
        let far = Instant::now() + Duration::from_secs(3600);
        let worlds: Vec<u64> = finish(&kwg, &klv, &view, &field, &mut candidates, &standing, None, seed, 4, far, Some(18)).iter().map(|l| l.worlds).collect();
        assert!(2 * worlds[1] > worlds[0], "{worlds:?}");
    }

    /// The system may stop the thread that brings the news anywhere: here one
    /// that does nothing else, faster than the caller reads. As in the crew's
    /// own test, a round in which the caller is still inside the allocator
    /// says nothing.
    #[cfg(windows)]
    #[test]
    fn a_thread_stopped_anywhere_holds_no_turn_up() {
        use crate::player::crew::tests::heap;
        use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThreadId() -> u32;
            fn OpenThread(access: u32, inherit: i32, id: u32) -> isize;
            fn SuspendThread(thread: isize) -> u32;
            fn ResumeThread(thread: isize) -> u32;
            fn CloseHandle(object: isize) -> i32;
        }
        fn work((id, stop): &(AtomicU32, Arc<AtomicBool>), desk: &Desk<(), News>) {
            // SAFETY: it only asks.
            id.store(unsafe { GetCurrentThreadId() }, SeqCst);
            while !stop.load(Relaxed) {
                desk.tell((0, Some(Vec::new())));
            }
        }
        let _one = heap::ONE.lock();
        let _ahead = Ahead::of_the_rest();
        heap::WATCHED.set(true);
        let mut held = 0;
        for round in 0..300 {
            let stop = Arc::new(AtomicBool::new(false));
            let job = Arc::new((AtomicU32::new(0), stop.clone()));
            let mut going = Finalists { crew: Crew::start(1, &job, work), judged: Vec::new(), over: false, stop };
            while job.0.load(SeqCst) == 0 {
                std::thread::sleep(Duration::from_millis(1));
            }
            // SAFETY: a thread of this process, which outlives `going`. The
            // right is to stop it and to let it go.
            let thread = unsafe { OpenThread(2, 0, job.0.load(SeqCst)) };
            let back = Arc::new(AtomicBool::new(false));
            let stopper = std::thread::spawn({
                let back = back.clone();
                move || {
                    let _ahead = Ahead::of_the_rest();
                    let begin = Instant::now();
                    while begin.elapsed() < Duration::from_micros(1000 + 7 * round) {
                        std::hint::spin_loop();
                    }
                    // SAFETY: as above.
                    unsafe { SuspendThread(thread) };
                    // Long enough to tell, but no test hangs.
                    while !back.load(Relaxed) && begin.elapsed() < Duration::from_secs(1) {
                        std::hint::spin_loop();
                    }
                    let inside = heap::INSIDE.load(SeqCst);
                    // SAFETY: as above.
                    unsafe {
                        ResumeThread(thread);
                        CloseHandle(thread);
                    }
                    inside
                }
            });
            let start = Instant::now();
            let until = start + Duration::from_millis(5);
            while Instant::now() < until {
                assert!(going.wait(until).is_some(), "it has not ended");
            }
            going.judged();
            let took = start.elapsed();
            back.store(true, Relaxed);
            let inside = stopper.join().unwrap();
            let slow = took > Duration::from_millis(500);
            assert!(!slow || inside, "{took:?} for 5 ms in round {round}, and not for memory");
            held += usize::from(slow);
        }
        heap::WATCHED.set(false);
        eprintln!("the heap was held in {held} of 300 rounds");
        assert!(held < 100, "{held} rounds say nothing");
    }

    /// The last news is heard before the end, and the end is told once more
    /// to whoever asks again.
    #[test]
    fn all_news_comes_before_the_end() {
        fn work(_: &(), desk: &Desk<(), News>) {
            (0..3).for_each(|at| desk.tell((at, Some(vec![Judged { at, value: 0.5, gap: 0., se: 0., worlds: 1 }]))));
            desk.tell((0, None));
        }
        let mut going = Finalists { crew: Crew::start(1, &Arc::new(()), work), judged: Vec::new(), over: false, stop: Arc::default() };
        let far = Instant::now() + Duration::from_secs(60);
        for at in 0..3 {
            assert_eq!((going.wait(far), going.judged[0].at), (Some(true), at));
        }
        assert_eq!((going.wait(far), going.wait(far)), (None, None));
        assert_eq!(going.judged()[0].at, 2);
    }

    /// The turn ends at its deadline, whatever the threads are at, and the
    /// threads end with it.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_turn_leaves_on_time_with_what_it_knows() {
        let (kwg, klv) = data();
        kwg.word_map();
        let gate = std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1");
        let slack = Duration::from_millis(if gate { 10 } else { 1_000 });
        let mut rng = Rng::new(5);
        for (view, seed) in roots("high").into_iter().step_by(5).chain(roots("mid").into_iter().step_by(5)) {
            let (field, all, standing) = handed(&kwg, &klv, &view, 4);
            let until = Instant::now() + Duration::from_millis(100 + rng.below(400) as u64);
            let mut candidates = all.clone();
            finish(&kwg, &klv, &view, &field, &mut candidates, &standing, None, seed, 4, until, None);
            let late = Instant::now().saturating_duration_since(until);
            assert!(late < slack, "{late:?} late");
            assert_eq!(candidates.len(), all.len());
            // A turn with no time at all keeps the race's order.
            let mut candidates = all.clone();
            assert!(finish(&kwg, &klv, &view, &field, &mut candidates, &standing, None, seed, 4, Instant::now(), None).is_empty());
            assert!(candidates.iter().zip(&all).all(|(a, b)| a.action == b.action));
        }
    }
}
