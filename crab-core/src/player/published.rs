//! The leader a running search publishes as it goes, for a caller that must
//! answer by a deadline whether or not the search has returned, and the word
//! back that it has answered.
//!
//! A caller installs a [`Board`] for one root position on the thread that
//! runs the search ([`with`]), and freezes it at the deadline
//! ([`Board::freeze`]). Searches post their current best move for that root:
//! - the native cutoff race, after each wave, its pipelined forms (the
//!   hybrid's bags 8 to 14 among them) after each stage or packet;
//! - the hybrid's reply halving, after each wave;
//! - the pre-endgame solver (bags 1 to 4), as its priced racks come in;
//! - PEG refinement, after each batch of deals and each deepening pass;
//! - the bag-one search, after its ranking, each solve batch and a
//!   certificate;
//! - the empty-bag solver, after each completed iteration and each proof.
//!
//! A post for any other position (a reply searched inside the turn, a pass
//! reply on the same board) is ignored: the root is the whole position. A
//! proven move is not replaced by a heuristic one, nor a searched one by one
//! that nothing has looked at, and a frozen board takes nothing. Where the
//! search gives way to a lesser one, its leader stays until that one has
//! looked long enough ([`hold`]). Posting reads the search's state and never changes it: the same
//! worlds, the same order and the same result, with or without a board. With
//! none installed it costs one thread-local read per post site.
//!
//! Once the board is frozen the caller has answered, on a stop or at its
//! deadline, and nothing more the search finds is read. A search that asks
//! [`answered`] between waves ends there instead of running to its deadline
//! with the player, which the next turn needs.
use super::View;
use crate::movegen::Action;
use std::cell::RefCell;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::time::{Duration, Instant};

/// A search's best move for the root so far: the move, its score, which
/// search posted it, how far it had got (`rounds`: worlds valued, or the
/// solver's completed depth), the move's own samples and value, and whether
/// the result is proven (a certificate or an exact solve).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leader {
    pub action: Action,
    pub score: i32,
    pub source: &'static str,
    pub rounds: u64,
    pub samples: u64,
    pub mean: f64,
    pub proven: bool,
}

impl Leader {
    /// Not just the first move of a search that has yet to begin.
    pub fn searched(&self) -> bool {
        self.proven || self.rounds > 0 || self.samples > 0
    }
}

/// One move in a running search's table: its value as the search itself
/// counts it, and whether it is still in the race.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row {
    pub action: Action,
    pub score: i32,
    pub win: f64,
    pub samples: u64,
    pub racing: bool,
}

/// What a watched search ([`Board::watched`]) shows while it runs.
#[derive(Clone, Debug, Default)]
pub struct Live {
    /// The search the table is from, and how far it was.
    pub source: &'static str,
    pub rounds: u64,
    pub rows: Vec<Row>,
    /// The samples of every table so far. A search that starts to count anew
    /// adds to those before it.
    pub nodes: u64,
    /// What the opponent may have kept, by the worlds weighed so far: the
    /// likeliest first, as shares of one, and how many leaves were weighed.
    pub leaves: Vec<(crate::Rack, f64)>,
    pub weighed: usize,
    /// The searches that led so far, and when each first did.
    pub stages: Vec<(&'static str, Instant)>,
    /// What all this took of the search's own thread.
    pub cost: Duration,
}

#[derive(Debug)]
struct Watch {
    every: Duration,
    live: Live,
    /// Of `live.nodes`, those of the tables before this one.
    before: u64,
    table_at: Option<Instant>,
    leaves_at: Option<Instant>,
}

/// A position as a search sees it: who holds what, the scores and the
/// scoreless count. A pass reply on the same board is another key.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Key {
    board: [u8; 225],
    rack: crate::Rack,
    unseen: crate::Rack,
    scores: [i32; 2],
    scoreless: u8,
    opponent_rack_size: usize,
}

impl Key {
    fn of(v: &View) -> Self {
        Self { board: v.board, rack: v.rack, unseen: v.unseen, scores: v.scores, scoreless: v.scoreless, opponent_rack_size: v.opponent_rack_size }
    }
}


/// Where searches post their leader for one root; read from any thread.
#[derive(Debug)]
pub struct Board {
    root: Key,
    latest: Mutex<Option<Leader>>,
    /// The samples it takes to replace `latest` ([`hold`]), or 0. Read and
    /// set under its lock.
    bar: AtomicU64,
    /// Set under the lock of `latest`, so no post lands after it.
    frozen: Arc<AtomicBool>,
    /// At its latest wave boundary, a search of this root found that no rack
    /// its belief drew could have played the last move
    /// (`belief::snis::IMPOSSIBLE_LAST_MOVE`).
    impossible: AtomicBool,
    /// For a caller that wants to see more than the leader. The search fills
    /// it at most once in `every`, and without it does nothing for it.
    watch: Option<Mutex<Watch>>,
}

impl Board {
    /// `for_root`, also taking the search's table and its read of the
    /// opponent's leave, for a caller that looks once in `every`: eight
    /// times as often, so that what it finds is fresh.
    pub fn watched(root: &View, every: Duration) -> Self {
        Self { watch: Some(Mutex::new(Watch { every: every / 8, live: Live::default(), before: 0, table_at: None, leaves_at: None })), ..Self::for_root(root) }
    }

    /// What a watched search has shown so far.
    pub fn live(&self) -> Option<Live> {
        self.watch.as_ref().map(|w| w.lock().unwrap_or_else(|p| p.into_inner()).live.clone())
    }

    /// A board for the moves of `root`'s player in `root`'s position.
    pub fn for_root(root: &View) -> Self {
        Self { root: Key::of(root), latest: Mutex::default(), bar: AtomicU64::new(0), frozen: Arc::default(), impossible: Default::default(), watch: None }
    }

    /// Whether a search of this root found its last move impossible, so an
    /// answer from this board says so too.
    pub fn impossible(&self) -> bool {
        self.impossible.load(Ordering::Acquire)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<Leader>> {
        self.latest.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The leader last posted, if any.
    pub fn latest(&self) -> Option<Leader> {
        *self.lock()
    }

    /// Take no more posts, and return the leader as it stands: what a
    /// deadline or a stop answers with. Posts that come later are dropped,
    /// and the search learns that it was [`answered`].
    pub fn freeze(&self) -> Option<Leader> {
        let latest = self.lock();
        self.frozen.store(true, Ordering::Release);
        *latest
    }

    fn take(&self, leader: Leader) {
        let mut latest = self.lock();
        let early = leader.samples < self.bar.load(Ordering::Relaxed);
        let worse = |l: Leader| !leader.proven && (l.proven || early || l.searched() && !leader.searched());
        if !self.frozen.load(Ordering::Acquire) && !latest.is_some_and(worse) {
            *latest = Some(leader);
            self.bar.store(0, Ordering::Relaxed);
            // Nobody who needs the leader waits for a reader of the rest.
            drop(latest);
            if let Some(w) = &self.watch {
                let stages = &mut w.lock().unwrap_or_else(|p| p.into_inner()).live.stages;
                if stages.last().is_none_or(|s| s.0 != leader.source) {
                    stages.push((leader.source, Instant::now()));
                }
            }
        }
    }
}

thread_local! {
    static CURRENT: RefCell<Option<Arc<Board>>> = const { RefCell::new(None) };
    /// The positions of the searches running on this thread, innermost last,
    /// while a board is installed: for posts from code that has no view.
    static ROOTS: RefCell<Vec<Key>> = const { RefCell::new(Vec::new()) };
    /// The root of a search that enters none, for [`leaves_here`] alone.
    static READS: RefCell<Option<Key>> = const { RefCell::new(None) };
}

/// Run `f` with `board` receiving the leaders of the searches it runs on this
/// thread. The board in place before is restored after, even on a panic.
pub fn with<R>(board: &Arc<Board>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Arc<Board>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let before = self.0.take();
            CURRENT.with(|c| *c.borrow_mut() = before);
        }
    }
    let _restore = Restore(CURRENT.with(|c| c.borrow_mut().replace(board.clone())));
    f()
}

/// Whether a board is installed on this thread, so a search should post.
pub fn wanted() -> bool {
    CURRENT.with(|c| c.borrow().is_some())
}

/// Whether somebody waits for the move of a search of `view` on this thread:
/// not of a reply searched inside it.
pub fn awaited(view: &View) -> bool {
    CURRENT.with(|c| c.borrow().as_ref().is_some_and(|b| b.root == Key::of(view)))
}

/// Whether the caller has answered without the search on this thread, which
/// may then end: nothing it finds is read. Never true with no board.
pub fn answered() -> bool {
    CURRENT.with(|c| c.borrow().as_ref().is_some_and(|b| b.frozen.load(Ordering::Acquire)))
}

/// The flag behind [`answered`], for a search to give the threads it starts.
pub fn answered_flag() -> Option<Arc<AtomicBool>> {
    CURRENT.with(|c| c.borrow().as_ref().map(|b| b.frozen.clone()))
}

/// The search on this thread has failed and a lesser one goes on: the leader
/// it posted, if any, stays until the other's has `enough(leader)` samples.
pub fn hold(enough: impl Fn(&Leader) -> u64) {
    CURRENT.with(|c| {
        if let Some(board) = &*c.borrow() {
            let latest = board.lock();
            if let Some(l) = latest.filter(Leader::searched) {
                board.bar.store(enough(&l), Ordering::Relaxed);
            }
        }
    });
}

/// The leader that still stands since [`hold`].
pub fn held() -> Option<Leader> {
    CURRENT.with(|c| c.borrow().as_ref().and_then(|board| {
        let latest = board.lock();
        latest.filter(|_| board.bar.load(Ordering::Relaxed) > 0)
    }))
}

/// Posts the `leader` of a search that has settled its question, however few
/// samples that took: nothing is held against it ([`hold`]).
pub(crate) fn settle(view: &View, leader: Leader) {
    CURRENT.with(|c| {
        if let Some(board) = &*c.borrow()
            && board.root == Key::of(view)
        {
            // Under its lock, as `hold` sets it.
            let latest = board.lock();
            board.bar.store(0, Ordering::Relaxed);
            drop(latest);
            board.take(leader);
        }
    });
}

fn post_key(key: Key, leader: Leader) {
    CURRENT.with(|c| {
        if let Some(board) = &*c.borrow()
            && board.root == key
        {
            board.take(leader);
        }
    });
}

/// Post `leader`, a move for `view`'s player, to this thread's board, if one
/// is installed and `view` is its root.
pub fn post(view: &View, leader: Leader) {
    if wanted() {
        post_key(Key::of(view), leader);
    }
}

fn watch_key(key: Key, f: impl FnOnce(&mut Watch)) {
    CURRENT.with(|c| {
        if let Some(board) = &*c.borrow()
            && let Some(w) = &board.watch
            && board.root == key
            && !board.frozen.load(Ordering::Acquire)
        {
            let start = Instant::now();
            let mut w = w.lock().unwrap_or_else(|p| p.into_inner());
            f(&mut w);
            w.live.cost += start.elapsed();
        }
    });
}

/// Whether this thread's board wants more than the leader.
pub fn watching() -> bool {
    CURRENT.with(|c| c.borrow().as_ref().is_some_and(|b| b.watch.is_some()))
}

fn table_key(key: Key, source: &'static str, rounds: u64, rows: impl FnOnce() -> Vec<Row>) {
    watch_key(key, |w| {
        if w.live.source == source && w.table_at.is_some_and(|t| t.elapsed() < w.every) {
            return;
        }
        let rows: Vec<Row> = rows().into_iter().filter(|r| r.samples > 0).collect();
        if !rows.is_empty() {
            let sum = |rows: &[Row]| rows.iter().map(|r| r.samples).sum::<u64>();
            let (old, new) = (sum(&w.live.rows), sum(&rows));
            if new < old {
                w.before += old;
            }
            w.live.nodes = w.before + new;
            (w.live.source, w.live.rounds, w.live.rows) = (source, rounds, rows);
            w.table_at = Some(Instant::now());
        }
    });
}

/// Show the moves of a search of `view`, if its board is watched and a new
/// table is due. `rows` is not called otherwise.
pub fn table(view: &View, source: &'static str, rounds: u64, rows: impl FnOnce() -> Vec<Row>) {
    if watching() {
        table_key(Key::of(view), source, rounds, rows);
    }
}

/// `table` of `field` for the innermost entered root ([`Rooted`]).
pub(crate) fn table_here(source: &'static str, rounds: u64, field: &[super::Candidate], arms: &[usize]) {
    if watching() && let Some(key) = ROOTS.with(|r| r.borrow().last().copied()) {
        table_key(key, source, rounds, || rows_of(field, arms));
    }
}

fn rows_of(field: &[super::Candidate], arms: &[usize]) -> Vec<Row> {
    field.iter().enumerate()
        .map(|(i, c)| Row { action: c.action, score: c.score, win: c.mean, samples: c.samples, racing: arms.contains(&i) })
        .collect()
}

/// While this lives, [`leaves_here`] on this thread shows the read of a search
/// of `view` that does not enter its root. Nothing without a watched board.
pub(crate) struct Reading(Option<Key>);

impl Reading {
    pub(crate) fn of(view: &View) -> Self {
        Self(READS.with(|r| if watching() { r.borrow_mut().replace(Key::of(view)) } else { *r.borrow() }))
    }
}

impl Drop for Reading {
    fn drop(&mut self) {
        READS.with(|r| *r.borrow_mut() = self.0);
    }
}

/// Show the read of the opponent's leave, for the innermost entered root:
/// when it is due, or `now`. `read` gives the leaves with their weights, in
/// any order and repeated, and how many were weighed.
pub(crate) fn leaves_here(now: bool, read: impl FnOnce() -> (Vec<(crate::Rack, f64)>, usize)) {
    /// The leaves kept for the caller.
    const SHOWN: usize = 15;
    if watching() && let Some(key) = ROOTS.with(|r| r.borrow().last().copied()).or_else(|| READS.with(|r| *r.borrow())) {
        watch_key(key, |w| {
            if !now && w.leaves_at.is_some_and(|t| t.elapsed() < w.every) {
                return;
            }
            let (worlds, weighed) = read();
            let mut by_leave: std::collections::HashMap<crate::Rack, f64> = Default::default();
            for (leave, weight) in worlds {
                *by_leave.entry(leave).or_default() += weight;
            }
            let all: f64 = by_leave.values().sum();
            if all > 0. {
                let mut leaves: Vec<_> = by_leave.into_iter().map(|(l, x)| (l, x / all)).collect();
                leaves.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                leaves.truncate(SHOWN);
                (w.live.leaves, w.live.weighed, w.leaves_at) = (leaves, weighed, Some(Instant::now()));
            }
        });
    }
}

/// While this lives, [`post_best_here`] on this thread posts for `view`: a
/// search enters its root so its inner loops can post. Nothing when no
/// board is installed.
pub(crate) struct Rooted(bool);

impl Rooted {
    pub(crate) fn enter(view: &View) -> Self {
        let on = wanted();
        if on {
            ROOTS.with(|r| r.borrow_mut().push(Key::of(view)));
        }
        Self(on)
    }
}

impl Drop for Rooted {
    fn drop(&mut self) {
        if self.0 {
            ROOTS.with(|r| r.borrow_mut().pop());
        }
    }
}

/// The best of `arms` (indices into `field`, those with samples) by mean.
fn best_of(source: &'static str, rounds: u64, field: &[super::Candidate], arms: impl IntoIterator<Item = usize>) -> Option<Leader> {
    let i = arms.into_iter().filter(|&i| field[i].samples > 0).max_by(|&i, &j| field[i].mean.total_cmp(&field[j].mean))?;
    let c = &field[i];
    Some(Leader { action: c.action, score: c.score, source, rounds, samples: c.samples, mean: c.mean, proven: false })
}

/// Post the best of `arms` for `view`.
pub(crate) fn post_best(view: &View, source: &'static str, rounds: u64, field: &[super::Candidate], arms: impl IntoIterator<Item = usize>) {
    if wanted() {
        let arms: Vec<usize> = arms.into_iter().collect();
        if let Some(l) = best_of(source, rounds, field, arms.iter().copied()) {
            post_key(Key::of(view), l);
        }
        table(view, source, rounds, || rows_of(field, &arms));
    }
}

/// Mark this thread's board, if its root is the innermost entered one
/// ([`Rooted`]): whether the search, at its latest wave boundary, finds its
/// last move impossible.
pub(crate) fn note_impossible_here(impossible: bool) {
    if wanted() && let Some(key) = ROOTS.with(|r| r.borrow().last().copied()) {
        note_key(key, impossible);
    }
}

/// The same for a search of `view` that says so in its reports: call it
/// before the leader of that report is posted.
pub fn note_impossible(view: &View, impossible: bool) {
    if wanted() {
        note_key(Key::of(view), impossible);
    }
}

fn note_key(key: Key, impossible: bool) {
    CURRENT.with(|c| {
        if let Some(board) = &*c.borrow()
            && board.root == key
        {
            board.impossible.store(impossible, Ordering::Release);
        }
    });
}

/// Post `c` for the innermost entered root ([`Rooted`]).
pub(crate) fn post_here(source: &'static str, rounds: u64, c: &super::Candidate) {
    if let Some(key) = ROOTS.with(|r| r.borrow().last().copied()) {
        post_key(key, Leader { action: c.action, score: c.score, source, rounds, samples: c.samples, mean: c.mean, proven: false });
    }
}

/// Post the best of `arms` for the innermost entered root ([`Rooted`]).
pub(crate) fn post_best_here(source: &'static str, rounds: u64, field: &[super::Candidate], arms: impl IntoIterator<Item = usize>) {
    if !wanted() {
        return;
    }
    if let Some(key) = ROOTS.with(|r| r.borrow().last().copied())
        && let Some(l) = best_of(source, rounds, field, arms)
    {
        post_key(key, l);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(first: u8) -> View {
        let mut board = [0u8; 225];
        board[112] = first;
        View { board, rack: [0; 27], unseen: [0; 27], opponent_rack_size: 7, scores: [0; 2], scoreless: 0, last: None }
    }

    #[test]
    fn a_board_takes_posts_for_its_root_inside_with_only() {
        let (root, reply) = (view(1), view(2));
        // A pass reply: the same board and racks, one more scoreless turn.
        let pass = View { scoreless: 1, ..view(1) };
        let leader = Leader { action: Action::Pass, score: 0, source: "test", rounds: 3, samples: 3, mean: 0.5, proven: false };
        post(&root, leader);
        assert!(!wanted());
        let board = Arc::new(Board::for_root(&root));
        with(&board, || {
            assert!(wanted());
            post(&reply, Leader { rounds: 9, ..leader });
            post(&pass, Leader { rounds: 9, ..leader });
            assert_eq!(board.latest(), None, "another position's post is not the root's");
            post(&root, leader);
            {
                let _inner = Rooted::enter(&reply);
                post_best_here("here", 1, &[crate::player::Candidate { action: Action::Pass, score: 0, prior: 0., samples: 1, mean: 0.9 }], [0]);
            }
            assert_eq!(board.latest(), Some(leader), "an inner search's root is its own");
        });
        assert_eq!(board.latest(), Some(leader));
        assert!(!wanted());
        let r = std::panic::catch_unwind(|| with(&board, || panic!("search failed")));
        assert!(r.is_err() && !wanted(), "restored after a panic");
    }

    #[test]
    fn a_proven_move_stands_and_a_frozen_board_takes_nothing() {
        let root = view(1);
        let heuristic = Leader { action: Action::Pass, score: 0, source: "test", rounds: 1, samples: 1, mean: 0.1, proven: false };
        let proven = Leader { rounds: 2, proven: true, ..heuristic };
        let board = Arc::new(Board::for_root(&root));
        with(&board, || {
            post(&root, heuristic);
            post(&root, proven);
            post(&root, Leader { rounds: 3, ..heuristic });
            assert_eq!(board.latest(), Some(proven), "a heuristic move does not replace a proven one");
            post(&root, Leader { rounds: 4, ..proven });
            let flag = answered_flag().unwrap();
            assert!(!answered() && !flag.load(Ordering::Relaxed));
            assert_eq!(board.freeze().map(|l| l.rounds), Some(4));
            assert!(answered() && flag.load(Ordering::Relaxed), "the search is told");
            post(&root, Leader { rounds: 5, ..proven });
            assert_eq!(board.latest().map(|l| l.rounds), Some(4), "nothing after the freeze");
        });
        let board = Arc::new(Board::for_root(&root));
        with(&board, || {
            let first = Leader { rounds: 0, samples: 0, ..heuristic };
            post(&root, first);
            assert_eq!(board.latest(), Some(first));
            post(&root, heuristic);
            post(&root, first);
            assert_eq!(board.latest(), Some(heuristic), "a search that begins does not replace what another has found");
            hold(|l| l.samples + 9);
            post(&root, Leader { samples: 9, ..heuristic });
            assert_eq!(held(), Some(heuristic), "nor one that has looked at too little");
            post(&root, Leader { samples: 10, ..heuristic });
            assert_eq!((held(), board.latest().map(|l| l.samples)), (None, Some(10)));
        });
        assert!(!answered() && answered_flag().is_none(), "only inside `with`");
    }

    #[test]
    fn a_watched_board_counts_across_the_searches_of_a_turn() {
        let root = view(1);
        let row = |samples| Row { action: Action::Pass, score: 0, win: 0.5, samples, racing: true };
        let board = Arc::new(Board::watched(&root, Duration::ZERO));
        with(&board, || {
            let mut nodes = Vec::new();
            // The race goes on from the screen's samples; the finalists' are new.
            for (source, n) in [("screen", 10), ("race", 30), ("race", 50), ("finalists", 4), ("finalists", 9)] {
                table(&root, source, 1, || vec![row(n), row(n)]);
                nodes.push(board.live().unwrap().nodes);
            }
            assert_eq!(nodes, [20, 60, 100, 108, 118]);
        });
    }

    /// NWL23 from CRAB_KWG and CRAB_KLV, its word map built.
    #[cfg(feature = "joint-leaf")]
    fn nwl23() -> (crate::movegen::Kwg, crate::klv::Klv) {
        let read = |key| std::fs::read(std::env::var(key).expect(key)).unwrap();
        let lex = crate::movegen::Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        lex.word_map();
        (lex, crate::klv::Klv::from_bytes(&read("CRAB_KLV")).unwrap())
    }

    /// The first root of a static-play game from `seed` whose bag is in `bags`.
    #[cfg(feature = "joint-leaf")]
    fn root_at(lex: &crate::movegen::Kwg, klv: &crate::klv::Klv, seed: u64, bags: std::ops::RangeInclusive<usize>) -> Option<View> {
        use crate::{Seat, referee::Referee};
        let mut game = Referee::new(seed);
        for _ in 0..100 {
            let obs = game.observation(Seat::First);
            let seat = if obs.public.turn == 0 { Seat::First } else { Seat::Second };
            let view = View::of(&game.observation(seat));
            if bags.contains(&(crate::player::count(&view.unseen) - view.opponent_rack_size)) {
                return Some(view);
            }
            let best = crate::player::static_choice(lex, klv, &view).action;
            game.play(best.try_into().ok()?, |w| lex.contains_word(w)).ok()?;
        }
        None
    }

    #[cfg(feature = "joint-leaf")]
    fn legal(lex: &crate::movegen::Kwg, view: &View, action: Action) -> bool {
        let bag = crate::player::count(&view.unseen) - view.opponent_rack_size;
        crate::movegen::generate(lex, &view.board, &[view.rack], bag).iter().any(|m| m.action == action)
    }

    /// Each engine posts a legal leader for the root, and plays the same with
    /// or without a board: the native race (midgame, fixed worlds), PEG
    /// refinement (bags 2 to 7, fixed batches), the bag-one search and the
    /// empty-bag solver (fixed nodes). The hybrid's halving and pipeline are
    /// tested beside the simulated device (cutoff::greedy).
    #[test]
    #[cfg(feature = "joint-leaf")]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn every_native_engine_posts_its_leader_and_plays_the_same() {
        use crate::player::{cutoff, depletion, endgame::v2};
        use std::time::{Duration, Instant};
        let (lex, klv) = nwl23();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let far = || Instant::now() + Duration::from_secs(600);
        let watched = |view: &View, run: &dyn Fn() -> String| {
            let board = Arc::new(Board::for_root(view));
            let posted = with(&board, || run());
            (posted, board.latest())
        };
        let mut seen = [0; 4];
        let mut unlined_proofs = 0;
        for seed in 0..6u64 {
            let mid = root_at(&lex, &klv, 7100 + seed, 30..=80).expect("a midgame root");
            let race = || {
                let (c, _) = cutoff::search_deep_traced_with_deals(&lex, &klv, &mid, seed, far(), 48, &workers, None, None);
                format!("{:?}", c.candidates.iter().map(|c| (c.action, c.samples, c.mean.to_bits())).collect::<Vec<_>>())
            };
            let (posted, leader) = watched(&mid, &race);
            assert_eq!(posted, race(), "the race with a board is the race without one");
            let l = leader.expect("the race posts");
            assert!(l.source == "race" && l.rounds > 0 && legal(&lex, &mid, l.action), "{l:?}");
            seen[0] += 1;
            if let Some(late) = root_at(&lex, &klv, 7200 + seed, 2..=7) {
                let peg = || {
                    let (base, _) = cutoff::search_deep_traced_with_deals(&lex, &klv, &late, seed, far(), 32, &workers, None, None);
                    let d = depletion::refine_fixed(&lex, &klv, &late, base, seed, far(), 2, std::num::NonZeroUsize::new(4).unwrap());
                    format!("{:?} {} {} {} {:?}", d.action, d.selected_rank, d.total_pairs, d.worlds, d.bounds)
                };
                let (posted, leader) = watched(&late, &peg);
                assert_eq!(posted, peg(), "PEG with a board is PEG without one");
                let l = leader.expect("PEG posts");
                assert!(matches!(l.source, "peg" | "race") && legal(&lex, &late, l.action), "{l:?}");
                seen[1] += usize::from(l.source == "peg");
            }
            if let Some(one) = root_at(&lex, &klv, 7400 + seed, 1..=1) {
                let search = || {
                    let d = crate::player::one_tile::search(&lex, &klv, &one, far(), Some(20_000));
                    format!("{:?} {:?} {:?} {}", d.action, d.match_points, d.expected_spread, d.searched_leaves)
                };
                let (posted, leader) = watched(&one, &search);
                assert_eq!(posted, search(), "the bag-one search with a board is the search without one");
                let l = leader.expect("the bag-one search posts");
                assert!(l.source == "one-tile" && l.action != Action::Pass && legal(&lex, &one, l.action), "{l:?}");
                seen[3] += 1;
            }
            if let Some(end) = root_at(&lex, &klv, 7300 + seed, 0..=0) {
                let solve = || {
                    let s = v2::solve_wdl(&lex, &end, far(), 200_000);
                    format!("{:?} {:?} {} {}", s.best, s.wdl, s.depth, s.nodes)
                };
                let (posted, leader) = watched(&end, &solve);
                assert_eq!(posted, solve(), "the solver with a board is the solver without one");
                let l = leader.expect("the solver posts");
                assert!(l.source == "endgame" && legal(&lex, &end, l.action), "{l:?}");
                seen[2] += 1;
                // A certified spread whose line is not extracted leaves an
                // older best move: the post is the probe's move, not proven.
                let unlined = || v2::spread_without_line(&lex, &end, far(), 200_000);
                let board = Arc::new(Board::for_root(&end));
                let s = with(&board, unlined);
                let l = board.latest().expect("the spread solver posts");
                assert!(legal(&lex, &end, l.action), "{l:?}");
                if s.spread.is_some() && !s.pv_complete {
                    assert!(!l.proven, "an unextracted certificate posts nothing proven: {l:?}");
                    unlined_proofs += 1;
                }
            }
        }
        eprintln!("posted: race {} peg {} endgame {} one-tile {}; unextracted proofs {unlined_proofs}", seen[0], seen[1], seen[2], seen[3]);
        assert!(unlined_proofs > 0, "no spread certificate went unextracted");
        assert!(seen.iter().all(|&n| n > 0), "every engine was exercised: {seen:?}");
    }
}
