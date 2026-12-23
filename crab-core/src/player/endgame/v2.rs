//! Empty-bag solver, version 2. It has its own entry points and no caller
//! uses it yet. A certified value is the exact minimax value. A result whose
//! budget ran out says so, and its best action is always legal.
//!
//! Differences from version 1, each measured separately:
//! - WDL-first: the terminal-depth (-1, 1) proof receives most of the budget.
//!   Spread iterations run only for ordering and the fallback move.
//! - One node per searched position, and one per move that a look at the lanes
//!   it changes answers. Horizon and settlement evaluations are counted as
//!   leaves, not nodes.
//! - The clock is read once per 64 units of work.
//! - No Pass default: the fallback is the best static placement.
//! - Board identity is a 128-bit incremental Zobrist pair, independent of
//!   search history. The table is a fixed two-way bucket array keyed by the
//!   full 128-bit position key. Terminal entries are reused at any depth,
//!   horizon entries at any shallower depth, and cutoffs apply on every
//!   window. Certified spreads rebuild their line from exact re-searches.
use crate::movegen::{Action, Kwg, Prepared};
use crate::player::{View, count};
use std::{
    cmp::Ordering,
    sync::{Arc, OnceLock, atomic::{AtomicBool, Ordering as AtomicOrdering}},
    time::Instant,
};

mod board;
#[cfg(test)]
mod cost;
mod last;
mod leaves;
mod lists;
mod look;
mod replies;
mod rows;
mod shelf;
mod spell;
mod strips;
mod table;
mod tiles;
mod wait;
mod walk;
pub(in crate::player) use board::{Mark, Plate};
use board::{Witness, position_key};
use last::{Answer, Last};
pub(in crate::player) use leaves::{Leaves, cool};
use lists::{Generated, Lists};
use look::Look;
use replies::Replies;
use table::{Hit, SharedTable};
pub use table::Table;
pub(in crate::player) use {lists::fast, rows::Rows, spell::Speller, tiles::{BLANKS, Play, Pool, Position}, walk::beside};
use tiles::{Move, Row, actions};
use wait::Wait;

#[derive(Debug, Clone)]
pub struct Solution {
    /// Always a legal action for the side to move.
    pub best: (Action, i32),
    /// Certified match result from the mover's perspective.
    pub wdl: Option<Ordering>,
    /// Certified exact final spread from the mover's perspective.
    pub spread: Option<i32>,
    /// Exact principal variation when `spread` is certified, otherwise the
    /// line from the deepest completed iteration.
    pub pv: Vec<(Action, i32)>,
    /// Value of the deepest completed iteration (heuristic unless certified).
    pub estimate: i32,
    pub depth: usize,
    pub root_candidates: usize,
    pub nodes: u64,
    pub leaves: u64,
    /// The budget ran out before the requested certificate was found.
    pub exhausted: bool,
    /// `pv` replays a certified spread to settlement.
    pub pv_complete: bool,
    /// Work counters: generations cut short, whole generations, their rows,
    /// lane walks, lanes from the shelf, lanes from the mover's last
    /// position, table probes, table hits that returned a value.
    pub stats: [u64; 8],
    /// Microseconds (threaded WDL only), all of the caller's own searcher: its
    /// return past `deadline`, what it took to release it, the end of the call
    /// past `deadline`, when it noticed the deadline past it, and how long it
    /// took from there to returning.
    pub lag_us: [u64; 5],
}

/// How far above beta the mover must be before placing more tiles comes first.
const FAST_OUT_MARGIN: i32 = 1;
/// In a proof also a move that puts the mover this far above beta: its
/// refutation is smaller than the best-scoring move's.
const FAST_OUT_LEAD: i32 = 8;

/// Moves a position must still have for a look at what follows a reply.
const WORTH: usize = 3;
/// Replies looked at for one position.
const LOOKS: usize = 2;

/// Whether every move answered by a look is searched as well. That changes
/// what the table holds and how many nodes are counted.
#[cfg(test)]
static CHECKS: AtomicBool = AtomicBool::new(false);

/// What a glance at the next moves found.
enum Glance {
    Try(Move),
    Done,
    Stop,
}

/// Give a capped proof up when it looks this many times larger than what is
/// left for it.
const TOO_LARGE: f64 = 3.;

/// Releases a busy claim when its node returns, including on abort.
struct Claim<'a>(Option<&'a std::sync::atomic::AtomicU64>);
impl Drop for Claim<'_> {
    fn drop(&mut self) {
        if let Some(slot) = self.0 {
            slot.store(0, AtomicOrdering::Relaxed);
        }
    }
}

/// When the search must end. Sticky once it has.
struct Clock<'k> {
    deadline: Instant,
    /// Flags that end the search as the deadline does.
    stops: [Option<&'k AtomicBool>; 3],
    ticks: u32,
    out_of_time: bool,
    /// When the clock or a stop flag ended the search.
    noticed: Option<Instant>,
    /// The question a spread search is at: is the value more than this? It
    /// ends when another thread has the answer.
    asked: Option<(&'k Bounds, i32)>,
    answered: bool,
}

/// What is proven of a root's spread, for all its searchers. No lock: whoever
/// held one might not get a processor.
struct Bounds {
    low: std::sync::atomic::AtomicI32,
    high: std::sync::atomic::AtomicI32,
    /// The values behind `low` and their moves, each there before `low` is.
    found: Box<[OnceLock<(i32, Row)>]>,
    next: std::sync::atomic::AtomicUsize,
}

impl Bounds {
    /// Far more than there are questions in a search.
    const ROOM: usize = 1024;

    fn new() -> Self {
        Self { low: (-i32::MAX).into(), high: i32::MAX.into(), found: (0..Self::ROOM).map(|_| OnceLock::new()).collect(), next: 0.into() }
    }
    fn get(&self) -> (i32, i32) {
        (self.low.load(AtomicOrdering::Acquire), self.high.load(AtomicOrdering::Relaxed))
    }
    fn raise(&self, value: i32, row: Row) {
        if value > self.low.load(AtomicOrdering::Relaxed)
            && let Some(slot) = self.found.get(self.next.fetch_add(1, AtomicOrdering::Relaxed))
        {
            _ = slot.set((value, row));
            self.low.fetch_max(value, AtomicOrdering::Release);
        }
    }
    /// The move that is worth `low` or more.
    fn best(&self) -> Option<Row> {
        self.found.iter().filter_map(OnceLock::get).max_by_key(|f| f.0).map(|f| f.1)
    }
    fn answers(&self, alpha: i32) -> bool {
        let (low, high) = self.get();
        low > alpha || high <= alpha
    }
}

/// One position for several searchers, who own together what they work on. The
/// caller is one of them and waits for none: on a full machine a helper may
/// not run for seconds. It sees `stop` at its next look and ends.
struct Race {
    kwg: Kwg,
    pool: Pool,
    table: Arc<SharedTable>,
    /// Positions being expanded, by key.
    busy: Box<[std::sync::atomic::AtomicU64]>,
    view: View,
    deadline: Instant,
    node_cap: u64,
    stop: AtomicBool,
    bounds: Bounds,
    /// A helper's proof of who wins.
    won: OnceLock<Solution>,
    /// Nodes and leaves of the helpers that have ended.
    work: [std::sync::atomic::AtomicU64; 2],
}

impl Race {
    fn start(table: &Arc<SharedTable>, kwg: &Kwg, view: &View, deadline: Instant, node_cap: u64, helpers: usize, help: fn(&Race) -> Solution) -> Arc<Self> {
        let race = Arc::new(Self {
            kwg: kwg.clone(),
            pool: pool_of(view),
            table: table.clone(),
            busy: (0..1 << 16).map(|_| Default::default()).collect(),
            view: view.clone(),
            deadline,
            node_cap,
            stop: AtomicBool::new(false),
            bounds: Bounds::new(),
            won: OnceLock::new(),
            work: Default::default(),
        });
        for _ in 0..helpers {
            let race = race.clone();
            // Without this one the others do.
            _ = std::thread::Builder::new().spawn(move || {
                #[cfg(test)]
                if ASLEEP.load(AtomicOrdering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_secs(2));
                }
                // It may come when all is over.
                if race.stop.load(AtomicOrdering::Relaxed) || Instant::now() >= race.deadline {
                    return;
                }
                let s = help(&race);
                race.work[0].fetch_add(s.nodes, AtomicOrdering::Relaxed);
                race.work[1].fetch_add(s.leaves, AtomicOrdering::Relaxed);
            });
        }
        race
    }

    /// A searcher, who ends with the race or, as the caller at the spread,
    /// goes on to write its line down.
    fn solver(&self, ends: bool) -> Solver<'_> {
        Solver::new(&self.kwg, &self.pool, self.deadline, &self.table, ends.then_some(&self.stop), Some(&self.busy))
    }

    /// Lets the helpers go and adds the work of those that have ended.
    fn finish(&self, s: &mut Solution) {
        self.stop.store(true, AtomicOrdering::Relaxed);
        s.nodes += self.work[0].load(AtomicOrdering::Relaxed);
        s.leaves += self.work[1].load(AtomicOrdering::Relaxed);
    }
}

/// Helpers get no processor for two seconds.
#[cfg(test)]
static ASLEEP: AtomicBool = AtomicBool::new(false);

impl Clock<'_> {
    /// Sticky once the deadline passes; reads the clock once per 64 calls.
    fn expired(&mut self) -> bool {
        if self.answered {
            return true;
        }
        if !self.out_of_time {
            self.ticks = self.ticks.wrapping_add(1);
            if self.ticks & 63 == 0 {
                if self.asked.is_some_and(|(bounds, alpha)| bounds.answers(alpha)) {
                    self.answered = true;
                    return true;
                }
                // A helper puts its proof there before it stops the others.
                let now = Instant::now();
                if now >= self.deadline || self.stops.iter().flatten().any(|f| f.load(AtomicOrdering::Acquire)) || crate::player::published::answered() {
                    self.out_of_time = true;
                    self.noticed = Some(now);
                }
            }
        }
        self.out_of_time
    }

    /// Reads the clock at the next `expired` rather than up to 64 later.
    fn check_next(&mut self) {
        self.ticks |= 63;
    }
}

/// The pool of an empty-bag root: both racks.
fn pool_of(view: &View) -> Pool {
    Pool::new(&std::array::from_fn(|t| view.rack[t] + view.unseen[t]))
}

/// `solve_wdl` on one thread with a caller-owned table.
pub fn solve_wdl_in(
    table: &Table,
    kwg: &Kwg,
    view: &View,
    deadline: Instant,
    node_cap: u64,
) -> Solution {
    Solver::new(kwg, &pool_of(view), deadline, &table.0, None, None).wdl(view, node_cap)
}

/// `solve_wdl_in` that also ends when `stop` is set, as at `deadline`.
pub fn solve_wdl_stop_in(
    table: &Table,
    kwg: &Kwg,
    view: &View,
    deadline: Instant,
    node_cap: u64,
    stop: &AtomicBool,
) -> Solution {
    Solver::new(kwg, &pool_of(view), deadline, &table.0, Some(stop), None).wdl(view, node_cap)
}

/// Certify win, draw or loss. `node_cap` of `u64::MAX` means clock only.
pub fn solve_wdl(kwg: &Kwg, view: &View, deadline: Instant, node_cap: u64) -> Solution {
    solve_wdl_threads(kwg, view, deadline, node_cap, 1)
}

/// An exact-spread solve whose certificate line cannot be extracted (a
/// zero extraction cap): a certified value with an older best move.
#[cfg(test)]
pub(crate) fn spread_without_line(kwg: &Kwg, view: &View, until: Instant, nodes: u64) -> Solution {
    let table = Table::new(1 << 16);
    let pool = pool_of(view);
    let mut solver = Solver::new(kwg, &pool, until, &table.0, None, None);
    solver.pv_node_limit = Some(0);
    solver.spread(view, nodes)
}

/// Single-worker finite work, including any principal-variation extraction.
pub fn fixed_in(table: &Table, kwg: &Kwg, view: &View, until: Instant, nodes: u64, spread: bool) -> Solution {
    fixed_stop_in(table, kwg, view, until, nodes, spread, None)
}

/// `fixed_in`, which also ends when `stop` is set.
pub fn fixed_stop_in(table: &Table, kwg: &Kwg, view: &View, until: Instant, nodes: u64, spread: bool, stop: Option<&AtomicBool>) -> Solution {
    let pool = pool_of(view);
    let mut solver = Solver::new(kwg, &pool, until, &table.0, stop, None);
    solver.pv_within_deadline = true;
    solver.pv_node_limit = Some(nodes);
    if spread { solver.spread(view,nodes) } else { solver.wdl(view,nodes) }
}

/// The exact spread, or who wins, by `threads` searchers on a caller-owned
/// table. It ends when `stop` is set, as at `deadline`. `node_cap` applies to
/// each thread, the writing of the line included.
#[allow(clippy::too_many_arguments)]
pub fn solve_stop_in(table: &Table, kwg: &Kwg, view: &View, deadline: Instant, node_cap: u64, threads: usize, spread: bool, stop: &AtomicBool) -> Solution {
    match (threads, spread) {
        (0 | 1, _) => fixed_stop_in(table, kwg, view, deadline, node_cap, spread, Some(stop)),
        (_, true) => spread_threads(&table.0, kwg, view, deadline, node_cap, threads, Some(stop)),
        (_, false) => wdl_threads(&table.0, kwg, view, deadline, node_cap, threads, Some(stop)),
    }
}

/// WDL with `threads` searchers sharing one table and the same move order.
/// A searcher postpones a non-first child that another searcher is in
/// (simplified ABDADA), so they split the work at nodes where every move must
/// be searched. The first certificate stops the others. `node_cap` applies
/// to each thread.
pub fn solve_wdl_threads(
    kwg: &Kwg,
    view: &View,
    deadline: Instant,
    node_cap: u64,
    threads: usize,
) -> Solution {
    let table = Arc::new(SharedTable::for_budget(deadline, node_cap, threads));
    wdl_threads(&table, kwg, view, deadline, node_cap, threads, None)
}

/// `solve_wdl_threads` on a caller-owned table, which may outlive the call
/// and serve later roots: a player can keep one for the whole game, so no
/// table is allocated or freed on the turn clock.
pub fn solve_wdl_threads_in(
    table: &Table,
    kwg: &Kwg,
    view: &View,
    deadline: Instant,
    node_cap: u64,
    threads: usize,
) -> Solution {
    wdl_threads(&table.0, kwg, view, deadline, node_cap, threads, None)
}

/// Certified match result, from the mover's side, after `row` at an empty
/// bag (the opponent holds every unseen tile). None when the child's proof
/// does not finish by `deadline`.
pub fn wdl_after(
    table: &Table,
    kwg: &Kwg,
    view: &View,
    row: (Action, i32),
    deadline: Instant,
    threads: usize,
) -> Option<Ordering> {
    use crate::player::{DrawBag, Rng, State};
    debug_assert_eq!(count(&view.unseen), view.opponent_rack_size);
    let mut s = State {
        kwg,
        board: view.board,
        prepared: Prepared::new(kwg, &view.board),
        racks: [view.rack, view.unseen],
        bag: DrawBag::new(&[]),
        scores: view.scores,
        turn: 0,
        scoreless: view.scoreless,
        terminal: false,
    };
    s.play(row.0, row.1, &mut Rng::new(0));
    if s.terminal {
        return Some((s.scores[0] - s.scores[1]).cmp(&0));
    }
    wdl_threads(&table.0, kwg, &s.reply_view(), deadline, u64::MAX, threads, None)
        .wdl
        .map(Ordering::reverse)
}

/// `solve_spread` on a caller-owned table.
pub fn solve_spread_in(
    table: &Table,
    kwg: &Kwg,
    view: &View,
    deadline: Instant,
    node_cap: u64,
) -> Solution {
    Solver::new(kwg, &pool_of(view), deadline, &table.0, None, None).spread(view, node_cap)
}

/// `solve_spread_in` by `threads` searchers. From two on they share the table
/// and what is proven of the spread so far, and ask whether it is more than a
/// number in place of what it is; `node_cap` applies to each. One searcher
/// proves more with an open window.
pub fn solve_spread_threads_in(table: &Table, kwg: &Kwg, view: &View, deadline: Instant, node_cap: u64, threads: usize) -> Solution {
    if threads <= 1 {
        return solve_spread_in(table, kwg, view, deadline, node_cap);
    }
    spread_threads(&table.0, kwg, view, deadline, node_cap, threads, None)
}

fn spread_threads(table: &Arc<SharedTable>, kwg: &Kwg, view: &View, deadline: Instant, node_cap: u64, threads: usize, stop: Option<&AtomicBool>) -> Solution {
    let race = Race::start(table, kwg, view, deadline, node_cap, threads.saturating_sub(1), |race| race.solver(true).narrow(&race.view, race.node_cap, &race.bounds, false));
    let mut lead = race.solver(false);
    lead.clock.stops[1] = stop;
    lead.pv_within_deadline = stop.is_some();
    let mut s = lead.narrow(view, node_cap, &race.bounds, true);
    drop(lead);
    race.finish(&mut s);
    s
}

/// One collection budget including PV extraction. A short WDL probe gives
/// coverage diagnostics even when exact spread cannot finish.
pub fn solve_training_in(table: &Table, kwg: &Kwg, view: &View, deadline: Instant) -> Solution {
    let wdl_until = deadline.min(Instant::now() + std::time::Duration::from_millis(12));
    let pool = pool_of(view);
    let mut probe = Solver::new(kwg, &pool, wdl_until, &table.0, None, None);
    probe.pv_within_deadline = true;
    let wdl = probe.wdl(view, u64::MAX);
    drop(probe);
    if wdl.pv_complete || Instant::now() >= deadline {
        return wdl;
    }
    let mut solver = Solver::new(kwg, &pool, deadline, &table.0, None, None);
    solver.pv_within_deadline = true;
    let mut exact = solver.spread(view, u64::MAX);
    exact.wdl = exact.wdl.or(wdl.wdl);
    exact
}

/// `best`, the solver's root move so far, posted for a caller answering by
/// a deadline (player::published). Read only. `proven` when a certificate
/// stands behind the move itself: see [`proven`].
fn post_iteration(view: &View, s: &Solution, best: (Action, i32), proven: bool) {
    if crate::player::published::wanted() {
        crate::player::published::post(view, crate::player::published::Leader {
            action: best.0, score: best.1, source: "endgame", rounds: s.depth as u64, samples: 0, mean: f64::from(s.estimate), proven,
        });
    }
}

/// Whether `s.best` is proven: an exact spread whose line was extracted
/// (`certify` sets the value first, and a failed extraction leaves an older
/// move), or a proved match result that is not a loss (after a proved loss
/// every move loses, and the spread search still ranks them).
fn proven(s: &Solution) -> bool {
    if s.spread.is_some() { s.pv_complete } else { s.wdl.is_some_and(|o| o != Ordering::Less) }
}

fn wdl_threads(
    table: &Arc<SharedTable>,
    kwg: &Kwg,
    view: &View,
    deadline: Instant,
    node_cap: u64,
    threads: usize,
    stop: Option<&AtomicBool>,
) -> Solution {
    if threads <= 1 {
        return Solver::new(kwg, &pool_of(view), deadline, table, stop, None).wdl(view, node_cap);
    }
    let past = |t: Instant| t.saturating_duration_since(deadline).as_micros() as u64;
    let race = Race::start(table, kwg, view, deadline, node_cap, threads - 1, |race| {
        let r = race.solver(true).wdl(&race.view, race.node_cap);
        if r.wdl.is_some() {
            _ = race.won.set(r.clone());
            race.stop.store(true, AtomicOrdering::Release);
        }
        r
    });
    let mut solver = race.solver(true);
    solver.clock.stops[1] = stop;
    let mut result = solver.wdl(view, node_cap);
    let returned = Instant::now();
    let noticed = solver.clock.noticed;
    drop(solver);
    let free = returned.elapsed();
    if result.wdl.is_none() && let Some(won) = race.won.get() {
        // Its work is among that of the helpers.
        let (nodes, leaves) = (result.nodes, result.leaves);
        result = Solution { nodes, leaves, ..won.clone() };
    }
    race.finish(&mut result);
    result.lag_us = [
        past(returned),
        free.as_micros() as u64,
        past(Instant::now()),
        noticed.map_or(0, past),
        noticed.map_or(0, |n| returned.saturating_duration_since(n).as_micros() as u64),
    ];
    // A helper's proof, posted from this thread (helpers have no board).
    post_iteration(view, &result, result.best, proven(&result));
    result
}

/// Certify the exact final spread (which also certifies WDL).
pub fn solve_spread(kwg: &Kwg, view: &View, deadline: Instant, node_cap: u64) -> Solution {
    let table = SharedTable::for_budget(deadline, node_cap, 1);
    Solver::new(kwg, &pool_of(view), deadline, &table, None, None).spread(view, node_cap)
}

pub(crate) struct Solver<'k> {
    kwg: &'k Kwg,
    pool: &'k Pool,
    table: &'k SharedTable,
    // Positions other searchers are expanding, by key; shared with them.
    busy: Option<&'k [std::sync::atomic::AtomicU64]>,
    /// By ply, moves put off because another searcher is in them.
    order_bufs: Vec<Vec<Move>>,
    /// By ply, what the other side's last tile can do.
    lasts: Vec<Last>,
    /// By ply, what refuted the moves before.
    replies: Vec<Replies>,
    /// By ply, what the mover has after some of those.
    looks: Vec<Vec<Look>>,
    /// By ply, what the mover has while the last tile waits.
    waits: Vec<Wait>,
    /// Looks to use again.
    spare: Vec<Look>,
    /// The proof's line: moves done, moves, nodes when the current one began.
    path: Vec<(u32, u32, u64)>,
    /// Nodes when this proof attempt began and when its size is next guessed.
    began: u64,
    guess_at: u64,
    hopeless: bool,
    /// Whether to give up proofs far too large for their cap.
    guesses: bool,
    lists: Lists,
    clock: Clock<'k>,
    pv_within_deadline: bool,
    pv_node_limit: Option<u64>,
    pv: Vec<Vec<Row>>,
    /// The line of the last whole iteration, tried first by the next search.
    hint: Vec<Row>,
    horizon_visits: u64,
    nodes: u64,
    leaves: u64,
    cap: u64,
    /// Table probes, and hits that returned a value.
    probes: [u64; 2],
}

impl<'k> Solver<'k> {
    fn new(
        kwg: &'k Kwg,
        pool: &'k Pool,
        deadline: Instant,
        table: &'k SharedTable,
        stop: Option<&'k AtomicBool>,
        busy: Option<&'k [std::sync::atomic::AtomicU64]>,
    ) -> Self {
        Self::with(Lists::new(kwg, pool), kwg, pool, deadline, table, [stop, None, None], busy)
    }

    /// `new` with the buffers of an earlier solver of this pool.
    fn with(
        lists: Lists,
        kwg: &'k Kwg,
        pool: &'k Pool,
        deadline: Instant,
        table: &'k SharedTable,
        stops: [Option<&'k AtomicBool>; 3],
        busy: Option<&'k [std::sync::atomic::AtomicU64]>,
    ) -> Self {
        Self {
            kwg,
            pool,
            table,
            busy,
            order_bufs: Vec::new(),
            lasts: Vec::new(),
            replies: Vec::new(),
            looks: Vec::new(),
            waits: Vec::new(),
            spare: Vec::new(),
            path: Vec::new(),
            began: 0,
            guess_at: u64::MAX,
            hopeless: false,
            guesses: false,
            lists,
            clock: Clock { deadline, stops, ticks: 0, out_of_time: false, noticed: None, asked: None, answered: false },
            pv_within_deadline: false,
            pv_node_limit: None,
            pv: Vec::new(),
            hint: Vec::new(),
            horizon_visits: 0,
            nodes: 0,
            leaves: 0,
            cap: u64::MAX,
            probes: [0; 2],
        }
    }

    fn stopped(&mut self) -> bool {
        self.nodes >= self.cap || self.hopeless || self.clock.expired()
    }

    /// Whether the proof on the line looks far larger than what is left for
    /// it. Either the side to move at the root loses, and all moves at every
    /// other ply have to be answered, or it wins with the move being tried.
    fn beyond(&self) -> bool {
        (0..2).all(|class| {
            let from = if class == 0 { self.began } else { self.path[0].2 };
            let (mut share, mut done) = (1f64, 0f64);
            for &(at, of, _) in self.path.iter().skip(class).step_by(2) {
                let of = f64::from(of.max(1));
                done += share * f64::from(at) / of;
                share /= of;
            }
            let room = self.cap.saturating_sub(from) as f64;
            let spent = self.nodes - from;
            spent > 64 && spent as f64 > TOO_LARGE * room * done
        })
    }

    fn visit<const PROOF: bool>(
        &mut self,
        board: &mut Plate,
        state: Position,
        depth: usize,
        alpha: i32,
        beta: i32,
        hint: &[Row],
    ) -> Option<(i32, Vec<Row>)> {
        let (value, first) = self.node::<PROOF>(board, state, depth, alpha, beta, hint, 0)?;
        let line = if PROOF || alpha + 1 == beta || self.pv[0].is_empty() {
            vec![first]
        } else {
            self.pv[0].clone()
        };
        Some((value, line))
    }

    /// The next move that needs a position of its own. Those before it are
    /// answered here: known outs or a known reply with a way out behind it
    /// refute them, and `best` holds what they are worth at most.
    #[allow(clippy::too_many_arguments)]
    fn glance(
        &mut self,
        board: &mut Plate,
        state: &Position,
        list: usize,
        alpha: i32,
        replies: &Replies,
        outs: &[Option<Witness>; 2],
        looks: &mut Vec<Look>,
        best: &mut (i32, Row),
        index: &mut u32,
    ) -> Glance {
        let me = state.turn;
        // The look whose reply is on the board.
        let mut on: Option<(usize, Mark)> = None;
        let found = loop {
            let Some(m) = self.lists.next(self.pool, list) else { break Glance::Done };
            if m.leave.is_empty() || (m.score == 0 && state.scoreless == 5) {
                break Glance::Try(m);
            }
            let kept = 2 * i32::from(m.leave.points);
            if let Some(upper) = outs.iter().flatten().find_map(|out| {
                let upper = state.spread + m.score - out.score - kept;
                (upper <= alpha && out.survives(m.play)).then_some(upper)
            }) {
                if self.clock.expired() {
                    break Glance::Stop;
                }
                *index += 1;
                if upper > best.0 {
                    *best = (upper, m.row());
                }
                continue;
            }
            let child = state.after(m);
            let Some(reply) = replies.after(m.play).filter(|r| (r.score != 0 || child.scoreless < 4)) else {
                break Glance::Try(m);
            };
            let k = match looks.iter().position(|l| l.reply == reply.play) {
                Some(k) => k,
                None => {
                    if looks.len() == LOOKS || self.lists.count(list) < WORTH {
                        break Glance::Try(m);
                    }
                    if let Some((k, mark)) = on.take() {
                        board.pop(looks[k].reply, mark);
                    }
                    let mark = board.push(reply.play);
                    let mut racks = state.racks;
                    racks[1 - me] = reply.leave;
                    let here = Position { racks, turn: me, spread: 0, scoreless: 0 };
                    let mut look = self.spare.pop().unwrap_or_else(Look::new);
                    if reply.leave.count() == 1 {
                        board.settle();
                        look.drop_one(board, self.pool.tile(reply.leave.bits));
                    } else {
                        let they = Position { racks, turn: 1 - me, spread: 0, scoreless: 0 };
                        self.lists.skip(list + 1);
                        if self.lists.moves_for(self.pool, board, &they, list + 3, i32::MAX, false, &mut self.clock, true).is_none() {
                            board.pop(reply.play, mark);
                            break Glance::Stop;
                        }
                        look.drop_all(board, self.lists.rows(list + 3), reply.leave.bits);
                    }
                    if self.lists.moves_for(self.pool, board, &here, list + 2, i32::MAX, false, &mut self.clock, true).is_none() {
                        board.pop(reply.play, mark);
                        break Glance::Stop;
                    }
                    look.read(self.pool, board, &self.lists, list + 2, &here, reply.play);
                    looks.push(look);
                    on = Some((looks.len() - 1, mark));
                    looks.len() - 1
                }
            };
            if looks[k].mute(m.leave.count()) {
                break Glance::Try(m);
            }
            if on.as_ref().is_none_or(|o| o.0 != k) {
                if let Some((k, mark)) = on.take() {
                    board.pop(looks[k].reply, mark);
                }
                let mark = board.push(reply.play);
                board.settle();
                on = Some((k, mark));
            }
            self.nodes += 1;
            if self.stopped() {
                break Glance::Stop;
            }
            let so_far = state.spread + m.score - reply.score;
            let most = looks[k].most(&mut self.lists, self.pool, board, list + 2, &m, i32::from(reply.leave.points), alpha - so_far);
            let Some(most) = most else { break Glance::Try(m) };
            self.leaves += 1;
            *index += 1;
            let value = so_far + most;
            #[cfg(test)]
            if CHECKS.load(AtomicOrdering::Relaxed) {
                let next = child.after(Move { play: reply.play, score: reply.score, swing: 0, leave: reply.leave });
                let mark = (!m.play.is_pass()).then(|| board.push(m.play));
                self.lists.skip(list + 1);
                let cap = std::mem::replace(&mut self.cap, u64::MAX);
                let found = self.node::<true>(board, next, next.last_depth(), value, value + 1, &[], list + 1);
                self.cap = cap;
                if let Some(mark) = mark {
                    board.pop(m.play, mark);
                }
                assert!(found.is_none_or(|(v, _)| v <= value), "a glance missed a play");
            }
            if value > best.0 {
                *best = (value, m.row());
            }
        };
        if let Some((k, mark)) = on {
            board.pop(looks[k].reply, mark);
        }
        found
    }

    /// What `m` is worth at most, if that is no more than alpha: it leaves
    /// two tiles against a last one that had no square.
    fn wait(&mut self, board: &mut Plate, state: &Position, m: &Move, alpha: i32, list: usize, depth: usize) -> Option<i32> {
        if m.leave.count() > 2 || depth < 3 {
            return None;
        }
        let child = state.after(*m);
        if child.scoreless >= 5 {
            return None;
        }
        let next = child.after(Move { play: Play::PASS, score: 0, swing: 0, leave: child.racks[child.turn] });
        let named = position_key(board.name_after(m.play), self.pool, &next);
        if let Some(hit) = self.table.get(named).filter(|e| !e.horizon && e.bound != Ordering::Greater)
            && next.spread + hit.swing <= alpha
        {
            return Some(next.spread + hit.swing);
        }
        let wait = &mut self.waits[list - 1];
        if !wait.ready {
            wait.read(self.pool, board, &self.lists, list, state.racks[state.turn]);
        }
        self.nodes += 1;
        let points = i32::from(state.racks[1 - state.turn].points);
        let most = wait.most(&mut self.lists, self.pool, board, list + 2, m, points, alpha.saturating_sub(next.spread));
        let value = next.spread + most?;
        #[cfg(test)]
        if CHECKS.load(AtomicOrdering::Relaxed) {
            let mark = board.push(m.play);
            self.lists.skip(list + 1);
            let cap = std::mem::replace(&mut self.cap, u64::MAX);
            let found = self.node::<true>(board, next, depth - 2, value, value + 1, &[], list + 1);
            self.cap = cap;
            board.pop(m.play, mark);
            assert!(found.is_none_or(|(v, _)| v <= value), "a wait missed a play");
        }
        self.leaves += 1;
        self.table.insert(
            named,
            Hit { depth: depth - 2, swing: value - next.spread, bound: Ordering::Less, first: (Play::PASS, 0), horizon: false },
        );
        Some(value)
    }

    #[allow(clippy::too_many_arguments)]
    fn node<const PROOF: bool>(
        &mut self,
        board: &mut Plate,
        state: Position,
        depth: usize,
        mut alpha: i32,
        beta: i32,
        hint: &[Row],
        ply: usize,
    ) -> Option<(i32, Row)> {
        if self.stopped() {
            return None;
        }
        let save_line = !PROOF && alpha + 1 < beta;
        if !PROOF {
            if self.pv.len() <= ply {
                self.pv.resize_with(ply + 1, Vec::new);
            }
            self.pv[ply].clear();
        }
        self.nodes += 1;
        let me = state.turn;
        let spread = state.spread;
        let key = position_key(board.name(), self.pool, &state);
        let entry = self.table.get(key);
        self.probes[0] += 1;
        let original_alpha = alpha;
        let before = self.horizon_visits;
        // Terminal bounds hold at any depth. A horizon bound from an equal or
        // deeper iteration may stand in for this one; it stays a horizon value.
        if let Some(hit) = entry.filter(|e| !e.horizon || (!PROOF && e.depth >= depth)) {
            let value = spread + hit.swing;
            use std::cmp::Ordering::*;
            if hit.bound == Equal
                || (hit.bound == Greater && value >= beta)
                || (hit.bound == Less && value <= alpha)
            {
                self.probes[1] += 1;
                self.horizon_visits += u64::from(hit.horizon);
                return Some((value, hit.first));
            }
        }
        let alone = if state.racks[me].count() == 1 {
            board.settle();
            last::alone(board, self.pool, &state)
        } else {
            None
        };
        if let Some((value, play, score)) = alone {
            self.leaves += 1;
            self.table.insert(key, Hit { depth, swing: value - spread, bound: Ordering::Equal, first: (play, score), horizon: false });
            if save_line {
                self.pv[ply].push((play, score));
            }
            return Some((value, (play, score)));
        }
        let preferred = hint.first().copied().or_else(|| entry.map(|e| e.first));
        // Ply 0 of the lists belongs to the callers of the search.
        let list = ply + 1;
        if let Generated::Cutoff(m) =
            self.lists.moves_for(self.pool, board, &state, list, beta, depth == 1, &mut self.clock, true)?
        {
            self.leaves += 1;
            let horizon = !m.leave.is_empty() && !(state.scoreless == 5 && m.score == 0);
            self.horizon_visits += u64::from(horizon);
            // Store settlements only: horizon leaf cutoffs are so numerous
            // that they evict the proof's entries from the two-way table.
            if !horizon {
                self.table.insert(
                    key,
                    Hit {
                        depth,
                        swing: m.swing,
                        bound: Ordering::Greater,
                        first: m.row(),
                        horizon,
                    },
                );
            }
            if save_line {
                self.pv[ply].push(m.row());
            }
            return Some((spread + m.swing, m.row()));
        }
        // Far above the window, ending the game sooner shrinks the opponent's
        // remaining turns: without a table or hint move, try the move that
        // places the most tiles first. Ordering only.
        let least = if spread >= beta.saturating_add(FAST_OUT_MARGIN) {
            Some(0)
        } else if PROOF {
            Some(beta.saturating_sub(spread).saturating_add(FAST_OUT_LEAD))
        } else {
            None
        };
        let mut first = self.lists.begin(self.pool, list, preferred, least);
        // Claim this position while it is expanded.
        let _claim = Claim(self.busy.and_then(|b| {
            let slot = &b[key[0] as usize & (b.len() - 1)];
            slot.compare_exchange(
                0,
                key[0] | 1,
                AtomicOrdering::Relaxed,
                AtomicOrdering::Relaxed,
            )
            .is_ok()
            .then_some(slot)
        }));
        let mut best = i32::MIN;
        let mut first_row = (Play::PASS, 0);
        if depth == 1 {
            // Every move settles here, and none reaches beta.
            let (count, open, top) = self.lists.settled(self.pool, list, state.scoreless == 5);
            self.leaves += count + u64::from(first.is_some());
            let ends = |m: &Move| m.leave.is_empty() || (m.score == 0 && state.scoreless == 5);
            self.horizon_visits += u64::from(open || first.as_ref().is_some_and(|m| !ends(m)));
            for m in first.take().into_iter().chain(top) {
                if spread + m.swing > best {
                    best = spread + m.swing;
                    first_row = m.row();
                }
            }
            if save_line {
                self.pv[ply].push(first_row);
            }
        }
        if self.order_bufs.len() <= ply {
            self.order_bufs.resize_with(ply + 1, Vec::new);
        }
        let mut put_off = std::mem::take(&mut self.order_bufs[ply]);
        put_off.clear();
        let mut again = 0;
        let mut index = 0u32;
        let mut outs: [Option<Witness>; 2] = [None, None];
        let opponent_tiles = state.racks[1 - me].count();
        if self.lasts.len() <= ply {
            self.lasts.resize_with(ply + 1, Last::default);
        }
        let mut last = std::mem::take(&mut self.lasts[ply]);
        last.clear();
        if self.replies.len() <= ply {
            self.replies.resize_with(ply + 1, Replies::default);
        }
        let mut replies = std::mem::take(&mut self.replies[ply]);
        replies.clear();
        if self.looks.len() <= ply {
            self.looks.resize_with(ply + 1, Vec::new);
        }
        let mut looks = std::mem::take(&mut self.looks[ply]);
        self.spare.append(&mut looks);
        if self.waits.len() <= ply {
            self.waits.resize_with(ply + 1, Wait::default);
        }
        self.waits[ply].ready = false;
        if PROOF && self.guess_at != u64::MAX {
            let of = self.lists.count(list) as u32 + u32::from(first.is_some());
            self.path.truncate(ply);
            self.path.resize(ply, (0, 1, self.nodes));
            self.path.push((0, of, self.nodes));
            if self.nodes >= self.guess_at {
                self.guess_at = self.nodes + 32;
                if self.beyond() {
                    self.hopeless = true;
                    return None;
                }
            }
        }
        while depth > 1 {
            if index == 1 && opponent_tiles == 1 {
                // The first did not do. Put away at once what leaves their
                // best square standing and falls short by it.
                let past = last.best(board, self.pool, &state).map(|out| (self.lists.refute(list, out, alpha, spread), out.score));
                if let Some((Some((net, row)), score)) = past
                    && spread + net - score > best
                {
                    best = spread + net - score;
                    first_row = row;
                }
            }
            let fresh = if PROOF && index > 0 && opponent_tiles > 1 {
                let mut top = (best, first_row);
                let found = self.glance(board, &state, list, alpha, &replies, &outs, &mut looks, &mut top, &mut index);
                (best, first_row) = top;
                match found {
                    Glance::Try(m) => Some(m),
                    Glance::Done => None,
                    Glance::Stop => return None,
                }
            } else {
                first.take().or_else(|| self.lists.next(self.pool, list))
            };
            let Some(m) = fresh.or_else(|| put_off.get(again).copied()) else { break };
            again += usize::from(fresh.is_none());
            index += 1;
            let (play, score) = m.row();
            let terminal = m.leave.is_empty() || (score == 0 && state.scoreless == 5);
            let mut answer = if terminal {
                Answer::Exact(spread + m.swing)
            } else if opponent_tiles == 1 {
                last.answer(board, self.pool, &state, &m, alpha)
            } else {
                Answer::Open
            };
            if matches!(answer, Answer::Stuck | Answer::Passed) {
                if let Some(upper) = self.wait(board, &state, &m, alpha, list, depth) {
                    answer = Answer::AtMost(upper);
                } else if matches!(answer, Answer::Stuck) {
                    answer = last.settled(board, self.pool, &state, &m, alpha);
                }
            }
            if let Answer::AtMost(upper) = answer {
                if self.clock.expired() {
                    return None;
                }
                if upper > best {
                    best = upper;
                    first_row = m.row();
                }
                continue;
            }
            let known = matches!(answer, Answer::Exact(_));
            if index > 1 && fresh.is_some() && !known && self.child_busy(board, &state, m) {
                put_off.push(m);
                continue;
            }
            if PROOF && !known && self.guess_at != u64::MAX {
                self.path.truncate(ply + 1);
                self.path[ply] = (index - 1, index + self.lists.count(list) as u32, self.nodes);
            }
            let reply = if let Answer::Exact(value) = answer {
                if self.clock.expired() {
                    return None;
                }
                self.leaves += 1;
                -value
            } else if PROOF
                && matches!(answer, Answer::Passed)
                && state.after(m).scoreless < 5
            {
                // Their last tile waits: the mover goes on from here.
                let child = state.after(m);
                let pass = Move { play: Play::PASS, score: 0, swing: 0, leave: child.racks[child.turn] };
                let mark = board.push(play);
                self.lists.skip(list + 1);
                let found = self.node::<PROOF>(board, child.after(pass), depth - 2, alpha, beta, &[], ply + 2);
                board.pop(play, mark);
                -found?.0
            } else {
                if let Some(upper) = outs.iter().flatten().find_map(|out| {
                    let upper = spread + score - out.score - 2 * i32::from(m.leave.points);
                    (upper <= alpha && out.survives(play)).then_some(upper)
                }) {
                    if self.clock.expired() {
                        return None;
                    }
                    if upper > best {
                        best = upper;
                        first_row = m.row();
                    }
                    continue;
                }
                let child = state.after(m);
                if PROOF
                    && opponent_tiles > 1
                    && let Some(answer) = replies.after(play)
                    && !(answer.score == 0 && child.scoreless == 5)
                {
                    // An answer to another move, before all of theirs are made.
                    let answer = Move { play: answer.play, score: answer.score, swing: 0, leave: answer.leave };
                    let next = child.after(answer);
                    let named = position_key(board.name_after(play), self.pool, &child);
                    let undo = (!play.is_pass()).then(|| board.push(play));
                    let again = board.push(answer.play);
                    self.lists.skip(list + 1);
                    let found = self.node::<PROOF>(board, next, depth - 2, alpha, alpha + 1, &[], ply + 2);
                    board.pop(answer.play, again);
                    if let Some(mark) = undo {
                        board.pop(play, mark);
                    }
                    let (value, _) = found?;
                    if value <= alpha {
                        self.table.insert(
                            named,
                            Hit { depth: depth - 1, swing: -value - child.spread, bound: Ordering::Greater, first: answer.row(), horizon: false },
                        );
                        if value > best {
                            best = value;
                            first_row = m.row();
                        }
                        continue;
                    }
                }
                let undo = (!play.is_pass()).then(|| board.push(play));
                let next_hint = if hint.first() == Some(&m.row()) {
                    &hint[1..]
                } else {
                    &[]
                };
                let scout = index > 1 && alpha + 1 < beta;
                let window = if scout { alpha + 1 } else { beta };
                let searched = (|| {
                    let result = self.node::<PROOF>(
                        board,
                        child,
                        depth - 1,
                        -window,
                        -alpha,
                        next_hint,
                        ply + 1,
                    )?;
                    if scout && -result.0 > alpha && -result.0 < beta {
                        self.node::<PROOF>(
                            board,
                            child,
                            depth - 1,
                            -beta,
                            -alpha,
                            next_hint,
                            ply + 1,
                        )
                    } else {
                        Some(result)
                    }
                })();
                if let Some(mark) = undo {
                    board.pop(play, mark);
                }
                let (value, (reply, points)) = searched?;
                if PROOF && -value <= alpha && opponent_tiles > 1 {
                    replies.learn(board, self.pool, &state, &m, reply, points);
                }
                if reply.count() == opponent_tiles
                    && outs[1].as_ref().is_none_or(|out| points > out.score)
                {
                    let out = Witness::new(&board.tiles, reply, points);
                    if out.survives(play)
                        && !outs
                            .iter()
                            .flatten()
                            .any(|old| old.same_squares(&out) && old.score >= points)
                    {
                        if let Some((net, row)) = self.lists.refute(list, &out, alpha, spread)
                            && spread + net - points > best
                        {
                            best = spread + net - points;
                            first_row = row;
                        }
                        if outs[0].as_ref().is_none_or(|old| points >= old.score) {
                            outs[1] = outs[0].replace(out);
                        } else {
                            outs[1] = Some(out);
                        }
                    }
                }
                value
            };
            if -reply > best {
                best = -reply;
                first_row = m.row();
                if save_line {
                    let (path, children) = self.pv.split_at_mut(ply + 1);
                    let line = &mut path[ply];
                    line.clear();
                    line.push(m.row());
                    if !known {
                        line.extend_from_slice(&children[0]);
                        if play.is_pass()
                            && children[0].first() == Some(&(Play::PASS, 0))
                            && state.after_pass() > state.scoreless + 1
                        {
                            line.resize(6 - usize::from(state.scoreless), (Play::PASS, 0));
                        }
                    }
                }
            }
            alpha = alpha.max(best);
            if alpha >= beta {
                break;
            }
        }
        self.order_bufs[ply] = put_off;
        self.lasts[ply] = last;
        self.replies[ply] = replies;
        self.looks[ply] = looks;
        {
            use std::cmp::Ordering::*;
            self.table.insert(
                key,
                Hit {
                    depth,
                    swing: best - spread,
                    bound: if best <= original_alpha {
                        Less
                    } else if best >= beta {
                        Greater
                    } else {
                        Equal
                    },
                    first: first_row,
                    horizon: self.horizon_visits != before,
                },
            );
        }
        Some((best, first_row))
    }

    fn setup(&mut self, view: &View) -> (Plate<'k>, Position) {
        assert_eq!(count(&view.unseen), view.opponent_rack_size, "endgame requires an empty bag");
        let root = Position {
            racks: [self.pool.tiles(&view.rack), self.pool.tiles(&view.unseen)],
            turn: 0,
            spread: view.scores[0] - view.scores[1],
            scoreless: view.scoreless,
        };
        (Plate::new(self.kwg, self.pool, view.board, None), root)
    }

    /// Whether another searcher is expanding the position after `m`.
    fn child_busy(&self, board: &Plate, state: &Position, m: Move) -> bool {
        let Some(busy) = self.busy else { return false };
        let k = position_key(board.name_after(m.play), self.pool, &state.after(m))[0];
        busy[k as usize & (busy.len() - 1)].load(AtomicOrdering::Relaxed) == k | 1
    }

    /// The best static placement, or Pass when no placement exists.
    fn fallback(&mut self, board: &mut Plate, root: Position) -> (Row, usize) {
        match self.lists.moves_for(self.pool, board, &root, 0, i32::MAX, false, &mut self.clock, false) {
            Some(Generated::Moves) => {}
            _ => unreachable!("an infinite beta never cuts"),
        }
        let count = self.lists.count(0);
        let best = std::iter::from_fn(|| self.lists.next(self.pool, 0)).find(|m| !m.play.is_pass());
        (best.map_or((Play::PASS, 0), |m| m.row()), count)
    }

    fn solution(&self, best: Row, root_candidates: usize, estimate: i32) -> Solution {
        let best = (best.0.action(), best.1);
        Solution {
            root_candidates, best,
            wdl: None,
            spread: None,
            pv: vec![best],
            estimate,
            depth: 0,
            nodes: 0,
            leaves: 0,
            exhausted: true,
            pv_complete: false,
            stats: [0; 8],
            lag_us: [0; 5],
        }
    }

    /// Rebuild an exact line for a certified value: at each position take a
    /// move whose child null-window search proves the value is kept. Passes
    /// skipped by pass compression are written out so the line settles.
    fn extract(
        &mut self,
        board: &mut Plate,
        root: Position,
        value: i32,
        depth: usize,
    ) -> Option<Vec<Row>> {
        let mut line = Vec::new();
        let mut undo: Vec<(Play, Option<Mark>)> = Vec::new();
        let (mut pos, mut v, mut real) = (root, value, root.scoreless);
        let result = 'walk: loop {
            let Some(Generated::Moves) = self.lists.moves_for(self.pool, board, &pos, 0, i32::MAX, false, &mut self.clock, false)
            else {
                unreachable!("an infinite beta never cuts")
            };
            let hinted = self.table.get(position_key(board.name(), self.pool, &pos)).map(|e| e.first);
            let mut first = self.lists.begin(self.pool, 0, hinted, None);
            let mut found = None;
            while let Some(m) = first.take().or_else(|| self.lists.next(self.pool, 0)) {
                let terminal = m.leave.is_empty() || (m.score == 0 && pos.scoreless == 5);
                if terminal {
                    if pos.spread + m.swing == v {
                        found = Some((m, None));
                        break;
                    }
                    continue;
                }
                let child = pos.after(m);
                let mark = (!m.play.is_pass()).then(|| board.push(m.play));
                let searched = self.node::<true>(board, child, depth, -v, -v + 1, &[], 0);
                match searched {
                    Some((r, _)) if r <= -v => {
                        found = Some((m, Some((child, mark))));
                        break;
                    }
                    _ => {
                        if let Some(mark) = mark {
                            board.pop(m.play, mark);
                        }
                        if searched.is_none() {
                            break 'walk None;
                        }
                    }
                }
            }
            let Some((m, next)) = found else {
                debug_assert!(false, "no move keeps a certified value");
                break None;
            };
            line.push(m.row());
            real = if m.score == 0 { real + 1 } else { 0 };
            match next {
                None => {
                    if m.play.is_pass() {
                        while real < 6 {
                            line.push((Play::PASS, 0));
                            real += 1;
                        }
                    }
                    break Some(line);
                }
                Some((child, mark)) => {
                    undo.push((m.play, mark));
                    pos = child;
                    v = -v;
                }
            }
        };
        for (play, mark) in undo.into_iter().rev() {
            if let Some(mark) = mark {
                board.pop(play, mark);
            }
        }
        result
    }

    /// Record a certified exact spread and its replayable line. Extraction
    /// gets its own allowance; a failure leaves the value certified and the
    /// line marked incomplete.
    fn certify(
        &mut self,
        board: &mut Plate,
        root: Position,
        value: i32,
        depth: usize,
        s: &mut Solution,
    ) {
        s.spread = Some(value);
        s.wdl = Some(value.cmp(&0));
        s.estimate = value;
        s.exhausted = false;
        let (deadline, out) = (self.clock.deadline, self.clock.out_of_time);
        if !self.pv_within_deadline {
            self.clock.deadline = Instant::now() + std::time::Duration::from_millis(250);
        }
        self.clock.out_of_time = false;
        self.cap = self.nodes.saturating_add(1 << 20).min(self.pv_node_limit.unwrap_or(u64::MAX));
        if let Some(line) = self.extract(board, root, value, depth) {
            s.pv = actions(&line);
            s.best = s.pv[0];
            s.pv_complete = true;
        }
        (self.clock.deadline, self.clock.out_of_time) = (deadline, out);
    }

    fn finish(&self, mut s: Solution) -> Solution {
        s.nodes = self.nodes;
        s.leaves = self.leaves;
        s.stats[..6].copy_from_slice(&self.lists.stats);
        s.stats[6..].copy_from_slice(&self.probes);
        s
    }

    /// One full-window iteration at `depth`, within `cap` total nodes.
    /// Returns true when the iteration touched no horizon (exact spread).
    fn iterate(
        &mut self,
        board: &mut Plate,
        root: Position,
        depth: usize,
        cap: u64,
        s: &mut Solution,
    ) -> Option<bool> {
        self.cap = cap;
        self.horizon_visits = 0;
        let hint = std::mem::take(&mut self.hint);
        let searched = self.visit::<false>(board, root, depth, -i32::MAX, i32::MAX, &hint);
        self.hint = hint;
        let (value, line) = searched?;
        s.pv = actions(&line);
        self.hint = line;
        s.best = s.pv[0];
        s.estimate = value;
        s.depth = depth;
        Some(self.horizon_visits == 0)
    }

    fn wdl(&mut self, view: &View, node_cap: u64) -> Solution {
        let (mut board, root) = self.setup(view);
        self.wdl_on(&mut board, root, Some(view), node_cap)
    }

    /// `wdl` from `root` on a board that is left as it was. Leaders are
    /// posted for `view`.
    fn wdl_on(&mut self, board: &mut Plate, root: Position, view: Option<&View>, node_cap: u64) -> Solution {
        let terminal_depth = root.last_depth();
        let post = |s: &Solution, best, proven| {
            if let Some(view) = view {
                post_iteration(view, s, best, proven);
            }
        };
        let (fallback, candidates) = self.fallback(board, root);
        let mut s = self.solution(fallback, candidates, root.spread);
        s.pv.clear();
        let mut depth = 1;
        // A solve that may give up needs no second attempt.
        let mut budget: u64 = if self.guesses { node_cap } else { 2048 };
        loop {
            // Ordering iterations get a quarter of the next proof's budget.
            let id_cap = if depth == 1 {
                node_cap
            } else {
                self.nodes.saturating_add(budget / 4).min(node_cap)
            };
            let completed = self.iterate(board, root, depth, id_cap, &mut s);
            if completed.is_some() {
                post(&s, s.best, false);
            }
            match completed {
                Some(true) => {
                    self.certify(board, root, s.estimate, terminal_depth, &mut s);
                    post(&s, s.best, proven(&s));
                    return self.finish(s);
                }
                Some(false) => depth += 1,
                None => {}
            }
            if s.pv.is_empty() {
                s.pv = actions(&[fallback]);
                self.hint = vec![fallback];
            }
            if self.clock.out_of_time || self.nodes >= node_cap {
                return self.finish(s);
            }
            self.cap = self.nodes.saturating_add(budget).min(node_cap);
            self.horizon_visits = 0;
            let hint = std::mem::take(&mut self.hint);
            self.hopeless = false;
            self.began = self.nodes;
            self.guess_at = if self.guesses { self.nodes + 96 } else { u64::MAX };
            let searched = self.visit::<true>(board, root, terminal_depth, -1, 1, &hint);
            self.guess_at = u64::MAX;
            let given_up = std::mem::take(&mut self.hopeless);
            self.hint = hint;
            if let Some((value, line)) = searched {
                assert_eq!(self.horizon_visits, 0, "terminal depth reached a horizon");
                let outcome = value.cmp(&0);
                s.wdl = Some(outcome);
                // On a proved loss every move loses: keep the spread-ranked move.
                if outcome != Ordering::Less {
                    s.best = (line[0].0.action(), line[0].1);
                    if s.pv.first() != Some(&s.best) {
                        s.pv = vec![s.best];
                    }
                }
                s.exhausted = false;
                post(&s, s.best, proven(&s));
                return self.finish(s);
            }
            if self.clock.out_of_time || self.nodes >= node_cap || given_up {
                return self.finish(s);
            }
            budget = budget.saturating_mul(4);
        }
    }

    /// The exact spread by questions of yes or no: is it more than this? The
    /// first is about what the shallow searches expect.
    fn narrow(&mut self, view: &View, node_cap: u64, bounds: &'k Bounds, lead: bool) -> Solution {
        let (mut board, root) = self.setup(view);
        let terminal_depth = root.last_depth();
        let (fallback, candidates) = self.fallback(&mut board, root);
        let mut s = self.solution(fallback, candidates, root.spread);
        s.pv.clear();
        let (mut depth, mut budget, mut step, mut up) = (1, 2048u64, 1, None);
        'all: loop {
            let id_cap = if depth == 1 { node_cap } else { self.nodes.saturating_add(budget / 4).min(node_cap) };
            let completed = self.iterate(&mut board, root, depth, id_cap, &mut s);
            match completed {
                Some(true) => {
                    let row = self.hint[0];
                    bounds.high.fetch_min(s.estimate, AtomicOrdering::Relaxed);
                    bounds.raise(s.estimate, row);
                    break;
                }
                Some(false) => {
                    depth += 1;
                    if lead {
                        post_iteration(view, &s, s.best, false);
                    }
                }
                None => {}
            }
            if s.pv.is_empty() {
                s.pv = actions(&[fallback]);
                self.hint = vec![fallback];
            }
            if self.clock.out_of_time || self.nodes >= node_cap {
                break;
            }
            loop {
                let (low, high) = bounds.get();
                if low >= high {
                    break 'all;
                }
                let least = match up {
                    _ if low == -i32::MAX && high == i32::MAX => s.estimate,
                    _ if low == -i32::MAX => high - step + 1,
                    _ if high == i32::MAX => low + step,
                    _ => low + (high - low + 1) / 2,
                };
                let alpha = least - 1;
                self.cap = self.nodes.saturating_add(budget).min(node_cap);
                self.horizon_visits = 0;
                self.clock.asked = Some((bounds, alpha));
                let hint = std::mem::take(&mut self.hint);
                let searched = self.visit::<true>(&mut board, root, terminal_depth, alpha, least, &hint);
                self.hint = hint;
                self.clock.asked = None;
                let answered = std::mem::take(&mut self.clock.answered);
                match searched {
                    Some((value, line)) => {
                        assert_eq!(self.horizon_visits, 0, "terminal depth reached a horizon");
                        let above = value > alpha;
                        if above {
                            bounds.raise(value, line[0]);
                            if lead {
                                s.best = (line[0].0.action(), line[0].1);
                                post_iteration(view, &s, s.best, false);
                            }
                        } else {
                            bounds.high.fetch_min(value, AtomicOrdering::Relaxed);
                        }
                        step = if up == Some(above) { 2 * step } else { 1 };
                        up = Some(above);
                    }
                    None if answered => {}
                    None => break,
                }
            }
            if self.clock.out_of_time || self.nodes >= node_cap {
                break;
            }
            budget = budget.saturating_mul(4);
        }
        if lead {
            let (low, high) = bounds.get();
            if low > -i32::MAX {
                let row = bounds.best().expect("a move behind each value");
                s.best = (row.0.action(), row.1);
            }
            if low >= high {
                s.depth = terminal_depth;
                self.certify(&mut board, root, low, terminal_depth, &mut s);
                post_iteration(view, &s, s.best, proven(&s));
            }
        }
        self.finish(s)
    }

    fn spread(&mut self, view: &View, node_cap: u64) -> Solution {
        let (mut board, root) = self.setup(view);
        let terminal_depth = root.last_depth();
        let (fallback, candidates) = self.fallback(&mut board, root);
        let mut s = self.solution(fallback, candidates, root.spread);
        s.pv.clear();
        for depth in 1.. {
            // Budget the terminal probe by work done (nodes and leaves) as v1 did.
            let before = self.nodes + self.leaves;
            let completed = self.iterate(&mut board, root, depth, node_cap, &mut s);
            if completed.is_some() {
                post_iteration(view, &s, s.best, false);
            }
            match completed {
                Some(true) => {
                    self.certify(&mut board, root, s.estimate, terminal_depth, &mut s);
                    post_iteration(view, &s, s.best, proven(&s));
                    break;
                }
                Some(false) => {}
                None => break,
            }
            if depth >= 2 {
                let allowance = (self.nodes + self.leaves - before).saturating_mul(2);
                if allowance <= (node_cap - self.nodes) / 2 {
                    self.cap = self.nodes + allowance;
                    self.horizon_visits = 0;
                    let hint = std::mem::take(&mut self.hint);
                    let searched = self.visit::<false>(&mut board, root, terminal_depth, -i32::MAX, i32::MAX, &hint);
                    self.hint = hint;
                    if let Some((value, line)) = searched {
                        assert_eq!(self.horizon_visits, 0, "terminal depth reached a horizon");
                        s.depth = terminal_depth;
                        // The probe's own move, taken before extraction:
                        // proven only if the certificate's line comes out.
                        let probed = line.first().map_or(s.best, |r| (r.0.action(), r.1));
                        self.certify(&mut board, root, value, terminal_depth, &mut s);
                        let (best, sure) = if s.pv_complete { (s.best, true) } else { (probed, false) };
                        post_iteration(view, &s, best, sure);
                        break;
                    }
                    // A cap-limited probe must not end the anytime search.
                    if self.clock.out_of_time {
                        break;
                    }
                }
            }
        }
        if s.pv.is_empty() {
            s.pv = actions(&[fallback]);
        }
        self.finish(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::{DrawBag, Rng, State};
    use crate::{Rack, Seat, referee::Referee};
    use std::{collections::HashMap, time::Duration};

    type Memo = HashMap<([u8; 225], [Rack; 2], usize, u8), i32>;

    /// Exhaustive minimax with fresh scalar generation, memoized on the full
    /// position. Returns the mover's final spread minus the current spread.
    fn future(s: &State, memo: &mut Memo) -> i32 {
        let current = s.scores[s.turn] - s.scores[1 - s.turn];
        if s.terminal {
            return 0;
        }
        let key = (s.board, s.racks, s.turn, s.scoreless);
        if let Some(&v) = memo.get(&key) {
            return v;
        }
        let mut best = i32::MIN;
        for row in crate::movegen::generate(s.kwg, &s.board, &[s.racks[s.turn]], 0) {
            let mut child = s.clone();
            child.play(row.action, row.score, &mut Rng(0));
            let child_current = child.scores[child.turn] - child.scores[1 - child.turn];
            let value = -(child_current + future(&child, memo)) - current;
            best = best.max(value);
        }
        memo.insert(key, best);
        best
    }

    /// Greedy self-play until the bag is empty and the racks are small.
    fn small_endgame(lex: &Kwg, seed: u64, max_tiles: usize) -> Option<View> {
        let mut game = Referee::new(seed);
        for _ in 0..200 {
            let public = game.observation(Seat::First).public.clone();
            if public.terminal {
                return None;
            }
            let seat = if public.turn == 0 {
                Seat::First
            } else {
                Seat::Second
            };
            let obs = game.observation(seat);
            let view = View::of(&obs);
            let tiles = count(&view.rack) + count(&view.unseen);
            if obs.bag_size == 0 && tiles <= max_tiles {
                return Some(view);
            }
            let rows = crate::movegen::generate(lex, &view.board, &[view.rack], obs.bag_size);
            let row = rows
                .iter()
                .filter(|r| matches!(r.action, Action::Place(_)))
                .max_by_key(|r| (r.score, std::cmp::Reverse(r.action)))
                .or_else(|| rows.iter().find(|r| r.action == Action::Pass))?;
            let action = crate::referee::Action::try_from(row.action).ok()?;
            game.play(action, |w| lex.contains_word(w)).ok()?;
        }
        None
    }

    fn state<'k>(lex: &'k Kwg, view: &View) -> State<'k> {
        State {
            kwg: lex,
            board: view.board,
            prepared: Prepared::new(lex, &view.board),
            racks: [view.rack, view.unseen],
            bag: DrawBag::new(&[]),
            scores: view.scores,
            turn: 0,
            scoreless: view.scoreless,
            terminal: false,
        }
    }

    /// The caller answers in time and right while its helpers do not run.
    #[test]
    #[ignore = "requires CRAB_KWG"]
    fn a_caller_waits_for_no_searcher() {
        let lex = Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        /// Awake again however this test ends.
        struct Asleep;
        impl Drop for Asleep {
            fn drop(&mut self) {
                ASLEEP.store(false, AtomicOrdering::Relaxed);
            }
        }
        ASLEEP.store(true, AtomicOrdering::Relaxed);
        let _asleep = Asleep;
        let table = Table::new(1 << 15);
        for (tiles, ms) in [(5, 500), (14, 50)] {
            for view in (1..).filter_map(|seed| small_endgame(&lex, seed, tiles)).take(4) {
                let exact = (tiles == 5).then(|| state_value(&lex, &view));
                table.clear();
                let begun = Instant::now();
                let until = begun + Duration::from_millis(ms);
                let s = spread_threads(&table.0, &lex, &view, until, u64::MAX, 4, None);
                let w = wdl_threads(&table.0, &lex, &view, until + Duration::from_millis(ms), u64::MAX, 4, None);
                // Two seconds is what a helper sleeps.
                assert!(begun.elapsed() < Duration::from_millis(1700), "{:?}", begun.elapsed());
                if let Some(exact) = exact {
                    assert_eq!((s.spread, w.wdl), (Some(exact), Some(exact.cmp(&0))));
                }
            }
        }
    }

    /// The final spread by plain minimax.
    fn state_value(lex: &Kwg, view: &View) -> i32 {
        view.scores[0] - view.scores[1] + future(&state(lex, view), &mut Memo::new())
    }

    /// Every number of searchers finds the exact spread and a whole line.
    fn assert_threads_agree(lex: &Kwg, view: &View, target: i32, seed: u64) {
        for threads in [2, 3, 12] {
            let table = Table::new(1 << 15);
            let s = spread_threads(&table.0, lex, view, Instant::now() + Duration::from_secs(60), u64::MAX, threads, None);
            assert_eq!(s.spread, Some(target), "seed {seed} spread on {threads} threads");
            assert!(s.pv_complete, "seed {seed} line on {threads} threads");
            let mut line = state(lex, view);
            for &(action, score) in &s.pv {
                assert!(!line.terminal, "seed {seed} line overruns settlement");
                line.play(action, score, &mut Rng(0));
            }
            assert!(line.terminal && line.scores[0] - line.scores[1] == target, "seed {seed} line value on {threads} threads");
        }
    }

    /// The same where one side cannot play: tiles that fit nowhere on the
    /// board are put on the other rack.
    #[test]
    #[ignore = "requires CRAB_KWG"]
    fn a_side_alone_matches_exhaustive_minimax() {
        let lex = Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        let wanted: usize = std::env::var("CRAB_BRUTE_POSITIONS").ok().and_then(|v| v.parse().ok()).unwrap_or(60);
        let most: usize = std::env::var("CRAB_BRUTE_TILES").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        // By how many tiles are stuck, and how often some play lets them in.
        let (mut checked, mut let_in, mut seed) = ([0; 4], 0, 0u64);
        while checked.iter().sum::<usize>() < wanted {
            seed += 1;
            let Some(mut view) = small_endgame(&lex, seed, 10) else { continue };
            let mut rng = Rng::new(seed);
            let mut pick = |n: usize| (rng.next() % n as u64) as usize;
            while count(&view.rack) > most {
                let t = pick(27);
                view.rack[t] = view.rack[t].saturating_sub(1);
            }
            if count(&view.rack) < 3 {
                continue;
            }
            if seed % 5 == 0 {
                let t = (0..26).find(|&t| view.rack[t] > 0).expect("a tile");
                view.rack[t] -= 1;
                view.rack[26] += 1;
            }
            let stuck = 1 + pick(3);
            let idle = |rack: &Rack| crate::movegen::generate(&lex, &view.board, &[*rack], 0).iter().all(|r| r.action == Action::Pass);
            let mut theirs = [0; 27];
            for _ in 0..40 {
                let t = pick(26);
                theirs[t] += 1;
                if !idle(&theirs) {
                    theirs[t] -= 1;
                }
                if count(&theirs) == stuck {
                    break;
                }
            }
            if count(&theirs) == 0 || (0..26).any(|t| theirs[t] + view.rack[t] > 6) {
                continue;
            }
            (view.unseen, view.opponent_rack_size) = (theirs, count(&theirs));
            let reference = future(&state(&lex, &view), &mut Memo::new());
            let opened = crate::movegen::generate(&lex, &view.board, &[view.rack], 0).iter().any(|r| {
                let mut child = state(&lex, &view);
                child.play(r.action, r.score, &mut Rng(0));
                crate::movegen::generate(&lex, &child.board, &[theirs], 0).iter().any(|r| r.action != Action::Pass)
            });
            let_in += usize::from(opened);
            for target in [-1, 0, 1, 37] {
                view.scores = [target - reference, 0];
                let deadline = Instant::now() + Duration::from_secs(60);
                let spread = solve_spread(&lex, &view, deadline, u64::MAX);
                assert_eq!(spread.spread, Some(target), "seed {seed} spread");
                assert!(spread.pv_complete, "seed {seed} line");
                let mut line = state(&lex, &view);
                for &(action, score) in &spread.pv {
                    assert!(!line.terminal, "seed {seed} line overruns settlement");
                    line.play(action, score, &mut Rng(0));
                }
                assert!(line.terminal && line.scores[0] - line.scores[1] == target, "seed {seed} line value");
                let wdl = solve_wdl(&lex, &view, deadline, u64::MAX);
                assert_eq!(wdl.wdl, Some(target.cmp(&0)), "seed {seed} wdl");
                // And with the stuck side to move.
                let theirs = View { rack: view.unseen, unseen: view.rack, opponent_rack_size: count(&view.rack), scores: [0, target - reference], ..view.clone() };
                let theirs = solve_spread(&lex, &theirs, deadline, u64::MAX);
                assert_eq!(theirs.spread, Some(-target), "seed {seed} the stuck side");
                assert_threads_agree(&lex, &view, target, seed);
            }
            checked[count(&theirs)] += 1;
        }
        eprintln!("one, two and three tiles stuck: {:?}; let in by some play: {let_in}", &checked[1..]);
    }

    /// v2 against exhaustive minimax and v1 on small real endgames, with the
    /// scoreboard set so that the exact value lands on -1, 0 and +1.
    #[test]
    #[ignore = "requires CRAB_KWG"]
    fn v2_matches_exhaustive_minimax_on_small_endgames() {
        CHECKS.store(true, AtomicOrdering::Relaxed);
        let lex =
            Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        let positions: usize = std::env::var("CRAB_BRUTE_POSITIONS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(40);
        let max_tiles: usize = std::env::var("CRAB_BRUTE_TILES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5);
        let (mut checked, mut seed) = (0, 0u64);
        while checked < positions {
            seed += 1;
            let Some(mut view) = small_endgame(&lex, seed, max_tiles) else {
                continue;
            };
            let reference = future(&state(&lex, &view), &mut Memo::new());
            let training_table = Table::new(1 << 15);
            for target in [-1, 0, 1, 37] {
                view.scores = [target - reference, 0];
                let deadline = Instant::now() + Duration::from_secs(30);
                let training = solve_training_in(&training_table, &lex, &view, deadline);
                assert_eq!(training.spread, Some(target), "seed {seed} training spread");
                assert!(training.pv_complete, "seed {seed} training PV");
                let mut replay = state(&lex, &view);
                for (action, score) in training.pv {
                    assert!(!replay.terminal);
                    replay.play(action, score, &mut Rng(0));
                }
                assert!(replay.terminal && replay.scores[0] - replay.scores[1] == target);
                let spread = solve_spread(&lex, &view, deadline, u64::MAX);
                assert_eq!(spread.spread, Some(target), "seed {seed} spread");
                assert!(spread.pv_complete, "seed {seed} line");
                let mut line = state(&lex, &view);
                for &(action, score) in &spread.pv {
                    assert!(!line.terminal, "seed {seed} line overruns settlement");
                    line.play(action, score, &mut Rng(0));
                }
                assert!(
                    line.terminal && line.scores[0] - line.scores[1] == target,
                    "seed {seed} line value"
                );
                let wdl = solve_wdl(&lex, &view, deadline, u64::MAX);
                assert_eq!(wdl.wdl, Some(target.cmp(&0)), "seed {seed} wdl");
                let shared = solve_wdl_threads(&lex, &view, deadline, u64::MAX, 2);
                assert_eq!(
                    shared.wdl,
                    Some(target.cmp(&0)),
                    "seed {seed} two-thread wdl"
                );
                assert_threads_agree(&lex, &view, target, seed);
                let old = super::super::solve(&lex, &view, deadline);
                assert!(old.solved && old.spread == target, "seed {seed} v1");
                // The certified best move keeps the certified outcome.
                for (best, outcome) in [(spread.best, Some(target)), (wdl.best, None)] {
                    let mut child = state(&lex, &view);
                    child.play(best.0, best.1, &mut Rng(0));
                    let after = if child.terminal {
                        child.scores[0] - child.scores[1]
                    } else {
                        let cur = child.scores[1] - child.scores[0];
                        -(cur + future(&child, &mut Memo::new()))
                    };
                    match outcome {
                        Some(v) => assert_eq!(after, v, "seed {seed} best spread"),
                        None => assert_eq!(after.cmp(&0), target.cmp(&0), "seed {seed} best wdl"),
                    }
                }
                // A one-node cap never certifies and still returns a legal move.
                let capped = solve_wdl(&lex, &view, deadline, 1);
                assert!(capped.exhausted || capped.wdl.is_some());
            }
            checked += 1;
        }
    }

    /// A side ahead waits with two tiles for a last one that has no square,
    /// searched with an open window: the exact spread is minimax's, whatever
    /// the score.
    #[test]
    #[ignore = "requires CRAB_KWG"]
    fn a_stuck_last_tile_leaves_the_exact_spread() {
        let lex = Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        for (board, rack, last) in [
            ("15/13T1/13R1/12JAM/13P1/5Q1ALP3E1/2YOGA1GIE3Z1/S4TOILED2ES/E1W3BOO1E3A/ANAgOGES2t3V/F1N1WO4I3I/ALIEN2VULNS2O/R1E7U1KIR/E1ROUX3FETID1/R3MUCH3ID2", "SRLT", 'Q'),
            ("1N5E4FIB/1O5R1CZARS1/1N4BE4I2/GLED2IT2UNCUT/1I4OH4o1E/1N4GI4T1A/1E5s1AYES1T/JATO3MIAOW1RE/1RADIOES2L1PAD/10KAIN1/9EYE1DO/9N2MIX/9U2AE1/9F2ER1/15", "NTAU", 'V'),
            ("M14/IF13/TA13/EX1C3W7/REVOKE1O7/1S1R1WUD7/3N3G4B2/OBEY3ENTREATY/4UNIS4N2/1ELITE4J1T2/2I7A1E2/COQUIS1FLAGON2/O1U1DIALERS1G2/E1O3VAT6/D1RIPRAP7", "UENE", 'V'),
            ("EJIDO10/1E13/1ZEDS10/VARA2AW7/1I1HARPISTs4/1L4ODA1T2V1/1SIN2GOX1O2E1/6EW2MOTEY/2C2FA3P2R1/2H2EN2KIN1Y1/2E2R3NEE3/2BLING2ORT3/2E6L1T3/1ACINI3L5/5FRUGS5", "NDTO", 'Q'),
        ] {
            let (mut cells, mut q, mut gap) = ([0; 225], 0, 0);
            for c in board.chars().chain(['/']) {
                if let Some(d) = c.to_digit(10) {
                    gap = gap * 10 + d as usize;
                    continue;
                }
                q += std::mem::take(&mut gap);
                if c != '/' {
                    cells[q] = c.to_ascii_uppercase() as u8 - 64 | if c.is_ascii_lowercase() { 128 } else { 0 };
                    q += 1;
                }
            }
            assert_eq!(q, 225);
            let mut held = [[0; 27]; 2];
            rack.bytes().for_each(|c| held[0][usize::from(c - 65)] += 1);
            held[1][last as usize - 65] = 1;
            let mut view = View { board: cells, rack: held[0], unseen: held[1], opponent_rack_size: 1, scores: [0, 0], scoreless: 0, last: None };
            let gain = future(&state(&lex, &view), &mut Memo::new());
            for lead in [-100, 0, 1, 2, 100] {
                view.scores = [300 + lead, 300];
                let s = solve_spread(&lex, &view, Instant::now() + Duration::from_secs(30), u64::MAX);
                assert_eq!(s.spread, Some(lead + gain), "{rack} against {last}, {lead} ahead");
            }
        }
    }
}
