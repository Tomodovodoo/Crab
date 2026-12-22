//! Anytime analysis of one position, for people and tools rather than for a
//! game clock. Nothing here is called from a game turn.
//!
//! A turn search drops candidates for good and stops. Here every candidate
//! stays live and the answer keeps improving. With tiles in the bag there are
//! levels of worlds, from six-ply static rollouts to whole games in which
//! both players search every reply and the endgame is proved. No level
//! replaces another: each move's value combines all of its worlds, weighted
//! by how noisy and how far from the truth each level is ([`evidence`]). The
//! next worlds go wherever a unit of work most lowers the expected loss of
//! playing the leader ([`sampled`]), so a clear choice settles on cheap
//! worlds and a close one is played out ever more carefully. With one to
//! four tiles in the bag the pre-endgame solver takes over ([`late`]), and
//! with none every root move's endgame is solved under a growing node cap.
//!
//! World `w` of a level is a pure function of the seed, the level and `w`,
//! and work is counted in moves and nodes, never timed: a fixed amount of it
//! gives the same values on any machine and thread count.
use super::{
    Candidate, View, count, endgame, points, pre_endgame, shortlist,
    plystats::{PlyStat, Summary},
};
use crate::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg},
    player::Rng,
};
use rayon::prelude::*;
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

mod evidence;
mod late;
mod playout;
mod sampled;
pub use sampled::SCOUT;

/// The champion's rollout: six plies, the root move included.
pub const MIDGAME_PLIES: usize = 6;

impl Settings<'_> {
    /// Whether the pre-endgame solver may take the position: a rollout depth
    /// or a level names the sampled analysis, and so does a rack read that
    /// can only be drawn from.
    fn solvable(&self) -> bool {
        self.plies.is_none() && self.max_level.is_none() && (self.sampler.is_none() || self.racks.is_some())
    }
}

/// How one level values a world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// Static replies for this many plies, the root move included, then the
    /// cutoff estimate.
    Plies(usize),
    /// The whole game. Until the bag empties both players answer with their
    /// best static move, or search their replies; then the result is proved
    /// within `cap` endgame nodes, or played out with static moves.
    Game { replies: Option<Inner>, cap: u64 },
}

/// How a player searches a reply inside a playout: its best `width` static
/// moves on `worlds` deals of the tiles it cannot see, once no more than
/// `bag` tiles are left in the bag. Before that it plays the static move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inner {
    pub width: usize,
    pub worlds: usize,
    pub bag: usize,
}

/// Whole games with searched replies, each level about five times the work of
/// the one before. On rollout endgames from bags 15 and 3 of search42 game 0
/// (48 each, 21 Dec) caps of 30, 1,000 and 10,000 nodes proved the result of
/// 52%, 64% and 80% in 1, 8 and 23 ms on average.
///
/// The replies of the three levels, against the static one, by six-ply values
/// of 1,500 worlds on 80 NWL23 turns (21 Dec), lose 1.68, 1.38 and 1.25 match
/// points in 100 against 2.87 at bags 8 to 14 and 0.95, 0.73 and 0.62 against
/// 0.99 at 15 to 30. At 31 and up static loses 0.30 and only the third level
/// is no worse (0.34, 0.34, 0.29), so the first two do not search there.
/// That run held the searches closer to static than they are now.
const SEARCHED: [Rule; 3] = [
    Rule::Game { replies: Some(Inner { width: 6, worlds: 8, bag: 30 }), cap: 3_000 },
    Rule::Game { replies: Some(Inner { width: 8, worlds: 32, bag: 30 }), cap: 30_000 },
    Rule::Game { replies: Some(Inner { width: 10, worlds: 128, bag: 100 }), cap: 300_000 },
];

/// The levels of a position, by tiles in the bag. Longer rollouts with
/// static replies are not among them: at bags 15 and up they did not choose
/// better, and what a long run has left to fix is the replies and the cutoff
/// estimate, not the length.
pub fn schedule(bag: usize) -> Vec<Rule> {
    let first = match bag {
        0 => return Vec::new(),
        1..=7 => Rule::Game { replies: None, cap: 0 },
        _ => Rule::Plies(MIDGAME_PLIES),
    };
    std::iter::once(first).chain(SEARCHED).collect()
}

/// Draws the opponent's rack for one world, or `None` for a uniform deal.
/// It sees only what the root mover may know.
/// Draws world `w`'s opponent rack from `rng`.
pub type RackSampler<'a> = dyn Fn(u64, &mut Rng) -> Option<crate::belief::snis::TracedLeave> + Sync + 'a;
pub struct Settings<'a> {
    /// Static top-N field when `moves` is empty.
    pub width: usize,
    /// Let a long run grow the static field past `width`.
    pub widen: bool,
    /// The user's candidate list, each a legal (action, score). Replaces the
    /// static field when not empty.
    pub moves: Vec<(Action, i32)>,
    /// Rows that keep getting worlds at every level and are always reported.
    pub multipv: usize,
    pub threads: usize,
    pub seed: u64,
    /// Time between progress reports.
    pub interval: Duration,
    /// The deepest level to use (`None`: all of them, or the first alone
    /// under `Limits::leader_worlds`).
    pub max_level: Option<usize>,
    /// Replies after the root move in every rollout (SIU's `depth`), at one
    /// level; `None` deepens by the bag's schedule.
    pub plies: Option<usize>,
    pub sampler: Option<&'a RackSampler<'a>>,
    /// What the opponent may hold at bags 1 to 7, a weight for every rack.
    /// It takes the place of `sampler` there.
    pub racks: Option<&'a crate::belief::late::RackWeights>,
    /// Keep each candidate's ply summaries on the final report
    /// (`Report::summary`), for `result` queries. Off for a game turn, which
    /// would only pay for the copy at its deadline.
    pub summaries: bool,
    /// Scores the sampler's leaves when its belief is weighted.
    pub weigher: Option<&'a crate::belief::snis::Weigher<'a>>,
}

impl Default for Settings<'_> {
    fn default() -> Self {
        Self {
            width: 64,
            widen: true,
            moves: Vec::new(),
            multipv: 5,
            threads: 4,
            seed: 1,
            interval: Duration::from_millis(400),
            max_level: None,
            plies: None,
            sampler: None,
            racks: None,
            summaries: false,
            weigher: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Tiles in the bag after a full opponent rack and more than seven of them.
    Midgame,
    /// One to seven tiles in the bag: at one to four every move against
    /// every rack the opponent can hold, above that playouts whose endgames
    /// are proved under a node cap.
    PreEndgame,
    /// Empty bag: each root move's endgame solved under a growing node cap.
    Endgame,
}

#[derive(Clone, Debug)]
pub struct Line {
    pub action: Action,
    pub score: i32,
    pub leave: Rack,
    /// Static score plus leave, the field's prior.
    pub equity: f32,
    /// Worlds at every level together.
    pub worlds: u64,
    /// Expected match points for the root mover, 0 to 1: the leader's value
    /// less this move's paired gap to it, from every level.
    pub win: f64,
    /// Standard error of `win`. It counts sampling noise, the finite read of
    /// the opponent's rack, and how far deeper levels may still move it.
    pub win_se: f64,
    /// The same for the paired gap to the leader (0 for the leader).
    pub gap_se: f64,
    /// Mean final or cutoff spread with leave values, root mover's view.
    pub spread: f64,
    /// Sampling error of `spread`.
    pub spread_se: f64,
    /// Endgames reached, and those whose win, draw or loss was proved.
    pub endgames: u64,
    pub proved: u64,
    /// The value is exact: an endgame solved, or at bags 1 to 4 every way
    /// the hidden tiles can lie.
    pub exact: bool,
    /// Empty bag: plies the deepest completed search of this move's endgame
    /// reached (the root move not counted).
    pub depth: usize,
    /// Empty bag: the solved line after this move.
    pub pv: Vec<(Action, i32)>,
    /// Sampled bag: what the rollouts did at each ply after this move, from
    /// ply 1 (the reply) to the last one any rollout reached.
    pub plies: Vec<PlyStat>,
}

#[derive(Clone, Debug)]
pub struct Report {
    pub phase: Phase,
    /// The deepest level the leader has worlds at.
    pub level: usize,
    /// Rollout plies of that level, or 0 when it plays whole games.
    pub plies: usize,
    /// Endgame node cap of that level (0: rollouts end before it).
    pub node_cap: u64,
    /// `lines[0]` is the current choice: it keeps its place until a rival
    /// leads it by one paired standard error, so equal moves do not trade
    /// places. The rest are ranked best first.
    pub lines: Vec<Line>,
    /// Rollouts or endgame solves done at all levels.
    pub work: u64,
    /// Endgame positions searched (empty bag), 0 elsewhere.
    pub nodes: u64,
    pub elapsed: Duration,
    /// The first line is proved the best of the lines, over every way the
    /// hidden tiles can lie: more time changes nothing.
    pub done: bool,
    /// The lines hold every legal move, so `done` proves the best move and
    /// not only the best of the field.
    pub complete_field: bool,
    /// Why the run ended, once it has.
    pub stop: Option<&'static str>,
    /// The worlds come from pinned rack-model splits whose mass was
    /// estimated or fell back (`PinnedRack::approximate`), not summed
    /// exactly. Set by the caller that dealt them.
    pub rack_approximate: bool,
    /// The rack model found no drawn rack that could have played the last
    /// move (`snis::IMPOSSIBLE_LAST_MOVE`): its worlds were the proposal's.
    pub belief_impossible: bool,
    /// The final report of a sampled run: each candidate's ply summaries,
    /// for `result` queries. `None` on progress reports, at an empty bag,
    /// and from searches that keep none.
    pub summary: Option<std::sync::Arc<Summary>>,
}

/// When to end. `stop` is polled between worlds and solves.
pub struct Limits<'a> {
    pub stop: &'a AtomicBool,
    pub until: Option<Instant>,
    /// End once the leader has run this many worlds, over every level used
    /// (SIU's `iterations`). Without `Settings::max_level` that is the first
    /// level alone: a request for a number of rollouts. Not for an empty
    /// bag, whose solves are not worlds: the caller refuses it there.
    pub leader_worlds: Option<u64>,
    /// End once every other move trails the leader by this many paired
    /// sampling errors (SIU's `stopcondition`). Not for an empty bag.
    pub threshold_z: Option<f64>,
}

impl Limits<'_> {
    fn reason(&self, leader: u64) -> Option<&'static str> {
        if self.stop.load(Ordering::Relaxed) {
            Some("stop")
        } else if self.until.is_some_and(|u| Instant::now() >= u) {
            Some("movetime")
        } else if self.leader_worlds.is_some_and(|n| leader >= n) {
            Some("worlds")
        } else {
            None
        }
    }
}

/// How long a search may wind down after a stop or the time limit before its
/// caller is answered without its last wave. On a free machine it needs a
/// millisecond or two. On a full one its threads can wait for a processor for
/// a second.
const GRACE: Duration = Duration::from_millis(10);

/// The thread beside a running search: it reports on the interval and
/// answers when the search is late.
struct Watch<'a> {
    limits: &'a Limits<'a>,
    interval: Duration,
    last: Instant,
    /// When the stop or the time limit was first seen.
    ended: Option<Instant>,
}

enum Wake<T> {
    /// The search sent something, or is over.
    Got(T),
    Over,
    /// A progress report is due.
    Report,
    /// The search should have ended, for this reason, and has not.
    Late(&'static str),
}

impl<'a> Watch<'a> {
    fn new(limits: &'a Limits<'a>, interval: Duration, start: Instant) -> Self {
        Self { limits, interval, last: start, ended: None }
    }

    /// Whether a progress report is due now.
    fn due(&mut self) -> bool {
        let due = self.last.elapsed() >= self.interval;
        if due {
            self.last = Instant::now();
        }
        due
    }

    fn wait<T>(&mut self, search: &std::sync::mpsc::Receiver<T>) -> Wake<T> {
        use std::sync::mpsc::RecvTimeoutError::{Disconnected, Timeout};
        loop {
            if let Some(reason) = self.limits.reason(0)
                && self.ended.get_or_insert_with(Instant::now).elapsed() >= GRACE
            {
                return Wake::Late(reason);
            }
            // Short waits, to see a stop.
            let due = self.interval.saturating_sub(self.last.elapsed());
            match search.recv_timeout(due.min(Duration::from_millis(2))) {
                Ok(x) => return Wake::Got(x),
                Err(Disconnected) => return Wake::Over,
                Err(Timeout) if self.due() => return Wake::Report,
                Err(Timeout) => {}
            }
        }
    }
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn leave_of(rack: &Rack, action: Action) -> Rack {
    let mut leave = *rack;
    for (n, used) in leave.iter_mut().zip(action.consumed()) {
        *n -= used;
    }
    leave
}

/// The field: the user's moves, or the static top `width` (with an empty
/// bag, ranked by the endgame leave term).
pub fn field(kwg: &Kwg, klv: &Klv, view: &View, settings: &Settings) -> Vec<Candidate> {
    if settings.moves.is_empty() {
        return shortlist(kwg, klv, view, settings.width.max(1));
    }
    let bag = count(&view.unseen) - view.opponent_rack_size;
    let opponent = (bag == 0).then_some(&view.unseen);
    let term = super::leave_term(klv, opponent);
    let placed = crate::movegen::tiles_left::by_played(bag);
    let left = |action| match action {
        Action::Place(_) => placed[count(&action.consumed())],
        _ => 0.,
    };
    settings
        .moves
        .iter()
        .map(|&(action, score)| Candidate {
            action,
            score,
            prior: score as f32 + left(action) + term(&leave_of(&view.rack, action)),
            samples: 0,
            mean: 0.,
        })
        .collect()
}

/// Analyse until `limits` end it, calling `report` about every
/// `settings.interval` and returning the final report.
pub fn analyze(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    settings: &Settings,
    limits: &Limits,
    mut report: impl FnMut(&Report),
) -> Report {
    let start = Instant::now();
    let (candidates, field_whole) = if settings.moves.is_empty() {
        // One more than asked: a list that comes back no longer than the
        // width holds every legal move, the width itself included.
        let wanted = settings.width.max(1);
        let mut all = shortlist(kwg, klv, view, wanted.saturating_add(1));
        let whole = all.len() <= wanted;
        all.truncate(wanted);
        (all, whole)
    } else {
        (field(kwg, klv, view, settings), false)
    };
    assert!(!candidates.is_empty(), "no legal move");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(settings.threads.max(1))
        .build()
        .expect("analysis workers");
    let bag = count(&view.unseen) - view.opponent_rack_size;
    // The static field holds every legal move when it came back shorter
    // than asked; a given list, when it names every legal move.
    let complete = if settings.moves.is_empty() {
        field_whole
    } else {
        let mut given: Vec<Action> = candidates.iter().map(|c| c.action).collect();
        given.sort_unstable_by_key(|a| format!("{a:?}"));
        given.dedup();
        given.len() >= shortlist(kwg, klv, view, usize::MAX >> 1).len()
    };
    let mut last = if bag == 0 {
        // The field of an empty bag never grows.
        let mut report = |r: &Report| report(&Report { complete_field: complete, ..r.clone() });
        let mut last = endgame_run(kwg, view, settings, limits, &candidates, &pool, start, &mut report);
        last.complete_field = complete;
        last
    } else if pre_endgame::BAGS.contains(&bag) && settings.solvable() && limits.leader_worlds.is_none() && limits.threshold_z.is_none() {
        // The solver ranks every legal move, whatever the static width.
        let every = settings.moves.is_empty();
        let field = if every { shortlist(kwg, klv, view, usize::MAX >> 1) } else { candidates };
        late::run(kwg, klv, view, settings, limits, &field, every || complete, start, &mut report)
    } else {
        sampled::run(kwg, klv, view, settings, limits, candidates, complete, &pool, start, &mut report)
    };
    // Callers answer on the report that names a reason; there is always one.
    if last.stop.is_none() {
        last.stop = Some("done");
        report(&last);
    }
    last
}

/// The node cap of an endgame's first round; each round raises it fourfold.
pub const FIRST_ENDGAME_CAP: u64 = 1_000;

/// Empty bag: solve each root move's child position, raising the node cap
/// fourfold a round, until every move is exact or the limits end it. Rounds
/// are bounded by nodes alone, so a fixed number of rounds gives the same
/// values on any machine; a solve cut short by `stop` or the time limit is
/// dropped, and a line keeps its deepest completed search.
#[allow(clippy::too_many_arguments)]
fn endgame_run(
    kwg: &Kwg,
    view: &View,
    settings: &Settings,
    limits: &Limits,
    candidates: &[Candidate],
    workers: &rayon::ThreadPool,
    start: Instant,
    report: &mut impl FnMut(&Report),
) -> Report {
    let mut lines: Vec<Line> = candidates
        .iter()
        .map(|c| Line {
            action: c.action,
            score: c.score,
            leave: leave_of(&view.rack, c.action),
            equity: c.prior,
            worlds: 0,
            // Unvalued until a round solves it: the static fallback.
            win: 0.5,
            win_se: 0.,
            gap_se: 0.,
            spread: f64::from(view.scores[0] - view.scores[1]) + f64::from(c.prior),
            spread_se: 0.,
            endgames: 0,
            proved: 0,
            exact: false,
            depth: 0,
            pv: Vec::new(),
            plies: Vec::new(),
        })
        .collect();
    let mut cap = FIRST_ENDGAME_CAP;
    // The cap of the last round every line finished, and rounds finished.
    let mut done_cap = 0u64;
    let mut rounds = 0usize;
    let mut work = 0u64;
    let mut watch = Watch::new(limits, settings.interval, start);
    let mut nodes = 0u64;
    let finish = |lines: &[Line], rounds: usize, done_cap: u64, work: u64, nodes: u64, stop: Option<&'static str>| {
        let mut lines = lines.to_vec();
        // Valued lines first; a line no round has valued yet keeps its
        // static order below them, never mixed with solved spreads.
        lines.sort_by(|a, b| {
            (b.worlds > 0)
                .cmp(&(a.worlds > 0))
                .then(if a.worlds > 0 { b.spread.total_cmp(&a.spread) } else { std::cmp::Ordering::Equal })
                .then(b.equity.total_cmp(&a.equity))
        });
        let done = lines.iter().all(|l| l.exact);
        Report {
            phase: Phase::Endgame,
            level: rounds,
            plies: lines.iter().map(|l| l.depth).max().unwrap_or(0),
            node_cap: done_cap,
            lines,
            work,
            nodes,
            elapsed: start.elapsed(),
            done,
            complete_field: false,
            stop: if done && stop.is_none() { Some("exact") } else { stop },
            rack_approximate: false,
            belief_impossible: false,
            summary: None,
        }
    };
    loop {
        if let Some(reason) = limits.reason(0) {
            let r = finish(&lines, rounds, done_cap, work, nodes, Some(reason));
            report(&r);
            return r;
        }
        if lines.iter().all(|l| l.exact) {
            let r = finish(&lines, rounds, done_cap, work, nodes, None);
            report(&r);
            return r;
        }
        if settings.max_level.is_some_and(|m| rounds > m) {
            let r = finish(&lines, rounds, done_cap, work, nodes, Some("depth"));
            report(&r);
            return r;
        }
        let deadline = limits.until.unwrap_or_else(|| Instant::now() + Duration::from_secs(365 * 86_400));
        let snapshot = &lines;
        let mut answered = None;
        let run_round = || workers.install(|| snapshot
            .par_iter()
            .map(|l| {
                if l.exact || limits.stop.load(Ordering::Relaxed) || Instant::now() >= deadline {
                    return None;
                }
                Some(child_value(kwg, view, l.action, l.score, deadline, cap, limits.stop))
            })
            .collect::<Vec<Option<(f64, bool, Vec<(Action, i32)>, u64, usize)>>>());
        // As in the sampled run: the last completed round is reported on the
        // interval while this one runs.
        let solved = std::thread::scope(|scope| {
            let (done, finished) = std::sync::mpsc::channel::<()>();
            let round = scope.spawn(move || {
                let r = run_round();
                let _ = done.send(());
                r
            });
            loop {
                match watch.wait(&finished) {
                    Wake::Got(()) | Wake::Over => break,
                    Wake::Report => {
                        let mut r = finish(snapshot, rounds, done_cap, work, nodes, None);
                        r.stop = None;
                        report(&r);
                    }
                    // A time limit in the first round waits for its values.
                    Wake::Late(reason) => {
                        if work > 0 || reason == "stop" {
                            let r = finish(snapshot, rounds, done_cap, work, nodes, Some(reason));
                            report(&r);
                            answered = Some(r);
                        }
                        let _ = finished.recv();
                        break;
                    }
                }
            }
            round.join().unwrap_or_else(|p| std::panic::resume_unwind(p))
        });
        if let Some(r) = answered {
            return r;
        }
        // Solves running when the stop or the time limit came may have been
        // cut short by it rather than by the cap: only exact ones count.
        let interrupted = limits.stop.load(Ordering::Relaxed) || Instant::now() >= deadline;
        let mut finished = true;
        for (l, s) in lines.iter_mut().zip(solved) {
            if l.exact {
                continue;
            }
            let Some((spread, exact, pv, searched, depth)) = s else {
                finished = false;
                continue;
            };
            nodes += searched;
            if interrupted && !exact {
                finished = false;
                continue;
            }
            work += 1;
            // A search that finished no ply has no value; a shallower one
            // than this line already has adds nothing.
            if !exact && (depth == 0 || depth < l.depth) {
                continue;
            }
            l.spread = spread;
            l.exact = exact;
            l.depth = depth;
            l.win = if spread > 0. { 1. } else if spread < 0. { 0. } else { 0.5 };
            l.endgames = 1;
            l.proved = u64::from(exact);
            l.worlds = 1;
            l.pv = pv;
        }
        if finished {
            done_cap = cap;
            rounds += 1;
            cap = cap.saturating_mul(4);
        }
        if watch.due() {
            // A progress report never names a stop: only the final one does.
            let mut r = finish(&lines, rounds, done_cap, work, nodes, None);
            r.stop = None;
            report(&r);
        }
    }
}

/// Final spread for the root mover after `action`, whether it is exact, and
/// the solved reply line.
fn child_value(
    kwg: &Kwg,
    view: &View,
    action: Action,
    score: i32,
    deadline: Instant,
    cap: u64,
    stop: &AtomicBool,
) -> (f64, bool, Vec<(Action, i32)>, u64, usize) {
    let leave = leave_of(&view.rack, action);
    let mut board = view.board;
    if let Action::Place(slots) = action {
        board = crate::lanes::apply_place(&board, &slots);
    }
    let mine = view.scores[0] + score;
    let theirs = view.scores[1];
    if count(&leave) == 0 {
        let held = points(&view.unseen);
        return (f64::from(mine + held - (theirs - held)), true, Vec::new(), 0, 0);
    }
    let scoreless = if score == 0 { view.scoreless + 1 } else { 0 };
    if scoreless >= 6 {
        return (
            f64::from((mine - points(&leave)) - (theirs - points(&view.unseen))),
            true,
            Vec::new(),
            0,
            0,
        );
    }
    let child = View {
        board,
        rack: view.unseen,
        unseen: leave,
        opponent_rack_size: count(&leave),
        scores: [theirs, mine],
        scoreless,
        last: None,
    };
    let solved = endgame::solve_capped_cancellable(kwg, &child, deadline, cap, stop);
    (f64::from(-solved.spread), solved.solved, solved.pv, solved.nodes, solved.depth)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn a_starved_search_does_not_hold_the_answer() {
        let (send, search) = std::sync::mpsc::channel::<()>();
        let stop = AtomicBool::new(false);
        let limits = Limits { stop: &stop, until: None, leader_worlds: None, threshold_z: None };
        let mut watch = Watch::new(&limits, Duration::from_millis(5), Instant::now());
        assert!(matches!(watch.wait(&search), Wake::Report));
        // The search never answers the stop: the wait ends without it.
        stop.store(true, Ordering::Relaxed);
        assert!(matches!(watch.wait(&search), Wake::Late("stop") | Wake::Report));
        while matches!(watch.wait(&search), Wake::Report) {}
        assert!(matches!(watch.wait(&search), Wake::Late("stop")));
        // One that ends in time is heard.
        stop.store(false, Ordering::Relaxed);
        send.send(()).unwrap();
        assert!(matches!(Watch::new(&limits, Duration::from_secs(60), Instant::now()).wait(&search), Wake::Got(())));
        let limits = Limits { until: Some(Instant::now()), ..limits };
        assert!(matches!(Watch::new(&limits, Duration::from_secs(60), Instant::now()).wait(&search), Wake::Late("movetime")));
    }

    pub(super) fn data() -> Option<(Kwg, Klv)> {
        let kwg = std::env::var("CRAB_KWG").ok()?;
        let klv = std::env::var("CRAB_KLV").ok()?;
        Some((
            Kwg::from_bytes(&std::fs::read(kwg).ok()?).ok()?,
            Klv::from_bytes(&std::fs::read(klv).ok()?).ok()?,
        ))
    }

    /// The search42 game 0 position before turn 7 (bag 56), from the CGP.
    pub(super) fn midgame() -> View {
        view_of("15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/2INJERA2NO3/2TOONS3DE3/15/15/15", "AENRTVY", [63, 156])
    }

    /// Board rows and the mover's rack, the opponent holding the rest.
    fn view_of(rows: &str, tiles: &str, scores: [i32; 2]) -> View {
        let mut board = [0u8; 225];
        for (r, row) in rows.split('/').enumerate() {
            let (mut c, mut gap) = (0, 0);
            for b in row.bytes() {
                if b.is_ascii_digit() {
                    gap = gap * 10 + usize::from(b - b'0');
                    continue;
                }
                c += std::mem::take(&mut gap);
                board[r * 15 + c] = if b.is_ascii_uppercase() { b - b'A' + 1 } else { (b - b'a' + 1) | 0x80 };
                c += 1;
            }
        }
        let mut rack = [0u8; 27];
        for b in tiles.bytes() {
            rack[if b == b'?' { 26 } else { usize::from(b - b'A') }] += 1;
        }
        let mut unseen = crate::referee::DISTRIBUTION;
        for &t in board.iter().filter(|&&t| t != 0) {
            unseen[if t & 0x80 != 0 { 26 } else { usize::from(t) - 1 }] -= 1;
        }
        for (u, r) in unseen.iter_mut().zip(rack) {
            *u -= r;
        }
        let opponent_rack_size = count(&unseen).min(7);
        View { board, rack, unseen, opponent_rack_size, scores, scoreless: 0, last: None }
    }

    /// search42 game 0 before turn 18: bag 15.
    pub(super) fn b15() -> View {
        view_of("15/9CHINTZ/9R5/9I1G3/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q3R1A2/2V2YIN2U1UH1/F1INJERA2NORIA/A1TOONS3DEETS/D1A9I1K/GULL10O/E13I", "CEEEIRY", [273, 233])
    }

    /// search42 game 0 before turn 23: the bag is empty.
    fn endgame_view() -> View {
        view_of("5PLEWS4C/9CHINTZ/3WEBBIER4A/9I1G2R/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E13I", "DELNORS", [327, 362])
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_depth_limited_endgame_ends_with_a_reason_and_the_cap_it_finished() {
        let Some((kwg, klv)) = data() else { return };
        let stop = AtomicBool::new(false);
        let settings = Settings { width: usize::MAX, max_level: Some(0), threads: 2, ..Settings::default() };
        let limits = Limits { stop: &stop, until: None, leader_worlds: None, threshold_z: None };
        let mut last = None;
        let r = analyze(&kwg, &klv, &endgame_view(), &settings, &limits, |r| last = Some(r.stop));
        assert_eq!(last, Some(r.stop));
        assert!(matches!(r.stop, Some("depth" | "exact")), "{:?}", r.stop);
        assert_eq!((r.level, r.node_cap), (1, FIRST_ENDGAME_CAP));
        assert!(r.complete_field);
        assert!(r.lines.len() > 64, "every legal move: {}", r.lines.len());
        // Valued lines come before unvalued ones.
        let first_unvalued = r.lines.iter().position(|l| l.worlds == 0).unwrap_or(r.lines.len());
        assert!(r.lines[first_unvalued..].iter().all(|l| l.worlds == 0));
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn iterations_are_a_hard_limit_and_plies_are_real() {
        let Some((kwg, klv)) = data() else { return };
        let stop = AtomicBool::new(false);
        let view = midgame();
        for n in [1u64, 5, 100] {
            let settings = Settings { width: 8, threads: 2, ..Settings::default() };
            let limits = Limits { stop: &stop, until: None, leader_worlds: Some(n), threshold_z: None };
            let r = analyze(&kwg, &klv, &view, &settings, &limits, |_| {});
            assert_eq!(r.stop, Some("worlds"));
            assert_eq!(r.lines[0].worlds, n);
            assert!(r.lines.iter().all(|l| l.worlds <= n));
        }
        let settings = Settings { width: 8, threads: 2, plies: Some(2), ..Settings::default() };
        let limits = Limits { stop: &stop, until: None, leader_worlds: Some(32), threshold_z: None };
        let r = analyze(&kwg, &klv, &view, &settings, &limits, |_| {});
        assert_eq!(r.plies, 3, "two replies after the root move");
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_width_equal_to_the_legal_count_is_a_complete_field() {
        // Width 12 with exactly 12 legal moves.
        let Some((kwg, klv)) = data() else { return };
        let view = endgame_view();
        let legal = shortlist(&kwg, &klv, &view, usize::MAX >> 1).len();
        let stop = AtomicBool::new(false);
        let limits = Limits { stop: &stop, until: None, leader_worlds: None, threshold_z: None };
        for (width, whole) in [(legal - 1, false), (legal, true), (legal + 1, true)] {
            let settings = Settings { width, max_level: Some(0), threads: 2, ..Settings::default() };
            let r = analyze(&kwg, &klv, &view, &settings, &limits, |_| {});
            assert_eq!(r.lines.len(), width.min(legal));
            assert_eq!(r.complete_field, whole, "width {width} of {legal}");
        }
    }

    /// speed-match-20261215 chunk2 pair-028 leg 1 before turn 21: bag 1.
    /// `late_judge` puts N7 IPCAT at 7/8 and no other move above it.
    fn pre_endgame() -> View {
        view_of("15/15/2v12/1ZEK4LOCULI1/2I7O4/2N4RADIANT1/2I3MY2N4/1BE2QUAG1v4/GOR1AIM2HE4/OP4UT1ASH3/G2B3O1ETA3/OF1I3F1N1U3/SANDIEST3L3/1V1D1WOST2EEL1/VERY6ERROR", "AACIPTW", [347, 340])
    }

    /// At bags 1 to 4 the solver ranks every legal move and the run ends
    /// itself with a proof.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_pre_endgame_ends_in_a_proof_over_every_legal_move() {
        let Some((kwg, klv)) = data() else { return };
        let stop = AtomicBool::new(false);
        let limits = Limits { stop: &stop, until: None, leader_worlds: None, threshold_z: None };
        let view = pre_endgame();
        let mut reports = Vec::new();
        let settings = Settings { threads: 6, interval: Duration::from_millis(50), ..Settings::default() };
        let r = analyze(&kwg, &klv, &view, &settings, &limits, |r| reports.push((r.stop, r.done)));
        assert_eq!((r.phase, r.stop, r.done, r.complete_field), (Phase::PreEndgame, Some("exact"), true, true));
        assert_eq!(r.lines.len(), shortlist(&kwg, &klv, &view, usize::MAX >> 1).len());
        assert_eq!((r.lines[0].win, r.lines[0].score), (0.875, 12));
        assert!(reports.iter().rev().skip(1).all(|r| *r == (None, false)) && reports.last() == Some(&(Some("exact"), true)));
        // Errors never exceed what is proved.
        assert!(r.lines.iter().all(|l| l.proved <= l.endgames && !(l.exact && l.win_se > 0.)));
        // A level or a number of rollouts names the sampled analysis.
        let settings = Settings { max_level: Some(0), ..settings };
        let limits = Limits { leader_worlds: Some(64), ..limits };
        let r = analyze(&kwg, &klv, &view, &settings, &limits, |_| {});
        assert_eq!((r.stop, r.lines[0].worlds), (Some("worlds"), 64));
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn an_unvalued_move_shows_its_static_fallback_and_progress_keeps_time() {
        let Some((kwg, klv)) = data() else { return };
        let stopped = AtomicBool::new(true);
        let now = |v: &View| f64::from(v.scores[0] - v.scores[1]);
        for view in [midgame(), endgame_view()] {
            let settings = Settings { width: 8, threads: 2, ..Settings::default() };
            let limits = Limits { stop: &stopped, until: None, leader_worlds: None, threshold_z: None };
            let r = analyze(&kwg, &klv, &view, &settings, &limits, |_| {});
            assert_eq!(r.stop, Some("stop"));
            for l in &r.lines {
                assert_eq!(l.worlds, 0);
                assert_eq!((l.win, l.spread - now(&view)), (0.5, f64::from(l.equity)), "{l:?}");
            }
        }
        // Rounds of a large endgame outlast the interval; reports still
        // come on it.
        let stop = AtomicBool::new(false);
        let settings = Settings { width: usize::MAX, threads: 2, interval: Duration::from_millis(50), ..Settings::default() };
        let start = Instant::now();
        let limits = Limits { stop: &stop, until: Some(start + Duration::from_millis(1500)), leader_worlds: None, threshold_z: None };
        let mut at = vec![Duration::ZERO];
        analyze(&kwg, &klv, &endgame_view(), &settings, &limits, |_| at.push(start.elapsed()));
        let gap = at.windows(2).map(|w| w[1] - w[0]).max().unwrap();
        let gate = std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1");
        assert!(gap < Duration::from_millis(if gate { 400 } else { 5_000 }), "largest gap between reports {gap:?} over {} reports", at.len());
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn the_first_worlds_are_reported_at_once() {
        let Some((kwg, klv)) = data() else { return };
        let stop = AtomicBool::new(false);
        let settings = Settings { threads: 2, interval: Duration::from_secs(3600), ..Settings::default() };
        let limits = Limits { stop: &stop, until: None, leader_worlds: Some(64), threshold_z: None };
        let mut worlds = Vec::new();
        analyze(&kwg, &klv, &midgame(), &settings, &limits, |r| worlds.push(r.lines[0].worlds));
        assert!(worlds.len() == 2 && (1..=16).contains(&worlds[0]) && worlds[1] >= 64, "{worlds:?}");
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn worlds_and_values_do_not_depend_on_threads_and_no_move_starves() {
        let Some((kwg, klv)) = data() else { return };
        let view = midgame();
        let stop = AtomicBool::new(false);
        let run = |threads| {
            let settings = Settings { threads, width: 16, interval: Duration::from_secs(3600), ..Settings::default() };
            let limits = Limits { stop: &stop, until: None, leader_worlds: Some(2048), threshold_z: None };
            analyze(&kwg, &klv, &view, &settings, &limits, |_| {})
        };
        let (a, b) = (run(1), run(6));
        assert_eq!(a.lines.len(), 16);
        for (x, y) in a.lines.iter().zip(&b.lines) {
            assert_eq!((x.action, x.worlds), (y.action, y.worlds));
            assert_eq!(x.win.to_bits(), y.win.to_bits());
        }
        // Every move keeps getting worlds: at least a thirty-second of the leader's.
        let lead = a.lines[0].worlds;
        assert!(a.lines.iter().all(|l| l.worlds * 32 >= lead), "{:?}", a.lines.iter().map(|l| l.worlds).collect::<Vec<_>>());
    }
}
