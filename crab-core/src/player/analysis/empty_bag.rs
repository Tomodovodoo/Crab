//! The analysis of an empty bag: every root move gets its exact final spread,
//! what a person looks at first coming first.
//!
//! A quick round gives each move a first value. Then the root itself is
//! solved, on all threads: who wins, then the exact spread and its line. That
//! proves the best move, and that no other is better. The others follow, the
//! likeliest first, in rounds under a growing node cap, until each is exact.
//! One table serves it all. Where the root takes long its solve and the
//! rounds take turns.
//!
//! With `Settings::max_level` there are rounds alone, each solve on one
//! thread with a table of its own and its nodes counted, so that a number of
//! rounds gives the same values on every machine.
use super::*;
use crate::player::{endgame::v2, published};
use std::cmp::Ordering as Order;

/// The node cap of the first round where rounds are counted; each round
/// raises it fourfold.
pub const FIRST_ENDGAME_CAP: u64 = 1_000;
/// That of the quick first round, and of the first one after the root.
const QUICK: u64 = 256;
const ROUND: u64 = 4_096;
/// The moves that get more in a round, and how much more.
const FIRST_FEW: usize = 8;
const MORE: u64 = 16;
/// The root's first turn, where it alternates with the rounds. Each is twice
/// the last one.
const TURN: Duration = Duration::from_secs(2);
/// Buckets of the table that all share, and of one for a counted solve.
const SHARED: usize = 1 << 20;
const OWN: usize = 1 << 14;

/// What a solve found of a move, from the root mover's side.
#[derive(Clone, Debug, Default)]
struct Found {
    /// The final spread; exact, or what the deepest completed search says.
    spread: Option<i32>,
    exact: bool,
    /// The proved result.
    won: Option<Order>,
    depth: usize,
    pv: Vec<(Action, i32)>,
    nodes: u64,
}

/// What comes back from the solver threads.
enum News {
    /// A solve of the move at this place is over. False: the end cut it.
    Move(usize, Found, bool),
    /// So is a solve of the root: its best move, and what is known of it.
    Root((Action, i32), Found),
    /// Every move had its solve under this cap.
    Round(u64),
}

/// What is proved of all moves together.
#[derive(Clone, Copy, Default)]
struct Proved {
    /// The place of the best move, once its exact spread is known.
    best: Option<usize>,
    /// No move ends with more than this.
    most: Option<i32>,
}

/// The lines as they stand, and all that a report says of them.
struct Table {
    lines: Vec<Line>,
    proved: Proved,
    start: Instant,
    complete: bool,
    /// Rounds finished, and the cap of the last one.
    rounds: usize,
    cap: u64,
    work: u64,
    nodes: u64,
}

impl Table {
    /// Valued lines first; one that nothing has valued yet keeps its static
    /// order below them, never mixed with solved spreads. A proved win comes
    /// before every estimate, however high. Of equal spreads the exact ones
    /// come first, the best move among them, then one whose result is proved.
    /// Exact and equal is equally good: then the static order stands, not
    /// which of them the root's threads happened to prove, so that every run
    /// shows the same move.
    fn ahead(a: &Line, b: &Line) -> Order {
        let wins = |l: &Line| l.worlds > 0 && l.proved > 0 && l.win > 0.5;
        (b.worlds > 0)
            .cmp(&(a.worlds > 0))
            .then(wins(b).cmp(&wins(a)))
            .then(if a.worlds > 0 { b.spread.total_cmp(&a.spread) } else { Order::Equal })
            .then(b.exact.cmp(&a.exact))
            .then(if a.worlds > 0 { b.proved.cmp(&a.proved) } else { Order::Equal })
            .then(b.equity.total_cmp(&a.equity))
    }

    /// Takes in what was found of a move. A search that finished no ply has
    /// no value; a shallower one than the line has adds nothing.
    fn take(&mut self, i: usize, found: Found) {
        let l = &mut self.lines[i];
        if l.exact {
            return;
        }
        if let Some(won) = found.won {
            l.win = chance(won);
            l.proved = 1;
        }
        if let Some(spread) = found.spread
            && (found.exact || found.depth > 0 && found.depth >= l.depth)
        {
            l.spread = f64::from(spread);
            (l.exact, l.depth, l.pv) = (found.exact, found.depth, found.pv);
            (l.worlds, l.endgames) = (1, 1);
        }
        self.settle(i);
    }

    /// Keeps what a line shows within what is proved.
    fn settle(&mut self, i: usize) {
        let (most, best) = (self.proved.most, self.proved.best);
        let l = &mut self.lines[i];
        l.no_better = best.is_some() && !l.exact;
        if l.worlds == 0 || l.exact {
            return;
        }
        if let Some(most) = most {
            l.spread = l.spread.min(f64::from(most));
        }
        if l.proved > 0 {
            // The estimate stays on the proved side.
            l.spread = if l.win > 0.5 { l.spread.max(1.) } else if l.win < 0.5 { l.spread.min(-1.) } else { 0. };
        } else {
            l.win = chance(l.spread.total_cmp(&0.));
        }
    }

    /// Takes in what was found of the root.
    fn root(&mut self, best: (Action, i32), found: Found) {
        let Some(i) = self.lines.iter().position(|l| l.action == best.0) else {
            debug_assert!(false, "the root's best move is not in the field");
            return;
        };
        if let Some(won) = found.won {
            self.proved.most = match won {
                Order::Greater => self.proved.most,
                Order::Equal => Some(0),
                Order::Less => Some(-1),
            };
            if won == Order::Less {
                // Then every move loses.
                for l in self.lines.iter_mut().filter(|l| l.worlds > 0) {
                    (l.win, l.proved) = (0., 1);
                }
            }
        }
        if found.exact {
            self.proved = Proved { best: Some(i), most: found.spread };
        }
        self.take(i, found);
        (0..self.lines.len()).for_each(|i| self.settle(i));
    }

    fn done(&self) -> bool {
        self.lines.iter().all(|l| l.exact)
    }

    fn report(&self, stop: Option<&'static str>) -> Report {
        let mut lines = self.lines.clone();
        lines.sort_by(Self::ahead);
        // Who wins is proved before by how much.
        for l in &mut lines {
            if l.worlds == 0 {
                // Its win and spread are placeholders: a proof waits for the
                // spread to go with it.
                (l.win, l.proved) = (0.5, 0);
            }
            (l.win_exact, l.spread_exact) = (l.exact || l.proved > 0, l.exact);
        }
        Report {
            phase: Phase::Endgame,
            level: self.rounds,
            plies: lines.iter().map(|l| l.depth).max().unwrap_or(0),
            node_cap: self.cap,
            reach: Reach { moves: lines.iter().filter(|l| l.worlds > 0).count(), plies: usize::MAX, ..Reach::default() },
            lines,
            work: self.work,
            nodes: self.nodes,
            elapsed: self.start.elapsed(),
            done: self.done(),
            complete_field: self.complete,
            stop,
            rack_approximate: false,
            belief_impossible: false,
            summary: None,
        }
    }
}

fn chance(won: Order) -> f64 {
    match won {
        Order::Less => 0.,
        Order::Equal => 0.5,
        Order::Greater => 1.,
    }
}

/// The solver threads' side: the root and its moves.
struct Work<'a> {
    kwg: &'a Kwg,
    view: &'a View,
    moves: Vec<(Action, i32)>,
    /// Whether they are all the legal moves.
    complete: bool,
    deadline: Instant,
    stop: &'a AtomicBool,
    workers: &'a rayon::ThreadPool,
    /// Threads that may work on one position together.
    threads: usize,
    /// Rounds to do, each solve by itself. `None`: until all is exact.
    counted: Option<usize>,
    /// Whether the best move is all that is wanted.
    best_only: bool,
    /// Takes the root's leader while it is being solved.
    board: std::sync::Arc<published::Board>,
}

type Tell = std::sync::mpsc::Sender<News>;

impl Work<'_> {
    fn over(&self) -> bool {
        self.stop.load(Ordering::Relaxed) || Instant::now() >= self.deadline
    }

    /// Where a move ends the game, what it is worth, else the position it
    /// leaves the other side.
    fn after(&self, (action, score): (Action, i32)) -> Result<View, i32> {
        let view = self.view;
        let leave = leave_of(&view.rack, action);
        let (mine, theirs) = (view.scores[0] + score, view.scores[1]);
        if count(&leave) == 0 {
            return Err(mine - theirs + 2 * points(&view.unseen));
        }
        let scoreless = if score == 0 { view.scoreless + 1 } else { 0 };
        if scoreless >= 6 {
            return Err((mine - points(&leave)) - (theirs - points(&view.unseen)));
        }
        let board = match action {
            Action::Place(slots) => crate::lanes::apply_place(&view.board, &slots),
            _ => view.board,
        };
        Ok(View { board, rack: view.unseen, unseen: leave, opponent_rack_size: count(&leave), scores: [theirs, mine], scoreless, last: None })
    }

    fn solve(&self, table: &v2::Table, view: &View, until: Instant, cap: u64, threads: usize, spread: bool) -> v2::Solution {
        v2::solve_stop_in(table, self.kwg, view, until, cap, threads, spread, self.stop)
    }

    /// Solves the position after a move under `cap` nodes for each thread;
    /// who wins comes first where `won` does not know it.
    fn look(&self, table: Option<&v2::Table>, i: usize, cap: u64, threads: usize, won: bool) -> Found {
        let child = match self.after(self.moves[i]) {
            Ok(child) => child,
            Err(spread) => return Found { spread: Some(spread), exact: true, won: Some(spread.cmp(&0)), ..Found::default() },
        };
        let own;
        let shared = match table {
            Some(table) => table,
            None => {
                own = v2::Table::new(OWN);
                &own
            }
        };
        let mut found = Found::default();
        if !won {
            let w = self.solve(shared, &child, self.deadline, cap / 4, threads, false);
            (found.won, found.nodes) = (w.wdl.map(Order::reverse), w.nodes);
            if w.depth > 0 {
                (found.spread, found.depth, found.pv) = (Some(-w.estimate), w.depth, w.pv);
            }
        }
        let mut s = self.solve(shared, &child, self.deadline, cap, threads, true);
        if s.spread.is_some() && !s.pv_complete && table.is_some() && !self.over() {
            // The nodes ran out while its line was written down. All is in
            // the table.
            let again = self.solve(shared, &child, self.deadline, u64::MAX, 1, true);
            s = v2::Solution { nodes: s.nodes + again.nodes, ..if again.spread.is_some() { again } else { s } };
        }
        let nodes = found.nodes + s.nodes;
        found.improve(s, true);
        Found { nodes, ..found }
    }

    /// One solve for every move in `open`, in that order.
    fn round(&self, table: Option<&v2::Table>, open: &[usize], cap: u64, known: &mut [Found], quick: bool, tell: &Tell) {
        let next = AtomicUsize::new(0);
        let threads = if self.counted.is_some() { 1 } else { (self.threads / open.len().max(1)).max(1) };
        let state = &*known;
        let found: Vec<(usize, Found)> = self.workers.install(|| {
            (0..open.len()).into_par_iter().with_max_len(1).map_with(tell.clone(), |tell, _| {
                let place = next.fetch_add(1, Ordering::Relaxed);
                let i = open[place];
                if self.over() {
                    return None;
                }
                let few = self.counted.is_none() && !quick && place < FIRST_FEW;
                let won = quick || self.counted.is_some() || state[i].won.is_some();
                let found = self.look(table, i, if few { cap.saturating_mul(MORE) } else { cap }, threads, won);
                // Where rounds are counted only a proof counts once the end
                // may have cut a solve short.
                let whole = self.counted.is_none() || found.exact || !self.over();
                _ = tell.send(News::Move(i, found.clone(), whole));
                whole.then_some((i, found))
            }).flatten().collect()
        });
        let whole = found.len() == open.len();
        for (i, found) in found {
            known[i].take(found);
        }
        if whole {
            _ = tell.send(News::Round(cap));
        }
    }

    /// Solves the root until `until`, on all threads. True once its best move
    /// and exact spread are known.
    fn root(&self, table: &v2::Table, until: Instant, known: &mut [Found], won: &mut Option<Order>, tell: &Tell) -> bool {
        let send = |mut s: v2::Solution, known: &mut [Found]| {
            let best = s.best;
            // Without its line the move behind an exact spread is not sure.
            s.spread = s.spread.filter(|_| s.pv_complete);
            let mut found = Found { nodes: s.nodes, ..Found::default() };
            found.improve(s, false);
            // The line starts with the move itself.
            if found.pv.first() == Some(&best) {
                found.pv.remove(0);
            } else {
                found.pv.clear();
            }
            found.depth = found.depth.saturating_sub(1);
            if let Some(i) = self.moves.iter().position(|m| m.0 == best.0) {
                known[i].take(found.clone());
            }
            let exact = found.exact;
            _ = tell.send(News::Root(best, found));
            exact
        };
        if won.is_none() {
            let mut s = self.solve(table, self.view, until, u64::MAX, self.threads, false);
            *won = s.wdl;
            if !(s.spread.is_some() && s.pv_complete) {
                // The estimate may be of another move than the one that wins.
                s.depth = 0;
            }
            if won.is_some() && send(s, known) {
                return true;
            }
            if Instant::now() >= until || self.over() {
                return false;
            }
        }
        let mut s = self.solve(table, self.view, until, u64::MAX, self.threads, true);
        s.wdl = s.wdl.filter(|_| s.pv_complete);
        (s.pv_complete || s.pv.first() == Some(&s.best)) && send(s, known)
    }

    fn run(&self, tell: Tell) {
        let mut known = vec![Found::default(); self.moves.len()];
        // Before anything is known the static order stands.
        let open = |known: &[Found]| {
            let mut open: Vec<usize> = (0..known.len()).filter(|&i| !known[i].exact).collect();
            open.sort_by_key(|&i| std::cmp::Reverse(known[i].spread.map_or((false, 0), |x| (true, x))));
            open
        };
        if let Some(rounds) = self.counted {
            let mut cap = FIRST_ENDGAME_CAP;
            for _ in 0..rounds {
                let open = open(&known);
                if open.is_empty() || self.over() {
                    return;
                }
                self.round(None, &open, cap, &mut known, false, &tell);
                cap = cap.saturating_mul(4);
            }
            return;
        }
        let table = v2::Table::new(SHARED);
        self.round(Some(&table), &open(&known), QUICK, &mut known, true, &tell);
        let (mut solved, mut won, mut turn, mut cap) = (!self.complete, None, TURN, ROUND);
        while !self.over() {
            if !solved {
                let until = self.deadline.min(Instant::now() + turn);
                solved = self.workers.install(|| published::with(&self.board, || self.root(&table, until, &mut known, &mut won, &tell)));
                turn = turn.saturating_mul(2);
                if solved && self.best_only {
                    return;
                }
            }
            let open = open(&known);
            if open.is_empty() {
                return;
            }
            self.round(Some(&table), &open, cap, &mut known, false, &tell);
            cap = cap.saturating_mul(4);
        }
    }
}

impl Found {
    /// Takes in what a search of the root, or of the position after a move
    /// (`theirs`), says of the spread.
    fn improve(&mut self, s: v2::Solution, theirs: bool) {
        let turned = |x: i32| if theirs { -x } else { x };
        if let Some(won) = s.wdl {
            self.won = Some(if theirs { won.reverse() } else { won });
        }
        if let Some(x) = s.spread {
            (self.spread, self.exact) = (Some(turned(x)), true);
            // The depth of a proof is the length of its line.
            self.depth = if s.pv_complete { s.pv.len() } else { s.depth };
            self.pv = if s.pv_complete { s.pv } else { Vec::new() };
        } else if s.depth > 0 && s.depth >= self.depth {
            (self.spread, self.depth, self.pv) = (Some(turned(s.estimate)), s.depth, s.pv);
        }
    }

    /// Takes in another solve of the same move, as [`Table::take`] does.
    fn take(&mut self, found: Found) {
        if self.exact {
            return;
        }
        let won = found.won.or(self.won);
        if found.exact || found.spread.is_some() && found.depth >= self.depth {
            *self = found;
        }
        self.won = won;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    kwg: &Kwg,
    view: &View,
    settings: &Settings,
    limits: &Limits,
    candidates: &[Candidate],
    complete: bool,
    workers: &rayon::ThreadPool,
    start: Instant,
    report: &mut impl FnMut(&Report),
) -> Report {
    let lines = candidates
        .iter()
        .map(|c| Line {
            action: c.action,
            score: c.score,
            leave: leave_of(&view.rack, c.action),
            equity: c.prior,
            worlds: 0,
            // Unvalued until something solves it: the static fallback.
            win: 0.5,
            win_se: 0.,
            gap_se: 0.,
            spread: f64::from(view.scores[0] - view.scores[1]) + f64::from(c.prior),
            spread_se: 0.,
            endgames: 0,
            proved: 0,
            exact: false,
            win_exact: false,
            spread_exact: false,
            no_better: false,
            depth: 0,
            pv: Vec::new(),
            plies: Vec::new(),
        })
        .collect();
    let mut table = Table { lines, proved: Proved::default(), start, complete, rounds: 0, cap: 0, work: 0, nodes: 0 };
    if let Some(reason) = limits.reason(0) {
        return last_report(&table, reason, report);
    }
    let board = std::sync::Arc::new(published::Board::for_root(view));
    let work = Work {
        kwg,
        view,
        moves: candidates.iter().map(|c| (c.action, c.score)).collect(),
        complete,
        deadline: limits.until.unwrap_or_else(|| Instant::now() + Duration::from_secs(365 * 86_400)),
        stop: limits.stop,
        workers,
        // The threads of a race have a priority of their own.
        threads: if settings.behind { 1 } else { settings.threads.max(1) },
        counted: settings.max_level.map(|m| m.saturating_add(1)),
        best_only: settings.best_only,
        board: board.clone(),
    };
    let mut watch = Watch::of(limits, settings, start);
    let mut ended = None;
    std::thread::scope(|scope| {
        let (tell, news) = std::sync::mpsc::channel();
        let work = &work;
        let solver = scope.spawn(move || work.run(tell));
        loop {
            let got = match watch.wait(&news) {
                Wake::Got(got) => Some(got),
                Wake::Over => break,
                Wake::Report => None,
                Wake::Late(reason) if table.work > 0 || reason == "stop" => {
                    ended = Some(last_report(&table, reason, report));
                    while news.recv().is_ok() {}
                    break;
                }
                // A time limit before the first value waits for it.
                Wake::Late(_) => match news.recv() {
                    Ok(got) => Some(got),
                    Err(_) => break,
                },
            };
            // A finished round, and what is proved of the root, at once.
            let mut due = false;
            match got {
                Some(News::Move(i, found, whole)) => {
                    table.nodes += found.nodes;
                    if !whole {
                        continue;
                    }
                    table.work += 1;
                    table.take(i, found);
                    if !watch.news() {
                        continue;
                    }
                }
                Some(News::Root(best, found)) => {
                    table.nodes += found.nodes;
                    table.work += 1;
                    due = true;
                    table.root(best, found);
                }
                Some(News::Round(cap)) => {
                    (table.rounds, table.cap) = (table.rounds + 1, cap);
                    due = true;
                }
                None => {}
            }
            if !due && table.proved.best.is_none()
                && let Some(l) = board.latest()
                && let Some(i) = table.lines.iter().position(|x| x.action == l.action)
            {
                // The root's search so far, a ply more than this move's own.
                let depth = (l.rounds as usize).saturating_sub(1);
                if depth > table.lines[i].depth {
                    table.take(i, Found { spread: Some(l.mean as i32), depth, ..Found::default() });
                }
            }
            // A progress report never names a stop: only the final one does.
            watch.tell(|| report(&table.report(None)));
        }
        solver.join().unwrap_or_else(|p| std::panic::resume_unwind(p));
    });
    if let Some(r) = ended {
        return r;
    }
    let why = if table.done() || settings.best_only && table.proved.best.is_some() { "exact" } else { limits.reason(0).unwrap_or("depth") };
    last_report(&table, why, report)
}

fn last_report(table: &Table, why: &'static str, report: &mut impl FnMut(&Report)) -> Report {
    let r = table.report(Some(why));
    report(&r);
    r
}

#[cfg(test)]
mod tests {
    use super::super::tests::{data, endgame_view};
    use super::*;
    use crate::player::endgame;

    fn limits(stop: &AtomicBool) -> Limits<'_> {
        Limits { stop, until: None, leader_worlds: None, threshold_z: None }
    }

    /// The final spread after each move by a solve of its own.
    fn alone(kwg: &Kwg, view: &View, action: Action, score: i32) -> i32 {
        let mut s = crate::player::State {
            kwg,
            board: view.board,
            prepared: crate::movegen::Prepared::new(kwg, &view.board),
            racks: [view.rack, view.unseen],
            bag: crate::player::DrawBag::new(&[]),
            scores: view.scores,
            turn: 0,
            scoreless: view.scoreless,
            terminal: false,
        };
        s.play(action, score, &mut Rng::new(0));
        if s.terminal {
            return s.scores[0] - s.scores[1];
        }
        let r = endgame::solve(kwg, &s.reply_view(), Instant::now() + Duration::from_secs(300));
        assert!(r.solved);
        -r.spread
    }

    /// "This is the best move" waits for its margin; a proved win is not enough.
    #[test]
    fn a_proved_win_alone_does_not_prove_the_best_move() {
        let action = |t: usize| Action::Exchange(std::array::from_fn(|i| u8::from(i == t)));
        let line = |t: usize| Line {
            action: action(t), score: 0, leave: [0; 27], equity: [0., 1., 0.][t], worlds: 0, win: 0.5, win_se: 0., gap_se: 0., spread: 0., spread_se: 0.,
            endgames: 0, proved: 0, exact: false, win_exact: false, spread_exact: false, no_better: false, depth: 0, pv: Vec::new(), plies: Vec::new(),
        };
        let fresh = || Table {
            lines: (0..3).map(line).collect(), proved: Proved::default(), start: Instant::now(), complete: true, rounds: 0, cap: 0, work: 0, nodes: 0,
        };
        let mut table = fresh();
        let guess = |spread| Found { spread: Some(spread), depth: 2, ..Found::default() };
        let exact = |spread: i32| Found { spread: Some(spread), exact: true, won: Some(spread.cmp(&0)), depth: 3, ..Found::default() };
        // A line without a spread claims no win; it does once it has one.
        table.take(2, Found { won: Some(Order::Less), ..Found::default() });
        let of = |r: &Report, t: usize| r.lines.iter().find(|l| l.action == action(t)).unwrap().clone();
        let l = of(&table.report(None), 2);
        assert_eq!((l.worlds, l.win, l.proved, l.win_exact), (0, 0.5, 0, false));
        for (i, spread) in [(0, 30), (1, 12), (2, 4)] {
            table.take(i, guess(spread));
        }
        let l = of(&table.report(None), 2);
        assert_eq!((l.worlds, l.win, l.spread, l.win_exact), (1, 0., -1., true));
        // Move 1 is proved to win, by how much is not known.
        table.root((action(1), 0), Found { won: Some(Order::Greater), ..Found::default() });
        let r = table.report(None);
        let won = r.lines.iter().find(|l| l.action == action(1)).unwrap();
        assert!((won.win, won.proved, won.exact) == (1., 1, false) && !r.best_proved() && !r.done, "{r:?}");
        assert!(won.win_exact && !won.spread_exact);
        assert!(r.lines.iter().all(|l| !l.no_better));
        // It stands before a higher estimate.
        assert!(r.lines[0].action == action(1) && (r.lines[0].spread, r.lines[1].spread) == (12., 30.), "{r:?}");
        // Its margin is solved: it is the best, and move 0 was thought too much of.
        table.root((action(1), 0), exact(15));
        let r = table.report(None);
        assert!(r.best_proved() && !r.done && r.lines[0].action == action(1) && r.lines[0].spread == 15., "{r:?}");
        assert!(r.lines[1..].iter().all(|l| l.no_better && l.spread <= 15.));
        table.complete = false;
        assert!(!table.report(None).best_proved(), "of a part of the moves");
        table.complete = true;
        // One as good, of less static worth, stays behind it; with every margin
        // known it is done.
        table.take(0, exact(15));
        table.take(2, exact(-9));
        let r = table.report(None);
        assert!(r.best_proved() && r.done && r.lines[0].action == action(1) && r.lines.iter().all(|l| l.exact && !l.no_better), "{r:?}");
        // Of two as good the same one comes first, whichever was proved first.
        let mut other = fresh();
        other.root((action(0), 0), exact(15));
        other.take(1, exact(15));
        let o = other.report(None);
        assert!(o.best_proved() && o.lines[0].action == action(1) && o.lines[1].action == action(0), "{o:?}");
        // So does a proved draw where nothing wins.
        let mut drawn = fresh();
        for (i, spread) in [(0, 30), (1, -5), (2, -4)] {
            drawn.take(i, guess(spread));
        }
        // It stands behind move 0 in the static order.
        drawn.root((action(2), 0), Found { won: Some(Order::Equal), ..Found::default() });
        let d = drawn.report(None);
        assert!(d.lines[0].action == action(2) && d.lines[1].action == action(0) && d.lines[0].win_exact && d.lines[1].spread == 0. && !d.lines[1].win_exact, "{d:?}");
        // The order is by the win first, then the margin.
        assert!(r.lines.windows(2).all(|w| (w[0].win, w[0].spread) >= (w[1].win, w[1].spread)));
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn every_move_comes_out_exact_and_the_best_one_first() {
        let (kwg, klv) = data();
        let mut view = endgame_view();
        // Fewer tiles, so that a solve of each move by itself takes no time.
        view.rack = std::array::from_fn(|t| u8::from([3, 4, 13, 18].contains(&t)));
        let mut left = 3;
        view.unseen = view.unseen.map(|n| {
            let n = n.min(left);
            left -= n;
            n
        });
        view.opponent_rack_size = count(&view.unseen);
        let all = shortlist(&kwg, &klv, &view, usize::MAX >> 1);
        let truth: Vec<(Action, i32)> = all.iter().map(|c| (c.action, alone(&kwg, &view, c.action, c.score))).collect();
        let best = truth.iter().map(|t| t.1).max().unwrap();
        // The score lets the best move win, draw and lose.
        for by in [1 - best, -best, -1 - best, 40] {
            let view = View { scores: [view.scores[0] + by, view.scores[1]], ..view.clone() };
            for (threads, given) in [(1, 0), (2, 0), (6, 0), (1, 3), (6, 3)] {
                let moves = all[..given].iter().map(|c| (c.action, c.score)).collect();
                let settings = Settings { width: usize::MAX, threads, moves, interval: Duration::from_millis(1), ..Settings::default() };
                let stop = AtomicBool::new(false);
                let mut top = None;
                let mut check = |r: &Report| {
                    let first = &r.lines[0];
                    for l in &r.lines {
                        let right = f64::from(truth.iter().find(|t| t.0 == l.action).unwrap().1 + by);
                        let won = if right > 0. { 1. } else if right < 0. { 0. } else { 0.5 };
                        assert!(!l.exact || l.spread == right && l.win == won && l.proved == 1, "{l:?} for {right}");
                        assert!(l.proved == 0 || l.win == won, "{l:?} for {right}");
                        assert!(!l.no_better || !l.exact && right <= first.spread && l.spread <= first.spread, "{l:?} for {right}");
                        assert!(!l.no_better || r.best_proved());
                    }
                    assert_eq!(r.done, r.lines.iter().all(|l| l.exact));
                    if r.best_proved() {
                        assert!(first.exact);
                        // Another move as good may take its place once solved.
                        assert_eq!(*top.get_or_insert(first.spread), first.spread, "what is proved the best stays so");
                    }
                };
                let r = analyze(&kwg, &klv, &view, &settings, &limits(&stop), &mut check);
                check(&r);
                assert!(r.stop == Some("exact") && r.done && r.complete_field == (given == 0) && r.lines.iter().all(|l| l.exact), "{r:?}");
                assert!(given > 0 || r.lines[0].spread == f64::from(best + by));
                assert!(r.lines.windows(2).all(|w| w[0].spread >= w[1].spread));
            }
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn counted_rounds_are_the_same_on_any_number_of_threads() {
        let (kwg, klv) = data();
        let seen: Vec<Vec<_>> = [1, 5].map(|threads| {
            let settings = Settings { width: usize::MAX, max_level: Some(1), threads, ..Settings::default() };
            let stop = AtomicBool::new(false);
            let r = analyze(&kwg, &klv, &endgame_view(), &settings, &limits(&stop), |_| {});
            assert_eq!(r.level, 2);
            r.lines.iter().map(|l| (l.action, l.spread.to_bits(), l.depth, l.exact)).collect()
        }).to_vec();
        assert_eq!(seen[0], seen[1]);
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn the_best_move_is_proved_before_all_are_and_a_stop_keeps_it() {
        let (kwg, klv) = data();
        let settings = Settings { width: usize::MAX, threads: 4, interval: Duration::from_millis(20), ..Settings::default() };
        let stop = AtomicBool::new(false);
        let r = analyze(&kwg, &klv, &endgame_view(), &settings, &limits(&stop), |r| {
            if r.best_proved() {
                stop.store(true, Ordering::Relaxed);
            }
        });
        assert!(r.best_proved() && !r.done && r.lines[0].exact && r.lines[0].pv.len() == r.lines[0].depth, "{:?}", r.lines[0]);
        assert_eq!(r.stop, Some("stop"), "stopped with moves left to solve");
        assert!(r.lines[1..].iter().all(|l| l.exact != l.no_better));
        // For a caller who wants that move alone it is the end.
        let settings = Settings { best_only: true, ..settings };
        let r = analyze(&kwg, &klv, &endgame_view(), &settings, &limits(&AtomicBool::new(false)), |_| {});
        assert!(r.best_proved() && r.stop == Some("exact") && !r.done, "{:?}", r.stop);
    }
}
