//! `go peg` (docs/api/siu.md, Peg): the pre-endgame search Crab plays, with
//! every move's result on every ordering of the unseen tiles it valued.
//!
//! Bag 1 is the full-field last-draw search on v2 leaves that
//! `crab-deep-v2`'s bag-one guard runs. Bags 2 to 7 are crab-deep-v2's
//! screen (its six-ply search, on half the time and at most two seconds)
//! and then its PEG comparison of the six finalists over ordered draws.
//! Neither is changed: the search hands back the values it already reads.
use super::position::{LETTERS, Position, siu_move};
use crab_core::{
    belief::RackBelief,
    movegen::Action,
    player::{Candidate, Choice, View, depletion, last_draw},
};
use std::{
    collections::HashMap,
    sync::{Arc, atomic::{AtomicBool, Ordering as AtomicOrdering}},
    time::{Duration, Instant},
};

/// The most a bag 2 to 7 screen runs.
pub const SCREEN_MAX: Duration = Duration::from_secs(2);
/// A search with no movetime runs until it is done or stopped.
const UNTIL_STOPPED: Duration = Duration::from_secs(24 * 3600);

/// Orderings of the unseen tiles that share a result.
#[derive(Clone, Debug, PartialEq)]
pub struct Drawn {
    /// The tiles in the order they are drawn. When every move searched
    /// drains the bag the order cannot matter: then sorted, `any_order`.
    pub tiles: Vec<u8>,
    pub any_order: bool,
    /// Orderings, counted with multiplicity (each physical tile apart).
    pub count: u64,
    /// The mover's result: 0 loss, 1 draw, 2 win.
    pub outcome: u8,
    /// The result is proved, not a played-out estimate.
    pub proved: bool,
}

#[derive(Clone, Debug)]
pub struct Line {
    pub action: Action,
    /// Never valued, and why: `screen` (not a finalist), `bound` (the search
    /// set it aside: it could not be best) or `time` (the search ended first).
    pub cut: Option<&'static str>,
    pub drawn: Vec<Drawn>,
    /// Orderings valued but past the most kept, so in no `drawn` entry, by
    /// result (0 loss, 1 draw, 2 win) and whether proved. They count in
    /// every total; only the outcome and pegtile tables leave them out.
    pub unkept: [[u64; 2]; 3],
    /// How many tiles the move draws from the bag after it.
    pub draws: usize,
}

impl Line {
    /// Orderings won, drawn and lost.
    pub fn wdl(&self) -> [u64; 3] {
        let mut t = [0; 3];
        for d in &self.drawn {
            t[2 - usize::from(d.outcome)] += d.count;
        }
        for (o, n) in self.unkept.iter().enumerate() {
            t[2 - o] += n[0] + n[1];
        }
        t
    }

    pub fn orderings(&self) -> u64 {
        self.drawn.iter().map(|d| d.count).sum::<u64>() + self.unkept.iter().flatten().sum::<u64>()
    }

    /// Wins plus half the draws.
    pub fn points(&self) -> f64 {
        let [w, d, _] = self.wdl();
        w as f64 + d as f64 / 2.
    }

    pub fn proved(&self) -> u64 {
        self.drawn.iter().filter(|d| d.proved).map(|d| d.count).sum::<u64>() + self.unkept.iter().map(|n| n[1]).sum::<u64>()
    }

    /// Points per ordering valued, for ranking moves valued over different
    /// numbers of orderings.
    fn share(&self) -> f64 {
        match self.orderings() {
            0 => -1.,
            n => self.points() / n as f64,
        }
    }

}

/// Orderings with the same tiles and result merged, in first-seen order.
fn merged(all: impl Iterator<Item = Drawn>) -> Vec<Drawn> {
    let mut out: Vec<Drawn> = Vec::new();
    let mut at: HashMap<(Vec<u8>, u8, bool), usize> = HashMap::new();
    for d in all {
        match at.get(&(d.tiles.clone(), d.outcome, d.proved)) {
            Some(&i) => out[i].count += d.count,
            None => {
                at.insert((d.tiles.clone(), d.outcome, d.proved), out.len());
                out.push(d);
            }
        }
    }
    out
}

pub struct Peg {
    /// The move played first, then the other valued moves by points per
    /// ordering, then the cut moves.
    pub lines: Vec<Line>,
    pub status: &'static str,
    /// Passes finished: the first valuation, then each deeper solve.
    pub depth: usize,
    /// Empty-bag searches run.
    pub endgames: u64,
    pub elapsed: Duration,
    /// Every ordering of the unseen tiles, with multiplicity.
    pub population: u64,
    /// Sampled orderings valued past the most kept: in every total, in no
    /// outcome or pegtile line.
    pub uncounted: u64,
}

impl Peg {
    /// The orderings the best move was valued over.
    pub fn orderings(&self) -> u64 {
        self.lines.first().map_or(0, Line::orderings)
    }
}

pub struct Settings {
    pub seed: u64,
    pub threads: usize,
    pub start: Instant,
    pub movetime: Option<u64>,
    /// At most this many passes (SIU's `depth`).
    pub passes: Option<usize>,
    pub only: Vec<(Action, i32)>,
    pub also: Vec<(Action, i32)>,
    pub model: RackBelief,
}

/// A finished pass while the search goes on: its number and the lines.
pub type Progress<'a> = &'a mut dyn FnMut(usize, &[Line]);

fn ordered_count(unseen: u64, bag: u64) -> u64 {
    (0..bag).map(|i| unseen - i).product()
}

/// How many tiles a move takes from the bag: those it places, or those it
/// exchanges.
fn places(a: Action) -> usize {
    match a {
        Action::Place(slots) => slots.iter().take_while(|&&s| s != 0).count(),
        Action::Exchange(r) => r.iter().map(|&n| usize::from(n)).sum(),
        Action::Pass => 0,
    }
}

/// A placement that empties the bag, as the comparison counts them.
fn drains(a: Action, bag: usize) -> bool {
    matches!(a, Action::Place(_)) && places(a) >= bag
}

/// Run `go peg` on `view` (1 to 7 tiles in the bag, no opponent tile known).
pub fn run(kwg: &crab_core::movegen::Kwg, klv: &crab_core::klv::Klv, view: &View, bag: usize, s: &Settings,
           cancel: &Arc<AtomicBool>, progress: Progress<'_>) -> Peg {
    let end = s.start + s.movetime.map_or(UNTIL_STOPPED, Duration::from_millis);
    let unseen: usize = view.unseen.iter().map(|&n| usize::from(n)).sum();
    let population = ordered_count(unseen as u64, bag as u64);
    // `only`'s moves, in static order; at bag 1, with `also`'s (bags 2 to 7
    // add those after the screen).
    let only: Option<Vec<Candidate>> = (!s.only.is_empty()).then(|| {
        crab_core::player::shortlist(kwg, klv, view, usize::MAX)
            .into_iter()
            .filter(|c| s.only.iter().chain(if bag == 1 { &s.also[..] } else { &[] }).any(|&(a, _)| a == c.action))
            .collect()
    });
    let mut peg = if bag == 1 {
        let table = table_for(kwg.sha256());
        // As crab-deep-v2's bag-one turn: the workers' last solves and the
        // answer come after the search's own deadline (up to 50 ms kept back).
        let left = end.saturating_duration_since(Instant::now());
        let until = end - Duration::from_millis(50).min(left / 4);
        let d = last_draw::peg(&table, kwg, klv, view, until, s.threads, only, Some(cancel));
        let finished = !d.deadline_reached && !cancel.load(AtomicOrdering::Relaxed);
        let mut lines: Vec<Line> = d.arms.iter().map(|arm| {
            let drawn = merged(arm.draws.iter().filter_map(|v| v.outcome.map(|o| Drawn {
                tiles: vec![v.tile], any_order: false, count: u64::from(v.copies), outcome: o as u8, proved: v.proved,
            })));
            let cut = drawn.is_empty().then_some(if finished { "bound" } else { "time" });
            Line { action: arm.row.0, cut, drawn, unkept: [[0; 2]; 3], draws: places(arm.row.0).min(1) }
        }).collect();
        order(&mut lines, d.row.0);
        Peg { lines, status: if finished { "done" } else { "movetime" }, depth: usize::from(finished), endgames: d.searches as u64,
              elapsed: Duration::ZERO, population, uncounted: 0 }
    } else {
        many(kwg, klv, view, bag, s, end, only, cancel, progress, population)
    };
    if cancel.load(AtomicOrdering::Relaxed) {
        peg.status = "stopped";
    }
    peg.elapsed = s.start.elapsed();
    peg
}

/// Old tables being freed: at most one.
static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The bag-one v2 table for this word graph, kept for the process as
/// crab-deep-v2 keeps its game's: freeing one a search filled took 1.5 s past
/// the deadline. Its entries and parked move lists hold for every root of
/// one word graph and none of another, so a new graph gets a new table and
/// the old one is freed on a thread of its own, one at a time: a free still
/// running is waited for before the next starts (only a second switch of
/// word graph within its 1.5 s can wait), so at most one old table is ever
/// held. Entries are cleared each search so that old ones do not
/// crowd the new one. One `go peg` runs at a time.
fn table_for(kwg: [u8; 32]) -> std::sync::Arc<crab_core::player::endgame::v2::Table> {
    use crab_core::player::endgame::v2::Table;
    type Slot = Option<([u8; 32], std::sync::Arc<Table>)>;
    static SLOT: std::sync::Mutex<Slot> = std::sync::Mutex::new(None);
    static FREEING: std::sync::Mutex<Option<std::thread::JoinHandle<()>>> = std::sync::Mutex::new(None);
    let mut slot = SLOT.lock().unwrap_or_else(|p| p.into_inner());
    match &*slot {
        Some((key, table)) if *key == kwg => table.clear(),
        _ => {
            if let Some((_, old)) = slot.take() {
                let mut freeing = FREEING.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(h) = freeing.take() {
                    let _ = h.join();
                }
                PENDING.fetch_add(1, AtomicOrdering::SeqCst);
                *freeing = Some(std::thread::spawn(move || {
                    drop(old);
                    PENDING.fetch_sub(1, AtomicOrdering::SeqCst);
                }));
            }
            *slot = Some((kwg, std::sync::Arc::new(Table::new(1 << 18))));
        }
    }
    slot.as_ref().unwrap().1.clone()
}

/// The chosen move first, then the valued moves by points per ordering
/// (more orderings first on a tie), then the cut ones in their order.
fn order(lines: &mut [Line], chosen: Action) {
    lines.sort_by(|a, b| {
        (b.action == chosen).cmp(&(a.action == chosen))
            .then(a.cut.is_some().cmp(&b.cut.is_some()))
            .then(b.share().total_cmp(&a.share()))
            .then(b.orderings().cmp(&a.orderings()))
    });
}

#[allow(clippy::too_many_arguments)]
fn many(kwg: &crab_core::movegen::Kwg, klv: &crab_core::klv::Klv, view: &View, bag: usize, s: &Settings, end: Instant,
        only: Option<Vec<Candidate>>, cancel: &Arc<AtomicBool>, progress: Progress<'_>, population: u64) -> Peg {
    let now = Instant::now();
    let screen_until = now + (end.saturating_duration_since(now) / 2).min(SCREEN_MAX);
    // crab-deep-v2's screen, on `only`'s moves when given; it starts no wave
    // once stopped. It takes at most 64 moves: more are taken as finalists in
    // their static order, the best first.
    let mut choice: Choice = match only {
        Some(c) if c.len() > 64 => Choice { action: c[0].action, score: c[0].score, candidates: c, rounds: 0, challenge: None, belief: None },
        field => {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(s.threads.max(1)).build().expect("screen workers");
            let deals = crab_core::player::searched_settlement::Deals::with_belief(kwg, klv, view, s.model, s.seed, screen_until);
            crab_core::player::cutoff::search_deep_cancellable(kwg, klv, view, field, s.seed, screen_until, &pool, deals.as_ref(), cancel.clone())
        }
    };
    // crab-deep-v2's six finalists (every move given with `only`), and the
    // `also` moves after them.
    let mut finalists = if s.only.is_empty() { choice.candidates.len().min(6) } else { choice.candidates.len() };
    if !s.also.is_empty() {
        let field = crab_core::player::shortlist(kwg, klv, view, usize::MAX);
        for &(a, _) in &s.also {
            if choice.candidates[..finalists].iter().any(|c| c.action == a) {
                continue;
            }
            let c = match choice.candidates.iter().position(|c| c.action == a) {
                Some(i) => choice.candidates.remove(i),
                None => match field.iter().find(|c| c.action == a) {
                    Some(c) => c.clone(),
                    None => continue,
                },
            };
            choice.candidates.insert(finalists, c);
            finalists += 1;
        }
    }
    let candidates = choice.candidates.clone();
    let mut on_pass = |done: usize, deals: &[depletion::Valued]| {
        let lines = lines_of(&candidates, finalists, deals, &[], bag, None);
        progress(done, &lines);
    };
    let mut report = depletion::Report::new(Some(&**cancel), s.passes, Some(&mut on_pass));
    // Its workers' last deals and their solvers' teardown come after the
    // comparison's own deadline: up to 60 ms are kept back.
    let left = end.saturating_duration_since(Instant::now());
    let until = end - Duration::from_millis(60).min(left / 10);
    let d = depletion::refine_reported(kwg, klv, view, choice, s.seed, until, s.threads, finalists, &mut report);
    // Ended on its own or on its passes; otherwise its own deadline (kept
    // inside `until`) or a stop cut it.
    let ended = if report.finished { "bound" } else { "time" };
    let lines = lines_of(&candidates, finalists, &report.deals, &report.unkept, bag, Some((d.action, report.unordered, ended)));
    Peg {
        lines,
        status: if report.finished { "done" } else { "movetime" },
        depth: report.passes_done,
        endgames: (d.solves as u64) + d.reply_solves,
        elapsed: Duration::ZERO,
        population,
        uncounted: report.uncounted,
    }
}

/// Each candidate's line from the deals valued: the finalists with their
/// orderings, the rest cut. `chosen` is the move played, whether every deal
/// is an unordered set, and why a finalist never valued was cut; None while
/// the search runs (then a set when every finalist drains the bag).
fn lines_of(candidates: &[Candidate], finalists: usize, deals: &[depletion::Valued], unkept: &[[[u64; 2]; 3]], bag: usize,
            chosen: Option<(Action, bool, &'static str)>) -> Vec<Line> {
    let finalists = finalists.min(candidates.len());
    let unordered = chosen.map_or_else(|| candidates[..finalists].iter().all(|c| drains(c.action, bag)), |(_, u, _)| u);
    let ways: u64 = (1..=bag as u64).product();
    let mut lines: Vec<Line> = candidates.iter().enumerate().map(|(rank, c)| {
        let draws = places(c.action).min(bag);
        if rank >= finalists {
            return Line { action: c.action, cut: Some("screen"), drawn: Vec::new(), unkept: [[0; 2]; 3], draws };
        }
        let drawn = merged(deals.iter().filter_map(|deal| {
            let Some(Some((value, proved))) = deal.rows.get(rank) else { return None };
            let (tiles, count) = if unordered {
                let mut t = deal.draw.clone();
                t.sort_unstable();
                (t, deal.weight as u64 * ways)
            } else {
                // DrawBag draws from the end.
                (deal.draw.iter().rev().copied().collect(), deal.weight as u64)
            };
            Some(Drawn { tiles, any_order: unordered, count, outcome: (value * 2.).round() as u8, proved: *proved })
        }));
        let per = if unordered { ways } else { 1 };
        let unkept = unkept.get(rank).map_or([[0; 2]; 3], |t| t.map(|n| n.map(|x| x * per)));
        let cut = match chosen {
            Some((_, _, why)) if drawn.is_empty() && unkept == [[0; 2]; 3] => Some(why),
            _ => None,
        };
        Line { action: c.action, cut, drawn, unkept, draws }
    }).collect();
    let first = chosen.map_or_else(|| lines.iter().filter(|l| l.cut.is_none()).max_by(|a, b| a.share().total_cmp(&b.share())).map(|l| l.action), |(a, _, _)| Some(a));
    if let Some(a) = first {
        order(&mut lines, a);
    }
    lines
}

/// Tiles as SIU writes them, `-` for none.
pub fn tiles_text(tiles: &[u8]) -> String {
    if tiles.is_empty() {
        return "-".into();
    }
    tiles.iter().map(|&t| char::from(LETTERS[usize::from(t)])).collect()
}

pub fn points_text(p: f64) -> String {
    if p.fract() == 0. { format!("{p:.0}") } else { format!("{p:.1}") }
}

/// `<head> move <m> points ...`, or `cut 1`: `head` is `info peg`, or
/// `info pegplay depth <d>` while the search runs.
pub fn move_line(head: &str, line: &Line, pos: &Position) -> String {
    let m = siu_move(line.action, &pos.board);
    if let Some(why) = line.cut {
        return format!("{head} move {m} cut 1 x-crab-cut {why}");
    }
    let [w, d, l] = line.wdl();
    let proved = line.proved();
    format!("{head} move {m} points {} win {w} draw {d} loss {l} x-crab-proved {proved} x-crab-unproved {}",
        points_text(line.points()), line.orderings() - proved)
}

/// `info outcome` lines, one per class of orderings.
pub fn outcome_lines(line: &Line, pos: &Position) -> String {
    let m = siu_move(line.action, &pos.board);
    let mut text = String::new();
    for d in &line.drawn {
        text += &format!("info outcome move {m} bag {} outcome {} count {} x-crab-proved {}{}\n",
            tiles_text(&d.tiles), ["loss", "draw", "win"][usize::from(d.outcome)], d.count, u8::from(d.proved),
            if d.any_order { " x-crab-any-order 1" } else { "" });
    }
    text
}

/// `info pegtile` lines: the orderings by each tile the move draws, an
/// ordering counted once for each different tile it draws.
pub fn pegtile_lines(line: &Line, pos: &Position) -> String {
    let m = siu_move(line.action, &pos.board);
    pegtiles(line)
        .iter()
        .map(|(t, [w, dr, l])| format!("info pegtile move {m} tile {} win {w} draw {dr} loss {l}\n", char::from(LETTERS[usize::from(*t)])))
        .collect()
}

/// Wins, draws and losses by tile drawn, in tile order.
fn pegtiles(line: &Line) -> Vec<(u8, [u64; 3])> {
    let mut by: Vec<(u8, [u64; 3])> = Vec::new();
    for d in &line.drawn {
        let drawn = if d.any_order { &d.tiles[..] } else { &d.tiles[..line.draws.min(d.tiles.len())] };
        let mut seen: Vec<u8> = Vec::new();
        for &t in drawn {
            if seen.contains(&t) {
                continue;
            }
            seen.push(t);
            let i = match by.iter().position(|e| e.0 == t) {
                Some(i) => i,
                None => {
                    by.push((t, [0; 3]));
                    by.len() - 1
                }
            };
            by[i].1[2 - usize::from(d.outcome)] += d.count;
        }
    }
    by.sort_by_key(|e| e.0);
    by
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(drawn: Vec<Drawn>, draws: usize) -> Line {
        Line { action: Action::Pass, cut: None, drawn, unkept: [[0; 2]; 3], draws }
    }

    fn d(tiles: &[u8], count: u64, outcome: u8, proved: bool) -> Drawn {
        Drawn { tiles: tiles.to_vec(), any_order: false, count, outcome, proved }
    }

    #[test]
    fn the_bag_one_table_is_kept_for_one_word_graph_only() {
        // Parked move lists must not cross word graphs.
        let a = table_for([1; 32]);
        assert!(std::sync::Arc::ptr_eq(&a, &table_for([1; 32])));
        let b = table_for([2; 32]);
        assert!(!std::sync::Arc::ptr_eq(&a, &b));
        assert!(!std::sync::Arc::ptr_eq(&a, &table_for([1; 32])));
        drop((a, b));
        // Frees were not bounded; at most one is pending.
        for k in 0..24u8 {
            drop(table_for([k + 3; 32]));
            assert!(PENDING.load(AtomicOrdering::SeqCst) <= 1);
        }
    }

    #[test]
    fn counts_add_up_and_points_are_wins_and_half_draws() {
        let l = line(vec![d(&[0], 3, 2, true), d(&[1], 2, 1, false), d(&[2], 1, 0, true)], 1);
        assert_eq!(l.wdl(), [3, 2, 1]);
        assert_eq!(l.orderings(), 6);
        assert_eq!(l.points(), 4.);
        assert_eq!(l.proved(), 4);
        assert_eq!(points_text(7.5), "7.5");
        assert_eq!(points_text(8.), "8");
    }

    #[test]
    fn orderings_past_the_most_kept_count_in_every_total() {
        // Only the tables leave them out.
        let mut l = line(vec![d(&[0], 3, 2, true)], 1);
        l.unkept = [[1, 0], [0, 2], [4, 0]];
        assert_eq!(l.wdl(), [7, 2, 1]);
        assert_eq!(l.orderings(), 10);
        assert_eq!(l.proved(), 5);
        assert_eq!(pegtiles(&l), vec![(0, [3, 0, 0])]);
        let ex = |t: usize| { let mut r = [0; 27]; r[t] = 1; Action::Exchange(r) };
        let cands: Vec<Candidate> = [ex(0), ex(1)]
            .iter().map(|&action| Candidate { action, score: 0, prior: 0., samples: 0, mean: 0. }).collect();
        // Unordered, each stands for bag! orderings; a finalist with only
        // unkept deals is valued, not cut.
        let unkept = [[[0, 0], [0, 0], [1, 0]], [[0, 1], [0, 0], [0, 0]]];
        let lines = lines_of(&cands, 2, &[], &unkept, 2, Some((ex(0), true, "bound")));
        assert_eq!(lines[0].wdl(), [2, 0, 0]);
        assert_eq!(lines[1].wdl(), [0, 0, 2]);
        assert_eq!(lines[1].proved(), 2);
        assert!(lines.iter().all(|l| l.cut.is_none()));
    }

    #[test]
    fn the_same_ordering_and_result_merge() {
        let m = merged([d(&[4, 5], 1, 2, true), d(&[5, 4], 1, 2, true), d(&[4, 5], 1, 2, true), d(&[4, 5], 1, 1, true)].into_iter());
        assert_eq!(m, vec![d(&[4, 5], 2, 2, true), d(&[5, 4], 1, 2, true), d(&[4, 5], 1, 1, true)]);
        // Many orderings merge in linear time.
        let t = Instant::now();
        let many = merged((0..200_000u32).map(|i| d(&(i % 50_000).to_le_bytes(), 1, (i % 3) as u8, true)));
        assert_eq!(many.iter().map(|x| x.count).sum::<u64>(), 200_000);
        assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
    }

    #[test]
    fn exchanges_draw_what_they_throw_back() {
        let mut r = [0; 27];
        r[0] = 1;
        assert_eq!(places(Action::Exchange(r)), 1);
        assert!(!drains(Action::Exchange(r), 1));
        assert_eq!(places(Action::Pass), 0);
        let l = line(vec![d(&[7, 3, 3], 2, 2, true)], places(Action::Exchange(r)));
        assert_eq!(pegtiles(&l), vec![(7, [2, 0, 0])]);
    }

    #[test]
    fn deals_become_orderings() {
        let ex = |t: usize| { let mut r = [0; 27]; r[t] = 1; Action::Exchange(r) };
        let cands: Vec<Candidate> = [ex(0), ex(1), ex(2)]
            .iter().map(|&action| Candidate { action, score: 0, prior: 0., samples: 0, mean: 0. }).collect();
        // Two finalists; the drawn vec is read from its end.
        let deals = vec![
            depletion::Valued { draw: vec![0, 1], weight: 2, rows: vec![Some((1., true)), Some((0.5, false))] },
            depletion::Valued { draw: vec![1, 0], weight: 1, rows: vec![Some((0., true)), None] },
        ];
        let lines = lines_of(&cands, 2, &deals, &[], 2, Some((ex(0), false, "bound")));
        let first = &lines[0];
        assert_eq!(first.action, ex(0));
        assert_eq!(first.drawn, vec![d(&[1, 0], 2, 2, true), d(&[0, 1], 1, 0, true)]);
        let second = lines.iter().find(|l| l.action == ex(1)).unwrap();
        assert_eq!(second.wdl(), [0, 2, 0]);
        assert_eq!(lines.iter().find(|l| l.action == ex(2)).unwrap().cut, Some("screen"));
        // A finalist never valued is cut, with the reason.
        let lines = lines_of(&cands, 2, &deals[1..], &[], 2, Some((ex(0), false, "time")));
        assert_eq!(lines.iter().find(|l| l.action == ex(1)).unwrap().cut, Some("time"));
        // An unordered deal stands for bag! orderings of each set.
        let lines = lines_of(&cands, 2, &deals[..1], &[], 2, Some((ex(0), true, "bound")));
        assert_eq!(lines[0].drawn, vec![Drawn { tiles: vec![0, 1], any_order: true, count: 4, outcome: 2, proved: true }]);
        assert_eq!(ordered_count(8, 2), 56);
    }

    #[test]
    fn pegtiles_count_each_different_tile_drawn_once() {
        // The move draws two: EE counts once for E, and the A after them is
        // left in the bag. A set drawn in any order is drawn whole.
        let mut l = line(vec![d(&[4, 4, 0], 2, 2, true), d(&[4, 1, 0], 1, 0, true)], 2);
        assert_eq!(pegtiles(&l), vec![(1, [0, 0, 1]), (4, [2, 0, 1])]);
        l.drawn.push(Drawn { tiles: vec![0, 2], any_order: true, count: 2, outcome: 1, proved: true });
        assert_eq!(pegtiles(&l), vec![(0, [0, 2, 0]), (1, [0, 0, 1]), (2, [0, 2, 0]), (4, [2, 0, 1])]);
    }
}
