//! Analysis on the GPU (`--engine hybrid`, bags 8 and up): one search that
//! accumulates until it is told to stop (`crab_core::player::cutoff::greedy::
//! anytime`), opened by the classical analysis.
//!
//! The opening gives the first answer within milliseconds, runs on while the
//! hybrid's player is still loading, and stays in the net's estimates as a
//! prior (level 0 on the wire; the net's own search is level 1). Every world
//! counts towards the answer, no move is ever cut, and the lines carry win,
//! spread and standard errors that mean the same as the classical ones.
//!
//! Two threads: the searcher posts its table after every wave, and the job
//! watches `stop`, the time and the report interval. A stop or a time limit
//! is therefore answered at once, from everything finished by then, whatever
//! the searcher is doing. The searcher ends within a wave (about 0.1 s), and
//! is joined later if it had not ended yet.
//!
//! In a long run the CPU's whole analysis goes on beside the net's, as its
//! second judge ([`Beside`]; the search says when).
//!
//! The net's lines are few and keep no account of what was played in them. So
//! the ply figures and the tables for `result` come from the CPU's lines: the
//! opening's, then those of one thread beside the net ([`Search::figures`]),
//! then those of the whole analysis of a long run.
//!
//! It falls back on the classical analysis, for the time that is left, when
//! the player turns out to have no GPU or weights, or the GPU fails; a table
//! the net built stays the answer until the classical one has the worlds to
//! replace it.
use super::{Data, Engine, Request, RootDeals, Source, position::Position};
use anyhow::{Context, Result, ensure};
use crab_core::{
    movegen::Action,
    player::{
        Rng, View,
        analysis::{self, Limits, Line, Report, Summaries},
        cutoff::{self, greedy::anytime},
    },
};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}, mpsc},
    time::{Duration, Instant},
};

/// A time limit below this goes to the classical analysis alone: after the
/// opening it would buy the net a wave or two.
pub const SHORTEST_MS: u64 = 400;
/// The opening ends once its leader has this many worlds and the player is
/// ready, or at a quarter of the time, a second at most.
const OPENING_WORLDS: u64 = 192;
const LONGEST_OPENING: Duration = Duration::from_secs(1);
/// Without a GPU, or after it fails, the table so far is the answer until the
/// classical analysis has this many worlds for its leader.
pub(crate) const TAKES_OVER_AT: u64 = 512;
/// The leading move's lines behind the ply figures: they give a mean score to
/// a third of a point.
const FIGURE_LINES: u64 = 4_000;
/// An answer is given at any moment and waits for no search, so the tables are
/// copied so often on the way.
const TABLES_EVERY: Duration = Duration::from_millis(500);

type Who = (String, String);

/// The CPU's whole analysis beside the net's, for a long run's second judge.
#[derive(Default)]
struct Beside {
    /// Its last table, and that table's number.
    latest: Mutex<(u64, Option<Arc<Report>>)>,
    stop: AtomicBool,
    /// Set once the GPU has failed: its tables are the answer from then on,
    /// under this name.
    heir: Mutex<Option<Who>>,
}

/// A line no world has valued: the static fallback (a spread gain of its
/// static equity, an even chance), `worlds` 0.
fn unvalued(pos: &Position, action: Action, score: i32, equity: f32) -> Line {
    let mut leave = pos.racks()[0];
    for (k, u) in leave.iter_mut().zip(action.consumed()) {
        *k = k.saturating_sub(u);
    }
    Line {
        action, score, leave, equity, worlds: 0, win: 0.5, win_se: 0., gap_se: 0.,
        spread: f64::from(pos.scores[0] - pos.scores[1]) + f64::from(equity), spread_se: 0.,
        endgames: 0, proved: 0, exact: false, win_exact: false, spread_exact: false, no_better: false, depth: 0, pv: Vec::new(), plies: Vec::new(),
    }
}

/// Before any world is valued: the field in static order, every line
/// unvalued.
pub(super) fn unsearched(data: &Data, pos: &Position, moves: &[(Action, i32)], width: usize, start: Instant) -> Report {
    let mut r = super::static_report_among(data, pos, moves, start, "stop");
    r.stop = None;
    if let Ok(v) = pos.view() {
        let wanted = if moves.is_empty() { width } else { usize::MAX };
        let mut lines: Vec<Line> = crab_core::player::static_field(&data.kwg, &data.klv, &v, wanted).into_iter()
            .filter(|c| moves.is_empty() || moves.iter().any(|m| m.0 == c.action))
            .map(|c| unvalued(pos, c.action, c.score, c.prior))
            .collect();
        for &(action, score) in moves {
            if !lines.iter().any(|l| l.action == action) {
                lines.push(unvalued(pos, action, score, score as f32));
            }
        }
        if !lines.is_empty() {
            r.lines = lines;
        }
    }
    r
}

/// What the searcher needs, and where it posts.
struct Search {
    data: Arc<Data>,
    pos: Position,
    req: Request,
    /// The user's candidate list; empty for the hybrid's own field.
    moves: Vec<(Action, i32)>,
    /// The moves the user adds, which get as many worlds as any other.
    matched: Vec<Action>,
    model: super::RackBelief,
    threads: usize,
    stop: Arc<AtomicBool>,
    /// The table as it stands and who made it.
    shown: Arc<Mutex<Option<(Report, Who)>>>,
    /// The CPU's report whose ply figures and tables that one shows.
    counted: Counted,
}

type Counted = Arc<Mutex<Option<Arc<Report>>>>;

/// The lines behind a report's ply figures.
fn counted_lines(r: &Report) -> u64 {
    r.lines.iter().filter_map(|l| l.plies.first()).map(|p| p.iters).sum()
}

/// Gives `r` the ply figures and tables it lacks from `counted`, and no figures
/// past ply `depth`.
fn complete(r: &mut Report, counted: Option<&Report>, depth: Option<usize>) {
    if let Some(c) = counted {
        let lines: HashMap<Action, &Line> = c.lines.iter().map(|l| (l.action, l)).collect();
        for l in r.lines.iter_mut().filter(|l| l.plies.is_empty()) {
            l.plies = lines.get(&l.action).map(|c| c.plies.clone()).unwrap_or_default();
        }
        r.summary = r.summary.take().or_else(|| c.summary.clone());
    }
    if let Some(d) = depth {
        r.lines.iter_mut().for_each(|l| l.plies.truncate(d));
    }
}

impl Search {
    fn post(&self, r: &Report, who: &Who) {
        if r.summary.is_some() {
            self.count(Arc::new(r.clone()));
        }
        *self.shown.lock().unwrap_or_else(|p| p.into_inner()) = Some((r.clone(), who.clone()));
    }

    /// From now on the ply figures and tables shown are `r`'s.
    fn count(&self, r: Arc<Report>) {
        *self.counted.lock().unwrap_or_else(|p| p.into_inner()) = Some(r);
    }

    /// Which reports of a search carry the tables, if the request wants any.
    fn tables(&self, every: Duration) -> Summaries {
        if self.req.summaries == Summaries::None { Summaries::None } else { Summaries::Every(every) }
    }

    /// `r` carries them, or the request wants none.
    fn has_tables(&self, r: &Report) -> bool {
        r.summary.is_some() || self.req.summaries == Summaries::None
    }

    /// Why the search ends now, if it does.
    fn ended(&self) -> Option<&'static str> {
        if self.stop.load(Ordering::Relaxed) {
            Some("stop")
        } else if self.req.until().is_some_and(|u| Instant::now() >= u) {
            Some("movetime")
        } else {
            None
        }
    }

    /// The whole search on this thread: the reason it ended. The answer is
    /// the last table posted.
    fn run(&self, source: Source) -> Result<&'static str> {
        let (data, req) = (&*self.data, &self.req);
        let until = req.until();
        if !data.words_ready(until, &self.stop) {
            return Ok(self.ended().unwrap_or("stop"));
        }
        let view = self.pos.view()?;
        let deals = RootDeals::prepare(data, &self.pos, &view, self.model, req.seed, until.unwrap_or(req.start + Duration::from_secs(60)));
        #[cfg(test)]
        super::DEALT.lock().unwrap_or_else(|p| p.into_inner()).push(deals.informed());
        let weigher = deals.weigher(data);
        let field = match (self.moves.is_empty(), req.width) {
            (false, _) => self.moves.clone(),
            // The hybrid's own field: no two openings that mirror each other.
            (true, None) => cutoff::deep_candidates(&data.kwg, &data.klv, &view).into_iter().map(|c| (c.action, c.score)).collect(),
            (true, Some(n)) => crab_core::player::static_field(&data.kwg, &data.klv, &view, n).into_iter().map(|c| (c.action, c.score)).collect(),
        };
        let mark = |r: &Report| Report { elapsed: req.start.elapsed(), rack_approximate: deals.approximate(), ..r.clone() };

        // The opening, until there is a player to go on with.
        let (mut player, building) = match source {
            Ok(built) => (Some(Ok(built)), None),
            Err(building) => (None, Some(building)),
        };
        // What the CPU goes on with beside the net in a long run: the user's
        // moves, or its own growing field, but no mirrored openings.
        let listed = if self.moves.is_empty() && view.board == [0; 225] { field.clone() } else { self.moves.clone() };
        // A fixed number of worlds is a fixed result: no clock in it, however
        // slow the machine.
        let fixed = req.worlds.is_some() && until.is_none();
        // While the player loads, which takes seconds, this is the whole analysis.
        let level = (fixed || player.is_some()).then_some(0);
        let longest = until.map_or(LONGEST_OPENING, |u| (u.saturating_duration_since(Instant::now()) / 4).min(LONGEST_OPENING));
        let (enough, opened_at) = (AtomicBool::new(false), Instant::now());
        let sampler = |world: u64, rng: &mut Rng| deals.sample(world, rng);
        let opening = analysis::analyze(
            &data.kwg, &data.klv, &view,
            &analysis::Settings {
                moves: field.clone(),
                matched: self.matched.clone(),
                threads: self.threads,
                seed: req.seed,
                interval: Duration::from_millis(20),
                max_level: level,
                sampler: deals.informed().then_some(&sampler as &analysis::RackSampler),
                weigher: weigher.as_ref(),
                summaries: self.tables(TABLES_EVERY),
                ..analysis::Settings::default()
            },
            &Limits { stop: &enough, until, leader_worlds: fixed.then_some(OPENING_WORLDS), threshold_z: None },
            |r| {
                if player.is_none() && let Some((builder, key)) = &building {
                    player = builder.wait(key, Some(Instant::now()), None, false);
                }
                let over = match &player {
                    None => false,
                    Some(Ok((_, actual))) if super::runs_hybrid(actual) => !fixed && (r.lines[0].worlds >= OPENING_WORLDS || opened_at.elapsed() >= longest),
                    Some(_) => true,
                };
                if over || self.stop.load(Ordering::Relaxed) {
                    enough.store(true, Ordering::Relaxed);
                }
                self.post(&Report { belief_impossible: weigher.as_ref().is_some_and(|w| w.likelihood.impossible()), ..mark(r) }, &(super::ANALYSER.to_string(), String::new()));
            },
        );
        self.count(Arc::new(opening.clone()));
        if let Some(reason) = self.ended() {
            return Ok(reason);
        }
        if player.is_none() && let Some((builder, key)) = &building {
            player = builder.wait(key, until, Some(&self.stop), true);
        }
        let Some(built) = player else {
            return self.ended().context("x-crab-internal the player build was replaced");
        };
        let (player, actual) = built?;
        if !super::runs_hybrid(&actual) {
            return self.classically(super::runs_as(actual));
        }

        // The net's search, once no stopped search holds the player.
        let held = || match player.try_lock() {
            Ok(p) => Some(p),
            Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        };
        let Some(gpu) = super::wait_until(until, Some(&self.stop), held) else { return Ok(self.ended().unwrap_or("stop")) };
        // World 0 of a sampler is always a fresh draw of the proposal.
        let draw = |rng: &mut Rng| deals.sample(0, rng).expect("an informed deal");
        let worlds = anytime::Deals {
            draw: deals.informed().then_some(&draw as &(dyn Fn(&mut Rng) -> _ + Sync)),
            weigher: weigher.as_ref(),
            refill: deals.belief.is_some(),
        };
        let limits = Limits { stop: &self.stop, until, leader_worlds: req.worlds, threshold_z: req.threshold_z };
        let (beside, counted) = (Beside::default(), AtomicBool::new(false));
        // The opening has the figures of a search as short as itself.
        let lines = if fixed { req.worlds.unwrap_or(0).min(FIGURE_LINES) } else { FIGURE_LINES };
        std::thread::scope(|scope| {
            let figures = (lines > OPENING_WORLDS).then(|| scope.spawn(|| self.figures(&view, field, &deals, &opening, lines, &counted)));
            // Started by the net's search when its long phase begins.
            let thread = std::cell::OnceCell::new();
            let cpu = |have: u64| {
                thread.get_or_init(|| scope.spawn(|| self.beside(listed.clone(), &beside, &counted)));
                let (number, table) = &*beside.latest.lock().unwrap_or_else(|p| p.into_inner());
                table.clone().filter(|_| *number > have).map(|t| (*number, t))
            };
            // Every legal move comes in, unless the request names or counts them.
            let every_move = self.moves.is_empty() && req.width.is_none();
            let long = req.worlds.is_none().then_some(anytime::Beside { cpu: &cpu, every_move });
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                net_search(&gpu, data, &self.pos, &view, &opening, req, &self.matched, long, &worlds, &limits, &mut |r| self.post(&mark(r), &actual))
            }))
            .unwrap_or_else(|p| Err(anyhow::anyhow!("x-crab-internal {}", super::panic_text(&*p))));
            drop(gpu);
            let reason = match ran {
                Ok(r) => {
                    let reason = r.stop.unwrap_or("done");
                    // They are part of the fixed result.
                    if let Some(figures) = figures.filter(|_| fixed) {
                        super::wait_coarse(None, Some(&self.stop), || figures.is_finished().then_some(()));
                    }
                    self.post(&mark(&r), &actual);
                    Ok(reason)
                }
                Err(err) => {
                    crate::crab::retire_gpu(&err);
                    counted.store(true, Ordering::Relaxed);
                    let who = super::runs_as(actual);
                    match thread.get() {
                        None => self.classically(who),
                        // It has been running for a while: it only has to go on.
                        Some(running) => {
                            *beside.heir.lock().unwrap_or_else(|p| p.into_inner()) = Some(who);
                            self.inherit(&beside);
                            super::wait_coarse(until, Some(&self.stop), || running.is_finished().then_some(()));
                            Ok(self.ended().unwrap_or("done"))
                        }
                    }
                }
            };
            beside.stop.store(true, Ordering::Relaxed);
            counted.store(true, Ordering::Relaxed);
            reason
        })
    }

    /// The CPU's plain lines on one thread behind the rest, for the ply figures
    /// and tables alone, until `lines` of the leading move or `counted`. They
    /// are shown once they are all there, or as many as the opening's.
    fn figures(&self, view: &View, moves: Vec<(Action, i32)>, deals: &RootDeals, opening: &Report, lines: u64, counted: &AtomicBool) {
        // The net freezes the opening's as it needs it.
        let weigher = deals.weigher(&self.data);
        let sampler = |world: u64, rng: &mut Rng| deals.sample(world, rng);
        let settings = analysis::Settings {
            moves,
            matched: self.matched.clone(),
            threads: 1,
            seed: self.req.seed,
            interval: TABLES_EVERY,
            max_level: Some(0),
            plies: self.req.depth,
            sampler: deals.informed().then_some(&sampler as &analysis::RackSampler),
            weigher: weigher.as_ref(),
            summaries: self.tables(TABLES_EVERY),
            behind: true,
            ..analysis::Settings::default()
        };
        let limits = Limits { stop: counted, until: self.req.until(), leader_worlds: Some(lines), threshold_z: None };
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            analysis::analyze(&self.data.kwg, &self.data.klv, view, &settings, &limits, |r| {
                let all = r.stop == Some("worlds") || counted_lines(r) >= counted_lines(opening);
                if all && self.has_tables(r) && !counted.load(Ordering::Relaxed) {
                    self.count(Arc::new(r.clone()));
                }
            })
        }));
        if let Err(p) = ran {
            eprintln!("crab: this analysis keeps the ply figures of its first lines: x-crab-internal {}", super::panic_text(&*p).replace('\n', "; "));
        }
    }

    /// The CPU's analysis of a long run, on a thread of its own until
    /// `b.stop`: what the classical engine would do with the time. Once it has
    /// lines enough the ply figures are its own, those of the moves that come
    /// in later among them, and `counted` ends the thread that made them.
    fn beside(&self, moves: Vec<(Action, i32)>, b: &Beside, counted: &AtomicBool) {
        let req = Request { worlds: None, threshold_z: None, depth: None, summaries: self.tables(4 * TABLES_EVERY), interval_ms: 250, ..self.req.clone() };
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            super::classical(&self.data, &self.pos, &req, moves, req.width.unwrap_or(64), self.model, self.threads, &b.stop, req.start, None, true, &mut |r| {
                let r = Arc::new(r.clone());
                let mut latest = b.latest.lock().unwrap_or_else(|p| p.into_inner());
                *latest = (latest.0 + 1, Some(r.clone()));
                drop(latest);
                let plies = &r.lines[0].plies;
                let enough = plies.first().is_some_and(|p| p.iters >= FIGURE_LINES) && self.req.depth.is_none_or(|d| d <= plies.len());
                if enough && self.has_tables(&r) {
                    counted.store(true, Ordering::Relaxed);
                    self.count(r);
                }
                self.inherit(b);
            })
        }));
        if let Err(err) = ran.unwrap_or_else(|p| Err(anyhow::anyhow!("x-crab-internal {}", super::panic_text(&*p)))) {
            eprintln!("crab: this analysis goes on without the CPU's: {}", format!("{err:#}").replace('\n', "; "));
        }
    }

    /// After a GPU failure, answer with the CPU's table once its leader has
    /// [`TAKES_OVER_AT`] worlds.
    fn inherit(&self, b: &Beside) {
        let heir = b.heir.lock().unwrap_or_else(|p| p.into_inner());
        let table = b.latest.lock().unwrap_or_else(|p| p.into_inner()).1.clone();
        if let (Some(who), Some(r)) = (&*heir, table)
            && r.lines[0].worlds >= TAKES_OVER_AT
        {
            self.post(&r, who);
        }
    }

    /// crab-deep-v2's analysis on the time that is left. The table shown
    /// stays until this one has [`TAKES_OVER_AT`] worlds, or as many as the
    /// opening had if the net never answered, or all it may have.
    fn classically(&self, who: Who) -> Result<&'static str> {
        let enough = match &mut *self.shown.lock().unwrap_or_else(|p| p.into_inner()) {
            // The opening is this search's own work, and answers in its name.
            Some((opening, by)) if by.0 == super::ANALYSER => {
                *by = who.clone();
                opening.lines[0].worlds.min(8 * TAKES_OVER_AT)
            }
            _ => TAKES_OVER_AT,
        }.min(self.req.worlds.unwrap_or(u64::MAX));
        let req = Request { summaries: self.tables(TABLES_EVERY), ..self.req.clone() };
        let r = super::classical(&self.data, &self.pos, &req, self.moves.clone(), self.req.width.unwrap_or(64), self.model, self.threads,
            &self.stop, self.req.start, None, false, &mut |r| if r.lines[0].worlds >= enough { self.post(r, &who) })?;
        Ok(r.stop.unwrap_or("done"))
    }
}

/// The accumulating search on the hybrid's own device, replies and depth.
#[allow(clippy::too_many_arguments)]
fn net_search(
    player: &crate::crab::Crab, data: &Data, pos: &Position, view: &View, opening: &Report, req: &Request, matched: &[Action],
    beside: Option<anytime::Beside>, deals: &anytime::Deals, limits: &Limits, report: &mut dyn FnMut(&Report),
) -> Result<Report> {
    #[cfg(test)]
    if let Some(ran) = super::tests::hybrid_analysis::mocked(data, view, opening, req, matched, beside, deals, limits, report) {
        return ran;
    }
    #[cfg(feature = "spatial")]
    { player.spatial_analysis(&data.kwg, view, &pos.public(), opening, (req.multipv, req.seed, req.start, matched), beside, deals, limits, report) }
    #[cfg(not(feature = "spatial"))]
    {
        let _ = (player, data, pos, view, opening, req, matched, beside, deals, limits, report);
        anyhow::bail!("x-crab-weights-unavailable no neural player in this build")
    }
}

pub fn start(e: &mut Engine, req: Request, moves: Vec<(Action, i32)>, source: Source, mut sink: impl FnMut(&Report, &Position, &Who) + Send + 'static) -> Result<()> {
    let pos = e.position()?.clone();
    ensure!(pos.bag()? >= 8, "bad-position the hybrid searches bags 8 and up; use the classical analysis below that");
    debug_assert!(!req.classical_only());
    let model = req.rack_model.unwrap_or(e.rack_model);
    if super::uses_racknet(model) {
        crab_core::belief::multiset::resolve_in_background();
    }
    let data = e.data()?;
    let orphans = e.orphans.clone();
    let stop = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicBool::new(false));
    let (flag, finished) = (stop.clone(), done.clone());
    let limited = req.limited();
    let interval = Duration::from_millis(req.interval_ms.clamp(50, 60_000));
    let (shown, counted) = (Arc::new(Mutex::new(None)), Counted::default());
    let search = Search {
        matched: req.matched(&pos, &data)?, data: data.clone(), pos: pos.clone(), moves: moves.clone(), model, threads: req.threads.unwrap_or(e.threads),
        stop: stop.clone(), shown: shown.clone(), counted: counted.clone(), req: req.clone(),
    };
    let handle = super::clock::Prompt::spawn_ordinary(move || {
        let (tx, rx) = mpsc::channel();
        let searcher = super::clock::Prompt::spawn_ordinary(move || {
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| search.run(source)))
                .unwrap_or_else(|p| Err(anyhow::anyhow!("x-crab-internal {}", super::panic_text(&*p))));
            let _ = tx.send(ran.unwrap_or_else(|err| {
                eprintln!("crab: error: {}", format!("{err:#}").replace('\n', "; "));
                "error"
            }));
        });
        let until = req.until();
        // Shown until the opening has valued something.
        let first = unsearched(&data, &pos, &moves, req.width.unwrap_or(64), req.start);
        let current = || {
            let (mut r, who): (Report, Who) = shown.lock().unwrap_or_else(|p| p.into_inner()).clone()
                .unwrap_or_else(|| (first.clone(), (super::ANALYSER.to_string(), String::new())));
            let from = counted.lock().unwrap_or_else(|p| p.into_inner()).clone();
            complete(&mut r, from.as_deref(), req.depth);
            r.elapsed = req.start.elapsed();
            (r, who)
        };
        let mut tick = Instant::now() + interval;
        let reason = loop {
            // Precise only toward the time limit; a report tick or an
            // unlimited search sleeps.
            let wake = until.map_or(tick, |u| u.min(tick));
            let wait = if until.is_some_and(|u| u <= tick) { super::wait_until } else { super::wait_coarse };
            match wait(Some(wake), Some(&flag), || match rx.try_recv() {
                Ok(reason) => Some(reason),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => Some("error"),
            }) {
                Some(reason) => break reason,
                None if flag.load(Ordering::Relaxed) => break "stop",
                None if until.is_some_and(|u| Instant::now() >= u) => break "movetime",
                None => {
                    let (r, who) = current();
                    sink(&Report { stop: None, ..r }, &pos, &who);
                    tick = Instant::now() + interval;
                }
            }
        };
        let (r, who) = current();
        finished.store(true, Ordering::Release);
        sink(&Report { stop: Some(reason), ..r }, &pos, &who);
        // It ends within a wave of a stop. The player is its until then.
        orphans.lock().expect("orphans").push(searcher);
    });
    e.running = Some(super::Running { stop, done, handle, limited });
    Ok(())
}
