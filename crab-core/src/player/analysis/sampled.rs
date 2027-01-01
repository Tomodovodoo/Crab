//! The analysis with tiles in the bag: levels of worlds, each kept and
//! added to, and one estimate of every move from all of them.
//!
//! What is played next is [`next`]'s choice among every level and every move,
//! taken in pieces. No thread waits for another: more pieces are chosen as
//! soon as the queue runs low, though one world of the most careful levels
//! may take a thread minutes. Where the work is fixed ([`Run::fixed`]) two
//! pieces are under way at a time and each is chosen from the results of the
//! last but one, never from what happens to be done, so that it is the same
//! work on any number of threads.
use super::{
    Care, FEW, SEVEN, cap, deeper::Judged, Limits, Line, MIDGAME_PLIES, Phase, Reach, Report, Rule, Settings, Wake, Watch, doubt,
    evidence::{Apart, Estimate, RUNGS, combine},
    Searched, Summaries, leave_of, mix,
    playout::{self, Afterboard, Guess, Outcome, Table, Until},
    schedule,
    sums::{self, MP, Moments, SPREAD, Sums},
};
use crate::{
    Rack,
    belief::snis::{TracedLeave, Weigher, WorldBook},
    klv::Klv,
    movegen::{Kwg, Prepared, words::CommonReplies},
    player::{
        Candidate, DrawBag, Rng, View, count, draw_bag,
        next::{self, Aim, Offer, Part, Seen, Shares, Way, sizes, worth},
        plystats::{ArmStats, Summary},
        pre_endgame::state::Statics,
        shortlist,
    },
};
use std::{
    cell::Cell,
    collections::VecDeque,
    sync::{Arc, OnceLock, atomic::{AtomicBool, AtomicU64, Ordering}, mpsc},
    time::{Duration, Instant},
};

/// Every move of the first field gets this many first-level worlds before any
/// is judged, and every move that joins later so many.
pub const SCOUT: u64 = 16;
const LOOK: u64 = 4;
/// A long run lets in four times as many moves at a time, in order of static
/// equity, as soon as a look at them is cheap beside the work done. Within a
/// minute or so that is every legal move, exchanges included: no rack has as
/// many as this.
const MOVES: usize = 1 << 16;
/// Moves that keep the board after them, and those that keep what each ply of
/// their rollouts did: enough for any table, and no more memory than that.
const BOARDS: usize = 1 << 12;
const FIGURES: usize = 1 << 8;
/// The work of one piece, in static moves (25 microseconds each or so): at
/// first a twentieth of a second on 24 threads, then a small share of all
/// that was done, up to half a second or so for each thread.
const PIECE: f64 = 48_000.;
const SHARE: f64 = 1. / 256.;
const THREAD: f64 = 24_000.;
/// A world that takes more work than this, half a second, is a long one. Half
/// of the threads at most are at those, so that the others go on bringing
/// news.
const LONG: f64 = 20_000.;
/// Pieces under way at a time where the work is fixed.
const UNDER_WAY: usize = 2;
/// Rivals whose gaps are priced at every level.
const RIVALS: usize = 48;
/// First-level worlds of the leader from which deeper levels may start, if
/// the read of the opponent's rack is not complete before.
const READY: u64 = 2048;
/// Effective leaves from which that read goes by its exact weights.
const EXACT: f64 = 512.;
/// Deeper worlds dealt from the leaves scored by then, which costs nothing.
/// Later ones draw and score new leaves, for so few leaves have an error of
/// their own that no more worlds would take away.
const PARTICLES: u64 = 4096;
/// Where a sampler deals those particles.
const FROZEN_WORLDS: u64 = 1 << 62;
/// What scoring a leave costs, in static moves.
const LEAVE: f64 = 4.;

/// The first level's weights: how far the last move speaks for each world's
/// rack.
enum Weights {
    /// All alike.
    One,
    /// Still being read: the weights of all worlds so far may change with
    /// every piece.
    Reading(WorldBook),
    /// The read is made, and a world's weight depends on its rack alone.
    Made,
}

/// One move's results at one level.
#[derive(Default, Clone)]
struct Arm {
    sums: Sums,
    /// The first level's values, world by world, while their weights may
    /// still change.
    raw: Vec<[f32; 2]>,
    /// Worlds it holds or has under way.
    asked: u64,
    endgames: u64,
    proved: u64,
}

impl Arm {
    fn n(&self) -> u64 {
        self.sums.n()
    }

    /// Sums its raw values up again under the book's weights.
    fn weigh(&mut self, book: &WorldBook) {
        self.sums = Sums::default();
        for (w, x) in self.raw.iter().enumerate() {
            self.sums.add(book.weight(w as u32), x.map(f64::from));
        }
    }
}

/// One level: its rule and every move's worlds under it. World `w` is a pure
/// function of the seed, the level and `w`, and each move holds worlds
/// `0..n`, so any two moves are paired on their common prefix.
struct Level {
    rule: Rule,
    arms: Vec<Arm>,
    /// Work done and playouts it bought.
    cost: f64,
    playouts: u64,
    /// The work one playout should take, before any is done.
    guess: f64,
}

impl Level {
    /// Static moves one more world takes. A world is never free: from 18 tiles
    /// a turn searches no first reply after a move of four, and a level that
    /// costs nothing would be the best buy for ever.
    fn cost(&self) -> f64 {
        if self.playouts == 0 { self.guess } else { (self.cost / self.playouts as f64).max(1.) }
    }

    /// Match-point variance of a paired gap in an even game, and how many
    /// worlds that guess counts for against what was seen.
    fn usual(&self) -> (f64, f64) {
        (match self.rule {
            Rule::Plies(usize::MAX) => 0.2,
            Rule::Plies(_) => 0.06,
            Rule::On { .. } => 0.15,
            Rule::Reply { .. } => 0.008,
            Rule::Replies(_) => 0.02,
            Rule::Late { .. } => 0.2,
            Rule::Ending(_) => 0.1,
        }, 8.)
    }

    /// The sampling noise of a mean seen as `m`, with too few worlds to
    /// trust their own variance steadied by the usual one.
    fn seen(&self, m: Moments, scale: f64) -> Option<Seen> {
        let (var, weight) = self.usual();
        (m.k > 0.).then(|| Seen { mean: m.mean, noise: (weight * var * scale * scale + m.k * m.var) / (weight + m.k) / m.k })
    }

    /// A gap or a value that showed `seen` on `worlds` worlds, as a part whose
    /// size is `apart`.
    fn part(&self, seen: Option<Seen>, worlds: u64, asked: u64, apart: f64, scale: f64) -> Part {
        let each = seen.map_or_else(|| self.usual().0 * scale * scale, |s| s.noise * worlds as f64);
        Part { open: apart * apart, each, worlds: asked as f64 }
    }
}

/// How far a level's part usually lies apart between two moves, in match
/// points in an even game: the first level's from static equity. A run learns
/// its own from the moves it tries ([`next::learn`]).
pub(super) fn apart(rule: Rule, bag: usize) -> f64 {
    let at = |row| sizes::at(row, bag);
    match rule {
        Rule::Plies(_) => playout::static_spread(bag),
        Rule::On { from: MIDGAME_PLIES, .. } => at(sizes::FURTHER),
        Rule::On { .. } => at(sizes::TO_THE_END),
        Rule::Reply { .. } => at(sizes::REPLY),
        Rule::Late { .. } => at(sizes::LATE),
        Rule::Replies(n) => sizes::doubled(at(sizes::REPLIES), n),
        Rule::Ending(n) => sizes::doubled(at(sizes::ENDING), n),
    }
}

/// And what no level measures.
pub(super) const REST: f64 = 0.001;

/// What the worlds so far say of every move.
struct Verdict {
    /// The leader, which keeps its place until a rival beats it by one
    /// paired standard error.
    lead: usize,
    /// The leader first, then by gap, ties in static order.
    order: Vec<usize>,
    /// The leader's value less each move's.
    gaps: Vec<Estimate>,
    /// What each level showed of each gap (of the leader's value, for the
    /// leader).
    seen: Vec<[Option<Seen>; RUNGS]>,
    /// Each move's own value, for its error.
    own: Vec<Estimate>,
    scale: f64,
}

/// A move, as the workers need it.
struct Side<'k> {
    row: Candidate,
    /// The board after it, once a world asks.
    after: OnceLock<Afterboard<'k>>,
    keeps: bool,
    /// What the opponent makes of it, once a searched world asks.
    guess: OnceLock<Guess>,
}

/// One world for some of the moves.
struct Task<'k> {
    piece: u64,
    at: usize,
    level: usize,
    rule: Rule,
    world: u64,
    sides: Vec<(usize, Arc<Side<'k>>)>,
}

/// One world as some of the moves played it.
struct Played {
    world: u64,
    theirs: Rack,
    /// How the first level drew the rack.
    traced: Option<TracedLeave>,
    /// The first level's log W, a deeper one's weight.
    weight: f64,
    out: Vec<(usize, Outcome)>,
    /// The work all of it took.
    cost: f64,
}

struct Answer {
    piece: u64,
    at: usize,
    /// None: cut short. An error is a worker's panic.
    played: std::thread::Result<Option<Played>>,
}

/// A piece of work under way.
struct Piece {
    number: u64,
    level: usize,
    answers: Vec<Option<Played>>,
    left: usize,
    cost: f64,
    /// Of long worlds.
    long: bool,
}

/// How many worlds of one level some of the moves go on to.
#[derive(Debug)]
struct Plan {
    level: usize,
    targets: Vec<(usize, u64)>,
}

/// All that the workers share. Nothing in it changes a result but the read,
/// which is made once, before the first task that needs it is given.
struct Work<'a, 'k> {
    kwg: &'k Kwg,
    klv: &'k Klv,
    view: &'a View,
    prepared: Prepared<'k>,
    sampler: Option<&'a super::RackSampler<'a>>,
    weigher: Option<&'a Weigher<'a>>,
    gate: Option<&'a (dyn Fn() + Sync)>,
    pool: Vec<u8>,
    /// The opponent's racks by weight, where every one is known.
    racks: Option<crate::belief::late::Sampler>,
    /// How any leave weighs once the read is made, and what a particle does.
    read: OnceLock<(WorldBook, f64)>,
    seed: u64,
    bag: usize,
    replies: Searched,
    plies: usize,
    /// Rollouts played, those of a world under way and of a reply's search
    /// included.
    rolls: AtomicU64,
    /// What the threads know of the lanes, where the tiles are few enough:
    /// made by the first thread.
    statics: Option<OnceLock<Statics>>,
}

impl<'k> Work<'_, 'k> {
    /// A thread's board, if the threads share what they know of its lanes.
    fn table(&self) -> Option<Table<'_>> {
        let statics = self.statics.as_ref()?.get_or_init(|| Statics::eager(self.view));
        Some(Table::new(self.kwg, self.klv, self.view, &self.prepared, statics))
    }

    fn after(&self, side: &Side<'k>) -> Afterboard<'k> {
        let make = || playout::afterboard(self.kwg, &self.view.board, &self.prepared, side.row.action);
        if side.keeps { side.after.get_or_init(make).clone() } else { make() }
    }

    /// The other rack and the bag of a world, with its weight and the work of
    /// finding them. The first level draws from what the rack model gives
    /// each leave and says how the last move weighs it. A deeper one draws
    /// racks that weigh alike, from the read the first level made.
    fn deal(&self, first: bool, world: u64, rng: &mut Rng) -> (Rack, DrawBag, Option<TracedLeave>, f64, f64) {
        let dealt = |rack: Rack, rng: &mut Rng| (rack, draw_bag(&self.view.unseen, &rack, rng));
        if let Some(racks) = &self.racks {
            let (theirs, bag) = dealt(racks.draw(rng), rng);
            return (theirs, bag, None, if first { 0. } else { 1. }, 0.);
        }
        let Some(sampler) = self.sampler else {
            let (theirs, bag) = playout::deal_uniform(&self.pool, self.view.opponent_rack_size, rng);
            return (theirs, bag, None, if first { 0. } else { 1. }, 0.);
        };
        let weigher = self.weigher.filter(|w| !w.likelihood.unit());
        // World 0 of a sampler is always a new draw.
        let new = |rng: &mut Rng| sampler(0, rng).expect("a sampler deals every world");
        let log_w = |t: &TracedLeave| if t.scored && let Some(w) = weigher {
            (t.log_ratio + w.likelihood.log_psi(&t.leave), LEAVE)
        } else {
            (t.log_ratio, 0.)
        };
        if first {
            let t = new(rng);
            let (weight, cost) = log_w(&t);
            let (theirs, bag) = dealt(t.rack, rng);
            return (theirs, bag, Some(t), weight, cost);
        }
        let read = self.read.get().filter(|_| weigher.is_some_and(|w| w.frozen.get().is_some()));
        let Some((read, usual)) = read else {
            let (theirs, bag) = dealt(new(rng).rack, rng);
            return (theirs, bag, None, 1., 0.);
        };
        if world < PARTICLES {
            let t = sampler(FROZEN_WORLDS + world, rng).expect("a sampler deals every world");
            let (theirs, bag) = dealt(t.rack, rng);
            return (theirs, bag, None, *usual, 0.);
        }
        // Draws are kept as often as they weigh, up to a most, and one that
        // weighs more counts for more.
        const TRIES: usize = 64;
        let most = 4. * usual;
        let mut cost = 0.;
        for n in 1.. {
            let t = new(rng);
            let (log_w, one) = log_w(&t);
            let w = read.weigh(log_w);
            cost += one;
            if (rng.next() >> 11) as f64 / (1u64 << 53) as f64 * most < w || n == TRIES {
                let (theirs, bag) = dealt(t.rack, rng);
                return (theirs, bag, None, usual * (w / most).max(1.), cost);
            }
        }
        unreachable!("the last try is kept")
    }

    fn play(&self, task: &Task<'k>, until: Until<'_>, table: Option<&mut Table<'_>>) -> Option<Played> {
        let salt = mix(self.seed ^ (task.level as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
        let mut rng = Rng::new(mix(salt ^ task.world.wrapping_mul(0xd1342543de82ef95)));
        let (theirs, bag, traced, weight, cost) = self.deal(task.level == 0, task.world, &mut rng);
        let stream = rng.next();
        let mut replies: Option<CommonReplies> = None;
        let mut out = Vec::with_capacity(task.sides.len());
        let mut player = playout::Player {
            kwg: self.kwg, klv: self.klv, until, plies: self.plies, bag: self.bag, replies: self.replies, guess: None, rolls: &self.rolls, cost, table,
        };
        for (i, side) in &task.sides {
            let (board, prepared, dirty) = self.after(side);
            let c = &side.row;
            let mut state = playout::root(self.kwg, self.view, board, prepared, theirs, bag.own_ends());
            let mut rng = Rng(stream);
            let mut leaves = [[0; 27]; 2];
            leaves[0] = state.advance(c.action, c.score, c.action.consumed(), &mut rng);
            let plain = matches!(task.rule, Rule::Plies(2..));
            // Static replies share the opponent's move list across the moves
            // of a world.
            let first = (plain && !state.terminal && !state.bag.is_empty()).then(|| {
                let r = replies.get_or_insert_with(|| CommonReplies::new(&state.racks[1], self.klv));
                let top = r.best(&state.prepared, state.bag.len(), dirty.0);
                (top.action, top.score)
            });
            if matches!(task.rule, Rule::Reply { ply: 1, .. } | Rule::Replies(_)) {
                player.guess = Some(side.guess.get_or_init(|| Guess::of(self.kwg, self.klv, self.view, c.action)));
            }
            player.start(c.action);
            // A world the stop or the time limit reached is dropped, so a
            // level's values never depend on when it was interrupted.
            out.push((*i, player.world(state, leaves, rng, first, task.rule, stream)?));
            if until.over() {
                return None;
            }
        }
        Some(Played { world: task.world, theirs, traced, weight, out, cost: player.cost })
    }
}

/// The threads at work, and the way to them and back.
struct Crew<'c, 'k> {
    tasks: crossbeam_channel::Sender<Task<'k>>,
    answers: mpsc::Receiver<Answer>,
    /// Set, it cuts short all that is under way.
    home: &'c AtomicBool,
}

/// Runs `body` with a crew on every thread of `workers`, which goes home when
/// it returns.
fn with_crew<'k, R>(work: &Arc<Work<'_, 'k>>, workers: &rayon::ThreadPool, limits: &Limits, body: impl FnOnce(&Crew<'_, 'k>) -> R) -> R {
    let home = &AtomicBool::new(false);
    let until = Until { stop: limits.stop, home, deadline: limits.until.unwrap_or_else(|| Instant::now() + Duration::from_secs(365 * 86_400)) };
    let (tasks, take) = crossbeam_channel::unbounded::<Task<'k>>();
    let (send, answers) = mpsc::channel();
    workers.in_place_scope(|scope| {
        for _ in 0..workers.current_num_threads() {
            let (work, take, send) = (work.clone(), take.clone(), send.clone());
            scope.spawn(move |_| {
                let mut table = work.table();
                for task in &take {
                    if let Some(gate) = work.gate {
                        gate();
                    }
                    let played = if until.over() {
                        Ok(None)
                    } else {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work.play(&task, until, table.as_mut())))
                    };
                    if send.send(Answer { piece: task.piece, at: task.at, played }).is_err() {
                        break;
                    }
                }
            });
        }
        drop((take, send));
        /// Sends the crew home however `body` ends.
        struct Home<'h>(&'h AtomicBool);
        impl Drop for Home<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        let _home = Home(home);
        body(&Crew { tasks, answers, home })
    })
}

pub(super) struct Run<'a, 'k> {
    work: Arc<Work<'a, 'k>>,
    settings: Settings<'a>,
    sides: Vec<Arc<Side<'k>>>,
    /// Moves of the first field.
    field: usize,
    /// The candidates are every legal move.
    whole: bool,
    stats: Vec<ArmStats>,
    levels: Vec<Level>,
    weights: Weights,
    /// What another search's worlds say of each move, in place of the first
    /// level: its value, and its own half of the noise of a gap.
    given: Option<Vec<Seen>>,
    /// The usual figures, and those of this position.
    usual: Apart,
    apart: Apart,
    /// The least and the most work of a piece.
    piece: [f64; 2],
    /// The caller asks for so much work and not for so much time: then the
    /// same work must give the same answer.
    fixed: bool,
    shares: Shares,
    statics: Vec<f64>,
    lead: usize,
    /// Pieces given so far, and those not summed up yet.
    pieces: u64,
    under_way: VecDeque<Piece>,
    /// Long worlds that wait for their turn, and how many are under way.
    later: VecDeque<Task<'k>>,
    long: usize,
    /// Values summed up.
    values: u64,
    start: Instant,
    /// When a report last carried the summaries.
    summed: Cell<Option<Instant>>,
}

impl<'a, 'k> Run<'a, 'k> {
    pub(super) fn new(kwg: &'k Kwg, klv: &'k Klv, view: &'a View, settings: Settings<'a>, candidates: Vec<Candidate>, whole: bool, start: Instant) -> Self {
        let bag = count(&view.unseen) - view.opponent_rack_size;
        let replies = Searched::of(bag, settings.turn);
        let rules = match settings.plies {
            // SIU's depth counts replies; a rule counts the root move too.
            Some(p) => vec![Rule::Plies(p.max(1) + 1)],
            None => schedule(bag, settings.turn),
        };
        // One level alone leaves all the others would have found.
        let mut usual = Apart { parts: [0.; RUNGS], rest: if settings.plies.is_some() { doubt(bag, 0.5) } else { REST } };
        for (part, &rule) in usual.parts.iter_mut().zip(&rules) {
            *part = apart(rule, bag);
        }
        let weights = match settings.weigher.filter(|w| settings.racks.is_none() && !w.likelihood.unit()) {
            None => Weights::One,
            Some(w) if w.frozen.get().is_some() => Weights::Made,
            Some(w) => Weights::Reading(w.book()),
        };
        let work = Work {
            kwg, klv, view,
            prepared: Prepared::new(kwg, &view.board),
            sampler: settings.sampler,
            weigher: settings.weigher,
            gate: settings.gate,
            pool: playout::tiles(&view.unseen),
            racks: settings.racks.map(|r| r.sampler()),
            read: OnceLock::new(),
            seed: settings.seed,
            bag,
            replies,
            plies: if let Rule::Plies(p) = rules[0] { p } else { MIDGAME_PLIES },
            rolls: AtomicU64::new(0),
            statics: Statics::fits(view).then(OnceLock::new),
        };
        let mut run = Self {
            work: Arc::new(work),
            sides: Vec::new(),
            field: candidates.len(),
            whole,
            stats: Vec::new(),
            levels: rules.iter().map(|&rule| Level { rule, arms: Vec::new(), cost: 0., playouts: 0, guess: guess(rule, bag, replies) }).collect(),
            weights,
            given: None,
            usual,
            apart: usual,
            piece: [PIECE, PIECE.max(THREAD * settings.threads as f64)],
            fixed: false,
            shares: Shares::default(),
            statics: Vec::new(),
            settings,
            lead: 0,
            pieces: 0,
            under_way: VecDeque::new(),
            later: VecDeque::new(),
            long: 0,
            values: 0,
            start,
            summed: Cell::new(None),
        };
        run.tell_read();
        run.admit(candidates);
        // A user's list comes in any order: start from its best static move.
        run.lead = (0..run.statics.len()).rev().max_by(|&a, &b| run.statics[a].total_cmp(&run.statics[b])).expect("a move");
        run
    }

    /// The workers may go by the read, once it is made.
    fn tell_read(&self) {
        if matches!(self.weights, Weights::Made) && let Some(p) = self.work.weigher.and_then(|w| w.frozen.get()) {
            self.work.read.get_or_init(|| {
                let book = WorldBook::after(p);
                let usual = book.weigh(p.log_w);
                (book, usual)
            });
        }
    }

    fn admit(&mut self, more: Vec<Candidate>) {
        for row in more {
            self.sides.push(Arc::new(Side { row, after: OnceLock::new(), keeps: self.sides.len() < BOARDS, guess: OnceLock::new() }));
        }
        let n = self.sides.len();
        self.stats.resize_with(n.min(FIGURES), ArmStats::default);
        for l in &mut self.levels {
            l.arms.resize_with(n, Arm::default);
        }
        let view = self.work.view;
        self.statics = playout::static_values(view.scores[0] - view.scores[1], self.work.bag, self.sides.iter().map(|s| s.row.prior));
    }

    /// The work done so far.
    fn done(&self) -> f64 {
        self.levels.iter().map(|l| l.cost).sum()
    }

    /// The work of the next piece.
    fn size(&self) -> f64 {
        (self.done() * SHARE).clamp(self.piece[0], self.piece[1])
    }

    /// Let more moves in once so much is done that a look at them is cheap.
    fn widen(&mut self) -> bool {
        let have = self.sides.len();
        let width = (4 * have).min(MOVES);
        let look = (width.saturating_sub(have) as u64 * LOOK) as f64 * self.levels[0].cost();
        if self.whole || width <= have || !self.settings.widen || !self.settings.moves.is_empty() || !next::cheap(look, self.done()) {
            return false;
        }
        let mut all = shortlist(self.work.kwg, self.work.klv, self.work.view, width + 1);
        self.whole = all.len() <= width;
        all.truncate(width);
        // A longer list starts with the shorter one.
        let more = all.split_off(have.min(all.len()));
        let grew = !more.is_empty();
        self.admit(more);
        grew
    }

    /// Each level's sight of a gap (`other` given) or of a move's own value.
    fn seen(&self, lead: usize, other: Option<usize>, scale: f64) -> [Option<Seen>; RUNGS] {
        let mut out = [None; RUNGS];
        for (t, (l, out)) in self.levels.iter().zip(&mut out).enumerate() {
            if let (0, Some(given)) = (t, &self.given) {
                let a = given[lead];
                *out = Some(other.map_or(a, |o| Seen { mean: a.mean - given[o].mean, noise: a.noise + given[o].noise }));
            } else if l.arms[lead].n() > 0 && other.is_none_or(|o| l.arms[o].n() > 0) {
                *out = l.seen(l.arms[lead].sums.moments(other.map(|o| &l.arms[o].sums), MP), scale);
            }
        }
        out
    }

    /// Every move's gap to `lead`, with what each level showed of it.
    fn gaps(&self, lead: usize, scale: f64) -> (Vec<Estimate>, Vec<[Option<Seen>; RUNGS]>) {
        let apart = self.apart.times(scale);
        (0..self.sides.len()).map(|a| {
            if a == lead {
                return (Estimate::default(), self.seen(lead, None, scale));
            }
            let seen = self.seen(lead, Some(a), scale);
            (combine(self.statics[lead] - self.statics[a], &seen, &apart), seen)
        }).unzip()
    }

    /// How far each level may move a move's own value. Rollouts share more of
    /// their error between moves than within one, so what a level adds may be
    /// twice as far from nothing.
    fn own_apart(&self, scale: f64) -> Apart {
        let mut apart = self.apart.times(2. * scale);
        apart.parts[0] = 0.2;
        apart
    }

    /// A move's own value.
    fn own(&self, arm: usize) -> Estimate {
        let scale = playout::scale(self.statics[arm]);
        combine(self.statics[arm], &self.seen(arm, None, 2. * scale), &self.own_apart(scale))
    }

    /// How far each level's part lies apart here, from the moves tried on it.
    fn learn(&mut self, lead: usize, seen: &[[Option<Seen>; RUNGS]], scale: f64) {
        for t in 0..self.levels.len() {
            let off = |a: usize| if t == 0 { self.statics[lead] - self.statics[a] } else { 0. };
            self.apart.parts[t] = next::learn(self.usual.parts[t], seen.iter().enumerate().filter(|(a, _)| *a != lead).filter_map(|(a, s)| {
                s[t].map(|s| Seen { mean: (s.mean - off(a)) / scale, noise: s.noise / (scale * scale) })
            }));
        }
    }

    fn judge(&mut self) -> Verdict {
        let n = self.sides.len();
        let scale = playout::scale(self.own(self.lead).mean);
        let mut lead = self.lead;
        let (_, seen) = self.gaps(lead, scale);
        self.learn(lead, &seen, scale);
        let valued = |a: usize| self.given.is_some() || self.levels[0].arms[a].n() > 0;
        let own: Vec<Estimate> = (0..n).map(|a| self.own(a)).collect();
        let (mut gaps, mut seen) = self.gaps(lead, scale);
        // Pairs share different prefixes, so a new leader is checked
        // against the field again.
        for _ in 0..8 {
            let ahead = (0..n)
                .filter(|&a| a != lead && valued(a) && gaps[a].mean < -gaps[a].noise.sqrt())
                .min_by(|&a, &b| gaps[a].mean.total_cmp(&gaps[b].mean));
            let Some(a) = ahead else { break };
            lead = a;
            (gaps, seen) = self.gaps(lead, scale);
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            (b == lead).cmp(&(a == lead)).then(valued(b).cmp(&valued(a))).then_with(|| {
                if valued(a) { gaps[a].mean.total_cmp(&gaps[b].mean) } else { std::cmp::Ordering::Equal }
            }).then(a.cmp(&b))
        });
        self.lead = lead;
        Verdict { lead, order, gaps, seen, own, scale }
    }

    /// A move's worlds at every level.
    fn worlds(&self, arm: usize) -> u64 {
        self.levels.iter().map(|l| l.arms[arm].n()).sum()
    }

    /// The fewest worlds a move goes on by at a level, and the most in a
    /// piece shared by `moves`.
    fn batch(&self, level: usize, moves: usize) -> [u64; 2] {
        let cost = self.levels[level].cost();
        let least = if level == 0 { SCOUT } else { (self.size() / 2. / cost).clamp(2., 8.) as u64 };
        [least, ((self.size() / (moves as f64 * cost)) as u64).max(least)]
    }

    /// Whether deeper levels may start: they deal from the first one's read
    /// of the opponent's rack.
    fn ready(&self, lead: usize) -> bool {
        match &self.weights {
            Weights::Reading(book) if self.given.is_none() => {
                let n = self.levels[0].arms[lead].n();
                n >= READY || n >= 256 && book.unit()
            }
            _ => true,
        }
    }

    /// The next piece of work. `None` where nothing may be started: with a
    /// number of worlds to play, once they are all under way.
    fn plan(&mut self, v: &Verdict, limits: &Limits) -> Option<Plan> {
        let lead = v.lead;
        let asked = |t: usize, a: usize| self.levels[t].arms[a].asked;
        // Never run past an iteration limit, even in the first piece.
        let under_way = (0..self.levels.len()).map(|t| asked(t, lead)).sum::<u64>();
        let room = limits.leader_worlds.map_or(u64::MAX, |n| n.max(1).saturating_sub(under_way));
        if self.given.is_none() {
            let scout = SCOUT.min(room.saturating_add(asked(0, lead)));
            let enough = |a: usize| if a < self.field { scout } else { scout.min(LOOK) };
            let short = (0..self.sides.len()).filter(|&a| asked(0, a) < enough(a)).map(|a| asked(0, a)).min();
            if let Some(least) = short {
                // In small steps, so that the shortest search on the busiest
                // machine has an answer from worlds.
                let next = (2 * least).max(2);
                let targets = (0..self.sides.len()).map(|a| (a, next.min(enough(a)))).filter(|&(a, n)| n > asked(0, a)).collect();
                return Some(Plan { level: 0, targets });
            }
        }
        if room == 0 {
            return None;
        }
        let from = usize::from(self.given.is_some());
        let last = self.settings.max_level.unwrap_or(if limits.leader_worlds.is_some() { 0 } else { usize::MAX }).min(self.levels.len() - 1);
        let last = if self.ready(lead) { last } else { 0 };
        let rivals: Vec<usize> = v.order[1..].iter().copied().take(RIVALS).collect();

        // A level never tried on the leader gets a look as soon as that is
        // cheap, whatever it seems worth.
        let close = &rivals[..rivals.len().min(2)];
        let new = (from.max(1)..=last).filter(|&t| asked(t, lead) == 0 && self.open(t)).find(|&t| {
            let look = (self.batch(t, 3)[0] * (1 + close.len() as u64)) as f64 * self.levels[t].cost();
            next::cheap(look, self.done())
        });
        if let Some(level) = new {
            let n = self.batch(level, 3)[0].min(room);
            let targets = close.iter().copied().chain([lead]).filter(|&a| asked(level, a) < n).map(|a| (a, n)).collect();
            return Some(Plan { level, targets });
        }

        // Beside another search only the choice counts.
        let aim = self.shares.next(|aim| aim == Aim::Choice || self.given.is_none());
        let plan = match aim {
            Aim::Choice => self.for_the_choice(v, &rivals, from..=last, room),
            Aim::Values => None,
            Aim::Field => self.for_the_field(v),
        };
        let plan = plan.or_else(|| self.for_the_table(v, from..=last, room))?;
        let level = &self.levels[plan.level];
        self.shares.give(aim, plan.targets.iter().map(|&(a, n)| (n - level.arms[a].asked) as f64).sum::<f64>() * level.cost());
        Some(plan)
    }

    /// The work that lowers the expected loss of playing the leader the most.
    fn for_the_choice(&self, v: &Verdict, rivals: &[usize], levels: std::ops::RangeInclusive<usize>, room: u64) -> Option<Plan> {
        // Batches are priced up to this many times the least.
        const BULK: f64 = 8192.;
        let (lead, apart, first) = (v.lead, self.apart.times(v.scale), *levels.start());
        let mut offers = Vec::with_capacity(rivals.len() * RUNGS);
        let ways: Vec<Way> = levels.map(|t| {
            let l = &self.levels[t];
            let (held, cost) = (l.arms[lead].asked, l.cost());
            offers.extend(rivals.iter().filter(|_| self.open(t)).map(|&a| {
                let (both, mine) = (l.arms[a].n().min(l.arms[lead].n()), l.arms[a].asked);
                Offer {
                    way: t - first,
                    rival: a,
                    gap: v.gaps[a].mean,
                    part: l.part(v.seen[a][t], both, mine.min(held), apart.parts[t], v.scale),
                    held: mine as f64,
                    cost,
                }
            }));
            let least = self.batch(t, 2)[0].max(held / 8).min(room) as f64;
            Way { lead: held as f64, cost, batch: [least, (least * BULK).min(room as f64)] }
        }).collect();
        let choice = next::choose(&ways, &offers)?;
        let level = choice.way + first;
        let arms = &self.levels[level].arms;
        // The first part of it, if it is more than one piece.
        let [_, most] = self.batch(level, choice.rivals.len() + 1);
        let held = arms[lead].asked;
        let to = |a: usize, n: u64| sums::whole(n.min(arms[a].asked + most)).min(held.saturating_add(room)).max(arms[a].asked);
        let top = to(lead, (choice.worlds as u64).max(held));
        let targets: Vec<(usize, u64)> = choice.rivals.iter().map(|&a| (a, to(a, top.min(choice.worlds as u64)))).chain([(lead, top)]).filter(|&(a, n)| n > arms[a].asked).collect();
        (!targets.is_empty()).then_some(Plan { level, targets })
    }

    /// The work that takes the most off the error of a value shown.
    fn for_the_table(&self, v: &Verdict, levels: std::ops::RangeInclusive<usize>, room: u64) -> Option<Plan> {
        let held = |t: usize, a: usize| self.levels[t].arms[a].asked;
        let shown = &v.order[..v.order.len().min(self.settings.multipv.max(1))];
        let mut best = (f64::NEG_INFINITY, *levels.start(), v.lead);
        for &a in shown {
            let scale = playout::scale(self.statics[a]);
            let (apart, seen) = (self.own_apart(scale), self.seen(a, None, 2. * scale));
            for t in levels.clone().filter(|&t| self.open(t)) {
                let l = &self.levels[t];
                let part = l.part(seen[t], l.arms[a].n(), held(t, a), apart.parts[t], 2. * scale);
                let more = self.batch(t, 2)[0].max(held(t, a) / 8) as f64;
                let worth = worth(0., part.moved(part.worlds + more), more * l.cost());
                if worth > best.0 {
                    best = (worth, t, a);
                }
            }
        }
        let (_, level, a) = best;
        let [least, most] = self.batch(level, 2);
        let limit = held(level, v.lead).saturating_add(room);
        let to = sums::whole(held(level, a) + (held(level, a) / 8).clamp(least, most)).min(limit);
        // The leader too: pairs need both.
        let mut targets = vec![(v.lead, to)];
        if a != v.lead {
            targets.insert(0, (a, to));
        }
        targets.retain(|&(a, n)| n > held(level, a));
        (!targets.is_empty()).then_some(Plan { level, targets })
    }

    /// More first-level worlds for the moves that have the fewest.
    fn for_the_field(&self, v: &Verdict) -> Option<Plan> {
        let asked = |a: usize| self.levels[0].arms[a].asked;
        let least = v.order[1..].iter().map(|&a| asked(a)).min()?;
        let to = sums::whole((2 * least).max(LOOK)).min(asked(v.lead));
        let mut left = self.size() / self.levels[0].cost();
        let targets: Vec<(usize, u64)> = v.order[1..].iter().map(|&a| (a, to)).filter(|&(a, n)| n > asked(a)).take_while(|&(a, n)| {
            let some = left > 0.;
            left -= (n - asked(a)) as f64;
            some
        }).collect();
        (!targets.is_empty()).then_some(Plan { level: 0, targets })
    }

    /// Adds the worlds that take the matched moves as far as any other move
    /// goes at this level, in the same piece.
    fn keep_up(&self, plan: &mut Plan) {
        if self.settings.matched.is_empty() {
            return;
        }
        let asked = self.levels[plan.level].arms.iter().map(|a| a.asked);
        let top = asked.chain(plan.targets.iter().map(|t| t.1)).max().unwrap_or(0);
        for a in (0..self.sides.len()).filter(|&a| self.settings.matched.contains(&self.sides[a].row.action)) {
            match plan.targets.iter_mut().find(|t| t.0 == a) {
                Some(t) => t.1 = top,
                None => plan.targets.push((a, top)),
            }
        }
    }

    /// Gives a piece to the crew.
    fn give(&mut self, mut plan: Plan, crew: &Crew<'_, 'k>) {
        self.keep_up(&mut plan);
        if plan.level > 0 {
            self.fix_read();
        }
        let level = &mut self.levels[plan.level];
        let rows: Vec<(usize, u64, u64)> = plan.targets.iter().map(|&(a, n)| (a, level.arms[a].asked, n)).filter(|r| r.1 < r.2).collect();
        let low = rows.iter().map(|r| r.1).min().unwrap_or(0);
        let high = rows.iter().map(|r| r.2).max().unwrap_or(0);
        // A searched game is a task of its own, but with a move that keeps up
        // a whole world is one, so that a stop cuts all its moves short alike.
        // The first worlds come in small tasks, so that the shortest search on
        // the busiest machine still values its leading moves.
        let alone = if self.settings.matched.is_empty() { 1 } else { rows.len().max(1) };
        let together = if !matches!(level.rule, Rule::Plies(_)) { alone } else if low == 0 { 8 } else { 64 };
        self.pieces += 1;
        let long = !self.fixed && level.cost() > LONG;
        let mut answers = Vec::new();
        for world in low..high {
            for some in rows.chunks(together) {
                let sides: Vec<_> = some.iter().filter(|r| (r.1..r.2).contains(&world)).map(|r| (r.0, self.sides[r.0].clone())).collect();
                if !sides.is_empty() {
                    let task = Task { piece: self.pieces, at: answers.len(), level: plan.level, rule: level.rule, world, sides };
                    answers.push(None);
                    if long {
                        self.later.push_back(task);
                    } else {
                        crew.tasks.send(task).expect("the crew is at work");
                    }
                }
            }
        }
        let cost = rows.iter().map(|r| (r.2 - r.1) as f64).sum::<f64>() * level.cost();
        for (a, _, n) in rows {
            level.arms[a].asked = n;
        }
        self.under_way.push_back(Piece { number: self.pieces, level: plan.level, left: answers.len(), answers, cost, long });
        self.go_long(crew);
    }

    /// Gives long worlds out while there is room for them.
    fn go_long(&mut self, crew: &Crew<'_, 'k>) {
        while self.long < self.settings.threads.div_ceil(2) && let Some(task) = self.later.pop_front() {
            self.long += 1;
            crew.tasks.send(task).expect("the crew is at work");
        }
    }

    /// Whether more work may be chosen at a level: not at a long one while
    /// enough of those wait.
    fn open(&self, level: usize) -> bool {
        self.later.len() < self.settings.threads || self.levels[level].cost() <= LONG
    }

    fn take(&mut self, answer: Answer) {
        let piece = self.under_way.iter_mut().find(|p| p.number == answer.piece).expect("a piece under way");
        piece.left -= 1;
        self.long -= usize::from(piece.long);
        piece.answers[answer.at] = answer.played.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
    }

    /// Whether the crew can do with another piece.
    fn wanted(&self, crew: &Crew<'_, '_>) -> bool {
        if self.fixed {
            return self.under_way.len() < UNDER_WAY;
        }
        // Half of the last one must last until the next is chosen.
        let last = self.under_way.back().map_or(0, |p| p.answers.len());
        crew.tasks.len() < self.settings.threads.max(last / 2)
    }

    /// A piece that is done and may be summed up: the oldest where the work
    /// is fixed, else the oldest of its level, whose worlds come in order.
    fn settled(&self) -> Option<usize> {
        let mut waiting = 0u32;
        for (at, p) in self.under_way.iter().enumerate() {
            if p.left == 0 && waiting & 1 << p.level == 0 {
                return Some(at);
            }
            if self.fixed {
                return None;
            }
            waiting |= 1 << p.level;
        }
        None
    }

    /// Sums up a piece: each move's unbroken run of finished worlds.
    fn sum_up(&mut self, at: usize) {
        let piece = self.under_way.remove(at).expect("a piece under way");
        let played = || piece.answers.iter().flatten();
        let first = piece.level == 0;
        if first && let Weights::Reading(book) = &mut self.weights {
            let (mut fresh, mut log_w) = (Vec::new(), Vec::new());
            for p in played() {
                if p.world == (book.len() + fresh.len()) as u64 && let Some(t) = p.traced {
                    fresh.push(t);
                    log_w.push(p.weight);
                }
            }
            if !fresh.is_empty() {
                book.record(&fresh, &log_w);
                if book.settle() {
                    self.levels[0].arms.iter_mut().for_each(|a| a.weigh(book));
                }
            }
        }
        let level = &mut self.levels[piece.level];
        for p in played() {
            let weight = match &self.weights {
                _ if !first => p.weight,
                Weights::One => 1.,
                Weights::Reading(book) if p.world < book.len() as u64 => book.weight(p.world as u32),
                Weights::Reading(_) => continue,
                Weights::Made => self.work.read.get().map_or(1., |(book, _)| book.weigh(p.weight)),
            };
            let each = p.cost / p.out.len().max(1) as f64;
            for (i, o) in &p.out {
                let arm = &mut level.arms[*i];
                if arm.n() != p.world {
                    continue;
                }
                let x = [o.mp as f32, o.spread as f32];
                arm.sums.add(weight, x.map(f64::from));
                if first {
                    if matches!(self.weights, Weights::Reading(_)) {
                        arm.raw.push(x);
                    }
                    if let Some(stats) = self.stats.get_mut(*i) {
                        stats.add(&o.trace, &p.theirs);
                    }
                }
                arm.endgames += u64::from(o.endgame);
                arm.proved += u64::from(o.proved);
                level.cost += each;
                level.playouts += 1;
                self.values += 1;
            }
        }
        // All the leaves the time allows are scored.
        if let (Weights::Reading(_), Some(w)) = (&self.weights, self.work.weigher)
            && w.likelihood.cached() >= w.likelihood.most()
        {
            self.fix_read();
        }
    }

    /// Makes the read of the opponent's rack from the worlds so far: how a
    /// rack weighs changes no more, and every deeper world is dealt by it.
    /// The first level goes on to draw and score new racks.
    fn fix_read(&mut self) {
        let Weights::Reading(book) = &mut self.weights else { return };
        let weigher = self.work.weigher.expect("only a weigher's worlds are read");
        book.trust(EXACT);
        // Not where no rack could have played the last move, or it says
        // nothing: there all worlds weigh alike.
        weigher.freeze_now(book);
        for arm in &mut self.levels[0].arms {
            arm.weigh(book);
            arm.raw = Vec::new();
        }
        if weigher.likelihood.impossible() {
            // Tells the caller, and scores no more.
            weigher.cap(book);
        }
        self.weights = Weights::Made;
        self.tell_read();
    }

    /// Goes by another search's worlds in place of the first level's.
    pub(super) fn know(&mut self, given: Vec<Seen>) {
        assert_eq!(given.len(), self.sides.len(), "a figure for each move");
        if self.given.is_none() {
            self.lead = (0..given.len()).rev().max_by(|&a, &b| given[a].mean.total_cmp(&given[b].mean)).expect("a move");
        }
        self.given = Some(given);
    }

    /// More worlds of the further levels, about `work` of them.
    pub(super) fn deepen(&mut self, limits: &Limits, workers: &rayon::ThreadPool, work: f64) -> bool {
        assert!(self.given.is_some(), "nothing known of the moves");
        let end = self.done() + work;
        self.piece = [(2. * work / self.sides.len() as f64).min(PIECE); 2];
        self.fixed = true;
        with_crew(&self.work.clone(), workers, limits, |crew| {
            let mut verdict = self.judge();
            loop {
                while self.wanted(crew)
                    && self.done() + self.under_way.iter().map(|p| p.cost).sum::<f64>() < end
                    && limits.reason(0).is_none()
                    && let Some(plan) = self.plan(&verdict, limits)
                {
                    self.give(plan, crew);
                }
                if self.under_way.is_empty() {
                    return self.done() >= end || limits.reason(0).is_some();
                }
                let at = loop {
                    if let Some(at) = self.settled() {
                        break at;
                    }
                    self.take(crew.answers.recv().expect("the crew is at work"));
                };
                self.sum_up(at);
                verdict = self.judge();
            }
        })
    }

    pub(super) fn judged(&mut self) -> Vec<Judged> {
        let v = self.judge();
        v.order.iter().map(|&at| {
            let gap = v.gaps[at];
            Judged { at, value: (v.own[v.lead].mean - gap.mean).clamp(0., 1.), gap: gap.mean, se: gap.var.sqrt(), worlds: self.worlds(at) }
        }).collect()
    }

    /// How far the levels go that the leader was tried on.
    fn reach(&self, lead: usize) -> Reach {
        let moves = self.levels[0].arms.iter().filter(|a| a.n() > 0).count();
        let mut r = Reach { moves, ..Reach::default() };
        let replies = self.work.replies;
        for l in self.levels.iter().filter(|l| l.arms[lead].n() > 0) {
            let (plies, cares) = match l.rule {
                Rule::Plies(p) | Rule::On { to: p, .. } => (p, vec![]),
                Rule::Reply { care, .. } => (MIDGAME_PLIES, vec![care]),
                Rule::Replies(n) => (MIDGAME_PLIES.max(replies.count(n) + 2), vec![replies.care.doubled(n)]),
                Rule::Late { few, seven, .. } => (usize::MAX, vec![few, seven]),
                Rule::Ending(n) => (usize::MAX, vec![FEW.doubled(n), SEVEN.doubled(n)]),
            };
            r.plies = r.plies.max(plies);
            for Care { rounds, .. } in cares {
                r.replies = r.replies.max(rounds[0].0);
                r.deals = r.deals.max(rounds[3].1);
            }
        }
        r
    }

    /// Whether the report now made carries the summaries.
    fn summarize(&self, last: bool) -> bool {
        let due = match self.settings.summaries {
            Summaries::None => false,
            Summaries::Final => last,
            Summaries::Every(apart) => last || self.values > 0 && self.summed.get().is_none_or(|t| t.elapsed() >= apart),
        };
        if due {
            self.summed.set(Some(Instant::now()));
        }
        due
    }

    fn report(&self, v: &Verdict, stop: Option<&'static str>) -> Report {
        let view = self.work.view;
        let now = f64::from(view.scores[0] - view.scores[1]);
        let lead = v.lead;
        // Mean spreads by level, added up with the weights the match points
        // got, on the same pairs.
        let spread = |a: usize, b: Option<usize>, weights: &[f64; RUNGS], guess: f64| {
            let (mut mean, mut var) = ((1. - weights[0]) * guess, 0.);
            for (l, &k) in self.levels.iter().zip(weights) {
                if k == 0. {
                    continue;
                }
                let m = l.arms[a].sums.moments(b.map(|b| &l.arms[b].sums), SPREAD);
                mean += k * m.mean;
                var += k * k * m.var / m.k.max(1.);
            }
            (mean, var)
        };
        let equity = |a: usize| f64::from(self.sides[a].row.prior);
        let top = spread(lead, None, &v.own[lead].weights, now + equity(lead)).0;
        let lines = v.order.iter().map(|&a| {
            let c = &self.sides[a].row;
            let (gap, own) = (&v.gaps[a], &v.own[a]);
            let worlds = self.worlds(a);
            // A move no world has valued yet: `worlds` 0 marks it, and it
            // shows its static fallback, a spread gain of its static equity
            // and an even chance, never a mean of nothing.
            let (win, mean) = if worlds == 0 {
                (0.5, now + equity(a))
            } else {
                (v.own[lead].mean - gap.mean, if a == lead { top } else { top - spread(lead, Some(a), &gap.weights, equity(lead) - equity(a)).0 })
            };
            Line {
                action: c.action,
                score: c.score,
                leave: leave_of(&view.rack, c.action),
                equity: c.prior,
                worlds,
                win: win.clamp(0., 1.),
                win_se: if worlds == 0 { 0. } else { own.var.sqrt() },
                gap_se: if a == lead || worlds == 0 { 0. } else { gap.var.sqrt() },
                spread: mean,
                spread_se: spread(a, None, &own.weights, 0.).1.sqrt(),
                endgames: self.levels.iter().map(|l| l.arms[a].endgames).sum(),
                proved: self.levels.iter().map(|l| l.arms[a].proved).sum(),
                exact: false,
                win_exact: false,
                spread_exact: false,
                no_better: false,
                depth: 0,
                pv: Vec::new(),
                plies: self.stats.get(a).map(|s| s.stats()).unwrap_or_default(),
            }
        }).collect();
        let used = || self.levels.iter().enumerate().filter(|(_, l)| l.arms[lead].n() > 0);
        let reach = self.reach(lead);
        Report {
            phase: if self.work.bag <= 7 { Phase::PreEndgame } else { Phase::Midgame },
            level: used().last().map_or(0, |(t, _)| t),
            plies: if reach.plies == usize::MAX { 0 } else { reach.plies },
            node_cap: used().map(|(_, l)| match l.rule {
                Rule::Late { cap, .. } => cap,
                Rule::Ending(n) => cap(n),
                _ => 0,
            }).max().unwrap_or(0),
            reach,
            lines,
            work: self.work.rolls.load(Ordering::Relaxed),
            nodes: 0,
            elapsed: self.start.elapsed(),
            done: false,
            complete_field: self.whole,
            stop,
            rack_approximate: false,
            belief_impossible: false,
            summary: self.summarize(stop.is_some()).then(|| Arc::new(Summary {
                arms: (0..self.sides.len()).filter(|&a| a < FIGURES || a == lead)
                    .map(|a| (self.sides[a].row.action, self.stats.get(a).cloned().unwrap_or_default())).collect(),
            })),
        }
    }
}

/// The work of one world before any has run: `bag` tiles at four and a half a
/// move, then the endgame.
fn guess(rule: Rule, bag: usize, replies: Searched) -> f64 {
    let moves = |tiles: usize| tiles as f64 / 4.5 + 1.;
    // Play-outs of one searched reply.
    let tried = |care: Care| care.rounds.iter().scan(0, |before, &(keep, n)| Some(keep * (n - std::mem::replace(before, n)))).sum::<usize>() as f64;
    // The last tiles: two replies, and a proof long before its cap in most
    // endgames.
    let last = |cares: [Care; 2], cap: u64| cares.map(tried).iter().sum::<f64>() * 3. + 4. * (cap as f64).sqrt();
    let searched = |n: usize| {
        let care = replies.care.doubled(n);
        replies.count(n).min(bag.saturating_sub(replies.left) / 5 + 1) as f64 * (tried(care) * care.ahead as f64 + 40.)
    };
    match rule {
        Rule::Plies(usize::MAX) => moves(bag) + 5.,
        Rule::Plies(p) => (p as f64).min(moves(bag) + 1.),
        Rule::On { to, .. } => (to as f64).min(moves(bag) + 6.),
        Rule::Reply { ply, care } => tried(care) * care.ahead as f64 + ply as f64 + 20.,
        Rule::Late { few, seven, cap } => moves(bag) + 10. + last([few, seven], cap),
        Rule::Replies(n) => searched(n) + searched(n - 1),
        Rule::Ending(n) => moves(bag) + 10. + (n - 1..=n).map(|n| last([FEW.doubled(n), SEVEN.doubled(n)], cap(n))).sum::<f64>(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    settings: &Settings,
    limits: &Limits,
    candidates: Vec<Candidate>,
    whole: bool,
    workers: &rayon::ThreadPool,
    start: Instant,
    report: &mut dyn FnMut(&Report),
) -> Report {
    let mut run = Run::new(kwg, klv, view, settings.clone(), candidates, whole, start);
    if limits.leader_worlds.is_some() {
        run.piece[1] = 12. * PIECE;
        run.fixed = true;
    }
    let mut watch = Watch::of(limits, settings, start);
    let mut verdict = run.judge();
    with_crew(&run.work.clone(), workers, limits, |crew| {
        let mut ended = None;
        loop {
            let lead = verdict.lead;
            let mut stop = ended.or_else(|| limits.reason(run.worlds(lead)));
            if stop.is_none()
                && let Some(z) = limits.threshold_z
                && run.worlds(lead) >= 256
                && verdict.order[1..].iter().all(|&a| verdict.gaps[a].mean > z * verdict.gaps[a].noise.sqrt())
            {
                stop = Some("threshold");
            }
            if stop.is_some() && !run.fixed {
                ended = stop;
                crew.home.store(true, Ordering::Relaxed);
                // What waits is done with, and comes back at once.
                run.long += run.later.len();
                run.later.drain(..).for_each(|task| crew.tasks.send(task).expect("the crew is at work"));
            }
            let mut more = stop.is_none();
            if more {
                if !run.fixed && run.widen() {
                    verdict = run.judge();
                }
                // Once the time is up the crew hands every task back at once
                // and always wants more: that is no reason to go on.
                while more && run.wanted(crew) && limits.reason(run.worlds(lead)).is_none() {
                    match run.plan(&verdict, limits) {
                        Some(plan) => run.give(plan, crew),
                        // Every world that was asked for is there or on its
                        // way.
                        None => more = false,
                    }
                }
            } else if run.under_way.is_empty() {
                let done = run.report(&verdict, stop);
                report(&done);
                return done;
            }
            while run.settled().is_none() && !(more && run.wanted(crew)) {
                match watch.wait(&crew.answers) {
                    Wake::Got(answer) => {
                        run.take(answer);
                        run.go_long(crew);
                        if watch.due() {
                            report(&run.report(&verdict, None));
                        }
                    }
                    Wake::Over => unreachable!("the crew stays until it is sent home"),
                    Wake::Report => report(&run.report(&verdict, None)),
                    Wake::Late(reason) if run.values > 0 || reason == "stop" => {
                        let late = run.report(&verdict, Some(reason));
                        report(&late);
                        return late;
                    }
                    // A time limit in the first worlds waits for their values.
                    Wake::Late(_) => run.take(crew.answers.recv().expect("the crew is at work")),
                }
            }
            let Some(at) = run.settled() else { continue };
            let first = run.values == 0;
            run.sum_up(at);
            verdict = run.judge();
            // The first values are shown at once, later ones on the interval
            // or as [`Settings::at_once`] asks.
            if watch.news() || first && run.values > 0 {
                watch.tell(|| report(&run.report(&verdict, None)));
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::analysis::tests::{b15, data, midgame};

    const FREE: AtomicBool = AtomicBool::new(false);

    fn open(stop: &AtomicBool) -> Limits<'_> {
        Limits { stop, until: None, leader_worlds: None, threshold_z: None }
    }

    fn workers(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
    }

    /// Fill a level with made-up worlds: `value(world)` for each.
    fn fill(run: &mut Run, level: usize, arm: usize, n: u64, value: impl Fn(u64) -> f64) {
        let arm = &mut run.levels[level].arms[arm];
        *arm = Arm { asked: n, ..Arm::default() };
        (0..n).for_each(|w| arm.sums.add(1., [value(w), 0.]));
    }

    fn noise(seed: u64, w: u64) -> f64 {
        (mix(seed ^ w.wrapping_mul(0x9e3779b97f4a7c15)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Plays these pieces one after another.
    fn play(run: &mut Run, limits: &Limits, workers: &rayon::ThreadPool, plans: impl IntoIterator<Item = Plan>) {
        run.fixed = true;
        with_crew(&run.work.clone(), workers, limits, |crew| {
            for plan in plans {
                run.give(plan, crew);
                while run.settled().is_none() {
                    run.take(crew.answers.recv().unwrap());
                }
                run.sum_up(0);
            }
        });
    }

    fn all(moves: usize, level: usize, n: u64) -> Plan {
        Plan { level, targets: (0..moves).map(|a| (a, n)).collect() }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn moves_are_ranked_on_shared_worlds_and_equal_ones_keep_their_places() {
        let (kwg, klv) = data();
        let view = midgame();
        let settings = Settings { width: 3, ..Settings::default() };
        let mut run = Run::new(&kwg, &klv, &view, settings, shortlist(&kwg, &klv, &view, 3), false, Instant::now());
        // The second move holds only the first 256 worlds, kind ones: its own
        // mean is far higher, yet on every world they share it does worse.
        fill(&mut run, 0, 0, 8192, |w| if w < 256 { 0.8 } else { 0.3 } + 0.1 * noise(1, w));
        fill(&mut run, 0, 1, 256, |w| 0.72 + 0.1 * noise(1, w));
        fill(&mut run, 0, 2, 8192, |_| 0.05);
        let v = run.judge();
        assert_eq!((v.lead, &v.order[..]), (0, &[0, 1, 2][..]));
        let r = run.report(&v, None);
        assert!(r.lines[0].win > r.lines[1].win);
        // Two moves alike but for noise: the leader stays, piece after piece,
        // whichever is ahead by a hair.
        let mut changes = 0;
        let mut ahead = 0;
        for n in 8..200 {
            fill(&mut run, 0, 0, n * 64, |w| 0.3 + 0.4 * noise(1, w));
            fill(&mut run, 0, 1, n * 64, |w| 0.3 + 0.4 * noise(2, w));
            let before = run.lead;
            let v = run.judge();
            changes += u32::from(run.lead != before);
            ahead += u32::from(v.gaps[v.order[1]].mean < 0.);
        }
        assert!(changes <= 3, "{changes} changes of leader between equal moves ({ahead} times the other was ahead)");
        // A better move takes the lead.
        fill(&mut run, 0, 1, 8192, |w| 0.45 + 0.4 * noise(2, w));
        assert_eq!(run.judge().lead, 1);
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_way_that_is_known_gives_place_to_one_that_is_open() {
        let (kwg, klv) = data();
        let stop = FREE;
        for view in [midgame(), b15()] {
            let mut run = Run::new(&kwg, &klv, &view, Settings::default(), shortlist(&kwg, &klv, &view, 64), false, Instant::now());
            // So many worlds of a level bring the next piece to which one.
            let mut level = |t: usize, n: u64, wide: f64| {
                for a in 0..64 {
                    let from = if t == 0 { 0.3 } else { -wide / 2. };
                    fill(&mut run, t, a, n, |w| from + wide * noise((t * 64 + a) as u64, w));
                }
                run.shares = Shares::default();
                let v = run.judge();
                run.plan(&v, &open(&stop)).unwrap().level
            };
            assert_eq!(level(0, 256, 0.4), 0, "close moves first get cheap worlds");
            let deeper = level(0, 60_000, 0.4);
            assert!(deeper > 0);
            assert_ne!(level(deeper, 60_000, 0.1), deeper);
            // There is always something to do.
            for t in 0..run.levels.len() {
                (0..64).for_each(|a| fill(&mut run, t, a, 2_000, |_| if a == 0 { 0.5 } else { 0.1 }));
            }
            for aim in [Aim::Choice, Aim::Values, Aim::Field] {
                run.shares = Shares::default();
                [Aim::Choice, Aim::Values, Aim::Field].into_iter().filter(|a| *a != aim).for_each(|a| run.shares.give(a, 1.));
                let v = run.judge();
                let plan = run.plan(&v, &open(&stop)).unwrap();
                assert!(plan.targets.iter().any(|t| t.1 > 2_000), "{plan:?}");
            }
            // A number of rollouts asked for is a number of rollouts.
            let v = run.judge();
            let rolls = Limits { leader_worlds: Some(1 << 20), ..open(&stop) };
            assert_eq!(run.plan(&v, &rolls).unwrap().level, 0);
        }
    }

    /// The first root over a few games at bags 23 to 30 whose last move kept
    /// four tiles or more: too many leaves to have scored them all.
    fn read_root(kwg: &Kwg, klv: &Klv) -> (View, crate::belief::RootBelief) {
        use crate::{Seat, belief::{RackBelief, RootBelief}, referee::Referee};
        crate::belief::multiset::install_from_env();
        (61..200u64).find_map(|seed| {
            let mut game = Referee::new(seed);
            for ply in 0..40 {
                let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
                if obs.public.terminal || obs.bag_size < 23 { return None }
                let view = View::of(&obs);
                if obs.bag_size <= 30 && view.last.as_ref().is_some_and(|l| l.draws() <= 3)
                    && let Some(b) = RootBelief::prepare(kwg, klv, &view, RackBelief::BayesianSnis(3.), 5,
                        Instant::now() + Duration::from_secs(600)) {
                    return Some((view, b));
                }
                let top = shortlist(kwg, klv, &view, 1).remove(0);
                game.play(top.action.try_into().unwrap(), |w| kwg.contains_word(w)).ok()?;
            }
            None
        }).expect("a root at bags 23 to 30")
    }

    /// Worlds at every level, and what is made of them and chosen next, on
    /// any number of threads.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn worlds_and_choices_do_not_depend_on_threads() {
        let (kwg, klv) = data();
        let stop = FREE;
        let results: Vec<_> = [1, 7, 24].into_iter().map(|threads| {
            let (view, belief) = read_root(&kwg, &klv);
            let weigher = belief.weigher(&kwg, &klv, 2).unwrap();
            let sampler = |w: u64, rng: &mut Rng| Some(belief.sample_world(w, rng));
            let settings = Settings { sampler: Some(&sampler), weigher: Some(&weigher), ..Settings::default() };
            let mut run = Run::new(&kwg, &klv, &view, settings, shortlist(&kwg, &klv, &view, 3), false, Instant::now());
            run.piece[1] = PIECE;
            run.fixed = true;
            let (limits, pool) = (open(&stop), workers(threads));
            play(&mut run, &limits, &pool, [all(3, 0, 256), all(3, 0, 600)]);
            assert!(weigher.frozen.get().is_none() && matches!(run.weights, Weights::Reading(_)));
            // The deeper level fixes the read long before the first one has
            // scored all the leaves it may.
            let levels: Vec<usize> = (1..run.levels.len()).filter(|&t| !matches!(run.levels[t].rule, Rule::Replies(2..) | Rule::Ending(2..))).collect();
            assert!([Rule::Replies(1), Rule::Ending(1)].iter().all(|r| levels.iter().any(|&t| run.levels[t].rule == *r)));
            play(&mut run, &limits, &pool, levels.iter().map(|&t| all(3, t, 4)));
            assert!(weigher.frozen.get().is_some() && matches!(run.weights, Weights::Made));
            assert!(run.levels[0].arms.iter().all(|a| a.raw.is_empty()));
            // Racks past the particles are new ones, kept by their weight.
            let scored = weigher.likelihood.cached();
            for arm in &mut run.levels[1].arms {
                let mut sums = Sums::default();
                (0..PARTICLES).for_each(|w| sums.add(1., [0.01 * noise(4, w), 0.]));
                *arm = Arm { sums, asked: PARTICLES, ..Arm::default() };
            }
            play(&mut run, &limits, &pool, [all(3, 1, PARTICLES + 40), all(3, 0, 700)]);
            assert!(weigher.likelihood.cached() > scored, "no new rack after the read was made");
            // And what the chooser makes of all that, two pieces at a time.
            let mut plans = Vec::new();
            let mut v = run.judge();
            with_crew(&run.work.clone(), &pool, &limits, |crew| {
                for _ in 0..12 {
                    while run.under_way.len() < UNDER_WAY {
                        let plan = run.plan(&v, &limits).unwrap();
                        plans.push(format!("{plan:?}"));
                        run.give(plan, crew);
                    }
                    while run.settled().is_none() {
                        run.take(crew.answers.recv().unwrap());
                    }
                    run.sum_up(0);
                    v = run.judge();
                }
            });
            let arms: Vec<_> = run.levels.iter().flat_map(|l| &l.arms).map(|a| (a.n(), a.sums.moments(None, MP).mean.to_bits(), a.sums.moments(None, SPREAD).var.to_bits(), a.proved)).collect();
            let r = run.report(&v, None);
            assert!(r.reach.deals > 0 && r.reach.replies > 0 && r.work > 0);
            (plans, arms, run.levels.iter().map(|l| l.cost.to_bits()).collect::<Vec<_>>(), r.lines.iter().map(|l| (l.action, l.win.to_bits(), l.win_se.to_bits(), l.gap_se.to_bits())).collect::<Vec<_>>())
        }).collect();
        assert_eq!(results[0], results[1]);
        assert_eq!(results[0], results[2]);
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_stop_ends_every_kind_of_piece_at_once() {
        let (kwg, klv) = data();
        kwg.word_map();
        let (read, _) = read_root(&kwg, &klv);
        const LAST: usize = usize::MAX;
        for (view, level) in [(midgame(), 1), (midgame(), 3), (midgame(), LAST - 1), (midgame(), LAST), (b15(), 1), (b15(), LAST), (read, 0)] {
            let pool = workers(4);
            // A few milliseconds on a free machine, which CRAB_TIMING_GATE
            // promises. Beside other work the scheduler alone takes longer.
            let took = (0..5).map(|_| {
                let belief = (level == 0).then(|| read_root(&kwg, &klv).1);
                let weigher = belief.as_ref().map(|b| b.weigher(&kwg, &klv, 2).unwrap());
                let sampler = |w: u64, rng: &mut Rng| belief.as_ref().map(|b| b.sample_world(w, rng));
                let settings = Settings { width: 4, sampler: belief.is_some().then_some(&sampler as &super::super::RackSampler), weigher: weigher.as_ref(), ..Settings::default() };
                let mut run = Run::new(&kwg, &klv, &view, settings, shortlist(&kwg, &klv, &view, 4), false, Instant::now());
                let last = run.levels.len() - 1;
                let level = if level > LAST - 2 { last - (LAST - level) } else { level };
                let stop = FREE;
                std::thread::scope(|scope| {
                    let asked = scope.spawn(|| {
                        std::thread::sleep(Duration::from_millis(200));
                        stop.store(true, Ordering::Relaxed);
                        Instant::now()
                    });
                    play(&mut run, &open(&stop), &pool, [all(4, level, 20_000)]);
                    let v = run.judge();
                    run.report(&v, Some("stop"));
                    let took = asked.join().unwrap().elapsed();
                    assert!(run.levels[level].playouts < 80_000, "the piece ended before the stop");
                    took
                })
            }).min().unwrap();
            let gate = std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1");
            assert!(took < Duration::from_millis(if gate { 50 } else { 3_000 }), "level {level}: stopped after {took:?}");
        }
    }

    /// The time is up while work is being given out. From then on every task
    /// comes back at once, and the crew never has enough of them.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn an_end_while_work_is_given_out_ends_the_run() {
        let (kwg, klv) = data();
        kwg.word_map();
        let view = midgame();
        for at in 0..60 {
            let (stop, begun) = (FREE, AtomicU64::new(0));
            // The first tasks, or some later ones, bring the end with them.
            let gate = || if begun.fetch_add(1, Ordering::Relaxed) == at * at { stop.store(true, Ordering::Relaxed) };
            let settings = Settings { threads: 12, gate: Some(&gate), ..Settings::default() };
            let (send, ended) = mpsc::channel();
            std::thread::scope(|scope| {
                scope.spawn(move || {
                    // A run without an end would keep the scope waiting.
                    if ended.recv_timeout(Duration::from_secs(60)).is_err() {
                        eprintln!("task {}: the run does not end", at * at);
                        std::process::exit(1);
                    }
                });
                let r = super::super::analyze(&kwg, &klv, &view, &settings, &open(&stop), |_| ());
                assert_eq!(r.stop, Some("stop"));
                send.send(()).unwrap();
            });
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn the_field_grows_to_every_legal_move_and_says_so() {
        let (kwg, klv) = data();
        let view = b15();
        let legal = shortlist(&kwg, &klv, &view, usize::MAX >> 1);
        assert!((65..=256).contains(&legal.len()));
        let mut run = Run::new(&kwg, &klv, &view, Settings::default(), legal[..64].to_vec(), false, Instant::now());
        assert!(!run.widen(), "wider before the first moves had their worlds");
        run.levels[0].cost = 1e9;
        run.levels[0].playouts = 1 << 27;
        assert!(run.widen());
        assert!(run.whole && run.sides.iter().map(|s| s.row.action).eq(legal.iter().map(|c| c.action)));
        assert!(!run.widen());
        let narrow = Settings { widen: false, ..Settings::default() };
        let mut run = Run::new(&kwg, &klv, &view, narrow, legal[..64].to_vec(), false, Instant::now());
        run.levels[0].cost = 1e9;
        run.levels[0].playouts = 1 << 27;
        assert!(!run.widen());
    }
}
