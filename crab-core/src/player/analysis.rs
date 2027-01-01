//! Anytime analysis of one position, for people and tools rather than for a
//! game clock. Nothing here is called from a game turn.
//!
//! A turn search drops candidates for good and stops. Here every candidate
//! stays live and the answer keeps improving for as long as it runs. With
//! tiles in the bag there are levels of worlds, each a way of judging moves:
//! six-ply static rollouts, and what it changes to play on, to search one
//! reply or another, to search the last tiles and prove the endgame, and to
//! do all of that with twice the moves and twice the deals, again and again.
//! No level replaces another and none has to come first: each move's value
//! combines all of its worlds, weighted by how noisy and how far from the
//! truth each level is ([`evidence`]). The next worlds go wherever a unit of
//! work most lowers the expected loss of playing the leader ([`super::next`]), so a
//! clear choice settles on cheap worlds and a close one is played out ever
//! more carefully. With one to four tiles in the bag the pre-endgame solver
//! takes over ([`late`]) until it has a proof, and with none the root is
//! solved and then the endgame after each of its moves ([`empty_bag`]).
//!
//! World `w` of a level is a pure function of the seed, the level and `w`,
//! and work is counted in moves and nodes, never timed: a fixed amount of it
//! gives the same values on any machine and thread count.
use super::{
    Candidate, View, count, late_mid, points, pre_endgame, shortlist,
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
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    time::{Duration, Instant},
};

pub mod deeper;
pub(in crate::player) mod ending;
mod empty_bag;
mod evidence;
mod late;
mod playout;
mod sampled;
mod sums;
pub use empty_bag::FIRST_ENDGAME_CAP;
pub use sampled::SCOUT;

/// The champion's rollout: six plies, the root move included.
pub const MIDGAME_PLIES: usize = 6;

impl Settings<'_> {
    /// Whether the searches of late turns may take the position: a rollout
    /// depth or a level names the sampled analysis, and so does a rack read
    /// that can only be drawn from.
    fn solvable(&self) -> bool {
        self.plies.is_none() && self.max_level.is_none() && (self.sampler.is_none() || self.racks.is_some())
    }
}

/// How one level values a world. The first is a value; every other is what
/// it changes on top of the levels before it, on a world of its own, and is
/// nothing where the better player would have moved the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// Static replies for this many plies, the root move included, then the
    /// cutoff estimate. `usize::MAX`: to the end of the game.
    Plies(usize),
    /// The same line goes on: its value at ply `to` instead of ply `from`.
    /// Once the bag is empty the game is played out from there, and
    /// `usize::MAX` always goes that far.
    On { from: usize, to: usize },
    /// Reply number `ply` is searched and the others are static, by the
    /// value six plies on.
    Reply { ply: usize, care: Care },
    /// In the line played to its end, replies are searched once seven tiles
    /// or fewer are left in the bag, with the care of `few` from four down,
    /// and the empty bag is solved under `cap` nodes.
    Late { few: Care, seven: Care, cap: u64 },
    /// The first replies are searched, as many as `Searched` allows this
    /// number, each on the line that the searched replies before it made, by the [`Player`] of this number. At number one it is
    /// compared with the [`Rule::Reply`] levels, from two up with the player
    /// before it.
    ///
    /// [`Player`]: playout::Player
    Replies(usize),
    /// [`Rule::Late`] with the care and the node cap of this number, against
    /// the one before it.
    Ending(usize),
}

/// How a player searches a reply inside a world: after each round, how many
/// moves are still in and how many deals of the unseen tiles each has been
/// played on, `ahead` static replies far. `usize::MAX`: to the end of the
/// game. A move whose static value is `behind` times the usual error of
/// static values below the best one's is not tried.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Care {
    pub rounds: [(usize, usize); 4],
    pub ahead: usize,
    pub behind: u32,
}

impl Care {
    /// Twice the moves on twice the deals, `times` over: four times the work
    /// each time. Every other time the deals are played two moves further.
    fn doubled(self, times: usize) -> Self {
        let ahead = if self.ahead == usize::MAX { self.ahead } else { self.ahead + times / 2 * 2 };
        Self { rounds: self.rounds.map(|(moves, deals)| (moves << times, deals << times)), ahead, behind: self.behind + times as u32 }
    }

    /// Doubled care also tries the best exchange, however low it stands.
    fn exchanges(&self) -> bool {
        self.behind > BEHIND
    }
}

/// What a search of a reply must cost to beat the best static move, on some
/// 220 replies of static games judged by 800 worlds each. The static move
/// loses 0.46 points of 100 at 31 tiles and up. There a light search gains
/// nothing (0.00, SE 0.06) and one with eight times the deals half of it
/// (0.24, SE 0.07). At 15 to 30, where fewer were tried, the light one gains
/// 0.14 (0.09). Deals played four moves on were no better than those played
/// two.
const LIGHT: Care = Care { rounds: [(8, 4), (4, 8), (2, 16), (2, 16)], ahead: 2, behind: BEHIND };
const CAREFUL: Care = Care { rounds: [(12, 16), (6, 32), (3, 64), (2, 128)], ahead: 2, behind: BEHIND };
const BEHIND: u32 = 3;
/// With the last tiles deals are played to the end of the game. On 92 turns of
/// static games judged by the solver and by late_mid, points of 100 gained on
/// the static move: at one to four tiles 4.9 (SE 1.8) this way and 6.5 (1.9)
/// for three times the work; at five to seven only the dearer way gains, 2.8
/// (0.9) against 0.0 (0.5). Stopped at the empty bag, on the curve for it, the
/// first way lost 3.5 (1.2) at one to four.
const FEW: Care = Care { rounds: [(16, 2), (8, 4), (4, 8), (2, 16)], ahead: usize::MAX, behind: BEHIND };
const SEVEN: Care = Care { rounds: [(24, 4), (12, 8), (6, 16), (3, 32)], ahead: usize::MAX, behind: BEHIND };
/// Endgame nodes of the first [`Rule::Late`]. Each doubling of its care
/// comes with eight times as many.
const CAP: u64 = 10_000;

/// That of care number `n`. No solve gets more nodes than a thread does in a
/// minute or two.
fn cap(n: usize) -> u64 {
    (CAP << (3 * n)).min(1 << 25)
}

/// How often care is doubled at most. The last one takes minutes for a single
/// reply on one thread, and no run comes to it.
const DOUBLINGS: usize = 6;

/// Whether a run this long (`None`: without a limit) with five to fourteen
/// tiles in the bag goes to the search that plays every world to the end of
/// the game ([`late_mid`]). In a shorter one six plies choose as well and show
/// a first table sooner.
pub fn plays_to_the_end(bag: usize, threads: usize, time: Option<Duration>) -> bool {
    // It may be slower here than it can be: in half the time, then.
    time.is_none_or(|t| late_mid::has_time(bag, threads, &(Instant::now() + t / 2).into()))
}

/// How a player searches the first replies of a line, and how many of them.
///
/// In an analysis the number hangs on the tiles in the bag at the root and
/// nothing else, so that every root move is judged against as many. Asked in
/// the line, the bag answers for one move and not for another: from 18 tiles a
/// move of three is judged against a searched reply and one of four is not.
/// More time never mends that. On 57 recorded positions at 18 to 29 tiles, two
/// gaps of 114 were out by two points of 100 and more that way, and the spread
/// of the error was 0.38, against 0.12 with two replies for every move. It is
/// even, so that both sides answer as often: with only the opponent's reply
/// searched, a move that leaves both sides more to do is judged by the half
/// that speaks against it. And it is low enough that lines still have more
/// than seven tiles for the last one, where [`Rule::Late`] takes over: two
/// for every eight tiles above fourteen. After 22 tiles and up that holds for
/// two replies whatever is played, and in 144 recorded games it did for four
/// from 30 (218 of 218 turns) and for six from 38 (143 of 144).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Searched {
    care: Care,
    /// So many at first, two more with each doubling of care, up to `most`.
    first: usize,
    most: usize,
    /// None once a line has so few tiles left in the bag.
    left: usize,
}

impl Searched {
    /// The last stage of a `turn` asks the bag in the line. A turn that is an
    /// analysis with a clock (known tiles, the net still loading) does not.
    /// Noise is what the stage loses by, not that:
    /// on the same positions every rule tried, also no searched replies at all,
    /// came within a hundredth of a point a turn of this one, and without noise
    /// this one found the best move in all 57.
    fn of(bag: usize, turn: bool) -> Self {
        let care = if bag > 30 { CAREFUL } else { LIGHT };
        if turn {
            return Self { care, first: (bag.saturating_sub(14) / 4).min(4), most: usize::MAX, left: 14 };
        }
        let most = if bag < 18 { 0 } else { ((bag - 14) / 8 * 2).max(2) };
        Self { care, first: most.min(4), most, left: playout::LATE }
    }

    /// How many with care number `n`; none is the first care.
    fn count(self, n: usize) -> usize {
        (self.first + 2 * n.saturating_sub(1)).min(self.most)
    }
}

/// The levels of a position, by tiles in the bag: every way of judging a move
/// there is. They stand in order of cost, but nothing climbs them in order.
/// Which replies are searched differs between a `turn` and an analysis
/// ([`Searched`]).
pub fn schedule(bag: usize, turn: bool) -> Vec<Rule> {
    let Searched { care, first, .. } = Searched::of(bag, turn);
    let late = Rule::Late { few: FEW, seven: SEVEN, cap: CAP };
    let mut all = match bag {
        0 => return Vec::new(),
        1..=7 => vec![Rule::Plies(usize::MAX), late],
        8..=14 => vec![Rule::Plies(MIDGAME_PLIES), Rule::On { from: MIDGAME_PLIES, to: usize::MAX }, late],
        _ => {
            // What a longer static line changes of the gap between two of the
            // best three moves, on 40 positions of static games with up to
            // 17,408 common worlds each, squared, in points of 100. At 31 and
            // up twelve plies change as much (0.4, SE 0.25) as the end (0.4,
            // 0.2), for half the work and with less noise. At 15 to 30 eight
            // plies change more (3.9, 1.8), but what follows often takes it
            // back (2.5), so only the end will do.
            let to = if bag > 30 { 12 } else { usize::MAX };
            let mut all = vec![Rule::Plies(MIDGAME_PLIES), Rule::On { from: MIDGAME_PLIES, to }];
            all.extend((1..=first).map(|ply| Rule::Reply { ply, care }));
            all.push(late);
            if to < usize::MAX {
                all.push(Rule::On { from: to, to: usize::MAX });
            }
            all
        }
    };
    for n in 1..=DOUBLINGS {
        all.extend((first > 0).then_some(Rule::Replies(n)));
        all.push(Rule::Ending(n));
    }
    all
}

/// How far the first level's values may be from the truth of a move worth
/// `win`, as a standard deviation in match points: what no more worlds of
/// that kind can tell.
pub fn doubt(bag: usize, win: f64) -> f64 {
    let parts: f64 = schedule(bag, false).iter().skip(1).map(|&r| sampled::apart(r, bag).powi(2)).sum();
    (parts + sampled::REST.powi(2)).sqrt() * playout::scale(win)
}

/// How far an analysis has gone, for people: all of it goes on growing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reach {
    /// Moves with worlds of their own.
    pub moves: usize,
    /// Moves a line is played on before it is judged. `usize::MAX`: to the
    /// end of the game.
    pub plies: usize,
    /// The most replies tried where a reply was searched, and the most deals
    /// for one of them. Both 0 where replies are static.
    pub replies: usize,
    pub deals: usize,
}

/// Which reports carry each candidate's ply summaries (`Report::summary`).
/// The copy takes some milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Summaries {
    /// None of them: a game turn would only pay for it at its deadline.
    #[default]
    None,
    /// The final one, for a caller that waits for it.
    Final,
    /// The final one, and others so far apart: for a caller that answers with
    /// the latest it has.
    Every(Duration),
}

/// Draws the opponent's rack for one world, or `None` for a uniform deal.
/// It sees only what the root mover may know.
/// Draws world `w`'s opponent rack from `rng`.
pub type RackSampler<'a> = dyn Fn(u64, &mut Rng) -> Option<crate::belief::snis::TracedLeave> + Sync + 'a;
#[derive(Clone)]
pub struct Settings<'a> {
    /// Static top-N field when `moves` is empty.
    pub width: usize,
    /// The last stage of a game turn, which searches other replies than an
    /// analysis (`Searched`).
    pub turn: bool,
    /// Let a long run grow the static field past `width`.
    pub widen: bool,
    /// The user's candidate list, each a legal (action, score). Replaces the
    /// static field when not empty.
    pub moves: Vec<(Action, i32)>,
    /// Moves of the field that get as many worlds of every level as the move
    /// with the most, whatever they seem worth.
    pub matched: Vec<Action>,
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
    /// What the opponent may hold at bags 1 to 14, a weight for every rack.
    /// It takes the place of `sampler` there.
    pub racks: Option<&'a crate::belief::late::RackWeights>,
    pub summaries: Summaries,
    /// Scores the sampler's leaves when its belief is weighted.
    pub weigher: Option<&'a crate::belief::snis::Weigher<'a>>,
    /// Called by a thread before each world it plays. It may wait there, to
    /// leave the processors to others for a while.
    pub gate: Option<&'a (dyn Fn() + Sync)>,
    /// Another search is the main one: this one's threads come after its.
    pub behind: bool,
    /// Report all that is finished within [`SOON`], not only on the interval:
    /// for a caller that answers with the latest report if the search ends
    /// late.
    pub at_once: bool,
    /// Only the best move is wanted: an empty bag ends once it is proved,
    /// whatever the others are worth.
    pub best_only: bool,
}

impl Default for Settings<'_> {
    fn default() -> Self {
        Self {
            width: 64,
            turn: false,
            widen: true,
            moves: Vec::new(),
            matched: Vec::new(),
            multipv: 5,
            threads: 4,
            seed: 1,
            interval: Duration::from_millis(400),
            max_level: None,
            plies: None,
            sampler: None,
            racks: None,
            summaries: Summaries::None,
            weigher: None,
            gate: None,
            behind: false,
            at_once: false,
            best_only: false,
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
    /// Empty bag: the root solved, and each root move's endgame.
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
    /// At an empty bag win and spread are both solved. With tiles in the bag
    /// it is `win_exact`.
    pub exact: bool,
    /// The win, draw or loss of this move is proved for every way the hidden
    /// tiles can lie.
    pub win_exact: bool,
    /// `spread` is solved too: at an empty bag it goes with the solved
    /// endgame, with tiles in the bag it is never set.
    pub spread_exact: bool,
    /// Empty bag: proved to be no better than the first line, while its own
    /// value is still an estimate (`exact` is false).
    pub no_better: bool,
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
    /// The most plies any level up to that one plays, or 0 for whole games.
    pub plies: usize,
    /// Endgame node cap of that level (0: rollouts end before it).
    pub node_cap: u64,
    /// The furthest any level has gone for the first line.
    pub reach: Reach,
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
    /// Each candidate's ply summaries, for `result` queries, on the reports
    /// that [`Summaries`] names. `None` at an empty bag and from searches
    /// that keep none.
    pub summary: Option<std::sync::Arc<Summary>>,
}

impl Report {
    /// The first line is proved the best of all legal moves. At an empty bag
    /// that comes before `done`: the others are then no better, and their own
    /// values still to be found.
    pub fn best_proved(&self) -> bool {
        let known = || self.lines[0].exact && self.lines[1..].iter().all(|l| l.exact || l.no_better);
        self.complete_field && (self.done || known())
    }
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

/// The shortest time between two reports of finished work nobody waits for:
/// all that a search on a full machine can finish without its caller hearing.
/// Where a report is dear it is `DEAR` times what the last one took, up to the
/// second figure: on a full machine one may take long for no fault of its own.
const SOON: [Duration; 2] = [Duration::from_millis(5), Duration::from_millis(50)];
const DEAR: u32 = 20;

/// The thread beside a running search: it reports on the interval and
/// answers when the search is late.
struct Watch<'a> {
    limits: &'a Limits<'a>,
    interval: Duration,
    last: Instant,
    /// Reports finished work at once ([`Settings::at_once`]), when it last
    /// did, and how long that took.
    at_once: bool,
    told: Instant,
    took: Duration,
    /// When the stop or the time limit was first seen.
    ended: Option<Instant>,
    /// Set then, for a search that ends by a flag of its own.
    over: Option<&'a AtomicBool>,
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
        Self { limits, interval, last: start, at_once: false, told: start, took: Duration::ZERO, ended: None, over: None }
    }

    fn of(limits: &'a Limits<'a>, settings: &Settings, start: Instant) -> Self {
        Self { at_once: settings.at_once, ..Self::new(limits, settings.interval, start) }
    }

    /// Whether to report what has just been finished.
    fn news(&mut self) -> bool {
        // What comes in after the end is the last there will be.
        self.due() || self.at_once && (self.told.elapsed() >= (self.took * DEAR).clamp(SOON[0], SOON[1]) || self.limits.reason(0).is_some())
    }

    /// Reports.
    fn tell(&mut self, report: impl FnOnce()) {
        let start = Instant::now();
        report();
        self.told = Instant::now();
        self.took = self.told - start;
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
            if let Some(reason) = self.limits.reason(0) {
                if let Some(over) = self.over {
                    over.store(true, Ordering::Relaxed);
                }
                if self.ended.get_or_insert_with(Instant::now).elapsed() >= GRACE {
                    return Wake::Late(reason);
                }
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
    let term = super::static_term(klv.statics(bag), opponent);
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
    let behind = settings.behind;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(settings.threads.max(1))
        .start_handler(move |_| if behind { super::crew::behind_the_rest() })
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
        empty_bag::run(kwg, view, settings, limits, &candidates, complete, &pool, start, &mut report)
    } else if pre_endgame::BAGS.contains(&bag) && settings.solvable() && limits.leader_worlds.is_none() && limits.threshold_z.is_none() {
        // The solver ranks every legal move, whatever the static width.
        let every = settings.moves.is_empty();
        let field = if every { shortlist(kwg, klv, view, usize::MAX >> 1) } else { candidates };
        late::run(kwg, klv, view, settings, limits, &field, every || complete, start, &mut report)
    } else if late_mid::BAGS.contains(&bag) && settings.solvable() && limits.leader_worlds.is_none() && limits.threshold_z.is_none()
        && plays_to_the_end(bag, settings.threads, limits.until.map(|u| u.saturating_duration_since(start)))
    {
        late::middle(kwg, klv, view, settings, limits, start, &mut report)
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

    pub(super) fn data() -> (Kwg, Klv) {
        let read = |key| std::fs::read(std::env::var(key).expect("CRAB_KWG and CRAB_KLV name the word list")).expect("its file");
        (Kwg::from_bytes(&read("CRAB_KWG")).unwrap(), Klv::from_bytes(&read("CRAB_KLV")).unwrap())
    }

    /// The search42 game 0 position before turn 7 (bag 56), from the CGP.
    pub(super) fn midgame() -> View {
        view_of("15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/2INJERA2NO3/2TOONS3DE3/15/15/15", "AENRTVY", [63, 156])
    }

    /// Board rows and the mover's rack, the opponent holding the rest.
    pub(super) fn view_of(rows: &str, tiles: &str, scores: [i32; 2]) -> View {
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
    pub(super) fn endgame_view() -> View {
        view_of("5PLEWS4C/9CHINTZ/3WEBBIER4A/9I1G2R/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E13I", "DELNORS", [327, 362])
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_depth_limited_endgame_ends_with_a_reason_and_the_cap_it_finished() {
        let (kwg, klv) = data();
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
        let (kwg, klv) = data();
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
    fn a_matched_move_gets_as_many_worlds_as_any_other() {
        let (kwg, klv) = data();
        let stop = AtomicBool::new(false);
        let view = midgame();
        // Two moves far behind the best, one of them matched.
        let field: Vec<_> = shortlist(&kwg, &klv, &view, 64).iter().map(|c| (c.action, c.score)).collect();
        let [matched, other] = [field[63].0, field[62].0];
        for (by, plies) in [(Some(4096), Some(2)), (None, Some(2)), (None, None)] {
            let until = by.is_none().then(|| Instant::now() + Duration::from_millis(if plies.is_some() { 1500 } else { 4000 }));
            let limits = Limits { stop: &stop, until, leader_worlds: by, threshold_z: None };
            let settings = Settings { moves: field.clone(), matched: vec![matched], threads: 4, plies, ..Settings::default() };
            let r = analyze(&kwg, &klv, &view, &settings, &limits, |_| {});
            assert!(plies.is_some() || r.level > 0, "no deeper level was tried");
            let worlds = |a: Action| r.lines.iter().find(|l| l.action == a).expect("a line for each move").worlds;
            let most = r.lines.iter().map(|l| l.worlds).max().unwrap();
            assert_eq!(worlds(matched), most, "limit {by:?}");
            assert!(worlds(other) < most / 2, "limit {by:?}: {} of {most}", worlds(other));
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_width_equal_to_the_legal_count_is_a_complete_field() {
        // Width 12 with exactly 12 legal moves.
        let (kwg, klv) = data();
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
        let (kwg, klv) = data();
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
        // A proof of the win says nothing about the spread.
        assert!(r.lines[0].exact && r.lines.iter().all(|l| l.win_exact == l.exact && !l.spread_exact));
        // A level or a number of rollouts names the sampled analysis.
        let settings = Settings { max_level: Some(0), ..settings };
        let limits = Limits { leader_worlds: Some(64), ..limits };
        let r = analyze(&kwg, &klv, &view, &settings, &limits, |_| {});
        assert_eq!((r.stop, r.lines[0].worlds), (Some("worlds"), 64));
    }

    /// Lost on every draw. Its wins are proved and its spreads are not: 5K.SO
    /// was called exact at -55, and loses by 71.5.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_proved_loss_has_no_exact_spread() {
        let (kwg, klv) = data();
        let stop = AtomicBool::new(false);
        let limits = Limits { stop: &stop, until: Some(Instant::now() + Duration::from_secs(60)), leader_worlds: None, threshold_z: None };
        let view = view_of("7N7/6JINX5/2m4P7/2IF1TESTEEs3/2NAME9/W1UNI10/O1T1T2S7/R1I1Y2U3Q3/KRAI2IDEATIVE1/1A1B3O5FA/1D1I3R1C4V/1U1D3ABA1ORZO/1L1E3LOP4U/1A1MAYO1WE4C/1R2GONGS5H", "EEINOST", [342, 406]);
        let r = analyze(&kwg, &klv, &view, &Settings { threads: 6, ..Settings::default() }, &limits, |_| {});
        let first = &r.lines[0];
        assert!(first.exact && first.win_exact && first.win == 0. && first.spread > -30., "{} {} {}", first.exact, first.win, first.spread);
        assert!(r.lines.iter().all(|l| !l.spread_exact));
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn an_unvalued_move_shows_its_static_fallback_and_progress_keeps_time() {
        let (kwg, klv) = data();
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

    /// Something is always done, and it reaches further as time passes.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn an_analysis_never_stands_still() {
        let (kwg, klv) = data();
        for view in [midgame(), b15()] {
            let stop = AtomicBool::new(false);
            let settings = Settings { threads: 3, interval: Duration::from_millis(100), ..Settings::default() };
            let limits = Limits { stop: &stop, until: None, leader_worlds: None, threshold_z: None };
            let mut seen = Vec::new();
            let r = analyze(&kwg, &klv, &view, &settings, &limits, |r| {
                if r.stop.is_none() {
                    seen.push((r.elapsed, r.work, r.reach));
                }
                // A full machine takes longer to get to the searched replies.
                let far = r.elapsed > Duration::from_secs(8) && r.reach.replies > 0;
                stop.store(far || r.elapsed > Duration::from_secs(120), Ordering::Relaxed);
            });
            assert_eq!(r.stop, Some("stop"));
            let still = seen.windows(2).filter(|w| w[1].1 <= w[0].1).count();
            let gap = seen.windows(2).map(|w| w[1].0 - w[0].0).max().unwrap();
            println!("{} reports, {still} without news, at most {gap:?} apart, {} rollouts, {:?}", seen.len(), r.work, r.reach);
            assert!(still * 10 < seen.len() && gap < Duration::from_secs(2), "{seen:?}");
            let (first, last) = (seen[0].2, r.reach);
            assert!(last.moves >= first.moves && last.plies > first.plies && last.deals > first.deals && last.replies > first.replies, "{first:?} {last:?}");
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn the_first_worlds_are_reported_at_once() {
        let (kwg, klv) = data();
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
        let (kwg, klv) = data();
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
