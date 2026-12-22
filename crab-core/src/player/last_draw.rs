//! Match-point bounds over every legal root play and physical last draw,
//! each draw weighed by the opponent rack it leaves (`RackWeights`; the
//! physical count when uniform). Bounds that add draws up speak for those
//! weights. A win or a loss on all of them holds whatever the draw, since
//! no weight is zero.
//! A placement reveals both racks. After a pass we price an observation-only
//! policy. A player with a choice can improve on that policy, so its opponent
//! receives only the corresponding one-sided bound.
use super::{Rng, State, View, count, endgame, one_tile::deals, shortlist};
use crate::{
    Rack,
    belief::late::RackWeights,
    klv::Klv,
    movegen::{Action, Kwg, Prepared},
};
use crossbeam_channel::{Receiver, Sender};
use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, Ordering as AtomicOrdering},
    time::{Duration, Instant},
};

pub struct Decision {
    pub row: (Action, i32),
    pub legal: usize,
    pub visited: usize,
    pub worlds: usize,
    /// Every draw's weight together (`RackWeights::units`): the physical
    /// tiles when uniform. `value`, `optimal` and `regret` count twice the
    /// weight of a draw per match point.
    pub mass: i32,
    pub value: [i32; 2],
    pub optimal: [i32; 2],
    pub action_proved: bool,
    pub deadline_reached: bool,
    /// Bounds on the protected action in the full field when warm started.
    pub incumbent_bounds: Option<[i32; 2]>,
    pub leaves_proved: usize,
    pub searches: usize,
    pub nodes: u64,
    /// Rivals whose upper bound still exceeds the chosen action's lower
    /// bound, how many of them were never fully evaluated, whether pass is
    /// one, and their cells with an open interval.
    pub blockers: [usize; 4],
    /// Exact upper bound on how much the chosen action can trail the best
    /// legal action, in the units of `value` (twice the deal mass is 1 MP).
    pub regret: i32,
    /// No-pass mode: the search preferred Pass without a certificate, so the
    /// best non-pass was played instead.
    pub pass_replaced: bool,
    /// No-pass mode: Pass was played because its lower bound exceeds the best
    /// non-pass's upper bound.
    pub pass_certified: bool,
    /// Every root move's values on each last draw: only from [peg].
    pub arms: Vec<DrawValues>,
}

/// A root move's values on the physical last draws, for `go peg`.
#[derive(Clone, Debug)]
pub struct DrawValues {
    pub row: (Action, i32),
    pub draws: Vec<DrawValue>,
}

/// One last tile: how many copies of it are unseen, and the mover's result
/// when this tile is the one left in the bag (0 loss, 1 draw, 2 win), if
/// the search valued it, and whether that result is proved.
#[derive(Clone, Copy, Debug)]
pub struct DrawValue {
    pub tile: u8,
    pub copies: u8,
    pub outcome: Option<i32>,
    pub proved: bool,
}

/// How `search` solves post-draw leaves and treats Pass.
#[derive(Default)]
struct Mode<'t> {
    /// Solve leaves with the v2 empty-bag solver.
    v2: bool,
    /// The v2 table to use; a fresh one per call when None.
    table: Option<&'t endgame::v2::Table>,
    /// Only receives the private table after the search has returned its bounds.
    cleanup: Option<&'t mut GuardCleanup>,
    /// Play Pass only when it is certified strictly better than every legal
    /// non-pass.
    avoid_pass: bool,
    fixed_nodes: Option<u64>,
    /// Ends the search as the deadline does.
    cancel: Option<&'t AtomicBool>,
    /// Give back every move's values on every draw.
    report: bool,
}

const V2: Mode<'static> = Mode { v2: true, table: None, cleanup: None, avoid_pass: false, fixed_nodes: None, cancel: None, report: false };

/// One turn's retired table and parked move lists. Drop synchronously after
/// returning the move, before starting another clock. No worker survives here.
#[derive(Default)]
pub struct GuardCleanup(Option<endgame::v2::Table>);

impl Drop for GuardCleanup {
    fn drop(&mut self) {
        if self.0.is_some() && std::env::var("CRAB_BAG_ONE_TRACE").as_deref() == Ok("1") {
            let start = Instant::now();
            drop(self.0.take());
            eprintln!("guard-cleanup release-us={}", start.elapsed().as_micros());
        }
    }
}

#[derive(Clone, Copy)]
struct Cell {
    bounds: [i32; 2],
    margin: i32,
    estimate: i32,
    depth: usize,
    evaluated: bool,
    finished: bool,
}
impl Default for Cell {
    fn default() -> Self {
        Self {
            bounds: [0, 2],
            margin: 0,
            estimate: 1,
            depth: 0,
            evaluated: false,
            finished: false,
        }
    }
}

pub(super) fn restrict<T: Copy>(bounds: [T; 2], choices: [bool; 2], limits: [T; 2]) -> [T; 2] {
    [
        if choices[1] { limits[0] } else { bounds[0] },
        if choices[0] { limits[1] } else { bounds[1] },
    ]
}

struct Arm {
    row: (Action, i32),
    cells: Vec<Cell>,
}
#[derive(Clone, Copy, Default)]
struct Value {
    bounds: [i32; 2],
    estimate: i32,
    margin: i32,
    ready: bool,
}

impl Arm {
    fn value(&self, weights: &[i32]) -> Value {
        let mut v = Value {
            ready: true,
            ..Value::default()
        };
        for (c, &w) in self.cells.iter().zip(weights) {
            for (total, b) in v.bounds.iter_mut().zip(c.bounds) {
                *total += w * b;
            }
            v.estimate += w * c.estimate;
            v.margin += w * c.margin;
            v.ready &= c.evaluated;
        }
        v
    }
}

#[derive(Clone, Copy)]
struct Task {
    arm: usize,
    draw: usize,
    row: (Action, i32),
    cap: u64,
    estimate: bool,
    until: Instant,
}

#[allow(clippy::too_many_arguments)]
fn worker(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    deals: &[(u8, u8, Rack)],
    deadline: Instant,
    tasks: Receiver<Task>,
    results: Sender<(usize, usize, Cell, u64)>,
    v2: Option<&endgame::v2::Table>,
    limit_pv: bool,
    trace: Option<(usize, Instant)>,
    cancel: Option<&AtomicBool>,
) {
    let mut last_job = None;
    let mut max_late = Duration::ZERO;
    let prep = Prepared::new(kwg, &v.board);
    let mut search = v2.is_none().then(|| endgame::Search::new(kwg, deadline));
    if let (Some(search), Some(flag)) = (search.as_mut(), cancel) {
        search.cancel_on(flag);
    }
    let mut hidden = HashMap::new();
    for task in tasks {
        let (tile, _, opponent) = deals[task.draw];
        let mut s = State {
            kwg,
            prepared: prep.clone(),
            board: v.board,
            racks: [v.rack, opponent],
            bag: super::DrawBag::new(&[tile]),
            scores: v.scores,
            turn: 0,
            scoreless: v.scoreless,
            terminal: false,
        };
        let mut choices = [false; 2];
        let mut row = task.row;
        loop {
            s.play(row.0, row.1, &mut Rng::new(0));
            if s.terminal || s.bag.is_empty() {
                break;
            }
            // Only passes preserve this board and either player's rack.
            let own = s.racks[s.turn];
            let (reply, alternative) = *hidden.entry(own).or_insert_with(|| {
                let mut pooled = s.racks[1 - s.turn];
                pooled[tile as usize] += 1;
                let view = View {
                    board: v.board,
                    rack: own,
                    unseen: pooled,
                    opponent_rack_size: count(&s.racks[1 - s.turn]),
                    scores: [s.scores[s.turn], s.scores[1 - s.turn]],
                    scoreless: s.scoreless,
                    last: None,
                };
                let moves = shortlist(kwg, klv, &view, 2);
                ((moves[0].action, moves[0].score), moves.len() > 1)
            });
            choices[s.turn] |= alternative;
            row = reply;
        }
        let mut nodes = 0;
        let (proof, margin, depth) = if s.terminal {
            let spread = s.scores[0] - s.scores[1];
            (Some(spread.signum()), spread, 0)
        } else {
            let me = s.turn;
            let view = s.reply_view();
            let sign = if me == 0 { 1 } else { -1 };
            if let Some(table) = v2 {
                let until = task.until.min(deadline);
                let r = if limit_pv {
                    // This caller consumes the certified value. Principal-variation
                    // extraction must share the leaf's time and node allowance.
                    endgame::v2::fixed_stop_in(table, kwg, &view, until, task.cap, false, cancel)
                } else if let Some(flag) = cancel {
                    endgame::v2::solve_wdl_stop_in(table, kwg, &view, until, task.cap, flag)
                } else {
                    endgame::v2::solve_wdl_in(table, kwg, &view, until, task.cap)
                };
                nodes = r.nodes;
                (r.wdl.map(|o| sign * o as i32), sign * r.estimate, r.depth)
            } else {
                let search = search.as_mut().expect("v1 post-draw solver");
                search.set_deadline(task.until.min(deadline));
                let r = search.postdraw(&view, task.cap, task.estimate);
                nodes = r.nodes;
                (
                    r.outcome.map(|o| sign * o as i32),
                    sign * r.spread_estimate,
                    r.depth,
                )
            }
        };
        let bounds = restrict(proof.map_or([0, 2], |o| [1 + o; 2]), choices, [0, 2]);
        let cell = Cell {
            bounds,
            margin,
            estimate: 1 + proof.unwrap_or(margin.signum()),
            depth,
            evaluated: proof.is_some() || depth > 0,
            finished: proof.is_some(),
        };
        if let Some((_, origin)) = trace {
            let end = Instant::now();
            max_late = max_late.max(end.saturating_duration_since(task.until));
            last_job = Some(end.duration_since(origin).as_micros());
        }
        if results.send((task.arm, task.draw, cell, nodes)).is_err() {
            break;
        }
    }
    if let Some((id, origin)) = trace {
        eprintln!("guard-worker id={id} last-reply-us={last_job:?} max-job-lag-us={} exit-us={}", max_late.as_micros(), origin.elapsed().as_micros());
    }
}

pub fn choose(kwg: &Kwg, klv: &Klv, v: &View, deadline: Instant, workers: usize) -> Decision {
    search(
        kwg,
        klv,
        v,
        &RackWeights::uniform(v),
        deadline,
        workers,
        shortlist(kwg, klv, v, usize::MAX),
        None,
        None,
        Mode::default(),
    )
}

/// `choose_v2` protecting `played`: the search tries first to bound that
/// action and to prove a rival better. `incumbent_bounds` carries the played
/// action's bounds. A rival replaces it on bounds alone (`select`): strictly
/// better, or at least as good with more still open.
pub fn guard_v2(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    deadline: Instant,
    workers: usize,
    played: Action,
) -> Decision {
    GuardCleanup::default().guard_v2_in(None, kwg, klv, v, &RackWeights::uniform(v), deadline, workers, played)
}

impl GuardCleanup {
    /// `guard_v2` under `racks`. A supplied table stays with the actor and
    /// selects bounded PV extraction. A private one starts cold, is never
    /// visible to a subsequent search, and is freed by dropping `self`,
    /// after the move is returned.
    #[allow(clippy::too_many_arguments)]
    pub fn guard_v2_in(
        &mut self, table: Option<&endgame::v2::Table>, kwg: &Kwg, klv: &Klv, v: &View, racks: &RackWeights,
        deadline: Instant, workers: usize, played: Action,
    ) -> Decision {
        assert!(self.0.is_none(), "guard cleanup belongs to a single turn");
        search(
            kwg,
            klv,
            v,
            racks,
            deadline,
            workers,
            shortlist(kwg, klv, v, usize::MAX),
            Some((played, Vec::new())),
            None,
            Mode { table, cleanup: Some(self), ..V2 },
        )
    }
}

/// `choose` with every post-draw leaf solved by the v2 empty-bag solver.
/// No caller uses it yet.
pub fn choose_v2(kwg: &Kwg, klv: &Klv, v: &View, deadline: Instant, workers: usize) -> Decision {
    search(
        kwg,
        klv,
        v,
        &RackWeights::uniform(v),
        deadline,
        workers,
        shortlist(kwg, klv, v, usize::MAX),
        None,
        None,
        V2,
    )
}

/// The bag-one player of `crab-deep-v2`: `choose_v2` under `racks` on a caller-owned table
/// (kept for the whole game, so nothing is allocated or freed on the turn
/// clock), playing Pass only when it is certified strictly better than every
/// legal non-pass. Without that certificate the best non-pass is played: the
/// leaf model prices a pass against one fixed reply, and live forks at
/// recorded D6 passes found the best non-pass better.
pub fn choose_v2_in(
    table: &endgame::v2::Table,
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    racks: &RackWeights,
    deadline: Instant,
    workers: usize,
) -> Decision {
    search(
        kwg,
        klv,
        v,
        racks,
        deadline,
        workers,
        shortlist(kwg, klv, v, usize::MAX),
        None,
        None,
        Mode { table: Some(table), avoid_pass: true, ..V2 },
    )
}

pub fn choose_fixed_v2(table: &endgame::v2::Table, kwg: &Kwg, klv: &Klv, v: &View,
    until: Instant, nodes: u64) -> Decision {
    search(kwg,klv,v,&RackWeights::uniform(v),until,1,shortlist(kwg,klv,v,usize::MAX),None,None,
           Mode { table:Some(table),avoid_pass:true,fixed_nodes:Some(nodes),..V2 })
}

/// `go peg` at bag one: `choose_v2_in`'s search over the full field (or
/// over `moves`), playing Pass only when certified, giving back every
/// move's values on every last draw. The caller keeps `table`, as a player
/// keeps its game's: freeing one a search filled takes seconds. `cancel`
/// ends the search as the deadline does.
#[allow(clippy::too_many_arguments)]
pub fn peg(table: &endgame::v2::Table, kwg: &Kwg, klv: &Klv, v: &View, deadline: Instant, workers: usize,
           moves: Option<Vec<super::Candidate>>, cancel: Option<&AtomicBool>) -> Decision {
    let moves = moves.unwrap_or_else(|| shortlist(kwg, klv, v, usize::MAX));
    search(kwg, klv, v, &RackWeights::uniform(v), deadline, workers, moves, None, None,
           Mode { table: Some(table), avoid_pass: true, cancel, report: true, ..V2 })
}

/// Price one legal generated action with the same last-draw and pass bounds as full search.
pub fn evaluate(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    deadline: Instant,
    candidate: super::Candidate,
) -> [i32; 2] {
    search(kwg, klv, v, &RackWeights::uniform(v), deadline, 1, vec![candidate], None, None, Mode::default()).value
}

fn seed_reply_outs(
    kwg: &Kwg,
    v: &View,
    deals: &[(u8, u8, Rack)],
    arms: &mut [Arm],
    deadline: Instant,
) {
    // An already legal out still works on every root afterboard that
    // leaves its squares and word boundaries untouched. The opponent can
    // choose it once our placement reveals the last tile.
    let board = Prepared::new(kwg, &v.board);
    let mut outs: [Vec<endgame::OutWitness>; 27] = std::array::from_fn(|_| Vec::new());
    for lane in 0..30 {
        if Instant::now() >= deadline {
            break;
        }
        board.walk_lane(lane, v.unseen, |row, score, left: Rack| {
            let Action::Place(slots) = row else { return };
            if slots.iter().take_while(|&&s| s != 0).count() != v.opponent_rack_size {
                return;
            }
            let tile = left.iter().position(|&x| x != 0).unwrap();
            outs[tile].push(endgame::OutWitness::new(&v.board, slots, score));
        });
    }
    for options in &mut outs {
        options.sort_unstable_by_key(|m| std::cmp::Reverse(m.score));
    }
    if outs.iter().all(Vec::is_empty) {
        return;
    }
    for arm in arms {
        if Instant::now() >= deadline {
            break;
        }
        if !matches!(arm.row.0, Action::Place(_)) || v.scoreless == 5 && arm.row.1 == 0 {
            continue;
        }
        let mut leave = v.rack;
        for (n, k) in leave.iter_mut().zip(arm.row.0.consumed()) {
            *n -= k;
        }
        let margin = v.scores[0] + arm.row.1 - v.scores[1] - 2 * super::points(&leave);
        for (cell, &(tile, _, _)) in arm.cells.iter_mut().zip(deals) {
            let offset = margin - 2 * i32::from(crate::referee::VALUES[tile as usize]);
            for witness in &outs[tile as usize] {
                if witness.score < offset {
                    break;
                }
                if witness.survives(arm.row.0) {
                    cell.margin = offset - witness.score;
                    cell.bounds[1] = 1 + cell.margin.signum();
                    cell.estimate = cell.bounds[1];
                    cell.evaluated = cell.bounds[1] == 0;
                    cell.finished = cell.evaluated;
                    break;
                }
            }
        }
    }
}

fn pass_upper_bounds(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    deals: &[(u8, u8, Rack)],
    pass: &mut Arm,
    pool: &rayon::ThreadPool,
    until: Instant,
) -> u64 {
    use rayon::prelude::*;
    pool.install(|| {
        pass.cells
            .par_iter_mut()
            .zip(deals)
            .map(|(cell, &(tile, _, held))| {
                if Instant::now() >= until {
                    return 0;
                }
                let mut unseen = v.rack;
                unseen[usize::from(tile)] += 1;
                let reply = View {
                    board: v.board,
                    rack: held,
                    unseen,
                    opponent_rack_size: count(&v.rack),
                    scores: [v.scores[1], v.scores[0]],
                    scoreless: v.scoreless + 1,
                    last: None,
                };
                let mut search = endgame::Search::new(kwg, until);
                let mut defense = super::depletion::last_refill::Defense::new(64);
                let mut nodes = 0;
                let mut upper = i64::from(cell.bounds[1]);
                for (cap, width) in [(256, 16), (2048, 64), (16384, 64), (131072, 64)] {
                    if upper == 0 || Instant::now() >= until {
                        break;
                    }
                    let (next, work) = defense.tighten(
                        kwg,
                        klv,
                        &reply,
                        &[tile],
                        &mut search,
                        cap,
                        width,
                        until,
                        upper,
                    );
                    upper = next;
                    nodes += work;
                }
                cell.bounds[1] = upper as i32;
                cell.estimate = cell.estimate.clamp(cell.bounds[0], cell.bounds[1]);
                if cell.bounds[0] == cell.bounds[1] {
                    cell.finished = true;
                    cell.evaluated = true;
                }
                nodes
            })
            .sum()
    })
}

/// The move to play. A protected move gives way only on bounds: to the rival
/// proved strictly better with the highest floor, else to one that is proved
/// at least as good and can still turn out better. A move lost on every draw
/// therefore gives way to any move not yet refuted, the likeliest first. A
/// pass needs the strict proof. Without a protected move, a move lost on
/// every draw comes after every move still open.
fn select(values: &[Value], protected: Option<usize>, pass: &[bool]) -> usize {
    if let Some(inc) = protected {
        let [_, ceiling] = values[inc].bounds;
        let strict = (0..values.len()).filter(|&i| values[i].bounds[0] > ceiling).max_by_key(|&i| {
            let v = values[i];
            (v.bounds[0], v.estimate, v.margin, std::cmp::Reverse(i))
        });
        let open = (0..values.len())
            .filter(|&i| i != inc && !pass[i] && values[i].bounds[0] >= ceiling && values[i].bounds[1] > ceiling)
            .max_by_key(|&i| {
                // An unvalued move's estimate says nothing: it comes after
                // a valued one with any hope, before one without.
                let v = values[i];
                (v.bounds[0], if v.ready { v.estimate } else { 0 }, !v.ready, v.bounds[1], v.margin, std::cmp::Reverse(i))
            });
        return strict.or(open).unwrap_or(inc);
    }
    let largest_upper = values.iter().map(|v| v.bounds[1]).max().unwrap();
    let upper_count = values
        .iter()
        .filter(|v| v.bounds[1] == largest_upper)
        .count();
    let second_upper = values
        .iter()
        .filter(|v| v.bounds[1] < largest_upper)
        .map(|v| v.bounds[1])
        .max()
        .unwrap_or(0);
    (0..values.len())
        .max_by_key(|&i| {
            let v = values[i];
            let rival = if v.bounds[1] == largest_upper && upper_count == 1 {
                second_upper
            } else {
                largest_upper
            };
            (
                v.bounds[0] >= rival,
                v.bounds[1] > 0,
                v.ready,
                v.estimate,
                v.bounds[0],
                v.margin,
                std::cmp::Reverse(i),
            )
        })
        .unwrap()
}

/// In no-pass mode a chosen pass stands only when its lower bound beats the
/// upper bound of every legal non-pass, so no rival can be worth as much.
/// Otherwise the best non-pass is played. Returns the action and whether the
/// pass was certified or replaced.
fn guard_pass(values: &[Value], pass: &[bool], chosen: usize) -> (usize, bool, bool) {
    if !pass[chosen] {
        return (chosen, false, false);
    }
    let rivals: Vec<_> = (0..values.len()).filter(|&j| !pass[j]).collect();
    let Some(ceiling) = rivals.iter().map(|&j| values[j].bounds[1]).max() else {
        return (chosen, false, false);
    };
    if values[chosen].bounds[0] > ceiling {
        return (chosen, true, false);
    }
    let sub: Vec<_> = rivals.iter().map(|&j| values[j]).collect();
    (rivals[select(&sub, None, &vec![false; sub.len()])], false, true)
}

/// The narrow solver keeps its ordinary deadline. Its proposed move is the
/// fallback whenever wide search cannot prove a strict physical-deal gain.
pub struct Guarded {
    pub incumbent: super::one_tile::Decision,
    pub full_field: Option<Decision>,
}
impl Guarded {
    pub fn selected(&self) -> (Action, i32) {
        self.full_field
            .as_ref()
            .map_or((self.incumbent.action, self.incumbent.score), |d| d.row)
    }
}
pub fn guarded(kwg: &Kwg, klv: &Klv, v: &View, deadline: Instant, workers: usize) -> Guarded {
    guard(kwg, klv, v, deadline, workers, None)
}

/// Protect the native move and test legal opponent placements when it recommends passing.
pub fn guarded_with_replies(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    deadline: Instant,
    pool: &rayon::ThreadPool,
) -> Guarded {
    guard(
        kwg,
        klv,
        v,
        deadline,
        pool.current_num_threads(),
        Some(pool),
    )
}

fn guard(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    deadline: Instant,
    workers: usize,
    refutations: Option<&rayon::ThreadPool>,
) -> Guarded {
    let (incumbent, evidence) = super::one_tile::seed(kwg, klv, v, deadline, workers);
    let wins_all = evidence
        .iter()
        .find(|(a, _)| *a == incumbent.action)
        .is_some_and(|(_, cells)| cells.iter().all(|c| c.outcome == Some(1)));
    let full_field = if wins_all
        || deadline.saturating_duration_since(Instant::now()) < Duration::from_millis(5)
    {
        None
    } else {
        let mut all = Vec::new();
        super::evaluate(
            kwg,
            klv,
            &v.board,
            &v.rack,
            1,
            None,
            |action, score, prior| {
                all.push(super::Candidate {
                    action,
                    score,
                    prior,
                    samples: 0,
                    mean: 0.,
                });
            },
        );
        all.sort_unstable_by(|a, b| {
            b.prior
                .total_cmp(&a.prior)
                .then_with(|| a.action.cmp(&b.action))
        });
        Some(search(
            kwg,
            klv,
            v,
            &RackWeights::uniform(v),
            deadline,
            workers,
            all,
            Some((incumbent.action, evidence)),
            refutations,
            Mode::default(),
        ))
    };
    Guarded {
        incumbent,
        full_field,
    }
}

#[allow(clippy::too_many_arguments)]
fn search(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    racks: &RackWeights,
    deadline: Instant,
    workers: usize,
    moves: Vec<super::Candidate>,
    warm: Option<(Action, super::one_tile::Evidence)>,
    refutations: Option<&rayon::ThreadPool>,
    mode: Mode<'_>,
) -> Decision {
    let trace = (mode.v2 && warm.is_some()
        && std::env::var("CRAB_BAG_ONE_TRACE").as_deref() == Ok("1")).then(Instant::now);
    let own = (mode.v2 && mode.table.is_none()).then(|| endgame::v2::Table::new(1 << 18));
    let allocated = trace.map(|t| t.elapsed().as_micros());
    let table = if mode.v2 { mode.table.or(own.as_ref()) } else { None };
    let deals: Vec<_> = deals(v.unseen).collect();
    assert_eq!(count(&v.unseen), v.opponent_rack_size + 1);
    // At most eight units of physical weight, 2^16 fine: any sum of cells
    // fits an i32, margins included.
    let weights: Vec<i32> = deals.iter().map(|(_, _, rack)| racks.units(rack) as i32).collect();
    let mass: i32 = weights.iter().sum();
    let mut arms: Vec<_> = moves
        .into_iter()
        .map(|m| Arm {
            row: (m.action, m.score),
            cells: vec![Cell::default(); deals.len()],
        })
        .collect();
    let now = Instant::now();
    if warm.is_some() || mode.v2 {
        seed_reply_outs(
            kwg,
            v,
            &deals,
            &mut arms,
            if mode.fixed_nodes.is_some() { deadline } else { now + deadline.saturating_duration_since(now) / 12 },
        );
    }
    let protected = warm.as_ref().map(|(a, _)| {
        arms.iter()
            .position(|arm| arm.row.0 == *a)
            .expect("incumbent is legal")
    });
    if let Some((_, evidence)) = warm {
        for (action, prices) in evidence {
            debug_assert_eq!(prices.len(), deals.len());
            let arm = arms.iter_mut().find(|arm| arm.row.0 == action).unwrap();
            for ((cell, &(tile, _, _)), price) in arm.cells.iter_mut().zip(&deals).zip(prices) {
                assert_eq!(tile, price.tile);
                let margin = price.margin;
                if let Some(value) = price.outcome {
                    assert!((cell.bounds[0]..=cell.bounds[1]).contains(&(1 + value)));
                    cell.bounds = [1 + value; 2];
                    cell.estimate = 1 + value;
                    cell.evaluated = true;
                    cell.finished = true;
                } else {
                    cell.estimate = (1 + margin.signum()).clamp(cell.bounds[0], cell.bounds[1]);
                }
                cell.margin = margin;
            }
        }
    }
    let mut order: Vec<_> = (0..arms.len()).collect();
    let mut pass_nodes = 0;
    if let (Some(pool), Some(i)) = (refutations, protected)
        && arms[i].row.0 == Action::Pass
        && v.scoreless < 5
    {
        let start = Instant::now();
        let until = start + deadline.saturating_duration_since(start) / 3;
        pass_nodes = pass_upper_bounds(kwg, klv, v, &deals, &mut arms[i], pool, until);
        // Look first at placements on which the opponent has fewer proved winning outs.
        order.sort_by_key(|&j| std::cmp::Reverse(arms[j].value(&weights).bounds[1]));
    }
    if let Some(i) = order.iter().position(|&j| arms[j].row.0 == Action::Pass) {
        let pass = order.remove(i);
        order.insert(order.len().min(2), pass);
    }
    if let Some(i) = protected {
        let pos = order.iter().position(|&j| j == i).unwrap();
        order.remove(pos);
        order.insert(0, i);
    }
    let max = 2 * mass;
    let mut values: Vec<_> = arms.iter().map(|arm| arm.value(&weights)).collect();
    let mut chosen = protected.unwrap_or(0);
    let mut result = Decision {
        row: arms[0].row,
        legal: arms.len(),
        visited: 0,
        worlds: deals.len(),
        mass,
        value: [0, max],
        optimal: [0, max],
        action_proved: arms.len() == 1,
        deadline_reached: false,
        incumbent_bounds: None,
        leaves_proved: 0,
        searches: 0,
        nodes: pass_nodes,
        blockers: [0; 4],
        regret: 0,
        pass_replaced: false,
        pass_certified: false,
        arms: Vec::new(),
    };
    // `go peg`'s stop, or the caller having answered a turn without us.
    let answered = super::published::answered_flag();
    let cancel = mode.cancel.or(answered.as_deref());
    let cancelled = || cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed));
    let fixed = mode.fixed_nodes.is_some();
    let limit_pv = fixed || (protected.is_some() && mode.table.is_some());
    let workers = workers.clamp(1, arms.len() * deals.len());
    let mut spawn_us = 0;
    let mut stop_us = 0;
    let setup = trace.map(|t| t.elapsed().as_micros());
    std::thread::scope(|scope| {
        let (tx, rx) = crossbeam_channel::unbounded();
        let (done, answers) = crossbeam_channel::unbounded();
        for id in 0..workers {
            let (rx, done, deals, table) = (rx.clone(), done.clone(), &deals, table);
            let stamp = trace.map(|origin| (id, origin));
            scope.spawn(move || worker(kwg, klv, v, deals, deadline, rx, done, table, limit_pv, stamp, cancel));
        }
        drop(rx);
        drop(done);
        if let Some(t) = trace {
            spawn_us = t.elapsed().as_micros() - setup.unwrap();
        }
        let mut cap = 256u64;
        let mut width = 8usize.min(arms.len());
        // In no-pass mode a pass is played only when strictly better, so a
        // rival that could still equal it is not settled yet.
        let strict: Vec<i32> =
            arms.iter().map(|a| i32::from(mode.avoid_pass && a.row.0 == Action::Pass)).collect();
        let settled = |values: &[Value], j: usize, best: usize| {
            j == best || values[j].bounds[1] + strict[best] <= values[best].bounds[0]
        };
        'search: loop {
            if let Some(inc) = protected
                && values.iter().any(|v| v.bounds[0] > values[inc].bounds[1])
            {
                break;
            }
            let mut candidates = order[..width].to_vec();
            candidates.sort_by_key(|&i| {
                std::cmp::Reverse((
                    values[i].ready,
                    values[i].estimate,
                    values[i].bounds[0],
                    values[i].margin,
                ))
            });
            let mut work = false;
            let mut candidates = candidates.into_iter();
            while candidates.len() > 0 && Instant::now() < deadline && !cancelled() {
                if mode.fixed_nodes.is_some_and(|n| result.nodes >= n) { break 'search; }
                let mut admitted = Vec::new();
                let mut pending = 0;
                let mut available = mode.fixed_nodes.unwrap_or(u64::MAX).saturating_sub(result.nodes);
                let left = deadline.saturating_duration_since(Instant::now());
                let until =
                    (Instant::now() + (left / 2).max(Duration::from_millis(1))).min(deadline);
                // A rack has at most eight physical last tiles. Fill vacant
                // workers from the next arm, especially as proofs retire draws.
                for i in &mut candidates {
                    if i != chosen && settled(&values, i, chosen) {
                        continue;
                    }
                    for (draw, c) in arms[i]
                        .cells
                        .iter()
                        .enumerate()
                        .filter(|(_, c)| !c.finished)
                    {
                        let task_cap = cap.min(available);
                        if task_cap == 0 { break; }
                        available -= task_cap;
                        tx.send(Task {
                            arm: i,
                            draw,
                            row: arms[i].row,
                            cap: task_cap,
                            estimate: !c.evaluated,
                            until: if fixed { deadline } else { until },
                        })
                        .unwrap();
                        pending += 1;
                    }
                    admitted.push(i);
                    if pending >= workers {
                        break;
                    }
                }
                work |= pending > 0;
                for _ in 0..pending {
                    let (i, draw, mut cell, nodes) = answers.recv().unwrap();
                    let old = &mut arms[i].cells[draw];
                    if cell.finished
                        || cell.evaluated && (!old.evaluated || cell.depth >= old.depth)
                    {
                        cell.bounds = [
                            cell.bounds[0].max(old.bounds[0]),
                            cell.bounds[1].min(old.bounds[1]),
                        ];
                        debug_assert!(cell.bounds[0] <= cell.bounds[1]);
                        cell.estimate = cell.estimate.clamp(cell.bounds[0], cell.bounds[1]);
                        *old = cell;
                    }
                    result.searches += 1;
                    result.nodes += nodes;
                }
                for i in admitted {
                    values[i] = arms[i].value(&weights);
                    if let Some(inc) = protected
                        && (values[i].bounds[0] > values[inc].bounds[1]
                            || i == inc
                                && values.iter().any(|v| v.bounds[0] > values[inc].bounds[1]))
                    {
                        break 'search;
                    }
                    // In no-pass mode a pass winning every deal still has to
                    // be certified against the non-passes.
                    if values[i].bounds[0] == max
                        && !(mode.avoid_pass && arms[i].row.0 == Action::Pass)
                    {
                        chosen = i;
                        break 'search;
                    }
                    if values[i].ready
                        && (!values[chosen].ready
                            || (values[i].estimate, values[i].bounds[0], values[i].margin)
                                > (
                                    values[chosen].estimate,
                                    values[chosen].bounds[0],
                                    values[chosen].margin,
                                ))
                    {
                        chosen = i;
                    }
                }
            }
            if Instant::now() >= deadline || cancelled() {
                result.deadline_reached = true;
                break;
            }
            let best = (0..arms.len())
                .max_by_key(|&i| {
                    (
                        values[i].bounds[0],
                        values[i].estimate,
                        values[i].margin,
                        std::cmp::Reverse(i),
                    )
                })
                .unwrap();
            if (0..arms.len()).all(|j| settled(&values, j, best)) {
                chosen = best;
                // For a forced root action keep evaluating its value.
                if arms.len() > 1 || values[best].bounds[0] == values[best].bounds[1] {
                    break;
                }
            }
            if !work && width == arms.len() {
                break;
            }
            width = (width * 2).min(arms.len());
            cap = cap.saturating_mul(4);
        }
        if let Some(t) = trace {
            stop_us = t.elapsed().as_micros();
        }
        drop(tx);
    });
    let joined = trace.map(|t| t.elapsed().as_micros());
    // A later iteration can revise the previous leader's estimate down.
    // Prefer a proved optimal action, then the best complete-world estimate.
    let passes: Vec<_> = arms.iter().map(|a| a.row.0 == Action::Pass).collect();
    chosen = select(&values, protected, &passes);
    if mode.avoid_pass && passes[chosen] {
        (chosen, result.pass_certified, result.pass_replaced) =
            guard_pass(&values, &passes, chosen);
    }
    result.incumbent_bounds = protected.map(|i| values[i].bounds);
    result.row = arms[chosen].row;
    result.value = values[chosen].bounds;
    result.optimal = std::array::from_fn(|k| values.iter().map(|v| v.bounds[k]).max().unwrap());
    result.action_proved = values
        .iter()
        .enumerate()
        .all(|(j, v)| j == chosen || v.bounds[1] <= result.value[0]);
    result.visited = values.iter().filter(|v| v.ready).count();
    result.regret = (result.optimal[1] - result.value[0]).max(0);
    for (j, v) in values.iter().enumerate() {
        if j != chosen && v.bounds[1] > result.value[0] {
            result.blockers[0] += 1;
            result.blockers[1] += usize::from(!v.ready);
            result.blockers[2] += usize::from(arms[j].row.0 == Action::Pass);
            result.blockers[3] += arms[j]
                .cells
                .iter()
                .filter(|c| c.bounds[0] < c.bounds[1])
                .count();
        }
    }
    result.leaves_proved = arms
        .iter()
        .flat_map(|a| &a.cells)
        .filter(|c| c.bounds[0] == c.bounds[1])
        .count();
    if mode.report {
        result.arms = arms
            .iter()
            .map(|arm| DrawValues {
                row: arm.row,
                draws: arm.cells.iter().zip(&deals).map(|(c, &(tile, copies, _))| DrawValue {
                    tile,
                    copies,
                    outcome: c.evaluated.then_some(c.estimate),
                    proved: c.bounds[0] == c.bounds[1],
                }).collect(),
            })
            .collect();
    }
    let before_drop = trace.map(|t| t.elapsed().as_micros());
    if let Some(cleanup) = mode.cleanup {
        cleanup.0 = own;
    } else {
        drop(own);
    }
    if let Some(t) = trace {
        eprintln!("guard-timing grant-us={} joined-us={} before-table-drop-us={} done-us={} searches={} legal={} nodes={} allocation-us={} setup-us={} spawn-us={spawn_us} join-us={}",
            deadline.saturating_duration_since(t).as_micros(), joined.unwrap(), before_drop.unwrap(),
            t.elapsed().as_micros(), result.searches, result.legal, result.nodes,
            allocated.unwrap(), setup.unwrap(), joined.unwrap() - stop_us);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_guarded_move_gives_way_only_on_bounds() {
        let mut field = [
            Value {
                bounds: [0, 2],
                estimate: 0,
                ..Value::default()
            },
            Value {
                bounds: [2, 16],
                estimate: 16,
                ..Value::default()
            },
        ];
        let none = [false; 2];
        // Proved at least as good, and open above: it cannot lose by it.
        assert_eq!(select(&field, Some(0), &none), 1);
        // Exactly as good is no reason to leave.
        field[1].bounds = [2, 2];
        assert_eq!(select(&field, Some(0), &none), 0);
        // Nor is a better estimate without the bounds.
        field[1].bounds = [1, 16];
        assert_eq!(select(&field, Some(0), &none), 0);
        // Strictly better.
        field[1].bounds = [3, 4];
        assert_eq!(select(&field, Some(0), &none), 1);
        // A pass needs the strict proof.
        assert_eq!(select(&field, Some(0), &[false, true]), 1);
        field[1].bounds = [2, 16];
        assert_eq!(select(&field, Some(0), &[false, true]), 0);
        // Fixed actions relax only the player's own bound.
        assert_eq!(restrict([1, 1], [false, false], [0, 2]), [1, 1]);
        assert_eq!(restrict([1, 1], [true, false], [0, 2]), [1, 2]);
        assert_eq!(restrict([1, 1], [false, true], [0, 2]), [0, 1]);
        assert_eq!(restrict([1, 1], [true, true], [0, 2]), [0, 2]);
    }
    /// Recorded games: 52 of 312 bag-one turns played a move lost on every
    /// draw while others were still open.
    #[test]
    fn a_move_lost_on_every_draw_gives_way_to_the_likeliest_open_one() {
        let value = |bounds: [i32; 2], estimate, margin, ready| Value { bounds, estimate, margin, ready };
        let lost = value([0, 0], 0, -40, true);
        // Refuted too; open but valued as lost; never valued, one draw
        // refuted; never valued; valued with a chance.
        let mut field = vec![lost, value([0, 0], 0, 90, true), value([0, 16], 0, -30, true),
            value([0, 14], 7, 0, false), value([0, 16], 8, 0, false), value([0, 16], 2, -90, true)];
        for protected in [Some(0), None] {
            assert_eq!(select(&field, protected, &[false; 6]), 5);
        }
        assert_eq!(select(&field[..5], Some(0), &[false; 5]), 4);
        assert_eq!(select(&field[..4], Some(0), &[false; 4]), 3);
        for protected in [Some(0), None] {
            assert_eq!(select(&field[..3], protected, &[false; 3]), 2);
        }
        // Everything refuted: the protected move, or the best margin.
        assert_eq!(select(&field[..2], Some(0), &[false; 2]), 0);
        assert_eq!(select(&field[..2], None, &[false; 2]), 1);
        // A proved chance beats an open one.
        field[1].bounds = [1, 1];
        assert_eq!(select(&field, Some(0), &[false; 6]), 1);
    }
    #[test]
    fn a_pass_is_certified_only_above_every_rival_upper_bound() {
        let value = |bounds: [i32; 2], estimate, ready| Value { bounds, estimate, ready, ..Value::default() };
        let pass = [true, false, false];
        // The rival select prefers (complete, higher estimate) has a low
        // ceiling; an unfinished rival can still reach 16.
        let mut field = [value([10, 10], 10, true), value([8, 8], 8, true), value([0, 16], 0, false)];
        let sub = [field[1], field[2]];
        assert_eq!(select(&sub, None, &[false; 2]), 0, "the selected rival is not the max-upper-bound rival");
        assert_eq!(guard_pass(&field, &pass, 0), (1, false, true));
        // Once the open rival is bounded below the pass, the pass is certified.
        field[2].bounds = [0, 9];
        assert_eq!(guard_pass(&field, &pass, 0), (0, true, false));
        // Equal bounds are not a certificate.
        field[2].bounds = [0, 10];
        assert_eq!(guard_pass(&field, &pass, 0), (1, false, true));
        // A chosen non-pass, or a pass with no rival, is left alone.
        assert_eq!(guard_pass(&field, &pass, 1), (1, false, false));
        assert_eq!(guard_pass(&field[..1], &pass[..1], 0), (0, false, false));
    }
    #[test]
    #[ignore = "requires NWL23 KWG and KLV"]
    fn global_value_includes_every_draw_and_a_winning_pass() {
        let lex =
            Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        let klv =
            Klv::from_bytes(&std::fs::read(std::env::var("CRAB_KLV").unwrap()).unwrap()).unwrap();
        // Built before any clock starts: it takes a debug build seconds.
        lex.word_map();
        let mut v = View {
            last: None,
            board: [0; 225],
            rack: [0; 27],
            unseen: [0; 27],
            opponent_rack_size: 2,
            scores: [0, 0],
            scoreless: 5,
        };
        v.board[112] = 129;
        v.rack[26] = 1;
        v.unseen[0] = 2;
        v.unseen[16] = 1;
        for workers in [1, 3] {
            let d = choose(
                &lex,
                &klv,
                &v,
                Instant::now() + Duration::from_secs(2),
                workers,
            );
            assert!(d.action_proved && d.legal > 1);
            assert_eq!(
                (d.row, d.optimal, d.value, d.mass),
                ((Action::Pass, 0), [6, 6], [6, 6], 3)
            );
        }
        // Weighed draws keep a win on all of them a win, and price the
        // blank's placement, lost to a Q in the bag, by the Q's weight.
        let racks = RackWeights::given(&v, |r| if r[16] == 0 { 3. } else { 1. });
        let table = endgame::v2::Table::new(1 << 16);
        let d = choose_v2_in(&table, &lex, &klv, &v, &racks, Instant::now() + Duration::from_secs(5), 2);
        assert!(d.action_proved && d.pass_certified);
        assert_eq!((d.row, d.value), ((Action::Pass, 0), [2 * d.mass; 2]));
        assert!((d.mass - 3 * 65536).abs() <= 3);
        let borrowed = endgame::v2::Table::new(1 << 16);
        // Once the caller has answered the turn, neither search goes on.
        let board = std::sync::Arc::new(crate::player::published::Board::for_root(&v));
        board.freeze();
        let start = Instant::now();
        crate::player::published::with(&board, || {
            let far = start + Duration::from_secs(60);
            let d = GuardCleanup::default().guard_v2_in(Some(&borrowed), &lex, &klv, &v, &RackWeights::uniform(&v), far, 2, Action::Pass);
            assert!(d.deadline_reached);
            assert!(crate::player::one_tile::choose_weighed(&lex, &klv, &v, &RackWeights::uniform(&v), far, 2, 0).candidates.is_empty());
        });
        assert!(start.elapsed() < Duration::from_secs(20), "{:?}", start.elapsed());
        for table in [None, Some(&borrowed)] {
            let mut cleanup = GuardCleanup::default();
            let d = cleanup.guard_v2_in(
                table,
                &lex,
                &klv,
                &v,
                &RackWeights::uniform(&v),
                Instant::now() + Duration::from_secs(5),
                2,
                Action::Pass,
            );
            assert!(d.action_proved);
            assert_eq!(d.row, (Action::Pass, 0));
            assert_eq!(d.incumbent_bounds, Some([6, 6]));
            // Only private storage survives here, after the decision is final.
            assert_eq!(cleanup.0.is_some(), table.is_none());
        }
        v.board = [0; 225];
        v.rack = [0; 27];
        v.rack[16] = 1;
        v.unseen = [0; 27];
        v.unseen[0] = 1;
        v.unseen[25] = 1;
        v.opponent_rack_size = 1;
        v.scoreless = 0;
        let d = choose(&lex, &klv, &v, Instant::now() + Duration::from_secs(2), 2);
        assert!(d.action_proved);
        assert_eq!((d.row, d.legal, d.optimal), ((Action::Pass, 0), 1, [1, 1]));
    }
}
