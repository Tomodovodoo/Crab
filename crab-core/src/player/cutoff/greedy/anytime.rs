//! Anytime analysis with the value net at the rollout leaf: one search that
//! accumulates for as long as it runs. For people and tools; no game turn
//! calls it.
//!
//! **Worlds.** World `w` is a pure function of the seed and `w`: one kept
//! leave for the opponent, a refill, an ordered bag and a draw stream. A move
//! holds worlds `0..n`, so any two moves are paired on their common prefix, a
//! move left behind catches up on exactly the worlds it missed, and nothing
//! is ever cut or thrown away. A world rolls the move out once with the net
//! (the playing hybrid's replies and depth for the bag) and prices the same
//! deal and a few more on the native evaluator, the hybrid's control variate.
//!
//! **Rack weights.** Every world's leave is a fresh draw from the rack
//! model's proposal, weighted by its likelihood. The game search freezes 256
//! leaves and draws from those, which is right for a turn but leaves an error
//! that no amount of time removes; here it keeps shrinking. The tempering the
//! game search applies is used until the exact weights carry enough worlds.
//!
//! **Prior.** The classical analysis opens the search: its values are the
//! first answer, and stay in every estimate at the weight their own error and
//! the usual gap between the two evaluators give them. They matter while a
//! move has tens of net worlds and vanish after some hundreds.
//!
//! **Allocation**, as in `player::analysis`: the leader and every move
//! within two standard errors of it go on together, each other move gets the
//! worlds that separate it at three, and never fewer than a thirty-second of
//! the leader's. Depth and width stay the playing hybrid's however long the
//! run: at bags 15 and up wider replies and two more plies did not choose
//! better on the same worlds, so time
//! buys worlds on the moves that are still open.
use super::{
    CutoffObserver, InFlight, Leaf, Scorer, Slots, Valuation, control,
    reply::{self, Outcome, ReplySearch},
    reply_halving::{Packets, price_during_scoring},
};
use crate::{
    Rack,
    belief::{single, snis::{TracedLeave, Weigher, WorldBook}},
    klv::Klv,
    movegen::{Action, Kwg},
    player::{
        Candidate, DrawBag, Rng, View, count, draw_bag, match_expectation,
        analysis::{Limits, Line, Phase, Report},
        cutoff::PipelineTiming,
    },
};
use rayon::prelude::*;
use std::{
    collections::HashMap,
    sync::{Arc, atomic::{AtomicU32, Ordering::Relaxed}},
    time::{Duration, Instant},
};

/// Rollouts (a move on a world) in one wave: a device packet of cutoffs with
/// searched replies, and four with greedy ones, which cost one row each.
const SEARCHED_WAVE: usize = 128;
const GREEDY_WAVE: usize = 512;
/// A run without a fixed amount of work keeps its waves near this long, so
/// that a slow machine still reports and stops often.
const WAVE_TIME: Duration = Duration::from_millis(100);
/// A device that has not finished a wave by then never will.
const WAVE_LIMIT: Duration = Duration::from_secs(30);
/// Blocks of consecutive worlds a move keeps sums for. At this many, pairs
/// merge: memory stays fixed and a standard error rests on 512 blocks or more.
const MAX_BLOCKS: usize = 1024;
/// Distinct leaves drawn before worlds start to reuse them with fresh refills
/// and bags: bounds the likelihood cache. Their error by then is a hundredth
/// of a match point per 100.
const LEAVES: u64 = 1 << 17;
/// Leaves that set the tempering when the opening froze none.
const TEMPER_ON: u64 = 256;
/// Effective worlds from which the exact, untempered weights are used.
const EXACT_ESS: f64 = 512.;
/// Match points a rival must lead by to take the first place, or one standard
/// error if that is less: the table does not flicker over nothing.
const KEEP_PLACE: f64 = 0.002;
/// Measured quantities: match points, and spread in points.
const MP: usize = 0;
const SPREAD: usize = 1;
/// The typical gap between two close moves' values on the native evaluator
/// and on the net, beyond sampling error. Match points: 0.0066 at bags 31 and
/// up and 0.0098 at 15 to 30 on 128 recorded roots. The
/// spread figure is a guess on the same scale.
const MODEL_GAP: [f64; 2] = [0.01, 2.];
/// The same for one move's own value.
const MODEL_LEVEL: [f64; 2] = [0.03, 5.];
/// A gap's typical standard deviation per world, which steadies its measured
/// variance as this many further blocks would while blocks are few.
const TYPICAL_SD: [f64; 2] = [0.1, 40.];
const TYPICAL_BLOCKS: f64 = 4.;

/// How worlds deal the opponent's rack.
#[derive(Clone, Copy)]
pub struct Deals<'a> {
    /// A fresh draw from what the root mover may know, never one from a
    /// frozen posterior. `None` deals the unseen tiles uniformly.
    pub draw: Option<&'a (dyn Fn(&mut Rng) -> TracedLeave + Sync)>,
    /// Weighs the draws of a weighted rack model.
    pub weigher: Option<&'a Weigher<'a>>,
    /// A weighted draw fixes only its leave, and any refill of it is as good
    /// (not so with tiles pinned as drawn).
    pub refill: bool,
}

pub struct Settings<'a> {
    /// The classical analysis that opened the search. Its lines are the
    /// field, and their values the prior.
    pub opening: &'a Report,
    /// Rows the caller shows. The first few get a quarter of the leader's
    /// worlds even when they are far behind.
    pub multipv: usize,
    pub seed: u64,
    /// The playing hybrid's plies, the root move included, and its replies.
    pub depth: usize,
    pub reply: ReplySearch,
    pub batch: usize,
    pub valuation: Valuation,
    /// Every report's clock.
    pub start: Instant,
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Sums over a block of consecutive worlds for one move: the weights and the
/// weighted values, under the tempered weights and under the exact ones.
#[derive(Clone, Copy, Default)]
struct Block {
    w: [f64; 2],
    y: [[f64; 2]; 2],
}

impl Block {
    fn add(&mut self, other: &Block) {
        for k in 0..2 {
            self.w[k] += other.w[k];
            for q in 0..2 {
                self.y[k][q] += other.y[k][q];
            }
        }
    }
}

#[derive(Clone, Default)]
struct Arm {
    /// Worlds held: `0..n`.
    n: u64,
    blocks: Vec<Block>,
}

/// A mean and the variance of its error.
#[derive(Clone, Copy, Debug)]
struct Estimate {
    mean: f64,
    var: f64,
}

/// Both, each at the weight its error gives it.
fn blend(net: Option<Estimate>, prior: Estimate) -> Estimate {
    let Some(net) = net else { return prior };
    let (a, b) = (1. / net.var, 1. / prior.var);
    Estimate { mean: (a * net.mean + b * prior.mean) / (a + b), var: 1. / (a + b) }
}

/// What the opening says of a move: its value and that value's error, and the
/// error of its gap to the opening's leader.
#[derive(Clone, Copy)]
struct Prior {
    value: [f64; 2],
    se: [f64; 2],
    gap_se: [f64; 2],
}

impl Prior {
    fn of(line: &Line, now: f64, bag: usize) -> Self {
        let known = |x: f64, or: f64| if x.is_finite() { x } else { or };
        if line.worlds == 0 {
            // Not even the opening reached it: the native value of its static
            // equity, as uncertain as that is.
            let spread = now + f64::from(line.equity);
            let value = [match_expectation::value(spread, bag, 1, false), spread];
            return Self { value, se: [0.1, 25.], gap_se: [0.05, 12.] };
        }
        let gap_se = known(line.gap_se, line.win_se);
        Self {
            value: [line.win, known(line.spread, now + f64::from(line.equity))],
            se: [known(line.win_se, 0.1), known(line.spread_se, 25.)],
            // The opening pairs match points only.
            gap_se: [known(gap_se, 0.05), known(line.spread_se, 12.)],
        }
    }
}

/// A move's place: its gap to the leader (positive: behind), that gap's error
/// variance, and its variance per world.
#[derive(Clone, Copy)]
struct Standing {
    arm: usize,
    gap: Estimate,
    per_world: f64,
}

/// The accumulated search: every world so far, and the decisions that rest on
/// nothing but them.
struct Table {
    prior: Vec<Prior>,
    arms: Vec<Arm>,
    /// Worlds in one block, the same for every move.
    per_block: u64,
    /// Exact weight sums over the distinct worlds dealt, for their effective
    /// number.
    seen: u64,
    exact: [f64; 2],
    /// Tempered and exact weights are the same.
    untempered: bool,
    lead: usize,
    /// Worlds the open moves are going to.
    top: u64,
    /// Rollouts done.
    work: u64,
    spread_known: bool,
}

/// One wave: these moves, on worlds `from..from + worlds`.
#[derive(Debug, PartialEq, Eq)]
struct Job {
    arms: Vec<usize>,
    from: u64,
    worlds: u64,
}

impl Table {
    fn new(prior: Vec<Prior>, untempered: bool) -> Self {
        let arms = vec![Arm::default(); prior.len()];
        Self { prior, arms, per_block: 1, seen: 0, exact: [0.; 2], untempered, lead: 0, top: 0, work: 0, spread_known: true }
    }

    /// Which weights the estimates read.
    fn weighting(&self) -> usize {
        usize::from(self.untempered || self.exact[0] * self.exact[0] >= EXACT_ESS * self.exact[1])
    }

    /// A finished wave: `rows` world by world in the job's move order, and
    /// each world's tempered and exact weight.
    fn add(&mut self, job: &Job, rows: &[[f64; 2]], weights: &[[f64; 2]]) {
        assert_eq!((rows.len(), weights.len() as u64), (job.arms.len() * weights.len(), job.worlds));
        for (i, (row, w)) in rows.chunks_exact(job.arms.len()).zip(weights).enumerate() {
            let world = job.from + i as u64;
            if world == self.seen {
                self.seen += 1;
                self.exact[0] += w[1];
                self.exact[1] += w[1] * w[1];
            }
            let at = (world / self.per_block) as usize;
            for (&a, y) in job.arms.iter().zip(row) {
                let arm = &mut self.arms[a];
                debug_assert_eq!(arm.n, world);
                if arm.blocks.len() == at {
                    arm.blocks.push(Block::default());
                }
                self.spread_known &= y[SPREAD].is_finite();
                arm.blocks[at].add(&Block { w: *w, y: w.map(|w| y.map(|y| w * y)) });
                arm.n += 1;
            }
        }
        self.work += rows.len() as u64;
        while self.arms.iter().any(|a| a.blocks.len() > MAX_BLOCKS) {
            self.per_block *= 2;
            for arm in &mut self.arms {
                arm.blocks = arm.blocks.chunks(2).map(|pair| {
                    let mut sum = pair[0];
                    if let Some(next) = pair.get(1) {
                        sum.add(next);
                    }
                    sum
                }).collect();
            }
        }
    }

    /// Worlds of a move that fall in block `b`.
    fn filled(&self, arm: usize, b: usize) -> u64 {
        self.arms[arm].n.saturating_sub(b as u64 * self.per_block).min(self.per_block)
    }

    /// The net's value of `a`, or its lead over `other` on the worlds both
    /// hold, with its error and its variance per world. The error is taken
    /// between blocks, so it covers the weights and the controls too. A block
    /// the two hold unequal parts of is left out until the later one is there.
    fn net(&self, a: usize, other: Option<usize>, quantity: usize) -> Option<(Estimate, f64)> {
        let k = self.weighting();
        let (mut worlds, mut w, mut y) = (0u64, 0., 0.);
        let mut blocks: Vec<(f64, f64)> = Vec::with_capacity(self.arms[a].blocks.len());
        for (b, x) in self.arms[a].blocks.iter().enumerate() {
            let filled = self.filled(a, b);
            let mut value = x.y[k][quantity];
            if let Some(o) = other {
                if self.filled(o, b) != filled {
                    continue;
                }
                value -= self.arms[o].blocks[b].y[k][quantity];
            }
            worlds += filled;
            w += x.w[k];
            y += value;
            blocks.push((x.w[k], value));
        }
        if w <= 0. {
            return None;
        }
        let mean = y / w;
        let m = blocks.len() as f64;
        let typical = TYPICAL_SD[quantity] * TYPICAL_SD[quantity];
        let mut per_world = typical;
        if m > 1. {
            let squares: f64 = blocks.iter().map(|&(bw, by)| (by - bw * mean).powi(2)).sum();
            let measured = squares / (w * w) * m / (m - 1.) * worlds as f64;
            per_world = ((m - 1.) * measured + TYPICAL_BLOCKS * typical) / (m - 1. + TYPICAL_BLOCKS);
        }
        Some((Estimate { mean, var: per_world / worlds as f64 }, per_world))
    }

    /// How far `a` trails `lead`, all evidence together.
    fn gap(&self, lead: usize, a: usize, quantity: usize) -> (Estimate, f64) {
        let (l, x) = (&self.prior[lead], &self.prior[a]);
        let prior = Estimate {
            mean: l.value[quantity] - x.value[quantity],
            var: l.gap_se[quantity].powi(2) + x.gap_se[quantity].powi(2) + MODEL_GAP[quantity].powi(2),
        };
        let net = self.net(lead, Some(a), quantity);
        let per_world = net.map_or(TYPICAL_SD[quantity].powi(2), |n| n.1);
        (blend(net.map(|n| n.0), prior), per_world)
    }

    /// A move's own value.
    fn level(&self, a: usize, quantity: usize) -> Estimate {
        let p = &self.prior[a];
        let prior = Estimate { mean: p.value[quantity], var: p.se[quantity].powi(2) + MODEL_LEVEL[quantity].powi(2) };
        blend(self.net(a, None, quantity).map(|n| n.0), prior)
    }

    /// Every move, best first, against the leader. The leader keeps its place
    /// until a rival is ahead by one standard error or [`KEEP_PLACE`].
    fn standings(&mut self) -> Vec<Standing> {
        // Pairs share different worlds, so three moves can each lead the
        // next: a few steps settle it or leave it to more worlds.
        let mut steps = 0;
        let mut rows = loop {
            let mut rows = (0..self.arms.len()).filter(|&a| a != self.lead).map(|arm| {
                let (gap, per_world) = self.gap(self.lead, arm, MP);
                Standing { arm, gap, per_world }
            }).collect::<Vec<_>>();
            rows.sort_by(|a, b| a.gap.mean.total_cmp(&b.gap.mean).then(a.arm.cmp(&b.arm)));
            match rows.first() {
                Some(best) if steps < 4 && -best.gap.mean > best.gap.var.sqrt().min(KEEP_PLACE) => self.lead = best.arm,
                _ => break rows,
            }
            steps += 1;
        };
        rows.insert(0, Standing { arm: self.lead, gap: Estimate { mean: 0., var: 0. }, per_world: 0. });
        rows
    }

    /// The next wave, of about `size` rollouts. `limit` caps a move's worlds.
    fn next(&mut self, size: usize, multipv: usize, limit: u64) -> Job {
        let order = self.standings();
        let open = |rank: usize, s: &Standing| rank < 2 || s.gap.mean <= 2. * s.gap.var.sqrt();
        let contested = order.iter().enumerate().filter(|(r, s)| open(*r, s)).count();
        loop {
            let top = self.top.min(limit);
            let target = |rank: usize, s: &Standing| {
                if open(rank, s) {
                    return top;
                }
                let share = if rank < multipv.min(8) { 4 } else { 32 };
                ((9. * s.per_world / (s.gap.mean * s.gap.mean)).ceil() as u64).clamp(top.div_ceil(share), top)
            };
            let behind: Vec<(usize, u64, u64)> = order.iter().enumerate()
                .map(|(rank, s)| (s.arm, self.arms[s.arm].n, target(rank, s)))
                .filter(|&(_, n, target)| n < target)
                .collect();
            // The furthest behind first, up to where they meet the next.
            let Some(from) = behind.iter().map(|b| b.1).min() else {
                self.top = top + (top / 8).max(size.div_ceil(contested) as u64).min(4096);
                continue;
            };
            let next = behind.iter().map(|b| b.1).filter(|&n| n > from).min().unwrap_or(u64::MAX);
            let mut here: Vec<_> = behind.into_iter().filter(|b| b.1 == from).collect();
            here.truncate(size.max(1));
            let worlds = here.iter().map(|b| b.2).min().expect("a move behind its target").min(next) - from;
            return Job {
                worlds: worlds.min(size.div_ceil(here.len()) as u64),
                arms: here.into_iter().map(|b| b.0).collect(),
                from,
            };
        }
    }
}

/// One world's draws: the root deal the net plays, then the control's others.
struct World {
    leave: TracedLeave,
    deals: Vec<(Rack, DrawBag, u64)>,
}

impl Deals<'_> {
    fn leave(&self, view: &View, salt: u64, world: u64) -> TracedLeave {
        let mut rng = Rng::new(mix(salt ^ (world % LEAVES).wrapping_mul(0xd1342543de82ef95)));
        match self.draw {
            Some(draw) => draw(&mut rng),
            None => TracedLeave {
                rack: single::draw(&view.unseen, view.opponent_rack_size, &mut rng), leave: [0; 27], log_ratio: 0., scored: false,
            },
        }
    }

    fn world(&self, view: &View, salt: u64, world: u64, share: usize) -> World {
        let leave = self.leave(view, salt, world);
        let mut rng = Rng::new(mix(salt.rotate_left(23) ^ world.wrapping_mul(0x9e3779b97f4a7c15)));
        let rest = (self.weigher.is_some() && self.refill)
            .then(|| single::minus(&view.unseen, &leave.leave).expect("a leave from the unseen tiles"));
        let deals = (0..share).map(|_| {
            let rack = match (&rest, self.weigher, self.draw) {
                (Some(rest), ..) => single::plus(&leave.leave, &single::draw(rest, view.opponent_rack_size - count(&leave.leave), &mut rng)),
                (None, Some(_), _) => leave.rack,
                (None, None, Some(draw)) => draw(&mut rng).rack,
                (None, None, None) => single::draw(&view.unseen, view.opponent_rack_size, &mut rng),
            };
            (rack, draw_bag(&view.unseen, &rack, &mut rng), rng.next())
        }).collect();
        World { leave, deals }
    }
}

/// The control that goes with a rollout: how many native worlds each net
/// world brings, and the price that plays the same line to the same cutoff.
#[derive(Clone, Copy)]
struct Control {
    share: usize,
    stage: control::Stage,
    column: usize,
}

impl Control {
    /// Four plies at bags 15 and up as the hybrid plays (`control`). A
    /// greedy six-ply line is the native six-ply rollout itself with the net
    /// at its end, so that price is the control there; four deals a world
    /// keep the processors and the device about equally busy.
    fn of(bag: usize, depth: usize, reply: ReplySearch) -> Option<Self> {
        match depth {
            4 if bag >= 15 => Some(Self { share: control::MULTIPLE, stage: control::Stage::Control, column: 0 }),
            6 if reply.k == 1 => Some(Self { share: 4, stage: control::Stage::Screen, column: 1 }),
            _ => None,
        }
    }
}

struct Rollouts<'a, 'd> {
    kwg: &'a Kwg,
    klv: &'a Klv,
    view: &'a View,
    settings: &'a Settings<'a>,
    deals: &'a Deals<'d>,
    control: Option<Control>,
    salt: u64,
    workers: &'a rayon::ThreadPool,
}

impl Rollouts<'_, '_> {
    /// Play `arms` on worlds `from..from + worlds`: [match points, spread]
    /// for the root mover, world by world, and each world's log weight.
    /// `None` when `until` came first.
    #[allow(clippy::type_complexity)]
    fn play<T: Send, S: Scorer<T>>(
        &self,
        arms: &[Candidate],
        from: u64,
        worlds: u64,
        until: Instant,
        slots: &mut Slots<S>,
        encode: &(impl Fn(Leaf<'_, '_>) -> T + Sync),
    ) -> Result<Option<(Vec<[f64; 2]>, Vec<f64>)>, String> {
        let (n, width) = (worlds as usize, arms.len());
        let share = self.control.map_or(1, |c| c.share);
        let dealt: Vec<World> = (0..worlds).map(|w| self.deals.world(self.view, self.salt, from + w, share)).collect();
        // The net's deals first, then the control's others, world by world.
        let mut all: Vec<_> = dealt.iter().map(|w| w.deals[0]).collect();
        all.extend(dealt.iter().flat_map(|w| &w.deals[1..]));
        let leaves: Vec<TracedLeave> = dealt.iter().map(|w| w.leave).collect();
        let nets = &all[..n];
        // The cutoff spread is on the leaf and not in the net's answer.
        let spreads: Arc<Vec<AtomicU32>> = Arc::new((0..n * width).map(|_| AtomicU32::new(f32::NAN.to_bits())).collect());
        let observer: Box<CutoffObserver> = {
            let spreads = spreads.clone();
            let worlds: HashMap<u64, usize> = nets.iter().enumerate().map(|(i, d)| (d.2, i)).collect();
            let actions: Vec<Action> = arms.iter().map(|a| a.action).collect();
            Box::new(move |leaf, arm, plies, stream| {
                if let (Some(w), Some(a)) = (worlds.get(&stream), actions.iter().position(|&x| x == arm.action)) {
                    // The root mover played the last move of an odd line.
                    let spread = if plies % 2 == 1 { leaf.native_spread } else { -leaf.native_spread };
                    spreads[w * width + a].store(spread.to_bits(), Relaxed);
                }
            })
        };
        let exchanges = slots.root_exchanges;
        let mut pipe = InFlight {
            paired_stopping: false,
            scorer: &mut slots.scorer,
            busy: &mut slots.busy,
            event_wait: slots.event_wait,
            origin: Instant::now(),
            trace: None,
            valuation: self.settings.valuation,
            error: None,
            snis: None,
        };
        let timing = PipelineTiming::default();
        let mover_mp = |p: &f32| f64::from(*p);
        let mut evaluate = |submitted: &mut dyn FnMut()| {
            let mut packets = Packets::default();
            let mut spent = 0;
            let mut score = |part, rows: &[T]| packets.score(
                part, &mut pipe, rows, self.settings.batch, 2, until, &mut spent, u64::MAX, &timing, &mut *submitted,
            );
            reply::schedule(
                self.kwg, self.klv, self.view, arms, nets, [0; 27], self.settings.depth, self.settings.reply, Some(&timing),
                exchanges, self.settings.valuation, self.workers, until, Some(&*observer), encode, true, &mut score, &mover_mp,
            )
        };
        let compute = || match self.control {
            Some(c) => {
                let pool = control::pool(self.workers.current_num_threads());
                price_during_scoring(pool, evaluate, || control::prices(self.kwg, self.klv, self.view, arms, &all, pool, until, c.stage))
                    .map(|(rows, prices)| rows.zip(prices.map(Some)))
            }
            None => evaluate(&mut || {}).map(|rows| rows.map(|r| (r, None))),
        };
        let (played, log_w) = match self.deals.weigher {
            Some(weigher) => weigher.overlap(&leaves, Some(until), compute),
            None => (compute(), Some(vec![0.; n])),
        };
        let (Some((rows, prices)), Some(log_w)) = (played?, log_w) else { return Ok(None) };
        if rows.len() != n * width {
            return Err("incomplete analysis wave".into());
        }
        let values = rows.iter().enumerate().map(|(j, row)| {
            let (world, a) = (j / width, j % width);
            let spread = match row {
                Outcome::Settled(s) => f64::from(*s),
                _ => f64::from(f32::from_bits(spreads[j].load(Relaxed))),
            };
            let mut mp = row.root_mp(&mover_mp);
            if let (Some(c), Some(prices)) = (self.control, &prices) {
                let own = prices[j][c.column];
                let others: f64 = (0..share - 1).map(|k| prices[(n + world * (share - 1) + k) * width + a][c.column]).sum();
                mp += control::ControlStats::BETA * ((own + others) / share as f64 - own);
            }
            [mp, spread]
        }).collect();
        Ok(Some((values, log_w)))
    }
}

/// The exponent the game search would temper this root's weights by: the
/// opening's, if it froze its posterior, else that of the first leaves.
fn tempering(view: &View, deals: &Deals, salt: u64, workers: &rayon::ThreadPool) -> f64 {
    let Some(weigher) = deals.weigher else { return 1. };
    if let Some(particles) = weigher.frozen.get() {
        return particles.gamma;
    }
    let leaves: Vec<TracedLeave> = (0..TEMPER_ON).map(|w| deals.leave(view, salt, w)).collect();
    workers.install(|| leaves.par_iter().filter(|l| l.scored).for_each(|l| {
        weigher.likelihood.log_psi(&l.leave);
    }));
    let mut book = WorldBook::default();
    book.record(&leaves, &weigher.log_weights(&leaves));
    book.settle();
    book.gamma()
}

/// How large waves are from now on, and the next one, in rollouts. They were
/// `size`, the last one took (rollouts, seconds), and `left` seconds are to
/// go: waves that end often, and a last one that fits, or `None` when none
/// does. A wave has a fixed cost too (the round trips of its plies), so a
/// small one is hardly faster: never less than a quarter packet for the sake
/// of reporting often, or a loaded machine would end at waves of a rollout or
/// two, all cost and no work. Nor does a short wave of a few rollouts, a move
/// catching up, make the next one small.
fn wave_size(whole: usize, size: usize, (rollouts, seconds): (usize, f64), left: Option<f64>) -> Option<(usize, usize)> {
    let within = |time: f64| (rollouts as f64 * time / seconds) as usize;
    let often = within(WAVE_TIME.as_secs_f64());
    let size = if seconds > WAVE_TIME.as_secs_f64() { often.min(size) } else { often.max(size) }.clamp(whole.div_ceil(4), whole);
    match left {
        Some(left) if left < seconds / 4. => None,
        Some(left) => Some((size, size.min(within(left)).max(2))),
        None => Some((size, size)),
    }
}

fn weight(log_w: f64, gamma: f64) -> f64 {
    if log_w == 0. || gamma == 0. { 1. } else { (gamma * log_w).exp() }
}

/// Search until `limits` end it, calling `report` after every wave, and
/// return the final report with its reason. With `leader_worlds` and no time
/// limit the result is the same on any machine and number of threads. A stop
/// is seen between waves; an error is the scorer's, and ends the search.
#[allow(clippy::too_many_arguments)]
pub fn analyze<T: Send, S: Scorer<T>>(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    settings: &Settings,
    deals: &Deals,
    limits: &Limits,
    workers: &rayon::ThreadPool,
    slots: &mut Slots<S>,
    encode: impl Fn(Leaf<'_, '_>) -> T + Sync,
    mut report: impl FnMut(&Report),
) -> Result<Report, String> {
    let bag = count(&view.unseen) - view.opponent_rack_size;
    let lines = &settings.opening.lines;
    if lines.is_empty() || settings.batch == 0 || bag == 0 {
        return Err("an analysis needs moves, a device batch and tiles in the bag".into());
    }
    let field: Vec<Candidate> = lines.iter()
        .map(|l| Candidate { action: l.action, score: l.score, prior: l.equity, samples: 0, mean: 0. })
        .collect();
    let now = f64::from(view.scores[0] - view.scores[1]);
    let salt = mix(settings.seed ^ 0x6e65_745f_616e_7974);
    let gamma = tempering(view, deals, salt, workers);
    let mut table = Table::new(lines.iter().map(|l| Prior::of(l, now, bag)).collect(), gamma == 1.);
    let rollouts = Rollouts { kwg, klv, view, settings, deals, control: Control::of(bag, settings.depth, settings.reply), salt, workers };
    let whole = if settings.reply.k > 1 { SEARCHED_WAVE } else { GREEDY_WAVE };
    let fixed = limits.leader_worlds.is_some() && limits.until.is_none();
    // The last wave's rollouts and time, to size the next. The first, of
    // unknown speed, is small where few threads play it.
    let mut last: Option<(usize, f64)> = None;
    let mut size = if fixed { whole } else { whole.min(64 * workers.current_num_threads()) };
    let summary = |table: &mut Table, stop| {
        let order = table.standings();
        let lead = [MP, SPREAD].map(|q| table.level(order[0].arm, q));
        let lines = order.iter().enumerate().map(|(rank, s)| {
            let level = [MP, SPREAD].map(|q| table.level(s.arm, q));
            // Every value is the leader's less the paired gap, so the order
            // and the values agree and share the leader's own error.
            let spread = if !table.spread_known { f64::NAN }
                else if rank == 0 { lead[SPREAD].mean }
                else { lead[SPREAD].mean - table.gap(order[0].arm, s.arm, SPREAD).0.mean };
            let held = table.arms[s.arm].n;
            Line {
                worlds: if held > 0 { held } else { lines[s.arm].worlds },
                win: (lead[MP].mean - s.gap.mean).clamp(0., 1.),
                win_se: level[MP].var.sqrt(),
                gap_se: s.gap.var.sqrt(),
                spread,
                spread_se: if table.spread_known { level[SPREAD].var.sqrt() } else { f64::NAN },
                endgames: 0,
                proved: 0,
                plies: Vec::new(),
                pv: Vec::new(),
                ..lines[s.arm].clone()
            }
        }).collect();
        Report {
            phase: Phase::Midgame, level: 1, plies: settings.depth, node_cap: 0, lines,
            work: settings.opening.work + table.work, nodes: 0, elapsed: settings.start.elapsed(), done: false,
            complete_field: settings.opening.complete_field, stop, rack_approximate: false,
            belief_impossible: deals.weigher.is_some_and(|w| w.likelihood.impossible()), summary: None,
        }
    };
    loop {
        let order = table.standings();
        let held = table.arms[order[0].arm].n;
        let stop = if limits.stop.load(Relaxed) {
            Some("stop")
        } else if limits.until.is_some_and(|u| Instant::now() >= u) {
            Some("movetime")
        } else if limits.leader_worlds.is_some_and(|n| held >= n.max(1)) {
            Some("worlds")
        } else if held >= 256 && limits.threshold_z.is_some_and(|z| order[1..].iter().all(|s| s.gap.mean > z * s.gap.var.sqrt())) {
            Some("threshold")
        } else {
            None
        };
        if stop.is_some() {
            return Ok(summary(&mut table, stop));
        }
        let left = limits.until.map(|u| u.saturating_duration_since(Instant::now()).as_secs_f64() * 0.9);
        let mut wave = size;
        if !fixed && let Some(last) = last {
            let Some(next) = wave_size(whole, size, last, left) else { return Ok(summary(&mut table, Some("movetime"))) };
            (size, wave) = next;
        }
        let job = table.next(wave, settings.multipv, limits.leader_worlds.unwrap_or(u64::MAX).max(1));
        let arms: Vec<Candidate> = job.arms.iter().map(|&a| field[a].clone()).collect();
        let began = Instant::now();
        let until = limits.until.map_or(began + WAVE_LIMIT, |u| u.min(began + WAVE_LIMIT));
        let Some((values, log_w)) = rollouts.play(&arms, job.from, job.worlds, until, slots, &encode)? else {
            if began.elapsed() >= WAVE_LIMIT {
                return Err(format!("the device did not finish a wave in {} seconds", WAVE_LIMIT.as_secs()));
            }
            // Cut by the time limit: the loop ends above.
            continue;
        };
        last = Some((values.len(), began.elapsed().as_secs_f64().max(1e-6)));
        let weights: Vec<[f64; 2]> = log_w.iter().map(|&w| [weight(w, gamma), weight(w, 1.)]).collect();
        table.add(&job, &values, &weights);
        report(&summary(&mut table, None));
    }
}

#[cfg(test)]
mod tests;
