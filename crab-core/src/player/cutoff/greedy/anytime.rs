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
//! the leader's.
//!
//! **Without an end** ([`endless`]). More of the same worlds only take noise
//! away, and what is left then is what the plain way cannot see. So a run of
//! twenty seconds or more asks one question over and over: which piece of work
//! takes most off the expected loss of playing the leader for its time
//! (`player::next`)? More worlds are one kind of piece, and every other way to
//! judge a move ([`Way`]) is another: the end seen from more sides, a longer
//! line, wider replies, replies thought about, a solved ending. Moves nobody
//! has looked at are pieces too, every legal placement and exchange. Nothing
//! is ever finished and nothing rests. The CPU's own analysis runs beside it
//! as a second judge: each move's value is both judges' word, weighted by the
//! noise and by the distance from the truth that is left to each.
use super::{
    InFlight, Leaf, Observe, Scorer, Slots, Valuation, control,
    reply::{self, Outcome, Part, ReplySearch, lines::{Lines, Way}},
    reply_halving::{Packets, price_during_scoring},
};
use crate::{
    Rack,
    belief::{single, snis::{TracedLeave, Weigher, WorldBook}},
    klv::Klv,
    movegen::{Action, Kwg},
    player::{
        Candidate, DrawBag, Rng, View, count, draw_bag, match_expectation,
        analysis::{self, Limits, Line, Phase, Reach, Report}, blocks::Blocks,
        cutoff::{PipelineTiming, judges::net_share},
        next,
    },
};
use rayon::prelude::*;
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    sync::{Arc, atomic::{AtomicBool, AtomicU32, Ordering::Relaxed}},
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
/// A move keeps sums for blocks of consecutive worlds, so many to a doubling.
/// So memory hardly grows, and moves with very different numbers of worlds
/// still pair on nearly all they share.
const BLOCKS: Blocks = Blocks(256);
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

/// A run with less time than this never goes on without an end, and one with
/// less left than `LEFT` no longer does.
const LONG: Duration = Duration::from_secs(20);
const LEFT: Duration = Duration::from_secs(5);
/// It starts once the leader has `KNOWN` worlds and every open rival's gap has
/// less noise than `QUIET`, in match points, or `LONG` has gone by.
const KNOWN: u64 = 256;
const QUIET: f64 = 0.002;
/// The CPU's word never counts for more than three times the net's: its own
/// idea of how close it comes to the truth is a guess.
const MOST_CPU: f64 = 3.;

/// Answers with the CPU's latest table and its number, if it is newer than
/// the one asked about. The first question starts the CPU's analysis.
pub type Cpu<'a> = dyn Fn(u64) -> Option<(u64, Arc<Report>)> + 'a;

/// The CPU's side of a run without an end.
#[derive(Clone, Copy)]
pub struct Beside<'a> {
    pub cpu: &'a Cpu<'a>,
    /// Every legal move may come in, and not only those the user named.
    pub every_move: bool,
}

/// What a run without an end uses besides.
pub struct Long<'a, T, S> {
    pub beside: Beside<'a>,
    /// A leaf as the net's input, rows and columns exchanged.
    pub mirror: &'a (dyn Fn(Leaf<'_, '_>) -> T + Sync),
    /// Another net for the cutoffs. `load` is asked once, when that part of
    /// the run starts, if it is not here yet.
    pub second: &'a mut Option<Slots<S>>,
    pub load: &'a dyn Fn() -> Option<Slots<S>>,
}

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
    /// Moves of the field that get as many worlds as the move with the most,
    /// whatever they seem worth.
    pub matched: &'a [Action],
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
    /// Worlds in it, and a mark of which. Waves may come in out of order.
    held: u64,
    mark: u64,
}

impl Block {
    fn add(&mut self, other: &Block) {
        self.held += other.held;
        self.mark ^= other.mark;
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
    /// Worlds held or under way: `0..n`.
    n: u64,
    blocks: Vec<Block>,
    /// Worlds held, and how many of the first blocks have all of theirs.
    held: u64,
    full: usize,
    /// What the blocks said of the move, and of another's lead over it, when
    /// they were last read, by quantity. After an hour there are hundreds of
    /// thousands of blocks, and most stay as they are from one choice to the
    /// next.
    alone: [Cell<Option<Read>>; 2],
    behind: [Cell<Option<Read>>; 2],
}

/// A reading of an arm's blocks: under which weights, against which move, and
/// how many worlds the arm held then.
#[derive(Clone, Copy)]
struct Read {
    k: usize,
    other: Option<usize>,
    held: u64,
    said: Option<Sight>,
}

impl Read {
    fn again(of: &Cell<Option<Self>>, k: usize, other: Option<usize>, held: u64) -> Option<Option<Sight>> {
        of.get().filter(|r| (r.k, r.other, r.held) == (k, other, held)).map(|r| r.said)
    }
}

/// One way of judging, and every move's worlds under it.
struct Layer {
    way: Way,
    arms: Vec<Arm>,
    /// How far what it adds lies apart between two moves of an even game
    /// (standard deviation): the start figure, and as learnt here.
    start: f64,
    size: f64,
    /// Its usual standard deviation in one world, by quantity.
    typical: [f64; 2],
    /// Seconds its lines took off the card, the rows the card judged, and the
    /// rollouts they bought.
    spent: f64,
    rows: u64,
    rollouts: u64,
}

impl Layer {
    fn new(way: Way, moves: usize, start: f64, typical: [f64; 2]) -> Self {
        Self { way, arms: vec![Arm::default(); moves], start, size: start, typical, spent: 0., rows: 0, rollouts: 0 }
    }

    /// Adds one move's value in one world.
    fn put(&mut self, a: usize, world: u64, w: &[f64; 2], y: &[f64; 2]) {
        let (at, arm) = (BLOCKS.of(world), &mut self.arms[a]);
        if arm.blocks.len() <= at {
            arm.blocks.resize(at + 1, Block::default());
        }
        arm.blocks[at].add(&Block { w: *w, y: w.map(|w| y.map(|y| w * y)), held: 1, mark: mix(world + 1) });
        arm.held += 1;
        while arm.blocks.get(arm.full).is_some_and(|b| b.held == BLOCKS.size(arm.full)) {
            arm.full += 1;
        }
        self.rollouts += 1;
    }

    /// What it says of `a`, or of its lead over `other` in the worlds both
    /// hold, under the weights `k`. The error is taken between blocks, so it
    /// covers the weights and the controls too. A block the two hold unequal
    /// parts of is left out until the later one is there.
    fn sees(&self, k: usize, a: usize, other: Option<usize>, quantity: usize) -> Option<Sight> {
        let arm = &self.arms[a];
        let Some(o) = other else {
            return Read::again(&arm.alone[quantity], k, None, arm.held).unwrap_or_else(|| {
                let said = self.reads(k, a, None, quantity);
                arm.alone[quantity].set(Some(Read { k, other: None, held: arm.held, said }));
                said
            });
        };
        let rival = &self.arms[o];
        Read::again(&rival.behind[quantity], k, Some(a), rival.held).unwrap_or_else(|| {
            let said = self.reads(k, a, other, quantity);
            // Only what can change no more: the rival's blocks lie within the
            // full ones of `a`.
            if arm.full >= rival.blocks.len() {
                rival.behind[quantity].set(Some(Read { k, other: Some(a), held: rival.held, said }));
            }
            said
        })
    }

    fn reads(&self, k: usize, a: usize, other: Option<usize>, quantity: usize) -> Option<Sight> {
        let mine = &self.arms[a].blocks;
        let blocks: Vec<(f64, f64, u64)> = match other {
            None => mine.iter().map(|x| (x.w[k], x.y[k][quantity], x.held)).filter(|b| b.2 > 0).collect(),
            Some(o) => mine.iter().zip(&self.arms[o].blocks).filter(|(x, y)| x.held > 0 && (x.held, x.mark) == (y.held, y.mark))
                .map(|(x, y)| (x.w[k], x.y[k][quantity] - y.y[k][quantity], x.held)).collect(),
        };
        let worlds = blocks.iter().map(|b| b.2).sum();
        let (of, each) = between_blocks(&blocks, worlds, self.typical[quantity].powi(2))?;
        Some(Sight { of, each, worlds })
    }
}

/// What the worlds of one way say: the mean and its noise, the variance in
/// one world, and how many worlds.
#[derive(Clone, Copy, Debug)]
struct Sight {
    of: Estimate,
    each: f64,
    worlds: u64,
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

/// A weighted mean from sums (weight, value, worlds) over blocks of `worlds`
/// worlds together, its error taken between blocks and steadied by a `typical`
/// variance per world while blocks are few; and the variance per world.
fn between_blocks(blocks: &[(f64, f64, u64)], worlds: u64, typical: f64) -> Option<(Estimate, f64)> {
    let (w, y) = blocks.iter().fold((0., 0.), |(w, y), b| (w + b.0, y + b.1));
    if w <= 0. {
        return None;
    }
    let mean = y / w;
    let m = blocks.len() as f64;
    let mut per_world = typical;
    if m > 1. {
        // Each block says how far one world strays, a large one no better.
        let strays: f64 = blocks.iter().map(|&(bw, by, n)| (by - bw * mean).powi(2) / n as f64).sum();
        let measured = strays / (m - 1.) * (worlds as f64 / w).powi(2);
        per_world = ((m - 1.) * measured + TYPICAL_BLOCKS * typical) / (m - 1. + TYPICAL_BLOCKS);
    }
    Some((Estimate { mean, var: per_world / worlds as f64 }, per_world))
}

/// What the CPU says of a move: its value and that value's error, and the
/// error of its gap to the CPU's leader.
#[derive(Clone, Copy)]
struct Prior {
    value: [f64; 2],
    se: [f64; 2],
    gap_se: [f64; 2],
    /// From worlds, and not from its equity alone.
    valued: bool,
}

impl Prior {
    fn of(line: &Line, now: f64, bag: usize) -> Self {
        let known = |x: f64, or: f64| if x.is_finite() { x } else { or };
        if line.worlds == 0 {
            // Not even the opening reached it: the native value of its static
            // equity, as uncertain as that is.
            let spread = now + f64::from(line.equity);
            let value = [match_expectation::value(spread, bag, 1, false), spread];
            return Self { value, se: [0.1, 25.], gap_se: [0.05, 12.], valued: false };
        }
        let gap_se = known(line.gap_se, line.win_se);
        Self {
            value: [line.win, known(line.spread, now + f64::from(line.equity))],
            se: [known(line.win_se, 0.1), known(line.spread_se, 25.)],
            // The opening pairs match points only.
            gap_se: [known(gap_se, 0.05), known(line.spread_se, 12.)],
            valued: true,
        }
    }
}

/// A move's place: its gap to the leader (positive: behind) with its error,
/// the part of that error which is sampling noise, the gap's variance in one
/// plain world, and the net's share in it.
#[derive(Clone, Copy)]
struct Standing {
    arm: usize,
    gap: Estimate,
    noise: f64,
    per_world: f64,
    share: f64,
}

impl Standing {
    /// Too far behind to be best, whatever the judges have wrong.
    fn out(&self) -> bool {
        self.gap.mean > 3. * self.gap.var.sqrt()
    }
}

/// The accumulated search: every world so far, and the decisions that rest on
/// nothing but them.
struct Table {
    prior: Vec<Prior>,
    /// The ways of judging, the plain one first.
    layers: Vec<Layer>,
    /// Exact weight sums over the distinct worlds dealt, for their effective
    /// number.
    seen: u64,
    exact: [f64; 2],
    /// Tempered and exact weights are the same.
    untempered: bool,
    lead: usize,
    /// Moves that go as far as any other (`Settings::matched`).
    matched: Vec<usize>,
    /// Worlds the open moves are going to.
    top: u64,
    /// Rollouts done.
    work: u64,
    spread_known: bool,
    /// How far the net's gaps are from the truth in an even game, all that
    /// other ways could show included, in match points.
    doubt: f64,
    /// The CPU is a second judge by now, and other ways add to the net's word.
    endless: bool,
    sizes: endless::Sizes,
    bag: usize,
    /// How large errors are beside an even game's, by the leader's chances.
    scale: f64,
}

/// One wave: these moves, on worlds `from..from + worlds`.
#[derive(Debug, PartialEq, Eq)]
struct Job {
    arms: Vec<usize>,
    from: u64,
    worlds: u64,
}

impl Table {
    fn new(prior: Vec<Prior>, untempered: bool, bag: usize) -> Self {
        let share = net_share(bag);
        let layers = vec![Layer::new(Way::Plain, prior.len(), 0., TYPICAL_SD)];
        Self {
            prior, layers, seen: 0, exact: [0.; 2], untempered, lead: 0, matched: Vec::new(), top: 0, work: 0, spread_known: true,
            doubt: analysis::doubt(bag, 0.5) * ((1. - share) / share).sqrt(), endless: false, sizes: endless::Sizes::default(),
            bag, scale: 1.,
        }
    }

    fn plain(&self) -> &[Arm] {
        &self.layers[0].arms
    }

    /// The CPU's word on move `a`, which may be the next new one.
    fn hear(&mut self, a: usize, word: Prior) {
        if a == self.prior.len() {
            self.prior.push(word);
            self.layers.iter_mut().for_each(|l| l.arms.push(Arm::default()));
        } else {
            self.prior[a] = word;
        }
    }

    /// Which weights the estimates read.
    fn weighting(&self) -> usize {
        usize::from(self.untempered || self.exact[0] * self.exact[0] >= EXACT_ESS * self.exact[1])
    }

    /// A finished wave of one way: `rows` world by world in the job's move
    /// order, and each world's tempered and exact weight.
    fn add(&mut self, layer: usize, job: &Job, rows: &[[f64; 2]], weights: &[[f64; 2]]) {
        let width = job.arms.len();
        assert_eq!((rows.len(), weights.len() as u64), (width * weights.len(), job.worlds));
        for (i, (row, w)) in rows.chunks_exact(width).zip(weights).enumerate() {
            let world = job.from + i as u64;
            if layer == 0 && world == self.seen {
                self.seen += 1;
                self.exact[0] += w[1];
                self.exact[1] += w[1] * w[1];
            }
            for (&a, y) in job.arms.iter().zip(row) {
                self.spread_known &= y[SPREAD].is_finite();
                self.layers[layer].put(a, world, w, y);
            }
        }
        self.work += rows.len() as u64;
    }

    fn net(&self, a: usize, other: Option<usize>, quantity: usize) -> Option<Sight> {
        self.layers[0].sees(self.weighting(), a, other, quantity)
    }

    /// How far `a` trails `lead`, all evidence together.
    fn gap(&self, lead: usize, a: usize, quantity: usize) -> Standing {
        let (l, x) = (&self.prior[lead], &self.prior[a]);
        let mean = l.value[quantity] - x.value[quantity];
        let var = l.gap_se[quantity].powi(2) + x.gap_se[quantity].powi(2);
        let net = self.net(lead, Some(a), quantity);
        let per_world = net.map_or(TYPICAL_SD[quantity].powi(2), |n| n.each);
        if self.endless && quantity == MP {
            return Standing { arm: a, per_world, ..self.both(net, lead, Some(a), Estimate { mean, var }, 1.) };
        }
        let mut gap = blend(net.map(|n| n.of), Estimate { mean, var: var + MODEL_GAP[quantity].powi(2) });
        if self.endless {
            gap.mean += self.further_spread(lead, Some(a));
        }
        Standing { arm: a, gap, noise: gap.var, per_world, share: 1. }
    }

    /// Both judges' word on a gap, or on a value with `times` a gap's
    /// distances. The net's is its plain worlds and what every other way adds,
    /// each shrunk by its noise; what a way has yet to say stays in the error.
    fn both(&self, net: Option<Sight>, a: usize, other: Option<usize>, cpu: Estimate, times: f64) -> Standing {
        let scale = times * self.scale;
        let alone = |cpu: Estimate| Standing { arm: a, gap: cpu, noise: 0., per_world: 0., share: 0. };
        let Some(net) = net else { return alone(cpu) };
        let (mut mean, mut noise) = (net.of.mean, net.of.var);
        let mut open = self.sizes.rest(&self.layers, self.doubt) * scale * scale;
        for l in &self.layers[1..] {
            let size = (l.size * scale).powi(2);
            let Some(seen) = l.sees(self.weighting(), a, other, MP) else {
                open += size;
                continue;
            };
            let k = size / (size + seen.of.var);
            mean += k * seen.of.mean;
            noise += k * k * seen.of.var;
            open += (1. - k) * size - k * k * seen.of.var;
        }
        let whole = noise + open.max(0.);
        // What the net has settled eases the limit on the CPU's word.
        let cpu = Estimate { var: cpu.var.max(open / MOST_CPU), ..cpu };
        let share = cpu.var / (whole + cpu.var);
        Standing {
            arm: a,
            gap: Estimate { mean: share * mean + (1. - share) * cpu.mean, var: whole * share },
            noise: share * share * noise, per_world: net.each, share,
        }
    }

    /// What the other ways add to a spread, or to a gap in it.
    fn further_spread(&self, a: usize, other: Option<usize>) -> f64 {
        const SIZE: f64 = 4.;
        self.layers[1..].iter().filter_map(|l| l.sees(self.weighting(), a, other, SPREAD))
            .map(|s| s.of.mean * SIZE / (SIZE + s.of.var)).sum()
    }

    /// A move's own value.
    fn level(&self, a: usize, quantity: usize) -> Estimate {
        let p = &self.prior[a];
        let (mean, var) = (p.value[quantity], p.se[quantity].powi(2));
        let net = self.net(a, None, quantity);
        // Moves share more of a judge's error than they differ by.
        if self.endless && quantity == MP {
            return self.both(net, a, None, Estimate { mean, var }, 2.).gap;
        }
        let mut e = blend(net.map(|n| n.of), Estimate { mean, var: var + MODEL_LEVEL[quantity].powi(2) });
        if self.endless {
            e.mean += self.further_spread(a, None);
        }
        e
    }

    /// What a gap's error has to count besides noise before other ways are
    /// asked: all they could show. `times` as above.
    fn unseen(&self, times: f64) -> f64 {
        if self.endless { 0. } else { (times * self.doubt * self.scale).powi(2) }
    }

    /// Every move, best first, against the leader. The leader keeps its place
    /// until a rival is ahead by one standard error or [`KEEP_PLACE`].
    fn standings(&mut self) -> Vec<Standing> {
        let win = self.net(self.lead, None, MP).map_or(self.prior[self.lead].value[MP], |n| n.of.mean);
        self.scale = analysis::doubt(self.bag, win.clamp(0., 1.)) / analysis::doubt(self.bag, 0.5);
        // Pairs share different worlds, so three moves can each lead the
        // next: a few steps settle it or leave it to more worlds.
        let mut steps = 0;
        let mut rows = loop {
            let mut rows: Vec<_> = (0..self.prior.len()).filter(|&a| a != self.lead).map(|a| self.gap(self.lead, a, MP)).collect();
            rows.sort_by(|a, b| a.gap.mean.total_cmp(&b.gap.mean).then(a.arm.cmp(&b.arm)));
            match rows.iter().find(|s| !self.endless || self.prior[s.arm].valued || self.plain()[s.arm].n > 0) {
                Some(best) if steps < 4 && -best.gap.mean > best.gap.var.sqrt().min(KEEP_PLACE) => self.lead = best.arm,
                _ => break rows,
            }
            steps += 1;
        };
        rows.insert(0, Standing { arm: self.lead, gap: Estimate { mean: 0., var: 0. }, noise: 0., per_world: 0., share: 1. });
        rows
    }

    /// Whether every move that could still be best is known to within `noise`
    /// match points, or an eighth of its gap.
    fn settled(order: &[Standing], noise: f64) -> bool {
        order[1..].iter().all(|s| s.out() || s.noise.sqrt() <= noise.max(s.gap.mean / 8.))
    }

    /// The next wave, of about `size` rollouts, for these standings. `limit`
    /// caps a move's worlds; the leader has fewer, so there always is one.
    fn next(&mut self, order: &[Standing], size: usize, multipv: usize, limit: u64) -> Job {
        let matched = self.matched.clone();
        let open = |rank: usize, s: &Standing| rank < 2 || s.gap.mean <= 2. * s.noise.sqrt() || matched.contains(&s.arm);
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
                .map(|(rank, s)| (s.arm, self.plain()[s.arm].n, target(rank, s)))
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
            let worlds = (here.iter().map(|b| b.2).min().expect("a move behind its target").min(next) - from)
                .min(size.div_ceil(here.len()) as u64);
            for b in &here {
                self.layers[0].arms[b.0].n = from + worlds;
            }
            return Job { worlds, arms: here.into_iter().map(|b| b.0).collect(), from };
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

    /// World `world` of the stream of worlds `stream`. All streams read the
    /// opponent's rack from the same leaves, whose weights are known then.
    fn world(&self, view: &View, salt: u64, stream: u64, world: u64, share: usize) -> World {
        let leave = self.leave(view, salt, world);
        let mut rng = Rng::new(mix(salt.rotate_left(23) ^ stream ^ world.wrapping_mul(0x9e3779b97f4a7c15)));
        let rest = (self.weigher.is_some() && self.refill)
            .then(|| single::minus(&view.unseen, &leave.leave).expect("a leave from the unseen tiles"));
        let deals = (0..share).map(|_| {
            let rack = match (&rest, self.weigher, self.draw) {
                (Some(rest), ..) => single::plus(&leave.leave, &single::draw(rest, view.opponent_rack_size - count(&leave.leave), &mut rng)),
                (None, Some(_), _) => leave.rack,
                (None, None, Some(draw)) => draw(&mut rng).rack,
                (None, None, None) => single::draw(&view.unseen, view.opponent_rack_size, &mut rng),
            };
            (rack, draw_bag(&view.unseen, &rack, &mut rng).own_ends(), rng.next())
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

/// What a wave found, world by world in the move order: each rollout's
/// [match points, spread] for the root mover, and each world's log weight.
struct Played {
    values: Vec<[f64; 2]>,
    log_w: Vec<f64>,
}

fn pipe<T, S: Scorer<T>>(slots: &mut Slots<S>, valuation: Valuation) -> InFlight<'_, T> {
    InFlight {
        paired_stopping: false,
        scorer: &mut slots.scorer,
        busy: &mut slots.busy,
        event_wait: slots.event_wait,
        origin: Instant::now(),
        trace: None,
        valuation,
        error: None,
        snis: None,
    }
}

fn mover_mp(p: &f32) -> f64 {
    f64::from(*p)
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
    /// Play `arms` on worlds `from..from + worlds`. `None` when `until` came
    /// first.
    fn play<T: Clone + Send, S: Scorer<T>>(
        &self,
        arms: &[Candidate],
        from: u64,
        worlds: u64,
        until: Instant,
        slots: &mut Slots<S>,
        encode: &(impl Fn(Leaf<'_, '_>) -> T + Sync),
    ) -> Result<Option<Played>, String> {
        let (n, width) = (worlds as usize, arms.len());
        let share = self.control.map_or(1, |c| c.share);
        let dealt: Vec<World> = (0..worlds).map(|w| self.deals.world(self.view, self.salt, 0, from + w, share)).collect();
        // The net's deals first, then the control's others, world by world.
        let mut all: Vec<_> = dealt.iter().map(|w| w.deals[0]).collect();
        all.extend(dealt.iter().flat_map(|w| &w.deals[1..]));
        let leaves: Vec<TracedLeave> = dealt.iter().map(|w| w.leave).collect();
        let nets = &all[..n];
        // The cutoff spread is on the leaf and not in the net's answer.
        let spreads: Vec<AtomicU32> = (0..n * width).map(|_| AtomicU32::new(f32::NAN.to_bits())).collect();
        let numbers: HashMap<u64, usize> = nets.iter().enumerate().map(|(i, d)| (d.2, i)).collect();
        let observer = |leaf: Leaf<'_, '_>, arm: &Candidate, plies: usize, stream: u64| {
            if let (Some(world), Some(a)) = (numbers.get(&stream), arms.iter().position(|a| a.action == arm.action)) {
                // The root mover played the last move of an odd line.
                let spread = if plies % 2 == 1 { leaf.native_spread } else { -leaf.native_spread };
                spreads[world * width + a].store(spread.to_bits(), Relaxed);
            }
        };
        let observer: &Observe<'_> = &observer;
        let exchanges = slots.root_exchanges;
        let mut pipe = pipe(slots, self.settings.valuation);
        let timing = PipelineTiming::default();
        if self.settings.reply.k == 1 {
            return self.play_static(arms, &all, &leaves, n, until, exchanges, pipe, encode);
        }
        let mut evaluate = |submitted: &mut dyn FnMut()| {
            let mut packets = Packets::default();
            let mut spent = 0;
            let mut score = |part, rows: &[T]| packets.score(
                part, &mut pipe, rows, self.settings.batch, 2, until, &mut spent, u64::MAX, &timing, &mut *submitted,
            );
            reply::schedule(
                self.kwg, self.klv, self.view, arms, nets, [0; 27], self.settings.depth, self.settings.reply, Some(&timing),
                exchanges, self.settings.valuation, self.workers, until, Some(observer), encode, true, &mut score, &mover_mp,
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
            let spread = match row {
                Outcome::Settled(s) => f64::from(*s),
                _ => f64::from(f32::from_bits(spreads[j].load(Relaxed))),
            };
            let mut mp = row.root_mp(&mover_mp);
            if let (Some(c), Some(prices)) = (self.control, &prices) {
                mp += c.corrects(prices, j, n, width);
            }
            [mp, spread]
        }).collect();
        Ok(Some(Played { values, log_w }))
    }
}

impl Rollouts<'_, '_> {
    /// The same where all replies are static, as they are at 8 to 14 tiles.
    /// There a line stops at the empty bag, and the curve has a say in what
    /// it is worth, as in a game turn.
    #[allow(clippy::too_many_arguments)]
    fn play_static<T: Clone + Send>(
        &self,
        arms: &[Candidate],
        all: &[(Rack, DrawBag, u64)],
        leaves: &[TracedLeave],
        n: usize,
        until: Instant,
        exchanges: [u16; 2],
        pipe: InFlight<'_, T>,
        encode: &(impl Fn(Leaf<'_, '_>) -> T + Sync),
    ) -> Result<Option<Played>, String> {
        let stop = AtomicBool::new(false);
        let bag = count(&self.view.unseen) - self.view.opponent_rack_size;
        let lines = Lines {
            kwg: self.kwg, klv: self.klv, view: self.view, exchanges, first: 1, later: 1, depth: self.settings.depth,
            encode, mirror: encode, two_nets: false, both: bag < 15, workers: self.workers, stop: &stop, until,
        };
        let (pipe, failed) = (RefCell::new(pipe), RefCell::new(None));
        let evaluate = |submitted: &mut dyn FnMut()| {
            let submitted = RefCell::new(submitted);
            let ask = |_: bool, rows: Vec<T>| {
                let scored = Packets::default().score(
                    Part::All, &mut pipe.borrow_mut(), &rows, self.settings.batch, 2, until, &mut 0, u64::MAX, &PipelineTiming::default(),
                    &mut **submitted.borrow_mut(),
                );
                scored.unwrap_or_else(|why| {
                    failed.replace(Some(why));
                    None
                })
            };
            let played = lines.play(&ask, Way::Plain, arms, &all[..n])?;
            failed.take().map_or(Ok(played), Err)
        };
        let compute = || match self.control {
            Some(c) => {
                let pool = control::pool(self.workers.current_num_threads());
                price_during_scoring(pool, evaluate, || control::prices(self.kwg, self.klv, self.view, arms, all, pool, until, c.stage))
                    .map(|(rows, prices)| rows.zip(prices.map(Some)))
            }
            None => evaluate(&mut || {}).map(|rows| rows.map(|r| (r, None))),
        };
        let (played, log_w) = match self.deals.weigher {
            Some(weigher) => weigher.overlap(leaves, Some(until), compute),
            None => (compute(), Some(vec![0.; n])),
        };
        let (Some((mut lessons, prices)), Some(log_w)) = (played?, log_w) else { return Ok(None) };
        let mut values = lessons.pop().expect("the plain way's values").1;
        if let (Some(c), Some(prices)) = (self.control, &prices) {
            for (j, value) in values.iter_mut().enumerate() {
                value[MP] += c.corrects(prices, j, n, arms.len());
            }
        }
        Ok(Some(Played { values, log_w }))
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

/// What a run knows of the moves, and how it shows it.
struct Known<'a> {
    table: Table,
    settings: &'a Settings<'a>,
    /// What the CPU last said of every move, in the table's order.
    lines: Vec<Line>,
    field: Vec<Candidate>,
    at: HashMap<Action, usize>,
    /// The CPU's table in a run without an end.
    cpu: Option<Arc<Report>>,
    rack: Rack,
    /// The spread now.
    now: f64,
    impossible: bool,
}

impl Known<'_> {
    /// Takes in what the CPU says of a move, new or not, and returns its
    /// place.
    fn hear(&mut self, line: Line) -> usize {
        let a = *self.at.entry(line.action).or_insert(self.lines.len());
        self.table.hear(a, Prior::of(&line, self.now, self.table.bag));
        if a == self.lines.len() {
            self.field.push(Candidate { action: line.action, score: line.score, prior: line.equity, samples: 0, mean: 0. });
            self.lines.push(line);
        } else {
            self.lines[a] = line;
        }
        a
    }

    fn report(&mut self, stop: Option<&'static str>) -> Report {
        let table = &mut self.table;
        let order = table.standings();
        let lead = [MP, SPREAD].map(|q| table.level(order[0].arm, q));
        let lines: Vec<Line> = order.iter().enumerate().filter_map(|(rank, s)| {
            let line = &self.lines[s.arm];
            let net: u64 = table.layers.iter().map(|l| l.arms[s.arm].held).sum();
            let worlds = if table.endless || net == 0 { net + line.worlds } else { net };
            // Known by its equity alone, and there only to be looked at.
            if worlds == 0 && s.arm >= self.settings.opening.lines.len() {
                return None;
            }
            let level = [MP, SPREAD].map(|q| table.level(s.arm, q));
            // Every value is the leader's less the paired gap, so the order
            // and the values agree and share the leader's own error.
            let spread = if !table.spread_known { f64::NAN }
                else if rank == 0 { lead[SPREAD].mean }
                else { lead[SPREAD].mean - table.gap(order[0].arm, s.arm, SPREAD).gap.mean };
            Some(Line {
                worlds,
                win: (lead[MP].mean - s.gap.mean).clamp(0., 1.),
                win_se: (level[MP].var + table.unseen(2.)).sqrt(),
                gap_se: if rank == 0 { 0. } else { (s.gap.var + table.unseen(1.)).sqrt() },
                spread,
                spread_se: if table.spread_known { level[SPREAD].var.sqrt() } else { f64::NAN },
                plies: Vec::new(),
                pv: Vec::new(),
                ..line.clone()
            })
        }).collect();
        // The ways the leader has been judged, and the longest line.
        let ways: Vec<Way> = table.layers.iter().filter(|l| l.arms[order[0].arm].held > 0).map(|l| l.way).collect();
        let plies = ways.iter().map(|w| if let Way::Longer(to) = w { *to } else { 0 }).fold(self.settings.depth, usize::max);
        let (cpu, opening) = (self.cpu.as_deref(), self.settings.opening);
        // Whichever judge has gone further.
        let mut reach = Reach { moves: lines.iter().filter(|l| l.worlds > 0).count(), plies, ..cpu.map_or_else(Reach::default, |c| c.reach) };
        reach.plies = plies.max(cpu.map_or(0, |c| c.reach.plies));
        let first = self.settings.reply.k;
        for (replies, deals) in ways.iter().map(|w| w.tries()).chain([(if first > 1 { first } else { 0 }, 0)]) {
            (reach.replies, reach.deals) = (reach.replies.max(replies), reach.deals.max(deals));
        }
        Report {
            phase: Phase::Midgame, level: if table.endless { ways.len().max(2) } else { 1 }, plies,
            node_cap: cpu.map_or(0, |c| c.node_cap), reach, lines,
            work: opening.work + table.work + cpu.map_or(0, |c| c.work), nodes: 0, elapsed: self.settings.start.elapsed(), done: false,
            complete_field: cpu.unwrap_or(opening).complete_field, stop, rack_approximate: false,
            belief_impossible: self.impossible, summary: None,
        }
    }

    /// Why the run ends now, if it does.
    fn over(&self, limits: &Limits, order: &[Standing]) -> Option<&'static str> {
        let held = self.table.plain()[order[0].arm].n;
        if limits.stop.load(Relaxed) {
            Some("stop")
        } else if limits.until.is_some_and(|u| Instant::now() >= u) {
            Some("movetime")
        } else if limits.leader_worlds.is_some_and(|n| held >= n.max(1)) {
            Some("worlds")
        } else if held >= 256 && limits.threshold_z.is_some_and(|z| order[1..].iter().all(|s| s.gap.mean > z * s.noise.sqrt())) {
            Some("threshold")
        } else {
            None
        }
    }
}

/// Search until `limits` end it, calling `report` after every wave, and
/// return the final report with its reason. With `leader_worlds` and no time
/// limit the result is the same on any machine and number of threads: such a
/// run never goes on to the part without an end. A stop is seen between waves
/// here, and at the next step there; an error is a scorer's, and ends the
/// search.
#[allow(clippy::too_many_arguments)]
pub fn analyze<T: Clone + Send, S: Scorer<T>>(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    settings: &Settings,
    deals: &Deals,
    limits: &Limits,
    workers: &rayon::ThreadPool,
    slots: &mut Slots<S>,
    encode: impl Fn(Leaf<'_, '_>) -> T + Sync,
    long: Option<Long<'_, T, S>>,
    mut report: impl FnMut(&Report),
) -> Result<Report, String> {
    let bag = count(&view.unseen) - view.opponent_rack_size;
    if settings.opening.lines.is_empty() || settings.batch == 0 || bag == 0 {
        return Err("an analysis needs moves, a device batch and tiles in the bag".into());
    }
    let salt = mix(settings.seed ^ 0x6e65_745f_616e_7974);
    let gamma = tempering(view, deals, salt, workers);
    let mut known = Known {
        table: Table::new(Vec::new(), gamma == 1., bag), settings, lines: Vec::new(), field: Vec::new(), at: HashMap::new(), cpu: None,
        rack: view.rack, now: f64::from(view.scores[0] - view.scores[1]),
        impossible: deals.weigher.is_some_and(|w| w.likelihood.impossible()),
    };
    for l in &settings.opening.lines {
        known.hear(l.clone());
    }
    known.table.matched = settings.matched.iter().filter_map(|m| known.at.get(m).copied()).collect();
    let rollouts = Rollouts { kwg, klv, view, settings, deals, control: Control::of(bag, settings.depth, settings.reply), salt, workers };
    let whole = if settings.reply.k > 1 { SEARCHED_WAVE } else { GREEDY_WAVE };
    let fixed = limits.leader_worlds.is_some() && limits.until.is_none();
    // The last wave's rollouts and time, to size the next. The first, of
    // unknown speed, is small where few threads play it.
    let mut last: Option<(usize, f64)> = None;
    let mut size = if fixed { whole } else { whole.min(64 * workers.current_num_threads()) };
    loop {
        let order = known.table.standings();
        if let stop @ Some(_) = known.over(limits, &order) {
            return Ok(known.report(stop));
        }
        let enough = limits.until.is_none_or(|u| u.saturating_duration_since(settings.start) >= LONG && u.saturating_duration_since(Instant::now()) >= LEFT);
        let quiet = known.table.plain()[order[0].arm].n >= KNOWN && Table::settled(&order, QUIET) || settings.start.elapsed() >= LONG;
        if long.is_some() && quiet && enough && limits.leader_worlds.is_none() {
            break;
        }
        let left = limits.until.map(|u| u.saturating_duration_since(Instant::now()).as_secs_f64() * 0.9);
        let mut wave = size;
        if !fixed && let Some(last) = last {
            let Some(next) = wave_size(whole, size, last, left) else { return Ok(known.report(Some("movetime"))) };
            (size, wave) = next;
        }
        let job = known.table.next(&order, wave, settings.multipv, limits.leader_worlds.unwrap_or(u64::MAX).max(1));
        let arms: Vec<Candidate> = job.arms.iter().map(|&a| known.field[a].clone()).collect();
        let began = Instant::now();
        let until = limits.until.map_or(began + WAVE_LIMIT, |u| u.min(began + WAVE_LIMIT));
        let Some(played) = rollouts.play(&arms, job.from, job.worlds, until, slots, &encode)? else {
            if began.elapsed() >= WAVE_LIMIT {
                return Err(format!("the device did not finish a wave in {} seconds", WAVE_LIMIT.as_secs()));
            }
            // Cut by the time limit: the last table is the answer.
            return Ok(known.report(Some("movetime")));
        };
        let seconds = began.elapsed().as_secs_f64().max(1e-6);
        last = Some((played.values.len(), seconds));
        let weights: Vec<[f64; 2]> = played.log_w.iter().map(|&w| [weight(w, gamma), weight(w, 1.)]).collect();
        known.table.add(0, &job, &played.values, &weights);
        known.table.layers[0].spent += seconds;
        report(&known.report(None));
    }
    endless::run(&rollouts, known, limits, gamma, slots, &encode, long.expect("asked above"), &mut report)
}

mod endless;
#[cfg(test)]
mod tests;
