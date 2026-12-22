//! The analysis with tiles in the bag: levels of worlds, each kept and
//! added to, and one estimate of every move from all of them.
use super::{
    Limits, Line, Phase, Report, Rule, Settings, Wake, Watch,
    evidence::{Estimate, RUNGS, Seen, combine, moments, read_error, urgency},
    leave_of, mix,
    playout::{self, Afterboard, Outcome, Until},
    schedule,
};
use crate::{
    Rack,
    belief::snis::TracedLeave,
    klv::Klv,
    movegen::{Kwg, Prepared, words::CommonReplies},
    player::{
        Candidate, Rng, View, count, draw_bag,
        plystats::{ArmStats, Summary},
        shortlist,
    },
};
use std::{
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};

/// Every move gets this many first-level worlds before any is judged.
pub const SCOUT: u64 = 16;
/// The field a long run grows to, in steps.
const WIDER: [usize; 2] = [256, 1024];
/// Worlds a level keeps for one move. A level's sampling error is far below
/// its own bias by then, and what a run holds stays bounded: at the last
/// level this is days of work.
const MOST: u64 = 1 << 17;
/// First-level worlds are cheap and sooner enough.
const MOST_SHALLOW: u64 = 1 << 16;
/// Worlds a move keeps when there is one level only.
const MOST_ALONE: u64 = 1 << 18;
/// First-level worlds a weighted rack read rests on before a deeper level
/// may start and freeze it.
const READ: u64 = 1 << 11;
/// Where a level started after the freeze numbers its worlds: past any
/// freeze boundary.
const FROZEN_WORLDS: u64 = 1 << 62;
/// Work in one wave for one move, in static moves: about a second on one
/// thread, shared by all of them.
const WAVE_COST: f64 = 24_000.;

/// World weights by world index under the tempering in force, and each
/// world's leave, once a weighted rack read is in use.
#[derive(Default)]
struct Book {
    worlds: crate::belief::snis::WorldBook,
    /// Weights in force by world, empty while every weight is one.
    weights: Vec<f64>,
    /// Added to a world's number when the sampler draws it. A level that
    /// starts after the freeze numbers its worlds past the freeze boundary,
    /// so every one of them draws from the frozen particles and no new
    /// leave is scored; a world redone after an interruption still draws
    /// exactly as it first did.
    offset: u64,
    /// Which leave each world holds, as an index in order of first sight.
    leaf: Vec<u32>,
    leaves: std::collections::HashMap<Rack, u32>,
    /// Worlds drawn before the freeze, and different leaves among them.
    scored: Option<(usize, usize)>,
}

impl Book {
    /// A level's book. A level after the freeze continues the frozen
    /// posterior: the same particles and gamma, every world drawn from them.
    fn new(weigher: Option<&crate::belief::snis::Weigher<'_>>) -> Self {
        let frozen = weigher.is_some_and(|w| w.frozen.get().is_some());
        Self {
            worlds: weigher.map_or_else(Default::default, |w| w.book()),
            offset: if frozen { FROZEN_WORLDS } else { 0 },
            ..Self::default()
        }
    }

    fn add(&mut self, worlds: &[TracedLeave], log_w: &[f64]) {
        self.worlds.record(worlds, log_w);
        self.worlds.settle();
        for w in worlds {
            let next = self.leaves.len() as u32;
            self.leaf.push(*self.leaves.entry(w.leave).or_insert(next));
        }
        // A frozen book keeps its weights even when every one is one: the
        // error of the read needs to know its worlds reuse the particles.
        self.weights = if self.worlds.unit() && !self.worlds.frozen() {
            Vec::new()
        } else {
            (0..self.worlds.len() as u32).map(|i| self.worlds.weight(i)).collect()
        };
    }

    /// Freeze the read once it has scored all the leaves it is allowed to,
    /// or `now`, if there is a posterior to freeze.
    fn freeze(&mut self, weigher: &crate::belief::snis::Weigher<'_>, now: bool) {
        weigher.cap(&mut self.worlds);
        if now && !self.worlds.frozen() && !self.worlds.unit() && !weigher.likelihood.impossible() {
            let mut particles = self.worlds.freeze();
            particles.scored = weigher.likelihood.cached();
            assert!(weigher.frozen.set(particles).is_ok(), "the root's posterior froze twice");
        }
        if self.worlds.frozen() && self.scored.is_none() {
            self.scored = Some((self.worlds.len(), self.leaves.len()));
        }
    }

    fn weights(&self) -> Option<&[f64]> {
        (!self.weights.is_empty()).then_some(self.weights.as_slice())
    }
}

/// One move's results at one level: (match points, spread) per world in
/// world order, and endgame counts.
#[derive(Default, Clone)]
struct Arm {
    values: Vec<(f32, f32)>,
    endgames: u64,
    proved: u64,
}

impl Arm {
    fn n(&self) -> u64 {
        self.values.len() as u64
    }
}

/// One level: its rule and every move's worlds under it. World `w` is a pure
/// function of the seed, the level and `w`, and each move holds worlds
/// `0..n`, so any two moves are paired on their common prefix.
struct Level {
    rule: Rule,
    arms: Vec<Arm>,
    book: Book,
    /// Work done and playouts it bought.
    cost: f64,
    playouts: u64,
    /// The work one playout should take, before any is done.
    guess: f64,
}

impl Level {
    fn cost(&self) -> f64 {
        if self.playouts == 0 { self.guess } else { self.cost / self.playouts as f64 }
    }

    /// Match-point variance of a paired gap in an even game, and how many
    /// worlds that guess counts for against what was seen.
    fn usual(&self) -> (f64, f64) {
        (if matches!(self.rule, Rule::Plies(_)) { 0.05 } else { 0.2 }, 8.)
    }

    /// The sampling noise of a mean seen as `m`, with too few worlds to
    /// trust their own variance steadied by the usual one.
    fn seen(&self, m: super::evidence::Moments, scale: f64) -> Option<Seen> {
        let (var, weight) = self.usual();
        (m.k > 0.).then(|| Seen { mean: m.mean, noise: (weight * var * scale * scale + m.k * m.var) / (weight + m.k) / m.k })
    }
}

/// How far each level's values may be from the next one's, in match points
/// in an even game: what more worlds of that level cannot fix. No panel has
/// measured these. The first is bounded by what is known of six-ply
/// rollouts: the two engines' disagreements settled 0.025, 0.068 and 0.043
/// apart by band with every interval reaching zero, and a perfect pick among
/// the top four would have gained 0.3 points in 100, so it is set
/// low. Each level then plays its replies more than four times as carefully
/// and is taken to halve what is left.
fn drift(bag: usize) -> [f64; RUNGS] {
    let first = match bag {
        31.. => 0.015,
        15..=30 => 0.02,
        8..=14 => 0.025,
        // Endgames played out with static moves, against proved ones.
        _ => return [0.08, 0.03, 0.015, 0.01],
    };
    [first, first / 2., first / 4., first / 4.]
}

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
    /// The part of each gap's error, and of each value's, that comes from
    /// the finite rack read.
    read: Vec<(f64, f64)>,
    scale: f64,
}

struct Run<'a, 'k> {
    kwg: &'k Kwg,
    klv: &'k Klv,
    view: &'a View,
    settings: &'a Settings<'a>,
    bag: usize,
    candidates: Vec<Candidate>,
    /// The candidates are every legal move.
    whole: bool,
    wider: usize,
    prepared: Prepared<'k>,
    after: Vec<Afterboard<'k>>,
    stats: Vec<ArmStats>,
    levels: Vec<Level>,
    drift: Vec<f64>,
    statics: Vec<f64>,
    pool: Vec<u8>,
    /// The opponent's racks by weight, where every one is known.
    racks: Option<crate::belief::late::Sampler>,
    lead: usize,
    work: u64,
    start: Instant,
}

/// A wave of one level: how many worlds each move should hold after it.
struct Plan {
    level: usize,
    targets: Vec<u64>,
}

/// One world as some of the moves played it.
struct Played {
    world: u64,
    theirs: Rack,
    /// How the rack was drawn, from the world's first task, which scored it.
    traced: Option<TracedLeave>,
    out: Vec<(usize, Outcome)>,
}

impl<'a, 'k> Run<'a, 'k> {
    fn new(kwg: &'k Kwg, klv: &'k Klv, view: &'a View, settings: &'a Settings<'a>, candidates: Vec<Candidate>, whole: bool, start: Instant) -> Self {
        let bag = count(&view.unseen) - view.opponent_rack_size;
        let all = drift(bag);
        let (rules, drift) = match settings.plies {
            // SIU's depth counts replies; a rule counts the root move too.
            // Its one level is as far from the truth as every rung together.
            Some(p) => (vec![Rule::Plies(p.max(1) + 1)], vec![all.iter().map(|d| d * d).sum::<f64>().sqrt()]),
            None => (schedule(bag), all.to_vec()),
        };
        let mut run = Self {
            kwg, klv, view, settings, bag,
            candidates: Vec::new(),
            whole,
            wider: 0,
            prepared: Prepared::new(kwg, &view.board),
            after: Vec::new(),
            stats: Vec::new(),
            levels: rules.iter().map(|&rule| Level {
                rule, arms: Vec::new(), book: Book::new(settings.weigher), cost: 0., playouts: 0, guess: guess(rule, bag),
            }).collect(),
            drift,
            statics: Vec::new(),
            pool: playout::tiles(&view.unseen),
            racks: settings.racks.map(|r| r.sampler()),
            lead: 0,
            work: 0,
            start,
        };
        run.admit(candidates);
        // A user's list comes in any order: start from its best static move.
        run.lead = (0..run.statics.len()).rev().max_by(|&a, &b| run.statics[a].total_cmp(&run.statics[b])).expect("a move");
        run
    }

    fn admit(&mut self, more: Vec<Candidate>) {
        self.after.extend(more.iter().map(|c| playout::afterboard(self.kwg, &self.view.board, &self.prepared, c.action)));
        self.candidates.extend(more);
        let n = self.candidates.len();
        self.stats.resize_with(n, ArmStats::default);
        for l in &mut self.levels {
            l.arms.resize_with(n, Arm::default);
        }
        let margin = self.view.scores[0] - self.view.scores[1];
        self.statics = playout::static_values(margin, self.bag, self.candidates.iter().map(|c| c.prior));
    }

    /// Grow the field to its next size. False when it is as wide as it gets.
    fn widen(&mut self) -> bool {
        let have = self.candidates.len();
        if self.whole || !self.settings.widen || !self.settings.moves.is_empty() {
            return false;
        }
        let Some(&width) = WIDER[self.wider..].iter().find(|&&w| w > have) else { return false };
        self.wider = WIDER.iter().position(|&w| w == width).expect("a step") + 1;
        let mut all = shortlist(self.kwg, self.klv, self.view, width + 1);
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
        for (l, out) in self.levels.iter().zip(&mut out) {
            let w = l.book.weights();
            let a = &l.arms[lead].values;
            let m = match other {
                Some(o) => moments(a.iter().zip(&l.arms[o].values).map(|(a, b)| f64::from(a.0) - f64::from(b.0)), w),
                None => moments(a.iter().map(|v| f64::from(v.0)), w),
            };
            *out = l.seen(m, scale);
        }
        out
    }

    /// Every move's gap to `lead`, with what each level showed of it.
    fn gaps(&self, lead: usize, scale: f64) -> (Vec<Estimate>, Vec<[Option<Seen>; RUNGS]>) {
        let drift: Vec<f64> = self.drift.iter().map(|d| d * scale).collect();
        let spread = playout::static_spread(self.bag) * scale;
        (0..self.candidates.len()).map(|a| {
            if a == lead {
                return (Estimate::default(), self.seen(lead, None, scale));
            }
            let seen = self.seen(lead, Some(a), scale);
            (combine(self.statics[lead] - self.statics[a], spread, &seen[..drift.len()], &drift), seen)
        }).unzip()
    }

    /// A move's own value. Rollouts share more of their error between moves
    /// than within one, so its drifts count double.
    fn own(&self, arm: usize) -> Estimate {
        let scale = playout::scale(self.statics[arm]);
        let seen = self.seen(arm, None, 2. * scale);
        let drift: Vec<f64> = self.drift.iter().map(|d| 2. * d * scale).collect();
        combine(self.statics[arm], 0.2, &seen[..drift.len()], &drift)
    }

    fn judge(&mut self) -> Verdict {
        let n = self.candidates.len();
        let valued = |a: usize| self.levels[0].arms[a].n() > 0;
        let own: Vec<Estimate> = (0..n).map(|a| self.own(a)).collect();
        let scale = playout::scale(own[self.lead].mean);
        let mut lead = self.lead;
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
        self.lead = lead;
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            (b == lead).cmp(&(a == lead)).then(valued(b).cmp(&valued(a))).then_with(|| {
                if valued(a) { gaps[a].mean.total_cmp(&gaps[b].mean) } else { std::cmp::Ordering::Equal }
            }).then(a.cmp(&b))
        });
        let first = &self.levels[0];
        let read = match (first.book.scored, first.book.worlds.particle_ess()) {
            (Some((worlds, leaves)), Some(ess)) => {
                let (w, leaf) = (&first.book.weights, &first.book.leaf);
                let repeats = worlds as f64 / leaves as f64;
                let all = first.book.leaves.len();
                let ours = &first.arms[lead].values;
                first.arms.iter().map(|a| (
                    read_error(ours.iter().zip(&a.values).map(|(x, y)| f64::from(x.0) - f64::from(y.0)), w, leaf, all, repeats, ess),
                    read_error(a.values.iter().map(|x| f64::from(x.0)), w, leaf, all, repeats, ess),
                )).collect()
            }
            _ => vec![(0., 0.); n],
        };
        Verdict { lead, order, gaps, seen, own, read, scale }
    }

    /// The most worlds one move keeps at a level.
    fn most(&self, level: usize, limits: &Limits) -> u64 {
        let most = if self.levels.len() == 1 { MOST_ALONE } else if level == 0 { MOST_SHALLOW } else { MOST };
        limits.leader_worlds.map_or(most, |n| most.max(n))
    }

    /// The leader's worlds at every level.
    fn worlds(&self, arm: usize) -> u64 {
        self.levels.iter().map(|l| l.arms[arm].n()).sum()
    }

    /// The next wave: the level and the rival where a unit of work lowers
    /// the expected loss of playing the leader the most, with every rival
    /// for which the same work does at least a quarter as much. `None` when
    /// every level holds all the worlds it keeps.
    fn plan(&self, v: &Verdict, limits: &Limits) -> Option<Plan> {
        let first = &self.levels[0];
        let lead = v.lead;
        // Never run past an iteration limit, even in the first wave.
        let room = limits.leader_worlds.map_or(u64::MAX, |n| n.max(1).saturating_sub(self.worlds(lead)));
        let scout = SCOUT.min(room.saturating_add(first.arms[lead].n()));
        let least = first.arms.iter().map(Arm::n).min().unwrap_or(0);
        if least < scout {
            // In small steps, so that the shortest search on the busiest
            // machine has an answer from worlds.
            let next = scout.min((2 * least).max(2));
            return Some(Plan { level: 0, targets: first.arms.iter().map(|a| a.n().max(next)).collect() });
        }
        let last = self.settings.max_level.unwrap_or(if limits.leader_worlds.is_some() { 0 } else { usize::MAX }).min(self.levels.len() - 1);
        // A deeper level reads the opponent's rack as the first one left it.
        let n = first.arms[lead].n();
        let ready = self.settings.weigher.is_none() || first.book.worlds.frozen()
            || n >= READ || n >= 256 && first.book.worlds.unit();
        let last = if ready { last } else { 0 };
        let step = |n: u64| (n / 8).max(SCOUT);
        let rivals: Vec<usize> = if v.order.len() > 1 { v.order[1..].to_vec() } else { vec![lead] };
        let drift: Vec<f64> = self.drift.iter().map(|d| d * v.scale).collect();
        let spread = playout::static_spread(self.bag) * v.scale;
        // What a wave at each level does for each rival, per unit of work.
        let gains: Vec<Vec<f64>> = rivals.iter().map(|&a| {
            let alone = a == lead;
            let seen = v.seen[a];
            let e = combine(0., spread, &seen[..drift.len()], &drift);
            let worth = if alone { 1. } else { urgency(v.gaps[a].mean, e.var) };
            (0..=last).map(|t| {
                let l = &self.levels[t];
                let n = l.arms[a].n().min(l.arms[lead].n());
                if n >= self.most(t, limits) || worth == 0. {
                    return 0.;
                }
                let more = step(n);
                let mut then = seen;
                let noise = seen[t].map_or_else(|| l.usual().0 * v.scale * v.scale / more as f64, |s| s.noise * n as f64 / (n + more) as f64);
                then[t] = Some(Seen { mean: 0., noise });
                let e2 = combine(0., spread, &then[..drift.len()], &drift);
                worth * (e.var - e2.var).max(0.) / (more as f64 * l.cost())
            }).collect()
        }).collect();
        let (mut star, mut level, mut best) = (0, 0, 0.);
        for (r, g) in gains.iter().enumerate() {
            for (t, &g) in g.iter().enumerate() {
                if g > best {
                    (star, level, best) = (r, t, g);
                }
            }
        }
        if best == 0. {
            // Nothing left to learn about any rival: add to the leader where
            // there is room, deepest first.
            level = (0..=last).rev().find(|&t| self.levels[t].arms[lead].n() < self.most(t, limits))?;
        }
        let l = &self.levels[level];
        let have = |a: usize| l.arms[a].n();
        let n_lead = have(lead);
        let wave = {
            let cap = (WAVE_COST / l.cost()) as u64;
            if level == 0 { (n_lead / 8).clamp(SCOUT, cap.clamp(SCOUT, 4096)) } else { (n_lead / 8).clamp(2 * SCOUT, cap.max(2 * SCOUT)) }
        };
        // A rival behind the leader catches up first. A new leader behind
        // its rivals closes half the distance at a time.
        let ahead = l.arms.iter().map(Arm::n).max().unwrap_or(0);
        let top = if n_lead < ahead {
            ahead.min(n_lead + n_lead.max(wave))
        } else if best > 0. && have(rivals[star]) < n_lead {
            n_lead
        } else {
            n_lead + wave
        };
        let top = top.min(self.most(level, limits)).min(n_lead.saturating_add(room));
        let mut targets: Vec<u64> = l.arms.iter().map(Arm::n).collect();
        for (r, &a) in rivals.iter().enumerate() {
            // Every move keeps some first-level worlds coming, so one ranked
            // low early can climb back; the lines shown get more.
            let shown = r + 1 < self.settings.multipv.max(1);
            let goal = if best > 0. && gains[r][level] >= best / 4. || shown && level == 0 {
                top
            } else if shown {
                top / 8
            } else if level == 0 {
                top / 32
            } else {
                0
            };
            targets[a] = goal.min((2 * have(a)).max(have(a) + wave)).max(have(a));
        }
        targets[lead] = top.max(n_lead);
        // Every target may already be met (a rounded share): then the leader
        // and its closest rival go on.
        if l.arms.iter().zip(&targets).all(|(a, &t)| a.n() >= t) {
            let top = (n_lead + wave).min(self.most(level, limits)).min(n_lead.saturating_add(room));
            targets[lead] = top.max(n_lead);
            targets[rivals[star]] = top.max(have(rivals[star]));
        }
        Some(Plan { level, targets })
    }

    /// Run a wave and keep each move's unbroken run of finished worlds.
    /// `tick` is called on this thread while the wave runs.
    fn wave(&mut self, plan: &Plan, limits: &Limits, workers: &rayon::ThreadPool, tick: &mut dyn FnMut(&Self, &std::sync::mpsc::Receiver<()>)) {
        let until = Until { stop: limits.stop, deadline: limits.until.unwrap_or_else(|| Instant::now() + Duration::from_secs(365 * 86_400)) };
        let settings = self.settings;
        let level = &self.levels[plan.level];
        let have: Vec<u64> = level.arms.iter().map(Arm::n).collect();
        let low = have.iter().zip(&plan.targets).filter(|(h, t)| h < t).map(|(h, _)| *h).min().unwrap_or(0);
        let high = plan.targets.iter().copied().max().unwrap_or(0);
        let salt = mix(settings.seed ^ (plan.level as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
        let world_rng = |w: u64| Rng::new(mix(salt ^ w.wrapping_mul(0xd1342543de82ef95)));
        // Static replies share the opponent's move list across the moves of
        // a world; a searched game is a task of its own. The first worlds
        // come in small tasks, so that the shortest search on the busiest
        // machine still values its leading moves.
        let searched = matches!(level.rule, Rule::Game { replies: Some(_), .. });
        let together = if searched { 1 } else if low == 0 { 8 } else { 64 };
        let moves: Vec<usize> = (0..have.len()).filter(|&i| have[i] < plan.targets[i]).collect();
        let tasks: Vec<(u64, &[usize])> = (low..high).flat_map(|w| moves.chunks(together).map(move |c| (w, c)))
            .filter(|(w, c)| c.iter().any(|&i| (have[i]..plan.targets[i]).contains(w)))
            .collect();
        // Worlds the book has not weighed yet. Their leaves are scored by the
        // workers that play them, so a stop never waits for a queue of them;
        // a world in several tasks is scored by the first.
        let known = level.book.worlds.len() as u64;
        let (this, have, offset) = (&*self, &have, level.book.offset);
        let play = |w: u64, moves: &[usize], first_task: bool| {
            let mut rng = world_rng(w);
            let traced = if this.racks.is_some() { None } else { settings.sampler.and_then(|s| s(offset + w, &mut rng)) };
            if let (Some(weigher), Some(t)) = (settings.weigher, &traced)
                && first_task && w >= known && t.scored && !weigher.likelihood.unit()
            {
                weigher.likelihood.log_psi(&t.leave);
            }
            let drawn = this.racks.as_ref().map(|r| r.draw(&mut rng)).or(traced.map(|t| t.rack));
            let (theirs, bag) = match drawn {
                Some(rack) => (rack, draw_bag(&this.view.unseen, &rack, &mut rng)),
                None => playout::deal_uniform(&this.pool, this.view.opponent_rack_size, &mut rng),
            };
            let stream = rng.next();
            let mut replies: Option<CommonReplies> = None;
            let mut out = Vec::with_capacity(moves.len());
            for &i in moves {
                if !(have[i]..plan.targets[i]).contains(&w) {
                    continue;
                }
                let (board, prepared, dirty) = &this.after[i];
                let c = &this.candidates[i];
                let mut state = playout::root(this.kwg, this.view, *board, prepared.clone(), theirs, bag);
                let mut rng = Rng(stream);
                let mut leaves = [[0; 27]; 2];
                leaves[0] = state.advance(c.action, c.score, c.action.consumed(), &mut rng);
                let first = (!searched && level.rule != Rule::Plies(1) && !state.terminal && !state.bag.is_empty()).then(|| {
                    let r = replies.get_or_insert_with(|| CommonReplies::new(&state.racks[1], this.klv));
                    let top = r.best(&state.prepared, state.bag.len(), dirty.0);
                    (top.action, top.score)
                });
                out.push((i, playout::playout(this.kwg, this.klv, state, leaves, &mut rng, first, level.rule, stream, until)));
                // A world the stop or the time limit reached may hold solves
                // it cut short: it is dropped, so a level's values never
                // depend on when it was interrupted.
                if until.over() {
                    return None;
                }
            }
            Some(Played { world: w, theirs, traced: traced.filter(|_| first_task), out })
        };
        // Tasks start in order, so what a stop leaves unfinished is the last
        // few worlds and not a share of every thread's.
        let next = AtomicUsize::new(0);
        let run = || {
            let mut done: Vec<(usize, Played)> = workers.broadcast(|_| {
                let mut mine = Vec::new();
                while !until.over() {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(played) = tasks.get(k).and_then(|&(w, moves)| play(w, moves, k == 0 || tasks[k - 1].0 < w)) else { break };
                    mine.push((k, played));
                }
                mine
            }).into_iter().flatten().collect();
            done.sort_unstable_by_key(|d| d.0);
            done
        };
        // The wave runs beside this thread, which reports on the interval.
        let results = std::thread::scope(|scope| {
            let (done, finished) = std::sync::mpsc::channel::<()>();
            let wave = scope.spawn(move || {
                let r = run();
                let _ = done.send(());
                r
            });
            tick(this, &finished);
            wave.join().unwrap_or_else(|p| std::panic::resume_unwind(p))
        });
        let under_way = self.levels[1..].iter().any(|l| l.playouts > 0);
        let level = &mut self.levels[plan.level];
        // The unbroken run of new worlds that were played enters the book.
        let mut weighed = u64::MAX;
        if let Some(weigher) = settings.weigher {
            let mut fresh = Vec::new();
            for (_, played) in &results {
                if played.world == known + fresh.len() as u64 && let Some(t) = played.traced {
                    fresh.push(t);
                }
            }
            if !fresh.is_empty() {
                level.book.add(&fresh, &weigher.log_weights(&fresh));
            }
            if plan.level == 0 && !under_way {
                level.book.freeze(weigher, false);
            }
            weighed = level.book.worlds.len() as u64;
        }
        for (_, played) in results {
            for (i, o) in played.out {
                let arm = &mut level.arms[i];
                if arm.n() == played.world && played.world < weighed {
                    arm.values.push((o.mp as f32, o.spread as f32));
                    arm.endgames += u64::from(o.endgame);
                    arm.proved += u64::from(o.proved);
                    level.cost += o.cost;
                    level.playouts += 1;
                    self.stats[i].add(&o.trace, &played.theirs);
                    self.work += 1;
                }
            }
        }
    }

    /// Before a deeper level plays, fix the read of the opponent's rack where
    /// the first level has it, and deal every deeper world from that. All
    /// levels then speak of the same racks at the same weights.
    fn fix_read(&mut self) {
        let Some(weigher) = self.settings.weigher else { return };
        let (first, deeper) = self.levels.split_at_mut(1);
        if deeper.iter().all(|l| l.playouts == 0) {
            first[0].book.freeze(weigher, true);
            for l in deeper {
                l.book = Book::new(Some(weigher));
            }
        }
    }

    fn report(&self, v: &Verdict, stop: Option<&'static str>) -> Report {
        let now = f64::from(self.view.scores[0] - self.view.scores[1]);
        let lead = v.lead;
        // Mean spreads by level, combined with the weights the match points
        // got, on the same pairs.
        let spread = |a: usize, b: Option<usize>, weights: &[f64; RUNGS + 1], guess: f64| {
            let (mut mean, mut var) = (weights[0] * guess, 0.);
            for (l, &k) in self.levels.iter().zip(&weights[1..]) {
                if k == 0. {
                    continue;
                }
                let (x, w) = (&l.arms[a].values, l.book.weights());
                let m = match b {
                    Some(b) => moments(x.iter().zip(&l.arms[b].values).map(|(x, y)| f64::from(x.1) - f64::from(y.1)), w),
                    None => moments(x.iter().map(|x| f64::from(x.1)), w),
                };
                mean += k * m.mean;
                var += k * k * m.var / m.k.max(1.);
            }
            (mean, var)
        };
        let equity = |a: usize| f64::from(self.candidates[a].prior);
        let top = spread(lead, None, &v.own[lead].weights, now + equity(lead)).0;
        let lines = v.order.iter().map(|&a| {
            let c = &self.candidates[a];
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
            let error = |var: f64, read: f64| if worlds == 0 { 0. } else { (var + read).sqrt() };
            Line {
                action: c.action,
                score: c.score,
                leave: leave_of(&self.view.rack, c.action),
                equity: c.prior,
                worlds,
                win: win.clamp(0., 1.),
                win_se: error(own.var, v.read[a].1),
                gap_se: if a == lead { 0. } else { error(gap.var, v.read[a].0) },
                spread: mean,
                spread_se: spread(a, None, &own.weights, 0.).1.sqrt(),
                endgames: self.levels.iter().map(|l| l.arms[a].endgames).sum(),
                proved: self.levels.iter().map(|l| l.arms[a].proved).sum(),
                exact: false,
                depth: 0,
                pv: Vec::new(),
                plies: self.stats[a].stats(),
            }
        }).collect();
        let level = self.levels.iter().rposition(|l| l.arms[lead].n() > 0).unwrap_or(0);
        Report {
            phase: if self.bag <= 7 { Phase::PreEndgame } else { Phase::Midgame },
            level,
            plies: if let Rule::Plies(p) = self.levels[level].rule { p } else { 0 },
            node_cap: if let Rule::Game { cap, .. } = self.levels[level].rule { cap } else { 0 },
            lines,
            work: self.work,
            nodes: 0,
            elapsed: self.start.elapsed(),
            done: false,
            complete_field: self.whole,
            stop,
            rack_approximate: false,
            belief_impossible: false,
            // The final report keeps the summaries the `result` queries read.
            summary: stop.filter(|_| self.settings.summaries).map(|_| {
                std::sync::Arc::new(Summary {
                    arms: self.candidates.iter().zip(&self.stats).map(|(c, s)| (c.action, s.clone())).collect(),
                    leader: lead,
                })
            }),
        }
    }
}

/// The work of one playout before any has run: `bag` tiles at four and a
/// half a move, then the endgame.
fn guess(rule: Rule, bag: usize) -> f64 {
    match rule {
        Rule::Plies(p) => p as f64,
        Rule::Game { replies, cap } => {
            let moves = |tiles: usize| tiles as f64 / 4.5 + 1.;
            let searched = replies.map_or(0., |i| moves(bag.min(i.bag)) * 1.5 * (i.width * i.worlds) as f64);
            // A proof ends long before its cap in most endgames.
            moves(bag) + searched + 6. + 8. * (cap as f64).sqrt()
        }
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
    let mut run = Run::new(kwg, klv, view, settings, candidates, whole, start);
    let mut watch = Watch::new(limits, settings.interval, start);
    let mut verdict = run.judge();
    loop {
        let lead = verdict.lead;
        let mut stop = limits.reason(run.worlds(lead));
        if stop.is_none()
            && let Some(z) = limits.threshold_z
            && run.worlds(lead) >= 256
            && verdict.order[1..].iter().all(|&a| {
                let g = &verdict.gaps[a];
                g.mean > z * (g.noise + verdict.read[a].0).sqrt()
            })
        {
            stop = Some("threshold");
        }
        if stop.is_some() {
            let done = run.report(&verdict, stop);
            report(&done);
            return done;
        }
        let mut plan = run.plan(&verdict, limits);
        // Before deeper worlds go to the moves in the field, moves outside
        // it get a look; and once more when the deeper level is under way.
        let deeper = plan.as_ref().is_some_and(|p| p.level > 0);
        if deeper && (run.wider == 0 || run.wider < WIDER.len() && run.levels[1].arms[lead].n() >= 512) && run.widen() {
            verdict = run.judge();
            plan = run.plan(&verdict, limits);
        }
        let mut answered = None;
        let mut tick = |run: &Run<'_, '_>, finished: &std::sync::mpsc::Receiver<()>| loop {
            match watch.wait(finished) {
                Wake::Got(()) | Wake::Over => break,
                Wake::Report => report(&run.report(&verdict, None)),
                // A time limit in the first wave waits for its values.
                Wake::Late(reason) => {
                    if run.work > 0 || reason == "stop" {
                        let r = run.report(&verdict, Some(reason));
                        report(&r);
                        answered = Some(r);
                    }
                    let _ = finished.recv();
                    break;
                }
            }
        };
        let Some(plan) = plan else {
            // Every level holds all the worlds it keeps: wait for the end.
            std::thread::sleep(Duration::from_millis(1));
            if watch.due() {
                report(&run.report(&verdict, None));
            }
            continue;
        };
        if plan.level > 0 {
            run.fix_read();
        }
        let first = run.work == 0;
        run.wave(&plan, limits, workers, &mut tick);
        if let Some(r) = answered {
            return r;
        }
        verdict = run.judge();
        // The first values are shown at once, later ones on the interval.
        if watch.due() || first && run.work > 0 {
            report(&run.report(&verdict, None));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::analysis::tests::{b15, data, midgame};
    use std::sync::atomic::AtomicBool;

    #[test]
    fn a_frozen_book_keeps_its_weights_when_every_one_is_one() {
        use crate::belief::snis::{Likelihood, Weigher, WorldBook, pool};
        // A last move no rack could have played: every leave's Psi is 0,
        // so every log weight is -inf, tempering ends at gamma 0, and the
        // posterior freezes there with a recorded log weight of 0.
        let world = |i: u8| {
            let mut l = [0u8; 27];
            l[usize::from(i % 27)] = i / 27 + 1;
            TracedLeave { rack: l, leave: l, log_ratio: 0., scored: true }
        };
        let mut root = WorldBook::default();
        root.record(&(0..64).map(world).collect::<Vec<_>>(), &[f64::NEG_INFINITY; 64]);
        root.settle();
        assert_eq!(root.gamma(), 0., "tempering kept a positive gamma");
        let frozen = std::sync::OnceLock::new();
        frozen.set(root.freeze()).unwrap();
        let p = frozen.get().unwrap();
        assert_eq!(p.log_w, 0.);
        // A deeper level continues the posterior: every world weighs one.
        let weigher = Weigher { likelihood: Likelihood::given(|_| f64::NEG_INFINITY), pool: pool(1), frozen: &frozen, barrier: Default::default() };
        let mut book = Book::new(Some(&weigher));
        let later: Vec<TracedLeave> = (0..8).map(|i| TracedLeave { scored: false, ..world(i) }).collect();
        book.add(&later, &[p.log_w; 8]);
        assert!(book.worlds.unit() && book.worlds.frozen());
        assert!(book.weights().is_some(), "the frozen book dropped its weights, and with them the error of its read");
    }

    const FREE: AtomicBool = AtomicBool::new(false);

    fn open(stop: &AtomicBool) -> Limits<'_> {
        Limits { stop, until: None, leader_worlds: None, threshold_z: None }
    }

    fn workers(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
    }

    /// Fill a level with made-up worlds: `value(world)` for each.
    fn fill(run: &mut Run, level: usize, arm: usize, n: u64, value: impl Fn(u64) -> f64) {
        run.levels[level].arms[arm].values = (0..n).map(|w| (value(w) as f32, 0.)).collect();
    }

    fn noise(seed: u64, w: u64) -> f64 {
        (mix(seed ^ w.wrapping_mul(0x9e3779b97f4a7c15)) >> 11) as f64 / (1u64 << 53) as f64
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn moves_are_ranked_on_shared_worlds_and_equal_ones_keep_their_places() {
        let Some((kwg, klv)) = data() else { return };
        let view = midgame();
        let settings = Settings { width: 3, ..Settings::default() };
        let mut run = Run::new(&kwg, &klv, &view, &settings, shortlist(&kwg, &klv, &view, 3), false, Instant::now());
        // The second move holds only the first 256 worlds, kind ones: its own
        // mean is far higher, yet on every world they share it does worse.
        fill(&mut run, 0, 0, 8192, |w| if w < 256 { 0.8 } else { 0.3 } + 0.1 * noise(1, w));
        fill(&mut run, 0, 1, 256, |w| 0.72 + 0.1 * noise(1, w));
        fill(&mut run, 0, 2, 8192, |_| 0.05);
        let v = run.judge();
        assert_eq!((v.lead, &v.order[..]), (0, &[0, 1, 2][..]));
        let r = run.report(&v, None);
        assert!(r.lines[0].win > r.lines[1].win);
        // Two moves alike but for noise: the leader stays, wave after wave,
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
    fn enough_cheap_worlds_lead_to_deeper_ones_at_every_bag() {
        let Some((kwg, klv)) = data() else { return };
        let stop = FREE;
        for view in [midgame(), b15()] {
            let settings = Settings::default();
            let mut run = Run::new(&kwg, &klv, &view, &settings, shortlist(&kwg, &klv, &view, 64), false, Instant::now());
            assert_eq!(run.levels.len(), 4);
            let level = |run: &mut Run, n: u64, deep: u64| {
                for a in 0..64 {
                    fill(run, 0, a, n, |w| 0.3 + 0.4 * noise(a as u64, w));
                    if deep > 0 {
                        fill(run, 1, a, deep, |w| f64::from(u8::from(noise(a as u64, w) < 0.5)));
                    }
                }
                let v = run.judge();
                run.plan(&v, &open(&stop)).unwrap().level
            };
            assert_eq!(level(&mut run, 256, 0), 0, "close moves first get cheap worlds");
            assert_eq!(level(&mut run, 30_000, 0), 1);
            assert_eq!(level(&mut run, 60_000, 60_000), 2);
            // A number of rollouts asked for is a number of rollouts.
            let v = run.judge();
            let rolls = Limits { leader_worlds: Some(1 << 20), ..open(&stop) };
            assert_eq!(run.plan(&v, &rolls).unwrap().level, 0);
        }
    }

    /// The first root over a few games at bags 15 to 30 whose last move kept
    /// four tiles or more: too many leaves to have scored them all.
    fn read_root(kwg: &Kwg, klv: &Klv) -> (View, crate::belief::RootBelief) {
        use crate::{Seat, belief::{RackBelief, RootBelief}, referee::Referee};
        crate::belief::multiset::install_from_env();
        (61..200u64).find_map(|seed| {
            let mut game = Referee::new(seed);
            for ply in 0..40 {
                let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
                if obs.public.terminal || obs.bag_size < 15 { return None }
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
        }).expect("a root at bags 15 to 30")
    }

    /// Worlds at the first two levels, and what is made of them, on any
    /// number of threads; and a deeper level keeps to the frozen rack read.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn deep_worlds_do_not_depend_on_threads_and_share_one_read() {
        let Some((kwg, klv)) = data() else { return };
        let stop = FREE;
        let results: Vec<_> = [1, 7, 24].into_iter().map(|threads| {
            let (view, belief) = read_root(&kwg, &klv);
            let weigher = belief.weigher(&kwg, &klv, 2).unwrap();
            let sampler = |w: u64, rng: &mut Rng| Some(belief.sample_world(w, rng));
            let settings = Settings { sampler: Some(&sampler), weigher: Some(&weigher), ..Settings::default() };
            let mut run = Run::new(&kwg, &klv, &view, &settings, shortlist(&kwg, &klv, &view, 3), false, Instant::now());
            let pool = workers(threads);
            let wave = |run: &mut Run, level: usize, n: u64| {
                run.wave(&Plan { level, targets: vec![n; 3] }, &open(&stop), &pool, &mut |_, _| {});
            };
            // The deeper level fixes the read long before the first one has
            // scored all the leaves it may.
            wave(&mut run, 0, 256);
            wave(&mut run, 0, 600);
            assert!(weigher.frozen.get().is_none());
            run.fix_read();
            wave(&mut run, 1, 4);
            run.fix_read();
            wave(&mut run, 1, 5);
            wave(&mut run, 0, 700);
            assert!(run.levels[..2].iter().all(|l| l.book.worlds.frozen()));
            // Deeper worlds drew only frozen particles.
            let p = weigher.frozen.get().unwrap();
            assert_eq!(weigher.likelihood.cached(), p.scored, "the likelihood cache grew after the freeze");
            let v = run.judge();
            assert!(v.read.iter().enumerate().all(|(a, r)| r.1 > 0. && (a == v.lead || r.0 > 0.)));
            let bits: Vec<_> = run.levels.iter().flat_map(|l| &l.arms).map(|a| (a.values.clone(), a.proved)).collect();
            let r = run.report(&v, None);
            assert_eq!(r.level, 1);
            (bits, run.levels[1].cost.to_bits(), r.lines.iter().map(|l| (l.action, l.win.to_bits(), l.win_se.to_bits(), l.gap_se.to_bits())).collect::<Vec<_>>())
        }).collect();
        assert_eq!(results[0], results[1]);
        assert_eq!(results[0], results[2]);
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_stop_ends_every_kind_of_wave_at_once() {
        let Some((kwg, klv)) = data() else { return };
        kwg.word_map();
        // A read root's cheap worlds bring thousands of unscored leaves.
        let (read, _) = read_root(&kwg, &klv);
        for (view, level) in [(midgame(), 1), (midgame(), 3), (b15(), 1), (b15(), 3), (read, 0)] {
            let pool = workers(4);
            // A few milliseconds on a free machine, which CRAB_TIMING_GATE
            // promises. Beside other work the scheduler alone takes longer.
            let took = (0..5).map(|_| {
                let belief = (level == 0).then(|| read_root(&kwg, &klv).1);
                let weigher = belief.as_ref().map(|b| b.weigher(&kwg, &klv, 2).unwrap());
                let sampler = |w: u64, rng: &mut Rng| belief.as_ref().map(|b| b.sample_world(w, rng));
                let settings = Settings { width: 4, sampler: Some(&sampler), weigher: weigher.as_ref(), ..Settings::default() };
                let mut run = Run::new(&kwg, &klv, &view, &settings, shortlist(&kwg, &klv, &view, 4), false, Instant::now());
                let stop = FREE;
                let scored = || weigher.as_ref().map_or(0, |w| w.likelihood.cached());
                std::thread::scope(|scope| {
                    let asked = scope.spawn(|| {
                        std::thread::sleep(Duration::from_millis(200));
                        stop.store(true, std::sync::atomic::Ordering::Relaxed);
                        (Instant::now(), scored())
                    });
                    run.wave(&Plan { level, targets: vec![20_000; 4] }, &open(&stop), &pool, &mut |_, _| {});
                    let v = run.judge();
                    run.report(&v, Some("stop"));
                    let (asked, before) = asked.join().unwrap();
                    let took = asked.elapsed();
                    assert!(run.levels[level].playouts < 80_000, "the wave ended before the stop");
                    // After the stop a worker scores at most the leave of the
                    // world it is on.
                    assert!(scored() <= before + 4, "{before} leaves at the stop, {} at the end", scored());
                    took
                })
            }).min().unwrap();
            let gate = std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1");
            assert!(took < Duration::from_millis(if gate { 50 } else { 3_000 }), "level {level}: stopped after {took:?}");
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn the_field_grows_to_every_legal_move_and_says_so() {
        let Some((kwg, klv)) = data() else { return };
        let view = b15();
        let legal = shortlist(&kwg, &klv, &view, usize::MAX >> 1);
        assert!((65..=256).contains(&legal.len()));
        let settings = Settings::default();
        let mut run = Run::new(&kwg, &klv, &view, &settings, legal[..64].to_vec(), false, Instant::now());
        assert!(run.widen());
        assert!(run.whole && run.candidates.iter().map(|c| c.action).eq(legal.iter().map(|c| c.action)));
        assert!(!run.widen());
        let narrow = Settings { widen: false, ..Settings::default() };
        assert!(!Run::new(&kwg, &klv, &view, &narrow, legal[..64].to_vec(), false, Instant::now()).widen());
    }
}
