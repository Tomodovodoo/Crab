//! The part of an analysis that has no end.
//!
//! Several lanes each take the piece of work that is worth most at the moment,
//! play its lines on the workers and ask the card for what they need judged.
//! One thread, the caller's, feeds the card with the rows of all lanes
//! together, so that it has work while any lane has some; between packets it
//! hears the CPU's analysis and reports. A stop is seen by every lane at its
//! next step.
use super::super::{InFlight, Leaf, Scorer, Slots, control, reply::lines::{Lines, Way}};
use super::{
    Candidate, Control, Job, Known, Layer, Limits, Long, MP, Report, Rollouts, SPREAD, Standing, TYPICAL_SD, WAVE_LIMIT,
    mix, next::{self, Aim}, pipe, weight,
};
use crate::{
    belief::snis::TracedLeave,
    player::{analysis::Line, cutoff::retain_distinct_openings, match_expectation, shortlist},
};
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    sync::{Mutex, MutexGuard, atomic::{AtomicBool, Ordering::Relaxed}, mpsc},
    time::{Duration, Instant},
};

/// Pieces of work under way at a time. While one lane's lines are generated
/// the card judges another's. With few tiles in the bag the processors are
/// the limit, and twice as many got no more done.
const LANES: usize = 4;
/// Rows a wave asks the card for, about: a tenth of a second.
const WAVE_ROWS: usize = 1536;
/// Packets on the card at a time: one it works on and the next.
const PACKETS: usize = 2;
/// Seconds a row takes on the card before that is measured.
const ROW: f64 = 1. / 12_000.;
/// Worlds of a first look at a move or a way.
const LOOK: u64 = 16;
/// Rivals a choice weighs, those with the most at stake, and moves nobody has
/// looked at, the best by equity.
const RIVALS: usize = 24;
const NEW: usize = 8;
/// A step in a way opens the next once the leader has this many worlds of it.
const OPENS: u64 = 64;
/// The caller hears and shows this often.
const NEWS: Duration = Duration::from_millis(100);
/// Waves given out for one choice: a second's work or so, then it is weighed
/// again, whatever the choice thought its piece would take.
const WAVES: usize = 8;

/// One kind of way: its first step, the share of the plain way's squared
/// distance from the truth that this step should close, how much of that each
/// further step does, and how much a gap varies in one world of it.
struct Kind {
    first: Way,
    closes: f64,
    then: f64,
    varies: f64,
}

/// How far each way is thought to move a gap, before a run has tried it. The
/// mirrored board and the second net are measured (their residuals correlate
/// at 0.92 and 0.81 with the net's); that two plies more move gaps at 15 to 30
/// tiles and hardly above is too. The rest are guesses, which a run corrects
/// by what it finds ([`next::learn`]).
#[derive(Default)]
pub(super) struct Sizes(Vec<Kind>);

fn alike(a: Way, b: Way) -> bool {
    std::mem::discriminant(&a) == std::mem::discriminant(&b)
}

impl Sizes {
    /// The plain way plays `depth` plies and compares `first` replies.
    pub fn of(bag: usize, depth: usize, first: usize, two_nets: bool) -> Self {
        let kind = |first, closes, then, varies| Kind { first, closes, then, varies };
        let (longer, wider) = (Way::Longer(depth + 2), Way::Wider((2 * first).max(4)));
        let sides = if two_nets { 0.13 } else { 0.04 };
        Self(match bag {
            31.. => vec![
                kind(Way::Views, sides, 0., 0.04), kind(longer, 0.08, 0.5, 0.05), kind(wider, 0.08, 0.5, 0.05),
                kind(Way::Thought(0), 0.09, 0.7, 0.07), kind(Way::Solved(0), 0.03, 0.5, 0.3),
            ],
            15..=30 => vec![
                kind(Way::Views, sides, 0., 0.05), kind(longer, 0.15, 0.5, 0.08), kind(wider, 0.06, 0.5, 0.05),
                kind(Way::Thought(0), 0.08, 0.7, 0.07), kind(Way::Solved(0), 0.05, 0.5, 0.3),
            ],
            // The plain way plays static replies here.
            _ => vec![
                kind(Way::Views, sides, 0., 0.05), kind(longer, 0.05, 0.5, 0.1), kind(wider, 0.13, 0.5, 0.1),
                kind(Way::Thought(0), 0.08, 0.7, 0.1), kind(Way::Solved(0), 0.08, 0.5, 0.3),
            ],
        })
    }

    /// The first step of every kind.
    fn firsts(&self) -> Vec<Way> {
        self.0.iter().map(|k| k.first).collect()
    }

    /// A layer for `way`, `steps` after the first of its kind.
    fn layer(&self, way: Way, steps: i32, moves: usize, doubt: f64) -> Layer {
        let kind = self.0.iter().find(|k| alike(k.first, way)).expect("a way with a size");
        Layer::new(way, moves, doubt * (kind.closes * kind.then.powi(steps)).sqrt(), [kind.varies, TYPICAL_SD[SPREAD]])
    }

    /// What is left open in an even game by all steps nobody has begun, and
    /// for good: a variance. A kind that turned out small or large so far is
    /// expected to go on that way.
    pub fn rest(&self, layers: &[Layer], doubt: f64) -> f64 {
        let whole = |k: &Kind| k.closes / (1. - k.then);
        let steps: f64 = self.0.iter().map(|k| match layers.iter().rev().find(|l| alike(l.way, k.first)) {
            Some(last) => last.size * last.size * k.then / (1. - k.then),
            None => whole(k) * doubt * doubt,
        }).sum();
        steps + (1. - self.0.iter().map(whole).sum::<f64>()).max(0.05) * doubt * doubt
    }
}

/// A wave: some moves on some worlds of one way.
type Task = (usize, Job);
/// A piece of work: a way, the worlds its moves go on to, and the moves.
type Piece = (usize, u64, Vec<usize>);

pub(super) struct Desk<'a> {
    pub known: Known<'a>,
    /// Legal moves the table does not have yet, the best by equity first.
    unseen: VecDeque<Candidate>,
    waiting: VecDeque<Task>,
    shares: next::Shares,
    changed: bool,
    failed: Option<String>,
    /// The plain way's replies at the first ply and at later ones, its plies,
    /// and the sides an end is seen from.
    shape: [usize; 4],
    /// Seconds a row takes on the card, and the share of its time it is busy.
    row: f64,
    busy: f64,
}

impl<'a> Desk<'a> {
    pub fn new(mut known: Known<'a>, unseen: VecDeque<Candidate>, shape: [usize; 4]) -> Self {
        let ([first, _, depth, sides], table) = (shape, &mut known.table);
        table.sizes = Sizes::of(table.bag, depth, first, sides == 4);
        for way in table.sizes.firsts() {
            let layer = table.sizes.layer(way, 0, table.prior.len(), table.doubt);
            table.layers.push(layer);
        }
        table.endless = true;
        let rows = Way::Plain.rows(first, shape[1], depth, sides) as u64 * table.layers[0].rollouts;
        table.layers[0].rows = rows;
        table.layers[0].spent = (table.layers[0].spent - rows as f64 * ROW).max(0.);
        Self { known, unseen, waiting: VecDeque::new(), shares: next::Shares::default(), changed: true, failed: None, shape, row: ROW, busy: 1. }
    }

    fn rows(&self, layer: usize) -> usize {
        let [first, later, depth, sides] = self.shape;
        self.known.table.layers[layer].way.rows(first, later, depth, sides)
    }

    /// Seconds one rollout of a way takes, on the processors and on the card.
    /// The card's count by how busy it is: what it does while it would wait
    /// costs nothing, and so it is given more to do.
    pub fn cost(&self, layer: usize) -> f64 {
        let l = &self.known.table.layers[layer];
        // The guess counts for a few dozen rollouts.
        let guess = 32. * self.rows(layer) as f64;
        ((guess + l.rows as f64) * self.row * self.busy + guess * ROW + l.spent) / (32. + l.rollouts as f64)
    }

    fn held(&self, layer: usize, a: usize) -> u64 {
        self.known.table.layers[layer].arms[a].n
    }

    /// The fewest worlds worth a wave for two moves or so.
    fn least(&self, layer: usize) -> u64 {
        (WAVE_ROWS / 4 / self.rows(layer)).clamp(4, 64) as u64
    }

    /// Learns how far each way moves the gaps here, and opens the next step of
    /// those whose last one is under way.
    fn learn(&mut self, order: &[Standing]) {
        let t = &mut self.known.table;
        let (lead, k, scale) = (order[0].arm, t.weighting(), t.scale);
        for i in 1..t.layers.len() {
            let l = &t.layers[i];
            let seen = order[1..].iter().take(4 * RIVALS)
                .filter_map(|s| l.sees(k, lead, Some(s.arm), MP))
                .map(|s| next::Seen { mean: s.of.mean / scale, noise: s.of.var / (scale * scale) });
            let size = next::learn(l.start, seen);
            let (way, turned) = (l.way, size / l.start);
            // Where no line of this way changed anything, longer ones and the
            // like would not either.
            let under_way = l.arms[lead].n >= OPENS && l.arms[lead].blocks.iter().any(|b| b.y[k][MP] != 0.);
            t.layers[i].size = size;
            let Some(way) = way.after().filter(|w| under_way && t.layers.iter().all(|l| l.way != *w)) else { continue };
            let steps = t.layers.iter().filter(|l| alike(l.way, way)).count() as i32;
            let mut new = t.sizes.layer(way, steps, t.prior.len(), t.doubt);
            // As this kind has gone so far.
            new.start *= turned;
            new.size = new.start;
            t.layers.push(new);
        }
    }

    /// The best piece of work for the leader and its rivals.
    fn best(&mut self, order: &[Standing]) -> Option<Piece> {
        let lead = order[0].arm;
        let t = &self.known.table;
        let ways: Vec<next::Way> = (0..t.layers.len()).map(|i| {
            let least = self.least(i) as f64;
            next::Way { lead: self.held(i, lead) as f64, cost: self.cost(i), batch: [least, 64. * least] }
        }).collect();
        let mut rivals: Vec<(f64, &Standing)> = order[1..].iter().map(|s| (next::worth(s.gap.mean.max(0.), s.gap.var, 1.), s)).collect();
        rivals.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.arm.cmp(&b.1.arm)));
        let mut offers = Vec::new();
        for (_, s) in rivals.iter().take(RIVALS) {
            for (i, l) in t.layers.iter().enumerate() {
                // Before the plain way has looked, other ways add nothing.
                let looked = self.held(0, s.arm) > 0;
                let (open, share) = match (i, looked) {
                    (0, false) => (s.gap.var, 1.),
                    (0, true) => (self.known.plain_open(s.arm), s.share),
                    (_, false) => continue,
                    _ => ((l.size * t.scale).powi(2), s.share),
                };
                let each = l.sees(t.weighting(), lead, Some(s.arm), MP).map_or((l.typical[MP] * t.scale).powi(2), |s| s.each);
                let held = self.held(i, s.arm);
                let part = next::Part { open: open * share * share, each: each * share * share, worlds: held.min(self.held(i, lead)) as f64 };
                offers.push(next::Offer { way: i, rival: s.arm, gap: s.gap.mean, part, held: held as f64, cost: self.cost(i) });
            }
        }
        // Nobody has looked at these: a value from their equity, as uncertain
        // as that is.
        let (value, known) = (t.level(lead, MP).mean, t.prior.len());
        for (j, c) in self.unseen.iter().take(NEW).enumerate() {
            let (guess, open) = self.known.guess(c);
            let part = next::Part { open, each: (TYPICAL_SD[MP] * t.scale).powi(2), worlds: 0. };
            offers.push(next::Offer { way: 0, rival: known + j, gap: value - guess, part, held: 0., cost: self.cost(0) });
        }
        let choice = next::choose(&ways, &offers)?;
        let (mut arms, mut new): (Vec<usize>, Vec<usize>) = choice.rivals.iter().partition(|&&r| r < known);
        arms.push(lead);
        // From the back, so that the places of the others stand.
        new.sort_unstable();
        arms.extend(new.into_iter().rev().map(|r| self.admit(r - known)));
        Some((choice.way, choice.worlds as u64, arms))
    }

    /// Takes move `j` of those nobody has looked at into the table.
    fn admit(&mut self, j: usize) -> usize {
        let c = self.unseen.remove(j).expect("a move to look at");
        let line = self.known.unvalued(&c);
        self.known.hear(line)
    }

    /// A first look at a way or at moves that have had none, or more for those
    /// that had least, once it is cheap beside all that was done: whatever
    /// they seem worth, nothing is left out for good.
    fn look(&mut self, order: &[Standing]) -> Option<Piece> {
        let lead = order[0].arm;
        let done: f64 = self.known.table.layers.iter().enumerate().map(|(i, l)| self.cost(i) * l.rollouts as f64).sum();
        let near: Vec<usize> = order.iter().take(3).map(|s| s.arm).collect();
        for i in 1..self.known.table.layers.len() {
            let to = self.least(i).min(LOOK);
            if self.held(i, lead) == 0 && next::cheap(self.cost(i) * (near.len() as u64 * to) as f64, done) {
                return Some((i, to, near));
            }
        }
        let new = self.unseen.len().min(NEW);
        if new > 0 && next::cheap(self.cost(0) * (new as u64 * LOOK) as f64, done) {
            return Some((0, LOOK, (0..new).map(|_| self.admit(0)).collect()));
        }
        // Twice as many worlds for those with the fewest.
        let mut few: Vec<(u64, usize)> = order[1..].iter().map(|s| (self.held(0, s.arm), s.arm)).collect();
        few.sort_unstable();
        few.truncate(NEW);
        let to = (2 * few.first()?.0).max(LOOK).min(self.held(0, lead));
        let more: u64 = few.iter().map(|f| to.saturating_sub(f.0)).sum();
        (more > 0 && next::cheap(self.cost(0) * more as f64, done)).then(|| (0, to, few.into_iter().map(|f| f.1).collect()))
    }

    /// What most lowers the error of a shown move's own value for its cost.
    fn sharpen(&self, order: &[Standing]) -> Option<Piece> {
        let t = &self.known.table;
        let mut best: Option<(f64, usize, u64, usize)> = None;
        for s in order.iter().take(self.known.settings.multipv.clamp(1, NEW)) {
            for (i, l) in t.layers.iter().enumerate() {
                let n = self.held(i, s.arm);
                let more = self.least(i).max(n / 8);
                let each = l.sees(t.weighting(), s.arm, None, MP).map_or((2. * l.typical[MP] * t.scale).powi(2), |s| s.each);
                let open = if i == 0 { (0.4 * t.scale).powi(2) } else { (2. * l.size * t.scale).powi(2) };
                let part = next::Part { open, each, worlds: n as f64 };
                let worth = next::worth(0., part.moved((n + more) as f64), self.cost(i) * more as f64);
                if best.is_none_or(|b| worth > b.0) {
                    best = Some((worth, i, n + more, s.arm));
                }
            }
        }
        best.map(|(_, i, to, a)| (i, to, vec![a]))
    }

    /// The next wave.
    pub fn take(&mut self) -> Option<Task> {
        if self.waiting.is_empty() {
            let order = self.known.table.standings();
            self.learn(&order);
            // Most of the work goes to the choice, a part to what has had no
            // look or the least, and a part to the numbers shown.
            let (mut aim, mut piece) = (self.shares.next(|_| true), None);
            if aim == Aim::Field {
                piece = self.look(&order);
            }
            if piece.is_none() && aim != Aim::Values {
                (aim, piece) = (Aim::Choice, self.best(&order));
            }
            if piece.is_none() {
                (aim, piece) = (Aim::Values, self.sharpen(&order));
            }
            let layer = piece.as_ref()?.0;
            self.split(piece?);
            let rollouts: u64 = self.waiting.iter().map(|(_, job)| job.worlds * job.arms.len() as u64).sum();
            self.shares.give(aim, rollouts as f64 * self.cost(layer));
        }
        self.waiting.pop_front()
    }

    /// A piece, or the start of a long one, as waves the card likes. Moves
    /// behind the others catch up on the worlds they miss, and the matched ones
    /// come along in every way.
    fn split(&mut self, (layer, to, arms): Piece) {
        let rows = self.rows(layer);
        let mut behind: Vec<(u64, usize)> = arms.into_iter().chain(self.known.table.matched.iter().copied()).map(|a| (self.held(layer, a), a)).filter(|b| b.0 < to).collect();
        behind.sort_unstable();
        behind.dedup();
        for i in 0..behind.len() {
            let end = behind.get(i + 1).map_or(to, |b| b.0);
            let arms: Vec<usize> = behind[..=i].iter().map(|b| b.1).collect();
            let mut from = behind[i].0;
            while from < end && self.waiting.len() < WAVES {
                let worlds = ((WAVE_ROWS / (rows * arms.len())).max(1) as u64).min(end - from);
                self.waiting.push_back((layer, Job { arms: arms.clone(), from, worlds }));
                from += worlds;
            }
            for a in arms {
                self.known.table.layers[layer].arms[a].n = from;
            }
            if from < end {
                break;
            }
        }
    }
}

impl Known<'_> {
    /// How uncertain a gap was before any plain world of the net.
    fn plain_open(&self, a: usize) -> f64 {
        let (l, x) = (&self.table.prior[self.table.lead], &self.table.prior[a]);
        (l.gap_se[MP].powi(2) + x.gap_se[MP].powi(2)).max((0.05 * self.table.scale).powi(2))
    }

    /// A move's value from its equity, and how uncertain its gap is.
    fn guess(&self, c: &Candidate) -> (f64, f64) {
        let value = match_expectation::value(self.now + f64::from(c.prior), self.table.bag, 1, false);
        (value, (0.05 * self.table.scale).powi(2))
    }

    fn unvalued(&self, c: &Candidate) -> Line {
        let used = c.action.consumed();
        Line {
            action: c.action, score: c.score, leave: std::array::from_fn(|t| self.rack[t] - used[t]), equity: c.prior, worlds: 0,
            win: self.guess(c).0, win_se: 0.1, gap_se: 0.05, spread: self.now + f64::from(c.prior), spread_se: 25.,
            endgames: 0, proved: 0, exact: false, win_exact: false, spread_exact: false, no_better: false, depth: 0, pv: Vec::new(), plies: Vec::new(),
        }
    }

    fn moves(&self, arms: &[usize]) -> Vec<Candidate> {
        arms.iter().map(|&a| self.field[a].clone()).collect()
    }
}

/// Rows for one of the nets, and where the answers go. The lane waits for
/// them, and goes away if none come.
struct Order<T> {
    second: bool,
    rows: Vec<T>,
    answer: mpsc::Sender<Vec<f32>>,
}

/// An order at the card: how many of its rows have gone, and the answers.
struct Open<T> {
    order: Order<T>,
    gone: usize,
    values: Vec<f32>,
}

/// A packet on the card: its net and slot, the rows it took of each of the
/// orders for that net, from the first that is open on, and when it went.
struct Packet {
    second: bool,
    slot: usize,
    rows: usize,
    at: Instant,
}

/// Rows of all lanes, in packets as full as they come, with the next one there
/// before the card is done with the last.
struct Queue<'n, T> {
    nets: [Option<InFlight<'n, T>>; 2],
    batch: usize,
    orders: VecDeque<Open<T>>,
    sent: VecDeque<Packet>,
    idle_since: Instant,
    /// The card's seconds and rows of late, and its seconds since the last
    /// news.
    fed: (f64, f64),
    at_work: f64,
}

impl<T: Clone + Send> Queue<'_, T> {
    fn push(&mut self, order: Order<T>) {
        let values = Vec::with_capacity(order.rows.len());
        self.orders.push_back(Open { order, gone: 0, values });
    }

    /// Sends what there is to send, then waits for the oldest packet.
    fn turn(&mut self) -> Result<(), String> {
        while self.sent.len() < PACKETS {
            let Some(second) = self.orders.iter().find(|o| o.gone < o.order.rows.len()).map(|o| o.order.second) else { break };
            let left = |o: &Open<T>| if o.order.second == second { o.order.rows.len() - o.gone } else { 0 };
            // Half a packet waits for more while the card has another.
            if !self.sent.is_empty() && self.orders.iter().map(left).sum::<usize>() < self.batch / 2 {
                break;
            }
            let mut rows = Vec::with_capacity(self.batch);
            for o in &mut self.orders {
                let some = left(o).min(self.batch - rows.len());
                rows.extend_from_slice(&o.order.rows[o.gone..o.gone + some]);
                o.gone += some;
            }
            let slot = (0..PACKETS).find(|&s| self.sent.iter().all(|p| (p.second, p.slot) != (second, s))).expect("a free slot");
            let net = self.nets[usize::from(second)].as_mut().expect("the net a lane asked for");
            // One that an ended search left there.
            if !net.drain(slot, Instant::now() + WAVE_LIMIT, &mut Vec::new())? {
                return Err(late());
            }
            net.submit(slot, &rows)?;
            self.sent.push_back(Packet { second, slot, rows: rows.len(), at: Instant::now() });
        }
        let Some(packet) = self.sent.pop_front() else { return Ok(()) };
        let mut values = Vec::with_capacity(packet.rows);
        let net = self.nets[usize::from(packet.second)].as_mut().expect("the net it went to");
        if !net.drain(packet.slot, packet.at + WAVE_LIMIT, &mut values)? {
            return Err(late());
        }
        if values.len() != packet.rows || !values.iter().all(|p| (0.0..=1.0).contains(p)) {
            return Err("invalid reply scorer output".into());
        }
        let seconds = self.idle_since.max(packet.at).elapsed().as_secs_f64();
        self.idle_since = Instant::now();
        self.fed = (0.99 * self.fed.0 + seconds, 0.99 * self.fed.1 + packet.rows as f64);
        self.at_work += seconds;
        // Packets come back in the order they went, and so do the rows.
        let mut values = &values[..];
        for o in self.orders.iter_mut().filter(|o| o.order.second == packet.second) {
            let (mine, others) = values.split_at(values.len().min(o.order.rows.len() - o.values.len()));
            o.values.extend_from_slice(mine);
            values = others;
        }
        self.orders.retain_mut(|o| {
            let open = o.values.len() < o.order.rows.len();
            if !open {
                let _ = o.order.answer.send(std::mem::take(&mut o.values));
            }
            open
        });
        Ok(())
    }
}

fn late() -> String {
    format!("the device did not finish a wave in {} seconds", WAVE_LIMIT.as_secs())
}

/// A way's stream of worlds: the plain one goes on where it was.
fn stream(way: Way) -> u64 {
    let (kind, step) = match way {
        Way::Plain => return 0,
        Way::Views => (1, 0),
        Way::Longer(to) => (2, to as u64),
        Way::Wider(k) => (3, k as u64),
        Way::Thought(e) => (4, u64::from(e)),
        Way::Solved(e) => (5, u64::from(e)),
    };
    mix(kind << 32 | step)
}

fn locked<'m, 'a>(desk: &'m Mutex<Desk<'a>>) -> MutexGuard<'m, Desk<'a>> {
    desk.lock().unwrap_or_else(|p| p.into_inner())
}

/// Goes on until `limits` end it, and returns the final report.
#[allow(clippy::too_many_arguments)]
pub(super) fn run<T: Clone + Send, S: Scorer<T>>(
    rollouts: &Rollouts<'_, '_>,
    known: Known<'_>,
    limits: &Limits,
    gamma: f64,
    slots: &mut Slots<S>,
    encode: &(dyn Fn(Leaf<'_, '_>) -> T + Sync),
    long: Long<'_, T, S>,
    report: &mut dyn FnMut(&Report),
) -> Result<Report, String> {
    let Long { beside, mirror, second, load } = long;
    // The CPU starts first: loading a net can take a second.
    (beside.cpu)(0);
    if second.is_none() {
        *second = load();
    }
    let two_nets = second.is_some();
    let (settings, view) = (rollouts.settings, rollouts.view);
    let bag = known.table.bag;
    let (first, later) = (settings.reply.width_at(2, bag), settings.reply.width_at(3, bag));
    // Every legal move is in the run, unless the user named some.
    let mut unseen = if beside.every_move { shortlist(rollouts.kwg, rollouts.klv, view, usize::MAX) } else { Vec::new() };
    if view.board == [0; 225] {
        retain_distinct_openings(&mut unseen);
    }
    let unseen: VecDeque<Candidate> = unseen.into_iter().filter(|c| !known.at.contains_key(&c.action)).collect();
    let desk = Mutex::new(Desk::new(known, unseen, [first, later, settings.depth, if two_nets { 4 } else { 2 }]));
    let ended = AtomicBool::new(false);
    let rules = Lines {
        kwg: rollouts.kwg, klv: rollouts.klv, view, exchanges: slots.root_exchanges, first, later, depth: settings.depth,
        encode, mirror, two_nets, both: bag < 15, workers: rollouts.workers, stop: &ended,
        until: limits.until.unwrap_or_else(|| Instant::now() + Duration::from_secs(1 << 30)),
    };
    let reason = std::thread::scope(|scope| {
        let (orders, inbox) = mpsc::channel::<Order<T>>();
        for _ in 0..LANES {
            let (orders, desk, rules, ended) = (orders.clone(), &desk, &rules, &ended);
            scope.spawn(move || {
                // A panic here must not leave the others waiting.
                let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lane(rollouts, rules, desk, gamma, &orders)));
                let failed = match ran {
                    Ok(Ok(())) => None,
                    Ok(Err(e)) => Some(e),
                    Err(_) => Some("a lane of the analysis panicked".to_string()),
                };
                if let Some(why) = failed {
                    locked(desk).failed.get_or_insert(why);
                }
                // One lane that ends, ends them all.
                ended.store(true, Relaxed);
            });
        }
        drop(orders);
        let (mut heard, mut news, mut reason) = (0, Instant::now(), None);
        let queue = RefCell::new(Queue {
            nets: [Some(pipe(slots, settings.valuation)), second.as_mut().map(|s| pipe(s, settings.valuation))],
            batch: settings.batch, orders: VecDeque::new(), sent: VecDeque::new(), idle_since: Instant::now(), fed: (0., 0.), at_work: 0.,
        });
        let mut look = |reason: &mut Option<&'static str>| {
            if ended.load(Relaxed) {
                return;
            }
            if limits.stop.load(Relaxed) {
                *reason = Some("stop");
            } else if limits.until.is_some_and(|u| Instant::now() >= u) {
                *reason = Some("movetime");
            } else if news.elapsed() >= NEWS {
                let mut d = locked(&desk);
                let mut q = queue.borrow_mut();
                if q.fed.1 > 0. {
                    d.row = q.fed.0 / q.fed.1;
                }
                d.busy = (0.95 * d.busy + 0.05 * std::mem::take(&mut q.at_work) / news.elapsed().as_secs_f64()).max(0.05);
                drop(q);
                if let Some((number, r)) = (beside.cpu)(heard) {
                    heard = number;
                    // Not before it knows more than the opening did.
                    if r.lines[0].worlds >= settings.opening.lines[0].worlds.max(1) {
                        for l in r.lines.iter().filter(|l| l.worlds > 0) {
                            d.known.hear(l.clone());
                        }
                        let Desk { known, unseen, .. } = &mut *d;
                        unseen.retain(|c| !known.at.contains_key(&c.action));
                        known.cpu = Some(r);
                        d.changed = true;
                    }
                }
                if std::mem::take(&mut d.changed) {
                    if limits.threshold_z.is_some() {
                        let order = d.known.table.standings();
                        *reason = d.known.over(limits, &order);
                    }
                    let shown = d.known.report(None);
                    drop(d);
                    report(&shown);
                }
                news = Instant::now();
            }
            if reason.is_some() {
                ended.store(true, Relaxed);
            }
        };
        loop {
            look(&mut reason);
            let mut queue = queue.borrow_mut();
            if queue.orders.is_empty() {
                match inbox.recv_timeout(Duration::from_millis(10)) {
                    Ok(o) => queue.push(o),
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
            inbox.try_iter().for_each(|o| queue.push(o));
            if ended.load(Relaxed) {
                // Their lanes see that nobody answers. What is on the card is
                // collected by whoever uses it next.
                queue.orders.clear();
                queue.sent.clear();
            } else if let Err(why) = queue.turn() {
                locked(&desk).failed.get_or_insert(why);
                ended.store(true, Relaxed);
            }
        }
        reason
    });
    let mut desk = desk.into_inner().unwrap_or_else(|p| p.into_inner());
    match desk.failed.take() {
        Some(why) => Err(why),
        None => Ok(desk.known.report(reason.or(Some("stop")))),
    }
}

/// Takes one wave after another until the search ends.
fn lane<T: Clone + Send>(
    rollouts: &Rollouts<'_, '_>,
    rules: &Lines<'_, '_, T>,
    desk: &Mutex<Desk<'_>>,
    gamma: f64,
    orders: &mpsc::Sender<Order<T>>,
) -> Result<(), String> {
    let (waited, judged) = (Cell::new(Duration::ZERO), Cell::new(0usize));
    let ask = |second: bool, rows: Vec<T>| {
        let (began, n) = (Instant::now(), rows.len());
        let (answer, values) = mpsc::channel();
        let got = orders.send(Order { second, rows, answer }).ok().and_then(|()| values.recv().ok());
        waited.set(waited.get() + began.elapsed());
        judged.set(judged.get() + n);
        got
    };
    while !rules.stop.load(Relaxed) {
        let next = {
            let mut d = locked(desk);
            d.take().map(|t| (d.known.table.layers[t.0].way, d.known.moves(&t.1.arms), t))
        };
        let Some((way, arms, (layer, job))) = next else {
            std::thread::sleep(Duration::from_millis(5));
            continue;
        };
        let began = Instant::now();
        waited.set(Duration::ZERO);
        judged.set(0);
        let control = rollouts.control.filter(|_| way == Way::Plain);
        let share = control.map_or(1, |c| c.share);
        let dealt: Vec<_> = (0..job.worlds).map(|w| rollouts.deals.world(rollouts.view, rollouts.salt, stream(way), job.from + w, share)).collect();
        let leaves: Vec<TracedLeave> = dealt.iter().map(|w| w.leave).collect();
        let mut all: Vec<_> = dealt.iter().map(|w| w.deals[0]).collect();
        let n = all.len();
        let (lessons, log_w) = {
            let work = || rules.play(&ask, way, &arms, &all);
            match rollouts.deals.weigher {
                Some(weigher) => weigher.overlap(&leaves, Some(rules.until), work),
                None => (work(), Some(vec![0.; n])),
            }
        };
        let (Some(lessons), Some(log_w)) = (lessons?, log_w) else { return Ok(()) };
        // A longer line shows what shorter ones would, but in worlds of its
        // own: only its own way learns.
        let mut rows = lessons.into_iter().find(|l| l.0 == way).expect("a lesson of its own").1;
        if let Some(c) = control {
            all.extend(dealt.iter().flat_map(|w| &w.deals[1..]));
            let go = || !rules.stop.load(Relaxed);
            let Some(prices) = control::prices_while(rollouts.kwg, rollouts.klv, rollouts.view, &arms, &all, rollouts.workers, &go, c.stage) else {
                return Ok(());
            };
            for (j, value) in rows.iter_mut().enumerate() {
                value[MP] += c.corrects(&prices, j, n, arms.len());
            }
        }
        let weights: Vec<[f64; 2]> = log_w.iter().map(|&w| [weight(w, gamma), weight(w, 1.)]).collect();
        let spent = began.elapsed().saturating_sub(waited.get()).as_secs_f64();
        let mut d = locked(desk);
        d.known.table.layers[layer].spent += spent;
        d.known.table.layers[layer].rows += judged.get() as u64;
        d.known.table.add(layer, &job, &rows, &weights);
        d.changed = true;
    }
    Ok(())
}

impl Control {
    /// What the control variate adds to rollout `j` (world by world, `width`
    /// moves) of `n` worlds. `prices` has the net's own deals first, then
    /// each world's others.
    pub(super) fn corrects(self, prices: &[[f64; 2]], j: usize, n: usize, width: usize) -> f64 {
        let (world, a) = (j / width, j % width);
        let own = prices[j][self.column];
        let others: f64 = (0..self.share - 1).map(|k| prices[(n + world * (self.share - 1) + k) * width + a][self.column]).sum();
        control::ControlStats::BETA * ((own + others) / self.share as f64 - own)
    }
}
