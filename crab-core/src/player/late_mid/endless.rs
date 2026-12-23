//! An analysis of the late middle game: it goes on for as long as it is let.
//!
//! A turn plans a pass, waits for all of it, and ends once its move is
//! settled. Here nothing is ever settled and no thread waits for another. More
//! work is given out as soon as the queue runs low, and an answer counts as it
//! comes: one rack at the most careful levels can take a thread minutes.
//!
//! What is done next is [`next`]'s choice among every level and every move,
//! priced in seconds as they are measured. Levels go on far past those of a
//! turn, each with twice the replies on twice the splits and with eight times
//! the nodes for an empty bag. Racks are summed up in blocks ([`RACKS`]), so
//! an hour takes no more room than a minute.
use super::{Arm, DEPTH, RACKS, Report, Search, Task};
use crate::player::next::{self, Aim, Offer, Part, Seen, Shares, Way};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};

/// Rivals whose gaps are priced at every level.
const RIVALS: usize = 48;
/// Moves whose own values are made sharper, and racks of a move's first look.
const SHOWN: usize = 5;
const LOOK: usize = 4;
/// Seconds of a play-out before any was timed.
const PLAYOUT: f64 = 50e-6;
/// The least and the most work given out at a time, in seconds of every
/// thread; between them it is a share of all that was done.
const PIECE: [f64; 2] = [0.005, 0.25];
const SHARE: f64 = 1. / 256.;
/// A rack that takes longer than so many seconds is a long one. Half of the
/// threads at most are at those, so that the others go on bringing news.
const LONG: f64 = 0.5;
/// The longest without news, and the shortest time between two reports.
const NEWS: Duration = Duration::from_millis(200);
const SOON: Duration = Duration::from_millis(20);

/// What has been given out.
struct Given {
    /// Every move's racks, with those under way.
    asked: Vec<[usize; DEPTH]>,
    /// The tasks under way: move, level and first rack.
    places: HashMap<usize, (usize, usize, usize)>,
    number: usize,
    /// Long racks that wait for their turn, and the numbers of those under way.
    later: VecDeque<Task>,
    long: HashSet<usize>,
    /// Racks timed at each level and their seconds: moves that leave tiles in
    /// the bag, and those that take them all.
    timed: [[(f64, f64); 2]; DEPTH],
    shares: Shares,
    /// Seconds of all work so far, by what it should take.
    work: f64,
}

/// Racks some of the moves should have at a level.
type Targets = (usize, Vec<(usize, usize)>);

impl Search<'_> {
    /// Until it is stopped.
    pub(super) fn go_on(&mut self, on_pass: &mut impl FnMut(&Report)) {
        let threads = self.settings.threads.max(1);
        let far = self.start + Duration::from_secs(1 << 30);
        let mut given = Given {
            asked: vec![[0; DEPTH]; self.arms.len()], places: HashMap::new(), number: 0, later: VecDeque::new(), long: HashSet::new(), timed: [[(0., 0.); 2]; DEPTH], shares: Shares::default(), work: 0.,
        };
        // Half of the last tasks given must last until the next are chosen.
        let mut low = threads;
        let mut told: Option<Instant> = None;
        loop {
            if self.crew.waiting() < low {
                let piece = (given.work * SHARE).clamp(PIECE[0] * threads as f64, PIECE[1] * threads as f64);
                let tasks = self.choose(&mut given, piece);
                let (long, short): (Vec<Task>, Vec<Task>) = tasks.into_iter().partition(|t| self.is_long(&given, t.arm, t.level));
                low = threads.max(short.len() / 2);
                given.later.extend(long);
                for task in short {
                    self.give(&mut given, task);
                }
            }
            while given.long.len() < threads.div_ceil(2) && let Some(task) = given.later.pop_front() {
                given.long.insert(given.number);
                self.give(&mut given, task);
            }
            let news = Instant::now() + NEWS;
            let mut heard = false;
            loop {
                match self.crew.next(news, || self.over(news)) {
                    Some((number, done)) => {
                        heard = true;
                        let place = given.places.remove(&number).expect("a task under way");
                        given.long.remove(&number);
                        if let Some(cells) = &done.cells {
                            let timed = &mut given.timed[place.1][usize::from(self.drains(place.0))];
                            timed.0 += cells.len() as f64;
                            timed.1 += done.time.as_secs_f64();
                        }
                        self.merge(place, done);
                    }
                    None if self.over(far) => {
                        self.job.halt.store(true, Relaxed);
                        while let Some((number, done)) = self.crew.ready() {
                            self.merge(given.places[&number], done);
                        }
                        self.rank();
                        return;
                    }
                    None => break,
                }
                if self.crew.waiting() < low {
                    break;
                }
            }
            while let Some((number, done)) = self.crew.ready() {
                let place = given.places.remove(&number).expect("a task under way");
                given.long.remove(&number);
                self.merge(place, done);
            }
            if heard {
                self.rank();
                self.passes += 1;
            }
            self.spent = given.work / PLAYOUT;
            self.post(false);
            if told.is_none_or(|t| t.elapsed() >= SOON) {
                on_pass(&self.report(false));
                told = Some(Instant::now());
            }
        }
    }

    /// How far each level's term lies apart between two moves, from every
    /// move tried. At the careful levels a few racks have far more noise than
    /// that, so a move counts by how well its noise lets it be seen
    /// ([`next::learn`]).
    pub(super) fn learn_all(&mut self) {
        let cells: Vec<[usize; DEPTH]> = self.arms.iter().map(Arm::cells).collect();
        for level in 0..DEPTH {
            let usual = self.levels[level].apart * self.swing();
            let seen = (0..self.arms.len()).filter(|&i| i != self.lead && cells[i][level] > 0).filter_map(|i| {
                let expected = self.expected(i, self.lead, level);
                let (n, each) = self.pair(i, self.lead, level);
                // Moves far behind say nothing about those in question.
                (n > 0 && (level > 0 || expected > -0.2 * self.swing()))
                    .then(|| Seen { mean: self.arms[i].mean[level] - self.arms[self.lead].mean[level] - expected, noise: each / n as f64 })
            });
            let apart = next::learn(usual, seen);
            self.apart[level] = apart * apart;
        }
    }

    fn give(&self, given: &mut Given, task: Task) {
        given.places.insert(given.number, (task.arm, task.level, task.from));
        self.crew.give(given.number, task);
        given.number += 1;
    }

    fn is_long(&self, given: &Given, arm: usize, level: usize) -> bool {
        self.seconds(given, arm, level) > LONG
    }

    /// Whether more work may be chosen at a level: not at a long one while
    /// enough of those wait.
    fn open(&self, given: &Given, level: usize) -> bool {
        given.later.len() < self.settings.threads.max(1) || !self.is_long(given, self.lead, level)
    }

    /// Seconds one rack of `arm` takes at a level.
    fn seconds(&self, given: &Given, arm: usize, level: usize) -> f64 {
        const USUAL: f64 = 4.;
        let kind = usize::from(self.drains(arm));
        let (racks, seconds) = given.timed[level][kind];
        (USUAL * self.levels[level].cost[kind] * PLAYOUT + seconds) / (USUAL + racks)
    }

    /// About `piece` seconds of work for one thread.
    fn choose(&self, given: &mut Given, piece: f64) -> Vec<Task> {
        let before = given.asked.clone();
        let mut order: Vec<usize> = (0..self.arms.len()).filter(|&i| i != self.lead).collect();
        order.sort_by(|&i, &j| self.arms[i].gap.total_cmp(&self.arms[j].gap).then(i.cmp(&j)));
        let end = given.work + piece;
        if given.number == 0 {
            // However clear it looks, a few moves are played out once.
            let first = self.levels[0].first;
            let targets = (0..self.arms.len().min(8)).chain([self.lead]).map(|i| (i, first)).collect();
            self.ask(given, (0, targets));
        }
        while given.work < end {
            let look = self.first_look(given, &order);
            let aim = given.shares.next(|aim| aim != Aim::Field || !order.is_empty());
            // No choice takes more than a part of it, so that the others are
            // made on what the first will bring.
            let part = piece / 4.;
            let targets = look.or_else(|| match aim {
                Aim::Choice => self.for_the_choice(given, &order, part),
                Aim::Values => None,
                Aim::Field => self.for_the_field(given, &order, part),
            });
            let targets = targets.unwrap_or_else(|| self.for_the_values(given, &order, part));
            let work = self.ask(given, targets);
            given.shares.give(aim, work);
        }
        let mut tasks = Vec::new();
        for level in (0..DEPTH).rev() {
            for (arm, (from, to)) in before.iter().zip(&given.asked).map(|(b, a)| (b[level], a[level])).enumerate() {
                let size = if level == 0 { 16.max((to - from).div_ceil(256)) } else { 1 };
                tasks.extend((from..to).step_by(size).map(|at| Task { arm, level, from: at, to: to.min(at + size) }));
            }
        }
        tasks
    }

    /// Takes the targets down, and says how much work they are.
    fn ask(&self, given: &mut Given, (level, targets): Targets) -> f64 {
        let mut work = 0.;
        for (arm, to) in targets {
            let to = RACKS.whole(to as u64) as usize;
            let more = to.saturating_sub(given.asked[arm][level]);
            work += more as f64 * self.seconds(given, arm, level);
            given.asked[arm][level] += more;
        }
        given.work += work;
        work
    }

    /// Racks that `part` seconds pay for at a level, for so many moves.
    fn room(&self, given: &Given, level: usize, part: f64, moves: usize) -> usize {
        ((part / (moves as f64 * self.seconds(given, self.lead, level))) as usize).max(self.levels[level].first)
    }

    /// A level the leader was never tried on, once a look at it is cheap.
    fn first_look(&self, given: &Given, order: &[usize]) -> Option<Targets> {
        let close = || order.iter().copied().take(2).chain([self.lead]);
        (1..DEPTH).filter(|&l| given.asked[self.lead][l] == 0 && self.open(given, l)).find_map(|level| {
            let n = self.levels[level].first;
            let look: f64 = close().map(|i| n as f64 * self.seconds(given, i, level)).sum();
            next::cheap(look, given.work).then(|| (level, close().map(|i| (i, n)).collect()))
        })
    }

    /// The work that lowers the expected loss of playing the leader the most.
    fn for_the_choice(&self, given: &Given, order: &[usize], part: f64) -> Option<Targets> {
        // Batches are priced up to this many times the least.
        const BULK: f64 = 8192.;
        let asked = |arm: usize, level: usize| given.asked[arm][level];
        let mut offers = Vec::new();
        let ways: Vec<Way> = (0..DEPTH).map(|level| {
            let held = asked(self.lead, level);
            offers.extend(order.iter().take(RIVALS).filter(|_| self.open(given, level)).map(|&i| {
                let mine = asked(i, level);
                Offer {
                    way: level,
                    rival: i,
                    gap: self.arms[i].gap,
                    part: Part { open: self.apart(level), each: self.arms[i].noise[level], worlds: mine.min(held) as f64 },
                    held: mine as f64,
                    cost: self.seconds(given, i, level),
                }
            }));
            let least = self.levels[level].first.max(held / 8) as f64;
            Way { lead: held as f64, cost: self.seconds(given, self.lead, level), batch: [least, least * BULK] }
        }).collect();
        let choice = next::choose(&ways, &offers)?;
        let (level, most) = (choice.way, self.room(given, choice.way, part, choice.rivals.len() + 1));
        let worlds = choice.worlds as usize;
        let top = worlds.max(asked(self.lead, level)).min(asked(self.lead, level) + most);
        let targets: Vec<(usize, usize)> = choice.rivals.iter().map(|&i| (i, worlds.min(top).min(asked(i, level) + most))).chain([(self.lead, top)])
            .filter(|&(i, to)| to > asked(i, level)).collect();
        (!targets.is_empty()).then_some((level, targets))
    }

    /// The work that takes the most off the error of a value shown. The leader
    /// goes along: the others are measured against it.
    fn for_the_values(&self, given: &Given, order: &[usize], part: f64) -> Targets {
        let shown = || [self.lead].into_iter().chain(order.iter().copied().take(SHOWN - 1));
        let more = |arm: usize, level: usize| self.levels[level].first.max(given.asked[arm][level] / 8);
        let worth = |arm: usize, level: usize| {
            let asked = given.asked[arm][level] as f64;
            let open = if level == 0 { 0.04 } else { self.apart(level) };
            let p = Part { open, each: self.levels[level].noise.powi(2), worlds: asked };
            let more = more(arm, level) as f64;
            next::worth(0., p.moved(asked + more), more * self.seconds(given, arm, level))
        };
        let (_, arm, level) = shown().flat_map(|i| (0..DEPTH).map(move |l| (i, l))).filter(|&(_, l)| self.open(given, l)).map(|(i, l)| (worth(i, l), i, l))
            .max_by(|a, b| a.0.total_cmp(&b.0)).expect("the leader is shown");
        let to = given.asked[arm][level] + more(arm, level).min(self.room(given, level, part, 2));
        (level, [arm, self.lead].into_iter().filter(|&i| to > given.asked[i][level]).map(|i| (i, to)).collect())
    }

    /// More first-level racks for the moves that have the fewest.
    fn for_the_field(&self, given: &Given, order: &[usize], part: f64) -> Option<Targets> {
        let asked = |i: usize| given.asked[i][0];
        let least = order.iter().map(|&i| asked(i)).min()?;
        let to = (2 * least).max(LOOK).min(asked(self.lead));
        let mut left = part;
        let targets: Vec<(usize, usize)> = order.iter().map(|&i| (i, to)).filter(|&(i, to)| to > asked(i)).take_while(|&(i, to)| {
            let some = left > 0.;
            left -= (to - asked(i)) as f64 * self.seconds(given, i, 0);
            some
        }).collect();
        (!targets.is_empty()).then_some((0, targets))
    }
}
