//! Fast static games: they supply the boards for new leave values, and
//! compare two tables.
use crate::{
    Rack,
    klv::Klv,
    movegen::{
        Action, Kwg, Prepared,
        best::{self, Best},
        words::best_klv,
    },
    player::{Rng, leave_term},
    referee::{DISTRIBUTION, VALUES},
};

/// A tile below `n`, near enough uniform for `n` up to 100.
#[inline]
pub(super) fn pick(rng: &mut Rng, n: usize) -> usize {
    (((rng.next() >> 32) * n as u64) >> 32) as usize
}

pub(super) struct Game<'k> {
    kwg: &'k Kwg,
    board: [u8; 225],
    pub prepared: Prepared<'k>,
    pub racks: [Rack; 2],
    /// Drawn from the end.
    pub bag: Vec<u8>,
    pub scores: [i32; 2],
    pub turn: usize,
    scoreless: u8,
    pub over: bool,
}

impl<'k> Game<'k> {
    pub fn new(kwg: &'k Kwg, rng: &mut Rng) -> Self {
        let mut bag: Vec<u8> = DISTRIBUTION
            .iter()
            .enumerate()
            .flat_map(|(t, &n)| std::iter::repeat_n(t as u8, usize::from(n)))
            .collect();
        for i in (1..bag.len()).rev() {
            bag.swap(i, pick(rng, i + 1));
        }
        let racks = std::array::from_fn(|_| {
            let mut rack = [0; 27];
            for tile in bag.drain(bag.len() - 7..) {
                rack[usize::from(tile)] += 1;
            }
            rack
        });
        let board = [0; 225];
        Self { kwg, board, prepared: Prepared::new(kwg, &board), racks, bag, scores: [0; 2], turn: 0, scoreless: 0, over: false }
    }

    /// The side to move's best static move.
    pub fn best(&self, klv: &Klv) -> Best {
        let rack = &self.racks[self.turn];
        if self.bag.is_empty() {
            best::best(&self.prepared, rack, 0, leave_term(klv, Some(&self.racks[1 - self.turn])))
        } else {
            best_klv(&self.prepared, rack, self.bag.len(), klv)
        }
    }

    pub fn play(&mut self, action: Action, score: i32, rng: &mut Rng) {
        if let Action::Place(slots) = action {
            for (square, tile) in crate::lanes::placed_tiles(&slots) {
                self.board[square] = tile;
            }
            crate::lanes::update_cells(self.kwg, &self.board, &mut self.prepared.cells, &slots);
        }
        let used = action.consumed();
        let rack = &mut self.racks[self.turn];
        for (kept, n) in rack.iter_mut().zip(used) {
            *kept -= n;
        }
        for _ in 0..used.iter().sum::<u8>() {
            let Some(tile) = self.bag.pop() else { break };
            rack[usize::from(tile)] += 1;
        }
        if let Action::Exchange(back) = action {
            for (tile, &n) in back.iter().enumerate() {
                for _ in 0..n {
                    // Swapped into a uniformly random place.
                    self.bag.push(tile as u8);
                    let last = self.bag.len() - 1;
                    self.bag.swap(last, pick(rng, last + 1));
                }
            }
        }
        self.scores[self.turn] += score;
        self.scoreless = if score == 0 { self.scoreless + 1 } else { 0 };
        let out = *rack == [0; 27];
        self.over = out || self.scoreless == 6;
        if self.over {
            for seat in 0..2 {
                let held: i32 = self.racks[seat].iter().zip(VALUES).map(|(&n, v)| i32::from(n) * i32::from(v)).sum();
                self.scores[seat] -= held;
                if out {
                    self.scores[self.turn] += held;
                }
            }
        }
        self.turn = 1 - self.turn;
    }
}

/// How the first of two tables did against the second.
#[derive(Clone, Copy, Debug)]
pub struct Comparison {
    pub games: u64,
    /// Points a game, and their standard error.
    pub margin: f64,
    pub margin_se: f64,
    /// Share of the games won, a draw counting half, and its standard error.
    pub wins: f64,
    pub wins_se: f64,
}

/// Fast static games between two leave tables, `pairs` deals played twice with
/// the seats changed. It ends early at `stop`.
pub fn compare(kwg: &Kwg, a: &Klv, b: &Klv, pairs: u64, threads: usize, seed: u64, stop: &(impl Fn() -> bool + Sync)) -> Comparison {
    kwg.word_map();
    let next = std::sync::atomic::AtomicU64::new(0);
    let run = || {
        let mut sums = [0f64; 5];
        while !stop() {
            let pair = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if pair >= pairs {
                break;
            }
            let (mut margin, mut wins) = (0., 0.);
            for seat in 0..2 {
                let mut rng = Rng::new(seed ^ (pair + 1).wrapping_mul(0xd6e8feb86659fd93));
                let mut game = Game::new(kwg, &mut rng);
                while !game.over {
                    let top = game.best(if game.turn == seat { a } else { b });
                    game.play(top.action, top.score, &mut rng);
                }
                let gap = game.scores[seat] - game.scores[1 - seat];
                margin += f64::from(gap) / 2.;
                wins += f64::from(gap.signum() + 1) / 4.;
            }
            for (sum, x) in sums.iter_mut().zip([1., margin, margin * margin, wins, wins * wins]) {
                *sum += x;
            }
        }
        sums
    };
    let mut sums = [0f64; 5];
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.max(1)).map(|_| scope.spawn(run)).collect();
        for worker in workers {
            for (sum, x) in sums.iter_mut().zip(worker.join().expect("a comparison thread")) {
                *sum += x;
            }
        }
    });
    let n = sums[0].max(1.);
    let mean_and_se = |sum: f64, squares: f64| {
        let mean = sum / n;
        (mean, ((squares / n - mean * mean).max(0.) / (n - 1.).max(1.)).sqrt())
    };
    let (margin, margin_se) = mean_and_se(sums[1], sums[2]);
    let (wins, wins_se) = mean_and_se(sums[3], sums[4]);
    Comparison { games: 2 * sums[0] as u64, margin, margin_se, wins, wins_se }
}
