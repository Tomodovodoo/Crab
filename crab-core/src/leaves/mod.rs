//! Leave values for any word list: what the tiles kept after a move are worth.
//!
//! A leave is worth what a rack that holds it goes on to score, above what an
//! average rack scores on the same turn. "Score" is the best static equity, so
//! it counts the next leave as well, and the table solves an equation with
//! itself on both sides. `generate` solves it in rounds, each with the table
//! of the round before.
//!
//! Boards come from fast static games. On every board several whole racks are
//! tried, drawn from the tiles that are not on it. Of a few random racks the
//! one tried least so far is taken, so all 3.2 million racks get looked at,
//! not only the common ones. The odds of drawing each rack are known exactly,
//! and turn the racks' averages into the leaves' (`solve`). That is why a rare
//! leave is measured nearly as well as a common one.
mod built_in;
mod play;
mod ranks;
mod solve;

pub use play::{Comparison, compare};

use crate::{
    klv::{self, Klv},
    movegen::{Kwg, words::best_klv},
    player::Rng,
};
use play::{Game, pick};
use ranks::Ranks;
use std::{
    sync::{
        OnceLock,
        atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

/// Share of the time each round gets. The first only has to give a table good
/// enough to play by; the racks of the others count together.
const ROUNDS: [f64; 3] = [0.06, 0.24, 0.7];
/// Racks tried on one board, and random racks each is chosen from.
const RACKS_A_BOARD: usize = 16;
const CHOICES: usize = 8;
/// A round that was cut short with fewer racks than this gives no table.
const ENOUGH: u64 = 200_000;
/// Fixed point of the summed equities.
const UNIT: f32 = 256.;

/// The table for a word list that has none of its own. It values single tiles
/// and pairs, fitted to a table made here from a public-domain list.
pub fn fallback() -> Klv {
    static TABLE: OnceLock<Klv> = OnceLock::new();
    TABLE.get_or_init(|| Klv::from_bytes(&klv::encode(built_in::value)).expect("the built-in leave table")).clone()
}

pub struct Settings {
    pub time: Duration,
    pub threads: usize,
    pub seed: u64,
    /// Boards count while the bag holds at least this many tiles.
    pub lowest_bag: usize,
}

pub struct Progress {
    /// Rounds count from 1.
    pub round: usize,
    pub rounds: usize,
    /// Racks tried so far, in all rounds.
    pub racks: u64,
    pub elapsed: Duration,
}

/// What a round has seen.
struct Tally {
    /// By rack number: how often it was tried, and its equities above `level`.
    tried: Vec<AtomicU32>,
    sums: Vec<AtomicI64>,
    squares: AtomicU64,
    /// By tiles in the bag: number and sum of the equities of random racks.
    turns: Vec<(AtomicU64, AtomicI64)>,
    racks: AtomicU64,
}

impl Tally {
    fn new(ranks: &Ranks) -> Self {
        Self {
            tried: (0..ranks.len(7)).map(|_| AtomicU32::new(0)).collect(),
            sums: (0..ranks.len(7)).map(|_| AtomicI64::new(0)).collect(),
            squares: AtomicU64::new(0),
            turns: (0..87).map(|_| Default::default()).collect(),
            racks: AtomicU64::new(0),
        }
    }
}

/// A leave table for the word list, as a KLV2 file, in `settings.time` and a
/// few seconds. `stop` ends it early with what it has: the last round's table,
/// or `None` within the first round's first 200,000 racks.
pub fn generate(kwg: &Kwg, settings: &Settings, stop: &AtomicBool, mut progress: impl FnMut(&Progress)) -> Option<Vec<u8>> {
    kwg.word_map();
    let start = Instant::now();
    let ranks = Ranks::new();
    let mut klv = fallback();
    let mut level = [0f32; 87];
    let mut table = None;
    let mut share = 0.;
    let mut racks = 0;
    let mut tally = Tally::new(&ranks);
    for (round, part) in ROUNDS.iter().enumerate() {
        share += part;
        let end = start + settings.time.mul_f64(share);
        if round == 1 {
            racks = tally.racks.load(Relaxed);
            tally = Tally::new(&ranks);
        }
        let before = tally.racks.load(Relaxed);
        // A slow computer needs longer for a round than its share, and takes
        // the time from the rounds after it.
        let enough = || tally.racks.load(Relaxed) - before >= ENOUGH;
        let done = || {
            let now = Instant::now();
            stop.load(Relaxed) || now >= start + settings.time || now >= end && enough()
        };
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..settings.threads.max(1) as u64)
                .map(|n| {
                    let rng = Rng::new(settings.seed ^ ((round as u64 + 1) << 32 | (n + 1)).wrapping_mul(0xd6e8feb86659fd93));
                    let (klv, ranks, level, tally) = (&klv, &ranks, &level, &tally);
                    scope.spawn(move || try_racks(kwg, klv, ranks, level, tally, rng, settings.lowest_bag, &done))
                })
                .collect();
            let mut told = Instant::now();
            while !workers.iter().all(|w| w.is_finished()) {
                std::thread::sleep(Duration::from_millis(50));
                if told.elapsed() >= Duration::from_millis(500) {
                    told = Instant::now();
                    progress(&Progress { round: round + 1, rounds: ROUNDS.len(), racks: racks + tally.racks.load(Relaxed), elapsed: start.elapsed() });
                }
            }
        });
        if !enough() {
            break;
        }
        for (level, (n, sum)) in level.iter_mut().zip(&tally.turns) {
            if n.load(Relaxed) > 0 {
                *level = (sum.load(Relaxed) as f64 / n.load(Relaxed) as f64 / f64::from(UNIT)) as f32;
            }
        }
        let values = solve::solve(&ranks, &tally);
        let bytes = klv::encode(|leave| {
            let size = leave.iter().map(|&n| usize::from(n)).sum();
            values[size][ranks.of(leave, size)]
        });
        klv = Klv::from_bytes(&bytes).expect("a table just written");
        table = Some(bytes);
        if stop.load(Relaxed) {
            break;
        }
    }
    table
}

/// Play static games until `done`, and try racks on each of their boards.
fn try_racks(kwg: &Kwg, klv: &Klv, ranks: &Ranks, level: &[f32; 87], tally: &Tally, mut rng: Rng, lowest_bag: usize, done: &(impl Fn() -> bool + Sync)) {
    let mut pool = Vec::with_capacity(100);
    while !done() {
        let mut game = Game::new(kwg, &mut rng);
        while !game.over && game.bag.len() >= lowest_bag {
            let bag = game.bag.len();
            pool.clone_from(&game.bag);
            for rack in &game.racks {
                for (tile, &n) in rack.iter().enumerate() {
                    pool.extend(std::iter::repeat_n(tile as u8, usize::from(n)));
                }
            }
            let mut squares = 0f64;
            for i in 0..RACKS_A_BOARD {
                let mut draw = || {
                    let mut rack = [0; 27];
                    for at in 0..7 {
                        let from = at + pick(&mut rng, pool.len() - at);
                        pool.swap(at, from);
                        rack[usize::from(pool[at])] += 1;
                    }
                    let rank = ranks.of(&rack, 7);
                    (tally.tried[rank].load(Relaxed), rank, rack)
                };
                // The first rack is a plain random one, and measures the turn.
                let choices = if i == 0 { 1 } else { CHOICES };
                let (_, rank, rack) = (0..choices).map(|_| draw()).min_by_key(|c| c.0).expect("one rack at least");
                let equity = best_klv(&game.prepared, &rack, bag, klv).equity;
                if i == 0 {
                    let (n, sum) = &tally.turns[bag];
                    n.fetch_add(1, Relaxed);
                    sum.fetch_add((equity * UNIT) as i64, Relaxed);
                }
                let above = equity - level[bag];
                tally.tried[rank].fetch_add(1, Relaxed);
                tally.sums[rank].fetch_add((above * UNIT) as i64, Relaxed);
                squares += f64::from(above * above);
            }
            tally.squares.fetch_add(squares as u64, Relaxed);
            tally.racks.fetch_add(RACKS_A_BOARD as u64, Relaxed);
            let top = game.best(klv);
            game.play(top.action, top.score, &mut rng);
        }
    }
}

#[cfg(test)]
mod tests;
