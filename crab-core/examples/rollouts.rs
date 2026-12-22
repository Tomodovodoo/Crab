//! Times complete rollout worlds of the shortlist search on
//! recorded test-split corpus positions with tiles in the bag.
//! Usage: rollouts KWG KLV2 MANIFEST [ROUNDS_PER_WORKER] [STRIDE] [REPEATS] [WORKERS]
//!
//! Every searched position uses the default 16-candidate, two-ply search with
//! a fixed seed and at most ROUNDS sampled worlds. A world is one sampled
//! opponent rack and bag order shared by every surviving candidate. The
//! checksum covers each choice, round count and candidate mean, so two builds
//! that print the same checksum made identical decisions.
use crab_core::{
    Rack,
    klv::Klv,
    movegen::Kwg,
    player::{Config, View, choose},
    referee::DISTRIBUTION,
};
use serde::Deserialize;
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[derive(Deserialize)]
struct Manifest {
    games: Vec<Game>,
}
#[derive(Deserialize)]
struct Game {
    split: String,
    files: Vec<PathBuf>,
}
#[derive(Deserialize)]
struct Export {
    position: Position,
}
#[derive(Deserialize)]
struct Position {
    board: String,
    racks: Vec<String>,
    bag: usize,
    scores: [i32; 2],
    scoreless: u8,
}

fn board(text: &str) -> [u8; 225] {
    let mut board = [0; 225];
    for (row, line) in text.split('/').enumerate() {
        let (mut col, mut run) = (0, 0);
        for c in line.bytes() {
            if c.is_ascii_digit() {
                run = run * 10 + usize::from(c - b'0');
                continue;
            }
            col += std::mem::take(&mut run);
            board[row * 15 + col] =
                (c.to_ascii_uppercase() - b'A' + 1) | (u8::from(c.is_ascii_lowercase()) << 7);
            col += 1;
        }
        assert_eq!(col + run, 15, "row {row} of {text}");
    }
    board
}

fn rack(letters: &str) -> Rack {
    let mut r = [0; 27];
    for c in letters.bytes() {
        r[if c == b'?' { 26 } else { usize::from(c - b'A') }] += 1;
    }
    r
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let kwg = Kwg::from_bytes(&std::fs::read(&args[0]).unwrap()).unwrap();
    let klv = Klv::from_bytes(&std::fs::read(&args[1]).unwrap()).unwrap();
    let manifest_path = Path::new(&args[2]);
    let manifest: Manifest =
        serde_json::from_slice(&std::fs::read(manifest_path).unwrap()).unwrap();
    let rounds: u64 = args.get(3).map_or(32, |s| s.parse().unwrap());
    let stride: usize = args.get(4).map_or(3, |s| s.parse().unwrap());
    let repeats: usize = args.get(5).map_or(3, |s| s.parse().unwrap());
    let threads: usize = args.get(6).map_or(1, |s| s.parse().unwrap());
    assert!(threads > 0);
    kwg.word_map();
    let mut views = Vec::new();
    for game in manifest.games.iter().filter(|g| g.split == "test") {
        for file in &game.files {
            let path = manifest_path.parent().unwrap().join(file);
            let p = serde_json::from_slice::<Export>(&std::fs::read(path).unwrap())
                .unwrap()
                .position;
            if p.bag == 0 {
                continue;
            }
            let board = board(&p.board);
            let rack = rack(&p.racks[0]);
            let mut unseen = DISTRIBUTION;
            for &t in board.iter().filter(|&&t| t != 0) {
                unseen[if t & 128 != 0 { 26 } else { usize::from(t - 1) }] -= 1;
            }
            for (u, &n) in unseen.iter_mut().zip(&rack) {
                *u -= n;
            }
            let off: usize = unseen.iter().map(|&n| usize::from(n)).sum();
            views.push(View {
                board,
                rack,
                unseen,
                opponent_rack_size: off - p.bag,
                scores: p.scores,
                scoreless: p.scoreless,
                last: None,
            });
        }
    }
    let views: Vec<View> = views.into_iter().step_by(stride).collect();
    let config = Config {
        threads,
        max_rounds: rounds,
        ..Config::default()
    };
    println!(
        "{} test-split positions with tiles in the bag, {} candidates, {} plies, at most {rounds} worlds per worker, worker count {threads}",
        views.len(),
        config.candidates,
        config.plies
    );
    let mut best = f64::INFINITY;
    for repeat in 0..repeats {
        let mut hash = DefaultHasher::new();
        let (mut worlds, mut rollouts) = (0u64, 0u64);
        let start = Instant::now();
        for (i, view) in views.iter().enumerate() {
            let choice = choose(
                &kwg,
                &klv,
                view,
                &config,
                Instant::now() + Duration::from_secs(600),
                55256 + i as u64,
            );
            worlds += choice.rounds;
            for c in &choice.candidates {
                rollouts += c.samples;
                (format!("{:?}", c.action), c.samples, c.mean.to_bits()).hash(&mut hash);
            }
            (format!("{:?}", choice.action), choice.rounds).hash(&mut hash);
        }
        let seconds = start.elapsed().as_secs_f64();
        best = best.min(seconds);
        println!(
            "repeat {repeat}: {worlds} worlds, {rollouts} candidate rollouts in {seconds:.3} s, {:.1} worlds/s, {:.1} rollouts/s, checksum {:016x}",
            worlds as f64 / seconds,
            rollouts as f64 / seconds,
            hash.finish()
        );
    }
    println!("fastest repeat {best:.3} s");
}
