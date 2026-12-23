//! Checks the word-map and GADDAG best-move searches against the exhaustive
//! walk on every corpus position, then times all three on the recorded racks.
//! Usage: bestgen KWG KLV2 MANIFEST [SECONDS_PER_VARIANT]
//!
//! Each position is checked with its recorded rack and with racks redrawn
//! from the tiles off the board, including draws forced to hold a blank.
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{
        Action, Kwg, Prepared,
        best::{Best, best, exhaustive, walk},
        nonplacements,
    },
    player::static_term,
    referee::DISTRIBUTION,
};
use serde::Deserialize;
use std::{
    hint::black_box,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[derive(Deserialize)]
struct Manifest {
    games: Vec<Game>,
}
#[derive(Deserialize)]
struct Game {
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

struct Case {
    board: [u8; 225],
    rack: Rack,
    /// The other rack when the bag is empty.
    opponent: Option<Rack>,
    bag: usize,
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let kwg = Kwg::from_bytes(&std::fs::read(&args[0]).unwrap()).unwrap();
    let klv = Klv::from_bytes(&std::fs::read(&args[1]).unwrap()).unwrap();
    let manifest_path = Path::new(&args[2]);
    let manifest: Manifest =
        serde_json::from_slice(&std::fs::read(manifest_path).unwrap()).unwrap();
    let seconds: f64 = args.get(3).map_or(10.0, |s| s.parse().unwrap());
    let built = Instant::now();
    let map = kwg.word_map();
    println!("word map: {} words in {:.0} ms", map.words(), built.elapsed().as_secs_f64() * 1e3);

    let mut seed = 0x243f6a8885a308d3u64;
    let mut below = |n: usize| {
        seed = seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    };
    let mut recorded = Vec::new();
    let mut cases = Vec::new();
    for game in &manifest.games {
        for file in &game.files {
            let path = manifest_path.parent().unwrap().join(file);
            let export: Export = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            let position = export.position;
            let squares = board(&position.board);
            // Tiles off the board: both racks and the bag.
            let mut off = DISTRIBUTION;
            for &tile in squares.iter().filter(|&&t| t != 0) {
                let physical = if tile & 128 != 0 {
                    26
                } else {
                    usize::from(tile & 127) - 1
                };
                off[physical] -= 1;
            }
            let mut pool = Vec::new();
            for (tile, &n) in off.iter().enumerate() {
                pool.extend(std::iter::repeat_n(tile, usize::from(n)));
            }
            let mut own = [0u8; 27];
            for c in position.racks[0].bytes() {
                let physical = if c == b'?' { 26 } else { usize::from(c - b'A') };
                own[physical] += 1;
            }
            let size = position.racks[0].len();
            let case = |rack: Rack| {
                let mut rest = off;
                for (left, used) in rest.iter_mut().zip(rack) {
                    *left -= used;
                }
                Case {
                    board: squares,
                    rack,
                    opponent: (position.bag == 0).then_some(rest),
                    bag: position.bag,
                }
            };
            recorded.push(case(own));
            cases.push(case(own));
            for draw in 0..10usize {
                // A partial shuffle. The last two draws first take one and
                // then two blanks where the pool has them.
                let mut tiles = pool.clone();
                let mut fixed = 0;
                if draw >= 8 {
                    tiles.sort_by_key(|&t| t != 26);
                    fixed = usize::from(off[26]).min(draw - 7).min(size);
                }
                let mut rack = [0u8; 27];
                for i in 0..size {
                    if i >= fixed {
                        let j = i + below(tiles.len() - i);
                        tiles.swap(i, j);
                    }
                    rack[tiles[i]] += 1;
                }
                cases.push(case(rack));
            }
        }
    }

    let (mut ties, mut blanks, mut exchanges, mut passes, mut blank_plays, mut endgames) =
        (0, 0, 0, 0, 0, 0);
    for (i, case) in cases.iter().enumerate() {
        let prepared = Prepared::new(&kwg, &case.board);
        let term = static_term(klv.statics(case.bag), case.opponent.as_ref());
        let want = exhaustive(&prepared, &case.rack, case.bag, &term);
        let got = walk(&prepared, &case.rack, case.bag, &term);
        assert!(
            got.action == want.action
                && got.score == want.score
                && got.equity.to_bits() == want.equity.to_bits(),
            "case {i} rack {:?} bag {}: pruned {got:?}, exhaustive {want:?}",
            case.rack,
            case.bag
        );
        let got = best(&prepared, &case.rack, case.bag, &term);
        if case.bag > 0 {
            let klv_best = crab_core::movegen::words::best_klv(&prepared, &case.rack, case.bag, &klv);
            assert_eq!((klv_best.action, klv_best.score, klv_best.equity.to_bits()),
                       (want.action, want.score, want.equity.to_bits()), "KLV subset case {i}");
        }
        assert!(
            got.action == want.action
                && got.score == want.score
                && got.equity.to_bits() == want.equity.to_bits(),
            "case {i} rack {:?} bag {}: word map {got:?}, exhaustive {want:?}",
            case.rack,
            case.bag
        );
        // Count the actions sharing the top equity.
        let mut top = 0;
        let mut strongest_out = None;
        for lane in 0..30 {
            prepared.walk_lane(lane, case.rack, |action, score, leave: Rack| {
                top += usize::from(score as f32 + term(&leave) == want.equity);
                if leave == [0; 27] && strongest_out.is_none_or(|(a, s)| score > s || score == s && action < a) {
                    strongest_out = Some((action, score));
                }
            });
        }
        assert_eq!(crab_core::movegen::words::best_out(&prepared, kwg.word_map(), &case.rack),
                   strongest_out, "full-rack placement mismatch at case {i}");
        nonplacements(case.rack, case.bag, |action| {
            let mut leave = case.rack;
            if let Action::Exchange(tiles) = action {
                for (kept, n) in leave.iter_mut().zip(tiles) {
                    *kept -= n;
                }
            }
            top += usize::from(term(&leave) == want.equity)
        });
        ties += usize::from(top > 1);
        blanks += usize::from(case.rack[26] > 0);
        endgames += usize::from(case.opponent.is_some());
        match want.action {
            Action::Exchange(_) => exchanges += 1,
            Action::Pass => passes += 1,
            Action::Place(slots) => blank_plays += usize::from(slots.iter().any(|s| s & 32 != 0)),
        }
    }
    println!(
        "parity: {} decisions on {} corpus positions; walk and word-map searches both match the exhaustive action, score and equity bits on all of them",
        cases.len(),
        recorded.len()
    );
    println!(
        "coverage: {ties} with tied top equity, {blanks} racks holding a blank, {blank_plays} best plays using a blank, {exchanges} best exchanges, {passes} best passes, {endgames} empty-bag decisions"
    );

    // One rollout decision: prepare the board, then choose for the recorded rack.
    let ready: Vec<_> = recorded
        .iter()
        .map(|c| Prepared::new(&kwg, &c.board))
        .collect();
    let time = |variant: usize, prepare: bool| {
        let run = |case: &Case, prepared: &Prepared<'_>| -> Best {
            let term = static_term(klv.statics(case.bag), case.opponent.as_ref());
            match variant {
                0 => exhaustive(prepared, &case.rack, case.bag, term),
                1 => walk(prepared, &case.rack, case.bag, term),
                _ if case.bag > 0 => crab_core::movegen::words::best_klv(prepared, &case.rack, case.bag, &klv),
                _ => best(prepared, &case.rack, case.bag, term),
            }
        };
        let start = Instant::now();
        let mut decisions = 0u64;
        while start.elapsed() < Duration::from_secs_f64(seconds) {
            for (case, prepared) in recorded.iter().zip(&ready) {
                if prepare {
                    black_box(run(case, &Prepared::new(&kwg, &case.board)));
                } else {
                    black_box(run(case, prepared));
                }
            }
            decisions += recorded.len() as u64;
        }
        decisions as f64 / start.elapsed().as_secs_f64()
    };
    for (label, prepare) in [("including board preparation", true), ("search only", false)] {
        // Alternate the variants so drift on the machine affects all alike.
        let mut rates = [0.0; 3];
        for _ in 0..3 {
            for (variant, rate) in rates.iter_mut().enumerate() {
                *rate += time(variant, prepare) / 3.0;
            }
        }
        println!(
            "{label}: exhaustive {:.0}, walk {:.0}, word map {:.0} decisions/s; word map is {:.2}x walk",
            rates[0],
            rates[1],
            rates[2],
            rates[2] / rates[1]
        );
    }
}
