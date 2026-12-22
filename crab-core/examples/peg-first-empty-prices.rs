//! Read frozen public pairs on stdin. Each output preserves the 96 matched prices.
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{View, cutoff, depletion::first_empty, shortlist},
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, BufRead},
    time::{Duration, Instant},
};

#[derive(Deserialize)]
struct Placement {
    place: [u16; 7],
    score: i32,
}

#[derive(Deserialize)]
struct Root {
    seed: u64,
    leg: usize,
    ply: usize,
    bag: usize,
    board: Vec<u8>,
    rack: Rack,
    unseen: Rack,
    scores: [i32; 2],
    scoreless: u8,
    opponent_rack_size: usize,
    source_sha256: String,
    control: Placement,
    challenger: Placement,
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert_eq!(args.len(), 3, "peg-first-empty-prices KWG KLV THREADS");
    let bytes = fs::read(&args[0]).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        "950492fe8d4c75ad5e595c756d10c5ec671a711fe5b21a5dd05eef63b21d688f"
    );
    let lex = Kwg::from_bytes(&bytes).unwrap();
    lex.word_map();
    let klv = Klv::from_bytes(&fs::read(&args[1]).unwrap()).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args[2].parse().unwrap())
        .build()
        .unwrap();
    for line in io::stdin().lock().lines() {
        let r: Root = serde_json::from_str(&line.unwrap()).unwrap();
        let v = View {
            board: r.board.try_into().unwrap(),
            rack: r.rack,
            unseen: r.unseen,
            scores: r.scores,
            opponent_rack_size: r.opponent_rack_size,
            scoreless: r.scoreless,
            last: None,
        };
        assert_eq!(
            v.unseen.iter().map(|&n| usize::from(n)).sum::<usize>(),
            r.bag + r.opponent_rack_size
        );
        let field = shortlist(&lex, &klv, &v, 64);
        let moves = [&r.control, &r.challenger].map(|p| {
            field
                .iter()
                .find(|c| c.action == Action::Place(p.place) && c.score == p.score)
                .expect("frozen placement absent")
        });
        let left = moves.map(|c| {
            r.bag
                - c.action
                    .consumed()
                    .iter()
                    .map(|&n| usize::from(n))
                    .sum::<usize>()
        });
        assert!(left.iter().all(|&n| n >= 2));
        let hash = Sha256::digest(format!(
            "peg-first-empty-rank-v1/{}/{}/{}",
            r.seed, r.leg, r.ply
        ));
        let tape = u64::from_be_bytes(hash[..8].try_into().unwrap());
        let rows = first_empty::compare(&lex, &klv, &v, moves, tape, 96, 16_384, &pool);
        let reference = cutoff::search_deep_field(
            &lex,
            &klv,
            &v,
            moves.map(Clone::clone).into(),
            tape,
            Instant::now() + Duration::from_secs(60),
            96,
            &pool,
        );
        assert_eq!(reference.rounds, 96);
        for (i, c) in moves.iter().enumerate() {
            let actual = reference
                .candidates
                .iter()
                .find(|x| x.action == c.action)
                .unwrap();
            let mean = rows.iter().map(|p| p.native[i]).sum::<f64>() / 96.;
            assert!(
                (actual.mean - mean).abs() < 1e-10,
                "ordinary D6 price {} != {mean}",
                actual.mean
            );
        }
        let prices: Vec<_> = rows
            .iter()
            .map(|p| json!([p.native, p.empty, p.same]))
            .collect();
        println!(
            "{}",
            json!({"seed":r.seed,"leg":r.leg,"ply":r.ply,"source_sha256":r.source_sha256,
            "tape":tape,"bag":r.bag,"left":left,"prices":prices})
        );
    }
}
