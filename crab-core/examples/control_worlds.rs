//! Per-world D4 and D6 prices of a static root field, for offline study of
//! root allocation. CPU only.
//!
//! control_worlds IN.jsonl OUT.bin WORLDS THREADS   (CRAB_KWG and CRAB_KLV set)
//! Each input row needs `id`, `cgp` and `seed`. The index goes to stdout.
//! OUT.bin holds f32 [D4, D6] pairs, world-major, for the rows in order.
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{View, cutoff},
};
use std::io::{BufRead, Write};

/// A through Z, then blanks, as in `Rack`. Board bytes count letters from 1.
const TILES: Rack = [
    9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1, 2,
];

fn view(cgp: &str) -> View {
    let mut parts = cgp.split_whitespace();
    let mut board = [0u8; 225];
    for (r, row) in parts.next().unwrap().split('/').enumerate() {
        let (mut c, mut gap) = (0, 0);
        for b in row.bytes() {
            if b.is_ascii_digit() {
                gap = gap * 10 + usize::from(b - b'0');
                continue;
            }
            c += std::mem::take(&mut gap);
            board[r * 15 + c] = if b.is_ascii_uppercase() {
                b - b'A' + 1
            } else {
                assert!(b.is_ascii_lowercase());
                (b - b'a' + 1) | 0x80
            };
            c += 1;
        }
        assert_eq!(c + gap, 15);
    }
    let mut rack = [0u8; 27];
    let (own, other) = parts.next().unwrap().split_once('/').unwrap();
    assert!(other.is_empty());
    for b in own.bytes() {
        rack[if b == b'?' { 26 } else { usize::from(b - b'A') }] += 1;
    }
    let (a, b) = parts.next().unwrap().split_once('/').unwrap();
    let mut unseen = TILES;
    for &t in board.iter().filter(|&&t| t != 0) {
        unseen[if t & 0x80 != 0 { 26 } else { usize::from(t) - 1 }] -= 1;
    }
    for (u, r) in unseen.iter_mut().zip(rack) {
        *u -= r;
    }
    View {
        board,
        rack,
        unseen,
        opponent_rack_size: 7,
        scores: [a.parse().unwrap(), b.parse().unwrap()],
        scoreless: parts.next().unwrap().parse().unwrap(),
        last: None,
    }
}

fn name(action: Action) -> serde_json::Value {
    match action {
        Action::Place(slots) => serde_json::json!({ "place": slots }),
        Action::Exchange(r) => serde_json::json!({ "exchange": r }),
        Action::Pass => "pass".into(),
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [input, output, worlds, threads] = &args[..] else {
        panic!("control_worlds IN.jsonl OUT.bin WORLDS THREADS")
    };
    let load = |n| std::fs::read(std::env::var(n).unwrap()).unwrap();
    let lex = Kwg::from_bytes(&load("CRAB_KWG")).unwrap();
    let klv = Klv::from_bytes(&load("CRAB_KLV")).unwrap();
    let worlds: usize = worlds.parse().unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.parse().unwrap())
        .build()
        .unwrap();
    let mut out = std::io::BufWriter::new(std::fs::File::create_new(output).unwrap());
    let mut offset = 0;
    for line in std::io::BufReader::new(std::fs::File::open(input).unwrap()).lines() {
        let row: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
        let v = view(row["cgp"].as_str().unwrap());
        let bag = v.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - 7;
        assert!(bag >= 15 && row["bag"].as_u64() == Some(bag as u64));
        let field = cutoff::deep_candidates(&lex, &klv, &v);
        let start = std::time::Instant::now();
        let values = cutoff::greedy::native_field(
            &lex, &klv, &v, &field, row["seed"].as_u64().unwrap(), worlds, worlds, false, &pool,
        )
        .unwrap()
        .kept;
        for p in values.as_flattened() {
            out.write_all(&(*p as f32).to_le_bytes()).unwrap();
        }
        out.flush().unwrap();
        println!(
            "{}",
            serde_json::json!({
                "id": row["id"], "bag": bag, "seed": row["seed"], "worlds": worlds,
                "arms": field.len(), "offset": offset, "seconds": start.elapsed().as_secs_f64(),
                "field": field.iter().map(|c| serde_json::json!([name(c.action), c.score, c.prior])).collect::<Vec<_>>(),
            })
        );
        offset += 8 * values.len();
    }
}
