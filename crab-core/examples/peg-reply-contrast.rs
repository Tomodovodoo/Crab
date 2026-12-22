//! Fixed-work NWL23 selection screen. Read one public view per line from stdin.
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{Candidate, View, cutoff, depletion::compare_reply_menus, shortlist},
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, BufRead},
    time::{Duration, Instant},
};

#[derive(Deserialize)]
struct Root {
    seed: u64,
    leg: usize,
    ply: usize,
    tape: u64,
    bag: usize,
    board: Vec<u8>,
    rack: Rack,
    unseen: Rack,
    scores: [i32; 2],
    scoreless: u8,
    opponent_rack_size: usize,
    source_sha256: String,
}

fn action(c: &Candidate) -> Value {
    match c.action {
        Action::Place(s) => json!({"place":s,"score":c.score}),
        Action::Exchange(r) => json!({"exchange":r,"score":c.score}),
        Action::Pass => json!({"pass":true,"score":c.score}),
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert_eq!(
        args.len(),
        3,
        "peg-reply-contrast KWG KLV THREADS < roster.jsonl"
    );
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
            board: r.board.try_into().expect("board must have 225 squares"),
            rack: r.rack,
            unseen: r.unseen,
            opponent_rack_size: r.opponent_rack_size,
            scores: r.scores,
            scoreless: r.scoreless,
            last: None,
        };
        assert_eq!(
            v.unseen.iter().map(|&x| usize::from(x)).sum::<usize>(),
            r.bag + v.opponent_rack_size
        );
        let start = Instant::now();
        let field = shortlist(&lex, &klv, &v, 64);
        let ctrl = cutoff::search_deep_field(
            &lex,
            &klv,
            &v,
            field,
            r.tape,
            start + Duration::from_secs(120),
            1024,
            &pool,
        );
        assert!(ctrl.rounds == 1024 && ctrl.candidates.iter().all(|c| c.samples == 1024));
        let base = &ctrl.candidates[0];
        let leaves_two = |c: &Candidate| {
            matches!(c.action, Action::Place(_))
                && c.action
                    .consumed()
                    .iter()
                    .map(|&n| usize::from(n))
                    .sum::<usize>()
                    + 2
                    <= r.bag
        };
        let mut row = json!({"seed":r.seed, "leg":r.leg, "ply":r.ply, "tape":r.tape,
            "source_sha256":r.source_sha256, "bag":r.bag, "control":action(base),
            "field":ctrl.candidates.len(), "control_worlds":ctrl.rounds,
            "control_ms":start.elapsed().as_secs_f64()*1000., "switch":[false,false]});
        if leaves_two(base)
            && let Some((rank, challenger)) = ctrl
                .candidates
                .iter()
                .take(6)
                .enumerate()
                .skip(1)
                .find(|(_, c)| leaves_two(c))
        {
            let d = compare_reply_menus(&lex, &klv, &v, [base, challenger], r.tape, &pool);
            row["challenger"] = action(challenger);
            row["rank"] = json!(rank + 1);
            row["switch"] = json!(d.switch);
            row["paired_mean"] = json!(d.means);
            row["paired_se"] = json!(d.errors);
            row["reply_sets"] = json!(d.information_sets);
            row["both_classes"] = json!(d.two_classes);
            row["different_replies"] = json!(d.reply_changes);
            row["proved_leaves"] = json!(d.proved_leaves);
            row["incomplete_leaves"] = json!(d.incomplete_leaves);
        }
        row["elapsed_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
        println!("{row}");
    }
}
