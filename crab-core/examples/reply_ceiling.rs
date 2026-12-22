//! Best possible first-reply agreement under the reply model's penalty limits.
//! Inputs: KWG KLV searched-root split directory. Authenticate with searched_target_audit.py.
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg, Prepared, words},
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{BufRead, BufReader},
    path::Path,
};

#[derive(Deserialize)]
enum Key {
    Place([u16; 7]),
    Exchange(Rack),
    Pass,
}
impl From<Key> for Action {
    fn from(key: Key) -> Self {
        match key {
            Key::Place(slots) => Self::Place(slots),
            Key::Exchange(rack) => Self::Exchange(rack),
            Key::Pass => Self::Pass,
        }
    }
}

#[derive(Deserialize)]
struct Reply {
    action: Key,
    score: i32,
}
#[derive(Deserialize)]
struct Sibling {
    board: Vec<u8>,
    action: Key,
    score: i32,
    replies: Vec<Reply>,
}
#[derive(Deserialize)]
struct Group {
    bag: usize,
    scoreless: u8,
    rack: Rack,
    responder_racks: Vec<Rack>,
    siblings: [Sibling; 2],
}
#[derive(Deserialize)]
struct Release {
    parts: Vec<Part>,
    roots: usize,
}
#[derive(Deserialize)]
struct Part {
    directory: String,
}
#[derive(Deserialize)]
struct Plan {
    kwg: String,
    klv: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [kwg, klv, split] = &args[..] else {
        return Err("usage: reply_ceiling KWG KLV SPLIT".into());
    };
    let split = Path::new(split);
    let plan: Plan = serde_json::from_slice(&fs::read(split.join("plan.json"))?)?;
    let graph = fs::read(kwg)?;
    let leaves = fs::read(klv)?;
    if format!("{:x}", Sha256::digest(&graph)) != plan.kwg
        || format!("{:x}", Sha256::digest(&leaves)) != plan.klv
    {
        return Err("KWG or KLV differs from the searched release".into());
    }
    let lex = Kwg::from_bytes(&graph)?;
    let klv = Klv::from_bytes(&leaves)?;
    let release: Release = serde_json::from_slice(&fs::read(split.join("release.json"))?)?;
    let mut roots = 0;
    let mut counts = [[[0_usize; 3]; 3]; 2];
    for part in release.parts {
        let file = fs::File::open(split.join(part.directory).join("groups.jsonl"))?;
        for line in BufReader::new(file).lines() {
            let g: Group = serde_json::from_str(&line?)?;
            roots += 1;
            // These release roots have a full rack, at least eight tiles to draw,
            // and cannot terminate when either sibling is played.
            assert!(g.bag >= 8 && g.scoreless < 5 && g.rack.iter().sum::<u8>() == 7);
            for sibling in g.siblings {
                let spent = match sibling.action {
                    Key::Place(slots) => slots.iter().filter(|&&slot| slot != 0).count(),
                    _ => 0,
                };
                let bag = g.bag - spent;
                let scoreless = if sibling.score == 0 {
                    g.scoreless + 1
                } else {
                    0
                };
                let routed = bag >= 8 && scoreless < 5;
                let board = sibling.board.as_slice().try_into()?;
                let prepared = Prepared::new(&lex, board);
                assert_eq!(sibling.replies.len(), g.responder_racks.len());
                for (reply, rack) in sibling.replies.into_iter().zip(&g.responder_racks) {
                    let action = Action::from(reply.action);
                    let kind = match action {
                        Action::Place(_) => 0,
                        Action::Exchange(_) => 1,
                        Action::Pass => 2,
                    };
                    let tally = &mut counts[usize::from(routed)][kind];
                    tally[0] += 1;
                    let best = words::best_klv(&prepared, rack, bag, &klv);
                    if best.action == action {
                        assert_eq!(best.score, reply.score);
                        tally[1] += 1;
                        tally[2] += 1;
                        continue;
                    }
                    if !routed {
                        continue;
                    }
                    // The most favorable possible penalties for this teacher reply.
                    let oracle = words::best_penalized_klv(&prepared, rack, bag, &klv, 3., |a| {
                        if a == action { 0. } else { 6. }
                    });
                    if oracle.action == action {
                        assert_eq!(oracle.score, reply.score);
                        tally[2] += 1;
                    }
                }
            }
        }
    }
    assert_eq!(roots, release.roots);
    println!("route kind queries static_matches reachable");
    for (route, kinds) in ["native", "cached-map"].into_iter().zip(counts) {
        for (kind, [total, matches, reachable]) in
            ["placement", "exchange", "pass"].into_iter().zip(kinds)
        {
            println!("{route} {kind} {total} {matches} {reachable}");
        }
    }
    Ok(())
}
