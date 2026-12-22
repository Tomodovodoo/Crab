//! Acquire frozen NWL23 fields separately from their selector and judge tapes.
use anyhow::{Context, Result, ensure};
use crab_arena::{cf_shard::Key, factual, greedy_leaf::*, seed_domains};
use crab_core::{
    Rack, Seat,
    klv::Klv,
    movegen::{Action, Kwg, generate},
    player::{
        Candidate, Choice, View, cutoff,
        searched_settlement::{Deals, Policy, SearchedPrefix},
    },
    referee::Referee,
};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
    time::{Duration, Instant},
};
const DEV: u64 = 6401000000000000000;
const TRAIN: u64 = 6403000000000000000;
const PILOT: u64 = 6404000000000000000;
fn domain(split: &str) -> Result<u64> {
    Ok(match split {
        "dev" => DEV,
        "confirmation" => seed_domains::get("greedy-leaf/confirmation")?,
        "dev-extension" => EXTENSION_DEV,
        "confirmation-extension" => seed_domains::get(EXTENSION_CONFIRMATION)?,
        "train" => TRAIN,
        "pilot" => PILOT,
        "dev-edge" => 6405000000000000000,
        "confirmation-edge" => seed_domains::get("greedy-leaf/confirmation-edge")?,
        _ => anyhow::bail!("unknown split"),
    })
}
fn seed(game: u64, ply: usize, domain: &str, ordinal: usize) -> u64 {
    let mut h = Sha256::new();
    h.update(b"greedy-leaf-v1");
    h.update(domain.as_bytes());
    h.update(game.to_le_bytes());
    h.update((ply as u64).to_le_bytes());
    h.update((ordinal as u64).to_le_bytes());
    u64::from_le_bytes(h.finalize()[..8].try_into().unwrap())
}
#[derive(Serialize, Deserialize)]
struct Move {
    key: Key,
    score: i32,
    reason: String,
    static_rank: usize,
    native_rank: Option<usize>,
}
#[derive(Serialize, Deserialize)]
struct Root {
    game: u64,
    ply: usize,
    seat: u8,
    split: String,
    identity: [u8; 32],
    bag: u8,
    scoreless: u8,
    board: Vec<u8>,
    rack: Rack,
    unseen: Rack,
    opponent: u8,
    scores: [i32; 2],
    legal: usize,
    moves: Vec<Move>,
}
fn menu(
    k: &Kwg,
    l: &Klv,
    v: &View,
    c: &Choice,
    game: u64,
    ply: usize,
    bag: usize,
) -> Result<(usize, Vec<Move>)> {
    let mut rows: Vec<_> = generate(k, &v.board, &[v.rack], bag)
        .into_iter()
        .map(|m| {
            let leave = std::array::from_fn(|i| v.rack[i] - m.consumed[i]);
            Candidate {
                action: m.action,
                score: m.score,
                prior: m.score as f32 + l.leave_value(&leave),
                mean: 0.,
                samples: 0,
            }
        })
        .collect();
    rows.sort_by(|a, b| {
        b.prior
            .total_cmp(&a.prior)
            .then_with(|| a.action.cmp(&b.action))
    });
    let rank = |a| rows.iter().position(|r| r.action == a);
    let native = |i: usize| c.candidates.iter().position(|n| n.action == rows[i].action);
    let mut admitted = Vec::new();
    let mut add = |i: usize, why: &str| {
        if admitted.len() < 10 && !admitted.iter().any(|&(j, _)| j == i) {
            admitted.push((i, why.to_owned()));
        }
    };
    for a in c.candidates.iter().take(2) {
        add(
            rank(a.action).context("illegal D6 action")?,
            "native_top_two",
        );
    }
    add(0, "classical");
    if let Some(i) = rows
        .iter()
        .position(|r| matches!(r.action, Action::Exchange(_)))
    {
        add(i, "exchange");
    }
    let mut pool: Vec<_> = (4..64.min(rows.len()))
        .filter(|&i| matches!(rows[i].action, Action::Place(_)))
        .collect();
    let mut rng = StdRng::seed_from_u64(seed(game, ply, "menu", 0));
    pool.shuffle(&mut rng);
    pool.truncate(16);
    let deals = Deals::new(k, v);
    let mut screen = Vec::new();
    for &i in &pool {
        let mut reply_score = 0;
        let mut mp = 0.;
        for o in 0..4 {
            let d = deals.sample(seed(game, ply, "screen", o));
            let fork = deals.fork(&d).play(&rows[i]);
            let reply = fork.static_reply(l);
            reply_score += reply.map_or(0, |r| r.1);
            mp += fork.cutoff_with_reply(l, 1, reply);
        }
        screen.push((i, reply_score, mp));
    }
    if let Some(r) = screen.iter().min_by_key(|r| r.1) {
        add(r.0, "defensive");
    }
    if let Some(r) = screen
        .iter()
        .filter(|r| Some(r.0) != screen.iter().min_by_key(|r| r.1).map(|a| a.0))
        .max_by(|a, b| a.2.total_cmp(&b.2))
    {
        add(r.0, "setup");
    }
    if let Some(i) = (0..rows.len()).find(|&i| native(i).is_none_or(|r| r >= 16)) {
        add(i, "outside_native16");
    }
    let mut bands: Vec<_> = [(4, 16), (16, 32), (32, 64), (64, rows.len())]
        .into_iter()
        .map(|(a, b)| {
            let mut ids: Vec<_> = (a..b.min(rows.len())).collect();
            ids.shuffle(&mut rng);
            ids.into_iter()
        })
        .collect();
    for _ in 0..10 {
        for b in &mut bands {
            if let Some(i) = b.next() {
                add(i, "static_stratum");
            }
        }
    }
    for i in 0..10.min(rows.len()) {
        add(i, "remaining");
    }
    ensure!(admitted.len() == rows.len().min(10));
    Ok((
        rows.len(),
        admitted
            .into_iter()
            .map(|(i, reason)| Move {
                key: rows[i].action.into(),
                score: rows[i].score,
                static_rank: i + 1,
                native_rank: native(i).map(|n| n + 1),
                reason,
            })
            .collect(),
    ))
}
fn band(bag: u8) -> usize {
    if bag <= 14 {
        0
    } else if bag <= 30 {
        1
    } else {
        2
    }
}
fn acquire(k: &Kwg, l: &Klv, split: &str, game: u64) -> Result<Vec<Root>> {
    let serial = game.checked_sub(domain(split)?).context("seed domain")?;
    ensure!(serial < 100000000);
    let edge = matches!(split, "dev-edge" | "confirmation-edge");
    let original = matches!(split, "dev" | "confirmation");
    let extension = matches!(split, "dev-extension" | "confirmation-extension");
    let judge = original || edge || extension;
    let target = if extension {
        extension_band(serial)
    } else {
        (serial % 3) as usize
    };
    let mut g = Referee::new(game);
    let mut roots = Vec::new();
    let mut counts = [0; 3];
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    // Frozen judges keep the original thresholds. Pilot and train sample the full bands.
    let start = if edge {
        [
            8 + (seed(game, 0, "low-phase-v2", 0) % 4) as u8,
            15 + (seed(game, 0, "mid-phase-v2", 0) % 6) as u8,
            31 + (seed(game, 0, "high-phase-v2", 0) % 6) as u8,
        ]
    } else if original {
        [
            14,
            30 - (seed(game, 0, "mid-phase", 0) % 6) as u8,
            85 - (seed(game, 0, "high-phase", 0) % 45) as u8,
        ]
    } else {
        [
            8 + (seed(game, 0, "low-phase-v2", 0) % 7) as u8,
            15 + (seed(game, 0, "mid-phase-v2", 0) % 16) as u8,
            31 + (seed(game, 0, "high-phase-v2", 0) % 55) as u8,
        ]
    };
    for ply in 0..150 {
        let public = g.observation(Seat::First).public;
        if public.terminal {
            break;
        }
        let seat = public.turn;
        let obs = g.observation(if seat == 0 { Seat::First } else { Seat::Second });
        let bag = obs.bag_size as u8;
        if bag < 8 {
            break;
        }
        let b = band(bag);
        let v = View::of(&obs);
        let sample = if judge {
            target == b && bag <= start[b]
        } else {
            bag <= start[b] && counts[b] < [2, 2, 1][b]
        };
        let (_, s) = crab_core::sampling::public_fixed_v2(&obs);
        let worlds = if sample { 128 } else { 16 };
        let c = cutoff::search_deep(
            k,
            l,
            &v,
            s,
            Instant::now() + Duration::from_secs(600),
            worlds,
            &pool,
        );
        ensure!(c.rounds == worlds || c.candidates.len() == 1 && c.rounds > 0);
        if sample {
            let (legal, moves) = menu(k, l, &v, &c, game, ply, bag.into())?;
            let identity = factual::identity(
                &v.board,
                &v.rack,
                [v.scores[0].try_into()?, v.scores[1].try_into()?],
                bag,
                v.scoreless,
            );
            roots.push(Root {
                game,
                ply,
                seat: seat as u8,
                split: split.into(),
                identity,
                bag,
                scoreless: v.scoreless,
                board: v.board.to_vec(),
                rack: v.rack,
                unseen: v.unseen,
                opponent: v.opponent_rack_size.try_into()?,
                scores: v.scores,
                legal,
                moves,
            });
            counts[b] += 1;
            if judge {
                break;
            }
        }
        ensure!(
            g.play(c.action.try_into().map_err(anyhow::Error::msg)?, |w| k
                .contains_word(w))
                .map_err(anyhow::Error::msg)?
                == c.score
        );
    }
    Ok(roots)
}
#[path = "greedy_leaf/price.rs"]
mod price;
#[path = "greedy_leaf/contrast.rs"]
mod contrast;
#[path = "greedy_leaf/selected.rs"]
mod selected;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode, source, output] if mode == "contrast" => {
            return contrast::write(Path::new(source), Path::new(output));
        }
        [mode, writer, output] if mode == "publish-selected" => {
            return selected::finish(Path::new(output), Path::new(writer), None);
        }
        [mode, source, first, batches, output] if mode == "prepare-selected" => {
            return selected::prepare(
                Path::new(source),
                first.parse()?,
                batches.parse()?,
                Path::new(output),
            );
        }
        [mode, kwg, klv, output] if mode == "price-selected" => {
            let (k, l) = engine(kwg, klv)?;
            return selected::finish(Path::new(output), &std::env::current_exe()?, Some((&k, &l)));
        }
        _ => {}
    }
    let [mode, kwg, klv, split, game, out] = args.as_slice() else {
        anyhow::bail!("expected acquire|selection|grade|train KWG KLV split game directory, contrast SOURCE OUTPUT, prepare-selected SOURCE FIRST_GAME BATCH_COUNT OUTPUT, price-selected KWG KLV OUTPUT, or publish-selected WRITER OUTPUT")
    };
    let game = game.parse()?;
    let out = Path::new(out);
    let base = domain(split)?;
    let limit = if matches!(split.as_str(), "dev-extension" | "confirmation-extension") {
        EXTENSION_SEEDS
    } else {
        100000000
    };
    ensure!(game >= base && game - base < limit);
    let (k, l) = engine(kwg, klv)?;
    write_game(&k, &l, mode, split, game, out)
}

fn engine(kwg: &str, klv: &str) -> Result<(Kwg, Klv)> {
    ensure!(
        factual::digest(Path::new(kwg))? == factual::GRAPH
            && factual::digest(Path::new(klv))?
                == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let k = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    k.word_map();
    let l = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    Ok((k, l))
}

fn write_game(k: &Kwg, l: &Klv, mode: &str, split: &str, game: u64, out: &Path) -> Result<()> {
    fs::create_dir_all(out)?;
    let dest = out.join(format!("{game}-{mode}"));
    ensure!(!dest.exists(), "immutable output exists");
    let tmp = tempfile::tempdir_in(out)?;
    let start = Instant::now();
    let roster = out.join(format!("{game}-acquire/roots.json"));
    let roots = if mode == "acquire" {
        let roots = acquire(k, l, split, game)?;
        fs::write(tmp.path().join("roots.json"), serde_json::to_vec(&roots)?)?;
        roots
    } else {
        let roots: Vec<Root> = serde_json::from_slice(&fs::read(&roster)?)?;
        ensure!(roots.iter().all(|r| r.game == game && r.split == split));
        price::write(k, l, split, mode, &roots, tmp.path())?;
        roots
    };
    let mut files = std::collections::BTreeMap::new();
    for e in fs::read_dir(tmp.path())? {
        let e = e?;
        files.insert(
            e.file_name().into_string().unwrap(),
            json!({"sha256":factual::digest(&e.path())?,"bytes":e.metadata()?.len()}),
        );
    }
    fs::write(
        tmp.path().join("receipt.json"),
        serde_json::to_vec(
            &json!({"schema":"greedy-leaf-v1","game":game,"split":split,"mode":mode,
        "seconds":start.elapsed().as_secs_f64(),"exe_sha256":factual::digest(&std::env::current_exe()?)?,"files":files,
        "root_sha256":if mode=="acquire"{factual::digest(&tmp.path().join("roots.json"))?}else{factual::digest(&roster)?},"roots":roots.len(),"bands":roots.iter().map(|r|band(r.bag)).collect::<Vec<_>>()}),
        )?,
    )?;
    fs::rename(tmp.path(), dest)?;
    Ok(())
}
