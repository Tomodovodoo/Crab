use anyhow::{Context, Result, ensure};
use crab_arena::{
    factual,
    stream_siblings::{Catalog, SiblingField},
};
use crab_core::{
    klv::Klv,
    movegen::Kwg,
    player::{
        Candidate,
        searched_settlement::{Deals, Policy},
    },
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

const DOMAIN: &[u8] = b"crab-independent-deep-judge-v1";
#[path = "square-sibling-judge/confirmed_pair.rs"]
mod confirmed_pair;

#[derive(Deserialize)]
struct Roster {
    schema: String,
    split: String,
    catalog: PathBuf,
    catalog_sha256: String,
    rows: Vec<Row>,
}

#[derive(Deserialize, Serialize, PartialEq)]
struct Move {
    key: crab_arena::cf_shard::Key,
    score: i32,
}

#[derive(Deserialize)]
struct Row {
    identity: [u8; 32],
    seed: u64,
    ply: u16,
    bag: u8,
    band: String,
    source_receipt_sha256: String,
    actions: [Move; 4],
}

fn domain_draw(domain: &[u8], identity: &[u8; 32], ordinal: u32) -> u64 {
    let mut h = Sha256::new();
    h.update(domain);
    h.update(identity);
    h.update(ordinal.to_le_bytes());
    u64::from_le_bytes(h.finalize()[..8].try_into().unwrap())
}

#[derive(Default, Serialize)]
struct Direction {
    same: usize,
    opposite: usize,
    predictor_tie: usize,
    grader_tie: usize,
    both_tied: usize,
}
impl Direction {
    fn add(&mut self, p: i32, g: i32) {
        match (p.signum(), g.signum()) {
            (0, 0) => self.both_tied += 1,
            (_, 0) => self.grader_tie += 1,
            (0, _) => self.predictor_tie += 1,
            (a, b) if a == b => self.same += 1,
            _ => self.opposite += 1,
        }
    }
    fn eligible(&self) -> usize {
        self.same + self.opposite + self.predictor_tie
    }
    fn credit2(&self) -> usize {
        2 * self.same + self.predictor_tie
    }
    fn report(&self) -> Value {
        json!({"counts":self,"eligible":self.eligible(),"accuracy":(self.eligible()>0).then(||self.credit2() as f64/(2*self.eligible()) as f64)})
    }
}
#[derive(Default)]
struct Band {
    fields: usize,
    ab: Direction,
    ba: Direction,
    combined: Direction,
}
impl Band {
    fn add(&mut self, halves: &[[i32; 4]; 2]) {
        self.fields += 1;
        for i in 0..4 {
            for j in 0..i {
                let [a, b] = halves.map(|s| s[i] - s[j]);
                self.ab.add(a, b);
                self.ba.add(b, a);
                self.combined.add(a, b);
                self.combined.add(b, a);
            }
        }
    }
    fn report(&self) -> Value {
        json!({"fields":self.fields,"even_predicts_odd":self.ab.report(),"odd_predicts_even":self.ba.report(),"pooled":self.combined.report()})
    }
}

fn publish(path: &Path, item: &impl Serialize) -> Result<()> {
    let mut t = tempfile::NamedTempFile::new_in(path.parent().context("output directory")?)?;
    serde_json::to_writer(&mut t, item)?;
    t.write_all(b"\n")?;
    t.as_file().sync_all()?;
    t.persist_noclobber(path)?;
    Ok(())
}

#[derive(Serialize, Deserialize)]
struct Block {
    roster: String,
    identity: [u8; 32],
    seed: u64,
    ply: u16,
    bag: u8,
    actions: [Move; 4],
    first: u32,
    draws: Vec<u64>,
    spreads: Vec<[i32; 4]>,
}

fn settle_draws<const N: usize>(
    field: &SiblingField,
    draws: &[u64],
    indices: [usize; N],
    lex: &Kwg,
    klv: &Klv,
) -> Result<Vec<[i32; N]>> {
    let view = field.input.view();
    let deals = Deals::new(lex, &view);
    ensure!(indices.iter().all(|&i| i < field.actions.len()));
    let menu = indices.map(|i| {
        let a = &field.actions[i];
        Candidate {
            action: a.action,
            score: a.score,
            prior: 0.,
            samples: 0,
            mean: 0.,
        }
    });
    let mut spreads = Vec::with_capacity(draws.len());
    for &seed in draws {
        let root = deals.fork(&deals.sample(seed));
        let mut returns = [0; N];
        for (j, action) in menu.iter().enumerate() {
            returns[j] = root
                .play(action)
                .settle(klv, Policy::Searched, 8, 8192)
                .map_err(anyhow::Error::msg)?
                .spread;
        }
        spreads.push(returns);
    }
    Ok(spreads)
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [kwg, klv, roster_path, expected, out, workers, extra @ ..] = args.as_slice() else {
        anyhow::bail!("square-sibling-judge KWG KLV ROSTER SHA256 OUT WORKERS [JOINT_PICKS SHA256]")
    };
    ensure!(extra.is_empty() || extra.len() == 2);
    let worker_count: usize = workers.parse()?;
    ensure!((1..=128).contains(&worker_count));
    let raw = fs::read(roster_path)?;
    ensure!(format!("{:x}", Sha256::digest(&raw)) == *expected);
    let r: Roster = serde_json::from_slice(&raw)?;
    if r.split == "test" {
        ensure!(
            !extra.is_empty()
                && r.schema == "searched-physical-axial-d4-confirmation-v1"
                && r.rows.len() == 402
        );
    } else if extra.is_empty() {
        ensure!(r.split == "dev");
        ensure!(r.schema == "searched-physical-deep-judge-v1" && r.rows.len() == 120);
    } else {
        ensure!(r.split == "dev");
        ensure!(r.schema == "searched-physical-low-bag-confirmation-v1" && r.rows.len() == 256);
    }
    ensure!(
        factual::digest(kwg.as_ref())? == factual::GRAPH
            && factual::digest(klv.as_ref())?
                == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let catalog_path = std::env::var_os("CRAB_JUDGE_CATALOG")
        .map(PathBuf::from)
        .unwrap_or_else(|| r.catalog.clone());
    let cat = if r.split == "test" {
        Catalog::open_test_replay(&catalog_path, &r.catalog_sha256)?
    } else {
        Catalog::open(&catalog_path, &r.catalog_sha256, &r.split)?
    };
    let wanted = r
        .rows
        .iter()
        .map(|x| (x.identity, x))
        .collect::<HashMap<_, _>>();
    ensure!(wanted.len() == r.rows.len());
    let mut fields = HashMap::new();
    let mut seen = HashSet::new();
    let mut old_draws = HashSet::new();
    for shard in &cat.shards {
        if !r
            .rows
            .iter()
            .any(|row| row.source_receipt_sha256 == shard.digest())
        {
            continue;
        }
        for f in shard.read(&lex, &klv, &HashSet::new(), &mut seen)? {
            if let Some(row) = wanted.get(&f.identity) {
                ensure!(
                    row.source_receipt_sha256 == shard.digest()
                        && f.seed == row.seed
                        && f.ply == row.ply
                        && f.input.bag == row.bag
                        && f.actions.len() == 4
                        && f.draws.len() == 32
                );
                ensure!(
                    f.actions
                        .iter()
                        .zip(&row.actions)
                        .all(|(a, m)| m.key == a.action.into() && m.score == a.score)
                );
                old_draws.extend(f.draws.iter().copied());
                ensure!(fields.insert(f.identity, f).is_none());
            }
        }
    }
    let ordered = r
        .rows
        .iter()
        .map(|row| {
            fields
                .remove(&row.identity)
                .context("unmatched public field")
        })
        .collect::<Result<Vec<SiblingField>>>()?;
    let out = Path::new(out);
    fs::create_dir_all(out)?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(out.join("writer.lock"))?;
    lock.try_lock().context("judge output in use")?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(worker_count)
        .build()?;
    if let [path, picks_sha] = extra {
        return confirmed_pair::run(
            &lex,
            &klv,
            &r,
            expected,
            &ordered,
            &old_draws,
            Path::new(path),
            picks_sha,
            out,
            &pool,
        );
    }
    let mut fresh = HashSet::new();
    let mut band_games = BTreeMap::<&str, HashSet<u64>>::new();
    for row in &r.rows {
        let band = match row.bag {
            8..=14 => "8-14",
            15..=30 => "15-30",
            31.. => "31+",
            _ => anyhow::bail!("unsupported root bag"),
        };
        ensure!(row.band == band && band_games.entry(band).or_default().insert(row.seed));
        for ordinal in 0..1024 {
            let id = domain_draw(DOMAIN, &row.identity, ordinal);
            ensure!(!old_draws.contains(&id) && fresh.insert(id));
        }
    }
    ensure!(band_games.len() == 3 && band_games.values().all(|s| s.len() == 40));
    let run = json!({"schema":"signed-sibling-judge-v1","roster":expected,"catalog":r.catalog_sha256,
        "executable_sha256":factual::digest(&std::env::current_exe()?)?,"domain":std::str::from_utf8(DOMAIN)?,
        "seed_encoding":"first 8 bytes LE of SHA256(domain || public identity || ordinal u32 LE)",
        "policy":"Searched","inner_worlds":8,"empty_nodes":8192,"splits":"ordinal parity","workers":worker_count,
        "universe_games":r.rows.iter().map(|r|r.seed).collect::<HashSet<_>>().len()});
    let contract = out.join("run.json");
    if contract.exists() {
        ensure!(serde_json::from_slice::<Value>(&fs::read(contract)?)? == run)
    } else {
        publish(&contract, &run)?
    }
    let mut halves = vec![[[0i32; 4]; 2]; r.rows.len()];
    let mut first = 0;
    for end in [8, 128, 256, 512, 1024] {
        let tick = Instant::now();
        let dir = out.join(format!("{first:04}-{end:04}"));
        fs::create_dir_all(&dir)?;
        let priced = pool.install(|| {
            ordered
                .par_iter()
                .enumerate()
                .map(|(i, f)| -> Result<_> {
                    let row = &r.rows[i];
                    let path = dir.join(format!("{i:03}.json"));
                    let draws = (first..end)
                        .map(|o| domain_draw(DOMAIN, &f.identity, o))
                        .collect::<Vec<_>>();
                    let resumed = path.is_file();
                    let block: Block = if resumed {
                        serde_json::from_slice(&fs::read(&path)?)?
                    } else {
                        let b = Block {
                            roster: expected.clone(),
                            identity: f.identity,
                            seed: f.seed,
                            ply: f.ply,
                            bag: f.input.bag,
                            actions: std::array::from_fn(|j| Move {
                                key: f.actions[j].action.into(),
                                score: f.actions[j].score,
                            }),
                            draws: draws.clone(),
                            first,
                            spreads: settle_draws(f, &draws, [0, 1, 2, 3], &lex, &klv)?,
                        };
                        publish(&path, &b)?;
                        b
                    };
                    ensure!(
                        block.roster == *expected
                            && block.identity == f.identity
                            && block.seed == f.seed
                            && block.ply == f.ply
                            && block.bag == row.bag
                            && block.actions == row.actions
                            && block.first == first
                            && block.draws == draws
                            && block.spreads.len() == draws.len()
                    );
                    let mut sums = [[0; 4]; 2];
                    for (n, values) in block.spreads.iter().enumerate() {
                        for (j, v) in values.iter().enumerate() {
                            sums[(first as usize + n) % 2][j] += v.signum() + 1;
                        }
                    }
                    Ok((sums, factual::digest(&path)?, resumed))
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let mut stats = BTreeMap::<&str, Band>::new();
        let mut hashes = Vec::new();
        let mut reused = 0;
        for ((totals, row), (delta, hash, resumed)) in halves.iter_mut().zip(&r.rows).zip(priced) {
            hashes.push(hash);
            reused += usize::from(resumed);
            for h in 0..2 {
                for j in 0..4 {
                    totals[h][j] += delta[h][j];
                }
            }
            stats.entry("all").or_default().add(totals);
            stats.entry(&row.band).or_default().add(totals);
        }
        let duration = tick.elapsed().as_secs_f64();
        let new_games = 4 * (end - first) as usize * (r.rows.len() - reused);
        let pass = end >= 128
            && stats["all"].combined.credit2() * 10 >= 14 * stats["all"].combined.eligible()
            && stats["all"].combined.eligible() > 0;
        let report = json!({"roster_sha256":expected,"first":first,"end":end,"signed_games_cumulative":4*r.rows.len()*end as usize,
             "new_signed_games":new_games,"wall_seconds":duration,"workers":worker_count,"worker_core_hours":duration*worker_count as f64/3600.,
             "resumed_fields":reused,"block_sha256_by_roster_index":hashes,
             "bands":stats.iter().map(|(k,s)|(*k,s.report())).collect::<BTreeMap<_,_>>(),"passed":pass});
        let file = out.join(format!("stage-{end}.json"));
        if file.exists() {
            let saved: Value = serde_json::from_slice(&fs::read(&file)?)?;
            for key in [
                "roster_sha256",
                "first",
                "end",
                "signed_games_cumulative",
                "workers",
                "bands",
                "block_sha256_by_roster_index",
                "passed",
            ] {
                ensure!(
                    saved[key] == report[key],
                    "published stage differs at {key}"
                );
            }
        } else {
            publish(&file, &report)?;
        }
        println!(
            "{} draws, {} new games, {:.1}s, pass={}",
            end, new_games, duration, pass
        );
        if pass {
            break;
        }
        first = end;
    }
    Ok(())
}
