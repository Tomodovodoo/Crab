use anyhow::{Context, Result, ensure};
use crab_arena::factual::{self, GRAPH, SCHEMA, WIDTH, digest, identity};
use crab_core::warm;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    env, fs,
    io::{BufWriter, Read, Write},
    path::{Path, PathBuf},
};

#[path = "dual_factual/ingest.rs"]
mod ingest;
#[path = "dual_factual/ledger.rs"]
mod ledger;

fn json_file(p: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(p)?)?)
}
fn catalog(list: &Path) -> Result<Vec<Value>> {
    let mut sources = vec![];
    let mut hashes = HashSet::new();
    for line in fs::read_to_string(list)?.lines() {
        let manifest = Path::new(line);
        let m = json_file(manifest)?;
        ensure!(m["kwg_sha256"] == GRAPH);
        let cfg = &m["config"];
        let version = cfg["policy"].as_str().context("missing policy version")?;
        ensure!(
            matches!(
                version,
                "mixed-cap-match-v1"
                    | "mixed-cap-lane-v1"
                    | "mixed-cap-v1"
                    | "mixed-cap-v2"
                    | "checkpoint-spread-v1"
                    | "checkpoint-spread-v2"
            ),
            "unsupported producer {version}"
        );
        let slots = cfg["checkpoint_sha256"]
            .as_array()
            .context("checkpoint slots")?;
        ensure!(
            slots.len() == 2
                && slots.iter().all(|slot| slot.as_str().is_some_and(
                    |sha| sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit())
                )),
            "invalid checkpoint slot digests"
        );
        let mixed = version.starts_with("mixed-cap");
        ensure!(if mixed {
            m["schema"] == "CRABWRM2" && cfg["search"]["full_worlds"] == 128
        } else {
            m["schema"] == "CRABWRM1" && cfg["search"]["rounds"] == 16
        });
        let sha = digest(manifest)?;
        for s in m["shards"].as_array().context("shards")? {
            let path = manifest
                .parent()
                .context("parent")?
                .join(s["file"].as_str().context("file")?);
            let mut magic = [0; 8];
            fs::File::open(&path)?.read_exact(&mut magic)?;
            ensure!(
                &magic
                    == if mixed {
                        warm::MIXED_MAGIC
                    } else {
                        warm::MAGIC
                    },
                "producer schema mismatch"
            );
            let data = digest(&path)?;
            ensure!(s["sha256"] == data && s["terminal"] == s["games"]);
            if !hashes.insert(data.clone()) {
                continue;
            }
            sources.push(json!({"path":path,"sha256":data,"manifest":manifest,"manifest_sha256":sha,"version":version,"checkpoints":cfg["checkpoint_sha256"],"executable":m["executable_sha256"],"rows":s["rows"],"games":s["games"]}));
        }
    }
    ensure!(!sources.is_empty());
    Ok(sources)
}
struct Partition {
    out: BufWriter<fs::File>,
    n: usize,
    games: BTreeSet<(u64, u8)>,
    seeds: BTreeSet<u64>,
    histogram: BTreeMap<String, usize>,
    eligible: usize,
    blanks: usize,
    stalled: usize,
}
impl Partition {
    fn new(p: &Path) -> Result<Self> {
        Ok(Self {
            out: BufWriter::new(fs::File::create_new(p)?),
            n: 0,
            games: Default::default(),
            seeds: Default::default(),
            histogram: Default::default(),
            eligible: 0,
            blanks: 0,
            stalled: 0,
        })
    }
    fn receipt(&mut self, p: &Path) -> Result<Value> {
        self.out.flush()?;
        Ok(
            json!({"rows":self.n,"sha256":digest(p)?,"games":self.games.len(),"independent_seeds":self.seeds.len(),"eligible":self.eligible,"histogram":self.histogram,"blank_placements":self.blanks,"sixth_scoreless_plies":self.stalled}),
        )
    }
}
fn publish(list: &Path, reserve: &Path, output: &Path) -> Result<()> {
    let mut locked = BTreeSet::new();
    for line in fs::read_to_string(reserve)?.lines() {
        locked.insert(line.parse::<u64>()?);
    }
    ensure!(!output.exists());
    let tmp = tempfile::tempdir_in(output.parent().context("output parent")?)?;
    let dir = tmp.path();
    let sources = catalog(list)?;
    let mut split_mask = HashMap::new();
    let mut seen_games = HashSet::new();
    for s in &sources {
        let path = Path::new(s["path"].as_str().unwrap());
        let rows = warm::read(path)?;
        let mut counts = [0; 3];
        let mut games = 0;
        for r in rows {
            ensure!(
                r.fork_ply.is_none()
                    && r.split
                        == match r.seed % 10 {
                            8 => 1,
                            9 => 2,
                            _ => 0,
                        }
            );
            ensure!(
                r.policy == warm::CHECKPOINT_A + (r.seat ^ r.leg),
                "checkpoint slot disagrees with seat and leg for {}/{}/{}",
                r.seed,
                r.leg,
                r.ply
            );
            counts[r.split as usize] += 1;
            if r.ply == 0 {
                ensure!(
                    seen_games.insert((r.seed, r.leg)),
                    "overlapping game {} leg {}",
                    r.seed,
                    r.leg
                );
                games += 1;
            }
            let key = identity(&r.board, &r.rack, r.scores, r.bag, r.scoreless);
            let split = if locked.contains(&r.seed) { 2 } else { r.split };
            *split_mask.entry(key).or_insert(0u8) |= 1 << split;
        }
        ensure!(
            json!(counts) == s["rows"] && s["games"] == games,
            "counts {}",
            path.display()
        );
    }
    let files = ["train", "dev"].map(|k| dir.join(format!("{k}.rows")));
    let mut parts = [Partition::new(&files[0])?, Partition::new(&files[1])?];
    let mut seen = HashSet::new();
    let mut exposure = BTreeSet::new();
    let mut duplicates = 0;
    let mut cross_split = 0;
    for (id, s) in sources.iter().enumerate() {
        let path = Path::new(s["path"].as_str().unwrap());
        ensure!(digest(path)? == s["sha256"]);
        for r in warm::read_observers(path)
            .with_context(|| path.display().to_string())?
            .into_iter()
            .filter(|r| r.to_move)
        {
            exposure.insert(r.seed);
            if r.split == 2 || locked.contains(&r.seed) {
                continue;
            }
            let key = identity(&r.board, &r.rack, r.scores, r.bag, r.scoreless);
            if split_mask[&key].count_ones() != 1 {
                cross_split += 1;
                continue;
            }
            if !seen.insert(key) {
                duplicates += 1;
                continue;
            }
            let b = factual::encode(&r, id.try_into()?)?;
            let record = factual::decode(&b)?;
            let (after, _) = record.input.after(record.played)?;
            ensure!(
                record.eligible == r.policy_eligible
                    && record.played == r.chosen.unwrap().0
                    && record.spread == r.spread
            );
            let p = &mut parts[r.split as usize];
            p.out.write_all(&b)?;
            p.n += 1;
            p.eligible += usize::from(r.policy_eligible);
            p.games.insert((r.seed, r.leg));
            p.seeds.insert(r.seed);
            p.blanks += usize::from(
                after
                    .iter()
                    .zip(r.board)
                    .any(|(a, b)| a & 128 != 0 && b == 0),
            );
            p.stalled += usize::from(r.scoreless == 5 && record.score == 0);
            let bag = match r.bag {
                0 => "0",
                1 => "1",
                2..=21 => "2-21",
                _ => "22+",
            };
            let lead = i32::from(r.scores[0]) - i32::from(r.scores[1]);
            let lead = if lead < -30 {
                "behind"
            } else if lead > 30 {
                "ahead"
            } else {
                "close"
            };
            *p.histogram
                .entry(format!("{} {bag} {lead}", s["version"].as_str().unwrap()))
                .or_default() += 1;
        }
    }
    let manifest = json!({"schema":SCHEMA,"width":WIDTH,"kwg":GRAPH,"sources":sources,"train":parts[0].receipt(&files[0])?,"dev":parts[1].receipt(&files[1])?,"same_split_duplicates_removed":duplicates,"cross_split_observations_removed":cross_split,"reserved_seeds":locked,"exposed_source_seeds":exposure,"source_list_sha256":digest(list)?,"split":"original physical seed mod 10; train 0..7, dev 8, exclude 9 and reserved","identity":"lexicographically minimum (board, transpose), acting rack, mover-first scores, bag, scoreless"});
    drop(parts);
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    fs::rename(dir, output)?;
    println!(
        "{}",
        json!({"train":manifest["train"],"dev":manifest["dev"],"output":output})
    );
    Ok(())
}
fn main() -> Result<()> {
    let args = env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    ensure!(
        args.len() == 3,
        "dual-factual MANIFEST_LIST RESERVED_SEED_LIST OUTPUT"
    );
    if args[0] == Path::new("audit-anchors") {
        let table = &args[1];
        ensure!(
            digest(table)? == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
        );
        let k = crab_core::klv::Klv::from_bytes(&fs::read(table)?).map_err(anyhow::Error::msg)?;
        let path = &args[2];
        let mut src = std::io::BufReader::new(fs::File::open(path)?);
        let bytes = fs::metadata(path)?.len();
        ensure!(bytes % 328 == 0);
        for _ in 0..bytes / 328 {
            let mut b = [0; 328];
            src.read_exact(&mut b)?;
            ensure!(b[306..308] == [1, 1] && b[308] < 2 && b[309] < 6 && b[310] > 0 && b[311] == 0);
            let k0 = b[225..252].try_into()?;
            let k1 = b[252..279].try_into()?;
            let spread = i32::from_le_bytes(b[312..316].try_into()?)
                - i32::from_le_bytes(b[316..320].try_into()?);
            let anchor =
                f64::from(spread) + f64::from(k.leave_value(&k0)) - f64::from(k.leave_value(&k1));
            ensure!(anchor.to_le_bytes() == b[320..]);
        }
        println!(
            "{}",
            json!({"rows":bytes/328,"sha256":digest(path)?,"empty_or_terminal":0,"anchor_disagreements":0})
        );
        return Ok(());
    }
    if args[0] == Path::new("ledger") {
        return ledger::run(&args[1], &args[2]);
    }
    if args[0] == Path::new("ingest") {
        return ingest::run(&args[1], &args[2]);
    }
    if args[0] == Path::new("verify-finalists") {
        let train = crab_arena::finalist_data::Train::open(&args[1], &args[2])?;
        for depth in [3, 5] {
            let n = train.cutoffs(depth, |_, _, _, _, _| Ok(()))?;
            println!("depth {depth}: {n} settled rows");
        }
        return Ok(());
    }
    publish(&args[0], &args[1], &args[2])
}
