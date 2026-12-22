use anyhow::{Context, Result, ensure};
use crab_arena::factual::{self, digest};
use crab_core::movegen::Action;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::{BufRead, BufReader},
    path::Path,
};
fn read(p: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(p)?)?)
}
fn action(v: &Value) -> Result<Action> {
    if let Some(p) = v.get("place") {
        return Ok(Action::Place(serde_json::from_value(p.clone())?));
    }
    if let Some(p) = v.get("exchange") {
        return Ok(Action::Exchange(serde_json::from_value(p.clone())?));
    }
    ensure!(v == &json!({"pass":true}));
    Ok(Action::Pass)
}
#[derive(Default)]
struct Totals {
    seeds: HashSet<u64>,
    keys: HashSet<String>,
    actions: usize,
    within_one_pp: usize,
    close_roots: usize,
    terminal: usize,
    worlds: usize,
    shards: BTreeMap<String, String>,
}
impl Totals {
    fn file(&mut self, file: &Path, sha: &str, n: usize, parents: &[u8], supp: bool) -> Result<()> {
        ensure!(digest(file)? == sha);
        let mut records = 0;
        for line in BufReader::new(fs::File::open(file)?).lines() {
            let r: Value = serde_json::from_str(&line?)?;
            let i = r["factual_ordinal"].as_u64().context("ordinal")? as usize;
            let f = factual::decode(
                parents
                    .get(i * 337..(i + 1) * 337)
                    .context("parent")?
                    .try_into()?,
            )?;
            ensure!(
                f.eligible
                    && r["policy_eligible"] == true
                    && r["seed"] == f.seed
                    && r["leg"] == f.leg
                    && r["ply"] == f.ply
                    && r["seat"] == f.seat
                    && r["source"] == f.source
                    && f.seed % 10 < 8
                    && f.seed % 100 != 77
            );
            if supp {
                ensure!(r["parent_file"] == "supplement.rows");
            }
            let key = factual::identity(
                &f.input.board,
                &f.input.rack,
                f.input.scores,
                f.input.bag,
                f.input.scoreless,
            );
            let encoded: String = key.iter().map(|b| format!("{b:02x}")).collect();
            ensure!(r["observation_sha256"] == encoded && self.keys.insert(encoded));
            self.seeds.insert(f.seed);
            let cs = r["candidates"].as_array().context("candidates")?;
            ensure!(
                (2..=32).contains(&cs.len())
                    && action(&cs[0]["action"])? == f.played
                    && cs[0]["score"] == f.score
            );
            let top = cs[0]["mean_match_points"].as_f64().context("mean")?;
            let leader: Vec<f64> = serde_json::from_value(cs[0]["world_mp"].clone())?;
            ensure!(leader.len() == 128 && (leader.iter().sum::<f64>() / 128. - top).abs() < 1e-14);
            let mut ids = HashSet::new();
            let mut moves = HashSet::new();
            let mut last = top;
            let mut close = 0;
            for (rank, c) in cs.iter().enumerate() {
                let x = c["mean_match_points"].as_f64().context("mean")?;
                let terminal = c["terminal_worlds"].as_u64().context("terminal count")? as usize;
                ensure!(
                    c["samples"] == 128
                        && terminal <= 128
                        && (0.0..=1.0).contains(&x)
                        && x <= last
                        && ids.insert(c["row"].as_u64().context("row")?)
                        && moves.insert(action(&c["action"])?)
                );
                let near = top - x <= 0.01;
                close += usize::from(near);
                if near || rank < 4 {
                    let d: Vec<f64> = serde_json::from_value(c["world_mp_minus_leader"].clone())?;
                    let dm = d.iter().sum::<f64>() / 128.;
                    ensure!(d.len() == 128 && (dm + top - x).abs() < 1e-14);
                    let variance = d.iter().map(|x| (x - dm).powi(2)).sum::<f64>() / 127.;
                    ensure!(
                        (variance
                            - c["paired_difference_variance"]
                                .as_f64()
                                .context("variance")?)
                        .abs()
                            < 1e-14
                    );
                    let mask = c["terminal_mask_hex"].as_str().context("terminal mask")?;
                    ensure!(mask.len() == 32);
                    let bits: Vec<_> = (0..16)
                        .map(|j| u8::from_str_radix(&mask[2 * j..2 * j + 2], 16))
                        .collect::<Result<_, _>>()?;
                    ensure!(
                        bits.iter().map(|x| x.count_ones() as usize).sum::<usize>() == terminal
                    );
                    for (j, (a, b)) in leader.iter().zip(&d).enumerate() {
                        let y = a + b;
                        ensure!((-1e-14..=1. + 1e-14).contains(&y));
                        if bits[j / 8] & (1 << (j % 8)) != 0 {
                            ensure!((2. * y - (2. * y).round()).abs() < 1e-14);
                        }
                    }
                }
                self.terminal += terminal;
                self.worlds += 128;
                last = x;
            }
            self.close_roots += usize::from(close > 1);
            self.within_one_pp += close;
            self.actions += cs.len();
            records += 1;
        }
        ensure!(records == n);
        self.shards
            .insert(file.to_string_lossy().into_owned(), sha.to_string());
        Ok(())
    }
}
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    ensure!(a.len() == 3, "FOUNDATION partial|complete OUTPUT");
    let complete = match a[1].as_str() {
        "partial" => false,
        "complete" => true,
        _ => anyhow::bail!("unknown mode"),
    };
    let base = Path::new(&a[0]);
    let main = base.join("native-match-fit-v1");
    let supp = base.join("native-match-supplement-v1");
    let plan = read(&main.join("plan.json"))?;
    let ph = digest(&main.join("plan.json"))?;
    ensure!(ph == "641eb957f506474bc32bdf7d76b4bcca8b53b462f79f7ee5c5eebf558bf5afdb");
    let fact = base.join("dual-root-v1");
    let f = read(&fact.join("manifest.json"))?;
    ensure!(
        digest(&fact.join("manifest.json"))? == plan["factual_manifest_sha256"]
            && digest(&fact.join("train.rows"))? == f["train"]["sha256"]
    );
    let parents = fs::read(fact.join("train.rows"))?;
    let mut t = Totals::default();
    for s in plan["shards"].as_array().unwrap() {
        let src = s["source"].as_u64().unwrap();
        let receipt = main.join(format!("part-{src:04}.receipt.json"));
        if !complete && !receipt.exists() {
            continue;
        }
        let r = read(&receipt)?;
        ensure!(
            r["source"] == src
                && r["roots"] == s["roots"]
                && r["plan_sha256"] == ph
                && r["source_sha256"] == s["source_sha256"]
        );
        t.file(
            &main.join(format!("part-{src:04}.jsonl")),
            r["sha256"].as_str().unwrap(),
            s["roots"].as_u64().unwrap() as usize,
            &parents,
            false,
        )?;
    }
    let primary = t.keys.len();
    if complete {
        ensure!(plan["fit_roots"] == primary && read(&main.join("manifest.json"))?["plan"] == plan);
    }
    if complete || supp.join("manifest.json").exists() {
        let m = read(&supp.join("manifest.json"))?;
        ensure!(
            m["prior_factual_manifest"] == plan["factual_manifest_sha256"]
                && digest(&supp.join("supplement.rows"))? == m["parents_sha256"]
        );
        t.file(
            &supp.join("supplement.jsonl"),
            m["labels_sha256"].as_str().unwrap(),
            m["roots"].as_u64().unwrap() as usize,
            &fs::read(supp.join("supplement.rows"))?,
            true,
        )?;
    }
    if complete {
        ensure!(t.keys.len() >= 50000);
    }
    let receipt = json!({"schema":"native-match-fit-snapshot-v1","complete":complete,"primary":primary,"supplement":t.keys.len()-primary,"distinct_roots":t.keys.len(),"physical_seeds":t.seeds.len(),"actions":t.actions,"action_world_evaluations":t.worlds,"terminal_evaluations":t.terminal,"roots_with_runner_up_within_0_01":t.close_roots,"actions_within_0_01":t.within_one_pp,"plan_sha256":ph,"files":t.shards});
    let p = Path::new(&a[2]);
    let mut f = tempfile::NamedTempFile::new_in(p.parent().context("parent")?)?;
    serde_json::to_writer_pretty(&mut f, &receipt)?;
    f.persist_noclobber(p)?;
    println!("{} distinct roots, {} actions", t.keys.len(), t.actions);
    Ok(())
}
