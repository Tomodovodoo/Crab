//! Keep the whole native/neural/classical field fixed when comparing epochs.
use super::*;
use crab_arena::{
    cf_shard::Key,
    searched_root::afterfield::{Scorer, Work},
};
use crab_core::player::cutoff;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::time::Duration;

fn packed(c: &Candidate) -> Value {
    json!([Key::from(c.action), c.score, c.prior])
}

fn decode(v: &Value) -> Result<Candidate> {
    let (key, score, prior): (Key, i32, f32) = serde_json::from_value(v.clone())?;
    let action = match key {
        Key::Place(p) => Action::Place(p),
        Key::Exchange(r) => Action::Exchange(r),
        Key::Pass => Action::Pass,
    };
    ensure!(prior.is_finite());
    Ok(Candidate {
        action,
        score,
        prior,
        samples: 0,
        mean: 0.,
    })
}

pub(super) fn run(
    mode: &str,
    k: &Path,
    l: &Path,
    source: &Path,
    out: &Path,
    tail: &[String],
) -> Result<()> {
    let plan: Value = serde_json::from_slice(&fs::read(source.join("plan.json"))?)?;
    ensure!(
        plan["split"] == "dev"
            && plan["klv"] == factual::digest(l)?
            && factual::digest(k)? == factual::GRAPH
    );
    let source_hash = factual::digest(&source.join("release.json"))?;
    let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(std::thread::available_parallelism()?.get())
        .build()?;
    let bin = factual::digest(&std::env::current_exe()?)?;
    let mut inputs = vec![];
    let mut model = None;
    let mut worlds = 64u64;
    let mut checkpoint = None;
    let mut hashes = vec![];
    // Older receipts predate the explicit settlement protocol identifier. This
    // immutable E2 grade used the same seed stream and referee policy below.
    const ORIGINAL: &str = "51ec67db2c83614d21a6486dd4e6937df0d6f25c7aa6b674d1bc8148d094ef1d";
    const PROTOCOL: &str = "square/guard-epoch-grade-v1:64:searched:8:8192";
    let mut cache = None;
    let paths: &[String] = match (mode, tail) {
        ("square-guard-native", [n]) => {
            worlds = n.parse()?;
            ensure!(matches!(worlds, 64 | 1200));
            &[]
        }
        ("square-guard-admit", [path, tape @ ..]) if tape.len() == 1 => {
            model = Some(Scorer::load(path.as_ref())?);
            checkpoint = Some(factual::digest(path.as_ref())?);
            tape
        }
        ("square-guard-picks", [path, tape @ ..]) if tape.len() == 1 => {
            model = Some(Scorer::load_cutoff(path.as_ref())?);
            checkpoint = Some(factual::digest(path.as_ref())?);
            tape
        }
        ("square-guard-grade", tapes) if tapes.len() == 4 => tapes,
        ("square-guard-grade", [tapes @ .., path, sha]) if tapes.len() == 4 => {
            let hash = factual::digest(path.as_ref())?;
            ensure!(hash == *sha, "different prior grade");
            let rows = fs::read_to_string(path)?
                .lines()
                .map(serde_json::from_str::<Value>)
                .collect::<Result<Vec<_>, _>>()?;
            ensure!(rows.len() == 512);
            let plan = &rows[0]["run"];
            ensure!(
                plan["mode"] == "square-guard-grade"
                    && plan["source"] == source_hash
                    && plan["worlds"] == 64
            );
            ensure!(
                plan["settlement_protocol"] == PROTOCOL || hash == ORIGINAL,
                "unknown settlement protocol"
            );
            ensure!(rows.iter().all(|r| r["run"] == *plan));
            cache = Some((hash, rows));
            tapes
        }
        ("square-guard-calibrate", tapes) if tapes.len() == 2 => tapes,
        _ => anyhow::bail!(
            "expected native WORLDS, admit B NATIVE64, picks BUNDLE ADMISSION, or grade NATIVE64 NATIVE1200 EARLIER LATER"
        ),
    };
    for p in paths {
        hashes.push(factual::digest(p.as_ref())?);
        let rows = fs::read_to_string(p)?
            .lines()
            .map(serde_json::from_str::<Value>)
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(rows.len() == 512);
        inputs.push(rows);
    }
    let mut run = json!({"mode":mode,"source":source_hash,"binary":bin,"worlds":worlds,"checkpoint":checkpoint,"input_sha256":hashes});
    if mode == "square-guard-grade" {
        run["settlement_protocol"] = json!(PROTOCOL);
        run["cached_grade_sha256"] = json!(cache.as_ref().map(|(h, _)| h));
    }
    let receipt = format!("{:x}", Sha256::digest(serde_json::to_vec(&run)?));
    let parts = grades::Parts::new(out, &receipt)?;
    let mut seeds = vec![];
    searched_root::read(source, |g| {
        let i = seeds.len();
        seeds.push(g.seed);
        if parts.done(i) || parts.paused() {
            return Ok(());
        }
        let id = json!(g.identity);
        let sample = u64::from_le_bytes(
            Sha256::digest([b"square/fixed-menu-v1".as_slice(), &g.identity].concat())[..8]
                .try_into()?,
        );
        for input in &inputs {
            ensure!(
                input[i]["identity"] == id
                    && input[i]["seed"] == g.seed
                    && input[i]["search_seed"] == sample
                    && input[i]["run"]["source"] == source_hash
            );
        }
        let (view, _) = g.view_and_candidates()?;
        let end = Instant::now() + Duration::from_secs(300);
        let mut row =
            json!({"seed":g.seed,"identity":id,"bag":g.bag,"search_seed":sample,"run":run});
        match mode {
            "square-guard-native" => {
                let c = cutoff::search_deep(&lex, &klv, &view, sample, end, worlds, &workers);
                ensure!(c.rounds == worlds && c.candidates.iter().all(|a| a.samples == worlds));
                row["top"] = json!(c.candidates.iter().take(4).map(packed).collect::<Vec<_>>());
                row["choice"] = packed(&c.candidates[0]);
            }
            "square-guard-admit" => {
                let native = &inputs[0][i];
                ensure!(
                    native["run"]["mode"] == "square-guard-native" && native["run"]["worlds"] == 64
                );
                let ranked = native["top"]
                    .as_array()
                    .context("missing D6 finalists")?
                    .iter()
                    .map(decode)
                    .collect::<Result<Vec<_>>>()?;
                let mut work = Work::default();
                let (legal, eq, scores) = model
                    .as_mut()
                    .unwrap()
                    .rank(&lex, &klv, &view, &workers, end, &mut work)?
                    .context("incomplete admission")?;
                let mut field = root_field::shortlist_by_equity(&legal, &eq, &eq, &scores, 16);
                row["original_nominee_present"] =
                    json!(field.iter().any(|a| a.action == ranked[0].action));
                for c in &ranked {
                    ensure!(
                        legal
                            .iter()
                            .any(|a| a.action == c.action && a.score == c.score)
                    );
                }
                row["added"] = json!(root_field::include_native_finalists(&mut field, &ranked));
                ensure!(
                    ranked
                        .iter()
                        .all(|c| field.iter().any(|a| a.action == c.action))
                );
                row["field"] = json!(field.iter().map(packed).collect::<Vec<_>>());
                row["legal"] = json!(legal.len());
            }
            "square-guard-picks" => {
                let admission = &inputs[0][i];
                ensure!(admission["run"]["mode"] == "square-guard-admit");
                let field = admission["field"]
                    .as_array()
                    .context("no guarded union")?
                    .iter()
                    .map(decode)
                    .collect::<Result<Vec<_>>>()?;
                let mut work = Work::default();
                let scorer = model.as_mut().unwrap();
                let root_only = scorer.root_value_only();
                let c = scorer.cutoff_field(
                    &lex, &klv, &view, field, sample, end, worlds, &workers, &mut work,
                )?;
                ensure!(
                    (if root_only {
                        c.rounds <= 1
                    } else {
                        c.rounds == worlds
                    }) && c.candidates.iter().all(|a| a.samples == c.rounds)
                );
                row["rounds_per_action"] = json!(c.rounds);
                // This is the live actor's zero-neural-row fallback. The
                // admission registration carries the exact native nominee.
                row["choice"] = if work.committed_neural == 0 {
                    admission["native_choice"].clone()
                } else {
                    packed(&c.candidates[0])
                };
                row["cutoff_choice"] = packed(&c.candidates[0]);
                row["ranked_values"] = json!(
                    c.candidates
                        .iter()
                        .map(|a| json!([packed(a), a.mean, a.samples]))
                        .collect::<Vec<_>>()
                );
                row["value"] = json!(work.committed_neural);
                row["settled"] = json!(work.committed_settlements);
                row["bypassed"] = json!(work.native_bypasses);
                row["field"] = json!(c.candidates.len());
                ensure!(
                    !row["choice"].is_null()
                        && work.committed_neural
                            + work.committed_settlements
                            + work.native_bypasses
                            == c.rounds * c.candidates.len() as u64
                );
            }
            "square-guard-calibrate" => {
                ensure!(
                    inputs
                        .iter()
                        .all(|t| t[i]["run"]["mode"] == "square-guard-picks")
                        && inputs[0][i]["run"]["input_sha256"]
                            == inputs[1][i]["run"]["input_sha256"]
                );
                let consulted = inputs
                    .iter()
                    .all(|t| t[i]["value"].as_u64().is_some_and(|n| n > 0));
                row["consulted"] = json!(consulted);
                row["sampled"] = json!(i % 4 == 0);
                if consulted && i % 4 == 0 {
                    let mut choices = vec![];
                    let mut forecasts = vec![];
                    for tape in &inputs {
                        let ranked = tape[i]["ranked_values"]
                            .as_array()
                            .context("missing guarded forecasts")?;
                        ensure!(ranked[0][0] == tape[i]["choice"]);
                        if ranked.len() < 2 {
                            break;
                        }
                        for record in &ranked[..2] {
                            ensure!(
                                record[2].as_u64()
                                    == Some(tape[i]["rounds_per_action"].as_u64().unwrap_or(64))
                            );
                            choices.push(decode(&record[0])?);
                            forecasts
                                .push(record[1].as_f64().context("missing match expectation")?);
                        }
                    }
                    if choices.len() == 4 {
                        let mut rng = StdRng::from_seed(
                            Sha256::digest(
                                [b"square/guard-calibration-v1".as_slice(), &g.identity].concat(),
                            )
                            .into(),
                        );
                        let draws = (0..64).map(|_| rng.next_u64()).collect::<Vec<_>>();
                        row["forecasts"] = json!(forecasts);
                        row["spreads"] = json!(grades::spreads(
                            &lex,
                            &klv,
                            &view,
                            &choices,
                            [0, 1, 2, 3],
                            &draws,
                            &workers
                        )?);
                    }
                }
            }
            _ => {
                let picks = inputs
                    .iter()
                    .map(|r| decode(&r[i]["choice"]))
                    .collect::<Result<Vec<_>>>()?;
                ensure!(
                    inputs[0][i]["run"]["mode"] == "square-guard-native"
                        && inputs[0][i]["run"]["worlds"] == 64
                        && inputs[1][i]["run"]["mode"] == "square-guard-native"
                        && inputs[1][i]["run"]["worlds"] == 1200
                        && inputs[2][i]["run"]["mode"] == "square-guard-picks"
                        && inputs[3][i]["run"]["mode"] == "square-guard-picks"
                        && inputs[2][i]["run"]["input_sha256"]
                            == inputs[3][i]["run"]["input_sha256"]
                );
                let legal = generate(&lex, &view.board, &[view.rack], usize::from(g.bag));
                ensure!(picks.iter().all(|c| {
                    legal
                        .iter()
                        .any(|a| a.action == c.action && a.score == c.score)
                }));
                row["actions"] = json!(picks.iter().map(packed).collect::<Vec<_>>());
                row["coverage"] = json!(
                    inputs[2..]
                        .iter()
                        .map(|r| [&r[i]["value"], &r[i]["settled"], &r[i]["bypassed"]])
                        .collect::<Vec<_>>()
                );
                let mut rng = StdRng::from_seed(
                    Sha256::digest(
                        [b"square/guard-epoch-grade-v1".as_slice(), &g.identity].concat(),
                    )
                    .into(),
                );
                let draws = (0..64).map(|_| rng.next_u64()).collect::<Vec<_>>();
                let spreads = if picks.iter().all(|c| c.action == picks[0].action) {
                    vec![]
                } else if let Some((_, old)) = &cache {
                    let prev = &old[i];
                    ensure!(
                        prev["identity"] == id
                            && prev["seed"] == g.seed
                            && prev["search_seed"] == sample
                    );
                    let keys: [Value; 4] = serde_json::from_value(prev["actions"].clone())?;
                    let actions = keys.iter().map(decode).collect::<Result<Vec<_>>>()?;
                    let old_spreads: Vec<[i32; 4]> =
                        serde_json::from_value(prev["spreads"].clone())?;
                    ensure!(
                        old_spreads.len() == draws.len()
                            || (old_spreads.is_empty()
                                && actions.iter().all(|c| c.action == actions[0].action
                                    && c.score == actions[0].score))
                    );
                    let columns: [Option<Vec<i32>>; 4] = std::array::from_fn(|j| {
                        let k = actions.iter().position(|c| {
                            c.action == picks[j].action && c.score == picks[j].score
                        })?;
                        (!old_spreads.is_empty())
                            .then(|| old_spreads.iter().map(|r| r[k]).collect())
                    });
                    row["reused_columns"] = json!(columns.iter().filter(|c| c.is_some()).count());
                    grades::spreads_reusing(
                        &lex,
                        &klv,
                        &view,
                        &picks,
                        [0, 1, 2, 3],
                        &draws,
                        &workers,
                        columns.each_ref().map(Option::as_deref),
                        i % draws.len(),
                    )?
                } else {
                    grades::spreads(&lex, &klv, &view, &picks, [0, 1, 2, 3], &draws, &workers)?
                };
                row["spreads"] = json!(spreads);
            }
        }
        if mode == "square-guard-admit" {
            row["native_choice"] = inputs[0][i]["choice"].clone();
        }
        parts.save(i, &row)
    })?;
    ensure!(seeds.len() == 512);
    if !parts.paused() {
        parts.publish(&seeds)?;
    }
    Ok(())
}
