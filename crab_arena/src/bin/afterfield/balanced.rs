use super::*;
use crab_core::warm;
use searched_root::afterfield::Scorer;
use serde_json::Value;

/// Score the frozen choices on the registered calibration subset, including
/// agreements and fallbacks. Nothing here participates in timed selection.
pub(crate) fn forecasts(
    k: &Path,
    l: &Path,
    reg: &Path,
    arms: &Path,
    picks: &Path,
    out: &Path,
) -> Result<()> {
    let trials = registered_trials(k, l, reg)?;
    let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let source_hash = factual::digest(picks)?;
    let arm_hash = factual::digest(arms)?;
    let list: Vec<(String, std::path::PathBuf, String)> = serde_json::from_slice(&fs::read(arms)?)?;
    let mut scorers = vec![];
    for (_, path, sha) in &list {
        ensure!(factual::digest(path)? == *sha);
        scorers.push(Scorer::load_cutoff(path)?);
    }
    let raw = fs::read_to_string(picks)?;
    ensure!(raw.lines().count() == trials.len());
    let mut output = Vec::new();
    for (i, (r, line)) in trials.iter().zip(raw.lines()).enumerate() {
        if i % CALIBRATION_STRIDE != 0 {
            continue;
        }
        let sealed: Value = serde_json::from_str(line)?;
        ensure!(
            sealed["seed"] == r.seed
                && sealed["identity"] == json!(r.input.identity())
                && sealed["inputs"]
                    .as_str()
                    .and_then(|v| v.split_whitespace().nth(1))
                    == Some(arm_hash.as_str())
        );
        let v = r.input.view();
        let legal = generate(&lex, &v.board, &[v.rack], usize::from(r.input.bag));
        let equity = root_field::root_equity(&klv, &v.rack, &legal);
        let mut estimates = vec![];
        for (j, (net, (name, _, sha))) in scorers.iter_mut().zip(&list).enumerate() {
            ensure!(sealed["names"][j + 1] == *name && sealed["bundles"][j] == *sha);
            let a = &sealed["choices"][j + 1];
            let idx = legal
                .iter()
                .position(|m| a["action"] == json!(Key::from(m.action)) && a["score"] == m.score)
                .context("calibration action missing")?;
            let m = &legal[idx];
            let candidate = [Candidate {
                action: m.action,
                score: m.score,
                prior: equity[idx],
                samples: 0,
                mean: 0.,
            }];
            let blend = net.square_values(&lex, &v, &candidate)?[0];
            let direct = net.menu_predictions(&lex, &v, &candidate)?.0[0][2];
            let margin = v.scores[0] + m.score - v.scores[1];
            estimates.push(json!({"arm":name,"direct":direct,"blend":blend,
                "spread_mp":(margin.abs()<190).then_some(2.*blend-direct),"margin":margin}));
        }
        writeln!(
            output,
            "{}",
            json!({"index":i,"seed":r.seed,"identity":r.input.identity(),
            "picks_sha256":source_hash,"predictions":estimates})
        )?;
    }
    fs::File::create_new(out)?.write_all(&output)?;
    Ok(())
}

pub(crate) fn freeze(games: &Path, dir: &Path) -> Result<()> {
    let manifest: Value = serde_json::from_slice(&fs::read(games.join("manifest.json"))?)?;
    ensure!(
        manifest["schema"] == "afterfield-d6-trajectories-v1"
            && manifest["config"]["worlds"] == 16
            && manifest["config"]["games"] == 240
            && manifest["kwg_sha256"] == factual::GRAPH
    );
    let first = manifest["config"]["first_seed"]
        .as_u64()
        .context("first physical seed")?;
    let mut choices = BTreeMap::<u64, ([u8; 32], Value)>::new();
    for part in manifest["shards"].as_array().context("game shards")? {
        let path = games.join(part["file"].as_str().context("shard path")?);
        ensure!(part["sha256"] == factual::digest(&path)?);
        for r in warm::read_observers(&path)?
            .into_iter()
            .filter(|r| r.to_move && r.scoreless < 5)
        {
            ensure!((first..first + 240).contains(&r.seed));
            let band = [8..15, 15..31, 31..86][((r.seed - first) % 3) as usize].clone();
            if !band.contains(&r.bag) {
                continue;
            }
            let key: [u8; 32] =
                Sha256::digest(format!("balanced/turn/{}/{}", r.seed, r.ply)).into();
            if choices
                .get(&r.seed)
                .is_some_and(|(before, _)| *before <= key)
            {
                continue;
            }
            choices.insert(
                r.seed,
                (
                    key,
                    json!({"seed":r.seed,"ply":r.ply,"view":{
                "board":r.board.as_slice(),"rack":r.rack,"unseen":r.unseen,"scores":r.scores,
                "scoreless":r.scoreless,"opponent_count":r.opponent_rack_size}}),
                ),
            );
        }
    }
    let mut order = vec![];
    for j in 0..3 {
        let mut band = choices
            .keys()
            .filter(|&&seed| (seed - first) % 3 == j)
            .copied()
            .collect::<Vec<_>>();
        band.sort_by_cached_key(|seed| Sha256::digest(format!("balanced/seed/{seed}")));
        ensure!(band.len() >= 64, "insufficient eligible games in band {j}");
        order.extend_from_slice(&band[..64]);
    }
    order.sort_by_cached_key(|seed| Sha256::digest(format!("balanced/order/{seed}")));
    fs::create_dir_all(dir)?;
    let mut data = Vec::new();
    for seed in order {
        writeln!(data, "{}", choices[&seed].1)?;
    }
    let file = dir.join("prefixes.jsonl");
    if file.exists() {
        ensure!(fs::read(&file)? == data)
    } else {
        fs::write(&file, data)?;
    }
    let plan = json!({"schema":"afterfield-stratified-panel-v1","roots":192,"file":"prefixes.jsonl",
        "sha256":factual::digest(&file)?,"kwg":factual::GRAPH,"klv":manifest["config"]["klv_sha256"],
        "worlds":128,"grant_ms":1000,"calibration":{"stride":4,"worlds":64},"first_seed":first,
        "last_seed_exclusive":first+240,"games_manifest":factual::digest(&games.join("manifest.json"))?,
        "sampling":"seed modulo three assigns a bag band; hash chooses one reached ply, 64 physical games per band"});
    let registration = dir.join("registration.json");
    if registration.exists() {
        ensure!(serde_json::from_slice::<Value>(&fs::read(registration)?)? == plan)
    } else {
        fs::write(registration, serde_json::to_vec_pretty(&plan)?)?;
    }
    Ok(())
}

/// Rotate the first player at each root and charge native admission to every
/// challenger. Use one native control on the same clock for the whole comparison.
pub(crate) fn run(
    k: &Path,
    l: &Path,
    reg: &Path,
    source: &Path,
    out: &Path,
    grade: bool,
    native_tape: Option<&Path>,
) -> Result<()> {
    let trials = registered_trials(k, l, reg)?;
    let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(if grade {
            std::thread::available_parallelism()?.get()
        } else {
            12
        })
        .build()?;
    let source_hash = factual::digest(source)?;
    let registration_hash = factual::digest(reg)?;
    let mut key = format!(
        "{} {} {}",
        registration_hash,
        source_hash,
        factual::digest(&std::env::current_exe()?)?
    );
    let prior_native = if let Some(path) = native_tape {
        ensure!(!grade && trials.len() == 512);
        let digest = factual::digest(path)?;
        key.push_str(&format!(" {digest}"));
        let data = fs::read_to_string(path)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<Vec<Pick>, _>>()?;
        ensure!(data.len() == trials.len());
        Some(data)
    } else {
        None
    };
    let original_panel = trials.len() == 512;
    let parts = grades::Parts::new(out, &key)?;
    let seeds = trials.iter().map(|r| r.seed).collect::<Vec<_>>();
    let mut nets = vec![];
    let mut names = vec![String::from("native")];
    let mut hashes = vec![];
    let mut tape = vec![];
    if grade {
        tape = fs::read_to_string(source)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<Vec<Value>, _>>()?;
        ensure!(tape.len() == trials.len());
    } else {
        let arms: Vec<(String, std::path::PathBuf, String)> =
            serde_json::from_slice(&fs::read(source)?)?;
        ensure!(!arms.is_empty() && arms.len() <= 3);
        for (name, path, hash) in arms {
            ensure!(factual::digest(&path)? == hash && !names.contains(&name));
            nets.push(Scorer::load_cutoff(&path)?);
            hashes.push(hash);
            names.push(name);
        }
    }
    for (i, r) in trials.into_iter().enumerate() {
        if parts.done(i) {
            continue;
        }
        if parts.paused() {
            return Ok(());
        }
        let v = r.input.view();
        let id = r.input.identity();
        if grade {
            let row = &tape[i];
            ensure!(
                row["seed"] == r.seed && row["identity"] == json!(id) && row["bag"] == r.input.bag
            );
            ensure!(
                row["inputs"]
                    .as_str()
                    .and_then(|k| k.split_whitespace().next())
                    == Some(registration_hash.as_str())
            );
            let acts = row["choices"].as_array().context("choices")?;
            ensure!((2..=4).contains(&acts.len()));
            let legal = generate(&lex, &v.board, &[v.rack], usize::from(r.input.bag));
            let mut field = vec![];
            for a in acts {
                let m = legal
                    .iter()
                    .find(|m| a["action"] == json!(Key::from(m.action)) && a["score"] == m.score)
                    .context("sealed action absent")?;
                field.push(Candidate {
                    action: m.action,
                    score: m.score,
                    prior: 0.,
                    samples: 0,
                    mean: 0.,
                });
            }
            let domain = if original_panel {
                b"afterfield-fresh/grade".as_slice()
            } else {
                b"balanced/terminal".as_slice()
            };
            let mut rng = StdRng::from_seed(Sha256::digest([domain, &id].concat()).into());
            let draws = (0..128).map(|_| rng.next_u64()).collect::<Vec<_>>();
            let spread = if i % CALIBRATION_STRIDE != 0
                && field.iter().all(|c| c.action == field[0].action)
            {
                json!([])
            } else {
                match field.len() {
                    2 => json!(grades::spreads(
                        &lex,
                        &klv,
                        &v,
                        &field,
                        [0, 1],
                        &draws,
                        &pool
                    )?),
                    3 => json!(grades::spreads(
                        &lex,
                        &klv,
                        &v,
                        &field,
                        [0, 1, 2],
                        &draws,
                        &pool
                    )?),
                    _ => json!(grades::spreads(
                        &lex,
                        &klv,
                        &v,
                        &field,
                        [0, 1, 2, 3],
                        &draws,
                        &pool
                    )?),
                }
            };
            parts.save(
                i,
                &json!({"seed":r.seed,"identity":id,"bag":r.input.bag,"picks_sha256":source_hash,
                "names":row["names"],"choices":acts,"spreads":spread}),
            )?;
        } else {
            let mut choices = vec![Value::Null; names.len()];
            let seed = r.seed ^ 0x667265736875;
            for ordinal in 0..names.len() {
                let j = match (prior_native.is_some(), ordinal) {
                    (true, 0) => 0,
                    (true, k) => 1 + (i + k - 1) % (names.len() - 1),
                    (false, k) => (i + k) % names.len(),
                };
                if j == 0
                    && let Some(prior) = &prior_native
                {
                    let p = &prior[i];
                    ensure!(p.seed == r.seed && p.identity == id && p.bag == r.input.bag);
                    choices[0] = json!({"action":p.moves[0],"score":p.scores[0],"elapsed_us":1000*p.elapsed_ms[0],
                        "worlds":p.native_worlds[0],"value":0,"fallback":false,"guard_us":0,"sealed_native":true});
                    continue;
                }
                let t = Instant::now();
                let until = t + Duration::from_secs(1);
                let (c, w) = if j == 0 {
                    (
                        cutoff::search_deep(&lex, &klv, &v, seed, until, u64::MAX, &pool),
                        Default::default(),
                    )
                } else {
                    nets[j - 1].search(&lex, &klv, &v, seed, until, u64::MAX, &pool)?
                };
                choices[j] = json!({"action":Key::from(c.action),"score":c.score,"elapsed_us":t.elapsed().as_micros() as u64,
                    "worlds":c.rounds,"value":w.committed_neural,"fallback":w.native_guard_fallback,"guard_us":w.native_guard_us});
            }
            parts.save(i,&json!({"seed":r.seed,"identity":id,"bag":r.input.bag,"names":names,"bundles":hashes,
                               "inputs":key,"choices":choices}))?;
        }
    }
    parts.publish(&seeds)
}
