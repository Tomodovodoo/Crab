use super::*;
use crab_arena::{cf_shard::Key, searched_root::afterfield::Scorer};
use crab_core::player::View;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};

#[derive(Deserialize, Serialize)]
struct Public {
    board: Vec<u8>,
    rack: crab_core::Rack,
    unseen: crab_core::Rack,
    scores: [i32; 2],
    opponent_count: usize,
    scoreless: u8,
}

impl Public {
    fn view(&self) -> Result<View> {
        Ok(View {
            board: self.board.as_slice().try_into()?,
            rack: self.rack,
            unseen: self.unseen,
            scores: self.scores,
            opponent_rack_size: self.opponent_count,
            scoreless: self.scoreless,
            last: None,
        })
    }
}

#[derive(Deserialize)]
struct Position {
    seed: u64,
    view: Public,
}

#[derive(Deserialize)]
struct Selected {
    #[serde(flatten)]
    position: Position,
    field: Vec<(Key, i32)>,
    picks: [usize; 4],
}

const NATIVE_DOMAIN: u64 = 0xa71639ea75790c4d;

fn finalists(choice: &crab_core::player::Choice) -> Vec<(Key, i32)> {
    choice
        .candidates
        .iter()
        .take(4)
        .map(|c| (Key::from(c.action), c.score))
        .collect()
}

fn tape(seed: u64, domain: u64, n: usize) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(seed ^ domain);
    (0..n).map(|_| rng.next_u64()).collect()
}

/// Freeze the real fixed-work D6 decision from its native field before the
/// neural predictions are opened. This control may nominate an extra move.
pub(super) fn native(args: &[String]) -> Result<()> {
    use crab_core::player::cutoff;
    use std::time::Duration;
    let [kwg, klv, positions, out, limit, rounds] = args else {
        anyhow::bail!("value-native KWG KLV POSITIONS OUTPUT ROOTS ROUNDS")
    };
    let (limit, rounds): (usize, u64) = (limit.parse()?, rounds.parse()?);
    ensure!(
        limit > 0
            && rounds > 0
            && factual::digest(kwg.as_ref())? == factual::GRAPH
            && factual::digest(klv.as_ref())?
                == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let workers = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let source = factual::digest(positions.as_ref())?;
    let config = json!([
        "native-d6",
        source,
        limit,
        rounds,
        factual::digest(&std::env::current_exe()?)?
    ]);
    let parts = grades::Parts::new(out.as_ref(), &config.to_string())?;
    let mut seeds = Vec::new();
    let mut seen = HashSet::new();
    for (i, line) in BufReader::new(fs::File::open(positions)?)
        .lines()
        .take(limit)
        .enumerate()
    {
        let row: Position = serde_json::from_str(&line?)?;
        ensure!(seen.insert(row.seed));
        seeds.push(row.seed);
        if parts.paused() {
            return Ok(());
        }
        if parts.done(i) {
            continue;
        }
        let v = row.view.view()?;
        let start = Instant::now();
        let choice = cutoff::search_deep(
            &lex,
            &klv,
            &v,
            row.seed ^ NATIVE_DOMAIN,
            start + Duration::from_secs(600),
            rounds,
            &workers,
        );
        ensure!(
            choice.rounds == rounds,
            "D6 stopped early at seed {}: {} rounds",
            row.seed,
            choice.rounds
        );
        parts.save(i,&json!({"seed":row.seed,"view":row.view,"action":[Key::from(choice.action),choice.score],
            "top4":finalists(&choice),"rounds":choice.rounds,"field":choice.candidates.len(),"source":source,"elapsed_ms":start.elapsed().as_secs_f64()*1000.}))?;
    }
    ensure!(seeds.len() == limit);
    parts.publish(&seeds)
}

/// Compare both raw orientations on the same frozen menus. Canonical inputs
/// must match byte for byte before CUDA, and every raw scalar head after CUDA.
pub(super) fn orientation(dev: &Path, model: &str, limit: usize, out: &Path) -> Result<()> {
    use crab_inference::lane::SearchedScorer;
    let fields = fit::load(dev, "dev")?;
    ensure!((1..=fields.len()).contains(&limit) && !out.exists());
    let mut net = if model == "bytes" {
        None
    } else {
        Some(SearchedScorer::load_afterfield(model.as_ref()).map_err(anyhow::Error::msg)?)
    };
    let mut tmp = tempfile::NamedTempFile::new_in(out.parent().context("output parent")?)?;
    let mut writer = BufWriter::new(tmp.as_file_mut());
    writeln!(
        writer,
        "{}",
        json!({"schema":"public-scalar-orientation-v1","fields":limit,
        "source":factual::digest(&dev.join("manifest.json"))?,
        "checkpoint":if net.is_some(){Some(factual::digest(model.as_ref())?)}else{None}})
    )?;
    let mut packed = Vec::with_capacity(Observation::PACKED);
    let mut other = Vec::with_capacity(Observation::PACKED);
    for batch in fields[..limit].chunks(8) {
        let mut raw = Vec::new();
        let mut mirror = Vec::new();
        let mut can_a = Vec::new();
        let mut can_b = Vec::new();
        let mut flips = Vec::new();
        for row in batch.iter().flat_map(|g| &g.rows) {
            let t = row.obs.transposed();
            let mut a = row.obs.clone();
            let mut b = t.clone();
            flips.push(a.canonicalize());
            b.canonicalize();
            packed.clear();
            other.clear();
            a.pack(&mut packed);
            b.pack(&mut other);
            ensure!(packed == other, "noninvariant packed scalar observation");
            raw.push(row.obs.clone());
            mirror.push(t);
            can_a.push(a);
            can_b.push(b);
        }
        let mut heads: [Vec<f32>; 4] = Default::default();
        if let Some(net) = &mut net {
            for (v, x) in heads.iter_mut().zip([raw, mirror, can_a, can_b]) {
                net.predict(&x, v).map_err(anyhow::Error::msg)?;
                ensure!(v.len() == x.len() * OUTPUT && v.iter().all(|y| y.is_finite()));
            }
            ensure!(
                heads[2]
                    .iter()
                    .zip(&heads[3])
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "canonical scalar output differs under transpose"
            );
        }
        let mut i = 0;
        for root in batch {
            let first = i;
            let mut rows = Vec::new();
            for row in &root.rows {
                if net.is_some() {
                    let forecasts: [(f32, f64); 3] = std::array::from_fn(|k| {
                        let y = &heads[k][i * OUTPUT..];
                        (
                            row.label[1] + y[0],
                            1. / (1. + (-f64::from(row.label[2] + y[3])).exp()),
                        )
                    });
                    rows.push(forecasts);
                }
                i += 1;
            }
            writeln!(
                writer,
                "{}",
                json!({"seed":root.seed,"identity":root.identity,"canonical_transposes":&flips[first..i],"policy_and_terminal":rows})
            )?;
        }
    }
    writer.flush()?;
    drop(writer);
    tmp.persist_noclobber(out)?;
    Ok(())
}

/// One actual acting view per unused physical development seed. The hash
/// chooses a turn without inspecting its alternatives, predictions or outcome.
pub(super) fn positions(facts: &Path, output: &Path, exclude: &[String]) -> Result<()> {
    use sha2::{Digest, Sha256};
    #[derive(Deserialize)]
    struct Seed {
        seed: u64,
    }
    ensure!(!exclude.is_empty() && !output.exists());
    let mut used = HashSet::new();
    for path in exclude {
        for line in BufReader::new(fs::File::open(path)?).lines() {
            used.insert(serde_json::from_str::<Seed>(&line?)?.seed);
        }
    }
    let mut chosen = BTreeMap::new();
    factual::read(facts, "dev", |r| {
        if r.eligible
            && r.input.bag >= 15
            && r.input.scoreless < 4
            && r.ply > 0
            && !used.contains(&r.seed)
        {
            let key: [u8; 32] = Sha256::digest(
                [b"public-value-panel/turn/1".as_slice(), &r.input.identity()].concat(),
            )
            .into();
            let entry = chosen.entry(r.seed).or_insert((key, r.input.view()));
            if key < entry.0 {
                *entry = (key, r.input.view());
            }
        }
        Ok(())
    })?;
    let mut rows: Vec<_> = chosen.into_iter().collect();
    // Randomize prefix membership independently of the source actor or seed block.
    rows.shuffle(&mut StdRng::seed_from_u64(0x9a9464e19a5c73dd));
    let mut tmp = tempfile::NamedTempFile::new_in(output.parent().context("output parent")?)?;
    let mut writer = BufWriter::new(tmp.as_file_mut());
    for (seed, (_, v)) in &rows {
        let p = Public {
            board: v.board.to_vec(),
            rack: v.rack,
            unseen: v.unseen,
            scores: v.scores,
            opponent_count: v.opponent_rack_size,
            scoreless: v.scoreless,
        };
        writeln!(writer, "{}", json!({"seed":seed,"view":p}))?;
    }
    writer.flush()?;
    drop(writer);
    tmp.persist_noclobber(output)?;
    println!(
        "{}",
        json!({"roots":rows.len(),"excluded_seeds":used.len(),"sha256":factual::digest(output)?})
    );
    Ok(())
}

pub(super) fn run(command: &str, args: &[String]) -> Result<()> {
    let [kwg, leaves, input, output, workers, tail @ ..] = args else {
        anyhow::bail!(
            "value-search KWG KLV POSITIONS OUTPUT WORKERS CHECKPOINT ROOTS WORLDS REPLY_WIDTH | value-grade KWG KLV PICKS OUTPUT WORKERS WORLDS"
        )
    };
    let workers: usize = workers.parse()?;
    ensure!(workers > 0);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    ensure!(factual::digest(kwg.as_ref())? == factual::GRAPH);
    ensure!(
        factual::digest(leaves.as_ref())?
            == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let hash = factual::digest(input.as_ref())?;
    let lines = BufReader::new(fs::File::open(input)?).lines();
    let mut unique = HashSet::new();
    if matches!(
        command,
        "value-search" | "value-search-canonical" | "value-search-guarded"
    ) {
        let guarded = command == "value-search-guarded";
        let canonical = command == "value-search-canonical";
        let [weights, limit, worlds, width] = tail else {
            anyhow::bail!("need CHECKPOINT ROOTS WORLDS REPLY_WIDTH")
        };
        let (limit, worlds, width): (usize, usize, usize) =
            (limit.parse()?, worlds.parse()?, width.parse()?);
        ensure!(limit > 0 && worlds > 0 && width > 0);
        let weights_sha = factual::digest(weights.as_ref())?;
        let config = json!([
            command,
            hash,
            weights_sha,
            limit,
            worlds,
            width,
            workers,
            factual::digest(&std::env::current_exe()?)?
        ]);
        let parts = grades::Parts::new(output.as_ref(), &config.to_string())?;
        let mut seeds = Vec::new();
        let (mut net, checkpoint) = if guarded {
            use std::io::Read;
            let path = Path::new(weights);
            ensure!(
                path.extension().is_some_and(|ext| ext == "json"),
                "guarded selection requires an admission/value bundle"
            );
            let bundle: serde_json::Value = serde_json::from_slice(&fs::read(path)?)?;
            let prior = bundle["admission"]["file"]
                .as_str()
                .context("missing admission weights")?;
            let mut magic = [0; 8];
            fs::File::open(path.with_file_name(prior))?.read_exact(&mut magic)?;
            ensure!(
                &magic == b"CRABAF01",
                "guarded root admission requires the cheap AF01 prior"
            );
            let value = bundle["value"]["sha256"]
                .as_str()
                .context("missing value digest")?;
            let net = Scorer::load_cutoff(path)?;
            ensure!(
                factual::digest(path)? == weights_sha,
                "bundle changed during load"
            );
            (net, value.to_owned())
        } else {
            (Scorer::load(weights.as_ref())?, weights_sha.clone())
        };
        for line in lines {
            // Only the public position and seed are deserialized. The source
            // may also contain a prior experiment's predictions or grades.
            let row: Position = serde_json::from_str(&line?)?;
            let v = row.view.view()?;
            let bag = usize::from(v.unseen.iter().sum::<u8>()) - v.opponent_rack_size;
            if bag < 15 || v.scoreless >= 4 {
                continue;
            }
            ensure!(unique.insert(row.seed), "duplicate physical seed");
            let i = seeds.len();
            seeds.push(row.seed);
            if parts.paused() {
                return Ok(());
            }
            if !parts.done(i) {
                let start = Instant::now();
                let draws = tape(row.seed, 0x4290c4c6cfdcdf19, worlds);
                let (backup, guard) = if guarded {
                    let native = crab_core::player::cutoff::search_deep(
                        &lex,
                        &klv,
                        &v,
                        row.seed ^ NATIVE_DOMAIN,
                        start + std::time::Duration::from_secs(600),
                        64,
                        &pool,
                    );
                    ensure!(native.rounds == 64, "incomplete fixed-work native guard");
                    let native_ms = start.elapsed().as_secs_f64() * 1000.;
                    let (backup, additions) =
                        net.guarded_public_backup(&lex, &klv, &v, &draws, width, &pool, &native)?;
                    (
                        backup,
                        Some(
                            json!({"native_top":finalists(&native), "additions":additions, "rounds":native.rounds,"native_ms":native_ms,
                        "af02_root_rows":0,"bundle_sha256":weights_sha}),
                        ),
                    )
                } else {
                    (
                        net.public_backup(&lex, &klv, &v, &draws, width, &pool, canonical)?,
                        None,
                    )
                };
                let picks: [usize; 4] = std::array::from_fn(|k| {
                    (0..backup.values.len())
                        .max_by(|&a, &b| {
                            backup.values[a][k]
                                .total_cmp(&backup.values[b][k])
                                .then(b.cmp(&a))
                        })
                        .unwrap()
                });
                let field: Vec<_> = backup
                    .field
                    .iter()
                    .map(|c| (Key::from(c.action), c.score))
                    .collect();
                let mut record = json!({"seed":row.seed,"view":row.view,"field":field,"values":backup.values,"picks":picks,
                    "worlds":worlds,"width":width,"checkpoint":checkpoint,"source":hash,"canonical":canonical,
                    "root_rows":backup.root_rows,"leaf_rows":backup.leaf_rows,"leaf_batches":backup.batches,
                    "elapsed_ms":start.elapsed().as_secs_f64()*1000.});
                if let Some(guard) = guard {
                    record["guard"] = guard;
                }
                parts.save(i, &record)?;
            }
            if seeds.len() == limit {
                break;
            }
        }
        ensure!(
            seeds.len() == limit,
            "insufficient distinct in-support positions"
        );
        parts.publish(&seeds)
    } else {
        let [worlds] = tail else {
            anyhow::bail!("need grading WORLDS")
        };
        let worlds: usize = worlds.parse()?;
        ensure!(worlds > 0);
        let config = json!([
            command,
            hash,
            worlds,
            factual::digest(&std::env::current_exe()?)?
        ]);
        let parts = grades::Parts::new(output.as_ref(), &config.to_string())?;
        let mut seeds = Vec::new();
        for (i, line) in lines.enumerate() {
            let row: Selected = serde_json::from_str(&line?)?;
            let seed = row.position.seed;
            ensure!(unique.insert(seed));
            seeds.push(seed);
            if parts.paused() {
                return Ok(());
            }
            if parts.done(i) {
                continue;
            }
            let v = row.position.view.view()?;
            let legal = generate(
                &lex,
                &v.board,
                &[v.rack],
                usize::from(v.unseen.iter().sum::<u8>()) - v.opponent_rack_size,
            );
            let menu = row
                .field
                .into_iter()
                .map(|(key, score)| {
                    let m = legal
                        .iter()
                        .find(|m| m.score == score && Key::from(m.action) == key)
                        .context("invalid field move")?;
                    Ok(Candidate {
                        action: m.action,
                        score,
                        prior: 0.,
                        samples: 0,
                        mean: 0.,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            ensure!(row.picks.iter().all(|&j| j < menu.len()));
            let draws = tape(seed, 0xbe53a193795b3b4d, worlds);
            let spreads = grades::spreads(&lex, &klv, &v, &menu, row.picks, &draws, &pool)?;
            parts.save(i, &json!({"seed":seed,"picks":row.picks,"picks_sha256":hash,"draws":draws,"spreads":spreads}))?;
        }
        ensure!(!seeds.is_empty());
        parts.publish(&seeds)
    }
}
