//! Continue an EMA checkpoint on newly published completed games. Checkpoint
//! weights, Adam state and row exposures become visible in one transaction.
use super::*;
#[path = "frequency.rs"]
pub(crate) mod frequency;
#[path = "stream_geometry.rs"]
pub(crate) mod geometry;
#[path = "dense_history.rs"]
pub(crate) mod dense_history;
#[path = "stream_fork.rs"]
pub(crate) mod fork;
#[path = "stream_targets.rs"]
mod supervised;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    path::{Component, PathBuf},
    time::Duration,
};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Batch {
    generation: u64,
    source: String,
    split: String,
    manifest: PathBuf,
    sha256: String,
}

#[derive(Deserialize)]
struct Catalog {
    #[serde(skip)]
    digest: String,
    #[serde(skip)]
    raw: Vec<u8>,
    #[serde(default)]
    history: Vec<serde_json::Value>,
    schema: String,
    revision: u64,
    max_exposures: u8,
    #[serde(default)]
    retired: Vec<Batch>,
    batches: Vec<Batch>,
}

fn relative(path: &Path) -> bool {
    !path.as_os_str().is_empty() && path.components().all(|p| matches!(p, Component::Normal(_)))
}

impl Catalog {
    fn open(path: &Path, previous: &[Batch], retired: &[Batch], revision: u64) -> Result<Self> {
        let bytes = fs::read(path)?;
        let mut c: Self = serde_json::from_slice(&bytes)?;
        c.digest = format!("{:x}", Sha256::digest(&bytes));
        c.raw = bytes;
        let removed = c
            .retired
            .iter()
            .map(|b| (&b.manifest, b))
            .collect::<HashMap<_, _>>();
        let mut remaining = vec![];
        for b in previous {
            if let Some(prior) = removed.get(&b.manifest) {
                ensure!(**prior == *b, "retired batch changed");
            } else {
                remaining.push(b.clone());
            }
        }
        ensure!(
            c.schema == "square-stream-v1"
                && c.max_exposures == 2
                && c.revision >= revision
                && c.retired.starts_with(retired)
                && c.batches.starts_with(&remaining),
            "catalog rewrote its committed history"
        );
        ensure!(
            revision == 0
                || c.revision > revision
                || (c.batches == previous && c.retired == retired)
        );
        let mut unique = HashSet::new();
        for b in c.batches.iter().chain(&c.retired) {
            ensure!(
                matches!(b.split.as_str(), "train" | "dev")
                    && matches!(b.source.as_str(), "static" | "d6" | "neural")
                    && relative(&b.manifest)
                    && unique.insert(&b.manifest)
                    && b.sha256.len() == 64
            );
        }
        Ok(c)
    }
}

struct Excluded {
    seeds: HashSet<u64>,
    ids: Vec<[u8; 32]>,
}

fn pretraining(base: &Path) -> Result<Excluded> {
    let mut seeds = HashSet::new();
    let mut ids = vec![];
    for split in ["train", "dev"] {
        let m = manifest(base, split)?;
        ids.reserve(m.rows);
        for p in m.parts {
            let bytes = fs::read(base.join(split).join(&p.file))?;
            ensure!(
                bytes.len() == p.rows * settled::SIZE
                    && format!("{:x}", Sha256::digest(&bytes)) == p.sha256
            );
            for r in bytes.chunks_exact(settled::SIZE) {
                seeds.insert(u64::from_le_bytes(r[..8].try_into()?));
                ids.push(r[8..40].try_into()?);
            }
        }
    }
    ids.sort_unstable();
    ids.dedup();
    Ok(Excluded { seeds, ids })
}

/// The pretraining ledger covers repeated public identities even on fresh deals.
pub(crate) fn index(base: &Path, searched: Option<&Path>, out: &Path) -> Result<()> {
    let mut excluded = pretraining(base)?;
    let mut field_releases = Vec::new();
    if let Some(root) = searched {
        for split in ["train", "dev"] {
            let dir = root.join(split);
            let plan: serde_json::Value =
                serde_json::from_slice(&fs::read(dir.join("plan.json"))?)?;
            ensure!(plan["split"] == split);
            searched_root::read(&dir, |group| {
                excluded.seeds.insert(group.seed);
                excluded.ids.push(group.identity);
                Ok(())
            })?;
            field_releases.push(factual::digest(&dir.join("release.json"))?);
        }
        excluded.ids.sort_unstable();
        excluded.ids.dedup();
    }
    let mut seeds = excluded.seeds.into_iter().collect::<Vec<_>>();
    seeds.sort_unstable();
    let mut file =
        tempfile::NamedTempFile::new_in(out.parent().context("index output directory")?)?;
    {
        let mut writer = BufWriter::new(&mut file);
        writer.write_all(if searched.is_some() {
            b"CRABSE03"
        } else {
            b"CRABSE02"
        })?;
        for split in ["train", "dev"] {
            writer
                .write_all(factual::digest(&base.join(split).join("manifest.json"))?.as_bytes())?;
        }
        for digest in field_releases {
            writer.write_all(digest.as_bytes())?;
        }
        writer.write_all(&(seeds.len() as u64).to_le_bytes())?;
        for seed in seeds {
            writer.write_all(&seed.to_le_bytes())?;
        }
        for id in &excluded.ids {
            writer.write_all(id)?;
        }
        writer.flush()?;
    }
    file.persist_noclobber(out)?;
    Ok(())
}

fn exclusions(base: &Path, path: &Path) -> Result<Excluded> {
    let raw = fs::read(path)?;
    ensure!(raw.len() >= 136);
    for (i, split) in ["train", "dev"].into_iter().enumerate() {
        ensure!(
            raw[8 + 64 * i..72 + 64 * i]
                == *factual::digest(&base.join(split).join("manifest.json"))?.as_bytes()
        );
    }
    if &raw[..8] == b"CRABSE01" {
        let all = pretraining(base)?;
        ensure!(
            raw[136..].chunks_exact(8).remainder().is_empty()
                && (raw.len() - 136) / 8 == all.seeds.len()
                && raw[136..].chunks_exact(8).all(|s| all
                    .seeds
                    .contains(&u64::from_le_bytes(s.try_into().unwrap())))
        );
        return Ok(all);
    }
    let offset = match &raw[..8] {
        b"CRABSE02" => 136,
        b"CRABSE03" => {
            // The content-addressed index retains both searched field release hashes.
            ensure!(
                raw.get(136..264)
                    .is_some_and(|s| s.iter().all(u8::is_ascii_hexdigit))
            );
            264
        }
        _ => anyhow::bail!("unsupported stream exclusion index"),
    };
    let start = offset + 8;
    ensure!(raw.len() >= start);
    let count = usize::try_from(u64::from_le_bytes(raw[offset..start].try_into()?))?;
    ensure!(count <= (raw.len() - start) / 8);
    let end = start + 8 * count;
    ensure!((raw.len() - end) % 32 == 0);
    let seeds = raw[start..end]
        .chunks_exact(8)
        .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
        .collect::<HashSet<_>>();
    let ids = raw[end..]
        .chunks_exact(32)
        .map(|s| s.try_into().unwrap())
        .collect::<Vec<[u8; 32]>>();
    ensure!(seeds.len() == count && !ids.is_empty() && ids.windows(2).all(|p| p[0] < p[1]));
    Ok(Excluded { seeds, ids })
}

struct Window {
    rows: Vec<Sample>,
    origins: Vec<usize>,
    pretraining_duplicates: usize,
}

impl Window {
    fn open(
        dir: &Path,
        catalog: &Catalog,
        window: usize,
        arm: &str,
        excluded: &Excluded,
        targets: &TargetLedger,
    ) -> Result<Self> {
        let mut order = catalog
            .batches
            .iter()
            .enumerate()
            .filter(|(_, b)| b.split == "train" && (arm == "all" || b.source == arm))
            .collect::<Vec<_>>();
        // Keep recent generations. Static rows in a generation retire first.
        order.sort_by_key(|(i, b)| std::cmp::Reverse((b.source != "static", b.generation, *i)));
        let mut rows = Vec::new();
        let mut origins = Vec::new();
        let mut ids = HashSet::new();
        let mut pretraining_duplicates = 0;
        for (i, b) in order {
            let path = dir.join(&b.manifest);
            let bytes = fs::read(&path)?;
            ensure!(format!("{:x}", Sha256::digest(&bytes)) == b.sha256);
            let m: Corpus = serde_json::from_slice(&bytes)?;
            ensure!(
                m.schema == "afterfield-settled-v1"
                    && m.split == "train"
                    && m.parts.iter().map(|p| p.rows).sum::<usize>() == m.rows
            );
            ensure!(
                if b.source == "static" {
                    m.rows == m.static_rows
                } else {
                    m.static_rows == 0 && m.rows == m.factual_rows + m.searched_rows
                },
                "source differs from outcome provenance"
            );
            for p in m.parts.iter().rev() {
                ensure!(relative(p.file.as_ref()));
                let part = read_samples(&path.parent().unwrap().join(&p.file), p, "train")?;
                for r in part.into_iter().rev() {
                    ensure!(
                        !excluded.seeds.contains(&r.seed),
                        "stream reintroduced a physical deal from pretraining"
                    );
                    if excluded.ids.binary_search(&r.id).is_ok() {
                        pretraining_duplicates += 1;
                        continue;
                    }
                    // The same opening can recur in matched static and D6
                    // batches. Keep the newer source and one lifetime ledger key.
                    if targets.get(&r.id).is_some_and(|(seed, _)| *seed != r.seed) {
                        continue;
                    }
                    if !ids.insert(r.id) {
                        continue;
                    }
                    ensure!(r.label.iter().all(|v| v.is_finite()) && r.label[2].fract() == 0.);
                    origins.push(i);
                    rows.push(r);
                    if rows.len() == window {
                        break;
                    }
                }
                if rows.len() == window {
                    break;
                }
            }
            if rows.len() == window {
                break;
            }
        }
        Ok(Self {
            rows,
            origins,
            pretraining_duplicates,
        })
    }
}

type Exposures = BTreeMap<[u8; 32], u8>;
type TargetLedger = BTreeMap<[u8; 32], (u64, [u8; 32])>;

fn target_signature(label: [f32; 3]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"terminal-spread");
    for v in label {
        h.update(v.to_le_bytes());
    }
    h.finalize().into()
}

fn bind_target(
    ledger: &mut TargetLedger,
    id: [u8; 32],
    seed: u64,
    seen: u8,
    signature: [u8; 32],
) -> Result<()> {
    let target = (seed, signature);
    if seen == 0 {
        ensure!(
            ledger.insert(id, target).is_none(),
            "target already bound on first exposure"
        );
    } else {
        ensure!(
            ledger.get(&id) == Some(&target),
            "target changed between exposures"
        );
    }
    Ok(())
}

fn read_targets(path: &Path) -> Result<TargetLedger> {
    let bytes = fs::read(path)?;
    ensure!(bytes.len() % 72 == 0);
    let mut ledger = TargetLedger::new();
    for r in bytes.chunks_exact(72) {
        let seed = u64::from_le_bytes(r[32..40].try_into()?);
        ensure!(
            ledger
                .insert(r[..32].try_into()?, (seed, r[40..].try_into()?))
                .is_none()
        );
    }
    Ok(ledger)
}
fn read_exposures(path: &Path) -> Result<Exposures> {
    let bytes = fs::read(path)?;
    ensure!(bytes.len() % 33 == 0);
    let mut counts = Exposures::new();
    for r in bytes.chunks_exact(33) {
        ensure!((1..=2).contains(&r[32]) && counts.insert(r[..32].try_into()?, r[32]).is_none());
    }
    Ok(counts)
}

#[derive(Serialize, Deserialize)]
struct State {
    transaction: u64,
    updates: i32,
    examples: u64,
    revision: u64,
    #[serde(default)]
    catalog_sha256: Option<String>,
    batches: Vec<Batch>,
    #[serde(default)]
    retired: Vec<Batch>,
    files: BTreeMap<String, String>,
    #[serde(default)]
    proved: u64,
    #[serde(default)]
    proof_changed_spread: u64,
    #[serde(default)]
    proof_changed_wdl: u64,
    #[serde(default)]
    verified_reuses: u64,
    #[serde(default)]
    dense_first_seed: Option<u64>,
    #[serde(default)]
    distinct_dense_siblings: usize,
}

fn select(rows: &[Sample], counts: &Exposures, n: usize, rng: &mut StdRng) -> Vec<usize> {
    let mut order = (0..rows.len())
        .filter(|&i| counts.get(&rows[i].id).copied().unwrap_or(0) < 2)
        .collect::<Vec<_>>();
    order.shuffle(rng);
    order.sort_by_key(|&i| counts.get(&rows[i].id).copied().unwrap_or(0));
    order.truncate(n);
    order
}

fn transpose(id: &[u8; 32], exposure: u8) -> bool {
    ((id[0] & 1) ^ exposure) != 0
}

fn learning_rate(local_step: i32, warmup: i32) -> f32 {
    let step = local_step as f32;
    0.000025 * (step / warmup as f32).min(1.) * (1024. / step).sqrt().min(1.)
}

/// Restrict continuation to fresh games containing independently settled
/// siblings. The restarted learner draws at most one factual row per sibling
/// field. Eight four-action fields make a batch, versus 32 individual factual rows.
fn dense_selection(
    data: &Window,
    counts: &Exposures,
    targets: &supervised::Targets,
    first: u64,
    new_limit: usize,
    factual_per_field: usize,
    rng: &mut StdRng,
    updates: usize,
) -> Vec<usize> {
    let mut fields_by_game = BTreeMap::<u64, Vec<usize>>::new();
    let mut ordinary = vec![];
    let mut new_fields = 0;
    for i in select(&data.rows, counts, data.rows.len(), rng) {
        let r = &data.rows[i];
        if r.seed < first {
            continue;
        }
        if targets.field(r).is_some() {
            if !counts.contains_key(&r.id) {
                if new_fields == new_limit {
                    continue;
                }
                new_fields += 1;
            }
            fields_by_game.entry(r.seed).or_default().push(i);
        } else {
            ordinary.push(i);
        }
    }
    let mut games: Vec<_> = fields_by_game.into_values().collect();
    for game in &mut games {
        game.reverse();
    }
    games.shuffle(rng);
    let mut selected = vec![];
    let field_cap = (updates * BATCH / 4).max(1);
    while !games.is_empty() && selected.len() < field_cap {
        for game in &mut games {
            if selected.len() == field_cap {
                break;
            }
            if let Some(i) = game.pop() {
                selected.push(i);
            }
        }
        games.retain(|g| !g.is_empty());
    }
    ordinary.truncate(factual_per_field * selected.len());
    selected.extend(ordinary);
    selected
}

fn update_batches(
    data: &Window,
    selected: Vec<usize>,
    targets: Option<&supervised::Targets>,
    rng: &mut StdRng,
    remaining: usize,
) -> Vec<(bool, Vec<usize>)> {
    let (fields, ordinary): (Vec<_>, Vec<_>) = selected
        .into_iter()
        .partition(|&i| targets.is_some_and(|t| t.field(&data.rows[i]).is_some()));
    let mut batches: Vec<_> = ordinary
        .chunks(BATCH)
        .map(|b| (false, b.to_vec()))
        .collect();
    batches.extend(fields.chunks(BATCH / 4).map(|b| (true, b.to_vec())));
    if targets.is_some() {
        batches.shuffle(rng);
    }
    batches.truncate(remaining);
    batches
}

fn transaction_batches(
    data: &Window,
    counts: &Exposures,
    targets: Option<&supervised::Targets>,
    dense: Option<(u64, usize, usize)>,
    budget: usize,
    prior_transaction: u64,
) -> Result<Vec<(bool, Vec<usize>)>> {
    let mut rng = StdRng::seed_from_u64(0x7399d138 ^ prior_transaction);
    let rows = match dense {
        Some((first, new_roots, factual_per_field)) => dense_selection(
            data,
            counts,
            targets.context("missing searched fields")?,
            first,
            new_roots,
            factual_per_field,
            &mut rng,
            budget,
        ),
        None => select(&data.rows, counts, budget * BATCH, &mut rng),
    };
    Ok(update_batches(data, rows, targets, &mut rng, budget))
}

/// Authenticate the same active window and exercise its full reuse budget on
/// the CPU before a producer requests training time.
pub(crate) fn inspect(
    catalog: &Path,
    base: &Path,
    excluded: &Path,
    capacity: usize,
    arm: &str,
) -> Result<()> {
    ensure!(capacity > 0 && matches!(arm, "all" | "d6" | "neural" | "static"));
    let c = Catalog::open(catalog, &[], &[], 0)?;
    let data = Window::open(
        catalog.parent().context("catalog directory")?,
        &c,
        capacity,
        arm,
        &exclusions(base, excluded)?,
        &TargetLedger::new(),
    )?;
    let mut counts = Exposures::new();
    let mut orientations = HashMap::new();
    let mut sources = BTreeMap::new();
    let mut rng = StdRng::seed_from_u64(0x7399d138);
    let mut ids = Sha256::new();
    for (i, r) in data.rows.iter().enumerate() {
        ids.update(r.id);
        *sources
            .entry(&c.batches[data.origins[i]].source)
            .or_insert(0usize) += 1;
    }
    for pass in 0..2 {
        let chosen = select(&data.rows, &counts, data.rows.len(), &mut rng);
        ensure!(chosen.len() == data.rows.len());
        for i in chosen {
            let id = data.rows[i].id;
            let n = counts.entry(id).or_default();
            ensure!(*n == pass);
            *orientations.entry(id).or_insert(0u8) |= 1 << u8::from(transpose(&id, *n));
            *n += 1;
        }
    }
    ensure!(
        select(&data.rows, &counts, capacity, &mut rng).is_empty()
            && orientations.values().all(|&bits| bits == 3)
    );
    println!(
        "{}",
        json!({"revision":c.revision,"active_rows":data.rows.len(),"physical_seeds":data.rows.iter().map(|r|r.seed).collect::<HashSet<_>>().len(),"sources":sources,
        "pretraining_duplicates":data.pretraining_duplicates,"ordered_ids_sha256":format!("{:x}",ids.finalize()),"exposures_per_id":2,"distinct_orientations_per_id":2,"retired_batches":c.retired.len()})
    );
    Ok(())
}

fn write_atomic(path: &Path, data: &[u8]) -> Result<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().context("atomic file directory")?)?;
    tmp.write_all(data)?;
    tmp.as_file().sync_all()?;
    tmp.persist(path)?;
    Ok(())
}

fn verify(path: &Path, state: &State) -> Result<()> {
    for name in ["train.bin", "actor.bin", "moments.bin", "exposures.bin"] {
        ensure!(
            state.files.get(name) == Some(&factual::digest(&path.join(name))?),
            "damaged stream checkpoint {name}"
        );
    }
    Ok(())
}

pub(crate) fn train(
    catalog_path: &Path,
    base: &Path,
    excluded: &Path,
    initial: &Path,
    out: &Path,
    window: usize,
    max_updates: i32,
    arm: &str,
    follow: bool,
    extra: Option<(&Path, &Path)>,
    dense: Option<(u64, usize, Option<i32>)>,
) -> Result<()> {
    let restart = dense.and_then(|(_, _, origin)| origin);
    let warmup = if restart.is_some() { 256 } else { 64 };
    let factual_per_field = if restart.is_some() { 1 } else { 4 };
    let dense = dense.map(|(first, limit, _)| (first, limit));
    ensure!(
        window >= BATCH && max_updates > 0 && matches!(arm, "static" | "d6" | "neural" | "all")
    );
    fs::create_dir_all(out)?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .read(true)
        .open(out.join("writer.lock"))?;
    lock.try_lock()
        .context("another stream trainer owns this lineage")?;
    let mut config = json!({"schema":"square-stream-training-v1","initial":factual::digest(initial)?,
        "catalog_file":fs::canonicalize(catalog_path)?,"excluded_seed_index":factual::digest(excluded)?,
        "window_rows":window,"reuse_cap":2,"batch":BATCH,"source_filter":arm,
        "learning_rate":"2.5e-5, 64-step warmup, inverse square-root decay after 1024 steps",
        "checkpoint_interval_updates":512,"augmentation":"one orientation per exposure; alternate on reuse"});
    if let Some(origin) = restart {
        ensure!(origin > 0 && extra.is_some() && arm == "d6");
        config["optimizer_restart_after"] = json!(origin);
        config["learning_rate"] = json!(
            "Fresh Adam from parent EMA. Peak 2.5e-5 after 256 local updates, inverse square-root decay after 1024 local updates."
        );
        config["factual_rows_per_sibling"] = json!(factual_per_field);
    }
    if let Some((k, l)) = extra {
        config["joint_targets"] = json!({"kwg":factual::digest(k)?,"klv":factual::digest(l)?,
          "field":"continuous terminal MP and swing, centered sibling errors and replicated half gaps",
          "other_rows":"Both heads use the replay-verified conditional exact spread when available, otherwise the played spread. Targets are identical on every exposure."});
    }
    let mut extra = extra
        .map(|(k, l)| supervised::Targets::new(k, l))
        .transpose()?;
    let path = out.join("config.json");
    if path.exists() {
        ensure!(
            serde_json::from_slice::<serde_json::Value>(&fs::read(path)?)? == config,
            "stream lineage configuration changed"
        );
    } else {
        if let Some(origin) = restart {
            let parent: State = serde_json::from_slice(&fs::read(out.join("current.json"))?)?;
            let registration: serde_json::Value = serde_json::from_slice(&fs::read(out.join("parent.json"))?)?;
            ensure!(
                parent.updates == origin && parent.dense_first_seed.is_none()
                    && registration["optimizer_origin"] == origin
                    && registration["first_dense_seed"] == dense.context("dense seed range")?.0
                    && registration["ema"] == json!(parent.files.get("actor.bin").context("parent EMA")?)
                    && registration["prior_exposures"] == json!(parent.files.get("exposures.bin").context("parent exposures")?),
                "fresh dense optimizer needs the registered parent"
            );
        }
        write_atomic(&path, &serde_json::to_vec_pretty(&config)?)?;
    }
    let excluded = exclusions(base, excluded)?;
    let current = out.join("current.json");
    let mut state = if current.exists() {
        serde_json::from_slice::<State>(&fs::read(&current)?)?
    } else {
        State {
            transaction: 0,
            updates: 0,
            examples: 0,
            revision: 0,
            catalog_sha256: None,
            batches: vec![],
            retired: vec![],
            files: BTreeMap::new(),
            proved: 0,
            proof_changed_spread: 0,
            proof_changed_wdl: 0,
            verified_reuses: 0,
            dense_first_seed: None,
            distinct_dense_siblings: 0,
        }
    };
    if let Some((first, limit)) = dense {
        ensure!(extra.is_some() && limit > 0 && arm == "d6" && state.transaction > 0);
        ensure!(
            state.dense_first_seed.is_none_or(|s| s == first),
            "dense game cohort changed"
        );
        state.dense_first_seed = Some(first);
    } else {
        ensure!(
            state.dense_first_seed.is_none(),
            "resume this lineage with its dense cohort"
        );
    }
    let slot = |i: u64| out.join(format!("slot-{}", i % 2));
    let prior = slot(state.transaction);
    let mut exposures = Exposures::new();
    let mut bound = TargetLedger::new();
    if state.transaction > 0 {
        verify(&prior, &state)?;
        exposures = read_exposures(&prior.join("exposures.bin"))?;
        if extra.is_some() {
            let p = prior.join("targets.bin");
            ensure!(state.files.get("targets.bin") == Some(&factual::digest(&p)?));
            bound = read_targets(&p)?;
            ensure!(
                exposures.keys().eq(bound.keys()),
                "target and exposure keys differ"
            );
        }
    }
    ensure!(exposures.values().map(|&n| u64::from(n)).sum::<u64>() == state.examples);
    let local_step = state.updates - restart.unwrap_or(0);
    ensure!(local_step >= 0);
    let mut net = Model::load_afterfield(
        if state.transaction == 0 {
            initial.to_owned()
        } else if local_step == 0 {
            prior.join("actor.bin")
        } else {
            prior.join("train.bin")
        }
        .as_path(),
    )
    .map_err(anyhow::Error::msg)?;
    let mut opt = if local_step == 0 {
        net.optimizer()
    } else {
        net.restore_optimizer(
            &prior.join("moments.bin"),
            &prior.join("actor.bin"),
            local_step,
        )
    }
    .map_err(anyhow::Error::msg)?;
    net.retain_allocations().map_err(anyhow::Error::msg)?;
    let dev = SettlementPanel::searched(base)?;
    let sampler = Sampler::start(&out.join(format!("gpu-{}.csv", std::process::id())))?;
    let mut cache = None;
    let mut observed = state.batches.clone();
    let mut retired = state.retired.clone();
    let mut revision = state.revision;
    let catalogs = out.join("catalogs");
    fs::create_dir_all(&catalogs)?;
    let mut history = if let Some(hash) = &state.catalog_sha256 {
        let prior = catalogs.join(format!("{hash}.json"));
        ensure!(factual::digest(&prior)? == *hash);
        serde_json::from_slice::<Catalog>(&fs::read(prior)?)?.history
    } else {
        Vec::new()
    };
    while state.updates < max_updates
        && !out.join("PAUSE").is_file()
        && dense.is_none_or(|(_, limit)| state.distinct_dense_siblings < limit)
    {
        let catalog = Catalog::open(catalog_path, &observed, &retired, revision)?;
        ensure!(
            catalog.history.starts_with(&history),
            "catalog rewrote a published game or target receipt"
        );
        if state.revision == catalog.revision
            && let Some(hash) = &state.catalog_sha256
        {
            ensure!(
                catalog.digest == *hash,
                "catalog changed at a committed revision"
            );
        }
        if cache.is_none() || catalog.batches != observed {
            if let Some(targets) = &mut extra {
                if let Err(error) = targets.refresh(catalog_path, &catalog.digest, arm, &excluded) {
                    if factual::digest(catalog_path)? != catalog.digest {
                        continue;
                    }
                    return Err(error);
                }
            }
            cache = Some(Window::open(
                catalog_path.parent().context("catalog directory")?,
                &catalog,
                window,
                arm,
                &excluded,
                &bound,
            )?);
        }
        observed.clone_from(&catalog.batches);
        retired.clone_from(&catalog.retired);
        revision = catalog.revision;
        let data = cache.as_ref().unwrap();
        let remaining = (max_updates - state.updates).min(512) as usize;
        let cohort = dense.map(|(first, limit)| {
            (
                first,
                limit - state.distinct_dense_siblings,
                factual_per_field,
            )
        });
        let batches = transaction_batches(
            data,
            &exposures,
            extra.as_ref(),
            cohort,
            remaining,
            state.transaction,
        )?;
        if batches.is_empty() {
            if !follow {
                break;
            }
            std::thread::sleep(Duration::from_secs(5));
            continue;
        }
        let start = Instant::now();
        let t0 = unix_ms();
        let mut sources = HashMap::<String, usize>::new();
        let mut order_digest = Sha256::new();
        let (
            mut action_rows,
            mut observed_roots,
            mut proof_roots,
            mut changed_proofs,
            mut field_roots,
            mut confirmed,
        ) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        let first_local_step = 1 + state.updates - restart.unwrap_or(0);
        let sibling_updates = batches.iter().filter(|(paired, _)| *paired).count();
        let factual_updates = batches.len() - sibling_updates;
        for (paired, batch) in batches {
            order_digest.update([u8::from(paired), batch.len() as u8]);
            let mut x = Vec::with_capacity(batch.len());
            let mut labels = Vec::with_capacity(batch.len());
            let mut targets = Vec::with_capacity(batch.len());
            let mut fields = Vec::new();
            for &i in &batch {
                let r = &data.rows[i];
                let seen = exposures.entry(r.id).or_default();
                ensure!(*seen < 2);
                order_digest.update(r.id);
                order_digest.update([*seen]);
                let tr = transpose(&r.id, *seen);
                if paired {
                    let field = extra
                        .as_ref()
                        .and_then(|t| t.field(r))
                        .context("missing authenticated field")?;
                    fields.push((field, tr));
                    bind_target(&mut bound, r.id, r.seed, *seen, field.signature)?;
                    if dense.is_some() && *seen == 0 {
                        state.distinct_dense_siblings += 1;
                    }
                    field_roots += 1;
                } else {
                    x.push(if tr {
                        r.obs.transposed()
                    } else {
                        r.obs.clone()
                    });
                    let proof = extra.as_ref().map(|t| t.proof(r)).transpose()?.flatten();
                    let label = crab_inference::lane::terminal_target(r.label, proof);
                    if let Some(spread) = proof {
                        proof_roots += 1;
                        changed_proofs += usize::from(r.label[2] != spread as f32);
                        state.proof_changed_wdl +=
                            u64::from((r.label[2] as i32).signum() != spread.signum());
                    } else {
                        observed_roots += 1
                    }
                    labels.push(label);
                    if extra.is_some() {
                        bind_target(&mut bound, r.id, r.seed, *seen, target_signature(label))?;
                    }
                    targets.push(maps(&r.next, tr));
                }
                *seen += 1;
                state.verified_reuses += u64::from(extra.is_some() && *seen == 2);
                *sources
                    .entry(catalog.batches[data.origins[i]].source.clone())
                    .or_default() += 1;
            }
            let lr = learning_rate(1 + state.updates - restart.unwrap_or(0), warmup);
            if paired {
                let (edges, rows) = supervised::train_fields(&mut net, &mut opt, &fields, lr)?;
                confirmed += edges;
                action_rows += rows;
            } else {
                net.train_settled_field(&mut opt, &x, &labels, &targets, lr)
                    .map_err(anyhow::Error::msg)?;
                action_rows += batch.len();
            }
            state.updates += 1;
            state.examples += batch.len() as u64;
        }
        net.synchronize().map_err(anyhow::Error::msg)?;
        let elapsed = start.elapsed().as_secs_f64();
        let (gpu, memory, samples) = sampler.window(t0, unix_ms());
        net.exchange_ema(&mut opt).map_err(anyhow::Error::msg)?;
        let metrics = dev.grade(&net)?;
        net.exchange_ema(&mut opt).map_err(anyhow::Error::msg)?;
        state.transaction += 1;
        state.proved += proof_roots as u64;
        state.proof_changed_spread += changed_proofs as u64;
        state.batches = catalog.batches;
        state.retired = catalog.retired;
        state.revision = catalog.revision;
        let snapshot = catalogs.join(format!("{}.json", catalog.digest));
        if snapshot.exists() {
            ensure!(factual::digest(&snapshot)? == catalog.digest);
        } else {
            write_atomic(&snapshot, &catalog.raw)?;
        }
        history = catalog.history;
        state.catalog_sha256 = Some(catalog.digest);
        let dir = slot(state.transaction);
        fs::create_dir_all(&dir)?;
        net.save(&dir.join("train.bin"), None)
            .map_err(anyhow::Error::msg)?;
        net.save(&dir.join("actor.bin"), Some(&opt))
            .map_err(anyhow::Error::msg)?;
        net.save_moments(&opt, &dir.join("moments.bin"))
            .map_err(anyhow::Error::msg)?;
        let mut writer = BufWriter::new(fs::File::create(dir.join("exposures.bin"))?);
        for (id, n) in &exposures {
            writer.write_all(id)?;
            writer.write_all(&[*n])?;
        }
        writer.flush()?;
        drop(writer);
        if extra.is_some() {
            let path = dir.join("targets.bin");
            let mut w = BufWriter::new(fs::File::create(&path)?);
            for (id, (seed, signature)) in &bound {
                w.write_all(id)?;
                w.write_all(&seed.to_le_bytes())?;
                w.write_all(signature)?;
            }
            w.flush()?;
            w.get_ref().sync_all()?;
            drop(w);
            state
                .files
                .insert("targets.bin".into(), factual::digest(&path)?);
        }
        for name in ["train.bin", "actor.bin", "moments.bin", "exposures.bin"] {
            let path = dir.join(name);
            fs::OpenOptions::new().write(true).open(&path)?.sync_all()?;
            state.files.insert(name.to_owned(), factual::digest(&path)?);
        }
        // A generator or paired judge can finish using this EMA after both
        // alternating training slots have been reused.
        let actors = out.join("actors");
        fs::create_dir_all(&actors)?;
        let digest = &state.files["actor.bin"];
        let actor = actors.join(format!("{digest}.bin"));
        if !actor.exists() {
            let mut tmp = tempfile::NamedTempFile::new_in(&actors)?;
            std::io::copy(&mut fs::File::open(dir.join("actor.bin"))?, &mut tmp)?;
            tmp.as_file().sync_all()?;
            ensure!(factual::digest(tmp.path())? == *digest);
            tmp.persist_noclobber(&actor)?;
        } else {
            ensure!(factual::digest(&actor)? == *digest);
        }
        let receipt = json!({"transaction":state.transaction,"revision":state.revision,"catalog_sha256":state.catalog_sha256,"updates":state.updates,"examples":state.examples,"distinct_dense_siblings":state.distinct_dense_siblings,"dense_first_seed":state.dense_first_seed,
            "selection_budget":remaining,"dense_distinct_limit":dense.map(|(_,limit)|limit),"input_order_sha256":format!("{:x}",order_digest.finalize()),
            "optimizer_step":state.updates-restart.unwrap_or(0),"optimizer_restart_after":restart,"factual_rows_per_sibling":factual_per_field,
            "first_learning_rate":learning_rate(first_local_step,warmup),"last_learning_rate":learning_rate(state.updates-restart.unwrap_or(0),warmup),
            "factual_updates":factual_updates,"sibling_updates":sibling_updates,
            "pretraining_duplicates":data.pretraining_duplicates,"window_rows":data.rows.len(),"new_examples":observed_roots+proof_roots+field_roots,"one_exposure":exposures.values().filter(|v|**v==1).count(),
            "two_exposures":exposures.values().filter(|v|**v==2).count(),"sources":sources,"searched_dev":metrics,
            "action_rows":action_rows,"observed_roots":observed_roots,"exact_tail_roots":proof_roots,"changed_proofs":changed_proofs,
            "cumulative_proved":state.proved,"cumulative_proof_changed_spread":state.proof_changed_spread,"cumulative_proof_changed_wdl":state.proof_changed_wdl,
            "verified_repeat_exposures":state.verified_reuses,"changed_repeat_targets":extra.as_ref().map(|_| 0),
            "sibling_roots":field_roots,"replicated_pairs":confirmed,"gpu":gpu,"gpu_samples":samples,"peak_mib":memory,"examples_s":action_rows as f64/elapsed,"training_seconds":elapsed,"files":state.files});
        write_atomic(
            &out.join(format!("transaction-{:06}.json", state.transaction)),
            &serde_json::to_vec_pretty(&receipt)?,
        )?;
        write_atomic(&current, &serde_json::to_vec_pretty(&state)?)?;
        println!("{receipt}");
    }
    Ok(())
}
