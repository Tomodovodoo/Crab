//! Outcome-target updates for continuous self-play.
//!
//! Every training row is a played-line afterstate (or a bag-zero proof row) from
//! either a continuous-outcome-v1 game or an older searched-reply-value-v1 game. The
//! label is the settled game outcome in the root mover's orientation, or the exact
//! proof spread where one completed. An optional matched experiment adds hybrid
//! sibling contrasts to the distribution. Two auxiliary scalars train on variance-reduced
//! targets (see aux_target.rs). They shape the trunk and no checkpoint holds them.
use super::*;
use std::collections::HashMap;
use rayon::prelude::*;

#[path = "health.rs"]
pub(super) mod health;
#[path = "hybrid_gap.rs"]
mod hybrid_gap;

/// Loss weight of the auxiliary scalars, and their learning rate over the trunk's.
const AUX_WEIGHT: f32 = 0.4;
const AUX_LR_SCALE: f32 = 10.;
/// Weight on the later return at a turn searched with 2,048 or more evaluations.
const AUX_LAMBDA: f64 = 0.85;
/// The actor each fit publishes is the main phase's running average (EMA 0.999). After
/// the slice, the optimizer state is saved for the next fit, so the loop keeps learning
/// at its constant rate.
///
/// An annealed tail can follow as an A/B opt-out: a nonzero `anneal_rows` in the fit
/// config trains that many more rows of the slice with the rate falling on a cosine from
/// the fit's own rate to ANNEAL_FLOOR, without averaging, and publishes those final
/// weights instead. The tail draws only rows with bag >= 1. Bag-zero rows are about 93%
/// exact proof labels and still train in the main slice; with them in the tail, archive
/// log loss at bag 0 rose from about 0.104 to 0.110-0.112 over fits 39-44 (gen0 0.1173).
/// Off by default: level with the EMA actor in a 200-deal paired match
/// (+0.005, SE 0.020), costs about 23 s a fit, archive drift.
const ANNEAL_ROWS: usize = 0;
const ANNEAL_FLOOR: f32 = 1e-6;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Config {
    #[serde(default)]
    hybrid_gap: Option<hybrid_gap::Recipe>,
    parent: PathBuf,
    /// Optimizer state saved with the parent; training continues from it when present.
    #[serde(default)]
    parent_state: Option<PathBuf>,
    kwg: PathBuf,
    klv: PathBuf,
    /// Game directories (WAVE/raw/game-SEED or loop/games/.../game-SEED).
    train: Vec<PathBuf>,
    #[serde(default)]
    holdout: Vec<PathBuf>,
    #[serde(default)]
    archive: Option<PathBuf>,
    lr: f32,
    passes: usize,
    slice_rows: usize,
    /// When set, `recent_fraction` of the slice comes from the last `recent_games`
    /// entries of `train` (listed oldest first) and the rest uniformly from the others.
    #[serde(default)]
    recent_games: Option<usize>,
    #[serde(default)]
    recent_fraction: Option<f64>,
    seed: u64,
    generation: u32,
    /// A/B only. Zero trains without the auxiliary scalars; absent uses `AUX_WEIGHT`.
    #[serde(default)]
    aux_weight: Option<f32>,
    /// A/B only. One removes the bootstrap; absent uses `AUX_LAMBDA`.
    #[serde(default)]
    aux_lambda: Option<f64>,
    /// A side job names the loop's `fits` directory here and waits while a loop fit runs.
    #[serde(default)]
    yield_to: Option<PathBuf>,
    /// A side job's own whole-card memory ceiling, below the trainer's.
    #[serde(default)]
    max_gpu_mib: Option<f64>,
    /// A/B only. A nonzero count trains and publishes the annealed tail over that many
    /// rows; absent or zero publishes the main-phase running average (`ANNEAL_ROWS`).
    #[serde(default)]
    anneal_rows: Option<usize>,
    /// A/B only. Starting rate of the annealed branch; absent uses `lr`.
    #[serde(default)]
    anneal_lr: Option<f32>,
    /// A/B only. True starts the branch from the running average instead of the trained weights.
    #[serde(default)]
    anneal_from_average: Option<bool>,
}

#[derive(Deserialize)]
struct OutcomeRecord {
    seed: u64,
    root_ply: u16,
    root_seat: u8,
    root_bag: u8,
    played: bool,
    row: Row,
    final_spread: i32,
    exact_spread: Option<i32>,
    #[serde(default)]
    source_seed: Option<u64>,
    /// Auxiliary match points and spread in the root mover's frame.
    #[serde(skip)]
    aux: Option<(f64, f64)>,
}

pub(super) struct Sample {
    source: u64,
    bag: u8,
    arm: Arm,
}

fn arm(rec: &OutcomeRecord, k: &Kwg, l: &Klv, both: bool) -> Result<Arm> {
    let target = rec.exact_spread.unwrap_or(rec.final_spread);
    let mut pmf = [0f32; BINS];
    pmf[(target.clamp(-129, 129) + 129) as usize] = 1.;
    ensure!(rec.row.spread == rec.final_spread, "row spread disagrees with the settled outcome");
    let last_refill = ((2..=7).contains(&rec.root_bag) && rec.row.bag == 0).then_some(rec.root_bag);
    let input = |t| pack_searched(&rec.row, t, k, l, last_refill).map(|p| p.0);
    let mut inputs = vec![input(false)?];
    if both {
        inputs.push(input(true)?);
    }
    Ok(Arm {
        inputs,
        searched: ReturnLabel {
            pmf,
            location: 0.,
            // The heads read `change / 64`: spread in hundreds of points, centred match points.
            change: match rec.aux {
                Some((mp, spread)) => [Some(spread as f32 * 0.64), Some((mp as f32 - 0.5) * 64.)],
                None => [None; 2],
            },
            sibling: None,
            searched: Some((match_points(target), 1.)),
        },
        se: 0.,
        worlds: 0,
        exact: rec.exact_spread,
        settled: rec.final_spread,
        played: true,
        chain: [0.; chain::N],
    })
}

/// How one game's auxiliary targets were made.
#[derive(Clone, Copy, PartialEq)]
enum AuxSource {
    Off,
    Replayed { blended: usize },
    /// An older game has no replayable turn record: raw outcomes.
    Raw,
    /// The replay failed or disagreed with a stored kept leave: raw outcomes.
    Failed,
}

/// Attach both auxiliary targets to the rows of one game.
fn attach_aux(dir: &Path, manifest: &Value, rows: &mut [OutcomeRecord], l: &Klv, lambda: f64) -> AuxSource {
    let Some(first) = rows.first() else { return AuxSource::Replayed { blended: 0 } };
    let z0 = if first.root_seat == 0 { first.final_spread } else { -first.final_spread };
    let raw = |r: &OutcomeRecord| {
        let z = r.exact_spread.unwrap_or(r.final_spread);
        (f64::from(match_points(z)), f64::from(z))
    };
    let replayed = aux_target::game(dir, manifest, z0, l, lambda).ok().filter(|g| {
        rows.iter().all(|r| r.root_bag == 0 || g.rows.get(&r.root_ply).is_some_and(|a| a.kept == r.row.kept[0]))
    });
    for r in rows.iter_mut() {
        // An empty-bag row shows both racks and no draw follows it.
        r.aux = Some(match &replayed {
            Some(g) if r.root_bag != 0 => {
                let a = &g.rows[&r.root_ply];
                (a.mp, a.spread)
            }
            _ => raw(r),
        });
    }
    replayed.map_or(AuxSource::Failed, |g| AuxSource::Replayed { blended: g.blended })
}

/// Read the played-line outcome rows of one game. Bag one rows are skipped.
fn game_rows(dir: &Path, aux: Option<(&Klv, f64)>) -> Result<(Vec<OutcomeRecord>, AuxSource)> {
    let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let schema = manifest["schema"].as_str().unwrap_or_default();
    ensure!(
        schema == crate::CONTINUOUS_SCHEMA
            || (schema == "searched-reply-value-v1" && manifest["rung"] == 4),
        "unsupported game schema {schema} in {}",
        dir.display()
    );
    ensure!(manifest["graph"] == factual::GRAPH && manifest["klv"] == gen0::KLV_SHA256);
    let path = dir.join("searched.jsonl");
    ensure!(manifest["rows_sha256"] == factual::digest(&path)?, "row digest mismatch in {}", dir.display());
    let source = manifest
        .get("entry")
        .and_then(|e| e["source_seed"].as_u64())
        .or_else(|| manifest["seed"].as_u64())
        .context("missing seed")?;
    let mut out = Vec::new();
    for line in BufReader::new(fs::File::open(&path)?).lines() {
        let mut rec: OutcomeRecord = serde_json::from_str(&line?)?;
        if !rec.played || rec.root_bag == 1 {
            continue;
        }
        rec.source_seed = Some(source);
        out.push(rec);
    }
    let made = match aux {
        Some((l, lambda)) if schema == crate::CONTINUOUS_SCHEMA => attach_aux(dir, &manifest, &mut out, l, lambda),
        Some(_) => attach_aux_raw(&mut out),
        None => AuxSource::Off,
    };
    Ok((out, made))
}

/// Rung-4 games carry no replayable turn record: their auxiliary targets are the raw outcome.
fn attach_aux_raw(rows: &mut [OutcomeRecord]) -> AuxSource {
    for r in rows.iter_mut() {
        let z = r.exact_spread.unwrap_or(r.final_spread);
        r.aux = Some((f64::from(match_points(z)), f64::from(z)));
    }
    AuxSource::Raw
}

/// Variance of the raw label over the auxiliary target's, by band, on the training slice.
fn aux_summary(rows: &[OutcomeRecord]) -> Value {
    #[derive(Default)]
    struct Sum {
        n: f64,
        raw: [f64; 2],
        raw2: [f64; 2],
        aux: [f64; 2],
        aux2: [f64; 2],
    }
    let mut bands = BTreeMap::<&str, Sum>::new();
    for r in rows {
        let Some((mp, spread)) = r.aux else { continue };
        let z = r.exact_spread.unwrap_or(r.final_spread);
        let s = bands.entry(metric_band(r.root_bag)).or_default();
        s.n += 1.;
        for (i, (raw, aux)) in [(f64::from(match_points(z)), mp), (f64::from(z), spread)].into_iter().enumerate() {
            s.raw[i] += raw;
            s.raw2[i] += raw * raw;
            s.aux[i] += aux;
            s.aux2[i] += aux * aux;
        }
    }
    let var = |sum: f64, sq: f64, n: f64| sq / n - (sum / n).powi(2);
    let bands = bands
        .into_iter()
        .map(|(b, s)| {
            let ratio = |i: usize| var(s.raw[i], s.raw2[i], s.n) / var(s.aux[i], s.aux2[i], s.n).max(1e-12);
            (b, json!({"rows":s.n,"mp_variance_ratio":ratio(0),"spread_variance_ratio":ratio(1),
                "mp_mean_shift":(s.aux[0]-s.raw[0])/s.n,"spread_mean_shift":(s.aux[1]-s.raw[1])/s.n}))
        })
        .collect::<BTreeMap<_, _>>();
    json!(bands)
}

fn read_archive(path: &Path) -> Result<Vec<OutcomeRecord>> {
    let mut out = Vec::new();
    for line in BufReader::new(fs::File::open(path)?).lines() {
        let rec: OutcomeRecord = serde_json::from_str(&line?)?;
        ensure!(rec.played && rec.source_seed.is_some(), "archive rows need played rows with a source seed");
        out.push(rec);
    }
    Ok(out)
}

fn pack(records: &[OutcomeRecord], k: &Kwg, l: &Klv, both: bool) -> Result<Vec<Sample>> {
    records
        .par_iter()
        .map(|r| {
            Ok(Sample {
                source: r.source_seed.unwrap_or(r.seed),
                bag: r.root_bag,
                arm: arm(r, k, l, both).with_context(|| format!("{}/{}", r.seed, r.root_ply))?,
            })
        })
        .collect()
}

const ECE_BINS: usize = 10;

#[derive(Default, Serialize, Clone)]
struct BandMetrics {
    rows: usize,
    brier: f64,
    log_loss: f64,
    spread_nll: f64,
    mean_mp: f64,
    proof_rows: usize,
    proof_brier: f64,
    proof_log_loss: f64,
    /// Expected calibration error of match points over ten equal-width bins.
    ece: f64,
    #[serde(skip)]
    calibration: [(f64, f64, f64); ECE_BINS],
}

/// One held-out row: game, band, target spread, predicted match points and spread NLL.
pub(super) type RowMetric = (u64, u8, i32, f64, f64);

fn metric_band(bag: u8) -> &'static str {
    match bag {
        0 => "0",
        2..=7 => "2-7",
        8..=14 => "8-14",
        15..=30 => "15-30",
        _ => "31+",
    }
}

/// Outcome Brier and log loss by band, plus proof-row error. Fails on a non-finite output.
pub(super) fn metrics(net: &mut LeafCritic, samples: &[Sample]) -> Result<Value> {
    metrics_rows(net, samples, None)
}

fn metrics_rows(net: &mut LeafCritic, samples: &[Sample], mut rows: Option<&mut Vec<RowMetric>>) -> Result<Value> {
    let mut bands = BTreeMap::<&str, BandMetrics>::new();
    let mut pooled = BandMetrics::default();
    let mut games = BTreeMap::<u64, (f64, f64, usize)>::new();
    net.swap_average().map_err(anyhow::Error::msg)?;
    let result = (|| -> Result<()> {
        for batch in samples.chunks(128) {
            let x = batch.iter().map(|s| s.arm.inputs[0].clone()).collect::<Vec<_>>();
            let pred = net.predict(&x).map_err(anyhow::Error::msg)?;
            ensure!(pred.len() == batch.len());
            for (s, p) in batch.iter().zip(pred) {
                ensure!(
                    p.mp.is_finite() && (0. ..=1.).contains(&p.mp) && p.spread.is_finite()
                        && p.pmf.iter().all(|q| q.is_finite() && *q >= 0.)
                        && (p.pmf.iter().sum::<f32>() - 1.).abs() < 1e-3,
                    "non-finite or invalid network output"
                );
                let target = s.arm.exact.unwrap_or(s.arm.settled);
                let y = f64::from(match_points(target));
                let q = f64::from(p.mp).clamp(1e-6, 1. - 1e-6);
                let brier = (q - y).powi(2);
                let ll = -y * q.ln() - (1. - y) * (1. - q).ln();
                let bin = (target.clamp(-129, 129) + 129) as usize;
                let nll = -f64::from(p.pmf[bin]).max(1e-30).ln();
                if let Some(rows) = rows.as_deref_mut() {
                    rows.push((s.source, s.bag, target, q, nll));
                }
                let g = games.entry(s.source).or_default();
                g.0 += brier;
                g.1 += ll;
                g.2 += 1;
                for m in [&mut pooled, bands.entry(metric_band(s.bag)).or_default()] {
                    m.rows += 1;
                    m.brier += brier;
                    m.log_loss += ll;
                    m.spread_nll += nll;
                    m.mean_mp += q;
                    let bin = &mut m.calibration[((q * ECE_BINS as f64) as usize).min(ECE_BINS - 1)];
                    bin.0 += 1.;
                    bin.1 += q;
                    bin.2 += y;
                    if s.arm.exact.is_some() {
                        m.proof_rows += 1;
                        m.proof_brier += brier;
                        m.proof_log_loss += ll;
                    }
                }
            }
        }
        Ok(())
    })();
    net.swap_average().map_err(anyhow::Error::msg)?;
    result?;
    let finish = |mut m: BandMetrics| {
        let n = m.rows.max(1) as f64;
        m.ece = m.calibration.iter().map(|(_, q, y)| (q - y).abs()).sum::<f64>() / n;
        m.brier /= n;
        m.log_loss /= n;
        m.spread_nll /= n;
        m.mean_mp /= n;
        let p = m.proof_rows.max(1) as f64;
        m.proof_brier /= p;
        m.proof_log_loss /= p;
        m
    };
    // Game-clustered SE of pooled log loss, for sizing the sanity margin.
    let n = pooled.rows.max(1) as f64;
    let mean = pooled.log_loss / n;
    let var: f64 = games.values().map(|(_, l, c)| (l - mean * *c as f64).powi(2)).sum::<f64>();
    let se = (var).sqrt() / n;
    Ok(json!({"pooled":finish(pooled),"by_band":bands.into_iter().map(|(b,m)|(b,finish(m))).collect::<BTreeMap<_,_>>(),
        "games":games.len(),"log_loss_game_se":se}))
}

fn assets(kwg: &Path, klv: &Path) -> Result<(Kwg, Klv)> {
    ensure!(factual::digest(kwg)? == factual::GRAPH && factual::digest(klv)? == gen0::KLV_SHA256);
    let k = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let l = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    Ok((k, l))
}

fn load_net(path: &Path) -> Result<LeafCritic> {
    let mut n = LeafCritic::load(path, Precision::F16).map_err(anyhow::Error::msg)?;
    ensure!(n.is_v2());
    n.set_return_batch_limit(PHYSICAL_BATCH).map_err(anyhow::Error::msg)?;
    n.configure_auxiliary(0., 0).map_err(anyhow::Error::msg)?;
    n.set_weight_decay(0.01).map_err(anyhow::Error::msg)?;
    Ok(n)
}

fn write_rows(path: &Path, rows: &[RowMetric]) -> Result<()> {
    let mut text = String::from("game,bag,target,mp,spread_nll\n");
    for (game, bag, target, mp, nll) in rows {
        text.push_str(&format!("{game},{bag},{target},{mp:.6},{nll:.6}\n"));
    }
    Ok(fs::write(path, text)?)
}

/// Wait while any fit directory under `dir` holds a running fit's temporary output.
fn yield_to_loop(dir: Option<&Path>, net: &LeafCritic) -> Result<f64> {
    let Some(dir) = dir else { return Ok(0.) };
    let busy = || -> Result<bool> {
        Ok(fs::read_dir(dir)?.flatten().any(|fit| {
            fs::read_dir(fit.path()).is_ok_and(|inside| {
                inside.flatten().any(|e| e.file_name().to_string_lossy().starts_with(".continuous-fit-"))
            })
        }))
    };
    if !busy()? {
        return Ok(0.);
    }
    net.synchronize().map_err(anyhow::Error::msg)?;
    let start = Instant::now();
    while busy()? {
        std::thread::sleep(std::time::Duration::from_secs(2));
    }
    Ok(start.elapsed().as_secs_f64())
}

/// searched-fit --continuous-eval KWG KLV CHECKPOINT ARCHIVE.jsonl OUT.json
pub(super) fn eval(kwg: &Path, klv: &Path, checkpoint: &Path, archive: &Path, out: &Path) -> Result<()> {
    let start = Instant::now();
    let (k, l) = assets(kwg, klv)?;
    let rows = read_archive(archive)?;
    let samples = pack(&rows, &k, &l, false)?;
    let mut net = load_net(checkpoint)?;
    let m = metrics(&mut net, &samples)?;
    let report = json!({"schema":"continuous-eval-v1","checkpoint":checkpoint,"checkpoint_sha256":factual::digest(checkpoint)?,
        "archive":archive,"archive_sha256":factual::digest(archive)?,"metrics":m,"seconds":start.elapsed().as_secs_f64(),
        // Which forward produced the metrics, so two arms of an A/B cannot be confused.
        "fp16_sum_groups":crab_inference::spatial::acc16_groups(),"cudnn_conv":net.cudnn_conv()});
    fs::write(out, serde_json::to_vec_pretty(&report)?)?;
    println!("{report}");
    Ok(())
}

/// searched-fit --aux-dump KLV LAMBDA GAMES.txt OUT.jsonl
/// CPU only. One line per game directory listed in GAMES.txt: every played row's raw
/// label and both auxiliary targets in the root mover's frame.
pub(super) fn aux_dump(klv: &Path, lambda: &Path, games: &Path, out: &Path) -> Result<()> {
    let start = Instant::now();
    ensure!(factual::digest(klv)? == gen0::KLV_SHA256);
    let l = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let lambda: f64 = lambda.to_str().context("lambda")?.parse()?;
    ensure!((0. ..=1.).contains(&lambda));
    let dirs: Vec<PathBuf> = fs::read_to_string(games)?.lines().filter(|d| !d.trim().is_empty()).map(PathBuf::from).collect();
    let lines = dirs
        .par_iter()
        .map(|dir| {
            let (rows, made) = game_rows(dir, Some((&l, lambda)))?;
            let (source, blended) = match made {
                AuxSource::Replayed { blended } => ("replayed", blended),
                AuxSource::Failed => ("failed", 0),
                _ => ("raw", 0),
            };
            let rows: Vec<_> = rows
                .iter()
                .map(|r| {
                    let (mp, spread) = r.aux.unwrap();
                    json!([r.root_ply, r.root_bag, r.root_seat, r.exact_spread.unwrap_or(r.final_spread), mp, spread])
                })
                .collect();
            Ok(json!({"dir":dir,"source":source,"blended":blended,"rows":rows}).to_string())
        })
        .collect::<Result<Vec<_>>>()?;
    let replayed = lines.iter().filter(|l| l.contains("\"source\":\"replayed\"")).count();
    fs::write(out, lines.join("\n") + "\n")?;
    println!("{}", json!({"games":dirs.len(),"replayed":replayed,"lambda":lambda,"seconds":start.elapsed().as_secs_f64()}));
    Ok(())
}

/// Where the newest games start in the train list, and the rows the slice takes from them.
/// Without `recent_games` there is no recency split: every game is "older" and the
/// slice samples the whole buffer uniformly.
fn recency_split(games: usize, slice_rows: usize, recent_games: Option<usize>, recent_fraction: Option<f64>)
    -> Result<(usize, usize)> {
    let Some(n) = recent_games else {
        return Ok((games, 0));
    };
    let target = match recent_fraction {
        Some(f) => {
            ensure!((0.0..=1.0).contains(&f), "recent_fraction outside [0, 1]");
            (slice_rows as f64 * f).round() as usize
        }
        None => slice_rows / 2,
    };
    Ok((games.saturating_sub(n), target))
}

/// searched-fit --continuous-fit CONFIG.json NEW_OUTPUT_DIR
pub(super) fn fit(config: &Path, output: &Path) -> Result<()> {
    let start = Instant::now();
    ensure!(!output.try_exists()?, "published output exists");
    let c: Config = serde_json::from_slice(&fs::read(config)?)?;
    ensure!(c.passes >= 1 && c.passes <= 4 && c.lr > 0. && c.lr <= 1e-3 && c.slice_rows > 0);
    let anneal_rows = c.anneal_rows.unwrap_or(ANNEAL_ROWS);
    let anneal_lr = c.anneal_lr.unwrap_or(c.lr);
    ensure!(anneal_rows > 0 || (c.anneal_lr.is_none() && c.anneal_from_average.is_none()), "anneal_lr and anneal_from_average need a nonzero anneal_rows");
    ensure!(anneal_lr >= ANNEAL_FLOOR && anneal_lr <= c.lr, "anneal_lr outside [{ANNEAL_FLOOR}, lr]");
    let (k, l) = assets(&c.kwg, &c.klv)?;
    let mut panel = c.hybrid_gap.as_ref().map(|r| r.load(&c, &k, &l)).transpose()?;
    let aux_weight = c.aux_weight.unwrap_or(AUX_WEIGHT);
    let aux_lambda = c.aux_lambda.unwrap_or(AUX_LAMBDA);
    ensure!((0. ..=1.).contains(&aux_weight) && (0. ..=1.).contains(&aux_lambda), "auxiliary weight or lambda outside [0, 1]");
    let aux = (aux_weight > 0.).then_some((&l, aux_lambda));
    let mut rng = StdRng::seed_from_u64(c.seed);
    // Random slice of the buffer. With a recent share, fill that share from the newest
    // games first, then the rest uniformly from the older games.
    let (split, recent_target) = recency_split(c.train.len(), c.slice_rows, c.recent_games, c.recent_fraction)?;
    let (mut older, mut recent) = (c.train[..split].to_vec(), c.train[split..].to_vec());
    older.shuffle(&mut rng);
    recent.shuffle(&mut rng);
    let mut chosen = Vec::new();
    let mut used_games = 0;
    let mut recent_rows = 0;
    let (mut replayed, mut raw_aux, mut failed, mut blended) = (0usize, 0usize, 0usize, 0usize);
    // Recent games up to their share; then older games up to the full slice.
    for (i, (pool, limit)) in [(&recent, recent_target), (&older, c.slice_rows)].into_iter().enumerate() {
        'pool: for chunk in pool.chunks(512) {
            if chosen.len() >= limit {
                break;
            }
            let per_game = chunk.par_iter().map(|g| game_rows(g, aux)).collect::<Result<Vec<_>>>()?;
            for (rows, made) in per_game {
                if chosen.len() >= limit {
                    break 'pool;
                }
                used_games += 1;
                match made {
                    AuxSource::Replayed { blended: n } => {
                        replayed += 1;
                        blended += n;
                    }
                    AuxSource::Raw => raw_aux += 1,
                    AuxSource::Failed => failed += 1,
                    AuxSource::Off => (),
                }
                chosen.extend(rows);
            }
        }
        if i == 0 {
            recent_rows = chosen.len();
        }
    }
    let buffer_rows = Value::Null;
    let aux_report = if aux.is_some() {
        json!({"weight":aux_weight,"lambda":aux_lambda,"lr_scale":AUX_LR_SCALE,"replayed_games":replayed,
            "raw_outcome_games":raw_aux,"replay_failed_games":failed,"blended_turns":blended,"by_band":aux_summary(&chosen)})
    } else {
        Value::Null
    };
    let load_start = Instant::now();
    let train = pack(&chosen, &k, &l, true)?;
    drop(chosen);
    let holdout_rows = c
        .holdout
        .par_iter()
        .map(|g| game_rows(g, None).map(|r| r.0))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    let holdout = pack(&holdout_rows, &k, &l, false)?;
    let archive = match &c.archive {
        Some(p) => pack(&read_archive(p)?, &k, &l, false)?,
        None => Vec::new(),
    };
    let pack_seconds = load_start.elapsed().as_secs_f64();
    // Root groups for the existing band-balanced batch order: one arm per root.
    let mut groups: Vec<Root> = train
        .into_iter()
        .map(|s| Root { seed: s.source, bag: s.bag, arms: vec![s.arm] })
        .collect();
    let parent_dir = output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    fs::create_dir_all(parent_dir)?;
    let tmp = tempfile::Builder::new().prefix(".continuous-fit-").tempdir_in(parent_dir)?;
    let sampler = gpu_samples::Sampler::start(&tmp.path().join("gpu.csv"))?;
    let mut net = load_net(&c.parent)?;
    if let Some(recipe) = &c.hybrid_gap {
        recipe.configure(&mut net)?;
    }
    // Parent rows beside the child's, for paired holdout comparisons.
    let mut parent_detail = Vec::new();
    let parent_holdout = if holdout.is_empty() { Value::Null } else { metrics_rows(&mut net, &holdout, Some(&mut parent_detail))? };
    // The heads exist before the state loads, so a carried copy lands in them.
    if aux.is_some() {
        net.enable_scalar_heads(aux_weight, AUX_LR_SCALE).map_err(anyhow::Error::msg)?;
    }
    // The parent checkpoint holds the averaged weights the actor plays. Continue the
    // optimizer from its saved state (trained weights, moments, step, average) when there is one.
    let continued = match &c.parent_state {
        Some(p) => {
            net.load_state(p).map_err(anyhow::Error::msg)?;
            true
        }
        None => false,
    };
    let mut guard = FitGuard::new(&sampler, min_examples_s(true));
    if let Some(limit) = c.max_gpu_mib {
        ensure!(limit > 0. && limit <= MAX_GPU_MIB, "memory ceiling above the trainer's");
        guard.max_mib = limit;
    }
    let begin = gpu_samples::unix_ms();
    let fit_start = Instant::now();
    let mut examples = 0;
    let mut yielded = 0.;
    for pass in 1..=c.passes {
        examples += pass_once(&mut net, &groups, pass, c.generation, &|_| c.lr, usize::MAX, &mut guard, c.yield_to.as_deref(), &mut yielded, panel.as_mut())?
            .values()
            .sum::<usize>();
    }
    // The next fit continues from the unannealed state.
    let state = tmp.path().join("state.bin");
    net.save_state(&state).map_err(anyhow::Error::msg)?;
    let ema = tmp.path().join("ema.bin");
    let anneal = if anneal_rows > 0 {
        let from_average = c.anneal_from_average.unwrap_or(false);
        if from_average {
            net.swap_average().map_err(anyhow::Error::msg)?;
        }
        // No averaging inside the branch: the checkpoint is its final weights.
        net.set_ema_decay(0.).map_err(anyhow::Error::msg)?;
        let eligible = tail_prefix(&mut groups);
        let tail = &groups[..eligible];
        let steps = anneal_rows.min(tail.len()).div_ceil(256);
        let lr = |step: usize| cosine(anneal_lr, ANNEAL_FLOOR, step, steps);
        let start = Instant::now();
        let by_band = pass_once(&mut net, tail, c.passes + 1, c.generation, &lr, anneal_rows, &mut guard, c.yield_to.as_deref(), &mut yielded, None)?;
        ensure!(!by_band.contains_key("0"), "a bag-zero row entered the annealed tail");
        let rows = by_band.values().sum::<usize>();
        examples += rows;
        json!({"rows":rows,"rows_by_band":by_band,"bag0_rows":0,"eligible_roots":tail.len(),"steps":steps,"lr":anneal_lr,"floor":ANNEAL_FLOOR,"schedule":"cosine",
            "enabled":true,"start":if from_average {"average"} else {"trained"},"seconds":start.elapsed().as_secs_f64()})
    } else {
        json!({"enabled":false,"rows":0})
    };
    let actor = if anneal_rows > 0 { "annealed-tail" } else { "main-ema" };
    net.save_ema(&ema).map_err(anyhow::Error::msg)?;
    let fit_seconds = fit_start.elapsed().as_secs_f64() - yielded;
    let (util, peak, samples) = sampler.window(begin, gpu_samples::unix_ms());
    if let Some(panel) = &panel {
        panel.save(&net, &tmp.path().join("trained-gaps.jsonl"))?;
    }
    // Diagnostic: gradient of the scalars on the gated layer over the main loss's,
    // on training rows, after the checkpoint is safe on disk.
    let aux_gradient = if aux.is_some() {
        let norms = || -> Result<Value> {
            let (mut main, mut scalar) = (0f64, 0f64);
            for chunk in groups.chunks(PHYSICAL_BATCH).take(8) {
                let x: Vec<_> = chunk.iter().map(|g| g.arms[0].inputs[0].clone()).collect();
                let y: Vec<_> = chunk.iter().map(|g| label(&g.arms[0], 1.0, None)).collect();
                let (m, s) = net.scalar_gradient_norms(&x, &y).map_err(anyhow::Error::msg)?;
                main += f64::from(m).powi(2);
                scalar += f64::from(s).powi(2);
            }
            Ok(json!({"main_norm":main.sqrt(),"scalar_norm":scalar.sqrt(),"ratio":(scalar / main.max(1e-30)).sqrt()}))
        };
        norms().unwrap_or_else(|e| json!({"error":e.to_string()}))
    } else {
        Value::Null
    };
    // Release the training network before loading the saved checkpoint, so two
    // networks and their workspaces never sit on the shared card at once.
    drop(net);
    let mut fresh = load_net(&ema)?;
    if let Some(panel) = &panel {
        panel.save(&fresh, &tmp.path().join("ema-gaps.jsonl"))?;
    }
    let mut holdout_detail = Vec::new();
    let holdout_metrics = if holdout.is_empty() { Value::Null } else { metrics_rows(&mut fresh, &holdout, Some(&mut holdout_detail))? };
    if !holdout_detail.is_empty() {
        write_rows(&tmp.path().join("holdout_rows.csv"), &holdout_detail)?;
        write_rows(&tmp.path().join("parent_holdout_rows.csv"), &parent_detail)?;
    }
    let archive_metrics = if archive.is_empty() { Value::Null } else { metrics(&mut fresh, &archive)? };
    let mut by_band = BTreeMap::<&str, usize>::new();
    for g in &groups {
        *by_band.entry(metric_band(g.bag)).or_default() += 1;
    }
    let report = json!({"schema":"continuous-fit-v1","generation":c.generation,"parent":c.parent,"parent_sha256":factual::digest(&c.parent)?,
        "ema_sha256":factual::digest(&ema)?,"state_sha256":factual::digest(&state)?,"continued_optimizer":continued,"parent_state":c.parent_state,"fit_binary_sha256":factual::digest(&std::env::current_exe()?)?,"config_sha256":factual::digest(config)?,
        "lr":c.lr,"actor":actor,"anneal":anneal,"passes":c.passes,"slice_rows":groups.len(),"recent_rows":recent_rows,"recent_games":c.recent_games,"recent_fraction":c.recent_fraction,"slice_games":used_games,"buffer_games":c.train.len(),"buffer_rows":buffer_rows,
        "slice_rows_by_band":by_band,"examples":examples,"fit_seconds":fit_seconds,"examples_s":examples as f64/fit_seconds.max(1e-9),
        "pack_seconds":pack_seconds,"gpu_mean_pct":util,"peak_gpu_mib":peak,"gpu_samples":samples,
        "aux":aux_report,"aux_gradient":aux_gradient,"yielded_seconds":yielded,"hybrid_gap":c.hybrid_gap,
        "holdout_games":c.holdout.len(),"parent_holdout":parent_holdout,"holdout":holdout_metrics,"archive":archive_metrics,
        "seconds":start.elapsed().as_secs_f64()});
    fs::write(tmp.path().join("report.json"), serde_json::to_vec_pretty(&report)?)?;
    drop(sampler);
    fs::rename(tmp.path(), output)?;
    println!("{report}");
    Ok(())
}

/// Rate at `step` of `steps` on a cosine from `start` to `end`.
fn cosine(start: f32, end: f32, step: usize, steps: usize) -> f32 {
    let t = if steps > 1 { step.min(steps - 1) as f64 / (steps - 1) as f64 } else { 1. };
    (f64::from(end) + f64::from(start - end) * 0.5 * (1. + (std::f64::consts::PI * t).cos())) as f32
}

/// Move bag-zero roots behind the others, keeping the order within each part, and
/// return how many roots come first. The annealed tail trains on that prefix only.
fn tail_prefix(groups: &mut [Root]) -> usize {
    groups.sort_by_key(|g| g.bag == 0);
    groups.partition_point(|g| g.bag != 0)
}

/// Band of a tail row in the batch order's own split, with bag 1 in the low band.
fn tail_band(bag: u8) -> &'static str {
    match bag {
        0 => "0",
        1..=7 => "1-7",
        8..=14 => "8-14",
        15..=30 => "15-30",
        _ => "31+",
    }
}

/// One pass over the slice in the band-balanced batch order, at full weight on the
/// settled outcome, stopping after `limit` rows. `lr` maps the optimizer step within
/// the pass to its rate. A side job waits between logical batches while a loop fit runs.
/// Returns the rows trained in each band.
#[allow(clippy::too_many_arguments)]
fn pass_once(net: &mut LeafCritic, groups: &[Root], pass: usize, generation: u32, lr: &dyn Fn(usize) -> f32,
    limit: usize, guard: &mut FitGuard, yield_to: Option<&Path>, yielded: &mut f64, mut panel: Option<&mut hybrid_gap::Panel>) -> Result<BTreeMap<&'static str, usize>> {
    let mut rng = StdRng::seed_from_u64(0x534541524348 ^ (u64::from(generation) << 32) ^ pass as u64);
    let order = equal_band_order(groups, &mut rng)?;
    let sides = orientations(groups, &order, pass, generation);
    let mut examples = 0;
    let mut by_band = BTreeMap::new();
    let anchors = if panel.is_some() { 192 } else { 256 };
    for (step, (batch, side)) in order.chunks(anchors).zip(sides.chunks(anchors)).enumerate() {
        if examples >= limit {
            break;
        }
        let waited = yield_to_loop(yield_to, net)?;
        if waited > 0. {
            *yielded += waited;
            guard.resume();
        }
        let mut x: Vec<_> = batch.iter().zip(side).map(|(&(i, j), &d)| groups[i].arms[j].inputs[d].clone()).collect();
        let mut y: Vec<_> = batch.iter().map(|&(i, j)| label(&groups[i].arms[j], 1.0, None)).collect();
        if let Some(p) = panel.as_deref_mut() {
            p.append(&mut x, &mut y);
        }
        let targets: Vec<_> = x.iter().map(|_| LeafTarget { spread: 0, reply: None, reply2: None }).collect();
        net.enqueue_returns(&x, &targets, &y, lr(step)).map_err(anyhow::Error::msg)?;
        examples += batch.len();
        for &(i, _) in batch {
            *by_band.entry(tail_band(groups[i].bag)).or_default() += 1;
        }
        guard.batch(net, x.len())?;
    }
    net.synchronize().map_err(anyhow::Error::msg)?;
    Ok(by_band)
}

/// The packed diagonal each scheduled row trains on. The first exposure of a row
/// starts from its source, row, pass and generation, so successive fits start a
/// repeated source on alternating views. Each further exposure of the same row in
/// the pass takes the other diagonal. The schedule and example count are unchanged.
fn orientations(groups: &[Root], order: &[(usize, usize)], pass: usize, generation: u32) -> Vec<usize> {
    let mut seen: HashMap<(usize, usize), usize> = HashMap::new();
    order
        .iter()
        .map(|&(i, j)| {
            let n = seen.entry((i, j)).or_default();
            let side = (groups[i].seed as usize ^ i ^ j ^ pass ^ generation as usize ^ *n) & 1;
            *n += 1;
            side
        })
        .collect()
}
