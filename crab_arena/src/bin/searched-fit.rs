//! Train LeafV2 on independent finalist re-evaluations. Usage: searched-fit RECIPE.json NEW_DIR
use anyhow::{Context, Result, ensure};
use crab_arena::{
    draw_returns::pack_searched,
    factual,
    gen0::{self, Row},
};
use crab_core::{klv::Klv, movegen::Kwg};
use crab_inference::spatial::{
    Precision,
    leaf::{BINS, LeafCritic, LeafCriticInput, LeafTarget, ReturnLabel},
};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    time::Instant,
};

#[path = "shared/gpu_samples.rs"]
mod gpu_samples;

#[path = "searched_fit/chain.rs"]
mod chain;
#[path = "searched_fit/cutoff_grid.rs"]
mod cutoff_grid;
#[path = "searched_fit/pass_grid.rs"]
mod pass_grid;
#[path = "searched_fit/paired_report.rs"]
mod paired_report;
#[path = "searched_fit/movement.rs"]
mod movement;
#[path = "searched_fit/resume.rs"]
mod resume;
#[path = "searched_fit/teacher.rs"]
mod teacher;
#[path = "searched_fit/window.rs"]
mod window;
#[path = "searched_fit/aux_target.rs"]
mod aux_target;
#[path = "searched_fit/continuous.rs"]
mod continuous;
const CONTINUOUS_SCHEMA: &str = "continuous-outcome-v1";
#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Target {
    Searched,
    Chain,
}
#[derive(Deserialize)]
struct Cohort {
    wave: u32,
    raw: PathBuf,
    rung: Option<u8>,
    actor_sha256: Option<String>,
    teacher: Option<teacher::Teacher>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Recipe {
    parent: PathBuf,
    parent_sha256: String,
    kwg: PathBuf,
    klv: PathBuf,
    raw: PathBuf,
    wave: u32,
    target: Target,
    #[serde(default)]
    shared_fit: bool,
    #[serde(default)]
    equal_band_batches: bool,
    #[serde(default)]
    teacher: Option<teacher::Teacher>,
    replay_window: Option<window::Window>,
    #[serde(default)]
    extra_cohorts: Vec<Cohort>,
    #[serde(default)]
    dev_cohorts: Vec<Cohort>,
    gen0_checkpoint: Option<PathBuf>,
    cutoff_grid: Option<cutoff_grid::Grid>,
}

#[derive(Deserialize)]
struct Record {
    entry_tag: Option<String>,
    rung: Option<u8>,
    reply_plies: Option<String>,
    reply_k: Option<usize>,
    reply_later_k: Option<usize>,
    depths: Option<[u8; 3]>,
    held_out_depths: Option<[u8; 3]>,
    low_greedy_six: Option<bool>,
    depth_schedule: Option<crab_core::player::cutoff::greedy::reply::DepthSchedule>,
    seed: u64,
    root_ply: u16,
    root_seat: u8,
    root_bag: u8,
    rank: usize,
    row: Row,
    played: bool,
    static_best: Option<bool>,
    searched_mp: f32,
    searched_pmf: Vec<f32>,
    worlds: u32,
    se: f32,
    final_spread: i32,
    exact_spread: Option<i32>,
}

fn match_points(spread: i32) -> f32 {
    (spread.signum() + 1) as f32 * 0.5
}
const PRECISION_FLOOR_SE: f32 = 0.02;
const RATES: [f32; 3] = [3e-5, 1e-4, 3e-4];
const ANCHORS: [f32; 2] = [0.02, 0.10];

struct Arm {
    inputs: Vec<LeafCriticInput>,
    searched: ReturnLabel,
    se: f32,
    worlds: u32,
    exact: Option<i32>,
    settled: i32,
    played: bool,
    chain: [f64; chain::N],
}
fn target_mp(a: &Arm, decay: Option<usize>) -> f32 {
    let q = a.searched.searched.unwrap().0;
    if a.played
        && a.worlds > 0
        && a.exact.is_none()
        && let Some(j) = decay
    {
        return (f64::from(q) + a.chain[j]).clamp(0., 1.) as f32;
    }
    q
}

fn label(arm: &Arm, anchor: f32, decay: Option<usize>) -> ReturnLabel {
    if let Some(spread) = arm.exact {
        let mut y = ReturnLabel::settled(spread);
        y.searched = Some((match_points(spread), 1.));
        y.change = arm.searched.change;
        return y;
    }
    let mut y = arm.searched.clone();
    let precision = if arm.worlds == 0 {
        0.
    } else {
        (PRECISION_FLOOR_SE / arm.se.max(PRECISION_FLOOR_SE)).powi(2)
    };
    let anchor_weight = if arm.played { anchor } else { 0. };
    let weight = precision + anchor_weight;
    // Combining the targets gives the same gradient as adding their weighted CE and Brier.
    for p in &mut y.pmf {
        *p *= precision / weight;
    }
    y.pmf[(arm.settled.clamp(-129, 129) + 129) as usize] += anchor_weight / weight;
    let mp =
        (target_mp(arm, decay) * precision + match_points(arm.settled) * anchor_weight) / weight;
    y.searched = Some((mp, weight));
    y
}

struct Root {
    seed: u64,
    bag: u8,
    arms: Vec<Arm>,
}

fn load(
    r: &Recipe,
    k: &Kwg,
    l: &Klv,
    dev_only: bool,
) -> Result<(
    Vec<Root>,
    Vec<Root>,
    BTreeSet<String>,
    [chain::LedgerStats; 2],
    Vec<Value>,
)> {
    use sha2::{Digest, Sha256};
    let mut report = Vec::new();

    let mut train = Vec::new();
    let mut dev = Vec::new();
    let mut binaries = BTreeSet::new();
    let mut seeds = BTreeSet::new();
    let mut stats: [chain::LedgerStats; 2] = Default::default();
    let admissions = r.admissions()?;
    let current = admissions[0].rung;
    for admission in admissions {
        let window::Admission {
            wave,
            raw,
            actor,
            teacher,
            rung,
            include_train,
        } = admission;
        let min_bag = rung.as_ref().map_or(8, |r| r.minimum_bag());
        let historical = r.replay_window.as_ref().is_some_and(|w| w.is_historical(wave));
        let same_family = !historical || window::same_family(raw, actor, r)?;
        let same_field = teacher.zip(r.teacher.as_ref()).is_none_or(|(source, target)|
            source.reply_field.as_deref().unwrap_or("static") == target.reply_field.as_deref().unwrap_or("static"));
        let mut entry_counts = BTreeMap::<(&str, &str, &str), usize>::new();
        let mut band_counts = BTreeMap::<&str, [usize; 2]>::new();
        let mut teacher_settings = None;
        let mut dirs = fs::read_dir(raw)?.collect::<std::io::Result<Vec<_>>>()?;
        dirs.sort_by_key(|e| e.file_name());
        let mut games = [0usize; 3];
        let mut rows = [0usize; 3];
        let mut manifest_hash = Sha256::new();
        let initial_roots = [train.len(), dev.len()];
        for dir in dirs {
            let name = dir.file_name();
            let name = name.to_string_lossy();
            let Some(id) = name.strip_prefix("game-") else {
                continue;
            };
            let seed = id.parse::<u64>()?;
            ensure!(seeds.insert(seed), "duplicate deal {seed}");

            let bytes = fs::read(dir.path().join("manifest.json"))?;
            manifest_hash.update(seed.to_le_bytes());
            manifest_hash.update(Sha256::digest(&bytes));
            let manifest: Value = serde_json::from_slice(&bytes)?;
            ensure!(
                manifest["generation"] == wave && manifest["seed"] == seed,
                "wrong cohort or seed for {seed}"
            );
            let (source_seed, entry_tag) = if let Some(entry) = manifest.get("entry") {
                let source = entry["source_seed"].as_u64().context("missing entry source seed")?;
                let split = gen0::split(source);
                ensure!(entry["source_split"] == split && entry["reshuffle_seed"] == seed, "invalid suffix provenance");
                let path = Path::new(entry["source_game"].as_str().context("missing source path")?).join("manifest.json");
                ensure!(entry["source_sha256"] == factual::digest(&path)?, "source game changed");
                let original: Value = serde_json::from_slice(&fs::read(path)?)?;
                ensure!(original["seed"] == source && original.get("entry").is_none());
                (source, Some("late-entry"))
            } else { (seed, None) };
            let split = gen0::split(source_seed);
            games[split] += 1;
            rows[split] +=
                usize::try_from(manifest["rows"].as_u64().context("missing manifest rows")?)?;
            ensure!(
                manifest["checkpoint"].as_str() == Some(actor),
                "teacher mismatch on deal {seed}"
            );
            binaries.insert(
                manifest["binary"]
                    .as_str()
                    .context("missing producer digest")?
                    .to_owned(),
            );
            ensure!(
                manifest["graph"] == factual::GRAPH && manifest["klv"] == gen0::KLV_SHA256,
                "wrong lexicon or leave table on {seed}"
            );
            if let Some(teacher) = teacher {
                teacher
                    .validate(&manifest, r.target)
                    .with_context(|| format!("teacher configuration on {seed}"))?;
                let expected = rung.as_ref().context("missing rung registration")?;
                ensure!(
                    manifest["rung"] == expected.rung
                        && manifest["reply_plies"] == expected.reply_plies
                        && manifest["depth_schedule"] == json!(expected.depth_schedule)
                        && manifest["depths"] == json!(expected.depths)
                        && manifest.get("held_out_depths").unwrap_or(&manifest["depths"]) == &json!(expected.held_out_depths),
                    "manifest disagrees with rung registration for {seed}"
                );
                let settings = json!({"reply_field":teacher.reply_field.as_deref().unwrap_or("static"),"reply_k":expected.reply_k,"reply_later_k":expected.reply_later_k,"reply_view":manifest["reply_view"],"cutoff_view":manifest["cutoff_view"],"depths":manifest["depths"],"held_out_depths":expected.held_out_depths,"depth_schedule":expected.depth_schedule,"candidates":manifest["candidates"],"batch":manifest["batch"]});
                ensure!(
                    settings["depths"]
                        .as_array()
                        .is_some_and(|ds| ds.len() == 3
                            && ds.iter().all(|d| d.as_u64().is_some_and(|v| v > 0)))
                        && settings["candidates"].as_u64().is_some_and(|v| v >= 4)
                        && settings["batch"].as_u64().is_some_and(|v| v > 0),
                    "missing search settings on {seed}"
                );
                ensure!(
                    teacher_settings.get_or_insert_with(|| settings.clone()) == &settings,
                    "mixed depth, field or scorer batch on {seed}"
                );
            } else {
                ensure!(
                    manifest["schema"] == "searched-value-v2"
                        && manifest.get("reply_k").is_none_or(|k| *k == 1),
                    "searching-teacher games require the registered teacher settings"
                );
            }
            if split == 2 || (historical && split != 0) || ((dev_only || !include_train) && split == 0) {
                continue;
            }
            let path = dir.path().join("searched.jsonl");
            ensure!(
                manifest["rows_sha256"] == factual::digest(&path)?,
                "game manifest or frame digest mismatch on {seed}"
            );
            let ledger = dir.path().join("turns.jsonl");
            ensure!(
                manifest["turns_sha256"] == factual::digest(&ledger)?,
                "turn ledger digest mismatch on {seed}"
            );
            let mut turns = Vec::new();
            for line in BufReader::new(fs::File::open(&ledger)?).lines() {
                turns.push(serde_json::from_str::<chain::Turn>(&line?)?);
            }
            ensure!(
                manifest["turns"] == turns.len() as u64 && turns.iter().all(|t| t.seed == seed),
                "invalid turn ledger count or seed on {seed}"
            );
            let chains = if let Some(teacher) = teacher {
                teacher::ledger(&turns, teacher.net_evaluation_budget, min_bag)
                    .with_context(|| format!("game {seed}"))?;
                None
            } else {
                Some(
                    chain::corrections(&turns, &mut stats[split])
                        .with_context(|| format!("game {seed}"))?,
                )
            };
            let end = turns.last().context("missing end of game")?;
            let final_spread = end
                .terminal_spread
                .or(end.exact_spread)
                .context("missing final settlement")?;
            let worlds = manifest["common_worlds"]
                .as_u64()
                .context("missing world count")?;
            let mut count = 0u64;
            let mut groups = BTreeMap::<u16, Vec<Record>>::new();
            for line in BufReader::new(fs::File::open(&path)?).lines() {
                let rec: Record = serde_json::from_str(&line?)?;
                ensure!(rec.entry_tag.as_deref() == entry_tag, "row/manifest entry tag mismatch");
                if let Some(expected) = &rung {
                    window::validate_row(&rec, expected)?;
                }
                ensure!(rec.seed == seed && rec.root_seat <= 1, "bad deal or seat");
                ensure!(
                    rec.root_bag < min_bag || u64::from(rec.worlds) == worlds,
                    "incomplete independent worlds on {seed}"
                );
                groups.entry(rec.root_ply).or_default().push(rec);
                count += 1;
            }
            ensure!(
                manifest["rows"] == count,
                "game row count mismatch on {seed}"
            );
            ensure!(!groups.is_empty(), "empty deal {seed}");
            for turn in turns.iter().filter(|t| t.bag >= min_bag && t.action.is_some()) {
                ensure!(
                    groups.contains_key(&turn.ply),
                    "upper turn lacks searched rows at {seed}/{}",
                    turn.ply
                );
            }
            if end.exact_spread.is_some() {
                ensure!(
                    groups.contains_key(&end.ply),
                    "proof missing its training row on {seed}"
                );
            }
            for (ply, mut recs) in groups {
                recs.sort_by_key(|r| r.rank);
                let bag = recs[0].root_bag;
                let seat = recs[0].root_seat;
                ensure!(
                    recs.iter().filter(|r| r.played).count() == 1 && recs.len() <= 256,
                    "invalid played arm count or group length on {seed}/{ply}"
                );
                let turn = turns
                    .get(usize::from(ply))
                    .context("root missing from played ledger")?;
                ensure!(turn.bag == bag, "bag mismatch at {seed}/{ply}");
                if bag == 0 {
                    ensure!(
                        seat == 1 - turn.seat,
                        "empty afterstate must be in last mover orientation at {seed}/{ply}"
                    );
                }
                if bag >= min_bag {
                    ensure!(
                        turn.seat == seat && turn.action.is_some(),
                        "seat or action mismatch at {seed}/{ply}"
                    );
                }
                if bag >= min_bag && r.teacher.is_some() {
                    ensure!(
                        recs.len() <= 4 && recs[0].played,
                        "unexpected extra arm or misranked played finalist at {seed}/{ply}"
                    );
                } else if bag >= min_bag {
                    let static_arms = recs
                        .iter()
                        .filter(|r| r.static_best == Some(true))
                        .collect::<Vec<_>>();
                    ensure!(static_arms.len() == 1, "missing static arm at {seed}/{ply}");
                    let played = recs.iter().find(|r| r.played).unwrap();
                    let d = f64::from(played.searched_mp) - f64::from(static_arms[0].searched_mp);
                    ensure!(
                        (d - turn.chosen_minus_static.unwrap()).abs() < 2e-6,
                        "paired D disagrees with searched arms at {seed}/{ply}"
                    );
                }
                if split == 0 && r.replay_window.as_ref().is_some_and(|w| w.compatible_bands) {
                    let allowed = !historical || (same_family && same_field && turn.exact_spread.is_none()
                        && window::compatible(rung.unwrap(), current.unwrap(), bag));
                    let label = match bag { 1 => "1", 2..=7 => "2-7", _ => band(bag) };
                    band_counts.entry(label).or_default()[usize::from(!allowed)] += recs.len();
                    if !allowed { continue; }
                }
                *entry_counts.entry((if split == 0 {"train"} else {"dev"},entry_tag.unwrap_or("whole-game"),
                    match bag {1 => "1", 2..=7 => "2-7", _ => band(bag)})).or_default() += recs.len();
                let mut arms = Vec::with_capacity(recs.len());
                for (i, rec) in recs.into_iter().enumerate() {
                    ensure!(
                        i == rec.rank && rec.root_bag == bag && rec.root_seat == seat,
                        "inconsistent group {seed}/{ply}"
                    );
                    ensure!(
                        rec.se.is_finite() && rec.se >= 0. && (0. ..=1.).contains(&rec.searched_mp)
                    );
                    ensure!(
                        (bag >= min_bag && rec.worlds >= 2) || (bag < min_bag && rec.played && rec.worlds == 0),
                        "incorrect worlds {seed}/{ply}"
                    );
                    let oriented = |s: i32, from: u8| if from == rec.root_seat { s } else { -s };
                    ensure!(
                        rec.final_spread == oriented(final_spread, end.seat)
                            && rec.row.spread == rec.final_spread,
                        "settled spread orientation at {seed}/{ply}"
                    );
                    let proof = turn.exact_spread.map(|s| oriented(s, turn.seat));
                    ensure!(rec.exact_spread == proof, "proof target at {seed}/{ply}");
                    let pmf: [f32; BINS] = rec
                        .searched_pmf
                        .try_into()
                        .map_err(|_| anyhow::anyhow!("wrong spread bin count"))?;
                    ensure!(
                        pmf.iter().all(|p| p.is_finite() && *p >= 0.)
                            && (pmf.iter().sum::<f32>() - 1.).abs() < 1e-4
                    );
                    let last_refill = (min_bag == 2 && (2..=7).contains(&bag) && rec.row.bag == 0).then_some(bag);
                    let input = |transpose| pack_searched(&rec.row, transpose, k, l, last_refill).map(|p| p.0);
                    let mut inputs = vec![input(false)?];
                    if split == 0 {
                        inputs.push(input(true)?);
                    }
                    arms.push(Arm {
                        inputs,
                        searched: ReturnLabel {
                            pmf,
                            location: 0.,
                            change: [None; 2],
                            sibling: None,
                            searched: Some((rec.searched_mp, 1.)),
                        },
                        worlds: rec.worlds,
                        se: rec.se,
                        played: rec.played,
                        chain: if rec.played
                            && rec.worlds > 0
                            && let Some(chains) = &chains
                        {
                            chains[usize::from(ply)]
                        } else {
                            [0.; chain::N]
                        },
                        settled: rec.final_spread,
                        exact: rec.exact_spread,
                    });
                }
                if split == 0 { &mut train } else { &mut dev }.push(Root { seed: source_seed, bag, arms });
            }
        }
        ensure!(games.iter().sum::<usize>() > 0, "empty cohort {wave}");
        report.push(json!({"wave":wave,"raw":raw,"manifest_roster_sha256":format!("{:x}",manifest_hash.finalize()),
            "train":{"games":games[0],"roots":train.len()-initial_roots[0],"rows":rows[0]},
            "dev":{"games":games[1],"roots":dev.len()-initial_roots[1],"rows":rows[1]},
            "reserved":{"games":games[2],"rows":rows[2]}}));
        if let Some(teacher) = teacher {
            let item = report.last_mut().unwrap();
            if entry_counts.keys().any(|(_,tag,_)| *tag=="late-entry") {
                for ((split,tag,band),n) in entry_counts {
                    item[split]["rows_by_entry"][tag][band] = json!(n);
                }
            }
            item["rung"] = json!(rung.as_ref().unwrap().rung);
            item["actor_sha256"] = json!(actor);
            item["loss_weight"] = json!(1.);
            item["proof_weight"] = json!(1.);
            if !include_train {
                item["excluded_historical_train"] = json!({"games":games[0],"rows":rows[0]});
                item["train"] = json!({"games":0,"rows":0,"roots":0});
            }
            if r.replay_window.as_ref().is_some_and(|w| w.compatible_bands) {
                item["train"]["band_rows"] = json!(band_counts.iter().map(|(band, [admitted, excluded])|
                    (band, json!({"admitted": admitted, "excluded": excluded}))).collect::<BTreeMap<_,_>>());
                item["train"]["rows"] = json!(band_counts.values().map(|v| v[0]).sum::<usize>());
                if historical { item["dev"] = json!({"games":0,"rows":0,"roots":0}); }
            }
            item["teacher"] = json!(teacher);
            item["search_settings"] = json!(teacher_settings);
            item["dev"]["proved_rows"] = json!(
                dev[initial_roots[1]..]
                    .iter()
                    .flat_map(|r| &r.arms)
                    .filter(|a| a.exact.is_some())
                    .count()
            );
            if !dev_only {
                item["train"]["proved_rows"] = json!(
                    train[initial_roots[0]..]
                        .iter()
                        .flat_map(|r| &r.arms)
                        .filter(|a| a.exact.is_some())
                        .count()
                );
            }
        }
    }
    ensure!(
        (dev_only || !train.is_empty()) && !dev.is_empty(),
        "need train and held-out games"
    );
    ensure!(
        r.replay_window.is_some() || binaries.len() == 1,
        "mixed unregistered producer revisions"
    );
    Ok((train, dev, binaries, stats, report))
}

#[derive(Default, Serialize, Clone)]
struct Metrics {
    searched_rows: usize,
    played_rows: usize,
    searched_mse: f64,
    target_mse: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    chain_mse: Option<[f64; chain::N]>,
    searched_ce: f64,
    outcome_brier: f64,
    outcome_nll: f64,
    settled_spread_nll: f64,
}
impl Metrics {
    fn finish(mut self) -> Self {
        let n = self.searched_rows.max(1) as f64;
        self.searched_mse /= n;
        self.target_mse /= n;
        for mse in self.chain_mse.iter_mut().flatten() {
            *mse /= n;
        }
        self.searched_ce /= n;
        let n = self.played_rows.max(1) as f64;
        self.outcome_brier /= n;
        self.outcome_nll /= n;
        self.settled_spread_nll /= n;
        self
    }
}

struct Dev {
    searched_by_band_game: BTreeMap<(&'static str, u64), (f64, usize)>,
    pooled: Metrics,
    bands: BTreeMap<&'static str, Metrics>,
    outcome_by_game: BTreeMap<u64, (f64, f64, usize)>,
    by_game: BTreeMap<u64, ([f64; 1 + chain::N], usize)>,
}
impl Dev {
    fn json(&self) -> Value {
        json!({"pooled":self.pooled,"by_bag":self.bands})
    }
}
fn band(bag: u8) -> &'static str {
    match bag {
        0 => "0",
        1..=7 => "1-7",
        8..=14 => "8-14",
        15..=30 => "15-30",
        _ => "31+",
    }
}

fn evaluate(
    net: &mut LeafCritic,
    dev: &[Root],
    decay: Option<usize>,
    with_chain: bool,
) -> Result<Dev> {
    let arms: Vec<_> = dev
        .iter()
        .flat_map(|g| g.arms.iter().map(move |a| (g, a)))
        .collect();
    let mut pooled = Metrics::default();
    let mut bands = BTreeMap::new();
    let mut by_game = BTreeMap::new();
    let mut searched_by_band_game = BTreeMap::new();
    let mut outcome_by_game = BTreeMap::new();
    net.swap_average().map_err(anyhow::Error::msg)?;
    for batch in arms.chunks(128) {
        let x = batch
            .iter()
            .map(|(_, a)| a.inputs[0].clone())
            .collect::<Vec<_>>();
        let pred = net.predict(&x).map_err(anyhow::Error::msg)?;
        ensure!(pred.len() == batch.len());
        for ((g, a), p) in batch.iter().zip(pred) {
            let point = f64::from(p.mp);
            ensure!((0. ..=1.).contains(&point) && p.pmf.iter().all(|q| q.is_finite() && *q >= 0.));
            let searched = (point - f64::from(a.searched.searched.unwrap().0)).powi(2);
            let target_error = (point - f64::from(target_mp(a, decay))).powi(2);
            let chain_errors: Option<[f64; chain::N]> = with_chain.then(|| {
                std::array::from_fn(|j| (point - f64::from(target_mp(a, Some(j)))).powi(2))
            });
            let ce: f64 = a
                .searched
                .pmf
                .iter()
                .zip(&p.pmf)
                .map(|(&t, &p)| -f64::from(t) * f64::from(p).max(1e-30).ln())
                .sum();
            let y = f64::from(match_points(a.settled));
            let bin = (a.settled.clamp(-129, 129) + 129) as usize;
            if a.worlds > 0 {
                let (sse, rows) = searched_by_band_game.entry((band(g.bag),g.seed)).or_insert((0.,0));
                *sse += searched;
                *rows += 1;
                let (sum, n) = by_game.entry(g.seed).or_insert(([0.; 1 + chain::N], 0));
                sum[0] += searched;
                for (sum, error) in sum[1..].iter_mut().zip(chain_errors.into_iter().flatten()) {
                    *sum += error;
                }
                *n += 1;
            }
            let brier = (point - y).powi(2);
            let log_loss = -y * point.max(1e-30).ln() - (1. - y) * (1. - point).max(1e-30).ln();
            if a.played {
                let (brier_sum, loss_sum, count) =
                    outcome_by_game.entry(g.seed).or_insert((0., 0., 0));
                *brier_sum += brier;
                *loss_sum += log_loss;
                *count += 1;
            }
            for m in [&mut pooled, bands.entry(band(g.bag)).or_default()] {
                if a.worlds > 0 {
                    m.searched_rows += 1;
                    m.searched_mse += searched;
                    m.target_mse += target_error;
                    if let Some(errors) = chain_errors {
                        for (sum, error) in m
                            .chain_mse
                            .get_or_insert([0.; chain::N])
                            .iter_mut()
                            .zip(errors)
                        {
                            *sum += error;
                        }
                    }
                    m.searched_ce += ce;
                }
                if a.played {
                    m.played_rows += 1;
                    m.outcome_brier += brier;
                    m.outcome_nll += log_loss;
                    m.settled_spread_nll -= f64::from(p.pmf[bin]).max(1e-30).ln();
                }
            }
        }
    }
    net.swap_average().map_err(anyhow::Error::msg)?;
    ensure!(
        by_game.len() >= 2,
        "need at least two held-out searched games"
    );
    Ok(Dev {
        searched_by_band_game,
        pooled: pooled.finish(),
        bands: bands.into_iter().map(|(b, m)| (b, m.finish())).collect(),
        by_game,
        outcome_by_game,
    })
}

// Parent minus candidate, with paired deals as the independent observations.
#[derive(Serialize, Clone, Copy)]
struct Gain {
    improvement: f64,
    paired_game_se: f64,
}
fn gain(changes: impl Iterator<Item = (f64, usize)>) -> Gain {
    let changes = changes.collect::<Vec<_>>();
    let n = changes.iter().map(|(_, n)| *n).sum::<usize>() as f64;
    let games = changes.len() as f64;
    let improvement = changes.iter().map(|(x, _)| *x).sum::<f64>() / n;
    let variance = changes
        .iter()
        .map(|(x, rows)| (x - improvement * (*rows as f64)).powi(2))
        .sum::<f64>();
    Gain {
        improvement,
        paired_game_se: (games / (games - 1.) * variance).sqrt() / n,
    }
}
fn mse_gain(parent: &Dev, candidate: &Dev, column: usize) -> Gain {
    gain(
        parent
            .by_game
            .iter()
            .map(|(seed, (sum, n))| (sum[column] - candidate.by_game[seed].0[column], *n)),
    )
}
fn outcome_gains(parent: &Dev, candidate: &Dev) -> [Gain; 2] {
    [false, true].map(|nll| {
        gain(
            parent
                .outcome_by_game
                .iter()
                .map(|(seed, &(p_brier, p_nll, n))| {
                    let (c_brier, c_nll, _) = candidate.outcome_by_game[seed];
                    (
                        if nll {
                            p_nll - c_nll
                        } else {
                            p_brier - c_brier
                        },
                        n,
                    )
                }),
        )
    })
}

#[derive(Clone, Copy)]
struct TrialScore {
    trial: usize,
    target_mse: f64,
    played_brier: f64,
    played_nll: f64,
}
#[derive(Default)]
struct Leaders([Option<TrialScore>; chain::N]);
impl Leaders {
    // At a fixed decay, choose LR, anchor and pass by error against its own targets.
    fn offer(&mut self, group: usize, score: TrialScore) -> bool {
        if self.0[group].is_some_and(|best| best.target_mse <= score.target_mse) {
            return false;
        }
        self.0[group] = Some(score);
        true
    }
    // A baseline has one group. For the chain, compare the winners on played outcomes.
    fn selected(&self) -> Option<(usize, TrialScore)> {
        self.0
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.map(|s| (i, s)))
            .min_by(|(_, a), (_, b)| {
                a.played_brier
                    .total_cmp(&b.played_brier)
                    .then_with(|| a.played_nll.total_cmp(&b.played_nll))
            })
    }
}
const PHYSICAL_BATCH: usize = 64;
const MAX_GPU_MIB: f64 = 7.4 * 1024.;
fn min_examples_s(shared_fit: bool) -> f64 {
    if shared_fit { 200. } else { 1000. }
}

fn check_fit_rate(rate: f64, floor: f64) -> Result<()> {
    ensure!(
        rate >= floor,
        "training at {rate:.0} examples/s, below {floor}"
    );
    Ok(())
}
struct FitGuard<'a> {
    sampler: &'a gpu_samples::Sampler,
    max_mib: f64,
    min_rate: f64,
    checked: Instant,
    window: Instant,
    window_ms: u128,
    examples: usize,
}
impl<'a> FitGuard<'a> {
    fn new(sampler: &'a gpu_samples::Sampler, min_rate: f64) -> Self {
        Self {
            sampler,
            max_mib: MAX_GPU_MIB,
            min_rate,
            checked: Instant::now(),
            window: Instant::now(),
            window_ms: gpu_samples::unix_ms(),
            examples: 0,
        }
    }
    /// Restart the rate window after a deliberate pause.
    fn resume(&mut self) {
        self.window = Instant::now();
        self.window_ms = gpu_samples::unix_ms();
        self.examples = 0;
    }
    fn batch(&mut self, net: &LeafCritic, n: usize) -> Result<()> {
        self.examples += n;
        if self.checked.elapsed().as_secs_f64() < 1. {
            return Ok(());
        }
        net.synchronize().map_err(anyhow::Error::msg)?;
        self.checked = Instant::now();
        let (_, peak, samples) = self.sampler.window(self.window_ms, gpu_samples::unix_ms());
        ensure!(
            peak <= self.max_mib,
            "training GPU memory {peak:.0} MiB exceeds {:.1} MiB",
            self.max_mib
        );
        let dt = self.window.elapsed().as_secs_f64();
        if dt >= 10. {
            ensure!(samples > 0, "missing training GPU telemetry");
            let rate = self.examples as f64 / dt;
            check_fit_rate(rate, self.min_rate)?;
            self.window = Instant::now();
            self.window_ms = gpu_samples::unix_ms();
            self.examples = 0;
        }
        Ok(())
    }
}
/// Keep the four searched bands equally represented within every physical
/// batch. Reserve four of 64 positions for bag-zero outcomes when present.
fn equal_band_order(groups: &[Root], rng: &mut StdRng) -> Result<Vec<(usize, usize)>> {
    let mut pools: [Vec<(usize, usize)>; 5] = Default::default();
    for (i, g) in groups.iter().enumerate() {
        let b = match g.bag {
            1..=7 => 0,
            8..=14 => 1,
            15..=30 => 2,
            31.. => 3,
            0 => 4,
        };
        pools[b].extend((0..g.arms.len()).map(|j| (i, j)));
    }
    ensure!(
        pools[..4].iter().all(|p| !p.is_empty()),
        "equal-band batch requires training rows in all four bands"
    );
    let terminal = if pools[4].is_empty() { 0 } else { 4 };
    let per_band = (PHYSICAL_BATCH - terminal) / 4;
    let counts = [per_band, per_band, per_band, per_band, terminal];
    let examples = pools.iter().map(Vec::len).sum::<usize>();
    let mut cursor = [0; 5];
    let mut order = Vec::new();
    for _ in 0..examples.div_ceil(256) * 4 {
        for (band, pool) in pools.iter_mut().enumerate() {
            for _ in 0..counts[band] {
                if cursor[band] == 0 {
                    pool.shuffle(rng);
                }
                order.push(pool[cursor[band]]);
                cursor[band] = (cursor[band] + 1) % pool.len();
            }
        }
    }
    Ok(order)
}

fn epoch(
    net: &mut LeafCritic,
    groups: &[Root],
    epoch: usize,
    wave: u32,
    anchor: f32,
    lr: f32,
    decay: Option<usize>,
    guard: &mut FitGuard,
    stop: Option<Instant>,
    equal_bands: bool,
) -> Result<usize> {
    epoch_with_cutoffs(net, groups, &[], epoch, wave, anchor, lr, decay, guard, stop, equal_bands)
}

fn epoch_with_cutoffs(
    net: &mut LeafCritic,
    groups: &[Root],
    cutoffs: &[cutoff_grid::Sample],
    epoch: usize,
    wave: u32,
    anchor: f32,
    lr: f32,
    decay: Option<usize>,
    guard: &mut FitGuard,
    stop: Option<Instant>,
    equal_bands: bool,
) -> Result<usize> {
    let mut order: Vec<_> = (0..groups.len()).collect();
    let mut rng = StdRng::seed_from_u64(0x534541524348 ^ (u64::from(wave) << 32) ^ epoch as u64);
    if equal_bands {
        let root_order = equal_band_order(groups, &mut rng)?;
        // Keep the baseline root order and exposure count intact. Each physical
        // cutoff row is used exactly once per pass, at unit loss weight.
        let mut order = vec![None; root_order.len()];
        if !cutoffs.is_empty() {
            order.extend((0..cutoffs.len()).map(Some));
            order.shuffle(&mut rng);
        }
        let mut roots = root_order.into_iter();
        let mut examples = 0;
        for batch in order.chunks(256) {
            let mut x = Vec::with_capacity(batch.len());
            let mut y = Vec::with_capacity(batch.len());
            for &sample in batch {
                if let Some(i) = sample {
                    let s = &cutoffs[i];
                    x.push(s.inputs[(s.source as usize ^ epoch) & 1].clone());
                    y.push(s.label.clone());
                    continue;
                }
                let (i, j) = roots.next().unwrap();
                let root = &groups[i];
                let arm = &root.arms[j];
                x.push(arm.inputs[(root.seed as usize ^ epoch) & 1].clone());
                y.push(label(arm, anchor, decay));
            }
            let targets = (0..batch.len())
                .map(|_| LeafTarget {
                    spread: 0,
                    reply: None,
                    reply2: None,
                })
                .collect::<Vec<_>>();
            net.enqueue_returns(&x, &targets, &y, lr)
                .map_err(anyhow::Error::msg)?;
            examples += batch.len();
            guard.batch(net, batch.len())?;
            if stop.is_some_and(|t| Instant::now() >= t) {
                break;
            }
        }
        net.synchronize().map_err(anyhow::Error::msg)?;
        return Ok(examples);
    }
    order.shuffle(&mut rng);
    let mut n = 0;
    while !order.is_empty() {
        let mut x = Vec::with_capacity(256);
        let mut y = Vec::with_capacity(256);
        let mut targets = Vec::with_capacity(256);
        while let Some(&next) = order.last() {
            let root = &groups[next];
            if x.len() + root.arms.len() > 256 {
                break;
            }
            order.pop();
            let transpose = (root.seed as usize ^ epoch) & 1;
            for a in &root.arms {
                x.push(a.inputs[transpose].clone());
                targets.push(LeafTarget {
                    spread: 0,
                    reply: None,
                    reply2: None,
                });
                y.push(label(a, anchor, decay));
            }
        }
        ensure!(!x.is_empty(), "root exceeds batch");
        n += x.len();
        net.enqueue_returns(&x, &targets, &y, lr)
            .map_err(anyhow::Error::msg)?;
        guard.batch(net, x.len())?;
        if stop.is_some_and(|stop| Instant::now() >= stop) {
            break;
        }
    }
    net.synchronize().map_err(anyhow::Error::msg)?;
    Ok(n)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if let [flag, config, out] = args.as_slice()
        && flag == Path::new("--continuous-fit")
    {
        return continuous::fit(config, out);
    }
    if let [flag, klv, lambda, games, out] = args.as_slice()
        && flag == Path::new("--aux-dump")
    {
        return continuous::aux_dump(klv, lambda, games, out);
    }
    if let [flag, kwg, klv, checkpoint, archive, out] = args.as_slice()
        && flag == Path::new("--continuous-eval")
    {
        return continuous::eval(kwg, klv, checkpoint, archive, out);
    }
    if let [flag, kwg, klv, panel] = args.as_slice()
        && flag == Path::new("--check-raw-health")
    {
        return continuous::health::run(kwg, klv, panel, None);
    }
    if let [flag, kwg, klv, panel, checkpoint, out] = args.as_slice()
        && flag == Path::new("--raw-health")
    {
        return continuous::health::run(kwg, klv, panel, Some((checkpoint, out)));
    }
    if let [flag, searched, chain, out] = args.as_slice()
        && flag == Path::new("--movement")
    {
        return movement::run(searched, chain, out);
    }
    if let [flag, recipe, out, nets @ ..] = args.as_slice()
        && flag == Path::new("--dump-dev")
    {
        return dump_dev(recipe, out, nets);
    }
    if let [flag, recipe, fit, out] = args.as_slice()
        && flag == Path::new("--paired-report")
    {
        return paired_report::rescore(recipe, fit, out);
    }
    if let [flag, plan] = args.as_slice()
        && flag == Path::new("--audit-cutoff")
    {
        let r: Recipe = serde_json::from_slice(&fs::read(plan)?)?;
        ensure!(factual::digest(&r.kwg)? == factual::GRAPH);
        let k = Kwg::from_bytes(&fs::read(&r.kwg)?).map_err(anyhow::Error::msg)?;
        let [train, dev] = cutoff_grid::samples(&r, &k)?;
        println!("{}", json!({"train_rows":train.len(),"dev_rows":dev.len(),
            "train_sources":train.iter().map(|s|s.source).collect::<BTreeSet<_>>(),
            "dev_sources":dev.iter().map(|s|s.source).collect::<BTreeSet<_>>()}));
        return Ok(());
    }
    let pass_grid = matches!(args.as_slice(), [_, _, flag] if flag == Path::new("--pass-grid"));
    let (plan, output, price, prior) = match args.as_slice() {
        [plan, out] => (plan, out, None, None),
        [plan, out, _] if pass_grid => (plan, out, None, None),
        [plan, out, flag] if flag == Path::new("--price") => (plan, out, Some(120), None),
        [plan, out, flag, dur] if flag == Path::new("--price") => (
            plan,
            out,
            Some(dur.to_str().context("price seconds")?.parse::<u64>()?),
            None,
        ),
        [plan, out, flag, stdout, grid] if flag == Path::new("--resume") => {
            (plan, out, None, Some((stdout, grid)))
        }
        _ => anyhow::bail!(
            "searched-fit RECIPE.json NEW_OUTPUT_DIR [--price [SECONDS] | --resume STDOUT GRID | --pass-grid]"
        ),
    };
    ensure!(!output.try_exists()?, "published output exists");
    let r: Recipe = serde_json::from_slice(&fs::read(plan)?)?;
    ensure!(
        factual::digest(&r.parent)? == r.parent_sha256
            && factual::digest(&r.kwg)? == factual::GRAPH
            && factual::digest(&r.klv)? == gen0::KLV_SHA256,
        "recipe digest mismatch"
    );
    let k = Kwg::from_bytes(&fs::read(&r.kwg)?).map_err(anyhow::Error::msg)?;
    let l = Klv::from_bytes(&fs::read(&r.klv)?).map_err(anyhow::Error::msg)?;
    let (mut train, mut dev, binaries, stats, cohorts) = load(&r, &k, &l, false)?;
    let chain_report = if r.teacher.is_some() {
        Value::Null
    } else {
        chain::center(&mut train, &mut dev)?
    };
    let parent_dir = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent_dir)?;
    let tmp = tempfile::Builder::new()
        .prefix(".searched-fit-")
        .tempdir_in(parent_dir)?;
    let sampler = gpu_samples::Sampler::start(&tmp.path().join("gpu.csv"))?;
    let passes = std::env::var("CRAB_FIT_PASSES")
        .unwrap_or_else(|_| "3".into())
        .parse::<usize>()?;
    ensure!(passes >= 2, "use at least two passes");
    let init = || -> Result<LeafCritic> {
        let mut n = LeafCritic::load(&r.parent, Precision::F16).map_err(anyhow::Error::msg)?;
        ensure!(n.is_v2());
        n.set_return_batch_limit(PHYSICAL_BATCH)
            .map_err(anyhow::Error::msg)?;
        n.configure_auxiliary(0., 0).map_err(anyhow::Error::msg)?;
        n.set_weight_decay(0.01).map_err(anyhow::Error::msg)?;
        Ok(n)
    };
    let min_rate = min_examples_s(r.shared_fit);
    if let Some(duration) = price {
        ensure!(duration > 0);
        let mut net = init()?;
        let mut guard = FitGuard::new(&sampler, min_rate);
        let start = Instant::now();
        let begin = gpu_samples::unix_ms();
        let stop = start + std::time::Duration::from_secs(duration);
        let mut pass = 0;
        let mut examples = 0;
        while Instant::now() < stop {
            pass += 1;
            examples += epoch(
                &mut net,
                &train,
                pass,
                r.wave,
                ANCHORS[0],
                RATES[0],
                None,
                &mut guard,
                Some(stop),r.equal_band_batches,
            )?;
        }
        let seconds = start.elapsed().as_secs_f64();
        let end = gpu_samples::unix_ms();
        let (util, peak, samples) = sampler.window(begin, end);
        let rate = examples as f64 / seconds;
        ensure!(
            samples > 0 && peak <= MAX_GPU_MIB,
            "price fault: {peak} MiB, {rate} examples/s, {samples} GPU samples"
        );
        check_fit_rate(rate, min_rate)?;
        let report = json!({"shared_fit":r.shared_fit,"min_examples_s":min_rate,"schema":"searched-fit-price-v1","cohorts":cohorts,"optimizer_start_ms":begin,"optimizer_end_ms":end,"recipe_sha256":factual::digest(plan)?,
            "fit_binary_sha256":factual::digest(&std::env::current_exe()?)?,"physical_batch":PHYSICAL_BATCH,
            "logical_batch":256,"seconds":seconds,"examples":examples,"examples_s":rate,
            "gpu_mean_pct":util,"peak_gpu_mib":peak,"gpu_samples":samples});
        fs::write(
            tmp.path().join("price.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
        drop(sampler);
        fs::rename(tmp.path(), output)?;
        println!("{report}");
        return Ok(());
    }
    let parent = evaluate(&mut init()?, &dev, None, r.teacher.is_none())?;
    let reference = paired_report::gen0(&r, &dev)?;
    let gen0_dev = r.teacher.as_ref().map(|_| reference.as_ref().unwrap_or(&parent).json());
    if r.cutoff_grid.is_some() {
        ensure!(r.equal_band_batches && r.parent_sha256 == paired_report::GEN0_SHA);
        return cutoff_grid::run(&r, plan, output, tmp, sampler, train, dev, cohorts,
                                binaries, parent, init, &k);
    }
    if pass_grid {
        ensure!(r.teacher.is_some() && r.target == Target::Searched,"pass grid requires a searching teacher");
        return pass_grid::run(&r, plan, output, tmp, sampler, train, dev, cohorts, binaries, parent, reference, init);
    }
    let dev_seeds = dev.iter().map(|root| root.seed).collect::<BTreeSet<_>>();
    let dev_games = dev_seeds.len();
    let dev_sample_warning = (dev_games <= 2).then(|| format!("Only {dev_games} independent held-out games. Outcome Brier and NLL cannot establish a strength change."));
    let mut trials = Vec::new();
    let mut leaders = Leaders::default();
    let mut scratch = tempfile::Builder::new()
        .prefix(".grid-")
        .tempdir_in(parent_dir)?;
    let ema = tmp.path().join("ema.bin");
    let decay_indices: [Option<usize>; chain::N] = std::array::from_fn(Some);
    let decays: &[Option<usize>] = match r.target {
        Target::Searched => &[None],
        Target::Chain => &decay_indices,
    };
    let mut group_panels: [Option<Dev>; chain::N] = Default::default();
    let identity = json!({"equal_band_batches":r.equal_band_batches,"shared_fit":r.shared_fit,"min_examples_s":min_rate,"recipe_sha256":factual::digest(plan)?,"passes":passes,"cohorts":cohorts,"decays":decays,"rates":RATES,"anchors":ANCHORS});
    fs::write(
        scratch.path().join("identity.json"),
        serde_json::to_vec_pretty(&identity)?,
    )?;
    scratch.disable_cleanup(true);
    let mut resumed = 0usize;
    if let Some((stdout, grid)) = prior {
        let examples = train.iter().map(|g| g.arms.len()).sum::<usize>();
        let examples = if r.equal_band_batches { examples.div_ceil(256)*256 } else { examples };
        trials = resume::read(stdout, grid, &identity, decays, passes, examples)?;
        resumed = trials.len();
        for (i, t) in trials.iter().enumerate() {
            leaders.offer(
                i / (passes * RATES.len() * ANCHORS.len()),
                resume::score(t, i)?,
            );
        }
        for (group, &decay) in decays.iter().enumerate() {
            if let Some(best) = leaders.0[group] {
                let mut file = resume::completed(grid, group, best.trial);
                if !file.exists() {
                    file = grid.join(format!("{group}.bin"));
                }
                let mut net =
                    LeafCritic::load(&file, Precision::F16).map_err(anyhow::Error::msg)?;
                let checked = evaluate(&mut net, &dev, decay, r.teacher.is_none())?;
                ensure!(
                    (checked.pooled.target_mse - best.target_mse).abs() < 1e-6
                        && (checked.pooled.outcome_brier - best.played_brier).abs() < 1e-6
                        && (checked.pooled.outcome_nll - best.played_nll).abs() < 1e-5,
                    "preserved checkpoint does not match completed trial {}",
                    best.trial
                );
                fs::copy(&file, scratch.path().join(format!("{group}.bin")))?;
                fs::copy(&file, resume::completed(scratch.path(), group, best.trial))?;
                group_panels[group] = Some(checked);
            }
        }
        for t in &trials {
            println!("{t}");
        }
    }
    let mut cell_start = 0;
    for (group, &decay) in decays.iter().enumerate() {
        let extended = r.teacher.as_ref().is_some_and(|t| t.held_out_depths == Some([4; 3]) && t.depth_schedule.is_none()) && r.target == Target::Searched;
        let mut baseline_setting = None;
        for anchor in ANCHORS.into_iter().chain([0.3,1.0].into_iter().filter(|_|extended)) {
            let extra = anchor > 0.1;
            if extra && baseline_setting.is_none() {
                let t = &trials[leaders.0[group].context("missing base grid winner")?.trial];
                baseline_setting = Some((t["lr"].as_f64().context("missing lr")? as f32,
                    t["pass"].as_u64().context("missing pass")? as usize));
            }
            for lr in RATES {
                if extra && lr != baseline_setting.unwrap().0 {continue;}
                let end_pass = if extra {baseline_setting.unwrap().1} else {passes};
                let start_index = cell_start;
                cell_start += passes;
                if start_index < resumed {
                    continue;
                }
                let mut net = init()?;
                for pass in 1..=end_pass {
                    let start = Instant::now();
                    let begin = gpu_samples::unix_ms();
                    let mut guard = FitGuard::new(&sampler, min_rate);
                    let n = epoch(
                        &mut net, &train, pass, r.wave, anchor, lr, decay, &mut guard, None,r.equal_band_batches,
                    )?;
                    let seconds = start.elapsed().as_secs_f64();
                    let (util, peak, samples) = sampler.window(begin, gpu_samples::unix_ms());
                    ensure!(
                        samples > 0 && peak <= MAX_GPU_MIB,
                        "epoch guard: {peak} MiB, {} examples/s, {samples} samples",
                        n as f64 / seconds
                    );
                    check_fit_rate(n as f64 / seconds, min_rate)?;
                    if extra && pass < end_pass {continue;}
                    let d = evaluate(&mut net, &dev, decay, r.teacher.is_none())?;
                    let searched = mse_gain(&parent, &d, 0);
                    let adjusted = mse_gain(&parent, &d, decay.map_or(0, |j| j + 1));
                    let [brier, nll] = outcome_gains(&parent, &d);
                    let receipt = json!({"shared_fit":r.shared_fit,"min_examples_s":min_rate,"decay":decay.map(|j|chain::DECAYS[j]),"lr":lr,"pass":pass,"outcome_anchor":anchor,
                        "dev":d.json(),"searched_mse_improvement":searched.improvement,"paired_game_se":searched.paired_game_se,
                        "gain":{"searched_mse":searched,"target_mse":adjusted,"outcome_brier":brier,"outcome_nll":nll},
                        "outcome_brier_warning":brier.improvement< -0.002,"examples":n,"examples_s":n as f64/seconds,
                        "seconds":seconds,"gpu_mean_pct":util,"peak_gpu_mib":peak,"gpu_samples":samples});
                    let score = TrialScore {
                        trial: trials.len(),
                        target_mse: d.pooled.target_mse,
                        played_brier: d.pooled.outcome_brier,
                        played_nll: d.pooled.outcome_nll,
                    };
                    if leaders.offer(group, score) {
                        net.save_ema(&scratch.path().join(format!("{group}.bin")))
                            .map_err(anyhow::Error::msg)?;
                        group_panels[group] = Some(d);
                    }
                    if pass == end_pass
                        && let Some(best) = leaders.0[group]
                        && best.trial >= start_index
                    {
                        fs::copy(
                            scratch.path().join(format!("{group}.bin")),
                            resume::completed(scratch.path(), group, best.trial),
                        )?;
                    }
                    println!("{receipt}");
                    trials.push(receipt);
                }
            }
        }
    }
    let (group, leader) = leaders.selected().context("no completed trial")?;
    let selected = &trials[leader.trial];
    let selected_panel = group_panels[group]
        .as_ref()
        .context("missing selected outcome panel")?;
    fs::copy(scratch.path().join(format!("{group}.bin")), &ema)?;
    let digest = factual::digest(&ema)?;
    let mut comparison = Vec::new();
    if r.target == Target::Chain {
        for (j, winner) in leaders.0.iter().enumerate() {
            let trial = &trials[winner.context("missing completed decay trial")?.trial];
            let summaries = trial["dev"]["by_bag"]
                .as_object()
                .context("missing band scores")?;
            let mut bands = BTreeMap::new();
            for (bag, m) in summaries
                .iter()
                .map(|(b, m)| (b.as_str(), m))
                .chain(std::iter::once(("all", &trial["dev"]["pooled"])))
            {
                bands.insert(bag,json!({"played_rows":m["played_rows"],"played_brier":m["outcome_brier"],
                    "played_nll":m["outcome_nll"],"raw_chain_sd":chain_report["dev"][bag][j]["raw_chain"]["sd"]}));
            }
            comparison.push(json!({"decay":chain::DECAYS[j],"chosen":j==group,"lr":trial["lr"],"pass":trial["pass"],
                "outcome_anchor":trial["outcome_anchor"],"by_bag":bands}));
        }
    }
    let mut report = json!({"equal_band_batches":r.equal_band_batches,"shared_fit":r.shared_fit,"min_examples_s":min_rate,"schema":"searched-fit-v3","resumed_passes":resumed,"resumed_from":prior.map(|(stdout,grid)|json!({"stdout":stdout,"grid":grid})),"cohorts":cohorts,"logical_batch":256,"physical_batch":PHYSICAL_BATCH,"chain_decays":chain::DECAYS,"decay_comparison":comparison,"target":r.target,"wave":r.wave,"recipe_sha256":factual::digest(plan)?,
        "parent_sha256":r.parent_sha256,"fit_binary_sha256":factual::digest(&std::env::current_exe()?)?,
        "producer_binaries":binaries,"ema_sha256":digest,"train_games":train.iter().map(|g|g.seed).collect::<BTreeSet<_>>().len(),
        "train_roots":train.len(),"dev_games":dev_games,"dev_seeds":dev_seeds,"dev_sample_warning":dev_sample_warning,"gen0":gen0_dev,"gen0_sha256":r.teacher.as_ref().map(|_|paired_report::GEN0_SHA),"dev_roots":dev.len(),"precision_floor_se":PRECISION_FLOOR_SE,
        "teacher":r.teacher,"replay_window":r.replay_window,"turn_ledger":r.teacher.is_none().then(||json!({"train":stats[0].json(),"dev":stats[1].json()})),"chain_by_band":chain_report,
        "parent_played_by_seed_brier_sum_nll_sum_rows":parent.outcome_by_game,
        "paired_searched_error":paired_report::summary(&parent,reference.as_ref(),selected_panel,&r.parent_sha256,r.teacher.is_some())?,
        "selected_played_by_seed_brier_sum_nll_sum_rows":selected_panel.outcome_by_game,
        "parent":parent.json(),"trials":trials,"best_trial_index_by_decay":leaders.0.map(|s|s.map(|x|x.trial)),"selected":selected});
    if r.teacher.is_some() {
        let fields = report.as_object_mut().unwrap();
        for field in [
            "chain_decays",
            "decay_comparison",
            "chain_by_band",
            "turn_ledger",
            "best_trial_index_by_decay",
        ] {
            fields.remove(field);
        }
        fields.insert("schema".into(), json!("searched-reply-fit-v1"));
        fields.insert("best_trial_index".into(), json!(leader.trial));
    }
    fs::write(
        tmp.path().join("fit.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    fs::copy(plan, tmp.path().join("recipe.json"))?;
    drop(sampler);
    fs::rename(tmp.path(), output)?;
    scratch.disable_cleanup(false);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn arm(played: bool) -> Arm {
        let mut y = ReturnLabel::settled(60);
        // Distribution credit and teacher MP are intentionally different.
        y.searched = Some((0.4, 1.));
        Arm {
            inputs: vec![],
            searched: y,
            se: 0.04,
            worlds: 128,
            exact: None,
            settled: -19,
            played,
            chain: [0.; chain::N],
        }
    }
    #[test]
    fn equal_band_batches_preserve_outcomes_and_repeat_by_seed() {
        let groups: Vec<_>=[3,9,20,45,0].into_iter().enumerate()
            .map(|(i,bag)|Root{seed:i as u64,bag,arms:(0..(i+1)).map(|_|arm(true)).collect()}).collect();
        let sample=|groups:&[Root]|equal_band_order(groups,&mut StdRng::seed_from_u64(42)).unwrap();
        for (roots,expected) in [(&groups[..],[15,15,15,15,4]),(&groups[..4],[16,16,16,16,0])] {
            let order=sample(roots);
            assert_eq!(order,sample(roots));
            for chunk in order.chunks_exact(64) {
                let mut counts=[0;5];
                for &(i,j) in chunk {assert!(j<roots[i].arms.len());counts[i]+=1;}
                assert_eq!(counts,expected);
            }
        }
        assert!(equal_band_order(&groups[..3],&mut StdRng::seed_from_u64(1)).is_err());
    }
    #[test]
    fn proof_overrides_both_targets_on_every_exposure() {
        for (spread, mp) in [(140, 1.), (-140, 0.), (0, 0.5)] {
            let mut a = arm(true);
            a.exact = Some(spread);
            for anchor in ANCHORS {
                let y = label(&a, anchor, None);
                assert_eq!(y.searched, Some((mp, 1.)));
                assert_eq!(y.pmf, ReturnLabel::settled(spread).pmf);
            }
        }
    }
    #[test]
    fn played_empty_without_proof_uses_only_the_outcome_anchor() {
        let mut a = arm(true);
        a.worlds = 0;
        let y = label(&a, 0.02, None);
        assert_eq!(y.pmf, ReturnLabel::settled(-19).pmf);
        assert_eq!(y.searched, Some((0., 0.02)));
    }

}

/// Diagnostic: per-arm predictions of each checkpoint on the held-out roots.
fn dump_dev(plan: &Path, out: &Path, nets: &[PathBuf]) -> Result<()> {
    use std::io::Write;
    let r: Recipe = serde_json::from_slice(&fs::read(plan)?)?;
    let k = Kwg::from_bytes(&fs::read(&r.kwg)?).map_err(anyhow::Error::msg)?;
    let l = Klv::from_bytes(&fs::read(&r.klv)?).map_err(anyhow::Error::msg)?;
    let (_, dev, _, _, _) = load(&r, &k, &l, true)?;
    let batch: usize = std::env::var("CRAB_DUMP_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let mut preds = Vec::new();
    for path in nets {
        let start = Instant::now();
        let mut net = LeafCritic::load(path, Precision::F16).map_err(anyhow::Error::msg)?;
        net.swap_average().map_err(anyhow::Error::msg)?;
        let x: Vec<_> = dev.iter().flat_map(|g| g.arms.iter().map(|a| a.inputs[0].clone())).collect();
        let mut p = Vec::with_capacity(x.len());
        for chunk in x.chunks(batch) {
            if std::env::var_os("CRAB_SCORER_STOP_FILE").is_some_and(|f| Path::new(&f).exists()) {
                anyhow::bail!("stop file present");
            }
            p.extend(net.predict(chunk).map_err(anyhow::Error::msg)?.into_iter().map(|q| q.mp));
        }
        eprintln!("{} rows in {:.2}s for {}", p.len(), start.elapsed().as_secs_f64(), path.display());
        preds.push(p);
    }
    let mut f = std::io::BufWriter::new(fs::File::create(out)?);
    let mut i = 0;
    for (root, g) in dev.iter().enumerate() {
        for (j, a) in g.arms.iter().enumerate() {
            let p: Vec<f32> = preds.iter().map(|v| v[i]).collect();
            writeln!(f, "{}", json!({"root":root,"seed":g.seed,"bag":g.bag,"arm":j,"played":a.played,"worlds":a.worlds,
                "se":a.se,"exact":a.exact,"settled":a.settled,"searched":a.searched.searched.unwrap().0,"pred":p}))?;
            i += 1;
        }
    }
    Ok(())
}
