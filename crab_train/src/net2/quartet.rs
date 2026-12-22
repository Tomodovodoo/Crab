//! crab_train net2-quartet <NWL23.kwg> <NWL23.klv2> <init.crabnet> <out prefix>
//!     --train <CFC3 dir>... --validation <CFC3 dir>... --anchor <shard | shard dir>... [options]
//!
//! Fits a CRABNET2 net's policy logits, read as action values, to coupled
//! rollout returns. Each root has four candidate moves played out in the same
//! sampled worlds; the target of a move is its mean kept-leave-corrected
//! spread change over those worlds. Predictions and targets are centered
//! within the root before the squared error, so only differences between the
//! four moves are fitted. One logit is worth `--units` spread points.
//!
//! Every quartet step is followed by an anchor step on recorded decisions
//! that fits only the WDL head, to the game's actual result.
//!
//! The schedule is fixed in advance and the last epoch is kept, so the
//! validation roots, whose seeds and worlds training never sees, are a clean
//! test. The frozen starting net and score + leave are scored on the same
//! roots. The fitted net is always written, as <out>.crabnet with
//! <out>.report.json, and with the match head also <out>.reference.jsonl
//! (CPU logits of the first 256 validation roots, for net2-heldout), and
//! <out>.validation.jsonl: every validation root's targets and the frozen and
//! fitted nets' spread values and match logits, for seed-paired comparisons. The report also carries an offline diagnostic: whether,
//! on validation roots, mean regret beats the frozen net's by more than two
//! standard errors of the paired difference (clustered by game seed), centered
//! error is below both controls', and top-1 on held-out searched decisions
//! has not fallen by more than two standard errors. It describes the fit; it
//! does not decide whether the net is played in an arena.
//! --train and --validation also take a directory of published parts.
//!
//! --outcome-weight X (default 0) also fits the match head on a
//! searched-terminal corpus, read with net2::terminal. The target of a
//! candidate is the root mover's mean match points (win 1, draw 0.5, loss 0)
//! over the static continuations of its 16 worlds to the end of the game, and
//! the loss is the cross-entropy of the candidate's match logit against it,
//! which equals the mean cross-entropy over the single outcomes. The four
//! candidates share their worlds, so luck common to a world cancels in their
//! differences. --corpus-checkpoint SHA names the checkpoint the corpus was
//! selected with (default: the starting net's file) and --source DIR the warm
//! shards of the source games.
//!
//! The match head is reported two ways, kept apart: on validation roots
//! against the static rollout endings, and on real searched games, as the
//! played move against the game's actual result (validation roots whose
//! played move is a candidate, and held-out searched warm decisions), each
//! beside the state WDL head on the same decisions.
//! --dry-run reads and checks the roots and their endings, prints the match
//! loss of the starting net on the f64 reference, and stops before the GPU.
//! Options: --epochs N --batch N --lr X --units auto|X --anchor-weight X --outcome-weight X
//!          --corpus-checkpoint SHA --source DIR --seed N --workers N
use super::data::{Observer, Views};
use super::gpu::{Loss, Packed, Trainer};
use super::terminal;
use super::{Eval, evaluate, stream};
use crate::data::{Position, Split};
use crate::sha256;
use crab_arena::cf_leaf::Reader3;
use crab_core::klv::Klv;
use crab_core::movegen::Kwg;
use crab_core::warm;
use crab_inference::fixture::{self, Rng};
use crab_inference::net2::{self, Net};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Teacher id given to counterfactual roots; warm shards use 0 to 5.
pub(super) const ROOT: u8 = 255;

struct Root {
    seed: u64,
    /// Source game and ply; seeds repeat across recorded series.
    game: (String, u64),
    /// Corrected spread change of each candidate in each world, in points.
    worlds: Vec<[f64; 4]>,
    /// Raw score plus KLV2 leave value of each candidate.
    static_equity: [f64; 4],
    /// Mean match points of each candidate over its terminal worlds, when
    /// fitting the match head.
    points: Option<[f64; 4]>,
    /// The source game's played candidate, if one of the four, and the
    /// mover's actual match points in that searched game.
    source: Option<(Option<usize>, f64)>,
}

impl Root {
    fn mean(&self, worlds: &[[f64; 4]]) -> [f64; 4] {
        std::array::from_fn(|i| worlds.iter().map(|w| w[i]).sum::<f64>() / worlds.len() as f64)
    }

    fn target(&self) -> [f64; 4] {
        self.mean(&self.worlds)
    }
}

fn centered(x: [f64; 4]) -> [f64; 4] {
    let mean = x.iter().sum::<f64>() / 4.0;
    x.map(|v| v - mean)
}

/// Terminal targets and source outcomes by source game and ply.
type Endings = HashMap<(String, u64), ([f64; 4], Option<(Option<usize>, f64)>)>;

/// Reads complete CFC3 parts as four-row decisions for the root mover. With
/// `ended`, every root must have its terminal targets there.
fn load_roots(kwg: &Kwg, klv: &Klv, dirs: &[String], split: &str, hashes: (&str, &str), ended: Option<&Endings>) -> (Vec<Position>, Vec<Views>, Vec<Root>) {
    let (mut data, mut views, mut roots) = (Vec::new(), Vec::new(), Vec::new());
    for dir in dirs {
        let mut reader = Reader3::open(Path::new(dir), split).unwrap_or_else(|e| panic!("{dir}: {e}"));
        let h = &reader.manifest.header;
        assert!(h.kwg_sha256 == hashes.0 && h.klv_sha256 == hashes.1, "{dir}: built with another word graph or leave table");
        while let Some((record, moves)) = reader.next_with_moves(kwg).unwrap_or_else(|e| panic!("{dir}: {e}")) {
            let r = &record.horizon.root;
            let game = (r.game_id.clone(), u64::from(r.ply));
            let (points, source) = match ended {
                Some(ended) => {
                    let &(points, source) = ended.get(&game).unwrap_or_else(|| panic!("{dir}: {} ply {} has no terminal targets", game.0, game.1));
                    (Some(points), source)
                }
                None => (None, None),
            };
            let board: [u8; 225] = r.board.clone().try_into().expect("225 squares");
            let me = usize::from(r.seat);
            let mut unseen = [0u8; 27];
            for tile in fixture::unseen(&board, &r.rack) {
                unseen[usize::from(tile)] += 1;
            }
            let hidden: usize = unseen.iter().map(|&n| usize::from(n)).sum();
            let x = net2::private_features(&r.rack, &unseen, r.bag.into(), hidden - usize::from(r.bag), [r.scores[me], r.scores[1 - me]], r.scoreless, true);
            let leave = klv.packed_leave_values(&r.rack, 0, &moves).expect("candidates come from this rack");
            roots.push(Root {
                seed: r.game_seed,
                game,
                points,
                source,
                worlds: (0..r.worlds.len()).map(|w| std::array::from_fn(|i| f64::from(record.target(w, i, klv)))).collect(),
                static_equity: std::array::from_fn(|i| f64::from(moves[i].score) + f64::from(leave[i])),
            });
            data.push(Position {
                seed: r.game_seed,
                leg: r.game_id.rsplit_once("/game-").and_then(|(_, leg)| leg.parse().ok()).unwrap_or(0),
                ply: r.ply.into(),
                split: if split == "train" { Split::Train } else { Split::Validation },
                board,
                rack: r.rack,
                bag: r.bag.into(),
                moves: moves.into(),
                chosen: 0,
                klv: Vec::new(),
            });
            // The other seat has no view here; its heads carry no loss.
            let actor = Observer { x, rack: r.rack, spread: 0, heat: None };
            let nobody = Observer { x: [0.0; net2::F], rack: [0; 27], spread: 0, heat: None };
            views.push(Views { actor: 0, teacher: ROOT, policy: true, seats: [actor, nobody] });
        }
    }
    (data, views, roots)
}

/// How a rule that values the four candidates does on a set of roots.
#[derive(Clone)]
struct Quality {
    /// Root-mean-square centered error against the all-world mean, in points.
    rmse: f64,
    /// Per root: best candidate's target minus the chosen candidate's.
    regret: Vec<f64>,
    picked_best: f64,
}

impl Quality {
    fn of(roots: &[&Root], values: &[[f64; 4]]) -> Self {
        let (mut squared, mut best, mut regret) = (0.0, 0.0, Vec::new());
        for (root, v) in roots.iter().zip(values) {
            let target = root.target();
            let (e, t) = (centered(*v), centered(target));
            squared += (0..4).map(|i| (e[i] - t[i]).powi(2)).sum::<f64>() / 4.0;
            let pick = (0..4).fold(0, |b, i| if v[i] > v[b] { i } else { b });
            let top = target.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            regret.push(top - target[pick]);
            best += f64::from(u8::from(target[pick] == top));
        }
        let n = roots.len() as f64;
        Self { rmse: (squared / n).sqrt(), regret, picked_best: best / n }
    }

    fn mean_regret(&self) -> f64 {
        self.regret.iter().sum::<f64>() / self.regret.len() as f64
    }

    fn json(&self) -> serde_json::Value {
        json!({"centered_rmse_points": self.rmse, "mean_regret_points": self.mean_regret(), "picked_best": self.picked_best})
    }
}

impl std::fmt::Display for Quality {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "centered RMSE {:6.3}  mean regret {:6.3}  picked best {:5.1}%", self.rmse, self.mean_regret(), 100.0 * self.picked_best)
    }
}

pub(super) fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Cross-entropy of probability `p` of winning against match points `y`.
pub(super) fn cross_entropy(p: f64, y: f64) -> f64 {
    let p = p.clamp(1e-9, 1.0 - 1e-9);
    -y * p.ln() - (1.0 - y) * (1.0 - p).ln()
}

/// Expected match points from WDL logits.
pub(super) fn wdl_points(head: &[f32]) -> f64 {
    let top = head[..3].iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = head[..3].iter().map(|&x| f64::from(x - top).exp()).collect();
    (e[0] + 0.5 * e[1]) / (e[0] + e[1] + e[2])
}

/// Mean cross-entropy of four predicted match points per root against the rollout endings.
fn ending_loss(roots: &[&Root], predicted: &[[f64; 4]]) -> f64 {
    let sum: f64 = roots.iter().zip(predicted).map(|(r, p)| (0..4).map(|i| cross_entropy(p[i], r.points.unwrap()[i])).sum::<f64>() / 4.0).sum();
    sum / roots.len() as f64
}

/// Per root, the best candidate's match points minus those of the candidate `values` ranks first.
fn ending_regret(roots: &[&Root], values: &[[f64; 4]]) -> Vec<f64> {
    roots
        .iter()
        .zip(values)
        .map(|(r, v)| {
            let y = r.points.unwrap();
            let pick = (0..4).fold(0, |b, i| if v[i] > v[b] { i } else { b });
            y.iter().copied().fold(0.0, f64::max) - y[pick]
        })
        .collect()
}

pub(super) fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// Mean of paired differences a - b and its standard error with roots of
/// one game seed treated as one cluster.
pub(super) fn paired(a: &[f64], b: &[f64], seeds: &[u64]) -> (f64, f64) {
    let n = a.len() as f64;
    let mean = a.iter().zip(b).map(|(x, y)| x - y).sum::<f64>() / n;
    let mut clusters: HashMap<u64, f64> = HashMap::new();
    for ((x, y), seed) in a.iter().zip(b).zip(seeds) {
        *clusters.entry(*seed).or_default() += x - y - mean;
    }
    let g = clusters.len() as f64;
    assert!(g > 1.0, "need more than one validation seed");
    (mean, (g / (g - 1.0) * clusters.values().map(|s| s * s).sum::<f64>()).sqrt() / n)
}

/// The net's four values per root, in spread points.
fn values(trainer: &mut Trainer, ids: &[usize], units: f64) -> Vec<[f64; 4]> {
    trainer.outputs(ids).iter().map(|(logits, _)| std::array::from_fn(|i| units * f64::from(logits[i]))).collect()
}

pub fn run(args: &[String]) {
    let (mut epochs, mut batch, mut lr, mut units, mut anchor_weight, mut seed, mut workers) = (4usize, 32usize, 1e-4f32, None::<f64>, 0.5f32, 1u64, stream::affinity_processors());
    let (mut outcome_weight, mut dry_run, mut corpus_checkpoint, mut source) = (0.0f32, false, None::<String>, None::<String>);
    let (mut train_dirs, mut val_dirs, mut anchors, mut plain) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().unwrap_or_else(|| panic!("{name} needs a value")).clone();
        match a.as_str() {
            "--train" => train_dirs.push(value("--train")),
            "--validation" => val_dirs.push(value("--validation")),
            "--anchor" => anchors.push(value("--anchor")),
            "--epochs" => epochs = value("--epochs").parse().unwrap(),
            "--batch" => batch = value("--batch").parse().unwrap(),
            "--lr" => lr = value("--lr").parse().unwrap(),
            "--units" => units = Some(value("--units")).filter(|u| u != "auto").map(|u| u.parse().expect("--units takes auto or points per logit")),
            "--anchor-weight" => anchor_weight = value("--anchor-weight").parse().unwrap(),
            "--outcome-weight" => outcome_weight = value("--outcome-weight").parse().unwrap(),
            "--dry-run" => dry_run = true,
            "--corpus-checkpoint" => corpus_checkpoint = Some(value("--corpus-checkpoint")),
            "--source" => source = Some(value("--source")),
            "--seed" => seed = value("--seed").parse().unwrap(),
            "--workers" => workers = value("--workers").parse().unwrap(),
            _ => plain.push(a.clone()),
        }
    }
    let [kwg_path, klv_path, init_path, out] = &plain[..] else {
        panic!("usage: crab_train net2-quartet <kwg> <klv2> <init.crabnet> <out prefix> --train DIR... --validation DIR... --anchor SHARDS...");
    };
    assert!(!train_dirs.is_empty() && !val_dirs.is_empty() && !anchors.is_empty(), "need --train, --validation and --anchor");
    for suffix in [".crabnet", ".reference.jsonl", ".validation.jsonl", ".report.json"] {
        assert!(!Path::new(&format!("{out}{suffix}")).exists(), "output already exists: {out}{suffix}");
    }
    let started = Instant::now();
    let (train_dirs, val_dirs) = (terminal::parts(&train_dirs, "train"), terminal::parts(&val_dirs, "validation"));
    println!("{} train parts, {} validation parts", train_dirs.len(), val_dirs.len());
    let (graph, table) = (std::fs::read(kwg_path).expect("KWG"), std::fs::read(klv_path).expect("KLV2"));
    let (kwg, klv) = (Kwg::from_bytes(&graph).unwrap(), Klv::from_bytes(&table).unwrap());
    let frozen = Net::load(Path::new(init_path)).unwrap_or_else(|e| panic!("{e}"));
    let l = frozen.layout;
    let hashes = (sha256(&graph), sha256(&table));

    let fit_outcomes = outcome_weight > 0.0;
    let corpus = corpus_checkpoint.clone().unwrap_or_else(|| sha256(&std::fs::read(init_path).expect("starting net")));
    let load_terminal = |dirs: &[String], split: &str| -> Vec<terminal::MatchRoot> {
        if fit_outcomes { terminal::load(&kwg, dirs, split, [&hashes.0, &hashes.1, &corpus], source.as_deref().map(Path::new)) } else { Vec::new() }
    };
    let ending_map = |roots: &[terminal::MatchRoot]| -> Endings {
        roots.iter().map(|r| ((r.game.clone(), u64::from(r.ply)), (r.target(), r.source.as_ref().map(|s| (s.pick, s.points))))).collect()
    };
    // Validation match roots stay for the shared played-move evaluation.
    let val_terminal = load_terminal(&val_dirs, "validation");
    let train_ended = fit_outcomes.then(|| ending_map(&load_terminal(&train_dirs, "train")));
    let val_ended = fit_outcomes.then(|| ending_map(&val_terminal));
    let (mut data, mut views, mut roots) = load_roots(&kwg, &klv, &train_dirs, "train", (&hashes.0, &hashes.1), train_ended.as_ref());
    let train_roots = roots.len();
    let (val_data, val_views, val_roots) = load_roots(&kwg, &klv, &val_dirs, "validation", (&hashes.0, &hashes.1), val_ended.as_ref());
    data.extend(val_data);
    views.extend(val_views);
    roots.extend(val_roots);
    let quartets = roots.len();
    let train_seeds: HashSet<u64> = roots[..train_roots].iter().map(|r| r.seed).collect();
    let val_seeds: HashSet<u64> = roots[train_roots..].iter().map(|r| r.seed).collect();
    assert!(train_seeds.is_disjoint(&val_seeds), "a game seed has both training and validation roots");
    let mut seen = HashSet::new();
    assert!(roots.iter().all(|r| seen.insert(&r.game)), "a root appears twice");
    let world_counts: HashSet<usize> = roots.iter().map(|r| r.worlds.len()).collect();
    println!(
        "roots: {train_roots} train ({} seeds), {} validation ({} seeds), four candidates each, worlds per root {world_counts:?}",
        train_seeds.len(),
        quartets - train_roots,
        val_seeds.len()
    );

    if dry_run {
        // Inputs only, on the f64 reference; the GPU is not touched.
        let ended = roots.iter().filter(|r| r.points.is_some()).count();
        println!("{ended} of {quartets} roots have endings for all four candidates");
        let played: Vec<f64> = roots[train_roots..].iter().filter_map(|r| match r.source { Some((Some(_), y)) => Some(y), _ => None }).collect();
        if !played.is_empty() {
            println!("{} validation roots have their searched game's played move among the candidates; mover's mean actual match points {:.4}", played.len(), mean(&played));
        }
        let with: Vec<usize> = (0..train_roots).filter(|&i| roots[i].points.is_some()).take(64).collect();
        if let Some(&first) = with.first() {
            let all: Vec<f64> = roots[..train_roots].iter().filter_map(|r| r.points).flatten().collect();
            println!("first: {} ply {}: mean match points per candidate {:?}; training mean {:.4}", roots[first].game.0, roots[first].game.1, roots[first].points.unwrap(), mean(&all));
            let batch: Vec<(&Position, &Views)> = with.iter().map(|&i| (&data[i], &views[i])).collect();
            let targets: Vec<Vec<f64>> = with.iter().map(|&i| roots[i].points.unwrap().to_vec()).collect();
            let w: Vec<f64> = frozen.w.iter().map(|&x| f64::from(x)).collect();
            println!("match cross-entropy of the starting net on the first {} of them, f64 reference: {:.5}", with.len(), super::cpu::match_loss(&l, &w, &batch, &targets, 0.0));
        }
        return;
    }
    let mut packed = Packed::default();
    for (p, v) in data.iter().zip(&views) {
        packed.push(l.bins, p, v);
    }
    let shards = super::expand(&anchors);
    let loaded = stream::load(&kwg, &klv, &shards, l.bins, false, workers);
    let anchor_seeds = |split: Split| -> HashSet<u64> { loaded.data.iter().filter(|p| p.split == split).map(|p| p.seed).collect() };
    assert!(anchor_seeds(Split::Train).is_disjoint(&val_seeds), "anchor training games overlap validation roots");
    data.extend(loaded.data);
    views.extend(loaded.views);
    let packed = Arc::new(Packed::concat(vec![packed, loaded.packed]));
    let recorded: Vec<usize> = (quartets..data.len()).collect();
    let of = |split: Split, searched: bool| -> Vec<usize> {
        recorded.iter().copied().filter(|&i| data[i].split == split && (views[i].teacher != warm::KLV) == searched).collect()
    };
    let mut anchor_ids: Vec<usize> = recorded.iter().copied().filter(|&i| data[i].split == Split::Train).collect();
    let (held_searched, held_static) = (of(Split::Validation, true), of(Split::Validation, false));
    assert!(!anchor_ids.is_empty() && !held_searched.is_empty(), "anchors need training decisions and held-out searched ones");
    println!(
        "anchors: {} training decisions for the WDL head; held out: {} searched, {} static; loaded in {:.1}s",
        anchor_ids.len(),
        held_searched.len(),
        held_static.len(),
        started.elapsed().as_secs_f64()
    );

    let mut trainer = Trainer::new(l, &frozen.w, packed, batch, [0.0; 4]);
    let train_ids: Vec<usize> = (0..train_roots).collect();
    let val_ids: Vec<usize> = (train_roots..quartets).collect();
    let pick = |ids: &[usize]| -> Vec<&Root> { ids.iter().map(|&i| &roots[i]).collect() };
    // Points per logit: least-squares slope of centered training targets on
    // the frozen net's centered logits, unless given.
    let units = units.unwrap_or_else(|| {
        let (mut cross, mut squares) = (0.0, 0.0);
        for (root, v) in pick(&train_ids).iter().zip(values(&mut trainer, &train_ids, 1.0)) {
            let (x, y) = (centered(v), centered(root.target()));
            cross += (0..4).map(|i| x[i] * y[i]).sum::<f64>();
            squares += x.iter().map(|x| x * x).sum::<f64>();
        }
        cross / squares
    });
    assert!(units.is_finite() && units > 0.0, "need positive points per logit, found {units}");
    let points: Vec<[f32; 4]> = roots.iter().map(|r| r.points.unwrap_or([0.5; 4]).map(|y| y as f32)).collect();
    trainer.set_quartets(0, roots.iter().map(|r| r.target().map(|t| (t / units) as f32)).collect(), points);

    let sets = [("train", &train_ids), ("validation", &val_ids)];
    // Searched decisions first; the static group may be empty.
    let held: Vec<(&str, &Vec<usize>)> = [("searched", &held_searched), ("static", &held_static)].into_iter().filter(|g| !g.1.is_empty()).collect();
    let mut report = serde_json::Map::new();
    let mut show = |name: &str, q: [&Quality; 2]| {
        for ((set, _), q) in sets.iter().zip(q) {
            println!("  {name:<18} {set:<10} {q}");
        }
        report.insert(name.into(), json!({"train": q[0].json(), "validation": q[1].json()}));
    };
    let held_eval = |trainer: &mut Trainer| -> Vec<Eval> { held.iter().map(|(_, ids)| evaluate(trainer, &l, &data, &views, ids)).collect() };
    let show_held = |name: &str, evals: &[Eval]| {
        for ((kind, ids), e) in held.iter().zip(evals) {
            println!("  {name:<18} held-out {kind:<9} {:>5}  {e}", ids.len());
        }
    };

    // Split-world noise: how far two halves of a root's worlds disagree.
    let noise = |ids: &[usize]| -> f64 {
        let mut sum = 0.0;
        for root in pick(ids) {
            let n = root.worlds.len();
            let (a, b) = (centered(root.mean(&root.worlds[..n / 2])), centered(root.mean(&root.worlds[n / 2..])));
            let gap = (0..4).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>() / 4.0;
            sum += gap * (n / 2) as f64 * (n - n / 2) as f64 / (n * n) as f64;
        }
        (sum / ids.len() as f64).sqrt()
    };
    println!(
        "{units:.4} spread points per logit; estimated sampling noise of a root's all-world target: train {:.3}, validation {:.3} points",
        noise(&train_ids),
        noise(&val_ids)
    );
    // Match head against rollout endings on validation roots: its loss beside
    // the state WDL head's (one value for all four candidates) and the
    // training base rate, and the match points lost by taking its first
    // choice, the spread logits' and score + leave's.
    let base_rate = if fit_outcomes { mean(&roots[..train_roots].iter().flat_map(|r| r.points.unwrap()).collect::<Vec<_>>()) } else { 0.5 };
    let endings_of = |trainer: &mut Trainer| -> serde_json::Value {
        let on = pick(&val_ids);
        let matched: Vec<[f64; 4]> = trainer.match_outputs(&val_ids).iter().map(|x| std::array::from_fn(|i| f64::from(x[i]))).collect();
        let outputs = trainer.outputs(&val_ids);
        let state: Vec<[f64; 4]> = outputs.iter().map(|(_, heads)| [wdl_points(&heads[0]); 4]).collect();
        let spread: Vec<[f64; 4]> = outputs.iter().map(|(logits, _)| std::array::from_fn(|i| f64::from(logits[i]))).collect();
        let fixed: Vec<[f64; 4]> = on.iter().map(|r| r.static_equity).collect();
        let (by_match, by_spread, by_static) = (ending_regret(&on, &matched), ending_regret(&on, &spread), ending_regret(&on, &fixed));
        let seeds: Vec<u64> = on.iter().map(|r| r.seed).collect();
        let (saved, saved_se) = paired(&by_spread, &by_match, &seeds);
        let loss = [
            ending_loss(&on, &matched.iter().map(|x| x.map(sigmoid)).collect::<Vec<_>>()),
            ending_loss(&on, &state),
            ending_loss(&on, &vec![[base_rate; 4]; on.len()]),
        ];
        println!(
            "  rollout endings, {} validation roots: cross-entropy match head {:.4}, state WDL head {:.4}, base rate {:.4}; match points lost by first choice: match head {:.4}, spread logits {:.4}, score + leave {:.4}; match head saves {saved:.4} +/- {saved_se:.4} on spread logits",
            on.len(), loss[0], loss[1], loss[2], mean(&by_match), mean(&by_spread), mean(&by_static)
        );
        json!({"roots": on.len(), "cross_entropy": {"match_head": loss[0], "state_wdl_head": loss[1], "base_rate": loss[2]},
               "match_points_lost": {"match_head": mean(&by_match), "spread_logits": mean(&by_spread), "score_plus_leave": mean(&by_static)},
               "match_head_saves_on_spread_logits": {"mean": saved, "standard_error": saved_se}})
    };
    // Match head on the move actually played in held-out searched games,
    // against that game's real result, beside the state WDL head.
    let played_roots: Vec<usize> = val_ids.iter().copied().filter(|&i| matches!(roots[i].source, Some((Some(_), _)))).collect();
    let played_of = |trainer: &mut Trainer| -> serde_json::Value {
        let roots_json = if played_roots.is_empty() {
            serde_json::Value::Null
        } else {
            let matched = trainer.match_outputs(&played_roots);
            let outputs = trainer.outputs(&played_roots);
            let (mut by_match, mut by_state) = (0.0, 0.0);
            for (k, &i) in played_roots.iter().enumerate() {
                let Some((Some(played), y)) = roots[i].source else { unreachable!() };
                by_match += cross_entropy(sigmoid(f64::from(matched[k][played])), y);
                by_state += cross_entropy(wdl_points(&outputs[k].1[0]), y);
            }
            let n = played_roots.len() as f64;
            println!("  played moves against real results, {} validation roots whose played move is a candidate: cross-entropy match head {:.4}, state WDL head {:.4}", played_roots.len(), by_match / n, by_state / n);
            json!({"decisions": played_roots.len(), "cross_entropy": {"match_head": by_match / n, "state_wdl_head": by_state / n}})
        };
        // Every validation root's actually played row, candidate or not, on the CPU reference.
        let all_json = if source.is_some() {
            let net = Net { layout: l, w: trainer.weights() };
            let all = super::readout::source_all(&kwg, &net, &frozen, &val_terminal, workers);
            println!("  played row on every validation root (shared readout evaluation): {all}");
            all
        } else {
            serde_json::Value::Null
        };
        let matched = trainer.match_outputs(&held_searched);
        let outputs = trainer.outputs(&held_searched);
        let (mut by_match, mut by_state) = (0.0, 0.0);
        for (k, &id) in held_searched.iter().enumerate() {
            let actor = views[id].actor;
            let y = [1.0, 0.5, 0.0][views[id].seats[actor].wdl()];
            by_match += cross_entropy(sigmoid(f64::from(matched[k][data[id].chosen])), y);
            by_state += cross_entropy(wdl_points(&outputs[k].1[actor]), y);
        }
        let n = held_searched.len() as f64;
        println!("  played moves against real results, {} held-out searched decisions: cross-entropy match head {:.4}, state WDL head {:.4}", held_searched.len(), by_match / n, by_state / n);
        json!({"validation_roots": roots_json, "every_validation_root": all_json, "held_out_searched": {"decisions": held_searched.len(), "cross_entropy": {"match_head": by_match / n, "state_wdl_head": by_state / n}}})
    };
    let quality = |trainer: &mut Trainer| -> [Quality; 2] { sets.map(|(_, ids)| Quality::of(&pick(ids), &values(trainer, ids, units))) };
    let control: [Quality; 2] = sets.map(|(_, ids)| Quality::of(&pick(ids), &pick(ids).iter().map(|r| r.static_equity).collect::<Vec<_>>()));
    let before = quality(&mut trainer);
    let before_held = held_eval(&mut trainer);
    println!("before fitting ({}):", trainer.name());
    show("frozen net", [&before[0], &before[1]]);
    show("score + KLV2 leave", [&control[0], &control[1]]);
    show_held("frozen net", &before_held);
    // Per validation root: spread values in points and match logits of the four candidates.
    let per_root = |trainer: &mut Trainer| -> Vec<([f64; 4], [f32; 4])> {
        let spread = values(trainer, &val_ids, units);
        let matched = trainer.match_outputs(&val_ids);
        spread.into_iter().zip(matched).map(|(s, m)| (s, std::array::from_fn(|i| m[i]))).collect()
    };
    let frozen_rows = per_root(&mut trainer);
    let outcome_before = fit_outcomes.then(|| json!({"rollout_endings": endings_of(&mut trainer), "played_moves": played_of(&mut trainer)}));

    let mut rng = Rng::new(seed ^ 0x5eed);
    let mut shuffle = |ids: &mut Vec<usize>| {
        for i in (1..ids.len()).rev() {
            ids.swap(i, rng.below(i + 1));
        }
    };
    shuffle(&mut anchor_ids);
    let mut anchor_at = 0;
    let fit_start = Instant::now();
    let mut epoch_json = Vec::new();
    for epoch in 1..=epochs {
        let mut order = train_ids.clone();
        shuffle(&mut order);
        let (mut quartet_loss, mut outcome_loss, mut wdl_loss, mut steps) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        for ids in order.chunks(batch) {
            quartet_loss += f64::from(trainer.step_on(ids, None, lr, 0.0, Loss::Quartet { spread: 1.0, outcome: outcome_weight })[0]);
            if fit_outcomes {
                outcome_loss += f64::from(trainer.outcome_loss(ids.len()));
            }
            if anchor_at + batch > anchor_ids.len() {
                anchor_at = 0;
            }
            let anchor = &anchor_ids[anchor_at..anchor_at + batch.min(anchor_ids.len())];
            anchor_at += batch;
            wdl_loss += f64::from(trainer.step_on(anchor, None, lr, 0.0, Loss::Heads([0.0, anchor_weight, 0.0, 0.0]))[1]);
            steps += 1;
        }
        let q = quality(&mut trainer);
        println!(
            "epoch {epoch:>2}  fit centered loss {:.4} (squared logits), match cross-entropy {:.4}, anchor wdl {:.4}  validation {}  [{:.0}s]",
            quartet_loss / steps as f64,
            outcome_loss / steps as f64,
            wdl_loss / steps as f64,
            q[1],
            fit_start.elapsed().as_secs_f64()
        );
        assert!(q[1].rmse.is_finite(), "fitting diverged");
        epoch_json.push(json!({"epoch": epoch, "validation": q[1].json(), "anchor_wdl_loss": wdl_loss / steps as f64, "fit_match_cross_entropy": outcome_loss / steps as f64}));
    }
    let fit_seconds = fit_start.elapsed().as_secs_f64();
    let after = quality(&mut trainer);
    let after_held = held_eval(&mut trainer);
    println!("after {epochs} epochs, last epoch kept:");
    show("fitted net", [&after[0], &after[1]]);
    show_held("fitted net", &after_held);
    let fitted_rows = per_root(&mut trainer);
    let outcome_after = fit_outcomes.then(|| json!({"rollout_endings": endings_of(&mut trainer), "played_moves": played_of(&mut trainer)}));

    // The offline diagnostic in the module comment, on validation roots only.
    let seeds: Vec<u64> = val_ids.iter().map(|&i| roots[i].seed).collect();
    let (gain, gain_se) = paired(&before[1].regret, &after[1].regret, &seeds);
    let (versus_static, static_se) = paired(&control[1].regret, &after[1].regret, &seeds);
    let (p, n) = (before_held[0].policy.top1, held_searched.len() as f64);
    let top1_drop = p - after_held[0].policy.top1;
    let top1_se = (p * (1.0 - p) / n).sqrt();
    let clear = gain > 2.0 * gain_se && after[1].rmse < before[1].rmse && after[1].rmse < control[1].rmse && top1_drop <= 2.0 * top1_se;
    println!(
        "validation regret saved against the frozen net: {gain:.3} +/- {gain_se:.3} points per root; against score + leave: {versus_static:.3} +/- {static_se:.3}; held-out searched top-1 change {:+.1} points (standard error {:.1})",
        -100.0 * top1_drop,
        100.0 * top1_se
    );
    println!("offline diagnostic, not an arena decision: improvement over the frozen net is {}", if clear { "clear" } else { "not clear" });

    let write = |suffix: &str, bytes: &[u8]| {
        let path = format!("{out}{suffix}");
        let dir = Path::new(&path).parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let mut file = tempfile::NamedTempFile::new_in(dir).unwrap_or_else(|e| panic!("{path}: {e}"));
        file.write_all(bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
        file.persist_noclobber(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        println!("wrote {path}  sha256 {}", sha256(bytes));
    };
    let fitted = Net { layout: l, w: trainer.weights() };
    let bytes = fitted.to_bytes();
    write(".crabnet", &bytes);
    if !val_terminal.is_empty() {
        // For crab_inference net2-heldout, as net2-readout writes it.
        write(".reference.jsonl", super::readout::reference(&kwg, &fitted, &val_terminal).as_bytes());
    }
    let held_json = |evals: &[Eval]| -> serde_json::Map<String, serde_json::Value> { held.iter().zip(evals).map(|((kind, _), e)| (kind.to_string(), e.json())).collect() };
    let summary = json!({
        "offline_improvement_clear": clear,
        "checkpoint_sha256": sha256(&bytes),
        "frozen_sha256": sha256(&frozen.to_bytes()),
        "train_dirs": train_dirs, "validation_dirs": val_dirs, "anchors": anchors,
        "roots": {"train": train_roots, "validation": quartets - train_roots},
        "points_per_logit": units,
        "sampling_noise_points": {"train": noise(&train_ids), "validation": noise(&val_ids)},
        "epochs": epochs, "batch": batch, "lr": lr, "anchor_weight": anchor_weight, "outcome_weight": outcome_weight, "corpus_checkpoint": corpus_checkpoint, "source": source, "seed": seed,
        "match_head": {"training_base_rate": base_rate, "frozen": outcome_before, "fitted": outcome_after},
        "fit_seconds": fit_seconds, "total_seconds": started.elapsed().as_secs_f64(),
        "validation_regret_saved_vs_frozen": {"mean": gain, "standard_error": gain_se},
        "validation_regret_saved_vs_static": {"mean": versus_static, "standard_error": static_se},
        "held_out": {"frozen": held_json(&before_held), "fitted": held_json(&after_held)},
        "per_epoch": epoch_json,
        "quality": report,
    });
    // Every validation root's predictions and targets, for seed-paired comparisons between fits.
    let mut lines = String::new();
    for (k, &i) in val_ids.iter().enumerate() {
        let r = &roots[i];
        let line = json!({
            "game": r.game.0, "ply": r.game.1, "seed": r.seed,
            "spread_target": r.target(), "match_target": r.points, "score_plus_leave": r.static_equity,
            "source": r.source.map(|(pick, points)| json!({"pick": pick, "points": points})),
            "frozen": {"spread": frozen_rows[k].0, "match_logit": frozen_rows[k].1},
            "fitted": {"spread": fitted_rows[k].0, "match_logit": fitted_rows[k].1},
        });
        lines += &line.to_string();
        lines.push('\n');
    }
    write(".validation.jsonl", lines.as_bytes());
    write(".report.json", serde_json::to_string_pretty(&summary).unwrap().as_bytes());
}
