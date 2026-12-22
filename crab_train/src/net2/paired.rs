//! crab_train net2-paired <NWL23.kwg> <NWL23.klv2> <init.crabnet> <out prefix>
//!     --corpus <CFC3 dir> --pairs <sidecar dir> --source <warm dir> --anchor <shard | shard dir>... [options]
//!
//! Fits the match head on searched pairs. For each root of the
//! searched-terminal corpus, the pair sidecar records two continuations of
//! the real searched game, played on by the same searched checkpoint players
//! to the end: the move the game actually played (the baseline, any legal
//! row) and one challenger from the root's recorded quartet. Each gives the
//! root mover's match points, 1 win, 0.5 tie, 0 loss. One observation per
//! root, no world dimension.
//!
//! Each pair is a two-row decision: baseline, then challenger. The loss is
//! the mean cross-entropy of each row's match logit against its points, which
//! keeps absolute calibration, plus `--difference-weight` times the
//! cross-entropy of sigmoid(challenger logit - baseline logit) against
//! (challenger points - baseline points + 1) / 2. Ties count as 0.5 in both.
//! The inputs are the root mover's public board and private state only.
//! Every pair step is followed by an anchor step on recorded decisions that
//! fits only the WDL head, to the game's actual result.
//!
//! Validation pairs (the corpus's validation parts) are reported once before
//! and once after the fit. For each rule (match head, spread logits, score +
//! KLV2 leave), "take the challenger when the rule values it higher" gains the
//! challenger's minus the baseline's points where it switches. The gain is
//! reported on the searched continuations and, on roots whose baseline is one
//! of the quartet, on the static 16-world terminal targets, kept apart.
//! Calibration is the cross-entropy of each row's match head against its
//! searched points, beside the state WDL head. Intervals cluster by game seed.
//!
//! The deployable decision, fixed before validation: keep the searched
//! winner (the baseline) unless the match head strictly prefers the corpus
//! checkpoint's highest-logit quartet row other than it (its policy leader or
//! runner-up). Its gain is estimated over every validation root as
//! (challenger points - baseline points) / challenger probability where the
//! recorded challenger is that row and the head prefers it, zero otherwise,
//! divided by all roots. Recorded quartet logits order the rows; equal logits
//! fall to the lower action in canonical order, as the arena shortlist does. The implementable variant switches only
//! with at least two tiles in the bag, where the arena actor uses this
//! search; roots below contribute zero, on the same all-roots denominator.
//!
//! Writes <out>.crabnet, <out>.validation.jsonl (every validation pair's
//! targets and frozen and fitted values) and <out>.report.json, refusing to
//! overwrite. --dry-run reads and checks every pair and stops before the GPU.
//! Options: --epochs N --batch N --lr X --outcome-weight X --difference-weight X --anchor-weight X
//!          --corpus-checkpoint SHA --seed N --workers N
use super::data::{Observer, Views};
use super::gpu::{Loss, Packed, Trainer};
use super::quartet::{ROOT, cross_entropy, mean, paired, sigmoid, wdl_points};
use super::{stream, terminal};
use crate::data::{Position, Split};
use crate::sha256;
use crab_core::klv::Klv;
use crab_core::movegen::{Kwg, generate};
use crab_inference::fixture::Rng;
use crab_inference::net2::{self, Net};
use serde_json::json;
use std::collections::HashSet;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

struct Pair {
    seed: u64,
    game: String,
    ply: u32,
    /// Searched match points of the baseline and the challenger.
    points: [f64; 2],
    /// Raw score plus KLV2 leave of both.
    static_equity: [f64; 2],
    /// Static 16-world terminal targets of both, when the baseline is one of the quartet.
    static_points: Option<[f64; 2]>,
    /// Probability the challenger was drawn, given the quartet and the played move.
    probability: f64,
    /// Whether the challenger is the corpus checkpoint's highest-logit quartet row other than the baseline.
    alternative: bool,
    /// Whether that row's recorded logit ties another eligible row's.
    tied: bool,
    /// Tiles in the bag at the root.
    bag: usize,
}

/// Pairs of every corpus part of `split` that has a sidecar, as two-row decisions.
#[allow(clippy::too_many_arguments)]
fn load(kwg: &Kwg, klv: &Klv, corpus: &str, pairs: &Path, split: &str, hashes: [&str; 3], source: &Path) -> (Vec<Position>, Vec<Views>, Vec<Pair>, Vec<String>) {
    let parts: Vec<String> = terminal::parts(&[corpus.to_string()], split)
        .into_iter()
        .filter(|part| pairs.join(Path::new(part).with_extension("jsonl").file_name().unwrap()).exists())
        .collect();
    let (mut data, mut views, mut out) = (Vec::new(), Vec::new(), Vec::new());
    for part in &parts {
        let sidecar = pairs.join(Path::new(part).with_extension("jsonl").file_name().unwrap());
        let text = std::fs::read_to_string(&sidecar).unwrap_or_else(|e| panic!("{}: {e}", sidecar.display()));
        let lines: Vec<serde_json::Value> = text.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{}: {e}", sidecar.display()))).collect();
        let roots = terminal::load(kwg, std::slice::from_ref(part), split, hashes, Some(source));
        assert_eq!(lines.len(), roots.len(), "{}: one pair per root", sidecar.display());
        for (v, root) in lines.iter().zip(&roots) {
            let at = |k: &str| v.get(k).unwrap_or_else(|| panic!("{}: no {k}", sidecar.display()));
            let int = |k: &str| at(k).as_u64().unwrap_or_else(|| panic!("{}: {k}", sidecar.display())) as usize;
            let float = |k: &str| at(k).as_f64().unwrap_or_else(|| panic!("{}: {k}", sidecar.display()));
            let here = format!("{} {} ply {}", sidecar.display(), root.game, root.ply);
            assert!(at("game").as_str() == Some(root.game.as_str()) && int("ply") == root.ply as usize && at("split").as_str() == Some(split), "{here}: sidecar out of order");
            let legal = generate(kwg, &root.board, &[root.rack], root.bag);
            let (b, c, pick) = (int("baseline_row"), int("challenger_row"), int("challenger_pick"));
            let source = root.source.as_ref().unwrap_or_else(|| panic!("{here}: no searched source"));
            assert!(legal[b].action == source.action, "{here}: baseline is not the played move");
            assert!(pick < 4 && root.rows[pick] as usize == c && legal[c].action == root.moves[pick].action && c != b, "{here}: challenger is not its quartet pick");
            let points = [float("baseline_points"), float("challenger_points")];
            assert!(points.iter().all(|y| [0.0, 0.5, 1.0].contains(y)) && points[0] == source.points, "{here}: baseline points are not the game's result");
            // The predeclared alternative: highest recorded logit among the
            // quartet rows other than the played move, canonical action order on ties.
            let eligible: Vec<usize> = (0..4).filter(|&i| root.moves[i].action != legal[b].action).collect();
            assert!(eligible.contains(&pick) && eligible.len() == int("eligible_challengers"), "{here}: eligible challengers");
            let best = eligible.iter().copied().fold(eligible[0], |a, i| match root.logits[i].total_cmp(&root.logits[a]) {
                std::cmp::Ordering::Greater => i,
                std::cmp::Ordering::Equal if root.moves[i].action < root.moves[a].action => i,
                _ => a,
            });
            let tied = eligible.iter().any(|&i| i != best && root.logits[i] == root.logits[best]);
            let probability = float("challenger_probability");
            assert!((probability - 1.0 / eligible.len() as f64).abs() < 1e-12, "{here}: challenger probability");
            let moves = vec![legal[b].clone(), legal[c].clone()];
            let leave = klv.packed_leave_values(&root.rack, 0, &moves).expect("moves come from this rack");
            let target = root.target();
            out.push(Pair {
                seed: root.seed,
                game: root.game.clone(),
                ply: root.ply,
                points,
                static_equity: std::array::from_fn(|i| f64::from(moves[i].score) + f64::from(leave[i])),
                static_points: source.pick.map(|bp| [target[bp], target[pick]]),
                probability,
                alternative: pick == best,
                tied,
                bag: root.bag,
            });
            data.push(Position {
                seed: root.seed,
                leg: root.game.rsplit_once("/game-").and_then(|(_, leg)| leg.parse().ok()).unwrap_or(0),
                ply: root.ply.into(),
                split: if split == "train" { Split::Train } else { Split::Validation },
                board: root.board,
                rack: root.rack,
                bag: root.bag,
                moves,
                chosen: 0,
                klv: Vec::new(),
            });
            let actor = Observer { x: root.x, rack: root.rack, spread: 0, heat: None };
            let nobody = Observer { x: [0.0; net2::F], rack: [0; 27], spread: 0, heat: None };
            views.push(Views { actor: 0, teacher: ROOT, policy: true, seats: [actor, nobody] });
        }
    }
    (data, views, out, parts)
}

/// Per pair: the challenger's minus the baseline's points where `values` takes the challenger.
fn gains(pairs: &[&Pair], values: &[[f64; 2]], points: impl Fn(&Pair) -> [f64; 2]) -> Vec<f64> {
    pairs.iter().zip(values).map(|(p, v)| if v[1] > v[0] { points(p)[1] - points(p)[0] } else { 0.0 }).collect()
}

pub fn run(args: &[String]) {
    let (mut epochs, mut batch, mut lr, mut seed, mut workers) = (4usize, 32usize, 1e-4f32, 1u64, stream::affinity_processors());
    let (mut outcome_weight, mut difference_weight, mut anchor_weight, mut dry_run) = (1.0f32, 1.0f32, 0.5f32, false);
    let (mut corpus, mut pairs, mut source, mut corpus_checkpoint, mut anchors, mut plain) = (None, None, None, None::<String>, Vec::new(), Vec::new());
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().unwrap_or_else(|| panic!("{name} needs a value")).clone();
        match a.as_str() {
            "--corpus" => corpus = Some(value("--corpus")),
            "--pairs" => pairs = Some(value("--pairs")),
            "--source" => source = Some(value("--source")),
            "--anchor" => anchors.push(value("--anchor")),
            "--corpus-checkpoint" => corpus_checkpoint = Some(value("--corpus-checkpoint")),
            "--epochs" => epochs = value("--epochs").parse().unwrap(),
            "--batch" => batch = value("--batch").parse().unwrap(),
            "--lr" => lr = value("--lr").parse().unwrap(),
            "--outcome-weight" => outcome_weight = value("--outcome-weight").parse().unwrap(),
            "--difference-weight" => difference_weight = value("--difference-weight").parse().unwrap(),
            "--anchor-weight" => anchor_weight = value("--anchor-weight").parse().unwrap(),
            "--seed" => seed = value("--seed").parse().unwrap(),
            "--workers" => workers = value("--workers").parse().unwrap(),
            "--dry-run" => dry_run = true,
            _ => plain.push(a.clone()),
        }
    }
    let [kwg_path, klv_path, init_path, out] = &plain[..] else {
        panic!("usage: crab_train net2-paired <kwg> <klv2> <init.crabnet> <out prefix> --corpus DIR --pairs DIR --source DIR --anchor SHARDS...");
    };
    let (Some(corpus), Some(pairs), Some(source)) = (corpus, pairs, source) else { panic!("need --corpus, --pairs and --source") };
    assert!(!anchors.is_empty() || dry_run, "need --anchor");
    for suffix in [".crabnet", ".validation.jsonl", ".report.json"] {
        assert!(!Path::new(&format!("{out}{suffix}")).exists(), "output already exists: {out}{suffix}");
    }
    let started = Instant::now();
    let (graph, table) = (std::fs::read(kwg_path).expect("KWG"), std::fs::read(klv_path).expect("KLV2"));
    let (kwg, klv) = (Kwg::from_bytes(&graph).unwrap(), Klv::from_bytes(&table).unwrap());
    let init_bytes = std::fs::read(init_path).expect("starting net");
    let frozen = Net::from_bytes(&init_bytes).unwrap_or_else(|e| panic!("{init_path}: {e}"));
    let l = frozen.layout;
    let hashes = (sha256(&graph), sha256(&table), corpus_checkpoint.clone().unwrap_or_else(|| sha256(&init_bytes)));
    let hashes = [hashes.0.as_str(), hashes.1.as_str(), hashes.2.as_str()];
    let (pairs_dir, source_dir) = (Path::new(&pairs), Path::new(&source));
    let (mut data, mut views, mut all, train_parts) = load(&kwg, &klv, &corpus, pairs_dir, "train", hashes, source_dir);
    let train_pairs = all.len();
    let (val_data, val_views, val_pairs, val_parts) = load(&kwg, &klv, &corpus, pairs_dir, "validation", hashes, source_dir);
    data.extend(val_data);
    views.extend(val_views);
    all.extend(val_pairs);
    let n_pairs = all.len();
    let seeds = |r: std::ops::Range<usize>| -> HashSet<u64> { all[r].iter().map(|p| p.seed).collect() };
    let (train_seeds, val_seeds) = (seeds(0..train_pairs), seeds(train_pairs..n_pairs));
    assert!(train_seeds.is_disjoint(&val_seeds), "a game seed has both training and validation pairs");
    let mut seen = HashSet::new();
    assert!(all.iter().all(|p| seen.insert((p.game.clone(), p.ply))), "a root appears twice");
    let rate = |r: std::ops::Range<usize>, i: usize| mean(&all[r].iter().map(|p| p.points[i]).collect::<Vec<_>>());
    println!(
        "pairs: {train_pairs} train in {} parts ({} seeds), {} validation in {} parts ({} seeds); train match points baseline {:.4}, challenger {:.4}; loaded in {:.1}s",
        train_parts.len(),
        train_seeds.len(),
        n_pairs - train_pairs,
        val_parts.len(),
        val_seeds.len(),
        rate(0..train_pairs, 0),
        rate(0..train_pairs, 1),
        started.elapsed().as_secs_f64()
    );
    let targets: Vec<Vec<f64>> = all.iter().map(|p| p.points.to_vec()).collect();
    let alternatives = all[train_pairs..].iter().filter(|p| p.alternative).count();
    println!(
        "validation: the challenger is the checkpoint's best other quartet row on {alternatives} of {} roots ({} with tied logits)",
        n_pairs - train_pairs,
        all[train_pairs..].iter().filter(|p| p.alternative && p.tied).count()
    );
    if dry_run {
        let take: Vec<usize> = (0..train_pairs.min(64)).collect();
        let batch: Vec<(&Position, &Views)> = take.iter().map(|&i| (&data[i], &views[i])).collect();
        let w: Vec<f64> = frozen.w.iter().map(|&x| f64::from(x)).collect();
        let loss = super::cpu::match_loss(&l, &w, &batch, &targets[..take.len()], f64::from(difference_weight));
        println!("row cross-entropy + {difference_weight} x pair-difference cross-entropy of the starting net on the first {} train pairs, f64 reference: {loss:.5}", take.len());
        return;
    }
    assert!(train_pairs > 0 && n_pairs > train_pairs, "need train and validation pairs");

    let mut packed = Packed::default();
    for (p, v) in data.iter().zip(&views) {
        packed.push(l.bins, p, v);
    }
    let shards = super::expand(&anchors);
    let loaded = stream::load(&kwg, &klv, &shards, l.bins, false, workers);
    let anchor_train: HashSet<u64> = loaded.data.iter().filter(|p| p.split == Split::Train).map(|p| p.seed).collect();
    assert!(anchor_train.is_disjoint(&val_seeds), "anchor training games overlap validation pairs");
    let first_anchor = data.len();
    data.extend(loaded.data);
    views.extend(loaded.views);
    let packed = Arc::new(Packed::concat(vec![packed, loaded.packed]));
    let mut anchor_ids: Vec<usize> = (first_anchor..data.len()).filter(|&i| data[i].split == Split::Train).collect();
    assert!(!anchor_ids.is_empty(), "anchors need training decisions");

    let mut trainer = Trainer::new(l, &frozen.w, packed, batch, [0.0; 4]);
    trainer.set_outcomes(0, all.iter().map(|p| [p.points[0] as f32, p.points[1] as f32, 0.0, 0.0]).collect());
    let train_ids: Vec<usize> = (0..train_pairs).collect();
    let val_ids: Vec<usize> = (train_pairs..n_pairs).collect();
    let val: Vec<&Pair> = val_ids.iter().map(|&i| &all[i]).collect();
    let val_seed_list: Vec<u64> = val.iter().map(|p| p.seed).collect();
    let with_static: Vec<usize> = (0..val.len()).filter(|&k| val[k].static_points.is_some()).collect();

    // Per validation pair: match logits, spread logits, state WDL points.
    let outputs = |trainer: &mut Trainer| -> Vec<([f64; 2], [f64; 2], f64)> {
        let matched = trainer.match_outputs(&val_ids);
        let heads = trainer.outputs(&val_ids);
        matched
            .iter()
            .zip(heads)
            .map(|(m, (logits, seats))| ([f64::from(m[0]), f64::from(m[1])], [f64::from(logits[0]), f64::from(logits[1])], wdl_points(&seats[0])))
            .collect()
    };
    let fixed: Vec<[f64; 2]> = val.iter().map(|p| p.static_equity).collect();
    let evaluate = |name: &str, rows: &[([f64; 2], [f64; 2], f64)]| -> serde_json::Value {
        let matched: Vec<[f64; 2]> = rows.iter().map(|r| r.0).collect();
        let spread: Vec<[f64; 2]> = rows.iter().map(|r| r.1).collect();
        let zero = vec![0.0; val.len()];
        let mut rules = serde_json::Map::new();
        println!("  {name}: {} validation pairs, {} seeds", val.len(), val_seeds.len());
        for (rule, values) in [("match head", &matched), ("spread logits", &spread), ("score + KLV2 leave", &fixed)] {
            let searched = gains(&val, values, |p| p.points);
            let (g, se) = paired(&searched, &zero, &val_seed_list);
            let switched = values.iter().filter(|v| v[1] > v[0]).count();
            let sub: Vec<&Pair> = with_static.iter().map(|&k| val[k]).collect();
            let sub_values: Vec<[f64; 2]> = with_static.iter().map(|&k| values[k]).collect();
            let sub_seeds: Vec<u64> = sub.iter().map(|p| p.seed).collect();
            let fixed_gain = gains(&sub, &sub_values, |p| p.static_points.unwrap());
            let (sg, sse) = if sub.len() > 1 { paired(&fixed_gain, &vec![0.0; sub.len()], &sub_seeds) } else { (f64::NAN, f64::NAN) };
            println!(
                "    {rule:<18} takes the challenger on {switched:>5}: gain on searched continuations {g:+.4} +/- {se:.4} match points per pair; on static 16-world targets ({} pairs) {sg:+.4} +/- {sse:.4}",
                sub.len()
            );
            rules.insert(rule.into(), json!({"challenger_taken": switched, "searched_gain": {"mean": g, "standard_error": se}, "static_gain": {"pairs": sub.len(), "mean": sg, "standard_error": sse}}));
        }
        // The predeclared decision, by inverse probability over every root.
        let contribution: Vec<f64> = (0..val.len())
            .map(|k| if val[k].alternative && matched[k][1] > matched[k][0] { (val[k].points[1] - val[k].points[0]) / val[k].probability } else { 0.0 })
            .collect();
        let (dg, dse) = paired(&contribution, &zero, &val_seed_list);
        let matches = val.iter().filter(|p| p.alternative).count();
        let switches = (0..val.len()).filter(|&k| val[k].alternative && matched[k][1] > matched[k][0]).count();
        let ties = val.iter().filter(|p| p.alternative && p.tied).count();
        println!(
            "    predeclared decision (searched winner unless the head strictly prefers the checkpoint's best other quartet row): gain {dg:+.4} +/- {dse:.4} match points per root over {} roots; challenger is that row on {matches}, head switches on {switches}; tied logits on {ties}",
            val.len()
        );
        let live: Vec<f64> = (0..val.len()).map(|k| if val[k].bag >= 2 { contribution[k] } else { 0.0 }).collect();
        let (lg, lse) = paired(&live, &zero, &val_seed_list);
        let eligible = val.iter().filter(|p| p.bag >= 2).count();
        let live_matches = val.iter().filter(|p| p.bag >= 2 && p.alternative).count();
        let live_switches = (0..val.len()).filter(|&k| val[k].bag >= 2 && val[k].alternative && matched[k][1] > matched[k][0]).count();
        println!(
            "    implementable (switches only with at least two tiles in the bag): gain {lg:+.4} +/- {lse:.4} over all {} roots; {eligible} eligible, challenger is that row on {live_matches}, head switches on {live_switches}",
            val.len()
        );
        // Calibration on the searched continuations.
        let ce = |p: &dyn Fn(usize, usize) -> f64| -> Vec<f64> { (0..val.len()).map(|k| (0..2).map(|i| cross_entropy(p(k, i), val[k].points[i])).sum::<f64>() / 2.0).collect() };
        let by_head = ce(&|k, i| sigmoid(matched[k][i]));
        let by_state = ce(&|k, _| rows[k].2);
        let (d, d_se) = paired(&by_head, &by_state, &val_seed_list);
        let difference: Vec<f64> = (0..val.len()).map(|k| cross_entropy(sigmoid(matched[k][1] - matched[k][0]), (val[k].points[1] - val[k].points[0] + 1.0) / 2.0)).collect();
        println!(
            "    calibration: row cross-entropy match head {:.4}, state WDL head {:.4} (head minus WDL {d:+.4} +/- {d_se:.4}); pair-difference cross-entropy {:.4}",
            mean(&by_head),
            mean(&by_state),
            mean(&difference)
        );
        json!({"rules": rules,
               "predeclared_decision": {"gain": {"mean": dg, "standard_error": dse}, "roots": val.len(), "challenger_is_alternative": matches, "switches": switches, "tied_alternatives": ties,
                   "bag_at_least_two": {"gain": {"mean": lg, "standard_error": lse}, "eligible_roots": eligible, "challenger_is_alternative": live_matches, "switches": live_switches}},
               "row_cross_entropy": {"match_head": mean(&by_head), "state_wdl_head": mean(&by_state), "head_minus_wdl": {"mean": d, "standard_error": d_se}},
               "pair_difference_cross_entropy": mean(&difference)})
    };
    println!("{}: {} weights; {} anchor decisions", trainer.name(), l.len, anchor_ids.len());
    let frozen_rows = outputs(&mut trainer);
    let before = evaluate("frozen net", &frozen_rows);

    let mut rng = Rng::new(seed ^ 0x9a17);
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
        let (mut pair_loss, mut wdl_loss, mut steps) = (0.0f64, 0.0f64, 0usize);
        for ids in order.chunks(batch) {
            trainer.step_on(ids, None, lr, 0.0, Loss::Outcome { outcome: outcome_weight, difference: difference_weight });
            pair_loss += f64::from(trainer.outcome_loss(ids.len()));
            if anchor_at + batch > anchor_ids.len() {
                anchor_at = 0;
            }
            let anchor = &anchor_ids[anchor_at..anchor_at + batch.min(anchor_ids.len())];
            anchor_at += batch;
            wdl_loss += f64::from(trainer.step_on(anchor, None, lr, 0.0, Loss::Heads([0.0, anchor_weight, 0.0, 0.0]))[1]);
            steps += 1;
        }
        println!("epoch {epoch:>2}  fit pair loss {:.4}, anchor wdl {:.4}  [{:.0}s]", pair_loss / steps as f64, wdl_loss / steps as f64, fit_start.elapsed().as_secs_f64());
        assert!(pair_loss.is_finite(), "fitting diverged");
        epoch_json.push(json!({"epoch": epoch, "fit_pair_loss": pair_loss / steps as f64, "anchor_wdl_loss": wdl_loss / steps as f64}));
    }
    let fit_seconds = fit_start.elapsed().as_secs_f64();
    let fitted_rows = outputs(&mut trainer);
    println!("after {epochs} epochs, last epoch kept:");
    let after = evaluate("fitted net", &fitted_rows);

    let write = |suffix: &str, bytes: &[u8]| {
        let path = format!("{out}{suffix}");
        let dir = Path::new(&path).parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let mut file = tempfile::NamedTempFile::new_in(dir).unwrap_or_else(|e| panic!("{path}: {e}"));
        file.write_all(bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
        file.persist_noclobber(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        println!("wrote {path}  sha256 {}", sha256(bytes));
    };
    let bytes = Net { layout: l, w: trainer.weights() }.to_bytes();
    write(".crabnet", &bytes);
    let mut lines = String::new();
    for (k, p) in val.iter().enumerate() {
        let row = |r: &([f64; 2], [f64; 2], f64)| json!({"match_logit": r.0, "spread_logit": r.1, "state_wdl_points": r.2});
        lines += &json!({"game": p.game, "ply": p.ply, "seed": p.seed, "points": p.points, "static_points": p.static_points,
                         "challenger_probability": p.probability, "challenger_is_alternative": p.alternative, "bag": p.bag,
                         "score_plus_leave": p.static_equity, "frozen": row(&frozen_rows[k]), "fitted": row(&fitted_rows[k])})
        .to_string();
        lines.push('\n');
    }
    write(".validation.jsonl", lines.as_bytes());
    let summary = json!({
        "command": "net2-paired", "init": init_path, "init_sha256": sha256(&init_bytes), "corpus_checkpoint": hashes[2],
        "checkpoint_sha256": sha256(&bytes), "corpus": corpus, "pairs": pairs, "source": source, "anchors": anchors,
        "train_parts": train_parts, "validation_parts": val_parts,
        "pairs_count": {"train": train_pairs, "validation": n_pairs - train_pairs},
        "seeds": {"train": train_seeds.len(), "validation": val_seeds.len()},
        "epochs": epochs, "batch": batch, "lr": lr, "outcome_weight": outcome_weight, "difference_weight": difference_weight,
        "anchor_weight": anchor_weight, "seed": seed, "fit_seconds": fit_seconds, "total_seconds": started.elapsed().as_secs_f64(),
        "frozen": before, "fitted": after, "per_epoch": epoch_json,
    });
    write(".report.json", serde_json::to_string_pretty(&summary).unwrap().as_bytes());
}
