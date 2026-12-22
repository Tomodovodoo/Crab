//! crab_train net2-match-grade <NWL23.kwg> <NWL23.klv2> <list> <out prefix> <net.crabnet>...
//!
//! Grades reply choices on the validation turns of a frozen mixed-cap-match-v1
//! list against its teacher's validation-only match points (CRABMATCHPOINTS1).
//! The decisions are split 1, policy-eligible, the mover's view, not forked:
//! the same turns net2-distill validates on. On each, with the full legal list:
//!   - static: the argmax of score + the exact static leave term;
//!   - per net: its argmax over the full list, and its deployed top-8 reply
//!     (its argmax over crab_inference::policy::static_top8, the rack's eight
//!     best exact-static moves), with the 1/128 leave terms when it has a
//!     static base (crab_inference::net2::Reference::rows_with_klv);
//!   - the per-net log loss and top-1 of the played (teacher) row over the full list.
//! Each choice's value is its candidate's mean match points for the root mover
//! (in [0, 1], 128 fixed worlds). The static and top-8 choices must be
//! candidates: a missing one is an error. A full-list argmax outside the
//! candidates is counted and left out of the full-list value.
//! Paired differences are reported with 95% intervals clustered by game seed.
//! These are teacher estimates, not game results.
//!
//! Each list part's artifact is taken from its manifest's
//! shards[].validation_match_points {file, sha256, decisions}; its sha256,
//! source_sha256 (the part) and decision count are verified. Writes
//! <out>.jsonl (one line per decision) and <out>.json (the summary); refuses
//! to overwrite either.
use crate::sha256;
use crab_core::klv::Klv;
use crab_core::movegen::{self, Action, Kwg, PackedMove};
use crab_core::warm;
use crab_inference::net2::{self, Net, Reference};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::Path;

type Key = (u64, u8, u16, u8);

fn action(v: &Value) -> Action {
    let ints = |a: &Value| a.as_array().expect("action array").iter().map(|x| x.as_u64().expect("action entry")).collect::<Vec<u64>>();
    if let Some(p) = v.get("place") {
        let s = ints(p);
        assert_eq!(s.len(), 7, "place has seven slots");
        Action::Place(std::array::from_fn(|i| u16::try_from(s[i]).unwrap()))
    } else if let Some(e) = v.get("exchange") {
        let c = ints(e);
        assert_eq!(c.len(), 27, "exchange has 27 counts");
        Action::Exchange(std::array::from_fn(|i| u8::try_from(c[i]).unwrap()))
    } else {
        assert_eq!(v.get("pass"), Some(&Value::Bool(true)), "unknown action {v}");
        Action::Pass
    }
}

/// One decision's candidates: action -> mean match points, and the played action.
struct Points {
    values: HashMap<Action, f64>,
    selected: Action,
}

fn artifact(part: &Path) -> HashMap<Key, Points> {
    let dir = part.parent().expect("part directory");
    let name = part.file_name().unwrap().to_str().unwrap();
    let manifest: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).expect("manifest")).expect("manifest JSON");
    let shard = manifest["shards"].as_array().expect("shards").iter().find(|s| s["file"].as_str() == Some(name)).unwrap_or_else(|| panic!("{name} not in its manifest"));
    let entry = &shard["validation_match_points"];
    if entry.is_null() {
        return HashMap::new();
    }
    let file = dir.join(entry["file"].as_str().expect("artifact file"));
    let bytes = std::fs::read(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    assert_eq!(sha256(&bytes), entry["sha256"].as_str().expect("artifact sha256"), "{}: sha256", file.display());
    let a: Value = serde_json::from_slice(&bytes).expect("artifact JSON");
    assert_eq!(a["schema"].as_str(), Some("CRABMATCHPOINTS1"), "{}: schema", file.display());
    assert_eq!(a["split"].as_str(), Some("validation"));
    assert_eq!(a["source_sha256"].as_str(), Some(sha256(&std::fs::read(part).unwrap()).as_str()), "{}: source", file.display());
    let decisions = a["decisions"].as_array().expect("decisions");
    assert_eq!(decisions.len() as u64, a["decision_count"].as_u64().unwrap());
    assert_eq!(decisions.len() as u64, entry["decisions"].as_u64().unwrap());
    let mut out = HashMap::new();
    for d in decisions {
        let u = |k: &str| d[k].as_u64().unwrap_or_else(|| panic!("decision {k}"));
        assert_eq!(u("split"), 1);
        let key = (u("seed"), u("leg") as u8, u("ply") as u16, u("seat") as u8);
        let mut values = HashMap::new();
        let mut selected = None;
        for c in d["candidates"].as_array().expect("candidates") {
            let act = action(&c["action"]);
            let v = c["mean_match_points"].as_f64().expect("mean_match_points");
            assert!((0.0..=1.0).contains(&v));
            if c["row"].as_u64() == Some(u("selected_row")) {
                selected = Some(act);
            }
            assert!(values.insert(act, v).is_none(), "duplicate candidate");
        }
        let selected = selected.expect("the selected row is a candidate");
        assert!(out.insert(key, Points { values, selected }).is_none(), "duplicate decision {key:?}");
    }
    out
}

fn argmax(rows: &[(u32, f32, f32)]) -> usize {
    let mut best = 0;
    for (i, r) in rows.iter().enumerate() {
        if r.1 > rows[best].1 {
            best = i;
        }
    }
    rows[best].0 as usize
}

/// Mean and 95% interval of per-decision values clustered by seed.
fn clustered(x: &[(u64, f64)]) -> Value {
    let n = x.len() as f64;
    let mean = x.iter().map(|v| v.1).sum::<f64>() / n;
    let mut by: BTreeMap<u64, f64> = BTreeMap::new();
    for &(s, v) in x {
        *by.entry(s).or_default() += v - mean;
    }
    let g = by.len() as f64;
    let se = (g / (g - 1.0) * by.values().map(|r| r * r).sum::<f64>()).sqrt() / n;
    json!({"n": x.len(), "seeds": by.len(), "mean": mean, "ci95": [mean - 1.96 * se, mean + 1.96 * se]})
}

pub fn run(kwg: &Kwg, klv_path: &str, list: &str, out: &str, nets: &[String]) {
    let klv = Klv::from_bytes(&std::fs::read(klv_path).expect("KLV2")).unwrap();
    let loaded: Vec<Net> = nets.iter().map(|p| Net::load(Path::new(p)).unwrap_or_else(|e| panic!("{p}: {e}"))).collect();
    let names: Vec<String> = nets.iter().map(|p| Path::new(p).file_stem().unwrap().to_string_lossy().into_owned()).collect();
    // Results are keyed by file stem: two nets may not share one.
    assert!(names.iter().collect::<std::collections::HashSet<_>>().len() == names.len(), "nets share a file name: {names:?}");
    let list_bytes = std::fs::read(list).expect("list");
    let parts: Vec<String> = String::from_utf8(list_bytes.clone()).unwrap().lines().map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect();
    let create = |suffix: &str| std::fs::OpenOptions::new().write(true).create_new(true).open(format!("{out}{suffix}")).unwrap_or_else(|e| panic!("{out}{suffix}: {e}"));
    let mut lines = std::io::BufWriter::new(create(".jsonl"));
    let k = loaded.len();
    // Per-decision values, keyed by seed for clustering.
    let (mut stat, mut teacher) = (Vec::new(), Vec::new());
    let mut top8: Vec<Vec<(u64, f64)>> = vec![Vec::new(); k];
    let mut full: Vec<Vec<(u64, f64)>> = vec![Vec::new(); k];
    let mut full_missing = vec![0usize; k];
    let (mut loss, mut hit, mut hit8) = (vec![0.0f64; k], vec![0usize; k], vec![0usize; k]);
    let (mut n, mut static_hit, mut rows, mut matched) = (0usize, 0usize, 0usize, 0usize);
    let mut expected = 0usize;
    for part in &parts {
        let points = artifact(Path::new(part));
        expected += points.len();
        for r in warm::read_observers(Path::new(part)).unwrap_or_else(|e| panic!("{part}: {e}")) {
            if !(r.split == 1 && r.to_move && r.policy_eligible && r.fork_ply.is_none()) {
                continue;
            }
            let key = (r.seed, r.leg, r.ply, r.seat);
            let p = points.get(&key).unwrap_or_else(|| panic!("{part}: no match points for {key:?}"));
            matched += 1;
            let played = r.chosen.expect("played decision").0;
            assert_eq!(p.selected, played, "{key:?}: the artifact's selected row is not the played move");
            let bag = usize::from(r.bag);
            let racks = [r.rack];
            let moves: Vec<PackedMove> = movegen::generate(kwg, &r.board, &racks, bag);
            let played_id = moves.iter().position(|m| m.action == played).expect("played move is legal");
            rows += moves.len();
            let opponent = net2::static_opponent(&r.board, &r.rack, bag);
            let exact = net2::static_leave_terms(&klv, &r.rack, &moves, opponent.as_ref());
            let s = (0..moves.len()).fold(0, |b, i| if moves[i].score as f32 + exact[i] > moves[b].score as f32 + exact[b] { i } else { b });
            let value = |a: &Action, what: &str| *p.values.get(a).unwrap_or_else(|| panic!("{key:?}: {what} choice {a:?} is not a candidate"));
            let sv = value(&moves[s].action, "static");
            static_hit += usize::from(s == played_id);
            stat.push((r.seed, sv));
            teacher.push((r.seed, value(&played, "played")));
            let short = crab_inference::policy::static_top8(kwg, &klv, &r.board, &racks, bag);
            let x = net2::private_features(&r.rack, &r.unseen, bag, usize::from(r.opponent_rack_size), r.scores.map(i32::from), r.scoreless, true);
            let mut line = json!({"seed": r.seed, "leg": r.leg, "ply": r.ply, "seat": r.seat, "bag": bag, "legal": moves.len(), "static": sv, "played": value(&played, "played")});
            for (j, net) in loaded.iter().enumerate() {
                let scored = |ms: &[PackedMove]| {
                    let terms = if net.has_klv() { net2::klv_terms(&klv, &r.rack, ms, opponent.as_ref()) } else { Vec::new() };
                    Reference::new(net, &r.board, ms).rows_with_klv(ms, &r.rack, &x, 0, &terms)
                };
                let all = scored(&moves);
                let peak = all.iter().map(|r| r.1 as f64).fold(f64::NEG_INFINITY, f64::max);
                let z = all.iter().map(|r| (r.1 as f64 - peak).exp()).sum::<f64>().ln() + peak;
                let pos = all.iter().position(|row| row.0 as usize == played_id).unwrap();
                loss[j] += z - all[pos].1 as f64;
                let f = argmax(&all);
                hit[j] += usize::from(f == played_id);
                let e = argmax(&scored(&short));
                hit8[j] += usize::from(short[e].action == played);
                let ev = value(&short[e].action, "top-8");
                top8[j].push((r.seed, ev));
                let fv = p.values.get(&moves[f].action).copied();
                match fv {
                    Some(v) => full[j].push((r.seed, v)),
                    None => full_missing[j] += 1,
                }
                line[&names[j]] = json!({"top8": ev, "full": fv, "top8_is_played": short[e].action == played});
            }
            writeln!(lines, "{line}").unwrap();
            n += 1;
        }
    }
    lines.flush().unwrap();
    assert!(n > 0, "no validation decisions");
    assert_eq!(matched, expected, "every artifact decision is a validation decision of the list");
    let diff = |a: &[(u64, f64)], b: &[(u64, f64)]| -> Vec<(u64, f64)> { a.iter().zip(b).map(|(x, y)| (x.0, x.1 - y.1)).collect() };
    let mut summary = json!({
        "list": list, "list_sha256": sha256(&list_bytes), "klv": klv_path, "decisions": n, "legal_rows": rows,
        "units": "root-mover expected match points in [0,1], teacher estimates at 128 fixed worlds; not game results",
        "static": {"match_points": clustered(&stat), "top1_vs_played": static_hit as f64 / n as f64},
        "played": {"match_points": clustered(&teacher)},
        "nets": {},
    });
    for j in 0..k {
        summary["nets"][&names[j]] = json!({
            "path": nets[j], "sha256": sha256(&std::fs::read(&nets[j]).unwrap()),
            "log_loss_vs_played": loss[j] / n as f64, "top1_vs_played": hit[j] as f64 / n as f64, "top8_reply_is_played": hit8[j] as f64 / n as f64,
            "top8_match_points": clustered(&top8[j]), "top8_minus_static": clustered(&diff(&top8[j], &stat)),
            "full_argmax_outside_candidates": full_missing[j],
            "full_argmax_match_points_where_candidate": if full[j].len() > 1 { clustered(&full[j]) } else { Value::Null },
        });
    }
    for a in 0..k {
        for b in a + 1..k {
            summary["pairs"][format!("{} - {}", names[b], names[a])] = clustered(&diff(&top8[b], &top8[a]));
        }
    }
    let text = serde_json::to_string_pretty(&summary).unwrap();
    create(".json").write_all(text.as_bytes()).unwrap();
    println!("{text}");
}
