//! Read-only census of published self-play games. Re-executes each game
//! through the referee and counts what became training rows.
use anyhow::{Context, Result, ensure};
use crab_arena::{factual, gen0, stage2_tape};
use crab_core::{Seat, klv::Klv, movegen::Kwg};
use serde_json::{Value, json};
use std::{fs, io::Write, path::Path};

#[derive(serde::Deserialize)]
struct StoredLabel {
    #[allow(dead_code)]
    pmf: Vec<f32>,
    location: f32,
    #[allow(dead_code)]
    change: [Option<f32>; 2],
}

/// The ledger sidecar is an admission frame, one label per row and a digest.
fn stored_locations(path: &Path, rows: usize) -> Result<Vec<f32>> {
    let bytes = fs::read(path).with_context(|| format!("ledger {}", path.display()))?;
    ensure!(bytes.len() > 32);
    let mut reader = &bytes[..bytes.len() - 32];
    let a: crab_arena::draw_returns::Admission = crab_arena::cf_shard::read(&mut reader)?;
    ensure!(a.half_life == 14. && a.schema == "draw-returns-v1");
    let mut out = Vec::with_capacity(rows);
    for _ in 0..rows {
        let t: StoredLabel = crab_arena::cf_shard::read(&mut reader)?;
        out.push(t.location);
    }
    ensure!(reader.is_empty(), "ledger row count");
    Ok(out)
}

fn tiles(rack: &[u8; 27]) -> u32 {
    rack.iter().map(|&n| u32::from(n)).sum()
}

#[derive(Default)]
struct Moments {
    n: u64,
    tiles: u64,
    margin: u64,
    close: u64,
    full: u64,
}

impl Moments {
    fn add(&mut self, racks: u32, margin: i32) {
        self.n += 1;
        self.tiles += u64::from(racks);
        self.margin += u64::from(margin.unsigned_abs());
        self.close += u64::from(margin.abs() <= 30);
        self.full += u64::from(racks >= 12);
    }
    fn json(&self) -> Value {
        let d = self.n.max(1) as f64;
        json!({"positions":self.n,"mean_tiles_on_both_racks":self.tiles as f64/d,
            "mean_abs_margin":self.margin as f64/d,"share_within_30_points":self.close as f64/d,
            "share_with_12_or_more_tiles":self.full as f64/d})
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (graph, leaves, raw, out, ledger) = match args.as_slice() {
        [k, l, raw, out] => (k, l, raw, out, None),
        [k, l, raw, out, ledger] => (k, l, raw, out, Some(Path::new(ledger))),
        _ => anyhow::bail!("target-census KWG KLV RAW_GENERATION_DIR OUT_PREFIX [LEDGER_GENERATION_DIR]"),
    };
    ensure!(
        factual::digest(Path::new(graph))? == factual::GRAPH
            && factual::digest(Path::new(leaves))? == gen0::KLV_SHA256
    );
    let k = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    k.word_map();
    let l = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let mut dirs: Vec<_> = fs::read_dir(raw)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.join("manifest.json").is_file())
        .collect();
    dirs.sort();
    let mut empty = fs::File::create(format!("{out}-empty.csv"))?;
    writeln!(empty, "seed,split,ply,order,mover_tiles,other_tiles,margin,proved,final_for_mover,native_for_mover")?;
    let mut td = fs::File::create(format!("{out}-td.csv"))?;
    writeln!(td, "seed,ply,bag,d_m2,d_m1,d_0,teacher_here,teacher_next")?;
    let mut full = fs::File::create(format!("{out}-full-turns.csv"))?;
    writeln!(full, "seed,ply,worlds,eligible,group,opp_keep_tiles,held_out_gap,selection_gap")?;
    let (mut games, mut splits, mut unreplayable) = (0u64, [0u64; 3], 0u64);
    let (mut factual_rows, mut sibling_rows, mut groups) = (0u64, 0u64, 0u64);
    let mut keep_hist = [0u64; 8];
    let mut gap = 0.;
    let mut proofs = [0u64; 3];
    let (mut proved, mut dropped, mut first_proved, mut first_dropped) = (
        Moments::default(),
        Moments::default(),
        Moments::default(),
        Moments::default(),
    );
    let (mut empty_games, mut proved_games) = (0u64, 0u64);
    let mut rows_by_bag = [0u64; 4];
    for dir in &dirs {
        let g = match stage2_tape::replay(dir, &k, &l) {
            Ok(g) => g,
            Err(e) if format!("{e:#}").contains("late exchange") => {
                unreplayable += 1;
                continue;
            }
            Err(e) => return Err(e.context(format!("{}", dir.display()))),
        };
        let (deal, side) = (&g.deal, &g.side);
        games += 1;
        let split = gen0::split(deal.seed);
        splits[split] += 1;
        for (p, n) in proofs.iter_mut().zip(deal.proofs) {
            *p += u64::from(n);
        }
        for r in &deal.rows {
            if r.depth == 1 {
                sibling_rows += 1;
                keep_hist[tiles(&r.kept[1]).min(7) as usize] += 1;
            } else {
                factual_rows += 1;
                rows_by_bag[match r.bag {
                    0 => 0,
                    1..=7 => 1,
                    8..=30 => 2,
                    _ => 3,
                }] += 1;
            }
        }
        for s in &side.siblings {
            groups += 1;
            gap += (s.arms[0].root_mp - s.arms[1].root_mp).abs();
        }
        for turn in g.turns["turns"].as_array().context("turns")? {
            if turn["kind"] != "full" {
                continue;
            }
            let ply = turn["ply"].as_u64().context("ply")?;
            let group = side.siblings.iter().find(|s| u64::from(s.root_ply) == ply);
            let keep = group.map(|s| tiles(&deal.rows[s.arms[0].row_index as usize].kept[1]));
            let arms = turn["root_values"]["arms"].as_array();
            let gaps = arms.map(|a| {
                (
                    a[0]["held_out_mp"].as_f64().unwrap() - a[1]["held_out_mp"].as_f64().unwrap(),
                    a[0]["selection_mp"].as_f64().unwrap() - a[1]["selection_mp"].as_f64().unwrap(),
                )
            });
            writeln!(
                full,
                "{},{ply},{},{},{},{},{},{}",
                deal.seed,
                turn["worlds"],
                u8::from(turn["policy_eligible"] == true),
                u8::from(group.is_some()),
                keep.map_or(-1, |n| n as i32),
                gaps.map_or(f64::NAN, |g| g.0),
                gaps.map_or(f64::NAN, |g| g.1)
            )?;
        }
        // Every nonterminal empty-bag state: failed proof attempts, then the certificate.
        let mut seen: Vec<_> = g
            .steps
            .iter()
            .enumerate()
            .filter(|(_, s)| s.unproved_empty)
            .map(|(ply, s)| (ply as u16, &s.before, false))
            .collect();
        if let Some(ply) = g.certificate {
            seen.push((ply, &g.end, true));
        }
        empty_games += u64::from(!seen.is_empty());
        proved_games += u64::from(g.certificate.is_some());
        for (order, &(ply, state, exact)) in seen.iter().enumerate() {
            let p = state.observation(Seat::First).public;
            ensure!(state.observation(Seat::First).bag_size == 0 && !p.terminal);
            let racks = [0, 1].map(|s| state.observation(stage2_tape::seat(s)).own.rack);
            let (own, other) = (tiles(&racks[p.turn]), tiles(&racks[1 - p.turn]));
            let margin = p.scores[p.turn] - p.scores[1 - p.turn];
            use crab_core::player::points;
            let native = margin + points(&racks[1 - p.turn]) - points(&racks[p.turn]);
            let stats = match (exact, order == 0) {
                (true, true) => {
                    first_proved.add(own + other, margin);
                    &mut proved
                }
                (true, false) => &mut proved,
                (false, true) => {
                    first_dropped.add(own + other, margin);
                    &mut dropped
                }
                (false, false) => &mut dropped,
            };
            stats.add(own + other, margin);
            writeln!(
                empty,
                "{},{split},{ply},{order},{own},{other},{margin},{},{},{native}",
                deal.seed,
                u8::from(exact),
                if p.turn == 0 { g.spread } else { -g.spread }
            )?;
        }
        let d = &side.refill_counts;
        if let Some(ledger) = ledger
            && split == 0
        {
            // Recover the frozen teacher's scalar location at each row from the
            // stored returns: G[t] = -(l G[t+1] + (1-l) P[t+1]), l = 2^(-d[t]/14).
            let locations =
                stored_locations(&ledger.join(format!("{}-0.returns", deal.seed)), deal.rows.len())?;
            let order: Vec<_> = (0..deal.rows.len()).filter(|&i| deal.rows[i].depth == 0).collect();
            let proven =
                |r: &gen0::Row| r.proof_ply == Some(r.ply) || (r.bag <= 7 && r.proof_ply.is_some());
            let mut teacher = vec![None; order.len()];
            for p in 0..order.len().saturating_sub(1) {
                let (r, n) = (&deal.rows[order[p]], &deal.rows[order[p + 1]]);
                let draws = d[usize::from(r.ply)];
                if n.ply != r.ply + 1 || proven(r) || proven(n) || draws == 0 {
                    continue;
                }
                let keep = (-f64::from(draws) / 14.).exp2();
                teacher[p + 1] = Some(
                    (-f64::from(locations[order[p]]) - keep * f64::from(locations[order[p + 1]]))
                        / (1. - keep),
                );
            }
            for p in 0..order.len().saturating_sub(1) {
                let r = &deal.rows[order[p]];
                let t = usize::from(r.ply);
                if let (Some(here), Some(next)) = (teacher[p], teacher[p + 1])
                    && t >= 2
                {
                    writeln!(td, "{},{t},{},{},{},{},{here},{next}", deal.seed, r.bag, d[t - 2], d[t - 1], d[t])?;
                }
            }
        }
    }
    let report = json!({"games":games,"games_train_dev_test":splits,"games_not_replayable":unreplayable,
        "factual_rows":factual_rows,
        "factual_rows_bag_0_1to7_8to30_31plus":rows_by_bag,
        "sibling_rows":sibling_rows,"sibling_groups":groups,
        "mean_abs_sibling_label_gap_mp":gap/groups.max(1) as f64,
        "sibling_rows_by_opponent_keep_tiles":keep_hist,
        "proof_attempts_exact_wdl_incomplete":proofs,
        "games_reaching_empty_bag_nonterminal":empty_games,"games_ending_in_certificate":proved_games,
        "empty_positions":{"became_rows":proved.json(),"dropped":dropped.json(),
            "first_empty_became_rows":first_proved.json(),"first_empty_dropped":first_dropped.json()}});
    fs::write(Path::new(&format!("{out}.json")), serde_json::to_vec_pretty(&report)?)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
