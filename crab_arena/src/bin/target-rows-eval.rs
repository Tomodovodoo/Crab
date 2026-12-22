//! Score a checkpoint on fork rows and on the factual rows of the same
//! generation, by bag band, against each row's recorded settlement.
use anyhow::{Context, Result, ensure};
use crab_arena::{draw_returns::pack, gen0::Row, stage2_raw::RawGameManifest};
use crab_core::{klv::Klv, movegen::Kwg};
use crab_inference::spatial::{Precision, leaf::LeafCritic};
use serde_json::{Value, json};
use std::{fs, path::Path};

const BANDS: [&str; 6] = ["0", "0-played", "1-7", "8-14", "15-30", "31+"];

/// A factual empty-bag row that is not its own certificate is a played one.
fn band(r: &Row) -> usize {
    match r.bag {
        0 if r.depth == 0 && r.proof_ply != Some(r.ply) => 1,
        0 => 0,
        1..=7 => 2,
        8..=14 => 3,
        15..=30 => 4,
        _ => 5,
    }
}

#[derive(Default, Clone)]
struct Scores {
    rows: u64,
    nll: f64,
    nll2: f64,
    brier: f64,
    brier2: f64,
    native_brier: f64,
    error: f64,
    bias: f64,
    bins: [(u64, f64, f64); 10],
}

impl Scores {
    fn json(&self) -> Value {
        let n = self.rows.max(1) as f64;
        let se = |sum: f64, squares: f64| ((squares / n - (sum / n).powi(2)).max(0.) / n).sqrt();
        let ece = self
            .bins
            .iter()
            .map(|&(count, predicted, observed)| (predicted - observed).abs() / n * f64::from(u8::from(count > 0)))
            .sum::<f64>();
        json!({"rows":self.rows,"spread_nll":self.nll/n,"spread_nll_se":se(self.nll,self.nll2),
            "mp_brier":self.brier/n,"mp_brier_se":se(self.brier,self.brier2),
            "native_mp_brier":self.native_brier/n,
            "spread_mae":self.error/n,"mean_predicted_minus_observed_mp":self.bias/n,"ece_10":ece})
    }
}

fn score(net: &LeafCritic, rows: &[Row], k: &Kwg, l: &Klv) -> Result<Value> {
    let mut bands = vec![Scores::default(); 6];
    for batch in rows.chunks(128) {
        let x = batch
            .iter()
            .map(|r| pack(r, false, k, l).map(|p| p.0))
            .collect::<Result<Vec<_>>>()?;
        let predictions = net.predict(&x).map_err(anyhow::Error::msg)?;
        for (r, p) in batch.iter().zip(predictions) {
            let mp = (1. + f64::from(r.spread.signum())) / 2.;
            let nll = -f64::from(p.pmf[(r.spread.clamp(-129, 129) + 129) as usize]).max(1e-30).ln();
            let brier = (f64::from(p.mp) - mp).powi(2);
            // The native one-dimensional value as a logistic in points.
            let native = 1. / (1. + (-r.baseline(l) / 40.).exp());
            let b = &mut bands[band(r)];
            b.rows += 1;
            b.nll += nll;
            b.nll2 += nll * nll;
            b.brier += brier;
            b.brier2 += brier * brier;
            b.native_brier += (native - mp).powi(2);
            b.error += (f64::from(p.spread) - f64::from(r.spread)).abs();
            b.bias += f64::from(p.mp) - mp;
            let bin = &mut b.bins[((p.mp * 10.) as usize).min(9)];
            bin.0 += 1;
            bin.1 += f64::from(p.mp);
            bin.2 += mp;
        }
    }
    Ok(BANDS.iter().zip(&bands).map(|(name, b)| (name.to_string(), b.json())).collect::<serde_json::Map<_, _>>().into())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.len() >= 5, "target-rows-eval KWG KLV FORKS.jsonl RAW_GENERATION_DIR MODEL...");
    let k = Kwg::from_bytes(&fs::read(&args[0])?).map_err(anyhow::Error::msg)?;
    let l = Klv::from_bytes(&fs::read(&args[1])?).map_err(anyhow::Error::msg)?;
    let mut forks = Vec::new();
    let mut seeds = std::collections::BTreeSet::new();
    if args[2] == "-" {
        // No forks: score the factual rows of every dev and test game.
        for entry in fs::read_dir(&args[3])? {
            if let Some(seed) = entry?.file_name().to_str().and_then(|n| n.parse::<u64>().ok())
                && crab_arena::gen0::split(seed) != 0
            {
                seeds.insert(seed);
            }
        }
    } else {
        for line in fs::read_to_string(&args[2])?.lines() {
            let v: Value = serde_json::from_str(line)?;
            seeds.insert(v["seed"].as_u64().context("seed")?);
            forks.push(serde_json::from_value::<Row>(v["row"].clone())?);
        }
    }
    let mut factual = Vec::new();
    // Sibling pairs: both depth-one rows and the label gap, played arm first.
    let mut pairs: Vec<([Row; 2], f64)> = Vec::new();
    for seed in &seeds {
        let dir = Path::new(&args[3]).join(seed.to_string());
        let m: RawGameManifest = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        let (deal, side) = m.shard.read_with_targets(&dir)?.pop().context("missing game")?;
        for g in side.iter().flat_map(|s| &s.siblings) {
            let row = |i: usize| deal.rows[g.arms[i].row_index as usize].clone();
            pairs.push(([row(0), row(1)], g.arms[0].root_mp - g.arms[1].root_mp));
        }
        factual.extend(deal.rows.into_iter().filter(|r| r.depth == 0));
    }
    let mut out = Vec::new();
    for model in &args[4..] {
        let net = LeafCritic::load(Path::new(model), Precision::F16).map_err(anyhow::Error::msg)?;
        let fork_rows = if forks.is_empty() { Value::Null } else { score(&net, &forks, &k, &l)? };
        // Predicted against labelled gap between the two arms of each root.
        let (mut squared, mut label2, mut cross, mut pred2, mut agree) = (0., 0., 0., 0., 0u64);
        for chunk in pairs.chunks(64) {
            let x = chunk
                .iter()
                .flat_map(|(rows, _)| rows.iter())
                .map(|r| pack(r, false, &k, &l).map(|p| p.0))
                .collect::<Result<Vec<_>>>()?;
            let p = net.predict(&x).map_err(anyhow::Error::msg)?;
            for (i, (_, gap)) in chunk.iter().enumerate() {
                let predicted = f64::from(p[2 * i].mp) - f64::from(p[2 * i + 1].mp);
                squared += (predicted - gap).powi(2);
                label2 += gap * gap;
                pred2 += predicted * predicted;
                cross += predicted * gap;
                agree += u64::from((predicted > 0.) == (*gap > 0.));
            }
        }
        let n = pairs.len().max(1) as f64;
        let siblings = json!({"pairs":pairs.len(),"gap_rmse":(squared/n).sqrt(),
            "label_gap_rms":(label2/n).sqrt(),"predicted_gap_rms":(pred2/n).sqrt(),
            "uncentered_correlation":cross/(label2*pred2).sqrt().max(1e-30),"sign_agreements":agree});
        out.push(json!({"checkpoint":model,"fork_rows":fork_rows,"sibling_gaps":siblings,
            "factual_rows":score(&net, &factual, &k, &l)?}));
    }
    println!("{}", serde_json::to_string_pretty(&json!({"games":seeds.len(),"models":out}))?);
    Ok(())
}
