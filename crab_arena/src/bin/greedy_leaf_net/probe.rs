use super::{
    corpus::{Index, load_packed},
    data,
    smoke::model,
    *,
};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

#[derive(serde::Serialize)]
struct BatchGradient {
    step: usize,
    aa: f64,
    gg: f64,
    ag: f64,
    exact_weight: f64,
    exact_share: f64,
    wdl_ce: f32,
    spread_ce: f32,
}

fn held_weight(steps: &[BatchGradient], stride: usize) -> Value {
    let mut weight = 0.;
    let mut shares = Vec::new();
    let mut probes = Vec::new();
    for g in steps {
        let refresh = g.step <= 32 || (g.step - 33).is_multiple_of(stride);
        if g.step > 32 && g.aa > 0. && g.gg > 0. {
            let combined = (g.aa + 2. * weight * g.ag + weight * weight * g.gg).sqrt();
            let share = weight * g.gg.sqrt() / combined;
            shares.push(share);
            if refresh {
                probes.push(share);
            }
        }
        if refresh && g.exact_weight > 0. {
            weight = g.exact_weight;
        }
    }
    let stats = |sample: &[f64]| {
        json!({
            "count": sample.len(),
            "outside": sample.iter().filter(|&&s| !(0.10..=0.20).contains(&s)).count(),
            "min": sample.iter().copied().min_by(f64::total_cmp),
            "max": sample.iter().copied().max_by(f64::total_cmp)
        })
    };
    json!({"stride":stride,"all":stats(&shares),"before_probe":stats(&probes)})
}

/// Evaluate a previously chosen coefficient on the next batch before recalibration.
/// The reference optimizer takes exact steps so the diagnostic cannot contaminate a fit.
pub(super) fn audit(index: &Path, arm: &str, out: &Path) -> Result<()> {
    let mut idx: Index = data::jsonfile(index)?;
    ensure!(idx.split == "pilot");
    let mut rng = StdRng::seed_from_u64(545188);
    idx.entries.shuffle(&mut rng);
    let mut network = model(arm)?;
    let mut optimizer = gpu(network.optimizer())?;
    let mut steps = Vec::new();
    for block in idx.entries.chunks(8) {
        let mut groups = Vec::new();
        for entry in block {
            groups.extend(load_packed(entry)?.groups);
        }
        groups.shuffle(&mut rng);
        for batch in groups.chunks(4) {
            let leaves = batch
                .iter()
                .flatten()
                .map(|r| r.leaf.clone())
                .collect::<Vec<_>>();
            let targets = batch
                .iter()
                .flatten()
                .map(|r| r.target.clone())
                .collect::<Vec<_>>();
            let lengths = batch.iter().map(Vec::len).collect::<Vec<_>>();
            if targets.iter().all(|r| !r.exposed) {
                continue;
            }
            let lr = 0.0002 * ((steps.len() + 1) as f32 / 250.).min(1.);
            let v = gpu(network.train(&mut optimizer, &leaves, &targets, &lengths, lr))?;
            steps.push(BatchGradient {
                step: steps.len() + 1,
                aa: v.absolute_norm.powi(2),
                gg: v.contrast_norm.powi(2),
                ag: v.absolute_contrast_dot,
                exact_weight: v.contrast_weight,
                exact_share: v.contrast_share,
                wdl_ce: v.wdl_ce,
                spread_ce: v.spread_ce,
            });
            if steps.len() == 320 {
                return super::rolling::record(
                    out,
                    &json!({"arm":arm,"index_sha256":factual::digest(index)?,"steps":steps,
                        "held_coefficient":[held_weight(&steps,16),held_weight(&steps,32)]}),
                );
            }
        }
    }
    anyhow::bail!("pilot ended before 320 updates")
}
