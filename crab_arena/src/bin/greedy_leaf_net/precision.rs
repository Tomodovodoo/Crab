use super::*;
use crab_inference::lane::greedy_leaf::Forecast;

pub(super) fn forecasts(net: &Path, half: bool, rows: &[Leaf]) -> Result<Vec<Forecast>> {
    let mut scorer = gpu(LeafScorer::with_half_trunk(
        gpu(Network::load(net))?,
        128,
        half,
    ))?;
    let mut out = Vec::with_capacity(rows.len());
    for (i, batch) in rows.chunks(128).enumerate() {
        gpu(scorer.submit(i % 2, batch))?;
        gpu(scorer.collect(i % 2, &mut out))?;
    }
    Ok(out)
}

pub(super) fn parity(index: &Path, net: &Path, out: &Path) -> Result<()> {
    let idx: corpus::Index = data::jsonfile(index)?;
    ensure!(idx.split == "dev");
    let mut leaves = vec![];
    for bag in [8, 14, 28, 29, 45, 61] {
        let e = idx
            .entries
            .iter()
            .find(|r| r.bag == bag)
            .ok_or_else(|| anyhow::anyhow!("missing dev bag {bag}"))?;
        for s in corpus::load_packed(e)?.groups.into_iter().flatten() {
            if s.target.learnable {
                leaves.push(s.leaf);
            }
        }
    }
    let reference = forecasts(net, false, &leaves)?;
    let half = forecasts(net, true, &leaves)?;
    ensure!(half.len() == leaves.len() && reference.len() == leaves.len());
    let mut maximum = [0f32; 5];
    let mut squared = [0f64; 5];
    for (a, b) in reference.iter().zip(&half) {
        for (i, x) in a.absolute_errors(b).into_iter().enumerate() {
            maximum[i] = maximum[i].max(x);
            squared[i] += f64::from(x).powi(2);
        }
    }
    let limits = crab_inference::lane::greedy_leaf::PRECISION_LIMITS;
    let passed = maximum.iter().zip(limits).all(|(x, limit)| *x <= limit);
    rolling::record(
        out,
        &json!({"index_sha256":factual::digest(index)?,"weights_sha256":factual::digest(net)?,"leaves":leaves.len(),
        "metrics":["mp","max_wdl_probability","spread","volatility","max_bin_probability"],"limits":limits,"max":maximum,
        "rms":squared.map(|s|(s/leaves.len() as f64).sqrt()),"passed":passed}),
    )?;
    ensure!(
        passed,
        "trained FP16 inference exceeded registered tolerance: {maximum:?}"
    );
    Ok(())
}
