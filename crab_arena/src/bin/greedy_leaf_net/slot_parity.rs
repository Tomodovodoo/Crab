use super::*;
use std::time::Duration;

/// Exercise the transfer-slot contract on learned, nonconstant outputs. Reorder
/// collections, reuse partial batches and abandon one turn before its last return.
pub(super) fn run(index: &Path, checkpoint: &Path, output: &Path) -> Result<()> {
    let idx: corpus::Index = data::jsonfile(index)?;
    ensure!(idx.split == "dev");
    let entry = idx
        .entries
        .iter()
        .find(|r| r.bag == 29)
        .ok_or_else(|| anyhow::anyhow!("missing bag 29"))?;
    let rows: Vec<_> = corpus::load_packed(entry)?
        .groups
        .into_iter()
        .flatten()
        .filter(|s| s.target.learnable)
        .take(1024)
        .map(|s| s.leaf)
        .collect();
    ensure!(rows.len() == 1024);
    let reference = super::precision::forecasts(checkpoint, true, &rows)?;
    let mut reports = vec![];
    for slots in 2..=4 {
        let mut scorer = gpu(LeafScorer::with_slots(
            gpu(Network::load(checkpoint))?,
            128,
            slots,
        ))?;
        let mut checked = 0;
        let mut timeouts = 0;
        // An unfinished transfer belongs to the preceding turn and cannot
        // contribute any interval to the new turn's device timing.
        gpu(scorer.begin_turn_timing())?;
        gpu(scorer.submit(0, &rows[..128]))?;
        ensure!(!gpu(scorer.wait_ready(0, Instant::now()))?);
        gpu(scorer.begin_turn_timing())?;
        let mut forecasts = Vec::new();
        gpu(scorer.collect(0, &mut forecasts))?;
        for wave in 0..4 {
            let mut ranges = vec![];
            for id in 0..slots {
                let start = (wave * 101 + id * 117) % 800;
                let n = [128, 37, 101, 19][(id + wave) % 4];
                let range = start..start + n;
                gpu(scorer.submit(id, &rows[range.clone()]))?;
                if !gpu(scorer.wait_ready(id, Instant::now() + Duration::from_micros(10)))? {
                    timeouts += 1;
                }
                ranges.push(range);
            }
            for id in (0..slots).rev() {
                ensure!(gpu(
                    scorer.wait_ready(id, Instant::now() + Duration::from_secs(3))
                )?);
                forecasts.clear();
                gpu(scorer.collect(id, &mut forecasts))?;
                let expected = &reference[ranges[id].clone()];
                ensure!(forecasts.len() == expected.len());
                for (a, b) in forecasts.iter().zip(expected) {
                    ensure!(
                        a.absolute_errors(b) == [0.; 5],
                        "forecast differs at slot {id}"
                    );
                }
                checked += expected.len();
            }
        }
        let times = scorer.turn_timing();
        ensure!(
            times.len() == slots
                && times.iter().all(|v| v.reuse_count == 3)
                && times.iter().map(|v| v.compute_gap_count).sum::<u64>() == (4 * slots - 1) as u64
        );
        reports.push(
            json!({"slots":slots,"checked":checked,"max_error":0,"short_wait_timeouts":timeouts,
            "reuse_pairs":3*slots,"compute_pairs":4*slots-1}),
        );
    }
    rolling::record(
        output,
        &json!({"index_sha256":factual::digest(index)?,"weights_sha256":factual::digest(checkpoint)?,
        "deadline_and_resume":true,"slots":reports}),
    )
}
