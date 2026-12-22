//! Authenticate confirmed common-draw preferences against the exact field.
use super::*;

#[derive(serde::Deserialize)]
struct Manifest {
    schema: String,
    source_manifest: String,
    parts: Vec<Part>,
}
#[derive(serde::Deserialize)]
struct Part {
    file: String,
    sha256: String,
    source_file: String,
    source_sha256: String,
    roots: usize,
}

pub(super) type Gaps = Vec<[f32; FIELD]>;

fn ranks(root: &fit::Root) -> Vec<usize> {
    let mut order = (0..root.rows.len()).collect::<Vec<_>>();
    order.sort_by(|&a, &b| {
        root.rows[b]
            .equity
            .total_cmp(&root.rows[a].equity)
            .then(a.cmp(&b))
    });
    let mut ranks = vec![0; order.len()];
    for (k, &i) in order.iter().enumerate() {
        ranks[i] = k;
    }
    ranks
}
fn proposed(ranks: &[usize], i: usize, j: usize) -> bool {
    ranks[i].abs_diff(ranks[j]) <= 2 || ranks[i].max(ranks[j]) < 8 || (i == 0 && j == 1)
}

/// Price frozen predictions over every proposed comparison, including ties
/// and failed confirmations. Multiplying the independent half errors removes
/// the additive draw variance from the squared gap error estimate.
pub(super) fn grade(root: &fit::Root, prediction: &[f32]) -> (usize, f64, f64) {
    let rank = ranks(root);
    let (mut n, mut error, mut gain) = (0, 0., 0.);
    for i in 0..rank.len() {
        for j in i + 1..rank.len() {
            if proposed(&rank, i, j) {
                let [a, b] = std::array::from_fn(|k| {
                    f64::from(root.rows[i].halves[k] - root.rows[j].halves[k])
                });
                let gap = f64::from(prediction[i] - prediction[j]);
                error += (gap - a) * (gap - b);
                let static_i = rank[i] < rank[j];
                let neural_i = gap > 0. || (gap == 0. && static_i);
                gain += (i32::from(neural_i) - i32::from(static_i)) as f64 * (a + b) / 2.;
                n += 1;
            }
        }
    }
    (n, error / n as f64, gain / n as f64)
}

pub(super) fn load(base: &Path, pairs: &Path, roots: &[fit::Root]) -> Result<Vec<Gaps>> {
    let manifest: Manifest = serde_json::from_slice(&fs::read(pairs.join("manifest.json"))?)?;
    let source_path = base.join("manifest.json");
    ensure!(
        manifest.schema == "afterfield-pairs-v1"
            && manifest.source_manifest == factual::digest(&source_path)?
    );
    let source: serde_json::Value = serde_json::from_slice(&fs::read(source_path)?)?;
    let parts = source["parts"].as_array().context("missing field parts")?;
    ensure!(manifest.parts.len() == parts.len());
    let mut result = Vec::with_capacity(roots.len());
    for (part, original) in manifest.parts.iter().zip(parts) {
        ensure!(
            part.source_file == original["file"].as_str().context("source file")?
                && original["sha256"] == part.source_sha256
                && original["roots"] == part.roots
        );
        let file = pairs.join(&part.file);
        ensure!(part.sha256 == factual::digest(&file)?);
        let bytes = fs::read(file)?;
        let mut cursor = bytes.as_slice();
        for _ in 0..part.roots {
            let root = roots.get(result.len()).context("excess pair root")?;
            let n = root.rows.len();
            ensure!(
                cursor.len() >= 41 + 12 * n
                    && cursor[..8] == root.seed.to_le_bytes()
                    && cursor[8..40] == root.identity
                    && usize::from(cursor[40]) == n
            );
            let mut eligible = vec![0u16; n];
            let mut beats = vec![0u16; n];
            for (i, src) in cursor[41..41 + 12 * n].chunks_exact(12).enumerate() {
                eligible[i] = u16::from_le_bytes(src[..2].try_into()?);
                beats[i] = u16::from_le_bytes(src[2..4].try_into()?);
                ensure!(
                    beats[i] & !eligible[i] == 0
                        && eligible[i] & (1 << i) == 0
                        && u32::from(eligible[i]) < (1u32 << n)
                );
                ensure!(
                    src[4..8] == root.rows[i].halves[0].to_le_bytes()
                        && src[8..12] == root.rows[i].halves[1].to_le_bytes()
                );
            }
            let rank = ranks(root);
            let mut gaps = vec![[0.; FIELD]; n];
            for i in 0..n {
                for j in i + 1..n {
                    let proposed = proposed(&rank, i, j);
                    ensure!(
                        (eligible[i] & (1 << j) != 0) == proposed
                            && (eligible[j] & (1 << i) != 0) == proposed
                    );
                    let [a, b] =
                        std::array::from_fn(|k| root.rows[i].halves[k] - root.rows[j].halves[k]);
                    let win = proposed && a > 0. && b > 0.;
                    let lose = proposed && a < 0. && b < 0.;
                    ensure!(
                        (beats[i] & (1 << j) != 0) == win && (beats[j] & (1 << i) != 0) == lose
                    );
                    if win || lose {
                        gaps[i][j] = a.signum() * a.abs().min(b.abs());
                        gaps[j][i] = -gaps[i][j];
                    }
                }
            }
            cursor = &cursor[41 + 12 * n..];
            result.push(gaps);
        }
        ensure!(cursor.is_empty());
    }
    ensure!(result.len() == roots.len());
    Ok(result)
}
