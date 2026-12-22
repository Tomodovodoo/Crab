//! Count the branch types behind the complete-field D2 comparison.
use super::*;
use crab_arena::stream_siblings::{Catalog, SiblingField};
use std::time::Duration;

fn counts(field: &SiblingField, lex: &Kwg, klv: &Klv) -> [u64; 4] {
    let view = field.input.view();
    let deals = Deals::new(lex, &view);
    let mut totals = [0; 4];
    for &draw in &field.draws {
        let world = deals.fork(&deals.sample(draw));
        for action in &field.actions {
            let candidate = Candidate {
                action: action.action,
                score: action.score,
                prior: 0.,
                mean: 0.,
                samples: 0,
            };
            let child = world.play(&candidate);
            let mut prefix = child.searched_prefix(8);
            prefix.advance(klv);
            let column = if prefix.is_terminal() {
                0
            } else if prefix.bag_tiles() > 0 {
                1
            } else {
                let until = Instant::now() + Duration::from_secs(60);
                let (_, proved) = prefix.boundary_value(lex, klv, until);
                if proved { 2 } else { 3 }
            };
            totals[column] += 1;
        }
    }
    totals
}

pub(super) fn run(
    k: &Path,
    l: &Path,
    catalog: &Path,
    digest: &str,
    first: u64,
    out: &Path,
) -> Result<()> {
    let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let cat = Catalog::open(catalog, digest, "dev")?;
    let mut seen = HashSet::new();
    let mut rows = vec![];
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    for shard in cat.shards.iter().filter(|s| s.seed_range().end > first) {
        let fields = shard.read(&lex, &klv, &HashSet::new(), &mut seen)?;
        let batch = pool.install(|| {
            fields
                .par_iter()
                .filter(|g| g.seed >= first && (8..=14).contains(&g.input.bag))
                .map(|g| {
                    let counts = counts(g, &lex, &klv);
                    ensure!(counts.iter().sum::<u64>() == 128);
                    Ok(json!({"seed":g.seed,"ply":g.ply,"bag":g.input.bag,
                              "identity":g.identity,"counts":counts}))
                })
                .collect::<Result<Vec<_>>>()
        })?;
        rows.extend(batch);
    }
    fs::write(
        out,
        serde_json::to_vec(&json!({
            "catalog":digest,"depth":2,"sampled_ctx127":1,
            "columns":["actual_terminal","nonempty_native_logistic_or_critic","empty_proved_256","empty_unproved_256"],
            "rows":rows
        }))?,
    )?;
    Ok(())
}
