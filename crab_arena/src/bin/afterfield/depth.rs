//! Calibration on real cutoff leaves. The opening is shared across depths and
//! siblings. From each priced leaf both seats search from their own views.
use super::*;
use crab_core::{movegen::Prepared, player::searched_settlement::Policy};
use sha2::{Digest, Sha256};

// seed, identity, opening, sibling, depth, root bag, signed settled spread,
// public anchor, last-mover margin, packed public afterboard.
const PREFIX: usize = 8 + 32 + 4 + 2 + 4 + 4;
const SIZE: usize = PREFIX + Observation::PACKED;

pub(super) fn materialize(k: &Path, l: &Path, source: &Path, out: &Path) -> Result<()> {
    let plan: serde_json::Value = serde_json::from_slice(&fs::read(source.join("plan.json"))?)?;
    ensure!(
        plan["split"] == "dev"
            && plan["klv"] == factual::digest(l)?
            && factual::digest(k)? == factual::GRAPH
    );
    let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    fs::create_dir_all(out)?;
    let mut temp = tempfile::NamedTempFile::new_in(out)?;
    let mut total = [0usize; 2];
    let mut roots = 0;
    searched_root::read(source, |g| {
        let (v, siblings) = g.view_and_candidates()?;
        let deals = Deals::new(&lex, &v);
        let mut rng = StdRng::from_seed(
            Sha256::digest([b"square/depth-calibration-v1".as_slice(), &g.identity].concat())
                .into(),
        );
        let openings: [_; 4] = std::array::from_fn(|_| deals.sample(rng.next_u64()));
        let parts = openings
            .par_iter()
            .enumerate()
            .map(|(i, deal)| -> Result<Vec<(usize, Vec<u8>)>> {
                let mut rows = vec![];
                for (j, sibling) in siblings.iter().enumerate() {
                    let mut state = deals.fork(deal).play(sibling);
                    for ply in 2..=4 {
                        let Some(before) = state.reply_view() else {
                            break;
                        };
                        let (action, score) =
                            state.static_reply(&klv).context("missing legal reply")?;
                        state = state.play(&Candidate {
                            action,
                            score,
                            prior: 0.,
                            mean: 0.,
                            samples: 0,
                        });
                        let Some(after) = state.reply_view() else {
                            break;
                        };
                        let bag = |v: &crab_core::player::View| {
                            v.unseen.iter().map(|&n| usize::from(n)).sum::<usize>()
                                - v.opponent_rack_size
                        };
                        if ply == 3 || bag(&before) < 8 || before.scoreless >= 5 || bag(&after) == 0
                        {
                            continue;
                        }
                        let board = Prepared::new(&lex, &after.board);
                        let (obs, anchor, margin) =
                            crab_arena::searched_root::afterfield::square_leaf(
                                &klv, &before, action, score, &board,
                            )?;
                        let actual_rack = after.rack.iter().map(|&n| usize::from(n)).sum::<usize>();
                        ensure!(actual_rack == before.opponent_rack_size && actual_rack > 0);
                        let spread = -state
                            .settle(&klv, Policy::Searched, 8, 8192)
                            .map_err(anyhow::Error::msg)?
                            .spread;
                        let mut row = Vec::with_capacity(SIZE);
                        row.extend(g.seed.to_le_bytes());
                        row.extend(g.identity);
                        row.extend([i as u8, j as u8, ply, g.bag]);
                        row.extend(i16::try_from(spread)?.to_le_bytes());
                        row.extend(anchor.to_le_bytes());
                        row.extend(margin.to_le_bytes());
                        obs.pack(&mut row);
                        ensure!(
                            row.len() == SIZE
                                && row[PREFIX + 2700 + 96 * 4..PREFIX + 2700 + 123 * 4]
                                    .iter()
                                    .all(|b| *b == 0)
                        );
                        rows.push((usize::from(ply / 2 - 1), row));
                    }
                }
                Ok(rows)
            })
            .collect::<Result<Vec<_>>>()?;
        for (d, row) in parts.into_iter().flatten() {
            temp.write_all(&row)?;
            total[d] += 1;
        }
        roots += 1;
        Ok(())
    })?;
    ensure!(roots == 512 && total.iter().all(|n| *n > 0));
    temp.flush()?;
    let digest = factual::digest(temp.path())?;
    temp.persist_noclobber(out.join("rows.bin"))?;
    let receipt = json!({"schema":"square-depth-calibration-v1","source":factual::digest(&source.join("release.json"))?,
        "producer":factual::digest(&std::env::current_exe()?)?, "roots":roots, "openings_per_root":4, "siblings":2,
        "counts_depth_2_4":total,"nonzero_public_rack_rows":0,"nonempty_physical_rack_rows":total,
        "sha256":digest,"row_size":SIZE});
    fs::File::create_new(out.join("manifest.json"))?
        .write_all(&serde_json::to_vec_pretty(&receipt)?)?;
    Ok(())
}

pub(super) fn predict(dir: &Path, weights: &Path, out: &Path) -> Result<()> {
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let path = dir.join("rows.bin");
    ensure!(
        manifest["schema"] == "square-depth-calibration-v1"
            && manifest["sha256"] == factual::digest(&path)?
    );
    let raw = fs::read(path)?;
    ensure!(raw.len() % SIZE == 0);
    let model = factual::digest(weights)?;
    let mut scorer = crab_inference::lane::SearchedScorer::load_afterfield(weights)
        .map_err(anyhow::Error::msg)?;
    let mut file =
        tempfile::NamedTempFile::new_in(out.parent().context("expected output directory")?)?;
    for batch in raw.chunks(128 * SIZE) {
        let x = batch
            .chunks_exact(SIZE)
            .map(|r| Observation::unpack(&r[PREFIX..]))
            .collect::<Result<Vec<_>, _>>()
            .map_err(anyhow::Error::msg)?;
        let mut y = vec![];
        scorer.predict(&x, &mut y).map_err(anyhow::Error::msg)?;
        ensure!(y.len() == x.len() * OUTPUT);
        for (r, logits) in batch.chunks_exact(SIZE).zip(y.chunks_exact(OUTPUT)) {
            let anchor = f32::from_le_bytes(r[46..50].try_into()?);
            let margin = i32::from_le_bytes(r[50..54].try_into()?);
            let p = crab_inference::lane::square_match_points(logits, anchor, margin);
            let row = json!({"seed":u64::from_le_bytes(r[..8].try_into()?),"identity":&r[8..40],"opening":r[40],"sibling":r[41],"depth":r[42],"bag":r[43],"last_mover_spread":i16::from_le_bytes(r[44..46].try_into()?),"anchor":1./(1.+(-anchor).exp()),"mp":p,"model":model,"source":manifest["sha256"]});
            writeln!(file, "{row}")?;
        }
    }
    file.persist_noclobber(out)?;
    Ok(())
}
