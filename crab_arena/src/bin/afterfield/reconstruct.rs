//! Reconstruct the original three searched replies on each published deal.
//! Publish the immutable tape before packing so a packing retry needs no search.
use super::*;
use crab_arena::stream_siblings::{
    SiblingField,
    prefix_tape::{FILE, FieldTape, INNER, PrefixCell},
};
use crab_core::movegen::words::best_klv;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::io::ErrorKind;

fn reconstruct(g: &SiblingField, lex: &Kwg, klv: &Klv) -> Result<(FieldTape, usize, usize)> {
    let view = g.input.view();
    let deals = Deals::new(lex, &view);
    let mut worlds = Vec::new();
    let mut coincide = 0;
    let mut compared = 0;
    for (ordinal, &seed) in g.draws.iter().enumerate() {
        let fork = deals.fork(&deals.sample(seed));
        let mut cells = Vec::new();
        for a in &g.actions {
            let child = fork.play(&Candidate {
                action: a.action,
                score: a.score,
                mean: 0.,
                prior: 0.,
                samples: 0,
            });
            let mut searched = child.searched_prefix(INNER);
            let mut replies = Vec::new();
            let mut fingerprints = (ordinal == 0).then(|| vec![searched.physical_digest()]);
            while replies.len() < 3 {
                let Some((action, score)) = searched.advance(klv) else {
                    break;
                };
                replies.push((action.into(), score));
                if let Some(f) = &mut fingerprints {
                    f.push(searched.physical_digest());
                }
            }
            if ordinal == 0 {
                let mut fast = child.searched_prefix(INNER);
                for _ in 0..3 {
                    if fast.is_terminal() || fast.bag_tiles() == 0 {
                        break;
                    }
                    let best = best_klv(
                        fast.board(),
                        &fast.racks()[fast.next_seat()],
                        fast.bag_tiles(),
                        klv,
                    );
                    fast.play_recorded((best.action, best.score), klv);
                }
                compared += 1;
                coincide += usize::from(searched.physical_digest() == fast.physical_digest());
            }
            let stopped = searched.is_terminal() || searched.bag_tiles() == 0;
            cells.push(PrefixCell {
                stop_ply: if stopped {
                    replies.len() as u64
                } else {
                    u64::MAX
                },
                terminal_at_stop: searched.is_terminal(),
                replies,
                fingerprints,
            });
        }
        worlds.push(cells);
    }
    Ok((
        FieldTape {
            identity: g.identity,
            draws: g.draws.clone(),
            actions: g
                .actions
                .iter()
                .map(|a| (a.action.into(), a.score))
                .collect(),
            worlds,
        },
        coincide,
        compared,
    ))
}

pub(super) fn cached(
    pool: &rayon::ThreadPool,
    lex: &Kwg,
    klv: &Klv,
    fields: &[SiblingField],
    source: &str,
    split: &str,
    root: &Path,
) -> Result<Vec<FieldTape>> {
    let dir = root.join(source).join(split);
    fs::create_dir_all(&dir)?;
    let tape = dir.join(FILE);
    let receipt = dir.join("reconstruction.json");
    if !receipt.exists() {
        let clock = Instant::now();
        let rows = pool.install(|| {
            fields
                .par_iter()
                .map(|g| reconstruct(g, lex, klv))
                .collect::<Result<Vec<_>>>()
        })?;
        let mut temp = tempfile::NamedTempFile::new_in(&dir)?;
        let mut stream = BufWriter::new(temp.as_file_mut());
        let (mut same, mut compared) = (0, 0);
        for (field, a, b) in &rows {
            bincode::serialize_into(&mut stream, field)?;
            same += a;
            compared += b;
        }
        stream.flush()?;
        drop(stream);
        let sha256 = factual::digest(temp.path())?;
        if let Err(e) = temp.persist_noclobber(&tape) {
            if e.error.kind() != ErrorKind::AlreadyExists {
                return Err(e.into());
            }
            ensure!(
                factual::digest(&tape)? == sha256,
                "conflicting reconstructed tape"
            );
        }
        let meta = json!({
            "source_receipt": source, "split": split, "fields": rows.len(), "sha256": sha256,
            "max_replies": 3, "inner_worlds": INNER, "boundary_beyond_horizon": "u64::MAX",
            "ordinal_zero_greedy_identical": same, "ordinal_zero_compared": compared,
            "seconds": clock.elapsed().as_secs_f64()
        });
        let mut r = tempfile::NamedTempFile::new_in(&dir)?;
        r.write_all(&serde_json::to_vec(&meta)?)?;
        if let Err(e) = r.persist_noclobber(&receipt) {
            if e.error.kind() != ErrorKind::AlreadyExists {
                return Err(e.into());
            }
        }
    }
    let info: Value = serde_json::from_slice(&fs::read(receipt)?)?;
    let bytes = fs::read(tape)?;
    ensure!(
        info["source_receipt"] == source
            && info["split"] == split
            && info["max_replies"] == 3
            && info["inner_worlds"] == INNER
            && info["fields"] == fields.len()
            && info["boundary_beyond_horizon"] == "u64::MAX"
            && info["sha256"] == format!("{:x}", Sha256::digest(&bytes)),
        "reconstruction receipt disagrees with source, recipe or tape"
    );
    FieldTape::decode_all(&bytes, fields)
}
