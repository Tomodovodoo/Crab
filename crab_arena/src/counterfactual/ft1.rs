use super::*;
use rayon::prelude::*;
#[allow(clippy::too_many_arguments)]
fn publish(
    all_terminal: bool,
    lex: &Kwg,
    klv: &Klv,
    net: &crab_inference::net2::Net,
    sha: String,
    graph_hash: String,
    table_hash: String,
    source_hash: String,
    split: &str,
    part: usize,
    batch: Vec<(u8, Position)>,
    out: &Path,
    started: Instant,
) -> Result<()> {
    let header = Header {
        split: split.into(), checkpoint_sha256: sha, kwg_sha256: graph_hash, klv_sha256: table_hash,
        continuation: "native wordmap score+KLV, uniform finite hidden world, root mover delta, pre-refill leave".into(),
        worlds: 16, horizon: 4, records: 128,
    };
    fs::create_dir_all(out)?;
    let dest = out.join(format!("{split}-{part:02}.cfc3"));
    ensure!(!dest.exists(), "part already published");
    let tmp = tempfile::tempdir_in(out)?;
    cf_leaf::publish3(
        &tmp.path().join("manifest"),
        &cf_leaf::Manifest {
            header,
            corpus_sha256: source_hash,
            balanced: true,
        },
    )?;
    let mut terminals = BufWriter::new(fs::File::create(tmp.path().join("terminal.jsonl"))?);
    let mut identities = BufWriter::new(fs::File::create(tmp.path().join("roots.jsonl"))?);
    ensure!(batch.len() == 128, "incomplete root batch");
    for (index, (policy, p)) in batch.into_iter().enumerate() {
        let index = index as u32;
        let board = scalar_board(&p.public.board);
        let moves = crab_core::movegen::generate(&lex, &board, &[p.rack], p.bag);
        let scores = crab_inference::net2::Reference::new(&net, &board, &moves)
            .logits(&moves, &p.rack, &p.private, 0);
        ensure!(
            scores.len() == moves.len()
                && scores.iter().enumerate().all(|(i, s)| s.0 as usize == i),
            "unaligned ft1 logits"
        );
        let logits = scores.into_iter().map(|s| s.1).collect::<Vec<_>>();
        let (p, actions, mut r) = ranked_position(&klv, p, &moves, &logits)?;
        let terminal = all_terminal || (split == "train" && index % 8 == 0);
        let spread = p.public.scores[p.public.turn] - p.public.scores[1 - p.public.turn];
        let branches = seeds(r.selection_seed, 16)
            .into_par_iter()
            .map(|seed| {
                let short = rollout(&lex, &klv, &p, &actions, &r, seed, 4, true)?;
                let end = if terminal {
                    Some(rollout(&lex, &klv, &p, &actions, &r, seed, u16::MAX, true)?)
                } else {
                    None
                };
                Ok((short, end))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut leaves = Vec::new();
        let mut kept = Vec::new();
        for (w, ((world, l, k), end)) in branches.into_iter().enumerate() {
            if let Some((full, ends, _)) = end {
                for (j, o) in full.outcomes.iter().enumerate() {
                    let scores = ends[j].scores;
                    ensure!(
                        o.terminal
                            && full.seed == world.seed
                            && o.plies >= world.outcomes[j].plies
                            && (!world.outcomes[j].terminal || *o == world.outcomes[j])
                            && scores[p.public.turn] - scores[1 - p.public.turn] - spread
                                == o.delta,
                        "terminal mismatch"
                    );
                    writeln!(
                        terminals,
                        "{}",
                        serde_json::json!({"game":p.game,"ply":p.ply,"seed":p.seed,"world":w,"world_seed":world.seed,"pick":j,"row":r.picks[j].id,"seat":p.public.turn,"spread":spread,"scores":scores,"terminal":o.delta,"terminal_ply":o.plies})
                    )?;
                }
            }
            r.worlds.push(world);
            leaves.push(l.try_into().unwrap());
            kept.push(k.try_into().unwrap());
        }
        writeln!(
            identities,
            "{}",
            serde_json::json!({"index":index,"seed":p.seed,"game":p.game,"ply":p.ply,"policy_id":policy,"transcript_sha256":p.hash,"terminal_sample":terminal})
        )?;
        let record = cf_leaf::Record3 {
            horizon: Record2 { root: r, leaves },
            kept,
        };

        cf_leaf::publish3(&cf_leaf::part3(tmp.path(), index), &record)?;
    }
    terminals.flush()?;
    identities.flush()?;
    drop(terminals);
    drop(identities);
    cf_leaf::publish3(&tmp.path().join("complete"), &128u32)?;
    let mut reader = cf_leaf::Reader3::open(tmp.path(), split)?;
    while let Some(r) = reader.next_record(&lex)? {
        for w in 0..16 {
            for j in 0..4 {
                ensure!(r.target(w, j, &klv).is_finite(), "invalid target");
            }
        }
    }
    fs::rename(tmp.path(), &dest)?;
    println!(
        "{} 128 roots, 8192 four-ply outcomes, {} terminal outcomes, {:.3}s",
        dest.display(),
        if all_terminal {
            8192
        } else if split == "train" {
            1024
        } else {
            0
        },
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
#[derive(Deserialize)]
struct Campaign {
    /// Absent in the original frozen four-million-seed campaign.
    first_seed: Option<u64>,
    files: Vec<(String, String)>,
    exclude: Vec<u64>,
}

// Root equivalence is stricter than replay identity: two matching boards and
// acting racks count once even if their scores, source games or seats differ.
pub(super) fn campaign(
    searched: bool,
    plan: &Path,
    base: &Path,
    graph: &Path,
    table: &Path,
    checkpoint: &Path,
    expected_sha: &str,
    out: &Path,
) -> Result<()> {
    use std::collections::{HashMap, HashSet};
    let data = fs::read(plan)?;
    let recipe: Campaign = serde_json::from_slice(&data)?;
    let banned: HashSet<_> = recipe.exclude.into_iter().collect();
    let g = fs::read(graph)?;
    let k = fs::read(table)?;
    let lex = Kwg::from_bytes(&g).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&k).map_err(anyhow::Error::msg)?;
    let weights = fs::read(checkpoint)?;
    let sha = hash(&weights);
    ensure!(
        sha.eq_ignore_ascii_case(expected_sha),
        "checkpoint digest mismatch"
    );
    let net = crab_inference::net2::Net::from_bytes(&weights).map_err(anyhow::Error::msg)?;
    let mut seen = HashSet::new();
    let mut seed_split = HashMap::new();
    // Keep the IDs used by the frozen production run.
    let goal = if searched {
        [50048, 2048]
    } else {
        [50048, 1024]
    };
    let mut next = if searched { [0usize, 0] } else { [8usize, 1] };
    let mut totals = [0usize; 2];
    fs::create_dir_all(out)?;
    let mut source_hash = hash(&data);
    let graph_hash = hash(&g);
    let table_hash = hash(&k);
    let mut buffers = [Vec::new(), Vec::new()];
    println!(
        "producer PID {} starting at {} training and {} validation roots",
        std::process::id(),
        totals[0],
        totals[1]
    );
    let file_count = recipe.files.len();
    let first_seed = recipe.first_seed.unwrap_or(4_000_000);
    if searched {
        ensure!(file_count > 0, "empty searched source plan");
    }
    for (index, (file, expected_digest)) in recipe.files.into_iter().enumerate() {
        let path = base.join(&file);
        if searched {
            ensure!(
                file == format!("checkpoint-{index:04}.crabwarm"),
                "unexpected searched shard"
            );
            while !path.try_exists()? {
                std::thread::sleep(std::time::Duration::from_secs(5));
            }
        }
        let digest = hash(&fs::read(&path)?);
        if searched {
            ensure!(
                expected_digest.is_empty() || expected_digest == digest,
                "searched source changed"
            );
            let seal = out.join(format!("source-{index:04}.sha256"));
            if seal.exists() {
                ensure!(
                    cf_leaf::load3::<String>(&seal)? == digest,
                    "sealed source changed"
                );
            } else {
                cf_leaf::publish3(&seal, &digest)?;
            }
            source_hash = hash(format!("{source_hash}/{file}/{digest}").as_bytes());
        } else {
            ensure!(digest == expected_digest, "source changed");
        }
        let mut rows = crab_core::warm::read_observers(&path)?;
        if searched {
            for row in &rows {
                ensure!(
                    row.seed.checked_sub(first_seed).is_some_and(|offset| offset / 16 == index as u64) && matches!(row.policy, 6 | 7),
                    "unexpected source seed or actor"
                );
                ensure!(
                    row.split
                        == match row.seed % 10 {
                            8 => 1,
                            9 => 2,
                            _ => 0,
                        },
                    "unexpected source split"
                );
            }
            rows.shuffle(&mut StdRng::seed_from_u64(first_seed.wrapping_add(index as u64)));
        }
        for row in rows
            .into_iter()
            .filter(|r| r.to_move && !banned.contains(&r.seed))
        {
            let i = row.split as usize;
            ensure!(
                seed_split.insert(row.seed, i).is_none_or(|s| s == i),
                "split leak"
            );
            if i == 2 {
                continue;
            }
            ensure!(i < 2, "invalid source split");
            let quota = if searched {
                goal[i] * (index + 1) / file_count
            } else {
                goal[i]
            };
            if totals[i] + buffers[i].len() >= quota || seen.contains(&(row.board, row.rack)) {
                continue;
            }
            let moves =
                crab_core::movegen::generate(&lex, &row.board, &[row.rack], row.bag as usize);
            if moves.len() < 4 {
                continue;
            }
            seen.insert((row.board, row.rack));
            let game = format!("production/{file}/{}/game-{:02}", row.seed, row.leg);
            let p = observer_position(&row, game, digest.clone());
            buffers[i].push((row.policy, p));
            if buffers[i].len() != 128 {
                continue;
            }
            let split = ["train", "validation"][i];
            let dest = out.join(format!("{split}-{:02}.cfc3", next[i]));
            let batch = std::mem::take(&mut buffers[i]);

            if dest.exists() {
                let mut reader = cf_leaf::Reader3::open(&dest, split)?;
                ensure!(
                    reader.manifest.corpus_sha256 == source_hash
                        && reader.manifest.header.checkpoint_sha256 == sha
                        && reader.manifest.header.kwg_sha256 == graph_hash
                        && reader.manifest.header.klv_sha256 == table_hash
                        && reader.manifest.header.records == 128
                        && reader.manifest.header.horizon == 4
                        && reader.manifest.header.worlds == 16,
                    "production plan mismatch"
                );
                for (_, p) in batch.iter() {
                    let r = reader
                        .next_record(&lex)?
                        .context("missing resumed root")?
                        .horizon
                        .root;
                    ensure!(
                        r.game_id == p.game && r.ply == p.ply && r.rack == p.rack,
                        "resume identity mismatch"
                    );
                }
            } else {
                publish(
                    searched,
                    &lex,
                    &klv,
                    &net,
                    sha.clone(),
                    graph_hash.clone(),
                    table_hash.clone(),
                    source_hash.clone(),
                    split,
                    next[i],
                    batch,
                    out,
                    Instant::now(),
                )?;
            }
            totals[i] += 128;
            next[i] += 1;
            if totals[0] >= goal[0] && totals[1] >= goal[1] {
                return Ok(());
            }
        }
    }
    ensure!(
        totals[0] >= goal[0] && totals[1] >= goal[1],
        "source exhausted: train {}, validation {}",
        totals[0],
        totals[1]
    );
    Ok(())
}
