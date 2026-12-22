use super::*;
use anyhow::Context;
use crab_arena::cf_leaf::Reader3;
use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::collections::HashMap;

pub(crate) fn run(args: &[String]) -> Result<()> {
    let preflight = args.first().is_some_and(|arg| arg == "--preflight");
    let args = if preflight { &args[1..] } else { args };
    let [source, roots, graph, table, a, b, out] = args else {
        anyhow::bail!("paired-search SOURCE ROOTS KWG KLV2 SCALED FT1 OUTPUT")
    };
    let capture = std::env::var_os("CRAB_FORK_OUTPUT").map(std::path::PathBuf::from);
    if let Some(dir) = &capture {
        fs::create_dir_all(dir)?;
    }
    let src = Path::new(source);
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(src.join("manifest.json"))?)?;
    let g = fs::read(graph)?;
    let k = fs::read(table)?;
    ensure!(
        manifest["kwg_sha256"] == hash(&g) && manifest["config"]["klv_sha256"] == hash(&k),
        "resource hash mismatch"
    );
    let lex = Kwg::from_bytes(&g).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&k).map_err(anyhow::Error::msg)?;
    let net =
        |p: &String| crab_inference::net2::Net::load(Path::new(p)).map_err(anyhow::Error::msg);
    let models = Checkpoints {
        objective: FixedObjective::Spread,
        rng: PolicyRng::from_source(&manifest["config"], false)?,
        nets: [net(a)?, net(b)?],
        hashes: [hash(&fs::read(a)?), hash(&fs::read(b)?)],
        rounds: 16,
        plies: 2,
    };
    ensure!(
        manifest["config"]["checkpoint_sha256"] == json!(models.hashes)
            && manifest["config"]["search"]["rounds"] == 16
            && manifest["config"]["search"]["continuation_plies"] == 2,
        "wrong searched source"
    );
    fs::create_dir_all(out)?;
    for dir in std::iter::once(Path::new(out)).chain(capture.as_deref()) {
        let stamp = dir.join("paired-source.json");
        let identity = json!({"source_sha256":hash(&fs::read(src.join("manifest.json"))?), "policy":manifest["config"]["policy"],"policy_rng":manifest["config"]["policy_rng"]});
        if stamp.exists() {
            let saved: serde_json::Value = serde_json::from_slice(&fs::read(stamp)?)?;
            ensure!(saved == identity, "paired output belongs to another source");
        } else {
            ensure!(
                models.rng == PolicyRng::Legacy || fs::read_dir(dir)?.next().is_none(),
                "v2 paired output requires an empty or matching directory"
            );
            publish_json(&stamp, &identity)?;
        }
    }
    let mut files = HashMap::new();
    let mut checked = false;
    for part in 0..391 {
        for split in ["train", "validation"] {
            if split == "validation" && part >= 16 {
                continue;
            }
            let name = format!("{split}-{part:02}");
            let dest = Path::new(out).join(format!("{name}.jsonl"));
            let mut reader = Reader3::open(&Path::new(roots).join(format!("{name}.cfc3")), split)?;
            let mut jobs = Vec::new();
            while let Some((rec, picks)) = reader.next_with_moves(&lex)? {
                let r = rec.horizon.root;
                let components: Vec<_> = r.game_id.split('/').collect();
                ensure!(
                    components.len() == 4 && components[0] == "production",
                    "bad source game ID"
                );
                let file = components[1].to_owned();
                let leg = components[3]
                    .strip_prefix("game-")
                    .context("leg")?
                    .parse::<u8>()?;
                if !files.contains_key(&file) {
                    let path = src.join(&file);
                    let digest = hash(&fs::read(&path)?);
                    ensure!(
                        manifest["shards"]
                            .as_array()
                            .context("shards")?
                            .iter()
                            .any(|s| s["file"] == file && s["sha256"] == digest),
                        "unknown shard"
                    );
                    files.insert(file.clone(), (digest, warm::read(&path)?));
                }
                ensure!(files[&file].0 == r.transcript_sha256, "wrong source");
                jobs.push((r, picks, file, leg));
            }
            if dest.exists() {
                let lines = fs::read_to_string(&dest)?;
                ensure!(lines.lines().count() == jobs.len(), "incomplete sidecar");
                for (line, (r, _, _, _)) in lines.lines().zip(&jobs) {
                    let v: serde_json::Value = serde_json::from_str(line)?;
                    ensure!(
                        v["game"] == r.game_id
                            && v["ply"] == r.ply
                            && v["checkpoint_sha256"] == json!(models.hashes)
                            && v.get("policy_rng") == manifest["config"].get("policy_rng"),
                        "resume mismatch"
                    );
                }
                continue;
            }
            let observe = |(r, picks, file, leg): &(_, _, _, _),
                           control: bool|
             -> Result<(serde_json::Value, Vec<u8>, usize)> {
                let r: &crab_arena::cf_shard::Record = r;
                let picks: &[crab_core::movegen::PackedMove; 4] = picks;
                let leg: u8 = *leg;
                let rows = &files[file].1;
                let mut source = warm::opening(r.game_seed, leg, false)?;
                let mut encoded = Vec::new();
                let mut count = 0;
                let mut selected = None;
                for row in rows
                    .iter()
                    .filter(|x| x.seed == r.game_seed && x.leg == leg)
                {
                    if row.ply as u32 == r.ply {
                        let obs = source.observation(actor(r.seat as usize));
                        ensure!(
                            obs.public.turn == r.seat as usize
                                && r.board == scalar_board(&obs.public.board)
                                && obs.own.rack == r.rack
                                && obs.public.scores == r.scores
                                && obs.public.scoreless == r.scoreless
                                && obs.bag_size == r.bag as usize,
                            "root mismatch"
                        );
                        let legal = crab_core::movegen::generate(
                            &lex,
                            &row.board,
                            &[row.rack],
                            obs.bag_size,
                        );
                        let base = legal
                            .iter()
                            .position(|m| m.action == row.action)
                            .context("missing baseline")?;
                        let eligible: Vec<_> = picks
                            .iter()
                            .enumerate()
                            .filter(|(_, m)| m.action != row.action)
                            .collect();
                        let mut h = Sha256::new();
                        h.update(b"paired-quartet-uniform-v1");
                        h.update(row.board);
                        h.update(row.rack);
                        let mut rng = StdRng::from_seed(h.finalize().into());
                        let (j, m) = eligible[rng.gen_range(0..eligible.len())];
                        let mut alt = source.clone();
                        let forced = if control { row.action } else { m.action };
                        let raw = play(&lex, &mut alt, forced)?;
                        let capture_game = capture.is_some() && !control;
                        let mut turns = Vec::new();
                        if capture_game {
                            for x in rows.iter().filter(|x| {
                                x.seed == r.game_seed && x.leg == leg && x.ply <= row.ply
                            }) {
                                let root = x.ply == row.ply;
                                turns.push(Turn {
                                    budget_worlds: 0,
                                    policy_eligible: false,
                                    endgame_exact: false,
                                    rack: x.rack,
                                    bag: x.bag,
                                    scores: x.scores,
                                    scoreless: x.scoreless,
                                    action: if root { forced } else { x.action },
                                    score: if root { raw.try_into()? } else { x.score },
                                    policy: x.policy,
                                });
                            }
                        }
                        let mut ply = r.ply as u64 + 1;
                        while !alt.observation(Seat::First).public.terminal {
                            let choice =
                                checkpoint_choice(&lex, &klv, &alt, &models, r.game_seed, leg, ply);
                            if control {
                                ensure!(
                                    rows.iter().any(|x| x.seed == r.game_seed
                                        && x.leg == leg
                                        && u64::from(x.ply) == ply
                                        && x.action == choice.action),
                                    "unchanged branch diverged at ply {ply}"
                                );
                            }
                            if capture_game {
                                let seat = alt.observation(Seat::First).public.turn;
                                let obs = alt.observation(actor(seat));
                                let view = View::of(&obs);
                                turns.push(Turn {
                                    budget_worlds: 0,
                                    policy_eligible: false,
                                    endgame_exact: false,
                                    rack: view.rack,
                                    bag: obs.bag_size as u8,
                                    scores: view.scores.map(|v| v as i16),
                                    scoreless: obs.public.scoreless,
                                    action: choice.action,
                                    score: choice.score.try_into()?,
                                    policy: warm::CHECKPOINT_A + ((seat as u8) ^ leg),
                                });
                                count += 1;
                            }
                            play(&lex, &mut alt, choice.action)?;
                            ply += 1;
                        }
                        if capture_game {
                            Game {
                                seed: r.game_seed,
                                leg,
                                split: row.split,
                                final_scores: alt
                                    .observation(Seat::First)
                                    .public
                                    .scores
                                    .map(|v| v as i16),
                                turns,
                            }
                            .write_replay(&mut encoded, Some(row.ply))?;
                        }
                        selected = Some((
                            base,
                            j,
                            eligible.len(),
                            alt.observation(Seat::First).public.scores,
                        ));
                    }
                    ensure!(
                        play(&lex, &mut source, row.action)? == i32::from(row.score),
                        "baseline replay score"
                    );
                }
                let end = source.observation(Seat::First).public;
                let (base, j, n, alt) = selected.context("missing root")?;
                let seat = r.seat as usize;
                let truth = rows
                    .iter()
                    .find(|x| x.seed == r.game_seed && x.leg == leg && x.ply as u32 == r.ply)
                    .unwrap();
                ensure!(
                    end.terminal
                        && end.scores[seat] - end.scores[1 - seat] == i32::from(truth.spread)
                        && (!control || end.scores == alt),
                    "terminal replay mismatch"
                );
                let points =
                    |scores: [i32; 2]| (1 + (scores[seat] - scores[1 - seat]).signum()) as f32 / 2.;
                let mut record = json!({"game":r.game_id,"seed":r.game_seed,"leg":leg,"ply":r.ply,"seat":seat,"split":split,"checkpoint_sha256":models.hashes,"baseline_row":base,"challenger_row":r.picks[j].id,"challenger_probability":1./n as f64,"challenger_probability_conditioning":"uniform among picks in the recorded quartet whose action differs from the recorded played move","eligible_challengers":n,"source_cfc3_part":format!("{name}.cfc3"),"challenger_pick":j,"quartet":r.picks,"baseline_scores":end.scores,"challenger_scores":alt,"baseline_points":points(end.scores),"challenger_points":points(alt)});
                if let Some(rng) = manifest["config"].get("policy_rng") {
                    record["policy_rng"] = rng.clone();
                }
                Ok((record, encoded, count))
            };
            if !checked {
                observe(jobs.first().context("empty part")?, true)?;
                if preflight {
                    println!(
                        "unchanged searched trajectory matched for {} ply {}",
                        jobs[0].0.game_id, jobs[0].0.ply
                    );
                    return Ok(());
                }
                checked = true;
            }
            let started = Instant::now();
            let records = jobs
                .par_iter()
                .map(|j| observe(j, false))
                .collect::<Result<Vec<_>>>()?;
            let mut tmp = tempfile::NamedTempFile::new_in(out)?;
            if let Some(dir) = &capture {
                let mut side = tempfile::NamedTempFile::new_in(dir)?;
                side.write_all(warm::FORK_MAGIC)?;
                for (_, bytes, _) in &records {
                    side.write_all(bytes)?;
                }
                let path = dir.join(format!("{name}.crabwarm"));
                if path.exists() {
                    ensure!(
                        fs::read(&path)? == fs::read(side.path())?,
                        "fork resume mismatch"
                    );
                } else {
                    side.persist_noclobber(path)?;
                }
                println!(
                    "{name}: {} continuation decisions",
                    records.iter().map(|r| r.2).sum::<usize>()
                );
            }
            for (record, _, _) in records {
                writeln!(tmp, "{record}")?;
            }
            tmp.persist_noclobber(&dest)?;
            println!(
                "{name}: {} paired observations in {:.3}s",
                jobs.len(),
                started.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}
