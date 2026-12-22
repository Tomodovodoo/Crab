//! Short fixed-work D6 self-play. Both seats choose from public views. Each
//! training label is the actual settled spread of a fully replayable game.
use super::*;
use crab_core::{
    Seat,
    player::{View, cutoff},
    referee,
    warm::{self, Game, Turn},
};
use std::time::Duration;

fn play(lex: &Kwg, klv: &Klv, seed: u64, worlds: u16, pool: &rayon::ThreadPool) -> Result<Game> {
    let mut game = referee::Referee::new(seed);
    let mut turns = vec![];
    loop {
        let public = game.observation(Seat::First).public;
        if public.terminal {
            return Ok(Game {
                seed,
                leg: 0,
                split: match seed % 10 {
                    8 => 1,
                    9 => 2,
                    _ => 0,
                },
                final_scores: [public.scores[0].try_into()?, public.scores[1].try_into()?],
                turns,
            });
        }
        let seat = if public.turn == 0 {
            Seat::First
        } else {
            Seat::Second
        };
        let obs = game.observation(seat);
        let view = View::of(&obs);
        let (_, policy_seed) = crab_core::sampling::public_fixed_v2(&obs);
        let (played, score, endgame_exact, budget) = if obs.bag_size == 0 {
            let decision = crab_core::player::training_endgame::choose(lex, klv, &view, 256)?;
            (decision.action, decision.score, decision.exact, 0)
        } else {
            let choice = cutoff::search_deep(
                lex,
                klv,
                &view,
                policy_seed,
                Instant::now() + Duration::from_secs(600),
                u64::from(worlds),
                pool,
            );
            // The guard is outside the work cap. Refuse to publish a truncated decision.
            ensure!(
                choice.rounds == u64::from(worlds)
                    || (choice.candidates.len() == 1 && choice.rounds > 0),
                "short D6 trajectory decision"
            );
            (choice.action, choice.score, false, worlds)
        };
        turns.push(Turn {
            rack: view.rack,
            bag: obs.bag_size.try_into()?,
            scores: [view.scores[0].try_into()?, view.scores[1].try_into()?],
            scoreless: view.scoreless,
            action: played,
            score: score.try_into()?,
            policy: warm::CRAB_V0_SEARCH,
            budget_worlds: budget,
            policy_eligible: false,
            endgame_exact,
        });
        let action = referee::Action::try_from(played).map_err(anyhow::Error::msg)?;
        let scored = game
            .play(action, |w| lex.contains_word(w))
            .map_err(anyhow::Error::msg)?;
        ensure!(scored == score);
    }
}

pub(super) fn generate(
    kwg: &Path,
    leaves: &Path,
    out: &Path,
    first: u64,
    n: usize,
    worlds: u16,
    workers: usize,
) -> Result<()> {
    ensure!(
        first.checked_add(n.try_into()?).is_some()
            && n > 0
            && workers > 0
            && (1..24).contains(&worlds)
    );
    ensure!(factual::digest(kwg)? == factual::GRAPH);
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    fs::create_dir_all(out)?;
    let config = json!({"policy":"native D6 fixed-work value trajectories","first_seed":first,"games":n,"worlds":worlds,"empty_bag":"bounded 256-node spread proof, otherwise static","klv_sha256":factual::digest(leaves)?,"policy_rng":"crab-public-fixed-v2","binary":factual::digest(&std::env::current_exe()?)?});
    let registration = out.join("protocol.json");
    if registration.exists() {
        ensure!(serde_json::from_slice::<serde_json::Value>(&fs::read(&registration)?)? == config);
    } else {
        ensure!(fs::read_dir(out)?.next().is_none());
        fs::File::create_new(registration)?.write_all(&serde_json::to_vec(&config)?)?;
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let mut parts = vec![];
    let start = Instant::now();
    for i in (0..n).step_by(16) {
        let end = (i + 16).min(n);
        let name = format!("d6-{:05}.crabwarm", i / 16);
        let path = out.join(&name);
        let receipt = path.with_extension("json");
        if receipt.exists() {
            let part: serde_json::Value = serde_json::from_slice(&fs::read(receipt)?)?;
            ensure!(
                part["sha256"] == factual::digest(&path)?
                    && part["first_seed"] == first + i as u64
                    && part["games"] == end - i
            );
            parts.push(part);
            continue;
        }
        if out.join("PAUSE").exists() {
            return Ok(());
        }
        let games: Vec<Game> = pool.install(|| {
            (i..end)
                .into_par_iter()
                .map(|j| play(&lex, &klv, first + j as u64, worlds, &pool))
                .collect::<Result<Vec<_>>>()
        })?;
        let mut temp = tempfile::NamedTempFile::new_in(out)?;
        {
            let mut file = BufWriter::new(temp.as_file_mut());
            file.write_all(warm::MIXED_MAGIC)?;
            for g in &games {
                g.write_mixed(&mut file)?;
            }
            file.flush()?;
        }
        let rows = warm::read_observers(temp.path())?;
        ensure!(
            rows.len() == 2 * games.iter().map(|g| g.turns.len()).sum::<usize>()
                && rows.iter().all(|r| !r.policy_eligible)
        );
        let sha = factual::digest(temp.path())?;
        if path.exists() {
            ensure!(factual::digest(&path)? == sha);
        } else {
            temp.persist_noclobber(&path)?;
        }
        let part = json!({"file":name,"sha256":sha,"games":end-i,"first_seed":first+i as u64,"plies":rows.len()/2});
        let mut rec = tempfile::NamedTempFile::new_in(out)?;
        rec.write_all(&serde_json::to_vec(&part)?)?;
        rec.persist_noclobber(receipt)?;
        parts.push(part);
        println!(
            "{}",
            json!({"games":end,"seconds":start.elapsed().as_secs_f64()})
        );
    }
    let manifest = json!({"schema":"afterfield-d6-trajectories-v1","kwg_sha256":factual::GRAPH,"config":config,"shards":parts});
    let path = out.join("manifest.json");
    if path.exists() {
        ensure!(serde_json::from_slice::<serde_json::Value>(&fs::read(path)?)? == manifest);
    } else {
        let mut tmp = tempfile::NamedTempFile::new_in(out)?;
        tmp.write_all(&serde_json::to_vec_pretty(&manifest)?)?;
        tmp.persist_noclobber(path)?;
    }
    Ok(())
}
