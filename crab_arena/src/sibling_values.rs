//! Reprice two recorded moves on common worlds using the playing hybrid.
//! Only the referee sees the original deal. Search samples from the mover's view.
use super::{decision_ruler::Move, hash, spatial_leaf::Actor};
use anyhow::{Result, ensure};
use crab_core::{Rack, Seat, klv::Klv, movegen::Kwg, player::View, referee::Referee};
use serde::Deserialize;
use serde_json::json;
use std::{
    fs,
    io::{Write, stdout},
    path::PathBuf,
    time::{Duration, Instant},
};

#[derive(Deserialize)]
struct File {
    path: PathBuf,
    sha256: String,
}
impl File {
    fn read(&self) -> Result<Vec<u8>> {
        let bytes = fs::read(&self.path)?;
        ensure!(hash(&bytes) == self.sha256, "changed asset {:?}", self.path);
        Ok(bytes)
    }
}
#[derive(Deserialize)]
struct Job {
    kwg: File,
    klv: File,
    model: File,
    roots: Vec<Root>,
}
#[derive(Deserialize)]
struct Root {
    source: u64,
    seed: u64,
    bag: usize,
    rack: Rack,
    prefix: Vec<(Move, i32)>,
    arms: [(Move, i32); 2],
    worlds: u64,
    search_seed: u64,
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [path] = args else {
        anyhow::bail!("sibling-values JOB.json")
    };
    let job: Job = serde_json::from_slice(&fs::read(path)?)?;
    let lex = Kwg::from_bytes(&job.kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&job.klv.read()?).map_err(anyhow::Error::msg)?;
    job.model.read()?;
    ensure!(std::env::var_os("CRAB_SPATIAL_LEAF_MODEL").map(PathBuf::from) == Some(job.model.path));
    let mut actor = Actor::load_hybrid()?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
    let mut out = stdout().lock();
    for r in job.roots {
        ensure!(r.bag >= 15 && r.worlds > 0 && r.worlds % 64 == 0 && r.arms[0].0 != r.arms[1].0);
        let mut game = Referee::new(r.seed);
        let action = |mv: Move| {
            crab_core::referee::Action::try_from(crab_core::movegen::Action::from(mv))
                .map_err(anyhow::Error::msg)
        };
        for (mv, score) in &r.prefix {
            ensure!(
                game.play(action(*mv)?, |w| lex.contains_word(w)) == Ok(*score),
                "illegal prefix {}",
                r.source
            );
        }
        for (mv, score) in r.arms {
            ensure!(
                game.clone().play(action(mv)?, |w| lex.contains_word(w)) == Ok(score),
                "illegal sibling {}",
                r.source
            );
        }
        let seat = if r.prefix.len() % 2 == 0 {
            Seat::First
        } else {
            Seat::Second
        };
        let obs = game.observation(seat);
        ensure!(
            obs.bag_size == r.bag && obs.own.rack == r.rack,
            "wrong observation {}",
            r.source
        );
        let view = View::of(&obs);
        actor.set_playing_depth(r.bag);
        actor.finalists = Some(r.arms.iter().map(|x| x.0.into()).collect());
        let start = Instant::now();
        let (choice, trace) = actor.turn(
            &lex,
            &klv,
            &view,
            obs.public,
            r.search_seed,
            start + Duration::from_secs(600),
            r.worlds / 64,
            &workers,
            None,
        )?;
        ensure!(
            choice.rounds == r.worlds && choice.candidates.len() == 2,
            "incomplete pair {}",
            r.source
        );
        let mut values = [0.; 2];
        for (v, (mv, points)) in values.iter_mut().zip(r.arms) {
            let c = choice
                .candidates
                .iter()
                .find(|c| c.action == mv.into())
                .ok_or_else(|| anyhow::anyhow!("missing sibling"))?;
            ensure!(c.samples == r.worlds && c.score == points && c.mean.is_finite());
            *v = c.mean;
        }
        writeln!(
            out,
            "{}",
            json!({"source":r.source,"seed":r.search_seed,"worlds":choice.rounds,"values":values,"trace":trace,"ms":start.elapsed().as_millis(),"model":job.model.sha256})
        )?;
        out.flush()?;
    }
    Ok(())
}
