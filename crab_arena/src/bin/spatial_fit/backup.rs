use super::*;
use crab_core::{
    klv::Klv,
    player::{
        Candidate, FixedObjective, search_fixed_scored,
        searched_settlement::{Deals, Fork},
        shortlist,
    },
};
use crab_inference::spatial::distribution::OutcomeInput;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

enum Leaf {
    Value(f32),
    After(OutcomeInput),
}

fn decision(f: &Fork<'_>, lex: &Kwg, klv: &Klv, searched: bool, ply: u64) -> Result<Candidate> {
    let v = f.reply_view().context("decision at terminal")?;
    let menu = shortlist(lex, klv, &v, if searched { 8 } else { 1 });
    if !searched {
        return menu.into_iter().next().context("empty menu");
    }
    let choice = search_fixed_scored(
        lex,
        klv,
        &v,
        16,
        2,
        0x657870657274 + ply,
        menu,
        FixedObjective::MatchExpectation,
    );
    choice
        .candidates
        .into_iter()
        .find(|c| c.action == choice.action)
        .context("missing selected reply")
}
fn settled(f: &Fork<'_>) -> Option<Leaf> {
    f.terminal_spread()
        .map(|v| Leaf::Value((v.signum() + 1) as f32 * 0.5))
}
fn continuation(f: &Fork<'_>, lex: &Kwg, klv: &Klv, searched: bool) -> Result<Leaf> {
    if let Some(leaf) = settled(f) {
        return Ok(leaf);
    }
    let after_reply = f.play(&decision(f, lex, klv, searched, 0)?);
    if let Some(leaf) = settled(&after_reply) {
        return Ok(leaf);
    }
    let own = decision(&after_reply, lex, klv, searched, 1)?;
    let after_own = after_reply.play(&own);
    if let Some(leaf) = settled(&after_own) {
        return Ok(leaf);
    }
    let view = after_reply
        .reply_view()
        .context("missing returning mover")?;
    // The corpus excludes scoreless>=5. Use the native remainder on those rare
    // out-of-support states. Starting bag >=30 keeps all other queries in range.
    if view.scoreless >= 5 {
        return Ok(Leaf::Value(after_own.cutoff(klv, 2) as f32));
    }
    Ok(Leaf::After(OutcomeInput::new(lex, &view, &own)))
}

pub fn run(args: &[String]) -> Result<()> {
    let [kwg, leaves, release, weights, worlds, workers, out] = args else {
        anyhow::bail!(
            "distribution-backup KWG KLV SEARCHED_DEV CHECKPOINT OUTER_DEALS WORKERS NEW_JSONL"
        )
    };
    let worlds: usize = worlds.parse()?;
    let workers: usize = workers.parse()?;
    ensure!(worlds >= 2 && worlds <= 256 && workers > 0);
    let dir = Path::new(release);
    let mut roots = vec![];
    let plan = searched_root::read(dir, |g| {
        if g.bag >= 30 {
            roots.push(g);
        }
        Ok(())
    })?;
    ensure!(
        plan["split"] == "dev"
            && plan["klv"] == factual::digest(leaves.as_ref())?
            && factual::digest(kwg.as_ref())? == factual::GRAPH
    );
    let lex = text(Kwg::from_bytes(&fs::read(kwg)?))?;
    let klv = text(Klv::from_bytes(&fs::read(leaves)?))?;
    let mut net = text(Net::load(weights.as_ref(), Precision::F16))?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let mut log = std::io::BufWriter::new(fs::File::create_new(out)?);
    writeln!(
        log,
        "{}",
        json!({"schema":"searched-distribution-backup-v1","roots":roots.len(),"worlds":worlds,"teacher_field":8,"inner_worlds":16,"release":factual::digest(&dir.join("release.json"))?,"checkpoint":factual::digest(weights.as_ref())?,"columns":["native_four","greedy_backup","searched_backup"]})
    )?;
    for g in roots {
        let (v, cs) = g.view_and_candidates()?;
        let deals = Deals::new(&lex, &v);
        let start = Instant::now();
        let branches = pool.install(|| {
            (0..worlds)
                .into_par_iter()
                .map(|w| -> Result<_> {
                    let mut key = Sha256::new();
                    key.update(b"crab-three-ply-bootstrap-v1");
                    key.update(g.identity);
                    key.update((w as u64).to_le_bytes());
                    let seed = u64::from_le_bytes(key.finalize()[..8].try_into()?);
                    let fork = deals.fork(&deals.sample(seed));
                    cs.iter()
                        .map(|c| {
                            let f = fork.play(c);
                            Ok((
                                f.cutoff(&klv, 4),
                                [
                                    continuation(&f, &lex, &klv, false)?,
                                    continuation(&f, &lex, &klv, true)?,
                                ],
                            ))
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let generation_ms = start.elapsed().as_secs_f64() * 1000.;
        let inputs: Vec<_> = branches
            .iter()
            .flatten()
            .flat_map(|(_, leaves)| leaves)
            .filter_map(|l| match l {
                Leaf::After(x) => Some(x),
                _ => None,
            })
            .collect();
        let num = inputs.len();
        let mut predicted = vec![];
        for batch in inputs.chunks(64) {
            predicted.extend(
                text(net.outcome_batch(batch, None))?
                    .into_iter()
                    .map(|p| p[3]),
            );
        }
        ensure!(predicted.iter().all(|x| x.is_finite()));
        let mut pred = predicted.into_iter();
        let rows: Vec<Vec<_>> = branches
            .into_iter()
            .map(|pair| {
                pair.into_iter()
                    .map(|(native, leaves)| {
                        let y = leaves.map(|l| match l {
                            Leaf::After(_) => pred.next().unwrap(),
                            Leaf::Value(y) => y,
                        });
                        [native, f64::from(y[0]), f64::from(y[1])]
                    })
                    .collect()
            })
            .collect();
        ensure!(pred.next().is_none());
        writeln!(
            log,
            "{}",
            json!({"seed":g.seed,"identity":g.identity,"bag":g.bag,"gpu_rows":num,"generation_ms":generation_ms,"total_ms":start.elapsed().as_secs_f64()*1000.,"samples":rows})
        )?;
        log.flush()?;
    }
    Ok(())
}
