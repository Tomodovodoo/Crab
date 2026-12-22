//! Replay the physical cutoff on legal candidates, including native boundary branches.
use super::*;
use crab_arena::stream_siblings::{Catalog, SiblingField};
use crab_inference::lane::{PhysicalInput, PhysicalLines};
use searched_root::afterfield::{
    Scorer, Work,
    refills::{Refill, shuffle_refills},
};
use serde_json::Value;
use std::time::Duration;

fn field(g: &SiblingField) -> Vec<Candidate> {
    g.actions
        .iter()
        .map(|a| Candidate {
            action: a.action,
            score: a.score,
            prior: a.anchor,
            mean: 0.,
            samples: 0,
        })
        .collect()
}

fn scalar(
    g: &SiblingField,
    lex: &Kwg,
    klv: &Klv,
    model: &PhysicalLines,
    seed: u64,
    n: usize,
) -> Result<(Vec<f64>, usize, usize)> {
    let view = g.input.view();
    let deals = Deals::new(lex, &view);
    let candidates = field(g);
    let mut means = vec![0.; candidates.len()];
    let mut forwards = 0;
    let mut branches = 0;
    let mut draws = StdRng::seed_from_u64(seed);
    for _ in 0..n {
        let draw = draws.next_u64();
        let world = deals.fork(&deals.sample(draw));
        let mut sampler = StdRng::seed_from_u64(draw ^ 0x106b3fa7da21cc83);
        let replicas = [sampler.next_u64(), sampler.next_u64(), sampler.next_u64()];
        for (i, candidate) in candidates.iter().enumerate() {
            let child = world.play(candidate);
            let mut prefix = child.searched_prefix(8);
            let before = prefix.next_view();
            let reply = prefix.advance(klv);
            let root_value = if let Some((action, score)) =
                reply.filter(|_| !prefix.is_terminal() && prefix.bag_tiles() > 0)
            {
                let obs = PhysicalInput::from_prefix(&prefix, &before, action, score, klv);
                let mut variants = vec![obs.clone()];
                if matches!(action, Action::Place(_)) {
                    variants.extend(replicas.map(|s| shuffle_refills(&obs, klv, s, Refill::Last)));
                }
                let y = model.predict(&variants).map_err(anyhow::Error::msg)?;
                forwards += variants.len();
                branches += 1;
                1. - variants
                    .iter()
                    .zip(y)
                    .map(|(x, p)| model.match_points(x, p))
                    .sum::<f64>()
                    / variants.len() as f64
            } else {
                prefix
                    .boundary_value(lex, klv, Instant::now() + Duration::from_secs(60))
                    .0
            };
            means[i] += root_value / n as f64;
        }
    }
    Ok((means, branches, forwards))
}

pub(super) fn run(
    k: &Path,
    l: &Path,
    one: &Path,
    four: &Path,
    roster: &Path,
    out: &Path,
) -> Result<()> {
    let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    let plan: Value = serde_json::from_slice(&fs::read(roster)?)?;
    let catalog = Path::new(plan["catalog"].as_str().context("catalog")?);
    let ids: HashSet<[u8; 32]> = plan["rows"]
        .as_array()
        .context("roster")?
        .iter()
        .filter(|f| f["band"] == "8-14")
        .map(|f| serde_json::from_value(f["identity"].clone()))
        .collect::<Result<_, _>>()?;
    let catalog = Catalog::open(
        catalog,
        plan["catalog_sha256"].as_str().context("digest")?,
        "dev",
    )?;
    let mut actors = [Scorer::load_cutoff(one)?, Scorer::load_cutoff(four)?];
    let cfg: Value = serde_json::from_slice(&fs::read(four)?)?;
    ensure!(cfg["schema"] == "physical-lines-lowbag-refill-v1");
    let model = PhysicalLines::load(
        &four
            .parent()
            .context("bundle parent")?
            .join(cfg["value"]["file"].as_str().context("weights")?),
    )
    .map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut seen = HashSet::new();
    let mut rows = vec![];
    let mut parity = vec![];
    let mut routes = vec![];
    let first = plan["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["seed"].as_u64().unwrap())
        .min()
        .unwrap();
    for shard in catalog.shards.iter().filter(|s| s.seed_range().end > first) {
        for g in shard
            .read(&lex, &klv, &HashSet::new(), &mut seen)?
            .into_iter()
        {
            let seed = g.seed ^ (u64::from(g.ply) << 32) ^ 0xa7d00c53;
            let view = g.input.view();
            if !(8..=14).contains(&g.input.bag) && routes.is_empty() {
                let until = Instant::now() + Duration::from_secs(90);
                let native = crab_core::player::cutoff::search_deep(
                    &lex, &klv, &view, seed, until, 2, &pool,
                );
                let (picked, work) = actors[1].search(&lex, &klv, &view, seed, until, 2, &pool)?;
                ensure!(
                    picked.action == native.action
                        && picked.score == native.score
                        && picked.rounds == native.rounds
                        && work.root_rows == 0
                        && work.reply_rows == 0
                        && picked.candidates.len() == native.candidates.len()
                        && picked
                            .candidates
                            .iter()
                            .zip(&native.candidates)
                            .all(|(a, b)| {
                                a.action == b.action
                                    && a.score == b.score
                                    && a.samples == b.samples
                                    && a.mean == b.mean
                            }),
                    "outside-band actor diverged from native D6"
                );
                routes.push(json!({"bag":g.input.bag,"identity":g.identity,"candidates":picked.candidates.len(),
                    "worlds":picked.rounds,"root_rows":work.root_rows,"value_rows":work.reply_rows,"matches_native":true}));
            }
            if !ids.contains(&g.identity) {
                continue;
            }
            if routes.len() == 1 {
                let until = Instant::now() + Duration::from_secs(90);
                let (picked, work) = actors[1].search(&lex, &klv, &view, seed, until, 2, &pool)?;
                ensure!(
                    work.root_rows > 0
                        && work.committed_neural > 0
                        && picked.rounds == 2
                        && !work.native_guard_fallback
                        && generate(&lex, &view.board, &[view.rack], usize::from(g.input.bag))
                            .iter()
                            .any(|p| p.action == picked.action && p.score == picked.score),
                    "in-band actor skipped the critic or chose an illegal action"
                );
                routes.push(json!({"bag":g.input.bag,"identity":g.identity,"candidates":picked.candidates.len(),
                    "worlds":picked.rounds,"root_rows":work.root_rows,"value_rows":work.reply_rows,"physical_branches":work.committed_neural}));
            }
            let n = 9;
            let mut times = Vec::new();
            for index in if rows.len() % 2 == 0 { [0, 1] } else { [1, 0] } {
                let mut work = Work::default();
                let start = Instant::now();
                let c = actors[index].cutoff_field(
                    &lex,
                    &klv,
                    &view,
                    field(&g),
                    seed,
                    start + Duration::from_secs(90),
                    n,
                    &pool,
                    &mut work,
                )?;
                let wall = start.elapsed().as_secs_f64();
                ensure!(
                    c.rounds == n
                        && work.committed_neural
                            + work.committed_settlements
                            + work.native_bypasses
                            == n * 4
                );
                times.push(json!({"refills":if index==0 {1}else{4},"seconds":wall,"forwards":work.reply_rows,"physical":work.committed_neural,
                    "settled_or_proved":work.committed_settlements,"unproved":work.native_bypasses,"producer_wait_us":work.producer_wait_us,
                    "consumer_wait_us":work.consumer_wait_us,"generation_us":work.generation_us,"scoring_us":work.scoring_us}));
                if index == 1 && parity.len() < 3 {
                    let (direct, branches, evaluations) =
                        scalar(&g, &lex, &klv, &model, seed, n as usize)?;
                    let mut max_error = 0f64;
                    for (j, a) in g.actions.iter().enumerate() {
                        let actual = c
                            .candidates
                            .iter()
                            .find(|c| c.action == a.action)
                            .context("lost action")?
                            .mean;
                        max_error = max_error.max((actual - direct[j]).abs());
                    }
                    ensure!(
                        branches as u64 == work.committed_neural
                            && evaluations == work.reply_rows
                            && max_error < 0.00025
                    );
                    parity.push(json!({"identity":g.identity,"max_absolute":max_error,"evaluations":evaluations,"physical":branches}));
                }
            }
            rows.push(json!({"seed":g.seed,"identity":g.identity,"bag":g.input.bag,"rows":times}));
        }
    }
    ensure!(rows.len() == ids.len() && !parity.is_empty() && routes.len() == 2);
    fs::write(
        out,
        serde_json::to_vec(
            &json!({"sampled_ctx127":1,"source":factual::digest(roster)?,"worlds_per_field":9,"arms":rows,"scalar_parity":parity,"whole_actor_routes":routes,
        "scope":"Fixed-work four admitted actions, real public searched reply generation, 256-node native boundary and synchronized GPU results. Two CPU rollout workers and a host consumer."}),
        )?,
    )?;
    Ok(())
}
