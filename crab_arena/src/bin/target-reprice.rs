//! Reprice the sibling pairs of a published generation on common worlds in
//! which the opponent holds its actual kept leave, as the producer does.
//! Writes a new raw root; the source is
//! read only. Each pair is also priced a second time and twice on public
//! worlds, so the size of the keep effect can be read against the noise.
use anyhow::{Context, Result, ensure};
use crab_arena::{
    factual,
    gen0::{self, Deal},
    stage2_broker::{Broker, Client},
    stage2_raw::{self, RawGameManifest},
    stage2_tape::{self, price_arms, recorded, seat},
};
use crab_core::{
    klv::Klv,
    movegen::Kwg,
    player::{
        Candidate, View,
        cutoff::{
            self,
            greedy::{Horizon, Slots},
        },
    },
    referee,
};
use crab_inference::spatial::{
    Precision,
    leaf::{LeafCritic, LeafCriticInput, LeafSlots},
};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

fn game(
    dir: &Path,
    out: &Path,
    k: &Kwg,
    l: &Klv,
    slots: &mut Slots<Client<LeafCriticInput>>,
    pool: &rayon::ThreadPool,
    worlds: u64,
) -> Result<Vec<String>> {
    let m: RawGameManifest = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let publish = |deal: &Deal, side: &gen0::Stage2TargetsV1, turns: &serde_json::Value| {
        stage2_raw::publish_with_turns(
            out,
            m.generation,
            deal,
            side,
            &m.actor_checkpoint_sha256,
            &m.producer_binary_sha256,
            m.search_seed,
            Some(turns),
        )
    };
    let mut g = match stage2_tape::replay(dir, k, l) {
        Ok(g) => g,
        Err(e) if format!("{e:#}").contains("late exchange") => {
            // Not replayable: the public labels stay and the manifest says so.
            let (deal, side) = m.shard.read_with_targets(dir)?.pop().context("missing game")?;
            let turns: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("turns.json"))?)?;
            publish(&deal, &side.context("missing targets")?, &turns)?;
            return Ok(Vec::new());
        }
        Err(e) => return Err(e.context(format!("{}", dir.display()))),
    };
    let timing = cutoff::PipelineTiming::default();
    let mut lines = Vec::new();
    for group in &mut g.side.siblings {
        let ply = usize::from(group.root_ply);
        let step = &g.steps[ply];
        let turn = ply % 2;
        let view = View::of(&step.before.observation(seat(turn)));
        let log = &g.turns["turns"][ply]["root_values"];
        let mut arms = Vec::new();
        for i in 0..group.arms.len() {
            let action = recorded(&log["arms"][i]["action"])?.context("unlogged arm")?;
            let score = if action == step.action {
                step.score
            } else {
                let a = referee::Action::try_from(action).map_err(anyhow::Error::msg)?;
                step.before
                    .clone()
                    .play(a, |w| k.contains_word(w))
                    .map_err(anyhow::Error::msg)?
            };
            arms.push(Candidate { action, score, prior: 0., samples: 0, mean: 0. });
        }
        ensure!(arms.len() == 2 && arms[0].action == step.action, "first arm is not the played move");
        let keep = step.keeps[1 - turn].context("sibling group without an opponent leave")?;
        slots.root_exchanges = [step.tape.exchanges[turn], step.tape.exchanges[1 - turn]];
        let seed = log["held_out_seed"].as_u64().context("pricing seed")?;
        let mut price = |keep, salt: u64| {
            price_arms(
                k,
                l,
                &view,
                &arms,
                keep,
                seed ^ salt,
                worlds,
                pool,
                Horizon::Two,
                128,
                slots,
                &timing,
                LeafCriticInput::from_leaf,
            )
        };
        let own = [price(Some(keep), 0x9e6c_63d0_876a_3f6b)?, price(Some(keep), 0x2545_f491_4f6c_dd1d)?];
        let public = [price(None, 0x6a09_e667_f3bc_c908)?, price(None, 0xbb67_ae85_84ca_a73b)?];
        let old = [group.arms[0].root_mp, group.arms[1].root_mp];
        lines.push(format!(
            "{},{ply},{},{},{},{},{},{},{},{},{},{},{},{}",
            g.deal.seed,
            keep.iter().map(|&n| u32::from(n)).sum::<u32>(),
            old[0],
            old[1],
            own[0][0],
            own[0][1],
            own[1][0],
            own[1][1],
            public[0][0],
            public[0][1],
            public[1][0],
            public[1][1],
            step.before.observation(seat(turn)).bag_size
        ));
        for (arm, mp) in group.arms.iter_mut().zip(&own[0]) {
            arm.root_mp = *mp;
        }
        group.common_worlds = worlds as u32;
    }
    let mut turns = g.turns.clone();
    turns["sibling_pricing"] = "opponent-keep".into();
    publish(&g.deal, &g.side, &turns)?;
    Ok(lines)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [graph, leaves, model, raw, out, worlds, workers, csv] = args.as_slice() else {
        anyhow::bail!("target-reprice KWG KLV MODEL RAW_GENERATION_DIR NEW_RAW_ROOT WORLDS WORKERS OUT.csv")
    };
    let (worlds, workers): (u64, usize) = (worlds.parse()?, workers.parse()?);
    ensure!((8..=4096).contains(&worlds) && (1..=16).contains(&workers));
    ensure!(
        factual::digest(Path::new(graph))? == factual::GRAPH
            && factual::digest(Path::new(leaves))? == gen0::KLV_SHA256
    );
    let k = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    k.word_map();
    let l = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let mut dirs: Vec<PathBuf> = fs::read_dir(raw)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.join("manifest.json").is_file())
        .collect();
    dirs.sort();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
    let (broker, clients) = Broker::new(workers, 128).map_err(anyhow::Error::msg)?;
    let net = LeafCritic::load(Path::new(model), Precision::F16).map_err(anyhow::Error::msg)?;
    ensure!(net.is_v2());
    let mut device = LeafSlots::new(net, 128).map_err(anyhow::Error::msg)?;
    device.use_fixed_shape();
    device.prime_workspace().map_err(anyhow::Error::msg)?;
    let next = AtomicUsize::new(0);
    let out = std::path::absolute(out)?;
    let mut lines = Vec::new();
    std::thread::scope(|scope| -> Result<()> {
        let mut threads = Vec::new();
        for client in clients {
            let (next, k, l, pool, dirs, out) = (&next, &k, &l, &pool, &dirs, &out);
            threads.push(scope.spawn(move || -> Result<Vec<String>> {
                let mut slots = Slots::with_slots(client, 2, true).map_err(anyhow::Error::msg)?;
                let mut lines = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(dir) = dirs.get(i) else { break };
                    lines.extend(game(dir, out, k, l, &mut slots, pool, worlds)?);
                }
                Ok(lines)
            }));
        }
        broker.serve(&mut device).map_err(anyhow::Error::msg)?;
        for t in threads {
            lines.extend(t.join().map_err(|_| anyhow::anyhow!("worker panicked"))??);
        }
        Ok(())
    })?;
    lines.sort();
    let mut f = fs::File::create(csv)?;
    writeln!(f, "seed,ply,keep_tiles,old0,old1,keep_a0,keep_a1,keep_b0,keep_b1,public_a0,public_a1,public_b0,public_b1,bag")?;
    for line in &lines {
        writeln!(f, "{line}")?;
    }
    println!("{}", serde_json::json!({"games":dirs.len(),"groups":lines.len(),"worlds":worlds}));
    Ok(())
}
