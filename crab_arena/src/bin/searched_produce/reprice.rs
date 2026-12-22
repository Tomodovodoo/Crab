use super::*;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

#[derive(Deserialize)]
struct Arm {
    seed: u64,
    root_ply: u16,
    root_seat: usize,
    root_bag: usize,
    rank: usize,
    action: Option<ActionRecord>,
    played: bool,
    searched_mp: f64,
    worlds: usize,
    final_spread: i32,
    row: Row,
}

fn read(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let (a, worlds) = match args {
        [a @ .., opt, n] if opt == "--worlds" => (a, n.parse::<usize>()?),
        a => (a, 2048),
    };
    let [wave, out] = a else {
        anyhow::bail!("searched-produce --reprice-g6 WAVE OUTPUT [--worlds N]")
    };
    ensure!(worlds >= 2);
    let wave = Path::new(wave);
    let receipt = read(&wave.join("generation.json"))?;
    let teacher = read(&wave.join("teacher.json"))?;
    let net = Path::new(
        teacher["checkpoint"]
            .as_str()
            .context("missing checkpoint")?,
    );
    ensure!(
        receipt["checkpoint"] == factual::digest(net)?
            && teacher["sha256"] == receipt["checkpoint"]
    );
    let graph = PathBuf::from(std::env::var("CRAB_KWG")?);
    let klv = PathBuf::from(std::env::var("CRAB_KLV")?);
    ensure!(
        factual::digest(&graph)? == factual::GRAPH && factual::digest(&klv)? == gen0::KLV_SHA256
    );
    let k = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let l = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let mut dirs = fs::read_dir(wave.join("raw"))?.collect::<std::io::Result<Vec<_>>>()?;
    dirs.retain(|d| d.file_name().to_string_lossy().starts_with("game-"));
    dirs.sort_by_key(|d| d.file_name());
    ensure!(receipt["games"] == dirs.len(), "wave roster count mismatch");
    let out = Path::new(out);
    fs::create_dir_all(out)?;
    let provenance = json!({"rule":"g6-static-natural-terminal-or-net-v1","worlds":worlds,"checkpoint":teacher["sha256"],
        "generation_sha256":factual::digest(&wave.join("generation.json"))?,"binary":factual::digest(&std::env::current_exe()?)?});
    let stop = PathBuf::from(std::env::var("CRAB_SCORER_STOP_FILE")?);
    ensure!(!stop.exists(), "stop file present");
    gen0::pin_workstation()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
    let mut slots = LeafSlots::new(
        LeafCritic::load(net, Precision::F16).map_err(anyhow::Error::msg)?,
        128,
    )
    .map_err(anyhow::Error::msg)?;
    slots.use_fixed_shape();
    for dir in dirs {
        ensure!(!stop.exists(), "stop requested");
        let p = dir.path();
        let manifest = read(&p.join("manifest.json"))?;
        let seed = manifest["seed"].as_u64().context("source seed")?;
        ensure!(
            manifest["checkpoint"] == teacher["sha256"]
                && manifest["rows_sha256"] == factual::digest(&p.join("searched.jsonl"))?
                && manifest["turns_sha256"] == factual::digest(&p.join("turns.jsonl"))?
        );
        let header = json!({"settings":provenance,"seed":seed,"source_seed":manifest["entry"]["source_seed"].as_u64().unwrap_or(seed),"manifest_sha256":factual::digest(&p.join("manifest.json"))?});
        let target = out.join(format!("game-{seed}.jsonl"));
        if target.exists() {
            ensure!(
                serde_json::from_str::<Value>(
                    &BufReader::new(fs::File::open(target)?)
                        .lines()
                        .next()
                        .context("empty sidecar")??
                )? == header,
                "different existing sidecar"
            );
            continue;
        }
        let tmp = tempfile::NamedTempFile::new_in(out)?;
        let mut writer = BufWriter::new(tmp.as_file());
        writeln!(writer, "{header}")?;
        let mut groups = BTreeMap::<u16, Vec<Arm>>::new();
        for line in BufReader::new(fs::File::open(p.join("searched.jsonl"))?).lines() {
            let arm: Arm = serde_json::from_str(&line?)?;
            ensure!(arm.seed == seed);
            if arm.worlds > 0 && arm.root_bag <= 20 {
                groups.entry(arm.root_ply).or_default().push(arm);
            }
        }
        let (mut game, mut tape) = if let Some(e) = manifest.get("entry") {
            let path = Path::new(
                e["source_game"]
                    .as_str()
                    .context("missing whole-game source")?,
            );
            let restored = entry(
                &k,
                path,
                usize::try_from(e["entry_bag"].as_u64().context("entry bag")?)?,
            )?;
            ensure!(
                ["source_sha256", "entry_turn", "source_seed"]
                    .iter()
                    .all(|key| restored.provenance[*key] == e[*key])
            );
            let mut game = restored.game;
            game.reshuffle_remaining_bag(
                e["reshuffle_seed"].as_u64().context("missing draw seed")?,
            );
            (game, restored.tape)
        } else {
            (Referee::with_opening_scores(seed, [0, 0]), Tape::default())
        };
        for (i, line) in BufReader::new(fs::File::open(p.join("turns.jsonl"))?)
            .lines()
            .enumerate()
        {
            let t: Value = serde_json::from_str(&line?)?;
            let mover = game.observation(Seat::First).public.turn;
            let v = View::of(&game.observation(seat(mover)));
            ensure!(
                t["ply"] == i
                    && t["seed"] == seed
                    && t["seat"] == mover
                    && t["bag"] == game.observation(Seat::First).bag_size
            );
            if let Some(mut rows) = groups.remove(&(i as u16)) {
                rows.sort_by_key(|a| a.rank);
                let known = rows[0].row.kept[1];
                let mut arms = Vec::new();
                for (rank, a) in rows.iter().enumerate() {
                    ensure!(
                        a.rank == rank
                            && a.root_seat == mover
                            && a.row.kept[1] == known
                            && t["bag"] == a.root_bag
                    );
                    let mv = a.action.context("missing finalist")?;
                    arms.push(Candidate {
                        action: mv.action()?,
                        score: mv.event.score,
                        prior: 0.,
                        samples: 0,
                        mean: 0.,
                    });
                }
                let fresh =
                    t["pricing_world_seed"].as_u64().context("pricing seed")? ^ 0x6861634b_5796a0d3;
                ensure!(t["selection_world_seed"] != fresh);
                let vals = teacher::reply_worlds(
                    &k,
                    &l,
                    &v,
                    &arms,
                    known,
                    fresh,
                    worlds,
                    Horizon::Six,
                    [tape.exchanges[mover], tape.exchanges[1 - mover]],
                    ReplySearch::default(),
                    &pool,
                    Instant::now() + Duration::from_secs(1800),
                    LeafCriticInput::from_leaf,
                    |xs| {
                        if stop.exists() {
                            return Err("stop requested".into());
                        }
                        xs.chunks(128)
                            .map(|c| slots.predict_distributions(c))
                            .collect::<std::result::Result<Vec<_>, _>>()
                            .map(|chunks| chunks.into_iter().flatten().collect())
                    },
                    |p| f64::from(p.mp),
                )
                .map_err(anyhow::Error::msg)?;
                let mut estimates: Vec<_> = rows.iter().map(|_| Estimate::new()).collect();
                for (j, val) in vals.into_iter().enumerate() {
                    let est = &mut estimates[j % rows.len()];
                    match val {
                        teacher::Return::Settled(s) => est.settled(s),
                        teacher::Return::Leaf {
                            input,
                            last_is_root,
                        } => est.prediction(input, last_is_root)?,
                    }
                }
                for (a, e) in rows.iter().zip(estimates) {
                    ensure!(e.n == worlds);
                    writeln!(
                        writer,
                        "{}",
                        json!({"seed":seed,"ply":i,"rank":a.rank,"bag":a.root_bag,"world_seed":fresh,"mp":e.mp,"se":e.se(),"pmf":e.mean_pmf(),"original_mp":a.searched_mp,"played":a.played,"settled_mp":mp(a.final_spread)})
                    )?;
                }
            }
            if !t["action"].is_null() {
                let a: ActionRecord = serde_json::from_value(t["action"].clone())?;
                let action = a.action()?;
                play(&k, &mut game, action, a.event.score)?;
                tape.push(mover, action, a.event.score);
            }
        }
        ensure!(groups.is_empty());
        writer.flush()?;
        drop(writer);
        tmp.persist_noclobber(target)?;
    }
    Ok(())
}
