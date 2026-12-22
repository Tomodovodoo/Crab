//! Four independently selected candidate afterboards share one physical deal.
use super::*;
use crab_arena::stream_siblings::prefix_tape::FieldTape;
use crab_arena::stream_siblings::{Catalog, SiblingField};
use crab_inference::lane::PhysicalInput;
use physical_lines::STRIDE;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum ReplySource {
    #[default]
    Automatic,
    RequiredTape,
    Reconstruct,
    Search,
}
use std::path::PathBuf;

#[derive(Deserialize)]
struct Plan {
    catalog: PathBuf,
    sha256: String,
    split: String,
    first_seed: u64,
    roots: usize,
    worlds: usize,
    #[serde(default)]
    tape_cache: Option<PathBuf>,
    #[serde(default = "depth_two")]
    depth: usize,
    #[serde(default)]
    reply_source: ReplySource,
    #[serde(default)]
    include_boundaries: Option<bool>,
    #[serde(default)]
    identities: HashSet<[u8; 32]>,
}

fn depth_two() -> usize {
    2
}

fn field(
    g: &SiblingField,
    lex: &Kwg,
    klv: &Klv,
    draws: usize,
    audit: bool,
    include_boundaries: bool,
    depth: usize,
    tape: Option<&FieldTape>,
) -> Result<(Vec<u8>, usize)> {
    ensure!(g.actions.len() == 4 && g.draws.len() >= draws);
    let view = g.input.view();
    let deals = Deals::new(lex, &view);
    let mut buf = Vec::new();
    let mut verified = 0;
    for ordinal in 0..draws {
        let deal = deals.sample(g.draws[ordinal]);
        let fork = deals.fork(&deal);
        let mut inputs = Vec::with_capacity(4);
        for (i, a) in g.actions.iter().enumerate() {
            let child = fork.play(&Candidate {
                action: a.action,
                score: a.score,
                prior: 0.,
                mean: 0.,
                samples: 0,
            });
            let mut prefix = child.searched_prefix(8);
            let mut last = None;
            for ply in 0..depth - 1 {
                if prefix.is_terminal() || prefix.bag_tiles() == 0 {
                    break;
                }
                let before = prefix.next_view();
                let (action, score) = if let Some(t) = tape {
                    let (key, score) = t.worlds[ordinal][i]
                        .replies
                        .get(ply)
                        .context("recorded prefix ends before physical boundary")?;
                    let played = (Action::from(key), *score);
                    prefix.play_recorded(played, klv);
                    played
                } else {
                    prefix
                        .advance(klv)
                        .context("expected a public searched reply")?
                };
                last = Some((before, action, score));
            }
            if audit && ordinal == 0 {
                let settled = prefix
                    .terminal_spread(klv, 8192, None)
                    .map_err(anyhow::Error::msg)?;
                ensure!(
                    settled == g.spreads[ordinal][i],
                    "dense signed spread mismatch at seed {} ply {} action {i}",
                    g.seed,
                    g.ply
                );
                verified += 1;
            }
            if !prefix.is_terminal() && prefix.bag_tiles() > 0 {
                let (before, action, score) =
                    last.context("nonempty cutoff lacks its last public move")?;
                inputs.push(Some(PhysicalInput::from_prefix(
                    &prefix, &before, action, score, klv,
                )));
            } else if include_boundaries {
                let (root_mp, _) = prefix.boundary_value(
                    lex,
                    klv,
                    Instant::now() + std::time::Duration::from_secs(60),
                );
                inputs.push(Some(PhysicalInput::fixed_boundary(
                    1. - root_mp,
                    -prefix.baseline_spread(klv),
                )));
            } else {
                inputs.push(None);
            }
        }
        // Rotate through all three perfect matchings, independently of the label.
        let perm = match ordinal % 3 {
            0 => [0, 1, 2, 3],
            1 => [0, 2, 1, 3],
            _ => [0, 3, 1, 2],
        };
        for siblings in perm.chunks_exact(2) {
            if siblings.iter().all(|&i| inputs[i].is_some()) {
                buf.extend(g.seed.to_le_bytes());
                for &i in siblings {
                    buf.extend((-(g.spreads[ordinal][i] as f32)).to_le_bytes());
                    inputs[i].as_ref().unwrap().pack(&mut buf);
                }
            }
        }
    }
    Ok((buf, verified))
}

pub(super) fn export(k: &Path, l: &Path, plan: &Path, out: &Path, workers: usize) -> Result<()> {
    let p: Plan = serde_json::from_slice(&fs::read(plan)?)?;
    // At depth four an early empty bag still supplies a fixed sibling value.
    let include_boundaries = p.include_boundaries.unwrap_or(p.depth == 4);
    ensure!(
        workers > 0
            && matches!(p.depth, 2 | 4)
            && p.roots > 0
            && (1..=32).contains(&p.worlds)
            && matches!(p.split.as_str(), "train" | "dev" | "test")
    );
    ensure!(
        factual::digest(k)? == factual::GRAPH
            && factual::digest(l)?
                == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    let auth = if p.split == "test" {
        ensure!(matches!(p.reply_source, ReplySource::Reconstruct));
        Catalog::open_test_replay(&p.catalog, &p.sha256)?
    } else {
        Catalog::open(&p.catalog, &p.sha256, &p.split)?
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    fs::create_dir_all(out)?;
    ensure!(!out.join("manifest.json").exists());
    let mut ids = HashSet::new();
    let mut total = 0;
    let mut pairs = 0;
    let mut replays = 0;
    let mut parts = vec![];
    let recipe = factual::digest(plan)?;
    for shard in auth
        .shards
        .iter()
        .filter(|s| s.seed_range().end > p.first_seed)
    {
        if total == p.roots {
            break;
        }
        while out.join("PAUSE").exists() {
            fs::write(out.join("parked"), b"between immutable source shards")?;
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
        if out.join("parked").exists() {
            fs::remove_file(out.join("parked"))?;
        }
        ensure!(shard.generation() == 1 && shard.source() == "d6");
        let fields = shard.read(&lex, &klv, &HashSet::new(), &mut ids)?;
        let tapes = match p.reply_source {
            ReplySource::Reconstruct => {
                ensure!(p.depth == 4 && p.worlds == 32 && include_boundaries);
                Some(super::reconstruct::cached(
                    &pool,
                    &lex,
                    &klv,
                    &fields,
                    shard.digest(),
                    &p.split,
                    p.tape_cache.as_deref().context("missing tape_cache")?,
                )?)
            }
            ReplySource::Search => None,
            _ => shard.read_prefix_tapes(&fields)?,
        };
        if matches!(p.reply_source, ReplySource::RequiredTape) && !fields.is_empty() {
            ensure!(tapes.is_some(), "required searched replies missing");
        }
        let mut with_tapes = Vec::new();
        let mut iter = tapes.into_iter().flatten();
        for g in fields {
            let tape = iter.next();
            if g.seed >= p.first_seed
                && (p.identities.is_empty() || p.identities.contains(&g.identity))
            {
                if let Some(t) = &tape {
                    t.verify_sample(&g, &lex, &klv)?;
                }
                with_tapes.push((g, tape));
            }
        }
        with_tapes.truncate(p.roots - total);
        let fields = with_tapes;
        if fields.is_empty() {
            continue;
        }
        let n = parts.len();
        let name = format!("part-{n:04}.bin");
        let file = out.join(&name);
        let receipt = out.join(format!("part-{n:04}.json"));
        let meta = if receipt.exists() {
            let saved: serde_json::Value = serde_json::from_slice(&fs::read(&receipt)?)?;
            ensure!(
                saved["recipe"] == recipe
                    && saved["sha256"] == factual::digest(&file)?
                    && saved["groups"].as_array().context("groups")?.len() == fields.len()
                    && (!include_boundaries
                        || saved["groups"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .all(|g| g[4] == 2 * p.worlds))
            );
            saved
        } else {
            let rows = pool.install(|| {
                fields
                    .par_iter()
                    .enumerate()
                    .map(|(i, (g, tape))| {
                        field(
                            g,
                            &lex,
                            &klv,
                            p.worlds,
                            i == 0,
                            include_boundaries,
                            p.depth,
                            tape.as_ref(),
                        )
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            let mut sink = BufWriter::new(fs::File::create(&file)?);
            let mut groups = vec![];
            let mut checked = 0;
            let mut size = 0;
            for ((g, _), (bytes, v)) in fields.iter().zip(rows) {
                let count = bytes.len() / STRIDE;
                groups.push(json!([g.seed, 0, g.ply, g.identity, count]));
                size += count;
                checked += v;
                sink.write_all(&bytes)?;
            }
            sink.flush()?;
            drop(sink);
            let value = json!({"recipe":recipe,"file":name,"sha256":factual::digest(&file)?,"groups":groups,"replays":checked,"pairs":size});
            fs::write(receipt.with_extension("tmp"), serde_json::to_vec(&value)?)?;
            fs::rename(receipt.with_extension("tmp"), &receipt)?;
            value
        };
        pairs += meta["pairs"].as_u64().context("pairs")?;
        replays += meta["replays"].as_u64().context("replays")?;
        total += fields.len();
        parts.push(meta);
        println!("{} roots {} pairs", total, pairs);
    }
    ensure!(total == p.roots);
    let schema = if p.depth == 2 {
        "physical-lines-searched-two-v1"
    } else {
        "physical-lines-searched-four-v1"
    };
    let meta = json!({"schema":schema,"depth":p.depth,"reply_source":p.reply_source,"source":"generation-one D6, four siblings","split":p.split,"recipe":recipe,"catalog":p.sha256,"roots":total,"pairs":pairs,"rows":2*pairs,"stride":STRIDE,"full_replays":replays,"fixed_boundaries":include_boundaries,"sampled_ctx127":1,"parts":parts});
    fs::write(out.join("manifest.tmp"), serde_json::to_vec(&meta)?)?;
    fs::rename(out.join("manifest.tmp"), out.join("manifest.json"))?;
    Ok(())
}
