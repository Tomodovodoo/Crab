//! Four candidates per eligible root, chosen before opening a new common
//! terminal tape. Preserve each spread and first reply for both draw halves.
use super::*;
use crab_core::player::searched_settlement::Policy;
use sha2::{Digest, Sha256};
use std::collections::HashMap;

const GROUP: usize = 32;

pub(super) fn candidates(
    g: &Group,
    lex: &Kwg,
    klv: &Klv,
    teacher: &[f32],
) -> Result<(crab_core::player::View, Vec<usize>, Vec<Candidate>)> {
    let (v, siblings) = g.view_and_candidates()?;
    let legal = generate(lex, &v.board, &[v.rack], g.bag.into());
    let eq = root_field::root_equity(klv, &v.rack, &legal);
    let menu = prepare::menu_indices(
        &legal,
        &eq,
        g.siblings.each_ref().map(|s| s.legal_row),
        &mut StdRng::from_seed(g.identity),
    );
    ensure!(menu.len() == teacher.len() && menu.len() >= 4);
    for (i, sibling) in siblings.iter().enumerate() {
        ensure!(legal[menu[i]].action == sibling.action && eq[menu[i]] == sibling.prior);
    }
    let mut indices = vec![0, 1];
    // The two unsupervised alternatives confront the oracle and classical
    // rankings with actions neither historical sibling took.
    let oracle = (2..menu.len())
        .max_by(|&a, &b| teacher[a].total_cmp(&teacher[b]).then(b.cmp(&a)))
        .unwrap();
    indices.push(oracle);
    indices.push(
        (2..menu.len())
            .filter(|&i| i != oracle)
            .max_by(|&a, &b| eq[menu[a]].total_cmp(&eq[menu[b]]).then(b.cmp(&a)))
            .unwrap(),
    );
    let candidates = indices
        .iter()
        .map(|&j| {
            let i = menu[j];
            crab_core::player::Candidate {
                action: legal[i].action,
                prior: eq[i],
                score: legal[i].score,
                samples: 0,
                mean: 0.,
            }
        })
        .collect::<Vec<_>>();
    Ok((v, indices, candidates))
}

fn selection(g: &Group, lex: &Kwg, klv: &Klv, teacher: &[f32], draws: usize) -> Result<Vec<u8>> {
    let (v, indices, candidates) = candidates(g, lex, klv, teacher)?;
    let deals = Deals::new(lex, &v);
    let mut rng = world_stream(&g.identity);
    let mut bytes = vec![];
    bytes.extend(g.seed.to_le_bytes());
    bytes.extend(g.identity);
    bytes.extend(indices.iter().map(|&i| i as u8));
    for _ in 0..draws {
        let world = deals.sample(rng.next_u64());
        let fork = deals.fork(&world);
        for c in &candidates {
            let end = fork
                .play(c)
                .settle(klv, Policy::Searched, 8, 8192)
                .map_err(anyhow::Error::msg)?;
            bytes.extend(i16::try_from(end.spread)?.to_le_bytes());
            let mut slots = [0u8; 7];
            if let Some((Action::Place(tiles), _)) = end.first_reply {
                for (j, &t) in tiles.iter().take_while(|&&s| s != 0).enumerate() {
                    slots[j] = (t >> 6) as u8;
                }
            }
            bytes.extend(slots);
        }
    }
    Ok(bytes)
}

pub(super) fn world_stream(identity: &[u8; 32]) -> StdRng {
    StdRng::from_seed(
        Sha256::digest([b"afterfield/confirmed-terminal-v1".as_slice(), identity].concat()).into(),
    )
}

/// Compare fixed-work searches on the preselected field without opening the
/// four-action terminal tape. The separate reader later joins by seed and ID.
pub(super) fn search_menus(
    kwg: &Path,
    leaves: &Path,
    source: &Path,
    fields: &Path,
    teacher: &Path,
    model: &str,
    out: &Path,
    worlds: u64,
) -> Result<()> {
    use crab_arena::searched_root::afterfield::{Scorer, Work};
    use crab_core::player::cutoff;
    ensure!(worlds > 0 && worlds < u64::MAX);
    ensure!(factual::digest(kwg)? == factual::GRAPH);
    let mut values_by_root = teacher_values(fields, teacher, 512)?;
    let plan: serde_json::Value = serde_json::from_slice(&fs::read(source.join("plan.json"))?)?;
    ensure!(
        values_by_root.len() == 512
            && plan["split"] == "dev"
            && plan["klv"] == factual::digest(leaves)?
    );
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(std::thread::available_parallelism()?.get())
        .build()?;
    let mut scorer = if model == "native" {
        None
    } else {
        Some(Scorer::load_cutoff(model.as_ref())?)
    };
    let sha = if model == "native" {
        "native-d6".to_owned()
    } else {
        factual::digest(model.as_ref())?
    };
    let binary = factual::digest(&std::env::current_exe()?)?;
    let mut output = BufWriter::new(fs::File::create_new(out)?);
    searched_root::read(source, |g| {
        let public_teacher = values_by_root
            .remove(&g.identity)
            .context("unidentified searched root")?;
        let (v, indices, field) = candidates(&g, &lex, &klv, &public_teacher)?;
        let seed = u64::from_le_bytes(
            Sha256::digest([b"square/fixed-menu-v1".as_slice(), &g.identity].concat())[..8]
                .try_into()?,
        );
        let until = Instant::now() + std::time::Duration::from_secs(120);
        let mut work = Work::default();
        let answer = if let Some(net) = &mut scorer {
            net.cutoff_field(
                &lex,
                &klv,
                &v,
                field.clone(),
                seed,
                until,
                worlds,
                &workers,
                &mut work,
            )?
        } else {
            cutoff::search_deep_field(&lex, &klv, &v, field.clone(), seed, until, worlds, &workers)
        };
        ensure!(answer.rounds == worlds && answer.candidates.len() == field.len());
        let mut values = vec![];
        for c in &field {
            let ranked = answer
                .candidates
                .iter()
                .find(|a| a.action == c.action && a.score == c.score)
                .context("missing fixed-work choice")?;
            ensure!(ranked.samples == worlds && (0.0..=1.0).contains(&ranked.mean));
            values.push(ranked.mean);
        }
        let chosen = field
            .iter()
            .position(|c| c.action == answer.action)
            .context("unknown choice")?;
        writeln!(
            output,
            "{}",
            json!({"seed":g.seed,"identity":g.identity,"indices":indices,"worlds":worlds,"search_seed":seed,"values":values,"chosen":chosen,"equity":field.iter().map(|c|c.prior).collect::<Vec<_>>(),"leaves":work.reply_rows,"committed_value_rows":work.committed_neural,"settled":work.committed_settlements,"bypassed":work.native_bypasses,"bag":g.bag,"model":sha,"binary":binary})
        )?;
        Ok(())
    })?;
    ensure!(values_by_root.is_empty());
    output.flush()?;
    Ok(())
}
pub(super) fn teacher_values(
    base: &Path,
    teacher: &Path,
    limit: usize,
) -> Result<HashMap<[u8; 32], Vec<f32>>> {
    let base_manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(base.join("manifest.json"))?)?;
    let teacher_manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(teacher.join("manifest.json"))?)?;
    ensure!(
        teacher_manifest["source"] == factual::digest(&base.join("manifest.json"))?
            && teacher_manifest["teacher"]
                == "14e9dc41f2f5a245409d8e222569747d5b9db0f7a1dd329b3dfd423aa56cee52"
    );
    let mut teachers = HashMap::new();
    for (i, part) in base_manifest["parts"]
        .as_array()
        .context("field shards")?
        .iter()
        .enumerate()
    {
        let path = base.join(format!("part-{i:04}.bin"));
        let tp = teacher.join(format!("part-{i:04}.bin"));
        ensure!(
            part["sha256"] == factual::digest(&path)?
                && teacher_manifest["parts"][i]["sha256"] == factual::digest(&tp)?
        );
        let raw = fs::read(path)?;
        let logits = fs::read(tp)?;
        let mut src = raw.as_slice();
        let mut values = logits.chunks_exact(16);
        while !src.is_empty() {
            ensure!(src.len() >= 41);
            let id: [u8; 32] = src[8..40].try_into()?;
            let n = usize::from(src[40]);
            let end = 41 + n * (Observation::PACKED + 245);
            ensure!(end <= src.len());
            let vs = values
                .by_ref()
                .take(n)
                .map(|r| f32::from_le_bytes(r[..4].try_into().unwrap()))
                .collect::<Vec<_>>();
            ensure!(
                vs.len() == n
                    && vs.iter().all(|s| s.is_finite())
                    && teachers.insert(id, vs).is_none()
            );
            src = &src[end..];
        }
        ensure!(values.next().is_none() && values.remainder().is_empty());
        if teachers.len() >= limit {
            break;
        }
    }
    Ok(teachers)
}

pub(super) fn run(
    kwg: &Path,
    leaves: &Path,
    source: &Path,
    base: &Path,
    teacher: &Path,
    out: &Path,
    limit: usize,
) -> Result<()> {
    ensure!(factual::digest(kwg)? == factual::GRAPH);
    let plan: serde_json::Value = serde_json::from_slice(&fs::read(source.join("plan.json"))?)?;
    ensure!(
        plan["klv"] == factual::digest(leaves)?
            && plan["candidate_policy"] == "eligible played plus strongest distinct classical"
    );
    let split = plan["split"].as_str().context("missing split")?;
    ensure!(if split == "train" {
        limit >= 50000
    } else {
        split == "dev" && limit >= 32
    });
    let draws = if split == "train" { 16 } else { 32 };
    let base_manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(base.join("manifest.json"))?)?;
    let teacher_manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(teacher.join("manifest.json"))?)?;
    ensure!(
        base_manifest["split"] == split
            && base_manifest["roots"].as_u64().context("roots")? >= limit as u64
            && teacher_manifest["source"] == factual::digest(&base.join("manifest.json"))?
    );
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    fs::create_dir_all(out)?;
    let registration = json!({"schema":"afterfield-confirm-v1","split":split,"limit":limit,"worlds":draws,"inner":8,"empty_nodes":8192,"searched":factual::digest(&source.join("release.json"))?,"field":factual::digest(&base.join("manifest.json"))?,"teacher":factual::digest(&teacher.join("manifest.json"))?});
    let protocol = out.join("protocol.json");
    if protocol.exists() {
        ensure!(serde_json::from_slice::<serde_json::Value>(&fs::read(protocol)?)? == registration);
    } else {
        ensure!(fs::read_dir(out)?.next().is_none());
        fs::File::create_new(protocol)?.write_all(&serde_json::to_vec(&registration)?)?;
    }
    let teachers = teacher_values(base, teacher, limit)?;
    let mut groups = vec![];
    let mut parts = vec![];
    let mut visited = 0;
    searched_root::read(source, |g| {
        if visited >= limit {
            return Ok(());
        }
        visited += 1;
        groups.push(g);
        if groups.len() < GROUP && visited != limit {
            return Ok(());
        }
        let name = format!("part-{:04}.bin", parts.len());
        let path = out.join(&name);
        let receipt = path.with_extension("json");
        let ids = groups.iter().flat_map(|g| g.identity).collect::<Vec<_>>();
        let ids_hash = format!("{:x}", Sha256::digest(ids));
        let part = if receipt.exists() {
            let p: serde_json::Value = serde_json::from_slice(&fs::read(receipt)?)?;
            ensure!(p["ids"] == ids_hash && p["sha256"] == factual::digest(&path)?);
            p
        } else {
            // A binary without its receipt may be left by an interrupted publish.
            // Replay and authenticate its bytes before adopting that shard.
            let rows = groups
                .par_iter()
                .map(|g| {
                    selection(
                        g,
                        &lex,
                        &klv,
                        teachers.get(&g.identity).context("field identity")?,
                        draws,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let mut tmp = tempfile::NamedTempFile::new_in(out)?;
            for row in rows {
                tmp.write_all(&row)?;
            }
            let digest = factual::digest(tmp.path())?;
            if path.exists() {
                ensure!(factual::digest(&path)? == digest);
            } else {
                tmp.persist_noclobber(&path)?;
            }
            let p = json!({"file":name,"roots":groups.len(),"ids":ids_hash,"sha256":digest});
            let mut receipt_file = tempfile::NamedTempFile::new_in(out)?;
            receipt_file.write_all(&serde_json::to_vec(&p)?)?;
            receipt_file.persist_noclobber(receipt)?;
            p
        };
        parts.push(part);
        groups.clear();
        if out.join("PAUSE").exists() {
            anyhow::bail!("paused after {visited} confirmed roots");
        }
        Ok(())
    })?;
    ensure!(visited == limit && groups.is_empty());
    fs::write(
        out.join("manifest.json"),
        serde_json::to_vec_pretty(&json!({"plan":registration,"parts":parts,"roots":visited}))?,
    )?;
    Ok(())
}

pub(super) struct Target {
    pub(super) margin: i32,
    pub(super) obs: Observation,
    pub(super) labels: [f32; 43],
    pub(super) maps: [u8; 900],
    pub(super) half_mp: [f32; 2],
}
const PILOT_ROOTS: usize = 4096;
const WEIGHT_STUDY_ROOTS: usize = 16384;

pub(super) fn replicated_gaps(field: &[Target; 4]) -> [f32; 6] {
    let mut gaps = [0.; 6];
    let mut edge = 0;
    for (i, a) in field.iter().enumerate() {
        for b in &field[i + 1..] {
            let even = a.half_mp[0] - b.half_mp[0];
            let odd = a.half_mp[1] - b.half_mp[1];
            if even * odd > 0. {
                gaps[edge] = even.signum() * even.abs().min(odd.abs());
            }
            edge += 1;
        }
    }
    gaps
}

/// Replay a uniformly spaced sample of complete five-update groups from the
/// final training epoch. Every head is differentiated at the same frozen EMA.
pub(super) fn study_gradients(
    base: &Path,
    dir: &Path,
    outcomes: &Path,
    arm: &Path,
    out: &Path,
) -> Result<()> {
    let cfg: serde_json::Value = serde_json::from_slice(&fs::read(arm.join("config.json"))?)?;
    let plan_file = arm.join("training-release.json");
    ensure!(
        cfg["train_plan_sha256"] == factual::digest(&plan_file)?
            && cfg["seed"] == 671123
            && cfg["train_roots"] == WEIGHT_STUDY_ROOTS
            && cfg["epochs"] == 2
    );
    let plan = serde_json::from_slice(&fs::read(plan_file)?)?;
    let train = targets(base, dir, "train", &plan)?;
    ensure!(train.len() == WEIGHT_STUDY_ROOTS);
    let mut net = Model::load_afterfield(&arm.join("final.bin")).map_err(anyhow::Error::msg)?;
    let gap = cfg["sibling_gap_weight"].as_f64().context("gap weight")? as f32;
    let aux = cfg["spread_footprint_weight"]
        .as_f64()
        .context("spread weight")? as f32;
    net.set_spread_footprint_weight(aux)
        .map_err(anyhow::Error::msg)?;
    net.retain_allocations().map_err(anyhow::Error::msg)?;
    let mut order = (0..train.len()).collect::<Vec<_>>();
    let mut rng = StdRng::seed_from_u64(671123);
    order.shuffle(&mut rng);
    order.shuffle(&mut rng);
    ensure!(cfg["replay"] == factual::digest(&outcomes.join("train/manifest.json"))?);
    let mut replay = square::Replay::new(outcomes, train.len(), 671126)?;
    let mut batches = vec![];
    for (group, ids) in order.chunks_exact(32).enumerate() {
        let (fx, fy, fm) = replay.batch(32)?;
        if group % 16 != 7 {
            continue;
        }
        for (j, indices) in ids.chunks_exact(8).enumerate() {
            let (mut x, mut y, mut maps, mut edges) = (vec![], vec![], vec![], vec![]);
            for &i in indices {
                let tr = i.count_ones() % 2 == 0;
                edges.push(replicated_gaps(&train[i]));
                for a in &train[i] {
                    x.push(if tr {
                        a.obs.transposed()
                    } else {
                        a.obs.clone()
                    });
                    y.push(a.labels);
                    maps.push(if tr {
                        std::array::from_fn(|k| {
                            let q = k / 4;
                            a.maps[(q % 15 * 15 + q / 15) * 4 + k % 4]
                        })
                    } else {
                        a.maps
                    });
                }
            }
            for paired in if j == 3 {
                &[true, false][..]
            } else {
                &[true][..]
            } {
                let facts = (!paired).then_some((fx.as_slice(), fy.as_slice(), fm.as_slice()));
                let products: BTreeMap<_, _> = net
                    .rolling_objective_products(facts, &x, &y, &edges, &[4; 8], Some(&maps), gap)
                    .map_err(anyhow::Error::msg)?
                    .into_iter()
                    .collect();
                let update = 2560 + group * 5 + j + 1 + usize::from(!paired);
                batches.push(json!({"update":update,"siblings":paired,"products":products,"reference_indices":indices}));
            }
        }
    }
    fs::write(
        out,
        serde_json::to_vec(&json!({"ema":factual::digest(&arm.join("final.bin"))?,
        "schema":"af02-study-objective-products-v1","train_plan":cfg["train_plan_sha256"],"config":cfg,
        "sampling":"every sixteenth complete group in epoch two; fourth sibling batch supplies factual reference",
        "sibling_batches":128,"factual_batches":32,"batches":batches}))?,
    )?;
    Ok(())
}

pub(super) fn target_manifest(dir: &Path, split: &str, pilot: bool) -> Result<serde_json::Value> {
    let source = dir.join(split);
    if split != "train" || !pilot {
        return Ok(serde_json::from_slice(&fs::read(
            source.join("manifest.json"),
        )?)?);
    }
    prefix_manifest(&source, PILOT_ROOTS)
}

fn prefix_manifest(source: &Path, count: usize) -> Result<serde_json::Value> {
    let plan: serde_json::Value = serde_json::from_slice(&fs::read(source.join("protocol.json"))?)?;
    ensure!(plan["limit"] == 50000 && plan["worlds"] == 16);
    let mut parts = vec![];
    for i in 0..count / GROUP {
        let p: serde_json::Value =
            serde_json::from_slice(&fs::read(source.join(format!("part-{i:04}.json")))?)?;
        ensure!(p["file"] == format!("part-{i:04}.bin") && p["roots"] == GROUP);
        parts.push(p);
    }
    Ok(json!({"plan":plan,"parts":parts,"roots":count,"pilot":true}))
}

pub(super) fn targets(
    base: &Path,
    dir: &Path,
    split: &str,
    manifest: &serde_json::Value,
) -> Result<Vec<[Target; 4]>> {
    let plan = &manifest["plan"];
    let draws = plan["worlds"].as_u64().context("missing draw count")? as usize;
    ensure!(
        plan["schema"] == "afterfield-confirm-v1"
            && plan["split"] == split
            && matches!(draws, 16 | 32)
            && plan["field"] == factual::digest(&base.join(split).join("manifest.json"))?
    );
    let limit = if manifest["pilot"] == true {
        let n = usize::try_from(manifest["roots"].as_u64().context("prefix length")?)?;
        ensure!(split == "train" && matches!(n, PILOT_ROOTS | WEIGHT_STUDY_ROOTS));
        Some(n)
    } else {
        None
    };
    let mut roots = super::fit::load_prefix(&base.join(split), split, limit)?.into_iter();
    let mut result = vec![];
    for part in manifest["parts"]
        .as_array()
        .context("missing confirmed shards")?
    {
        let path = dir.join(split).join(part["file"].as_str().context("name")?);
        ensure!(factual::digest(&path)? == part["sha256"]);
        let bytes = fs::read(path)?;
        let width = 44 + draws * 4 * 9;
        ensure!(bytes.len() % width == 0 && part["roots"] == bytes.len() / width);
        for row in bytes.chunks_exact(width) {
            let root = roots.next().context("extra confirmed root")?;
            ensure!(
                u64::from_le_bytes(row[..8].try_into()?) == root.seed
                    && row[8..40] == root.identity
                    && row[40..44].iter().collect::<HashSet<_>>().len() == 4
            );
            let mut actions = Vec::with_capacity(4);
            for (k, &j) in row[40..44].iter().enumerate() {
                let a = root.rows.get(usize::from(j)).context("confirmed index")?;
                let mut packed = vec![];
                a.obs.pack(&mut packed);
                let ctx = |idx: usize| {
                    f32::from_le_bytes(packed[2700 + idx * 4..2704 + idx * 4].try_into().unwrap())
                };
                let margin = ((ctx(83) - ctx(84)) * 400.).round();
                let mut labels = [0.; 43];
                let mut half_mp = [0.; 2];
                labels[0] = a.label[2];
                labels[42] = margin;
                let mut maps = [255u8; 900];
                for cell in maps.chunks_exact_mut(4) {
                    cell[0] = 0;
                    cell[2] = 0;
                }
                for d in 0..draws {
                    let at = 44 + (d * 4 + k) * 9;
                    let spread = i16::from_le_bytes(row[at..at + 2].try_into()?);
                    half_mp[d % 2] += f32::from(spread.signum() + 1) / draws as f32;
                    labels[1] += f32::from(spread.signum() + 1) * 0.5 / draws as f32;
                    let bin = ((f32::from(spread) - margin) / 10. + 19.5).clamp(0., 39.);
                    for (b, t) in labels[2..42].iter_mut().enumerate() {
                        *t += (1. - (bin - b as f32).abs()).max(0.) / draws as f32;
                    }
                    let tiles = &row[at + 2..at + 9];
                    let bingo = tiles[6] != 0;
                    for &tile in tiles.iter().take_while(|&&s| s != 0) {
                        ensure!(tile <= 225);
                        let q = usize::from(tile) - 1;
                        maps[q * 4] += 32 / draws as u8;
                        if bingo {
                            maps[q * 4 + 2] += 32 / draws as u8;
                        }
                    }
                }
                actions.push(Target {
                    margin: margin as i32,
                    obs: a.obs.clone(),
                    labels,
                    maps,
                    half_mp,
                });
            }
            result.push(
                actions
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("four decisions required"))?,
            );
        }
    }
    ensure!(
        manifest["roots"] == result.len()
            && (split != "train" || result.len() >= 50000 || limit == Some(result.len()))
    );
    Ok(result)
}
fn evaluate(model: &Model, rows: &[[Target; 4]]) -> Result<serde_json::Value> {
    let (mut brier, mut gaps, mut selected) = (0., 0., 0.);
    for group in rows.chunks(8) {
        let x = group
            .iter()
            .flatten()
            .map(|t| t.obs.clone())
            .collect::<Vec<_>>();
        let raw = model.predict(&x).map_err(anyhow::Error::msg)?;
        ensure!(raw.iter().all(|z| z.is_finite()));
        for (g, y) in group.iter().zip(raw.chunks_exact(4 * OUTPUT)) {
            let p: [f64; 4] = std::array::from_fn(|i| {
                f64::from(crab_inference::lane::square_match_points(
                    &y[i * OUTPUT..(i + 1) * OUTPUT],
                    g[i].labels[0],
                    g[i].margin,
                ))
            });
            let err: [f64; 4] = std::array::from_fn(|i| p[i] - f64::from(g[i].labels[1]));
            brier += err.iter().map(|e| e * e).sum::<f64>() / 4.;
            for i in 0..4 {
                for j in i + 1..4 {
                    gaps += (err[i] - err[j]).powi(2) / 6.;
                }
            }
            let i = (0..4)
                .max_by(|&i, &j| p[i].total_cmp(&p[j]).then(j.cmp(&i)))
                .unwrap();
            selected += f64::from(g[i].labels[1] - g[0].labels[1]);
        }
    }
    let n = rows.len() as f64;
    Ok(
        json!({"roots":rows.len(),"mean_mp_mse":brier/n,"paired_gap_mse":gaps/n,"selected_minus_recorded_mp100":100.*selected/n}),
    )
}
pub(super) fn fit(
    base: &Path,
    dir: &Path,
    initial: &Path,
    out: &Path,
    epochs: usize,
    outcomes: Option<&Path>,
    pilot: bool,
    control: bool,
    sampled: Option<(&Path, bool)>,
    gap_study: Option<(f32, f32)>,
) -> Result<()> {
    use rand::Rng;
    ensure!(epochs >= 2 && (!control || pilot) && (!pilot || outcomes.is_some()));
    let plan = if let Some(weights) = gap_study {
        ensure!(
            pilot
                && !control
                && sampled.is_none()
                && epochs == 2
                && [(1., 1.), (2., 1.), (1., 0.5)].contains(&weights)
        );
        prefix_manifest(&dir.join("train"), WEIGHT_STUDY_ROOTS)?
    } else {
        target_manifest(dir, "train", pilot)?
    };
    let train = targets(base, dir, "train", &plan)?;
    let dev_manifest = target_manifest(dir, "dev", false)?;
    let dev = targets(base, dir, "dev", &dev_manifest)?;
    let rack_tapes = sampled
        .map(|(racks, known)| -> Result<_> {
            Ok((
                physical::Tape::load(&racks.join("train"), &dir.join("train"), &plan)?,
                physical::Tape::load(&racks.join("dev"), &dir.join("dev"), &dev_manifest)?,
                known,
            ))
        })
        .transpose()?;
    let panel = outcomes
        .map(square::SettlementPanel::searched)
        .transpose()?;
    fs::create_dir(out)?;
    let mut net = Model::load_afterfield(initial).map_err(anyhow::Error::msg)?;
    if let Some((_, aux)) = gap_study {
        net.set_spread_footprint_weight(aux)
            .map_err(anyhow::Error::msg)?;
    }
    let mut opt = net.optimizer().map_err(anyhow::Error::msg)?;
    net.retain_allocations().map_err(anyhow::Error::msg)?;
    let mut rng = StdRng::seed_from_u64(671123);
    let draws_per_epoch = if rack_tapes.is_some() { 4 } else { 1 };
    let mut order = (0..train.len() * draws_per_epoch).collect::<Vec<_>>();
    let mut log = fs::File::create_new(out.join("epochs.jsonl"))?;
    let plan_bytes = serde_json::to_vec_pretty(&plan)?;
    fs::write(out.join("training-release.json"), &plan_bytes)?;
    let config = json!({"initial":factual::digest(initial)?,"train_plan_sha256":format!("{:x}",Sha256::digest(&plan_bytes)),"dev":factual::digest(&dir.join("dev/manifest.json"))?,"epochs":epochs,"seed":671123,"pilot":pilot,"factual_control":control,"train_roots":train.len(),"replay":outcomes.map(|d|factual::digest(&d.join("train/manifest.json"))).transpose()?,"replay_policy":"one 32-row 50/50 searched/static replay update after every four searched-field updates","schedule":"peak 0.000025, five percent warmup capped at 500 updates, cosine to one tenth","selection":"minimum EMA deployed pair gap MSE among checkpoints within 0.005 searched-play NLL of initial","training_binary":factual::digest(&std::env::current_exe()?)?});
    let mut config = config;
    if let Some((weight, aux)) = gap_study {
        config["sibling_gap_weight"] = json!(weight);
        config["spread_footprint_weight"] = json!(aux);
        config["selection"] =
            json!("fixed final EMA after two opposite orientations of each searched field");
    }
    if let Some((racks, known)) = sampled {
        ensure!(epochs <= 4 && !control);
        config["sampled_responder"] = json!(known);
        config["draws_per_root_per_epoch"] = json!(draws_per_epoch);
        config["rack_release"] = json!(factual::digest(&racks.join("train/manifest.json"))?);
        config["selection"] = json!(
            "lowest EMA four-action gap MSE on eight development ordinals subject to public WDL retention"
        );
    }
    fs::write(out.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    let sampler = Sampler::start(&out.join("gpu.csv"))?;
    let mut best = f64::INFINITY;
    let mut initial_nll = 0.;
    let mut step = 0usize;
    let batches = order.len().div_ceil(8);
    let replay_batches = if outcomes.is_some() { batches / 4 } else { 0 };
    let updates = epochs * (batches + replay_batches);
    let warmup = (updates / 20).clamp(1, 500);
    let rate = |step: usize| {
        let ramp = ((step + 1) as f32 / warmup as f32).min(1.);
        let frac = step.saturating_sub(warmup) as f32 / (updates - warmup).max(1) as f32;
        0.000025 * ramp * (0.1 + 0.45 * (1. + (std::f32::consts::PI * frac).cos()))
    };
    for epoch in 0..=epochs {
        let replay_seed = 671124 + epoch as u64;
        let mut replay = if epoch > 0 {
            outcomes
                .map(|d| square::Replay::new(d, 32 * replay_batches, replay_seed))
                .transpose()?
        } else {
            None
        };
        let mut substitute = if epoch > 0 && control {
            Some(square::Replay::new(
                outcomes.unwrap(),
                4 * train.len(),
                replay_seed ^ 0x531a,
            )?)
        } else {
            None
        };
        let start = Instant::now();
        let t0 = unix_ms();
        let mut count = 0;
        if epoch > 0 {
            order.shuffle(&mut rng);
            for (index, batch) in order.chunks(8).enumerate() {
                let mut x = vec![];
                let mut y = vec![];
                let mut maps = vec![];
                let mut gaps = vec![];
                for &slot in batch {
                    let i = slot / draws_per_epoch;
                    let tr = if gap_study.is_some() {
                        gaps.push(replicated_gaps(&train[i]));
                        // Use opposite views on the two visits to each root.
                        (i.count_ones() % 2 == 1) ^ (epoch == 2)
                    } else {
                        rng.gen_bool(0.5)
                    };
                    for (j, a) in train[i].iter().enumerate() {
                        if let Some((tape, _, known)) = &rack_tapes {
                            // Cycle all 16 distinct search deals in four epochs.
                            let w = (i + (epoch - 1) * draws_per_epoch + slot % draws_per_epoch)
                                % tape.worlds;
                            let (row, label, heat) =
                                physical::example(tape, i, w, j, a, *known, tr)?;
                            x.push(row);
                            y.push(label);
                            maps.push(heat);
                            continue;
                        }
                        x.push(if tr {
                            a.obs.transposed()
                        } else {
                            a.obs.clone()
                        });
                        y.push(a.labels);
                        maps.push(if tr {
                            std::array::from_fn(|j| {
                                let q = j / 4;
                                a.maps[(q % 15 * 15 + q / 15) * 4 + j % 4]
                            })
                        } else {
                            a.maps
                        });
                    }
                }
                if let Some(rows) = &mut substitute {
                    rows.train_batch(&mut net, &mut opt, x.len(), rate(step))?;
                } else if let Some((weight, _)) = gap_study {
                    let widths = vec![4; gaps.len()];
                    net.train_weighted_sibling_gaps(
                        &mut opt,
                        &x,
                        &y,
                        &maps,
                        &gaps,
                        &widths,
                        weight,
                        rate(step),
                    )
                    .map_err(anyhow::Error::msg)?;
                } else {
                    net.train_confirmed_field(&mut opt, &x, &y, &maps, rate(step))
                        .map_err(anyhow::Error::msg)?;
                }
                step += 1;
                count += x.len();
                if (index + 1) % 4 == 0
                    && let Some(rows) = &mut replay
                {
                    rows.train_batch(&mut net, &mut opt, 32, rate(step))?;
                    step += 1;
                    count += 32;
                }
            }
            net.synchronize().map_err(anyhow::Error::msg)?;
        }
        let seconds = start.elapsed().as_secs_f64();
        let (util, mem, n) = sampler.window(t0, unix_ms());
        net.exchange_ema(&mut opt).map_err(anyhow::Error::msg)?;
        let metrics = if let Some((_, tape, known)) = &rack_tapes {
            physical::evaluate(&net, &dev, tape, *known, 8, None)?
        } else {
            evaluate(&net, &dev)?
        };
        let calibration = panel.as_ref().map(|p| p.grade(&net)).transpose()?;
        let nll = calibration.as_ref().map_or(Ok(0.), |m| {
            m["wdl_nll"].as_f64().context("factual WDL loss")
        })?;
        if epoch == 0 {
            initial_nll = nll;
        }
        net.exchange_ema(&mut opt).map_err(anyhow::Error::msg)?;
        let loss = metrics["paired_gap_mse"]
            .as_f64()
            .context("invalid gap MSE")?;
        let line = json!({"epoch":epoch,"examples":count,"updates":step,"examples_s":count as f64/seconds,"seconds":seconds,"gpu":util,"gpu_samples":n,"peak_mib":mem,"validation":metrics,"searched_factual":calibration,"within_retention_limit":nll<=initial_nll+0.005});
        println!("{line}");
        writeln!(log, "{line}")?;
        if gap_study.is_some() && epoch == epochs {
            net.save(&out.join("final.bin"), Some(&opt))
                .map_err(anyhow::Error::msg)?;
        } else if gap_study.is_none() && (epoch == 0 || (loss < best && nll <= initial_nll + 0.005))
        {
            net.save(&out.join("best.bin"), Some(&opt))
                .map_err(anyhow::Error::msg)?;
            best = loss;
        }
    }
    Ok(())
}
