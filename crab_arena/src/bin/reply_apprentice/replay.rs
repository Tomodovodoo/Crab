//! Change only the first responder's policy, keep the four following greedy plies.
use super::*;
use rand::RngCore;
use std::collections::HashMap;

pub(super) fn candidates(g: &SiblingField) -> Vec<Candidate> {
    g.actions
        .iter()
        .map(|a| Candidate {
            action: a.action,
            score: a.score,
            prior: 0.,
            samples: 0,
            mean: 0.,
        })
        .collect()
}

/// Preserve the physical deal and every later public policy. Only the first
/// response differs. The archive already supplies the searched settlement.
fn reply_effect(lex: &Kwg, klv: &Klv, g: &SiblingField, t: &FieldTape) -> Result<Value> {
    use crab_core::player::searched_settlement::Policy;
    let view = g.input.view();
    let deals = Deals::new(lex, &view);
    let candidates = candidates(g);
    let rows: Vec<_> = g
        .draws
        .par_iter()
        .enumerate()
        .map(|(j, &seed)| -> Result<_> {
            let fork = deals.fork(&deals.sample(seed));
            let mut delta = Vec::new();
            for (i, c) in candidates.iter().enumerate() {
                let child = fork.play(c);
                let Some((key, s)) = t.worlds[j][i].replies.first() else {
                    continue;
                };
                if j == 0 && i == 0 {
                    let check = gpu(child
                        .settle(klv, Policy::Searched, 8, 8192)
                        .map_err(str::to_owned))?;
                    ensure!(check.spread == g.spreads[j][i]);
                }
                let changed = child.static_reply(klv) != Some((key.into(), *s));
                // Policy::StaticFirst uses the greedy response on ply zero. Both
                // arms resume identical searched policies on later plies.
                let baseline = if changed {
                    child
                        .settle(klv, Policy::StaticFirst, 8, 8192)
                        .map_err(anyhow::Error::msg)?
                        .spread
                } else {
                    g.spreads[j][i]
                };
                delta.push([
                    i32::from(changed),
                    baseline.signum() - g.spreads[j][i].signum(),
                    baseline - g.spreads[j][i],
                ]);
            }
            Ok(delta)
        })
        .collect::<Result<_>>()?;
    let outcomes: Vec<_> = rows.into_iter().flatten().collect();
    Ok(
        json!({"identity":g.identity,"seed":g.seed,"ply":g.ply,"bag":g.input.bag,"decisions":outcomes.len(),
        "changed":outcomes.iter().map(|r|r[0]).sum::<i32>(),"responder_twice_mp_gain":outcomes.iter().map(|r|r[1]).sum::<i32>(),
        "responder_spread_gain":outcomes.iter().map(|r|r[2]).sum::<i32>()}),
    )
}

fn field(
    lex: &Kwg,
    klv: &Klv,
    g: &SiblingField,
    t: &FieldTape,
    model: &mut Option<ReplyApprentice>,
    full_teacher: bool,
) -> Result<Value> {
    let view = g.input.view();
    let deals = Deals::new(lex, &view);
    let cs = candidates(g);
    let mut rng = StdRng::seed_from_u64(g.seed ^ (u64::from(g.ply) << 32) ^ 0x7265706c79);
    let seeds: Vec<_> = g
        .draws
        .iter()
        .copied()
        .chain((32..1024).map(|_| rng.next_u64()))
        .collect();
    let clock = Instant::now();
    let native: Vec<Vec<f64>> = seeds
        .par_iter()
        .map(|&seed| {
            let fork = deals.fork(&deals.sample(seed));
            cs.iter().map(|c| fork.play(c).cutoff(klv, 5)).collect()
        })
        .collect();
    let native_sec = clock.elapsed().as_secs_f64();
    if full_teacher {
        let started = Instant::now();
        let alternatives: Vec<_> = seeds
            .par_iter()
            .enumerate()
            .map(|(j, &seed)| -> Result<Vec<f64>> {
                let fork = deals.fork(&deals.sample(seed));
                cs.iter()
                    .enumerate()
                    .map(|(i, c)| {
                        let child = fork.play(c);
                        let reply = child.searched_prefix(8).advance(klv);
                        if j < 32 {
                            ensure!(
                                reply.map(|(a, s)| (Key::from(a), s)).as_ref()
                                    == t.worlds[j][i].replies.first()
                            );
                        }
                        Ok(child.cutoff_with_reply(klv, 5, reply))
                    })
                    .collect()
            })
            .collect::<Result<_>>()?;
        let means = |rows: &[Vec<f64>]| {
            (0..4)
                .map(|i| rows.iter().map(|v| v[i]).sum::<f64>() / rows.len() as f64)
                .collect::<Vec<_>>()
        };
        return Ok(
            json!({"identity":g.identity,"seed":g.seed,"ply":g.ply,"bag":g.input.bag,
            "native":means(&native),"values":means(&alternatives),"even":means(&alternatives.iter().step_by(2).cloned().collect::<Vec<_>>()),
            "odd":means(&alternatives.iter().skip(1).step_by(2).cloned().collect::<Vec<_>>()),
            "native1024_seconds":native_sec,"teacher1024_seconds":started.elapsed().as_secs_f64()}),
        );
    }
    let mut delta = vec![0.; 4];
    let mut switches = 0;
    let mut queries = 0;
    let start = Instant::now();
    for (i, c) in cs.iter().enumerate() {
        let children: Vec<_> = g
            .draws
            .iter()
            .map(|&s| deals.fork(&deals.sample(s)).play(c))
            .collect();
        if t.worlds[0][i].replies.is_empty() {
            ensure!(t.worlds.iter().all(|w| w[i].replies.is_empty()));
            continue;
        }
        let mut decisions = Vec::new();
        if let Some(net) = model {
            let fields: Vec<_> = children
                .par_iter()
                .map(|f| {
                    let v = f.reply_view().context("terminal")?;
                    let menu = shortlist(lex, klv, &v, 4);
                    let q = menu
                        .iter()
                        .map(|c| gpu(MoveQuery::new(&v, c)))
                        .collect::<Result<Vec<_>>>()?;
                    Ok((menu, q))
                })
                .collect::<Result<_>>()?;
            let board = children[0].reply_view().unwrap().board;
            let cells = Query::public_cells(&Prepared::new(lex, &board), &board);
            let moves: Vec<_> = fields.iter().flat_map(|(_, q)| q).collect();
            let y = gpu(net.batch(&[cells], &moves, None))?;
            let mut offset = 0;
            for (menu, q) in fields {
                let mut pick = 0;
                for j in 1..q.len() {
                    if y[offset + j][0] > y[offset + pick][0] {
                        pick = j
                    }
                }
                decisions.push((menu[pick].action, menu[pick].score));
                offset += q.len();
            }
        } else {
            for world in &t.worlds {
                let (k, s) = world[i]
                    .replies
                    .first()
                    .context("missing teacher decision")?;
                decisions.push((k.into(), *s));
            }
        }
        let changes: Vec<_> = children
            .par_iter()
            .zip(decisions)
            .enumerate()
            .map(|(j, (child, chosen))| {
                let changed = child.static_reply(klv) != Some(chosen);
                let value = child.cutoff_with_reply(klv, 5, Some(chosen));
                (changed, value - native[j][i])
            })
            .collect();
        queries += changes.len();
        switches += changes.iter().filter(|(c, _)| *c).count();
        delta[i] = changes.iter().map(|(_, d)| d).sum::<f64>() / 32.;
    }
    let sec = start.elapsed().as_secs_f64();
    let base = (0..4)
        .map(|i| native.iter().map(|v| v[i]).sum::<f64>() / 1024.)
        .collect::<Vec<_>>();
    let short = (0..4)
        .map(|i| native[..32].iter().map(|v| v[i]).sum::<f64>() / 32.)
        .collect::<Vec<_>>();
    Ok(
        json!({"identity":g.identity,"seed":g.seed,"ply":g.ply,"bag":g.input.bag,"native":base,
        "values":(0..4).map(|i|(base[i]+delta[i]).clamp(0.,1.)).collect::<Vec<_>>(),
        "native32":short,"delta32":delta,"changed_replies":switches,"queries":queries,"native1024_seconds":native_sec,"correction32_seconds":sec}),
    )
}
pub(super) fn run(
    k: &Path,
    l: &Path,
    roster: &Path,
    tapes: &Path,
    weights: &str,
    fixed_worlds: Option<usize>,
    out: &Path,
) -> Result<()> {
    let r: Value = serde_json::from_slice(&fs::read(roster)?)?;
    let lex = gpu(Kwg::from_bytes(&fs::read(k)?))?;
    lex.word_map();
    let klv = gpu(Klv::from_bytes(&fs::read(l)?))?;
    ensure!(
        factual::digest(k)? == factual::GRAPH
            && factual::digest(l)?
                == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let split = r["split"].as_str().context("split")?;
    let path = Path::new(r["catalog"].as_str().context("catalog")?);
    let digest = r["catalog_sha256"].as_str().context("catalog hash")?;
    let cat = if split == "test" {
        Catalog::open_test_replay(path, digest)?
    } else {
        Catalog::open(path, digest, split)?
    };
    let roots = r["rows"].as_array().context("rows")?;
    let ids: HashSet<[u8; 32]> = roots
        .iter()
        .map(|row| serde_json::from_value(row["identity"].clone()))
        .collect::<Result<_, _>>()?;
    let first = roots
        .iter()
        .filter_map(|r| r["seed"].as_u64())
        .min()
        .context("empty roster")?;
    let mut net = if matches!(weights, "teacher" | "teacher1024" | "settle-first") {
        None
    } else {
        Some(gpu(ReplyApprentice::load(weights.as_ref()))?)
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(rayon::current_num_threads())
        .build()?;
    let mut answers = HashMap::new();
    let mut seen = HashSet::new();
    for s in cat.shards.iter().filter(|s| s.seed_range().end > first) {
        let groups = s.read(&lex, &klv, &HashSet::new(), &mut seen)?;
        if !groups.iter().any(|g| ids.contains(&g.identity)) {
            continue;
        }
        if let Some(worlds) = fixed_worlds {
            let model = net
                .as_ref()
                .context("clocked selector needs a checkpoint")?;
            for g in groups.iter().filter(|g| ids.contains(&g.identity)) {
                answers.insert(
                    g.identity,
                    super::clocked::compare(&lex, &klv, g, model, worlds, &pool)?,
                );
            }
            continue;
        }
        let dir = tapes.join(s.digest()).join(split);
        let meta: Value = serde_json::from_slice(&fs::read(dir.join("reconstruction.json"))?)?;
        ensure!(
            meta["source_receipt"] == s.digest()
                && meta["inner_worlds"] == 8
                && meta["sha256"] == factual::digest(&dir.join(FILE))?
        );
        let ts = FieldTape::decode_all(&fs::read(dir.join(FILE))?, &groups)?;
        for (g, t) in groups
            .iter()
            .zip(ts)
            .filter(|(g, _)| ids.contains(&g.identity))
        {
            answers.insert(
                g.identity,
                if weights == "settle-first" {
                    reply_effect(&lex, &klv, g, &t)?
                } else {
                    field(&lex, &klv, g, &t, &mut net, weights == "teacher1024")?
                },
            );
        }
    }
    let rows: Vec<_> = roots
        .iter()
        .map(|r| -> Result<_> {
            let id: [u8; 32] = serde_json::from_value(r["identity"].clone())?;
            answers.remove(&id).context("missing forecast")
        })
        .collect::<Result<_>>()?;
    let hash = if matches!(weights, "teacher" | "teacher1024" | "settle-first") {
        weights.to_owned()
    } else {
        factual::digest(weights.as_ref())?
    };
    let record = json!({"schema":"first-response-correction-panel-v3","fixed_worlds":fixed_worlds,"roster_sha256":factual::digest(roster)?,"weights_sha256":hash,"rows":rows});
    fs::File::create_new(out)?.write_all(&serde_json::to_vec(&record)?)?;
    Ok(())
}
