use super::*;
use crab_core::klv::Klv;
use crab_inference::spatial::policy::PolicyExample;
use rayon::prelude::*;

fn field(lex: &Kwg, klv: &Klv, v: &View, bag: usize) -> Vec<(Action, f32)> {
    generate(lex, &v.board, &[v.rack], bag)
        .into_iter()
        .map(|m| {
            let kept = std::array::from_fn(|t| v.rack[t] - m.consumed[t]);
            (m.action, m.score as f32 + klv.leave_value(&kept))
        })
        .collect()
}

struct Row {
    example: PolicyExample,
    seed: u64,
}

fn load_rows(dir: &Path, lex: &Kwg, klv: &Klv, split: &str, leaves: &str) -> Result<Vec<Row>> {
    let mut pending = Vec::new();
    let mut result = Vec::new();
    let mut flush = |pending: &mut Vec<Group>| -> Result<()> {
        let rows: Result<Vec<_>> = pending
            .par_drain(..)
            .map(|g| {
                let (v, pair) = g.view_and_candidates()?;
                let mut moves = field(lex, klv, &v, g.bag.into());
                let chosen = g.siblings[0].legal_row;
                ensure!(moves.get(chosen) == Some(&(pair[0].action, pair[0].prior)));
                moves.swap(0, chosen);
                // Keep the searched choice and 63 hard negatives. Evaluate on every legal move.
                if split == "train" && moves.len() > 64 {
                    moves[1..]
                        .select_nth_unstable_by(63, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    moves.truncate(64);
                }
                Ok(Row {
                    example: text(PolicyExample::new(Query::new(lex, &v), &moves))?,
                    seed: g.seed,
                })
            })
            .collect();
        result.extend(rows?);
        Ok(())
    };
    let plan = searched_root::read(dir, |g| {
        pending.push(g);
        if pending.len() == 256 {
            flush(&mut pending)?;
        }
        Ok(())
    })?;
    flush(&mut pending)?;
    ensure!(
        plan["split"] == split
            && plan["klv"] == leaves
            && plan["candidate_policy"] == "eligible played plus strongest distinct classical"
    );
    Ok(result)
}

fn decision(net: &Net, dev: &Path, lex: &Kwg, klv: &Klv) -> Result<serde_json::Value> {
    let (mut count, mut correct, mut classical, mut switched, mut union_hits) = (0, 0, 0, 0, 0);
    let mut times = vec![];
    let mut clusters = BTreeMap::<u64, (usize, f64)>::new();
    searched_root::read(dev, |g| {
        let (v, pair) = g.view_and_candidates()?;
        let start = Instant::now();
        let moves = field(lex, klv, &v, g.bag.into());
        let q = Query::new(lex, &v);
        let acts: Vec<_> = moves.iter().map(|p| p.0).collect();
        let danger = text(net.dangers(&q, &acts))?;
        ensure!(danger.iter().all(|v| v.is_finite()));
        let mut static_order: Vec<_> = (0..moves.len()).collect();
        let mut neural = static_order.clone();
        static_order.sort_unstable_by(|&a, &b| moves[b].1.total_cmp(&moves[a].1).then(a.cmp(&b)));
        let value = |i: usize| moves[i].1 - danger[i];
        neural.sort_unstable_by(|&a, &b| value(b).total_cmp(&value(a)).then(a.cmp(&b)));
        times.push(start.elapsed().as_secs_f64() * 1e3);
        let [a, b] = g.siblings.each_ref().map(|s| s.legal_row);
        correct += usize::from(neural[0] == a);
        classical += usize::from(static_order[0] == a);
        union_hits += usize::from(
            static_order
                .iter()
                .take(16)
                .chain(neural.iter().take(16))
                .any(|i| *i == a),
        );
        let better = |x: f32, y: f32| usize::from(y > x || (x == y && b < a));
        let native = better(pair[0].prior, pair[1].prior);
        let pick = better(value(a), value(b));
        switched += usize::from(native != pick);
        let mp = g.siblings.each_ref().map(|s| {
            s.settled_spreads
                .iter()
                .map(|v| f64::from(v.signum() + 1) * 0.5)
                .sum::<f64>()
                / s.settled_spreads.len() as f64
        });
        let entry = clusters.entry(g.seed).or_default();
        entry.0 += 1;
        entry.1 += mp[pick] - mp[native];
        count += 1;
        Ok(())
    })?;
    let n = count as f64;
    let delta = clusters.values().map(|v| v.1).sum::<f64>() / n;
    let k = clusters.len() as f64;
    let se = (k / (k - 1.)
        * clusters
            .values()
            .map(|v| (v.1 - v.0 as f64 * delta).powi(2))
            .sum::<f64>())
    .sqrt()
        / n;
    times.sort_by(f64::total_cmp);
    Ok(
        json!({"roots":count,"physical_seeds":clusters.len(),"searched_top1":correct,"classical_top1":classical,"searched_in_union":union_hits,"sibling_switches":switched,"searched_sibling_delta_mp_per_100":100.*delta,"seed_cluster_se":100.*se,"generate_encode_score_sort_ms_median":times[count/2],"generate_encode_score_sort_ms_p95":times[count*95/100]}),
    )
}

pub fn run(args: &[String]) -> Result<()> {
    let [graph, leaves, corpus, output, spec, epochs, batch] = args else {
        anyhow::bail!("policy KWG KLV SEARCHED_RELEASE NEW_OUTPUT SPEC EPOCHS BATCH")
    };
    ensure!(factual::digest(graph.as_ref())? == factual::GRAPH);
    let lex = text(Kwg::from_bytes(&fs::read(graph)?))?;
    let klv = text(Klv::from_bytes(&fs::read(leaves)?))?;
    let leaves = factual::digest(leaves.as_ref())?;
    let root = Path::new(corpus);
    let out = Path::new(output);
    let epochs: usize = epochs.parse()?;
    let batch: usize = batch.parse()?;
    ensure!(epochs > 0 && (1..=512).contains(&batch));
    let spec = text(Spec::parse(spec))?;
    ensure!(spec.head == Head::Moves);
    fs::create_dir(out)?;
    let train = load_rows(&root.join("train"), &lex, &klv, "train", &leaves)?;
    let dev = load_rows(&root.join("dev"), &lex, &klv, "dev", &leaves)?;
    let train_seeds: std::collections::HashSet<_> = train.iter().map(|r| r.seed).collect();
    ensure!(dev.iter().all(|r| !train_seeds.contains(&r.seed)));
    let mut net = text(Net::new(&spec, 147295, Precision::F16))?;
    let mut order: Vec<_> = (0..train.len()).collect();
    let mut rng = StdRng::seed_from_u64(147295);
    let sampler = Sampler::start(&out.join("gpu.csv"))?;
    let mut log = fs::File::create_new(out.join("epochs.jsonl"))?;
    let mut best = f64::INFINITY;
    let mut steps = 0;
    for epoch in 0..=epochs {
        let start = Instant::now();
        let t0 = unix_ms();
        if epoch > 0 {
            order.shuffle(&mut rng);
            for chunk in order.chunks(batch) {
                steps += 1;
                let refs: Vec<_> = chunk.iter().map(|&i| &train[i].example).collect();
                text(net.policy_batch(&refs, Some(0.00025 * (steps as f32 / 50.).min(1.))))?;
            }
            text(net.synchronize())?;
        }
        let sec = start.elapsed().as_secs_f64();
        let t1 = unix_ms();
        let mut loss = 0.;
        for chunk in dev.chunks(batch) {
            let refs: Vec<_> = chunk.iter().map(|r| &r.example).collect();
            loss += text(net.policy_batch(&refs, None))?
                .into_iter()
                .map(f64::from)
                .sum::<f64>();
        }
        loss /= dev.len() as f64;
        ensure!(loss.is_finite(), "nonfinite validation");
        let (util, mem, samples) = sampler.window(t0, t1);
        let row = json!({"epoch":epoch,"train_roots":order.len(),"dev_roots":dev.len(),"validation_full_field_nll":loss,"parameters":spec.parameters(),"examples_s":(epoch>0).then(||order.len() as f64/sec),"gpu_mean_pct":util,"peak_mib":mem,"samples":samples});
        println!("{row}");
        writeln!(log, "{row}")?;
        if loss < best {
            text(net.save(&out.join("policy.best")))?;
            best = loss;
        }
    }
    drop(net);
    let net = text(Net::load(&out.join("policy.best"), Precision::F16))?;
    let grade = decision(&net, &root.join("dev"), &lex, &klv)?;
    println!("{grade}");
    writeln!(log, "{grade}")?;
    Ok(())
}

// A frozen checkpoint, one bag-8+ position per fresh development seed, and two
// independent continuation policies. Every agreeing choice contributes zero.
pub fn screen(args: &[String], distribution: Option<&Path>) -> Result<()> {
    use crab_core::player::{
        Candidate, cutoff,
        searched_settlement::Deals,
    };
    use rand::RngCore;
    use std::{collections::HashSet, time::Duration};
    let (args, skip) = if let [base @ .., offset] = args
        && base.len() == 10
    {
        (base, offset.parse::<usize>()?)
    } else {
        (args, 0)
    };
    let [
        graph,
        leaves,
        facts,
        release,
        weights,
        output,
        roots,
        worlds,
        ms,
        threads,
    ] = args
    else {
        anyhow::bail!(
            "policy-screen KWG KLV FACTUAL SEARCHED_RELEASE WEIGHTS NEW_JSONL ROOTS WORLDS MS THREADS [SKIP]"
        )
    };
    let (limit, worlds, ms, threads): (usize, usize, u64, usize) = (
        roots.parse()?,
        worlds.parse()?,
        ms.parse()?,
        threads.parse()?,
    );
    ensure!(limit >= 2 && worlds > 0 && ms > 0 && threads > 0);
    let mut exclude = HashSet::new();
    let plan = searched_root::read(&Path::new(release).join("dev"), |g| {
        exclude.insert(g.seed);
        Ok(())
    })?;
    ensure!(
        factual::digest(graph.as_ref())? == factual::GRAPH
            && plan["klv"] == factual::digest(leaves.as_ref())?
    );
    let mut positions = Vec::new();
    factual::read(facts.as_ref(), "dev", |r| {
        if r.eligible && r.input.bag >= 8 && r.input.scoreless < 5 && !exclude.contains(&r.seed) {
            positions.push(r);
        }
        Ok(())
    })?;
    positions.shuffle(&mut StdRng::seed_from_u64(0x82c68d12));
    let mut ids = HashSet::new();
    positions.retain(|r| {
        exclude.insert(r.seed)
            && ids.insert(factual::identity(
                &r.input.board,
                &r.input.rack,
                r.input.scores,
                r.input.bag,
                r.input.scoreless,
            ))
    });
    ensure!(positions.len() >= limit.checked_add(skip).context("root count overflow")?);
    let lex = text(Kwg::from_bytes(&fs::read(graph)?))?;
    let klv = text(Klv::from_bytes(&fs::read(leaves)?))?;
    let loading = Instant::now();
    let net = text(Net::load(weights.as_ref(), Precision::F16))?;
    text(net.synchronize())?;
    let load_ms = loading.elapsed().as_secs_f64() * 1000.;
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let mut critic = distribution
        .map(|p| text(Net::load(p, Precision::F16)))
        .transpose()?;
    let critic_sha = distribution.map(factual::digest).transpose()?;
    let use_distribution = critic.is_some();
    let mut log = fs::File::create_new(output)?;
    writeln!(
        log,
        "{}",
        json!({"distribution":critic_sha,"executable":factual::digest(&std::env::current_exe()?)?,"checkpoint":factual::digest(weights.as_ref())?,"model_load_ms":load_ms,"facts":factual::digest(&Path::new(facts).join("manifest.json"))?,"excluded_release":factual::digest(&Path::new(release).join("dev/release.json"))?,"skip":skip,"roots":limit,"worlds":worlds,"ms":ms,"threads":threads})
    )?;
    // Response selectors enter their first timed turn without a model forward pass.
    lex.word_map();
    let response = matches!(net.spec().head, Head::Response | Head::ResponseAfter | Head::ResponseControl);
    if !response {
        let warm = Query::new(&lex, &positions[0].input.view());
        text(net.dangers(&warm, &[Action::Pass]))?;
    }
    if let Some(model) = critic.as_mut() {
        let view = positions[0].input.view();
        let c = Candidate {
            action: Action::Pass,
            score: 0,
            prior: 0.,
            samples: 0,
            mean: 0.,
        };
        let warm = crab_inference::spatial::distribution::OutcomeInput::new(&lex, &view, &c);
        text(model.outcome_batch(&[&warm], None))?;
    }
    for (ordinal, r) in positions.iter().skip(skip).take(limit).enumerate() {
        let v = r.input.view();
        let seed = r.seed ^ 0x91fed703;
        let control = || {
            let start = Instant::now();
            let result = cutoff::search_deep(
                &lex,
                &klv,
                &v,
                seed,
                start + Duration::from_millis(ms),
                u64::MAX,
                &workers,
            );
            (result, start.elapsed().as_secs_f64() * 1000.)
        };
        let mut response_timing = None;
        let mut candidate = |cached: bool| -> Result<_> {
            let start = Instant::now();
            let (result, direct) = if response {
                let (choice,direct,timing)=super::response_search::turn(&net,&lex,&klv,&v,r.input.bag.into(),seed,
                    start + Duration::from_millis(ms),&workers,cached)?;
                if cached { response_timing=Some(timing); }
                (choice,direct)
            } else if use_distribution {
                crab_arena::policy_search::distribution_turn(
                    &net,
                    if cached { critic.as_mut() } else { None },
                    &lex,
                    &klv,
                    &v,
                    r.input.bag.into(),
                    seed,
                    start + Duration::from_millis(ms),
                    u64::MAX,
                    &workers,
                )?
            } else {
                crab_arena::policy_search::turn(
                    &net,
                    &lex,
                    &klv,
                    &v,
                    usize::from(r.input.bag),
                    cached,
                    seed,
                    start + Duration::from_millis(ms),
                    u64::MAX,
                    &workers,
                )?
            };
            Ok((result, start.elapsed().as_secs_f64() * 1000., direct))
        };
        let ((base, base_ms), (netpick, net_ms, direct)) = if ordinal % 2 == 0 {
            (control(), candidate(use_distribution || net.spec().public)?)
        } else {
            let c = candidate(use_distribution || net.spec().public)?;
            (control(), c)
        };
        let mut picks = vec![
            direct[0],
            direct[1],
            (base.action, base.score),
            (netpick.action, netpick.score),
        ];
        let mut pairs = vec![[0, 1], [2, 3]];
        let mut ablation = None;
        if use_distribution || net.spec().public {
            let (same, time, _) = candidate(false)?;
            ablation = Some((time, same.rounds));
            picks.push((same.action, same.score));
            pairs.push([4, 3]);
        }
        let mut needed: Vec<_> = pairs
            .into_iter()
            .filter(|p| picks[p[0]] != picks[p[1]])
            .flatten()
            .map(|i| picks[i])
            .collect();
        needed.sort_unstable();
        needed.dedup();
        let deals = Deals::new(&lex, &v);
        let mut rng = StdRng::seed_from_u64(r.seed ^ 0x6de31741);
        let outer: Vec<_> = (0..worlds).map(|_| rng.next_u64()).collect();
        let outcomes=grade_actions(&workers,&deals,&klv,&outer,&needed)?;
        let picks_indices: Vec<_> = picks
            .iter()
            .map(|a| needed.iter().position(|x| x == a))
            .collect();
        writeln!(
            log,
            "{}",
            json!({"seed":r.seed,"leg":r.leg,"ply":r.ply,"bag":r.input.bag,"response_timing":response_timing,"same_union_greedy":ablation,"picks":picks.iter().map(|(a,s)|(format!("{a:?}"),s)).collect::<Vec<_>>(),"pick_indices":picks_indices,"outer":outer,"settled_spreads":outcomes,"native_ms":base_ms,"candidate_ms":net_ms,"native_rounds":base.rounds,"candidate_rounds":netpick.rounds})
        )?;
        log.flush()?;
    }
    Ok(())
}

pub fn map_audit(args: &[String]) -> Result<()> {
    let [graph, leaves, release, checkpoint] = args else {
        anyhow::bail!("policy-map-audit KWG KLV SEARCHED_RELEASE WEIGHTS")
    };
    ensure!(factual::digest(graph.as_ref())? == factual::GRAPH);
    let lex = text(Kwg::from_bytes(&fs::read(graph)?))?;
    let klv = text(Klv::from_bytes(&fs::read(leaves)?))?;
    let model = text(Net::load(checkpoint.as_ref(), Precision::F16))?;
    let mut views = vec![];
    searched_root::read(&Path::new(release).join("dev"), |g| {
        if views.len() < 32 {
            views.push(g.view_and_candidates()?.0);
        }
        Ok(())
    })?;
    let boards: Vec<_> = views
        .iter()
        .map(|v| Query::public_cells(&crab_core::movegen::Prepared::new(&lex, &v.board), &v.board))
        .collect();
    let maps = text(model.public_move_maps(&boards))?;
    let mut max = 0f32;
    let mut total = 0;
    let mut top_changes = 0;
    for (v, map) in views.iter().zip(maps) {
        let bag = v.unseen.iter().map(|&x| usize::from(x)).sum::<usize>() - v.opponent_rack_size;
        let actions: Vec<_> = generate(&lex, &v.board, &[v.rack], bag)
            .into_iter()
            .map(|m| m.action)
            .collect();
        let score = |a: Action| (map.danger(a) + 3.).clamp(0., 6.);
        let prepared = crab_core::movegen::Prepared::new(&lex, &v.board);
        let bounded =
            crab_core::movegen::words::best_penalized_klv(&prepared, &v.rack, bag, &klv, 3., score);
        let brute = field(&lex, &klv, v, bag)
            .into_iter()
            .map(|(a, e)| (a, e - score(a)))
            .max_by(|(a, x), (b, y)| x.total_cmp(y).then(b.cmp(a)))
            .context("legal moves")?;
        ensure!(
            (bounded.action, bounded.equity) == brute,
            "bounded neural generator disagrees"
        );
        let values = text(model.dangers(&Query::new(&lex, v), &actions))?;
        let cached: Vec<_> = actions.iter().map(|&a| map.danger(a)).collect();
        let min = |xs: &[f32]| (0..xs.len()).min_by(|&a, &b| xs[a].total_cmp(&xs[b]));
        top_changes += usize::from(min(&cached) != min(&values));
        for (a, b) in cached.into_iter().zip(values) {
            ensure!(a.is_finite() && b.is_finite());
            max = max.max((a - b).abs());
            total += 1;
        }
    }
    println!(
        "{}",
        json!({"boards":views.len(),"action_scores":total,"max_abs_points":max,"min_danger_changes":top_changes})
    );
    ensure!(max < 0.1, "batched and scalar inference disagree");
    Ok(())
}

fn grade_actions(
    workers: &rayon::ThreadPool,
    deals: &crab_core::player::searched_settlement::Deals<'_>,
    klv: &Klv,
    outer: &[u64],
    needed: &[(Action, i32)],
) -> Result<Vec<Vec<[i32; 2]>>> {
    use crab_core::player::{Candidate, searched_settlement::Policy};
    let outcomes: Result<Vec<_>> = workers.install(|| {
        outer
            .par_iter()
            .map(|&w| {
                let fork = deals.fork(&deals.sample(w));
                needed
                    .iter()
                    .map(|&(action, score)| {
                        let forced = fork.play(&Candidate {
                            action,
                            score,
                            prior: 0.,
                            samples: 0,
                            mean: 0.,
                        });
                        let settle = |p| {
                            forced
                                .settle(klv, p, 8, 8192)
                                .map(|s| s.spread)
                                .map_err(anyhow::Error::msg)
                        };
                        Ok([settle(Policy::Greedy)?, settle(Policy::Searched)?])
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect()
    });
    outcomes
}

/// Reprice immutable choices on fresh deals without rerunning their timed race.
pub fn regrade(args: &[String]) -> Result<()> {
    use crab_core::player::searched_settlement::Deals;
    use rand::RngCore;
    let [graph, leaves, facts, choices, worlds, threads, output] = args else {
        anyhow::bail!("policy-regrade KWG KLV FACTUAL FROZEN_CHOICES WORLDS THREADS NEW_JSONL")
    };
    let worlds: usize = worlds.parse()?;
    let threads: usize = threads.parse()?;
    ensure!(
        worlds > 0
            && threads > 0
            && factual::digest(graph.as_ref())? == factual::GRAPH
            && factual::digest(leaves.as_ref())?
                == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let mut lines = BufReader::new(fs::File::open(choices)?).lines();
    let mut header: serde_json::Value =
        serde_json::from_str(&lines.next().context("missing header")??)?;
    ensure!(header["facts"] == factual::digest(&Path::new(facts).join("manifest.json"))?);
    let mut rows = lines
        .map(|l| Ok(serde_json::from_str::<serde_json::Value>(&l?)?))
        .collect::<Result<Vec<_>>>()?;
    ensure!(header["roots"] == rows.len() && !rows.is_empty());
    let key = |r: &serde_json::Value| -> Result<(u64, u8, u16)> {
        Ok((
            r["seed"].as_u64().context("seed")?,
            r["leg"].as_u64().context("leg")?.try_into()?,
            r["ply"].as_u64().context("ply")?.try_into()?,
        ))
    };
    let mut inputs: std::collections::HashMap<_, _> = rows
        .iter()
        .map(|r| Ok((key(r)?, None)))
        .collect::<Result<_>>()?;
    ensure!(
        inputs.len() == rows.len()
            && inputs
                .keys()
                .map(|v| v.0)
                .collect::<std::collections::HashSet<_>>()
                .len()
                == rows.len()
    );
    factual::read(facts.as_ref(), "dev", |r| {
        if let Some(slot) = inputs.get_mut(&(r.seed, r.leg, r.ply)) {
            ensure!(r.eligible && slot.is_none());
            *slot = Some(r.input);
        }
        Ok(())
    })?;
    let lex = text(Kwg::from_bytes(&fs::read(graph)?))?;
    let klv = text(Klv::from_bytes(&fs::read(leaves)?))?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let path = Path::new(output);
    let mut log = tempfile::NamedTempFile::new_in(
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    header["frozen_choices_sha256"] = json!(factual::digest(choices.as_ref())?);
    header["worlds"] = json!(worlds);
    header["grading_executable"] = json!(factual::digest(&std::env::current_exe()?)?);
    writeln!(log, "{header}")?;
    for r in &mut rows {
        let (seed, leg, ply) = key(r)?;
        let x = inputs
            .remove(&(seed, leg, ply))
            .flatten()
            .context("missing factual position")?;
        let v = x.view();
        let legal = generate(&lex, &v.board, &[v.rack], usize::from(x.bag));
        let keys: std::collections::HashMap<_, _> = legal
            .into_iter()
            .map(|m| ((format!("{:?}", m.action), m.score), (m.action, m.score)))
            .collect();
        let picks: Vec<(String, i32)> = serde_json::from_value(r["picks"].clone())?;
        let indices: Vec<Option<usize>> = serde_json::from_value(r["pick_indices"].clone())?;
        ensure!(
            (4..=5).contains(&picks.len())
                && indices.len() == picks.len()
                && indices.iter().flatten().all(|&i| i < picks.len())
        );
        for (a, b) in [(0, 1), (2, 3), (4, 3), (2, 4)] {
            if a < picks.len() && b < picks.len() && picks[a] != picks[b] {
                ensure!(
                    indices[a].is_some() && indices[b].is_some(),
                    "changed choice missing from grade"
                );
            }
        }
        let n = indices.iter().flatten().copied().max().map_or(0, |i| i + 1);
        ensure!(n <= picks.len());
        let mut needed = vec![None; n];
        for (p, idx) in picks.iter().zip(indices) {
            let &mv = keys.get(p).context("invalid frozen move")?;
            if let Some(i) = idx {
                ensure!(needed[i].replace(mv).is_none_or(|old| old == mv));
            }
        }
        let needed = needed
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .context("incomplete action mapping")?;
        let mut rng = StdRng::seed_from_u64(0x3291eab673 ^ seed);
        let outer: Vec<_> = (0..worlds).map(|_| rng.next_u64()).collect();
        let deals = Deals::new(&lex, &v);
        r["settled_spreads"] = json!(grade_actions(&pool, &deals, &klv, &outer, &needed)?);
        r["outer"] = json!(outer);
        writeln!(log, "{r}")?;
    }
    log.flush()?;
    log.persist_noclobber(path)?;
    Ok(())
}
