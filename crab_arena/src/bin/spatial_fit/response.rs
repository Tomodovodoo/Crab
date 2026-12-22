use super::*;
use crab_core::player::{match_expectation, searched_settlement::Deals, shortlist};
use rayon::prelude::*;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{collections::HashSet, io::BufWriter};

#[derive(Serialize, Deserialize)]
struct Arm {
    action: Key,
    score: i32,
    equity: f32,
    anchor: f64,
    // Draw half, then D2/D6 native match expectation.
    halves: [[f64; 2]; 2],
}

#[derive(Serialize, Deserialize)]
struct Contest {
    seed: u64,
    identity: [u8; 32],
    board: Vec<u8>,
    rack: [u8; 27],
    scores: [i32; 2],
    bag: u8,
    opponent_count: u8,
    scoreless: u8,
    arms: Vec<Arm>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    worlds: Vec<RackWorld>,
}

#[derive(Serialize, Deserialize)]
struct RackWorld {
    rack: [u8; 27],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    refilled: Vec<[u8; 27]>,
    d2: Vec<f64>,
    d6_halves: Vec<[f64; 2]>,
    // For each sibling, mean squared one-world D6 difference from rank one.
    gap_second: Vec<f64>,
}

fn price_rack(
    deals: &Deals<'_>,
    klv: &crab_core::klv::Klv,
    field: &[Candidate],
    seed: u64,
    orders: usize,
    kept: &[([u8; 27], usize)],
    refill_sizes: &[usize],
) -> RackWorld {
    let deal = deals.sample(seed);
    let mut result = RackWorld {
        rack: deal.responder,
        refilled: kept
            .iter()
            .map(|&(r, n)| deal.refilled_racks(r, n)[0])
            .collect(),
        d2: vec![0.; field.len()],
        d6_halves: vec![[0.; 2]; field.len()],
        gap_second: vec![0.; field.len()],
    };
    let mut rng = StdRng::seed_from_u64(seed ^ 0x5253504f4e444552);
    use rand::RngCore;
    for j in 0..orders {
        let tape = deal.resample_refills(rng.next_u64(), refill_sizes);
        let fork = deals.fork(&tape);
        let mut leader = 0.;
        for (i, c) in field.iter().enumerate() {
            let child = fork.play(c);
            let six = child.cutoff(klv, 5);
            if i == 0 {
                leader = six;
            }
            result.d2[i] += child.cutoff(klv, 1) / orders as f64;
            result.d6_halves[i][j % 2] += six / (orders / 2) as f64;
            result.gap_second[i] += (six - leader).powi(2) / orders as f64;
        }
    }
    result
}

pub(super) fn labels(args: &[String], mode: &str) -> Result<()> {
    let couple_turns = mode == "response-coupled-terminal";
    let settled = couple_turns || mode == "response-terminal";
    let refills = mode == "response-refills";
    let (args, orders) = if refills || mode == "response-worlds" {
        let (n, base) = args
            .split_last()
            .context("response-worlds needs independent bag orders per rack")?;
        let n: usize = n.parse()?;
        ensure!(n >= 2 && n % 2 == 0);
        (base, Some(n))
    } else {
        (args, None)
    };
    let (args, offset, first_draw) = match args {
        [base @ .., skip, draw] if base.len() == 6 => {
            (base, skip.parse::<usize>()?, draw.parse::<u64>()?)
        }
        [base @ .., skip] if base.len() == 6 => (base, skip.parse::<usize>()?, 0),
        base => (base, 0, 0),
    };
    let [dir, graph, leaves, count, draws, out] = args else {
        anyhow::bail!(
            "response-labels SEARCHED_PARTITION KWG KLV ROOTS EVEN_DRAWS NEW_JSONL [SKIP [FIRST_DRAW]]"
        )
    };
    let count: usize = count.parse()?;
    let draws: usize = draws.parse()?;
    ensure!(
        count > 0 && draws >= 2 && draws % 2 == 0 && first_draw.checked_add(draws as u64).is_some()
    );
    let dir = Path::new(dir);
    let mut seeds = HashSet::new();
    let mut roots = vec![];
    let plan = searched_root::read(dir, |g| {
        if roots.len() < count
            && g.bag >= 8
            && g.scoreless < 5
            && seeds.insert(g.seed)
            && seeds.len() > offset
        {
            roots.push(g);
        }
        Ok(())
    })?;
    ensure!(
        roots.len() == count
            && factual::digest(graph.as_ref())? == factual::GRAPH
            && plan["klv"] == factual::digest(leaves.as_ref())?
            && plan["candidate_policy"] == "eligible played plus strongest distinct classical"
    );
    let lex = text(Kwg::from_bytes(&fs::read(graph)?))?;
    let klv = text(crab_core::klv::Klv::from_bytes(&fs::read(leaves)?))?;
    lex.word_map();
    let path = Path::new(out);
    let mut tmp = tempfile::NamedTempFile::new_in(
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    {
        let mut f = BufWriter::new(tmp.as_file_mut());
        let horizons = if settled {
            json!([2, "searched-terminal"])
        } else {
            json!([2, 6])
        };
        writeln!(
            f,
            "{}",
            json!({"schema":if orders.is_some() {"response-rack-contest-v1"} else {"response-contest-v1"},"turn_coupled":couple_turns,"orders":orders,"conditioned_refills":refills,"split":plan["split"],"release":factual::digest(&dir.join("release.json"))?,"draws":draws,"roots":count,"field":4,"offset":offset,"first_draw":first_draw,"horizons":horizons,"terminal_policy":settled.then_some("both seats top4, 2-ply, inner 8, empty cap 8192"),"executable":factual::digest(&std::env::current_exe()?)?})
        )?;
        for group in roots.chunks(16) {
            let rows: Result<Vec<_>> = group
                .par_iter()
                .map(|g| {
                    let (v, _) = g.view_and_candidates()?;
                    let field = shortlist(&lex, &klv, &v, 4);
                    let deals = Deals::new(&lex, &v);
                    let mut arms: Vec<_> = field
                        .iter()
                        .map(|c| Arm {
                            action: c.action.into(),
                            score: c.score,
                            equity: c.prior,
                            anchor: match_expectation::value(
                                f64::from(v.scores[0] - v.scores[1]) + f64::from(c.prior),
                                usize::from(g.bag)
                                    - if let Action::Place(s) = c.action {
                                        s.iter().filter(|&&v| v != 0).count()
                                    } else {
                                        0
                                    },
                                1,
                                false,
                            ),
                            halves: [[0.; 2]; 2],
                        })
                        .collect();
                    let kept: Vec<_> = if refills {
                        field
                            .iter()
                            .map(|c| {
                                let used = c.action.consumed();
                                (
                                    std::array::from_fn(|t| v.rack[t] - used[t]),
                                    used.iter().map(|&n| usize::from(n)).sum::<usize>(),
                                )
                            })
                            .collect()
                    } else {
                        vec![]
                    };
                    let mut sizes: Vec<_> = kept.iter().map(|x| x.1).collect();
                    sizes.sort_unstable();
                    sizes.dedup();
                    let mut worlds = vec![];
                    for draw in 0..draws {
                        let mut h = Sha256::new();
                        h.update(b"crab-response-contest-v1");
                        h.update(g.identity);
                        h.update((first_draw + draw as u64).to_le_bytes());
                        let seed = u64::from_le_bytes(h.finalize()[..8].try_into()?);
                        if let Some(n) = orders {
                            let world = price_rack(&deals, &klv, &field, seed, n, &kept, &sizes);
                            for (i, arm) in arms.iter_mut().enumerate() {
                                let acc = &mut arm.halves[draw % 2];
                                acc[0] += world.d2[i] / (draws / 2) as f64;
                                acc[1] +=
                                    (world.d6_halves[i][0] + world.d6_halves[i][1]) / draws as f64;
                            }
                            worlds.push(world);
                            continue;
                        }
                        let deal = deals.sample(seed);
                        let root = deals.fork(&deal);
                        let mut tape = couple_turns.then(|| {
                            crab_core::player::searched_settlement::TurnDraws::new(
                                seed ^ 0x726566696c6c73,
                            )
                        });
                        for (candidate, arm) in field.iter().zip(&mut arms) {
                            let after = root.play(candidate);
                            let (two, six) = if settled {
                                let outcome = after
                                    .settle_with_draws(
                                        &klv,
                                        crab_core::player::searched_settlement::Policy::Searched,
                                        8,
                                        8192,
                                        tape.as_mut(),
                                    )
                                    .map_err(anyhow::Error::msg)?;
                                (
                                    after.cutoff(&klv, 1),
                                    f64::from(outcome.spread.signum() + 1) / 2.,
                                )
                            } else {
                                let [two, six, _, _] = after.cutoff_panel(&klv);
                                (two, six)
                            };
                            for (sum, value) in arm.halves[draw % 2].iter_mut().zip([two, six]) {
                                *sum += value / (draws / 2) as f64;
                            }
                        }
                    }
                    Ok(Contest {
                        seed: g.seed,
                        identity: g.identity,
                        board: v.board.to_vec(),
                        rack: v.rack,
                        scores: v.scores,
                        bag: g.bag,
                        opponent_count: g.opponent_count,
                        scoreless: g.scoreless,
                        arms,
                        worlds,
                    })
                })
                .collect();
            for row in rows? {
                serde_json::to_writer(&mut f, &row)?;
                writeln!(f)?;
            }
        }
        f.flush()?;
    }
    tmp.persist_noclobber(path)?;
    Ok(())
}

use crab_core::{movegen::Prepared, player::Candidate};
use crab_inference::spatial::response::{BoardCells, ReplyField, ReplyQuery};

struct TrainingRoot {
    seed: u64,
    cells: BoardCells,
    queries: Vec<ReplyQuery>,
    targets: Vec<f32>,
    width: usize,
    // Absolute D6 values by simulated rack, followed by the single-world gap variance.
    control: Option<(Vec<Vec<f64>>, f64)>,
}

fn read_examples(path: &Path, split: &str, lex: &Kwg, head: Head) -> Result<Vec<TrainingRoot>> {
    let mut lines = BufReader::new(fs::File::open(path)?).lines();
    let header: serde_json::Value =
        serde_json::from_str(&lines.next().context("missing contest header")??)?;
    ensure!(
        header["schema"]
            == if head == Head::ResponseControl {
                "response-rack-contest-v1"
            } else {
                "response-contest-v1"
            }
            && (head != Head::ResponseControl || header["conditioned_refills"] == true)
            && header["split"] == split
            && header["horizons"] == json!([2, 6])
    );
    let mut roots = vec![];
    let mut seeds = HashSet::new();
    for line in lines {
        let rec: Contest = serde_json::from_str(&line?)?;
        ensure!(seeds.insert(rec.seed) && !rec.arms.is_empty());
        let board: [u8; 225] = rec.board.as_slice().try_into()?;
        let mut unseen = [0; 27];
        for t in crab_inference::fixture::unseen(&board, &rec.rack) {
            unseen[t as usize] += 1;
        }
        let v = View {
            board,
            rack: rec.rack,
            unseen,
            scores: rec.scores,
            scoreless: rec.scoreless,
            opponent_rack_size: usize::from(rec.opponent_count),
            last: None,
        };
        ensure!(
            unseen.iter().map(|&n| usize::from(n)).sum::<usize>()
                == v.opponent_rack_size + usize::from(rec.bag)
        );
        let before = Prepared::new(lex, &board);
        let mut queries = vec![];
        let mut targets = vec![];
        for arm in &rec.arms {
            let candidate = Candidate {
                action: action(&arm.action),
                score: arm.score,
                prior: arm.equity,
                samples: 0,
                mean: 0.,
            };
            queries.push(text(ReplyQuery::on_board(
                head, lex, &before, &v, &candidate,
            ))?);
            targets.push(((arm.halves[0][0] + arm.halves[1][0]) * 0.5) as f32);
        }
        let width = queries.len();
        let control = if head == Head::ResponseControl {
            let n = rec.worlds.len();
            ensure!(n >= 2 && width >= 2 && header["draws"] == n);
            let means: Vec<Vec<f64>> = rec
                .worlds
                .iter()
                .map(|w| w.d6_halves.iter().map(|h| (h[0] + h[1]) * 0.5).collect())
                .collect();
            ensure!(rec.worlds.iter().all(|w| w.refilled.len() == width
                && w.d6_halves.len() == width
                && w.gap_second.len() == width));
            let public: Vec<f64> = (0..width)
                .map(|j| means.iter().map(|a| a[j]).sum::<f64>() / n as f64)
                .collect();
            targets = public.iter().map(|&p| p as f32).collect();
            let mut variance = 0.;
            for a in 1..width {
                let sum = (public[a] - public[0]) * n as f64;
                let ss = means.iter().map(|m| (m[a] - m[0]).powi(2)).sum::<f64>();
                variance += rec.worlds.iter().map(|w| w.gap_second[a]).sum::<f64>() / n as f64
                    - (sum * sum - ss) / (n * (n - 1)) as f64;
            }
            for (w, m) in rec.worlds.iter().zip(&means) {
                let opponent = lex.word_map().seven_letter_words(&w.rack);
                for a in 0..width {
                    let mover = w.refilled[a];
                    let query = queries[a].sampled_racks(
                        &mover,
                        &w.rack,
                        [lex.word_map().seven_letter_words(&mover), opponent],
                    );
                    queries.push(query);
                    // The other racks estimate the position mean independently of this target.
                    let centered = (m[a] - public[a]) * n as f64 / (n - 1) as f64;
                    targets.push((0.5 + 0.5 * centered) as f32);
                }
            }
            Some((means, variance / (width - 1) as f64))
        } else {
            None
        };
        roots.push(TrainingRoot {
            seed: rec.seed,
            width,
            control,
            cells: Query::public_cells(&before, &board),
            queries,
            targets,
        });
    }
    ensure!(header["roots"] == roots.len() && !roots.is_empty());
    Ok(roots)
}

fn batch(
    net: &mut Net,
    roots: &[TrainingRoot],
    ids: &[usize],
    lr: Option<f32>,
) -> Result<[f64; 4]> {
    let cells: Vec<_> = ids.iter().map(|&i| roots[i].cells).collect();
    let fields: Vec<_> = ids
        .iter()
        .enumerate()
        .flat_map(|(board, &i)| {
            roots[i]
                .queries
                .chunks_exact(roots[i].width)
                .map(move |queries| ReplyField { board, queries })
        })
        .collect();
    let targets: Vec<_> = ids
        .iter()
        .flat_map(|&i| roots[i].targets.iter().copied())
        .collect();
    let pred = text(net.response_fields(&cells, &fields, lr.map(|v| (targets.as_slice(), v))))?;
    let mut error = 0.;
    let mut gain = 0.;
    let mut removed = 0.;
    let mut variance = 0.;
    if lr.is_none() {
        let mut off = 0;
        for &i in ids {
            let root = &roots[i];
            let y = &root.targets[..root.width];
            let p = &pred[off..off + y.len()];
            let mean = p.iter().zip(y).map(|(p, t)| f64::from(p - t)).sum::<f64>() / y.len() as f64;
            error += p
                .iter()
                .zip(y)
                .map(|(p, t)| (f64::from(p - t) - mean).powi(2))
                .sum::<f64>()
                / y.len() as f64;
            let best = (0..p.len())
                .max_by(|&a, &b| p[a].total_cmp(&p[b]).then(b.cmp(&a)))
                .unwrap();
            gain += f64::from(y[best] - y[0]);
            if let Some((means, var)) = &root.control {
                let n = means.len();
                let worlds = &pred[off + root.width..off + root.queries.len()];
                for a in 1..root.width {
                    let mut f = Vec::with_capacity(n);
                    for scores in worlds.chunks_exact(root.width) {
                        f.push(2. * f64::from(scores[a] - scores[0]));
                    }
                    let mean_f = f.iter().sum::<f64>() / n as f64;
                    let mean_y = means.iter().map(|m| m[a] - m[0]).sum::<f64>() / n as f64;
                    for (value, truth) in f.iter().zip(means) {
                        let df = value - mean_f;
                        removed += (2. * df * (truth[a] - truth[0] - mean_y) - df * df)
                            / ((n - 1) * (root.width - 1)) as f64;
                    }
                }
                variance += var;
            }
            off += root.queries.len();
        }
    }
    Ok([error, gain, removed, variance])
}

pub(super) fn fit(args: &[String]) -> Result<()> {
    let (args, name, average) = match args {
        [base @ .., recipe] if base.len() == 5 => match recipe.as_str() {
            "after" => (base, "response-after", false),
            "control" => (base, "response-control", true),
            "after-ema" => (base, "response-after", true),
            _ => anyhow::bail!("unknown response recipe"),
        },
        base => (base, "response", false),
    };
    let [graph, train, dev, out, epochs] = args else {
        anyhow::bail!(
            "response-fit KWG TRAIN_LABELS DEV_LABELS NEW_DIR EPOCHS [after|after-ema|control]"
        )
    };
    ensure!(factual::digest(graph.as_ref())? == factual::GRAPH);
    let lex = text(Kwg::from_bytes(&fs::read(graph)?))?;
    let spec = text(Spec::parse(&format!(
        "w256e4;public;c3,m,a,m,a,m,g,m,a,m;{name}"
    )))?;
    let train = read_examples(train.as_ref(), "train", &lex, spec.head)?;
    let dev = read_examples(dev.as_ref(), "dev", &lex, spec.head)?;
    let seeds: HashSet<_> = train.iter().map(|r| r.seed).collect();
    ensure!(dev.iter().all(|r| !seeds.contains(&r.seed)));
    let epochs: usize = epochs.parse()?;
    ensure!(epochs > 0);
    let out = Path::new(out);
    fs::create_dir(out)?;
    let sampler = Sampler::start(&out.join("gpu.csv"))?;
    let mut log = fs::File::create_new(out.join("epochs.jsonl"))?;
    let mut net = text(Net::new(&spec, 81728, Precision::F16))?;
    let mut rng = StdRng::seed_from_u64(81728);
    let mut order: Vec<_> = (0..train.len()).collect();
    let validation: Vec<_> = (0..dev.len()).collect();
    let mut best = f64::INFINITY;
    for epoch in 0..=epochs {
        order.shuffle(&mut rng);
        let start = unix_ms();
        if epoch > 0 {
            for ids in order.chunks(32) {
                batch(&mut net, &train, ids, Some(0.0001 / (epoch as f32).sqrt()))?;
            }
            text(net.synchronize())?;
        }
        let end = unix_ms();
        if average {
            text(net.swap_average())?;
        }
        let mut mse = 0.;
        let mut gain = 0.;
        let mut removed = 0.;
        let mut variance = 0.;
        for ids in validation.chunks(32) {
            let [m, g, r, v] = batch(&mut net, &dev, ids, None)?;
            removed += r;
            variance += v;
            mse += m / dev.len() as f64;
            gain += 100. * g / dev.len() as f64;
        }
        let (util, mem, samples) = sampler.window(start, end);
        let row = json!({"epoch":epoch,"roots":train.len(),"validation_roots":dev.len(),"parameters":spec.parameters(),"ema":average,
            "spec":spec.text(),"centered_mp_mse":mse,"teacher_gain_per_100":gain,"native_variance_removed":(variance>0.).then(||removed/variance),"gpu_mean_pct":util,"gpu_samples":samples,
            "peak_mib":mem,"roots_s":(epoch>0).then(||1000.*train.len() as f64/(end-start) as f64),"start_ms":start,"end_ms":end});
        println!("{row}");
        writeln!(log, "{row}")?;
        let metric = if name == "response-control" {
            -removed / variance
        } else {
            mse
        };
        ensure!(metric.is_finite());
        if metric < best {
            text(net.save(&out.join("best.crabsp")))?;
            best = metric;
        }
        if average {
            text(net.swap_average())?;
        }
    }
    Ok(())
}

/// Exercise the full public trunk on one authenticated development root.
pub(super) fn trunk_audit(args: &[String]) -> Result<()> {
    let (graph, dev, checkpoint) = match args {
        [g, d] => (g, d, None),
        [g, d, model] => (g, d, Some(Path::new(model))),
        _ => anyhow::bail!("response-trunk-audit KWG DEV_REFILL_LABELS [CHECKPOINT]"),
    };
    ensure!(factual::digest(graph.as_ref())? == factual::GRAPH);
    let lex = text(Kwg::from_bytes(&fs::read(graph)?))?;
    let roots = read_examples(dev.as_ref(), "dev", &lex, Head::ResponseControl)?;
    let root = &roots[0];
    let q = &root.queries[root.width..2 * root.width];
    for (name, precision) in [("f32", Precision::F32), ("f16", Precision::F16)] {
        let (tensors, forward, relative, switched, gap) = text(
            crab_inference::spatial::response::audit_trunk(&root.cells, q, precision, checkpoint),
        )?;
        println!(
            "{}",
            json!({"precision":name,"seed":root.seed,"checkpoint":checkpoint.map(factual::digest).transpose()?,"tensors":tensors,"forward_max":forward,"gradient_max_relative":relative,
                   "switched_max_channels":switched,"largest_max_gap":gap})
        );
    }
    Ok(())
}

/// Independent per-seed variance ledger for a frozen sampled-rack checkpoint.
pub(super) fn control_grade(args: &[String]) -> Result<()> {
    let [graph, labels, model, output] = args else {
        anyhow::bail!("response-control-grade KWG DEV_LABELS CHECKPOINT NEW_JSONL")
    };
    ensure!(factual::digest(graph.as_ref())? == factual::GRAPH);
    let lex = text(Kwg::from_bytes(&fs::read(graph)?))?;
    let mut net = text(Net::load(model.as_ref(), Precision::F16))?;
    ensure!(net.spec().head == Head::ResponseControl);
    let roots = read_examples(labels.as_ref(), "dev", &lex, net.spec().head)?;
    let path = Path::new(output);
    let mut out = tempfile::NamedTempFile::new_in(
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    writeln!(
        out,
        "{}",
        json!({"roots":roots.len(),"checkpoint":factual::digest(model.as_ref())?,"labels":factual::digest(labels.as_ref())?})
    )?;
    for (i, r) in roots.iter().enumerate() {
        let (public, private) = r.queries.split_at(r.width);
        let (scores, error) = text(
            text(net.response_bank(std::slice::from_ref(&r.cells)))?
                .audit_control_matrix(public, private),
        )?;
        let [m, g, removed, variance] = batch(&mut net, &roots, &[i], None)?;
        writeln!(
            out,
            "{}",
            json!({"seed":r.seed,"public_mse":m,"public_gain":g,"removed":removed,"variance":variance,"matrix_scores":scores,"matrix_max_abs":error})
        )?;
    }
    out.flush()?;
    out.persist_noclobber(path)?;
    Ok(())
}

#[derive(Deserialize)]
struct Witness {
    name: String,
    seed: u64,
    board: Vec<u8>,
    rack: [u8; 27],
    scores: [i32; 2],
    scoreless: u8,
    opponent_count: usize,
    actions: [Key; 2],
    fixed_responder: Option<[u8; 27]>,
}

impl Witness {
    fn field(
        &self,
        lex: &Kwg,
        klv: &crab_core::klv::Klv,
    ) -> Result<(View, Vec<Candidate>, [usize; 2])> {
        let board = self.board.as_slice().try_into()?;
        let mut unseen = [0; 27];
        for t in crab_inference::fixture::unseen(&board, &self.rack) {
            unseen[t as usize] += 1;
        }
        let v = View {
            board,
            unseen,
            rack: self.rack,
            scores: self.scores,
            scoreless: self.scoreless,
            opponent_rack_size: self.opponent_count,
            last: None,
        };
        let bag = v.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - v.opponent_rack_size;
        let field = generate(lex, &board, &[v.rack], bag);
        let all: Vec<_> = field
            .iter()
            .map(|m| {
                let kept = std::array::from_fn(|t| v.rack[t] - m.consumed[t]);
                Candidate {
                    action: m.action,
                    score: m.score,
                    prior: m.score as f32 + klv.leave_value(&kept),
                    mean: 0.,
                    samples: 0,
                }
            })
            .collect();
        let indices: Vec<_> = self
            .actions
            .iter()
            .map(|key| {
                all.iter()
                    .position(|c| c.action == action(key))
                    .with_context(|| format!("illegal action in {}", self.name))
            })
            .collect::<Result<_>>()?;
        Ok((v, all, [indices[0], indices[1]]))
    }
}

/// Price the registered causal pairs under searched play through settlement.
/// Keep every signed spread so a reader can inspect ties and draw halves.
pub(super) fn terminal_witnesses(args: &[String]) -> Result<()> {
    use crab_core::player::searched_settlement::{Policy, TurnDraws};
    let [graph, leaves, cases, draws, salt] = args else {
        anyhow::bail!("response-terminal-witnesses KWG KLV WITNESSES_JSONL EVEN_DRAWS SALT");
    };
    let draws: u64 = draws.parse()?;
    let salt: u64 = salt.parse()?;
    ensure!(draws >= 2 && draws % 2 == 0 && factual::digest(graph.as_ref())? == factual::GRAPH);
    let lex = text(Kwg::from_bytes(&fs::read(graph)?))?;
    let klv = text(crab_core::klv::Klv::from_bytes(&fs::read(leaves)?))?;
    for line in BufReader::new(fs::File::open(cases)?).lines() {
        let w: Witness = serde_json::from_str(&line?)?;
        let (view, all, [a, b]) = w.field(&lex, &klv)?;
        let deals = Deals::new(&lex, &view);
        let fixed = deals.sample(0x48a5);
        ensure!(w.fixed_responder.is_none_or(|rack| rack == fixed.responder));
        let mut spreads = Vec::with_capacity(draws as usize);
        for draw in 0..draws {
            let seed = 0x9b83ced1u64.wrapping_mul(draw + 1) ^ w.seed ^ salt;
            let deal = if w.fixed_responder.is_some() {
                fixed.resample_bag(seed)
            } else {
                deals.sample(seed)
            };
            let root = deals.fork(&deal);
            let mut tape = TurnDraws::new(seed ^ 0x726566696c6c73);
            let mut scores = [[0; 2]; 2];
            for (move_index, candidate) in [a, b].into_iter().enumerate() {
                let child = root.play(&all[candidate]);
                for (law, turns) in [None, Some(&mut tape)].into_iter().enumerate() {
                    scores[law][move_index] = child
                        .settle_with_draws(&klv, Policy::Searched, 8, 8192, turns)
                        .map_err(anyhow::Error::msg)?
                        .spread;
                }
            }
            spreads.push(scores);
        }
        println!(
            "{}",
            json!({"name":w.name,"seed":w.seed,"margin":view.scores[0]-view.scores[1],
            "fixed_responder":w.fixed_responder.is_some(),"draws":draws,"salt":salt,
            "laws":["ordered-bag","per-turn"],"spreads":spreads})
        );
    }
    Ok(())
}

pub(super) fn witnesses(args: &[String]) -> Result<()> {
    let (args, horizons, draws, salt) = match args {
        [base @ .., opt, count, salt] if opt == "horizons" => {
            (base, true, count.parse::<u64>()?, salt.parse::<u64>()?)
        }
        [base @ .., opt] if opt == "horizons" => (base, true, 256, 0),
        base => (base, false, 256, 0),
    };
    ensure!(draws >= 2 && draws % 2 == 0);
    let [graph, leaves, checkpoint, cases] = args else {
        anyhow::bail!("response-witnesses KWG KLV CHECKPOINT WITNESSES_JSONL [horizons]")
    };
    ensure!(factual::digest(graph.as_ref())? == factual::GRAPH);
    let lex = text(Kwg::from_bytes(&fs::read(graph)?))?;
    let klv = text(crab_core::klv::Klv::from_bytes(&fs::read(leaves)?))?;
    let mut net = text(Net::load(checkpoint.as_ref(), Precision::F16))?;
    for line in BufReader::new(fs::File::open(cases)?).lines() {
        let w: Witness = serde_json::from_str(&line?)?;
        let (v, all, indices) = w.field(&lex, &klv)?;
        let board = v.board;
        let before = Prepared::new(&lex, &board);
        let candidates: Vec<_> = indices.iter().map(|&i| &all[i]).collect();
        let q: Vec<_> = all
            .iter()
            .map(|c| text(ReplyQuery::on_board(net.spec().head, &lex, &before, &v, c)))
            .collect::<Result<_>>()?;
        let cells = [Query::public_cells(&before, &board)];
        if matches!(net.spec().head, Head::ResponseAfter | Head::ResponseControl) {
            for (query, candidate) in q.iter().zip(&all) {
                let child = match candidate.action {
                    Action::Place(slots) => crab_core::lanes::apply_place(&board, &slots),
                    _ => board,
                };
                let regenerated = Query::public_cells(&Prepared::new(&lex, &child), &child);
                text(query.verify_cells(&cells[0], &regenerated))?;
            }
        }
        let pred = text(net.response_fields(
            &cells,
            &[ReplyField {
                board: 0,
                queries: &q,
            }],
            None,
        ))?;
        let rank = |values: &[f32], i: usize| {
            1 + (0..values.len())
                .filter(|&j| {
                    values[j]
                        .total_cmp(&values[i])
                        .then_with(|| all[i].action.cmp(&all[j].action))
                        .is_gt()
                })
                .count()
        };
        let static_values: Vec<_> = all.iter().map(|c| c.prior).collect();
        let deals = Deals::new(&lex, &v);
        let fixed = deals.sample(0x48a5);
        ensure!(w.fixed_responder.is_none_or(|r| r == fixed.responder));
        let mut halves = [[[0.0; 2]; 2]; 2];
        let mut curves = [[[[0f64; 6]; 2]; 2]; 2];
        for d in 0..draws {
            let seed = 0x9b83ced1u64.wrapping_mul(d + 1) ^ w.seed ^ salt;
            let deal = if w.fixed_responder.is_some() {
                fixed.resample_bag(seed)
            } else {
                deals.sample(seed)
            };
            let root = deals.fork(&deal);
            for (j, c) in candidates.iter().enumerate() {
                let child = root.play(c);
                if horizons {
                    for (policy, searched) in [false, true].into_iter().enumerate() {
                        let values = child.response_horizons(&klv, searched);
                        for (acc, v) in curves[d as usize % 2][j][policy].iter_mut().zip(values) {
                            *acc += v / (draws / 2) as f64;
                        }
                    }
                }
                let [a, b, _, _] = child.cutoff_panel(&klv);
                for (s, x) in halves[d as usize % 2][j].iter_mut().zip([a, b]) {
                    *s += x / (draws / 2) as f64;
                }
            }
        }
        println!(
            "{}",
            json!({"name":w.name,"seed":w.seed,"draws":draws,"salt":salt,"margin":w.scores[0]-w.scores[1],"static_equities":candidates.iter().map(|c|c.prior).collect::<Vec<_>>(),
            "public_prediction":indices.iter().map(|&i|pred[i]).collect::<Vec<_>>(),"static_rank":indices.iter().map(|&i|rank(&static_values,i)).collect::<Vec<_>>(),"neural_rank":indices.iter().map(|&i|rank(&pred,i)).collect::<Vec<_>>(),"legal":all.len(),"halves_action_policy_d2_to_d7":horizons.then_some(curves),"draw_halves_d2_d6":halves,"teacher_rack_fixed":w.fixed_responder.is_some()})
        );
    }
    Ok(())
}
