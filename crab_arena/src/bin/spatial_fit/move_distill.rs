use super::*;
use crab_core::movegen::Prepared;
use crab_inference::spatial::rack_bank::move_value::{MoveQuery, MoveValue};
use std::collections::HashSet;

const TEACHER: &str = "14e9dc41f2f5a245409d8e222569747d5b9db0f7a1dd329b3dfd423aa56cee52";

struct Row {
    cells: [[u32; 3]; 225],
    moves: [MoveQuery; 2],
    labels: [[f32; 2]; 2],
    teacher: [f64; 2],
    seed: u64,
    indices: [usize; 2],
}

fn corpus(lex: &Kwg, root: &Path, split: &str, labels: &Path) -> Result<Vec<Row>> {
    let dir = root.join(split);
    let mut input = BufReader::new(fs::File::open(labels)?).lines();
    let h: serde_json::Value = serde_json::from_str(&input.next().context("missing header")??)?;
    ensure!(
        h["schema"] == "macondo-sibling-teacher-v1"
            && h["model"] == TEACHER
            && h["graph"] == factual::GRAPH
            && h["history"] == "absent"
            && h["heads"] == json!(["value", "spread", "opp_bingo_prob", "opp_score"])
            && h["split"] == split
            && h["release"] == factual::digest(&dir.join("release.json"))?
    );
    let mut rows = Vec::new();
    let plan = searched_root::read(&dir, |g| {
        let (v, c) = g.view_and_candidates()?;
        let (id, y): (String, [[f32; 4]; 2]) =
            serde_json::from_str(&input.next().context("missing teacher prediction")??)?;
        ensure!(
            id == g
                .identity
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
                && y.as_flattened().iter().all(|x| x.is_finite())
                && y.iter().all(|p| (-1. ..=1.).contains(&p[0]))
        );
        let teacher = y.map(|p| (1. + f64::from(p[0])) * 0.5);
        let labels = std::array::from_fn(|k| {
            let p = teacher[k].clamp(0.0025, 0.9975);
            let settled = &g.siblings[k].settled_spreads;
            [
                (p / (1. - p)).ln() as f32,
                settled
                    .iter()
                    .map(|v| (1 + v.signum()) as f32 * 0.5)
                    .sum::<f32>()
                    / settled.len() as f32,
            ]
        });
        rows.push(Row {
            cells: Query::public_cells(&Prepared::new(lex, &v.board), &v.board),
            moves: [
                text(MoveQuery::new(&v, &c[0]))?,
                text(MoveQuery::new(&v, &c[1]))?,
            ],
            labels,
            teacher,
            seed: g.seed,
            indices: g.siblings.each_ref().map(|s| s.legal_row),
        });
        Ok(())
    })?;
    ensure!(
        plan["split"] == split
            && plan["candidate_policy"] == "eligible played plus strongest distinct classical"
            && input.next().is_none()
            && h["roots"] == rows.len()
            && !rows.is_empty()
    );
    Ok(rows)
}

fn grade(net: &mut MoveValue, rows: &[Row], batch: usize) -> Result<serde_json::Value> {
    let mut mse = 0.;
    let mut base_mse = 0.;
    let mut brier = 0.;
    let mut switches = [0; 2];
    let mut chosen = [0; 3];
    let mut clusters = BTreeMap::<u64, (usize, [f64; 2])>::new();
    let mp = |z: f32| 1. / (1. + (-f64::from(z)).exp());
    for part in rows.chunks(batch) {
        let cells = part.iter().map(|r| r.cells).collect::<Vec<_>>();
        let moves = part.iter().flat_map(|r| &r.moves).collect::<Vec<_>>();
        let p = text(net.batch(&cells, &moves, None))?;
        ensure!(p.as_flattened().iter().all(|p| p.is_finite()));
        for (r, ys) in part.iter().zip(p.chunks_exact(2)) {
            let base = r.moves.each_ref().map(|m| mp(m.anchor()));
            let student = [mp(ys[0][0]), mp(ys[1][0])];
            let error = |x: [f64; 2]| (x[1] - x[0]) - (r.teacher[1] - r.teacher[0]);
            mse += error(student).powi(2);
            base_mse += error(base).powi(2);
            let choose = |x: [f64; 2]| {
                usize::from(x[1] > x[0] || (x[0] == x[1] && r.indices[1] < r.indices[0]))
            };
            let base = choose(base);
            chosen[0] += usize::from(base == 0);
            let e = clusters.entry(r.seed).or_default();
            e.0 += 1;
            for (j, x) in [student, r.teacher].into_iter().enumerate() {
                let k = choose(x);
                e.1[j] += f64::from(r.labels[k][1] - r.labels[base][1]);
                switches[j] += usize::from(k != base);
                chosen[j + 1] += usize::from(k == 0);
            }
            for (i, y) in ys.iter().enumerate() {
                let p = mp(y[1]);
                let t = f64::from(r.labels[i][1]);
                brier += t * (1. - p).powi(2) + (1. - t) * p.powi(2);
            }
        }
    }
    let n = rows.len() as f64;
    let k = clusters.len() as f64;
    ensure!(k >= 2.);
    let delta = [0, 1].map(|i| clusters.values().map(|(_, s)| s[i]).sum::<f64>() / n);
    let se = [0, 1].map(|i| {
        (k / (k - 1.)
            * clusters
                .values()
                .map(|(count, s)| (s[i] - *count as f64 * delta[i]).powi(2))
                .sum::<f64>())
        .sqrt()
            / n
    });
    Ok(
        json!({"teacher_gap_mse":mse/n,"anchor_gap_mse":base_mse/n,"terminal_brier":brier/(2.*n),"switches_student_teacher":switches,"played_choices_static_student_teacher":chosen,
        "mp_per_100_student_teacher":delta.map(|x|100.*x),"seed_cluster_se_per_100":se.map(|x|100.*x),"physical_seeds":clusters.len()}),
    )
}

pub fn run(args: &[String]) -> Result<()> {
    let [kwg, release, labels, output, spec, epochs, batch] = args else {
        anyhow::bail!(
            "move-distill KWG SEARCHED_RELEASE LABEL_DIR NEW_OUTPUT SPEC EPOCHS ROOT_BATCH"
        )
    };
    let epochs: usize = epochs.parse()?;
    let batch: usize = batch.parse()?;
    ensure!(
        epochs >= 2
            && (1..=512).contains(&batch)
            && factual::digest(kwg.as_ref())? == factual::GRAPH
    );
    let lex = text(Kwg::from_bytes(&fs::read(kwg)?))?;
    let dir = Path::new(labels);
    let root = Path::new(release);
    let load = |split: &str| corpus(&lex, root, split, &dir.join(format!("{split}.jsonl")));
    let train = load("train")?;
    let dev = load("dev")?;
    let seeds: HashSet<_> = train.iter().map(|r| r.seed).collect();
    ensure!(train.len() >= 50000 && dev.iter().all(|r| !seeds.contains(&r.seed)));
    let out = Path::new(output);
    fs::create_dir(out)?;
    let mut net = text(MoveValue::new(spec, Precision::F16))?;
    let mut order: Vec<_> = (0..train.len()).collect();
    let mut rng = StdRng::seed_from_u64(5391813);
    fs::write(
        out.join("manifest.json"),
        serde_json::to_vec_pretty(
            &json!({"spec":spec,"batch":batch,"epochs":epochs,"shuffle_seed":5391813,"model":TEACHER,"binary":factual::digest(&std::env::current_exe()?)?,"train":factual::digest(&dir.join("train.jsonl"))?,"dev":factual::digest(&dir.join("dev.jsonl"))?,"selection":"minimum held-out teacher MP gap MSE"}),
        )?,
    )?;
    let sampler = Sampler::start(&out.join("gpu.csv"))?;
    let mut log = fs::File::create_new(out.join("epochs.jsonl"))?;
    let mut best = f64::INFINITY;
    let mut steps = 0usize;
    for epoch in 0..=epochs {
        let t0 = unix_ms();
        let start = Instant::now();
        if epoch > 0 {
            order.shuffle(&mut rng);
            for chunk in order.chunks(batch) {
                let cells = chunk.iter().map(|&i| train[i].cells).collect::<Vec<_>>();
                let moves = chunk
                    .iter()
                    .flat_map(|&i| &train[i].moves)
                    .collect::<Vec<_>>();
                let labels = chunk
                    .iter()
                    .flat_map(|&i| train[i].labels)
                    .collect::<Vec<_>>();
                steps += 1;
                text(net.batch(
                    &cells,
                    &moves,
                    Some((&labels, 0.00015 * (steps as f32 / 80.).min(1.))),
                ))?;
            }
            text(net.synchronize())?;
        }
        let sec = start.elapsed().as_secs_f64();
        let (util, mem, samples) = sampler.window(t0, unix_ms());
        let metrics = grade(&mut net, &dev, batch)?;
        let score = metrics["teacher_gap_mse"]
            .as_f64()
            .context("nonfinite validation")?;
        let row = json!({"epoch":epoch,"parameters":net.parameters(),"train_positions":train.len(),"dev_positions":dev.len(),"positions_per_s":(epoch>0).then(||train.len() as f64/sec),"train_s":sec,"gpu_util":util,"gpu_peak_mib":mem,"gpu_samples":samples,"validation":metrics});
        writeln!(log, "{row}")?;
        println!("{row}");
        if epoch > 0 && score < best {
            text(net.save(&out.join("best.bin")))?;
            best = score;
        }
    }
    Ok(())
}

/// Factual-width query pairs include the certified bag-two margin interventions
/// generated by tools/trajectory_witnesses.py. Return mover-perspective logits.
pub fn witnesses(args: &[String]) -> Result<()> {
    use crab_core::{klv::Klv, player::Candidate};
    let [kwg, leaves, weights, rows] = args else {
        anyhow::bail!("move-witness KWG KLV WEIGHTS FACTUAL_ROWS")
    };
    ensure!(factual::digest(kwg.as_ref())? == factual::GRAPH);
    let lex = text(Kwg::from_bytes(&fs::read(kwg)?))?;
    let klv = text(Klv::from_bytes(&fs::read(leaves)?))?;
    let model = text(MoveValue::load(weights.as_ref(), Precision::F16))?;
    let bytes = fs::read(rows)?;
    ensure!(!bytes.is_empty() && bytes.len() % (2 * factual::WIDTH) == 0);
    for pair in bytes.chunks_exact(2 * factual::WIDTH) {
        let a = factual::decode(pair[..factual::WIDTH].try_into()?)?;
        let b = factual::decode(pair[factual::WIDTH..].try_into()?)?;
        let v = a.input.view();
        ensure!(a.input.identity() == b.input.identity() && a.played != b.played);
        let mut field = vec![];
        for r in [&a, &b] {
            let (_, kept) = r.input.after(r.played)?;
            field.push(Candidate {
                action: r.played,
                score: r.score.into(),
                prior: f32::from(r.score) + klv.leave_value(&kept),
                mean: 0.,
                samples: 0,
            });
        }
        let board = crab_arena::move_value_search::encode(&model, &lex, &v.board)?;
        let pred = text(board.logits(&crab_arena::move_value_search::queries(&v, &field)?))?;
        println!(
            "{}",
            json!({"seed":a.seed,"leg":a.leg,"ply":a.ply,"margin":v.scores[0]-v.scores[1],"logits":pred,"picked":crab_arena::move_value_search::best(&pred,&field)})
        );
    }
    Ok(())
}
/// Public-rack interventions preserve both moves and the unseen tile inventory.
pub fn structure(args: &[String]) -> Result<()> {
    use crab_core::klv::Klv;
    let [kwg, leaves, dev, weights, out] = args else {
        anyhow::bail!("move-structure KWG KLV DEV_RELEASE WEIGHTS NEW_JSONL")
    };
    ensure!(factual::digest(kwg.as_ref())? == factual::GRAPH);
    let lex = text(Kwg::from_bytes(&fs::read(kwg)?))?;
    let klv = text(Klv::from_bytes(&fs::read(leaves)?))?;
    let model = text(MoveValue::load(weights.as_ref(), Precision::F16))?;
    let mut log = fs::File::create_new(out)?;
    let dir = Path::new(dev);
    let plan: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("plan.json"))?)?;
    ensure!(plan["split"] == "dev" && plan["klv"] == factual::digest(leaves.as_ref())?);
    writeln!(
        log,
        "{}",
        json!({"release":factual::digest(&dir.join("release.json"))?,"weights":factual::digest(weights.as_ref())?,"intervention":"replace first common kept tile with first distinct unseen physical tile"})
    )?;
    searched_root::read(dir, |g| {
        let (v, cs) = g.view_and_candidates()?;
        let used = cs.each_ref().map(|c| c.action.consumed());
        let held = used.map(|u| std::array::from_fn::<_, 27, _>(|t| v.rack[t] - u[t]));
        let cell = crab_arena::move_value_search::encode(&model, &lex, &v.board)?;
        let logits = |view: &View, pair: &[_]| -> Result<_> {
            let qs = crab_arena::move_value_search::queries(view, pair)?;
            let raw = text(cell.logits(&qs))?;
            Ok([raw[0][0], raw[1][0]])
        };
        let initial = logits(&v, &cs)?;
        let swap = (0..27)
            .filter(|&i| held[0][i].min(held[1][i]) > 0)
            .find_map(|i| (0..27).find(|&j| j != i && v.unseen[j] > 0).map(|j| (i, j)));
        let counter=swap.map(|(i,j)|->Result<_>{
            let mut other=v.clone();other.rack[i]-=1;other.rack[j]+=1;other.unseen[i]+=1;other.unseen[j]-=1;
            let mut field=cs.clone();
            for (m,u) in field.iter_mut().zip(used) {m.prior=m.score as f32+klv.leave_value(&std::array::from_fn(|t|other.rack[t]-u[t]));}
            Ok(json!({"from":i,"to":j,"logits":logits(&other,&field)?,"equity":field.map(|c|c.prior)}))
        }).transpose()?;
        let bingo = g.siblings.each_ref().map(|s| {
            s.replies
                .iter()
                .filter(|r| matches!(&r.action,Key::Place(p) if p.iter().all(|&t|t!=0)))
                .count()
        });
        let points = g.siblings.each_ref().map(|s| {
            s.settled_spreads
                .iter()
                .map(|v| f64::from(v.signum() + 1) * 0.5)
                .sum::<f64>()
                / s.settled_spreads.len() as f64
        });
        writeln!(
            log,
            "{}",
            json!({"seed":g.seed,"leg":g.leg,"ply":g.ply,"bag":g.bag,"id":g.identity,"initial":initial,"equity":cs.each_ref().map(|c|c.prior),"rows":g.siblings.each_ref().map(|s|s.legal_row),"search_mp":points,"reply_bingos":bingo,"worlds":g.world_seeds.len(),"blanks_kept":held.map(|r|r[26]),"used":used.map(|r|r.iter().sum::<u8>()),"rack_swap":counter})
        )?;
        Ok(())
    })?;
    Ok(())
}
