//! Learn searched settlement before the first reply, with public reply choice as an auxiliary.
use anyhow::{Context, Result, ensure};
use crab_arena::{
    cf_shard::Key,
    factual,
    stream_siblings::{
        Catalog, SiblingField,
        prefix_tape::{FILE, FieldTape},
    },
};
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{Kwg, Prepared},
    player::{Candidate, View, searched_settlement::Deals, shortlist},
};
use crab_inference::{
    searched_reply::Query,
    spatial::rack_bank::move_value::{MoveQuery, ReplyApprentice},
};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs,
    io::{BufReader, BufWriter, Write},
    path::Path,
    time::Instant,
};

#[path = "shared/gpu_samples.rs"]
mod gpu_samples;
fn gpu<T>(v: Result<T, String>) -> Result<T> {
    v.map_err(anyhow::Error::msg)
}
const SPEC: &str = "w256e3;public;a,m,a,m,a,m,a,m,a,m,a,m;channels";

#[derive(Serialize, Deserialize)]
struct RackDecision {
    rack: Rack,
    unseen: Rack,
    moves: Vec<(Key, i32, f32)>,
    chosen: usize,
    spread: i32,
    native: f32,
}
#[derive(Serialize, Deserialize)]
struct Board {
    keep: Rack,
    leave: f32,
    tiles: Vec<u8>,
    seed: u64,
    scores: [i32; 2],
    scoreless: u8,
    opponent: usize,
    bag: usize,
    racks: Vec<RackDecision>,
}

fn first_replies(g: &SiblingField, t: &FieldTape, lex: &Kwg, klv: &Klv) -> Result<Vec<Board>> {
    let root = g.input.view();
    let deals = Deals::new(lex, &root);
    let mut boards = Vec::new();
    for (i, a) in g.actions.iter().enumerate() {
        let (_, keep) = g.input.after(a.action)?;
        let leave = klv.leave_value(&keep);
        let mut board: Option<Board> = None;
        for (j, &seed) in g.draws.iter().enumerate() {
            let child = deals.fork(&deals.sample(seed)).play(&Candidate {
                action: a.action,
                score: a.score,
                prior: 0.,
                samples: 0,
                mean: 0.,
            });
            let prefix = child.searched_prefix(8);
            let cell = &t.worlds[j][i];
            if prefix.bag_tiles() == 0 || prefix.is_terminal() {
                ensure!(cell.replies.is_empty());
                continue;
            }
            let (key, score) = cell.replies.first().context("missing first reply")?;
            ensure!(prefix.next_seat() == 1);
            let v = prefix.next_view();
            let menu = shortlist(lex, klv, &v, 4);
            let chosen = menu
                .iter()
                .position(|c| Key::from(c.action) == *key && c.score == *score)
                .context("taped reply outside teacher menu")?;
            let b = board.get_or_insert_with(|| Board {
                keep,
                leave,
                tiles: v.board.to_vec(),
                seed: g.seed,
                scores: v.scores,
                scoreless: v.scoreless,
                opponent: v.opponent_rack_size,
                bag: prefix.bag_tiles(),
                racks: Vec::new(),
            });
            ensure!(
                b.tiles == v.board
                    && b.scores == v.scores
                    && b.scoreless == v.scoreless
                    && b.opponent == v.opponent_rack_size
                    && b.bag == prefix.bag_tiles()
            );
            b.racks.push(RackDecision {
                rack: v.rack,
                unseen: v.unseen,
                moves: menu
                    .iter()
                    .map(|m| (Key::from(m.action), m.score, m.prior))
                    .collect(),
                chosen,
                spread: -g.spreads[j][i],
                native: (1. - child.cutoff(klv, 5)) as f32,
            });
        }
        if let Some(b) = board {
            ensure!(b.racks.len() == 32);
            boards.push(b);
        }
    }
    ensure!(
        boards.len() == 4,
        "paired training requires four nonterminal first replies"
    );
    Ok(boards)
}

fn export(k: &Path, l: &Path, plan: &Path, out: &Path, cap: usize) -> Result<()> {
    ensure!(
        factual::digest(k)? == factual::GRAPH
            && factual::digest(l)?
                == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let lex = gpu(Kwg::from_bytes(&fs::read(k)?))?;
    let klv = gpu(Klv::from_bytes(&fs::read(l)?))?;
    lex.word_map();
    let p: Value = serde_json::from_slice(&fs::read(plan)?)?;
    let split = p["split"].as_str().context("split")?;
    let sha = p["sha256"].as_str().context("sha")?;
    let cat = Catalog::open(
        p["catalog"].as_str().context("catalog")?.as_ref(),
        sha,
        split,
    )?;
    let first = p["first_seed"].as_u64().context("first_seed")?;
    let cache = Path::new(p["tape_cache"].as_str().context("tape cache")?);
    fs::create_dir_all(out)?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(out.join("writer.lock"))?;
    lock.try_lock()
        .context("another exporter owns the output directory")?;
    ensure!(!out.join("manifest.json").exists() && cap > 0);
    let mut parts = Vec::new();
    let mut seen = HashSet::new();
    let mut games = HashSet::new();
    let mut obs = HashSet::new();
    let mut fields = 0;
    let mut bands = [0usize; 4];
    let mut picks = [0usize; 4];
    for shard in cat.shards.iter().filter(|s| s.seed_range().end > first) {
        ensure!(shard.generation() == 1 && shard.source() == "d6");
        let groups = shard.read(&lex, &klv, &HashSet::new(), &mut seen)?;
        if groups.is_empty() {
            continue;
        }
        let dir = cache.join(shard.digest()).join(split);
        let meta: Value = serde_json::from_slice(&fs::read(dir.join("reconstruction.json"))?)?;
        ensure!(
            meta["source_receipt"] == shard.digest()
                && meta["split"] == split
                && meta["inner_worlds"] == 8
                && meta["sha256"] == factual::digest(&dir.join(FILE))?
        );
        let tapes = FieldTape::decode_all(&fs::read(dir.join(FILE))?, &groups)?;
        let pairs: Vec<_> = groups
            .iter()
            .zip(&tapes)
            .filter(|(g, _)| g.seed >= first)
            .take(cap - fields)
            .collect();
        if pairs.is_empty() {
            continue;
        }
        pairs[0].1.verify_sample(pairs[0].0, &lex, &klv)?;
        let rows = pairs
            .par_iter()
            .map(|(g, t)| first_replies(g, t, &lex, &klv))
            .collect::<Result<Vec<_>>>()?;
        fields += pairs.len();
        let boards: Vec<_> = rows.into_iter().flatten().collect();
        for b in &boards {
            games.insert(b.seed);
            let band = match b.bag {
                0..=7 => 0,
                8..=14 => 1,
                15..=30 => 2,
                _ => 3,
            };
            let tiles = b.tiles.as_slice().try_into()?;
            for r in &b.racks {
                bands[band] += 1;
                picks[r.chosen] += 1;
                obs.insert(factual::identity(
                    tiles,
                    &r.rack,
                    b.scores.map(|v| v as i16),
                    b.bag as u8,
                    b.scoreless,
                ));
            }
        }
        let name = format!("{}.bin", shard.digest());
        let file = out.join(&name);
        let mut tmp = tempfile::NamedTempFile::new_in(out)?;
        {
            let mut w = BufWriter::new(tmp.as_file_mut());
            bincode::serialize_into(&mut w, &boards)?;
            w.flush()?;
        }
        tmp.persist(&file)?;
        parts.push(json!({"file":name,"sha256":factual::digest(&file)?,"boards":boards.len()}));
        if fields == cap {
            break;
        }
    }
    ensure!(fields == cap);
    let manifest = json!({"schema":"searched-first-replies-v3","catalog":sha,"split":split,"plan":factual::digest(plan)?,"fields":fields,"games":games.len(),"distinct_public_decisions":obs.len(),"decisions_by_bag":bands,"static_ranks":picks,"parts":parts});
    let mut tmp = tempfile::NamedTempFile::new_in(out)?;
    serde_json::to_writer(tmp.as_file_mut(), &manifest)?;
    tmp.persist_noclobber(out.join("manifest.json"))?;
    println!(
        "fields={fields} games={} distinct={} bands={bands:?} ranks={picks:?}",
        games.len(),
        obs.len()
    );
    Ok(())
}

struct Example {
    value: MoveQuery,
    moves: Vec<MoveQuery>,
    target: [f32; 4],
}
fn value_query(q: &MoveQuery, key: &Key, keep: &Rack, leave: f32, bag: usize) -> MoveQuery {
    q.cutoff(
        keep,
        leave,
        crab_arena::reply_backup::remaining_bag(bag, key.into()),
    )
}
struct Data {
    cells: Vec<[[u32; 3]; 225]>,
    racks: Vec<(usize, Example)>,
    seeds: HashSet<u64>,
    boards: Vec<(u64, usize)>,
}
impl Data {
    fn open(lex: &Kwg, dir: &Path, split: &str) -> Result<Self> {
        let mut data = Self {
            cells: Vec::new(),
            racks: Vec::new(),
            seeds: HashSet::new(),
            boards: Vec::new(),
        };
        let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        ensure!(manifest["schema"] == "searched-first-replies-v3" && manifest["split"] == split);
        for part in manifest["parts"].as_array().context("parts")? {
            let file = dir.join(part["file"].as_str().context("file")?);
            ensure!(factual::digest(&file)? == part["sha256"]);
            let boards: Vec<Board> =
                bincode::deserialize_from(BufReader::new(fs::File::open(file)?))?;
            ensure!(boards.len() % 4 == 0);
            for field in boards.chunks_exact(4) {
                ensure!(field.iter().all(|b| {
                    b.seed == field[0].seed
                        && b.racks.len() == 32
                        && b.racks
                            .iter()
                            .zip(&field[0].racks)
                            .all(|(a, b)| a.rack == b.rack)
                }));
            }
            for b in boards {
                let board = b.tiles.as_slice().try_into()?;
                data.seeds.insert(b.seed);
                data.boards.push((b.seed, b.bag));
                let idx = data.cells.len();
                data.cells
                    .push(Query::public_cells(&Prepared::new(lex, &board), &board));
                for r in b.racks {
                    let v = View {
                        board,
                        rack: r.rack,
                        unseen: r.unseen,
                        opponent_rack_size: b.opponent,
                        scores: b.scores,
                        scoreless: b.scoreless,
                        last: None,
                    };
                    let moves = r
                        .moves
                        .iter()
                        .map(|(k, score, prior)| {
                            gpu(MoveQuery::new(
                                &v,
                                &Candidate {
                                    action: k.into(),
                                    score: *score,
                                    prior: *prior,
                                    mean: 0.,
                                    samples: 0,
                                },
                            ))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    ensure!(!moves.is_empty() && moves.len() <= 4 && r.chosen < moves.len());
                    data.racks.push((
                        idx,
                        Example {
                            value: value_query(&moves[0], &r.moves[0].0, &b.keep, b.leave, b.bag),
                            target: [
                                moves.len() as f32,
                                r.chosen as f32,
                                r.spread as f32,
                                r.native,
                            ],
                            moves,
                        },
                    ));
                }
            }
        }
        ensure!(!data.racks.is_empty() && manifest["fields"] == data.racks.len() / 128);
        Ok(data)
    }
    fn batch(
        &self,
        model: &mut ReplyApprentice,
        ids: &[usize],
        lr: Option<f32>,
    ) -> Result<Vec<[f32; 4]>> {
        let mut cells = Vec::new();
        let mut moves = Vec::new();
        let mut targets = Vec::new();
        for &i in ids {
            let (b, r) = &self.racks[i];
            cells.push(self.cells[*b]);
            targets.push(r.target);
            for j in 0..4 {
                moves.push(r.moves.get(j).unwrap_or(&r.moves[0]));
            }
            moves.push(&r.value);
        }
        gpu(model.batch(&cells, &moves, lr.map(|rate| (targets.as_slice(), rate))))
    }
}

fn grade(data: &Data, model: &mut ReplyApprentice, ids: &[usize], batch: usize) -> Result<Value> {
    let mut correct = 0;
    let mut static_correct = 0;
    let mut ce = 0.;
    let mut brier = 0.;
    let mut abs = 0.;
    let mut native_error = 0.;
    let mut correction_error = 0.;
    for part in ids.chunks(batch) {
        let output = data.batch(model, part, None)?;
        for (&i, raw) in part.iter().zip(output.chunks_exact(5)) {
            let r = &data.racks[i].1;
            let chosen = r.target[1] as usize;
            let spread = r.target[2] as f64;
            let field = &raw[..r.moves.len()];
            let mut pick = 0;
            for j in 1..field.len() {
                if field[j][0] > field[pick][0] {
                    pick = j;
                }
            }
            correct += usize::from(pick == chosen);
            static_correct += usize::from(chosen == 0);
            let peak = f64::from(field[pick][0]);
            ce += field
                .iter()
                .map(|h| (f64::from(h[0]) - peak).exp())
                .sum::<f64>()
                .ln()
                + peak
                - f64::from(field[chosen][0]);
            let [_, mu, s, correction] = raw[4].map(f64::from);
            let target = 0.5 * f64::from((r.target[2] as i32).signum() + 1);
            let residual = target - f64::from(r.target[3]);
            native_error += residual.powi(2);
            correction_error += (residual - correction).powi(2);
            let mp = 1. / (1. + (-mu / s).exp());
            brier += (mp - target).powi(2);
            abs += (mu - spread).abs();
        }
    }
    let n = ids.len() as f64;
    Ok(
        json!({"decisions":ids.len(),"teacher_top1":correct as f64/n,"static_top1":static_correct as f64/n,"policy_nll":ce/n,"played_brier":brier/n,"spread_mae":abs/n,"native_brier":native_error/n,"corrected_brier":correction_error/n}),
    )
}

fn fit(
    k: &Path,
    train: &Path,
    dev: &Path,
    out: &Path,
    epochs: usize,
    batch: usize,
    roots: usize,
) -> Result<()> {
    ensure!(factual::digest(k)? == factual::GRAPH && epochs > 0 && (1..=128).contains(&batch));
    let lex = gpu(Kwg::from_bytes(&fs::read(k)?))?;
    let train_hash = factual::digest(&train.join("manifest.json"))?;
    let dev_hash = factual::digest(&dev.join("manifest.json"))?;
    let train = Data::open(&lex, train, "train")?;
    let dev = Data::open(&lex, dev, "dev")?;
    ensure!(train.seeds.is_disjoint(&dev.seeds));
    fs::create_dir(out)?;
    let mut model = gpu(ReplyApprentice::new(SPEC))?;
    let mut rng = StdRng::seed_from_u64(718023);
    ensure!(batch % 4 == 0 && roots > 0 && roots <= train.racks.len() / 128);
    let mut selected: Vec<usize> = (0..train.racks.len() / 128).collect();
    selected.shuffle(&mut StdRng::seed_from_u64(3771902));
    selected.truncate(roots);
    let mut games = HashSet::new();
    let mut bands = [0usize; 4];
    for &root in &selected {
        for &(seed, bag) in &train.boards[4 * root..4 * root + 4] {
            games.insert(seed);
            bands[match bag {
                0..=7 => 0,
                8..=14 => 1,
                15..=30 => 2,
                _ => 3,
            }] += 32;
        }
    }
    fs::write(
        out.join("fit.json"),
        serde_json::to_vec(&json!({
            "schema":"first-response-fit-v3", "train_manifest":train_hash, "dev_manifest":dev_hash,
            "train_games":games.len(), "train_roots":roots, "decisions_by_bag":bands,
            "epochs":epochs, "batch":batch, "spec":SPEC, "root_subset_seed":3771902,
            "training_shuffle_seed":718023, "validation_subset_seed":109487,
        }))?,
    )?;
    let mut order: Vec<usize> = selected
        .iter()
        .flat_map(|i| (0..32).map(move |draw| i * 128 + draw))
        .collect();
    let mut validation: Vec<_> = (0..dev.racks.len()).collect();
    validation.shuffle(&mut StdRng::seed_from_u64(109487));
    validation.truncate(16384);
    let mut log = fs::File::create_new(out.join("epochs.jsonl"))?;
    let sampler = gpu_samples::Sampler::start(&out.join("gpu.csv"))?;
    let mut steps = 0;
    for epoch in 0..=epochs {
        let start = gpu_samples::unix_ms();
        let wall = Instant::now();
        if epoch > 0 {
            order.shuffle(&mut rng);
            for part in order.chunks(batch / 4) {
                steps += 1;
                let fraction = steps as f32 / (epochs * order.len().div_ceil(batch / 4)) as f32;
                let lr = 0.00012
                    * (steps as f32 / 100.).min(1.)
                    * (0.55 + 0.45 * (std::f32::consts::PI * fraction).cos());
                let ids: Vec<_> = part
                    .iter()
                    .flat_map(|i| (0..4).map(move |action| i + 32 * action))
                    .collect();
                train.batch(&mut model, &ids, Some(lr))?;
            }
        }
        gpu(model.synchronize())?;
        let elapsed = wall.elapsed().as_secs_f64();
        let telemetry = sampler.window(start, gpu_samples::unix_ms());
        let metrics = grade(&dev, &mut model, &validation, batch)?;
        let row = json!({"epoch":epoch,"steps":steps,"validation":metrics,"rows":4*order.len(),"parameters":model.parameters(),"seconds":elapsed,"positions_per_s":(epoch>0).then(||4.*order.len() as f64/elapsed),"gpu_mean_peak_mib_samples":telemetry});
        println!("{row}");
        writeln!(log, "{row}")?;
        log.flush()?;
        gpu(model.save(&out.join(format!("epoch-{epoch}.bin"))))?;
    }
    Ok(())
}

#[path = "reply_apprentice/clocked.rs"]
mod clocked;
#[path = "reply_apprentice/price.rs"]
mod price;
#[path = "reply_apprentice/replay.rs"]
mod replay;
#[path = "reply_apprentice/wide.rs"]
mod wide;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, k, l, r, out] if cmd == "judge-control" => {
            wide::judge_control(k.as_ref(), l.as_ref(), r.as_ref(), out.as_ref())
        }
        [cmd, k, l, roster, weights, worlds, count, threads, out] if cmd == "wide-select" => {
            wide::select(
                k.as_ref(),
                l.as_ref(),
                roster.as_ref(),
                weights.as_ref(),
                worlds.parse()?,
                count.parse()?,
                threads.parse()?,
                out.as_ref(),
            )
        }
        [cmd, k, l, roster, picks, out] if cmd == "wide-settle" => wide::settle(
            k.as_ref(),
            l.as_ref(),
            roster.as_ref(),
            picks.as_ref(),
            out.as_ref(),
        ),
        [cmd, k, l, dev, weights, out] if cmd == "price" => price::run(
            k.as_ref(),
            l.as_ref(),
            dev.as_ref(),
            weights.as_ref(),
            out.as_ref(),
        ),
        [cmd] if cmd == "audit" => {
            println!(
                "{:?} {:?}",
                gpu(crab_inference::spatial::rack_bank::audit_moves())?,
                gpu(crab_inference::spatial::rack_bank::move_value::audit_reply_objective())?
            );
            Ok(())
        }
        [cmd, k, l, roster, weights, worlds, out] if cmd == "fixed" => {
            let n: usize = worlds.parse()?;
            ensure!(n > 0 && n % 32 == 0);
            replay::run(
                k.as_ref(),
                l.as_ref(),
                roster.as_ref(),
                Path::new(""),
                weights,
                Some(n),
                out.as_ref(),
            )
        }
        [cmd, k, l, roster, tapes, weights, out] if cmd == "replay" => replay::run(
            k.as_ref(),
            l.as_ref(),
            roster.as_ref(),
            tapes.as_ref(),
            weights,
            None,
            out.as_ref(),
        ),
        [cmd, k, l, p, out, n] if cmd == "export" => {
            export(k.as_ref(), l.as_ref(), p.as_ref(), out.as_ref(), n.parse()?)
        }
        [cmd, k, train, dev, out, epochs, batch, roots] if cmd == "fit" => fit(
            k.as_ref(),
            train.as_ref(),
            dev.as_ref(),
            out.as_ref(),
            epochs.parse()?,
            batch.parse()?,
            roots.parse()?,
        ),
        _ => anyhow::bail!(
            "export KWG KLV DENSE_PLAN OUTPUT FIELDS | fit KWG TRAIN DEV OUTPUT EPOCHS BATCH ROOTS | audit | price KWG KLV DEV WEIGHTS OUTPUT | fixed KWG KLV ROSTER WEIGHTS WORLDS OUTPUT | wide-select KWG KLV ROSTER WEIGHTS WORLDS FIELDS WORKERS OUTPUT | wide-settle KWG KLV ROSTER SEALED OUTPUT_DIR | judge-control KWG KLV ROSTER OUTPUT | replay KWG KLV ROSTER TAPES WEIGHTS_OR_TEACHER OUTPUT"
        ),
    }
}
