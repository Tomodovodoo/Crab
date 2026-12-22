use super::{Kwg, Position, Split, Trainer, Weights, sha256};
use crab_arena::{
    cf_leaf::Reader3,
    cf_shard::{Header, Reader, Record},
};
use crab_core::{klv::Klv, movegen::PackedMove};
use std::{
    collections::HashSet,
    fs,
    io::{BufReader, Write},
    path::Path,
};

fn centered_mse(residual: [f64; 4]) -> f64 {
    let mean = residual.iter().sum::<f64>() / 4.;
    residual.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 4.
}

enum Shard<'a> {
    Raw(Reader<BufReader<fs::File>>),
    Horizon(Reader3, &'a Klv),
}

impl<'a> Shard<'a> {
    fn open(path: &str, split: &str, klv: Option<&'a Klv>) -> Self {
        let path = Path::new(path);
        if path.is_dir() {
            Self::Horizon(
                Reader3::open(path, split).expect("completed CFC3 shard"),
                klv.expect("CFC3 requires the rollout KLV2 file"),
            )
        } else {
            Self::Raw(
                Reader::open(BufReader::new(fs::File::open(path).expect("shard")), split).unwrap(),
            )
        }
    }
    fn header(&self) -> &Header {
        match self {
            Self::Raw(r) => &r.header,
            Self::Horizon(r, _) => &r.manifest.header,
        }
    }
    fn next(&mut self, lex: &Kwg) -> Option<(Record, [PackedMove; 4], Vec<[f64; 4]>)> {
        match self {
            Self::Raw(reader) => {
                let (record, moves) = reader.next_with_moves(lex).unwrap()?;
                let targets = record
                    .worlds
                    .iter()
                    .map(|w| std::array::from_fn(|i| f64::from(w.outcomes[i].delta)))
                    .collect();
                Some((record, moves, targets))
            }
            Self::Horizon(reader, klv) => {
                let (record, moves) = reader.next_with_moves(lex).unwrap()?;
                let targets = (0..record.kept.len())
                    .map(|w| std::array::from_fn(|i| f64::from(record.target(w, i, klv))))
                    .collect();
                Some((record.horizon.root, moves, targets))
            }
        }
    }
}

pub fn controls(args: &[String]) {
    let [kwg, klv, path, split] = args else {
        panic!("cf-controls KWG KLV2 SHARD SPLIT")
    };
    let graph = fs::read(kwg).expect("KWG");
    let table = fs::read(klv).expect("leave values");
    let lex = Kwg::from_bytes(&graph).unwrap();
    let leaves = crab_core::klv::Klv::from_bytes(&table).unwrap();
    let mut reader = Shard::open(path, split, Some(&leaves));
    assert_eq!(reader.header().kwg_sha256, sha256(&graph));
    assert_eq!(reader.header().klv_sha256, sha256(&table));
    let mut metrics = Controls::default();
    while let Some((record, moves, worlds)) = reader.next(&lex) {
        metrics.add(&record, &moves, &worlds, &leaves);
    }
    metrics.report(split);
}

#[derive(Default)]
struct Controls {
    control: f64,
    noise: f64,
    half_disagreement: f64,
    roots: usize,
}

impl Controls {
    fn add(&mut self, record: &Record, moves: &[PackedMove; 4], worlds: &[[f64; 4]], leaves: &Klv) {
        let n = worlds.len();
        assert!(n >= 2, "need independent worlds for noise estimate");
        let at = n / 2;
        let half_mean =
            |w: &[[f64; 4]], i: usize| w.iter().map(|v| v[i]).sum::<f64>() / w.len() as f64;
        let klv = leaves.packed_leave_values(&record.rack, 0, moves).unwrap();
        let mut residual = [0.; 4];
        let mut halves = [0.; 4];
        for i in 0..4 {
            let a = half_mean(&worlds[..at], i);
            let b = half_mean(&worlds[at..], i);
            let target = (a * at as f64 + b * (n - at) as f64) / n as f64;
            residual[i] = f64::from(moves[i].score) + f64::from(klv[i]) - target;
            halves[i] = a - b;
        }
        let gap = centered_mse(halves);
        self.half_disagreement += gap;
        // Independent half means have variance sigma²(1/n1+1/n2).
        // Rescale to the variance of the full n-world mean.
        self.noise += gap * at as f64 * (n - at) as f64 / (n as f64).powi(2);
        self.control += centered_mse(residual);
        self.roots += 1;
    }
    fn report(&self, split: &str) {
        let roots = self.roots;
        assert!(roots > 0, "empty control shard");
        println!(
            "{split}, {roots} roots: centered score+leave RMSE {:.3} points; split-world disagreement {:.3}; estimated full-target sampling noise {:.3} points",
            (self.control / roots as f64).sqrt(),
            (self.half_disagreement / roots as f64).sqrt(),
            (self.noise / roots as f64).sqrt()
        );
    }
}

// Absolute logits are identifiable only up to a position-specific constant.
// Report centered error in the original units of the rollout spread.
fn rmse(trainer: &mut Trainer, ids: &[usize], targets: &[f32], units: f32) -> f64 {
    let mut squared = 0.0;
    for (&id, values) in ids.iter().zip(trainer.logits(ids)) {
        let residual: [f64; 4] =
            std::array::from_fn(|i| f64::from(values[i] - targets[4 * id + i]));
        squared += centered_mse(residual);
    }
    (squared / ids.len() as f64).sqrt() * f64::from(units)
}

pub fn fit(args: &[String]) {
    let (args, table) = match args {
        [args @ .., flag, file] if flag == "--leaf-klv" => {
            (args, Some(fs::read(file).expect("leave table")))
        }
        _ => (args, None),
    };
    let klv = table
        .as_deref()
        .map(|bytes| Klv::from_bytes(bytes).unwrap());
    let [
        kwg,
        checkpoint,
        training,
        validation,
        out,
        epochs,
        lr,
        units,
    ] = args
    else {
        panic!(
            "counterfactual KWG CHECKPOINT TRAIN VALIDATION OUT.crabpol EPOCHS LR POINTS_PER_LOGIT [--leaf-klv KLV2]"
        );
    };
    let epochs: usize = epochs.parse().expect("epochs");
    let lr: f32 = lr.parse().expect("learning rate");
    assert!(epochs > 0 && lr.is_finite() && lr > 0.);
    let graph = fs::read(kwg).expect("KWG");
    let graph_hash = sha256(&graph);
    let lex = Kwg::from_bytes(&graph).unwrap();
    let weights = Weights::load(Path::new(checkpoint)).unwrap();
    let mut data = Vec::new();
    let mut targets = Vec::new();
    let mut train_seeds = HashSet::new();
    let mut roots = HashSet::new();
    let mut train_len = 0;
    let mut continuation = None;
    assert_eq!(
        Path::new(training).is_dir(),
        Path::new(validation).is_dir(),
        "train and validation must use the same target"
    );
    for (path, role) in [(training, "train"), (validation, "validation")] {
        let mut reader = Shard::open(path, role, klv.as_ref());
        let h = reader.header();
        if let Some(table) = &table {
            assert_eq!(h.klv_sha256, sha256(table));
        }
        assert_eq!(h.kwg_sha256, graph_hash);
        let spec = (
            h.continuation.clone(),
            h.horizon,
            h.klv_sha256.clone(),
            h.checkpoint_sha256.clone(),
        );
        assert_eq!(
            continuation.get_or_insert_with(|| spec.clone()),
            &spec,
            "different rollout policies or horizons"
        );
        println!(
            "{role}: {} roots x 4 actions x {} worlds, {} plies",
            h.records, h.worlds, h.horizon
        );
        let mut controls = Controls::default();
        while let Some((r, moves, worlds)) = reader.next(&lex) {
            if role == "validation" {
                if let Some(klv) = &klv {
                    controls.add(&r, &moves, &worlds, klv);
                }
            }
            assert!(
                roots.insert((r.game_seed, r.game_id.clone(), r.ply)),
                "repeated position"
            );
            if role == "train" {
                train_seeds.insert(r.game_seed);
            } else {
                assert!(!train_seeds.contains(&r.game_seed), "split seed overlap");
            }
            for j in 0..4 {
                let sum: f64 = worlds.iter().map(|w| w[j]).sum();
                targets.push((sum / r.worlds.len() as f64) as f32);
            }
            data.push(Position {
                seed: r.game_seed,
                leg: r
                    .game_id
                    .rsplit_once("/game-")
                    .expect("arena game ID")
                    .1
                    .parse()
                    .expect("leg"),
                ply: r.ply.into(),
                split: if role == "train" {
                    Split::Train
                } else {
                    Split::Validation
                },
                board: r.board.try_into().unwrap(),
                rack: r.rack,
                bag: r.bag as usize,
                moves: moves.into(),
                chosen: 0,
                klv: Vec::new(),
            });
        }
        if controls.roots > 0 {
            controls.report(role);
        }
        if role == "train" {
            train_len = data.len();
        }
    }
    let train: Vec<_> = (0..train_len).collect();
    let valid: Vec<_> = (train_len..data.len()).collect();
    let batch = 32.min(train.len());
    let mut trainer = Trainer::new(&weights.0, &data, batch);
    let units = if units == "auto" {
        // Least-squares spread points per policy logit. Remove both root
        // means before fitting the slope; only training worlds enter the fit.
        let mut cross = 0.0;
        let mut squares = 0.0;
        for (&id, values) in train.iter().zip(trainer.logits(&train)) {
            let y = &targets[4 * id..4 * id + 4];
            let xbar = values.iter().map(|&x| f64::from(x)).sum::<f64>() / 4.;
            let ybar = y.iter().map(|&x| f64::from(x)).sum::<f64>() / 4.;
            for (&x, &y) in values.iter().zip(y) {
                let dx = f64::from(x) - xbar;
                cross += dx * (f64::from(y) - ybar);
                squares += dx * dx;
            }
        }
        (cross / squares) as f32
    } else {
        units.parse::<f32>().expect("points per logit or auto")
    };
    assert!(
        units.is_finite() && units > 0.,
        "need positive points per logit"
    );
    println!("using {units:.4} spread points per logit");
    for y in &mut targets {
        *y /= units;
    }
    trainer.set_quartet_targets(&targets);
    println!(
        "before centered spread RMSE: train {:.4}, validation {:.4}",
        rmse(&mut trainer, &train, &targets, units),
        rmse(&mut trainer, &valid, &targets, units)
    );
    let mut step_loss = 0.0;
    for _ in 0..epochs {
        for ids in train.chunks(batch) {
            step_loss = trainer.step(ids, lr, 0.);
        }
    }
    assert!(step_loss.is_finite(), "nonfinite optimization loss");
    println!(
        "after centered spread RMSE: train {:.4}, validation {:.4}",
        rmse(&mut trainer, &train, &targets, units),
        rmse(&mut trainer, &valid, &targets, units)
    );
    let bytes = Weights(trainer.weights()).to_bytes();
    Weights::from_bytes(&bytes).expect("trained weights");
    let folder = Path::new(out)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(folder).expect("checkpoint directory");
    file.write_all(&bytes).unwrap();
    file.persist_noclobber(out).expect("new checkpoint output");
    println!("wrote {out} sha256 {}", sha256(&bytes));
}
