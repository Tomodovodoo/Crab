//! Price a complete first-response value query and check the exported training
//! representation against production move generation on the same NWL23 racks.
use super::*;
use crab_core::movegen::words::best_klv;

pub(super) fn run(k: &Path, l: &Path, dev: &Path, weights: &Path, out: &Path) -> Result<()> {
    let lex = gpu(Kwg::from_bytes(&fs::read(k)?))?;
    lex.word_map();
    let klv = gpu(Klv::from_bytes(&fs::read(l)?))?;
    let mut model = gpu(ReplyApprentice::load(weights))?;
    let manifest: Value = serde_json::from_slice(&fs::read(dev.join("manifest.json"))?)?;
    ensure!(manifest["schema"] == "searched-first-replies-v3" && manifest["split"] == "dev");
    let mut log = Vec::new();
    let mut parity = [0f32; 4];
    for part in manifest["parts"].as_array().context("missing parts")? {
        let path = dev.join(part["file"].as_str().context("missing filename")?);
        ensure!(factual::digest(&path)? == part["sha256"]);
        let boards: Vec<Board> = bincode::deserialize_from(BufReader::new(fs::File::open(path)?))?;
        for b in boards {
            let tiles = b.tiles.as_slice().try_into()?;
            let prepared = Prepared::new(&lex, &tiles);
            let views: Vec<_> = b
                .racks
                .iter()
                .map(|r| View {
                    board: tiles,
                    rack: r.rack,
                    unseen: r.unseen,
                    opponent_rack_size: b.opponent,
                    scores: b.scores,
                    scoreless: b.scoreless,
                    last: None,
                })
                .collect();
            let greedy = || {
                let start = Instant::now();
                let selected: Vec<_> = views
                    .par_iter()
                    .map(|v| best_klv(&prepared, &v.rack, b.bag, &klv))
                    .collect();
                (start.elapsed().as_secs_f64(), selected)
            };
            let score = |model: &ReplyApprentice| -> Result<_> {
                let start = Instant::now();
                let cells = Query::public_cells(&prepared, &tiles);
                let cache = gpu(model.board(&cells))?;
                let queries: Vec<_> = views
                    .par_iter()
                    .map(|v| {
                        crab_arena::reply_backup::state_query(
                            v, &prepared, b.bag, &klv, &b.keep, b.leave,
                        )
                    })
                    .collect::<Result<_>>()?;
                let outputs = gpu(cache.predict(&queries))?;
                Ok((start.elapsed().as_secs_f64(), outputs, cells))
            };
            let ((ts, online, cells), (tg, static_moves)) = if log.len() % 2 == 0 {
                let g = greedy();
                (score(&model)?, g)
            } else {
                (score(&model)?, greedy())
            };
            let mut packed = Vec::new();
            for ((r, v), m) in b.racks.iter().zip(&views).zip(&static_moves) {
                let (key, score, equity) = &r.moves[0];
                ensure!(Key::from(m.action) == *key && m.score == *score && m.equity == *equity);
                let q = gpu(MoveQuery::new(
                    v,
                    &Candidate {
                        action: key.into(),
                        score: *score,
                        prior: *equity,
                        samples: 0,
                        mean: 0.,
                    },
                ))?;
                packed.push(value_query(&q, key, &b.keep, b.leave, b.bag));
            }
            let eager = gpu(model.batch(&[cells], &packed.iter().collect::<Vec<_>>(), None))?;
            for (a, b) in eager.iter().zip(&online) {
                for j in 0..4 {
                    parity[j] = parity[j].max((a[j] - b[j]).abs());
                }
            }
            log.push(json!({"seed":b.seed,"bag":b.bag,"racks":b.racks.len(),"greedy_seconds":tg,"cutoff_seconds":ts}));
            if log.len() == 128 {
                break;
            }
        }
        if log.len() == 128 {
            break;
        }
    }
    ensure!(
        log.len() == 128 && parity.into_iter().all(|v| v < 0.001),
        "cached/exported discrepancy {parity:?}"
    );
    let result = json!({"schema":"first-response-cutoff-cost-v3","weights":factual::digest(weights)?,"gpu_cached_eager_max_abs":parity,"measurements":log});
    fs::File::create_new(out)?.write_all(&serde_json::to_vec(&result)?)?;
    Ok(())
}
