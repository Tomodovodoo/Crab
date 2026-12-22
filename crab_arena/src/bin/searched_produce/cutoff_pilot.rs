//! Replay finished production games, sample the actual joint depth-four queries,
//! and label each with a fresh search on the next mover's decision.
use super::*;
use crab_core::movegen::Prepared;
use crab_core::player::cutoff::greedy::{Leaf, LeafMove};
use rand::seq::SliceRandom;
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    io::{BufRead, BufReader},
    path::PathBuf,
    sync::{Arc, Mutex},
};

fn key(x: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    x.hash(&mut h);
    h.finish()
}

fn event(m: LeafMove) -> Option<gen0::Event> {
    use gen0::{Event, PublicAction};
    Some(match m {
        LeafMove::Missing => return None,
        LeafMove::Place(p, s) => Event {
            action: PublicAction::Place(p),
            score: s,
        },
        LeafMove::Exchange(n) => Event {
            action: PublicAction::Exchange(n),
            score: 0,
        },
        LeafMove::Pass => Event {
            action: PublicAction::Pass,
            score: 0,
        },
    })
}

struct Sample {
    priority: u64,
    world: u64,
    root_move: ActionRecord,
    root_bag: usize,
    row: Row,
    history: [LeafMove; 2],
    native_spread: f32,
    input: LeafCriticInput,
}
#[derive(Default)]
struct Reservoir {
    counts: [usize; 4],
    skipped_depleted: usize,
    samples: [Vec<Sample>; 4],
}
impl Reservoir {
    fn observe(
        &mut self,
        leaf: Leaf<'_, '_>,
        root: &Candidate,
        depth: usize,
        world: u64,
        seed: u64,
        ply: u16,
        root_bag: usize,
    ) {
        if depth != 4 || leaf.public_choice {
            return;
        }
        if leaf.bag < 2 {
            self.skipped_depleted += 1;
            return;
        }
        let band =
            usize::from(leaf.bag > 7) + usize::from(leaf.bag > 14) + usize::from(leaf.bag > 30);
        self.counts[band] += 1;
        let priority = key((seed, ply, world, root.action));
        let bin = &mut self.samples[band];
        if bin.len() == 4 && bin[3].priority <= priority {
            return;
        }
        let row = Row {
            ply,
            depth: 4,
            board: *leaf.board,
            kept: leaf.kept,
            unassigned: leaf.unassigned,
            scores: leaf.scores,
            bag: leaf.bag,
            scoreless: leaf.scoreless,
            history: leaf.history.map(event),
            exchanges: leaf.exchanges,
            reply: None,
            reply2: None,
            spread: 0,
            proof_ply: None,
        };
        bin.push(Sample {
            priority,
            world,
            root_move: ActionRecord::new(root.action, root.score),
            root_bag,
            row,
            history: leaf.history,
            native_spread: leaf.native_spread,
            input: LeafCriticInput::from_leaf(leaf),
        });
        bin.sort_by_key(|s| s.priority);
        bin.truncate(4);
    }
    fn choose(mut self) -> Result<Vec<(usize, usize, Sample)>> {
        // One per nonempty band; fill remaining places from the residual queries
        // in priority order, so short games can still supply four distinct rows.
        let mut selected = Vec::new();
        let mut extra = Vec::new();
        for (i, samples) in self.samples.iter_mut().enumerate() {
            if !samples.is_empty() {
                selected.push((i, samples.remove(0)));
            }
            extra.extend(samples.drain(..).map(|s| (i, s)));
        }
        extra.sort_by_key(|(_, s)| s.priority);
        selected.extend(extra.into_iter().take(4 - selected.len()));

        let mut quota = [0; 4];
        for (b, _) in &selected {
            quota[*b] += 1;
        }
        Ok(selected
            .into_iter()
            .map(|(b, s)| (self.counts[b], quota[b], s))
            .collect())
    }
}

trait DistributionScorer: greedy::Scorer<LeafCriticInput> {
    fn distributions(
        &mut self,
        rows: &[LeafCriticInput],
    ) -> std::result::Result<Vec<LeafPrediction>, String>;
}
impl DistributionScorer for LeafSlots {
    fn distributions(
        &mut self,
        rows: &[LeafCriticInput],
    ) -> std::result::Result<Vec<LeafPrediction>, String> {
        self.predict_distributions(rows)
    }
}
impl DistributionScorer for Client<LeafCriticInput> {
    fn distributions(
        &mut self,
        rows: &[LeafCriticInput],
    ) -> std::result::Result<Vec<LeafPrediction>, String> {
        self.predict_distributions(rows)
    }
}

#[derive(Default)]
pub(super) struct GameLabels {
    eligible: usize,
    rows: Vec<Value>,
    seconds: f64,
    evaluations: u64,
}

impl GameLabels {
    pub(super) fn write(&mut self, dir: &Path, manifest: &mut Value) -> Result<()> {
        ensure!(self.rows.len() == self.eligible.min(4));
        for row in &mut self.rows {
            row["checkpoint"] = manifest["checkpoint"].clone();
        }
        let path = dir.join("cutoff.jsonl");
        write_lines(&path, &self.rows)?;
        manifest["cutoff_sha256"] = factual::digest(&path)?.into();
        manifest["cutoff_rows"] = self.rows.len().into();
        manifest["cutoff_eligible_queries"] = self.eligible.into();
        manifest["cutoff_shortfall_reason"] = if self.eligible < 4 {
            "fewer_than_four_physical_depth_four_queries".into()
        } else {
            Value::Null
        };
        manifest["cutoff_label_seconds"] = self.seconds.into();
        manifest["cutoff_net_evaluations"] = self.evaluations.into();
        Ok(())
    }
    pub(super) fn verify(dir: &Path, manifest: &Value) -> Result<bool> {
        let eligible = manifest["cutoff_eligible_queries"]
            .as_u64()
            .context("missing cutoff query count")?;
        Ok(manifest["cutoff_rows"] == eligible.min(4)
            && manifest["cutoff_sha256"] == factual::digest(&dir.join("cutoff.jsonl"))?)
    }
}

#[derive(Default)]
pub(super) struct Capture(Arc<Mutex<Reservoir>>);

impl Capture {
    pub(super) fn observer(&self, seed: u64, ply: u16, bag: usize) -> Arc<greedy::CutoffObserver> {
        let set = self.0.clone();
        Arc::new(move |leaf, root, depth, world| {
            set.lock()
                .unwrap()
                .observe(leaf, root, depth, world, seed, ply, bag);
        })
    }

    pub(super) fn finish(
        self,
        engine: &Engine,
        slots: &mut Slots<Client<LeafCriticInput>>,
        turns: &[Turn],
        seed: u64,
        source: u64,
    ) -> Result<GameLabels> {
        let set = Arc::into_inner(self.0)
            .context("outstanding cutoff observer")?
            .into_inner()
            .unwrap();
        let reply = engine
            .teacher
            .replies
            .context("cutoff labels require searched replies")?;
        let source_split = gen0::split(source);
        let eligible = set.counts.iter().sum();
        let start = Instant::now();
        let before = slots.scorer().submitted_rows();
        let mut rows = Vec::new();
        for (n, q, s) in set.choose()? {
            let turn = turns
                .get(usize::from(s.row.ply))
                .context("missing cutoff turn")?;
            ensure!(turn.ply == s.row.ply);
            let mut j = label(engine.k, engine.l, reply, engine.pool, slots, &s)?;
            j["schema"] = "cutoff-searched-v1".into();
            j["game_seed"] = seed.into();
            j["source_seed"] = source.into();
            j["source_split"] = source_split.into();
            j["split"] = ["train", "dev", "test"][source_split].into();
            j["query_world"] = s.world.into();
            j["root_action"] = json!(s.root_move);
            j["root_played"] = (s.root_move.action()?
                == turn.action.context("missing played action")?.action()?)
            .into();
            j["root_bag"] = s.root_bag.into();
            j["last_mover_seat"] = (1 - turn.seat).into();
            j["band_queries"] = n.into();
            j["band_sampled"] = q.into();
            rows.push(j);
        }
        let evaluations = slots.scorer().submitted_rows() - before;
        Ok(GameLabels {
            eligible,
            rows,
            seconds: start.elapsed().as_secs_f64(),
            evaluations,
        })
    }
}

fn choose(
    k: &Kwg,
    l: &Klv,
    v: &View,
    bag: usize,
    r: ReplySearch,
    seed: u64,
    pool: &rayon::ThreadPool,
    slots: &mut Slots<impl DistributionScorer>,
    timing: &cutoff::PipelineTiming,
) -> Result<Candidate> {
    let until = Instant::now() + Duration::from_secs(900);
    let mut field = cutoff::deep_candidates(k, l, v);
    let budget = if r.late(bag) {
        field = greedy::reply::late_finalists(
            k,
            l,
            v,
            field,
            seed,
            until,
            greedy::reply::LATE_SCREEN_WORLDS,
            pool,
        )
        .0;
        greedy::ReplyBudget::LateStages(greedy::reply::LATE_STAGE_WORLDS)
    } else {
        greedy::ReplyBudget::Evaluations(8192)
    };
    let choice = greedy::search_reply_halving(
        k,
        l,
        v,
        field,
        seed,
        until,
        budget,
        pool,
        Horizon::FourFromBag(0),
        128,
        greedy::Valuation::ModelWithEmptyLeaves,
        slots,
        timing,
        LeafCriticInput::from_leaf,
        r,
    )
    .map_err(anyhow::Error::msg)?;
    ensure!(Instant::now() < until, "incomplete search");
    choice
        .candidates
        .into_iter()
        .find(|c| c.action == choice.action)
        .context("selected candidate missing")
}

fn label(
    k: &Kwg,
    l: &Klv,
    r: ReplySearch,
    pool: &rayon::ThreadPool,
    slots: &mut Slots<impl DistributionScorer>,
    s: &Sample,
) -> Result<Value> {
    let row = &s.row;
    let prepared = Prepared::new(k, &row.board);
    let rebuilt = LeafCriticInput::new(
        &prepared,
        &row.board,
        row.kept,
        row.unassigned,
        row.scores,
        row.bag,
        row.scoreless,
        s.history,
        row.exchanges,
        s.native_spread,
    );
    ensure!(rebuilt == s.input, "record changed the physical net input");
    let prediction = slots
        .scorer_mut()
        .distributions(std::slice::from_ref(&s.input))
        .map_err(anyhow::Error::msg)?[0]
        .mp;
    let mut tiles: Vec<_> = row
        .unassigned
        .iter()
        .enumerate()
        .flat_map(|(i, &n)| std::iter::repeat_n(i, n as usize))
        .collect();
    // The feature row hides refill identities. Draw a fresh next rack from
    // precisely that pool; the 64-world SE is conditional on this rack.
    let refill_seed = key((s.priority, "next-refill"));
    tiles.shuffle(&mut StdRng::seed_from_u64(refill_seed));
    let mut rack = row.kept[1];
    let needed = 7 - rack.iter().sum::<u8>();
    ensure!(tiles.len() == usize::from(needed + 7 - row.kept[0].iter().sum::<u8>() + row.bag));
    let mut unseen = std::array::from_fn(|i| row.unassigned[i] + row.kept[0][i]);
    for &tile in &tiles[..usize::from(needed)] {
        rack[tile] += 1;
        unseen[tile] -= 1;
    }
    let v = View {
        board: row.board,
        rack,
        unseen,
        opponent_rack_size: 7,
        scores: [row.scores[1], row.scores[0]],
        scoreless: row.scoreless,
        last: None,
    };
    slots.root_exchanges = [row.exchanges[1], row.exchanges[0]];
    slots.known_opponent = None; // Selection uses the next mover's public information.
    let timing = cutoff::PipelineTiming::default();
    let select_seed = key((s.priority, "selection"));
    let price_seed = key((s.priority, "held-out"));
    let start = Instant::now();
    let chosen = choose(
        k,
        l,
        &v,
        row.bag as usize,
        r,
        select_seed,
        pool,
        slots,
        &timing,
    )?;
    let selection_seconds = start.elapsed().as_secs_f64();
    let mut price_evals = 0;
    let vals = teacher::reply_worlds(
        k,
        l,
        &v,
        std::slice::from_ref(&chosen),
        row.kept[0],
        price_seed,
        64,
        Horizon::FourFromBag(0),
        slots.root_exchanges,
        r,
        pool,
        Instant::now() + Duration::from_secs(900),
        LeafCriticInput::from_leaf,
        |rows| {
            price_evals += rows.len();
            rows.chunks(128)
                .map(|c| slots.scorer_mut().distributions(c))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map(|all| all.into_iter().flatten().collect())
        },
        |p| f64::from(p.mp),
    )
    .map_err(anyhow::Error::msg)?;
    let mut estimate = Estimate::new();
    for val in vals {
        match val {
            teacher::Return::Settled(margin) => estimate.settled(-margin),
            teacher::Return::Leaf {
                input,
                last_is_root,
            } => estimate.prediction(input, !last_is_root)?,
        }
    }
    ensure!(estimate.n == 64);
    Ok(
        json!({"input":row,"native_spread":s.native_spread,"prediction":prediction,"label":estimate.mp,"label_se":estimate.se(),
        "label_pmf":estimate.mean_pmf(),"refill_seed":refill_seed,"next_rack":rack,"selection_seed":select_seed,"pricing_seed":price_seed,
        "reply":ActionRecord::new(chosen.action,chosen.score),"selection_evals":timing.submitted_neural.load(Ordering::Relaxed),"pricing_evals":price_evals,
        "selection_seconds":selection_seconds,"label_seconds":start.elapsed().as_secs_f64(),"pricing_worlds":estimate.n}),
    )
}

pub(super) fn run(args: &[String], archive: bool) -> Result<()> {
    let [graph, klv, checkpoint, out, dirs @ ..] = args else {
        anyhow::bail!("--cutoff-label-pilot KWG KLV GEN0 OUT GAME_DIR...")
    };
    ensure!(!dirs.is_empty());
    let out = Path::new(out);
    fs::create_dir_all(out)?;
    let net_sha = factual::digest(Path::new(checkpoint))?;
    let graph_sha = factual::digest(Path::new(graph))?;
    let klv_sha = factual::digest(Path::new(klv))?;
    let k = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let l = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    let mut device = LeafSlots::new(
        LeafCritic::load(Path::new(checkpoint), Precision::F16).map_err(anyhow::Error::msg)?,
        128,
    )
    .map_err(anyhow::Error::msg)?;
    device.use_fixed_shape();
    let mut slots = Slots::with_slots(device, 2, true).map_err(anyhow::Error::msg)?;
    let r = ReplySearch::new(4, "every")
        .and_then(|r| r.with_later_k(Some(2)))
        .map_err(anyhow::Error::msg)?;
    let r = ReplySearch {
        plies: greedy::reply::ReplyPlies::EveryLate,
        ..r
    };
    let stop = PathBuf::from(std::env::var("CRAB_SCORER_STOP_FILE")?);
    for dir in dirs {
        let dir = Path::new(dir);
        let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        let seed = manifest["seed"].as_u64().context("missing seed")?;
        let source_seed = manifest.get("entry").map_or(Ok(seed), |e| {
            e["source_seed"].as_u64().context("missing entry source")
        })?;
        let source_split = gen0::split(source_seed);
        ensure!(
            if archive {
                source_split < 2
            } else {
                source_split == 1 && manifest.get("entry").is_none()
            },
            "invalid replay cohort"
        );
        ensure!(
            manifest["checkpoint"] == net_sha
                && manifest["graph"] == graph_sha
                && manifest["klv"] == klv_sha
        );
        ensure!(
            manifest["batch"] == 128
                && manifest["common_worlds"] == 64
                && manifest["candidates"] == 64
                && manifest["response_k"] == 1
                && manifest["cutoff_view"] == greedy::reply::CUTOFF_VIEW
                && manifest["reply_view"] == greedy::reply::REPLY_VIEW
                && manifest["net_evaluation_budget"] == 8192
                && manifest["depths"] == json!([4, 4, 4])
                && manifest["held_out_depths"] == json!([4, 4, 4])
                && manifest["reply_field"] == "static"
                && manifest["reply_plies"] == "every"
                && !manifest["low_greedy_six"].as_bool().unwrap_or(false)
                && manifest["rung"] == 4
                && manifest["reply_k"] == 4
                && manifest["reply_later_k"] == 2
                && manifest.get("depth_schedule").is_none_or(Value::is_null)
        );
        ensure!(
            manifest["turns_sha256"] == factual::digest(&dir.join("turns.jsonl"))?
                && manifest["rows_sha256"] == factual::digest(&dir.join("searched.jsonl"))?
        );
        let target = out.join(format!("game-{seed}.json"));
        ensure!(!target.exists(), "already sampled {seed}");
        let (mut game, mut tape) = if let Some(e) = manifest.get("entry") {
            let path = Path::new(e["source_game"].as_str().context("missing entry path")?);
            let mut source = entry(
                &k,
                path,
                e["entry_bag"].as_u64().context("entry bag")? as usize,
            )?;
            let mut expected = source.provenance.clone();
            expected["reshuffle_seed"] = seed.into();
            ensure!(&expected == e, "suffix source provenance mismatch");
            source.game.reshuffle_remaining_bag(seed);
            (source.game, source.tape)
        } else {
            (Referee::with_opening_scores(seed, [0, 0]), Tape::default())
        };
        let samples = Arc::new(Mutex::new(Reservoir::default()));
        let mut replayed = std::collections::BTreeMap::new();
        let mut agreements = 0;
        let mut decisions = 0;
        let start = Instant::now();
        for line in BufReader::new(fs::File::open(dir.join("turns.jsonl"))?).lines() {
            ensure!(!stop.exists(), "stop file present");
            let turn: Value = serde_json::from_str(&line?)?;
            let ply = turn["ply"].as_u64().context("ply")? as u16;
            let mover = game.observation(Seat::First).public.turn;
            let obs = game.observation(seat(mover));
            let v = View::of(&obs);
            let bag = obs.bag_size;
            ensure!(turn_record(seed, ply, mover, bag, &v).root_identity == turn["root_identity"]);
            if turn["action"].is_null() {
                break;
            }
            let played: ActionRecord = serde_json::from_value(turn["action"].clone())?;
            let mv = played.action()?;
            if let Some(select_seed) = turn["selection_world_seed"].as_u64() {
                let set = Arc::clone(&samples);
                slots.cutoff_observer = Some(Arc::new(move |leaf, root, depth, world| {
                    set.lock()
                        .unwrap()
                        .observe(leaf, root, depth, world, seed, ply, bag);
                }));
                slots.root_exchanges = [tape.exchanges[mover], tape.exchanges[1 - mover]];
                let selected = choose(
                    &k,
                    &l,
                    &v,
                    bag,
                    r,
                    select_seed,
                    &workers,
                    &mut slots,
                    &cutoff::PipelineTiming::default(),
                )?;
                ensure!(replayed.insert(ply, (mover, selected.action, mv)).is_none());
                decisions += 1;
                agreements += usize::from(selected.action == mv);
                slots.cutoff_observer = None;
            }
            play(&k, &mut game, mv, played.event.score)?;
            tape.push(mover, mv, played.event.score);
        }
        let capture_seconds = start.elapsed().as_secs_f64();
        let set = Arc::into_inner(samples).unwrap().into_inner().unwrap();
        let counts = set.counts;
        let skipped = set.skipped_depleted;
        let mut records = Vec::new();
        for (n, q, s) in set.choose()? {
            ensure!(!stop.exists(), "stop file present");
            let mut j = label(&k, &l, r, &workers, &mut slots, &s)?;
            j["query_world"] = s.world.into();
            j["root_action"] = json!(s.root_move);
            j["root_bag"] = s.root_bag.into();
            let (root_seat, replay_pick, played) = replayed[&s.row.ply];
            j["root_played"] = (s.root_move.action()? == played).into();
            j["replay_selected_branch"] = (s.root_move.action()? == replay_pick).into();
            j["last_mover_seat"] = (1 - root_seat).into();
            j["band_queries"] = n.into();
            j["band_sampled"] = q.into();
            if archive {
                j["schema"] = "cutoff-searched-v1".into();
                j["source_seed"] = source_seed.into();
                j["source_split"] = source_split.into();
                j["split"] = ["train", "dev", "test"][source_split].into();
                j["game_seed"] = seed.into();
                j["checkpoint"] = net_sha.clone().into();
            }
            records.push(j);
        }
        ensure!(
            records.len() == 4,
            "archive replay has fewer than four eligible queries"
        );
        let result = json!({"schema":"cutoff-label-pilot-v1","game_seed":seed,"source_seed":source_seed,"split":(["train","dev","test"][source_split]),"checkpoint":net_sha,
            "source_manifest_sha256":factual::digest(&dir.join("manifest.json"))?,"binary":factual::digest(&std::env::current_exe()?)?,
            "root_decisions":decisions,"replay_move_agreements":agreements,"eligible_queries_by_band":counts,
            "skipped_bag_0_or_1":skipped,"capture_seconds":capture_seconds,"total_seconds":start.elapsed().as_secs_f64(),"samples":records});
        let mut tmp = tempfile::NamedTempFile::new_in(out)?;
        serde_json::to_writer(&mut tmp, &result)?;
        tmp.flush()?;
        tmp.persist_noclobber(target)?;
    }
    Ok(())
}
