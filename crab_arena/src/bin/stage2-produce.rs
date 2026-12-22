use anyhow::{Context, Result, ensure};
use crab_arena::{
    factual,
    gen0::{self, Deal, Event},
    stage2_broker::{Broker, Client, Purpose},
    stage2_raw::late_policy,
    stage2_tape::{Tape, oriented, play, price_arms, proof, seat},
};
use crab_core::{
    Seat,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{
        View,
        cutoff::{
            self,
            greedy::{self, Horizon, Slots},
            top_two,
        },
        endgame::v2,
    },
    referee::Referee,
};
use crab_inference::spatial::{
    Precision,
    leaf::{LeafCritic, LeafCriticInput, LeafSlots},
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::json;
use std::{
    fs,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};
/// Each sibling pair is labelled on this many common worlds in which the
/// opponent holds its actual kept leave.
const SIBLING_KEEP_WORLDS: u64 = 64;

/// The allocator for full turns. Sequential halving at 1,024 branch leaves is
/// the default. CRAB_STAGE2_FULL_HALVING=0 selects Top-Two, whose full turns
/// that stop on separation still supply a sibling pair. Reply and policy
/// eligibility keep their completed-turn definition under both.
fn full_halving() -> Result<bool> {
    match std::env::var("CRAB_STAGE2_FULL_HALVING").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("1") => Ok(true),
        Ok("0") => Ok(false),
        _ => anyhow::bail!("CRAB_STAGE2_FULL_HALVING must be 0 or 1"),
    }
}

fn policy_eligible(cap: u64, rounds: u64, stop: top_two::Stop) -> bool {
    cap == 472 && rounds == cap && stop == top_two::Stop::DealLimit
}

fn game(
    k: &Kwg,
    l: &Klv,
    slots: &mut Slots<Client<LeafCriticInput>>,
    pool: &rayon::ThreadPool,
    seed: u64,
    leg: usize,
    prune_late: bool,
    horizon: Horizon,
    batch: usize,
    end: Instant,
    timing: &cutoff::PipelineTiming,
) -> Result<Option<(Deal, gen0::Stage2TargetsV1, serde_json::Value, usize)>> {
    let mut game = Referee::with_opening_scores(seed, [0, 0]);
    let mut tape = Tape::default();
    let mut rows = Vec::new();
    let mut events = Vec::new();
    let mut refill_counts = Vec::new();
    let mut labels = Vec::new();
    let mut siblings = Vec::new();
    let mut keeps = [None; 2];
    let mut proofs = [0; 3];
    let table = v2::Table::new(1 << 15);
    let mut rng = StdRng::seed_from_u64(seed ^ ((leg as u64) << 63));
    let mut eligible = 0;
    let full_halving = full_halving()?;
    let (spread, certificate) = loop {
        if Instant::now() >= end {
            return Ok(None);
        }
        let obs = game.observation(Seat::First);
        let turn = obs.public.turn;
        let ply = u16::try_from(events.len())?;
        if obs.public.terminal {
            break (obs.public.scores[0] - obs.public.scores[1], None);
        }
        if let Some(value) = proof(k, &table, &game, &mut proofs)? {
            rows.push((tape.empty_row(&game, ply), 1 - turn));
            break (value, Some(ply));
        }
        // An unproved empty-bag state is the position a two-ply leaf lands on.
        // Both racks are known, so its played settlement carries no draw luck.
        // Such a row has bag zero and a proof_ply other than its own ply.
        if obs.bag_size == 0 {
            rows.push((tape.empty_row(&game, ply), 1 - turn));
        }
        let view = View::of(&game.observation(seat(turn)));
        let until = Instant::now() + Duration::from_secs(86400);
        let search_start = Instant::now();
        let (action, score) = if obs.bag_size < 8 {
            let (action, score) = match obs.bag_size {
                0 => v2::fixed_in(&table, k, &view, until, 4096, false).best,
                1 => {
                    crab_core::player::last_draw::choose_fixed_v2(&table, k, l, &view, until, 4096)
                        .row
                }
                _ => {
                    let seed = rng.r#gen();
                    let c = if prune_late {
                        cutoff::search_batched(
                            k, l, &view, cutoff::deep_candidates(k, l, &view), seed, until,
                            1024, pool, cutoff::DEEP, cutoff::Evaluation::FixedPrunedNative,
                            |_, _| (), |_, _, _| unreachable!(),
                        )
                    } else {
                        cutoff::search_deep(k, l, &view, seed, until, 1024, pool)
                    };
                    (c.action, c.score)
                }
            };
            labels.push(json!({"ply":ply,"kind":"late","bag":obs.bag_size,"elapsed_us":search_start.elapsed().as_micros() as u64}));
            (action, score)
        } else {
            let full = match std::env::var("CRAB_STAGE2_METER_ARM").as_deref() {
                Ok("fast") => false,
                Ok("full") => true,
                Err(_) => rng.gen_ratio(1, 8),
                _ => anyhow::bail!("unknown meter arm"),
            };
            let mut candidates = cutoff::deep_candidates(k, l, &view);
            candidates.truncate(12);
            // Eight full-field scout worlds, followed by two branches per world.
            let cap = if full { 472 } else { 24 };
            slots.root_exchanges = [tape.exchanges[turn], tape.exchanges[1 - turn]];
            let selection_seed: u64 = rng.r#gen();
            let use_halving = full && full_halving;
            let select = |v: &View, field, slots: &mut Slots<Client<LeafCriticInput>>| -> Result<_> {
                if use_halving {
                    let choice = greedy::search_fixed_halving(k, l, v, field, selection_seed, until,
                        1024, pool, horizon, batch, greedy::Valuation::ModelWithEmptyLeaves,
                        slots, timing, LeafCriticInput::from_leaf).map_err(anyhow::Error::msg)?;
                    let samples: u64 = choice.candidates.iter().map(|c| c.samples).sum();
                    // OnlyCandidate spends one branch. Wider odd fields can leave one unpaired leaf.
                    let qualified = choice.candidates.len() >= 2 && (1023..=1024).contains(&samples);
                    if choice.candidates.len() >= 2 && Instant::now() < end {
                        ensure!(qualified && choice.candidates[0].samples == choice.candidates[1].samples
                            && choice.candidates.iter().skip(2).all(|c| c.samples < choice.candidates[0].samples),
                            "incomplete full-turn finalists");
                    }
                    Ok((choice, qualified, false))
                } else {
                    let (choice, report) = greedy::search_top_two(k, l, v, field, selection_seed,
                        until, cap, pool, horizon, batch, greedy::Valuation::ModelWithEmptyLeaves,
                        slots, timing, top_two::Options::for_device(cap,batch), LeafCriticInput::from_leaf)
                        .map_err(anyhow::Error::msg)?;
                    let completed = policy_eligible(cap, choice.rounds, report.stop);
                    Ok((choice, completed, report.stop == top_two::Stop::Separated))
                }
            };
            let (choice, completed, separated) = select(&view, candidates, slots)?;
            if Instant::now() >= end {
                return Ok(None);
            }
            // Freeze both identities before opening the pricing tape. The pricing
            // result is logged only; the selection above still owns the move.
            let verify =
                eligible == 0 && std::env::var_os("CRAB_STAGE2_PERMUTATION_TEST").is_some();
            let priced_turn = completed || (full && separated);
            let (mut public_price_us, mut keep_price_us) = (0u64, 0u64);
            let root_values = if priced_turn && choice.candidates.len() >= 2 {
                let arms = choice.candidates[..2].to_vec();
                ensure!(arms[0].action == choice.action && arms.iter().all(|c| c.samples > 0));
                let pricing_seed = selection_seed ^ 0xc36a_972e_fb10_4d85;
                const WORLDS: u64 = 8;
                slots.scorer_mut().purpose = Purpose::PublicPrice;
                let public_start = Instant::now();
                let (priced, receipt) = greedy::search_top_two(
                    k,
                    l,
                    &view,
                    arms.clone(),
                    pricing_seed,
                    until,
                    WORLDS,
                    pool,
                    horizon,
                    batch,
                    greedy::Valuation::ModelWithEmptyLeaves,
                    slots,
                    timing,
                    top_two::Options::for_device(WORLDS, batch),
                    LeafCriticInput::from_leaf,
                )
                .map_err(anyhow::Error::msg)?;
                public_price_us = public_start.elapsed().as_micros() as u64;
                slots.scorer_mut().purpose = Purpose::Selection;
                if receipt.full_deals != WORLDS {
                    return Ok(None);
                }
                ensure!(receipt.pair_deals == 0 && priced.candidates.len() == 2);
                if verify {
                    let redrawn = Referee::sample_hidden(
                        obs.public,
                        view.rack,
                        obs.bag_size,
                        selection_seed ^ 31,
                    )
                    .map_err(anyhow::Error::msg)?;
                    ensure!(
                        redrawn.observation(seat(1 - turn)).own.rack
                            != game.observation(seat(1 - turn)).own.rack
                    );
                    let v = View::of(&redrawn.observation(seat(turn)));
                    let mut field = cutoff::deep_candidates(k, l, &v);
                    field.truncate(12);
                    let replay =
                        |field, seed, worlds, slots: &mut Slots<Client<LeafCriticInput>>| {
                            greedy::search_top_two(
                                k,
                                l,
                                &v,
                                field,
                                seed,
                                until,
                                worlds,
                                pool,
                                horizon,
                                batch,
                                greedy::Valuation::ModelWithEmptyLeaves,
                                slots,
                                timing,
                                top_two::Options::for_device(worlds, batch),
                                LeafCriticInput::from_leaf,
                            )
                            .map(|r| r.0)
                            .map_err(anyhow::Error::msg)
                        };
                    let again = select(&v, field, slots)?.0;
                    let again_price =
                        replay(again.candidates[..2].to_vec(), pricing_seed, WORLDS, slots)?;
                    for (a, b) in [(&choice, &again), (&priced, &again_price)] {
                        ensure!(a.action == b.action && a.candidates.len() == b.candidates.len());
                        for (left, right) in a.candidates.iter().zip(&b.candidates) {
                            ensure!(
                                (left.action, left.samples, left.mean.to_bits())
                                    == (right.action, right.samples, right.mean.to_bits()),
                                "hidden permutation changed search"
                            );
                        }
                    }
                }
                // The label worlds may use the opponent's actual leave because
                // the sibling rows show it to the net. Selection stayed public.
                let conditioned = match keeps[1 - turn] {
                    Some(other) => {
                        slots.scorer_mut().purpose = Purpose::KeepPrice;
                        let keep_start = Instant::now();
                        let priced = price_arms(
                        k,
                        l,
                        &view,
                        &arms,
                        Some(other),
                        pricing_seed ^ 0x9e6c_63d0_876a_3f6b,
                        SIBLING_KEEP_WORLDS,
                        pool,
                        horizon,
                        batch,
                        slots,
                        timing,
                        LeafCriticInput::from_leaf,
                        )?;
                        keep_price_us = keep_start.elapsed().as_micros() as u64;
                        slots.scorer_mut().purpose = Purpose::Selection;
                        Some(priced)
                    },
                    None => None,
                };
                if Instant::now() >= end {
                    return Ok(None);
                }
                let mut values = Vec::new();
                let mut sisters = Vec::new();
                for (i, arm) in arms.iter().enumerate() {
                    let fresh = priced
                        .candidates
                        .iter()
                        .find(|c| c.action == arm.action)
                        .context("missing held-out arm")?;
                    ensure!(
                        fresh.samples == WORLDS
                            && (0.0..=1.0).contains(&fresh.mean)
                            && (0.0..=1.0).contains(&arm.mean)
                    );
                    let mut fork = game.clone();
                    let used = arm.action.consumed();
                    let mover_keep = std::array::from_fn(|i| view.rack[i] - used[i]);
                    play(k, &mut fork, arm.action, arm.score)?;
                    if !fork.observation(Seat::First).public.terminal
                        && let Some(other) = keeps[1 - turn]
                    {
                        let mut sister_tape = tape;
                        sister_tape.push(turn, arm.action, arm.score);
                        let mut pair = [other; 2];
                        pair[turn] = mover_keep;
                        let row = sister_tape.row(&fork, pair, ply + 1, 1);
                        let label = conditioned.as_ref().context("missing keep-conditioned price")?;
                        sisters.push((row, label[i]));
                    }
                    let mut value = json!({"action":action_id(arm.action),"chosen":arm.action==choice.action,
                    "selection_mp":arm.mean,"selection_worlds":arm.samples,
                    "held_out_mp":fresh.mean,"held_out_worlds":fresh.samples});
                    if let Some(c) = &conditioned {
                        value["keep_mp"] = json!(c[i]);
                        value["keep_worlds"] = json!(SIBLING_KEEP_WORLDS);
                    }
                    values.push(value);
                }
                if sisters.len() == 2 {
                    let mut refs = Vec::new();
                    for (row, mp) in sisters {
                        refs.push(gen0::SiblingArmV1 {
                            row_index: u32::try_from(rows.len())?,
                            root_mp: mp,
                        });
                        rows.push((row, turn));
                    }
                    siblings.push(gen0::SiblingGroupV1 {
                        root_ply: ply,
                        root_seat: turn as u8,
                        common_worlds: SIBLING_KEEP_WORLDS as u32,
                        independent_of_selection: true,
                        arms: refs,
                    });
                }
                Some(json!({"schema":"stage2-root-values-v1","root_seat":turn,
                "permutation_checked":verify,"selection_seed":selection_seed,"held_out_seed":pricing_seed,"arms":values}))
            } else {
                None
            };
            eligible += usize::from(completed);
            labels.push(json!({"ply":ply,"seat":turn,"cap":if use_halving {1024} else {cap},"cap_unit":if use_halving {"branch-leaves"} else {"worlds"},
            "allocator":if use_halving {"halving"} else {"top-two"},"branch_leaves":choice.candidates.iter().map(|c|c.samples).sum::<u64>(),"worlds":choice.rounds,
            "kind":if full {"full"} else {"fast"},"elapsed_us":search_start.elapsed().as_micros() as u64,
            "public_price_worker_us":public_price_us,"keep_price_worker_us":keep_price_us,
            "policy_eligible":completed,"root_values":root_values,"played":action_id(choice.action),"score":choice.score}));
            (choice.action, choice.score)
        };
        let used = action.consumed();
        keeps[turn] = Some(std::array::from_fn(|i| view.rack[i] - used[i]));
        play(k, &mut game, action, score)?;
        crab_arena::stage2_raw::record_refill(&mut refill_counts, &game)?;
        tape.push(turn, action, score);
        events.push(Event::new(action, score));
        let after = game.observation(Seat::First);
        if after.bag_size > 0
            && !after.public.terminal
            && let [Some(a), Some(b)] = keeps
        {
            rows.push((tape.row(&game, [a, b], ply + 1, 0), turn));
        }
    };
    let rows = rows
        .into_iter()
        .map(|(mut row, last)| {
            if row.depth == 1 {
                return row;
            }
            row.reply = events.get(usize::from(row.ply)).copied();
            row.reply2 = events.get(usize::from(row.ply) + 1).copied();
            row.spread = oriented(spread, last);
            row.proof_ply = certificate;
            row
        })
        .collect();
    Ok(Some((
        Deal {
            seed,
            handicap: 0,
            rows,
            proofs,
            explored_turns: 0,
            factual_turns: events.len() as u32,
        },
        gen0::Stage2TargetsV1 {
            refill_counts,
            siblings,
        },
        json!({"seed":seed,"leg":leg,"turns":labels,"allocators":crab_arena::stage2_raw::allocators(full_halving),"late_policy":late_policy(prune_late),
            "sibling_pricing":"opponent-keep"}),
        eligible,
    )))
}

fn action_id(a: Action) -> serde_json::Value {
    match a {
        Action::Pass => json!("pass"),
        Action::Place(p) => json!({"place":p}),
        Action::Exchange(r) => json!({"exchange":r}),
    }
}

fn main() -> Result<()> {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let prune_late = args.last().is_some_and(|s| s == "--prune-late");
    if prune_late { args.pop(); }
    let [
        graph,
        leaves,
        model,
        out,
        generation,
        first,
        games,
        workers,
        batch,
        depth,
        flag,
        seconds,
    ] = args.as_slice()
    else {
        anyhow::bail!(
            "stage2-produce KWG KLV MODEL NEW_DIR GENERATION FIRST_SEED GAMES WORKERS BATCH DEPTH --meter-seconds SECONDS [--prune-late]"
        )
    };
    let generation: u32 = generation.parse()?;
    let first: u64 = first.parse()?;
    let games: usize = games.parse()?;
    let workers: usize = workers.parse()?;
    let batch: usize = batch.parse()?;
    ensure!(
        generation > 0 && (1..=32).contains(&workers) && flag == "--meter-seconds" && games > 0
    );
    first.checked_add(games as u64).context("seed range")?;
    let horizon = match depth.as_str() {
        "2" => Horizon::Two,
        _ => anyhow::bail!("producer requires D2"),
    };
    ensure!(
        factual::digest(Path::new(graph))? == factual::GRAPH
            && factual::digest(Path::new(leaves))? == gen0::KLV_SHA256
    );
    let model_hash = factual::digest(Path::new(model))?;
    let k = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    k.word_map();
    let l = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let binary_hash = factual::digest(&std::env::current_exe()?)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
    let (broker, clients) = Broker::new(workers, batch).map_err(anyhow::Error::msg)?;
    let net = LeafCritic::load(Path::new(model), Precision::F16).map_err(anyhow::Error::msg)?;
    ensure!(net.is_v2());
    let mut device = LeafSlots::new(net, batch).map_err(anyhow::Error::msg)?;
    device.use_fixed_shape();
    device.prime_workspace().map_err(anyhow::Error::msg)?;
    let out = std::path::absolute(out)?;
    fs::create_dir_all(&out)?;
    let dir = out.as_path();
    let receipt = dir.join(format!("receipt-{generation}-{first}-{games}.json"));
    ensure!(!receipt.exists(), "receipt already exists");
    let next = AtomicUsize::new(0);
    let started = Instant::now();
    let seconds: u64 = seconds.parse()?;
    ensure!(seconds > 0);
    let end = started
        .checked_add(Duration::from_secs(seconds))
        .context("meter overflow")?;
    let mut parts = Vec::new();
    let mut worker_seconds = 0.;
    let (mut leaves, mut committed, mut wait_us, mut generation_us) = (0u64, 0u64, 0u64, 0u64);
    let serving = std::thread::scope(|scope| -> Result<_> {
        let mut threads = Vec::new();
        for client in clients {
            let (next, k, l, pool, model_hash, binary_hash) =
                (&next, &k, &l, &pool, &model_hash, &binary_hash);
            threads.push(scope.spawn(move ||->Result<_>{
                let worker_start = Instant::now();
                let timing = cutoff::PipelineTiming::default();
                let mut slots=Slots::with_slots(client,2,true).map_err(anyhow::Error::msg)?;
                slots.paired_stopping=true;
                let mut parts=Vec::new();
                while Instant::now()<end {
                    let i=next.fetch_add(1,Ordering::Relaxed);
                    if i>=games {break}
                    let seed=first+i as u64;
                    let played = game(k,l,&mut slots,pool,seed,0,prune_late,horizon,batch,end,&timing)
                        .map_err(|error| anyhow::anyhow!("stage2-game-failure {}", json!({"seed":seed,"reason":format!("{error:#}")})))?;
                    let Some((deal,targets,policy,n)) = played else {break};
                    crab_arena::stage2_raw::publish_with_turns(dir,generation,&deal,&targets,model_hash,binary_hash,seed,Some(&policy))?;
                    parts.push(json!({"first":seed,"games":1,"late_policy":late_policy(prune_late), "eligible":n,"inside_meter":Instant::now()<=end}));
                }
                Ok((parts, worker_start.elapsed(), timing))
            }));
        }
        let serving = broker.serve(&mut device).map_err(anyhow::Error::msg)?;
        for t in threads {
            let (games, elapsed, timing) = t.join().map_err(|_| anyhow::anyhow!("worker panicked"))??;
            parts.extend(games);
            worker_seconds += elapsed.as_secs_f64();
            leaves += timing.submitted_neural.into_inner();
            committed += timing.committed_neural.into_inner();
            wait_us += timing.receiver_wait_us.into_inner();
            generation_us += timing.generation_us.into_inner();
        }
        Ok(serving)
    })?;
    parts.sort_by_key(|s| s["first"].as_u64());
    let elapsed = started
        .elapsed()
        .as_secs_f64()
        .min(end.duration_since(started).as_secs_f64());
    let completed = parts.iter().filter(|s| s["inside_meter"] == true).count();
    let eligible: u64 = parts
        .iter()
        .filter(|s| s["inside_meter"] == true)
        .filter_map(|s| s["eligible"].as_u64())
        .sum();
    fs::write(
        receipt,
        serde_json::to_vec_pretty(&json!({"schema":"stage2-factual-v1",
        "generation":generation,"checkpoint":model_hash,"shards":parts,"workers":workers,"batch":batch,"depth":depth,
        "leaf_serving":{"broker":serving,"worker_seconds":worker_seconds,"submitted_leaves":leaves,
            "committed_leaves":committed,"submitted_leaves_per_worker_second":leaves as f64 / worker_seconds,
            "worker_broker_wait_us":wait_us,"worker_generation_wall_us":generation_us},
        "played_empty_rows":true,
        "sibling_keep_worlds":SIBLING_KEEP_WORLDS,"separated_siblings":!full_halving()?,
        "allocators":crab_arena::stage2_raw::allocators(full_halving()?),
        "elapsed_seconds":elapsed,"games_per_hour":3600.*completed as f64/elapsed,"eligible_per_hour":3600.*eligible as f64/elapsed}))?,
    )?;

    Ok(())
}

#[cfg(test)]
mod shape_ranking {
    use super::*;
    use greedy::Scorer;

    struct Device<'a> {
        model: &'a LeafCritic,
        shape: usize,
        pending: [Vec<f32>; 2],
    }

    impl Scorer<LeafCriticInput> for Device<'_> {
        fn submit(&mut self, slot: usize, rows: &[LeafCriticInput]) -> Result<(), String> {
            for part in rows.chunks(self.shape) {
                let mut padded = part.to_vec();
                padded.resize(self.shape, part[0].clone());
                let scores = self.model.predict(&padded)?;
                self.pending[slot].extend(scores.into_iter().take(part.len()).map(|r| r.mp));
            }
            Ok(())
        }
        fn ready(&mut self, _: usize) -> Result<bool, String> { Ok(true) }
        fn collect(&mut self, slot: usize, out: &mut Vec<f32>) -> Result<(), String> {
            out.append(&mut self.pending[slot]);
            Ok(())
        }
    }

    #[test]
    #[ignore="requires the warm FP16 checkpoint and GPU"]
    fn close_siblings_at_two_shapes() -> Result<()> {
        let path=|key|std::env::var(key).map(std::path::PathBuf::from);
        let k=Kwg::from_bytes(&fs::read(path("CRAB_PARITY_KWG")?)?).map_err(anyhow::Error::msg)?;
        let l=Klv::from_bytes(&fs::read(path("CRAB_PARITY_KLV")?)?).map_err(anyhow::Error::msg)?;
        let model=LeafCritic::load(&path("CRAB_SPATIAL_LEAF_MODEL")?,Precision::F16).map_err(anyhow::Error::msg)?;
        let pool=rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let mut close=0;
        let mut reverse=0;
        let mut ties=0;
        let mut top_changes=0;
        let mut peak_delta=0.0_f64;
        for seed in 180_001..180_049 {
            let game=Referee::new(seed);
            let v=View::of(&game.observation(Seat::First));
            let mut field=cutoff::deep_candidates(&k,&l,&v);
            field.truncate(12);
            let run=|shape|->Result<_>{
                let device=Device{model:&model,shape,pending:Default::default()};
                let mut slots=Slots::with_slots(device,2,false).map_err(anyhow::Error::msg)?;
                slots.paired_stopping=true;
                let (choice,r)=greedy::search_top_two(&k,&l,&v,field.clone(),seed,
                    Instant::now()+Duration::from_secs(60),8,&pool,Horizon::Two,128,
                    greedy::Valuation::ModelWithEmptyLeaves,&mut slots,&cutoff::PipelineTiming::default(),
                    top_two::Options::for_device(8,128),LeafCriticInput::from_leaf).map_err(anyhow::Error::msg)?;
                ensure!(r.full_deals==8 && choice.candidates.iter().all(|c|c.samples==8));
                Ok(choice)
            };
            let a=run(32)?;
            let b=run(128)?;
            top_changes+=usize::from(a.action!=b.action);
            let means:Vec<_>=a.candidates.iter().map(|c| {
                let other=b.candidates.iter().find(|arm|arm.action==c.action).unwrap();
                (c.mean,other.mean)
            }).collect();
            for (i,&(x,y)) in means.iter().enumerate() {
                peak_delta=peak_delta.max((x-y).abs());
                for &(u,v) in &means[..i] {
                    if x!=u && (x-u).abs()<=0.005 {
                        close+=1;
                        reverse+=usize::from((x-u)*(y-v)<0.);
                        ties+=usize::from(y==v);
                    }
                }
            }
        }
        eprintln!("D2 roots=48 close_pairs={close} reversals={reverse} new_ties={ties} top_changes={top_changes} max_arm_mp_delta={peak_delta}");
        Ok(())
    }
}
