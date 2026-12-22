//! Measurement: rows at the positions play asks the net about. From a root
//! of a published game, take a candidate uniformly from the full field, deal
//! a world as the search does, play the candidate and the static-greedy
//! reply, then continue that physical world with the self-play search policy
//! to a settlement. The leaf row and its outcome go to a JSONL file.
use anyhow::{Context, Result, ensure};
use crab_arena::{
    factual,
    gen0::{self, Event},
    stage2_broker::{Broker, Client},
    stage2_tape::{self, Tape, late_choice, oriented, play, proof, seat},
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
        searched_settlement::Deals,
    },
    referee::{self, PublicMove, Referee},
};
use crab_inference::spatial::{
    Precision,
    leaf::{LeafCritic, LeafCriticInput, LeafSlots},
};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde_json::json;
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};

fn public_action(a: Action) -> Result<PublicMove> {
    Ok(match referee::Action::try_from(a).map_err(anyhow::Error::msg)? {
        referee::Action::Place(p) => PublicMove::Place(p),
        referee::Action::Exchange(r) => PublicMove::Exchange(r.iter().sum()),
        referee::Action::Pass => PublicMove::Pass,
    })
}

/// The producer's move at one position: fixed-node solver at bags zero and
/// one, native D6 at bags 2-7, D2 Top-Two on twelve candidates above, with
/// the full cap on one turn in eight.
fn selfplay_move(
    k: &Kwg,
    l: &Klv,
    game: &Referee,
    tape: &Tape,
    table: &v2::Table,
    slots: &mut Slots<Client<LeafCriticInput>>,
    pool: &rayon::ThreadPool,
    rng: &mut StdRng,
    timing: &cutoff::PipelineTiming,
) -> Result<(Action, i32)> {
    let obs = game.observation(Seat::First);
    let turn = obs.public.turn;
    let view = View::of(&game.observation(seat(turn)));
    let until = Instant::now() + Duration::from_secs(86400);
    if let Some(choice) = late_choice(k, l, table, &view, obs.bag_size) {
        return Ok(choice);
    }
    if obs.bag_size < 8 {
        let c = cutoff::search_deep(k, l, &view, rng.r#gen(), until, 1024, pool);
        return Ok((c.action, c.score));
    }
    let cap = if rng.gen_ratio(1, 8) { 472 } else { 24 };
    let mut candidates = cutoff::deep_candidates(k, l, &view);
    candidates.truncate(12);
    slots.root_exchanges = [tape.exchanges[turn], tape.exchanges[1 - turn]];
    let (choice, _) = greedy::search_top_two(
        k,
        l,
        &view,
        candidates,
        rng.r#gen(),
        until,
        cap,
        pool,
        Horizon::Two,
        128,
        greedy::Valuation::ModelWithEmptyLeaves,
        slots,
        timing,
        top_two::Options::for_device(cap, 128),
        LeafCriticInput::from_leaf,
    )
    .map_err(anyhow::Error::msg)?;
    Ok((choice.action, choice.score))
}

fn forks(
    dir: &Path,
    per_game: usize,
    k: &Kwg,
    l: &Klv,
    slots: &mut Slots<Client<LeafCriticInput>>,
    pool: &rayon::ThreadPool,
) -> Result<Vec<String>> {
    let g = match stage2_tape::replay(dir, k, l) {
        Ok(g) => g,
        Err(e) if format!("{e:#}").contains("late exchange") => return Ok(Vec::new()),
        Err(e) => return Err(e.context(format!("{}", dir.display()))),
    };
    let mut rng = StdRng::seed_from_u64(g.deal.seed ^ 0x666f_726b);
    let mut roots: Vec<_> = (0..g.steps.len())
        .filter(|&p| g.steps[p].before.observation(Seat::First).bag_size >= 8)
        .collect();
    roots.shuffle(&mut rng);
    let timing = cutoff::PipelineTiming::default();
    let mut lines = Vec::new();
    for &ply in roots.iter().take(per_game) {
        let step = &g.steps[ply];
        let root = ply % 2;
        let view = View::of(&step.before.observation(seat(root)));
        let field = cutoff::deep_candidates(k, l, &view);
        let rank = rng.gen_range(0..field.len());
        let candidate = &field[rank];
        let deals = Deals::new(k, &view);
        let sampled = deals.sample(rng.r#gen());
        let mut prefix = deals.fork(&sampled).play(candidate).searched_prefix(1);
        // The sampled world seats the root player first.
        let mut tape = step.tape;
        tape.exchanges = [tape.exchanges[root], tape.exchanges[1 - root]];
        tape.push(0, candidate.action, candidate.score);
        let mut history = vec![(public_action(candidate.action)?, candidate.score)];
        let Some(reply) = prefix.advance_greedy_through_empty(l) else { continue };
        tape.push(1, reply.0, reply.1);
        history.push((public_action(reply.0)?, reply.1));
        if prefix.is_terminal() {
            continue;
        }
        let (mut game, keeps) = prefix.cutoff_referee(history);
        let empty = game.observation(Seat::First).bag_size == 0;
        let mut row = if empty {
            tape.empty_row(&game, ply as u16 + 2)
        } else {
            tape.row(&game, keeps, ply as u16 + 2, 2)
        };
        row.depth = 2;
        let last = 1 - game.observation(Seat::First).public.turn;
        let table = v2::Table::new(1 << 15);
        let mut proofs = [0; 3];
        let mut plies = 0;
        let (spread, proved) = loop {
            let p = game.observation(Seat::First).public;
            if p.terminal {
                break (p.scores[0] - p.scores[1], false);
            }
            if let Some(value) = proof(k, &table, &game, &mut proofs)? {
                break (value, plies == 0);
            }
            let turn = p.turn;
            let (a, score) = selfplay_move(k, l, &game, &tape, &table, slots, pool, &mut rng, &timing)?;
            if plies == 0 {
                row.reply = Some(Event::new(a, score));
            }
            play(k, &mut game, a, score)?;
            tape.push(turn, a, score);
            plies += 1;
        };
        row.spread = oriented(spread, last);
        lines.push(serde_json::to_string(&json!({"seed":g.deal.seed,"split":gen0::split(g.deal.seed),
            "root_ply":ply,"rank":rank,"field":field.len(),
            "root_bag":step.before.observation(Seat::First).bag_size,
            "proved_at_leaf":proved,"continuation_plies":plies,"row":row}))?);
    }
    Ok(lines)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [graph, leaves, model, raw, first, games, per_game, workers, out] = args.as_slice() else {
        anyhow::bail!("target-forks KWG KLV MODEL RAW_GENERATION_DIR FIRST_INDEX GAMES FORKS_PER_GAME WORKERS OUT.jsonl")
    };
    let (first, games, per_game, workers): (usize, usize, usize, usize) =
        (first.parse()?, games.parse()?, per_game.parse()?, workers.parse()?);
    ensure!(
        factual::digest(Path::new(graph))? == factual::GRAPH
            && factual::digest(Path::new(leaves))? == gen0::KLV_SHA256
    );
    let k = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    k.word_map();
    let l = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let mut dirs: Vec<PathBuf> = fs::read_dir(raw)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.join("manifest.json").is_file())
        .collect();
    dirs.sort();
    let dirs: Vec<_> = dirs.into_iter().skip(first).take(games).collect();
    ensure!(!dirs.is_empty(), "no games in range");
    let pool = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
    let (broker, clients) = Broker::new(workers, 128).map_err(anyhow::Error::msg)?;
    let net = LeafCritic::load(Path::new(model), Precision::F16).map_err(anyhow::Error::msg)?;
    ensure!(net.is_v2());
    let mut device = LeafSlots::new(net, 128).map_err(anyhow::Error::msg)?;
    device.use_fixed_shape();
    device.prime_workspace().map_err(anyhow::Error::msg)?;
    let next = AtomicUsize::new(0);
    let mut lines = Vec::new();
    let started = Instant::now();
    std::thread::scope(|scope| -> Result<()> {
        let mut threads = Vec::new();
        for client in clients {
            let (next, k, l, pool, dirs) = (&next, &k, &l, &pool, &dirs);
            threads.push(scope.spawn(move || -> Result<Vec<String>> {
                let mut slots = Slots::with_slots(client, 2, true).map_err(anyhow::Error::msg)?;
                slots.paired_stopping = true;
                let mut lines = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(dir) = dirs.get(i) else { break };
                    lines.extend(forks(dir, per_game, k, l, &mut slots, pool)?);
                }
                Ok(lines)
            }));
        }
        broker.serve(&mut device).map_err(anyhow::Error::msg)?;
        for t in threads {
            lines.extend(t.join().map_err(|_| anyhow::anyhow!("worker panicked"))??);
        }
        Ok(())
    })?;
    lines.sort();
    let mut f = fs::File::create(out)?;
    for line in &lines {
        writeln!(f, "{line}")?;
    }
    println!(
        "{}",
        json!({"games":dirs.len(),"forks":lines.len(),"seconds":started.elapsed().as_secs_f64()})
    );
    Ok(())
}
