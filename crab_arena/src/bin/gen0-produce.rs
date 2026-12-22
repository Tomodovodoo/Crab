use anyhow::{Context, Result, ensure};
use crab_arena::{
    factual,
    gen0::{self, Corpus, Deal, Event, ProducerOptions as Options, Row, Shard},
};
use crab_core::{
    Rack, Seat,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{
        Candidate, View, cutoff::joint::JointLeaf, endgame::v2, searched_settlement::Deals,
        shortlist,
    },
    referee::{self, PublicMove, Referee},
};
use rand::{
    Rng, SeedableRng,
    distributions::{Distribution, WeightedIndex},
    rngs::StdRng,
};
use rayon::prelude::*;
use serde_json::json;
use std::sync::atomic::{AtomicU64, Ordering};
static PROOF_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
    time::{Duration, Instant},
};

fn seat(s: usize) -> Seat {
    if s == 0 { Seat::First } else { Seat::Second }
}

#[derive(Clone, Copy, Default)]
struct Tape {
    last: [Option<Event>; 2],
    exchanges: [u16; 2],
}

impl Tape {
    fn push(&mut self, mover: usize, a: Action, score: i32) {
        self.last = [self.last[1], Some(Event::new(a, score))];
        self.exchanges[mover] += u16::from(matches!(a, Action::Exchange(_)));
    }

    fn row(&self, game: &Referee, keeps: [Rack; 2], ply: u16, depth: u8) -> Row {
        let obs = game.observation(Seat::First);
        let p = obs.public;
        let order = [1 - p.turn, p.turn];
        let kept = order.map(|s| keeps[s]);
        let scores = order.map(|s| p.scores[s]);
        let joint = JointLeaf::pack(
            referee::scalar_board(&p.board),
            kept.map(Some),
            1,
            scores,
            p.scoreless,
            obs.bag_size,
            0.,
        );
        Row {
            ply,
            depth,
            board: joint.board,
            kept,
            unassigned: joint.unseen,
            scores,
            bag: joint.bag,
            scoreless: p.scoreless,
            history: self.last,
            exchanges: order.map(|s| self.exchanges[s]),
            reply: None,
            reply2: None,
            spread: 0,
            proof_ply: None,
        }
    }
}

fn policy(k: &Kwg, l: &Klv, v: &View, bag: usize, rng: &mut StdRng) -> Result<(Candidate, bool)> {
    let explore = bag > 0 && rng.gen_bool(0.20);
    let mut field = shortlist(k, l, v, if explore { 64 } else { 1 });
    let i = if explore {
        let top = field[0].prior;
        let weights = field.iter().map(|m| (f64::from(m.prior - top) / 8.).exp());
        WeightedIndex::new(weights)?.sample(rng)
    } else {
        0
    };
    Ok((field.swap_remove(i), explore))
}

fn play(k: &Kwg, game: &mut Referee, a: Action, score: i32) -> Result<()> {
    let a = referee::Action::try_from(a).map_err(anyhow::Error::msg)?;
    ensure!(
        game.play(a, |w| k.contains_word(w))
            .map_err(anyhow::Error::msg)?
            == score,
        "referee score disagrees with generator"
    );
    Ok(())
}

/// Return an absolute seat-zero spread only after the referee settles the PV.
fn proof(k: &Kwg, table: &v2::Table, game: &Referee, counts: &mut [u32; 3]) -> Result<Option<i32>> {
    let mover = game.observation(Seat::First).public.turn;
    let obs = game.observation(seat(mover));
    if obs.bag_size != 0 || obs.public.terminal {
        return Ok(None);
    }
    let deadline = Instant::now() + Duration::from_millis(150);
    let sol = v2::solve_training_in(table, k, &View::of(&obs), deadline);
    if let Some(value) = sol
        .spread
        .filter(|_| sol.pv_complete && Instant::now() < deadline)
    {
        let mut replay = game.clone();
        for (a, score) in sol.pv {
            play(k, &mut replay, a, score)?;
        }
        let p = replay.observation(Seat::First).public;
        ensure!(
            p.terminal && p.scores[mover] - p.scores[1 - mover] == value,
            "invalid v2 PV"
        );
        if Instant::now() < deadline {
            counts[0] += 1;
            return Ok(Some(p.scores[0] - p.scores[1]));
        }
    }
    if Instant::now() >= deadline {
        PROOF_TIMEOUTS.fetch_add(1, Ordering::Relaxed);
    }
    counts[if sol.wdl.is_some() { 1 } else { 2 }] += 1;
    Ok(None)
}

fn oriented(spread: i32, last: usize) -> i32 {
    if last == 0 { spread } else { -spread }
}

fn public_action(a: Action) -> Result<PublicMove> {
    Ok(
        match referee::Action::try_from(a).map_err(anyhow::Error::msg)? {
            referee::Action::Place(p) => PublicMove::Place(p),
            referee::Action::Exchange(r) => PublicMove::Exchange(r.iter().sum()),
            referee::Action::Pass => PublicMove::Pass,
        },
    )
}

fn racks(game: &Referee) -> [Rack; 2] {
    [Seat::First, Seat::Second].map(|s| game.observation(s).own.rack)
}

type Quotas = [[u8; 3]; 4];

#[allow(clippy::too_many_arguments)]
fn sample_cutoff(
    k: &Kwg,
    l: &Klv,
    table: &v2::Table,
    view: &View,
    root: usize,
    ply: u16,
    mut tape: Tape,
    depth: u8,
    rng: &mut StdRng,
    quota: &mut Quotas,
    proofs: &mut [u32; 3],
    options: Options,
) -> Result<Option<Row>> {
    let deals = Deals::new(k, view);
    let sampled = deals.sample(rng.r#gen());
    let field = crab_core::player::cutoff::deep_candidates(k, l, view);
    let width = options.cutoff_top.unwrap_or(field.len()).min(field.len());
    let candidate = &field[rng.gen_range(0..width)];
    let mut prefix = deals.fork(&sampled).play(candidate).searched_prefix(1);
    tape.exchanges = [tape.exchanges[root], tape.exchanges[1 - root]];
    let mut history = vec![];
    let mut event = (candidate.action, candidate.score);
    for i in 0..depth {
        if i > 0 {
            let action = if options.empty {
                prefix.advance_greedy_through_empty(l)
            } else {
                prefix.advance_greedy(l)
            };
            let Some(a) = action else {
                return Ok(None);
            };
            event = a;
        }
        tape.push(usize::from(i % 2), event.0, event.1);
        history.push((public_action(event.0)?, event.1));
    }
    if prefix.is_terminal() || (prefix.bag_tiles() == 0 && !options.empty) {
        return Ok(None);
    }
    let (mut game, keeps) = prefix.cutoff_referee(history);
    let empty = game.observation(Seat::First).bag_size == 0;
    let mut row = tape.row(
        &game,
        if empty { racks(&game) } else { keeps },
        ply + u16::from(depth),
        depth,
    );
    let b = match row.bag {
        0..=7 => 0,
        8..=14 => 1,
        15..=30 => 2,
        _ => 3,
    };
    let m = match row.scores[0] - row.scores[1] {
        ..=-41 => 0,
        -40..=40 => 1,
        _ => 2,
    };
    if quota[b][m] >= 32 {
        return Ok(None);
    }

    let last = 1 - game.observation(Seat::First).public.turn;
    let mut at = row.ply;
    loop {
        let p = game.observation(Seat::First).public;
        if p.terminal {
            row.spread = oriented(p.scores[0] - p.scores[1], last);
            break;
        }
        if let Some(s) = proof(k, table, &game, proofs)? {
            row.spread = oriented(s, last);
            row.proof_ply = Some(at);
            break;
        }
        if empty {
            return Ok(None);
        } // Only an exact proof of this very state qualifies.
        let v = View::of(&game.observation(seat(p.turn)));
        let c = crab_core::player::static_choice(k, l, &v);
        if at == row.ply {
            row.reply = Some(Event::new(c.action, c.score));
        }
        if options.reply2 && at == row.ply + 1 {
            row.reply2 = Some(Event::new(c.action, c.score));
        }
        play(k, &mut game, c.action, c.score)?;
        at += 1;
    }
    quota[b][m] += 1;
    Ok(Some(row))
}

fn generate(
    k: &Kwg,
    l: &Klv,
    table: &v2::Table,
    seed: u64,
    quota: &mut [Quotas; 3],
    options: Options,
) -> Result<Deal> {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x66ce9fd32103);
    let mut fork_rng = StdRng::seed_from_u64(seed ^ 0x2a11ca7d0146);
    // Sample one root per three-turn block and settle at most four cutoffs.
    // Count only branches with usable labels.
    let fork_plies: [u16; 7] = std::array::from_fn(|i| 3 * i as u16 + fork_rng.gen_range(0..3));
    let mut cutoffs = 0;
    let handicap = if gen0::final_seed().is_none_or(|f| seed < f) && rng.gen_bool(0.15) {
        [-75, -40, 40, 75][rng.gen_range(0..4)]
    } else {
        0i32
    };
    // Explore the prefix through this action, then label the entire greedy suffix.
    let clean_opening = options.clean_opening_percent > 0
        && StdRng::seed_from_u64(seed ^ 0xb591).gen_range(0u8..100) < options.clean_opening_percent;
    let root_ply = if clean_opening {
        0
    } else {
        StdRng::seed_from_u64(seed ^ 0x72e7a).gen_range(0u16..=8)
    };
    let mut game = Referee::with_opening_scores(seed, [handicap.max(0), (-handicap).max(0)]);
    let mut d = Deal {
        seed,
        handicap,
        rows: vec![],
        proofs: [0; 3],
        explored_turns: 0,
        factual_turns: 0,
    };
    let mut keeps = [None; 2];
    let mut events = vec![];
    let mut pending = vec![];
    let mut tape = Tape::default();
    loop {
        let obs = game.observation(Seat::First);
        let ply = u16::try_from(events.len())?;
        let turn = obs.public.turn;
        let exact = proof(k, table, &game, &mut d.proofs)?;
        if options.empty
            && ply > 0
            && let Some(s) = exact
        {
            let mut row = tape.row(&game, racks(&game), ply, 0);
            row.proof_ply = Some(ply);
            row.spread = oriented(s, 1 - turn);
            d.rows.push(row);
        }
        if let Some(value) = exact.or_else(|| {
            obs.public
                .terminal
                .then(|| obs.public.scores[0] - obs.public.scores[1])
        }) {
            for (idx, last) in pending.drain(..) {
                let row: &mut Row = &mut d.rows[idx];
                row.spread = oriented(value, last);
                row.proof_ply = exact.map(|_| ply);
            }
        }
        // A replayed proof settles pending value labels. Only witnessed moves supply replies.
        if exact.is_some() || obs.public.terminal {
            break;
        }
        let v = View::of(&game.observation(seat(turn)));
        if cutoffs < 4 && fork_plies.contains(&ply) && obs.bag_size > 7 {
            let idx = fork_rng.gen_range(0..if options.include_d2 { 3 } else { 2 });
            if let Some(row) = sample_cutoff(
                k,
                l,
                table,
                &v,
                turn,
                ply,
                tape,
                [4, 6, 2][idx],
                &mut fork_rng,
                &mut quota[idx],
                &mut d.proofs,
                options,
            )? {
                d.rows.push(row);
                cutoffs += 1;
            }
        }
        let (action, score, explored) = if options.clean && (clean_opening || ply > root_ply) {
            let choice = crab_core::player::static_choice(k, l, &v);
            (choice.action, choice.score, false)
        } else {
            let (candidate, explored) = policy(k, l, &v, obs.bag_size, &mut rng)?;
            (candidate.action, candidate.score, explored)
        };
        d.explored_turns += u32::from(explored);
        d.factual_turns += 1;
        let used = action.consumed();
        keeps[turn] = Some(std::array::from_fn(|i| v.rack[i] - used[i]));
        play(k, &mut game, action, score)?;
        tape.push(turn, action, score);
        events.push(Event::new(action, score));
        let after = game.observation(Seat::First);
        if !after.public.terminal
            && (!options.clean || ply >= root_ply)
            && after.bag_size > 0
            && let [Some(a), Some(b)] = keeps
        {
            pending.push((d.rows.len(), turn));
            d.rows.push(tape.row(&game, [a, b], ply + 1, 0));
        }
    }
    for row in d.rows.iter_mut().filter(|r| r.depth == 0) {
        row.reply = events.get(usize::from(row.ply)).copied();
        if options.reply2 {
            row.reply2 = events.get(usize::from(row.ply) + 1).copied();
        }
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Audit the registered NWL23 pricing corpus without playing additional games.
    #[test]
    #[ignore = "requires GEN0_PRICE_DIR from Stage 1A"]
    fn proved_factual_rows_have_a_played_reply_before_the_proof() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("GEN0_PRICE_DIR")?);
        let corpus: Corpus = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        ensure!(corpus.first == gen0::PRICE_SEED && corpus.games == 1024);
        let mut verified = 0;
        for shard in corpus.shards {
            for d in shard.read(&dir)? {
                for row in d.rows.iter().filter(|r| r.depth == 0) {
                    ensure!(
                        u32::from(row.ply) < d.factual_turns && row.reply.is_some(),
                        "missing subsequent played event at {}:{}",
                        d.seed,
                        row.ply
                    );
                    if let Some(ply) = row.proof_ply {
                        ensure!(u32::from(ply) == d.factual_turns && row.ply < ply);
                        verified += 1;
                    }
                }
            }
        }
        ensure!(
            verified > 0,
            "no verified factual proof in the pricing corpus"
        );
        Ok(())
    }
}

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        a.len() >= 5,
        "gen0-produce KWG KLV NEW_DIRECTORY --price-games 1024 | --games 200000..250000 | --games 500000"
    );
    let mut options = Options::default();
    let mut flags = a[5..].iter();
    while let Some(flag) = flags.next() {
        match flag.as_str() {
            "--clean-settlement" => options.clean = true,
            "--exact-empty" => options.empty = true,
            "--include-d2" => options.include_d2 = true,
            "--cutoff-top" => {
                let width = flags
                    .next()
                    .context("--cutoff-top requires 1..64")?
                    .parse()?;
                ensure!((1..=64).contains(&width), "invalid static candidate width");
                options.cutoff_top = Some(width);
            }
            "--clean-opening-percent" => {
                options.clean_opening_percent = flags
                    .next()
                    .context("missing clean opening percentage")?
                    .parse()?;
                ensure!(options.clean_opening_percent <= 100, "invalid percentage");
            }
            "--reply2" => options.reply2 = true,
            _ => anyhow::bail!("unknown option {flag}"),
        }
    }
    let games: usize = a[4].parse()?;
    let first = match (a[3].as_str(), games) {
        ("--final-deals", gen0::FINAL_DEALS) => gen0::require_final_seed()?,
        ("--price-games", 1024 | 3072) => gen0::PRICE_SEED,
        ("--games", gen0::STAGE15_GAMES) => {
            ensure!(
                options.cutoff_top.is_none_or(|n| n == 16),
                "500k preset uses top 16"
            );
            options.clean = true;
            options.empty = true;
            options.reply2 = true;
            options.include_d2 = true;
            options.cutoff_top = Some(16);
            gen0::STAGE15_SEED
        }
        ("--games", 200_000..=250_000) => gen0::TRAIN_SEED,
        _ => anyhow::bail!("unregistered game count"),
    };
    ensure!(
        options.clean || options.clean_opening_percent == 0,
        "clean opening strata require --clean-settlement"
    );
    ensure!(
        Some(first) != gen0::final_seed() || options.clean,
        "final grading requires clean settlement"
    );
    ensure!(
        Some(first) != gen0::final_seed()
            || (!options.include_d2
                && options.cutoff_top.is_none()
                && options.clean_opening_percent == 0),
        "sampling overrides are unavailable for the frozen final panel"
    );
    gen0::pin_workstation()?;
    let started = Instant::now();
    let out = std::path::absolute(&a[2])?;
    ensure!(!out.exists(), "output already exists");
    let stage = tempfile::tempdir_in(out.parent().context("output parent")?)?;
    let kwg = factual::digest(Path::new(&a[0]))?;
    ensure!(kwg == factual::GRAPH, "expected NWL23 graph");
    let klv = factual::digest(Path::new(&a[1]))?;
    ensure!(klv == gen0::KLV_SHA256, "expected the pinned NWL23 KLV2");
    let k = Kwg::from_bytes(&fs::read(&a[0])?).map_err(anyhow::Error::msg)?;
    k.word_map();
    let l = Klv::from_bytes(&fs::read(&a[1])?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
    let result: Vec<_> = pool.install(|| {
        (0..games.div_ceil(64))
            .into_par_iter()
            .map(|i| -> Result<_> {
                let start = first + (64 * i) as u64;
                let n = 64.min(games - 64 * i);
                let path = stage.path().join(Shard::name(start));
                let mut out = BufWriter::new(fs::File::create_new(&path)?);
                let mut rows = [0; 3];
                let mut counts = [0u64; 11];
                let mut strata = [[[0; 3]; 4]; 3];
                let table = v2::Table::new(1 << 15);
                for seed in start..start + n as u64 {
                    let d = generate(&k, &l, &table, seed, &mut strata, options)?;
                    rows[gen0::split(seed)] += d.rows.len();
                    for j in 0..3 {
                        counts[j] += u64::from(d.proofs[j]);
                    }
                    counts[3] += d.rows.iter().filter(|r| r.proof_ply.is_some()).count() as u64;
                    counts[4] += u64::from(d.explored_turns);
                    counts[5] += u64::from(d.factual_turns);
                    counts[6] += u64::from(d.handicap != 0);
                    if gen0::split(seed) == 0 {
                        counts[7] += d.rows.iter().filter(|r| r.depth != 0).count() as u64;
                    }
                    counts[8] += d
                        .rows
                        .iter()
                        .filter(|r| r.bag == 0 && r.proof_ply == Some(r.ply))
                        .count() as u64;
                    counts[9] += d.rows.iter().filter(|r| r.reply2.is_some()).count() as u64;
                    counts[10] += d.rows.iter().filter(|r| r.reply.is_some()).count() as u64;
                    gen0::write_game(&mut out, &d, options.reply2)?;
                }
                out.flush()?;
                out.get_ref().sync_all()?;
                Ok((
                    Shard {
                        second_events: options.reply2,
                        stage2_targets_v1: false,
                        first: start,
                        games: n,
                        rows,
                        sha256: factual::digest(&path)?,
                    },
                    counts,
                    strata,
                ))
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let mut counts = [0u64; 11];
    let mut strata = [[[0u64; 3]; 4]; 3];
    let mut shards = vec![];
    for (s, c, q) in result {
        for (a, b) in counts.iter_mut().zip(c) {
            *a += b;
        }
        for d in 0..strata.len() {
            for b in 0..4 {
                for m in 0..3 {
                    strata[d][b][m] += u64::from(q[d][b][m]);
                }
            }
        }
        shards.push(s);
    }
    let rows = std::array::from_fn::<_, 3, _>(|i| shards.iter().map(|s| s.rows[i]).sum::<usize>());
    let c = Corpus {
        options,
        schema: if options.clean
            || options.empty
            || options.reply2
            || options.include_d2
            || options.cutoff_top.is_some()
            || Some(first) == gen0::final_seed()
        {
            gen0::SCHEMA_V2
        } else {
            gen0::SCHEMA
        }
        .into(),
        first,
        games,
        kwg,
        klv,
        producer: factual::digest(&std::env::current_exe()?)?,
        shards,
    };
    fs::write(
        stage.path().join("manifest.json"),
        serde_json::to_vec_pretty(&c)?,
    )?;
    let seconds = started.elapsed().as_secs_f64();
    let depths: &[u8] = if options.include_d2 {
        &[4, 6, 2]
    } else {
        &[4, 6]
    };
    let receipt = json!({"options":options,"exact_empty_rows":counts[8],"observed_reply1_rows":counts[10],"observed_reply2_rows":counts[9],"games":games,"workers":12,"elapsed_s":seconds,"games_s":games as f64/seconds,
        "proof_deadline_ms":150,"proof_timeouts":PROOF_TIMEOUTS.load(Ordering::Relaxed),
        "proof_timeout_fraction":PROOF_TIMEOUTS.load(Ordering::Relaxed) as f64 / counts[..3].iter().sum::<u64>().max(1) as f64,
        "manifest_sha256":factual::digest(&stage.path().join("manifest.json"))?,
        "physical_rows_train_dev_test":rows,"train_rows_per_generated_game":rows[0] as f64/games as f64,
        "projected_hours_3m_train_rows":(rows[0]>0).then(||seconds*3e6/rows[0] as f64/3600.),
        "exact_wdl_only_incomplete":&counts[..3],"rows_with_verified_proof":counts[3],
        "exact_proof_row_fraction":counts[3] as f64/rows.iter().sum::<usize>() as f64,
        "explored_turns":counts[4],"factual_turns":counts[5],"handicap_games":counts[6],
        "train_cutoff_rows":counts[7],"train_cutoff_fraction":(rows[0]>0).then(||counts[7] as f64/rows[0] as f64),
        "cutoff_depths":depths,"cutoffs_by_depth_bag_margin":&strata[..depths.len()]});
    fs::write(
        stage.path().join("generation.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    fs::rename(stage.path(), &out)?;
    println!("{receipt}");
    Ok(())
}
