//! Paired native D6 draw couplings on public two-action NWL23 roots.
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{self, Action, Kwg},
    player::{
        Candidate, View,
        cutoff::{self, Evaluation},
    },
};
use serde::Deserialize;
use std::{
    env, fs,
    io::{BufRead, BufReader},
    time::{Duration, Instant},
};

#[derive(Deserialize)]
enum Key {
    #[serde(rename = "p")]
    Place(Vec<u16>),
    #[serde(rename = "e")]
    Exchange(Rack),
}

impl Key {
    fn action(self) -> Action {
        match self {
            Self::Place(tiles) => {
                let mut slots = [0; 7];
                slots[..tiles.len()].copy_from_slice(&tiles);
                Action::Place(slots)
            }
            Self::Exchange(rack) => Action::Exchange(rack),
        }
    }
}

#[derive(Deserialize)]
struct Root {
    board: Vec<u8>,
    rack: Rack,
    unseen: Rack,
    bag: usize,
    scores: [i32; 2],
    scoreless: u8,
}

#[derive(Deserialize)]
struct Row {
    seed: u64,
    root: Root,
    played: Key,
    proposal: Key,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let (args, mode) = match args.split_last() {
        Some((flag, rest)) if flag == "--full-field" || flag == "--halving" => {
            (rest, flag.as_str())
        }
        _ => (args.as_slice(), ""),
    };
    let [kwg, klv, roots, worlds, blocks, threads] = args else {
        return Err(
            "usage: seat_draws KWG KLV ROOTS WORLDS BLOCKS THREADS [--full-field|--halving]".into(),
        );
    };
    let lex = Kwg::from_bytes(&fs::read(kwg)?)?;
    let klv = Klv::from_bytes(&fs::read(klv)?)?;
    let worlds: u64 = worlds.parse()?;
    let blocks: u64 = blocks.parse()?;
    assert!(worlds > 0 && blocks > 0);
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.parse()?)
        .build()?;
    for line in BufReader::new(fs::File::open(roots)?).lines() {
        let row: Row = serde_json::from_str(&line?)?;
        let r = row.root;
        let view = View {
            board: r.board.try_into().expect("225 board cells"),
            rack: r.rack,
            unseen: r.unseen,
            scores: r.scores,
            scoreless: r.scoreless,
            opponent_rack_size: r.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - r.bag,
            last: None,
        };
        if mode == "--halving" {
            assert_eq!(blocks, 1, "halving takes one terminal panel");
            halving(&lex, &klv, &view, r.bag, row.seed, worlds, &workers)?;
            continue;
        }
        if mode == "--full-field" {
            full_field(&lex, &klv, &view, row.seed, worlds, blocks, &workers)?;
            continue;
        }
        let actions = [row.played.action(), row.proposal.action()];
        if actions[0] == actions[1] {
            println!("{} agreement", row.seed);
            continue;
        }
        let moves = movegen::generate(&lex, &view.board, &[view.rack], r.bag);
        let field = actions.map(|action| {
            let m = moves
                .iter()
                .find(|m| m.action == action)
                .expect("legal candidate");
            Candidate {
                action,
                score: m.score,
                samples: 0,
                prior: 0.,
                mean: 0.,
            }
        });
        for block in 0..blocks {
            let seed = row.seed ^ 0xb1d48a096210e6fb ^ block.wrapping_mul(0x9e3779b97f4a7c15);
            let gaps = [
                Evaluation::Native {
                    root_mp: &[None; 2],
                },
                Evaluation::SeatDraws,
            ]
            .map(|eval| {
                let result = cutoff::search_batched(
                    &lex,
                    &klv,
                    &view,
                    field.to_vec(),
                    seed,
                    Instant::now() + Duration::from_secs(86400),
                    worlds,
                    &workers,
                    cutoff::DEEP,
                    eval,
                    |_, _| (),
                    |_, _, _| unreachable!(),
                );
                assert_eq!(result.rounds, worlds);
                let a = &result.candidates[0];
                let b = &result.candidates[1];
                if a.action == actions[1] {
                    a.mean - b.mean
                } else {
                    b.mean - a.mean
                }
            });
            println!("{} {} {} {}", row.seed, block, gaps[0], gaps[1]);
        }
    }
    Ok(())
}

/// Nominate the pair used for the variance estimate on an independent
/// native tape. Each coupling also votes across the entire field.
fn full_field(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    seed: u64,
    worlds: u64,
    blocks: u64,
    workers: &rayon::ThreadPool,
) -> Result<(), Box<dyn std::error::Error>> {
    let field = cutoff::deep_candidates(lex, klv, view);
    let price = |tape, count, seat| price_field(lex, klv, view, &field, tape, count, workers, seat);
    let reference = price(seed ^ 0x575276dd830f9b37, 128, false);
    let mut totals = [vec![0.; field.len()], vec![0.; field.len()]];
    let mut gaps = Vec::new();
    for block in 0..blocks {
        let tape = seed ^ 0x211c26291d2e586d ^ block.wrapping_mul(0x9e3779b97f4a7c15);
        let mut pair = [0.; 2];
        for (seat, sum) in totals.iter_mut().enumerate() {
            let ranked = price(tape, worlds, seat == 1);
            let means: std::collections::BTreeMap<_, _> =
                ranked.into_iter().map(|c| (c.action, c.mean)).collect();
            for (i, c) in field.iter().enumerate() {
                sum[i] += means[&c.action];
            }
            if reference.len() > 1 {
                pair[seat] = means[&reference[0].action] - means[&reference[1].action];
            }
        }
        gaps.push(pair);
    }
    let winners = totals.map(|sums| {
        (0..field.len())
            .max_by(|&a, &b| sums[a].total_cmp(&sums[b]).then(b.cmp(&a)))
            .unwrap()
    });
    let terminal = settle_winners(
        lex,
        klv,
        view,
        &field,
        winners,
        seed ^ 0x4ab4e4aeab70ec31,
        32,
    )?;
    println!(
        "{}",
        serde_json::json!({"seed":seed, "field":field.len(), "winners":winners,
        "pair":reference.iter().take(2).map(|c|format!("{:?}",c.action)).collect::<Vec<_>>(),
        "gaps":gaps, "terminal":terminal})
    );
    Ok(())
}

fn price_field(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    field: &[Candidate],
    tape: u64,
    count: u64,
    workers: &rayon::ThreadPool,
    seat: bool,
) -> Vec<Candidate> {
    let priors = vec![None; field.len()];
    let eval = if seat {
        Evaluation::SeatDraws
    } else {
        Evaluation::Native { root_mp: &priors }
    };
    let run = cutoff::search_batched(
        lex,
        klv,
        view,
        field.to_vec(),
        tape,
        Instant::now() + Duration::from_secs(86400),
        count,
        workers,
        cutoff::DEEP,
        eval,
        |_, _| (),
        |_, _, _| unreachable!(),
    );
    assert_eq!(run.rounds, count);
    run.candidates
}

/// Fixed candidate-world budgets from the median recorded 12 s native turns.
/// Both arms get the same number of observations at each stage.
fn halving(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    bag: usize,
    seed: u64,
    worlds: u64,
    workers: &rayon::ThreadPool,
) -> Result<(), Box<dyn std::error::Error>> {
    let budget = match bag {
        8..=14 => 51056,
        15..=30 => 40984,
        31..=86 => 39147,
        _ => unreachable!(),
    };
    let field = cutoff::deep_candidates(lex, klv, view);
    let mut schedule = Vec::new();
    let mut left = budget;
    let mut width = field.len();
    while width > 1 {
        let stages_left = width.next_power_of_two().ilog2() as u64;
        let count = left / stages_left / width as u64;
        schedule.push((width, count));
        left -= count * width as u64;
        width = width.div_ceil(2);
    }
    let winners = [false, true].map(|seat| {
        let mut active: Vec<usize> = (0..field.len()).collect();
        let mut sums = vec![0.; field.len()];
        for (stage, &(width, count)) in schedule.iter().enumerate() {
            assert_eq!(width, active.len());
            let tape = seed ^ 0x2d683aabac786d33 ^ (stage as u64).wrapping_mul(0x9e3779b97f4a7c15);
            let rows: Vec<_> = active.iter().map(|&i| field[i].clone()).collect();
            let fresh: std::collections::BTreeMap<_, _> =
                price_field(lex, klv, view, &rows, tape, count, workers, seat)
                    .into_iter()
                    .map(|r| (r.action, r.mean))
                    .collect();
            for &i in &active {
                sums[i] += count as f64 * fresh[&field[i].action];
            }
            active.sort_by(|&a, &b| sums[b].total_cmp(&sums[a]).then(a.cmp(&b)));
            active.truncate(width.div_ceil(2));
        }
        active[0]
    });
    let terminal = settle_winners(
        lex,
        klv,
        view,
        &field,
        winners,
        seed ^ 0x011da857d2244a37,
        worlds,
    )?;
    println!(
        "{}",
        serde_json::json!({"seed":seed,"field":field.len(),"budget":budget,
        "work":budget-left,"stages":schedule,"winners":winners,"terminal":terminal})
    );
    Ok(())
}

fn settle_winners(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    field: &[Candidate],
    winners: [usize; 2],
    seed: u64,
    worlds: u64,
) -> Result<Vec<Vec<(i32, Option<bool>)>>, &'static str> {
    use crab_core::player::searched_settlement::{Deals, Policy};
    let mut terminal = Vec::new();
    if winners[0] != winners[1] {
        let deals = Deals::new(lex, view);
        for world in 0..worlds {
            let physical = deals.sample(seed ^ world.wrapping_mul(0x9e3779b97f4a7c15));
            let fork = deals.fork(&physical);
            let mut pair = Vec::new();
            for i in winners {
                let r = fork
                    .play(&field[i])
                    .settle(klv, Policy::Searched, 8, 8192)?;
                pair.push((r.spread, r.empty_proved));
            }
            terminal.push(pair);
        }
    }
    Ok(terminal)
}
