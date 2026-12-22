use super::*;
use crab_core::player::{cutoff, endgame, searched_settlement::Fork};
use serde::Serialize;
use std::time::{Duration, Instant};

#[derive(Serialize)]
struct Frontier {
    native: f64,
    eight: f64,
    tactical: f64,
    bingo: bool,
    empty: bool,
    proved: bool,
}

fn evaluate(child: &Fork<'_>, lex: &Kwg, klv: &Klv, check: bool) -> Result<Frontier> {
    let mut prefix = child.searched_prefix(1);
    for _ in 0..5 {
        if prefix.advance_greedy_through_empty(klv).is_none() {
            break;
        }
    }
    let native = prefix.native_mp(klv);
    let empty = !prefix.is_terminal() && prefix.bag_tiles() == 0;
    let mut proof = None;
    if empty {
        ensure!(prefix.next_seat() == 0);
        let deadline = Instant::now() + Duration::from_secs(30);
        // A fresh table makes node-capped completion independent of the worker order.
        let table = endgame::v2::Table::new(1 << 12);
        let result = endgame::v2::solve_wdl_in(&table, lex, &prefix.next_view(), deadline, 256);
        ensure!(Instant::now() < deadline, "fixed-work leaf hit wall guard");
        proof = result.wdl.map(|wdl| 0.5 * (1.0 + f64::from(wdl as i8)));
    }
    let seventh = prefix.advance_greedy_through_empty(klv);
    let bingo = !empty && matches!(seventh, Some((Action::Place(slots), _)) if slots[6] != 0);
    prefix.advance_greedy_through_empty(klv);
    let eight = prefix.native_mp(klv);
    if check {
        ensure!(
            native == child.cutoff(klv, 5) && eight == child.cutoff(klv, 7),
            "native D6/D8 trajectory mismatch"
        );
    }
    Ok(Frontier {
        native,
        eight,
        tactical: proof.unwrap_or(if bingo { eight } else { native }),
        bingo,
        empty,
        proved: proof.is_some(),
    })
}

pub(super) fn compare(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    id: [u8; 32],
    deals: &Deals<'_>,
    worlds: usize,
    workers: &rayon::ThreadPool,
) -> Result<serde_json::Value> {
    let root_seed = u64::from_le_bytes(id[..8].try_into()?);
    // Same independent 1,024-world full-field control as price::native_field.
    let race = cutoff::search_deep(
        lex,
        klv,
        view,
        root_seed ^ 0xa29d71049b2685ce,
        Instant::now() + Duration::from_secs(120),
        1024,
        workers,
    );
    ensure!(
        race.rounds == 1024 && race.candidates.len() >= 2,
        "incomplete D6 screen"
    );
    let finalists = [&race.candidates[0], &race.candidates[1]];
    let rows = workers.install(|| {
        (0..worlds)
            .into_par_iter()
            .map(|world| -> Result<_> {
                let seed = (root_seed ^ 0xf2374bd908c61a05).wrapping_add(world as u64);
                let fork = deals.fork(&deals.sample(seed));
                let evaluate_arm =
                    |i: usize| evaluate(&fork.play(finalists[i]), lex, klv, world == 0);
                Ok([evaluate_arm(0)?, evaluate_arm(1)?])
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let actions = finalists.map(|c| (Key::from(c.action), c.score));
    let screen = finalists.map(|c| c.mean);
    Ok(serde_json::json!({"identity": id, "screen": screen, "actions": actions, "worlds": rows}))
}
