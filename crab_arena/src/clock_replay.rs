//! Search both clocks on the same archived public trajectory. Different
//! actions are graded on fresh common deals after the timed choices are fixed.
use super::{
    Action, Kwg, Match, Referee, Seat, action, clock, crab::Crab, game_with_observer, hash,
    strong_threads, turn_search_seed,
};
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    player::{View, endgame, static_choice},
    referee::Public,
};
use serde_json::json;
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

fn seat(i: usize) -> Seat {
    if i == 0 { Seat::First } else { Seat::Second }
}

fn grade(
    lex: &Kwg,
    leaves: &Klv,
    public: &Public,
    own: crab_core::Rack,
    bag: usize,
    actions: &[(Action, i32); 2],
    seed: u64,
    worlds: usize,
) -> Result<serde_json::Value> {
    if actions[0] == actions[1] {
        return Ok(json!({"different":false}));
    }
    let me = public.turn;
    let mut twice_points = [0i64; 2];
    let mut spread = [0i64; 2];
    let mut child = [None; 2];
    for w in 0..if bag == 0 { 1 } else { worlds } {
        let game = Referee::sample_hidden(public, own, bag, seed.wrapping_add(w as u64))
            .map_err(anyhow::Error::msg)?;
        for i in 0..2 {
            let mut fork = game.clone();
            ensure!(
                fork.play(actions[i].0.clone(), |word| lex.contains_word(word)) == Ok(actions[i].1),
                "illegal graded action"
            );
            if bag == 0 {
                let next = fork.observation(seat(1 - me));
                child[i] = if next.public.terminal {
                    Some((next.public.scores[me] - next.public.scores[1 - me]).signum())
                } else {
                    endgame::solve_match(
                        lex,
                        &View::of(&next),
                        Instant::now() + Duration::from_millis(1500),
                    )
                    .outcome
                    .map(|o| o.reverse() as i32)
                };
            }
            loop {
                let p = fork.observation(Seat::First).public;
                if p.terminal {
                    let margin = p.scores[me] - p.scores[1 - me];
                    spread[i] += i64::from(margin);
                    twice_points[i] += i64::from(1 + margin.signum());
                    break;
                }
                let obs = fork.observation(seat(p.turn));
                let choice = static_choice(lex, leaves, &View::of(&obs));
                let row = choice.action.try_into().map_err(anyhow::Error::msg)?;
                ensure!(
                    fork.play(row, |word| lex.contains_word(word)) == Ok(choice.score),
                    "invalid static continuation"
                );
            }
        }
    }
    Ok(
        json!({"different":true, "worlds":if bag == 0 {1} else {worlds},
        "twice_points":twice_points, "spread":spread, "child_outcomes":child}),
    )
}

// Export the actual postdraw boards for an independent endgame engine.
// Enumerate physical types through the referee, independently of search.
pub(super) fn last_draw_children(
    lex: &Kwg,
    obs: &crab_core::Observation<Public, Vec<crab_core::referee::Draw>>,
    moves: &[(Action, i32)],
    hidden_policy: Option<&Klv>,
    proof_time: Option<Duration>,
) -> Result<Vec<serde_json::Value>> {
    let me = obs.public.turn;
    let mut seen = [false; 27];
    let mut remaining = obs.unseen.iter().filter(|&&n| n > 0).count();
    let mut result = Vec::new();
    for seed in 0..2048 {
        let state = Referee::sample_hidden(obs.public, obs.own.rack, 1, seed)
            .map_err(anyhow::Error::msg)?;
        let held = state.observation(seat(1 - me)).own.rack;
        let tile = (0..27)
            .find(|&t| obs.unseen[t] > held[t])
            .context("missing last tile")?;
        if seen[tile] {
            continue;
        }
        seen[tile] = true;
        for (i, (action, score)) in moves.iter().enumerate() {
            let mut f = state.clone();
            ensure!(f.play(action.clone(), |w| lex.contains_word(w)) == Ok(*score));
            let mut fixed = [false; 2];
            if let Some(klv) = hidden_policy {
                loop {
                    let turn = f.observation(Seat::First).public.turn;
                    let obs = f.observation(seat(turn));
                    if obs.public.terminal || obs.bag_size == 0 {
                        break;
                    }
                    fixed[turn] = true;
                    let reply = static_choice(lex, klv, &View::of(&obs));
                    let row = Action::try_from(reply.action).map_err(anyhow::Error::msg)?;
                    ensure!(f.play(row, |w| lex.contains_word(w)) == Ok(reply.score));
                }
            }
            let turn = f.observation(Seat::First).public.turn;
            let o = f.observation(seat(turn));
            let settled = o
                .public
                .terminal
                .then(|| o.public.scores[me] - o.public.scores[1 - me]);
            let child = (settled.is_none() && o.bag_size == 0).then(|| {
                super::cgp(o.public, &super::rack(o.own.rack))
                    .replace("/ ", &format!("/{} ", super::rack(o.unseen)))
            });
            let sign = if turn == me { 1 } else { -1 };
            let mut row = json!({"arm":i,"tile":tile,"weight":obs.unseen[tile],"settled":settled,"child":child,"child_sign":sign});
            if let Some(time) = proof_time {
                let outcome = settled.map(i32::signum).or_else(|| {
                    if o.bag_size != 0 { return None; }
                    endgame::solve_match(lex, &View::of(&o), Instant::now() + time)
                        .outcome.map(|value| sign * value as i32)
                });
                // Either seat could deviate from the static policy while the
                // tile was hidden. A fixed opponent reply still witnesses an
                // upper bound on the root mover. A fixed root reply gives a lower.
                let lo = if fixed[1-me] { -1 } else { outcome.unwrap_or(-1) };
                let hi = if fixed[me] { 1 } else { outcome.unwrap_or(1) };
                row["bounds"] = json!([lo, hi]);
                row["outcome"] = json!((lo == hi).then_some(lo));
            }
            result.push(row);
        }
        remaining -= 1;
        if remaining == 0 {
            break;
        }
    }
    ensure!(remaining == 0, "could not reconstruct every last tile");
    Ok(result)
}

pub(super) fn run(
    kwg: &str,
    klv: &str,
    net: &str,
    worlds: usize,
    paths: &[String],
    mode: &str,
) -> Result<()> {
    let peg = mode != "clock-replay";
    ensure!(
        worlds > 0,
        "positive number of common grading deals required"
    );
    let bytes = fs::read(kwg)?;
    let digest = hash(&bytes);
    let lex = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let leaves = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    for path in paths {
        let pair: Match = serde_json::from_slice(&fs::read(path)?)?;
        ensure!(
            pair.kwg_sha256 == digest && pair.players[0] == "crab-q50k-expect",
            "requires a recorded CPU expectation pair with matching lexicon"
        );
        let threads = strong_threads(
            pair.args
                .get(11)
                .context("strong clock replay requires thread counts")?,
        )?[0];
        let make =
            |name| Crab::cpu_q50k(Path::new(klv), Path::new(net), name)?.configure(threads, false);
        let mut players = [
            make(if mode == "reply-peg-replay" {
                "crab-q50k-peg"
            } else {
                "crab-q50k-expect"
            })?,
            make(if peg {
                "crab-q50k-peg"
            } else {
                "crab-q50k-expect"
            })?,
        ];
        players[1].search_peg_replies = mode == "reply-peg-replay";
        for (leg, game) in pair.games.iter().enumerate() {
            let mut bank = clock::Bank::default();
            let mut remaining = [pair.clock_ns; 2];
            let mut ply = 0;
            game_with_observer(&pair, leg, &lex, None, Some(game), |obs, _, _| {
                let i = ply;
                ply += 1;
                let t = &game.turns[i];
                let bag = obs.bag_size;
                if t.actor != 0
                    || mode == "peg-replay" && !(2..=7).contains(&bag)
                    || mode == "reply-peg-replay" && !(2..=4).contains(&bag)
                    || mode == "one-replay" && bag != 1
                {
                    return Ok(());
                }
                if remaining.contains(&0) {
                    return Ok(());
                }
                let start_balance = bank.saved;
                let hard = pair.cap_ms.unwrap_or(u64::MAX);
                let plan = bank.plan(remaining[1] / 1_000_000, bag, pair.cap_ms);
                let budgets = if peg {
                    [t.budget_ms.context("missing recorded turn clock")?; 2]
                } else {
                    [
                        clock::ordinary(remaining[0] / 1_000_000, bag)
                            .max(1)
                            .min(hard),
                        plan.total,
                    ]
                };
                let policy_seed = turn_search_seed(
                    &pair.players,
                    pair.policy_seed.context("missing policy seed")?,
                    i,
                    0,
                );
                let mut rows = [String::new(), String::new()];
                let mut elapsed = [0; 2];
                for j in if (pair.seed as usize + leg + i / 2) % 2 == 0 {
                    [0, 1]
                } else {
                    [1, 0]
                } {
                    let start = Instant::now();
                    rows[j] = players[j].choose(
                        &lex,
                        obs,
                        "mc",
                        start + Duration::from_millis(budgets[j]),
                        policy_seed,
                    );
                    elapsed[j] = start.elapsed().as_nanos() as u64;
                }
                let expired = [0, 1].map(|j| !peg && elapsed[j] >= remaining[j]);
                if !peg {
                    bank.debit(plan, bag, elapsed[1]);
                    for j in 0..2 {
                        remaining[j] = remaining[j].saturating_sub(elapsed[j]);
                    }
                }
                let a = action(&rows[0], &obs.public.board, false)?;
                let b = action(&rows[1], &obs.public.board, false)?;
                let holdout = 0x7eb1d3cae8ab1459
                    ^ pair.seed.rotate_left(23)
                    ^ ((leg as u64) << 59)
                    ^ ((i as u64) << 16);
                let witnesses = if mode == "one-replay" {
                    Some(last_draw_children(
                        &lex,
                        obs,
                        &[a.clone(), b.clone()],
                        None,
                        None,
                    )?)
                } else {
                    None
                };
                let verdict = if expired.contains(&true) {
                    serde_json::Value::Null
                } else {
                    grade(
                        &lex,
                        &leaves,
                        obs.public,
                        obs.own.rack,
                        bag,
                        &[a, b],
                        holdout,
                        worlds,
                    )?
                };
                println!(
                    "{}",
                    json!({"seed":pair.seed,"leg":leg,"ply":i,"bag":bag,"rows":rows,
                    "budget_ms":budgets,"elapsed_ns":elapsed,"remaining_ns":remaining,
                    "last_draw_children":witnesses,"expired":expired,"bank_before_ms":start_balance,"bank_after_ms":bank.saved,"grade":verdict})
                );
                Ok(())
            })?;
        }
    }
    Ok(())
}
