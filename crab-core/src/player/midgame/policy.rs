//! CPU move selection from the acting seat's public state and private rack.
use super::trajectory::Trajectory;
use crate::{
    klv::Klv,
    movegen::{Action, Kwg},
    player::{
        Candidate, Config, FixedObjective, Rng, View, best, count, paired_evidence, search,
        searched_settlement::Deals, shortlist, static_choice,
    },
};
use std::time::Instant;

#[derive(Clone, Copy)]
pub enum ReplySearch {
    Static,
    Narrow,
    /// Twelve public candidates, four subsequent plies, sixteen inner deals.
    SearchedWide,
    /// Search the opponent's response to each contested simulated move.
    Counterplay,
    ThroughDepletion,
    Verified,
}

/// Each invocation sees exactly the simulated decision maker's information.
pub fn decision(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    seed: u64,
    deadline: Instant,
    policy: ReplySearch,
) -> Option<(Action, i32)> {
    let bag = count(&v.unseen) - v.opponent_rack_size;
    assert!(bag > 0);
    // With at most two rackfuls in the bag, both seats together can deplete
    // it in one turn each. Include lower-static plays that preserve a route out.
    if matches!(policy, ReplySearch::Static) {
        let row = static_choice(lex, klv, v);
        return Some((row.action, row.score));
    }
    let near = match policy {
        ReplySearch::Static
        | ReplySearch::Narrow
        | ReplySearch::SearchedWide
        | ReplySearch::Counterplay => false,
        ReplySearch::ThroughDepletion => bag <= 14,
        ReplySearch::Verified => (8..=14).contains(&bag),
    };
    let (width, plies, rounds) = match policy {
        ReplySearch::SearchedWide => (12, 4, 16),
        ReplySearch::Counterplay => (12, 2, 4),
        _ if near => (32, 2, 4),
        _ => (4, 2, 4),
    };
    let field = shortlist(lex, klv, v, width);
    if field.len() == 1 {
        return Some((field[0].action, field[0].score));
    }
    let narrow: Vec<_> = if near && matches!(policy, ReplySearch::Verified) {
        field.iter().take(4).map(|c| c.action).collect()
    } else {
        Vec::new()
    };
    let config = Config {
        plies,
        max_rounds: rounds,
        ..Config::default()
    };
    let choice = search(
        lex,
        klv,
        v,
        &config,
        Some(deadline),
        seed,
        field,
        None,
        FixedObjective::MatchExpectation,
        &[],
    );
    if choice.rounds < config.max_rounds {
        return None;
    }
    if matches!(policy, ReplySearch::Counterplay) {
        // A child policy chooses its counter from a fresh re-deal of its own
        // view. The value of that counter is computed on the original inner
        // deal, where the rest of the tiles still have their proper owners.
        let field = &choice.candidates[..3.min(choice.candidates.len())];
        let deals = Deals::new(lex, v);
        let mut rng = Rng::new(seed ^ 0x4fc380059bc10e21);
        let mut values = [0.; 3];
        for _ in 0..8 {
            let deal = deals.sample(rng.next());
            let child_seed = rng.next();
            for (i, candidate) in field.iter().enumerate() {
                if Instant::now() >= deadline {
                    return None;
                }
                let fork = deals.fork(&deal);
                let child = fork.play(candidate);
                let value = match child.reply_view() {
                    None => child.cutoff(klv, 0),
                    Some(view) if count(&view.unseen) == view.opponent_rack_size => {
                        Trajectory::new(fork, candidate, klv, 0, None)
                            .greedy_return(klv, deadline)?
                    }
                    Some(view) => {
                        let counter =
                            decision(lex, klv, &view, child_seed, deadline, ReplySearch::Narrow)?;
                        child.cutoff_with_reply(klv, 3, Some(counter))
                    }
                };
                values[i] += value;
            }
        }
        let best =
            (0..field.len()).max_by(|&a, &b| values[a].total_cmp(&values[b]).then(b.cmp(&a)))?;
        return Some((field[best].action, field[best].score));
    }
    if !near {
        return Some((choice.action, choice.score));
    }

    if matches!(policy, ReplySearch::Verified) {
        // The wide screen uses exactly the same four deals as its narrow
        // prefix. Recover the incumbent from that prefix's order.
        let incumbent = choice
            .candidates
            .iter()
            .find(|c| narrow.contains(&c.action))
            .unwrap();
        let proposal = &choice.candidates[0];
        let pair = |c: &Candidate| (c.action, c.score);
        if proposal.action == incumbent.action {
            return Some(pair(incumbent));
        }
        let deals = Deals::new(lex, v);
        let mut stream = Rng::new(seed ^ 0x8253936144b90ed7);
        let mut promote = [1.; 6];
        let mut retain = [1.; 6];
        let mut discordant = 0;
        for i in 0..24 {
            let deal = deals.sample(stream.next());
            let run = |c| {
                Trajectory::new(deals.fork(&deal), c, klv, 0, None).greedy_return(klv, deadline)
            };
            let delta = run(proposal)? - run(incumbent)?;
            discordant += usize::from(delta != 0.);
            // One independently proposed challenger. A mean betting score
            // of ten is a one-sided, anytime 10% test under this verifier.
            if paired_evidence(&mut promote, delta) >= 60. {
                return Some(pair(proposal));
            }
            if paired_evidence(&mut retain, -delta) >= 30. || (i == 7 && discordant == 0) {
                break;
            }
        }
        return Some(pair(incumbent));
    }

    // Reprice the shortlist by completed games on a separate public deal tape.
    // Ties in total MP use settled spread, then the three-ply screen order.
    let field = &choice.candidates[..4.min(choice.candidates.len())];
    let deals = Deals::new(lex, v);
    let mut stream = Rng::new(seed ^ 0xc44078d919b02d4e);
    let mut totals = [(0i32, 0i32); 4];
    for _ in 0..8 {
        let deal = deals.sample(stream.next());
        for (i, c) in field.iter().enumerate() {
            let (mut state, mut draws) = deals.fork(&deal).play(c).into_state();
            while !state.terminal {
                if Instant::now() >= deadline {
                    return None;
                }
                let (a, s) = best(lex, klv, &state);
                state.play(a, s, &mut draws);
            }
            let margin = state.scores[0] - state.scores[1];
            totals[i].0 += 1 + margin.signum();
            totals[i].1 += margin;
        }
    }
    let mut winner = 0;
    for i in 1..field.len() {
        if totals[i] > totals[winner] {
            winner = i;
        }
    }
    Some((field[winner].action, field[winner].score))
}
