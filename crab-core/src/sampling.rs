//! Counterfactual labels index the same packed rows the GPU scored.
use crate::movegen::{Action, PackedMove};
use rand::{Rng, seq::SliceRandom};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Route {
    All,
    Heated,
    Exchange,
    Quiet,
}

#[derive(Debug)]
pub struct Quartet {
    pub rows: Vec<usize>,
    /// Conditional probability of each ordered pick given all prior picks.
    pub conditional_probabilities: Vec<f64>,
    pub requested: Route,
    pub selected: Route,
    pub fourth_probability_given_first_three: Option<f64>,
}

fn probabilities(rows: &[usize], logits: &[f32], floor: f64) -> Vec<f64> {
    // Caller supplies rows in descending policy order.
    let peak = f64::from(logits[rows[0]]);
    let mut weights: Vec<_> = rows
        .iter()
        .map(|&i| ((f64::from(logits[i]) - peak) / 2.0).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    for w in &mut weights {
        *w = (1.0 - floor) * *w / sum + floor / rows.len() as f64;
    }
    weights
}

fn draw(rows: &[usize], probabilities: &[f64], rng: &mut impl Rng) -> usize {
    let mut target = rng.r#gen::<f64>();
    for (&row, &p) in rows.iter().zip(probabilities) {
        target -= p;
        if target < 0.0 {
            return row;
        }
    }
    *rows.last().unwrap()
}

/// Feature slices align to packed rows. Only the chosen world's entries are read.
pub fn select_quartet(
    moves: &[PackedMove],
    world: usize,
    bag: usize,
    logits: &[f32],
    leave_values: &[f32],
    rng: &mut impl Rng,
) -> Result<Quartet, &'static str> {
    if world >= 64 || moves.len() != logits.len() || moves.len() != leave_values.len() {
        return Err("world or packed score dimensions invalid");
    }
    let mut ranked = Vec::new();
    for (i, m) in moves
        .iter()
        .enumerate()
        .filter(|(_, m)| m.worlds & (1u64 << world) != 0)
    {
        if !logits[i].is_finite() || !leave_values[i].is_finite() {
            return Err("nonfinite policy or leave value");
        }
        if bag < 7 && matches!(m.action, Action::Exchange(_)) {
            return Err("ineligible exchange");
        }
        ranked.push(i);
    }
    if ranked.is_empty() {
        return Err("no legal action for this world");
    }
    ranked.sort_unstable_by(|&a, &b| {
        logits[b]
            .total_cmp(&logits[a])
            .then_with(|| moves[a].action.cmp(&moves[b].action))
    });
    if ranked.len() <= 4 {
        return Ok(Quartet {
            conditional_probabilities: vec![1.; ranked.len()],
            rows: ranked,
            requested: Route::All,
            selected: Route::All,
            fourth_probability_given_first_three: None,
        });
    }
    let mut rows = vec![
        ranked[0],
        ranked[1],
        ranked[rng.gen_range(2..ranked.len().min(16))],
    ];
    let remaining: Vec<_> = ranked
        .iter()
        .copied()
        .filter(|r| !rows.contains(r))
        .collect();
    let heated = probabilities(&remaining, logits, 0.01);
    let exchange = ranked
        .iter()
        .copied()
        .find(|&i| matches!(moves[i].action, Action::Exchange(_)))
        .filter(|i| !rows.contains(i));
    let placements: Vec<_> = ranked
        .iter()
        .copied()
        .filter(|&i| matches!(moves[i].action, Action::Place(_)))
        .collect();
    let mut quiet = Vec::new();
    if !placements.is_empty() {
        let mut scores: Vec<_> = placements.iter().map(|&i| moves[i].score).collect();
        let mut leaves: Vec<_> = placements.iter().map(|&i| leave_values[i]).collect();
        let median = *scores.select_nth_unstable((placements.len() - 1) / 2).1;
        let high = *leaves
            .select_nth_unstable_by((placements.len() - 1) / 4, |a, b| b.total_cmp(a))
            .1;
        quiet.extend(placements.into_iter().filter(|&i| {
            !rows.contains(&i) && moves[i].score <= median && leave_values[i] >= high
        }));
    }
    let quiet_weights = if quiet.is_empty() {
        Vec::new()
    } else {
        probabilities(&quiet, logits, 0.0)
    };
    let requested =
        [Route::Heated, Route::Heated, Route::Exchange, Route::Quiet][rng.gen_range(0..4)];
    let (selected, fourth) = match requested {
        Route::Exchange if exchange.is_some() => (Route::Exchange, exchange.unwrap()),
        Route::Quiet if !quiet.is_empty() => (Route::Quiet, draw(&quiet, &quiet_weights, rng)),
        _ => (Route::Heated, draw(&remaining, &heated, rng)),
    };
    let heated_share = 0.5
        + if exchange.is_none() { 0.25 } else { 0.0 }
        + if quiet.is_empty() { 0.25 } else { 0.0 };
    let mut probability =
        heated_share * heated[remaining.iter().position(|&i| i == fourth).unwrap()];
    if exchange == Some(fourth) {
        probability += 0.25;
    }
    if let Some(j) = quiet.iter().position(|&i| i == fourth) {
        probability += 0.25 * quiet_weights[j];
    }
    rows.push(fourth);
    Ok(Quartet {
        conditional_probabilities: vec![
            1.,
            1.,
            1. / (ranked.len().min(16) - 2) as f64,
            probability,
        ],
        rows,
        requested,
        selected,
        fourth_probability_given_first_three: Some(probability),
    })
}

/// The incumbent is the last entry in the promotion history. Return seat order.
pub fn sample_matchup<'a, T>(promoted: &'a [T], rng: &mut impl Rng) -> Option<[(&'a T, f32); 2]> {
    let (current, past) = promoted.split_last()?;
    let older = &past[past.len().saturating_sub(8)..];
    let opponent = if !older.is_empty() && rng.gen_bool(0.5) {
        older.choose(rng).unwrap()
    } else {
        current
    };
    let temperature = if rng.gen_bool(0.2) {
        if rng.gen_bool(0.5) { 0.8 } else { 1.5 }
    } else {
        1.0
    };
    let mut seats = [(current, 1.0), (opponent, temperature)];
    seats.shuffle(rng);
    Some(seats)
}

/// Fixed-pairs v2 sampling. Every byte comes from the acting player's observation.
pub fn public_fixed_v2(obs: &crate::Observation<'_, crate::referee::Public, Vec<crate::referee::Draw>>) -> (u16, u64) {
    use sha2::{Digest, Sha256};
    let public = obs.public;
    let digest = |domain: &[u8]| {
        let mut h = Sha256::new();
        h.update(b"crab-public-fixed-v2\0");
        h.update(domain);
        h.update(crate::referee::scalar_board(&public.board));
        h.update(obs.own.rack);
        for score in public.scores { h.update(score.to_le_bytes()); }
        h.update((obs.bag_size as u64).to_le_bytes());
        h.update([public.scoreless, public.turn as u8]);
        h.update((public.history.len() as u64).to_le_bytes());
        h.finalize()
    };
    let rounds = if digest(b"budget\0")[0] & 3 == 0 {128} else {16};
    let worlds = u64::from_le_bytes(digest(b"worlds\0")[..8].try_into().unwrap());
    (rounds, worlds)
}

#[cfg(test)]
mod public_fixed_tests {
    use super::public_fixed_v2;
    use crate::{Seat, referee::{Action, Referee}};

    #[test]
    fn alternate_hidden_deals_share_sampling() {
        let own = Referee::new(101).observation(Seat::First).own.rack;
        let mut a = [0; 27];
        let mut b = [0; 27];
        a[4] = 7;
        b[0] = 7;
        let mut x = Referee::with_opening_racks([own, a], 117).unwrap();
        let mut y = Referee::with_opening_racks([own, b], 291).unwrap();
        for ply in [0, 2] {
            assert_ne!(x.observation(Seat::Second).own.rack, y.observation(Seat::Second).own.rack);
            let left = x.observation(Seat::First);
            let right = y.observation(Seat::First);
            assert_eq!(left.public.history.len(), ply);
            assert_eq!(left.public, right.public);
            assert_eq!(public_fixed_v2(&left), public_fixed_v2(&right));
            if ply == 0 {
                for g in [&mut x, &mut y] {
                    for _ in 0..2 { g.play(Action::Pass, |_|true).unwrap(); }
                }
            }
        }
    }
}
