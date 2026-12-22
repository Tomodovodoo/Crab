//! Compare cutoffs on a fresh physical seed per root. Use the static leader
//! and a uniformly drawn alternative from the precise deep candidate field.
use super::{Sample, fit, predict};
use anyhow::{Context, Result, ensure};
use crab_core::{
    Seat,
    klv::Klv,
    movegen::Kwg,
    player::{
        Rng, View,
        cutoff::{deep_candidates, joint::six_ply_samples},
        static_choice,
    },
    referee::Referee,
};

fn sample(kwg: &Kwg, klv: &Klv, seed: u64) -> Result<Vec<Sample>> {
    let mut game = Referee::new(seed);
    let mut rng = Rng::new(seed ^ 0x2dc9_b518_a06d_7411);
    let wanted = rng.below(22);
    for ply in 0..=wanted {
        let obs = game.observation(if ply % 2 == 0 {
            Seat::First
        } else {
            Seat::Second
        });
        if obs.public.terminal || obs.bag_size < 8 {
            break;
        }
        let view = View::of(&obs);
        if ply < wanted {
            let action = static_choice(kwg, klv, &view).action;
            game.play(action.try_into().map_err(anyhow::Error::msg)?, |w| {
                kwg.contains_word(w)
            })
            .map_err(anyhow::Error::msg)?;
            continue;
        }
        let field = deep_candidates(kwg, klv, &view);
        if field.len() < 2 {
            break;
        }
        let other = 1 + rng.below(field.len() - 1);
        let actions = [field[0].clone(), field[other].clone()];
        let deal_seed = seed ^ 0xb785_36c0_eda1_d2b7;
        return Ok(six_ply_samples(kwg, klv, &view, &actions, deal_seed)
            .into_iter()
            .filter_map(|(leaf, _, scores)| {
                leaf.map(|(x, native)| Sample {
                    x,
                    native,
                    y: (1. + f64::from((scores[0] - scores[1]).signum())) / 2.,
                })
            })
            .collect());
    }
    Ok(Vec::new())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [kwg, klv, first_seed, train_games, validation_games, output] = args else {
        anyhow::bail!("six KWG KLV2 FIRST_SEED TRAIN_GAMES VALIDATION_GAMES OUTPUT_WEIGHTS_JSON")
    };
    let kwg = Kwg::from_bytes(&std::fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&std::fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let first: u64 = first_seed.parse()?;
    let train_end = first
        .checked_add(train_games.parse()?)
        .context("training seed range overflow")?;
    let end = train_end
        .checked_add(validation_games.parse()?)
        .context("validation seed range overflow")?;
    ensure!(first < train_end && train_end < end);
    let mut train = Vec::new();
    for seed in first..train_end {
        train.extend(sample(&kwg, &klv, seed)?);
    }
    ensure!(!train.is_empty());
    let weights = fit(&train)?;
    println!(
        "fit {} branches, seeds {first}..{train_end}, weights {weights:?}",
        train.len()
    );
    let mut sums = [[0.; 2]; 2];
    let mut rows = 0;
    let mut pairs = 0;
    let mut decisions = [0.; 2];
    let mut squared_gap = 0.;
    for seed in train_end..end {
        let root = sample(&kwg, &klv, seed)?;
        for row in &root {
            for (i, p) in [row.native, predict(&row.x, &weights)]
                .into_iter()
                .enumerate()
            {
                let q = p.clamp(1e-15, 1. - 1e-15);
                sums[i][0] -= row.y * q.ln() + (1. - row.y) * (-q).ln_1p();
                sums[i][1] += (p - row.y).powi(2);
            }
            rows += 1;
        }
        if let [a, b] = root.as_slice() {
            let old = if a.native >= b.native { a.y } else { b.y };
            let new = if predict(&a.x, &weights) >= predict(&b.x, &weights) {
                a.y
            } else {
                b.y
            };
            decisions[0] += old;
            decisions[1] += new;
            squared_gap += (new - old).powi(2);
            pairs += 1;
        }
    }
    ensure!(rows > 0 && pairs > 1);
    for (i, model) in ["spread", "state"].into_iter().enumerate() {
        println!(
            "{model} validation seeds {train_end}..{end}, {rows} rows, log_loss {:.7} brier {:.7}, {pairs} complete pairs selected_mp {:.7}",
            sums[i][0] / rows as f64,
            sums[i][1] / rows as f64,
            decisions[i] / pairs as f64
        );
    }
    let delta = (decisions[1] - decisions[0]) / pairs as f64;
    let se = ((squared_gap / pairs as f64 - delta * delta).max(0.) / (pairs - 1) as f64).sqrt();
    println!("paired selected MP delta {delta:.7}, seed SE {se:.7}");
    std::fs::write(output, serde_json::to_vec_pretty(&weights)?)?;
    Ok(())
}
