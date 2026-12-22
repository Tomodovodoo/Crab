//! Independently finish the same searched prefix twice to estimate the variance
//! of its conditional terminal sibling gap. No fitted evaluator enters this test.
use super::*;
use crab_arena::stream_siblings::{Catalog, SiblingField, rng};
use crab_core::player::searched_settlement::SearchedPrefix;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

#[derive(Deserialize)]
struct Plan {
    catalog: PathBuf,
    sha256: String,
    first_seed: u64,
    per_band: usize,
    draws: usize,
}

fn band(n: u8) -> usize {
    match n {
        8..=14 => 0,
        15..=30 => 1,
        31.. => 2,
        _ => unreachable!(),
    }
}

fn audit_rack(
    p: &SearchedPrefix<'_>,
    before: &crab_core::player::View,
    action: (Action, i32),
    klv: &Klv,
) -> Result<serde_json::Value> {
    let rack = p.next_view().rack;
    let obs = searched_root::afterfield::sampled_prefix_observation(
        before,
        action.0,
        action.1,
        p.board(),
        klv,
        &rack,
    )?;
    let mut packed = Vec::with_capacity(Observation::PACKED);
    obs.pack(&mut packed);
    let context = |i: usize| {
        let at = 225 * 12 + i * 4;
        f32::from_le_bytes(packed[at..at + 4].try_into().unwrap())
    };
    ensure!(context(127) == 1.);
    let total = before.unseen.iter().map(|&x| f64::from(x)).sum::<f64>();
    ensure!(total > 0.);
    let expected = before.unseen.map(|n| f64::from(n) * before.opponent_rack_size as f64 / total);
    for (t, &n) in rack.iter().enumerate() {
        ensure!(4. * context(96 + t) == f32::from(n) && n <= before.unseen[t]);
    }
    ensure!((expected.iter().sum::<f64>() - before.opponent_rack_size as f64).abs() < 1e-8);
    let used = action.0.consumed();
    let kept = std::array::from_fn(|t| before.rack[t] - used[t]);
    ensure!(p.kept()[p.replies() as usize % 2] == kept);
    Ok(json!({"ctx127":context(127),"rack":rack,"unseen":before.unseen,
        "kept":p.kept(),"public_expected":expected.map(|n|n as f32)}))
}

fn prices(f: &SiblingField, lex: &Kwg, klv: &Klv, n: usize) -> Result<serde_json::Value> {
    let view = f.input.view();
    let deals = Deals::new(lex, &view);
    ensure!(f.draws.len() == 32 && n <= f.draws.len() && f.actions.len() == 4);
    let mut suffix = rng(
        f.seed,
        b"prefix-variance/conditional-finishes/v1",
        f.ply.into(),
    );
    let mut worlds = vec![];
    for (ordinal, &draw) in f.draws.iter().take(n).enumerate() {
        let deal_begin = Instant::now();
        let deal = deals.sample(draw);
        let fork = deals.fork(&deal);
        let setup = deal_begin.elapsed();
        let seeds = [
            [suffix.next_u64(), suffix.next_u64()],
            [suffix.next_u64(), suffix.next_u64()],
        ];
        let mut actions = vec![];
        for (i, a) in f.actions[..2].iter().enumerate() {
            let start = Instant::now();
            let child = fork.play(&Candidate {
                action: a.action,
                score: a.score,
                prior: 0.,
                mean: 0.,
                samples: 0,
            });
            let mut prefix = child.searched_prefix(8);
            let mut elapsed = setup / 2 + start.elapsed();
            let mut before = view.clone();
            let mut last = (a.action, a.score);
            let mut stops = vec![];
            for depth in [0, 1, 3] {
                while prefix.replies() < depth {
                    let source = prefix.next_view();
                    let start = Instant::now();
                    let next = prefix.advance(klv);
                    elapsed += start.elapsed();
                    if let Some(action) = next {
                        before = source;
                        last = action;
                    } else {
                        break;
                    }
                }
                // Time state construction separately from feature validation and I/O.
                let conditioning = (!prefix.is_terminal())
                    .then(|| audit_rack(&prefix, &before, last, klv)).transpose()?;
                if ordinal == 0 {
                    ensure!(
                        prefix
                            .terminal_spread(klv, 8192, None)
                            .map_err(anyhow::Error::msg)?
                            == f.spreads[ordinal][i],
                        "original signed outcome changed at seed {}, depth {depth}",
                        f.seed
                    );
                }
                let timer = Instant::now();
                let mut spread = [0; 2];
                for (j, &s) in seeds.iter().enumerate() {
                    spread[j] = prefix
                        .terminal_spread(klv, 8192, Some(s))
                        .map_err(anyhow::Error::msg)?;
                }
                let suffix_ns = timer.elapsed().as_nanos() as u64;
                stops.push(json!({"replies":prefix.replies(),"terminal":prefix.is_terminal(),"bag":prefix.bag_tiles(),
                    "signed":spread,"native":prefix.native_mp(klv),"prefix_ns":elapsed.as_nanos() as u64,
                    "two_suffix_ns":suffix_ns, "conditioning":conditioning}));
            }
            actions.push(stops);
        }
        worlds.push(json!({"draw":draw,"original":&f.spreads[ordinal][..2],"suffix_seeds":seeds,"actions":actions}));
    }
    Ok(
        json!({"seed":f.seed,"ply":f.ply,"id":f.identity,"bag":f.input.bag,
        "keys":f.actions[..2].iter().map(|a|crab_arena::cf_shard::Key::from(a.action)).collect::<Vec<_>>(),
        "worlds":worlds}),
    )
}

pub(super) fn run(k: &Path, l: &Path, plan_path: &Path, out: &Path) -> Result<()> {
    let plan: Plan = serde_json::from_slice(&fs::read(plan_path)?)?;
    ensure!(plan.per_band > 0 && (2..=32).contains(&plan.draws));
    ensure!(
        factual::digest(k)? == factual::GRAPH
            && factual::digest(l)?
                == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    let catalog = Catalog::open(&plan.catalog, &plan.sha256, "dev")?;
    let mut fields = vec![];
    let mut seen = HashSet::new();
    for shard in catalog
        .shards
        .iter()
        .filter(|s| s.seed_range().end > plan.first_seed)
    {
        ensure!(shard.source() == "d6" && shard.generation() == 1);
        fields.extend(
            shard
                .read(&lex, &klv, &HashSet::new(), &mut seen)?
                .into_iter()
                .filter(|f| f.seed >= plan.first_seed && f.input.bag >= 8),
        );
    }
    fields.sort_by_cached_key(|f| {
        Sha256::digest([b"prefix-variance/roots/v1".as_slice(), &f.identity].concat())
    });
    let mut games = HashSet::new();
    let mut chosen = vec![];
    for b in 0..3 {
        let rows: Vec<_> = fields
            .iter()
            .filter(|f| band(f.input.bag) == b && games.insert(f.seed))
            .take(plan.per_band)
            .collect();
        ensure!(
            rows.len() == plan.per_band,
            "insufficient independent games for band {b}"
        );
        chosen.extend(rows);
    }
    let parts = grades::Parts::new(
        out,
        &format!(
            "{} {}",
            factual::digest(plan_path)?,
            factual::digest(&std::env::current_exe()?)?
        ),
    )?;
    for (i, root) in chosen.iter().enumerate() {
        if parts.done(i) {
            continue;
        }
        if parts.paused() {
            return Ok(());
        }
        parts.save(i, &prices(root, &lex, &klv, plan.draws)?)?;
    }
    parts.publish(&chosen.iter().map(|f| f.seed).collect::<Vec<_>>())
}
