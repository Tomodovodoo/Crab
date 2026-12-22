use super::integrated::fold;
use super::integrated_data::{corpus, public_roots};
use super::*;
use crab_inference::lane::{OUTPUT, Observation, decode};
use serde_json::json;
use std::io::Write;

/// Independent repeat settlements on development seeds. Indexes refer to the
/// authenticated CRABPAIR release, including its cutoff prefix.
pub(super) fn generate(base: &Path, kwg: &Kwg, klv: &Klv, path: &Path, partition: u64) -> Res<()> {
    use crab_core::player::{
        Candidate,
        cutoff::joint::{settle_deal, settle_uniform_refills},
    };
    use rayon::prelude::*;
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().ok_or("panel path")?)?;
    let mut write = |idx: usize, seed: u64, settle: &(dyn Fn(u64) -> [i32; 2] + Sync)| -> Res<()> {
        let mut rng =
            crab_inference::fixture::Rng::new(0x8831dac407 ^ seed ^ (idx as u64).rotate_left(32));
        let seeds: Vec<_> = (0..256).map(|_| rng.next()).collect();
        let scores: Vec<_> = seeds.into_par_iter().map(settle).collect();
        writeln!(
            tmp,
            "{}",
            serde_json::json!({"index":idx,"seed":seed,"spread":scores})
        )?;
        Ok(())
    };
    let cutoff: Vec<_> = corpus(base)?.into_values().collect();
    for (i, s) in selected(cutoff.iter().map(|v| v.0), partition) {
        write(i, s, &|deal| {
            cutoff[i].1.map(|(leaf, _)| {
                let [a, b] = settle_uniform_refills(kwg, klv, &leaf, deal);
                a - b
            })
        })?;
    }
    let root = public_roots(base, kwg)?;
    for (i, s) in selected(root.iter().map(|v| v.0), partition) {
        let (_, view, moves) = &root[i];
        let candidates = moves.each_ref().map(|(m, _)| Candidate {
            action: m.action,
            score: m.score,
            prior: 0.,
            mean: 0.,
            samples: 0,
        });
        write(cutoff.len() + i, s, &|deal| {
            let v = settle_deal(kwg, klv, view, &candidates, deal);
            std::array::from_fn(|j| v[j].2[0] - v[j].2[1])
        })?;
    }
    tmp.persist_noclobber(path)?;
    Ok(())
}
/// Predict both admitted actions before looking at their independent settlements.
pub(super) fn grade(pack: &Path, panel: &Path, checkpoint: &Path, output: &Path) -> Res<()> {
    let raw = unsafe { memmap2::Mmap::map(&fs::File::open(pack)?)? };
    let bytes = fs::read(panel)?;
    if data::hash(&raw) != "53ce5b58f5bfe89686c53e9f51bcd798f8364e6e9a797b71017e56ca1093ac11" {
        return Err("unrecognized integrated pair release".into());
    }
    let partition = match data::hash(&bytes).as_str() {
        "aa6d8f5eab5d6ea4aceb50e4cb969a176df6596d53d5df291c2456ad49025437" => 0,
        "8d71c04cb332661afdc6de6089d9db4042ae8a62a7e48e9a521c2aefb9251cf6" => 1,
        _ => return Err("decision panel release mismatch".into()),
    };
    let model = Model::load_integrated(checkpoint)?;
    model.retain_allocations()?;
    let mut tmp = tempfile::NamedTempFile::new_in(output.parent().ok_or("output path")?)?;
    let width = Observation::PACKED + 4;
    let lines: Vec<serde_json::Value> = bytes
        .split(|&x| x == 10)
        .filter(|r| !r.is_empty())
        .map(serde_json::from_slice)
        .collect::<Result<_, _>>()?;
    for group in lines.chunks(32) {
        let mut obs = Vec::with_capacity(2 * group.len());
        for row in group {
            let idx = row["index"].as_u64().ok_or("missing panel index")? as usize;
            let start = 8 + idx * (8 + 2 * width);
            let seed = u64::from_le_bytes(raw[start..start + 8].try_into()?);
            if fold(seed) != partition || row["seed"] != seed {
                return Err("panel seed does not match release fold".into());
            }
            for j in 0..2 {
                let p = start + 8 + j * width;
                obs.push(Observation::unpack(&raw[p..p + Observation::PACKED])?);
            }
        }
        let out = model.predict(&obs)?;
        for (i, row) in group.iter().enumerate() {
            let pred = std::array::from_fn::<_, 2, _>(|j| {
                let k = 2 * i + j;
                decode(&obs[k], &out[k * OUTPUT..(k + 1) * OUTPUT]).expected_mp
            });
            let native = [obs[2 * i].anchor_mp, obs[2 * i + 1].anchor_mp];
            writeln!(
                tmp,
                "{}",
                json!({"index":row["index"],"seed":row["seed"],"native":native,"model":pred})
            )?;
        }
    }
    tmp.persist_noclobber(output)?;
    Ok(())
}

fn selected(seeds: impl Iterator<Item = u64>, partition: u64) -> Vec<(usize, u64)> {
    let mut pool: Vec<_> = seeds
        .enumerate()
        .filter(|&(_, s)| fold(s) == partition)
        .collect();
    pool.sort_by_key(|&(i, s)| {
        crab_inference::fixture::Rng::new(s ^ (i as u64).rotate_left(29) ^ 0xfa219b).next()
    });
    let mut seen = std::collections::BTreeSet::new();
    pool.into_iter()
        .filter(|&(_, s)| seen.insert(s))
        .take(512)
        .collect()
}

/// Test how much paired D3 variance the next rack can explain before
/// allocating a board-conditioned per-letter pricing head.
pub(super) fn rack_panel(base: &Path, kwg: &Kwg, klv: &Klv, path: &Path) -> Res<()> {
    use crab_core::player::{Candidate, cutoff::joint::native_rack_values};
    use rayon::prelude::*;
    let roots = public_roots(base, kwg)?;
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().ok_or("output path")?)?;
    for (idx, seed) in selected(roots.iter().map(|r| r.0), 0).into_iter().take(256) {
        let (_, view, moves) = &roots[idx];
        let actions = moves.each_ref().map(|(m, _)| Candidate {
            action: m.action,
            score: m.score,
            prior: 0.,
            samples: 0,
            mean: 0.,
        });
        let mut rng =
            crab_inference::fixture::Rng::new(seed ^ (idx as u64).rotate_left(32) ^ 0x810ac32);
        let deals: Vec<_> = (0..512).map(|_| rng.next()).collect();
        let samples: Vec<_> = deals
            .into_par_iter()
            .map(|world| native_rack_values(kwg, klv, view, &actions, world))
            .collect();
        writeln!(
            tmp,
            "{}",
            json!({"index":idx,"seed":seed,"unseen":view.unseen,"opponent_rack_size":view.opponent_rack_size,"samples":samples})
        )?;
    }
    tmp.persist_noclobber(path)?;
    Ok(())
}
