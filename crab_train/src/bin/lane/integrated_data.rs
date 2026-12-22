use super::*;
use crab_arena::finalist_data::Train;
use crab_core::player::cutoff::joint::JointLeaf;
use serde_json::Value;
use std::collections::BTreeMap;

const PHYSICAL: &str = "07e534bce53e5a4ab7af407aba7e430476b94708be089c45e34cc28278d10eec";
const NATIVE: &str = "4a96532dc71ccb093fb7d05f3e669a58c1331dcbe07e556eea72af26e58aa5ae";
type Row = (JointLeaf, i32);
type Pair = (u64, [Row; 2]);
fn checked(path: &Path, sha: &str) -> Res<Vec<u8>> {
    let raw = fs::read(path)?;
    if data::hash(&raw) != sha {
        return Err(format!("release hash mismatch {path:?}").into());
    }
    Ok(raw)
}
fn manifest(path: &Path, sha: &str) -> Res<Value> {
    Ok(serde_json::from_slice(&checked(
        &path.join("manifest.json"),
        sha,
    )?)?)
}
fn file(path: &Path, m: &Value, name: &str) -> Res<Vec<u8>> {
    checked(
        &path.join(name),
        m["files"][name].as_str().ok_or("missing file hash")?,
    )
}
fn rows(b: &[u8], scores: &[u8], i: usize) -> Row {
    let s = &scores[8 * i..8 * i + 8];
    let spread = i32::from_le_bytes(s[..4].try_into().unwrap())
        - i32::from_le_bytes(s[4..].try_into().unwrap());
    let bytes = &b[328 * i..328 * i + 328];
    // JointLeaf is repr(C), contains only numeric fields and is 328 bytes.
    (
        unsafe { std::ptr::read_unaligned(bytes.as_ptr().cast()) },
        spread,
    )
}
fn parse_lines(bytes: &[u8]) -> impl Iterator<Item = Result<Value, serde_json::Error>> + '_ {
    bytes
        .split(|&c| c == b'\n')
        .filter(|s| !s.is_empty())
        .map(serde_json::from_slice)
}
pub(super) fn corpus(base: &Path) -> Res<BTreeMap<String, Pair>> {
    let native = base.join("native-increment-cdf-v1");
    let r = manifest(&native.join("training-release-v2"), NATIVE)?;
    let src = native.join("source");
    let fit = native.join("fit");
    let sm = manifest(&src, r["manifests"]["source"].as_str().unwrap())?;
    let fm = manifest(&fit, r["manifests"]["fit"].as_str().unwrap())?;
    let mixed_dir = base.join("joint-teacher-v1/mixed");
    manifest(&mixed_dir, sm["parents"][1].as_str().unwrap())?;
    let mixed = Shard::open(&mixed_dir, "train")?;
    let mask = file(&src, &sm, "mixed.mask")?;
    let mut result = BTreeMap::new();
    let mut hard_keys = BTreeMap::new();
    for j in parse_lines(&file(&src, &sm, "groups.jsonl")?) {
        let j = j?;
        let key = j["key"].as_str().unwrap().to_owned();
        let seed = j["seed"].as_u64().unwrap();
        if j["source"] == "finalist-d3" {
            hard_keys.insert(seed, key);
            continue;
        }
        let mut deals = BTreeMap::new();
        for i in j["start"].as_u64().unwrap() as usize..j["end"].as_u64().unwrap() as usize {
            if mask[i] & 2 == 0 {
                continue;
            }
            let e = mixed.get(i);
            assert_eq!(e.id.seed, seed);
            assert!(
                j["leg"] == e.id.leg
                    && j["ply"] == e.id.ply
                    && j["seat"] == e.id.seat
                    && j["observer_ordinal"] == e.id.ordinal
            );
            deals
                .entry(e.id.deal)
                .or_insert_with(BTreeMap::new)
                .insert(e.id.rank, (e.leaf, e.scores[0] - e.scores[1]));
        }
        let mut pair = deals
            .into_values()
            .find(|v| v.len() >= 2)
            .ok_or("missing common deal")?
            .into_values();
        result.insert(key, (seed, [pair.next().unwrap(), pair.next().unwrap()]));
    }
    let dir = base.join("dual-finalists-train-v1");
    manifest(&dir, sm["parents"][2].as_str().unwrap())?;
    let hard = Train::open(&dir, &base.join("dual-root-v1"))?;
    let mask = file(&src, &sm, "d3.mask")?;
    let mut idx = 0;
    let mut deals = BTreeMap::new();
    hard.cutoffs(3, |g, rank, deal, b, s| {
        if mask[idx] & 2 != 0 {
            let leaf = unsafe { std::ptr::read_unaligned(b.as_ptr().cast::<JointLeaf>()) };
            deals
                .entry((g.root.seed, deal))
                .or_insert_with(BTreeMap::new)
                .insert(rank, (leaf, s[0] - s[1]));
        }
        idx += 1;
        Ok(())
    })?;
    for ((seed, _), v) in deals {
        if hard_keys.contains_key(&seed) && v.len() >= 2 {
            let mut it = v.into_values();
            result
                .entry(hard_keys[&seed].clone())
                .or_insert_with(|| (seed, [it.next().unwrap(), it.next().unwrap()]));
        }
    }
    let b = file(&fit, &fm, "extra.rows")?;
    let s = file(&fit, &fm, "extra.scores")?;
    let mut extra = BTreeMap::new();
    for (i, j) in parse_lines(&file(&fit, &fm, "extra.jsonl")?).enumerate() {
        let j = j?;
        assert_eq!(j["mask"], 3);
        let id = (
            j["key"].as_str().unwrap().to_owned(),
            j["seed"].as_u64().unwrap(),
            j["deal"].as_u64().unwrap(),
        );
        extra
            .entry(id)
            .or_insert_with(BTreeMap::new)
            .insert(j["legal_row"].as_u64().unwrap(), rows(&b, &s, i));
    }
    for ((k, seed, _), v) in extra {
        if v.len() >= 2 {
            let mut it = v.into_values();
            result
                .entry(k)
                .or_insert_with(|| (seed, [it.next().unwrap(), it.next().unwrap()]));
        }
    }
    assert_eq!(result.len(), 50000);
    let dir = base.join("label-allocation-v1/physical-65536");
    let p = manifest(&dir, PHYSICAL)?;
    assert_eq!(p["cdf"], NATIVE);
    let b = file(&dir, &p, "d3.rows")?;
    let s = file(&dir, &p, "d3.scores")?;
    let mut overlap = 0;
    for j in parse_lines(&file(&dir, &p, "groups.jsonl")?) {
        let j = j?;
        let deal = &j["deals"][0];
        assert_eq!(deal["bag_rep"], 0);
        let slots = deal["slots"].as_array().unwrap();
        if slots.len() != 2 || slots.iter().any(|x| x["kind"] != "joint") {
            continue;
        }
        let get = |slot: &Value| {
            let row = rows(&b, &s, slot["row"].as_u64().unwrap() as usize);
            assert_eq!(
                i64::from(row.1),
                slot["actual"][0].as_i64().unwrap() - slot["actual"][1].as_i64().unwrap()
            );
            row
        };
        let key = j["key"].as_str().unwrap().to_owned();
        let pair = (
            j["seed"].as_u64().unwrap(),
            [get(&slots[0]), get(&slots[1])],
        );
        if result.insert(key, pair).is_some() {
            overlap += 1
        }
    }
    assert_eq!((result.len(), overlap), (76513, 29038));
    Ok(result)
}

pub(super) fn root_pairs(
    base: &Path,
    kwg: &Kwg,
    klv: &Klv,
) -> Res<Vec<(u64, [(crab_inference::lane::Observation, i32); 2])>> {
    public_roots(base, kwg)?
        .into_iter()
        .map(|(seed, view, moves)| {
            let [a, b] = moves.map(|(m, s)| {
                crab_inference::lane::RootAfterboard::encode(kwg, klv, &view, &m).map(|o| (o.0, s))
            });
            Ok((seed, [a?, b?]))
        })
        .collect()
}
type PublicRoot = (
    u64,
    crab_core::player::View,
    [(crab_core::movegen::PackedMove, i32); 2],
);
pub(super) fn public_roots(base: &Path, kwg: &Kwg) -> Res<Vec<PublicRoot>> {
    use crab_core::referee::{self, Tile};
    let dir = base.join("label-allocation-v1/physical-65536");
    let p = manifest(&dir, PHYSICAL)?;
    manifest(&base.join("dual-root-v1"), p["factual"].as_str().unwrap())?;
    let factual = data::factual_bytes(base, "train")?;
    let mut result = Vec::new();
    for j in parse_lines(&file(&dir, &p, "groups.jsonl")?) {
        let j = j?;
        let slots = j["deals"][0]["slots"].as_array().unwrap();
        if slots.iter().any(|s| s["kind"] != "joint") {
            continue;
        }
        let r = data::factual_record(&factual, j["ordinal"].as_u64().unwrap() as usize)?;
        assert!(
            r.eligible
                && j["seed"] == r.seed
                && j["leg"] == r.leg
                && j["ply"] == r.ply
                && j["seat"] == r.seat
        );
        let v = data::view(&r);
        let board = v.board.map(|b| {
            (b != 0).then(|| Tile {
                letter: (b & 127) - 1,
                blank: b & 128 != 0,
            })
        });
        let row = |i: usize| -> Res<_> {
            let a = data::action(&j["actions"][i])?;
            let score = match referee::Action::try_from(a)? {
                referee::Action::Place(ts) => {
                    referee::score(&board, &ts, |w| kwg.contains_word(w))?
                }
                _ => 0,
            };
            let m = data::packed(a, score);
            let s = &slots[i]["actual"];
            Ok((m, (s[0].as_i64().unwrap() - s[1].as_i64().unwrap()) as i32))
        };
        let moves = [row(0)?, row(1)?];
        result.push((r.seed, v, moves));
    }
    Ok(result)
}
pub(super) fn branch_audit(base: &Path, kwg: &Kwg, klv: &Klv) -> Res<()> {
    use crab_core::{
        movegen,
        player::{
            Candidate,
            cutoff::{self, joint::settle_deal},
            match_expectation,
        },
    };
    let raw = data::factual_bytes(base, "train")?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    let mut states = [0; 3];
    let mut checked_routing = false;
    for i in (0..raw.len() / crab_arena::factual::WIDTH).step_by(97) {
        let r = data::factual_record(&raw, i)?;
        if r.input.bag <= 1 || !r.eligible {
            continue;
        }
        let view = data::view(&r);
        let mut moves = movegen::generate(kwg, &view.board, &[view.rack], r.input.bag as usize);
        moves.sort_by_key(|m| std::cmp::Reverse(m.score));
        let candidates: Vec<_> = moves
            .iter()
            .take(4)
            .map(|m| Candidate {
                action: m.action,
                score: m.score,
                prior: 0.,
                samples: 0,
                mean: 0.,
            })
            .collect();
        let deal = 771931 + i as u64;
        let settled = settle_deal(kwg, klv, &view, &candidates, deal);
        let expected: Vec<_> = settled.iter().filter_map(|(l, _, _)| *l).collect();
        let until = Instant::now() + std::time::Duration::from_secs(30);
        let choice = cutoff::search_d3_encoded(
            kwg,
            klv,
            &view,
            candidates.clone(),
            deal,
            until,
            1,
            &workers,
            64,
            cutoff::Evaluation::Learned,
            |l, prepared| {
                let mut rebuilt = Vec::new();
                let mut incremental = Vec::new();
                SampledLeaf::encode(kwg, &l).unwrap().0.pack(&mut rebuilt);
                SampledLeaf::from_prepared(&l, prepared)
                    .unwrap()
                    .0
                    .pack(&mut incremental);
                assert_eq!(rebuilt, incremental);
                l
            },
            |leaves, _, out| {
                assert_eq!(leaves, expected);
                out.resize(leaves.len(), 0.375);
                true
            },
        );
        assert_eq!(choice.rounds, 1);
        for (c, (row, terminal, scores)) in candidates.iter().zip(settled) {
            let actual = choice
                .candidates
                .iter()
                .find(|x| x.action == c.action)
                .unwrap()
                .mean;
            if row.is_some() {
                states[0] += 1;
                assert_eq!(actual, 0.375)
            } else if terminal {
                states[1] += 1;
                assert_eq!(
                    actual,
                    match_expectation::value((scores[0] - scores[1]) as f64, 0, 0, true)
                )
            } else {
                states[2] += 1;
                assert!((0. ..=1.).contains(&actual))
            }
        }
        if !checked_routing && r.input.bag >= 24 {
            // With a zero learned residual, random routing must reproduce
            // native scores on the same physical deals and every candidate.
            let no_prior = vec![None; candidates.len()];
            let native = cutoff::search_d3_encoded(
                kwg,
                klv,
                &view,
                candidates.clone(),
                deal,
                until,
                128,
                &workers,
                32,
                cutoff::Evaluation::Native { root_mp: &no_prior },
                |_, _| (),
                |_, _, _| unreachable!(),
            );
            let mut scored = 0;
            let sampled = cutoff::search_d3_encoded(
                kwg,
                klv,
                &view,
                candidates.clone(),
                deal,
                until,
                128,
                &workers,
                32,
                cutoff::Evaluation::SampledResidual,
                |l, _| {
                    match_expectation::value(l.baseline, l.bag.into(), l.next.into(), false) as f32
                },
                |batch, _, out| {
                    scored += batch.len();
                    out.extend_from_slice(batch);
                    true
                },
            );
            assert_eq!((native.rounds, sampled.rounds), (128, 128));
            for c in &native.candidates {
                let paired = sampled
                    .candidates
                    .iter()
                    .find(|x| x.action == c.action)
                    .unwrap();
                assert!((paired.mean - c.mean).abs() < 1e-6);
            }
            println!("NWL23 sampled residual identity on 128 common deals, {scored} model rows");
            assert!(scored > 0);
            let reference = crab_core::player::search_fixed_scored(
                kwg,
                klv,
                &view,
                128,
                2,
                deal,
                candidates.clone(),
                crab_core::player::FixedObjective::MatchExpectation,
            );
            for c in &native.candidates {
                let expected = reference
                    .candidates
                    .iter()
                    .find(|r| r.action == c.action)
                    .unwrap();
                assert_eq!((c.samples, expected.samples), (128, 128));
                assert!(
                    (c.mean - expected.mean).abs() < 1e-10,
                    "fixed native D3 score mismatch"
                );
            }
            println!(
                "NWL23 native fixed actor agrees with the reference on all 128 common deals per move"
            );
            checked_routing = true;
        }
        if checked_routing && states.iter().all(|&n| n > 0) {
            let dropped = cutoff::search_d3(
                kwg,
                klv,
                &view,
                candidates,
                deal,
                Instant::now(),
                1,
                &workers,
                |_, _| panic!("expired search invoked scorer"),
            );
            assert_eq!(dropped.rounds, 0);
            println!(
                "NWL23 D3 row parity / settled MP / empty bypass counts {states:?}, expired rounds {}",
                dropped.rounds
            );
            return Ok(());
        }
    }
    Err("missing D3 branch types".into())
}

/// Independent completed continuations per training row. Row order follows
/// the authenticated pack after its two held-out physical-seed folds are removed.
pub(super) fn continuations(
    base: &Path,
    kwg: &Kwg,
    klv: &Klv,
    path: &Path,
    draws: usize,
) -> Res<()> {
    use crab_core::player::{
        Candidate,
        cutoff::joint::{settle_deal, settle_uniform_refills},
    };
    use rayon::prelude::*;
    use std::io::Write;
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().ok_or("label path")?)?;
    let spread = |s: [i32; 2]| s[0] - s[1];
    let mut write = |start: usize,
                     seeds: &[u64],
                     settle: &(dyn Fn(usize, u64) -> [i32; 2] + Sync)|
     -> Res<()> {
        for (chunk, group) in seeds.chunks(256).enumerate() {
            let batch: Vec<_> = group
                .par_iter()
                .enumerate()
                .map(|(j, &seed)| {
                    let i = chunk * 256 + j;
                    let mut rng = crab_inference::fixture::Rng::new(
                        0x73def081531de0a9
                            ^ (if draws == 4 { 0 } else { 0x27b969688c1d })
                            ^ ((start + i) as u64).rotate_left(32)
                            ^ seed,
                    );
                    (0..draws)
                        .map(|_| settle(i, rng.next()))
                        .collect::<Vec<_>>()
                })
                .collect();
            for draws in batch {
                for scores in draws {
                    for s in scores {
                        tmp.write_all(&s.to_le_bytes())?;
                    }
                }
            }
            if chunk % 32 == 0 {
                println!(
                    "completed {} training parents",
                    start + chunk * 256 + group.len()
                );
            }
        }
        Ok(())
    };
    let leaves: Vec<_> = corpus(base)?
        .into_values()
        .filter(|(seed, _)| super::integrated::fold(*seed) >= 2)
        .collect();
    assert_eq!(leaves.len(), 68908);
    write(
        0,
        &leaves.iter().map(|v| v.0).collect::<Vec<_>>(),
        &|i, seed| {
            leaves[i]
                .1
                .map(|(leaf, _)| spread(settle_uniform_refills(kwg, klv, &leaf, seed)))
        },
    )?;
    let roots: Vec<_> = public_roots(base, kwg)?
        .into_iter()
        .filter(|(seed, _, _)| super::integrated::fold(*seed) >= 2)
        .collect();
    assert_eq!(roots.len(), 50125);
    write(
        leaves.len(),
        &roots.iter().map(|v| v.0).collect::<Vec<_>>(),
        &|i, seed| {
            let (_, view, moves) = &roots[i];
            let candidates = moves.each_ref().map(|(m, _)| Candidate {
                action: m.action,
                score: m.score,
                prior: 0.,
                samples: 0,
                mean: 0.,
            });
            let scores = settle_deal(kwg, klv, view, &candidates, seed);
            [spread(scores[0].2), spread(scores[1].2)]
        },
    )?;
    tmp.persist_noclobber(path)?;
    println!(
        "training continuation digest {}",
        crab_arena::factual::digest(path)?
    );
    Ok(())
}
