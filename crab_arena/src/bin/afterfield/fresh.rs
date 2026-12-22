//! Choose from the whole legal field before opening the independent settlement tape.
use super::*;
use crab_arena::cf_shard::Key;
use crab_core::player::{Choice, cutoff};
use sha2::{Digest, Sha256};
use std::time::Duration;
#[path = "fresh_admission.rs"]
pub(super) mod admission;
#[path = "balanced.rs"]
pub(super) mod balanced;
#[path = "reply_access.rs"]
pub(super) mod reply_access;

const ROOTS: usize = 96;
const WORLDS: usize = 64;
const CALIBRATION_STRIDE: usize = 4;
const CALIBRATION_WORLDS: usize = 64;

fn positions(factual_dir: &Path, earlier: &Path) -> Result<Vec<factual::Record>> {
    let mut used = HashSet::new();
    let plan = searched_root::read(earlier, |g| {
        used.insert(g.seed);
        Ok(())
    })?;
    ensure!(
        plan["split"] == "dev"
            && plan["factual"] == factual::digest(&factual_dir.join("manifest.json"))?
    );
    let mut seeds = BTreeMap::new();
    factual::read(factual_dir, "dev", |r| {
        if r.eligible
            && (8..86).contains(&r.input.bag)
            && r.input.scoreless < 5
            && !used.contains(&r.seed)
        {
            let key = Sha256::digest(format!(
                "afterfield-fresh/position/{}/{}/{}",
                r.seed, r.leg, r.ply
            ));
            let slot = seeds.entry(r.seed).or_insert_with(|| (key, None));
            if slot.1.is_none() || key < slot.0 {
                *slot = (key, Some(r));
            }
        }
        Ok(())
    })?;
    let mut rows = seeds
        .into_values()
        .filter_map(|(_, r)| r)
        .collect::<Vec<_>>();
    rows.sort_by_cached_key(|r| Sha256::digest(format!("afterfield-fresh/deal/{}", r.seed)));
    ensure!(rows.len() >= ROOTS);
    rows.truncate(ROOTS);
    Ok(rows)
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Pick {
    seed: u64,
    identity: [u8; 32],
    bag: u8,
    moves: [Key; 2], // incumbent, challenger
    scores: [i32; 2],
    elapsed_ms: [u64; 2],
    native_worlds: [u64; 2],
    terminal_worlds: u64,
    legal: usize,
    ranked: usize,
    reply_rows: usize,
    empty_entries: usize,
    unresolved_entries: usize,
    checkpoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    coverage: Option<Coverage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    calibration: Option<Calibration>,
}
#[derive(serde::Serialize, serde::Deserialize)]
struct Calibration {
    runner: Key,
    runner_score: i32,
    predicted: [f64; 2],
    counts: [u64; 2],
}
#[derive(serde::Serialize, serde::Deserialize)]
struct Coverage {
    value: u64,
    settled: u64,
    native_bypass: u64,
    guard_worlds: u64,
    guard_additions: usize,
    native_fallback: bool,
}
struct Trial {
    seed: u64,
    input: factual::Input,
}
#[derive(serde::Deserialize)]
struct PublicView {
    board: Vec<u8>,
    rack: [u8; 27],
    unseen: [u8; 27],
    scores: [i16; 2],
    opponent_count: u8,
    scoreless: u8,
}
#[derive(serde::Deserialize)]
struct Prefix {
    seed: u64,
    view: PublicView,
}

pub(super) fn registered(
    mode: &str,
    kwg: &Path,
    klv: &Path,
    model_or_picks: &Path,
    registration: &Path,
    output: &Path,
) -> Result<()> {
    evaluate(
        mode,
        kwg,
        klv,
        model_or_picks,
        registered_trials(kwg, klv, registration)?,
        output,
        128,
    )
}

fn registered_trials(kwg: &Path, klv: &Path, registration: &Path) -> Result<Vec<Trial>> {
    let plan: serde_json::Value = serde_json::from_slice(&fs::read(registration)?)?;
    ensure!(
        (plan["schema"] == "afterfield-decision-panel-v1"
            || plan["schema"] == "afterfield-stratified-panel-v1")
            && plan["kwg"] == factual::digest(kwg)?
            && plan["klv"] == factual::digest(klv)?
            && plan["worlds"] == 128
            && plan["grant_ms"] == 1000
            && plan["calibration"]["stride"] == CALIBRATION_STRIDE
            && plan["calibration"]["worlds"] == CALIBRATION_WORLDS
    );
    let file = registration
        .parent()
        .context("registration directory")?
        .join(plan["file"].as_str().context("prefix file")?);
    ensure!(plan["sha256"] == factual::digest(&file)?);
    let mut seeds = HashSet::new();
    let mut ids = HashSet::new();
    let mut trials = vec![];
    for line in fs::read_to_string(file)?.lines() {
        let p: Prefix = serde_json::from_str(line)?;
        let v = p.view;
        let board = v
            .board
            .try_into()
            .map_err(|_| anyhow::anyhow!("board dimensions"))?;
        let mut unseen = [0u8; 27];
        for t in crab_inference::fixture::unseen(&board, &v.rack) {
            unseen[usize::from(t)] += 1;
        }
        ensure!(
            v.unseen == unseen && v.opponent_count <= 7 && v.scoreless < 5 && seeds.insert(p.seed)
        );
        let bag: u8 = unseen
            .iter()
            .sum::<u8>()
            .checked_sub(v.opponent_count)
            .context("opponent rack exceeds unseen pool")?;
        ensure!((8..86).contains(&bag));
        let input = factual::Input {
            board,
            rack: v.rack,
            unseen,
            scores: v.scores,
            bag,
            opponent_count: v.opponent_count,
            scoreless: v.scoreless,
        };
        ensure!(ids.insert(input.identity()));
        trials.push(Trial {
            seed: p.seed,
            input,
        });
    }
    ensure!(plan["roots"] == trials.len());
    if plan["schema"] == "afterfield-stratified-panel-v1" {
        ensure!(trials.len() == 192);
        for band in [8..15, 15..31, 31..86] {
            ensure!(
                trials
                    .iter()
                    .filter(|r| band.contains(&r.input.bag))
                    .count()
                    == 64
            );
        }
    } else {
        ensure!(trials.len() == 512);
    }
    Ok(trials)
}

pub(super) fn run(
    mode: &str,
    kwg: &Path,
    leaves: &Path,
    path: &Path,
    factual: &Path,
    earlier: &Path,
    output: &Path,
) -> Result<()> {
    ensure!(factual::digest(kwg)? == factual::GRAPH);
    let plan: serde_json::Value = serde_json::from_slice(&fs::read(earlier.join("plan.json"))?)?;
    ensure!(plan["klv"] == factual::digest(leaves)?);
    let trials = positions(factual, earlier)?
        .into_iter()
        .map(|r| Trial {
            seed: r.seed,
            input: r.input,
        })
        .collect();
    evaluate(mode, kwg, leaves, path, trials, output, WORLDS)
}
fn evaluate(
    mode: &str,
    kwg: &Path,
    leaves: &Path,
    path: &Path,
    records: Vec<Trial>,
    output: &Path,
    worlds: usize,
) -> Result<()> {
    ensure!(factual::digest(kwg)? == factual::GRAPH);
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let hash = factual::digest(path)?;
    let threads = if mode.ends_with("picks") {
        12
    } else {
        std::thread::available_parallelism()?.get()
    };
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    if mode.ends_with("picks") {
        let seeds = records.iter().map(|r| r.seed).collect::<Vec<_>>();
        let parts = if mode == "registered-cutoff-picks" {
            let mut key = Sha256::new();
            key.update(b"afterfield-registered-decision-v1");
            key.update(hash.as_bytes());
            key.update(factual::digest(&std::env::current_exe()?)?);
            for r in &records {
                key.update(r.seed.to_le_bytes());
                key.update(r.input.identity());
            }
            Some(grades::Parts::new(
                output,
                &format!("{:x}", key.finalize()),
            )?)
        } else {
            None
        };
        let mut out = if parts.is_none() {
            Some(BufWriter::new(fs::File::create_new(output)?))
        } else {
            None
        };
        let mut net = if matches!(mode, "fresh-cutoff-picks" | "registered-cutoff-picks") {
            searched_root::afterfield::Scorer::load_cutoff(path)?
        } else {
            searched_root::afterfield::Scorer::load_terminal(path)?
        };
        for (i, r) in records.into_iter().enumerate() {
            if let Some(ref parts) = parts {
                if parts.done(i) {
                    continue;
                }
                if parts.paused() {
                    return Ok(());
                }
            }
            let v = r.input.view();
            let mut choices: [Option<Choice>; 2] = [None, None];
            let mut elapsed_ms = [0; 2];
            let mut work = searched_root::afterfield::Work::default();
            let seed = r.seed ^ 0x667265736875;
            for j in [i % 2, 1 - i % 2] {
                let start = Instant::now();
                let end = start + Duration::from_secs(1);
                choices[j] = Some(if j == 0 {
                    cutoff::search_deep(&lex, &klv, &v, seed, end, u64::MAX, &workers)
                } else {
                    let (c, w) = net.search(&lex, &klv, &v, seed, end, u64::MAX, &workers)?;
                    work = w;
                    c
                });
                elapsed_ms[j] = start.elapsed().as_millis() as u64;
            }
            let c = choices.map(Option::unwrap);
            let calibration = if mode == "registered-cutoff-picks"
                && i % CALIBRATION_STRIDE == 0
                && work.corrected > 0
            {
                let winner = c[1]
                    .candidates
                    .iter()
                    .find(|a| a.action == c[1].action && a.samples > 0);
                let runner = c[1]
                    .candidates
                    .iter()
                    .find(|a| a.action != c[1].action && a.samples > 0);
                winner.zip(runner).map(|(a, b)| Calibration {
                    runner: b.action.into(),
                    runner_score: b.score,
                    predicted: [a.mean, b.mean],
                    counts: [a.samples, b.samples],
                })
            } else {
                None
            };
            let pick = Pick {
                seed: r.seed,
                identity: r.input.identity(),
                bag: r.input.bag,
                moves: c.each_ref().map(|a| a.action.into()),
                scores: c.each_ref().map(|a| a.score),
                elapsed_ms,
                native_worlds: c.each_ref().map(|a| a.rounds),
                terminal_worlds: work.corrected,
                legal: work.legal,
                ranked: work.root_rows,
                reply_rows: work.reply_rows,
                empty_entries: work.empty_entries,
                unresolved_entries: work.unresolved_entries,
                checkpoint: hash.clone(),
                coverage: mode.contains("cutoff").then_some(Coverage {
                    value: work.committed_neural,
                    settled: work.committed_settlements,
                    native_bypass: work.native_bypasses,
                    guard_worlds: work.native_guard_worlds,
                    guard_additions: work.native_guard_additions,
                    native_fallback: work.native_guard_fallback,
                }),
                calibration,
            };
            if let Some(parts) = &parts {
                parts.save(i, &serde_json::to_value(&pick)?)?;
            }
            if let Some(out) = &mut out {
                serde_json::to_writer(&mut *out, &pick)?;
                writeln!(out)?;
            }
        }
        if let Some(parts) = parts {
            parts.publish(&seeds)?;
        }
        if let Some(mut out) = out {
            out.flush()?;
        }
    } else {
        let parts = grades::Parts::new(output, &hash)?;
        let seeds = records.iter().map(|r| r.seed).collect::<Vec<_>>();
        let source = fs::read_to_string(path)?;
        let picks = source
            .lines()
            .map(serde_json::from_str::<Pick>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        ensure!(
            picks.len() == records.len()
                && picks.iter().all(|r| r.checkpoint == picks[0].checkpoint)
        );
        for (i, (r, pick)) in records.into_iter().zip(picks).enumerate() {
            if parts.done(i) {
                continue;
            }
            if parts.paused() {
                return Ok(());
            }
            ensure!(
                r.seed == pick.seed
                    && r.input.identity() == pick.identity
                    && r.input.bag == pick.bag
            );
            let v = r.input.view();
            let legal = generate(&lex, &v.board, &[v.rack], usize::from(r.input.bag));
            let mut pair = vec![];
            for (key, score) in pick.moves.iter().zip(pick.scores) {
                let m = legal
                    .iter()
                    .find(|m| Key::from(m.action) == *key && m.score == score)
                    .context("frozen action absent")?;
                pair.push(Candidate {
                    action: m.action,
                    score: m.score,
                    prior: 0.,
                    mean: 0.,
                    samples: 0,
                });
            }
            let mut grades = vec![];
            if pair[0].action != pair[1].action {
                let mut rng = StdRng::from_seed(
                    Sha256::digest([b"afterfield-fresh/grade".as_slice(), &pick.identity].concat())
                        .into(),
                );
                let seeds = (0..worlds).map(|_| rng.next_u64()).collect::<Vec<_>>();
                grades = grades::spreads(&lex, &klv, &v, &pair, [0, 1], &seeds, &workers)?;
            }
            let mut result = json!({"seed":r.seed,"identity":pick.identity,"picks_sha256":hash,"agreement":pair[0].action==pair[1].action,"spreads":grades});
            if let Some(coverage) = &pick.coverage {
                result["bag"] = json!(pick.bag);
                result["coverage"] = json!(coverage);
            }
            if mode == "registered-cutoff-grades" && i % CALIBRATION_STRIDE == 0 {
                result["cutoff_worlds"] = json!(pick.terminal_worlds);
                ensure!(
                    pick.calibration.is_some() || pick.terminal_worlds == 0 || legal.len() == 1,
                    "missing selected and runner-up pair from a completed cutoff wave"
                );
                result["legal"] = json!(legal.len());
            }
            if let Some(cal) = &pick.calibration {
                ensure!(
                    mode == "registered-cutoff-grades"
                        && i % CALIBRATION_STRIDE == 0
                        && cal.counts.iter().all(|&n| n > 0)
                        && cal.predicted.iter().all(|p| (0.0..=1.0).contains(p))
                );
                let runner = legal
                    .iter()
                    .find(|m| Key::from(m.action) == cal.runner && m.score == cal.runner_score)
                    .context("frozen runner absent")?;
                ensure!(runner.action != pair[1].action);
                let rivals = [
                    pair[1].clone(),
                    Candidate {
                        action: runner.action,
                        score: runner.score,
                        samples: 0,
                        mean: 0.,
                        prior: 0.,
                    },
                ];
                let mut rng = StdRng::from_seed(
                    Sha256::digest(
                        [
                            b"square-cutoff/selected-calibration".as_slice(),
                            &pick.identity,
                        ]
                        .concat(),
                    )
                    .into(),
                );
                let deals = (0..CALIBRATION_WORLDS)
                    .map(|_| rng.next_u64())
                    .collect::<Vec<_>>();
                let ends = grades::spreads(&lex, &klv, &v, &rivals, [0, 1], &deals, &workers)?;
                result["calibration"] =
                    json!({"predicted":cal.predicted,"counts":cal.counts,"spreads":ends});
            }
            parts.save(i, &result)?;
        }
        parts.publish(&seeds)?;
    }
    Ok(())
}
