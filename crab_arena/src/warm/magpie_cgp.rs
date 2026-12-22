use super::{actor, play};
use crate::{cgp, rack};
use anyhow::{Context, Result, ensure};
use crab_arena::factual::{GRAPH, digest};
use crab_core::{movegen::Kwg, warm};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    io::Write,
    path::{Path, PathBuf},
};

type Id = (u64, u8, u16);
fn id(v: &Value) -> Result<Id> {
    Ok((
        v["seed"].as_u64().context("seed")?,
        v["leg"].as_u64().context("leg")?.try_into()?,
        v["ply"].as_u64().context("ply")?.try_into()?,
    ))
}
fn replay_observations(
    lex: &Kwg,
    path: &Path,
    mut take: impl FnMut(&warm::Row) -> bool,
    mut use_cgp: impl FnMut(&warm::Row, String) -> Result<()>,
) -> Result<()> {
    let rows = warm::read(path)?;
    for game in rows.chunk_by(|a, b| (a.seed, a.leg) == (b.seed, b.leg)) {
        let first = &game[0];
        let mut g = warm::opening(first.seed, first.leg, first.policy == warm::KLV)?;
        for r in game {
            if take(r) {
                let o = g.observation(actor(r.seat as usize));
                ensure!(
                    o.public.turn == usize::from(r.seat)
                        && r.rack == o.own.rack
                        && r.scores
                            == [
                                o.public.scores[o.public.turn] as i16,
                                o.public.scores[1 - o.public.turn] as i16
                            ]
                );
                use_cgp(r, cgp(o.public, &rack(o.own.rack)))?;
            }
            ensure!(play(lex, &mut g, r.action)? == i32::from(r.score));
        }
    }
    Ok(())
}
pub(crate) fn run(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 4,
        "magpie-cohort KWG OLD_LIST NEW_OUTPUT | magpie-cgp-audit KWG FOUNDATION ORACLE_OUT"
    );
    let kwg = Path::new(&args[1]);
    ensure!(digest(kwg)? == GRAPH);
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    if args[0] == "magpie-cohort" {
        let p = Path::new(&args[3]);
        let mut tmp = tempfile::NamedTempFile::new_in(p.parent().context("parent")?)?;
        for source in fs::read_to_string(&args[2])?.lines() {
            replay_observations(
                &lex,
                Path::new(source),
                |r| r.split == 1 && r.policy_eligible && r.bag > 20,
                |r, cgp| {
                    ensure!(r.budget_worlds == 128);
                    writeln!(
                        tmp,
                        "{}",
                        json!({"seed":r.seed,"leg":r.leg,"ply":r.ply,"cgp":cgp,"sim_seed":r.seed*65536+u64::from(r.leg)*256+u64::from(r.ply)})
                    )?;
                    Ok(())
                },
            )?;
        }
        tmp.persist_noclobber(p)?;
        return Ok(());
    }
    let base = Path::new(&args[2]);
    let dir = Path::new(&args[3]);
    let old = base.join("magpie-teacher-v1/roots.jsonl");
    let corrected = dir.join("corrected-historical.jsonl");
    let mut counts = [[0usize; 2]; 2];
    let mut regression = false;
    let mut swapped = 0;
    let originals = fs::read_to_string(&old)?;
    let corrected_text = fs::read_to_string(&corrected)?;
    let mut lines = corrected_text.lines();
    for l in originals.lines() {
        let a: Value = serde_json::from_str(l)?;
        let b: Value = serde_json::from_str(lines.next().context("missing corrected row")?)?;
        let (s, leg, ply) = id(&a)?;
        ensure!(id(&b)? == (s, leg, ply) && b["sim_seed"] == a["sim_seed"]);
        let components = |v: &Value| {
            v["cgp"]
                .as_str()
                .unwrap()
                .split_whitespace()
                .map(str::to_string)
                .collect::<Vec<_>>()
        };
        let ca = components(&a);
        let cb = components(&b);
        ensure!(ca.len() == 4 && cb.len() == 4 && ca[..2] == cb[..2] && ca[3] == cb[3]);
        let (x, y) = cb[2].split_once('/').context("scores")?;
        let seat = usize::from(ply % 2);
        let unequal = x != y;
        counts[seat][usize::from(unequal)] += 1;
        if seat == 1 && unequal {
            ensure!(ca[2] == format!("{y}/{x}"));
            swapped += 1;
        } else {
            ensure!(ca[2] == cb[2]);
        }
        if (s, leg, ply) == (5001108, 0, 5) {
            ensure!(ca[2] == "193/32" && cb[2] == "32/193");
            regression = true;
        }
    }
    ensure!(
        lines.next().is_none()
            && regression
            && counts.iter().all(|c| c[1] > 0)
            && counts.iter().flatten().sum::<usize>() == 4918
    );
    let choices = fs::read_to_string(dir.join("choices.jsonl"))?;
    let inputs: HashMap<Id, String> = choices
        .lines()
        .map(|l| {
            let v: Value = serde_json::from_str(l)?;
            let k = id(&v)?;
            let txt = fs::read_to_string(dir.join(format!("{}.txt", k.0)))?;
            let cmd = txt.lines().next().context("empty transcript")?;
            Ok((
                k,
                cmd.strip_prefix("cgp ")
                    .context("CGP")?
                    .split_once(" -lex ")
                    .context("lex")?
                    .0
                    .into(),
            ))
        })
        .collect::<Result<_>>()?;
    ensure!(inputs.len() == 192);
    let mut checked = [[0usize; 2]; 2];
    let mut matched = 0;
    let fact = base.join("dual-root-v1/manifest.json");
    ensure!(digest(&fact)? == "4524f0caf9f328a9219382c057ea9db0c6e298bbf36a0750803474769ea0690f");
    let m: Value = serde_json::from_slice(&fs::read(fact)?)?;
    let mut files = BTreeMap::<PathBuf, String>::new();
    let grades = base.join("dual-finalists-dev-v1/groups.jsonl");
    ensure!(digest(&grades)? == "4d1d902d6757829b17d44556f66d2be89db783e4b8f9b45868a1218ddbf514a1");
    for l in fs::read_to_string(grades)?.lines() {
        let g: Value = serde_json::from_str(l)?;
        if inputs.contains_key(&id(&g)?) {
            let s = &m["sources"][g["source"].as_u64().unwrap() as usize];
            files.insert(
                s["path"].as_str().unwrap().into(),
                s["sha256"].as_str().unwrap().into(),
            );
        }
    }
    for (p, h) in &files {
        ensure!(digest(p)? == *h);
        replay_observations(
            &lex,
            p,
            |r| inputs.contains_key(&(r.seed, r.leg, r.ply)),
            |r, cgp| {
                ensure!(
                    r.split == 1 && r.policy_eligible && inputs[&(r.seed, r.leg, r.ply)] == cgp
                );
                checked[usize::from(r.seat)][usize::from(r.scores[0] != r.scores[1])] += 1;
                matched += 1;
                Ok(())
            },
        )?;
    }
    ensure!(matched == 192 && checked.iter().all(|c| c[1] > 0));
    let report = json!({"historical_original_sha256":digest(&old)?,"historical_corrected_sha256":digest(&corrected)?,"historical_rows":4918,"historical_swapped":swapped,"historical_seat_by_equal_unequal":counts,"historical_verdict":"old +0.58 pp unsuitable for strength or label decisions; no rerun of old labels","seat_1_regression":{"seed":5001108,"leg":0,"ply":5,"sent":"193/32","correct":"32/193"},"current_transcript_cgps_matching_referee":matched,"current_seat_by_equal_unequal":checked,"current_choices_sha256":digest(&dir.join("choices.jsonl"))?,"current_sources":files});
    let p = dir.join("score-audit.json");
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer_pretty(&mut tmp, &report)?;
    tmp.persist_noclobber(p)?;
    println!("{matched} current CGPs matched, {swapped} historical swapped");
    Ok(())
}
