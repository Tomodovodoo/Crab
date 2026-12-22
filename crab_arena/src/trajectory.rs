//! Export public afterboards with referee-settled targets from external arena games.
use super::{Kwg, Match, game_with_observer, hash, strong_mode};
use anyhow::{Context, Result, ensure};
use crab_arena::factual;
use crab_core::{player::View, warm::ObserverRow};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    io::{BufWriter, Write},
    path::Path,
};

pub(super) fn export(
    kwg: &str,
    foundation: &str,
    list: &str,
    output: &str,
    confirmation: bool,
) -> Result<()> {
    let bytes = fs::read(kwg)?;
    ensure!(hash(&bytes) == factual::GRAPH, "expected NWL23");
    let lex = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    let dest = Path::new(output);
    ensure!(!dest.exists(), "output exists");
    let tmp = tempfile::tempdir_in(dest.parent().context("output parent")?)?;
    // A release pins exactly one transcript per physical deal.
    let mut matches = BTreeMap::new();
    let catalog = fs::read_to_string(list)?;
    let mut lines = catalog.lines();
    ensure!(
        lines.next() == Some("sha256\tfoundation_path"),
        "invalid source catalog"
    );
    for line in lines {
        let (digest, path) = line
            .split_once('\t')
            .context("expected digest and transcript")?;
        let bytes = fs::read(Path::new(foundation).join(path))?;
        ensure!(hash(&bytes) == digest, "transcript digest changed: {path}");
        let m: Match = serde_json::from_slice(&bytes)?;
        ensure!(
            m.kwg_sha256 == factual::GRAPH
                && m.games.len() == 2
                && m.args.get(10).is_some_and(|s| strong_mode(s))
                && m.players
                    .iter()
                    .any(|s| matches!(s.as_str(), "magpie" | "macondo"))
        );
        let clock = m.clock_ns.min(m.second_clock_ns.unwrap_or(m.clock_ns));
        ensure!(
            clock
                >= if confirmation {
                    10_000_000_000
                } else {
                    12_000_000_000
                }
        );
        ensure!(
            matches.insert(m.seed, (digest, path, m)).is_none(),
            "duplicate deal seed"
        );
    }
    ensure!(!matches.is_empty(), "empty source catalog");

    let mut sources = Vec::new();
    let mut parts = serde_json::Map::new();
    let names: &[&str] = if confirmation {
        &["confirm"]
    } else {
        &["train", "dev", "test"]
    };
    for (k, &name) in names.iter().enumerate() {
        let file = tmp.path().join(format!("{name}.rows"));
        let mut w = BufWriter::new(fs::File::create(&file)?);
        let (mut rows, mut games, mut expired) = (0usize, 0usize, 0usize);
        for (&seed, (digest, path, m)) in &matches {
            if !confirmation && (seed % 10).saturating_sub(7) != k as u64 {
                continue;
            }
            let source = sources.len().try_into()?;
            sources.push(json!({"seed":seed,"sha256":digest,"path":path,"players":m.players,"clock_ns":m.clock_ns,"second_clock_ns":m.second_clock_ns,"cap_ms":m.cap_ms}));
            for (leg, g) in m.games.iter().enumerate() {
                if g.expired_actor.is_some() {
                    expired += 1;
                    continue;
                }
                let mut ply = 0;
                game_with_observer(m, leg, &lex, None, Some(g), |obs, mv, score| {
                    let v = View::of(obs);
                    let seat = obs.public.turn;
                    let spread: i16 = (g.score[seat] - g.score[1 - seat]).try_into()?;
                    let r = ObserverRow {
                        seed,
                        leg: leg.try_into()?,
                        ply,
                        seat: seat.try_into()?,
                        to_move: true,
                        board: v.board,
                        rack: v.rack,
                        unseen: v.unseen,
                        bag: obs.bag_size.try_into()?,
                        opponent_rack_size: v.opponent_rack_size.try_into()?,
                        scoreless: v.scoreless,
                        scores: [v.scores[0].try_into()?, v.scores[1].try_into()?],
                        chosen: Some((super::warm::scalar(mv), score.try_into()?)),
                        spread,
                        wdl: spread.signum() as i8,
                        policy_eligible: false,
                        policy: 255,
                        endgame_exact: false,
                        fork_ply: None,
                        series: [0; 2],
                        split: k as u8,
                        budget_worlds: 0,
                        heatmap: None,
                    };
                    w.write_all(&factual::encode(&r, source)?)?;
                    ply += 1;
                    rows += 1;
                    Ok(())
                })
                .with_context(|| format!("{path} leg {leg}"))?;
                games += 1;
            }
        }
        w.flush()?;
        drop(w);
        parts.insert(name.into(),json!({"rows":rows,"settled_games":games,"expired_games":expired,"sha256":factual::digest(&file)?}));
    }
    let manifest = json!({"schema":"strong-trajectory-v1","kwg":factual::GRAPH,"width":factual::WIDTH,"sources":sources,"splits":parts});
    fs::write(
        tmp.path().join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    fs::rename(tmp.path(), dest)?;
    println!("{}", manifest["splits"]);
    Ok(())
}
