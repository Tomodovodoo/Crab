use super::{Action, Kwg, Match, Rack, game_with_observer, hash};
use anyhow::{Context, Result, ensure};
use crab_core::{movegen::generate, referee::scalar_board};
use serde::Deserialize;
use std::{
    collections::HashSet,
    fs,
    io::{BufWriter, Write},
    path::Path,
};

#[derive(Deserialize)]
struct Corpus {
    games: Vec<Entry>,
    kwg_sha256: String,
}

#[derive(Deserialize)]
struct Entry {
    game_id: String,
    split: String,
    seed: u64,
    transcript_sha256: String,
    files: Vec<String>,
    actions: usize,
}

fn inputs(manifest: &str, kwg: &str) -> Result<(Corpus, Kwg)> {
    let corpus: Corpus = serde_json::from_slice(&fs::read(manifest)?)?;
    let graph = fs::read(kwg)?;
    ensure!(
        hash(&graph) == corpus.kwg_sha256,
        "wrong lexicon for corpus"
    );
    let lex = Kwg::from_bytes(&graph).map_err(anyhow::Error::msg)?;
    Ok((corpus, lex))
}

fn temp_for(output: &Path) -> Result<tempfile::NamedTempFile> {
    Ok(tempfile::NamedTempFile::new_in(
        output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?)
}

fn choice(
    lex: &Kwg,
    board: &[u8; 225],
    rack: Rack,
    bag: usize,
    played: &Action,
    score: i32,
) -> Result<(usize, usize)> {
    let legal = generate(lex, board, &[rack], bag);
    let index = legal
        .iter()
        .position(|m| m.score == score && Action::try_from(m.action).as_ref() == Ok(played))
        .context("played move or its score differs from scalar generation")?;
    Ok((index, legal.len()))
}

/// Emit one chosen index per position, in single-rack scalar generator order.
pub(super) fn export(manifest: &str, arena: &str, kwg: &str, output: &str) -> Result<()> {
    let (corpus, lex) = inputs(manifest, kwg)?;
    let output = Path::new(output);
    let mut temp = temp_for(output)?;
    let mut total = 0;
    let mut total_actions = 0;
    let mut writer = BufWriter::new(temp.as_file_mut());
    for entry in &corpus.games {
        let (name, game_id) = entry.game_id.rsplit_once('/').context("invalid game ID")?;
        let leg: usize = game_id
            .strip_prefix("game-")
            .context("invalid leg")?
            .parse()?;
        let transcript = fs::read(Path::new(arena).join(name))?;
        ensure!(
            hash(&transcript) == entry.transcript_sha256,
            "transcript mismatch for {name}"
        );
        let pair: Match = serde_json::from_slice(&transcript)?;
        ensure!(
            pair.seed == entry.seed && pair.kwg_sha256 == corpus.kwg_sha256,
            "pair metadata mismatch"
        );
        let game = pair.games.get(leg).context("missing leg")?;
        ensure!(
            leg < 2 && game.expired_actor.is_none(),
            "incomplete corpus game"
        );
        let mut ply = 0;
        let mut actions = 0;
        game_with_observer(
            &pair,
            leg,
            &lex,
            None,
            Some(game),
            |obs, played, score| {
                let (public, rack, bag) = (obs.public, obs.own.rack, obs.bag_size);
                let (index, count) =
                    choice(&lex, &scalar_board(&public.board), rack, bag, played, score)
                        .with_context(|| format!("ply {ply}"))?;
                let file = entry.files.get(ply).context("missing corpus position")?;
                serde_json::to_writer(
                    &mut writer,
                    &serde_json::json!({
                        "file": file, "seed": pair.seed, "leg": leg, "ply": ply,
                        "split": entry.split, "chosen_index": index, "legal_count": count,
                    }),
                )?;
                writeln!(writer)?;
                actions += count;
                ply += 1;
                Ok(())
            },
        )
        .with_context(|| entry.game_id.clone())?;
        ensure!(
            ply == entry.files.len() && actions == entry.actions,
            "{} corpus count mismatch",
            entry.game_id
        );
        total += ply;
        total_actions += actions;
    }
    writer.flush()?;
    drop(writer);
    temp.persist_noclobber(output)?;
    println!(
        "{} games, {total} chosen actions, {total_actions} legal rows -> {}",
        corpus.games.len(),
        output.display()
    );
    Ok(())
}

pub(super) fn training_rows(
    manifest: &str,
    kwg: &str,
    output: &str,
    pairs: &[String],
) -> Result<()> {
    let (corpus, lex) = inputs(manifest, kwg)?;
    let mut seeds: HashSet<_> = corpus.games.iter().map(|g| g.seed).collect();
    let mut temp = temp_for(Path::new(output))?;
    let mut writer = BufWriter::new(temp.as_file_mut());
    let mut positions = 0;
    let mut legal_rows = 0;
    for path in pairs {
        let pair: Match = serde_json::from_slice(&fs::read(path)?)?;
        ensure!(
            seeds.insert(pair.seed),
            "seed {} already appears in training or the reference corpus",
            pair.seed
        );
        ensure!(
            pair.kwg_sha256 == corpus.kwg_sha256 && pair.games.len() == 2,
            "{path}: missing leg or different lexicon"
        );
        for (leg, game) in pair.games.iter().enumerate() {
            ensure!(game.expired_actor.is_none(), "{path}: game expired");
            let mut ply = 0;
            game_with_observer(
                &pair,
                leg,
                &lex,
                None,
                Some(game),
                |obs, played, score| {
                    let (p, rack, bag) = (obs.public, obs.own.rack, obs.bag_size);
                    let board = scalar_board(&p.board);
                    let (index, count) = choice(&lex, &board, rack, bag, played, score)
                        .with_context(|| format!("{path} leg {leg} ply {ply}"))?;
                    serde_json::to_writer(
                        &mut writer,
                        &serde_json::json!({
                            "seed": pair.seed, "leg": leg, "ply": ply, "split": "train",
                            "board": board.as_slice(), "rack": rack, "bag": bag,
                            "scores": [p.scores[p.turn], p.scores[1-p.turn]], "scoreless": p.scoreless,
                            "chosen_index": index, "legal_count": count,
                        }),
                    )?;
                    writeln!(writer)?;
                    ply += 1;
                    legal_rows += count;
                    Ok(())
                },
            )?;
            positions += ply;
        }
    }
    writer.flush()?;
    drop(writer);
    temp.persist_noclobber(output)?;
    println!(
        "{} training games, {positions} decisions across {legal_rows} legal rows -> {output}",
        pairs.len() * 2
    );
    Ok(())
}
