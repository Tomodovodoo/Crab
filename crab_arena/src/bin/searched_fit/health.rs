//! Paired forecasts on whole held-out games. Both views use exactly the same
//! nonterminal played rows. Labels here are raw settlements, including on games
//! that also supply exact empty-bag proofs to the trainer.
use super::*;
use crab_arena::draw_returns::pack_public;
use sha2::{Digest, Sha256};
use std::io::{BufWriter, Write};

#[derive(Deserialize)]
struct Panel {
    schema: String,
    games: Vec<Game>,
}

#[derive(Deserialize)]
struct Game {
    dir: PathBuf,
    source: u64,
    rows_sha256: String,
}

fn holdout(source: u64) -> bool {
    let digest = Sha256::digest(format!("continuous-split:{source}"));
    u32::from_be_bytes(digest[..4].try_into().unwrap()) % 100 < 5
}

#[derive(Deserialize)]
struct Turn {
    seed: u64,
    ply: u16,
    seat: u8,
    bag: u8,
    action: Option<serde::de::IgnoredAny>,
    terminal_spread: Option<i32>,
    exact_spread: Option<i32>,
    proof_seat: Option<u8>,
}

/// Check the result independently of the played rows. Both the settlement
/// and the proof sentinel use the final side to move as their reference.
fn settled_spread(turns: &[Turn], seed: u64) -> Result<i32> {
    let (end, decisions) = turns.split_last().context("missing settlement")?;
    for (ply, t) in turns.iter().enumerate() {
        ensure!(
            t.seed == seed && usize::from(t.ply) == ply && usize::from(t.seat) == ply % 2,
            "wrong game or ply"
        );
    }
    ensure!(
        end.action.is_none() && decisions.iter().all(|t| t.action.is_some()),
        "incomplete turn log"
    );
    let z = match (end.terminal_spread, end.exact_spread) {
        (Some(z), None) => z,
        (None, Some(z)) if end.bag == 0 && end.proof_seat == Some(end.seat) => z,
        _ => anyhow::bail!("missing or ambiguous game result"),
    };
    Ok(if end.seat == 0 { z } else { -z })
}

fn rows(game: &Game) -> Result<Vec<OutcomeRecord>> {
    let manifest: Value = serde_json::from_slice(&fs::read(game.dir.join("manifest.json"))?)?;
    ensure!(
        manifest["schema"] == crate::CONTINUOUS_SCHEMA
            && manifest["entry"].is_null()
            && manifest["actor_pair_sha256"].is_null()
            && manifest["seed"] == game.source
            && manifest["rows_sha256"] == game.rows_sha256
            && holdout(game.source),
        "expected frozen continuous whole-game holdout"
    );
    // game_rows also checks the actual file digest, KWG and KLV.
    let (mut rows, _) = game_rows(&game.dir, None)?;
    let tape = fs::read(game.dir.join("turns.jsonl"))?;
    ensure!(
        manifest["turns_sha256"] == format!("{:x}", Sha256::digest(&tape)),
        "turn digest mismatch"
    );
    let turns = serde_json::Deserializer::from_slice(&tape)
        .into_iter::<Turn>()
        .collect::<Result<Vec<_>, _>>()?;
    let result = settled_spread(&turns, game.source)?;
    ensure!(
        rows.iter()
            .filter(|r| r.root_bag >= 2)
            .map(|r| (r.root_ply, r.root_bag))
            .eq(turns
                .iter()
                .filter(|t| t.action.is_some() && t.bag >= 2)
                .map(|t| (t.ply, t.bag))),
        "missing or extra played afterstate"
    );
    rows.retain(|r| r.root_bag >= 2 && r.row.scoreless < 6);
    let first = rows.first().context("no public rows")?;
    ensure!(first.root_ply == 0 && first.root_seat == 0);
    for r in &mut rows {
        ensure!(
            r.seed == game.source
                && u16::from(r.root_seat) == r.root_ply % 2
                && r.row.ply == r.root_ply + 1
                && r.final_spread == if r.root_seat == 0 { result } else { -result },
            "inconsistent source, orientation or outcome"
        );
        r.exact_spread = None;
    }
    Ok(rows)
}

pub(crate) fn run(
    kwg: &Path,
    klv: &Path,
    panel_path: &Path,
    score: Option<(&Path, &Path)>,
) -> Result<()> {
    let (k, l) = assets(kwg, klv)?;
    let bytes = fs::read(panel_path)?;
    let panel: Panel = serde_json::from_slice(&bytes)?;
    ensure!(
        panel.schema == "raw-game-panel-v1"
            && !panel.games.is_empty()
            && panel.games.windows(2).all(|g| g[0].source < g[1].source),
        "expected ordered, distinct sources"
    );
    let records: Vec<_> = panel
        .games
        .par_iter()
        .map(|g| rows(g).with_context(|| g.dir.display().to_string()))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    let mut samples = pack(&records, &k, &l, false)?;
    let public = records
        .par_iter()
        .map(|r| {
            pack_public(&r.row, false, &k, &l, r.root_bag)?
                .with_context(|| format!("no chooser input at {}/{}", r.seed, r.root_ply))
        })
        .collect::<Result<Vec<_>>>()?;
    let hash = format!("{:x}", Sha256::digest(&bytes));
    let Some((checkpoint, out)) = score else {
        println!(
            "{}",
            json!({"panel_sha256":hash,"games":panel.games.len(),"rows":samples.len()})
        );
        return Ok(());
    };
    ensure!(!out.exists(), "use a new forecast directory");
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = tempfile::Builder::new()
        .prefix(".raw-health-")
        .tempdir_in(parent)?;
    let checkpoint_sha = factual::digest(checkpoint)?;
    let mut net = load_net(checkpoint)?;
    let mut cutoff = Vec::new();
    let cutoff_metrics = metrics_rows(&mut net, &samples, Some(&mut cutoff))?;
    for (sample, input) in samples.iter_mut().zip(public) {
        sample.arm.inputs[0] = input;
    }
    let mut reply = Vec::new();
    let reply_metrics = metrics_rows(&mut net, &samples, Some(&mut reply))?;
    ensure!(cutoff.len() == records.len() && reply.len() == records.len());
    let path = tmp.path().join("rows.jsonl");
    let mut writer = BufWriter::new(fs::File::create(&path)?);
    for ((r, a), b) in records.iter().zip(cutoff).zip(reply) {
        let expected = (r.seed, r.root_bag, r.final_spread);
        ensure!((a.0, a.1, a.2) == expected && (b.0, b.1, b.2) == expected);
        writeln!(
            writer,
            "{}",
            json!({"source":r.seed, "ply":r.root_ply, "bag":r.root_bag,
                   "target":match_points(r.final_spread), "cutoff":a.3, "reply":b.3})
        )?;
    }
    writer.flush()?;
    drop(writer);
    ensure!(
        factual::digest(checkpoint)? == checkpoint_sha,
        "checkpoint changed during evaluation"
    );
    let report = json!({
        "schema":"raw-game-forecasts-v1", "checkpoint_sha256":checkpoint_sha, "panel_sha256":hash,
        "scorer_sha256":factual::digest(&std::env::current_exe()?)?,
        "rows_sha256":factual::digest(&path)?, "rows":records.len(), "games":panel.games.len(),
        "cutoff":cutoff_metrics, "reply":reply_metrics,
        "fp16_sum_groups":crab_inference::spatial::acc16_groups(), "cudnn_conv":net.cudnn_conv()
    });
    fs::write(
        tmp.path().join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    fs::rename(tmp.path(), out)?;
    println!("{report}");
    Ok(())
}
