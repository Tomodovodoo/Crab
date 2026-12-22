//! Ask an external engine for its move at every recorded Crab turn in a bag
//! range, with the budget Crab was granted on that turn. Measurement only:
//! the archived game is replayed on the referee and nothing is played live.
use super::*;

pub(super) fn run(args: &[String]) -> Result<()> {
    let [engine, exe, data, threads, low, high, pairs @ ..] = args else {
        anyhow::bail!("decision-survey magpie|macondo EXE DATA THREADS MIN_BAG MAX_BAG PAIRS...")
    };
    ensure!(matches!(engine.as_str(), "magpie" | "macondo") && !pairs.is_empty());
    let threads: usize = threads.parse()?;
    let (low, high): (usize, usize) = (low.parse()?, high.parse()?);
    ensure!(
        low >= 8 && low <= high,
        "the survey covers bags of 8 or more"
    );
    let dir = tempfile::tempdir()?;
    let mut shell = search::Search::start(
        engine,
        &fs::canonicalize(exe)?,
        &std::path::absolute(data)?,
        dir.path(),
        threads,
        true,
    )?;
    for path in pairs {
        let raw = fs::read(path)?;
        let m: Match = serde_json::from_slice(&raw)?;
        let kwg = fs::read(&m.args[2])?;
        ensure!(m.kwg_sha256 == hash(&kwg), "archived KWG differs");
        let lex = Kwg::from_bytes(&kwg).map_err(anyhow::Error::msg)?;
        let cpu = m
            .players
            .iter()
            .position(|p| p.starts_with("crab"))
            .context("missing Crab")?;
        for (leg, game) in m.games.iter().enumerate() {
            let mut ply = 0usize;
            game_with_observer(&m, leg, &lex, None, Some(game), |obs, played, score| {
                let turn = &game.turns[ply];
                ply += 1;
                if turn.actor != cpu || !(low..=high).contains(&turn.bag_count) {
                    return Ok(());
                }
                ensure!(
                    obs.bag_size == turn.bag_count,
                    "replay differs from transcript"
                );
                let ms = turn.budget_ms.context("missing budget")?;
                let mode = external_mode("strong", engine, turn.bag_count, ms);
                let start = Instant::now();
                let deadline = start + Duration::from_millis(ms) + Duration::from_secs(10);
                let row = shell
                    .choose(&turn.cgp, turn.bag_count, None, ms, mode, deadline)?
                    .context("probe exceeded watchdog")?;
                let elapsed = start.elapsed().as_millis();
                let (mv, s) = action(&row, &obs.public.board, false)?;
                println!(
                    "{}",
                    serde_json::json!({"seed": m.seed, "leg": leg, "ply": ply - 1,
                    "bag": turn.bag_count, "budget_ms": ms, "elapsed_ms": elapsed, "mode": mode,
                    "crab": turn.row.as_deref().and_then(|r| r.split(" [").next()),
                    "rival": row, "agree": mv == *played && s == score,
                    "crab_score": score, "rival_score": s})
                );
                Ok(())
            })?;
        }
    }
    Ok(())
}
