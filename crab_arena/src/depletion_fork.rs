//! Replay an archived referee and clock prefix and play its suffix
//! with the specified CPU policy. Each arm starts fresh engine processes.
use super::*;
use std::path::Path;

pub(super) fn run(args: &[String]) -> Result<()> {
    let (args, minimum) = match args {
        [args @ .., flag, value] if flag == "--min-bag" => {
            let minimum: usize = value.parse()?;
            ensure!(
                (1..=7).contains(&minimum),
                "expected a minimum bag of 1 through 7"
            );
            (args, minimum)
        }
        _ => (args, 3),
    };
    let [record, leg, selected, output] = args else {
        anyhow::bail!(
            "depletion-fork PAIR LEG crab-deep|crab-deep-depletion|crab-deep-drain-proof OUTPUT [--min-bag N]"
        )
    };
    ensure!(
        matches!(
            selected.as_str(),
            "crab-deep" | "crab-deep-depletion" | "crab-deep-drain-proof"
        ),
        "unknown policy"
    );
    let leg: usize = leg.parse()?;
    ensure!(leg < 2, "expected leg 0 or 1");
    let dest = Path::new(output);
    ensure!(!dest.exists(), "fork receipt already exists");
    headroom::pin_worker()?;
    let bytes = fs::read(record)?;
    let source_sha256 = hash(&bytes);
    let mut m: Match = serde_json::from_slice(&bytes)?;
    ensure!(
        m.games.len() == 2
            && m.args.len() >= 12
            && strong_mode(&m.args[10])
            && m.policy_seed.is_some(),
        "expected a recorded strong pair with a policy seed"
    );
    let cpu = m
        .players
        .iter()
        .position(|p| p == "crab-deep")
        .context("missing native Crab")?;
    ensure!(
        matches!(m.players[1 - cpu].as_str(), "macondo" | "magpie"),
        "expected an external opponent"
    );
    let kwg = fs::read(&m.args[2])?;
    ensure!(m.kwg_sha256 == hash(&kwg), "archived KWG differs");
    let lex = Kwg::from_bytes(&kwg).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let e = Engines {
        exe: [fs::canonicalize(&m.args[6])?, fs::canonicalize(&m.args[8])?],
        data: std::path::absolute(&m.args[9])?,
        dir: tempfile::tempdir()?,
    };
    for (path, expected) in e.exe.iter().zip(&m.builds_sha256) {
        ensure!(
            hash(&fs::read(path)?) == *expected,
            "archived external engine or KLV differs"
        );
    }
    let source_game = &m.games[leg];
    game(&m, leg, &lex, None, Some(source_game))?;
    let fork = source_game
        .turns
        .iter()
        .position(|t| t.actor == cpu && (minimum..=7).contains(&t.bag_count));
    let mut clocks = [m.clock_ns, m.second_clock_ns.unwrap_or(m.clock_ns)];
    if let Some(at) = fork {
        for t in &source_game.turns[..at] {
            clocks[t.actor] -= t.elapsed_ns;
        }
    }
    m.players[cpu] = selected.clone();
    let game_out = if let Some(at) = fork {
        let played = game_from_prefix(
            &m,
            leg,
            &lex,
            Some(&e),
            None,
            &source_game.turns[..at],
            |_, _, _| Ok(()),
        )?;
        let src = &source_game.turns[at];
        let turn = played.turns.get(at).context("prefix ended early")?;
        ensure!(
            played.turns[..at] == source_game.turns[..at]
                && src.cgp == turn.cgp
                && src.racks == turn.racks
                && src.actor == turn.actor
                && src.bag_count == turn.bag_count
                && src.budget_ms == turn.budget_ms,
            "state or clock at the fork diverged"
        );
        game(&m, leg, &lex, None, Some(&played))?;
        played
    } else {
        m.games.swap_remove(leg)
    };
    let receipt = serde_json::json!({
        "source_sha256":source_sha256,"source":record,"leg":leg,"first_eligible_ply":fork,
        "remaining_ns_by_actor":fork.map(|_|clocks),"players":m.players,"seed":m.seed,"policy_seed":m.policy_seed,
        "source_build":m.crab_exe_sha256,"fork_build":hash(&fs::read(env::current_exe()?)?),
        "game":game_out,
    });
    let parent = dest
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut f = tempfile::NamedTempFile::new_in(parent)?;
    serde_json::to_writer(&mut f, &receipt)?;
    f.as_file().sync_all()?;
    f.persist_noclobber(dest)?;
    Ok(())
}
