//! One common-world forked suffix at a recorded Crab turn. The archived
//! referee and clock prefix is replayed, the hidden tiles are redealt from the
//! mover's information with WORLD, Crab's turn is the archived move, a given
//! row, or a fresh live choice, and both engines then play to settlement.
use super::*;
use std::path::Path;

pub(super) fn run(args: &[String]) -> Result<()> {
    let [record, leg, ply, world, threads, arm, output] = args else {
        anyhow::bail!(
            "decision-fork PAIR LEG PLY WORLD THREADS fresh|archived|rival-seat|rival-seat-matched|best-nonpass|player=NAME|ROW_WITH_UNDERSCORES OUTPUT"
        )
    };
    let (leg, ply, world, threads): (usize, usize, u64, usize) =
        (leg.parse()?, ply.parse()?, world.parse()?, threads.parse()?);
    ensure!(leg < 2 && (1..=12).contains(&threads));
    let dest = Path::new(output);
    ensure!(!dest.exists(), "fork receipt already exists");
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
        matches!(m.players[1 - cpu].as_str(), "macondo" | "macondo-ml" | "magpie"),
        "expected an external opponent"
    );
    let kwg = fs::read(&m.args[2])?;
    ensure!(m.kwg_sha256 == hash(&kwg), "archived KWG differs");
    let lex = Kwg::from_bytes(&kwg).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let mut e = Engines {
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
    m.args[11] = format!("{threads}/{threads}");
    // rival-seat: the opponent's engine and profile play Crab's seat from the
    // fork on. Crab's index, clock and scoring are unchanged.
    // rival-seat-matched also lowers that seat's clock at the fork to what the
    // opponent had left at the same point, so a gain cannot come from time.
    let rival_seat = matches!(arm.as_str(), "rival-seat" | "rival-seat-matched");
    if rival_seat {
        e.exe[cpu] = e.exe[1 - cpu].clone();
        m.players[cpu] = m.players[1 - cpu].clone();
    }
    // player=NAME: a Crab variant chooses freshly in Crab's seat from the fork on.
    if let Some(name) = arm.strip_prefix("player=") {
        let name = resolve_player(name);
        ensure!(name.starts_with("crab-deep"), "expected a native Crab variant");
        m.players[cpu] = name;
    }
    let source = &m.games[leg];
    let src = source.turns.get(ply).context("ply absent")?;
    // best-nonpass: today's one-tile ranking at the recorded budget, computed
    // before the fork and not charged; its best placement or exchange by match
    // points, then expected spread, is forced at the fork.
    let best_nonpass = if arm == "best-nonpass" {
        ensure!(src.bag_count == 1, "best-nonpass is defined at bag one");
        let klv = crab_core::klv::Klv::from_bytes(&fs::read(&e.exe[cpu])?).map_err(anyhow::Error::msg)?;
        let mut view = None;
        let mut at = 0usize;
        game_with_observer(&m, leg, &lex, None, Some(source), |obs, _, _| {
            if at == ply {
                view = Some(crab_core::player::View::of(obs));
            }
            at += 1;
            Ok(())
        })?;
        let view = view.context("fork position not replayed")?;
        let budget = Duration::from_millis(src.budget_ms.context("missing budget")?);
        let d = crab_core::player::one_tile::choose_parallel(&lex, &klv, &view, Instant::now() + budget, threads, true);
        let best = d
            .candidates
            .iter()
            .filter(|c| c.action != crab_core::movegen::Action::Pass)
            .max_by(|a, b| a.match_points.total_cmp(&b.match_points).then(a.expected_spread.total_cmp(&b.expected_spread)))
            .context("no evaluated non-pass move")?;
        let score = crab_core::player::shortlist(&lex, &klv, &view, usize::MAX)
            .into_iter()
            .find(|c| c.action == best.action)
            .context("ranked move not legal")?
            .score;
        let row = crab::render_row(best.action, score, "");
        Some((row.split(" [").next().unwrap_or(&row).to_string(), best.match_points, best.expected_spread))
    } else {
        None
    };
    // An empty-bag fork is allowed: with no redeal the hidden racks are the
    // archived ones, and with a redeal they are fully determined anyway.
    ensure!(src.actor == cpu, "expected a Crab turn");
    let forced = match arm.as_str() {
        "fresh" | "rival-seat" | "rival-seat-matched" => None,
        _ if arm.starts_with("player=") => None,
        "best-nonpass" => best_nonpass.as_ref().map(|(row, _, _)| row.clone()),
        "archived" => Some(src.row.clone().context("archived turn expired")?),
        // Underscores stand for spaces so a row survives command-line quoting.
        row => Some(row.replace('_', " ")),
    };
    let prefix = &source.turns[..ply];
    // Remaining clocks by actor at the fork, from the archived prefix.
    let mut left = [m.clock_ns, m.second_clock_ns.unwrap_or(m.clock_ns)];
    for t in prefix {
        left[t.actor] -= t.elapsed_ns;
    }
    let mover_clock_ns = (arm == "rival-seat-matched").then(|| left[cpu].min(left[1 - cpu]));
    let fork = Fork {
        world,
        forced,
        forced_ns: src.elapsed_ns,
        mover_clock_ns,
    };
    let played = game_forked(
        &m,
        leg,
        &lex,
        Some(&e),
        None,
        prefix,
        Some(&fork),
        |_, _, _| Ok(()),
    )?;
    let turn = played.turns.get(ply).context("prefix ended early")?;
    ensure!(
        played.turns[..ply] == *prefix
            && turn.cgp == src.cgp
            && turn.actor == src.actor
            && turn.bag_count == src.bag_count
            && (turn.budget_ms == src.budget_ms || mover_clock_ns.is_some()),
        "state or clock at the fork diverged"
    );
    let seat = played
        .seats
        .iter()
        .position(|&a| a == cpu)
        .context("seat")?;
    let spread = played.score[seat] - played.score[1 - seat];
    let points = match played.expired_actor {
        Some(a) => {
            if a == cpu {
                0.0
            } else {
                1.0
            }
        }
        None => match spread.cmp(&0) {
            std::cmp::Ordering::Greater => 1.0,
            std::cmp::Ordering::Equal => 0.5,
            _ => 0.0,
        },
    };
    let receipt = serde_json::json!({
        "source_sha256": source_sha256, "source": record, "seed": m.seed, "leg": leg, "ply": ply,
        "world": world, "threads": threads, "arm": arm, "best_nonpass": best_nonpass, "clocks_left_ns_by_actor": left, "mover_clock_ns": mover_clock_ns, "fork_row": turn.row, "points": points, "spread": spread,
        "fork_build": hash(&fs::read(env::current_exe()?)?), "game": played,
    });
    let parent = dest
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut f = tempfile::NamedTempFile::new_in(parent)?;
    serde_json::to_writer(&mut f, &receipt)?;
    f.as_file().sync_all()?;
    f.persist_noclobber(dest)?;
    println!(
        "{}",
        serde_json::json!({"seed": m.seed, "leg": leg, "ply": ply, "world": world, "arm": arm,
        "points": points, "spread": spread, "turns": played.turns.len() - ply})
    );
    Ok(())
}
