//! Replay a recorded deal, asking the external player about each position.
//! Its replies are checked on copies, never played into the next position.
use super::*;

#[test]
#[ignore = "requires an external engine, NWL23 data and a recorded pair"]
fn external_positions() -> Result<()> {
    let player = env::var("PROBE_PLAYER")?;
    ensure!(matches!(player.as_str(), "macondo-siu" | "magpie"));
    let exe = PathBuf::from(env::var("PROBE_EXE")?);
    let data = PathBuf::from(env::var("PROBE_DATA")?);
    let pair: Match = serde_json::from_slice(&fs::read(env::var("PROBE_PAIR")?)?)?;
    let kwg = fs::read(data.join("lexica/gaddag/NWL23.kwg"))?;
    ensure!(hash(&kwg) == pair.kwg_sha256);
    let lexicon = Kwg::from_bytes(&kwg).map_err(anyhow::Error::msg)?;
    let work = tempfile::tempdir()?;
    let mut engine = search::Search::start(&player, &exe, &data, work.path(), 3, true)?;
    for (leg, game) in pair.games.iter().enumerate() {
        let mut referee = Referee::new(pair.seed);
        for (i, turn) in game.turns.iter().enumerate() {
            let obs = referee.observation(if i % 2 == 0 {
                Seat::First
            } else {
                Seat::Second
            });
            let p = obs.public;
            let own = rack(obs.own.rack);
            let pos = cgp(p, &own);
            ensure!(pos == turn.cgp && obs.bag_size == turn.bag_count);
            let bag = obs.bag_size;
            let deadline = Instant::now() + Duration::from_secs(20);
            let start = Instant::now();
            let row = if player == "macondo-siu" {
                engine.choose_siu(&pos, &p.board, p.history.last(), 200, deadline)?
            } else {
                let mode = external_mode("strong", &player, bag, 200);
                let query = if bag == 0 {
                    pos.replace("/ ", &format!("/{} ", rack(obs.unseen)))
                } else {
                    pos
                };
                let history = match p.history.last() {
                    Some((PublicMove::Place(tiles), _))
                        if bag >= 5 && (5..=6).contains(&tiles.len()) =>
                    {
                        Some(inference_history(
                            &game.turns[i - 1],
                            &p.board,
                            tiles,
                            &own,
                            obs.unseen,
                            false,
                        )?)
                    }
                    _ => None,
                };
                engine.choose(
                    &query,
                    bag,
                    history.as_ref(),
                    if history.is_some() { 1000 } else { 200 },
                    mode,
                    deadline,
                )?
            }
            .context("external probe timed out")?;
            println!(
                "{player} leg={leg} ply={i} bag={bag} us={} {row}",
                start.elapsed().as_micros()
            );
            let (mv, points) = action(&row, &p.board, player == "magpie" && bag == 0)?;
            let got = referee
                .clone()
                .play(mv, |w| lexicon.contains_word(w))
                .map_err(anyhow::Error::msg)?;
            ensure!(got == points, "wrong external score on {row}");
            let (old, recorded) = action(
                turn.row.as_deref().context("missing recorded move")?,
                &p.board,
                bag == 0 && pair.players[turn.actor] == "magpie",
            )?;
            ensure!(referee.play(old, |w| lexicon.contains_word(w)) == Ok(recorded));
        }
        ensure!(referee.observation(Seat::First).public.scores == game.score);
    }
    Ok(())
}
