use super::*;
use std::path::Path;

pub fn verify(dir: &str, lex: &Kwg, hash: &str) -> Result<()> {
    let mut builds = None;
    for (folder, count, seed, players) in [
        ("", 100, 1000, ["macondo", "magpie"]),
        ("self", 16, 2000, ["magpie", "magpie"]),
    ] {
        let mut points = Vec::new();
        let mut first = 0.;
        for id in 0..count {
            let file = Path::new(dir)
                .join(folder)
                .join(format!("pair-{id:04}.json"));
            let m: Match = serde_json::from_slice(
                &fs::read(&file).with_context(|| file.display().to_string())?,
            )?;
            ensure!(
                m.players == players
                    && m.games.len() == 2
                    && m.seed == seed + id
                    && m.kwg_sha256 == hash
                    && m.clock_ns == 60_000_000_000
                    && m.second_clock_ns.is_none()
                    && m.cap_ms == Some(400)
                    && m.args.get(10).is_some_and(|s| s == "phase"),
                "unexpected settings in {}",
                file.display()
            );
            let pinned = builds.get_or_insert_with(|| m.builds_sha256.clone());
            ensure!(
                m.builds_sha256[1] == pinned[1]
                    && m.builds_sha256[0] == pinned[usize::from(folder == "self")],
                "changed executable"
            );
            let mut total = 0.;
            for (leg, g) in m.games.iter().enumerate() {
                ensure!(
                    g.expired_actor.is_none(),
                    "clock forfeit {} leg {leg}",
                    file.display()
                );
                game(&m, leg, lex, None, Some(g))
                    .with_context(|| format!("{} leg {leg}", file.display()))?;
                let p = match g.score[0].cmp(&g.score[1]) {
                    std::cmp::Ordering::Greater => 1.,
                    std::cmp::Ordering::Less => 0.,
                    _ => 0.5,
                };
                first += p;
                total += if leg == 0 { p } else { 1. - p };
            }
            points.push(total / 2.);
        }
        let n = points.len() as f64;
        let mean = points.iter().sum::<f64>() / n;
        let se = (points.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt();
        let half = se * if count == 16 { 2.13145 } else { 1.98422 };
        println!(
            "{players:?} {count} pairs, actor 0 {:.1}/{} points, mean {:.3}, paired 95% t interval [{:.3}, {:.3}], first-seat points {:.1}",
            mean * 2. * n,
            count * 2,
            mean,
            (mean - half).max(0.),
            (mean + half).min(1.),
            first
        );
        if folder == "self" {
            ensure!(
                (0.4..=0.6).contains(&mean) && (mean - 0.5).abs() <= half,
                "self-match outside the development gate: mean {mean:.3}, paired interval half-width {half:.3}"
            );
        }
    }
    Ok(())
}
