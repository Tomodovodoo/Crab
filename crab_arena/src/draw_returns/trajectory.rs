use super::*;
fn proven(r: &Row) -> bool {
    r.proof_ply == Some(r.ply) || (r.bag <= 7 && r.proof_ply.is_some())
}

#[cfg(test)]
fn draws(r: &Row, next: &Row, trace: Option<&[u8]>) -> Result<u8> {
    if let Some(trace) = trace {
        return trace
            .get(usize::from(r.ply))
            .copied()
            .context("missing refill");
    }
    match r.reply.context("missing witnessed transition")?.action {
        PublicAction::Exchange(n) => Ok(n),
        _ => r.bag.checked_sub(next.bag).context("bag increased"),
    }
}

/// Tiles first shown by the step that leaves factual row `s`. The mover of
/// that step holds its leave in the row plus the refill it drew two plies
/// earlier, so a witnessed step reveals refill_counts[ply - 2]. An empty-bag
/// row hides nothing. A row whose label resolves against an empty-bag state or
/// the settlement has everything it left unassigned revealed at once.
fn revealed(rows: &[Row], order: &[usize], s: usize, trace: Option<&[u8]>) -> Result<u32> {
    let r = &rows[order[s]];
    if r.bag == 0 {
        return Ok(0);
    }
    match order.get(s + 1).map(|&j| &rows[j]) {
        Some(n) if n.ply == r.ply + 1 && n.bag > 0 => {
            let trace = trace.context("revealed draws need a refill trace")?;
            let at = usize::from(r.ply).checked_sub(2).context("no earlier draw")?;
            Ok(u32::from(*trace.get(at).context("missing refill")?))
        }
        _ => Ok(r.unassigned.iter().map(|&n| u32::from(n)).sum()),
    }
}

// Keep teacher immutable. Work in ply order, not file or shuffled batch order.
pub(super) fn trajectory(
    deal: &Deal,
    teachers: Option<&[ReturnLabel]>,
    trace: Option<&[u8]>,
    half_life: f32,
) -> Result<Vec<ReturnLabel>> {
    ensure!(half_life.is_finite() && half_life > 0.);
    let rows = &deal.rows;
    let order: Vec<_> = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.depth == 0)
        .map(|(i, _)| i)
        .collect();
    if let Some(t) = teachers {
        ensure!(t.len() == order.len());
    }
    let mut result: Vec<_> = rows
        .iter()
        .map(|r| ReturnLabel::settled(r.spread))
        .collect();
    for (p, &i) in order.iter().enumerate().rev() {
        let r = &rows[i];
        if let Some(&j) = order.get(p + 1) {
            let n = &rows[j];
            ensure!(n.ply > r.ply, "nonmonotone factual plies");
            if let Some(t) = teachers
                && !proven(r)
            {
                if n.ply == r.ply + 1 {
                    // The weight on continuing past the successor answers to
                    // the luck that continuation adds, not to this step's.
                    let d = revealed(rows, &order, p + 1, trace)?;
                    let retention = (-(d as f32) / half_life).exp2();
                    // A played empty-bag successor hides nothing, so its own
                    // settlement replaces the teacher in both branches.
                    let boot = if proven(n) || n.bag == 0 { &result[j] } else { &t[p + 1] };
                    result[i] = ReturnLabel::from_successor(&result[j], boot, retention);
                } else if !(r.proof_ply == Some(n.ply) && proven(n)) {
                    // An unobserved interior transition has no witnessed refill.
                    result[i] = t[p].clone();
                }
            }
        }
        for (h, offset) in [2u16, 4].into_iter().enumerate() {
            if let Some(at) = r.ply.checked_add(offset)
                && let Ok(k) = order[p + 1..].binary_search_by_key(&at, |&j| rows[j].ply)
            {
                let future = &rows[order[p + 1 + k]];
                result[i].change[h] = Some(
                    ((future.scores[0] - future.scores[1]) - (r.scores[0] - r.scores[1])) as f32,
                );
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen0::Event;

    fn game() -> Deal {
        let rows = (0..5)
            .map(|p| Row {
                ply: p + 1,
                depth: 0,
                board: [0; 225],
                kept: [[0; 27]; 2],
                unassigned: [0; 27],
                scores: [i32::from(p) * 8, i32::from(p)],
                bag: 48 - p as u8 * 2,
                scoreless: 0,
                history: [None; 2],
                exchanges: [0; 2],
                reply: Some(Event {
                    action: PublicAction::Place([0; 7]),
                    score: 0,
                }),
                reply2: None,
                spread: if p % 2 == 0 { 80 } else { -80 },
                proof_ply: None,
            })
            .collect();
        Deal {
            seed: 1,
            handicap: 0,
            rows,
            proofs: [0; 3],
            explored_turns: 0,
            factual_turns: 6,
        }
    }

    #[test]
    fn one_step_ignores_outcome_and_reverses_perspective() -> Result<()> {
        let mut d = game();
        let t: Vec<_> = (0..5).map(|p| ReturnLabel::settled(10 + p)).collect();
        let first = trajectory(&d, Some(&t), Some(&[7; 5]), 0.001)?;
        assert_eq!(first[0].pmf, ReturnLabel::settled(-11).pmf);
        assert_eq!(first[0].location, -11.);
        for r in &mut d.rows {
            r.spread *= -1;
        }
        let other = trajectory(&d, Some(&t), Some(&[7; 5]), 0.001)?;
        assert_eq!(other[0].pmf, first[0].pmf);
        assert_ne!(other[4].pmf, first[4].pmf);
        assert_eq!(first[0].change, [Some(14.), Some(28.)]);
        assert_eq!(first[3].change, [None, None]);
        Ok(())
    }

    #[test]
    #[ignore = "requires published scalar corpus; no network or device"]
    fn published_factual_transitions() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("CRAB_AUDIT_CORPUS")?);
        let c: gen0::Corpus = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        let mut checked = 0;
        for (d, s) in c.shards[0].read_with_targets(&dir)? {
            if gen0::split(d.seed) != 0 {
                continue;
            }
            let teachers =
                vec![ReturnLabel::settled(0); d.rows.iter().filter(|r| r.depth == 0).count()];
            // A static-policy game has no refill trace and takes settled labels.
            let trace = s.as_ref().map(|t| t.refill_counts.as_slice());
            let labels = trajectory(&d, trace.map(|_| teachers.as_slice()), trace, 14.)?;
            for (r, t) in d.rows.iter().zip(labels) {
                if proven(r) || r.depth != 0 {
                    assert_eq!(t.pmf, ReturnLabel::settled(r.spread).pmf);
                }
                assert!((t.pmf.iter().sum::<f32>() - 1.).abs() < 1e-5);
                checked += 1;
            }
        }
        assert!(checked > 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires a producer-published D2 training game with distinguishable draws"]
    fn published_selfplay_refills_match_observed_transitions() -> Result<()> {
        let dir = PathBuf::from(std::env::var("CRAB_AUDIT_RAW_GAME")?);
        let raw = RawGame::open(&dir)?;
        let rows: Vec<_> = raw.deal.rows.iter().filter(|r| r.depth == 0).collect();
        let trace = &raw.side.refill_counts;
        let mut distinct = 0;
        for pair in rows.windows(2) {
            let (r, next) = (pair[0], pair[1]);
            if next.ply != r.ply + 1 || r.reply.is_none() {
                continue;
            }
            let witnessed = draws(r, next, None)?;
            assert_eq!(
                draws(r, next, Some(trace))?,
                witnessed,
                "seed {} ply {}",
                raw.deal.seed,
                r.ply
            );
            let p = usize::from(r.ply);
            if p > 0 && trace[p - 1] != witnessed {
                distinct += 1;
            }
        }
        ensure!(
            distinct > 0,
            "this game cannot detect a one-ply trace shift"
        );
        Ok(())
    }

    #[test]
    fn exact_boundary_refill_and_cutoff_are_independent() -> Result<()> {
        let mut d = game();
        d.rows[0].bag = 10;
        d.rows[1].bag = d.rows[0].bag;
        d.rows[2].bag = 7;
        d.rows[2].proof_ply = Some(5);
        let mut fork = d.rows[0].clone();
        fork.depth = 2;
        fork.spread = -400;
        d.rows.insert(2, fork);
        let t = vec![ReturnLabel::settled(10); 5];
        // The step out of ply 2 shows the seven tiles its mover drew at event 0.
        let g = trajectory(&d, Some(&t), Some(&[7, 3, 0, 0, 0]), 7.)?;
        assert_eq!(g[3].pmf, ReturnLabel::settled(80).pmf);
        assert_eq!(g[1].pmf, ReturnLabel::settled(-80).pmf);
        assert_eq!(g[2].pmf, ReturnLabel::settled(-400).pmf);
        assert_eq!(g[0].location, 35.);
        assert_eq!(g[0].pmf[119], 0.5);
        assert_eq!(g[0].pmf[209], 0.5);
        let pass = trajectory(&d, Some(&t), Some(&[0, 3, 0, 0, 0]), 7.)?;
        assert_eq!(pass[0].pmf, ReturnLabel::settled(80).pmf);
        Ok(())
    }
}
