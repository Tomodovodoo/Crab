use super::*;

pub(super) fn evaluate(
    net: &RackCritic,
    rows: &[Row],
    mut forecasts: Option<&mut fs::File>,
) -> Res<[f64; 5]> {
    let mut sum = [0.; 5];
    for batch in rows.chunks(BATCH) {
        let y = net.predict_settled(
            &batch.iter().map(|r| r.cells).collect::<Vec<_>>(),
            &batch.iter().map(|r| &r.physical).collect::<Vec<_>>(),
        )?;
        for (r, [mp, spread]) in batch.iter().zip(y) {
            let odds = f64::from(r.physical.context[111]);
            let logistic = |x: f64| 1. / (1. + (-x).exp());
            let truth = f64::from(1 + r.settled.signum()) / 2.;
            let metrics = [
                (mp - truth).powi(2),
                (r.public_mp - truth).powi(2),
                (logistic(odds) - truth).powi(2),
                (r.state_mp - truth).powi(2),
                (spread - f64::from(r.settled)).abs(),
            ];
            if let Some(w) = forecasts.as_deref_mut() {
                writeln!(
                    w,
                    "{}",
                    json!({"seed":r.seed,"leg":r.leg,"ply":r.ply,"mp":mp,"spread":spread,
                    "native_mp":r.public_mp,"state_mp":r.state_mp,"joint_native_mp":r.joint_native_mp,
                    "anchor_mp":logistic(odds),"settled":r.settled,"bag":r.bag,"margin":r.margin,"open":r.open})
                )?;
            }
            for (s, m) in sum.iter_mut().zip(metrics) {
                if !m.is_finite() {
                    return Err("invalid prediction".into());
                }
                *s += m;
            }
        }
    }
    Ok(sum.map(|s| s / rows.len() as f64))
}

// Both the learned and linear state scores integrate the same unobserved
// racks. One forward call encodes each board once for all 32 queries.
pub(super) fn public_metrics(
    net: &RackCritic,
    rows: &[Row],
    mut predictions: Option<&mut fs::File>,
) -> Res<[f64; 4]> {
    let mut sums = [0.; 4];
    for batch in rows.chunks(16) {
        let cells = batch.iter().map(|r| r.cells).collect::<Vec<_>>();
        let queries = batch.iter().flat_map(|r| &r.sampled).collect::<Vec<_>>();
        let forecasts = net.predict_settled(&cells, &queries)?;
        for (row, worlds) in batch.iter().zip(forecasts.chunks_exact(32)) {
            let mp = worlds.iter().map(|v| v[0]).sum::<f64>() / 32.;
            let spread = worlds.iter().map(|v| v[1]).sum::<f64>() / 32.;
            let truth = f64::from(1 + row.settled.signum()) / 2.;
            let metrics = [
                (mp - truth).powi(2),
                (row.public_mp - truth).powi(2),
                (row.sampled_state_mp - truth).powi(2),
                (spread - f64::from(row.settled)).abs(),
            ];
            for (s, v) in sums.iter_mut().zip(metrics) {
                if !v.is_finite() {
                    return Err("invalid public score".into());
                }
                *s += v;
            }
            if let Some(w) = predictions.as_deref_mut() {
                writeln!(
                    w,
                    "{}",
                    json!({"seed":row.seed,"leg":row.leg,"ply":row.ply,"mp":mp,
                    "native_mp":row.public_mp,"state_mp":row.sampled_state_mp,"spread":spread,
                    "settled":row.settled,"bag":row.bag,"margin":row.margin,"open":row.open})
                )?;
            }
        }
    }
    Ok(sums.map(|s| s / rows.len() as f64))
}

// Seed 9030112901000, first leg, after 8E OLEO and 7G OBA. The
// alternate physical world exchanges an undrawn Q for Seat 0's A.
pub(super) fn collision(net: &RackCritic, lex: &Kwg, klv: &Klv, zero: bool) -> Res<Value> {
    let mut r = Referee::new(9030112901000);
    let mut last_kept = [[0; 27]; 2];
    for (ply, (start, word, score)) in [(109u8, b"OLEO".as_slice(), 8), (96, b"OBA".as_slice(), 14)]
        .into_iter()
        .enumerate()
    {
        let mut rack = r.observation(seat(ply)).own.rack;
        let tiles = word
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                let letter = b - b'A';
                rack[usize::from(letter)] -= 1;
                referee::Placed {
                    square: start + i as u8,
                    tile: referee::Tile {
                        letter,
                        blank: false,
                    },
                }
            })
            .collect();
        last_kept[ply] = rack;
        if r.play(referee::Action::Place(tiles), |w| lex.contains_word(w))? != score {
            return Err("collision witness replay mismatch".into());
        }
    }
    let o = r.observation(Seat::First);
    let board = referee::scalar_board(&o.public.board);
    let cells = Query::public_cells(&Prepared::new(lex, &board), &board);
    let me = r.observation(Seat::Second).own.rack;
    let mut queries = Vec::new();
    // Forecasts are in Seat 0's perspective, while the model is oriented
    // to the last mover (Seat 1). Keep both scores fixed for the rack test.
    for (margin, swap) in [(-6, false), (-6, true), (-60, false), (60, false)] {
        let mut held = o.own.rack;
        let mut kept = last_kept[0];
        if swap {
            held[0] -= 1;
            held[16] += 1;
            kept[0] -= 1;
            kept[16] += 1;
        }
        let mut q = SettlementQuery::new(
            klv,
            [me, held],
            [Some(last_kept[1]), Some(kept)],
            -margin,
            o.bag_size,
            0,
        );
        if net.uses_reply() {
            q.include_reply(
                crab_core::movegen::words::best_klv(
                    &Prepared::new(lex, &board),
                    &held,
                    o.bag_size,
                    klv,
                )
                .equity,
                klv.leave_value(&kept),
            );
        }
        queries.push(q);
    }
    let values = net
        .predict_settled(&[cells], &queries.iter().collect::<Vec<_>>())?
        .into_iter()
        .map(|[p, s]| [-s, 1. - p])
        .collect::<Vec<_>>();
    let rack_gain = values[1][0] - values[0][0];
    let margin_gain = values[3][0] - values[2][0];
    // Exact static replies on these two NWL23 racks change the blended
    // baseline by 13.2095 points. Without a reply only the KLV changes.
    let expected_gain = if net.uses_reply() { 13.2095 } else { 11.419 };
    if zero
        && ((rack_gain - expected_gain).abs() > 0.01
            || (margin_gain - 120.).abs() > 0.001
            || values[1][1] <= values[0][1]
            || values[3][1] <= values[2][1])
    {
        return Err(format!("zero-head collision or margin audit failed: {values:?}").into());
    }
    Ok(json!({"root_spread_and_mp":values,"rack_delta":rack_gain,"margin_delta":margin_gain}))
}
