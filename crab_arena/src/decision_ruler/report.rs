//! The result of a comparison: the mean match-point difference per decision
//! with agreements counted as zero, its error clustered by source game, and
//! the same by bag band.
use super::{price::{Priced, Row}, *};
use std::collections::BTreeMap;

/// Mean of `values` and its standard error with each game one cluster. The
/// pairs are (game, value).
pub(super) fn clustered(values: &[(u64, f64)]) -> (f64, f64, usize) {
    let n = values.len() as f64;
    if values.is_empty() {
        return (0., f64::NAN, 0);
    }
    let mean = values.iter().map(|v| v.1).sum::<f64>() / n;
    let mut residual: BTreeMap<u64, f64> = BTreeMap::new();
    for &(game, value) in values {
        *residual.entry(game).or_default() += value - mean;
    }
    let games = residual.len();
    if games < 2 {
        return (mean, f64::NAN, games);
    }
    let g = games as f64;
    let variance = g / (g - 1.) * residual.values().map(|r| r * r).sum::<f64>() / (n * n);
    (mean, variance.sqrt(), games)
}

/// One table line. `values` are (game, match-point difference, spread
/// difference) over every position counted, zeros included.
pub(super) fn line(values: &[(u64, f64, f64)], priced: &[&Row]) -> serde_json::Value {
    let (mp, mp_se, games) = clustered(&values.iter().map(|v| (v.0, v.1)).collect::<Vec<_>>());
    let (spread, spread_se, _) = clustered(&values.iter().map(|v| (v.0, v.2)).collect::<Vec<_>>());
    let count = |f: &dyn Fn(&Row) -> bool| priced.iter().filter(|r| f(r)).count();
    json!({
        "positions": values.len(), "games": games, "disagreements": priced.len(),
        "disagreement_rate": priced.len() as f64 / values.len().max(1) as f64,
        "mp_per_100_decisions": 100. * mp, "se": 100. * mp_se,
        "spread_per_decision": spread, "spread_se": spread_se,
        "signs": {"positive": count(&|r| r.mp > 0.), "negative": count(&|r| r.mp < 0.), "level": count(&|r| r.mp == 0.),
            "positive_beyond_2se": count(&|r| r.mp > 2. * r.mp_se), "negative_beyond_2se": count(&|r| r.mp < -2. * r.mp_se)},
    })
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let at = q * (sorted.len() - 1) as f64;
    let (lo, hi) = (at.floor() as usize, at.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (at - lo as f64)
}

pub fn summarize(panel: &Panel, priced: &Priced, receipt: &serde_json::Value, selected: [bool; 3]) -> Result<serde_json::Value> {
    let rows: BTreeMap<&str, &Row> = priced.rows.iter().map(|r| (r.id.as_str(), r)).collect();
    let complete = priced.rows.len() == priced.disagreements;
    let mut values = vec![];
    let mut by_band: [Vec<(u64, f64, f64)>; 3] = Default::default();
    let mut priced_by_band: [Vec<&Row>; 3] = Default::default();
    for p in &panel.positions {
        let value = match rows.get(p.id.as_str()) {
            Some(row) => {
                priced_by_band[p.band].push(row);
                (p.game, row.mp, row.spread)
            }
            None if complete => (p.game, 0., 0.),
            // With a pricing limit an unpriced position may be a disagreement, so it is left out.
            None => continue,
        };
        values.push(value);
        by_band[p.band].push(value);
    }
    let all: Vec<&Row> = priced.rows.iter().collect();
    let pooled = line(&values, &all);
    let bands: Vec<_> = (0..3).map(|b| {
        let mut l = line(&by_band[b], &priced_by_band[b]);
        l["band"] = BANDS[b].into();
        l
    }).collect();
    let mut sizes: Vec<f64> = priced.rows.iter().map(|r| r.mp).collect();
    sizes.sort_by(f64::total_cmp);
    let per_game = if selected == [true; 3] {
        panel.population.decisions_per_player_game
    } else {
        let turns: usize = (0..3).filter(|&b| selected[b]).map(|b| panel.population.band_turns[b]).sum();
        turns as f64 / (2. * panel.population.games as f64)
    };
    let (mp100, se100) = (pooled["mp_per_100_decisions"].as_f64().unwrap_or(f64::NAN), pooled["se"].as_f64().unwrap_or(f64::NAN));
    let worlds: u64 = priced.rows.iter().map(|r| r.worlds).sum();
    Ok(json!({
        "schema": "crab-decision-ruler-report-v1",
        "complete": complete,
        "note": if complete { "candidate minus control, terminal match points per 100 selected decisions, agreements counted as zero, priced under the reference policy named in pricing" }
            else { "pricing stopped at its limit: the figures cover the priced disagreements only and are not a comparison result" },
        "result": {"mp_per_100_decisions": mp100, "se": se100, "z": mp100 / se100},
        "pooled": pooled,
        "bands": bands,
        "priced_differences_mp": {
            "count": sizes.len(),
            "min": quantile(&sizes, 0.), "p05": quantile(&sizes, 0.05), "p25": quantile(&sizes, 0.25),
            "median": quantile(&sizes, 0.5), "p75": quantile(&sizes, 0.75), "p95": quantile(&sizes, 0.95),
            "max": quantile(&sizes, 1.),
            "mean_abs": sizes.iter().map(|x| x.abs()).sum::<f64>() / sizes.len().max(1) as f64,
            "mean_worlds": worlds as f64 / sizes.len().max(1) as f64,
            "at_world_cap": priced.rows.iter().filter(|r| r.worlds >= receipt["pricing"]["max_worlds"].as_u64().unwrap_or(u64::MAX)).count(),
        },
        "per_game_approximation": {
            "decisions_per_player_game": per_game,
            "share_points": mp100 * per_game, "se": se100 * per_game,
            "note": "the per-decision figure times the mean number of decisions in the selected bands a player makes in a game. An approximation only: a per-decision figure does not multiply into a per-game bound, and the price assumes the reference policy plays the rest of the game",
        },
        "cost": {
            "candidate_search_seconds": receipt["candidate"]["seconds"], "candidate_searched": receipt["candidate"]["searched"],
            "control_search_seconds": receipt["control"]["seconds"], "control_searched": receipt["control"]["searched"],
            "pricing_seconds": priced.seconds, "playouts": priced.playouts,
            "playouts_per_second": priced.playouts as f64 / priced.seconds.max(1e-9),
            "continuation": priced.continuation,
        },
        "receipt": {
            "request_sha256": receipt["request_sha256"], "binary_sha256": receipt["binary_sha256"],
            "panel": receipt["panel"], "pricing": receipt["pricing"],
            "candidate": receipt["candidate"]["player"], "control": receipt["control"]["player"],
            "candidate_choices": receipt["candidate"]["choices_key"], "control_choices": receipt["control"]["choices_key"],
            "choice_binaries": [receipt["candidate"]["binaries"].clone(), receipt["control"]["binaries"].clone()],
        },
    }))
}

pub fn text(report: &serde_json::Value) -> String {
    let f = |v: &serde_json::Value| v.as_f64().unwrap_or(f64::NAN);
    let mut out = String::new();
    if report["complete"] != true {
        out.push_str("INCOMPLETE (pricing limit): priced disagreements only\n");
    }
    let row = |name: &str, l: &serde_json::Value| format!(
        "{name:>6}  n={:<5} games={:<5} differ={:<4} ({:>5.1}%)  mp/100={:+.4} se={:.4}  spread={:+.3} se={:.3}  signs +{} -{} ={}\n",
        l["positions"], l["games"], l["disagreements"], 100. * f(&l["disagreement_rate"]), f(&l["mp_per_100_decisions"]),
        f(&l["se"]), f(&l["spread_per_decision"]), f(&l["spread_se"]), l["signs"]["positive"], l["signs"]["negative"], l["signs"]["level"]);
    out.push_str(&row("pooled", &report["pooled"]));
    for band in report["bands"].as_array().into_iter().flatten() {
        out.push_str(&row(band["band"].as_str().unwrap_or("?"), band));
    }
    let g = &report["per_game_approximation"];
    out.push_str(&format!("approximate share points per game: {:+.3} (se {:.3}) at {:.2} decisions per player per game\n",
        f(&g["share_points"]), f(&g["se"]), f(&g["decisions_per_player_game"])));
    let c = &report["cost"];
    out.push_str(&format!("search: candidate {:.0}s ({} positions), control {:.0}s ({}); pricing {:.0}s, {} playouts ({:.0}/s)",
        f(&c["candidate_search_seconds"]), c["candidate_searched"], f(&c["control_search_seconds"]), c["control_searched"],
        f(&c["pricing_seconds"]), c["playouts"], f(&c["playouts_per_second"])));
    out
}

/// Compare two pricings of the same disagreements, for example the static
/// reference policy against a stronger continuation. Rows are matched by
/// position, and both files must name the same moves there.
pub fn agree(first: &Path, second: &Path, out: &Path) -> Result<()> {
    let read = |path: &Path| -> Result<(serde_json::Value, BTreeMap<String, Row>)> {
        let value: serde_json::Value = serde_json::from_slice(&fs::read(path)?)?;
        ensure!(value["schema"] == "crab-decision-ruler-priced-v1", "{} is not a priced receipt", path.display());
        let rows: Vec<Row> = serde_json::from_value(value["rows"].clone())?;
        Ok((value, rows.into_iter().map(|r| (r.id.clone(), r)).collect()))
    };
    let ((a_receipt, a), (b_receipt, b)) = (read(first)?, read(second)?);
    ensure!(a_receipt["panel"]["sha256"] == b_receipt["panel"]["sha256"], "the two pricings use different panels");
    let pairs: Vec<(&Row, &Row)> = a.values().filter_map(|x| b.get(&x.id).map(|y| (x, y))).collect();
    ensure!(!pairs.is_empty(), "no position is priced in both files");
    ensure!(pairs.iter().all(|(x, y)| x.candidate == y.candidate && x.control == y.control), "the two pricings compare different moves");
    let tuples = |band: Option<usize>| pairs.iter().filter(|(x, _)| band.is_none_or(|b| x.band == b))
        .map(|(x, y)| (x.game, x.mp, x.mp_se, y.mp, y.mp_se)).collect::<Vec<_>>();
    let mut summary = agreement(&tuples(None));
    summary["bands"] = (0..3).map(|b| {
        let mut line = agreement(&tuples(Some(b)));
        line["band"] = BANDS[b].into();
        line
    }).collect();
    // Where the second pricing also played the static policy on its own
    // worlds, the two policies are compared world by world.
    let shifts = |band: Option<usize>| pairs.iter().filter(|(x, _)| band.is_none_or(|b| x.band == b))
        .filter_map(|(_, y)| y.same_worlds.as_ref().map(|s| (y.game, y.mp, s.static_mp, s.policy_minus_static_mp)))
        .collect::<Vec<_>>();
    if !shifts(None).is_empty() {
        let line = |rows: &[(u64, f64, f64, f64)]| {
            let (policy, policy_se, games) = clustered(&rows.iter().map(|r| (r.0, r.1)).collect::<Vec<_>>());
            let (fixed, fixed_se, _) = clustered(&rows.iter().map(|r| (r.0, r.2)).collect::<Vec<_>>());
            let (shift, shift_se, _) = clustered(&rows.iter().map(|r| (r.0, r.3)).collect::<Vec<_>>());
            json!({"positions": rows.len(), "games": games, "policy_mean_mp": policy, "policy_se": policy_se,
                "static_mean_mp": fixed, "static_se": fixed_se, "policy_minus_static_mp": shift, "policy_minus_static_se": shift_se})
        };
        let mut same = line(&shifts(None));
        same["bands"] = (0..3).map(|b| {
            let mut l = line(&shifts(Some(b)));
            l["band"] = BANDS[b].into();
            l
        }).collect();
        summary["same_worlds"] = same;
    }
    let result = json!({"schema": "crab-decision-ruler-agreement-v1",
        "first": {"path": first.display().to_string(), "pricing": a_receipt["pricing"]},
        "second": {"path": second.display().to_string(), "pricing": b_receipt["pricing"]},
        "agreement": summary});
    publish(out, &result)?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

/// Rows are (game, first price, its SE, second price, its SE).
pub(super) fn agreement(rows: &[(u64, f64, f64, f64, f64)]) -> serde_json::Value {
    let n = rows.len() as f64;
    let (mean_a, se_a, _) = clustered(&rows.iter().map(|r| (r.0, r.1)).collect::<Vec<_>>());
    let (mean_b, se_b, _) = clustered(&rows.iter().map(|r| (r.0, r.3)).collect::<Vec<_>>());
    let (mean_d, se_d, games) = clustered(&rows.iter().map(|r| (r.0, r.3 - r.1)).collect::<Vec<_>>());
    let (mut saa, mut sbb, mut sab) = (0., 0., 0.);
    for r in rows {
        saa += (r.1 - mean_a) * (r.1 - mean_a);
        sbb += (r.3 - mean_b) * (r.3 - mean_b);
        sab += (r.1 - mean_a) * (r.3 - mean_b);
    }
    // Pricing noise in the first price flattens the slope and the correlation.
    let noise_a = rows.iter().map(|r| r.2 * r.2).sum::<f64>();
    let noise_b = rows.iter().map(|r| r.4 * r.4).sum::<f64>();
    let same = |rows: &mut dyn Iterator<Item = &(u64, f64, f64, f64, f64)>| {
        let (mut agree, mut total) = (0usize, 0usize);
        for r in rows {
            if r.1 != 0. && r.3 != 0. {
                total += 1;
                agree += usize::from((r.1 > 0.) == (r.3 > 0.));
            }
        }
        json!({"same_sign": agree, "of": total})
    };
    json!({
        "positions": rows.len(), "games": games,
        "first_mean_mp": mean_a, "first_se": se_a, "second_mean_mp": mean_b, "second_se": se_b,
        "second_minus_first_mp": mean_d, "second_minus_first_se": se_d,
        "correlation": sab / (saa * sbb).sqrt(),
        "slope_second_on_first": sab / saa,
        "correlation_corrected_for_pricing_noise": sab / ((saa - noise_a).max(0.) * (sbb - noise_b).max(0.)).sqrt(),
        "slope_corrected_for_pricing_noise": sab / (saa - noise_a).max(f64::MIN_POSITIVE),
        "sign_all": same(&mut rows.iter()),
        "sign_where_first_beyond_2se": same(&mut rows.iter().filter(|r| r.1.abs() > 2. * r.2)),
        "sign_where_both_beyond_2se": same(&mut rows.iter().filter(|r| r.1.abs() > 2. * r.2 && r.3.abs() > 2. * r.4)),
        "rms_first": (saa / n).sqrt(), "rms_second": (sbb / n).sqrt(),
    })
}
