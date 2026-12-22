use super::*;

fn encode(
    p: &SearchedPrefix<'_>,
    l: &Klv,
    depth: u8,
    training: bool,
    exchange_seed: u64,
) -> Result<Row> {
    let view = p.next_view();
    let last = 1 - p.next_seat();
    let sign = if last == 0 { 1 } else { -1 };
    let kept = [p.kept()[last], p.kept()[1 - last]];
    let pool = inventory(&view.board, &kept)?;
    let input = Input {
        board: view.board,
        kept,
        unassigned: pool,
        margin: (view.scores[1] - view.scores[0]).try_into()?,
        bag: p.bag_tiles().try_into()?,
        scoreless: view.scoreless,
    };
    let mut flags = 0;
    if p.bag_tiles() == 0 {
        flags |= EMPTY;
    }
    if p.is_terminal() {
        flags |= TERMINAL;
    }
    let mut mp = p.native_mp(l);
    if last == 1 {
        mp = 1. - mp;
    }
    let mut native_spread = sign as f64 * p.baseline_spread(l);
    let mut target = UNLABELLED;
    if training || flags != 0 {
        let settlement = p
            .searched_tail(l, 8192, exchange_seed)
            .map_err(anyhow::Error::msg)?;
        let signed = i16::try_from(settlement.spread * sign)?;
        if settlement.empty_proved == Some(true) {
            flags |= TAIL_FIRST_EMPTY_PROVED;
        }
        if flags & EMPTY != 0 && settlement.empty_proved == Some(true) {
            flags |= PROVED_AT_LEAF;
        }
        if flags & (TERMINAL | PROVED_AT_LEAF) != 0 {
            mp = f64::from(signed.signum() + 1) * 0.5;
            native_spread = signed as f64;
        }
        if training {
            target = signed;
        }
    }
    Ok(Row {
        input,
        flags,
        native_mp: mp as f32,
        native_spread: native_spread as f32,
        target,
        requested: depth,
        actual: (1 + p.replies()).try_into()?,
        last: last as u8,
    })
}

pub(super) fn write(
    k: &Kwg,
    l: &Klv,
    split: &str,
    mode: &str,
    roots: &[Root],
    out: &Path,
) -> Result<()> {
    let training = matches!(split, "train" | "pilot");
    let worlds = match (training, mode) {
        (true, "train") => 32,
        (false, "selection") => 128,
        (false, "grade") => 512,
        _ => anyhow::bail!("split/mode mismatch"),
    };
    let mut writer = BufWriter::new(fs::File::create(out.join("cells.bin"))?);
    let mut meta = Vec::new();
    let mut offset = 0;
    for root in roots {
        let v = View {
            board: root.board.as_slice().try_into()?,
            rack: root.rack,
            unseen: root.unseen,
            opponent_rack_size: root.opponent as usize,
            scores: root.scores,
            scoreless: root.scoreless,
            last: None,
        };
        ensure!(
            factual::identity(
                &v.board,
                &v.rack,
                [v.scores[0].try_into()?, v.scores[1].try_into()?],
                root.bag,
                v.scoreless
            ) == root.identity
        );
        let candidates: Vec<_> = root
            .moves
            .iter()
            .map(|m| Candidate {
                action: Action::from(&m.key),
                score: m.score,
                prior: 0.,
                mean: 0.,
                samples: 0,
            })
            .collect();
        let d = Deals::new(k, &v);
        let draws: Vec<_> = (0..worlds)
            .map(|o| seed(root.game, root.ply, mode, o))
            .collect();
        let mut witnesses = Vec::new();
        for (o, draw) in draws.iter().enumerate() {
            let fork = d.fork(&d.sample(*draw));
            let exchanges = [
                seed(root.game, root.ply, "D2-exchanges", o),
                seed(root.game, root.ply, "D4-exchanges", o),
            ];
            for c in &candidates {
                let child = fork.play(c);
                if mode == "grade" {
                    let settled = child
                        .settle(l, Policy::Searched, 8, 8192)
                        .map_err(anyhow::Error::msg)?;
                    writer.write_all(&i16::try_from(settled.spread)?.to_le_bytes())?;
                    writer.write_all(&[match settled.empty_proved {
                        None => 0,
                        Some(false) => 1,
                        Some(true) => 2,
                    }])?;
                    continue;
                }
                let mut prefix = child.searched_prefix(8);
                prefix.advance_greedy(l);
                let mut row = encode(&prefix, l, 2, training, exchanges[0])?;
                let check = |p: &SearchedPrefix<'_>, row: &Row| -> Result<()> {
                    if o == 0 && !p.is_terminal() && p.bag_tiles() > 0 {
                        let direct = child.cutoff(l, usize::from(row.actual) - 1);
                        let native = if row.last == 0 {
                            row.native_mp
                        } else {
                            1. - row.native_mp
                        };
                        ensure!(
                            (f64::from(native) - direct).abs() < 2e-6,
                            "native cutoff parity"
                        );
                    }
                    Ok(())
                };
                check(&prefix, &row)?;
                row.write(&mut writer)?;
                let first_hash = (o == 0).then(|| prefix.physical_digest());
                if prefix.bag_tiles() == 0 || prefix.is_terminal() {
                    row.requested = 4;
                    row.flags |= CARRIED;
                } else {
                    prefix.advance_greedy(l);
                    prefix.advance_greedy(l);
                    row = encode(&prefix, l, 4, training, exchanges[1])?;
                    check(&prefix, &row)?;
                }
                row.write(&mut writer)?;
                if let Some(h) = first_hash {
                    witnesses.push([h, prefix.physical_digest()]);
                }
            }
        }
        let bytes = worlds * candidates.len() * if mode == "grade" { 3 } else { 2 * ROW_BYTES };
        meta.push(json!({"identity":root.identity,"seed":root.game,"ply":root.ply,"seat":root.seat,"bag":root.bag,
            "moves":root.moves,"draws":draws,"offset":offset,"bytes":bytes,"ordinal_zero_physical_sha256":witnesses}));
        offset += bytes;
    }
    writer.flush()?;
    ensure!(fs::metadata(out.join("cells.bin"))?.len() == offset as u64);
    fs::write(out.join("fields.json"), serde_json::to_vec(&meta)?)?;
    Ok(())
}
