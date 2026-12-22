use super::*;

pub(super) fn menu_indices(
    moves: &[crab_core::movegen::PackedMove],
    equities: &[f32],
    siblings: [usize; 2],
    rng: &mut StdRng,
) -> Vec<usize> {
    let mut order: Vec<_> = (0..moves.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        equities[b]
            .total_cmp(&equities[a])
            .then(moves[a].action.cmp(&moves[b].action))
    });
    let mut field = siblings.to_vec();
    // Two public sibling settlements, strongest nearby alternatives, broader static field and tail.
    order.retain(|i| !field.contains(i));
    let n = order.len().min(8);
    field.extend(order.drain(..n));
    let n = order.len().min(52);
    order[..n].shuffle(rng);
    field.extend(order.drain(..4.min(n)));
    order.shuffle(rng);
    field.extend(order.into_iter().take(FIELD - field.len()));
    field
}

fn example(lex: &Kwg, klv: &Klv, g: &Group) -> Result<Vec<u8>> {
    let (v, siblings) = g.view_and_candidates()?;
    let input = factual::Input {
        board: v.board,
        rack: v.rack,
        unseen: v.unseen,
        bag: g.bag,
        opponent_count: g.opponent_count,
        scores: g.scores,
        scoreless: g.scoreless,
    };
    let moves = generate(lex, &v.board, &[v.rack], usize::from(g.bag));
    let equities = root_field::root_equity(klv, &v.rack, &moves);
    let mut rng = StdRng::from_seed(g.identity);
    let field = menu_indices(
        &moves,
        &equities,
        g.siblings.each_ref().map(|s| s.legal_row),
        &mut rng,
    );
    for (i, c) in field.iter().zip(siblings) {
        ensure!(moves[*i].action == c.action && equities[*i] == c.prior);
    }
    let deals = Deals::new(lex, &v);
    let common: Vec<_> = (0..DRAWS).map(|_| deals.sample(rng.next_u64())).collect();
    let mut bytes = Vec::new();
    bytes.extend(g.seed.to_le_bytes());
    bytes.extend(g.identity);
    bytes.push(field.len() as u8);
    for (j, i) in field.into_iter().enumerate() {
        let m = &moves[i];
        let c = Candidate {
            action: m.action,
            score: m.score,
            prior: equities[i],
            mean: 0.,
            samples: 0,
        };
        let (board, ctx, _) = root_input(&input, m.action, m.score)?;
        let obs = Observation::public_afterboard(afterboard::cells(lex, &board, &v.board), ctx)
            .map_err(anyhow::Error::msg)?;
        obs.pack(&mut bytes);
        let mut heat = [0u8; 225];
        let mut mp = [0.; 2];
        let mut reply_score = 0.;
        for (d, world) in common.iter().enumerate() {
            let child = deals.fork(world).play(&c);
            let reply = child.static_reply(klv);
            if let Some((action, score)) = reply {
                reply_score += f64::from(score);
                if let Action::Place(slots) = action {
                    for s in slots.into_iter().take_while(|&x| x != 0) {
                        heat[usize::from(s >> 6) - 1] += 1;
                    }
                }
            }
            mp[d % 2] += child.cutoff_with_reply(klv, 2, reply);
        }
        let terminal = if j < 2 {
            let ys = &g.siblings[j].settled_spreads;
            ys.iter()
                .map(|v| f64::from(v.signum() + 1) * 0.5)
                .sum::<f64>()
                / ys.len() as f64
        } else {
            -1.
        };
        for val in [
            f64::from(c.prior),
            mp[0] / (DRAWS / 2) as f64,
            mp[1] / (DRAWS / 2) as f64,
            reply_score / DRAWS as f64,
            terminal,
        ] {
            bytes.extend((val as f32).to_le_bytes());
        }
        bytes.extend(heat);
    }
    Ok(bytes)
}

pub(super) fn prepare(kwg: &str, leaves: &str, source: &str, out: &str) -> Result<()> {
    ensure!(factual::digest(kwg.as_ref())? == factual::GRAPH);
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let dir = Path::new(out);
    fs::create_dir_all(dir)?;
    let source = Path::new(source);
    let release = factual::digest(&source.join("release.json"))?;
    let plan: serde_json::Value = serde_json::from_slice(&fs::read(source.join("plan.json"))?)?;
    ensure!(
        plan["candidate_policy"] == "eligible played plus strongest distinct classical"
            && plan["klv"] == factual::digest(leaves.as_ref())?
    );
    let mut roots = 0;
    let mut parts = Vec::new();
    let mut pending = vec![];
    let mut flush = |chunk: &mut Vec<Group>| -> Result<()> {
        let name = format!("part-{:04}.bin", parts.len());
        let path = dir.join(&name);
        let rows: Result<Vec<_>> = chunk.par_iter().map(|g| example(&lex, &klv, g)).collect();
        let tmp = tempfile::NamedTempFile::new_in(dir)?;
        {
            let mut w = BufWriter::new(tmp.as_file());
            for row in rows? {
                w.write_all(&row)?;
            }
            w.flush()?;
        }
        tmp.persist_noclobber(&path)?;
        roots += chunk.len();
        parts.push(json!({"file":name,"roots":chunk.len(),"sha256":factual::digest(&path)?}));
        chunk.clear();
        if parts.len() % 8 == 0 {
            eprintln!("{roots} roots");
        }
        Ok(())
    };
    searched_root::read(source, |g| {
        pending.push(g);
        if pending.len() == 128 {
            flush(&mut pending)?;
        }
        Ok(())
    })?;
    if !pending.is_empty() {
        flush(&mut pending)?;
    }
    let manifest = json!({"schema":"afterfield-v1","split":plan["split"],"release":release,"roots":roots,"draws":DRAWS,"parts":parts,"executable":factual::digest(&std::env::current_exe()?)?});
    fs::File::create_new(dir.join("manifest.json"))?.write_all(&serde_json::to_vec(&manifest)?)?;
    Ok(())
}
