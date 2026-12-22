use super::*;

fn replay(
    lex: &Kwg,
    klv: &Klv,
    game: &[factual::Record],
    rows: &mut Vec<Row>,
    sample: bool,
    reply: bool,
) -> Res<()> {
    let mut r = Referee::new(game[0].seed);
    let mut leaves = [[0; 27]; 2];
    let mut spread = 0;
    let first_row = rows.len();
    let mut horizons = Vec::with_capacity(game.len());
    // A linear tile value has an exact expectation for an unordered draw.
    // The future innovations below belong exclusively to auxiliary targets.
    let singleton: [f64; 27] = std::array::from_fn(|t| {
        let mut rack = [0; 27];
        rack[t] = 1;
        f64::from(klv.leave_value(&rack))
    });
    let mut draw_innovations = Vec::with_capacity(game.len());
    for (ply, record) in game.iter().enumerate() {
        let mover = usize::from(record.seat);
        if mover > 1 || usize::from(record.ply) != ply {
            return Err("incomplete game".into());
        }
        let other = 1 - mover;
        let o = r.observation(seat(mover));
        let pre = View::of(&o);
        let x = &record.input;
        if o.public.turn != mover
            || pre.rack != x.rack
            || pre.board != x.board
            || pre.unseen != x.unseen
            || pre.scores != x.scores.map(i32::from)
            || o.bag_size != usize::from(x.bag)
            || pre.scoreless != x.scoreless
            || pre.opponent_rack_size != usize::from(x.opponent_count)
        {
            return Err("physical replay diverged before move".into());
        }
        leaves[mover] = x.after(record.played)?.1;
        // Conditional on both physical racks, the pre-exchange bag excludes
        // the returned tiles. Replacements are drawn before those tiles go back.
        let opponent = r.observation(seat(other)).own.rack;
        let bag_value: f64 = (0..27)
            .map(|t| f64::from(x.unseen[t] - opponent[t]) * singleton[t])
            .sum();
        let score = r.play(referee::Action::try_from(record.played)?, |w| {
            lex.contains_word(w)
        })?;
        if score != i32::from(record.score) {
            return Err("score mismatch".into());
        }
        let expected = i32::from(record.spread) * if mover == 0 { 1 } else { -1 };
        if ply == 0 {
            spread = expected;
        }
        if spread != expected {
            return Err("inconsistent settlement".into());
        }
        let post = r.observation(seat(other));

        let after = referee::scalar_board(&post.public.board);
        let racks = [r.observation(seat(mover)).own.rack, post.own.rack];
        let drawn: [u8; 27] = std::array::from_fn(|t| racks[0][t] - leaves[mover][t]);
        let count = drawn.iter().map(|&n| usize::from(n)).sum::<usize>();
        let actual: f64 = drawn
            .iter()
            .zip(singleton)
            .map(|(&n, v)| f64::from(n) * v)
            .sum();
        let innovation = if x.bag == 0 {
            0.
        } else {
            actual - count as f64 * bag_value / f64::from(x.bag)
        };
        draw_innovations.push(if mover == 0 { innovation } else { -innovation });
        let margin = post.public.scores[mover] - post.public.scores[other];
        let bag = post.bag_size;
        let public = f64::from(margin) + f64::from(klv.leave_value(&leaves[mover]));
        let anchor = public - f64::from(klv.leave_value(&leaves[other]));
        let [bias, slope] = match_expectation::coefficients(bag, 1);
        let horizon = if post.public.terminal {
            f64::from(margin)
        } else if bag == 0 {
            let points = |rack: &crab_core::Rack| {
                rack.iter()
                    .zip(referee::VALUES)
                    .map(|(&n, v)| i32::from(n) * i32::from(v))
                    .sum::<i32>()
            };
            f64::from(margin + points(&racks[1]) - points(&racks[0])) + 50. * bias / slope
        } else {
            anchor + 50. * bias / slope
        };
        horizons.push(if mover == 0 { horizon } else { -horizon });
        if x.bag < 8 || post.public.terminal {
            continue;
        }
        let prepared = Prepared::new(lex, &after);
        let mut q = SettlementQuery::new(
            klv,
            racks,
            [Some(leaves[mover]), (ply > 0).then_some(leaves[other])],
            margin,
            bag,
            post.public.scoreless,
        );
        let mut root_only = SettlementQuery::new(
            klv,
            racks,
            [Some(leaves[mover]), None],
            margin,
            bag,
            post.public.scoreless,
        );
        let equity = |rack: &crab_core::Rack| crab_core::movegen::words::best_klv(&prepared, rack, bag, klv).equity;
        if reply {
            let e = equity(&racks[1]);
            q.include_reply(e, klv.leave_value(&leaves[other]));
            root_only.include_reply(e, 0.);
        }
        let mut sampled = Vec::new();
        let mut sampled_state_mp = 0.;
        if sample {
            // Only the acting player's pre-action observation enters Deals.
            let pool = Deals::new(lex, &pre);
            let used = record.played.consumed().into_iter().map(usize::from).sum();
            for world in 0..32 {
                // A fixed independent stream, never the recorded physical seed.
                let deal = pool.sample(0xace2091 + 719 * world);
                let racks = deal.refilled_racks(leaves[mover], used);
                sampled_state_mp +=
                    match_expectation::state_value(public, bag, 1, &racks, &after) / 32.;
                let mut world = SettlementQuery::new(
                    klv,
                    racks,
                    [Some(leaves[mover]), None],
                    margin,
                    bag,
                    post.public.scoreless,
                );
                if reply {
                    world.include_reply(equity(&racks[1]), 0.);
                }
                sampled.push(world);
            }
        }
        let open = (0..225)
            .filter(|&q| {
                after[q] == 0
                    && (q >= 15 && after[q - 15] != 0
                        || q < 210 && after[q + 15] != 0
                        || q % 15 > 0 && after[q - 1] != 0
                        || q % 15 != 14 && after[q + 1] != 0)
            })
            .count();
        rows.push(Row {
            root_only,
            sampled,
            sampled_state_mp,
            seed: record.seed,
            leg: record.leg,
            ply: record.ply,
            margin,
            bag,
            open,
            cells: Query::public_cells(&prepared, &after),
            physical: q,
            settled: i32::from(record.spread),
            td_spread: 0.,
            future_draw_value: 0.,
            public_mp: match_expectation::value(public, bag, 1, false),
            joint_native_mp: match_expectation::value(anchor, bag, 1, false),
            state_mp: match_expectation::state_value(anchor, bag, 1, &racks, &after),
        });
    }
    let p = r.observation(Seat::First).public;
    if !p.terminal || p.scores[0] - p.scores[1] != spread {
        return Err("incomplete settlement".into());
    }
    // Short-horizon targets use observed strong continuations. The fixed
    // teacher reads the two new kept leaves at each horizon. Once a game
    // ends, both horizons take its settled spread.
    // The current refill is already part of the physical query. Correct
    // only draws strictly after it, in the focal mover's score perspective.
    let mut future = 0.;
    for value in draw_innovations.iter_mut().rev() {
        let next = future;
        future += *value;
        *value = next;
    }
    for row in &mut rows[first_row..] {
        let sign = if game[usize::from(row.ply)].seat == 0 {
            1.
        } else {
            -1.
        };
        row.future_draw_value = sign * draw_innovations[usize::from(row.ply)];
        let at = |k: usize| sign * horizons[(usize::from(row.ply) + k).min(horizons.len() - 1)];
        row.td_spread = 0.25 * f64::from(row.settled) + 0.375 * (at(2) + at(4));
    }
    Ok(())
}

pub(super) fn load(
    dir: &Path,
    split: &str,
    lex: &Kwg,
    klv: &Klv,
    seen: &mut HashSet<u64>,
    reply: bool,
) -> Res<Vec<Row>> {
    let m: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let raw = fs::read(dir.join(format!("{split}.rows")))?;
    let part = &m["splits"][split];
    if m["kwg"] != factual::GRAPH
        || m["width"] != factual::WIDTH
        || m["schema"] != "strong-trajectory-v1"
        || part["sha256"] != data::hash(&raw)
        || raw.len() % factual::WIDTH != 0
        || part["rows"] != raw.len() / factual::WIDTH
    {
        return Err("strong transcript manifest mismatch".into());
    }
    let mut records = Vec::new();
    let mut seeds = HashSet::new();
    for chunk in raw.chunks_exact(factual::WIDTH) {
        let r = factual::decode(chunk.try_into()?)?;
        if !(match split {
            "train" => r.seed % 10 < 8,
            "dev" => r.seed % 10 == 8,
            "test" => r.seed % 10 == 9,
            "confirm" => true,
            _ => false,
        }) || m["sources"][r.source as usize]["seed"] != r.seed
            || r.leg > 1
        {
            return Err("wrong physical deal".into());
        }
        seeds.insert(r.seed);
        records.push(r);
    }
    if !seen.is_disjoint(&seeds) {
        return Err("physical deal crosses partitions".into());
    }
    seen.extend(seeds);
    let mut rows = Vec::new();
    let mut games = HashSet::new();
    for game in records.chunk_by(|a, b| (a.seed, a.leg) == (b.seed, b.leg)) {
        if !games.insert((game[0].seed, game[0].leg)) {
            return Err("duplicate game".into());
        }
        replay(lex, klv, game, &mut rows, split != "train", reply)?;
    }
    if rows.is_empty() {
        return Err("empty training domain".into());
    }
    Ok(rows)
}

// Use a reproducible prefix of shuffled mixed-cap shards for the pilot.
// The frozen dual-root release decides which plies may enter training.
pub(super) fn mixed(
    base: &Path,
    lex: &Kwg,
    klv: &Klv,
    reserved: &HashSet<u64>,
    limit: usize,
    reply: bool,
) -> Res<Vec<Row>> {
    let dir = base.join("dual-root-v1");
    let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let mut sources = manifest["sources"]
        .as_array()
        .ok_or("missing shard sources")?
        .iter()
        .enumerate()
        .filter(|(_, s)| s["version"] == "mixed-cap-match-v1")
        .collect::<Vec<_>>();
    sources.sort_by_key(|(_, s)| s["sha256"].as_str());
    sources.truncate(limit);
    let ids = sources
        .iter()
        .map(|(id, _)| *id as u32)
        .collect::<HashSet<_>>();
    let mut admitted = HashMap::new();
    factual::read(&dir, "train", |r| {
        if ids.contains(&r.source) && !reserved.contains(&r.seed) {
            admitted.insert((r.source, r.seed, r.leg, r.ply), r.input.identity());
        }
        Ok(())
    })?;
    let mut rows = Vec::new();
    for (source, meta) in sources {
        let path = Path::new(meta["path"].as_str().ok_or("missing warm path")?);
        if factual::digest(path)? != meta["sha256"] {
            return Err("mixed shard digest changed".into());
        }
        let observers = crab_core::warm::read_observers(path)?;
        let mut records = Vec::new();
        for obs in observers
            .into_iter()
            .filter(|r| r.to_move && r.split == 0 && !reserved.contains(&r.seed))
        {
            let raw = factual::encode(&obs, source.try_into()?)?;
            records.push(factual::decode(&raw)?);
        }
        for game in records.chunk_by(|a, b| (a.seed, a.leg) == (b.seed, b.leg)) {
            let mut examples = Vec::new();
            replay(lex, klv, game, &mut examples, false, reply)?;
            for r in examples {
                let id = (source as u32, r.seed, r.leg, r.ply);
                if let Some(key) = admitted.get(&id) {
                    if game[usize::from(r.ply)].input.identity() != *key {
                        return Err("mixed observation differs".into());
                    }
                    rows.push(r);
                }
            }
        }
    }
    if rows.is_empty() {
        return Err("no mixed-cap training rows".into());
    }
    Ok(rows)
}
