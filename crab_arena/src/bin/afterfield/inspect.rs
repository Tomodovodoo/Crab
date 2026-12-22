use super::*;

pub(super) fn inspect(
    mode: &str,
    kwg: &str,
    leaves: &str,
    checkpoint: &str,
    source: &str,
    out: &str,
) -> Result<()> {
    use crab_arena::searched_root::afterfield::{Scorer, Work};
    use crab_core::player::{View, cutoff};
    use std::time::Duration;
    ensure!(factual::digest(kwg.as_ref())? == factual::GRAPH);
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build()?;
    let mut net = if mode == "witness-cutoff" {
        Scorer::load_cutoff(checkpoint.as_ref())?
    } else if mode == "panel-terminal" {
        Scorer::load_terminal(checkpoint.as_ref())?
    } else if mode == "panel-nested" {
        Scorer::load_nested(checkpoint.as_ref())?
    } else {
        Scorer::load(checkpoint.as_ref())?
    };
    let mut file = BufWriter::new(fs::File::create_new(out)?);
    let mut rank = |v: &View,
                    actions: [Action; 2],
                    seed: u64,
                    name: &str,
                    mp: Option<[f64; 2]>|
     -> Result<()> {
        let seed_key = seed ^ 0xfb6721685;
        let until = Instant::now() + Duration::from_secs(90);
        let mut work = Work::default();
        let t = Instant::now();
        let (legal, eq, rank) = net
            .rank(&lex, &klv, v, &pool, until, &mut work)?
            .context("incomplete diagnostic")?;
        let ms = t.elapsed().as_secs_f64() * 1000.;
        let find = |a| {
            legal
                .iter()
                .position(|m| m.action == a)
                .context("witness absent from legal moves")
        };
        let indices = [find(actions[0])?, find(actions[1])?];
        let ranks = |values: &[f32]| {
            indices.map(|i| {
                1 + legal
                    .iter()
                    .enumerate()
                    .filter(|(j, m)| {
                        values[*j] > values[i]
                            || (values[*j] == values[i] && m.action < legal[i].action)
                    })
                    .count()
            })
        };
        let mut row = json!({"seed":seed,"name":name,"margin":v.scores[0]-v.scores[1],"legal":legal.len(),"gen_score_ms":ms,"rank":ranks(&rank),"static":ranks(&eq),"settled_mp":mp});
        if mode == "witness-cutoff" {
            let menu = indices.map(|i| Candidate {
                action: legal[i].action,
                score: legal[i].score,
                prior: eq[i],
                samples: 0,
                mean: 0.,
            });
            let bag =
                v.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - v.opponent_rack_size;
            row["bag"] = json!(bag);
            if bag >= 8 && v.scoreless < 5 {
                row["root_blended_mp"] = json!(net.square_values(&lex, v, &menu)?);
                let (choice, w) = net.search(&lex, &klv, v, seed_key, until, 64, &pool)?;
                row["four_ply_by_witness"] = json!(actions.map(|a| {
                    choice
                        .candidates
                        .iter()
                        .find(|c| c.action == a)
                        .map(|c| (c.mean, c.samples))
                }));
                row["four_ply_top"] = json!(crab_arena::cf_shard::Key::from(choice.action));
                row["four_ply_union"] = json!(choice.candidates.len());
                row["value_leaves"] = json!(w.reply_rows);
                row["committed_value_leaves"] = json!(w.committed_neural);
                row["native_guard_worlds"] = json!(w.native_guard_worlds);
                row["native_guard_fallback"] = json!(w.native_guard_fallback);
                row["native_guard_additions"] = json!(w.native_guard_additions);
            } else {
                let native = cutoff::search_deep_field(
                    &lex,
                    &klv,
                    v,
                    menu.to_vec(),
                    seed_key,
                    until,
                    256,
                    &pool,
                );
                row["native_sibling_mp"] = json!(actions.map(|a| {
                    native
                        .candidates
                        .iter()
                        .find(|c| c.action == a)
                        .map(|c| c.mean)
                }));
                row["value_leaves"] = json!(0);
                row["native_domain"] = json!(true);
            }
        }
        if mp.is_some() && mode != "rank" {
            let field = indices
                .map(|i| Candidate {
                    action: legal[i].action,
                    score: legal[i].score,
                    prior: eq[i],
                    samples: 0,
                    mean: 0.,
                })
                .to_vec();
            let mut native =
                cutoff::search_deep_field(&lex, &klv, v, field, seed_key, until, 256, &pool);
            let baseline = usize::from(native.action != actions[0]);
            row["native_sibling_mp"] = json!(actions.map(|a| {
                native
                    .candidates
                    .iter()
                    .find(|c| c.action == a)
                    .unwrap()
                    .mean
            }));
            let pair = indices.map(|i| Candidate {
                action: legal[i].action,
                score: legal[i].score,
                prior: eq[i],
                samples: 0,
                mean: 0.,
            });
            row["root_predictions"] = json!(net.menu_predictions(&lex, v, &pair)?.0);
            net.refine(
                &lex,
                &klv,
                v,
                &mut native,
                seed_key,
                until,
                64,
                &pool,
                &mut work,
            )?;
            row["native"] = json!(baseline);
            row["afterfield"] = json!(usize::from(native.action != actions[0]));
            row["paired_worlds"] = json!(work.corrected);
            row["reply_rows"] = json!(work.reply_rows);
            row["inner_rows"] = json!(work.inner_rows);
            row["empty_entries"] = json!(work.empty_entries);
            row["unresolved_entries"] = json!(work.unresolved_entries);
            row["reply_changes"] = json!(work.switches);
            row["gap"] = json!(work.margin);
        }
        writeln!(file, "{row}")?;
        Ok(())
    };
    if mode.starts_with("panel") || mode == "rank" {
        let plan = searched_root::read(source.as_ref(), |g| {
            let (v, cs) = g.view_and_candidates()?;
            let mp = g.siblings.each_ref().map(|s| {
                s.settled_spreads
                    .iter()
                    .map(|x| f64::from(x.signum() + 1) * 0.5)
                    .sum::<f64>()
                    / s.settled_spreads.len() as f64
            });
            rank(&v, cs.map(|c| c.action), g.seed, "dev", Some(mp))
        })?;
        ensure!(plan["split"] == "dev" && plan["klv"] == factual::digest(leaves.as_ref())?);
    } else {
        #[derive(serde::Deserialize)]
        struct Witness {
            name: String,
            seed: u64,
            board: Vec<u8>,
            rack: [u8; 27],
            scores: [i32; 2],
            scoreless: u8,
            opponent_count: usize,
            actions: [crab_arena::cf_shard::Key; 2],
        }
        for line in fs::read_to_string(source)?.lines() {
            let w: Witness = serde_json::from_str(line)?;
            let board = w.board.as_slice().try_into()?;
            let mut unseen = [0; 27];
            for t in crab_inference::fixture::unseen(&board, &w.rack) {
                unseen[usize::from(t)] += 1;
            }
            let v = View {
                board,
                unseen,
                rack: w.rack,
                scores: w.scores,
                scoreless: w.scoreless,
                opponent_rack_size: w.opponent_count,
                last: None,
            };
            use crab_arena::cf_shard::Key;
            let acts = w.actions.map(|k| match k {
                Key::Place(p) => Action::Place(p),
                Key::Pass => Action::Pass,
                Key::Exchange(r) => Action::Exchange(r),
            });
            rank(&v, acts, w.seed, &w.name, None)?;
        }
    }
    file.flush()?;
    Ok(())
}

fn responder_menu(
    lex: &Kwg,
    klv: &Klv,
    view: &crab_core::player::View,
    full: bool,
) -> Vec<Candidate> {
    if !full {
        return crab_core::player::shortlist(lex, klv, view, 8);
    }
    let bag = view.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - view.opponent_rack_size;
    let moves = generate(lex, &view.board, &[view.rack], bag);
    let equity = root_field::root_equity(klv, &view.rack, &moves);
    moves
        .into_iter()
        .zip(equity)
        .map(|(m, prior)| Candidate {
            action: m.action,
            score: m.score,
            prior,
            samples: 0,
            mean: 0.,
        })
        .collect()
}

/// Score the deployed eight-action responder menu or its full legal counterpart.
/// Rejected moves are sampled uniformly from the same menu. Each
/// responder decision is chosen before any fresh settlement deal is opened.
pub(super) fn reply_picks(
    kwg: &str,
    leaves: &str,
    checkpoint: &str,
    source: &str,
    out: &str,
    full: bool,
) -> Result<()> {
    use crab_arena::searched_root::afterfield::Scorer;
    use rand::Rng;
    ensure!(factual::digest(kwg.as_ref())? == factual::GRAPH);
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let plan: serde_json::Value =
        serde_json::from_slice(&fs::read(Path::new(source).join("plan.json"))?)?;
    ensure!(plan["split"] == "dev" && plan["klv"] == factual::digest(leaves.as_ref())?);
    let mut net = Scorer::load(checkpoint.as_ref())?;
    let mut seeds = HashSet::new();
    let mut file = BufWriter::new(fs::File::create_new(out)?);
    let mut sidecar = BufWriter::new(fs::File::create_new(
        Path::new(out).with_extension("menus.bin"),
    )?);
    searched_root::read(source.as_ref(), |g| {
        if seeds.len() >= 96 || g.bag < 15 || g.scoreless >= 4 || !seeds.insert(g.seed) {
            return Ok(());
        }
        let (v, cs) = g.view_and_candidates()?;
        let mut rng = StdRng::from_seed(g.identity);
        let deals = Deals::new(&lex, &v);
        let world = deals.sample(rng.next_u64());
        let action = &cs[rng.gen_range(0..2)];
        let consumed = action.action.consumed();
        let view = deals
            .fork(&world)
            .play(action)
            .reply_view()
            .context("nonterminal source")?;
        let menu = responder_menu(&lex, &klv, &view, full);
        ensure!(menu.len() >= 2);
        let (predicted, observations) = net.menu_predictions(&lex, &view, &menu)?;
        let pick = |head: usize| {
            (0..menu.len())
                .max_by(|&a, &b| {
                    predicted[a][head]
                        .total_cmp(&predicted[b][head])
                        .then(b.cmp(&a))
                })
                .unwrap()
        };
        let policy = pick(0);
        let max_terminal = pick(2);
        let rejected = (0..menu.len()).filter(|&j| j != policy).collect::<Vec<_>>()
            [rng.gen_range(0..menu.len() - 1)];
        let indices = [policy, max_terminal, rejected];
        // A selected full-field maximum and its reject fit in one oracle batch.
        sidecar.write_all(&g.seed.to_le_bytes())?;
        sidecar.write_all(&g.identity)?;
        sidecar.write_all(&[indices.len() as u8])?;
        for &i in &indices {
            let mut bytes = Vec::with_capacity(Observation::PACKED + 245);
            observations[i].pack(&mut bytes);
            let mut board = view.board;
            if let Action::Place(slots) = menu[i].action {
                for (square, tile) in crab_core::lanes::placed_tiles(&slots) {
                    board[square] = tile;
                }
            }
            let expected = afterboard::cells(&lex, &board, &view.board);
            ensure!(
                bytes[..225 * 12]
                    .chunks_exact(4)
                    .zip(expected.as_flattened())
                    .all(|(word, &value)| word == value.to_le_bytes()),
                "live child differs from full regeneration"
            );
            bytes.extend(menu[i].prior.to_le_bytes());
            bytes.resize(Observation::PACKED + 245, 0);
            sidecar.write_all(&bytes)?;
        }
        let grade_seeds = (0..32).map(|_| rng.next_u64()).collect::<Vec<_>>();
        let menu_keys = menu
            .iter()
            .map(|c| (crab_arena::cf_shard::Key::from(c.action), c.score))
            .collect::<Vec<_>>();
        writeln!(
            file,
            "{}",
            json!({"seed":g.seed,"source":g.identity,"indices":indices,"heads":predicted,"grade_seeds":grade_seeds,"menu":menu_keys,"full_field":full,
                "view":{"board":view.board.as_slice(),"rack":view.rack,"unseen":view.unseen,
                    "scores":view.scores,"opponent_count":view.opponent_rack_size,"scoreless":view.scoreless},
                "root_consumed":consumed.iter().sum::<u8>(),"root_kept_blank":v.rack[26]>consumed[26],
                "root_unseen_blanks":v.unseen[26],
                "responder_has_blank":view.rack[26]>0,"responder_bag":view.unseen.iter().sum::<u8>() as usize-view.opponent_rack_size})
        )?;
        Ok(())
    })?;
    ensure!(seeds.len() == 96);
    sidecar.flush()?;
    file.flush()?;
    Ok(())
}

pub(super) fn reply_grades(kwg: &Path, leaves: &Path, picks: &Path, output: &Path) -> Result<()> {
    use crab_core::player::View;
    #[derive(serde::Deserialize)]
    struct Position {
        board: Vec<u8>,
        rack: [u8; 27],
        unseen: [u8; 27],
        scores: [i32; 2],
        opponent_count: usize,
        scoreless: u8,
    }
    ensure!(factual::digest(kwg)? == factual::GRAPH);
    ensure!(
        factual::digest(leaves)?
            == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let parts = grades::Parts::new(output, &factual::digest(picks)?)?;
    let text = fs::read_to_string(picks)?;
    ensure!(text.lines().count() == 96);
    let mut seeds = vec![];
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(std::thread::available_parallelism()?.get())
        .build()?;
    for (i, line) in text.lines().enumerate() {
        let mut row: serde_json::Value = serde_json::from_str(line)?;
        seeds.push(row["seed"].as_u64().context("missing seed")?);
        if parts.done(i) {
            continue;
        }
        if parts.paused() {
            return Ok(());
        }
        let p: Position = serde_json::from_value(row["view"].clone())?;
        let v = View {
            board: p.board.as_slice().try_into()?,
            rack: p.rack,
            unseen: p.unseen,
            scores: p.scores,
            scoreless: p.scoreless,
            opponent_rack_size: p.opponent_count,
            last: None,
        };
        let menu = responder_menu(
            &lex,
            &klv,
            &v,
            row["full_field"].as_bool().context("menu scope")?,
        );
        let keys = menu
            .iter()
            .map(|c| (crab_arena::cf_shard::Key::from(c.action), c.score))
            .collect::<Vec<_>>();
        ensure!(row["menu"] == json!(keys));
        let indices: [usize; 3] = serde_json::from_value(row["indices"].clone())?;
        let tape: [u64; 32] = serde_json::from_value(row["grade_seeds"].clone())?;
        ensure!(indices.iter().all(|&j| j < menu.len()) && indices[0] != indices[2]);
        row["settled_spreads"] = json!(grades::spreads(
            &lex, &klv, &v, &menu, indices, &tape, &workers
        )?);
        parts.save(i, &row)?;
    }
    ensure!(seeds.iter().collect::<HashSet<_>>().len() == 96);
    parts.publish(&seeds)
}
