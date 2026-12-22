use anyhow::{Result, ensure};
use crab_core::{
    Rack,
    klv::Klv,
    lanes::apply_place,
    movegen::{self, Action, Kwg, Prepared, words},
    player::{
        Candidate, Choice, View,
        cutoff::{self, Allocation, Evaluation, RolloutSchedule},
    },
};
use crab_inference::{
    searched_reply::Query,
    spatial::{
        Net,
        response::{ReplyField, ReplyQuery},
    },
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    sync::{
        RwLock,
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

type Reply = (Action, i32);

#[derive(Default)]
struct Prefetch {
    replies: RwLock<HashMap<Rack, cutoff::PreparedMenu>>,
    next: AtomicU64,
    active: AtomicU64,
    hits: AtomicUsize,
    switches: AtomicUsize,
}
impl cutoff::PrefetchedReplies for Prefetch {
    fn wave(&self, next: u64, arms: u64) {
        self.active.store(arms, Relaxed);
        self.next.store(next, Relaxed);
    }
    fn menu(&self, rack: &Rack) -> Option<cutoff::PreparedMenu> {
        self.replies.try_read().ok()?.get(rack).cloned()
    }
    fn consumed(&self, changed: bool) {
        self.hits.fetch_add(1, Relaxed);
        if changed {
            self.switches.fetch_add(1, Relaxed);
        }
    }
}

pub(super) fn turn(
    net: &Net,
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    bag: usize,
    seed: u64,
    end: Instant,
    pool: &rayon::ThreadPool,
    replies: bool,
) -> Result<(Choice, [Reply; 2], Value)> {
    let start = Instant::now();
    let legal = movegen::generate(lex, &v.board, &[v.rack], bag);
    let eq = crab_arena::root_field::root_equity(klv, &v.rack, &legal);
    let before = Prepared::new(lex, &v.board);
    let query = |m: &movegen::PackedMove, e: f32| {
        ReplyQuery::on_board(
            net.spec().head,
            lex,
            &before,
            v,
            &Candidate {
                action: m.action,
                score: m.score,
                prior: e,
                mean: 0.,
                samples: 0,
            },
        )
        .map_err(anyhow::Error::msg)
    };
    let qs: Vec<_> = legal
        .iter()
        .zip(&eq)
        .map(|(m, &e)| query(m, e))
        .collect::<Result<_>>()?;
    let cells = Query::public_cells(&before, &v.board);
    let bank = net.response_bank(&[cells]).map_err(anyhow::Error::msg)?;
    let scores = bank
        .predict(&[ReplyField {
            board: 0,
            queries: &qs,
        }])
        .map_err(anyhow::Error::msg)?;
    let best = |vs: &[f32]| {
        let i = (0..vs.len())
            .max_by(|&a, &b| {
                vs[a]
                    .total_cmp(&vs[b])
                    .then(legal[b].action.cmp(&legal[a].action))
            })
            .unwrap();
        (legal[i].action, legal[i].score)
    };
    let direct = [best(&eq), best(&scores)];
    let field = crab_arena::root_field::shortlist_by_equity(&legal, &eq, &eq, &scores, 16);
    let admit = start.elapsed();
    if replies
        && net.spec().head == crab_inference::spatial::Head::ResponseControl
        && end.saturating_duration_since(Instant::now()) > Duration::from_millis(12)
    {
        let public = field
            .iter()
            .map(|c| {
                legal
                    .binary_search_by_key(&c.action, |m| m.action)
                    .map(|i| &qs[i])
                    .map_err(|_| anyhow::anyhow!("candidate missing from public field"))
            })
            .collect::<Result<Vec<_>>>()?;
        let (choice, mut stats) = super::response_control::race(
            net, &bank, lex, klv, v, field, &public, seed, end, pool,
        )?;
        stats["admission_us"] = json!(admit.as_micros());
        return Ok((choice, direct, stats));
    }
    // The measured cold bank took 151 ms after 53 ms of root admission.
    // Do not start a second cold encode that cannot finish inside this turn.
    if !replies
        || net.spec().head == crab_inference::spatial::Head::ResponseControl
        || end.saturating_duration_since(Instant::now())
            < (admit * 4).max(Duration::from_millis(15))
    {
        let choice = cutoff::search_deep_field(lex, klv, v, field, seed, end, u64::MAX, pool);
        return Ok((
            choice,
            direct,
            json!({"admission_us":admit.as_micros(),"hits":0}),
        ));
    }
    // The search can always finish a native D6 round while the board bank or
    // the next group of private reply menus is in flight.
    let ready = Prefetch::default();
    let mut queries = 0;
    let mut menus = 0;
    let mut encodes = 0;
    let mut batches = 0;
    let mut gpu_us = 0;
    let mut gen_us = 0;
    let result = std::thread::scope(|scope| -> Result<_> {
        let race = scope.spawn(|| {
            cutoff::search_batched(
                lex,
                klv,
                v,
                field.clone(),
                seed,
                end,
                u64::MAX,
                pool,
                RolloutSchedule {
                    batch_size: 256,
                    total_plies: 6,
                    allocation: Allocation::SuccessiveHalving,
                },
                Evaluation::Prefetched(&ready),
                |_, _| (),
                |_, _, _| unreachable!(),
            )
        });
        let mut boards = vec![];
        let mut public = vec![];
        let mut bank_ids = HashMap::new();
        let mut eligible = vec![];
        let rack_size = v.rack.iter().map(|&c| usize::from(c)).sum::<usize>();
        for (arm, c) in field.iter().enumerate() {
            let (board, placed) = if let Action::Place(s) = c.action {
                (
                    apply_place(&v.board, &s),
                    s.iter().filter(|&&x| x != 0).count(),
                )
            } else {
                (v.board, 0)
            };
            let left = bag.saturating_sub(placed);
            let scoreless = if c.score == 0 { v.scoreless + 1 } else { 0 };
            if left < 8 || scoreless >= 5 {
                continue;
            }
            let id = *bank_ids.entry(board).or_insert_with(|| {
                let id = boards.len();
                let prepared = Prepared::new(lex, &board);
                public.push(Query::public_cells(&prepared, &board));
                let mut inventory = crab_core::referee::DISTRIBUTION;
                for tile in board.into_iter().filter(|&t| t != 0) {
                    inventory[if tile & 128 != 0 {
                        26
                    } else {
                        usize::from(tile - 1)
                    }] -= 1;
                }
                boards.push((board, prepared, inventory));
                id
            });
            eligible.push((
                arm,
                id,
                left,
                scoreless,
                [v.scores[1], v.scores[0] + c.score],
            ));
        }
        if !eligible.is_empty() && Instant::now() < end {
            let now = Instant::now();
            let bank = net.response_bank(&public).map_err(anyhow::Error::msg)?;
            net.synchronize().map_err(anyhow::Error::msg)?;
            gpu_us += now.elapsed().as_micros();
            encodes = public.len();
            // Avoid racing the cold launch against the first native waves.
            let mut racks = cutoff::common_racks(v, seed);
            let mut pointer = 0;
            let mut reserve = Duration::from_millis(5);
            'groups: while end.saturating_duration_since(Instant::now()) > reserve
                && !race.is_finished()
            {
                let next = ready.next.load(Relaxed);
                let arms = ready.active.load(Relaxed);
                if arms == 0 || pointer > next + 32 {
                    std::thread::park_timeout(Duration::from_micros(200));
                    continue;
                }
                while pointer < next + 4 {
                    racks.next();
                    pointer += 1;
                }
                let mut packed = vec![];
                let begin = Instant::now();
                for _ in 0..8 {
                    let rack = racks.next().unwrap();
                    pointer += 1;
                    for &(arm, id, left, scoreless, scores) in &eligible {
                        if arms & (1 << arm) == 0 {
                            continue;
                        }
                        if end.saturating_duration_since(Instant::now()) <= reserve {
                            break 'groups;
                        }
                        let (board, p, inv) = &boards[id];
                        let view = View {
                            board: *board,
                            rack,
                            unseen: std::array::from_fn(|i| inv[i] - rack[i]),
                            opponent_rack_size: rack_size,
                            scores,
                            scoreless,
                            last: None,
                        };
                        let candidates =
                            words::top_k(p, lex.word_map(), &rack, left, |r| klv.leave_value(r), 4);
                        let q = candidates
                            .iter()
                            .map(|b| {
                                ReplyQuery::on_board(
                                    net.spec().head,
                                    lex,
                                    p,
                                    &view,
                                    &Candidate {
                                        action: b.action,
                                        score: b.score,
                                        prior: b.equity,
                                        mean: 0.,
                                        samples: 0,
                                    },
                                )
                                .map_err(anyhow::Error::msg)
                            })
                            .collect::<Result<Vec<_>>>()?;
                        packed.push((arm, rack, id, q, candidates));
                    }
                }
                gen_us += begin.elapsed().as_micros();
                if packed.is_empty() || end.saturating_duration_since(Instant::now()) <= reserve {
                    break;
                }
                let fields: Vec<_> = packed
                    .iter()
                    .map(|(_, _, id, q, _)| ReplyField {
                        board: *id,
                        queries: q,
                    })
                    .collect();
                let start = Instant::now();
                let values = bank.predict(&fields).map_err(anyhow::Error::msg)?;
                let elapsed = start.elapsed();
                gpu_us += elapsed.as_micros();
                reserve = elapsed.max(Duration::from_millis(4)) + Duration::from_millis(1);
                queries += values.len();
                menus += packed.len();
                batches += 1;
                let mut offset = 0;
                let mut updates = HashMap::new();
                for (arm, rack, _, _, moves) in packed {
                    let vals = &values[offset..offset + moves.len()];
                    let i = (0..moves.len())
                        .max_by(|&a, &b| vals[a].total_cmp(&vals[b]).then(b.cmp(&a)))
                        .unwrap();
                    let menu = updates
                        .entry(rack)
                        .or_insert_with(|| vec![None; field.len()]);
                    menu[arm] = Some((moves[i].action, moves[i].score, i != 0));
                    offset += moves.len();
                }
                ensure!(offset == values.len());
                ready
                    .replies
                    .write()
                    .unwrap()
                    .extend(updates.into_iter().map(|(r, m)| (r, m.into())));
            }
        }
        Ok(race.join().expect("D6 race panicked"))
    })?;
    Ok((
        result,
        direct,
        json!({"admission_us":admit.as_micros(),"boards":encodes,"queries":queries,"menus":menus,"batches":batches,
        "hits":ready.hits.load(Relaxed),"changed_replies":ready.switches.load(Relaxed),"gpu_us":gpu_us,"completed_menu_generation_us":gen_us}),
    ))
}
