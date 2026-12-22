//! Search a response before the last refill from the responder's information.
//! A block holds the responder rack fixed. The same public response must be
//! played on every private bag order in that block.
use super::super::{
    Candidate, Choice, FixedObjective, Rng, State, Tally, View, best, count, cutoff, endgame,
    match_expectation, points, shortlist,
};
use super::{Deal, Deals};
use crate::{
    klv::Klv,
    movegen::{Action, Kwg, words},
};
use rayon::prelude::*;
use std::time::Instant;

const FINALISTS: usize = 4;
const REFILLS: usize = 4;
const SCOUT_DEALS: usize = 4;
const CONFIRM_DEALS: usize = 16;

type Play = (Action, i32);

#[derive(Default)]
pub struct Decision {
    pub rank: usize,
    pub blocks: u64,
    pub public_menus: u64,
    pub changed_replies: u64,
    pub verified_empty: u64,
    pub unresolved_empty: u64,
    pub adjusted_gap: f64,
    pub correction_se: Option<f64>,
}

fn outcome(s: &State<'_>) -> f64 {
    debug_assert!(s.terminal);
    0.5 * f64::from(1 + (s.scores[0] - s.scores[1]).signum())
}

/// Take a provable winning out even when score plus leave ranks another
/// move first. Both racks are public whenever this check runs.
fn rollout_move(s: &State<'_>, klv: &Klv) -> Play {
    if s.bag.is_empty() {
        let me = s.turn;
        if let Some(row) = words::best_out(&s.prepared, s.kwg.word_map(), &s.racks[me])
            && s.scores[me] - s.scores[1 - me] + row.1 + 2 * points(&s.racks[1 - me]) > 0
        {
            return row;
        }
    }
    best(s.kwg, klv, s)
}

fn finish(mut s: State<'_>, mut draw: Rng, klv: &Klv, until: Instant) -> Option<i32> {
    while !s.terminal {
        if Instant::now() >= until {
            return None;
        }
        let (action, score) = rollout_move(&s, klv);
        s.play(action, score, &mut draw);
    }
    Some(s.scores[0] - s.scores[1])
}

fn settled_mp(spread: i32) -> f64 {
    0.5 * f64::from(1 + spread.signum())
}

/// No table or private draw from this evaluation enters response selection.
fn price(
    mut s: State<'_>,
    mut draw: Rng,
    klv: &Klv,
    until: Instant,
    table: &endgame::v2::Table,
    work: &mut Decision,
) -> Option<f64> {
    while !s.terminal && !s.bag.is_empty() {
        if Instant::now() >= until {
            return None;
        }
        let (a, score) = best(s.kwg, klv, &s);
        s.play(a, score, &mut draw);
    }
    if s.terminal {
        return Some(outcome(&s));
    }
    if Instant::now() >= until {
        return None;
    }
    let proof = endgame::v2::solve_wdl_in(table, s.kwg, &s.reply_view(), until, 256);
    if let Some(wdl) = proof.wdl {
        work.verified_empty += 1;
        return Some(settled_mp(
            if s.turn == 0 { wdl } else { wdl.reverse() } as i32
        ));
    }
    work.unresolved_empty += 1;
    if proof.depth > 0 {
        s.play(proof.best.0, proof.best.1, &mut draw);
    }
    finish(s, draw, klv, until).map(settled_mp)
}

/// Exact ordered public draws at one and two tiles. Exchange is illegal
/// throughout these subgames. Distinct physical copies retain their mass.
fn confirmation(deals: &Deals<'_>, rng: &mut Rng) -> Vec<(Deal, i32)> {
    let v = deals.view;
    let bag = count(&v.unseen) - v.opponent_rack_size;
    if bag > 2 {
        return (0..CONFIRM_DEALS)
            .map(|_| (deals.sample(rng.next()), 1))
            .collect();
    }
    let mut draws = Vec::new();
    for (a, &na) in v.unseen.iter().enumerate().filter(|(_, n)| **n > 0) {
        let mut held = v.unseen;
        held[a] -= 1;
        if bag == 1 {
            draws.push((
                Deal {
                    responder: held,
                    bag: vec![a as u8],
                    exchanges: 0,
                },
                i32::from(na),
            ));
            continue;
        }
        for (b, &nb) in held.iter().enumerate().filter(|(_, n)| **n > 0) {
            let mut rack = held;
            rack[b] -= 1;
            draws.push((
                Deal {
                    responder: rack,
                    bag: vec![a as u8, b as u8],
                    exchanges: 0,
                },
                i32::from(na) * i32::from(nb),
            ));
        }
    }
    draws
}

/// No outer world is available here. Screen all legal responses on the same
/// two-action forecasts, then compare the finalists on independent deals to
/// settlement. The static leader remains eligible on the second tape.
fn response(lex: &Kwg, klv: &Klv, view: &View, seed: u64, until: Instant) -> Option<(Play, bool)> {
    let field = shortlist(lex, klv, view, usize::MAX);
    let play = |i: usize| (field[i].action, field[i].score);
    if field.len() == 1 {
        return Some((play(0), false));
    }
    let deals = Deals::new(lex, view);
    let mut rng = Rng::new(seed);
    let scout: Vec<_> = (0..SCOUT_DEALS).map(|_| deals.sample(rng.next())).collect();
    let mut ranks = Vec::with_capacity(field.len());
    for (i, c) in field.iter().enumerate() {
        let mut sum = 0.;
        for deal in &scout {
            if Instant::now() >= until {
                return None;
            }
            let fork = deals.fork(deal).play(c);
            let own = fork.last_kept;
            let (mut child, mut draw) = fork.into_state();
            if child.terminal {
                sum += outcome(&child);
                continue;
            }
            let reply = rollout_move(&child, klv);
            let kept = child.advance(reply.0, reply.1, reply.0.consumed(), &mut draw);
            let margin = child.value(klv, 0, &[own, kept]);
            sum += match_expectation::value(margin, child.bag.len(), child.turn, child.terminal);
        }
        ranks.push((i, sum));
    }
    ranks.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    ranks.truncate(6);
    if !ranks.iter().any(|r| r.0 == 0) {
        ranks.push((0, 0.));
    }
    let mut returns = vec![(0., 0i64); ranks.len()];
    for (deal, mass) in confirmation(&deals, &mut rng) {
        for ((rank, _), total) in ranks.iter().zip(&mut returns) {
            let (s, draw) = deals.fork(&deal).play(&field[*rank]).into_state();
            let spread = finish(s, draw, klv, until)?;
            total.0 += f64::from(mass) * settled_mp(spread);
            total.1 += i64::from(mass) * i64::from(spread);
        }
    }
    let best = (0..ranks.len())
        .max_by(|&a, &b| {
            returns[a]
                .0
                .total_cmp(&returns[b].0)
                .then(returns[a].1.cmp(&returns[b].1))
                .then(ranks[b].0.cmp(&ranks[a].0))
        })
        .unwrap();
    Some((play(ranks[best].0), ranks[best].0 != 0))
}

struct Block {
    correction: Vec<f64>,
    work: Decision,
}

fn block(
    lex: &Kwg,
    klv: &Klv,
    deals: &Deals<'_>,
    field: &[Candidate],
    seed: u64,
    until: Instant,
) -> Option<Block> {
    let mut rng = Rng::new(seed);
    let rack = deals.sample(rng.next());
    let policy_seed = rng.next();
    let mut work = Decision::default();
    let mut replies = Vec::with_capacity(field.len());
    for c in field {
        let child = deals.fork(&rack).play(c);
        let reply = if let Some(v) = child.reply_view()
            && count(&v.unseen) > v.opponent_rack_size
        {
            let (play, changed) = response(lex, klv, &v, policy_seed, until)?;
            work.public_menus += 1;
            work.changed_replies += u64::from(changed);
            Some(play)
        } else {
            None
        };
        replies.push(reply);
    }
    let mut correction = vec![0.; field.len()];
    let table = endgame::v2::Table::new(1 << 10);
    for _ in 0..REFILLS {
        let deal = rack.resample_bag(rng.next());
        for ((c, &reply), correction) in field.iter().zip(&replies).zip(&mut correction) {
            let fork = deals.fork(&deal).play(c);
            let leave = fork.last_kept;
            let (mut s, mut draw) = fork.into_state();
            let native = s.clone().finish_rollout(
                klv,
                [leave, s.racks[1]],
                &mut Rng::new(draw.0),
                cutoff::DEEP.total_plies - 1,
                Some(until),
                None,
                FixedObjective::MatchExpectation,
            )?;
            if let Some((action, score)) = reply {
                s.play(action, score, &mut draw);
            }
            let value = price(s, draw, klv, until, &table, &mut work)?;
            *correction += (value - native) / REFILLS as f64;
        }
    }
    (Instant::now() < until).then_some(Block { correction, work })
}

/// The anchor must be a fixed-work, common-world D6 field. The independent
/// units of the paired correction are opponent racks, not their bag permutations.
fn refine(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    field: &[Candidate],
    seed: u64,
    max_blocks: u64,
    until: Instant,
    workers: &rayon::ThreadPool,
) -> Decision {
    let mut result = Decision::default();
    if field.len() < 2 || field[0].samples == 0 {
        return result;
    }
    assert!(field.iter().all(|c| c.samples == field[0].samples));
    let deals = Deals::new(lex, v);
    let mut gaps = vec![Tally::default(); field.len()];
    while result.blocks < max_blocks && Instant::now() < until {
        let n = (max_blocks - result.blocks).min(workers.current_num_threads() as u64);
        let first = result.blocks;
        let batch: Vec<_> = workers.install(|| {
            (first..first + n)
                .into_par_iter()
                .map(|ordinal| {
                    block(
                        lex,
                        klv,
                        &deals,
                        field,
                        Rng::new(seed.wrapping_add(ordinal)).next(),
                        until,
                    )
                })
                .collect()
        });
        for b in batch.into_iter().map_while(|b| b) {
            for (gap, &c) in gaps.iter_mut().zip(&b.correction) {
                gap.observe(c - b.correction[0]);
            }
            result.blocks += 1;
            result.public_menus += b.work.public_menus;
            result.changed_replies += b.work.changed_replies;
            result.verified_empty += b.work.verified_empty;
            result.unresolved_empty += b.work.unresolved_empty;
        }
        if result.blocks != first + n {
            break;
        }
    }
    // A one-SE switch is a playing heuristic. It is not a proof of
    // superiority. Keep the anchor if too few independent racks completed.
    if result.blocks >= 8 {
        let mut best = 0.;
        for i in 1..field.len() {
            let gap = field[i].mean - field[0].mean + gaps[i].mean();
            let se = gaps[i].standard_error();
            if gap - se > best {
                best = gap - se;
                result.rank = i;
                result.adjusted_gap = gap;
                result.correction_se = Some(se);
            }
        }
    }
    result
}

pub struct Result {
    pub selected: Candidate,
    pub anchor_worlds: u64,
    pub protected: Action,
    pub nominee: Option<Action>,
    pub correction: Decision,
}

/// Search the approach to the last refill. The independent root nomination
/// and D6 share no selection worlds. Every admitted root receives the same
/// D6 tape, including a nominee outside the classical 64.
pub fn search(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    seed: u64,
    until: Instant,
    replay: Option<u64>,
    workers: &rayon::ThreadPool,
) -> Result {
    let start = Instant::now();
    let grant = until.saturating_duration_since(start);
    let stage = |fraction| {
        if replay.is_some() {
            until
        } else {
            start + grant.mul_f64(fraction)
        }
    };
    let mut field = cutoff::deep_candidates(lex, klv, v);
    let nominee = response(lex, klv, v, seed ^ 0x9efd88a8bb50344a, stage(0.10)).map(|r| r.0);
    if let Some((action, score)) = nominee
        && !field.iter().any(|c| c.action == action)
    {
        field.push(Candidate {
            action,
            score,
            prior: 0.,
            samples: 0,
            mean: 0.,
        });
    }
    let anchor: Choice = cutoff::search_deep_field(
        lex,
        klv,
        v,
        field,
        seed,
        stage(0.43),
        replay.unwrap_or(1024),
        workers,
    );
    let mut protected = 0;
    let mut certified_over_first = false;
    if replay.is_none()
        && count(&v.unseen) - v.opponent_rack_size <= 7
        && Instant::now() < stage(0.60)
    {
        let peg = super::super::depletion::refine_replies_v2(
            lex,
            klv,
            v,
            anchor.clone(),
            seed,
            stage(0.60),
            workers.current_num_threads(),
            6,
            true,
        );
        protected = peg.selected_rank;
        certified_over_first = peg.switched && peg.bounds[0] > 0.;
    }
    let mut finalists = vec![anchor.candidates[protected].clone()];
    for (i, c) in anchor.candidates.iter().enumerate() {
        if i != protected
            && !(certified_over_first && i == 0)
            && (i < FINALISTS || nominee.is_some_and(|p| p.0 == c.action))
        {
            finalists.push(c.clone());
        }
    }
    let correction = refine(
        lex,
        klv,
        v,
        &finalists,
        seed ^ 0xc844a7ca7333847b,
        replay.unwrap_or(u64::MAX),
        until,
        workers,
    );
    Result {
        selected: finalists[correction.rank].clone(),
        anchor_worlds: anchor.rounds,
        protected: finalists[0].action,
        nominee: nominee.map(|p| p.0),
        correction,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::referee::DISTRIBUTION;
    use std::time::Duration;

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn public_draws_and_paired_reduction_on_classical_turn() {
        let data = |env| std::fs::read(std::env::var(env).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&data("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&data("CRAB_KLV")).unwrap();
        // Classical series, deal 13583128109236326528, leg 1, ply 21.
        let rows = [
            ".....M.........",
            ".....A...Y.F...",
            ".....V..WO.IF..",
            ".BOITE.PA..ZA.K",
            "...TENDERED.U.N",
            "......OR.U..N.I",
            "......ID.P.BAHT",
            "......TUNNIES.S",
            "......ER.E.L...",
            "....CODE.A.UM..",
            "....OR.S...GIT.",
            "....YA.....ALA.",
            "........J...OX.",
            "........E....I.",
            ".......RENEGeS.",
        ];
        let mut v = View {
            board: [0; 225],
            rack: [0; 27],
            unseen: DISTRIBUTION,
            opponent_rack_size: 7,
            scores: [359, 295],
            scoreless: 0,
            last: None,
        };
        for (square, c) in rows
            .concat()
            .bytes()
            .enumerate()
            .filter(|(_, c)| *c != b'.')
        {
            let letter = c.to_ascii_uppercase() - b'A';
            v.board[square] = (letter + 1) | if c.is_ascii_lowercase() { 128 } else { 0 };
            v.unseen[if c.is_ascii_lowercase() {
                26
            } else {
                usize::from(letter)
            }] -= 1;
        }
        for c in b"CHILOQW" {
            let i = usize::from(c - b'A');
            v.rack[i] += 1;
            v.unseen[i] -= 1;
        }
        assert_eq!(count(&v.unseen) - v.opponent_rack_size, 3);
        let until = Instant::now() + Duration::from_secs(120);
        let deals = Deals::new(&lex, &v);
        let rack = deals.sample(118);
        let field = shortlist(&lex, &klv, &v, usize::MAX);
        for rest in [1, 2] {
            let c = field
                .iter()
                .find(|c| {
                    matches!(c.action, Action::Place(_)) && count(&c.action.consumed()) == 3 - rest
                })
                .unwrap();
            let view = |seed| {
                deals
                    .fork(&rack.resample_bag(seed))
                    .play(c)
                    .reply_view()
                    .unwrap()
            };
            let (a, b) = (view(2), view(39));
            assert_eq!(
                (a.rack, a.unseen, a.board, a.scores, a.scoreless),
                (b.rack, b.unseen, b.board, b.scores, b.scoreless)
            );
            let fixed = confirmation(&Deals::new(&lex, &a), &mut Rng::new(0));
            let n = 7 + rest as i32;
            assert_eq!(
                fixed.iter().map(|(_, m)| m).sum::<i32>(),
                if rest == 1 { n } else { n * (n - 1) }
            );
            for (deal, mass) in &fixed {
                let mut unseen = deal.responder;
                for t in &deal.bag {
                    unseen[usize::from(*t)] += 1;
                }
                assert_eq!(unseen, a.unseen);
                assert!(*mass > 0);
            }
            assert_eq!(
                response(&lex, &klv, &a, 945, until),
                response(&lex, &klv, &b, 945, until)
            );
        }
        let threads = |n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
        };
        let anchor = cutoff::search_deep_field(
            &lex,
            &klv,
            &v,
            field[..2].to_vec(),
            8,
            until,
            8,
            &threads(1),
        );
        for w in [1, 2] {
            let d = refine(
                &lex,
                &klv,
                &v,
                &anchor.candidates,
                93,
                2,
                until,
                &threads(w),
            );
            assert_eq!(d.blocks, 2);
            let reference = block(
                &lex,
                &klv,
                &deals,
                &anchor.candidates,
                Rng::new(93).next(),
                until,
            )
            .unwrap();
            let next = block(
                &lex,
                &klv,
                &deals,
                &anchor.candidates,
                Rng::new(94).next(),
                until,
            )
            .unwrap();
            assert_eq!(
                d.changed_replies,
                reference.work.changed_replies + next.work.changed_replies
            );
            assert_eq!(
                d.verified_empty,
                reference.work.verified_empty + next.work.verified_empty
            );
        }
    }
}
