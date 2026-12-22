//! One public re-deal for a small two-move tree. All first replies see the
//! same hypothesis. Each responding mover chooses from its own observation.
use super::{Branch, Leaf, Move, Outcome, ReplySearch, Valuation, score_outcomes};
use crate::{
    klv::Klv,
    player::{Rng, View},
};
use rayon::prelude::*;
use std::time::Instant;

fn public_seed(v: &View) -> u64 {
    // Use only observable bytes, in a fixed order. The physical draw stream
    // and the assignment of unseen tiles to the rack and bag do not enter.
    let bytes = v
        .board
        .iter()
        .chain(&v.rack)
        .chain(&v.unseen)
        .copied()
        .chain(v.scores.into_iter().flat_map(i32::to_le_bytes))
        .chain([v.scoreless, v.opponent_rack_size as u8]);
    bytes.fold(0x40a3bd2735d9c897, |seed, byte| {
        (seed ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

fn redeal<'k>(branch: &Branch<'k>) -> Result<Branch<'k>, String> {
    let v = branch.state.reply_view();
    let (_, mut deals) = super::super::teacher::deal_stream(&v, [0; 27], public_seed(&v))?;
    let (rack, bag, stream) = deals.next().expect("unbounded public deal stream");
    let mut hypothesis = branch.clone();
    let other = 1 - branch.state.turn;
    hypothesis.state.racks[other] = rack;
    hypothesis.state.bag = bag;
    hypothesis.draws = Rng::new(stream);
    hypothesis.kept[other] = [0; 27];
    Ok(hypothesis)
}

struct Child<'k> {
    arm: Move,
    state: Branch<'k>,
    responses: Vec<Move>,
}

/// Keep static rank order on an exact tie.
fn best_index<P>(
    outcomes: &[Outcome<P>],
    mover: usize,
    mover_mp: &impl Fn(&P) -> f64,
) -> Result<usize, String> {
    let mut best = 0;
    let mut highest = f64::NEG_INFINITY;
    for (i, p) in outcomes.iter().enumerate() {
        let root = p.root_mp(mover_mp);
        let value = if mover == 0 { root } else { 1. - root };
        if !(0. ..=1.).contains(&value) {
            return Err("invalid tree match points".into());
        }
        if value > highest {
            best = i;
            highest = value;
        }
    }
    Ok(best)
}

pub(super) fn choose<T: Send, P>(
    branches: &mut [Branch<'_>],
    klv: &Klv,
    settings: ReplySearch,
    exchanges: [u16; 2],
    valuation: Valuation,
    workers: &rayon::ThreadPool,
    until: Instant,
    encode: &(impl Fn(Leaf<'_, '_>) -> T + Sync),
    score: &mut impl FnMut(&[T]) -> Result<Option<Vec<P>>, String>,
    mover_mp: &impl Fn(&P) -> f64,
) -> Result<bool, String> {
    // A native settlement of the outer world belongs to the outer evaluator.
    let groups = workers.install(|| {
        branches
            .par_iter()
            .map(|branch| {
                if branch.state.terminal || Instant::now() >= until {
                    return Ok(Vec::new());
                }
                let hypothesis = redeal(branch)?;
                let mut children = Vec::new();
                for arm in hypothesis.moves(klv, settings.k, settings.field) {
                    let mut state = hypothesis.clone();
                    state.play(arm);
                    let responses = if state.state.terminal {
                        Vec::new()
                    } else {
                        state.moves(klv, settings.response_k, settings.field)
                    };
                    children.push(Child {
                        arm,
                        state,
                        responses,
                    });
                }
                Ok(children)
            })
            .collect::<Result<Vec<_>, String>>()
    })?;
    if Instant::now() >= until {
        return Ok(false);
    }

    let counts: Vec<_> = groups.iter().map(Vec::len).collect();
    let mut children: Vec<_> = groups.into_iter().flatten().collect();
    let outcomes = workers.install(|| {
        children
            .par_iter()
            .flat_map_iter(|child| {
                child
                    .responses
                    .iter()
                    .filter(|_| child.responses.len() > 1)
                    .map(|&mv| child.state.chooser_outcome(mv, klv, exchanges, encode))
            })
            .collect()
    });
    let Some(priced) = score_outcomes(outcomes, until, score)? else {
        return Ok(false);
    };
    let mut offset = 0;
    for child in &mut children {
        let n = child.responses.len();
        if n == 0 {
            continue;
        } // The hypothetical reply settled.
        let chosen = if n == 1 {
            0
        } else {
            let i = best_index(
                &priced[offset..offset + n],
                child.state.state.turn,
                mover_mp,
            )?;
            offset += n;
            i
        };
        // Apply the answer to the first mover's shared hypothesis. This is
        // the position whose value that mover compares across first replies.
        child.state.play(child.responses[chosen]);
    }
    let outcomes = workers.install(|| {
        children
            .par_iter()
            .map(|child| child.state.price(klv, exchanges, valuation, false, until, encode))
            .collect()
    });
    let Some(priced) = score_outcomes(outcomes, until, score)? else {
        return Ok(false);
    };

    let mut offset = 0;
    for (branch, n) in branches.iter_mut().zip(counts) {
        if n == 0 {
            continue;
        }
        let chosen = best_index(&priced[offset..offset + n], branch.state.turn, mover_mp)?;
        branch.play(children[offset + chosen].arm);
        offset += n;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Rack, Seat,
        movegen::{Action, Kwg, Prepared},
        player::{
            State,
            cutoff::greedy::{self, BranchHistory, LeafMove},
            static_choice,
        },
        referee::{self, Referee},
    };
    use std::time::Duration;

    #[test]
    fn tree_cost_includes_both_seats_and_joint_cutoff() {
        for k in [1, 2, 4, 8] {
            for response in [1, 2, 4, 8] {
                let setting = ReplySearch::new(k, "tree-low-bag")
                    .unwrap()
                    .with_response_k(response)
                    .unwrap();
                for depth in [2, 4, 6] {
                    for bag in [7, 8, 14, 15] {
                        let scored = if response == 1 { 0 } else { response };
                        let cost = if k > 1 && depth >= 4 && (8..=14).contains(&bag) {
                            k * (scored + 1) + scored + 1
                        } else {
                            1
                        };
                        assert_eq!(setting.max_evaluations(depth, bag), cost);
                    }
                }
            }
        }
        assert!(
            ReplySearch::new(4, "first")
                .unwrap()
                .with_response_k(2)
                .is_err()
        );
    }

    /// The board, responding rack, bag size and public history are identical.
    /// The other rack, draw stream, bag order and private kept leave differ.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn tree_reply_matches_public_information_and_backs_up_opposite_seats() {
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let mut game = Referee::new(73);
        let mut turn = 0;
        let view = loop {
            let obs = game.observation(if turn == 0 { Seat::First } else { Seat::Second });
            let v = View::of(&obs);
            if obs.bag_size <= 14 {
                assert!(obs.bag_size >= 8);
                break v;
            }
            let mv = static_choice(&lex, &klv, &v).action;
            game.play(referee::Action::try_from(mv).unwrap(), |w| {
                lex.contains_word(w)
            })
            .unwrap();
            turn = 1 - turn;
        };
        let (_, mut deals) = greedy::teacher::deal_stream(&view, [0; 27], 73).unwrap();
        let (rack, bag, stream) = deals.next().unwrap();
        let mut first = Branch {
            state: State {
                kwg: &lex,
                board: view.board,
                prepared: Prepared::new(&lex, &view.board),
                racks: [view.rack, rack],
                bag,
                scores: view.scores,
                turn: 0,
                scoreless: view.scoreless,
                terminal: false,
            },
            kept: [[0; 27]; 2],
            draws: Rng::new(stream),
            history: BranchHistory::default(),
            two_ended: false,
        };
        first.play((Action::Pass, 0));
        let reply_view = first.state.reply_view();
        let mut second = first.clone();
        let (_, mut worlds) = greedy::teacher::deal_stream(&reply_view, [0; 27], 901).unwrap();
        let (rack, bag, seed) = worlds.find(|(r, _, _)| r != &first.state.racks[0]).unwrap();
        second.state.racks[0] = rack;
        second.state.bag = bag;
        second.draws = Rng::new(seed);
        second.kept[0] = rack;
        assert_eq!(second.state.reply_view().unseen, reply_view.unseen);

        type Row = ([LeafMove; 2], [Rack; 2], Rack, [i32; 2], u32, bool);
        let encode = |leaf: Leaf<'_, '_>| -> Row {
            (
                leaf.history,
                leaf.kept,
                leaf.unassigned,
                leaf.scores,
                leaf.native_spread.to_bits(),
                leaf.public_choice,
            )
        };
        let run = |mut branch: Branch<'_>| {
            let mut observed = Vec::new();
            let settings = ReplySearch::new(4, "tree-low-bag").unwrap();
            let completed = choose(
                std::slice::from_mut(&mut branch),
                &klv,
                settings,
                [0; 2],
                Valuation::ModelWithEmptyLeaves,
                &pool,
                Instant::now() + Duration::from_secs(30),
                &encode,
                &mut |rows: &[Row]| {
                    let n = observed.len();
                    observed.push(rows.to_vec());
                    match n {
                        0 => {
                            assert_eq!(rows.len(), 8);
                            assert!(rows.iter().all(|r| r.5 && r.1[1] == [0; 27]));
                            // Every responding mover prefers its second-ranked answer.
                            Ok(Some((0..8).map(|i| if i % 2 == 1 { 0.8 } else { 0.2 }).collect()))
                        }
                        1 => {
                            assert_eq!(rows.len(), 4);
                            for (i, r) in rows.iter().enumerate() {
                                assert!(!r.5);
                                assert_eq!(r.0, observed[0][2 * i + 1].0);
                            }
                            // The answerer was root seat 0. Seat 1 takes the reply
                            // whose chosen answer gives that opponent the lowest MP.
                            Ok(Some(vec![0.9, 0.5, 0.3, 0.1]))
                        }
                        _ => panic!("unexpected tree scorer call"),
                    }
                },
                &|p: &f64| *p,
            )
            .unwrap();
            assert!(completed);
            assert_eq!(branch.history.moves[1], observed[0][6].0[0]);
            (branch.history.moves, observed)
        };
        let a = run(first);
        let b = run(second);
        assert_eq!(a, b);

        // At ply three a decision is made again, on the root mover's actual
        // sampled rack. The played answer is the one entering the joint cutoff.
        let pass = crate::player::Candidate {
            action: Action::Pass,
            score: 0,
            prior: 0.,
            samples: 0,
            mean: 0.,
        };
        let mut calls = Vec::new();
        let outcomes = greedy::teacher::reply_worlds(
            &lex,
            &klv,
            &view,
            &[pass],
            [0; 27],
            73,
            1,
            greedy::Horizon::FourFromBag(0),
            [0; 2],
            ReplySearch::new(4, "tree-low-bag").unwrap(),
            &pool,
            Instant::now() + Duration::from_secs(30),
            encode,
            |rows: &[Row]| {
                let n = calls.len();
                calls.push(rows.to_vec());
                match n {
                    0 => Ok((0..8).map(|i| if i % 2 == 1 { 0.8 } else { 0.2 }).collect()),
                    1 => Ok(vec![0.9, 0.5, 0.3, 0.1]),
                    2 => {
                        assert_eq!(rows.len(), 2);
                        assert_eq!(rows[0].0[0], a.0[1]);
                        assert!(rows.iter().all(|r| r.5 && r.1[1] == [0; 27]));
                        Ok(vec![0.2, 0.8])
                    }
                    3 => {
                        assert_eq!(rows.len(), 1);
                        assert!(!rows[0].5);
                        assert_eq!(rows[0].0[0], calls[2][1].0[1]);
                        Ok(vec![0.6])
                    }
                    _ => panic!("unexpected tree stage"),
                }
            },
            |p: &f64| *p,
        )
        .unwrap();
        assert_eq!(outcomes.len(), 1);
        assert!(matches!(
            outcomes[0],
            greedy::teacher::Return::Leaf {
                input: 0.6,
                last_is_root: false
            }
        ));
        assert_eq!(calls.iter().map(Vec::len).collect::<Vec<_>>(), [8, 4, 2, 1]);
    }
}
