//! Frozen finalists on fresh common deals. The scalar playing search and this
//! teacher use the same physical State, move generator and cutoff encoder.
use super::{BranchHistory, Horizon, Leaf, encode_state};
use crate::{
    Rack,
    klv::Klv,
    movegen::{Kwg, Prepared},
    player::{
        Candidate, DrawBag, Rng, State, View, best, count, cutoff::next_deal, match_expectation,
    },
};
use rayon::prelude::*;

pub enum Return<T> {
    /// Physical settlement, already in the root mover's orientation.
    Settled(i32),
    /// The leaf distribution is in the last mover's orientation.
    Leaf { input: T, last_is_root: bool },
}

pub fn worlds<T: Send>(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    arms: &[Candidate],
    opponent_keep: Rack,
    seed: u64,
    n: usize,
    horizon: Horizon,
    root_exchanges: [u16; 2],
    workers: &rayon::ThreadPool,
    encode: impl Fn(Leaf<'_, '_>) -> T + Sync,
) -> Result<Vec<Return<T>>, String> {
    rollouts(
        kwg,
        klv,
        view,
        arms,
        opponent_keep,
        seed,
        n,
        Some(horizon),
        root_exchanges,
        workers,
        encode,
    )
}

/// Play the frozen root arms on identical hidden deals through actual settlement.
/// Every continuation move is the engine's exact-generator static best move.
pub fn settlements(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    arms: &[Candidate],
    opponent_keep: Rack,
    seed: u64,
    n: usize,
    workers: &rayon::ThreadPool,
) -> Result<Vec<i32>, String> {
    let rows = rollouts(
        kwg,
        klv,
        view,
        arms,
        opponent_keep,
        seed,
        n,
        None,
        [0; 2],
        workers,
        |_| unreachable!("terminal playout has no neural cutoff"),
    )?;
    Ok(rows
        .into_iter()
        .map(|r| match r {
            Return::Settled(s) => s,
            Return::Leaf { .. } => unreachable!("terminal playout has no leaf"),
        })
        .collect())
}

/// The native screen and the main reply search each start a stream from
/// the same immutable law. Inner reply sampling never calls this function.
pub(super) fn root_stream<'a>(
    view: &'a View,
    known: Rack,
    seed: u64,
    belief: Option<&'a crate::belief::RootBelief>,
) -> Result<(usize, impl Iterator<Item = (Rack, DrawBag, u64)> + 'a), String> {
    if belief.is_some() && known != [0;27] {
        return Err("cannot combine a rack oracle with inferred racks".into());
    }
    if count(&known) > view.opponent_rack_size ||
        known.iter().zip(view.unseen).any(|(&n,u)| n>u) ||
        count(&view.unseen)<view.opponent_rack_size {
        return Err("invalid known or unseen tiles".into());
    }
    let mut dealer = super::super::Dealer::new(view, seed, Some(known));
    Ok((dealer.bag_size(), std::iter::from_fn(move || Some(dealer.root_world(view, belief)))))
}

/// `root_stream` with each world's traced leave, for weighted beliefs.
pub(super) fn root_stream_traced<'a>(
    view: &'a View,
    known: Rack,
    seed: u64,
    belief: Option<&'a crate::belief::RootBelief>,
) -> Result<(usize, impl Iterator<Item = ((Rack, DrawBag, u64), crate::belief::snis::TracedLeave)> + 'a), String> {
    let _ = root_stream(view, known, seed, None)?;
    if belief.is_some() && known != [0;27] {
        return Err("cannot combine a rack oracle with inferred racks".into());
    }
    let mut dealer = super::super::Dealer::new(view, seed, Some(known));
    Ok((dealer.bag_size(), std::iter::from_fn(move || Some(dealer.root_world_traced(view, belief)))))
}

#[test]
#[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
fn rack_belief_hybrid_stream_preserves_uniform_and_conserves_physical_tiles() {
    use crate::{Seat, belief::{RackBelief, RootBelief}, referee::{Action, Referee}};
    use std::time::{Duration, Instant};
    let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
    let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
    let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
    let mut game = Referee::new(73);
    let deadline = Instant::now()+Duration::from_secs(60);
    // Hide the discarded tiles. Partial exchanges must still prepare a
    // posterior and leave exactly the physical complement in the bag.
    {
        let obs = game.observation(Seat::First);
        let mut view = View::of(&obs);
        view.last = Some(crate::belief::LastMove::new(
            view.board, view.unseen, obs.bag_size, crate::belief::Seen::Exchange(3)
        ).unwrap());
        let net = RootBelief::prepare(&lex, &klv, &view, RackBelief::RackNet, 11, deadline).unwrap();
        let stream = root_stream(&view, [0;27], 11, Some(&net)).unwrap().1;
        for (mut rack, bag, _) in stream.take(32) {
            assert_eq!(count(&rack),7);
            for &t in bag.iter() {rack[t as usize]+=1;}
            assert_eq!(rack,view.unseen);
        }
    }
    let mut checked = [false; 3];
    for ply in 0..50 {
        let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
        if obs.bag_size == 0 || obs.public.terminal { break }
        let view = View::of(&obs);
        let band = usize::from(obs.bag_size < 15) + usize::from(obs.bag_size < 8);
        let prepare = |mode| RootBelief::prepare(&lex, &klv, &view, mode, 11, deadline);
        assert!(prepare(RackBelief::Uniform).is_none());
        let net = prepare(RackBelief::RackNet);
        let law = prepare(RackBelief::Bayesian(3.));
        assert_eq!(net.is_some(), law.is_some());
        assert_eq!(law.is_some(), view.last.as_ref().is_some_and(|last|last.draws()<7));
        if let Some(law) = law {
            checked[band] = true;
            let mut original = deal_stream(&view, [0;27], 11).unwrap().1;
            let mut uniform = root_stream(&view, [0;27], 11, None).unwrap().1;
            let mut informed = root_stream(&view, [0;27], 11, Some(&law)).unwrap().1;
            let mut learned = root_stream(&view, [0;27], 11, net.as_ref()).unwrap().1;
            for _ in 0..32 {
                let (a,b,c) = original.next().unwrap();
                let (x,y,z) = uniform.next().unwrap();
                assert_eq!((a,&b[..],c), (x,&y[..],z));
                for (mut rack, bag, _) in [informed.next().unwrap(), learned.next().unwrap()] {
                    assert_eq!(count(&rack),7);
                    for &t in bag.iter() {rack[t as usize]+=1;}
                    assert_eq!(rack,view.unseen);
                }
            }
        }
        let action = match ply {
            0 => Action::Pass,
            1 => Action::Exchange(obs.own.rack),
            _ => crate::player::static_choice(&lex,&klv,&view).action.try_into().unwrap(),
        };
        game.play(action,|word|lex.contains_word(word)).unwrap();
    }
    assert_eq!(checked,[true;3]);
}

pub(super) fn deal_stream(
    view: &View,
    opponent_keep: Rack,
    seed: u64,
) -> Result<(usize, impl Iterator<Item = (Rack, DrawBag, u64)>), String> {
    let held = view
        .opponent_rack_size
        .checked_sub(count(&opponent_keep))
        .ok_or("opponent keep exceeds rack")?;
    let mut tiles = Vec::new();
    for (t, (&unseen, &known)) in view.unseen.iter().zip(&opponent_keep).enumerate() {
        let n = unseen
            .checked_sub(known)
            .ok_or("opponent keep exceeds unseen")?;
        tiles.extend(std::iter::repeat_n(t as u8, usize::from(n)));
    }
    let bag_size = tiles.len().checked_sub(held).ok_or("invalid unseen pool")?;
    let mut rng = Rng::new(seed);
    let deals = std::iter::from_fn(move || {
        let (mut rack, bag, stream) = next_deal(&mut rng, &mut tiles, held);
        for (r, k) in rack.iter_mut().zip(opponent_keep) {
            *r += k;
        }
        Some((rack, DrawBag::new(bag), stream))
    });
    Ok((bag_size, deals))
}

/// Price frozen arms with the supplied reply search on fresh shared worlds.
/// Apply each selected reply on its physical world before pricing the target.
pub fn reply_worlds<T, P>(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    arms: &[Candidate],
    opponent_keep: Rack,
    seed: u64,
    n: usize,
    horizon: Horizon,
    root_exchanges: [u16; 2],
    settings: super::reply::ReplySearch,
    workers: &rayon::ThreadPool,
    until: std::time::Instant,
    encode: impl Fn(Leaf<'_, '_>) -> T + Sync,
    mut score: impl FnMut(&[T]) -> Result<Vec<P>, String>,
    mover_mp: impl Fn(&P) -> f64,
) -> Result<Vec<Return<P>>, String>
where
    T: Send,
    P: Send,
{
    if arms.is_empty() || n == 0 {
        return Err("held-out reply pricing requires arms and worlds".into());
    }
    let (bag_size, stream) = deal_stream(view, opponent_keep, seed)?;
    let deals: Vec<_> = stream.take(n).collect();
    let mut result = Vec::with_capacity(n * arms.len());
    for chunk in deals.chunks((128 / arms.len()).max(1)) {
        let outcomes = super::reply::batch(
            kwg,
            klv,
            view,
            arms,
            chunk,
            opponent_keep,
            horizon.plies(bag_size),
            settings,
            None,
            root_exchanges,
            super::Valuation::ModelWithEmptyLeaves,
            workers,
            until,
            None,
            &encode,
            &mut score,
            &mover_mp,
        )?
        .ok_or("held-out reply pricing timed out")?;
        for outcome in outcomes {
            result.push(match outcome {
                super::reply::Outcome::Settled(s) => Return::Settled(s),
                super::reply::Outcome::Leaf {
                    prediction,
                    last_is_root,
                } => Return::Leaf {
                    input: prediction,
                    last_is_root,
                },
                super::reply::Outcome::Empty { .. } => {
                    return Err("teacher requires a distribution at every unsettled cutoff".into());
                }
            });
        }
    }
    Ok(result)
}

fn rollouts<T: Send>(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    arms: &[Candidate],
    opponent_keep: Rack,
    seed: u64,
    n: usize,
    horizon: Option<Horizon>,
    root_exchanges: [u16; 2],
    workers: &rayon::ThreadPool,
    encode: impl Fn(Leaf<'_, '_>) -> T + Sync,
) -> Result<Vec<Return<T>>, String> {
    let (bag_size, stream) = deal_stream(view, opponent_keep, seed)?;
    let deals: Vec<_> = stream.take(n).collect();
    let depth = horizon.map_or(usize::MAX, |h| h.plies(bag_size));
    let prepared = Prepared::new(kwg, &view.board);
    let result = workers.install(|| {
        (0..n * arms.len())
            .into_par_iter()
            .map(|job| {
                let (rack, bag, stream) = deals[job / arms.len()];
                let root = &arms[job % arms.len()];
                let mut state = State {
                    kwg,
                    board: view.board,
                    prepared: prepared.clone(),
                    racks: [view.rack, rack],
                    bag,
                    scores: view.scores,
                    turn: 0,
                    scoreless: view.scoreless,
                    terminal: false,
                };
                let mut draws = Rng::new(stream);
                let mut keeps = [[0; 27], opponent_keep];
                let mut history = BranchHistory::default();
                for ply in 0..depth {
                    let (action, score) = if ply == 0 {
                        (root.action, root.score)
                    } else {
                        best(kwg, klv, &state)
                    };
                    let mover = state.turn;
                    history.push(mover, action, score);
                    keeps[mover] = state.play(action, score, &mut draws);
                    if state.terminal {
                        return Return::Settled(state.scores[0] - state.scores[1]);
                    }
                }
                let spread = state.value(klv, 0, &keeps);
                let mp = match_expectation::value(spread, state.bag.len(), state.turn, false);
                Return::Leaf {
                    input: encode_state(
                        &state,
                        keeps,
                        spread,
                        mp,
                        history,
                        root_exchanges,
                        &encode,
                    ),
                    last_is_root: state.turn == 1,
                }
            })
            .collect()
    });
    Ok(result)
}
/// Four frozen finalists on the teacher's physical deal stream. Stop at
/// natural settlement or certify the root-relative WDL at first empty bag.
pub fn greedy_exact_worlds(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    arms: &[Candidate],
    opponent_keep: Rack,
    seed: u64,
    n: usize,
    workers: &rayon::ThreadPool,
) -> Result<Vec<Option<f64>>, String> {
    use crate::player::endgame::v2;
    use std::{
        cmp::Ordering,
        time::{Duration, Instant},
    };
    thread_local! { static TABLE: v2::Table = v2::Table::new(1 << 14); }
    let (_, stream) = deal_stream(view, opponent_keep, seed)?;
    let deals: Vec<_> = stream.take(n).collect();
    let prepared = Prepared::new(kwg, &view.board);
    Ok(workers.install(|| {
        (0..n * arms.len())
            .into_par_iter()
            .map(|job| {
                let (rack, bag, stream) = deals[job / arms.len()];
                let root = &arms[job % arms.len()];
                let mut state = State {
                    kwg,
                    board: view.board,
                    prepared: prepared.clone(),
                    racks: [view.rack, rack],
                    bag,
                    scores: view.scores,
                    turn: 0,
                    scoreless: view.scoreless,
                    terminal: false,
                };
                let mut rng = Rng::new(stream);
                state.play(root.action, root.score, &mut rng);
                while !state.terminal && !state.bag.is_empty() {
                    let (action, score) = best(kwg, klv, &state);
                    state.play(action, score, &mut rng);
                }
                let order = if state.terminal {
                    Some(state.scores[0].cmp(&state.scores[1]))
                } else {
                    TABLE
                        .with(|table| {
                            v2::fixed_in(
                                table,
                                kwg,
                                &state.reply_view(),
                                Instant::now() + Duration::from_secs(5),
                                1_000_000,
                                false,
                            )
                            .wdl
                        })
                        .map(|w| if state.turn == 0 { w } else { w.reverse() })
                };
                order.map(|w| match w {
                    Ordering::Less => 0.,
                    Ordering::Equal => 0.5,
                    Ordering::Greater => 1.,
                })
            })
            .collect()
    }))
}
