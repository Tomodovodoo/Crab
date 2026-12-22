#[path = "reply_rank_sanity/every_ply.rs"]
mod every_ply;
use anyhow::{Context, Result, ensure};
use crab_arena::{
    factual, gen0,
    stage2_tape::{Tape, play, seat},
};
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{View, cutoff::greedy::reply::inspect_world, match_expectation, shortlist},
    referee::Referee,
};
use crab_inference::spatial::{
    Precision,
    leaf::{LeafCritic, LeafCriticInput},
};
use serde_json::json;
use std::{fs, path::Path};

#[derive(Default, Clone, Copy)]
struct Moments {
    n: usize,
    net: f64,
    native: f64,
    net2: f64,
    native2: f64,
    product: f64,
    abs_diff: f64,
}

impl Moments {
    fn add(&mut self, x: f64, y: f64) {
        self.n += 1;
        self.net += x;
        self.native += y;
        self.net2 += x * x;
        self.native2 += y * y;
        self.product += x * y;
        self.abs_diff += (x - y).abs();
    }

    fn report(self) -> serde_json::Value {
        let n = self.n as f64;
        let corr = (self.product - self.net * self.native / n)
            / ((self.net2 - self.net.powi(2) / n) * (self.native2 - self.native.powi(2) / n))
                .sqrt();
        json!({"rows": self.n, "mean_net": self.net/n, "mean_native": self.native/n,
               "mean_abs_diff": self.abs_diff/n, "pearson": corr})
    }
}

fn score(
    net: &LeafCritic,
    inputs: &mut Vec<LeafCriticInput>,
    labels: &mut Vec<(usize, f64)>,
    rank: &mut [Moments; 8],
    gaps: &mut Moments,
) -> Result<()> {
    let mut first = None;
    for (batch, refs) in inputs.chunks(128).zip(labels.chunks(128)) {
        let out = net.predict(batch).map_err(anyhow::Error::msg)?;
        ensure!(out.len() == refs.len());
        for (prediction, &(r, native)) in out.iter().zip(refs) {
            ensure!((0.0..=1.0).contains(&prediction.mp));
            let mp = f64::from(prediction.mp);
            rank[r].add(mp, native);
            if r == 0 {
                first = Some((mp, native));
            } else if let Some((best_mp, best_native)) = first {
                gaps.add(mp - best_mp, native - best_native);
            }
        }
    }
    inputs.clear();
    labels.clear();
    Ok(())
}

type Move = (Action, i32);
type Encoded = (Move, LeafCriticInput);

// The preceding physical mover supplies a public move. The chooser is the other
// seat, whose rack stays fixed throughout every hidden allocation below.
struct Previous {
    view: View,
    chooser_rack: Rack,
    bag: Vec<u8>,
    played: Move,
    exchange_counts: [u16; 2],
}

impl Previous {
    fn new(view: View, chooser_rack: Rack, played: Move, exchange_counts: [u16; 2]) -> Self {
        let mut bag = Vec::new();
        for (i, (&unseen, &held)) in view.unseen.iter().zip(&chooser_rack).enumerate() {
            bag.extend(std::iter::repeat_n(i as u8, usize::from(unseen - held)));
        }
        Self {
            view,
            chooser_rack,
            bag,
            played,
            exchange_counts,
        }
    }

    fn rows(
        &self,
        k: &Kwg,
        l: &Klv,
        chooser: usize,
        hidden: Rack,
        bag: &[u8],
    ) -> Result<Vec<Encoded>> {
        let (rack, opponent, prefix, scores, exchanges) = if chooser == 1 {
            (
                hidden,
                self.chooser_rack,
                vec![self.played],
                self.view.scores,
                self.exchange_counts,
            )
        } else {
            // The first pass makes this the root mover's third ply. Use only a
            // preceding scoring placement in this arm so the scoreless count agrees.
            (
                self.chooser_rack,
                hidden,
                vec![(Action::Pass, 0), self.played],
                [self.view.scores[1], self.view.scores[0]],
                [self.exchange_counts[1], self.exchange_counts[0]],
            )
        };
        let mut unseen = opponent;
        for &t in bag {
            unseen[usize::from(t)] += 1;
        }
        let root = View {
            board: self.view.board,
            rack,
            unseen,
            opponent_rack_size: 7,
            scores,
            scoreless: self.view.scoreless,
            last: None,
        };
        inspect_world(
            k,
            l,
            &root,
            opponent,
            bag,
            4571,
            [0; 27],
            &prefix,
            8,
            exchanges,
            |row| {
                assert!(row.public_choice && row.kept[1] == [0; 27]);
                assert!(row.unassigned.iter().any(|&n| n > 0));
                LeafCriticInput::from_leaf(row)
            },
        )
        .map_err(anyhow::Error::msg)
    }

    fn alternative(&self) -> Option<(Rack, Vec<u8>)> {
        let mut rack = self.view.rack;
        let mut bag = self.bag.clone();
        let used = self.played.0.consumed();
        for (i, &n) in self.view.rack.iter().enumerate() {
            if n == used[i] {
                continue;
            }
            if let Some(at) = bag.iter().position(|&t| usize::from(t) != i) {
                rack[i] -= 1;
                rack[usize::from(bag[at])] += 1;
                bag[at] = i as u8;
                bag.reverse();
                return Some((rack, bag));
            }
        }
        None
    }
}

#[derive(Default, serde::Serialize)]
struct Permutations {
    // Each index is the chooser's seat relative to the rollout root.
    ordinary_positions: [usize; 2],
    depleting_positions: [usize; 2],
    depleting_candidate_pairs: [usize; 2],
    tensor_pairs: [usize; 2],
    same_chosen_action: [usize; 2],
    bag_order_only_comparisons: [usize; 2],
    depleting_positions_with_different_next_draw: [usize; 2],
    max_cuda_mp_difference: f32,
}

impl Permutations {
    fn compare(
        &mut self,
        p: &Previous,
        k: &Kwg,
        l: &Klv,
        net: &LeafCritic,
        bag_size: usize,
        baseline: &[Encoded],
    ) -> Result<()> {
        if !matches!(p.played.0, Action::Place(_)) || p.played.1 == 0 {
            return Ok(());
        }
        let depletes = |mv: Move| {
            matches!(mv.0, Action::Place(_))
                && usize::from(mv.0.consumed().iter().sum::<u8>()) >= bag_size
        };
        let count = baseline.iter().filter(|(mv, _)| depletes(*mv)).count();
        let filled = if count > 0 {
            self.depleting_positions
        } else {
            self.ordinary_positions
        };
        if filled[0] >= 12 {
            return Ok(());
        }
        let Some((hidden, bag)) = p.alternative() else {
            return Ok(());
        };
        ensure!(hidden != p.view.rack && bag != p.bag);
        for chooser in 0..2 {
            let a = if chooser == 1 {
                baseline.to_vec()
            } else {
                p.rows(k, l, chooser, p.view.rack, &p.bag)?
            };
            let b = p.rows(k, l, chooser, hidden, &bag)?;
            let mut reversed = p.bag.clone();
            reversed.reverse();
            let ordered = p.rows(k, l, chooser, p.view.rack, &reversed)?;
            ensure!(
                a == ordered,
                "draw-order permutation changed candidate or tensor"
            );
            self.bag_order_only_comparisons[chooser] += usize::from(reversed != p.bag);
            ensure!(
                a == b,
                "hidden permutation changed candidate or tensor for seat {chooser}, bag {bag_size}"
            );
            ensure!(a.len() == baseline.len());
            let pair: Vec<_> = a
                .iter()
                .chain(&b)
                .chain(&ordered)
                .map(|(_, tensor)| tensor.clone())
                .collect();
            let predictions = net.predict(&pair).map_err(anyhow::Error::msg)?;
            ensure!(
                predictions.len() == pair.len()
                    && predictions.iter().all(|v| (0.0..=1.0).contains(&v.mp))
            );
            let (left, right) = predictions.split_at(a.len());
            let best = |p: &[crab_inference::spatial::leaf::LeafPrediction]| {
                let mut i = 0;
                for j in 1..p.len() {
                    if p[j].mp > p[i].mp {
                        i = j;
                    }
                }
                i
            };
            for alternative in right.chunks_exact(a.len()) {
                for (x, y) in left.iter().zip(alternative) {
                    let diff = (x.mp - y.mp).abs();
                    self.max_cuda_mp_difference = self.max_cuda_mp_difference.max(diff);
                    ensure!(diff <= 1e-6, "hidden permutation changed device value");
                }
                ensure!(
                    a[best(left)].0 == b[best(alternative)].0,
                    "hidden permutation changed action"
                );
            }
            self.same_chosen_action[chooser] += 2;
            self.tensor_pairs[chooser] += 2 * a.len();
            self.depleting_candidate_pairs[chooser] += 2 * count;
            // Both preceding moves are placements here. After the preceding
            // refill, the chooser would draw first at bag_size-1.
            let next_draw = bag_size - 1;
            if count > 0
                && (p.bag[next_draw] != bag[next_draw] || p.bag[next_draw] != reversed[next_draw])
            {
                self.depleting_positions_with_different_next_draw[chooser] += 1;
            }
            if count > 0 {
                self.depleting_positions[chooser] += 1;
            } else {
                self.ordinary_positions[chooser] += 1;
            }
        }
        Ok(())
    }
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (args, every, late, later_k) = match args.as_slice() {
        [flag, rest @ ..] if flag == "--every-ply" => (rest, true, false, 4),
        [flag, rest @ ..] if flag == "--every-ply-late" => (rest, true, true, 4),
        [flag, rest @ ..] if flag == "--every-ply-late-taper" => (rest, true, true, 2),
        args => (args, false, false, 4),
    };
    let [kwg, klv, checkpoint, seed, games] = args else {
        anyhow::bail!("expected [--every-ply|--every-ply-late|--every-ply-late-taper] NWL23_KWG NWL23_KLV CHECKPOINT FIRST_SEED GAMES")
    };
    ensure!(factual::digest(Path::new(kwg))? == factual::GRAPH);
    ensure!(factual::digest(Path::new(klv))? == gen0::KLV_SHA256);
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let leaves = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let net =
        LeafCritic::load(Path::new(checkpoint), Precision::F16).map_err(anyhow::Error::msg)?;
    let start: u64 = seed.parse()?;
    let games: usize = games.parse()?;
    if every {
        return every_ply::run(
            &lex,
            &leaves,
            &net,
            start,
            games,
            late,
            later_k,
            &factual::digest(Path::new(checkpoint))?,
        );
    }
    let mut ranks = [Moments::default(); 8];
    let mut gaps = Moments::default();
    let (mut inputs, mut labels) = (Vec::new(), Vec::new());
    let mut positions = 0;
    let mut permutations = Permutations::default();
    for deal in 0..games {
        let mut game = Referee::new(start.checked_add(deal as u64).context("seed overflow")?);
        let mut tape = Tape::default();
        let mut keeps = [[0; 27]; 2];
        let mut previous: Option<Previous> = None;
        for ply in 0.. {
            let mover = game.observation(seat(0)).public.turn;
            let obs = game.observation(seat(mover));
            if obs.public.terminal || obs.bag_size == 0 || obs.public.scoreless >= 5 {
                break;
            }
            let view = View::of(&obs);
            let field = shortlist(&lex, &leaves, &view, 8);
            if let Some(prior) = previous.as_ref() {
                let public = prior.rows(&lex, &leaves, 1, prior.view.rack, &prior.bag)?;
                ensure!(
                    public.len() == field.len()
                        && public
                            .iter()
                            .zip(&field)
                            .all(|((mv, _), cand)| *mv == (cand.action, cand.score)),
                    "replayed actual rank order disagrees with referee observation"
                );
                permutations.compare(prior, &lex, &leaves, &net, obs.bag_size, &public)?;
                if obs.bag_size >= 8 {
                    positions += 1;
                    for (r, (cand, (_, input))) in field.iter().zip(public).enumerate() {
                        let mut after = game.clone();
                        play(&lex, &mut after, cand.action, cand.score)?;
                        if after.observation(seat(0)).public.terminal {
                            continue;
                        }
                        let mut after_tape = tape;
                        after_tape.push(mover, cand.action, cand.score);
                        let mut after_keeps = keeps;
                        let used = cand.action.consumed();
                        after_keeps[mover] = std::array::from_fn(|i| view.rack[i] - used[i]);
                        let row = after_tape.row(&after, after_keeps, ply + 1, 0);
                        let native = match_expectation::value(
                            row.baseline(&leaves),
                            row.bag.into(),
                            1,
                            false,
                        );
                        inputs.push(input);
                        labels.push((r, native));
                    }
                }
            }
            let best = field.first().context("empty static field")?;
            let other = game.observation(seat(1 - mover)).own.rack;
            previous = Some(Previous::new(
                view.clone(),
                other,
                (best.action, best.score),
                [tape.exchanges[mover], tape.exchanges[1 - mover]],
            ));
            let used = best.action.consumed();
            keeps[mover] = std::array::from_fn(|i| view.rack[i] - used[i]);
            tape.push(mover, best.action, best.score);
            play(&lex, &mut game, best.action, best.score)?;
            if inputs.len() >= 128 {
                score(&net, &mut inputs, &mut labels, &mut ranks, &mut gaps)?;
            }
        }
    }
    score(&net, &mut inputs, &mut labels, &mut ranks, &mut gaps)?;
    ensure!(
        permutations.depleting_positions.iter().all(|&n| n > 0)
            && permutations.ordinary_positions.iter().all(|&n| n > 0)
            && permutations
                .depleting_positions_with_different_next_draw
                .iter()
                .all(|&n| n > 0)
    );
    println!(
        "{}",
        json!({"schema":"crab-reply-public-rank-sanity-v2", "permutations":permutations, "native_reference":"physical_pre_refill", "checkpoint_sha256":factual::digest(Path::new(checkpoint))?,
        "first_seed":start, "deals":games, "positions":positions, "sibling_deltas_to_rank_1":gaps.report(), "rank_1_to_8":ranks.map(Moments::report)})
    );
    Ok(())
}
