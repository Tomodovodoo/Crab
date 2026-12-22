//! Test the actual learned reply sequence before granting the every-ply teacher a data window.
use super::{Encoded, Move};
use anyhow::{Context, Result, ensure};
use crab_arena::stage2_tape::{play, seat};
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{View, cutoff::greedy::reply::inspect_world, shortlist},
    referee::Referee,
};
use crab_inference::spatial::leaf::{LeafCritic, LeafCriticInput};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Serialize;

const WIDTH: usize = 4;
const DEPTH: [usize; 3] = [4, 2, 2];
const BANDS: [&str; 3] = ["8-14", "15-30", "31+"];
const MIN_PER_CELL: usize = 4;

#[derive(Clone)]
struct World {
    later_k: usize,
    root: View,
    opponent: Rack,
    bag: Vec<u8>,
    exchanges: [u16; 2],
}

impl World {
    fn rows(&self, lex: &Kwg, klv: &Klv, prefix: &[Move]) -> Result<Vec<Encoded>> {
        inspect_world(
            lex,
            klv,
            &self.root,
            self.opponent,
            &self.bag,
            4571,
            [0; 27],
            prefix,
            if prefix.len() == 1 { WIDTH } else { self.later_k },
            self.exchanges,
            |r| {
                assert!(r.public_choice && r.kept[1] == [0; 27]);
                LeafCriticInput::from_leaf(r)
            },
        )
        .map_err(anyhow::Error::msg)
    }

    fn set_unseen(&mut self) {
        self.root.unseen = self.opponent;
        for &t in &self.bag {
            self.root.unseen[usize::from(t)] += 1;
        }
    }

    fn swap_hidden(&self, prefix: &[Move], remaining: usize) -> Vec<Self> {
        // Draws pop from the end. Changing only the undrawn prefix preserves
        // all preceding refills, including the choosing player's earlier refill.
        let hidden = 1 - prefix.len() % 2;
        let mut available = if hidden == 0 {
            self.root.rack
        } else {
            self.opponent
        };
        for &(mv, _) in prefix.iter().skip(hidden).step_by(2) {
            for (n, used) in available.iter_mut().zip(mv.consumed()) {
                *n = n.saturating_sub(used);
            }
        }
        let mut worlds = Vec::new();
        for (face, &held) in available.iter().enumerate() {
            if held == 0 {
                continue;
            }
            // Prefer a swap that changes the chooser's next physical draw.
            let Some(i) = self.bag[..remaining]
                .iter()
                .rposition(|&t| usize::from(t) != face)
            else {
                continue;
            };
            let mut alt = self.clone();
            let rack = if hidden == 0 {
                &mut alt.root.rack
            } else {
                &mut alt.opponent
            };
            rack[face] -= 1;
            rack[usize::from(alt.bag[i])] += 1;
            alt.bag[i] = face as u8;
            alt.set_unseen();
            worlds.push(alt);
        }
        worlds
    }
}

fn predictions(net: &LeafCritic, rows: &[Encoded]) -> Result<Vec<f32>> {
    let inputs: Vec<_> = rows.iter().map(|(_, x)| x.clone()).collect();
    let scores: Vec<_> = net
        .predict(&inputs)
        .map_err(anyhow::Error::msg)?
        .into_iter()
        .map(|x| x.mp)
        .collect();
    ensure!(
        !scores.is_empty()
            && scores.len() == rows.len()
            && scores.iter().all(|p| (0.0..=1.0).contains(p))
    );
    Ok(scores)
}

fn best(values: &[f32]) -> usize {
    let mut i = 0;
    for j in 1..values.len() {
        if values[j] > values[i] {
            i = j;
        }
    }
    i
}

fn follows_prefix(
    alt: &World,
    lex: &Kwg,
    klv: &Klv,
    net: &LeafCritic,
    prefix: &[Move],
) -> Result<bool> {
    for n in 1..prefix.len() {
        let rows = alt.rows(lex, klv, &prefix[..n])?;
        if rows[best(&predictions(net, &rows)?)].0 != prefix[n] {
            return Ok(false);
        }
    }
    Ok(true)
}

#[derive(Default, Serialize)]
struct Cell {
    choices: usize,
    tensor_pairs: usize,
    cuda_action_pairs: usize,
    changed_next_draw: usize,
    bag_order_pairs: usize,
    depleting_candidate_pairs: usize,
    depleting_with_changed_draw: usize,
    prior_nonstatic_reply: usize,
    same_seat_prior_nonstatic_reply: usize,
    max_mp_difference: f32,
}

impl Cell {
    fn enough(&self, band: usize, ply: usize) -> bool {
        self.choices >= MIN_PER_CELL
            && self.changed_next_draw > 0
            && self.bag_order_pairs > 0
            && (band != 0 || self.depleting_with_changed_draw > 0)
            && (ply != 4 || self.same_seat_prior_nonstatic_reply > 0)
    }

    fn check(
        &mut self,
        world: &World,
        prefix: &[Move],
        remaining: usize,
        base: &[Encoded],
        mp: &[f32],
        lex: &Kwg,
        klv: &Klv,
        net: &LeafCritic,
        earlier_nonstatic: [bool; 2],
    ) -> Result<()> {
        // Both worlds must reach this history by their actual CUDA choices.
        // An earlier decision by the player with the exchanged tile can change.
        let mut accepted = None;
        for alt in world.swap_hidden(prefix, remaining) {
            if follows_prefix(&alt, lex, klv, net, prefix)? {
                accepted = Some(alt);
                break;
            }
        }
        let Some(alt) = accepted else {
            return Ok(());
        };
        let mut ordered = world.clone();
        ordered.bag[..remaining].reverse();
        self.choices += 1;
        self.prior_nonstatic_reply += usize::from(earlier_nonstatic.contains(&true));
        self.same_seat_prior_nonstatic_reply += usize::from(earlier_nonstatic[prefix.len() % 2]);
        let mut alts = vec![alt];
        if ordered.bag != world.bag {
            // Previous draws and all racks were kept fixed in this control.
            ensure!(follows_prefix(&ordered, lex, klv, net, prefix)?);
            alts.push(ordered);
            self.bag_order_pairs += 1;
        }
        let depleting = base
            .iter()
            .filter(|((m, _), _)| {
                matches!(m, Action::Place(_))
                    && usize::from(m.consumed().iter().sum::<u8>()) >= remaining
            })
            .count();
        for alt in alts {
            let other = alt.rows(lex, klv, prefix)?;
            ensure!(
                base == other,
                "candidate or chooser tensor changed on reply ply {}",
                prefix.len() + 1
            );
            let alt_mp = predictions(net, &other)?;
            for (&a, &b) in mp.iter().zip(&alt_mp) {
                let diff = (a - b).abs();
                ensure!(diff <= 1e-6, "CUDA reply MP changed by {diff}");
                self.max_mp_difference = self.max_mp_difference.max(diff);
            }
            ensure!(base[best(mp)].0 == other[best(&alt_mp)].0);
            let changed = world.bag[remaining - 1] != alt.bag[remaining - 1];
            self.changed_next_draw += usize::from(changed);
            self.depleting_with_changed_draw += usize::from(depleting > 0 && changed);
            self.tensor_pairs += base.len();
            self.cuda_action_pairs += 1;
            self.depleting_candidate_pairs += depleting;
        }
        Ok(())
    }
}

type Groups = [[[Cell; 2]; 3]; 3];
fn covered(groups: &Groups, band: usize) -> bool {
    (2..=DEPTH[band]).all(|ply| groups[band][ply - 2].iter().all(|c| c.enough(band, ply)))
}

pub fn run(
    lex: &Kwg,
    klv: &Klv,
    net: &LeafCritic,
    seed: u64,
    limit: usize,
    late: bool,
    later_k: usize,
    sha: &str,
) -> Result<()> {
    let bands = if late { 1 } else { BANDS.len() };
    let mut groups = Groups::default();
    let mut deals = 0;
    for index in 0..limit {
        let id = seed
            .checked_add(index as u64)
            .context("deal seed overflow")?;
        let mut game = Referee::new(id);
        let mut exchanges = [0u16; 2];
        deals += 1;
        for ply in 0.. {
            let actor = game.observation(seat(0)).public.turn;
            let obs = game.observation(seat(actor));
            if obs.public.terminal || obs.bag_size < if late { 2 } else { 8 } {
                break;
            }
            let view = View::of(&obs);
            let root = shortlist(lex, klv, &view, 1).remove(0);
            let mv = (root.action, root.score);
            let band = if obs.bag_size <= 14 {
                0
            } else if obs.bag_size <= 30 {
                1
            } else {
                2
            };
            if (!late || obs.bag_size <= 7) && !covered(&groups, band) && matches!(mv.0, Action::Place(_)) && mv.1 > 0 {
                // Exercise reachable later plies before depletion. The path game
                // still advances with its original move after this fork.
                let mv = if late {
                    crab_core::player::cutoff::deep_candidates(lex, klv, &view)
                        .into_iter().filter(|c| matches!(c.action, Action::Place(_)) && c.score > 0)
                        .min_by_key(|c| c.action.consumed().iter().sum::<u8>())
                        .map_or(mv, |c| (c.action, c.score))
                } else { mv };
                let opponent = game.observation(seat(1 - actor)).own.rack;
                let mut bag = Vec::new();
                for (i, (&pool, &held)) in view.unseen.iter().zip(&opponent).enumerate() {
                    bag.extend(std::iter::repeat_n(i as u8, usize::from(pool - held)));
                }
                bag.shuffle(&mut StdRng::seed_from_u64(id ^ ((ply as u64 + 1) << 32)));
                let world = World {
                    later_k,
                    root: view,
                    opponent,
                    bag,
                    exchanges: [exchanges[actor], exchanges[1 - actor]],
                };
                let mut prefix = vec![mv];
                let mut remaining = world
                    .bag
                    .len()
                    .saturating_sub(usize::from(mv.0.consumed().iter().sum::<u8>()));
                let mut nonstatic = [false; 2];
                for choice_ply in 2..=DEPTH[band] {
                    if remaining == 0 {
                        break;
                    }
                    let chooser = (actor + choice_ply - 1) % 2;
                    let cell = &mut groups[band][choice_ply - 2][chooser];
                    if choice_ply == DEPTH[band] && cell.enough(band, choice_ply) {
                        break;
                    }
                    let rows = world.rows(lex, klv, &prefix)?;
                    let mp = predictions(net, &rows)?;
                    if !cell.enough(band, choice_ply) {
                        cell.check(
                            &world, &prefix, remaining, &rows, &mp, lex, klv, net, nonstatic,
                        )?;
                    }
                    let rank = best(&mp);
                    nonstatic[(choice_ply - 1) % 2] |= rank != 0;
                    let chosen = rows[rank].0;
                    // Placement prefixes have deterministic draw counts and no
                    // exchange insertions. Every possible reply is still scored.
                    if !matches!(chosen.0, Action::Place(_)) || chosen.1 == 0 {
                        break;
                    }
                    remaining = remaining
                        .saturating_sub(usize::from(chosen.0.consumed().iter().sum::<u8>()));
                    prefix.push(chosen);
                }
            }
            if (0..bands).all(|b| covered(&groups, b)) {
                break;
            }
            exchanges[actor] += u16::from(matches!(mv.0, Action::Exchange(_)));
            play(lex, &mut game, mv.0, mv.1)?;
        }
        if (0..bands).all(|b| covered(&groups, b)) {
            break;
        }
    }
    let mut rows = Vec::new();
    for b in 0..bands {
        for ply in 2..=DEPTH[b] {
            for chooser in 0..2 {
                rows.push(serde_json::json!({"root_bag":if late { "2-7" } else { BANDS[b] },"reply_ply":ply,"physical_chooser":chooser,
                    "counts":groups[b][ply-2][chooser]}));
            }
        }
    }
    let complete = (0..bands).all(|b| covered(&groups, b));
    println!(
        "{}",
        serde_json::json!({"schema":"crab-every-ply-public-permutation-v1","checkpoint_sha256":sha,
        "depth_by_band":&DEPTH[..bands],"reply_k":WIDTH,"reply_later_k":later_k,"first_seed":seed,"deals":deals,"complete":complete,"groups":rows})
    );
    ensure!(
        complete,
        "insufficient distinct hidden worlds in one or more bands or plies"
    );
    Ok(())
}
