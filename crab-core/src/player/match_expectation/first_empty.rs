//! What an empty bag is worth where a static rollout meets it.
//!
//! Static moves play an ending badly, and how badly depends on who holds
//! what. So a rollout stops as the bag runs out, lets the side to move make
//! its best static move, and asks a curve fitted to solved endings: 350,000
//! first empty bags of rollouts from 2,000 positions of static games with 1
//! to 27 tiles in the bag (`tools/fit_first_empty.py`). A solve that ran out
//! of nodes counts by its estimate.
//!
//! Checked on 817 positions of recorded matches that no fit has seen, their
//! endings solved under 32,000 nodes. At 8 to 14 tiles, playing on to ply six
//! and reading an older curve there misjudged the gap between two of the best
//! three static moves by 5.2 points of 100, this by 2.9, and by 2.1 with
//! static play to the end known as well. The older way leans 0.8 (0.2) points
//! against each tile a move takes, this 0.2 (0.1) for it. At 5 to 7 tiles the
//! errors are 14.6, 9.5 and 5.6, and without that play to the end this still
//! takes 4.6 (1.9) points off a move that empties the bag. So know it there.
use crate::{Rack, player::{count, points}};

/// Log odds that the side which moves first at an empty bag wins, after its
/// best static move.
struct Weights {
    /// One, its lead after that move / 50, and that bent: tanh(lead / 25).
    lead: [f64; 3],
    /// The same again where the move goes out.
    out: [f64; 3],
    /// Where it does not: every tile it keeps, and every tile of the other.
    left: [f64; 27],
    theirs: [f64; 27],
    /// Its lead times the tiles it keeps / 7, and times the other's / 7.
    tiles: [f64; 2],
    /// Where the other holds seven, which may all go down at once: one, and
    /// the lead.
    full: [f64; 2],
    /// Log odds that static play from there to the end gives it.
    played: f64,
}

const ONE_ON: Weights = Weights {
    lead: [-1.3839, 3.2959, 1.9202],
    out: [1.6230, 1.7739, 3.5246],
    left: [-0.1030, -0.5298, -0.6666, -0.4059, -0.1209, -0.7695, -0.4573, -0.4750, -0.3440, -1.3624, -0.6299, -0.3713, -0.4337, -0.2890, -0.1528, -0.4383, -2.5139, -0.3675, 0.0640, -0.2356, -0.5090, -1.1237, -0.5296, -0.8736, -0.5026, -0.9704, 0.5674],
    theirs: [-0.1519, 0.3624, 0.4237, 0.1960, -0.0792, 0.3848, 0.4537, 0.0544, 0.2682, 1.0338, 0.2715, 0.2993, 0.0704, 0.2613, 0.1202, 0.1795, 1.9422, 0.1962, -0.4921, 0.1648, 0.5159, 1.1641, 0.4771, 0.1081, 0.2694, 0.5482, -1.5984],
    tiles: [-0.4523, 1.6214],
    full: [-0.1015, -1.3676],
    played: 0.0000,
};
const PLAYED: Weights = Weights {
    lead: [-0.8744, -0.3140, 1.6483],
    out: [-0.5779, 1.1552, 1.4436],
    left: [-0.1508, -0.4093, -0.4681, -0.3873, -0.1870, -0.7669, -0.3998, -0.4286, -0.2705, -0.8931, -0.7007, -0.2973, -0.4485, -0.2508, -0.1663, -0.4350, -1.6113, -0.2876, -0.0967, -0.2023, -0.3641, -0.7135, -0.5175, -0.7086, -0.4992, -0.5670, 0.1140],
    theirs: [-0.0960, 0.2820, 0.4441, 0.1975, -0.0082, 0.3709, 0.3158, 0.2065, 0.1896, 1.0734, 0.4120, 0.2116, 0.1640, 0.1818, 0.0635, 0.2269, 1.5533, 0.1737, -0.2204, 0.1476, 0.2798, 0.8794, 0.4188, 0.5064, 0.3698, 0.9210, -0.8805],
    tiles: [-0.5613, 1.9109],
    full: [0.0117, 0.7611],
    played: 0.8385,
};

/// The chance that the side which moves first at an empty bag wins. `lead` is
/// its lead after its best static move, `left` what it then holds and
/// `theirs` the other rack; `played` is its chance by static play to the end,
/// where someone has played that out.
pub fn first_empty(lead: i32, left: &Rack, theirs: &Rack, played: Option<f64>) -> f64 {
    let out = count(left) == 0;
    let lead = if out { lead + 2 * points(theirs) } else { lead };
    if out && lead > 0 {
        return 1.;
    }
    let w = if played.is_some() { &PLAYED } else { &ONE_ON };
    let lead = f64::from(lead) / 50.;
    let bend = (2. * lead).tanh();
    let line = |w: &[f64; 3]| w[0] + w[1] * lead + w[2] * bend;
    let held = |w: &[f64; 27], rack: &Rack| w.iter().zip(rack).map(|(w, &n)| w * f64::from(n)).sum::<f64>();
    let mut odds = line(&w.lead);
    if out {
        odds += line(&w.out);
    } else {
        odds += held(&w.left, left) + held(&w.theirs, theirs)
            + lead * (w.tiles[0] * count(left) as f64 + w.tiles[1] * count(theirs) as f64) / 7.;
        if count(theirs) == 7 {
            odds += w.full[0] + w.full[1] * lead;
        }
    }
    if let Some(p) = played {
        let p = p.clamp(2e-3, 1. - 2e-3);
        odds += w.played * (p / (1. - p)).ln();
    }
    1. / (1. + (-odds).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Seat, klv::Klv, movegen::{Kwg, Prepared}, referee::Referee,
        player::{DrawBag, Rng, State, View, analysis::ending, best, shortlist},
    };
    use rayon::prelude::*;
    use std::{io::Write, sync::atomic::AtomicBool, time::{Duration, Instant}};

    fn rack(tiles: &str) -> Rack {
        let mut r = [0; 27];
        tiles.bytes().for_each(|b| r[if b == b'?' { 26 } else { usize::from(b - b'A') }] += 1);
        r
    }

    #[test]
    fn an_ending_is_worth_more_ahead_out_first_and_against_a_stuck_tile() {
        let (none, few, full) = (rack(""), rack("EN"), rack("AEINRST"));
        assert_eq!(first_empty(-9, &none, &rack("AEIOU"), None), 1.);
        assert!(first_empty(-40, &none, &few, None) < 0.05);
        for played in [None, Some(0.5)] {
            let p = |lead, left, theirs| first_empty(lead, &rack(left), &rack(theirs), played);
            assert!((-20..20).all(|lead| p(lead * 10, "EN", "AEINRST") <= p(lead * 10 + 10, "EN", "AEINRST")));
            assert!(p(0, "EN", "EINQ") > p(0, "EN", "EINR") + 0.1);
            assert!(p(0, "EQ", "EN") < p(0, "ER", "EN") - 0.1);
        }
        assert!(first_empty(0, &few, &full, Some(0.9)) > first_empty(0, &few, &full, Some(0.1)) + 0.2);
    }

    /// Positions of static games, one a game, with neither side 50 ahead.
    fn positions(kwg: &Kwg, klv: &Klv, n: usize, most: usize) -> Vec<(View, u64)> {
        (9_000u64..).filter_map(|seed| {
            let mut game = Referee::new(seed);
            let want = 1 + (seed as usize * 7919) % most;
            for ply in 0..40 {
                let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
                if obs.public.terminal || obs.bag_size == 0 {
                    return None;
                }
                let view = View { last: None, ..View::of(&obs) };
                if obs.bag_size <= want && ply > 0 {
                    return ((view.scores[0] - view.scores[1]).abs() <= 50).then_some((view, seed));
                }
                let top = shortlist(kwg, klv, &view, 1).remove(0);
                game.play(top.action.try_into().unwrap(), |w| kwg.contains_word(w)).ok()?;
            }
            None
        }).take(n).collect()
    }

    /// The rows `tools/fit_first_empty.py` reads, in CRAB_ROWS: 93 numbers for
    /// each of the best three static moves in each of 64 worlds. Position, bag, world,
    /// move, what the rollout says now, the ply of the first empty bag (0:
    /// none), and there the side to move, its lead, its static move's score
    /// and tiles, its rack, the other, what that move uses, and the first
    /// seat's chance by static play and as solved.
    #[test]
    #[ignore = "writes a file: needs CRAB_KWG, CRAB_KLV and CRAB_ROWS"]
    fn writes_first_empty_bags() {
        let env = |k: &str| std::env::var(k).unwrap();
        let read = |k: &str| std::fs::read(env(k)).unwrap();
        let (kwg, klv) = (Kwg::from_bytes(&read("CRAB_KWG")).unwrap(), Klv::from_bytes(&read("CRAB_KLV")).unwrap());
        let halt = AtomicBool::new(false);
        let hard = Instant::now() + Duration::from_secs(86_400);
        let rows: Vec<Vec<f32>> = positions(&kwg, &klv, 2_000, 27).par_iter().enumerate().flat_map(|(n, (view, seed))| {
            let field = shortlist(&kwg, &klv, view, 3);
            let prepared = Prepared::new(&kwg, &view.board);
            let bag = count(&view.unseen) - view.opponent_rack_size;
            let unseen: Vec<u8> = (0..27u8).flat_map(|t| std::iter::repeat_n(t, view.unseen[usize::from(t)].into())).collect();
            let worlds = (0..64u64).flat_map(|w| (0..field.len()).map(move |arm| (w, arm)));
            worlds.map(|(w, arm)| {
                let mut rng = Rng::new(seed ^ (w + 1).wrapping_mul(0xd1342543de82ef95));
                let mut tiles = unseen.clone();
                rng.shuffle(&mut tiles);
                let mut theirs = [0; 27];
                tiles.drain(bag..).for_each(|t| theirs[usize::from(t)] += 1);
                let mut s = State {
                    kwg: &kwg, board: view.board, prepared: prepared.clone(), racks: [view.rack, theirs], bag: DrawBag::new(&tiles).own_ends(),
                    scores: view.scores, turn: 0, scoreless: view.scoreless, terminal: false,
                };
                let (mut draws, mut leaves) = (Rng(rng.next()), [[0; 27]; 2]);
                leaves[0] = s.play(field[arm].action, field[arm].score, &mut draws);
                let mut ply = 1;
                while ply < 6 && !s.terminal && !s.bag.is_empty() {
                    let (action, score) = best(&kwg, &klv, &s);
                    let me = s.turn;
                    leaves[me] = s.play(action, score, &mut draws);
                    ply += 1;
                }
                let mut row = vec![n as f32, bag as f32, w as f32, arm as f32, s.match_points(&klv, &leaves) as f32];
                if !s.terminal && s.bag.is_empty() {
                    let me = s.turn;
                    let (action, score) = best(&kwg, &klv, &s);
                    let used = action.consumed();
                    row.extend([ply, me].map(|x| x as f32));
                    row.extend([s.scores[me] - s.scores[1 - me], score, count(&used) as i32].map(|x| x as f32));
                    row.extend(s.racks[me].iter().chain(&s.racks[1 - me]).chain(&used).map(|&n| f32::from(n)));
                    let ending::Played { p: played, spread, .. } = ending::played(&kwg, &klv, &s);
                    row.extend([played, ending::solved(&kwg, &s, (played, spread), 4_000, [Some(&halt), None, None], hard).unwrap().p].map(|p| p as f32));
                }
                row.resize(93, 0.);
                row
            }).collect::<Vec<_>>()
        }).collect();
        let mut out = std::io::BufWriter::new(std::fs::File::create(env("CRAB_ROWS")).unwrap());
        rows.iter().flatten().for_each(|x| out.write_all(&x.to_le_bytes()).unwrap());
    }
}
