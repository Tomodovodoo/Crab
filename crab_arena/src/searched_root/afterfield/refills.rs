//! Conditional redraws at a simulated leaf. A last-placement redraw leaves
//! the next mover's sampled hand fixed and draws without replacement.
use super::*;
use crab_inference::lane::PhysicalInput;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

#[derive(Clone, Copy)]
pub enum Refill {
    Both,
    Next,
    Last,
}

pub fn shuffle_refills(row: &PhysicalInput, klv: &Klv, seed: u64, which: Refill) -> PhysicalInput {
    let mut out = row.clone();
    if row.is_boundary() || (matches!(which, Refill::Last) && row.context[87] != 1.) {
        return out;
    }
    let c = &mut out.context;
    let rack = |offset: usize| {
        std::array::from_fn::<_, 27, _>(|t| (4. * row.context[offset + t]).round() as u8)
    };
    let [lk, nk, lh, nh] = [rack(0), rack(54), rack(128), rack(96)];
    let fixed_last = if matches!(which, Refill::Next) {
        lh
    } else {
        lk
    };
    let fixed_next = if matches!(which, Refill::Last) {
        nh
    } else {
        nk
    };
    let mut tiles = Vec::new();
    let mut add = [0usize; 2];
    for t in 0..27 {
        let a = lh[t] - fixed_last[t];
        let b = nh[t] - fixed_next[t];
        add[0] += usize::from(a);
        add[1] += usize::from(b);
        let bag = (8. * c[155 + t]).round() as u8;
        tiles.extend(std::iter::repeat_n(t as u8, usize::from(a + b + bag)));
    }
    tiles.shuffle(&mut StdRng::seed_from_u64(seed));
    let mut last = fixed_last;
    let mut next = fixed_next;
    for &t in &tiles[..add[0]] {
        last[usize::from(t)] += 1;
    }
    for &t in &tiles[add[0]..add[0] + add[1]] {
        next[usize::from(t)] += 1;
    }
    let mut bag = [0u8; 27];
    for &t in &tiles[add[0] + add[1]..] {
        bag[usize::from(t)] += 1;
    }
    let nn = next.iter().copied().sum::<u8>();
    let total = bag.iter().copied().sum::<u8>() + nn;
    for t in 0..27 {
        c[27 + t] = f32::from(bag[t] + next[t]) * f32::from(nn) / f32::from(total);
        c[128 + t] = f32::from(last[t]) * 0.25;
        c[96 + t] = f32::from(next[t]) * 0.25;
        c[155 + t] = f32::from(bag[t]) / 8.;
    }
    c[184] = klv.leave_value(&last) / 32.;
    c[185] = klv.leave_value(&next) / 32.;
    out
}
