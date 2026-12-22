//! Rack eligibility for a shared GADDAG walk over up to 64 original worlds.
use crate::{Rack, movegen::Supply};

pub struct Packet<'a> {
    racks: &'a [Rack],
    at_least: [[u64; 7]; 27],
    planes: [[u32; 3]; 64],
    worlds: u64,
}

impl<'a> Packet<'a> {
    pub fn new(racks: &'a [Rack]) -> Self {
        assert!(racks.len() <= 64);
        let mut at_least = [[0; 7]; 27];
        let mut worlds = 0;
        for (world, rack) in racks.iter().enumerate() {
            assert!(rack.iter().map(|&n| usize::from(n)).sum::<usize>() <= 7);
            let bit = 1u64 << world;
            worlds |= bit;
            for (counts, &n) in at_least.iter_mut().zip(rack) {
                for mask in &mut counts[..usize::from(n)] {
                    *mask |= bit;
                }
            }
        }
        let mut planes = [[0; 3]; 64];
        for (planes, rack) in planes.iter_mut().zip(racks) {
            for (i, &count) in rack.iter().enumerate() {
                for (k, plane) in planes.iter_mut().enumerate() {
                    *plane |= u32::from((count >> k) & 1) << i;
                }
            }
        }
        Self {
            planes,
            racks,
            at_least,
            worlds,
        }
    }
}

#[derive(Clone, Copy)]
struct Shared<'a> {
    packet: &'a Packet<'a>,
    spent: Rack,
    worlds: u64,
}

impl Supply for Shared<'_> {
    fn take(mut self, physical: u8) -> Option<Self> {
        let tile = usize::from(physical);
        let count = usize::from(self.spent[tile]);
        self.worlds &= *self.packet.at_least[tile].get(count)?;
        if self.worlds == 0 {
            return None;
        }
        self.spent[tile] += 1;
        Some(self)
    }
}

#[derive(Clone, Copy)]
enum Hybrid<'a> {
    Shared(Shared<'a>),
    Single { bit: u64, remaining: Rack },
}

impl<'a> From<Shared<'a>> for Hybrid<'a> {
    fn from(state: Shared<'a>) -> Self {
        if state.worlds.is_power_of_two() {
            let mut remaining = state.packet.racks[state.worlds.trailing_zeros() as usize];
            for (n, spent) in remaining.iter_mut().zip(state.spent) {
                *n -= spent;
            }
            Self::Single {
                bit: state.worlds,
                remaining,
            }
        } else {
            Self::Shared(state)
        }
    }
}

impl Supply for Hybrid<'_> {
    fn take(self, physical: u8) -> Option<Self> {
        match self {
            Self::Shared(s) => s.take(physical).map(Self::from),
            Self::Single { bit, remaining } => Some(Self::Single {
                bit,
                remaining: remaining.take(physical)?,
            }),
        }
    }
}

impl Packet<'_> {
    /// Emit each placement with the original world bits eligible for it.
    pub fn walk_lane(
        &self,
        prepared: &crate::movegen::Prepared<'_>,
        lane: usize,
        scalar_on_singleton: bool,
        mut emit: impl FnMut(crate::movegen::Action, i32, u64),
    ) {
        if self.worlds == 0 {
            return;
        }
        let start = Shared {
            packet: self,
            spent: [0; 27],
            worlds: self.worlds,
        };
        if scalar_on_singleton {
            prepared.walk_lane(lane, Hybrid::from(start), |action, score, state| {
                let bits = match state {
                    Hybrid::Shared(s) => s.worlds,
                    Hybrid::Single { bit, .. } => bit,
                };
                emit(action, score, bits);
            });
        } else {
            prepared.walk_lane(lane, start, |action, score, s| {
                emit(action, score, s.worlds)
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_tiles_and_high_bit_singleton() {
        let mut racks = [[0; 27]; 64];
        for rack in &mut racks {
            rack[0] = 1;
            rack[26] = 1;
        }
        racks[63][0] = 2;
        racks[63][26] = 2;
        let packet = Packet::new(&racks);
        let start = Shared {
            packet: &packet,
            worlds: u64::MAX,
            spent: [0; 27],
        };
        let mut states = vec![(start, Hybrid::from(start), racks.to_vec())];
        while let Some((shared, hybrid, remaining)) = states.pop() {
            for tile in [0, 1, 26] {
                let mut expected = 0;
                let mut next = remaining.clone();
                for (world, rack) in next.iter_mut().enumerate() {
                    let bit = 1u64 << world;
                    if bit & shared.worlds != 0 && rack[tile] > 0 {
                        rack[tile] -= 1;
                        expected |= bit;
                    }
                }
                let s = shared.take(tile as u8);
                let h = hybrid.take(tile as u8);
                assert_eq!(s.map_or(0, |s| s.worlds), expected);
                assert_eq!(
                    match h {
                        None => 0,
                        Some(Hybrid::Shared(s)) => s.worlds,
                        Some(Hybrid::Single { bit, remaining }) => {
                            assert_eq!(remaining, next[bit.trailing_zeros() as usize]);
                            bit
                        }
                    },
                    expected
                );
                if let (Some(s), Some(h)) = (s, h) {
                    states.push((s, h, next));
                }
            }
        }
    }
}

/// Generate full-board packed replies with shared rack traversal.
pub fn generate(
    kwg: &crate::movegen::Kwg,
    board: &[u8; 225],
    racks: &[Rack],
    bag: usize,
    scalar_on_singleton: bool,
) -> Vec<crate::movegen::PackedMove> {
    use crate::movegen::{Packer, Prepared};
    let packet = Packet::new(racks);
    let prepared = Prepared::new(kwg, board);
    let mut packed = Packer::default();
    for lane in 0..30 {
        packet.walk_lane(&prepared, lane, scalar_on_singleton, |a, score, bits| {
            packed.add(a, score, bits)
        });
    }
    finish_nonplacements(racks, bag, packed)
}

fn finish_nonplacements(
    racks: &[Rack],
    bag: usize,
    mut packed: crate::movegen::Packer,
) -> Vec<crate::movegen::PackedMove> {
    use crate::movegen::nonplacements;
    let mut groups = std::collections::BTreeMap::new();
    for (i, &rack) in racks.iter().enumerate() {
        *groups.entry(rack).or_insert(0u64) |= 1 << i;
    }
    for (rack, bits) in groups {
        nonplacements(rack, bag, |a| packed.add(a, 0, bits));
    }
    packed.finish()
}

fn packet_nonplacements(packet: &Packet, bag: usize) -> Vec<crate::movegen::PackedMove> {
    use crate::movegen::{Action, PackedMove};
    fn visit(state: Shared, next: usize, rows: &mut Vec<PackedMove>) {
        // Constrain the next physical tile so each multiset is visited once.
        for tile in (0..next).rev() {
            if let Some(rest) = state.take(tile as u8) {
                rows.push(PackedMove {
                    action: Action::Exchange(rest.spent),
                    consumed: rest.spent,
                    score: 0,
                    worlds: rest.worlds,
                });
                visit(rest, tile + 1, rows);
            }
        }
    }
    let mut rows = Vec::new();
    if packet.worlds != 0 {
        if bag >= 7 {
            visit(
                Shared {
                    packet,
                    spent: [0; 27],
                    worlds: packet.worlds,
                },
                27,
                &mut rows,
            );
            rows.sort_unstable_by_key(|r| r.action);
        }
        rows.push(PackedMove {
            action: Action::Pass,
            consumed: [0; 27],
            worlds: packet.worlds,
            score: 0,
        });
    }
    rows
}

// Three bit planes hold counts for all 27 physical tile types. For an
// eligible rack, XOR with the spent planes identifies tiles still available.
#[derive(Clone, Copy)]
struct PackedSupply<'a> {
    packet: &'a Packet<'a>,
    worlds: u64,
    spent: [u32; 3],
}
impl Supply for PackedSupply<'_> {
    fn natural_letters(self) -> u32 {
        let mut worlds = self.worlds;
        if worlds.count_ones() > 3 {
            return u32::MAX;
        }
        let mut available = 0;
        while worlds != 0 {
            let rack = self.packet.planes[worlds.trailing_zeros() as usize];
            available |=
                (rack[0] ^ self.spent[0]) | (rack[1] ^ self.spent[1]) | (rack[2] ^ self.spent[2]);
            worlds &= worlds - 1;
        }
        available << 1
    }
    fn take(mut self, tile: u8) -> Option<Self> {
        let [lo, mid, hi] = self.spent;
        let count = ((lo >> tile) & 1) | (((mid >> tile) & 1) << 1) | (((hi >> tile) & 1) << 2);
        self.worlds &= self.packet.at_least[tile as usize].get(count as usize)?;
        if self.worlds == 0 {
            return None;
        }
        let bit = 1 << tile;
        self.spent = [lo ^ bit, mid ^ (bit & lo), hi ^ (bit & lo & mid)];
        Some(self)
    }
}

/// Split canonical anchors by their first lexical arc on the shared worker pool.
pub fn parallel(
    kwg: &crate::movegen::Kwg,
    board: &[u8; 225],
    racks: &[Rack],
    bag: usize,
) -> Vec<crate::movegen::PackedMove> {
    use crate::movegen::{PackedMove, Prepared};
    use rayon::prelude::*;
    let packet = Packet::new(racks);
    let prepared = Prepared::new(kwg, board);
    let lanes: Vec<_> = (0..30)
        .map(|lane| crate::movegen::Lane::new(&prepared, lane))
        .collect();
    let tasks: Vec<_> = lanes
        .iter()
        .flat_map(|lane| {
            lane.starts()
                .into_iter()
                .map(move |(pos, mask)| (lane, pos, mask))
        })
        .collect();
    let (chunks, other) = rayon::join(
        || {
            tasks
                .into_par_iter()
                .fold(Vec::new, |mut rows, (lane, pos, mask)| {
                    lane.anchor(
                        pos,
                        mask,
                        PackedSupply {
                            packet: &packet,
                            spent: [0; 3],
                            worlds: packet.worlds,
                        },
                        &mut |action, score, state| {
                            let crate::movegen::Action::Place(slots) = action else {
                                unreachable!()
                            };
                            rows.push((slots, score, state.worlds));
                        },
                    );
                    rows
                })
                .collect::<Vec<_>>()
        },
        || packet_nonplacements(&packet, bag),
    );
    let count = chunks.iter().map(Vec::len).sum();
    let mut placements = Vec::with_capacity(count);
    for chunk in chunks {
        placements.extend(chunk);
    }
    placements.par_sort_unstable_by_key(|row| row.0);
    let mut packed = Vec::with_capacity(count + other.len());
    placements
        .into_par_iter()
        .map(|(slots, score, worlds)| {
            let mut consumed = [0; 27];
            for slot in slots.into_iter().take_while(|&s| s != 0) {
                consumed[if slot & 32 != 0 {
                    26
                } else {
                    (slot & 31) as usize
                }] += 1;
            }
            PackedMove {
                action: crate::movegen::Action::Place(slots),
                score,
                worlds,
                consumed,
            }
        })
        .collect_into_vec(&mut packed);
    packed.extend(other);
    packed
}
