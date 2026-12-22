//! KLV2 leave values: a little-endian node count, a KWG whose root DAWG holds
//! every sorted leave, a value count and one f32 per leave in DAWG word order.
//! Graph tiles are 0 for the blank and 1..=26 for A through Z.
use crate::{Rack, movegen::PackedMove};

const ARC: u32 = 0x3fffff;
const END: u32 = 1 << 22;
const ACCEPT: u32 = 1 << 23;
const OPEN: u32 = u32::MAX;

/// Cheap to clone: the tables are shared, so a root belief can keep its own
/// handle for leave lookups while worlds are sampled.
#[derive(Clone)]
pub struct Klv(std::sync::Arc<Tables>);

pub struct Tables {
    /// SHA-256 of the file, naming the leave values a model was trained on.
    sha256: [u8; 32],
    nodes: Vec<u32>,
    /// Words reachable from each node and from its later siblings.
    counts: Vec<u32>,
    values: Vec<f32>,
    /// Dense English letter lookup for each distinct sibling-list start.
    lists: Vec<[u32; 27]>,
    list_id: Vec<usize>,
}

fn word(bytes: &[u8], at: usize) -> Result<u32, String> {
    let end = at.checked_add(4).filter(|&end| end <= bytes.len());
    let end = end.ok_or("truncated KLV2")?;
    Ok(u32::from_le_bytes(bytes[at..end].try_into().unwrap()))
}

fn count(nodes: &[u32], counts: &mut [u32], p: usize) -> Result<u32, String> {
    if counts[p] == OPEN {
        return Err("cyclic KLV2 graph".into());
    }
    if counts[p] == 0 {
        counts[p] = OPEN;
        let n = nodes[p];
        let mut total = u32::from(n & ACCEPT != 0);
        if n & ARC != 0 {
            total += count(nodes, counts, (n & ARC) as usize)?;
        }
        if n & END == 0 {
            total += count(nodes, counts, p + 1)?;
        }
        counts[p] = total;
    }
    Ok(counts[p])
}

impl std::ops::Deref for Klv {
    type Target = Tables;
    fn deref(&self) -> &Tables {
        &self.0
    }
}

impl Klv {
    /// SHA-256 of the bytes these tables were read from.
    pub fn sha256(&self) -> [u8; 32] {
        self.sha256
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let node_count = word(bytes, 0)? as usize;
        let values_at = 4 + 4 * node_count;
        let value_count = word(bytes, values_at)? as usize;
        if bytes.len() != values_at + 4 + 4 * value_count {
            return Err("KLV2 length disagrees with its header".into());
        }
        let read = |at: usize, n: usize| {
            bytes[at..at + 4 * n]
                .chunks_exact(4)
                .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
        };
        let nodes: Vec<u32> = read(4, node_count).collect();
        if nodes.last().is_none_or(|n| n & END == 0)
            || nodes
                .iter()
                .any(|n| (n & ARC) as usize >= nodes.len() || n >> 24 > 26)
        {
            return Err("invalid English KLV2 graph".into());
        }
        let mut counts = vec![0; nodes.len()];
        let root = (nodes[0] & ARC) as usize;
        if root == 0 || count(&nodes, &mut counts, root)? as usize != value_count {
            return Err("KLV2 value count disagrees with its graph".into());
        }
        let mut lists = vec![[0; 27]];
        let mut list_id = vec![0; nodes.len()];
        for start in nodes.iter().map(|n| (n & ARC) as usize) {
            if start == 0 || list_id[start] != 0 {
                continue;
            }
            let mut letters = [0; 27];
            for (p, &node) in nodes.iter().enumerate().skip(start) {
                let entry = &mut letters[(node >> 24) as usize];
                if *entry == 0 {
                    *entry = p as u32;
                }
                if node & END != 0 {
                    break;
                }
            }
            list_id[start] = lists.len();
            lists.push(letters);
        }
        use sha2::Digest;
        Ok(Self(std::sync::Arc::new(Tables {
            sha256: sha2::Sha256::digest(bytes).into(),
            lists,
            list_id,
            nodes,
            counts,
            values: read(values_at + 4, value_count)
                .map(f32::from_bits)
                .collect(),
        })))
    }

    /// Returns zero for the empty leave and for leaves absent from the table,
    /// as Macondo's KLV.LeaveValue does.
    pub fn leave_value(&self, leave: &Rack) -> f32 {
        // Blank first, then A through Z: the table's sorted tile order.
        let mut tiles = (0..27u32)
            .flat_map(|t| std::iter::repeat_n(t, usize::from(leave[(t as usize + 26) % 27])));
        let Some(mut want) = tiles.next() else {
            return 0.0;
        };
        let mut p = (self.nodes[0] & ARC) as usize;
        let mut index = 0;
        while p != 0 {
            index += self.counts[p];
            while self.nodes[p] >> 24 != want {
                if self.nodes[p] & END != 0 {
                    return 0.0;
                }
                p += 1;
            }
            index -= self.counts[p];
            let accepts = self.nodes[p] & ACCEPT != 0;
            match tiles.next() {
                None if accepts => return self.values[index as usize],
                None => return 0.0,
                Some(next) => want = next,
            }
            index += u32::from(accepts);
            p = (self.nodes[p] & ARC) as usize;
        }
        0.0
    }

    /// Value every subset of the numbered rack tiles in a single DAWG walk.
    /// A repeated letter occupies separate slots with identical tile values.
    pub(crate) fn subset_values(&self, tiles: &[u8]) -> [f32; 128] {
        let mut slots = [(0, 0u8); 7];
        // Slot numbering puts blanks last. The KLV orders them first.
        let blanks = tiles.partition_point(|&tile| tile < 26);
        for (out, i) in slots.iter_mut().zip((blanks..tiles.len()).chain(0..blanks)) {
            *out = (u32::from((tiles[i] + 1) % 27), 1 << i);
        }
        let mut values = [0.; 128];
        self.visit_subsets(
            (self.nodes[0] & ARC) as usize,
            0,
            &slots[..tiles.len()],
            0,
            &mut values,
        );
        values
    }

    fn visit_subsets(
        &self,
        start: usize,
        index: u32,
        slots: &[(u32, u8)],
        kept: u8,
        values: &mut [f32; 128],
    ) {
        let end_index = index + self.counts[start];
        let children = &self.lists[self.list_id[start]];
        for (i, &(letter, bit)) in slots.iter().enumerate() {
            let p = children[letter as usize] as usize;
            if p == 0 {
                continue;
            }
            let node = self.nodes[p];
            let at = end_index - self.counts[p];
            let accepts = node & ACCEPT != 0;
            let mask = kept | bit;
            if accepts {
                values[usize::from(mask)] = self.values[at as usize];
            }
            if node & ARC != 0 && i + 1 < slots.len() {
                self.visit_subsets(
                    (node & ARC) as usize,
                    at + u32::from(accepts),
                    &slots[i + 1..],
                    mask,
                    values,
                );
            }
        }
    }

    /// Values the tiles each packed row leaves on this world's rack. The
    /// result aligns to the rows and holds zero where the world is ineligible.
    pub fn packed_leave_values(
        &self,
        rack: &Rack,
        world: usize,
        moves: &[PackedMove],
    ) -> Result<Vec<f32>, &'static str> {
        if world >= 64 {
            return Err("world invalid");
        }
        moves
            .iter()
            .map(|m| {
                if m.worlds & (1u64 << world) == 0 {
                    return Ok(0.0);
                }
                let mut leave = *rack;
                for (kept, used) in leave.iter_mut().zip(m.consumed) {
                    *kept = kept
                        .checked_sub(used)
                        .ok_or("packed row consumes tiles missing from the rack")?;
                }
                Ok(self.leave_value(&leave))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{player::Rng, referee::DISTRIBUTION};

    #[test]
    #[ignore = "requires CRAB_KLV"]
    fn every_mask_matches_scalar_klv() {
        let klv =
            Klv::from_bytes(&std::fs::read(std::env::var("CRAB_KLV").unwrap()).unwrap()).unwrap();
        let mut bag: Vec<_> = DISTRIBUTION
            .iter()
            .enumerate()
            .flat_map(|(i, &n)| std::iter::repeat_n(i as u8, usize::from(n)))
            .collect();
        let mut rng = Rng::new(55256);
        for draw in 0..4096 {
            let size = draw % 8;
            for i in 0..size {
                let j = i + rng.below(bag.len() - i);
                bag.swap(i, j);
            }
            let mut tiles = bag[..size].to_vec();
            tiles.sort_unstable();
            let values = klv.subset_values(&tiles);
            for (mask, value) in values[..1 << size].iter().enumerate() {
                let mut leave = [0; 27];
                for (slot, &tile) in tiles.iter().enumerate() {
                    if mask & (1 << slot) != 0 {
                        leave[tile as usize] += 1;
                    }
                }
                assert_eq!(
                    value.to_bits(),
                    klv.leave_value(&leave).to_bits(),
                    "{tiles:?} mask {mask}"
                );
            }
        }
    }
}
