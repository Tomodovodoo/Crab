//! KLV2 leave values: a little-endian node count, a KWG whose root DAWG holds
//! every sorted leave, a value count and one f32 per leave in DAWG word order.
//! Graph tiles are 0 for the blank and 1..=26 for A through Z.
use crate::{Rack, belief::racknet::NWL23_KLV_SHA256, movegen::{PackedMove, tiles_left}, tuned::static_equity::LETTERS};

const ARC: u32 = 0x3fffff;
const END: u32 = 1 << 22;
const ACCEPT: u32 = 1 << 23;
const OPEN: u32 = u32::MAX;

const fn choose(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let mut ways = 1;
    let mut i = 0;
    while i < k {
        ways = ways * (n - i) / (i + 1);
        i += 1;
    }
    ways
}

/// Physical tiles by falling face value, then by letter, with the blank last.
/// Every rank below reads a multiset in this order.
pub(crate) const ORDER: [u8; 27] = {
    let values = crate::referee::VALUES;
    let mut order = [26; 27];
    let mut t = 0;
    while t < 26 {
        let mut place = 0;
        let mut other = 0;
        while other < 26 {
            if values[other] > values[t] || values[other] == values[t] && other < t {
                place += 1;
            }
            other += 1;
        }
        order[place] = t as u8;
        t += 1;
    }
    order
};

/// The colexicographic rank of a multiset with places x[0] <= x[1] <= .. in
/// `ORDER` is the sum of C(x[j] + j, j + 1). `STEP[tile][j]` is the term of a
/// tile that follows j others.
pub(crate) const STEP: [[u32; 8]; 27] = {
    let mut table = [[0; 8]; 27];
    let mut place = 0;
    while place < 27 {
        let mut j = 0;
        while j < 7 {
            table[ORDER[place] as usize][j] = choose(place + j, j + 1) as u32;
            j += 1;
        }
        place += 1;
    }
    table
};

/// Tiles in a subset of eight or fewer slots.
pub(crate) const SIZE: [u8; 256] = {
    let mut sizes = [0; 256];
    let mut m = 0;
    while m < 256 {
        sizes[m] = (m as u32).count_ones() as u8;
        m += 1;
    }
    sizes
};

/// Multisets over `kinds` tiles that hold fewer than n of them.
const fn offsets(kinds: usize) -> [u32; 9] {
    let mut offsets = [0; 9];
    let mut n = 0;
    while n < 8 {
        offsets[n + 1] = offsets[n] + choose(kinds + n - 1, n) as u32;
        n += 1;
    }
    offsets
}

/// Multisets of physical tiles that are smaller than n.
pub(crate) const OFFSET: [u32; 9] = offsets(27);
/// The longest leave a rack of seven can keep after a play.
pub(crate) const DENSE: usize = 6;

/// The rank of every subset of up to seven tiles in `ORDER`, among the
/// multisets of its own size.
pub(crate) fn ranks(tiles: &[u8]) -> [u32; 128] {
    let mut ranks = [0; 128];
    for (i, &tile) in tiles.iter().enumerate() {
        let step = &STEP[usize::from(tile)];
        let (low, high) = ranks.split_at_mut(1 << i);
        for (m, (rank, out)) in low.iter().zip(high).enumerate() {
            *out = rank + step[usize::from(SIZE[m]) & 7];
        }
    }
    ranks
}

/// Cheap to clone: the tables are shared, so a root belief can keep its own
/// handle for leave lookups while worlds are sampled.
#[derive(Clone)]
pub struct Klv(std::sync::Arc<Tables>);

pub struct Tables {
    /// SHA-256 of the file, naming the leave values a model was trained on.
    sha256: [u8; 32],
    /// One of the published NWL23 tables, on which `LETTERS` was measured.
    corrected: bool,
    nodes: Vec<u32>,
    /// Words reachable from each node and from its later siblings.
    counts: Vec<u32>,
    values: Vec<f32>,
    /// The value of every leave of up to six tiles, by size and rank. Zero
    /// where the graph has none.
    dense: Vec<f32>,
    /// Tiles in the graph's longest leave.
    longest: usize,
    joint: std::sync::OnceLock<Joint>,
}

/// Leave values and a dictionary's masks (`movegen::words`) of the same tiles
/// side by side. A search needs both for every subset of its rack, and they
/// lie all over a few megabytes: this way each costs one access to memory.
struct Joint {
    /// Identity of the dictionary, which `_pin` keeps from being reused.
    lexicon: usize,
    _pin: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    /// Bits of the leave value, then the mask, by size and rank.
    rows: Vec<[u32; 2]>,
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

impl Tables {
    /// Copies the leaves below sibling list `p` into the dense table. `places`
    /// holds the `n` tiles above it as sorted places in `ORDER`, and `index`
    /// numbers the graph's words in order.
    fn spread(&mut self, mut p: usize, places: &mut [u8; DENSE], n: usize, index: &mut usize) {
        const PLACE: [u8; 27] = {
            let mut places = [0; 27];
            let mut i = 0;
            while i < 27 {
                places[ORDER[i] as usize] = i as u8;
                i += 1;
            }
            places
        };
        loop {
            let node = self.nodes[p];
            // Graph tile 0 is the blank, physical tile 26.
            let place = PLACE[((node >> 24) as usize + 26) % 27];
            let mut sorted = *places;
            if n < DENSE {
                let at = places[..n].partition_point(|&x| x <= place);
                sorted.copy_within(at..n, at + 1);
                sorted[at] = place;
            }
            if node & ACCEPT != 0 {
                self.longest = self.longest.max(n + 1);
                if n < DENSE {
                    let rank: u32 = sorted[..=n]
                        .iter()
                        .enumerate()
                        .map(|(j, &x)| STEP[usize::from(ORDER[usize::from(x)])][j])
                        .sum();
                    self.dense[(OFFSET[n + 1] + rank) as usize] = self.values[*index];
                }
                *index += 1;
            }
            if node & ARC != 0 {
                self.spread((node & ARC) as usize, &mut sorted, n + 1, index);
            }
            if node & END != 0 {
                return;
            }
            p += 1;
        }
    }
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
        use sha2::Digest;
        let sha256: [u8; 32] = sha2::Sha256::digest(bytes).into();
        let mut tables = Tables {
            sha256,
            corrected: NWL23_KLV_SHA256.contains(&sha256),
            nodes,
            counts,
            values: read(values_at + 4, value_count)
                .map(f32::from_bits)
                .collect(),
            dense: vec![0.; OFFSET[DENSE + 1] as usize],
            longest: 0,
            joint: Default::default(),
        };
        let mut index = 0;
        tables.spread(root, &mut [0; DENSE], 0, &mut index);
        Ok(Self(std::sync::Arc::new(tables)))
    }

    /// The leaves static equity counts with `bag` tiles in the bag. With tiles
    /// to draw, each kept letter adds up to a point or two, fitted to recorded
    /// games by band of bags (`tools/tune.py`). Any other reader wants the
    /// file's own values: the networks and the win curves were fitted on
    /// those. Tables other than the published NWL23 ones stay as they are.
    pub fn statics(&self, bag: usize) -> Statics<'_> {
        const TABLE: &[(usize, [f32; 27]); LETTERS.len()] = &LETTERS;
        let band = tiles_left::band(bag).checked_sub(1).filter(|_| self.corrected);
        Statics { klv: self, letters: band.map(|band| &TABLE[band].1) }
    }

    /// Returns zero for the empty leave and for leaves absent from the table,
    /// as Macondo's KLV.LeaveValue does.
    pub fn leave_value(&self, leave: &Rack) -> f32 {
        let (mut rank, mut n) = (0, 0);
        for &tile in &ORDER {
            for _ in 0..leave[usize::from(tile)] {
                if n == DENSE {
                    return self.walk(leave);
                }
                rank += STEP[usize::from(tile)][n];
                n += 1;
            }
        }
        self.dense[(OFFSET[n] + rank) as usize]
    }

    /// A leave's value read from the graph itself.
    fn walk(&self, leave: &Rack) -> f32 {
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

    /// Puts a dictionary's masks beside the leaves. The first dictionary these
    /// leaves are searched with keeps the place.
    pub(crate) fn join(
        &self,
        pin: impl FnOnce() -> std::sync::Arc<dyn std::any::Any + Send + Sync>,
        lexicon: usize,
        mask: impl Fn(u32) -> u32,
    ) {
        self.joint.get_or_init(|| Joint {
            lexicon,
            _pin: pin(),
            rows: self.dense.iter().zip(0..).map(|(x, place)| [x.to_bits(), mask(place)]).collect(),
        });
    }

    /// Value every subset of `tiles`, listed in `ORDER`, given their `ranks`.
    /// A repeated letter occupies separate slots with identical tile values.
    #[inline]
    pub(crate) fn subset_values(&self, tiles: &[u8], ranks: &[u32; 128]) -> [f32; 128] {
        self.subsets(tiles, ranks).0
    }

    /// `subset_values`, and if the leaves were joined to a dictionary, its
    /// masks for the subsets of up to `DENSE` tiles and its identity.
    #[inline(always)]
    pub(crate) fn subsets(&self, tiles: &[u8], ranks: &[u32; 128]) -> ([f32; 128], Option<([u32; 128], usize)>) {
        let mut values = [0.; 128];
        let full = (1usize << tiles.len()) - 1;
        let n = if tiles.len() > DENSE { full } else { full + 1 };
        let place = |m: usize| (OFFSET[usize::from(SIZE[m]) & 7] + ranks[m]) as usize;
        let words = if let Some(joint) = self.joint.get() {
            let mut words = [0; 128];
            for m in 0..n {
                let [value, mask] = joint.rows[place(m)];
                values[m] = f32::from_bits(value);
                words[m] = mask;
            }
            Some((words, joint.lexicon))
        } else {
            for m in 0..n {
                values[m] = self.dense[place(m)];
            }
            None
        };
        if tiles.len() > DENSE && self.longest > DENSE {
            let mut leave = [0; 27];
            tiles.iter().for_each(|&tile| leave[usize::from(tile)] += 1);
            values[full] = self.walk(&leave);
        }
        (values, words)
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

/// A KLV2 file with `value` for every leave of one to six tiles, blank first
/// and then A to Z, a leave before the longer ones that start with it.
pub fn encode(mut value: impl FnMut(&Rack) -> f32) -> Vec<u8> {
    // Tiles in graph order: 0 is the blank, 1..=26 are A to Z.
    let copies = |t: usize| crate::referee::DISTRIBUTION[(t + 26) % 27];
    /// The list of tiles that may follow `tile`, with `left` more copies of it
    /// and room for `room` tiles in all. Lists that are the tail of the full
    /// list for the same room are not stored again.
    struct Graph<C> {
        nodes: Vec<u32>,
        full: [usize; 7],
        made: std::collections::HashMap<(usize, u8, usize), usize>,
        copies: C,
    }
    impl<C: Fn(usize) -> u8> Graph<C> {
        fn list(&mut self, tile: usize, left: u8, room: usize) -> usize {
            if room == 0 || (left == 0 && tile == 26) {
                return 0;
            }
            let left = left.min(room as u8);
            if left == 0 {
                return self.full(room) + tile + 1;
            }
            if left == (self.copies)(tile).min(room as u8) {
                return self.full(room) + tile;
            }
            if let Some(&at) = self.made.get(&(tile, left, room)) {
                return at;
            }
            let at = self.add(tile, left, room);
            self.made.insert((tile, left, room), at);
            at
        }
        fn full(&mut self, room: usize) -> usize {
            if self.full[room] == 0 {
                // Reserved before it is filled: its nodes ask for shorter lists only.
                self.full[room] = self.nodes.len();
                self.add(0, (self.copies)(0), room);
            }
            self.full[room]
        }
        fn add(&mut self, tile: usize, left: u8, room: usize) -> usize {
            let at = self.nodes.len();
            self.nodes.resize(at + 27 - tile, 0);
            for t in tile..27 {
                let held = if t == tile { left } else { (self.copies)(t) };
                let arc = self.list(t, held - 1, room - 1) as u32;
                let end = if t == 26 { END } else { 0 };
                self.nodes[at + t - tile] = (t as u32) << 24 | ACCEPT | end | arc;
            }
            at
        }
    }
    // Node 0 leads to the leaves; node 1 would lead to a GADDAG.
    let mut graph = Graph { nodes: vec![END | 2, END], full: [0; 7], made: Default::default(), copies };
    graph.full(6);

    let mut values = Vec::new();
    fn visit(from: usize, room: usize, leave: &mut Rack, each: &mut impl FnMut(&Rack)) {
        for t in from..27 {
            let tile = (t + 26) % 27;
            if room > 0 && leave[tile] < crate::referee::DISTRIBUTION[tile] {
                leave[tile] += 1;
                each(leave);
                visit(t, room - 1, leave, each);
                leave[tile] -= 1;
            }
        }
    }
    visit(0, 6, &mut [0; 27], &mut |leave| values.push(value(leave)));

    let mut bytes = Vec::with_capacity(8 + 4 * (graph.nodes.len() + values.len()));
    bytes.extend((graph.nodes.len() as u32).to_le_bytes());
    bytes.extend(graph.nodes.iter().flat_map(|n| n.to_le_bytes()));
    bytes.extend((values.len() as u32).to_le_bytes());
    bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    bytes
}

/// A leave table as static equity counts it at some size of the bag
/// (`Klv::statics`). Every leave of up to `DENSE` tiles has its letters'
/// points added. They are multiples of 1/16, so the sum of a leave's letters
/// is exact and rounds once, whatever the order.
#[derive(Clone, Copy)]
pub struct Statics<'a> {
    klv: &'a Klv,
    letters: Option<&'static [f32; 27]>,
}

/// The file's own values.
impl<'a> From<&'a Klv> for Statics<'a> {
    fn from(klv: &'a Klv) -> Self {
        Self { klv, letters: None }
    }
}

impl Statics<'_> {
    pub fn leave_value(&self, leave: &Rack) -> f32 {
        let value = self.klv.leave_value(leave);
        match self.letters {
            Some(letters) if leave.iter().map(|&n| usize::from(n)).sum::<usize>() <= DENSE => {
                value + leave.iter().zip(letters).map(|(&n, w)| f32::from(n) * w).sum::<f32>()
            }
            _ => value,
        }
    }

    #[inline]
    pub(crate) fn subset_values(&self, tiles: &[u8], ranks: &[u32; 128]) -> [f32; 128] {
        self.subsets(tiles, ranks).0
    }

    /// `Klv::subsets` with the letters added.
    #[inline(always)]
    pub(crate) fn subsets(&self, tiles: &[u8], ranks: &[u32; 128]) -> ([f32; 128], Option<([u32; 128], usize)>) {
        let (mut values, words) = self.klv.subsets(tiles, ranks);
        if let Some(letters) = self.letters {
            let mut sums = [0f32; 128];
            for (i, &tile) in tiles.iter().enumerate() {
                let (low, high) = sums.split_at_mut(1 << i);
                for (sum, out) in low.iter().zip(high) {
                    *out = sum + letters[usize::from(tile)];
                }
            }
            if tiles.len() > DENSE {
                sums[(1 << tiles.len()) - 1] = 0.;
            }
            for (value, sum) in values.iter_mut().zip(&sums) {
                *value += sum;
            }
        }
        (values, words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{player::Rng, referee::DISTRIBUTION};

    #[test]
    fn a_written_table_reads_back() {
        let worth = |leave: &Rack| {
            leave.iter().enumerate().fold(1u32, |h, (t, &n)| h.wrapping_mul(31).wrapping_add(u32::from(n) * (t as u32 + 7))) as f32
        };
        let klv = Klv::from_bytes(&encode(worth)).unwrap();
        assert_eq!(klv.values.len(), 914_624);
        let mut rng = Rng::new(7);
        for draw in 0..20_000 {
            let mut bag = DISTRIBUTION;
            let mut leave = [0; 27];
            for _ in 0..1 + draw % 6 {
                let mut at = rng.below(bag.iter().map(|&n| usize::from(n)).sum());
                let tile = (0..27).find(|&t| {
                    let here = at < usize::from(bag[t]);
                    at = at.wrapping_sub(usize::from(bag[t]));
                    here
                }).unwrap();
                bag[tile] -= 1;
                leave[tile] += 1;
            }
            assert_eq!(klv.leave_value(&leave), worth(&leave), "{leave:?}");
        }
    }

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
            tiles.sort_unstable_by_key(|t| ORDER.iter().position(|o| o == t));
            let values = klv.subset_values(&tiles, &ranks(&tiles));
            for (mask, value) in values[..1 << size].iter().enumerate() {
                let mut leave = [0; 27];
                for (slot, &tile) in tiles.iter().enumerate() {
                    if mask & (1 << slot) != 0 {
                        leave[tile as usize] += 1;
                    }
                }
                assert_eq!(value.to_bits(), klv.walk(&leave).to_bits(), "{tiles:?} mask {mask}");
                assert_eq!(value.to_bits(), klv.leave_value(&leave).to_bits());
            }
        }
    }
}
