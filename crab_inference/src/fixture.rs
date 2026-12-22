//! Real reply workloads from an exported NWL23 position (tools/fixtures schema 1).
//! The root player's candidate placements come from the scalar generator. The
//! observed play comes first, then other distinct afterboards by raw score with
//! canonical tie-breaking. Opponent racks are sampled from the root player's
//! unseen pool without replacement within each rack.
use crab_core::Rack;
use crab_core::movegen::{self, Action, Kwg};

const DISTRIBUTION: Rack = [
    9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1, 2,
];

pub struct Root {
    pub game_id: String,
    pub board: [u8; 225],
    pub racks: Vec<Rack>,
    pub bag: usize,
    /// Actor first.
    pub scores: [i32; 2],
    pub scoreless: u8,
    pub observed: String,
}

pub fn load(path: &str) -> Root {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let v: serde_json::Value = serde_json::from_str(&text).expect("position JSON");
    // parity.json embeds the position; position.json is the position itself.
    let p = v.get("position").unwrap_or(&v);
    let s = |k: &str| p[k].as_str().unwrap_or_else(|| panic!("missing {k}")).to_owned();
    Root {
        game_id: s("game_id"),
        board: parse_cgp(&s("board")),
        racks: p["racks"].as_array().unwrap().iter().map(|r| rack(r.as_str().unwrap())).collect(),
        bag: p["bag"].as_u64().unwrap() as usize,
        scores: [0, 1].map(|i| p["scores"][i].as_i64().expect("scores") as i32),
        scoreless: p["scoreless"].as_u64().expect("scoreless") as u8,
        observed: s("observed"),
    }
}

pub fn rack(letters: &str) -> Rack {
    let mut r = [0; 27];
    for c in letters.bytes() {
        r[if c == b'?' { 26 } else { usize::from(c.to_ascii_uppercase() - b'A') }] += 1;
    }
    r
}

pub fn parse_cgp(rows: &str) -> [u8; 225] {
    let mut board = [0; 225];
    let rows: Vec<&str> = rows.split('/').collect();
    assert_eq!(rows.len(), 15);
    for (r, row) in rows.iter().enumerate() {
        let (mut col, mut run) = (0, 0);
        for c in row.bytes() {
            if c.is_ascii_digit() {
                run = run * 10 + usize::from(c - b'0');
                continue;
            }
            col += std::mem::take(&mut run);
            board[r * 15 + col] = (c.to_ascii_uppercase() - b'A' + 1) | if c.is_ascii_lowercase() { 128 } else { 0 };
            col += 1;
        }
        assert_eq!(col + run, 15, "row {r}");
    }
    board
}

/// GCG-style placement such as "7F FU.UE" (row first = across) into movegen slots.
fn parse_play(board: &[u8; 225], play: &str) -> [u16; 7] {
    let (pos, word) = play.split_once(' ').expect("placement");
    let across = pos.as_bytes()[0].is_ascii_digit();
    let digits: String = pos.chars().filter(char::is_ascii_digit).collect();
    let letter = pos.bytes().find(u8::is_ascii_alphabetic).unwrap();
    let (r, c) = (digits.parse::<usize>().unwrap() - 1, usize::from(letter.to_ascii_uppercase() - b'A'));
    let mut slots = Vec::new();
    for (i, ch) in word.bytes().enumerate() {
        let q = if across { r * 15 + c + i } else { (r + i) * 15 + c };
        if ch == b'.' {
            assert_ne!(board[q], 0);
            continue;
        }
        let blank = ch.is_ascii_lowercase();
        slots.push((((q + 1) as u16) << 6) | (u16::from(blank) << 5) | u16::from(ch.to_ascii_uppercase() - b'A'));
    }
    slots.sort_unstable();
    let mut out = [0; 7];
    out[..slots.len()].copy_from_slice(&slots);
    out
}

pub fn apply(board: &[u8; 225], slots: &[u16; 7]) -> [u8; 225] {
    let mut b = *board;
    for &s in slots.iter().take_while(|&&s| s != 0) {
        let q = usize::from(s >> 6) - 1;
        assert_eq!(b[q], 0);
        b[q] = (s & 31) as u8 + 1 | if s & 32 != 0 { 128 } else { 0 };
    }
    b
}

pub struct Candidate {
    pub play: [u16; 7],
    pub score: i32,
    pub board: [u8; 225],
    /// Bag size at the opponent's decision, after the mover refills.
    pub bag: usize,
}

/// Observed play first when `rack` is the recorded one, then up to `max` in total.
pub fn candidates(kwg: &Kwg, root: &Root, rack: &Rack, max: usize) -> Vec<Candidate> {
    let mut plays: Vec<([u16; 7], i32)> = movegen::generate(kwg, &root.board, &[*rack], root.bag)
        .into_iter()
        .filter_map(|m| match m.action {
            Action::Place(s) => Some((s, m.score)),
            _ => None,
        })
        .collect();
    plays.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    if *rack == root.racks[0] {
        let observed = parse_play(&root.board, &root.observed);
        let i = plays.iter().position(|p| p.0 == observed).expect("observed play is not generated");
        let p = plays.remove(i);
        plays.insert(0, p);
    }
    plays
        .into_iter()
        .take(max)
        .map(|(play, score)| {
            let tiles = play.iter().take_while(|&&s| s != 0).count();
            Candidate { play, score, board: apply(&root.board, &play), bag: root.bag - tiles.min(root.bag) }
        })
        .collect()
}

/// Physical tiles the root player cannot see: opponent rack plus bag.
pub fn unseen(board: &[u8; 225], rack: &Rack) -> Vec<u8> {
    let mut left = DISTRIBUTION;
    for &b in board.iter().filter(|&&b| b != 0) {
        let t = if b & 128 != 0 { 26 } else { usize::from(b - 1) };
        left[t] -= 1;
    }
    for t in 0..27 {
        left[t] -= rack[t];
    }
    (0..27u8).flat_map(|t| std::iter::repeat_n(t, usize::from(left[usize::from(t)]))).collect()
}

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Seven-tile racks drawn without replacement within each rack.
pub fn sample_racks(pool: &[u8], worlds: usize, rng: &mut Rng) -> Vec<Rack> {
    (0..worlds)
        .map(|_| {
            let mut p = pool.to_vec();
            let mut r = [0; 27];
            for i in 0..7.min(p.len()) {
                let j = i + rng.below(p.len() - i);
                p.swap(i, j);
                r[usize::from(p[i])] += 1;
            }
            r
        })
        .collect()
}
