use crab_core::{
    klv::Klv,
    movegen::{Action, Cell, Kwg, PackedMove},
    player::{View, leave_term},
    referee::premium,
};
pub const S: usize = 225;
pub const G: usize = 96;
#[derive(Clone)]
pub struct Features {
    pub cells: [[u32; 3]; S],
    pub context: [f32; G],
    pub equity: f32,
}
/// Encode a public board and mark tiles placed since the parent position.
pub fn cells(lex: &Kwg, board: &[u8; S], before: &[u8; S]) -> [[u32; 3]; S] {
    std::array::from_fn(|q| {
        let a = Cell::compute(lex, board, 0, q);
        let b = Cell::compute(lex, board, 1, q);
        pack_cell(q, board[q] != before[q], a, b)
    })
}
/// Reuse the generator's incrementally updated cross-checks for rollout leaves.
pub fn prepared_cells(
    prepared: &crab_core::movegen::Prepared<'_>,
    before: &[u8; S],
) -> [[u32; 3]; S] {
    std::array::from_fn(|q| {
        let a = prepared.cells[0][q];
        pack_cell(q, a.tile != before[q], a, prepared.cells[1][q])
    })
}
pub(crate) fn transposed_cells(cells:&[[u32;3];225]) -> [[u32;3];225] {
    std::array::from_fn(|q| {
        let [word,across,down]=cells[(q%15)*15+q/15];
        [ (word&8191) | (((word>>21)&255)<<13) | (((word>>13)&255)<<21),down,across ]
    })
}
pub(crate) fn pack_cell(q: usize, changed: bool, a: Cell, b: Cell) -> [u32; 3] {
    let (l, w) = premium(q as u8);
    [
        u32::from(a.tile)
            | (u32::from(changed) << 8)
            | (u32::from(l - 1) << 9)
            | (u32::from(w - 1) << 11)
            | ((a.cross_score as u32) << 13)
            | ((b.cross_score as u32) << 21),
        a.mask,
        b.mask,
    ]
}
pub fn encode(lex: &Kwg, k: &Klv, v: &View, m: &PackedMove) -> Features {
    let mut board = v.board;
    if let Action::Place(slots) = m.action {
        for s in slots.into_iter().take_while(|&s| s != 0) {
            let q = (s >> 6) as usize - 1;
            board[q] = ((s & 31) + 1) as u8 | ((s & 32) as u8) << 2;
        }
    }
    let cells = cells(lex, &board, &v.board);
    let bag = v.unseen.iter().map(|&n| n as usize).sum::<usize>() - v.opponent_rack_size;
    let kept = std::array::from_fn(|t| v.rack[t] - m.consumed[t]);
    let equity = m.score as f32 + leave_term(k, (bag == 0).then_some(&v.unseen))(&kept);
    let mut g = [0.; G];
    for i in 0..27 {
        g[i] = kept[i] as f32 / 4.;
        g[27 + i] = v.unseen[i] as f32 / 8.;
        if matches!(m.action, Action::Exchange(_)) {
            g[54 + i] = m.consumed[i] as f32 / 4.;
        }
    }
    g[81] = bag as f32 / 86.;
    g[82] = v.opponent_rack_size as f32 / 7.;
    g[83] = v.scores[0] as f32 / 400.;
    g[84] = v.scores[1] as f32 / 400.;
    g[85] = m.score as f32 / 64.;
    g[86] = v.scoreless as f32 / 6.;
    g[87 + match m.action {
        Action::Place(_) => 0,
        Action::Exchange(_) => 1,
        Action::Pass => 2,
    }] = 1.;
    g[90] = equity / 64.;
    if matches!(m.action, Action::Place(_)) {
        g[91] = m.consumed.iter().sum::<u8>() as f32;
    }
    Features {
        cells,
        context: g,
        equity,
    }
}
