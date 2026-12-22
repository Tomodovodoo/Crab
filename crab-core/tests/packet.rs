use crab_core::{movegen, packet};

// A tiny KWG for AA. The GADDAG accepts AA and A<separator>A.
fn lexicon() -> movegen::Kwg {
    const A: u32 = 1 << 24;
    const END: u32 = 1 << 22;
    const ACCEPT: u32 = 1 << 23;
    let nodes = [
        2,
        4,
        A | END | 3,
        A | END | ACCEPT,
        A | END | 5,
        7,
        A | END | ACCEPT,
        A | END | ACCEPT,
    ];
    movegen::Kwg::from_bytes(
        &nodes
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

#[test]
fn packet_and_hybrid_match_packed_scalar() {
    let lex = lexicon();
    let mut racks = [[0; 27]; 64];
    for (i, rack) in racks.iter_mut().enumerate() {
        rack[0] = (i % 2) as u8;
        rack[26] = (i % 3) as u8;
    }
    racks[63][0] = 2;
    for center in [0, 129] {
        let mut board = [0; 225];
        board[112] = center;
        for bag in [6, 7] {
            let scalar = movegen::generate(&lex, &board, &racks, bag);
            assert!(
                scalar
                    .iter()
                    .any(|m| matches!(m.action, movegen::Action::Place(_)) && m.worlds >> 63 == 1)
            );
            for hybrid in [false, true] {
                assert_eq!(packet::generate(&lex, &board, &racks, bag, hybrid), scalar);
            }
        }
    }
}
