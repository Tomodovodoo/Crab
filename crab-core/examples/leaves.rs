//! Print each packed row's leave value for a Macondo schema-1 position:
//! cargo run --release --example leaves -- KLV2 GRAPH [EXPORT]
//! Columns are world, score, consumed tiles, leave and leave value.
use crab_core::{Rack, klv::Klv, movegen::Kwg, movegen::generate};
use serde::Deserialize;
use std::{env, fs, path::PathBuf};

#[derive(Deserialize)]
struct Export {
    position: Position,
}
#[derive(Deserialize)]
struct Position {
    board: String,
    racks: Vec<String>,
    bag: usize,
}

fn rack(text: &str) -> Rack {
    let mut r = [0; 27];
    for c in text.bytes() {
        r[match c {
            b'A'..=b'Z' => (c - b'A') as usize,
            b'?' => 26,
            _ => panic!("invalid rack {text}"),
        }] += 1;
    }
    r
}

fn text(tiles: &Rack) -> String {
    let glyph = |i: usize| {
        if i == 26 {
            '?'
        } else {
            (b'A' + i as u8) as char
        }
    };
    (0..27)
        .flat_map(|i| std::iter::repeat_n(glyph(i), tiles[i].into()))
        .collect()
}

fn board(text: &str) -> [u8; 225] {
    let mut board = [0; 225];
    let mut q = 0;
    for line in text.split('/') {
        let mut run = 0;
        for c in line.bytes() {
            if c.is_ascii_digit() {
                run = run * 10 + usize::from(c - b'0');
            } else {
                q += std::mem::take(&mut run);
                board[q] =
                    (c.to_ascii_uppercase() - b'A' + 1) | (u8::from(c.is_ascii_lowercase()) << 7);
                q += 1;
            }
        }
        q += run;
        assert_eq!(q % 15, 0, "row width");
    }
    assert_eq!(q, 225);
    board
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let usage = "usage: leaves KLV2 GRAPH [EXPORT]";
    let klv = Klv::from_bytes(&fs::read(args.next().ok_or(usage)?)?)?;
    let lex = Kwg::from_bytes(&fs::read(args.next().ok_or(usage)?)?)?;
    let path = args.next().map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tools/fixtures/parity.json"),
        Into::into,
    );
    let pos = serde_json::from_slice::<Export>(&fs::read(path)?)?.position;
    let racks: Vec<_> = pos.racks.iter().map(|s| rack(s)).collect();
    let rows = generate(&lex, &board(&pos.board), &racks, pos.bag);
    for (world, held) in racks.iter().enumerate() {
        let values = klv.packed_leave_values(held, world, &rows)?;
        for (row, value) in rows.iter().zip(values) {
            if row.worlds & (1 << world) != 0 {
                let mut leave = *held;
                for (kept, used) in leave.iter_mut().zip(row.consumed) {
                    *kept -= used;
                }
                println!(
                    "{world}\t{}\t{}\t{}\t{value}",
                    row.score,
                    text(&row.consumed),
                    text(&leave)
                );
            }
        }
    }
    Ok(())
}
