use super::*;
use std::io::{BufReader, Read};

#[derive(Deserialize)]
struct Field {
    identity: [u8; 32],
    seed: u64,
    ply: usize,
    moves: Vec<Move>,
    draws: Vec<u64>,
    offset: usize,
    bytes: usize,
}

/// Per-action means in root perspective. A reader differences two actions
/// for a root-level ranking target. Leaf WDL and spread stay in cells.bin.
pub(super) fn write(source: &Path, output: &Path) -> Result<()> {
    let receipt: serde_json::Value =
        serde_json::from_slice(&fs::read(source.join("receipt.json"))?)?;
    ensure!(receipt["schema"] == "greedy-leaf-v1" && receipt["mode"] == "train");
    ensure!(receipt["split"] == "train" || receipt["split"] == "pilot");
    for name in ["cells.bin", "fields.json"] {
        ensure!(receipt["files"][name]["sha256"] == factual::digest(&source.join(name))?);
    }
    let fields: Vec<Field> = serde_json::from_slice(&fs::read(source.join("fields.json"))?)?;
    ensure!(receipt["roots"].as_u64() == Some(fields.len() as u64));
    let mut cells = BufReader::new(fs::File::open(source.join("cells.bin"))?);
    let mut roots = Vec::new();
    let mut offset = 0;
    for field in fields {
        ensure!(receipt["game"].as_u64() == Some(field.seed));
        ensure!(field.draws.len() == 32 && !field.moves.is_empty());
        ensure!(field.offset == offset && field.bytes == 64 * ROW_BYTES * field.moves.len());
        let mut points = vec![0u32; field.moves.len()];
        for (ordinal, draw) in field.draws.iter().enumerate() {
            ensure!(*draw == seed(field.seed, field.ply, "train", ordinal));
            for total in &mut points {
                for depth in [2, 4] {
                    let row = Row::read(&mut cells)?;
                    ensure!(row.requested == depth && row.target != UNLABELLED);
                    let mp2 = 1 + i32::from(row.target.signum());
                    if row.flags & (PROVED_AT_LEAF | TERMINAL) != 0 {
                        ensure!(row.native_spread == f32::from(row.target));
                        ensure!(2.0 * row.native_mp == mp2 as f32);
                    }
                    *total += if row.last == 0 { mp2 } else { 2 - mp2 } as u32;
                }
            }
        }
        roots.push(json!({"identity":field.identity,"ply":field.ply,"root_mp_numerator":points}));
        offset += field.bytes;
    }
    ensure!(cells.read(&mut [0u8])? == 0);
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    serde_json::to_writer(
        &mut tmp,
        &json!({
            "schema":"greedy-leaf-root-contrast-v1","game":receipt["game"],
            "source_files":receipt["files"],"root_mp_denominator":128,"roots":roots
        }),
    )?;
    tmp.persist_noclobber(output)?;
    Ok(())
}
