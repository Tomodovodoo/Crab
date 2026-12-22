//! Reconstruct the sampled opponent rack on the existing searched terminal tape.
//! The responder's immediate score and leave use its own rack and the child board.
use super::*;
use crab_core::player::searched_settlement::Policy;

pub(super) struct Tape {
    inputs: Vec<u8>,
    outcomes: Vec<u8>,
    pub(super) worlds: usize,
}

impl Tape {
    pub(super) fn load(racks: &Path, terminal: &Path, plan: &serde_json::Value) -> Result<Self> {
        let meta: serde_json::Value =
            serde_json::from_slice(&fs::read(racks.join("manifest.json"))?)?;
        let roots = plan["roots"].as_u64().context("terminal roots")? as usize;
        let worlds = plan["plan"]["worlds"].as_u64().context("terminal worlds")? as usize;
        ensure!(
            meta["schema"] == "afterfield-physical-racks-v1"
                && meta["roots"] == roots
                && meta["worlds"] == worlds
                && meta["terminal_release"] == *plan
        );
        let file = racks.join("racks.bin");
        ensure!(factual::digest(&file)? == meta["sha256"]);
        let inputs = fs::read(&file)?;
        let outcomes = terminal_rows(terminal, plan, worlds)?;
        ensure!(
            inputs.len() == roots * (44 + worlds * 55)
                && outcomes.len() == roots * (44 + worlds * 36)
        );
        for (a, b) in inputs
            .chunks_exact(44 + worlds * 55)
            .zip(outcomes.chunks_exact(44 + worlds * 36))
        {
            ensure!(a[..44] == b[..44], "physical and searched fields differ");
        }
        Ok(Self {
            inputs,
            outcomes,
            worlds,
        })
    }

    pub(super) fn observation(
        &self,
        source: &Observation,
        root: usize,
        world: usize,
        action: usize,
    ) -> Result<Observation> {
        let start = root * (44 + 55 * self.worlds) + 44 + 55 * world;
        let rack = self.inputs[start..start + 27].try_into()?;
        let at = start + 27 + 7 * action;
        let score = i16::from_le_bytes(self.inputs[at..at + 2].try_into()?);
        let leave = f32::from_le_bytes(self.inputs[at + 2..at + 6].try_into()?);
        source
            .with_sampled_responder(&rack, i32::from(score), leave, self.inputs[at + 6])
            .map_err(anyhow::Error::msg)
    }

    pub(super) fn outcome(&self, root: usize, world: usize, action: usize) -> (i16, &[u8]) {
        let at = root * (44 + 36 * self.worlds) + 44 + (4 * world + action) * 9;
        (
            i16::from_le_bytes([self.outcomes[at], self.outcomes[at + 1]]),
            &self.outcomes[at + 2..at + 9],
        )
    }
}

fn terminal_rows(terminal: &Path, manifest: &serde_json::Value, worlds: usize) -> Result<Vec<u8>> {
    let mut settlements = Vec::new();
    for part in manifest["parts"]
        .as_array()
        .context("searched terminal parts")?
    {
        let file = terminal.join(part["file"].as_str().context("part name")?);
        let bytes = fs::read(&file)?;
        ensure!(
            part["sha256"] == factual::digest(&file)?
                && bytes.len()
                    == part["roots"].as_u64().context("part roots")? as usize * (44 + 36 * worlds)
        );
        settlements.extend(bytes);
    }
    Ok(settlements)
}

pub(super) fn example(
    tape: &Tape,
    root: usize,
    world: usize,
    j: usize,
    a: &confirm::Target,
    known: bool,
    transpose: bool,
) -> Result<(Observation, [f32; 43], [u8; 900])> {
    let obs = if known {
        tape.observation(&a.obs, root, world, j)?
    } else {
        a.obs.clone()
    };
    let (spread, tiles) = tape.outcome(root, world, j);
    let mut labels = [0.; 43];
    labels[0] = a.labels[0];
    labels[1] = 0.5 * f32::from(spread.signum() + 1);
    labels[42] = a.margin as f32;
    let bin = ((f32::from(spread) - labels[42]) / 10. + 19.5).clamp(0., 39.);
    for (b, t) in labels[2..42].iter_mut().enumerate() {
        *t = (1. - (bin - b as f32).abs()).max(0.);
    }
    let mut heat = [255u8; 900];
    for square in heat.chunks_exact_mut(4) {
        square[0] = 0;
        square[2] = 0;
    }
    for &t in tiles.iter().take_while(|&&q| q != 0) {
        ensure!(t <= 225);
        let q = usize::from(t) - 1;
        let q = if transpose { q % 15 * 15 + q / 15 } else { q };
        heat[4 * q] = 32;
        if tiles[6] != 0 {
            heat[4 * q + 2] = 32;
        }
    }
    Ok((if transpose { obs.transposed() } else { obs }, labels, heat))
}

/// Keep complete root/draw sibling quartets in each device batch. A shifted
/// draw is a physical rack from the same public universe with a different
/// settlement. Both actual and shifted inputs preserve all four child boards.
pub(super) fn evaluate(
    net: &Model,
    rows: &[[confirm::Target; 4]],
    tape: &Tape,
    known: bool,
    draws: usize,
    mut writer: Option<&mut dyn Write>,
) -> Result<serde_json::Value> {
    ensure!(draws > 0 && draws <= tape.worlds && tape.worlds % draws == 0);
    let mut gap = 0.;
    let mut nll = 0.;
    let mut brier = 0.;
    let shifted = writer.is_some() && known;
    for (root, field) in rows.iter().enumerate() {
        let mut raw_predictions = Vec::new();
        for offset in 0..=usize::from(shifted) {
            let mut p = Vec::with_capacity(draws);
            for first in (0..draws).step_by(8) {
                let mut x = Vec::with_capacity(32);
                for index in first..(first + 8).min(draws) {
                    let w = (index * tape.worlds / draws + offset) % tape.worlds;
                    for (j, a) in field.iter().enumerate() {
                        x.push(if known {
                            tape.observation(&a.obs, root, w, j)?
                        } else {
                            a.obs.clone()
                        });
                    }
                }
                let values = net.predict(&x).map_err(anyhow::Error::msg)?;
                for quartet in values.chunks_exact(4 * OUTPUT) {
                    let y: [f32; 4] = std::array::from_fn(|j| {
                        crab_inference::lane::square_match_points(
                            &quartet[j * OUTPUT..(j + 1) * OUTPUT],
                            field[j].labels[0],
                            field[j].margin,
                        )
                    });
                    ensure!(y.iter().all(|p| (0.0..=1.0).contains(p)));
                    p.push(y);
                }
            }
            raw_predictions.push(p);
        }
        for (index, p) in raw_predictions[0].iter().enumerate() {
            let mut errors = [0.; 4];
            for j in 0..4 {
                let (z, _) = tape.outcome(root, index * tape.worlds / draws, j);
                let t = f64::from(z.signum() + 1) / 2.;
                let v = f64::from(p[j]).clamp(1e-7, 1. - 1e-7);
                errors[j] = v - t;
                nll -= t * v.ln() + (1. - t) * (-v).ln_1p();
                brier += (v - t).powi(2);
            }
            for j in 0..4 {
                for k in j + 1..4 {
                    gap += (errors[j] - errors[k]).powi(2);
                }
            }
        }
        if let Some(out) = writer.as_deref_mut() {
            let at = root * (44 + 55 * tape.worlds);
            writeln!(
                out,
                "{}",
                json!({"seed":u64::from_le_bytes(tape.inputs[at..at+8].try_into()?),
                "identity":&tape.inputs[at+8..at+40],"predictions":raw_predictions,"known":known})
            )?;
        }
    }
    let n = (rows.len() * draws) as f64;
    Ok(
        json!({"roots":rows.len(),"worlds_per_root":draws,"wdl_nll":nll/(4.*n),
        "brier":brier/(4.*n),"paired_gap_mse":gap/(6.*n)}),
    )
}

pub(super) fn materialize(
    graph: &Path,
    leaves: &Path,
    searched: &Path,
    fields: &Path,
    terminal: &Path,
    split: &str,
    out: &Path,
    pilot: bool,
) -> Result<()> {
    ensure!(matches!(split, "train" | "dev"));
    let manifest = confirm::target_manifest(terminal, split, pilot)?;
    let plan = &manifest["plan"];
    let source = searched.join(split);
    let base = fields.join(split);
    let teacher = fields.join("teacher").join(split);
    ensure!(
        factual::digest(graph)? == factual::GRAPH
            && plan["schema"] == "afterfield-confirm-v1"
            && plan["split"] == split
            && plan["searched"] == factual::digest(&source.join("release.json"))?
            && plan["field"] == factual::digest(&base.join("manifest.json"))?
            && plan["teacher"] == factual::digest(&teacher.join("manifest.json"))?
    );
    let lex = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let roots = manifest["roots"].as_u64().context("root count")? as usize;
    let worlds = plan["worlds"].as_u64().context("common worlds")? as usize;
    ensure!(worlds == if split == "train" { 16 } else { 32 } && roots > 0);
    let mut teachers = confirm::teacher_values(&base, &teacher, roots)?;
    let settlements = terminal_rows(&terminal.join(split), &manifest, worlds)?;
    ensure!(settlements.len() == roots * (44 + 36 * worlds));
    let mut rows = settlements.chunks_exact(44 + 36 * worlds);
    fs::create_dir_all(out)?;
    let mut tmp = tempfile::NamedTempFile::new_in(out)?;
    let mut verified = 0;
    let mut visited = 0;
    let mut writer = BufWriter::new(tmp.as_file_mut());
    let searched_plan = searched_root::read(&source, |g| {
        if visited == roots {
            return Ok(());
        }
        let tape = rows.next().context("missing terminal row")?;
        let teacher = teachers
            .remove(&g.identity)
            .context("missing teacher row")?;
        let (view, indices, actions) = confirm::candidates(&g, &lex, &klv, &teacher)?;
        ensure!(
            tape[..8] == g.seed.to_le_bytes()
                && tape[8..40] == g.identity
                && tape[40..44].iter().copied().map(usize::from).eq(indices)
        );
        writer.write_all(&tape[..44])?;
        let deals = Deals::new(&lex, &view);
        let mut draws = confirm::world_stream(&g.identity);
        for w in 0..worlds {
            let deal = deals.sample(draws.next_u64());
            let fork = deals.fork(&deal);
            writer.write_all(&deal.responder)?;
            for (i, action) in actions.iter().enumerate() {
                let after = fork.play(action);
                let (reply, score) = after
                    .static_reply(&klv)
                    .context("expected a nonterminal afterboard")?;
                let used = reply.consumed();
                let kept = std::array::from_fn(|t| deal.responder[t] - used[t]);
                let placed = if matches!(reply, Action::Place(_)) {
                    used.iter().sum()
                } else {
                    0
                };
                writer.write_all(&i16::try_from(score)?.to_le_bytes())?;
                writer.write_all(&klv.leave_value(&kept).to_le_bytes())?;
                writer.write_all(&[placed])?;
                if w == 0 && visited % 128 == 0 {
                    let result = after
                        .settle(&klv, Policy::Searched, 8, 8192)
                        .map_err(anyhow::Error::msg)?;
                    let start = 44 + (4 * w + i) * 9;
                    ensure!(
                        result.spread
                            == i32::from(i16::from_le_bytes(tape[start..start + 2].try_into()?)),
                        "physical world does not reproduce searched settlement"
                    );
                    verified += 1;
                }
            }
        }
        visited += 1;
        Ok(())
    })?;
    ensure!(
        searched_plan["klv"] == factual::digest(leaves)?
            && visited == roots
            && rows.next().is_none()
            && teachers.is_empty()
    );
    writer.flush()?;
    drop(writer);
    let digest = factual::digest(tmp.path())?;
    let data = out.join("racks.bin");
    if data.exists() {
        ensure!(factual::digest(&data)? == digest);
    } else {
        tmp.persist_noclobber(&data)?;
    }
    let receipt = json!({"schema":"afterfield-physical-racks-v1","split":split,"roots":roots,
        "worlds":worlds,"row_bytes":44+worlds*55,"sha256":digest,"settlement_replays":verified,
        "terminal_release":manifest,"binary":factual::digest(&std::env::current_exe()?)?});
    fs::write(
        out.join("manifest.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    println!("roots={visited} draws={worlds} replayed={verified} sha256={digest}");
    Ok(())
}
