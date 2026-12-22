use super::*;
use crab_core::{klv::Klv, player::Candidate};
use crab_inference::spatial::distribution::OutcomeInput;
use std::collections::HashMap;

#[derive(Deserialize)]
struct Contest {
    seed: u64,
    leg: u8,
    ply: u16,
    identity: [u8; 32],
    pair: [(Key, i32, f32, u8); 2],
}

pub fn run(args: &[String]) -> Result<()> {
    let [kwg, leaves, facts, prices, checkpoint, out] = args else {
        anyhow::bail!("distribution-contests KWG KLV FACTUAL CONTEST_JSONL CHECKPOINT NEW_JSONL")
    };
    let mut reader = BufReader::new(fs::File::open(prices)?).lines();
    let header: serde_json::Value = serde_json::from_str(&reader.next().context("header")??)?;
    ensure!(
        header["facts"] == factual::digest(&Path::new(facts).join("manifest.json"))?
            && header["klv"] == factual::digest(leaves.as_ref())?
            && factual::digest(kwg.as_ref())? == factual::GRAPH
    );
    let rows = reader
        .map(|l| Ok(serde_json::from_str::<Contest>(&l?)?))
        .collect::<Result<Vec<_>>>()?;
    ensure!(header["roots"] == rows.len() && !rows.is_empty());
    let index: HashMap<_, _> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| ((r.seed, r.leg, r.ply), i))
        .collect();
    ensure!(index.len() == rows.len(), "duplicate contest");
    let lex = text(Kwg::from_bytes(&fs::read(kwg)?))?;
    let klv = text(Klv::from_bytes(&fs::read(leaves)?))?;
    let mut prepared = Vec::with_capacity(rows.len());
    factual::read(
        facts.as_ref(),
        header["split"].as_str().context("split")?,
        |r| {
            let Some(&i) = index.get(&(r.seed, r.leg, r.ply)) else {
                return Ok(());
            };
            let row = &rows[i];
            let v = r.input.view();
            ensure!(
                r.eligible
                    && row.identity
                        == factual::identity(
                            &v.board,
                            &v.rack,
                            r.input.scores,
                            r.input.bag,
                            r.input.scoreless
                        )
            );
            let legal = generate(&lex, &v.board, &[v.rack], r.input.bag.into());
            let mut inputs = vec![];
            for (key, score, eq, used) in &row.pair {
                let act = action(key);
                let mv = legal
                    .iter()
                    .find(|m| m.action == act)
                    .context("illegal contest action")?;
                let keep = std::array::from_fn(|t| v.rack[t] - mv.consumed[t]);
                ensure!(
                    mv.score == *score
                        && mv.consumed.iter().sum::<u8>() == *used
                        && *eq == mv.score as f32 + klv.leave_value(&keep)
                );
                inputs.push(OutcomeInput::new(
                    &lex,
                    &v,
                    &Candidate {
                        action: act,
                        score: *score,
                        prior: *eq,
                        samples: 0,
                        mean: 0.,
                    },
                ));
            }
            prepared.push((i, inputs));
            Ok(())
        },
    )?;
    prepared.sort_by_key(|r| r.0);
    ensure!(prepared.len() == rows.len() && prepared.iter().enumerate().all(|(i, v)| i == v.0));
    let mut net = text(Net::load(checkpoint.as_ref(), Precision::F16))?;
    let mut log = std::io::BufWriter::new(fs::File::create_new(out)?);
    writeln!(
        log,
        "{}",
        json!({"checkpoint":factual::digest(checkpoint.as_ref())?,"prices":factual::digest(prices.as_ref())?,"roots":rows.len()})
    )?;
    for chunk in prepared.chunks(32) {
        let inputs: Vec<_> = chunk.iter().flat_map(|(_, p)| p).collect();
        let values = text(net.outcome_batch(&inputs, None))?;
        ensure!(values.iter().flatten().all(|x| x.is_finite()));
        for ((i, _), p) in chunk.iter().zip(values.chunks_exact(2)) {
            writeln!(log, "{}", json!({"identity":rows[*i].identity,"pred":p}))?;
        }
    }
    log.flush()?;
    Ok(())
}
