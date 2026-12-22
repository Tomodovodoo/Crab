//! Price the information that a responder forecast cannot see. Each record
//! retains the root player's true pre-refill leaves beside both responder
//! predictions. The private tiles never enter the responder query.
use anyhow::{Context, Result, ensure};
use crab_arena::{factual, searched_forks::Group};
use crab_core::{
    klv::Klv,
    movegen::{self, Action, Kwg},
    player::static_choice,
};
use crab_inference::searched_reply::{Model, Query};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::Path,
};

pub(super) fn run(args: &[String]) -> Result<()> {
    let [checkpoint, graph, leaves, parent, shard] = args else {
        anyhow::bail!("grade CHECKPOINT KWG KLV FACTUAL_DIR FORK_SHARD");
    };
    let shard = Path::new(shard);
    let parent = Path::new(parent);
    let manifest: Value = serde_json::from_slice(&fs::read(shard.join("manifest.json"))?)?;
    let groups = shard.join("groups.jsonl");
    ensure!(
        manifest["schema"] == "searched-forks-v1"
            && manifest["rows_sha256"] == factual::digest(&groups)?
            && manifest["factual"] == factual::digest(&parent.join("manifest.json"))?
            && manifest["kwg"] == factual::GRAPH
            && factual::digest(graph.as_ref())? == factual::GRAPH
            && manifest["klv"] == factual::digest(leaves.as_ref())?,
        "incompatible fork inputs"
    );
    let split = manifest["split"].as_str().context("missing split")?;
    factual::read(parent, split, |_| Ok(()))?;
    let mut original = BufReader::new(fs::File::open(parent.join(format!("{split}.rows")))?);
    let lex = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let model = Model::load(checkpoint.as_ref()).map_err(anyhow::Error::msg)?;
    let sha = factual::digest(checkpoint.as_ref())?;
    let mut seen = std::collections::HashSet::new();
    let mut emitted = 0;
    for line in BufReader::new(fs::File::open(groups)?).lines() {
        let g: Group = serde_json::from_str(&line?)?;
        ensure!(seen.insert(g.ordinal) && manifest["worlds"] == g.worlds.len());
        let offset = g
            .ordinal
            .checked_mul(factual::WIDTH)
            .context("row offset overflow")?;
        original.seek(SeekFrom::Start(offset.try_into()?))?;
        let mut packed = [0; factual::WIDTH];
        original.read_exact(&mut packed)?;
        let r = factual::decode(&packed)?;
        ensure!(r.eligible && (r.seed, r.leg, r.ply) == (g.seed, g.leg, g.ply));
        let i = &r.input;
        let moves = movegen::generate(&lex, &i.board, &[i.rack], i.bag.into());
        let Some(first) = g.worlds.first() else {
            anyhow::bail!("no deals")
        };
        if first.branches.len() < 2 {
            continue;
        }
        let pair = [first.branches[0].legal_row, first.branches[1].legal_row];
        ensure!(pair[0] != pair[1]);
        let mut after = Vec::new();
        for &row in &pair {
            let m = moves.get(row).context("legal row out of range")?;
            after.push(i.after(m.action)?);
        }
        ensure!(moves[pair[0]].action == r.played && moves[pair[0]].score == i32::from(r.score));
        let root_scores = pair.map(|j| moves[j].score);
        let root_leaves = [klv.leave_value(&after[0].1), klv.leave_value(&after[1].1)];
        let mut queries = Vec::new();
        let mut samples = Vec::new();
        for world in &g.worlds {
            ensure!(world.branches.iter().map(|b| b.legal_row).eq(pair));
            if world.branches.iter().any(|b| b.reply.is_none()) {
                continue;
            }
            let mut observed = Vec::new();
            for (j, branch) in world.branches.iter().enumerate() {
                let reply = branch.reply.as_ref().unwrap();
                let view = reply.view()?;
                ensure!(
                    view.board == after[j].0
                        && reply.mover_spread == -branch.spread
                        && view.scores
                            == [
                                i32::from(i.scores[1]),
                                i32::from(i.scores[0]) + root_scores[j]
                            ]
                );
                let greedy = static_choice(&lex, &klv, &view);
                queries.push(Query::new(&lex, &view));
                observed.push(
                    json!({"searched_score":reply.score,"static_score":greedy.score,
                    "searched_bingo":reply.slots[6]!=0,
                    "static_bingo":matches!(greedy.action, Action::Place(s) if s[6]!=0),
                    "root_spread":branch.spread}),
                );
            }
            samples.push(json!({"deal":world.deal, "branches":observed}));
        }
        let mut predictions = Vec::new();
        for batch in queries.chunks(512) {
            predictions.extend(
                model
                    .predict(&batch.iter().collect::<Vec<_>>())
                    .map_err(anyhow::Error::msg)?,
            );
        }
        for (sample, values) in samples.iter_mut().zip(predictions.chunks_exact(2)) {
            for (j, p) in values.iter().enumerate() {
                sample["branches"][j]["forecast"] = json!(p);
            }
        }
        println!(
            "{}",
            json!({"seed":g.seed,"leg":g.leg,"ply":g.ply,"ordinal":g.ordinal,
            "split":split,"checkpoint":sha,"factual":manifest["factual"],"source":manifest["rows_sha256"],
            "teacher":[manifest["kwg"], manifest["klv"], manifest["inner"], manifest["nodes"], manifest["worlds"]],
            "root_scores":root_scores,"root_leaves":root_leaves,"same_kept":after[0].1==after[1].1,
            "samples":samples})
        );
        emitted += 1;
    }
    ensure!(manifest["roots"] == seen.len(), "incomplete shard");
    println!(
        "{}",
        json!({"complete":true,"source":manifest["rows_sha256"],
        "roots":seen.len(),"emitted":emitted})
    );
    Ok(())
}
