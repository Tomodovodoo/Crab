//! Build paired reply-score labels on the authenticated 50k public roots.
//! Only the root identity and replicated score differences enter the sidecar.
use anyhow::{Context, Result, ensure};
use crab_arena::{
    cf_shard::Key,
    factual,
    searched_root::{self, Group},
};
use crab_core::{
    klv::Klv,
    movegen::{Action, Kwg, Prepared, words},
    player::{View, searched_settlement::Deals},
};
use crab_inference::searched_reply::{Query, admission::Pair};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{BufReader, BufWriter, Write},
    path::Path,
};

#[derive(Serialize, Deserialize)]
struct Labels {
    schema: String,
    split: String,
    source: String,
    graph: String,
    leaves: String,
    worlds: usize,
    // The two sums let the target noise be checked on exactly the training frame.
    rows: Vec<([u8; 32], [i32; 2])>,
}
pub(super) fn action(k: &Key) -> Action {
    match k {
        Key::Place(s) => Action::Place(*s),
        Key::Exchange(r) => Action::Exchange(*r),
        Key::Pass => Action::Pass,
    }
}
pub(super) fn view(g: &Group) -> Result<View> {
    let board = g.before.as_slice().try_into()?;
    let mut unseen = [0; 27];
    for tile in crab_inference::fixture::unseen(&board, &g.rack) {
        unseen[tile as usize] += 1;
    }
    Ok(View {
        board,
        rack: g.rack,
        unseen,
        opponent_rack_size: usize::from(g.opponent_count),
        scores: g.scores.map(i32::from),
        scoreless: g.scoreless,
        last: None,
    })
}
pub fn generate(dir: &Path, graph: &Path, leaves: &Path, worlds: usize, out: &Path) -> Result<()> {
    ensure!(!out.exists() && (2..=256).contains(&worlds) && worlds % 2 == 0);
    let graph_sha = factual::digest(graph)?;
    let leaves_sha = factual::digest(leaves)?;
    let plan: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("plan.json"))?)?;
    ensure!(graph_sha == factual::GRAPH && plan["klv"] == leaves_sha);
    let lex = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let mut rows = Vec::new();
    let plan = searched_root::read(dir, |g| {
        let v = view(&g)?;
        let deals = Deals::new(&lex, &v);
        let board0 = g.siblings[0].board.as_slice().try_into()?;
        let board1 = g.siblings[1].board.as_slice().try_into()?;
        let boards = [Prepared::new(&lex, board0), Prepared::new(&lex, board1)];
        let bags = g.siblings.each_ref().map(|s| match &s.action {
            Key::Place(slots) => usize::from(g.bag) - slots.iter().take_while(|&&s| s != 0).count(),
            _ => usize::from(g.bag),
        });
        let seed = u64::from_le_bytes(g.identity[..8].try_into()?);
        let mut sums = [0; 2];
        for w in 0..worlds {
            let sampled = deals.sample(seed ^ (w as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
            let scores = [0, 1]
                .map(|i| words::best_klv(&boards[i], &sampled.responder, bags[i], &klv).score);
            sums[w % 2] += scores[0] - scores[1];
        }
        rows.push((g.identity, sums));
        Ok(())
    })?;
    let data = Labels {
        schema: "root-reply-score-v1".into(),
        split: plan["split"].as_str().context("split")?.into(),
        source: factual::digest(&dir.join("release.json"))?,
        graph: graph_sha,
        leaves: leaves_sha,
        worlds,
        rows,
    };
    let mut temp = tempfile::NamedTempFile::new_in(out.parent().context("parent")?)?;
    {
        let mut w = BufWriter::new(&mut temp);
        serde_json::to_writer(&mut w, &data)?;
        w.flush()?;
    }
    temp.persist_noclobber(out)?;
    Ok(())
}
pub fn load(dir: &Path, sidecar: &Path, lex: &Kwg, split: &str) -> Result<Vec<Pair>> {
    let labels: Labels = serde_json::from_reader(BufReader::new(fs::File::open(sidecar)?))?;
    ensure!(
        labels.schema == "root-reply-score-v1"
            && labels.source == factual::digest(&dir.join("release.json"))?
            && labels.graph == factual::GRAPH
            && labels.split == split
            && (2..=256).contains(&labels.worlds)
            && labels.worlds % 2 == 0
    );
    let mut out = Vec::with_capacity(labels.rows.len());
    let plan = searched_root::read(dir, |g| {
        let (id, sums) = labels.rows.get(out.len()).context("missing target")?;
        ensure!(id == &g.identity);
        out.push(Pair {
            board: Query::new(lex, &view(&g)?),
            actions: g.siblings.each_ref().map(|s| action(&s.action)),
            gap: sums.iter().map(|&s| s as f32).sum::<f32>() / labels.worlds as f32,
        });
        Ok(())
    })?;
    ensure!(
        plan["split"] == split && plan["klv"] == labels.leaves && labels.rows.len() == out.len()
    );
    Ok(out)
}

/// Compare the two selectors on the same independently searched settlements.
/// Each physical seed is one cluster, including both legs and repeated turns.
pub fn grade(
    dir: &Path,
    lex: &Kwg,
    model: &crab_inference::searched_reply::admission::Admission,
) -> Result<()> {
    let mut clusters = std::collections::BTreeMap::<u64, (usize, f64)>::new();
    let mut changes = 0;
    let mut roots = 0;
    let mut decisive = 0;
    let mut correct = [0; 2];
    let mut total_delta = 0.;
    let mut regret = [0.; 2];
    let plan = searched_root::read(dir, |g| {
        let actions = g.siblings.each_ref().map(|s| action(&s.action));
        let dangers = model
            .dangers(&Query::new(lex, &view(&g)?), &actions)
            .map_err(anyhow::Error::msg)?;
        ensure!(dangers.len() == 2 && dangers.iter().all(|d| d.is_finite()));
        let equity = g.siblings.each_ref().map(|s| s.static_equity);
        let pick =
            |x: [f32; 2]| usize::from(x[1] > x[0] || (x[0] == x[1] && actions[1] < actions[0]));
        let classical = pick(equity);
        let factored = pick([equity[0] - dangers[0], equity[1] - dangers[1]]);
        changes += usize::from(classical != factored);
        let mp = g.siblings.each_ref().map(|s| {
            s.settled_spreads
                .iter()
                .map(|x| f64::from(x.signum() + 1) * 0.5)
                .sum::<f64>()
                / s.settled_spreads.len() as f64
        });
        if mp[0] != mp[1] {
            decisive += 1;
            for (hits, i) in correct.iter_mut().zip([classical, factored]) {
                *hits += usize::from(mp[i] > mp[1 - i]);
            }
        }
        for (sum, choice) in regret.iter_mut().zip([classical, factored]) {
            *sum += mp[0].max(mp[1]) - mp[choice];
        }
        let delta = mp[factored] - mp[classical];
        total_delta += delta;
        roots += 1;
        let entry = clusters.entry(g.seed).or_default();
        entry.0 += 1;
        entry.1 += delta;
        Ok(())
    })?;
    ensure!(plan["split"] == "dev" && clusters.len() > 1);
    let mean = total_delta / roots as f64;
    let n = clusters.len() as f64;
    let se = (n / (n - 1.)
        * clusters
            .values()
            .map(|&(m, s)| (s - m as f64 * mean).powi(2))
            .sum::<f64>())
    .sqrt()
        / roots as f64;
    println!(
        "{}",
        serde_json::json!({"roots":roots,"seeds":clusters.len(),"decisive":decisive,"static_correct":correct[0],"factored_correct":correct[1],"changed":changes,"static_regret_pp":100.*regret[0]/roots as f64,"factored_regret_pp":100.*regret[1]/roots as f64,"settled_delta_pp":100.*mean,"seed_cluster_se_pp":100.*se})
    );
    Ok(())
}
