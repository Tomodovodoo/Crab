//! The value net's own one-ply order of sibling moves, on two fixed label sets
//! from the actor's hybrid search: wide-list turns (`crab-wide-labels-v1`, every
//! static top-64 arm on shared worlds) and the held-out fork pairs of the
//! hybrid-gap fit. Each arm's afterstate is scored from the
//! mover's view before refill, in both board orientations, by every listed
//! checkpoint. `tools/move_order_report.py` grades the rows. No search runs
//! here, so the GPU work is a few thousand rows per checkpoint.
use super::*;
use crab_arena::{draw_returns::pack_searched, siblings::ActorPair};
use crab_core::{
    movegen::Prepared,
    player::{
        Candidate, cutoff::{self, greedy::{Leaf, LeafMove}, joint::JointLeaf},
    },
};
use crab_inference::spatial::{Precision, leaf::{LeafCritic, LeafCriticInput}};
use std::io::Write;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Named {
    name: String,
    path: PathBuf,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    kwg: Asset,
    klv: Asset,
    /// Finished wide-label directories.
    #[serde(default)]
    wide: Vec<PathBuf>,
    /// The hybrid-gap index. Only its test rows are scored.
    pairs: Option<Asset>,
    #[serde(default)]
    models: Vec<Named>,
    /// Diagnostic: sample this many opponent racks per wide arm and record the
    /// opponent's best static reply (`threats.jsonl`). CPU only.
    #[serde(default)]
    threat_racks: usize,
}

#[derive(Deserialize)]
struct WideRow {
    schema: String,
    id: String,
    panel: String,
    game: u64,
    ply: usize,
    bag: usize,
    cgp: String,
    prefix: Vec<(Move, i32)>,
    arms: Vec<WideArm>,
}

#[derive(Deserialize)]
struct WideArm {
    act: Move,
    score: i32,
}

#[derive(Deserialize)]
struct PairEntry {
    dir: PathBuf,
    manifest_sha256: String,
    source: u64,
    root_identity: String,
    test: bool,
}

/// One scored afterstate: the key names the turn and arm, `native` is the
/// static spread prior (margin plus leave) the encoder is given.
struct Item {
    key: serde_json::Value,
    native: f64,
    inputs: [LeafCriticInput; 2],
    /// The afterboard and the pool the opponent's rack comes from (wide arms only).
    after: Option<([u8; 225], Rack, usize)>,
}

/// The opponent's best static reply (score plus leave) on `racks` racks drawn
/// from the pool: mean equity, mean score, bingo share and the mean of the best
/// score over the static top 8.
fn threat(lex: &Kwg, klv: &Klv, board: &[u8; 225], pool: &Rack, bag: usize, racks: usize, seed: u64) -> [f64; 4] {
    use rand::{Rng, SeedableRng};
    let prepared = Prepared::new(lex, board);
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let tiles: Vec<u8> = (0..27u8).flat_map(|t| std::iter::repeat_n(t, usize::from(pool[usize::from(t)]))).collect();
    let mut sum = [0.; 4];
    for _ in 0..racks {
        let mut bag_tiles = tiles.clone();
        let mut rack = [0u8; 27];
        for _ in 0..7.min(bag_tiles.len()) {
            let i = rng.gen_range(0..bag_tiles.len());
            rack[usize::from(bag_tiles.swap_remove(i))] += 1;
        }
        let top = crab_core::movegen::words::top_k(&prepared, lex.word_map(), &rack, bag,
            crab_core::player::leave_term(klv, None), 8);
        if let Some(b) = top.first() {
            let placed = match b.action { Action::Place(s) => s.iter().filter(|&&x| x != 0).count(), _ => 0 };
            sum[0] += f64::from(b.equity);
            sum[1] += f64::from(b.score);
            sum[2] += f64::from(u8::from(placed == 7));
            sum[3] += f64::from(top.iter().map(|m| m.score).max().unwrap_or(0));
        }
    }
    sum.map(|x| x / racks as f64)
}

/// The reply chooser's row for a root candidate, as `greedy::reply::chooser_row`
/// builds it: the mover's leave and one public pool, before refill, last mover first.
#[allow(clippy::type_complexity)]
fn afterstate(lex: &Kwg, klv: &Klv, root: &Root, last: LeafMove, c: &Candidate)
    -> Result<(f64, [LeafCriticInput; 2], ([u8; 225], Rack, usize))> {
    let v = &root.view;
    let used = c.action.consumed();
    let kept: Rack = std::array::from_fn(|i| v.rack[i] - used[i]);
    let mut bag = root.bag;
    let board = match c.action {
        Action::Place(slots) => {
            bag = bag.checked_sub(used.iter().map(|&n| usize::from(n)).sum::<usize>().min(bag))
                .context("bag underflow")?;
            crab_core::lanes::apply_place(&v.board, &slots)
        }
        _ => v.board,
    };
    ensure!(bag > 0, "the move empties the bag");
    let scores = [v.scores[0] + c.score, v.scores[1]];
    let scoreless = if c.score == 0 { v.scoreless + 1 } else { 0 };
    ensure!(scoreless < 6, "the move ends the game");
    let margin = scores[0] - scores[1];
    let native = f64::from(margin) + f64::from(klv.leave_value(&kept));
    let own = crate::spatial_leaf::exchanges(&root.public);
    let exchanges = [own[0] + u16::from(matches!(c.action, Action::Exchange(_))), own[1]];
    let history = [last, LeafMove::from_action(c.action, c.score)];
    let unseen = JointLeaf::pack(board, [Some(kept), None], 1, scores, scoreless, bag, 0.).unseen;
    let prepared = Prepared::new(lex, &board);
    let input = LeafCriticInput::from_leaf(Leaf {
        public_choice: true,
        scores,
        history,
        exchanges,
        board: &board,
        prepared: &prepared,
        kept: [kept, [0; 27]],
        unassigned: unseen,
        margin: margin.try_into()?,
        bag: bag.try_into()?,
        scoreless,
        native_spread: native as f32,
        native_mp: 0.,
    });
    let flipped = LeafCriticInput::transposed(lex, &board, [kept, [0; 27]], unseen, scores, bag.try_into()?,
        scoreless, history, exchanges, native as f32);
    Ok((native, [input, flipped], (board, unseen, bag)))
}

fn wide_items(lex: &Kwg, klv: &Klv, dir: &Path) -> Result<Vec<Item>> {
    use rayon::prelude::*;
    let text = fs::read_to_string(dir.join("index.jsonl"))?;
    let rows: Vec<WideRow> = text.lines().map(serde_json::from_str).collect::<Result<_, _>>()?;
    let per: Vec<Vec<Item>> = rows.par_iter().map(|r| -> Result<Vec<Item>> {
        ensure!(r.schema == wide::SCHEMA, "{} is not a wide-label row", r.id);
        let position = Position { id: r.id.clone(), game: r.game, source: 0, ply: r.ply, bag: r.bag,
            band: band(r.bag), cgp: r.cgp.clone(), prefix: r.prefix.clone() };
        let root = Root::restore(&position, lex)?;
        let field = cutoff::deep_candidates(lex, klv, &root.view);
        // The label's field is the static top 64 in order, with the recorded
        // move appended when it falls outside.
        ensure!(field.len() <= r.arms.len() && field.iter().zip(&r.arms)
            .all(|(c, a)| Move::from(c.action) == a.act && c.score == a.score), "{}: field differs from its label", r.id);
        let last = r.prefix.last().map_or(LeafMove::Missing, |&(m, s)| LeafMove::from_action(Action::from(m), s));
        r.arms.iter().enumerate().map(|(i, a)| {
            let c = Candidate { action: Action::from(a.act), score: a.score, prior: f32::NAN, samples: 0, mean: 0. };
            let (native, inputs, after) = afterstate(lex, klv, &root, last, &c).with_context(|| format!("{} arm {i}", r.id))?;
            Ok(Item { key: json!({"set": "wide", "panel": r.panel, "id": r.id, "arm": i}), native, inputs, after: Some(after) })
        }).collect()
    }).collect::<Result<_>>()?;
    Ok(per.into_iter().flatten().collect())
}

fn pair_items(lex: &Kwg, klv: &Klv, index: &Asset) -> Result<Vec<Item>> {
    use rayon::prelude::*;
    let entries: Vec<PairEntry> = String::from_utf8(index.read()?)?.lines()
        .map(serde_json::from_str).collect::<Result<_, _>>()?;
    let per: Vec<Vec<Item>> = entries.par_iter().filter(|e| e.test).map(|e| -> Result<Vec<Item>> {
        ensure!(crab_arena::factual::digest(&e.dir.join("manifest.json"))? == e.manifest_sha256);
        let p = ActorPair::read(&e.dir)?.context("missing fork")?;
        ensure!(p.source == e.source && p.root_identity == e.root_identity, "pair {} changed", e.source);
        (0..2).map(|arm| {
            let row = &p.rows[arm];
            let pack = |t| pack_searched(row, t, lex, klv, None).map(|x| x.0);
            Ok(Item { key: json!({"set": "pairs", "source": e.source, "arm": arm}),
                native: row.baseline(klv), inputs: [pack(false)?, pack(true)?], after: None })
        }).collect()
    }).collect::<Result<_>>()?;
    Ok(per.into_iter().flatten().collect())
}

pub fn run(request: &Path, out: &Path) -> Result<()> {
    let plan: Plan = serde_json::from_slice(&fs::read(request)?)?;
    let lex = Kwg::from_bytes(&plan.kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&plan.klv.read()?).map_err(anyhow::Error::msg)?;
    let mut items = vec![];
    for dir in &plan.wide {
        items.extend(wide_items(&lex, &klv, dir).with_context(|| dir.display().to_string())?);
    }
    if let Some(index) = &plan.pairs {
        items.extend(pair_items(&lex, &klv, index)?);
    }
    ensure!(!items.is_empty(), "nothing to score");
    fs::create_dir_all(out)?;
    if plan.threat_racks > 0 {
        use rayon::prelude::*;
        let rows: Vec<String> = items.par_iter().filter_map(|i| i.after.as_ref().map(|a| (i, a))).map(|(i, (board, pool, bag))| {
            let seed = seed_of(&format!("move-order-threat/{}", i.key));
            let t = threat(&lex, &klv, board, pool, *bag, plan.threat_racks, seed);
            let mut row = i.key.clone();
            row["threat"] = json!(t);
            row.to_string()
        }).collect();
        fs::write(out.join("threats.jsonl"), rows.join("\n") + "\n")?;
        println!("threats for {} arms at {} racks", rows.len(), plan.threat_racks);
    }
    println!("{} afterstates, {} checkpoints", items.len(), plan.models.len());
    let inputs: Vec<LeafCriticInput> = items.iter().flat_map(|i| i.inputs.iter().cloned()).collect();
    for m in &plan.models {
        let asset = Asset { path: m.path.clone(), sha256: m.sha256.clone() };
        let net = LeafCritic::from_bytes(&asset.read()?, Precision::F32).map_err(anyhow::Error::msg)?;
        ensure!(net.is_v2(), "{} is not a leaf-v2 checkpoint", m.name);
        let mut pred = Vec::with_capacity(inputs.len());
        for chunk in inputs.chunks(128) {
            pred.extend(net.predict(chunk).map_err(anyhow::Error::msg)?);
        }
        ensure!(pred.len() == inputs.len() && pred.iter().all(|p| p.mp.is_finite() && p.spread.is_finite()));
        let mut file = std::io::BufWriter::new(fs::File::create_new(out.join(format!("{}.jsonl", m.name)))?);
        for (item, p) in items.iter().zip(pred.chunks_exact(2)) {
            let mut row = item.key.clone();
            row["native"] = json!(item.native);
            row["mp"] = json!([p[0].mp, p[1].mp]);
            row["spread"] = json!([p[0].spread, p[1].spread]);
            writeln!(file, "{row}")?;
        }
        file.flush()?;
        println!("{} sha256={} rows={}", m.name, m.sha256, items.len());
    }
    Ok(())
}
