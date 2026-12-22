//! Offline lists, fitting and held-out grading for the CPU move pre-ranker
//! in `crab_core::preranker`.
//!
//! `preranker-extract` replays recorded games and writes one JSON list per
//! searched decision: the public position, the mover's rack and the label.
//! A label is either the move the live search chose (`chosen`) or searched
//! values for a wide candidate list (`moves`, each with `q`).
//!
//! `preranker-fit` regenerates the static score-plus-leave field for each
//! list, extracts features, fits a listwise softmax ranker per bag band and
//! grades it on held-out game groups against static order.
use super::{Action as Played, Kwg, Match, game_with_observer, hash};
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    movegen::{self, Action},
    player::{self, View},
    preranker::{self, BAND_NAMES, BANDS, FEATURES, Mlp, Model, NAMES, Position},
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{fs, io::Write, time::Instant};

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum JsonAction {
    Place(Vec<u16>),
    Exchange(Vec<u8>),
    Pass,
}

impl JsonAction {
    fn of(a: Action) -> Self {
        match a {
            Action::Place(s) => JsonAction::Place(s.into_iter().take_while(|&x| x != 0).collect()),
            Action::Exchange(r) => JsonAction::Exchange(r.to_vec()),
            Action::Pass => JsonAction::Pass,
        }
    }
    fn action(&self) -> Result<Action> {
        Ok(match self {
            JsonAction::Place(s) => {
                // Sources pad placements with zero slots to seven.
                let tiles: Vec<u16> = s.iter().copied().filter(|&x| x != 0).collect();
                ensure!(!tiles.is_empty() && tiles.len() <= 7, "bad placement");
                let mut slots = [0u16; 7];
                slots[..tiles.len()].copy_from_slice(&tiles);
                slots[..tiles.len()].sort_unstable();
                Action::Place(slots)
            }
            JsonAction::Exchange(r) => Action::Exchange(r.as_slice().try_into()?),
            JsonAction::Pass => Action::Pass,
        })
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct LabelledMove {
    pub action: JsonAction,
    pub q: f64,
    /// Means over the even and the odd worlds, for split-half value loss.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub halves: Option<[f64; 2]>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ListRecord {
    /// Game identity, so held-out folds never split a game.
    pub group: String,
    pub ply: usize,
    pub bag: usize,
    pub board: Vec<u8>,
    pub rack: Vec<u8>,
    pub unseen: Vec<u8>,
    pub opp: usize,
    pub scores: [i32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen: Option<JsonAction>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub moves: Vec<LabelledMove>,
    #[serde(default)]
    pub source: String,
    /// `test`, `train` or `dev` when the label source assigns one.
    #[serde(default)]
    pub split: String,
}

impl ListRecord {
    fn view(&self) -> Result<View> {
        Ok(View {
            board: self.board.as_slice().try_into().context("board")?,
            rack: self.rack.as_slice().try_into().context("rack")?,
            unseen: self.unseen.as_slice().try_into().context("unseen")?,
            opponent_rack_size: self.opp,
            scores: self.scores,
            scoreless: 0,
            last: None,
        })
    }
}

/// `preranker-extract <kwg> <out.jsonl> <min-bag> <pair.json>...`: every
/// decision by a hybrid (`search=spatial-leaf`) seat, labelled with its move.
pub(super) fn extract(graph: &str, out: &str, min_bag: usize, paths: &[String]) -> Result<()> {
    let bytes = fs::read(graph)?;
    let digest = hash(&bytes);
    let lex = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    let mut file = std::io::BufWriter::new(fs::File::create(out)?);
    let mut written = 0usize;
    for path in paths {
        let raw = fs::read(path)?;
        let pair: Match = serde_json::from_slice(&raw)?;
        ensure!(pair.kwg_sha256 == digest, "lexicon mismatch at {path}");
        for (leg, game) in pair.games.iter().enumerate() {
            let mut ply = 0;
            let mut rows = Vec::new();
            game_with_observer(&pair, leg, &lex, None, Some(game), |obs, played, score| {
                let index = ply;
                ply += 1;
                let turn = &game.turns[index];
                let hybrid = turn.row.as_deref().is_some_and(|r| r.contains("search=spatial-leaf"));
                if !hybrid || obs.bag_size < min_bag {
                    return Ok(());
                }
                ensure!(turn.bag_count == obs.bag_size, "bag mismatch at {path} leg {leg} ply {index}");
                let view = View::of(obs);
                let moves = movegen::generate(&lex, &view.board, &[view.rack], obs.bag_size);
                let chosen = moves
                    .iter()
                    .find(|m| m.score == score && Played::try_from(m.action).as_ref() == Ok(played))
                    .with_context(|| format!("missing played action at {path} leg {leg} ply {index}"))?;
                rows.push(ListRecord {
                    // Both legs and any rerun of a deal share one group.
                    group: format!("seed{}", pair.seed),
                    ply: index,
                    bag: obs.bag_size,
                    board: view.board.to_vec(),
                    rack: view.rack.to_vec(),
                    unseen: view.unseen.to_vec(),
                    opp: view.opponent_rack_size,
                    scores: view.scores,
                    chosen: Some(JsonAction::of(chosen.action)),
                    moves: Vec::new(),
                    source: format!("hybrid-60s-choice {path}#{leg}"),
                    // Every recorded match turn is a test position for W2's labels.
                    split: "test".into(),
                });
                Ok(())
            })?;
            for r in rows {
                serde_json::to_writer(&mut file, &r)?;
                file.write_all(b"\n")?;
                written += 1;
            }
        }
    }
    file.flush()?;
    eprintln!("wrote {written} lists to {out}");
    Ok(())
}

fn board_from_cgp(cgp: &str) -> Result<[u8; 225]> {
    let rows = cgp.split_whitespace().next().context("empty cgp")?;
    let mut board = [0u8; 225];
    let rows: Vec<&str> = rows.split('/').collect();
    ensure!(rows.len() == 15, "cgp rows");
    for (r, row) in rows.iter().enumerate() {
        let (mut col, mut run) = (0usize, 0usize);
        for c in row.bytes() {
            if c.is_ascii_digit() {
                run = run * 10 + usize::from(c - b'0');
                continue;
            }
            col += std::mem::take(&mut run);
            ensure!(col < 15 && c.is_ascii_alphabetic(), "cgp row {r}");
            board[r * 15 + col] = (c.to_ascii_uppercase() - b'A' + 1) | if c.is_ascii_lowercase() { 128 } else { 0 };
            col += 1;
        }
        ensure!(col + run == 15, "cgp row {r} width");
    }
    Ok(board)
}

/// `preranker-wide <labels-dir> <out.jsonl>`: W2's `crab-wide-labels-v1`
/// rows as pre-ranker lists. Each arm's label is its match-point mean over
/// the `all` block's common worlds, with even- and odd-world half means.
pub(super) fn wide(dir: &str, out: &str) -> Result<()> {
    let values = fs::read(format!("{dir}/values.f32"))?;
    let at = |byte: usize| -> f64 { f64::from(f32::from_le_bytes(values[byte..byte + 4].try_into().unwrap())) };
    let mut file = std::io::BufWriter::new(fs::File::create(out)?);
    let (mut written, mut native) = (0usize, 0usize);
    for line in fs::read_to_string(format!("{dir}/index.jsonl"))?.lines().filter(|l| !l.trim().is_empty()) {
        let row: serde_json::Value = serde_json::from_str(line)?;
        ensure!(row["schema"] == "crab-wide-labels-v1", "schema");
        if row["model_sha256"] == "native-stand-in" {
            native += 1;
        }
        let arms = row["arms"].as_array().context("arms")?;
        let block = row["blocks"].as_array().context("blocks")?.iter().find(|b| b["stage"] == "all").context("all block")?;
        let cols = block["arms"].as_array().context("block arms")?;
        let worlds = block["worlds"].as_u64().context("worlds")? as usize;
        let base = block["mp_offset"].as_u64().context("mp_offset")? as usize;
        ensure!(base + 4 * worlds * cols.len() <= values.len(), "values.f32 too short");
        let mut moves: Vec<LabelledMove> = Vec::new();
        for (c, col) in cols.iter().enumerate() {
            let arm = col["arm"].as_u64().context("arm")? as usize;
            let act: JsonAction = serde_json::from_value(arms[arm]["act"].clone())?;
            let act = JsonAction::of(act.action()?);
            let (mut sum, mut half) = (0f64, [0f64; 2]);
            for w in 0..worlds {
                let v = at(base + 4 * (w * cols.len() + c));
                sum += v;
                half[w % 2] += v;
            }
            let (even, odd) = (worlds.div_ceil(2).max(1) as f64, (worlds / 2).max(1) as f64);
            moves.push(LabelledMove { action: act, q: sum / worlds.max(1) as f64, halves: Some([half[0] / even, half[1] / odd]) });
        }
        let ints = |k: &str| -> Result<Vec<u8>> { Ok(serde_json::from_value(row[k].clone())?) };
        let scores: [i32; 2] = serde_json::from_value(row["scores"].clone())?;
        let rec = ListRecord {
            group: format!("game{}", row["game"]),
            ply: row["ply"].as_u64().unwrap_or(0) as usize,
            bag: row["bag"].as_u64().context("bag")? as usize,
            board: board_from_cgp(row["cgp"].as_str().context("cgp")?)?.to_vec(),
            rack: ints("rack")?,
            unseen: ints("unseen")?,
            opp: row["opponent_rack_size"].as_u64().context("opponent_rack_size")? as usize,
            scores,
            chosen: None,
            moves,
            source: format!("wide-labels {} {} {}", row["panel"], row["id"], row["model_sha256"]),
            split: row["split"].as_str().unwrap_or("").to_string(),
        };
        serde_json::to_writer(&mut file, &rec)?;
        file.write_all(b"\n")?;
        written += 1;
    }
    file.flush()?;
    eprintln!("wrote {written} lists to {out} ({native} from the native stand-in, not labels)");
    Ok(())
}

/// One graded list: the static field in static order with features.
struct List {
    group: u64,
    band: usize,
    x: Vec<[f32; FEATURES]>,
    /// Index of the chosen move in static order, None when outside the field.
    chosen: Option<usize>,
    /// Searched value per static candidate (NaN when unlabelled), and the
    /// best searched value over every labelled move, inside the field or not.
    q: Option<(Vec<f64>, f64)>,
    /// Half-world means per field row (NaN when unlabelled) and for labelled
    /// moves outside the field.
    halves: Option<(Vec<[f64; 2]>, Vec<[f64; 2]>)>,
    test: bool,
}

fn fnv(s: &str) -> u64 {
    s.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3))
}

fn build(lex: &Kwg, klv: &Klv, singles: &[f32; 27], r: &ListRecord, width: usize) -> Result<List> {
    let view = r.view()?;
    let field = player::shortlist(lex, klv, &view, width);
    let pos = Position::new(singles, &view.board, &view.rack, &view.unseen, view.opponent_rack_size, view.scores);
    ensure!(pos.bag == r.bag, "bag disagrees with unseen and opponent rack");
    let x = field
        .iter()
        .enumerate()
        .map(|(rank, c)| pos.features(c.action, c.score, c.prior - c.score as f32, rank))
        .collect();
    let chosen = match &r.chosen {
        Some(a) => {
            let a = a.action()?;
            field.iter().position(|c| c.action == a)
        }
        None => None,
    };
    let q = if r.moves.is_empty() {
        None
    } else {
        let labelled: Vec<(Action, f64)> =
            r.moves.iter().map(|m| Ok((m.action.action()?, m.q))).collect::<Result<_>>()?;
        let best = labelled.iter().map(|m| m.1).fold(f64::NEG_INFINITY, f64::max);
        let values: Vec<f64> = field
            .iter()
            .map(|c| labelled.iter().find(|m| m.0 == c.action).map_or(f64::NAN, |m| m.1))
            .collect();
        Some((values, best))
    };
    // With searched values and no recorded choice, recall is of the field's
    // best mean over every world.
    let chosen = chosen.or_else(|| {
        let (v, _) = q.as_ref()?;
        (0..v.len()).filter(|&i| v[i].is_finite()).max_by(|&a, &b| v[a].total_cmp(&v[b]))
    });
    let halves = (!r.moves.is_empty() && r.moves.iter().all(|m| m.halves.is_some())).then(|| {
        let find = |a: Action| r.moves.iter().find(|m| m.action.action().ok() == Some(a));
        let inside = field.iter().map(|c| find(c.action).map_or([f64::NAN; 2], |m| m.halves.unwrap())).collect();
        let outside = r
            .moves
            .iter()
            .filter(|m| m.action.action().is_ok_and(|a| field.iter().all(|c| c.action != a)))
            .map(|m| m.halves.unwrap())
            .collect();
        (inside, outside)
    });
    Ok(List { group: fnv(&r.group), band: preranker::band(r.bag), x, chosen, q, halves, test: r.split == "test" })
}

fn dot(w: &[f32; FEATURES], x: &[f32; FEATURES]) -> f32 {
    w.iter().zip(x).map(|(a, b)| a * b).sum()
}

/// Listwise target: one-hot on the chosen move, or softmax of searched values.
fn target(l: &List, tau: f64) -> Option<Vec<f64>> {
    if let Some((q, _)) = &l.q {
        let top = q.iter().copied().filter(|v| v.is_finite()).fold(f64::NEG_INFINITY, f64::max);
        if !top.is_finite() {
            return None;
        }
        let e: Vec<f64> = q.iter().map(|&v| if v.is_finite() { ((v - top) / tau).exp() } else { 0. }).collect();
        let z: f64 = e.iter().sum();
        return Some(e.into_iter().map(|v| v / z).collect());
    }
    let c = l.chosen?;
    let mut t = vec![0.; l.x.len()];
    t[c] = 1.;
    Some(t)
}

struct Adam {
    m: Vec<f64>,
    v: Vec<f64>,
    t: i32,
}
impl Adam {
    fn new(n: usize) -> Self {
        Self { m: vec![0.; n], v: vec![0.; n], t: 0 }
    }
    fn step(&mut self, w: &mut [f64], g: &[f64], lr: f64) {
        self.t += 1;
        let (b1, b2) = (0.9f64, 0.999f64);
        for i in 0..w.len() {
            self.m[i] = b1 * self.m[i] + (1. - b1) * g[i];
            self.v[i] = b2 * self.v[i] + (1. - b2) * g[i] * g[i];
            let mh = self.m[i] / (1. - b1.powi(self.t));
            let vh = self.v[i] / (1. - b2.powi(self.t));
            w[i] -= lr * mh / (vh.sqrt() + 1e-8);
        }
    }
}

fn softmax(s: &[f64]) -> Vec<f64> {
    let top = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = s.iter().map(|v| (v - top).exp()).collect();
    let z: f64 = e.iter().sum();
    e.into_iter().map(|v| v / z).collect()
}

fn fit_linear(lists: &[&List], tau: f64, l2: f64, iters: usize) -> [f32; FEATURES] {
    let data: Vec<(&List, Vec<f64>)> = lists.iter().filter_map(|l| Some((*l, target(l, tau)?))).collect();
    let mut w = vec![0f64; FEATURES];
    // Start from static order: a strong prior on rank.
    w[2] = -1.0;
    let mut adam = Adam::new(FEATURES);
    let n = data.len().max(1) as f64;
    for it in 0..iters {
        let g = data
            .par_iter()
            .map(|(l, t)| {
                let s: Vec<f64> = l.x.iter().map(|x| x.iter().zip(&w).map(|(a, b)| f64::from(*a) * b).sum()).collect();
                let p = softmax(&s);
                let mut g = vec![0f64; FEATURES];
                for (i, x) in l.x.iter().enumerate() {
                    let d = p[i] - t[i];
                    if d != 0. {
                        for f in 0..FEATURES {
                            g[f] += d * f64::from(x[f]);
                        }
                    }
                }
                g
            })
            .reduce(|| vec![0f64; FEATURES], |mut a, b| {
                a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                a
            });
        let g: Vec<f64> = g.iter().zip(&w).map(|(g, w)| g / n + l2 * w).collect();
        let lr = if it < iters / 2 { 0.03 } else { 0.01 };
        adam.step(&mut w, &g, lr);
    }
    std::array::from_fn(|f| w[f] as f32)
}

/// One hidden tanh layer plus the linear skip, started from the linear fit.
fn fit_mlp(lists: &[&List], tau: f64, l2: f64, iters: usize, hidden: usize, linear: [f32; FEATURES], seed: u64) -> Mlp {
    let data: Vec<(&List, Vec<f64>)> = lists.iter().filter_map(|l| Some((*l, target(l, tau)?))).collect();
    let nw = hidden * FEATURES + hidden + hidden + FEATURES;
    let mut w = vec![0f64; nw];
    let mut rng = player::Rng::new(seed);
    for v in w[..hidden * FEATURES].iter_mut() {
        *v = (rng.below(2001) as f64 / 1000. - 1.) * 0.1;
    }
    let skip0 = hidden * FEATURES + 2 * hidden;
    for f in 0..FEATURES {
        w[skip0 + f] = f64::from(linear[f]);
    }
    let unpack = |w: &[f64]| -> Mlp {
        Mlp {
            w1: w[..hidden * FEATURES].iter().map(|&v| v as f32).collect(),
            b1: w[hidden * FEATURES..hidden * FEATURES + hidden].iter().map(|&v| v as f32).collect(),
            w2: w[hidden * FEATURES + hidden..skip0].iter().map(|&v| v as f32).collect(),
            skip: std::array::from_fn(|f| w[skip0 + f] as f32),
        }
    };
    let mut adam = Adam::new(nw);
    let n = data.len().max(1) as f64;
    for it in 0..iters {
        let g = data
            .par_iter()
            .map(|(l, t)| {
                let mut g = vec![0f64; nw];
                let mut acts = Vec::with_capacity(l.x.len());
                let s: Vec<f64> = l
                    .x
                    .iter()
                    .map(|x| {
                        let mut out: f64 = (0..FEATURES).map(|f| w[skip0 + f] * f64::from(x[f])).sum();
                        let mut a = vec![0f64; hidden];
                        for h in 0..hidden {
                            let pre: f64 = w[hidden * FEATURES + h]
                                + (0..FEATURES).map(|f| w[h * FEATURES + f] * f64::from(x[f])).sum::<f64>();
                            a[h] = pre.tanh();
                            out += w[hidden * FEATURES + hidden + h] * a[h];
                        }
                        acts.push(a);
                        out
                    })
                    .collect();
                let p = softmax(&s);
                for (i, x) in l.x.iter().enumerate() {
                    let d = p[i] - t[i];
                    if d.abs() < 1e-12 {
                        continue;
                    }
                    for f in 0..FEATURES {
                        g[skip0 + f] += d * f64::from(x[f]);
                    }
                    for h in 0..hidden {
                        let a = acts[i][h];
                        g[hidden * FEATURES + hidden + h] += d * a;
                        let back = d * w[hidden * FEATURES + hidden + h] * (1. - a * a);
                        g[hidden * FEATURES + h] += back;
                        for f in 0..FEATURES {
                            g[h * FEATURES + f] += back * f64::from(x[f]);
                        }
                    }
                }
                g
            })
            .reduce(|| vec![0f64; nw], |mut a, b| {
                a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                a
            });
        let g: Vec<f64> = g.iter().zip(&w).map(|(g, w)| g / n + l2 * w).collect();
        let lr = if it < iters / 2 { 0.01 } else { 0.003 };
        adam.step(&mut w, &g, lr);
    }
    unpack(&w)
}

const KS: [usize; 8] = [1, 2, 4, 8, 12, 16, 24, 32];

/// Per-list outcome under one ordering.
#[derive(Clone)]
struct Graded {
    group: u64,
    band: usize,
    /// Rank of the chosen move under this ordering, None when outside the field.
    rank: Option<usize>,
    /// Searched-value loss of restricting to the top K, by K.
    qloss: Option<[f64; KS.len()]>,
    /// The same loss with selection on one half of the worlds and valuation
    /// on the other, both ways, so the maximum's noise does not inflate it.
    qsplit: Option<[f64; KS.len()]>,
}

fn grade(l: &List, scores: &[f32]) -> Graded {
    let mut order: Vec<usize> = (0..l.x.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let rank = l.chosen.map(|c| order.iter().position(|&i| i == c).unwrap());
    let qloss = l.q.as_ref().map(|(q, best)| {
        std::array::from_fn(|k| {
            let top = order[..KS[k].min(order.len())]
                .iter()
                .map(|&i| q[i])
                .filter(|v| v.is_finite())
                .fold(f64::NEG_INFINITY, f64::max);
            if top.is_finite() { best - top } else { f64::NAN }
        })
    });
    let qsplit = l.halves.as_ref().map(|(inside, outside)| {
        std::array::from_fn(|k| {
            let mut total = 0.;
            for h in 0..2 {
                let pick = |rows: &mut dyn Iterator<Item = [f64; 2]>| {
                    rows.filter(|v| v[h].is_finite()).max_by(|a, b| a[h].total_cmp(&b[h]))
                };
                let all = pick(&mut inside.iter().copied().chain(outside.iter().copied()));
                let top = pick(&mut order[..KS[k].min(order.len())].iter().map(|&i| inside[i]));
                match (all, top) {
                    (Some(a), Some(t)) => total += a[1 - h] - t[1 - h],
                    _ => return f64::NAN,
                }
            }
            total / 2.
        })
    });
    Graded { group: l.group, band: l.band, rank, qloss, qsplit }
}

/// Mean and group-clustered SE of a per-list quantity.
fn clustered(values: &[(u64, f64)]) -> (f64, f64, usize) {
    let n = values.len();
    if n == 0 {
        return (f64::NAN, f64::NAN, 0);
    }
    let mean = values.iter().map(|v| v.1).sum::<f64>() / n as f64;
    let mut sums = std::collections::HashMap::<u64, f64>::new();
    for &(g, v) in values {
        *sums.entry(g).or_default() += v - mean;
    }
    let groups = sums.len() as f64;
    let var = sums.values().map(|s| s * s).sum::<f64>() * groups / (groups - 1.).max(1.);
    (mean, var.sqrt() / n as f64, n)
}

fn summary(base: &[Graded], model: &[Graded], label: &str) -> serde_json::Value {
    let mut bands = Vec::new();
    for b in 0..=BANDS {
        let pick = |g: &Graded| b == BANDS || g.band == b;
        let pairs: Vec<(&Graded, &Graded)> = base.iter().zip(model).filter(|(g, _)| pick(g)).collect();
        if pairs.is_empty() {
            continue;
        }
        let mut ks = Vec::new();
        for (ki, &k) in KS.iter().enumerate() {
            let miss = |g: &Graded| f64::from(g.rank.is_none_or(|r| r >= k));
            let with_label = &pairs;
            let s: Vec<(u64, f64)> = with_label.iter().map(|(g, _)| (g.group, miss(g))).collect();
            let m: Vec<(u64, f64)> = with_label.iter().map(|(g, h)| (g.group, miss(h))).collect();
            let d: Vec<(u64, f64)> = with_label.iter().map(|(g, h)| (g.group, miss(g) - miss(h))).collect();
            let (sm, ss, n) = clustered(&s);
            let (mm, ms, _) = clustered(&m);
            let (dm, ds, _) = clustered(&d);
            let mut row = json!({"k": k, "n": n,
                "static_miss_pct": 100. * sm, "static_se": 100. * ss,
                "model_miss_pct": 100. * mm, "model_se": 100. * ms,
                "lift_points": 100. * dm, "lift_se": 100. * ds});
            let qs: Vec<(u64, f64, f64)> = pairs
                .iter()
                .filter_map(|(g, h)| {
                    let (a, b) = (g.qloss?[ki], h.qloss?[ki]);
                    (a.is_finite() && b.is_finite()).then_some((g.group, a, b))
                })
                .collect();
            let split: Vec<(u64, f64, f64)> = pairs
                .iter()
                .filter_map(|(g, h)| {
                    let (a, b) = (g.qsplit?[ki], h.qsplit?[ki]);
                    (a.is_finite() && b.is_finite()).then_some((g.group, a, b))
                })
                .collect();
            if !split.is_empty() {
                let (qa, qas, _) = clustered(&split.iter().map(|v| (v.0, v.1)).collect::<Vec<_>>());
                let (qb, qbs, _) = clustered(&split.iter().map(|v| (v.0, v.2)).collect::<Vec<_>>());
                let (qd, qds, _) = clustered(&split.iter().map(|v| (v.0, v.1 - v.2)).collect::<Vec<_>>());
                row["static_qsplit"] = json!(qa);
                row["static_qsplit_se"] = json!(qas);
                row["model_qsplit"] = json!(qb);
                row["model_qsplit_se"] = json!(qbs);
                row["qsplit_lift"] = json!(qd);
                row["qsplit_lift_se"] = json!(qds);
            }
            if !qs.is_empty() {
                let (qa, qas, qn) = clustered(&qs.iter().map(|v| (v.0, v.1)).collect::<Vec<_>>());
                let (qb, qbs, _) = clustered(&qs.iter().map(|v| (v.0, v.2)).collect::<Vec<_>>());
                let (qd, qds, _) = clustered(&qs.iter().map(|v| (v.0, v.1 - v.2)).collect::<Vec<_>>());
                row["q_n"] = json!(qn);
                row["static_qloss"] = json!(qa);
                row["static_qloss_se"] = json!(qas);
                row["model_qloss"] = json!(qb);
                row["model_qloss_se"] = json!(qbs);
                row["qloss_lift"] = json!(qd);
                row["qloss_lift_se"] = json!(qds);
            }
            ks.push(row);
        }
        bands.push(json!({"band": if b == BANDS { "all" } else { BAND_NAMES[b] }, "lists": pairs.len(),
            "outside_field": pairs.iter().filter(|(g, _)| g.rank.is_none() && g.qloss.is_none()).count(), "k": ks}));
    }
    json!({"model": label, "bands": bands})
}

fn print_summary(s: &serde_json::Value) {
    println!("== {} ==", s["model"].as_str().unwrap_or(""));
    for b in s["bands"].as_array().unwrap() {
        println!("band {:>5} lists {:>5} outside {:>3}", b["band"].as_str().unwrap(), b["lists"], b["outside_field"]);
        for k in b["k"].as_array().unwrap() {
            let f = |key: &str| k[key].as_f64().unwrap_or(f64::NAN);
            print!("  K={:>2} static miss {:>5.1}%  model miss {:>5.1}%  lift {:+5.1} ± {:.1} pts",
                k["k"], f("static_miss_pct"), f("model_miss_pct"), f("lift_points"), f("lift_se"));
            if k.get("q_n").is_some() {
                print!("  | qloss static {:.4} model {:.4} lift {:+.4} ± {:.4}",
                    f("static_qloss"), f("model_qloss"), f("qloss_lift"), f("qloss_lift_se"));
            }
            if k.get("static_qsplit").is_some() {
                print!("  | split-half qloss static {:.4} model {:.4} lift {:+.4} ± {:.4}",
                    f("static_qsplit"), f("model_qsplit"), f("qsplit_lift"), f("qsplit_lift_se"));
            }
            println!();
        }
    }
}

fn model_json(m: &Model) -> serde_json::Value {
    match m {
        Model::Linear(w) => json!({"kind": "linear", "features": NAMES.to_vec(), "bands": w.iter().map(|b| b.to_vec()).collect::<Vec<_>>()}),
        Model::Mlp(nets) => json!({"kind": "mlp", "features": NAMES.to_vec(), "bands": nets.iter().map(|n| json!({
            "w1": n.w1, "b1": n.b1, "w2": n.w2, "skip": n.skip.to_vec()})).collect::<Vec<_>>()}),
    }
}

/// `preranker-fit <kwg> <klv> <out-dir> <width> <lists.jsonl>...`
/// Optional env: CRAB_PRERANK_TAU (searched-value temperature, default 0.01),
/// CRAB_PRERANK_L2 (default 1e-3), CRAB_PRERANK_ITERS (default 600),
/// CRAB_PRERANK_HIDDEN (0 disables the MLP; default 16), CRAB_PRERANK_FOLDS (5).
pub(super) fn fit(graph: &str, leaves: &str, out_dir: &str, width: usize, paths: &[String]) -> Result<()> {
    let env = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (tau, l2, iters) = (env("CRAB_PRERANK_TAU", 0.01), env("CRAB_PRERANK_L2", 1e-3), env("CRAB_PRERANK_ITERS", 600.) as usize);
    let hidden = env("CRAB_PRERANK_HIDDEN", 16.) as usize;
    let folds = env("CRAB_PRERANK_FOLDS", 5.) as u64;
    fs::create_dir_all(out_dir)?;
    let lex = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let klv_bytes = fs::read(leaves)?;
    let klv = Klv::from_bytes(&klv_bytes).map_err(anyhow::Error::msg)?;
    let singles = preranker::single_tile_values(&klv);
    let mut records = Vec::new();
    for p in paths {
        for line in fs::read_to_string(p)?.lines().filter(|l| !l.trim().is_empty()) {
            records.push(serde_json::from_str::<ListRecord>(line)?);
        }
    }
    let started = Instant::now();
    let lists: Vec<List> = records.par_iter().map(|r| build(&lex, &klv, &singles, r, width)).collect::<Result<_>>()?;
    eprintln!("built {} lists at width {width} in {:.1}s", lists.len(), started.elapsed().as_secs_f64());

    // Grouped K-fold: every list's held-out score comes from a fit that never saw its game.
    let mut cv_linear: Vec<Vec<f32>> = vec![Vec::new(); lists.len()];
    let mut cv_mlp: Vec<Vec<f32>> = vec![Vec::new(); lists.len()];
    // With CRAB_PRERANK_SPLIT=1, fit on rows outside the label source's test
    // split and grade only its test rows (one "fold").
    let by_split = env("CRAB_PRERANK_SPLIT", 0.) > 0.;
    let held = |l: &List, fold: u64| if by_split { l.test } else { l.group % folds == fold };
    for fold in 0..if by_split { 1 } else { folds } {
        for b in 0..BANDS {
            let train: Vec<&List> = lists.iter().filter(|l| l.band == b && !held(l, fold)).collect();
            if train.len() < 50 {
                continue;
            }
            let w = fit_linear(&train, tau, l2, iters);
            let mlp = (hidden > 0).then(|| fit_mlp(&train, tau, l2, iters, hidden, w, 7 + fold));
            for (i, l) in lists.iter().enumerate() {
                if l.band == b && held(l, fold) {
                    cv_linear[i] = l.x.iter().map(|x| dot(&w, x)).collect();
                    if let Some(m) = &mlp {
                        cv_mlp[i] = l.x.iter().map(|x| m.eval(x)).collect();
                    }
                }
            }
        }
        eprintln!("fold {fold} done at {:.1}s", started.elapsed().as_secs_f64());
    }
    let keep: Vec<usize> = (0..lists.len()).filter(|&i| !cv_linear[i].is_empty()).collect();
    let base: Vec<Graded> = keep.iter().map(|&i| {
        let l = &lists[i];
        let s: Vec<f32> = (0..l.x.len()).map(|r| -(r as f32)).collect();
        grade(l, &s)
    }).collect();
    let lin: Vec<Graded> = keep.iter().map(|&i| grade(&lists[i], &cv_linear[i])).collect();
    let mut report = vec![summary(&base, &lin, "linear (held-out folds)")];
    if hidden > 0 {
        let mlp: Vec<Graded> = keep.iter().map(|&i| grade(&lists[i], &cv_mlp[i])).collect();
        report.push(summary(&base, &mlp, &format!("mlp h{hidden} (held-out folds)")));
        report.push(summary(&lin, &mlp, "mlp vs linear (held-out folds)"));
    }
    for s in &report {
        print_summary(s);
    }

    // Final fits on every list.
    let mut linear = [[0f32; FEATURES]; BANDS];
    let mut nets = Vec::new();
    for b in 0..BANDS {
        let train: Vec<&List> = lists.iter().filter(|l| l.band == b).collect();
        if train.len() >= 50 {
            linear[b] = fit_linear(&train, tau, l2, iters);
        } else {
            linear[b][2] = -1.;
        }
        if hidden > 0 {
            nets.push(if train.len() >= 50 {
                fit_mlp(&train, tau, l2, iters, hidden, linear[b], 99)
            } else {
                Mlp { w1: vec![0.; hidden * FEATURES], b1: vec![0.; hidden], w2: vec![0.; hidden], skip: linear[b] }
            });
        }
    }

    // Latency: position setup plus features and score for every field row,
    // one thread, beside the static field generation it would follow.
    let linear_model = Model::Linear(linear);
    let (mut rank_time, mut gen_time) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
    let (mut rows, mut sink) = (0usize, 0f32);
    let positions = records.len().min(2000);
    for r in records.iter().take(positions) {
        let view = r.view()?;
        let t0 = Instant::now();
        let field = player::shortlist(&lex, &klv, &view, width);
        let t1 = Instant::now();
        let pos = Position::new(&singles, &view.board, &view.rack, &view.unseen, view.opponent_rack_size, view.scores);
        for (rank, c) in field.iter().enumerate() {
            sink += linear_model.score(pos.band(), &pos.features(c.action, c.score, c.prior - c.score as f32, rank));
        }
        rank_time += t1.elapsed();
        gen_time += t1 - t0;
        rows += field.len();
    }
    // A reply node: the static top 4 against the static top 16 reordered.
    let (mut k4, mut k16) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
    for r in records.iter().take(positions) {
        let view = r.view()?;
        let t0 = Instant::now();
        sink += player::shortlist(&lex, &klv, &view, 4).len() as f32;
        let t1 = Instant::now();
        let wide = player::shortlist(&lex, &klv, &view, 16);
        let pos = Position::new(&singles, &view.board, &view.rack, &view.unseen, view.opponent_rack_size, view.scores);
        let ranked = crab_core::preranker::Preranker { model: linear_model.clone(), singles }.rerank(&pos, wide, |c| (c.action, c.score, c.prior));
        sink += ranked.len() as f32;
        k16 += t1.elapsed();
        k4 += t1 - t0;
    }
    let latency = json!({
        "reply_node_static_top4_us": k4.as_secs_f64() * 1e6 / positions.max(1) as f64,
        "reply_node_top16_reranked_us": k16.as_secs_f64() * 1e6 / positions.max(1) as f64,
        "positions": positions,
        "rows": rows,
        "static_field_us_per_position": gen_time.as_secs_f64() * 1e6 / positions.max(1) as f64,
        "prerank_us_per_position": rank_time.as_secs_f64() * 1e6 / positions.max(1) as f64,
        "prerank_ns_per_move_linear": rank_time.as_nanos() as f64 / rows.max(1) as f64,
        "sink": sink,
    });
    println!("latency: {latency}");

    let out = json!({
        "width": width, "tau": tau, "l2": l2, "iters": iters, "hidden": hidden, "folds": folds,
        "lists": lists.len(), "inputs": paths, "klv_sha256": hash(&klv_bytes),
        "cv": report, "latency": latency,
        "linear": model_json(&linear_model),
        "mlp": if hidden > 0 { model_json(&Model::Mlp(nets)) } else { json!(null) },
    });
    fs::write(format!("{out_dir}/report.json"), serde_json::to_string_pretty(&out)?)?;
    fs::write(format!("{out_dir}/linear.json"), serde_json::to_string_pretty(&out["linear"])?)?;
    if hidden > 0 {
        fs::write(format!("{out_dir}/mlp.json"), serde_json::to_string_pretty(&out["mlp"])?)?;
    }
    Ok(())
}
