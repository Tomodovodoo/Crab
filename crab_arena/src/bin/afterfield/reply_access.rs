//! Enumerate the exact NWL23 replies available on each originally settled
//! physical rack. Both nominees see the same rack and signed terminal draw.
use super::*;
use crab_core::{
    Rack,
    movegen::{Prepared, nonplacements},
};

struct ReplyProfile {
    best: [f32; 4],
    max_score: i32,
    placements: usize,
    bingos: usize,
    bingo_equity: f32,
    other_equity: f32,
}

impl ReplyProfile {
    fn new() -> Self {
        Self {
            best: [f32::NEG_INFINITY; 4],
            max_score: 0,
            placements: 0,
            bingos: 0,
            bingo_equity: f32::NEG_INFINITY,
            other_equity: f32::NEG_INFINITY,
        }
    }

    fn add(&mut self, action: Action, score: i32, equity: f32) {
        self.max_score = self.max_score.max(score);
        let bingo = matches!(action, Action::Place(slots) if slots[6] != 0);
        self.placements += usize::from(matches!(action, Action::Place(_)));
        self.bingos += usize::from(bingo);
        if bingo {
            self.bingo_equity = self.bingo_equity.max(equity);
        } else {
            self.other_equity = self.other_equity.max(equity);
        }
        if equity > self.best[3] {
            let at = self.best.partition_point(|v| *v >= equity);
            self.best.copy_within(at..3, at + 1);
            self.best[at] = equity;
        }
    }

    fn features(&self) -> [f32; 6] {
        let n = self.best.iter().take_while(|v| v.is_finite()).count();
        let top_mean = self.best[..n].iter().sum::<f32>() / n as f32;
        [
            self.best[0],
            self.max_score as f32,
            (self.placements as f32).ln_1p(),
            (self.bingos as f32).ln_1p(),
            (self.bingo_equity - self.other_equity).max(0.),
            self.best[0] - top_mean,
        ]
    }
}

fn profile(board: &Prepared<'_>, rack: Rack, bag: usize, klv: &Klv) -> ReplyProfile {
    let mut result = ReplyProfile::new();
    for lane in 0..30 {
        board.walk_lane(lane, rack, |action, score, kept| {
            result.add(action, score, score as f32 + klv.leave_value(&kept));
        });
    }
    nonplacements(rack, bag, |action| {
        let used = action.consumed();
        let kept = std::array::from_fn(|j| rack[j] - used[j]);
        result.add(action, 0, klv.leave_value(&kept));
    });
    result
}

pub(crate) fn run(
    k: &Path,
    l: &Path,
    reg: &Path,
    picks: &Path,
    settled: &Path,
    out: &Path,
) -> Result<()> {
    let records = registered_trials(k, l, reg)?;
    let legal_sha = factual::digest(k)?;
    ensure!(legal_sha == factual::GRAPH && records.len() == 512);
    let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let picks_sha = factual::digest(picks)?;
    let ends_sha = factual::digest(settled)?;
    let parts = grades::Parts::new(
        out,
        &format!(
            "{} {picks_sha} {ends_sha} {} {}",
            factual::digest(reg)?,
            factual::digest(l)?,
            factual::digest(&std::env::current_exe()?)?
        ),
    )?;
    let picks = fs::read_to_string(picks)?;
    let ends = fs::read_to_string(settled)?;
    ensure!(picks.lines().count() == records.len() && ends.lines().count() == records.len());
    let mut seeds = vec![];
    for (index, ((root, p), g)) in records
        .iter()
        .zip(picks.lines())
        .zip(ends.lines())
        .enumerate()
    {
        seeds.push(root.seed);
        if parts.done(index) {
            continue;
        }
        if parts.paused() {
            return Ok(());
        }
        let p: Pick = serde_json::from_str(p)?;
        let g: serde_json::Value = serde_json::from_str(g)?;
        ensure!(
            p.seed == root.seed
                && p.identity == root.input.identity()
                && g["seed"] == p.seed
                && g["identity"] == json!(p.identity)
                && g["picks_sha256"] == picks_sha
        );
        let mut world_features = vec![];
        if p.moves[0] != p.moves[1] {
            let spreads: Vec<[i32; 2]> = serde_json::from_value(g["spreads"].clone())?;
            ensure!(spreads.len() == 128);
            let v = root.input.view();
            let legal = generate(&lex, &v.board, &[v.rack], root.input.bag as usize);
            let candidates: Result<Vec<_>> = p
                .moves
                .iter()
                .zip(p.scores)
                .map(|(key, score)| {
                    let m = legal
                        .iter()
                        .find(|m| Key::from(m.action) == *key && m.score == score)
                        .context("registered nominee absent")?;
                    Ok(Candidate {
                        action: m.action,
                        score,
                        prior: 0.,
                        mean: 0.,
                        samples: 0,
                    })
                })
                .collect();
            let candidates = candidates?;
            let deals = Deals::new(&lex, &v);
            let mut rng = StdRng::from_seed(
                Sha256::digest([b"afterfield-fresh/grade".as_slice(), &p.identity].concat()).into(),
            );
            let draws = (0..128).map(|_| rng.next_u64()).collect::<Vec<_>>();
            let first = deals.sample(draws[0]);
            let parent = deals.fork(&first);
            let children = candidates
                .iter()
                .map(|c| {
                    parent
                        .play(c)
                        .reply_view()
                        .context("unexpected terminal nominee")
                })
                .collect::<Result<Vec<_>>>()?;
            let boards = children
                .iter()
                .map(|v| Prepared::new(&lex, &v.board))
                .collect::<Vec<_>>();
            let bags = children
                .iter()
                .map(|v| {
                    v.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - v.opponent_rack_size
                })
                .collect::<Vec<_>>();
            for (ordinal, &draw) in draws.iter().enumerate() {
                let deal = deals.sample(draw);
                let pair = std::array::from_fn::<_, 2, _>(|j| {
                    profile(&boards[j], deal.responder, bags[j], &klv).features()
                });
                if ordinal == 0 {
                    for j in 0..2 {
                        let scalar = generate(&lex, &children[j].board, &[deal.responder], bags[j]);
                        let equity = root_field::root_equity(&klv, &deal.responder, &scalar);
                        let greatest = equity.into_iter().fold(f32::NEG_INFINITY, f32::max);
                        ensure!(
                            (greatest - pair[j][0]).abs() < 1e-4,
                            "full-field equity mismatch"
                        );
                        let bingos = scalar
                            .iter()
                            .filter(|m| matches!(m.action,Action::Place(q) if q[6]!=0))
                            .count();
                        ensure!(((bingos as f32).ln_1p() - pair[j][3]).abs() < 1e-5);
                    }
                }
                world_features.push((draw, pair, spreads[ordinal]));
            }
        }
        parts.save(
            index,
            &json!({"seed":p.seed,"identity":p.identity,"bag":p.bag,
            "moves":p.moves,"picks":picks_sha,"settlements":ends_sha,"worlds":world_features}),
        )?;
    }
    parts.publish(&seeds)
}
