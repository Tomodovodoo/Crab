//! Evaluate the exact static reply teacher on the public development cohort
//! before fitting a surrogate. D2 and D6 share all physical deals.
use super::{Klv, Kwg, Res, data};
use crab_arena::factual;
use crab_core::player::{Candidate, match_expectation as me, searched_settlement::Deals};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};

pub(super) fn run(base: &Path, lex: &Kwg, klv: &Klv, out: &Path) -> Res<()> {
    let dir = base.join("strong-trajectory-v1");
    let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let bytes = fs::read(dir.join("dev.rows"))?;
    let part = &manifest["splits"]["dev"];
    if manifest["schema"] != "strong-trajectory-v1"
        || manifest["kwg"] != factual::GRAPH
        || manifest["width"] != factual::WIDTH
        || bytes.len() % factual::WIDTH != 0
        || part["sha256"] != data::hash(&bytes)
        || part["rows"] != bytes.len() / factual::WIDTH
    {
        return Err("development release mismatch".into());
    }
    fs::create_dir(out)?;
    let writer =
        |name: &str| fs::File::create_new(out.join(format!("{name}.jsonl"))).map(BufWriter::new);
    let mut files = [writer("d2")?, writer("d6")?];
    lex.word_map();
    for block in bytes.chunks_exact(factual::WIDTH) {
        let r = factual::decode(block.try_into()?)?;
        if r.seed % 10 != 8 || manifest["sources"][r.source as usize]["seed"] != r.seed {
            return Err("wrong physical deal".into());
        }
        let x = &r.input;
        if x.bag < 8 || (x.scoreless >= 5 && r.score == 0) {
            continue;
        }
        let view = x.view();
        let (board, kept) = x.after(r.played)?;
        let used = r.played.consumed().into_iter().map(usize::from).sum();
        let bag = usize::from(x.bag)
            - if matches!(r.played, crab_core::movegen::Action::Place(_)) {
                used
            } else {
                0
            };
        let margin = view.scores[0] + i32::from(r.score) - view.scores[1];
        let anchor = f64::from(margin) + f64::from(klv.leave_value(&kept));
        let native = me::value(anchor, bag, 1, false);
        let open = (0..225)
            .filter(|&q| {
                board[q] == 0
                    && (q >= 15 && board[q - 15] != 0
                        || q < 210 && board[q + 15] != 0
                        || q % 15 > 0 && board[q - 1] != 0
                        || q % 15 != 14 && board[q + 1] != 0)
            })
            .count();
        let deals = Deals::new(lex, &view);
        let candidate = Candidate {
            action: r.played,
            score: r.score.into(),
            prior: 0.,
            samples: 0,
            mean: 0.,
        };
        let mut state = 0.;
        let mut mp = [0.; 2];
        let mut spread = [0.; 2];
        for w in 0..32 {
            let deal = deals.sample(0xace2091 + 719 * w);
            state +=
                me::state_value(anchor, bag, 1, &deal.refilled_racks(kept, used), &board) / 32.;
            let fork = deals.fork(&deal).play(&candidate);
            for (i, replies) in [1, 5].into_iter().enumerate() {
                let (location, scale, _) = fork.cutoff_logistic(klv, replies);
                let p = if scale == 0. {
                    me::value(location, 0, 0, true)
                } else {
                    1. / (1. + (-location / scale).exp())
                };
                mp[i] += p / 32.;
                spread[i] += location / 32.;
            }
        }
        for i in 0..2 {
            writeln!(
                files[i],
                "{}",
                json!({"seed":r.seed,"leg":r.leg,"ply":r.ply,"mp":mp[i],
                "native_mp":native,"state_mp":state,"spread":spread[i],"settled":r.spread,
                "bag":bag,"margin":margin,"open":open})
            )?;
        }
    }
    for mut f in files {
        f.flush()?;
    }
    Ok(())
}
