use super::{Action, Kwg, Match, game_with_observer, hash};
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    movegen::{self, Action as Move},
    player::{
        Candidate, View, endgame,
        searched_settlement::{Deals, Fork},
        shortlist,
    },
};
use serde_json::json;
use std::{
    fs,
    time::{Duration, Instant},
};

// A nonpass reply draws the last tile. Exact WDL is then public. An incomplete
// search keeps both bounds; the root player never sees a hidden rack in play.
fn empty_wdl(lex: &Kwg, fork: Fork, root_on_turn: bool, nodes: u64) -> Result<Option<i32>> {
    if let Some(spread) = fork.terminal_spread() {
        return Ok(Some(spread.signum()));
    }
    let view = fork.reply_view().unwrap();
    ensure!(view.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() == view.opponent_rack_size);
    let until = Instant::now() + Duration::from_secs(60);
    let proof = endgame::solve_match_capped(lex, &view, until, nodes);
    ensure!(Instant::now() < until, "wall guard invalidated WDL solve");
    Ok(proof
        .outcome
        .map(|v| if root_on_turn { v } else { v.reverse() } as i32))
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [graph, leaves, path, leg, ply, width, nodes, selected @ ..] = args else {
        anyhow::bail!("pass-bound KWG KLV PAIR LEG PLY REPLY_WIDTH NODES [PLACEMENT ...]");
    };
    let width: usize = width.parse()?;
    let nodes: u64 = nodes.parse()?;
    let leg: usize = leg.parse()?;
    let ply: usize = ply.parse()?;
    let graph = fs::read(graph)?;
    let leaves = fs::read(leaves)?;
    let raw = fs::read(path)?;
    let pair: Match = serde_json::from_slice(&raw)?;
    ensure!(hash(&graph) == pair.kwg_sha256 && width > 0 && nodes > 0);
    let lex = Kwg::from_bytes(&graph).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&leaves).map_err(anyhow::Error::msg)?;
    let game = pair.games.get(leg).context("missing leg")?;
    ensure!(game.turns.get(ply).is_some_and(|t| t.bag_count == 1));
    let mut turn = 0;
    let mut report = None;
    game_with_observer(&pair, leg, &lex, None, Some(game), |obs, played, _| {
        turn += 1;
        if turn - 1 != ply {
            return Ok(());
        }
        ensure!(matches!(played, Action::Pass));
        let view = View::of(obs);
        ensure!(view.scoreless < 5);
        let pass = Candidate {
            action: Move::Pass,
            score: 0,
            prior: 0.,
            samples: 0,
            mean: 0.,
        };
        let wanted = selected
            .iter()
            .map(|row| super::action(row, &obs.public.board, false))
            .collect::<Result<Vec<_>>>()?;
        let placements: Vec<_> = movegen::generate(&lex, &view.board, &[view.rack], 1)
            .into_iter()
            .filter(|m| matches!(m.action, Move::Place(_)))
            .filter(|m| {
                wanted.is_empty()
                    || Action::try_from(m.action).is_ok_and(|a| wanted.contains(&(a, m.score)))
            })
            .map(|m| Candidate {
                action: m.action,
                score: m.score,
                ..pass.clone()
            })
            .collect();
        ensure!(
            wanted.is_empty() || wanted.len() == placements.len(),
            "unknown or repeated placement"
        );
        let labels: Vec<_> = placements
            .iter()
            .map(|c| super::crab::render_row(c.action, c.score, ""))
            .collect();
        let deals = Deals::new(&lex, &view);
        let mut draws = vec![];
        for (tile, &mass) in view.unseen.iter().enumerate().filter(|&(_, n)| *n > 0) {
            let deal = deals.final_order(&[tile as u8]).context("bad last tile")?;
            let root = deals.fork(&deal);
            let direct = placements
                .iter()
                .map(|c| empty_wdl(&lex, root.play(c), false, nodes))
                .collect::<Result<Vec<_>>>()?;
            let passed = root.play(&pass);
            let public = passed.reply_view().context("pass ended game")?;
            let mut responses = vec![];
            let mut upper = 1;
            for reply in shortlist(&lex, &klv, &public, width) {
                if !matches!(reply.action, Move::Place(_)) {
                    continue;
                }
                let result = empty_wdl(&lex, passed.play(&reply), true, nodes)?;
                if let Some(v) = result {
                    upper = upper.min(v);
                }
                responses.push(json!({"row":super::crab::render_row(reply.action,reply.score,""), "root_wdl":result}));
                if upper == -1 {
                    break;
                }
            }
            draws.push(json!({"tile":tile,"mass":mass,"responder":deal.responder,"direct_wdl":direct,"pass_wdl_upper":upper,"replies":responses}));
        }
        report = Some(
            json!({"seed":pair.seed,"leg":leg,"ply":ply,"placements":labels,"full_field":wanted.is_empty(),"transcript":hash(&raw),
            "graph":pair.kwg_sha256,"klv":hash(&leaves),"width":width,"nodes_per_child":nodes,"draws":draws}),
        );
        Ok(())
    })?;
    println!("{}", report.context("missing played pass")?);
    Ok(())
}
