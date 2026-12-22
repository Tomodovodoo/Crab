//! Inspect authenticated generation-1 sibling fields, optionally reprice a fixed prefix.
use anyhow::{Result, ensure};
use crab_arena::{
    factual,
    stream_siblings::{Catalog, SiblingField},
};
use crab_core::{
    klv::Klv,
    movegen::Kwg,
    player::{
        Candidate,
        searched_settlement::{Deals, Policy},
    },
};
use std::{collections::HashSet, fs, path::Path};

fn replay(
    field: &SiblingField,
    tape: Option<&crab_arena::stream_siblings::prefix_tape::FieldTape>,
    lex: &Kwg,
    klv: &Klv,
) -> Result<()> {
    let view = field.input.view();
    let deals = Deals::new(lex, &view);
    for (ordinal, (&seed, expected)) in field.draws.iter().zip(&field.spreads).enumerate() {
        let fork = deals.fork(&deals.sample(seed));
        for (i, (a, &spread)) in field.actions.iter().zip(expected).enumerate() {
            let move_ = Candidate {
                action: a.action,
                score: a.score,
                prior: 0.,
                samples: 0,
                mean: 0.,
            };
            let child = fork.play(&move_);
            if let Some(tape) = tape.filter(|_| ordinal == 0) {
                let cell = &tape.worlds[ordinal][i];
                let mut prefix = child.searched_prefix(8);
                while let Some((action, score)) = prefix.advance(klv) {
                    if let Some((key, saved_score)) =
                        cell.replies.get(prefix.replies() as usize - 1)
                    {
                        ensure!(
                            crab_arena::cf_shard::Key::from(action) == *key
                                && score == *saved_score
                        );
                    }
                }
                ensure!(
                    prefix.replies() == cell.stop_ply
                        && prefix.is_terminal() == cell.terminal_at_stop
                );
            }
            let settled = child
                .settle(klv, Policy::Searched, 8, 8192)
                .map_err(anyhow::Error::msg)?;
            ensure!(
                settled.spread == spread,
                "different terminal spread at seed {}, ply {}, deal {}",
                field.seed,
                field.ply,
                seed
            );
        }
    }
    Ok(())
}

fn check_worlds(field: &SiblingField, lex: &Kwg, klv: &Klv) -> Result<usize> {
    let view = field.input.view();
    let deals = Deals::new(lex, &view);
    for (ordinal, &draw) in field.draws.iter().enumerate() {
        let deal = deals.sample(draw);
        let fork = deals.fork(&deal);
        for (i, row) in field
            .sampled_world(lex, klv, ordinal)?
            .into_iter()
            .enumerate()
        {
            let a = &field.actions[i];
            let child = fork.play(&Candidate {
                action: a.action,
                score: a.score,
                prior: 0.,
                samples: 0,
                mean: 0.,
            });
            let (reply, score) = child
                .static_reply(klv)
                .ok_or_else(|| anyhow::anyhow!("expected nonterminal sibling"))?;
            let used = reply.consumed();
            let kept = std::array::from_fn(|t| deal.responder[t] - used[t]);
            let placed = if matches!(reply, crab_core::movegen::Action::Place(_)) {
                used.iter().sum()
            } else {
                0
            };
            let expected = a
                .observation
                .with_sampled_responder(&deal.responder, score, klv.leave_value(&kept), placed)
                .map_err(anyhow::Error::msg)?;
            let (mut reference, mut actual) = (Vec::new(), Vec::new());
            expected.pack(&mut reference);
            row.conditioned.pack(&mut actual);
            ensure!(
                actual == reference
                    && row.responder_rack == deal.responder
                    && row.action == a.action
                    && row.spread == field.spreads[ordinal][i]
                    && row.settlement_draw == Some(draw),
                "sampled sibling view differs from physical fork"
            );
        }
    }
    Ok(field.actions.len() * field.draws.len())
}

fn main() -> Result<()> {
    let a = std::env::args().skip(1).collect::<Vec<_>>();
    let [kwg, klv, catalog, sha, split, limit, more @ ..] = a.as_slice() else {
        anyhow::bail!(
            "square-sibling-read KWG KLV CATALOG SHA256 train|dev REPLAY_FIELDS [--proofs] [--worlds] [--prefixes] [--latest-shard]"
        );
    };
    ensure!(
        factual::digest(kwg.as_ref())? == factual::GRAPH
            && factual::digest(klv.as_ref())?
                == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let catalog = Catalog::open(Path::new(catalog), sha, split)?;
    let limit = limit.parse::<usize>()?;
    let mut seen = HashSet::new();
    let excluded_seeds = HashSet::new();
    ensure!(
        more.iter().all(|flag| matches!(
            flag.as_str(),
            "--proofs" | "--worlds" | "--prefixes" | "--latest-shard"
        )),
        "unexpected reader option"
    );
    let with_proofs = more.iter().any(|flag| flag == "--proofs");
    let with_worlds = more.iter().any(|flag| flag == "--worlds");
    let mut sampled_prefixes = 0;
    let mut taped_action_deals = 0;
    let mut d2_boundary_deals = 0;
    let mut d2_boundary_fields = 0;
    let mut world_ids = HashSet::new();
    let mut sibling_world_rows = 0usize;
    let mut factual_ids = HashSet::new();
    let (mut overlaid, mut changed) = (0usize, 0usize);
    let (mut fields, mut confirmed, mut action_deals, mut replayed) =
        (0usize, 0usize, 0usize, 0usize);
    let shards = if more.iter().any(|flag| flag == "--latest-shard") {
        &catalog.shards[catalog.shards.len().saturating_sub(1)..]
    } else {
        &catalog.shards
    };
    for shard in shards {
        if with_worlds {
            shard.read_factual_worlds(&lex, &klv, &excluded_seeds, &mut world_ids)?;
        }
        if with_proofs {
            for row in shard.read_proof_overlays(&lex, &excluded_seeds, &mut factual_ids)? {
                overlaid += usize::from(row.conditional_exact_spread.is_some());
                changed += usize::from(
                    row.conditional_exact_spread
                        .is_some_and(|v| v != row.factual_spread),
                );
            }
        }
        let batch = shard.read(&lex, &klv, &excluded_seeds, &mut seen)?;
        let tapes = if more.iter().any(|flag| flag == "--prefixes") {
            shard.read_prefix_tapes(&batch)?
        } else {
            None
        };
        for (i, f) in batch.into_iter().enumerate() {
            let tape = tapes.as_ref().map(|tapes| &tapes[i]);
            if let Some(t) = tape {
                t.verify_sample(&f, &lex, &klv)?;
                sampled_prefixes += f.actions.len();
                let boundary = t
                    .worlds
                    .iter()
                    .flatten()
                    .filter(|cell| cell.stop_ply <= 1)
                    .count();
                taped_action_deals += f.actions.len() * f.draws.len();
                d2_boundary_deals += boundary;
                d2_boundary_fields += usize::from(boundary > 0);
            }
            if with_worlds {
                sibling_world_rows += check_worlds(&f, &lex, &klv)?;
            }
            confirmed += f
                .actions
                .iter()
                .map(|a| a.confirmed_beats.len())
                .sum::<usize>();
            action_deals += f.actions.len() * f.draws.len();
            if fields < limit {
                replay(&f, tape, &lex, &klv)?;
                replayed += f.actions.len() * f.draws.len();
            }
            fields += 1;
        }
    }
    println!(
        "{}",
        serde_json::json!({"revision":catalog.revision,"catalog_sha256":sha,"split":split,
        "taped_action_deals":taped_action_deals,"d2_boundary_deals":d2_boundary_deals,"d2_boundary_fields":d2_boundary_fields,
        "sampled_prefixes":sampled_prefixes,"factual_world_rows":world_ids.len(),"sibling_world_rows":sibling_world_rows,
        "verified_factual_rows":factual_ids.len(),"conditional_rows":overlaid,"changed_spreads":changed,"physical_fields":fields,"strict_pairs":confirmed,"terminal_action_deals":action_deals,"replayed_action_deals":replayed})
    );
    Ok(())
}
