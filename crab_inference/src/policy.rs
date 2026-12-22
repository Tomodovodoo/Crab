//! Policy decisions for the side to move on the GPU path. The actor's legal
//! actions are one packed afterboard with a single world (its own rack).
use crate::gpu::{Afterboard, Client, Submit};
use crab_core::Rack;
use crab_core::movegen::{self, Kwg};
use std::sync::Arc;
use std::time::Instant;

pub struct Decision {
    pub legal: Arc<Afterboard>,
    /// Greedy choice, an index into `legal.moves`.
    pub chosen: usize,
    /// Policy logits for every legal action, in `legal.moves` order.
    pub logits: Vec<f32>,
    /// CRABNET2 match-point logits in the same order: sigmoid gives the
    /// mover's expected match points. NaN under CRABPOL1.
    pub matches: Vec<f32>,
    /// Host time from submission to logits on the host.
    pub gpu_ms: f64,
}

pub fn decide(client: &Client, kwg: &Kwg, board: &[u8; 225], rack: &Rack, bag: usize) -> Decision {
    let legal = Arc::new(Afterboard { board: *board, moves: movegen::generate(kwg, board, &[*rack], bag) });
    score(client, legal, rack)
}

/// Scores already generated single-rack actions.
pub fn score(client: &Client, legal: Arc<Afterboard>, rack: &Rack) -> Decision {
    score_rows(client, legal, rack, None)
}

pub fn score_observed(client: &Client, legal: Arc<Afterboard>, rack: &Rack, private: crate::net2::Private) -> Decision {
    score_rows(client, legal, rack, Some(private))
}

fn score_rows(client: &Client, legal: Arc<Afterboard>, rack: &Rack, private: Option<crate::net2::Private>) -> Decision {
    let racks = Arc::new(vec![*rack]);
    let t = Instant::now();
    let options = Submit { flush: true, trace: Some(0), ..Submit::default() };
    let reply = match private {
        Some(x) => client.submit_observed(&legal, &racks, &Arc::new(vec![x]), options),
        None => client.submit(&legal, &racks, options),
    }
        .expect("GPU engine closed")
        .wait();
    let gpu_ms = t.elapsed().as_secs_f64() * 1e3;
    assert_eq!(reply.trace.len(), legal.moves.len(), "every legal action is eligible for its own rack");
    assert!(reply.trace.iter().enumerate().all(|(i, t)| t.action as usize == i));
    let chosen = reply.best[0].expect("no legal action").action as usize;
    Decision { logits: reply.trace.iter().map(|t| t.logit).collect(), matches: reply.trace.iter().map(|t| t.matched).collect(), legal, chosen, gpu_ms }
}

/// Log-probability of each action under softmax at temperature 1.
pub fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let total: f64 = logits.iter().map(|&x| (x as f64 - peak).exp()).sum();
    logits.iter().map(|&x| x as f64 - peak - total.ln()).collect()
}

/// Static top eight per world. Membership is narrower than rack legality.
pub fn static_top8(lex: &Kwg, klv: &crab_core::klv::Klv, board: &[u8; 225], racks: &[Rack], bag: usize) -> Vec<movegen::PackedMove> {
    assert!((1..=64).contains(&racks.len()));
    let prepared = movegen::Prepared::new(lex, board);
    let mut packer = movegen::Packer::default();
    for (world, rack) in racks.iter().enumerate() {
        let opponent = crate::net2::static_opponent(board, rack, bag);
        let term = crab_core::player::leave_term(klv, opponent.as_ref());
        for row in movegen::words::top_k(&prepared, lex.word_map(), rack, bag, term, 8) {
            packer.add(row.action, row.score, 1u64 << world);
        }
    }
    packer.finish()
}
