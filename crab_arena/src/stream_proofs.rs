//! Verify the conditional late-game target independently of the observed result.
use super::*;
use crab_core::{
    Seat,
    player::{View, endgame},
    referee::Referee,
};
use std::time::{Duration, Instant};

/// The factual outcome always belongs to the completed game. The optional
/// override is conditional on reaching a later proved position by the recorded moves.
pub struct ProofOverlay {
    pub seed: u64,
    pub ply: u16,
    pub identity: [u8; 32],
    pub factual_spread: i32,
    pub conditional_exact_spread: Option<i32>,
    pub proof_ply: Option<u16>,
    pub terminal: bool,
}

#[derive(Deserialize)]
struct Attempt {
    ply: u16,
    nodes: u64,
    complete: bool,
    seat0_spread: Option<i32>,
    pv: Vec<(Key, i32)>,
}
#[derive(Deserialize)]
struct GameProof {
    seed: u64,
    final_scores: [i16; 2],
    attempts: Vec<Attempt>,
}
fn relative(seat: u8, spread: i32) -> i32 {
    if seat == 0 { spread } else { -spread }
}

fn verify_attempt(
    lex: &Kwg,
    game: &Referee,
    view: &View,
    seat: u8,
    attempt: &Attempt,
    limit: u64,
) -> Result<Option<i32>> {
    ensure!(limit > 0 && attempt.nodes <= limit, "invalid proof effort");
    if !attempt.complete {
        ensure!(
            attempt.seat0_spread.is_none() && attempt.pv.is_empty(),
            "incomplete solve supplied a target"
        );
        return Ok(None);
    }
    let claimed = attempt
        .seat0_spread
        .context("complete solve has no spread")?;
    ensure!(!attempt.pv.is_empty(), "complete solve has no variation");
    let mut pv = game.clone();
    for (key, score) in &attempt.pv {
        let a = match key {
            Key::Place(s) => Action::Place(*s),
            Key::Exchange(x) => Action::Exchange(*x),
            Key::Pass => Action::Pass,
        };
        ensure!(
            pv.play(a.try_into().map_err(anyhow::Error::msg)?, |w| lex
                .contains_word(w))
                .map_err(anyhow::Error::msg)?
                == *score,
            "stored proof action score differs"
        );
    }
    let out = pv.observation(Seat::First).public;
    ensure!(
        out.terminal && out.scores[0] - out.scores[1] == claimed,
        "proof PV does not settle to claimed spread"
    );
    // A legal terminal variation alone does not certify optimality. Repeat the
    // completed fixed-node solve on the same empty-bag state, independent of its PV.
    let proof = endgame::solve_capped(lex, view, Instant::now() + Duration::from_secs(60), limit);
    ensure!(
        proof.solved && relative(seat, proof.spread) == claimed,
        "could not reproduce solved minimax spread"
    );
    Ok(Some(claimed))
}

fn replay(
    lex: &Kwg,
    rows: &[warm::Row],
    saved: GameProof,
    limit: u64,
    packed: &HashMap<(u64, u16), [u8; 32]>,
) -> Result<Vec<ProofOverlay>> {
    let mut game = Referee::new(saved.seed);
    let mut attempts = saved.attempts.into_iter();
    let mut completed = vec![None; rows.len()];
    let mut labels = Vec::with_capacity(rows.len());
    for (i, r) in rows.iter().enumerate() {
        ensure!(
            r.seed == saved.seed
                && r.ply as usize == i
                && r.leg == 0
                && r.fork_ply.is_none()
                && r.seat == u8::try_from(i % 2)?
        );
        let seat = if r.seat == 0 {
            Seat::First
        } else {
            Seat::Second
        };
        let obs = game.observation(seat);
        let view = View::of(&obs);
        ensure!(
            !obs.public.terminal
                && obs.public.turn == usize::from(r.seat)
                && obs.bag_size == usize::from(r.bag)
                && view.board == r.board
                && view.rack == r.rack
                && view.scoreless == r.scoreless
                && view.scores == r.scores.map(i32::from),
            "factual turn differs from physical seed replay"
        );
        let identity = factual::identity(&view.board, &view.rack, r.scores, r.bag, r.scoreless);
        if let Some(digest) = packed.get(&(r.seed, r.ply)) {
            ensure!(
                r.bag >= 8 && r.scoreless < 5,
                "unsupported factual observation"
            );
            let input = factual::Input {
                board: view.board,
                rack: view.rack,
                unseen: view.unseen,
                bag: r.bag,
                opponent_count: view.opponent_rack_size.try_into()?,
                scoreless: r.scoreless,
                scores: r.scores,
            };
            let (board, ctx, _) = root_input(&input, r.action, i32::from(r.score))?;
            let cells = afterboard::cells(lex, &board, &input.board);
            let observation =
                Observation::public_afterboard(cells, ctx).map_err(anyhow::Error::msg)?;
            let mut bytes = Vec::with_capacity(Observation::PACKED);
            observation.pack(&mut bytes);
            ensure!(
                <[u8; 32]>::from(Sha256::digest(&bytes)) == *digest,
                "packed afterboard differs from factual action"
            );
        }
        if r.bag == 0 {
            let attempt = attempts
                .next()
                .context("empty state has no recorded solve status")?;
            ensure!(attempt.ply == r.ply, "proof ply differs from empty state");
            completed[i] = verify_attempt(lex, &game, &view, r.seat, &attempt, limit)?;
        }
        let score = game
            .play(r.action.try_into().map_err(anyhow::Error::msg)?, |w| {
                lex.contains_word(w)
            })
            .map_err(anyhow::Error::msg)?;
        ensure!(score == i32::from(r.score), "factual move score differs");
        labels.push(ProofOverlay {
            seed: r.seed,
            ply: r.ply,
            identity,
            factual_spread: i32::from(r.spread),
            conditional_exact_spread: None,
            proof_ply: None,
            terminal: i + 1 == rows.len(),
        });
    }
    let end = game.observation(Seat::First).public;
    ensure!(
        attempts.next().is_none()
            && end.terminal
            && end.scores == saved.final_scores.map(i32::from),
        "factual terminal outcome differs"
    );
    let spread = end.scores[0] - end.scores[1];
    let mut next: Option<(u16, i32)> = None;
    for ((r, o), proved) in rows.iter().zip(&mut labels).zip(completed).rev() {
        ensure!(
            o.factual_spread == relative(r.seat, spread),
            "wrong mover-relative factual spread"
        );
        o.proof_ply = next.map(|x| x.0);
        o.conditional_exact_spread = if o.terminal {
            Some(o.factual_spread)
        } else {
            next.map(|(_, s)| relative(r.seat, s))
        };
        // The afterboard at this ply commits to a particular action. Only
        // earlier afterboards may use a minimax proof at this pre-action state.
        if let Some(s) = proved {
            next = Some((r.ply, s));
        }
    }
    Ok(labels)
}

impl Shard {
    /// Return overlays in settled-part order. Supply a separate identity set
    /// from the sibling objective. Verification never modifies the packed outcome.
    pub fn read_proof_overlays(
        &self,
        lex: &Kwg,
        excluded_seeds: &HashSet<u64>,
        seen: &mut HashSet<[u8; 32]>,
    ) -> Result<Vec<ProofOverlay>> {
        let bound = self.bind(excluded_seeds)?;
        let receipt = &bound.receipt;
        // Older batches recorded the scheduling budget in plan.json. It only
        // determines effort; a fresh completed minimax solve certifies the value.
        let limit = match receipt.proof_node_limit {
            Some(limit) => limit,
            None => {
                #[derive(Deserialize)]
                struct Budget {
                    endgame_nodes: u64,
                }
                serde_json::from_slice::<Budget>(&fs::read(self.directory.join("plan.json"))?)?
                    .endgame_nodes
            }
        };
        let packed = bound
            .rows
            .iter()
            .map(|r| ((r.target.seed, r.target.ply), r.afterboard_sha256))
            .collect::<HashMap<_, _>>();
        ensure!(packed.len() == bound.rows.len(), "duplicate factual turn");
        let raw = checked(&self.directory.join("proofs.jsonl"), &receipt.proof_sha256)?;
        let mut saved = HashMap::new();
        for (i, g) in lines::<GameProof>(&raw).enumerate() {
            let g = g?;
            ensure!(
                g.seed
                    == receipt
                        .first_seed
                        .checked_add(i.try_into()?)
                        .context("seed overflow")?
            );
            ensure!(saved.insert(g.seed, g).is_none());
        }
        ensure!(saved.len() == receipt.games);
        let warm_path = self.directory.join("games.crabwarm");
        ensure!(factual::digest(&warm_path)? == receipt.game_sha256);
        let rows = warm::read(&warm_path)?;
        let split = u8::from(self.split == "dev");
        let mut labels = HashMap::new();
        for game in rows.chunk_by(|a, b| a.seed == b.seed) {
            let seed = game[0].seed;
            let proof = saved.remove(&seed).context("missing game proof receipt")?;
            let physical = match seed % 10 {
                8 => 1,
                9 => 2,
                _ => 0,
            };
            ensure!(game.iter().all(|r| r.split == physical));
            if physical == split {
                for row in replay(lex, game, proof, limit, &packed)? {
                    ensure!(labels.insert((seed, row.ply), row).is_none());
                }
            }
        }
        ensure!(saved.is_empty(), "proof receipt contains an unplayed seed");
        let mut out = Vec::with_capacity(bound.rows.len());
        let mut ids = HashSet::new();
        for row in bound.rows {
            let t = row.target;
            let o = labels
                .remove(&(t.seed, t.ply))
                .context("target absent from factual replay")?;
            ensure!(
                o.identity == t.identity && !seen.contains(&o.identity) && ids.insert(o.identity)
            );
            ensure!(
                o.factual_spread == t.factual_spread
                    && o.proof_ply == t.proof_ply
                    && o.conditional_exact_spread == t.conditional_exact_spread
                    && o.terminal == t.terminal,
                "stored target differs from verified factual or conditional spread"
            );
            out.push(o);
        }
        seen.extend(ids);
        Ok(out)
    }
}
