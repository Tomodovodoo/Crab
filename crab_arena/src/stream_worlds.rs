//! Materialize sampled cutoff inputs on the original factual or settlement deal.
use super::*;
use crate::searched_root::afterfield::{condition_on_responder, square_leaf};
use crab_core::{movegen::Prepared, player::searched_settlement::Deals};

/// The public afterboard and its sampled-cutoff view have the same mover-relative target.
/// A sibling draw is the physical settlement seed. A factual row uses its original game.
pub struct WorldAfterboard {
    pub seed: u64,
    pub ply: u16,
    pub identity: [u8; 32],
    pub settlement_draw: Option<u64>,
    pub action: Action,
    pub responder_rack: Rack,
    pub public: Observation,
    pub conditioned: Observation,
    pub spread: i32,
}

impl SiblingField {
    /// Return the actions in field order on one of the recorded common deals.
    pub fn sampled_world(
        &self,
        lex: &Kwg,
        klv: &Klv,
        ordinal: usize,
    ) -> Result<Vec<WorldAfterboard>> {
        let draw = *self.draws.get(ordinal).context("unknown sibling draw")?;
        let spreads = self
            .spreads
            .get(ordinal)
            .context("missing sibling settlements")?;
        ensure!(spreads.len() == self.actions.len());
        let view = self.input.view();
        let deal = Deals::new(lex, &view).sample(draw);
        let mut rows = Vec::with_capacity(self.actions.len());
        for (a, &spread) in self.actions.iter().zip(spreads) {
            let (board, _) = self.input.after(a.action)?;
            let child = Prepared::new(lex, &board);
            let conditioned = condition_on_responder(
                &a.observation,
                klv,
                &view,
                a.action,
                &child,
                &deal.responder,
            )?;
            rows.push(WorldAfterboard {
                seed: self.seed,
                ply: self.ply,
                identity: self.identity,
                settlement_draw: Some(draw),
                action: a.action,
                responder_rack: deal.responder,
                public: a.observation.clone(),
                conditioned,
                spread,
            });
        }
        Ok(rows)
    }
}

impl Shard {
    /// Read the responding seat's actual rack at each packed factual turn. Kept
    /// tiles are computed before the mover refills. Apply transposition only after
    /// both views are materialized. Both views share the same row exposure.
    pub fn read_factual_worlds(
        &self,
        lex: &Kwg,
        klv: &Klv,
        excluded_seeds: &HashSet<u64>,
        seen: &mut HashSet<[u8; 32]>,
    ) -> Result<Vec<WorldAfterboard>> {
        let bound = self.bind(excluded_seeds)?;
        let path = self.directory.join("games.crabwarm");
        ensure!(factual::digest(&path)? == bound.receipt.game_sha256);
        let observers = warm::read_observers(&path)?;
        let split = u8::from(self.split == "dev");
        let mut turns = HashMap::new();
        for pair in observers.chunks_exact(2) {
            let (mover, responder) = if pair[0].to_move {
                (&pair[0], &pair[1])
            } else {
                (&pair[1], &pair[0])
            };
            if mover.split != split {
                continue;
            }
            ensure!(
                mover.to_move
                    && !responder.to_move
                    && mover.leg == 0
                    && mover.fork_ply.is_none()
                    && mover.seed == responder.seed
                    && mover.ply == responder.ply
                    && mover.seat != responder.seat
            );
            ensure!(
                turns
                    .insert((mover.seed, mover.ply), (mover, responder.rack))
                    .is_none()
            );
        }
        let mut rows = Vec::with_capacity(bound.rows.len());
        let mut ids = HashSet::new();
        for bound_row in bound.rows {
            let t = bound_row.target;
            let &(mover, responder_rack) = turns
                .get(&(t.seed, t.ply))
                .context("missing factual world")?;
            let r = factual::decode(&factual::encode(mover, 0)?)?;
            ensure!(
                r.input.identity() == t.identity
                    && i32::from(r.spread) == t.factual_spread
                    && r.input.bag >= 8
                    && r.input.scoreless < 5
                    && !t.terminal
            );
            ensure!(
                !seen.contains(&t.identity) && ids.insert(t.identity),
                "repeated factual world"
            );
            let (board, _) = r.input.after(r.played)?;
            // On supported turns the game continues. Compare the untouched
            // rack to the next mover's actual observation after the refill.
            let &(reply, _) = turns
                .get(&(t.seed, t.ply.checked_add(1).context("invalid factual ply")?))
                .context("missing factual reply")?;
            ensure!(
                reply.rack == responder_rack
                    && reply.seat != mover.seat
                    && reply.board == board
                    && i32::from(reply.spread) == -i32::from(r.spread),
                "world differs from next mover's recorded turn"
            );
            let child = Prepared::new(lex, &board);
            let view = r.input.view();
            let (public, _, _) = square_leaf(klv, &view, r.played, i32::from(r.score), &child)?;
            let mut bytes = Vec::with_capacity(Observation::PACKED);
            public.pack(&mut bytes);
            ensure!(
                <[u8; 32]>::from(Sha256::digest(&bytes)) == bound_row.afterboard_sha256,
                "sampled factual world differs from packed public afterboard"
            );
            let conditioned =
                condition_on_responder(&public, klv, &view, r.played, &child, &responder_rack)?;
            rows.push(WorldAfterboard {
                seed: t.seed,
                ply: t.ply,
                identity: t.identity,
                settlement_draw: None,
                action: r.played,
                responder_rack,
                public,
                conditioned,
                spread: t.factual_spread,
            });
        }
        seen.extend(ids);
        Ok(rows)
    }
}
