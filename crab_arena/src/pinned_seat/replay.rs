//! Validate each actor observation against an independent reconstruction
//! from the physical deal and public move list. The network sees only the
//! exchange counts, board, racks, scores and public state derived here.
use super::*;
use crate::{Match, Turn, game_with_observer, inference_history};
use crab_core::{
    Observation,
    klv::Klv,
    player::{View, cutoff},
    referee::{Draw, Public, PublicMove},
};

#[derive(Default, Serialize)]
pub(super) struct Audit {
    turns: usize,
    histories: usize,
    exchange_roots: usize,
    fixed_choices: usize,
    candidate_values: usize,
}

fn request(
    t: &Turn,
    prior: Option<&Turn>,
    obs: &Observation<'_, Public, Vec<Draw>>,
) -> Result<String> {
    let q = t.budget_ms.context("missing offer")?;
    let mode = crate::external_mode("strong", "macondo", t.bag_count, q);
    let mut query = t.cgp.clone();
    if t.bag_count == 0 {
        query = query.replace("/ ", &format!("/{} ", rack(obs.unseen)));
    } else if matches!(mode, "mid" | "late")
        && q >= 3000
        && let Some((PublicMove::Place(placed), _)) = obs.public.history.last()
        && (5..=6).contains(&placed.len())
    {
        let h = inference_history(
            prior.context("missing prefix")?,
            &obs.public.board,
            placed,
            &rack(obs.own.rack),
            obs.unseen,
            true,
        )?;
        query = format!("{}|{}|{}", h.cgp, h.play, h.rack);
    }
    Ok(format!("{mode} {q} {} {query}", t.bag_count))
}

pub(super) fn validate(
    m: &Match,
    leg: usize,
    lex: &Kwg,
    calls: Option<&[Call]>,
    fixed: Option<(&Klv, &rayon::ThreadPool)>,
) -> Result<Audit> {
    let g = &m.games[leg];
    let mut before = None;
    let mut ply = 0;
    let mut result = Audit::default();
    let policy = m.policy_seed.context("missing paired key")?;
    game_with_observer(m, leg, lex, None, Some(g), |obs, _, _| {
        let t = &g.turns[ply];
        let index = ply;
        ply += 1;
        if t.actor != 0 {
            return Ok(());
        }
        let line = request(t, index.checked_sub(1).map(|p| &g.turns[p]), obs)?;
        let query = line
            .splitn(4, ' ')
            .nth(3)
            .context("request missing position")?;
        let pos = position::decode(query, t.bag_count, leg, before.take(), lex)?;
        let adapted = pos.observation();
        let exchanges = spatial_leaf::exchanges(obs.public);
        ensure!(
            pos.cgp() == t.cgp
                && adapted.unseen == obs.unseen
                && adapted.opponent_rack_size == obs.opponent_rack_size
                && adapted.public.turn == obs.public.turn
                && adapted.public.board == obs.public.board
                && adapted.own.rack == obs.own.rack
                && adapted.public.scores == obs.public.scores
                && adapted.public.scoreless == obs.public.scoreless
                && (t.bag_count < 8 || spatial_leaf::exchanges(adapted.public) == exchanges),
            "different player view at leg {leg} ply {index}"
        );
        if let Some(log) = calls {
            let c = log.get(index / 2).context("missing wire log")?;
            ensure!(
                line == c.dispatch.request
                    && c.dispatch.exchanges == spatial_leaf::exchanges(&pos.public),
                "wire history mismatch on leg {leg} ply {index}"
            );
        }
        let seed = policy ^ ((index as u64) << 1);
        result.turns += 1;
        result.histories += usize::from(query.contains('|'));
        result.exchange_roots += usize::from(t.bag_count >= 8 && exchanges != [0, 0]);
        if t.bag_count >= 2
            && let Some((klv, pool)) = fixed
        {
            let decide = |v: &View| {
                cutoff::search_deep_traced(
                    lex,
                    klv,
                    v,
                    seed,
                    Instant::now() + Duration::from_secs(60),
                    24,
                    pool,
                    None,
                )
                .0
            };
            let a = decide(&View::of(obs));
            let b = decide(&View::of(&adapted));
            ensure!(
                a.action == b.action
                    && a.score == b.score
                    && a.rounds == 24
                    && a.rounds == b.rounds
                    && a.candidates.len() == b.candidates.len(),
                "changed decision or work"
            );
            for (p, q) in a.candidates.iter().zip(&b.candidates) {
                ensure!(
                    p.action == q.action
                        && p.score == q.score
                        && p.samples == q.samples
                        && p.mean.is_finite()
                        && p.mean == q.mean,
                    "changed fixed-work value"
                );
            }
            result.fixed_choices += 1;
            result.candidate_values += a.candidates.len();
        }
        before = Some(pos.play(t.row.as_deref().context("missing played row")?, lex)?);
        Ok(())
    })?;
    Ok(result)
}

/// Rebuild recorded observations without loading a model. Optionally pair
/// the direct view with the reconstructed view at fixed native D6 work.
pub(crate) fn archive(args: &[String]) -> Result<()> {
    let [kwg, klv, kind, paths @ ..] = args else {
        anyhow::bail!("pinned-replay KWG KLV views|fixed RECORD...")
    };
    ensure!(
        !paths.is_empty() && matches!(kind.as_str(), "views" | "fixed"),
        "bad replay request"
    );
    let lex = lexicon(Path::new(kwg))?;
    let klv = Klv::from_bytes(&checked(klv, KLV)?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    for path in paths {
        let bytes = fs::read(path)?;
        let m: Match = serde_json::from_slice(&bytes)?;
        ensure!(
            m.players == ["crab-deep-spatial-leaf", V2]
                && m.games.len() == 2
                && m.clock_ns == BANK_NS
                && m.kwg_sha256 == KWG
                && m.builds_sha256 == [KLV, KLV]
                && m.crab_exe_sha256.as_deref() == Some(ANCHOR)
                && m.policy_seed == Some(record::policy(m.seed)),
            "unregistered reference pair"
        );
        for leg in 0..2 {
            let audit = validate(
                &m,
                leg,
                &lex,
                None,
                (kind == "fixed").then_some((&klv, &pool)),
            )
            .with_context(|| format!("{} leg {leg}", path))?;
            println!(
                "{}",
                serde_json::json!({"file":path,"sha256":hash(&bytes),"leg":leg,
                "mode":kind,"audit":audit})
            );
        }
    }
    Ok(())
}
