//! Attribute a sealed timed choice using the actual guard world count from that turn.
use super::*;
use searched_root::afterfield::{Scorer, Work};

pub(crate) fn run(
    k: &Path,
    l: &Path,
    reg: &Path,
    weights: &Path,
    picks: &Path,
    out: &Path,
) -> Result<()> {
    let trials = registered_trials(k, l, reg)?;
    let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let source = factual::digest(picks)?;
    let checkpoint = factual::digest(weights)?;
    let mut net = Scorer::load_cutoff(weights)?;
    ensure!(net.root_value_only());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let sealed = fs::read_to_string(picks)?;
    ensure!(sealed.lines().count() == trials.len());
    let mut writer = BufWriter::new(fs::File::create_new(out)?);
    for (root, line) in trials.iter().zip(sealed.lines()) {
        let p: Pick = serde_json::from_str(line)?;
        ensure!(
            p.seed == root.seed
                && p.identity == root.input.identity()
                && p.checkpoint == checkpoint
        );
        if p.moves[0] == p.moves[1] {
            continue;
        }
        let c = p.coverage.context("missing branch receipt")?;
        let view = root.input.view();
        let until = Instant::now() + Duration::from_secs(120);
        let (legal, eq, prior) = net
            .rank(&lex, &klv, &view, &pool, until, &mut Work::default())?
            .context("full admission")?;
        let mut field = root_field::shortlist_by_equity(&legal, &eq, &eq, &prior, 16);
        let original = field.len();
        let native = cutoff::search_deep(
            &lex,
            &klv,
            &view,
            root.seed ^ 0x667265736875,
            until,
            c.guard_worlds,
            &pool,
        );
        ensure!(native.rounds == c.guard_worlds);
        let added = root_field::include_native_finalists(&mut field, &native.candidates);
        if !c.native_fallback {
            ensure!(
                legal.len() == p.legal
                    && legal.len() == p.ranked
                    && added == c.guard_additions
                    && field.len() as u64 == c.value,
                "guard/field mismatch on seed {}",
                root.seed
            );
        }
        let placements: Vec<_> = legal
            .iter()
            .enumerate()
            .filter(|(_, m)| matches!(m.action, Action::Place(_)))
            .collect();
        let mut scores: Vec<_> = placements.iter().map(|(_, m)| m.score).collect();
        let mut leaves: Vec<_> = placements
            .iter()
            .map(|(j, m)| eq[*j] - m.score as f32)
            .collect();
        scores.sort_unstable();
        leaves.sort_unstable_by(|a, b| b.total_cmp(a));
        let mut actions = vec![];
        let mut indices = vec![];
        for (j, key) in p.moves.iter().enumerate() {
            let i = legal
                .iter()
                .position(|m| Key::from(m.action) == *key && m.score == p.scores[j])
                .context("choice absent from regeneration")?;
            let m = &legal[i];
            let rank = |values: &[f32]| {
                1 + legal
                    .iter()
                    .enumerate()
                    .filter(|(o, other)| {
                        values[*o]
                            .total_cmp(&values[i])
                            .then_with(|| m.action.cmp(&other.action))
                            .is_gt()
                    })
                    .count()
            };
            let kind = match m.action {
                Action::Pass => "pass",
                Action::Exchange(_) => "exchange",
                Action::Place(_)
                    if m.score <= scores[(scores.len() - 1) / 2]
                        && eq[i] - m.score as f32 >= leaves[(leaves.len() - 1) / 4] =>
                {
                    "low_score_high_leave"
                }
                Action::Place(_) => "other_placement",
            };
            let at = field.iter().position(|x| x.action == m.action);
            actions.push(json!({"action":key,"score":m.score,"type":kind,"equity":eq[i],
                "classical_rank":rank(&eq),"prior_rank":rank(&prior),"in_original":at.is_some_and(|k|k<original),
                "in_guarded":at.is_some()}));
            if at.is_none() {
                field.push(Candidate {
                    action: m.action,
                    score: m.score,
                    prior: eq[i],
                    samples: 0,
                    mean: 0.,
                });
            }
            indices.push(at.unwrap_or(field.len() - 1));
        }
        let values = net.square_values(&lex, &view, &field)?;
        for (a, &i) in actions.iter_mut().zip(&indices) {
            a["mp"] = json!(values[i]);
        }
        let n = original + added;
        let chosen = indices[1];
        if !c.native_fallback {
            ensure!(
                chosen < n && values[..n].iter().all(|x| *x <= values[chosen] + 0.00002),
                "one-ply replay changed on seed {}",
                root.seed
            );
        }
        writeln!(
            writer,
            "{}",
            json!({"source":source,"checkpoint":checkpoint,"seed":root.seed,
            "bag":root.input.bag,"fallback":c.native_fallback,"legal":legal.len(),"field_width":n,
            "recorded_guard_worlds":c.guard_worlds,"moves":actions})
        )?;
    }
    Ok(())
}
