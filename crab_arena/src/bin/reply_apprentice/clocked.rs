//! Compare the registered work allocations on identical sampled deals.
use super::*;
use crab_arena::reply_backup::Field;
use rand::RngCore;
use std::time::Duration;

pub(super) fn compare(
    lex: &Kwg,
    klv: &Klv,
    g: &SiblingField,
    model: &ReplyApprentice,
    worlds: usize,
    pool: &rayon::ThreadPool,
) -> Result<Value> {
    ensure!(worlds % 8 == 0 && worlds >= 8);
    let view = g.input.view();
    let moves = super::replay::candidates(g);
    let seed = g.seed ^ (u64::from(g.ply) << 32) ^ 0xbac4ed;
    let mut arms = Vec::new();
    for corrected in [g.identity[0] & 1 != 0, g.identity[0] & 1 == 0] {
        let clock = Instant::now();
        let deals = Deals::new(lex, &view);
        let mut rng = StdRng::seed_from_u64(seed);
        let n = if corrected { 7 * worlds / 8 } else { worlds };
        let draws = (0..n)
            .map(|_| deals.sample(rng.next_u64()))
            .collect::<Vec<_>>();
        let native = pool.install(|| {
            draws
                .par_iter()
                .map(|d| {
                    let world = deals.fork(d);
                    std::array::from_fn::<_, 4, _>(|i| world.play(&moves[i]).cutoff(klv, 5))
                })
                .collect::<Vec<_>>()
        });
        let base =
            std::array::from_fn::<_, 4, _>(|i| native.iter().map(|v| v[i]).sum::<f64>() / n as f64);
        let mut delta = [0.; 4];
        let mut nn_seconds = 0.;
        if corrected && view.scoreless < 4 {
            let t = Instant::now();
            let until = t + Duration::from_secs(600);
            let field = Field::new(lex, klv, &view, &deals, &moves, model, until)?
                .context("incomplete board encoding")?;
            let racks: Vec<_> = draws[..worlds / 8].iter().map(|d| d.responder).collect();
            for chunk in racks.chunks(32) {
                let wave = field
                    .wave(klv, chunk, pool, until)?
                    .context("incomplete correction")?;
                for (sum, value) in delta.iter_mut().zip(wave) {
                    *sum += value / (worlds / 8) as f64;
                }
            }
            nn_seconds = t.elapsed().as_secs_f64();
        }
        let values = std::array::from_fn::<_, 4, _>(|i| base[i] + delta[i]);
        arms.push((corrected,json!({"worlds":n,"neural_worlds":if corrected && view.scoreless<4 {worlds/8} else {0},
            "seconds":clock.elapsed().as_secs_f64(),"scoring_seconds":nn_seconds,"native_values":base,
            "correction":delta,"values":values})));
    }
    arms.sort_by_key(|(corrected, _)| *corrected);
    let control = &arms[0].1;
    let learned = &arms[1].1;
    Ok(
        json!({"identity":g.identity,"seed":g.seed,"ply":g.ply,"bag":g.input.bag,"native":control["values"],
        "values":learned["values"],"control":control,"learned":learned}),
    )
}
