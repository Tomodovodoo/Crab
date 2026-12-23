//! Usage: top_k_validation NWL23.kwg NWL23.klv2 matched-train-parts.txt [K]
use crab_core::{
    klv::Klv,
    movegen::{Action, Kwg, Prepared, best::Best, generate, tiles_left, words},
    player::static_term,
    referee::DISTRIBUTION,
    warm,
};
use std::{
    collections::HashSet,
    env, fs,
    path::Path,
    time::{Duration, Instant},
};

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    let kwg = Kwg::from_bytes(&fs::read(&args[0]).unwrap()).unwrap();
    let klv = Klv::from_bytes(&fs::read(&args[1]).unwrap()).unwrap();
    let map = kwg.word_map();
    let k = args.get(3).map_or(8, |arg| arg.parse().unwrap());
    assert!(k > 0);
    let mut ranks = vec![0usize; k];
    let mut seeds = HashSet::new();
    let (
        mut count,
        mut eligible,
        mut eligible_rows,
        mut bag_empty,
        mut blank,
        mut pass,
        mut exchange,
    ) = (0, 0, 0, 0, 0, 0, 0);
    let mut elapsed = [Duration::ZERO; 4];
    for path in fs::read_to_string(&args[2]).unwrap().lines() {
        for r in warm::read(Path::new(path)).unwrap().into_iter().filter(|r| r.split == 1) {
            let bag = usize::from(r.bag);
            let other = (bag == 0).then(|| {
                let mut rem = DISTRIBUTION;
                for &tile in r.board.iter().filter(|&&tile| tile != 0) {
                    rem[if tile & 128 != 0 { 26 } else { usize::from(tile - 1) }] -= 1;
                }
                for (v, n) in rem.iter_mut().zip(r.rack) {
                    *v -= n;
                }
                rem
            });
            let term = static_term(klv.statics(bag), other.as_ref());
            let start = Instant::now();
            let prepared = Prepared::new(&kwg, &r.board);
            let prep = start.elapsed();
            let start = Instant::now();
            let top = words::top_k(&prepared, map, &r.rack, bag, &term, k);
            let shortlist = start.elapsed();
            let start = Instant::now();
            let best = if bag == 0 {
                words::best(&prepared, map, &r.rack, bag, &term)
            } else {
                words::best_klv(&prepared, &r.rack, bag, &klv)
            };
            let single = start.elapsed();
            let start = Instant::now();
            let mut full: Vec<_> = generate(&kwg, &r.board, &[r.rack], bag)
                .into_iter()
                .map(|m| {
                    let mut leave = r.rack;
                    for (v, n) in leave.iter_mut().zip(m.consumed) {
                        *v -= n;
                    }
                    let left = match m.action {
                        Action::Place(_) => tiles_left::by_played(bag)[usize::from(m.consumed.iter().sum::<u8>())],
                        _ => 0.,
                    };
                    Best { action: m.action, score: m.score, equity: m.score as f32 + left + term(&leave) }
                })
                .collect();
            full.sort_unstable_by(|a, b| {
                b.equity.total_cmp(&a.equity).then(a.action.cmp(&b.action))
            });
            let exhaustive = start.elapsed();
            assert_eq!(
                top,
                full[..k.min(full.len())],
                "seed {} leg {} ply {}",
                r.seed,
                r.leg,
                r.ply
            );
            assert_eq!(best, top[0]);
            count += 1;
            bag_empty += usize::from(bag == 0);
            blank += usize::from(r.rack[26] > 0);
            pass += usize::from(top.iter().any(|m| m.action == Action::Pass));
            exchange += usize::from(top.iter().any(|m| matches!(m.action, Action::Exchange(_))));
            if r.policy_eligible {
                assert_eq!(r.budget_worlds, 128);
                for (total, dt) in elapsed.iter_mut().zip([prep, shortlist, single, exhaustive]) {
                    *total += dt;
                }
                eligible += 1;
                seeds.insert(r.seed);
                eligible_rows += full.len();
                if let Some(rank) = top.iter().position(|m| m.action == r.action) {
                    ranks[rank] += 1;
                }
            }
        }
    }
    println!(
        "validation={count} bag_empty={bag_empty} blank_racks={blank} pass_in_top{k}={pass} exchange_in_top{k}={exchange}"
    );
    println!(
        "eligible={eligible} seeds={} legal_rows={eligible_rows} teacher_by_rank={ranks:?} teacher_in_top{k}={} static_best_in_top{k}={eligible}",
        seeds.len(),
        ranks.iter().sum::<usize>()
    );
    println!(
        "mean_us_preparation_top{k}_best1_exhaustive_with_preparation={:?}",
        elapsed.map(|dt| dt.as_secs_f64() * 1e6 / eligible as f64)
    );
}
