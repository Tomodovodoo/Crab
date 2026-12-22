//! Evaluate a sibling choice on the other half of its common deals. Strata
//! using realized opponent replies also use only the selection half.
use super::{Group, loss::match_points, read};
use crate::cf_shard::Key;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

#[derive(Default, Clone, Copy)]
struct Sum {
    folds: usize,
    changed: usize,
    mp: f64,
    regret_gap: f64,
}
#[derive(Default)]
struct Stratum(BTreeMap<u64, Sum>);
impl Stratum {
    fn record(&mut self, seed: u64, change: i32, grade: f64, error: f64) {
        let s = self.0.entry(seed).or_default();
        s.folds += 1;
        s.changed += usize::from(change != 0);
        s.mp += f64::from(change) * grade;
        s.regret_gap += error;
    }
    fn summary(&self) -> Value {
        let folds = self.0.values().map(|s| s.folds).sum::<usize>();
        let n = folds as f64;
        let gain = self.0.values().map(|s| s.mp).sum::<f64>() / n;
        let groups = self.0.len() as f64;
        let se = (groups > 1.).then(|| {
            (groups / (groups - 1.)
                * self
                    .0
                    .values()
                    .map(|s| (s.mp - gain * s.folds as f64).powi(2))
                    .sum::<f64>())
            .sqrt()
                / n
        });
        json!({"folds":folds,"physical_seeds":self.0.len(),"changed":self.0.values().map(|s|s.changed).sum::<usize>(),
            "searched_choice_minus_native_pp":100.*gain,"cluster_se_pp":se.map(|v|100.*v),
            "native_vs_independent_terminal_gap_mse":self.0.values().map(|s|s.regret_gap).sum::<f64>()/n})
    }
}

fn report(g: Group, stats: &mut BTreeMap<&'static str, Stratum>) {
    let [a, b] = &g.siblings;
    let margin = i32::from(g.scores[0]) - i32::from(g.scores[1]);
    let bag_after = |s: &super::Sibling| match &s.action {
        Key::Place(p) => {
            usize::from(g.bag).saturating_sub(p.iter().take_while(|&&x| x != 0).count())
        }
        _ => usize::from(g.bag),
    };
    let bingo = |k: &Key| matches!(k,Key::Place(slots) if slots[6]!=0);
    let mut terminal = [0.; 2];
    let mut native = [0.; 2];
    let mut crossing = [false; 2];
    let mut count = [0; 2];
    for w in 0..g.world_seeds.len() {
        let h = w % 2;
        count[h] += 1;
        terminal[h] += match_points(a.settled_spreads[w]) - match_points(b.settled_spreads[w]);
        native[h] += f64::from(a.four[w].native_mp) - f64::from(b.four[w].native_mp);
        crossing[h] |= bingo(&a.replies[w].action) != bingo(&b.replies[w].action);
    }
    for h in 0..2 {
        let grade = terminal[1 - h] / f64::from(count[1 - h]);
        let select = terminal[h] / f64::from(count[h]);
        let baseline = native[h] / f64::from(count[h]);
        // An unresolved searched tie defers to the native choice.
        let change = if select == 0. {
            0
        } else {
            i32::from(select > 0.) - i32::from(baseline >= 0.)
        };
        let mut add = |key| {
            stats
                .entry(key)
                .or_default()
                .record(g.seed, change, grade, (baseline - grade).powi(2))
        };
        add("all");
        add(if margin >= 50 {
            "ahead_50_plus"
        } else if margin <= -50 {
            "behind_50_plus"
        } else {
            "within_49"
        });
        add(if g.bag <= 21 {
            "bag_8_to_21"
        } else {
            "bag_22_plus"
        });
        add(
            if a.context[26] != b.context[26] || a.context[18] != b.context[18] {
                "kept_blank_or_s_differs"
            } else {
                "same_kept_blank_and_s"
            },
        );
        add(if (bag_after(a) <= 7) != (bag_after(b) <= 7) {
            "only_one_enters_bag_0_to_7"
        } else {
            "same_depletion_band"
        });
        add(if crossing[h] {
            "opponent_bingo_differs_on_at_least_one_select_deal"
        } else {
            "same_opponent_bingo_flags_on_select_deals"
        });
    }
}

pub fn run(args: &[String]) -> Result<()> {
    let [directory] = args else {
        anyhow::bail!("diagnose RELEASE_DIR")
    };
    let mut stats = BTreeMap::new();
    let plan = read(Path::new(directory), |g| {
        ensure!(g.world_seeds.len() >= 2);
        report(g, &mut stats);
        Ok(())
    })?;
    let results: BTreeMap<_, _> = stats.iter().map(|(name, s)| (*name, s.summary())).collect();
    println!(
        "{}",
        json!({"split":plan["split"],"roots":plan["roots"],"common_deals_per_root":plan["worlds"],"strata":results})
    );
    Ok(())
}
