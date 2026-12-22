use super::*;
use crab_core::player::match_expectation;
use serde::Serialize;

#[derive(Default, Clone, Copy)]
struct Metrics {
    n: usize,
    nll: f64,
    brier: f64,
    // Sum of predicted minus observed MP in each equal-width probability bin.
    calibration: [f64; 15],
}

#[derive(Serialize, Default, Clone, Copy)]
pub(super) struct Scores {
    pub n: usize,
    pub nll: f64,
    pub brier: f64,
    pub ece: f64,
}

impl Metrics {
    fn add(&mut self, mass: f64, mp: f64, outcome: f64) {
        self.n += 1;
        self.nll -= mass.max(1e-30).ln();
        self.brier += (mp - outcome).powi(2);
        self.calibration[((mp * 15.) as usize).min(14)] += mp - outcome;
    }

    fn scores(self) -> Result<Scores> {
        ensure!(self.n > 0, "empty natural-start validation band");
        let n = self.n as f64;
        Ok(Scores {
            n: self.n,
            nll: self.nll / n,
            brier: self.brier / n,
            ece: self.calibration.iter().map(|x| x.abs()).sum::<f64>() / n,
        })
    }
}

/// Discretize the pinned D6 logistic distribution at half-integer boundaries.
/// The two tails are open-ended. Use the live logistic MP for the Brier and ECE.
fn classical(row: &Row, klv: &Klv) -> (f64, f64) {
    let b = usize::from(row.bag);
    let margin = row.baseline(klv);
    let [bias, slope] = match_expectation::coefficients(b, 1);
    let loc = margin + 50. * bias / slope;
    let scale = 50. / slope;
    let cdf = |x: f64| 1. / (1. + ((loc - x) / scale).exp());
    let sf = |x: f64| 1. / (1. + ((x - loc) / scale).exp());
    let s = f64::from(row.spread);
    let mass = match row.spread {
        ..=-129 => cdf(-128.5),
        129.. => sf(128.5),
        _ if s > loc => sf(s - 0.5) - sf(s + 0.5),
        _ => cdf(s + 0.5) - cdf(s - 0.5),
    };
    (mass, match_expectation::value(margin, b, 1, false))
}

#[derive(Serialize)]
pub(super) struct Report {
    pub bands: [&'static str; 5],
    pub network: [Scores; 5],
    pub classical: [Scores; 5],
    pub deals: usize,
    /// Row-weighted classical minus network loss. Whole original deals are clusters.
    pub paired_gain: [f64; 2],
    pub paired_lower95: [f64; 2],
}

pub(super) fn is_natural_row(handicap: i32, row: &Row) -> bool {
    handicap == 0 && row.depth == 0 && row.bag > 0
}

pub(super) fn natural_rows(d: &Deal) -> impl Iterator<Item = &Row> + Clone {
    d.rows
        .iter()
        .filter(move |r| is_natural_row(d.handicap, r))
}

pub(super) fn evaluate(
    net: &LeafCritic,
    kwg: &Kwg,
    klv: &Klv,
    deals: &[Deal],
    split: usize,
) -> Result<Report> {
    evaluate_rows(net, kwg, klv, deals, split, |_, _, _, _, _| {})
}

fn evaluate_rows(
    net: &LeafCritic, kwg: &Kwg, klv: &Klv, deals: &[Deal], split: usize,
    mut observe: impl FnMut(usize, usize, f64, f64, f64),
) -> Result<Report> {
    let mut scores = [[Metrics::default(); 5]; 2];
    let mut clusters = Vec::<(usize, [f64; 2])>::new();
    let rows: Vec<_> = deals
        .iter()
        .filter(|d| gen0::split(d.seed) == split)
        .filter(|d| natural_rows(d).next().is_some())
        .flat_map(|d| {
            let i = clusters.len();
            let played = natural_rows(d);
            clusters.push((played.clone().count(), [0.; 2]));
            played.map(move |r| (i, r))
        })
        .collect();
    for batch in rows.chunks(256) {
        let inputs = batch
            .par_iter()
            .map(|(_, r)| pack(r, false, kwg, klv).map(|p| p.0))
            .collect::<Result<Vec<_>>>()?;
        let pred = net.predict(&inputs).map_err(anyhow::Error::msg)?;
        ensure!(pred.len() == batch.len(), "validation batch length");
        for (&(cluster, row), y) in batch.iter().zip(pred) {
            let mass = y.pmf[(row.spread.clamp(-129, 129) + 129) as usize];
            ensure!(
                y.pmf.iter().all(|p| p.is_finite() && *p >= 0.)
                    && (y.pmf.iter().sum::<f32>() - 1.).abs() < 1e-4,
                "invalid signed PMF"
            );
            let mp = f64::from(y.mp);
            let from_pmf = y.pmf[130..].iter().sum::<f32>() + y.pmf[129] * 0.5;
            ensure!(
                (from_pmf - y.mp).abs() < 1e-4 && (0.0..=1.000001).contains(&mp),
                "invalid PMF MP"
            );
            let (cmass, cmp) = classical(row, klv);
            let band = match row.bag {
                1..=7 => 1,
                8..=14 => 2,
                15..=30 => 3,
                _ => 4,
            };
            let outcome = f64::from(row.spread.signum() + 1) * 0.5;
            let outcome_nll = -outcome * mp.max(1e-30).ln()
                - (1. - outcome) * (1. - mp).max(1e-30).ln();
            observe(cluster, band, -f64::from(mass).max(1e-30).ln(), (mp - outcome).powi(2), outcome_nll);
            clusters[cluster].1[0] += f64::from(mass).max(1e-30).ln() - cmass.max(1e-30).ln();
            clusters[cluster].1[1] += (cmp - outcome).powi(2) - (mp - outcome).powi(2);
            for i in [0, band] {
                scores[0][i].add(f64::from(mass), mp, outcome);
                scores[1][i].add(cmass, cmp, outcome);
            }
        }
    }
    let summarize = |a: [Metrics; 5]| -> Result<[Scores; 5]> {
        let mut out = [Scores::default(); 5];
        for (s, m) in out.iter_mut().zip(a) {
            *s = m.scores()?;
        }
        Ok(out)
    };
    let g = clusters.len() as f64;
    let n = rows.len() as f64;
    ensure!(g > 1., "too few distinct validation deals");
    let paired_gain = std::array::from_fn(|i| clusters.iter().map(|(_, v)| v[i]).sum::<f64>() / n);
    let paired_lower95 = std::array::from_fn(|i| {
        let ss = clusters
            .iter()
            .map(|(k, v)| (v[i] - *k as f64 * paired_gain[i]).powi(2))
            .sum::<f64>();
        paired_gain[i] - 1.959963985 * (g / (g - 1.) * ss).sqrt() / n
    });
    Ok(Report {
        bands: ["all", "1-7", "8-14", "15-30", "31+"],
        network: summarize(scores[0])?,
        classical: summarize(scores[1])?,
        deals: clusters.len(),
        paired_gain,
        paired_lower95,
    })
}

pub(super) fn compare_dev(k: &Kwg, l: &Klv, deals: &[Deal], models: &[String]) -> Result<Value> {
    ensure!(models.len() == 2, "expected reference and candidate checkpoints");
    #[derive(Default, Clone, Copy)]
    struct Loss { n: usize, nll: f64, brier: f64, outcome_nll: f64 }
    let mut runs = Vec::new();
    let mut reports = Vec::new();
    for model in models {
        let net = LeafCritic::load(Path::new(model), Precision::F16).map_err(anyhow::Error::msg)?;
        let mut totals = vec![[Loss::default(); 5]; deals.len()];
        let report = evaluate_rows(&net, k, l, deals, 1, |game, band, nll, brier, outcome_nll| {
            for i in [0, band] {
                let loss = &mut totals[game][i];
                loss.n += 1;
                loss.nll += nll;
                loss.outcome_nll += outcome_nll;
                loss.brier += brier;
            }
        })?;
        totals.truncate(report.deals);
        runs.push(totals);
        reports.push(json!({"checkpoint":factual::digest(Path::new(model))?, "scores":report}));
    }
    let mut bands = Vec::new();
    for (i, band) in ["all","1-7","8-14","15-30","31+"].iter().enumerate() {
        let mut paired = Vec::new();
        for (reference, candidate) in runs[0].iter().zip(&runs[1]) {
            let (a,b) = (reference[i],candidate[i]);
            ensure!(a.n == b.n, "unequal dev rows");
            if a.n > 0 {
                paired.push((a.n as f64, [a.nll - b.nll, a.brier - b.brier, a.outcome_nll - b.outcome_nll]));
            }
        }
        let games = paired.len() as f64;
        let rows: f64 = paired.iter().map(|(n,_)| n).sum();
        ensure!(games > 1., "too few contributing dev games");
        let contrast = |metric: usize| {
            let gain = paired.iter().map(|(_,loss)| loss[metric]).sum::<f64>() / rows;
            let ss: f64 = paired.iter().map(|(n,loss)| (loss[metric] - n*gain).powi(2)).sum();
            json!({"gain":gain,"se":(ss * games/(games-1.)).sqrt()/rows})
        };
        bands.push(json!({"band":band,"games":paired.len(),"rows":rows as usize,
            "nll":contrast(0),"brier":contrast(1),"outcome_nll":contrast(2)}));
    }
    Ok(json!({"sign":"reference loss minus candidate loss","models":reports,"paired":bands}))
}
