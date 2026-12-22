//! Estimate future search decisions on the physical played path. All ledger values
//! are in the recorded mover's perspective. At an exact proof the residual is
//! exact MP minus deterministic greedy settlement at that same board.
use super::*;

pub const DECAYS: [f64; 4] = [1., 0.7, 0.4, 0.];
pub const N: usize = DECAYS.len();

#[derive(Deserialize)]
pub struct Turn {
    pub seed: u64,
    pub ply: u16,
    pub seat: u8,
    pub bag: u8,
    pub action: Option<Value>,
    pub selection_world_seed: Option<u64>,
    pub pricing_world_seed: Option<u64>,
    pub public_pricing_world_seed: Option<u64>,
    pub selection_evaluations: Option<u64>,
    pub chosen_minus_static: Option<f64>,
    pub chosen_minus_static_se: Option<f64>,
    pub exact_mp: Option<f64>,
    pub exact_spread: Option<i32>,
    pub greedy_spread: Option<i32>,
    pub greedy_mp: Option<f64>,
    pub terminal_spread: Option<i32>,
    pub proof_ply: Option<u16>,
    pub proof_seat: Option<u8>,
}

impl Turn {
    fn contribution(&self) -> Result<(u8, f64)> {
        if self.terminal_spread.is_some() {
            ensure!(
                self.action.is_none()
                    && self.proof_ply.is_none()
                    && self.exact_mp.is_none()
                    && self.chosen_minus_static.is_none()
            );
            return Ok((self.seat, 0.));
        }
        if self.action.is_some() {
            let d = self
                .chosen_minus_static
                .context("played turn missing paired D")?;
            let se = self
                .chosen_minus_static_se
                .context("played turn missing paired SE")?;
            ensure!((-1. ..=1.).contains(&d) && se.is_finite() && se >= 0.);
            Ok((self.seat, d))
        } else {
            let exact = self.exact_mp.context("missing exact proof MP")?;
            let greedy = self.greedy_mp.context("missing greedy settlement MP")?;
            let seat = self.proof_seat.context("missing proof seat")?;
            ensure!(
                self.bag == 0
                    && self.proof_ply == Some(self.ply)
                    && seat == self.seat
                    && self.chosen_minus_static.is_none()
                    && self.exact_spread.map(|s| f64::from(match_points(s))) == Some(exact)
                    && self.greedy_spread.map(|s| f64::from(match_points(s))) == Some(greedy),
                "invalid exact proof tail"
            );
            Ok((seat, exact - greedy))
        }
    }
}

#[derive(Default)]
struct Moments {
    n: usize,
    mean: f64,
    m2: f64,
    nonzero: usize,
    abs_sum: f64,
}
impl Moments {
    fn add(&mut self, v: f64) {
        self.n += 1;
        let delta = v - self.mean;
        self.mean += delta / self.n as f64;
        self.m2 += delta * (v - self.mean);
        self.nonzero += usize::from(v.abs() > 1e-12);
        self.abs_sum += v.abs();
    }
    fn json(&self) -> Value {
        json!({"rows":self.n,"mean":self.mean,"sd":(self.m2/self.n.saturating_sub(1).max(1) as f64).max(0.).sqrt(),
            "nonzero":self.nonzero,"nonzero_fraction":self.nonzero as f64/self.n.max(1) as f64,
            "mean_abs":self.abs_sum/self.n.max(1) as f64})
    }
}
#[derive(Default)]
struct Paired {
    d: Moments,
    se: Moments,
    above_se: usize,
    se_squares: f64,
    missing: usize,
    proof: Moments,
    natural_ends: usize,
}
#[derive(Default)]
pub struct LedgerStats(BTreeMap<&'static str, Paired>);
impl LedgerStats {
    pub fn json(&self) -> Value {
        let map:BTreeMap<_,_>=self.0.iter().map(|(b,m)|(*b,json!({"D":m.d.json(),"paired_se":m.se.json(),
            "abs_D_above_paired_se":m.above_se,"paired_se_rms":(m.se_squares/m.d.n.max(1) as f64).sqrt(),
            "missing_D_on_played_turn":m.missing,"proof_residual":m.proof.json(),"natural_settlements":m.natural_ends}))).collect();
        json!(map)
    }
}

/// Index by the current turn. Later plies only: current Q already includes this move.
/// The immediately following decision has unit weight. Each further ply multiplies by decay.
pub fn corrections(turns: &[Turn], stats: &mut LedgerStats) -> Result<Vec<[f64; N]>> {
    ensure!(
        turns.last().is_some_and(|t| t.action.is_none()),
        "trajectory missing final proof or settlement"
    );
    let mut result = vec![[0.; N]; turns.len()];
    let mut future_seat0 = [0.; N];
    for (i, t) in turns.iter().enumerate().rev() {
        ensure!(
            usize::from(t.ply) == i && t.seat <= 1,
            "missing or reordered turn at ply {i}"
        );
        if i > 0 {
            ensure!(
                t.seat != turns[i - 1].seat,
                "wrong seat progression at ply {i}"
            );
        }
        let sign = if t.seat == 0 { 1. } else { -1. };
        result[i] = future_seat0.map(|v| sign * v);
        let b = stats.0.entry(band(t.bag)).or_default();
        if t.action.is_some() && t.chosen_minus_static.is_none() {
            b.missing += 1;
        }
        let (seat, v) = t
            .contribution()
            .with_context(|| format!("incomplete turn at ply {i}, bag {}", t.bag))?;
        if t.action.is_none() {
            ensure!(i + 1 == turns.len(), "proof must end the recorded game");
            if t.terminal_spread.is_some() {
                b.natural_ends += 1;
            } else {
                b.proof.add(v);
            }
        } else {
            let se = t.chosen_minus_static_se.unwrap();
            b.d.add(v);
            b.se.add(se);
            b.se_squares += se * se;
            b.above_se += usize::from(v.abs() > se);
        }
        let seat0 = if seat == 0 { v } else { -v };
        for j in 0..N {
            future_seat0[j] = seat0 + DECAYS[j] * future_seat0[j];
        }
    }
    Ok(result)
}

#[derive(Default)]
struct ChainBand {
    raw: Moments,
    centered: Moments,
    below: usize,
    above: usize,
}
pub fn center(train: &mut [Root], dev: &mut [Root]) -> Result<Value> {
    let mut means: BTreeMap<&'static str, [Moments; N]> = BTreeMap::new();
    for g in train.iter() {
        if let Some(a) = g
            .arms
            .iter()
            .find(|a| a.played && a.worlds > 0 && a.exact.is_none())
        {
            let m = means.entry(band(g.bag)).or_default();
            for j in 0..N {
                m[j].add(a.chain[j]);
            }
        }
    }
    let mut report = BTreeMap::new();
    for (split, groups) in [("train", train), ("dev", dev)] {
        let mut stats: BTreeMap<&'static str, [ChainBand; N]> = BTreeMap::new();
        for g in groups {
            for a in &mut g.arms {
                if !a.played || a.worlds == 0 || a.exact.is_some() {
                    continue;
                }
                let name = band(g.bag);
                let m = means
                    .get(name)
                    .context("no training played roots in development bag band")?;
                let q = f64::from(a.searched.searched.unwrap().0);
                let raw = a.chain;
                for j in 0..N {
                    a.chain[j] -= m[j].mean;
                }
                for key in [name, "all"] {
                    let s = stats.entry(key).or_default();
                    for j in 0..N {
                        s[j].raw.add(raw[j]);
                        s[j].centered.add(a.chain[j]);
                        s[j].below += usize::from(q + a.chain[j] < 0.);
                        s[j].above += usize::from(q + a.chain[j] > 1.);
                    }
                }
            }
        }
        let bands: BTreeMap<_, _> = stats
            .into_iter()
            .map(|(b, ss)| {
                (
                    b,
                    ss.iter()
                        .enumerate()
                        .map(|(j, s)| {
                            json!({
            "decay":DECAYS[j],"train_mean_subtracted":means.get(b).map(|m|m[j].mean),"raw_chain":s.raw.json(),
            "centered_chain":s.centered.json(),"clamped_low":s.below,"clamped_high":s.above,
            "clamp_fraction":(s.below+s.above) as f64/s.raw.n.max(1) as f64})
                        })
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        report.insert(split, bands);
    }
    Ok(json!(report))
}
