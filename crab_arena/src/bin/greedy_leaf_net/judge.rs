use super::{corpus::*, data::*, *};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::{HashMap, HashSet};

#[path = "deal_curve.rs"]
mod deal_curve;
#[path = "opportunity.rs"]
mod opportunity;

struct Grade {
    halves: [Vec<f64>; 2],
}

impl Grade {
    fn from_cells(cells: &[u8], width: usize) -> Result<Self> {
        ensure!(cells.len() == 512 * width * 3);
        let mut halves = [vec![0.; width], vec![0.; width]];
        for (i, row) in cells.chunks_exact(3).enumerate() {
            let spread = i16::from_le_bytes(row[..2].try_into()?);
            ensure!(spread != i16::MIN && row[2] <= 2);
            halves[i / (256 * width)][i % width] += f64::from(spread.signum() + 1) / 512.;
        }
        Ok(Self { halves })
    }

    fn mean(&self, i: usize) -> f64 {
        (self.halves[0][i] + self.halves[1][i]) * 0.5
    }
}

#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) enum Policy {
    #[serde(rename = "fixed-d2")]
    Two,
    #[serde(rename = "fixed-d4")]
    Four,
    #[serde(rename = "d2-through-28-d4-from-29")]
    From29,
}

impl Policy {
    pub const ALL: [Self; 3] = [Self::Two, Self::Four, Self::From29];

    pub fn actor(self) -> Value {
        match self {
            Self::Two => json!({"cutoff_plies":2}),
            Self::Four => json!({"cutoff_plies":4,"d4_min_bag":8}),
            Self::From29 => json!({"cutoff_plies":4,"d4_min_bag":29}),
        }
    }

    pub fn index(self, bag: u8) -> usize {
        use crab_core::player::cutoff::greedy::Horizon;
        let horizon = match self {
            Self::Two => Horizon::Two,
            Self::Four => Horizon::FourFromBag(8),
            Self::From29 => Horizon::FourFromBag(29),
        };
        horizon.plies(usize::from(bag)) / 2 - 1
    }
}

#[derive(Default)]
struct PolicyTotals {
    gains: [Vec<f64>; 3],
    drift: [f64; 2],
    actions: usize,
    switches: usize,
    depth_counts: [usize; 2],
}

impl PolicyTotals {
    fn add(
        &mut self,
        bag: u8,
        depth_index: usize,
        native: &[f64],
        model: &[f64],
        grades: &Grade,
    ) -> Value {
        let n = choice(native);
        let m = choice(model);
        let gain = 100. * (grades.mean(m) - grades.mean(n));
        self.gains[band(bag)].push(gain);
        self.switches += usize::from(m != n);
        self.depth_counts[depth_index] += 1;
        let shifts: Vec<_> = model.iter().zip(native).map(|(a, b)| a - b).collect();
        let mean = shifts.iter().sum::<f64>() / shifts.len() as f64;
        for x in shifts {
            self.drift[0] += x * x;
            self.drift[1] += (x - mean).powi(2);
        }
        self.actions += native.len();
        json!({"depth":2+2*depth_index,"native":n,"model":m,"gain_mp100":gain,"native_values":native,"values":model})
    }

    fn report(&self, policy: Policy) -> Value {
        let all: Vec<_> = self.gains.iter().flatten().copied().collect();
        let overall = interval(&all);
        json!({"policy":policy,"actor":policy.actor(),"depth":match policy {Policy::Two=>Some(2),Policy::Four=>Some(4),Policy::From29=>None},
            "depth_counts":self.depth_counts,"mean":overall["mean"],"all":overall,"bands":self.gains.iter().map(|g|interval(g)).collect::<Vec<_>>(),
            "switches":self.switches,"rms":(self.drift[0]/self.actions as f64).sqrt(),"within_field_rms":(self.drift[1]/self.actions as f64).sqrt(),
            "within_field_share":if self.drift[0]>0.{self.drift[1]/self.drift[0]}else{0.}})
    }
}

pub(super) struct PanelField {
    entry: Entry,
    tape: PackedField,
    grades: Grade,
}
pub(super) struct Judge {
    fields: Vec<PanelField>,
    selector: String,
    grade: String,
}
impl Judge {
    pub fn load(index: &Index, selection: &Path, grade: &Path) -> Result<Self> {
        let quota =
            judge_quota(&index.split).ok_or_else(|| anyhow::anyhow!("unknown judge split"))?;
        let games: usize = quota.iter().sum();
        ensure!(index.source == factual::digest(selection)?);
        let a = read_catalog(selection, &index.split)?;
        let b = read_catalog(grade, &index.split)?;
        ensure!(
            a.executable == b.executable
                && a.shards.len() == games
                && b.shards.len() == games
                && index.entries.len() == games,
            "wrong panel size or writer for {}",
            index.split
        );
        let mut bands = [0; 3];
        for entry in &index.entries {
            bands[band(entry.bag)] += 1;
        }
        ensure!(bands == quota, "wrong band counts for {}", index.split);
        let root = grade.parent().unwrap();
        let mut entries: HashMap<_, _> = index.entries.iter().map(|e| (e.game, e)).collect();
        let mut result = Vec::new();
        for (s, g) in a.shards.iter().zip(&b.shards) {
            ensure!(s.game == g.game);
            let entry = entries
                .remove(&s.game)
                .ok_or_else(|| anyhow::anyhow!("different judge games"))?;
            let (_, sf) = field_dir(selection.parent().unwrap(), &a, s, "selection")?;
            let (dir, gf) = field_dir(root, &b, g, "grade")?;
            ensure!(
                sf.len() == 1
                    && gf.len() == 1
                    && entry.bag == sf[0].bag
                    && entry.bag == gf[0].bag
                    && sf[0].identity == gf[0].identity
                    && sf[0].moves == gf[0].moves
            );
            ensure!(entry.identity == format_digest(&sf[0].identity) && entry.source == s.sha256);
            let draws: HashSet<_> = sf[0].draws.iter().collect();
            ensure!(
                gf[0].draws.iter().all(|d| !draws.contains(d)),
                "overlapping selector and grade deals"
            );
            let w = gf[0].moves.len();
            let grades = Grade::from_cells(&fs::read(dir.join("cells.bin"))?, w)?;
            let tape = load_packed(entry)?;
            ensure!(tape.width == w && tape.groups.len() == 256);
            if index.split.ends_with("-edge") {
                ensure!(
                    matches!(entry.bag,8..=11|15..=20|31..=36),
                    "edge band violation"
                );
            }
            result.push(PanelField {
                entry: entry.clone(),
                tape,
                grades,
            });
        }
        ensure!(entries.is_empty());
        Ok(Self {
            fields: result,
            selector: index.source.clone(),
            grade: factual::digest(grade)?,
        })
    }
    pub fn games(&self) -> HashSet<u64> {
        self.fields.iter().map(|p| p.entry.game).collect()
    }
    /// Replay the deployed threshold on real selector tapes without opening any terminal grades.
    pub fn check_policies(index: &Index, checkpoint: &Path) -> Result<Value> {
        ensure!(index.split == "dev");
        let mut fields = Vec::new();
        for bag in [8, 14, 28, 29, 45, 61] {
            let entry = index
                .entries
                .iter()
                .find(|e| e.bag == bag)
                .ok_or_else(|| anyhow::anyhow!("registered dev selector has no bag {bag}"))?;
            let tape = load_packed(entry)?;
            let menu: Vec<_> = (0..tape.width)
                .map(|m| m as f64 / tape.width as f64)
                .collect();
            fields.push(PanelField {
                entry: entry.clone(),
                tape,
                grades: Grade {
                    halves: [menu.clone(), menu],
                },
            });
        }
        let judge = Self {
            fields,
            selector: index.source.clone(),
            grade: "synthetic action index for policy parity".into(),
        };
        let load = || gpu(Network::load(checkpoint));
        let mut curve = Vec::new();
        let dev = judge.score(load()?, None, Some(&mut curve))?;
        ensure!(curve.len() == 6 * 4 * Policy::ALL.len());
        for row in curve.iter().filter(|row| row["deals"] == 128) {
            let f = dev["fields"]
                .as_array()
                .unwrap()
                .iter()
                .find(|f| f["game"] == row["game"])
                .unwrap();
            let h = row["depth"].as_u64().unwrap() as usize / 2 - 1;
            let pick = &f["depths"][h];
            ensure!(
                row["native_choice"] == pick["native"]
                    && row["model_choice"] == pick["model"]
                    && row["model_minus_native"] == pick["gain_mp100"]
                    && row["native_minus_native128"] == 0.
            );
        }
        let mut records = Vec::new();
        for (i, policy) in Policy::ALL.into_iter().enumerate() {
            let locked = judge.evaluate_locked(load()?, policy)?;
            let mut error = 0f64;
            for (d, s) in dev["fields"]
                .as_array()
                .unwrap()
                .iter()
                .zip(locked["fields"].as_array().unwrap())
            {
                ensure!(d["identity"] == s["identity"]);
                let bag = d["bag"].as_u64().unwrap() as u8;
                let h = policy.index(bag);
                let a = &d["depths"][h];
                let b = &s["choice"];
                ensure!(
                    a["native"] == b["native"]
                        && a["model"] == b["model"]
                        && b["depth"] == 2 + 2 * h
                );
                for (x, y) in a["values"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .zip(b["values"].as_array().unwrap())
                {
                    error = error.max((x.as_f64().unwrap() - y.as_f64().unwrap()).abs());
                }
            }
            ensure!(error < 1e-5 && locked["result"]["bands"] == dev["policies"][i]["bands"]);
            let counts = match policy {
                Policy::Two => [6, 0],
                Policy::Four => [0, 6],
                Policy::From29 => [3, 3],
            };
            ensure!(locked["result"]["depth_counts"] == json!(counts));
            records.push(json!({"policy":policy,"actor":policy.actor(),"depth_counts":counts,"max_root_mp_error":error}));
        }
        Ok(
            json!({"selection":index.source,"checkpoint_sha256":factual::digest(checkpoint)?,"bags":[8,14,28,29,45,61],
            "grade":"synthetic action index, no terminal grades read","policies":records,"prefix_choices_checked":curve.len()}),
        )
    }
    pub fn evaluate(&self, model: Network) -> Result<Value> {
        self.score(model, None, None)
    }
    pub fn evaluate_locked(&self, model: Network, policy: Policy) -> Result<Value> {
        self.score(model, Some(policy), None)
    }
    fn score(
        &self,
        model: Network,
        locked: Option<Policy>,
        mut curve: Option<&mut Vec<Value>>,
    ) -> Result<Value> {
        let mut scorer = gpu(LeafScorer::new(model, 128))?;
        let mut results = vec![];
        let policies = locked.as_slice();
        let policies = if policies.is_empty() {
            &Policy::ALL[..]
        } else {
            policies
        };
        let mut totals: Vec<_> = policies.iter().map(|_| PolicyTotals::default()).collect();
        for field in &self.fields {
            let w = field.tape.width;
            let mut native = [vec![0.; w], vec![0.; w]];
            let mut neural = native.clone();
            let mut todo = Vec::new();
            let mut predicted = vec![vec![0.; w]; field.tape.groups.len()];
            for (g, rows) in field.tape.groups.iter().enumerate() {
                for (m, r) in rows.iter().enumerate() {
                    let h = g % 2;
                    let val = root_mp(r, r.target.native_mp) / 128.;
                    native[h][m] += val;
                    if r.target.learnable
                        && locked.is_none_or(|policy| policy.index(field.entry.bag) == h)
                    {
                        todo.push((g, m, r));
                    } else {
                        predicted[g][m] = val;
                    }
                }
            }
            let waves: Vec<_> = todo.chunks(scorer.capacity()).collect();
            let mut output = Vec::new();
            for i in 0..waves.len() + 2 {
                let slot = i % 2;
                if i >= 2 && i - 2 < waves.len() {
                    output.clear();
                    gpu(scorer.collect(slot, &mut output))?;
                    ensure!(output.len() == waves[i - 2].len());
                    for ((g, m, r), v) in waves[i - 2].iter().zip(&output) {
                        predicted[*g][*m] = root_mp(r, v.mp) / 128.;
                    }
                }
                if i < waves.len() {
                    let leaves = waves[i]
                        .iter()
                        .map(|(_, _, r)| r.leaf.clone())
                        .collect::<Vec<_>>();
                    gpu(scorer.submit(slot, &leaves))?;
                }
            }
            for (g, row) in predicted.iter().enumerate() {
                for (a, v) in row.iter().enumerate() {
                    neural[g % 2][a] += v;
                }
            }
            if let Some(rows) = curve.as_deref_mut() {
                deal_curve::field(field, &predicted, &native, rows);
            }
            let mut picks = Vec::new();
            for (policy, totals) in policies.iter().zip(&mut totals) {
                let h = policy.index(field.entry.bag);
                let pick = totals.add(field.entry.bag, h, &native[h], &neural[h], &field.grades);
                if locked.is_some() || *policy != Policy::From29 {
                    picks.push(pick);
                }
            }
            let mut row = json!({"game":field.entry.game,"identity":field.entry.identity,"bag":field.entry.bag});
            if locked.is_some() {
                row["choice"] = picks.pop().unwrap();
            } else {
                row["depths"] = json!(picks);
            }
            results.push(row);
        }
        let summary: Vec<_> = policies
            .iter()
            .zip(&totals)
            .map(|(&p, t)| t.report(p))
            .collect();
        let mut result = json!({"selection_sha256":self.selector,"grade_sha256":self.grade,"games":self.fields.len(),"fields":results});
        if locked.is_some() {
            result["result"] = summary.into_iter().next().unwrap();
        } else {
            let means: Vec<_> = summary
                .iter()
                .map(|s| s["mean"].as_f64().unwrap())
                .collect();
            let best = choice(&means);
            result["depths"] = json!(summary[..2]);
            result["best_policy"] = json!(policies[best]);
            result["best_mean"] = json!(means[best]);
            result["policies"] = json!(summary);
        }
        Ok(result)
    }
}
fn root_mp(r: &Sample, mp: f32) -> f64 {
    if r.target.root_sign == 1 {
        f64::from(mp)
    } else {
        1. - f64::from(mp)
    }
}
fn choice(s: &[f64]) -> usize {
    (1..s.len()).fold(0, |best, i| if s[i] > s[best] { i } else { best })
}
pub(super) fn interval(values: &[f64]) -> Value {
    let mut rng = StdRng::seed_from_u64(4169287);
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let mut means: Vec<_> = (0..5000)
        .map(|_| {
            (0..values.len())
                .map(|_| values[rng.gen_range(0..values.len())])
                .sum::<f64>()
                / values.len() as f64
        })
        .collect();
    means.sort_by(f64::total_cmp);
    let sd =
        (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64).sqrt();
    json!({"n":values.len(),"mean":mean,"paired_sd":sd,"se":sd/(values.len() as f64).sqrt(),"mde80":2.802*sd/(values.len() as f64).sqrt(),"ci95":[means[125],means[4874]]})
}
