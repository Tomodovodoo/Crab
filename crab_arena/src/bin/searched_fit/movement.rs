//! Paired changes in held-out finalist MP, conditioned on the independent searched target Q.
use super::*;

const CUTS: [f64; 4] = [0.01, 0.025, 0.05, 0.10];
const INTERVALS: [&str; 5] = [
    "[0,.01)",
    "[.01,.025)",
    "[.025,.05)",
    "[.05,.10)",
    "[.10,1]",
];

#[derive(Default)]
struct Change {
    n: usize,
    signed: f64,
    absolute: f64,
    signed_toward: f64,
    abs_error_reduction: f64,
    improved_rows: usize,
    same_rows: usize,
    parent_mse: f64,
    mse: f64,
}
impl Change {
    fn add(&mut self, q: f64, parent: f64, fitted: f64) {
        let shift = fitted - parent;
        let gap = q - parent;
        let reduction = gap.abs() - (q - fitted).abs();
        self.n += 1;
        self.signed += shift;
        self.absolute += shift.abs();
        self.signed_toward += if gap == 0. { 0. } else { shift * gap.signum() };
        self.abs_error_reduction += reduction;
        self.improved_rows += usize::from(reduction > 0.);
        self.same_rows += usize::from(reduction == 0.);
        self.parent_mse += gap.powi(2);
        self.mse += (q - fitted).powi(2);
    }
    fn json(&self) -> Value {
        let n = self.n as f64;
        json!({"rows":self.n,"mean_signed_mp_change":self.signed/n,"mean_abs_mp_change":self.absolute/n,
            "mean_change_along_target_direction":self.signed_toward/n,
            "mean_absolute_target_error_reduction":self.abs_error_reduction/n,
            "closer_to_q":self.improved_rows,"unchanged_distance":self.same_rows,"further_from_q":self.n-self.improved_rows-self.same_rows,
            "parent_searched_mse":self.parent_mse/n,"fitted_searched_mse":self.mse/n})
    }
}
#[derive(Default)]
struct Cell {
    games: BTreeSet<u64>,
    gap: f64,
    abs_gap: f64,
    abs_between: f64,
    change: [Change; 2],
}
impl Cell {
    fn add(&mut self, seed: u64, q: f64, parent: f64, fitted: [f64; 2]) {
        self.games.insert(seed);
        self.gap += q - parent;
        self.abs_gap += (q - parent).abs();
        self.abs_between += (fitted[0] - fitted[1]).abs();
        for (c, v) in self.change.iter_mut().zip(fitted) {
            c.add(q, parent, v);
        }
    }
    fn json(&self) -> Value {
        let n = self.change[0].n as f64;
        json!({"games":self.games.len(),"rows":self.change[0].n,"mean_q_minus_parent":self.gap/n,
            "mean_abs_q_minus_parent":self.abs_gap/n,"mean_abs_between_fits":self.abs_between/n,
            "searched":self.change[0].json(),"chain":self.change[1].json()})
    }
}

fn predictions(model: &Path, rows: &[(&Root, &Arm)]) -> Result<Vec<f64>> {
    let n = LeafCritic::load(model, Precision::F16).map_err(anyhow::Error::msg)?;
    let mut out = Vec::with_capacity(rows.len());
    for batch in rows.chunks(128) {
        let inputs: Vec<_> = batch.iter().map(|(_, a)| a.inputs[0].clone()).collect();
        let p = n.predict(&inputs).map_err(anyhow::Error::msg)?;
        ensure!(p.len() == batch.len());
        for v in p {
            ensure!((0. ..=1.).contains(&v.mp));
            out.push(f64::from(v.mp));
        }
    }
    Ok(out)
}

pub fn run(searched: &Path, chain: &Path, out: &Path) -> Result<()> {
    ensure!(!out.try_exists()?, "diagnostic already published");
    let fits = [searched, chain]
        .map(|d| -> Result<Value> { Ok(serde_json::from_slice(&fs::read(d.join("fit.json"))?)?) });
    let [searched_fit, chain_fit] = fits;
    let fits = [searched_fit?, chain_fit?];
    ensure!(fits[0]["target"] == "searched" && fits[1]["target"] == "chain");
    let recipe = searched.join("recipe.json");
    let r: Recipe = serde_json::from_slice(&fs::read(&recipe)?)?;
    ensure!(
        factual::digest(&recipe)? == fits[0]["recipe_sha256"]
            && factual::digest(&r.parent)? == r.parent_sha256
            && factual::digest(&r.kwg)? == factual::GRAPH
            && factual::digest(&r.klv)? == gen0::KLV_SHA256,
        "recipe identity"
    );
    let k = Kwg::from_bytes(&fs::read(&r.kwg)?).map_err(anyhow::Error::msg)?;
    let l = Klv::from_bytes(&fs::read(&r.klv)?).map_err(anyhow::Error::msg)?;
    let (_, dev, _, _, cohorts) = load(&r, &k, &l, true)?;
    let models = [searched.join("ema.bin"), chain.join("ema.bin")];
    for (fit, model) in fits.iter().zip(&models) {
        ensure!(
            fit["parent_sha256"] == r.parent_sha256
                && fit["ema_sha256"] == factual::digest(model)?
                && fit["dev_roots"] == dev.len(),
            "checkpoint or root count mismatch"
        );
        let prior = fit["cohorts"]
            .as_array()
            .context("missing cohort receipt")?;
        ensure!(
            cohorts.len() == prior.len()
                && cohorts
                    .iter()
                    .zip(prior)
                    .all(|(c, p)| c["wave"] == p["wave"]
                        && c["manifest_roster_sha256"] == p["manifest_roster_sha256"]
                        && c["dev"] == p["dev"]),
            "held-out roster mismatch"
        );
    }
    // Preserve all rows and batch boundaries from fit evaluation, then tabulate searched rows only.
    let rows: Vec<_> = dev
        .iter()
        .flat_map(|g| g.arms.iter().map(move |a| (g, a)))
        .collect();
    let before = predictions(&r.parent, &rows)?;
    let after0 = predictions(&models[0], &rows)?;
    let after1 = predictions(&models[1], &rows)?;
    let mut cells = BTreeMap::<(&str, &str, &str, &str), Cell>::new();
    for (i, (g, a)) in rows.into_iter().enumerate() {
        if a.worlds == 0 {
            continue;
        }
        let q = f64::from(a.searched.searched.unwrap().0);
        let gap = q - before[i];
        let abs = INTERVALS[CUTS.partition_point(|&c| gap.abs() >= c)];
        let direction = if gap > 0. {
            "Q>parent"
        } else if gap < 0. {
            "Q<parent"
        } else {
            "Q=parent"
        };
        for bag in ["all", band(g.bag)] {
            for subset in ["all", if a.played { "played" } else { "unplayed" }] {
                for magnitude in ["all", abs] {
                    for sign in ["all", direction] {
                        cells
                            .entry((bag, subset, magnitude, sign))
                            .or_default()
                            .add(g.seed, q, before[i], [after0[i], after1[i]]);
                    }
                }
            }
        }
    }
    let all = cells
        .get(&("all", "all", "all", "all"))
        .context("no searched rows")?;
    for (c, f) in all.change.iter().zip(&fits) {
        let n = c.n as f64;
        ensure!(
            f["parent"]["pooled"]["searched_rows"] == c.n
                && f["dev_games"] == all.games.len()
                && (c.parent_mse / n
                    - f["parent"]["pooled"]["searched_mse"]
                        .as_f64()
                        .context("missing parent MSE")?)
                .abs()
                    < 1e-7
                && (c.mse / n
                    - f["selected"]["dev"]["pooled"]["searched_mse"]
                        .as_f64()
                        .context("missing selected MSE")?)
                .abs()
                    < 1e-7,
            "diagnostic disagrees with fitted panel"
        );
    }
    let summary = all.json();
    let table = cells
        .into_iter()
        .map(|((bag, subset, abs, sign), cell)| {
            json!({"bag":bag,"moves":subset,
        "abs_q_minus_parent":abs,"sign":sign,"values":cell.json()})
        })
        .collect::<Vec<_>>();
    let report = json!({"schema":"searched-movement-v1","split":"held-out dev","parent":r.parent_sha256,
        "searched":fits[0]["ema_sha256"],"chain":fits[1]["ema_sha256"],"cohorts":fits[0]["cohorts"],
        "gap_cutpoints":CUTS,"summary":summary,"cells":table});
    let mut f = tempfile::NamedTempFile::new_in(out.parent().context("missing output directory")?)?;
    serde_json::to_writer_pretty(f.as_file_mut(), &report)?;
    f.persist_noclobber(out)?;
    println!("{summary}");
    Ok(())
}
