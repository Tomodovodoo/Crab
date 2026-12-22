use super::*;

const COUNTS: [usize; 4] = [16, 32, 64, 128];

// A captured model entry already includes its 1/128 averaging weight.
pub(super) fn field(
    f: &PanelField,
    predicted: &[Vec<f64>],
    full: &[Vec<f64>; 2],
    rows: &mut Vec<Value>,
) {
    let mut native = [vec![0.; f.tape.width], vec![0.; f.tape.width]];
    let mut model = native.clone();
    for (g, group) in f.tape.groups.iter().enumerate() {
        let h = g % 2;
        for (i, s) in group.iter().enumerate() {
            native[h][i] += root_mp(s, s.target.native_mp) / 128.;
            model[h][i] += predicted[g][i];
        }
        let n = g / 2 + 1;
        if h == 0 || !COUNTS.contains(&n) {
            continue;
        }
        for policy in Policy::ALL {
            let h = policy.index(f.entry.bag);
            let a = choice(&native[h]);
            let b = choice(&model[h]);
            let reference = choice(&full[h]);
            let mp = |i| 100. * f.grades.mean(i);
            rows.push(json!({"game":f.entry.game,"bag":f.entry.bag,"depth":2+2*h,"policy":policy,"deals":n,
                "native_choice":a,"model_choice":b,"reference_choice":reference,"native_mp100":mp(a),
                "model_mp100":mp(b),"native_minus_native128":mp(a)-mp(reference),
                "model_minus_native128":mp(b)-mp(reference),"model_minus_native":mp(b)-mp(a)}));
        }
    }
}

impl Judge {
    pub fn deal_curve(
        index: &Index,
        selection: &Path,
        grade: &Path,
        selected: &Path,
    ) -> Result<Value> {
        ensure!(
            index.split == "dev",
            "sample-efficiency curves require original development"
        );
        let lock: Value = jsonfile(selected)?;
        let p = Path::new(
            lock["checkpoint"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("missing selected checkpoint"))?,
        );
        ensure!(
            lock["checkpoint_sha256"] == factual::digest(p)?
                && lock["grade_sha256"] == factual::digest(grade)?
                && lock["selection_sha256"] == index.source
        );
        let judge = Self::load(index, selection, grade)?;
        let mut rows = Vec::new();
        let baseline = judge.score(gpu(Network::load(p))?, None, Some(&mut rows))?;
        let mut summary = vec![];
        for (i, policy) in Policy::ALL.into_iter().enumerate() {
            for n in COUNTS {
                let subset: Vec<_> = rows
                    .iter()
                    .filter(|s| s["policy"] == json!(policy) && s["deals"] == n)
                    .collect();
                ensure!(subset.len() == 120);
                let mut metrics = json!({});
                for metric in [
                    "native_mp100",
                    "model_mp100",
                    "native_minus_native128",
                    "model_minus_native128",
                    "model_minus_native",
                ] {
                    let mut bands: [Vec<f64>; 3] = Default::default();
                    for row in &subset {
                        bands[band(row["bag"].as_u64().unwrap() as u8)]
                            .push(row[metric].as_f64().unwrap());
                    }
                    let intervals: Vec<_> = bands.iter().map(|x| interval(x)).collect();
                    if n == 128 && metric == "model_minus_native" {
                        ensure!(
                            json!(intervals) == baseline["policies"][i]["bands"],
                            "128-deal curve differs from registered judge"
                        );
                    }
                    metrics[metric] = json!(intervals);
                }
                summary.push(json!({"deals":n,"policy":policy,"bands":metrics}));
            }
        }
        Ok(
            json!({"selection_sha256":index.source,"grade_sha256":judge.grade,"selected":lock,
            "game_rows":rows,"summary":summary,"units":"MP per 100","reference":"same policy at 128 native selector deals"}),
        )
    }
}
