use super::*;

impl Grade {
    fn opposite_half_gain(&self, picks: [usize; 2], native: usize) -> f64 {
        let [a, b] = &self.halves;
        50. * ((a[picks[1]] - a[native]) + (b[picks[0]] - b[native]))
    }
}

impl Judge {
    pub fn opportunity(index: &Index, selection: &Path, grade: &Path) -> Result<Value> {
        ensure!(
            matches!(index.split.as_str(), "dev" | "dev-edge" | "dev-extension"),
            "opportunity requires a development split"
        );
        let panel = Self::load(index, selection, grade)?;
        let mut paired: [[Vec<f64>; 3]; 3] = Default::default();
        let mut optimistic: [[Vec<f64>; 3]; 3] = Default::default();
        let mut fields = Vec::new();
        for field in &panel.fields {
            let w = field.tape.width;
            let mut native = [vec![0.; w], vec![0.; w]];
            for (g, rows) in field.tape.groups.iter().enumerate() {
                for (m, r) in rows.iter().enumerate() {
                    native[g % 2][m] += root_mp(r, r.target.native_mp) / 128.;
                }
            }
            let native = native.each_ref().map(|s| choice(s));
            let halves = field.grades.halves.each_ref().map(|s| choice(s));
            let full: Vec<_> = (0..w).map(|i| field.grades.mean(i)).collect();
            let empirical = choice(&full);
            let bag = field.entry.bag;
            let mut choices = Vec::new();
            for (i, policy) in Policy::ALL.into_iter().enumerate() {
                let h = policy.index(bag);
                let n = native[h];
                let gain = field.grades.opposite_half_gain(halves, n);
                let in_sample = 100. * (full[empirical] - full[n]);
                paired[i][band(bag)].push(gain);
                optimistic[i][band(bag)].push(in_sample);
                choices.push(json!({"policy":policy,"depth":2+2*h,"native_choice":n,"opposite_half_mp100":gain,"empirical_best_mp100":in_sample}));
            }
            fields.push(
                json!({"game":field.entry.game,"root":field.entry.identity,"bag":bag,"actions":w,
                "half_choices":halves,"empirical_choice":empirical,"choices":choices}),
            );
        }
        let summarize = |bands: &[Vec<f64>; 3]| {
            let all: Vec<_> = bands.iter().flatten().copied().collect();
            json!({"all":interval(&all),"bands":bands.iter().map(|v|interval(v)).collect::<Vec<_>>()})
        };
        let policies: Vec<_> = Policy::ALL
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                json!({
                    "policy":p,"actor":p.actor(),"opposite_half_mp100":summarize(&paired[i]),
                    "empirical_best_mp100":summarize(&optimistic[i])
                })
            })
            .collect();
        Ok(
            json!({"split":index.split,"selection_sha256":panel.selector,"grade_sha256":panel.grade,
            "selection_deals":128,"grade_deals_per_half":256,"games":fields.len(),
            "policies":policies,"fields":fields}),
        )
    }
}
