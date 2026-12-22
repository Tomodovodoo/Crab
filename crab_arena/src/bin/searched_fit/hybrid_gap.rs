//! Matched fit of the playing distribution's MP contrast. Both arms append
//! identical sibling rows. Weight zero masks their gradient in the CUDA loss.
use super::*;
use crab_arena::siblings::ActorPair;
use std::io::Write;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Recipe {
    index: PathBuf,
    sha256: String,
    weight: f32,
    teacher: String,
}

#[derive(Deserialize)]
struct Entry {
    dir: PathBuf,
    manifest_sha256: String,
    source: u64,
    root_identity: String,
    model: String,
    worlds: u64,
    values: [f64; 2],
    test: bool,
}

struct Pair {
    source: u64,
    inputs: [[LeafCriticInput; 2]; 2],
    gap: f64,
    test: bool,
}

pub(super) struct Panel {
    pairs: Vec<Pair>,
    order: Vec<usize>,
    cursor: usize,
    rng: StdRng,
    visits: Vec<usize>,
}

impl Recipe {
    pub(super) fn load(&self, c: &Config, k: &Kwg, l: &Klv) -> Result<Panel> {
        ensure!(factual::digest(&self.index)? == self.sha256 && self.teacher.len() == 64);
        ensure!(c.anneal_rows.unwrap_or(0) == 0 && (0.0..=1000.).contains(&self.weight));
        let entries: Vec<Entry> = fs::read_to_string(&self.index)?
            .lines()
            .map(serde_json::from_str)
            .collect::<std::result::Result<_, _>>()?;
        let mut sources = BTreeSet::new();
        let train: BTreeSet<_> = c.train.iter().collect();
        for e in &entries {
            ensure!(
                sources.insert(e.source) && e.model == self.teacher,
                "duplicate source or wrong teacher"
            );
            ensure!(!e.test || !train.contains(&e.dir), "test source in anchor");
        }
        let pairs = entries
            .par_iter()
            .map(|e| -> Result<Pair> {
                ensure!(factual::digest(&e.dir.join("manifest.json"))? == e.manifest_sha256);
                let p = ActorPair::read(&e.dir)?.context("missing fork")?;
                ensure!(
                    p.source == e.source
                        && p.root_identity == e.root_identity
                        && p.split == "train"
                        && p.root_bag >= 15
                );
                ensure!(e.worlds >= if p.root_bag >= 31 { 3072 } else { 6144 });
                let gap = e.values[0] - e.values[1];
                ensure!(gap.abs() <= 1., "invalid MP gap");
                let pack = |r: &Row, side| pack_searched(r, side, k, l, None).map(|p| p.0);
                let inputs =
                    |side| -> Result<_> { Ok([pack(&p.rows[0], side)?, pack(&p.rows[1], side)?]) };
                Ok(Pair {
                    source: e.source,
                    inputs: [inputs(false)?, inputs(true)?],
                    gap,
                    test: e.test,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let order: Vec<_> = pairs
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (!p.test).then_some(i))
            .collect();
        ensure!(order.len() >= 32 && order.len() < pairs.len());
        Ok(Panel {
            visits: vec![0; pairs.len()],
            pairs,
            order,
            cursor: 0,
            rng: StdRng::seed_from_u64(c.seed ^ 0x47504149),
        })
    }
    pub(super) fn configure(&self, net: &mut LeafCritic) -> Result<()> {
        net.set_sibling_weight(self.weight)
            .map_err(anyhow::Error::msg)
    }
}

impl Panel {
    pub(super) fn append(&mut self, x: &mut Vec<LeafCriticInput>, y: &mut Vec<ReturnLabel>) {
        for _ in 0..32 {
            if self.cursor == 0 {
                self.order.shuffle(&mut self.rng);
            }
            let i = self.order[self.cursor];
            self.cursor = (self.cursor + 1) % self.order.len();
            let p = &self.pairs[i];
            let side = (self.visits[i] ^ p.source as usize) & 1;
            self.visits[i] += 1;
            let start = x.len();
            x.extend_from_slice(&p.inputs[side]);
            // CV estimates can leave [0,1]. Center without clipping either
            // arm independently. The kernel uses only their difference.
            for sign in [1., -1.] {
                let mut label = ReturnLabel::settled(0);
                label.sibling = Some((start, 2, (0.5 + sign * 0.5 * p.gap) as f32));
                y.push(label);
            }
        }
    }

    pub(super) fn save(&self, net: &LeafCritic, path: &Path) -> Result<()> {
        let mut file = std::io::BufWriter::new(fs::File::create_new(path)?);
        for (chunk, counts) in self.pairs.chunks(64).zip(self.visits.chunks(64)) {
            let inputs: Vec<_> = chunk
                .iter()
                .flat_map(|p| p.inputs[0].iter().cloned())
                .collect();
            let pred = net.predict(&inputs).map_err(anyhow::Error::msg)?;
            ensure!(pred.len() == inputs.len());
            for ((p, n), v) in chunk.iter().zip(counts).zip(pred.chunks_exact(2)) {
                ensure!(p.test == (*n == 0) && v.iter().all(|q| q.mp.is_finite()));
                writeln!(
                    file,
                    "{}",
                    json!({"source":p.source,"test":p.test,"visits":n,"gap":p.gap,"mp":[v[0].mp,v[1].mp]})
                )?;
            }
        }
        file.flush()?;
        Ok(())
    }
}
