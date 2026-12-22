//! Additional targets from the physical game and searched counterfactuals.
use super::*;
use crab_arena::stream_siblings::{self, SiblingField};
use std::sync::Arc;

type Id = (u64, [u8; 32]);

pub(super) struct Field {
    actions: Vec<(Observation, [f32; 43])>,
    gaps: [f32; 6],
    pub(super) signature: [u8; 32],
}

impl Field {
    pub(super) fn new(f: SiblingField) -> Result<Self> {
        let n = f.draws.len();
        let width = f.actions.len();
        ensure!(n >= 2 && n % 2 == 0 && (2..=4).contains(&width) && f.spreads.len() == n);
        let mut gaps = [0.; 6];
        for (i, a) in f.actions.iter().enumerate() {
            for (j, b) in f.actions.iter().enumerate().skip(i + 1) {
                let even = a.twice_half_points[0] - b.twice_half_points[0];
                let odd = a.twice_half_points[1] - b.twice_half_points[1];
                let sign = even.signum();
                if sign != 0 && sign == odd.signum() {
                    ensure!(if sign > 0 {
                        a.confirmed_beats.contains(&j)
                    } else {
                        b.confirmed_beats.contains(&i)
                    });
                    gaps[i * (7 - i) / 2 + j - i - 1] =
                        (sign * even.abs().min(odd.abs())) as f32 / n as f32;
                }
            }
        }
        let mut actions = Vec::with_capacity(4);
        for (i, a) in f.actions.into_iter().enumerate() {
            let mut t = [0.; 43];
            t[0] = a.anchor;
            t[42] = a.post_action_margin as f32;
            for deal in &f.spreads {
                ensure!(deal.len() == width);
                let spread = deal[i];
                t[1] += (spread.signum() + 1) as f32 / (2 * n) as f32;
                let bin = ((spread as f32 - t[42]) / 10. + 19.5).clamp(0., 39.);
                for (k, p) in t[2..42].iter_mut().enumerate() {
                    *p += (1. - (bin - k as f32).abs()).max(0.) / n as f32;
                }
            }
            actions.push((a.observation, t));
        }
        Ok(Self::from_parts(actions, gaps))
    }

    pub(super) fn from_parts(actions: Vec<(Observation, [f32; 43])>, gaps: [f32; 6]) -> Self {
        let mut signature = Sha256::new();
        signature.update(b"searched-field");
        let mut packed = Vec::new();
        for (obs, target) in &actions {
            packed.clear();
            obs.pack(&mut packed);
            signature.update(&packed);
            for v in target {
                signature.update(v.to_le_bytes());
            }
        }
        for v in gaps {
            signature.update(v.to_le_bytes());
        }
        Self {
            actions,
            gaps,
            signature: signature.finalize().into(),
        }
    }
}

#[derive(Default)]
struct ShardTargets {
    fields: HashMap<Id, Arc<Field>>,
    exact: HashMap<Id, (i32, i32)>,
}

pub(super) struct Targets {
    lex: Kwg,
    klv: Klv,
    cached: HashMap<String, Arc<ShardTargets>>,
    active: ShardTargets,
}

impl Targets {
    pub(super) fn new(k: &Path, l: &Path) -> Result<Self> {
        ensure!(factual::digest(k)? == factual::GRAPH);
        let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
        lex.word_map();
        Ok(Self {
            lex,
            klv: Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?,
            cached: HashMap::new(),
            active: ShardTargets::default(),
        })
    }

    pub(super) fn refresh(
        &mut self,
        path: &Path,
        hash: &str,
        arm: &str,
        excluded: &Excluded,
    ) -> Result<()> {
        let catalog = stream_siblings::Catalog::open(path, hash, "train")?;
        self.read_catalog(catalog, arm, excluded)
    }

    pub(super) fn read_catalog(
        &mut self,
        catalog: stream_siblings::Catalog,
        arm: &str,
        excluded: &Excluded,
    ) -> Result<()> {
        let mut active = ShardTargets::default();
        let mut cache = HashMap::new();
        for shard in catalog
            .shards
            .iter()
            .filter(|s| arm == "all" || s.source() == arm)
        {
            let digest = shard.digest().to_owned();
            let data = if let Some(data) = self.cached.get(&digest) {
                Arc::clone(data)
            } else {
                let mut data = ShardTargets::default();
                for f in shard.read(&self.lex, &self.klv, &excluded.seeds, &mut HashSet::new())? {
                    if excluded.ids.binary_search(&f.identity).is_ok() {
                        continue;
                    }
                    let key = (f.seed, f.identity);
                    ensure!(data.fields.insert(key, Arc::new(Field::new(f)?)).is_none());
                }
                for r in
                    shard.read_proof_overlays(&self.lex, &excluded.seeds, &mut HashSet::new())?
                {
                    if let Some(spread) = r.conditional_exact_spread {
                        ensure!(r.proof_ply.is_some() && r.proof_ply >= Some(r.ply));
                        ensure!(
                            data.exact
                                .insert((r.seed, r.identity), (i32::from(r.factual_spread), spread))
                                .is_none()
                        );
                    }
                }
                Arc::new(data)
            };
            for (&key, f) in &data.fields {
                ensure!(active.fields.insert(key, Arc::clone(f)).is_none());
            }
            for (&key, &v) in &data.exact {
                ensure!(active.exact.insert(key, v).is_none());
            }
            cache.insert(digest, data);
        }
        self.active = active;
        self.cached = cache;
        Ok(())
    }
    pub(super) fn field(&self, r: &Sample) -> Option<&Field> {
        self.active.fields.get(&(r.seed, r.id)).map(Arc::as_ref)
    }
    pub(super) fn proof(&self, r: &Sample) -> Result<Option<i32>> {
        if let Some(&(played, optimal)) = self.active.exact.get(&(r.seed, r.id)) {
            ensure!(
                played as f32 == r.label[2],
                "proof and factual outcome differ on the played trajectory"
            );
            return Ok(Some(optimal));
        }
        Ok(None)
    }
}

pub(super) struct FieldBatch {
    pub(super) obs: Vec<Observation>,
    pub(super) labels: Vec<[f32; 43]>,
    pub(super) gaps: Vec<[f32; 6]>,
    pub(super) widths: Vec<u8>,
}

pub(super) fn field_batch(fields: &[(&Field, bool)]) -> FieldBatch {
    let mut obs = Vec::with_capacity(4 * fields.len());
    let mut labels = Vec::with_capacity(4 * fields.len());
    let mut gaps = Vec::with_capacity(fields.len());
    let mut widths = Vec::with_capacity(fields.len());
    for &(field, tr) in fields {
        widths.push(field.actions.len() as u8);
        for i in 0..4 {
            // Padded rows have zero scalar and spatial gradient.
            let (x, t) = &field.actions[if i < field.actions.len() { i } else { 0 }];
            obs.push(if tr { x.transposed() } else { x.clone() });
            labels.push(*t);
        }
        gaps.push(field.gaps);
    }
    FieldBatch {
        obs,
        labels,
        gaps,
        widths,
    }
}

pub(super) fn train_fields(
    net: &mut Model,
    opt: &mut crab_inference::lane::Optimizer,
    fields: &[(&Field, bool)],
    lr: f32,
) -> Result<(usize, usize)> {
    let FieldBatch {
        obs,
        labels,
        gaps,
        widths,
    } = field_batch(fields);
    net.train_confirmed_gaps(
        opt,
        &obs,
        &labels,
        &vec![[255; 900]; obs.len()],
        &gaps,
        &widths,
        lr,
    )
    .map_err(anyhow::Error::msg)?;
    Ok((
        gaps.iter().flatten().filter(|g| **g != 0.).count(),
        widths.iter().map(|&n| usize::from(n)).sum(),
    ))
}
