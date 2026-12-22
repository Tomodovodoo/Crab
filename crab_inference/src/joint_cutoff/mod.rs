//! Query one bank of public afterboard keys and values from sampled private states.
use crate::fixture::Rng;
use crab_core::{player::cutoff::joint::JointLeaf, referee::DISTRIBUTION};
use cudarc::driver::*;
use std::sync::Arc;

mod model;
pub use model::{BoardBank, JointModel};

type Res<T> = Result<T, String>;
type Buf = CudaSlice<f32>;
const FEATURES: usize = 93;
const CHANNELS: usize = 32;
const WEIGHTS: usize = FEATURES * CHANNELS + 10;
fn err(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}
fn warps(n: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n as u32, 1, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    }
}
fn threads(n: usize) -> LaunchConfig {
    LaunchConfig::for_num_elems(n as u32)
}

pub fn private_inputs(leaf: &JointLeaf) -> [f32; FEATURES] {
    assert_eq!(leaf.present, [1, 1]);
    let mut out = [0.; FEATURES];
    let next = usize::from(leaf.next);
    let sign = if next == 0 { 1. } else { -1. };
    for (role, rack) in [&leaf.kept[next], &leaf.kept[1 - next], &leaf.unseen]
        .into_iter()
        .enumerate()
    {
        for (tile, &count) in rack.iter().enumerate() {
            out[28 * role + tile] = f32::from(count) / f32::from(DISTRIBUTION[tile]).sqrt();
        }
        out[28 * role + 27] = 1.;
    }
    out[84..].copy_from_slice(&[
        leaf.scores[next] as f32 / 400.,
        leaf.scores[1 - next] as f32 / 400.,
        f32::from(leaf.bag) / 86.,
        f32::from(leaf.bag % 2),
        f32::from(leaf.kept[next].iter().sum::<u8>()) / 7.,
        f32::from(leaf.scoreless) / 6.,
        sign * leaf.baseline as f32 / 100.,
        ((leaf.scores[next] - leaf.scores[1 - next]) as f32 / 32.).tanh(),
        1.,
    ]);
    out
}
pub fn native_log_odds(leaf: &JointLeaf) -> f32 {
    let [bias, slope] = leaf.calibration();
    (bias + slope * leaf.baseline / 50.) as f32
}

/// Next-player order throughout. The first two 27-letter vectors also
/// multiply both directional cross-checks in the joint spatial stem.
fn stem_context(input: &[f32; FEATURES]) -> [f32; 64] {
    let mut ctx = [0.; 64];
    ctx[..27].copy_from_slice(&input[..27]);
    ctx[27..54].copy_from_slice(&input[28..55]);
    ctx[54..63].copy_from_slice(&input[84..93]);
    ctx[63] = ctx[27..54]
        .iter()
        .zip(DISTRIBUTION)
        .map(|(&v, count)| (v * f32::from(count).sqrt()).round())
        .sum::<f32>()
        / 7.;
    ctx
}

/// Labels and model outputs are from the next mover's perspective at either horizon.
pub fn target(leaf: &JointLeaf, mean_terminal_spread: f64, mean_root_mp: f64) -> [f32; 3] {
    let margin = ((mean_terminal_spread - leaf.baseline) / 32.) as f32;
    let mp = mean_root_mp as f32;
    let odds = native_log_odds(leaf);
    if leaf.next == 0 {
        [margin, mp, odds]
    } else {
        [-margin, 1. - mp, -odds]
    }
}
pub fn root_mp(leaf: &JointLeaf, shift: f32) -> f32 {
    let shift = if leaf.next == 0 { shift } else { -shift };
    1. / (1. + (-native_log_odds(leaf) - shift).exp())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conditioning {
    Attention,
    Film,
}
pub struct Head {
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    mode: Conditioning,
    weights: Buf,
    m: Buf,
    v: Buf,
    step: i32,
}
pub struct Readout {
    boards: CudaSlice<i32>,
    inputs: Buf,
    tokens: Buf,
    prob: Buf,
    pooled: Buf,
    pred: Buf,
    rows: usize,
}
macro_rules! kernel {
    ($s:expr,$name:literal,$cfg:expr,$($a:expr),+) => {{
        let config = $cfg;
        let f=$s.module.load_function($name).map_err(err)?;
        let mut call=$s.stream.launch_builder(&f);
        $(let arg=$a; call.arg(arg);)+
        unsafe { call.launch(config) }.map_err(err)?;
    }};
}
impl Head {
    fn pool_offset(&self, inputs: &Buf, rows: usize, width: usize) -> Res<Buf> {
        let weights = self.weights.slice(WEIGHTS..);
        let mut offset = unsafe { self.stream.alloc::<f32>(rows * width) }.map_err(err)?;
        kernel!(
            self,
            "pool_offset",
            threads(offset.len()),
            &(rows as i32),
            &(width as i32),
            inputs,
            &weights,
            &mut offset
        );
        Ok(offset)
    }
    fn learn_pool(
        &mut self,
        inputs: &Buf,
        derivative: &Buf,
        rows: usize,
        width: usize,
        lr: f32,
        scale: f32,
    ) -> Res<()> {
        let mut grad = unsafe { self.stream.alloc::<f32>(27 * width) }.map_err(err)?;
        kernel!(
            self,
            "pool_weight_grad",
            threads(grad.len()),
            &(rows as i32),
            &(width as i32),
            inputs,
            derivative,
            &mut grad
        );
        let mut weights = self.weights.slice_mut(WEIGHTS..);
        let mut m = self.m.slice_mut(WEIGHTS..);
        let mut v = self.v.slice_mut(WEIGHTS..);
        kernel!(
            self,
            "update",
            threads(grad.len()),
            &(grad.len() as i32),
            &lr,
            &(1. / (1. - 0.9f32.powi(self.step))),
            &(1. / (1. - 0.999f32.powi(self.step))),
            &(1. / scale),
            &grad,
            &mut weights,
            &mut m,
            &mut v
        );
        Ok(())
    }
    pub fn new(stream: Arc<CudaStream>, mode: Conditioning, seed: u64) -> Res<Self> {
        Self::with_pool_width(stream, mode, seed, 0)
    }
    fn with_pool_width(
        stream: Arc<CudaStream>,
        mode: Conditioning,
        seed: u64,
        width: usize,
    ) -> Res<Self> {
        let ptx = cudarc::nvrtc::compile_ptx(include_str!("kernels.cu")).map_err(err)?;
        let module = stream.context().load_module(ptx).map_err(err)?;
        let mut rng = Rng::new(seed);
        let mut init: Vec<_> = (0..FEATURES * CHANNELS)
            .map(|_| ((rng.next() >> 40) as f32 / 8388608. - 1.) * 0.2)
            .collect();
        init.extend([0.25; 8]);
        init.extend([0.; 2]);
        init.extend((0..27 * width).map(|_| ((rng.next() >> 40) as f32 / 8388608. - 1.) * 0.2));
        let weights = stream.clone_htod(&init).map_err(err)?;
        let m = stream.alloc_zeros(init.len()).map_err(err)?;
        let v = stream.alloc_zeros(init.len()).map_err(err)?;
        Ok(Self {
            stream,
            module,
            mode,
            weights,
            m,
            v,
            step: 0,
        })
    }
    /// Projected public bank uses [board, square, 16 keys + 16 values].
    pub fn forward(&self, z: &Buf, indices: &[i32], inputs: &[[f32; FEATURES]]) -> Res<Readout> {
        let rows = indices.len();
        if rows == 0
            || rows > 65536
            || inputs.len() != rows
            || z.len() % (225 * 32) != 0
            || !indices
                .iter()
                .all(|&i| i >= 0 && (i as usize) < z.len() / (225 * 32))
        {
            return Err("invalid joint query batch".into());
        }
        let mode = i32::from(self.mode == Conditioning::Film);
        let boards = self.stream.clone_htod(indices).map_err(err)?;
        let inputs = self.stream.clone_htod(inputs.as_flattened()).map_err(err)?;
        let alloc = |n| unsafe { self.stream.alloc::<f32>(n) }.map_err(err);
        let mut tokens = alloc(rows * 4 * 32)?;
        let mut prob = alloc(rows * 4 * 225)?;
        let mut pooled = alloc(rows * 4 * 2)?;
        let mut pred = alloc(rows * 2)?;
        kernel!(
            self,
            "project",
            warps(rows * 4),
            &inputs,
            &self.weights,
            &mut tokens
        );
        kernel!(
            self,
            "attend",
            warps(rows * 4),
            &mode,
            &boards,
            z,
            &tokens,
            &mut prob,
            &mut pooled
        );
        kernel!(
            self,
            "combine",
            threads(rows * 2),
            &(rows as i32),
            &pooled,
            &self.weights,
            &mut pred
        );
        Ok(Readout {
            boards,
            inputs,
            tokens,
            prob,
            pooled,
            pred,
            rows,
        })
    }
    pub fn predictions(&self, readout: &Readout) -> Res<Vec<f32>> {
        self.stream.clone_dtoh(&readout.pred).map_err(err)
    }
    fn gradients(&self, z: &Buf, r: &Readout, dy: &Buf) -> Res<(Buf, Buf)> {
        let mode = i32::from(self.mode == Conditioning::Film);
        let mut dz = self.stream.alloc_zeros(z.len()).map_err(err)?;
        let mut dt = unsafe { self.stream.alloc::<f32>(r.tokens.len()) }.map_err(err)?;
        let mut dw = unsafe { self.stream.alloc::<f32>(WEIGHTS) }.map_err(err)?;
        kernel!(
            self,
            "attend_grad",
            warps(r.rows * 4),
            &mode,
            &r.boards,
            z,
            &r.tokens,
            &r.prob,
            &r.pooled,
            dy,
            &self.weights,
            &mut dz,
            &mut dt
        );
        kernel!(
            self,
            "project_grad",
            warps(FEATURES),
            &(r.rows as i32),
            &r.inputs,
            &dt,
            &mut dw
        );
        kernel!(
            self,
            "combine_grad",
            warps(10),
            &(r.rows as i32),
            &r.pooled,
            dy,
            &mut dw
        );
        Ok((dz, dw))
    }
    pub fn train(
        &mut self,
        z: &Buf,
        r: Readout,
        target: &[[f32; 3]],
        lr: f32,
        scale: f32,
    ) -> Res<Buf> {
        if target.len() != r.rows
            || r.rows % 2 != 0
            || !(lr.is_finite() && lr > 0. && scale.is_finite() && scale > 0.)
            || !target
                .iter()
                .all(|t| t.iter().all(|x| x.is_finite()) && (0. ..=1.).contains(&t[1]))
        {
            return Err("invalid joint training batch".into());
        }
        let labels = self.stream.clone_htod(target.as_flattened()).map_err(err)?;
        let mut dy = unsafe { self.stream.alloc::<f32>(r.pred.len()) }.map_err(err)?;
        kernel!(
            self,
            "loss_grad",
            threads(r.rows),
            &(r.rows as i32),
            &scale,
            &labels,
            &r.pred,
            &mut dy
        );
        let (dz, dw) = self.gradients(z, &r, &dy)?;
        self.step += 1;
        kernel!(
            self,
            "update",
            threads(dw.len()),
            &(dw.len() as i32),
            &lr,
            &(1. / (1. - 0.9f32.powi(self.step))),
            &(1. / (1. - 0.999f32.powi(self.step))),
            &(1. / scale),
            &dw,
            &mut self.weights,
            &mut self.m,
            &mut self.v
        );
        Ok(dz)
    }
}

#[cfg(test)]
mod reference;
