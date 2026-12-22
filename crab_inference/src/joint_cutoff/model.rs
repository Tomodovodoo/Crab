use super::*;
use crate::spatial::{Net, Precision, Spec};
use std::{fs, io::Write, path::Path};

/// A device-resident public board bank associated with this model's current weights.
/// The borrow prevents training while cached keys and values are in use.
pub struct BoardBank<'a> {
    head: &'a Head,
    channels: Buf,
}
impl BoardBank<'_> {
    pub fn query(&self, index: &[i32], inputs: &[[f32; FEATURES]]) -> Res<Vec<f32>> {
        let r = self.head.forward(&self.channels, index, inputs)?;
        self.head.predictions(&r)
    }
}
pub struct JointModel {
    trunk: Net,
    head: Head,
}
impl JointModel {
    fn supported(spec: &Spec) -> bool {
        (spec.public || (spec.square && !spec.lane))
            && matches!(spec.head, crate::spatial::Head::Channels)
    }
    pub fn new(spec: &str, mode: Conditioning, seed: u64, precision: Precision) -> Res<Self> {
        let spec = Spec::parse(spec)?;
        if !Self::supported(&spec) {
            return Err("joint model requires public or square stem and channels readout".into());
        }
        let trunk = Net::new(&spec, seed, precision)?;
        let head = Head::with_pool_width(
            trunk.stream().clone(),
            mode,
            seed ^ 0xe2938b72,
            if spec.square { spec.width } else { 0 },
        )?;
        Ok(Self { trunk, head })
    }
    pub fn parameters(&self) -> usize {
        self.trunk.spec().parameters() + self.head.weights.len()
    }
    fn encode(
        &self,
        cells: &[[[u32; 3]; 225]],
        context: Buf,
    ) -> Res<(Buf, crate::spatial::Encoded)> {
        if cells.is_empty() || cells.len() > 512 {
            return Err("expected 1..512 public boards".into());
        }
        let stream = self.trunk.stream();
        let input = stream
            .clone_htod(cells.as_flattened().as_flattened())
            .map_err(err)?;
        self.trunk.encode(&input, context, cells.len())
    }
    pub fn reusable_board_bank(&self) -> bool {
        self.trunk.spec().public
    }
    pub fn bank(&self, cells: &[[[u32; 3]; 225]]) -> Res<BoardBank<'_>> {
        if !self.reusable_board_bank() {
            return Err("private-conditioned encodings depend on the entire query".into());
        }
        let context = self
            .trunk
            .stream()
            .alloc_zeros(cells.len() * 64)
            .map_err(err)?;
        let (channels, _tape) = self.encode(cells, context)?;
        Ok(BoardBank {
            head: &self.head,
            channels,
        })
    }
    fn encode_queries(
        &self,
        cells: &[[[u32; 3]; 225]],
        index: &[i32],
        inputs: &[[f32; FEATURES]],
    ) -> Res<(Buf, crate::spatial::Encoded, Vec<i32>)> {
        let stream = self.trunk.stream();
        if self.reusable_board_bank() {
            let context = stream.alloc_zeros(cells.len() * 64).map_err(err)?;
            let (z, tape) = self.encode(cells, context)?;
            return Ok((z, tape, index.to_vec()));
        }
        if index.len() != inputs.len() || !(1..=512).contains(&index.len()) {
            return Err("expected 1..512 full-state queries".into());
        }
        let expanded = index
            .iter()
            .map(|&i| cells.get(i as usize).copied().ok_or("invalid board index"))
            .collect::<Result<Vec<_>, _>>()?;
        let ctx: Vec<_> = inputs.iter().map(stem_context).collect();
        let context = stream.clone_htod(ctx.as_flattened()).map_err(err)?;
        let input = stream
            .clone_htod(expanded.as_flattened().as_flattened())
            .map_err(err)?;
        let private = stream.clone_htod(inputs.as_flattened()).map_err(err)?;
        let offset = self
            .head
            .pool_offset(&private, inputs.len(), self.trunk.spec().width)?;
        let (z, tape) =
            self.trunk
                .encode_with_stem_offset(&input, context, &offset, inputs.len())?;
        Ok((z, tape, (0..index.len() as i32).collect()))
    }
    pub fn predict(
        &self,
        cells: &[[[u32; 3]; 225]],
        index: &[i32],
        inputs: &[[f32; FEATURES]],
    ) -> Res<Vec<f32>> {
        let (z, tape, map) = self.encode_queries(cells, index, inputs)?;
        drop(tape);
        let r = self.head.forward(&z, &map, inputs)?;
        self.head.predictions(&r)
    }
    pub fn train(
        &mut self,
        cells: &[[[u32; 3]; 225]],
        index: &[i32],
        inputs: &[[f32; FEATURES]],
        target: &[[f32; 3]],
        lr: f32,
    ) -> Res<()> {
        let (z, tape, map) = self.encode_queries(cells, index, inputs)?;
        let r = self.head.forward(&z, &map, inputs)?;
        let dz = self
            .head
            .train(&z, r, target, lr, self.trunk.derivative_scale())?;
        if self.reusable_board_bank() {
            self.trunk.learn(tape, &dz, lr)
        } else {
            let gradient = self.trunk.learn_with_stem_offset(tape, &dz, lr)?;
            let private = self
                .trunk
                .stream()
                .clone_htod(inputs.as_flattened())
                .map_err(err)?;
            self.head.learn_pool(
                &private,
                &gradient,
                inputs.len(),
                self.trunk.spec().width,
                lr,
                self.trunk.derivative_scale(),
            )
        }
    }
    pub fn synchronize(&self) -> Res<()> {
        self.trunk.synchronize()
    }
    /// One checkpoint covers the public trunk and private readout for arena hashing.
    pub fn save(&self, path: &Path) -> Res<()> {
        let trunk = tempfile::NamedTempFile::new().map_err(err)?;
        self.trunk.save(trunk.path())?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut out = tempfile::NamedTempFile::new_in(parent).map_err(err)?;
        out.write_all(b"CRABJC02").map_err(err)?;
        out.write_all(&(self.head.weights.len() as u32).to_le_bytes())
            .map_err(err)?;
        out.write_all(&[u8::from(self.head.mode == Conditioning::Film)])
            .map_err(err)?;
        let weights = self
            .head
            .stream
            .clone_dtoh(&self.head.weights)
            .map_err(err)?;
        self.synchronize()?;
        if !weights.iter().all(|w| w.is_finite()) {
            return Err("nonfinite private head".into());
        }
        let bytes: Vec<_> = weights.into_iter().flat_map(f32::to_le_bytes).collect();
        out.write_all(&bytes).map_err(err)?;
        std::io::copy(&mut fs::File::open(trunk.path()).map_err(err)?, &mut out).map_err(err)?;
        out.persist(path).map_err(err)?;
        Ok(())
    }
    pub fn load(path: &Path, precision: Precision) -> Res<Self> {
        let bytes = fs::read(path).map_err(err)?;
        let (start, count) = if bytes.starts_with(b"CRABJC01") {
            (9, WEIGHTS)
        } else if bytes.starts_with(b"CRABJC02") && bytes.len() >= 13 {
            (
                13,
                u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            )
        } else {
            return Err("invalid joint model".into());
        };
        if !(WEIGHTS..=WEIGHTS + 27 * 512).contains(&count) || bytes.len() <= start + 4 * count {
            return Err("invalid joint model weight count".into());
        }
        let split = start + 4 * count;
        let mode = match bytes[start - 1] {
            0 => Conditioning::Attention,
            1 => Conditioning::Film,
            _ => return Err("unknown private head".into()),
        };
        let weights = bytes[start..split]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        if !weights.iter().all(|w| w.is_finite()) {
            return Err("nonfinite private head".into());
        }
        let mut file = tempfile::NamedTempFile::new().map_err(err)?;
        file.write_all(&bytes[split..]).map_err(err)?;
        let trunk = Net::load(file.path(), precision)?;
        if !Self::supported(trunk.spec()) {
            return Err("invalid joint trunk".into());
        }
        let width = if trunk.spec().square {
            trunk.spec().width
        } else {
            0
        };
        if count != WEIGHTS + 27 * width {
            return Err("checkpoint stem and readout disagree".into());
        }
        let mut head = Head::with_pool_width(trunk.stream().clone(), mode, 0, width)?;
        head.stream
            .memcpy_htod(&weights, &mut head.weights)
            .map_err(err)?;
        Ok(Self { trunk, head })
    }
}
