use super::*;
use crate::lane::PhysicalInput;

const ROWS: usize = 128;
const FIELD_BYTES: usize = 64 * (8 + 2 * (4 + PhysicalInput::BYTES));

pub struct AxialFields {
    packed: CudaSlice<u8>,
    count: usize,
}

impl Model {
    pub fn physical_axial(width: usize, blocks: usize, seed: u64) -> Res<Self> {
        Self::construct(width, blocks, seed, Architecture::PhysicalAxial)
    }

    pub fn axial_fields(&self, bytes: &[u8]) -> Res<AxialFields> {
        if self.kind != Architecture::PhysicalAxial
            || bytes.is_empty()
            || bytes.len() % FIELD_BYTES != 0
        {
            return Err("expected complete packed physical fields".into());
        }
        let packed = self.dev.stream.clone_htod(bytes).map_err(err)?;
        self.synchronize()?;
        Ok(AxialFields {
            packed,
            count: bytes.len() / FIELD_BYTES,
        })
    }

    fn axial_field(
        &self,
        fields: &AxialFields,
        field: usize,
        train: bool,
    ) -> Res<(Tape, Buf, Buf, Buf)> {
        if self.kind != Architecture::PhysicalAxial || field >= fields.count {
            return Err("invalid physical field".into());
        }
        let packed = &fields.packed;
        let field = field as i32;
        let rows = ROWS;
        let d = &self.dev;
        let mut cells = unsafe { d.stream.alloc::<u32>(rows * 675) }.map_err(err)?;
        let mut ctx = d.zeros(rows * 128)?;
        let mut physical = d.zeros(rows * 192)?;
        let mut target = d.zeros(rows)?;
        launch!(
            d,
            "axial_physical_gather",
            LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0
            },
            packed,
            &field,
            &mut cells,
            &mut ctx,
            &mut physical,
            &mut target
        );
        let (y, t) = self.forward_packed(&cells, &ctx, rows, train)?;
        let mut head = d.zeros(rows * 8)?;
        launch!(
            d,
            "axial_head_compact",
            threads(head.len()),
            &(head.len() as i32),
            &y,
            &mut head
        );
        Ok((t, head, physical, target))
    }

    pub fn train_axial_field(
        &mut self,
        opt: &mut Optimizer,
        fields: &AxialFields,
        field: usize,
        lr: f32,
    ) -> Res<()> {
        let grads = self.axial_gradients(fields, field)?;
        self.update(opt, &grads, lr)
    }

    fn axial_gradients(&self, fields: &AxialFields, field: usize) -> Res<Vec<Buf>> {
        let (t, y, ctx, target) = self.axial_field(fields, field, true)?;
        let d = &self.dev;
        let mut grad = d.zeros(ROWS * 8)?;
        launch!(
            d,
            "physical_loss",
            threads(ROWS),
            &(ROWS as i32),
            &1i32,
            &y,
            &ctx,
            &target,
            &mut grad
        );
        launch!(
            d,
            "physical_field_gradient",
            warps(1),
            &(ROWS as i32),
            &1i32,
            &8f32,
            &y,
            &ctx,
            &target,
            &mut grad
        );
        let mut dy = unsafe { d.stream.alloc::<u16>(ROWS * OUTPUT) }.map_err(err)?;
        launch!(
            d,
            "axial_head_grad",
            threads(dy.len()),
            &(dy.len() as i32),
            &grad,
            &mut dy
        );
        let mut grads = self.backward_device(t, dy, true)?;
        for g in &mut grads {
            launch!(d, "axial_unscale", threads(g.len()), &(g.len() as i32), g);
        }
        Ok(grads)
    }

    pub fn axial_gradient_dump(&self, fields: &AxialFields, path: &Path) -> Res<()> {
        let mut raw = Vec::new();
        for g in self.axial_gradients(fields, 0)? {
            raw.extend(
                self.dev
                    .read(&g)?
                    .into_iter()
                    .flat_map(|v| (v / 128.).to_le_bytes()),
            );
        }
        fs::write(path, raw).map_err(err)
    }

    pub fn predict_axial_field(&self, fields: &AxialFields, field: usize) -> Res<Vec<f32>> {
        let (_, y, ctx, _) = self.axial_field(fields, field, false)?;
        self.axial_forecast(&y, &ctx, ROWS)
    }

    fn axial_forecast(&self, y: &Buf, ctx: &Buf, rows: usize) -> Res<Vec<f32>> {
        let d = &self.dev;
        let mut out = d.zeros(rows * 4)?;
        launch!(
            d,
            "physical_forecast",
            threads(rows),
            &(rows as i32),
            &1i32,
            y,
            ctx,
            &mut out
        );
        d.read(&out)
    }
}
