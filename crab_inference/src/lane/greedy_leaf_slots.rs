use super::*;
#[derive(Clone, Debug, Default)]
pub struct SlotTiming {
    pub slot: usize,
    pub reuse_count: u64,
    pub completion_to_upload_us: u64,
    pub max_completion_to_upload_us: u64,
    pub compute_gap_count: u64,
    pub compute_gap_us: u64,
    pub max_compute_gap_us: u64,
}

pub(super) struct Clock {
    pub(super) stats: SlotTiming,
    upload: CudaEvent,
    start: CudaEvent,
    end: Arc<CudaEvent>,
    prior_compute: Option<Arc<CudaEvent>>,
    transfers: [CudaEvent; 2],
    current: usize,
    has_prior: bool,
    measured: bool,
}

impl Clock {
    pub(super) fn new(ctx: &Arc<CudaContext>, slot: usize) -> Res<Self> {
        let event = || {
            ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                .map_err(err)
        };
        Ok(Self {
            stats: SlotTiming {
                slot,
                ..SlotTiming::default()
            },
            upload: event()?,
            start: event()?,
            end: Arc::new(event()?),
            prior_compute: None,
            transfers: [event()?, event()?],
            current: 0,
            has_prior: false,
            measured: false,
        })
    }
    pub(super) fn begin_turn(&mut self) {
        self.stats = SlotTiming {
            slot: self.stats.slot,
            ..SlotTiming::default()
        };
        self.prior_compute = None;
        self.has_prior = false;
        self.measured = false;
    }
    pub(super) fn upload(&mut self, stream: &CudaStream) -> Res<()> {
        self.current ^= 1;
        self.upload.record(stream).map_err(err)
    }
    pub(super) fn start(
        &mut self,
        stream: &CudaStream,
        previous: &mut Option<Arc<CudaEvent>>,
    ) -> Res<()> {
        self.prior_compute = previous.take();
        self.start.record(stream).map_err(err)
    }
    pub(super) fn end(
        &mut self,
        stream: &CudaStream,
        previous: &mut Option<Arc<CudaEvent>>,
    ) -> Res<()> {
        // A different outstanding slot can still need this event for its interval.
        if Arc::strong_count(&self.end) > 1 {
            self.end = Arc::new(
                stream
                    .context()
                    .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                    .map_err(err)?,
            );
        }
        self.end.record(stream).map_err(err)?;
        *previous = Some(Arc::clone(&self.end));
        Ok(())
    }
    pub(super) fn downloaded(&mut self, stream: &CudaStream) -> Res<()> {
        self.transfers[self.current].record(stream).map_err(err)?;
        self.measured = true;
        Ok(())
    }
    pub(super) fn collected(&mut self) -> Res<()> {
        if !self.measured {
            return Ok(());
        }
        let micros = |a: &CudaEvent, b: &CudaEvent| -> Res<u64> {
            Ok((a.elapsed_ms(b).map_err(err)? * 1000.).round() as u64)
        };
        if self.has_prior {
            let us = micros(&self.transfers[self.current ^ 1], &self.upload)?;
            self.stats.reuse_count += 1;
            self.stats.completion_to_upload_us += us;
            self.stats.max_completion_to_upload_us = self.stats.max_completion_to_upload_us.max(us);
        }
        if let Some(prior) = self.prior_compute.take() {
            let us = micros(&prior, &self.start)?;
            self.stats.compute_gap_count += 1;
            self.stats.compute_gap_us += us;
            self.stats.max_compute_gap_us = self.stats.max_compute_gap_us.max(us);
        }
        self.has_prior = true;
        self.measured = false;
        Ok(())
    }
}
