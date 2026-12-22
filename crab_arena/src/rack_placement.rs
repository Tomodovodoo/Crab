use anyhow::{Result, ensure};
use crab_arena::{factual::Input, searched_root::root_input};
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{Kwg, Prepared},
    player::{
        Candidate, Choice, View,
        cutoff::{self, Allocation, Evaluation, RolloutSchedule},
        searched_settlement::Deals,
    },
};
use crab_inference::{
    searched_reply::Query,
    spatial::{
        Precision,
        rack_bank::{RackCritic, private_query},
    },
};
use std::{
    path::Path,
    sync::{
        Arc, OnceLock,
        mpsc::{self, SyncSender, TrySendError},
    },
    thread,
    time::Instant,
};

type Cells = [[u32; 3]; 225];
struct Work {
    cells: Vec<Cells>,
    contexts: Vec<[f32; 128]>,
    racks: Vec<Rack>,
    ready: Arc<cutoff::RootEstimate>,
    finished: mpsc::Sender<()>,
    until: Instant,
}
pub struct RootWorker {
    jobs: Option<SyncSender<Work>>,
    worker: Option<thread::JoinHandle<()>>,
    error: Arc<OnceLock<String>>,
}
impl Drop for RootWorker {
    fn drop(&mut self) {
        drop(self.jobs.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
impl RootWorker {
    pub fn start(weights: &Path) -> Result<Self> {
        let path = weights.to_owned();
        let (send, recv) = mpsc::sync_channel::<Work>(1);
        let (init, started) = mpsc::sync_channel(0);
        let error = Arc::new(OnceLock::new());
        let fatal = error.clone();
        let worker = thread::Builder::new()
            .name("rack-critic".into())
            .spawn(move || {
                let (model, blind) = match RackCritic::load(&path, Precision::F16) {
                    Ok(x) => x,
                    Err(e) => {
                        let _ = init.send(Err(e));
                        return;
                    }
                };
                if init.send(Ok(())).is_err() {
                    return;
                }
                for job in recv {
                    if Instant::now() >= job.until {
                        let _ = job.finished.send(());
                        continue;
                    }
                    let (inputs, masks): (Vec<_>, Vec<_>) = job
                        .contexts
                        .iter()
                        .flat_map(|c| job.racks.iter().map(move |r| private_query(*c, r, blind)))
                        .unzip();
                    if Instant::now() >= job.until {
                        let _ = job.finished.send(());
                        continue;
                    }
                    match model.predict_rows(&job.cells, &inputs, &masks) {
                        Ok(y) if y.iter().all(|p| p.is_finite()) => {
                            let r = job.racks.len();
                            let priors = y
                                .chunks_exact(2 * r)
                                .map(|chunk| {
                                    chunk
                                        .chunks_exact(2)
                                        .map(|p| 1. / (1. + (-p[0]).exp()))
                                        .sum::<f32>()
                                        / r as f32
                                })
                                .collect();
                            let arrived = Instant::now();
                            if arrived < job.until {
                                let _ = job.ready.points.set((arrived, priors));
                            }
                        }
                        other => {
                            let _ = fatal
                                .set(other.err().unwrap_or_else(|| "nonfinite prediction".into()));
                            break;
                        }
                    }
                    let _ = job.finished.send(());
                }
            })?;
        started.recv()?.map_err(anyhow::Error::msg)?;
        Ok(Self {
            jobs: Some(send),
            worker: Some(worker),
            error,
        })
    }
    fn submit(
        &self,
        lex: &Kwg,
        v: &View,
        field: &[Candidate],
        seed: u64,
        until: Instant,
        ready: Arc<cutoff::RootEstimate>,
    ) -> Result<Option<mpsc::Receiver<()>>> {
        if let Some(e) = self.error.get() {
            anyhow::bail!("rack worker: {e}");
        }
        if Instant::now() >= until {
            return Ok(None);
        }
        let bag = v.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - v.opponent_rack_size;
        let input = Input {
            board: v.board,
            rack: v.rack,
            unseen: v.unseen,
            bag: bag.try_into()?,
            opponent_count: v.opponent_rack_size.try_into()?,
            scoreless: v.scoreless,
            scores: [v.scores[0].try_into()?, v.scores[1].try_into()?],
        };
        let mut cells = Vec::with_capacity(field.len());
        let mut contexts = Vec::with_capacity(field.len());
        for c in field {
            let (board, context, _) = root_input(&input, c.action, c.score)?;
            cells.push(Query::public_cells(&Prepared::new(lex, &board), &board));
            contexts.push(context);
        }
        let deals = Deals::new(lex, v);
        let racks = (0..64)
            .map(|j| {
                deals
                    .sample((seed ^ 0x5f922d3a9171).wrapping_add(j))
                    .responder
            })
            .collect();
        if Instant::now() >= until {
            return Ok(None);
        }
        let (finished, receipt) = mpsc::channel();
        match self.jobs.as_ref().unwrap().try_send(Work {
            cells,
            contexts,
            racks,
            ready,
            finished,
            until,
        }) {
            Ok(()) => Ok(Some(receipt)),
            Err(TrySendError::Full(_)) => Ok(None),
            Err(TrySendError::Disconnected(_)) => anyhow::bail!("rack worker disconnected"),
        }
    }
}
pub struct Placement {
    worker: Option<RootWorker>,
    pool: rayon::ThreadPool,
}
impl Placement {
    pub fn new(weights: Option<&Path>, threads: usize) -> Result<Self> {
        ensure!(threads > 0);
        Ok(Self {
            worker: weights.map(RootWorker::start).transpose()?,
            pool: rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()?,
        })
    }
    pub fn choose(
        &self,
        lex: &Kwg,
        klv: &Klv,
        view: &View,
        field: Vec<Candidate>,
        seed: u64,
        until: Instant,
    ) -> Result<(Choice, serde_json::Value)> {
        let start = Instant::now();
        let ready = Arc::new(cutoff::RootEstimate::default());
        let receipt = if let Some(worker) = &self.worker {
            worker.submit(lex, view, &field, seed, until, ready.clone())?
        } else {
            None
        };
        let choice = cutoff::search_batched(
            lex,
            klv,
            view,
            field,
            seed,
            until,
            u64::MAX,
            &self.pool,
            RolloutSchedule {
                batch_size: 64,
                total_plies: 4,
                allocation: Allocation::SuccessiveHalving,
            },
            Evaluation::ConcurrentRoot(&ready),
            |_, _| (),
            |_, _, _| unreachable!(),
        );
        // Charge a late CUDA batch to this move before the opponent clock starts.
        let sent = receipt.is_some();
        let completed = receipt.map(|done| done.recv()).transpose();
        if let Some(e) = self.worker.as_ref().and_then(|w| w.error.get()) {
            anyhow::bail!("rack worker: {e}");
        }
        completed?;
        Ok((
            choice,
            serde_json::json!({"sent":sent,"arrival_us":ready.points.get().map(|(at,_)|at.duration_since(start).as_micros()),"halving_cuts":ready.halving_cuts.load(std::sync::atomic::Ordering::Relaxed),"final_read":ready.final_read.load(std::sync::atomic::Ordering::Relaxed)}),
        ))
    }
}
