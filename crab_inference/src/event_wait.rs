use cudarc::driver::CudaEvent;
use std::{
    sync::{
        Arc,
        mpsc::{self, Receiver, Sender},
    },
    time::Instant,
};

type Res<T> = Result<T, String>;
fn err(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

pub(crate) type Notice = Receiver<Res<()>>;
struct Job {
    event: Arc<CudaEvent>,
    reply: Sender<Res<()>>,
    #[cfg(feature = "search-profile")]
    queued: Instant,
}

/// The helper blocks in cuEventSynchronize. A deadline releases the search thread
/// while the event and reply keep the old submission alive until completion.
pub(crate) struct Waiter(Sender<Job>);

impl Waiter {
    pub(crate) fn start() -> Res<Self> {
        let (tx, rx) = mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("crab-cuda-completion".into())
            .spawn(move || {
                for job in rx {
                    #[cfg(feature = "search-profile")]
                    crab_core::search_profile::event_queue(job.queued);
                    let result = {
                        crab_core::profile_scope!(Device, WaitEvent);
                        job.event.synchronize().map_err(err)
                    };
                    let _ = job.reply.send(result);
                }
            })
            .map_err(err)?;
        Ok(Self(tx))
    }

    pub(crate) fn wait(
        &self,
        done: &Arc<CudaEvent>,
        notice: &mut Option<Notice>,
        until: Instant,
    ) -> Res<bool> {
        if notice.is_none() {
            let (tx, rx) = mpsc::channel();
            self.0
                .send(Job {
                    event: Arc::clone(done),
                    reply: tx,
                    #[cfg(feature = "search-profile")]
                    queued: Instant::now(),
                })
                .map_err(err)?;
            *notice = Some(rx);
        }
        match notice
            .as_ref()
            .unwrap()
            .recv_timeout(until.saturating_duration_since(Instant::now()))
        {
            Ok(result) => {
                *notice = None;
                result.map(|_| Instant::now() <= until)
            }
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(false),
            Err(e) => Err(err(e)),
        }
    }
}
