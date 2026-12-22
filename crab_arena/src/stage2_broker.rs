//! Shared LeafV2 inference for fixed-work game workers.
//!
//! Enable the arena's `stage2` feature. Call `Broker::new(workers, batch)`
//! with a physical batch size of 128 or 256. Give one returned client to each
//! worker. On the CUDA owner thread, load one FP16 checkpoint, construct
//! `LeafSlots`, call `prime_workspace()`, then `broker.serve(&mut slots)`.
//! All clients of that broker use that checkpoint for their entire lifetime.
//!
//! Clients implement `greedy::Scorer<LeafCriticInput>`. Submit 1..=batch
//! leaves to client slot 0 or 1. Collect once per submission before reusing
//! the slot. Collection appends match points to the caller's vector in input
//! order, in the last mover's orientation. Reserve sufficient vector capacity
//! before submitting. A timed-out wait leaves the submission outstanding.
//! Queue timing must not change a fixed-work actor's selected worlds or moves.
//!
//! The broker keeps two device slots in flight (`serve_pipelined`) unless
//! CRAB_BROKER_PIPELINE is "0", which selects the serial broker for A/B tests.
//! Both give every request the same values.
//!
//! A scalar request that does not fit in the room left in a batch is split:
//! its leading rows complete that batch and the rest open the next one. A row's
//! value depends on the physical shape of its batch and on nothing else in it,
//! so a split request gets the values it would get whole at that shape.
//!
//! For a side job, set CRAB_SCORER_STOP_FILE to a unique absent path before launch.
//! Creating that file stops the broker before its next batch, after the batch
//! already on the device has been collected and answered.
//! Drop all clients to finish serving. A device error terminates the broker
//! and disconnects pending clients. The owner receives the device error.
//! The archived-board FP16 parity test compares direct and coalesced outputs
//! and checks the primed device workspace allocation counter.
use crab_core::player::cutoff::greedy::Scorer;
use crab_inference::spatial::leaf::{LeafCriticInput, LeafPrediction, LeafSlots};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::time::Instant;

type Res<T> = Result<T, String>;

/// CRAB_BROKER_STATS_FILE: rewrite batch count, mean fill and device time there
/// about every five seconds while serving, for live throughput tuning.
fn live_stats(histogram: &[u64], service: std::time::Duration, start: Instant) {
    use std::sync::Mutex;
    static PATH: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let Some(path) = PATH.get_or_init(|| std::env::var_os("CRAB_BROKER_STATS_FILE").map(Into::into)) else { return };
    let mut last = LAST.lock().unwrap();
    if last.is_some_and(|t| t.elapsed().as_secs() < 5) {
        return;
    }
    *last = Some(Instant::now());
    let batches: u64 = histogram.iter().sum();
    let rows: u64 = histogram.iter().enumerate().map(|(n, c)| n as u64 * c).sum();
    let full = histogram.last().copied().unwrap_or(0);
    let body = format!(
        "{{\"batches\":{batches},\"rows\":{rows},\"mean_rows\":{:.2},\"full_fraction\":{:.4},\"service_seconds\":{:.3},\"serve_seconds\":{:.3},\"rows_per_second\":{:.1}}}",
        rows as f64 / batches.max(1) as f64, full as f64 / batches.max(1) as f64, service.as_secs_f64(),
        start.elapsed().as_secs_f64(), rows as f64 / start.elapsed().as_secs_f64().max(1e-9));
    let _ = std::fs::write(path, body);
}

/// CRAB_BROKER_FILL_US: after the first request of a batch, keep collecting
/// for up to this long (or until the batch is full) before dispatch. Unset
/// keeps the original take-what-is-queued behaviour.
fn fill_window() -> Option<std::time::Duration> {
    static WINDOW: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *WINDOW.get_or_init(|| {
        std::env::var("CRAB_BROKER_FILL_US").ok().and_then(|v| v.parse::<u64>().ok())
            .filter(|&us| us > 0).map(std::time::Duration::from_micros)
    })
}

/// The broker overlaps two device slots unless CRAB_BROKER_PIPELINE is "0".
/// "0" selects the serial broker and is the A/B opt-out. The pipelined broker
/// forms the same batches and returns the same values; it dispatches the next
/// batch while the previous one computes. It needs no extra device memory:
/// `LeafSlots` already owns both output slots.
pub fn pipelined() -> bool {
    std::env::var("CRAB_BROKER_PIPELINE").as_deref() != Ok("0")
}

struct Packet<T> {
    rows: Vec<T>,
    values: Vec<f32>,
    predictions: Vec<LeafPrediction>,
}
struct Request<T> {
    packet: Packet<T>,
    reply: usize,
    purpose: Purpose,
    distribution: bool,
}
#[derive(Clone, Copy, Default)]
pub enum Purpose {
    #[default]
    Selection,
    PublicPrice,
    KeepPrice,
}
/// A request and the number of its leading rows that an earlier batch carries.
struct Open<T> {
    request: Request<T>,
    sent: usize,
}
/// One physical batch: the requests that end in it, in row order.
struct Batch<T> {
    requests: Vec<Request<T>>,
    /// Leading rows of the first request that the previous batch carried.
    /// Their values wait in the spill until this batch is answered.
    head: usize,
    /// Trailing rows that open the request the next batch finishes, and its purpose.
    tail: usize,
    tail_purpose: Purpose,
}
struct Slot<T> {
    packet: Option<Packet<T>>,
    rx: Receiver<Packet<T>>,
    reply: usize,
    active: bool,
}
pub struct Client<T> {
    tx: SyncSender<Request<T>>,
    slots: [Slot<T>; 2],
    batch: usize,
    pub purpose: Purpose,
    submitted_rows: u64,
}

pub struct Broker<T> {
    stop_file: Option<std::path::PathBuf>,
    rx: Receiver<Request<T>>,
    replies: Vec<SyncSender<Packet<T>>>,
    batch: usize,
}

/// A batch's service time runs from its dispatch to the end of its collection
/// and includes upload. The serial broker has one batch on the device at a
/// time, so its service intervals are disjoint and `service_seconds` is at
/// most `serve_seconds`. The pipelined broker dispatches a batch before it
/// collects the previous one, so consecutive intervals overlap and their sum
/// can approach twice `serve_seconds`; `no_device_request_fraction` then goes
/// negative (about -0.99 on a saturated producer). Read the two timing fields
/// as device occupancy only when `pipelined` is false.
#[derive(Debug, serde::Serialize)]
pub struct BrokerStats {
    /// Whether two device slots were in flight (the default) or the serial
    /// broker ran (CRAB_BROKER_PIPELINE=0).
    pub pipelined: bool,
    /// Index is the number of real rows in a physical batch.
    pub batches_by_rows: Vec<u64>,
    pub service_seconds: f64,
    pub serve_seconds: f64,
    pub no_device_request_fraction: f64,
    /// Each batch's service time apportioned by real rows within the batch.
    pub public_price_service_seconds: f64,
    pub keep_price_service_seconds: f64,
    pub public_price_rows: u64,
    pub keep_price_rows: u64,
}

/// Rows and apportioned service time of the two pricing purposes.
#[derive(Default)]
struct Priced {
    seconds: [f64; 2],
    rows: [u64; 2],
}

impl<T: Clone> Broker<T> {
    pub fn new(workers: usize, batch: usize) -> Res<(Self, Vec<Client<T>>)> {
        if workers == 0 || !matches!(batch, 128 | 256) {
            return Err("invalid worker count or device batch".into());
        }
        let (tx, rx) = mpsc::sync_channel(workers.checked_mul(2).ok_or("too many workers")?);
        let mut replies = Vec::new();
        let clients = (0..workers)
            .map(|_| Client {
                purpose: Purpose::Selection,
                submitted_rows: 0,
                tx: tx.clone(),
                batch,
                slots: std::array::from_fn(|_| {
                    let (tx, rx) = mpsc::sync_channel(1);
                    let reply = replies.len();
                    replies.push(tx);
                    Slot {
                        reply,
                        rx,
                        active: false,
                        packet: Some(Packet {
                            rows: Vec::with_capacity(batch),
                            values: Vec::with_capacity(batch),
                            predictions: Vec::new(),
                        }),
                    }
                }),
            })
            .collect();
        let stop_file = std::env::var_os("CRAB_SCORER_STOP_FILE").map(Into::into);
        Ok((Self { rx, batch, replies, stop_file }, clients))
    }

    /// Run on the CUDA owner thread after priming both physical slots.
    /// Dropping the receiver and outstanding response senders releases every waiter.
    pub fn serve(self, device: &mut impl Scorer<T>) -> Res<BrokerStats> {
        self.serve_with(device, |_, _| Err("device does not serve distributions".into()))
    }

    fn serve_with<D: Scorer<T>>(
        self,
        device: &mut D,
        predict: impl FnMut(&mut D, &[T]) -> Res<Vec<LeafPrediction>>,
    ) -> Res<BrokerStats> {
        self.serve_as(pipelined(), device, predict)
    }

    fn serve_as<D: Scorer<T>>(
        self,
        pipelined: bool,
        device: &mut D,
        predict: impl FnMut(&mut D, &[T]) -> Res<Vec<LeafPrediction>>,
    ) -> Res<BrokerStats> {
        if pipelined {
            return self.serve_pipelined(device, predict);
        }
        self.serve_serial(device, predict)
    }

    fn stats(pipelined: bool, histogram: Vec<u64>, service: std::time::Duration, start: Instant, priced: Priced) -> BrokerStats {
        let elapsed = start.elapsed().as_secs_f64();
        BrokerStats {
            pipelined,
            batches_by_rows: histogram,
            service_seconds: service.as_secs_f64(),
            serve_seconds: elapsed,
            no_device_request_fraction: 1. - service.as_secs_f64() / elapsed.max(f64::MIN_POSITIVE),
            public_price_service_seconds: priced.seconds[0],
            keep_price_service_seconds: priced.seconds[1],
            public_price_rows: priced.rows[0],
            keep_price_rows: priced.rows[1],
        }
    }

    /// Fill one physical batch, starting from `first`. A scalar request that does
    /// not fit in the room left is split: its leading rows complete this batch and
    /// the rest open the next one, so a busy queue gives full batches. `predict`
    /// answers a batch that holds a distribution request in one call, so such a
    /// batch takes no part of another request and gives none.
    fn gather(&self, first: Open<T>, rows: &mut Vec<T>, carry: &mut Option<Open<T>>) -> Batch<T> {
        rows.clear();
        rows.extend_from_slice(&first.request.packet.rows[first.sent..]);
        let mut distribution = first.request.distribution;
        let mut batch = Batch { requests: Vec::with_capacity(8), head: first.sent, tail: 0, tail_purpose: Purpose::Selection };
        batch.requests.push(first.request);
        let fill_until = fill_window().map(|w| Instant::now() + w);
        while rows.len() < self.batch {
            let next = match fill_until {
                Some(t) => self.rx.recv_timeout(t.saturating_duration_since(Instant::now())).ok(),
                None => self.rx.try_recv().ok(),
            };
            let Some(next) = next else { break };
            let room = self.batch - rows.len();
            let fits = next.packet.rows.len() <= room;
            let scalar = !distribution && !next.distribution;
            if fits && (scalar || batch.head == 0) {
                distribution |= next.distribution;
                rows.extend_from_slice(&next.packet.rows);
                batch.requests.push(next);
                continue;
            }
            let sent = if scalar && !fits { room } else { 0 };
            rows.extend_from_slice(&next.packet.rows[..sent]);
            batch.tail = sent;
            batch.tail_purpose = next.purpose;
            *carry = Some(Open { request: next, sent });
            break;
        }
        batch
    }

    /// Answer the requests that end in this batch, in request order, and charge
    /// its service time to the pricing purposes by real rows. Batches are answered
    /// in dispatch order, so `spill` holds the values of the first request's
    /// leading rows from the previous batch, and receives this batch's tail.
    fn reply(&self, batch: Batch<T>, values: &[f32], predictions: Option<&[LeafPrediction]>,
        duration: std::time::Duration, priced: &mut Priced, spill: &mut Vec<f32>) {
        let per_row = duration.as_secs_f64() / values.len() as f64;
        let mut charge = |purpose: Purpose, rows: usize| {
            let i = match purpose {
                Purpose::Selection => return,
                Purpose::PublicPrice => 0,
                Purpose::KeepPrice => 1,
            };
            priced.rows[i] += rows as u64;
            priced.seconds[i] += per_row * rows as f64;
        };
        let mut head = batch.head;
        let mut start = 0;
        for mut req in batch.requests {
            let end = start + req.packet.rows.len() - head;
            charge(req.purpose, end - start);
            if req.distribution {
                let p = predictions.expect("distribution batch");
                req.packet.predictions.extend_from_slice(&p[start..end]);
            } else {
                assert_eq!(spill.len(), head, "values of a split request's leading rows");
                req.packet.values.clear();
                req.packet.values.append(spill);
                req.packet.values.extend_from_slice(&values[start..end]);
            }
            let _ = self.replies[req.reply].send(req.packet);
            start = end;
            head = 0;
        }
        assert_eq!(start + batch.tail, values.len());
        charge(batch.tail_purpose, batch.tail);
        spill.extend_from_slice(&values[start..]);
    }

    /// Two device slots in flight: the next batch is gathered, uploaded and
    /// dispatched while the previous one computes, then the previous one is
    /// collected and answered. Batch contents and per-request results are the
    /// same as the serial path; only the overlap differs.
    fn serve_pipelined<D: Scorer<T>>(
        self,
        device: &mut D,
        mut predict: impl FnMut(&mut D, &[T]) -> Res<Vec<LeafPrediction>>,
    ) -> Res<BrokerStats> {
        let start = Instant::now();
        let mut service = std::time::Duration::ZERO;
        let mut histogram = vec![0; self.batch + 1];
        let mut carry: Option<Open<T>> = None;
        // (slot, batch, rows, dispatched)
        let mut inflight: Option<(usize, Batch<T>, usize, Instant)> = None;
        let mut next_slot = 0usize;
        let mut rows: Vec<T> = Vec::with_capacity(self.batch);
        let mut values = Vec::with_capacity(self.batch);
        let mut spill = Vec::with_capacity(self.batch);
        let mut priced = Priced::default();
        let mut finish = |device: &mut D, f: (usize, Batch<T>, usize, Instant), values: &mut Vec<f32>,
                          service: &mut std::time::Duration, priced: &mut Priced| -> Res<()> {
            let (slot, batch, n, t) = f;
            values.clear();
            device.collect(slot, values)?;
            let duration = t.elapsed();
            *service += duration;
            if values.len() != n || values.iter().any(|v| !v.is_finite()) {
                return Err("invalid device result".into());
            }
            self.reply(batch, values, None, duration, priced, &mut spill);
            Ok(())
        };
        loop {
            let first = match carry.take() {
                Some(open) => Some(open),
                None if inflight.is_some() => match self.rx.try_recv() {
                    Ok(request) => Some(Open { request, sent: 0 }),
                    Err(TryRecvError::Empty) => {
                        finish(device, inflight.take().unwrap(), &mut values, &mut service, &mut priced)?;
                        continue;
                    }
                    Err(TryRecvError::Disconnected) => None,
                },
                None => self.rx.recv().ok().map(|request| Open { request, sent: 0 }),
            };
            let Some(first) = first else {
                if let Some(f) = inflight.take() {
                    finish(device, f, &mut values, &mut service, &mut priced)?;
                }
                return Ok(Self::stats(true, histogram, service, start, priced));
            };
            if let Some(path) = &self.stop_file {
                if path.try_exists().map_err(|e| format!("stop file {}: {e}", path.display()))? {
                    // As in the serial broker, the batch already on the device is answered first.
                    if let Some(f) = inflight.take() {
                        finish(device, f, &mut values, &mut service, &mut priced)?;
                    }
                    return Err(format!("scorer stopped between batches: {}", path.display()));
                }
            }
            let batch = self.gather(first, &mut rows, &mut carry);
            histogram[rows.len()] += 1;
            live_stats(&histogram, service, start);
            if batch.requests.iter().any(|r| r.distribution) {
                if let Some(f) = inflight.take() {
                    finish(device, f, &mut values, &mut service, &mut priced)?;
                }
                let t = Instant::now();
                let predictions = predict(device, &rows)?;
                let duration = t.elapsed();
                service += duration;
                values.clear();
                values.extend(predictions.iter().map(|p| p.mp));
                if values.len() != rows.len() || values.iter().any(|v| !v.is_finite()) {
                    return Err("invalid device result".into());
                }
                // A distribution batch has no split at either edge, so the spill stays empty.
                self.reply(batch, &values, Some(&predictions), duration, &mut priced, &mut Vec::new());
                continue;
            }
            let slot = next_slot;
            next_slot ^= 1;
            let t = Instant::now();
            device.submit(slot, &rows)?;
            if let Some(f) = inflight.take() {
                finish(device, f, &mut values, &mut service, &mut priced)?;
            }
            inflight = Some((slot, batch, rows.len(), t));
        }
    }

    fn serve_serial<D: Scorer<T>>(
        self,
        device: &mut D,
        mut predict: impl FnMut(&mut D, &[T]) -> Res<Vec<LeafPrediction>>,
    ) -> Res<BrokerStats> {
        let start = Instant::now();
        let mut service = std::time::Duration::ZERO;
        let mut histogram = vec![0; self.batch + 1];
        let mut rows = Vec::with_capacity(self.batch);
        let mut values = Vec::with_capacity(self.batch);
        let mut spill = Vec::with_capacity(self.batch);
        let mut carry = None;
        let mut priced = Priced::default();
        loop {
            let Some(first) = carry.take().or_else(|| self.rx.recv().ok().map(|request| Open { request, sent: 0 })) else {
                return Ok(Self::stats(false, histogram, service, start, priced));
            };
            if let Some(path) = &self.stop_file {
                if path.try_exists().map_err(|e| format!("stop file {}: {e}", path.display()))? {
                    return Err(format!("scorer stopped between batches: {}", path.display()));
                }
            }
            let batch = self.gather(first, &mut rows, &mut carry);
            values.clear();
            histogram[rows.len()] += 1;
            live_stats(&histogram, service, start);
            let dispatch = Instant::now();
            let predictions = if batch.requests.iter().any(|r| r.distribution) {
                let predictions = predict(device, &rows)?;
                values.extend(predictions.iter().map(|p| p.mp));
                Some(predictions)
            } else {
                device.submit(0, &rows)?;
                device.collect(0, &mut values)?;
                None
            };
            let duration = dispatch.elapsed();
            service += duration;
            if values.len() != rows.len() || values.iter().any(|v| !v.is_finite()) {
                return Err("invalid device result".into());
            }
            self.reply(batch, &values, predictions.as_deref(), duration, &mut priced, &mut spill);
        }
    }
}

impl Broker<LeafCriticInput> {
    pub fn serve_leaf(self, device: &mut LeafSlots) -> Res<BrokerStats> {
        self.serve_with(device, |device, rows| device.predict_distributions(rows))
    }
}

impl<T: Clone> Client<T> {
    pub fn submitted_rows(&self) -> u64 {
        self.submitted_rows
    }

    fn send(&mut self, slot: usize, rows: &[T], distribution: bool) -> Res<()> {
        let s = &mut self.slots[slot];
        if s.active || rows.is_empty() || rows.len() > self.batch {
            return Err("invalid slot submission".into());
        }
        let mut packet = s.packet.take().ok_or("slot buffer missing")?;
        packet.rows.clear();
        packet.rows.extend_from_slice(rows);
        self.tx
            .send(Request {
                packet,
                distribution,
                reply: s.reply,
                purpose: self.purpose,
            })
            .map_err(|_| "broker closed")?;
        self.submitted_rows += rows.len() as u64;
        s.active = true;
        Ok(())
    }
    fn collect_distributions(&mut self, result: &mut Vec<LeafPrediction>) -> Res<()> {
        let s = &mut self.slots[0];
        let mut packet = s.rx.recv().map_err(|_| "broker closed")?;
        result.append(&mut packet.predictions);
        s.packet = Some(packet);
        s.active = false;
        Ok(())
    }

    /// Synchronously evaluate rows on the resident scorer, preserving input order.
    /// Slot zero must be free. Slot one may hold an outstanding scalar submission.
    pub fn predict_distributions(&mut self, rows: &[T]) -> Res<Vec<LeafPrediction>> {
        let mut result = Vec::with_capacity(rows.len());
        for part in rows.chunks(self.batch) {
            self.send(0, part, true)?;
            self.collect_distributions(&mut result)?;
        }
        Ok(result)
    }
}

impl<T: Clone> Scorer<T> for Client<T> {
    fn submit(&mut self, slot: usize, rows: &[T]) -> Res<()> {
        self.send(slot, rows, false)
    }
    fn ready(&mut self, slot: usize) -> Res<bool> {
        let s = &mut self.slots[slot];
        if !s.active {
            return Err("idle slot".into());
        }
        if s.packet.is_none() {
            match s.rx.try_recv() {
                Ok(p) => s.packet = Some(p),
                Err(TryRecvError::Empty) => return Ok(false),
                Err(TryRecvError::Disconnected) => return Err("broker closed".into()),
            }
        }
        Ok(true)
    }
    fn wait_ready(&mut self, slot: usize, until: Instant) -> Res<bool> {
        if self.ready(slot)? {
            return Ok(true);
        }
        let s = &mut self.slots[slot];
        match s
            .rx
            .recv_timeout(until.saturating_duration_since(Instant::now()))
        {
            Ok(p) => {
                s.packet = Some(p);
                Ok(true)
            }
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(false),
            Err(_) => Err("broker closed".into()),
        }
    }
    fn collect(&mut self, slot: usize, values: &mut Vec<f32>) -> Res<()> {
        let s = &mut self.slots[slot];
        if !s.active {
            return Err("idle slot".into());
        }
        if s.packet.is_none() {
            s.packet = Some(s.rx.recv().map_err(|_| "broker closed")?);
        }
        values.extend_from_slice(&s.packet.as_ref().unwrap().values);
        s.active = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Echoes its rows. Each device slot holds its own output, as `LeafSlots`
    /// does, and must be collected before it is submitted again. The log
    /// records every call as (submitted, slot).
    #[derive(Default)]
    struct Identity {
        slots: [Vec<f32>; 2],
        log: Vec<(bool, usize)>,
    }
    impl Scorer<f32> for Identity {
        fn submit(&mut self, slot: usize, rows: &[f32]) -> Res<()> {
            assert!(self.slots[slot].is_empty(), "slot {slot} submitted again before its collection");
            self.slots[slot].extend_from_slice(rows);
            self.log.push((true, slot));
            Ok(())
        }
        fn ready(&mut self, _: usize) -> Res<bool> {
            Ok(true)
        }
        fn collect(&mut self, slot: usize, values: &mut Vec<f32>) -> Res<()> {
            values.append(&mut self.slots[slot]);
            self.log.push((false, slot));
            Ok(())
        }
    }
    /// The serial broker, then the pipelined broker that `serve` runs by default.
    /// Each test names its path, so the environment cannot move it to the other one.
    const PATHS: [bool; 2] = [false, true];
    fn serve<D: Scorer<f32>>(broker: Broker<f32>, pipelined: bool, device: &mut D) -> Res<BrokerStats> {
        let stats = broker.serve_as(pipelined, device, |_, _| Err("device does not serve distributions".into()))?;
        assert_eq!(stats.pipelined, pipelined);
        Ok(stats)
    }

    /// A stop that arrives while a batch is on the device: both brokers answer
    /// that batch and dispatch nothing further.
    #[test]
    fn stop_answers_the_batch_on_the_device_and_dispatches_no_other() {
        struct StopsOnSubmit(Identity, std::path::PathBuf);
        impl Scorer<f32> for StopsOnSubmit {
            fn submit(&mut self, slot: usize, rows: &[f32]) -> Res<()> {
                std::fs::write(&self.1, b"stop").map_err(|e| e.to_string())?;
                self.0.submit(slot, rows)
            }
            fn ready(&mut self, slot: usize) -> Res<bool> {
                self.0.ready(slot)
            }
            fn collect(&mut self, slot: usize, values: &mut Vec<f32>) -> Res<()> {
                self.0.collect(slot, values)
            }
        }
        for path in PATHS {
            let dir = tempfile::tempdir().unwrap();
            let stop = dir.path().join("stop");
            let (mut broker, mut clients) = Broker::new(1, 128).unwrap();
            broker.stop_file = Some(stop.clone());
            // A full batch, then a request that cannot join it.
            let full: Vec<f32> = (0..128).map(|i| i as f32).collect();
            clients[0].submit(0, &full).unwrap();
            clients[0].submit(1, &[500.]).unwrap();
            let mut scorer = StopsOnSubmit(Identity::default(), stop);
            assert!(serve(broker, path, &mut scorer).unwrap_err().contains("stopped between batches"));
            assert_eq!(scorer.0.log, [(true, 0), (false, 0)], "pipelined={path}");
            let mut answered = Vec::new();
            clients[0].collect(0, &mut answered).unwrap();
            assert_eq!(answered, full);
            assert!(clients[0].collect(1, &mut Vec::new()).is_err());
        }
    }

    /// The same queued requests through both brokers: the same batches, the
    /// same values for every request and the same pricing row counts. Only the
    /// pipelined broker has two batches on the device at once. Eight queued
    /// requests of 100 rows make six full batches and one of 32, so seven of
    /// the requests are split across two batches.
    #[test]
    fn pipelined_matches_serial_and_overlaps_two_slots() {
        let run = |path: bool| {
            let (broker, mut clients) = Broker::new(4, 128).unwrap();
            for (i, client) in clients.iter_mut().enumerate() {
                client.purpose = [Purpose::Selection, Purpose::PublicPrice, Purpose::KeepPrice, Purpose::KeepPrice][i];
                for slot in 0..2 {
                    let rows: Vec<f32> = (0..100).map(|r| (1000 * (2 * i + slot) + r) as f32).collect();
                    client.submit(slot, &rows).unwrap();
                }
            }
            let mut scorer = Identity::default();
            let (stats, values) = std::thread::scope(|scope| {
                let reader = scope.spawn(move || {
                    let mut values = Vec::new();
                    for mut client in clients {
                        for slot in 0..2 {
                            client.collect(slot, &mut values).unwrap();
                        }
                    }
                    values
                });
                let stats = serve(broker, path, &mut scorer).unwrap();
                (stats, reader.join().unwrap())
            });
            let mut on_device = 0usize;
            let mut peak = 0;
            for &(submitted, _) in &scorer.log {
                on_device = if submitted { on_device + 1 } else { on_device - 1 };
                peak = peak.max(on_device);
            }
            (stats, values, scorer.log, peak)
        };
        let (serial, serial_values, serial_log, serial_peak) = run(false);
        let (piped, piped_values, piped_log, piped_peak) = run(true);
        let expected: Vec<f32> = (0..8).flat_map(|request| (0..100).map(move |r| (1000 * request + r) as f32)).collect();
        assert_eq!(serial_values, expected);
        assert_eq!(piped_values, expected);
        assert_eq!(serial.batches_by_rows, piped.batches_by_rows);
        assert_eq!((serial.batches_by_rows[128], serial.batches_by_rows[32]), (6, 1));
        assert_eq!(serial.batches_by_rows.iter().sum::<u64>(), 7);
        for stats in [&serial, &piped] {
            assert_eq!((stats.public_price_rows, stats.keep_price_rows), (200, 400));
            for seconds in [stats.public_price_service_seconds, stats.keep_price_service_seconds] {
                assert!((0. ..=stats.service_seconds).contains(&seconds));
            }
        }
        assert_eq!(serial_peak, 1);
        assert!(serial_log.iter().all(|&(_, slot)| slot == 0));
        assert_eq!(piped_peak, 2);
        // Slots alternate, and each batch is collected only after the next one is dispatched.
        assert_eq!(piped_log[..5], [(true, 0), (true, 1), (false, 0), (true, 0), (false, 1)]);
        assert_eq!(piped_log.len(), 14);
    }

    #[test]
    fn device_failure_releases_every_outstanding_slot() {
        struct Failed;
        impl Scorer<f32> for Failed {
            fn submit(&mut self, _: usize, _: &[f32]) -> Res<()> {
                Err("device failed".into())
            }
            fn ready(&mut self, _: usize) -> Res<bool> {
                unreachable!()
            }
            fn collect(&mut self, _: usize, _: &mut Vec<f32>) -> Res<()> {
                unreachable!()
            }
        }
        for path in PATHS {
            let (broker, mut clients) = Broker::new(4, 128).unwrap();
            for client in &mut clients {
                for slot in 0..2 {
                    client.submit(slot, &[0.5]).unwrap();
                }
            }
            assert_eq!(serve(broker, path, &mut Failed).unwrap_err(), "device failed");
            for mut client in clients {
                for slot in 0..2 {
                    assert!(client.collect(slot, &mut Vec::new()).is_err());
                }
            }
        }
    }

    #[test]
    fn distribution_requests_share_scalar_dispatch_and_keep_input_order() {
        for path in PATHS {
            let (broker, mut clients) = Broker::new(1, 128).unwrap();
            let mut client = clients.pop().unwrap();
            client.submit(1, &[19.]).unwrap();
            client.send(0, &[2., 7.], true).unwrap();
            drop(clients);
            let mut distribution_calls = 0;
            std::thread::scope(|scope| {
                let worker = scope.spawn(move || {
                    let mut mixed = Vec::new();
                    client.collect_distributions(&mut mixed).unwrap();
                    assert_eq!(mixed.iter().map(|p| p.spread).collect::<Vec<_>>(), [2., 7.]);
                    let rows: Vec<_> = (0..259).map(|i| (i % 7) as f32).collect();
                    let predicted = client.predict_distributions(&rows).unwrap();
                    assert_eq!(predicted.len(), rows.len());
                    for (p, r) in predicted.iter().zip(rows) {
                        assert_eq!(p.pmf[r as usize], 1.);
                    }
                    let mut scalar = Vec::new();
                    client.collect(1, &mut scalar).unwrap();
                    assert_eq!(scalar, [19.]);
                });
                let mut scorer = Identity::default();
                let stats = broker.serve_as(path, &mut scorer, |_, rows| {
                    distribution_calls += 1;
                    Ok(rows.iter().map(|&r| {
                        let mut pmf = [0.; 259];
                        pmf[r as usize] = 1.;
                        LeafPrediction { pmf, spread: r, mp: r }
                    }).collect())
                }).unwrap();
                assert_eq!(stats.pipelined, path);
                assert_eq!(stats.batches_by_rows[3], 2);
                // Every batch held a distribution request, so none used a scalar slot.
                assert!(scorer.log.is_empty());
                worker.join().unwrap();
            });
            assert_eq!(distribution_calls, 4, "pipelined={path}");
        }
    }

}

#[cfg(test)]
mod gpu_parity {
    use super::*;
    use crate::gen0::{Corpus, PublicAction};
    use crab_core::klv::Klv;
    use crab_core::movegen::{Kwg, Prepared};
    use crab_inference::spatial::{
        Precision,
        leaf::{LeafCritic, LeafCriticInput, LeafMove, LeafSlots},
    };
    use std::{fs, path::PathBuf};

    #[test]
    #[ignore = "requires NWL23 graph, KLV, physical corpus and a qualified LeafV2 checkpoint"]
    fn fp16_matches_direct_on_archived_boards() -> anyhow::Result<()> {
        archived_parity(128)
    }

    #[test]
    #[ignore = "requires NWL23 graph, KLV, physical corpus and a qualified LeafV2 checkpoint"]
    fn fp16_matches_direct_at_batch_256() -> anyhow::Result<()> {
        archived_parity(256)
    }

    fn archived_parity(batch: usize) -> anyhow::Result<()> {
        let path = |key| std::env::var(key).map(PathBuf::from);
        let dir = path("CRAB_PARITY_CORPUS")?;
        let corpus: Corpus = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        let graph = path("CRAB_PARITY_KWG")?;
        let leaves = path("CRAB_PARITY_KLV")?;
        anyhow::ensure!(crate::factual::digest(&graph)? == crate::factual::GRAPH);
        anyhow::ensure!(crate::factual::digest(&leaves)? == crate::gen0::KLV_SHA256);
        let k = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
        let l = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
        let mut rows = Vec::new();
        let audit = std::env::var_os("CRAB_PARITY_SHAPES").is_some();
        let wanted = if audit { 3072 } else { batch };
        'shards: for shard in &corpus.shards {
            for (deal, _) in shard.read_with_targets(&dir)? {
                for r in deal.rows.into_iter().filter(|r| r.bag > 0) {
                    let history = r.history.map(|h| match h {
                        None => LeafMove::Missing,
                        Some(e) => match e.action {
                            PublicAction::Place(p) => LeafMove::Place(p, e.score),
                            PublicAction::Exchange(n) => LeafMove::Exchange(n),
                            PublicAction::Pass => LeafMove::Pass,
                        },
                    });
                    rows.push(LeafCriticInput::new(
                        &Prepared::new(&k, &r.board),
                        &r.board,
                        r.kept,
                        r.unassigned,
                        r.scores,
                        r.bag,
                        r.scoreless,
                        history,
                        r.exchanges,
                        r.baseline(&l) as f32,
                    ));
                    if rows.len() == wanted {
                        break 'shards;
                    }
                }
                if rows.len() == wanted {
                    break 'shards;
                }
            }
        }
        anyhow::ensure!(rows.len() == wanted);
        let checkpoint = path("CRAB_SPATIAL_LEAF_MODEL")?;
        let model = LeafCritic::load(&checkpoint, Precision::F16).map_err(anyhow::Error::msg)?;
        if audit {
            let mut max_mp = 0f32;
            let mut max_bin = 0f32;
            let mut max_tv = 0f32;
            let mut close = 0u64;
            let mut flips = 0u64;
            let mut ties = 0u64;
            for batch in rows.chunks_exact(128) {
                let broad = model.predict(batch).map_err(anyhow::Error::msg)?;
                let mut narrow = Vec::new();
                for part in batch.chunks_exact(32) {
                    narrow.extend(model.predict(part).map_err(anyhow::Error::msg)?);
                }
                for (i, (a, b)) in narrow.iter().zip(&broad).enumerate() {
                    max_mp = max_mp.max((a.mp - b.mp).abs());
                    let mut l1 = 0.;
                    for (x, y) in a.pmf.iter().zip(b.pmf.iter()) {
                        let d = (x - y).abs();
                        max_bin = max_bin.max(d);
                        l1 += d;
                    }
                    max_tv = max_tv.max(l1 * 0.5);
                    for j in 0..i {
                        let gap = a.mp - narrow[j].mp;
                        if gap != 0. && gap.abs() <= 0.005 {
                            let other = b.mp - broad[j].mp;
                            close += 1;
                            flips += u64::from(gap * other < 0.);
                            ties += u64::from(other == 0.);
                        }
                    }
                }
            }
            eprintln!(
                "archived shape audit rows={wanted} max_mp={max_mp} max_bin={max_bin} max_tv={max_tv} close_pairs={close} reversals={flips} new_ties={ties}"
            );
            return Ok(());
        }
        let mut device = LeafSlots::new(model, batch).map_err(anyhow::Error::msg)?;
        device.use_fixed_shape();
        device.prime_workspace().map_err(anyhow::Error::msg)?;
        let warmed = device.workspace_allocations();
        let mut widths = [1usize, 7, 37, 83];
        for _ in 0..widths.len() {
            let count = batch / 128 * widths.len();
            let (broker, mut clients) = Broker::new(count, batch).map_err(anyhow::Error::msg)?;
            let mut expected = Vec::new();
            let mut offset = 0;
            for (client, width) in clients.iter_mut().zip(widths.iter().cycle()) {
                let part = &rows[offset..offset+width];
                offset += width;
                device.submit(0, part).map_err(anyhow::Error::msg)?;
                device.collect(0, &mut expected).map_err(anyhow::Error::msg)?;
                client.submit(0, part).map_err(anyhow::Error::msg)?;
            }
            assert_eq!(offset, batch);
            std::thread::scope(|scope| -> Res<()> {
                let read = scope.spawn(move || -> Res<Vec<f32>> {
                    let mut actual = Vec::new();
                    for mut c in clients { c.collect(0, &mut actual)?; }
                    Ok(actual)
                });
                let stats = broker.serve(&mut device)?;
                assert_eq!(stats.batches_by_rows[batch], 1);
                let actual = read.join().unwrap()?;
                assert!(expected.iter().zip(&actual).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert_eq!(expected.len(), actual.len());
                assert_eq!(device.workspace_allocations(), warmed);
                Ok(())
            }).map_err(anyhow::Error::msg)?;
            widths.rotate_left(1);
        }
        Ok(())
    }
}
