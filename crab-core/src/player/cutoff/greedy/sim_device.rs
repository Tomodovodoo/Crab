//! Test support: a two-slot scorer on a simulated serial device, for the
//! greedy searches' tests and gates (the hybrid's halving among them). It
//! costs CRAB_SIM_PACKET_US-style packet time and scores rows as themselves.
use super::Scorer;
use std::time::Instant;

/// A two-slot scorer with a simulated serial device. Values are the
/// rows themselves (the native match points), so the search is real.
pub(crate) struct SimDevice {
    pub(crate) pending: [Vec<f32>; 2],
    pub(crate) finish: [Instant; 2],
    pub(crate) free: Instant,
    pub(crate) packet_us: u64,
    pub(crate) digest: u64,
    pub(crate) packets: u64,
    /// Device idle time before each packet, by its index in a wave of
    /// `wave` packets, from the first submission on.
    pub(crate) idle: Vec<std::time::Duration>,
    pub(crate) wave: usize,
    pub(crate) started: bool,
}

impl SimDevice {
    pub(crate) fn new(packet_us: u64) -> Self {
        let now = Instant::now();
        Self {
            pending: Default::default(), finish: [now; 2], free: now, packet_us,
            digest: 0xcbf2_9ce4_8422_2325, packets: 0, idle: vec![Default::default(); 9], wave: 9, started: false,
        }
    }
    pub(crate) fn mix(&mut self, word: u64) {
        self.digest = (self.digest ^ word).wrapping_mul(0x0100_0000_01b3);
    }
}

impl Scorer<f32> for SimDevice {
    fn submit(&mut self, slot: usize, rows: &[f32]) -> Result<(), String> {
        assert!(self.pending[slot].is_empty() && !rows.is_empty());
        self.mix(slot as u64);
        self.mix(rows.len() as u64);
        for r in rows {
            self.mix(u64::from(r.to_bits()));
        }
        let now = Instant::now();
        if self.started && now > self.free {
            let at = self.packets as usize % self.wave;
            self.idle[at] += now - self.free;
        }
        self.started = true;
        self.packets += 1;
        let cost = std::time::Duration::from_micros(self.packet_us * rows.len().next_power_of_two() as u64 / 128);
        self.free = self.free.max(Instant::now()) + cost;
        self.finish[slot] = self.free;
        self.pending[slot].extend(rows);
        Ok(())
    }
    fn ready(&mut self, slot: usize) -> Result<bool, String> {
        Ok(Instant::now() >= self.finish[slot])
    }
    fn wait_ready(&mut self, slot: usize, until: Instant) -> Result<bool, String> {
        let wake = self.finish[slot].min(until);
        std::thread::sleep(wake.saturating_duration_since(Instant::now()));
        Ok(Instant::now() >= self.finish[slot])
    }
    fn collect(&mut self, slot: usize, out: &mut Vec<f32>) -> Result<(), String> {
        out.append(&mut self.pending[slot]);
        Ok(())
    }
}
