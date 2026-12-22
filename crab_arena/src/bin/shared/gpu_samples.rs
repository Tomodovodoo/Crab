use anyhow::{Context, Result};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};
pub(super) fn unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis()
}
/// GPU 0 utilization and memory every 200 ms, stamped on arrival.
pub(super) struct Sampler {
    child: Child,
    reader: Option<std::thread::JoinHandle<()>>,
    samples: Arc<Mutex<Vec<(u128, f64, f64)>>>,
}
impl Sampler {
    pub(super) fn start(csv: &Path) -> Result<Self> {
        let mut file = fs::File::create_new(csv)?;
        let mut child = Command::new("nvidia-smi")
            .args([
                "--id=0",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
                "-lms",
                "200",
            ])
            .stdout(Stdio::piped())
            .spawn()?;
        let lines = BufReader::new(child.stdout.take().context("sampler pipe")?);
        let samples = Arc::new(Mutex::new(Vec::new()));
        let shared = samples.clone();
        let reader = std::thread::spawn(move || {
            for line in lines.lines().map_while(|l| l.ok()) {
                let fields: Vec<f64> = line
                    .split(',')
                    .filter_map(|v| v.trim().parse().ok())
                    .collect();
                if let [util, memory] = fields[..] {
                    let now = unix_ms();
                    let _ = writeln!(file, "{now},{util},{memory}");
                    shared.lock().unwrap().push((now, util, memory));
                }
            }
        });
        Ok(Self {
            child,
            reader: Some(reader),
            samples,
        })
    }
    /// Mean utilization, peak memory in MiB and the sample count inside a window.
    pub(super) fn window(&self, start: u128, end: u128) -> (Option<f64>, f64, usize) {
        let all = self.samples.lock().unwrap();
        let inside: Vec<_> = all
            .iter()
            .filter(|s| s.0 > start + 250 && s.0 <= end)
            .collect();
        let mean = inside.iter().map(|s| s.1).sum::<f64>() / inside.len() as f64;
        let peak = inside.iter().map(|s| s.2).fold(0., f64::max);
        ((!inside.is_empty()).then_some(mean), peak, inside.len())
    }
}
impl Drop for Sampler {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}
