use super::*;
use crab_core::referee::PublicMove;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;

#[derive(Deserialize)]
struct Pinned {
    path: PathBuf,
    sha256: String,
}

impl Pinned {
    fn resolve(self, base: &Path) -> Result<PathBuf> {
        let path = base.join(self.path).canonicalize()?;
        ensure!(
            crate::hash(&fs::read(&path)?) == self.sha256,
            "digest mismatch at {}",
            path.display()
        );
        Ok(path)
    }
}

#[derive(Deserialize)]
struct Profile {
    shell: Pinned,
    fixture: Pinned,
    runtime: Pinned,
}

fn public_move((mv, score): &(PublicMove, i32)) -> Value {
    match mv {
        PublicMove::Pass => json!({}),
        PublicMove::Exchange(n) => json!({"exchange": n}),
        PublicMove::Place(tiles) => {
            let first = tiles.iter().map(|t| t.square).min().unwrap();
            let last = tiles.iter().map(|t| t.square).max().unwrap();
            let across = first / 15 == last / 15;
            let step = if across { 1 } else { 15 };
            let col = char::from(b'A' + first % 15);
            let row = first / 15 + 1;
            let coord = if across {
                format!("{row}{col}")
            } else {
                format!("{col}{row}")
            };
            let mut word = vec![b'.'; usize::from((last - first) / step) + 1];
            for t in tiles {
                word[usize::from((t.square - first) / step)] =
                    (if t.tile.blank { b'a' } else { b'A' }) + t.tile.letter;
            }
            json!({"coord": coord, "word": String::from_utf8(word).unwrap(), "score": score})
        }
    }
}

impl Search {
    /// The external Go fixture runs the released CPU policy. The shell handles late search.
    pub fn start_ml(
        descriptor: &Path,
        data: &Path,
        dir: &Path,
        threads: usize,
    ) -> Result<(PathBuf, Self)> {
        let profile: Profile = serde_json::from_slice(&fs::read(descriptor)?)?;
        let base = descriptor.parent().context("missing profile directory")?;
        let shell = profile.shell.resolve(base)?;
        let model = data.join("strategy/default/models/macondo-tf/1/model.onnx");
        ensure!(
            crate::hash(&fs::read(model)?)
                == "14e9dc41f2f5a245409d8e222569747d5b9db0f7a1dd329b3dfd423aa56cee52",
            "expected the registered 9.6M checkpoint"
        );
        let mut cmd = Command::new(profile.fixture.resolve(base)?);
        cmd.arg(data)
            .arg(profile.runtime.resolve(base)?)
            .arg(threads.to_string())
            .env("GOMAXPROCS", threads.to_string())
            .env("MACONDO_TRITON_USE_TRITON", "false")
            .env("MACONDO_TRITON_MODEL_NAME", "macondo-tf")
            .env("MACONDO_ML_TOPN", "50")
            .env("MACONDO_ML_DECIDED_THRESHOLD", "0.97");
        let mut session = Self::spawn(cmd, dir, threads, true)?;
        let opening = format!("{}15 ABCDEFG/ 0/0 0", "15/".repeat(14));
        session
            .choose_ml(&opening, &[], Instant::now() + Duration::from_secs(60))?
            .context("Macondo neural warmup expired")?;
        Ok((shell, session))
    }

    pub fn choose_ml(
        &mut self,
        pos: &str,
        history: &[(PublicMove, i32)],
        deadline: Instant,
    ) -> Result<Option<String>> {
        let input = self.child.stdin.as_mut().context("closed neural fixture")?;
        let request =
            json!({"cgp": pos, "history": history.iter().map(public_move).collect::<Vec<_>>()});
        serde_json::to_writer(&mut *input, &request)?;
        writeln!(input)?;
        input.flush()?;
        match self
            .lines
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        {
            Ok(line) => {
                let result: Value = serde_json::from_str(&line)?;
                let row = result["row"]
                    .as_str()
                    .context("missing FAST_ML_BOT choice")?;
                Ok(Some(format!("{row} [fast-ml]")))
            }
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => bail!("Macondo neural fixture exited"),
        }
    }
}
