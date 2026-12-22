//! Resume independent fixed-work settlements at a completed physical root.
use super::*;
use crab_core::player::searched_settlement::Policy;

pub(super) struct Parts {
    directory: std::path::PathBuf,
    output: std::path::PathBuf,
}

impl Parts {
    pub(super) fn new(output: &Path, source_hash: &str) -> Result<Self> {
        ensure!(!output.exists(), "grade already published");
        let directory = output.with_extension("parts");
        fs::create_dir_all(&directory)?;
        let plan = directory.join("picks.sha256");
        if plan.exists() {
            ensure!(
                fs::read_to_string(plan)? == source_hash,
                "different selection on resume"
            );
        } else {
            ensure!(fs::read_dir(&directory)?.next().is_none());
            fs::File::create_new(plan)?.write_all(source_hash.as_bytes())?;
        }
        Ok(Self {
            directory,
            output: output.into(),
        })
    }
    pub(super) fn done(&self, index: usize) -> bool {
        self.path(index).exists()
    }
    pub(super) fn paused(&self) -> bool {
        self.directory.join("PAUSE").is_file()
    }
    fn path(&self, index: usize) -> std::path::PathBuf {
        self.directory.join(format!("{index:03}.json"))
    }
    pub(super) fn save(&self, index: usize, row: &serde_json::Value) -> Result<()> {
        let mut tmp = tempfile::NamedTempFile::new_in(&self.directory)?;
        serde_json::to_writer(tmp.as_file_mut(), row)?;
        writeln!(tmp.as_file_mut())?;
        tmp.persist_noclobber(self.path(index))?;
        Ok(())
    }
    pub(super) fn publish(&self, seeds: &[u64]) -> Result<()> {
        let mut tmp = tempfile::NamedTempFile::new_in(&self.directory)?;
        for (i, &seed) in seeds.iter().enumerate() {
            let data = fs::read(self.path(i))?;
            let row: serde_json::Value = serde_json::from_slice(&data)?;
            ensure!(row["seed"] == seed);
            tmp.write_all(&data)?;
        }
        tmp.persist_noclobber(&self.output)?;
        Ok(())
    }
}

pub(super) fn spreads<const N: usize>(
    lex: &Kwg,
    klv: &Klv,
    view: &crab_core::player::View,
    menu: &[Candidate],
    indices: [usize; N],
    seeds: &[u64],
    workers: &rayon::ThreadPool,
) -> Result<Vec<[i32; N]>> {
    spreads_reusing(lex, klv, view, menu, indices, seeds, workers, [None; N], 0)
}

/// Cached columns must refer to these exact physical draws. Replay a full
/// ordinal independently before accepting any of a root's reused columns.
pub(super) fn spreads_reusing<const N: usize>(
    lex: &Kwg,
    klv: &Klv,
    view: &crab_core::player::View,
    menu: &[Candidate],
    indices: [usize; N],
    seeds: &[u64],
    workers: &rayon::ThreadPool,
    cached: [Option<&[i32]>; N],
    verify_at: usize,
) -> Result<Vec<[i32; N]>> {
    ensure!(
        cached
            .iter()
            .flatten()
            .all(|column| column.len() == seeds.len())
    );
    ensure!(cached.iter().all(Option::is_none) || verify_at < seeds.len());
    let deals = Deals::new(lex, view);
    workers.install(|| {
        seeds
            .par_iter()
            .enumerate()
            .map(|(ordinal, &s)| -> Result<[i32; N]> {
                if ordinal != verify_at && cached.iter().all(Option::is_some) {
                    return Ok(cached.map(|column| column.unwrap()[ordinal]));
                }
                let world = deals.sample(s);
                let fork = deals.fork(&world);
                let mut ends = [0; N];
                for (j, &i) in indices.iter().enumerate() {
                    ends[j] = match indices[..j].iter().position(|&k| {
                        menu[k].action == menu[i].action && menu[k].score == menu[i].score
                    }) {
                        Some(k) => ends[k],
                        None if ordinal != verify_at && cached[j].is_some() => {
                            cached[j].unwrap()[ordinal]
                        }
                        None => {
                            fork.play(&menu[i])
                                .settle(klv, Policy::Searched, 8, 8192)
                                .map_err(anyhow::Error::msg)?
                                .spread
                        }
                    };
                    if let Some(column) = cached[j] {
                        ensure!(
                            ends[j] == column[ordinal],
                            "cached spread differs on replay"
                        );
                    }
                }
                Ok(ends)
            })
            .collect()
    })
}
