use super::*;

// Publication follows seed order. Workers may finish games from the next batch
// while the last expensive settlements from the current batch are still running.
struct VolumeQueue<'a> {
    feed: &'a Feed,
    next_game: u64,
    ready: BTreeMap<u64, &'static str>,
    live: Vec<Worker<'a>>,
    complete: HashSet<u64>,
}

impl<'a> VolumeQueue<'a> {
    fn new(feed: &'a Feed) -> Self {
        Self {
            feed,
            next_game: TRAIN,
            ready: BTreeMap::new(),
            live: Vec::new(),
            complete: HashSet::new(),
        }
    }

    fn complete_batch(&mut self, first: u64, end: u64) -> Result<()> {
        let limit = (first + 96).min(end);
        for g in self.next_game..limit {
            self.feed.check()?;
            let acquired = self.feed.verify(2, g, "acquire")?;
            if self.feed.verify(2, g, "train")? {
                ensure!(acquired, "training receipt without acquisition for {g}");
                self.complete.insert(g);
            } else {
                self.ready
                    .insert(g, if acquired { "train" } else { "acquire" });
            }
        }
        self.next_game = limit;
        let games = first..first + 48;
        loop {
            self.feed.check()?;
            for (game, phase) in self.feed.reap(2, &mut self.live)? {
                if phase == "acquire" {
                    self.ready.insert(game, "train");
                } else {
                    self.complete.insert(game);
                }
            }
            if games.clone().all(|g| self.complete.contains(&g)) {
                for g in games {
                    self.complete.remove(&g);
                }
                return Ok(());
            }
            for cpu in self.feed.cpus()? {
                let Some((&g, &phase)) = self.ready.first_key_value() else {
                    break;
                };
                if let Some(worker) = self.feed.start(2, phase, g, cpu, true)? {
                    self.live.push(worker);
                    self.ready.remove(&g);
                }
            }
            thread::sleep(POLL);
        }
    }
}

fn stamp(p: &Path) -> Result<f64> {
    Ok(p.metadata()?
        .modified()?
        .duration_since(UNIX_EPOCH)?
        .as_secs_f64())
}
impl Feed {
    pub(super) fn policy(&self) -> Result<String> {
        let mut splits = BTreeMap::new();
        for s in 0..4 {
            splits.insert(NAMES[s], base(s)?);
        }
        let mut p = json!({"schema":"greedy-leaf-v1","binary":self.binary(0).sha,"kwg":digest(&self.kwg)?,"klv":digest(&self.klv)?,
            "splits":splits,"selection_worlds":128,"grade_worlds":512,"train_worlds":32,"cheap":16,"sampled":128,
            "continuation":{"policy":"public Searched","width":4,"plies":2,"worlds":8,"nodes":8192},"band_weights":[2,2,1]});
        let judge = self.root.join("policy.json");
        publish(&judge, &p, true)?;
        let judge_sha = digest(&judge)?;
        p["binary"] = json!(self.binary(3).sha);
        p["judge_policy_sha256"] = json!(judge_sha);
        p["entry_bags"] = json!([[8, 14], [15, 30], [31, 85]]);
        let training = self.root.join("training-policy.json");
        publish(&training, &p, true)?;
        let registration = self.root.join("supplement-registration.json");
        publish(&registration, &serde_json::from_str(&crab_arena::greedy_leaf::registration(REG)?)?, true)?;
        publish(
            &self.root.join("supplement-policy.json"),
            &json!({"registration_sha256":digest(&registration)?,"executable":self.binary(4).sha,"original_policy_sha256":judge_sha}),
            true,
        )?;
        if let Some(bin) = &self.extension {
            let frozen = crab_arena::greedy_leaf::registration(EXT_REG)?;
            let registration = self.root.join("full-band-extension.json");
            if !registration.exists() {
                let mut tmp = tempfile::NamedTempFile::new_in(&self.root)?;
                tmp.write_all(frozen.as_bytes())?;
                tmp.flush()?;
                tmp.persist_noclobber(&registration)?;
            }
            ensure!(
                fs::read(&registration)? == frozen.as_bytes(),
                "extension registration changed"
            );
            publish(
                &self.root.join("extension-policy.json"),
                &json!({"registration_sha256":digest(&registration)?, "executable":bin.sha,
                         "original_policy_sha256":judge_sha}),
                true,
            )?;
        }
        Ok(digest(&training)?)
    }
    pub(super) fn roster(&self, s: usize, parallel: bool) -> Result<Vec<u64>> {
        let mut counts = [0; 3];
        let mut games = Vec::new();
        let mut offset = 0;
        let quota = if s >= 6 { EXTENSION_GAMES } else { [40; 3] };
        let first = base(s)?;
        let band = |offset: u64| {
            if s >= 6 {
                extension_band(offset)
            } else {
                (offset % 3) as usize
            }
        };
        while counts != quota {
            ensure!(
                s < 6 || offset + 12 <= EXTENSION_SEEDS,
                "extension domain exhausted"
            );
            let block: Vec<_> = (offset..offset + 12)
                .filter(|&j| counts[band(j)] < quota[band(j)])
                .map(|j| first + j)
                .collect();
            self.run(s, "acquire", &block, parallel)?;
            for game in block {
                let roots: Vec<Value> = serde_json::from_value(read(
                    &self.job(s, game, "acquire").join("roots.json"),
                )?)?;
                let b = band(game - first);
                if roots.is_empty() || counts[b] >= quota[b] {
                    continue;
                }
                ensure!(roots.len() == 1);
                let bag = roots[0]["bag"].as_u64().context("bag")?;
                let ranges = if matches!(s, 4 | 5) {
                    [(8, 11), (15, 20), (31, 36)]
                } else {
                    [(8, 14), (15, 30), (31, 86)]
                };
                let (lo, hi) = ranges[b];
                ensure!((lo..=hi).contains(&bag));
                games.push(game);
                counts[b] += 1;
            }
            offset += 12;
        }
        let mut refs = Vec::new();
        for &g in &games {
            refs.push(
                json!({"game":g,"sha256":digest(&self.job(s,g,"acquire").join("roots.json"))?}),
            );
        }
        publish(&self.dir(s).join("roster.json"), &json!(refs), true)?;
        Ok(games)
    }
    fn manifest(&self, s: usize, games: &[u64], mode: &str) -> Result<Value> {
        let mut shards = Vec::new();
        for &g in games {
            let rel = format!("{g}-{mode}/receipt.json");
            shards.push(json!({"game":g,"sha256":digest(&self.dir(s).join(&rel))?,"path":rel}));
        }
        Ok(
            json!({"schema":"greedy-leaf-catalog-v1","executable":self.binary(s).sha,"split":NAMES[s],"shards":shards}),
        )
    }
    pub(super) fn stage(
        &self,
        s: usize,
        games: &[u64],
        phase: &'static str,
        parallel: bool,
    ) -> Result<()> {
        self.run(s, phase, games, parallel)?;
        publish(
            &self.dir(s).join(format!("{phase}-catalog.json")),
            &self.manifest(s, games, phase)?,
            true,
        )
    }
    fn publish_batch(&self, s: usize, first: u64) -> Result<(PathBuf, Value)> {
        let games: Vec<_> = (first..first + 48).collect();
        let mut rosters = Vec::new();
        for &g in &games {
            let rows: Vec<crab_arena::greedy_leaf::selection::RootId> =
                serde_json::from_value(read(&self.job(s, g, "acquire").join("roots.json"))?)?;
            rosters.push(rows);
        }
        let selection = crab_arena::greedy_leaf::selection::select(first, &rosters)?;
        let mut v = self.manifest(s, &games, "train")?;
        v["selected"] = json!(selection.selected);
        v["bag_counts"] = json!(selection.bag_counts);
        v["band_roots"] = json!(selection.band_roots);
        v["band_games"] = json!(selection.band_games);
        let path = self.dir(s).join(format!("batch-{first}.json"));
        publish(&path, &v, true)?;
        Ok((path, v))
    }
    fn pilot(&self) -> Result<String> {
        let games: Vec<_> = (PILOT..PILOT + 48).collect();
        self.run(3, "acquire", &games, true)?;
        self.run(3, "train", &games, true)?;
        let (p, v) = self.publish_batch(3, PILOT)?;
        let sha = digest(&p)?;
        let release = self.root.join("pilot-release.json");
        if release.exists() {
            ensure!(read(&release)?["sha256"] == sha);
            return Ok(sha);
        }
        let mut cost = 0.;
        let mut begin = f64::INFINITY;
        let mut end = 0f64;
        let mut bytes = p.metadata()?.len();
        let mut generated = 0;
        for g in PILOT..PILOT + 48 {
            for phase in ["acquire", "train"] {
                let dir = self.job(3, g, phase);
                let path = dir.join("receipt.json");
                let r = read(&path)?;
                let sec = r["seconds"].as_f64().context("worker time")?;
                cost += sec;
                if phase == "acquire" {
                    begin = begin.min(stamp(&path)? - sec)
                } else {
                    end = end.max(stamp(&path)?);
                    generated += r["roots"].as_u64().context("root count")?;
                }
                for entry in dir.read_dir()? {
                    let entry = entry?;
                    if entry.file_type()?.is_file() {
                        bytes += entry.metadata()?.len();
                    }
                }
            }
        }
        let cpus: Vec<_> = self
            .cpus()?
            .into_iter()
            .filter(|c| VOLUME_CORES.contains(c) || self.judges_done.load(Ordering::Acquire))
            .collect();
        let n = v["selected"].as_array().context("selected roots")?.len();
        let roots = n as f64;
        let wall = end - begin;
        ensure!(n > 0 && wall > 0.);
        publish(
            &release,
            &json!({"catalog":p.file_name().context("catalog")?.to_str(),"sha256":sha,
            "games":48,"roots":n,"core_hours_per_1000":cost/3600./roots*1000.,"bytes_per_root":bytes as f64/roots,
            "seven_core_hours_to_50000":cost/3600./roots*50000./7.,"generated_roots":generated,"band_roots":v["band_roots"],"band_games":v["band_games"],
            "wall_seconds":wall,"assigned_cores":cpus,"roots_per_wall_hour":roots*3600./wall,"worker_seconds_per_game":cost/48.,
            "projected_wall_hours_at_measured_rate":wall/3600./roots*50000.}),
            true,
        )?;
        Ok(sha)
    }
    pub(super) fn training(&self, policy: &str) -> Result<()> {
        let sha = self.pilot()?;
        let approval = self.root.join("consumer-step-zero.json");
        while !approval.exists() {
            self.check()?;
            thread::sleep(POLL)
        }
        let v = read(&approval)?;
        ensure!(
            v["passed"] == true && v["pilot_sha256"] == sha,
            "pilot signoff mismatch"
        );
        let mut seen = HashSet::new();
        let mut game_ids = HashSet::new();
        let mut bands = [0usize; 3];
        let mut bg: [HashSet<u64>; 3] = Default::default();
        let mut batches = Vec::new();
        let mut pipeline = VolumeQueue::new(self);
        let end = TRAIN + (100000000 / 48) * 48;
        for first in (TRAIN..end).step_by(48) {
            pipeline.complete_batch(first, end)?;
            let (p, v) = self.publish_batch(2, first)?;
            let old = seen.len();
            for (i, r) in v["selected"]
                .as_array()
                .context("selected roots")?
                .iter()
                .enumerate()
            {
                let g = r[0].as_u64().context("game")?;
                let rid = r[2].as_str().context("identity")?;
                ensure!(seen.insert(rid.to_owned()), "duplicate root {rid}");
                game_ids.insert(g);
                let b = [0, 1, 2, 0, 1][i % 5];
                bands[b] += 1;
                bg[b].insert(g);
            }
            batches.push(
                json!({"path":p.file_name().context("catalog")?.to_str(),"sha256":digest(&p)?}),
            );
            let m = json!({"schema":"greedy-leaf-feed-v1","policy_sha256":policy,"split":"train","roots":seen.len(),"games":game_ids.len(),"band_roots":bands,
                "band_games":bg.each_ref().map(|s|s.len()),"batches":batches});
            let current = self.dir(2).join("current.json");
            if !current.exists()
                || read(&current)?["roots"].as_u64().context("current roots")? < seen.len() as u64
            {
                publish(&current, &m, false)?;
            }
            let further = (old / 10_000 + 1..=seen.len() / 10_000)
                .map(|i| i * 10_000)
                .filter(|&n| n > 50_000);
            for milestone in [5000, 10000, 15000, 25000, 40000, 50000]
                .into_iter()
                .chain(further)
            {
                if old < milestone && seen.len() >= milestone {
                    publish(
                        &self.dir(2).join(format!("milestone-{milestone}.json")),
                        &m,
                        true,
                    )?;
                }
            }
        }
        Ok(())
    }
}
