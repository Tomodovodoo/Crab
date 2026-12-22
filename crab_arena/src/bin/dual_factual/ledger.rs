use super::*;
type Key = [u8; 32];

struct Id {
    seed: u64,
    leg: u8,
    seat: u8,
    ply: u16,
    eligible: bool,
    key: Key,
}
impl Id {
    fn write(self, w: &mut impl Write, masks: &HashMap<Key, u8>) -> Result<()> {
        let mut b = [0; 48];
        b[..8].copy_from_slice(&self.seed.to_le_bytes());
        b[8] = self.leg;
        b[9] = self.seat;
        b[10..12].copy_from_slice(&self.ply.to_le_bytes());
        b[12] = u8::from(self.eligible);
        b[13] = *masks
            .get(&self.key)
            .context("root missing from authenticated source observations")?;
        b[16..].copy_from_slice(&self.key);
        w.write_all(&b)?;
        Ok(())
    }
    fn of(r: &factual::Record) -> Self {
        let i = &r.input;
        Self {
            seed: r.seed,
            leg: r.leg,
            seat: r.seat,
            ply: r.ply,
            eligible: r.eligible,
            key: identity(&i.board, &i.rack, i.scores, i.bag, i.scoreless),
        }
    }
}
pub(super) fn run(base: &Path, out: &Path) -> Result<()> {
    let fact = base.join("dual-root-v1");
    let joint = base.join("joint-teacher-v1/mixed");
    let paired = base.join("dual-finalists-train-v1");
    let frame_dir = base.join("dual-union-dev-v1");
    let m = json_file(&fact.join("manifest.json"))?;
    let j = json_file(&joint.join("manifest.json"))?;
    let f = json_file(&frame_dir.join("manifest.json"))?;
    let frame_path = frame_dir.join("frame.jsonl");
    ensure!(
        digest(&frame_path)? == f["sha256"]
            && f["factual_manifest_sha256"] == digest(&fact.join("manifest.json"))?
    );
    let mut masks: HashMap<Key, u8> = HashMap::new();
    let reserved: BTreeSet<u64> = serde_json::from_value(m["reserved_seeds"].clone())?;
    for s in m["sources"].as_array().context("sources")? {
        let p = Path::new(s["path"].as_str().context("source")?);
        ensure!(digest(p)? == s["sha256"]);
        for r in warm::read(p)? {
            let mask = if reserved.contains(&r.seed) {
                16
            } else if r.seed % 100 == 77 {
                2
            } else {
                match r.seed % 10 {
                    8 => 4,
                    9 => 8,
                    _ => 1,
                }
            };
            let k = identity(&r.board, &r.rack, r.scores, r.bag, r.scoreless);
            *masks.entry(k).or_default() |= mask;
        }
    }
    let mut held = BTreeSet::new();
    for l in fs::read_to_string(&frame_path)?.lines() {
        let v: Value = serde_json::from_str(l)?;
        ensure!(held.insert(v["factual_ordinal"].as_u64().context("ordinal")?));
    }
    let mut dev = vec![];
    let mut ordinal = 0;
    factual::read(&fact, "dev", |r| {
        if held.contains(&ordinal) {
            let id = Id::of(&r);
            *masks.get_mut(&id.key).context("dev key")? |= 32;
            dev.push(id);
        }
        ordinal += 1;
        Ok(())
    })?;
    ensure!(dev.len() == held.len() && dev.len() == f["rows"].as_u64().context("rows")? as usize);
    ensure!(!out.exists());
    let tmp = tempfile::tempdir_in(out.parent().context("parent")?)?;
    let writer = |name: &str| -> Result<BufWriter<fs::File>> {
        Ok(BufWriter::new(fs::File::create_new(tmp.path().join(name))?))
    };
    let mut w = writer("factual.keys")?;
    factual::read(&fact, "train", |r| Id::of(&r).write(&mut w, &masks))?;
    w.flush()?;
    drop(w);
    let mut w = writer("frame.keys")?;
    for id in dev {
        id.write(&mut w, &masks)?;
    }
    w.flush()?;
    drop(w);
    let mut w = writer("finalists.keys")?;
    for g in crab_arena::finalist_data::Train::open(&paired, &fact)?.groups {
        Id::of(&g.root).write(&mut w, &masks)?;
    }
    w.flush()?;
    drop(w);
    let index = joint.join("train.index");
    ensure!(digest(&index)? == j["train"]["sha256"]["index"]);
    let b = fs::read(index)?;
    ensure!(b.len() % 32 == 0);
    let mut ids = BTreeMap::<(u32, u32), (u64, u16, u8, u8)>::new();
    for i in b.chunks_exact(32) {
        let source = u32::from_le_bytes(i[24..28].try_into()?);
        let row = u32::from_le_bytes(i[28..].try_into()?);
        let key = (
            u64::from_le_bytes(i[..8].try_into()?),
            u16::from_le_bytes(i[16..18].try_into()?),
            i[20],
            i[21],
        );
        if let Some(old) = ids.insert((source, row), key) {
            ensure!(old == key);
        }
    }
    ensure!(ids.len() as u64 == j["train"]["roots"].as_u64().context("roots")?);
    let mut w = writer("joint.keys")?;
    for (i, s) in j["sources"]
        .as_array()
        .context("joint sources")?
        .iter()
        .enumerate()
    {
        let p = Path::new(s["path"].as_str().context("path")?);
        ensure!(digest(p)? == s["sha256"]);
        let rows = warm::read_observers(p)?;
        for ((_, n), &(seed, ply, leg, seat)) in ids.range((i as u32, 0)..=(i as u32, u32::MAX)) {
            let r = rows.get(*n as usize).context("bad joint source ordinal")?;
            ensure!(
                (r.seed, r.ply, r.leg, r.seat) == (seed, ply, leg, seat)
                    && r.policy_eligible
                    && r.to_move
                    && r.split == 0
            );
            Id {
                seed,
                leg,
                seat,
                ply,
                eligible: true,
                key: identity(&r.board, &r.rack, r.scores, r.bag, r.scoreless),
            }
            .write(&mut w, &masks)?;
        }
    }
    w.flush()?;
    drop(w);
    let mut release = json!({"schema":"dual-root-key-ledger-v1","width":48,"seed":0,"leg":8,"seat":9,"ply_u16":10,"eligible":12,"membership_mask":13,"sha256_observation":16,
        "mask_bits":{"1":"fit seed, excluding calibration","2":"calibration seed mod 100 == 77","4":"source dev seed mod 10 == 8","8":"source test seed mod 10 == 9","16":"reserved recovered development seed","32":"public 687-seed grade frame"},
        "masks":"union over all canonical source observations, including observations removed from factual release; use equality to 1 for fit or 2 for calibration after also checking physical seed",
        "parents":[digest(&fact.join("manifest.json"))?,digest(&joint.join("manifest.json"))?,digest(&paired.join("manifest.json"))?,digest(&frame_dir.join("manifest.json"))?]});
    for name in ["factual.keys", "joint.keys", "finalists.keys", "frame.keys"] {
        let p = tmp.path().join(name);
        release["files"][name] = json!({"rows":fs::metadata(&p)?.len()/48,"sha256":digest(&p)?});
    }
    fs::write(
        tmp.path().join("manifest.json"),
        serde_json::to_vec_pretty(&release)?,
    )?;
    fs::rename(tmp.path(), out)?;
    Ok(())
}
