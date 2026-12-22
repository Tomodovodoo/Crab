use super::*;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    path: PathBuf,
    sha256: String,
}
impl Artifact {
    fn verify(&self) -> Result<()> {
        ensure!(
            digest(&self.path)? == self.sha256,
            "artifact changed: {}",
            self.path.display()
        );
        Ok(())
    }
    fn seeds(&self) -> Result<BTreeSet<u64>> {
        self.verify()?;
        let text = fs::read_to_string(&self.path)?;
        let mut seeds = BTreeSet::new();
        for line in text.lines() {
            ensure!(seeds.insert(line.parse()?), "duplicate seed");
        }
        Ok(seeds)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    checkpoint_sha256: String,
    version: String,
    exposed_seeds: Artifact,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    parent: Artifact,
    producers: Vec<Artifact>,
    policies: Vec<Policy>,
    judge_seeds: Artifact,
}
fn set(v: &Value) -> Result<BTreeSet<u64>> {
    serde_json::from_value(v.clone()).map_err(Into::into)
}

/// Freeze the complete parent + incoming producer list. An unknown behavior
/// checkpoint, reused physical seed, or judge exposure aborts publication.
pub(super) fn run(plan_path: &Path, output: &Path) -> Result<()> {
    let bytes = fs::read(plan_path)?;
    let plan: Plan = serde_json::from_slice(&bytes)?;
    ensure!(plan.schema == "dual-selfplay-ingest-v1" && !plan.producers.is_empty());
    plan.parent.verify()?;
    let base = json_file(&plan.parent.path)?;
    ensure!(base["schema"] == SCHEMA && base["kwg"] == GRAPH);
    let prior = set(&base["exposed_source_seeds"])?;
    let mut held = set(&base["reserved_seeds"])?;
    let judge = plan.judge_seeds.seeds()?;
    ensure!(
        !judge.is_empty() && judge.is_disjoint(&prior),
        "judge seed already exposed"
    );
    let mut checkpoint_exposure = if base.get("ingest").is_some() {
        set(&base["ingest"]["checkpoint_exposed_seeds"])?
    } else {
        BTreeSet::new()
    };
    ensure!(
        judge.is_disjoint(&checkpoint_exposure),
        "judge overlaps parent checkpoint exposure"
    );
    let mut policy = BTreeMap::new();
    for p in &plan.policies {
        ensure!(
            p.checkpoint_sha256.len() == 64
                && p.checkpoint_sha256.bytes().all(|b| b.is_ascii_hexdigit())
                && !p.version.trim().is_empty()
        );
        let ledger = p.exposed_seeds.seeds()?;
        ensure!(
            judge.is_disjoint(&ledger) && held.is_disjoint(&ledger),
            "judge overlaps checkpoint exposure"
        );
        checkpoint_exposure.extend(ledger);
        ensure!(
            policy.insert(p.checkpoint_sha256.as_str(), p).is_none(),
            "duplicate policy registration"
        );
    }
    let mut manifests = Vec::<PathBuf>::new();
    let mut seen = HashSet::new();
    for s in base["sources"].as_array().context("base producer list")? {
        let p = PathBuf::from(s["manifest"].as_str().context("missing parent path")?);
        if seen.insert(p.clone()) {
            ensure!(
                digest(&p)? == s["manifest_sha256"],
                "parent producer changed"
            );
            manifests.push(p);
        }
    }
    let mut fresh = BTreeSet::new();
    let mut used = BTreeSet::new();
    for producer in &plan.producers {
        producer.verify()?;
        ensure!(seen.insert(producer.path.clone()), "source already present");
        let m = json_file(&producer.path)?;
        let cps = m["config"]["checkpoint_sha256"]
            .as_array()
            .context("checkpoint identities missing")?;
        ensure!(cps.len() == 2);
        for c in cps {
            let id = c.as_str().context("checkpoint digest")?;
            ensure!(
                policy.contains_key(id),
                "unregistered behavior checkpoint {id}"
            );
            used.insert(id.to_string());
        }
        for s in m["shards"].as_array().context("producer shards")? {
            let path = producer
                .path
                .with_file_name(s["file"].as_str().context("source shard")?);
            ensure!(digest(&path)? == s["sha256"]);
            for r in warm::read(&path)? {
                ensure!(
                    !checkpoint_exposure.contains(&r.seed) && !prior.contains(&r.seed) && !judge.contains(&r.seed) && !held.contains(&r.seed),
                    "incoming seed previously exposed or reserved: {}",
                    r.seed
                );
                fresh.insert(r.seed);
            }
        }
        manifests.push(producer.path.clone());
    }
    ensure!(!fresh.is_empty() && used.len() == policy.len());
    held.extend(&judge);
    let tmp = tempfile::tempdir_in(output.parent().context("output parent")?)?;
    let sources = tmp.path().join("sources.txt");
    let reserve = tmp.path().join("reserve.txt");
    let list = manifests
        .iter()
        .map(|p| p.to_str().context("UTF-8 path"))
        .collect::<Result<Vec<_>>>()?
        .join("\n");
    fs::write(&sources, list)?;
    fs::write(
        &reserve,
        held.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n"),
    )?;
    ensure!(!output.exists());
    let release = tmp.path().join("release");
    super::publish(&sources, &reserve, &release)?;
    let mpath = release.join("manifest.json");
    let mut m = json_file(&mpath)?;
    fs::write(release.join("ingest-plan.json"), bytes)?;
    m["ingest"] = json!({
        "plan_sha256":digest(&release.join("ingest-plan.json"))?,
        "parent_sha256":plan.parent.sha256,"fresh_physical_seeds":fresh,
        "judge_seeds":judge,"checkpoint_exposed_seeds":checkpoint_exposure,"versions":policy.iter().map(|(id,p)|(*id,&p.version)).collect::<BTreeMap<_,_>>()
    });
    fs::write(mpath, serde_json::to_vec_pretty(&m)?)?;
    fs::rename(release, output)?;
    Ok(())
}
