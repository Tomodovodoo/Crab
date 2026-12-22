//! End to end: `crab-arena` never tests the wrong rack model silently.
//! Without V2 weights for the KWG and KLV2, a match (`run`) and the replay
//! paths (`deep-turn`, `player-turn`) exit 4. With `--allow-racknet-v1` they
//! play, and the match record names what each player ran. Needs real
//! lexicon files: set CRAB_KWG and CRAB_KLV (NWL23). Set CRAB_RACKNET_V2 to
//! the published `crab-racknet-v2.bin` to check that a cached copy resolves
//! offline from the manifest. A match given no `--rack-model` runs
//! bayesian on its searched seats, with RackNet V2 as the proposal.
use crab_core::belief::multiset::{Meta, PARAMETERS, encode_weights};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;

struct Case {
    dir: tempfile::TempDir,
    kwg: PathBuf,
    klv: PathBuf,
}

impl Case {
    fn new() -> Option<Self> {
        let kwg = PathBuf::from(std::env::var_os("CRAB_KWG")?);
        let klv = PathBuf::from(std::env::var_os("CRAB_KLV")?);
        Some(Self { dir: tempfile::tempdir().unwrap(), kwg, klv })
    }
    /// Zero V2 weights bound to the given lexicon hashes.
    fn weights(&self, name: &str, kwg: [u8; 32], klv: [u8; 32]) -> PathBuf {
        let path = self.dir.path().join(name);
        let meta = Meta { alpha: 1., kwg_sha256: kwg, klv_sha256: klv };
        std::fs::write(&path, encode_weights(&vec![0.; PARAMETERS], &meta)).unwrap();
        path
    }
    fn sha(path: &Path) -> [u8; 32] {
        Sha256::digest(std::fs::read(path).unwrap()).into()
    }
    /// An offline arena command whose weights directory holds only `cached`
    /// (as the manifest's `crab-racknet-v2.bin`), with `model` as
    /// CRAB_RACKNET_MODEL.
    fn arena(&self, tag: &str, model: Option<&Path>, cached: Option<&Path>, allow: bool) -> Command {
        let weights = self.dir.path().join(format!("weights-{tag}"));
        std::fs::create_dir_all(&weights).unwrap();
        if let Some(c) = cached {
            std::fs::copy(c, weights.join("crab-racknet-v2.bin")).unwrap();
        }
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_crab-arena"));
        if allow {
            cmd.arg("--allow-racknet-v1");
        }
        cmd.env("CRAB_OFFLINE", "1").env("CRAB_WEIGHTS_DIR", &weights).env_remove("CRAB_RACKNET_MODEL");
        if let Some(m) = model {
            cmd.env("CRAB_RACKNET_MODEL", m);
        }
        cmd
    }
    fn code(tag: &str, mut cmd: Command) -> i32 {
        let out = cmd.output().unwrap();
        let code = out.status.code().unwrap_or(-1);
        if code != 0 && code != 4 {
            panic!("{tag}: exit {code}\n{}", String::from_utf8_lossy(&out.stderr));
        }
        code
    }
    /// Run a two-leg crab-deep-v2 mirror at a 100 ms turn cap, the first
    /// player on racknet. Returns the exit code, the record and its path.
    fn run(&self, tag: &str, model: Option<&Path>, cached: Option<&Path>, allow: bool) -> (i32, Option<serde_json::Value>, PathBuf) {
        let (code, json, record) = self.play(tag, model, cached, allow, Some("racknet/uniform"));
        if let Some(m) = &json {
            // Per player: the second player was not on racknet.
            assert!(m["racknet"][1].is_null(), "{tag}: {}", m["racknet"]);
        }
        (code, json, record)
    }
    /// The same mirror with `--rack-model RACK`, or none.
    fn play(&self, tag: &str, model: Option<&Path>, cached: Option<&Path>, allow: bool, rack: Option<&str>) -> (i32, Option<serde_json::Value>, PathBuf) {
        let record = self.dir.path().join(format!("{tag}.json"));
        let mut cmd = self.arena(tag, model, cached, allow);
        cmd.arg("run").arg(&record).arg(&self.kwg).arg("7").arg("20000")
            .arg("crab-deep-v2").arg(&self.klv).arg("crab-deep-v2").arg(&self.klv)
            .arg(self.dir.path()).arg("full").arg("100");
        if let Some(r) = rack {
            cmd.arg("--rack-model").arg(r);
        }
        let code = Self::code(tag, cmd);
        let json: Option<serde_json::Value> = record.exists().then(|| serde_json::from_slice(&std::fs::read(&record).unwrap()).unwrap());
        if let Some(m) = &json {
            // Real games: both legs played past the opening without a timeout.
            for g in m["games"].as_array().unwrap() {
                assert!(g["turns"].as_array().unwrap().len() > 10, "{tag}: short game");
                assert!(g["expired_actor"].is_null(), "{tag}: a clock expired");
            }
        }
        (code, json, record)
    }
    /// Exit codes of `deep-turn ... --rack-model racknet` and `player-turn`
    /// (whose racknet comes from the record) at a midgame turn of player 1.
    fn replays(&self, tag: &str, record: &Path, ply: usize, model: Option<&Path>, allow: bool) -> [i32; 2] {
        let mut deep = self.arena(&format!("{tag}-deep"), model, None, allow);
        deep.arg("deep-turn").arg(record).arg("0").arg(ply.to_string()).arg(&self.kwg).arg(&self.klv)
            .arg("16").arg("1").arg("--rack-model").arg("racknet");
        let mut player = self.arena(&format!("{tag}-player"), model, None, allow);
        player.arg("player-turn").arg(record).arg("0").arg(ply.to_string()).arg("crab-deep-v2").arg("--budget-ms").arg("200");
        [Self::code(&format!("{tag} deep-turn"), deep), Self::code(&format!("{tag} player-turn"), player)]
    }
}

#[test]
#[ignore = "requires CRAB_KWG and CRAB_KLV; plays a two-game match per allowed case"]
fn racknet_matches_and_replays_stop_or_record_which_model_ran() {
    let Some(c) = Case::new() else { return };
    // No V2 weights at all: exit 4 before any game, no record.
    let (code, record, _) = c.run("none", None, None, false);
    assert_eq!(code, 4);
    assert!(record.is_none());
    // Allowed: V1 plays on NWL23 and the record says so for player 1.
    let (code, record, path) = c.run("none-allowed", None, None, true);
    assert_eq!(code, 0);
    let record = record.unwrap();
    assert_eq!(record["racknet"][0], "v1 built-in");
    // Replays of player 1's midgame turn bind the same way.
    let ply = record["games"][0]["turns"].as_array().unwrap().iter().enumerate()
        .position(|(i, t)| i > 0 && t["actor"] == 0 && t["bag_count"].as_u64().unwrap() > 7)
        .expect("a midgame turn of player 1");
    assert_eq!(c.replays("replay-none", &path, ply, None, false), [4, 4]);
    assert_eq!(c.replays("replay-allowed", &path, ply, None, true), [0, 0]);
    // V2 weights for another lexicon: still not V2, so exit 4.
    let other = c.weights("other.bin", [1; 32], [2; 32]);
    let (code, record, _) = c.run("other", Some(&other), None, false);
    assert_eq!(code, 4);
    assert!(record.is_none());
    assert_eq!(c.replays("replay-other", &path, ply, Some(&other), false), [4, 4]);
    let (code, record, _) = c.run("other-allowed", Some(&other), None, true);
    assert_eq!(code, 0);
    assert_eq!(record.unwrap()["racknet"][0], "v1 built-in");
    // V2 weights for this KWG and KLV2: V2 plays, named with its SHA-256.
    let matching = c.weights("matching.bin", Case::sha(&c.kwg), Case::sha(&c.klv));
    let (code, record, matched) = c.run("matching", Some(&matching), None, false);
    assert_eq!(code, 0);
    let record = record.unwrap();
    let seen = record["racknet"][0].as_str().unwrap().to_string();
    assert!(seen.starts_with("v2 matching.bin sha256:"), "{seen}");
    // A replay binds the RackNet its record ran: this match's own turn.
    let ply = record["games"][0]["turns"].as_array().unwrap().iter().enumerate()
        .position(|(i, t)| i > 0 && t["actor"] == 0 && t["bag_count"].as_u64().unwrap() > 7)
        .expect("a midgame turn of player 1");
    assert_eq!(c.replays("replay-matching", &matched, ply, Some(&matching), false), [0, 0]);
    // The published asset, cached locally, resolves offline from the manifest.
    if let Some(asset) = std::env::var_os("CRAB_RACKNET_V2") {
        let (code, record, _) = c.run("cached", None, Some(Path::new(&asset)), false);
        assert_eq!(code, 0);
        let seen = record.unwrap()["racknet"][0].as_str().unwrap().to_string();
        assert!(seen.starts_with("v2 crab-racknet-v2.bin sha256:fba37bfe8056"), "{seen}");
    }
}

#[test]
#[ignore = "requires CRAB_KWG and CRAB_KLV; plays two-game matches"]
fn a_match_without_a_rack_model_runs_bayesian_and_records_it() {
    let Some(c) = Case::new() else { return };
    // The default is bayesian, whose proposal is RackNet: without V2 it
    // stops with exit 4 as racknet does.
    let (code, record, _) = c.play("default-none", None, None, false, None);
    assert_eq!(code, 4);
    assert!(record.is_none());
    // With matching V2 weights both searched seats run bayesian, and the
    // record stores each seat's mode and the V2 that was its proposal.
    let matching = c.weights("matching.bin", Case::sha(&c.kwg), Case::sha(&c.klv));
    let (code, record, _) = c.play("default", Some(&matching), None, false, None);
    assert_eq!(code, 0);
    let record = record.unwrap();
    assert_eq!(record["rack_belief"], serde_json::json!([{"bayesian-snis": 3.0}, {"bayesian-snis": 3.0}]), "{}", record["rack_belief"]);
    for seat in 0..2 {
        let seen = record["racknet"][seat].as_str().unwrap().to_string();
        assert!(seen.starts_with("v2 matching.bin sha256:"), "{seen}");
    }
    // Uniform stays available, and binds no RackNet.
    let (code, record, _) = c.play("uniform", None, None, false, Some("uniform/uniform"));
    assert_eq!(code, 0);
    assert!(record.unwrap()["racknet"].is_null());
}
