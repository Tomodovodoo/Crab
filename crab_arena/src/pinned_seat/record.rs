use super::*;
use crate::{Grant, Match, game, grant_stop};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::process::Command;

pub(super) fn policy(seed: u64) -> u64 {
    let digest = Sha256::new()
        .chain_update(b"clocked-mirror-policy-v1")
        .chain_update(seed.to_le_bytes())
        .finalize();
    u64::from_le_bytes(digest[..8].try_into().unwrap())
}

fn check_calls(m: &mut Match, leg: usize, calls: &[Call], exe: &str) -> Result<u64> {
    let policy = policy(m.seed);
    let mut outer = BANK_NS;
    let mut inner = BANK_NS;
    let mut calls = calls.iter();
    let mut ipc = 0;
    for (ply, t) in m.games[leg].turns.iter_mut().enumerate() {
        if t.actor == 1 {
            continue;
        }
        let call = calls
            .next()
            .context("missing adapter receipt or wire timeout")?;
        let d = &call.dispatch;
        let bag = t.bag_count;
        let q = (outer / MS * 3 / (4 * ((bag as u64).div_ceil(9) + 4))).max(1);
        let floor = lower_ns(q, bag);
        ensure!(
            d.leg == leg
                && d.ply == ply
                && d.cgp == t.cgp
                && d.bag == bag
                && d.seed == policy ^ ((ply as u64) << 1)
                && d.executor_sha256 == exe,
            "wrong adapter turn, seed or executable"
        );
        ensure!(
            t.budget_ms == Some(q)
                && d.budget_ms == q
                && d.lower_ns == floor
                && floor <= outer
                && d.inner_ns == inner
                && d.remaining_ns == inner.min(floor)
                && call.elapsed_ns > 0
                && call.elapsed_ns <= t.elapsed_ns
                && t.grant.is_none(),
            "clock mismatch at leg {leg} ply {ply}"
        );
        let late = t.elapsed_ns >= outer;
        ensure!(
            !late || call.elapsed_ns >= inner,
            "adapter overhead changed expiry at leg {leg} ply {ply}"
        );
        let expected = if m.players[0] == HYBRID && bag >= 2 {
            "challenger"
        } else {
            "arena"
        };
        ensure!(
            call.source == expected
                && if expected == "arena" {
                    call.grant_us == q * 1000
                } else {
                    call.grant_us <= d.remaining_ns / 1000
                },
            "wrong search grant"
        );
        if !late {
            let raw = t.row.as_deref().context("missing wire response")?;
            ensure!(
                raw.split(" [").next() == call.row.split(" [").next(),
                "wire changed move or score"
            );
            t.row = Some(call.row.clone());
        }
        t.grant = Some(Grant {
            us: call.grant_us,
            source: call.source.clone(),
            stop: grant_stop(t.elapsed_ns, call.grant_us, late).into(),
        });
        inner = inner.saturating_sub(call.elapsed_ns);
        outer = outer.saturating_sub(t.elapsed_ns);
        ipc += t.elapsed_ns - call.elapsed_ns;
    }
    ensure!(calls.next().is_none(), "extra adapter receipt");
    Ok(ipc)
}

/// The request and response files are written independently. Require a
/// one-to-one match, including the final newline and every serialized key.
fn read_calls(log: &[u8], requests: &[u8]) -> Result<Vec<Call>> {
    let calls = std::str::from_utf8(log)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<Vec<Call>, _>>()?;
    let mut before = Vec::new();
    let mut after = Vec::new();
    for call in &calls {
        write_line(&mut before, &call.dispatch)?;
        write_line(&mut after, call)?;
    }
    ensure!(
        requests == before,
        "unmatched or changed pre-search request"
    );
    ensure!(log == after, "partial or changed reply receipt");
    Ok(calls)
}

#[test]
fn dispatch_must_exist_before_each_completed_receipt() -> Result<()> {
    let c = Call {
        dispatch: Dispatch {
            leg: 1,
            ply: 1,
            seed: u64::MAX,
            cgp: "position".into(),
            bag: 31,
            exchanges: [1, 0],
            budget_ms: 10,
            inner_ns: BANK_NS,
            lower_ns: lower_ns(10, 31),
            remaining_ns: lower_ns(10, 31),
            executor_sha256: "a".repeat(64),
            request: "mid 10 31 position".into(),
        },
        elapsed_ns: 1,
        grant_us: 2,
        source: "challenger".into(),
        row: "(Pass) 0".into(),
    };
    let mut before = Vec::new();
    let mut after = Vec::new();
    write_line(&mut before, &c.dispatch)?;
    assert!(read_calls(&[], &before).is_err());
    write_line(&mut after, &c)?;
    assert_eq!(read_calls(&after, &before)?.len(), 1);
    assert!(read_calls(&after, &[]).is_err());
    assert!(read_calls(&after[..after.len() - 1], &before).is_err());
    before[5] ^= 1;
    assert!(read_calls(&after, &before).is_err());
    Ok(())
}

#[test]
fn the_raw_loser_stays_expired_and_ipc_cannot_turn_a_reply_into_a_loss() -> Result<()> {
    let offer = BANK_NS / MS * 3 / (4 * (10 + 4));
    let raw = json!({
        "args": [], "players": [HYBRID,V2], "builds_sha256":[KLV,KLV], "kwg_sha256":KWG,
        "clock_ns":BANK_NS, "seed":42,
        "games":[{"seats":[0,1],"score":[0,0],"expired_actor":0,"wall_ns":BANK_NS,
            "turns":[{"actor":0,"cgp":"board","racks":["A","B"],"bag_count":86,
                "elapsed_ns":BANK_NS,"budget_ms":offer,"row":null}]}]
    });
    let mut call = Call {
        dispatch: Dispatch {
            leg: 0,
            ply: 0,
            seed: policy(42),
            cgp: "board".into(),
            bag: 86,
            exchanges: [0, 0],
            budget_ms: offer,
            inner_ns: BANK_NS,
            lower_ns: lower_ns(offer, 86),
            remaining_ns: lower_ns(offer, 86),
            executor_sha256: "actor".into(),
            request: "mid".into(),
        },
        elapsed_ns: BANK_NS - 1,
        grant_us: 1_500_000,
        source: "challenger".into(),
        row: "(Pass) 0".into(),
    };
    let mut m: Match = serde_json::from_value(raw)?;
    assert!(check_calls(&mut m, 0, &[], "actor").is_err());
    assert!(check_calls(&mut m, 0, std::slice::from_ref(&call), "actor").is_err());
    call.elapsed_ns = BANK_NS;
    assert_eq!(check_calls(&mut m, 0, &[call], "actor")?, 0);
    let game = &m.games[0];
    assert_eq!(game.expired_actor, Some(0));
    assert!(game.turns[0].row.is_none());
    assert_eq!(game.turns[0].grant.as_ref().unwrap().stop, "expired");
    Ok(())
}

/// The positional arguments after the pin match a normal 'run'. The
/// challenger receives no physical deal seed from the adapter protocol.
pub(crate) fn run(args: &[String]) -> Result<()> {
    let [
        anchor,
        path,
        kwg,
        deal,
        clock,
        player,
        klv,
        opponent,
        other_klv,
        _work,
        mode,
        threads,
    ] = args
    else {
        anyhow::bail!(
            "pinned-v2 ANCHOR OUTPUT KWG SEED 60000 PLAYER KLV crab-deep-v2 KLV WORK strong 12"
        )
    };
    ensure!(
        matches!(player.as_str(), HYBRID | V2)
            && opponent == V2
            && klv == other_klv
            && mode == "strong"
            && threads == "12"
            && clock == "60000",
        "unsupported pinned match"
    );
    ensure!(
        Path::new(anchor).is_absolute()
            && Path::new(kwg).is_absolute()
            && Path::new(klv).is_absolute(),
        "use absolute asset paths"
    );
    let seed: u64 = deal.parse()?;
    let key = policy(seed);
    ensure!(
        env::var("CRAB_ARENA_POLICY_SEED")?.parse::<u64>()? == key,
        "wrong policy seed"
    );
    checked(anchor, ANCHOR)?;
    checked(kwg, KWG)?;
    checked(klv, KLV)?;
    let dest = Path::new(path);
    ensure!(!dest.exists(), "existing result");
    let dir = std::path::absolute(dest.with_extension("bridge"))?;
    fs::create_dir(&dir)?;
    let raw = dir.join("raw.json");
    let exe = env::current_exe()?;
    let exe_sha = hash(&fs::read(&exe)?);
    #[cfg(windows)]
    check_affinity()?;
    let mut command = Command::new(anchor);
    for (k, _) in env::vars_os() {
        if k.to_string_lossy()
            .to_ascii_uppercase()
            .starts_with("CRAB_")
        {
            command.env_remove(k);
        }
    }
    for k in [
        "CRAB_SPATIAL_LEAF_BATCH",
        "CRAB_SPATIAL_LEAF_SCORE_EMPTY",
        "CRAB_AXIAL_LANES",
        "CRAB_RESIDUAL_NORM",
        "CRAB_PACKED_OPS",
        "CRAB_CLOCKED_TRACE",
        "CRAB_SPATIAL_LEAF_MODEL",
    ] {
        command.env(k, env::var_os(k).with_context(|| format!("missing {k}"))?);
    }
    // Optional: the actor checks the checkpoint against this hash, else CrabNet v1's.
    if let Some(sha) = env::var_os(super::MODEL_SWITCH) {
        command.env(super::MODEL_SWITCH, sha);
    }
    // Old matched_search does not recognize this external pairing. The
    // old v2 seat xors its actor id (1) into the policy seed once.
    let mut wire = vec!["run".to_owned()];
    wire.extend_from_slice(&args[1..]);
    let public_args = wire.clone();
    wire[1] = raw.to_str().context("UTF-8 path")?.into();
    wire[5] = "macondo".into();
    wire[6] = exe.to_str().context("UTF-8 executable")?.into();
    let status = command
        .args(&wire)
        .env("CRAB_ARENA_POLICY_SEED", (key ^ 1).to_string())
        .env("CRAB_PINNED_DIR", &dir)
        .env("CRAB_PINNED_PLAYER", player)
        .env("CRAB_PINNED_KWG", kwg)
        .env("CRAB_PINNED_KLV", klv)
        // The driver sends stdout to the private pair log. Preserve both
        // original leg summaries for the independent clock verifier.
        .stdout(std::process::Stdio::inherit())
        .status()?;
    ensure!(
        status.success(),
        "pinned referee failed: {status}, see {}",
        dir.display()
    );
    checked(anchor, ANCHOR)?;
    checked(klv, KLV)?;
    let lex = lexicon(Path::new(kwg))?;
    let bytes = fs::read(&raw)?;
    let mut m: Match = serde_json::from_slice(&bytes)?;
    ensure!(
        m.seed == seed
            && m.players == ["macondo", V2]
            && m.policy_seed == Some(key ^ 1)
            && m.clock_ns == BANK_NS
            && m.kwg_sha256 == KWG
            && m.args == wire
            && m.games.len() == 2
            && m.crab_exe_sha256.as_deref() == Some(ANCHOR)
            && m.builds_sha256 == [exe_sha.as_str(), KLV]
            && m.cap_ms.is_none()
            && m.second_clock_ns.is_none()
            && m.crab_clock_v1.is_none()
            && m.crab_clock_v2.is_none(),
        "wrong pinned referee, assets, seats, policy or clocks"
    );
    for (leg, g) in m.games.iter().enumerate() {
        game(&m, leg, &lex, None, Some(g))?;
    }
    m.args = public_args;
    m.policy_seed = Some(key);
    m.players[0] = player.clone();
    m.builds_sha256[0] = KLV.to_owned();
    m.crab_exe_sha256 = Some(exe_sha.clone());
    let mut receipts = Vec::new();
    let mut journals = Vec::new();
    let mut ipc = Vec::new();
    for leg in 0..2 {
        let log = fs::read(dir.join(format!("leg-{leg}.jsonl")))?;
        let requests = fs::read(dir.join(format!("leg-{leg}.requests.jsonl")))?;
        let calls = read_calls(&log, &requests)?;
        receipts.push(hash(&log));
        journals.push(hash(&requests));
        ipc.push(check_calls(&mut m, leg, &calls, &exe_sha)?);
        super::replay::validate(&m, leg, &lex, Some(&calls), None)?;
    }
    let mut value = serde_json::to_value(m)?;
    value["pinned_v2"] = json!({"path":anchor,"sha256":ANCHOR,"actor":1,"transport":"persistent-v1",
        "raw_sha256":hash(&bytes),"legs_sha256":receipts,"requests_sha256":journals,"ipc_ns":ipc});
    let mut temp = tempfile::NamedTempFile::new_in(&dir)?;
    temp.write_all(&serde_json::to_vec_pretty(&value)?)?;
    temp.as_file().sync_all()?;
    temp.persist_noclobber(dest)?;
    Ok(())
}
