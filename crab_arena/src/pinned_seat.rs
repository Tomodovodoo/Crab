//! Match a new player against the exact champion from the 192-pair check.
//! The pinned binary stays the referee and owns the native v2 session for
//! each whole game. It knows one line protocol for an external player. We
//! implement that protocol here, running Crab in the external seat.
mod position;
mod record;
mod replay;

use crate::{Kwg, action, cgp, deep_variant, hash, rack, spatial_leaf};
use anyhow::{Context, Result, anyhow, ensure};
use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    io::{BufRead, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

pub(super) use record::run;
pub(super) use replay::archive;

const ANCHOR: &str = "82ec67de979c442bb49149f4adc3086f53636ddd3854d7079c911ce9f67ed64a";
/// The hybrid's checkpoint unless CRAB_PINNED_MODEL_SHA256 names another: CrabNet v1.
const MODEL: &str = "dae89e43fc681dc8d3ba432cfbc9162b418a8d8b1b93c46c2f7564f9fc433f8b";
const MODEL_SWITCH: &str = "CRAB_PINNED_MODEL_SHA256";
const KWG: &str = "950492fe8d4c75ad5e595c756d10c5ec671a711fe5b21a5dd05eef63b21d688f";
const KLV: &str = "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03";
const HYBRID: &str = "crab-deep-hybrid";
const V2: &str = "crab-deep-v2";
const BANK_NS: u64 = 60_000_000_000;
const MS: u64 = 1_000_000;

/// Windows inherits the parent's current affinity at process creation.
/// Check the wrapper before it creates the referee, and the actor before
/// it starts any worker. A late change to the wrapper alone cannot fix
/// the masks of existing descendants.
#[cfg(windows)]
fn check_affinity() -> Result<()> {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
    let (mut current, mut system) = (0, 0);
    // Both output words are valid for this synchronous query.
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut current, &mut system) } == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    ensure!(
        current == 0x555555,
        "wrong clocked process affinity {current:#x}"
    );
    Ok(())
}

fn checked(path: impl AsRef<Path>, expected: &str) -> Result<Vec<u8>> {
    let bytes = fs::read(path.as_ref()).with_context(|| path.as_ref().display().to_string())?;
    ensure!(
        hash(&bytes) == expected,
        "changed {}",
        path.as_ref().display()
    );
    Ok(bytes)
}

/// The SHA-256 the hybrid's checkpoint must have: MODEL, or the switch's value.
fn model_sha256(switch: Option<String>) -> Result<String> {
    let Some(sha) = switch else { return Ok(MODEL.into()) };
    ensure!(
        sha.len() == 64 && sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
        "{MODEL_SWITCH} must be a lowercase SHA-256"
    );
    Ok(sha)
}

fn lexicon(path: &Path) -> Result<Kwg> {
    let lex = Kwg::from_bytes(&checked(path, KWG)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    Ok(lex)
}

/// The referee only sends q = max(1, floor(3 * remaining_ms / d)).
/// Recover the lower edge of that interval, never its midpoint. At the
/// clamped minimum even a sub-millisecond bank is possible.
fn lower_ns(q: u64, bag: usize) -> u64 {
    let d = 4 * (bag as u64).div_ceil(9).saturating_add(4);
    if q <= 1 { 0 } else { (q * d).div_ceil(3) * MS }
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
struct Dispatch {
    leg: usize,
    ply: usize,
    seed: u64,
    cgp: String,
    bag: usize,
    exchanges: [u16; 2],
    budget_ms: u64,
    inner_ns: u64,
    lower_ns: u64,
    remaining_ns: u64,
    executor_sha256: String,
    request: String,
}

#[derive(Serialize, Deserialize)]
struct Call {
    #[serde(flatten)]
    dispatch: Dispatch,
    elapsed_ns: u64,
    grant_us: u64,
    source: String,
    row: String,
}

fn write_line(log: &mut impl Write, value: &impl Serialize) -> Result<()> {
    let mut line = serde_json::to_vec(value)?;
    line.push(b'\n');
    log.write_all(&line)?;
    Ok(())
}

/// The old parser consumes a ranked row, winner line or variation according
/// to the mode. It checks the raw placement points with its own referee.
fn reply(mode: &str, row: &str) -> Result<String> {
    let plain = row.split(" [").next().context("missing action")?;
    let (play, score) = plain.rsplit_once(' ').context("missing points")?;
    let _ = score.parse::<i32>()?;
    let text = match mode {
        "strongend" => format!("1) {play} ({score})"),
        "peg" => format!("1: {plain}\nWinner: {play}"),
        "mid" | "late" | "mc" => format!("ARENA_INFER_COUNT 0\nSim winner: {play}\nIters\n{plain}"),
        _ => anyhow::bail!("unexpected wire mode {mode}"),
    };
    Ok(format!("{text}\nARENA_END\n"))
}

pub(super) fn serve() -> Result<()> {
    let dir = PathBuf::from(env::var_os("CRAB_PINNED_DIR").context("missing adapter directory")?);
    let status = serve_in(&dir);
    if let Err(e) = &status {
        // The pinned arena discards the external engine's stderr.
        let _ = fs::write(dir.join("error.txt"), format!("{e:#}"));
    }
    status
}

fn serve_in(dir: &Path) -> Result<()> {
    #[cfg(windows)]
    check_affinity()?;
    ensure!(
        env::var("ARENA_SEARCH_THREADS")? == "12",
        "wrong thread count"
    );
    let (leg, mut file) = match fs::File::create_new(dir.join("leg-0.jsonl")) {
        Ok(f) => (0, f),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            (1, fs::File::create_new(dir.join("leg-1.jsonl"))?)
        }
        Err(e) => return Err(e.into()),
    };
    let mut requests = fs::File::create_new(dir.join(format!("leg-{leg}.requests.jsonl")))?;
    // Nothing in these retired private tables is still running. Keep them
    // until the external session ends so teardown never races the opponent.
    let mut retired = Vec::new();
    let executor_sha256 = hash(&fs::read(env::current_exe()?)?);
    let name = env::var("CRAB_PINNED_PLAYER")?;
    ensure!(
        matches!(name.as_str(), HYBRID | V2),
        "unsupported challenger"
    );
    let lex = lexicon(Path::new(&env::var("CRAB_PINNED_KWG")?))?;
    let klv = PathBuf::from(env::var("CRAB_PINNED_KLV")?);
    checked(&klv, KLV)?;
    if name == HYBRID {
        checked(
            env::var("CRAB_SPATIAL_LEAF_MODEL")?,
            &model_sha256(env::var(MODEL_SWITCH).ok())?,
        )?;
    }
    let actor = deep_variant(&name, &klv, 12)?.context("missing D6 player")?;
    // The pinned referee uses an unmatched pair on the wire and xors
    // actor 1 into v2's seed. Undo the same mask here for actor 0.
    let policy = env::var("CRAB_ARENA_POLICY_SEED")?.parse::<u64>()? ^ 1;
    let mut inner_ns = BANK_NS;
    let mut previous = None;
    let mut input = std::io::stdin().lock().lines();
    let mut out = std::io::stdout().lock();
    let warmup = input.next().context("no warm-up")??;
    ensure!(
        warmup == format!("mc 50 86 {}15 ABCDEFG/ 0/0 0", "15/".repeat(14)),
        "bad warm-up"
    );
    out.write_all(reply("mc", "(Pass) 0")?.as_bytes())?;
    out.flush()?;
    for (i, request) in input.enumerate() {
        let request = request?;
        let [mode, offer, bag, query]: [&str; 4] = request
            .splitn(4, ' ')
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| anyhow!("invalid engine request"))?;
        let budget_ms = offer.parse::<u64>()?;
        let bag = bag.parse::<usize>()?;
        ensure!(
            (1..=60000).contains(&budget_ms) && bag <= 86,
            "invalid clock or bag"
        );
        ensure!(
            mode == crate::external_mode("strong", "macondo", bag, budget_ms),
            "wrong wire mode"
        );
        let pos = position::decode(query, bag, leg, previous.take(), &lex)?;
        let ply = 2 * i + leg;
        ensure!(pos.public.history.len() == ply, "bad turn index");
        let seed = policy ^ ((ply as u64) << 1);
        let lower_ns = lower_ns(budget_ms, bag);
        let remaining_ns = inner_ns.min(lower_ns);
        let remaining = Duration::from_nanos(remaining_ns);
        let observation = pos.observation();
        let dispatch = Dispatch {
            leg,
            ply,
            seed,
            cgp: pos.cgp(),
            bag,
            exchanges: spatial_leaf::exchanges(&pos.public),
            budget_ms,
            inner_ns,
            lower_ns,
            remaining_ns,
            executor_sha256: executor_sha256.clone(),
            request: request.clone(),
        };
        // The referee can kill the child on a timeout. Record the request
        // in an unbuffered file before search, on the outer clock.
        write_line(&mut requests, &dispatch)?;
        let mut cleanup = Default::default();
        let start = Instant::now();
        let row = actor.choose_with_clock(
            &lex,
            &observation,
            if bag == 0 { "end" } else { "mc" },
            start + Duration::from_millis(budget_ms),
            seed,
            Some(crate::crab::GameClock {
                start,
                remaining,
                hard: start + remaining,
                // The pinned referee's bank is every player's starting clock.
                initial: Duration::from_nanos(BANK_NS),
            }),
            &mut cleanup,
        );
        let elapsed_ns = start.elapsed().as_nanos() as u64;
        if bag == 1 {
            retired.push(cleanup);
        }
        let (deadline, source) = actor.take_grant().context("missing grant")?;
        let call = Call {
            dispatch,
            elapsed_ns,
            grant_us: deadline.saturating_duration_since(start).as_micros() as u64,
            source: source.into(),
            row,
        };
        inner_ns = inner_ns.saturating_sub(elapsed_ns);
        previous = Some(pos.play(&call.row, &lex)?);
        // The old engine ends the child immediately after the final response.
        // Persist the receipt before returning that response.
        write_line(&mut file, &call)?;
        out.write_all(reply(mode, &call.row)?.as_bytes())?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_defaults_to_fit144_and_takes_a_registered_hash() -> Result<()> {
        assert_eq!(model_sha256(None)?, MODEL);
        let fit206 = "8bb24621fcfc4ace0fe2e66fd6e36669e6bbbff4fe68f413c28bc6fda4691b82";
        assert_eq!(model_sha256(Some(fit206.into()))?, fit206);
        assert!(model_sha256(Some("dae89e43".into())).is_err());
        assert!(model_sha256(Some(fit206.to_uppercase())).is_err());
        Ok(())
    }

    #[test]
    fn wire_replies_keep_move_and_score_without_private_trace() -> Result<()> {
        for (row, plain) in [
            ("A7 W.RD 14 [secret]", "A7 W.RD 14"),
            ("(Pass) 0 [secret]", "(Pass) 0"),
            ("-ABC 0 [secret]", "-ABC 0"),
        ] {
            for mode in ["strongend", "mid", "late", "peg"] {
                let text = reply(mode, row)?;
                assert!(text.ends_with("\nARENA_END\n") && !text.contains("secret"));
                assert!(
                    text.contains(plain)
                        || text.contains(&format!(
                            "{} ({})",
                            plain.rsplit_once(' ').unwrap().0,
                            plain.rsplit_once(' ').unwrap().1
                        ))
                );
            }
        }
        Ok(())
    }
}
