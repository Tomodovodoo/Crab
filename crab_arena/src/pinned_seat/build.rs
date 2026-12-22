//! This build's seat in a match against another build of Crab
//! (tools/build_match.py). The other build's arena is the referee: it plays
//! its own player in process on real clocks and starts this executable as
//! its external engine. So each build runs its own code, clock handling
//! included, and neither is rebuilt.
//!
//! Set by the runner: CRAB_BUILD_SEAT (the player), _CLOCK_MS (its starting
//! clock), _KWG, _KLV and _DIR (one receipt file per leg).
use super::*;
use crab_core::belief::RackBelief;
use serde_json::json;

/// What the referee's clock holds for us, from its offer and our own count.
/// The offer brackets it to within d/3 ms. Our count is above it by the time
/// the pipe takes, for which it gives up 1 ms a turn.
fn remaining_ns(offer: u64, bag: usize, own_ns: u64, turns: u64) -> u64 {
    let lower = lower_ns(offer, bag);
    let d = 4 * ((bag as u64).div_ceil(9) + 4);
    let upper = ((offer + 1) * d).div_ceil(3) * MS;
    own_ns.saturating_sub(turns * MS).min(upper).max(lower)
}

pub(crate) fn serve(name: &str) -> Result<()> {
    let dir = PathBuf::from(env::var_os("CRAB_BUILD_SEAT_DIR").context("missing CRAB_BUILD_SEAT_DIR")?);
    let status = serve_in(name, &dir);
    if let Err(e) = &status {
        // The referee discards an external engine's stderr.
        let _ = fs::write(dir.join("error.txt"), format!("{e:#}"));
    }
    status
}

fn serve_in(name: &str, dir: &Path) -> Result<()> {
    // The referee starts the engine once per leg, in order.
    let (leg, mut file) = match fs::File::create_new(dir.join("leg-0.jsonl")) {
        Ok(f) => (0, f),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (1, fs::File::create_new(dir.join("leg-1.jsonl"))?),
        Err(e) => return Err(e.into()),
    };
    let threads: usize = env::var("ARENA_SEARCH_THREADS")?.parse()?;
    let clock = Duration::from_millis(env::var("CRAB_BUILD_SEAT_CLOCK_MS")?.parse()?);
    let kwg = fs::read(env::var("CRAB_BUILD_SEAT_KWG")?)?;
    let klv = PathBuf::from(env::var("CRAB_BUILD_SEAT_KLV")?);
    let lex = Kwg::from_bytes(&kwg).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let mut crab = deep_variant(name, &klv, threads)?.with_context(|| format!("{name} is not a crab-deep player"))?;
    crab.rack_belief = RackBelief::searched_default();
    let racknet = crate::bind_racknet(&hash(&kwg), &hash(&fs::read(&klv)?), 0)?;
    let actual = crab.actual(name);
    write_line(&mut file, &json!({
        "executor_sha256": hash(&fs::read(env::current_exe()?)?), "leg": leg, "threads": threads,
        "clock_ms": clock.as_millis() as u64, "player": actual.player, "model_sha256": actual.model_sha256, "racknet": racknet,
    }))?;
    // The policy stream of seat 0 against an unmatched player, as `run` keys it.
    let policy = env::var("CRAB_ARENA_POLICY_SEED")?.parse::<u64>()?;
    let mut own_ns = clock.as_nanos() as u64;
    let mut previous = None;
    let mut input = std::io::stdin().lock().lines();
    let mut out = std::io::stdout().lock();
    input.next().context("no warm-up")??;
    out.write_all(reply("mc", "(Pass) 0")?.as_bytes())?;
    out.flush()?;
    for (i, request) in input.enumerate() {
        let request = request?;
        let start = Instant::now();
        let [mode, offer, bag, query]: [&str; 4] =
            request.splitn(4, ' ').collect::<Vec<_>>().try_into().map_err(|_| anyhow!("invalid engine request"))?;
        let (offer, bag) = (offer.parse::<u64>()?, bag.parse::<usize>()?);
        let pos = position::decode(query, bag, leg, previous.take(), &lex)?;
        let ply = 2 * i + leg;
        ensure!(pos.public.history.len() == ply, "bad turn index");
        let left = remaining_ns(offer, bag, own_ns, i as u64);
        let observation = pos.observation();
        let grant = Clock::game(Duration::from_nanos(left), Duration::ZERO).started_at(clock).grant(&View::of(&observation));
        let row = crab.choose(
            &lex,
            &observation,
            if bag == 0 { "end" } else { "mc" },
            grant.starting(start),
            policy ^ ((ply as u64) << 1),
        );
        // Before the reply: once it is out, the referee's own search may hold the processor.
        let elapsed = start.elapsed().as_nanos() as u64;
        out.write_all(reply(mode, &row)?.as_bytes())?;
        out.flush()?;
        write_line(&mut file, &json!({
            "ply": ply, "bag": bag, "cgp": pos.cgp(), "offer_ms": offer, "remaining_ns": left, "elapsed_ns": elapsed,
            "grant_us": grant.target.as_micros() as u64, "hard_us": grant.hard.as_micros() as u64, "belief_used": crab.take_belief_used(), "row": row,
        }))?;
        own_ns = own_ns.saturating_sub(elapsed);
        previous = Some(pos.play(&row, &lex)?);
    }
    Ok(())
}

#[test]
fn the_seat_never_believes_it_has_more_than_the_referee_does() {
    // The referee's clock falls by our time plus up to 0.9 ms of pipe a turn.
    for bank in [1_000u64, 5_000, 60_000, 300_000] {
        let (mut outer, mut own) = (bank * MS, bank * MS);
        for turn in 0..30u64 {
            let bag = 86usize.saturating_sub(turn as usize * 7);
            let offer = (outer / MS * 3 / (4 * ((bag as u64).div_ceil(9) + 4))).max(1);
            let left = remaining_ns(offer, bag, own, turn);
            assert!(left <= outer, "{bank} ms, turn {turn}: {left} of {outer}");
            assert!(outer - left < 31 * MS, "{bank} ms, turn {turn}: {left} of {outer}");
            let used = outer / 9;
            own -= used;
            outer -= used + 900_000.min(outer - used);
        }
    }
}
