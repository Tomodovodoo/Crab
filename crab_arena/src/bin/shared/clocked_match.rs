use super::*;

/// One fresh output directory per clock policy, with the same first seed for a rerun.
pub(super) fn run(args: &[String]) -> Result<()> {
    let [
        _,
        kwg,
        klv,
        checkpoint,
        root,
        pairs,
        first_seed,
        price,
        empty,
    ] = args
    else {
        anyhow::bail!(
            "gen0-gate clocked KWG KLV MODEL NEW_DIRECTORY PAIRS FIRST_SEED off|PRICE_MP_PER_SECOND SCORE_EMPTY_0_OR_1"
        );
    };
    ensure!(
        matches!(empty.as_str(), "0" | "1"),
        "choose score-empty 0 or 1 explicitly"
    );
    let pairs: usize = pairs.parse()?;
    let first_seed: u64 = first_seed.parse()?;
    ensure!(pairs > 0, "expected at least one pair");
    let last = first_seed
        .checked_add(pairs as u64 - 1)
        .context("deal seed overflow")?;
    let clock_price = if price == "off" {
        None
    } else {
        let p: f64 = price.parse()?;
        ensure!(
            p.is_finite() && p > 0.,
            "expected off or positive finite clock price"
        );
        Some(p)
    };
    let kwg = fs::canonicalize(kwg)?;
    let klv = fs::canonicalize(klv)?;
    let checkpoint = fs::canonicalize(checkpoint)?;
    let root = std::path::absolute(root)?;
    let harness = std::env::current_exe()?;
    let arena = harness.with_file_name(format!("crab-arena{}", std::env::consts::EXE_SUFFIX));
    ensure!(
        factual::digest(&kwg)? == factual::GRAPH,
        "expected NWL23 graph"
    );
    let registration = json!({
        "schema":"clocked-leafv2-v1","players":PLAYERS,"pairs":pairs,"games_per_deal":2,
        "first_seed":first_seed,"last_seed":last,"policy_seed_scheme":"gen0-gate1-common-policy-v1",
        "threads":12,"affinity":"0x555555","clock_ms":60000,"parallel_games":1,
        "kwg":factual::GRAPH,"klv":factual::digest(&klv)?,"checkpoint":checkpoint,
        "model":factual::digest(&checkpoint)?,"arena":factual::digest(&arena)?,"harness":factual::digest(&harness)?,
        "clock_price_mp_per_second":clock_price,"precision":"fp16",
        "switches":{"CRAB_SPATIAL_LEAF_DEPTH":"2","CRAB_SPATIAL_LEAF_BATCH":"128",
            "CRAB_AXIAL_LANES":"1","CRAB_RESIDUAL_NORM":"1","CRAB_PACKED_OPS":"1",
            "CRAB_SPATIAL_LEAF_TOP_TWO":"1","CRAB_SPATIAL_LEAF_SCORE_EMPTY":empty,"CRAB_CLOCKED_EXPECT_EMPTY":empty,"CRAB_CLOCKED_TRACE":"1",
            "CRAB_SPATIAL_LEAF_CLOCK_PRICE":clock_price.map(|p| p.to_string()),"CRAB_BAG_ONE_STRICT":null}
    });
    let gate = Gate {
        clocked: true,
        arena,
        kwg,
        klv,
        checkpoint,
        root,
        depth: 2,
        batch: 128,
        registration,
        pairs,
        first_seed,
        clock_ms: 60_000,
        clock_price,
    };
    gen0::pin_workstation()?;
    fs::create_dir(&gate.root).context("expected a fresh match directory")?;
    publish(&gate.root.join("registration.json"), &gate.registration)?;
    let mut points = 0.;
    let mut faults = 0;
    let mut forfeits = 0;
    let mut hashes = Vec::new();
    for i in 0..pairs {
        let m = gate.play_pair(i)?;
        let mut turns = Vec::new();
        for (leg, g) in m.games.iter().enumerate() {
            ensure!(g.seats == [leg, 1 - leg], "wrong seats");
            let mut left = [m.clock_ns; 2];
            for (ply, t) in g.turns.iter().enumerate() {
                let before = left[t.actor];
                left[t.actor] = before.saturating_sub(t.elapsed_ns);
                let row = turn(t, before, left[t.actor], empty)?;
                faults += usize::from(row["fallback"] == true);
                turns.push(
                    json!({"seed":m.seed,"policy_seed":m.policy_seed,"leg":leg,"ply":ply,
                    "actor":t.actor,"player":PLAYERS[t.actor],"turn":row}),
                );
            }
            points += if let Some(actor) = g.expired_actor {
                forfeits += 1;
                f64::from(actor == 1)
            } else {
                f64::from((g.score[leg] - g.score[1 - leg]).signum() + 1) / 2.
            };
        }
        let stem = format!("pair-{:03}", i + 1);
        let trace_path = gate.root.join(format!("{stem}-turns.json"));
        publish(&trace_path, &json!(turns))?;
        hashes.push(
            json!({"pair":factual::digest(&gate.root.join(format!("{stem}.json")))?,
            "turns":factual::digest(&trace_path)?}),
        );
    }
    let result = json!({"pairs":pairs,"games_replayed":2*pairs,"terminal_match_points":points,
        "terminal_mp_per_game":points/(2*pairs) as f64,"forfeits":forfeits,"fallbacks":faults,
        "registration_sha256":factual::digest(&gate.root.join("registration.json"))?,"sha256":hashes});
    publish(&gate.root.join("result.json"), &result)?;
    println!(
        "{points} terminal match points over {} games, {forfeits} forfeits, {faults} fallbacks",
        2 * pairs
    );
    Ok(())
}

fn turn(t: &Turn, before: u64, after: u64, empty: &str) -> Result<Value> {
    let row = t.row.as_deref().unwrap_or("");
    let get = |key| field(row, key);
    let number = |key| -> Result<u64> {
        get(key)
            .with_context(|| format!("missing {key} in {row}"))?
            .parse()
            .map_err(Into::into)
    };
    let mut v = json!({"bag":t.bag_count,"granted_ms":t.budget_ms.context("missing grant")?,
        "elapsed_ns":t.elapsed_ns,"clock_before_ns":before,"clock_left_ns":after,"row":t.row,
        "worlds":null,"candidates":null,"committed_branches":null,"committed_neural":0,
        "extensions":0,"fallback":false});
    v["hard_grant_us"] = json!(t.budget_ms.unwrap() * 1000);
    if t.row.is_none() {
        v["hard_grant_us"] = Value::Null;
        v["stop"] = json!("clock-forfeit");
        v["committed_neural"] = Value::Null;
    } else if t.bag_count >= 8 && t.actor == 0 {
        ensure!(
            get("allocator=") == Some("top-two")
                && get("packet=") == Some("128")
                && get("score-empty-leaves=") == Some(empty)
                && get("plies=") == Some("2"),
            "wrong challenger routing"
        );
        for (k, key) in [
            ("hard_grant_us", "hard-grant-us="),
            ("committed_branches", "branch-leaves="),
            ("committed_neural", "committed-leaves="),
            ("submitted_neural", "submitted-leaves="),
            ("worlds", "crab-rounds="),
            ("candidates", "candidates="),
            ("extensions", "extensions="),
            ("full_deals", "full-deals="),
            ("pair_deals", "pair-deals="),
            ("admission_us", "admission-us="),
            ("generation_us", "generation-us="),
            ("sender_wait_us", "sender-wait-us="),
            ("producer_wait_us", "producer-wait-us="),
            ("return_wait_us", "return-wait-us="),
            ("submit_us", "submit-us="),
            ("device_us", "device-us="),
            ("timed_batches", "timed-batches="),
            ("submitted_batches", "submitted-batches="),
        ] {
            v[k] = json!(number(key)?);
        }
        v["stop"] = json!(get("stop=").context("missing Top-Two stop")?);
        v["fallback"] = json!(number("spatial-leaf-fallback=")? != 0);
    } else if t.bag_count >= 8 {
        v["worlds"] = json!(number("crab-rounds=")?);
        v["candidates"] = json!(number("candidates=")?);
        v["committed_branches"] = json!(number("candidate-worlds=")?);
        v["stop"] = json!(get("race-stop=").context("missing native stop")?);
        v["fallback"] = json!(v["worlds"] == 0);
    } else if get("fallback=") == Some("expired") {
        v["fallback"] = json!(true);
        v["stop"] = json!("deadline");
        for key in ["committed_branches", "worlds", "candidates"] {
            v[key] = json!(0);
        }
    } else if t.bag_count >= 2 {
        v["worlds"] = json!(number("shallow=")?);
        v["candidates"] = json!(number("candidates=")?);
        v["committed_branches"] = json!(number("candidate-worlds=")?);
        v["finalist_pairs"] = json!(number("total-pairs=")?);
        v["screen_stop"] = json!(get("race-stop="));
        v["stop"] = json!(if v["candidates"] == 1 {
            "only-candidate"
        } else if get("complete=") == Some("true") {
            "proved"
        } else if get("pair-proved=") == Some("true") {
            "finalist-separated"
        } else {
            "finalist-incomplete"
        });
    } else if t.bag_count == 1 {
        v["committed_branches"] = json!(0);
        v["worlds"] = json!(number("worlds=")?);
        v["candidates"] = json!(
            get("finalists=")
                .context("missing finalists")?
                .split('/')
                .next()
                .unwrap()
                .parse::<usize>()?
        );
        v["guard_candidates"] = json!(
            get("guard-candidates=")
                .map(str::parse::<usize>)
                .transpose()?
        );
        v["postdraw_leaves_searched"] = json!(number("searched=")?);
        v["stop"] = json!(
            get("guard-stop=")
                .or_else(|| get("certified="))
                .context("missing certified guard")?
        );
    } else {
        v["committed_branches"] = json!(0);
        v["worlds"] = json!(0);
        v["candidates"] = json!(number("candidates=")?);
        let spread = get("spread=")
            .or_else(|| get("spread-contradicts="))
            .context("missing empty-bag result")?;
        v["stop"] = json!(if spread.parse::<i32>().is_ok() {
            "proved-spread"
        } else if spread == "no-time" {
            "wdl-proved-no-time"
        } else if spread == "unproved" {
            "deadline-wdl"
        } else {
            "incomplete-spread"
        });
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn price_and_empty_policy_survive_the_turn_receipt() {
        let row = concat!(
            "8D BIfOLDS 74 [search=spatial-leaf allocator=top-two packet=128 plies=2 ",
            "score-empty-leaves=0 hard-grant-us=9642857 branch-leaves=640 committed-leaves=608 ",
            "submitted-leaves=624 crab-rounds=72 candidates=64 extensions=1 full-deals=8 pair-deals=64 ",
            "admission-us=123 generation-us=92 sender-wait-us=17 producer-wait-us=31 return-wait-us=5 ",
            "submit-us=10 device-us=9 timed-batches=5 submitted-batches=6 stop=ClockPrice spatial-leaf-fallback=0]",
        );
        let sample = Turn {
            actor: 0,
            bag_count: 86,
            budget_ms: Some(3214),
            elapsed_ns: 3_808_000_000,
            row: Some(row.into()),
        };
        let t = turn(&sample, 60_000_000_000, 56_192_000_000, "0").unwrap();
        assert_eq!(t["committed_branches"], 640);
        assert_eq!(t["committed_neural"], 608);
        assert_eq!(t["hard_grant_us"], 9_642_857);
        assert_eq!(t["granted_ms"], 3214);
        assert_eq!(t["stop"], "ClockPrice");
        assert!(turn(&sample, 60_000_000_000, 56_192_000_000, "1").is_err());
        let wrong = Turn {
            row: Some(row.replace("allocator=top-two", "allocator=halving")),
            ..sample
        };
        assert!(turn(&wrong, 60_000_000_000, 56_192_000_000, "0").is_err());
    }
}
