//! Time one searched turn under several reply-extension rules on the same
//! recorded positions: wall time, rollouts and scorer batches a turn.
//! Measurement only. The focal actor of a fixed-pair request supplies the
//! model, work cap and reply widths; each rule replaces only `reply_extend`.
use super::entry::{Played, Tape};

/// The fields of a recorded turn that replay needs. Older tapes omit the seat.
#[derive(Deserialize)]
struct Recorded { played: Played, score: i32 }
use super::*;

pub fn run(args: &[String]) -> Result<()> {
    let [request, tapes, per_band, rules, output] = args else {
        anyhow::bail!("expected REQUEST.json TAPES_DIR TURNS_PER_BAND RULE[,RULE...] OUTPUT.json (rule `none` for no extension)");
    };
    ensure!(!Path::new(output).exists(), "output exists");
    let per_band: usize = per_band.parse()?;
    let rules: Vec<Option<String>> = rules.split(',').map(|r| (r != "none").then(|| r.to_owned())).collect();
    let input = fs::read(request)?;
    let req: Request = serde_json::from_slice(&input)?;
    ensure!(req.schema == "crab-fixed-pair-v1" && (1..=12).contains(&req.workers));
    crab_arena::gen0::pin_workstation()?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(req.workers).build()?;
    let lex = Kwg::from_bytes(&req.kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&req.klv.read()?).map_err(anyhow::Error::msg)?;
    let [focal, _] = req.actors;
    let mut actor = Engine::new(focal)?;
    ensure!(actor.model.is_some(), "extension pricing requires a neural focal player");
    for rule in &rules {
        actor.config.reply_extend = rule.clone().map(Extend::All);
        actor.config.reply_search()?;
    }
    let mut seeds: Vec<u64> = fs::read_dir(tapes)?
        .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
        .collect();
    seeds.sort_unstable();
    let bands = [15..=30, 31..=100];
    let mut counts = [0usize; 2];
    let mut results = Vec::new();
    let mut warmed = false;
    for seed in seeds {
        if counts.iter().all(|&n| n >= per_band) {
            break;
        }
        let tape: Tape = serde_json::from_slice(&fs::read(Path::new(tapes).join(seed.to_string()).join("turns.json"))?)?;
        ensure!(tape.seed == seed && tape.leg == 0);
        // Late turns of older tapes keep only the ply; parse each turn when it is replayed.
        let turns = tape.turns;
        let parse = |v: &serde_json::Value| -> Result<Recorded> { Ok(serde_json::from_value(v.clone())?) };
        // Bag counts along the recorded game, to choose the first and middle turn of each band.
        let mut game = Referee::new(seed);
        let mut bags = Vec::new();
        for t in &turns {
            let first = game.observation(Seat::First);
            if first.public.terminal || first.bag_size < 15 {
                break;
            }
            let t = parse(t)?;
            bags.push(first.bag_size);
            let action = match t.played { Played::Pass => Action::Pass, Played::Place(p) => Action::Place(p), Played::Exchange(r) => Action::Exchange(r) };
            ensure!(game.play(action.try_into().map_err(anyhow::Error::msg)?, |w| lex.contains_word(w)).map_err(anyhow::Error::msg)? == t.score);
        }
        let mut selected = std::collections::BTreeSet::new();
        for (band, range) in bands.iter().enumerate() {
            let plies: Vec<usize> = (0..bags.len()).filter(|&p| range.contains(&bags[p])).collect();
            for p in [plies.first(), plies.get(plies.len() / 2)].into_iter().flatten() {
                if counts[band] < per_band && selected.insert(*p) {
                    counts[band] += 1;
                }
            }
        }
        let mut game = Referee::new(seed);
        for (ply, t) in turns.iter().enumerate() {
            if ply >= bags.len() {
                break;
            }
            let t = parse(t)?;
            if selected.contains(&ply) {
                let mover = game.observation(Seat::First).public.turn;
                let obs = game.observation(if mover == 0 { Seat::First } else { Seat::Second });
                let turn_seed = turn_seed(actor.config.policy_seed, 0, ply);
                let order: Vec<usize> = (0..rules.len()).map(|i| (i + results.len()) % rules.len()).collect();
                for &i in if warmed { &order[..0] } else { &order[..] } {
                    // One untimed pass to load and prime the scorer.
                    actor.config.reply_extend = rules[i].clone().map(Extend::All);
                    actor.choose(&lex, &klv, &View::of(&obs), obs.public, obs.bag_size, turn_seed, &workers,
                        Instant::now() + Duration::from_secs(600), None)?;
                }
                warmed = true;
                for i in order {
                    actor.config.reply_extend = rules[i].clone().map(Extend::All);
                    let tick = Instant::now();
                    let (action, score, trace) = actor.choose(&lex, &klv, &View::of(&obs), obs.public, obs.bag_size,
                        turn_seed, &workers, tick + Duration::from_secs(600), None)?;
                    let seconds = tick.elapsed().as_secs_f64();
                    let result = json!({"seed":seed, "ply":ply, "bag":obs.bag_size,
                        "rule":rules[i].as_deref().unwrap_or("none"), "seconds":seconds,
                        "unix_ms":std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis() as u64,
                        "row":render_row(action, score, &trace)});
                    // A line per timed search, so a run stopped at the end of its slot keeps what it measured.
                    use std::io::Write;
                    writeln!(fs::OpenOptions::new().create(true).append(true).open(format!("{output}.partial.jsonl"))?, "{result}")?;
                    results.push(result);
                }
            }
            let action = match t.played { Played::Pass => Action::Pass, Played::Place(p) => Action::Place(p), Played::Exchange(r) => Action::Exchange(r) };
            ensure!(game.play(action.try_into().map_err(anyhow::Error::msg)?, |w| lex.contains_word(w)).map_err(anyhow::Error::msg)? == t.score);
        }
    }
    ensure!(counts.iter().all(|&n| n == per_band), "too few recorded turns in a band: {counts:?}");
    publish(Path::new(output), &json!({"schema":"crab-extension-price-v1",
        "request_sha256":arena_record::hash(&input), "tapes":tapes, "turns_per_band":per_band,
        "rules":rules, "results":results}))
}
