use super::*;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

#[derive(Clone)]
pub(super) struct Entry {
    pub(super) game: Referee,
    pub(super) tape: Tape,
    pub(super) keeps: [Rack; 2],
    pub(super) provenance: Value,
}

pub(super) fn entry(k: &Kwg, path: &Path, limit: usize) -> Result<Entry> {
    playable_entry(k, path, limit)?.context("source ended before entry")
}

// A game can settle on six scoreless turns with a full bag. Only a terminal
// confirmed by replay can be skipped. Missing actions in live positions fail.
fn playable_entry(k: &Kwg, path: &Path, limit: usize) -> Result<Option<Entry>> {
    let wave = path
        .parent()
        .and_then(Path::parent)
        .context("expected WAVE/raw/game-SEED")?;
    let manifest = path.join("manifest.json");
    let m: Value = serde_json::from_slice(&fs::read(&manifest)?)?;
    // A continuous-loop game is published atomically with its own manifest; it has no wave receipt.
    let continuous = m["schema"] == super::continuous::SCHEMA;
    ensure!(
        continuous || wave.join("generation.json").is_file(),
        "wave has no completed generation receipt"
    );
    let generation: Value = if continuous {
        m["generation"].clone()
    } else {
        serde_json::from_slice(&fs::read(wave.join("generation.json"))?)?
    };
    ensure!(
        continuous
            || generation["wave"] == m["generation"]
            || wave
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.parse::<u64>().ok())
                == m["generation"].as_u64(),
        "source wave differs"
    );
    ensure!(
        m.get("entry").is_none(),
        "entry source must be a whole game"
    );
    let seed = m["seed"].as_u64().context("missing source seed")?;
    ensure!(path.file_name().and_then(|n| n.to_str()) == Some(format!("game-{seed}").as_str()));
    let turns = path.join("turns.jsonl");
    ensure!(m["turns_sha256"] == factual::digest(&turns)?);
    let mut game = Referee::with_opening_scores(seed, [0, 0]);
    let mut tape = Tape::default();
    let mut keeps = [[0; 27]; 2];
    let text = fs::read_to_string(turns)?;
    let mut lines = text.lines().enumerate().peekable();
    while let Some((ply, line)) = lines.next() {
        let t: Value = serde_json::from_str(line)?;
        let obs = game.observation(Seat::First);
        let mover = obs.public.turn;
        ensure!(
            t["seed"] == seed && t["ply"] == ply && t["bag"] == obs.bag_size && t["seat"] == mover
        );
        if obs.public.terminal && continuous {
            let scores = View::of(&game.observation(seat(mover))).scores;
            ensure!(
                t.get("action") == Some(&Value::Null)
                    && t["terminal_spread"] == scores[0] - scores[1]
                    && lines.peek().is_none()
                    && m["turns"] == ply + 1,
                "invalid terminal entry record"
            );
            return Ok(None);
        }
        if obs.bag_size <= limit {
            ensure!(
                !obs.public.terminal && obs.bag_size > 0,
                "source lacks a playable entry"
            );
            let provenance = json!({"source_game":path,"source_seed":seed,"source_sha256":factual::digest(&manifest)?,
                "entry_turn":ply,"entry_bag":obs.bag_size,"source_split":gen0::split(seed)});
            return Ok(Some(Entry {
                game,
                tape,
                keeps,
                provenance,
            }));
        }
        let a: ActionRecord = serde_json::from_value(t["action"].clone())?;
        let action = a.action()?;
        let rack = View::of(&game.observation(seat(mover))).rack;
        let used = action.consumed();
        keeps[mover] = std::array::from_fn(|i| rack[i] - used[i]);
        play(k, &mut game, action, a.event.score)?;
        tape.push(mover, action, a.event.score);
    }
    anyhow::bail!("entry threshold never reached")
}

// The supervisor records newest whole, non-archive games first. If one ended
// too soon, extend that exact snapshot backwards. Never use newer arrivals.
fn older_sources(roster: &Path, sources: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let group = roster.ancestors().nth(2).context("missing roster group")?;
    ensure!(
        roster.file_name().is_some_and(|x| x == "roster.json")
            && group
                .file_name()
                .is_some_and(|x| x == "games" || x == "floor"),
        "only a continuous loop roster may be extended"
    );
    let index = group
        .parent()
        .context("missing loop root")?
        .join("buffer.jsonl");
    let mut whole = Vec::new();
    for line in BufReader::new(fs::File::open(index)?).lines() {
        let row: Value = serde_json::from_str(&line?)?;
        if row["stream"] != "whole" || row["split"] == "archive" {
            continue;
        }
        let dir = PathBuf::from(row["dir"].as_str().context("missing buffer path")?);
        whole.push(dir);
        if whole.last() == sources.first() {
            ensure!(
                whole.iter().rev().take(sources.len()).eq(sources.iter()),
                "roster differs from loop snapshot"
            );
            whole.truncate(whole.len() - sources.len());
            return Ok(whole);
        }
    }
    anyhow::bail!("roster missing from loop buffer")
}

#[derive(Default)]
pub(super) struct EntryRoster {
    pub(super) entries: Vec<Entry>,
    pub(super) skipped: Vec<PathBuf>,
    pub(super) replacements: Vec<PathBuf>,
}

pub(super) fn continuous_entries(
    k: &Kwg,
    roster: &Path,
    limit: usize,
    required: usize,
) -> Result<EntryRoster> {
    let sources: Vec<PathBuf> = serde_json::from_slice(&fs::read(roster)?)?;
    ensure!(
        sources.len() >= required,
        "roster too short for suffix games"
    );
    let mut result = EntryRoster::default();
    for path in &sources {
        if let Some(e) = playable_entry(k, path, limit)? {
            result.entries.push(e);
        } else {
            result.skipped.push(path.clone());
            eprintln!("no playable suffix at bag {limit} for {}", path.display());
        }
    }
    if result.entries.len() < required {
        for path in older_sources(roster, &sources)?.into_iter().rev() {
            if let Some(e) = playable_entry(k, &path, limit)? {
                eprintln!("replacement suffix source {}", path.display());
                result.replacements.push(path);
                result.entries.push(e);
                if result.entries.len() == required {
                    break;
                }
            } else {
                result.skipped.push(path);
            }
        }
    }
    ensure!(
        result.entries.len() >= required,
        "too few playable suffix sources"
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/game-7300000001075865")
    }

    // Only the words made by the four placements in the pinned tape. The
    // referee checks their scores, draws and six scoreless turns as usual.
    fn fixture_words() -> Kwg {
        fn append(nodes: &mut Vec<u32>, words: &[&str]) -> u32 {
            let mut edges = std::collections::BTreeMap::<u8, Vec<&str>>::new();
            for w in words {
                if let Some((&c, _)) = w.as_bytes().split_last() {
                    edges
                        .entry(c - b'A' + 1)
                        .or_default()
                        .push(&w[..w.len() - 1]);
                }
            }
            if edges.is_empty() {
                return 0;
            }
            let start = nodes.len();
            let end = start + edges.len();
            nodes.resize(end, 0);
            for (i, (c, prefixes)) in (start..end).zip(edges) {
                let child = append(nodes, &prefixes);
                nodes[i] = u32::from(c) << 24
                    | u32::from(prefixes.contains(&"")) << 23
                    | u32::from(i + 1 == end) << 22
                    | child;
            }
            start as u32
        }
        let mut nodes = vec![0, 0];
        nodes[1] = append(
            &mut nodes,
            &[
                "FICE", "TWIG", "NEOCON", "TE", "WO", "GO", "WEED", "TEW", "WOE", "GOD",
            ],
        );
        Kwg::from_bytes(
            &nodes
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap()
    }

    #[test]
    fn roster_extension_is_ordered_and_bound_to_the_index() -> Result<()> {
        let root = tempfile::tempdir()?;
        let roster = root.path().join("games/b00366/roster.json");
        fs::create_dir_all(roster.parent().unwrap())?;
        let sources = ["head", "tail"].map(PathBuf::from);
        fs::write(&roster, serde_json::to_vec(&sources)?)?;
        let rows = [
            ("oldest", "whole", "train"),
            ("skip", "whole", "archive"),
            ("older", "whole", "holdout"),
            ("tail", "whole", "train"),
            ("ignore", "suffix", "train"),
            ("head", "whole", "train"),
            ("newer", "whole", "train"),
        ];
        let buffer = rows.map(|(dir, stream, split)| {
            json!({"dir":dir,"stream":stream,"split":split}).to_string()
        });
        fs::write(root.path().join("buffer.jsonl"), buffer.join("\n") + "\n")?;
        let mut older = older_sources(&roster, &sources)?;
        assert_eq!(older.pop(), Some(PathBuf::from("older")));
        assert_eq!(older.pop(), Some(PathBuf::from("oldest")));
        assert!(older.is_empty());
        assert!(older_sources(&roster, &["head".into(), "older".into()]).is_err());
        assert!(older_sources(&roster, &["missing".into()]).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires CRAB_KWG for the recorded NWL23 game"]
    fn scoreless_game_is_unreachable_only_after_settlement() -> Result<()> {
        let k =
            Kwg::from_bytes(&fs::read(std::env::var("CRAB_KWG")?)?).map_err(anyhow::Error::msg)?;
        let game = fixture();
        ensure!(playable_entry(&k, &game, 20)?.is_none());
        let reached = entry(&k, &game, 71)?;
        ensure!(reached.provenance["entry_turn"] == 4);
        ensure!(reached.provenance["source_seed"] == 7300000001075865u64);
        Ok(())
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_ROSTER for a continuous loop snapshot"]
    fn continuous_roster_preserves_reachable_sources() -> Result<()> {
        let k =
            Kwg::from_bytes(&fs::read(std::env::var("CRAB_KWG")?)?).map_err(anyhow::Error::msg)?;
        let roster = PathBuf::from(std::env::var("CRAB_ROSTER")?);
        let paths: Vec<PathBuf> = serde_json::from_slice(&fs::read(&roster)?)?;
        let result = continuous_entries(&k, &roster, 20, paths.len())?;
        let actual = &result.entries;
        let mut next = 0;
        for path in &paths {
            if let Some(e) = playable_entry(&k, path, 20)? {
                ensure!(e.provenance == actual[next].provenance);
                next += 1;
            }
        }
        let mut seen = std::collections::BTreeSet::new();
        for e in actual {
            let seed = e.provenance["source_seed"].as_u64().unwrap();
            ensure!(seen.insert(seed) && !e.game.observation(Seat::First).public.terminal);
        }
        ensure!(seen.len() == paths.len());
        ensure!(result.replacements.len() == paths.len() - next);
        for (replacement, entry) in result.replacements.iter().zip(&actual[next..]) {
            ensure!(entry.provenance["source_game"] == json!(replacement));
        }
        for skipped in &result.skipped {
            ensure!(playable_entry(&k, skipped, 20)?.is_none());
        }
        println!(
            "{} playable sources, {} replacements",
            seen.len(),
            seen.len() - next
        );
        Ok(())
    }
    #[test]
    fn scoreless_game_is_skipped_but_corrupt_action_fails() -> Result<()> {
        let k = fixture_words();
        let original = fixture();
        ensure!(playable_entry(&k, &original, 20)?.is_none());
        ensure!(entry(&k, &original, 71)?.provenance["entry_turn"] == 4);
        let tmp = tempfile::tempdir()?;
        let copy = tmp.path().join(original.file_name().unwrap());
        fs::create_dir(&copy)?;
        let mut manifest: Value =
            serde_json::from_slice(&fs::read(original.join("manifest.json"))?)?;
        let turns = fs::read_to_string(original.join("turns.jsonl"))?;
        let mut records: Vec<_> = turns.lines().map(String::from).collect();
        let mut ply: Value = serde_json::from_str(&records[3])?;
        ply["action"] = Value::Null;
        records[3] = serde_json::to_string(&ply)?;
        let dest = copy.join("turns.jsonl");
        fs::write(&dest, records.join("\n") + "\n")?;
        manifest["turns_sha256"] = factual::digest(&dest)?.into();
        fs::write(copy.join("manifest.json"), serde_json::to_vec(&manifest)?)?;
        let Err(err) = playable_entry(&k, &copy, 20) else {
            anyhow::bail!("missing live action was accepted")
        };
        ensure!(err.to_string().contains("ActionRecord"));
        Ok(())
    }
}
