//! Price a frozen fixed-work union while keeping the CUDA device available
//! for training during CPU-only tactical rollouts. The live actor scores the
//! same observations directly through its bounded search pipeline.
use anyhow::{Context, Result, ensure};
use crab_arena::{
    root_field::{root_equity, shortlist_by_equity},
    searched_root::afterfield::{Scorer, Work, square_leaf},
};
use crab_core::{
    Observation as GameObservation,
    belief::{Belief, Settings, history::History},
    klv::Klv,
    movegen::{Kwg, generate},
    player::{Candidate, View, cutoff, midgame::ReplySearch},
    referee::{Draw, Public},
};
use crab_inference::lane::{OUTPUT, Observation, SearchedScorer, square_match_points};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

type Leaf = (Observation, f32, i32);

struct Evaluation<'a> {
    lex: &'a Kwg,
    klv: &'a Klv,
    view: &'a View,
    workers: &'a rayon::ThreadPool,
    rounds: u64,
    seed: u64,
    until: Instant,
    directory: PathBuf,
}

impl Evaluation<'_> {
    /// Fixed work keeps every candidate alive. A neutral 0.5 score measures
    /// the exact contribution of native bypasses plus 0.5 per encoded leaf.
    /// The neural value cannot affect a CPU policy's earlier public decisions.
    fn stage(
        &self,
        file: &Path,
        c: &Candidate,
        policy: ReplySearch,
        belief: Option<&Belief>,
    ) -> Result<()> {
        if file.is_file() {
            return Ok(());
        }
        let mut body = vec![];
        let mut failure = None;
        let choice = cutoff::search_counterplay_afterboards(
            self.lex,
            self.klv,
            self.view,
            vec![c.clone()],
            self.seed,
            self.until,
            self.rounds,
            self.workers,
            cutoff::RolloutSchedule {
                total_plies: 4,
                batch_size: 128,
                allocation: cutoff::Allocation::Confidence,
            },
            Some(cutoff::PublicReplies { policy, belief }),
            |v, a, s, board| square_leaf(self.klv, v, a, s, board),
            |rows, _, out| {
                for row in rows {
                    let (obs, anchor, margin) = match row {
                        Ok(x) => x,
                        Err(e) => {
                            failure = Some(format!("{e:#}"));
                            return false;
                        }
                    };
                    body.extend(anchor.to_le_bytes());
                    body.extend(margin.to_le_bytes());
                    obs.pack(&mut body);
                    out.push(0.5);
                }
                true
            },
        );
        if let Some(message) = failure {
            anyhow::bail!(message);
        }
        ensure!(choice.rounds == self.rounds && choice.candidates[0].samples == self.rounds);
        let mut bytes = choice.candidates[0].mean.to_le_bytes().to_vec();
        bytes.extend(body);
        let temporary = file.with_extension(format!("{}.tmp", std::process::id()));
        fs::write(&temporary, bytes)?;
        fs::rename(temporary, file)?;
        Ok(())
    }

    fn rows(
        &self,
        c: &Candidate,
        index: usize,
        prior: &str,
        policy_name: &str,
        policy: ReplySearch,
        belief: Option<&Belief>,
    ) -> Result<PathBuf> {
        let path = self
            .directory
            .join(format!("{index}-{prior}-{policy_name}.bin"));
        self.stage(&path, c, policy, belief)?;
        Ok(path)
    }
}

fn read(path: &Path, rounds: u64) -> Result<(f64, Vec<Leaf>)> {
    let bytes = fs::read(path)?;
    let width = 8 + Observation::PACKED;
    ensure!(
        bytes.len() >= 8
            && (bytes.len() - 8) % width == 0
            && (bytes.len() - 8) / width <= rounds as usize
    );
    let neutral = f64::from_le_bytes(bytes[..8].try_into()?);
    ensure!((0.0..=1.0).contains(&neutral));
    let leaves = bytes[8..]
        .chunks_exact(width)
        .map(|r| {
            Ok((
                Observation::unpack(&r[8..]).map_err(anyhow::Error::msg)?,
                f32::from_le_bytes(r[..4].try_into()?),
                i32::from_le_bytes(r[4..8].try_into()?),
            ))
        })
        .collect::<Result<_>>()?;
    Ok((neutral, leaves))
}

pub(super) fn run(
    mode: &str,
    lex: &Kwg,
    leaves: &str,
    obs: &GameObservation<'_, Public, Vec<Draw>>,
    seed: u64,
    position: (u64, usize, usize),
    source_hash: &str,
    args: &[String],
) -> Result<()> {
    let [cache, n, threads, tail @ ..] = args else {
        anyhow::bail!("expected cache, worlds, threads and stage arguments");
    };
    let rounds: u64 = n.parse()?;
    let threads: usize = threads.parse()?;
    ensure!(obs.bag_size >= 8 && rounds > 1 && (1..=12).contains(&threads));
    // Independent witness tapes allow paired uncertainty estimates. Forced
    // moves are priced even if both root rankings omit them.
    let (tail, seed, forced) = match tail.iter().position(|s| s == "--witness") {
        Some(i) => {
            ensure!(
                i + 3 < tail.len(),
                "expected a tape seed and at least two witness moves"
            );
            (&tail[..i], tail[i + 1].parse()?, &tail[i + 2..])
        }
        None => (tail, seed, &[][..]),
    };
    let until = Instant::now() + Duration::from_secs(3600);
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let v = View::of(obs);
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let id = format!(
        "v1/{source_hash}/{:?}/{seed}/{rounds}/{}/{}",
        position,
        super::hash(&fs::read(std::env::current_exe()?)?),
        super::hash(&fs::read(leaves)?)
    );
    let directory = Path::new(cache).join(super::hash(id.as_bytes()));
    fs::create_dir_all(&directory)?;
    let run = Evaluation {
        lex,
        klv: &klv,
        view: &v,
        workers: &workers,
        rounds,
        seed,
        until,
        directory,
    };
    let (legal, admitted, mut model) = if mode == "square-stage" {
        let [count] = tail else {
            anyhow::bail!("expected classical staging width")
        };
        let legal = generate(lex, &v.board, &[v.rack], obs.bag_size);
        let eq = root_equity(&klv, &v.rack, &legal);
        let width: usize = count.parse()?;
        ensure!(width > 0);
        let field = shortlist_by_equity(&legal, &eq, &eq, &eq, width);
        (legal, field, None)
    } else {
        let [admission, value] = tail else {
            anyhow::bail!("expected admission and full-square weights")
        };
        use std::io::Read;
        let mut magic = [0; 8];
        fs::File::open(value)?.read_exact(&mut magic)?;
        ensure!(&magic == b"CRABAF02");
        let mut proposal = Scorer::load(admission.as_ref())?;
        let (legal, eq, rank) = proposal
            .rank(lex, &klv, &v, &workers, until, &mut Work::default())?
            .context("incomplete root ranking")?;
        let field = shortlist_by_equity(&legal, &eq, &eq, &rank, 16);
        drop(proposal);
        (
            legal,
            field,
            Some(
                SearchedScorer::load_afterfield_wave(value.as_ref(), 64)
                    .map_err(anyhow::Error::msg)?,
            ),
        )
    };
    let belief = History::new(Settings::default(), 0x4c40555d19f104dd)
        .posterior(lex, &klv, obs, until)
        .map_err(anyhow::Error::msg)?;
    let render = |c: &Candidate| super::crab::render_row(c.action, c.score, "");
    let admission: Vec<_> = admitted.iter().map(render).collect();
    let field = if forced.is_empty() {
        admitted
    } else {
        let mut field = vec![];
        for row in forced {
            let (mv, score) = super::action(row, &obs.public.board, false)?;
            let packed = legal
                .iter()
                .find(|m| m.score == score && super::Action::try_from(m.action).as_ref() == Ok(&mv))
                .with_context(|| format!("witness move absent from legal field: {row}"))?;
            ensure!(
                !field.iter().any(|c: &Candidate| c.action == packed.action),
                "duplicate witness move"
            );
            field.push(Candidate {
                action: packed.action,
                score: packed.score,
                prior: 0.,
                samples: 0,
                mean: 0.,
            });
        }
        field
    };
    let mut arms = vec![];
    for (prior, b) in [("uniform", None), ("carried", belief.as_deref())] {
        for (name, policy) in [
            ("static", ReplySearch::Static),
            ("counterplay", ReplySearch::Counterplay),
        ] {
            let mut means = Vec::new();
            let mut encoded_counts = Vec::new();
            let mut all = Vec::new();
            for c in &field {
                let i = legal
                    .iter()
                    .position(|m| m.action == c.action)
                    .context("missing legal candidate")?;
                let file = run.rows(c, i, prior, name, policy, b)?;
                if model.is_some() {
                    let turn = means.len();
                    let (neutral, rows) = read(&file, rounds)?;
                    means.push((render(c), neutral));
                    encoded_counts.push((render(c), rows.len()));
                    all.extend(rows.into_iter().map(|row| (turn, row)));
                }
            }
            if let Some(net) = &mut model {
                for chunk in all.chunks(128) {
                    let obs = chunk
                        .iter()
                        .map(|(_, row)| row.0.clone())
                        .collect::<Vec<_>>();
                    let mut raw = vec![];
                    net.predict(&obs, &mut raw).map_err(anyhow::Error::msg)?;
                    ensure!(raw.len() == chunk.len() * OUTPUT);
                    for ((i, (_, anchor, margin)), y) in chunk.iter().zip(raw.chunks_exact(OUTPUT))
                    {
                        let mover = square_match_points(y, *anchor, *margin);
                        ensure!((0.0..=1.0).contains(&mover));
                        // The fourth mover is the root opponent.
                        means[*i].1 += (f64::from(1.0 - mover) - 0.5) / rounds as f64;
                    }
                }
                means.sort_by(|a, b| b.1.total_cmp(&a.1));
                arms.push(
                    serde_json::json!({"prior":prior,"policy":name,"worlds":rounds,
                    "value_rows":all.len(),"encoded":encoded_counts,"ranked":means}),
                );
            }
        }
    }
    println!(
        "{}",
        serde_json::json!({"position":position,"seed":seed,"bag":obs.bag_size,
        "legal":legal.len(),"admission":admission,"requested":forced,"actions":field.iter().map(render).collect::<Vec<_>>(),
        "racks":belief.as_ref().map(|p|p.racks),"arms":arms})
    );
    Ok(())
}
