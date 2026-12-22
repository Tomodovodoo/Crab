//! Seal choices on the full legal field before any searched games are settled.
//! Each selector completes the declared number of worlds. The stored paired spread is
//! always from the root player's perspective.
use super::*;
use crab_core::player::{Choice, cutoff::search_deep, searched_settlement::Policy};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, time::Duration};

struct Panel {
    lex: Kwg,
    klv: Klv,
    fields: Vec<(String, SiblingField)>,
}
impl Panel {
    fn open(k: &Path, l: &Path, path: &Path, count: usize) -> Result<Self> {
        ensure!(
            factual::digest(k)? == factual::GRAPH
                && factual::digest(l)?
                    == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
        );
        let lex = gpu(Kwg::from_bytes(&fs::read(k)?))?;
        lex.word_map();
        let klv = gpu(Klv::from_bytes(&fs::read(l)?))?;
        let roster: Value = serde_json::from_slice(&fs::read(path)?)?;
        let split = roster["split"].as_str().context("split")?;
        let cat_path = Path::new(roster["catalog"].as_str().context("catalog")?);
        let sha = roster["catalog_sha256"]
            .as_str()
            .context("catalog digest")?;
        let cat = if split == "test" {
            Catalog::open_test_replay(cat_path, sha)?
        } else {
            Catalog::open(cat_path, sha, split)?
        };
        let rows = roster["rows"].as_array().context("rows")?;
        ensure!(count > 0 && count % 3 == 0);
        let mut wanted = Vec::with_capacity(count);
        for band in ["8-14", "15-30", "31+"] {
            for r in rows.iter().filter(|r| r["band"] == band).take(count / 3) {
                let id: [u8; 32] = serde_json::from_value(r["identity"].clone())?;
                wanted.push((
                    band.to_owned(),
                    id,
                    r["seed"].as_u64().context("seed")?,
                    r["ply"].as_u64().context("ply")?,
                    r["source_receipt_sha256"]
                        .as_str()
                        .context("source receipt")?,
                ));
            }
        }
        ensure!(wanted.len() == count);
        let mut fields = HashMap::new();
        let mut seen = HashSet::new();
        for shard in &cat.shards {
            if !wanted.iter().any(|r| r.4 == shard.digest()) {
                continue;
            }
            for g in shard.read(&lex, &klv, &HashSet::new(), &mut seen)? {
                if let Some((_, _, seed, ply, receipt)) = wanted.iter().find(|r| r.1 == g.identity)
                {
                    ensure!(
                        g.seed == *seed && u64::from(g.ply) == *ply && shard.digest() == *receipt
                    );
                    ensure!(fields.insert(g.identity, g).is_none());
                }
            }
        }
        let fields = wanted
            .into_iter()
            .map(|(band, id, ..)| Ok((band, fields.remove(&id).context("missing field")?)))
            .collect::<Result<_>>()?;
        Ok(Self { lex, klv, fields })
    }
}
fn pick(c: &Choice) -> Value {
    json!({"key":Key::from(c.action),"score":c.score,"worlds":c.rounds,
      "ranked":c.candidates.iter().map(|m|json!({"key":Key::from(m.action),"score":m.score,"worlds":m.samples,"mp":m.mean})).collect::<Vec<_>>()})
}

pub(super) fn select(
    k: &Path,
    l: &Path,
    roster: &Path,
    weights: &Path,
    worlds: u64,
    count: usize,
    threads: usize,
    out: &Path,
) -> Result<()> {
    ensure!(worlds >= 8 && worlds % 8 == 0 && threads > 0);
    let p = Panel::open(k, l, roster, count)?;
    let model = gpu(ReplyApprentice::load(weights))?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let mut rows = Vec::new();
    for (band, g) in p.fields {
        let v = g.input.view();
        let seed = g.seed ^ (u64::from(g.ply) << 32) ^ 0xa2ea2836;
        let budget = Duration::from_secs(600);
        let native = || {
            let start = Instant::now();
            let c = search_deep(&p.lex, &p.klv, &v, seed, start + budget, worlds, &pool);
            (c, start.elapsed().as_secs_f64())
        };
        let learned = || -> Result<_> {
            let start = Instant::now();
            let result = crab_arena::reply_backup::turn(
                &model,
                &p.lex,
                &p.klv,
                &v,
                usize::from(g.input.bag),
                seed,
                start + budget,
                worlds,
                &pool,
            )?;
            Ok((result, start.elapsed().as_secs_f64()))
        };
        let ((control, nt), ((candidate, w), lt)) = if g.identity[0] & 1 == 0 {
            let n = native();
            (n, learned()?)
        } else {
            let l = learned()?;
            (native(), l)
        };
        ensure!(
            control.rounds == worlds
                && candidate.rounds + w.correction_worlds == worlds
                && !w.fallback
        );
        let published: Vec<_> = g.actions.iter().map(|a| Key::from(a.action)).collect();
        rows.push(json!({"identity":g.identity,"seed":g.seed,"ply":g.ply,"bag":g.input.bag,"band":band,"native_seconds":nt,"learned_seconds":lt,"native":pick(&control),"learned":pick(&candidate),"published":published,"legal":w.legal,"admitted":w.admitted,"native_additions":w.added,"correction_worlds":w.correction_worlds,"guard_worlds":w.guard_worlds,"guard_fallback":w.fallback}));
    }
    let sealed = json!({"schema":"wide-first-response-picks-v1","roster_sha256":factual::digest(roster)?,"weights_sha256":factual::digest(weights)?,"worlds":worlds,"workers":threads,"rows":rows});
    fs::File::create_new(out)?.write_all(&serde_json::to_vec(&sealed)?)?;
    Ok(())
}

pub(super) fn settle(k: &Path, l: &Path, roster: &Path, picks: &Path, out: &Path) -> Result<()> {
    let sealed: Value = serde_json::from_slice(&fs::read(picks)?)?;
    ensure!(
        sealed["schema"] == "wide-first-response-picks-v1"
            && sealed["roster_sha256"] == factual::digest(roster)?
    );
    let rows = sealed["rows"].as_array().context("rows")?;
    let p = Panel::open(k, l, roster, rows.len())?;
    let sha = factual::digest(picks)?;
    fs::create_dir_all(out)?;
    for (i, ((band, g), r)) in p.fields.into_iter().zip(rows).enumerate() {
        ensure!(
            r["identity"] == json!(g.identity)
                && r["seed"] == g.seed
                && r["ply"] == g.ply
                && r["band"] == band
        );
        let path = out.join(format!("{i:03}.json"));
        let picks = ["native", "learned"].map(|arm| r[arm]["key"].clone());
        let same = picks[0] == picks[1];
        if path.exists() {
            let saved: Value = serde_json::from_slice(&fs::read(&path)?)?;
            ensure!(
                saved["picks_sha256"] == sha
                    && saved["identity"] == r["identity"]
                    && saved["picks"] == json!(picks)
                    && saved["spreads"].as_array().context("paired games")?.len()
                        == if same { 0 } else { 512 }
            );
            continue;
        }
        let view = g.input.view();
        let legal = crab_core::movegen::generate(
            &p.lex,
            &view.board,
            &[view.rack],
            usize::from(g.input.bag),
        );
        let candidates = ["native", "learned"]
            .iter()
            .map(|&arm| -> Result<Candidate> {
                let key: Key = serde_json::from_value(r[arm]["key"].clone())?;
                let action = (&key).into();
                let m = legal
                    .iter()
                    .find(|m| m.action == action)
                    .context("illegal sealed pick")?;
                ensure!(r[arm]["score"] == m.score);
                Ok(Candidate {
                    action,
                    score: m.score,
                    prior: 0.,
                    samples: 0,
                    mean: 0.,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let deals = Deals::new(&p.lex, &view);
        let spreads = (0..if same { 0 } else { 512u32 })
            .into_par_iter()
            .map(|j| -> Result<[i32; 2]> {
                let mut h = Sha256::new();
                h.update(b"crab-wide-first-response-512-v1");
                h.update(g.identity);
                h.update(j.to_le_bytes());
                let seed = u64::from_le_bytes(h.finalize()[..8].try_into()?);
                let root = deals.fork(&deals.sample(seed));
                let mut pair = [0; 2];
                for (s, c) in pair.iter_mut().zip(&candidates) {
                    *s = root
                        .play(c)
                        .settle(&p.klv, Policy::Searched, 8, 8192)
                        .map_err(anyhow::Error::msg)?
                        .spread;
                }
                Ok(pair)
            })
            .collect::<Result<Vec<_>>>()?;
        let signed = json!({"picks_sha256":sha,"identity":g.identity,"seed":g.seed,"ply":g.ply,"band":band,"picks":picks,"spreads":spreads});
        let mut tmp = tempfile::NamedTempFile::new_in(out)?;
        serde_json::to_writer(tmp.as_file_mut(), &signed)?;
        tmp.persist_noclobber(path)?;
    }
    Ok(())
}
/// Native control on every signed judge deal. Used only to measure the sampling
/// noise of the proposed training target after sealing the slope experiment.
pub(super) fn judge_control(k: &Path, l: &Path, roster: &Path, out: &Path) -> Result<()> {
    let p = Panel::open(k, l, roster, 120)?;
    let mut rows = Vec::new();
    for (band, g) in p.fields {
        let view = g.input.view();
        let deals = Deals::new(&p.lex, &view);
        let moves = super::replay::candidates(&g);
        let values = (0..512u32)
            .into_par_iter()
            .map(|j| {
                let mut h = Sha256::new();
                h.update(b"crab-independent-deep-judge-v1");
                h.update(g.identity);
                h.update(j.to_le_bytes());
                let seed = u64::from_le_bytes(h.finalize()[..8].try_into().unwrap());
                let world = deals.fork(&deals.sample(seed));
                std::array::from_fn::<_, 4, _>(|i| world.play(&moves[i]).cutoff(&p.klv, 5))
            })
            .collect::<Vec<_>>();
        rows.push(
            json!({"identity":g.identity,"seed":g.seed,"ply":g.ply,"band":band,"control":values}),
        );
    }
    fs::File::create_new(out)?.write_all(&serde_json::to_vec(&json!({"schema":"native-on-512-signed-deals-v1","roster_sha256":factual::digest(roster)?,"rows":rows}))?)?;
    Ok(())
}
