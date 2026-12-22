//! Integrate the effect of changing only the first opponent reply. Select
//! with the responder's public view, then price both actions on fresh physical
//! refills consistent with the original mover's keep. Both siblings see the
//! same sampled opposing rack and pre-action bag.
use super::*;
use crab_core::player::{FixedObjective, search_fixed_scored, shortlist};

struct Budget {
    racks: usize,
    draws: usize,
    field: usize,
    inner: u64,
    salt: u64,
}

fn prices(g: &Group, lex: &Kwg, klv: &Klv, b: &Budget) -> Result<Value> {
    let (v, pair) = g.view_and_candidates()?;
    let deals = Deals::new(lex, &v);
    let mut key = Sha256::new();
    key.update(b"crab-paired-reply-advantage-v1");
    key.update(g.identity);
    key.update(b.salt.to_le_bytes());
    let mut samples = Vec::with_capacity(b.racks);
    for r in 0..b.racks {
        let seed = |draw: usize| {
            let mut h = key.clone();
            h.update((r as u64).to_le_bytes());
            h.update((draw as u64).to_le_bytes());
            u64::from_le_bytes(h.finalize()[..8].try_into().unwrap())
        };
        let deal = deals.sample(seed(0));
        let root = deals.fork(&deal);
        let mut sides = Vec::with_capacity(2);
        for c in &pair {
            let after = root.play(c);
            let v = after.reply_view().context("unexpected terminal root")?;
            let greedy = after.static_reply(klv).context("missing reply")?;
            let candidates = shortlist(lex, klv, &v, b.field);
            // Fixed inner seed deliberately independent of hidden tiles.
            let teacher = search_fixed_scored(
                lex,
                klv,
                &v,
                b.inner,
                2,
                0x657870657274,
                candidates,
                FixedObjective::MatchExpectation,
            );
            let reply = (teacher.action, teacher.score);
            let mut native = 0.;
            let mut delta = 0.;
            for d in 1..=b.draws {
                let priced = deals.fork(&deal.resample_bag(seed(d))).play(c);
                let a = priced.cutoff_with_reply(klv, 4, Some(greedy));
                native += a;
                if reply != greedy {
                    delta += priced.cutoff_with_reply(klv, 4, Some(reply)) - a;
                }
            }
            sides.push((
                native / b.draws as f64,
                delta / b.draws as f64,
                reply != greedy,
            ));
        }
        samples.push(sides);
    }
    Ok(json!({"identity":g.identity,"seed":g.seed,"ply":g.ply,"leg":g.leg,"samples":samples}))
}

pub fn run(args: &[String]) -> Result<()> {
    let [
        release,
        kwg,
        leaves,
        count,
        racks,
        draws,
        field,
        inner,
        salt,
        workers,
        out,
    ] = args
    else {
        anyhow::bail!(
            "reply-advantage RELEASE_PARTITION KWG KLV ROOTS RACKS REFILLS REPLY_FIELD INNER_WORLDS SALT WORKERS NEW_JSONL"
        )
    };
    let b = Budget {
        racks: racks.parse()?,
        draws: draws.parse()?,
        field: field.parse()?,
        inner: inner.parse()?,
        salt: salt.parse()?,
    };
    let count: usize = count.parse()?;
    let workers: usize = workers.parse()?;
    ensure!(count > 0 && b.racks >= 2 && b.draws > 0 && b.field >= 2 && b.inner > 0 && workers > 0);
    let dir = Path::new(release);
    let mut roots = Vec::with_capacity(count);
    let plan = read(dir, |g| {
        if roots.len() < count {
            roots.push(g);
        }
        Ok(())
    })?;
    ensure!(
        roots.len() == count
            && plan["candidate_policy"] == "eligible played plus strongest distinct classical"
    );
    ensure!(
        factual::digest(kwg.as_ref())? == factual::GRAPH
            && plan["klv"] == factual::digest(leaves.as_ref())?
    );
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let out = Path::new(out);
    ensure!(!out.exists());
    let mut tmp = tempfile::NamedTempFile::new_in(
        out.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    {
        let mut w = BufWriter::new(tmp.as_file_mut());
        writeln!(
            w,
            "{}",
            json!({"schema":"paired-reply-advantage-v1","release":factual::digest(&dir.join("release.json"))?,"executable":factual::digest(&std::env::current_exe()?)?,"count":count,"racks":b.racks,"draws":b.draws,"field":b.field,"inner":b.inner,"salt":b.salt,"workers":workers,"split":plan["split"],"pricing_replies":4,"columns":["native_mp","searched_first_minus_native_mp","reply_changed"]})
        )?;
        for chunk in roots.chunks(32) {
            let prices = pool.install(|| {
                chunk
                    .par_iter()
                    .map(|g| prices(g, &lex, &klv, &b))
                    .collect::<Result<Vec<_>>>()
            })?;
            for row in prices {
                writeln!(w, "{row}")?;
            }
        }
        w.flush()?;
    }
    tmp.persist_noclobber(out)?;
    Ok(())
}
