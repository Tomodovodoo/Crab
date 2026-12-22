//! Materialize the original searched reply and physical terminal result on each
//! common draw. Keep complete sibling pairs together on disk and in minibatches.
use super::*;
use crab_arena::cf_shard::Key;
use crab_core::player::searched_settlement::Policy;
use crab_inference::lane::PhysicalInput;

pub(super) const STRIDE: usize = 8 + 2 * (4 + PhysicalInput::BYTES);

fn key(k: &Key) -> Action {
    match k {
        Key::Place(s) => Action::Place(*s),
        Key::Exchange(r) => Action::Exchange(*r),
        Key::Pass => Action::Pass,
    }
}

fn group(g: &Group, lex: &Kwg, klv: &Klv, audit: bool) -> Result<(Vec<u8>, usize)> {
    let (view, field) = g.view_and_candidates()?;
    let deals = Deals::new(lex, &view);
    let mut bytes = Vec::with_capacity(STRIDE * g.world_seeds.len());
    let mut verified = 0;
    for (j, &seed) in g.world_seeds.iter().enumerate() {
        let deal = deals.sample(seed);
        ensure!(deal.responder == g.responder_racks[j]);
        let world = deals.fork(&deal);
        let offset = bytes.len();
        bytes.extend(g.seed.to_le_bytes());
        for (i, candidate) in field.iter().enumerate() {
            let s = &g.siblings[i];
            let child = world.play(candidate);
            let mut prefix = child.searched_prefix(8);
            if prefix.bag_tiles() == 0 || prefix.is_terminal() {
                break;
            }
            let before = prefix.next_view();
            let reply = (key(&s.replies[j].action), s.replies[j].score);
            if audit && j == 0 {
                ensure!(
                    prefix.advance(klv) == Some(reply),
                    "first searched reply disagrees on {} {}",
                    g.seed,
                    i
                );
                let outcome = child
                    .settle(klv, Policy::Searched, 8, 8192)
                    .map_err(anyhow::Error::msg)?;
                ensure!(
                    outcome.spread == s.settled_spreads[j] && outcome.first_reply == Some(reply)
                );
                verified += 1;
            } else {
                prefix.play_recorded(reply, klv);
            }
            if prefix.bag_tiles() == 0 || prefix.is_terminal() {
                break;
            }
            let obs = PhysicalInput::from_prefix(&prefix, &before, reply.0, reply.1, klv);
            ensure!(prefix.next_seat() == 0 && obs.context[127] == 1.);
            bytes.extend((-s.settled_spreads[j] as f32).to_le_bytes());
            obs.pack(&mut bytes);
        }
        if bytes.len() != offset + STRIDE {
            bytes.truncate(offset);
        }
    }
    Ok((bytes, verified))
}

pub(super) fn export(
    k: &Path,
    l: &Path,
    src: &Path,
    out: &Path,
    limit: usize,
    workers: usize,
) -> Result<()> {
    ensure!(workers > 0 && limit > 0 && !out.join("manifest.json").exists());
    ensure!(
        factual::digest(k)? == factual::GRAPH
            && factual::digest(l)?
                == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    fs::create_dir_all(out)?;
    let mut groups = Vec::new();
    let release = searched_root::read(src, |g| {
        if groups.len() < limit {
            groups.push(g);
        }
        Ok(())
    })?;
    let mut parts = vec![];
    let mut pairs = 0;
    let mut verified = 0;
    let mut covered = 0;
    let mut available = 0;
    for (n, chunk) in groups.chunks(128).enumerate() {
        let rows: Vec<_> = pool.install(|| {
            chunk
                .par_iter()
                .enumerate()
                .map(|(i, g)| group(g, &lex, &klv, i == 0 && (n < 2 || n % 32 == 0)))
                .collect::<Result<Vec<_>>>()
        })?;
        let name = format!("part-{n:04}.bin");
        let file = out.join(&name);
        let mut sink = BufWriter::new(fs::File::create(&file)?);
        let mut ids = vec![];
        for (g, (bytes, count)) in chunk.iter().zip(rows) {
            verified += count;
            let size = bytes.len() / STRIDE;
            pairs += size;
            available += g.world_seeds.len();
            covered += usize::from(size > 0);
            ids.push(json!([g.seed, g.leg, g.ply, g.identity, size]));
            sink.write_all(&bytes)?;
        }
        sink.flush()?;
        drop(sink);
        parts.push(json!({"file":name,"sha256":factual::digest(&file)?,"groups":ids}));
        if n % 32 == 0 {
            eprintln!("published {} parts, {} paired worlds", n + 1, pairs);
        }
    }
    let note = json!({"schema":"physical-lines-searched-two-v1","source":release,"source_release_sha256":factual::digest(&src.join("release.json"))?,"roots":groups.len(),"covered_roots":covered,"available_world_pairs":available,"pairs":pairs,"rows":2*pairs,"stride":STRIDE,"full_replays":verified,"perspective":"last mover; searched ply two","sampled_ctx127":1,"racks":"both replenished, both pre-refill kept","parts":parts});
    fs::write(out.join("manifest.tmp"), serde_json::to_vec(&note)?)?;
    fs::rename(out.join("manifest.tmp"), out.join("manifest.json"))?;
    println!(
        "roots {} paired_worlds {} verified {}",
        groups.len(),
        pairs,
        verified
    );
    Ok(())
}
