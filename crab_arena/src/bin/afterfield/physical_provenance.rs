use super::*;
use crab_arena::stream_siblings::Catalog;

fn band(bag: u8) -> usize {
    match bag {
        0..=7 => 0,
        8..=14 => 1,
        15..=30 => 2,
        _ => 3,
    }
}
pub(super) fn run(
    k: &Path,
    l: &Path,
    old: &Path,
    catalog: &Path,
    digest: &str,
    start: u64,
    out: &Path,
) -> Result<()> {
    let mut old_bands = [0usize; 4];
    let mut games = HashSet::new();
    let mut physical_seeds = HashSet::new();
    let old_plan = searched_root::read(old, |g| {
        ensure!(
            g.world_seeds.len() == 2
                && g.siblings
                    .iter()
                    .all(|a| a.replies.len() == 2 && a.settled_spreads.len() == 2)
        );
        old_bands[band(g.bag)] += 1;
        games.insert((g.seed, g.leg));
        physical_seeds.insert(g.seed);
        Ok(())
    })?;
    ensure!(
        old_plan["teacher"] == "searched-top4-2ply-both-seats-to-terminal-v1"
            && old_plan["inner"] == 8
            && old_plan["nodes"] == 8192
    );
    let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    let mut splits = vec![];
    for split in ["train", "dev"] {
        let cat = Catalog::open(catalog, digest, split)?;
        let mut ids = HashSet::new();
        let mut seeds = HashSet::new();
        let mut bands = [0usize; 4];
        let mut n = 0;
        let mut recipes = BTreeMap::<String, usize>::new();
        for s in cat.shards.iter().filter(|s| s.seed_range().end > start) {
            ensure!(s.source() == "d6" && s.generation() == 1);
            let fields = s.read(&lex, &klv, &HashSet::new(), &mut ids)?;
            for f in fields.into_iter().filter(|f| f.seed >= start) {
                ensure!(f.draws.len() == 32 && f.actions.len() == 4);
                bands[band(f.input.bag)] += 1;
                n += 1;
                seeds.insert(f.seed);
                *recipes
                    .entry(format!(
                        "{} actions x {} shared terminal deals",
                        f.actions.len(),
                        f.draws.len()
                    ))
                    .or_default() += 1;
            }
        }
        splits.push(json!({"split":split,"eligible_roots":n,"distinct_games":seeds.len(),"bag_bands":bands,"field_recipes":recipes}));
    }
    let r = json!({"schema":"physical-lines-first-receipt-v1","bands":["0–7","8–14","15–30","31+"],"old_data":{"plan":old_plan,"eligible_roots":old_bands.iter().sum::<usize>(),"distinct_games":games.len(),"distinct_physical_seeds":physical_seeds.len(),"bag_bands":old_bands,"source_release_sha256":factual::digest(&old.join("release.json"))?,"use":"replay checks and numeric parity only; two recorded deals per training action"},"training_data":{"catalog_sha256":digest,"first_physical_seed":start,"splits":splits,"actor":"D6, 128 worlds on eligible roots; other turns use shard-specific cheap D6 budgets","settlement":"four distinct root actions on 32 common physical deals, public top-four two-ply replies with eight inner worlds on both seats, 8192-node empty-bag solver","prefix":"root move and actual searched responder play; future signed terminal spread from the same physical deal","target_units":"one actual terminal result per branch, paired loss uses common ordinal","observes":"both replenished racks and both pre-refill leaves; actual responder counts in context[96..123], context[127]=1; public expectation is unseen times rack size divided by unseen total"}});
    fs::write(out, serde_json::to_vec_pretty(&r)?)?;
    println!("{r}");
    Ok(())
}
