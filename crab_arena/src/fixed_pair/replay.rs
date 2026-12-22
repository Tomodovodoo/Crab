use super::*;
use crab_core::{Observation, player::shortlist};

#[derive(Deserialize)]
struct Receipt {
    sha256: String,
}

#[derive(Deserialize)]
struct Pair {
    schema: String,
    request_sha256: String,
    seed: u64,
    forfeits: u64,
    fallbacks: u64,
    games: Vec<Game>,
}

fn read_pair(dir: &Path) -> Result<(Request, Pair)> {
    let input = fs::read(dir.join("request.json"))?;
    let output = fs::read(dir.join("games.json"))?;
    let receipt: Receipt = serde_json::from_slice(&fs::read(dir.join("receipt.json"))?)?;
    ensure!(arena_record::hash(&output) == receipt.sha256);
    let req: Request = serde_json::from_slice(&input)?;
    let pair: Pair = serde_json::from_slice(&output)?;
    ensure!(req.schema == "crab-fixed-pair-v1" && pair.schema == "crab-fixed-pair-result-v1");
    ensure!(arena_record::hash(&input) == pair.request_sha256 && req.seed == pair.seed);
    ensure!(pair.fallbacks == 0 && pair.forfeits == 0 && pair.games.len() == 2);
    Ok((req, pair))
}

fn visit_turns(pair: &Pair, lex: &Kwg,
    mut visit: impl FnMut(usize, usize, &Turn, &Observation<Public, Vec<crab_core::referee::Draw>>, &crab_core::referee::Action) -> Result<()>
) -> Result<()> {
    for (leg, game) in pair.games.iter().enumerate() {
        ensure!(game.seats == [leg, 1-leg] && game.expired_actor.is_none());
        let mut state = Referee::new(pair.seed);
        for (ply, turn) in game.turns.iter().enumerate() {
            let seat = state.observation(Seat::First).public.turn;
            let obs = state.observation(if seat == 0 { Seat::First } else { Seat::Second });
            ensure!(game.seats[seat] == turn.actor && obs.bag_size == turn.bag_count);
            ensure!(arena_record::cgp(obs.public, &arena_record::rack(obs.own.rack)) == turn.cgp);
            let (action, score) = arena_record::action(turn.row.as_deref().context("missing move")?, &obs.public.board, false)?;
            visit(leg, ply, turn, &obs, &action)?;
            ensure!(state.play(action, |w| lex.contains_word(w)).map_err(anyhow::Error::msg)? == score);
        }
        let obs = state.observation(Seat::First);
        ensure!(obs.public.terminal && obs.public.scores == game.score);
    }
    Ok(())
}

/// Count static ranks only. Pair outcomes stay inside the replay verifier.
pub fn rank_census(args: &[String]) -> Result<()> {
    let [manifest, output] = args else { anyhow::bail!("expected PAIR_DIRECTORIES.json OUTPUT.json") };
    let manifest = fs::read(manifest)?;
    let dirs: Vec<PathBuf> = serde_json::from_slice(&manifest)?;
    let (first, _) = read_pair(dirs.first().context("empty manifest")?)?;
    let lex = Kwg::from_bytes(&first.kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&first.klv.read()?).map_err(anyhow::Error::msg)?;
    let mut seeds = std::collections::BTreeSet::new();
    let mut counts = [[[0_u64; 64]; 3]; 2];
    for dir in dirs {
        let (req, pair) = read_pair(&dir)?;
        ensure!(seeds.insert(pair.seed) && req.kwg.sha256 == first.kwg.sha256 && req.klv.sha256 == first.klv.sha256);
        ensure!(req.actors[0].player == "crab-deep-spatial-leaf" && req.actors[1].player == "crab-deep-v2");
        ensure!(req.actors[0].work.cap == first.actors[0].work.cap
            && req.actors[0].depth == first.actors[0].depth
            && req.actors[0].model.as_ref().map(|m| &m.sha256) == first.actors[0].model.as_ref().map(|m| &m.sha256));
        visit_turns(&pair, &lex, |_, _, turn, obs, played| {
            if obs.bag_size >= 8 {
                let view = View::of(obs);
                let field = if turn.actor == 0 { cutoff::deep_candidates(&lex, &klv, &view) }
                    else { shortlist(&lex, &klv, &view, 64) };
                let rank = field.iter().position(|c| crab_core::referee::Action::try_from(c.action).as_ref() == Ok(played))
                    .context("played move absent from actor's static field")?;
                let band = usize::from(obs.bag_size > 14) + usize::from(obs.bag_size > 30);
                counts[turn.actor][band][rank] += 1;
            }
            Ok(())
        })?;
    }
    let mut rows = vec![];
    for (id, actor) in counts.iter().enumerate() {
        for (band, hist) in actor.iter().enumerate() {
            rows.push(json!({"actor":first.actors[id].player, "band":band, "turns":hist.iter().sum::<u64>(),
                "beyond16":hist[16..].iter().sum::<u64>(), "beyond32":hist[32..].iter().sum::<u64>(),
                "rank_histogram":hist.as_slice()}));
        }
    }
    publish(Path::new(output), &json!({"schema":"crab-fixed-rank-census-v1",
        "deals":seeds.len(), "manifest_sha256":arena_record::hash(&manifest), "rows":rows}))
}

#[derive(Deserialize)]
struct Root {
    turns: PathBuf,
    sha256: String,
    seed: u64,
    ply: usize,
    bag: usize,
}

use super::entry::{Played,PlayedTurn,Tape};

/// One preselected root per independent searched self-play deal. A completed
/// root can be resumed after a fit takes the card.
pub fn saturation(args: &[String]) -> Result<()> {
    let [request, plan, output, stage] = args else { anyhow::bail!("expected REQUEST.json ROOTS.json OUTPUT_DIR STAGE") };
    let field_test = matches!(stage.as_str(),"field-halving-2048"|"field-top-two-8192"|"field-top-two-2048");
    ensure!(field_test || matches!(stage.as_str(),"1"|"2"|"producer-128"|"producer-1024"|"halving-curve"));
    let input = fs::read(request)?;
    let req: Request = serde_json::from_slice(&input)?;
    let plan = fs::read(plan)?;
    let roots: Vec<Root> = serde_json::from_slice(&plan)?;
    let run_hash = arena_record::hash(&[arena_record::hash(&input), arena_record::hash(&plan),
        crab_arena::factual::digest(&std::env::current_exe()?)?].join("/").into_bytes());
    ensure!(req.schema=="crab-fixed-pair-v1" && (1..=12).contains(&req.workers));
    let mut seeds = std::collections::BTreeSet::new();
    ensure!(roots.iter().all(|r| r.bag>=8 && seeds.insert(r.seed)));
    let out = Path::new(output).join(stage);
    fs::create_dir_all(&out)?;
    let registration = out.join("run.json");
    if registration.exists() {
        ensure!(serde_json::from_slice::<String>(&fs::read(registration)?)? == run_hash);
    } else {
        publish(&registration, &json!(run_hash))?;
    }
    crab_arena::gen0::pin_workstation()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(req.workers).build()?;
    let lex = Kwg::from_bytes(&req.kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&req.klv.read()?).map_err(anyhow::Error::msg)?;
    let [focal, _] = req.actors;
    ensure!(focal.score_empty && focal.depth==[2;3] && focal.field_size.unwrap_or(64)==64);
    let mut engine = Engine::new(focal)?;
    let mut model = engine.model.as_mut().context("missing neural scorer")?.borrow_mut();
    for (ordinal,root) in roots.into_iter().enumerate() {
        let dest = out.join(format!("{}.json", root.seed));
        if dest.exists() {
            let old:serde_json::Value=serde_json::from_slice(&fs::read(&dest)?)?;
            ensure!(old["run"]==run_hash && old["seed"]==root.seed && old["ply"]==root.ply && old["stage"]==stage.as_str());
            continue;
        }
        let bytes = fs::read(&root.turns)?;
        ensure!(arena_record::hash(&bytes)==root.sha256);
        let tape: Tape = serde_json::from_slice(&bytes)?;
        ensure!(tape.seed==root.seed && tape.leg==0 && root.ply<tape.turns.len());
        let mut game=Referee::new(root.seed);
        for (i,raw) in tape.turns.into_iter().take(root.ply).enumerate() {
            let t: PlayedTurn = serde_json::from_value(raw)?;
            ensure!(t.ply==i && t.seat==game.observation(Seat::First).public.turn);
            let mv=match t.played { Played::Pass=>Action::Pass, Played::Place(p)=>Action::Place(p), Played::Exchange(r)=>Action::Exchange(r) };
            ensure!(game.play(mv.try_into().map_err(anyhow::Error::msg)?,|w|lex.contains_word(w)).map_err(anyhow::Error::msg)?==t.score);
        }
        let obs=game.observation(if game.observation(Seat::First).public.turn==0 { Seat::First } else { Seat::Second });
        ensure!(obs.bag_size==root.bag);
        let view=View::of(&obs);
        let role_seed=|label:&str| -> Result<u64> {
            let hash=arena_record::hash(format!("search-saturation-v2/{ordinal}/{label}").as_bytes());
            Ok(u64::from_str_radix(&hash[..16],16)?)
        };
        let selection_seed=role_seed(if stage=="2" {"reference"} else {"selection"})?;
        let price_seed=role_seed("pricing")?;
        let mut rows:Vec<serde_json::Value>=vec![];
        let mut unique=std::collections::BTreeMap::new();
        let field_cap=if stage.ends_with("8192"){8192}else{2048};
        let top_two=!stage.contains("halving");
        let arms:&[(u64,bool,usize)]=if stage=="1" {&[(2048,true,64),(2048,false,64),(8192,true,64)]}
        else if field_test { &[(field_cap,top_two,32),(field_cap,top_two,16),(field_cap,top_two,64)] }
        else if stage=="producer-128" { &[(128,true,12),(128,false,12)] }
        else if stage=="producer-1024" { &[(1024,true,12),(1024,false,12)] }
        else if stage=="halving-curve" { &[(1024,false,64),(2048,false,64),(4096,false,64)] } else {
            let prior:serde_json::Value=serde_json::from_slice(&fs::read(Path::new(output).join("1").join(dest.file_name().unwrap()))?)?;
            ensure!(prior["run"]==run_hash && prior["seed"]==root.seed && prior["price_seed"]==price_seed);
            rows=serde_json::from_value(prior["arms"].clone())?;
            ensure!(rows.len()==3);
            for c in cutoff::deep_candidates(&lex,&klv,&view) {
                let name=render_row(c.action,c.score,"");
                if rows.iter().any(|r|r["move"]==name.trim_end_matches(" []")) { unique.insert(c.action,c); }
            }
            &[(19000,true,64)]
        };
        for &(cap,top_two,field_size) in arms {
            let options=spatial_leaf::FixedSearch { budget:cap, depth:2, top_two, field_size, score_empty:true, known_opponent:None };
            let tick=Instant::now();
            let (choice,trace)=model.fixed(&lex,&klv,&view,obs.public,selection_seed,tick+Duration::from_secs(600),&pool,options)?;
            let elapsed=tick.elapsed().as_secs_f64();
            unique.entry(choice.action).or_insert_with(||choice.candidates[0].clone());
            rows.push(json!({"allocator":if top_two {"top-two"} else {"halving"},"cap":cap,"field_size":field_size,
                "move":render_row(choice.action,choice.score,"").trim_end_matches(" []"),"seconds":elapsed,"trace":trace}));
        }
        let priced=if unique.len()>1 {
            Some(model.price_switches(&lex,&klv,&view,obs.public,unique.into_values().collect(),price_seed,256,&pool)?)
        } else {None};
        for row in &mut rows {
            let fresh=priced.as_ref().map(|p| p.candidates.iter().find(|c|
                row["move"]==render_row(c.action,c.score,"").trim_end_matches(" []"))
                .context("missing priced choice").map(|c|c.mean)).transpose()?;
            row["fresh_mp"]=json!(fresh);
        }
        publish(&dest,&json!({"run":run_hash,"seed":root.seed,"ply":root.ply,"bag":root.bag,
            "stage":stage,"selection_seed":selection_seed,"price_seed":price_seed,"fresh_worlds":if priced.is_some(){256}else{0},
            "arms":rows}))?;
    }
    Ok(())
}
