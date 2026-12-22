//! Factual played afterboards from the paired baseline and its two fork arms.
//! Prefixes are shared across arms. Counts describe rows, not independent games.
use crab_inference::spatial::{Precision, leaf::{LeafCritic, LeafCriticInput, LeafMove}};
use crate::arena_record::{Game, Match, action, cgp, hash, rack, strong_mode};
use anyhow::{Context, Result, ensure};
use crab_core::{Seat, klv::Klv, movegen::{Action as Packed, Kwg, Prepared},
    player::{View, cutoff::joint::JointLeaf, match_expectation},
    referee::{Action, Referee}};
use serde::Deserialize;
use std::{collections::{BTreeMap,HashMap}, fs, path::Path};

#[derive(Deserialize)]
struct Receipt {
    seed: u64,
    sha256: BTreeMap<String,String>,
}

#[derive(Deserialize)]
struct Fork {
    seed: u64,
    leg: usize,
    world: u64,
    source_sha256: String,
    game: Game,
}

fn pack(mv: &Action) -> Packed {
    match mv {
        Action::Pass => Packed::Pass,
        Action::Exchange(r) => Packed::Exchange(*r),
        Action::Place(placed) => {
            let mut slots = [0; 7];
            for (dst,p) in slots.iter_mut().zip(placed) {
                *dst = (u16::from(p.square)+1)<<6 | u16::from(p.tile.letter) | u16::from(p.tile.blank)<<5;
            }
            Packed::Place(slots)
        }
    }
}

#[derive(Default,serde::Serialize)]
struct MpMetrics {
    rows: u64,
    brier: f64,
    mp_nll: f64,
    calibration: [f64;10],
}

impl MpMetrics {
    fn add(&mut self, mp:f64, outcome:f64) {
        let residual = mp-outcome;
        let p = mp.clamp(1e-12,1.-1e-12);
        self.rows+=1;
        self.brier+=residual*residual;
        self.mp_nll-=outcome*p.ln()+(1.-outcome)*(-p).ln_1p();
        self.calibration[((mp*10.) as usize).min(9)]+=residual;
    }

    fn json(&self) -> serde_json::Value {
        let n=self.rows as f64;
        serde_json::json!({"rows":self.rows,"mp_brier":self.brier/n,"mp_log_loss":self.mp_nll/n,
            "ece_10":self.calibration.iter().map(|x|x.abs()).sum::<f64>()/n})
    }
}

#[derive(Default,serde::Serialize)]
struct Metrics {
    #[serde(flatten)]
    mp: MpMetrics,
    spread_nll: f64,
}

impl Metrics {
    fn add(&mut self, mp:f64, spread_nll:f64, outcome:f64) {
        self.mp.add(mp,outcome);
        self.spread_nll+=spread_nll;
    }

    fn json(&self) -> serde_json::Value {
        let mut metrics=self.mp.json();
        metrics["spread_nll"]=(self.spread_nll/self.mp.rows as f64).into();
        metrics
    }
}

#[derive(Default)]
struct Comparisons {
    spreads: [Metrics;3],
    state_value: MpMetrics,
}

// Native match_expectation specifies continuous logistic odds. For spread NLL,
// integrate that logistic over the same integer intervals and overflow tails.
fn logistic_nll(center:f64,width:f64,spread:i32)->f64 {
    let softplus=|x:f64| x.max(0.)+(-x.abs()).exp().ln_1p();
    let hi=(f64::from(spread.clamp(-129,129))+0.5-center)/width;
    let lo=hi-1./width;
    if spread < -128 { softplus(-hi) }
    else if spread > 128 { softplus(lo) }
    else { softplus(hi)+softplus(lo)-hi-(-(-1./width).exp_m1()).ln() }
}

// MP is the average of P(S >= 0) and P(S >= 1) for the rounded spread.
fn discrete_logistic_mp(center: f64, width: f64) -> f64 {
    let above = |boundary: f64| 1. / (1. + ((boundary - center) / width).exp());
    (above(-0.5) + above(0.5)) * 0.5
}

struct Label {
    seed:u64,
    band: &'static str,
    margin: &'static str,
    opponent: usize,
    spread: i32,
    state_mp: f64,
    native_mp: f64,
    native_nll: f64,
}
#[derive(Default)]
struct Batch {
    inputs:Vec<LeafCriticInput>, labels:Vec<Vec<Label>>,
    unique_rows:u64,
    clusters:BTreeMap<(u64,usize,&'static str),Comparisons>,
    metrics:BTreeMap<(usize,&'static str,&'static str),Comparisons>,
}

impl Batch {
    fn flush(&mut self, net:&LeafCritic)->Result<()> {
        if self.inputs.is_empty() { return Ok(()); }
        self.unique_rows+=self.inputs.len() as u64;
        for (rows, groups) in self.inputs.chunks(128).zip(self.labels.chunks(128)) {
            let predictions=net.predict(rows).map_err(anyhow::Error::msg)?;
            ensure!(predictions.len()==groups.len());
            for ((y, labels), input) in predictions.into_iter().zip(groups).zip(rows) {
                let (center, width) = input.v2_prior_location_width();
                let prior_mp = discrete_logistic_mp(center, width);
                for l in labels {
                    let outcome = match l.spread.cmp(&0) {
                        std::cmp::Ordering::Less => 0.,
                        std::cmp::Ordering::Equal => 0.5,
                        std::cmp::Ordering::Greater => 1.,
                    };
                    let index = (l.spread.clamp(-129, 129) + 129) as usize;
                    ensure!(y.mp.is_finite() && y.pmf[index].is_finite());
                    let nll = -f64::from(y.pmf[index]).max(1e-30).ln();
                    let prior_nll = logistic_nll(center, width, l.spread).min(-1e-30f64.ln());
                    let cluster=self.clusters.entry((l.seed,l.opponent,l.band)).or_default();
                    cluster.state_value.add(l.state_mp,outcome);
                    cluster.spreads[0].add(l.native_mp,l.native_nll,outcome);
                    cluster.spreads[1].add(f64::from(y.mp),nll,outcome);
                    cluster.spreads[2].add(prior_mp, prior_nll, outcome);
                    for stratum in ["all", l.margin] {
                        let group = self.metrics.entry((l.opponent, l.band, stratum)).or_default();
                        group.state_value.add(l.state_mp,outcome);
                        group.spreads[0].add(l.native_mp, l.native_nll, outcome);
                        group.spreads[1].add(f64::from(y.mp), nll, outcome);
                        group.spreads[2].add(prior_mp, prior_nll, outcome);
                    }
                }
            }
        }
        self.labels.clear();
        self.inputs.clear();
        Ok(())
    }
}

// Exact prefix identity within one physical deal/leg. Shared decisions keep
// separate factual labels but pay for a single Prepared pack and GPU row.
#[derive(Default)]
struct Prefixes {
    edges: HashMap<(usize,Packed),usize>,
    rows: HashMap<usize,usize>,
}

fn replay(m:&Match, g:&Game, opponent:usize, lex:&Kwg, klv:&Klv,
    batch:&mut Batch, prefixes:&mut Prefixes)->Result<bool> {
    if g.expired_actor.is_some() { return Ok(false); }
    let mut node=0;
    let mut game=Referee::new(m.seed);
    let mut kept=[[0;27];2];
    let mut history=[LeafMove::Missing;2];
    let mut exchanges=[0;2];
    for (ply,t) in g.turns.iter().enumerate() {
        let last=ply%2;
        let next=1-last;
        let seat=|i:usize| if i==0 { Seat::First } else { Seat::Second };
        let before=game.observation(seat(last));
        ensure!(!before.public.terminal && before.public.turn==last && g.seats[last]==t.actor
            && t.bag_count==before.bag_size && t.cgp==cgp(before.public,&rack(before.own.rack)),
            "recorded position diverged at ply {ply}");
        for (i,seat) in [Seat::First,Seat::Second].into_iter().enumerate() {
            ensure!(rack(game.observation(seat).own.rack)==t.racks[i],"rack mismatch at ply {ply}");
        }
        let magpie_end=before.bag_size==0 && m.players[t.actor]=="magpie";
        let (mv,score)=action(t.row.as_deref().context("missing played move")?,&before.public.board,magpie_end)?;
        let packed=pack(&mv);
        let new_id=prefixes.edges.len()+1;
        node=*prefixes.edges.entry((node,packed)).or_insert(new_id);
        let used=packed.consumed();
        kept[last]=before.own.rack;
        for (held,used) in kept[last].iter_mut().zip(used) {
            *held=held.checked_sub(used).context("recorded move used absent tile")?;
        }
        history=[history[1],LeafMove::from_action(packed,score)];
        exchanges[last]+=u16::from(matches!(mv,Action::Exchange(_)));
        ensure!(game.play(mv,|word|lex.contains_word(word))==Ok(score),"illegal replay at ply {ply}");
        let after=game.observation(seat(next));
        // Both actual pre-refill leaves first exist after the second play.
        if ply==0 || after.public.terminal || after.bag_size==0 { continue; }
        let v=View::of(&after);
        let scores=after.public.scores;
        let margin=scores[last]-scores[next];
        let base=f64::from(margin)+f64::from(klv.leave_value(&kept[last]))-f64::from(klv.leave_value(&kept[next]));
        let row_id = *prefixes.rows.entry(node).or_insert_with(|| {
            let joint=JointLeaf::pack(v.board,kept.map(Some),next,scores,v.scoreless,after.bag_size,base);
            let input=LeafCriticInput::new(&Prepared::new(lex,&v.board),&v.board,[kept[last],kept[next]],
                joint.unseen,[scores[last],scores[next]],joint.bag,v.scoreless,history,[exchanges[last],exchanges[next]],base as f32);
            let index=batch.inputs.len();
            batch.inputs.push(input);
            batch.labels.push(Vec::new());
            index
        });
        let spread=g.score[last]-g.score[next];
        let [bias,slope]=match_expectation::coefficients(after.bag_size,1);
        let width=50./slope;
        let band=match after.bag_size {1..=7=>"1-7",8..=14=>"8-14",15..=30=>"15-30",_=>"31+"};
        batch.labels[row_id].push(Label {seed:m.seed,band,opponent,spread,
            margin:if margin < -30 {"behind>30"} else if margin>30 {"ahead>30"} else {"within30"},
            // Match the state evaluator's sampled-world convention: full post-refill
            // racks for state features, pre-refill leave equity in the margin.
            state_mp:match_expectation::state_value(base,after.bag_size,1,
                &[game.observation(seat(last)).own.rack,after.own.rack], &v.board),
            native_mp:match_expectation::value(base,after.bag_size,1,false),
            native_nll:logistic_nll(base+bias*width,width,spread)});

    }
    let obs=game.observation(Seat::First);
    ensure!(obs.public.terminal && obs.public.scores==g.score,"archive settlement mismatch");
    Ok(true)
}

/// crab-arena leaf-archive-eval ARCHIVE KWG KLV CHECKPOINT
pub fn run(args:&[String])->Result<()> {

    let [directory,kwg,klv,checkpoint]=args else {
        anyhow::bail!("expected ARCHIVE KWG KLV CHECKPOINT");
    };
    let kwg=fs::read(kwg)?;
    let lex_hash=hash(&kwg);
    let lex=Kwg::from_bytes(&kwg).map_err(anyhow::Error::msg)?;
    let klv=fs::read(klv)?;
    let klv_hash=hash(&klv);
    let klv=Klv::from_bytes(&klv).map_err(anyhow::Error::msg)?;
    let net=LeafCritic::load(Path::new(checkpoint),Precision::F16).map_err(anyhow::Error::msg)?;
    let mut report = evaluate(Path::new(directory), &lex, &klv, &lex_hash, &klv_hash, &net)?;
    report["checkpoint_sha256"] = hash(&fs::read(checkpoint)?).into();
    println!("{report}");
    Ok(())
}

pub fn evaluate(directory: &Path, lex: &Kwg, klv: &Klv, lex_hash: &str, klv_hash: &str,
    net: &LeafCritic) -> Result<serde_json::Value> {
    let started = std::time::Instant::now();
    let mut dirs=fs::read_dir(directory)?.map(|e|e.map(|e|e.path())).collect::<std::io::Result<Vec<_>>>()?;
    dirs.sort();
    let mut batch=Batch::default();
    let mut seeds=std::collections::BTreeSet::new();
    let (mut original,mut forks,mut expired,mut absent)=(0,0,0,0);
    for dir in dirs.into_iter().filter(|d| d.join("pair.json").is_file()) {
        let bytes=fs::read(dir.join("pair.json"))?;
        let source=hash(&bytes);
        let m:Match=serde_json::from_slice(&bytes)?;
        seeds.insert(m.seed);
        ensure!(!crate::gen0::in_final(m.seed),
            "development archive contains final holdout deal");
        let receipt:Receipt=serde_json::from_slice(&fs::read(dir.join("complete.json"))?)?;
        ensure!(receipt.seed==m.seed && receipt.sha256.get("pair.json")==Some(&source),
            "baseline manifest mismatch: {}",dir.display());
        ensure!(m.kwg_sha256==lex_hash && m.builds_sha256[0]==klv_hash && m.clock_ns==60_000_000_000
            && m.games.len()==2 && m.args.get(10).is_some_and(|s| strong_mode(s)),"unexpected source conditions: {}",dir.display());
        let opponent=match m.players[1].as_str() {"magpie"=>0,"macondo"=>1,_=>anyhow::bail!("unexpected opponent")};
        for (leg,g) in m.games.iter().enumerate() {
            let mut prefixes=Prefixes::default();
            original+=1;
            expired+=usize::from(!replay(&m,g,opponent,&lex,&klv,&mut batch,&mut prefixes)?);
            for arm in ["crab-deep-v2","crab-deep-refill-search"] {
                let name=format!("{leg}-{arm}.json");
                let path=dir.join(&name);
                let Some(expected)=receipt.sha256.get(&name) else {
                    ensure!(!path.try_exists()?,"unregistered fork {}",path.display());
                    absent+=1;
                    continue;
                };
                let bytes=fs::read(&path)?;
                ensure!(hash(&bytes)==*expected,"fork digest mismatch: {}",path.display());
                let f:Fork=serde_json::from_slice(&bytes)?;
                ensure!(f.seed==m.seed && f.leg==leg && f.source_sha256==source && f.world==u64::MAX
                    && f.game.seats==g.seats,"fork provenance mismatch: {}",path.display());
                forks+=1;
                expired+=usize::from(!replay(&m,&f.game,opponent,&lex,&klv,&mut batch,&mut prefixes)?);
            }
            if batch.inputs.len() >= 128 { batch.flush(&net)?; }
        }
    }
    batch.flush(&net)?;
    ensure!(!batch.metrics.is_empty(),"no eligible archived positions");
    let metrics:Vec<_>=batch.metrics.iter().map(|(&(opp,bag,margin),m)|serde_json::json!({
        "opponent":(["magpie","macondo"][opp]),"bag":bag,"margin":margin,
        "native":m.spreads[0].json(),"critic":m.spreads[1].json(),"v2_zero_residual":m.spreads[2].json(),
        "state_value_post_refill":m.state_value.json()
    })).collect();
    let clusters:Vec<_>=batch.clusters.iter().map(|(&(seed,opp,bag),m)|
        serde_json::json!({"seed":seed,"opponent":(["magpie","macondo"][opp]),"bag":bag,"sums":&m.spreads[..2],"v2_zero_residual_sums":&m.spreads[2],"state_value_post_refill_sums":&m.state_value})).collect();
    Ok(serde_json::json!({
        "clusters":clusters,"distinct_deals":seeds.len(),"elapsed_s":started.elapsed().as_secs_f64(),"unique_scored_prefixes":batch.unique_rows,"original_games":original,"fork_games":forks,"missing_forks":absent,"excluded_clock_expiries":expired,"metrics":metrics}))
}
