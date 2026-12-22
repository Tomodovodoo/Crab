use crate::{crab::render_row, spatial_leaf};
use anyhow::{Context, Result, ensure};
use crab_arena::arena_record::{self, Game, Turn};
use crab_core::{Rack, Seat, klv::Klv, movegen::{Action,Kwg}, player::{View,cutoff,endgame::v2,last_draw},
                referee::{Public, Referee}};
use serde::Deserialize;
use serde_json::json;
use std::{cell::RefCell, fs, path::{Path,PathBuf}, rc::Rc, time::{Duration,Instant}};

use crab_core::player::cutoff::greedy::Scorer;
use crab_core::player::cutoff::greedy::reply::ReplySearch;
use crab_inference::spatial::leaf::{LeafCriticInput, LeafSlots};

/// Every fixed-work scorer pads its packets to this many rows.
const FIXED_BATCH: usize = 128;

#[cfg(feature = "stage2")]
pub mod batch;
pub mod late_price;
mod replay;
mod entry;
pub mod extension_price;
pub use replay::{rank_census, saturation};

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Asset { path:PathBuf, sha256:String }
impl Asset {
    fn read(&self)->Result<Vec<u8>> {
        let data=fs::read(&self.path)?;
        ensure!(arena_record::hash(&data)==self.sha256,"asset digest mismatch: {}",self.path.display());
        Ok(data)
    }
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Work { unit:String, cap:Cap }
#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(untagged)]
enum Cap { All(u64), ByBand([u64;3]) }
impl Cap {
    fn bands(self)->[u64;3] {
        match self { Self::All(n)=>[n;3], Self::ByBand(ns)=>ns }
    }
}
#[derive(Clone, Deserialize)]
#[serde(from = "ActorSpec")]
struct Actor {
    player:String, model:Option<Asset>, precision:String, allocator:String, score_empty:bool,
    batch:usize, depth:[usize;3], work:Work, late_nodes:u64, policy_seed:u64,
    field_size:Option<usize>,
    score_empty_by_band:Option<[bool;3]>,
    /// `oracle` deals the opponent's real kept tiles in every sampled world.
    /// It measures what perfect inference of those tiles would be worth and
    /// reads hidden state, so no playing configuration may set it.
    opponent_kept:Option<String>,
    /// The same kind of oracle for the late search at bags 2 to 7, whichever
    /// search the actor runs there: `kept` deals the opponent's real kept
    /// tiles in every sampled world and `rack` its whole real rack. Any player
    /// may set it, for measurement only.
    late_oracle:Option<String>,
    reply_k:usize, reply_plies:String, reply_field:String, response_k:Option<usize>, reply_later_k:Option<usize>, late_empty_nodes:Option<u64>, late_stage_worlds:Option<u64>,
    /// Selective extension of every-ply searched rollouts: `hotspot`, or
    /// `never` and `always` for checking against fixed depths. One rule, or
    /// one rule or null for each band: 14 and below, 15-30, 31+.
    reply_extend:Option<Extend>,
}
#[derive(Clone, Deserialize, PartialEq, Debug)]
#[serde(untagged)]
enum Extend { All(String), ByBand([Option<String>;3]) }
impl Extend {
    fn bands(&self) -> [Option<&str>;3] {
        match self { Self::All(s) => [Some(s.as_str());3], Self::ByBand(b) => std::array::from_fn(|i| b[i].as_deref()) }
    }
}
impl Actor {
    fn extension_at(&self, bag:usize) -> Option<&str> {
        self.reply_extend.as_ref().and_then(|e| e.bands()[usize::from(bag>14)+usize::from(bag>30)])
    }
    fn reply_search(&self) -> Result<ReplySearch> {
        let mut reply = ReplySearch::new(self.reply_k, &self.reply_plies).and_then(|r| r.with_field(&self.reply_field)).and_then(|r| r.with_later_k(self.reply_later_k)).and_then(|r| r.with_extension_by_band(self.reply_extend.as_ref().map_or([None;3], Extend::bands))).map_err(anyhow::Error::msg)?;
        if let Some(cap) = self.late_empty_nodes {
            ensure!(reply.late(2) && matches!(cap,64|512|4096), "invalid late empty-bag node cap");
            reply.empty_nodes=cap;
        }
        reply.late_stage_worlds = self.late_stage_worlds;
        reply.with_response_k(self.response_k.unwrap_or(reply.response_k)).map_err(anyhow::Error::msg)
    }
}
/// An actor as a request writes it. A search setting the request omits takes
/// the value in use: sequential halving over 64 candidates at 2,048 branch
/// leaves a turn, six plies at bags 8-14 and four above, with the network
/// scoring empty-bag leaves. `tools/fixed_pair_gate.py` fills the same values
/// before it writes a request, so a registered request states them.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ActorSpec {
    player:String, model:Option<Asset>, late_nodes:u64, policy_seed:u64,
    precision:Option<String>, allocator:Option<String>, score_empty:Option<bool>,
    batch:Option<usize>, depth:Option<[usize;3]>, work:Option<Work>,
    field_size:Option<usize>, score_empty_by_band:Option<[bool;3]>,
    opponent_kept:Option<String>,
    late_oracle:Option<String>,
    reply_k:Option<usize>, reply_plies:Option<String>, reply_field:Option<String>, response_k:Option<usize>, reply_later_k:Option<usize>, late_empty_nodes:Option<u64>, late_stage_worlds:Option<u64>,
    /// Selective extension of every-ply searched rollouts: `hotspot`, or
    /// `never` and `always` for checking against fixed depths. One rule, or
    /// one rule or null for each band: 14 and below, 15-30, 31+.
    reply_extend:Option<Extend>,
}
impl From<ActorSpec> for Actor {
    fn from(s:ActorSpec)->Self {
        let neural=s.player=="crab-deep-spatial-leaf";
        let name=|neural_value:&str,native:&str| if neural {neural_value.to_owned()} else {native.to_owned()};
        let reply_k=s.reply_k.unwrap_or(1);
        let greedy_halving = reply_k == 1 && s.allocator.as_deref().unwrap_or("halving") == "halving";
        Self {
            precision:s.precision.unwrap_or_else(||name("fp16","native")),
            allocator:s.allocator.unwrap_or_else(||name("halving","native")),
            score_empty:s.score_empty.unwrap_or(neural),
            batch:s.batch.unwrap_or(if neural {FIXED_BATCH} else {0}),
            depth:s.depth.unwrap_or(if !neural {[6;3]} else if greedy_halving {[6,4,4]} else {[4,2,2]}),
            work:s.work.unwrap_or_else(||Work{unit:name(if reply_k>1 {"net-evaluations"} else {"branch-leaves"},"worlds"),
                cap:Cap::All(if neural {2048} else {1024})}),
            player:s.player, model:s.model, late_nodes:s.late_nodes, policy_seed:s.policy_seed,
            field_size:s.field_size, score_empty_by_band:s.score_empty_by_band,
            opponent_kept:s.opponent_kept, late_oracle:s.late_oracle,
            reply_k, reply_field:s.reply_field.unwrap_or_else(||"static".into()), reply_plies:s.reply_plies.unwrap_or_else(||"first".into()), response_k:s.response_k, reply_later_k:s.reply_later_k, late_empty_nodes:s.late_empty_nodes, late_stage_worlds:s.late_stage_worlds, reply_extend:s.reply_extend,
        }
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema:String, seed:u64, kwg:Asset, klv:Asset, actors:[Actor;2], workers:usize, shared_late:String,
    #[serde(default)] entry:Option<entry::Entry>,
    #[serde(default)] entry_both_seats:bool,
}
struct Engine<S = LeafSlots> {
    config:Actor,
    model:Option<Rc<RefCell<spatial_leaf::Actor<S>>>>,
    table:v2::Table,
    /// The request's bag 2-7 search: paired halving in place of flat coverage.
    pruned_late:bool,
}
impl Engine {
    fn new(config:Actor)->Result<Self> {
        Self::with_scorer(config, None)
    }

    fn with_scorer(config:Actor, shared:Option<Rc<RefCell<spatial_leaf::Actor>>>)->Result<Self> {
        Self::with_model(config, |model, batch, empty| {
            crab_arena::weights::verified_model(&model.path, &model.sha256, "the actor's model")?;
            match shared {
                Some(scorer) => Ok(scorer),
                None => Ok(Rc::new(RefCell::new(spatial_leaf::Actor::fixed_model(&model.path, batch, empty)?))),
            }
        })
    }
}

impl<S: Scorer<LeafCriticInput>> Engine<S> {
    // Table::clear retains parked move lists. A hit can bypass the generator's
    // early cutoff and change node accounting under a fixed cap.
    fn reset_late_search(&mut self) {
        self.table = v2::Table::new(1 << 18);
    }
    fn with_model(config: Actor, load: impl FnOnce(&Asset, usize, bool) -> Result<Rc<RefCell<spatial_leaf::Actor<S>>>>) -> Result<Self> {
        validate_actor(&config)?;
        let model = config.model.as_ref().map(|asset| {
            let empty = config.score_empty_by_band.unwrap_or([config.score_empty;3]).contains(&true);
            load(asset, config.batch, empty)
        }).transpose()?;
        Ok(Self{config,model,table:v2::Table::new(1<<18),pruned_late:false})
    }
    /// `known` holds opponent tiles the caller read from hidden state for an
    /// oracle actor, see `hidden_tiles`. Every other caller passes `None`.
    fn choose(&mut self, lex:&Kwg, klv:&Klv, v:&View, public:&Public, bag:usize, seed:u64,
        workers:&rayon::ThreadPool, until:Instant, known:Option<Rack>)->Result<(Action,i32,String)> {
        let cap=self.config.late_nodes;
        if bag==0 {
            return crab_arena::native_d6::empty(&self.table,lex,v,until,cap);
        }
        if bag==1 {
            return crab_arena::native_d6::last_draw(&self.table,lex,klv,v,until,cap);
        }
        if (bag>=8 || self.config.reply_search()?.late(bag)) && let Some(model)=&mut self.model {
            let band=if bag<=14 {0} else if bag<=30 {1} else {2};
            let options = spatial_leaf::FixedSearch { budget:self.config.work.cap.bands()[band], depth:self.config.depth[band],
                top_two:self.config.allocator=="top-two", field_size:self.config.field_size.unwrap_or(64),
                score_empty:self.config.score_empty_by_band.unwrap_or([self.config.score_empty;3])[band],
                known_opponent:known };
            let (choice,trace)=model.borrow_mut().fixed_with_reply(lex,klv,v,public,seed,until,workers,options,
                self.config.reply_search()?,self.config.work.unit=="net-evaluations")?;
            return Ok((choice.action,choice.score,trace));
        }
        let late=(2..=7).contains(&bag);
        ensure!(known.is_none() || late,"hidden tiles reached the native search outside bags 2 to 7");
        let pruned=late && self.pruned_late;
        let (action,score,trace)=crab_arena::native_d6::deep(lex,klv,v,seed,until,crab_arena::native_d6::PINNED_WORLDS,workers,pruned,known)?;
        let oracle=known.map_or(String::new(),|k| format!(" late-oracle={} opponent-known={}",
            self.config.late_oracle.as_deref().unwrap_or("unset"),k.iter().map(|&n|u32::from(n)).sum::<u32>()));
        Ok((action, score, format!("{trace}{oracle}")))
    }
}

fn turn_seed(role:u64,leg:usize,ply:usize)->u64 {
    let mut x=role ^ (leg as u64).wrapping_mul(0xd1b54a32d192ed03) ^ (ply as u64).wrapping_mul(0x9e3779b97f4a7c15);
    x=(x^(x>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x=(x^(x>>27)).wrapping_mul(0x94d049bb133111eb);
    x^(x>>31)
}

fn validate_actor(config: &Actor) -> Result<()> {
    ensure!(config.late_nodes>0);
    ensure!(matches!(config.late_oracle.as_deref(), None | Some("kept" | "rack")),"unknown late oracle");
    if let Some(budget) = config.late_stage_worlds {
        ensure!(config.reply_search()?.late(2) && config.work.unit=="net-evaluations" && (1..=1024).contains(&budget),
            "a late stage budget requires a searched low-bag actor");
    }
    match config.player.as_str() {
        "crab-deep-v2" => {
            ensure!(config.precision=="native" && config.model.is_none() && config.allocator=="native"
                && config.work.unit=="worlds" && config.work.cap==Cap::All(1024) && config.depth==[6;3]
                && !config.score_empty && config.score_empty_by_band.is_none() && config.field_size.is_none()
                && config.opponent_kept.is_none() && config.reply_k==1 && config.reply_plies=="first" && config.reply_field=="static"
                && config.reply_later_k.is_none() && config.response_k.is_none() && config.reply_extend.is_none());
        }
        "crab-deep-spatial-leaf" => {
            ensure!(config.precision=="fp16" && matches!(config.allocator.as_str(), "top-two" | "halving")
                && matches!(config.field_size.unwrap_or(64), 16 | 32 | 64)
                && (config.work.unit=="branch-leaves" && config.reply_k==1
                    || config.work.unit=="net-evaluations" && config.allocator=="halving")
                && config.work.cap.bands().into_iter().all(|cap|cap>=512)
                && config.batch==FIXED_BATCH && config.depth.iter().all(|d| matches!(d,2|4|6))
                && matches!(config.opponent_kept.as_deref(), None | Some("oracle")));
            config.reply_search()?;
            for flag in crab_inference::spatial::LIVE_KERNELS {
                ensure!(crab_inference::spatial::live_kernel(flag),"live kernel {flag} must be enabled");
            }
            if config.model.is_none() {
                return Err(crab_arena::weights::Unavailable("a crab-deep-spatial-leaf actor names no model".into()).into());
            }
        }
        other=>anyhow::bail!("unsupported fixed actor {other}"),
    };
    Ok(())
}

/// A turn that runs longer than this rejects its game. Work is fixed, so the
/// limit only catches a stuck search and never changes a result.
const WATCHDOG: Duration = Duration::from_secs(600);

fn execution(mode: &str) -> Result<serde_json::Value> {
    let binary = crab_arena::factual::digest(&std::env::current_exe()?)?;
    Ok(json!({"executable_sha256":binary,"mode":mode,"scorer_shape":"fixed-configured-batch"}))
}

/// Bags 2 to 7 on flat coverage of 1,024 worlds, the setting every gate uses.
const FLAT_LATE: &str = "native-1024-bag2-7/v2-fixed-nodes-bag0-1";
/// The producer's paired halving at the same cap, about a tenth of the work.
const PRUNED_LATE: &str = "pruned-1024-bag2-7/v2-fixed-nodes-bag0-1";

fn validate(req: &Request) -> Result<()> {
    ensure!(!req.entry_both_seats || req.entry.is_some(), "seat-swapped continuation requires an entry");
    let late_search = req.actors.iter().any(|a| a.reply_search().is_ok_and(|r| r.late(2)));
    let late_label = req.shared_late == "actor-bag2-7/v2-fixed-nodes-bag0-1"
        || (!late_search && matches!(req.shared_late.as_str(), FLAT_LATE | PRUNED_LATE));
    ensure!(req.schema=="crab-fixed-pair-v1" && late_label
        && (1..=12).contains(&req.workers) && req.actors[0].late_nodes==req.actors[1].late_nodes);
    Ok(())
}

pub fn run(args:&[String], pricing:bool)->Result<()> {
    let (src,dest,archive) = match (pricing,args) {
        (false,[src,dest]) => (src,dest,None),
        (true,[src,dest,archive]) => (src,dest,Some(archive)),
        _=>anyhow::bail!("expected REQUEST.json OUTPUT.json (and archived match for pricing)"),
    };
    let dest=Path::new(dest);
    ensure!(!dest.exists(),"pair receipt already exists");
    let data=fs::read(src)?;
    let req:Request=serde_json::from_slice(&data)?;
    ensure!(req.entry.is_none() || !pricing);
    validate(&req)?;
    // A neural actor without a model, or a named model that is not there or
    // not the pinned file, is exit 4, before any other work.
    for actor in &req.actors {
        validate_actor(actor)?;
        if let Some(model) = &actor.model {
            crab_arena::weights::verified_model(&model.path, &model.sha256, "the actor's model")?;
        }
    }
    crab_arena::gen0::pin_workstation()?;
    let workers=rayon::ThreadPoolBuilder::new().num_threads(req.workers).build()?;
    let lex=Kwg::from_bytes(&req.kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv=Klv::from_bytes(&req.klv.read()?).map_err(anyhow::Error::msg)?;
    let [a,b]=req.actors.clone();
    let first=Engine::new(a)?;
    // Seats play serially. Fixed turns set their own policy and exchange history.
    // The CUDA scorer can be shared while both seats retain their own late tables.
    let shared = first.config.model.as_ref().zip(b.model.as_ref())
        .filter(|(left,right)| left.sha256==right.sha256)
        .and(first.model.clone());
    let mut actors=[first,Engine::with_scorer(b,shared)?];
    if let Some(archive)=archive {
        let bytes=fs::read(archive)?;
        let source:arena_record::Match=serde_json::from_slice(&bytes)?;
        ensure!(source.kwg_sha256==req.kwg.sha256 && source.games.len()==2);
        let mut frequencies=[[0u64;5];2];
        let mut results=vec![];
        for (leg,g) in source.games.iter().enumerate() {
            ensure!(g.expired_actor.is_none());
            let mut state=Referee::new(source.seed);
            for (ply,t) in g.turns.iter().enumerate() {
                let seat=state.observation(Seat::First).public.turn;
                let obs=state.observation(if seat==0 {Seat::First} else {Seat::Second});
                ensure!(obs.bag_size==t.bag_count && arena_record::cgp(obs.public,&arena_record::rack(obs.own.rack))==t.cgp);
                let band=match obs.bag_size {0=>0,1=>1,2..=7=>2,8..=30=>3,_=>4};
                frequencies[leg][band]+=1;
                if frequencies[leg][band]==1 {
                    for (id,actor) in actors.iter_mut().enumerate() {
                        let seed=turn_seed(actor.config.policy_seed,leg,ply);
                        let mut first=None;
                        for repeat in 0..2 {
                            actor.reset_late_search();
                            let tick=Instant::now();
                            let until=tick+Duration::from_secs(600);
                            let (m,s,trace)=actor.choose(&lex,&klv,&View::of(&obs),obs.public,obs.bag_size,seed,&workers,until,None)?;
                            let elapsed=tick.elapsed().as_secs_f64();
                            ensure!(Instant::now()<until);
                            let row=render_row(m,s,&trace);
                            if let Some(previous)=&first {
                                ensure!(previous==&row, "fixed-work repeat differed at leg {leg}, ply {ply}, bag {}, actor {id}: first={previous}; repeat={row}", obs.bag_size);
                            }
                            results.push(json!({"leg":leg,"ply":ply,"bag":obs.bag_size,"band":band,"actor":id,
                                "repeat":repeat,"seconds":elapsed,"row":row}));
                            first=Some(row);
                        }
                    }
                }
                let (mv,s)=arena_record::action(t.row.as_deref().context("missing archived move")?,&obs.public.board,false)?;
                ensure!(state.play(mv,|w|lex.contains_word(w)).map_err(anyhow::Error::msg)?==s);
            }
            ensure!(state.observation(Seat::First).public.scores==g.score);
        }
        return publish(dest,&json!({"schema":"crab-fixed-pair-price-v1","request_sha256":arena_record::hash(&data),
            "archive_sha256":arena_record::hash(&bytes),"turns_by_leg_band":frequencies,"results":results}));
    }
    let execution = execution("direct")?;
    let mut games=Vec::new();
    for leg in 0..leg_count(&req) {
        for actor in &mut actors { actor.reset_late_search(); }
        games.push(play_leg(&req, leg, &lex, &klv, &workers, &mut actors, WATCHDOG)?);
    }
    publish_games(dest, &req, &arena_record::hash(&data), games, &execution)
}

/// The referee at a registered entry, for offline measurements on the same
/// positions. It holds both racks: a caller that infers one reads it to grade only.
pub fn entry_state(entry: serde_json::Value, lex: &Kwg) -> Result<Referee> {
    let entry: entry::Entry = serde_json::from_value(entry)?;
    Ok(entry::restore(&entry, lex)?.0)
}

fn leg_count(req: &Request) -> usize {
    if req.entry.is_some() && !req.entry_both_seats { 1 } else { 2 }
}

/// The actor in each seat. Actor 0 moves first in leg 0 and second in leg 1,
/// and both legs deal from the request's one seed.
fn leg_seats(leg: usize) -> [usize; 2] {
    [leg, 1 - leg]
}

/// The opponent tiles an oracle actor's search is told, read from hidden state.
/// The kept tiles are what the opponent of `seat` held back on its last move:
/// its rack less what it drew afterwards, and nothing before its first move.
/// An actor that sets `opponent_kept` to `oracle` gets them for its neural
/// search at bags of eight or more. An actor that sets `late_oracle` gets them
/// (`kept`) or the opponent's whole rack (`rack`) for the shared late search
/// at bags 2 to 7. No other actor and no other bag is handed anything.
fn hidden_tiles(config:&Actor, game:&Referee, seat:usize, bag:usize)->Option<Rack> {
    let whole=match bag {
        2..=7 => match config.late_oracle.as_deref()? { "rack"=>true, "kept"=>false, _=>return None },
        8.. if config.model.is_some() && config.opponent_kept.as_deref()==Some("oracle") => false,
        _ => return None,
    };
    let other=game.observation(if seat==0 {Seat::Second} else {Seat::First}).own;
    if whole { return Some(other.rack); }
    let drawn=other.private_history.last()?.drawn;
    let kept:Rack=std::array::from_fn(|t| other.rack[t]-drawn[t]);
    kept.iter().any(|&n| n>0).then_some(kept)
}

fn play_leg<S: Scorer<LeafCriticInput>>(req: &Request, leg: usize, lex: &Kwg, klv: &Klv,
    workers: &rayon::ThreadPool, actors: &mut [Engine<S>; 2], watchdog: Duration) -> Result<Game> {
    let start=Instant::now();
    let (mut game,mut turns,seats)=match &req.entry {
        Some(entry)=>{ ensure!(entry.seed==req.seed); entry::restore_leg(entry,lex,leg)? },
        None=>(Referee::new(req.seed),vec![],leg_seats(leg)),
    };
    for actor in actors.iter_mut() { actor.pruned_late=req.shared_late==PRUNED_LATE; }
    let score=loop {
        let first=game.observation(Seat::First);
        if first.public.terminal {break first.public.scores;}
        let seat=first.public.turn;
        let actor=seats[seat];
        let obs=game.observation(if seat==0 {Seat::First} else {Seat::Second});
        let racks=[arena_record::rack(first.own.rack),arena_record::rack(game.observation(Seat::Second).own.rack)];
        let cgp=arena_record::cgp(obs.public,&racks[seat]);
        let seed=turn_seed(actors[actor].config.policy_seed,leg,turns.len());
        let dispatch_unix_ms=std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?.as_millis() as u64;
        let tick=Instant::now();
        let until=tick+watchdog;
        let known=hidden_tiles(&actors[actor].config,&game,seat,obs.bag_size);
        let (mv,score,trace)=actors[actor].choose(lex,klv,&View::of(&obs),obs.public,obs.bag_size,seed,workers,until,known)?;
        let elapsed_ns=tick.elapsed().as_nanos() as u64;
        ensure!(Instant::now()<until,"work watchdog expired; rejecting whole pair");
        let row=render_row(mv,score,&trace);
        let (action,expected)=arena_record::action(&row,&obs.public.board,false)?;
        ensure!(expected==score && action==crab_core::referee::Action::try_from(mv).map_err(anyhow::Error::msg)?);
        turns.push(Turn{actor,cgp,racks,bag_count:obs.bag_size,elapsed_ns,
                        cpu_ns:None,dispatch_unix_ms:Some(dispatch_unix_ms),budget_ms:None,grant:None,row:Some(row),readable:None,belief_used:None});
        ensure!(game.play(action,|word|lex.contains_word(word)).map_err(anyhow::Error::msg)?==score);
    };
    // Fixed-work engines load their model asset or fail, so each runs as named.
    let actual=Some(std::array::from_fn(|i| crab_arena::arena_record::Actual{
        player:actors[i].config.player.clone(), model_sha256:actors[i].config.model.as_ref().map(|m| m.sha256.clone()), racknet:None}));
    Ok(Game{seats,turns,score,expired_actor:None,wall_ns:start.elapsed().as_nanos() as u64,actual})
}

fn publish_games(dest: &Path, req: &Request, digest: &str, games: Vec<Game>, execution: &serde_json::Value) -> Result<()> {
    let prefix = req.entry.as_ref().map_or(0, |entry| entry.ply);
    let mut receipt=json!({"schema":"crab-fixed-pair-result-v1","request_sha256":digest,"execution":execution,
        "seed":req.seed,"games":games,"fallbacks":0,"forfeits":0,"shared_late":req.shared_late});
    for game in receipt["games"].as_array_mut().context("missing games")? {
        for turn in game["turns"].as_array_mut().context("missing transcript")?.iter_mut().skip(prefix) {
            let config=&req.actors[turn["actor"].as_u64().context("missing actor")? as usize];
            let row=turn["row"].as_str().context("missing action")?;
            let fields=row.split_whitespace().filter_map(|s|s.trim_matches(['[',']']).split_once('='))
                .collect::<std::collections::BTreeMap<_,_>>();
            let number=|key:&str| -> Result<u64> {Ok(fields.get(key).with_context(||format!("missing {key}"))?.parse()?)};
            let unit=*fields.get("work-unit").context("missing unit")?;
            let mut work=json!({"unit":unit,"cap":number("cap")?,"used":number("used")?,
                "fallback":false,"depth":0,"model_sha256":null});
            match unit {
                "branch-leaves" | "net-evaluations" | "late-stage-worlds" => {
                    for key in ["field","neural","submitted"] {work[key]=number(key)?.into();}
                    if fields.contains_key("rollouts") || unit=="net-evaluations" {
                        for (key, field) in [("rollouts","rollouts"),("net_evaluations","net-evaluations"),("reply_k","reply-k")] {
                            work[key]=number(field)?.into();
                        }
                        let observed=fields.get("reply-field").copied().unwrap_or("static");
                        ensure!(observed==config.reply_field,"reply field mismatch");
                        work["reply_field"]=observed.into();
                        work["reply_plies"]=(*fields.get("reply-plies").context("missing reply-plies")?).into();
                        if config.reply_plies.starts_with("every") {
                            let later = number("reply-later-k")?;
                            ensure!(later == config.reply_search()?.later_k as u64, "later reply width mismatch");
                            work["reply_later_k"] = later.into();
                        }
                        let extend=fields.get("reply-extend").copied();
                        let bag=turn["bag_count"].as_u64().context("missing bag count")? as usize;
                        ensure!(extend==config.extension_at(bag),"reply extension mismatch");
                        if let Some(rule)=extend {
                            work["reply_extend"]=rule.into();
                            work["extension_eligible"]=number("extension-eligible")?.into();
                            work["extension_taken"]=number("extension-taken")?.into();
                        }
                        work["scorer_batches"]=number("scorer-batches")?.into();
                        if config.reply_plies=="tree-low-bag" {
                            let width = number("response-k")?;
                            ensure!(width == config.reply_search()?.response_k as u64,"tree response width mismatch");
                            work["response_k"]=width.into();
                        } else {
                            ensure!(!fields.contains_key("response-k"),"unexpected tree response");
                        }
                        if config.reply_k>1 {
                            ensure!(fields.get("reply-view")==Some(&"public-mover"),"missing public-mover reply view");
                            work["reply_view"]="public-mover".into();
                        } else {
                            ensure!(!fields.contains_key("reply-view"),"greedy reply unexpectedly used a chooser");
                        }
                    }
                    if unit=="net-evaluations" {
                        work["trailing_free_worlds"]=number("trailing-free-worlds")?.into();
                        work["free_world_limit"]=number("free-world-limit")?.into();
                    }
                    if config.reply_search()?.late(turn["bag_count"].as_u64().unwrap() as usize) {
                        for key in ["native-screen-worlds","empty-node-cap","empty-attempts","empty-proofs","empty-nodes"] { work[key]=number(key)?.into(); }
                    }
                    if fields.contains_key("opponent-kept") {work["opponent_kept"]=number("opponent-kept")?.into();}
                    if config.allocator == "halving" {
                        let samples = fields["samples"].split(',').map(str::parse::<u64>).collect::<Result<Vec<_>,_>>()?;
                        work["samples"] = samples.into();
                    } else {
                        for key in ["full","paired"] {work[key]=number(key)?.into();}
                    }
                    work["stop"]=fields["stop"].into();
                    work["depth"]=number("plies")?.into();
                    work["model_sha256"]=config.model.as_ref().context("missing neural model")?.sha256.clone().into();
                }
                "worlds" => {
                    if let Some(oracle)=fields.get("late-oracle") {
                        work["late_oracle"]=(*oracle).into();
                        work["opponent_known"]=number("opponent-known")?.into();
                    }
                    work["allocator"]=fields["allocator"].into();
                    work["field"]=number("field")?.into();
                    work["full"]=number("used")?.into();
                    work["min_samples"]=number("min_samples")?.into();
                    work["max_samples"]=number("max_samples")?.into();
                    work["depth"]=6.into();
                }
                "nodes" => {
                    work["phase"]=fields["phase"].into();
                    for key in ["wdl-proved","wdl-nodes","searches","leaves-proved","action-proved"] {
                        if fields.contains_key(key) {work[key]=number(key)?.into();}
                    }
                }
                _=>anyhow::bail!("unknown work unit"),
            }
            turn["work"]=work;
        }
    }
    if req.entry.is_some() {
        receipt["schema"]="crab-fixed-entry-result-v1".into();
        receipt["entry_ply"]=prefix.into();
    }
    publish(dest,&receipt)
}

/// Interleave depths on the same recorded NWL23 turns, using a single resident scorer.
pub fn depth_price(args: &[String]) -> Result<()> {
    let (request,pair,output,caps_path) = match args {
        [r,p,o] => (r,p,o,None),
        [r,p,o,c] => (r,p,o,Some(c)),
        _ => anyhow::bail!("expected REQUEST.json FIXED_PAIR_RESULT.json OUTPUT.json [DEPTH_CAPS.json]"),
    };
    #[derive(Deserialize)]
    struct Pair { schema: String, seed: u64, games: Vec<Game>, fallbacks: u64, forfeits: u64 }
    let source = fs::read(pair)?;
    let pair: Pair = serde_json::from_slice(&source)?;
    let input = fs::read(request)?;
    let req: Request = serde_json::from_slice(&input)?;
    ensure!(req.schema == "crab-fixed-pair-v1" && pair.schema == "crab-fixed-pair-result-v1");
    ensure!(req.seed == pair.seed && pair.games.len() == 2 && pair.fallbacks == 0 && pair.forfeits == 0);
    ensure!((1..=12).contains(&req.workers) && !Path::new(output).exists());
    crab_arena::gen0::pin_workstation()?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(req.workers).build()?;
    let lex = Kwg::from_bytes(&req.kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&req.klv.read()?).map_err(anyhow::Error::msg)?;
    let [focal, _] = req.actors;
    let caps:[[u64;3];3] = match caps_path {
        Some(path) => serde_json::from_slice(&fs::read(path)?)?,
        None => [focal.work.cap.bands();3],
    };
    ensure!(caps.iter().flatten().all(|&cap|cap>=512));
    let mut actor = Engine::new(focal)?;
    ensure!(actor.model.is_some(), "depth pricing requires a neural focal player");
    let mut results = Vec::new();
    let mut roots = 0;
    for (leg, game) in pair.games.iter().enumerate() {
        let mut selected = std::collections::BTreeSet::new();
        for bags in [8..=14, 15..=30, 31..=100] {
            let turns: Vec<_> = game.turns.iter().enumerate()
                .filter(|(_, t)| bags.contains(&t.bag_count)).map(|(ply, _)| ply).collect();
            if let Some(&last) = turns.last() {
                selected.extend([turns[0], turns[turns.len()/2], last]);
            }
        }
        let mut state = Referee::new(pair.seed);
        for (ply, turn) in game.turns.iter().enumerate() {
            let seat = state.observation(Seat::First).public.turn;
            let obs = state.observation(if seat == 0 { Seat::First } else { Seat::Second });
            ensure!(obs.bag_size == turn.bag_count && arena_record::cgp(obs.public, &arena_record::rack(obs.own.rack)) == turn.cgp);
            if selected.contains(&ply) {
                let seed = turn_seed(actor.config.policy_seed, leg, ply);
                for pass in 0..if roots == 0 { 2 } else { 1 } {
                    for offset in 0..3 {
                        let depth = [2, 4, 6][(roots + offset) % 3];
                        actor.config.depth = [depth; 3];
                        actor.config.work.cap = Cap::ByBand(caps[depth/2-1]);
                        let tick = Instant::now();
                        let (_, _, trace) = actor.choose(&lex, &klv, &View::of(&obs), obs.public, obs.bag_size,
                            seed, &workers, tick + Duration::from_secs(600), None)?;
                        let seconds = tick.elapsed().as_secs_f64();
                        if roots != 0 || pass != 0 {
                            results.push(json!({"leg":leg, "ply":ply, "bag":obs.bag_size, "depth":depth,
                                "seconds":seconds, "trace":trace}));
                        }
                    }
                }
                roots += 1;
            }
            let (action, score) = arena_record::action(turn.row.as_deref().context("missing move")?, &obs.public.board, false)?;
            ensure!(state.play(action, |w| lex.contains_word(w)).map_err(anyhow::Error::msg)? == score);
        }
        let obs = state.observation(Seat::First);
        ensure!(obs.public.terminal && obs.public.scores == game.score);
    }
    publish(Path::new(output), &json!({"schema":"crab-fixed-depth-price-v1",
        "request_sha256":arena_record::hash(&input), "pair_sha256":arena_record::hash(&source), "depth_caps":caps,"results":results}))
}

fn publish(dest:&Path,receipt:&serde_json::Value)->Result<()> {
    let mut tmp=tempfile::NamedTempFile::new_in(dest.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new(".")))?;
    serde_json::to_writer(&mut tmp,receipt)?;
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(dest)?;
    Ok(())
}

/// Replay the recorded actions while pricing each actual late decision. As in
/// a match, each seat keeps its table until the start of the next game.
pub fn late_audit(args: &[String]) -> Result<()> {
    let [kwg, klv, dest, cap, archives @ ..] = args else {
        anyhow::bail!("expected KWG KLV OUTPUT CAP ARCHIVED_MATCH...");
    };
    ensure!(!archives.is_empty() && !Path::new(dest).exists());
    let bytes = fs::read(kwg)?;
    let digest = arena_record::hash(&bytes);
    let lex = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let cap: u64 = cap.parse()?;
    let native = || Engine::new(Actor {
        player:"crab-deep-v2".into(), model:None, precision:"native".into(),
        allocator:"native".into(), score_empty:false, score_empty_by_band:None, batch:0, depth:[6;3], field_size:None,
        opponent_kept:None, late_oracle:None, reply_k:1, reply_field:"static".into(), reply_plies:"first".into(), response_k:None, reply_later_k:None, late_empty_nodes:None, late_stage_worlds:None, reply_extend:None,
        work:Work{unit:"worlds".into(), cap:Cap::All(1024)}, late_nodes:cap, policy_seed:0,
    });
    let mut seats = [native()?, native()?];
    let workers = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let mut rows = vec![];
    let mut games = 0;
    for path in archives {
        let m: arena_record::Match = serde_json::from_slice(&fs::read(path)?)?;
        ensure!(m.kwg_sha256 == digest && m.games.len() == 2);
        for (leg, g) in m.games.iter().enumerate() {
            ensure!(g.expired_actor.is_none());
            for actor in &mut seats { actor.reset_late_search(); }
            let mut state = Referee::new(m.seed);
            for (ply, turn) in g.turns.iter().enumerate() {
                let seat = state.observation(Seat::First).public.turn;
                let obs = state.observation(if seat == 0 { Seat::First } else { Seat::Second });
                ensure!(obs.bag_size == turn.bag_count && arena_record::cgp(obs.public,&arena_record::rack(obs.own.rack)) == turn.cgp);
                if obs.bag_size <= 1 {
                    let tick = Instant::now();
                    let until = tick + Duration::from_secs(600);
                    let (_, _, trace) = seats[seat].choose(&lex, &klv, &View::of(&obs), obs.public, obs.bag_size, 0, &workers, until, None)?;
                    ensure!(Instant::now() < until);
                    rows.push(json!({"seed":m.seed,"leg":leg,"ply":ply,"bag":obs.bag_size,"seconds":tick.elapsed().as_secs_f64(),"trace":trace}));
                }
                let (mv, score) = arena_record::action(turn.row.as_deref().context("missing archived move")?, &obs.public.board, false)?;
                ensure!(state.play(mv, |w| lex.contains_word(w)).map_err(anyhow::Error::msg)? == score);
            }
            ensure!(state.observation(Seat::First).public.scores == g.score);
            games += 1;
        }
    }
    publish(Path::new(dest), &json!({"games":games,"late_nodes":cap,"rows":rows}))
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEPT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const CANDIDATE: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn request(seed: u64) -> Request {
        let actor = |sha: &str, policy: u64| json!({"player":"crab-deep-spatial-leaf","late_nodes":4096,
            "policy_seed":policy,"model":{"path":"unused.bin","sha256":sha}});
        serde_json::from_value(json!({"schema":"crab-fixed-pair-v1","seed":seed,
            "kwg":{"path":"k","sha256":"k"},"klv":{"path":"l","sha256":"l"},"workers":3,
            "shared_late":"native-1024-bag2-7/v2-fixed-nodes-bag0-1",
            "actors":[actor(CANDIDATE,11),actor(KEPT,12)]})).unwrap()
    }

    #[test]
    fn both_sides_of_a_default_request_get_the_same_leaves_and_shape() {
        let req = request(7);
        let [a, b] = &req.actors;
        assert!(a.work.cap == b.work.cap && a.depth == b.depth && a.batch == b.batch && a.allocator == b.allocator
            && a.score_empty == b.score_empty && a.field_size == b.field_size && a.late_nodes == b.late_nodes);
        // A scorer shape other than the fixed 128 rows is refused before any game.
        let odd: Actor = serde_json::from_value(json!({"player":"crab-deep-spatial-leaf","late_nodes":1,"policy_seed":0,
            "batch":256,"model":{"path":"m","sha256":KEPT}})).unwrap();
        assert!(validate_actor(&odd).is_err());
        let mut uneven = request(7);
        uneven.actors[1].late_nodes = 1;
        assert!(validate(&uneven).is_err());
    }

    #[test]
    fn the_two_legs_swap_seats_on_one_deal_and_one_draw_stream() {
        assert_eq!([leg_seats(0), leg_seats(1)], [[0, 1], [1, 0]]);
        let hands = |seed| {
            let game = Referee::new(seed);
            let first = game.observation(Seat::First);
            (first.own.rack, game.observation(Seat::Second).own.rack, first.bag_size)
        };
        // Both legs, and both arms of a comparison, open the request's seed.
        assert_eq!(hands(91), hands(91));
        assert_ne!(hands(91), hands(92));
        // A role keeps its search seed when the other arm changes checkpoint,
        // and no two turns or legs of a role share one.
        assert_eq!(turn_seed(11, 1, 4), turn_seed(11, 1, 4));
        let seeds: std::collections::BTreeSet<_> = [11u64, 12].into_iter()
            .flat_map(|role| (0..2).flat_map(move |leg| (0..40).map(move |ply| turn_seed(role, leg, ply)))).collect();
        assert_eq!(seeds.len(), 160);
    }

    #[test]
    fn only_a_late_oracle_actor_is_handed_tiles_and_only_at_bags_two_to_seven() {
        use crab_core::referee::Action as Move;
        let native = |extra: serde_json::Value| -> Actor {
            let mut spec = json!({"player":"crab-deep-v2","late_nodes":4096,"policy_seed":1});
            spec.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            serde_json::from_value(spec).unwrap()
        };
        let neural = |extra: serde_json::Value| -> Actor {
            let mut spec = json!({"player":"crab-deep-spatial-leaf","late_nodes":4096,"policy_seed":1,
                "model":{"path":"unused.bin","sha256":KEPT}});
            spec.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            serde_json::from_value(spec).unwrap()
        };
        let (plain, kept_arm, rack_arm) = (native(json!({})), native(json!({"late_oracle":"kept"})),
            native(json!({"late_oracle":"rack"})));
        assert!(plain.late_oracle.is_none());
        for actor in [&plain, &kept_arm, &rack_arm] {
            validate_actor(actor).unwrap();
        }
        // The midgame word is not a late setting, and the native player still has no midgame oracle.
        assert!(validate_actor(&native(json!({"late_oracle":"oracle"}))).is_err());
        assert!(validate_actor(&native(json!({"opponent_kept":"oracle","late_oracle":"rack"}))).is_err());

        let mut game = Referee::new(91);
        let before = game.observation(Seat::First).own.rack;
        let mut gone = [0u8; 27];
        let mut left = 3;
        for (t, &n) in before.iter().enumerate() {
            let take = n.min(left);
            gone[t] = take;
            left -= take;
        }
        game.play(Move::Exchange(gone), |_| true).unwrap();
        // Seat 1 is on turn. Seat 0 kept four tiles and drew three.
        let kept: Rack = std::array::from_fn(|t| before[t] - gone[t]);
        let whole = game.observation(Seat::First).own.rack;
        let unseen = game.observation(Seat::Second).unseen;
        let count = |r: &Rack| r.iter().map(|&n| usize::from(n)).sum::<usize>();
        assert_eq!((count(&kept), count(&whole)), (4, 7));
        assert!((0..27).all(|t| kept[t] <= whole[t] && whole[t] <= unseen[t]));
        let midgame = neural(json!({"opponent_kept":"oracle"}));
        let both = neural(json!({"opponent_kept":"oracle","late_oracle":"rack"}));
        for bag in 0..=93 {
            let late = (2..=7).contains(&bag);
            // No setting, no tiles, at any bag and for either player.
            assert_eq!(hidden_tiles(&plain, &game, 1, bag), None);
            assert_eq!(hidden_tiles(&neural(json!({})), &game, 1, bag), None);
            assert_eq!(hidden_tiles(&kept_arm, &game, 1, bag), late.then_some(kept));
            assert_eq!(hidden_tiles(&rack_arm, &game, 1, bag), late.then_some(whole));
            // The midgame oracle stops at bag 8 and never becomes a late oracle.
            assert_eq!(hidden_tiles(&midgame, &game, 1, bag), (bag >= 8).then_some(kept));
            assert_eq!(hidden_tiles(&both, &game, 1, bag),
                if late { Some(whole) } else { (bag >= 8).then_some(kept) });
        }
        // Before the opponent has moved it kept nothing, but it does hold a rack.
        let fresh = Referee::new(91);
        assert_eq!(hidden_tiles(&kept_arm, &fresh, 0, 5), None);
        assert_eq!(hidden_tiles(&rack_arm, &fresh, 0, 5), Some(fresh.observation(Seat::Second).own.rack));
    }

    #[test]
    fn a_receipt_stamps_each_turn_with_its_own_actors_checkpoint_and_score_seat() {
        let req = request(7);
        let row = |cap: u64| format!("8H WORD 20 [allocator=halving precision=fp16 score-empty-leaves=1 plies=4 work-unit=branch-leaves cap={cap} used={cap} field=2 samples=1024,1024 stop=DealLimit neural={cap} submitted={cap}]");
        let turn = |actor: usize| Turn { actor, cgp: String::new(), racks: [String::new(), String::new()], bag_count: 40,
            elapsed_ns: 1, cpu_ns: None, dispatch_unix_ms: Some(1), budget_ms: None, grant: None, row: Some(row(2048)), readable: None, belief_used: None };
        // A turn searched with oracle tiles says how many it was given.
        let mut told = turn(0);
        told.row = Some(row(2048).replace("]", " opponent-kept=4]"));
        let marked = vec![Game { seats: [0, 1], turns: vec![told], score: [1, 0], expired_actor: None, wall_ns: 1, actual: None }];
        let side = tempfile::tempdir().unwrap();
        publish_games(&side.path().join("p.json"), &req, "d", marked, &json!({})).unwrap();
        let seen: serde_json::Value = serde_json::from_slice(&fs::read(side.path().join("p.json")).unwrap()).unwrap();
        assert_eq!(seen["games"][0]["turns"][0]["work"]["opponent_kept"], json!(4));
        // Leg 0: actor 0 moves first and scores 400. Leg 1: actor 1 moves first.
        let games = (0..2).map(|leg| Game { seats: leg_seats(leg), turns: leg_seats(leg).into_iter().map(turn).collect(),
            score: [400, 300], expired_actor: None, wall_ns: 1, actual: None }).collect();
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("pair.json");
        let stamp = json!({"executable_sha256":"e","mode":"direct","scorer_shape":"fixed-configured-batch"});
        publish_games(&dest, &req, "digest", games, &stamp).unwrap();
        let receipt: serde_json::Value = serde_json::from_slice(&fs::read(&dest).unwrap()).unwrap();
        assert_eq!((&receipt["execution"], &receipt["request_sha256"], &receipt["seed"]), (&stamp, &json!("digest"), &json!(7)));
        for (leg, game) in receipt["games"].as_array().unwrap().iter().enumerate() {
            assert_eq!(game["seats"], json!(leg_seats(leg)));
            // score[seat] belongs to seats[seat]: the first mover's 400 is
            // actor 0's in leg 0 and actor 1's in leg 1.
            assert_eq!(game["score"], json!([400, 300]));
            for (seat, turn) in game["turns"].as_array().unwrap().iter().enumerate() {
                let actor = leg_seats(leg)[seat];
                assert_eq!(turn["actor"], json!(actor));
                assert_eq!(turn["work"]["model_sha256"], json!([CANDIDATE, KEPT][actor]));
                assert_eq!((&turn["work"]["cap"], &turn["work"]["used"], &turn["work"]["depth"]), (&json!(2048), &json!(2048), &json!(4)));
                assert!(turn["work"].get("opponent_kept").is_none());
            }
        }
    }
    #[test]
    fn reply_search_requires_a_net_evaluation_cap_and_halving() {
        let defaults: Actor = serde_json::from_value(json!({"player":"crab-deep-spatial-leaf","late_nodes":2,
            "policy_seed":0,"reply_k":4})).unwrap();
        assert_eq!(defaults.work.unit,"net-evaluations");
        let mut a = request(7).actors[0].clone();
        a.reply_k = 4;
        assert!(validate_actor(&a).is_err());
        a.work.unit = "net-evaluations".into();
        assert!(validate_actor(&a).err().is_none_or(|e| e.to_string().contains("live kernel")));
        a.allocator = "top-two".into();
        assert!(validate_actor(&a).is_err());
        a.allocator = "halving".into();
        a.reply_later_k=Some(2);
        assert!(validate_actor(&a).unwrap_err().to_string().contains("later reply width"));
        a.reply_plies="every".into();
        assert_eq!(a.reply_search().unwrap().max_evaluations(4,20),9);
        a.depth=[4;3];
        assert!(validate_actor(&a).err().is_none_or(|e| e.to_string().contains("live kernel")));
        a.reply_later_k=None;
        a.reply_plies = "unrecognized".into();
        assert!(validate_actor(&a).unwrap_err().to_string().contains("unknown reply plies"));
    }
}
