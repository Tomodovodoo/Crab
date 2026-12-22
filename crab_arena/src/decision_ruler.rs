//! Compare two players by the moves they choose on a fixed panel of recorded
//! positions. Both search every position on the same sampled worlds. Where
//! they pick the same move the position counts zero. Where they differ, both
//! moves are played on common worlds and finished by one reference policy to
//! the settled end of the game. The mean over all positions is the gain per
//! decision.
use anyhow::{Context, Result, ensure};
use crab_arena::arena_record;
use crab_core::player::cutoff::greedy::reply::ReplySearch;
use crab_core::{
    Rack, Seat,
    klv::Klv,
    movegen::{Action, Kwg},
    player::View,
    referee::{Public, Referee},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{fs, path::{Path, PathBuf}};

mod choose;
mod move_choice;
mod move_order;
mod panel;
mod price;
mod report;
mod wide;

pub use panel::{Panel, Position};

/// The kept search stack. A player spec that omits a setting takes these.
const LEAVES: u64 = 2048;
const FIELD: usize = 64;
const DEPTH: [usize; 3] = [4, 2, 2];

#[derive(Clone, Serialize, Deserialize, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Asset {
    pub path: PathBuf,
    pub sha256: String,
}

impl Asset {
    fn read(&self) -> Result<Vec<u8>> {
        let data = fs::read(&self.path).with_context(|| format!("reading {}", self.path.display()))?;
        ensure!(arena_record::hash(&data) == self.sha256, "asset digest mismatch: {}", self.path.display());
        Ok(data)
    }
}

/// A move as the panel, the choices and the receipts store it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Move {
    Pass,
    Place([u16; 7]),
    Exchange(Rack),
}

impl From<Action> for Move {
    fn from(action: Action) -> Self {
        match action {
            Action::Pass => Self::Pass,
            Action::Place(slots) => Self::Place(slots),
            Action::Exchange(tiles) => Self::Exchange(tiles),
        }
    }
}

impl From<Move> for Action {
    fn from(mv: Move) -> Self {
        match mv {
            Move::Pass => Self::Pass,
            Move::Place(slots) => Self::Place(slots),
            Move::Exchange(tiles) => Self::Exchange(tiles),
        }
    }
}

/// 0 for bags 8 to 14, 1 for 15 to 30, 2 for 31 and above.
pub fn band(bag: usize) -> usize {
    usize::from(bag > 14) + usize::from(bag > 30)
}

pub const BANDS: [&str; 3] = ["8-14", "15-30", "31+"];

fn seat(index: usize) -> Seat {
    if index == 0 { Seat::First } else { Seat::Second }
}

/// A 64-bit seed from a label. Every seed the ruler uses comes from here, so
/// a seed can depend only on what its label names.
fn seed_of(label: &str) -> u64 {
    u64::from_str_radix(&arena_record::hash(label.as_bytes())[..16], 16).expect("sha-256 hex")
}

/// The search seed of one panel position. It names the panel, the position
/// and a salt, and never the player: two players with the same salt search a
/// position on the same sampled worlds.
pub fn search_seed(panel_sha256: &str, position: &str, salt: u64) -> u64 {
    seed_of(&format!("decision-ruler-search/{panel_sha256}/{position}/{salt}"))
}

/// The seed of pricing world `world` at a position. It does not name the two
/// moves, so both are played on the same deal.
pub fn world_seed(panel_sha256: &str, position: &str, pricing_seed: u64, world: u64) -> u64 {
    let base = seed_of(&format!("decision-ruler-price/{panel_sha256}/{position}/{pricing_seed}"));
    let mut z = base.wrapping_add(world.wrapping_mul(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Everything a search or a pricing run is given about a position: the public
/// state and the mover's rack. It is built from an observation alone.
pub struct Root {
    pub view: View,
    pub public: Public,
    pub bag: usize,
}

impl Root {
    fn of(game: &Referee) -> Self {
        let mover = game.observation(Seat::First).public.turn;
        let obs = game.observation(seat(mover));
        Self { view: View::of(&obs), public: obs.public.clone(), bag: obs.bag_size }
    }

    /// Replay a panel position's recorded moves from its deal. The replay
    /// holds the real hidden racks and bag, so the root is rebuilt a second
    /// time from the public state and the mover's rack with a freshly dealt
    /// hidden part. The two must be identical, which shows that nothing hidden
    /// reaches the search.
    pub fn restore(position: &Position, lex: &Kwg) -> Result<Self> {
        let mut game = Referee::new(position.game);
        for (ply, &(mv, score)) in position.prefix.iter().enumerate() {
            let action = crab_core::referee::Action::try_from(Action::from(mv)).map_err(anyhow::Error::msg)?;
            let played = game.play(action, |w| lex.contains_word(w)).map_err(anyhow::Error::msg)?;
            ensure!(played == score, "position {} replays a different score at ply {ply}", position.id);
        }
        let root = Self::of(&game);
        let mover = root.public.turn;
        let own = game.observation(seat(mover)).own.rack;
        ensure!(!root.public.terminal && root.bag == position.bag && position.prefix.len() == position.ply,
            "position {} does not match its record", position.id);
        ensure!(arena_record::cgp(&root.public, &arena_record::rack(own)) == position.cgp,
            "position {} replays a different board or rack", position.id);
        let redealt = Referee::sample_hidden(&root.public, own, root.bag, seed_of(&position.id))
            .map_err(anyhow::Error::msg)?;
        ensure!(root.same_information(&Self::of(&redealt)), "position {} leaks hidden state into its root", position.id);
        Ok(root)
    }

    fn same_information(&self, other: &Self) -> bool {
        self.public == other.public && self.bag == other.bag && format!("{:?}", self.view) == format!("{:?}", other.view)
    }
}

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Debug)]
#[serde(untagged)]
pub enum Leaves {
    All(u64),
    ByBand([u64; 3]),
}

impl Leaves {
    fn bands(self) -> [u64; 3] {
        match self {
            Self::All(n) => [n; 3],
            Self::ByBand(ns) => ns,
        }
    }
}

fn halving() -> String { "halving".into() }
fn field() -> usize { FIELD }
fn depth() -> [usize; 3] { DEPTH }
fn leaves() -> Leaves { Leaves::All(LEAVES) }
fn yes() -> bool { true }
fn one() -> usize { 1 }
fn first() -> String { "first".into() }

/// One side of a comparison: a checkpoint and its search settings.
#[derive(Clone, Serialize, Deserialize, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub struct PlayerSpec {
    pub model: Asset,
    #[serde(default = "halving")]
    pub allocator: String,
    #[serde(default = "field")]
    pub field_size: usize,
    #[serde(default = "depth")]
    pub depth: [usize; 3],
    #[serde(default = "leaves")]
    pub leaves: Leaves,
    #[serde(default = "yes")]
    pub score_empty: bool,
    /// Zero for a comparison. A null check gives one side another salt, which
    /// changes only the worlds its search samples.
    #[serde(default)]
    pub seed_salt: u64,
    /// Replies scored by the value net inside each rollout. One is the greedy
    /// static reply. Two, four, eight or twelve is the searching engine.
    #[serde(default = "one")]
    pub reply_k: usize,
    /// Width after the first reply under every-ply search. Defaults to reply_k.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply_later_k: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_schedule: Option<crab_core::player::cutoff::greedy::reply::DepthSchedule>,
    /// Which rollout plies score their replies, including the low-bag reply tree.
    #[serde(default = "first")]
    pub reply_plies: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_k: Option<usize>,
    #[serde(default = "static_field")]
    pub reply_field: String,
    /// What `leaves` counts: `branch-leaves` (rollouts), or `net-evaluations`
    /// (rows sent to the scorer). Scored replies need the second, and take it
    /// when the unit is left out.
    #[serde(default)]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_ms: Option<u64>,
}

fn static_field() -> String { "static".into() }

impl PlayerSpec {
    /// Whether the budget counts rows sent to the scorer instead of rollouts.
    fn net_budget(&self) -> bool {
        self.unit.as_deref().map_or(self.reply_k > 1, |unit| unit == "net-evaluations")
    }

    fn reply(&self) -> Result<ReplySearch> {
        let mut reply = ReplySearch::new(self.reply_k, &self.reply_plies)
            .and_then(|r| r.with_field(&self.reply_field)).and_then(|r| r.with_later_k(self.reply_later_k)).map_err(anyhow::Error::msg)?;
        reply.schedule = self.depth_schedule.map(|s| s.validate()).transpose().map_err(anyhow::Error::msg)?;
        ensure!(reply.schedule.is_none() || (self.reply_plies == "every" && self.reply_k > 1) || (self.reply_k == 1 && self.net_budget() && reply.schedule.is_some_and(|s| s.greedy_scout) && self.depth == [4,2,2]), "staged depth needs every-ply reply search");
        reply.with_response_k(self.response_k.unwrap_or(reply.response_k)).map_err(anyhow::Error::msg)
    }

    fn validate(&self) -> Result<()> {
        if let Some(ms) = self.wall_ms {
            ensure!((1..=600_000).contains(&ms) && self.allocator == "halving" && self.reply_k == 1
                && !self.net_budget() && self.depth_schedule.is_none(), "wall clock requires greedy halving");
        }
        ensure!(matches!(self.allocator.as_str(), "halving" | "top-two"), "unknown allocator {}", self.allocator);
        ensure!((2..=64).contains(&self.field_size) && self.depth.iter().all(|d| matches!(d, 2 | 4 | 6)));
        let reply = self.reply()?;
        ensure!(matches!(self.unit.as_deref(), None | Some("branch-leaves" | "net-evaluations")), "unknown work unit");
        ensure!(self.reply_k == 1 || self.net_budget(), "scored replies are budgeted in net evaluations");
        ensure!(!self.net_budget() || self.allocator == "halving", "a net-evaluation budget needs halving");
        for (band, cap) in self.leaves.bands().into_iter().enumerate() {
            if self.net_budget() {
                // The dearest rollout scores its leaf and K replies at each scored ply.
                let low = [8, 15, 31][band];
                let high = [14, 30, 86][band];
                let depth = self.depth[band];
                let cost = reply.max_evaluations(depth, low) as u64;
                let schedule = reply.schedule.filter(|s| s.changes_search(low, depth, reply));
                if let Some(s) = schedule.filter(|s| high >= s.min_bag) {
                    let shallow = s.scout_settings(reply).max_evaluations(s.scout_depth(low), low) as u64;
                    crab_core::player::cutoff::greedy::shallow_budget(cap, self.field_size, shallow, cost, s)
                        .map_err(anyhow::Error::msg)?;
                }
                if schedule.is_none_or(|s| low < s.min_bag) {
                    let least = crab_core::player::cutoff::greedy::minimum_reply_budget(self.field_size, cost);
                    ensure!(cap >= least, "{cap} net evaluations cannot cover {} candidates at {cost} a rollout: at least {least}",
                        self.field_size);
                }
            } else if self.allocator == "halving" {
                // The first halving stage gives every candidate cap / stages / field deals.
                let stages = u64::from(self.field_size.next_power_of_two().ilog2());
                ensure!(cap / stages / self.field_size as u64 >= 1,
                    "{cap} leaves cannot cover a halving field of {}: lower field_size", self.field_size);
            } else {
                ensure!(cap >= crab_core::player::cutoff::top_two::SCOUT * self.field_size as u64,
                    "{cap} leaves cannot cover the top-two scout of {} candidates", self.field_size);
            }
        }
        Ok(())
    }

    /// The search this player runs at a position in `band`. The root choice
    /// and the neural continuation both come through here.
    fn search(&self, band: usize) -> crate::spatial_leaf::FixedSearch {
        crate::spatial_leaf::FixedSearch {
            budget: self.leaves.bands()[band], depth: self.depth[band], top_two: self.allocator == "top-two",
            field_size: self.field_size, score_empty: self.score_empty, known_opponent: None,
        }
    }
}

fn block() -> u64 { 256 }
fn max_worlds() -> u64 { 4096 }
fn target_se() -> f64 { 0.01 }
fn static_policy() -> String { "static".into() }
fn empty_nodes() -> u64 { 2000 }
fn inner_worlds() -> u64 { 8 }

#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Pricing {
    /// Who plays the rest of the game for both seats. `static`: the one-ply
    /// score-plus-leave player, with the capped exact solver once the bag is
    /// empty. `searched` and `searched-wide` replace the static move with a
    /// small native search while the bag has tiles. `neural` plays
    /// `continuation` at bags of eight and above and the static policy below.
    #[serde(default = "static_policy")]
    pub policy: String,
    #[serde(default = "empty_nodes")]
    pub empty_nodes: u64,
    #[serde(default = "inner_worlds")]
    pub inner_worlds: u64,
    #[serde(default = "block")]
    pub block: u64,
    #[serde(default = "max_worlds")]
    pub max_worlds: u64,
    #[serde(default = "target_se")]
    pub target_se: f64,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub threads: Option<usize>,
    /// Price only the first N disagreements. The report is then marked
    /// incomplete and is not a comparison result.
    #[serde(default)]
    pub limit: Option<usize>,
    /// Price only these positions, for a check on chosen disagreements. Also
    /// marks the report incomplete.
    #[serde(default)]
    pub positions: Option<Vec<String>>,
    /// The player that continues both games under the `neural` policy.
    #[serde(default)]
    pub continuation: Option<PlayerSpec>,
}

impl Default for Pricing {
    fn default() -> Self {
        serde_json::from_value(json!({})).expect("every pricing field has a default")
    }
}

fn in_flight() -> usize { 12 }
fn rollout_workers() -> usize { 6 }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: String,
    panel: Asset,
    kwg: Asset,
    klv: Asset,
    candidate: PlayerSpec,
    control: PlayerSpec,
    /// Directory of cached choices, one file per player and panel.
    cache: PathBuf,
    #[serde(default = "in_flight")]
    in_flight: usize,
    #[serde(default = "rollout_workers")]
    rollout_workers: usize,
    #[serde(default)]
    pricing: Pricing,
    /// Use only the first N panel positions. For smoke tests.
    #[serde(default)]
    limit: Option<usize>,
    /// Keep these bag bands within the registered prefix.
    #[serde(default)]
    bands: Option<Vec<String>>,
    /// Cached choices searched by another binary are refused unless its
    /// digest is listed here.
    #[serde(default)]
    reuse_choices_from_binaries: Vec<String>,
}

fn publish(dest: &Path, value: &impl Serialize) -> Result<()> {
    let dir = dest.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer(&mut tmp, value)?;
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(dest).with_context(|| format!("{} already exists", dest.display()))?;
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    match args {
        [cmd, request, out] if cmd == "move-choice" => move_choice::run(Path::new(request), Path::new(out)),
        [cmd, request, out] if cmd == "wide-prepare" => wide::prepare(Path::new(request), Path::new(out)),
        [cmd, request, out] if cmd == "wide-controls" => wide::controls(Path::new(request), Path::new(out)),
        [cmd, request, out] if cmd == "wide-labels" => wide::run(Path::new(request), Path::new(out)),
        [cmd, request, out] if cmd == "move-order" => move_order::run(Path::new(request), Path::new(out)),
        [cmd, config, out] if cmd == "panel" => panel::build(Path::new(config), Path::new(out)),
        [cmd, request, out] if cmd == "compare" => compare(Path::new(request), Path::new(out)),
        [cmd, first, second, out] if cmd == "agree" => report::agree(Path::new(first), Path::new(second), Path::new(out)),
        _ => anyhow::bail!("decision-ruler panel CONFIG.json OUT_DIR | compare REQUEST.json OUT_DIR | agree PRICED_A.json PRICED_B.json OUT.json"),
    }
}

fn select_prefix(panel: &mut Panel, limit: Option<usize>, bands: Option<&[String]>) -> Result<(usize, [bool; 3])> {
    let mut selected = [bands.is_none(); 3];
    if let Some(labels) = bands {
        ensure!(!labels.is_empty(), "bands must contain at least one bag band");
        for label in labels {
            let b = BANDS.iter().position(|&b| b == label).with_context(|| format!("unknown bag band {label}"))?;
            ensure!(!selected[b], "duplicate bag band {label}");
            selected[b] = true;
        }
    }
    panel.positions.truncate(limit.unwrap_or(usize::MAX));
    let prefix = panel.positions.len();
    panel.positions.retain(|p| selected[p.band]);
    ensure!(bands.is_none() || !panel.positions.is_empty(), "no selected positions in the registered prefix");
    Ok((prefix, selected))
}

fn compare(request: &Path, out: &Path) -> Result<()> {
    let input = fs::read(request)?;
    let req: Request = serde_json::from_slice(&input)?;
    ensure!(req.schema == "crab-decision-ruler-v1", "unknown request schema");
    // A named model that is not there is exit 4, before any other work.
    for (side, spec) in [("candidate", &req.candidate), ("control", &req.control)] {
        crab_arena::weights::verified_model(&spec.model.path, &spec.model.sha256, &format!("the {side}'s model"))?;
    }
    ensure!((1..=32).contains(&req.in_flight) && (1..=24).contains(&req.rollout_workers));
    req.candidate.validate()?;
    req.control.validate()?;
    ensure!(req.pricing.continuation.as_ref().is_none_or(|p| p.wall_ms.is_none()), "wall clock applies only to root choices");
    price::validate(&req.pricing)?;
    ensure!(!out.join("report.json").exists(), "{} already holds a report", out.display());
    fs::create_dir_all(out)?;
    let binary = crab_arena::factual::digest(&std::env::current_exe()?)?;
    let panel_bytes = req.panel.read()?;
    let mut panel: Panel = serde_json::from_slice(&panel_bytes)?;
    ensure!(panel.schema == "crab-decision-panel-v1" && panel.kwg_sha256 == req.kwg.sha256, "panel and lexicon disagree");
    let (prefix, selected) = select_prefix(&mut panel, req.limit, req.bands.as_deref())?;
    let lex = Kwg::from_bytes(&req.kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&req.klv.read()?).map_err(anyhow::Error::msg)?;

    let shared = choose::Shared {
        panel: &panel, panel_sha256: &req.panel.sha256, kwg_sha256: &req.kwg.sha256, klv_sha256: &req.klv.sha256,
        lex: &lex, klv: &klv, cache: &req.cache, binary: &binary, accepted: &req.reuse_choices_from_binaries,
        in_flight: req.in_flight, rollout_workers: req.rollout_workers,
    };
    // The control first: it is the side a later comparison finds cached.
    let control = choose::choices(&shared, &req.control)?;
    let candidate = choose::choices(&shared, &req.candidate)?;
    eprintln!("decision-ruler: choices ready (control searched {} in {:.1}s, candidate searched {} in {:.1}s)",
        control.searched, control.seconds, candidate.searched, candidate.seconds);

    let job = price::Job { panel: &panel, panel_sha256: &req.panel.sha256, lex: &lex, klv: &klv,
        in_flight: req.in_flight, rollout_workers: req.rollout_workers };
    let priced = price::run(&job, &candidate.records, &control.records, &req.pricing)?;
    let receipt = json!({
        "schema": "crab-decision-ruler-priced-v1",
        "request_sha256": arena_record::hash(&input),
        "binary_sha256": binary,
        "panel": {"sha256": req.panel.sha256, "role": panel.role, "positions": panel.positions.len(), "limit": req.limit, "prefix_positions": prefix, "bands": req.bands},
        "kwg_sha256": req.kwg.sha256, "klv_sha256": req.klv.sha256,
        "candidate": {"player": req.candidate, "choices_key": candidate.key, "searched": candidate.searched,
            "seconds": candidate.seconds, "device": candidate.device, "binaries": candidate.binaries},
        "control": {"player": req.control, "choices_key": control.key, "searched": control.searched,
            "seconds": control.seconds, "device": control.device, "binaries": control.binaries},
        "pricing": req.pricing, "pricing_seconds": priced.seconds, "playouts": priced.playouts,
        "continuation": priced.continuation,
        "disagreements": priced.disagreements, "rows": priced.rows,
    });
    publish(&out.join("priced.json"), &receipt)?;
    let summary = report::summarize(&panel, &priced, &receipt, selected)?;
    publish(&out.join("report.json"), &summary)?;
    println!("{}", report::text(&summary));
    Ok(())
}

#[cfg(test)]
mod tests;
