use super::{price::{Row, Tally}, *};
use crab_core::player::static_choice;

fn row(id: &str, game: u64, band: usize, mp: f64) -> Row {
    Row { id: id.into(), game, band, bag: 40, candidate: "A".into(), control: "B".into(), worlds: 256,
        mp, mp_se: 0.005, spread: 10. * mp, spread_se: 1., better: 0, worse: 0, same_worlds: None }
}

fn position(id: &str, game: u64, band: usize) -> Position {
    Position { id: id.into(), game, source: 0, ply: 0, bag: [10, 20, 40][band], band, cgp: String::new(), prefix: vec![] }
}

fn panel(positions: Vec<Position>) -> Panel {
    Panel { schema: "crab-decision-panel-v1".into(), role: "work".into(), seed: 1, per_game: 3, kwg_sha256: "k".into(),
        sources: vec![], population: panel::Population { games: 4, turns: 80, band_turns: [10, 20, 50],
            decisions_per_player_game: 10. }, band_positions: [0; 3], games: 0, positions }
}

fn player(sha: &str) -> PlayerSpec {
    serde_json::from_value(json!({"model": {"path": "unused.bin", "sha256": sha}})).unwrap()
}

#[test]
fn a_search_seed_names_the_position_and_the_salt_and_never_the_player() {
    // The seed function is given no player, so two players that share a salt
    // search a position on the same sampled worlds.
    assert_eq!(search_seed("panel", "7:3", 0), search_seed("panel", "7:3", 0));
    let seeds: std::collections::BTreeSet<u64> = [("panel", "7:3", 0), ("panel", "7:4", 0), ("panel", "8:3", 0),
        ("panel", "7:3", 1), ("other", "7:3", 0)].into_iter().map(|(p, id, salt)| search_seed(p, id, salt)).collect();
    assert_eq!(seeds.len(), 5);
    // A pricing world is named by position and index alone: both moves get it.
    assert_eq!(world_seed("panel", "7:3", 0, 5), world_seed("panel", "7:3", 0, 5));
    let worlds: std::collections::BTreeSet<u64> = (0..4096).map(|w| world_seed("panel", "7:3", 0, w)).collect();
    assert_eq!(worlds.len(), 4096);
    assert_ne!(world_seed("panel", "7:3", 0, 5), world_seed("panel", "7:3", 1, 5));
    // Search worlds and pricing worlds come from different labels.
    assert_ne!(search_seed("panel", "7:3", 0), world_seed("panel", "7:3", 0, 0));
}

#[test]
fn cached_choices_are_keyed_by_net_settings_panel_and_salt() {
    let key = |p: &PlayerSpec, panel: &str| choose::key(&choose::settings(p, panel, "kwg", "klv"));
    let base = player("net-a");
    assert_eq!(key(&base, "panel"), key(&player("net-a"), "panel"));
    let mut variants = vec![key(&base, "panel"), key(&player("net-b"), "panel"), key(&base, "held-back")];
    for edit in [|p: &mut PlayerSpec| p.leaves = Leaves::All(1024), |p: &mut PlayerSpec| p.seed_salt = 1,
        |p: &mut PlayerSpec| p.allocator = "top-two".into(), |p: &mut PlayerSpec| p.depth = [4, 2, 4],
        |p: &mut PlayerSpec| p.field_size = 32, |p: &mut PlayerSpec| p.score_empty = false,
        |p: &mut PlayerSpec| p.wall_ms = Some(2500)] {
        let mut p = player("net-a");
        edit(&mut p);
        variants.push(key(&p, "panel"));
    }
    let distinct: std::collections::BTreeSet<_> = variants.iter().collect();
    assert_eq!(distinct.len(), variants.len());
    // Where the checkpoint sits on disk is not part of the key. Its digest is.
    let mut moved = player("net-a");
    moved.model.path = "elsewhere.bin".into();
    assert_eq!(key(&moved, "panel"), key(&base, "panel"));
}

#[test]
fn a_tally_takes_the_first_move_minus_the_second_from_the_movers_side() {
    let mut t = Tally::default();
    // First move wins by 10, second loses by 5: one full match point.
    t.add(10, -5);
    assert_eq!((t.mp().0, t.spread().0, t.better, t.worse), (1., 15., 1, 0));
    // First ties, second wins: half a point the other way.
    let mut t = Tally::default();
    t.add(0, 7);
    assert_eq!((t.mp().0, t.spread().0, t.better, t.worse), (-0.5, -7., 0, 1));
    // Swapping the two moves flips every figure.
    let (mut ab, mut ba) = (Tally::default(), Tally::default());
    for (a, b) in [(30, -2), (-40, 12), (5, 5), (0, -1), (-3, -90)] {
        ab.add(a, b);
        ba.add(b, a);
    }
    assert_eq!((ab.mp().0, ab.spread().0, ab.better, ab.worse), (-ba.mp().0, -ba.spread().0, ba.worse, ba.better));
    assert_eq!(ab.mp().1, ba.mp().1);
    // Two wins of different size are level in match points and not in spread.
    let mut t = Tally::default();
    t.add(50, 1);
    t.add(50, 1);
    assert_eq!((t.mp(), t.spread().0), ((0., 0.), 49.));
}

#[test]
fn the_error_treats_one_games_positions_as_one_draw() {
    // Six positions, each its own game: the ordinary standard error.
    let apart: Vec<(u64, f64)> = [0.1, -0.1, 0.1, -0.1, 0.1, -0.1].into_iter().enumerate().map(|(g, v)| (g as u64, v)).collect();
    let (mean, se, games) = report::clustered(&apart);
    let plain = (apart.iter().map(|v| v.1 * v.1).sum::<f64>() / 5. / 6.).sqrt();
    assert!((mean, games) == (0., 6) && (se - plain).abs() < 1e-12);
    // The same values with equal ones sharing a game: two clusters whose
    // sums are +0.3 and -0.3, a wider error than six independent draws.
    let together: Vec<(u64, f64)> = apart.iter().map(|&(g, v)| (g % 2, v)).collect();
    let (_, clustered, games) = report::clustered(&together);
    assert!(games == 2 && (clustered - (2. * 2. * 0.09_f64 / 36.).sqrt()).abs() < 1e-12 && clustered > se);
    // Opposite values inside each game cancel within the cluster.
    let cancelling: Vec<(u64, f64)> = apart.iter().map(|&(g, v)| (g / 2, v)).collect();
    assert!(report::clustered(&cancelling).1 < 1e-12);
}

#[test]
fn the_draw_keeps_band_shares_caps_a_game_and_splits_games_between_panels() {
    // 400 games of 16 turns: bags 86 down to 11 in steps of five.
    let games: Vec<(u64, Vec<usize>)> = (0..400).map(|g| (1000 + g, (0..16).map(|t| 86 - 5 * t).collect())).collect();
    let (picks, population) = panel::select(&games, 7, 300, 3).unwrap();
    // Per game: bags 11 (one turn in 8-14), 16 to 26 (three in 15-30), twelve above.
    assert_eq!((population.games, population.turns, population.band_turns), (400, 6400, [400, 1200, 4800]));
    assert_eq!(population.decisions_per_player_game, 8.);
    let mut seen = [std::collections::BTreeSet::new(), std::collections::BTreeSet::new()];
    for (role, picked) in picks.iter().enumerate() {
        let mut bands = [0; 3];
        let mut per_game = std::collections::BTreeMap::new();
        for &(g, ply) in picked {
            bands[band(games[g].1[ply])] += 1;
            *per_game.entry(g).or_insert(0) += 1;
            seen[role].insert(g);
        }
        // 300 positions in the shares play visits the bands: 1/16, 3/16, 12/16.
        assert_eq!(bands, [19, 56, 225]);
        assert!(per_game.values().all(|&n| n <= 3));
        let distinct: std::collections::BTreeSet<_> = picked.iter().collect();
        assert_eq!(distinct.len(), 300);
    }
    // No game feeds both the working panel and the held-back one.
    assert!(seen[0].is_disjoint(&seen[1]));
    // The draw is fixed by its seed.
    assert_eq!(panel::select(&games, 7, 300, 3).unwrap().0, picks);
    assert_ne!(panel::select(&games, 8, 300, 3).unwrap().0, picks);
    // A panel the games cannot fill is refused.
    assert!(panel::select(&games[..20], 7, 300, 3).is_err());
}

fn lexicon() -> (Kwg, Klv) {
    let read = |name: &str| fs::read(std::env::var(name).unwrap_or_else(|_| panic!("set {name}"))).unwrap();
    let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
    lex.word_map();
    (lex, Klv::from_bytes(&read("CRAB_KLV")).unwrap())
}

/// A position `plies` static moves into the deal `seed`, as a panel stores it.
fn played(seed: u64, plies: usize, lex: &Kwg, klv: &Klv) -> Position {
    let mut game = Referee::new(seed);
    let mut prefix = vec![];
    for _ in 0..plies {
        let mover = game.observation(Seat::First).public.turn;
        let choice = static_choice(lex, klv, &View::of(&game.observation(seat(mover))));
        let action = crab_core::referee::Action::try_from(choice.action).unwrap();
        let score = game.play(action, |w| lex.contains_word(w)).unwrap();
        prefix.push((Move::from(choice.action), score));
    }
    let mover = game.observation(Seat::First).public.turn;
    let obs = game.observation(seat(mover));
    Position { id: format!("{seed}:{plies}"), game: seed, source: 0, ply: plies, bag: obs.bag_size, band: band(obs.bag_size),
        cgp: arena_record::cgp(obs.public, &arena_record::rack(obs.own.rack)), prefix }
}

#[test]
#[ignore = "requires CRAB_KWG and CRAB_KLV"]
fn a_root_holds_the_public_state_and_the_movers_rack_and_nothing_hidden() {
    let (lex, klv) = lexicon();
    for (seed, plies) in [(11, 0), (11, 1), (12, 4), (13, 7), (14, 10)] {
        let position = played(seed, plies, &lex, &klv);
        // `restore` itself rebuilds the root under a fresh hidden deal and
        // refuses a difference. Check that here against several deals, and
        // check that those deals really do change the hidden part.
        let root = Root::restore(&position, &lex).unwrap();
        let mut game = Referee::new(seed);
        for &(mv, _) in &position.prefix {
            game.play(crab_core::referee::Action::try_from(Action::from(mv)).unwrap(), |w| lex.contains_word(w)).unwrap();
        }
        let mover = root.public.turn;
        let own = game.observation(seat(mover)).own.rack;
        let hidden = game.observation(seat(1 - mover)).own.rack;
        let mut changed = 0;
        for redeal in 0..8 {
            let other = Referee::sample_hidden(&root.public, own, root.bag, 900 + redeal).unwrap();
            assert!(root.same_information(&Root::of(&other)));
            changed += usize::from(other.observation(seat(1 - mover)).own.rack != hidden);
        }
        assert!(changed >= 7, "the redeals left the opponent's rack unchanged");
        // The mover's own rack is part of the root: another rack is another root.
        let swapped = Referee::sample_hidden(&root.public, hidden, root.bag, 5).unwrap();
        assert!(hidden == own || !root.same_information(&Root::of(&swapped)));
    }
    // A record that names another rack or board is refused.
    let mut wrong = played(12, 4, &lex, &klv);
    wrong.cgp = played(12, 5, &lex, &klv).cgp;
    assert!(Root::restore(&wrong, &lex).is_err());
}

#[test]
#[ignore = "requires CRAB_KWG and CRAB_KLV"]
fn both_moves_meet_the_same_worlds_and_the_price_is_the_movers() {
    let (lex, klv) = lexicon();
    let cfg = Pricing { block: 64, max_worlds: 128, target_se: 0., ..Pricing::default() };
    // Seat 0 moves at even plies and seat 1 at odd ones.
    for (seed, plies) in [(21, 0), (21, 1), (22, 6), (23, 9)] {
        let position = played(seed, plies, &lex, &klv);
        let root = Root::restore(&position, &lex).unwrap();
        assert_eq!(root.public.turn, plies % 2);
        let field = crab_core::player::shortlist(&lex, &klv, &root.view, 4);
        let best = (field[0].action, field[0].score);
        let rival = (field[field.len() - 1].action, field[field.len() - 1].score);
        let pass = (Action::Pass, 0);
        let world = |w| world_seed("panel", &position.id, 0, w);
        let price = |a, b| price::price_one(&lex, &klv, &root, a, b, &cfg, world).unwrap().policy;
        // A move against itself is level on every world: same opponent rack,
        // same bag order, same exchange stream.
        for mv in [best, rival, pass] {
            let same = price(mv, mv);
            assert_eq!((same.n, same.mp(), same.spread(), same.better, same.worse), (128, (0., 0.), (0., 0.), 0, 0));
        }
        // Swapping the two moves flips the price exactly.
        let (ab, ba) = (price(best, rival), price(rival, best));
        assert_eq!((ab.mp().0, ab.spread().0, ab.better, ab.worse), (-ba.mp().0, -ba.spread().0, ba.worse, ba.better));
        // The static best move beats a pass for the mover in either seat.
        let gain = price(best, pass);
        assert!(gain.spread().0 > 5. && gain.mp().0 > 0., "seed {seed} ply {plies}: {gain:?}");
        // The price repeats.
        assert_eq!(price(best, pass), gain);
    }
    // An exchange draws from the same bag order and return stream in both arms.
    let position = played(24, 2, &lex, &klv);
    let root = Root::restore(&position, &lex).unwrap();
    let mut tiles = [0u8; 27];
    let held = root.view.rack.iter().position(|&n| n > 0).unwrap();
    tiles[held] = 1;
    let swap = (Action::Exchange(tiles), 0);
    let level = price::price_one(&lex, &klv, &root, swap, swap, &cfg, |w| world_seed("panel", &position.id, 0, w)).unwrap().policy;
    assert_eq!((level.n, level.spread(), level.better + level.worse), (128, (0., 0.), 0));
}

#[test]
#[ignore = "requires CRAB_KWG and CRAB_KLV"]
fn pricing_stops_at_its_error_target_or_its_cap() {
    let (lex, klv) = lexicon();
    let position = played(31, 5, &lex, &klv);
    let root = Root::restore(&position, &lex).unwrap();
    let field = crab_core::player::shortlist(&lex, &klv, &root.view, 2);
    let (a, b) = ((field[0].action, field[0].score), (Action::Pass, 0));
    let world = |w| world_seed("panel", &position.id, 0, w);
    let loose = Pricing { block: 32, max_worlds: 512, target_se: 0.05, ..Pricing::default() };
    let t = price::price_one(&lex, &klv, &root, a, b, &loose, world).unwrap().policy;
    assert!(t.n % 32 == 0 && (t.mp().1 < 0.05 || t.n == 512));
    let capped = Pricing { block: 32, max_worlds: 96, target_se: 0., ..Pricing::default() };
    assert_eq!(price::price_one(&lex, &klv, &root, a, b, &capped, world).unwrap().policy.n, 96);
    // A longer run extends a shorter one on the same worlds.
    let short = Pricing { block: 32, max_worlds: 32, target_se: 0., ..Pricing::default() };
    let long = Pricing { block: 16, max_worlds: 32, target_se: 0., ..Pricing::default() };
    assert_eq!(price::price_one(&lex, &klv, &root, a, b, &short, world).unwrap(),
        price::price_one(&lex, &klv, &root, a, b, &long, world).unwrap());
}

#[test]
#[ignore = "requires CRAB_KWG and CRAB_KLV"]
fn a_searched_continuation_is_priced_beside_the_static_one_on_its_own_worlds() {
    let (lex, klv) = lexicon();
    let position = played(41, 6, &lex, &klv);
    let root = Root::restore(&position, &lex).unwrap();
    let field = crab_core::player::shortlist(&lex, &klv, &root.view, 3);
    let (best, rival) = ((field[0].action, field[0].score), (field[2].action, field[2].score));
    let world = |w| world_seed("panel", &position.id, 0, w);
    let fixed = Pricing { block: 16, max_worlds: 32, target_se: 0., ..Pricing::default() };
    let searched = Pricing { policy: "searched".into(), inner_worlds: 4, ..fixed.clone() };
    let plain = price::price_one(&lex, &klv, &root, best, rival, &fixed, world).unwrap();
    assert!(plain.fixed.is_none());
    let both = price::price_one(&lex, &klv, &root, best, rival, &searched, world).unwrap();
    let (same, shift) = both.fixed.unwrap();
    // The static games beside the searched ones are the static pricing itself.
    assert_eq!(same, plain.policy);
    // The shift is the searched price less the static one, world by world.
    assert_eq!((shift.n, shift.mp().0, shift.spread().0),
        (32, both.policy.mp().0 - same.mp().0, both.policy.spread().0 - same.spread().0));
    // A move against itself is level under the searched policy too.
    let level = price::price_one(&lex, &klv, &root, best, best, &searched, world).unwrap();
    assert_eq!((level.policy.mp(), level.policy.spread(), level.fixed.unwrap().1.mp()), ((0., 0.), (0., 0.), (0., 0.)));
    // A neural policy needs its continuation player, and a native one refuses it.
    let neural = Pricing { policy: "neural".into(), ..fixed.clone() };
    assert!(price::validate(&neural).is_err());
    price::validate(&Pricing { continuation: Some(player("a")), ..neural }).unwrap();
    assert!(price::validate(&Pricing { continuation: Some(player("a")), ..fixed }).is_err());
}

/// A continuation that plays the static move and records what it was shown.
struct Recording<'a> {
    lex: &'a Kwg,
    klv: &'a Klv,
    seen: Vec<(String, [u16; 2], usize, u64)>,
}

impl price::Continuation for Recording<'_> {
    fn choose(&mut self, view: &View, exchanged: [u16; 2], bag: usize, seed: u64) -> Result<(Action, i32)> {
        self.seen.push((format!("{view:?}"), exchanged, bag, seed));
        let choice = static_choice(self.lex, self.klv, view);
        Ok((choice.action, choice.score))
    }
}

#[test]
#[ignore = "requires CRAB_KWG and CRAB_KLV"]
fn a_continuation_sees_only_the_movers_view_and_settles_from_the_roots_side() {
    use crab_core::player::{Candidate, searched_settlement::{Deals, Policy}};
    let (lex, klv) = lexicon();
    // Seat 1 is the root mover here, so the root's side is not the first seat's.
    let position = played(51, 3, &lex, &klv);
    let root = Root::restore(&position, &lex).unwrap();
    let deals = Deals::new(&lex, &root.view);
    let best = static_choice(&lex, &klv, &root.view);
    let mv = Candidate { action: best.action, score: best.score, prior: 0., samples: 0, mean: 0. };
    for world in 0..12 {
        let fork = deals.fork(&deals.sample(world_seed("panel", &position.id, 0, world))).play(&mv);
        let fixed = fork.settle(&klv, Policy::Endgame, 1, 2000).unwrap().spread;
        let mut mover = Recording { lex: &lex, klv: &klv, seen: vec![] };
        // A continuation that plays the static move at every turn settles
        // exactly where the static policy does: same seat, same sign, same draws.
        let spread = price::continue_game(&mut mover, &klv, fork, 1, [0, 0], 2000, 77).unwrap();
        assert_eq!(spread, fixed);
        // It was asked only while the bag held eight or more, with a seed
        // that names the ply and not the world.
        assert!(mover.seen.iter().all(|s| s.2 >= 8));
        for (ply, shown) in mover.seen.iter().enumerate() {
            assert_eq!(shown.3, 77 ^ (ply as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
        }
    }
    // The static policy never exchanges here unless forced, so count exchanges
    // through a root exchange: the root mover's count reaches the opponent
    // as its second figure and comes back to the mover as its first.
    let mut tiles = [0u8; 27];
    tiles[root.view.rack.iter().position(|&n| n > 0).unwrap()] = 1;
    let swap = Candidate { action: Action::Exchange(tiles), score: 0, prior: 0., samples: 0, mean: 0. };
    let fork = deals.fork(&deals.sample(5)).play(&swap);
    let mut mover = Recording { lex: &lex, klv: &klv, seen: vec![] };
    price::continue_game(&mut mover, &klv, fork, 1, [1, 0], 2000, 1).unwrap();
    let placed_only = |seen: &[(String, [u16; 2], usize, u64)]| seen.len() >= 2 && seen[0].1 == [0, 1] && seen[1].1[0] == 1;
    assert!(placed_only(&mover.seen), "{:?}", mover.seen.iter().map(|s| s.1).collect::<Vec<_>>());
}

#[test]
fn agreements_count_zero_and_a_better_candidate_reads_positive() {
    // Four positions in three games. The candidate's move is priced +0.10 at
    // one and -0.02 at another. Two agreements count zero.
    let panel = panel(vec![position("1:0", 1, 0), position("1:1", 1, 2), position("2:0", 2, 2), position("3:0", 3, 1)]);
    let priced = price::Priced { rows: vec![row("1:0", 1, 0, 0.10), row("2:0", 2, 2, -0.02)], disagreements: 2,
        seconds: 1., playouts: 1024, continuation: serde_json::Value::Null };
    let receipt = json!({"pricing": {"max_worlds": 4096}, "candidate": {}, "control": {}, "panel": {}});
    let report = report::summarize(&panel, &priced, &receipt, [true; 3]).unwrap();
    assert_eq!(report["complete"], true);
    let near = |v: &serde_json::Value, x: f64| (v.as_f64().unwrap() - x).abs() < 1e-9;
    assert!(near(&report["result"]["mp_per_100_decisions"], 100. * (0.10 - 0.02) / 4.));
    assert!(near(&report["pooled"]["disagreement_rate"], 0.5));
    assert_eq!((&report["pooled"]["signs"]["positive"], &report["pooled"]["signs"]["negative"]), (&json!(1), &json!(1)));
    // Bands divide by their own positions: one low position, one mid, two high.
    assert!(near(&report["bands"][0]["mp_per_100_decisions"], 10.));
    assert!(near(&report["bands"][1]["mp_per_100_decisions"], 0.));
    assert!(near(&report["bands"][2]["mp_per_100_decisions"], -1.));
    assert!(near(&report["per_game_approximation"]["share_points"], 2. * 10.));
    // Swapping the sides flips the sign and nothing else.
    let swapped = price::Priced { rows: vec![row("1:0", 1, 0, -0.10), row("2:0", 2, 2, 0.02)], disagreements: 2,
        seconds: 1., playouts: 1024, continuation: serde_json::Value::Null };
    let other = report::summarize(&panel, &swapped, &receipt, [true; 3]).unwrap();
    assert!(near(&other["result"]["mp_per_100_decisions"], -2.));
    assert!(near(&other["result"]["se"], report["result"]["se"].as_f64().unwrap()));
    // A pricing limit leaves one disagreement unpriced: the report says so.
    let cut = price::Priced { rows: vec![row("1:0", 1, 0, 0.10)], disagreements: 2, seconds: 1., playouts: 512, continuation: serde_json::Value::Null };
    let partial = report::summarize(&panel, &cut, &receipt, [true; 3]).unwrap();
    assert_eq!((&partial["complete"], &partial["pooled"]["positions"]), (&json!(false), &json!(1)));
}

#[test]
fn a_searching_player_is_budgeted_in_net_evaluations_and_cached_apart() {
    let spec = |extra: serde_json::Value| -> PlayerSpec {
        let mut v = json!({"model": {"path": "m", "sha256": "a"}});
        v.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        serde_json::from_value(v).unwrap()
    };
    // The default is the greedy reply, counted in rollouts.
    let greedy = player("a");
    assert_eq!((greedy.reply_k, greedy.reply_plies.as_str(), greedy.net_budget()), (1, "first", false));
    // Four scored replies take the net-evaluation unit unless told otherwise.
    let k4 = spec(json!({"reply_k": 4}));
    assert!(k4.net_budget() && k4.reply().unwrap().k == 4);
    k4.validate().unwrap();
    assert!(spec(json!({"reply_k": 4, "unit": "branch-leaves"})).validate().is_err());
    assert!(spec(json!({"reply_k": 4, "allocator": "top-two"})).validate().is_err());
    assert!(spec(json!({"reply_k": 3})).validate().is_err());
    assert!(spec(json!({"reply_k": 4, "reply_plies": "sometimes"})).validate().is_err());
    let every = |later: Option<usize>| {
        let mut p = spec(json!({"reply_k":4,"reply_plies":"every","depth":[4,4,4],"leaves":8192}));
        p.reply_later_k = later;
        p.validate().unwrap();
        p
    };
    let (uniform, explicit, taper) = (every(None), every(Some(4)), every(Some(2)));
    let cache = |p:&PlayerSpec| choose::settings(p,"panel","kwg","klv");
    assert_eq!(cache(&uniform), cache(&explicit));
    assert_ne!(choose::key(&cache(&uniform)), choose::key(&cache(&taper)));
    let mut staged = every(Some(2));
    staged.depth_schedule = Some(Default::default());
    staged.validate().unwrap();
    let budget_case = |percent| spec(json!({"reply_k":4,"reply_plies":"every","depth":[4,4,4],
        "leaves":[8192,8192,1536],"depth_schedule":{"deep_percent":percent}})).validate();
    assert!(budget_case(50).is_ok());
    assert!(budget_case(95).is_err());
    assert!(budget_case(1).is_err());
    assert!(cache(&staged)["depth_schedule"].get("greedy_scout").is_none());
    let mut scout = every(Some(2));
    scout.depth_schedule = Some(crab_core::player::cutoff::greedy::reply::DepthSchedule {
        greedy_scout: true, ..Default::default()
    });
    scout.validate().unwrap();
    assert_eq!(cache(&scout)["depth_schedule"]["greedy_scout"], true);
    let eight_finalists = cache(&staged);
    assert_ne!(eight_finalists, cache(&taper));
    staged.depth_schedule.as_mut().unwrap().finalists = 4;
    assert_ne!(cache(&staged), eight_finalists);
    assert_eq!(taper.reply().unwrap().max_evaluations(4,31),9);
    assert_eq!(uniform.reply().unwrap().max_evaluations(4,31),13);
    let narrow_tree = spec(json!({"reply_k":4,"reply_plies":"tree-low-bag","leaves":8192}));
    let wide_tree = spec(json!({"reply_k":4,"reply_plies":"tree-low-bag","response_k":4,"leaves":8192}));
    narrow_tree.validate().unwrap();
    wide_tree.validate().unwrap();
    let cache = |p:&PlayerSpec| choose::settings(p,"panel","kwg","klv");
    assert_eq!(cache(&narrow_tree)["response_k"],2);
    assert_eq!(cache(&wide_tree)["response_k"],4);
    assert_ne!(choose::key(&cache(&wide_tree)),choose::key(&cache(&narrow_tree)));
    assert!(spec(json!({"reply_k":4,"reply_plies":"tree-low-bag","response_k":4,"leaves":2048})).validate().is_err());
    assert!(spec(json!({"reply_k":4,"reply_plies":"first","response_k":4})).validate().is_err());
    // A small continuation: 256 evaluations cover 16 candidates at five a
    // rollout (16 + 8 + 4 + 2 rollouts, 150 evaluations) and not 64.
    spec(json!({"reply_k": 4, "leaves": 256, "field_size": 16, "depth": [2, 2, 2]})).validate().unwrap();
    assert!(spec(json!({"reply_k": 4, "leaves": 256, "depth": [2, 2, 2]})).validate().is_err());
    // K1 may also be counted in net evaluations, so both arms of a
    // comparison can use one unit.
    let k1_net = spec(json!({"unit": "net-evaluations"}));
    k1_net.validate().unwrap();
    assert!(k1_net.net_budget());
    // Each of these is a different player to the cache. The greedy default
    // keeps the key it had before reply search existed.
    let key = |p: &PlayerSpec| choose::key(&choose::settings(p, "panel", "kwg", "klv"));
    let keys: std::collections::BTreeSet<String> = [&greedy, &k4, &k1_net, &spec(json!({"reply_k": 4, "reply_plies": "every"})),
        &spec(json!({"reply_k": 8}))].into_iter().map(key).collect();
    assert_eq!(keys.len(), 5);
    let mixed = spec(json!({"reply_k": 4, "reply_field": "mixed-blocking"}));
    mixed.validate().unwrap();
    assert_eq!(mixed.reply().unwrap().field.name(), "mixed-blocking");
    assert_ne!(key(&mixed), key(&k4));
    assert_eq!(key(&k4), key(&spec(json!({"reply_k": 4, "reply_field": "static"}))));
    assert!(spec(json!({"reply_field": "mixed-blocking"})).validate().is_err());
    assert!(choose::settings(&greedy, "panel", "kwg", "klv").get("reply_k").is_none());
    assert_eq!(choose::settings(&k4, "panel", "kwg", "klv")["unit"], "net-evaluations");
}
