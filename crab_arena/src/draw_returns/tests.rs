use super::*;
use gen0::{SiblingArmV1, SiblingGroupV1};

/// Run a real root move through both the referee and the live reply chooser.
/// A one-move prefix gives the chooser the same two public events as the tape.
#[test]
#[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
fn public_afterstates_match_live_replies() -> Result<()> {
    use crate::stage2_tape::{Tape, play, seat};
    use crab_core::{
        Seat,
        movegen::Action,
        player::{View, cutoff::greedy::reply::inspect_world, shortlist},
        referee::Referee,
    };

    let read = |key| -> Result<_> { Ok(fs::read(std::env::var(key)?)?) };
    let k = Kwg::from_bytes(&read("CRAB_KWG")?).map_err(anyhow::Error::msg)?;
    let l = Klv::from_bytes(&read("CRAB_KLV")?).map_err(anyhow::Error::msg)?;
    let (mut compared, mut drained, mut exchanges, mut hidden) = (0, 0, 0, 0);
    for seed in 4401..=4406 {
        let mut game = Referee::new(seed);
        let mut tape = Tape::default();
        let mut ply = 0;
        loop {
            let mover = game.observation(Seat::First).public.turn;
            let obs = game.observation(seat(mover));
            if obs.public.terminal || obs.bag_size < 2 {
                break;
            }
            let view = View::of(&obs);
            let opponent = game.observation(seat(1 - mover)).own.rack;
            let bag: Vec<_> = (0..27)
                .flat_map(|i| std::iter::repeat_n(i as u8, usize::from(view.unseen[i] - opponent[i])))
                .collect();
            let counts = [tape.exchanges[mover], tape.exchanges[1 - mover]];
            let mv = shortlist(&k, &l, &view, 1).into_iter().next().context("missing root")?;
            let used = mv.action.consumed();
            let prior_keep = std::array::from_fn(|i| view.rack[i] - used[i]);
            play(&k, &mut game, mv.action, mv.score)?;
            tape.push(mover, mv.action, mv.score);
            ply += 1;
            let reply = game.observation(seat(1 - mover));
            if reply.public.terminal || reply.bag_size < 2 {
                break;
            }
            let rows = inspect_world(
                &k, &l, &view, opponent, &bag, seed, [0; 27], &[(mv.action, mv.score)], 12,
                counts, LeafCriticInput::from_leaf,
            ).map_err(anyhow::Error::msg)?;
            for ((action, score), live) in rows {
                let mut fork = game.clone();
                play(&k, &mut fork, action, score)?;
                let mut after = tape;
                after.push(1 - mover, action, score);
                let mut keeps = [[0; 27]; 2];
                keeps[mover] = prior_keep;
                let used = action.consumed();
                keeps[1 - mover] = std::array::from_fn(|i| opponent[i] - used[i]);
                let mut row = after.row(&fork, keeps, ply + 1, 1);
                let pack = |r: &Row, t| pack_public(r, t, &k, &l, reply.bag_size as u8);
                if row.scoreless >= 6 {
                    ensure!(pack(&row, false)?.is_none());
                    continue;
                }
                assert_eq!(pack(&row, false)?.as_ref(), Some(&live), "{seed}/{ply} {action:?}");
                let flipped = pack(&row, true)?;
                compared += 1;
                drained += usize::from(row.bag == 0);
                exchanges += usize::from(matches!(action, Action::Exchange(_)));
                hidden += usize::from(prior_keep != [0; 27]);

                // Poison private fields independently. Even a hidden tile count,
                // a private baseline or a replacement assignment would fail here.
                row.kept[1] = [0; 27];
                row.unassigned = [0; 27];
                row.spread = -123;
                assert_eq!(pack(&row, false)?.as_ref(), Some(&live));
                row.transpose();
                assert_eq!(pack(&row, false)?, flipped);
                ensure!(pack_public(&row, false, &k, &l, 0)?.is_none());
                ensure!(pack_public(&row, false, &k, &l, 1)?.is_none());
            }
        }
    }
    eprintln!("{compared} NWL23 replies, {hidden} opposing keeps, {drained} last draws, {exchanges} exchanges");
    ensure!(compared > 1000 && hidden > 0 && drained > 0 && exchanges > 0);
    Ok(())
}

fn publish(root: &Path, seed: u64, spread: i32) -> Result<PathBuf> {
    let row = Row {
        ply: 1,
        depth: 0,
        board: [0; 225],
        kept: [[0; 27]; 2],
        unassigned: [0; 27],
        scores: [0; 2],
        bag: 51,
        scoreless: 0,
        history: [None; 2],
        exchanges: [0; 2],
        reply: None,
        reply2: None,
        spread,
        proof_ply: None,
    };
    let mut rows = vec![
        row.clone(),
        Row {
            ply: 2,
            bag: 47,
            spread: -spread,
            ..row.clone()
        },
    ];
    rows.extend([
        Row {
            depth: 1,
            ..row.clone()
        },
        Row { depth: 1, ..row },
    ]);
    let d = Deal {
        seed,
        handicap: 0,
        rows,
        proofs: [0, 0, 1],
        explored_turns: 0,
        factual_turns: 2,
    };
    let side = Stage2TargetsV1 {
        refill_counts: vec![0, 4],
        siblings: vec![SiblingGroupV1 {
            root_ply: 0,
            root_seat: 0,
            common_worlds: 50,
            independent_of_selection: true,
            arms: vec![
                SiblingArmV1 {
                    row_index: 2,
                    root_mp: 0.6,
                },
                SiblingArmV1 {
                    row_index: 3,
                    root_mp: 0.4,
                },
            ],
        }],
    };
    crate::stage2_raw::publish(root, 1, &d, &side, &"1".repeat(64), &"2".repeat(64), 12)
}
fn revision(n: u64) -> TeacherRevision {
    TeacherRevision {
        generation: 1,
        optimizer_update: n,
        checkpoint_sha256: format!("{n:064x}"),
    }
}
#[test]
fn only_durable_matching_admissions_are_trainable() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let raw = publish(&dir.path().join("raw"), 1, 90)?;
    let inbox = ReturnInbox::new(dir.path().join("eligible"));
    assert!(inbox.read(&raw).is_err());
    assert!(
        inbox
            .admit_with(&raw, &revision(3), 14., |_| anyhow::bail!(
                "interrupted score"
            ))
            .is_err()
    );
    assert!(inbox.read(&raw).is_err());
    let first = inbox.admit_with(&raw, &revision(3), 14., |_| {
        Ok(vec![ReturnLabel::settled(10); 2])
    })?;
    assert_eq!(first.admission.teacher, revision(3));
    assert_eq!(
        first.units(true).map(|u| u.rows()).collect::<Vec<_>>(),
        [1, 1, 2]
    );
    assert_eq!(first.units(false).count(), 2);
    // Recreate the inbox as on restart. A later teacher must never rescore this game.
    let restored = ReturnInbox::new(dir.path().join("eligible"));
    let retry = restored.admit_with(&raw, &revision(40), 14., |_| {
        panic!("re-scored a seen deal")
    })?;
    assert_eq!(retry.admission, first.admission);
    assert_eq!(retry.labels[0].pmf, first.labels[0].pmf);
    let conflict = publish(&dir.path().join("fork"), 1, -90)?;
    assert!(
        restored
            .admit_with(&conflict, &revision(40), 14., |_| panic!(
                "scored a conflict"
            ))
            .is_err()
    );
    let corrupt = dir.path().join("eligible/1/1-0.returns");
    let mut data = fs::read(&corrupt)?;
    *data.last_mut().unwrap() ^= 1;
    fs::write(corrupt, data)?;
    assert!(restored.read(&raw).is_err());
    Ok(())
}
#[test]
fn held_out_games_never_reach_teacher_or_sampler() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let inbox = ReturnInbox::new(dir.path().join("eligible"));
    for seed in [8, 9] {
        let raw = publish(&dir.path().join("raw"), seed, 0)?;
        assert!(
            inbox
                .admit_with(&raw, &revision(3), 14., |_| panic!("scored held-out game"))
                .is_err()
        );
        assert!(inbox.read(&raw).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires a published mixed D2 game with both eligible and fast replies"]
fn published_mixed_game_freezes_targets_and_reply_masks() -> Result<()> {
    let dir = PathBuf::from(std::env::var("CRAB_AUDIT_RAW_GAME")?);
    let raw = RawGame::open(&dir)?;
    let turns: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("turns.json"))?)?;
    let tmp = tempfile::tempdir()?;
    let m = &raw.manifest;
    let copy = crate::stage2_raw::publish_with_turns(tmp.path(), m.generation, &raw.deal,
        &raw.side, &m.actor_checkpoint_sha256, &m.producer_binary_sha256, m.search_seed, Some(&turns))?;
    let inbox = ReturnInbox::new(tmp.path().join("eligible"));
    let game = inbox.admit_with(&copy, &revision(1), 14., |d| {
        Ok(d.rows.iter().filter(|r| r.depth==0).map(|_|ReturnLabel::settled(7)).collect())
    })?;
    let retry = inbox.admit_with(&copy, &revision(2), 14., |_| panic!("rescored game"))?;
    assert_eq!(game.admission, retry.admission);
    let mut flags = [0;2];
    for (i,(r, masked)) in raw.deal.rows.iter().zip(&game.deal.rows).enumerate() {
        for (offset, witnessed, kept) in [(0,r.reply,masked.reply),(1,r.reply2,masked.reply2)] {
            let eligible = turns["turns"].get(usize::from(r.ply)+offset)
                .is_some_and(|t|t["policy_eligible"]==true);
            assert_eq!(witnessed.is_some() && eligible, kept.is_some());
            if witnessed.is_some() { flags[usize::from(eligible)] += 1; }
        }
        assert_eq!(game.labels[i].pmf,retry.labels[i].pmf);
        if r.depth==0 && r.bag<=7 && r.proof_ply.is_some() {
            assert_eq!(game.labels[i].pmf,ReturnLabel::settled(r.spread).pmf);
        }
    }
    ensure!(flags.iter().all(|&n|n>0));
    Ok(())
}
