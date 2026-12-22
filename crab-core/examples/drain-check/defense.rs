use super::*;

#[derive(Deserialize)]
pub(super) struct Defense {
    pub seed: u64,
    slots: Vec<u16>,
    score: i32,
    upper_half: i64,
    denominator: i64,
    replies: Vec<Reply>,
}
#[derive(Deserialize)]
struct Reply {
    held: String,
    mass: i64,
    slots: Vec<u16>,
    score: i32,
    // Last tile index, physical multiplicity, proved half points and proof node count.
    last: Vec<(usize, i64, Option<i64>, u64)>,
}

fn check_play(
    lex: &Kwg,
    board: &[u8; 225],
    rack: Rack,
    bag: usize,
    slots: &[u16],
    score: i32,
) -> Action {
    let mut padded = [0; 7];
    padded[..slots.len()].copy_from_slice(slots);
    let action = Action::Place(padded);
    assert!(
        generate(lex, board, &[rack], bag)
            .iter()
            .any(|m| m.action == action && m.score == score)
    );
    action
}

pub(super) fn check(
    lex: &Kwg,
    root: &Root,
    v: &View,
    d: &Defense,
    pool: &rayon::ThreadPool,
    time: Duration,
) {
    let action = check_play(lex, &v.board, v.rack, root.bag, &d.slots, d.score);
    assert_eq!(d.slots.len() + 1, root.bag);
    let root_used = action.consumed();
    let Action::Place(slots) = action else {
        unreachable!()
    };
    let after = apply_place(&v.board, &slots);
    // The main checker has independently enumerated all labeled initial refills.
    let mut groups: BTreeMap<_, _> = root
        .classes
        .iter()
        .map(|c| (c.held.as_str(), c.mass))
        .collect();
    for reply in &d.replies {
        assert_eq!(groups.remove(reply.held.as_str()), Some(reply.mass));
    }
    assert!(groups.is_empty());
    let (den, claimed, confirmed, open) = pool.install(|| {
        d.replies
            .par_iter()
            .map(|r| {
                let held = rack(&r.held);
                let reply = check_play(lex, &after, held, 1, &r.slots, r.score);
                let Action::Place(slots) = reply else {
                    unreachable!()
                };
                let next = apply_place(&after, &slots);
                let reply_used = reply.consumed();
                let mut counts: Rack = std::array::from_fn(|t| v.unseen[t] - held[t]);
                let mut upper = 0;
                let mut fresh = 0;
                let mut open = 0;
                assert!(
                    d.score > 0 && r.score > 0,
                    "fixture expects two scoring placements"
                );
                for &(last, m, expected, _) in &r.last {
                    assert!(m > 0);
                    assert_eq!(i64::from(std::mem::take(&mut counts[last])), m);
                    let reported = expected.unwrap_or(2);
                    assert!((0..=2).contains(&reported));
                    upper += m * reported;
                    if reported == 2 {
                        fresh += 2 * m;
                        continue;
                    }
                    let root_hand = std::array::from_fn(|t| {
                        v.rack[t] - root_used[t] + (v.unseen[t] - held[t] - u8::from(t == last))
                    });
                    let reply_hand: Rack =
                        std::array::from_fn(|t| held[t] - reply_used[t] + u8::from(t == last));
                    let child = View {
                        board: next,
                        rack: root_hand,
                        unseen: reply_hand,
                        opponent_rack_size: reply_hand.iter().map(|&n| usize::from(n)).sum(),
                        scores: [v.scores[0] + d.score, v.scores[1] + r.score],
                        scoreless: 0,
                        last: None,
                    };
                    let result = endgame::solve_match(lex, &child, Instant::now() + time);
                    if let Some(w) = result.outcome {
                        let half = 1 + w as i64;
                        assert_eq!(half, reported, "rack {} last {last}", r.held);
                        fresh += m * half;
                    } else {
                        fresh += 2 * m;
                        open += 1;
                    }
                }
                assert_eq!(counts, [0; 27]);
                (
                    2 * root.bag as i64 * r.mass,
                    r.mass * upper,
                    r.mass * fresh,
                    open,
                )
            })
            .reduce(
                || (0, 0, 0, 0),
                |(a, b, c, d), (e, f, g, h)| (a + e, b + f, c + g, d + h),
            )
    });
    assert_eq!((den, claimed), (d.denominator, d.upper_half));
    println!(
        "{} public reply map classes={} claimed<={}/{} fresh<={}/{} unresolved_checked_cells={}",
        root.seed,
        d.replies.len(),
        claimed,
        den,
        confirmed,
        den,
        open
    );
}

pub(super) fn race(
    lex: &Kwg,
    klv: &crab_core::klv::Klv,
    root: &Root,
    v: &View,
    d: &Defense,
    pool: &rayon::ThreadPool,
    time: Duration,
    rival: &Candidate,
    expected: [i64; 2],
) {
    let action = check_play(lex, &v.board, v.rack, root.bag, &d.slots, d.score);
    let candidate = Candidate {
        action,
        score: d.score,
        prior: 0.,
        mean: 0.,
        samples: 0,
    };
    let screen = Choice {
        action,
        score: d.score,
        candidates: vec![candidate, rival.clone()],
        rounds: 1,
        belief: None,
        challenge: None,
    };
    let start = Instant::now();
    let proof = compare_draining_finalists(lex, klv, v, &screen, 2, pool, start + time).unwrap();
    assert_eq!(proof.denominator, d.denominator);
    assert_eq!(proof.bounds[0][0], 0);
    assert!(
        proof.bounds[1][0] <= expected[1] * root.bag as i64
            && proof.bounds[1][1] >= expected[0] * root.bag as i64
    );
    println!(
        "{} last-tile defense vs {} bounds={:?}/{} selected={} us={}",
        root.seed,
        root.arms[1].name,
        proof.bounds,
        proof.denominator,
        proof.selected_rank,
        start.elapsed().as_micros()
    );
}
