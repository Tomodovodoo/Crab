//! Each worker compares the live challengers with the same incumbent on
//! one deal. The coordinator credits draws in their sampled order, including
//! repeated physical copies, independently of which worker finishes first.
use super::*;
use crate::belief::late::Sampler;
use crossbeam_channel::{Receiver, Sender};

struct Deal {
    held: Rack,
    draw: Vec<u8>,
    seed: u64,
    /// How often it stands in the drawing order: its physical orderings
    /// under uniform weights.
    copies: usize,
    /// Its share of `Pool::whole`: physical orderings times the rack's ratio.
    mass: f64,
    rows: Vec<Option<Outcome>>,
    credited: bool,
}

struct Pool {
    deals: Vec<Deal>,
    order: Vec<usize>,
    /// Draws in the order at first, when the deals are enumerated.
    size: Option<usize>,
    /// The enumerated deals' weight together.
    whole: f64,
    /// Enumerated deals not yet credited.
    open: usize,
    /// Racks by weight, for deals that are sampled under a belief.
    sampler: Option<Sampler>,
    bag: usize,
    tiles: Vec<u8>,
    fixed_rack: Option<Rack>,
    ranks: usize,
    rng: Rng,
}
/// Distinct unordered refills with their uniform physical multiplicities.
pub(super) fn draining_deals(v: &View) -> Vec<(Vec<u8>, Rack, i64)> {
    let mut deals: Vec<_> = Pool::new(v, &RackWeights::uniform(v), 0, 0, true, None)
        .deals
        .into_iter()
        .map(|d| (d.draw, d.held, d.copies as i64))
        .collect();
    deals.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    deals
}

impl Pool {
    /// The fewest draws a belief's deals are sampled as, so that rounding
    /// their weights to whole draws hardly moves them.
    const DRAWS: f64 = 4096.;

    fn new(v: &View, racks: &RackWeights, ranks: usize, seed: u64, unordered: bool, fixed_rack: Option<Rack>) -> Self {
        crate::profile_scope!(Draw);
        let bag = count(&v.unseen) - v.opponent_rack_size;
        let stock = if let Some(rack) = fixed_rack {
            assert_eq!(count(&rack), v.opponent_rack_size);
            std::array::from_fn(|t| v.unseen[t].checked_sub(rack[t]).expect("infeasible rack"))
        } else {
            v.unseen
        };
        let tiles: Vec<_> = stock
            .iter()
            .enumerate()
            .flat_map(|(t, &n)| std::iter::repeat_n(t as u8, n as usize))
            .collect();

        let mut pool = Self {
            deals: Vec::new(),
            order: Vec::new(),
            size: None,
            whole: 0.,
            open: 0,
            sampler: None,
            bag,
            tiles,
            fixed_rack,
            ranks,
            rng: Rng::new(seed),
        };
        let weighed = fixed_rack.is_none() && !racks.is_uniform();
        if bag > 4 && !unordered {
            pool.sampler = weighed.then(|| racks.sampler());
            return pool;
        }
        let mut index = HashMap::new();
        let mut add = |held, draw: Vec<u8>| {
            let id = *index.entry(draw.clone()).or_insert_with(|| {
                pool.deals.push(Deal {
                    held: fixed_rack.unwrap_or(held),
                    draw,
                    seed: 0,
                    copies: 0,
                    mass: 0.,
                    rows: vec![None; ranks],
                    credited: false,
                });
                pool.deals.len() - 1
            });
            pool.deals[id].copies += 1;
            pool.order.push(id);
        };
        if unordered {
            for mask in (0usize..1 << pool.tiles.len()).filter(|m| m.count_ones() as usize == bag) {
                let mut held = v.unseen;
                let mut draw = Vec::with_capacity(bag);
                for (i, &t) in pool.tiles.iter().enumerate() {
                    if mask & (1 << i) != 0 {
                        held[t as usize] -= 1;
                        draw.push(t);
                    }
                }
                add(held, draw);
            }
        } else {
            for id in 0..(0..bag).map(|i| pool.tiles.len() - i).product::<usize>() {
                let (held, draw) = decode(id, &pool.tiles, bag);
                add(held, draw);
            }
        }
        for d in &mut pool.deals {
            d.mass = d.copies as f64 * if weighed { racks.ratio(&d.held) } else { 1. };
            pool.whole += d.mass;
        }
        if weighed {
            // Draws in proportion to the weights, at least one of each deal.
            let scale = Self::DRAWS.max(pool.order.len() as f64) / pool.whole;
            pool.order.clear();
            for (id, d) in pool.deals.iter_mut().enumerate() {
                d.copies = (d.mass * scale).round().max(1.) as usize;
                pool.order.extend(std::iter::repeat_n(id, d.copies));
            }
        }
        pool.open = pool.deals.len();
        pool.size = Some(pool.order.len());
        for i in (1..pool.order.len()).rev() {
            let j = pool.rng.below(i + 1);
            pool.order.swap(i, j);
        }
        pool
    }

    fn batch(&mut self, length: usize) -> Vec<usize> {
        crate::profile_scope!(Draw);
        if self.size.is_some() {
            return self
                .order
                .split_off(self.order.len().saturating_sub(length));
        }
        self.deals.clear();
        for _ in 0..length {
            let (held, draw) = if let Some(sampler) = &self.sampler {
                // The rack by weight; the bag is the rest in any order.
                let held = sampler.draw(&mut self.rng);
                let mut left = held;
                let mut draw: Vec<u8> = self.tiles.iter().copied().filter(|&t| {
                    let kept = left[usize::from(t)] > 0;
                    left[usize::from(t)] -= u8::from(kept);
                    !kept
                }).collect();
                self.rng.shuffle(&mut draw);
                (held, draw)
            } else {
                self.rng.shuffle(&mut self.tiles);
                let (draw, rest) = self.tiles.split_at(self.bag);
                let mut held = [0; 27];
                for &t in rest {
                    held[t as usize] += 1;
                }
                (self.fixed_rack.unwrap_or(held), draw.to_vec())
            };
            self.deals.push(Deal {
                held,
                draw,
                seed: self.rng.next(),
                copies: 0,
                mass: 0.,
                rows: vec![None; self.ranks],
                credited: false,
            });
        }
        (0..length).collect()
    }
}

struct Job {
    id: usize,
    held: Rack,
    draws: Vec<u8>,
    seed: u64,
    ranks: Vec<usize>,
    cap: u64,
}

type Reply = (usize, Vec<(usize, Outcome)>);

#[allow(clippy::too_many_arguments)]
fn worker(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    candidates: &[Candidate],
    stop: Instant,
    searched: bool,
    tasks: Receiver<Job>,
    output: Sender<Reply>,
    leaf_v2: bool,
    cancel: Option<&AtomicBool>,
) -> Work {
    crate::profile_scope!(Peg, Tree);
    let mut search = Search::new(kwg, klv, stop, searched, leaf_v2).cancelled_by(cancel);
    let prepared = Prepared::new(kwg, &view.board);
    let mut work = Work::default();
    while let Ok(j) = crate::profiled!(WaitPeg, tasks.recv()) {
        let mut answers = Vec::new();
        if j.cap > search.node_cap {
            search.node_cap = j.cap;
            search.empty.retain(|_, v| v.bounds[0] == v.bounds[1]);
        }
        let state = State {
            kwg,
            prepared: prepared.clone(),
            board: view.board,
            racks: [view.rack, j.held],
            bag: super::super::DrawBag::new(&j.draws),
            scores: view.scores,
            turn: 0,
            scoreless: view.scoreless,
            terminal: false,
        };
        for rank in j.ranks {
            if search.over() {
                break;
            }
            let Some(o) = search.branch(state.clone(), &candidates[rank], j.seed, &mut work) else {
                break;
            };
            answers.push((rank, o));
        }
        if output.send((j.id, answers)).is_err() {
            break;
        }
    }
    work.reply_solves = search.reply_solves;
    work.reply_proofs = search.reply_proofs;
    work
}

struct Workers {
    input: Vec<Sender<Job>>,
    output: Receiver<Reply>,
}
impl Workers {
    fn price(
        &self,
        deals: &mut [Deal],
        ids: &[usize],
        active: &[usize],
        cap: u64,
        deep: bool,
    ) -> usize {
        let mut unique = ids.to_vec();
        unique.sort_unstable();
        unique.dedup();
        let mut count = 0;
        for id in unique {
            let d = &deals[id];
            let ranks: Vec<_> = active
                .iter()
                .copied()
                .filter(|&r| d.rows[r].is_none_or(|o| deep && o.bounds[0] != o.bounds[1]))
                .collect();
            if ranks.is_empty() {
                continue;
            }
            self.input[count % self.input.len()]
                .send(Job {
                    id,
                    held: d.held,
                    draws: d.draw.clone(),
                    seed: d.seed,
                    ranks,
                    cap,
                })
                .unwrap();
            count += 1;
        }
        let mut completed = 0;
        for _ in 0..count {
            let (id, rows) = crate::profiled!(WaitPeg, self.output.recv()).unwrap();
            for (r, mut o) in rows {
                if let Some(old) = deals[id].rows[r] {
                    o.bounds = [
                        o.bounds[0].max(old.bounds[0]),
                        o.bounds[1].min(old.bounds[1]),
                    ];
                    debug_assert!(o.bounds[0] <= o.bounds[1]);
                    o.estimate = o.estimate.clamp(o.bounds[0], o.bounds[1]);
                }
                deals[id].rows[r] = Some(o);
                completed += 1;
            }
        }
        completed
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compare(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    racks: &RackWeights,
    candidates: &[Candidate],
    seed: u64,
    stop: Instant,
    workers: usize,
    wide: bool,
    searched: bool,
    fixed_rack: Option<Rack>,
    leaf_v2: bool,
    batch_limit: Option<usize>,
    mut report: Option<&mut Report<'_>>,
) -> (Vec<Race>, Work) {
    let answered = crate::player::published::answered_flag();
    let cancel = report.as_ref().and_then(|r| r.cancel).or(answered.as_deref());
    // `go peg` values a lone finalist too, with no rival to race: until its
    // deals are done, or proved once deepening. Never in play.
    let solo = report.is_some() && candidates.len() == 1;
    let open = |deals: &[Deal]| deals.iter().any(|d| d.rows[0].is_none_or(|o| o.bounds[0] != o.bounds[1]));
    let over = || Instant::now() >= stop || cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed));
    let bag = count(&v.unseen) - v.opponent_rack_size;
    let unordered = candidates.iter().all(
        |c| matches!(c.action,Action::Place(slots) if slots.iter().filter(|&&s|s!=0).count()>=bag),
    );
    // A report counts physical orderings.
    assert!(report.is_none() || racks.is_uniform());
    let mut pool = Pool::new(
        v,
        racks,
        candidates.len(),
        seed ^ 0xcf167b3d20ed,
        unordered,
        fixed_rack,
    );
    // Chance bounds must count the same physical stock as the deal pool: with
    // the rack known, only the bag is left to chance.
    let mut chance = v.clone();
    if let Some(held) = fixed_rack {
        chance.unseen = std::array::from_fn(|t| v.unseen[t] - held[t]);
        chance.opponent_rack_size = 0;
    }
    let known = fixed_rack.map(|_| RackWeights::uniform(&chance));
    let racks = known.as_ref().unwrap_or(racks);
    let mut classes = DrawClasses::for_candidates(racks, candidates, bag, unordered, searched);
    let mut races: Vec<_> = (1..candidates.len())
        .map(|r| Race::new(r, pool.size, pool.whole))
        .collect();
    let size = workers * 2;
    let mut work = Work::default();
    std::thread::scope(|scope| {
        // The playing team shares one work queue. For a fixed replay, stripe
        // deals across workers so each solver sees a deterministic prefix.
        let queues = if batch_limit.is_some() { workers } else { 1 };
        let (tx, rx): (Vec<_>, Vec<_>) = (0..queues).map(|_| crossbeam_channel::unbounded()).unzip();
        let (out, ready) = crossbeam_channel::unbounded();
        let handles: Vec<_> = (0..workers)
            .map(|i| {
                let (input, replies) = (rx[i % queues].clone(), out.clone());
                scope.spawn(move || worker(kwg, klv, v, candidates, stop, searched, input, replies, leaf_v2, cancel))
            })
            .collect();
        drop(rx);
        drop(out);
        let team = Workers {
            input: tx,
            output: ready,
        };
        let mut left = batch_limit.unwrap_or(usize::MAX);
        let mut cut_short = false;
        // A lone finalist on sampled deals has no rival to settle: it ends
        // once its value is known to the comparison's one-point margin, at
        // four standard errors, on the same doubling looks as `prune`.
        let mut lone = crate::player::Tally::default();
        let settled = |t: &crate::player::Tally| {
            let n = t.n;
            n >= 24 && n % 24 == 0 && (n / 24).is_power_of_two() && 4. * t.standard_error() + 4. / n as f64 <= 0.01
        };
        'sampling: while left > 0 && !over() && (if solo { !settled(&lone) } else { races.iter().any(|r| !r.dropped) }) {
            left -= 1;
            let ids = pool.batch(size);
            if ids.is_empty() {
                break;
            }
            let active: Vec<_> = std::iter::once(0)
                .chain(races.iter().filter(|r| !r.dropped).map(|r| r.rank))
                .collect();
            for &id in &ids {
                let deal = &mut pool.deals[id];
                for &rank in &active {
                    if deal.rows[rank].is_none()
                        && let Some(o) = classes[rank]
                            .as_ref()
                            .and_then(|c| c.exact_outcome(&deal.draw))
                    {
                        deal.rows[rank] = Some(o);
                        work.cache_hits += 1;
                    }
                }
            }
            team.price(&mut pool.deals, &ids, &active, 768, false);
            for id in ids {
                let d = &mut pool.deals[id];
                // An interrupted costly deal cannot be overtaken by cheaper
                // completed successors in the heuristic sample.
                if active.iter().any(|&i| d.rows[i].is_none()) {
                    cut_short = true;
                    break 'sampling;
                }
                let mass = if d.credited { 0. } else { d.mass };
                pool.open -= usize::from(pool.size.is_some() && !d.credited);
                d.credited = true;
                if pool.size.is_none() && let Some(r) = report.as_deref_mut() {
                    // A sampled deal counts each time it is drawn.
                    r.sample(valued(d, 1));
                    if solo {
                        lone.observe(d.rows[0].unwrap().estimate);
                    }
                }
                for &rank in &active {
                    if let Some(c) = &mut classes[rank] {
                        c.observe(chance.unseen, &d.draw, d.rows[rank].unwrap().bounds);
                    }
                }
                for r in races.iter_mut().filter(|r| !r.dropped) {
                    r.observe(
                        d.rows[0].unwrap(),
                        d.rows[r.rank].unwrap(),
                        mass,
                        wide,
                        wide && !unordered,
                        candidates.len() - 1,
                    );
                    r.constrain(&classes, racks.total());
                }
                if solo && settled(&lone) {
                    break;
                }
            }
            // Every deal is in: more draws of them would only blur their
            // weighted mean.
            let all = pool.size.is_some() && pool.open == 0;
            if all {
                for r in races.iter_mut().filter(|r| !r.dropped) {
                    r.count(pool.deals.iter().map(|d| {
                        d.mass * (d.rows[r.rank].unwrap().estimate - d.rows[0].unwrap().estimate)
                    }).sum());
                }
            }
            post_selection(v, candidates, &races);
            if all {
                break;
            }
        }
        let mut passes = usize::from(!cut_short && !over());
        if unordered && pool.open == 0 {
            let mut cap = 768u64;
            let more = |done: usize, r: &Option<&mut Report<'_>>| r.as_ref().and_then(|r| r.passes).is_none_or(|p| done < p);
            while left > 0 && !over() && (if solo { open(&pool.deals) } else { races.iter().any(|r| !r.dropped) }) && more(passes, &report) {
                if let Some(r) = report.as_deref_mut()
                    && let Some(f) = r.on_pass.as_mut()
                {
                    f(passes, &snapshot(&pool.deals));
                }
                cap = cap.saturating_mul(4);
                let mut whole = true;
                for start in (0..pool.deals.len()).step_by(size) {
                    if left == 0 || over() || (!solo && races.iter().all(|r| r.dropped)) {
                        whole = left > 0 && !over();
                        break;
                    }
                    left -= 1;
                    let ids: Vec<_> = (start..(start + size).min(pool.deals.len())).collect();
                    let old: Vec<_> = ids.iter().map(|&id| pool.deals[id].rows.clone()).collect();
                    let active: Vec<_> = std::iter::once(0)
                        .chain(races.iter().filter(|r| !r.dropped).map(|r| r.rank))
                        .collect();
                    work.deepened += team.price(&mut pool.deals, &ids, &active, cap, true);
                    for (id, old) in ids.into_iter().zip(old) {
                        let d = &pool.deals[id];
                        for r in races.iter_mut().filter(|r| !r.dropped) {
                            r.reprice(
                                [old[0].unwrap(), old[r.rank].unwrap()],
                                [d.rows[0].unwrap(), d.rows[r.rank].unwrap()],
                                d.mass,
                                d.copies,
                            );
                        }
                    }
                    post_selection(v, candidates, &races);
                }
                passes += usize::from(whole && !over());
            }
        }
        if let Some(r) = report.as_deref_mut() {
            if pool.size.is_some() {
                r.deals = snapshot(&pool.deals);
            }
            r.unordered = unordered;
            r.exhaustive = pool.size.is_some();
            r.passes_done = passes;
            r.finished = !cut_short && !over();
        }
        drop(team);
        for h in handles {
            work.include(h.join().unwrap());
        }
    });
    (races, work)
}

fn valued(d: &Deal, weight: usize) -> Valued {
    Valued {
        draw: d.draw.clone(),
        weight,
        rows: d.rows.iter().map(|o| o.map(|o| (o.estimate, o.bounds[0] == o.bounds[1]))).collect(),
    }
}

/// The credited deals, each once with its physical multiplicity.
fn snapshot(deals: &[Deal]) -> Vec<Valued> {
    deals.iter().filter(|d| d.credited).map(|d| valued(d, d.copies)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_draw_bounds_cover_every_order_and_credit_each_class_once() {
        let tiles = [0, 0, 1, 2, 26, 26, 26];
        let mut stock = [0; 27];
        for &t in &tiles {
            stock[usize::from(t)] += 1;
        }
        for bag in 2..=6 {
            let orders: usize = (0..bag).map(|i| tiles.len() - i).product();
            let v = View { board: [0; 225], rack: [0; 27], unseen: stock, opponent_rack_size: tiles.len() - bag, scores: [0; 2], scoreless: 0, last: None };
            let racks = RackWeights::uniform(&v);
            for take in 0..=bag {
                let mut classes = DrawClasses::new(&racks, bag, take);
                let mut exact = 0.;
                for id in 0..orders {
                    let (held, draw) = decode(id, &tiles, bag);
                    let own_blanks = draw[bag - take..].iter().filter(|&&t| t == 26).count();
                    let value = (usize::from(held[26]) + own_blanks) as f64 / 4.;
                    exact += value;
                    classes.observe(stock, &draw, [0., value]);
                    classes.observe(stock, &draw, [value, value]);
                    classes.observe(stock, &draw, [0., value]);
                        assert_eq!(
                            classes.exact_outcome(&draw).map(|o| o.estimate),
                            (take == bag).then_some(value)
                        );
                }
                assert_eq!(classes.limits[0], classes.limits[1]);
                assert_eq!(
                    classes.limits[0] * orders as f64,
                    exact * racks.total() * classes.orders
                );
                assert_eq!(difference(racks.total(), Some(&classes), Some(&classes)), [0., 0.]);
            }
        }

        // Weighed racks: the classes of any split add up to the racks'
        // weight, exactly, and price a value that depends on the rack.
        let mut v = View { board: [0; 225], rack: [0; 27], unseen: stock, opponent_rack_size: 0, scores: [0; 2], scoreless: 0, last: None };
        for bag in 2..=6 {
            v.opponent_rack_size = tiles.len() - bag;
            let racks = RackWeights::given(&v, |r| 0.2 + f64::from(r[26]) * 1.3 + f64::from(r[0]));
            let mut pool = Pool::new(&v, &racks, 1, 5, false, None);
            if bag <= 4 {
                assert!(pool.order.len() >= 4000 && pool.open == pool.deals.len());
                let orders: usize = (1..=bag).product();
                assert_eq!(pool.whole, racks.total() * orders as f64);
                let mean: f64 = pool.order.iter().map(|&i| f64::from(pool.deals[i].held[26])).sum::<f64>() / pool.order.len() as f64;
                let exact: f64 = racks.racks().iter().map(|(r, w)| w * f64::from(r[26])).sum::<f64>() / racks.total();
                assert!((mean - exact).abs() < 0.02, "bag {bag}: {mean} {exact}");
            } else {
                // Sampled deals follow the weights too, and fill the stock.
                let ids = pool.batch(20_000);
                let mut blanks = 0.;
                for i in ids {
                    let d = &pool.deals[i];
                    let mut full = d.held;
                    d.draw.iter().for_each(|&t| full[usize::from(t)] += 1);
                    assert_eq!((full, d.draw.len()), (stock, bag));
                    blanks += f64::from(d.held[26]) / 20_000.;
                }
                let exact: f64 = racks.racks().iter().map(|(r, w)| w * f64::from(r[26])).sum::<f64>() / racks.total();
                assert!((blanks - exact).abs() < 0.02, "bag {bag}: {blanks} {exact}");
            }
            for take in 0..=bag {
                let mut classes = DrawClasses::new(&racks, bag, take);
                let mut exact = 0.;
                for id in 0..(0..bag).map(|i| tiles.len() - i).product::<usize>() {
                    let (held, draw) = decode(id, &tiles, bag);
                    let value = f64::from(held[26].min(2)) / 2.;
                    exact += value * racks.ratio(&held);
                    classes.observe(stock, &draw, [value; 2]);
                }
                let orders: usize = (1..=bag).product();
                assert_eq!(classes.limits[0], classes.limits[1]);
                assert_eq!(classes.limits[0] * orders as f64, exact * classes.orders);
                assert_eq!(difference(racks.total(), Some(&classes), Some(&classes)), [0., 0.]);
            }
        }

        // Merged case: known_rack_conditions_the_entire_peg_population
        {
                let mut unseen = [0; 27];
                unseen[..3].copy_from_slice(&[3, 2, 4]);
                let mut held = unseen;
                held[0] -= 1;
                held[2] -= 1;
                let v = View {
                    board: [0; 225],
                    rack: [0; 27],
                    unseen,
                    opponent_rack_size: 7,
                    scores: [0; 2],
                    scoreless: 0,
                    last: None,
                };
                for (unordered, n) in [(false, 2), (true, 1)] {
                    let pool = Pool::new(&v, &RackWeights::uniform(&v), 2, 71, unordered, Some(held));
                    assert_eq!(pool.size, Some(n));
                    assert_eq!(pool.deals.len(), n);
                    for d in pool.deals {
                        assert_eq!(d.held, held);
                        let mut full = held;
                        for tile in d.draw {
                            full[usize::from(tile)] += 1;
                        }
                        assert_eq!(full, unseen);
                    }
                }
        }

        // Merged case: ordered_and_direct_batches_credit_every_physical_copy_once
        {
                let mut v = View {
                    board: [0; 225],
                    rack: [0; 27],
                    unseen: [0; 27],
                    last: None,
                    opponent_rack_size: 3,
                    scoreless: 0,
                    scores: [0, 0],
                };
                v.unseen[0] = 2;
                v.unseen[1] = 2;
                v.unseen[26] = 1;
                for (unordered, n) in [(true, 10), (false, 20)] {
                    let mut pool = Pool::new(&v, &RackWeights::uniform(&v), 2, 42, unordered, None);
                    assert_eq!(pool.size, Some(n));
                    let mut visits = vec![0; pool.deals.len()];
                    while !pool.order.is_empty() {
                        for id in pool.batch(3) {
                            visits[id] += 1;
                        }
                    }
                    for (times, d) in visits.into_iter().zip(pool.deals) {
                        assert_eq!((times, times as f64), (d.copies, d.mass));
                        assert_eq!(times, draw_mass(v.unseen, &d.draw, unordered));
                    }
                }
        }

    }

}
