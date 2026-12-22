//! Registered teacher identity and physical game ledger for baseline-only reply search.
use super::*;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Teacher {
    producer_sha256: String,
    #[serde(default, skip_serializing_if="Option::is_none")]
    entry_producer_sha256: Option<String>,
    pub(super) reply_k: usize,
    pub(super) depth_schedule: Option<crab_core::player::cutoff::greedy::reply::DepthSchedule>,
    pub(super) depths: Option<[u8; 3]>,
    pub(super) held_out_depths: Option<[u8; 3]>,
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub(super) low_greedy_six: Option<bool>,
    reply_later_k: Option<usize>,
    pub(super) reply_field: Option<String>,
    pub(super) reply_plies: String,
    pub(super) net_evaluation_budget: u64,
    common_worlds: u64,
}

impl Teacher {
    pub(super) fn later_width(&self) -> usize {
        self.reply_later_k.unwrap_or(self.reply_k)
    }

    pub fn validate(&self, m: &Value, target: Target) -> Result<()> {
        ensure!(
            target == Target::Searched,
            "searching-teacher games support the searched baseline only"
        );
        let search = crab_core::player::cutoff::greedy::reply::ReplySearch::new(
            self.reply_k,
            &self.reply_plies,
        )
        .map_err(anyhow::Error::msg)?;
        let field = self.reply_field.as_deref().unwrap_or("static");
        search.with_field(field).map_err(anyhow::Error::msg)?;
        let stamps = ["reply_field", "selection_reply_field", "held_out_reply_field"];
        if field != "static" || stamps.iter().any(|key| m.get(*key).is_some()) {
            ensure!(stamps.iter().all(|key| m[*key] == field), "teacher reply field mismatch");
        }
        if self.later_width() != self.reply_k {
            search
                .with_later_k(Some(self.later_width()))
                .map_err(anyhow::Error::msg)?;
        }
        ensure!(self.reply_k > 1 && self.common_worlds >= 2 && self.net_evaluation_budget > 0);
        ensure!(m.get("low_greedy_six") == self.low_greedy_six.map(Value::Bool).as_ref()
            && self.low_greedy_six.is_none_or(|on| on && self.depths.is_some_and(|d| d[0] == 6)),
            "low-bag selection differs from the cohort registration");
        ensure!(
            self.producer_sha256.len() == 64
                && self.producer_sha256.bytes().all(|c| c.is_ascii_hexdigit()),
            "invalid producer SHA-256"
        );
        ensure!(
            m["schema"] == "searched-reply-value-v1"
                && m["binary"] == if m.get("entry").is_some() {self.entry_producer_sha256.as_deref().unwrap_or(&self.producer_sha256)} else {self.producer_sha256.as_str()}
                && m["reply_view"] == "public-mover"
                && m["cutoff_view"] == "joint-physical-world"
                && m["budget_unit"] == "net-evaluations"
                && m["net_evaluation_budget"] == self.net_evaluation_budget
                && m["teacher_leaves"] == self.net_evaluation_budget
                && m["common_worlds"] == self.common_worlds
                && m["reply_k"] == self.reply_k
                && m["selection_reply_k"] == self.reply_k
                && m["held_out_reply_k"] == self.reply_k
                && m["reply_plies"] == self.reply_plies,
            "reply teacher or executor differs from registered recipe"
        );
        for (first, later) in [
            ("reply_k", "reply_later_k"),
            ("selection_reply_k", "selection_reply_later_k"),
            ("held_out_reply_k", "held_out_reply_later_k"),
        ] {
            ensure!(
                m.get(later).unwrap_or(&m[first]) == self.later_width(),
                "mismatched {later}"
            );
        }
        for key in ["selection_reply_plies", "held_out_reply_plies"] {
            ensure!(m[key] == self.reply_plies, "mismatched {key}");
        }
        ensure!(
            m["include_static_best"] == false
                && m["late_contrast"] == "none"
                && m["allocator"] == "successive-halving"
                && m["finalists"] == 4
                && m["empty_leaf"] == true
                && if m["rung"] == 4 {
                    m["late_stage_worlds"] == crab_core::player::cutoff::greedy::reply::LATE_STAGE_WORLDS && m["late_screen_worlds"] == crab_core::player::cutoff::greedy::reply::LATE_SCREEN_WORLDS && m["late_screen_finalists"] == 4 && m["late_early_node_cap"] == 64 && m["late_policy"] == "searched-to-empty" && m["late_empty_node_cap"] == crab_core::player::cutoff::greedy::reply::LATE_EMPTY_NODES
                } else { m["late_policy"] == "fixed-pruned-1024" },
            "unexpected finalist or late-game settings"
        );
        Ok(())
    }
}

/// Check action order, signs and proof metadata without inventing contrast or greedy labels.
pub fn ledger(turns: &[chain::Turn], budget: u64, min_bag: u8) -> Result<()> {
    ensure!(!turns.is_empty(), "empty physical ledger");
    for (i, t) in turns.iter().enumerate() {
        ensure!(
            usize::from(t.ply) == i && t.seat <= 1 && (i == 0 || turns[i - 1].seat != t.seat),
            "missing or wrongly oriented physical ply {i}"
        );
        ensure!(
            t.chosen_minus_static.is_none()
                && t.chosen_minus_static_se.is_none()
                && t.greedy_spread.is_none()
                && t.greedy_mp.is_none(),
            "unexpected chain labels at ply {i}"
        );
        if t.bag >= min_bag && t.action.is_some() {
            let select = t.selection_world_seed.context("missing selection seed")?;
            ensure!(
                t.pricing_world_seed.is_some_and(|s| s != select)
                    && t.public_pricing_world_seed.is_some_and(|s| s != select),
                "pricing reused selection worlds at ply {i}"
            );
            ensure!(
                t.selection_evaluations.is_some_and(|n| n <= budget),
                "selection exceeded evaluation budget at ply {i}"
            );
        }
        if i + 1 < turns.len() {
            ensure!(
                t.action.is_some()
                    && t.terminal_spread.is_none()
                    && t.exact_spread.is_none()
                    && t.exact_mp.is_none()
                    && t.proof_seat.is_none()
                    && t.proof_ply.is_none(),
                "invalid played turn at {i}"
            );
        } else {
            ensure!(t.action.is_none(), "missing final settlement or proof");
            match (t.terminal_spread, t.exact_spread) {
                (Some(_), None) => {
                    ensure!(t.proof_ply.is_none() && t.proof_seat.is_none() && t.exact_mp.is_none())
                }
                (None, Some(exact)) => ensure!(
                    t.bag == 0
                        && t.proof_ply == Some(t.ply)
                        && t.proof_seat == Some(t.seat)
                        && t.exact_mp == Some(f64::from(match_points(exact))),
                    "inconsistent exact proof on ply {i}"
                ),
                _ => anyhow::bail!("ambiguous or missing settlement on ply {i}"),
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires local NWL23 input recipe"]
    fn read_training_and_heldout_searching_teacher_frames() {
        let recipe = std::env::var("CRAB_SEARCHING_TEACHER_TEST_RECIPE").unwrap();
        let r: Recipe = serde_json::from_slice(&fs::read(recipe).unwrap()).unwrap();
        assert!(r.teacher.is_some());
        let admissions = r.admissions().unwrap();
        let expected = admissions[0].rung.as_ref().unwrap();
        let dir = fs::read_dir(&r.raw)
            .unwrap()
            .filter_map(|e| e.ok()).map(|e| e.path()).find(|dir| dir.join("searched.jsonl").is_file()).unwrap();
        let file = fs::File::open(dir.join("searched.jsonl")).unwrap();
        let first = BufReader::new(file).lines().next().unwrap().unwrap();
        let mut row: Record = serde_json::from_str(&first).unwrap();
        window::validate_row(&row, expected).unwrap();
        row.rung = None;
        assert!(window::validate_row(&row, expected).is_err());
        row.rung = Some(expected.rung);
        row.depths = Some([9, 9, 9]);
        assert!(window::validate_row(&row, expected).is_err());
        row.depths = Some(expected.depths);
        row.reply_plies = None;
        assert!(window::validate_row(&row, expected).is_err());
        let k = Kwg::from_bytes(&fs::read(&r.kwg).unwrap()).unwrap();
        let l = Klv::from_bytes(&fs::read(&r.klv).unwrap()).unwrap();
        let (train, dev, _, _, cohorts) = load(&r, &k, &l, false).unwrap();
        let dev_seeds = dev.iter().map(|g| g.seed).collect::<BTreeSet<_>>();
        let train_seeds = train.iter().map(|g| g.seed).collect::<BTreeSet<_>>();
        assert!(train_seeds.is_disjoint(&dev_seeds));
        assert!(dev_seeds.iter().all(|seed| gen0::split(*seed) == 1));
        assert!(train_seeds.iter().all(|seed| gen0::split(*seed) == 0));
        assert!(
            dev_seeds.len() <=
            cohorts
                .iter()
                .map(|c| c["dev"]["games"].as_u64().unwrap() as usize)
                .sum::<usize>()
        );
        for a in &admissions {
            for entry in fs::read_dir(a.raw).unwrap() {
                let name = entry.unwrap().file_name();
                let Some(seed) = name
                    .to_str()
                    .and_then(|s| s.strip_prefix("game-"))
                    .and_then(|s| s.parse::<u64>().ok())
                else {
                    continue;
                };
                let path = a.raw.join(format!("game-{seed}")).join("manifest.json");
                let manifest: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
                let seed = manifest["entry"]["source_seed"].as_u64().unwrap_or(seed);
                let historical = r.replay_window.as_ref().is_some_and(|w|w.is_historical(a.wave));
                assert_eq!(dev_seeds.contains(&seed), !historical && gen0::split(seed) == 1);
                if historical {
                    assert!(train.iter().filter(|root| root.seed == seed)
                        .all(|root| window::compatible(a.rung.unwrap(), *expected, root.bag)
                            && root.arms.iter().all(|arm| arm.exact.is_none())));
                }
                assert_eq!(
                    train_seeds.contains(&seed),
                    a.include_train && gen0::split(seed) == 0
                );
            }
        }
        println!(
            "{} training games, {} cumulative held-out games",
            train_seeds.len(),
            dev_seeds.len()
        );
        for roots in [&train, &dev] {
            assert!(roots.iter().flat_map(|g| &g.arms).any(|a| a.worlds > 0));
            assert!(
                roots
                    .iter()
                    .flat_map(|g| &g.arms)
                    .all(|a| a.chain == [0.; chain::N])
            );
        }
        let proofs: Vec<_> = train
            .iter()
            .chain(&dev)
            .flat_map(|g| &g.arms)
            .filter(|a| a.exact.is_some())
            .collect();
        assert!(!proofs.is_empty());
        for a in proofs {
            let exact = a.exact.unwrap();
            let y = label(a, 0.10, None);
            assert_eq!(y.searched, Some((match_points(exact), 1.)));
            assert_eq!(y.pmf, ReturnLabel::settled(exact).pmf);
        }
        println!(
            "verified train and held-out roots {} / {}, cohorts {}",
            train.len(),
            dev.len(),
            cohorts.len()
        );
    }
}
