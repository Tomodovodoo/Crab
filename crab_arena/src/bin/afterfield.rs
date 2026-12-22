//! Common-deal training field on authenticated policy-eligible NWL23 roots.
use anyhow::{Context, Result, ensure};
use crab_arena::{
    factual, root_field,
    searched_root::{self, Group, root_input},
};
use crab_core::{
    klv::Klv,
    movegen::{Action, Kwg, generate},
    player::{Candidate, searched_settlement::Deals},
};
use crab_inference::{afterboard, lane::Observation};
use rand::{RngCore, SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use serde_json::json;
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};

const FIELD: usize = 16;
const DRAWS: usize = 32;

#[path = "shared/gpu_samples.rs"]
mod gpu_samples;
use crab_core::player::match_expectation;
use crab_inference::lane::{Model, OUTPUT};
use gpu_samples::{Sampler, unix_ms};
use std::{
    collections::{BTreeMap, HashSet},
    time::Instant,
};

#[path = "afterfield/confirm.rs"]
mod confirm;
#[path = "afterfield/depth.rs"]
mod depth;
#[path = "afterfield/dense_menu.rs"]
mod dense_menu;
#[path = "afterfield/fit.rs"]
mod fit;
#[path = "afterfield/public_backup.rs"]
mod public_backup;
#[path = "afterfield/fresh.rs"]
mod fresh;
#[path = "afterfield/generation.rs"]
mod generation;
#[path = "afterfield/grades.rs"]
mod grades;
#[path = "afterfield/guard.rs"]
mod guard;
#[path = "afterfield/inspect.rs"]
mod inspect;
#[path = "afterfield/objective_geometry.rs"]
mod objective_geometry;
#[path = "afterfield/pairs.rs"]
mod pairs;
#[path = "afterfield/physical.rs"]
mod physical;
#[path = "afterfield/physical_lines.rs"]
mod physical_lines;
#[path = "afterfield/physical_replay.rs"]
mod physical_replay;
#[path = "afterfield/physical_lowbag.rs"]
mod physical_lowbag;
#[path = "afterfield/reconstruct.rs"]
mod reconstruct;
#[path = "afterfield/physical_dense.rs"]
mod physical_dense;
#[path = "afterfield/physical_witness.rs"]
mod physical_witness;
#[path = "afterfield/physical_provenance.rs"]
mod physical_provenance;
#[cfg(feature="joint-data")]
#[path = "afterfield/physical_fit.rs"]
mod physical_fit;
#[cfg(feature="joint-data")]
#[path = "afterfield/physical_contrast.rs"]
mod physical_contrast;
#[path = "afterfield/prefix_variance.rs"]
mod prefix_variance;
#[path = "afterfield/prepare.rs"]
mod prepare;
#[path = "afterfield/settled.rs"]
mod settled;
#[path = "afterfield/square.rs"]
mod square;
#[path = "afterfield/trajectories.rs"]
mod trajectories;
#[path = "afterfield/world_cohort.rs"]
mod world_cohort;

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [cmd,k,l,one,four,roster,out] if cmd=="physical-lines-live-price" =>
            physical_replay::run(k.as_ref(),l.as_ref(),one.as_ref(),four.as_ref(),roster.as_ref(),out.as_ref()),
        [cmd,k,l,catalog,sha,first,out] if cmd=="physical-lines-lowbag" =>
            physical_lowbag::run(k.as_ref(),l.as_ref(),catalog.as_ref(),sha,first.parse()?,out.as_ref()),
        [cmd,k,l,bundle,source,out] if cmd=="physical-lines-witness" =>
            physical_witness::run(k.as_ref(),l.as_ref(),bundle.as_ref(),source.as_ref(),out.as_ref()),
        #[cfg(feature="joint-data")]
        [cmd,l,dev,weights,out] if cmd=="physical-lines-refill-price" =>
            physical_contrast::refill_price(l.as_ref(),dev.as_ref(),weights.as_ref(),out.as_ref()),
        #[cfg(feature="joint-data")]
        [cmd,l,dev,weights,out] if cmd=="physical-lines-refill-average" =>
            physical_contrast::refill_average(l.as_ref(),dev.as_ref(),weights.as_ref(),out.as_ref()),
        #[cfg(feature="joint-data")]
        [cmd,l,dev,weights,out] if cmd=="physical-lines-contrast" =>
            physical_contrast::run(l.as_ref(),dev.as_ref(),weights.as_ref(),out.as_ref()),
        [cmd,k,l,old,catalog,sha,first,out] if cmd=="physical-lines-provenance" =>
            physical_provenance::run(k.as_ref(),l.as_ref(),old.as_ref(),catalog.as_ref(),sha,first.parse()?,out.as_ref()),
        [cmd,k,l,plan,out,n] if cmd=="physical-lines-dense" =>
            physical_dense::export(k.as_ref(),l.as_ref(),plan.as_ref(),out.as_ref(),n.parse()?),
        #[cfg(feature="joint-data")]
        [cmd,src,out] if cmd=="physical-axial-zero" =>
            physical_fit::axial::zero(src.as_ref(),out.as_ref()),
        #[cfg(feature="joint-data")]
        [cmd,src,out] if cmd=="physical-axial-parity" =>
            physical_fit::axial::parity(src.as_ref(),out.as_ref()),
        #[cfg(feature="joint-data")]
        [cmd,src,roster,weights,out] if cmd=="physical-axial-forecast" =>
            physical_fit::axial::forecast(src.as_ref(),roster.as_ref(),weights.as_ref(),out.as_ref()),
        #[cfg(feature="joint-data")]
        [cmd,train,dev,out,roots,epochs] if cmd=="physical-axial-fit" =>
            physical_fit::axial::fit(train.as_ref(),dev.as_ref(),out.as_ref(),roots.parse()?,epochs.parse()?),
        #[cfg(feature="joint-data")]
        [cmd,train,dev,out,batch,epochs,cap] if cmd=="physical-lines-fit" =>
            physical_fit::fit(train.as_ref(),dev.as_ref(),out.as_ref(),batch.parse()?,epochs.parse()?,cap.parse()?),
        #[cfg(feature="joint-data")]
        [cmd,out] if cmd=="physical-lines-residual-zero" =>
            crab_inference::lane::PhysicalLines::new_residual(780931).and_then(|m|m.save(out.as_ref(),None)).map_err(anyhow::Error::msg),
        #[cfg(feature="joint-data")]
        [cmd,train,dev,out] if cmd=="physical-lines-residual-fit" =>
            physical_fit::residual_fit(train.as_ref(),dev.as_ref(),out.as_ref()),
        #[cfg(feature="joint-data")]
        [cmd,train,dev,out,weight] if cmd=="physical-lines-field-fit" =>
            physical_fit::field_fit(train.as_ref(),dev.as_ref(),out.as_ref(),weight.parse()?),
        #[cfg(feature="joint-data")]
        [cmd,src,out] if cmd=="physical-lines-residual-parity" =>
            physical_fit::field_parity(src.as_ref(),out.as_ref(),true),
        #[cfg(feature="joint-data")]
        [cmd,src,out] if cmd=="physical-lines-field-parity" =>
            physical_fit::field_parity(src.as_ref(),out.as_ref(),false),
        #[cfg(feature="joint-data")]
        [cmd,src,out] if cmd=="physical-lines-parity" =>
            physical_fit::parity(src.as_ref(),out.as_ref()),
        [cmd,k,l,src,out,n,workers] if cmd=="physical-lines-export" =>
            physical_lines::export(k.as_ref(),l.as_ref(),src.as_ref(),out.as_ref(),n.parse()?,workers.parse()?),
        [cmd,k,l,plan,out] if cmd=="square-prefix-variance" =>
            prefix_variance::run(k.as_ref(),l.as_ref(),plan.as_ref(),out.as_ref()),
        [cmd,k,l,plan,model,out] if cmd=="square-dense-menu-eval" =>
            dense_menu::run(k.as_ref(),l.as_ref(),plan.as_ref(),model.as_ref(),out.as_ref()),
        [cmd,k,l,base,index,parent,lineage,stride,out] if cmd=="square-dense-gradient-history" =>
            square::stream::dense_history::run(k.as_ref(),l.as_ref(),base.as_ref(),index.as_ref(),
                parent.as_ref(),lineage.as_ref(),stride.parse()?,out.as_ref()),
        [cmd,parent,ema,first,out] if cmd=="square-stream-fork-dense" =>
            square::stream::fork::from_ema(parent.as_ref(),ema,first.parse()?,out.as_ref()),
        [cmd,k,l,reg,picks,settled,out] if cmd=="square-reply-access" =>
            fresh::reply_access::run(k.as_ref(),l.as_ref(),reg.as_ref(),picks.as_ref(),settled.as_ref(),out.as_ref()),
        [cmd,k,l,plan,out] if cmd=="square-frequency-study" =>
            square::stream::frequency::run(k.as_ref(),l.as_ref(),plan.as_ref(),out.as_ref()),
        [cmd,k,l,reg,arms,picks,out] if cmd=="square-balanced-forecasts" =>
            fresh::balanced::forecasts(k.as_ref(),l.as_ref(),reg.as_ref(),arms.as_ref(),picks.as_ref(),out.as_ref()),
        [cmd,fields,terminal,outcomes,arm,out] if cmd=="square-study-gradients" =>
            confirm::study_gradients(fields.as_ref(),terminal.as_ref(),outcomes.as_ref(),arm.as_ref(),out.as_ref()),
        [cmd,k,l,catalog,base,index,initial,out,window,first,limit] if cmd=="square-stream-dense" =>
            square::stream::train(catalog.as_ref(),base.as_ref(),index.as_ref(),initial.as_ref(),
                out.as_ref(),window.parse()?,i32::MAX,"d6",false,Some((k.as_ref(),l.as_ref())),
                Some((first.parse()?,limit.parse()?,None))),
        [cmd,k,l,catalog,base,index,initial,out,window,first,limit,origin] if cmd=="square-stream-dense-restart" =>
            square::stream::train(catalog.as_ref(),base.as_ref(),index.as_ref(),initial.as_ref(),
                out.as_ref(),window.parse()?,i32::MAX,"d6",false,Some((k.as_ref(),l.as_ref())),
                Some((first.parse()?,limit.parse()?,Some(origin.parse()?)))),
        [cmd,games,out] if cmd=="square-freeze-balanced" => fresh::balanced::freeze(games.as_ref(),out.as_ref()),
        [cmd,k,l,reg,src,out] if matches!(cmd.as_str(),"square-balanced-picks"|"square-balanced-grades") =>
            fresh::balanced::run(k.as_ref(),l.as_ref(),reg.as_ref(),src.as_ref(),out.as_ref(),cmd=="square-balanced-grades",None),
        [cmd,k,l,reg,arms,native,out] if cmd=="square-ablate-guard" =>
            fresh::balanced::run(k.as_ref(),l.as_ref(),reg.as_ref(),arms.as_ref(),out.as_ref(),false,Some(native.as_ref())),
        [cmd,k,l,reg,model,picks,out] if cmd=="square-fresh-admission" => {
            fresh::admission::run(k.as_ref(),l.as_ref(),reg.as_ref(),model.as_ref(),picks.as_ref(),out.as_ref())
        }
        [cmd,k,l,catalog,base,index,lineage,out] if cmd == "square-stream-gradients" => {
            square::stream::geometry::run(k.as_ref(),l.as_ref(),catalog.as_ref(),base.as_ref(),
                                          index.as_ref(),lineage.as_ref(),out.as_ref())
        }
        [cmd, fields, terminal, teacher, model, out] if cmd == "square-gradient-products" => {
            objective_geometry::run(fields.as_ref(), terminal.as_ref(), teacher.as_ref(), model.as_ref(), out.as_ref())
        }
        [cmd, catalog, base, excluded, window, arm] if cmd == "square-stream-inspect" => {
            square::stream::inspect(
                catalog.as_ref(),
                base.as_ref(),
                excluded.as_ref(),
                window.parse()?,
                arm,
            )
        }
        [cmd, base, out] if cmd == "square-stream-index" => {
            square::stream::index(base.as_ref(), None, out.as_ref())
        }
        [cmd, base, searched, out] if cmd == "square-stream-index" => {
            square::stream::index(base.as_ref(), Some(searched.as_ref()), out.as_ref())
        }
        [
            cmd,
            catalog,
            base,
            excluded,
            initial,
            out,
            window,
            updates,
            arm,
            mode,
        ] if cmd == "square-stream" && matches!(mode.as_str(), "once" | "follow") => {
            square::stream::train(
                catalog.as_ref(),
                base.as_ref(),
                excluded.as_ref(),
                initial.as_ref(),
                out.as_ref(),
                window.parse()?,
                updates.parse()?,
                arm,
                mode == "follow",
                None,
                None,
            )
        }
        [
            cmd,
            k,
            l,
            catalog,
            base,
            excluded,
            initial,
            out,
            window,
            updates,
            arm,
            mode,
        ] if cmd == "square-stream-joint" && matches!(mode.as_str(), "once" | "follow") => {
            square::stream::train(
                catalog.as_ref(),
                base.as_ref(),
                excluded.as_ref(),
                initial.as_ref(),
                out.as_ref(),
                window.parse()?,
                updates.parse()?,
                arm,
                mode == "follow",
                Some((k.as_ref(), l.as_ref())),
                None,
            )
        }
        [cmd, k, l, source, source_sha, cohort, cohort_sha, out]
            if cmd == "square-world-cohort" =>
        {
            world_cohort::materialize(
                k.as_ref(),
                l.as_ref(),
                source.as_ref(),
                source_sha,
                cohort.as_ref(),
                cohort_sha,
                out.as_ref(),
            )
        }
        [cmd, k, l, source, out] if cmd == "square-depth-tape" => {
            depth::materialize(k.as_ref(), l.as_ref(), source.as_ref(), out.as_ref())
        }
        [cmd, dir, weights, out] if cmd == "square-depth-score" => {
            depth::predict(dir.as_ref(), weights.as_ref(), out.as_ref())
        }
        [cmd, fields, weights, out] if cmd == "square-block-profile" => {
            let roots = fit::load(fields.as_ref(), "dev")?;
            let rows = roots
                .iter()
                .flat_map(|r| r.rows.iter().map(|a| a.obs.clone()))
                .take(128)
                .collect::<Vec<_>>();
            ensure!(rows.len() == 128);
            let mut results = vec![];
            for wave in [64, 128] {
                let mut scorer = crab_inference::lane::SearchedScorer::load_afterfield_wave(
                    weights.as_ref(),
                    wave,
                )
                .map_err(anyhow::Error::msg)?;
                let times = scorer
                    .profile_feed_forward(&rows[..wave], 24)
                    .map_err(anyhow::Error::msg)?;
                let sums = times
                    .iter()
                    .fold([0.; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
                results.push(json!({"wave":wave, "captured_ms":sums[0]/24., "timestamped_ms":sums[1]/24.,
                    "ffn_ms":sums[2]/24., "ffn_fraction_of_timestamped":sums[2]/sums[1], "device_ms_by_repetition":times}));
            }
            fs::write(
                out,
                serde_json::to_vec_pretty(
                    &json!({"checkpoint":factual::digest(weights.as_ref())?,
                "interval":"second RMS through gated MLP and residual add; device compute only", "waves":results}),
                )?,
            )?;
            Ok(())
        }
        [cmd, k, l, source, out, tail @ ..] if cmd.starts_with("square-guard-") => guard::run(
            cmd,
            k.as_ref(),
            l.as_ref(),
            source.as_ref(),
            out.as_ref(),
            tail,
        ),
        [cmd, k, l, searched, fields, terminal, split, out]
            if matches!(cmd.as_str(), "square-rack-tape" | "square-rack-pilot-tape") =>
        {
            physical::materialize(
                k.as_ref(),
                l.as_ref(),
                searched.as_ref(),
                fields.as_ref(),
                terminal.as_ref(),
                split,
                out.as_ref(),
                cmd == "square-rack-pilot-tape",
            )
        }
        [cmd, graph, leaves, plan, output] if cmd == "square-stream-generate" => generation::run(
            graph.as_ref(),
            leaves.as_ref(),
            plan.as_ref(),
            output.as_ref(),
        ),
        [
            cmd,
            kwg,
            klv,
            source,
            fields,
            teacher,
            model,
            out,
            work @ ..,
        ] if cmd == "square-menu-search" && work.len() <= 1 => confirm::search_menus(
            kwg.as_ref(),
            klv.as_ref(),
            source.as_ref(),
            fields.as_ref(),
            teacher.as_ref(),
            model,
            out.as_ref(),
            work.first().map(|n| n.parse()).transpose()?.unwrap_or(64),
        ),
        [cmd, k, l, model, plan, out]
            if matches!(
                cmd.as_str(),
                "registered-cutoff-picks" | "registered-cutoff-grades"
            ) =>
        {
            fresh::registered(
                cmd,
                k.as_ref(),
                l.as_ref(),
                model.as_ref(),
                plan.as_ref(),
                out.as_ref(),
            )
        }
        [cmd, k, l, games, production, out, count] if cmd == "square-static-dev" => {
            settled::static_dev(
                k.as_ref(),
                l.as_ref(),
                games.as_ref(),
                production.as_ref(),
                out.as_ref(),
                count.parse()?,
            )
        }
        [cmd, searched, statics, weights, out] if cmd == "square-domain-eval" => {
            square::domain_eval(searched.as_ref(), statics.as_ref(), weights, out.as_ref())
        }
        [cmd, k, l, out, first, count, worlds, workers] if cmd == "square-d6-games" => {
            trajectories::generate(
                k.as_ref(),
                l.as_ref(),
                out.as_ref(),
                first.parse()?,
                count.parse()?,
                worlds.parse()?,
                workers.parse()?,
            )
        }
        [cmd, dev, model, limit, out] if cmd == "value-orientation" => {
            public_backup::orientation(dev.as_ref(), model, limit.parse()?, out.as_ref())
        }
        [cmd, args @ ..] if cmd == "value-native" => {
            public_backup::native(args)
        }
        [cmd, base, confirmed, weights, out, epochs] if cmd == "square-confirm-fit" => {
            confirm::fit(
                base.as_ref(),
                confirmed.as_ref(),
                weights.as_ref(),
                out.as_ref(),
                epochs.parse()?,
                None,
                false,
                false,
                None,
                None,
            )
        }
        [cmd, fields, terminal, initial, outcomes, out, weight, aux] if cmd == "square-gap-weight-study" => {
            confirm::fit(fields.as_ref(), terminal.as_ref(), initial.as_ref(), out.as_ref(), 2,
                         Some(outcomes.as_ref()), true, false, None, Some((weight.parse()?,aux.parse()?)))
        }
        [cmd, base, confirmed, weights, outcomes, out, epochs]
            if matches!(
                cmd.as_str(),
                "square-confirm-fit" | "square-confirm-pilot" | "square-confirm-control"
            ) =>
        {
            confirm::fit(
                base.as_ref(),
                confirmed.as_ref(),
                weights.as_ref(),
                out.as_ref(),
                epochs.parse()?,
                Some(outcomes.as_ref()),
                cmd != "square-confirm-fit",
                cmd == "square-confirm-control",
                None,
                None,
            )
        }
        [cmd, fields, terminal, racks, initial, outcomes, out, epochs]
            if matches!(
                cmd.as_str(),
                "square-rack-fit" | "square-rack-pilot" | "square-rack-blind-pilot"
            ) =>
        {
            confirm::fit(
                fields.as_ref(),
                terminal.as_ref(),
                initial.as_ref(),
                out.as_ref(),
                epochs.parse()?,
                Some(outcomes.as_ref()),
                cmd != "square-rack-fit",
                false,
                Some((racks.as_ref(), cmd != "square-rack-blind-pilot")),
                None,
            )
        }
        [cmd, fields, terminal, racks, weights, mode, out] if cmd == "square-rack-grade" => {
            use std::io::Write;
            ensure!(matches!(mode.as_str(), "known" | "blind"));
            let terminal = Path::new(terminal);
            let dev = confirm::target_manifest(terminal, "dev", false)?;
            let rows = confirm::targets(fields.as_ref(), terminal, "dev", &dev)?;
            let tape =
                physical::Tape::load(&Path::new(racks).join("dev"), &terminal.join("dev"), &dev)?;
            let model = Model::load_afterfield(weights.as_ref()).map_err(anyhow::Error::msg)?;
            let mut result = BufWriter::new(fs::File::create_new(out)?);
            println!(
                "{}",
                physical::evaluate(
                    &model,
                    &rows,
                    &tape,
                    mode == "known",
                    tape.worlds,
                    Some(&mut result)
                )?
            );
            result.flush()?;
            Ok(())
        }
        [cmd, fields, terminal, racks] if cmd == "square-rack-audit" => {
            let terminal = Path::new(terminal);
            let dev = confirm::target_manifest(terminal, "dev", false)?;
            let rows = confirm::targets(fields.as_ref(), terminal, "dev", &dev)?;
            let tape =
                physical::Tape::load(&Path::new(racks).join("dev"), &terminal.join("dev"), &dev)?;
            let input = tape.observation(&rows[0][0].obs, 0, 0, 0)?;
            let mut net = Model::square_field(32, 2, 94).map_err(anyhow::Error::msg)?;
            net.audit(&[input]).map_err(anyhow::Error::msg)
        }
        [cmd, k, l, source, base, teacher, out, roots] if cmd == "confirmed-fields" => {
            confirm::run(
                k.as_ref(),
                l.as_ref(),
                source.as_ref(),
                base.as_ref(),
                teacher.as_ref(),
                out.as_ref(),
                roots.parse()?,
            )
        }
        [cmd, k, l, records, games, out] if cmd == "square-corpus" => settled::build(
            k.as_ref(),
            l.as_ref(),
            records.as_ref(),
            Some(games.as_ref()),
            out.as_ref(),
        ),
        [cmd, k, l, records, out] if cmd == "square-profile-corpus" => {
            settled::build(k.as_ref(), l.as_ref(), records.as_ref(), None, out.as_ref())
        }
        [cmd, base, teachers, records, pairs, initial, out, epochs] if cmd == "square-continue" => {
            square::train(
                base.as_ref(),
                teachers.as_ref(),
                records.as_ref(),
                Some(pairs.as_ref()),
                Some(initial.as_ref()),
                out.as_ref(),
                epochs.parse()?,
                false,
            )
        }
        [cmd, base, teachers, records, pairs, out, epochs] if cmd == "square-fit" => square::train(
            base.as_ref(),
            teachers.as_ref(),
            records.as_ref(),
            Some(pairs.as_ref()),
            None,
            out.as_ref(),
            epochs.parse()?,
            false,
        ),
        [cmd, base, teachers, records, out, epochs] if cmd == "square-profile" => square::train(
            base.as_ref(),
            teachers.as_ref(),
            records.as_ref(),
            None,
            None,
            out.as_ref(),
            epochs.parse()?,
            cmd == "square-profile",
        ),
        [cmd, k, dir] if cmd == "square-audit" => square::audit(k.as_ref(), dir.as_ref()),
        [cmd, source, out, exclude @ ..] if cmd == "value-positions" => {
            public_backup::positions(source.as_ref(), out.as_ref(), exclude)
        }
        [cmd, args @ ..] if matches!(cmd.as_str(), "value-search" | "value-search-canonical" | "value-search-guarded" | "value-grade") => {
            public_backup::run(cmd, args)
        }
        [cmd, k, l, path, factual, earlier, out]
            if matches!(
                cmd.as_str(),
                "fresh-picks" | "fresh-cutoff-picks" | "fresh-grades"
            ) =>
        {
            fresh::run(
                cmd,
                k.as_ref(),
                l.as_ref(),
                path.as_ref(),
                factual.as_ref(),
                earlier.as_ref(),
                out.as_ref(),
            )
        }
        [cmd, k, l, source, out] if cmd == "prepare" => prepare::prepare(k, l, source, out),
        [cmd, source, out, epochs] if cmd == "fit" => {
            fit::fit(source.as_ref(), out.as_ref(), epochs.parse()?, None, false)
        }
        [cmd, source, teachers, out, epochs]
            if matches!(cmd.as_str(), "distill" | "distill-gaps") =>
        {
            fit::fit(
                source.as_ref(),
                out.as_ref(),
                epochs.parse()?,
                Some(teachers.as_ref()),
                cmd == "distill-gaps",
            )
        }
        [cmd, source, model, out] if cmd == "menu-predictions" => {
            fit::predictions(source.as_ref(), model.as_ref(), out.as_ref(), None)
        }
        [cmd, kwg, source, model, out] if cmd == "menu-mask-ablation" => fit::predictions(
            source.as_ref(),
            model.as_ref(),
            out.as_ref(),
            Some(kwg.as_ref()),
        ),
        [cmd, source] if cmd == "audit" => fit::audit(source.as_ref()),
        [cmd, k, l, picks, out] if cmd == "reply-grades" => {
            inspect::reply_grades(k.as_ref(), l.as_ref(), picks.as_ref(), out.as_ref())
        }
        [cmd, k, l, model, dir, out]
            if matches!(cmd.as_str(), "reply-picks" | "reply-full-picks") =>
        {
            inspect::reply_picks(k, l, model, dir, out, cmd == "reply-full-picks")
        }
        [cmd, k, l, model, dir, out]
            if matches!(
                cmd.as_str(),
                "rank" | "panel" | "panel-nested" | "panel-terminal" | "witness" | "witness-cutoff"
            ) =>
        {
            inspect::inspect(cmd, k, l, model, dir, out)
        }
        _ => anyhow::bail!(
            "afterfield commands\n\
             square-corpus KWG KLV FACTUAL GAMES OUTPUT\n\
             square-profile-corpus KWG KLV FACTUAL OUTPUT\n\
             square-fit FIELDS TEACHERS OUTCOMES PAIRS OUTPUT EPOCHS\n\
             square-profile FIELDS TEACHERS OUTCOMES OUTPUT EPOCHS\n\
             square-continue FIELDS TEACHERS OUTCOMES PAIRS INITIAL OUTPUT EPOCHS\n\
             square-stream-index OUTCOMES [SEARCHED_ROOT_RELEASE] OUTPUT\n\
             square-stream-inspect CATALOG OUTCOMES EXCLUSION_INDEX WINDOW_ROWS SOURCE\n\
             square-stream CATALOG OUTCOMES EXCLUSION_INDEX INITIAL OUTPUT WINDOW_ROWS MAX_UPDATES SOURCE once|follow\n\
             square-stream-joint KWG KLV CATALOG OUTCOMES EXCLUSION_INDEX INITIAL OUTPUT WINDOW_ROWS MAX_UPDATES SOURCE once|follow\n\
             square-world-cohort KWG KLV FROZEN_WORLD_CATALOG SHA256 PUBLIC_COHORT SHA256 OUTPUT\n\
             square-guard-native KWG KLV SEARCHED_DEV OUTPUT WORLDS\n\
             square-guard-admit KWG KLV SEARCHED_DEV OUTPUT ADMISSION_MODEL NATIVE64\n\
             square-guard-picks KWG KLV SEARCHED_DEV OUTPUT BUNDLE ADMITTED_FIELD\n\
             square-guard-grade KWG KLV SEARCHED_DEV OUTPUT NATIVE64 NATIVE1200 EARLIER LATER [CACHED_GRADE SHA256]\n\
             square-guard-calibrate KWG KLV SEARCHED_DEV OUTPUT EARLIER LATER\n\
             square-audit KWG DEV_FIELDS\n\
             confirmed-fields KWG KLV SEARCHED_SPLIT FIELDS TEACHERS OUTPUT ROOTS\n\
             square-confirm-fit / square-confirm-pilot / square-confirm-control FIELDS TERMINAL_TAPES INITIAL OUTCOMES OUTPUT EPOCHS\n\
             square-d6-games KWG KLV OUTPUT FIRST_SEED GAMES WORLDS WORKERS\n\
             square-static-dev KWG KLV STATIC_GAMES OUTCOMES OUTPUT ROOTS\n\
             square-domain-eval OUTCOMES STATIC_PANEL MODEL_OR_initial OUTPUT\n\
             square-menu-search KWG KLV SEARCHED_DEV DEV_FIELDS DEV_TEACHERS MODEL_OR_native OUTPUT [WORLDS]\n\
             menu-mask-ablation KWG DEV_FIELDS MODEL OUTPUT\n\
             registered-cutoff-picks / registered-cutoff-grades KWG KLV MODEL_OR_PICKS REGISTRATION OUTPUT\n\
             witness-cutoff KWG KLV BUNDLE WITNESSES OUTPUT\n\
             prepare KWG KLV SEARCHED_SPLIT OUTPUT | fit CORPUS OUTPUT EPOCHS | distill/distill-gaps CORPUS TEACHERS OUTPUT EPOCHS | audit DEV | menu-predictions DEV MODEL OUTPUT | witness/rank/panel/panel-nested/panel-terminal/reply-picks/reply-full-picks KWG KLV MODEL SOURCE OUTPUT | reply-grades KWG KLV PICKS OUTPUT | fresh-picks/fresh-cutoff-picks/fresh-grades KWG KLV MODEL_OR_PICKS FACTUAL PRIOR_DEV OUTPUT"
        ),
    }
}
