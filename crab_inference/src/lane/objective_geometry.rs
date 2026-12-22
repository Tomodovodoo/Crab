//! Shared-parameter gradient products, evaluated at frozen square-model weights.
use super::*;

impl Model {
    /// The factual batch, if present, is an ordinary update with played/proved labels.
    /// The sibling batch supplies its direction for the cosine. Omitting the
    /// factual batch measures the sibling update itself with its own reference.
    pub fn rolling_objective_products(
        &self,
        factual: Option<(&[Observation], &[[f32; 3]], &[[u8; 900]])>,
        siblings: &[Observation],
        targets: &[[f32; 43]],
        gaps: &[[f32; 6]],
        widths: &[u8],
        sibling_maps: Option<&[[u8; 900]]>,
        gap_weight: f32,
    ) -> Res<Vec<(&'static str, [f64; 5])>> {
        let d = &self.dev;
        let n = siblings.len();
        if self.kind != Architecture::SquareField
            || n == 0
            || n != widths.len() * 4
            || n != targets.len()
            || widths.len() != gaps.len()
            || widths.iter().any(|w| !(2..=4).contains(w))
            || sibling_maps.is_some_and(|m| m.len() != n)
            || !gap_weight.is_finite()
            || gap_weight < 0.
        {
            return Err("invalid searched gradient batch".into());
        }
        let labels = d.stream.clone_htod(targets.as_flattened()).map_err(err)?;
        let edges = d.stream.clone_htod(gaps.as_flattened()).map_err(err)?;
        let support = d.stream.clone_htod(widths).map_err(err)?;
        let events = sibling_maps
            .map(|m| d.stream.clone_htod(m.as_flattened()))
            .transpose()
            .map_err(err)?;
        let sibling = |terms: i32, spatial: bool, weight: f32| -> Res<Vec<Buf>> {
            let (y, tape) = self.forward(siblings, true, None)?;
            let mut dy = d.stream.alloc_zeros::<u16>(y.len()).map_err(err)?;
            launch!(
                d,
                "confirmed_field_gradient",
                threads(gaps.len()),
                &(n as i32),
                &terms,
                &weight,
                &self.spread_footprint_weight,
                &y,
                &labels,
                &edges,
                &support,
                &mut dy
            );
            self.backward_with_heat(tape, dy, true, if spatial { events.as_ref() } else { None })
        };
        let reference = sibling(12, false, if gap_weight == 0. { 1. } else { gap_weight })?;
        let measure = |gradient: &[Buf], total: &[Buf]| -> Res<[f64; 5]> {
            let [aa, ab, bb] = self.trunk_products(gradient, &reference)?;
            let [_, at, tt] = self.trunk_products(gradient, total)?;
            Ok([aa, ab, bb, at, tt])
        };
        let mut metrics = vec![];
        if let Some((rows, labels, maps)) = factual {
            if rows.is_empty() || rows.len() != labels.len() || rows.len() != maps.len() {
                return Err("invalid factual gradient batch".into());
            }
            let labels = d.stream.clone_htod(labels.as_flattened()).map_err(err)?;
            let maps = d.stream.clone_htod(maps.as_flattened()).map_err(err)?;
            let objective = |lo: i32, hi: i32, spatial: bool| -> Res<Vec<Buf>> {
                let (y, tape) = self.forward(rows, true, None)?;
                let mut dy = d.stream.alloc_zeros::<u16>(y.len()).map_err(err)?;
                if lo <= hi {
                    launch!(
                        d,
                        "settled_field_gradient",
                        threads(rows.len()),
                        &(rows.len() as i32),
                        &self.spread_footprint_weight,
                        &y,
                        &labels,
                        &mut dy
                    );
                    launch!(
                        d,
                        "keep_gradient_heads",
                        threads(y.len()),
                        &(y.len() as i32),
                        &lo,
                        &hi,
                        &mut dy
                    );
                }
                self.backward_with_heat(tape, dy, true, spatial.then_some(&maps))
            };
            let total = objective(0, 47, true)?;
            for (name, lo, hi, heat) in [
                ("direct_wdl", 3, 3, false),
                ("spread_bins", 8, 47, false),
                ("reply_footprints", 1, 0, true),
            ] {
                metrics.push((name, measure(&objective(lo, hi, heat)?, &total)?));
            }
        } else {
            let total = sibling(15, true, gap_weight)?;
            for (name, terms) in [("direct_wdl", 1), ("spread_bins", 2)] {
                metrics.push((name, measure(&sibling(terms, false, gap_weight)?, &total)?));
            }
            if events.is_some() {
                metrics.push((
                    "reply_footprints",
                    measure(&sibling(0, true, gap_weight)?, &total)?,
                ));
            }
            let mut gap = measure(&reference, &total)?;
            if gap_weight == 0. {
                gap[0] = 0.;
                gap[1] = 0.;
                gap[3] = 0.;
            }
            metrics.push(("terminal_sibling_gap", gap));
        }
        Ok(metrics)
    }

    fn trunk_products(&self, a: &[Buf], b: &[Buf]) -> Res<[f64; 3]> {
        // Stem, all seven tensors of each axial block, and each block's FiLM.
        // The four tensors starting at hotspot pooling are private to readout.
        let trunk = 1 + 8 * self.blocks;
        let d = &self.dev;
        let size: usize = a[..trunk].iter().map(|p| p.len().div_ceil(1024)).sum();
        let mut parts = d.stream.alloc_zeros::<f64>(3 * size).map_err(err)?;
        let mut offset = 0i32;
        for (x, y) in a[..trunk].iter().zip(b) {
            let blocks = x.len().div_ceil(1024);
            launch!(
                d,
                "trunk_products",
                warps(blocks),
                &(x.len() as i32),
                &offset,
                x,
                y,
                &mut parts
            );
            offset += blocks as i32;
        }
        let host = d.stream.clone_dtoh(&parts).map_err(err)?;
        self.synchronize()?;
        let mut sums = [0.; 3];
        for term in host.chunks_exact(3) {
            for (total, &x) in sums.iter_mut().zip(term) {
                if !x.is_finite() {
                    return Err("nonfinite trunk gradient".into());
                }
                *total += x;
            }
        }
        Ok(sums)
    }

    /// Each result is [squared norm, dot with the blended sibling-gap gradient,
    /// squared reference norm]. The legacy 16-action menus and the four settled
    /// siblings must describe the same roots in the same order.
    pub fn square_objective_products(
        &self,
        rows: &[Observation],
        terminal: &[[f32; 43]],
        maps: &[[u8; 900]],
        gaps: &[[f32; 6]],
        menus: &[Observation],
        legacy: &[[f32; 12]],
    ) -> Res<Vec<(&'static str, [f64; 3])>> {
        let n = rows.len();
        if self.kind != Architecture::SquareField
            || n == 0
            || n != 4 * gaps.len()
            || maps.len() != n
            || terminal.len() != n
            || menus.len() != legacy.len()
            || menus.len() != gaps.len() * 16
            || legacy
                .iter()
                .enumerate()
                .any(|(i, l)| l[0] != ((i / 16 + 1) * 16) as f32 || l[11] < 0.)
        {
            return Err("mismatched gradient audit fields".into());
        }
        let d = &self.dev;
        let target = d.stream.clone_htod(terminal.as_flattened()).map_err(err)?;
        let contrasts = d.stream.clone_htod(gaps.as_flattened()).map_err(err)?;
        let widths = d.stream.clone_htod(&vec![4u8; gaps.len()]).map_err(err)?;
        let events = d.stream.clone_htod(maps.as_flattened()).map_err(err)?;
        let terminal_gradient = |mask: i32| -> Res<Vec<Buf>> {
            let (y, tape) = self.forward(rows, true, None)?;
            let mut dy = d.stream.alloc_zeros::<u16>(y.len()).map_err(err)?;
            launch!(
                d,
                "confirmed_field_gradient",
                threads(gaps.len()),
                &(n as i32),
                &mask,
                &1f32,
                &self.spread_footprint_weight,
                &y,
                &target,
                &contrasts,
                &widths,
                &mut dy
            );
            self.backward_with_heat(tape, dy, true, (mask == 0).then_some(&events))
        };
        let reference = terminal_gradient(12)?;
        let mut result = vec![(
            "terminal_sibling_gap",
            self.trunk_products(&reference, &reference)?,
        )];
        for (name, mask) in [
            ("direct_wdl", 1),
            ("spread_bins", 2),
            ("centered_sibling", 4),
            ("replicated_sibling", 8),
            ("reply_footprints", 0),
        ] {
            result.push((
                name,
                self.trunk_products(&terminal_gradient(mask)?, &reference)?,
            ));
        }
        let labels = d.stream.clone_htod(legacy.as_flattened()).map_err(err)?;
        for (name, head) in [("short_search_value", 1i32), ("teacher_kl", 4i32)] {
            let (y, tape) = self.forward(menus, true, None)?;
            let mut dy = d.stream.alloc_zeros::<u16>(y.len()).map_err(err)?;
            launch!(
                d,
                "afterfield_gradient",
                threads(menus.len()),
                &(menus.len() as i32),
                &(gaps.len() as i32),
                &1i32,
                &y,
                &labels,
                &mut dy
            );
            launch!(
                d,
                "keep_gradient_heads",
                threads(y.len()),
                &(y.len() as i32),
                &head,
                &head,
                &mut dy
            );
            let grad = self.backward_device(tape, dy, true)?;
            result.push((name, self.trunk_products(&grad, &reference)?));
        }
        Ok(result)
    }
}
