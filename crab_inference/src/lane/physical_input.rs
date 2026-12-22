//! A privileged value input, built only after the simulated player has chosen.
use crab_core::{
    klv::Klv,
    movegen::Action,
    player::{View, match_expectation, searched_settlement::SearchedPrefix},
};

#[derive(Clone)]
pub struct PhysicalInput {
    pub cells: [[u32; 3]; 225],
    pub context: [f32; 192],
}

impl PhysicalInput {
    pub const BYTES: usize = 225 * 12 + 192 * 4;

    /// Values and labels have the last player's sign. The root-facing search
    /// changes that sign at backup. Nothing encodes the future bag order.
    pub fn from_prefix(
        prefix: &SearchedPrefix<'_>,
        before: &View,
        action: Action,
        points: i32,
        klv: &Klv,
    ) -> Self {
        assert!(!prefix.is_terminal() && prefix.bag_tiles() > 0);
        let next = prefix.next_seat();
        let last = 1 - next;
        let public = prefix.next_view();
        let [mut last_rack, mut next_rack] = *prefix.racks();
        if last == 1 {
            std::mem::swap(&mut last_rack, &mut next_rack);
        }
        let count = next_rack.iter().map(|&n| usize::from(n)).sum::<usize>();
        let unseen_total = count + prefix.bag_tiles();
        let used = action.consumed();
        let mut c = [0.; 192];
        for i in 0..27 {
            let bag = public.unseen[i] - last_rack[i];
            assert_eq!(before.rack[i] - used[i], prefix.kept()[last][i]);
            c[i] = f32::from(prefix.kept()[last][i]) * 0.25;
            c[27 + i] = f32::from(bag + next_rack[i]) * count as f32 / unseen_total as f32;
            c[54 + i] = f32::from(prefix.kept()[next][i]) * 0.25;
            c[96 + i] = f32::from(next_rack[i]) * 0.25;
            c[128 + i] = f32::from(last_rack[i]) * 0.25;
            c[155 + i] = f32::from(bag) / 8.;
        }
        let sign = if last == 0 { 1. } else { -1. };
        let spread = sign * prefix.baseline_spread(klv);
        let [bias, slope] = match_expectation::coefficients(prefix.bag_tiles(), 1);
        c[81] = prefix.bag_tiles() as f32 / 86.;
        c[82] = count as f32 / 7.;
        c[83] = public.scores[1] as f32 / 400.;
        c[84] = public.scores[0] as f32 / 400.;
        c[85] = points as f32 / 64.;
        c[86] = public.scoreless as f32 / 6.;
        c[87] = f32::from(matches!(action, Action::Place(_)));
        c[88] = f32::from(matches!(action, Action::Exchange(_)));
        c[89] = f32::from(matches!(action, Action::Pass));
        c[90] = used.iter().sum::<u8>() as f32 / 7.;
        c[127] = 1.;
        c[182] = klv.leave_value(&prefix.kept()[last]) / 32.;
        c[183] = klv.leave_value(&prefix.kept()[next]) / 32.;
        c[184] = klv.leave_value(&last_rack) / 32.;
        c[185] = klv.leave_value(&next_rack) / 32.;
        c[186] = (1 + prefix.replies()) as f32 / 6.;
        c[188] = (50. / slope) as f32 / 32.;
        c[189] = (bias + slope * spread / 50.) as f32;
        c[190] = spread as f32 / 64.;
        c[191] = 1.;
        Self {
            cells: crate::afterboard::prepared_cells(prefix.board(), &before.board),
            context: c,
        }
    }

    /// A fixed branch in a four-action training field. Its value participates
    /// in the field mean, with zero derivative through the critic.
    pub fn fixed_boundary(last_mover_mp: f64, signed_native_margin: f64) -> Self {
        assert!((0. ..=1.).contains(&last_mover_mp));
        let mut context = [0.; 192];
        context[127] = -1.;
        context[187] = last_mover_mp as f32;
        context[190] = signed_native_margin as f32 / 64.;
        Self {
            cells: [[0; 3]; 225],
            context,
        }
    }

    pub(super) fn valid_branch(branch: f32, fixed: f32, scale: f32) -> bool {
        (branch == 1. && scale.is_finite() && scale > 0.)
            || (branch == -1. && (0. ..=1.).contains(&fixed))
    }

    pub fn is_boundary(&self) -> bool {
        self.context[127] == -1.
    }

    pub fn native_probability(&self) -> f64 {
        if self.is_boundary() {
            return f64::from(self.context[187]);
        }
        1. / (1. + (-f64::from(self.context[189])).exp())
    }

    pub fn transposed(&self) -> Self {
        Self {
            cells: crate::afterboard::transposed_cells(&self.cells),
            context: self.context,
        }
    }

    pub fn pack(&self, bytes: &mut Vec<u8>) {
        for v in self.cells.iter().flatten() {
            bytes.extend(v.to_le_bytes());
        }
        for v in self.context {
            bytes.extend(v.to_le_bytes());
        }
    }

    pub fn unpack(row: &[u8]) -> Self {
        assert_eq!(row.len(), Self::BYTES);
        let u = |i: usize| u32::from_le_bytes(row[4 * i..4 * i + 4].try_into().unwrap());
        let cells = std::array::from_fn(|q| std::array::from_fn(|j| u(3 * q + j)));
        let context = std::array::from_fn(|i| f32::from_bits(u(675 + i)));
        assert!(matches!(context[127], 1. | -1.));
        Self { cells, context }
    }
}
