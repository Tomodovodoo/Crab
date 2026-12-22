/// Distribution of final spread minus the mover's post-action margin.
/// Each of the 48 logits represents an eight-point-wide uniform interval.
use super::OUTPUT;

pub const STEP: f32 = 8.0;

pub fn probabilities(raw: &[f32]) -> [f32; OUTPUT] {
    assert_eq!(raw.len(), OUTPUT);
    let max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights = std::array::from_fn(|i| (raw[i] - max).exp());
    let sum: f32 = weights.iter().sum();
    weights.map(|w| w / sum)
}

pub fn win_fraction(i: usize, margin: i32) -> f32 {
    let upper = (i as f32 + 1.0 - OUTPUT as f32 / 2.0) * STEP;
    ((upper + margin as f32) / STEP).clamp(0.0, 1.0)
}

pub fn match_points(raw: &[f32], post_action_margin: i32) -> f32 {
    probabilities(raw)
        .iter()
        .enumerate()
        .map(|(i, p)| p * win_fraction(i, post_action_margin))
        .sum::<f32>()
        .clamp(0.0, 1.0)
}
