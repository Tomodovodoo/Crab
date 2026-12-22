//! A searching-teacher fit uses the recent history of its registered rollout rule.
use super::*;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Window {
    pub rung: u8,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub compatible_bands: bool,
    first_wave: u32,
    max_waves: u32,
}
impl Window {
    pub fn is_historical(&self, wave:u32)->bool { self.compatible_bands && wave < self.first_wave }
    fn admit(&self, current: u32, wave: u32, rung: u8) -> Result<()> {
        ensure!(
            self.max_waves > 0
                && self.first_wave > 0
                && current >= self.first_wave
                && wave > 0
                && wave <= current
        );
        ensure!(
            rung == self.rung || (self.compatible_bands && wave < self.first_wave),
            "wave {wave} uses rung {rung} outside the registered training rung"
        );
        ensure!(
            (wave >= self.first_wave || (self.compatible_bands && current - self.first_wave < 2))
                && current - wave < self.max_waves,
            "wave {wave} is outside the current-rung replay window"
        );
        Ok(())
    }
}
pub struct Admission<'a> {
    pub wave: u32,
    pub raw: &'a Path,
    pub actor: &'a str,
    pub teacher: Option<&'a teacher::Teacher>,
    pub rung: Option<crab_arena::stage2_tape::Rung>,
    pub include_train: bool,
}
impl Recipe {
    pub fn admissions(&self) -> Result<Vec<Admission<'_>>> {
        let w = self.replay_window.as_ref();
        ensure!(
            w.is_some() == self.teacher.is_some(),
            "a searching teacher requires a registered rung window"
        );
        let primary = w.map(|w| w.rung);
        let mut result = Vec::new();
        let mut waves = BTreeSet::new();
        for (wave, raw, tag, actor, teacher, include_train) in std::iter::once((
            self.wave,
            &self.raw,
            primary,
            Some(self.parent_sha256.as_str()),
            self.teacher.as_ref(),
            true,
        ))
        .chain(
            self.extra_cohorts
                .iter()
                .map(|c| (c, true))
                .chain(self.dev_cohorts.iter().map(|c| (c, false)))
                .map(|(c, include_train)| {
                    (
                        c.wave,
                        &c.raw,
                        c.rung,
                        c.actor_sha256.as_deref(),
                        c.teacher.as_ref(),
                        include_train,
                    )
                }),
        ) {
            ensure!(waves.insert(wave), "duplicate cohort generation {wave}");
            if let Some(window) = w {
                let rung = tag.context("untagged replay cohort")?;
                if include_train {
                    window.admit(self.wave, wave, rung)?;
                } else {
                    ensure!(
                        rung == window.rung
                            && (window.first_wave..self.wave).contains(&wave)
                            && self.wave - wave >= window.max_waves,
                        "invalid dev-only cohort {wave}"
                    );
                }
                let teacher = teacher.context("missing replay teacher registration")?;
                let actor = actor.context("missing replay checkpoint digest")?;
                ensure!(
                    actor.len() == 64 && actor.bytes().all(|c| c.is_ascii_hexdigit()),
                    "invalid actor SHA-256"
                );
                let mut rung = crab_arena::stage2_tape::Rung::new(rung, &teacher.reply_plies)?
                    .with_widths(teacher.reply_k, teacher.later_width())?
                    .with_depths(teacher.depths, teacher.held_out_depths)?;
                rung.low_greedy_six = teacher.low_greedy_six;
                rung.depth_schedule = teacher
                    .depth_schedule
                    .map(|s| s.validate())
                    .transpose()
                    .map_err(anyhow::Error::msg)?;
                let current = self.teacher.as_ref().unwrap();
                if rung.rung == window.rung && !window.is_historical(wave) {
                    let current_shape = Rung::new(window.rung, &current.reply_plies)?
                        .with_depths(current.depths, current.held_out_depths)?;
                    ensure!(
                        rung.held_out_depths == current_shape.held_out_depths
                            && teacher.reply_k == current.reply_k
                            && teacher.later_width() == current.later_width()
                            && teacher.reply_field.as_deref().unwrap_or("static")
                                == current.reply_field.as_deref().unwrap_or("static"),
                        "wave {wave} uses different pricing settings within the current rung"
                    );
                }
                result.push(Admission {
                    wave,
                    raw,
                    actor,
                    teacher: Some(teacher),
                    rung: Some(rung),
                    include_train,
                });
            } else {
                ensure!(
                    include_train
                        && tag.is_none()
                        && teacher.is_none()
                        && (wave == self.wave || actor.is_none()),
                    "mixed legacy and rung replay"
                );
                result.push(Admission {
                    wave,
                    raw,
                    actor: &self.parent_sha256,
                    teacher: None,
                    rung: None,
                    include_train,
                });
            }
        }
        if let Some(window) = w {
            ensure!(
                (window.first_wave..=self.wave).all(|wave| waves.contains(&wave)),
                "missing current-rung wave in cumulative dev roster"
            );
        }
        Ok(result)
    }
}

/// Finished production waves bind their checkpoint path to the manifest digest.
pub fn same_family(raw: &Path, actor: &str, recipe: &Recipe) -> Result<bool> {
    if actor == recipe.parent_sha256 {
        return Ok(true);
    }
    let source: Value = serde_json::from_slice(&fs::read(
        raw.parent()
            .context("missing wave directory")?
            .join("teacher.json"),
    )?)?;
    let path = Path::new(
        source["checkpoint"]
            .as_str()
            .context("missing teacher checkpoint")?,
    );
    ensure!(
        source["sha256"] == actor && factual::digest(path)? == actor,
        "historical checkpoint mismatch"
    );
    fn head(path: &Path) -> Result<crab_inference::spatial::Head> {
        use std::io::Read;
        let mut file = fs::File::open(path)?;
        let mut header = [0; 12];
        file.read_exact(&mut header)?;
        ensure!(&header[..8] == b"CRABSP01", "invalid spatial checkpoint");
        let length = u32::from_le_bytes(header[8..].try_into()?) as usize;
        ensure!(length <= 65536, "invalid checkpoint spec length");
        let mut text = vec![0; length];
        file.read_exact(&mut text)?;
        Ok(
            crab_inference::spatial::Spec::parse(std::str::from_utf8(&text)?)
                .map_err(anyhow::Error::msg)?
                .head,
        )
    }
    Ok(head(path)? == head(&recipe.parent)?)
}

/// A held-out depth counts the finalist move as ply one.
pub fn compatible(source: Rung, current: Rung, bag: u8) -> bool {
    let band = match bag {
        0..=1 => return false,
        2..=7 => return source.rung == 4 && current.rung == 4 && source.reply_k == current.reply_k && source.reply_later_k == current.reply_later_k && source.reply_plies == current.reply_plies,
        8..=14 => 0,
        15..=30 => 1,
        _ => 2,
    };
    let depth = current.held_out_depths[band];
    source.held_out_depths[band] == depth
        && source.reply_k == current.reply_k
        && (depth == 2
            || (source.reply_plies == current.reply_plies
                && (source.reply_plies == "first"
                    || source.reply_later_k == current.reply_later_k)))
}
use crab_arena::stage2_tape::Rung;

fn row_widths(first: Option<usize>, later: Option<usize>) -> Option<(usize, usize)> {
    match (first, later) {
        (None, None) => Some((4, 4)),
        (Some(k), later) => Some((k, later.unwrap_or(k))),
        (None, Some(_)) => None,
    }
}

pub fn validate_row(rec: &Record, rung: &crab_arena::stage2_tape::Rung) -> Result<()> {
    // Historical ladder rows were all K4 and had no width fields.
    ensure!(
        row_widths(rec.reply_k, rec.reply_later_k) == Some((rung.reply_k, rung.reply_later_k))
            && rec.rung == Some(rung.rung)
            && rec.reply_plies.as_deref() == Some(rung.reply_plies)
            && rec.depth_schedule == rung.depth_schedule
            && rec.low_greedy_six == rung.low_greedy_six
            && rec.depths == Some(rung.depths)
            && rec.held_out_depths.or(rec.depths) == Some(rung.held_out_depths),
        "wrong or missing rung, reply widths, ply rule or rollout depths on {}/{} rank {}",
        rec.seed,
        rec.root_ply,
        rec.rank
    );
    Ok(())
}
