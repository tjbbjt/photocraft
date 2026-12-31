//! A picture of how a sky fill was made, for finding where a flaw comes from: with
//! `PHOTOCRAFT_CAF_DEBUG` set, a fill with a horizon writes its result as a PPM image beside the
//! scratch folder (else in the temporary folder), at most [`SIDE`] px across, marked with where
//! the hole meets the picture (yellow), the horizon (green), where one strip of the sky's surface
//! hands over to the next (magenta, in the sky), and each stamped cloud's place (red). Its path is
//! printed to the log. A second picture (`caf-debug-final-…`) is the finished fill with the
//! picture's own edge put back and the edge's tone met, marked with the hole's edge and the horizon:
//! a flaw in it and not in the first came after the stamps. Nothing is written without the variable.

use super::Px;
use std::io::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

/// A stage of a sky fill that a probe can leave out ([`leave_out_sky_stages`]), to see which one a flaw comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SkyStage {
    /// The sky's light as a smooth surface: copies shifted to the light where they land ([`super::sky_model`]).
    ToneModel = 1,
    /// Clouds the hole's edge cuts go on into it, and no new cloud where the edge is sky ([`super::sky`]).
    CutClouds = 2,
    /// Whole clouds stamped into wide stretches of filled sky ([`super::clouds`]).
    WholeClouds = 4,
    /// The filled sky takes the picture's tone where it meets it ([`super::sky_edges`]).
    EdgeTone = 8,
    /// Open sky painted from the picture's clear sky and grain, not pieced ([`super::sky_paint`]).
    Paint = 16,
    /// Clouds the picture's edge cuts capped with a whole cloud past the edge, part of [`SkyStage::WholeClouds`]
    /// ([`super::clouds`]).
    CloudCaps = 32,
}

/// The stages left out, as [`SkyStage`] bits.
static LEFT_OUT: AtomicU8 = AtomicU8::new(0);

/// Leaves `stages` out of every sky fill from now on (none: every stage runs, as always). For a probe that fills the
/// same picture several ways to find which stage a flaw comes from; the app never calls it.
pub fn leave_out_sky_stages(stages: &[SkyStage]) {
    LEFT_OUT.store(stages.iter().fold(0, |bits, stage| bits | *stage as u8), Ordering::Relaxed);
}

/// The probe's share of cloud around a hole's block above which the pieced fill goes on there (`u32::MAX`: the
/// fill's own).
static CLOUDY_AROUND: AtomicU32 = AtomicU32::new(u32::MAX);

/// From now on, the pieced fill goes on deep in a hole where `share` or more of the picture around is cloud (none:
/// the fill's own share, as always). For a probe trying the fill's tuning on a picture; the app never calls it.
pub fn set_sky_cloudy_around(share: Option<f32>) {
    CLOUDY_AROUND.store(share.map_or(u32::MAX, f32::to_bits), Ordering::Relaxed);
}

/// The probe's multiple of how much cloud whole clouds stamp (`u32::MAX`: as much as the known sky has).
static CLOUD_AMOUNT: AtomicU32 = AtomicU32::new(u32::MAX);

/// From now on, whole clouds stamp `amount` times as much cloud as the known sky has (none: as much, as always). For
/// a probe trying the fill's tuning on a picture; the app never calls it.
pub fn set_sky_cloud_amount(amount: Option<f32>) {
    CLOUD_AMOUNT.store(amount.map_or(u32::MAX, f32::to_bits), Ordering::Relaxed);
}

/// The multiple set by [`set_sky_cloud_amount`], 1 if none.
pub(super) fn cloud_amount() -> f32 {
    let bits = CLOUD_AMOUNT.load(Ordering::Relaxed);
    if bits == u32::MAX { 1.0 } else { f32::from_bits(bits) }
}

/// Whether whole clouds may reach over the picture where it is cloud (the probe's; off in the app).
static REACH: AtomicBool = AtomicBool::new(false);

/// From now on, whole clouds stamped beside the picture's clouds may reach over them, drawn only in the hole (false:
/// only where the box is all free hole, as always). For a probe trying the fill on a picture; the app never calls it.
pub fn set_sky_stamps_reach_picture(on: bool) {
    REACH.store(on, Ordering::Relaxed);
}

/// Whether [`set_sky_stamps_reach_picture`] is on.
pub(super) fn stamps_reach_picture() -> bool {
    REACH.load(Ordering::Relaxed)
}

/// The probe's share set by [`set_sky_cloudy_around`], if any.
pub(super) fn cloudy_around() -> Option<f32> {
    let bits = CLOUDY_AROUND.load(Ordering::Relaxed);
    (bits != u32::MAX).then(|| f32::from_bits(bits))
}

/// Whether `stage` is left out.
pub(super) fn left_out(stage: SkyStage) -> bool {
    LEFT_OUT.load(Ordering::Relaxed) & stage as u8 != 0
}

/// The widest the picture is written, px.
const SIDE: usize = 2400;

const YELLOW: [u8; 3] = [255, 220, 0];
const GREEN: [u8; 3] = [0, 230, 60];
const MAGENTA: [u8; 3] = [255, 0, 200];
const RED: [u8; 3] = [255, 40, 40];

fn on() -> bool {
    std::env::var_os("PHOTOCRAFT_CAF_DEBUG").is_some()
}

/// The picture being marked: `f` px of the fill a pixel of it.
struct Sheet {
    out: Vec<u8>,
    ow: usize,
    oh: usize,
    f: usize,
}

impl Sheet {
    /// `img` (`w` × `h`, `ch` channels, RGB first) shrunk to at most [`SIDE`] px across.
    fn of(img: &[f32], (w, h, ch): (usize, usize, usize)) -> Self {
        let f = w.div_ceil(SIDE).max(1);
        let (ow, oh) = (w.div_ceil(f), h.div_ceil(f));
        let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        let out = (0..ow * oh)
            .flat_map(|o| {
                let i = ((o / ow) * f).min(h - 1) * w + ((o % ow) * f).min(w - 1);
                [byte(img[i * ch]), byte(img[i * ch + 1]), byte(img[i * ch + 2])]
            })
            .collect();
        Self { out, ow, oh, f }
    }

    fn mark(&mut self, x: usize, y: usize, colour: [u8; 3]) {
        let (ox, oy) = (x / self.f, y / self.f);
        if ox < self.ow && oy < self.oh {
            let o = (oy * self.ow + ox) * 3;
            self.out[o..o + 3].copy_from_slice(&colour);
        }
    }

    /// Where the hole meets the picture.
    fn edge(&mut self, px: &[Px], w: usize, h: usize) {
        let picture = |q: usize| matches!(px[q], Px::Source | Px::Known);
        for i in (0..w * h).filter(|&i| px[i] == Px::Hole) {
            let (x, y) = (i % w, i / w);
            let beside = [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)];
            if beside.into_iter().flatten().any(picture) {
                self.mark(x, y, YELLOW);
            }
        }
    }

    /// The horizon, and the strips' hand-overs `edges` above it (dashed).
    fn lines(&mut self, (w, h): (usize, usize), horizon_at: &dyn Fn(i32) -> i32, edges: &[f64]) {
        for x in 0..w {
            self.mark(x, horizon_at(x as i32).clamp(0, h as i32 - 1) as usize, GREEN);
        }
        let dash = 4 * self.f;
        for &e in edges {
            let x = (e.max(0.0) as usize).min(w - 1);
            let top = horizon_at(x as i32).clamp(0, h as i32) as usize;
            for y in (0..top).filter(|y| (y / dash).is_multiple_of(2)) {
                self.mark(x, y, MAGENTA);
            }
        }
    }

    /// Each stamped cloud's place (px, end exclusive), outlined.
    fn stamps(&mut self, (w, h): (usize, usize), stamps: &[[usize; 4]]) {
        for &[x0, y0, x1, y1] in stamps {
            let (x1, y1) = (x1.clamp(1, w) - 1, y1.clamp(1, h) - 1);
            for x in x0.min(x1)..=x1 {
                self.mark(x, y0.min(y1), RED);
                self.mark(x, y1, RED);
            }
            for y in y0.min(y1)..=y1 {
                self.mark(x0.min(x1), y, RED);
                self.mark(x1, y, RED);
            }
        }
    }

    /// Written as a PPM beside the scratch folder (else in the temporary folder); the path logged.
    fn save(&self, (w, h): (usize, usize), stage: &str) {
        let dir = photocraft_raster::spill::stats().dir.and_then(|d| d.parent().map(std::path::Path::to_path_buf)).unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!("caf-debug-{stage}{w}x{h}.ppm"));
        let written = std::fs::File::create(&path).and_then(|mut file| {
            write!(file, "P6\n{} {}\n255\n", self.ow, self.oh)?;
            file.write_all(&self.out)
        });
        match written {
            Ok(()) => eprintln!("content-aware fill sky: debug picture written to {}", path.display()),
            Err(e) => eprintln!("content-aware fill sky: debug picture not written to {}: {e}", path.display()),
        }
    }
}

/// Writes the picture of the fill `img` (`w` × `h`, `ch` channels, RGB first) with its marks.
pub(super) fn write(
    img: &[f32],
    px: &[Px],
    (w, h, ch): (usize, usize, usize),
    horizon_at: impl Fn(i32) -> i32,
    edges: &[f64],
    stamps: &[[usize; 4]],
    stage: &str,
) {
    if !on() || ch < 3 || w == 0 || h == 0 || img.len() < w * h * ch || px.len() < w * h {
        return;
    }
    let mut sheet = Sheet::of(img, (w, h, ch));
    sheet.edge(px, w, h);
    sheet.lines((w, h), &horizon_at, edges);
    sheet.stamps((w, h), stamps);
    sheet.save((w, h), stage);
}
