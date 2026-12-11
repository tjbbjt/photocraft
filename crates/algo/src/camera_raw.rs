//! Filter › Camera Raw Filter: thin delegation to [`craft_develop::camera_raw`].
//!
//! PhotoCraft keeps its [`craft::imaging::raw::RawDevelopSettings`] (`CameraRaw`) type at the
//! public boundary for UI/command/GPU callers and converts to [`craft_develop::camera_raw::CameraRaw`]
//! before delegating all CPU math, tone mapping, spatial filters, and per-pixel parameter packing
//! to `craft_develop::camera_raw`.

pub use craft::imaging::raw::{GradeWheel as Wheel, MAX_CURVE_POINTS, RawDevelopSettings as CameraRaw, VignetteStyle as StoredVignetteStyle, validate_curve};
pub use craft_develop::camera_raw::{
    Area, CURVE_LUT, Clarity, Dehaze, DevelopInputs, DevelopView, Grade, Grain, HSL_BANDS, LocalTone, PerPixel, Texture, ToneKind, TonePass, Vignette,
    VignetteStyle, WB_STEPS, WhitesBlacks, WhitesBlacksModel, band_weights, calibration_weights, curve_lut, local_tone, migrate_to_develop_settings,
    quantile_rank, white_balance_gains, whites_blacks_model,
};

pub mod spatial {
    pub use craft_develop::camera_raw::spatial::*;
}

fn to_shared_wheel(w: Wheel) -> craft_develop::camera_raw::Wheel {
    craft_develop::camera_raw::Wheel { hue: w.hue, sat: w.sat, lum: w.lum }
}

fn from_shared_wheel(w: craft_develop::camera_raw::Wheel) -> Wheel {
    Wheel { hue: w.hue, sat: w.sat, lum: w.lum }
}

fn to_shared_style(s: StoredVignetteStyle) -> craft_develop::camera_raw::StoredVignetteStyle {
    match s {
        StoredVignetteStyle::ColorPriority => craft_develop::camera_raw::StoredVignetteStyle::ColorPriority,
        StoredVignetteStyle::PaintOverlay => craft_develop::camera_raw::StoredVignetteStyle::PaintOverlay,
        StoredVignetteStyle::HighlightPriority => craft_develop::camera_raw::StoredVignetteStyle::HighlightPriority,
    }
}

fn from_shared_style(s: craft_develop::camera_raw::StoredVignetteStyle) -> StoredVignetteStyle {
    match s {
        craft_develop::camera_raw::StoredVignetteStyle::ColorPriority => StoredVignetteStyle::ColorPriority,
        craft_develop::camera_raw::StoredVignetteStyle::PaintOverlay => StoredVignetteStyle::PaintOverlay,
        craft_develop::camera_raw::StoredVignetteStyle::HighlightPriority => StoredVignetteStyle::HighlightPriority,
    }
}

fn to_shared(p: &CameraRaw) -> craft_develop::camera_raw::CameraRaw {
    let mut s = craft_develop::camera_raw::CameraRaw::default();
    s.temperature = p.temperature;
    s.tint = p.tint;
    s.exposure = p.exposure;
    s.contrast = p.contrast;
    s.highlights = p.highlights;
    s.shadows = p.shadows;
    s.whites = p.whites;
    s.blacks = p.blacks;
    s.texture = p.texture;
    s.clarity = p.clarity;
    s.dehaze = p.dehaze;
    s.vibrance = p.vibrance;
    s.saturation = p.saturation;
    s.curve_highlights = p.curve_highlights;
    s.curve_lights = p.curve_lights;
    s.curve_darks = p.curve_darks;
    s.curve_shadows = p.curve_shadows;
    s.curve_splits = p.curve_splits;
    s.point_curve.clone_from(&p.point_curve);
    s.point_curve_red.clone_from(&p.point_curve_red);
    s.point_curve_green.clone_from(&p.point_curve_green);
    s.point_curve_blue.clone_from(&p.point_curve_blue);
    s.hsl_hue = p.hsl_hue;
    s.hsl_sat = p.hsl_sat;
    s.hsl_lum = p.hsl_lum;
    s.grade_shadows = to_shared_wheel(p.grade_shadows);
    s.grade_midtones = to_shared_wheel(p.grade_midtones);
    s.grade_highlights = to_shared_wheel(p.grade_highlights);
    s.grade_global = to_shared_wheel(p.grade_global);
    s.grade_blending = p.grade_blending;
    s.grade_balance = p.grade_balance;
    s.sharpen_amount = p.sharpen_amount;
    s.sharpen_radius = p.sharpen_radius;
    s.sharpen_detail = p.sharpen_detail;
    s.sharpen_masking = p.sharpen_masking;
    s.noise_luminance = p.noise_luminance;
    s.noise_luminance_detail = p.noise_luminance_detail;
    s.noise_color = p.noise_color;
    s.noise_color_detail = p.noise_color_detail;
    s.noise_luminance_contrast = p.noise_luminance_contrast;
    s.noise_color_smoothness = p.noise_color_smoothness;
    s.grain_amount = p.grain_amount;
    s.grain_size = p.grain_size;
    s.grain_roughness = p.grain_roughness;
    s.vignette_amount = p.vignette_amount;
    s.vignette_midpoint = p.vignette_midpoint;
    s.vignette_roundness = p.vignette_roundness;
    s.vignette_feather = p.vignette_feather;
    s.vignette_highlights = p.vignette_highlights;
    s.vignette_style = to_shared_style(p.vignette_style);
    s.shadow_tint = p.shadow_tint;
    s.calibration_hue = p.calibration_hue;
    s.calibration_sat = p.calibration_sat;
    s.convert_to_grayscale = p.convert_to_grayscale;
    s.gray_mix = p.gray_mix;
    s.point_colors = p.point_colors.iter().map(to_shared_point).collect();
    s.lens = via(&p.lens);
    s.look = via(&p.look);
    s.glow = via(&p.glow);
    s.lens_blur = via(&p.lens_blur);
    s.masks = via(&p.masks);
    s
}

/// The framework's settings group of the same fields and serde names as `a` (Optics, the profile, Glow, Lens Blur,
/// the masks): the two settings types keep them alike field for field, so they pass through JSON unchanged.
fn via<A: serde::Serialize, B: serde::de::DeserializeOwned + Default>(a: &A) -> B {
    serde_json::to_value(a).ok().and_then(|v| serde_json::from_value(v).ok()).unwrap_or_default()
}

fn to_shared_point(p: &craft::imaging::raw::PointColorSample) -> craft_develop::camera_raw::PointColorSample {
    let mut s = craft_develop::camera_raw::PointColorSample::new(p.rgb);
    (s.hue_shift, s.sat_shift, s.lum_shift, s.variance, s.range) = (p.hue_shift, p.sat_shift, p.lum_shift, p.variance, p.range);
    s
}

fn from_shared_point(s: &craft_develop::camera_raw::PointColorSample) -> craft::imaging::raw::PointColorSample {
    let mut p = craft::imaging::raw::PointColorSample::new(s.rgb);
    (p.hue_shift, p.sat_shift, p.lum_shift, p.variance, p.range) = (s.hue_shift, s.sat_shift, s.lum_shift, s.variance, s.range);
    p
}

fn copy_from_shared(s: &craft_develop::camera_raw::CameraRaw, p: &mut CameraRaw) {
    p.temperature = s.temperature;
    p.tint = s.tint;
    p.exposure = s.exposure;
    p.contrast = s.contrast;
    p.highlights = s.highlights;
    p.shadows = s.shadows;
    p.whites = s.whites;
    p.blacks = s.blacks;
    p.texture = s.texture;
    p.clarity = s.clarity;
    p.dehaze = s.dehaze;
    p.vibrance = s.vibrance;
    p.saturation = s.saturation;
    p.curve_highlights = s.curve_highlights;
    p.curve_lights = s.curve_lights;
    p.curve_darks = s.curve_darks;
    p.curve_shadows = s.curve_shadows;
    p.curve_splits = s.curve_splits;
    p.point_curve.clone_from(&s.point_curve);
    p.point_curve_red.clone_from(&s.point_curve_red);
    p.point_curve_green.clone_from(&s.point_curve_green);
    p.point_curve_blue.clone_from(&s.point_curve_blue);
    p.hsl_hue = s.hsl_hue;
    p.hsl_sat = s.hsl_sat;
    p.hsl_lum = s.hsl_lum;
    p.grade_shadows = from_shared_wheel(s.grade_shadows);
    p.grade_midtones = from_shared_wheel(s.grade_midtones);
    p.grade_highlights = from_shared_wheel(s.grade_highlights);
    p.grade_global = from_shared_wheel(s.grade_global);
    p.grade_blending = s.grade_blending;
    p.grade_balance = s.grade_balance;
    p.sharpen_amount = s.sharpen_amount;
    p.sharpen_radius = s.sharpen_radius;
    p.sharpen_detail = s.sharpen_detail;
    p.sharpen_masking = s.sharpen_masking;
    p.noise_luminance = s.noise_luminance;
    p.noise_luminance_detail = s.noise_luminance_detail;
    p.noise_color = s.noise_color;
    p.noise_color_detail = s.noise_color_detail;
    p.noise_luminance_contrast = s.noise_luminance_contrast;
    p.noise_color_smoothness = s.noise_color_smoothness;
    p.grain_amount = s.grain_amount;
    p.grain_size = s.grain_size;
    p.grain_roughness = s.grain_roughness;
    p.vignette_amount = s.vignette_amount;
    p.vignette_midpoint = s.vignette_midpoint;
    p.vignette_roundness = s.vignette_roundness;
    p.vignette_feather = s.vignette_feather;
    p.vignette_highlights = s.vignette_highlights;
    p.vignette_style = from_shared_style(s.vignette_style);
    p.shadow_tint = s.shadow_tint;
    p.calibration_hue = s.calibration_hue;
    p.calibration_sat = s.calibration_sat;
    p.convert_to_grayscale = s.convert_to_grayscale;
    p.gray_mix = s.gray_mix;
    p.point_colors = s.point_colors.iter().map(from_shared_point).collect();
    p.lens = via(&s.lens);
    p.look = via(&s.look);
    p.glow = via(&s.glow);
    p.lens_blur = via(&s.lens_blur);
    p.masks = via(&s.masks);
}

/// Fills in an automatic tone adjustment from the image's percentiles (`px` in sRGB).
pub fn auto_tone(px: &[[f32; 4]], p: &mut CameraRaw) {
    let mut s = to_shared(p);
    craft_develop::camera_raw::auto_tone(px, &mut s);
    copy_from_shared(&s, p);
}

/// Runs the Camera Raw pipeline on straight RGBA pixels (`w × h`, display-encoded RGB), a whole picture: the subject
/// and the sky its masks and Lens Blur need are found in the pixels themselves.
pub fn develop(px: &mut [[f32; 4]], w: usize, h: usize, p: &CameraRaw, inputs: &DevelopInputs, float: bool) {
    let shared = to_shared(p);
    let found = needs_found(&shared).then(|| found_masks::Found::of(px, w, h));
    let none = craft_develop::camera_raw::NoPictureMasks;
    let masks: &dyn craft_develop::camera_raw::PictureMasks = match &found {
        Some(found) => found,
        None => &none,
    };
    let job = craft_develop::camera_raw::DevelopJob { inputs: *inputs, float, masks, area: Area::whole(w, h) };
    craft_develop::camera_raw::develop_in(px, w, h, &shared, &job);
}

/// [`develop`] for the part `area` of a picture, its subject and sky found in `whole` (the whole picture, smaller):
/// what a part developed at full size uses. The lens's correction is the caller's ([`correct_lens`]).
pub fn develop_part(
    px: &mut [[f32; 4]],
    (w, h): (usize, usize),
    p: &CameraRaw,
    inputs: &DevelopInputs,
    area: Area,
    whole: Option<(&[[f32; 4]], usize, usize)>,
) {
    let shared = to_shared(p);
    let found = whole.filter(|_| needs_found(&shared)).map(|(px, w, h)| found_masks::Found::of(px, w, h));
    let none = craft_develop::camera_raw::NoPictureMasks;
    let masks: &dyn craft_develop::camera_raw::PictureMasks = match &found {
        Some(found) => found,
        None => &none,
    };
    let job = craft_develop::camera_raw::DevelopJob { inputs: *inputs, float: true, masks, area };
    craft_develop::camera_raw::develop_in(px, w, h, &shared, &job);
}

/// Whether `p` has a stage that measures from the whole picture (Optics moving or shading pixels, the masks, Glow,
/// Lens Blur): a part of the picture is then developed with [`develop_part`], knowing where it lies, and not as a
/// picture of its own.
pub fn measures_whole(p: &CameraRaw) -> bool {
    !p.lens.is_neutral() || p.glow.amount > 0.0 || p.lens_blur.amount > 0.0 || p.masks.iter().any(|m| m.is_active())
}

/// Whether the settings need the subject or the sky.
fn needs_found(s: &craft_develop::camera_raw::CameraRaw) -> bool {
    use craft_develop::camera_raw::MaskShape;
    s.lens_blur.amount > 0.0 || s.masks.iter().any(|m| m.is_active() && matches!(m.shape, MaskShape::Subject | MaskShape::Sky))
}

/// Undoes the lens of `p` on `out`, the part `area` of a picture (`w × h` of it), reading the source through `read` (a
/// point in the part's own pixels, often past its edges; and the channel).
pub fn correct_lens(out: &mut [[f32; 4]], (w, h): (usize, usize), p: &CameraRaw, area: Area, gamma: f32, read: &(dyn Fn(f32, f32, usize) -> f32 + Sync)) {
    craft_develop::camera_raw::optics::correct(out, w, h, area, &via(&p.lens), gamma, read);
}

/// The red and blue scales that meet green on the picture `px` (`w × h`), for Remove Chromatic Aberration.
pub fn chromatic_scales(px: &[[f32; 4]], w: usize, h: usize) -> [f32; 2] {
    craft_develop::camera_raw::optics::estimate_ca(px, w, h)
}

/// Turns the developed picture `px` (`w × h`) into `view` of it: what an Alt-dragged Detail slider acts on, or a
/// mask's overlay.
pub fn show_view(px: &mut [[f32; 4]], w: usize, h: usize, p: &CameraRaw, inputs: &DevelopInputs, view: DevelopView) {
    let shared = to_shared(p);
    let found = needs_found(&shared).then(|| found_masks::Found::of(px, w, h));
    let none = craft_develop::camera_raw::NoPictureMasks;
    let masks: &dyn craft_develop::camera_raw::PictureMasks = match &found {
        Some(found) => found,
        None => &none,
    };
    let job = craft_develop::camera_raw::DevelopJob { inputs: *inputs, float: false, masks, area: Area::whole(w, h) };
    craft_develop::camera_raw::views::show(px, w, h, &shared, &job, view);
}

/// The subject and the sky of a picture, found by PhotoCraft's Select Subject and Select Sky on a small copy, and kept
/// for the pictures seen last (the stand-in doesn't change while its settings do).
mod found_masks {
    use std::sync::{Mutex, PoisonError};

    use craft_develop::camera_raw::{AiMask, MaskPlane, PictureMasks};
    use photocraft_geom::Rect;

    use crate::segment::{Sampler, sky, subject};

    /// The long side of the copy the subject and sky are found on.
    const SIDE: usize = 384;
    /// Pictures whose masks are kept.
    const KEPT: usize = 4;

    /// What was found, by the picture's fingerprint and the kind.
    static CACHE: Mutex<Vec<(u64, AiMask, Option<MaskPlane>)>> = Mutex::new(Vec::new());

    /// A small copy of a picture, to find its subject and sky on.
    pub(super) struct Found {
        px: Vec<[f32; 4]>,
        w: usize,
        h: usize,
        key: u64,
    }

    impl Found {
        /// A copy of `px` (`w × h`), at most [`SIDE`] on its long side.
        pub(super) fn of(px: &[[f32; 4]], w: usize, h: usize) -> Self {
            let step = w.max(h).div_ceil(SIDE).max(1);
            let (ow, oh) = (w.div_ceil(step).max(1), h.div_ceil(step).max(1));
            let mut small = Vec::with_capacity(ow * oh);
            for y in 0..oh {
                for x in 0..ow {
                    small.push(px.get((y * step).min(h.saturating_sub(1)) * w + (x * step).min(w.saturating_sub(1))).copied().unwrap_or([0.0; 4]));
                }
            }
            let mut key = 0xcbf2_9ce4_8422_2325u64 ^ ((ow as u64) << 32) ^ (oh as u64);
            for q in small.iter().step_by(7) {
                for v in q.iter().take(3) {
                    key = (key ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3);
                }
            }
            Found { px: small, w: ow, h: oh, key }
        }

        fn find(&self, kind: AiMask) -> Option<MaskPlane> {
            let canvas = Rect::new(0, 0, self.w as i32, self.h as i32);
            let region = match kind {
                AiMask::Sky => sky::select_sky(self, canvas, sky::SkyParams::default()),
                _ => subject::select_subject(self, canvas),
            }?;
            let values = (0..self.w * self.h).map(|i| region.at((i % self.w) as i32, (i / self.w) as i32)).collect();
            MaskPlane::new(values, self.w, self.h)
        }
    }

    impl Sampler for Found {
        fn rgba(&self, r: Rect) -> Vec<[f32; 4]> {
            let mut out = Vec::with_capacity(r.width() as usize * r.height() as usize);
            for y in r.y0..r.y1 {
                for x in r.x0..r.x1 {
                    let (cx, cy) = (x.clamp(0, self.w as i32 - 1) as usize, y.clamp(0, self.h as i32 - 1) as usize);
                    out.push(self.px[cy * self.w + cx]);
                }
            }
            out
        }
    }

    impl PictureMasks for Found {
        fn mask(&self, kind: AiMask) -> Option<MaskPlane> {
            let mut cache = CACHE.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some((_, _, found)) = cache.iter().find(|(key, k, _)| *key == self.key && *k == kind) {
                return found.clone();
            }
            // Found outside the lock would let two develops find it at once; the copy is small, so it is found here.
            let found = self.find(kind);
            cache.push((self.key, kind, found.clone()));
            if cache.len() > KEPT * 2 {
                cache.remove(0);
            }
            found
        }
    }
}

/// [`develop`], asking `stop` before each stage: `false` when it ended early, with `px` part-way and not to be shown.
pub fn develop_until(px: &mut [[f32; 4]], w: usize, h: usize, p: &CameraRaw, inputs: &DevelopInputs, float: bool, stop: &dyn Fn() -> bool) -> bool {
    craft_develop::camera_raw::develop_until(px, w, h, &to_shared(p), inputs, float, stop)
}

/// Per-pixel stages packed for the GPU preview pass.
pub fn per_pixel(p: &CameraRaw, inputs: &DevelopInputs, w: usize, h: usize, float: bool, points: Option<(f32, f32)>) -> Option<PerPixel> {
    craft_develop::camera_raw::per_pixel(&to_shared(p), inputs, w, h, float, points)
}

/// Whether `p` needs a spatial pass on the GPU (`Dehaze`, `Shadows`/`Highlights`, `Clarity`, `Texture`, `Detail`).
pub fn spatial(p: &CameraRaw) -> bool {
    craft_develop::camera_raw::spatial(&to_shared(p))
}

/// Whether a stage before Whites and Blacks reads neighbouring pixels (`Dehaze`, `Shadows`/`Highlights`, `Texture`, `Clarity`).
pub fn spatial_tone(p: &CameraRaw) -> bool {
    craft_develop::camera_raw::spatial_tone(&to_shared(p))
}

/// Image black and white points for `Whites` and `Blacks`, measured on the CPU.
pub fn white_black_points(px: &[[f32; 4]], w: usize, h: usize, p: &CameraRaw, inputs: &DevelopInputs) -> Option<(f32, f32)> {
    craft_develop::camera_raw::white_black_points(px, w, h, &to_shared(p), inputs)
}
