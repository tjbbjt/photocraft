//! Hole filling for Content-Aware Fill and Spot Healing: patch-based completion, proximity match
//! and texture synthesis.
//!
//! * [`complete`], content-aware fill: the multi-scale "space-time completion" EM scheme of
//!   Y. Wexler, E. Shechtman, M. Irani, *Space-Time Completion of Video*, IEEE TPAMI 2007, with the
//!   nearest-neighbour field computed by C. Barnes, E. Shechtman, A. Finkelstein, D. B. Goldman,
//!   *PatchMatch: A Randomized Correspondence Algorithm for Structural Image Editing*, SIGGRAPH 2009
//!   (random init, propagation, exponentially shrinking random search). Each EM iteration finds, for
//!   every patch overlapping the hole, its most similar source patch, then re-estimates hole pixels
//!   by a similarity-weighted vote of the overlapping matches. Coarse to fine over an image pyramid
//!   (down to where the hole is about four patches across): the coarsest level starts by filling
//!   the hole from its edge inwards, ring by ring, each pixel from the patch that best matches what
//!   is known around it (rather than from a smooth membrane, which draws the fill towards flat
//!   areas); every finer level starts from the coarser level's matches scaled up and voted with the
//!   finer level's own pixels, so the texture stays sharp. Where neighbouring patches agree on their
//!   source (the usual case), the vote copies the source pixels exactly; only along the seams
//!   between copied pieces does it blend.
//!
//!   A thin hole (a selected wire, string or hair: long, but only a few patches thick) is
//!   measured by its thickness, not its bounds (#1366): the pyramid stops where it is still about
//!   two patches thick. That level is big, so the onion peel starts it only where its exhaustive
//!   search stays affordable; otherwise a membrane across the hole does, which over so short a
//!   distance is the surroundings themselves. Shrunk to where its bounds are four patches across,
//!   a long thin hole swallows its surroundings, the matches found there copy whatever happens to
//!   look like the blur (a dark blotch, or a piece of another string), and the finer levels,
//!   which only refine those matches, keep them: the removed object's outline stays visible.
//!
//!   This is what Photoshop's Content-Aware Fill does, measured as a black box on Photoshop 25.4
//!   (see `content_aware`): with colour adaptation off its fill is pieces of the image copied pixel
//!   for pixel, typically 15–40 px across, joined by seams a few pixels wide; with colour
//!   adaptation the copies come with a gain and bias. That is the patch transform of S. Darabi,
//!   E. Shechtman, C. Barnes, D. B. Goldman, P. Sen, *Image Melding: Combining Inconsistent Images
//!   using Patch-based Synthesis*, SIGGRAPH 2012: each source patch may be scaled and offset per
//!   channel to match its target, within limits ([`Adapt`]), and is voted in adjusted.
//! * [`best_offset`], proximity match: the single displacement whose surrounding ring best matches the
//!   ring around the hole (sum of squared differences), i.e. an automatic Healing Brush source.
//! * [`synthesize`], create texture: patch-based texture synthesis in the style of A. Efros,
//!   W. Freeman, *Image Quilting for Texture Synthesis and Transfer*, SIGGRAPH 2001 (blocks picked from
//!   random candidates by overlap error, joined along minimum-error boundary cuts, so the texture is
//!   copied, never averaged).
//!
//! All functions take interleaved `w × h × ch` normalised floats (any colour model/depth) and a
//! `w × h` hole mask, and return a full buffer equal to the input outside the hole. They are
//! deterministic (fixed-seed hash RNG, results independent of thread count).

use std::borrow::Cow;

use crate::par;
use crate::poisson::membrane_fill;

mod proximity_integral;
use proximity_integral::HoleIntegral;

mod cells;
mod clouds;
mod common;
mod debug;
mod horizon;
mod levels;
mod seams;
mod sky;
mod sky_edges;
mod sky_model;
mod sky_paint;
mod flat_edge;
pub use flat_edge::{FlatEdgeInput, flat_edge_fill, flat_edge_mask_supported};
mod solver;
mod sources;
mod synthesis;

pub use debug::{SkyStage, leave_out_sky_stages, set_sky_cloud_amount, set_sky_cloudy_around, set_sky_stamps_reach_picture};

/// The sky rule ([`sky::SkyRule`]) lays out where cloud and sky go at the coarse levels, up to
/// this many pixels across; the finer levels only refine that layout, free to copy what matches
/// best. Held at every level, a full-size panorama ran out of cloud to copy where a cloud is
/// finished (one copy repeated past the border), and the rule's own work over the whole picture
/// at each level tripled the matching time.
const SKY_RULE_MAX_W: usize = 1280;

use cells::Cells;
#[cfg(test)]
use common::Bounds;
pub(crate) use common::Rng;
pub use common::{Adapt, Px};
use common::{Level, SOURCE_MOMENTS_MAX};
pub use horizon::{Hint, find as find_horizon};

/// `fill`, the picture with a fill in `hole` (`ch` channels, the first `cc` colour), evened to
/// the picture `given` at the hole's edge, a seamless clone: along the edge, the difference
/// between the picture just outside and the fill just inside is carried smoothly over the whole
/// hole (worked out on 8 px blocks, spread back over the pixels) and added to the fill's colour,
/// so the fill meets the picture with no line and its exposure eases into the picture's. Only
/// the hole's pixels change; the other channels are left as they are.
pub fn even_to_edge(fill: &mut [f32], given: &[f32], hole: &[bool], w: usize, h: usize, ch: usize, cc: usize) {
    const B: usize = 8;
    let cc = cc.min(ch);
    if w == 0 || h == 0 || cc == 0 || fill.len() < w * h * ch || given.len() < w * h * ch || hole.len() < w * h {
        return;
    }
    let (bw, bh) = (w.div_ceil(B), h.div_ceil(B));
    let mut sum = vec![0.0f64; bw * bh * cc];
    let mut count = vec![0u32; bw * bh];
    for y in 0..h {
        for x in 0..w {
            let p = y * w + x;
            if !hole[p] {
                continue;
            }
            let near = [(x > 0).then(|| p - 1), (x + 1 < w).then(|| p + 1), (y > 0).then(|| p - w), (y + 1 < h).then(|| p + w)];
            let k = (y / B) * bw + x / B;
            for q in near.into_iter().flatten().filter(|&q| !hole[q]) {
                for c in 0..cc {
                    sum[k * cc + c] += f64::from(given[q * ch + c] - fill[p * ch + c]);
                }
                count[k] += 1;
            }
        }
    }
    if count.iter().all(|n| *n == 0) {
        return;
    }
    let known: Vec<f32> = (0..bw * bh * cc).map(|i| if count[i / cc] > 0 { (sum[i] / f64::from(count[i / cc])) as f32 } else { 0.0 }).collect();
    let unknown: Vec<bool> = count.iter().map(|n| *n == 0).collect();
    let field = crate::poisson::membrane_fill(bw, bh, cc, &known, &unknown);
    let at = |bx: isize, by: isize, c: usize| field[((by.clamp(0, bh as isize - 1) as usize) * bw + bx.clamp(0, bw as isize - 1) as usize) * cc + c];
    for (p, px) in fill.chunks_exact_mut(ch).take(w * h).enumerate().filter(|(p, _)| hole[*p]) {
        let (x, y) = (p % w, p / w);
        let (fx, fy) = ((x as f32 + 0.5) / B as f32 - 0.5, (y as f32 + 0.5) / B as f32 - 0.5);
        let (x0, y0) = (fx.floor() as isize, fy.floor() as isize);
        let (tx, ty) = (fx - fx.floor(), fy - fy.floor());
        for (c, v) in px.iter_mut().enumerate().take(cc) {
            let top = at(x0, y0, c) * (1.0 - tx) + at(x0 + 1, y0, c) * tx;
            let bottom = at(x0, y0 + 1, c) * (1.0 - tx) + at(x0 + 1, y0 + 1, c) * tx;
            *v = (*v + top * (1.0 - ty) + bottom * ty).clamp(0.0, 1.0);
        }
    }
}

/// [`find_horizon`] through a model's layout: on `img` with `guide` (the model's fill at the
/// picture's size, `ch` channels) in the `hole`, so where the hole cuts the horizon the line runs
/// on as the model laid it out (a ridge rising into the hole keeps rising) rather than straight
/// across. Without a guide of the picture's size, [`find_horizon`] with the hole left out.
pub fn find_horizon_through(img: &[f32], hole: &[bool], guide: &[f32], w: usize, h: usize, ch: usize, cc: usize) -> Option<Vec<f32>> {
    let n = w * h;
    if guide.len() < n * ch || img.len() < n * ch || hole.len() < n {
        return find_horizon(img, hole, w, h, ch, cc, None);
    }
    let mut laid = img[..n * ch].to_vec();
    for (i, _) in hole.iter().take(n).enumerate().filter(|(_, in_hole)| **in_hole) {
        laid[i * ch..(i + 1) * ch].copy_from_slice(&guide[i * ch..(i + 1) * ch]);
    }
    find_horizon(&laid, &vec![false; n], w, h, ch, cc, None)
}
pub use levels::{dilate_mask, drop_fringe, seamless_levels, take_fringe};
pub(crate) use solver::fit;
#[cfg(test)]
use solver::least_sum;
use solver::{Depth, Solver, Uses};
use sources::{Coarser, Sources, THIN_RATIO, downsample, hole_bounds, hole_thickness, peel_affordable, valid_sources, window_count};
#[cfg(test)]
use sources::{hole_bbox, integral};
use synthesis::onion_peel;
pub use synthesis::{best_offset, synthesize};

/// Whether a stamped fill's seams are cut ([`seams`]): `PHOTOCRAFT_CAF_SEAMS=off` stamps as
/// before, to compare on the quality test (`caf_quality`).
fn seams_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("PHOTOCRAFT_CAF_SEAMS").is_ok_and(|v| v == "off"))
}

/// How far a cut fill's seams are cross-faded ([`seams::feather`]): a share of the picture's size
/// (so it looks the same at any resolution), at least two patch radii and at most
/// [`FEATHER_MAX`] px; or `PHOTOCRAFT_CAF_FEATHER` px (0: none), to compare on the quality test.
fn seam_feather(r: usize, w: usize, h: usize) -> usize {
    static FEATHER: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let relative = ((w as f32).hypot(h as f32) / 1500.0).round() as usize;
    FEATHER.get_or_init(|| std::env::var("PHOTOCRAFT_CAF_FEATHER").ok().and_then(|v| v.parse().ok())).unwrap_or(relative.min(FEATHER_MAX).max(2 * r))
}
/// The widest [`seam_feather`]: its cost grows with the square, and [`seams::relight`] evens out
/// tone at any size.
const FEATHER_MAX: usize = 8;

/// How far into the hole a cut fill is brought to the picture it meets ([`seams::meet_picture`]):
/// four patch radii, or `PHOTOCRAFT_CAF_EDGE_FADE` px (0: none), to compare on the quality test.
fn edge_fade(r: usize) -> usize {
    static FADE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    FADE.get_or_init(|| std::env::var("PHOTOCRAFT_CAF_EDGE_FADE").ok().and_then(|v| v.parse().ok())).unwrap_or(4 * r)
}

/// How long each finishing stage of a cut fill took, printed on one line (stderr, so it lands in
/// the run log beside the app's own lines): which stage to make faster on a large fill.
pub(crate) struct StageTimes {
    last: std::time::Instant,
    parts: Vec<(&'static str, f32)>,
}

impl StageTimes {
    pub(crate) fn new() -> Self {
        Self { last: std::time::Instant::now(), parts: Vec::new() }
    }

    pub(crate) fn mark(&mut self, stage: &'static str) {
        let now = std::time::Instant::now();
        self.parts.push((stage, (now - self.last).as_secs_f32()));
        self.last = now;
    }

    pub(crate) fn report(&self, w: usize, h: usize) {
        let parts: Vec<String> = self.parts.iter().map(|(s, t)| format!("{s} {t:.1} s")).collect();
        eprintln!("content-aware fill stages at {w}x{h}: {}", parts.join(", "));
    }
}

/// What [`seams::relight`] takes: the lighting radius and the band of picture it evens out, both a
/// share of the picture's size (so the same at any resolution), and the most it relights by.
/// `PHOTOCRAFT_CAF_RELIGHT=<band share>,<cap in 1/255>` to compare on the quality test (cap 0: none).
fn relight_params(r: usize, w: usize, h: usize) -> (usize, usize, f32) {
    static P: std::sync::OnceLock<Option<(f32, f32)>> = std::sync::OnceLock::new();
    let set = P.get_or_init(|| {
        let v = std::env::var("PHOTOCRAFT_CAF_RELIGHT").ok()?;
        let (a, b) = v.split_once(',')?;
        Some((a.parse().ok()?, b.parse::<f32>().ok()?))
    });
    let (share, cap) = set.unwrap_or((RELIGHT_BAND, RELIGHT_CAP));
    let band = ((w as f32).hypot(h as f32) * share).round() as usize;
    (band.div_ceil(8).max(r), band.max(2 * r), cap / 255.0)
}
/// The band of picture beside the hole [`seams::relight`] evens out, as a share of the picture's
/// diagonal, and the most it relights by, in 1/255.
const RELIGHT_BAND: f32 = 1.0 / 24.0;
const RELIGHT_CAP: f32 = 16.0;

/// How strongly a guided fill favours coherent matches ([`Solver::coherence`]).
const GUIDED_COHERENCE: f32 = 6.0;
/// The least distance a nearby fill copies from ([`CompleteParams::nearby`]), full-size px.
const NEARBY_MIN: usize = 64;
/// The rows up or down a fill at the same depth copies from ([`CompleteParams::same_depth`]),
/// as a share of the target's distance from the horizon: rows near it are far off, and each
/// spans more ground.
const SAME_DEPTH_PER_ROW: f32 = 0.2;
/// What each further copy of a part of the picture costs in a nearby fill, as a share of the
/// patch distance ([`solver::Uses`]).
const NEARBY_REUSE: f32 = 2.0;
/// The finest level a nearby fill counts copies on (0: full size). The coarse levels lay the
/// fill out, and there a repeat gives way to another part of the picture; on the finer ones it
/// would only trade a sharp copy for a blend of near misses.
const NEARBY_REUSE_FROM: usize = 2;

/// Parameters for [`complete`].
#[derive(Clone, Debug, PartialEq)]
pub struct CompleteParams {
    /// Patch radius (patches are `2r+1` square).
    pub patch_radius: usize,
    /// EM iterations at the coarsest level (finer levels use fewer, down to `min_em_iters`).
    pub em_iters: usize,
    pub min_em_iters: usize,
    /// PatchMatch passes per EM iteration.
    pub pm_iters: usize,
    /// Levels where the hole is wider than this (in that level's pixels) only *refine* the
    /// scaled-up match field (one local PatchMatch pass and one vote), which keeps big holes
    /// tractable: the structure is decided at coarse scale, fine levels just add detail.
    pub refine_extent: usize,
    /// Colour adaptation of the copies.
    pub adapt: Adapt,
    /// A channel to copy without gain or bias, such as alpha.
    pub unadapted_channel: Option<usize>,
    pub seed: u64,
    /// Copy only from near each hole pixel: no farther than the hole is thick (at least 64 px).
    /// Classic copied whatever matched best from anywhere, a far, smaller-scale stretch of
    /// ground into a near one; nearby, the pieces are from the surroundings and keep their size.
    pub nearby: bool,
    /// A guided fill whose guide only lays the hole out: the hole starts as the guide, and from
    /// then on the fill matches, votes and keeps Classic's way. The guide's colours never steer a
    /// match, so the pieces are chosen and blended as Classic chooses them, only around a start
    /// that already has the rocks low and the grass high.
    pub layout_only: bool,
    /// A nearby fill copies at the same depth: from about the same rows as each hole pixel (up
    /// or down a fifth of its distance from the horizon, or from the top of the picture without
    /// one), so ground far off, finer and smoother, is not copied into ground close by, where it
    /// reads as a road; near the horizon, from its own rows only, so its line runs on. The horizon
    /// is found per column ([`find_horizon`]), and the sky is measured from it upwards as
    /// the ground downwards. Only with [`Self::nearby`].
    pub same_depth: bool,
    /// The horizon to measure [`Self::same_depth`] from, a row per column of the image (found in
    /// it per level when `None`): a fill in pieces measures every piece from the whole picture's
    /// horizon, which a piece of sky alone doesn't show.
    pub horizon: Option<Vec<f32>>,
    /// A guided fill's finest levels left unsteered (see `FillOptions::guide_finest`).
    pub guide_finest: usize,
}

impl Default for CompleteParams {
    fn default() -> Self {
        Self {
            patch_radius: 3,
            em_iters: 10,
            min_em_iters: 3,
            pm_iters: 2,
            refine_extent: 192,
            adapt: Adapt::NONE,
            unadapted_channel: None,
            seed: 1,
            nearby: false,
            layout_only: false,
            same_depth: false,
            horizon: None,
            guide_finest: 0,
        }
    }
}

/// Content-aware completion of `hole` (see module docs), copying from any pixel outside it. Returns
/// `None` when there is no fully-known patch to copy from (the caller can fall back to
/// [`membrane_fill`]).
pub fn complete(w: usize, h: usize, ch: usize, img: &[f32], hole: &[bool], p: &CompleteParams) -> Option<Vec<f32>> {
    // Never cancelled, so never `Err`.
    complete_with(w, h, ch, img, hole, p, &photocraft_raster::Interrupt::NONE).unwrap_or(None)
}

/// [`complete`] that can be cancelled (checked per EM iteration, PatchMatch pass and row band)
/// and reports progress (by pyramid level). `Err(Cancelled)` when `ctl` was cancelled.
pub fn complete_with(
    w: usize,
    h: usize,
    ch: usize,
    img: &[f32],
    hole: &[bool],
    p: &CompleteParams,
    ctl: &photocraft_raster::Interrupt,
) -> Result<Option<Vec<f32>>, photocraft_raster::Cancelled> {
    assert_eq!(w.checked_mul(h), Some(hole.len()));
    let px: Vec<Px> = hole.iter().map(|h| if *h { Px::Hole } else { Px::Source }).collect();
    complete_masked(w, h, ch, img, &px, p, ctl)
}

/// [`complete_with`] with every pixel's role given ([`Px`]): the hole, the context, what may be
/// copied, and what isn't image at all.
pub fn complete_masked(
    w: usize,
    h: usize,
    ch: usize,
    img: &[f32],
    px: &[Px],
    p: &CompleteParams,
    ctl: &photocraft_raster::Interrupt,
) -> Result<Option<Vec<f32>>, photocraft_raster::Cancelled> {
    Ok(complete_cow(w, h, ch, Cow::Borrowed(img), px, None, p, ctl)?.ok())
}

/// [`complete_masked`] that fills `img` itself instead of a copy of it (only the hole changes):
/// `Err(img)`, untouched, when there is nothing to copy from.
pub fn complete_masked_owned(
    w: usize,
    h: usize,
    ch: usize,
    img: Vec<f32>,
    px: &[Px],
    p: &CompleteParams,
    ctl: &photocraft_raster::Interrupt,
) -> Result<Result<Vec<f32>, Vec<f32>>, photocraft_raster::Cancelled> {
    Ok(complete_cow(w, h, ch, Cow::Owned(img), px, None, p, ctl)?.map_err(Cow::into_owned))
}

/// [`complete_masked_owned`] guided by `guide`, a picture the size of `img` of what the hole
/// should look like: a model's fill at a reduced size, scaled up `scale` times (1 for a guide at
/// full sharpness). The guide decides the layout (where the sky ends, which way a ridge runs) and
/// the picture the detail: at every level the hole's patches are matched as the guide shows them,
/// against the picture softened the same way, and the fill stamps the matched pieces of the
/// picture at their full sharpness, neighbours favouring one piece. The guide is never
/// overwritten, so the matching cannot drift away from it the way a fill that only starts from
/// it does.
#[allow(clippy::too_many_arguments)]
pub fn complete_guided_owned(
    w: usize,
    h: usize,
    ch: usize,
    img: Vec<f32>,
    px: &[Px],
    guide: &[f32],
    scale: f32,
    p: &CompleteParams,
    ctl: &photocraft_raster::Interrupt,
) -> Result<Result<Vec<f32>, Vec<f32>>, photocraft_raster::Cancelled> {
    assert_eq!(guide.len(), img.len(), "the guide is the picture's size");
    Ok(complete_cow(w, h, ch, Cow::Owned(img), px, Some((guide, scale.max(1.0))), p, ctl)?.map_err(Cow::into_owned))
}

/// A model's fill brought to the tones of the picture around it, before it guides a fill. In
/// each region of `tile` px (and its eight neighbours), each of the first `colour` channels of
/// `guide`'s hole pixels gets a gain and an offset so their mean and spread match the known
/// pixels there; between regions the two are interpolated. A model's fill tends to be lighter
/// and flatter than the photo deep inside a large hole (it settles on an average); matched
/// against such a guide, the fill picked light, smooth pieces of the photo and came out hazy.
/// `guide` holds the picture outside the hole; only its hole pixels change.
pub fn match_guide_tones(w: usize, h: usize, ch: usize, colour: usize, guide: &mut [f32], hole: &[bool], tile: usize) {
    let (cc, tile) = (colour.min(ch), tile.max(8));
    if w == 0 || h == 0 || cc == 0 || guide.len() != w * h * ch || hole.len() != w * h {
        return;
    }
    let (tw, th) = (w.div_ceil(tile), h.div_ceil(tile));
    // Per region and channel: hole pixels' count, sum and sum of squares, then the known ones'.
    let rows: Vec<Vec<[f64; 6]>> = par::map(th, w * h >= common::PAR_MIN, |ty| {
        let mut out = vec![[0.0f64; 6]; tw * cc];
        for y in ty * tile..((ty + 1) * tile).min(h) {
            for x in 0..w {
                let i = y * w + x;
                let k = if hole[i] { 0 } else { 3 };
                for c in 0..cc {
                    let v = f64::from(guide[i * ch + c]);
                    let s = &mut out[(x / tile) * cc + c];
                    s[k] += 1.0;
                    s[k + 1] += v;
                    s[k + 2] += v * v;
                }
            }
        }
        out
    });
    let at = |tx: usize, ty: usize, c: usize| rows[ty][tx * cc + c];
    let add = |a: [f64; 6], b: [f64; 6]| std::array::from_fn::<f64, 6, _>(|i| a[i] + b[i]);
    let least = (tile * tile / 16).max(16) as f64;
    let fit = |s: [f64; 6]| -> Option<(f32, f32)> {
        if s[0] < least || s[3] < least {
            return None;
        }
        let (mh, mk) = (s[1] / s[0], s[4] / s[3]);
        let (sh, sk) = ((s[2] / s[0] - mh * mh).max(0.0).sqrt(), (s[5] / s[3] - mk * mk).max(0.0).sqrt());
        let gain = ((sk + 1e-3) / (sh + 1e-3)).clamp(0.67, 1.5);
        Some((gain as f32, (mk - gain * mh) as f32))
    };
    let global: Vec<(f32, f32)> = (0..cc)
        .map(|c| fit((0..th).flat_map(|ty| (0..tw).map(move |tx| (tx, ty))).fold([0.0; 6], |a, (tx, ty)| add(a, at(tx, ty, c)))).unwrap_or((1.0, 0.0)))
        .collect();
    let params: Vec<(f32, f32)> = (0..th)
        .flat_map(|ty| (0..tw).map(move |tx| (tx, ty)))
        .flat_map(|(tx, ty)| {
            (0..cc).map(move |c| {
                let mut s = [0.0f64; 6];
                for ny in ty.saturating_sub(1)..(ty + 2).min(th) {
                    for nx in tx.saturating_sub(1)..(tx + 2).min(tw) {
                        s = add(s, at(nx, ny, c));
                    }
                }
                (s, c)
            })
        })
        .map(|(s, c)| fit(s).unwrap_or(global[c]))
        .collect();
    let ps = |tx: usize, ty: usize, c: usize| params[(ty * tw + tx) * cc + c];
    par::chunks_mut(guide, w * ch, w * h >= common::PAR_MIN, |y, row| {
        let fy = ((y as f32 + 0.5) / tile as f32 - 0.5).clamp(0.0, (th - 1) as f32);
        let (y0, ay) = (fy.floor() as usize, fy - fy.floor());
        let y1 = (y0 + 1).min(th - 1);
        for x in 0..w {
            if !hole[y * w + x] {
                continue;
            }
            let fx = ((x as f32 + 0.5) / tile as f32 - 0.5).clamp(0.0, (tw - 1) as f32);
            let (x0, ax) = (fx.floor() as usize, fx - fx.floor());
            let x1 = (x0 + 1).min(tw - 1);
            for c in 0..cc {
                let lerp = |a: (f32, f32), b: (f32, f32), t: f32| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
                let (g, b) = lerp(lerp(ps(x0, y0, c), ps(x1, y0, c), ax), lerp(ps(x0, y1, c), ps(x1, y1, c), ax), ay);
                let v = &mut row[x * ch + c];
                *v = *v * g + b;
            }
        }
    });
}

/// The completion, on the caller's pixels or a copy of them, guided or not: `Err` gives them
/// back when there is nothing to copy from.
#[allow(clippy::too_many_arguments)]
fn complete_cow<'a>(
    w: usize,
    h: usize,
    ch: usize,
    img: Cow<'a, [f32]>,
    px: &'a [Px],
    guide: Option<(&[f32], f32)>,
    p: &CompleteParams,
    ctl: &photocraft_raster::Interrupt,
) -> Result<Result<Vec<f32>, Cow<'a, [f32]>>, photocraft_raster::Cancelled> {
    // Checked: wrapped products must not let tiny buffers pass for a huge `h`.
    assert_eq!(w.checked_mul(h), Some(px.len()));
    assert_eq!(w.checked_mul(h).and_then(|n| n.checked_mul(ch)), Some(img.len()));
    if w == 0 || h == 0 {
        // Nothing to fill; no per-row tables for a zero-width image of any height.
        return Ok(Ok(img.into_owned()));
    }
    let Some(hb0) = hole_bounds(w, h, px) else { return Ok(Ok(img.into_owned())) };
    if ch == 0 {
        return Ok(Ok(Vec::new()));
    }
    let r = p.patch_radius.max(1);
    let psz = 2 * r + 1;
    // A stamped fill first evens out the shading of the picture's edge beside the hole, so it
    // doesn't copy that shading into the hole ([`seams::relight`]).
    // It also copies nothing from the picture's very edge beside the hole (still matched against):
    // a stitched or cut-out edge is often darker, lighter or fringed there.
    // The relit picture pixels go back as they were once the fill is done: only the fill changes.
    let mut relit = seams::Relit::default();
    let mut times = StageTimes::new();
    let (img, lpx0): (Cow<'a, [f32]>, Cow<'a, [Px]>) = if (guide.is_some() || p.nearby) && seams_on() {
        let mut img = img.into_owned();
        let (radius, band, cap) = relight_params(r, w, h);
        relit = seams::relight(&mut img, px, (w, h, ch), &vec![false; w * h], radius, band, cap);
        (Cow::Owned(img), Cow::Owned(seams::keep_off_edge(px, w, h, (band / 16).max(r))))
    } else {
        (img, Cow::Borrowed(px))
    };
    times.mark("edge relight");
    let put_back = |v: &mut [f32]| relit.put_back(v, ch);
    let Pyramid { mut levels, boxes, exts, thin, thickness } = build_pyramid(Level { w, h, img, px: lpx0 }, ch, hb0, psz, ctl)?;
    times.mark("pyramid");
    let nlev = levels.len();
    // The guide at each level's size, finest first, and how much softer than that level it is.
    // A guide that only lays out the coarsest level keeps only that level.
    let guides: Option<(Vec<Cow<'_, [f32]>>, f32)> = guide.map(|(g, scale)| (guide_pyramid(g, w, h, ch, nlev, !p.layout_only), scale));
    // The coarser level's result.
    let mut prev: Option<Coarser> = None;
    let total_px: usize = levels.iter().map(|l| l.w * l.h).sum();
    let mut done_px = 0usize;
    // A stamped sky fill's horizon at full size, a row per column: its edges are met once the picture's edge is back.
    let mut sky_top: Option<Vec<i32>> = None;
    let ri = r as i32;
    // The horizon, found once on the whole picture when not given: each level measures from it.
    // Stamping a model's layout, through the layout: where the hole cuts the horizon it runs on as
    // the model laid it out (a ridge rising into the hole keeps rising), so the rows copied at the
    // same depth follow it; found on the picture alone, it ran straight across and the ridge fell.
    let found = match guide {
        _ if !(p.nearby && p.same_depth && p.horizon.is_none()) => None,
        Some((g, _)) => {
            let hole: Vec<bool> = levels[0].px.iter().map(|k| *k == Px::Hole).collect();
            find_horizon_through(&levels[0].img, &hole, g, w, h, ch, ch.min(3))
        }
        None => solver::horizon_line(&levels[0].img, &levels[0].px, w, h, ch),
    };
    let horizon_given = p.horizon.as_ref().or(found.as_ref());
    for li in (0..nlev).rev() {
        ctl.check()?;
        let Level { w: lw, h: lh, img: limg, px: lpx } = std::mem::replace(&mut levels[li], Level::EMPTY);
        let hb = boxes[li];
        let tb = hb.grow(r, lw, lh);
        let valid = valid_sources(lw, lh, r, &lpx, ctl).ok_or(photocraft_raster::Cancelled)?;
        let sources = Sources::new(&valid, lw);
        // Nothing to copy from at the finest level: the caller falls back (and gets its pixels
        // back as they were).
        if li == 0 && sources.len() == 0 {
            if relit.pixels.is_empty() {
                return Ok(Err(limg));
            }
            let mut back = limg.into_owned();
            put_back(&mut back);
            return Ok(Err(Cow::Owned(back)));
        }
        // The level's own pixels to fill (at level 0 the caller's, or a copy made in parallel).
        let mut limg = into_owned_pixels(limg);
        let cells = Cells::around(lw, r, &lpx, hb, tb);
        ctl.check()?;
        // Initialise the hole: at the coarsest level peeled from its edge inwards (or a membrane
        // where nothing can be copied), else the coarser level's pixels, refined below by a vote of
        // its scaled-up matches.
        let coarser = prev.take();
        match &coarser {
            Some(c) => copy_up_coarser(&mut limg, &lpx, lw, ch, hb, c),
            // Guided: the hole starts as the guide.
            None if guides.as_ref().is_some_and(|(g, _)| g[li].len() == limg.len()) => {
                let g = guides.as_ref().map_or(&[][..], |(g, _)| &g[li][..]);
                for (i, k) in lpx.iter().enumerate() {
                    if *k == Px::Hole {
                        limg[i * ch..(i + 1) * ch].copy_from_slice(&g[i * ch..(i + 1) * ch]);
                    }
                }
            }
            // A thin hole, when peeling it would take too long, takes the membrane below: a few
            // patches thick here, a membrane across it is its surroundings.
            None if sources.len() > 0 && (!thin || peel_affordable(lw, &lpx, hb, sources.len())) => {
                onion_peel(lw, lh, ch, ri, &mut limg, &lpx, hb, &sources.all(&valid, lw), ctl)?
            }
            None => fill_hole_with_membrane(&mut limg, &lpx, (lw, lh, ch), r, thin),
        }
        // A guided fill's guide at this level, and how many of this level's pixels soft it is.
        // From `guide_finest` down the photo's pieces match freely, keeping their sharpness.
        let steer = guides.is_some() && !p.layout_only && li >= p.guide_finest;
        let guide_here: Option<(&[f32], usize)> = guides
            .as_ref()
            .filter(|_| steer)
            .filter(|(g, _)| g[li].len() == limg.len())
            .map(|(g, scale)| (&g[li][..], (scale / (1u64 << li.min(63)) as f32).ceil().max(1.0) as usize));
        if sources.len() == 0 {
            prev = Some(Coarser { w: lw, h: lh, img: limg, field: Vec::new(), cells });
            continue;
        }
        let refine_only = li + 1 < nlev && exts[li] > p.refine_extent;
        let n_targets = cells.len();
        // Source moments are worth keeping when there are few sources for the matches tried.
        let keep_source_moments = lw * lh <= SOURCE_MOMENTS_MAX && sources.len() <= n_targets.saturating_mul(if refine_only { 4 } else { 64 });
        let reach = if p.nearby { (thickness.max(NEARBY_MIN) >> li).max(2 * psz) } else { 0 };
        // A nearby fill's rows, and a fallback source for each block; at the same depth, rows
        // from the horizon (the picture's top without one).
        let depth = p.nearby.then(|| {
            if p.same_depth {
                let horizon = match horizon_given {
                    // The horizon at this level's size.
                    Some(hz) if hz.len() == w => (0..lw)
                        .map(|x| {
                            let sx = ((x as f32 + 0.5) * w as f32 / lw as f32) as usize;
                            hz[sx.min(w - 1)] * lh as f32 / h as f32
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                let mut d = Depth::new(&valid, lw, lh, reach, p.patch_radius as i32, SAME_DEPTH_PER_ROW, &horizon);
                // Above the horizon: cut clouds go on, no new cloud where the edge is sky.
                if !horizon.is_empty() && lw <= SKY_RULE_MAX_W && !debug::left_out(SkyStage::CutClouds) {
                    d.sky = sky::SkyRule::new(&limg, &lpx, lw, lh, ch, |x| d.horizon_at(x), p.patch_radius);
                }
                // And the sky's light: sky may come from wherever it has the same, and takes this place's.
                if !horizon.is_empty() && !debug::left_out(SkyStage::ToneModel) {
                    d.sky_model = sky_model::SkyModel::fit(&limg, &lpx, lw, lh, ch, |x| d.horizon_at(x));
                }
                d
            } else {
                Depth::new(&valid, lw, lh, reach, reach as i32, 0.0, &[])
            }
        });
        ctl.check()?;
        let mut solver = Solver {
            w: lw,
            h: lh,
            ch,
            r: ri,
            img: &mut limg,
            guide: guide_here,
            mimg: None,
            coherence: if steer { GUIDED_COHERENCE } else { 0.0 },
            // Nearby, too: the pieces stay sharp, not a blend of near misses that greys their
            // colours (green sage turned brown); blended only against the picture.
            stamp: steer || p.nearby,
            blend_edge: p.nearby && !steer,
            reach: reach as i32,
            depth,
            uses: (p.nearby && li >= NEARBY_REUSE_FROM).then(|| Uses::new(lw, lh, psz, NEARBY_REUSE)),
            px: &lpx,
            valid,
            cells,
            full: Vec::new(),
            tmom: Vec::new(),
            smom: Vec::new(),
            adapt: p.adapt,
            unadapted_channel: p.unadapted_channel,
            ctl: *ctl,
        };
        solver.refresh_match();
        solver.prepare(keep_source_moments);
        ctl.check()?;
        // NNF init: the coarser level's matches scaled up where they land on a valid source,
        // random otherwise.
        let mut rng = Rng::new(p.seed ^ (li as u64) << 20);
        let (mut nnf, upsampled) = seed_matches(&solver, coarser.as_ref(), &sources, &mut rng, lw, ctl)?;
        // The coarser level has given all it had.
        drop(coarser);
        let mut cost = vec![f32::INFINITY; n_targets];
        // A finer level starts from the coarse matches voted with its own (sharp) pixels.
        if upsampled {
            solver.count_uses(&nnf);
            solver.costs(&nnf, &mut cost)?;
            solver.vote(&nnf, &cost);
        }
        let em = if li + 1 == nlev {
            p.em_iters
        } else if refine_only {
            1
        } else {
            (p.em_iters >> (nlev - 1 - li)).max(p.min_em_iters)
        };
        let pm_iters = if refine_only { 1 } else { p.pm_iters };
        let full_search = (lw.max(lh)) as i32;
        for it in 0..em {
            solver.count_uses(&nnf);
            solver.costs(&nnf, &mut cost)?;
            // Wide random search on the coarsest level and on each level's first iteration,
            // local refinement afterwards.
            let radius = if refine_only {
                2
            } else if li + 1 == nlev || it == 0 {
                full_search
            } else {
                (4 * psz as i32).min(full_search)
            };
            // Nearby: nothing farther is taken, so nothing farther is searched.
            let radius = if solver.reach > 0 { radius.min(solver.reach) } else { radius };
            for pass in 0..pm_iters {
                ctl.check()?;
                if pass > 0 {
                    solver.count_uses(&nnf);
                }
                solver.patchmatch(&mut nnf, &mut cost, pass + it * pm_iters, p.seed.wrapping_add((li * 1000 + it) as u64), radius);
            }
            ctl.check()?;
            solver.vote(&nnf, &cost);
            ctl.check()?;
        }
        // A stamped fill's seams, at full size: moved off the patch grid to where the copies agree.
        if li == 0 && solver.stamp && seams_on() {
            solver.cut_seams(&nnf, &relit);
            // Open sky painted, then whole clouds where the filled sky is wide and has none.
            solver.paint_sky(p.seed);
            solver.stamp_clouds(p.seed);
            sky_top = solver.depth.as_ref().filter(|d| d.has_horizon()).map(|d| (0..lw as i32).map(|x| d.horizon_at(x)).collect());
        }
        // A vote that saw the cancellation stopped part-way: never hand its pixels on.
        ctl.check()?;
        // Keep the match field for the next level (none after the last).
        let cells = solver.cells;
        drop(cost);
        let field = if li == 0 { Vec::new() } else { nnf };
        // Finer levels cost ~4× the previous one: weight progress by pixel count.
        done_px += lw * lh;
        ctl.progress(done_px as f32 / total_px.max(1) as f32);
        prev = Some(Coarser { w: lw, h: lh, img: limg, field, cells });
    }
    times.mark("levels (matching, voting, finishing)");
    times.report(w, h);
    Ok(prev
        .map(|c| {
            let mut v = c.img;
            put_back(&mut v);
            // With the picture's own edge back: the filled sky takes its tone.
            if let Some(top) = sky_top.as_ref().filter(|_| !debug::left_out(SkyStage::EdgeTone)) {
                let (_, band, _) = relight_params(r, w, h);
                let changed = sky_edges::finish(&mut v, px, (w, h, ch), top, (band / 16).max(r));
                eprintln!("content-aware fill sky: {changed} px met to the picture's edge at {w}x{h}");
                // The finished fill too, the picture's edge back: a line here and not in the
                // first picture came after the stamps.
                debug::write(&v, px, (w, h, ch), |x| top.get(x.max(0) as usize).copied().unwrap_or(0), &[], &[], "final-");
            }
            v
        })
        .ok_or(Cow::Owned(Vec::new())))
}

/// The levels of the completion, finest first, with the hole's bounds and extent at each.
struct Pyramid<'a> {
    levels: Vec<Level<'a>>,
    boxes: Vec<common::Bounds>,
    exts: Vec<usize>,
    /// The hole is a thin one: its thickness, not its length, decides how deep to go.
    thin: bool,
    /// The hole's thickness at full size.
    thickness: usize,
}

/// Shrinks the image until the hole is about four patches across (a deeper pyramid decides the
/// structure where the texture has averaged out, and fills flat). A thin hole stops while it is
/// still about two patches thick: through it, not along it, is what counts (#1366).
fn build_pyramid<'a>(
    first: Level<'a>,
    ch: usize,
    hb0: common::Bounds,
    psz: usize,
    ctl: &photocraft_raster::Interrupt,
) -> Result<Pyramid<'a>, photocraft_raster::Cancelled> {
    let thickness = hole_thickness(first.w, hb0, &first.px);
    let mut levels = vec![first];
    let mut boxes = vec![hb0];
    let mut ext = hb0.width().max(hb0.height());
    let thin = thickness.saturating_mul(THIN_RATIO) <= ext;
    if thin {
        ext = thickness;
    }
    let mut exts = vec![ext];
    while let Some(l) = levels.last() {
        ctl.check()?;
        if ext <= if thin { 2 * psz } else { 4 * psz } || l.w / 2 < 3 * psz || l.h / 2 < 3 * psz {
            break;
        }
        let d = downsample(l, ch);
        levels.push(d);
        boxes.push(boxes[boxes.len() - 1].half());
        ext = ext.div_ceil(2);
        exts.push(ext);
    }
    Ok(Pyramid { levels, boxes, exts, thin, thickness })
}

/// A `w × h × ch` guide at each of `levels` pyramid levels, finest first: halved as the pyramid
/// halves the picture (each cell the mean of its 2 × 2 pixels within the grid). Without
/// `keep_all` only the coarsest is kept (the others are empty).
fn guide_pyramid(g: &[f32], w: usize, h: usize, ch: usize, levels: usize, keep_all: bool) -> Vec<Cow<'_, [f32]>> {
    // The finest level is the caller's guide itself, not a copy (a whole picture's worth).
    let mut out: Vec<Cow<'_, [f32]>> = vec![Cow::Borrowed(g)];
    let (mut cw, mut chh) = (w, h);
    while out.len() < levels {
        let cur = &out[out.len() - 1];
        let (nw, nh) = (cw.div_ceil(2), chh.div_ceil(2));
        let mut next = vec![0.0f32; nw * nh * ch];
        par::chunks_mut(&mut next, nw * ch, nw * nh >= common::PAR_MIN, |y, row| {
            for x in 0..nw {
                let mut n = 0.0f32;
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (sx, sy) = (2 * x + dx, 2 * y + dy);
                    if sx < cw && sy < chh {
                        for c in 0..ch {
                            row[x * ch + c] += cur[(sy * cw + sx) * ch + c];
                        }
                        n += 1.0;
                    }
                }
                for v in &mut row[x * ch..(x + 1) * ch] {
                    *v /= n;
                }
            }
        });
        if !keep_all {
            // Only the coarsest is wanted: the level it was made from goes (an empty level is
            // no guide there).
            let last = out.len() - 1;
            out[last] = Cow::Borrowed(&[]);
        }
        out.push(Cow::Owned(next));
        (cw, chh) = (nw, nh);
    }
    out
}

/// The level's own pixels to fill: the caller's, or a copy made in parallel.
fn into_owned_pixels(img: Cow<'_, [f32]>) -> Vec<f32> {
    match img {
        Cow::Owned(v) => v,
        Cow::Borrowed(b) => {
            const CHUNK: usize = 1 << 16;
            let mut v = vec![0.0f32; b.len()];
            par::chunks_mut(&mut v, CHUNK, true, |i, d| d.copy_from_slice(&b[i * CHUNK..i * CHUNK + d.len()]));
            v
        }
    }
}

/// Starts the hole from the coarser level's pixels, scaled up.
fn copy_up_coarser(img: &mut [f32], px: &[Px], w: usize, ch: usize, hb: common::Bounds, c: &Coarser) {
    let (pw, ph) = (c.w, c.h);
    for y in hb.y0..hb.y1 {
        for x in hb.x0..hb.x1 {
            if px[y * w + x] == Px::Hole {
                let (sx, sy) = ((x / 2).min(pw - 1), (y / 2).min(ph - 1));
                let (d, s) = ((y * w + x) * ch, (sy * pw + sx) * ch);
                img[d..d + ch].copy_from_slice(&c.img[s..s + ch]);
            }
        }
    }
}

/// Starts the hole as a membrane over its surroundings, for where nothing can be copied. `dims`
/// is the level's width, height and channel count.
fn fill_hole_with_membrane(img: &mut [f32], px: &[Px], dims: (usize, usize, usize), r: usize, thin: bool) {
    let (w, h, ch) = dims;
    let mut unknown: Vec<bool> = px.iter().map(|k| matches!(k, Px::Hole | Px::Void)).collect();
    // Across a thin hole the membrane starts a patch radius out, past the
    // anti-aliased fringe or halo that a selection drawn close to the object leaves.
    if thin {
        let hole: Vec<bool> = px.iter().map(|k| *k == Px::Hole).collect();
        for (u, d) in unknown.iter_mut().zip(crate::selection::edt(&hole, w, h)) {
            *u |= d <= r as f32;
        }
    }
    let m = membrane_fill(w, h, ch, img, &unknown);
    for (i, k) in px.iter().enumerate() {
        if *k == Px::Hole {
            img[i * ch..(i + 1) * ch].copy_from_slice(&m[i * ch..(i + 1) * ch]);
        }
    }
}

/// The coarser level's match for `(x, y)`, scaled up, where it lands on a valid source.
fn upscaled_match(solver: &Solver, c: &Coarser, x: usize, y: usize) -> Option<(i32, i32)> {
    let (cx, cy) = ((x / 2).min(c.w - 1), (y / 2).min(c.h - 1));
    let (sx, sy) = c.field_at(cx, cy);
    if sx == i32::MIN {
        return None;
    }
    // The same displacement, twice as long.
    let m = (x as i32 + 2 * (sx - cx as i32), y as i32 + 2 * (sy - cy as i32));
    solver.is_valid(m.0, m.1).then_some(m)
}

/// NNF init: the coarser level's matches scaled up where they land on a valid source, random
/// otherwise. Also says whether any came from the coarser level.
fn seed_matches(
    solver: &Solver,
    coarser: Option<&Coarser>,
    sources: &Sources,
    rng: &mut Rng,
    lw: usize,
    ctl: &photocraft_raster::Interrupt,
) -> Result<(Vec<(i32, i32)>, bool), photocraft_raster::Cancelled> {
    let cells = &solver.cells;
    let mut nnf = vec![(0i32, 0i32); cells.len()];
    let mut upsampled = false;
    for y in cells.tbox.y0..cells.tbox.y1 {
        if y % 32 == 0 {
            ctl.check()?;
        }
        for s in cells.row(y) {
            for x in s.x0..s.x1 {
                let cand = coarser.filter(|c| !c.field.is_empty()).and_then(|c| upscaled_match(solver, c, x, y));
                upsampled |= cand.is_some();
                nnf[s.at(x)] = cand.unwrap_or_else(|| sources.nth((rng.next() % sources.len() as u64) as usize, &solver.valid, lw));
            }
        }
    }
    Ok((nnf, upsampled))
}

#[cfg(test)]
mod tests;
