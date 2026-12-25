//! Whole clouds stamped into wide stretches of filled sky, for a nearby fill at the same depth with
//! a horizon. Built patch by patch, a fill far from any cut cloud (the sides and top of a
//! panorama) came out as clear sky or as wisps and mush, never as clouds. Here complete clouds of
//! the picture are copied into such stretches as wholes, each a little different from where it came
//! from (mirrored or not, scaled for its height above the horizon and a little either way, a
//! little lighter or darker) and never the same cloud twice side by side, so they don't read as
//! repeats. Each goes on over the filled sky with its own soft edge, taking the sky's light where it
//! lands, and only as many go in as the known sky has cloud at those heights.
//!
//! Made at a reduced size (about [`WORK_SIDE`] px across) to find the clouds and the room for them;
//! the stamps themselves are drawn at full size from the full-size picture.

use super::Px;
use super::common::Rng;
use super::sky::{NONE, Split, label};

/// The side the clouds are found at, px across (about).
const WORK_SIDE: usize = 1024;
/// A cloud to copy covers at least this many cells of the reduced picture (fewer read as scraps or
/// birds), and at most this share of its width.
const MIN_CELLS: u32 = 24;
const MAX_WIDTH_SHARE: f32 = 0.25;
/// Cells of sky kept around a copied cloud (its soft edge), and between stamps.
const MARGIN: usize = 2;
/// Cells kept between the picture's clear sky and a stamp: a stamp never meets clear sky of the
/// picture (it would end in a flat cut along the old edge, a cloud where the picture has none),
/// and a cloud over the edge fades out over as many cells toward it. Beside the picture's cloud a
/// stamp may come up to the picture, so a strip beside cut clouds gets whole clouds too.
const AWAY: usize = 4 * MARGIN;
/// Placement tries per stamp the stretch has room for.
const TRIES: usize = 40;
/// A cloud's scale for its height above the horizon is kept within these, then varied by up to
/// [`SCALE_JITTER`] either way; its light by up to [`LIGHT_JITTER`].
const SCALE_RANGE: (f32, f32) = (0.6, 1.6);
const SCALE_JITTER: f32 = 0.15;
const LIGHT_JITTER: f32 = 0.1;
/// A cloud's mean colour is this close to grey (spread of its channels over its brightest).
const MAX_CHROMA: f32 = 0.12;
/// How far a cloud's colour may stray from its sky mixed toward a grey (see [`tinted`]).
pub(super) const MAX_TINT: f32 = 0.15;
/// How much flatter a cloud gets for its height above the horizon (see [`flatten`]).
const FLATTEN_POWER: f32 = 0.35;
const FLATTEN_RANGE: (f32, f32) = (0.75, 1.2);
/// Times one cloud may be copied.
const MAX_USES: u32 = 2;
/// A cloud the picture's edge cuts along a margin goes on past it as a whole cloud of the picture
/// laid over the cut ([`caps`]): one about [`CAP_COVER`] times the cut's length along the edge,
/// its middle [`CAP_INTO`] of its depth into the margin, scaled within [`CAP_SCALE`]; for a cut of
/// at least [`MIN_CAP_CELLS`] cells.
const CAP_COVER: f32 = 1.2;
const CAP_INTO: f32 = 0.3;
const CAP_SCALE: (f32, f32) = (0.3, 3.0);
const MIN_CAP_CELLS: usize = 3;
/// A cut cloud is capped only with a whole cloud within this much of its brightness: a faint wisp the edge cuts (a
/// haze blob) capped with the nearest bright cloud got a bright cloud that ended at the picture's edge.
const CAP_LUM_GAP: f32 = 0.15;
/// At least this share of a box a stamp reaching over the picture's cloud goes in is free hole it may draw in.
const REACH_FREE_SHARE: f32 = 0.5;
/// Cells over which a cap fades out toward picture that is not the cloud it caps ([`cap_matte`]).
const CAP_FADE: usize = AWAY;
/// A cloud is cut by the edge only where the edge runs through its body: the cut is at least this
/// share of the cloud's width [`INWARD`] cells in from it. A rounded top that just touches the
/// edge (a cut of a few cells where the cloud is wide below) is whole, and gets no cloud past it.
const MIN_CUT_SHARE: f32 = 0.6;
const INWARD: i32 = 3;

/// Cells of the reduced picture: x0, y0, x1, y1 (end exclusive), or an origin and a size.
type CellRect = (usize, usize, usize, usize);

/// One of the four ways along the grid: (dx, dy).
type Way = (i32, i32);

/// A cloud the picture's edge cuts: its label, its cells and its mean brightness.
#[derive(Clone, Copy)]
struct CutCloud {
    id: u32,
    cells: CellRect,
    lum: f32,
}

/// One stamp: the cloud's label and its source cells (end exclusive), the destination cells
/// (origin and size), mirrored or not, its departure from its sky scaled by `light` and moved
/// from the sky around it (`skies.0`) to the sky where it lands (`skies.1`).
#[derive(Clone, Copy)]
struct Stamp {
    id: u32,
    src: CellRect,
    dst: CellRect,
    mirror: bool,
    light: f32,
    skies: ([f32; 3], [f32; 3]),
}

/// A known cloud: its cells' bounds (reduced picture, end exclusive), its label and its height
/// above the horizon (rows of the full picture, from its middle).
#[derive(Clone, Copy)]
struct Cloud {
    bounds: CellRect,
    id: u32,
    height: f32,
    uses: u32,
    /// Its mean brightness (a cut cloud goes on as one about as bright).
    lum: f32,
}

/// The reduced picture the clouds are found on: `f` px a cell, `lw` × `lh` cells of mean colour
/// `small`, all picture (`known`) or all hole (`hole`), how much each is cloud, and the horizon
/// (a full row per full column) of the `w` × `h` picture of `ch` channels.
struct Cells<'a> {
    f: usize,
    lw: usize,
    lh: usize,
    small: &'a [f32],
    known: &'a [bool],
    hole: &'a [bool],
    cloudiness: &'a [f32],
    top: &'a [i32],
    dims: (usize, usize, usize),
    /// How far each cell is from the picture's clear sky, 0 at it to 1 at the keep-away distance.
    fade: &'a [f32],
}

impl Cells<'_> {
    /// Cell `c`'s height above the horizon, in full rows (negative below it).
    fn height(&self, c: usize) -> f32 {
        let (cx, cy) = (c % self.lw, c / self.lw);
        let x = (cx * self.f + self.f / 2).min(self.dims.0 - 1);
        self.top[x] as f32 - (cy * self.f + self.f / 2) as f32
    }

    /// The mean colour of the clear sky in cells `x0..x1` × `y0..y1`, of the hole's or the picture's.
    fn mean_sky(&self, (x0, y0, x1, y1): CellRect, from_hole: bool) -> Option<[f32; 3]> {
        let (mut sum, mut n) = ([0.0f32; 3], 0usize);
        for y in y0..y1.min(self.lh) {
            for x in x0..x1.min(self.lw) {
                let c = y * self.lw + x;
                if (if from_hole { self.hole[c] } else { self.known[c] }) && self.cloudiness[c] < 0.1 {
                    sum.iter_mut().zip(&self.small[c * 3..c * 3 + 3]).for_each(|(a, v)| *a += v);
                    n += 1;
                }
            }
        }
        (n > 0).then(|| sum.map(|v| v / n as f32))
    }

    /// The hole's clear sky around cells `r`, looked for farther out (by the rect's size, twice)
    /// when the fill there is all mush; then the picture's sky there.
    fn sky_around(&self, (x0, y0, x1, y1): CellRect) -> Option<[f32; 3]> {
        let (rw, rh) = (x1 - x0, y1 - y0);
        (0..3)
            .find_map(|k| self.mean_sky((x0.saturating_sub(k * rw), y0.saturating_sub(k * rh), x1 + k * rw, y1 + k * rh), true))
            .or_else(|| self.mean_sky((x0.saturating_sub(2 * rw), y0.saturating_sub(2 * rh), x1 + 2 * rw, y1 + 2 * rh), false))
    }

    /// Each way cloud `id` (cells within `b`) is cut by a margin: the way into the margin (one of
    /// the four), and the cells along the cut (end exclusive). A way is left out when the hole
    /// there is inside the picture (the fill finishes a cloud there), when the cut is shorter than
    /// [`MIN_CAP_CELLS`], or when the edge only grazes the cloud ([`MIN_CUT_SHARE`]). A cloud cut
    /// on two sides (the corner of a panorama) goes on past both.
    fn cut_sides(&self, ids: &[u32], id: u32, b: CellRect) -> Vec<(Way, CellRect)> {
        const WAYS: [Way; 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        let (lw, lh) = (self.lw as i32, self.lh as i32);
        let off = |c: usize, (dx, dy): Way| -> Option<usize> {
            let (x, y) = ((c % self.lw) as i32 + dx, (c / self.lw) as i32 + dy);
            (x >= 0 && y >= 0 && x < lw && y < lh).then(|| (y * lw + x) as usize)
        };
        let cells: Vec<usize> = (b.1..b.3).flat_map(|y| (b.0..b.2).map(move |x| y * self.lw + x)).filter(|&c| ids[c] == id).collect();
        let mut sides = Vec::new();
        for way in WAYS {
            let cut: Vec<usize> = cells.iter().copied().filter(|&c| off(c, way).is_some_and(|n| !self.known[n])).collect();
            if cut.len() < MIN_CAP_CELLS {
                continue;
            }
            let mut seg = (usize::MAX, usize::MAX, 0usize, 0usize);
            for &c in &cut {
                let (x, y) = (c % self.lw, c / self.lw);
                seg = (seg.0.min(x), seg.1.min(y), seg.2.max(x + 1), seg.3.max(y + 1));
            }
            // The cloud's width a few cells in from the cut, across the way.
            let inner = cut.iter().filter(|&&c| off(c, (-way.0 * INWARD, -way.1 * INWARD)).is_some_and(|n| ids[n] == id)).count();
            let across = if way.0 != 0 {
                let x = (seg.0 + seg.2) as i32 / 2 - way.0 * INWARD;
                (b.1..b.3).filter(|&y| x >= 0 && x < lw && ids[y * self.lw + x as usize] == id).count()
            } else {
                let y = (seg.1 + seg.3) as i32 / 2 - way.1 * INWARD;
                (b.0..b.2).filter(|&x| y >= 0 && y < lh && ids[y as usize * self.lw + x] == id).count()
            };
            if inner < MIN_CAP_CELLS || (cut.len() as f32) < MIN_CUT_SHARE * across as f32 {
                continue;
            }
            // Out from the cut's middle: the hole runs to the border (a margin), or meets the picture again.
            let mut at = ((seg.1 + seg.3) / 2) * self.lw + (seg.0 + seg.2) / 2;
            let (mut in_hole, mut inside) = (false, false);
            while let Some(n) = off(at, way) {
                if self.known[n] && in_hole {
                    inside = true;
                    break;
                }
                in_hole |= !self.known[n];
                at = n;
            }
            if in_hole && !inside {
                sides.push((way, seg));
            }
        }
        sides
    }
}

/// Stamps clouds into the filled sky of `img` (`w` × `h` by `ch` channels, RGB first; `px` its
/// pixels, the hole's filled) above `horizon_at` (a row per column), keeping `edge` px clear of
/// the picture. `seed` fixes the choices. Returns where the clouds went in (px, end exclusive).
pub(super) fn stamp(img: &mut [f32], px: &[Px], (w, h, ch): (usize, usize, usize), horizon_at: impl Fn(i32) -> i32, edge: usize, seed: u64) -> Vec<[usize; 4]> {
    let mut stamped = Vec::new();
    if ch < 3 || w < 4 || h < 4 || img.len() < w * h * ch || px.len() < w * h {
        return stamped;
    }
    let f = w.div_ceil(WORK_SIDE).max(1);
    let (lw, lh) = (w.div_ceil(f), h.div_ceil(f));
    let top: Vec<i32> = (0..w).map(|x| horizon_at(x as i32).clamp(0, h as i32)).collect();
    // The reduced picture: each cell's mean colour, and whether it is all picture or all hole.
    let mut small = vec![0.0f32; lw * lh * 3];
    let mut known = vec![false; lw * lh];
    let mut hole = vec![false; lw * lh];
    for cy in 0..lh {
        for cx in 0..lw {
            let (mut sum, mut n, mut k, mut o) = ([0.0f32; 3], 0usize, 0usize, 0usize);
            for y in cy * f..((cy + 1) * f).min(h) {
                for x in cx * f..((cx + 1) * f).min(w) {
                    let i = y * w + x;
                    sum.iter_mut().zip(&img[i * ch..i * ch + 3]).for_each(|(a, v)| *a += v);
                    n += 1;
                    match px[i] {
                        Px::Source | Px::Known => k += 1,
                        Px::Hole => o += 1,
                        _ => {}
                    }
                }
            }
            let c = cy * lw + cx;
            small[c * 3..c * 3 + 3].iter_mut().zip(sum).for_each(|(a, v)| *a = v / n.max(1) as f32);
            known[c] = k == n;
            hole[c] = o == n;
        }
    }
    // Cell `c`'s height above the horizon, in full rows (negative below it).
    let height = |c: usize| {
        let (cx, cy) = (c % lw, c / lw);
        let x = (cx * f + f / 2).min(w - 1);
        top[x] as f32 - (cy * f + f / 2) as f32
    };
    // Sky and cloud told apart on the known sky well clear of the horizon.
    let clear = (2 * MARGIN * f) as f32;
    let sky_cells: Vec<usize> = (0..lw * lh).filter(|&c| known[c] && height(c) > clear).collect();
    let Some(split) = Split::of(&small, 3, &sky_cells) else { return stamped };
    let cloudiness: Vec<f32> = (0..lw * lh).map(|c| split.cloudiness(&small, 3, c)).collect();
    // The known clouds whole: inside the picture, not cut by the hole or the border.
    let cloud_mask: Vec<bool> = (0..lw * lh).map(|c| known[c] && height(c) > clear && cloudiness[c] > 0.5).collect();
    // Eight ways: parts of a cloud that touch only at a corner are one cloud, not two that a stamp of either cut
    // apart along a straight diagonal.
    let (ids, sizes) = label(&cloud_mask, lw, lh, true);
    let mut bounds = vec![(usize::MAX, usize::MAX, 0usize, 0usize); sizes.len()];
    let mut cut = vec![false; sizes.len()];
    for (c, &id) in ids.iter().enumerate() {
        if id == NONE {
            continue;
        }
        let (cx, cy) = (c % lw, c / lw);
        let b = &mut bounds[id as usize];
        *b = (b.0.min(cx), b.1.min(cy), b.2.max(cx + 1), b.3.max(cy + 1));
        let border = cx == 0 || cy == 0 || cx + 1 == lw || cy + 1 == lh;
        // Every way, corners too: a stamp takes its cloud's pixels a cell out every way, so a cloud the hole touched
        // only at a corner was copied with a piece of the hole's fill, cut along the hole's edge.
        let by_hole = (cy.saturating_sub(1)..=(cy + 1).min(lh - 1)).any(|ny| (cx.saturating_sub(1)..=(cx + 1).min(lw - 1)).any(|nx| !known[ny * lw + nx]));
        if border || by_hole {
            cut[id as usize] = true;
        }
    }
    // Each component's mean colour: a cloud is near grey; a lens flare (a green or magenta disc)
    // is bright enough to pass for one but is coloured, and stamped about the sky it read as one.
    let mut colour = vec![[0.0f32; 4]; sizes.len()];
    for (c, &id) in ids.iter().enumerate() {
        if id != NONE {
            let m = &mut colour[id as usize];
            for (a, v) in m.iter_mut().zip(&small[c * 3..c * 3 + 3]) {
                *a += v;
            }
            m[3] += 1.0;
        }
    }
    let grey = |k: usize| {
        let m = colour[k];
        let n = m[3].max(1.0);
        let (r, g, b) = (m[0] / n, m[1] / n, m[2] / n);
        (r.max(g).max(b) - r.min(g).min(b)) <= MAX_CHROMA * r.max(g).max(b).max(1e-3)
    };
    let lum = |k: usize| {
        let m = colour[k];
        (m[0] + m[1] + m[2]) / (3.0 * m[3].max(1.0))
    };
    // A cloud lies over its sky as a grey would: its colour is the sky's mixed toward one grey. A
    // pale flare can pass for grey by its mean, but it adds a tint (most often green) that no
    // such mix gives.
    let mixed = |k: usize| {
        let m = colour[k];
        let n = m[3].max(1.0);
        let mean = [m[0] / n, m[1] / n, m[2] / n];
        let b = bounds[k];
        let (mut sky, mut s) = ([0.0f32; 3], 0usize);
        for cy in b.1.saturating_sub(MARGIN)..(b.3 + MARGIN).min(lh) {
            for cx in b.0.saturating_sub(MARGIN)..(b.2 + MARGIN).min(lw) {
                let c = cy * lw + cx;
                if known[c] && cloudiness[c] < 0.1 {
                    sky.iter_mut().zip(&small[c * 3..c * 3 + 3]).for_each(|(a, v)| *a += v);
                    s += 1;
                }
            }
        }
        if s == 0 {
            return true;
        }
        let sky = sky.map(|v| v / s as f32);
        tinted(mean, sky) <= MAX_TINT
    };
    let mut clouds: Vec<Cloud> = (0..sizes.len())
        .filter(|&k| !cut[k] && sizes[k] >= MIN_CELLS && ((bounds[k].2 - bounds[k].0) as f32) <= MAX_WIDTH_SHARE * lw as f32 && grey(k) && mixed(k))
        .map(|k| {
            let b = bounds[k];
            let mid = ((b.1 + b.3) / 2) * lw + (b.0 + b.2) / 2;
            Cloud { bounds: b, id: k as u32, height: height(mid).max(1.0), uses: 0, lum: lum(k) }
        })
        .collect();
    if clouds.is_empty() {
        return stamped;
    }
    let mut rng = Rng::new(seed ^ 0xC10D_5EED);
    // How far each cell is from the picture's clear sky (cells of the picture above the horizon
    // that are not cloud).
    let keep = edge.div_ceil(f).max(AWAY);
    let clear_sky: Vec<bool> = (0..lw * lh).map(|c| known[c] && height(c) > 0.0 && cloudiness[c] < 0.5).collect();
    let from_clear = steps_from(&clear_sky, lw, lh, keep);
    let fade: Vec<f32> = from_clear.iter().map(|&d| smooth((d as f32 - 1.0) / (keep as f32 - 1.0).max(1.0))).collect();
    let cells = Cells { f, lw, lh, small: &small, known: &known, hole: &hole, cloudiness: &cloudiness, top: &top, dims: (w, h, ch), fade: &fade };
    // Clouds the picture's edge cuts along a margin go on past it first.
    let cut_clouds: Vec<CutCloud> = (0..sizes.len())
        .filter(|&k| cut[k] && sizes[k] >= MIN_CELLS && grey(k) && mixed(k))
        .map(|k| CutCloud { id: k as u32, cells: bounds[k], lum: lum(k) })
        .collect();
    let capped =
        if super::debug::left_out(super::SkyStage::CloudCaps) { Vec::new() } else { caps(img, px, &cells, (&split, &ids), &cut_clouds, &mut clouds, &mut rng) };
    // Where stamps may go: filled sky clear of the horizon and well away from the picture's clear
    // sky (a stamp there met it in a flat cut, a cloud where the picture has blue sky). Beside the
    // picture's cloud a stamp may come up to the picture: a strip beside cut clouds is seeded with
    // whole clouds instead of only the cut clouds drawn on, which ended in straight edges. What
    // the fill put there is drawn over: it was often cloud-like mush, and leaving room only where
    // the fill was clear sky left none.
    let mut free: Vec<bool> = (0..lw * lh).map(|c| hole[c] && from_clear[c] >= keep && height(c) > clear).collect();
    for &(dx0, dy0, cw, chh) in &capped {
        take(&mut free, (dx0, dy0, cw, chh), lw, lh);
        stamped.push([dx0 * f, dy0 * f, ((dx0 + cw) * f).min(w), ((dy0 + chh) * f).min(h)]);
    }
    let room: Vec<usize> = (0..lw * lh).filter(|&c| free[c]).collect();
    // With the probe's say, a stamp may reach over the picture where the picture is cloud too: only its hole part
    // is drawn, going on from the picture's cloud and fading out toward anything else, so a strip beside the
    // picture's clouds takes clouds the size of theirs and not only ones that fit in the strip.
    let reach = super::debug::stamps_reach_picture();
    let joinable: Vec<bool> = (0..lw * lh).map(|c| !hole[c] && height(c) > clear && cloudiness[c] > 0.5).collect();
    let reach_join = reach.then(|| cap_matte(&known, |c| joinable[c], lw, lh));
    if room.is_empty() {
        return stamped;
    }
    // As much cloud as the known sky has, by share of the room.
    let share = cloud_mask.iter().filter(|c| **c).count() as f32 / sky_cells.len().max(1) as f32;
    let mut wanted = share * room.len() as f32 * super::debug::cloud_amount();
    let mean_cells = clouds.iter().map(|c| sizes[c.id as usize] as f32).sum::<f32>() / clouds.len() as f32;
    let tries = TRIES * ((wanted / mean_cells.max(1.0)).ceil().max(0.0) as usize + 1);
    let unit = |rng: &mut Rng| (rng.next() >> 11) as f32 / (1u64 << 53) as f32;
    let mut last = NONE;
    for _ in 0..tries {
        if wanted <= 0.0 {
            break;
        }
        let at = room[(rng.next() % room.len() as u64) as usize];
        if !free[at] {
            continue;
        }
        let here = height(at).max(1.0);
        // A cloud from about this height (a nearer one's scale fits better), not the last one.
        let pick = (0..clouds.len()).filter(|&k| clouds[k].uses < MAX_USES && clouds[k].id != last).min_by(|&a, &b| {
            let off = |k: usize| (clouds[k].height / here).ln().abs() + 0.3 * unit(&mut Rng::new(seed ^ (k as u64) ^ (at as u64)));
            off(a).total_cmp(&off(b))
        });
        let Some(k) = pick else { break };
        let cloud = clouds[k];
        let scale = (here / cloud.height).clamp(SCALE_RANGE.0, SCALE_RANGE.1) * (1.0 + SCALE_JITTER * (2.0 * unit(&mut rng) - 1.0));
        let mirror = rng.next() & 1 == 1;
        let light = 1.0 + LIGHT_JITTER * (2.0 * unit(&mut rng) - 1.0);
        // The cloud with its margin, scaled, centred on `at`.
        let (b0, b1, b2, b3) = cloud.bounds;
        let (sx0, sy0, sx1, sy1) = (b0.saturating_sub(MARGIN), b1.saturating_sub(MARGIN), (b2 + MARGIN).min(lw), (b3 + MARGIN).min(lh));
        // Lower in the sky a cloud is farther off and seen more edge-on: flatter for its width
        // (and taller moved higher).
        let tall = scale * flatten(here / cloud.height);
        let (cw, chh) = (((sx1 - sx0) as f32 * scale).round() as usize, ((sy1 - sy0) as f32 * tall).round() as usize);
        let (ax, ay) = (at % lw, at / lw);
        if cw < 2 || chh < 2 || ax < cw / 2 || ay < chh / 2 || ax - cw / 2 + cw > lw || ay - chh / 2 + chh > lh {
            continue;
        }
        let (dx0, dy0) = (ax - cw / 2, ay - chh / 2);
        let fits = if reach {
            let (mut open, mut blocked) = (0usize, false);
            for c in (dy0..dy0 + chh).flat_map(|y| (dx0..dx0 + cw).map(move |x| y * lw + x)) {
                if free[c] {
                    open += 1;
                } else if !joinable[c] {
                    blocked = true;
                    break;
                }
            }
            !blocked && open as f32 >= REACH_FREE_SHARE * (cw * chh) as f32
        } else {
            (dy0..dy0 + chh).all(|y| (dx0..dx0 + cw).all(|x| free[y * lw + x]))
        };
        if !fits {
            continue;
        }
        // The skies around the cloud where it is and where it goes: the stamp takes the new one's
        // light (from farther round when the fill under it is all mush, as beside cut clouds).
        let (Some(from_sky), Some(to_sky)) = (cells.mean_sky((sx0, sy0, sx1, sy1), false), cells.sky_around((dx0, dy0, dx0 + cw, dy0 + chh))) else { continue };
        let one = Stamp { id: cloud.id, src: (sx0, sy0, sx1, sy1), dst: (dx0, dy0, cw, chh), mirror, light, skies: (from_sky, to_sky) };
        draw(img, px, (w, h, ch), f, (&split, &ids), (&fade, reach_join.as_deref()), &one);
        take(&mut free, (dx0, dy0, cw, chh), lw, lh);
        clouds[k].uses += 1;
        last = cloud.id;
        wanted -= sizes[cloud.id as usize] as f32 * scale * scale;
        stamped.push([dx0 * f, dy0 * f, ((dx0 + cw) * f).min(w), ((dy0 + chh) * f).min(h)]);
    }
    stamped
}

/// Marks cells `dx0..dx0 + cw` × `dy0..dy0 + chh` taken in `free` (`lw` × `lh`), with a margin
/// before the next stamp.
fn take(free: &mut [bool], (dx0, dy0, cw, chh): CellRect, lw: usize, lh: usize) {
    for y in dy0.saturating_sub(MARGIN)..(dy0 + chh + MARGIN).min(lh) {
        for x in dx0.saturating_sub(MARGIN)..(dx0 + cw + MARGIN).min(lw) {
            free[y * lw + x] = false;
        }
    }
}

/// Lays a whole cloud of the picture (from `library`) over each cloud of `cut` (label, cells, mean
/// brightness) that the picture's edge cuts along a margin, so it goes on past the edge with an
/// outline of its own (a mirror image of the cut cloud read as one). The cloud is one about as
/// high and as bright, sized to the cut and set mostly in the margin; only hole pixels are drawn.
/// Returns where each went (cells: origin and size).
fn caps(img: &mut [f32], px: &[Px], cells: &Cells, (split, ids): (&Split, &[u32]), cut: &[CutCloud], library: &mut [Cloud], rng: &mut Rng) -> Vec<CellRect> {
    let (lw, lh) = (cells.lw, cells.lh);
    let mut placed = Vec::new();
    for &CutCloud { id, cells: b, lum } in cut {
        let join = cap_matte(cells.known, |c| ids.get(c) == Some(&id), lw, lh);
        for (way, seg) in cells.cut_sides(ids, id, b) {
            let along = if way.0 != 0 { seg.3 - seg.1 } else { seg.2 - seg.0 };
            if along < MIN_CAP_CELLS {
                continue;
            }
            let (mx, my) = ((seg.0 + seg.2) / 2, (seg.1 + seg.3) / 2);
            let here = cells.height(my * lw + mx).max(1.0);
            let fit = |c: &Cloud| (c.height / here).ln().abs() + 4.0 * (c.lum - lum).abs();
            let Some(k) = (0..library.len()).filter(|&k| library[k].uses <= MAX_USES).min_by(|&a, &b| fit(&library[a]).total_cmp(&fit(&library[b]))) else {
                return placed;
            };
            let cloud = library[k];
            if (cloud.lum - lum).abs() > CAP_LUM_GAP {
                continue;
            }
            let (b0, b1, b2, b3) = cloud.bounds;
            let src = (b0.saturating_sub(MARGIN), b1.saturating_sub(MARGIN), (b2 + MARGIN).min(lw), (b3 + MARGIN).min(lh));
            let extent = (if way.0 != 0 { b3 - b1 } else { b2 - b0 }).max(1);
            let scale = (along as f32 * CAP_COVER / extent as f32).clamp(CAP_SCALE.0, CAP_SCALE.1);
            let (cw, chh) = (((src.2 - src.0) as f32 * scale).round() as usize, ((src.3 - src.1) as f32 * scale).round() as usize);
            if cw < 2 || chh < 2 || cw > lw || chh > lh {
                continue;
            }
            // The cut's middle moved into the margin by part of the cloud's depth that way.
            let depth = (if way.0 != 0 { cw } else { chh }) as f32;
            let (cx, cy) = (mx as f32 + way.0 as f32 * CAP_INTO * depth, my as f32 + way.1 as f32 * CAP_INTO * depth);
            let dx0 = (cx - cw as f32 / 2.0).round().clamp(0.0, (lw - cw) as f32) as usize;
            let dy0 = (cy - chh as f32 / 2.0).round().clamp(0.0, (lh - chh) as f32) as usize;
            let (Some(from_sky), Some(to_sky)) = (cells.mean_sky(src, false), cells.sky_around((dx0, dy0, dx0 + cw, dy0 + chh))) else { continue };
            let one = Stamp { id: cloud.id, src, dst: (dx0, dy0, cw, chh), mirror: rng.next() & 1 == 1, light: 1.0, skies: (from_sky, to_sky) };
            draw(img, px, cells.dims, cells.f, (split, ids), (cells.fade, Some(&join)), &one);
            library[k].uses += 1;
            placed.push((dx0, dy0, cw, chh));
        }
    }
    placed
}

/// Per cell of the reduced picture (`lw` × `lh`, picture where `known`), how much a cloud laid against the picture
/// may cover: 1 where the nearest picture `joins` it (a cap's own cloud, or any cloud for a stamp reaching the
/// picture), and toward picture that is anything else rising from 0 beside it to 1 [`CAP_FADE`] cells off. Only
/// hole pixels are drawn, so a cloud reaching past where it joins ended there in a straight line, the edge's own,
/// wherever the picture beside it was sky.
pub(super) fn cap_matte(known: &[bool], joins: impl Fn(usize) -> bool, lw: usize, lh: usize) -> Vec<f32> {
    let mut steps = vec![usize::MAX; lw * lh];
    let mut from_cloud = vec![false; lw * lh];
    let mut queue = std::collections::VecDeque::new();
    for (c, _) in known.iter().enumerate().filter(|(_, k)| **k) {
        steps[c] = 0;
        from_cloud[c] = joins(c);
        queue.push_back(c);
    }
    while let Some(c) = queue.pop_front() {
        let next = steps[c] + 1;
        if next >= CAP_FADE {
            continue;
        }
        let (cx, cy) = (c % lw, c / lw);
        for ny in cy.saturating_sub(1)..=(cy + 1).min(lh - 1) {
            for nx in cx.saturating_sub(1)..=(cx + 1).min(lw - 1) {
                let n = ny * lw + nx;
                if steps[n] > next {
                    steps[n] = next;
                    from_cloud[n] = from_cloud[c];
                    queue.push_back(n);
                } else if steps[n] == next && from_cloud[c] {
                    // As near the cloud as other picture: the cap goes on there (it is still queued, so this carries on).
                    from_cloud[n] = true;
                }
            }
        }
    }
    steps.iter().zip(&from_cloud).map(|(&d, &cloud)| if cloud || d >= CAP_FADE { 1.0 } else { smooth(d as f32 / CAP_FADE as f32) }).collect()
}

/// A cloud's height scaled on top of its size when it moves to `ratio` times its height above the
/// horizon: lower is flatter, higher taller, within [`FLATTEN_RANGE`].
fn flatten(ratio: f32) -> f32 {
    ratio.max(1e-3).powf(FLATTEN_POWER).clamp(FLATTEN_RANGE.0, FLATTEN_RANGE.1)
}

/// How far `mean` is from `sky` mixed toward some grey, over how far it moved from the sky: 0 for
/// a cloud's grey over its sky; a green flare over a blue sky comes out high. A green-led colour
/// (green above red and blue) counts as tinted, since no cloud over a blue sky is one.
pub(super) fn tinted(mean: [f32; 3], sky: [f32; 3]) -> f32 {
    let d = [mean[0] - sky[0], mean[1] - sky[1], mean[2] - sky[2]];
    let size = d.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    if size < 0.02 {
        return 0.0;
    }
    if mean[1] > mean[0] + 0.01 && mean[1] > mean[2] + 0.01 && sky[1] <= sky[2] {
        return 1.0;
    }
    // mean = sky + a·(grey − sky), so d + a·sky is the same in every channel (a·grey).
    let spread = |a: f32| {
        let v = [d[0] + a * sky[0], d[1] + a * sky[1], d[2] + a * sky[2]];
        v.iter().fold(f32::MIN, |m, x| m.max(*x)) - v.iter().fold(f32::MAX, |m, x| m.min(*x))
    };
    (0..=20).map(|i| spread(i as f32 / 20.0)).fold(f32::MAX, f32::min) / size
}

/// Draws `stamp` at full size, `f` px a cell of the reduced picture whose cloud labels are `ids`.
/// Its matte is its cloudiness (by `split`), faded out over a cell past the cloud's own cells (so
/// a neighbouring cloud in the margin stays behind), over the stamp's border, and by `fade` (per
/// cell, smoothed between cell centres) toward the picture's clear sky, and by `join` (the same way) if given.
fn draw(
    img: &mut [f32],
    px: &[Px],
    (w, h, ch): (usize, usize, usize),
    f: usize,
    (split, ids): (&Split, &[u32]),
    (fade, join): (&[f32], Option<&[f32]>),
    stamp: &Stamp,
) {
    let Stamp { id, src, dst, mirror, light, skies } = *stamp;
    let (lw, lh) = (w.div_ceil(f), h.div_ceil(f));
    let (sx0, sy0, sx1, sy1) = (src.0 * f, src.1 * f, (src.2 * f).min(w), (src.3 * f).min(h));
    let (dx0, dy0, dw, dh) = (dst.0 * f, dst.1 * f, (dst.2 * f).min(w - dst.0 * f), (dst.3 * f).min(h - dst.1 * f));
    let (sw, sh) = ((sx1 - sx0) as f32, (sy1 - sy0) as f32);
    // How much a source pixel belongs to the cloud: 1 in its cells, falling to 0 a cell out.
    let belongs = |x: f32, y: f32| -> f32 {
        let (cx, cy) = ((x / f as f32) as usize, (y / f as f32) as usize);
        let mut best = 2.0f32;
        for ny in cy.saturating_sub(1)..=(cy + 1) {
            for nx in cx.saturating_sub(1)..=(cx + 1) {
                if ids.get(ny * lw + nx) == Some(&id) {
                    let ddx = (x - ((nx * f) as f32 + 0.5 * f as f32)).abs() / f as f32;
                    let ddy = (y - ((ny * f) as f32 + 0.5 * f as f32)).abs() / f as f32;
                    best = best.min((ddx.max(ddy) - 0.5).max(0.0));
                }
            }
        }
        (1.0 - best).clamp(0.0, 1.0)
    };
    let mut pixel = [0.0f32; 8];
    for oy in 0..dh {
        let y = dy0 + oy;
        let v = (oy as f32 + 0.5) / dh as f32;
        let sy = sy0 as f32 + v * sh;
        for ox in 0..dw {
            let x = dx0 + ox;
            let i = y * w + x;
            if px[i] != Px::Hole {
                continue;
            }
            let u = (ox as f32 + 0.5) / dw as f32;
            let sx = sx0 as f32 + if mirror { 1.0 - u } else { u } * sw;
            let edge = (u.min(1.0 - u).min(v.min(1.0 - v)) * 8.0).min(1.0) * between(fade, lw, lh, f, x, y) * join.map_or(1.0, |j| between(j, lw, lh, f, x, y));
            if edge <= 0.0 {
                continue;
            }
            // Only the picture is copied, never what the fill put in a hole beside the cloud.
            let si = (sy as usize).min(h - 1) * w + (sx as usize).min(w - 1);
            if !matches!(px[si], Px::Source | Px::Known) {
                continue;
            }
            sample(img, (w, h, ch), (sx, sy), &mut pixel);
            let a = split.cloudiness(&pixel, ch.min(8), 0) * belongs(sx, sy) * edge;
            if a <= 0.0 {
                continue;
            }
            for c in 0..3 {
                let cloud = skies.1[c] + (pixel[c] - skies.0[c]) * light;
                let o = &mut img[i * ch + c];
                *o += (cloud - *o) * a;
            }
        }
    }
}

/// The first channels (up to 8) of `img` (`w` × `h`, `ch` channels) at (`x`, `y`) px, between the pixels' middles:
/// a cloud scaled up is drawn smooth, not in blocks of its source pixels.
fn sample(img: &[f32], (w, h, ch): (usize, usize, usize), (x, y): (f32, f32), out: &mut [f32; 8]) {
    let (fx, fy) = ((x - 0.5).clamp(0.0, (w - 1) as f32), (y - 0.5).clamp(0.0, (h - 1) as f32));
    let (x0, y0) = (fx as usize, fy as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    let n = ch.min(8);
    for (c, o) in out[..n].iter_mut().enumerate() {
        let at = |x: usize, y: usize| img[(y * w + x) * ch + c];
        *o = (at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx) * (1.0 - ty) + (at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx) * ty;
    }
}

/// Smoothstep of `t` clamped to 0..=1.
fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Steps (eight ways) from each of `lw` × `lh` cells to the nearest one set in `from`, up to `most`
/// (and `most` where none is nearer).
fn steps_from(from: &[bool], lw: usize, lh: usize, most: usize) -> Vec<usize> {
    let mut d = vec![most; lw * lh];
    let mut queue = std::collections::VecDeque::new();
    for (c, _) in from.iter().enumerate().filter(|(_, s)| **s) {
        d[c] = 0;
        queue.push_back(c);
    }
    while let Some(c) = queue.pop_front() {
        let next = d[c] + 1;
        if next >= most {
            continue;
        }
        let (cx, cy) = (c % lw, c / lw);
        for ny in cy.saturating_sub(1)..=(cy + 1).min(lh - 1) {
            for nx in cx.saturating_sub(1)..=(cx + 1).min(lw - 1) {
                let n = ny * lw + nx;
                if d[n] > next {
                    d[n] = next;
                    queue.push_back(n);
                }
            }
        }
    }
    d
}

/// `field` (one value a cell of `f` px, `lw` × `lh`) at pixel (`x`, `y`), between the cells' middles.
fn between(field: &[f32], lw: usize, lh: usize, f: usize, x: usize, y: usize) -> f32 {
    let fx = ((x as f32 + 0.5) / f as f32 - 0.5).max(0.0);
    let fy = ((y as f32 + 0.5) / f as f32 - 0.5).max(0.0);
    let (ix, iy) = ((fx as usize).min(lw - 1), (fy as usize).min(lh - 1));
    let (jx, jy) = ((ix + 1).min(lw - 1), (iy + 1).min(lh - 1));
    let (tx, ty) = ((fx - ix as f32).clamp(0.0, 1.0), (fy - iy as f32).clamp(0.0, 1.0));
    let at = |x: usize, y: usize| field[y * lw + x];
    (at(ix, iy) * (1.0 - tx) + at(jx, iy) * tx) * (1.0 - ty) + (at(ix, jy) * (1.0 - tx) + at(jx, jy) * tx) * ty
}
