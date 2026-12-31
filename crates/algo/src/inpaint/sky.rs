//! Clouds at the hole's edge, for a nearby fill at the same depth: a cloud the edge cuts goes
//! on into the hole (it copies cloud there), and where the edge is sky the fill is sky, with no
//! new cloud copied in (a cloud's top grazing the border got a slab of cloud above it, copied up
//! from the cloud itself).
//!
//! Made to hold for any sky, not one picture: sky and cloud are told apart per picture by
//! brightness and colour strength together (a grey cloud, a hazy or a lake-reflected sky), each
//! hole pixel follows the part of the edge nearest it (not a fixed box, which reached past a cut
//! cloud), and an overcast or mostly cloudy sky, or one without a clear split, has no rule.

use super::common::Px;
use std::collections::VecDeque;

/// Sky and cloud are told apart when their means lie this many pooled standard deviations apart.
const SPLIT: f32 = 1.5;
/// No rule when cloud covers more than this share of the known sky (the sky's own gaps are too
/// small to copy from: they came out as streaks of blue), or less than [`MIN_CLOUD`].
const MAX_CLOUD: f32 = 0.6;
const MIN_CLOUD: f32 = 0.01;
/// The rule needs at least this many known sky pixels.
const MIN_SKY_PX: usize = 256;
/// Next to a cut cloud, the fill is cloud up to 1/this of the cut's length into the hole.
const DOME: u32 = 1;
/// And within this share of the cut's length of the cut's middle, so the cloud goes on as a
/// rounded body (a little fuller than a half disc on the cut), not a point: by distance through
/// the hole alone it came to a diamond's tip, and with its sides given to the sky it was a wisp.
const ROUND: f32 = 0.75;
/// A cloud is cut (and finished) when the edge runs across at least 1/this of its width; less
/// and it only grazes the border, and the fill beside it is sky.
const GRAZE: f32 = 4.0;

/// Which hole pixels copy only sky or only cloud, and which sources are cloud or lie by one.
pub(super) struct SkyRule {
    sky_only: Vec<bool>,
    near_cloud: Vec<bool>,
    /// Hole pixels finishing a cut cloud: they copy cloud.
    cloud_only: Vec<bool>,
    /// The known cloud.
    cloud: Vec<bool>,
    /// Lens flares in the known sky (and a patch around them): never copied.
    flare: Vec<bool>,
}

impl SkyRule {
    /// From the known pixels above `horizon_at` (a row per column) of `img` (`w` × `h`, `ch`
    /// channels, RGB first), `px` the level's pixels, `r` the patch radius. `None` when the sky
    /// has no clear sky/cloud split, is mostly cloud, or no hole pixel is held to sky.
    pub(super) fn new(img: &[f32], px: &[Px], w: usize, h: usize, ch: usize, horizon_at: impl Fn(i32) -> i32, r: usize) -> Option<Self> {
        if ch < 3 || w == 0 || h == 0 {
            return None;
        }
        let top: Vec<usize> = (0..w).map(|x| horizon_at(x as i32).clamp(0, h as i32) as usize).collect();
        let above = |i: usize| i / w < top[i % w];
        let known = |i: usize| matches!(px[i], Px::Source | Px::Known);
        let sky_px: Vec<usize> = (0..w * h).filter(|&i| known(i) && above(i)).collect();
        let split = Split::of(img, ch, &sky_px)?;
        let cloud: Vec<bool> = (0..w * h).map(|i| known(i) && above(i) && split.is_cloud(img, ch, i)).collect();
        // The hole's edge: known pixels beside a hole pixel.
        let beside_hole = |i: usize| {
            let (x, y) = (i % w, i / w);
            (x > 0 && px[i - 1] == Px::Hole) || (x + 1 < w && px[i + 1] == Px::Hole) || (y > 0 && px[i - w] == Px::Hole) || (y + 1 < h && px[i + w] == Px::Hole)
        };
        let edge: Vec<bool> = (0..w * h).map(|i| known(i) && above(i) && beside_hole(i)).collect();
        let cloudy = cloudy_edge(&edge, &cloud, w, h, 2 * (2 * r + 1));
        let (run, run_len) = runs(&cloudy, w, h);
        let cut = cuts(&run, &run_len, &cloud, w, h);
        let cloudy: Vec<bool> = (0..w * h).map(|i| cloudy[i] && cut[run[i] as usize]).collect();
        let centre = centres(&run, run_len.len(), w);
        let call = calls(&edge, &cloudy, &run, &run_len, &centre, px, (w, h));
        let sky_only: Vec<bool> = (0..w * h).map(|i| px[i] == Px::Hole && above(i) && call[i] == SKY).collect();
        if !sky_only.iter().any(|s| *s) {
            return None;
        }
        let near_cloud = super::levels::dilate_mask(&cloud, w, h, r + 1);
        let cloud_call: Vec<bool> = (0..w * h).map(|i| px[i] == Px::Hole && above(i) && call[i] == CLOUD).collect();
        // Where a finished cloud meets the sky the fill is free a few patches out into the sky,
        // and a patch into the cloud, so the cloud's outline is the picture's, not the line where
        // the two calls meet, while its body stays cloud.
        let m = 2 * (2 * r + 1);
        let by_cloud = super::levels::dilate_mask(&cloud_call, w, h, m);
        let by_sky = super::levels::dilate_mask(&sky_only, w, h, r + 1);
        let sky_only: Vec<bool> = sky_only.iter().zip(&by_cloud).map(|(s, c)| *s && !*c).collect();
        let cloud_only: Vec<bool> = cloud_call.iter().zip(&by_sky).map(|(c, s)| *c && !*s).collect();
        let flare = super::levels::dilate_mask(&flares(img, ch, &cloud, &sky_px, w, h), w, h, r + 1);
        Some(Self { sky_only, near_cloud, cloud_only, cloud, flare })
    }

    /// Whether target `t` may copy source `s` (`w` across).
    #[inline]
    pub(super) fn allows(&self, t: (i32, i32), s: (i32, i32), w: usize) -> bool {
        let at = |p: (i32, i32)| p.1 as usize * w + p.0 as usize;
        let (t, s) = (at(t), at(s));
        if self.flare.get(s).copied().unwrap_or(false) {
            return false;
        }
        if self.cloud_only.get(t).copied().unwrap_or(false) {
            return self.cloud.get(s).copied().unwrap_or(false);
        }
        !(self.sky_only.get(t).copied().unwrap_or(false) && self.near_cloud.get(s).copied().unwrap_or(false))
    }
}

/// A flare is at most 1/this of the known sky; a larger tinted patch is left to the sky's own
/// colours (a sunset's clouds).
const FLARE_SHARE: usize = 200;

/// The known cloud pixels (`cloud`, of `img`'s `w` × `h`, `ch` channels) that are lens flares: small
/// bright patches whose colour no grey over the clear sky gives (green over a blue sky, most
/// often). Measured against the clear sky's mean (of `sky_px`), so only a clear tint counts.
fn flares(img: &[f32], ch: usize, cloud: &[bool], sky_px: &[usize], w: usize, h: usize) -> Vec<bool> {
    let (mut sum, mut n) = ([0.0f32; 3], 0usize);
    for &i in sky_px.iter().filter(|&&i| !cloud[i]) {
        sum.iter_mut().zip(&img[i * ch..i * ch + 3]).for_each(|(a, v)| *a += v);
        n += 1;
    }
    if n == 0 {
        return vec![false; w * h];
    }
    let sky = sum.map(|v| v / n as f32);
    let (ids, sizes) = label(cloud, w, h, false);
    let mut colour = vec![[0.0f32; 4]; sizes.len()];
    for (i, &id) in ids.iter().enumerate().filter(|(_, id)| **id != NONE) {
        let m = &mut colour[id as usize];
        m.iter_mut().zip(&img[i * ch..i * ch + 3]).for_each(|(a, v)| *a += v);
        m[3] += 1.0;
    }
    let largest = (sky_px.len() / FLARE_SHARE).max(1);
    let flare: Vec<bool> = colour
        .iter()
        .zip(&sizes)
        .map(|(m, &size)| size as usize <= largest && super::clouds::tinted([m[0] / m[3], m[1] / m[3], m[2] / m[3]], sky) > 2.0 * super::clouds::MAX_TINT)
        .collect();
    ids.iter().map(|&id| id != NONE && flare[id as usize]).collect()
}

/// A hole pixel's call: copy only sky, or only cloud.
const SKY: u8 = 1;
const CLOUD: u8 = 2;
/// No run or cloud (a pixel outside them).
pub(super) const NONE: u32 = u32::MAX;

/// Sky and cloud told apart in one picture: brightness and colour strength, each scaled by its
/// spread over the known sky, split in two (k-means, k = 2).
pub(super) struct Split {
    mean: (f32, f32),
    sd: (f32, f32),
    /// The sky's mean, then the cloud's.
    sky: (f32, f32),
    cloud: (f32, f32),
}

impl Split {
    /// Brightness and colour strength: a cloud is lighter or greyer than the sky beside it.
    fn features(img: &[f32], ch: usize, i: usize) -> (f32, f32) {
        let (r, g, b) = (img[i * ch], img[i * ch + 1], img[i * ch + 2]);
        ((r + g + b) / 3.0, r.max(g).max(b) - r.min(g).min(b))
    }

    fn z(&self, img: &[f32], ch: usize, i: usize) -> (f32, f32) {
        let f = Self::features(img, ch, i);
        ((f.0 - self.mean.0) / self.sd.0, (f.1 - self.mean.1) / self.sd.1)
    }

    fn is_cloud(&self, img: &[f32], ch: usize, i: usize) -> bool {
        let p = self.z(img, ch, i);
        dist2(p, self.cloud) < dist2(p, self.sky)
    }

    /// How much pixel `i` is cloud, 0 (the sky's mean or bluer) to 1 (the cloud's or more), going
    /// smoothly from a quarter to three quarters of the way from one to the other: a cloud's soft
    /// matte, which the sky's own noise leaves at 0.
    pub(super) fn cloudiness(&self, img: &[f32], ch: usize, i: usize) -> f32 {
        let p = self.z(img, ch, i);
        let (ax, ay) = (self.cloud.0 - self.sky.0, self.cloud.1 - self.sky.1);
        let along = ((p.0 - self.sky.0) * ax + (p.1 - self.sky.1) * ay) / (ax * ax + ay * ay).max(1e-6);
        let t = ((along - 0.25) / 0.5).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// The split of the known sky pixels `sky_px`; `None` without a clear one ([`SPLIT`]), with
    /// too few pixels, or with cloud over too much or too little of the sky.
    pub(super) fn of(img: &[f32], ch: usize, sky_px: &[usize]) -> Option<Self> {
        if sky_px.len() < MIN_SKY_PX {
            return None;
        }
        let n = sky_px.len() as f32;
        let mean = sky_px.iter().fold((0.0, 0.0), |a, &i| {
            let f = Self::features(img, ch, i);
            (a.0 + f.0 / n, a.1 + f.1 / n)
        });
        let var = sky_px.iter().fold((0.0, 0.0), |a, &i| {
            let f = Self::features(img, ch, i);
            (a.0 + (f.0 - mean.0).powi(2) / n, a.1 + (f.1 - mean.1).powi(2) / n)
        });
        // Start the means at the two ends of cloudiness (lighter, greyer).
        let mut s = Split { mean, sd: (var.0.sqrt().max(1e-4), var.1.sqrt().max(1e-4)), sky: (-1.0, 1.0), cloud: (1.0, -1.0) };
        let mut clouds = 0usize;
        for _ in 0..12 {
            let (mut a, mut b) = ((0.0f32, 0.0f32, 0usize), (0.0f32, 0.0f32, 0usize));
            for &i in sky_px {
                let p = s.z(img, ch, i);
                let t = if dist2(p, s.cloud) < dist2(p, s.sky) { &mut b } else { &mut a };
                *t = (t.0 + p.0, t.1 + p.1, t.2 + 1);
            }
            if a.2 == 0 || b.2 == 0 {
                return None;
            }
            s.sky = (a.0 / a.2 as f32, a.1 / a.2 as f32);
            s.cloud = (b.0 / b.2 as f32, b.1 / b.2 as f32);
            clouds = b.2;
        }
        let cloudiness = |p: (f32, f32)| p.0 - p.1;
        if cloudiness(s.sky) > cloudiness(s.cloud) {
            std::mem::swap(&mut s.sky, &mut s.cloud);
            clouds = sky_px.len() - clouds;
        }
        // Spread within the groups, against the distance between their means.
        let within = sky_px.iter().map(|&i| {
            let p = s.z(img, ch, i);
            dist2(p, s.sky).min(dist2(p, s.cloud))
        });
        let within = (within.sum::<f32>() / n / 2.0).sqrt().max(1e-4);
        let apart = dist2(s.cloud, s.sky).sqrt();
        let share = clouds as f32 / n;
        (apart >= SPLIT * within && (MIN_CLOUD..=MAX_CLOUD).contains(&share)).then_some(s)
    }
}

fn dist2(a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)
}

/// The edge pixels whose cloud share, among the edge pixels within `k` of each, is at least half:
/// a stray pixel doesn't decide, and a cut cloud counts across its whole cut.
fn cloudy_edge(edge: &[bool], cloud: &[bool], w: usize, h: usize, k: usize) -> Vec<bool> {
    let mut sum = vec![(0u32, 0u32); (w + 1) * (h + 1)];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let (l, u, ul) = (sum[(y + 1) * (w + 1) + x], sum[y * (w + 1) + x + 1], sum[y * (w + 1) + x]);
            let e = (u32::from(edge[i]), u32::from(edge[i] && cloud[i]));
            sum[(y + 1) * (w + 1) + x + 1] = (l.0 + u.0 - ul.0 + e.0, l.1 + u.1 - ul.1 + e.1);
        }
    }
    (0..w * h)
        .map(|i| {
            if !edge[i] {
                return false;
            }
            let (x, y) = (i % w, i / w);
            let (x0, y0, x1, y1) = (x.saturating_sub(k), y.saturating_sub(k), (x + k + 1).min(w), (y + k + 1).min(h));
            let at = |x: usize, y: usize| sum[y * (w + 1) + x];
            let (a, b, c, d) = (at(x1, y1), at(x0, y1), at(x1, y0), at(x0, y0));
            let (e, cl) = (a.0 + d.0 - b.0 - c.0, a.1 + d.1 - b.1 - c.1);
            2 * cl >= e
        })
        .collect()
}

/// Labels the connected parts of `set` (`w` × `h`; 8-connected, else 4): each pixel's label
/// ([`NONE`] outside), and each label's size.
pub(super) fn label(set: &[bool], w: usize, h: usize, eight: bool) -> (Vec<u32>, Vec<u32>) {
    let mut id_of = vec![NONE; w * h];
    let mut sizes: Vec<u32> = Vec::new();
    let mut stack = Vec::new();
    let steps: &[(i32, i32)] =
        if eight { &[(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] } else { &[(0, -1), (-1, 0), (1, 0), (0, 1)] };
    for i0 in 0..w * h {
        if !set[i0] || id_of[i0] != NONE {
            continue;
        }
        let id = sizes.len() as u32;
        let mut n = 0u32;
        id_of[i0] = id;
        stack.push(i0);
        while let Some(i) = stack.pop() {
            n += 1;
            let (x, y) = (i % w, i / w);
            for &(dx, dy) in steps {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if set[j] && id_of[j] == NONE {
                    id_of[j] = id;
                    stack.push(j);
                }
            }
        }
        sizes.push(n);
    }
    (id_of, sizes)
}

/// The runs of cloudy edge (8-connected): a cut cloud's run is about the length of its cut.
fn runs(cloudy: &[bool], w: usize, h: usize) -> (Vec<u32>, Vec<u32>) {
    label(cloudy, w, h, true)
}

/// Per run, whether it cuts its cloud (the known cloud it borders, 4-connected): it runs across
/// at least 1/[`GRAZE`] of the cloud's width (a disc of its area); less, and it only grazes it.
fn cuts(run: &[u32], run_len: &[u32], cloud: &[bool], w: usize, h: usize) -> Vec<bool> {
    let (blob, blob_size) = label(cloud, w, h, false);
    let mut run_cloud = vec![0u32; run_len.len()];
    for (&ru, &bl) in run.iter().zip(&blob) {
        if ru != NONE && bl != NONE {
            let k = &mut run_cloud[ru as usize];
            *k = (*k).max(blob_size[bl as usize]);
        }
    }
    run_len.iter().zip(&run_cloud).map(|(&n, &a)| n as f32 * GRAZE >= 2.0 * (a as f32 / std::f32::consts::PI).sqrt()).collect()
}

/// Each run's middle: the mean of its pixels.
fn centres(run: &[u32], runs: usize, w: usize) -> Vec<(f32, f32)> {
    let mut sum = vec![(0.0f64, 0.0f64, 0u32); runs];
    for (i, &id) in run.iter().enumerate() {
        if id != NONE {
            let a = &mut sum[id as usize];
            *a = (a.0 + (i % w) as f64, a.1 + (i / w) as f64, a.2 + 1);
        }
    }
    sum.iter().map(|a| if a.2 == 0 { (0.0, 0.0) } else { ((a.0 / f64::from(a.2)) as f32, (a.1 / f64::from(a.2)) as f32) }).collect()
}

/// Each hole pixel takes the nearest edge pixel's call (breadth first through the hole). Next to
/// a cut cloud it copies cloud, within the cut's length of the edge ([`DOME`]) and of the cut's
/// middle ([`ROUND`]), so the cloud goes on past the border as a body; farther in, sky.
fn calls(edge: &[bool], cloudy: &[bool], run: &[u32], run_len: &[u32], centre: &[(f32, f32)], px: &[Px], (w, h): (usize, usize)) -> Vec<u8> {
    let mut call = vec![0u8; w * h];
    let mut from = vec![(NONE, 0u32); w * h];
    let mut queue = VecDeque::new();
    for i in (0..w * h).filter(|&i| edge[i]) {
        call[i] = if cloudy[i] { CLOUD } else { SKY };
        from[i] = (run[i], 0);
        queue.push_back(i);
    }
    while let Some(i) = queue.pop_front() {
        let (x, y) = (i % w, i / w);
        let (id, d) = from[i];
        let cloud_on = call[i] == CLOUD && id != NONE && DOME * (d + 1) <= run_len[id as usize];
        let next = [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)];
        for j in next.into_iter().flatten() {
            if px[j] == Px::Hole && call[j] == 0 {
                let round = || {
                    let (c, n) = (centre[id as usize], run_len[id as usize] as f32);
                    ((j % w) as f32 - c.0).hypot((j / w) as f32 - c.1) <= ROUND * n
                };
                call[j] = if cloud_on && round() { CLOUD } else { SKY };
                from[j] = (id, d + 1);
                queue.push_back(j);
            }
        }
    }
    call
}
