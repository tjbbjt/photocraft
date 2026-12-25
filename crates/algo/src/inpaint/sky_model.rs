//! The sky's light and colour as a smooth surface, for a nearby fill at the same depth: a sky
//! darkens or shifts in colour across a wide picture (toward the zenith, away from the sun), and a
//! copy of sky from another row or another part of the picture brings that other light with it. In
//! a wide hole with no sky in its own rows the fill had to copy from farther rows, and those copies
//! came out as blocks and smudges of the wrong tone.
//!
//! The surface is fitted to the known sky (cloud left out where it stands out from the fit) per
//! channel, in strips across the picture blended into one another (a panorama's sky changes
//! around the view, lighter toward the sun: one surface for all of it fitted none of it), each a
//! polynomial in the position, cubic in height. Above the highest known sky of a strip the surface
//! goes on with the slope it has there, a bounded way, so a fill reaching above the picture's sky
//! (the top of a panorama) takes the sky's own gradient, not a guess from copies or a polynomial
//! running away. With it a hole pixel in the sky may copy any sky
//! the surface gives the same light (not only its own rows), and a copy taken from elsewhere is
//! shifted by the difference the surface gives between there and here.

use super::common::Px;

/// Terms of a strip's surface: 1, u, v, u², uv, v², v³ (u and v the position scaled to about
/// -1..1).
const TERMS: usize = 7;
/// Strips across the picture: about two per picture height, at most this many.
const MAX_STRIPS: usize = 8;
/// The most the surface goes on changing above a strip's highest known sky, per channel.
const MAX_ABOVE: f64 = 0.12;
/// Known sky pixels the fit reads at most (an even sample of them).
const MAX_SAMPLES: usize = 200_000;
/// Fewest known sky pixels for a fit.
const MIN_SAMPLES: usize = 512;
/// A pixel farther from the first fit than this many of its typical deviations (cloud, a bird, a
/// lens spot) is left out of the second.
const OUTLIER: f32 = 2.5;
/// The most a copy's tone is shifted per channel.
const MAX_SHIFT: f32 = 0.08;
/// A filled pixel farther from the surface than this (mean over RGB) is cloud: its light is left
/// as copied. Up to half this again it is evened less and less (a cloud's soft edge is left be).
const CLOUD_OFF: f32 = 0.04;
/// The sky must lie this close to the fit, typically (mean over RGB), to have a surface at all.
const MAX_TYPICAL: f32 = 0.025;

/// One strip's surface, per channel (the first three: RGB), centred at `centre` px across, and
/// the highest row of known sky it was fitted to.
#[derive(Clone, Copy)]
struct Strip {
    coef: [[f64; TERMS]; 3],
    centre: f64,
    top: f64,
}

/// The fitted surface: its strips, left to right.
pub(super) struct SkyModel {
    strips: Vec<Strip>,
    /// Scales from pixels to the surface's coordinates.
    sx: f64,
    sy: f64,
    /// The known sky pixels the fit read, and their typical distance from it (mean over RGB).
    samples: usize,
    typical: f32,
}

impl SkyModel {
    /// The fit over the known pixels of `img` (`w` × `h`, `ch` channels, RGB first) above
    /// `horizon_at` (a row per column). `None` without enough sky, with fewer than three channels,
    /// or when the fit fails.
    pub(super) fn fit(img: &[f32], px: &[Px], w: usize, h: usize, ch: usize, horizon_at: impl Fn(i32) -> i32) -> Option<Self> {
        if ch < 3 || w < 2 || h < 2 {
            return None;
        }
        let top: Vec<usize> = (0..w).map(|x| horizon_at(x as i32).clamp(0, h as i32) as usize).collect();
        let sky_area: usize = top.iter().sum();
        if sky_area < MIN_SAMPLES {
            return None;
        }
        // An even sample: every `step`-th pixel along rows and columns.
        let step = ((sky_area / MAX_SAMPLES) as f64).sqrt().ceil().max(1.0) as usize;
        let mut samples: Vec<(usize, usize)> = Vec::new();
        for y in (0..h).step_by(step) {
            for x in (0..w).step_by(step) {
                if y < top[x] && matches!(px[y * w + x], Px::Source | Px::Known) {
                    samples.push((x, y));
                }
            }
        }
        // Sky only: what is clearly cloud (told from it as the sky rule does) left out before
        // fitting; haze and the sky's own range stay in. With much cloud, the fit leaned toward
        // it and its typical distance stayed above the bar.
        let at: Vec<usize> = samples.iter().map(|&(x, y)| y * w + x).collect();
        if let Some(split) = super::sky::Split::of(img, ch, &at) {
            let clear: Vec<(usize, usize)> = samples.iter().zip(&at).filter(|&(_, &i)| split.cloudiness(img, ch, i) < 0.5).map(|(s, _)| *s).collect();
            if clear.len() >= MIN_SAMPLES {
                samples = clear;
            }
        }
        if samples.len() < MIN_SAMPLES {
            return None;
        }
        let n = ((2.0 * w as f64 / h as f64).round() as usize).clamp(1, MAX_STRIPS);
        let spacing = w as f64 / n as f64;
        let strips = (0..n).map(|k| Strip { coef: [[0.0; TERMS]; 3], centre: (k as f64 + 0.5) * spacing, top: 0.0 }).collect();
        let mut model = Self { strips, sx: 2.0 / w as f64, sy: 2.0 / h as f64, samples: samples.len(), typical: 0.0 };
        let value = |x: usize, y: usize, c: usize| f64::from(img[(y * w + x) * ch + c]);
        // Each strip from the samples within a strip's width of its centre, weighed down with the
        // distance (the blend between strips weighs the same way). A strip with too little sky
        // takes its neighbour's surface.
        let solve_all = |model: &mut Self, keep: &dyn Fn(usize) -> bool| -> Option<()> {
            let n = model.strips.len();
            let mut solved = vec![false; n];
            for (k, done) in solved.iter_mut().enumerate() {
                let centre = model.strips[k].centre;
                let reach = if n == 1 { f64::INFINITY } else { spacing };
                let mut ata = [[[0.0f64; TERMS]; TERMS]; 3];
                let mut atb = [[0.0f64; TERMS]; 3];
                let (mut count, mut top) = (0usize, f64::INFINITY);
                for (i, &(x, y)) in samples.iter().enumerate() {
                    let d = (x as f64 + 0.5 - centre).abs();
                    if !keep(i) || d >= reach {
                        continue;
                    }
                    let wt = if n == 1 { 1.0 } else { 1.0 - d / reach };
                    let t = model.terms(x as f64, y as f64);
                    for c in 0..3 {
                        let v = value(x, y, c);
                        for ((row, rhs), ta) in ata[c].iter_mut().zip(atb[c].iter_mut()).zip(t) {
                            *rhs += wt * ta * v;
                            for (cell, tb) in row.iter_mut().zip(t) {
                                *cell += wt * ta * tb;
                            }
                        }
                    }
                    count += 1;
                    top = top.min(y as f64 + 0.5);
                }
                if count < MIN_SAMPLES / n.max(1) {
                    continue;
                }
                let Some(coef) = (0..3).map(|c| solve(ata[c], atb[c])).collect::<Option<Vec<_>>>() else { continue };
                model.strips[k].coef = [coef[0], coef[1], coef[2]];
                model.strips[k].top = top;
                *done = true;
            }
            // Strips without a surface of their own take the nearest one's.
            solved.iter().position(|s| *s)?;
            let own: Vec<usize> = (0..n).filter(|&j| solved[j]).collect();
            for k in (0..n).filter(|&k| !solved[k]) {
                let near = own.iter().copied().min_by_key(|&j| j.abs_diff(k)).unwrap_or(k);
                let (coef, top) = (model.strips[near].coef, model.strips[near].top);
                model.strips[k].coef = coef;
                model.strips[k].top = top;
            }
            Some(())
        };
        solve_all(&mut model, &|_| true)?;
        // Leave out what stands out from the first fit (cloud is lighter and greyer than sky).
        let off: Vec<f32> =
            samples.iter().map(|&(x, y)| (0..3).map(|c| (value(x, y, c) - model.at_f64(x as f64, y as f64, c)).abs() as f32).sum::<f32>() / 3.0).collect();
        let mut sorted = off.clone();
        sorted.sort_by(f32::total_cmp);
        let typical = sorted[sorted.len() / 2].max(1e-4);
        model.typical = typical;
        let keep = |i: usize| off[i] <= OUTLIER * typical;
        if (0..samples.len()).filter(|i| keep(*i)).count() < MIN_SAMPLES {
            return Some(model);
        }
        solve_all(&mut model, &keep)?;
        // A sky the surface doesn't follow (a panorama's sky changing around the view, haze, much
        // cloud) gets no surface: evened out and matched to a loose fit, the fill came out in flat
        // blotches of the wrong tone.
        let mut kept: Vec<f32> = samples
            .iter()
            .enumerate()
            .filter(|(i, _)| keep(*i))
            .map(|(_, &(x, y))| (0..3).map(|c| (value(x, y, c) - model.at_f64(x as f64, y as f64, c)).abs() as f32).sum::<f32>() / 3.0)
            .collect();
        kept.sort_by(f32::total_cmp);
        model.typical = kept[kept.len() / 2];
        if model.typical > MAX_TYPICAL {
            eprintln!("content-aware fill sky: no smooth sky at {w}x{h} (typical distance from the fit {:.4} > {MAX_TYPICAL})", model.typical);
            return None;
        }
        Some(model)
    }

    /// Where one strip's surface hands over to the next, px across (between their centres).
    pub(super) fn strip_edges(&self) -> Vec<f64> {
        self.strips.windows(2).map(|p| 0.5 * (p[0].centre + p[1].centre)).collect()
    }

    fn terms(&self, x: f64, y: f64) -> [f64; TERMS] {
        let (u, v) = (x * self.sx - 1.0, y * self.sy - 1.0);
        [1.0, u, v, u * u, u * v, v * v, v * v * v]
    }

    /// Strip `k`'s surface at (`x`, `y`): above its highest known sky, the value there and its
    /// slope going on, by at most [`MAX_ABOVE`].
    fn strip_at(&self, k: usize, x: f64, y: f64, c: usize) -> f64 {
        let strip = &self.strips[k];
        let poly = |y: f64| -> f64 { strip.coef[c].iter().zip(self.terms(x, y)).map(|(a, b)| a * b).sum() };
        if y >= strip.top {
            return poly(y);
        }
        let step = (1.0 / self.sy).max(1.0);
        let at_top = poly(strip.top);
        let slope = (poly(strip.top + step) - at_top) / step;
        at_top + (slope * (y - strip.top)).clamp(-MAX_ABOVE, MAX_ABOVE)
    }

    fn at_f64(&self, x: f64, y: f64, c: usize) -> f64 {
        let n = self.strips.len();
        let first = self.strips[0].centre;
        let last = self.strips[n - 1].centre;
        if n == 1 || x <= first {
            return self.strip_at(0, x, y, c);
        }
        if x >= last {
            return self.strip_at(n - 1, x, y, c);
        }
        // Between two strip centres: blended linearly.
        let spacing = (last - first) / (n - 1) as f64;
        let k = (((x - first) / spacing) as usize).min(n - 2);
        let t = ((x - self.strips[k].centre) / spacing).clamp(0.0, 1.0);
        (1.0 - t) * self.strip_at(k, x, y, c) + t * self.strip_at(k + 1, x, y, c)
    }

    /// The surface's channel `c` at pixel `p`.
    #[inline]
    pub(super) fn at(&self, p: (i32, i32), c: usize) -> f32 {
        self.at_f64(f64::from(p.0) + 0.5, f64::from(p.1) + 0.5, c) as f32
    }

    /// The fit, for the fill's log: how much sky it read and how closely the sky follows it.
    pub(super) fn describe(&self) -> String {
        format!("{} sky samples in {} strips, typical distance from the fit {:.4}", self.samples, self.strips.len(), self.typical)
    }

    /// Evens out the light of the sky filled into the hole, block by block: in each block of
    /// `block` px, the filled sky's mean distance from the surface (smoothed with the blocks around
    /// it) is taken off its pixels, so the fill's light follows the sky's smooth surface while each
    /// copy keeps its fine texture. `fill` weighs the filled pixels of `img` (`w` × `h` by `ch`
    /// channels, RGB first): 0 outside the fill, rising to 1 away from the picture so the evened
    /// fill still meets it; `sky` weighs how far each lies in the sky (0 below, 1 clear of the
    /// horizon). Only pixels near the surface count toward a block's distance, and a block counts
    /// as much as it is clear sky: cloud keeps its light. Every weight changes smoothly, so the
    /// evening never draws an edge of its own (a per-pixel cut-off made flat blotches with hard
    /// rims). Returns how many pixels changed.
    pub(super) fn even(&self, img: &mut [f32], (w, h, ch): (usize, usize, usize), fill: &[f32], sky: impl Fn((i32, i32)) -> f32 + Sync, block: usize) -> usize {
        if ch < 3 || w == 0 || h == 0 {
            return 0;
        }
        let b = block.max(1);
        let (bw, bh) = (w.div_ceil(b), h.div_ceil(b));
        let par = w * h >= 1 << 16;
        let off = |img: &[f32], i: usize, p: (i32, i32)| -> [f32; 3] { [0, 1, 2].map(|c| img[i * ch + c] - self.at(p, c)) };
        let clear = |d: &[f32; 3]| (d[0].abs() + d[1].abs() + d[2].abs()) / 3.0 < CLOUD_OFF;
        // Per block: the clear sky's summed distance from the surface per channel and its count,
        // and the count of all filled sky.
        let sums: Vec<[f64; 5]> = {
            let img = &*img;
            crate::par::map(bh, par, |by| {
                let mut row = vec![[0.0f64; 5]; bw];
                for y in by * b..((by + 1) * b).min(h) {
                    for x in 0..w {
                        let i = y * w + x;
                        let p = (x as i32, y as i32);
                        if fill[i] <= 0.0 || sky(p) <= 0.0 {
                            continue;
                        }
                        // Each pixel counts as much as it is fill: those at the picture's edge were brought to its
                        // tone, and counted in full they set a correction their block's deeper pixels didn't
                        // need (a dark dip a few px into the fill all along its edge).
                        let wt = f64::from(fill[i].min(1.0));
                        let a = &mut row[x / b];
                        a[4] += wt;
                        let d = off(img, i, p);
                        if clear(&d) {
                            for (sum, v) in a.iter_mut().zip(d) {
                                *sum += f64::from(v) * wt;
                            }
                            a[3] += wt;
                        }
                    }
                }
                row
            })
            .concat()
        };
        // Each block's correction and how much it is clear sky, smoothed over the blocks around it.
        let least = (b * b / 8).max(1) as f64;
        let mean: Vec<Option<[f32; 4]>> =
            sums.iter().map(|a| (a[3] >= least).then(|| [(a[0] / a[3]) as f32, (a[1] / a[3]) as f32, (a[2] / a[3]) as f32, (a[3] / a[4]) as f32])).collect();
        let smooth: Vec<[f32; 4]> = (0..bw * bh)
            .map(|k| {
                let (bx, by) = ((k % bw) as i64, (k / bw) as i64);
                let mut acc = [0.0f32; 4];
                let mut n = 0.0f32;
                // Over the blocks two around, the nearer weighing more: a correction that changed block by block
                // showed each block's edge as a step in the sky's tone.
                for (dx, dy) in (-2i64..=2).flat_map(|dy| (-2i64..=2).map(move |dx| (dx, dy))) {
                    let tent = (3 - dx.abs()) as f32 * (3 - dy.abs()) as f32 / 9.0;
                    let (x, y) = (bx + dx, by + dy);
                    if x < 0 || y < 0 || x >= bw as i64 || y >= bh as i64 {
                        continue;
                    }
                    // A block of filled sky without enough clear sky in it counts as not sky: its
                    // weight pulls the evening down smoothly around cloud. One with no filled sky
                    // (the picture, or below the sky) doesn't count.
                    let at = y as usize * bw + x as usize;
                    if sums[at][4] == 0.0 {
                        continue;
                    }
                    let m = mean[at].unwrap_or([0.0; 4]);
                    let wt = m[3] * tent;
                    acc[0] += m[0] * wt;
                    acc[1] += m[1] * wt;
                    acc[2] += m[2] * wt;
                    acc[3] += wt;
                    n += tent;
                }
                let wsum = acc[3].max(1e-6);
                [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum, acc[3] / n.max(1e-6)]
            })
            .collect();
        // Spread over the pixels between block centres.
        let at_block = |x: usize, y: usize| -> [f32; 4] {
            let fx = ((x as f32 + 0.5) / b as f32 - 0.5).max(0.0);
            let fy = ((y as f32 + 0.5) / b as f32 - 0.5).max(0.0);
            let (ix, iy) = ((fx as usize).min(bw - 1), (fy as usize).min(bh - 1));
            let (jx, jy) = ((ix + 1).min(bw - 1), (iy + 1).min(bh - 1));
            let (tx, ty) = ((fx - ix as f32).clamp(0.0, 1.0), (fy - iy as f32).clamp(0.0, 1.0));
            let mut acc = [0.0f32; 4];
            for (bx, by, wt) in [(ix, iy, (1.0 - tx) * (1.0 - ty)), (jx, iy, tx * (1.0 - ty)), (ix, jy, (1.0 - tx) * ty), (jx, jy, tx * ty)] {
                let m = smooth[by * bw + bx];
                for (a, v) in acc.iter_mut().zip(m) {
                    *a += v * wt;
                }
            }
            acc
        };
        let changed = std::sync::atomic::AtomicUsize::new(0);
        crate::par::chunks_mut(img, w * ch, par, |y, row| {
            let mut n = 0;
            for x in 0..w {
                let i = y * w + x;
                let p = (x as i32, y as i32);
                let weight = fill[i].min(1.0) * sky(p).clamp(0.0, 1.0);
                if weight <= 0.0 {
                    continue;
                }
                let m = at_block(x, y);
                // Mostly clear sky around is evened all the way: only where cloud holds most of the blocks around does
                // the evening ease off.
                let weight = weight * smooth_share(m[3]);
                if weight <= 0.0 {
                    continue;
                }
                for (v, c) in row[x * ch..x * ch + 3].iter_mut().zip(m) {
                    *v -= c * weight;
                }
                n += 1;
            }
            changed.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        });
        changed.into_inner()
    }

    /// What a copy of `s` placed at `t` needs added in channel `c` to take `t`'s light.
    #[inline]
    pub(super) fn shift(&self, t: (i32, i32), s: (i32, i32), c: usize) -> f32 {
        if c >= 3 {
            return 0.0;
        }
        (self.at(t, c) - self.at(s, c)).clamp(-MAX_SHIFT, MAX_SHIFT)
    }
}

/// How much a share `s` of clear sky around a pixel evens it: all of it from half clear up, easing off below.
fn smooth_share(s: f32) -> f32 {
    let t = (s * 2.0).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `a · x = b` by Gaussian elimination with partial pivoting; `None` when `a` is singular.
fn solve(mut a: [[f64; TERMS]; TERMS], mut b: [f64; TERMS]) -> Option<[f64; TERMS]> {
    for col in 0..TERMS {
        let pivot = (col..TERMS).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let (top, bcol) = (a[col], b[col]);
        for (row, rhs) in a.iter_mut().zip(b.iter_mut()).skip(col + 1) {
            let f = row[col] / top[col];
            for (v, p) in row.iter_mut().zip(top).skip(col) {
                *v -= f * p;
            }
            *rhs -= f * bcol;
        }
    }
    let mut x = [0.0f64; TERMS];
    for at in (0..TERMS).rev() {
        let row = a[at];
        let known: f64 = row.iter().zip(&x).skip(at + 1).map(|(r, v)| r * v).sum();
        x[at] = (b[at] - known) / row[at];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sky that darkens upward and shifts across, with a bright cloud in it.
    fn sky(w: usize, h: usize) -> (Vec<f32>, Vec<Px>) {
        let mut img = vec![0.0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
                let base = [0.2 + 0.3 * fy + 0.05 * fx, 0.3 + 0.3 * fy, 0.5 + 0.2 * fy - 0.05 * fx];
                let cloud = (x as i32 - 30).pow(2) + (y as i32 - 20).pow(2) < 100;
                let p = (y * w + x) * 3;
                img[p..p + 3].copy_from_slice(&if cloud { [0.9, 0.9, 0.92] } else { base });
            }
        }
        (img, vec![Px::Source; w * h])
    }

    #[test]
    fn the_surface_follows_the_skys_light_and_ignores_a_cloud() {
        let (w, h) = (120, 80);
        let (img, px) = sky(w, h);
        let model = SkyModel::fit(&img, &px, w, h, 3, |_| h as i32).expect("a fit");
        // Under the cloud the surface gives the sky's light, not the cloud's.
        let under = model.at((30, 20), 0);
        let sky_there = 0.2 + 0.3 * (20.5 / 80.0) + 0.05 * (30.5 / 120.0);
        assert!((under - sky_there).abs() < 0.02, "{under} vs {sky_there}");
        // A copy from a darker row is brightened toward its new place.
        assert!(model.shift((60, 70), (60, 10), 0) > 0.0);
    }

    #[test]
    fn blotchy_filled_sky_is_evened_to_the_surface_and_cloud_is_left() {
        let (w, h) = (128, 96);
        let (mut img, px) = sky(w, h);
        let model = SkyModel::fit(&img, &px, w, h, 3, |_| h as i32).expect("a fit");
        // The fill: the top 32 rows, with a darker blotch over its left half and a cloud in it.
        let fill: Vec<f32> = (0..w * h).map(|i| if i / w < 32 { 1.0 } else { 0.0 }).collect();
        for y in 0..32 {
            for x in 0..64 {
                let p = (y * w + x) * 3;
                img[p..p + 3].iter_mut().for_each(|v| *v -= 0.025);
            }
        }
        let cloud_at = (10 * w + 100) * 3;
        img[cloud_at..cloud_at + 3].copy_from_slice(&[0.95, 0.95, 0.95]);
        let blotch_before = (img[(16 * w + 20) * 3] - model.at((20, 16), 0)).abs();
        let changed = model.even(&mut img, (w, h, 3), &fill, |_| 1.0, 16);
        assert!(changed > 0);
        let blotch_after = (img[(16 * w + 20) * 3] - model.at((20, 16), 0)).abs();
        assert!(blotch_after < blotch_before / 2.0, "{blotch_before} -> {blotch_after}");
        assert!((img[cloud_at] - 0.95).abs() < 0.005, "cloud keeps its light (a blotch moved 0.025)");
        // Outside the fill nothing changes.
        let below = (60 * w + 20) * 3;
        let (fresh, _) = sky(w, h);
        assert_eq!(img[below], fresh[below]);
    }

    #[test]
    fn a_panoramas_sky_changing_around_the_view_is_followed_in_strips() {
        // Lighter toward the sun on one side, darker around the other, and darker upward.
        let (w, h) = (360, 100);
        let sky = |x: usize, y: usize| {
            let around = 0.12 * (x as f32 / w as f32 * 2.0 * std::f32::consts::PI).cos();
            let up = 0.25 * y as f32 / h as f32;
            [0.25 + around + up, 0.3 + around + up, 0.5 + around + 0.5 * up]
        };
        let mut img = vec![0.0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                img[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&sky(x, y));
            }
        }
        let model = SkyModel::fit(&img, &vec![Px::Source; w * h], w, h, 3, |_| h as i32).expect("strips follow it");
        for (x, y) in [(10, 50), (90, 20), (180, 70), (300, 40)] {
            assert!((model.at((x, y), 0) - sky(x as usize, y as usize)[0]).abs() < 0.02, "at {x},{y}");
        }
    }

    #[test]
    fn above_the_known_sky_the_surface_goes_on_with_its_gradient_a_bounded_way() {
        // Sky known only in rows 50..100, darkening upward; the hole is the top half.
        let (w, h) = (200, 100);
        let mut img = vec![0.0f32; w * h * 3];
        let px: Vec<Px> = (0..w * h).map(|i| if i / w < 50 { Px::Hole } else { Px::Source }).collect();
        for y in 0..h {
            for x in 0..w {
                let v = 0.2 + 0.004 * y as f32;
                img[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[v, v, v + 0.2]);
            }
        }
        let model = SkyModel::fit(&img, &px, w, h, 3, |_| h as i32).expect("a fit");
        let (top, higher, highest) = (model.at((100, 50), 0), model.at((100, 35), 0), model.at((100, 0), 0));
        assert!(higher < top && highest < higher, "it keeps darkening upward: {top} {higher} {highest}");
        assert!(top - highest <= MAX_ABOVE as f32 + 0.01, "but only so far: {top} -> {highest}");
    }

    #[test]
    fn a_sky_the_surface_cannot_follow_has_no_surface() {
        // Clear sky whose light changes every few pixels (a few bright clouds in it, which the fit
        // leaves out): no smooth sky.
        let (w, h) = (240, 80);
        let mut img = vec![0.0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let cloud = (x % 60 < 24) && (y % 40 < 16);
                let wave = if (x / 6 + y / 6) % 2 == 0 { 0.05 } else { -0.05 };
                let p = (y * w + x) * 3;
                let v = if cloud { [0.9, 0.9, 0.92] } else { [0.2 + wave, 0.27 + wave, 0.5 + wave] };
                img[p..p + 3].copy_from_slice(&v);
            }
        }
        assert!(SkyModel::fit(&img, &vec![Px::Source; w * h], w, h, 3, |_| h as i32).is_none());
    }

    #[test]
    fn too_little_sky_has_no_surface() {
        let (img, px) = sky(40, 40);
        assert!(SkyModel::fit(&img, &px, 40, 40, 3, |_| 2).is_none());
        assert!(SkyModel::fit(&img, &px, 40, 40, 1, |_| 40).is_none());
    }
}
