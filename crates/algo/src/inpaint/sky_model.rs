//! The sky's light and colour as a smooth surface, for a nearby fill at the same depth: a sky
//! darkens or shifts in colour across a wide picture (toward the zenith, away from the sun), and a
//! copy of sky from another row or another part of the picture brings that other light with it. In
//! a wide hole with no sky in its own rows the fill had to copy from farther rows, and those copies
//! came out as blocks and smudges of the wrong tone.
//!
//! The surface is a quadratic in the picture's position, fitted to the known sky (cloud left out
//! where it stands out from the fit) per channel. With it a hole pixel in the sky may copy any sky
//! the surface gives the same light (not only its own rows), and a copy taken from elsewhere is
//! shifted by the difference the surface gives between there and here.

use super::common::Px;

/// Terms of the surface: 1, u, v, u², uv, v² (u and v the position scaled to about -1..1).
const TERMS: usize = 6;
/// Known sky pixels the fit reads at most (an even sample of them).
const MAX_SAMPLES: usize = 200_000;
/// Fewest known sky pixels for a fit.
const MIN_SAMPLES: usize = 512;
/// A pixel farther from the first fit than this many of its typical deviations (cloud, a bird, a
/// lens spot) is left out of the second.
const OUTLIER: f32 = 2.5;
/// Two places have the same sky light when the surface's brightness differs by at most this.
const SAME_LIGHT: f32 = 0.01;
/// The most a copy's tone is shifted per channel.
const MAX_SHIFT: f32 = 0.08;
/// A filled pixel farther from the surface than this (mean over RGB) is cloud: its light is left
/// as copied. Up to half this again it is evened less and less (a cloud's soft edge is left be).
const CLOUD_OFF: f32 = 0.04;
/// The sky must lie this close to the fit, typically (mean over RGB), to have a surface at all.
const MAX_TYPICAL: f32 = 0.025;

/// The fitted surface, per channel (the first three: RGB).
pub(super) struct SkyModel {
    coef: [[f64; TERMS]; 3],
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
        if samples.len() < MIN_SAMPLES {
            return None;
        }
        let mut model = Self { coef: [[0.0; TERMS]; 3], sx: 2.0 / w as f64, sy: 2.0 / h as f64, samples: samples.len(), typical: 0.0 };
        let value = |x: usize, y: usize, c: usize| f64::from(img[(y * w + x) * ch + c]);
        let solve_all = |model: &mut Self, keep: &dyn Fn(usize) -> bool| -> Option<()> {
            for c in 0..3 {
                let mut ata = [[0.0f64; TERMS]; TERMS];
                let mut atb = [0.0f64; TERMS];
                for (i, &(x, y)) in samples.iter().enumerate() {
                    if !keep(i) {
                        continue;
                    }
                    let t = model.terms(x as f64, y as f64);
                    let v = value(x, y, c);
                    for ((row, rhs), ta) in ata.iter_mut().zip(atb.iter_mut()).zip(t) {
                        *rhs += ta * v;
                        for (cell, tb) in row.iter_mut().zip(t) {
                            *cell += ta * tb;
                        }
                    }
                }
                model.coef[c] = solve(ata, atb)?;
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

    fn terms(&self, x: f64, y: f64) -> [f64; TERMS] {
        let (u, v) = (x * self.sx - 1.0, y * self.sy - 1.0);
        [1.0, u, v, u * u, u * v, v * v]
    }

    fn at_f64(&self, x: f64, y: f64, c: usize) -> f64 {
        let t = self.terms(x, y);
        self.coef[c].iter().zip(t).map(|(a, b)| a * b).sum()
    }

    /// The surface's channel `c` at pixel `p`.
    #[inline]
    pub(super) fn at(&self, p: (i32, i32), c: usize) -> f32 {
        self.at_f64(f64::from(p.0) + 0.5, f64::from(p.1) + 0.5, c) as f32
    }

    /// The surface's brightness at `p`.
    #[inline]
    fn light(&self, p: (i32, i32)) -> f32 {
        (self.at(p, 0) + self.at(p, 1) + self.at(p, 2)) / 3.0
    }

    /// Whether the surface gives `t` and `s` the same light.
    #[inline]
    pub(super) fn same_light(&self, t: (i32, i32), s: (i32, i32)) -> bool {
        (self.light(t) - self.light(s)).abs() <= SAME_LIGHT
    }

    /// Per pixel of `img` (`w` × `h` by `ch` channels, RGB first): whether it looks like clear
    /// sky, near the surface rather than cloud.
    pub(super) fn sky_look(&self, img: &[f32], (w, h, ch): (usize, usize, usize)) -> Vec<bool> {
        if ch < 3 {
            return vec![false; w * h];
        }
        (0..w * h)
            .map(|i| {
                let p = ((i % w) as i32, (i / w) as i32);
                (0..3).map(|c| (img[i * ch + c] - self.at(p, c)).abs()).sum::<f32>() / 3.0 < CLOUD_OFF
            })
            .collect()
    }

    /// The fit, for the fill's log: how much sky it read and how closely the sky follows it.
    pub(super) fn describe(&self) -> String {
        format!("{} sky samples, typical distance from the fit {:.4}", self.samples, self.typical)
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
                        let a = &mut row[x / b];
                        a[4] += 1.0;
                        let d = off(img, i, p);
                        if clear(&d) {
                            for (sum, v) in a.iter_mut().zip(d) {
                                *sum += f64::from(v);
                            }
                            a[3] += 1.0;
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
                for (dx, dy) in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))) {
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
                    let wt = m[3];
                    acc[0] += m[0] * wt;
                    acc[1] += m[1] * wt;
                    acc[2] += m[2] * wt;
                    acc[3] += wt;
                    n += 1.0;
                }
                let wsum = acc[3].max(1e-6);
                [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum, acc[3] / n.max(1.0)]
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
                let weight = weight * m[3];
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
        // Rows apart have other light; the same row far across has about the same.
        assert!(!model.same_light((60, 10), (60, 70)));
        assert!(model.same_light((10, 50), (12, 50)));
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
    fn a_sky_the_surface_cannot_follow_has_no_surface() {
        // Light that rises and falls several times across (a panorama's sky around the view).
        let (w, h) = (240, 80);
        let mut img = vec![0.0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let wave = 0.15 * (x as f32 / w as f32 * 6.0 * std::f32::consts::PI).sin();
                let p = (y * w + x) * 3;
                img[p..p + 3].copy_from_slice(&[0.3 + wave, 0.35 + wave, 0.5 + wave]);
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
