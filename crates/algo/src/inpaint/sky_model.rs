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

/// The fitted surface, per channel (the first three: RGB).
pub(super) struct SkyModel {
    coef: [[f64; TERMS]; 3],
    /// Scales from pixels to the surface's coordinates.
    sx: f64,
    sy: f64,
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
        let mut model = Self { coef: [[0.0; TERMS]; 3], sx: 2.0 / w as f64, sy: 2.0 / h as f64 };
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
        let keep = |i: usize| off[i] <= OUTLIER * typical;
        if (0..samples.len()).filter(|i| keep(*i)).count() < MIN_SAMPLES {
            return Some(model);
        }
        solve_all(&mut model, &keep)?;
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
    fn too_little_sky_has_no_surface() {
        let (img, px) = sky(40, 40);
        assert!(SkyModel::fit(&img, &px, 40, 40, 3, |_| 2).is_none());
        assert!(SkyModel::fit(&img, &px, 40, 40, 1, |_| 40).is_none());
    }
}
