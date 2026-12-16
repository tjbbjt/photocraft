//! The filled sky painted instead of pieced: a smooth sky from the picture's clear sky around the hole, with the
//! picture's own grain, where the fill is open sky. Clouds come after, whole ([`super::clouds`]).
//!
//! Pieces of hazy cloud and sky copied side by side don't add up to one sky: their tones differ a little each, and
//! the fill came out blotchy, with flat grey planes and straight seams in a panorama's empty corners however the
//! pieces were evened afterwards. Here the sky's light is the picture's clear sky: a plane fitted to it (the sky's
//! slope, which a membrane alone flattened to the mean of its edge across a wide hole), and what the plane leaves
//! spread over the hole as a membrane (per block, so it is smooth and meets the picture's sky all round). Where the
//! hole meets an even haze of the picture's (a panorama's hazy edge, lighter than its clear sky, which the split counts
//! as cloud) the membrane starts from the haze, so the painted sky meets it instead of stepping darker. Its texture
//! is the picture's own
//! fine grain, in tiles taken from its clear sky. The pieced fill stays near the horizon (the land's edge and the
//! haze above it) and beside the picture's clouds (they go on into the fill), fading into the painted sky.

use super::Px;
use super::sky::Split;
use crate::poisson::membrane_fill;

/// The block the sky's light is measured and spread in, px.
const BLOCK: usize = 32;
/// How far from `PHOTOCRAFT_CAF_AT` the blocks [`Blocks::describe_at`] describes may be, px.
const DESCRIBE_REACH: usize = 160;
/// A block's clear sky counts with at least this share of its pixels known clear sky.
const CLEAR_SHARE: f32 = 0.25;
/// A grain tile's side, px; its blocks must be nearly all known clear sky.
const TILE: usize = 64;
const TILE_SHARE: f32 = 0.95;
/// Tiles kept.
const TILES: usize = 64;
/// Below this cloudiness a known pixel is clear sky.
const CLEAR: f32 = 0.3;
/// Above this cloudiness a known pixel is cloud.
const CLOUD: f32 = 0.5;
/// Blocks from the picture's clouds over which the pieced fill (going on from them) gives way to the painted sky.
const FROM_CLOUD: f32 = 3.0;
/// How far around a block [`Blocks::clouds_around`] looks, blocks (16 is 512 px each way).
const AROUND: usize = 16;
/// Where at least this share of the picture around is cloud, the pieced fill goes on there however far
/// from a cloud; at [`CLEAR_AROUND`] or less, the painted sky is as far from the clouds' reach.
const CLOUDY_AROUND: f32 = 0.5;
/// See [`CLOUDY_AROUND`].
const CLEAR_AROUND: f32 = 0.25;
/// A block is even (haze or clear sky, faint blobs and all) when the luminance of its [`SUB`] px cells spreads less
/// than this; at this or more it has a cloud's shapes. The cells count with at least [`SUB_SHARE`] of their pixels
/// picture.
const SHAPE_SPREAD: f32 = 0.03;
const SUB: usize = 8;
/// A cloud's smooth middle is at least this share of the way from the clear sky's luminance to the clouds' white.
const WHITE_SHARE: f32 = 0.75;
const SUBS: usize = (BLOCK / SUB) * (BLOCK / SUB);
const SUB_SHARE: usize = SUB * SUB / 4;

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `field` (`fw` × `fh` cells of `BLOCK` px, `n` values each) at pixel (`x`, `y`), between the cells' middles.
fn between(field: &[f32], (fw, fh, n): (usize, usize, usize), x: usize, y: usize, c: usize) -> f32 {
    let fx = ((x as f32 + 0.5) / BLOCK as f32 - 0.5).max(0.0);
    let fy = ((y as f32 + 0.5) / BLOCK as f32 - 0.5).max(0.0);
    let (ix, iy) = ((fx as usize).min(fw - 1), (fy as usize).min(fh - 1));
    let (jx, jy) = ((ix + 1).min(fw - 1), (iy + 1).min(fh - 1));
    let (tx, ty) = ((fx - ix as f32).clamp(0.0, 1.0), (fy - iy as f32).clamp(0.0, 1.0));
    let at = |x: usize, y: usize| field[(y * fw + x) * n + c];
    (at(ix, iy) * (1.0 - tx) + at(jx, iy) * tx) * (1.0 - ty) + (at(ix, jy) * (1.0 - tx) + at(jx, jy) * tx) * ty
}

/// Per block of [`BLOCK`] px: the picture's known clear sky (its colour summed, how many pixels), how many of its
/// pixels are cloud, and how many hole pixels above the horizon it holds; and all of its picture above the horizon
/// (colour summed, how many pixels, and the luminance summed per [`SUB`] px cell, with their pixels).
struct Blocks {
    bw: usize,
    bh: usize,
    sum: Vec<f64>,
    clear: Vec<u32>,
    cloud: Vec<u32>,
    holes: Vec<u32>,
    all: Vec<f64>,
    seen: Vec<u32>,
    sub: Vec<(f64, u32)>,
}

impl Blocks {
    fn of(img: &[f32], px: &[Px], (w, h, ch): (usize, usize, usize), horizon: &[usize]) -> Self {
        let picture = |i: usize| matches!(px[i], Px::Source | Px::Known);
        // Cloud and sky told apart over the picture's sky; none told apart: all of it is sky.
        let samples: Vec<usize> =
            (0..h).step_by(4).flat_map(|y| (0..w).step_by(4).map(move |x| y * w + x)).filter(|&i| picture(i) && i / w < horizon[i % w]).collect();
        let split = Split::of(img, ch, &samples);
        let (bw, bh) = (w.div_ceil(BLOCK), h.div_ceil(BLOCK));
        let mut b = Blocks {
            bw,
            bh,
            sum: vec![0.0; bw * bh * 3],
            clear: vec![0; bw * bh],
            cloud: vec![0; bw * bh],
            holes: vec![0; bw * bh],
            all: vec![0.0; bw * bh * 3],
            seen: vec![0; bw * bh],
            sub: vec![(0.0, 0); bw * bh * SUBS],
        };
        for y in 0..h {
            for (x, &top) in horizon.iter().enumerate() {
                if y >= top {
                    continue;
                }
                let (i, k) = (y * w + x, (y / BLOCK) * bw + x / BLOCK);
                if px[i] == Px::Hole {
                    b.holes[k] += 1;
                } else if picture(i) {
                    let rgb = &img[i * ch..i * ch + 3];
                    b.add(k, rgb, split.as_ref().map_or(0.0, |s| s.cloudiness(img, ch, i)));
                    b.see(k, (x, y), rgb);
                }
            }
        }
        b
    }

    fn add(&mut self, k: usize, rgb: &[f32], cloudiness: f32) {
        if cloudiness < CLEAR {
            self.clear[k] += 1;
            for (sum, v) in self.sum[k * 3..k * 3 + 3].iter_mut().zip(rgb) {
                *sum += f64::from(*v);
            }
        } else if cloudiness > CLOUD {
            self.cloud[k] += 1;
        }
    }

    /// A picture pixel at (`x`, `y`) of block `k`, whatever its cloudiness.
    fn see(&mut self, k: usize, (x, y): (usize, usize), rgb: &[f32]) {
        self.seen[k] += 1;
        for (sum, v) in self.all[k * 3..k * 3 + 3].iter_mut().zip(rgb) {
            *sum += f64::from(*v);
        }
        let cell = &mut self.sub[k * SUBS + (y % BLOCK) / SUB * (BLOCK / SUB) + (x % BLOCK) / SUB];
        cell.0 += f64::from(0.25 * rgb[0] + 0.5 * rgb[1] + 0.25 * rgb[2]);
        cell.1 += 1;
    }

    fn share(&self, k: usize) -> f32 {
        self.clear[k] as f32 / (BLOCK * BLOCK) as f32
    }

    fn known(&self, k: usize) -> bool {
        self.share(k) >= CLEAR_SHARE
    }

    fn mean(&self, k: usize, c: usize) -> f32 {
        (self.sum[k * 3 + c] / f64::from(self.clear[k].max(1))) as f32
    }

    /// Whether block `k` is mostly picture and even: haze or clear sky, without a cloud's shapes.
    fn even(&self, k: usize) -> bool {
        self.spread(k).is_some_and(|d| d < SHAPE_SPREAD)
    }

    /// How much the luminance of block `k`'s [`SUB`] px cells spreads (their standard deviation), when it is mostly
    /// picture.
    fn spread(&self, k: usize) -> Option<f32> {
        if (self.seen[k] as f32) < CLEAR_SHARE * (BLOCK * BLOCK) as f32 {
            return None;
        }
        self.cells_spread(k, 4)
    }

    /// How much the luminance of block `k`'s cells spreads, over its cells that are mostly picture, when there are at
    /// least `least` of them.
    fn cells_spread(&self, k: usize, least: usize) -> Option<f32> {
        let means: Vec<f64> = self.sub[k * SUBS..(k + 1) * SUBS].iter().filter(|c| c.1 as usize >= SUB_SHARE).map(|c| c.0 / f64::from(c.1)).collect();
        if means.len() < least {
            return None;
        }
        let n = means.len() as f64;
        let mid = means.iter().sum::<f64>() / n;
        Some((means.iter().map(|m| (m - mid).powi(2)).sum::<f64>() / n).sqrt() as f32)
    }

    /// Whether block `k` is beside the hole (it or one of its eight neighbours holds hole pixels).
    fn beside(&self, k: usize) -> bool {
        let (bx, by) = (k % self.bw, k / self.bw);
        (by.saturating_sub(1)..(by + 2).min(self.bh)).any(|ny| (bx.saturating_sub(1)..(bx + 2).min(self.bw)).any(|nx| self.holes[ny * self.bw + nx] > 0))
    }

    /// Whether block `k` is a cloud the pieced fill goes on from: enough cloud, with a cloud's shapes. A block the hole
    /// cuts is judged by the picture cells it has; with fewer than two it isn't a cloud (its neighbours say).
    fn cloud_shapes(&self, k: usize) -> bool {
        self.cloud[k] as f32 >= (BLOCK * BLOCK) as f32 / 16.0 && self.cells_spread(k, 2).is_some_and(|d| d >= SHAPE_SPREAD)
    }

    /// One log line on the blocks beside the hole, for the probe: how many, how many are met as they look (even), how
    /// many are clouds, and how much the cloudy ones spread.
    fn report(&self, open: &[f32]) {
        let beside: Vec<usize> = (0..self.bw * self.bh).filter(|&k| self.seen[k] > 0 && self.beside(k)).collect();
        let met: Vec<usize> = beside.iter().copied().filter(|&k| open[k] >= 1.0 && self.even(k)).collect();
        let even = met.len();
        // How many of those are mostly cloud (a haze, or a cloud mass smooth enough to pass for one).
        let cloudy_met = met.iter().filter(|&&k| self.mostly_cloud(k)).count();
        let joined = self.clouds();
        let clouds = beside.iter().filter(|&&k| self.cloud_shapes(k)).count();
        let masses = beside.iter().filter(|&&k| joined[k] && !self.cloud_shapes(k)).count();
        let mut cloudy: Vec<f32> = beside.iter().filter(|&&k| self.cloud[k] > 0).filter_map(|&k| self.spread(k)).collect();
        cloudy.sort_by(f32::total_cmp);
        let at = |q: f32| cloudy.get(((cloudy.len() as f32 - 1.0) * q).round() as usize).copied().unwrap_or(0.0);
        eprintln!(
            "content-aware fill sky: {} blocks beside the hole, {even} met as they look ({cloudy_met} of them mostly cloud), {clouds} clouds and {masses} smooth cloud middles; cloudy ones spread {:.4}/{:.4}/{:.4} (quarter/half/three quarters of {})",
            beside.len(),
            at(0.25),
            at(0.5),
            at(0.75),
            cloudy.len()
        );
        self.describe_at(open, &joined);
    }

    /// With `PHOTOCRAFT_CAF_AT=x,y` (picture px, as the probe's "blotchiest at"), one line per block beside the hole
    /// within [`DESCRIBE_REACH`] of that point: how the stages saw it, to see why a spot was filled as it was.
    fn describe_at(&self, open: &[f32], joined: &[bool]) {
        let Some(at) = std::env::var("PHOTOCRAFT_CAF_AT").ok() else { return };
        let Some((x, y)) = at.split_once(',').and_then(|(x, y)| Some((x.trim().parse::<usize>().ok()?, y.trim().parse::<usize>().ok()?))) else {
            return;
        };
        let middle = self.middle_lum();
        let around = self.clouds_around(joined);
        eprintln!("content-aware fill sky: blocks beside the hole near ({x}, {y}); a cloud's middle needs lum {middle:?}");
        let here = (y / BLOCK).min(self.bh - 1) * self.bw + (x / BLOCK).min(self.bw - 1);
        eprintln!("content-aware fill sky: the block at ({x}, {y}): {} px seen, clouds around {:.2}, open {:.2}", self.seen[here], around[here], open[here]);
        for k in (0..self.bw * self.bh).filter(|&k| self.seen[k] > 0 && self.beside(k)) {
            let (cx, cy) = ((k % self.bw) * BLOCK + BLOCK / 2, (k / self.bw) * BLOCK + BLOCK / 2);
            if cx.abs_diff(x) > DESCRIBE_REACH || cy.abs_diff(y) > DESCRIBE_REACH {
                continue;
            }
            eprintln!(
                "content-aware fill sky: block at ({cx}, {cy}): {} px seen, {:.0}% cloud, lum {:.3}, spread {}, shapes {}, joined {}, clouds around {:.2}, open {:.2}, even {}, met as it looks {}",
                self.seen[k],
                100.0 * self.cloud[k] as f32 / self.seen[k] as f32,
                self.lum(k),
                self.spread(k).map_or_else(|| "-".to_owned(), |v| format!("{v:.4}")),
                self.cloud_shapes(k),
                joined[k],
                around[k],
                open[k],
                self.even(k),
                open[k] >= 1.0 && self.even(k),
            );
        }
    }

    /// The light block `k` holds the painted sky to. Beside the hole, where the block is even and clear of the
    /// picture's clouds (`open` 1: a cloud's smooth middle is even too, and its light spread over the fill turned the
    /// sky grey), its picture's as it looks (a haze the hole meets, or a sky whose clear pixels are only its darker
    /// ones): the painted sky meets the picture there. Elsewhere its clear sky's, where it has enough.
    fn lit(&self, k: usize, open: &[f32]) -> Option<[f32; 3]> {
        if open[k] >= 1.0 && self.beside(k) && self.even(k) {
            return Some([0, 1, 2].map(|c| (self.all[k * 3 + c] / f64::from(self.seen[k])) as f32));
        }
        self.known(k).then(|| [0, 1, 2].map(|c| self.mean(k, c)))
    }

    /// The sky's light per block: a plane in x and y fitted to the known blocks (by least squares, each counting by
    /// its clear sky; evaluated no further than half the known rows above them), and what it leaves of each lit block
    /// ([`Self::lit`]) spread as a membrane. `None` without a known block.
    fn light(&self, open: &[f32]) -> Option<Vec<f32>> {
        let (bw, bh) = (self.bw, self.bh);
        let known: Vec<usize> = (0..bw * bh).filter(|&k| self.known(k)).collect();
        let (top, bottom) = (known.iter().map(|k| k / bw).min()?, known.iter().map(|k| k / bw).max()?);
        let reach = (bottom - top).div_ceil(2);
        let plane = fit_planes(
            &known
                .iter()
                .map(|&k| ((k % bw) as f64, (k / bw) as f64, f64::from(self.share(k)), [0, 1, 2].map(|c| f64::from(self.mean(k, c)))))
                .collect::<Vec<_>>(),
        );
        let at = |k: usize, c: usize| {
            let (x, y) = ((k % bw) as f64, (k / bw).clamp(top.saturating_sub(reach), bottom) as f64);
            (plane[c][0] + plane[c][1] * x + plane[c][2] * y) as f32
        };
        let mut rest = vec![0f32; bw * bh * 3];
        let mut unknown = vec![true; bw * bh];
        for (k, (unknown, rest)) in unknown.iter_mut().zip(rest.as_chunks_mut::<3>().0).enumerate() {
            if let Some(v) = self.lit(k, open) {
                *unknown = false;
                for (c, (rest, v)) in rest.iter_mut().zip(v).enumerate() {
                    *rest = v - at(k, c);
                }
            }
        }
        let mut light = membrane_fill(bw, bh, 3, &rest, &unknown);
        for (k, v) in light.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            for (c, v) in v.iter_mut().enumerate() {
                *v += at(k, c);
            }
        }
        Some(light)
    }

    /// Whether block `k` is mostly cloud (by the split; a haze can be too).
    fn mostly_cloud(&self, k: usize) -> bool {
        self.seen[k] > 0 && 2 * self.cloud[k] >= self.seen[k]
    }

    /// Block `k`'s mean luminance over its picture pixels.
    fn lum(&self, k: usize) -> f32 {
        let n = f64::from(self.seen[k].max(1));
        ((0.25 * self.all[k * 3] + 0.5 * self.all[k * 3 + 1] + 0.25 * self.all[k * 3 + 2]) / n) as f32
    }

    /// How light a block must be to be the smooth middle of a cloud rather than a haze: [`WHITE_SHARE`] of the way
    /// from the clear sky's luminance to the clouds' white (the luminance nine tenths of the cells of the blocks
    /// with a cloud's shapes stay below). `None` without clear sky or such cells.
    fn middle_lum(&self) -> Option<f32> {
        let (mut sum, mut n) = (0f64, 0u64);
        for k in 0..self.bw * self.bh {
            sum += 0.25 * self.sum[k * 3] + 0.5 * self.sum[k * 3 + 1] + 0.25 * self.sum[k * 3 + 2];
            n += u64::from(self.clear[k]);
        }
        if n == 0 {
            return None;
        }
        let sky = (sum / n as f64) as f32;
        let mut cells: Vec<f32> = (0..self.bw * self.bh)
            .filter(|&k| self.cloud_shapes(k))
            .flat_map(|k| self.sub[k * SUBS..(k + 1) * SUBS].iter().filter(|c| c.1 as usize >= SUB_SHARE).map(|c| (c.0 / f64::from(c.1)) as f32))
            .collect();
        if cells.is_empty() {
            return None;
        }
        cells.sort_by(f32::total_cmp);
        let white = cells[((cells.len() - 1) as f32 * 0.9).round() as usize];
        Some(sky + WHITE_SHARE * (white - sky))
    }

    /// The picture's clouds: the blocks with a cloud's shapes, and the mostly cloudy blocks about as light as the
    /// clouds' white ([`Self::middle_lum`]) joined to them (eight ways) through such blocks: a cloud mass's smooth
    /// middle, however far from its edge. A haze (cloudy by the split, but well below the clouds' white) is not a
    /// cloud, whatever it touches.
    fn clouds(&self) -> Vec<bool> {
        let (bw, bh) = (self.bw, self.bh);
        let mut cloud: Vec<bool> = (0..bw * bh).map(|k| self.cloud_shapes(k)).collect();
        let Some(middle) = self.middle_lum() else { return cloud };
        let mut queue: Vec<usize> = (0..bw * bh).filter(|&k| cloud[k]).collect();
        while let Some(k) = queue.pop() {
            let (bx, by) = (k % bw, k / bw);
            for ny in by.saturating_sub(1)..(by + 2).min(bh) {
                for nx in bx.saturating_sub(1)..(bx + 2).min(bw) {
                    let n = ny * bw + nx;
                    if !cloud[n] && self.mostly_cloud(n) && self.lum(n) >= middle {
                        cloud[n] = true;
                        queue.push(n);
                    }
                }
            }
        }
        cloud
    }

    /// Per block, how far the pieced fill gives way to the painted sky: 0 at the picture's clouds ([`Self::clouds`]),
    /// 1 from [`FROM_CLOUD`] blocks off them (eight ways).
    fn open(&self) -> Vec<f32> {
        let (bw, bh) = (self.bw, self.bh);
        let mut from = vec![f32::MAX; bw * bh];
        let clouds = self.clouds();
        let mut queue: std::collections::VecDeque<usize> = (0..bw * bh).filter(|&k| clouds[k]).collect();
        queue.iter().for_each(|&k| from[k] = 0.0);
        while let Some(k) = queue.pop_front() {
            let next = from[k] + 1.0;
            if next > FROM_CLOUD + 1.0 {
                continue;
            }
            let (bx, by) = (k % bw, k / bw);
            for ny in by.saturating_sub(1)..(by + 2).min(bh) {
                for nx in bx.saturating_sub(1)..(bx + 2).min(bw) {
                    let n = ny * bw + nx;
                    if from[n] > next {
                        from[n] = next;
                        queue.push_back(n);
                    }
                }
            }
        }
        let around = self.clouds_around(&clouds);
        // A probe may try another share (`debug::set_sky_cloudy_around`); the clear one is half of it, as the fill's own.
        let (cloudy, clear) = super::debug::cloudy_around().map_or((CLOUDY_AROUND, CLEAR_AROUND), |c| (c, c / 2.0));
        from.iter().zip(&around).map(|(&d, &share)| smooth((d - 0.5) / FROM_CLOUD) * smooth((cloudy - share) / (cloudy - clear).max(1e-3))).collect()
    }

    /// Per block, the share of the picture's blocks within [`AROUND`] blocks (a square) that are its clouds
    /// ([`Self::clouds`]): deep in a hole cut out of a cloudy sky the pieced fill goes on with those clouds, where
    /// a painted sky would be a flat wall however far from the hole's edge.
    fn clouds_around(&self, clouds: &[bool]) -> Vec<f32> {
        let (bw, bh) = (self.bw, self.bh);
        // Summed counts over (0, 0)..(x, y), one row and column wider.
        let (sw, sh) = (bw + 1, bh + 1);
        let (mut seen, mut cloudy) = (vec![0u32; sw * sh], vec![0u32; sw * sh]);
        for y in 0..bh {
            for x in 0..bw {
                let k = y * bw + x;
                let (s, c) = (u32::from(self.seen[k] > 0), u32::from(self.seen[k] > 0 && clouds[k]));
                let i = (y + 1) * sw + x + 1;
                seen[i] = s + seen[i - 1] + seen[i - sw] - seen[i - sw - 1];
                cloudy[i] = c + cloudy[i - 1] + cloudy[i - sw] - cloudy[i - sw - 1];
            }
        }
        let sum = |t: &[u32], x0: usize, y0: usize, x1: usize, y1: usize| t[y1 * sw + x1] + t[y0 * sw + x0] - t[y0 * sw + x1] - t[y1 * sw + x0];
        (0..bw * bh)
            .map(|k| {
                let (x, y) = (k % bw, k / bw);
                let (x0, y0, x1, y1) = (x.saturating_sub(AROUND), y.saturating_sub(AROUND), (x + AROUND + 1).min(bw), (y + AROUND + 1).min(bh));
                let n = sum(&seen, x0, y0, x1, y1);
                if n == 0 { 0.0 } else { sum(&cloudy, x0, y0, x1, y1) as f32 / n as f32 }
            })
            .collect()
    }

    /// The grain: up to [`TILES`] tiles of the picture's clear sky less its `light` there, picked by `seed`.
    fn grain(&self, img: &[f32], (w, h, ch): (usize, usize, usize), light: &[f32], seed: u64) -> Vec<Vec<[f32; 3]>> {
        let per = TILE / BLOCK;
        let full = |k: usize| self.share(k) >= TILE_SHARE;
        let spots: Vec<(usize, usize)> = (0..h / TILE)
            .flat_map(|ty| (0..w / TILE).map(move |tx| (tx, ty)))
            .filter(|&(tx, ty)| (0..per).all(|dy| (0..per).all(|dx| full((ty * per + dy) * self.bw + tx * per + dx))))
            .map(|(tx, ty)| (tx * TILE, ty * TILE))
            .collect();
        if spots.is_empty() {
            return Vec::new();
        }
        let mut state = seed ^ 0x5EED_6A1A;
        (0..TILES.min(spots.len()))
            .map(|_| {
                state = mix64(state);
                let (x0, y0) = spots[(state % spots.len() as u64) as usize];
                (0..TILE * TILE)
                    .map(|k| {
                        let (x, y) = (x0 + k % TILE, y0 + k / TILE);
                        [0, 1, 2].map(|c| img[(y * w + x) * ch + c] - between(light, (self.bw, self.bh, 3), x, y, c))
                    })
                    .collect()
            })
            .collect()
    }
}

/// Least-squares planes `v = a + b·x + c·y`, one per colour, through `points` (x, y, weight, colour).
fn fit_planes(points: &[(f64, f64, f64, [f64; 3])]) -> [[f64; 3]; 3] {
    let mut m = [[0f64; 3]; 3];
    let mut r = [[0f64; 3]; 3];
    for &(x, y, wt, v) in points {
        let f = [1.0, x, y];
        for (row, fi) in m.iter_mut().zip(f) {
            for (cell, fj) in row.iter_mut().zip(f) {
                *cell += wt * fi * fj;
            }
        }
        for (rc, vc) in r.iter_mut().zip(v) {
            for (cell, fi) in rc.iter_mut().zip(f) {
                *cell += wt * fi * vc;
            }
        }
    }
    // A little ridge, so a single row or column of known blocks gives a flat plane rather than none.
    let total: f64 = points.iter().map(|p| p.2).sum::<f64>().max(1e-9);
    m[1][1] += total * 1e-6;
    m[2][2] += total * 1e-6;
    r.map(|rhs| solve3(&m, rhs))
}

fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// `m · s = rhs` for a symmetric 3 × 3 `m` (Cramer's rule); zeros when it is singular.
fn solve3(m: &[[f64; 3]; 3], rhs: [f64; 3]) -> [f64; 3] {
    let d = det3(m);
    if d.abs() < 1e-12 {
        return [0.0; 3];
    }
    [0, 1, 2].map(|col| {
        let mut with = *m;
        for (row, v) in with.iter_mut().zip(rhs) {
            row[col] = v;
        }
        det3(&with) / d
    })
}

/// Paints the open sky of the hole in `img` (`w` × `h`, `ch` channels, the first three colour) above the horizon
/// (`horizon_at(x)`, the first row of land), as the module says. The number of pixels painted (any part).
pub(super) fn paint(img: &mut [f32], px: &[Px], (w, h, ch): (usize, usize, usize), horizon_at: impl Fn(i32) -> i32, seed: u64) -> usize {
    if ch < 3 || w < BLOCK || h < BLOCK || img.len() < w * h * ch || px.len() < w * h {
        return 0;
    }
    let horizon: Vec<usize> = (0..w).map(|x| horizon_at(x as i32).clamp(0, h as i32) as usize).collect();
    let blocks = Blocks::of(img, px, (w, h, ch), &horizon);
    if blocks.holes.iter().all(|n| *n == 0) {
        return 0;
    }
    let open = blocks.open();
    blocks.report(&open);
    let Some(light) = blocks.light(&open) else { return 0 };
    let tiles = blocks.grain(img, (w, h, ch), &light, seed);
    let dims = (blocks.bw, blocks.bh);
    // Near the horizon the pieced fill stays (the land's edge and the haze above it).
    let (keep, fade) = ((h / 100).max(8) as f32, (h / 50).max(16) as f32);
    let mut painted = 0usize;
    for y in 0..h {
        for (x, &top) in horizon.iter().enumerate() {
            let i = y * w + x;
            if px[i] != Px::Hole || y >= top {
                continue;
            }
            let weight = smooth(((top - y) as f32 - keep) / fade) * between(&open, (dims.0, dims.1, 1), x, y, 0);
            if weight <= 0.0 {
                continue;
            }
            let grain = if tiles.is_empty() {
                [0.0; 3]
            } else {
                let cell = mix64(seed ^ (((y / TILE) as u64) << 32) ^ (x / TILE) as u64);
                tiles[(cell % tiles.len() as u64) as usize][(y % TILE) * TILE + x % TILE]
            };
            for (c, g) in grain.iter().enumerate() {
                let v = between(&light, (dims.0, dims.1, 3), x, y, c) + g;
                img[i * ch + c] += (v - img[i * ch + c]) * weight;
            }
            painted += 1;
        }
    }
    painted
}
