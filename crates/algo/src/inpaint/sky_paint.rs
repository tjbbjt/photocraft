//! The filled sky painted instead of pieced: a smooth sky from the picture's clear sky around the hole, with the
//! picture's own grain, where the fill is open sky. Clouds come after, whole ([`super::clouds`]).
//!
//! Pieces of hazy cloud and sky copied side by side don't add up to one sky: their tones differ a little each, and
//! the fill came out blotchy, with flat grey planes and straight seams in a panorama's empty corners however the
//! pieces were evened afterwards. Here the sky's light is the picture's clear sky spread over the hole as a membrane
//! (per block, so it is smooth and meets the picture's sky all round), and its texture is the picture's own
//! fine grain, in tiles taken from its clear sky. The pieced fill stays near the horizon (the land's edge and the
//! haze above it) and beside the picture's clouds (they go on into the fill), fading into the painted sky.

use super::Px;
use super::sky::Split;
use crate::poisson::membrane_fill;

/// The block the sky's light is measured and spread in, px.
const BLOCK: usize = 32;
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

/// Paints the open sky of the hole in `img` (`w` × `h`, `ch` channels, the first three colour) above the horizon
/// (`horizon_at(x)`, the first row of land), as the module says. The number of pixels painted (any part).
pub(super) fn paint(img: &mut [f32], px: &[Px], (w, h, ch): (usize, usize, usize), horizon_at: impl Fn(i32) -> i32, seed: u64) -> usize {
    if ch < 3 || w < BLOCK || h < BLOCK || img.len() < w * h * ch || px.len() < w * h {
        return 0;
    }
    let horizon: Vec<usize> = (0..w).map(|x| horizon_at(x as i32).clamp(0, h as i32) as usize).collect();
    let picture = |i: usize| matches!(px[i], Px::Source | Px::Known);
    let sky = |i: usize| i / w < horizon[i % w];
    // Cloud and sky told apart over the picture's sky; none told apart: all of it is sky.
    let samples: Vec<usize> = (0..h).step_by(4).flat_map(|y| (0..w).step_by(4).map(move |x| y * w + x)).filter(|&i| picture(i) && sky(i)).collect();
    let split = Split::of(img, ch, &samples);
    let cloudiness = |i: usize| split.as_ref().map_or(0.0, |s| s.cloudiness(img, ch, i));
    // Per block: the known clear sky's colour, how much of the block it is, and whether the picture has cloud there.
    let (bw, bh) = (w.div_ceil(BLOCK), h.div_ceil(BLOCK));
    let mut sum = vec![0f64; bw * bh * 3];
    let mut clear = vec![0u32; bw * bh];
    let mut cloud = vec![0u32; bw * bh];
    let mut holes = vec![0u32; bw * bh];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let b = (y / BLOCK) * bw + x / BLOCK;
            if px[i] == Px::Hole {
                holes[b] += u32::from(y < horizon[x]);
                continue;
            }
            if !picture(i) || y >= horizon[x] {
                continue;
            }
            let c = cloudiness(i);
            if c < CLEAR {
                clear[b] += 1;
                for k in 0..3 {
                    sum[b * 3 + k] += f64::from(img[i * ch + k]);
                }
            } else if c > CLOUD {
                cloud[b] += 1;
            }
        }
    }
    if holes.iter().all(|n| *n == 0) {
        return 0;
    }
    let area = (BLOCK * BLOCK) as f32;
    let known: Vec<bool> = clear.iter().map(|&n| n as f32 >= CLEAR_SHARE * area).collect();
    if !known.iter().any(|k| *k) {
        return 0;
    }
    let mut light = vec![0f32; bw * bh * 3];
    for b in 0..bw * bh {
        if known[b] {
            for k in 0..3 {
                light[b * 3 + k] = (sum[b * 3 + k] / f64::from(clear[b])) as f32;
            }
        }
    }
    let unknown: Vec<bool> = known.iter().map(|k| !k).collect();
    let light = membrane_fill(bw, bh, 3, &light, &unknown);
    // Blocks from the picture's clouds (eight ways).
    let mut from_cloud = vec![f32::MAX; bw * bh];
    let mut queue = std::collections::VecDeque::new();
    for b in 0..bw * bh {
        if cloud[b] as f32 >= area / 16.0 {
            from_cloud[b] = 0.0;
            queue.push_back(b);
        }
    }
    while let Some(b) = queue.pop_front() {
        let next = from_cloud[b] + 1.0;
        if next > FROM_CLOUD + 1.0 {
            continue;
        }
        let (bx, by) = (b % bw, b / bw);
        for ny in by.saturating_sub(1)..(by + 2).min(bh) {
            for nx in bx.saturating_sub(1)..(bx + 2).min(bw) {
                let n = ny * bw + nx;
                if from_cloud[n] > next {
                    from_cloud[n] = next;
                    queue.push_back(n);
                }
            }
        }
    }
    let open: Vec<f32> = from_cloud.iter().map(|&d| smooth((d - 0.5) / FROM_CLOUD)).collect();
    // The grain: tiles of the picture's clear sky less its light there.
    let full = |b: usize| clear[b] as f32 >= TILE_SHARE * area;
    let per = TILE / BLOCK;
    let mut spots: Vec<(usize, usize)> = Vec::new();
    for ty in 0..h / TILE {
        for tx in 0..w / TILE {
            let all = (0..per).all(|dy| (0..per).all(|dx| full((ty * per + dy) * bw + tx * per + dx)));
            if all {
                spots.push((tx * TILE, ty * TILE));
            }
        }
    }
    let mut tiles: Vec<Vec<[f32; 3]>> = Vec::new();
    if !spots.is_empty() {
        let mut state = seed ^ 0x5EED_6A1A;
        for _ in 0..TILES.min(spots.len()) {
            state = mix64(state);
            let (x0, y0) = spots[(state % spots.len() as u64) as usize];
            let tile: Vec<[f32; 3]> = (0..TILE * TILE)
                .map(|k| {
                    let (x, y) = (x0 + k % TILE, y0 + k / TILE);
                    let i = y * w + x;
                    [0, 1, 2].map(|c| img[i * ch + c] - between(&light, (bw, bh, 3), x, y, c))
                })
                .collect();
            tiles.push(tile);
        }
    }
    // Near the horizon the pieced fill stays (the land's edge and the haze above it).
    let (keep, fade) = ((h / 100).max(8) as f32, (h / 50).max(16) as f32);
    let mut painted = 0usize;
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if px[i] != Px::Hole || y >= horizon[x] {
                continue;
            }
            let above = (horizon[x] - y) as f32;
            let weight = smooth((above - keep) / fade) * between(&open, (bw, bh, 1), x, y, 0);
            if weight <= 0.0 {
                continue;
            }
            let grain = if tiles.is_empty() {
                [0.0; 3]
            } else {
                let cell = mix64(seed ^ (((y / TILE) as u64) << 32) ^ (x / TILE) as u64);
                tiles[(cell % tiles.len() as u64) as usize][(y % TILE) * TILE + x % TILE]
            };
            for c in 0..3 {
                let v = between(&light, (bw, bh, 3), x, y, c) + grain[c];
                img[i * ch + c] += (v - img[i * ch + c]) * weight;
            }
            painted += 1;
        }
    }
    painted
}
