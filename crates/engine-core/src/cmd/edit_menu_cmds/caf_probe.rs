//! A probe for the sky fill, run by hand (`pc-check.sh caf`), never by the test suite: it fills one picture with
//! Content-Aware Fill several ways and writes each result, and a sheet of them side by side, so a flaw can be traced
//! to the stage it comes from by which ways show it and which don't.
//!
//! - `PC_CAF_IMAGE`: the picture (any format PhotoCraft opens).
//! - `PC_CAF_MASK`: a picture of the same size, white where the fill goes; or `alpha`: the fill goes where the picture
//!   is transparent (a stitched panorama's empty corners), as a selection of its transparency would.
//! - `PC_CAF_OUT`: the folder the results go in: `caf-1.png` … and `caf-sheet.png`, the results in order from the
//!   left, each with as many white squares at its top as its number.
//! - `PC_CAF_PARAMS` (optional): JSON merged into every fill's parameters (`{"method": "classic"}`).
//! - `PC_CAF_TOP` (optional, 10 if not given): how many of the best ways are shown (below).
//!
//! Without the three paths it does nothing.
//!
//! Each way is measured too (`caf probe <n> measure: …`, and all of them in `caf-measures.txt`), so a change shows
//! whether it helped without judging shrunk pictures by eye:
//! - edge: per 64 px block along the edge where the picture is smooth, the fill's first 4 px against the picture's
//!   first 4 (the step) and against both it and the fill 9–16 px in (a line along the edge: + light, − dark);
//! - blotch: per 16 px block of smooth sky, how far its mean strays from its smooth neighbours', at the 50th and
//!   90th percentile, in the fill and in the picture (the ratio: how much blotchier the fill is);
//! - straight: px per thousand of the fill (and of the picture) on a straight run of 48 px or more along a step of
//!   brightness, across or down (the hard lines of a cut);
//! - seam: per 64 px block along the edge, cloud or not, the fill's first 32 px against the picture's first 32 in
//!   brightness (the mean difference) and in texture (the median ratio of their spreads: below 1, a smoother fill);
//! - lines: straight edges 240 px or longer at any angle (a 4× smaller picture's brightness edges voting for lines), in
//!   the fill and in the picture (its horizon), and the longest in the fill.
//!
//! The ways are a grid of the guided fill's settings, too many to look at, so all of them are ranked by their
//! measures (the sum of their places by blotch, seam, straight runs, edge step and texture, lowest best; the ranking
//! at the end of `caf-measures.txt`) and only the best `PC_CAF_TOP`, and the first way if it isn't among them, get
//! their `caf-<n>.png`, a place on the sheet and a row of crops, best first. The rest are left in no file.
//!
//! `caf-crops-<k>.png` has place `k` alone at full size for each way shown, two a row, the picture as given first.
//!
//! `caf-crops.png` has, for each way shown in a row, the same places at full size: where the first way's fill is
//! blotchiest, the fill's top-left corner, the left strip's edge at the blotchiest place's height, where the hole
//! along the top reaches lowest left of the middle, and any `PC_CAF_CROPS` (`x,y;x,y`). Its first row is the picture
//! as given at those places: over a checkerboard where it is transparent, the fill's edge in magenta. The ways with a
//! fill model (LaMa, MI-GAN) are
//! left out, saying so, when the model's file isn't in the models folder.

use super::*;
use photocraft_algo::inpaint::{SkyStage, leave_out_sky_stages, set_sky_cloud_amount, set_sky_stamps_reach_picture};

/// LaMa alone, kept for its fill evened to the edge ([`joins`]).
const LAMA: &str = "LaMa alone";

/// The ways the picture is filled: a name, the parameters over the base ones, the sky stages left out, and the share
/// of cloud around above which the pieced fill goes on deep in a hole (none: the fill's own).
///
/// One way the picture is filled: its name, the parameters over the base ones, the sky stages left out, the multiple
/// of cloud stamped (none: as the fill has it) and whether stamps may reach the picture's cloud.
type Way = (String, Value, Vec<SkyStage>, Option<f32>, bool);

/// Round 171, judged by eye: way 2 (with caps) was best in the left strip, its clouds the size of the picture's;
/// the whole clouds elsewhere were small and looked pasted, two and three times as many changed little. The debug
/// pictures showed why: a whole cloud's box had to be all free hole, and the strip is narrow, so only small clouds
/// fitted. Stamps may now reach over the picture where it is cloud (drawn only in the hole, fading out toward
/// anything else). Clouds are also labelled eight ways now: the corner's cap cut its cloud in a straight diagonal
/// where a part touching only at a corner had counted as another cloud. Each way's fill is `(name, parameters,
/// stages left out, cloud amount, whether stamps reach the picture)`.
fn ways() -> Vec<Way> {
    use SkyStage::{CloudCaps, EdgeTone};
    let placed = json!({"method": "lama", "stamp": true, "matchDepth": true, "evenGuide": false, "guideFinest": 3});
    let way = |name: &str, left_out: Vec<SkyStage>, amount: Option<f32>, reach: bool| (name.to_string(), placed.clone(), left_out, amount, reach);
    vec![
        ("every stage, painted sky".to_string(), json!({}), vec![], None, false),
        way("eighth size, no edge tone, with caps (round 171's 2)", vec![EdgeTone], None, false),
        way("eighth size, no edge tone, no caps (round 171's 3)", vec![EdgeTone, CloudCaps], None, false),
        way("eighth size, no edge tone, with caps, stamps reach the picture", vec![EdgeTone], None, true),
        way("eighth size, no edge tone, no caps, stamps reach the picture", vec![EdgeTone, CloudCaps], None, true),
        way("eighth size, no edge tone, with caps, stamps reach the picture, twice the clouds", vec![EdgeTone], Some(2.0), true),
        way("eighth size, no edge tone, no caps, stamps reach the picture, twice the clouds", vec![EdgeTone, CloudCaps], Some(2.0), true),
    ]
}

/// The model files `params`' method needs that aren't in the models folder.
fn missing_models(params: &Value) -> Vec<std::path::PathBuf> {
    use photocraft_inpaint_models::{LAMA_FILE, MIGAN_FILE, models_dir};
    let files: &[&str] = match params.get("method").and_then(Value::as_str) {
        Some("lama") => &[LAMA_FILE],
        Some("migan") => &[MIGAN_FILE],
        Some("mix") => &[LAMA_FILE, MIGAN_FILE],
        _ => &[],
    };
    files.iter().map(|f| models_dir().join(f)).filter(|p| !p.is_file()).collect()
}

/// A picture's luminance (Rec. 709 weights on its values as stored).
fn luma(px: &[[f32; 4]]) -> Vec<f32> {
    px.iter().map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).collect()
}

/// Steps (four ways) from the nearest pixel of `from` to each pixel of `within`, up to `most` (`u8::MAX` beyond).
fn steps(from: &[bool], within: &[bool], (w, h): (usize, usize), most: u8) -> Vec<u8> {
    let mut d = vec![u8::MAX; w * h];
    let mut queue = std::collections::VecDeque::new();
    for (i, _) in from.iter().enumerate().take(w * h).filter(|(_, f)| **f) {
        d[i] = 0;
        queue.push_back(i);
    }
    while let Some(i) = queue.pop_front() {
        let next = d[i].saturating_add(1);
        if next > most {
            continue;
        }
        let (x, y) = (i % w, i / w);
        for n in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
            if within[n] && d[n] > next {
                d[n] = next;
                queue.push_back(n);
            }
        }
    }
    d
}

/// One way's numbers (see the module's notes).
struct Measures {
    step: f32,
    line: f32,
    line_abs: f32,
    edge_blocks: usize,
    blotch_fill: (f32, f32),
    blotch_picture: (f32, f32),
    straight_fill: f32,
    straight_picture: f32,
    seam: f32,
    texture: f32,
    lines_fill: usize,
    lines_picture: usize,
    longest_fill: usize,
    /// The middle of the fill's blotchiest smooth block.
    worst: (usize, usize),
}

impl std::fmt::Display for Measures {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ratio = self.blotch_fill.1 / self.blotch_picture.1.max(1e-6);
        write!(
            f,
            "edge step {:.4}, line {:+.4} (|line| {:.4}) over {} blocks; blotch fill {:.4}/{:.4} picture {:.4}/{:.4} (p90 ratio {:.2}); \
             straight fill {:.2}/1000 picture {:.2}/1000; seam {:.4}, texture {:.2}; lines fill {} (longest {} px) picture {}; \
             blotchiest at {:?}",
            self.step,
            self.line,
            self.line_abs,
            self.edge_blocks,
            self.blotch_fill.0,
            self.blotch_fill.1,
            self.blotch_picture.0,
            self.blotch_picture.1,
            ratio,
            self.straight_fill,
            self.straight_picture,
            self.seam,
            self.texture,
            self.lines_fill,
            self.longest_fill,
            self.lines_picture,
            self.worst
        )
    }
}

/// The 50th and 90th percentiles of `v` (0 when empty).
fn percentiles(mut v: Vec<f32>) -> (f32, f32) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    v.sort_by(f32::total_cmp);
    let at = |q: f32| v[((v.len() - 1) as f32 * q).round() as usize];
    (at(0.5), at(0.9))
}

/// Measures the fill in `px` (`w` × `h`), filled where `fill` is set.
fn measure(px: &[[f32; 4]], fill: &[bool], (w, h): (usize, usize)) -> Measures {
    let l = luma(px);
    let edge = edge_measures(&l, fill, (w, h));
    let (lines_fill, longest_fill, lines_picture) = long_lines(&l, fill, (w, h));
    let (blotch_fill, blotch_picture, worst) = blotch(&l, fill, (w, h));
    let (straight_fill, straight_picture) = straight_runs(&l, fill, (w, h));
    let filled = fill.iter().filter(|f| **f).count().max(1) as f32;
    let pictured = (w * h).saturating_sub(filled as usize).max(1) as f32;
    Measures {
        step: edge.0,
        line: edge.1,
        line_abs: edge.2,
        edge_blocks: edge.3,
        blotch_fill,
        blotch_picture,
        straight_fill: straight_fill as f32 * 1000.0 / filled,
        straight_picture: straight_picture as f32 * 1000.0 / pictured,
        seam: edge.4,
        texture: edge.5,
        lines_fill,
        lines_picture,
        longest_fill,
        worst,
    }
}

/// The edge's numbers (see the module's notes): step, line, |line|, blocks measured, seam, texture.
fn edge_measures(l: &[f32], fill: &[bool], (w, h): (usize, usize)) -> (f32, f32, f32, usize, f32, f32) {
    let picture: Vec<bool> = fill.iter().map(|f| !f).collect();
    let into_fill = steps(&picture, fill, (w, h), 32);
    let into_picture = steps(fill, &picture, (w, h), 32);
    // Edge: per 64 px block, the fill near the edge, the fill further in, and the picture near it.
    const E: usize = 64;
    let (ew, eh) = (w.div_ceil(E), h.div_ceil(E));
    let mut sums = vec![[0f64; 7]; ew * eh]; // near sum, n; mid sum, n; picture sum, sum of squares, n
    let mut bands = vec![[0f64; 6]; ew * eh]; // fill within 32 px: sum, squares, n; picture within 32 px: the same
    for (i, &is_fill) in fill.iter().enumerate().take(w * h) {
        let b = (i / w / E) * ew + (i % w) / E;
        let v = f64::from(l[i]);
        let band = &mut bands[b];
        let d = if is_fill { into_fill[i] } else { into_picture[i] };
        if (1..=32).contains(&d) {
            let k = if is_fill { 0 } else { 3 };
            (band[k], band[k + 1], band[k + 2]) = (band[k] + v, band[k + 1] + v * v, band[k + 2] + 1.0);
        }
        let s = &mut sums[b];
        if is_fill {
            match into_fill[i] {
                1..=4 => (s[0], s[1]) = (s[0] + v, s[1] + 1.0),
                9..=16 => (s[2], s[3]) = (s[2] + v, s[3] + 1.0),
                _ => {}
            }
        } else if (1..=4).contains(&d) {
            (s[4], s[5], s[6]) = (s[4] + v, s[5] + v * v, s[6] + 1.0);
        }
    }
    let (mut step, mut line, mut line_abs, mut edge_blocks) = (0f64, 0f64, 0f64, 0usize);
    for s in &sums {
        if s[1] < 32.0 || s[3] < 32.0 || s[6] < 32.0 {
            continue;
        }
        let (near, mid, pic) = (s[0] / s[1], s[2] / s[3], s[4] / s[6]);
        let spread = (s[5] / s[6] - pic * pic).max(0.0).sqrt();
        if spread > 0.02 {
            continue;
        }
        let l = near - 0.5 * (pic + mid);
        step += (near - pic).abs();
        line += l;
        line_abs += l.abs();
        edge_blocks += 1;
    }
    let per = edge_blocks.max(1) as f64;
    let (mut seam, mut seams, mut textures) = (0f64, 0usize, Vec::new());
    for band in &bands {
        if band[2] < 128.0 || band[5] < 128.0 {
            continue;
        }
        let (mf, mp) = (band[0] / band[2], band[3] / band[5]);
        let (sf, sp) = ((band[1] / band[2] - mf * mf).max(0.0).sqrt(), (band[4] / band[5] - mp * mp).max(0.0).sqrt());
        seam += (mf - mp).abs();
        seams += 1;
        if sp > 1e-4 {
            textures.push((sf / sp) as f32);
        }
    }
    ((step / per) as f32, (line / per) as f32, (line_abs / per) as f32, edge_blocks, (seam / seams.max(1) as f64) as f32, percentiles(textures).0)
}

/// Blotchiness (see the module's notes): the fill's and the picture's percentiles, and the middle of the fill's
/// blotchiest smooth block.
fn blotch(l: &[f32], fill: &[bool], (w, h): (usize, usize)) -> ((f32, f32), (f32, f32), (usize, usize)) {
    // Blotch: per 16 px block wholly fill or wholly picture, its mean and spread; a smooth block (sky) against the
    // mean of its smooth neighbours of the same kind.
    const B: usize = 16;
    let (bw, bh) = (w / B, h / B);
    let mut blocks: Vec<Option<(bool, f32, f32)>> = vec![None; bw * bh]; // (is fill, mean, spread)
    for by in 0..bh {
        for bx in 0..bw {
            let first = fill[by * B * w + bx * B];
            let (mut sum, mut sq, mut same) = (0f64, 0f64, true);
            for y in by * B..(by + 1) * B {
                for x in bx * B..(bx + 1) * B {
                    let i = y * w + x;
                    same &= fill[i] == first;
                    let v = f64::from(l[i]);
                    sum += v;
                    sq += v * v;
                }
            }
            if same {
                let n = (B * B) as f64;
                let mean = sum / n;
                blocks[by * bw + bx] = Some((first, mean as f32, (sq / n - mean * mean).max(0.0).sqrt() as f32));
            }
        }
    }
    const SMOOTH: f32 = 0.012;
    let (mut in_fill, mut in_picture, mut worst) = (Vec::new(), Vec::new(), (0.0f32, (0usize, 0usize)));
    for by in 1..bh.saturating_sub(1) {
        for bx in 1..bw.saturating_sub(1) {
            let Some((kind, mean, spread)) = blocks[by * bw + bx] else { continue };
            if spread > SMOOTH {
                continue;
            }
            let around: Vec<f32> = [(0, 0), (1, 0), (2, 0), (0, 1), (2, 1), (0, 2), (1, 2), (2, 2)]
                .iter()
                .filter_map(|&(dx, dy)| blocks[(by + dy - 1) * bw + bx + dx - 1])
                .filter(|&(k, _, sp)| k == kind && sp <= SMOOTH)
                .map(|(_, m, _)| m)
                .collect();
            if around.len() < 6 {
                continue;
            }
            let stray = (mean - around.iter().sum::<f32>() / around.len() as f32).abs();
            if kind {
                in_fill.push(stray);
                if stray > worst.0 {
                    worst = (stray, (bx * B + B / 2, by * B + B / 2));
                }
            } else {
                in_picture.push(stray);
            }
        }
    }
    (percentiles(in_fill), percentiles(in_picture), worst.1)
}

/// Pixels on straight runs (see the module's notes), in the fill and in the picture.
fn straight_runs(l: &[f32], fill: &[bool], (w, h): (usize, usize)) -> (usize, usize) {
    // Straight: runs of 48 px or more along a step of brightness, across (between two rows) and down.
    const RUN: usize = 48;
    const EDGE: f32 = 0.025;
    let (mut straight_fill, mut straight_picture) = (0usize, 0usize);
    let mut count = |run: usize, kind: Option<bool>| {
        if run >= RUN {
            match kind {
                Some(true) => straight_fill += run,
                Some(false) => straight_picture += run,
                None => {}
            }
        }
    };
    // A pair counts for the fill when either pixel is fill, for the picture when both are picture.
    let kind_of = |a: usize, b: usize| if fill[a] || fill[b] { Some(true) } else { Some(false) };
    for y in 0..h.saturating_sub(1) {
        let (mut run, mut sign, mut kind) = (0usize, 0i8, None);
        for x in 0..w {
            let (a, b) = (y * w + x, (y + 1) * w + x);
            let d = l[b] - l[a];
            let s = if d > EDGE {
                1
            } else if d < -EDGE {
                -1
            } else {
                0
            };
            let k = kind_of(a, b);
            if s != 0 && s == sign && k == kind {
                run += 1;
            } else {
                count(run, kind);
                (run, sign, kind) = (usize::from(s != 0), s, k);
            }
        }
        count(run, kind);
    }
    for x in 0..w.saturating_sub(1) {
        let (mut run, mut sign, mut kind) = (0usize, 0i8, None);
        for y in 0..h {
            let (a, b) = (y * w + x, y * w + x + 1);
            let d = l[b] - l[a];
            let s = if d > EDGE {
                1
            } else if d < -EDGE {
                -1
            } else {
                0
            };
            let k = kind_of(a, b);
            if s != 0 && s == sign && k == kind {
                run += 1;
            } else {
                count(run, kind);
                (run, sign, kind) = (usize::from(s != 0), s, k);
            }
        }
        count(run, kind);
    }
    (straight_fill, straight_picture)
}

/// Straight brightness edges 240 px or longer at any angle: on the luminance `l` (`w` × `h`) shrunk 4×, each pixel
/// with a strong gradient votes for the lines through it near its edge's direction (2° steps, 2 px apart); a line is
/// a vote count of 60 or more that is the most in its neighbourhood. Pixels wholly in the fill vote for the fill's,
/// wholly in the picture for the picture's. The fill's lines, the longest of them (px at full size), the picture's.
fn long_lines(l: &[f32], fill: &[bool], (w, h): (usize, usize)) -> (usize, usize, usize) {
    const S: usize = 4;
    const ANGLES: usize = 90;
    const MIN_VOTES: u32 = 60;
    let (sw, sh) = (w / S, h / S);
    if sw < 3 || sh < 3 {
        return (0, 0, 0);
    }
    let mut small = vec![0f32; sw * sh];
    let mut kind = vec![None; sw * sh];
    for y in 0..sh {
        for x in 0..sw {
            let (mut sum, mut filled) = (0f32, 0usize);
            for dy in 0..S {
                for dx in 0..S {
                    let i = (y * S + dy) * w + x * S + dx;
                    sum += l[i];
                    filled += usize::from(fill[i]);
                }
            }
            small[y * sw + x] = sum / (S * S) as f32;
            kind[y * sw + x] = match filled {
                0 => Some(false),
                n if n == S * S => Some(true),
                _ => None,
            };
        }
    }
    let diag = ((sw * sw + sh * sh) as f32).sqrt();
    let rhos = diag as usize + 2; // rho in 2 px steps over -diag..diag
    let (cos, sin): (Vec<f32>, Vec<f32>) = (0..ANGLES).map(|a| a as f32 * std::f32::consts::PI / ANGLES as f32).map(|t| (t.cos(), t.sin())).unzip();
    let mut votes = [vec![0u32; ANGLES * rhos], vec![0u32; ANGLES * rhos]];
    for y in 1..sh - 1 {
        for x in 1..sw - 1 {
            let i = y * sw + x;
            let Some(k) = kind[i] else { continue };
            let (gx, gy) = ((small[i + 1] - small[i - 1]) * 0.5, (small[i + sw] - small[i - sw]) * 0.5);
            if gx * gx + gy * gy < 0.02 * 0.02 {
                continue;
            }
            // The line's normal is the gradient's direction: vote within 6° of it.
            let normal = gy.atan2(gx).rem_euclid(std::f32::consts::PI);
            let a0 = (normal / std::f32::consts::PI * ANGLES as f32).round() as i32;
            for da in -3..=3 {
                let a = (a0 + da).rem_euclid(ANGLES as i32) as usize;
                let rho = x as f32 * cos[a] + y as f32 * sin[a];
                let r = ((rho + diag) / 2.0) as usize;
                if r < rhos {
                    votes[usize::from(k)][a * rhos + r] += 1;
                }
            }
        }
    }
    let peaks = |v: &[u32]| -> (usize, u32) {
        let (mut n, mut most) = (0usize, 0u32);
        for a in 0..ANGLES {
            for r in 0..rhos {
                let c = v[a * rhos + r];
                if c < MIN_VOTES {
                    continue;
                }
                let biggest = (-2i32..=2).all(|da| {
                    (-2i32..=2).all(|dr| {
                        let (na, nr) = ((a as i32 + da).rem_euclid(ANGLES as i32) as usize, r as i32 + dr);
                        (da == 0 && dr == 0)
                            || nr < 0
                            || nr >= rhos as i32
                            || v[na * rhos + nr as usize] < c
                            || (v[na * rhos + nr as usize] == c && (da, dr) > (0, 0))
                    })
                });
                if biggest {
                    n += 1;
                    most = most.max(c);
                }
            }
        }
        (n, most)
    };
    let (fill_lines, longest) = peaks(&votes[1]);
    let (picture_lines, _) = peaks(&votes[0]);
    (fill_lines, longest as usize * S, picture_lines)
}

/// The `cw` × `ch` piece of `px` (`w` × `h`) around (`cx`, `cy`), kept inside the picture.
fn crop(px: &[[f32; 4]], (w, h): (usize, usize), (cx, cy): (usize, usize), (cw, ch): (usize, usize)) -> Vec<[f32; 4]> {
    let (cw, ch) = (cw.min(w), ch.min(h));
    let x0 = cx.saturating_sub(cw / 2).min(w - cw);
    let y0 = cy.saturating_sub(ch / 2).min(h - ch);
    (0..ch).flat_map(|y| px[(y0 + y) * w + x0..(y0 + y) * w + x0 + cw].iter().copied()).collect()
}

/// The crops' first row: the picture as given at the places `at`, over a checkerboard where it is transparent, with
/// the edge of the fill (`holes`) in magenta.
fn given_row(given: &[[f32; 4]], holes: &[bool], (w, h): (usize, usize), at: &[(usize, usize)], size: (usize, usize)) -> Vec<[f32; 4]> {
    let shown = |x: usize, y: usize| {
        let i = y * w + x;
        let outside = |inside: bool, j: usize| inside && !holes[j];
        if holes[i] && (outside(x > 0, i.wrapping_sub(1)) || outside(x + 1 < w, i + 1) || outside(y > 0, i.wrapping_sub(w)) || outside(y + 1 < h, i + w)) {
            return [1.0, 0.0, 1.0, 1.0];
        }
        let [r, g, b, a] = given[i];
        let check = if (x / 16 + y / 16).is_multiple_of(2) { 0.35 } else { 0.5 };
        [r * a + check * (1.0 - a), g * a + check * (1.0 - a), b * a + check * (1.0 - a), 1.0]
    };
    // Placed as `crop` places them.
    let (cw, ch) = (size.0.min(w), size.1.min(h));
    let origins: Vec<(usize, usize)> = at.iter().map(|&(cx, cy)| (cx.saturating_sub(cw / 2).min(w - cw), cy.saturating_sub(ch / 2).min(h - ch))).collect();
    let mut row = Vec::with_capacity((at.len() * (cw + 8)) * ch);
    for y in 0..ch {
        for (k, &(x0, y0)) in origins.iter().enumerate() {
            if k > 0 {
                row.extend(std::iter::repeat_n([0.15, 0.15, 0.15, 1.0], 8));
            }
            row.extend((0..cw).map(|x| shown(x0 + x, y0 + y)));
        }
    }
    row
}

/// Where the hole along the picture's left side ends at row `y` (the left strip's edge), if the row starts in the hole.
fn left_edge(holes: &[bool], (w, h): (usize, usize), y: usize) -> Option<(usize, usize)> {
    let y = y.min(h.saturating_sub(1));
    let row = &holes[y * w..(y + 1) * w];
    (row.first() == Some(&true)).then(|| (row.iter().position(|h| !*h).unwrap_or(w), y))
}

/// Where the hole along the picture's top reaches lowest between a quarter and a half of the way across (where
/// clouds are seeded into the top of the fill), if the top is in the hole there.
fn seed_top(holes: &[bool], (w, h): (usize, usize)) -> Option<(usize, usize)> {
    (w / 4..w / 2).step_by(16).filter(|&x| holes[x]).map(|x| (x, (0..h).find(|&y| !holes[y * w + x]).unwrap_or(h))).max_by_key(|&(_, depth)| depth)
}

/// `r`'s width and height, as the pixel arithmetic here takes them.
fn size(r: Rect) -> (i32, i32) {
    (r.width() as i32, r.height() as i32)
}

/// The picture at `path` as RGBA, with its size.
fn read(path: &str) -> (Vec<[f32; 4]>, i32, i32) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let doc = photocraft_io::import(path, &bytes).unwrap_or_else(|e| panic!("{path}: {e}")).document;
    let rect = doc.bounds();
    let mut px = vec![[0.0; 4]; (rect.width() * rect.height()) as usize];
    let surf = doc.layers.iter().find_map(|layer| layer.surface()).unwrap_or_else(|| panic!("{path}: no pixel layer"));
    surf.read_rgba_into(rect, &mut px);
    let (w, h) = size(rect);
    (px, w, h)
}

/// `px` (`w` × `h`) shrunk to `th` rows, with `n` white squares along its top.
fn shrunk(px: &[[f32; 4]], (w, h): (i32, i32), th: i32, n: usize) -> (Vec<[f32; 4]>, i32) {
    let f = (h as f32 / th as f32).max(1.0);
    let tw = ((w as f32 / f).round() as i32).max(1);
    let mut out = vec![[0.0; 4]; (tw * th) as usize];
    for y in 0..th {
        for x in 0..tw {
            let (x0, y0) = ((x as f32 * f) as i32, (y as f32 * f) as i32);
            let (x1, y1) = ((((x + 1) as f32 * f) as i32).max(x0 + 1).min(w), (((y + 1) as f32 * f) as i32).max(y0 + 1).min(h));
            let mut sum = [0.0f32; 4];
            for sy in y0..y1.min(h) {
                for sx in x0..x1.min(w) {
                    let p = px[(sy * w + sx) as usize];
                    for (total, v) in sum.iter_mut().zip(p) {
                        *total += v;
                    }
                }
            }
            let count = ((y1.min(h) - y0) * (x1.min(w) - x0)).max(1) as f32;
            out[(y * tw + x) as usize] = [sum[0] / count, sum[1] / count, sum[2] / count, 1.0];
        }
    }
    let side = (th / 40).max(6);
    for k in 0..n as i32 {
        for y in side..2 * side {
            for x in side + k * 2 * side..2 * side + k * 2 * side {
                if x < tw {
                    out[(y * tw + x) as usize] = [1.0, 1.0, 1.0, 1.0];
                }
            }
        }
    }
    (out, tw)
}

/// With `PHOTOCRAFT_CAF_DEBUG`, each fill writes its marked pictures as `caf-debug-*.ppm` beside the scratch folder (else
/// in the temporary folder), named by size only, so the next way's overwrite them: way `n`'s go to `out` as
/// `caf-<n>-debug-*.ppm`.
/// The debug picture at `from` (binary PPM, 8 bits a channel) written as PNG at `to`; false if it isn't one.
fn ppm_as_png(from: &std::path::Path, to: &std::path::Path) -> bool {
    let Ok(bytes) = std::fs::read(from) else { return false };
    // The header: P6, width, height and largest value, each after white space; then one white space and the pixels.
    let mut fields = Vec::new();
    let mut at = 0;
    while fields.len() < 4 && at < bytes.len() {
        while bytes.get(at).is_some_and(u8::is_ascii_whitespace) {
            at += 1;
        }
        let start = at;
        while bytes.get(at).is_some_and(|b| !b.is_ascii_whitespace()) {
            at += 1;
        }
        fields.push(String::from_utf8_lossy(&bytes[start..at]).into_owned());
    }
    at += 1;
    let [kind, w, h, max] = fields.as_slice() else { return false };
    let (Ok(w), Ok(h)) = (w.parse::<usize>(), h.parse::<usize>()) else { return false };
    if kind.as_str() != "P6" || max.as_str() != "255" || bytes.len() < at + w * h * 3 {
        return false;
    }
    let px: Vec<[f32; 4]> =
        bytes[at..at + w * h * 3].as_chunks::<3>().0.iter().map(|p| [f32::from(p[0]) / 255.0, f32::from(p[1]) / 255.0, f32::from(p[2]) / 255.0, 1.0]).collect();
    write(&px, (w as i32, h as i32), to);
    true
}

fn keep_debug_pictures(out: &std::path::Path, n: usize) {
    let scratch = photocraft_raster::spill::stats().dir.and_then(|d| d.parent().map(std::path::Path::to_path_buf));
    for dir in scratch.into_iter().chain([std::env::temp_dir()]) {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(rest) = name.strip_prefix("caf-debug-").filter(|_| name.ends_with(".ppm")) {
                let to = out.join(format!("caf-{n}-debug-{rest}"));
                if std::fs::rename(entry.path(), &to).is_err() {
                    let _ = std::fs::copy(entry.path(), &to).and_then(|_| std::fs::remove_file(entry.path()));
                }
            }
        }
    }
}

/// A one-layer document of `px` (`w` × `h`) written as a PNG to `path`.
fn write(px: &[[f32; 4]], (w, h): (i32, i32), path: &std::path::Path) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": w, "height": h, "depth": 8, "background": "white"})).unwrap();
    s.edit("probe", |doc, active| {
        let surf = doc.layer_mut(active.ok_or(EngineError::NoDocument)?).and_then(Layer::surface_mut).ok_or(EngineError::NoDocument)?;
        let format = surf.format();
        let mut data = vec![0.0; px.len() * format.channels()];
        for (p, out) in px.iter().zip(data.chunks_exact_mut(format.channels())) {
            from_rgba_into(&format, *p, out);
        }
        surf.write_region(Rect::new(0, 0, w, h), &data);
        Ok(())
    })
    .unwrap();
    let bytes = photocraft_io::export(&s.active().unwrap().doc, "png", &photocraft_io::ExportOptions::default()).unwrap().bytes;
    std::fs::write(path, bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

/// What the probe writes as it goes: every way's fill and measures ([`Board::record`]), then the sheet and crops of
/// the ways shown ([`Board::display`]).
struct Board {
    out: std::path::PathBuf,
    /// Where every way's fill waits until the best are picked (removed at the end).
    all: std::path::PathBuf,
    size: (usize, usize),
    holes: Vec<bool>,
    rows: i32,
    corner: (usize, usize),
    more: Vec<(usize, usize)>,
    sheet: Vec<(Vec<[f32; 4]>, i32)>,
    crops: Vec<Vec<[f32; 4]>>,
    places: Option<Vec<(usize, usize)>>,
    measures: String,
    /// Each way recorded: its number, name and measures.
    recorded: Vec<(usize, String, Measures)>,
}

impl Board {
    fn note(&mut self, line: &str) {
        eprintln!("{line}");
        self.measures.push_str(line);
        self.measures.push('\n');
    }

    /// Way `n` (from 1), `name`, at the picture's size: its fill set aside, its debug pictures with it, and its
    /// measures. The first way recorded picks the places cropped.
    fn record(&mut self, px: &[[f32; 4]], n: usize, name: &str) {
        let (uw, uh) = self.size;
        write(px, (uw as i32, uh as i32), &self.all.join(format!("caf-{n}.png")));
        keep_debug_pictures(&self.all, n);
        let m = measure(px, &self.holes, (uw, uh));
        self.note(&format!("caf probe {n} measure: {name}: {m}"));
        let (holes, corner, more) = (&self.holes, self.corner, &self.more);
        self.places.get_or_insert_with(|| {
            let mut at = vec![m.worst, corner];
            at.extend(left_edge(holes, (uw, uh), m.worst.1));
            at.extend(seed_top(holes, (uw, uh)));
            at.extend(more.iter().copied());
            at
        });
        self.recorded.push((n, name.to_string(), m));
    }

    /// The recorded ways' numbers, best first: each measure (lowest best) gives every way its place, and the places
    /// are summed.
    fn ranked(&self) -> Vec<(usize, usize)> {
        let scores: Vec<[f32; 5]> = self
            .recorded
            .iter()
            .map(|(_, _, m)| {
                [m.blotch_fill.1 / m.blotch_picture.1.max(1e-6), m.seam, (m.straight_fill - m.straight_picture).max(0.0), m.step, (1.0 - m.texture).abs()]
            })
            .collect();
        let mut sums = vec![0usize; scores.len()];
        for k in 0..5 {
            for (sum, a) in sums.iter_mut().zip(&scores) {
                *sum += scores.iter().filter(|b| b[k] < a[k]).count();
            }
        }
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by_key(|&i| (sums[i], i));
        order.into_iter().map(|i| (i, sums[i])).collect()
    }

    /// Way `n` shown: its fill and debug pictures moved to `out`, a place on the sheet and a row of crops.
    fn display(&mut self, n: usize) {
        let (uw, uh) = self.size;
        let from = self.all.join(format!("caf-{n}.png"));
        let px = read(&from.to_string_lossy()).0;
        if let Ok(entries) = std::fs::read_dir(&self.all) {
            let mine = [format!("caf-{n}.png"), format!("caf-{n}-debug-")];
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if let Some(stem) = name.strip_suffix(".ppm").filter(|_| name.starts_with(&mine[1])) {
                    // A debug picture as PNG, which an attachment can carry.
                    if ppm_as_png(&entry.path(), &self.out.join(format!("{stem}.png"))) {
                        let _ = std::fs::remove_file(entry.path());
                    }
                } else if name == mine[0] || name.starts_with(&mine[1]) {
                    let _ = std::fs::rename(entry.path(), self.out.join(&name));
                }
            }
        }
        self.sheet.push(shrunk(&px, (uw as i32, uh as i32), self.rows, n));
        let at = self.places.clone().unwrap_or_default();
        let mut row = Vec::new();
        let pieces: Vec<Vec<[f32; 4]>> = at.iter().map(|&c| crop(&px, (uw, uh), c, CROP)).collect();
        let (cw, ch) = (CROP.0.min(uw), CROP.1.min(uh));
        for y in 0..ch {
            for (k, piece) in pieces.iter().enumerate() {
                if k > 0 {
                    row.extend(std::iter::repeat_n([0.15, 0.15, 0.15, 1.0], 8));
                }
                row.extend_from_slice(&piece[y * cw..(y + 1) * cw]);
            }
        }
        // The way's number as white squares along the top, as on the sheet.
        let rw = pieces.len() * (cw + 8) - 8;
        for k in 0..n {
            for y in 12..24 {
                for x in 12 + k * 24..24 + k * 24 {
                    if x < rw {
                        row[y * rw + x] = [1.0, 1.0, 1.0, 1.0];
                    }
                }
            }
        }
        self.crops.push(row);
    }
}

/// The size the crops are, at most.
const CROP: (usize, usize) = (1000, 625);

/// A fill kept for the joins, at 16 bits a channel (full-size pictures at 32 bits would take too much memory).
fn pack(px: &[[f32; 4]]) -> Vec<[u16; 4]> {
    px.iter().map(|p| p.map(|v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)).collect()
}

fn unpack(px: &[[u16; 4]]) -> Vec<[f32; 4]> {
    px.iter().map(|p| p.map(|v| f32::from(v) / 65535.0)).collect()
}

/// `fill` evened to the picture at the hole's edge ([`photocraft_algo::inpaint::even_to_edge`]).
fn evened_to_the_edge(fill: &[[f32; 4]], given: &[[f32; 4]], holes: &[bool], (w, h): (usize, usize)) -> Vec<[f32; 4]> {
    let mut flat: Vec<f32> = fill.iter().flatten().copied().collect();
    let given: Vec<f32> = given.iter().flatten().copied().collect();
    photocraft_algo::inpaint::even_to_edge(&mut flat, &given, holes, w, h, 4, 3);
    flat.as_chunks::<4>().0.to_vec()
}

/// The joins: LaMa evened to the edge (round 157's pick), to compare the stamped ways against.
fn joins(lama: &[[f32; 4]], given: &[[f32; 4]], holes: &[bool], size: (usize, usize)) -> Vec<(String, Vec<[f32; 4]>)> {
    vec![("LaMa evened to the edge".to_string(), evened_to_the_edge(lama, given, holes, size))]
}

#[test]
#[ignore = "a probe run by hand: pc-check.sh caf"]
fn caf_probe() {
    let (Ok(image), Ok(mask), Ok(out)) = (std::env::var("PC_CAF_IMAGE"), std::env::var("PC_CAF_MASK"), std::env::var("PC_CAF_OUT")) else {
        return;
    };
    let out = std::path::PathBuf::from(out);
    let extra: Value =
        std::env::var("PC_CAF_PARAMS").ok().filter(|p| !p.trim().is_empty()).map_or(json!({}), |p| serde_json::from_str(&p).expect("PC_CAF_PARAMS is JSON"));
    let bytes = std::fs::read(&image).unwrap_or_else(|e| panic!("{image}: {e}"));
    let doc = photocraft_io::import(&image, &bytes).unwrap_or_else(|e| panic!("{image}: {e}")).document;
    let fill: Vec<f32> = if mask == "alpha" {
        // Where the picture isn't wholly there: its own soft edge is filled too.
        read(&image).0.iter().map(|p| if p[3] < 0.99 { 1.0 } else { 0.0 }).collect()
    } else {
        read(&mask).0.iter().map(|p| if p[0] + p[1] + p[2] > 1.5 { 1.0 } else { 0.0 }).collect()
    };
    let (mw, mh) = size(doc.bounds());
    assert_eq!(fill.len(), (mw * mh) as usize, "the mask is the picture's size");
    // A run with nothing to fill writes the picture back unchanged every time: say so instead.
    assert!(
        fill.iter().any(|f| *f > 0.0),
        "nothing to fill: {}",
        if mask == "alpha" { "the picture has no transparent pixels (give the one from before the fill)" } else { "the mask has no white" }
    );
    let mut selection = Surface::new(PixelFormat::GRAY8);
    selection.write_region(Rect::new(0, 0, mw, mh), &fill);
    let rows = mh.min(1400);
    let (uw, uh) = (mw as usize, mh as usize);
    let holes: Vec<bool> = fill.iter().map(|f| *f > 0.0).collect();
    // The places cropped in every way: where the first way's fill is blotchiest, the fill's top-left corner, the left
    // edge of the hole at the blotchiest place's height (the left strip above the horizon), and where the top of the
    // hole is lowest a little left of the middle (where clouds are seeded into the top), each with `PC_CAF_CROPS`'s
    // `x,y;x,y` after them.
    let corner = {
        let first = holes.iter().position(|h| *h).unwrap_or(0);
        let left = (0..uw).find(|&x| (0..uh).any(|y| holes[y * uw + x])).unwrap_or(0);
        (left, first / uw)
    };
    let more: Vec<(usize, usize)> = std::env::var("PC_CAF_CROPS")
        .unwrap_or_default()
        .split(';')
        .filter_map(|p| p.split_once(',').and_then(|(x, y)| Some((x.trim().parse::<usize>().ok()?.min(uw - 1), y.trim().parse::<usize>().ok()?.min(uh - 1)))))
        .collect();
    let all = out.join("caf-all-ways");
    let _ = std::fs::remove_dir_all(&all);
    std::fs::create_dir_all(&all).unwrap_or_else(|e| panic!("{}: {e}", all.display()));
    let top: usize = std::env::var("PC_CAF_TOP").ok().and_then(|t| t.trim().parse().ok()).unwrap_or(10).max(1);
    let mut board = Board {
        out: out.clone(),
        all: all.clone(),
        size: (uw, uh),
        holes,
        rows,
        corner,
        more,
        sheet: Vec::new(),
        crops: Vec::new(),
        places: None,
        measures: String::new(),
        recorded: Vec::new(),
    };
    let mut kept: Option<Vec<[u16; 4]>> = None;
    let mut n = 0;
    for (name, over, left_out, amount, reach) in ways() {
        n += 1;
        let mut params = json!({"method": "classicDepth"});
        for source in [&over, &extra] {
            if let (Value::Object(base), Value::Object(more)) = (&mut params, source) {
                base.extend(more.clone());
            }
        }
        let missing = missing_models(&params);
        if !missing.is_empty() {
            board.note(&format!("caf probe {n}: {name} left out: no {}", missing.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(" or ")));
            continue;
        }
        leave_out_sky_stages(&left_out);
        set_sky_cloud_amount(amount);
        set_sky_stamps_reach_picture(reach);
        let mut s = crate::session();
        s.add_document(doc.clone(), None);
        let picked = selection.clone();
        s.edit("probe mask", |d, _| {
            d.selection = Some(picked);
            Ok(())
        })
        .unwrap();
        let started = std::time::Instant::now();
        let result = s.execute("edit.contentAwareFill", params.clone());
        leave_out_sky_stages(&[]);
        set_sky_cloud_amount(None);
        set_sky_stamps_reach_picture(false);
        eprintln!("caf probe {n}: {name} {params} in {:.1} s: {result:?}", started.elapsed().as_secs_f32());
        let st = s.active().unwrap();
        let rect = st.doc.bounds();
        let mut px = vec![[0.0; 4]; (rect.width() * rect.height()) as usize];
        st.doc.layers.iter().find_map(|layer| layer.surface()).unwrap().read_rgba_into(rect, &mut px);
        if (rect.width() as usize, rect.height() as usize) != (uw, uh) {
            board.note(&format!("caf probe {n}: {name} came back {}x{}, not the picture's size", rect.width(), rect.height()));
            continue;
        }
        if name == LAMA {
            kept = Some(pack(&px));
        }
        board.record(&px, n, &name);
    }
    // The joins of the fill kept above.
    if let Some(lama) = kept.take() {
        let given = read(&image).0;
        for (name, px) in joins(&unpack(&lama), &given, &board.holes, (uw, uh)) {
            n += 1;
            board.record(&px, n, &name);
        }
    }
    // The ranking, and the best ways (and the first) shown, best first.
    let ranked = board.ranked();
    board.note(&format!("caf probe ranking ({} ways; the sum of each way's places by blotch, seam, straight, step and texture):", ranked.len()));
    let mut shown = Vec::new();
    for (place, &(i, sum)) in ranked.iter().enumerate() {
        let (way, name, m) = &board.recorded[i];
        let line = format!(
            "  {:>2}. way {way} ({sum}): {name}: blotch p90 ratio {:.2}, seam {:.4}, straight {:.2}/1000, step {:.4}, texture {:.2}",
            place + 1,
            m.blotch_fill.1 / m.blotch_picture.1.max(1e-6),
            m.seam,
            m.straight_fill,
            m.step,
            m.texture
        );
        if place < top || *way == 1 {
            shown.push(*way);
        }
        board.note(&line);
    }
    for &way in &shown {
        board.display(way);
    }
    let _ = std::fs::remove_dir_all(&all);
    let Board { sheet, mut crops, places, measures, holes, .. } = board;
    let _ = std::fs::write(out.join("caf-measures.txt"), &measures);
    let across = places.as_ref().map_or(2, Vec::len);
    if let Some(at) = &places {
        crops.insert(0, given_row(&read(&image).0, &holes, (uw, uh), at, CROP));
    }
    if let Some(first) = crops.first() {
        let (cw, ch) = (CROP.0.min(uw), CROP.1.min(uh));
        let rw = across * (cw + 8) - 8;
        let mut all = Vec::with_capacity(first.len() * crops.len());
        for (k, row) in crops.iter().enumerate() {
            if k > 0 {
                all.extend(std::iter::repeat_n([0.15, 0.15, 0.15, 1.0], rw * 8));
            }
            all.extend_from_slice(row);
        }
        let total = (crops.len() * ch + (crops.len() - 1) * 8) as i32;
        write(&all, (rw as i32, total), &out.join("caf-crops.png"));
    }
    // Each place in its own file at full size, two ways a row, each with its way's number as white squares (none: the
    // picture as given), to be looked at closely.
    if places.is_some() && !crops.is_empty() {
        let (cw, ch) = (CROP.0.min(uw), CROP.1.min(uh));
        let rw = across * (cw + 8) - 8;
        let numbers: Vec<usize> = std::iter::once(0).chain(shown.iter().copied()).collect();
        let fw = 2 * (cw + 8) - 8;
        let fh = crops.len().div_ceil(2) * (ch + 8) - 8;
        for k in 0..across {
            let mut all = vec![[0.15, 0.15, 0.15, 1.0]; fw * fh];
            for (t, (row, &way)) in crops.iter().zip(&numbers).enumerate() {
                let (x0, y0) = ((t % 2) * (cw + 8), (t / 2) * (ch + 8));
                for y in 0..ch {
                    let from = y * rw + k * (cw + 8);
                    all[(y0 + y) * fw + x0..][..cw].copy_from_slice(&row[from..from + cw]);
                }
                for s in 0..way {
                    for y in 12..24 {
                        for x in (12 + s * 24..24 + s * 24).filter(|x| *x < cw) {
                            all[(y0 + y) * fw + x0 + x] = [1.0, 1.0, 1.0, 1.0];
                        }
                    }
                }
            }
            write(&all, (fw as i32, fh as i32), &out.join(format!("caf-crops-{}.png", k + 1)));
        }
    }
    let gap = 8;
    let total: i32 = sheet.iter().map(|(_, w)| w + gap).sum::<i32>() - gap;
    let mut all = vec![[0.15, 0.15, 0.15, 1.0]; (total * rows) as usize];
    let mut x0 = 0;
    for (px, w) in &sheet {
        for y in 0..rows {
            let row = (y * w) as usize;
            let at = (y * total + x0) as usize;
            all[at..at + *w as usize].copy_from_slice(&px[row..row + *w as usize]);
        }
        x0 += w + gap;
    }
    write(&all, (total, rows), &out.join("caf-sheet.png"));
    eprintln!("caf probe: {} ways shown in {}", sheet.len(), out.display());
}
