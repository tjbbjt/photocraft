//! A sky fill's last touches where it meets the picture, made on the finished fill with the
//! picture's own edge put back (the fill evens the picture's edge out while it works and restores
//! it at the end, so anything matched before that was matched to the evened edge). Two things
//! showed along a stitched panorama's edge:
//!
//! - a cloud the edge cuts ended in the edge's line, with clear sky beyond it: it now goes on past
//!   the edge as its own mirror image, fading out farther in (only into a margin that runs out to
//!   the border: a hole inside the picture is finished from both sides by the fill itself);
//! - the filled sky was a little lighter or darker than the picture's beside it: the fill now
//!   takes the picture's tone at the edge, the difference fading out farther in.
//!
//! Each hole pixel of the sky goes by the nearest picture pixel along its row and along its
//! column, weighted toward the nearer, so a curved or slanted edge (a panorama's corner) has no
//! line where one way hands over to the other. The tone difference is measured where both sides
//! are clear sky and averaged along the edge, so a cloud or the picture's noise doesn't set it.

use super::Px;
use super::sky::Split;

/// How far into the hole a cut cloud goes on and the tone is matched: this share of the
/// picture's longer side, at least [`MIN_REACH`] px.
const REACH_SHARE: f32 = 1.0 / 24.0;
const MIN_REACH: usize = 16;
/// Rows (or columns) the edge's tone difference is averaged over, each way.
const ALONG: usize = 48;
/// Px either side of the edge the tone difference is measured over, at least.
const ACROSS: usize = 6;
/// Below this cloudiness a pixel is clear sky for the tone difference.
const CLEAR: f32 = 0.25;
/// Every this many rows and columns, a known sky pixel goes into the sky/cloud split.
const SAMPLE_STEP: usize = 7;

fn is_picture(p: Px) -> bool {
    matches!(p, Px::Source | Px::Known)
}

/// One place where the hole meets the picture along a row (or a column): the picture's first
/// pixel `at` there, the side the picture is on (`+1`: after the hole, `-1`: before it), and
/// the tone difference (picture minus fill), as measured and then averaged along the edge.
#[derive(Clone, Copy)]
struct Edge {
    at: usize,
    side: i8,
    measured: Option<[f32; 3]>,
    tone: [f32; 3],
}

/// The fill's sky and how its edges are met: the picture's pixels, size and horizon, the px of
/// the picture's edge left unread (`gap`) and measured over (`across`), and how far in it reaches.
struct Sky<'a> {
    px: &'a [Px],
    w: usize,
    ch: usize,
    top: &'a [i32],
    gap: usize,
    across: usize,
    reach: usize,
    /// Rows down to the lowest horizon: nothing below it is sky.
    rows: usize,
    split: Option<Split>,
}

/// The nearest picture pixel of each hole pixel of the sky along one way (signed, 0 none), and
/// the edges of each line that way.
struct Way {
    near: Vec<i16>,
    /// The hole runs out to the border this way (only then is a cut cloud mirrored on: inside
    /// the picture the fill already finishes it from both sides).
    open: Vec<bool>,
    edges: Vec<Vec<Edge>>,
}

/// The finished fill `img` (`w` × `h`, `ch` channels, RGB first) of `px`'s hole, above the
/// horizon `top` (a row per column): cut clouds go on past the picture's edge and the filled sky
/// takes the picture's tone there. `gap` px of the picture next to the hole are not read (a
/// stitched or cut-out edge is often fringed). Returns how many hole pixels changed.
pub(super) fn finish(img: &mut [f32], px: &[Px], (w, h, ch): (usize, usize, usize), top: &[i32], gap: usize) -> usize {
    if ch < 3 || w < 4 || h < 4 || img.len() < w * h * ch || px.len() < w * h || top.len() < w {
        return 0;
    }
    let across = gap.max(ACROSS);
    let reach = ((w.max(h) as f32 * REACH_SHARE) as usize).clamp(MIN_REACH, i16::MAX as usize);
    let rows = top.iter().map(|&t| t.clamp(0, h as i32) as usize).max().unwrap_or(0);
    let sky = |x: usize, y: usize| (y + 2 * across) < top[x].max(0) as usize;
    let samples: Vec<usize> = (0..rows)
        .step_by(SAMPLE_STEP)
        .flat_map(|y| (0..w).step_by(SAMPLE_STEP).map(move |x| (x, y)))
        .filter(|&(x, y)| is_picture(px[y * w + x]) && sky(x, y))
        .map(|(x, y)| y * w + x)
        .collect();
    // No split (a clear sky, or an overcast one): no cloud is told apart, and only the tone is met.
    let split = Split::of(img, ch, &samples);
    let s = Sky { px, w, ch, top, gap, across, reach, rows, split };
    let mut along_rows = s.rows_way(img);
    let mut along_columns = s.columns_way(img);
    average_along(&mut along_rows.edges);
    average_along(&mut along_columns.edges);
    let mut changed = 0usize;
    for (i, p) in px.iter().enumerate().take(rows * w) {
        if *p == Px::Hole && s.meet(img, i, &along_rows, &along_columns) {
            changed += 1;
        }
    }
    changed
}

impl Sky<'_> {
    fn is_sky(&self, i: usize) -> bool {
        let (x, y) = (i % self.w, i / self.w);
        y < self.rows && (y + 2 * self.across) < self.top[x].max(0) as usize
    }

    /// How much pixel `i` is cloud (0 without a split of the sky).
    fn cloud(&self, img: &[f32], i: usize) -> f32 {
        self.split.as_ref().map_or(0.0, |s| s.cloudiness(img, self.ch, i))
    }

    fn rgb(&self, img: &[f32], i: usize) -> [f32; 3] {
        [img[i * self.ch], img[i * self.ch + 1], img[i * self.ch + 2]]
    }

    /// The tone difference (picture minus fill) at the edge whose first picture pixel is `at`,
    /// `pos` along its line of `len` pixels `step` apart, the picture on `side` of it: `None`
    /// unless both sides are clear sky.
    fn measure(&self, img: &[f32], at: usize, side: i64, (pos, len, step): (usize, usize, usize)) -> Option<[f32; 3]> {
        let (mut pic, mut fill) = ([0.0f32; 3], [0.0f32; 3]);
        let index = |k: i64| -> Option<usize> { (0..len as i64).contains(&k).then(|| at.wrapping_add_signed((k - pos as i64) as isize * step as isize)) };
        for k in 0..self.across {
            let pi = index(pos as i64 + side * (self.gap + k) as i64)?;
            let fi = index(pos as i64 - side * (1 + k) as i64)?;
            let clear = |i: usize| self.is_sky(i) && self.cloud(img, i) <= CLEAR;
            if !is_picture(self.px[pi]) || self.px[fi] != Px::Hole || !clear(pi) || !clear(fi) {
                return None;
            }
            pic.iter_mut().zip(self.rgb(img, pi)).for_each(|(a, v)| *a += v);
            fill.iter_mut().zip(self.rgb(img, fi)).for_each(|(a, v)| *a += v);
        }
        Some([0, 1, 2].map(|c| (pic[c] - fill[c]) / self.across as f32))
    }

    /// The edges of one line: its picture pixels of the sky with a hole pixel before or after.
    fn line_edges(&self, img: &[f32], index: impl Fn(usize) -> usize, (len, step): (usize, usize)) -> Vec<Edge> {
        let mut edges = Vec::new();
        for k in 0..len {
            let i = index(k);
            if !is_picture(self.px[i]) || !self.is_sky(i) {
                continue;
            }
            for side in [1i8, -1] {
                let before = if side == 1 { k.checked_sub(1) } else { (k + 1 < len).then_some(k + 1) };
                if before.is_some_and(|b| self.px[index(b)] == Px::Hole) {
                    let measured = self.measure(img, i, i64::from(side), (k, len, step));
                    edges.push(Edge { at: k, side, measured, tone: [0.0; 3] });
                }
            }
        }
        edges
    }

    fn rows_way(&self, img: &[f32]) -> Way {
        let w = self.w;
        let mut near = vec![0i16; self.rows * w];
        let mut open = vec![false; self.rows * w];
        let mut edges = Vec::with_capacity(self.rows);
        for y in 0..self.rows {
            let row = y * w;
            nearest(|x| self.px[row + x], w, self.reach, |x| self.is_sky(row + x), &mut near[row..row + w], &mut open[row..row + w]);
            edges.push(self.line_edges(img, |x| row + x, (w, 1)));
        }
        Way { near, open, edges }
    }

    fn columns_way(&self, img: &[f32]) -> Way {
        let w = self.w;
        let mut near = vec![0i16; self.rows * w];
        let mut open = vec![false; self.rows * w];
        let mut edges = Vec::with_capacity(w);
        let (mut column, mut column_open) = (vec![0i16; self.rows], vec![false; self.rows]);
        for x in 0..w {
            nearest(|y| self.px[y * w + x], self.rows, self.reach, |y| self.is_sky(y * w + x), &mut column, &mut column_open);
            for (y, (d, o)) in column.iter().zip(&column_open).enumerate() {
                near[y * w + x] = *d;
                open[y * w + x] = *o;
            }
            edges.push(self.line_edges(img, |y| y * w + x, (self.rows, w)));
        }
        Way { near, open, edges }
    }

    /// Hole pixel `i` one way: its distance to the picture, the edge there, and the picture pixel
    /// mirroring it across the edge (when that is sky).
    fn toward(&self, i: usize, way: &Way, along_row: bool) -> Option<(usize, Edge, Option<usize>)> {
        let d = way.near[i];
        if d == 0 {
            return None;
        }
        let (x, y) = (i % self.w, i / self.w);
        let dist = usize::from(d.unsigned_abs());
        let side = if d > 0 { 1i64 } else { -1 };
        let (pos, line, len) = if along_row { (x, &way.edges[y], self.w) } else { (y, &way.edges[x], self.rows) };
        let at = pos as i64 + side * dist as i64;
        let edge = *edge_at(line, at, side)?;
        let m = at + side * (self.gap + dist - 1) as i64;
        let mirror = (0..len as i64).contains(&m).then(|| if along_row { y * self.w + m as usize } else { m as usize * self.w + x });
        Some((dist, edge, mirror.filter(|&s| way.open[i] && is_picture(self.px[s]) && self.is_sky(s))))
    }

    /// Hole pixel `i`: the picture's tone at the nearest edges, then their cut clouds mirrored
    /// on, each way weighted toward the nearer. True when it changed.
    fn meet(&self, img: &mut [f32], i: usize, rows: &Way, columns: &Way) -> bool {
        let ways = [self.toward(i, rows, true), self.toward(i, columns, false)];
        let total: f32 = ways.iter().flatten().map(|(d, _, _)| 1.0 / *d as f32).sum();
        if total <= 0.0 {
            return false;
        }
        let (mut offset, mut alpha, mut mirrored) = ([0.0f32; 3], 0.0f32, [0.0f32; 3]);
        for (d, edge, mirror) in ways.into_iter().flatten() {
            let weight = (1.0 / d as f32) / total;
            let near = 1.0 - d as f32 / self.reach as f32;
            offset.iter_mut().zip(edge.tone).for_each(|(o, v)| *o += weight * smooth(near) * v);
            if let Some(s) = mirror {
                let a = weight * self.cloud(img, s) * smooth(2.0 * near);
                alpha += a;
                mirrored.iter_mut().zip(self.rgb(img, s)).for_each(|(m, v)| *m += a * v);
            }
        }
        if offset.iter().all(|v| v.abs() < 1e-6) && alpha <= 0.0 {
            return false;
        }
        let filled = self.rgb(img, i);
        for c in 0..3 {
            let toned = filled[c] + offset[c];
            let target = if alpha > 0.0 { mirrored[c] / alpha } else { toned };
            img[i * self.ch + c] = toned + (target - toned) * alpha.min(1.0);
        }
        true
    }
}

/// The edge of `line` whose first picture pixel is at `at`, the picture on `side`.
fn edge_at(line: &[Edge], at: i64, side: i64) -> Option<&Edge> {
    line.iter().find(|e| e.at as i64 == at && i64::from(e.side) == side)
}

/// `t` clamped to 0..1 and eased at both ends.
fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// For each hole pixel of one line (`n` pixels, `at(k)` each one's kind) that is sky (`sky(k)`),
/// the signed distance to the nearest picture pixel within `reach` that is sky too (+ after it,
/// − before; 0 none), into `out`; and into `open`, whether the line has no picture at all on
/// the hole's other side (the hole runs out to the border: a panorama's margin, not a hole in
/// the picture).
fn nearest(at: impl Fn(usize) -> Px, n: usize, reach: usize, sky: impl Fn(usize) -> bool, out: &mut [i16], open: &mut [bool]) {
    out.fill(0);
    open.fill(false);
    let mut last: Option<usize> = None;
    let mut seen = false;
    for k in 0..n {
        let p = at(k);
        if is_picture(p) {
            last = sky(k).then_some(k);
            seen = true;
        } else if p == Px::Hole {
            // No picture before it: open, unless there is some after it (the backward pass).
            open[k] = !seen;
            if sky(k)
                && let Some(l) = last
                && k - l <= reach
            {
                out[k] = -((k - l) as i16);
            }
        }
    }
    last = None;
    seen = false;
    for k in (0..n).rev() {
        let p = at(k);
        if is_picture(p) {
            last = sky(k).then_some(k);
            seen = true;
        } else if p == Px::Hole {
            open[k] ^= !seen;
            if sky(k)
                && let Some(l) = last
                && l - k <= reach
                && (out[k] == 0 || (l - k) < usize::from(out[k].unsigned_abs()))
            {
                out[k] = (l - k) as i16;
            }
        }
    }
}

/// Each edge's tone: the mean of the measured differences of the edges on the same side within
/// [`ALONG`] lines of it and as far from it along the lines (an edge that goes on), 0 with none.
fn average_along(lines: &mut [Vec<Edge>]) {
    let n = lines.len();
    let mut tones: Vec<Vec<[f32; 3]>> = Vec::with_capacity(n);
    for (k, line) in lines.iter().enumerate() {
        let mut out = Vec::with_capacity(line.len());
        for e in line {
            let (mut sum, mut count) = ([0.0f32; 3], 0usize);
            for other in &lines[k.saturating_sub(ALONG)..(k + ALONG + 1).min(n)] {
                for o in other.iter().filter(|o| o.side == e.side && o.at.abs_diff(e.at) <= ALONG) {
                    if let Some(m) = o.measured {
                        sum.iter_mut().zip(m).for_each(|(a, v)| *a += v);
                        count += 1;
                    }
                }
            }
            out.push(if count == 0 { [0.0; 3] } else { sum.map(|v| v / count as f32) });
        }
        tones.push(out);
    }
    for (line, tone) in lines.iter_mut().zip(tones) {
        for (e, t) in line.iter_mut().zip(tone) {
            e.tone = t;
        }
    }
}
