//! A sky fill's last touch where it meets the picture, made on the finished fill with the
//! picture's own edge put back (the fill evens the picture's edge out while it works and restores
//! it at the end, so anything matched before that was matched to the evened edge): the filled sky
//! was a little lighter or darker than the picture's beside it along a stitched panorama's edge,
//! and now takes the picture's tone at the edge, the difference fading out farther in. (A cloud
//! the edge cuts goes on past it as a whole cloud: [`super::clouds`].)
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
/// Rows (or columns) the edge's tone difference is averaged over, each way, at least; on a big
/// picture, half the reach (a few hundred rows on a panorama), so the tone changes slowly along
/// the edge and the fill shows no streaks.
const ALONG: usize = 48;
/// Where a cloud covers the edge for longer than that, the window widens up to this many times
/// before the edge is left as it is: a line with no tone between lines with one is a streak.
const WIDEN: usize = 4;
/// The second, near pass: its reach is this share of the first's, at least [`MIN_REACH`] px, and its tone is averaged
/// over half its reach along the edge, at least [`NEAR_ALONG`] lines. The first pass meets the edge's tone as it runs
/// over hundreds of rows; what it leaves where the sky's light changes faster along the edge showed as a line at the
/// edge, and the near pass takes it off within a short way of the edge.
const NEAR_SHARE: usize = 8;
const NEAR_ALONG: usize = 12;
/// The last pass, at the edge itself: the fill measured over its first [`EDGE_FILL_ACROSS`] px only and met within
/// twice the px the picture is measured over. The fill came out a little darker over its last several px before the
/// picture (a dark line along a panorama's edge) and measured over as many px as the picture, that line barely moved
/// the tone.
const EDGE_FILL_ACROSS: usize = 3;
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
    /// Px of the fill the tone difference is measured over (at most `across`).
    fill_across: usize,
    reach: usize,
    /// Rows down to the lowest horizon: nothing below it is sky.
    rows: usize,
    split: Option<Split>,
}

/// The nearest picture pixel of each hole pixel of the sky along one way (signed, 0 none), and
/// the edges of each line that way.
struct Way {
    near: Vec<i16>,
    edges: Vec<Vec<Edge>>,
}

/// The finished fill `img` (`w` × `h`, `ch` channels, RGB first) of `px`'s hole, above the
/// horizon `top` (a row per column): the filled sky takes the picture's tone at its edge. `gap` px of the picture next to the hole are not read (a
/// stitched or cut-out edge is often fringed). Returns how many hole pixels changed.
pub(super) fn finish(img: &mut [f32], px: &[Px], (w, h, ch): (usize, usize, usize), top: &[i32], gap: usize) -> usize {
    if ch < 3 || w < 4 || h < 4 || img.len() < w * h * ch || px.len() < w * h || top.len() < w {
        return 0;
    }
    let reach = ((w.max(h) as f32 * REACH_SHARE) as usize).clamp(MIN_REACH, i16::MAX as usize);
    // Wide, then near: the near pass measures what the wide one left at the edge itself.
    let wide = meet_edges(img, px, (w, h, ch), top, (gap, reach, ALONG.max(reach / 2)));
    let near_reach = (reach / NEAR_SHARE).max(MIN_REACH);
    let near = meet_edges(img, px, (w, h, ch), top, (gap, near_reach, NEAR_ALONG.max(near_reach / 2)));
    let at_edge = meet_edges_measured(img, px, (w, h, ch), top, (gap, 2 * gap.max(ACROSS), NEAR_ALONG), EDGE_FILL_ACROSS);
    wide.max(near).max(at_edge)
}

/// One pass of [`finish`]: the tone at the edge measured, averaged `along` lines of the edge, and met within `reach`
/// px of it.
fn meet_edges(img: &mut [f32], px: &[Px], dims: (usize, usize, usize), top: &[i32], (gap, reach, along): (usize, usize, usize)) -> usize {
    meet_edges_measured(img, px, dims, top, (gap, reach, along), usize::MAX)
}

/// [`meet_edges`] with the fill measured over at most `fill_across` px.
fn meet_edges_measured(
    img: &mut [f32],
    px: &[Px],
    (w, h, ch): (usize, usize, usize),
    top: &[i32],
    (gap, reach, along): (usize, usize, usize),
    fill_across: usize,
) -> usize {
    let across = gap.max(ACROSS);
    let fill_across = fill_across.clamp(1, across);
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
    let s = Sky { px, w, ch, top, gap, across, fill_across, reach, rows, split };
    let mut along_rows = s.rows_way(img);
    let mut along_columns = s.columns_way(img);
    average_along(&mut along_rows.edges, along);
    average_along(&mut along_columns.edges, along);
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
        let clear = |i: usize| self.is_sky(i) && self.cloud(img, i) <= CLEAR;
        for k in 0..self.across {
            let pi = index(pos as i64 + side * (self.gap + k) as i64)?;
            if !is_picture(self.px[pi]) || !clear(pi) {
                return None;
            }
            pic.iter_mut().zip(self.rgb(img, pi)).for_each(|(a, v)| *a += v);
        }
        for k in 0..self.fill_across {
            let fi = index(pos as i64 - side * (1 + k) as i64)?;
            if self.px[fi] != Px::Hole || !clear(fi) {
                return None;
            }
            fill.iter_mut().zip(self.rgb(img, fi)).for_each(|(a, v)| *a += v);
        }
        Some([0, 1, 2].map(|c| pic[c] / self.across as f32 - fill[c] / self.fill_across as f32))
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
        let mut edges = Vec::with_capacity(self.rows);
        for y in 0..self.rows {
            let row = y * w;
            nearest(|x| self.px[row + x], w, self.reach, |x| self.is_sky(row + x), &mut near[row..row + w]);
            edges.push(self.line_edges(img, |x| row + x, (w, 1)));
        }
        Way { near, edges }
    }

    fn columns_way(&self, img: &[f32]) -> Way {
        let w = self.w;
        let mut near = vec![0i16; self.rows * w];
        let mut edges = Vec::with_capacity(w);
        let mut column = vec![0i16; self.rows];
        for x in 0..w {
            nearest(|y| self.px[y * w + x], self.rows, self.reach, |y| self.is_sky(y * w + x), &mut column);
            for (y, d) in column.iter().enumerate() {
                near[y * w + x] = *d;
            }
            edges.push(self.line_edges(img, |y| y * w + x, (self.rows, w)));
        }
        Way { near, edges }
    }

    /// Hole pixel `i` one way: its distance to the picture and the edge there.
    fn toward(&self, i: usize, way: &Way, along_row: bool) -> Option<(usize, Edge)> {
        let d = way.near[i];
        if d == 0 {
            return None;
        }
        let (x, y) = (i % self.w, i / self.w);
        let dist = usize::from(d.unsigned_abs());
        let side = if d > 0 { 1i64 } else { -1 };
        let (pos, line) = if along_row { (x, &way.edges[y]) } else { (y, &way.edges[x]) };
        let edge = *edge_at(line, pos as i64 + side * dist as i64, side)?;
        Some((dist, edge))
    }

    /// Hole pixel `i`: the picture's tone at the nearest edges, each way weighted toward the
    /// nearer. True when it changed.
    fn meet(&self, img: &mut [f32], i: usize, rows: &Way, columns: &Way) -> bool {
        let ways = [self.toward(i, rows, true), self.toward(i, columns, false)];
        let total: f32 = ways.iter().flatten().map(|(d, _)| 1.0 / *d as f32).sum();
        if total <= 0.0 {
            return false;
        }
        let mut offset = [0.0f32; 3];
        for (d, edge) in ways.into_iter().flatten() {
            let weight = (1.0 / d as f32) / total;
            let near = 1.0 - d as f32 / self.reach as f32;
            offset.iter_mut().zip(edge.tone).for_each(|(o, v)| *o += weight * smooth(near) * v);
        }
        if offset.iter().all(|v| v.abs() < 1e-6) {
            return false;
        }
        for (c, o) in offset.iter().enumerate() {
            img[i * self.ch + c] += o;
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
/// − before; 0 none), into `out`.
fn nearest(at: impl Fn(usize) -> Px, n: usize, reach: usize, sky: impl Fn(usize) -> bool, out: &mut [i16]) {
    out.fill(0);
    let mut last: Option<usize> = None;
    for (k, o) in out.iter_mut().enumerate().take(n) {
        let p = at(k);
        if is_picture(p) {
            last = sky(k).then_some(k);
        } else if p == Px::Hole
            && sky(k)
            && let Some(l) = last
            && k - l <= reach
        {
            *o = -((k - l) as i16);
        }
    }
    last = None;
    for (k, o) in out.iter_mut().enumerate().take(n).rev() {
        let p = at(k);
        if is_picture(p) {
            last = sky(k).then_some(k);
        } else if p == Px::Hole
            && sky(k)
            && let Some(l) = last
            && l - k <= reach
            && (*o == 0 || (l - k) < usize::from(o.unsigned_abs()))
        {
            *o = (l - k) as i16;
        }
    }
}

/// Each edge's tone: the mean of the measured differences of the edges on the same side within
/// `along` lines of it and as far from it along the lines (an edge that goes on), the nearer
/// weighing more so the tone changes smoothly from line to line. Where none was measured that
/// near (a cloud on the edge), the window widens up to [`WIDEN`] times; 0 with none even then.
fn average_along(lines: &mut [Vec<Edge>], along: usize) {
    let mut tones: Vec<Vec<[f32; 3]>> = Vec::with_capacity(lines.len());
    for (k, line) in lines.iter().enumerate() {
        let out = line.iter().map(|e| (1..=WIDEN).find_map(|times| tone_near(lines, k, e, along * times)).unwrap_or([0.0; 3])).collect();
        tones.push(out);
    }
    for (line, tone) in lines.iter_mut().zip(tones) {
        for (e, t) in line.iter_mut().zip(tone) {
            e.tone = t;
        }
    }
}

/// The measured differences of the edges on `e`'s side within `along` lines of line `k` and as
/// far along them, each weighted by how near it is (a tent): `None` when none was measured.
fn tone_near(lines: &[Vec<Edge>], k: usize, e: &Edge, along: usize) -> Option<[f32; 3]> {
    let (mut sum, mut total) = ([0.0f32; 3], 0.0f32);
    let reach = along as f32 + 1.0;
    for (j, other) in lines.iter().enumerate().take((k + along + 1).min(lines.len())).skip(k.saturating_sub(along)) {
        for o in other.iter().filter(|o| o.side == e.side && o.at.abs_diff(e.at) <= along) {
            if let Some(m) = o.measured {
                let weight = (1.0 - j.abs_diff(k) as f32 / reach) * (1.0 - o.at.abs_diff(e.at) as f32 / reach);
                sum.iter_mut().zip(m).for_each(|(a, v)| *a += weight * v);
                total += weight;
            }
        }
    }
    (total > 0.0).then(|| sum.map(|v| v / total))
}
