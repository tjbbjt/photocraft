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
//!   brightness, across or down (the hard lines of a cut).
//!
//! `caf-crops.png` has, for each way in a row, the same two places at full size: where the first way's fill is
//! blotchiest, and the fill's top-left corner. The ways with a fill model (LaMa, MI-GAN) are left out, saying so,
//! when the model's file isn't in the models folder.

use super::*;
use photocraft_algo::inpaint::{SkyStage, leave_out_sky_stages};

/// The ways the picture is filled: a name, the parameters over the base ones, and the sky stages left out.
fn ways() -> Vec<(&'static str, Value, Vec<SkyStage>)> {
    use SkyStage::{CutClouds, EdgeTone, ToneModel, WholeClouds};
    // Classic + Depth with and without the sky stages, then the fill models: their fill guiding the photo's pieces
    // (detail), the photo's pieces copied from near each pixel from the model's layout (stamp), and the model's fill
    // as it is, scaled up.
    vec![
        ("every stage", json!({}), vec![]),
        ("no cut clouds", json!({}), vec![CutClouds]),
        ("no sky stages", json!({}), vec![ToneModel, CutClouds, WholeClouds, EdgeTone]),
        ("LaMa guiding", json!({"method": "lama"}), vec![]),
        ("LaMa layout, stamped", json!({"method": "lama", "stamp": true, "matchDepth": true}), vec![]),
        ("LaMa alone", json!({"method": "lama", "detail": false}), vec![]),
        ("MI-GAN guiding", json!({"method": "migan"}), vec![]),
        ("LaMa + MI-GAN guiding", json!({"method": "mix"}), vec![]),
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
    for i in 0..w * h {
        if from[i] {
            d[i] = 0;
            queue.push_back(i);
        }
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
    /// The middle of the fill's blotchiest smooth block.
    worst: (usize, usize),
}

impl std::fmt::Display for Measures {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ratio = self.blotch_fill.1 / self.blotch_picture.1.max(1e-6);
        write!(
            f,
            "edge step {:.4}, line {:+.4} (|line| {:.4}) over {} blocks; blotch fill {:.4}/{:.4} picture {:.4}/{:.4} (p90 ratio {:.2}); \
             straight fill {:.2}/1000 picture {:.2}/1000; blotchiest at {:?}",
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
    let picture: Vec<bool> = fill.iter().map(|f| !f).collect();
    let into_fill = steps(&picture, fill, (w, h), 16);
    let into_picture = steps(fill, &picture, (w, h), 4);
    // Edge: per 64 px block, the fill near the edge, the fill further in, and the picture near it.
    const E: usize = 64;
    let (ew, eh) = (w.div_ceil(E), h.div_ceil(E));
    let mut sums = vec![[0f64; 7]; ew * eh]; // near sum, n; mid sum, n; picture sum, sum of squares, n
    for i in 0..w * h {
        let b = (i / w / E) * ew + (i % w) / E;
        let v = f64::from(l[i]);
        let s = &mut sums[b];
        if fill[i] {
            match into_fill[i] {
                1..=4 => (s[0], s[1]) = (s[0] + v, s[1] + 1.0),
                9..=16 => (s[2], s[3]) = (s[2] + v, s[3] + 1.0),
                _ => {}
            }
        } else if (1..=4).contains(&into_picture[i]) {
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
    let filled = fill.iter().filter(|f| **f).count().max(1) as f32;
    let pictured = (w * h).saturating_sub(filled as usize).max(1) as f32;
    Measures {
        step: (step / per) as f32,
        line: (line / per) as f32,
        line_abs: (line_abs / per) as f32,
        edge_blocks,
        blotch_fill: percentiles(in_fill),
        blotch_picture: percentiles(in_picture),
        straight_fill: straight_fill as f32 * 1000.0 / filled,
        straight_picture: straight_picture as f32 * 1000.0 / pictured,
        worst: worst.1,
    }
}

/// The `cw` × `ch` piece of `px` (`w` × `h`) around (`cx`, `cy`), kept inside the picture.
fn crop(px: &[[f32; 4]], (w, h): (usize, usize), (cx, cy): (usize, usize), (cw, ch): (usize, usize)) -> Vec<[f32; 4]> {
    let (cw, ch) = (cw.min(w), ch.min(h));
    let x0 = cx.saturating_sub(cw / 2).min(w - cw);
    let y0 = cy.saturating_sub(ch / 2).min(h - ch);
    (0..ch).flat_map(|y| px[(y0 + y) * w + x0..(y0 + y) * w + x0 + cw].iter().copied()).collect()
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
    // A run with nothing to fill writes the picture back unchanged eight times: say so instead.
    assert!(
        fill.iter().any(|f| *f > 0.0),
        "nothing to fill: {}",
        if mask == "alpha" { "the picture has no transparent pixels (give the one from before the fill)" } else { "the mask has no white" }
    );
    let mut selection = Surface::new(PixelFormat::GRAY8);
    selection.write_region(Rect::new(0, 0, mw, mh), &fill);
    let mut sheet: Vec<(Vec<[f32; 4]>, i32)> = Vec::new();
    let rows = mh.min(1400);
    let (uw, uh) = (mw as usize, mh as usize);
    let holes: Vec<bool> = fill.iter().map(|f| *f > 0.0).collect();
    // The two places cropped in every way: where the first way's fill is blotchiest, and the fill's top-left corner.
    let corner = {
        let first = holes.iter().position(|h| *h).unwrap_or(0);
        let left = (0..uw).find(|&x| (0..uh).any(|y| holes[y * uw + x])).unwrap_or(0);
        (left, first / uw)
    };
    const CROP: (usize, usize) = (1000, 625);
    let mut places: Option<[(usize, usize); 2]> = None;
    let mut crops: Vec<Vec<[f32; 4]>> = Vec::new();
    let mut measures = String::new();
    for (n, (name, over, left_out)) in ways().into_iter().enumerate() {
        let mut params = json!({"method": "classicDepth"});
        for source in [&over, &extra] {
            if let (Value::Object(base), Value::Object(more)) = (&mut params, source) {
                base.extend(more.clone());
            }
        }
        let missing = missing_models(&params);
        if !missing.is_empty() {
            let line = format!("caf probe {}: {name} left out: no {}", n + 1, missing.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(" or "));
            eprintln!("{line}");
            measures.push_str(&line);
            measures.push('\n');
            continue;
        }
        leave_out_sky_stages(&left_out);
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
        eprintln!("caf probe {}: {name} {params} in {:.1} s: {result:?}", n + 1, started.elapsed().as_secs_f32());
        let st = s.active().unwrap();
        let rect = st.doc.bounds();
        let mut px = vec![[0.0; 4]; (rect.width() * rect.height()) as usize];
        st.doc.layers.iter().find_map(|layer| layer.surface()).unwrap().read_rgba_into(rect, &mut px);
        write(&px, size(rect), &out.join(format!("caf-{}.png", n + 1)));
        keep_debug_pictures(&out, n + 1);
        sheet.push(shrunk(&px, size(rect), rows, n + 1));
        let (rw, rh) = (rect.width() as usize, rect.height() as usize);
        if (rw, rh) == (uw, uh) {
            let m = measure(&px, &holes, (uw, uh));
            let line = format!("caf probe {} measure: {name}: {m}", n + 1);
            eprintln!("{line}");
            measures.push_str(&line);
            measures.push('\n');
            let at = *places.get_or_insert([m.worst, corner]);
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
            let rw = 2 * cw + 8;
            for k in 0..n + 1 {
                for y in 12..24 {
                    for x in 12 + k * 24..24 + k * 24 {
                        if x < rw {
                            row[y * rw + x] = [1.0, 1.0, 1.0, 1.0];
                        }
                    }
                }
            }
            crops.push(row);
        }
    }
    let _ = std::fs::write(out.join("caf-measures.txt"), &measures);
    if let Some(first) = crops.first() {
        let (cw, ch) = (CROP.0.min(uw), CROP.1.min(uh));
        let rw = 2 * cw + 8;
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
    eprintln!("caf probe: {} ways written to {}", sheet.len(), out.display());
}
