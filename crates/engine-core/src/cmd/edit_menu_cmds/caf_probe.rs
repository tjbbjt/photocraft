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

use super::*;
use photocraft_algo::inpaint::{SkyStage, leave_out_sky_stages};

/// The ways the picture is filled: a name, the parameters over the base ones, and the sky stages left out.
fn ways() -> Vec<(&'static str, Value, Vec<SkyStage>)> {
    use SkyStage::{CutClouds, EdgeTone, ToneModel, WholeClouds};
    // The first run: the comb-like streaks came only with the cut-cloud rule, the round tinted spots only with the
    // tone model or the edge tone. These ways start from no cut clouds and put the others back one at a time.
    vec![
        ("every stage", json!({}), vec![]),
        ("no cut clouds", json!({}), vec![CutClouds]),
        ("no sky stages", json!({}), vec![ToneModel, CutClouds, WholeClouds, EdgeTone]),
        ("whole clouds only", json!({}), vec![ToneModel, CutClouds, EdgeTone]),
        ("edge tone only", json!({}), vec![ToneModel, CutClouds, WholeClouds]),
        ("tone model only", json!({}), vec![CutClouds, WholeClouds, EdgeTone]),
        ("no cut clouds, another seed", json!({"seed": 2}), vec![CutClouds]),
        ("no sky stages, another seed", json!({"seed": 2}), vec![ToneModel, CutClouds, WholeClouds, EdgeTone]),
    ]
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
    for (n, (name, over, left_out)) in ways().into_iter().enumerate() {
        let mut params = json!({"method": "classicDepth"});
        for source in [&over, &extra] {
            if let (Value::Object(base), Value::Object(more)) = (&mut params, source) {
                base.extend(more.clone());
            }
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
