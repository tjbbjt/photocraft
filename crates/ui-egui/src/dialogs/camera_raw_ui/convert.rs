use photocraft_engine::color_cmds::ColorExt;
use std::sync::Arc;

use craft::behavior::PixelSize;
use craft::imaging::ui::raw_develop::{RawDevelopOpen, RawDevelopSource, RawDevelopWorkspace, RawFilmItem, RawPreset, RawTarget};
use craft::ui::dialog::HostedWorkspace;
use craft::ui::runtime::env::Label;

use super::open::{Coverage, RawOpen, Target};
use super::{CameraRaw, LayerId, PROXY_SIDE, PcRawSource, PhotocraftApp, RawSession, Rect, SourceInit, hosted_mut, to_framework};
use serde_json::json;

/// Camera Raw Defaults › Sharpen For: output sharpening, folded into the Camera Raw step `rest`
/// as the workflow's Sharpen For is. Returns what it applied.
pub(super) fn output_sharpening(d: &photocraft_engine::prefs::RawDefaults, rest: &mut CameraRaw) -> Vec<&'static str> {
    if d.apply_output_sharpening(rest) { vec!["sharpenFor"] } else { Vec::new() }
}

/// The Camera Raw Defaults [`apply_raw_conversions`] applies. Resolution is not among them: the
/// open itself sets it (`file_cmds::raw_defaults`), and a re-develop keeps it.
pub(super) fn raw_conversions(d: &photocraft_engine::prefs::RawDefaults) -> Vec<&'static str> {
    use photocraft_engine::prefs::{RawColorSpace, RawDepth};
    let mut out = Vec::new();
    // Raws develop into ProPhoto-compatible RGB (`photocraft_io::raw`); the other spaces are a
    // conversion.
    if d.color_space != RawColorSpace::ProPhoto {
        out.push("colorSpace");
    }
    if d.bit_depth == RawDepth::Eight {
        out.push("bitDepth");
    }
    if d.open_as_smart_object {
        out.push("openAsSmartObject");
    }
    out
}

/// Camera Raw Defaults (Preferences) after the Camera Raw step: the colour space and bit depth
/// the developed document opens in, and Open as Smart Object.
pub(super) fn apply_raw_conversions(app: &mut PhotocraftApp, index: usize, d: &photocraft_engine::prefs::RawDefaults) -> Result<(), String> {
    app.session.set_active(index);
    for step in raw_conversions(d) {
        if step == "colorSpace" {
            let notice = photocraft_engine::file_cmds::apply_raw_color_space(&mut app.session, &d.color_space).map_err(|e| e.to_string())?;
            if notice.is_some() {
                crate::notices::post(
                    app,
                    tl!("RAW color profile unavailable"),
                    vec![tl!("The saved RAW color profile is unavailable. The image opened in Display P3.").into()],
                    crate::notices::Tone::Neutral,
                    None,
                );
            }
            continue;
        }
        let (id, params) = match step {
            "bitDepth" => ("image.mode.bits8", json!({})),
            _ => ("layer.smartObjects.convertToSmartObject", json!({})),
        };
        app.session.execute(id, params).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// The crop, Straighten and quarter turns of `p` on the opened raw, document `index`, in RAW Develop's order:
/// Straighten turns the picture (the canvas grows to hold it, the frame staying centred), the crop keeps its part of
/// the frame, then the quarter turns. Each is one engine command, so the history shows them.
pub(super) fn apply_geometry(app: &mut PhotocraftApp, index: usize, p: &CameraRaw) -> Result<(), String> {
    if p.geometry_neutral() {
        return Ok(());
    }
    app.session.set_active(index);
    let size = |app: &PhotocraftApp| app.session.active().map(|st| (f64::from(st.doc.size.width), f64::from(st.doc.size.height))).ok_or("no document");
    let (w, h) = size(app)?;
    if p.straighten != 0.0 {
        let direction = if p.straighten > 0.0 { "cw" } else { "ccw" };
        app.session.execute("image.rotation.arbitrary", json!({"angle": p.straighten.abs(), "direction": direction})).map_err(|e| e.to_string())?;
    }
    if p.crop != craft::imaging::raw::FULL_CROP || p.straighten != 0.0 {
        let (rw, rh) = size(app)?;
        let [l, t, r, b] = p.crop.map(f64::from);
        let (x0, y0) = ((rw - w) / 2.0 + l * w, (rh - h) / 2.0 + t * h);
        let (x1, y1) = ((rw - w) / 2.0 + r * w, (rh - h) / 2.0 + b * h);
        let (x, y) = (x0.round().max(0.0), y0.round().max(0.0));
        let (width, height) = ((x1.round().min(rw) - x).max(1.0), (y1.round().min(rh) - y).max(1.0));
        app.session.execute("image.crop", json!({"x": x as i64, "y": y as i64, "width": width as i64, "height": height as i64})).map_err(|e| e.to_string())?;
    }
    let turn = match p.quarter_turns % 4 {
        1 => Some("image.imageRotation.90cw"),
        2 => Some("image.imageRotation.180"),
        3 => Some("image.imageRotation.90ccw"),
        _ => None,
    };
    if let Some(id) = turn {
        app.session.execute(id, json!({})).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// `area` of `surf` averaged over `k`×`k` blocks, row-major (`ceil(w/k)` × `ceil(h/k)`). A block
/// past the last row repeats that row, as a clamped edge; each source row is still read once,
/// weighted by the block rows it stands for (a one-row domain read the same row `k` times, which
/// is quadratic in its width).
fn box_average(surf: &photocraft_raster::Surface, area: Rect, k: usize) -> Vec<[f32; 4]> {
    let (w, h) = (area.width() as usize, area.height() as usize);
    let (pw, ph) = (w.div_ceil(k), h.div_ceil(k));
    let mut proxy = vec![[0.0f32; 4]; pw * ph];
    // One proxy row from its `k` source rows; rows are independent, so they run in parallel off
    // wasm: one thread reading a 100+ MP raw row by row took seconds.
    let proxy_row = |py: usize, out: &mut [[f32; 4]]| {
        let mut row = vec![[0.0f32; 4]; w];
        // f64: a weighted f32 sample near f32::MAX would overflow to infinity.
        let mut acc = vec![[0.0f64; 5]; pw];
        for sy in py * k..((py + 1) * k).min(h) {
            let weight = if sy == h - 1 { ((py + 1) * k - sy) as f64 } else { 1.0 };
            let y = area.y0 + sy as i32;
            surf.read_rgba_into(Rect::new(area.x0, y, area.x1, y + 1), &mut row);
            for (x, q) in row.iter().enumerate() {
                let a = &mut acc[x / k];
                for c in 0..4 {
                    a[c] += f64::from(q[c]) * weight;
                }
                a[4] += weight;
            }
        }
        for (o, a) in out.iter_mut().zip(&acc) {
            *o = [0, 1, 2, 3].map(|c| (a[c] / a[4]) as f32);
        }
    };
    if pw == 0 {
        return proxy;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        proxy.par_chunks_mut(pw).enumerate().for_each(|(py, out)| proxy_row(py, out));
    }
    #[cfg(target_arch = "wasm32")]
    for (py, out) in proxy.chunks_mut(pw).enumerate() {
        proxy_row(py, out);
    }
    proxy
}

/// A proxy is named by the pixels it averages (their generation), the area and the block side.
type ProxyKey = (u64, Rect, usize);

/// Proxies made ahead, for raws waiting in the filmstrip: showing one then takes its proxy instead
/// of averaging the whole raw on the UI thread (seconds for a 100+ MP raw). Bounded: each holds
/// 16 bytes per proxy pixel (under 13 MB).
#[derive(Default)]
struct Proxies {
    ready: Vec<(ProxyKey, Arc<Vec<[f32; 4]>>)>,
    building: Vec<ProxyKey>,
}

/// Proxies kept at most.
const KEPT_PROXIES: usize = 24;

static PROXIES: std::sync::Mutex<Proxies> = std::sync::Mutex::new(Proxies { ready: Vec::new(), building: Vec::new() });
static PROXY_BUILT: std::sync::Condvar = std::sync::Condvar::new();

fn proxies() -> std::sync::MutexGuard<'static, Proxies> {
    PROXIES.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The side of the blocks a proxy of a `w`×`h` area averages.
fn proxy_block(w: usize, h: usize) -> usize {
    w.max(h).div_ceil(PROXY_SIDE).max(1)
}

/// Starts making the proxy of `area` of `surf` (`w`×`h`) in the background, unless it is made or
/// being made. Off wasm only: there it is made when the raw is shown.
pub(super) fn prefetch_proxy(surf: &photocraft_raster::Surface, area: Rect, w: usize, h: usize) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let k = proxy_block(w, h);
        let key = (surf.generation(), area, k);
        {
            let mut cache = proxies();
            if cache.ready.iter().any(|(k, _)| *k == key) || cache.building.contains(&key) {
                return;
            }
            cache.building.push(key);
        }
        let surf = surf.clone();
        let spawned = std::thread::Builder::new().name("camera-raw-proxy".into()).spawn(move || {
            let proxy = box_average(&surf, area, k);
            let mut cache = proxies();
            cache.building.retain(|k| *k != key);
            cache.ready.push((key, Arc::new(proxy)));
            let extra = cache.ready.len().saturating_sub(KEPT_PROXIES);
            cache.ready.drain(..extra);
            PROXY_BUILT.notify_all();
        });
        if spawned.is_err() {
            proxies().building.retain(|k| *k != key);
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (surf, area, w, h);
}

/// [`prefetch_proxy`] for the raw of document `index`: the pixels the open-time dialog shows.
pub(super) fn prefetch_document_proxy(app: &PhotocraftApp, index: usize) {
    if let Some(st) = app.session.documents().get(index)
        && let Some(surf) = st.doc.layers.iter().find_map(|l| l.surface())
        && let Ok((area, w, h)) = preview_area(st.doc.bounds(), surf)
    {
        prefetch_proxy(surf, area, w, h);
    }
}

/// Whether showing the raw of document `index` can take its proxy at once: it is made, or is made
/// within `patience` (a small raw's, for a pick: [`PROXY_PATIENCE`]), or none is being made ahead
/// (wasm, or the thread could not start: showing makes it). Starts making it when it isn't being
/// made.
pub(super) fn proxy_ready(app: &PhotocraftApp, index: usize, patience: std::time::Duration) -> bool {
    let Some(st) = app.session.documents().get(index) else { return true };
    let Some(surf) = st.doc.layers.iter().find_map(|l| l.surface()) else { return true };
    let Ok((area, w, h)) = preview_area(st.doc.bounds(), surf) else { return true };
    let key = (surf.generation(), area, proxy_block(w, h));
    if proxies().ready.iter().any(|(k, _)| *k == key) {
        return true;
    }
    prefetch_proxy(surf, area, w, h);
    let deadline = std::time::Instant::now() + patience;
    let mut cache = proxies();
    loop {
        if cache.ready.iter().any(|(k, _)| *k == key) || !cache.building.contains(&key) {
            return true;
        }
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return false;
        }
        cache = PROXY_BUILT.wait_timeout(cache, left).unwrap_or_else(std::sync::PoisonError::into_inner).0;
    }
}

/// How long a pick waits for a proxy being made before the raw's camera preview stands in.
pub(super) const PROXY_PATIENCE: std::time::Duration = std::time::Duration::from_millis(150);

/// The proxy made ahead for `key`: waits for one being made (it is the same work, already under
/// way), `None` when there is none.
fn made_proxy(key: ProxyKey) -> Option<Vec<[f32; 4]>> {
    let mut cache = proxies();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while cache.building.contains(&key) {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return None;
        }
        cache = PROXY_BUILT.wait_timeout(cache, left).unwrap_or_else(std::sync::PoisonError::into_inner).0;
    }
    cache.ready.iter().find(|(k, _)| *k == key).map(|(_, proxy)| proxy.to_vec())
}

/// What the preview develops, and its size: the engine filter domain, including pixels outside the
/// canvas, since spatial Camera Raw stages (vignette, grain, local contrast) must agree with the
/// committed result.
pub(super) fn preview_area(canvas: Rect, surf: &photocraft_raster::Surface) -> Result<(Rect, usize, usize), String> {
    let area = canvas.union(&surf.content_bounds());
    let width = area.x1.checked_sub(area.x0).filter(|n| (1..=1_048_576).contains(n));
    let height = area.y1.checked_sub(area.y0).filter(|n| (1..=1_048_576).contains(n));
    let (Some(w), Some(h)) = (width, height) else {
        return Err("RAW Develop preview bounds are too large".into());
    };
    let (w, h) = (w as usize, h as usize);
    if w.checked_mul(h).is_none_or(|pixels| pixels > 512_000_000) {
        return Err("RAW Develop preview bounds are too large".into());
    }
    Ok((area, w, h))
}

/// `area` of `surf` (`w`×`h`) box-averaged down to at most [`PROXY_SIDE`] pixels on its long side:
/// the proxy, its size, and the side of the blocks averaged.
/// One made ahead ([`prefetch_proxy`]) is taken when there is one.
pub(super) fn box_proxy(surf: &photocraft_raster::Surface, area: Rect, w: usize, h: usize) -> (Vec<[f32; 4]>, usize, usize, usize) {
    let k = proxy_block(w, h);
    let (pw, ph) = (w.div_ceil(k), h.div_ceil(k));
    let proxy = made_proxy((surf.generation(), area, k)).filter(|p| p.len() == pw * ph).unwrap_or_else(|| box_average(surf, area, k));
    (proxy, pw, ph, k)
}

/// A raw being opened: what the open-time dialog starts from.
pub(super) struct RawStart {
    pub(super) raw: RawOpen,
    /// The settings Reset restores when they differ from the ones shown (a filmstrip raw shown again).
    pub(super) original: Option<CameraRaw>,
    /// Camera Raw Defaults › Apply auto tone: the shown settings start from Auto.
    pub(super) auto_tone: bool,
}

/// The camera tone curve a raw was developed with: Shadows / Highlights act on the raw data in linear light before it, and
/// the full-size preview retones the whole frame with it, as Open will.
fn tone_curve(raw: &RawOpen) -> Option<Arc<Vec<[f32; 2]>>> {
    raw.decoded.as_ref().map(|d| Arc::new(d.tone_curve().to_vec())).or_else(|| raw.path.as_deref().and_then(super::open::known_curve))
}

/// The filmstrip tiles of the open-time dialog (one per raw of the set, developed or not, and per
/// other queued raw), the one shown, and the snapshots each tile's raw keeps.
fn film_items(app: &PhotocraftApp, raw: &RawOpen) -> (Vec<RawFilmItem>, usize, Vec<Vec<RawPreset>>) {
    use super::coming::TileRef;
    let order = super::coming::tile_order(app);
    let mut items = Vec::with_capacity(order.len() + 1);
    let mut snapshots = Vec::with_capacity(order.len() + 1);
    for tile in &order {
        items.push(super::filmstrip::film_item(app, tile));
        snapshots.push(super::filmstrip::tile_snapshots(app, tile));
    }
    let current = match order.iter().position(|r| matches!(*r, TileRef::Ready(s) if app.raw_shelf[s].raw.document == raw.document)) {
        Some(i) => i,
        None => {
            let keeps = raw.path.as_deref().map(super::sidecar::read_keeps).unwrap_or_default();
            items.push(super::filmstrip::item_of(raw.name.clone(), &keeps));
            snapshots.push(super::filmstrip::snapshots_of(&keeps));
            items.len() - 1
        }
    };
    (items, current, snapshots)
}

/// How much of a raw file's start the shot's settings are read from: a TIFF-based raw (DNG, CR2, NEF, ARW and the
/// like) keeps its first IFD and its EXIF there; settings past it are left out.
const SHOT_HEAD: usize = 1 << 20;

/// The footer's line for a raw being opened at `width` × `height`: the colour space, depth, size and resolution the
/// Camera Raw Defaults open it in.
pub(super) fn output_line(d: &photocraft_engine::prefs::RawDefaults, width: usize, height: usize) -> String {
    use photocraft_engine::prefs::{RawColorSpace, RawDepth};
    let space = match &d.color_space {
        RawColorSpace::Srgb => "sRGB".into(),
        RawColorSpace::AdobeRgb => tl!("Adobe RGB (1998) compatible").into(),
        RawColorSpace::ProPhoto => tl!("ProPhoto compatible").into(),
        RawColorSpace::DisplayP3 => tl!("Display P3").into(),
        RawColorSpace::Rec2020 => tl!("Rec. 2020").into(),
        RawColorSpace::Lab => tl!("Lab Color").into(),
        // An installed RGB profile, by its file's name: the line is drawn every frame, and reading the
        // profile's own description means opening it.
        RawColorSpace::Installed(path) => std::path::Path::new(path).file_stem().map_or_else(|| path.clone(), |stem| stem.to_string_lossy().into_owned()),
    };
    let bits = if d.bit_depth == RawDepth::Eight { "8" } else { "16" };
    let megapixels = format!("{:.1}", (width * height) as f64 / 1_000_000.0);
    crate::i18n::fmt(
        tl!("{space}, {bits} bits, {width} × {height} ({megapixels} MP), {ppi} ppi"),
        &[
            ("space", &space),
            ("bits", bits),
            ("width", &width.to_string()),
            ("height", &height.to_string()),
            ("megapixels", &megapixels),
            ("ppi", &d.resolution.to_string()),
        ],
    )
}

/// The shot's settings of `raw` for under the histogram: ISO, focal length, aperture, shutter speed and lens, those
/// its EXIF has. `None` for a raw whose EXIF isn't TIFF-structured at its start (CR3, RAF, RW2 …) or has none.
pub(super) fn shot_info(raw: &RawOpen) -> Option<String> {
    let info = camera_info(raw)?;
    let mut parts = Vec::new();
    if let Some(iso) = info.iso {
        parts.push(crate::i18n::fmt(tl!("ISO {iso}"), &[("iso", &format!("{iso:.0}"))]));
    }
    if let Some(mm) = info.focal_length {
        parts.push(crate::i18n::fmt(tl!("{mm} mm"), &[("mm", &format!("{mm:.0}"))]));
    }
    if let Some(f) = info.f_number {
        parts.push(crate::i18n::fmt(tl!("f/{f}"), &[("f", &format!("{f:.1}"))]));
    }
    if let Some(t) = info.exposure_time.filter(|t| *t > 0.0) {
        let shutter = if t < 1.0 { format!("1/{:.0}", 1.0 / t) } else { format!("{t:.1}") };
        parts.push(crate::i18n::fmt(tl!("{t} s"), &[("t", &shutter)]));
    }
    if let Some(lens) = info.lens {
        parts.push(lens);
    }
    (!parts.is_empty()).then(|| parts.join(", "))
}

/// What the EXIF of `raw` says of the camera, the lens and the shot; `None` for a raw whose EXIF isn't
/// TIFF-structured at its start, or without a file to read.
pub(super) fn camera_info(raw: &RawOpen) -> Option<photocraft_algo::exif::CameraInfo> {
    let head = match (&raw.bytes, &raw.path) {
        (Some(bytes), _) => bytes[..bytes.len().min(SHOT_HEAD)].to_vec(),
        (None, Some(path)) => read_head(path)?,
        (None, None) => return None,
    };
    Some(photocraft_algo::exif::read(&head))
}

/// The first [`SHOT_HEAD`] bytes of the file at `path`.
#[cfg(not(target_arch = "wasm32"))]
fn read_head(path: &str) -> Option<Vec<u8>> {
    use std::io::Read as _;
    let mut head = Vec::new();
    std::fs::File::open(path).ok()?.take(SHOT_HEAD as u64).read_to_end(&mut head).ok()?;
    Some(head)
}

#[cfg(target_arch = "wasm32")]
fn read_head(_: &str) -> Option<Vec<u8>> {
    None
}

/// Opens RAW Develop as a filter (`target` is [`Target::NewFilter`] or [`Target::SmartFilter`]) on `surf`.
pub(super) fn open_pixels(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    layer: LayerId,
    surf: photocraft_raster::Surface,
    params: CameraRaw,
    coverage: Coverage,
    target: Target,
) -> Result<(), String> {
    open_session(app, ctx, layer, surf, params, coverage, target, None)
}

/// Opens, or on a filmstrip pick shows in the open workspace, the open-time dialog of `start.raw` on `surf`.
pub(super) fn open_raw_pixels(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    layer: LayerId,
    surf: photocraft_raster::Surface,
    params: CameraRaw,
    start: RawStart,
) -> Result<(), String> {
    open_session(app, ctx, layer, surf, params, Coverage::None, Target::OpenRaw, Some(start))
}

#[allow(clippy::too_many_arguments)]
fn open_session(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    layer: LayerId,
    surf: photocraft_raster::Surface,
    params: CameraRaw,
    coverage: Coverage,
    target: Target,
    raw: Option<RawStart>,
) -> Result<(), String> {
    // One RAW Develop at a time; the open-time dialog shows another of its raws in place.
    let showing_another = raw.is_some() && app.raw.as_ref().is_some_and(|s| s.target == Target::OpenRaw) && hosted_mut(app).is_some();
    if hosted_mut(app).is_some() && !showing_another {
        return Err(tl!("RAW Develop is already open").to_string());
    }
    let st = app.session.active().ok_or("no document")?;
    let canvas = st.doc.bounds();
    let name = st.doc.layer(layer).map(|l| l.name.clone()).unwrap_or_default();
    // The engine derives the same value for the command (`lens_cmds::camera_raw_cmd`).
    let encoding_gamma = photocraft_engine::lens_cmds::encoding_gamma(&st.doc);
    let (area, w, h) = preview_area(canvas, &surf)?;
    let (proxy, pw, ph, k) = box_proxy(&surf, area, w, h);
    // Coverage at the centre of each proxy block.
    let sample = |value: &dyn Fn(i32, i32) -> f32| {
        (0..ph)
            .flat_map(|y| (0..pw).map(move |x| (area.x0 + (x * k + k / 2).min(w - 1) as i32, area.y0 + (y * k + k / 2).min(h - 1) as i32)))
            .map(|(x, y)| value(x, y).clamp(0.0, 1.0))
            .collect::<Vec<_>>()
    };
    let selection = match &coverage {
        Coverage::Selection => st.doc.selection.as_ref().map(|mask| sample(&|x, y| mask.sample_channel(x, y, 0))),
        Coverage::Mask(mask) => Some(sample(&|x, y| mask.value(x, y))),
        Coverage::None => None,
    };
    let source = photocraft_engine::color_cmds::composite_profile(&st.doc);
    let display = app.session.color().canvas_display(&st.doc).map_err(|e| e.to_string())?;
    let lab_transform = craft::cms::cached(&source, craft::cms::Builtin::LabD50.profile(), Default::default()).map_err(|e| e.to_string())?;
    let scope_transform = craft::cms::cached(&source, craft::cms::Builtin::Srgb.profile(), Default::default()).map_err(|e| e.to_string())?;
    let float = surf.format().sample == photocraft_color::SampleType::F32;
    // Builds the GPU pass the first time any Camera Raw dialog opens.
    let gpu = crate::camera_raw_gpu::for_app(app);
    let detail = crate::dialogs::camera_raw_detail_ui::DetailPreview::new(
        surf,
        area,
        match coverage {
            Coverage::Selection => st
                .doc
                .selection
                .clone()
                .map(crate::dialogs::camera_raw_detail_ui::Coverage::Selection)
                .unwrap_or(crate::dialogs::camera_raw_detail_ui::Coverage::None),
            Coverage::Mask(mask) => crate::dialogs::camera_raw_detail_ui::Coverage::Mask(mask),
            Coverage::None => crate::dialogs::camera_raw_detail_ui::Coverage::None,
        },
    );
    let navigation = crate::canvas::document_display::navigation(app);
    let checkerboard = crate::canvas::document_display::checkerboard(app);
    let source = Arc::new(PcRawSource::new(SourceInit {
        proxy,
        selection,
        proxy_size: (pw, ph),
        full_size: (w, h),
        block: k,
        float,
        display,
        gpu: gpu.clone(),
        encoding_gamma,
        lab_transform,
        scope_transform,
        detail,
        ctx: ctx.clone(),
    }));
    let original = raw.as_ref().and_then(|r| r.original.clone()).unwrap_or_else(|| params.clone());
    let mut settings = params;
    let mut raw_open = None;
    let mut subject = name.clone();
    let mut demosaic = None;
    let mut film = None;
    if let Some(start) = raw {
        if start.auto_tone {
            photocraft_algo::camera_raw::auto_tone(&source.proxy, &mut settings);
        }
        source.set_raw_curve(tone_curve(&start.raw));
        subject = start.raw.name.clone();
        demosaic = Some(to_framework(start.raw.demosaic));
        film = Some(film_items(app, &start.raw));
        raw_open = Some(start.raw);
    }
    let raw_target = match target {
        Target::NewFilter => RawTarget::Filter,
        Target::SmartFilter(_) => RawTarget::SmartFilter,
        Target::OpenRaw => RawTarget::OpenRaw,
    };
    let dyn_source: Arc<dyn RawDevelopSource> = source.clone();
    // What the raw opens as, for the footer: only a raw being opened has one.
    let output = (target == Target::OpenRaw).then(|| output_line(&app.session.prefs().raw_defaults, w, h));
    if showing_another {
        let (_, current, _) = film.unwrap_or_default();
        let shot = raw_open.as_ref().and_then(shot_info);
        if let Some(hosted) = hosted_mut(app) {
            hosted.set_source(dyn_source);
            hosted.workspace_mut().show_item_of(current, PixelSize::new(w as u32, h as u32), settings, original.clone(), demosaic);
            hosted.workspace_mut().set_shot_info(shot.map(Label::from));
            hosted.workspace_mut().set_output_line(output.map(Label::from));
        }
    } else {
        let mut open = RawDevelopOpen::new(subject, PixelSize::new(w as u32, h as u32), raw_target, settings).original(original.clone()).navigation(navigation);
        if let Some(checker) = checkerboard {
            open = open.checkerboard(checker);
        }
        if let Some(demosaic) = demosaic {
            open = open.demosaic(demosaic);
        }
        let mut kept_snapshots = Vec::new();
        if let Some((items, current, snapshots)) = film {
            open = open.filmstrip(items, current);
            kept_snapshots = snapshots;
        }
        // OK is held: a failed filter command keeps the workspace open with its settings.
        let mut workspace = RawDevelopWorkspace::new(open);
        for (at, snapshots) in kept_snapshots.into_iter().enumerate() {
            workspace.set_item_snapshots(at, snapshots);
        }
        workspace.set_presets(super::presets::listed(app));
        workspace.set_shot_info(raw_open.as_ref().and_then(shot_info).map(Label::from));
        workspace.set_output_line(output.map(Label::from));
        app.framework.dialogs.open(HostedWorkspace::new(workspace, dyn_source).held_ok());
    }
    app.raw = Some(RawSession {
        layer,
        target,
        raw_open,
        original,
        source,
        #[cfg(test)]
        gpu,
    });
    if target == Target::OpenRaw {
        super::filmstrip::sync_pictures(app, ctx);
    }
    // The shown raw's lens and white balance, for Optics and the presets.
    super::lens::tell(app);
    Ok(())
}

#[cfg(test)]
mod box_average_tests {
    use super::{Rect, box_average};
    use photocraft_color::PixelFormat;
    use photocraft_raster::Surface;

    /// The clamped reference: every block row read, past the last row the last row again.
    fn reference(surf: &Surface, area: Rect, k: usize) -> Vec<[f32; 4]> {
        let (w, h) = (area.width() as usize, area.height() as usize);
        let (pw, ph) = (w.div_ceil(k), h.div_ceil(k));
        let mut out = Vec::new();
        let mut row = vec![[0.0f32; 4]; w];
        for py in 0..ph {
            let mut acc = vec![[0.0f32; 5]; pw];
            for dy in 0..k {
                let y = area.y0 + (py * k + dy).min(h - 1) as i32;
                surf.read_rgba_into(Rect::new(area.x0, y, area.x1, y + 1), &mut row);
                for (x, q) in row.iter().enumerate() {
                    for c in 0..4 {
                        acc[x / k][c] += q[c];
                    }
                    acc[x / k][4] += 1.0;
                }
            }
            out.extend(acc.iter().map(|a| [a[0] / a[4], a[1] / a[4], a[2] / a[4], a[3] / a[4]]));
        }
        out
    }

    #[test]
    fn blocks_past_the_last_row_match_the_clamped_average() {
        let mut surf = Surface::new(PixelFormat::RGBA32F);
        for x in 0..37 {
            for y in 0..5 {
                surf.fill_rect(Rect::new(x, y, x + 1, y + 1), &[x as f32 / 37.0, y as f32 / 5.0, 0.5, 1.0]);
            }
        }
        for (area, k) in [(Rect::new(0, 0, 37, 5), 2), (Rect::new(0, 0, 37, 5), 4), (Rect::new(0, 2, 37, 3), 16), (Rect::new(3, 0, 37, 5), 7)] {
            let (got, want) = (box_average(&surf, area, k), reference(&surf, area, k));
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                assert!(g.iter().zip(w).all(|(a, b)| (a - b).abs() < 1e-5), "{area:?} k={k}: {g:?} vs {w:?}");
            }
        }
    }

    /// Samples near f32::MAX stay finite: the weighted sums are held in f64.
    #[test]
    fn huge_samples_do_not_overflow() {
        let mut surf = Surface::new(PixelFormat::RGBA32F);
        let big = f32::MAX / 2.0;
        surf.fill_rect(Rect::new(0, 0, 2, 1), &[big, -big, big, 1.0]);
        let got = box_average(&surf, Rect::new(0, 0, 2, 1), 4);
        assert!(got.iter().flatten().all(|v| v.is_finite()), "{got:?}");
    }
}
