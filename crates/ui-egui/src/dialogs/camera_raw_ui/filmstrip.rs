//! The open-time dialog's filmstrip: raws opened together wait side by side in one Camera Raw
//! dialog, as in Photoshop's. Each keeps its own settings and demosaic choice when another is
//! shown, Open develops the raws picked in the filmstrip and Cancel closes every one. The framework's `RawFilmstrip`
//! draws the tiles; this module holds the raws and their thumbnails.

use super::coming::TileRef;
use super::open::{Target, commit_open_raw, open_raw_with, return_on_failure};
use super::sidecar::read_configured_sidecar;
use super::{CameraRaw, PhotocraftApp, RawOpen, Rect, Value, hosted, image, json, workspace_demosaic};
use craft::imaging::ui::raw_develop::{DevelopSection, paste_sections};
use photocraft_engine::color_cmds::ColorExt;

/// Long side of a filmstrip thumbnail, in pixels: sharp on the filmstrip's larger tiles.
const THUMB_SIDE: usize = 360;

/// A raw waiting in the open-time dialog: opened (developed with the defaults) and reviewed
/// before Open keeps it.
pub struct HeldRaw {
    pub raw: RawOpen,
    /// Its settings and the settings it started from (its sidecar's, or the defaults) once it
    /// has been shown and left for another (`None`: not edited yet).
    pub(super) kept: Option<(CameraRaw, CameraRaw)>,
    /// The filmstrip thumbnail until it is first handed to the workspace, then its texture.
    pub(super) thumb: Option<egui::ColorImage>,
    // PLAN: the framework tile takes a `SizedTexture`, which does not own its texture: the handle stays here so the texture lives as long as the raw is held.
    tex: Option<egui::TextureHandle>,
    /// The develop the thumbnail was last taken from while the raw is shown ([`follow_edits`]).
    thumb_of: Option<u64>,
}

impl HeldRaw {
    pub(super) fn new(app: &PhotocraftApp, raw: RawOpen) -> Self {
        let index = super::open::document_index(app, raw.document);
        // Its proxy is made now, in the background, so showing it later is quick.
        if let Some(i) = index {
            super::convert::prefetch_document_proxy(app, i);
        }
        let thumb = index.and_then(|i| thumbnail(app, i));
        HeldRaw { raw, kept: None, thumb, tex: None, thumb_of: None }
    }
}

/// A filmstrip thumbnail of document `index` (a just-developed raw: its first pixel layer).
fn thumbnail(app: &PhotocraftApp, index: usize) -> Option<egui::ColorImage> {
    let doc = &app.session.documents().get(index)?.doc;
    let surf = doc.layers.iter().find_map(|l| l.surface())?;
    let area = doc.bounds();
    let (w, h) = (area.width() as usize, area.height() as usize);
    if w == 0 || h == 0 {
        return None;
    }
    let k = w.max(h).div_ceil(THUMB_SIDE).max(1);
    let (tw, th) = (w.div_ceil(k), h.div_ceil(k));
    let mut acc = vec![[0.0f32; 5]; tw * th];
    let mut row = vec![[0.0f32; 4]; w];
    for y in (0..h).step_by(k.div_ceil(2).max(1)) {
        surf.read_rgba_into(Rect::new(area.x0, area.y0 + y as i32, area.x1, area.y0 + y as i32 + 1), &mut row);
        for (x, q) in row.iter().enumerate().step_by(k.div_ceil(2).max(1)) {
            let a = &mut acc[(y / k) * tw + x / k];
            for c in 0..4 {
                a[c] += q[c];
            }
            a[4] += 1.0;
        }
    }
    let px: Vec<[f32; 4]> = acc.iter().map(|a| if a[4] > 0.0 { [a[0] / a[4], a[1] / a[4], a[2] / a[4], a[3] / a[4]] } else { [0.0; 4] }).collect();
    let display = app.session.color().canvas_display(doc).ok()?;
    Some(image(&px, tw, th, &display))
}

/// `px` (`w`×`h`) box-averaged down to at most [`THUMB_SIDE`] pixels on its long side.
fn shrink(px: &[[f32; 4]], w: usize, h: usize) -> (Vec<[f32; 4]>, usize, usize) {
    shrink_to(px, w, h, THUMB_SIDE)
}

/// `px` (`w`×`h`) box-averaged down to at most `side` pixels on its long side.
fn shrink_to(px: &[[f32; 4]], w: usize, h: usize, side: usize) -> (Vec<[f32; 4]>, usize, usize) {
    let k = w.max(h).div_ceil(side.max(1)).max(1);
    let (tw, th) = (w.div_ceil(k), h.div_ceil(k));
    let mut acc = vec![[0.0f32; 5]; tw * th];
    for (i, q) in px.iter().enumerate().take(w * h) {
        if let Some(a) = acc.get_mut((i / w / k) * tw + (i % w) / k) {
            for c in 0..4 {
                a[c] += q[c];
            }
            a[4] += 1.0;
        }
    }
    (acc.iter().map(|a| if a[4] > 0.0 { [a[0] / a[4], a[1] / a[4], a[2] / a[4], a[3] / a[4]] } else { [0.0; 4] }).collect(), tw, th)
}

/// The shown raw's tile follows its edits: each develop that lands once the edits stop (none queued) makes its
/// thumbnail again, instead of only when another raw is shown. A develop of an Alt view or a mask's overlay is not
/// the raw, so it makes none.
fn follow_edits(app: &mut PhotocraftApp) {
    let Some(session) = app.raw.as_ref() else { return };
    let Some(document) = session.raw_open.as_ref().map(|r| r.document) else { return };
    let source = session.source.clone();
    if source.pending() || hosted(app).is_none_or(|h| h.workspace().shows_a_view()) {
        return;
    }
    let Some(developed) = source.developed() else { return };
    let Some(held) = app.raw_shelf.iter_mut().find(|h| h.raw.document == document) else { return };
    if held.thumb_of == Some(developed.revision) || developed.processed.is_empty() {
        return;
    }
    held.thumb_of = Some(developed.revision);
    let (px, w, h) = shrink(&developed.processed, source.pw, source.ph);
    held.thumb = Some(image(&px, w, h, &source.display));
}

/// Hands each held raw's thumbnail to the workspace's tile, with whether the raw is edited.
pub(super) fn sync_pictures(app: &mut PhotocraftApp, ctx: &egui::Context) {
    follow_edits(app);
    let current = app.raw.as_ref().and_then(|s| s.raw_open.as_ref()).map(|r| r.document);
    let Some(shown) = hosted(app) else { return };
    let current_edited = !shown.workspace().session().is_identity();
    let mut pictures = Vec::new();
    for (at, tile) in super::coming::tile_order(app).into_iter().enumerate() {
        match tile {
            TileRef::Ready(s) => {
                let held = &mut app.raw_shelf[s];
                if let Some(img) = held.thumb.take() {
                    held.tex = Some(ctx.load_texture(format!("camera-raw-thumb-{}", held.raw.document.0), img, egui::TextureOptions::LINEAR));
                }
                let Some(tex) = &held.tex else { continue };
                let edited = if Some(held.raw.document) == current { current_edited } else { held.kept.as_ref().is_some_and(|(p, _)| !p.is_identity()) };
                pictures.push((at, egui::load::SizedTexture::from_handle(tex), edited));
            }
            // Not developed yet: the camera's embedded preview.
            TileRef::Coming(i) => {
                if let Some(tex) = super::coming::preview_texture(app, ctx, i) {
                    pictures.push((at, tex, false));
                }
            }
        }
    }
    // A raw that finished opening after the dialog opened follows the set's tiles in the order;
    // its tile is added once, at the end, where that order has it.
    let shown = hosted(app).map_or(0, |h| h.workspace().item_count());
    let added: Vec<_> = super::coming::tile_order(app).iter().skip(shown).map(|tile| (film_item(app, tile), tile_snapshots(app, tile))).collect();
    let Some(workspace) = app.framework.dialogs.get_mut::<super::Hosted>() else { return };
    for (k, (item, snapshots)) in added.into_iter().enumerate() {
        workspace.workspace_mut().push_item(item);
        workspace.workspace_mut().set_item_snapshots(shown + k, snapshots);
    }
    for (at, tex, edited) in pictures {
        workspace.workspace_mut().set_item_picture(at, tex, edited);
    }
}

/// The filmstrip tile of `tile`: its raw's name and the rating and colour label it keeps.
pub(super) fn film_item(app: &PhotocraftApp, tile: &TileRef) -> craft::imaging::ui::raw_develop::RawFilmItem {
    let (name, path) = tile_raw(app, tile);
    item_of(name, &path.as_deref().map(super::sidecar::read_keeps).unwrap_or_default())
}

/// The snapshots the raw of `tile` keeps in its sidecar.
pub(super) fn tile_snapshots(app: &PhotocraftApp, tile: &TileRef) -> Vec<craft::imaging::ui::raw_develop::RawPreset> {
    tile_raw(app, tile).1.as_deref().map(|path| snapshots_of(&super::sidecar::read_keeps(path))).unwrap_or_default()
}

/// The tile of the raw `name` with what its sidecar `keeps` beside the settings.
pub(super) fn item_of(name: String, keeps: &photocraft_io::camera_raw_xmp::Keeps) -> craft::imaging::ui::raw_develop::RawFilmItem {
    let label = keeps.label.as_deref().and_then(craft::imaging::ui::raw_develop::ColorLabel::from_name);
    craft::imaging::ui::raw_develop::RawFilmItem::new(name).rating(keeps.rating).color_label(label)
}

/// The snapshots a sidecar keeps, as the workspace lists them.
pub(super) fn snapshots_of(keeps: &photocraft_io::camera_raw_xmp::Keeps) -> Vec<craft::imaging::ui::raw_develop::RawPreset> {
    keeps.snapshots.iter().map(|(name, settings)| craft::imaging::ui::raw_develop::RawPreset::new(name.clone(), settings.clone())).collect()
}

/// The name and path of the raw of `tile`.
fn tile_raw(app: &PhotocraftApp, tile: &TileRef) -> (String, Option<String>) {
    match *tile {
        TileRef::Ready(s) => (app.raw_shelf[s].raw.name.clone(), app.raw_shelf[s].raw.path.clone()),
        TileRef::Coming(i) => (app.raw_coming.tiles[i].name.clone(), Some(app.raw_coming.tiles[i].path.clone())),
    }
}

/// The names and paths of the raws of filmstrip tiles `to`.
fn tile_raws(app: &PhotocraftApp, to: &[usize]) -> Vec<(String, Option<String>)> {
    let order = super::coming::tile_order(app);
    // A tile past the order is the raw shown when it isn't on the shelf (`convert::film_items` puts it last).
    let shown = app.raw.as_ref().and_then(|s| s.raw_open.as_ref()).map(|r| (r.name.clone(), r.path.clone()));
    to.iter()
        .filter_map(|at| match order.get(*at) {
            Some(TileRef::Ready(s)) => app.raw_shelf.get(*s).map(|h| (h.raw.name.clone(), h.raw.path.clone())),
            Some(TileRef::Coming(i)) => app.raw_coming.tiles.get(*i).map(|t| (t.name.clone(), Some(t.path.clone()))),
            None => shown.clone(),
        })
        .collect()
}

/// Merges the raws at `from` (filmstrip tiles) into a new picture with File › Automate's own merges: Merge to HDR Pro
/// (16 bits) or Photomerge (Auto layout). Each raw is read from its file as it opens; one with no file (opened from
/// bytes) can't be merged and is named in the refusal.
pub(super) fn merge(app: &mut PhotocraftApp, kind: craft::imaging::ui::raw_develop::MergeKind, from: &[usize]) -> Result<Value, String> {
    use craft::imaging::ui::raw_develop::MergeKind;
    let raws = tile_raws(app, from);
    let unread: Vec<String> = raws.iter().filter(|(_, path)| path.is_none()).map(|(name, _)| name.clone()).collect();
    if !unread.is_empty() {
        return Err(crate::i18n::fmt(tl!("These raws have no file to merge from: {names}"), &[("names", &unread.join(", "))]));
    }
    let paths: Vec<Value> = raws.into_iter().filter_map(|(_, path)| path.map(Value::from)).collect();
    if paths.len() < 2 {
        return Err(tl!("Merging needs two or more raws").to_string());
    }
    let (command, params) = match kind {
        MergeKind::Hdr => ("file.automate.mergeToHdrPro", serde_json::json!({"paths": paths, "mode": "16"})),
        _ => ("file.automate.photomerge", serde_json::json!({"paths": paths, "layout": "auto"})),
    };
    // A job when background jobs are on (the progress readout names it), else run at once; the merged picture opens
    // as a new document either way.
    crate::jobs_ui::run(app, command, params)
}

/// Changes what the sidecars of the raws at `to` (filmstrip tiles) keep beside their settings; the names of the raws
/// that can't keep it (no file, another application's sidecar, a write that failed).
fn keep_beside(app: &mut PhotocraftApp, to: &[usize], change: impl Fn(&mut photocraft_io::camera_raw_xmp::Keeps)) -> Vec<String> {
    let mut not_kept = Vec::new();
    for (name, path) in tile_raws(app, to) {
        let kept = path.is_some_and(|path| matches!(super::sidecar::store_keeps(app, &path, &change), super::sidecar::Stored::Written(_)));
        if !kept {
            not_kept.push(name);
        }
    }
    not_kept
}

/// Rate: the raws at `to` (filmstrip tiles) keep `rating` in their sidecars (1 to 5 stars, 0 none, −1 rejected). The
/// status line names the raws that can't keep it (no file, another application's sidecar, a write that failed): they
/// keep it while the dialog is open.
pub(super) fn rate(app: &mut PhotocraftApp, to: &[usize], rating: i8) -> Result<Value, String> {
    let not_kept = keep_beside(app, to, |keeps| keeps.rating = rating);
    if not_kept.is_empty() {
        app.ui.status = crate::i18n::fmt(tl!("Rated {count} raws"), &[("count", &to.len().to_string())]);
        app.ui.status_error = false;
    } else {
        app.ui.status = crate::i18n::fmt(tl!("The rating of {names} is kept only while RAW Develop is open"), &[("names", &not_kept.join(", "))]);
        app.ui.status_error = true;
    }
    Ok(json!({"rated": to.len() - not_kept.len(), "notKept": not_kept}))
}

/// Label: the raws at `to` keep the colour `label` (or none) in their sidecars, as [`rate`] keeps a rating.
pub(super) fn label(app: &mut PhotocraftApp, to: &[usize], label: Option<craft::imaging::ui::raw_develop::ColorLabel>) -> Result<Value, String> {
    let name = label.map(|l| l.name().to_owned());
    let not_kept = keep_beside(app, to, |keeps| keeps.label.clone_from(&name));
    if not_kept.is_empty() {
        app.ui.status = crate::i18n::fmt(tl!("Labeled {count} raws"), &[("count", &to.len().to_string())]);
        app.ui.status_error = false;
    } else {
        app.ui.status = crate::i18n::fmt(tl!("The label of {names} is kept only while RAW Develop is open"), &[("names", &not_kept.join(", "))]);
        app.ui.status_error = true;
    }
    Ok(json!({"labeled": to.len() - not_kept.len(), "notKept": not_kept}))
}

/// Snapshots: the raw at `at` keeps `snapshots` in its sidecar, as [`rate`] keeps a rating.
pub(super) fn keep_snapshots(app: &mut PhotocraftApp, at: usize, snapshots: &[craft::imaging::ui::raw_develop::RawPreset]) -> Result<Value, String> {
    let list: Vec<(String, CameraRaw)> = snapshots.iter().map(|s| (s.name.clone(), s.settings.clone())).collect();
    let not_kept = keep_beside(app, &[at], |keeps| keeps.snapshots.clone_from(&list));
    if !not_kept.is_empty() {
        app.ui.status = crate::i18n::fmt(tl!("The snapshots of {names} are kept only while RAW Develop is open"), &[("names", &not_kept.join(", "))]);
        app.ui.status_error = true;
    }
    Ok(json!({"notKept": not_kept}))
}

/// Shows raw `i` of the filmstrip, with the settings it was left with (its sidecar's, the
/// Camera Raw Defaults' Auto, or the defaults the first time).
pub(super) fn open_held(app: &mut PhotocraftApp, ctx: &egui::Context, i: usize) -> Result<(), String> {
    let held = app.raw_shelf.get(i).ok_or("no raw file at that place in the filmstrip")?;
    let (raw, kept) = (held.raw.clone(), held.kept.clone());
    let started = std::time::Instant::now();
    super::open::wake_on_decode(ctx);
    let shown = open_raw_with(app, ctx, raw, kept);
    log::info!("RAW Develop: showed filmstrip raw {} in {} ms", i + 1, started.elapsed().as_millis());
    // The raws beside it next, nearest first, in the background.
    let near = [i + 1, i.wrapping_sub(1), i + 2, i.wrapping_sub(2)];
    super::open::decode_ahead(near.iter().filter_map(|&j| app.raw_shelf.get(j)).filter_map(|h| h.raw.path.clone()).collect());
    shown
}

/// Shows the raw of filmstrip tile `to`; the one being left keeps its settings, and its thumbnail
/// shows them. A raw not developed yet is developed next and shown when it is.
/// Gives the raw shown its curve once it has arrived, when it was shown without one (its decode was still running),
/// and develops the preview again with it; the view and settings stay as they are.
pub(super) fn show_with_curve(app: &mut PhotocraftApp) {
    let Some(session) = app.raw.as_ref() else { return };
    let Some(path) = session.raw_open.as_ref().and_then(|r| r.path.clone()) else { return };
    if !super::open::curve_arrived(&path) {
        return;
    }
    let source = session.source.clone();
    source.set_raw_curve(super::open::known_curve(&path));
    if let Some(hosted) = super::hosted_mut(app) {
        let again: std::sync::Arc<dyn craft::imaging::ui::raw_develop::RawDevelopSource> = source;
        hosted.set_source(again);
    }
}

pub(super) fn show_raw(app: &mut PhotocraftApp, ctx: &egui::Context, to: usize) -> Result<(), String> {
    let Some(session) = app.raw.as_ref() else { return Ok(()) };
    if session.target != Target::OpenRaw {
        return Ok(());
    }
    let current = session.raw_open.as_ref().map(|r| r.document);
    let to = match super::coming::tile_order(app).get(to).copied() {
        Some(TileRef::Ready(s)) => s,
        Some(TileRef::Coming(i)) => {
            app.raw_coming.waiting = None;
            return super::coming::want(app, i);
        }
        None => return Ok(()),
    };
    // Picking a developed raw drops an earlier wish for one that wasn't, or for one whose proxy
    // was still being made.
    app.raw_coming.wanted = None;
    app.raw_coming.waiting = None;
    if app.raw_shelf.get(to).is_none_or(|h| Some(h.raw.document) == current) {
        return Ok(());
    }
    if let Some(held) = app.raw_shelf.get(to)
        && let Some(index) = super::open::document_index(app, held.raw.document)
        && !super::convert::proxy_ready(app, index, super::convert::PROXY_PATIENCE)
    {
        // Its proxy is still being made (seconds for a large raw): its camera preview stands in
        // and the raw shows once the proxy is made (`show_waiting`), instead of the window
        // waiting for it.
        let (document, name, path) = (held.raw.document, held.raw.name.clone(), held.raw.path.clone());
        super::coming::wait_for(app, document, &name, path.as_deref());
        return Ok(());
    }
    let started = std::time::Instant::now();
    keep_settings(app);
    let settings_ms = started.elapsed().as_millis();
    // The raw being left keeps its decode for when it is shown again: taken from the kept ones when it
    // was shown, it would otherwise be decoded anew each time (seconds for a large raw).
    if let Some(decode) = app.raw.as_ref().and_then(|s| s.raw_open.as_ref()).and_then(|r| r.decoded.clone()) {
        photocraft_io::raw::keep_decode(decode);
    }
    sync_pictures(app, ctx);
    let before_ms = started.elapsed().as_millis();
    // On success this shows the raw in the workspace. On failure the workspace stays on the raw being left, and
    // the other keeps its place in the filmstrip.
    let active = app.session.active_index();
    let shown = open_held(app, ctx, to);
    log::info!(
        "RAW Develop: switched to raw {} in {} ms (its settings kept in {settings_ms} ms, pictures in {} ms)",
        to + 1,
        started.elapsed().as_millis(),
        before_ms - settings_ms
    );
    if shown.is_err()
        && let Some(i) = active
    {
        app.session.set_active(i);
    }
    shown
}

/// Shows the raw picked while its proxy was still being made ([`super::coming::wait_for`]), once
/// the proxy is made; until then asks for another look in a tenth of a second.
pub(super) fn show_waiting(app: &mut PhotocraftApp, ctx: &egui::Context) -> Result<(), String> {
    let Some(document) = app.raw_coming.waiting else { return Ok(()) };
    let shelf = app.raw_shelf.iter().position(|h| h.raw.document == document);
    let (Some(s), Some(index)) = (shelf, super::open::document_index(app, document)) else {
        app.raw_coming.waiting = None;
        return Ok(());
    };
    // Only looked at, never waited for: this runs every frame, and a wait here held up each one
    // (clicks in the filmstrip went unseen).
    if !super::convert::proxy_ready(app, index, std::time::Duration::ZERO) {
        ctx.request_repaint_after(std::time::Duration::from_millis(100));
        return Ok(());
    }
    let Some(at) = super::coming::tile_order(app).iter().position(|t| matches!(t, TileRef::Ready(x) if *x == s)) else {
        app.raw_coming.waiting = None;
        return Ok(());
    };
    show_raw(app, ctx, at)
}

/// Stores the workspace's settings (and demosaic choice) on its filmstrip raw, and refreshes the
/// raw's thumbnail from the preview.
pub(super) fn keep_settings(app: &mut PhotocraftApp) {
    let Some(workspace) = hosted(app) else { return };
    let settings = workspace.workspace().session().clone();
    let Some(demosaic) = workspace_demosaic(workspace) else { return };
    keep(app, &settings, demosaic, true);
}

/// Stores `settings` and `demosaic` on the held raw of the shown one; with `thumbnail`, refreshes its thumbnail from the
/// develop of those settings.
pub(super) fn keep(app: &mut PhotocraftApp, settings: &CameraRaw, demosaic: photocraft_io::raw::Demosaic, thumbnail: bool) {
    let Some(session) = app.raw.as_ref() else { return };
    let Some(raw) = &session.raw_open else { return };
    let (document, original, source) = (raw.document, session.original.clone(), session.source.clone());
    // The settings it will open with next time that these are: these, and Auto when they are what
    // Auto gave a raw without a sidecar.
    let looks = raw.path.as_deref().map(|path| {
        let mut looks = vec![super::coming::Look::Settings(Box::new(settings.clone()))];
        if super::coming::look_of(app, path) == super::coming::Look::Auto && settings == &original {
            looks.push(super::coming::Look::Auto);
        }
        (path.to_string(), looks)
    });
    let Some(held) = app.raw_shelf.iter_mut().find(|h| h.raw.document == document) else { return };
    held.kept = Some((settings.clone(), original));
    held.raw.demosaic = demosaic;
    // The preview may not have caught up with the last edit: the thumbnail shows what was kept.
    // Leaving the dialog, only a preview that has is kept.
    let developed = match source.developed().filter(|d| &d.settings == settings) {
        Some(d) => d.processed.clone(),
        None if thumbnail => source.proxy_job(settings).run().px,
        None => return,
    };
    if developed.is_empty() {
        return;
    }
    // A picture of it as developed stands in for it the next time it opens, while it develops.
    if let Some((path, looks)) = looks {
        let (px, w, h) = shrink_to(&developed, source.pw, source.ph, super::coming::LOOK_SIDE);
        let display = std::sync::Arc::clone(&source.display);
        super::coming::remember_look(path, looks, move || image(&px, w, h, &display));
    }
    if thumbnail {
        let (px, w, h) = shrink(&developed, source.pw, source.ph);
        let thumb = image(&px, w, h, &source.display);
        // Its tile shows it so the next time the file is opened too.
        if let Some(path) = &held.raw.path {
            super::coming::remember_thumb(path, &thumb);
        }
        held.thumb = Some(thumb);
        held.tex = None;
    }
}

/// The settings Open develops a never-shown filmstrip raw with, and what they started from:
/// its sidecar's, else the Camera Raw Defaults' Auto when that is on, else the defaults.
pub(super) fn first_settings(app: &PhotocraftApp, raw: &mut RawOpen) -> (CameraRaw, Option<CameraRaw>) {
    if let Some((loaded, report, _)) = raw.path.as_deref().and_then(|path| read_configured_sidecar(app, path)) {
        raw.crop = report.crop;
        return (loaded.clone(), Some(loaded));
    }
    let mut p = CameraRaw::default();
    // From the proxy the dialog would use, so showing a raw doesn't change what Auto gives it.
    if app.session.prefs().raw_defaults.apply_auto_tone
        && let Some(st) = super::open::document_index(app, raw.document).and_then(|i| app.session.documents().get(i))
        && let Some(surf) = st.doc.layers.iter().find_map(|l| l.surface())
        && let Ok((area, w, h)) = super::convert::preview_area(st.doc.bounds(), surf)
    {
        let (proxy, ..) = super::convert::box_proxy(surf, area, w, h);
        photocraft_algo::camera_raw::auto_tone(&proxy, &mut p);
    }
    (p, None)
}

/// The settings a raw started from, for one given settings without being shown: its sidecar's, else
/// the defaults (Auto isn't worked out for it, as that means reading its whole picture).
pub(super) fn started_from(app: &PhotocraftApp, raw: &RawOpen) -> CameraRaw {
    raw.path.as_deref().and_then(|path| read_configured_sidecar(app, path)).map(|(loaded, _, _)| loaded).unwrap_or_default()
}

/// Sync: the filmstrip raws at `to` (tile indices; the shown one is never among them) take
/// `settings`, as if each had been shown and set so. A developed raw keeps them as its settings; one
/// still being developed takes them when it lands. Returns how many raws took them.
pub(super) fn sync_settings(app: &mut PhotocraftApp, to: &[usize], settings: &CameraRaw) -> usize {
    let order = super::coming::tile_order(app);
    let shown = app.raw.as_ref().and_then(|s| s.raw_open.as_ref()).map(|r| r.document);
    let mut synced = 0;
    for &at in to {
        match order.get(at) {
            Some(TileRef::Ready(s)) => {
                let Some(held) = app.raw_shelf.get(*s).filter(|h| Some(h.raw.document) != shown) else { continue };
                let original = match &held.kept {
                    Some((_, original)) => original.clone(),
                    None => started_from(app, &held.raw),
                };
                let Some(held) = app.raw_shelf.get_mut(*s) else { continue };
                held.kept = Some((settings.clone(), original));
                // Its thumbnail shows its old settings until it is shown again.
                synced += 1;
            }
            Some(TileRef::Coming(t)) => {
                if let Some(tile) = app.raw_coming.tiles.get_mut(*t) {
                    tile.synced = Some(settings.clone());
                    synced += 1;
                }
            }
            None => {}
        }
    }
    synced
}

/// Paste after Copy Some Settings: the filmstrip raws at `to` (the shown one never among them) take the fields of
/// `sections` from `copied` and keep their own others: what they keep already, or what they would start with. Returns
/// how many raws took them.
pub(super) fn paste_some(app: &mut PhotocraftApp, to: &[usize], copied: &CameraRaw, sections: &[DevelopSection]) -> usize {
    let order = super::coming::tile_order(app);
    let shown = app.raw.as_ref().and_then(|s| s.raw_open.as_ref()).map(|r| r.document);
    let mut pasted = 0;
    for &at in to {
        let base = match order.get(at) {
            Some(TileRef::Ready(s)) => match app.raw_shelf.get(*s).filter(|h| Some(h.raw.document) != shown) {
                Some(held) => match &held.kept {
                    Some((kept, _)) => kept.clone(),
                    None => first_settings(app, &mut held.raw.clone()).0,
                },
                None => continue,
            },
            Some(TileRef::Coming(t)) => app.raw_coming.tiles.get(*t).and_then(|tile| tile.synced.clone()).unwrap_or_default(),
            None => continue,
        };
        pasted += sync_settings(app, &[at], &paste_sections(&base, copied, sections));
    }
    pasted
}

/// Open with raws in the filmstrip: the raws picked in it open (`picked`, its tile indices, ⌘/Ctrl
/// and Shift clicks), the shown one as the dialog has it and every other with its own settings;
/// a plain click picks one raw, so Open then opens just that one. The raws not picked are left as
/// Done leaves them (their settings saved to their sidecars, and closed). Of the raws still on
/// their way, the picked ones open when they land, with the settings synced to them or else their
/// defaults, and the others stop (settings synced to them saved to their sidecars). One
/// reply for one raw, `{"opened": [...]}` for several. When the shown raw fails, the dialog and
/// every raw stay; when a background develop fails later, that raw comes back to the filmstrip
/// with its settings.
pub(super) fn open_picked(app: &mut PhotocraftApp, params: &CameraRaw, raw: &RawOpen, original: &CameraRaw, picked: &[usize]) -> Result<Value, String> {
    use super::sidecar::Stored;
    let order = super::coming::tile_order(app);
    let picked_docs: Vec<photocraft_doc::DocId> = picked
        .iter()
        .filter_map(|&at| match order.get(at) {
            Some(TileRef::Ready(s)) => app.raw_shelf.get(*s).map(|h| h.raw.document),
            _ => None,
        })
        .collect();
    let picked_coming: Vec<String> = picked
        .iter()
        .filter_map(|&at| match order.get(at) {
            Some(TileRef::Coming(i)) => app.raw_coming.tiles.get(*i).map(|t| t.path.clone()),
            _ => None,
        })
        .collect();
    // Each held raw but the shown one, with the settings it opens or is saved with, and whether it opens.
    let mut others: Vec<(RawOpen, CameraRaw, Option<CameraRaw>, bool)> = Vec::new();
    for held in app.raw_shelf.iter().filter(|h| h.raw.document != raw.document) {
        // A raw never shown opens with its sidecar's crop too.
        let mut held_raw = held.raw.clone();
        let (p, loaded) = match &held.kept {
            Some((p, original)) => (p.clone(), Some(original.clone())),
            None => first_settings(app, &mut held_raw),
        };
        let opens = picked_docs.contains(&held_raw.document);
        others.push((held_raw, p, loaded, opens));
    }
    let first = commit_open_raw(app, params, raw, Some(original))?;
    return_on_failure(app, &first, original);
    let mut opened = vec![(raw.document, first)];
    app.raw_shelf.clear();
    let mut failed = Vec::new();
    let mut unsaved = Vec::new();
    // A raw still on its way that isn't opened keeps the settings synced to it, as Done keeps them;
    // when its sidecar can't be written it opens with them instead, so they aren't lost.
    let mut opens_coming = picked_coming.clone();
    for (path, p) in super::coming::synced_coming(app).into_iter().filter(|(path, _)| !picked_coming.contains(path)) {
        if super::sidecar::store_synced(app, &path, &p) == Stored::Failed {
            unsaved.push(crate::file_open::display_name(&path));
            opens_coming.push(path);
        }
    }
    super::coming::finish_coming(app, &opens_coming);
    for (other, p, loaded, opens) in &others {
        if *opens {
            match commit_open_raw(app, p, other, loaded.as_ref()) {
                Ok(v) => {
                    return_on_failure(app, &v, loaded.as_ref().unwrap_or(&CameraRaw::default()));
                    opened.push((other.document, v));
                }
                // It stays open as developed with the defaults, its settings in its sidecar.
                Err(e) => failed.push(format!("{}: {e}", other.name)),
            }
            continue;
        }
        if super::sidecar::store_sidecar(app, other, p) == Stored::Failed {
            // Its settings would be lost: it stays open, as Done keeps a raw whose sidecar failed.
            unsaved.push(other.name.clone());
            continue;
        }
        if let Some(index) = super::open::document_index(app, other.document) {
            app.session.close(index);
        }
    }
    if !unsaved.is_empty() {
        crate::notices::error(app, crate::i18n::fmt(tl!("Settings could not be saved for {files}; they stay open"), &[("files", &unsaved.join(", "))]));
    }
    if !failed.is_empty() {
        crate::notices::error(app, failed.join("; "));
    }
    // The tab indices the replies give moved as the others closed.
    for (document, reply) in &mut opened {
        if let Some(index) = super::open::document_index(app, *document) {
            reply["document"] = json!(index);
        }
    }
    if let Some(index) = super::open::document_index(app, raw.document) {
        app.session.set_active(index);
    }
    app.sync_views();
    if opened.len() == 1 && opens_coming.is_empty() {
        return Ok(opened.remove(0).1);
    }
    Ok(json!({"opened": opened.into_iter().map(|(_, reply)| reply).collect::<Vec<_>>(), "coming": opens_coming.len()}))
}

/// Done: saves each raw's settings to its sidecar, as Camera Raw's Done does, and opens none of
/// them (they close again). `settings` are the shown raw's.
pub(super) fn done(app: &mut PhotocraftApp, settings: &CameraRaw) -> Value {
    use super::sidecar::Stored;
    let Some(raw) = app.raw.as_ref().and_then(|s| s.raw_open.clone()) else { return Value::Null };
    let mut raws = vec![(raw.clone(), settings.clone())];
    for held in app.raw_shelf.iter().filter(|h| h.raw.document != raw.document) {
        let mut held_raw = held.raw.clone();
        let p = match &held.kept {
            Some((p, _)) => p.clone(),
            None => first_settings(app, &mut held_raw).0,
        };
        raws.push((held_raw, p));
    }
    let mut stored: Vec<Stored> = raws.iter().map(|(raw, p)| super::sidecar::store_sidecar(app, raw, p)).collect();
    // The raws still on their way that settings were synced to keep them in their sidecars.
    for (path, p) in super::coming::synced_coming(app) {
        stored.push(super::sidecar::store_synced(app, &path, &p));
    }
    let saved: Vec<&String> = stored.iter().filter_map(|s| if let Stored::Written(name) = s { Some(name) } else { None }).collect();
    // A failed write (already in a notice) keeps the dialog and every raw open, so no edit is lost.
    if stored.contains(&Stored::Failed) {
        app.ui.status = tl!("Some settings could not be saved; the raws stay open").to_string();
        app.ui.status_error = true;
        return json!({"done": false, "saved": saved});
    }
    app.ui.status = if !saved.is_empty() {
        crate::i18n::fmt(tl!("Saved RAW Develop settings to {file}"), &[("file", &saved.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", "))])
    } else if stored.iter().all(|s| *s == Stored::Defaults) {
        tl!("Nothing to save: these raws are at their default settings").to_string()
    } else {
        tl!("No settings saved: these raws can't keep a sidecar here").to_string()
    };
    app.ui.status_error = saved.is_empty() && stored.contains(&Stored::Skipped);
    let saved = json!(saved);
    super::coming::stop_the_rest(app);
    app.raw_shelf.clear();
    for (raw, _) in &raws {
        if let Some(index) = super::open::document_index(app, raw.document) {
            app.session.close(index);
        }
    }
    app.sync_views();
    json!({"done": true, "saved": saved})
}
