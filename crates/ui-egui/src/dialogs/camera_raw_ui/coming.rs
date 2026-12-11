//! Raws of one File › Open that are still being developed. As in Photoshop's Camera Raw, the
//! open-time dialog's filmstrip has a tile for every raw of the set from the start, showing the
//! camera's embedded preview until the raw itself is developed. Picking a tile that isn't
//! developed yet moves its open to the front of the queue, and the dialog shows it when it lands.
//! Open opens the picked raws still on their way with the settings synced to them (or their
//! defaults) and stops the rest; Cancel and Done stop them all, Done keeping synced settings in
//! their sidecars.

use super::open::Target;
use super::{CameraRaw, PhotocraftApp};
use photocraft_doc::DocId;
use std::sync::{Arc, Mutex};

/// Raw file name extensions (File › Open's "RAW images" filter): only these get a tile before
/// they are decoded. The open itself still decides by the file's bytes.
const RAW_EXTENSIONS: &[&str] = &["dng", "cr2", "cr3", "nef", "nrw", "arw", "pef", "orf", "rw2", "raf"];

/// Raws of the set developed ahead of the one shown, while the dialog is up: the next picks show
/// without waiting, and nothing else takes the machine from the raw being looked at.
const OPEN_AHEAD: usize = 2;
/// Raws of a set developed at once (other files open more at a time).
pub(crate) const SET_OPENS_AT_ONCE: usize = 2;

/// Long side of a tile's embedded preview, in pixels (the filmstrip's thumbnail size).
const PREVIEW_SIDE: u32 = 240;
/// Long side of the embedded preview that stands in on the canvas for a picked raw still being
/// developed.
const STAND_IN_SIDE: u32 = 2048;

/// A filmstrip tile for a raw of the set.
pub struct RawTile {
    pub(super) name: String,
    pub(super) path: String,
    /// The raw's document once it has been developed and joined the filmstrip's raws.
    pub(super) document: Option<DocId>,
    /// The open ended without a raw for the dialog (it failed, or opened as its preview).
    pub(super) gone: bool,
    /// The embedded preview, filled in by a worker thread.
    preview: Arc<Mutex<Option<egui::ColorImage>>>,
    pub(super) tex: Option<egui::TextureHandle>,
    /// Settings synced to it from the shown raw before it was developed: it takes them when it lands.
    pub(super) synced: Option<CameraRaw>,
}

/// What happens to a raw of the set that lands after the dialog closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AfterDialog {
    /// Open, with its tile picked: it opens developed with its defaults (sidecar, Auto), without the dialog.
    OpenPlain,
    /// Cancel, Done, or Open without its tile picked: it closes again.
    Close,
}

/// The tiles of the set being opened, and what the dialog asked of them.
#[derive(Default)]
pub struct RawComing {
    pub(super) tiles: Vec<RawTile>,
    /// The path of the tile picked before its raw was developed: shown as soon as it is.
    pub(super) wanted: Option<String>,
    /// Raws of a set whose dialog has closed, by path.
    after: Vec<(String, AfterDialog)>,
    /// Raws of a set opened by Open after their dialog closed, with the settings synced to them, by path.
    synced_after: Vec<(String, CameraRaw)>,
    /// The camera's preview of the wanted raw, standing in on the canvas until it is developed.
    stand_in: Option<StandIn>,
    /// A developed raw picked while its proxy was still being made: shown once it is
    /// (`filmstrip::show_waiting`), its camera preview standing in meanwhile.
    pub(super) waiting: Option<DocId>,
}

/// The embedded preview of a raw picked before it was developed, read on a worker, then shown.
pub(super) struct StandIn {
    path: String,
    name: String,
    picture: Arc<Mutex<Option<(egui::ColorImage, bool)>>>,
    /// Its texture, once handed to the workspace: kept while the workspace may draw it.
    tex: Option<egui::TextureHandle>,
}

/// Whether the open-time Camera Raw dialog is up, or about to be (a raw of the set is waiting
/// for it or still being developed): the other files' open prompts wait until it has closed.
pub(crate) fn holds_prompts(app: &PhotocraftApp) -> bool {
    app.raw.as_ref().is_some_and(|s| s.target == Target::OpenRaw)
        || !app.raw_shelf.is_empty()
        || app.raw_coming.tiles.iter().any(|t| t.document.is_none() && !t.gone)
}

/// Whether the open of the file at `path` may start now. While the set's dialog is up, a raw of
/// the set still waiting opens only when it is the one picked or lies from one tile before the
/// raw shown to [`OPEN_AHEAD`] after it. As in Camera Raw, a raw nobody looks at is developed only
/// when Open asks for it ([`finish_coming`]), and the opens no longer take the machine from the
/// raw being looked at (twenty large raws developing at once made every switch wait).
pub(crate) fn may_open_now(app: &PhotocraftApp, path: &str) -> bool {
    let Some(session) = app.raw.as_ref().filter(|s| s.target == Target::OpenRaw) else { return true };
    let Some(at) = app.raw_coming.tiles.iter().position(|t| t.path == path && t.document.is_none() && !t.gone) else { return true };
    let wanted = app.raw_coming.wanted.as_deref();
    if wanted == Some(path) {
        return true;
    }
    let shown_doc = session.raw_open.as_ref().map(|r| r.document);
    let order = tile_order(app);
    let shown = order.iter().position(|t| match *t {
        TileRef::Ready(s) => shown_doc.is_some() && app.raw_shelf.get(s).map(|h| h.raw.document) == shown_doc,
        TileRef::Coming(i) => wanted.is_some_and(|w| app.raw_coming.tiles.get(i).is_some_and(|t| t.path == w)),
    });
    let (Some(shown), Some(place)) = (shown, order.iter().position(|t| *t == TileRef::Coming(at))) else { return true };
    place + 1 >= shown && place <= shown + OPEN_AHEAD
}

/// Is `path` named like a raw file?
pub(crate) fn is_raw_name(path: &str) -> bool {
    std::path::Path::new(path).extension().and_then(|e| e.to_str()).is_some_and(|e| RAW_EXTENSIONS.iter().any(|r| e.eq_ignore_ascii_case(r)))
}

/// A raw at `path` starts opening in the background: it gets a filmstrip tile now, with its
/// embedded preview read on a worker, so the dialog shows the whole set when it first opens. A
/// raw opened while the dialog is already open joins it the old way (when it lands, in the
/// raws Open develops, without a tile).
pub(crate) fn expect_raw(app: &mut PhotocraftApp, name: &str, path: &str) {
    // Opened again: whatever the last dialog decided for this file no longer applies.
    app.raw_coming.after.retain(|(p, _)| p != path);
    app.raw_coming.synced_after.retain(|(p, _)| p != path);
    if !app.background_jobs || !app.session.prefs().raw_defaults.open_in_camera_raw || !is_raw_name(path) {
        return;
    }
    if app.raw.as_ref().is_some_and(|s| s.target == Target::OpenRaw) {
        return;
    }
    // The tiles of an earlier set that never reached the dialog (every open failed) go.
    if app.raw.is_none() && app.raw_shelf.is_empty() && still_coming(app).is_empty() {
        forget_tiles(app);
    }
    let coming = &mut app.raw_coming;
    if coming.tiles.iter().any(|t| t.path == path && !t.gone) {
        return;
    }
    let preview = Arc::new(Mutex::new(None));
    read_preview(path.to_string(), Arc::clone(&preview));
    coming.tiles.push(RawTile { name: name.to_string(), path: path.to_string(), document: None, gone: false, preview, tex: None, synced: None });
}

/// Reads the embedded preview of the raw at `path` into `into`, off the UI thread.
#[cfg(not(target_arch = "wasm32"))]
fn read_preview(path: String, into: Arc<Mutex<Option<egui::ColorImage>>>) {
    let _ = std::thread::Builder::new().name("raw tile preview".into()).spawn(move || {
        // The thumbnail the filmstrip showed for this file last time, as developed; else the
        // camera's own preview inside it.
        let img = cached_thumb(&path).or_else(|| {
            let bytes = std::fs::read(&path).ok()?;
            let (w, h, rgba) = photocraft_io::raw::tile_preview(&bytes, PREVIEW_SIDE)?;
            Some(egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba))
        });
        if let (Some(img), Ok(mut slot)) = (img, into.lock()) {
            *slot = Some(img);
        }
    });
}

/// Filmstrip thumbnails of developed raws, kept between sessions in a folder beside the scratch
/// folder (the shared preview cache's files, bounded): opening the same raws again shows each tile
/// as it was developed at once, not the camera's preview until it is developed again. None
/// without a scratch disk.
#[cfg(not(target_arch = "wasm32"))]
fn thumb_cache() -> Option<&'static craft::preview_cache::disk::DiskCache> {
    static CACHE: std::sync::OnceLock<Option<craft::preview_cache::disk::DiskCache>> = std::sync::OnceLock::new();
    CACHE
        .get_or_init(|| {
            let dir = photocraft_raster::spill::stats().dir?.parent()?.join("raw-thumbs");
            Some(craft::preview_cache::disk::DiskCache::new(&dir, 256 << 20))
        })
        .as_ref()
}

/// A thumbnail's key: the raw file at `path` as it is on disk (its length and when it changed), so
/// a changed file is not shown with an old picture.
#[cfg(not(target_arch = "wasm32"))]
fn thumb_key(path: &str) -> Option<craft::preview_cache::Hash128> {
    let meta = std::fs::metadata(path).ok()?;
    let changed = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
    Some(craft::preview_cache::Hasher128::new().str(&format!("raw thumb|{path}|{}|{changed}", meta.len())).finish())
}

/// The thumbnail kept for the raw at `path`.
#[cfg(not(target_arch = "wasm32"))]
fn cached_thumb(path: &str) -> Option<egui::ColorImage> {
    let img = thumb_cache()?.get(thumb_key(path)?)?;
    let bytes: Vec<u8> = img.data.iter().flatten().copied().collect();
    Some(egui::ColorImage::from_rgba_unmultiplied([img.width, img.height], &bytes))
}

/// Keeps `img`, the filmstrip's thumbnail of the developed raw at `path`, for the next time it is
/// opened: written off the UI thread.
pub(super) fn remember_thumb(path: &str, img: &egui::ColorImage) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let [width, height] = img.size;
        let data = img.pixels.iter().map(|c| [c.r(), c.g(), c.b(), 255]).collect();
        let picture = craft::preview_cache::Rgba8 { width, height, data };
        let path = path.to_string();
        let _ = std::thread::Builder::new().name("raw thumb keep".into()).spawn(move || {
            if let (Some(cache), Some(key)) = (thumb_cache(), thumb_key(&path)) {
                cache.put(key, &picture);
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (path, img);
}

#[cfg(target_arch = "wasm32")]
fn read_preview(_path: String, _into: Arc<Mutex<Option<egui::ColorImage>>>) {}

/// The raw of tile `path` was developed into `document` and joined the filmstrip's raws.
pub(super) fn landed(app: &mut PhotocraftApp, path: &str, document: DocId) {
    if let Some(tile) = app.raw_coming.tiles.iter_mut().find(|t| t.path == path && t.document.is_none() && !t.gone) {
        tile.document = Some(document);
    }
}

/// The open of `path` ended: a tile still without its raw won't get one.
pub(crate) fn open_ended(app: &mut PhotocraftApp, path: &str) {
    let mut gone = false;
    for tile in app.raw_coming.tiles.iter_mut().filter(|t| t.path == path && t.document.is_none()) {
        tile.gone = true;
        gone = true;
    }
    // A wanted raw that landed is shown by the dialog's next frame; one that won't land isn't.
    if gone && app.raw_coming.wanted.as_deref() == Some(path) {
        app.raw_coming.wanted = None;
    }
    // An open stopped after its dialog closed has nothing left to close.
    app.raw_coming.after.retain(|(p, _)| p != path);
    app.raw_coming.synced_after.retain(|(p, _)| p != path);
}

/// What to do with the raw of `path` that just opened, when its set's dialog has already closed
/// (consumed: a later open of the same file is an open like any other).
pub(crate) fn after_dialog(app: &mut PhotocraftApp, path: Option<&str>) -> Option<AfterDialog> {
    let path = path?;
    let at = app.raw_coming.after.iter().position(|(p, _)| p == path)?;
    Some(app.raw_coming.after.remove(at).1)
}

/// The settings synced to the raw of `path` that landed after its dialog closed with Open
/// (consumed).
pub(super) fn take_synced(app: &mut PhotocraftApp, path: Option<&str>) -> Option<CameraRaw> {
    let path = path?;
    let at = app.raw_coming.synced_after.iter().position(|(p, _)| p == path)?;
    Some(app.raw_coming.synced_after.remove(at).1)
}

/// The settings synced to the tile of `path`, a raw still being developed.
pub(super) fn synced_to(app: &PhotocraftApp, path: &str) -> Option<CameraRaw> {
    app.raw_coming.tiles.iter().find(|t| t.path == path && t.document.is_none()).and_then(|t| t.synced.clone())
}

/// The raws still being developed that have settings synced to them: their paths and settings.
pub(super) fn synced_coming(app: &PhotocraftApp) -> Vec<(String, CameraRaw)> {
    app.raw_coming.tiles.iter().filter(|t| t.document.is_none() && !t.gone).filter_map(|t| Some((t.path.clone(), t.synced.clone()?))).collect()
}

/// The paths of the tiles whose raws are still being developed.
fn still_coming(app: &PhotocraftApp) -> Vec<String> {
    app.raw_coming.tiles.iter().filter(|t| t.document.is_none() && !t.gone).map(|t| t.path.clone()).collect()
}

/// The dialog closed with Cancel or Done: the raws still on their way stop (an open that ends
/// anyway closes again).
pub(super) fn stop_the_rest(app: &mut PhotocraftApp) {
    finish_coming(app, &[]);
}

/// The dialog closed with Open: of the raws still on their way, those at `open` (picked in the
/// filmstrip) open when they land, with the settings synced to them or else their defaults, and
/// the others stop.
pub(super) fn finish_coming(app: &mut PhotocraftApp, open: &[String]) {
    for path in still_coming(app) {
        if open.contains(&path) {
            if let Some(synced) = synced_to(app, &path) {
                app.raw_coming.synced_after.push((path.clone(), synced));
            }
            app.raw_coming.after.push((path, AfterDialog::OpenPlain));
        } else if !crate::jobs_ui::cancel_open(app, &path) {
            app.raw_coming.after.push((path, AfterDialog::Close));
        }
    }
    forget_tiles(app);
}

fn forget_tiles(app: &mut PhotocraftApp) {
    app.raw_coming.tiles.clear();
    app.raw_coming.wanted = None;
    app.raw_coming.stand_in = None;
    // The decodes the set's opens kept for the dialog (up to a quarter of the memory) go with it.
    photocraft_io::raw::drop_kept_decodes();
}

/// Where the open-time dialog's filmstrip tiles come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TileRef {
    /// A developed raw: its place in `app.raw_shelf`.
    Ready(usize),
    /// A raw still being developed: its place in the set's tiles.
    Coming(usize),
}

/// The filmstrip in order: the set's tiles as they were opened (developed or not), then any
/// developed raw that isn't one of them.
pub(super) fn tile_order(app: &PhotocraftApp) -> Vec<TileRef> {
    let shelf_index = |doc: DocId| app.raw_shelf.iter().position(|h| h.raw.document == doc);
    let mut order: Vec<TileRef> = Vec::new();
    for (i, tile) in app.raw_coming.tiles.iter().enumerate() {
        // A tile whose raw was developed and then left the shelf (opened or closed) stays, empty.
        order.push(match tile.document.and_then(shelf_index) {
            Some(s) => TileRef::Ready(s),
            None => TileRef::Coming(i),
        });
    }
    for s in 0..app.raw_shelf.len() {
        if !order.contains(&TileRef::Ready(s)) {
            order.push(TileRef::Ready(s));
        }
    }
    order
}

/// Tile `i`'s embedded preview as a texture, once the worker has read it.
pub(super) fn preview_texture(app: &mut PhotocraftApp, ctx: &egui::Context, i: usize) -> Option<egui::load::SizedTexture> {
    let tile = app.raw_coming.tiles.get_mut(i)?;
    if tile.tex.is_none() {
        let img = tile.preview.lock().ok()?.take()?;
        tile.tex = Some(ctx.load_texture(format!("camera-raw-tile-{i}-{}", tile.path), img, egui::TextureOptions::LINEAR));
    }
    tile.tex.as_ref().map(egui::load::SizedTexture::from_handle)
}

/// Tile `i` was picked before its raw was developed: its open goes first, and the dialog shows
/// it when it lands.
pub(super) fn want(app: &mut PhotocraftApp, i: usize) -> Result<(), String> {
    let Some(tile) = app.raw_coming.tiles.get(i) else { return Ok(()) };
    let (name, path) = (tile.name.clone(), tile.path.clone());
    if tile.gone || tile.document.is_some() {
        return Err(crate::i18n::fmt(tl!("{name} can't be shown here: it didn't open as a raw"), &[("name", &name)]));
    }
    crate::jobs_ui::hurry_open(app, &path);
    // The raw as it was last developed with the settings it opens with shows meanwhile, else the
    // camera's own preview, larger than its tile's.
    let picture = Arc::new(Mutex::new(None));
    read_stand_in(path.clone(), Some(look_of(app, &path)), Arc::clone(&picture));
    app.raw_coming.stand_in = Some(StandIn { path: path.clone(), name: name.clone(), picture, tex: None });
    app.raw_coming.wanted = Some(path);
    app.ui.status = crate::i18n::fmt(tl!("Developing {name}…"), &[("name", &name)]);
    app.ui.status_error = false;
    Ok(())
}

/// The developed raw of `document` (named `name`, from the file at `path`) shows once its proxy
/// is made: its camera preview stands in meanwhile, so the window doesn't wait for the proxy.
pub(super) fn wait_for(app: &mut PhotocraftApp, document: DocId, name: &str, path: Option<&str>) {
    app.raw_coming.waiting = Some(document);
    let look = path.map(|path| look_of(app, path));
    app.raw_coming.stand_in = path.map(|path| {
        let picture = Arc::new(Mutex::new(None));
        read_stand_in(path.to_string(), look, Arc::clone(&picture));
        StandIn { path: path.to_string(), name: name.to_string(), picture, tex: None }
    });
    app.ui.status = crate::i18n::fmt(tl!("Preparing {name}…"), &[("name", name)]);
    app.ui.status_error = false;
}

/// Reads the picture of the raw at `path` that stands in on the canvas into `into`, off the UI
/// thread: the raw as PhotoCraft last developed it with `look` (the settings it opens with), else
/// the camera's preview inside the file, which shows the file as its camera or the application
/// that last saved it made it, not as it will develop here. True for PhotoCraft's own.
#[cfg(not(target_arch = "wasm32"))]
fn read_stand_in(path: String, look: Option<Look>, into: Arc<Mutex<Option<(egui::ColorImage, bool)>>>) {
    let _ = std::thread::Builder::new().name("raw stand-in".into()).spawn(move || {
        let img = look.and_then(|look| cached_look(&path, &look)).map(|img| (img, true)).or_else(|| {
            let bytes = std::fs::read(&path).ok()?;
            let (w, h, rgba) = photocraft_io::raw::tile_preview(&bytes, STAND_IN_SIDE)?;
            Some((egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba), false))
        });
        if let (Some(img), Ok(mut slot)) = (img, into.lock()) {
            *slot = Some(img);
        }
    });
}

#[cfg(target_arch = "wasm32")]
fn read_stand_in(_path: String, _look: Option<Look>, _into: Arc<Mutex<Option<(egui::ColorImage, bool)>>>) {}

/// The settings a raw opens with, for finding the picture of it developed with them: its sidecar's,
/// else Auto (worked out from the raw when it opens) or the defaults.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Look {
    Settings(Box<CameraRaw>),
    Auto,
}

/// The settings the raw at `path` opens with, as a [`Look`].
pub(super) fn look_of(app: &PhotocraftApp, path: &str) -> Look {
    if let Some((loaded, _, _)) = super::sidecar::read_configured_sidecar(app, path) {
        return Look::Settings(Box::new(loaded));
    }
    if app.session.prefs().raw_defaults.apply_auto_tone { Look::Auto } else { Look::Settings(Box::default()) }
}

/// Long side of a raw's picture kept as developed, to stand in for it the next time it opens.
pub(super) const LOOK_SIDE: usize = STAND_IN_SIDE as usize;

/// Pictures of raws as PhotoCraft developed them, kept between sessions beside the filmstrip's
/// thumbnails (bounded): one stands in for a raw being developed again with the same settings.
#[cfg(not(target_arch = "wasm32"))]
fn look_cache() -> Option<&'static craft::preview_cache::disk::DiskCache> {
    static CACHE: std::sync::OnceLock<Option<craft::preview_cache::disk::DiskCache>> = std::sync::OnceLock::new();
    CACHE
        .get_or_init(|| {
            let dir = photocraft_raster::spill::stats().dir?.parent()?.join("raw-looks");
            Some(craft::preview_cache::disk::DiskCache::new(&dir, 512 << 20))
        })
        .as_ref()
}

/// A kept picture's key: the raw file at `path` as it is on disk and the settings it was developed with.
#[cfg(not(target_arch = "wasm32"))]
fn look_key(path: &str, look: &Look) -> Option<craft::preview_cache::Hash128> {
    let meta = std::fs::metadata(path).ok()?;
    let changed = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
    Some(craft::preview_cache::Hasher128::new().str(&format!("raw look|{path}|{}|{changed}|{look:?}", meta.len())).finish())
}

#[cfg(not(target_arch = "wasm32"))]
fn cached_look(path: &str, look: &Look) -> Option<egui::ColorImage> {
    let img = look_cache()?.get(look_key(path, look)?)?;
    let bytes: Vec<u8> = img.data.iter().flatten().copied().collect();
    Some(egui::ColorImage::from_rgba_unmultiplied([img.width, img.height], &bytes))
}

/// Keeps the picture `make` makes, the raw at `path` developed with each of `looks`, for the next
/// time it opens: made and written off the UI thread.
pub(super) fn remember_look(path: String, looks: Vec<Look>, make: impl FnOnce() -> egui::ColorImage + Send + 'static) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = std::thread::Builder::new().name("raw look keep".into()).spawn(move || {
            let Some(cache) = look_cache() else { return };
            let img = make();
            let [width, height] = img.size;
            let data = img.pixels.iter().map(|c| [c.r(), c.g(), c.b(), 255]).collect();
            let picture = craft::preview_cache::Rgba8 { width, height, data };
            for look in &looks {
                if let Some(key) = look_key(&path, look) {
                    cache.put(key, &picture);
                }
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (path, looks, make);
}

/// Shows the wanted raw's camera preview in the workspace once it has been read, and puts it away
/// when nothing is wanted any more (the raw was shown, or its open ended without it).
pub(super) fn sync_stand_in(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let waiting = app.raw_coming.waiting.and_then(|d| app.raw_shelf.iter().find(|h| h.raw.document == d)).and_then(|h| h.raw.path.clone());
    let wanted = app.raw_coming.wanted.clone().or(waiting);
    let Some(stand_in) = app.raw_coming.stand_in.as_mut() else { return };
    if wanted.as_deref() != Some(stand_in.path.as_str()) {
        app.raw_coming.stand_in = None;
        if wanted.is_none()
            && let Some(hosted) = app.framework.dialogs.get_mut::<super::Hosted>()
        {
            hosted.workspace_mut().set_stand_in(None);
        }
        return;
    }
    if stand_in.tex.is_some() {
        return;
    }
    let Some((img, ours)) = stand_in.picture.lock().ok().and_then(|mut slot| slot.take()) else { return };
    let tex = ctx.load_texture(format!("camera-raw-stand-in-{}", stand_in.path), img, egui::TextureOptions::LINEAR);
    let label = if ours {
        crate::i18n::fmt(tl!("{name} as last developed, until it is developed again"), &[("name", &stand_in.name)])
    } else {
        crate::i18n::fmt(tl!("Camera preview of {name}"), &[("name", &stand_in.name)])
    };
    let picture = egui::load::SizedTexture::from_handle(&tex);
    stand_in.tex = Some(tex);
    if let Some(hosted) = app.framework.dialogs.get_mut::<super::Hosted>() {
        hosted.workspace_mut().set_stand_in(Some(craft::imaging::ui::raw_develop::RawStandIn::new(picture, label)));
    }
}

/// The filmstrip place of the wanted raw, once it has been developed (and forgets the wish).
pub(super) fn take_wanted(app: &mut PhotocraftApp) -> Option<usize> {
    let path = app.raw_coming.wanted.clone()?;
    let i = app.raw_coming.tiles.iter().position(|t| t.path == path)?;
    app.raw_coming.tiles[i].document?;
    let at = tile_order(app).iter().position(|r| matches!(r, TileRef::Ready(s) if Some(app.raw_shelf[*s].raw.document) == app.raw_coming.tiles[i].document))?;
    app.raw_coming.wanted = None;
    Some(at)
}
