//! What the shown raw's lens and white balance give the Optics section and the White Balance presets: the profile a
//! lens database has for the lens the raw names, the chromatic aberration measured on the picture, and the colour
//! temperature the raw was shot at.
//!
//! The database is lensfun's (CC BY-SA 3.0), never bundled with PhotoCraft: Optics' Download Lens Database fetches
//! it into the settings folder (`<settings>/lensfun`) on a background thread ([`start_download`]), pinned to one
//! lensfun commit by name, size and SHA-256 ([`craft::lensdb::download`]). The workspace is told again when the
//! download moves on ([`poll`]).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use craft::imaging::raw::LensProfile;
use craft::imaging::ui::raw_develop::LensStatus;
use craft::lensdb::{Exif, LensDb};
use serde_json::Value;

use super::{PhotocraftApp, hosted_mut};

/// How the download goes.
#[derive(Clone, Debug)]
enum Fetching {
    Idle,
    Running(u8),
    Failed(String),
}

/// The download's state, and a count of its changes the workspace is told about.
static FETCHING: Mutex<Fetching> = Mutex::new(Fetching::Idle);
static CHANGES: AtomicU64 = AtomicU64::new(0);
static TOLD: AtomicU64 = AtomicU64::new(0);
/// The database read, and the folder it was read from.
static LOADED: Mutex<Option<(PathBuf, Option<Arc<LensDb>>)>> = Mutex::new(None);

fn set(state: Fetching) {
    *FETCHING.lock().unwrap_or_else(PoisonError::into_inner) = state;
    CHANGES.fetch_add(1, Ordering::Relaxed);
}

fn fetching() -> Fetching {
    FETCHING.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

/// The database's folder: `lensfun` in the settings folder; `None` without one (the web build, a session with no
/// settings store), where no database is kept.
fn folder(app: &PhotocraftApp) -> Option<PathBuf> {
    app.services.settings.as_ref().and_then(|(store, _)| store.dir()).map(|dir| dir.join("lensfun"))
}

/// The browser keeps no database.
#[cfg(target_arch = "wasm32")]
fn database(_: &Path) -> Option<Arc<LensDb>> {
    None
}

/// The database in `dir`, read once and kept; `None` while it has no complete download.
#[cfg(not(target_arch = "wasm32"))]
fn database(dir: &Path) -> Option<Arc<LensDb>> {
    let mut loaded = LOADED.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((at, db)) = loaded.as_ref()
        && at == dir
    {
        return db.clone();
    }
    let db = craft::lensdb::download::complete(dir)
        .then(|| LensDb::load_dir(dir).ok())
        .flatten()
        .map(|(db, _skipped)| db)
        .filter(|db| !db.lenses.is_empty())
        .map(Arc::new);
    *loaded = Some((dir.to_path_buf(), db.clone()));
    db
}

/// Tells the workspace what it needs of the shown raw: the colour temperature it was shot at, what the database
/// knows of its lens, and the chromatic aberration measured on its stand-in.
pub(super) fn tell(app: &mut PhotocraftApp) {
    TOLD.store(CHANGES.load(Ordering::Relaxed), Ordering::Relaxed);
    let dir = folder(app);
    let Some(session) = app.raw.as_ref() else { return };
    let source = session.source.clone();
    let Some(raw) = session.raw_open.as_ref() else { return };
    let kelvin = raw.decoded.as_ref().and_then(|d| d.as_shot_kelvin()).map(|k| k as f32);
    let info = super::convert::camera_info(raw);
    let exif = info.as_ref().map(|i| Exif::new((i.make.clone(), i.model.clone()), i.lens.clone(), i.focal_length, i.focal_length_35mm, i.f_number));
    let db = dir.as_deref().and_then(database);
    let (status, profile) = match (&db, fetching()) {
        (None, Fetching::Running(done)) => (LensStatus::Downloading(done), None),
        (None, Fetching::Failed(why)) => (LensStatus::Failed(why), None),
        (None, _) if dir.is_some() => (LensStatus::NoDatabase, None),
        (None, _) => (LensStatus::Unknown, None),
        (Some(db), _) => match exif.as_ref().and_then(|e| db.lookup(e, source.full_w as f64, source.full_h as f64)) {
            Some(found) => {
                // The database's correction as the develop's profile: each plane's radial polynomial and the vignetting
                // gain, both in half-diagonals about the picture's centre.
                let profile = found.correction.as_ref().map(|c| {
                    let warp = c.warp.map(|w| w.planes.map(|[k0, k1, k2, k3, _, _]| [k0, k1, k2, k3]));
                    LensProfile::new(found.name.clone(), warp, c.vignette.map(|v| v.k))
                });
                (LensStatus::Found(found.name), profile)
            }
            None => match info.as_ref().and_then(|i| i.lens.clone()).filter(|l| !l.trim().is_empty()) {
                Some(lens) => (LensStatus::NotFound(lens), None),
                None => (LensStatus::NoLensInfo, None),
            },
        },
    };
    let ca = photocraft_algo::camera_raw::chromatic_scales(&source.proxy, source.pw, source.ph);
    if let Some(hosted) = hosted_mut(app) {
        let workspace = hosted.workspace_mut();
        workspace.set_as_shot_kelvin(kelvin);
        workspace.set_lens(profile, Some(ca));
        workspace.set_lens_status(status);
    }
}

/// Tells the workspace again when the download moved on since it was last told.
pub(super) fn poll(app: &mut PhotocraftApp) {
    if CHANGES.load(Ordering::Relaxed) != TOLD.load(Ordering::Relaxed) {
        tell(app);
    }
}

/// The app's transfer for [`craft::lensdb::download::fetch`]: HTTPS with resume and checks, through the update
/// client.
#[cfg(not(target_arch = "wasm32"))]
struct Transfer {
    http: craft::update::Http,
    stop: craft::update::Stop,
}

#[cfg(not(target_arch = "wasm32"))]
impl craft::lensdb::download::Fetch for Transfer {
    fn fetch(&self, url: &str, dest: &Path, size: u64, sha256: &str, progress: &mut dyn FnMut(u64)) -> Result<(), String> {
        self.http.download(url, dest, size, sha256, &self.stop, &mut |t| match t {
            craft::update::http::Transfer::Bytes { done, .. } | craft::update::http::Transfer::Reconnecting { done, .. } => progress(done),
        })
    }
}

/// Starts the lens database's download into the settings folder, on a background thread; the workspace hears how it
/// goes through [`poll`].
pub(super) fn start_download(app: &PhotocraftApp, ctx: &egui::Context) -> Result<Value, String> {
    if matches!(fetching(), Fetching::Running(_)) {
        return Ok(Value::Null);
    }
    let dir = folder(app).ok_or_else(|| tl!("the lens database needs a settings folder to be kept in").to_string())?;
    #[cfg(not(target_arch = "wasm32"))]
    {
        let http = craft::update::Http::new(concat!("PhotoCraft/", env!("CARGO_PKG_VERSION"), " lens database")).map_err(|e| e.to_string())?;
        set(Fetching::Running(0));
        let ctx = ctx.clone();
        std::thread::Builder::new()
            .name("lens-database".into())
            .spawn(move || {
                let transfer = Transfer { http, stop: craft::update::Stop::default() };
                let mut last = 0u8;
                let done = craft::lensdb::download::fetch(&dir, &[craft::lensdb::download::DEFAULT_MIRROR], &transfer, &mut |done, total| {
                    let percent = (done.saturating_mul(100) / total.max(1)).min(100) as u8;
                    if percent != last {
                        last = percent;
                        set(Fetching::Running(percent));
                        ctx.request_repaint();
                    }
                });
                // Read again on the next look-up: the folder's files were replaced.
                *LOADED.lock().unwrap_or_else(PoisonError::into_inner) = None;
                set(match done {
                    Ok(_) => Fetching::Idle,
                    Err(why) => Fetching::Failed(why),
                });
                ctx.request_repaint();
            })
            .map_err(|e| e.to_string())?;
        Ok(Value::Null)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (dir, ctx);
        Err(tl!("the browser keeps no lens database").to_string())
    }
}
