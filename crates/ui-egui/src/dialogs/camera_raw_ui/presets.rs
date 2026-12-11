//! RAW Develop's presets: named settings kept as files in `<config>/presets/raw-develop/`, one JSON file per preset
//! (the settings beside the file's `format` and `version`), so a preset can be copied to another computer. The
//! workspace lists them when it opens and reports each save and delete; this keeps the files. The web build keeps
//! none.

use super::{CameraRaw, PhotocraftApp, Value, hosted_mut};
use craft::imaging::ui::raw_develop::RawPreset;

/// The presets' kind: their folder's name and each file's `format`.
#[cfg(not(target_arch = "wasm32"))]
const KIND: &str = "raw-develop";

/// The presets' folder, under the settings store's folder (none without one: nothing is kept).
#[cfg(not(target_arch = "wasm32"))]
fn folder(app: &PhotocraftApp) -> craft::settings::presets::PresetFolder<CameraRaw> {
    let dir = app.services.settings.as_ref().and_then(|(store, _)| store.dir());
    craft::settings::presets::PresetFolder::new(dir, KIND)
}

/// The presets kept, sorted by name; unreadable files are left out (and left where they are).
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn listed(app: &PhotocraftApp) -> Vec<RawPreset> {
    let folder = folder(app);
    folder.list().into_iter().filter_map(|name| folder.load(&name).ok().map(|settings| RawPreset::new(name, settings))).collect()
}

#[cfg(target_arch = "wasm32")]
pub(super) fn listed(_app: &PhotocraftApp) -> Vec<RawPreset> {
    Vec::new()
}

/// Keeps `settings` as the preset `name`, in place of one of that name (ignoring case). On failure the workspace
/// lists what is kept again, so it never shows a preset that wasn't saved.
pub(super) fn save(app: &mut PhotocraftApp, name: &str, settings: &CameraRaw) -> Result<Value, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let kept = folder(app).save(name, settings).map_err(|e| e.to_string());
    #[cfg(target_arch = "wasm32")]
    let kept: Result<(), String> = {
        let _ = settings;
        Err(tl!("presets can't be kept in the browser").to_string())
    };
    finish(app, kept, crate::i18n::fmt(tl!("Saved the preset {name}"), &[("name", name)]), name)
}

/// Forgets the preset `name`.
pub(super) fn delete(app: &mut PhotocraftApp, name: &str) -> Result<Value, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let kept = folder(app).delete(name).map_err(|e| e.to_string());
    #[cfg(target_arch = "wasm32")]
    let kept: Result<(), String> = Ok(());
    finish(app, kept, crate::i18n::fmt(tl!("Deleted the preset {name}"), &[("name", name)]), name)
}

/// Reports a save or delete: `done` on the status line, or the error, after which the workspace lists the presets
/// as they are kept.
fn finish(app: &mut PhotocraftApp, kept: Result<(), String>, done: String, name: &str) -> Result<Value, String> {
    match kept {
        Ok(()) => {
            app.ui.status = done;
            app.ui.status_error = false;
            Ok(Value::Null)
        }
        Err(e) => {
            let presets = listed(app);
            if let Some(hosted) = hosted_mut(app) {
                hosted.workspace_mut().set_presets(presets);
            }
            Err(crate::i18n::fmt(tl!("The preset {name} couldn't be kept: {error}"), &[("name", name), ("error", &e)]))
        }
    }
}
