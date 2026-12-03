//! The denoise model RAW Develop's Denoise runs: the first model installed in the settings folder's `denoise-models`
//! (a subfolder per model, holding `model.onnx` and the `denoise-model.json` that describes it), read once on a
//! background thread. None is part of PhotoCraft: without one, Denoise runs the built-in denoiser. The workspace is
//! told which, so the Detail section says it.

use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};

use super::{PhotocraftApp, hosted_mut};

/// How the model goes.
#[derive(Clone, Debug, Default)]
enum Model {
    /// Not looked for yet.
    #[default]
    Unread,
    /// Being read from the folder.
    Reading,
    /// The model in use, by name.
    Ready(String),
    /// No model installed.
    None,
    /// The model by this name couldn't be read, for this reason.
    Failed(String, String),
}

/// The folder looked in, and what came of it.
static STATE: Mutex<(Option<PathBuf>, Model)> = Mutex::new((None, Model::Unread));

/// The models' folder: `denoise-models` in the settings folder; `None` without one.
fn folder(app: &PhotocraftApp) -> Option<PathBuf> {
    app.services.settings.as_ref().and_then(|(store, _)| store.dir()).map(|dir| dir.join("denoise-models"))
}

/// Starts reading the model when the folder is new, and tells the workspace what Denoise runs.
pub(super) fn tell(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let Some(dir) = folder(app) else { return };
    let model = {
        let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        if state.0.as_ref() != Some(&dir) {
            *state = (Some(dir.clone()), Model::Reading);
            read(dir, ctx.clone());
        }
        state.1.clone()
    };
    let shown = match model {
        Model::Ready(name) => Some(name),
        Model::Failed(name, why) => {
            Some(crate::i18n::fmt(tl!("the built-in denoiser ({model} could not be read: {why})"), &[("model", name.as_str()), ("why", why.as_str())]))
        }
        Model::Unread | Model::Reading | Model::None => None,
    };
    if let Some(hosted) = hosted_mut(app) {
        hosted.workspace_mut().set_denoiser(shown);
    }
}

/// Reads the first model installed in `dir` on a thread of its own and sets it for the develop.
#[cfg(not(target_arch = "wasm32"))]
fn read(dir: PathBuf, ctx: egui::Context) {
    let spawned = std::thread::Builder::new().name("denoise-model".into()).spawn(move || {
        let found = craft::raw_denoise::installed::installed(&dir).into_iter().next();
        let model = match found {
            None => Model::None,
            Some(one) => match craft::raw_denoise::runtime::CpuRunner::load(&one.onnx, &one.manifest) {
                Ok(runner) => {
                    photocraft_io::raw::set_denoise_model(Some(std::sync::Arc::new(runner)));
                    Model::Ready(one.manifest.name.clone())
                }
                Err(e) => Model::Failed(one.manifest.name.clone(), e.to_string()),
            },
        };
        let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        if state.0.as_ref() == Some(&dir) {
            state.1 = model;
        }
        ctx.request_repaint();
    });
    if let Err(e) = spawned {
        STATE.lock().unwrap_or_else(PoisonError::into_inner).1 = Model::Failed(String::new(), e.to_string());
    }
}

/// The browser runs no model.
#[cfg(target_arch = "wasm32")]
fn read(_: PathBuf, _: egui::Context) {
    STATE.lock().unwrap_or_else(PoisonError::into_inner).1 = Model::None;
}
