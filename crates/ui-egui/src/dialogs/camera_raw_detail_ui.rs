//! Full-resolution refinement of Camera Raw's interactive proxy. Native work is off the
//! UI thread; only the latest request runs (an older one is cancelled), and obsolete results
//! never replace new edits.
//!
//! The refinement covers the visible part of the picture (with a margin, so a small pan stays
//! sharp), not the whole frame: a large raw (100+ MP) is never developed whole just to show the
//! screenful the view needs. Zoomed out, it develops a reduction of the visible part, never finer
//! than the screen needs and never coarser than the proxy.
use craft::imaging::raw::RawDevelopSettings as CameraRaw;
use craft::imaging::scopes::ClippingMask;
#[cfg(test)]
use craft::imaging::scopes::clipping;
use craft::ui::canvas::PixelRect as RasterRect;
use egui::{Color32, ColorImage, Context};
use photocraft_algo::camera_raw::DevelopInputs;
use photocraft_geom::Rect as PixelRect;
use photocraft_raster::Surface;
use std::sync::mpsc::TryRecvError;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc::Receiver,
};

#[derive(Clone)]
pub(crate) enum Coverage {
    Selection(Surface),
    Mask(photocraft_doc::LayerMask),
    None,
}

/// A refinement's ticket, its pixels, and the pixels as the screen shows them (converted on the
/// worker: converting them on the UI thread as the canvas read them cost a frame of 100 ms or more
/// each time one landed).
type DetailResult = Result<(u64, Surface, Option<Arc<ColorImage>>), String>;

/// The texels a refinement at `place` has: at the document's own pixels when it is full size, from
/// (0, 0) when reduced.
fn surface_rect(place: Place) -> PixelRect {
    if place.scale <= 1 {
        place.region
    } else {
        PixelRect::new(0, 0, place.region.width().div_ceil(place.scale) as i32, place.region.height().div_ceil(place.scale) as i32)
    }
}

/// Document pixels one refinement develops at most (after its reduction): bounded work and
/// memory whatever the raw's size.
const DETAIL_BUDGET: u64 = 16_000_000;

/// A refinement made this session: the source's pixel state, the settings, whether the raw's tone
/// curve was in, and where it lies. Showing a raw again (a filmstrip switch back) takes its
/// refinement from here instead of developing it again (half a second to seconds each time).
#[derive(Clone, PartialEq)]
struct MadeKey {
    source: u64,
    params: CameraRaw,
    curve: bool,
    place: Place,
}

/// The refinements kept, newest last, with their size in bytes.
static MADE: std::sync::Mutex<Vec<(MadeKey, Surface, u64)>> = std::sync::Mutex::new(Vec::new());
/// The memory the kept refinements may take.
const MADE_BUDGET: u64 = 1 << 30;

fn made() -> std::sync::MutexGuard<'static, Vec<(MadeKey, Surface, u64)>> {
    MADE.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The kept refinement for `key`, moved to the newest place.
fn made_refinement(key: &MadeKey) -> Option<Surface> {
    let mut made = made();
    let at = made.iter().position(|(k, _, _)| k == key)?;
    let entry = made.remove(at);
    let surface = entry.1.clone();
    made.push(entry);
    Some(surface)
}

/// Keeps `surface` as the refinement for `key`; the oldest go first past [`MADE_BUDGET`].
fn keep_refinement(key: MadeKey, surface: &Surface) {
    let (w, h) = (key.place.region.width().div_ceil(key.place.scale), key.place.region.height().div_ceil(key.place.scale));
    let bytes = u64::from(w) * u64::from(h) * surface.channels() as u64 * 4;
    if bytes > MADE_BUDGET {
        return;
    }
    let mut made = made();
    made.retain(|(k, _, _)| *k != key);
    made.push((key, surface.clone(), bytes));
    while made.iter().map(|(_, _, b)| b).sum::<u64>() > MADE_BUDGET {
        made.remove(0);
    }
}

/// Where a refinement lies: the document pixels it covers and its reduction (each of its pixels
/// averages `scale` by `scale` document pixels).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub(crate) region: PixelRect,
    pub(crate) scale: u32,
}

impl Place {
    /// Whether this place shows `want` (document pixels) at least as finely as `scale`.
    fn covers(&self, want: PixelRect, scale: u32) -> bool {
        self.scale <= scale && self.region.contains_rect(&want)
    }
}

/// What to refine for the view: `visible` (document pixels) within `bounds`, at `zoom` screen
/// pixels per document pixel. Half the visible size again on each side when the budget allows;
/// the reduction is the largest power of two the screen does not need finer than, raised until
/// the work fits [`DETAIL_BUDGET`]. `None` when nothing is visible or the refinement would be no
/// finer than the proxy (whose blocks are `proxy_block` pixels on a side).
pub(crate) fn plan(bounds: PixelRect, visible: PixelRect, zoom: f64, proxy_block: u32) -> Option<Place> {
    let seen = visible.intersect(&bounds);
    if seen.is_empty() {
        return None;
    }
    let mut scale = 1u32;
    if zoom.is_finite() && zoom > 0.0 && zoom < 1.0 {
        let per_screen_pixel = (1.0 / zoom).floor().clamp(1.0, f64::from(1u32 << 20)) as u32;
        // The largest power of two at or below it.
        scale = 1 << (31 - per_screen_pixel.leading_zeros());
    }
    // A margin of a quarter of the view each way, for a short pan: half each way made the
    // refinement four times the view's size, and a large raw's took long enough at 100% that it
    // seemed never to come.
    let pad = |r: PixelRect| {
        let (dx, dy) = ((r.width() / 4) as i32, (r.height() / 4) as i32);
        PixelRect::new(r.x0.saturating_sub(dx), r.y0.saturating_sub(dy), r.x1.saturating_add(dx), r.y1.saturating_add(dy)).intersect(&bounds)
    };
    let cost = |r: PixelRect, s: u32| (u64::from(r.width()) * u64::from(r.height())) / (u64::from(s) * u64::from(s));
    let mut region = pad(seen);
    if cost(region, scale) > DETAIL_BUDGET {
        region = seen;
    }
    while cost(region, scale) > DETAIL_BUDGET && scale < (1 << 20) {
        scale *= 2;
    }
    (scale < proxy_block.max(1)).then_some(Place { region, scale })
}

pub(crate) struct DetailPreview {
    source: Surface,
    /// The open-time dialog's camera tone curve: Shadows, Highlights, Clarity, Texture and Dehaze
    /// then act on the raw data, in linear light before it (see [`develop`]).
    pub(crate) raw_curve: Option<Arc<Vec<[f32; 2]>>>,
    /// The previewed area: everything a refinement can cover.
    area: PixelRect,
    coverage: Coverage,
    /// The last accepted refinement, by the ticket of its request, and where it lies.
    result: Option<(u64, Surface)>,
    /// `result` as the screen shows it, when the worker converted it, by the same ticket.
    shown: Option<(u64, Arc<ColorImage>)>,
    /// The display the worker converts a refinement for; none converts it on the canvas's read.
    pub(crate) display: Option<Arc<photocraft_engine::display_color::CanvasDisplay>>,
    result_place: Place,
    /// The running refinement, by ticket, where it will lie and its own cancel flag.
    pending: Option<(u64, Receiver<DetailResult>)>,
    pending_place: Place,
    pending_cancel: Option<Arc<AtomicBool>>,
    /// Set when the dialog goes, for every job of this preview.
    cancel: Arc<AtomicBool>,
    pub(crate) error: Option<String>,
    failed_revision: Option<u64>,
    /// The clipping mask of `result`'s area, made on first ask and kept with its revision.
    mask: Option<(u64, Arc<ClippingMask>)>,
    /// Whether `result` is the develop of the settings last asked for, so it may be shown.
    pub(crate) ready: bool,
    /// The latest request's ticket: a result of any other is stale.
    ticket: u64,
    /// The source revision and settings the refinements are of; a change drops the shown one.
    settings: Option<(u64, CameraRaw)>,
    /// Counts accepted refinements, so the canvas reads the new pixels.
    pub(crate) generation: u64,
    /// The side of the proxy's blocks: a refinement no finer than that is not worth its work.
    pub(crate) proxy_block: u32,
}

impl Drop for DetailPreview {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        if let Some(cancel) = &self.pending_cancel {
            cancel.store(true, Ordering::Relaxed);
        }
    }
}

impl DetailPreview {
    pub(crate) fn new(source: Surface, area: PixelRect, coverage: Coverage) -> Self {
        let whole = Place { region: area, scale: 1 };
        Self {
            source,
            raw_curve: None,
            area,
            coverage,
            result: None,
            shown: None,
            display: None,
            result_place: whole,
            pending: None,
            pending_place: whole,
            pending_cancel: None,
            cancel: Arc::new(AtomicBool::new(false)),
            error: None,
            failed_revision: None,
            mask: None,
            ready: false,
            ticket: 0,
            settings: None,
            generation: 0,
            proxy_block: u32::MAX,
        }
    }

    /// The key of a refinement of `params` at `place`; `None` when it covers a selection or mask
    /// (those are not kept).
    fn made_key(&self, params: &CameraRaw, place: Place) -> Option<MadeKey> {
        matches!(self.coverage, Coverage::None).then(|| MadeKey {
            source: self.source.generation(),
            params: params.clone(),
            curve: self.raw_curve.is_some(),
            place,
        })
    }

    pub(crate) fn pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Whether `params` at source `revision` are an edit of the settings refined so far (none
    /// refined yet is not an edit: a raw just shown refines at once).
    pub(crate) fn is_edit(&self, revision: u64, params: &CameraRaw) -> bool {
        self.settings.as_ref().is_some_and(|(r, p)| *r != revision || p != params)
    }

    /// Drops the refinement of other settings than `params` (and stops one running), so the
    /// proxy's develop of them shows instead of an old refinement over it; nothing new starts
    /// until [`request`](Self::request).
    pub(crate) fn drop_stale(&mut self, revision: u64, params: &CameraRaw) {
        if self.is_edit(revision, params) {
            self.hide(revision, params);
        }
    }

    /// Puts the refinement away (and stops one running) whatever its settings, while the stand-in shows something
    /// else in place of the picture; the next [`request`](Self::request) develops it again.
    pub(crate) fn hide(&mut self, revision: u64, params: &CameraRaw) {
        self.settings = Some((revision, params.clone()));
        self.result = None;
        self.ready = false;
        self.mask = None;
        self.error = None;
        if let Some(old) = self.pending_cancel.take() {
            old.store(true, Ordering::Relaxed);
        }
        self.pending = None;
        self.ticket = self.ticket.wrapping_add(1);
        self.generation = self.generation.wrapping_add(1);
    }

    /// Takes a finished refinement of the latest request, so it is shown. The canvas asks for its
    /// revision every frame, which calls this; a refinement that lands wakes the UI for it.
    pub(crate) fn poll_latest(&mut self) {
        let ticket = self.ticket;
        self.poll(ticket);
    }

    /// Takes a finished refinement if it is of request `ticket`; any other is dropped.
    pub(crate) fn poll(&mut self, ticket: u64) {
        let Some((requested, rx)) = &self.pending else { return };
        let requested = *requested;
        let result = match rx.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Err("RAW Develop detail preview worker stopped".into()),
        };
        self.pending = None;
        self.pending_cancel = None;
        match result {
            Ok((r, surface, shown)) if r == ticket => {
                self.shown = shown.map(|image| (r, image));
                if let Some(key) = self.settings.clone().and_then(|(_, params)| self.made_key(&params, self.pending_place)) {
                    keep_refinement(key, &surface);
                }
                self.result = Some((r, surface));
                self.result_place = self.pending_place;
                self.mask = None;
                self.error = None;
                self.ready = true;
                self.generation = self.generation.wrapping_add(1);
            }
            Ok(_) => {} // A parameter changed while the worker was developing this one.
            Err(e) => {
                if requested == ticket {
                    self.error = Some(e);
                }
                self.failed_revision = Some(requested);
            }
        }
    }

    /// Starts the refinement of the `visible` part (document pixels) at `zoom` with `params`,
    /// unless the shown or the running one already covers it. A newer request cancels a running
    /// one: panning or a slider change never queues up stale work. `revision` counts the source's
    /// changes; `inputs` carry the seed and encoding gamma.
    pub(crate) fn request(&mut self, ctx: &Context, revision: u64, params: &CameraRaw, inputs: &DevelopInputs, visible: RasterRect, zoom: f64) {
        let visible = PixelRect::new(visible.x0, visible.y0, visible.x1, visible.y1);
        let Some(place) = plan(self.area, visible, zoom, self.proxy_block) else { return };
        let seen = visible.intersect(&self.area);
        let same = self.settings.as_ref().is_some_and(|(r, p)| *r == revision && p == params);
        if same {
            let shown = self.ready && self.result.is_some() && self.result_place.covers(seen, place.scale);
            let running = self.pending.is_some() && self.pending_place.covers(seen, place.scale);
            let failed = self.failed_revision == Some(self.ticket) && self.pending_place == place;
            if shown || running || failed {
                return;
            }
            // The view moved or zoomed over the same settings: the tiles follow it, kept as they are made, so a place
            // shown once shows again at once. A refinement chasing each pan step replaced the last one before it
            // landed, held the tiles back meanwhile, and each one that landed read the whole view again.
            if self.result.is_some() || self.pending.is_some() {
                return;
            }
        } else {
            // Other settings: the shown refinement is of the old ones.
            self.settings = Some((revision, params.clone()));
            self.result = None;
            self.ready = false;
            self.mask = None;
            self.generation = self.generation.wrapping_add(1);
        }
        self.error = None;
        if let Some(old) = self.pending_cancel.take() {
            old.store(true, Ordering::Relaxed);
        }
        self.pending = None;
        self.ticket = self.ticket.wrapping_add(1);
        let ticket = self.ticket;
        // Made before (the raw shown again): shown at once, nothing developed.
        if let Some(surface) = self.made_key(params, place).as_ref().and_then(made_refinement) {
            self.result = Some((ticket, surface));
            self.result_place = place;
            self.mask = None;
            self.ready = true;
            self.generation = self.generation.wrapping_add(1);
            return;
        }
        let source = self.source.clone();
        let raw_curve = self.raw_curve.clone();
        let coverage = self.coverage.clone();
        let display = self.display.clone();
        let params = params.clone();
        let inputs = DevelopInputs { pixel_scale: 1.0 / place.scale as f32, ..*inputs };
        let cancel = self.cancel.clone();
        let job_cancel = Arc::new(AtomicBool::new(false));
        let stop = job_cancel.clone();
        // The window the request came from: the workspace has its own, and waking only the main one
        // left a landed refinement unseen until the next input there.
        let viewport = ctx.viewport_id();
        let ctx = ctx.clone();
        let (tx, rx) = std::sync::mpsc::channel::<DetailResult>();
        let work = move || {
            let stopped = || cancel.load(Ordering::Relaxed) || stop.load(Ordering::Relaxed);
            if stopped() {
                return;
            }
            let started = std::time::Instant::now();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if place.scale == 1 {
                    develop(&source, raw_curve.as_deref().map(Vec::as_slice), place.region, &params, &inputs, &coverage)
                } else {
                    let reduced = reduce(&source, place.region, place.scale);
                    if stopped() {
                        return Surface::new(source.format());
                    }
                    let size = PixelRect::new(0, 0, place.region.width().div_ceil(place.scale) as i32, place.region.height().div_ceil(place.scale) as i32);
                    let at = Placed { at: (place.region.x0, place.region.y0, place.scale as i32), doc: &source };
                    develop_at(&reduced, raw_curve.as_deref().map(Vec::as_slice), size, &params, &inputs, &coverage, at)
                }
            }))
            .map(|surface| {
                let shown = display.as_ref().filter(|_| !stopped()).map(|d| Arc::new(crop_image(&surface, surface_rect(place), d)));
                (ticket, surface, shown)
            })
            .map_err(|_| "RAW Develop detail preview failed; the proxy remains available".into());
            let (w, h) = (place.region.width().div_ceil(place.scale), place.region.height().div_ceil(place.scale));
            let ms = started.elapsed().as_millis();
            if stopped() {
                log::info!("RAW Develop: refinement {w}x{h} at 1/{} stopped after {ms} ms (a newer one replaced it)", place.scale);
            } else {
                log::info!("RAW Develop: refinement {w}x{h} at 1/{} in {ms} ms", place.scale);
                let _ = tx.send(result);
                ctx.request_repaint_of(viewport);
                ctx.request_repaint();
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            // A closed dialog can leave one non-interruptible engine stage finishing. Serialize
            // that work with the next request instead of multiplying its peak memory; a queued
            // request that was replaced meanwhile returns at once.
            static WORKER: std::sync::Mutex<()> = std::sync::Mutex::new(());
            match std::thread::Builder::new().name("camera-raw-preview".into()).spawn(move || {
                let _guard = WORKER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                work();
            }) {
                Ok(_) => {
                    self.pending = Some((ticket, rx));
                    self.pending_place = place;
                    self.pending_cancel = Some(job_cancel);
                }
                Err(e) => {
                    self.error = Some(format!("Cannot start RAW Develop preview: {e}"));
                    self.failed_revision = Some(ticket);
                    self.pending_place = place;
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            // No browser worker/executor is available here. Preserve the interactive proxy
            // instead of blocking its UI with the full-image engine pipeline.
            drop(work);
            drop(rx);
            drop(job_cancel);
            self.error = Some("Full-resolution filtered preview requires a native RAW Develop worker; the web preview keeps the proxy".into());
            self.failed_revision = Some(ticket);
            self.pending_place = place;
        }
    }

    /// Writes the refined develop of `region` (document pixels) into `out`, one texel per `factor`
    /// pixels each way, as the canvas shows it (sRGBA, premultiplied); transparent where the
    /// region leaves the previewed area. `false` when there is nothing to serve (not refined for
    /// the current settings, the refinement does not cover all of the region, or the part is
    /// larger than 16 MP), and the caller then reads the proxy. Only the asked part is converted,
    /// never the whole image.
    pub(crate) fn read(&self, region: RasterRect, factor: u32, display: &photocraft_engine::display_color::CanvasDisplay, out: &mut ColorImage) -> bool {
        self.paint(region, factor, display, out, true)
    }

    /// Writes the refined develop over `out` (read for `region` at `factor` from the proxy) where
    /// the refinement covers part of `region`, leaving the rest as it is. The canvas reads in tiles
    /// larger than the view: a tile only partly refined showed all of it from the proxy, so a view
    /// at 100% stayed pixelated. `false` when nothing refined lies in it.
    pub(crate) fn overlay(&self, region: RasterRect, factor: u32, display: &photocraft_engine::display_color::CanvasDisplay, out: &mut ColorImage) -> bool {
        self.paint(region, factor, display, out, false)
    }

    /// [`read`](Self::read) (`whole`: all of `region` or nothing, the rest cleared) or
    /// [`overlay`](Self::overlay) (the refined part only).
    fn paint(&self, region: RasterRect, factor: u32, display: &photocraft_engine::display_color::CanvasDisplay, out: &mut ColorImage, whole: bool) -> bool {
        let Some((_, surface)) = self.result.as_ref().filter(|_| self.ready) else { return false };
        let place = self.result_place;
        let mut want = PixelRect::new(region.x0, region.y0, region.x1, region.y1).intersect(&self.area);
        if whole {
            if !want.is_empty() && !place.region.contains_rect(&want) {
                return false;
            }
        } else {
            want = want.intersect(&place.region);
            if want.is_empty() {
                return false;
            }
        }
        let s = i64::from(place.scale.max(1));
        // Where the refinement's pixels are: a full-resolution one lies at the document's own
        // pixels, a reduced one from (0, 0), a pixel per `s` document pixels from its region's corner.
        let origin = if s == 1 { (0, 0) } else { (place.region.x0, place.region.y0) };
        let at = |v: i32, origin: i32| (i64::from(v) - i64::from(origin)).div_euclid(s);
        let src_rect = if want.is_empty() {
            PixelRect::EMPTY
        } else {
            PixelRect::new(
                at(want.x0, origin.0) as i32,
                at(want.y0, origin.1) as i32,
                (at(want.x1 - 1, origin.0) + 1) as i32,
                (at(want.y1 - 1, origin.1) + 1) as i32,
            )
        };
        if u64::from(src_rect.width()) * u64::from(src_rect.height()) > 16_777_216 {
            return false;
        }
        if whole {
            out.pixels.fill(Color32::TRANSPARENT);
        }
        if want.is_empty() {
            return true;
        }
        // The worker's conversion of the whole refinement when there is one, else the part asked for.
        let ticket = self.result.as_ref().map(|(t, _)| *t);
        let converted = self.shown.as_ref().filter(|(t, _)| Some(*t) == ticket).map(|(_, image)| image.clone());
        let (src, src_rect) = match converted {
            Some(image) => (image, surface_rect(place)),
            None => (Arc::new(crop_image(surface, src_rect, display)), src_rect),
        };
        let factor = i64::from(factor.max(1));
        let (out_w, out_h) = (out.size[0], out.size[1]);
        let src_w = src.size[0];
        for oy in 0..out_h {
            let y = i64::from(region.y0) + oy as i64 * factor;
            if y < i64::from(want.y0) || y >= i64::from(want.y1) {
                continue;
            }
            let sy = (y - i64::from(origin.1)).div_euclid(s) - i64::from(src_rect.y0);
            for ox in 0..out_w {
                let x = i64::from(region.x0) + ox as i64 * factor;
                if x < i64::from(want.x0) || x >= i64::from(want.x1) {
                    continue;
                }
                let sx = (x - i64::from(origin.0)).div_euclid(s) - i64::from(src_rect.x0);
                let from = sy as usize * src_w + sx as usize;
                if let (Some(o), Some(s)) = (out.pixels.get_mut(oy * out_w + ox), src.pixels.get(from)) {
                    *o = *s;
                }
            }
        }
        true
    }

    #[cfg(test)]
    /// The clipped channels of every pixel of the refined area, with the revision they were made
    /// from; `None` while the area is not refined for the current revision. Made once per revision.
    pub(crate) fn clipping(&mut self) -> Option<(Arc<ClippingMask>, u64)> {
        let (revision, surface) = self.result.as_ref().filter(|_| self.ready)?;
        if let Some((r, mask)) = &self.mask
            && r == revision
        {
            return Some((mask.clone(), *r));
        }
        let (w, h) = (self.area.width() as usize, self.area.height() as usize);
        let mut mask = ClippingMask::new([w, h]);
        if let Some(band_rows) = CROP_BAND_PIXELS.checked_div(w) {
            // Read in bands of rows: a whole-area float copy of a large refinement would be gigabytes.
            let band_rows = band_rows.max(1);
            let mut band = vec![[0.0f32; 4]; band_rows * w];
            let mut y = 0;
            while y < h {
                let rows = band_rows.min(h - y);
                let y0 = self.area.y0 + y as i32;
                surface.read_rgba_into(PixelRect::new(self.area.x0, y0, self.area.x1, y0 + rows as i32), &mut band[..rows * w]);
                for (i, pixel) in band[..rows * w].iter().enumerate() {
                    let clipped = clipping(*pixel);
                    mask.shadows[y * w + i] = clipped.shadows;
                    mask.highlights[y * w + i] = clipped.highlights;
                }
                y += rows;
            }
        }
        let mask = Arc::new(mask);
        let revision = *revision;
        self.mask = Some((revision, mask.clone()));
        Some((mask, revision))
    }

    #[cfg(test)]
    pub(crate) fn sample(&self, p: [f32; 2], revision: u64, before: bool, params: &CameraRaw) -> Option<[f32; 4]> {
        if !self.ready || !p.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)) {
            return None;
        }
        let source = if before || params.is_identity() {
            &self.source
        } else if let Some((r, source)) = &self.result
            && *r == revision
        {
            source
        } else {
            return None;
        };
        let x = self.area.x0 + ((p[0] * self.area.width() as f32) as i32).min((self.area.width() - 1) as i32);
        let y = self.area.y0 + ((p[1] * self.area.height() as f32) as i32).min((self.area.height() - 1) as i32);
        Some(source.rgba(x, y))
    }
}

/// The full-size result of `params` over `area`. With a raw file's tone `curve`, the raw-stage
/// sliders are applied first to the whole area, from the whole frame's maps as Open computes them
/// ([`photocraft_io::raw::retone`]), then the rest of the pipeline: at 1:1 the preview shows close
/// to what Open will make. It retones the developed pixels, which already carry the black point,
/// so it differs from Open only in the deepest shadows, as `retone` documents.
pub(crate) fn develop(
    source: &Surface,
    curve: Option<&[[f32; 2]]>,
    area: PixelRect,
    params: &CameraRaw,
    inputs: &DevelopInputs,
    coverage: &Coverage,
) -> Surface {
    develop_at(source, curve, area, params, inputs, coverage, Placed { at: (0, 0, 1), doc: source })
}

/// Where a developed surface lies: its pixel `(x, y)` stands for document pixel `(at.0 + x · at.2, at.1 + y · at.2)`,
/// and `doc` is the whole document, which the stages that measure from the whole picture read (Optics, the masks,
/// Glow, Lens Blur).
#[derive(Clone, Copy)]
pub(crate) struct Placed<'a> {
    pub(crate) at: (i32, i32, i32),
    pub(crate) doc: &'a Surface,
}

/// [`develop`] of a reduction of the document, placed as `placed` says: that is where the coverage is sampled, and
/// what the stages that measure from the whole picture measure from.
pub(crate) fn develop_at(
    source: &Surface,
    curve: Option<&[[f32; 2]]>,
    area: PixelRect,
    params: &CameraRaw,
    inputs: &DevelopInputs,
    coverage: &Coverage,
    placed: Placed<'_>,
) -> Surface {
    let at = placed.at;
    let tone = photocraft_io::raw::Tone {
        shadows: params.shadows,
        highlights: params.highlights,
        clarity: params.clarity,
        texture: params.texture,
        dehaze: params.dehaze,
    };
    let (retoned, params) = match curve {
        Some(curve) if !tone.is_neutral() => {
            let (w, h) = (area.width() as usize, area.height() as usize);
            let mut px = vec![[0.0f32; 4]; w * h];
            source.read_rgba_into(area, &mut px);
            // A part of the picture (a tile, the visible part) takes the whole picture's tone: retoned on its own it
            // measured only itself and showed as a block of another brightness beside its neighbours.
            match tone_field(placed.doc, curve, tone) {
                Some((field, bounds)) if !(placed.at == (0, 0, 1) && area == bounds) => {
                    let s = f64::from(placed.at.2.max(1));
                    let x0 = f64::from(placed.at.0 - bounds.x0) + f64::from(area.x0) * s;
                    let y0 = f64::from(placed.at.1 - bounds.y0) + f64::from(area.y0) * s;
                    photocraft_io::raw::retone_part(&mut px, w, h, curve, &field, (x0, y0, s));
                }
                _ => photocraft_io::raw::retone(&mut px, w, h, curve, tone),
            }
            let fmt = source.format();
            let n = fmt.channels();
            // Written back in bands of rows, so only one band-sized buffer lives next to `px`
            // (a whole-area one is another 4 bytes per channel and pixel). Each band is read from
            // the source first to keep its stored alpha.
            let mut out = source.clone();
            let band = (65_536 / w.max(1)).max(1);
            let mut data = Vec::new();
            for (b, rows) in px.chunks(band * w.max(1)).enumerate() {
                let y0 = area.y0 + (b * band) as i32;
                let rect = PixelRect::new(area.x0, y0, area.x1, y0 + (rows.len() / w.max(1)) as i32);
                source.read_region_into(rect, &mut data);
                for (o, q) in data.chunks_exact_mut(n).zip(rows) {
                    let alpha = if fmt.alpha { o.get(n - 1).copied() } else { None };
                    photocraft_raster::from_rgba_into(&fmt, *q, o);
                    if let (Some(a), Some(last)) = (alpha, o.get_mut(n - 1)) {
                        *last = a;
                    }
                }
                out.write_region(rect, &data);
            }
            let mut rest = params.clone();
            (rest.shadows, rest.highlights, rest.clarity, rest.texture, rest.dehaze) = (0.0, 0.0, 0.0, 0.0, 0.0);
            (Some(out), rest)
        }
        _ => (None, params.clone()),
    };
    let base = retoned.as_ref().unwrap_or(source);
    let mut result = if photocraft_algo::camera_raw::measures_whole(&params) {
        develop_placed(base, area, &params, inputs, placed)
    } else {
        photocraft_engine::lens_cmds::camera_raw_surface(base, area, &params, inputs)
    };
    if matches!(coverage, Coverage::None) {
        return result;
    }
    let width = area.width() as usize;
    let channels = source.channels();
    let mut original = Vec::new();
    let mut row = Vec::new();
    for y in area.y0..area.y1 {
        let rect = PixelRect::new(area.x0, y, area.x1, y + 1);
        source.read_region_into(rect, &mut original);
        result.read_region_into(rect, &mut row);
        let doc_y = at.1.saturating_add(y.saturating_mul(at.2));
        for (x, (out, original)) in row.chunks_exact_mut(channels).zip(original.chunks_exact(channels)).take(width).enumerate() {
            let doc_x = at.0.saturating_add((area.x0 + x as i32).saturating_mul(at.2));
            let alpha = match coverage {
                Coverage::Selection(mask) => mask.sample_channel(doc_x, doc_y, 0),
                Coverage::Mask(mask) => mask.value(doc_x, doc_y),
                Coverage::None => 1.0,
            }
            .clamp(0.0, 1.0);
            for (out, original) in out.iter_mut().zip(original) {
                *out = *original + (*out - *original) * alpha;
            }
        }
        result.write_region(rect, &row);
    }
    result
}

/// `params` over `area` of `base`, a part of the document placed as `placed` says, for settings with a stage that
/// measures from the whole picture: the lens is undone reading past the part's edges (from `base` at full size, else
/// the document point by point), and the masks, Glow and Lens Blur measure from where the part lies.
fn develop_placed(base: &Surface, area: PixelRect, params: &CameraRaw, inputs: &DevelopInputs, placed: Placed<'_>) -> Surface {
    let (w, h) = (area.width() as usize, area.height() as usize);
    if w == 0 || h == 0 {
        return base.clone();
    }
    let s = placed.at.2.max(1);
    let sf = f64::from(s);
    let bounds = placed.doc.content_bounds();
    // The part in the whole picture, in the part's own pixels.
    let (part_x, part_y) = (f64::from(placed.at.0 - bounds.x0) / sf + f64::from(area.x0), f64::from(placed.at.1 - bounds.y0) / sf + f64::from(area.y0));
    let whole = photocraft_algo::camera_raw::Area::new(part_x, part_y, f64::from(bounds.width()) / sf, f64::from(bounds.height()) / sf);
    let mut px = vec![[0.0f32; 4]; w * h];
    base.read_rgba_into(area, &mut px);
    if !params.lens.is_neutral() {
        let source = LensSource::read(base, area, placed, whole);
        let read = |x: f32, y: f32, c: usize| source.sample(x, y, c);
        photocraft_algo::camera_raw::correct_lens(&mut px, (w, h), params, whole, inputs.encoding_gamma, &read);
    }
    let found = params.lens_blur.amount > 0.0
        || params.masks.iter().any(|m| m.is_active() && matches!(m.shape, craft::imaging::raw::MaskShape::Subject | craft::imaging::raw::MaskShape::Sky));
    let small = found.then(|| small_copy(placed.doc, bounds));
    photocraft_algo::camera_raw::develop_part(&mut px, (w, h), params, inputs, whole, small.as_ref().map(|(v, sw, sh)| (v.as_slice(), *sw, *sh)));
    let fmt = base.format();
    let n = fmt.channels();
    let original = base.read_region(area);
    let mut data = vec![0.0f32; w * h * n];
    for (i, (q, o)) in px.iter().zip(data.chunks_exact_mut(n)).enumerate() {
        photocraft_raster::from_rgba_into(&fmt, *q, o);
        if fmt.alpha
            && let (Some(a), Some(last)) = (original.get(i * n + n - 1), o.last_mut())
        {
            *last = *a;
        }
    }
    let mut out = base.clone();
    out.write_region(area, &data);
    out
}

/// The pixels a part's lens correction reads: the part and a margin round it, wide enough for the furthest a lens
/// moves a pixel, read once.
struct LensSource {
    px: Vec<[f32; 4]>,
    w: usize,
    h: usize,
    /// The part's corner in these pixels.
    left: f32,
    top: f32,
}

impl LensSource {
    /// The part `area` of `base` with its margin: from `base` itself at full size, else the document point by point.
    fn read(base: &Surface, area: PixelRect, placed: Placed<'_>, whole: photocraft_algo::camera_raw::Area) -> Self {
        // A tenth of the half-diagonal: more than any profile or the hand-set distortion moves a pixel.
        let margin = ((whole.width.hypot(whole.height) / 2.0 * 0.1).ceil() as i32 + 4).min(2048);
        let (w, h) = (area.width() as i32 + 2 * margin, area.height() as i32 + 2 * margin);
        let (wu, hu) = (w.max(1) as usize, h.max(1) as usize);
        let mut px = vec![[0.0f32; 4]; wu * hu];
        let bounds = placed.doc.content_bounds();
        let s = placed.at.2.max(1);
        let rect = PixelRect::new(area.x0 - margin, area.y0 - margin, area.x1 + margin, area.y1 + margin);
        let inside = rect.intersect(&base.content_bounds().union(&area));
        if s == 1 && !inside.is_empty() {
            let mut part = vec![[0.0f32; 4]; inside.width() as usize * inside.height() as usize];
            base.read_rgba_into(inside, &mut part);
            // Past the picture's edge, the edge's pixel.
            for y in 0..hu {
                for x in 0..wu {
                    let (dx, dy) = ((rect.x0 + x as i32).clamp(inside.x0, inside.x1 - 1), (rect.y0 + y as i32).clamp(inside.y0, inside.y1 - 1));
                    px[y * wu + x] = part[((dy - inside.y0) as usize) * inside.width() as usize + (dx - inside.x0) as usize];
                }
            }
        } else {
            for y in 0..hu {
                for x in 0..wu {
                    let (dx, dy) = (placed.at.0 + (area.x0 - margin + x as i32) * s, placed.at.1 + (area.y0 - margin + y as i32) * s);
                    px[y * wu + x] = placed.doc.rgba(dx.clamp(bounds.x0, bounds.x1 - 1), dy.clamp(bounds.y0, bounds.y1 - 1));
                }
            }
        }
        LensSource { px, w: wu, h: hu, left: margin as f32, top: margin as f32 }
    }

    /// Channel `c` at the part's pixel `(x, y)` (centres at whole numbers, past its edges too), bilinear.
    fn sample(&self, x: f32, y: f32, c: usize) -> f32 {
        let (x, y) = ((x + self.left).clamp(0.0, (self.w - 1) as f32), (y + self.top).clamp(0.0, (self.h - 1) as f32));
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (tx, ty) = (x - x0 as f32, y - y0 as f32);
        let at = |xx: usize, yy: usize| self.px[yy * self.w + xx][c];
        let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
        let bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
        top + (bottom - top) * ty
    }
}

/// The long side of the copy of a document its tone field is made from: the copies `retone` measures the whole
/// picture at.
const FIELD_SIDE: u32 = photocraft_io::raw::FIELD_SIDE as u32;

/// A document's reduced copy (its pixels, width and height) and the bounds it covers.
type ReducedCopy = Arc<(Vec<[f32; 4]>, usize, usize, PixelRect)>;

/// A field kept: the document's key, the sliders' bits, the curve's key, and the field (none when they change nothing).
type KeptField = (u64, [u32; 5], u64, Option<Arc<photocraft_io::raw::ToneField>>);

/// The documents' reduced copies and the tone fields made from them, newest last.
#[derive(Default)]
struct Fields {
    copies: Vec<(u64, ReducedCopy)>,
    fields: Vec<KeptField>,
}

/// Copies and fields kept: a few raws shown in turn, and a few settings of each.
const COPIES_KEPT: usize = 4;
const FIELDS_KEPT: usize = 16;

/// The whole of `doc`'s tone field for the raw-stage sliders `tone` with the profile `curve`, and the document's
/// bounds the field covers. Made once per document (its reduced copy, the slow part) and once per settings (the
/// field), then shared by every tile and refinement of the picture. Nothing is made while the lock is held: the
/// tiles' threads ask together, and one making a copy in parallel while the others waited on the lock could starve
/// the pool it runs on. Two threads may make the same field once; the first kept serves after.
fn tone_field(doc: &Surface, curve: &[[f32; 2]], tone: photocraft_io::raw::Tone) -> Option<(Arc<photocraft_io::raw::ToneField>, PixelRect)> {
    static FIELDS: std::sync::Mutex<Option<Fields>> = std::sync::Mutex::new(None);
    let lock = || FIELDS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let key = doc_key(doc);
    let bits = [tone.shadows, tone.highlights, tone.clarity, tone.texture, tone.dehaze].map(f32::to_bits);
    let curve_key = {
        let mut h = std::hash::DefaultHasher::new();
        for knot in curve {
            std::hash::Hash::hash(&knot.map(f32::to_bits), &mut h);
        }
        std::hash::Hasher::finish(&h)
    };
    let kept_copy = lock().get_or_insert_with(Fields::default).copies.iter().find(|(k, _)| *k == key).map(|(_, copy)| copy.clone());
    let copy = match kept_copy {
        Some(copy) => copy,
        None => {
            let bounds = doc.content_bounds();
            if bounds.is_empty() {
                return None;
            }
            let k = bounds.width().max(bounds.height()).div_ceil(FIELD_SIDE).max(1);
            let reduced = reduce(doc, bounds, k);
            let (cw, ch) = (bounds.width().div_ceil(k) as usize, bounds.height().div_ceil(k) as usize);
            let mut px = vec![[0.0f32; 4]; cw * ch];
            reduced.read_rgba_into(PixelRect::new(0, 0, cw as i32, ch as i32), &mut px);
            let copy = Arc::new((px, cw, ch, bounds));
            let mut guard = lock();
            let fields = guard.get_or_insert_with(Fields::default);
            fields.copies.push((key, copy.clone()));
            if fields.copies.len() > COPIES_KEPT {
                fields.copies.remove(0);
            }
            copy
        }
    };
    let (px, cw, ch, bounds) = &*copy;
    let kept_field = lock()
        .get_or_insert_with(Fields::default)
        .fields
        .iter()
        .find(|(k, b, c, _)| *k == key && *b == bits && *c == curve_key)
        .map(|(_, _, _, field)| field.clone());
    let field = match kept_field {
        Some(field) => field,
        None => {
            let whole = (bounds.width() as usize, bounds.height() as usize);
            let field = photocraft_io::raw::ToneField::new(px, (*cw, *ch), whole, curve, tone).map(Arc::new);
            let mut guard = lock();
            let fields = guard.get_or_insert_with(Fields::default);
            fields.fields.push((key, bits, curve_key, field.clone()));
            if fields.fields.len() > FIELDS_KEPT {
                fields.fields.remove(0);
            }
            field
        }
    };
    field.map(|field| (field, *bounds))
}

/// A document's key for its tone field: its size and a grid of its pixels (a raw's pixels never change while it is
/// shown; another raw differs in them).
fn doc_key(doc: &Surface) -> u64 {
    let size = doc.tile_bounds();
    let mut h = std::hash::DefaultHasher::new();
    std::hash::Hash::hash(&(size.x0, size.y0, size.x1, size.y1, doc.channels()), &mut h);
    for j in 0..8 {
        for i in 0..8 {
            let x = size.x0 + (i64::from(size.width()) * (2 * i + 1) / 16) as i32;
            let y = size.y0 + (i64::from(size.height()) * (2 * j + 1) / 16) as i32;
            std::hash::Hash::hash(&doc.rgba(x, y).map(f32::to_bits), &mut h);
        }
    }
    std::hash::Hasher::finish(&h)
}

/// A copy of the whole document at most 384 pixels on its long side, for finding its subject and sky.
fn small_copy(doc: &Surface, bounds: PixelRect) -> (Vec<[f32; 4]>, usize, usize) {
    let (w, h) = (bounds.width().max(1) as usize, bounds.height().max(1) as usize);
    let step = w.max(h).div_ceil(384).max(1);
    let (ow, oh) = (w.div_ceil(step), h.div_ceil(step));
    let mut out = Vec::with_capacity(ow * oh);
    for y in 0..oh {
        for x in 0..ow {
            out.push(doc.rgba(bounds.x0 + (x * step) as i32, bounds.y0 + (y * step) as i32));
        }
    }
    (out, ow, oh)
}

/// `region` of `source` averaged down `scale` times each way (a ragged last block averages what
/// it has), as a surface of the same format from (0, 0). Rows of blocks run in parallel off wasm,
/// a band of them at a time, so only a band of reduced rows waits to be written.
pub(crate) fn reduce(source: &Surface, region: PixelRect, scale: u32) -> Surface {
    let s = scale.max(1) as usize;
    let fmt = source.format();
    let n = fmt.channels();
    let (w, h) = (region.width() as usize, region.height() as usize);
    let (ow, oh) = (w.div_ceil(s), h.div_ceil(s));
    let mut out = Surface::new(fmt);
    let row = |oy: usize| {
        let y0 = region.y0 + (oy * s) as i32;
        let y1 = (y0 + s as i32).min(region.y1);
        let mut block = Vec::new();
        source.read_region_into(PixelRect::new(region.x0, y0, region.x1, y1), &mut block);
        let rows = (y1 - y0).max(0) as usize;
        let mut reduced = vec![0.0f32; ow * n];
        for (ox, px) in reduced.chunks_exact_mut(n).enumerate() {
            let (x0, x1) = (ox * s, ((ox + 1) * s).min(w));
            let count = ((x1 - x0) * rows).max(1) as f32;
            for y in 0..rows {
                for x in x0..x1 {
                    let at = (y * w + x) * n;
                    if let Some(sample) = block.get(at..at + n) {
                        for (sum, v) in px.iter_mut().zip(sample) {
                            *sum += v;
                        }
                    }
                }
            }
            for v in px.iter_mut() {
                *v /= count;
            }
        }
        reduced
    };
    const BAND: usize = 64;
    let mut oy = 0;
    while oy < oh {
        let rows = BAND.min(oh - oy);
        #[cfg(not(target_arch = "wasm32"))]
        let band: Vec<Vec<f32>> = {
            use rayon::prelude::*;
            (oy..oy + rows).into_par_iter().map(&row).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let band: Vec<Vec<f32>> = (oy..oy + rows).map(&row).collect();
        let flat: Vec<f32> = band.concat();
        out.write_region(PixelRect::new(0, oy as i32, ow as i32, (oy + rows) as i32), &flat);
        oy += rows;
    }
    out
}

/// Pixels per band [`display_image`] reads and colour-converts at once: at least `craft-cms`'s
/// parallel threshold (16K pixels), and small enough that a band's float scratch is 1 MiB.
const CROP_BAND_PIXELS: usize = 64 * 1024;

/// The visible pixels of `surface`, as the canvas shows them.
pub(crate) fn crop_image(surface: &Surface, area: PixelRect, display: &photocraft_engine::display_color::CanvasDisplay) -> ColorImage {
    display_image(area, display, |rect, out| surface.read_rgba_into(rect, out))
}

/// `area` as the canvas shows it, with `read` filling each band's float pixels. Converted in
/// bands of rows, in parallel off wasm, not one row or one whole copy at a time: a row is below
/// `craft-cms`'s parallel threshold, so a per-row conversion ran the display transform (any
/// document profile other than the monitor's, such as an Adobe RGB photo on sRGB) on one core of
/// the UI thread for every edit (#4682).
pub(crate) fn display_image(
    area: PixelRect,
    display: &photocraft_engine::display_color::CanvasDisplay,
    read: impl Fn(PixelRect, &mut [[f32; 4]]) + Sync,
) -> ColorImage {
    let (width, height) = (area.width() as usize, area.height() as usize);
    let mut pixels = vec![Color32::TRANSPARENT; width * height];
    if width == 0 {
        return ColorImage::new([width, height], pixels);
    }
    let band_rows = (CROP_BAND_PIXELS / width).max(1);
    let band = |index: usize, out: &mut [Color32]| {
        let y0 = area.y0.saturating_add((index * band_rows) as i32);
        let rect = PixelRect::new(area.x0, y0, area.x1, y0.saturating_add((out.len() / width) as i32));
        let mut buf = photocraft_compose::Buffer { rect, px: vec![[0.0; 4]; out.len()] };
        read(rect, &mut buf.px);
        let img = display.to_rgba8(&buf);
        for (o, &[r, g, b, a]) in out.iter_mut().zip(img.pixels.as_chunks::<4>().0) {
            *o = Color32::from_rgba_unmultiplied(r, g, b, a);
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        pixels.par_chunks_mut(band_rows * width).enumerate().for_each(|(i, out)| band(i, out));
    }
    #[cfg(target_arch = "wasm32")]
    for (i, out) in pixels.chunks_mut(band_rows * width).enumerate() {
        band(i, out);
    }
    ColorImage::new([width, height], pixels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_color::PixelFormat;

    fn exposure_only(exposure: f32) -> CameraRaw {
        let mut params = CameraRaw::default();
        params.exposure = exposure;
        params
    }

    /// The refinement's inputs: full resolution, so pixel scale 1.
    fn inputs() -> DevelopInputs {
        DevelopInputs { pixel_scale: 1.0, ..Default::default() }
    }

    #[test]
    fn refinement_uses_the_engine_at_source_resolution_and_respects_selection() {
        let area = PixelRect::new(10, -5, 42, 19);
        let mut source = Surface::new(PixelFormat::RGBA8);
        let mut values = vec![0.0; 32 * 24 * 4];
        for (i, p) in values.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            p.copy_from_slice(&[if i % 2 == 0 { 0.1 } else { 0.8 }, 0.3, 0.6, 1.0]);
        }
        source.write_region(area, &values);
        let mut params = CameraRaw::default();
        (params.exposure, params.texture, params.grain_amount) = (0.5, 15.0, 30.0);
        let expected = photocraft_engine::lens_cmds::camera_raw_surface(&source, area, &params, &inputs());
        assert_eq!(develop(&source, None, area, &params, &inputs(), &Coverage::None), expected);
        let mask = Surface::with_default(PixelFormat::GRAY8, &[0.0]);
        assert_eq!(develop(&source, None, area, &params, &inputs(), &Coverage::Selection(mask)), source);
    }
    #[test]
    fn a_raw_open_refines_raw_stage_sliders_from_the_whole_frame() {
        // Shadows on a raw being opened: the full-size refinement retones the whole frame (as
        // Open does) and runs the rest of the pipeline after, instead of the filter's Shadows.
        let area = PixelRect::new(0, 0, 96, 64);
        let mut source = Surface::new(PixelFormat::RGBA16);
        let mut values = vec![0.0; 96 * 64 * 4];
        for (i, p) in values.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let v = if (i % 96) < 48 { 0.12 } else { 0.7 };
            p.copy_from_slice(&[v, v * 0.9, v * 0.8, 1.0]);
        }
        source.write_region(area, &values);
        let curve = [[0.01, 0.01], [0.05, 0.12], [0.3, 0.6], [1.0, 1.0]];
        let mut params = CameraRaw::default();
        (params.shadows, params.exposure) = (80.0, 0.25);
        let refined = develop(&source, Some(&curve), area, &params, &inputs(), &Coverage::None);
        let mut px = vec![[0.0f32; 4]; 96 * 64];
        source.read_rgba_into(area, &mut px);
        let tone = photocraft_io::raw::Tone { shadows: 80.0, ..Default::default() };
        photocraft_io::raw::retone(&mut px, 96, 64, &curve, tone);
        let mut retoned = source.clone();
        let flat: Vec<f32> = px.iter().flatten().copied().collect();
        retoned.write_region(area, &flat);
        let expected = photocraft_engine::lens_cmds::camera_raw_surface(&retoned, area, &exposure_only(0.25), &inputs());
        let (a, b) = (refined.rgba(10, 30), expected.rgba(10, 30));
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 2e-4), "{a:?} vs {b:?}");
        assert!(
            refined.rgba(10, 30)[0] > source.rgba(10, 30)[0] + 0.02,
            "the shadow side is lifted: {:?} from {:?}, retoned {:?}",
            refined.rgba(10, 30),
            source.rgba(10, 30),
            retoned.rgba(10, 30)
        );
        // Without a raw curve Shadows is the filter's.
        let filter = develop(&source, None, area, &params, &inputs(), &Coverage::None);
        assert_eq!(filter, photocraft_engine::lens_cmds::camera_raw_surface(&source, area, &params, &inputs()));
    }

    #[test]
    fn stale_refinements_and_failed_old_revisions_do_not_replace_new_settings() {
        let source = Surface::with_default(PixelFormat::RGBA8, &[0.2, 0.4, 0.6, 1.0]);
        let mut preview = DetailPreview::new(source.clone(), PixelRect::new(0, 0, 16, 16), Coverage::None);
        let (tx, rx) = std::sync::mpsc::channel();
        preview.pending = Some((1, rx));
        tx.send(Ok((1, source.clone(), None))).unwrap();
        preview.poll(2);
        assert!(preview.result.is_none());
        assert!(!preview.pending());
        let (tx, rx) = std::sync::mpsc::channel();
        preview.pending = Some((1, rx));
        tx.send(Err("old failure".into())).unwrap();
        preview.poll(2);
        assert_eq!(preview.failed_revision, Some(1), "a failure must not suppress the new revision");
        let (tx, rx) = std::sync::mpsc::channel();
        preview.pending = Some((2, rx));
        tx.send(Ok((2, source, None))).unwrap();
        preview.poll(2);
        assert_eq!(preview.result.as_ref().map(|(r, _)| *r), Some(2));
        assert!(preview.error.is_none());
    }

    #[test]
    fn full_resolution_sampling_and_crops_keep_fine_detail_at_every_supported_depth() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        for depth in [SampleType::U8, SampleType::U16, SampleType::F32] {
            for mode in [ColorMode::Rgb, ColorMode::Grayscale] {
                let format = PixelFormat { mode, sample: depth, alpha: true };
                let area = PixelRect::new(-12, 8, 28, 38);
                let mut source = Surface::new(format);
                let channels = format.channels();
                let mut pixels = vec![0.0; 40 * 30 * channels];
                for (i, pixel) in pixels.chunks_exact_mut(channels).enumerate() {
                    pixel.fill(if i % 2 == 0 { 0.1 } else { 0.9 });
                    pixel[channels - 1] = 1.0;
                }
                source.write_region(area, &pixels);
                let mut params = CameraRaw::default();
                (params.exposure, params.sharpen_amount, params.grain_amount) = (0.5, 20.0, 30.0);
                let full = develop(&source, None, area, &params, &inputs(), &Coverage::None);
                let expected = photocraft_engine::lens_cmds::camera_raw_surface(&source, area, &params, &inputs());
                assert_eq!(full, expected);
                let mut preview = DetailPreview::new(source, area, Coverage::None);
                preview.result = Some((1, full));
                preview.ready = true;
                let dark = preview.sample([0.0, 0.0], 1, false, &params).unwrap();
                let light = preview.sample([1.0 / 40.0, 0.0], 1, false, &params).unwrap();
                assert!(light[0] - dark[0] > 0.5, "native alternating pixels survive: {mode:?}/{depth:?}");
                let mut doc =
                    photocraft_doc::Document::new("test", photocraft_geom::Size::new(40, 30), photocraft_doc::ColorMode::Rgb, photocraft_doc::SampleType::U8);
                doc.icc_profile = Some(craft::cms::Builtin::Srgb.profile().to_bytes());
                let display = photocraft_engine::color_cmds::ColorState::default().canvas_display(&doc).unwrap();
                assert_eq!(crop_image(&expected, PixelRect::new(-12, 8, -10, 9), &display).size, [2, 1]);
                assert!(preview.sample([f32::NAN, 0.0], 1, false, &params).is_none());
                assert!(preview.sample([0.5, 0.5], 2, false, &params).is_none());
            }
        }
    }

    #[test]
    fn refined_crop_uses_linear_document_display_encoding() {
        let area = PixelRect::new(0, 0, 1, 1);
        let mut source =
            Surface::new(photocraft_color::PixelFormat { mode: photocraft_color::ColorMode::Rgb, sample: photocraft_color::SampleType::F32, alpha: true });
        source.write_region(area, &[0.25, 0.25, 0.25, 1.0]);
        let mut doc = photocraft_doc::Document::new("test", photocraft_geom::Size::new(1, 1), photocraft_doc::ColorMode::Rgb, photocraft_doc::SampleType::F32);
        doc.icc_profile = Some(craft::cms::Builtin::LinearSrgb.profile().to_bytes());
        let mut color = photocraft_engine::color_cmds::ColorState::default();
        color.settings.monitor_profile = "srgb".into();
        let display = color.canvas_display(&doc).unwrap();
        let image = crop_image(&source, area, &display);
        assert!(image.pixels[0].r() > 130, "linear 0.25 should be shown as encoded sRGB");
    }

    #[test]
    fn a_huge_raw_refines_only_a_bounded_part_of_the_view() {
        // A 156 MP panorama: the refinement covers the visible part, never the whole frame, and
        // stays within the budget at any zoom.
        let bounds = PixelRect::new(0, 0, 18_728, 8_338);
        let pixels = |p: Place| u64::from(p.region.width()) * u64::from(p.region.height()) / (u64::from(p.scale) * u64::from(p.scale));
        // 100 %: a screenful, at full resolution, with a margin.
        let screen = PixelRect::new(9_000, 4_000, 11_560, 5_440);
        let at_100 = plan(bounds, screen, 1.0, 21).unwrap();
        assert_eq!(at_100.scale, 1);
        assert!(at_100.region.contains_rect(&screen) && at_100.region != screen, "a margin around the view: {at_100:?}");
        assert!(pixels(at_100) <= DETAIL_BUDGET);
        // Zoomed out to the whole frame: reduced, within the budget, finer than the proxy.
        let whole = plan(bounds, bounds, 0.14, 21).unwrap();
        assert!(whole.scale > 1 && whole.scale < 21 && whole.region.contains_rect(&bounds), "{whole:?}");
        assert!(pixels(whole) <= DETAIL_BUDGET);
        // Nothing finer than the proxy to gain, or nothing visible: no refinement.
        assert!(plan(bounds, bounds, 0.01, 21).is_none());
        assert!(plan(bounds, PixelRect::new(-50, -50, -10, -10), 1.0, 21).is_none());
    }

    #[test]
    fn a_newer_request_replaces_the_running_one_and_its_result_is_shown() {
        let source = Surface::with_default(PixelFormat::RGBA8, &[0.2, 0.4, 0.6, 1.0]);
        let mut preview = DetailPreview::new(source.clone(), PixelRect::new(0, 0, 64, 64), Coverage::None);
        let ctx = Context::default();
        preview.request(&ctx, 1, &exposure_only(1.0), &inputs(), RasterRect::new(0, 0, 16, 16), 1.0);
        let first = preview.pending_cancel.clone().unwrap();
        preview.request(&ctx, 1, &exposure_only(2.0), &inputs(), RasterRect::new(0, 0, 16, 16), 1.0);
        assert!(first.load(Ordering::Relaxed), "the slider moved: the older refinement is cancelled");
        for _ in 0..500 {
            preview.poll_latest();
            if preview.ready {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(preview.ready, "the latest refinement is taken without a test hook");
        // The same settings and a view inside the refined part start nothing new.
        let generation = preview.generation;
        preview.request(&ctx, 1, &exposure_only(2.0), &inputs(), RasterRect::new(2, 2, 10, 10), 1.0);
        assert!(!preview.pending() && preview.generation == generation);
    }

    /// A raw shown again (a new preview of the same pixels and settings) shows the refinement made
    /// before at once, developing nothing; other settings still develop.
    #[test]
    fn a_raw_shown_again_takes_its_refinement_from_the_ones_made() {
        let source = Surface::with_default(PixelFormat::RGBA8, &[0.3, 0.5, 0.7, 1.0]);
        let ctx = Context::default();
        let view = RasterRect::new(0, 0, 16, 16);
        let mut first = DetailPreview::new(source.clone(), PixelRect::new(0, 0, 64, 64), Coverage::None);
        first.request(&ctx, 1, &exposure_only(0.7), &inputs(), view, 1.0);
        for _ in 0..500 {
            first.poll_latest();
            if first.ready {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(first.ready);
        let mut again = DetailPreview::new(source.clone(), PixelRect::new(0, 0, 64, 64), Coverage::None);
        again.request(&ctx, 1, &exposure_only(0.7), &inputs(), view, 1.0);
        assert!(again.ready && !again.pending(), "shown at once from the refinement made before");
        again.request(&ctx, 1, &exposure_only(1.4), &inputs(), view, 1.0);
        assert!(again.pending(), "other settings develop");
    }

    #[test]
    fn a_reduced_refinement_averages_its_blocks_and_reads_back_in_place() {
        let area = PixelRect::new(0, 0, 8, 4);
        let mut source = Surface::new(PixelFormat::RGBA8);
        // Left half dark, right half light.
        let values: Vec<f32> = (0..32).flat_map(|i| if i % 8 < 4 { [0.0, 0.0, 0.0, 1.0] } else { [1.0, 1.0, 1.0, 1.0] }).collect();
        source.write_region(area, &values);
        let reduced = reduce(&source, area, 2);
        assert!(reduced.rgba(0, 0)[0] < 0.1 && reduced.rgba(3, 1)[0] > 0.9, "blocks keep their side");
        let mut doc = photocraft_doc::Document::new("test", photocraft_geom::Size::new(8, 4), photocraft_doc::ColorMode::Rgb, photocraft_doc::SampleType::U8);
        doc.icc_profile = Some(craft::cms::Builtin::Srgb.profile().to_bytes());
        let display = photocraft_engine::color_cmds::ColorState::default().canvas_display(&doc).unwrap();
        let mut preview = DetailPreview::new(source, area, Coverage::None);
        preview.result = Some((0, reduced));
        preview.result_place = Place { region: area, scale: 2 };
        preview.ready = true;
        let mut out = ColorImage::new([4, 2], vec![Color32::RED; 8]);
        assert!(preview.read(RasterRect::new(0, 0, 8, 4), 2, &display, &mut out));
        assert!(out.pixels[0].r() < 30 && out.pixels[3].r() > 220, "document pixels land on their own block");
    }

    #[test]
    fn read_converts_only_the_asked_part_and_clipping_follows_the_refined_area() {
        let area = PixelRect::new(4, 2, 8, 4);
        let mut source = Surface::new(PixelFormat::RGBA8);
        let values: Vec<f32> = (0..8).flat_map(|i| if i % 4 == 0 { [1.0, 1.0, 1.0, 1.0] } else { [0.5, 0.5, 0.5, 1.0] }).collect();
        source.write_region(area, &values);
        let mut doc = photocraft_doc::Document::new("test", photocraft_geom::Size::new(16, 8), photocraft_doc::ColorMode::Rgb, photocraft_doc::SampleType::U8);
        doc.icc_profile = Some(craft::cms::Builtin::Srgb.profile().to_bytes());
        let display = photocraft_engine::color_cmds::ColorState::default().canvas_display(&doc).unwrap();
        let mut preview = DetailPreview::new(source.clone(), area, Coverage::None);
        let mut out = ColorImage::new([4, 2], vec![Color32::RED; 8]);
        assert!(!preview.read(RasterRect::new(2, 2, 6, 4), 1, &display, &mut out), "nothing refined yet: the caller reads the proxy");
        assert!(preview.clipping().is_none());
        preview.result = Some((3, source));
        preview.ready = true;
        // Columns 2 and 3 lie left of the area and stay transparent; column 4 is the first refined one.
        assert!(preview.read(RasterRect::new(2, 2, 6, 4), 1, &display, &mut out));
        assert_eq!(out.pixels[0], Color32::TRANSPARENT);
        assert_eq!(out.pixels[1], Color32::TRANSPARENT);
        assert_eq!(out.pixels[2], Color32::WHITE);
        assert_ne!(out.pixels[3], Color32::WHITE);
        let (mask, revision) = preview.clipping().unwrap();
        assert_eq!((revision, mask.size), (3, [4, 2]));
        assert_eq!(mask.at(0, 0).highlights, craft::imaging::scopes::ChannelMask::RGB);
        assert!(mask.at(1, 0).highlights.is_empty());
    }

    #[test]
    fn a_tile_only_partly_refined_shows_the_refined_part_over_the_proxy() {
        let area = PixelRect::new(0, 0, 8, 2);
        let mut source = Surface::new(PixelFormat::RGBA8);
        source.write_region(area, &[1.0f32; 64]);
        let mut doc = photocraft_doc::Document::new("test", photocraft_geom::Size::new(8, 2), photocraft_doc::ColorMode::Rgb, photocraft_doc::SampleType::U8);
        doc.icc_profile = Some(craft::cms::Builtin::Srgb.profile().to_bytes());
        let display = photocraft_engine::color_cmds::ColorState::default().canvas_display(&doc).unwrap();
        let mut preview = DetailPreview::new(source.clone(), area, Coverage::None);
        preview.result = Some((1, source));
        preview.ready = true;
        // Refined: columns 2..6 only; the tile asked for is the whole row pair.
        preview.result_place = Place { region: PixelRect::new(2, 0, 6, 2), scale: 1 };
        let mut out = ColorImage::new([8, 2], vec![Color32::RED; 16]);
        assert!(!preview.read(RasterRect::new(0, 0, 8, 2), 1, &display, &mut out), "not all of it is refined");
        // The proxy (red here) stays outside the refined part, which shows over it.
        assert!(preview.overlay(RasterRect::new(0, 0, 8, 2), 1, &display, &mut out));
        assert_eq!(out.pixels[1], Color32::RED);
        assert_eq!(out.pixels[2], Color32::WHITE);
        assert_eq!(out.pixels[5], Color32::WHITE);
        assert_eq!(out.pixels[6], Color32::RED);
        let mut away = ColorImage::new([2, 2], vec![Color32::RED; 4]);
        assert!(!preview.overlay(RasterRect::new(6, 0, 8, 2), 1, &display, &mut away), "nothing refined there");
    }

    #[test]
    fn banded_crop_matches_one_conversion_of_the_whole_area() {
        // Several bands, a ragged last one and an area off the image origin, through a real
        // transform (an Adobe RGB document on an sRGB monitor) and without one.
        let area = PixelRect::new(-3, 5, 1021, 5 + 2 * (CROP_BAND_PIXELS / 1024) as i32 + 7);
        let mut source = Surface::new(PixelFormat { mode: photocraft_color::ColorMode::Rgb, sample: photocraft_color::SampleType::U8, alpha: true });
        let n = (area.width() * area.height()) as usize;
        let px: Vec<f32> = (0..n).flat_map(|i| [(i % 251) as f32 / 255.0, (i % 241) as f32 / 255.0, (i % 239) as f32 / 255.0, (i % 7) as f32 / 6.0]).collect();
        source.write_region(area, &px);
        for profile in [craft::cms::Builtin::AdobeRgbCompat, craft::cms::Builtin::Srgb] {
            let mut doc =
                photocraft_doc::Document::new("test", photocraft_geom::Size::new(1024, 1024), photocraft_doc::ColorMode::Rgb, photocraft_doc::SampleType::U8);
            doc.icc_profile = Some(profile.profile().to_bytes());
            let mut color = photocraft_engine::color_cmds::ColorState::default();
            color.settings.monitor_profile = "srgb".into();
            let display = color.canvas_display(&doc).unwrap();
            assert_eq!(display.transform.is_some(), profile == craft::cms::Builtin::AdobeRgbCompat);
            let mut whole = photocraft_compose::Buffer { rect: area, px: vec![[0.0; 4]; n] };
            source.read_rgba_into(area, &mut whole.px);
            let expected = display.to_rgba8(&whole);
            let image = crop_image(&source, area, &display);
            assert_eq!(image.size, [area.width() as usize, area.height() as usize]);
            let expected: Vec<Color32> = expected.pixels.as_chunks::<4>().0.iter().map(|&[r, g, b, a]| Color32::from_rgba_unmultiplied(r, g, b, a)).collect();
            assert_eq!(image.pixels, expected, "{profile:?}");
        }
        assert_eq!(
            crop_image(
                &source,
                PixelRect::new(0, 0, 0, 4),
                &photocraft_engine::color_cmds::ColorState::default()
                    .canvas_display(&photocraft_doc::Document::new(
                        "t",
                        photocraft_geom::Size::new(1, 1),
                        photocraft_doc::ColorMode::Rgb,
                        photocraft_doc::SampleType::U8
                    ))
                    .unwrap()
            )
            .size,
            [0, 4]
        );
    }
}
