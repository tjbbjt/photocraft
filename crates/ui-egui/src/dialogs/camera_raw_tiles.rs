//! RAW Develop's preview as tiles at several sizes, as the main canvas keeps a document: a
//! pyramid of developed tiles, a level per power-of-two reduction finer than the proxy, each tile
//! developed once on background threads for the current settings and kept in a raster surface
//! (whose tiles spill to the scratch disk under the memory budget, as a document's do). The view
//! reads the level nearest its zoom: tiles it has show at once, the rest show the proxy and are
//! developed, those the view asks for last first, so a pan, a zoom or going back to a raw shown
//! before (its pyramid is kept, [`KEPT`]) sharpens tile by tile instead of developing the whole
//! view again. New settings start a new pyramid; the proxy follows a slider meanwhile.
//!
//! A tile is developed with a margin of [`HALO`] texels of the picture around it, cut off after, so
//! the neighbourhood filters (Clarity, Texture, sharpening) see across its edges.
//!
//! A raw's tiles last in memory until the raw is opened into PhotoCraft ([`forget_raw`]), its
//! cache files past that; until then the pyramids of every open raw shown are kept (their
//! levels spill to the scratch disk, so the scratch disk's settings bound them, not a count), and
//! a closed document's goes from memory only. The smaller levels (a quarter of the raw's size and
//! less, [`SAVED_FROM`]) are also saved to the preview cache beside the scratch folder, a folder
//! per raw file, under the file and the settings (what its XMP sidecar holds): opening the same
//! raws again with the same settings, in this session or a later one, shows them from the cache.
//! The cache is the shared one LightCraft's previews use (`craft::preview_cache`): a memory LRU in
//! front of JPEG files, written on a background thread. The view looks only in memory; the
//! workers look on disk before they develop a tile, so the screen never waits for the disk. Past
//! [`cache_cap`] (a safety net: the disk filled before) the files written longest ago go.
use super::camera_raw_detail_ui::{Coverage, crop_image, develop, develop_at, reduce};
use craft::imaging::raw::RawDevelopSettings as CameraRaw;
use craft::preview_cache::{Hash128, Hasher128, PreviewCache, Rgba8};
use craft::ui::canvas::PixelRect as RasterRect;
use egui::{ColorImage, Context, ViewportId};
use photocraft_algo::camera_raw::DevelopInputs;
use photocraft_geom::Rect as PixelRect;
use photocraft_raster::Surface;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// A tile's side, in texels of its level.
pub(crate) const TILE: i32 = 256;
/// Texels of picture developed around a tile and cut off after.
const HALO: i32 = 32;
/// Levels saved to the preview cache: this reduction and coarser.
const SAVED_FROM: u32 = 4;
/// The memory each raw's preview cache keeps of its tiles (they are in the pyramid's levels too).
const CACHE_MEMORY: usize = 16 << 20;
/// Tiles a level keeps converted for the screen (a quarter MiB each): a tile landing reads the
/// view again, and converting every tile of it each time was most of the work.
const SHOWN_MAX: usize = 512;

/// A level's tile: the level (its reduction, a power of two) and the tile's column and row.
type TileAt = (u32, i32, i32);

/// Where [`Pyramid::paint`] draws: `out` holds `region` at one texel per `factor` document pixels,
/// shown through `display`.
struct Out<'a> {
    region: RasterRect,
    factor: u32,
    display: &'a photocraft_engine::display_color::CanvasDisplay,
    out: &'a mut ColorImage,
}

/// One raw's pyramid.
pub(crate) struct Pyramid {
    /// The document's pixels the develops read, and the previewed area.
    source: Surface,
    area: PixelRect,
    coverage: Coverage,
    /// The raw file it previews (path, length, modified): names its tiles in the preview cache.
    file: Option<String>,
    /// The raw file's preview cache.
    cache: Option<Arc<PreviewCache>>,
    state: Mutex<State>,
    /// Bumped as tiles land: part of the after picture's revision.
    landed: AtomicU64,
}

struct State {
    /// The settings the tiles are of (and whether the raw's tone curve was in them), and a number
    /// for them: a tile of other settings is not kept.
    settings: Option<(CameraRaw, bool)>,
    epoch: u64,
    curve: Option<Arc<Vec<[f32; 2]>>>,
    inputs: DevelopInputs,
    levels: HashMap<u32, Level>,
    /// Tiles to develop, the last asked for last (developed first).
    wanted: Vec<TileAt>,
    workers: usize,
    wake: Option<(Context, ViewportId)>,
    /// What changed lately: the revision each change made, and the document pixels it changed.
    log: std::collections::VecDeque<(u64, PixelRect)>,
    /// Tiles developed (not taken from the cache) since the pyramid was made.
    developed: u64,
    /// Until when no tile is developed: settings changed by an edit, and more edits may follow
    /// (a slider being dragged). The proxy follows the edits meanwhile; tiles of every passing
    /// value were work thrown away, and they kept the cores from the proxy.
    quiet_until: Option<std::time::Instant>,
}

/// How long the settings stay the same before tiles of them are developed.
pub(crate) const SETTLE: std::time::Duration = std::time::Duration::from_millis(350);

/// Changes [`State::log`] remembers.
const LOG_MAX: usize = 1024;

/// One level: its developed texels, at one per `level` document pixels from the area's corner,
/// and which tiles are done.
struct Level {
    pixels: Surface,
    done: std::collections::HashSet<(i32, i32)>,
    /// Done tiles converted for the screen, whole.
    shown: HashMap<(i32, i32), Arc<ColorImage>>,
}

/// The pyramids kept, by the document they preview.
static PYRAMIDS: Mutex<Vec<(photocraft_doc::DocId, Arc<Pyramid>)>> = Mutex::new(Vec::new());

impl Pyramid {
    /// The pyramid of document `doc`'s `source` over `area`, of the raw file at `path` if there is
    /// one: the one kept for it when it previews the same pixels over the same area, else a new
    /// one, kept from now on. Pyramids of documents no longer `open` are dropped, and the others
    /// let go of their screen copies.
    pub(crate) fn of(
        doc: photocraft_doc::DocId,
        source: Surface,
        area: PixelRect,
        coverage: Coverage,
        path: Option<&str>,
        open: &[photocraft_doc::DocId],
    ) -> Arc<Self> {
        let mut kept = PYRAMIDS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        kept.retain(|(d, _)| open.contains(d));
        for (_, p) in kept.iter() {
            for level in p.state().levels.values_mut() {
                level.shown.clear();
            }
        }
        if let Some(at) =
            kept.iter().position(|(d, p)| *d == doc && p.area == area && p.source.generation() == source.generation() && same_coverage(&p.coverage, &coverage))
        {
            let pyramid = kept.remove(at).1;
            kept.push((doc, pyramid.clone()));
            return pyramid;
        }
        let mut pyramid = Self::new(source, area, coverage);
        pyramid.file = path.and_then(file_name_key);
        pyramid.cache = path.filter(|_| pyramid.file.is_some()).and_then(cache_of);
        let pyramid = Arc::new(pyramid);
        kept.push((doc, pyramid.clone()));
        trim_cache();
        pyramid
    }

    pub(crate) fn new(source: Surface, area: PixelRect, coverage: Coverage) -> Self {
        Self {
            source,
            area,
            coverage,
            file: None,
            cache: None,
            state: Mutex::new(State {
                settings: None,
                epoch: 0,
                curve: None,
                inputs: DevelopInputs::default(),
                levels: HashMap::new(),
                wanted: Vec::new(),
                workers: 0,
                wake: None,
                log: std::collections::VecDeque::new(),
                developed: 0,
                quiet_until: None,
            }),
            landed: AtomicU64::new(0),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Develops tiles for `params` (with `curve`, the raw's tone curve, and `inputs`) from now on,
    /// waking `ctx`'s window as they land. Other settings than the tiles' drop them all.
    pub(crate) fn set_settings(&self, ctx: &Context, params: &CameraRaw, curve: Option<Arc<Vec<[f32; 2]>>>, inputs: &DevelopInputs) {
        let mut state = self.state();
        state.wake = Some((ctx.clone(), ctx.viewport_id()));
        let key = (params.clone(), curve.is_some());
        if state.settings.as_ref() == Some(&key) {
            return;
        }
        // The first settings (a raw shown) develop at once; a change waits until the edits pause.
        state.quiet_until = state.settings.is_some().then(|| std::time::Instant::now() + SETTLE);
        state.settings = Some(key);
        state.epoch = state.epoch.wrapping_add(1);
        state.curve = curve;
        state.inputs = *inputs;
        state.levels.clear();
        state.wanted.clear();
        let now = self.landed.fetch_add(1, Ordering::Relaxed) + 1;
        let area = self.area;
        state.note(now, area);
    }

    /// The document pixels changed since the revision `then` matches, as one rectangle: empty when
    /// nothing changed, `None` when it is older than what is remembered.
    pub(crate) fn damage_since(&self, then: impl Fn(u64) -> bool) -> Option<PixelRect> {
        let state = self.state();
        let now = self.landed.load(Ordering::Relaxed);
        if then(now) {
            return Some(PixelRect::new(0, 0, 0, 0));
        }
        let mut changed: Option<PixelRect> = None;
        for &(at, rect) in state.log.iter().rev() {
            changed = Some(changed.map_or(rect, |c| c.union(&rect)));
            if then(at.wrapping_sub(1)) {
                return changed;
            }
        }
        None
    }

    /// A number that changes as tiles land or the settings change.
    pub(crate) fn revision(&self) -> u64 {
        self.landed.load(Ordering::Relaxed)
    }

    /// Draws over `out` (the proxy's pixels of `region`, one texel per `factor` document pixels)
    /// the developed tiles of the level nearest `factor` that are done, and asks for those that are
    /// not. Where a tile isn't done, a done tile of a coarser level stands in for it (sharper than
    /// the proxy). The ring of tiles around the view is asked for after the view's, so a pan finds
    /// them done, and the level four times coarser after those, for the next pan or zoom out.
    /// Nothing for a factor at or past `coarsest` (the proxy is as fine).
    /// Developing waits while the edits are settling, and while `may_start` is false (the view's
    /// refinement is still being developed: the tiles would take its cores for the same pixels).
    pub(crate) fn paint(
        self: &Arc<Self>,
        region: RasterRect,
        factor: u32,
        coarsest: u32,
        display: &photocraft_engine::display_color::CanvasDisplay,
        out: &mut ColorImage,
        may_start: bool,
    ) {
        let level = 1u32 << (31 - factor.max(1).leading_zeros());
        if level >= coarsest.max(1) {
            return;
        }
        let want = PixelRect::new(region.x0, region.y0, region.x1, region.y1).intersect(&self.area);
        if want.is_empty() {
            return;
        }
        let mut state = self.state();
        if state.settings.is_none() {
            return;
        }
        let (c0, r0, c1, r1) = self.tiles_over(want, level);
        let mut to = Out { region, factor, display, out };
        let mut missing = Vec::new();
        for row in r0..=r1 {
            for col in c0..=c1 {
                let tile = (level, col, row);
                if self.done_or_cached(tile, &mut state) {
                    self.draw(tile, &mut state, want, &mut to);
                    continue;
                }
                missing.push(tile);
                // A coarser level's tile over it, while it develops.
                let mut coarser = level * 2;
                while coarser < coarsest {
                    let span = TILE * coarser as i32;
                    let (cx, cy) = self.corner_of(tile);
                    let over = (coarser, (cx - self.area.x0).div_euclid(span), (cy - self.area.y0).div_euclid(span));
                    if self.done_or_cached(over, &mut state) {
                        self.draw(over, &mut state, want.intersect(&self.tile_rect(tile)), &mut to);
                        break;
                    }
                    coarser *= 2;
                }
            }
        }
        // Asked for: the view's tiles last (developed first), the ring around it before them, and
        // the coarser level first of all.
        let mut asked: Vec<TileAt> = Vec::new();
        if level * 4 < coarsest {
            let (a0, b0, a1, b1) = self.tiles_over(want, level * 4);
            asked.extend((b0..=b1).flat_map(|r| (a0..=a1).map(move |c| (level * 4, c, r))));
        }
        let (n_cols, n_rows) = self.tile_count(level);
        for row in (r0 - 1).max(0)..=(r1 + 1).min(n_rows - 1) {
            for col in (c0 - 1).max(0)..=(c1 + 1).min(n_cols - 1) {
                if row < r0 || row > r1 || col < c0 || col > c1 {
                    asked.push((level, col, row));
                }
            }
        }
        asked.extend(missing);
        let mut any = false;
        for tile in asked {
            if state.levels.get(&tile.0).is_some_and(|l| l.done.contains(&(tile.1, tile.2))) {
                continue;
            }
            if let Some(at) = state.wanted.iter().position(|t| *t == tile) {
                state.wanted.remove(at);
            }
            state.wanted.push(tile);
            any = true;
        }
        if any || !state.wanted.is_empty() {
            match state.quiet_until.and_then(|t| t.checked_duration_since(std::time::Instant::now())) {
                // Looked at again once the edits have paused.
                Some(left) => {
                    if let Some((ctx, viewport)) = &state.wake {
                        ctx.request_repaint_after_for(left, *viewport);
                    }
                }
                None if may_start => {
                    state.quiet_until = None;
                    self.start(&mut state);
                }
                None => {}
            }
        }
    }

    /// The columns and rows of `level`'s tiles over `rect` (first and last, inclusive).
    fn tiles_over(&self, rect: PixelRect, level: u32) -> (i32, i32, i32, i32) {
        let span = TILE * level as i32;
        let (ax, ay) = (self.area.x0, self.area.y0);
        ((rect.x0 - ax).div_euclid(span), (rect.y0 - ay).div_euclid(span), (rect.x1 - 1 - ax).div_euclid(span), (rect.y1 - 1 - ay).div_euclid(span))
    }

    /// How many tiles `level` has across and down.
    fn tile_count(&self, level: u32) -> (i32, i32) {
        let span = TILE * level as i32;
        ((self.area.width() as i32 + span - 1) / span, (self.area.height() as i32 + span - 1) / span)
    }

    /// The document pixels `tile` covers.
    fn tile_rect(&self, (level, col, row): TileAt) -> PixelRect {
        let span = TILE * level as i32;
        let (ax, ay) = (self.area.x0, self.area.y0);
        PixelRect::new(ax + col * span, ay + row * span, ax + (col + 1) * span, ay + (row + 1) * span).intersect(&self.area)
    }

    fn corner_of(&self, tile: TileAt) -> (i32, i32) {
        let r = self.tile_rect(tile);
        (r.x0, r.y0)
    }

    /// Whether `tile` is done, taking it from the preview cache's memory if it holds it there (the
    /// workers look on disk: the view doesn't wait for it).
    fn done_or_cached(&self, tile: TileAt, state: &mut State) -> bool {
        let (level, col, row) = tile;
        if state.levels.get(&level).is_some_and(|l| l.done.contains(&(col, row))) {
            return true;
        }
        let Some((texels, data)) = self.cached(tile, state) else { return false };
        let lv = state.levels.entry(level).or_insert_with(|| Level::new(self.source.format()));
        lv.pixels.write_region(texels, &data);
        lv.done.insert((col, row));
        true
    }

    /// Draws the part of done `tile` within `within` into `to`, converting the tile for the screen
    /// once.
    fn draw(&self, tile: TileAt, state: &mut State, within: PixelRect, to: &mut Out<'_>) {
        let (level, col, row) = tile;
        let (ax, ay) = (self.area.x0, self.area.y0);
        let tile_doc = self.tile_rect(tile);
        let s = level as i32;
        let texels = PixelRect::new((tile_doc.x0 - ax) / s, (tile_doc.y0 - ay) / s, (tile_doc.x1 - ax + s - 1) / s, (tile_doc.y1 - ay + s - 1) / s);
        let Some(lv) = state.levels.get_mut(&level) else { return };
        let img = match lv.shown.get(&(col, row)) {
            Some(img) => img.clone(),
            None => {
                let img = Arc::new(crop_image(&lv.pixels, texels, to.display));
                if lv.shown.len() >= SHOWN_MAX
                    && let Some(old) = lv.shown.keys().next().copied()
                {
                    lv.shown.remove(&old);
                }
                lv.shown.insert((col, row), img.clone());
                img
            }
        };
        write_texels(to.out, to.region, to.factor, tile_doc.intersect(&within), &img, texels, (ax, ay, level));
    }

    /// Starts background workers while there are tiles to develop, up to half the cores.
    fn start(self: &Arc<Self>, state: &mut State) {
        let most = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).max(1));
        while state.workers < most.min(state.wanted.len()) {
            state.workers += 1;
            let me = self.clone();
            if std::thread::Builder::new().name("raw-tiles".into()).spawn(move || me.work()).is_err() {
                state.workers -= 1;
                break;
            }
        }
    }

    fn work(&self) {
        loop {
            let (tile, epoch, params, curve, inputs, cached) = {
                let mut state = self.state();
                // Edits are coming: the workers stop, and start again once they pause.
                if state.quiet_until.is_some_and(|t| std::time::Instant::now() < t) {
                    state.workers -= 1;
                    return;
                }
                let (Some(tile), Some((params, _))) = (state.wanted.pop(), state.settings.clone()) else {
                    state.workers -= 1;
                    return;
                };
                if state.levels.get(&tile.0).is_some_and(|l| l.done.contains(&(tile.1, tile.2))) {
                    continue;
                }
                (tile, state.epoch, params, state.curve.clone(), state.inputs, self.cache_key(tile, &state))
            };
            let started = std::time::Instant::now();
            let Some((texels, data, from_cache)) = self.tile_pixels(tile, cached, &params, curve.as_deref().map(Vec::as_slice), &inputs) else { continue };
            let mut state = self.state();
            if state.epoch != epoch {
                continue;
            }
            if !from_cache {
                state.developed += 1;
            }
            let level = state.levels.entry(tile.0).or_insert_with(|| Level::new(self.source.format()));
            level.pixels.write_region(texels, &data);
            level.done.insert((tile.1, tile.2));
            let wake = state.wake.clone();
            let key = if from_cache { None } else { self.cache_key(tile, &state) };
            let now = self.landed.fetch_add(1, Ordering::Relaxed) + 1;
            let rect = self.tile_rect(tile);
            state.note(now, rect);
            drop(state);
            if let (Some(key), Some(cache)) = (key, &self.cache) {
                cache.put_deferred(key, Arc::new(to_rgba8(texels, &data, self.float())));
            }
            log::debug!("RAW Develop: tile {tile:?} {} in {} ms", if from_cache { "from the cache" } else { "developed" }, started.elapsed().as_millis());
            if let Some((ctx, viewport)) = wake {
                ctx.request_repaint_of(viewport);
                ctx.request_repaint();
            }
        }
    }

    /// `tile`'s texels and samples: from the preview cache under `key` (read here, without the
    /// lock, so the view goes on meanwhile), else developed. Whether they came from the cache.
    fn tile_pixels(
        &self,
        tile: TileAt,
        key: Option<Hash128>,
        params: &CameraRaw,
        curve: Option<&[[f32; 2]]>,
        inputs: &DevelopInputs,
    ) -> Option<(PixelRect, Vec<f32>, bool)> {
        if let Some((texels, data)) = key.and_then(|key| self.read_cached(tile, key, true)) {
            return Some((texels, data, true));
        }
        let developed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.develop_tile(tile, params, curve, inputs)));
        let (texels, data) = developed.ok().flatten()?;
        Some((texels, data, false))
    }

    /// Develops `tile` with its margin and cuts the margin off: the tile's texels (level
    /// coordinates) and their samples in the source's format.
    fn develop_tile(&self, (level, col, row): TileAt, params: &CameraRaw, curve: Option<&[[f32; 2]]>, inputs: &DevelopInputs) -> Option<(PixelRect, Vec<f32>)> {
        let s = level as i32;
        let (ax, ay) = (self.area.x0, self.area.y0);
        let span = TILE * s;
        let tile_doc = PixelRect::new(ax + col * span, ay + row * span, ax + (col + 1) * span, ay + (row + 1) * span).intersect(&self.area);
        if tile_doc.is_empty() {
            return None;
        }
        let halo = HALO * s;
        let with = PixelRect::new(tile_doc.x0 - halo, tile_doc.y0 - halo, tile_doc.x1 + halo, tile_doc.y1 + halo).intersect(&self.area);
        // The tile in level texels, and where it lies in the developed surface.
        let texels = PixelRect::new((tile_doc.x0 - ax) / s, (tile_doc.y0 - ay) / s, (tile_doc.x1 - ax + s - 1) / s, (tile_doc.y1 - ay + s - 1) / s);
        let mut data = Vec::new();
        // Radii in pixels follow the level: a texel stands for `level` document pixels.
        let scaled = DevelopInputs { pixel_scale: 1.0 / level as f32, ..*inputs };
        if level == 1 {
            let out = develop(&self.source, curve, with, params, &scaled, &self.coverage);
            out.read_region_into(tile_doc, &mut data);
        } else {
            // Reduced from the margin's corner: texel (i, j) of `reduced` is document pixel
            // `with`'s corner + (i, j) × s.
            let reduced = reduce(&self.source, with, level);
            let size = PixelRect::new(0, 0, (with.width() as i32 + s - 1) / s, (with.height() as i32 + s - 1) / s);
            let at = super::camera_raw_detail_ui::Placed { at: (with.x0, with.y0, s), doc: &self.source };
            let out = develop_at(&reduced, curve, size, params, &scaled, &self.coverage, at);
            let at = PixelRect::new((tile_doc.x0 - with.x0) / s, (tile_doc.y0 - with.y0) / s, 0, 0);
            let inner = PixelRect::new(at.x0, at.y0, at.x0 + texels.width() as i32, at.y0 + texels.height() as i32);
            out.read_region_into(inner, &mut data);
        }
        Some((texels, data))
    }
}

impl State {
    fn note(&mut self, at: u64, rect: PixelRect) {
        self.log.push_back((at, rect));
        if self.log.len() > LOG_MAX {
            self.log.pop_front();
        }
    }
}

impl Level {
    fn new(format: photocraft_color::PixelFormat) -> Self {
        Self { pixels: Surface::new(format), done: Default::default(), shown: HashMap::new() }
    }
}

impl Pyramid {
    /// The preview cache's key for `tile` under the current settings: none for a level finer than
    /// [`SAVED_FROM`], a raw not from a file, a coverage (a selection or mask is not named), or a
    /// (A float document's tiles are kept too, gamma-encoded: [`to_rgba8`].)
    fn cache_key(&self, (level, col, row): TileAt, state: &State) -> Option<Hash128> {
        let file = self.file.as_ref()?;
        self.cache.as_ref()?;
        let (settings, curve) = state.settings.as_ref()?;
        if level < SAVED_FROM || !matches!(self.coverage, Coverage::None) {
            return None;
        }
        let settings = serde_json::to_string(settings).ok()?;
        let a = self.area;
        let what = format!(
            "{file}|{settings}|{curve}|{:?}|{}|{},{},{},{}|{level}|{col}|{row}",
            self.source.format(),
            state.inputs.encoding_gamma,
            a.x0,
            a.y0,
            a.x1,
            a.y1
        );
        Some(Hasher128::new().str(&what).finish())
    }

    /// Whether the source is a float document (a merged HDR or panorama DNG): its samples are
    /// linear light.
    fn float(&self) -> bool {
        self.source.format().sample == photocraft_color::SampleType::F32
    }

    /// `tile` from the preview cache's memory, when it holds it for the current settings.
    fn cached(&self, tile: TileAt, state: &State) -> Option<(PixelRect, Vec<f32>)> {
        self.read_cached(tile, self.cache_key(tile, state)?, false)
    }

    /// `tile`, kept under `key`, from the preview cache: its texels (level coordinates) and samples
    /// in the source's format. In memory only, or `from_disk` too.
    fn read_cached(&self, tile: TileAt, key: Hash128, from_disk: bool) -> Option<(PixelRect, Vec<f32>)> {
        let cache = self.cache.as_ref()?;
        let img = if from_disk { cache.get(key)? } else { cache.get_memory(key)? };
        let (level, _, _) = tile;
        let s = level as i32;
        let (ax, ay) = (self.area.x0, self.area.y0);
        let doc = self.tile_rect(tile);
        let texels = PixelRect::new((doc.x0 - ax) / s, (doc.y0 - ay) / s, (doc.x1 - ax + s - 1) / s, (doc.y1 - ay + s - 1) / s);
        from_rgba8(&img, texels, self.source.format().channels(), self.float())
    }
}

/// The gamma a float document's linear samples are kept at in the cache's 8 bits: kept straight,
/// its dark skies came back in bands.
const FLOAT_GAMMA: f32 = 2.2;

/// A tile's samples (`texels`, 1 to 4 channels a texel, 0 to 1) as the cache keeps them: RGBA,
/// 8 bits, opaque; a float document's (`float`, linear light) gamma-encoded.
fn to_rgba8(texels: PixelRect, data: &[f32], float: bool) -> Rgba8 {
    let (w, h) = (texels.width() as usize, texels.height() as usize);
    let channels = (data.len() / (w * h).max(1)).clamp(1, 4);
    let byte = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        ((if float { v.powf(1.0 / FLOAT_GAMMA) } else { v }) * 255.0).round() as u8
    };
    let pixels = data
        .chunks_exact(channels)
        .map(|p| match p {
            [g] | [g, _] => [byte(*g), byte(*g), byte(*g), 255],
            [r, g, b, ..] => [byte(*r), byte(*g), byte(*b), 255],
            _ => [0, 0, 0, 255],
        })
        .collect();
    Rgba8 { width: w, height: h, data: pixels }
}

/// The samples of a cached tile of `texels` with `channels` a texel (a float document's decoded
/// from its gamma): none when the picture is not that size.
fn from_rgba8(img: &Rgba8, texels: PixelRect, channels: usize, float: bool) -> Option<(PixelRect, Vec<f32>)> {
    if img.width != texels.width() as usize || img.height != texels.height() as usize || !(1..=4).contains(&channels) {
        return None;
    }
    let value = |b: u8| {
        let v = f32::from(b) / 255.0;
        if float { v.powf(FLOAT_GAMMA) } else { v }
    };
    let mut data = Vec::with_capacity(img.data.len() * channels);
    for p in &img.data {
        match channels {
            1 => data.push(value(p[0])),
            2 => data.extend([value(p[0]), 1.0]),
            3 => data.extend([value(p[0]), value(p[1]), value(p[2])]),
            _ => data.extend([value(p[0]), value(p[1]), value(p[2]), 1.0]),
        }
    }
    Some((texels, data))
}

/// FNV-1a: a name that stays the same from one build to the next.
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
}

/// The preview caches of the raw files shown, by path.
static CACHES: Mutex<Vec<(String, Arc<PreviewCache>)>> = Mutex::new(Vec::new());

/// The preview cache of the raw file at `path`: its own folder in [`cache_dir`] (none without a
/// scratch disk).
fn cache_of(path: &str) -> Option<Arc<PreviewCache>> {
    let mut caches = CACHES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, cache)) = caches.iter().find(|(p, _)| p == path) {
        return Some(cache.clone());
    }
    let dir = cache_dir()?.join(format!("{:016x}", fnv(path.as_bytes())));
    let cache = Arc::new(PreviewCache::with_disk(CACHE_MEMORY, &dir, cache_cap()));
    caches.push((path.to_string(), cache.clone()));
    Some(cache)
}

/// Drops RAW Develop's tiles of document `doc` from memory, and the preview cache of the raw file
/// at `path` from memory: the raw was opened into PhotoCraft (or removed from RAW Develop). Its
/// cache files stay (with their queued writes), so the raw opened into RAW Develop again, in this
/// session or a later one, shows from them; [`cache_cap`] bounds them. (They went with the open
/// before, and a set opened and reopened developed every raw again.)
pub(crate) fn forget_raw(doc: photocraft_doc::DocId, path: Option<&str>) {
    PYRAMIDS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|(d, _)| *d != doc);
    let Some(path) = path else { return };
    CACHES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|(p, _)| p != path);
}

/// The raw file at `path` as it is on disk: its path, length and when it was last changed.
fn file_name_key(path: &str) -> Option<String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let meta = std::fs::metadata(path).ok()?;
        let changed = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
        Some(format!("{path}|{}|{changed}", meta.len()))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = path;
        None
    }
}

/// The preview cache: a folder beside the scratch folder (none while there is no scratch disk).
fn cache_dir() -> Option<std::path::PathBuf> {
    let scratch = photocraft_raster::spill::stats().dir?;
    Some(scratch.parent()?.join("raw-previews"))
}

/// The most the preview cache holds: a quarter of the scratch disk's size limit, else 8 GiB.
fn cache_cap() -> u64 {
    photocraft_raster::spill::stats().size_cap_bytes.map_or(8 << 30, |cap| cap / 4)
}

/// Trims the preview cache to [`cache_cap`], the files written longest ago first, off the UI
/// thread: each raw's cache keeps to the cap on its own, and this keeps them all to it together.
fn trim_cache() {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let Some(dir) = cache_dir() else { return };
        let cap = cache_cap();
        let _ = std::thread::Builder::new().name("raw-preview-trim".into()).spawn(move || {
            let mut files: Vec<(std::time::SystemTime, u64, std::path::PathBuf)> = Vec::new();
            list_files(&dir, 3, &mut files);
            let mut total: u64 = files.iter().map(|f| f.1).sum();
            files.sort_by_key(|f| f.0);
            for (_, len, path) in files {
                if total <= cap {
                    break;
                }
                if std::fs::remove_file(&path).is_ok() {
                    total = total.saturating_sub(len);
                }
            }
        });
    }
}

/// The cache's preview files under `dir`, `depth` folders down (a raw's folder, then the cache's
/// shards): when each was written, its length and its path. Its tag file stays.
#[cfg(not(target_arch = "wasm32"))]
fn list_files(dir: &std::path::Path, depth: u32, into: &mut Vec<(std::time::SystemTime, u64, std::path::PathBuf)>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_dir() && depth > 0 {
            list_files(&entry.path(), depth - 1, into);
        } else if meta.is_file() && entry.file_name() != craft::preview_cache::disk::TAG {
            into.push((meta.modified().unwrap_or(std::time::UNIX_EPOCH), meta.len(), entry.path()));
        }
    }
}

/// Whether two coverages are the same pixels (a selection or mask is compared by identity).
fn same_coverage(a: &Coverage, b: &Coverage) -> bool {
    matches!((a, b), (Coverage::None, Coverage::None))
}

/// Writes `img` (the level texels `texels`, of document area `doc`, at one texel per `level`
/// document pixels from `(ax, ay)`) into `out`, which holds `region` at one texel per `factor`.
fn write_texels(out: &mut ColorImage, region: RasterRect, factor: u32, doc: PixelRect, img: &ColorImage, texels: PixelRect, (ax, ay, level): (i32, i32, u32)) {
    let f = i64::from(factor.max(1));
    let (ow, oh) = (out.size[0], out.size[1]);
    let iw = img.size[0];
    for oy in 0..oh {
        let y = i64::from(region.y0) + oy as i64 * f;
        if y < i64::from(doc.y0) || y >= i64::from(doc.y1) {
            continue;
        }
        let ty = ((y - i64::from(ay)).div_euclid(i64::from(level)) - i64::from(texels.y0)) as usize;
        for ox in 0..ow {
            let x = i64::from(region.x0) + ox as i64 * f;
            if x < i64::from(doc.x0) || x >= i64::from(doc.x1) {
                continue;
            }
            let tx = ((x - i64::from(ax)).div_euclid(i64::from(level)) - i64::from(texels.x0)) as usize;
            if let (Some(o), Some(p)) = (out.pixels.get_mut(oy * ow + ox), img.pixels.get(ty * iw + tx)) {
                *o = *p;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::Color32;
    use photocraft_color::PixelFormat;

    /// A picture of `w` × `h` with detail in it, and the display the tests read it through.
    fn picture(w: i32, h: i32) -> (Surface, Arc<photocraft_engine::display_color::CanvasDisplay>) {
        let mut source = Surface::new(PixelFormat::RGBA8);
        let mut values = vec![0.0f32; (w * h * 4) as usize];
        for (i, p) in values.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (x, y) = ((i as i32 % w) as f32, (i as i32 / w) as f32);
            let fine = if (i as i32 % w + i as i32 / w) % 3 == 0 { 0.2 } else { 0.0 };
            p.copy_from_slice(&[0.2 + 0.5 * x / w as f32 + fine, 0.3 + 0.3 * y / h as f32, 0.5, 1.0]);
        }
        source.write_region(PixelRect::new(0, 0, w, h), &values);
        let mut doc = photocraft_doc::Document::new(
            "test",
            photocraft_geom::Size::new(w as u32, h as u32),
            photocraft_doc::ColorMode::Rgb,
            photocraft_doc::SampleType::U8,
        );
        doc.icc_profile = Some(craft::cms::Builtin::Srgb.profile().to_bytes());
        let display = photocraft_engine::color_cmds::ColorState::default().canvas_display(&doc).unwrap();
        (source, display)
    }

    fn settings() -> CameraRaw {
        let mut params = CameraRaw::default();
        (params.exposure, params.texture) = (0.5, 20.0);
        params
    }

    /// Waits until no tile is wanted and no worker runs (at most a few seconds).
    fn settle(p: &Pyramid) {
        let started = std::time::Instant::now();
        while started.elapsed() < std::time::Duration::from_secs(20) {
            {
                let s = p.state();
                if s.wanted.is_empty() && s.workers == 0 {
                    return;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("the tiles did not settle");
    }

    fn painted(p: &Arc<Pyramid>, region: RasterRect, factor: u32, display: &photocraft_engine::display_color::CanvasDisplay) -> ColorImage {
        let size = [((region.x1 - region.x0) as u32).div_ceil(factor) as usize, ((region.y1 - region.y0) as u32).div_ceil(factor) as usize];
        let mut out = ColorImage::new(size, vec![Color32::RED; size[0] * size[1]]);
        p.paint(region, factor, 16, display, &mut out, true);
        out
    }

    /// A pyramid of the raw file over the preview cache in `dir`, as `Pyramid::of` makes one.
    fn cached_pyramid(source: Surface, area: PixelRect, dir: &std::path::Path) -> Arc<Pyramid> {
        let mut pyramid = Pyramid::new(source, area, Coverage::None);
        pyramid.file = Some("raw.dng|1|2".into());
        pyramid.cache = Some(Arc::new(PreviewCache::with_disk(CACHE_MEMORY, dir, 1 << 30)));
        Arc::new(pyramid)
    }

    /// A float raw's dark tile comes back from the cache's 8 bits with more of its shades than
    /// kept straight (its darkest tenth had some 25 steps, and a dark sky came back in bands).
    #[test]
    fn a_float_raws_dark_tile_keeps_its_shades_in_the_cache() {
        let texels = PixelRect::new(0, 0, 64, 1);
        let data: Vec<f32> = (0..64)
            .flat_map(|i| {
                let v = i as f32 / 640.0;
                [v, v, v, 1.0]
            })
            .collect();
        let shades = |float: bool| {
            let (_, back) = from_rgba8(&to_rgba8(texels, &data, float), texels, 4, float).unwrap();
            let mut levels: Vec<u32> = back.chunks(4).map(|p| (p[0] * 1e6) as u32).collect();
            levels.dedup();
            levels.len()
        };
        assert!(shades(true) > shades(false), "{} shades gamma-encoded, {} straight", shades(true), shades(false));
    }

    /// The raw shown again in a later session (a new pyramid, a new cache over the same folder),
    /// with the same settings, takes its reduced tiles from the cache's files and develops none,
    /// and they look as the developed ones did, within the cache's 8 bits and its JPEG.
    #[test]
    fn a_raw_shown_again_takes_its_reduced_tiles_from_the_cache_files() {
        let dir = std::env::temp_dir().join(format!("photocraft-raw-previews-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (w, h) = (1200, 600);
        let (source, display) = picture(w, h);
        let area = PixelRect::new(0, 0, w, h);
        let view = RasterRect::new(0, 0, w, h);
        let ctx = Context::default();
        let inputs = DevelopInputs::default();
        let first = cached_pyramid(source.clone(), area, &dir);
        first.set_settings(&ctx, &settings(), None, &inputs);
        painted(&first, view, 4, &display);
        settle(&first);
        let developed = painted(&first, view, 4, &display);
        assert!(first.state().developed > 0, "the first time, the tiles are developed");
        let started = std::time::Instant::now();
        while first.cache.as_ref().is_some_and(|c| c.queued_bytes() > 0) && started.elapsed() < std::time::Duration::from_secs(20) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        let again = cached_pyramid(source, area, &dir);
        again.set_settings(&ctx, &settings(), None, &inputs);
        painted(&again, view, 4, &display);
        settle(&again);
        let read = painted(&again, view, 4, &display);
        assert_eq!(again.state().developed, 0, "every tile came from the cache's files");
        let off = read
            .pixels
            .iter()
            .zip(&developed.pixels)
            .map(|(a, b)| (0..3).map(|c| a.to_array()[c].abs_diff(b.to_array()[c])).max().unwrap_or(0))
            .max()
            .unwrap_or(0);
        assert!(off <= 24, "the cached tiles look as the developed ones did (off by {off})");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_view_fills_tile_by_tile_with_what_one_develop_of_it_shows() {
        let (w, h) = (600, 300);
        let (source, display) = picture(w, h);
        let area = PixelRect::new(0, 0, w, h);
        let pyramid = Arc::new(Pyramid::new(source.clone(), area, Coverage::None));
        let ctx = Context::default();
        let inputs = DevelopInputs { pixel_scale: 0.25, ..Default::default() };
        pyramid.set_settings(&ctx, &settings(), None, &inputs);
        let view = RasterRect::new(0, 0, w, h);
        // Nothing developed yet: the proxy (red here) stays, and the tiles are asked for.
        assert!(painted(&pyramid, view, 1, &display).pixels.iter().all(|p| *p == Color32::RED));
        settle(&pyramid);
        let tiled = painted(&pyramid, view, 1, &display);
        let whole = crop_image(&develop(&source, None, area, &settings(), &DevelopInputs { pixel_scale: 1.0, ..inputs }, &Coverage::None), area, &display);
        let off = tiled
            .pixels
            .iter()
            .zip(&whole.pixels)
            .map(|(a, b)| (0..3).map(|c| a.to_array()[c].abs_diff(b.to_array()[c])).max().unwrap_or(0))
            .max()
            .unwrap_or(0);
        assert!(off <= 2, "tiles differ from one develop of the view by {off} (their edges should not show)");
    }

    #[test]
    fn a_reduced_view_takes_its_level_and_new_settings_drop_the_tiles() {
        let (w, h) = (1200, 600);
        let (source, display) = picture(w, h);
        let pyramid = Arc::new(Pyramid::new(source, PixelRect::new(0, 0, w, h), Coverage::None));
        let ctx = Context::default();
        let inputs = DevelopInputs::default();
        pyramid.set_settings(&ctx, &settings(), None, &inputs);
        let view = RasterRect::new(0, 0, w, h);
        painted(&pyramid, view, 4, &display);
        settle(&pyramid);
        assert!(painted(&pyramid, view, 4, &display).pixels.iter().all(|p| *p != Color32::RED), "every tile of the level landed");
        assert!(painted(&pyramid, view, 16, &display).pixels.iter().all(|p| *p == Color32::RED), "none as coarse as the proxy");
        let mut other = settings();
        other.exposure = -1.0;
        pyramid.set_settings(&ctx, &other, None, &inputs);
        assert!(painted(&pyramid, view, 4, &display).pixels.iter().all(|p| *p == Color32::RED), "the old settings' tiles are not shown");
        // An edit's tiles wait until the edits pause: none develops meanwhile.
        assert_eq!(pyramid.state().workers, 0, "no tile develops while the edits may go on");
        std::thread::sleep(SETTLE);
        painted(&pyramid, view, 4, &display);
        settle(&pyramid);
        assert!(painted(&pyramid, view, 4, &display).pixels.iter().all(|p| *p != Color32::RED), "once they pause, the new settings' tiles land");
    }
}
