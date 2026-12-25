use super::{
    Document, EngineError, Layer, LayerId, PixelFormat, Rect, Result, Session, Surface, Value, any_pixel_layer_id, bad, bool_or, from_rgba_into, int, json,
    pixel_layer, pixel_layer_id, str_or, to_rgba, writable_surface,
};

// ------------------------------------------------------------------ Content-Aware Fill

/// Why Content-Aware Fill is refused on a locked layer: a layer locked on its own (Lock All or lock
/// pixels) takes no output at all, Current Layer, New Layer and Duplicate Layer alike (#20831), and
/// a locked group's layer takes no Current Layer or Duplicate Layer fill either.
pub const CAF_LOCKED_OUTPUT: &str = "the layer is locked, so Content-Aware Fill cannot fill it";
/// The refusal of Output To New Layer when the layer's group is locked: the new layer would land inside it.
pub const CAF_LOCKED_GROUP: &str = "the layer's group is locked, so Content-Aware Fill cannot add a layer to it";

/// Delete and Fill Selection: a selection on an unlocked pixel layer, which it fills in place.
pub(super) fn can_caf(s: &Session) -> std::result::Result<(), String> {
    pixel_layer(s)?;
    has_fill_area(s)
}

/// Content-Aware Fill (#20560): a selection on a pixel layer. A layer locked on its own keeps it
/// available, as in the reference application (#23469): the workspace opens, and running the fill
/// refuses every output with [`CAF_LOCKED_OUTPUT`] (#20831). A layer in a locked group takes no
/// output either (#20772), and there the row is greyed.
pub(super) fn can_caf_workspace(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document open")?;
    // As in Photoshop (#14251): not available in Indexed Color, nor on a hidden layer or one in a hidden group.
    if d.doc.mode == photocraft_doc::ColorMode::Indexed {
        return Err("not available in Indexed Color".into());
    }
    let id = any_pixel_layer_id(s, d.active_layer.ok_or("no active layer")?)?;
    if let Some(layer) = d.doc.layer(id)
        && !d.doc.path_of(id).is_some_and(|path| d.doc.shown_at(&path))
    {
        return Err(format!("the layer \"{}\" is hidden", layer.name));
    }
    if group_locked(&d.doc, id) {
        return Err(CAF_LOCKED_GROUP.into());
    }
    has_fill_area(s)
}

/// Whether the group holding `id` has Lock All or lock pixels, its own or inherited.
fn group_locked(doc: &Document, id: LayerId) -> bool {
    let parent = doc.path_of(id).map(|mut path| {
        path.pop();
        path
    });
    let group = doc.locks_at(&parent.unwrap_or_default());
    group.all || group.pixels
}

/// The refusal a lock gives a fill of layer `id` with this `output`.
fn locked_refusal(doc: &Document, id: LayerId, output: &str) -> Result<()> {
    let locks = doc.effective_locks(id);
    // A layer locked on its own refuses every output, Output To New Layer too (#20831): only a
    // group's lock leaves the new layer to the group check below.
    let own = doc.layer(id).is_some_and(|l| l.locks.all || l.locks.pixels);
    if own || (output != "new" && (locks.all || locks.pixels)) {
        return Err(EngineError::Other(CAF_LOCKED_OUTPUT.into()));
    }
    // The new layer goes in the source's group, which a lock there keeps closed, as other insertions do.
    if output == "new" && group_locked(doc, id) {
        return Err(EngineError::Other(CAF_LOCKED_GROUP.into()));
    }
    Ok(())
}

/// The lock refusal of `edit.contentAwareFill` run with `p`, for a check before a floating selection
/// drops: the command stays available on a locked layer (#23469), so its precondition doesn't stop it.
pub(crate) fn content_aware_fill_refusal(s: &Session, p: &Value) -> Result<()> {
    let Some(st) = s.active() else { return Ok(()) };
    let Some(id) = crate::commands::explicit_layer(s, p)?.or(st.active_layer) else { return Ok(()) };
    locked_refusal(&st.doc, id, str_or(p, "output", "current"))
}

fn has_fill_area(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document open")?;
    if d.doc.selection.as_ref().is_none_or(|m| m.content_bounds().is_empty()) {
        return Err("make a selection around what to remove".into());
    }
    Ok(())
}

/// Mask surface (gray) of an alpha channel by index or name.
pub(crate) fn channel_mask<'a>(doc: &'a Document, v: &Value) -> Option<&'a Surface> {
    match v {
        Value::Number(n) => doc.channels.get(n.as_u64()? as usize).map(|c| &c.surface),
        Value::String(name) => doc.channels.iter().find(|c| c.name == *name).map(|c| &c.surface),
        _ => None,
    }
}

/// `key` as an `[x, y, w, h]` rectangle. The saturating float→int casts bound each component;
/// the additions saturate too — `area: [1e30, 0, 1e30, 10]` is a whole-canvas window, not an
/// overflow (it panicked in debug builds before the `saturating_add`).
fn rect_param(p: &Value, key: &str, cmd: &str) -> Result<Rect> {
    let a = p.get(key).and_then(Value::as_array).ok_or_else(|| bad(cmd, format!("`{key}` must be [x, y, w, h]")))?;
    let n = |i: usize| {
        a.get(i)
            .and_then(Value::as_f64)
            .filter(|f| f.is_finite())
            .map(|v| v.round() as i32)
            .ok_or_else(|| bad(cmd, format!("`{key}` must be four finite numbers")))
    };
    let (x, y, w, h) = (n(0)?, n(1)?, n(2)?, n(3)?);
    Ok(Rect::new(x, y, x.saturating_add(w.max(0)), y.saturating_add(h.max(0))))
}

pub(super) fn content_aware_fill(s: &mut Session, p: &Value) -> Result<Value> {
    // Run from Edit › Fill's dialog (PhotoCraft's Content-Aware), the History step is Fill's, as when
    // Fill itself runs.
    let label = if p.get("fromFill").and_then(Value::as_bool) == Some(true) { "Fill" } else { "Content-Aware Fill" };
    content_aware_fill_as(s, p, "edit.contentAwareFill", label)
}

/// Delete and Fill Selection (#1286): Photoshop's one-click removal from the selection-tool
/// context menu. Content-Aware Fill into the layer, no dialog, sampling as Edit › Fill does (the
/// whole window, measured on Photoshop 25.4) with the default colour adaptation.
pub(super) fn delete_and_fill(s: &mut Session, _: &Value) -> Result<Value> {
    content_aware_fill_as(s, &json!({"sampling": "rectangular"}), "edit.deleteAndFillSelection", "Delete and fill Selection")
}

/// Everything one Content-Aware Fill needs, worked out from the document and the command's
/// params. The Content-Aware Fill workspace runs exactly this for its preview, so what it shows
/// is what OK and Apply write.
pub struct CafPlan {
    pub layer: LayerId,
    /// The rectangle worked on: the sampling window, and any sampling-brush strokes or custom
    /// area beyond it.
    pub rect: Rect,
    /// Photoshop's sampling window around the fill area (`content_aware::sampling_window`).
    pub window: Rect,
    pub fmt: PixelFormat,
    /// What is sampled over `rect`: the target's pixels, or with Sample All Layers the visible
    /// composite in the target's encoding.
    pub img: Vec<f32>,
    /// The target's own pixels over `rect` when they differ from `img` (Sample All Layers); see
    /// [`CafPlan::layer_pixels`].
    pub layer_px: Option<Vec<f32>>,
    /// The fill area (selection coverage, after the workspace's lasso edits) over `rect`.
    pub cover: Vec<f32>,
    pub hole: Vec<bool>,
    /// The sampling option's area before the brush strokes.
    pub base: Vec<bool>,
    /// What may be copied from, after brush strokes and excluding fully transparent pixels.
    pub source: Vec<bool>,
    pub opts: photocraft_algo::content_aware::FillOptions,
    pub output: String,
    /// The fill model, when one fills (`method` other than `classic`).
    pub model: Option<FillModel>,
}

/// Content-Aware Fill's model: `lama`, `migan` or `mix` (both, block by block), and whether the
/// fill rebuilds the detail from the picture (the model's fill guiding PatchMatch, which copies
/// pieces of the sampling area into its layout at full sharpness) or keeps the model's own fill.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FillModel {
    pub method: String,
    pub detail: bool,
    /// The model's fill evened to the picture at the hole's edge before it guides
    /// ([`photocraft_algo::inpaint::even_to_edge`]).
    pub even: bool,
    /// The longest side the model fills at ([`MODEL_SIDE`] unless asked).
    pub side: usize,
}

/// The longest side a window is shrunk to before a model fills it.
pub const MODEL_SIDE: usize = 2048;

/// A model's fill of a window at its working size (RGB bytes, `w × h`).
#[derive(Clone, Debug)]
pub struct ModelGuide {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}

impl CafPlan {
    /// The target layer's pixels over `rect`.
    pub fn layer_pixels(&self) -> &[f32] {
        self.layer_px.as_deref().unwrap_or(&self.img)
    }
}

/// The workspace's lasso edits of the fill area: `{"op": "new|add|subtract|intersect", "points":
/// [[x, y], ...], "feather": px?, "antiAlias": bool?}` or `{"op": "expand|contract", "by": px}`,
/// applied in order. A legacy lasso with neither setting retains hard edges.
#[derive(Clone, Debug, PartialEq)]
pub enum FillEdit {
    Lasso { op: SelOp, points: Vec<[f64; 2]>, feather: f32, anti_alias: bool },
    Grow(i32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelOp {
    New,
    Add,
    Subtract,
    Intersect,
}

/// Most `fillEdits` and `samplingStrokes` one fill takes, and most points in all of them
/// together: the strokes and lassos are painted pixel by pixel, segment by segment.
pub const MAX_CAF_EDITS: usize = 1_000;

pub const MAX_CAF_POINTS: usize = 200_000;

fn points_param(v: &Value, cmd: &str, what: &str, budget: &mut usize) -> Result<Vec<[f64; 2]>> {
    let a = v.get("points").and_then(Value::as_array).ok_or_else(|| bad(cmd, format!("{what} needs `points` [[x, y], ...]")))?;
    *budget = budget.checked_sub(a.len()).ok_or_else(|| bad(cmd, format!("at most {MAX_CAF_POINTS} points in all fill edits and sampling strokes")))?;
    a.iter()
        .map(|p| {
            let x = p.get(0).and_then(Value::as_f64).filter(|v| v.is_finite() && v.abs() < 1e7);
            let y = p.get(1).and_then(Value::as_f64).filter(|v| v.is_finite() && v.abs() < 1e7);
            match (x, y) {
                (Some(x), Some(y)) => Ok([x, y]),
                _ => Err(bad(cmd, format!("{what} points must be pairs of finite numbers"))),
            }
        })
        .collect()
}

/// `p[key]` as an array of at most [`MAX_CAF_EDITS`] entries (empty when absent).
fn edits_param<'a>(p: &'a Value, key: &str, cmd: &str) -> Result<&'a [Value]> {
    let Some(a) = p.get(key) else { return Ok(&[]) };
    let a = a.as_array().ok_or_else(|| bad(cmd, format!("`{key}` must be an array")))?;
    if a.len() > MAX_CAF_EDITS {
        return Err(bad(cmd, format!("`{key}` takes at most {MAX_CAF_EDITS} entries")));
    }
    Ok(a)
}

fn fill_edits(p: &Value, cmd: &str, budget: &mut usize) -> Result<Vec<FillEdit>> {
    edits_param(p, "fillEdits", cmd)?
        .iter()
        .map(|e| {
            let op = e.get("op").and_then(Value::as_str).unwrap_or("");
            Ok(match op {
                "expand" | "contract" => {
                    let by = e
                        .get("by")
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite() && (0.0..=1000.0).contains(v))
                        .ok_or_else(|| bad(cmd, "`by` must be 0..1000 px"))?;
                    FillEdit::Grow(if op == "expand" { by.round() as i32 } else { -(by.round() as i32) })
                }
                "new" | "add" | "subtract" | "intersect" => FillEdit::Lasso {
                    op: match op {
                        "new" => SelOp::New,
                        "add" => SelOp::Add,
                        "subtract" => SelOp::Subtract,
                        _ => SelOp::Intersect,
                    },
                    points: points_param(e, cmd, "a lasso edit", budget)?,
                    feather: e
                        .get("feather")
                        .map(|v| {
                            v.as_f64()
                                .filter(|v| (0.0..=1000.0).contains(v))
                                .map(|v| v as f32)
                                .ok_or_else(|| bad(cmd, "a lasso's `feather` must be 0..1000 px"))
                        })
                        .transpose()?
                        .unwrap_or(0.0),
                    anti_alias: e
                        .get("antiAlias")
                        .map(|v| v.as_bool().ok_or_else(|| bad(cmd, "a lasso's `antiAlias` must be a boolean")))
                        .transpose()?
                        .unwrap_or(false),
                },
                o => return Err(bad(cmd, format!("unknown fill edit `{o}` (new|add|subtract|intersect|expand|contract)"))),
            })
        })
        .collect()
}

/// The same byte-grid coverage arithmetic as the document lasso. Quantize both inputs and the
/// result so repeated byte coverage operations cannot leave a sub-byte residue.
fn lasso_coverage(previous: f32, incoming: f32, op: SelOp) -> f32 {
    let incoming = (incoming * 255.0).round() / 255.0;
    // A byte-grid miss must leave the original selection precision intact.
    if incoming == 0.0 && matches!(op, SelOp::Add | SelOp::Subtract) {
        return previous;
    }
    let previous = (previous * 255.0).round() / 255.0;
    let combined = match op {
        SelOp::New => incoming,
        SelOp::Add => previous.max(incoming),
        SelOp::Subtract => (previous - incoming).max(0.0),
        SelOp::Intersect => previous.min(incoming),
    };
    (combined * 255.0).round() / 255.0
}

fn legacy_fill_coverage(in_hole: bool, selected: f32) -> f32 {
    if !in_hole {
        0.0
    } else if selected > 0.0 {
        selected
    } else {
        1.0
    }
}

/// Whether an edit needs fractional coverage: an antialiased or feathered lasso.
fn has_soft_edits(edits: &[FillEdit]) -> bool {
    edits.iter().any(|e| match e {
        FillEdit::Lasso { anti_alias, feather, .. } => *anti_alias || *feather > 0.0,
        FillEdit::Grow(_) => false,
    })
}

/// `r` grown to hold a lasso's points, and the reach of its feather around them.
fn lasso_reach(r: Rect, points: &[[f64; 2]], feather: f32, canvas: Rect) -> Rect {
    use photocraft_algo::selection;
    let bounds = points.iter().fold(Rect::EMPTY, |b, q| {
        let (x, y) = (q[0].floor() as i32, q[1].floor() as i32);
        b.union(&Rect::new(x, y, x.saturating_add(1), y.saturating_add(1)))
    });
    // Feather operates on the canvas-clipped raster, so off-canvas points cannot
    // contribute coverage or extend the working window.
    let bounds = bounds.intersect(&canvas);
    if bounds.is_empty() { r } else { r.union(&bounds.inflate(selection::feather_reach(feather) as i32)) }
}

/// Sets each coverage value of the fill area to what its hole gives it ([`legacy_fill_coverage`]).
fn fill_legacy_coverage(cover: &mut [f32], hole: &[bool]) {
    for (value, &h) in cover.iter_mut().zip(hole) {
        *value = legacy_fill_coverage(h, *value);
    }
}

/// The coverage of one lasso over the fill window `er` (`size` is its width and height), antialiased and feathered as asked.
fn lasso_incoming(points: &[[f64; 2]], canvas: Rect, er: Rect, size: (usize, usize), feather: f32, anti_alias: bool) -> Vec<f32> {
    use photocraft_algo::selection;
    let points: Vec<(f32, f32)> = points.iter().map(|[x, y]| (*x as f32, *y as f32)).collect();
    let incoming = selection::polygon_window(&points, canvas, er, anti_alias);
    if feather > 0.0 { selection::feather(&incoming, size.0, size.1, feather) } else { incoming }
}

/// Combines a soft lasso's coverage into the fill area's coverage and hole.
fn apply_soft_lasso(cover: &mut [f32], hole: &mut [bool], op: SelOp, incoming: Vec<f32>) {
    for ((value, h), incoming) in cover.iter_mut().zip(hole.iter_mut()).zip(incoming) {
        *value = lasso_coverage(*value, incoming, op);
        *h = *value > 0.0;
    }
}

/// Combines a hard lasso's hits into the fill area. With `soft` (some edit is fractional) the hits
/// go through the byte-grid coverage; otherwise only the hole changes.
fn apply_hard_lasso(cover: &mut [f32], hole: &mut [bool], op: SelOp, hits: Vec<bool>, soft: bool) {
    if soft {
        for ((value, h), hit) in cover.iter_mut().zip(hole.iter_mut()).zip(hits) {
            *value = lasso_coverage(*value, f32::from(u8::from(hit)), op);
            *h = *value > 0.0;
        }
    } else {
        for (h, hit) in hole.iter_mut().zip(hits) {
            *h = match op {
                SelOp::New => hit,
                SelOp::Add => *h || hit,
                SelOp::Subtract => *h && !hit,
                SelOp::Intersect => *h && hit,
            };
        }
    }
}

/// Applies the lasso and grow edits, in order, to the fill area over `er` and returns its hole.
/// Once any edit needs fractional coverage, every edit runs on the byte grid from the start, so hard
/// edits do not depend on whether a soft edit came first.
fn apply_fill_edits(
    edits: &[FillEdit],
    er: Rect,
    canvas: Rect,
    size: (usize, usize),
    cover: &mut [f32],
    mut hole: Vec<bool>,
    stop: impl Fn() -> Result<()>,
) -> Result<Vec<bool>> {
    use photocraft_algo::content_aware::{grow_mask, polygon_mask};
    let soft = has_soft_edits(edits);
    if soft {
        fill_legacy_coverage(cover, &hole);
    }
    for e in edits {
        stop()?;
        match e {
            FillEdit::Lasso { op, points, feather, anti_alias } => {
                if *anti_alias || *feather > 0.0 {
                    let incoming = lasso_incoming(points, canvas, er, size, *feather, *anti_alias);
                    apply_soft_lasso(cover, &mut hole, *op, incoming);
                } else {
                    apply_hard_lasso(cover, &mut hole, *op, polygon_mask(er, points), soft);
                }
            }
            FillEdit::Grow(by) => {
                hole = grow_mask(&hole, size.0, size.1, *by);
                if soft {
                    fill_legacy_coverage(cover, &hole);
                }
            }
        }
    }
    Ok(hole)
}

fn sampling_strokes(p: &Value, cmd: &str, budget: &mut usize) -> Result<Vec<photocraft_algo::content_aware::SamplingStroke>> {
    edits_param(p, "samplingStrokes", cmd)?
        .iter()
        .map(|e| {
            let add = match e.get("mode").and_then(Value::as_str).unwrap_or("add") {
                "add" => true,
                "subtract" => false,
                o => return Err(bad(cmd, format!("unknown stroke mode `{o}` (add|subtract)"))),
            };
            let size = e
                .get("size")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && (1.0..=5000.0).contains(v))
                .ok_or_else(|| bad(cmd, "a stroke's `size` must be 1..5000 px"))?;
            Ok(photocraft_algo::content_aware::SamplingStroke { add, size, points: points_param(e, cmd, "a sampling stroke", budget)? })
        })
        .collect()
}

/// A Content-Aware Fill's params, checked against the document before any pixel is read.
struct CafParams<'a> {
    sel: &'a Surface,
    /// The selection's bounds on the canvas.
    sb: Rect,
    edits: Vec<FillEdit>,
    strokes: Vec<photocraft_algo::content_aware::SamplingStroke>,
    sampling: String,
    custom_mask: Option<&'a Surface>,
    custom_rect: Option<Rect>,
    opts: photocraft_algo::content_aware::FillOptions,
    output: String,
    model: Option<FillModel>,
    edge: Edge,
    surf: &'a Surface,
}

/// The band around the fill area that blends the fill into the picture: `grow` px filled
/// outright, then `feather` px where the fill fades out into the original, so its edge leaves no
/// line. Both 0 (the default, and Photoshop's fill) change nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Edge {
    pub grow: u32,
    pub feather: u32,
}

impl Edge {
    /// The most either may be, in px.
    pub const MAX: u32 = 256;

    fn reach(self) -> u32 {
        self.grow + self.feather
    }

    /// How much of the fill a pixel `d` px outside the fill area takes (1 inside it, 0 past the
    /// band): 1 over the grown band, then a smooth fall over the feather.
    pub fn cover(self, d: f32) -> f32 {
        if d <= self.grow as f32 {
            return 1.0;
        }
        let t = 1.0 - (d - self.grow as f32) / (self.feather as f32 + 1.0);
        if t <= 0.0 { 0.0 } else { t * t * (3.0 - 2.0 * t) }
    }
}

/// `edgeGrow` and `edgeFeather`, each 0..[`Edge::MAX`] px.
fn edge_param(p: &Value, cmd: &str) -> Result<Edge> {
    let px = |k: &str| -> Result<u32> {
        match p.get(k) {
            None | Some(Value::Null) => Ok(0),
            Some(v) => v
                .as_f64()
                .filter(|v| v.is_finite() && (0.0..=f64::from(Edge::MAX)).contains(v))
                .map(|v| v.round() as u32)
                .ok_or_else(|| bad(cmd, format!("`{k}` must be 0..{} px", Edge::MAX))),
        }
    };
    Ok(Edge { grow: px("edgeGrow")?, feather: px("edgeFeather")? })
}

/// Widens the fill area by `edge`: pixels within its band join the fill area, with the share of
/// the fill [`Edge::cover`] gives them as their coverage (they keep any larger one they had).
fn widen_by_edge(hole: &mut [bool], cover: &mut [f32], w: usize, h: usize, edge: Edge) {
    use rayon::prelude::*;
    if edge.reach() == 0 {
        return;
    }
    let d = photocraft_algo::selection::edt(hole, w, h);
    if d.len() != hole.len() {
        return;
    }
    hole.par_iter_mut().zip(cover.par_iter_mut()).zip(d.par_iter()).for_each(|((hl, c), d)| {
        if !*hl {
            let k = edge.cover(*d);
            if k > 0.0 {
                *hl = true;
                *c = c.max(k);
            }
        }
    });
}

fn caf_params<'a>(doc: &'a Document, id: LayerId, p: &Value, cmd: &str) -> Result<CafParams<'a>> {
    use photocraft_algo::content_aware::{FillOptions, color_level, rotation_level};
    let sel = doc.selection.as_ref().ok_or_else(|| bad(cmd, "no selection"))?;
    let sb = sel.content_bounds().intersect(&doc.bounds());
    if sb.is_empty() {
        return Err(bad(cmd, "the selection is outside the canvas"));
    }
    let mut budget = MAX_CAF_POINTS;
    let edits = fill_edits(p, cmd, &mut budget)?;
    let strokes = sampling_strokes(p, cmd, &mut budget)?;
    let sampling = str_or(p, "sampling", "auto").to_string();
    let custom_mask: Option<&Surface> = p.get("channel").and_then(|v| channel_mask(doc, v));
    let custom_rect = if p.get("area").is_some() { Some(rect_param(p, "area", cmd)?) } else { None };
    match sampling.as_str() {
        "auto" | "rectangular" => {}
        // The workspace's Custom: only what the Sampling Brush adds.
        "custom" if custom_rect.is_some() || custom_mask.is_some() || strokes.iter().any(|s| s.add) => {}
        "custom" => return Err(bad(cmd, "custom sampling needs `area` [x,y,w,h], `channel` (alpha channel index or name) or `samplingStrokes`")),
        other => return Err(bad(cmd, format!("unknown sampling `{other}` (auto|rectangular|custom)"))),
    }
    let mut opts = FillOptions {
        color_adaptation: color_level(str_or(p, "colorAdaptation", "default")),
        rotations: rotation_level(str_or(p, "rotationAdaptation", "none")),
        scale: bool_or(p, "scale", false),
        mirror: bool_or(p, "mirror", false),
        alpha_channel: None,
        seed: p.get("seed").and_then(Value::as_u64).unwrap_or(1),
        ..FillOptions::default()
    };
    let output = str_or(p, "output", "current").to_string();
    if !matches!(output.as_str(), "current" | "new" | "duplicate") {
        return Err(bad(cmd, "`output` must be current|new|duplicate"));
    }
    let model = match str_or(p, "method", "classic") {
        "classic" => None,
        // Classic + Depth: Classic, copying only from near each hole pixel and from about its
        // rows (Match Depth), with no model.
        "classicDepth" => {
            opts.nearby = true;
            opts.same_depth = true;
            None
        }
        m @ ("lama" | "migan" | "mix") => {
            // Stamp: Classic fills, copying only from near each hole pixel, started from the
            // model's layout; the model's fill decides where things go, the photo's pieces fill.
            // Match depth: from about the same rows, as ground the same distance away.
            // Guide finest: the model steers the matching down to this many levels from the finest
            // (its own resolution), and the photo's pieces match freely above it; with stamp, the
            // stamps still come from nearby, now placed by the model at the coarse levels.
            let stamp = bool_or(p, "stamp", false);
            let guide_finest = p.get("guideFinest").and_then(Value::as_u64).map(|n| n.min(16) as usize);
            opts.nearby = stamp;
            opts.layout_only = stamp && guide_finest.is_none();
            opts.guide_finest = guide_finest.unwrap_or(0);
            opts.same_depth = stamp && bool_or(p, "matchDepth", false);
            let side = p.get("modelSide").and_then(Value::as_u64).map_or(MODEL_SIDE, |s| (s as usize).clamp(512, 8192));
            Some(FillModel { method: m.to_string(), detail: stamp || bool_or(p, "detail", true), even: bool_or(p, "evenGuide", false), side })
        }
        other => return Err(bad(cmd, format!("unknown method `{other}` (classic|classicDepth|lama|migan|mix)"))),
    };
    // A nearby fill copies from close by at about its depth, so its pieces already fit; a
    // gain and bias per patch only pushed smooth sky apart into coloured specks and pale blocks.
    if opts.nearby {
        opts.color_adaptation = color_level("none");
    }
    let edge = edge_param(p, cmd)?;
    let surf = doc.layer(id).and_then(|l| l.surface()).ok_or(EngineError::NoLayer(id))?;
    Ok(CafParams { sel, sb, edits, strokes, sampling, custom_mask, custom_rect, opts, output, model, edge, surf })
}

/// How far from a not-quite-opaque pixel a nearby fill's sources start, px
/// ([`photocraft_algo::inpaint::drop_fringe`]).
const CAF_FRINGE: usize = 4;

/// Work out a Content-Aware Fill (see [`CafPlan`]) on layer `id` of `doc`.
pub fn content_aware_plan(doc: &Document, id: LayerId, p: &Value, cmd: &str) -> Result<CafPlan> {
    content_aware_plan_with(doc, id, p, cmd, &photocraft_raster::Interrupt::NONE)
}

/// [`content_aware_plan`], asking `ctl` row by row whether to stop ([`EngineError::Cancelled`]).
pub fn content_aware_plan_with(doc: &Document, id: LayerId, p: &Value, cmd: &str, ctl: &photocraft_raster::Interrupt) -> Result<CafPlan> {
    use photocraft_algo::content_aware::{auto_sampling_with, paint_strokes};
    use rayon::prelude::*;

    use crate::content_sampling::{read_window, read_window_mask};
    let CafParams { sel, sb, edits, strokes, sampling, custom_mask, custom_rect, mut opts, output, model, edge, surf } = caf_params(doc, id, p, cmd)?;
    let canvas = doc.bounds();
    let cancel = || ctl.cancelled();
    let stop = || if ctl.cancelled() { Err(EngineError::Cancelled) } else { Ok(()) };
    // The fill area: the selection, then the lasso edits, over a rectangle that holds them all.
    let grow: i32 = edits.iter().map(|e| if let FillEdit::Grow(b) = e { b.max(&0) } else { &0 }).sum();
    let reach = edits.iter().fold(sb, |r, e| match e {
        FillEdit::Lasso { points, feather, .. } => lasso_reach(r, points, *feather, canvas),
        FillEdit::Grow(_) => r,
    });
    let er = reach.inflate(grow.saturating_add(edge.reach() as i32).saturating_add(1)).intersect(&canvas);
    let (ew, eh) = crate::content_sampling::window_size(er)?;
    let mut ecover = read_window_mask(sel, er, &cancel).ok_or(EngineError::Cancelled)?;
    let ehole: Vec<bool> = ecover.par_iter().map(|c| *c > 0.0).collect();
    let mut ehole = apply_fill_edits(&edits, er, canvas, (ew, eh), &mut ecover, ehole, stop)?;
    let soft = has_soft_edits(&edits);
    // The edge band last, around the fill area as edited. Its pixels have no coverage from the
    // selection, so they take the band's.
    if edge.reach() > 0 {
        stop()?;
        ecover.par_iter_mut().zip(&ehole).for_each(|(c, h)| {
            if !*h {
                *c = 0.0;
            }
        });
        widen_by_edge(&mut ehole, &mut ecover, ew, eh, edge);
    }
    let (bx0, by0, bx1, by1) = mask_bounds(ew, eh, &ehole);
    if bx1 <= bx0 {
        return Err(bad(cmd, "the fill area is empty"));
    }
    let hb = Rect::new(er.x0 + bx0 as i32, er.y0 + by0 as i32, er.x0 + bx1 as i32, er.y0 + by1 as i32);
    // Photoshop's window (`content_aware::sampling_window`) for Auto and Rectangular; `margin`
    // asks for a rectangle that far around the fill area instead.
    let window = match sampling.as_str() {
        "rectangular" => match int(p, "margin") {
            Some(m) => hb.inflate(m.clamp(0, 100_000) as i32),
            None => crate::content_sampling::sampling_window(hb, canvas),
        },
        "custom" => match (custom_rect, custom_mask) {
            (Some(r), _) => r,
            (None, Some(m)) => m.content_bounds(),
            (None, None) => hb,
        }
        .union(&hb)
        .inflate(4),
        _ => crate::content_sampling::sampling_window(hb, canvas),
    }
    .intersect(&canvas);
    // Strokes that add to the sampling area may reach past the window.
    let rect = strokes.iter().filter(|s| s.add).fold(window, |r, s| r.union(&s.bounds())).intersect(&canvas);
    let fmt = surf.format();
    // Photoshop's Sample All Layers checkbox is off unless the caller asks. When the active
    // layer has no pixels in the window there is nothing to sample, so that case uses the
    // visible composite (#4026). An explicit false still reads only this layer.
    let sample_all = match p.get("sampleAllLayers").and_then(Value::as_bool) {
        Some(v) => v,
        None => surf.content_bounds().intersect(&window).is_empty(),
    };
    let n = fmt.channels();
    // Refuse a window too large to read before allocating for it, whatever the sampling (#963).
    let (w, h) = crate::content_sampling::window_size(rect)?;
    let pixels = read_window(surf, rect, &cancel).ok_or(EngineError::Cancelled)?;
    let (img, layer_px) = if sample_all {
        stop()?;
        (crate::content_sampling::composite_region(doc, Some(id), crate::content_sampling::SampleLayers::All, rect, fmt).data, Some(pixels))
    } else {
        (pixels, None)
    };
    stop()?;
    let mut cover = vec![0.0f32; w * h];
    let mut hole = vec![false; w * h];
    cover.par_chunks_mut(w.max(1)).zip(hole.par_chunks_mut(w.max(1))).enumerate().try_for_each(|(y, (crow, hrow))| {
        stop()?;
        let dy = rect.y0 + y as i32;
        if dy < er.y0 || dy >= er.y1 {
            return Ok(());
        }
        for (x, (c, hl)) in crow.iter_mut().zip(hrow.iter_mut()).enumerate() {
            let dx = rect.x0 + x as i32;
            if dx >= er.x0 && dx < er.x1 {
                let j = (dy - er.y0) as usize * ew + (dx - er.x0) as usize;
                let (eh, ec) = (ehole[j], ecover[j]);
                *hl = eh;
                *c = if soft { ec } else { legacy_fill_coverage(eh, ec) };
            }
        }
        Ok::<(), EngineError>(())
    })?;
    drop((ecover, ehole));
    // A nearby fill (Classic + Depth, Stamp) takes in the transparent edge's fringe beside the
    // fill area: a stitched panorama's edge fades out over a few pixels, which the selection of
    // its transparent area leaves out and which showed as a line along the filled edge.
    if opts.nearby && fmt.alpha {
        stop()?;
        // The frayed band a stitch leaves beside an empty edge: about 0.2% of the picture's longer side (16 px on a
        // 9000 px panorama), never less than the fringe.
        let edge_band = CAF_FRINGE.max((w.max(h) as f32 * 0.002).round() as usize);
        photocraft_algo::inpaint::take_fringe(&mut hole, &mut cover, &img, (w, h, n), CAF_FRINGE, edge_band);
    }
    // The sampling option's area: Auto keeps what looks like the surroundings within the window,
    // Rectangular the whole window, Custom the given area (or nothing, for the brush to add to).
    let mut base = vec![false; w * h];
    match sampling.as_str() {
        "auto" | "rectangular" => {
            let (ww, wh) = (window.width() as usize, window.height() as usize);
            let (ox, oy) = ((window.x0 - rect.x0) as usize, (window.y0 - rect.y0) as usize);
            let area: Vec<bool> = match sampling.as_str() {
                "auto" if window == rect => auto_sampling_with(w, h, n, &img, &hole, ctl).map_err(|_| EngineError::Cancelled)?,
                "auto" => {
                    let mut wimg = vec![0.0f32; ww * wh * n];
                    let mut whole = vec![false; ww * wh];
                    for y in 0..wh {
                        let s = ((oy + y) * w + ox) * n;
                        wimg[y * ww * n..(y + 1) * ww * n].copy_from_slice(&img[s..s + ww * n]);
                        whole[y * ww..(y + 1) * ww].copy_from_slice(&hole[(oy + y) * w + ox..(oy + y) * w + ox + ww]);
                    }
                    auto_sampling_with(ww, wh, n, &wimg, &whole, ctl).map_err(|_| EngineError::Cancelled)?
                }
                _ => vec![true; ww * wh],
            };
            for y in 0..wh {
                base[(oy + y) * w + ox..(oy + y) * w + ox + ww].copy_from_slice(&area[y * ww..(y + 1) * ww]);
            }
        }
        _ => match (custom_rect, custom_mask) {
            (Some(r), _) => base.par_iter_mut().enumerate().for_each(|(i, b)| *b = r.contains(rect.x0 + (i % w) as i32, rect.y0 + (i / w) as i32)),
            (None, Some(m)) => {
                let v = read_window_mask(m, rect, &cancel).ok_or(EngineError::Cancelled)?;
                base.par_iter_mut().zip(&v).for_each(|(b, v)| *b = *v > 0.5);
            }
            (None, None) => {}
        },
    }
    stop()?;
    base.par_iter_mut().zip(&hole).for_each(|(b, h)| *b &= !*h);
    let mut source = base.clone();
    paint_strokes(&mut source, rect, &strokes);
    opts.alpha_channel = fmt.alpha.then(|| n - 1);
    // Use the alpha of the image actually sampled, including the visible composite when
    // requested. Apply this after brush strokes so an Add stroke cannot make transparency a donor.
    if let Some(alpha) = opts.alpha_channel {
        source.par_iter_mut().zip(&hole).zip(img.par_chunks_exact(n)).for_each(|((s, h), px)| {
            *s = *s && !*h && px[alpha] > 0.0 && px[alpha].is_finite();
        });
    } else {
        source.par_iter_mut().zip(&hole).for_each(|(s, h)| *s &= !*h);
    }
    // Nearby fills (Classic + Depth, Stamp) copy from right by the hole, where a transparent
    // edge's fringe is: keep it out (Classic as it was).
    if opts.nearby && fmt.alpha {
        stop()?;
        photocraft_algo::inpaint::drop_fringe(&mut source, &img, w, h, n, CAF_FRINGE);
    }
    // The horizon a fill at the same depth measures from, found in the window.
    if opts.same_depth {
        stop()?;
        opts.horizon = photocraft_algo::inpaint::find_horizon(&img, &hole, w, h, n, fmt.mode.color_channels(), None);
    }
    stop()?;
    Ok(CafPlan { layer: id, rect, window, fmt, img, layer_px, cover, hole, base, source, opts, output, model })
}

fn content_aware_fill_as(s: &mut Session, p: &Value, cmd: &'static str, label: &'static str) -> Result<Value> {
    // The workspace names the layer it opened on: after an Apply to a new layer that one is
    // active, but the fill still samples the original.
    // Content-Aware Fill samples the layer and checks its locks against the chosen output below
    // (#20560, #20831); Delete and Fill Selection always fills in place.
    let source = if cmd == "edit.contentAwareFill" { any_pixel_layer_id } else { pixel_layer_id };
    let id = match crate::commands::explicit_layer(s, p)? {
        Some(layer) => source(s, layer),
        None => match s.active() {
            None => Err("no document open".into()),
            Some(d) => d.active_layer.ok_or_else(|| "no active layer".to_string()).and_then(|layer| source(s, layer)),
        },
    }
    .map_err(EngineError::Other)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let doc = st.doc.clone();
    // Check the params before the job starts.
    let CafParams { output, .. } = caf_params(&doc, id, p, cmd)?;
    locked_refusal(&doc, id, &output)?;
    let p = p.clone();
    // A background job when started with `Session::start` (#210): working out the fill area and
    // the sampling area, reading the pixels and the PatchMatch fill run on a worker against the
    // document snapshot, cancellable per row band.
    crate::jobs::run(
        s,
        label,
        true,
        move |ctx| {
            use rayon::prelude::*;
            ctx.progress(0.0, label);
            let started = web_time::Instant::now();
            let method = str_or(&p, "method", "classic").to_string();
            let mut memory = Memory::start();
            let cancel = || ctx.cancelled();
            let mut plan = content_aware_plan_with(&doc, id, &p, cmd, &photocraft_raster::Interrupt::cancel_only(&cancel))?;
            memory.note("window read");
            let deselect = cmd == "edit.deleteAndFillSelection";
            if deselect && plan.fmt.alpha {
                // Empty space on this layer is not surrounding content to copy into the hole.
                // Keep partial alpha as a usable sample, and leave the CAF workspace unchanged.
                let alpha = plan.fmt.mode.color_channels();
                let n = plan.fmt.channels().max(1);
                let CafPlan { source, img, .. } = &mut plan;
                source.par_iter_mut().zip(img.par_chunks(n)).for_each(|(allowed, pixel)| {
                    *allowed &= pixel.get(alpha).is_some_and(|a| *a != 0.0);
                });
            }
            // Colour adaptation also adjusts alpha. When nearly all the usable samples around the
            // hole share one coverage, the fill keeps that coverage (opaque or partial), so a soft
            // or anti-aliased edge does not make the fill see-through (#20157). Only the ring next
            // to the hole votes: a larger region of another opacity elsewhere in the sampling
            // window does not decide the hole's coverage. Without such a share the existing
            // synthesis stays. With no usable sample in the ring, the fill keeps the coverage only
            // when every usable sample shares it.
            let source_alpha = if deselect && plan.fmt.alpha {
                let CafPlan { rect, fmt, img, hole, source, .. } = &plan;
                let alpha = fmt.mode.color_channels();
                let ring = hole_ring(rect.width() as usize, rect.height() as usize, hole, ALPHA_RING);
                if source.iter().zip(&ring).any(|(allowed, near)| *allowed && *near) {
                    let samples = || {
                        source
                            .iter()
                            .zip(&ring)
                            .zip(img.chunks(fmt.channels().max(1)))
                            .filter_map(|((allowed, near), pixel)| (*allowed && *near).then(|| pixel.get(alpha).copied()).flatten())
                    };
                    // Boyer-Moore majority vote: the only value that can be shared by more than half,
                    // so the only one that can pass the stricter share below.
                    let (candidate, _) = samples().fold((None, 0usize), |(candidate, votes), sample| match candidate {
                        _ if votes == 0 => (Some(sample), 1),
                        Some(value) if value == sample => (candidate, votes + 1),
                        _ => (candidate, votes - 1),
                    });
                    // The ring must be nearly uniform: more than 7/8 of it shares the value. A
                    // one-pixel soft fringe along a side of the hole is under 1/9 of the usable
                    // ring, so it still keeps the coverage. A boundary between two opacities that
                    // crosses the hole gives the far side at least the ring's 8 px depth, which is
                    // at least 1/8 of the ring unless the hole is more than about three times as
                    // long as it is wide across that boundary; such a mixed ring keeps the
                    // existing synthesis, which copies samples from each side.
                    candidate.filter(|value| {
                        let (same, total) = samples().fold((0usize, 0usize), |(same, total), sample| (same + usize::from(sample == *value), total + 1));
                        value.is_finite() && same * 8 > total * 7
                    })
                } else {
                    let mut samples = source
                        .iter()
                        .zip(img.chunks(fmt.channels().max(1)))
                        .filter_map(|(allowed, pixel)| allowed.then(|| pixel.get(alpha).copied()).flatten());
                    samples.next().filter(|first| first.is_finite() && samples.all(|sample| sample == *first))
                }
            } else {
                None
            };
            // A fill model works first, on the window shrunk to its working size.
            let model_share = if plan.model.is_some() && plan.source.iter().any(|s| *s) { 0.7 } else { 0.05 };
            let guide = ctx.stage(0.0, model_share, label, |ctl| model_guide(&plan, ctl))?;
            if plan.model.is_some() {
                memory.note("model");
            }
            let CafPlan { layer, rect, fmt, img, layer_px, cover, hole, source, opts, output, model, .. } = plan;
            // Patches come only from the sampling area outside the fill area. With none (a
            // Rectangular `margin` of 0, a Custom area inside the selection or only transparency)
            // the fill would be black (#6532), so refuse instead. The workspace's preview builds
            // the same plan and may show an empty area while the Sampling Brush adds to it.
            if !source.iter().any(|s| *s) {
                // With the whole canvas to fill, Auto sampling has nothing left to sample, and the
                // fill does nothing, without an error or a history state (#14253).
                let canvas = doc.bounds();
                let whole_canvas = || hole.par_iter().filter(|h| **h).count() as u64 == u64::from(canvas.width()) * u64::from(canvas.height());
                if str_or(&p, "sampling", "auto") == "auto" && whole_canvas() {
                    return Ok(None);
                }
                return Err(bad(cmd, "nothing to sample from: the sampling area has no usable pixels outside the fill area"));
            }
            let (w, h) = (rect.width() as usize, rect.height() as usize);
            let n = fmt.channels();
            // The fill changes only the fill area: keep the selected pixels (with their coverage)
            // and their original values for the apply step, not a copy of their whole bounds (a
            // fill area along an image's borders has bounds as large as the image), and fill the
            // sampled pixels themselves.
            let (bx0, by0, bx1, by1) = mask_bounds(w, h, &hole);
            let selected: Vec<(usize, f32)> =
                (by0..by1).flat_map(|y| (bx0..bx1).map(move |x| y * w + x)).filter(|&i| cover[i] > 0.0).map(|i| (i, cover[i])).collect();
            drop(cover);
            let own = layer_px.as_deref().unwrap_or(&img);
            let original: Vec<f32> = selected.iter().flat_map(|&(i, _)| own[i * n..(i + 1) * n].iter().copied()).collect();
            ctx.check()?;
            let with = model.as_ref().zip(guide.as_ref());
            let mut filled =
                ctx.stage(model_share, 1.0, label, |ctl| caf_fill(w, h, &fmt, img, &hole, &source, &opts, with, ctl)).map_err(|_| EngineError::Cancelled)?;
            memory.note("filled");
            if let Some(alpha) = source_alpha {
                filled.par_chunks_mut(n.max(1)).zip(hole.par_iter()).for_each(|(pixel, selected)| {
                    if *selected && let Some(value) = pixel.get_mut(fmt.mode.color_channels()) {
                        *value = alpha;
                    }
                });
            }
            // Sampled from all layers: outside the fill area the window keeps the layer's pixels.
            if let Some(own) = layer_px {
                filled.par_chunks_mut(n.max(1)).zip(own.par_chunks(n.max(1))).zip(hole.par_iter()).for_each(|((f, o), h)| {
                    if !*h {
                        f.copy_from_slice(o);
                    }
                });
            }
            let ms = started.elapsed().as_millis() as u64;
            memory.note("copied back");
            Ok(Some((layer, rect, fmt, output, FilledWindow { filled, selected, original, bounds: (bx0, by0, bx1, by1), ms, method, memory, deselect })))
        },
        move |s, done| match done {
            Some((layer, rect, fmt, output, done)) => apply_content_aware_fill(s, label, layer, &output, fmt, rect, done),
            None => Ok(json!({"layer": id.0, "filled": 0})),
        },
    )
}

/// The fill model's fill of `plan`'s window, `None` for Classic (or when there is nothing to
/// sample from: the fill refuses that first). The window is shrunk by whole blocks to at most
/// [`MODEL_SIDE`] on its long side: each block the mean of its colours, to be filled where any of
/// it is. The same plan gives the same guide, so a preview and the fill after it run the model
/// once (the model crate keeps its last fill).
pub fn model_guide(plan: &CafPlan, ctl: &photocraft_raster::Interrupt) -> Result<Option<ModelGuide>> {
    use rayon::prelude::*;
    let Some(model) = &plan.model else { return Ok(None) };
    if !plan.source.iter().any(|s| *s) {
        return Ok(None);
    }
    let (w, h) = (plan.rect.width() as usize, plan.rect.height() as usize);
    let n = plan.fmt.channels();
    let side = plan.model.as_ref().map_or(MODEL_SIDE, |m| m.side);
    let f = w.max(h).div_ceil(side).max(1);
    let (gw, gh) = (w.div_ceil(f), h.div_ceil(f));
    let blocks: Vec<([u8; 3], bool)> = (0..gw * gh)
        .into_par_iter()
        .map(|j| {
            let (bx, by) = (j % gw, j / gw);
            let (mut sum, mut count, mut hole) = ([0.0f32; 3], 0.0f32, false);
            for y in by * f..((by + 1) * f).min(h) {
                for x in bx * f..((bx + 1) * f).min(w) {
                    let i = y * w + x;
                    let c = to_rgba(&plan.fmt, &plan.img[i * n..(i + 1) * n]);
                    for (s, v) in sum.iter_mut().zip(c) {
                        *s += v;
                    }
                    count += 1.0;
                    hole |= plan.hole[i];
                }
            }
            (sum.map(|s| ((s / count.max(1.0)).clamp(0.0, 1.0) * 255.0).round() as u8), hole)
        })
        .collect();
    if ctl.cancelled() {
        return Err(EngineError::Cancelled);
    }
    let rgb: Vec<u8> = blocks.iter().flat_map(|(c, _)| *c).collect();
    let hole: Vec<bool> = blocks.iter().map(|(_, h)| *h).collect();
    let filled = run_model_kept(&model.method, gw, gh, &rgb, &hole, ctl)?;
    Ok(Some(ModelGuide { w: gw, h: gh, rgb: filled }))
}

/// What a model fill is keyed by: the model and exactly what it was given.
pub(super) fn model_key(method: &str, w: usize, h: usize, rgb: &[u8], hole: &[bool]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut k = std::collections::hash_map::DefaultHasher::new();
    (method, w, h, rgb, hole).hash(&mut k);
    k.finish()
}

/// [`run_model`], keeping the last fill: filling the same selection again with other settings (or the probe's many
/// ways) runs the model once.
fn run_model_kept(method: &str, w: usize, h: usize, rgb: &[u8], hole: &[bool], ctl: &photocraft_raster::Interrupt) -> Result<Vec<u8>> {
    static LAST: std::sync::Mutex<Option<(u64, Vec<u8>)>> = std::sync::Mutex::new(None);
    let key = model_key(method, w, h, rgb, hole);
    if let Some((_, filled)) = LAST.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().filter(|(k, _)| *k == key) {
        return Ok(filled.clone());
    }
    let filled = run_model(method, w, h, rgb, hole, ctl)?;
    *LAST.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some((key, filled.clone()));
    Ok(filled)
}

/// A model's name for messages.
fn model_label(method: &str) -> &'static str {
    match method {
        "migan" => "MI-GAN",
        "mix" => "LaMa + MI-GAN",
        _ => "LaMa",
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_model(method: &str, w: usize, h: usize, rgb: &[u8], hole: &[bool], ctl: &photocraft_raster::Interrupt) -> Result<Vec<u8>> {
    use photocraft_inpaint_models::{Error, Model, Picture, fill};
    let model = Model::parse(method).ok_or_else(|| EngineError::Other(format!("unknown fill model `{method}`")))?;
    fill(model, &Picture { w, h, rgb, hole }, ctl).map_err(|e| match e {
        Error::Cancelled => EngineError::Cancelled,
        e => EngineError::Other(format!("{}: {e}", model_label(method))),
    })
}

#[cfg(target_arch = "wasm32")]
fn run_model(method: &str, _: usize, _: usize, _: &[u8], _: &[bool], _: &photocraft_raster::Interrupt) -> Result<Vec<u8>> {
    Err(EngineError::Other(format!("{}: fill models are not available in the browser", model_label(method))))
}

/// `img` (`w × h` in `fmt`) filled where `hole` from `source`: Classic (PatchMatch), or with a
/// model's fill (`guide`, at its working size, scaled up), either guiding PatchMatch
/// (`FillModel::detail`) or taken as it is.
#[allow(clippy::too_many_arguments)]
pub fn caf_fill(
    w: usize,
    h: usize,
    fmt: &PixelFormat,
    img: Vec<f32>,
    hole: &[bool],
    source: &[bool],
    opts: &photocraft_algo::content_aware::FillOptions,
    model: Option<(&FillModel, &ModelGuide)>,
    ctl: &photocraft_raster::Interrupt,
) -> std::result::Result<Vec<f32>, photocraft_raster::Cancelled> {
    let n = fmt.channels();
    let cc = fmt.mode.color_channels();
    // A nearby fill's levels meet the picture's all round (a panorama's drift, vignetting).
    let levels = |mut out: Vec<f32>| {
        if opts.nearby {
            photocraft_algo::inpaint::seamless_levels(&mut out, hole, w, h, n, cc);
        }
        out
    };
    let Some((model, guide)) = model else {
        // A nearby fill (Classic + Depth) goes a piece at a time, each from around itself, with
        // PHOTOCRAFT_CAF_PIECES set (to compare against the fill of the whole hole at once).
        if opts.nearby && std::env::var_os("PHOTOCRAFT_CAF_PIECES").is_some() {
            return photocraft_algo::content_aware::fill_in_pieces(w, h, n, img, hole, source, opts, ctl).map(levels);
        }
        return photocraft_algo::content_aware::fill_owned(w, h, n, img, hole, source, opts, ctl).map(levels);
    };
    let mut g = guide_at(fmt, &img, (w, h), hole, guide);
    // The model's fill in the photo's tones around it, region by region (32 of the model's px):
    // a lighter, flatter fill guided the matching to light, smooth pieces and came out hazy.
    let scale = w as f32 / guide.w.max(1) as f32;
    photocraft_algo::inpaint::match_guide_tones(w, h, n, fmt.mode.color_channels(), &mut g, hole, (32.0 * scale).round() as usize);
    if model.even {
        photocraft_algo::inpaint::even_to_edge(&mut g, &img, hole, w, h, n, cc);
    }
    ctl.check()?;
    if model.detail {
        // Copying at the same depth, the depth is measured from the horizon as the model laid it
        // out: where the hole cuts a ridge, the line runs on with the model's ridge. Found with the
        // hole left out (the plan's), it ran straight across and the fill dropped the ridge.
        let through;
        let opts = if opts.same_depth {
            through = photocraft_algo::content_aware::FillOptions {
                horizon: photocraft_algo::inpaint::find_horizon_through(&img, hole, &g, w, h, n, cc).or_else(|| opts.horizon.clone()),
                ..opts.clone()
            };
            &through
        } else {
            opts
        };
        let out = photocraft_algo::content_aware::fill_guided_owned(w, h, n, img, hole, source, &g, scale, opts, ctl)?;
        ctl.check()?;
        return Ok(levels(out));
    }
    let mut img = img;
    for (i, hh) in hole.iter().enumerate() {
        if *hh {
            img[i * n..(i + 1) * n].copy_from_slice(&g[i * n..(i + 1) * n]);
        }
    }
    ctl.check()?;
    Ok(img)
}

/// `guide` scaled to `w × h` (bilinear) in `fmt`, opaque, over the hole; `img` elsewhere.
fn guide_at(fmt: &PixelFormat, img: &[f32], (w, h): (usize, usize), hole: &[bool], guide: &ModelGuide) -> Vec<f32> {
    use rayon::prelude::*;
    let n = fmt.channels();
    let (gw, gh) = (guide.w.max(1), guide.h.max(1));
    let at = |x: usize, y: usize, c: usize| f32::from(guide.rgb[(y * gw + x) * 3 + c]) / 255.0;
    let mut out = img.to_vec();
    out.par_chunks_mut((w * n).max(1)).enumerate().for_each(|(y, row)| {
        let fy = ((y as f32 + 0.5) * gh as f32 / h as f32 - 0.5).clamp(0.0, (gh - 1) as f32);
        let (y0, ty) = (fy.floor() as usize, fy - fy.floor());
        let y1 = (y0 + 1).min(gh - 1);
        for x in 0..w {
            if !hole[y * w + x] {
                continue;
            }
            let fx = ((x as f32 + 0.5) * gw as f32 / w as f32 - 0.5).clamp(0.0, (gw - 1) as f32);
            let (x0, tx) = (fx.floor() as usize, fx - fx.floor());
            let x1 = (x0 + 1).min(gw - 1);
            let c = |c: usize| (at(x0, y0, c) * (1.0 - tx) + at(x1, y0, c) * tx) * (1.0 - ty) + (at(x0, y1, c) * (1.0 - tx) + at(x1, y1, c) * tx) * ty;
            let mut enc = [0.0f32; 8];
            from_rgba_into(fmt, [c(0), c(1), c(2), 1.0], &mut enc);
            row[x * n..(x + 1) * n].copy_from_slice(&enc[..n]);
        }
    });
    out
}

/// A Content-Aware Fill's result for its apply step: the filled window (the same as the
/// original outside the selected pixels), the selected pixels (window index and coverage, in
/// raster order) with their original values, the bounds of the selected pixels (in window
/// coordinates) and how long the fill took.
struct FilledWindow {
    filled: Vec<f32>,
    selected: Vec<(usize, f32)>,
    original: Vec<f32>,
    bounds: (usize, usize, usize, usize),
    ms: u64,
    /// The fill's `method`, for the log.
    method: String,
    memory: Memory,
    /// Delete and Fill Selection: the selection goes with the fill, in the same step.
    deselect: bool,
}

/// The process's memory at each stage of a fill, for the log: a whole-image fill grew the
/// process by about 12 GB, and which stage holds it decides what to shrink. Linux only (read
/// from `/proc`); elsewhere nothing is noted.
struct Memory {
    /// `(stage, MB now, MB at the most since the fill started)`.
    stages: Vec<(&'static str, u64, u64)>,
}

impl Memory {
    /// Starts counting: the process's peak is reset (where the kernel allows it) so each stage's
    /// peak is this fill's.
    fn start() -> Self {
        #[cfg(target_os = "linux")]
        let _ = std::fs::write("/proc/self/clear_refs", "5");
        let mut m = Memory { stages: Vec::new() };
        m.note("start");
        m
    }

    fn note(&mut self, stage: &'static str) {
        if let Some((now, peak)) = process_memory_mb() {
            self.stages.push((stage, now, peak));
        }
    }

    fn json(&self) -> Value {
        Value::Array(self.stages.iter().map(|(stage, mb, peak)| json!({"stage": stage, "mb": mb, "peakMb": peak})).collect())
    }
}

/// The process's resident memory and its peak, in MB.
#[cfg(target_os = "linux")]
fn process_memory_mb() -> Option<(u64, u64)> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb = |key: &str| status.lines().find(|l| l.starts_with(key))?.split_whitespace().nth(1)?.parse::<u64>().ok();
    Some((kb("VmRSS:")? / 1024, kb("VmHWM:")? / 1024))
}

#[cfg(not(target_os = "linux"))]
fn process_memory_mb() -> Option<(u64, u64)> {
    None
}

/// How far around the hole, in pixels, the samples that decide a Delete and Fill's coverage lie.
const ALPHA_RING: usize = 8;

/// The pixels within `r` pixels (horizontally and vertically) of a pixel of `m`, a `w` x `h` mask.
fn hole_ring(w: usize, h: usize, m: &[bool], r: usize) -> Vec<bool> {
    // Within `r` of any set entry of `line`: a running count of set entries over the window.
    fn dilate(line: impl Iterator<Item = bool>, n: usize, r: usize) -> Vec<bool> {
        let set: Vec<bool> = line.collect();
        let mut prefix = vec![0usize; n + 1];
        for (i, v) in set.iter().enumerate() {
            prefix[i + 1] = prefix[i] + usize::from(*v);
        }
        (0..n).map(|i| prefix[(i + r + 1).min(n)] > prefix[i.saturating_sub(r)]).collect()
    }
    if w == 0 || h == 0 || m.len() < w * h {
        return vec![false; m.len()];
    }
    let rows: Vec<bool> = (0..h).flat_map(|y| dilate(m[y * w..(y + 1) * w].iter().copied(), w, r)).collect();
    let mut out = vec![false; w * h];
    for x in 0..w {
        for (y, near) in dilate((0..h).map(|y| rows[y * w + x]), h, r).into_iter().enumerate() {
            out[y * w + x] = near;
        }
    }
    out
}

/// Bounds `(x0, y0, x1, y1)` of the set cells of a `w × h` mask (all zero when there are none).
fn mask_bounds(w: usize, h: usize, m: &[bool]) -> (usize, usize, usize, usize) {
    use rayon::prelude::*;
    if w == 0 {
        return (0, 0, 0, 0);
    }
    let rows: Vec<Option<(usize, usize)>> =
        m.par_chunks(w).take(h).map(|row| Some((row.iter().position(|v| *v)?, row.iter().rposition(|v| *v)? + 1))).collect();
    let mut b: Option<(usize, usize, usize, usize)> = None;
    for (y, span) in rows.into_iter().enumerate() {
        if let Some((x0, x1)) = span {
            b = Some(b.map_or((x0, y, x1, y + 1), |(bx0, by0, bx1, _)| (bx0.min(x0), by0, bx1.max(x1), y + 1)));
        }
    }
    b.unwrap_or((0, 0, 0, 0))
}

/// Write a Content-Aware Fill result (the job's apply step): into the layer, a new layer or a
/// duplicate, as one undo step.
/// One pixel of the fill (`filled`) blended over the layer's `original` by the selection's coverage
/// `c`; with `keep_alpha` (transparency locked) the original alpha stays. With transparency the
/// colours mix as much as each side is there (straight alpha): a partly selected pixel at a
/// panorama's empty edge (a selection loaded from transparency is soft there) took the colour of
/// the transparent pixel under it, often black, and the fill came out darker over its last several
/// px before the picture, a dark line along the edge.
fn blend_by_coverage(fmt: &PixelFormat, keep_alpha: bool, filled: &mut [f32], original: &[f32], c: f32) {
    let a = fmt.mode.color_channels();
    if fmt.alpha && !keep_alpha && a < filled.len() {
        let (wo, wf) = (original[a].clamp(0.0, 1.0) * (1.0 - c), filled[a].clamp(0.0, 1.0) * c);
        let out = wo + wf;
        for (f, &o) in filled[..a].iter_mut().zip(original) {
            // Where only one side is there, its colour as it is: mixed by weight, a translucent
            // fill's colour came back a rounding step off (`f * wf / wf`).
            *f = if wo == 0.0 && wf > 0.0 {
                *f
            } else if wf == 0.0 && wo > 0.0 {
                o
            } else if out > 0.0 {
                (o * wo + *f * wf) / out
            } else {
                o + (*f - o) * c
            };
        }
        filled[a] = out;
        for (f, &o) in filled[a + 1..].iter_mut().zip(&original[a + 1..]) {
            *f = o + (*f - o) * c;
        }
        return;
    }
    for (ch, (f, &o)) in filled.iter_mut().zip(original).enumerate() {
        *f = if keep_alpha && ch == a { o } else { o + (*f - o) * c };
    }
}

#[cfg(test)]
mod blend_tests {
    use super::blend_by_coverage;
    use photocraft_color::{ColorMode, PixelFormat, SampleType};

    const RGBA: PixelFormat = PixelFormat { mode: ColorMode::Rgb, sample: SampleType::F32, alpha: true };

    /// Half selected over a transparent black pixel, the fill keeps its own colour and takes half
    /// the opacity: the transparent pixel's black doesn't darken it.
    #[test]
    fn a_partly_selected_transparent_pixel_takes_the_fills_colour_not_black() {
        let mut px = [0.4, 0.5, 0.7, 1.0];
        blend_by_coverage(&RGBA, false, &mut px, &[0.0, 0.0, 0.0, 0.0], 0.5);
        assert_eq!(px, [0.4, 0.5, 0.7, 0.5]);
    }

    /// Over an opaque pixel the blend is the plain mix by coverage, as before.
    #[test]
    fn over_an_opaque_pixel_the_fill_mixes_by_coverage() {
        let mut px = [0.4, 0.6, 0.8, 1.0];
        blend_by_coverage(&RGBA, false, &mut px, &[0.0, 0.2, 0.4, 1.0], 0.25);
        for (v, want) in px.iter().zip([0.1, 0.3, 0.5, 1.0]) {
            assert!((v - want).abs() < 1e-6, "{px:?}");
        }
    }

    /// Fully selected, a translucent fill's colour is kept exactly: only the fill is there, so
    /// nothing is mixed (weighing it by its own alpha and dividing back came out a rounding step
    /// off).
    #[test]
    fn a_fully_selected_translucent_fill_keeps_its_colour_exactly() {
        let mut px = [0.2, 0.4, 0.6, 0.01];
        blend_by_coverage(&RGBA, false, &mut px, &[0.0, 0.0, 0.0, 0.0], 1.0);
        assert_eq!(px, [0.2, 0.4, 0.6, 0.01]);
        let mut over = [0.2, 0.4, 0.6, 0.01];
        blend_by_coverage(&RGBA, false, &mut over, &[0.9, 0.9, 0.9, 1.0], 1.0);
        assert_eq!(over, [0.2, 0.4, 0.6, 0.01]);
    }

    /// With transparency locked the original alpha stays and the colours mix by coverage.
    #[test]
    fn locked_transparency_keeps_the_original_alpha() {
        let mut px = [1.0, 1.0, 1.0, 1.0];
        blend_by_coverage(&RGBA, true, &mut px, &[0.0, 0.0, 0.0, 0.3], 0.5);
        assert_eq!(px, [0.5, 0.5, 0.5, 0.3]);
    }
}

fn apply_content_aware_fill(s: &mut Session, label: &str, id: LayerId, output: &str, fmt: PixelFormat, window: Rect, done: FilledWindow) -> Result<Value> {
    let n = fmt.channels();
    let (w, h) = (window.width() as usize, window.height() as usize);
    let FilledWindow { mut filled, selected, original, bounds: (bx0, by0, bx1, by1), ms, method, mut memory, deselect } = done;
    let n_hole = selected.len();
    let layer = s.edit(label, |doc, active| {
        let target = match output {
            "new" => {
                let source_name = doc.layer(id).ok_or(EngineError::NoLayer(id))?.name.clone();
                let mut l = Layer::raster(doc.copy_name(&source_name), PixelFormat { alpha: true, ..fmt });
                let mut px = vec![0.0f32; w * h * n.max(1)];
                let lf = l.surface().map(|s| s.format()).unwrap_or(fmt);
                let ln = lf.channels();
                px.resize(w * h * ln, 0.0);
                for &(i, c) in &selected {
                    let rgba = to_rgba(&fmt, &filled[i * n..(i + 1) * n]);
                    let mut enc = [0.0f32; 8];
                    from_rgba_into(&lf, [rgba[0], rgba[1], rgba[2], rgba[3] * c], &mut enc);
                    px[i * ln..(i + 1) * ln].copy_from_slice(&enc[..ln]);
                }
                if let Some(s) = l.surface_mut() {
                    s.write_region(window, &px);
                    s.prune();
                }
                let nid = crate::layer_place::insert_new(doc, Some(id), l, crate::layer_place::Place::Above);
                *active = Some(nid);
                return Ok(nid);
            }
            "duplicate" => {
                let mut dup = doc.layer(id).ok_or(EngineError::NoLayer(id))?.duplicate();
                dup.name = doc.copy_name(&dup.name);
                let nid = doc.insert_above(Some(id), dup);
                *active = Some(nid);
                nid
            }
            _ => id,
        };
        let keep_alpha = deselect && fmt.alpha && doc.effective_locks(target).transparency;
        let surf = writable_surface(doc, target)?;
        // The fill blended in by the coverage (elsewhere it is the original).
        for (k, &(i, c)) in selected.iter().enumerate() {
            blend_by_coverage(&fmt, keep_alpha, &mut filled[i * n..(i + 1) * n], &original[k * n..(k + 1) * n], c);
        }
        surf.write_region(window, &filled);
        if deselect {
            // Pixels and selection belong to the same History transaction, including undo.
            doc.selection = None;
        }
        Ok(target)
    })?;
    memory.note("written");
    Ok(json!({
        "layer": layer.0,
        "filled": n_hole,
        "window": [window.x0, window.y0, window.width(), window.height()],
        "fillBounds": [bx0, by0, bx1.saturating_sub(bx0), by1.saturating_sub(by0)],
        "ms": ms,
        "method": method,
        "memory": memory.json(),
    }))
}

#[cfg(test)]
#[path = "delete_and_fill_result_tests.rs"]
mod delete_and_fill_result_tests;

#[cfg(test)]
#[path = "lasso_options_tests.rs"]
mod lasso_options_tests;
