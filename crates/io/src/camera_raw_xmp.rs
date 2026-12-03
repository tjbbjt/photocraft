//! Camera Raw Filter › Save Settings… / Load Settings… (#4274): Adobe Camera Raw settings files
//! (`.xmp`), the `crs:` namespace (`http://ns.adobe.com/camera-raw-settings/1.0/`) on an
//! `x:xmpmeta/rdf:RDF/rdf:Description`, as attributes or as child elements.
//!
//! Loading applies only the settings the file holds, over the current ones, as Camera Raw's
//! Load Settings does; settings PhotoCraft has no control for (lens corrections, geometry,
//! defringe, …) are ignored and named in the report. The same reader fills the dialog from a
//! raw file's sidecar (`IMG_0001.xmp` beside `IMG_0001.CR2`), and the writer keeps it. Saving writes every supported
//! control, so loading the file in Photoshop reproduces the dialog.
//!
//! White balance: a Camera Raw Filter on a rendered image uses the relative
//! `IncrementalTemperature` / `IncrementalTint` (−100..=100), which are PhotoCraft's Temperature
//! and Tint. The absolute `Temperature` (kelvin) / `Tint` of raw-file settings have no
//! counterpart and are ignored.
//!
//! Crop (#9985): `crs:HasCrop="True"` with `crs:CropTop` / `CropLeft` / `CropBottom` /
//! `CropRight`, fractions of the developed frame in the raw's stored orientation (before its
//! Orientation tag turns it upright), is read into [`LoadReport::crop`]; the raw open crops the
//! document with it ([`crate::raw::RawTuning::crop`]). The settings have no crop (Camera Raw
//! Filter has none). Without `HasCrop`, or with `HasCrop="False"`, the crop keys are stale and
//! mean nothing. A straightened crop (`CropAngle` other than 0) isn't applied.
//!
//! Point Color has no `crs:` setting PhotoCraft writes: its samples are kept in PhotoCraft's own
//! namespace ([`PC_NS`]) as `pcrd:PointColors`, each sample eight numbers (the colour's red, green
//! and blue, 0 to 1, then its hue, saturation and luminance shifts, variance and range), samples
//! separated by `;`. Other applications leave it alone or drop it.

use craft::imaging::raw::{MAX_POINT_COLORS, PointColorSample, VignetteStyle};
pub use craft_crs::{CROP_KEYS, CRS_NS, Crop, MAX_XMP_BYTES};
use craft_crs::{CropState, Settings, Value, number, points, signed, toolkit};
use photocraft_algo::camera_raw::{CameraRaw, validate_curve};

type Field = fn(&mut CameraRaw) -> &mut f32;

/// `crs:` scalar name, PhotoCraft field, and the slider range values are clamped to.
const SCALARS: &[(&str, Field, f32, f32)] = &[
    ("IncrementalTemperature", |p| &mut p.temperature, -100.0, 100.0),
    ("IncrementalTint", |p| &mut p.tint, -100.0, 100.0),
    ("Exposure2012", |p| &mut p.exposure, -5.0, 5.0),
    ("Contrast2012", |p| &mut p.contrast, -100.0, 100.0),
    ("Highlights2012", |p| &mut p.highlights, -100.0, 100.0),
    ("Shadows2012", |p| &mut p.shadows, -100.0, 100.0),
    ("Whites2012", |p| &mut p.whites, -100.0, 100.0),
    ("Blacks2012", |p| &mut p.blacks, -100.0, 100.0),
    ("Texture", |p| &mut p.texture, -100.0, 100.0),
    ("Clarity2012", |p| &mut p.clarity, -100.0, 100.0),
    ("Dehaze", |p| &mut p.dehaze, -100.0, 100.0),
    ("Vibrance", |p| &mut p.vibrance, -100.0, 100.0),
    ("Saturation", |p| &mut p.saturation, -100.0, 100.0),
    ("ParametricShadows", |p| &mut p.curve_shadows, -100.0, 100.0),
    ("ParametricDarks", |p| &mut p.curve_darks, -100.0, 100.0),
    ("ParametricLights", |p| &mut p.curve_lights, -100.0, 100.0),
    ("ParametricHighlights", |p| &mut p.curve_highlights, -100.0, 100.0),
    ("ParametricShadowSplit", |p| &mut p.curve_splits[0], 0.0, 100.0),
    ("ParametricMidtoneSplit", |p| &mut p.curve_splits[1], 0.0, 100.0),
    ("ParametricHighlightSplit", |p| &mut p.curve_splits[2], 0.0, 100.0),
    ("HueAdjustmentRed", |p| &mut p.hsl_hue[0], -100.0, 100.0),
    ("HueAdjustmentOrange", |p| &mut p.hsl_hue[1], -100.0, 100.0),
    ("HueAdjustmentYellow", |p| &mut p.hsl_hue[2], -100.0, 100.0),
    ("HueAdjustmentGreen", |p| &mut p.hsl_hue[3], -100.0, 100.0),
    ("HueAdjustmentAqua", |p| &mut p.hsl_hue[4], -100.0, 100.0),
    ("HueAdjustmentBlue", |p| &mut p.hsl_hue[5], -100.0, 100.0),
    ("HueAdjustmentPurple", |p| &mut p.hsl_hue[6], -100.0, 100.0),
    ("HueAdjustmentMagenta", |p| &mut p.hsl_hue[7], -100.0, 100.0),
    ("SaturationAdjustmentRed", |p| &mut p.hsl_sat[0], -100.0, 100.0),
    ("SaturationAdjustmentOrange", |p| &mut p.hsl_sat[1], -100.0, 100.0),
    ("SaturationAdjustmentYellow", |p| &mut p.hsl_sat[2], -100.0, 100.0),
    ("SaturationAdjustmentGreen", |p| &mut p.hsl_sat[3], -100.0, 100.0),
    ("SaturationAdjustmentAqua", |p| &mut p.hsl_sat[4], -100.0, 100.0),
    ("SaturationAdjustmentBlue", |p| &mut p.hsl_sat[5], -100.0, 100.0),
    ("SaturationAdjustmentPurple", |p| &mut p.hsl_sat[6], -100.0, 100.0),
    ("SaturationAdjustmentMagenta", |p| &mut p.hsl_sat[7], -100.0, 100.0),
    ("LuminanceAdjustmentRed", |p| &mut p.hsl_lum[0], -100.0, 100.0),
    ("LuminanceAdjustmentOrange", |p| &mut p.hsl_lum[1], -100.0, 100.0),
    ("LuminanceAdjustmentYellow", |p| &mut p.hsl_lum[2], -100.0, 100.0),
    ("LuminanceAdjustmentGreen", |p| &mut p.hsl_lum[3], -100.0, 100.0),
    ("LuminanceAdjustmentAqua", |p| &mut p.hsl_lum[4], -100.0, 100.0),
    ("LuminanceAdjustmentBlue", |p| &mut p.hsl_lum[5], -100.0, 100.0),
    ("LuminanceAdjustmentPurple", |p| &mut p.hsl_lum[6], -100.0, 100.0),
    ("LuminanceAdjustmentMagenta", |p| &mut p.hsl_lum[7], -100.0, 100.0),
    // Color Grading keeps the split-toning names for the shadow and highlight wheels' hue and
    // saturation, and the balance.
    ("SplitToningShadowHue", |p| &mut p.grade_shadows.hue, 0.0, 360.0),
    ("SplitToningShadowSaturation", |p| &mut p.grade_shadows.sat, 0.0, 100.0),
    ("ColorGradeShadowLum", |p| &mut p.grade_shadows.lum, -100.0, 100.0),
    ("ColorGradeMidtoneHue", |p| &mut p.grade_midtones.hue, 0.0, 360.0),
    ("ColorGradeMidtoneSat", |p| &mut p.grade_midtones.sat, 0.0, 100.0),
    ("ColorGradeMidtoneLum", |p| &mut p.grade_midtones.lum, -100.0, 100.0),
    ("SplitToningHighlightHue", |p| &mut p.grade_highlights.hue, 0.0, 360.0),
    ("SplitToningHighlightSaturation", |p| &mut p.grade_highlights.sat, 0.0, 100.0),
    ("ColorGradeHighlightLum", |p| &mut p.grade_highlights.lum, -100.0, 100.0),
    ("ColorGradeGlobalHue", |p| &mut p.grade_global.hue, 0.0, 360.0),
    ("ColorGradeGlobalSat", |p| &mut p.grade_global.sat, 0.0, 100.0),
    ("ColorGradeGlobalLum", |p| &mut p.grade_global.lum, -100.0, 100.0),
    ("ColorGradeBlending", |p| &mut p.grade_blending, 0.0, 100.0),
    ("SplitToningBalance", |p| &mut p.grade_balance, -100.0, 100.0),
    ("Sharpness", |p| &mut p.sharpen_amount, 0.0, 150.0),
    ("SharpenRadius", |p| &mut p.sharpen_radius, 0.5, 3.0),
    ("SharpenDetail", |p| &mut p.sharpen_detail, 0.0, 100.0),
    ("SharpenEdgeMasking", |p| &mut p.sharpen_masking, 0.0, 100.0),
    ("LuminanceSmoothing", |p| &mut p.noise_luminance, 0.0, 100.0),
    ("LuminanceNoiseReductionDetail", |p| &mut p.noise_luminance_detail, 0.0, 100.0),
    ("ColorNoiseReduction", |p| &mut p.noise_color, 0.0, 100.0),
    ("ColorNoiseReductionDetail", |p| &mut p.noise_color_detail, 0.0, 100.0),
    ("LuminanceNoiseReductionContrast", |p| &mut p.noise_luminance_contrast, 0.0, 100.0),
    ("ColorNoiseReductionSmoothness", |p| &mut p.noise_color_smoothness, 0.0, 100.0),
    ("GrainAmount", |p| &mut p.grain_amount, 0.0, 100.0),
    ("GrainSize", |p| &mut p.grain_size, 0.0, 100.0),
    ("GrainFrequency", |p| &mut p.grain_roughness, 0.0, 100.0),
    ("PostCropVignetteAmount", |p| &mut p.vignette_amount, -100.0, 100.0),
    ("PostCropVignetteMidpoint", |p| &mut p.vignette_midpoint, 0.0, 100.0),
    ("PostCropVignetteRoundness", |p| &mut p.vignette_roundness, -100.0, 100.0),
    ("PostCropVignetteFeather", |p| &mut p.vignette_feather, 0.0, 100.0),
    ("PostCropVignetteHighlightContrast", |p| &mut p.vignette_highlights, 0.0, 100.0),
    // Calibration
    ("ShadowTint", |p| &mut p.shadow_tint, -100.0, 100.0),
    ("RedHue", |p| &mut p.calibration_hue[0], -100.0, 100.0),
    ("RedSaturation", |p| &mut p.calibration_sat[0], -100.0, 100.0),
    ("GreenHue", |p| &mut p.calibration_hue[1], -100.0, 100.0),
    ("GreenSaturation", |p| &mut p.calibration_sat[1], -100.0, 100.0),
    ("BlueHue", |p| &mut p.calibration_hue[2], -100.0, 100.0),
    ("BlueSaturation", |p| &mut p.calibration_sat[2], -100.0, 100.0),
    ("GrayMixerRed", |p| &mut p.gray_mix[0], -100.0, 100.0),
    ("GrayMixerOrange", |p| &mut p.gray_mix[1], -100.0, 100.0),
    ("GrayMixerYellow", |p| &mut p.gray_mix[2], -100.0, 100.0),
    ("GrayMixerGreen", |p| &mut p.gray_mix[3], -100.0, 100.0),
    ("GrayMixerAqua", |p| &mut p.gray_mix[4], -100.0, 100.0),
    ("GrayMixerBlue", |p| &mut p.gray_mix[5], -100.0, 100.0),
    ("GrayMixerPurple", |p| &mut p.gray_mix[6], -100.0, 100.0),
    ("GrayMixerMagenta", |p| &mut p.gray_mix[7], -100.0, 100.0),
];

type Curve = fn(&mut CameraRaw) -> &mut Vec<[f32; 2]>;
const CURVES: &[(&str, Curve)] = &[
    ("ToneCurvePV2012", |p| &mut p.point_curve),
    ("ToneCurvePV2012Red", |p| &mut p.point_curve_red),
    ("ToneCurvePV2012Green", |p| &mut p.point_curve_green),
    ("ToneCurvePV2012Blue", |p| &mut p.point_curve_blue),
];

const STYLES: &[(&str, VignetteStyle)] = &[("1", VignetteStyle::HighlightPriority), ("2", VignetteStyle::ColorPriority), ("3", VignetteStyle::PaintOverlay)];

/// Bookkeeping fields Camera Raw writes that carry no setting.
const METADATA: &[&str] = &[
    "Version",
    "ProcessVersion",
    "HasSettings",
    "WhiteBalance",
    "ToneCurveName2012",
    "CameraProfile",
    "PresetType",
    "UUID",
    "SupportsAmount",
    "SupportsColor",
    "SupportsMonochrome",
    "SupportsHighDynamicRange",
    "SupportsNormalDynamicRange",
    "SupportsSceneReferred",
    "SupportsOutputReferred",
    "CameraModelRestriction",
    "Copyright",
    "ContactInfo",
    "Name",
    "ShortName",
    "SortName",
    "Group",
    "Description",
    // The raw file the sidecar belongs to (Lightroom and Camera Raw name it).
    "RawFileName",
];

/// What [`load`] applied.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LoadReport {
    /// How many settings were applied (a crop counts as one).
    pub applied: usize,
    /// `crs:` settings without a PhotoCraft control (set to something other than their neutral
    /// value), or with an unusable value, in file order; then the keys of a crop that isn't
    /// applied (straightened, unreadable or empty).
    pub ignored: Vec<String>,
    /// The file's crop, when it has one that isn't the whole frame. The settings hold no crop,
    /// so the caller applies it (a raw open crops the document) or reports it.
    pub crop: Option<Crop>,
}

/// `"0, 0"` items of an `rdf:Seq` → curve points.
fn curve(items: &[String]) -> Option<Vec<[f32; 2]>> {
    let mut pts = points(items)?;
    validate_curve(&pts).ok()?;
    // Camera Raw's linear curve is the identity's two end points; PhotoCraft's is empty.
    if pts == [[0.0, 0.0], [255.0, 255.0]] {
        pts.clear();
    }
    Some(pts)
}

/// An unsupported setting at its neutral value changes nothing, so it isn't reported: zero,
/// `False`, and the few neutral values that aren't zero.
fn neutral(name: &str, value: &str) -> bool {
    let v = value.trim();
    if v.eq_ignore_ascii_case("false") || number(v) == Some(0.0) {
        return true;
    }
    match name {
        "GrainSeed" => true,
        "VignetteMidpoint" => number(v) == Some(50.0),
        "PerspectiveScale" => number(v) == Some(100.0),
        _ => name.starts_with("Defringe") && name.contains("Hue"),
    }
}

fn apply_text(params: &mut CameraRaw, report: &mut LoadReport, name: &str, value: &str) {
    if name == "HasCrop" || CROP_KEYS.contains(&name) {
        return;
    }
    if let Some((_, field, lo, hi)) = SCALARS.iter().find(|(n, ..)| *n == name) {
        match number(value) {
            Some(v) => {
                *field(params) = v.clamp(*lo, *hi);
                report.applied += 1;
            }
            None => report.ignored.push(name.to_string()),
        }
    } else if name == "ConvertToGrayscale" {
        match value.trim() {
            v if v.eq_ignore_ascii_case("true") => {
                params.convert_to_grayscale = true;
                report.applied += 1;
            }
            v if v.eq_ignore_ascii_case("false") => params.convert_to_grayscale = false,
            _ => report.ignored.push(name.to_string()),
        }
    } else if name == "PostCropVignetteStyle" {
        match STYLES.iter().find(|(n, _)| *n == value.trim()) {
            Some((_, style)) => {
                params.vignette_style = *style;
                report.applied += 1;
            }
            None => report.ignored.push(name.to_string()),
        }
    } else if !METADATA.contains(&name) && !neutral(name, value) {
        report.ignored.push(name.to_string());
    }
}

/// Apply a Camera Raw settings file over `params`. Fails on input that isn't XMP or holds no
/// Camera Raw settings; never panics on malformed input.
pub fn load(params: &mut CameraRaw, bytes: &[u8]) -> Result<LoadReport, String> {
    let settings = Settings::parse(bytes).map_err(|e| e.to_string())?;
    let mut next = params.clone();
    let mut report = LoadReport::default();
    for (name, val) in &settings.entries {
        if let Some((_, field)) = CURVES.iter().find(|(n, _)| *n == name.as_str()) {
            match val {
                Value::Seq(items) => match curve(items) {
                    Some(pts) => {
                        *field(&mut next) = pts;
                        report.applied += 1;
                    }
                    None => report.ignored.push(name.clone()),
                },
                _ => report.ignored.push(name.clone()),
            }
        } else {
            match val {
                Value::Text(t) => apply_text(&mut next, &mut report, name, t),
                Value::Seq(_) | Value::Structured(_) => {
                    if !METADATA.contains(&name.as_str()) {
                        report.ignored.push(name.clone());
                    }
                }
            }
        }
    }
    if let Some(points) = std::str::from_utf8(bytes).ok().and_then(point_colors) {
        next.point_colors = points;
        report.applied += 1;
    }
    if std::str::from_utf8(bytes).is_ok_and(|text| read_geometry(text, &mut next)) {
        report.applied += 1;
    }
    if std::str::from_utf8(bytes).is_ok_and(|text| read_develop(text, &mut next)) {
        report.applied += 1;
    }
    match settings.crop() {
        CropState::None => {}
        CropState::Crop(c) => {
            report.crop = Some(c);
            report.applied += 1;
        }
        CropState::Unusable(keys) => {
            report.ignored.extend(keys.into_iter().map(str::to_string));
        }
    }
    *params = next;
    Ok(report)
}

/// The XMP toolkit [`save`] names on `x:xmpmeta`.
const TOOLKIT: &str = "PhotoCraft";

/// Did [`save`] write this file? True when its `x:xmpmeta` names PhotoCraft as the toolkit
/// (`x:xmptk`). Lightroom, Bridge and Camera Raw put their own toolkit there when they write a
/// file, so a sidecar another application touched since reads false. Never panics.
pub fn is_photocraft_xmp(bytes: &[u8]) -> bool {
    toolkit(bytes).as_deref() == Some(TOOLKIT)
}

/// Write `params` as a Camera Raw settings file Photoshop's Load Settings… reads.
pub fn save(params: &CameraRaw) -> String {
    save_with_crop(params, None)
}

/// [`save`] with a raw file's crop, so rewriting a sidecar keeps the crop it was opened with.
pub fn save_with_crop(params: &CameraRaw, crop: Option<Crop>) -> String {
    save_kept(params, crop, &Keeps::default())
}

/// The `crs:` settings and the crop, without what [`save_kept`] adds beside them.
fn settings_text(params: &CameraRaw, crop: Option<Crop>) -> String {
    let mut p = params.clone();
    let wb = if p.temperature != 0.0 || p.tint != 0.0 { "Custom" } else { "As Shot" };
    let mut settings = Settings::default();
    settings.set("Version", "18.4");
    settings.set("ProcessVersion", "15.4");
    settings.set("WhiteBalance", wb);
    for (name, field, lo, _) in SCALARS {
        let v = *field(&mut p);
        let text = match *name {
            "Exposure2012" => signed(v, 2),
            "SharpenRadius" => signed(v, 1),
            _ if *lo < 0.0 => signed(v.round(), 0),
            _ => format!("{:.0}", v.round()),
        };
        settings.set(name, text);
    }
    settings.set("ConvertToGrayscale", if p.convert_to_grayscale { "True" } else { "False" });
    let style = STYLES.iter().find(|(_, s)| *s == p.vignette_style).map_or("1", |(n, _)| n);
    settings.set("PostCropVignetteStyle", style);
    if let Some(c) = crop {
        settings.set_crop(c);
    }
    settings.set("ToneCurveName2012", "Custom");
    settings.set("HasSettings", "True");
    for (name, field) in CURVES {
        let pts = field(&mut p);
        let pts = if pts.is_empty() { vec![[0.0, 0.0], [255.0, 255.0]] } else { pts.clone() };
        let items = pts.into_iter().map(|[x, y]| format!("{}, {}", x.round(), y.round())).collect();
        settings.set_seq(name, items);
    }
    settings.to_xmp(TOOLKIT)
}

/// What a raw's sidecar keeps beside its settings: its rating, its colour label and its snapshots.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Keeps {
    /// 1 to 5 stars, −1 rejected, 0 none (`xmp:Rating`).
    pub rating: i8,
    /// The colour label's name, as `xmp:Label` holds it ("Red" …).
    pub label: Option<String>,
    /// Named settings to go back to, in order (`pcrd:Snapshots`).
    pub snapshots: Vec<(String, CameraRaw)>,
}

/// The most snapshots a sidecar keeps; later ones are left out.
pub const MAX_SNAPSHOTS: usize = 50;

/// [`save_with_crop`] with what the raw keeps beside its settings ([`Keeps`]): the rating and the label as Camera
/// Raw and Lightroom keep them (`xmp:Rating`, `xmp:Label`; none when unrated or unlabelled), the snapshots in
/// PhotoCraft's namespace.
pub fn save_kept(params: &CameraRaw, crop: Option<Crop>, keeps: &Keeps) -> String {
    let text = settings_text(params, crop);
    let mut attributes = String::new();
    let rating = keeps.rating.clamp(-1, 5);
    let label = keeps.label.as_deref().map(str::trim).filter(|l| !l.is_empty());
    if rating != 0 || label.is_some() {
        attributes.push_str(&format!("\n    xmlns:xmp=\"{XMP_NS}\""));
        if rating != 0 {
            attributes.push_str(&format!("\n   xmp:Rating=\"{rating}\""));
        }
        if let Some(label) = label {
            attributes.push_str(&format!("\n   xmp:Label=\"{}\"", escape(label)));
        }
    }
    let points = point_colors_text(&params.point_colors);
    let snapshots = snapshots_text(&keeps.snapshots);
    let geometry = geometry_text(params);
    let develop = develop_text(params);
    if points.is_some() || snapshots.is_some() || !geometry.is_empty() || develop.is_some() {
        attributes.push_str(&format!("\n    xmlns:pcrd=\"{PC_NS}\""));
        attributes.push_str(&geometry);
        if let Some(develop) = develop {
            attributes.push_str(&format!("\n   pcrd:Develop=\"{develop}\""));
        }
        if let Some(points) = points {
            attributes.push_str(&format!("\n   pcrd:PointColors=\"{points}\""));
        }
        if let Some(snapshots) = snapshots {
            attributes.push_str(&format!("\n   pcrd:Snapshots=\"{snapshots}\""));
        }
    }
    if attributes.is_empty() { text } else { after_crs_namespace(text, &attributes) }
}

/// The settings RAW Develop keeps that have no `crs:` setting PhotoCraft writes: Optics (without the lens profile,
/// which is looked up again when the raw opens), the profile, Glow, Lens Blur and the masks, as JSON escaped for
/// `pcrd:Develop`; `None` while all are at rest.
fn develop_text(p: &CameraRaw) -> Option<String> {
    let rest = CameraRaw::default();
    let mut lens = p.lens.clone();
    lens.profile = None;
    lens.ca_scale = None;
    if lens == rest.lens && p.look == rest.look && p.glow == rest.glow && p.lens_blur == rest.lens_blur && p.masks.is_empty() {
        return None;
    }
    let value = serde_json::json!({
        "lens": serde_json::to_value(&lens).ok()?,
        "look": serde_json::to_value(p.look).ok()?,
        "glow": serde_json::to_value(p.glow).ok()?,
        "lensBlur": serde_json::to_value(p.lens_blur).ok()?,
        "masks": serde_json::to_value(&p.masks).ok()?,
    });
    serde_json::to_string(&value).ok().map(|json| escape(&json))
}

/// Reads [`develop_text`]'s attribute into `p`: each group that reads replaces the settings' own; true when any did.
fn read_develop(text: &str, p: &mut CameraRaw) -> bool {
    let Some(value) = attribute_or_element(text, "pcrd:Develop") else { return false };
    let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(&unescape(value)) else { return false };
    let mut found = false;
    let mut take = |key: &str, apply: &mut dyn FnMut(serde_json::Value) -> bool| {
        if let Some(v) = map.get(key).cloned() {
            found |= apply(v);
        }
    };
    take("lens", &mut |v| serde_json::from_value(v).map(|lens| p.lens = lens).is_ok());
    take("look", &mut |v| serde_json::from_value(v).map(|look| p.look = look).is_ok());
    take("glow", &mut |v| serde_json::from_value(v).map(|glow| p.glow = glow).is_ok());
    take("lensBlur", &mut |v| serde_json::from_value(v).map(|blur| p.lens_blur = blur).is_ok());
    take("masks", &mut |v| {
        serde_json::from_value::<Vec<craft::imaging::raw::LocalMask>>(v)
            .map(|masks| p.masks = masks.into_iter().take(craft::imaging::raw::MAX_MASKS).collect())
            .is_ok()
    });
    found
}

/// RAW Develop's crop, Straighten and quarter turns as `pcrd:` attributes (none at rest): the crop as left, top,
/// right and bottom fractions of the straightened frame.
fn geometry_text(p: &CameraRaw) -> String {
    let mut out = String::new();
    if p.crop != craft::imaging::raw::FULL_CROP {
        let [l, t, r, b] = p.crop;
        out.push_str(&format!("\n   pcrd:Crop=\"{l:.5} {t:.5} {r:.5} {b:.5}\""));
    }
    if p.straighten != 0.0 {
        out.push_str(&format!("\n   pcrd:Straighten=\"{:.2}\"", p.straighten));
    }
    if !p.quarter_turns.is_multiple_of(4) {
        out.push_str(&format!("\n   pcrd:QuarterTurns=\"{}\"", p.quarter_turns % 4));
    }
    out
}

/// Reads [`geometry_text`]'s attributes into `p`, each held to its range; true when any was there.
fn read_geometry(text: &str, p: &mut CameraRaw) -> bool {
    let mut found = false;
    if let Some(crop) = attribute_or_element(text, "pcrd:Crop") {
        let n: Vec<f32> = crop.split_whitespace().filter_map(|v| v.parse().ok()).collect();
        if let Ok(crop) = <[f32; 4]>::try_from(n.as_slice()) {
            p.crop = craft::imaging::raw::crop_inside(crop, 0.0, [1.0, 1.0]);
            found = true;
        }
    }
    if let Some(angle) = attribute_or_element(text, "pcrd:Straighten").and_then(|v| v.trim().parse::<f32>().ok()).filter(|v| v.is_finite()) {
        p.straighten = angle.clamp(-craft::imaging::raw::MAX_STRAIGHTEN, craft::imaging::raw::MAX_STRAIGHTEN);
        found = true;
    }
    if let Some(turns) = attribute_or_element(text, "pcrd:QuarterTurns").and_then(|v| v.trim().parse::<u8>().ok()) {
        p.quarter_turns = turns % 4;
        found = true;
    }
    found
}

/// What the sidecar, settings file or XMP packet `bytes` keeps beside its settings ([`Keeps`]); what it lacks or
/// can't be read is left at none.
pub fn kept(bytes: &[u8]) -> Keeps {
    let text = std::str::from_utf8(bytes).unwrap_or("");
    let label = attribute_or_element(text, "xmp:Label").map(|l| unescape(l.trim())).filter(|l| !l.is_empty());
    Keeps { rating: rating(bytes), label, snapshots: snapshots(text) }
}

/// The snapshots as `pcrd:Snapshots` holds them (JSON, escaped for the attribute); `None` for none.
fn snapshots_text(snapshots: &[(String, CameraRaw)]) -> Option<String> {
    let list: Vec<serde_json::Value> = snapshots
        .iter()
        .take(MAX_SNAPSHOTS)
        .filter_map(|(name, settings)| Some(serde_json::json!({ "name": name, "settings": serde_json::to_value(settings).ok()? })))
        .collect();
    if list.is_empty() {
        return None;
    }
    serde_json::to_string(&list).ok().map(|json| escape(&json))
}

/// The snapshots of a file's `pcrd:Snapshots`; one without a name or with settings that don't read is left out.
fn snapshots(text: &str) -> Vec<(String, CameraRaw)> {
    let Some(value) = attribute_or_element(text, "pcrd:Snapshots") else { return Vec::new() };
    let Ok(serde_json::Value::Array(list)) = serde_json::from_str(&unescape(value)) else { return Vec::new() };
    list.into_iter()
        .filter_map(|item| {
            let name = item.get("name")?.as_str()?.trim().to_owned();
            let settings: CameraRaw = serde_json::from_value(item.get("settings")?.clone()).ok()?;
            (!name.is_empty()).then_some((name, settings))
        })
        .take(MAX_SNAPSHOTS)
        .collect()
}

/// The raw text of the attribute `name="…"` (or `'…'`), or of the element `<name>…</name>`, first found.
fn attribute_or_element<'t>(text: &'t str, name: &str) -> Option<&'t str> {
    for quote in ['"', '\''] {
        let key = format!("{name}={quote}");
        if let Some(at) = text.find(&key) {
            return text[at + key.len()..].split(quote).next();
        }
    }
    let open = format!("<{name}>");
    let at = text.find(&open)? + open.len();
    text[at..].split('<').next()
}

/// `text` with the characters XML gives meaning escaped, for an attribute.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('"', "&quot;").replace('<', "&lt;").replace('>', "&gt;").replace('\'', "&apos;")
}

/// `text` with XML's escapes undone (the named ones and `&#10;`), `&amp;` last so an escaped escape stays one.
fn unescape(text: &str) -> String {
    text.replace("&quot;", "\"").replace("&apos;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&#10;", "\n").replace("&amp;", "&")
}

/// PhotoCraft's namespace for RAW Develop settings that have no `crs:` setting.
pub const PC_NS: &str = "http://ns.getartcraft.com/photocraft/raw-develop/1.0/";

/// `text` with `attributes` written right after the `crs:` namespace's declaration, on the same
/// `rdf:Description` (unchanged when it has none).
fn after_crs_namespace(text: String, attributes: &str) -> String {
    let crs = format!("xmlns:crs=\"{CRS_NS}\"");
    match text.find(&crs) {
        Some(at) => {
            let end = at + crs.len();
            format!("{}{attributes}{}", &text[..end], &text[end..])
        }
        None => text,
    }
}

/// The Point Color samples as `pcrd:PointColors` holds them; `None` for none.
fn point_colors_text(points: &[PointColorSample]) -> Option<String> {
    let samples: Vec<String> = points
        .iter()
        .take(MAX_POINT_COLORS)
        .map(|s| {
            let [r, g, b] = s.rgb.map(|v| format!("{v:.4}"));
            let shifts = [s.hue_shift, s.sat_shift, s.lum_shift, s.variance, s.range].map(|v| format!("{v:.0}"));
            format!("{r} {g} {b} {}", shifts.join(" "))
        })
        .collect();
    (!samples.is_empty()).then(|| samples.join(";"))
}

/// The Point Color samples of a settings file's `pcrd:PointColors` (an attribute), each clamped
/// to its range; `None` when the file has none. A sample that isn't eight numbers is left out;
/// no more than [`MAX_POINT_COLORS`] are read.
fn point_colors(text: &str) -> Option<Vec<PointColorSample>> {
    let key = "pcrd:PointColors=\"";
    let at = text.find(key)? + key.len();
    let value = text[at..].split('"').next()?;
    let samples = value
        .split(';')
        .filter_map(|sample| {
            let n: Vec<f32> = sample.split_whitespace().map(str::parse).collect::<Result<_, _>>().ok()?;
            let numbers: [f32; 8] = n.as_slice().try_into().ok()?;
            if !numbers.iter().all(|v| v.is_finite()) {
                return None;
            }
            let [r, g, b, hue, sat, lum, variance, range] = numbers;
            let mut s = PointColorSample::new([r, g, b].map(|v| v.clamp(0.0, 1.0)));
            let shift = |v: f32| v.clamp(-100.0, 100.0);
            (s.hue_shift, s.sat_shift, s.lum_shift, s.variance, s.range) = (shift(hue), shift(sat), shift(lum), shift(variance), range.clamp(0.0, 100.0));
            Some(s)
        })
        .take(MAX_POINT_COLORS)
        .collect();
    Some(samples)
}

/// The XMP namespace that holds a file's rating.
const XMP_NS: &str = "http://ns.adobe.com/xap/1.0/";

/// [`save_with_crop`] with the raw's rating (`xmp:Rating`: 1 to 5 stars, −1 rejected; 0, unrated, writes none), as
/// Camera Raw and Lightroom keep it in a sidecar.
pub fn save_rated(params: &CameraRaw, crop: Option<Crop>, rating: i8) -> String {
    save_kept(params, crop, &Keeps { rating, ..Keeps::default() })
}

/// The rating (`xmp:Rating`) of a settings file, sidecar or XMP packet: 1 to 5 stars, −1 rejected, 0 when it has none
/// or one that isn't a number in that range. Read as an attribute or an element.
pub fn rating(bytes: &[u8]) -> i8 {
    let Ok(text) = std::str::from_utf8(bytes) else { return 0 };
    let value = |at: usize, end: char| text[at..].split(end).next().map(str::trim);
    let found = text
        .find("xmp:Rating=\"")
        .and_then(|at| value(at + "xmp:Rating=\"".len(), '"'))
        .or_else(|| text.find("xmp:Rating='").and_then(|at| value(at + "xmp:Rating='".len(), '\'')))
        .or_else(|| text.find("<xmp:Rating>").and_then(|at| value(at + "<xmp:Rating>".len(), '<')));
    found.and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite()).map_or(0, |v| v.round().clamp(-1.0, 5.0) as i8)
}

/// The XMP packet in the first IFD (tag 700) of a TIFF-based raw such as a DNG, where Camera Raw
/// and Lightroom keep a DNG's settings, read by seeking so only the header, the first IFD and the
/// packet are read, not the image. `None` for a file that isn't TIFF-based, has no packet, or has
/// one larger than [`MAX_XMP_BYTES`]; never panics on a malformed file.
pub fn tiff_xmp(file: &mut (impl std::io::Read + std::io::Seek)) -> Option<Vec<u8>> {
    use std::io::SeekFrom;
    /// The XMP tag, and the field types a packet is stored as (BYTE, UNDEFINED).
    const XMP_TAG: u16 = 700;
    const PACKET_TYPES: [u16; 2] = [1, 7];
    /// More entries than any real first IFD holds: the count of a file that isn't what it says.
    const MAX_ENTRIES: u16 = 4096;
    let mut head = [0u8; 8];
    file.seek(SeekFrom::Start(0)).ok()?;
    file.read_exact(&mut head).ok()?;
    let little = match &head[..4] {
        b"II*\0" => true,
        b"MM\0*" => false,
        _ => return None,
    };
    let half = |b: [u8; 2]| if little { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) };
    let word = |b: [u8; 4]| if little { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) };
    file.seek(SeekFrom::Start(u64::from(word([head[4], head[5], head[6], head[7]])))).ok()?;
    let mut count = [0u8; 2];
    file.read_exact(&mut count).ok()?;
    let entries = half(count);
    if entries > MAX_ENTRIES {
        return None;
    }
    let mut table = vec![0u8; usize::from(entries) * 12];
    file.read_exact(&mut table).ok()?;
    let entry = table.as_chunks::<12>().0.iter().find(|e| half([e[0], e[1]]) == XMP_TAG)?;
    if !PACKET_TYPES.contains(&half([entry[2], entry[3]])) {
        return None;
    }
    let len = usize::try_from(word([entry[4], entry[5], entry[6], entry[7]])).ok()?;
    if len == 0 || len > MAX_XMP_BYTES {
        return None;
    }
    let mut packet = vec![0u8; len];
    if len <= 4 {
        packet.copy_from_slice(&entry[8..8 + len]);
    } else {
        file.seek(SeekFrom::Start(u64::from(word([entry[8], entry[9], entry[10], entry[11]])))).ok()?;
        file.read_exact(&mut packet).ok()?;
    }
    Some(packet)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// `CameraRaw` with the named fields set (the type is `#[non_exhaustive]`, so no struct expression), or a copy of a base with them set.
    macro_rules! cr {
        ($($f:ident : $v:expr),* $(,)?) => {{
            let mut s = CameraRaw::default();
            $(s.$f = $v;)*
            s
        }};
        ($base:expr => $($f:ident : $v:expr),* $(,)?) => {{
            let mut s: CameraRaw = $base;
            $(s.$f = $v;)*
            s
        }};
    }

    /// A hand-written settings file laid out as Photoshop 26's Camera Raw Filter saves one (the
    /// field set and order follow Camera Raw 18; the values are synthetic), plus element-form
    /// settings, which XMP allows and some writers use.
    const FIXTURE: &[u8] = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0-c000 1.000000, 0000/00/00-00:00:00        ">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   crs:Version="18.1.1" crs:ProcessVersion="15.4" crs:WhiteBalance="Custom"
   crs:IncrementalTemperature="0" crs:IncrementalTint="+10" crs:Exposure2012="+0.05"
   crs:Contrast2012="-5" crs:Highlights2012="-20" crs:Shadows2012="+10" crs:Whites2012="+35"
   crs:Blacks2012="0" crs:Texture="+30" crs:Clarity2012="+5" crs:Vibrance="+20" crs:Saturation="-5"
   crs:ParametricShadowSplit="25" crs:ParametricMidtoneSplit="50" crs:ParametricHighlightSplit="75"
   crs:Sharpness="15" crs:SharpenRadius="+1.0" crs:LuminanceSmoothing="5"
   crs:LuminanceNoiseReductionContrast="0" crs:HueAdjustmentGreen="+25" crs:SaturationAdjustmentGreen="+20"
   crs:ColorGradeBlending="50" crs:LensProfileEnable="0" crs:VignetteAmount="-20"
   crs:PerspectiveScale="100" crs:GrainAmount="10" crs:RedHue="-5" crs:GrainSeed="2834497962"
   crs:ToneCurveName2012="Linear" crs:CameraProfile="Default Color" crs:HasSettings="True" crs:HasCrop="False">
   <crs:Dehaze>+12</crs:Dehaze>
   <crs:ToneCurvePV2012>
    <rdf:Seq>
     <rdf:li>0, 0</rdf:li>
     <rdf:li>255, 255</rdf:li>
    </rdf:Seq>
   </crs:ToneCurvePV2012>
   <crs:ToneCurvePV2012Red>
    <rdf:Seq>
     <rdf:li>0, 0</rdf:li>
     <rdf:li>128, 140</rdf:li>
     <rdf:li>255, 255</rdf:li>
    </rdf:Seq>
   </crs:ToneCurvePV2012Red>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>"#;

    #[test]
    fn reads_a_photoshop_preset() {
        let mut p = CameraRaw::default();
        let r = load(&mut p, FIXTURE).unwrap();
        assert_eq!(p.tint, 10.0);
        assert_eq!(p.exposure, 0.05);
        assert_eq!((p.contrast, p.highlights, p.shadows, p.whites), (-5.0, -20.0, 10.0, 35.0));
        assert_eq!((p.texture, p.clarity, p.vibrance, p.saturation), (30.0, 5.0, 20.0, -5.0));
        assert_eq!((p.hsl_hue[3], p.hsl_sat[3]), (25.0, 20.0));
        assert_eq!((p.sharpen_amount, p.noise_luminance, p.grain_amount), (15.0, 5.0, 10.0));
        assert_eq!(p.grade_blending, 50.0);
        // The linear tone curve is PhotoCraft's empty one; an element-form setting is read too.
        assert!(p.point_curve.is_empty());
        assert_eq!(p.point_curve_red, vec![[0.0, 0.0], [128.0, 140.0], [255.0, 255.0]]);
        assert_eq!(p.dehaze, 12.0);
        // Lens vignetting, calibration and geometry have no counterpart.
        assert_eq!(r.ignored, vec!["VignetteAmount".to_string()], "the Calibration panel's keys load now");
        assert_eq!(p.calibration_hue[0], -5.0);
    }

    /// A settings file nested 20 000 deep overflowed the XML parser's recursion (an abort nothing
    /// can catch); it is an error now. The small stack makes a regression abort instead of passing.
    #[test]
    fn deeply_nested_settings_are_an_error_not_a_stack_overflow() {
        let xml = format!("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">{}{}</x:xmpmeta>", "<a>".repeat(20_000), "</a>".repeat(20_000));
        let e =
            std::thread::Builder::new().stack_size(512 * 1024).spawn(move || load(&mut CameraRaw::default(), xml.as_bytes()).err()).unwrap().join().unwrap();
        assert!(e.as_deref().is_some_and(|m| m.contains("nested")), "{e:?}");
    }

    #[test]
    fn save_then_load_round_trips() {
        let mut p = cr! {
        temperature: -12.0,
        exposure: 1.25,
        contrast: 30.0,
        sharpen_radius: 1.4,
        vignette_amount: -40.0,
        vignette_style: VignetteStyle::PaintOverlay,
        curve_splits: [20.0, 45.0, 80.0],
        point_curve: vec![[0.0, 10.0], [128.0, 150.0], [255.0, 240.0]]};
        p.hsl_lum[5] = -33.0;
        p.grade_shadows.hue = 210.0;
        p.grade_shadows.sat = 40.0;
        p.grade_global.lum = 7.0;
        let text = save(&p);
        assert!(text.contains("crs:Exposure2012=\"+1.25\""));
        assert!(text.contains("crs:WhiteBalance=\"Custom\""));
        let mut back = CameraRaw::default();
        let r = load(&mut back, text.as_bytes()).unwrap();
        assert!(r.ignored.is_empty(), "{:?}", r.ignored);
        assert_eq!(back, p);
    }

    #[test]
    fn load_applies_only_the_settings_in_the_file() {
        let mut p = cr! { contrast: 40.0};
        let xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
            <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"><crs:Exposure2012>-9</crs:Exposure2012>
            <crs:Clarity2012>abc</crs:Clarity2012></rdf:Description></rdf:RDF></x:xmpmeta>"#;
        let r = load(&mut p, xmp).unwrap();
        assert_eq!((p.exposure, p.contrast, p.clarity), (-5.0, 40.0, 0.0));
        assert_eq!(r, LoadReport { applied: 1, ignored: vec!["Clarity2012".into()], crop: None });
    }

    #[test]
    fn malformed_input_is_an_error_and_leaves_settings_alone() {
        let before = cr! { exposure: 0.5};
        for bad in [
            &b""[..],
            b"\xff\xfe\x00garbage",
            b"<x:xmpmeta><unclosed",
            b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"/>",
            b"<?xml version=\"1.0\"?><!DOCTYPE a [<!ENTITY e \"x\">]><a>&e;</a>",
        ] {
            let mut p = before.clone();
            assert!(load(&mut p, bad).is_err());
            assert_eq!(p, before);
        }
        // A broken curve or NaN is skipped, not fatal.
        let xmp = br#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description
            xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Contrast2012="NaN"><crs:ToneCurvePV2012><rdf:Seq>
            <rdf:li>10</rdf:li></rdf:Seq></crs:ToneCurvePV2012></rdf:Description></rdf:RDF>"#;
        let mut p = before.clone();
        let r = load(&mut p, xmp).unwrap();
        assert_eq!(p, before);
        assert_eq!(r.ignored, vec!["Contrast2012".to_string(), "ToneCurvePV2012".to_string()]);
    }

    #[test]
    fn is_photocraft_xmp_reads_the_toolkit_marker() {
        let own = save(&cr! { contrast: 15.0});
        assert!(is_photocraft_xmp(own.as_bytes()));
        let wrapped = format!("\u{feff}<?xpacket begin=\"\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n{own}<?xpacket end=\"w\"?>");
        assert!(is_photocraft_xmp(wrapped.as_bytes()), "an xpacket wrapper and a byte order mark");
        assert!(!is_photocraft_xmp(FIXTURE), "Camera Raw's own toolkit");
        for other in [
            &b""[..],
            b"<x:xmpmeta",
            b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"/>",
            b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" xmptk=\"PhotoCraft\"/>",
            b"<x:xmpmeta xmlns:x=\"other:ns/\" x:xmptk=\"PhotoCraft\"/>",
            b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"PhotoCraft 2\"/>",
            b"\xff\xfe",
        ] {
            assert!(!is_photocraft_xmp(other), "{}", String::from_utf8_lossy(other));
        }
    }

    /// A settings file with the `crs:` attributes `attrs`.
    fn with(attrs: &str) -> String {
        format!(
            "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description xmlns:crs=\"{CRS_NS}\" crs:RawFileName=\"IMG_0004.CR2\" {attrs}/></rdf:RDF></x:xmpmeta>"
        )
    }

    fn report(attrs: &str) -> LoadReport {
        load(&mut CameraRaw::default(), with(attrs).as_bytes()).unwrap()
    }

    /// #9985: Lightroom's sidecar named the crop's bottom and right edges and the raw's file name
    /// as unsupported; the crop is read now, and the file name is bookkeeping.
    #[test]
    fn reads_the_crop_and_not_the_file_name() {
        let r = report(r#"crs:HasCrop="True" crs:CropTop="0.1" crs:CropLeft="0.2" crs:CropBottom="0.9" crs:CropRight="0.75" crs:CropAngle="0""#);
        assert!(r.ignored.is_empty(), "{:?}", r.ignored);
        assert_eq!(r.crop, Some(Crop { top: 0.1, left: 0.2, bottom: 0.9, right: 0.75 }));
        assert_eq!(r.applied, 1);
        // Element form, and the keys spread over two descriptions, read the same.
        let xmp = format!(
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description xmlns:crs=\"{CRS_NS}\"><crs:HasCrop>True</crs:HasCrop><crs:CropBottom>0.5</crs:CropBottom></rdf:Description><rdf:Description xmlns:crs=\"{CRS_NS}\" crs:CropRight=\"0.5\"/></rdf:RDF>"
        );
        let r = load(&mut CameraRaw::default(), xmp.as_bytes()).unwrap();
        assert_eq!(r.crop, Some(Crop { top: 0.0, left: 0.0, bottom: 0.5, right: 0.5 }), "missing edges are the frame's");
        assert!(r.ignored.is_empty(), "{:?}", r.ignored);
    }

    #[test]
    fn no_crop_without_has_crop_true() {
        let keys = r#"crs:CropTop="0.1" crs:CropLeft="0.2" crs:CropBottom="0.9" crs:CropRight="0.75" crs:CropAngle="3""#;
        for has in ["", r#"crs:HasCrop="False""#, r#"crs:HasCrop="false""#] {
            let r = report(&format!("{has} {keys}"));
            assert_eq!((r.crop, r.ignored.clone(), r.applied), (None, Vec::new(), 0), "{has:?}: {r:?}");
        }
        // The whole frame is no crop, and nothing to report.
        let r = report(r#"crs:HasCrop="True" crs:CropTop="0" crs:CropLeft="0" crs:CropBottom="1" crs:CropRight="1" crs:CropAngle="0""#);
        assert_eq!((r.crop, r.ignored.len()), (None, 0));
        let r = report(r#"crs:HasCrop="yes" crs:CropBottom="0.5""#);
        assert_eq!((r.crop, r.ignored), (None, vec!["HasCrop".to_string()]));
    }

    /// Hostile and straightened crops never panic: out-of-range fractions are clamped to the
    /// frame; an inverted, empty, unreadable or straightened crop isn't applied and its keys are
    /// named.
    #[test]
    fn unusable_crops_are_reported_not_applied() {
        let r = report(r#"crs:HasCrop="True" crs:CropTop="-0.5" crs:CropLeft="0.25" crs:CropBottom="7" crs:CropRight="1.0000001""#);
        assert_eq!(r.crop, Some(Crop { top: 0.0, left: 0.25, bottom: 1.0, right: 1.0 }));
        assert!(r.ignored.is_empty(), "{:?}", r.ignored);
        let all = || CROP_KEYS.iter().map(|k| k.to_string()).collect::<Vec<_>>();
        for bad in [
            r#"crs:CropTop="0.8" crs:CropLeft="0.1" crs:CropBottom="0.2" crs:CropRight="0.9" crs:CropAngle="0""#,
            r#"crs:CropTop="0.5" crs:CropLeft="0.1" crs:CropBottom="0.5" crs:CropRight="0.9" crs:CropAngle="0""#,
            r#"crs:CropTop="2" crs:CropLeft="0.1" crs:CropBottom="3" crs:CropRight="0.9" crs:CropAngle="0""#,
            r#"crs:CropTop="NaN" crs:CropLeft="0.1" crs:CropBottom="0.9" crs:CropRight="0.9" crs:CropAngle="0""#,
            r#"crs:CropTop="0.1" crs:CropLeft="inf" crs:CropBottom="0.9" crs:CropRight="0.9" crs:CropAngle="0""#,
            r#"crs:CropTop="0.1" crs:CropLeft="0.1" crs:CropBottom="0.9" crs:CropRight="" crs:CropAngle="0""#,
            r#"crs:CropTop="0.1" crs:CropLeft="0.1" crs:CropBottom="0.9" crs:CropRight="0.9" crs:CropAngle="1.38""#,
            r#"crs:CropTop="0.1" crs:CropLeft="0.1" crs:CropBottom="0.9" crs:CropRight="0.9" crs:CropAngle="NaN""#,
        ] {
            let r = report(&format!(r#"crs:HasCrop="True" {bad}"#));
            assert_eq!((r.crop, r.ignored, r.applied), (None, all(), 0), "{bad}");
        }
        let r = report(r#"crs:HasCrop="True" crs:CropAngle="-2.5""#);
        assert_eq!(r.ignored, vec!["CropAngle".to_string()], "only the keys the file has");
    }

    /// Corners map as `photocraft-raw`'s orientation maps pixels (`develop::source_xy`).
    #[test]
    fn crops_follow_the_orientation() {
        let c = Crop { top: 0.1, left: 0.2, bottom: 0.6, right: 0.5 };
        let want = [
            (1, Crop { top: 0.1, left: 0.2, bottom: 0.6, right: 0.5 }),
            (2, Crop { top: 0.1, left: 0.5, bottom: 0.6, right: 0.8 }),
            (3, Crop { top: 0.4, left: 0.5, bottom: 0.9, right: 0.8 }),
            (4, Crop { top: 0.4, left: 0.2, bottom: 0.9, right: 0.5 }),
            (5, Crop { top: 0.2, left: 0.1, bottom: 0.5, right: 0.6 }),
            (6, Crop { top: 0.2, left: 0.4, bottom: 0.5, right: 0.9 }),
            (7, Crop { top: 0.5, left: 0.4, bottom: 0.8, right: 0.9 }),
            (8, Crop { top: 0.5, left: 0.1, bottom: 0.8, right: 0.6 }),
            (0, Crop { top: 0.1, left: 0.2, bottom: 0.6, right: 0.5 }),
        ];
        for (o, w) in want {
            let got = c.oriented(o);
            let close = [got.top - w.top, got.left - w.left, got.bottom - w.bottom, got.right - w.right].iter().all(|d| d.abs() < 1e-6);
            assert!(close, "orientation {o}: {got:?}");
        }
        assert_eq!(c.pixels(10, 20), Some((2, 2, 5, 12)));
        assert_eq!(Crop { top: 0.5, left: 0.5, bottom: 0.5001, right: 0.5001 }.pixels(10, 10), Some((5, 5, 6, 6)), "at least a pixel");
        assert_eq!(Crop { top: 0.999, left: 0.999, bottom: 1.0, right: 1.0 }.pixels(10, 10), Some((9, 9, 10, 10)), "inside the frame");
        assert_eq!(c.pixels(0, 10), None);
    }

    #[test]
    fn save_with_crop_round_trips() {
        let p = cr! { contrast: 20.0};
        let crop = Crop { top: 0.125, left: 0.25, bottom: 0.875, right: 0.5 };
        let text = save_with_crop(&p, Some(crop));
        assert!(is_photocraft_xmp(text.as_bytes()));
        let mut back = CameraRaw::default();
        let r = load(&mut back, text.as_bytes()).unwrap();
        assert_eq!((back, r.crop), (p.clone(), Some(crop)));
        assert!(r.ignored.is_empty(), "{:?}", r.ignored);
        assert_eq!(load(&mut CameraRaw::default(), save(&p).as_bytes()).unwrap().crop, None);
    }
    /// A little or big-endian TIFF header and first IFD holding `packet` as tag 700, after another tag.
    fn tiff_with(packet: &[u8], little: bool) -> Vec<u8> {
        let half = |v: u16| if little { v.to_le_bytes().to_vec() } else { v.to_be_bytes().to_vec() };
        let word = |v: u32| if little { v.to_le_bytes().to_vec() } else { v.to_be_bytes().to_vec() };
        let mut out = if little { b"II*\0".to_vec() } else { b"MM\0*".to_vec() };
        out.extend(word(8));
        out.extend(half(2));
        // Orientation (SHORT, 1), then the packet (BYTE) stored after the table.
        out.extend(half(274));
        out.extend(half(3));
        out.extend(word(1));
        out.extend(half(1));
        out.extend(half(0));
        out.extend(half(700));
        out.extend(half(1));
        out.extend(word(packet.len() as u32));
        out.extend(word(8 + 2 + 2 * 12 + 4));
        out.extend(word(0));
        out.extend_from_slice(packet);
        out
    }

    /// A DNG's own settings are found in its first IFD, either byte order, and develop like a sidecar's.
    #[test]
    fn a_dngs_own_settings_are_read_from_inside_it() {
        let xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Exposure2012="+0.75"/></rdf:RDF></x:xmpmeta>"#;
        for little in [true, false] {
            let packet = tiff_xmp(&mut std::io::Cursor::new(tiff_with(xmp, little))).expect("the packet");
            let mut params = CameraRaw::default();
            load(&mut params, &packet).unwrap();
            assert_eq!(params.exposure, 0.75, "little-endian {little}");
        }
        assert!(tiff_xmp(&mut std::io::Cursor::new(b"not a tiff".to_vec())).is_none());
        let mut cut = tiff_with(xmp, true);
        cut.truncate(cut.len() - 10);
        assert!(tiff_xmp(&mut std::io::Cursor::new(cut)).is_none(), "a packet running past the file's end is no packet");
    }

    /// Black and white and its mix go to the file and come back.
    #[test]
    fn black_and_white_round_trips() {
        let p = cr!(convert_to_grayscale: true, gray_mix: [10.0, -20.0, 30.0, 0.0, 0.0, 40.0, 0.0, -50.0]);
        let mut back = CameraRaw::default();
        load(&mut back, save(&p).as_bytes()).unwrap();
        assert_eq!((back.convert_to_grayscale, back.gray_mix), (true, p.gray_mix));
    }

    /// Point Color's samples go to the file, in PhotoCraft's namespace beside the rating, and come back; a file with
    /// a broken sample keeps the others, and one without samples leaves them as they were.
    #[test]
    fn point_colors_round_trip() {
        let mut sample = PointColorSample::new([0.8, 0.3, 0.2]);
        (sample.hue_shift, sample.lum_shift, sample.range) = (40.0, -25.0, 70.0);
        let p = cr!(point_colors: vec![sample, PointColorSample::new([0.1, 0.5, 0.9])]);
        let text = save_rated(&p, None, 3);
        let mut back = CameraRaw::default();
        load(&mut back, text.as_bytes()).unwrap();
        assert_eq!(back.point_colors.len(), 2);
        assert!(back.point_colors[0].rgb.iter().zip(sample.rgb).all(|(a, b)| (a - b).abs() < 1e-3));
        assert_eq!((back.point_colors[0].hue_shift, back.point_colors[0].lum_shift, back.point_colors[0].range), (40.0, -25.0, 70.0));
        assert_eq!(rating(text.as_bytes()), 3, "the rating is kept beside them");
        let broken = text.replace(";0.1000", ";nope");
        let mut kept = CameraRaw::default();
        load(&mut kept, broken.as_bytes()).unwrap();
        assert_eq!(kept.point_colors.len(), 1, "the broken sample is left out");
        load(&mut kept, save(&CameraRaw::default()).as_bytes()).unwrap();
        assert_eq!(kept.point_colors.len(), 1, "a file without samples leaves them");
    }

    /// The rating, the colour label and the snapshots go to the sidecar beside the settings and come back, a label
    /// with characters XML gives meaning to included; the settings still load as before.
    #[test]
    fn what_a_sidecar_keeps_beside_the_settings_comes_back() {
        let shown = cr!(exposure: 0.5, point_colors: vec![PointColorSample::new([0.8, 0.3, 0.2])]);
        let keeps = Keeps {
            rating: 2,
            label: Some("Red & \"best\"".to_owned()),
            snapshots: vec![("Before".to_owned(), CameraRaw::default()), ("Warm".to_owned(), cr!(temperature: 30.0))],
        };
        let text = save_kept(&shown, None, &keeps);
        assert_eq!(kept(text.as_bytes()), keeps);
        let mut back = CameraRaw::default();
        load(&mut back, text.as_bytes()).unwrap();
        assert_eq!((back.exposure, back.point_colors.len()), (0.5, 1), "the settings are the shown ones, not a snapshot's");
        assert_eq!(kept(save(&shown).as_bytes()), Keeps::default(), "a settings file keeps none of them");
    }

    /// RAW Develop's crop, Straighten and turns go to the file in PhotoCraft's namespace and come back.
    /// Optics' settings, the profile, Glow, Lens Blur and the masks come back from a sidecar; the lens profile found
    /// for the raw doesn't go into it.
    #[test]
    fn the_develop_settings_round_trip() {
        let mut p = CameraRaw::default();
        p.lens.profile_on = true;
        p.lens.distortion = 12.0;
        p.lens.profile = Some(craft::imaging::raw::LensProfile::new("Test 24mm", None, Some([0.2, 0.0, 0.0, 0.0, 0.0])));
        p.look.profile = craft::imaging::raw::LookProfile::Vivid;
        p.glow.amount = 30.0;
        p.lens_blur.amount = 40.0;
        p.masks.push(craft::imaging::raw::LocalMask::new("Sky", craft::imaging::raw::MaskShape::Sky));
        let text = save(&p);
        assert!(!text.contains("Test 24mm"), "the profile isn't kept");
        let mut back = CameraRaw::default();
        load(&mut back, text.as_bytes()).unwrap();
        assert_eq!((back.lens.profile_on, back.lens.distortion, back.look, back.glow, back.lens_blur), (true, 12.0, p.look, p.glow, p.lens_blur));
        assert_eq!(back.masks, p.masks);
        assert!(back.lens.profile.is_none());
    }

    #[test]
    fn the_crop_straighten_and_turns_round_trip() {
        let p = cr!(crop: [0.1, 0.2, 0.8, 0.9], straighten: -3.5, quarter_turns: 3);
        let mut back = CameraRaw::default();
        load(&mut back, save(&p).as_bytes()).unwrap();
        assert!(back.crop.iter().zip(p.crop).all(|(a, b)| (a - b).abs() < 1e-4), "{:?}", back.crop);
        assert_eq!((back.straighten, back.quarter_turns), (-3.5, 3));
        assert!(!save(&CameraRaw::default()).contains("pcrd:"), "none at rest");
    }

    /// A rating goes to the file beside the settings and comes back, attribute or element; settings files load as
    /// before.
    #[test]
    fn a_rating_round_trips_beside_the_settings() {
        let p = cr!(exposure: 0.5);
        for r in [-1, 3, 5] {
            let text = save_rated(&p, None, r);
            assert_eq!(rating(text.as_bytes()), r, "{text}");
            let mut back = CameraRaw::default();
            load(&mut back, text.as_bytes()).unwrap();
            assert_eq!(back.exposure, 0.5);
        }
        assert_eq!(save_rated(&p, None, 0), save(&p), "unrated writes none");
        assert_eq!(rating(b"<x:xmpmeta><rdf:Description><xmp:Rating>4</xmp:Rating></rdf:Description></x:xmpmeta>"), 4);
        assert_eq!(rating(b"<x:xmpmeta xmp:Rating=\"9\"/>"), 5, "clamped");
    }
}
