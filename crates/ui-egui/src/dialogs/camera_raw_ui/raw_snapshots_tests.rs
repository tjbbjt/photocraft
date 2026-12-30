//! #27704: RAW Develop's snapshots are kept in the photo's sidecar and are there when it is opened again.

use super::*;
use serde_json::json;

/// The names of the snapshots of the sidecar `bytes`.
fn names(bytes: &[u8]) -> Vec<String> {
    let mut settings = CameraRaw::default();
    let marks = photocraft_io::camera_raw_xmp::load(&mut settings, bytes).expect("a sidecar PhotoCraft reads").marks;
    marks.snapshots.into_iter().map(|snapshot| snapshot.name).collect()
}

fn set(app: &mut PhotocraftApp, ctx: &egui::Context, fields: Value) -> Value {
    menu(app, ctx, "filter.cameraRaw", &json!({"ui": {"set": fields}})).unwrap().unwrap()
}

#[test]
fn done_keeps_the_snapshots_and_the_next_open_applies_them() {
    let (mut app, dng, dir, raw_path, written) = raw_with_sidecar("snapshots", None);
    let ctx = app.ctx().clone();
    open_dialog_at(&mut app, &ctx, &dng, &raw_path);
    set(&mut app, &ctx, json!({"contrast": 25.0}));
    set(&mut app, &ctx, json!({"createSnapshot": "Strong"}));
    set(&mut app, &ctx, json!({"contrast": 0.0}));
    let r = done(&mut app, &ctx).unwrap();
    assert_eq!(r["saved"], json!(["IMG_0100.xmp"]), "a snapshot alone is worth a sidecar: {r}");
    let bytes = written.lock().unwrap().last().map(|(_, b)| b.clone()).expect("the sidecar was written");
    assert_eq!(names(&bytes), ["Strong"]);

    std::fs::write(sidecar_path(&raw_path), &bytes).unwrap();
    open_dialog_at(&mut app, &ctx, &dng, &raw_path);
    let reply = describe(&app);
    assert_eq!((&reply["snapshots"], &reply["contrast"]), (&json!(["Strong"]), &json!(0.0)), "{reply}");
    let reply = set(&mut app, &ctx, json!({"applySnapshot": 0}));
    assert_eq!(reply["contrast"], json!(25.0), "{reply}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn open_keeps_a_snapshot_created_without_changing_any_setting() {
    let (mut app, dng, dir, raw_path, written) = raw_with_sidecar("snapshots-open", None);
    let ctx = app.ctx().clone();
    open_dialog_at(&mut app, &ctx, &dng, &raw_path);
    let reply = set(&mut app, &ctx, json!({"createSnapshot": true}));
    let name = reply["snapshots"][0].as_str().expect("named by the time").to_owned();
    assert!(chrono::NaiveDateTime::parse_from_str(&name, "%Y-%m-%d %H:%M:%S").is_ok(), "{name}");
    menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"commit": true}})).unwrap().unwrap();
    let bytes = written.lock().unwrap().last().map(|(_, b)| b.clone()).expect("Open writes the sidecar");
    assert_eq!(names(&bytes), [name]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn done_keeps_the_dialog_open_when_a_snapshot_cannot_be_kept() {
    let foreign = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Other"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Contrast2012="5"/></rdf:RDF></x:xmpmeta>"#;
    let (mut app, dng, dir, raw_path, written) = raw_with_sidecar("snapshots-foreign", Some(foreign));
    let ctx = app.ctx().clone();
    open_dialog_at(&mut app, &ctx, &dng, &raw_path);
    set(&mut app, &ctx, json!({"createSnapshot": "Mine"}));
    let refused = done(&mut app, &ctx).expect_err("the snapshot would be lost");
    assert!(refused.contains("stay open"), "{refused}");
    assert!(app.raw.is_some(), "the dialog still shows the raw and its snapshot");
    assert!(written.lock().unwrap().is_empty(), "another application's sidecar is never written over");
    let _ = std::fs::remove_dir_all(&dir);
}
