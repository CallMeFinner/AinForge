//! `.aforge` project files: JSON, format version 1.
//!
//! Shape: `{"format":"aforge","version":1,"name":...,"camera":
//! {target,yaw,pitch,distance},"selected":id|null,"next_id":n,
//! "objects":[{id,name,kind,location,rotation_deg,scale,visible,
//! parent}]}` where `kind` is a primitive label ("Cube", ...) or
//! "Camera"/"SunLight".
//!
//! The `format` tag and a supported `version` are required — a
//! file without them (including `{}`) is rejected rather than
//! guessed at. Other missing fields fall back to sensible
//! defaults so hand-edited files still open. Scene invariants are
//! validated on both load and save (exactly one Camera and one
//! Sun fixture, fixtures unparented, meshes never parented under
//! fixtures, unique IDs, existing acyclic parents, finite floats,
//! positive scale), so a file this build writes always loads, and
//! a damaged file fails with a reason instead of opening as a
//! broken scene. Camera distance/pitch are the exception: they
//! are clamped into the orbit camera's valid range on load.

use std::collections::HashSet;

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::camera::{OrbitCamera, MAX_DISTANCE, MAX_PITCH, MIN_DISTANCE};
use crate::scene::{ObjectId, ObjectKind, PrimitiveKind, Scene, SceneObject, Transform};

const FORMAT_NAME: &str = "aforge";
const FORMAT_VERSION: u32 = 1;

#[derive(Serialize, Deserialize)]
struct ProjectFile {
    // Option so a missing tag/version is distinguishable from a
    // present-but-wrong one; both are rejected, with different
    // messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    version: Option<u32>,
    #[serde(default = "default_name")]
    name: String,
    #[serde(default)]
    camera: CameraFile,
    #[serde(default)]
    selected: Option<u32>,
    #[serde(default)]
    next_id: u32,
    #[serde(default)]
    objects: Vec<ObjectFile>,
}

fn default_name() -> String {
    "Untitled".to_string()
}

#[derive(Serialize, Deserialize)]
struct CameraFile {
    #[serde(default = "default_target")]
    target: [f32; 3],
    #[serde(default = "default_yaw")]
    yaw: f32,
    #[serde(default = "default_pitch")]
    pitch: f32,
    #[serde(default = "default_distance")]
    distance: f32,
}

impl Default for CameraFile {
    fn default() -> Self {
        let starter = OrbitCamera::starter();
        Self {
            target: starter.target.to_array(),
            yaw: starter.yaw,
            pitch: starter.pitch,
            distance: starter.distance,
        }
    }
}

fn default_target() -> [f32; 3] {
    OrbitCamera::starter().target.to_array()
}
fn default_yaw() -> f32 {
    OrbitCamera::starter().yaw
}
fn default_pitch() -> f32 {
    OrbitCamera::starter().pitch
}
fn default_distance() -> f32 {
    OrbitCamera::starter().distance
}

#[derive(Serialize, Deserialize)]
struct ObjectFile {
    id: u32,
    #[serde(default)]
    name: String,
    kind: String,
    #[serde(default)]
    location: [f32; 3],
    #[serde(default)]
    rotation_deg: [f32; 3],
    #[serde(default = "default_scale")]
    scale: [f32; 3],
    #[serde(default = "default_visible")]
    visible: bool,
    #[serde(default)]
    parent: Option<u32>,
}

fn default_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}
fn default_visible() -> bool {
    true
}

/// Scene invariants shared by load and save. Keeping one checker
/// means save can never write a file load would reject.
fn validate_objects(objects: &[SceneObject]) -> Result<(), String> {
    let mut seen_ids = HashSet::new();
    let mut cameras = 0;
    let mut suns = 0;
    for object in objects {
        if !seen_ids.insert(object.id) {
            return Err(format!("duplicate object id {} in project", object.id.0));
        }
        if object.id.0 == u32::MAX {
            return Err("object id is too large in project".to_string());
        }
        match object.kind {
            ObjectKind::Camera => cameras += 1,
            ObjectKind::SunLight => suns += 1,
            ObjectKind::Mesh(_) => {}
        }
        let transform = &object.transform;
        if !transform.location.is_finite()
            || !transform.rotation_deg.is_finite()
            || !transform.scale.is_finite()
        {
            return Err(format!(
                "object {} ({:?}) has a non-finite transform in project",
                object.id.0, object.name
            ));
        }
        // Rejected, not clamped: a zero/negative scale in a file is
        // damage (or a mirrored object this format cannot
        // represent), and silently rewriting it would change the
        // scene the user saved.
        if transform.scale.x <= 0.0 || transform.scale.y <= 0.0 || transform.scale.z <= 0.0 {
            return Err(format!(
                "object {} ({:?}) has non-positive scale {:?} in project",
                object.id.0, object.name, transform.scale
            ));
        }
        if !object.is_mesh() && object.parent.is_some() {
            return Err(format!(
                "fixture object {} ({:?}) must not have a parent in project",
                object.id.0, object.name
            ));
        }
    }
    if cameras != 1 {
        return Err(format!(
            "project must contain exactly one Camera fixture, found {cameras}"
        ));
    }
    if suns != 1 {
        return Err(format!(
            "project must contain exactly one Sun fixture, found {suns}"
        ));
    }
    // Parents must exist, be meshes, and chains must terminate.
    for object in objects {
        let mut seen = vec![object.id];
        let mut current = object.parent;
        while let Some(parent_id) = current {
            if seen.contains(&parent_id) {
                return Err(format!(
                    "object {} has a cyclic parent chain in project",
                    object.id.0
                ));
            }
            seen.push(parent_id);
            match objects.iter().find(|o| o.id == parent_id) {
                Some(parent) if parent.is_mesh() => current = parent.parent,
                Some(parent) => {
                    return Err(format!(
                        "object {} is parented under fixture {} ({:?}) in project",
                        object.id.0, parent.id.0, parent.name
                    ))
                }
                None => {
                    return Err(format!(
                        "object {} parent {} does not exist in project",
                        object.id.0, parent_id.0
                    ))
                }
            }
        }
    }
    Ok(())
}

fn validate_camera(camera: &OrbitCamera) -> Result<(), String> {
    if !camera.target.is_finite()
        || !camera.yaw.is_finite()
        || !camera.pitch.is_finite()
        || !camera.distance.is_finite()
    {
        return Err("camera has non-finite values in project".to_string());
    }
    Ok(())
}

/// Distance/pitch clamped into the orbit camera's valid range.
/// Callers validate finiteness first (`f32::clamp` panics on NaN).
fn clamped_camera(camera: &OrbitCamera) -> OrbitCamera {
    OrbitCamera {
        target: camera.target,
        yaw: camera.yaw,
        pitch: camera.pitch.clamp(-MAX_PITCH, MAX_PITCH),
        distance: camera.distance.clamp(MIN_DISTANCE, MAX_DISTANCE),
    }
}

/// Serialize a project. Fallible: an invalid scene (non-finite
/// floats, non-positive scale, missing/duplicate fixtures, ...)
/// is an error the caller surfaces, never a `"{}"` placeholder
/// written over the user's file. Note serde_json would happily
/// write NaN/inf as `null`, which load then rejects — validating
/// first is what makes the failure honest and immediate.
pub fn save_json(name: &str, scene: &Scene, camera: &OrbitCamera) -> Result<String, String> {
    validate_objects(scene.objects())?;
    validate_camera(camera)?;
    let camera = clamped_camera(camera);
    // A stale selection is written as null, matching load.
    let selected = scene
        .selected
        .filter(|id| scene.get(*id).is_some())
        .map(|id| id.0);
    let file = ProjectFile {
        format: Some(FORMAT_NAME.to_string()),
        version: Some(FORMAT_VERSION),
        name: name.to_string(),
        camera: CameraFile {
            target: camera.target.to_array(),
            yaw: camera.yaw,
            pitch: camera.pitch,
            distance: camera.distance,
        },
        selected,
        next_id: scene.next_id(),
        objects: scene
            .objects()
            .iter()
            .map(|object| ObjectFile {
                id: object.id.0,
                name: object.name.clone(),
                kind: match object.kind {
                    ObjectKind::Mesh(kind) => kind.label().to_string(),
                    ObjectKind::Camera => "Camera".to_string(),
                    ObjectKind::SunLight => "SunLight".to_string(),
                },
                location: object.transform.location.to_array(),
                rotation_deg: object.transform.rotation_deg.to_array(),
                scale: object.transform.scale.to_array(),
                visible: object.visible,
                parent: object.parent.map(|id| id.0),
            })
            .collect(),
    };
    serde_json::to_string_pretty(&file).map_err(|e| format!("could not serialize project: {e}"))
}

pub fn load_json(text: &str) -> Result<(String, Scene, OrbitCamera), String> {
    let file: ProjectFile =
        serde_json::from_str(text).map_err(|e| format!("not a valid .aforge file: {e}"))?;
    match file.format.as_deref() {
        None => return Err("not an aforge project (missing format tag)".to_string()),
        Some(format) if format != FORMAT_NAME => {
            return Err(format!("not an aforge project (format is {format:?})"))
        }
        _ => {}
    }
    match file.version {
        None => return Err("aforge project is missing its version".to_string()),
        Some(version) if version != FORMAT_VERSION => {
            return Err(format!(
                "unsupported aforge version {version} (this build reads version {FORMAT_VERSION})"
            ))
        }
        _ => {}
    }

    let mut objects = Vec::with_capacity(file.objects.len());
    for object in &file.objects {
        let kind = match object.kind.as_str() {
            "Camera" => ObjectKind::Camera,
            "SunLight" => ObjectKind::SunLight,
            label => match PrimitiveKind::from_label(label) {
                Some(kind) => ObjectKind::Mesh(kind),
                None => return Err(format!("unknown object kind {label:?} in project")),
            },
        };
        objects.push(SceneObject {
            id: ObjectId(object.id),
            name: if object.name.is_empty() {
                object.kind.clone()
            } else {
                object.name.clone()
            },
            kind,
            transform: Transform {
                location: Vec3::from_array(object.location),
                rotation_deg: Vec3::from_array(object.rotation_deg),
                scale: Vec3::from_array(object.scale),
            },
            visible: object.visible,
            parent: object.parent.map(ObjectId),
        });
    }
    validate_objects(&objects)?;

    // A stale selection is dropped, not an error.
    let selected = file
        .selected
        .map(ObjectId)
        .filter(|id| objects.iter().any(|o| o.id == *id));
    let scene = Scene::from_parts(objects, selected, file.next_id);
    let camera = OrbitCamera {
        target: Vec3::from_array(file.camera.target),
        yaw: file.camera.yaw,
        pitch: file.camera.pitch,
        distance: file.camera.distance,
    };
    validate_camera(&camera)?;
    Ok((file.name, scene, clamped_camera(&camera)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal valid file: cube + the two fixtures. Tests mutate
    /// one thing at a time from this base so each rejection is
    /// attributable to the mutation, not a missing fixture.
    fn valid_file(objects: &str) -> String {
        format!(
            r#"{{"format":"aforge","version":1,"objects":[
                {{"id":0,"kind":"Cube"}},
                {{"id":1,"kind":"Camera"}},
                {{"id":2,"kind":"SunLight"}}
                {objects}]}}"#
        )
    }

    #[test]
    fn round_trip_preserves_everything() {
        let mut scene = Scene::starter();
        let child = scene.add_primitive(PrimitiveKind::Torus);
        {
            let object = scene.get_mut(child).unwrap();
            object.name = "Donut".to_string();
            object.transform.rotation_deg = Vec3::new(15.0, 0.0, 45.0);
            object.transform.scale = Vec3::new(2.0, 1.0, 0.5);
            object.visible = false;
        }
        assert!(scene.set_parent(child, Some(ObjectId(0))));
        scene.selected = Some(child);
        let mut camera = OrbitCamera::starter();
        camera.orbit(30.0, -10.0);
        camera.zoom(1.5);

        let text = save_json("My Project", &scene, &camera).expect("valid scene saves");
        assert_ne!(text.trim(), "{}");
        let (name, loaded, loaded_camera) = load_json(&text).expect("round trip loads");

        assert_eq!(name, "My Project");
        assert_eq!(loaded.objects().len(), scene.objects().len());
        assert_eq!(loaded.selected, Some(child));
        assert_eq!(loaded.next_id(), scene.next_id());
        for (want, got) in scene.objects().iter().zip(loaded.objects()) {
            assert_eq!(want.id, got.id);
            assert_eq!(want.name, got.name);
            assert_eq!(want.kind, got.kind);
            assert_eq!(want.parent, got.parent);
            assert_eq!(want.visible, got.visible);
            assert!((want.transform.location - got.transform.location).length() < 1e-5);
            assert!((want.transform.rotation_deg - got.transform.rotation_deg).length() < 1e-5);
            assert!((want.transform.scale - got.transform.scale).length() < 1e-5);
        }
        assert!((loaded_camera.target - camera.target).length() < 1e-5);
        assert!((loaded_camera.yaw - camera.yaw).abs() < 1e-5);
        assert!((loaded_camera.pitch - camera.pitch).abs() < 1e-5);
        assert!((loaded_camera.distance - camera.distance).abs() < 1e-5);
    }

    #[test]
    fn missing_or_wrong_format_and_version_error() {
        // {} used to load as an empty scene; it is not a project.
        let error = load_json("{}").expect_err("empty object refused");
        assert!(error.contains("format"), "error mentions format: {error}");
        assert!(
            load_json(r#"{"version":1,"objects":[]}"#).is_err(),
            "no format"
        );
        assert!(
            load_json(r#"{"format":"other","version":1,"objects":[]}"#).is_err(),
            "wrong format"
        );
        let error =
            load_json(r#"{"format":"aforge","objects":[]}"#).expect_err("missing version refused");
        assert!(error.contains("version"), "error mentions version: {error}");
        let error = load_json(r#"{"format":"aforge","version":99,"objects":[]}"#)
            .expect_err("future version refused");
        assert!(error.contains("version"), "error mentions version: {error}");
        assert!(load_json(r#"{"format":"aforge","version":0,"objects":[]}"#).is_err());
    }

    #[test]
    fn garbage_errors() {
        assert!(load_json("not json at all").is_err());
        assert!(load_json("").is_err());
        assert!(load_json(&valid_file(r#",{"id":3,"kind":"Teapot"}"#)).is_err());
    }

    #[test]
    fn exactly_one_camera_and_one_sun_required() {
        let missing_camera = r#"{"format":"aforge","version":1,"objects":[
            {"id":0,"kind":"Cube"},{"id":2,"kind":"SunLight"}]}"#;
        let error = load_json(missing_camera).expect_err("missing camera refused");
        assert!(error.contains("Camera"), "{error}");
        let missing_sun = r#"{"format":"aforge","version":1,"objects":[
            {"id":0,"kind":"Cube"},{"id":1,"kind":"Camera"}]}"#;
        let error = load_json(missing_sun).expect_err("missing sun refused");
        assert!(error.contains("Sun"), "{error}");
        assert!(
            load_json(&valid_file(r#",{"id":3,"kind":"Camera"}"#)).is_err(),
            "second camera"
        );
        assert!(
            load_json(&valid_file(r#",{"id":3,"kind":"SunLight"}"#)).is_err(),
            "second sun"
        );
        assert!(
            load_json(r#"{"format":"aforge","version":1,"objects":[]}"#).is_err(),
            "no objects at all"
        );
    }

    #[test]
    fn fixture_parenting_errors() {
        // Mesh under a fixture.
        assert!(
            load_json(&valid_file(r#",{"id":3,"kind":"Sphere","parent":1}"#)).is_err(),
            "mesh under camera"
        );
        assert!(
            load_json(&valid_file(r#",{"id":3,"kind":"Sphere","parent":2}"#)).is_err(),
            "mesh under sun"
        );
        // Fixtures themselves parented.
        let camera_parented = r#"{"format":"aforge","version":1,"objects":[
            {"id":0,"kind":"Cube"},
            {"id":1,"kind":"Camera","parent":0},
            {"id":2,"kind":"SunLight"}]}"#;
        assert!(load_json(camera_parented).is_err(), "camera parented");
        let sun_parented = r#"{"format":"aforge","version":1,"objects":[
            {"id":0,"kind":"Cube"},
            {"id":1,"kind":"Camera"},
            {"id":2,"kind":"SunLight","parent":0}]}"#;
        assert!(load_json(sun_parented).is_err(), "sun parented");
        // Mesh under mesh is the legal case.
        assert!(load_json(&valid_file(r#",{"id":3,"kind":"Sphere","parent":0}"#)).is_ok());
    }

    #[test]
    fn duplicate_ids_missing_parents_and_cycles_error() {
        assert!(
            load_json(&valid_file(r#",{"id":0,"kind":"Sphere"}"#)).is_err(),
            "duplicate id"
        );
        assert!(
            load_json(&valid_file(r#",{"id":3,"kind":"Sphere","parent":7}"#)).is_err(),
            "missing parent"
        );
        let cycle =
            valid_file(r#",{"id":3,"kind":"Sphere","parent":4},{"id":4,"kind":"Cone","parent":3}"#);
        let error = load_json(&cycle).expect_err("cycle refused");
        assert!(error.contains("cyclic"), "{error}");
        assert!(
            load_json(&valid_file(r#",{"id":3,"kind":"Sphere","parent":3}"#)).is_err(),
            "self parent"
        );
    }

    #[test]
    fn non_finite_and_null_floats_error() {
        // null where a float belongs.
        assert!(load_json(&valid_file(
            r#",{"id":3,"kind":"Sphere","location":[null,0,0]}"#
        ))
        .is_err());
        assert!(load_json(
            r#"{"format":"aforge","version":1,"camera":{"yaw":null},"objects":[
                {"id":1,"kind":"Camera"},{"id":2,"kind":"SunLight"}]}"#
        )
        .is_err());
        // NaN/inf literals are not JSON numbers.
        assert!(load_json(&valid_file(
            r#",{"id":3,"kind":"Sphere","location":[NaN,0,0]}"#
        ))
        .is_err());
        // Overflow to infinity parses as a number but is not finite.
        assert!(load_json(&valid_file(
            r#",{"id":3,"kind":"Sphere","location":[1e999,0,0]}"#
        ))
        .is_err());
        assert!(load_json(&valid_file(
            r#",{"id":3,"kind":"Sphere","rotation_deg":[0,1e999,0]}"#
        ))
        .is_err());
        assert!(load_json(
            r#"{"format":"aforge","version":1,"camera":{"distance":1e999},"objects":[
                {"id":1,"kind":"Camera"},{"id":2,"kind":"SunLight"}]}"#
        )
        .is_err());
        assert!(load_json(
            r#"{"format":"aforge","version":1,"camera":{"target":[0,0,1e999]},"objects":[
                {"id":1,"kind":"Camera"},{"id":2,"kind":"SunLight"}]}"#
        )
        .is_err());
    }

    #[test]
    fn zero_and_negative_scale_error() {
        for scale in ["[0,1,1]", "[1,0,1]", "[1,1,0]", "[-1,1,1]", "[1,-0.5,1]"] {
            let text = valid_file(&format!(r#",{{"id":3,"kind":"Sphere","scale":{scale}}}"#));
            let error = load_json(&text).expect_err("non-positive scale refused");
            assert!(error.contains("scale"), "scale {scale}: {error}");
        }
        // Fixture scale is held to the same rule.
        let text = r#"{"format":"aforge","version":1,"objects":[
            {"id":1,"kind":"Camera","scale":[0,1,1]},
            {"id":2,"kind":"SunLight"}]}"#;
        assert!(load_json(text).is_err());
    }

    #[test]
    fn camera_distance_and_pitch_clamp_on_load() {
        let text = r#"{"format":"aforge","version":1,
            "camera":{"target":[0,0,1],"yaw":0.5,"pitch":99,"distance":1000},
            "objects":[{"id":1,"kind":"Camera"},{"id":2,"kind":"SunLight"}]}"#;
        let (_, _, camera) = load_json(text).expect("clampable camera loads");
        assert_eq!(camera.distance, MAX_DISTANCE);
        assert_eq!(camera.pitch, MAX_PITCH);
        assert_eq!(camera.yaw, 0.5, "yaw is not clamped");

        let text = r#"{"format":"aforge","version":1,
            "camera":{"pitch":-99,"distance":0.1},
            "objects":[{"id":1,"kind":"Camera"},{"id":2,"kind":"SunLight"}]}"#;
        let (_, _, camera) = load_json(text).expect("clampable camera loads");
        assert_eq!(camera.distance, MIN_DISTANCE);
        assert_eq!(camera.pitch, -MAX_PITCH);
    }

    #[test]
    fn stale_selection_is_cleared() {
        let text = r#"{"format":"aforge","version":1,"selected":99,"objects":[
            {"id":0,"kind":"Cube"},{"id":1,"kind":"Camera"},{"id":2,"kind":"SunLight"}]}"#;
        let (_, scene, _) = load_json(text).expect("stale selection still loads");
        assert_eq!(scene.selected, None);
    }

    #[test]
    fn missing_fields_default() {
        let text = r#"{"format":"aforge","version":1,"objects":[
            {"id":5,"kind":"Cube"},{"id":6,"kind":"Camera"},{"id":7,"kind":"SunLight"}]}"#;
        let (name, scene, camera) = load_json(text).expect("sparse file loads");
        assert_eq!(name, "Untitled");
        let cube = scene.get(ObjectId(5)).expect("cube loaded");
        assert_eq!(cube.name, "Cube");
        assert_eq!(cube.transform.scale, Vec3::ONE);
        assert!(cube.visible);
        assert_eq!(scene.next_id(), 8, "next_id raised past loaded ids");
        assert_eq!(camera.distance, OrbitCamera::starter().distance);
    }

    #[test]
    fn save_rejects_invalid_scene_instead_of_writing_placeholder() {
        let camera = OrbitCamera::starter();

        let mut scene = Scene::starter();
        scene.get_mut(ObjectId(0)).unwrap().transform.location = Vec3::splat(f32::NAN);
        let error = save_json("Bad", &scene, &camera).expect_err("NaN scene refused");
        assert!(error.contains("non-finite"), "{error}");

        let mut scene = Scene::starter();
        scene.get_mut(ObjectId(0)).unwrap().transform.scale = Vec3::ZERO;
        assert!(save_json("Bad", &scene, &camera).is_err(), "zero scale");

        let empty = Scene::from_parts(Vec::new(), None, 0);
        assert!(
            save_json("Bad", &empty, &camera).is_err(),
            "missing fixtures"
        );

        let mut bad_camera = OrbitCamera::starter();
        bad_camera.distance = f32::INFINITY;
        assert!(
            save_json("Bad", &Scene::starter(), &bad_camera).is_err(),
            "non-finite camera"
        );

        // The valid path still produces a real, loadable file.
        let text = save_json("Good", &Scene::starter(), &camera).expect("valid saves");
        assert!(text.contains(r#""format": "aforge""#));
        assert!(load_json(&text).is_ok());
    }
}
