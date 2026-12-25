//! `.aforge` project files: JSON, format version 2.
//!
//! Shape: `{"format":"aforge","version":2,"name":...,"camera":
//! {target,yaw,pitch,distance},"selected":id|null,"next_id":n,
//! "objects":[{id,name,kind,location,rotation_deg,scale,visible,
//! parent,edited_mesh?,modifiers?}]}` where `kind` is a primitive
//! label ("Cube", ...) or "Camera"/"SunLight". Version 2 adds the
//! optional per-object `edited_mesh` (`{vertices:[[x,y,z],...],
//! faces:[[i,...],...]}`) and `modifiers` stack from edit mode;
//! both are omitted when empty, so a pristine project stays the
//! same size. Version 1 files (no edit-mode fields) still load,
//! with every object a pristine primitive; saving always writes
//! version 2.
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
use crate::edit_mesh::EditMesh;
use crate::modifiers::{Axis, Modifier, ModifierKind};
use crate::scene::{ObjectId, ObjectKind, PrimitiveKind, Scene, SceneObject, Transform};

const FORMAT_NAME: &str = "aforge";
/// Written by save. Load also accepts version 1 (pre-edit-mode).
const FORMAT_VERSION: u32 = 2;
const OLDEST_SUPPORTED_VERSION: u32 = 1;
/// Caps that keep a damaged or hostile file from exhausting the
/// phone: a cloud project is at most 1 MiB, so a mesh past these
/// counts cannot be a real save from this app.
const MAX_MESH_VERTICES: usize = 100_000;
const MAX_MESH_FACES: usize = 100_000;
const MAX_MODIFIERS_PER_OBJECT: usize = 16;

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
    /// Version 2 edit-mode geometry; absent for pristine
    /// primitives and in every version 1 file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    edited_mesh: Option<MeshFile>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    modifiers: Vec<ModifierFile>,
}

#[derive(Serialize, Deserialize)]
struct MeshFile {
    vertices: Vec<[f32; 3]>,
    faces: Vec<Vec<u32>>,
}

/// One modifier in the stack. The `type` tag names the kind;
/// parameters sit beside it so the file stays readable.
#[derive(Serialize, Deserialize)]
struct ModifierFile {
    #[serde(default = "default_visible")]
    enabled: bool,
    #[serde(flatten)]
    kind: ModifierKindFile,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "type")]
enum ModifierKindFile {
    Mirror {
        axis: String,
        #[serde(default)]
        merge: bool,
        #[serde(default)]
        clip: bool,
    },
    Array {
        count: u32,
        offset: [f32; 3],
    },
    Subdivide {
        levels: u8,
    },
    Solidify {
        thickness: f32,
    },
}

impl From<&Modifier> for ModifierFile {
    fn from(modifier: &Modifier) -> Self {
        let kind = match modifier.kind {
            ModifierKind::Mirror { axis, merge, clip } => ModifierKindFile::Mirror {
                axis: axis.label().to_string(),
                merge,
                clip,
            },
            ModifierKind::Array { count, offset } => ModifierKindFile::Array {
                count,
                offset: offset.to_array(),
            },
            ModifierKind::Subdivide { levels } => ModifierKindFile::Subdivide { levels },
            ModifierKind::Solidify { thickness } => ModifierKindFile::Solidify { thickness },
        };
        Self {
            enabled: modifier.enabled,
            kind,
        }
    }
}

impl TryFrom<&ModifierFile> for Modifier {
    type Error = String;

    fn try_from(file: &ModifierFile) -> Result<Self, String> {
        let kind = match &file.kind {
            ModifierKindFile::Mirror { axis, merge, clip } => ModifierKind::Mirror {
                axis: Axis::from_label(axis)
                    .ok_or_else(|| format!("unknown mirror axis {axis:?} in project"))?,
                merge: *merge,
                clip: *clip,
            },
            ModifierKindFile::Array { count, offset } => ModifierKind::Array {
                count: *count,
                offset: Vec3::from_array(*offset),
            },
            ModifierKindFile::Subdivide { levels } => ModifierKind::Subdivide { levels: *levels },
            ModifierKindFile::Solidify { thickness } => ModifierKind::Solidify {
                thickness: *thickness,
            },
        };
        Ok(Self {
            enabled: file.enabled,
            kind,
        })
    }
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
        if !object.is_mesh() && (object.edited_mesh.is_some() || !object.modifiers.is_empty()) {
            return Err(format!(
                "fixture object {} ({:?}) must not have an edited mesh or modifiers in project",
                object.id.0, object.name
            ));
        }
        if let Some(mesh) = &object.edited_mesh {
            validate_edited_mesh(object, mesh)?;
        }
        if object.modifiers.len() > MAX_MODIFIERS_PER_OBJECT {
            return Err(format!(
                "object {} ({:?}) has more than {MAX_MODIFIERS_PER_OBJECT} modifiers in project",
                object.id.0, object.name
            ));
        }
        for modifier in &object.modifiers {
            modifier.kind.validate().map_err(|error| {
                format!(
                    "object {} ({:?}) has an invalid {} modifier in project: {error}",
                    object.id.0,
                    object.name,
                    modifier.kind.label()
                )
            })?;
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

/// Edited-mesh invariants: present meshes are real geometry
/// (at least one face), finite, indices in range, faces of at
/// least 3 distinct vertices, within the size caps. Structural
/// checks live in `EditMesh::validate`; the caps and the
/// non-empty rule are project policy.
fn validate_edited_mesh(object: &SceneObject, mesh: &EditMesh) -> Result<(), String> {
    let who = format!("object {} ({:?})", object.id.0, object.name);
    if mesh.vertices.len() > MAX_MESH_VERTICES || mesh.faces.len() > MAX_MESH_FACES {
        return Err(format!("{who} edited mesh is too large in project"));
    }
    if mesh.faces.is_empty() || mesh.vertices.len() < 3 {
        return Err(format!("{who} edited mesh has no faces in project"));
    }
    mesh.validate()
        .map_err(|error| format!("{who} edited mesh is invalid in project: {error}"))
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
                edited_mesh: object.edited_mesh.as_ref().map(|mesh| MeshFile {
                    vertices: mesh.vertices.iter().map(|v| v.to_array()).collect(),
                    faces: mesh.faces.clone(),
                }),
                modifiers: object.modifiers.iter().map(ModifierFile::from).collect(),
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
    let version = match file.version {
        None => return Err("aforge project is missing its version".to_string()),
        Some(version)
            if !(OLDEST_SUPPORTED_VERSION..=FORMAT_VERSION).contains(&version) =>
        {
            return Err(format!(
                "unsupported aforge version {version} (this build reads versions {OLDEST_SUPPORTED_VERSION} to {FORMAT_VERSION})"
            ))
        }
        Some(version) => version,
    };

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
        // Edit-mode fields exist only from version 2. A version 1
        // file carrying them is not a file this format wrote, so
        // it is rejected rather than half-read.
        if version < 2 && (object.edited_mesh.is_some() || !object.modifiers.is_empty()) {
            return Err(format!(
                "object {} has edit-mode data but the project is version {version}",
                object.id
            ));
        }
        let edited_mesh = object.edited_mesh.as_ref().map(|mesh| EditMesh {
            vertices: mesh.vertices.iter().map(|v| Vec3::from_array(*v)).collect(),
            faces: mesh.faces.clone(),
        });
        let mut modifiers = Vec::with_capacity(object.modifiers.len());
        for modifier in &object.modifiers {
            modifiers.push(Modifier::try_from(modifier)?);
        }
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
            edited_mesh,
            modifiers,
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
    #[test]
    fn version2_round_trip_edited_mesh_and_modifiers() {
        use crate::modifiers::{Axis, Modifier, ModifierKind};
        let mut scene = Scene::starter();
        scene
            .ensure_editable(ObjectId(0))
            .unwrap()
            .extrude_faces(&[0], 1.25)
            .expect("extrude");
        let object = scene.get_mut(ObjectId(0)).unwrap();
        object.modifiers.push(Modifier::new(ModifierKind::Mirror {
            axis: Axis::Y,
            merge: true,
            clip: true,
        }));
        let mut disabled = Modifier::array(4, Vec3::new(0.0, 2.5, 0.0));
        disabled.enabled = false;
        object.modifiers.push(disabled);
        object.modifiers.push(Modifier::subdivide(2));
        object.modifiers.push(Modifier::solidify(-0.2));

        let text = save_json("Edited", &scene, &OrbitCamera::starter()).expect("saves");
        assert!(text.contains(r#""version": 2"#), "{text}");
        assert!(text.contains(r#""edited_mesh""#));
        assert!(text.contains(r#""type": "Mirror""#));
        let (_, loaded, _) = load_json(&text).expect("loads");
        let want = scene.get(ObjectId(0)).unwrap();
        let got = loaded.get(ObjectId(0)).unwrap();
        assert_eq!(got.edited_mesh, want.edited_mesh, "exact mesh round trip");
        assert_eq!(got.modifiers, want.modifiers, "exact stack round trip");
        // Fixtures carry no edit-mode fields.
        assert!(!loaded.get(ObjectId(1)).unwrap().is_edited());
    }

    #[test]
    fn version1_file_migrates_to_pristine() {
        // A file as written by the Phase 1 build.
        let text = r#"{"format":"aforge","version":1,"name":"Old",
            "camera":{"target":[0,0,1],"yaw":0.5,"pitch":0.4,"distance":12},
            "selected":0,"next_id":3,
            "objects":[
                {"id":0,"name":"Cube","kind":"Cube","location":[0,0,1],
                 "rotation_deg":[0,0,0],"scale":[1,1,1],"visible":true,"parent":null},
                {"id":1,"name":"Camera","kind":"Camera","location":[7,-7,5],
                 "rotation_deg":[0,0,0],"scale":[1,1,1],"visible":true,"parent":null},
                {"id":2,"name":"Sun Light","kind":"SunLight","location":[4,-3,8],
                 "rotation_deg":[0,0,0],"scale":[1,1,1],"visible":true,"parent":null}]}"#;
        let (name, scene, _) = load_json(text).expect("v1 loads");
        assert_eq!(name, "Old");
        assert!(!scene.get(ObjectId(0)).unwrap().is_edited());
        assert!(scene.get(ObjectId(0)).unwrap().modifiers.is_empty());
        // Re-saving upgrades to version 2 and still loads.
        let saved = save_json(&name, &scene, &OrbitCamera::starter()).expect("resaves");
        assert!(saved.contains(r#""version": 2"#));
        assert!(load_json(&saved).is_ok());
        // Pristine objects omit the edit-mode fields entirely.
        assert!(!saved.contains("edited_mesh"));
        assert!(!saved.contains("modifiers"));
    }

    #[test]
    fn invalid_edited_mesh_and_modifiers_rejected() {
        let file = |object: &str| {
            format!(
                r#"{{"format":"aforge","version":2,"objects":[
                    {object},
                    {{"id":1,"kind":"Camera"}},
                    {{"id":2,"kind":"SunLight"}}]}}"#
            )
        };
        let mesh = |vertices: &str, faces: &str| {
            format!(
                r#"{{"id":0,"kind":"Cube","edited_mesh":{{"vertices":{vertices},"faces":{faces}}}}}"#
            )
        };
        // Index out of range.
        assert!(load_json(&file(&mesh("[[0,0,0],[1,0,0],[0,1,0]]", "[[0,1,9]]"))).is_err());
        // Face below 3 vertices, repeated vertex, no faces.
        assert!(load_json(&file(&mesh("[[0,0,0],[1,0,0],[0,1,0]]", "[[0,1]]"))).is_err());
        assert!(load_json(&file(&mesh("[[0,0,0],[1,0,0],[0,1,0]]", "[[0,1,1]]"))).is_err());
        assert!(load_json(&file(&mesh("[[0,0,0],[1,0,0],[0,1,0]]", "[]"))).is_err());
        // Non-finite vertex (overflow literal).
        assert!(load_json(&file(&mesh("[[1e999,0,0],[1,0,0],[0,1,0]]", "[[0,1,2]]"))).is_err());
        // A valid triangle mesh loads.
        assert!(load_json(&file(&mesh("[[0,0,0],[1,0,0],[0,1,0]]", "[[0,1,2]]"))).is_ok());
        // Fixture with an edited mesh.
        let fixture_mesh = r#"{"format":"aforge","version":2,"objects":[
            {"id":0,"kind":"Cube"},
            {"id":1,"kind":"Camera","edited_mesh":{"vertices":[[0,0,0],[1,0,0],[0,1,0]],"faces":[[0,1,2]]}},
            {"id":2,"kind":"SunLight"}]}"#;
        assert!(load_json(fixture_mesh).is_err());
        // Modifier parameter sanity.
        for modifiers in [
            r#"[{"enabled":true,"type":"Array","count":0,"offset":[1,0,0]}]"#,
            r#"[{"enabled":true,"type":"Array","count":129,"offset":[1,0,0]}]"#,
            r#"[{"enabled":true,"type":"Subdivide","levels":3}]"#,
            r#"[{"enabled":true,"type":"Solidify","thickness":0}]"#,
            r#"[{"enabled":true,"type":"Mirror","axis":"W","merge":true,"clip":false}]"#,
            r#"[{"enabled":true,"type":"Warp"}]"#,
        ] {
            let object = format!(r#"{{"id":0,"kind":"Cube","modifiers":{modifiers}}}"#);
            assert!(load_json(&file(&object)).is_err(), "{modifiers}");
        }
        // Edit-mode data in a version 1 file is rejected, not half-read.
        let v1_with_mesh = r#"{"format":"aforge","version":1,"objects":[
            {"id":0,"kind":"Cube","edited_mesh":{"vertices":[[0,0,0],[1,0,0],[0,1,0]],"faces":[[0,1,2]]}},
            {"id":1,"kind":"Camera"},{"id":2,"kind":"SunLight"}]}"#;
        assert!(load_json(v1_with_mesh).is_err());
    }

    #[test]
    fn failed_load_leaves_current_scene_untouched() {
        // load_json is pure: the caller only swaps scenes on Ok,
        // so a rejected file cannot damage the open project.
        let mut scene = Scene::starter();
        scene
            .ensure_editable(ObjectId(0))
            .unwrap()
            .extrude_faces(&[0], 1.0)
            .expect("extrude");
        let before = scene.clone();
        let damaged = r#"{"format":"aforge","version":2,"objects":[
            {"id":0,"kind":"Cube","edited_mesh":{"vertices":[[0,0,0]],"faces":[[0,1,2]]}},
            {"id":1,"kind":"Camera"},{"id":2,"kind":"SunLight"}]}"#;
        assert!(load_json(damaged).is_err());
        assert_eq!(scene.objects(), before.objects());
        // Saving a scene with an invalid edited mesh also errors
        // instead of writing a file load would reject.
        scene.get_mut(ObjectId(0)).unwrap().edited_mesh = Some(crate::edit_mesh::EditMesh::new(
            vec![Vec3::ZERO],
            vec![vec![0, 1, 2]],
        ));
        assert!(save_json("Bad", &scene, &OrbitCamera::starter()).is_err());
    }
}
