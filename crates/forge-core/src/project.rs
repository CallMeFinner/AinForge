//! `.aforge` project files: JSON, format version 7.
//!
//! Shape: `{"format":"aforge","version":4,"name":...,"camera":
//! {target,yaw,pitch,distance},"selected":id|null,"next_id":n,
//! "next_material_id":n,"materials":[{id,name,base_color,
//! metallic,roughness,emissive,emissive_strength,texture?}],
//! "animation":{fps,frame_start,frame_end,tracks:[{object,
//! location:[{frame,value,interpolation}],rotation:[...],
//! scale:[...]}]},
//! "objects":[{id,name,kind,location,rotation_deg,scale,visible,
//! parent,edited_mesh?,modifiers?,material_slots?,light?,
//! camera?}]}` where `kind` is a primitive label ("Cube", ...),
//! "Camera" (with a `camera` object holding fov_deg/near/far),
//! or "Light" (with a `light` object naming Sun/Point/Spot and
//! its parameters). A material texture is `{format:"png"|"jpeg",
//! data:"<base64>"}` — the encoded image bytes, capped at
//! 1024px / 1 MiB by the material module. Edited meshes carry
//! optional `face_materials` slot indices parallel to `faces`.
//!
//! Version 2 added the optional per-object `edited_mesh` and
//! `modifiers`; version 1 has neither. Version 3 added the
//! material library, slots, and light objects. Version 4 adds
//! the `animation` block and camera lens settings, and cameras
//! become ordinary objects: several may exist, parented under
//! meshes, keyframed like anything else — or none at all.
//! Version 5 adds armature objects (bones, pose), vertex
//! groups, armature bindings, shape keys, and bone/shape
//! animation tracks. Version 6 adds curve and text objects
//! and per-material node graphs. Version 7 adds geometry
//! node graphs, UV maps/seams, vertex colors, object
//! constraints, bone IK settings, the text font choice,
//! and Empty grouping objects.
//! Older files still load: their `"SunLight"` fixture migrates
//! to a real sun light with the old fixed direction, every mesh
//! gets slot 0 of a fresh default material, the single camera
//! fixture gets default lens settings and is aimed at the saved
//! viewport target (its old rotation meant nothing), animation
//! starts empty at 24 fps, node graphs start absent
//! (flat materials), Phase 7 data starts absent (stroke
//! font, box UVs, unpainted, unconstrained), and saving
//! always writes version 7.
//! Fields from a newer version in an older file are rejected
//! rather than half-read.
//!
//! The `format` tag and a supported `version` are required — a
//! file without them (including `{}`) is rejected rather than
//! guessed at. Other missing fields fall back to sensible
//! defaults so hand-edited files still open. Scene invariants
//! are validated on both load and save (at most 64 cameras and
//! 64 lights, lens/light parameters exactly on their objects,
//! parents are meshes, unique IDs, existing acyclic parents,
//! finite floats, positive scale, material slots and face
//! indices pointing at real materials, animation fps/range/
//! tracks/keys in range and frame order), so a file this build
//! writes always loads, and a damaged file fails with a reason
//! instead of opening as a broken scene. Viewport camera
//! distance/pitch are the exception: they are clamped into the
//! orbit camera's valid range on load.

use std::collections::HashSet;

use base64::Engine as _;
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

use crate::animation::{
    Animation, BoneTrack, Interpolation, Keyframe, ObjectAnimation, ShapeTrack,
};
use crate::camera::{CameraSettings, OrbitCamera, MAX_DISTANCE, MAX_PITCH, MIN_DISTANCE};
use crate::constraints::{AxisMask, Constraint, ObjectConstraint, TrackAxis, MAX_CONSTRAINTS};
use crate::curve::{CurveData, CurvePoint, HandleType};
use crate::edit_mesh::EditMesh;
use crate::geometry_nodes::GeometryNodeGraph;
use crate::material::{
    Light, LightKind, Material, MaterialId, TextureData, TextureFormat, MAX_PROJECT_TEXTURE_BYTES,
};
use crate::material_nodes::{Connection, MathOp, Node, NodeGraph, NodeId, NodeKind};
use crate::modifiers::{Axis, Modifier, ModifierKind};
use crate::paint::VertexColors;
use crate::rig::{
    Armature, ArmatureBinding, Bone, BoneId, BoneIk, ShapeKey, VertexGroup, MAX_BONES,
    MAX_SHAPE_KEYS, MAX_VERTEX_GROUPS,
};
use crate::scene::{
    camera_transform_at, ObjectId, ObjectKind, PrimitiveKind, Scene, SceneObject, Transform,
    MAX_MATERIAL_SLOTS,
};
use crate::text::{TextAlign, TextData, TextFont};
use crate::uv::{SeamEdges, UvMap};

const FORMAT_NAME: &str = "aforge";
/// Written by save. Load also accepts versions 1 (pre-edit-mode),
/// 2 (pre-materials), 3 (pre-animation/cameras), 4
/// (pre-rigging), 5 (pre-curve/text/nodes), and 6
/// (pre-geometry-nodes/UV/paint/constraints), migrating.
const FORMAT_VERSION: u32 = 7;
const OLDEST_SUPPORTED_VERSION: u32 = 1;
/// Caps that keep a damaged or hostile file from exhausting the
/// phone: a cloud project is at most 1 MiB, so a mesh past these
/// counts cannot be a real save from this app.
/// Anything the importer accepts must also save, or autosave
/// stops working for the whole scene.
/// Projects with more edited faces than this are written compactly.
const COMPACT_ABOVE_FACES: usize = 20_000;
const MAX_MESH_VERTICES: usize = crate::import::MAX_IMPORT_VERTICES;
const MAX_MESH_FACES: usize = crate::import::MAX_IMPORT_INDICES / 3;
const MAX_MODIFIERS_PER_OBJECT: usize = 16;
const MAX_MATERIALS: usize = 256;
const MAX_LIGHTS: usize = 64;
const MAX_CAMERAS: usize = 64;
const MAX_ARMATURES: usize = 64;
const MAX_CURVES: usize = 64;
const MAX_TEXTS: usize = 64;
const MAX_EMPTIES: usize = 4096;
const MAX_OBJECTS: usize = 16384;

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
    /// Version 3 material library; absent in older files.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    materials: Vec<MaterialFile>,
    #[serde(default)]
    next_material_id: u32,
    #[serde(default)]
    objects: Vec<ObjectFile>,
    /// Version 4 keyframe animation; absent in older files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    animation: Option<AnimationFile>,
}

#[derive(Serialize, Deserialize)]
struct AnimationFile {
    #[serde(default = "default_fps")]
    fps: u32,
    #[serde(default = "default_frame_start")]
    frame_start: i32,
    #[serde(default = "default_frame_end")]
    frame_end: i32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tracks: Vec<TrackFile>,
    /// Version 5 bone pose tracks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    bone_tracks: Vec<BoneTrackFile>,
    /// Version 5 shape-key value tracks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    shape_tracks: Vec<ShapeTrackFile>,
}

#[derive(Serialize, Deserialize)]
struct BoneTrackFile {
    armature: u32,
    bone: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    rotation: Vec<KeyframeFile>,
}

#[derive(Serialize, Deserialize)]
struct ShapeTrackFile {
    object: u32,
    key_name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    values: Vec<KeyframeFile>,
}

fn default_fps() -> u32 {
    Animation::default().fps
}
fn default_frame_start() -> i32 {
    Animation::default().frame_start
}
fn default_frame_end() -> i32 {
    Animation::default().frame_end
}

#[derive(Serialize, Deserialize)]
struct TrackFile {
    object: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    location: Vec<KeyframeFile>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    rotation: Vec<KeyframeFile>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    scale: Vec<KeyframeFile>,
}

#[derive(Serialize, Deserialize)]
struct KeyframeFile {
    frame: i32,
    value: [f32; 3],
    #[serde(default = "default_interpolation")]
    interpolation: String,
}

fn default_interpolation() -> String {
    Interpolation::Linear.label().to_string()
}

impl From<&Keyframe> for KeyframeFile {
    fn from(key: &Keyframe) -> Self {
        Self {
            frame: key.frame,
            value: key.value.to_array(),
            interpolation: key.interpolation.label().to_string(),
        }
    }
}

impl TryFrom<&KeyframeFile> for Keyframe {
    type Error = String;

    fn try_from(file: &KeyframeFile) -> Result<Self, String> {
        Ok(Self {
            frame: file.frame,
            value: Vec3::from_array(file.value),
            interpolation: Interpolation::from_label(&file.interpolation).ok_or_else(|| {
                format!(
                    "unknown keyframe interpolation {:?} in project",
                    file.interpolation
                )
            })?,
        })
    }
}

#[derive(Serialize, Deserialize)]
struct CameraSettingsFile {
    #[serde(default = "default_fov_deg")]
    fov_deg: f32,
    #[serde(default = "default_near")]
    near: f32,
    #[serde(default = "default_far")]
    far: f32,
}

fn default_fov_deg() -> f32 {
    CameraSettings::default().fov_deg
}
fn default_near() -> f32 {
    CameraSettings::default().near
}
fn default_far() -> f32 {
    CameraSettings::default().far
}

#[derive(Serialize, Deserialize)]
struct MaterialFile {
    id: u32,
    #[serde(default)]
    name: String,
    #[serde(default = "default_base_color")]
    base_color: [f32; 4],
    #[serde(default)]
    metallic: f32,
    #[serde(default = "default_roughness")]
    roughness: f32,
    #[serde(default)]
    emissive: [f32; 3],
    #[serde(default = "default_visible_f32")]
    emissive_strength: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    texture: Option<TextureFile>,
    /// Version 6 material node graph; absent = flat material.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    node_graph: Option<NodeGraphFile>,
}

#[derive(Serialize, Deserialize)]
struct NodeGraphFile {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    nodes: Vec<NodeFile>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    connections: Vec<ConnectionFile>,
    #[serde(default)]
    next_id: u32,
}

#[derive(Serialize, Deserialize)]
struct NodeFile {
    id: u32,
    #[serde(default)]
    name: String,
    #[serde(default)]
    pos: [f32; 2],
    #[serde(flatten)]
    kind: NodeKindFile,
}

/// One node kind in the file. The `type` tag names the kind;
/// parameters sit beside it so the file stays readable.
#[derive(Serialize, Deserialize)]
#[serde(tag = "type")]
enum NodeKindFile {
    Output,
    Color {
        rgba: [f32; 4],
    },
    Value {
        value: f32,
    },
    MixColor {
        factor: f32,
    },
    Noise {
        scale: f32,
        detail: f32,
    },
    Gradient,
    Checker {
        scale: f32,
        color_a: [f32; 4],
        color_b: [f32; 4],
    },
    ImageTexture,
    Bump {
        strength: f32,
    },
    Math {
        op: String,
    },
    Fresnel {
        power: f32,
    },
}

#[derive(Serialize, Deserialize)]
struct ConnectionFile {
    from_node: u32,
    from_socket: String,
    to_node: u32,
    to_socket: String,
}

impl From<&NodeGraph> for NodeGraphFile {
    fn from(graph: &NodeGraph) -> Self {
        Self {
            nodes: graph
                .nodes
                .iter()
                .map(|node| NodeFile {
                    id: node.id.0,
                    name: node.name.clone(),
                    pos: node.pos,
                    kind: match node.kind {
                        NodeKind::Output => NodeKindFile::Output,
                        NodeKind::Color { rgba } => NodeKindFile::Color { rgba },
                        NodeKind::Value { value } => NodeKindFile::Value { value },
                        NodeKind::MixColor { factor } => NodeKindFile::MixColor { factor },
                        NodeKind::Noise { scale, detail } => NodeKindFile::Noise { scale, detail },
                        NodeKind::Gradient => NodeKindFile::Gradient,
                        NodeKind::Checker {
                            scale,
                            color_a,
                            color_b,
                        } => NodeKindFile::Checker {
                            scale,
                            color_a,
                            color_b,
                        },
                        NodeKind::ImageTexture => NodeKindFile::ImageTexture,
                        NodeKind::Bump { strength } => NodeKindFile::Bump { strength },
                        NodeKind::Math { op } => NodeKindFile::Math {
                            op: op.label().to_string(),
                        },
                        NodeKind::Fresnel { power } => NodeKindFile::Fresnel { power },
                    },
                })
                .collect(),
            connections: graph
                .connections
                .iter()
                .map(|connection| ConnectionFile {
                    from_node: connection.from_node.0,
                    from_socket: connection.from_socket.clone(),
                    to_node: connection.to_node.0,
                    to_socket: connection.to_socket.clone(),
                })
                .collect(),
            next_id: graph.next_id,
        }
    }
}

impl TryFrom<&NodeGraphFile> for NodeGraph {
    type Error = String;

    fn try_from(file: &NodeGraphFile) -> Result<Self, String> {
        let mut nodes = Vec::with_capacity(file.nodes.len());
        for node in &file.nodes {
            let kind = match &node.kind {
                NodeKindFile::Output => NodeKind::Output,
                NodeKindFile::Color { rgba } => NodeKind::Color { rgba: *rgba },
                NodeKindFile::Value { value } => NodeKind::Value { value: *value },
                NodeKindFile::MixColor { factor } => NodeKind::MixColor { factor: *factor },
                NodeKindFile::Noise { scale, detail } => NodeKind::Noise {
                    scale: *scale,
                    detail: *detail,
                },
                NodeKindFile::Gradient => NodeKind::Gradient,
                NodeKindFile::Checker {
                    scale,
                    color_a,
                    color_b,
                } => NodeKind::Checker {
                    scale: *scale,
                    color_a: *color_a,
                    color_b: *color_b,
                },
                NodeKindFile::ImageTexture => NodeKind::ImageTexture,
                NodeKindFile::Bump { strength } => NodeKind::Bump {
                    strength: *strength,
                },
                NodeKindFile::Math { op } => NodeKind::Math {
                    op: MathOp::from_label(op)
                        .ok_or_else(|| format!("unknown math op {op:?} in project"))?,
                },
                NodeKindFile::Fresnel { power } => NodeKind::Fresnel { power: *power },
            };
            nodes.push(Node {
                id: NodeId(node.id),
                kind,
                pos: node.pos,
                name: if node.name.is_empty() {
                    kind.label().to_string()
                } else {
                    node.name.clone()
                },
            });
        }
        let graph = NodeGraph {
            nodes,
            connections: file
                .connections
                .iter()
                .map(|connection| Connection {
                    from_node: NodeId(connection.from_node),
                    from_socket: connection.from_socket.clone(),
                    to_node: NodeId(connection.to_node),
                    to_socket: connection.to_socket.clone(),
                })
                .collect(),
            next_id: file.next_id,
        };
        graph.validate()?;
        Ok(graph)
    }
}

fn default_base_color() -> [f32; 4] {
    Material::default_gray(MaterialId(0)).base_color
}
fn default_roughness() -> f32 {
    Material::default_gray(MaterialId(0)).roughness
}
fn default_visible_f32() -> f32 {
    1.0
}

#[derive(Serialize, Deserialize)]
struct TextureFile {
    format: String,
    /// Base64 of the encoded PNG/JPEG bytes.
    data: String,
}

#[derive(Serialize, Deserialize)]
struct LightFile {
    kind: String,
    #[serde(default = "default_light_color")]
    color: [f32; 3],
    #[serde(default = "default_visible_f32")]
    strength: f32,
    #[serde(default = "default_light_radius")]
    radius: f32,
    #[serde(default = "default_light_cone")]
    cone_deg: f32,
    #[serde(default)]
    cast_shadow: bool,
}

fn default_light_color() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}
fn default_light_radius() -> f32 {
    12.0
}
fn default_light_cone() -> f32 {
    45.0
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
    /// Version 3 material slot IDs (meshes only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    material_slots: Vec<u32>,
    /// Version 3 light parameters (lights only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    light: Option<LightFile>,
    /// Version 4 lens settings (cameras only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    camera: Option<CameraSettingsFile>,
    /// Version 5 bones (armatures only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    armature: Option<ArmatureFile>,
    /// Version 5 shape keys (meshes only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    shape_keys: Vec<ShapeKeyFile>,
    /// Version 5 vertex groups (meshes only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    vertex_groups: Vec<VertexGroupFile>,
    /// Version 5 armature binding (meshes only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    armature_binding: Option<BindingFile>,
    /// Version 6 curve data (curve objects only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    curve: Option<CurveFile>,
    /// Version 6 text data (text objects only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    text: Option<TextFile>,
    /// Version 7 geometry node graph (geometry objects only).
    /// Stored as the graph's own serde shape; validated on load.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    geometry_nodes: Option<GeometryNodeGraph>,
    /// Version 7 authored UV map (geometry objects only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    uv_map: Option<UvMap>,
    /// Version 7 UV seam edges (geometry objects only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    uv_seams: Option<SeamEdges>,
    /// Version 7 vertex colors (geometry objects only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    vertex_colors: Option<VertexColors>,
    /// Version 7 object constraints (any object).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    constraints: Vec<ConstraintFile>,
}

/// One stored constraint. The `type` tag names the kind;
/// target/parameters sit beside it so the file stays readable.
#[derive(Serialize, Deserialize)]
struct ConstraintFile {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    target: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    offset: Option<[f32; 3]>,
    #[serde(default = "default_axes")]
    axes: [bool; 3],
    #[serde(default = "default_visible_f32")]
    influence: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    min: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    track: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    up: Option<String>,
}

fn default_axes() -> [bool; 3] {
    [true, true, true]
}

impl From<&ObjectConstraint> for ConstraintFile {
    fn from(stored: &ObjectConstraint) -> Self {
        let axes_of = |axes: AxisMask| [axes.x, axes.y, axes.z];
        let mut file = ConstraintFile {
            kind: stored.label().to_string(),
            target: stored.target.map(|id| id.0),
            offset: None,
            axes: default_axes(),
            influence: stored.constraint.influence(),
            min: None,
            max: None,
            track: None,
            up: None,
        };
        match stored.constraint {
            Constraint::CopyLocation { offset, axes, .. } => {
                file.offset = Some(offset.to_array());
                file.axes = axes_of(axes);
            }
            Constraint::CopyRotation { axes, .. } => file.axes = axes_of(axes),
            Constraint::LimitLocation { min, max, axes, .. } => {
                file.min = Some(min.to_array());
                file.max = Some(max.to_array());
                file.axes = axes_of(axes);
            }
            Constraint::LimitRotation {
                min_deg,
                max_deg,
                axes,
                ..
            } => {
                file.min = Some(min_deg.to_array());
                file.max = Some(max_deg.to_array());
                file.axes = axes_of(axes);
            }
            Constraint::TrackTo { track, up, .. } => {
                file.track = Some(track.label().to_string());
                file.up = Some(up.label().to_string());
            }
        }
        file
    }
}

impl TryFrom<&ConstraintFile> for ObjectConstraint {
    type Error = String;

    fn try_from(file: &ConstraintFile) -> Result<Self, String> {
        let axes = AxisMask {
            x: file.axes[0],
            y: file.axes[1],
            z: file.axes[2],
        };
        let influence = file.influence;
        let need = |value: Option<[f32; 3]>, what: &str| {
            value
                .map(Vec3::from_array)
                .ok_or_else(|| format!("constraint {:?} is missing {what} in project", file.kind))
        };
        // Target snapshots start at zero; evaluation fills
        // them from the target object every frame.
        let constraint = match file.kind.as_str() {
            "Copy Location" => Constraint::CopyLocation {
                target: Vec3::ZERO,
                offset: file.offset.map(Vec3::from_array).unwrap_or(Vec3::ZERO),
                axes,
                influence,
            },
            "Copy Rotation" => Constraint::CopyRotation {
                target_deg: Vec3::ZERO,
                axes,
                influence,
            },
            "Limit Location" => Constraint::LimitLocation {
                min: need(file.min, "min")?,
                max: need(file.max, "max")?,
                axes,
                influence,
            },
            "Limit Rotation" => Constraint::LimitRotation {
                min_deg: need(file.min, "min")?,
                max_deg: need(file.max, "max")?,
                axes,
                influence,
            },
            "Track To" => Constraint::TrackTo {
                target: Vec3::ZERO,
                track: file
                    .track
                    .as_deref()
                    .and_then(TrackAxis::from_label)
                    .ok_or_else(|| "track to constraint has unknown track axis".to_string())?,
                up: file
                    .up
                    .as_deref()
                    .and_then(TrackAxis::from_label)
                    .ok_or_else(|| "track to constraint has unknown up axis".to_string())?,
                influence,
            },
            other => return Err(format!("unknown constraint type {other:?} in project")),
        };
        Ok(ObjectConstraint {
            target: file.target.map(ObjectId),
            constraint,
        })
    }
}

#[derive(Serialize, Deserialize)]
struct CurveFile {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    points: Vec<CurvePointFile>,
    #[serde(default)]
    cyclic: bool,
    #[serde(default = "default_curve_resolution")]
    resolution: u32,
    #[serde(default)]
    bevel_depth: f32,
    #[serde(default)]
    bevel_resolution: u32,
    #[serde(default)]
    extrude: f32,
    #[serde(default = "default_visible_f32")]
    taper: f32,
}

fn default_curve_resolution() -> u32 {
    12
}

#[derive(Serialize, Deserialize)]
struct CurvePointFile {
    co: [f32; 3],
    #[serde(default)]
    handle_left: [f32; 3],
    #[serde(default)]
    handle_right: [f32; 3],
    #[serde(default = "default_handle_type")]
    handle_type: String,
}

fn default_handle_type() -> String {
    HandleType::Auto.label().to_string()
}

#[derive(Serialize, Deserialize)]
struct TextFile {
    #[serde(default)]
    body: String,
    #[serde(default = "default_visible_f32")]
    size: f32,
    #[serde(default)]
    extrude: f32,
    #[serde(default)]
    bevel: f32,
    #[serde(default = "default_text_align")]
    align: String,
    #[serde(default = "default_line_spacing")]
    line_spacing: f32,
    /// Version 7 font choice; absent = stroke font.
    #[serde(default = "default_text_font")]
    font: String,
}

fn default_text_font() -> String {
    TextFont::Stroke.label().to_string()
}

fn default_text_align() -> String {
    TextAlign::Left.label().to_string()
}
fn default_line_spacing() -> f32 {
    1.25
}

#[derive(Serialize, Deserialize)]
struct ArmatureFile {
    #[serde(default)]
    next_bone_id: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    bones: Vec<BoneFile>,
}

#[derive(Serialize, Deserialize)]
struct BoneFile {
    id: u32,
    #[serde(default)]
    name: String,
    head: [f32; 3],
    tail: [f32; 3],
    #[serde(default)]
    parent: Option<u32>,
    #[serde(default)]
    pose_rotation_deg: [f32; 3],
    /// Version 7 two-bone IK settings (end bone only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ik: Option<IkFile>,
}

#[derive(Serialize, Deserialize)]
struct IkFile {
    #[serde(default)]
    target: Option<u32>,
    #[serde(default = "default_visible_f32")]
    influence: f32,
    #[serde(default)]
    stretch: bool,
}

#[derive(Serialize, Deserialize)]
struct ShapeKeyFile {
    name: String,
    #[serde(default)]
    value: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    deltas: Vec<[f32; 3]>,
}

#[derive(Serialize, Deserialize)]
struct VertexGroupFile {
    name: String,
    #[serde(default)]
    bone: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    weights: Vec<f32>,
}

#[derive(Serialize, Deserialize)]
struct BindingFile {
    armature: u32,
    bind_mesh_world: [f32; 16],
    bind_armature_world: [f32; 16],
}

#[derive(Serialize, Deserialize)]
struct MeshFile {
    vertices: Vec<[f32; 3]>,
    faces: Vec<Vec<u32>>,
    /// Version 3 material slot per face; omitted when every
    /// face is slot 0.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    face_materials: Vec<u16>,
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
fn check_texture_budget(decoded_bytes: usize) -> Result<(), String> {
    if decoded_bytes > MAX_PROJECT_TEXTURE_BYTES {
        return Err(format!(
            "project textures are over the {} MiB total cap",
            MAX_PROJECT_TEXTURE_BYTES / (1024 * 1024)
        ));
    }
    Ok(())
}

fn validate_objects(
    objects: &[SceneObject],
    materials: &[Material],
    animation: &Animation,
) -> Result<(), String> {
    if materials.is_empty() || materials.len() > MAX_MATERIALS {
        return Err(format!(
            "project must contain 1 to {MAX_MATERIALS} materials, found {}",
            materials.len()
        ));
    }
    // Shared textures (one Arc behind several materials, the
    // usual import shape) count once: that is the decoded
    // memory actually held, and counting per material made
    // valid imports fail autosave.
    let mut seen_textures: HashSet<*const crate::material::TextureData> = HashSet::new();
    check_texture_budget(
        materials
            .iter()
            .filter_map(|material| material.texture.as_ref())
            .filter(|texture| seen_textures.insert(std::sync::Arc::as_ptr(texture)))
            .map(|texture| texture.rgba.len())
            .sum(),
    )?;
    let mut seen_materials = HashSet::new();
    for material in materials {
        if !seen_materials.insert(material.id) {
            return Err(format!(
                "duplicate material id {} in project",
                material.id.0
            ));
        }
        if material.id.0 == u32::MAX {
            return Err("material id is too large in project".to_string());
        }
        material.validate()?;
    }
    let mut seen_ids = HashSet::new();
    let mut cameras = 0;
    let mut lights = 0;
    let mut armatures = 0;
    let mut curves = 0;
    let mut texts = 0;
    let mut empties = 0;
    if objects.len() > MAX_OBJECTS {
        return Err(format!(
            "project has {} objects, over the {MAX_OBJECTS} cap",
            objects.len()
        ));
    }
    for object in objects {
        if !seen_ids.insert(object.id) {
            return Err(format!("duplicate object id {} in project", object.id.0));
        }
        if object.id.0 == u32::MAX {
            return Err("object id is too large in project".to_string());
        }
        match object.kind {
            ObjectKind::Camera => cameras += 1,
            ObjectKind::Light(_) => lights += 1,
            ObjectKind::Mesh(_) => {}
            ObjectKind::Armature => armatures += 1,
            ObjectKind::Curve => curves += 1,
            ObjectKind::Text => texts += 1,
            ObjectKind::Empty => empties += 1,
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
        if !object.is_mesh()
            && (object.edited_mesh.is_some()
                || !object.shape_keys.is_empty()
                || !object.vertex_groups.is_empty()
                || object.armature_binding.is_some())
        {
            return Err(format!(
                "non-mesh object {} ({:?}) must not have an edited mesh, shape keys, vertex groups, or an armature binding in project",
                object.id.0, object.name
            ));
        }
        if !object.has_geometry()
            && (object.geometry_nodes.is_some()
                || object.uv_map.is_some()
                || !object.uv_seams.is_empty()
                || object.vertex_colors.is_some())
        {
            return Err(format!(
                "fixture object {} ({:?}) must not have geometry nodes, UV data, or vertex colors in project",
                object.id.0, object.name
            ));
        }
        // Phase 7 data validates against the base mesh.
        if object.has_geometry()
            && (object.geometry_nodes.is_some()
                || object.uv_map.is_some()
                || !object.uv_seams.is_empty()
                || object.vertex_colors.is_some())
        {
            if let Some(graph) = &object.geometry_nodes {
                graph.validate().map_err(|error| {
                    format!(
                        "object {} ({:?}) geometry nodes: {error}",
                        object.id.0, object.name
                    )
                })?;
            }
            let base = object.base_mesh().unwrap_or_default();
            if let Some(uv) = &object.uv_map {
                uv.validate(&base).map_err(|error| {
                    format!("object {} ({:?}) uv map: {error}", object.id.0, object.name)
                })?;
            }
            if !object.uv_seams.is_empty() {
                object.uv_seams.validate(&base).map_err(|error| {
                    format!(
                        "object {} ({:?}) uv seams: {error}",
                        object.id.0, object.name
                    )
                })?;
            }
            if let Some(colors) = &object.vertex_colors {
                colors.validate(&base).map_err(|error| {
                    format!(
                        "object {} ({:?}) vertex colors: {error}",
                        object.id.0, object.name
                    )
                })?;
            }
        }
        if object.constraints.len() > MAX_CONSTRAINTS {
            return Err(format!(
                "object {} ({:?}) has over {MAX_CONSTRAINTS} constraints in project",
                object.id.0, object.name
            ));
        }
        for constraint in &object.constraints {
            constraint.validate().map_err(|error| {
                format!(
                    "object {} ({:?}) constraint: {error}",
                    object.id.0, object.name
                )
            })?;
            if constraint.target == Some(object.id) {
                return Err(format!(
                    "object {} ({:?}) constrains itself in project",
                    object.id.0, object.name
                ));
            }
        }
        if !object.has_geometry() && !object.modifiers.is_empty() {
            return Err(format!(
                "fixture object {} ({:?}) must not have modifiers in project",
                object.id.0, object.name
            ));
        }
        // Curve/text data exactly on its kind, inside its caps.
        match (object.is_curve(), &object.curve) {
            (true, Some(curve)) => {
                curve.validate().map_err(|error| {
                    format!("curve object {} ({:?}): {error}", object.id.0, object.name)
                })?;
            }
            (false, None) => {}
            _ => {
                return Err(format!(
                    "object {} ({:?}) curve data does not match its kind in project",
                    object.id.0, object.name
                ));
            }
        }
        match (object.is_text(), &object.text) {
            (true, Some(text)) => {
                text.validate().map_err(|error| {
                    format!("text object {} ({:?}): {error}", object.id.0, object.name)
                })?;
            }
            (false, None) => {}
            _ => {
                return Err(format!(
                    "object {} ({:?}) text data does not match its kind in project",
                    object.id.0, object.name
                ));
            }
        }
        // Bones exactly on armature objects, valid chain.
        match (object.is_armature(), &object.armature) {
            (true, Some(armature)) => {
                armature.validate().map_err(|error| {
                    format!(
                        "armature object {} ({:?}): {error}",
                        object.id.0, object.name
                    )
                })?;
                if armature.bones.len() > MAX_BONES {
                    return Err(format!(
                        "armature {} has over {MAX_BONES} bones",
                        object.id.0
                    ));
                }
            }
            (false, None) => {}
            _ => {
                return Err(format!(
                    "object {} ({:?}) armature data does not match its kind in project",
                    object.id.0, object.name
                ));
            }
        }
        // Shape keys / vertex groups: caps, lengths parallel to
        // the base mesh, finite, values in range, unique names.
        if object.is_mesh() {
            // `base_mesh` copies the whole mesh, so only ask for
            // it when there is data to check against it, and
            // read an edited mesh's count in place: a rigged
            // heavy import must not copy itself on every save.
            let base_count = if object.shape_keys.is_empty() && object.vertex_groups.is_empty() {
                0
            } else if let Some(mesh) = &object.edited_mesh {
                mesh.vertices.len()
            } else {
                object.base_mesh().map_or(0, |base| base.vertices.len())
            };
            if object.shape_keys.len() > MAX_SHAPE_KEYS {
                return Err(format!(
                    "object {} has over {MAX_SHAPE_KEYS} shape keys",
                    object.id.0
                ));
            }
            let mut key_names = HashSet::new();
            for key in &object.shape_keys {
                if !key_names.insert(&key.name) {
                    return Err(format!(
                        "object {} duplicate shape key {:?}",
                        object.id.0, key.name
                    ));
                }
                if key.deltas.len() != base_count {
                    return Err(format!(
                        "object {} shape key {:?} has {} deltas for {base_count} base vertices in project",
                        object.id.0, key.name, key.deltas.len()
                    ));
                }
                if !(0.0..=1.0).contains(&key.value) || key.deltas.iter().any(|d| !d.is_finite()) {
                    return Err(format!(
                        "object {} shape key {:?} value/deltas out of range",
                        object.id.0, key.name
                    ));
                }
            }
            if object.vertex_groups.len() > MAX_VERTEX_GROUPS {
                return Err(format!(
                    "object {} has over {MAX_VERTEX_GROUPS} vertex groups",
                    object.id.0
                ));
            }
            for group in &object.vertex_groups {
                if group.weights.len() != base_count {
                    return Err(format!(
                        "object {} vertex group {:?} has {} weights for {base_count} base vertices in project",
                        object.id.0, group.name, group.weights.len()
                    ));
                }
                if group.weights.iter().any(|w| !(0.0..=1.0).contains(w)) {
                    return Err(format!(
                        "object {} vertex group {:?} weight out of range",
                        object.id.0, group.name
                    ));
                }
            }
            if let Some(binding) = &object.armature_binding {
                if binding.armature == object.id {
                    return Err(format!(
                        "object {} is bound to itself in project",
                        object.id.0
                    ));
                }
                if !binding.bind_mesh_world.is_finite() || !binding.bind_armature_world.is_finite()
                {
                    return Err(format!(
                        "object {} binding matrices are not finite",
                        object.id.0
                    ));
                }
            }
        }
        // Material slots: geometry holds 1..=cap real
        // materials, everything else holds none.
        if object.has_geometry() {
            if object.material_slots.is_empty() || object.material_slots.len() > MAX_MATERIAL_SLOTS
            {
                return Err(format!(
                    "geometry object {} ({:?}) must have 1 to {MAX_MATERIAL_SLOTS} material slots in project",
                    object.id.0, object.name
                ));
            }
            for slot in &object.material_slots {
                if !seen_materials.contains(slot) {
                    return Err(format!(
                        "object {} ({:?}) material slot {} does not exist in project",
                        object.id.0, object.name, slot.0
                    ));
                }
            }
        } else if !object.material_slots.is_empty() {
            return Err(format!(
                "fixture object {} ({:?}) must not have material slots in project",
                object.id.0, object.name
            ));
        }
        // Light parameters exactly on light objects, kind agreeing.
        match (object.light_kind(), &object.light) {
            (Some(kind), Some(light)) if light.kind == kind => {
                light.validate().map_err(|error| {
                    format!("light object {} ({:?}): {error}", object.id.0, object.name)
                })?;
            }
            (None, None) => {}
            _ => {
                return Err(format!(
                    "object {} ({:?}) light parameters do not match its kind in project",
                    object.id.0, object.name
                ));
            }
        }
        // Lens settings exactly on camera objects, in range.
        match (object.is_camera(), &object.camera) {
            (true, Some(settings)) => {
                settings.validate().map_err(|error| {
                    format!("camera object {} ({:?}): {error}", object.id.0, object.name)
                })?;
            }
            (false, None) => {}
            _ => {
                return Err(format!(
                    "object {} ({:?}) camera settings do not match its kind in project",
                    object.id.0, object.name
                ));
            }
        }
        if let Some(mesh) = &object.edited_mesh {
            if mesh
                .face_materials
                .iter()
                .any(|&slot| slot as usize >= object.material_slots.len())
            {
                return Err(format!(
                    "object {} ({:?}) has a face material slot out of range in project",
                    object.id.0, object.name
                ));
            }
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
    if cameras > MAX_CAMERAS {
        return Err(format!(
            "project has {cameras} cameras, over the {MAX_CAMERAS} cap"
        ));
    }
    if armatures > MAX_ARMATURES {
        return Err(format!(
            "project has {armatures} armatures, over the {MAX_ARMATURES} cap"
        ));
    }
    if curves > MAX_CURVES {
        return Err(format!(
            "project has {curves} curves, over the {MAX_CURVES} cap"
        ));
    }
    if texts > MAX_TEXTS {
        return Err(format!(
            "project has {texts} text objects, over the {MAX_TEXTS} cap"
        ));
    }
    if empties > MAX_EMPTIES {
        return Err(format!(
            "project has {empties} empty objects, over the {MAX_EMPTIES} cap"
        ));
    }
    if lights > MAX_LIGHTS {
        return Err(format!(
            "project has {lights} lights, over the {MAX_LIGHTS} cap"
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
                Some(parent)
                    if parent.has_geometry() || parent.is_armature() || parent.is_empty() =>
                {
                    current = parent.parent
                }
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
    animation.validate(|id| seen_ids.contains(&id))?;
    for object in objects {
        if let Some(binding) = &object.armature_binding {
            match objects.iter().find(|o| o.id == binding.armature) {
                Some(target) if target.is_armature() => {}
                _ => {
                    return Err(format!(
                        "object {} armature binding points at missing/non-armature {} in project",
                        object.id.0, binding.armature.0
                    ))
                }
            }
        }
    }
    for object in objects {
        for constraint in &object.constraints {
            if let Some(target) = constraint.target {
                if !seen_ids.contains(&target) {
                    return Err(format!(
                        "object {} constraint target {} does not exist in project",
                        object.id.0, target.0
                    ));
                }
            }
        }
        if let Some(armature) = &object.armature {
            for bone in &armature.bones {
                if let Some(ik) = &bone.ik {
                    if let Some(target) = ik.target {
                        if target == object.id || !seen_ids.contains(&target) {
                            return Err(format!(
                                "bone {:?} IK target {} is missing or its own armature in project",
                                bone.name, target.0
                            ));
                        }
                    }
                }
            }
        }
    }
    for track in &animation.bone_tracks {
        let exists = objects
            .iter()
            .find(|o| o.id == track.armature)
            .and_then(|o| o.armature.as_ref())
            .is_some_and(|armature| armature.bone(track.bone).is_some());
        if !exists {
            return Err(format!(
                "bone track points at missing bone {} on object {} in project",
                track.bone.0, track.armature.0
            ));
        }
    }
    for track in &animation.shape_tracks {
        let exists = objects
            .iter()
            .find(|o| o.id == track.object)
            .is_some_and(|o| o.shape_keys.iter().any(|key| key.name == track.key_name));
        if !exists {
            return Err(format!(
                "shape track points at missing key {:?} on object {} in project",
                track.key_name, track.object.0
            ));
        }
    }
    Ok(())
}

/// The object and material count caps a save enforces. Editor
/// actions that add to a scene check this first: a scene past
/// any cap can no longer be saved or autosaved at all.
pub fn check_save_limits(scene: &Scene) -> Result<(), String> {
    let mut counts = [0usize; 6];
    for object in scene.objects() {
        let index = match object.kind {
            ObjectKind::Camera => 0,
            ObjectKind::Light(_) => 1,
            ObjectKind::Armature => 2,
            ObjectKind::Curve => 3,
            ObjectKind::Text => 4,
            ObjectKind::Empty => 5,
            ObjectKind::Mesh(_) => continue,
        };
        counts[index] += 1;
    }
    let limits = [
        ("cameras", MAX_CAMERAS),
        ("lights", MAX_LIGHTS),
        ("armatures", MAX_ARMATURES),
        ("curves", MAX_CURVES),
        ("text objects", MAX_TEXTS),
        ("empties", MAX_EMPTIES),
    ];
    for (count, (what, max)) in counts.into_iter().zip(limits) {
        if count > max {
            return Err(format!("Limit is {max} {what}"));
        }
    }
    if scene.objects().len() > MAX_OBJECTS {
        return Err(format!("Limit is {MAX_OBJECTS} objects"));
    }
    if scene.materials().len() > MAX_MATERIALS {
        return Err(format!("Limit is {MAX_MATERIALS} materials"));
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
    let mut bytes = Vec::new();
    save_to_writer(&mut bytes, name, scene, camera)?;
    String::from_utf8(bytes).map_err(|e| format!("could not serialize project: {e}"))
}

/// Same output as [`save_json`], written as it is produced, so a
/// heavy scene never needs the whole file in memory.
pub fn save_to_writer(
    writer: &mut dyn std::io::Write,
    name: &str,
    scene: &Scene,
    camera: &OrbitCamera,
) -> Result<(), String> {
    validate_objects(scene.objects(), scene.materials(), &scene.animation)?;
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
        materials: scene
            .materials()
            .iter()
            .map(|material| MaterialFile {
                id: material.id.0,
                name: material.name.clone(),
                base_color: material.base_color,
                metallic: material.metallic,
                roughness: material.roughness,
                emissive: material.emissive,
                emissive_strength: material.emissive_strength,
                texture: material.texture.as_ref().map(|texture| TextureFile {
                    format: texture.format.label().to_string(),
                    data: base64::engine::general_purpose::STANDARD.encode(&texture.encoded),
                }),
                node_graph: material.node_graph.as_ref().map(NodeGraphFile::from),
            })
            .collect(),
        next_material_id: scene.next_material_id(),
        objects: scene
            .objects()
            .iter()
            .map(|object| ObjectFile {
                id: object.id.0,
                name: object.name.clone(),
                kind: match object.kind {
                    ObjectKind::Mesh(kind) => kind.label().to_string(),
                    ObjectKind::Camera => "Camera".to_string(),
                    ObjectKind::Light(_) => "Light".to_string(),
                    ObjectKind::Armature => "Armature".to_string(),
                    ObjectKind::Curve => "Curve".to_string(),
                    ObjectKind::Text => "Text".to_string(),
                    ObjectKind::Empty => "Empty".to_string(),
                },
                location: object.transform.location.to_array(),
                rotation_deg: object.transform.rotation_deg.to_array(),
                scale: object.transform.scale.to_array(),
                visible: object.visible,
                parent: object.parent.map(|id| id.0),
                edited_mesh: object.edited_mesh.as_ref().map(|mesh| MeshFile {
                    vertices: mesh.vertices.iter().map(|v| v.to_array()).collect(),
                    faces: mesh.faces.clone(),
                    face_materials: mesh.face_materials.clone(),
                }),
                modifiers: object.modifiers.iter().map(ModifierFile::from).collect(),
                material_slots: object.material_slots.iter().map(|id| id.0).collect(),
                light: object.light.map(|light| LightFile {
                    kind: light.kind.label().to_string(),
                    color: light.color,
                    strength: light.strength,
                    radius: light.radius,
                    cone_deg: light.cone_deg,
                    cast_shadow: light.cast_shadow,
                }),
                camera: object.camera.map(|settings| CameraSettingsFile {
                    fov_deg: settings.fov_deg,
                    near: settings.near,
                    far: settings.far,
                }),
                armature: object.armature.as_ref().map(|armature| ArmatureFile {
                    next_bone_id: armature.next_bone_id,
                    bones: armature
                        .bones
                        .iter()
                        .map(|bone| BoneFile {
                            id: bone.id.0,
                            name: bone.name.clone(),
                            head: bone.head.to_array(),
                            tail: bone.tail.to_array(),
                            parent: bone.parent.map(|id| id.0),
                            pose_rotation_deg: bone.pose_rotation_deg.to_array(),
                            ik: bone.ik.map(|ik| IkFile {
                                target: ik.target.map(|id| id.0),
                                influence: ik.influence,
                                stretch: ik.stretch,
                            }),
                        })
                        .collect(),
                }),
                shape_keys: object
                    .shape_keys
                    .iter()
                    .map(|key| ShapeKeyFile {
                        name: key.name.clone(),
                        value: key.value,
                        deltas: key.deltas.iter().map(|d| d.to_array()).collect(),
                    })
                    .collect(),
                vertex_groups: object
                    .vertex_groups
                    .iter()
                    .map(|group| VertexGroupFile {
                        name: group.name.clone(),
                        bone: group.bone.map(|id| id.0),
                        weights: group.weights.clone(),
                    })
                    .collect(),
                armature_binding: object.armature_binding.map(|binding| BindingFile {
                    armature: binding.armature.0,
                    bind_mesh_world: binding.bind_mesh_world.to_cols_array(),
                    bind_armature_world: binding.bind_armature_world.to_cols_array(),
                }),
                curve: object.curve.as_ref().map(|curve| CurveFile {
                    points: curve
                        .points
                        .iter()
                        .map(|point| CurvePointFile {
                            co: point.co.to_array(),
                            handle_left: point.handle_left.to_array(),
                            handle_right: point.handle_right.to_array(),
                            handle_type: point.handle_type.label().to_string(),
                        })
                        .collect(),
                    cyclic: curve.cyclic,
                    resolution: curve.resolution,
                    bevel_depth: curve.bevel_depth,
                    bevel_resolution: curve.bevel_resolution,
                    extrude: curve.extrude,
                    taper: curve.taper,
                }),
                text: object.text.as_ref().map(|text| TextFile {
                    body: text.body.clone(),
                    size: text.size,
                    extrude: text.extrude,
                    bevel: text.bevel,
                    align: text.align.label().to_string(),
                    line_spacing: text.line_spacing,
                    font: text.font.label().to_string(),
                }),
                geometry_nodes: object.geometry_nodes.clone(),
                uv_map: object.uv_map.as_deref().cloned(),
                uv_seams: if object.uv_seams.is_empty() {
                    None
                } else {
                    Some(object.uv_seams.clone())
                },
                vertex_colors: object.vertex_colors.clone(),
                constraints: object
                    .constraints
                    .iter()
                    .map(ConstraintFile::from)
                    .collect(),
            })
            .collect(),
        animation: Some(AnimationFile {
            fps: scene.animation.fps,
            frame_start: scene.animation.frame_start,
            frame_end: scene.animation.frame_end,
            tracks: scene
                .animation
                .tracks
                .iter()
                .map(|track| TrackFile {
                    object: track.object.0,
                    location: track.location.iter().map(KeyframeFile::from).collect(),
                    rotation: track.rotation.iter().map(KeyframeFile::from).collect(),
                    scale: track.scale.iter().map(KeyframeFile::from).collect(),
                })
                .collect(),
            bone_tracks: scene
                .animation
                .bone_tracks
                .iter()
                .map(|track| BoneTrackFile {
                    armature: track.armature.0,
                    bone: track.bone.0,
                    rotation: track.rotation.iter().map(KeyframeFile::from).collect(),
                })
                .collect(),
            shape_tracks: scene
                .animation
                .shape_tracks
                .iter()
                .map(|track| ShapeTrackFile {
                    object: track.object.0,
                    key_name: track.key_name.clone(),
                    values: track.values.iter().map(KeyframeFile::from).collect(),
                })
                .collect(),
        }),
    };
    // Indenting puts every coordinate on its own line, which
    // multiplies a heavy mesh's file size, so those stay compact.
    let heavy = scene
        .objects()
        .iter()
        .filter_map(|object| object.edited_mesh.as_ref())
        .map(|mesh| mesh.faces.len())
        .sum::<usize>()
        > COMPACT_ABOVE_FACES;
    let written = if heavy {
        serde_json::to_writer(writer, &file)
    } else {
        serde_json::to_writer_pretty(writer, &file)
    };
    written.map_err(|e| format!("could not serialize project: {e}"))
}

pub fn load_json(text: &str) -> Result<(String, Scene, OrbitCamera), String> {
    load_json_inner(text, false).map(|(name, scene, camera, _)| (name, scene, camera))
}

/// Like `load_json`, but textures past the total budget are dropped
/// (material kept, texture removed) instead of rejecting the whole
/// project. Returns how many were dropped so the caller can warn
/// and keep the original file. Used for autosave recovery: losing
/// a few textures beats losing the scene.
pub fn load_json_recovering_textures(
    text: &str,
) -> Result<(String, Scene, OrbitCamera, usize), String> {
    load_json_inner(text, true)
}

fn load_json_inner(
    text: &str,
    drop_over_budget_textures: bool,
) -> Result<(String, Scene, OrbitCamera, usize), String> {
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

    // Animation and camera lens settings exist only from
    // version 4; an older file carrying them is rejected.
    if version < 4 && file.animation.is_some() {
        return Err(format!("project has animation but is version {version}"));
    }
    if version < 5 {
        let has_rig = file.objects.iter().any(|object| {
            object.armature.is_some()
                || !object.shape_keys.is_empty()
                || !object.vertex_groups.is_empty()
                || object.armature_binding.is_some()
                || object.kind == "Armature"
        }) || file.animation.as_ref().is_some_and(|animation| {
            !animation.bone_tracks.is_empty() || !animation.shape_tracks.is_empty()
        });
        if has_rig {
            return Err(format!("project has rigging data but is version {version}"));
        }
    }
    if version < 6 {
        let has_phase6 = file
            .materials
            .iter()
            .any(|material| material.node_graph.is_some())
            || file.objects.iter().any(|object| {
                object.curve.is_some()
                    || object.text.is_some()
                    || object.kind == "Curve"
                    || object.kind == "Text"
            });
        if has_phase6 {
            return Err(format!(
                "project has curve/text/node data but is version {version}"
            ));
        }
    }
    if version < 7 {
        let has_phase7 = file.objects.iter().any(|object| {
            object.geometry_nodes.is_some()
                || object.uv_map.is_some()
                || object.uv_seams.is_some()
                || object.vertex_colors.is_some()
                || !object.constraints.is_empty()
                || object.kind == "Empty"
                || object
                    .armature
                    .as_ref()
                    .is_some_and(|armature| armature.bones.iter().any(|bone| bone.ik.is_some()))
                || object
                    .text
                    .as_ref()
                    .is_some_and(|text| text.font != TextFont::Stroke.label())
        });
        if has_phase7 {
            return Err(format!(
                "project has geometry-node/UV/paint/constraint data but is version {version}"
            ));
        }
    }
    // Material library. Versions 1/2 predate materials: they
    // migrate to one default material every mesh slots into.
    // A version 3 file must carry its library.
    if version < 3 && !file.materials.is_empty() {
        return Err(format!("project has materials but is version {version}"));
    }
    if file.materials.len() > MAX_MATERIALS {
        return Err(format!("project has over {MAX_MATERIALS} materials"));
    }
    let mut texture_bytes = 0usize;
    let mut dropped_textures = 0usize;
    // Identical encoded textures decode once and share one Arc,
    // matching save-side validation (shared counts once).
    let mut decoded_textures: Vec<std::sync::Arc<crate::material::TextureData>> = Vec::new();
    let mut materials: Vec<Material> = Vec::with_capacity(file.materials.len());
    for material in &file.materials {
        let texture = match &material.texture {
            Some(texture) => {
                let format = TextureFormat::from_label(&texture.format).ok_or_else(|| {
                    format!("unknown texture format {:?} in project", texture.format)
                })?;
                // Reject absurd base64 before decoding it: the
                // encoded cap is 1 MiB, so ~1.4M chars is max.
                if texture.data.len() > 1_500_000 {
                    return Err("texture data is over the per-texture cap in project".to_string());
                }
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(&texture.data)
                    .map_err(|_| "texture data is not valid base64 in project".to_string())?;
                let decoded = match decoded_textures.iter().find(|kept| kept.encoded == bytes) {
                    Some(kept) => kept.clone(),
                    None => {
                        let decoded = TextureData::from_encoded(bytes)?;
                        decoded_textures.push(decoded.clone());
                        decoded
                    }
                };
                if decoded.format != format {
                    return Err("texture format does not match its data in project".to_string());
                }
                let already_counted = materials.iter().any(|kept: &Material| {
                    kept.texture
                        .as_ref()
                        .is_some_and(|texture| std::sync::Arc::ptr_eq(texture, &decoded))
                });
                if !already_counted
                    && check_texture_budget(texture_bytes + decoded.rgba.len()).is_err()
                {
                    if !drop_over_budget_textures {
                        return Err(format!(
                            "project textures are over the {} MiB total cap",
                            MAX_PROJECT_TEXTURE_BYTES / (1024 * 1024)
                        ));
                    }
                    dropped_textures += 1;
                    None
                } else {
                    if !already_counted {
                        texture_bytes += decoded.rgba.len();
                    }
                    Some(decoded)
                }
            }
            None => None,
        };
        let node_graph = match &material.node_graph {
            Some(graph) => Some(
                NodeGraph::try_from(graph)
                    .map_err(|error| format!("material {:?} node graph: {error}", material.name))?,
            ),
            None => None,
        };
        materials.push(Material {
            id: MaterialId(material.id),
            name: if material.name.is_empty() {
                "Material".to_string()
            } else {
                material.name.clone()
            },
            base_color: material.base_color,
            metallic: material.metallic,
            roughness: material.roughness,
            emissive: material.emissive,
            emissive_strength: material.emissive_strength,
            texture,
            node_graph,
        });
    }
    if version < 3 {
        materials.push(Material::default_gray(MaterialId(0)));
    } else if materials.is_empty() {
        return Err(format!("version {version} project has no materials"));
    }
    let default_material = materials[0].id;

    let mut objects = Vec::with_capacity(file.objects.len());
    for object in &file.objects {
        // "SunLight" is the pre-Phase-3 fixture kind; it
        // migrates to a real sun light below.
        let legacy_sun = object.kind == "SunLight";
        let kind = match object.kind.as_str() {
            "Camera" => ObjectKind::Camera,
            "Armature" => ObjectKind::Armature,
            "Curve" => ObjectKind::Curve,
            "Text" => ObjectKind::Text,
            "Empty" => ObjectKind::Empty,
            "SunLight" => ObjectKind::Light(LightKind::Sun),
            "Light" => {
                let light = object.light.as_ref().ok_or_else(|| {
                    format!(
                        "light object {} has no light parameters in project",
                        object.id
                    )
                })?;
                let light_kind = LightKind::from_label(&light.kind)
                    .ok_or_else(|| format!("unknown light kind {:?} in project", light.kind))?;
                ObjectKind::Light(light_kind)
            }
            label => match PrimitiveKind::from_label(label) {
                Some(kind) => ObjectKind::Mesh(kind),
                None => return Err(format!("unknown object kind {label:?} in project")),
            },
        };
        // Edit-mode fields exist only from version 2, material
        // and light fields only from version 3. An older file
        // carrying them is not a file this format wrote, so it
        // is rejected rather than half-read.
        if version < 2 && (object.edited_mesh.is_some() || !object.modifiers.is_empty()) {
            return Err(format!(
                "object {} has edit-mode data but the project is version {version}",
                object.id
            ));
        }
        let face_materials_present = object
            .edited_mesh
            .as_ref()
            .is_some_and(|mesh| !mesh.face_materials.is_empty());
        if version < 4 && object.camera.is_some() {
            return Err(format!(
                "object {} has camera settings but the project is version {version}",
                object.id
            ));
        }
        if version < 3
            && (!object.material_slots.is_empty()
                || object.light.is_some()
                || face_materials_present)
        {
            return Err(format!(
                "object {} has material/light data but the project is version {version}",
                object.id
            ));
        }
        let edited_mesh = object.edited_mesh.as_ref().map(|mesh| EditMesh {
            vertices: mesh.vertices.iter().map(|v| Vec3::from_array(*v)).collect(),
            faces: mesh.faces.clone(),
            face_materials: mesh.face_materials.clone(),
            // Colors/UVs live on the object (Phase 7 fields),
            // not inside the edited mesh.
            vertex_colors: Vec::new(),
            uv_corners: Vec::new(),
        });
        let mut modifiers = Vec::with_capacity(object.modifiers.len());
        for modifier in &object.modifiers {
            modifiers.push(Modifier::try_from(modifier)?);
        }
        let material_slots: Vec<MaterialId> = if matches!(
            kind,
            ObjectKind::Mesh(_) | ObjectKind::Curve | ObjectKind::Text
        ) {
            if object.material_slots.is_empty() {
                // Pre-material file (or a hand-edited v3 mesh):
                // slot into the first library material.
                vec![default_material]
            } else {
                object
                    .material_slots
                    .iter()
                    .map(|id| MaterialId(*id))
                    .collect()
            }
        } else {
            object
                .material_slots
                .iter()
                .map(|id| MaterialId(*id))
                .collect()
        };
        let light = match (&object.light, kind) {
            (Some(light), ObjectKind::Light(light_kind)) => Some(Light {
                kind: light_kind,
                color: light.color,
                strength: light.strength,
                radius: light.radius,
                cone_deg: light.cone_deg,
                cast_shadow: light.cast_shadow,
            }),
            (None, ObjectKind::Light(light_kind)) if legacy_sun => {
                Some(Light::default_for(light_kind))
            }
            _ => None,
        };
        // Lens settings ride through as written so validation
        // can reject them on a non-camera; a camera without
        // them (every pre-4 file, hand-edited v4) gets defaults.
        let camera_settings = match (&object.camera, kind) {
            (Some(settings), _) => Some(CameraSettings {
                fov_deg: settings.fov_deg,
                near: settings.near,
                far: settings.far,
            }),
            (None, ObjectKind::Camera) => Some(CameraSettings::default()),
            (None, _) => None,
        };
        let mut transform = Transform {
            location: Vec3::from_array(object.location),
            rotation_deg: Vec3::from_array(object.rotation_deg),
            scale: Vec3::from_array(object.scale),
        };
        if version < 4 && matches!(kind, ObjectKind::Camera) {
            // The old camera fixture's rotation meant nothing;
            // aim the migrated camera at the saved viewport
            // target so Render frames roughly what the user
            // last saw, instead of staring at the floor.
            let scale = transform.scale;
            transform =
                camera_transform_at(transform.location, Vec3::from_array(file.camera.target));
            // Keep the authored scale so validation still sees
            // (and rejects) a damaged zero/negative scale.
            transform.scale = scale;
        }
        if legacy_sun {
            // The old fixture's rotation meant nothing; the sun
            // direction was fixed in the shader. Give the
            // migrated sun that same direction so the project
            // lights exactly as it did before.
            transform.rotation_deg = crate::scene::sun_transform(transform.location).rotation_deg;
        }
        let armature = object.armature.as_ref().map(|file_armature| Armature {
            next_bone_id: file_armature.next_bone_id.max(
                file_armature
                    .bones
                    .iter()
                    .map(|bone| bone.id.saturating_add(1))
                    .max()
                    .unwrap_or(0),
            ),
            bones: file_armature
                .bones
                .iter()
                .map(|bone| Bone {
                    id: BoneId(bone.id),
                    name: if bone.name.is_empty() {
                        "Bone".to_string()
                    } else {
                        bone.name.clone()
                    },
                    head: Vec3::from_array(bone.head),
                    tail: Vec3::from_array(bone.tail),
                    parent: bone.parent.map(BoneId),
                    pose_rotation_deg: Vec3::from_array(bone.pose_rotation_deg),
                    ik: bone.ik.as_ref().map(|ik| BoneIk {
                        target: ik.target.map(ObjectId),
                        influence: ik.influence,
                        stretch: ik.stretch,
                    }),
                })
                .collect(),
        });
        // An armature object without bones data (hand-edited)
        // gets the starter bone so Rig mode always has a bone;
        // bones data on a non-armature rides through so
        // validation rejects it instead of dropping it.
        let armature = match (&armature, kind) {
            (None, ObjectKind::Armature) => Some(Armature::starter()),
            _ => armature,
        };
        let shape_keys: Vec<ShapeKey> = object
            .shape_keys
            .iter()
            .map(|key| ShapeKey {
                name: key.name.clone(),
                value: key.value,
                deltas: key.deltas.iter().map(|d| Vec3::from_array(*d)).collect(),
            })
            .collect();
        let vertex_groups: Vec<VertexGroup> = object
            .vertex_groups
            .iter()
            .map(|group| VertexGroup {
                name: group.name.clone(),
                bone: group.bone.map(BoneId),
                weights: group.weights.clone(),
            })
            .collect();
        let armature_binding = object
            .armature_binding
            .as_ref()
            .map(|binding| ArmatureBinding {
                armature: ObjectId(binding.armature),
                bind_mesh_world: Mat4::from_cols_array(&binding.bind_mesh_world),
                bind_armature_world: Mat4::from_cols_array(&binding.bind_armature_world),
            });
        // Curve/text data rides through as written so
        // validation can reject it on the wrong kind; a curve
        // or text object without data (hand-edited) gets the
        // preset/default so it still opens as something real.
        let curve = match &object.curve {
            Some(file_curve) => {
                let mut points = Vec::with_capacity(file_curve.points.len());
                for point in &file_curve.points {
                    points.push(CurvePoint {
                        co: Vec3::from_array(point.co),
                        handle_left: Vec3::from_array(point.handle_left),
                        handle_right: Vec3::from_array(point.handle_right),
                        handle_type: HandleType::from_label(&point.handle_type).ok_or_else(
                            || {
                                format!(
                                    "unknown curve handle type {:?} in project",
                                    point.handle_type
                                )
                            },
                        )?,
                    });
                }
                Some(CurveData {
                    points,
                    cyclic: file_curve.cyclic,
                    resolution: file_curve.resolution,
                    bevel_depth: file_curve.bevel_depth,
                    bevel_resolution: file_curve.bevel_resolution,
                    extrude: file_curve.extrude,
                    taper: file_curve.taper,
                })
            }
            None if kind == ObjectKind::Curve => Some(CurveData::preset_curve()),
            None => None,
        };
        let text = match &object.text {
            Some(file_text) => Some(TextData {
                body: file_text.body.clone(),
                size: file_text.size,
                extrude: file_text.extrude,
                bevel: file_text.bevel,
                align: TextAlign::from_label(&file_text.align).ok_or_else(|| {
                    format!("unknown text align {:?} in project", file_text.align)
                })?,
                line_spacing: file_text.line_spacing,
                font: TextFont::from_label(&file_text.font)
                    .ok_or_else(|| format!("unknown text font {:?} in project", file_text.font))?,
            }),
            None if kind == ObjectKind::Text => Some(TextData::default()),
            None => None,
        };
        let mut constraints = Vec::with_capacity(object.constraints.len());
        for constraint in &object.constraints {
            constraints.push(ObjectConstraint::try_from(constraint)?);
        }
        objects.push(SceneObject {
            id: ObjectId(object.id),
            name: if object.name.is_empty() {
                object.kind.clone()
            } else {
                object.name.clone()
            },
            kind,
            transform,
            visible: object.visible,
            parent: object.parent.map(ObjectId),
            edited_mesh: edited_mesh.map(std::sync::Arc::new),
            modifiers,
            material_slots,
            light,
            camera: camera_settings,
            armature,
            shape_keys,
            vertex_groups,
            armature_binding,
            curve,
            text,
            geometry_nodes: object.geometry_nodes.clone(),
            uv_map: object.uv_map.clone().map(std::sync::Arc::new),
            uv_seams: object.uv_seams.clone().unwrap_or_default(),
            vertex_colors: object.vertex_colors.clone(),
            constraints,
        });
    }
    let animation = match &file.animation {
        Some(file_animation) => {
            let keys = |files: &[KeyframeFile]| -> Result<Vec<Keyframe>, String> {
                files.iter().map(Keyframe::try_from).collect()
            };
            let mut tracks = Vec::with_capacity(file_animation.tracks.len());
            for track in &file_animation.tracks {
                tracks.push(ObjectAnimation {
                    object: ObjectId(track.object),
                    location: keys(&track.location)?,
                    rotation: keys(&track.rotation)?,
                    scale: keys(&track.scale)?,
                });
            }
            let mut bone_tracks = Vec::with_capacity(file_animation.bone_tracks.len());
            for track in &file_animation.bone_tracks {
                bone_tracks.push(BoneTrack {
                    armature: ObjectId(track.armature),
                    bone: BoneId(track.bone),
                    rotation: keys(&track.rotation)?,
                });
            }
            let mut shape_tracks = Vec::with_capacity(file_animation.shape_tracks.len());
            for track in &file_animation.shape_tracks {
                shape_tracks.push(ShapeTrack {
                    object: ObjectId(track.object),
                    key_name: track.key_name.clone(),
                    values: keys(&track.values)?,
                });
            }
            Animation {
                fps: file_animation.fps,
                frame_start: file_animation.frame_start,
                frame_end: file_animation.frame_end,
                tracks,
                bone_tracks,
                shape_tracks,
            }
        }
        None => Animation::default(),
    };
    validate_objects(&objects, &materials, &animation)?;

    // A stale selection is dropped, not an error.
    let selected = file
        .selected
        .map(ObjectId)
        .filter(|id| objects.iter().any(|o| o.id == *id));
    let next_material_id = if version < 3 {
        1
    } else {
        file.next_material_id
    };
    let scene = Scene::from_parts(
        objects,
        materials,
        animation,
        selected,
        file.next_id,
        next_material_id,
    );
    let camera = OrbitCamera {
        target: Vec3::from_array(file.camera.target),
        yaw: file.camera.yaw,
        pitch: file.camera.pitch,
        distance: file.camera.distance,
    };
    validate_camera(&camera)?;
    Ok((file.name, scene, clamped_camera(&camera), dropped_textures))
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
    fn cameras_and_lights_are_ordinary_objects() {
        // No camera at all loads (render falls back to the
        // viewport camera), and so do several cameras.
        let missing_camera = r#"{"format":"aforge","version":1,"objects":[
            {"id":0,"kind":"Cube"},{"id":2,"kind":"SunLight"}]}"#;
        let (_, scene, _) = load_json(missing_camera).expect("no-camera scene loads");
        assert_eq!(scene.cameras().count(), 0);
        assert_eq!(scene.render_camera(), None);
        let missing_sun = r#"{"format":"aforge","version":1,"objects":[
            {"id":0,"kind":"Cube"},{"id":1,"kind":"Camera"}]}"#;
        let (_, scene, _) = load_json(missing_sun).expect("no-light scene loads");
        assert_eq!(scene.lights().count(), 0);
        let (_, scene, _) =
            load_json(&valid_file(r#",{"id":3,"kind":"Camera"}"#)).expect("second camera loads");
        assert_eq!(scene.cameras().count(), 2);
        let (_, scene, _) =
            load_json(&valid_file(r#",{"id":3,"kind":"SunLight"}"#)).expect("second sun loads");
        assert_eq!(scene.lights().count(), 2);
        // Even an empty object list is a scene now; the
        // material library still migrates in.
        let (_, scene, _) =
            load_json(r#"{"format":"aforge","version":1,"objects":[]}"#).expect("empty loads");
        assert!(scene.objects().is_empty());
    }

    #[test]
    fn non_mesh_parenting_errors() {
        // Mesh under a fixture.
        assert!(
            load_json(&valid_file(r#",{"id":3,"kind":"Sphere","parent":1}"#)).is_err(),
            "mesh under camera"
        );
        assert!(
            load_json(&valid_file(r#",{"id":3,"kind":"Sphere","parent":2}"#)).is_err(),
            "mesh under sun"
        );
        // A camera parented under a mesh is legal (camera
        // bolted to a moving object).
        let camera_parented = r#"{"format":"aforge","version":1,"objects":[
            {"id":0,"kind":"Cube"},
            {"id":1,"kind":"Camera","parent":0},
            {"id":2,"kind":"SunLight"}]}"#;
        assert!(
            load_json(camera_parented).is_ok(),
            "camera parented under mesh"
        );
        // A light parented under a mesh is legal (lamp on an
        // object); a mesh under a light is not.
        let sun_parented = r#"{"format":"aforge","version":1,"objects":[
            {"id":0,"kind":"Cube"},
            {"id":1,"kind":"Camera"},
            {"id":2,"kind":"SunLight","parent":0}]}"#;
        assert!(load_json(sun_parented).is_ok(), "sun parented under mesh");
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

        let empty = Scene::from_parts(Vec::new(), Vec::new(), Animation::default(), None, 0, 0);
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
    fn save_to_writer_matches_save_json_and_writes_nothing_on_invalid() {
        let camera = OrbitCamera::starter();
        let scene = Scene::starter();
        let mut bytes = Vec::new();
        save_to_writer(&mut bytes, "Streamed", &scene, &camera).expect("streamed saves");
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            save_json("Streamed", &scene, &camera).unwrap(),
            "streamed output is byte-identical"
        );

        // Validation runs before any byte is written, so an
        // autosave temp file never holds a partial scene.
        let mut bad = Scene::starter();
        bad.get_mut(ObjectId(0)).unwrap().transform.location = Vec3::splat(f32::NAN);
        let mut bytes = Vec::new();
        assert!(save_to_writer(&mut bytes, "Bad", &bad, &camera).is_err());
        assert!(bytes.is_empty(), "nothing written for an invalid scene");
    }

    #[test]
    fn heavy_mesh_saves_compact_and_round_trips() {
        // Past the compact threshold the file drops indentation
        // (a heavy import's pretty file is several times larger)
        // and still loads back exactly.
        let mut scene = Scene::starter();
        let faces = COMPACT_ABOVE_FACES + 1;
        scene.get_mut(ObjectId(0)).unwrap().edited_mesh =
            Some(std::sync::Arc::new(crate::edit_mesh::EditMesh::new(
                vec![Vec3::ZERO, Vec3::X, Vec3::Y],
                vec![vec![0, 1, 2]; faces],
            )));
        let text = save_json("Heavy", &scene, &OrbitCamera::starter()).expect("heavy saves");
        assert!(!text.contains('\n'), "compact: no indentation lines");
        let (_, loaded, _) = load_json(&text).expect("compact loads");
        let mesh = loaded
            .get(ObjectId(0))
            .unwrap()
            .edited_mesh
            .as_ref()
            .unwrap();
        assert_eq!(mesh.faces.len(), faces);
        assert_eq!(mesh.vertices.len(), 3);
    }
    #[test]
    fn edited_mesh_and_modifiers_round_trip() {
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
        assert!(text.contains(r#""version": 7"#), "{text}");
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
        // Migration: default material, cube slotted into it, and
        // the fixture is a real sun light with the old direction.
        assert_eq!(scene.materials().len(), 1);
        assert_eq!(
            scene.get(ObjectId(0)).unwrap().material_slots,
            vec![MaterialId(0)]
        );
        let sun = scene.get(ObjectId(2)).unwrap();
        assert_eq!(sun.light_kind(), Some(LightKind::Sun));
        let (_, direction) = scene.light_world(ObjectId(2)).expect("sun");
        let toward_sun = Vec3::new(0.45, -0.35, 0.82).normalize();
        assert!((direction + toward_sun).length() < 1e-4, "dir {direction}");
        // Re-saving upgrades to version 4 and still loads.
        let saved = save_json(&name, &scene, &OrbitCamera::starter()).expect("resaves");
        assert!(saved.contains(r#""version": 7"#));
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
        scene.get_mut(ObjectId(0)).unwrap().edited_mesh = Some(std::sync::Arc::new(
            crate::edit_mesh::EditMesh::new(vec![Vec3::ZERO], vec![vec![0, 1, 2]]),
        ));
        assert!(save_json("Bad", &scene, &OrbitCamera::starter()).is_err());
    }

    #[test]
    fn version3_content_round_trip_materials_lights_texture() {
        use crate::material::{encode_png, MATERIAL_PRESETS};
        let mut scene = Scene::starter();
        // Gold in slot 1, assigned to two faces; textured slot 0.
        let gold = scene.add_material();
        {
            let material = scene.material_mut(gold).unwrap();
            material.name = "Gold".to_string();
            material.apply_preset(MATERIAL_PRESETS.iter().find(|p| p.label == "Gold").unwrap());
        }
        let png = encode_png(2, 2, &[255, 0, 0, 255].repeat(4)).expect("png");
        scene.material_mut(MaterialId(0)).unwrap().texture =
            Some(TextureData::import(&png).expect("texture"));
        assert_eq!(scene.add_material_slot(ObjectId(0), gold), Some(1));
        scene
            .ensure_editable(ObjectId(0))
            .unwrap()
            .assign_face_material(&[0, 2], 1)
            .expect("assign");
        let point = scene.add_light(LightKind::Point);
        scene
            .get_mut(point)
            .unwrap()
            .light
            .as_mut()
            .unwrap()
            .strength = 2.5;
        let spot = scene.add_light(LightKind::Spot);
        assert!(scene.set_parent(spot, Some(ObjectId(0))));

        let text = save_json("V3", &scene, &OrbitCamera::starter()).expect("saves");
        assert!(text.contains(r#""version": 7"#));
        assert!(text.contains(r#""face_materials""#));
        assert!(text.contains(r#""kind": "Light""#));
        let (_, loaded, _) = load_json(&text).expect("loads");
        assert_eq!(loaded.materials(), scene.materials(), "library round trip");
        assert_eq!(loaded.next_material_id(), scene.next_material_id());
        for (want, got) in scene.objects().iter().zip(loaded.objects()) {
            assert_eq!(want.kind, got.kind);
            assert_eq!(want.material_slots, got.material_slots);
            assert_eq!(want.light, got.light);
            assert_eq!(want.edited_mesh, got.edited_mesh);
            assert_eq!(want.parent, got.parent);
        }
        // The texture survived byte-for-byte.
        let texture = loaded.materials()[0].texture.as_ref().expect("texture");
        assert_eq!(texture.encoded, png);
    }

    #[test]
    fn version3_damage_rejected() {
        let base = |objects: &str, materials: &str| {
            format!(
                r#"{{"format":"aforge","version":3,"materials":{materials},"objects":[
                    {{"id":0,"kind":"Cube","material_slots":[0]}},
                    {{"id":1,"kind":"Camera"}}
                    {objects}]}}"#
            )
        };
        let one_material = r#"[{"id":0,"name":"Material"}]"#;
        assert!(load_json(&base("", one_material)).is_ok(), "base loads");
        // Dangling slot, duplicate material, no materials.
        let dangling =
            base("", one_material).replace(r#""material_slots":[0]"#, r#""material_slots":[7]"#);
        assert!(load_json(&dangling).is_err(), "dangling slot");
        assert!(
            load_json(&base("", r#"[{"id":0},{"id":0}]"#)).is_err(),
            "duplicate material id"
        );
        assert!(load_json(&base("", "[]")).is_err(), "no materials");
        // Out-of-range material and light parameters.
        assert!(
            load_json(&base("", r#"[{"id":0,"metallic":2}]"#)).is_err(),
            "metallic over 1"
        );
        assert!(
            load_json(&base(
                r#",{"id":2,"kind":"Light","light":{"kind":"Spot","cone_deg":120}}"#,
                one_material
            ))
            .is_err(),
            "cone over range"
        );
        assert!(
            load_json(&base(r#",{"id":2,"kind":"Light"}"#, one_material)).is_err(),
            "light without parameters"
        );
        assert!(
            load_json(&base(
                r#",{"id":2,"kind":"Light","light":{"kind":"Laser"}}"#,
                one_material
            ))
            .is_err(),
            "unknown light kind"
        );
        // Face slot past the object's slots.
        let face_oob = format!(
            r#"{{"format":"aforge","version":3,"materials":{one_material},"objects":[
                {{"id":0,"kind":"Cube","material_slots":[0],
                  "edited_mesh":{{"vertices":[[0,0,0],[1,0,0],[0,1,0]],
                                  "faces":[[0,1,2]],"face_materials":[3]}}}},
                {{"id":1,"kind":"Camera"}}]}}"#
        );
        assert!(load_json(&face_oob).is_err(), "face slot out of range");
        // Bad texture payloads.
        for texture in [
            r#"{"format":"png","data":"!!!not-base64!!!"}"#,
            r#"{"format":"gif","data":"R0lGODlh"}"#,
            r#"{"format":"jpeg","data":"iVBORw0KGgo="}"#,
        ] {
            let materials = format!(r#"[{{"id":0,"texture":{texture}}}]"#);
            assert!(load_json(&base("", &materials)).is_err(), "{texture}");
        }
        // Material data in a version 2 file is rejected.
        let v2 = r#"{"format":"aforge","version":2,
            "materials":[{"id":0}],
            "objects":[{"id":0,"kind":"Cube"},{"id":1,"kind":"Camera"},
                       {"id":2,"kind":"SunLight"}]}"#;
        assert!(load_json(v2).is_err(), "materials in v2");
    }

    #[test]
    fn version4_round_trip_animation_and_cameras() {
        use crate::animation::{Channel, Interpolation};
        let mut scene = Scene::starter();
        scene.animation.fps = 30;
        scene.animation.frame_start = 1;
        scene.animation.frame_end = 48;
        let base = scene.get(ObjectId(0)).unwrap().transform;
        scene
            .animation
            .insert_keys(ObjectId(0), 1, &base, &Channel::ALL, Interpolation::EaseOut);
        let mut lifted = base;
        lifted.location.z = 4.0;
        lifted.rotation_deg.z = 90.0;
        scene.animation.insert_keys(
            ObjectId(0),
            24,
            &lifted,
            &Channel::ALL,
            Interpolation::EaseIn,
        );
        let second = scene.add_camera();
        scene.get_mut(second).unwrap().camera = Some(CameraSettings {
            fov_deg: 35.0,
            near: 0.05,
            far: 60.0,
        });
        assert!(scene.set_parent(second, Some(ObjectId(0))));

        let text = save_json("Anim", &scene, &OrbitCamera::starter()).expect("saves");
        assert!(text.contains(r#""version": 7"#));
        assert!(text.contains(r#""animation""#));
        let (_, loaded, _) = load_json(&text).expect("loads");
        assert_eq!(loaded.animation, scene.animation, "animation round trip");
        assert_eq!(loaded.cameras().count(), 2);
        assert_eq!(
            loaded.get(second).unwrap().camera,
            Some(CameraSettings {
                fov_deg: 35.0,
                near: 0.05,
                far: 60.0
            })
        );
        assert_eq!(loaded.get(second).unwrap().parent, Some(ObjectId(0)));
        // Evaluated pose survives the file.
        assert_eq!(loaded.world_location_at(ObjectId(0), Some(24.0)).z, 4.0);
    }

    #[test]
    fn version3_file_migrates_camera_and_animation() {
        // A real v3 shape: materials, one camera fixture with a
        // meaningless rotation, no animation block.
        let text = r#"{"format":"aforge","version":3,"name":"Old",
            "camera":{"target":[0,0,1],"yaw":-0.785,"pitch":0.55,"distance":11},
            "materials":[{"id":0,"name":"Material"}],
            "objects":[
                {"id":0,"name":"Cube","kind":"Cube","location":[0,0,1],
                 "material_slots":[0]},
                {"id":1,"name":"Camera","kind":"Camera","location":[7,-7,5]}
            ]}"#;
        let (_, scene, _) = load_json(text).expect("v3 loads");
        assert_eq!(scene.animation, Animation::default());
        let camera = scene.get(ObjectId(1)).unwrap();
        assert_eq!(camera.camera, Some(CameraSettings::default()));
        // Migrated camera aims at the saved viewport target.
        let forward = camera.transform.rotation_quat() * Vec3::NEG_Z;
        let to_target = (Vec3::new(0.0, 0.0, 1.0) - camera.transform.location).normalize();
        assert!((forward - to_target).length() < 1e-4, "aim {forward}");
        // Re-saving writes v4 and still loads.
        let saved = save_json("Old", &scene, &OrbitCamera::starter()).expect("resaves");
        assert!(saved.contains(r#""version": 7"#));
        assert!(load_json(&saved).is_ok());
    }

    #[test]
    fn version4_damage_rejected() {
        let base = |extra: &str, objects: &str| {
            format!(
                r#"{{"format":"aforge","version":4,
                    "materials":[{{"id":0,"name":"Material"}}],
                    {extra}
                    "objects":[
                        {{"id":0,"kind":"Cube","material_slots":[0]}},
                        {{"id":1,"kind":"Camera"}}
                        {objects}]}}"#
            )
        };
        assert!(load_json(&base("", "")).is_ok(), "base loads");
        // Animation damage: bad fps, reversed range, track for a
        // missing object, unknown easing, unsorted keys,
        // non-positive scale key.
        for animation in [
            r#""animation":{"fps":60},"#,
            r#""animation":{"frame_start":10,"frame_end":2},"#,
            r#""animation":{"tracks":[{"object":9,"location":[{"frame":1,"value":[0,0,0]}]}]},"#,
            r#""animation":{"tracks":[{"object":0,"location":[{"frame":1,"value":[0,0,0],"interpolation":"Bounce"}]}]},"#,
            r#""animation":{"tracks":[{"object":0,"location":[{"frame":5,"value":[0,0,0]},{"frame":5,"value":[0,0,1]}]}]},"#,
            r#""animation":{"tracks":[{"object":0,"scale":[{"frame":1,"value":[0,1,1]}]}]},"#,
        ] {
            assert!(load_json(&base(animation, "")).is_err(), "{animation}");
        }
        // Camera settings on a mesh, and out-of-range lens.
        assert!(
            load_json(&base(
                "",
                r#",{"id":2,"kind":"Sphere","material_slots":[0],"camera":{"fov_deg":50}}"#
            ))
            .is_err(),
            "lens on mesh"
        );
        let bad_lens = base("", "").replace(
            r#"{"id":1,"kind":"Camera"}"#,
            r#"{"id":1,"kind":"Camera","camera":{"fov_deg":200}}"#,
        );
        assert!(load_json(&bad_lens).is_err(), "fov out of range");
        // Animation data in a version 3 file is rejected.
        let v3 = r#"{"format":"aforge","version":3,
            "materials":[{"id":0}],
            "animation":{"fps":24},
            "objects":[{"id":0,"kind":"Cube","material_slots":[0]},
                       {"id":1,"kind":"Camera"}]}"#;
        assert!(load_json(v3).is_err(), "animation in v3");
    }

    #[test]
    fn version5_round_trip_rig_and_shape_keys() {
        let mut scene = Scene::starter();
        let cube = ObjectId(0);
        let armature = scene.add_armature();
        assert!(scene.bind_mesh_to_armature(cube, armature));
        let bone = scene
            .get(armature)
            .unwrap()
            .armature
            .as_ref()
            .unwrap()
            .bones[0]
            .id;
        scene.assign_vertex_weights(cube, bone, "Bone", &[0, 1, 2], 0.75);
        let key = scene.add_shape_key(cube, "Smile").unwrap();
        scene.get_mut(cube).unwrap().shape_keys[key].value = 0.5;
        scene.get_mut(cube).unwrap().shape_keys[key].deltas[0] = Vec3::new(0.0, 0.0, 0.25);
        scene
            .get_mut(armature)
            .unwrap()
            .armature
            .as_mut()
            .unwrap()
            .bones[0]
            .pose_rotation_deg = Vec3::new(30.0, 0.0, 0.0);
        scene.animation.insert_bone_key(
            armature,
            bone,
            1,
            Vec3::ZERO,
            crate::animation::Interpolation::Linear,
        );
        scene.animation.insert_shape_key(
            cube,
            "Smile",
            1,
            0.0,
            crate::animation::Interpolation::Linear,
        );
        let text = save_json("Rigged", &scene, &OrbitCamera::starter()).unwrap();
        assert!(text.contains(r#""version": 7"#));
        let (_, loaded, _) = load_json(&text).unwrap();
        let loaded_cube = loaded.get(cube).unwrap();
        assert_eq!(loaded_cube.shape_keys.len(), 1);
        assert_eq!(loaded_cube.shape_keys[0].value, 0.5);
        assert_eq!(loaded_cube.vertex_groups[0].weights[0], 0.75);
        assert!(loaded_cube.armature_binding.is_some());
        let loaded_armature = loaded.get(armature).unwrap();
        assert_eq!(
            loaded_armature.armature.as_ref().unwrap().bones[0]
                .pose_rotation_deg
                .x,
            30.0
        );
        assert_eq!(loaded.animation.bone_tracks.len(), 1);
        assert_eq!(loaded.animation.shape_tracks.len(), 1);
        // Deformation survives the round trip identically.
        assert_eq!(
            loaded
                .deformed_mesh_at(cube, None)
                .unwrap()
                .unwrap()
                .vertices,
            scene
                .deformed_mesh_at(cube, None)
                .unwrap()
                .unwrap()
                .vertices
        );
    }

    #[test]
    fn version4_file_migrates_without_rig() {
        let text = r#"{"format":"aforge","version":4,"name":"Old",
            "materials":[{"id":0,"name":"Material"}],
            "objects":[
                {"id":0,"kind":"Cube","material_slots":[0]},
                {"id":1,"kind":"Camera"},
                {"id":2,"kind":"Light","light":{"kind":"Sun"}}
            ],
            "animation":{"fps":24,"frame_start":1,"frame_end":60,"tracks":[]}}"#;
        let (_, scene, _) = load_json(text).unwrap();
        assert!(scene.armatures().next().is_none());
        assert!(scene.get(ObjectId(0)).unwrap().shape_keys.is_empty());
        let saved = save_json("Old", &scene, &OrbitCamera::starter()).unwrap();
        assert!(saved.contains(r#""version": 7"#));
        // Rig data in a v4 file is rejected, not half-read.
        let bad = text.replace(
            r#"{"id":0,"kind":"Cube","material_slots":[0]}"#,
            r#"{"id":0,"kind":"Cube","material_slots":[0],"shape_keys":[{"name":"K","value":0.5,"deltas":[]}]}"#,
        );
        assert!(load_json(&bad).is_err());
    }
    #[test]
    fn v6_curve_text_and_node_graph_round_trip() {
        use crate::material_nodes::NodeGraph;
        use crate::scene::CurvePreset;
        let mut scene = Scene::starter();
        let curve = scene.add_curve(CurvePreset::Spiral);
        scene.get_mut(curve).unwrap().curve.as_mut().unwrap().cyclic = false;
        let text = scene.add_text();
        {
            let data = scene.get_mut(text).unwrap().text.as_mut().unwrap();
            data.body = "Hi\nYo".to_string();
            data.align = crate::text::TextAlign::Center;
            data.extrude = 0.25;
        }
        scene.material_mut(MaterialId(0)).unwrap().node_graph = Some(NodeGraph::preset_marble());
        let saved = save_json("P6", &scene, &OrbitCamera::starter()).unwrap();
        assert!(saved.contains(r#""version": 7"#), "{saved}");
        let (_, loaded, _) = load_json(&saved).unwrap();
        assert_eq!(
            loaded.get(curve).unwrap().curve,
            scene.get(curve).unwrap().curve
        );
        assert_eq!(
            loaded.get(text).unwrap().text,
            scene.get(text).unwrap().text
        );
        assert_eq!(
            loaded.material(MaterialId(0)).unwrap().node_graph,
            scene.material(MaterialId(0)).unwrap().node_graph
        );
        // Phase 6 data in a v5 file is rejected, not half-read.
        let old = saved.replace(r#""version": 7"#, r#""version": 5"#);
        assert!(load_json(&old).is_err());
    }

    #[test]
    fn v5_file_loads_with_flat_materials() {
        let text = r#"{"format":"aforge","version":5,"name":"Old",
            "materials":[{"id":0,"name":"Material"}],
            "objects":[
                {"id":0,"kind":"Cube","material_slots":[0]},
                {"id":1,"kind":"Camera"},
                {"id":2,"kind":"Light","light":{"kind":"Sun"}}
            ]}"#;
        let (_, scene, _) = load_json(text).unwrap();
        assert!(scene.material(MaterialId(0)).unwrap().node_graph.is_none());
        let saved = save_json("Old", &scene, &OrbitCamera::starter()).unwrap();
        assert!(saved.contains(r#""version": 7"#));
    }

    #[test]
    fn invalid_curve_text_and_graph_rejected_on_load() {
        // Curve resolution past the cap.
        let bad_curve = r#"{"format":"aforge","version":6,
            "materials":[{"id":0,"name":"Material"}],
            "objects":[{"id":0,"kind":"Curve","material_slots":[0],
              "curve":{"points":[{"co":[0,0,0]},{"co":[1,0,0]}],
                       "resolution":99}}]}"#;
        assert!(load_json(bad_curve).is_err());
        // Text size past the cap.
        let bad_text = r#"{"format":"aforge","version":6,
            "materials":[{"id":0,"name":"Material"}],
            "objects":[{"id":0,"kind":"Text","material_slots":[0],
              "text":{"body":"Hi","size":99}}]}"#;
        assert!(load_json(bad_text).is_err());
        // Node graph with no output node.
        let bad_graph = r#"{"format":"aforge","version":6,
            "materials":[{"id":0,"name":"Material",
              "node_graph":{"nodes":[{"id":1,"type":"Color","rgba":[1,0,0,1]}],
                            "connections":[],"next_id":2}}],
            "objects":[{"id":0,"kind":"Cube","material_slots":[0]}]}"#;
        assert!(load_json(bad_graph).is_err());
        // Curve data on a cube.
        let mismatched = r#"{"format":"aforge","version":6,
            "materials":[{"id":0,"name":"Material"}],
            "objects":[{"id":0,"kind":"Cube","material_slots":[0],
              "curve":{"points":[{"co":[0,0,0]},{"co":[1,0,0]}]}}]}"#;
        assert!(load_json(mismatched).is_err());
    }

    #[test]
    fn rejects_textures_over_the_total_budget() {
        // Distinct textures: 33 x 4 MiB decoded passes the cap.
        let mut scene = Scene::starter();
        for value in 0..33u8 {
            let png = crate::material::TextureData::import(&big_png(value)).expect("imports");
            let id = scene.add_material();
            scene.material_mut(id).unwrap().texture = Some(png);
        }
        let error = save_json("x", &scene, &OrbitCamera::starter()).expect_err("over budget");
        assert!(error.contains("total cap"), "{error}");

        // One shared texture behind many materials (the import
        // shape) is one decoded copy and saves fine.
        let mut scene = Scene::starter();
        let png = crate::material::TextureData::import(&big_png(128)).expect("imports");
        for _ in 0..33 {
            let id = scene.add_material();
            scene.material_mut(id).unwrap().texture = Some(png.clone());
        }
        let text = save_json("x", &scene, &OrbitCamera::starter()).expect("shared fits");
        let (_, loaded, _) = load_json(&text).expect("reloads");
        let textures: Vec<_> = loaded
            .materials()
            .iter()
            .filter_map(|m| m.texture.as_ref())
            .collect();
        assert_eq!(textures.len(), 33);
        assert!(textures
            .iter()
            .all(|texture| std::sync::Arc::ptr_eq(texture, textures[0])));
    }

    fn big_png(value: u8) -> Vec<u8> {
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, 1024, 1024);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&vec![value; 1024 * 1024]).unwrap();
        writer.finish().unwrap();
        out
    }

    #[test]
    fn recovering_load_drops_only_over_budget_textures() {
        // Build a file by hand: save_json refuses over-budget scenes,
        // so serialize a fitting scene then clone its texture entry.
        let mut scene = Scene::starter();
        let png = crate::material::TextureData::import(&big_png(128)).expect("imports");
        let id = scene.add_material();
        scene.material_mut(id).unwrap().texture = Some(png);
        let text = save_json("x", &scene, &OrbitCamera::starter()).expect("fits");
        let mut value: serde_json::Value = serde_json::from_str(&text).unwrap();
        let mut next = 2;
        for shade in 0..33u8 {
            // Distinct texture per entry (identical ones dedupe
            // to one shared copy and fit, by design).
            let mut other = Scene::starter();
            let png = crate::material::TextureData::import(&big_png(shade)).expect("imports");
            let other_id = other.add_material();
            other.material_mut(other_id).unwrap().texture = Some(png);
            let other_text = save_json("x", &other, &OrbitCamera::starter()).expect("fits alone");
            let other_value: serde_json::Value = serde_json::from_str(&other_text).unwrap();
            let mut e = other_value["materials"][1].clone();
            e["id"] = next.into();
            next += 1;
            value["materials"].as_array_mut().unwrap().push(e);
        }
        value["next_material_id"] = next.into();
        let text = value.to_string();
        assert!(load_json(&text).is_err());
        let (_, scene, _, dropped) = load_json_recovering_textures(&text).expect("recovers");
        assert!(dropped >= 1, "dropped {dropped}");
        let kept = scene
            .materials()
            .iter()
            .filter(|m| m.texture.is_some())
            .count();
        assert!(
            kept >= 1 && kept + dropped == 34,
            "kept {kept} dropped {dropped}"
        );
    }

    #[test]
    fn rejects_overflowing_frame_range() {
        let text = valid_file("").replace(
            "\"version\":1,",
            "\"version\":4,\"animation\":{\"fps\":30,\"frame_start\":-2147483648,\"frame_end\":2147483647},",
        );
        let text = text.replace("\"version\":4", "\"version\":4,\"materials\":[{\"id\":0,\"name\":\"m\",\"base_color\":[1,1,1,1]}],\"next_material_id\":1");
        let error = load_json(&text).expect_err("overflowing range");
        assert!(error.contains("frames"), "{error}");
    }
}
