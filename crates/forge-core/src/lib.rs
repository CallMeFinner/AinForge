//! AinForge core: scene data, camera math, primitive geometry,
//! edit-mode mesh kernel, modifiers, materials, lights,
//! keyframe animation, camera objects, undo history, sculpt
//! brushes, curves, text objects, material node graphs,
//! project files and exporters.
//!
//! No rendering and no Android code live here, so unit tests run on
//! any machine. Z is up. Objects use index-based IDs instead of
//! pointers: an ID stays valid when other data moves, which keeps
//! undo snapshots and save files simple.

pub mod animation;
pub mod camera;
pub mod curve;
pub mod edit_mesh;
pub mod export;
pub mod history;
pub mod material;
pub mod material_nodes;
pub mod mesh;
pub mod modifiers;
pub mod project;
pub mod rig;
pub mod scene;
pub mod sculpt;
pub mod text;

pub use animation::{
    Animation, BoneTrack, Channel, Interpolation, Keyframe, ObjectAnimation, ShapeTrack,
    ANIMATION_FPS_CHOICES,
};
pub use camera::{
    min_distance_outside, near_plane_for, projected_axis_factor, ray_aabb, CameraSettings,
    OrbitCamera, Ray, ViewCamera,
};
pub use curve::{
    CurveData, CurvePoint, HandleType, MAX_BEVEL_RESOLUTION, MAX_CURVE_BEVEL_DEPTH,
    MAX_CURVE_EXTRUDE, MAX_CURVE_POINTS, MAX_CURVE_RESOLUTION,
};
pub use edit_mesh::{EditError, EditMesh, MergeMode};
pub use export::{export_glb, export_obj, export_obj_at, export_rbxmx, export_rbxmx_at};
pub use history::History;
pub use material::{
    encode_png, Light, LightKind, Material, MaterialId, MaterialPreset, TextureData, TextureFormat,
    MATERIAL_PRESETS, MAX_TEXTURE_BYTES, MAX_TEXTURE_DIMENSION,
};
pub use material_nodes::{
    default_graph_for_material, Connection, EvaluatedMaterial, MathOp, Node, NodeGraph, NodeId,
    NodeKind, SocketDefault, SocketSpec, SocketType, MAX_CONNECTIONS, MAX_NODES,
};
pub use mesh::{box_uv, primitive_mesh, wireframe_edges, MeshData};
pub use modifiers::{
    evaluate as evaluate_modifiers, simple_subdivide, Axis, Modifier, ModifierKind,
};
pub use project::{load_json, save_json};
pub use rig::{
    normalize_all_weights, weight_color, Armature, ArmatureBinding, Bone, BoneId, ShapeKey,
    VertexGroup, MAX_BONES, MAX_BONES_PER_VERTEX, MAX_DEFORM_VERTICES, MAX_SHAPE_KEYS,
    MAX_VERTEX_GROUPS,
};
pub use scene::{
    camera_transform_at, world_aabb_from_model, CurvePreset, ObjectId, ObjectKind, PrimitiveKind,
    Scene, SceneObject, Transform, MAX_MATERIAL_SLOTS,
};
pub use sculpt::{
    falloff as sculpt_falloff, raycast_mesh, sculpt_density_hint, sculpt_refusal, SculptBrush,
    SculptDab, SculptHit, SculptStroke, SculptSymmetry, MAX_SCULPT_VERTICES,
    SCULPT_COARSE_VERTICES, SCULPT_WARN_VERTICES,
};
pub use text::{
    glyph_polylines, TextAlign, TextData, MAX_TEXT_BEVEL, MAX_TEXT_CHARS, MAX_TEXT_EXTRUDE,
    MAX_TEXT_SIZE,
};
