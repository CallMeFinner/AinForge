//! AinForge core: scene data, camera math, primitive geometry,
//! edit-mode mesh kernel, modifiers, materials, lights,
//! keyframe animation, camera objects, undo history, sculpt
//! brushes, project files and exporters.
//!
//! No rendering and no Android code live here, so unit tests run on
//! any machine. Z is up. Objects use index-based IDs instead of
//! pointers: an ID stays valid when other data moves, which keeps
//! undo snapshots and save files simple.

pub mod animation;
pub mod camera;
pub mod edit_mesh;
pub mod export;
pub mod history;
pub mod material;
pub mod mesh;
pub mod modifiers;
pub mod project;
pub mod rig;
pub mod scene;
pub mod sculpt;

pub use animation::{
    Animation, BoneTrack, Channel, Interpolation, Keyframe, ObjectAnimation, ShapeTrack,
    ANIMATION_FPS_CHOICES,
};
pub use camera::{
    min_distance_outside, near_plane_for, projected_axis_factor, ray_aabb, CameraSettings,
    OrbitCamera, Ray, ViewCamera,
};
pub use edit_mesh::{EditError, EditMesh, MergeMode};
pub use export::{export_glb, export_obj, export_obj_at, export_rbxmx, export_rbxmx_at};
pub use history::History;
pub use material::{
    encode_png, Light, LightKind, Material, MaterialId, MaterialPreset, TextureData, TextureFormat,
    MATERIAL_PRESETS, MAX_TEXTURE_BYTES, MAX_TEXTURE_DIMENSION,
};
pub use mesh::{box_uv, primitive_mesh, wireframe_edges, MeshData};
pub use modifiers::{evaluate as evaluate_modifiers, Axis, Modifier, ModifierKind};
pub use project::{load_json, save_json};
pub use rig::{
    normalize_all_weights, weight_color, Armature, ArmatureBinding, Bone, BoneId, ShapeKey,
    VertexGroup, MAX_BONES, MAX_BONES_PER_VERTEX, MAX_DEFORM_VERTICES, MAX_SHAPE_KEYS,
    MAX_VERTEX_GROUPS,
};
pub use scene::{
    camera_transform_at, world_aabb_from_model, ObjectId, ObjectKind, PrimitiveKind, Scene,
    SceneObject, Transform, MAX_MATERIAL_SLOTS,
};
pub use sculpt::{
    falloff as sculpt_falloff, raycast_mesh, sculpt_density_hint, sculpt_refusal, SculptBrush,
    SculptDab, SculptHit, SculptStroke, SculptSymmetry, MAX_SCULPT_VERTICES,
    SCULPT_COARSE_VERTICES, SCULPT_WARN_VERTICES,
};
