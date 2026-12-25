//! AinForge core: scene data, camera math, primitive geometry,
//! edit-mode mesh kernel, modifiers, materials, lights,
//! undo history, project files
//! and exporters.
//!
//! No rendering and no Android code live here, so unit tests run on
//! any machine. Z is up. Objects use index-based IDs instead of
//! pointers: an ID stays valid when other data moves, which keeps
//! undo snapshots and save files simple.

pub mod camera;
pub mod edit_mesh;
pub mod export;
pub mod history;
pub mod material;
pub mod mesh;
pub mod modifiers;
pub mod project;
pub mod scene;

pub use camera::{
    min_distance_outside, near_plane_for, projected_axis_factor, ray_aabb, OrbitCamera, Ray,
};
pub use edit_mesh::{EditError, EditMesh, MergeMode};
pub use export::{export_glb, export_obj, export_rbxmx};
pub use history::History;
pub use material::{
    encode_png, Light, LightKind, Material, MaterialId, MaterialPreset, TextureData, TextureFormat,
    MATERIAL_PRESETS, MAX_TEXTURE_BYTES, MAX_TEXTURE_DIMENSION,
};
pub use mesh::{box_uv, primitive_mesh, wireframe_edges, MeshData};
pub use modifiers::{evaluate as evaluate_modifiers, Axis, Modifier, ModifierKind};
pub use project::{load_json, save_json};
pub use scene::{
    world_aabb_from_model, ObjectId, ObjectKind, PrimitiveKind, Scene, SceneObject, Transform,
    MAX_MATERIAL_SLOTS,
};
