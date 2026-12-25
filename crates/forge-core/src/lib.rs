//! AinForge core: scene data, camera math, primitive geometry,
//! undo history, project files and exporters.
//!
//! No rendering and no Android code live here, so unit tests run on
//! any machine. Z is up. Objects use index-based IDs instead of
//! pointers: an ID stays valid when other data moves, which keeps
//! undo snapshots and save files simple.

pub mod camera;
pub mod export;
pub mod history;
pub mod mesh;
pub mod project;
pub mod scene;

pub use camera::{
    min_distance_outside, near_plane_for, projected_axis_factor, ray_aabb, OrbitCamera, Ray,
};
pub use export::{export_glb, export_obj, export_rbxmx};
pub use history::History;
pub use mesh::{primitive_mesh, wireframe_edges, MeshData};
pub use project::{load_json, save_json};
pub use scene::{
    world_aabb_from_model, ObjectId, ObjectKind, PrimitiveKind, Scene, SceneObject, Transform,
};
