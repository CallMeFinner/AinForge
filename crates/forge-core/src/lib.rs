//! AinForge core: scene data and camera math.
//!
//! No rendering and no Android code live here, so unit tests run on
//! any machine. Objects use index-based IDs instead of pointers:
//! an ID stays valid when other data moves, which keeps undo and
//! save files simple later.

pub mod camera;
pub mod scene;

pub use camera::{ray_aabb, OrbitCamera, Ray};
pub use scene::{ObjectId, ObjectKind, Scene, SceneObject};
