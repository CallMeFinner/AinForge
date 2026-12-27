//! AinForge core: scene data, camera math, primitive geometry,
//! edit-mode mesh kernel, modifiers, materials, lights,
//! keyframe animation, camera objects, undo history, sculpt
//! brushes, curves, text objects, material node graphs,
//! project files and exporters. Phase 7 adds GLB/OBJ import
//! and append, geometry nodes, UV unwrap, vertex/texture/
//! weight paint, constraints and two-bone IK, a bundled
//! TrueType font, and the local asset library model.
//!
//! No rendering and no Android code live here, so unit tests run on
//! any machine. Z is up. Objects use index-based IDs instead of
//! pointers: an ID stays valid when other data moves, which keeps
//! undo snapshots and save files simple.

pub mod animation;
pub mod append;
pub mod assets;
pub mod camera;
pub mod constraints;
pub mod curve;
pub mod edit_mesh;
pub mod export;
pub mod font_ttf;
pub mod geometry_nodes;
pub mod history;
pub mod import;
pub mod material;
pub mod material_nodes;
pub mod mesh;
pub mod modifiers;
pub mod paint;
pub mod project;
pub mod rig;
pub mod scene;
pub mod sculpt;
pub mod text;
pub mod uv;

pub use animation::{
    Animation, BoneTrack, Channel, Interpolation, Keyframe, ObjectAnimation, ShapeTrack,
    ANIMATION_FPS_CHOICES,
};
pub use append::AppendReport;
pub use assets::{
    normalize_tag, normalize_tags, validate_project_payload, AssetEntry, AssetId, AssetKind,
    AssetLibrary, AssetMaterial, AssetPayload, MAX_AFORGE_VERSION, MAX_ASSETS,
};
pub use camera::{
    min_distance_outside, near_plane_for, projected_axis_factor, ray_aabb, CameraSettings,
    OrbitCamera, Ray, ViewCamera,
};
pub use constraints::{
    evaluate as evaluate_constraints, pose_degrees_for, solve_two_bone_ik, track_to_quat, AxisMask,
    Constraint, IkSolution, ObjectConstraint, TrackAxis, TwoBoneIk, MAX_CONSTRAINTS,
};
pub use curve::{
    CurveData, CurvePoint, HandleType, MAX_BEVEL_RESOLUTION, MAX_CURVE_BEVEL_DEPTH,
    MAX_CURVE_EXTRUDE, MAX_CURVE_POINTS, MAX_CURVE_RESOLUTION,
};
pub use edit_mesh::{EditError, EditMesh, MergeMode};
pub use export::{
    export_glb, export_obj, export_obj_at, export_rbxmx, export_rbxmx_at, export_roblox_glb_at,
    rbxmx_keeps_shape,
};
pub use font_ttf::{
    bundled_font_bytes, flatten_outline, signed_area, triangulate_polygons, FontError,
    GlyphOutline, OutlinePoint, TtfFont, BUNDLED_FONT_LICENSE, DEFAULT_CURVE_SEGMENTS,
};
pub use geometry_nodes::{
    join_geometry, realize_instances, scatter_surface, DeterministicRng, GeometryConnection,
    GeometryNode, GeometryNodeGraph, GeometryNodeId, GeometryNodeKind, GeometrySocketSpec,
    GeometrySocketType, InstanceSet, InstanceTransform, ScatterPoint, MAX_GEOMETRY_CONNECTIONS,
    MAX_GEOMETRY_FACES, MAX_GEOMETRY_NODES, MAX_GEOMETRY_VERTICES, MAX_INSTANCES,
    MAX_SCATTER_POINTS,
};
pub use history::History;
pub use import::{
    import_auto, import_glb, import_glb_with_limits, import_obj, import_obj_with_limits,
    import_obj_with_mtl, ImportError, ImportFormat, ImportLimits, ImportedAlphaMode,
    ImportedAnimation, ImportedChannel, ImportedInterpolation, ImportedMaterial, ImportedMesh,
    ImportedMorphTarget, ImportedNode, ImportedPath, ImportedScene, ImportedSkin, ImportedTexture,
    ImportedValues,
};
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
    MAX_EVALUATED_VERTICES,
};
pub use paint::{
    paint_falloff, vertex_paint_dab, weight_paint_dab, PaintBrush, PaintFalloff, TextureCanvas,
    VertexColors, WeightPaintBrush, WeightPaintMode, MAX_PAINT_DIMENSION, MAX_PAINT_PIXELS,
};
pub use project::{load_json, save_json, save_to_writer};
pub use rig::{
    normalize_all_weights, weight_color, Armature, ArmatureBinding, Bone, BoneId, BoneIk, ShapeKey,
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
    glyph_polylines, TextAlign, TextData, TextFont, MAX_TEXT_BEVEL, MAX_TEXT_CHARS,
    MAX_TEXT_EXTRUDE, MAX_TEXT_SIZE,
};
pub use uv::{
    seams_from_angle, smart_unwrap, unwrap_with_seams, SeamEdges, SmartUnwrapSettings, UvIsland,
    UvMap, UvUnwrap, MAX_UV_FACES,
};
