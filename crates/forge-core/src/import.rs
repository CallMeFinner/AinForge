//! Import GLB (binary glTF 2.0) and OBJ/MTL into plain data the
//! scene integration can append (Phase 7).
//!
//! This module only parses. It never touches a [`crate::Scene`]:
//! it returns an [`ImportedScene`] whose nodes, meshes, materials,
//! skins and animations use plain indices into its own vectors, so
//! the caller decides how to allocate object/material IDs, where
//! to parent the roots, and what to do with anything over a scene
//! cap (for example a mesh with more than
//! [`crate::MAX_MATERIAL_SLOTS`] material slots, which is reported
//! in [`ImportedScene::warnings`], not silently truncated).
//!
//! Coordinates: glTF and OBJ are Y-up; forge-core is Z-up. Every
//! position, normal, morph delta, translation and inverse-bind
//! matrix is converted with the exact inverse of the exporter's
//! `(x, y, z) -> (x, z, -y)`, i.e. Y-up `(x, y, z)` becomes Z-up
//! `(x, -z, y)`. That is a proper rotation (determinant +1), so
//! triangle winding and handedness survive unchanged. Node
//! rotations are conjugated by the same basis change and scales
//! permute `(x, y, z) -> (x, z, y)`, so a node's local matrix in
//! Z-up space is `C^-1 * M * C` for its glTF matrix `M`.
//! OBJ `vt` coordinates flip `v` (`1 - v`): OBJ's origin is
//! bottom-left, forge-core UVs follow glTF's top-left origin,
//! matching what the OBJ exporter writes.
//!
//! Nothing is fetched. External buffer/image URIs and OBJ
//! `mtllib`/`map_*` file references are never opened: an external
//! image or material library is skipped with a warning, and an
//! external buffer that geometry actually needs is an error.
//! Embedded `data:` base64 buffers/images in a GLB are decoded
//! under the same caps as the binary chunk. Sparse accessors are
//! not decoded: a sparse optional attribute (normal, UV, color,
//! joints, weights, morph) is skipped with a warning and replaced
//! by the documented fallback, and a primitive whose `POSITION`
//! or index accessor is sparse is skipped whole, also with a
//! warning. Compressed geometry (`KHR_draco_mesh_compression`,
//! meshopt, BasisU textures) is unsupported: required extensions
//! fail the import, optional compressed primitives are skipped
//! with a warning.
//!
//! Every count, offset and size from the file is checked against
//! [`ImportLimits`] with checked arithmetic before allocation, and
//! every float that reaches the result is finite. Caps are phone
//! budgets aligned with the project validator (256 materials, 128
//! bones per skin, 32 morph targets per mesh); a caller may pass
//! different limits, but raising them is then the caller's memory
//! risk.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};
use serde_json::Value;

use crate::edit_mesh::EditMesh;
use crate::material::{
    Material, MaterialId, TextureData, MAX_PROJECT_TEXTURE_BYTES, MAX_TEXTURE_BYTES,
};
use crate::mesh::MeshData;
use crate::rig::{MAX_BONES, MAX_SHAPE_KEYS};
use crate::scene::{Transform, MAX_MATERIAL_SLOTS};

/// Whole-file cap for GLB and OBJ. Past this a phone import is
/// more likely a mistake (or hostile) than a model.
pub const MAX_IMPORT_FILE_BYTES: usize = 64 * 1024 * 1024;
/// Cap on the GLB JSON chunk alone; geometry belongs in BIN.
pub const MAX_IMPORT_JSON_BYTES: usize = 16 * 1024 * 1024;
/// Nodes (objects + joints + empties) in one import.
pub const MAX_IMPORT_NODES: usize = 8192;
/// Meshes in one import.
pub const MAX_IMPORT_MESHES: usize = 2048;
/// Primitives across all meshes (one material slot each at most).
pub const MAX_IMPORT_PRIMITIVES: usize = 8192;
/// Materials in one import; matches the project library cap.
pub const MAX_IMPORT_MATERIALS: usize = 256;
/// Images in one import (decoded on demand, see texture caps).
pub const MAX_IMPORT_IMAGES: usize = 128;
/// Accessors declared in one GLB.
pub const MAX_IMPORT_ACCESSORS: usize = 16_384;
/// Buffer views declared in one GLB.
pub const MAX_IMPORT_BUFFER_VIEWS: usize = 16_384;
/// Elements in any single accessor (times, indices, IBMs...).
pub const MAX_IMPORT_ACCESSOR_COUNT: usize = 3_000_000;
/// Vertices across all imported meshes, after primitive merging.
pub const MAX_IMPORT_VERTICES: usize = 1_000_000;
/// Indices across all imported meshes (3 per triangle).
pub const MAX_IMPORT_INDICES: usize = 3_000_000;
/// Morph targets on one mesh; matches the shape-key cap.
pub const MAX_IMPORT_MORPH_TARGETS: usize = MAX_SHAPE_KEYS;
/// Morph delta entries across the import (targets x vertices).
pub const MAX_IMPORT_MORPH_VERTICES: usize = 2_000_000;
/// Skins in one import.
pub const MAX_IMPORT_SKINS: usize = 64;
/// Joints in one skin; matches the armature bone cap.
pub const MAX_IMPORT_JOINTS: usize = MAX_BONES;
/// Animations in one import.
pub const MAX_IMPORT_ANIMATIONS: usize = 64;
/// Animation channels across all animations.
pub const MAX_IMPORT_ANIMATION_CHANNELS: usize = 4096;
/// Keys in one animation channel.
pub const MAX_IMPORT_ANIMATION_KEYS: usize = 4096;
/// Keys across all channels of the import.
pub const MAX_IMPORT_ANIMATION_KEYS_TOTAL: usize = 262_144;
/// Encoded bytes of one embedded texture before decoding. The
/// stored texture still obeys the material caps (1024px side,
/// 1 MiB encoded) because decoding goes through
/// [`TextureData::import`], which downscales.
pub const MAX_IMPORT_TEXTURE_BYTES: usize = 8 * 1024 * 1024;
/// Encoded texture bytes decoded across the whole import.
pub const MAX_IMPORT_TEXTURE_BYTES_TOTAL: usize = 32 * 1024 * 1024;
/// Longest kept name, in characters; longer names truncate with
/// a warning. Control characters become spaces.
pub const MAX_IMPORT_NAME_CHARS: usize = 128;

/// Caps for one import. [`ImportLimits::default`] is the phone
/// budget documented on the `MAX_IMPORT_*` constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportLimits {
    pub max_file_bytes: usize,
    pub max_json_bytes: usize,
    pub max_nodes: usize,
    pub max_meshes: usize,
    pub max_primitives: usize,
    pub max_materials: usize,
    pub max_images: usize,
    pub max_accessors: usize,
    pub max_buffer_views: usize,
    pub max_accessor_count: usize,
    pub max_vertices: usize,
    pub max_indices: usize,
    pub max_morph_targets_per_mesh: usize,
    pub max_morph_vertices: usize,
    pub max_skins: usize,
    pub max_joints_per_skin: usize,
    pub max_animations: usize,
    pub max_animation_channels: usize,
    pub max_animation_keys_per_channel: usize,
    pub max_animation_keys_total: usize,
    pub max_texture_bytes: usize,
    pub max_texture_bytes_total: usize,
    pub max_name_chars: usize,
}

impl Default for ImportLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: MAX_IMPORT_FILE_BYTES,
            max_json_bytes: MAX_IMPORT_JSON_BYTES,
            max_nodes: MAX_IMPORT_NODES,
            max_meshes: MAX_IMPORT_MESHES,
            max_primitives: MAX_IMPORT_PRIMITIVES,
            max_materials: MAX_IMPORT_MATERIALS,
            max_images: MAX_IMPORT_IMAGES,
            max_accessors: MAX_IMPORT_ACCESSORS,
            max_buffer_views: MAX_IMPORT_BUFFER_VIEWS,
            max_accessor_count: MAX_IMPORT_ACCESSOR_COUNT,
            max_vertices: MAX_IMPORT_VERTICES,
            max_indices: MAX_IMPORT_INDICES,
            max_morph_targets_per_mesh: MAX_IMPORT_MORPH_TARGETS,
            max_morph_vertices: MAX_IMPORT_MORPH_VERTICES,
            max_skins: MAX_IMPORT_SKINS,
            max_joints_per_skin: MAX_IMPORT_JOINTS,
            max_animations: MAX_IMPORT_ANIMATIONS,
            max_animation_channels: MAX_IMPORT_ANIMATION_CHANNELS,
            max_animation_keys_per_channel: MAX_IMPORT_ANIMATION_KEYS,
            max_animation_keys_total: MAX_IMPORT_ANIMATION_KEYS_TOTAL,
            max_texture_bytes: MAX_IMPORT_TEXTURE_BYTES,
            max_texture_bytes_total: MAX_IMPORT_TEXTURE_BYTES_TOTAL,
            max_name_chars: MAX_IMPORT_NAME_CHARS,
        }
    }
}

/// Why an import failed outright. Anything recoverable (a skipped
/// texture, primitive or attribute) is a warning on the result
/// instead, so one bad part does not lose the whole model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImportError {
    /// A count or size passed its cap.
    TooLarge {
        what: &'static str,
        actual: usize,
        limit: usize,
    },
    /// The file is malformed or internally inconsistent.
    Invalid(String),
    /// The file needs a feature this importer does not decode.
    Unsupported(String),
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge {
                what,
                actual,
                limit,
            } => write!(f, "{what} is {actual}, over the {limit} import cap"),
            Self::Invalid(message) | Self::Unsupported(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for ImportError {}

fn invalid(message: impl Into<String>) -> ImportError {
    ImportError::Invalid(message.into())
}

fn unsupported(message: impl Into<String>) -> ImportError {
    ImportError::Unsupported(message.into())
}

fn check_count(what: &'static str, actual: usize, limit: usize) -> Result<(), ImportError> {
    if actual > limit {
        Err(ImportError::TooLarge {
            what,
            actual,
            limit,
        })
    } else {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportFormat {
    Glb,
    Obj,
}

/// One parsed file, ready for the caller to append to a scene.
/// All indices refer to this struct's own vectors.
#[derive(Clone, Debug)]
pub struct ImportedScene {
    pub format: ImportFormat,
    /// Scene name from the file, when it carries one.
    pub name: Option<String>,
    /// Every node, in file order. Joints are nodes too.
    pub nodes: Vec<ImportedNode>,
    /// Indices into `nodes` the file marks as scene roots.
    pub roots: Vec<usize>,
    pub meshes: Vec<ImportedMesh>,
    pub materials: Vec<ImportedMaterial>,
    pub skins: Vec<ImportedSkin>,
    pub animations: Vec<ImportedAnimation>,
    /// Everything skipped, approximated or over a scene cap, in
    /// plain words for the import status line. Empty means the
    /// file imported exactly as authored.
    pub warnings: Vec<String>,
}

impl ImportedScene {
    pub fn total_vertices(&self) -> usize {
        self.meshes.iter().map(|mesh| mesh.positions.len()).sum()
    }

    pub fn total_triangles(&self) -> usize {
        self.meshes.iter().map(|mesh| mesh.indices.len() / 3).sum()
    }
}

/// One node of the hierarchy: an object, a joint, or an empty
/// grouping node. Cameras and lights keep their node (so children
/// and animation targets stay valid) but carry no payload; that
/// is reported in the warnings.
#[derive(Clone, Debug)]
pub struct ImportedNode {
    pub name: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    /// Local transform, Z-up, Euler XYZ degrees. Derived from
    /// `local_matrix`; shear in a glTF matrix node cannot be
    /// represented here and is reported in the warnings.
    pub transform: Transform,
    /// Local matrix, Z-up, exactly as authored (conjugated).
    /// Integration that needs shear or a mirrored scale should
    /// bake from this; the project validator rejects non-positive
    /// scale, which is also warned about.
    pub local_matrix: Mat4,
    /// Index into [`ImportedScene::meshes`].
    pub mesh: Option<usize>,
    /// Index into [`ImportedScene::skins`].
    pub skin: Option<usize>,
    /// Morph weights for this node's mesh, parallel to its
    /// morph targets. Empty when the mesh has none.
    pub morph_weights: Vec<f32>,
}

/// One mesh, primitives merged into a single indexed triangle
/// list. Per-vertex vectors are parallel to `positions`, except
/// `colors`, `joints` and `weights`, which are empty when the
/// file carries none of them.
#[derive(Clone, Debug, Default)]
pub struct ImportedMesh {
    pub name: String,
    /// Z-up, local to the referencing node.
    pub positions: Vec<Vec3>,
    /// Unit length, or zero where the file and the geometry give
    /// no direction (warned). Computed from faces when the file
    /// omits normals.
    pub normals: Vec<Vec3>,
    /// glTF top-left origin; `(0, 0)` where the file has no UVs.
    pub uvs: Vec<[f32; 2]>,
    /// Linear RGBA vertex colors, or empty.
    pub colors: Vec<[f32; 4]>,
    /// Triangle indices into the per-vertex vectors.
    pub indices: Vec<u32>,
    /// Material slot per triangle, parallel to `indices / 3`.
    pub triangle_materials: Vec<u16>,
    /// Slot table: index into [`ImportedScene::materials`], or
    /// `None` for the file's default material.
    pub material_slots: Vec<Option<usize>>,
    /// Skin joint indices (into the skin's joint list, not node
    /// indices), 4 per vertex, or empty.
    pub joints: Vec<[u16; 4]>,
    /// Skin weights, 4 per vertex, renormalized to sum 1 where
    /// the file gave any weight, or empty.
    pub weights: Vec<[f32; 4]>,
    pub morph_targets: Vec<ImportedMorphTarget>,
    /// Default morph weights from the mesh itself; a node's
    /// weights override these.
    pub morph_weights: Vec<f32>,
}

impl ImportedMesh {
    /// Render geometry in forge-core's shape. Vertex colors,
    /// skin and morph data have no home in [`MeshData`] and stay
    /// on this struct for integration to consume.
    pub fn to_mesh_data(&self) -> MeshData {
        MeshData {
            positions: self.positions.clone(),
            normals: self.normals.clone(),
            uvs: self.uvs.clone(),
            indices: self.indices.clone(),
            triangle_materials: self.triangle_materials.clone(),
            colors: self.colors.clone(),
        }
    }

    /// Editable geometry: triangles as faces, slots carried over.
    /// Vertices are not welded, so UV/normal seams stay split
    /// exactly as authored.
    pub fn to_edit_mesh(&self) -> EditMesh {
        let faces = self
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|triangle| triangle.to_vec())
            .collect();
        let mut mesh = EditMesh::new(self.positions.clone(), faces);
        if self.triangle_materials.iter().any(|&slot| slot != 0) {
            mesh.face_materials = self.triangle_materials.clone();
        }
        if self.colors.len() == self.positions.len() {
            mesh.vertex_colors = self.colors.clone();
        }
        if self.uvs.len() == self.positions.len() && !self.uvs.is_empty() {
            mesh.uv_corners = self
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|triangle| {
                    triangle
                        .iter()
                        .map(|&v| self.uvs[v as usize])
                        .collect::<Vec<_>>()
                })
                .collect();
        }
        mesh
    }
}

/// One morph target (shape key): position deltas parallel to the
/// mesh vertices, Z-up. Normal deltas are parallel too, or empty
/// when the file carries none.
#[derive(Clone, Debug)]
pub struct ImportedMorphTarget {
    pub name: String,
    pub position_deltas: Vec<Vec3>,
    pub normal_deltas: Vec<Vec3>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ImportedAlphaMode {
    Opaque,
    /// Cutout at this alpha threshold.
    Mask {
        cutoff: f32,
    },
    Blend,
}

/// A decoded embedded texture plus which UV set it samples.
/// Only `TEXCOORD_0` is imported into mesh UVs; a non-zero
/// `tex_coord` is warned about and kept here so integration can
/// decide.
#[derive(Clone, Debug)]
pub struct ImportedTexture {
    pub data: Arc<TextureData>,
    pub tex_coord: u32,
}

/// One PBR material. Colors are linear, matching
/// [`crate::Material`]. Extra texture slots beyond base color
/// have no home in the current material model yet; they are kept
/// here rather than dropped so integration can warn or store.
#[derive(Clone, Debug)]
pub struct ImportedMaterial {
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub emissive_strength: f32,
    pub alpha_mode: ImportedAlphaMode,
    pub double_sided: bool,
    pub base_color_texture: Option<ImportedTexture>,
    /// glTF packing: green is roughness, blue is metallic.
    pub metallic_roughness_texture: Option<ImportedTexture>,
    pub normal_texture: Option<ImportedTexture>,
    pub emissive_texture: Option<ImportedTexture>,
    pub occlusion_texture: Option<ImportedTexture>,
}

impl ImportedMaterial {
    /// Library material in forge-core's shape. Only the base
    /// color texture carries over; alpha mask cutoffs and the
    /// extra texture slots stay on this struct (warned at parse
    /// time when present).
    pub fn to_material(&self, id: MaterialId) -> Material {
        Material {
            id,
            name: self.name.clone(),
            base_color: self.base_color,
            metallic: self.metallic,
            roughness: self.roughness,
            emissive: self.emissive,
            emissive_strength: self.emissive_strength,
            texture: self
                .base_color_texture
                .as_ref()
                .map(|texture| texture.data.clone()),
            node_graph: None,
        }
    }
}

/// One skin: joint node indices plus their inverse bind
/// matrices (Z-up, parallel to `joints`; identity where the file
/// omits them).
#[derive(Clone, Debug)]
pub struct ImportedSkin {
    pub name: String,
    pub joints: Vec<usize>,
    pub skeleton_root: Option<usize>,
    pub inverse_bind_matrices: Vec<Mat4>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportedInterpolation {
    Linear,
    Step,
    /// Values are `(in_tangent, value, out_tangent)` triples per
    /// key, as authored; integration must sample or drop the
    /// tangents (warned at parse time).
    CubicSpline,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportedPath {
    Translation,
    Rotation,
    Scale,
    MorphWeights,
}

/// Channel values, already converted to Z-up. Rotation values
/// are quaternions (integration converts to Euler degrees for
/// keyframes); morph weights are one row per key, parallel to
/// the target mesh's morph targets.
#[derive(Clone, Debug, PartialEq)]
pub enum ImportedValues {
    Translation(Vec<Vec3>),
    Rotation(Vec<Quat>),
    Scale(Vec<Vec3>),
    MorphWeights(Vec<Vec<f32>>),
}

#[derive(Clone, Debug)]
pub struct ImportedChannel {
    /// Index into [`ImportedScene::nodes`].
    pub node: usize,
    pub path: ImportedPath,
    pub interpolation: ImportedInterpolation,
    /// Key times in seconds, as authored.
    pub times: Vec<f32>,
    pub values: ImportedValues,
}

#[derive(Clone, Debug)]
pub struct ImportedAnimation {
    pub name: String,
    /// Last key time across channels, in seconds.
    pub duration_secs: f32,
    pub channels: Vec<ImportedChannel>,
}

/// Collects warnings, dropping exact duplicates so a per-vertex
/// or per-primitive problem cannot flood the status line.
#[derive(Default)]
struct Warnings {
    list: Vec<String>,
    seen: HashSet<String>,
}

impl Warnings {
    fn warn(&mut self, message: String) {
        if self.seen.insert(message.clone()) {
            self.list.push(message);
        }
    }
}

/// Y-up (glTF/OBJ) point or direction to Z-up (forge-core):
/// the inverse of the exporter's `(x, z, -y)`.
fn yup_to_zup(v: Vec3) -> Vec3 {
    Vec3::new(v.x, -v.z, v.y)
}

/// Basis change C mapping Z-up to Y-up, as a rotation.
fn zup_to_yup_quat() -> Quat {
    Quat::from_mat3(&glam::Mat3::from_cols(
        Vec3::X,
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::Y,
    ))
}

/// Conjugate a Y-up rotation into Z-up: `C^-1 * q * C`.
fn yup_quat_to_zup(q: Quat) -> Quat {
    let c = zup_to_yup_quat();
    (c.inverse() * q * c).normalize()
}

/// Conjugate a Y-up matrix into Z-up: `C^-1 * M * C`.
fn yup_matrix_to_zup(matrix: Mat4) -> Mat4 {
    let c = Mat4::from_cols(
        Vec3::X.extend(0.0),
        Vec3::new(0.0, 0.0, -1.0).extend(0.0),
        Vec3::Y.extend(0.0),
        Vec3::ZERO.extend(1.0),
    );
    c.inverse() * matrix * c
}

/// Y-up scale to Z-up scale: the up axis moves from Y to Z.
fn yup_scale_to_zup(scale: Vec3) -> Vec3 {
    Vec3::new(scale.x, scale.z, scale.y)
}

fn clean_name(
    raw: Option<&str>,
    fallback: &str,
    limits: &ImportLimits,
    warnings: &mut Warnings,
) -> String {
    let raw = raw.unwrap_or("");
    let cleaned: String = raw
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    let cleaned = cleaned.trim();
    if cleaned.is_empty() {
        return fallback.to_string();
    }
    if cleaned.chars().count() > limits.max_name_chars {
        warnings.warn(format!(
            "a name longer than {} characters was truncated",
            limits.max_name_chars
        ));
        return cleaned.chars().take(limits.max_name_chars).collect();
    }
    cleaned.to_string()
}

fn clamp_unit(value: f32, what: &str, warnings: &mut Warnings) -> f32 {
    if !(0.0..=1.0).contains(&value) {
        warnings.warn(format!("{what} value {value} was clamped to 0..=1"));
    }
    value.clamp(0.0, 1.0)
}

/// Import a GLB file under the default phone caps.
pub fn import_glb(bytes: &[u8]) -> Result<ImportedScene, ImportError> {
    import_glb_with_limits(bytes, &ImportLimits::default())
}

/// Import an OBJ file under the default caps. An `mtllib`
/// reference is reported in the warnings, never fetched; pass
/// the library bytes to [`import_obj_with_mtl`] to use them.
pub fn import_obj(bytes: &[u8]) -> Result<ImportedScene, ImportError> {
    import_obj_with_limits(bytes, None, &ImportLimits::default())
}

/// Import an OBJ file plus its MTL library bytes, when the
/// caller already has them (for example picked together).
pub fn import_obj_with_mtl(
    obj_bytes: &[u8],
    mtl_bytes: Option<&[u8]>,
) -> Result<ImportedScene, ImportError> {
    import_obj_with_limits(obj_bytes, mtl_bytes, &ImportLimits::default())
}

/// Sniff the format: GLB magic imports as GLB, anything else is
/// tried as OBJ text. Plain `.gltf` JSON is rejected with the
/// reason: its buffers and images live in external files this
/// importer never fetches.
pub fn import_auto(bytes: &[u8]) -> Result<ImportedScene, ImportError> {
    if bytes.starts_with(b"glTF") {
        import_glb(bytes)
    } else if bytes
        .iter()
        .find(|b| !b.is_ascii_whitespace())
        .is_some_and(|&b| b == b'{')
        && std::str::from_utf8(&bytes[..bytes.len().min(4096)])
            .is_ok_and(|head| head.contains("\"asset\""))
    {
        Err(unsupported(
            "plain .gltf JSON references external buffers/images, which are never fetched; export a .glb instead",
        ))
    } else {
        import_obj(bytes)
    }
}

pub fn import_glb_with_limits(
    bytes: &[u8],
    limits: &ImportLimits,
) -> Result<ImportedScene, ImportError> {
    check_count("GLB file bytes", bytes.len(), limits.max_file_bytes)?;
    let (json, bin) = parse_glb_container(bytes, limits)?;
    let mut parser = GlbParser::new(&json, bin, limits)?;
    parser.parse_scene()
}

pub fn import_obj_with_limits(
    obj_bytes: &[u8],
    mtl_bytes: Option<&[u8]>,
    limits: &ImportLimits,
) -> Result<ImportedScene, ImportError> {
    check_count("OBJ file bytes", obj_bytes.len(), limits.max_file_bytes)?;
    if let Some(mtl) = mtl_bytes {
        check_count("MTL file bytes", mtl.len(), limits.max_file_bytes)?;
    }
    parse_obj(obj_bytes, mtl_bytes, limits)
}

/// Split a GLB into its JSON document and binary chunk.
fn parse_glb_container<'a>(
    bytes: &'a [u8],
    limits: &ImportLimits,
) -> Result<(Value, Option<&'a [u8]>), ImportError> {
    if bytes.len() < 12 {
        return Err(invalid("GLB file is shorter than its 12-byte header"));
    }
    if &bytes[0..4] != b"glTF" {
        return Err(invalid("not a GLB file (missing glTF magic)"));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
    if version != 2 {
        return Err(unsupported(format!(
            "GLB version {version} is not supported (only glTF 2.0)"
        )));
    }
    let declared = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes")) as usize;
    if declared < 12 || declared > bytes.len() {
        return Err(invalid(format!(
            "GLB header declares {declared} bytes but the file has {}",
            bytes.len()
        )));
    }
    let body = &bytes[12..declared];
    let mut offset = 0usize;
    let mut json: Option<Value> = None;
    let mut bin: Option<&[u8]> = None;
    let mut chunk_index = 0usize;
    while offset < body.len() {
        if body.len() - offset < 8 {
            return Err(invalid("GLB has a truncated chunk header"));
        }
        let length =
            u32::from_le_bytes(body[offset..offset + 4].try_into().expect("4 bytes")) as usize;
        let kind = &body[offset + 4..offset + 8];
        let start = offset
            .checked_add(8)
            .ok_or_else(|| invalid("GLB chunk offset overflow"))?;
        let end = start
            .checked_add(length)
            .ok_or_else(|| invalid("GLB chunk length overflow"))?;
        if end > body.len() {
            return Err(invalid("GLB chunk runs past the end of the file"));
        }
        let chunk = &body[start..end];
        match kind {
            b"JSON" => {
                if chunk_index != 0 || json.is_some() {
                    return Err(invalid("GLB JSON chunk must be first and unique"));
                }
                check_count("GLB JSON bytes", chunk.len(), limits.max_json_bytes)?;
                json = Some(
                    serde_json::from_slice(chunk)
                        .map_err(|error| invalid(format!("GLB JSON is invalid: {error}")))?,
                );
            }
            b"BIN\0" => {
                if bin.is_some() {
                    return Err(invalid("GLB has more than one BIN chunk"));
                }
                bin = Some(chunk);
            }
            _ => {
                // Unknown chunks are skipped per spec; the caller
                // learns nothing was lost that we understand.
            }
        }
        offset = end;
        chunk_index += 1;
    }
    let json = json.ok_or_else(|| invalid("GLB has no JSON chunk"))?;
    Ok((json, bin))
}

// ---- JSON field helpers -------------------------------------------

type JsonObject = serde_json::Map<String, Value>;

fn as_object<'a>(value: &'a Value, ctx: &str) -> Result<&'a JsonObject, ImportError> {
    value
        .as_object()
        .ok_or_else(|| invalid(format!("{ctx} is not a JSON object")))
}

fn array_field<'a>(
    object: &'a JsonObject,
    field: &str,
    ctx: &str,
) -> Result<&'a [Value], ImportError> {
    match object.get(field) {
        None => Ok(&[]),
        Some(value) => value
            .as_array()
            .map(Vec::as_slice)
            .ok_or_else(|| invalid(format!("{ctx}.{field} is not an array"))),
    }
}

fn usize_value(value: &Value, ctx: &str) -> Result<usize, ImportError> {
    let raw = value
        .as_u64()
        .ok_or_else(|| invalid(format!("{ctx} is not a non-negative integer")))?;
    usize::try_from(raw).map_err(|_| invalid(format!("{ctx} is too large")))
}

fn opt_usize_field(
    object: &JsonObject,
    field: &str,
    ctx: &str,
) -> Result<Option<usize>, ImportError> {
    match object.get(field) {
        None => Ok(None),
        Some(value) => Ok(Some(usize_value(value, &format!("{ctx}.{field}"))?)),
    }
}

fn req_usize_field(object: &JsonObject, field: &str, ctx: &str) -> Result<usize, ImportError> {
    opt_usize_field(object, field, ctx)?.ok_or_else(|| invalid(format!("{ctx} is missing {field}")))
}

fn f32_value(value: &Value, ctx: &str) -> Result<f32, ImportError> {
    let raw = value
        .as_f64()
        .ok_or_else(|| invalid(format!("{ctx} is not a number")))?;
    let value = raw as f32;
    if !value.is_finite() {
        return Err(invalid(format!("{ctx} is not finite")));
    }
    Ok(value)
}

fn opt_f32_field(object: &JsonObject, field: &str, ctx: &str) -> Result<Option<f32>, ImportError> {
    match object.get(field) {
        None => Ok(None),
        Some(value) => Ok(Some(f32_value(value, &format!("{ctx}.{field}"))?)),
    }
}

fn f32_array<const N: usize>(
    object: &JsonObject,
    field: &str,
    ctx: &str,
) -> Result<Option<[f32; N]>, ImportError> {
    let Some(value) = object.get(field) else {
        return Ok(None);
    };
    let items = value
        .as_array()
        .ok_or_else(|| invalid(format!("{ctx}.{field} is not an array")))?;
    if items.len() != N {
        return Err(invalid(format!(
            "{ctx}.{field} has {} numbers, expected {N}",
            items.len()
        )));
    }
    let mut out = [0.0f32; N];
    for (slot, item) in out.iter_mut().zip(items) {
        *slot = f32_value(item, &format!("{ctx}.{field}"))?;
    }
    Ok(Some(out))
}

fn string_field<'a>(object: &'a JsonObject, field: &str) -> Option<&'a str> {
    object.get(field).and_then(Value::as_str)
}

fn bool_field(object: &JsonObject, field: &str) -> bool {
    object.get(field).and_then(Value::as_bool).unwrap_or(false)
}

// ---- GLB parser ----------------------------------------------------

enum BufferData<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
    /// External URI: recorded, never fetched.
    External(String),
}

impl BufferData<'_> {
    fn as_slice(&self) -> Option<&[u8]> {
        match self {
            Self::Borrowed(bytes) => Some(bytes),
            Self::Owned(bytes) => Some(bytes),
            Self::External(_) => None,
        }
    }
}

#[derive(Clone, Copy)]
struct BufferView {
    buffer: usize,
    offset: usize,
    length: usize,
    stride: Option<usize>,
}

#[derive(Clone, Copy)]
struct Accessor {
    buffer_view: Option<usize>,
    byte_offset: usize,
    component_type: u32,
    count: usize,
    components: usize,
    normalized: bool,
    sparse: bool,
}

impl Accessor {
    fn component_size(&self) -> usize {
        match self.component_type {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            _ => 4, // 5125 u32, 5126 f32; validated at parse time
        }
    }
}

struct GlbParser<'a> {
    root: &'a JsonObject,
    limits: &'a ImportLimits,
    warnings: Warnings,
    buffers: Vec<BufferData<'a>>,
    buffer_views: Vec<BufferView>,
    accessors: Vec<Accessor>,
    /// Decoded image cache: image index -> texture or skip.
    image_cache: HashMap<usize, Option<Arc<TextureData>>>,
    texture_bytes_decoded: usize,
    /// Decoded RGBA bytes kept so far; capped at the project
    /// texture budget so an import cannot poison autosave.
    texture_rgba_kept: usize,
    total_vertices: usize,
    total_indices: usize,
    total_primitives: usize,
    total_morph_vertices: usize,
    total_channels: usize,
    total_keys: usize,
}

impl<'a> GlbParser<'a> {
    fn new(
        json: &'a Value,
        bin: Option<&'a [u8]>,
        limits: &'a ImportLimits,
    ) -> Result<Self, ImportError> {
        let root = as_object(json, "glTF root")?;
        let mut warnings = Warnings::default();
        // Asset version + extension gate, before any allocation
        // driven by file-controlled counts.
        let asset = root
            .get("asset")
            .ok_or_else(|| invalid("glTF is missing its asset block"))?;
        let asset = as_object(asset, "asset")?;
        let version = string_field(asset, "version").unwrap_or("");
        if !version.starts_with("2.") && version != "2" {
            return Err(unsupported(format!(
                "glTF version {version:?} is not supported (only 2.x)"
            )));
        }
        const HANDLED_EXTENSIONS: [&str; 4] = [
            "KHR_materials_emissive_strength",
            "KHR_materials_unlit",
            "KHR_texture_transform",
            "KHR_materials_specular",
        ];
        for required in array_field(root, "extensionsRequired", "glTF")? {
            let name = required.as_str().unwrap_or("<non-string>");
            if !HANDLED_EXTENSIONS.contains(&name) {
                return Err(unsupported(format!(
                    "this GLB requires the {name} extension, which AinForge cannot decode"
                )));
            }
        }
        for used in array_field(root, "extensionsUsed", "glTF")? {
            let name = used.as_str().unwrap_or("<non-string>");
            if !HANDLED_EXTENSIONS.contains(&name) {
                warnings.warn(format!(
                    "the {name} extension is not imported; affected data may look different"
                ));
            }
        }

        // Buffers: BIN chunk, embedded data URI, or external
        // (recorded, never fetched).
        let buffer_defs = array_field(root, "buffers", "glTF")?;
        check_count("buffers", buffer_defs.len(), 64)?;
        let mut buffers = Vec::with_capacity(buffer_defs.len());
        for (index, def) in buffer_defs.iter().enumerate() {
            let ctx = format!("buffers[{index}]");
            let def = as_object(def, &ctx)?;
            let declared = req_usize_field(def, "byteLength", &ctx)?;
            check_count("buffer bytes", declared, limits.max_file_bytes)?;
            let data = match string_field(def, "uri") {
                None => {
                    if index != 0 {
                        return Err(invalid(format!(
                            "{ctx} has no URI but is not the GLB binary buffer"
                        )));
                    }
                    let bin = bin.ok_or_else(|| {
                        invalid("GLB declares a binary buffer but has no BIN chunk")
                    })?;
                    if declared > bin.len() {
                        return Err(invalid(format!(
                            "{ctx} declares {declared} bytes but the BIN chunk has {}",
                            bin.len()
                        )));
                    }
                    BufferData::Borrowed(&bin[..declared])
                }
                Some(uri) if uri.starts_with("data:") => {
                    let decoded = decode_data_uri(uri, limits)?;
                    if declared > decoded.len() {
                        return Err(invalid(format!(
                            "{ctx} declares {declared} bytes but its data URI has {}",
                            decoded.len()
                        )));
                    }
                    let mut decoded = decoded;
                    decoded.truncate(declared);
                    BufferData::Owned(decoded)
                }
                Some(uri) => BufferData::External(uri.to_string()),
            };
            buffers.push(data);
        }
        if bin.is_some() && buffers.is_empty() {
            warnings.warn("GLB BIN chunk is not referenced by any buffer".to_string());
        }

        // Buffer views.
        let view_defs = array_field(root, "bufferViews", "glTF")?;
        check_count("buffer views", view_defs.len(), limits.max_buffer_views)?;
        let mut buffer_views = Vec::with_capacity(view_defs.len());
        for (index, def) in view_defs.iter().enumerate() {
            let ctx = format!("bufferViews[{index}]");
            let def = as_object(def, &ctx)?;
            let buffer = req_usize_field(def, "buffer", &ctx)?;
            if buffer >= buffers.len() {
                return Err(invalid(format!("{ctx} references missing buffer {buffer}")));
            }
            let offset = opt_usize_field(def, "byteOffset", &ctx)?.unwrap_or(0);
            let length = req_usize_field(def, "byteLength", &ctx)?;
            let stride = opt_usize_field(def, "byteStride", &ctx)?;
            if let Some(stride) = stride {
                if stride == 0 || stride > 252 {
                    return Err(invalid(format!("{ctx} has invalid byteStride {stride}")));
                }
            }
            if let Some(bytes) = buffers[buffer].as_slice() {
                let end = offset
                    .checked_add(length)
                    .ok_or_else(|| invalid(format!("{ctx} range overflows")))?;
                if end > bytes.len() {
                    return Err(invalid(format!(
                        "{ctx} range {offset}..{end} runs past its {}-byte buffer",
                        bytes.len()
                    )));
                }
            }
            buffer_views.push(BufferView {
                buffer,
                offset,
                length,
                stride,
            });
        }

        // Accessors (metadata only; data reads on demand).
        let accessor_defs = array_field(root, "accessors", "glTF")?;
        check_count("accessors", accessor_defs.len(), limits.max_accessors)?;
        let mut accessors = Vec::with_capacity(accessor_defs.len());
        for (index, def) in accessor_defs.iter().enumerate() {
            let ctx = format!("accessors[{index}]");
            let def = as_object(def, &ctx)?;
            let component_type = req_usize_field(def, "componentType", &ctx)?;
            if ![5120, 5121, 5122, 5123, 5125, 5126].contains(&component_type) {
                return Err(invalid(format!(
                    "{ctx} has unknown componentType {component_type}"
                )));
            }
            let components = match string_field(def, "type") {
                Some("SCALAR") => 1,
                Some("VEC2") => 2,
                Some("VEC3") => 3,
                Some("VEC4") => 4,
                Some("MAT4") => 16,
                other => return Err(invalid(format!("{ctx} has unsupported type {other:?}"))),
            };
            let count = req_usize_field(def, "count", &ctx)?;
            check_count("accessor elements", count, limits.max_accessor_count)?;
            let buffer_view = opt_usize_field(def, "bufferView", &ctx)?;
            if let Some(view) = buffer_view {
                if view >= buffer_views.len() {
                    return Err(invalid(format!(
                        "{ctx} references missing bufferView {view}"
                    )));
                }
            }
            accessors.push(Accessor {
                buffer_view,
                byte_offset: opt_usize_field(def, "byteOffset", &ctx)?.unwrap_or(0),
                component_type: component_type as u32,
                count,
                components,
                normalized: bool_field(def, "normalized"),
                sparse: def.contains_key("sparse"),
            });
        }

        Ok(Self {
            root,
            limits,
            warnings,
            buffers,
            buffer_views,
            accessors,
            image_cache: HashMap::new(),
            texture_bytes_decoded: 0,
            texture_rgba_kept: 0,
            total_vertices: 0,
            total_indices: 0,
            total_primitives: 0,
            total_morph_vertices: 0,
            total_channels: 0,
            total_keys: 0,
        })
    }

    fn accessor(&self, index: usize, ctx: &str) -> Result<Accessor, ImportError> {
        self.accessors
            .get(index)
            .copied()
            .ok_or_else(|| invalid(format!("{ctx} references missing accessor {index}")))
    }

    /// Byte range of one accessor's packed/strided data inside
    /// its buffer, fully bounds-checked.
    fn accessor_bytes(
        &self,
        accessor: &Accessor,
        ctx: &str,
    ) -> Result<Option<(&[u8], usize)>, ImportError> {
        // Returns (buffer bytes, stride); element i component c
        // lives at view.offset + accessor.byte_offset + i*stride
        // + c*component_size. None means an all-zero accessor
        // (no bufferView, legal in glTF).
        let Some(view_index) = accessor.buffer_view else {
            return Ok(None);
        };
        let view = self.buffer_views[view_index];
        let Some(bytes) = self.buffers[view.buffer].as_slice() else {
            let uri = match &self.buffers[view.buffer] {
                BufferData::External(uri) => uri.clone(),
                _ => String::new(),
            };
            return Err(unsupported(format!(
                "{ctx} needs external buffer {uri:?}, which is never fetched; export a self-contained GLB"
            )));
        };
        let element_size = accessor
            .components
            .checked_mul(accessor.component_size())
            .ok_or_else(|| invalid(format!("{ctx} element size overflows")))?;
        let stride = view.stride.unwrap_or(element_size);
        if stride < element_size {
            return Err(invalid(format!(
                "{ctx} byteStride {stride} is smaller than its {element_size}-byte element"
            )));
        }
        if accessor.count > 0 {
            let span = stride
                .checked_mul(accessor.count - 1)
                .and_then(|span| span.checked_add(element_size))
                .and_then(|span| span.checked_add(accessor.byte_offset))
                .ok_or_else(|| invalid(format!("{ctx} data range overflows")))?;
            if span > view.length {
                return Err(invalid(format!(
                    "{ctx} needs {span} bytes but its buffer view has {}",
                    view.length
                )));
            }
        }
        Ok(Some((
            &bytes[view.offset..view.offset + view.length],
            stride,
        )))
    }

    /// Read an accessor as floats. Integer data converts raw, or
    /// normalized to 0..=1 / -1..=1 when the accessor says so.
    /// Float data must be finite.
    fn read_f32s(
        &self,
        index: usize,
        components: usize,
        ctx: &str,
    ) -> Result<Vec<f32>, ImportError> {
        let accessor = self.accessor(index, ctx)?;
        if accessor.components != components {
            return Err(invalid(format!(
                "{ctx} accessor {index} has {} components, expected {components}",
                accessor.components
            )));
        }
        let total = accessor
            .count
            .checked_mul(components)
            .ok_or_else(|| invalid(format!("{ctx} size overflows")))?;
        let mut out = vec![0.0f32; total];
        let Some((bytes, stride)) = self.accessor_bytes(&accessor, ctx)? else {
            return Ok(out);
        };
        let size = accessor.component_size();
        for element in 0..accessor.count {
            for component in 0..components {
                let at = accessor.byte_offset + element * stride + component * size;
                let raw = &bytes[at..at + size];
                let value = decode_scalar(raw, accessor.component_type, accessor.normalized);
                if !value.is_finite() {
                    return Err(invalid(format!(
                        "{ctx} contains a non-finite value at element {element}"
                    )));
                }
                out[element * components + component] = value;
            }
        }
        Ok(out)
    }

    /// Read an accessor as unsigned integers (indices, joints).
    fn read_u32s(
        &self,
        index: usize,
        components: usize,
        ctx: &str,
    ) -> Result<Vec<u32>, ImportError> {
        let accessor = self.accessor(index, ctx)?;
        if accessor.components != components {
            return Err(invalid(format!(
                "{ctx} accessor {index} has {} components, expected {components}",
                accessor.components
            )));
        }
        if accessor.normalized || ![5121, 5123, 5125].contains(&accessor.component_type) {
            return Err(invalid(format!(
                "{ctx} accessor {index} is not unsigned integer data"
            )));
        }
        let total = accessor
            .count
            .checked_mul(components)
            .ok_or_else(|| invalid(format!("{ctx} size overflows")))?;
        let mut out = vec![0u32; total];
        let Some((bytes, stride)) = self.accessor_bytes(&accessor, ctx)? else {
            return Ok(out);
        };
        let size = accessor.component_size();
        for element in 0..accessor.count {
            for component in 0..components {
                let at = accessor.byte_offset + element * stride + component * size;
                let raw = &bytes[at..at + size];
                out[element * components + component] = match accessor.component_type {
                    5121 => raw[0] as u32,
                    5123 => u16::from_le_bytes(raw.try_into().expect("2 bytes")) as u32,
                    _ => u32::from_le_bytes(raw.try_into().expect("4 bytes")),
                };
            }
        }
        Ok(out)
    }
}

fn decode_scalar(raw: &[u8], component_type: u32, normalized: bool) -> f32 {
    match component_type {
        5120 => {
            let value = raw[0] as i8;
            if normalized {
                (value as f32 / 127.0).max(-1.0)
            } else {
                value as f32
            }
        }
        5121 => {
            let value = raw[0];
            if normalized {
                value as f32 / 255.0
            } else {
                value as f32
            }
        }
        5122 => {
            let value = i16::from_le_bytes(raw.try_into().expect("2 bytes"));
            if normalized {
                (value as f32 / 32767.0).max(-1.0)
            } else {
                value as f32
            }
        }
        5123 => {
            let value = u16::from_le_bytes(raw.try_into().expect("2 bytes"));
            if normalized {
                value as f32 / 65535.0
            } else {
                value as f32
            }
        }
        5125 => u32::from_le_bytes(raw.try_into().expect("4 bytes")) as f32,
        _ => f32::from_le_bytes(raw.try_into().expect("4 bytes")),
    }
}

/// Decode a `data:...;base64,...` URI under the file cap.
/// Percent-encoded data URIs are not decoded (glTF writers use
/// base64 for binary data).
fn decode_data_uri(uri: &str, limits: &ImportLimits) -> Result<Vec<u8>, ImportError> {
    use base64::Engine;
    let Some((meta, payload)) = uri.split_once(',') else {
        return Err(invalid("data URI has no payload separator"));
    };
    if !meta.ends_with(";base64") {
        return Err(unsupported(
            "only base64 data URIs are decoded; export a self-contained GLB",
        ));
    }
    // Base64 expands by 4/3; reject before allocating the decode.
    check_count(
        "data URI bytes",
        payload.len(),
        limits.max_file_bytes.saturating_mul(4) / 3 + 4,
    )?;
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|_| invalid("data URI payload is not valid base64"))?;
    check_count(
        "decoded data URI bytes",
        decoded.len(),
        limits.max_file_bytes,
    )?;
    Ok(decoded)
}

impl GlbParser<'_> {
    /// Decode one embedded image, cached. External URIs, other
    /// formats and over-cap images skip with a warning.
    fn image(&mut self, index: usize) -> Result<Option<Arc<TextureData>>, ImportError> {
        if let Some(cached) = self.image_cache.get(&index) {
            return Ok(cached.clone());
        }
        let images = array_field(self.root, "images", "glTF")?;
        check_count("images", images.len(), self.limits.max_images)?;
        let def = images
            .get(index)
            .ok_or_else(|| invalid(format!("texture references missing image {index}")))?;
        let ctx = format!("images[{index}]");
        let def = as_object(def, &ctx)?;
        let name = clean_name(
            string_field(def, "name"),
            &format!("image {index}"),
            self.limits,
            &mut self.warnings,
        );
        let bytes: Option<Vec<u8>> = if let Some(uri) = string_field(def, "uri") {
            if uri.starts_with("data:") {
                Some(decode_data_uri(uri, self.limits)?)
            } else {
                self.warnings.warn(format!(
                    "texture {name:?} is an external file ({uri:?}) and was not fetched"
                ));
                None
            }
        } else if let Some(view_index) = opt_usize_field(def, "bufferView", &ctx)? {
            let mime = string_field(def, "mimeType").unwrap_or("");
            if mime != "image/png" && mime != "image/jpeg" {
                self.warnings.warn(format!(
                    "texture {name:?} has format {mime:?}; only PNG/JPEG import, so it was skipped"
                ));
                None
            } else {
                let view = *self.buffer_views.get(view_index).ok_or_else(|| {
                    invalid(format!("{ctx} references missing bufferView {view_index}"))
                })?;
                match self.buffers[view.buffer].as_slice() {
                    Some(buffer) => Some(buffer[view.offset..view.offset + view.length].to_vec()),
                    None => {
                        self.warnings.warn(format!(
                            "texture {name:?} lives in an external buffer and was not fetched"
                        ));
                        None
                    }
                }
            }
        } else {
            self.warnings.warn(format!(
                "texture {name:?} has no image data and was skipped"
            ));
            None
        };
        let decoded = match bytes {
            None => None,
            Some(bytes) => {
                if bytes.len() > self.limits.max_texture_bytes {
                    self.warnings.warn(format!(
                        "texture {name:?} is {} bytes, over the {}-byte per-texture import cap, and was skipped",
                        bytes.len(),
                        self.limits.max_texture_bytes
                    ));
                    None
                } else if self
                    .texture_bytes_decoded
                    .checked_add(bytes.len())
                    .is_none_or(|total| total > self.limits.max_texture_bytes_total)
                {
                    self.warnings.warn(format!(
                        "texture {name:?} was skipped: the import texture byte budget is used up"
                    ));
                    None
                } else {
                    self.texture_bytes_decoded += bytes.len();
                    match TextureData::import(&bytes) {
                        Ok(texture)
                            if self
                                .texture_rgba_kept
                                .checked_add(texture.rgba.len())
                                .is_none_or(|total| total > MAX_PROJECT_TEXTURE_BYTES) =>
                        {
                            self.warnings.warn(format!(
                                "texture {name:?} was skipped: decoded textures would pass the {} MiB project budget (autosave cap)",
                                MAX_PROJECT_TEXTURE_BYTES / (1024 * 1024)
                            ));
                            None
                        }
                        Ok(texture) => {
                            self.texture_rgba_kept += texture.rgba.len();
                            if bytes.len() > MAX_TEXTURE_BYTES
                                || texture.encoded.len() != bytes.len()
                            {
                                self.warnings.warn(format!(
                                    "texture {name:?} was downscaled/re-encoded to fit the {}px / 1 MiB material caps",
                                    crate::material::MAX_TEXTURE_DIMENSION
                                ));
                            }
                            Some(texture)
                        }
                        Err(error) => {
                            self.warnings.warn(format!(
                                "texture {name:?} could not be decoded ({error}) and was skipped"
                            ));
                            None
                        }
                    }
                }
            }
        };
        self.image_cache.insert(index, decoded.clone());
        Ok(decoded)
    }

    /// Resolve a material texture reference `{index, texCoord}`.
    fn texture_ref(
        &mut self,
        material: &JsonObject,
        field: &str,
        ctx: &str,
    ) -> Result<Option<ImportedTexture>, ImportError> {
        let Some(value) = material.get(field) else {
            return Ok(None);
        };
        let reference = as_object(value, &format!("{ctx}.{field}"))?;
        let texture_index = req_usize_field(reference, "index", &format!("{ctx}.{field}"))?;
        let tex_coord =
            opt_usize_field(reference, "texCoord", &format!("{ctx}.{field}"))?.unwrap_or(0);
        let tex_coord = u32::try_from(tex_coord)
            .map_err(|_| invalid(format!("{ctx}.{field}.texCoord is too large")))?;
        if tex_coord != 0 {
            self.warnings.warn(format!(
                "{ctx}.{field} samples TEXCOORD_{tex_coord}; only TEXCOORD_0 is imported into mesh UVs"
            ));
        }
        if let Some(extensions) = reference.get("extensions").and_then(Value::as_object) {
            if extensions.contains_key("KHR_texture_transform") {
                self.warnings.warn(format!(
                    "{ctx}.{field} has a KHR_texture_transform, which is not applied"
                ));
            }
        }
        let textures = array_field(self.root, "textures", "glTF")?;
        check_count("textures", textures.len(), self.limits.max_images)?;
        let texture = textures.get(texture_index).ok_or_else(|| {
            invalid(format!(
                "{ctx}.{field} references missing texture {texture_index}"
            ))
        })?;
        let texture = as_object(texture, &format!("textures[{texture_index}]"))?;
        let Some(source) = opt_usize_field(texture, "source", "texture")? else {
            self.warnings.warn(format!(
                "{ctx}.{field} texture has no embedded image source and was skipped"
            ));
            return Ok(None);
        };
        Ok(self
            .image(source)?
            .map(|data| ImportedTexture { data, tex_coord }))
    }

    fn parse_materials(&mut self) -> Result<Vec<ImportedMaterial>, ImportError> {
        let defs = array_field(self.root, "materials", "glTF")?;
        check_count("materials", defs.len(), self.limits.max_materials)?;
        let mut materials = Vec::with_capacity(defs.len());
        for (index, def) in defs.iter().enumerate() {
            let ctx = format!("materials[{index}]");
            let def = as_object(def, &ctx)?;
            let name = clean_name(
                string_field(def, "name"),
                &format!("Material {}", index + 1),
                self.limits,
                &mut self.warnings,
            );
            let pbr = match def.get("pbrMetallicRoughness") {
                Some(value) => Some(as_object(value, &format!("{ctx}.pbrMetallicRoughness"))?),
                None => None,
            };
            let empty = JsonObject::new();
            let pbr = pbr.unwrap_or(&empty);
            let mut base_color =
                f32_array::<4>(pbr, "baseColorFactor", &ctx)?.unwrap_or([1.0, 1.0, 1.0, 1.0]);
            for channel in &mut base_color {
                *channel = clamp_unit(*channel, "base color", &mut self.warnings);
            }
            let metallic = clamp_unit(
                opt_f32_field(pbr, "metallicFactor", &ctx)?.unwrap_or(1.0),
                "metallic",
                &mut self.warnings,
            );
            let roughness = clamp_unit(
                opt_f32_field(pbr, "roughnessFactor", &ctx)?.unwrap_or(1.0),
                "roughness",
                &mut self.warnings,
            );
            let mut emissive =
                f32_array::<3>(def, "emissiveFactor", &ctx)?.unwrap_or([0.0, 0.0, 0.0]);
            for channel in &mut emissive {
                *channel = clamp_unit(*channel, "emissive", &mut self.warnings);
            }
            let mut emissive_strength = 1.0f32;
            let mut unlit = false;
            if let Some(extensions) = def.get("extensions").and_then(Value::as_object) {
                if let Some(ext) = extensions
                    .get("KHR_materials_emissive_strength")
                    .and_then(Value::as_object)
                {
                    emissive_strength =
                        opt_f32_field(ext, "emissiveStrength", &ctx)?.unwrap_or(1.0);
                    if !(0.0..=100.0).contains(&emissive_strength) {
                        self.warnings.warn(format!(
                            "material {name:?} emissive strength {emissive_strength} was clamped to 0..=100"
                        ));
                        emissive_strength = emissive_strength.clamp(0.0, 100.0);
                    }
                }
                unlit = extensions.contains_key("KHR_materials_unlit");
                for key in extensions.keys() {
                    if key != "KHR_materials_emissive_strength" && key != "KHR_materials_unlit" {
                        self.warnings.warn(format!(
                            "material {name:?} uses {key}, which is not imported"
                        ));
                    }
                }
            }
            if unlit {
                self.warnings.warn(format!(
                    "material {name:?} is unlit (KHR_materials_unlit); it imports as a normal PBR material"
                ));
            }
            let alpha_mode = match string_field(def, "alphaMode") {
                None | Some("OPAQUE") => ImportedAlphaMode::Opaque,
                Some("BLEND") => ImportedAlphaMode::Blend,
                Some("MASK") => {
                    let cutoff = opt_f32_field(def, "alphaCutoff", &ctx)?.unwrap_or(0.5);
                    ImportedAlphaMode::Mask {
                        cutoff: clamp_unit(cutoff, "alpha cutoff", &mut self.warnings),
                    }
                }
                Some(other) => {
                    return Err(invalid(format!("{ctx} has unknown alphaMode {other:?}")));
                }
            };
            // Texture slots. Clone the reference objects first so
            // the &mut self decode calls do not fight borrows of
            // the JSON tree (the tree itself is borrowed, so the
            // clones are of small reference maps only).
            let base_color_texture = self.texture_ref(pbr, "baseColorTexture", &ctx)?;
            let metallic_roughness_texture =
                self.texture_ref(pbr, "metallicRoughnessTexture", &ctx)?;
            let normal_texture = self.texture_ref(def, "normalTexture", &ctx)?;
            let emissive_texture = self.texture_ref(def, "emissiveTexture", &ctx)?;
            let occlusion_texture = self.texture_ref(def, "occlusionTexture", &ctx)?;
            if metallic_roughness_texture.is_some()
                || normal_texture.is_some()
                || emissive_texture.is_some()
                || occlusion_texture.is_some()
            {
                self.warnings.warn(format!(
                    "material {name:?} has metallic-roughness/normal/emissive/occlusion textures; AinForge materials carry only the base color texture for now"
                ));
            }
            if matches!(alpha_mode, ImportedAlphaMode::Mask { .. }) {
                self.warnings.warn(format!(
                    "material {name:?} uses alpha MASK cutout; AinForge has no cutout mode yet, so it will render by its alpha value"
                ));
            }
            materials.push(ImportedMaterial {
                name,
                base_color,
                metallic,
                roughness,
                emissive,
                emissive_strength,
                alpha_mode,
                double_sided: bool_field(def, "doubleSided"),
                base_color_texture,
                metallic_roughness_texture,
                normal_texture,
                emissive_texture,
                occlusion_texture,
            });
        }
        Ok(materials)
    }

    fn parse_meshes(&mut self, material_count: usize) -> Result<Vec<ImportedMesh>, ImportError> {
        let defs = array_field(self.root, "meshes", "glTF")?;
        check_count("meshes", defs.len(), self.limits.max_meshes)?;
        let mut meshes = Vec::with_capacity(defs.len());
        for (index, def) in defs.iter().enumerate() {
            let ctx = format!("meshes[{index}]");
            let def = as_object(def, &ctx)?;
            let name = clean_name(
                string_field(def, "name"),
                &format!("Mesh {}", index + 1),
                self.limits,
                &mut self.warnings,
            );
            let primitives = array_field(def, "primitives", &ctx)?;
            if primitives.is_empty() {
                return Err(invalid(format!("{ctx} has no primitives")));
            }
            let mut mesh = ImportedMesh {
                name: name.clone(),
                ..ImportedMesh::default()
            };
            let mut has_normal: Vec<bool> = Vec::new();
            let mut any_color = false;
            let mut any_skin = false;
            let mut morph_names: Vec<String> = Vec::new();
            if let Some(names) = def
                .get("extras")
                .and_then(Value::as_object)
                .and_then(|extras| extras.get("targetNames"))
                .and_then(Value::as_array)
            {
                for (target, value) in names.iter().enumerate() {
                    morph_names.push(clean_name(
                        value.as_str(),
                        &format!("Morph {}", target + 1),
                        self.limits,
                        &mut self.warnings,
                    ));
                }
            }
            for (primitive_index, primitive) in primitives.iter().enumerate() {
                self.total_primitives += 1;
                check_count(
                    "primitives",
                    self.total_primitives,
                    self.limits.max_primitives,
                )?;
                let pctx = format!("{ctx}.primitives[{primitive_index}]");
                let primitive = as_object(primitive, &pctx)?;
                if let Some(extensions) = primitive.get("extensions").and_then(Value::as_object) {
                    if extensions.contains_key("KHR_draco_mesh_compression")
                        || extensions.contains_key("EXT_meshopt_compression")
                    {
                        self.warnings.warn(format!(
                            "mesh {name:?} primitive {primitive_index} uses compressed geometry and was skipped"
                        ));
                        continue;
                    }
                }
                let mode = opt_usize_field(primitive, "mode", &pctx)?.unwrap_or(4);
                if ![4, 5, 6].contains(&mode) {
                    self.warnings.warn(format!(
                        "mesh {name:?} primitive {primitive_index} is points/lines (mode {mode}) and was skipped"
                    ));
                    continue;
                }
                let attributes = match primitive.get("attributes") {
                    Some(value) => as_object(value, &format!("{pctx}.attributes"))?,
                    None => {
                        self.warnings.warn(format!(
                            "mesh {name:?} primitive {primitive_index} has no attributes and was skipped"
                        ));
                        continue;
                    }
                };
                for key in attributes.keys() {
                    if ![
                        "POSITION",
                        "NORMAL",
                        "TEXCOORD_0",
                        "COLOR_0",
                        "JOINTS_0",
                        "WEIGHTS_0",
                    ]
                    .contains(&key.as_str())
                    {
                        self.warnings
                            .warn(format!("mesh {name:?} attribute {key} is not imported"));
                    }
                }
                let Some(position_accessor) = opt_usize_field(attributes, "POSITION", &pctx)?
                else {
                    self.warnings.warn(format!(
                        "mesh {name:?} primitive {primitive_index} has no POSITION and was skipped"
                    ));
                    continue;
                };
                let position_meta = self.accessor(position_accessor, &pctx)?;
                if position_meta.sparse {
                    self.warnings.warn(format!(
                        "mesh {name:?} primitive {primitive_index} has a sparse POSITION accessor and was skipped (sparse accessors are not decoded)"
                    ));
                    continue;
                }
                let vertex_count = position_meta.count;
                self.total_vertices = self
                    .total_vertices
                    .checked_add(vertex_count)
                    .ok_or_else(|| invalid("vertex count overflow"))?;
                check_count("vertices", self.total_vertices, self.limits.max_vertices)?;
                let vertex_offset = u32::try_from(mesh.positions.len())
                    .map_err(|_| invalid("mesh vertex offset exceeds u32"))?;

                // Optional attributes: sparse or malformed-count
                // ones skip with a warning instead of failing
                // the whole model.
                let optional_f32 = |parser: &mut Self,
                                    field: &str,
                                    components: usize|
                 -> Result<Option<Vec<f32>>, ImportError> {
                    let Some(accessor_index) = opt_usize_field(attributes, field, &pctx)? else {
                        return Ok(None);
                    };
                    let meta = parser.accessor(accessor_index, &pctx)?;
                    if meta.sparse {
                        parser.warnings.warn(format!(
                            "mesh {name:?} {field} uses a sparse accessor and was skipped (sparse accessors are not decoded)"
                        ));
                        return Ok(None);
                    }
                    if meta.count != vertex_count {
                        parser.warnings.warn(format!(
                            "mesh {name:?} {field} has {} entries for {vertex_count} vertices and was skipped",
                            meta.count
                        ));
                        return Ok(None);
                    }
                    // COLOR_0 may be VEC3 or VEC4.
                    let actual = if field == "COLOR_0" {
                        meta.components
                    } else {
                        components
                    };
                    let valid = if field == "COLOR_0" {
                        [3, 4].contains(&actual)
                    } else {
                        meta.components == components
                    };
                    if !valid {
                        parser.warnings.warn(format!(
                            "mesh {name:?} {field} has {} components and was skipped",
                            meta.components
                        ));
                        return Ok(None);
                    }
                    Ok(Some(parser.read_f32s(
                        accessor_index,
                        actual,
                        &format!("{pctx}.{field}"),
                    )?))
                };

                let positions_raw =
                    self.read_f32s(position_accessor, 3, &format!("{pctx}.POSITION"))?;
                let normals_raw = optional_f32(self, "NORMAL", 3)?;
                let uvs_raw = optional_f32(self, "TEXCOORD_0", 2)?;
                let colors_raw = optional_f32(self, "COLOR_0", 4)?;
                let weights_raw = optional_f32(self, "WEIGHTS_0", 4)?;
                let joints_raw = match opt_usize_field(attributes, "JOINTS_0", &pctx)? {
                    None => None,
                    Some(accessor_index) => {
                        let meta = self.accessor(accessor_index, &pctx)?;
                        if meta.sparse {
                            self.warnings.warn(format!(
                                "mesh {name:?} JOINTS_0 uses a sparse accessor and was skipped (sparse accessors are not decoded)"
                            ));
                            None
                        } else if meta.count != vertex_count || meta.components != 4 {
                            self.warnings.warn(format!(
                                "mesh {name:?} JOINTS_0 has {} entries x {} components for {vertex_count} vertices and was skipped",
                                meta.count, meta.components
                            ));
                            None
                        } else {
                            Some(self.read_u32s(accessor_index, 4, &format!("{pctx}.JOINTS_0"))?)
                        }
                    }
                };

                // Indices, or a generated sequence.
                let mut indices: Vec<u32> = match opt_usize_field(primitive, "indices", &pctx)? {
                    Some(accessor_index) => {
                        let meta = self.accessor(accessor_index, &pctx)?;
                        if meta.sparse {
                            self.warnings.warn(format!(
                                "mesh {name:?} primitive {primitive_index} has a sparse index accessor and was skipped (sparse accessors are not decoded)"
                            ));
                            // Roll back the vertex budget: this
                            // primitive contributes nothing.
                            self.total_vertices -= vertex_count;
                            continue;
                        }
                        self.read_u32s(accessor_index, 1, &format!("{pctx}.indices"))?
                    }
                    None => (0..vertex_count as u64)
                        .map(|i| u32::try_from(i).map_err(|_| invalid("vertex index exceeds u32")))
                        .collect::<Result<Vec<u32>, ImportError>>()?,
                };
                for &index in &indices {
                    if index as usize >= vertex_count {
                        return Err(invalid(format!(
                            "{pctx} index {index} is out of range for {vertex_count} vertices"
                        )));
                    }
                }
                // Strip/fan to triangles. Strip winding alternates
                // so every triangle keeps the authored facing.
                let triangles: Vec<[u32; 3]> = match mode {
                    4 => {
                        if !indices.len().is_multiple_of(3) {
                            self.warnings.warn(format!(
                                "mesh {name:?} primitive {primitive_index} index count {} is not a multiple of 3; the tail was dropped",
                                indices.len()
                            ));
                            indices.truncate(indices.len() / 3 * 3);
                        }
                        indices
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .map(|t| [t[0], t[1], t[2]])
                            .collect()
                    }
                    5 => indices
                        .windows(3)
                        .enumerate()
                        .map(|(i, w)| {
                            if i % 2 == 0 {
                                [w[0], w[1], w[2]]
                            } else {
                                [w[1], w[0], w[2]]
                            }
                        })
                        .collect(),
                    _ => indices
                        .windows(3)
                        .skip(1)
                        .map(|w| [indices[0], w[1], w[2]])
                        .collect(),
                };
                let index_count = triangles
                    .len()
                    .checked_mul(3)
                    .ok_or_else(|| invalid("index count overflow"))?;
                self.total_indices = self
                    .total_indices
                    .checked_add(index_count)
                    .ok_or_else(|| invalid("index count overflow"))?;
                check_count("indices", self.total_indices, self.limits.max_indices)?;

                // Material slot for this primitive.
                let material = match opt_usize_field(primitive, "material", &pctx)? {
                    Some(material) if material < material_count => Some(material),
                    Some(material) => {
                        self.warnings.warn(format!(
                            "mesh {name:?} primitive {primitive_index} references missing material {material}; the default material applies"
                        ));
                        None
                    }
                    None => None,
                };
                let slot = match mesh.material_slots.iter().position(|&s| s == material) {
                    Some(slot) => slot,
                    None => {
                        mesh.material_slots.push(material);
                        mesh.material_slots.len() - 1
                    }
                };
                let slot = u16::try_from(slot)
                    .map_err(|_| invalid("mesh has more than 65535 material slots"))?;

                // Morph targets for this primitive.
                let target_defs = array_field(primitive, "targets", &pctx)?;
                check_count(
                    "morph targets per mesh",
                    target_defs.len(),
                    self.limits.max_morph_targets_per_mesh,
                )?;
                let mut target_positions: Vec<Vec<Vec3>> = Vec::with_capacity(target_defs.len());
                let mut target_normals: Vec<Option<Vec<Vec3>>> =
                    Vec::with_capacity(target_defs.len());
                for (target_index, target) in target_defs.iter().enumerate() {
                    let tctx = format!("{pctx}.targets[{target_index}]");
                    let target = as_object(target, &tctx)?;
                    for key in target.keys() {
                        if key != "POSITION" && key != "NORMAL" {
                            self.warnings.warn(format!(
                                "mesh {name:?} morph target attribute {key} is not imported"
                            ));
                        }
                    }
                    let deltas = match opt_usize_field(target, "POSITION", &tctx)? {
                        Some(accessor_index) => {
                            let meta = self.accessor(accessor_index, &tctx)?;
                            if meta.sparse || meta.count != vertex_count {
                                self.warnings.warn(format!(
                                    "mesh {name:?} morph target {target_index} POSITION was skipped (sparse or wrong count)"
                                ));
                                vec![Vec3::ZERO; vertex_count]
                            } else {
                                self.read_f32s(accessor_index, 3, &tctx)?
                                    .as_chunks::<3>()
                                    .0
                                    .iter()
                                    .map(|v| yup_to_zup(Vec3::from_array(*v)))
                                    .collect()
                            }
                        }
                        None => vec![Vec3::ZERO; vertex_count],
                    };
                    target_positions.push(deltas);
                    let normal_deltas = match opt_usize_field(target, "NORMAL", &tctx)? {
                        Some(accessor_index) => {
                            let meta = self.accessor(accessor_index, &tctx)?;
                            if meta.sparse || meta.count != vertex_count {
                                self.warnings.warn(format!(
                                    "mesh {name:?} morph target {target_index} NORMAL was skipped (sparse or wrong count)"
                                ));
                                None
                            } else {
                                Some(
                                    self.read_f32s(accessor_index, 3, &tctx)?
                                        .as_chunks::<3>()
                                        .0
                                        .iter()
                                        .map(|v| yup_to_zup(Vec3::from_array(*v)))
                                        .collect(),
                                )
                            }
                        }
                        None => None,
                    };
                    target_normals.push(normal_deltas);
                }
                // Grow the merged target list to this primitive's
                // count, padding earlier vertices with zero deltas.
                while mesh.morph_targets.len() < target_defs.len() {
                    let target_index = mesh.morph_targets.len();
                    mesh.morph_targets.push(ImportedMorphTarget {
                        name: morph_names
                            .get(target_index)
                            .cloned()
                            .unwrap_or_else(|| format!("Morph {}", target_index + 1)),
                        position_deltas: vec![Vec3::ZERO; mesh.positions.len()],
                        normal_deltas: Vec::new(),
                    });
                }

                // Append per-vertex data.
                for v in positions_raw.as_chunks::<3>().0 {
                    mesh.positions.push(yup_to_zup(Vec3::from_array(*v)));
                }
                match &normals_raw {
                    Some(raw) => {
                        for v in raw.as_chunks::<3>().0 {
                            let normal = yup_to_zup(Vec3::from_array(*v));
                            mesh.normals.push(normal.normalize_or_zero());
                            has_normal.push(normal != Vec3::ZERO);
                        }
                    }
                    None => {
                        mesh.normals.resize(mesh.positions.len(), Vec3::ZERO);
                        has_normal.resize(mesh.positions.len(), false);
                    }
                }
                match &uvs_raw {
                    Some(raw) => {
                        for uv in raw.as_chunks::<2>().0 {
                            mesh.uvs.push(*uv);
                        }
                    }
                    None => mesh.uvs.resize(mesh.positions.len(), [0.0, 0.0]),
                }
                if colors_raw.is_some() && !any_color {
                    any_color = true;
                    mesh.colors
                        .resize(vertex_offset as usize, [1.0, 1.0, 1.0, 1.0]);
                }
                if any_color {
                    match &colors_raw {
                        Some(raw) => {
                            let components = raw.len() / vertex_count.max(1);
                            for vertex in 0..vertex_count {
                                let at = vertex * components;
                                let alpha = if components == 4 { raw[at + 3] } else { 1.0 };
                                mesh.colors.push([
                                    clamp_unit(raw[at], "vertex color", &mut self.warnings),
                                    clamp_unit(raw[at + 1], "vertex color", &mut self.warnings),
                                    clamp_unit(raw[at + 2], "vertex color", &mut self.warnings),
                                    clamp_unit(alpha, "vertex color", &mut self.warnings),
                                ]);
                            }
                        }
                        None => mesh
                            .colors
                            .resize(mesh.positions.len(), [1.0, 1.0, 1.0, 1.0]),
                    }
                }
                if (joints_raw.is_some() || weights_raw.is_some()) && !any_skin {
                    any_skin = true;
                    mesh.joints.resize(vertex_offset as usize, [0, 0, 0, 0]);
                    mesh.weights
                        .resize(vertex_offset as usize, [1.0, 0.0, 0.0, 0.0]);
                }
                if any_skin {
                    match &joints_raw {
                        Some(raw) => {
                            for joint in raw.as_chunks::<4>().0 {
                                let mut entry = [0u16; 4];
                                for (slot, &value) in entry.iter_mut().zip(joint) {
                                    *slot = u16::try_from(value).map_err(|_| {
                                        invalid(format!(
                                            "{pctx}.JOINTS_0 value {value} exceeds u16"
                                        ))
                                    })?;
                                }
                                mesh.joints.push(entry);
                            }
                        }
                        None => mesh.joints.resize(mesh.positions.len(), [0, 0, 0, 0]),
                    }
                    match &weights_raw {
                        Some(raw) => {
                            for weight in raw.as_chunks::<4>().0 {
                                mesh.weights.push(normalize_weights(
                                    *weight,
                                    &name,
                                    &mut self.warnings,
                                ));
                            }
                        }
                        None => mesh
                            .weights
                            .resize(mesh.positions.len(), [1.0, 0.0, 0.0, 0.0]),
                    }
                }
                for (target_index, target) in mesh.morph_targets.iter_mut().enumerate() {
                    match target_positions.get(target_index) {
                        Some(deltas) => target.position_deltas.extend_from_slice(deltas),
                        None => target
                            .position_deltas
                            .resize(mesh.positions.len(), Vec3::ZERO),
                    }
                    match target_normals.get(target_index) {
                        Some(Some(deltas)) => {
                            if target.normal_deltas.is_empty() {
                                target
                                    .normal_deltas
                                    .resize(vertex_offset as usize, Vec3::ZERO);
                            }
                            target.normal_deltas.extend_from_slice(deltas);
                        }
                        _ => {
                            if !target.normal_deltas.is_empty() {
                                target
                                    .normal_deltas
                                    .resize(mesh.positions.len(), Vec3::ZERO);
                            }
                        }
                    }
                }
                for triangle in triangles {
                    mesh.indices
                        .extend(triangle.iter().map(|&i| i + vertex_offset));
                    mesh.triangle_materials.push(slot);
                }
            }

            if mesh.positions.is_empty() {
                self.warnings.warn(format!(
                    "mesh {name:?} imported with no geometry (all primitives skipped)"
                ));
            }
            if mesh.material_slots.len() > MAX_MATERIAL_SLOTS {
                self.warnings.warn(format!(
                    "mesh {name:?} uses {} materials, over the {MAX_MATERIAL_SLOTS} slot cap; integration must split it",
                    mesh.material_slots.len()
                ));
            }
            if mesh.material_slots.is_empty() {
                mesh.material_slots.push(None);
            }
            // Morph budget: targets x vertices across the import.
            let morph_vertices = mesh
                .morph_targets
                .len()
                .checked_mul(mesh.positions.len())
                .ok_or_else(|| invalid("morph vertex count overflow"))?;
            self.total_morph_vertices = self
                .total_morph_vertices
                .checked_add(morph_vertices)
                .ok_or_else(|| invalid("morph vertex count overflow"))?;
            check_count(
                "morph delta entries",
                self.total_morph_vertices,
                self.limits.max_morph_vertices,
            )?;
            // Default morph weights.
            if !mesh.morph_targets.is_empty() {
                let weights = match def.get("weights") {
                    Some(value) => {
                        let items = value
                            .as_array()
                            .ok_or_else(|| invalid(format!("{ctx}.weights is not an array")))?;
                        let mut weights = Vec::with_capacity(items.len());
                        for item in items {
                            weights.push(f32_value(item, &format!("{ctx}.weights"))?);
                        }
                        weights
                    }
                    None => Vec::new(),
                };
                mesh.morph_weights =
                    fit_morph_weights(weights, mesh.morph_targets.len(), &name, &mut self.warnings);
            }
            compute_missing_normals(&mut mesh, &has_normal, &mut self.warnings);
            meshes.push(mesh);
        }
        Ok(meshes)
    }
}

fn normalize_weights(weight: [f32; 4], mesh_name: &str, warnings: &mut Warnings) -> [f32; 4] {
    let mut weight = weight;
    for value in &mut weight {
        if *value < 0.0 {
            warnings.warn(format!(
                "mesh {mesh_name:?} has negative skin weights, clamped to 0"
            ));
            *value = 0.0;
        }
    }
    let sum: f32 = weight.iter().sum();
    if sum > 0.0 && (sum - 1.0).abs() > 1e-4 {
        for value in &mut weight {
            *value /= sum;
        }
    }
    weight
}

fn fit_morph_weights(
    mut weights: Vec<f32>,
    target_count: usize,
    owner: &str,
    warnings: &mut Warnings,
) -> Vec<f32> {
    if weights.len() != target_count {
        if !weights.is_empty() {
            warnings.warn(format!(
                "{owner:?} has {} morph weights for {target_count} targets; padded/truncated",
                weights.len()
            ));
        }
        weights.resize(target_count, 0.0);
    }
    if weights.iter().any(|w| !(0.0..=1.0).contains(w)) {
        warnings.warn(format!(
            "{owner:?} morph weights outside 0..=1 were kept as authored; AinForge shape keys clamp to that range"
        ));
    }
    weights
}

/// Fill normals the file omitted (or gave as zero) from face
/// area, smooth across shared vertices.
fn compute_missing_normals(mesh: &mut ImportedMesh, has_normal: &[bool], warnings: &mut Warnings) {
    if has_normal.iter().all(|&has| has) {
        return;
    }
    let mut accumulated = vec![Vec3::ZERO; mesh.positions.len()];
    for triangle in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = *triangle;
        let (pa, pb, pc) = (
            mesh.positions[a as usize],
            mesh.positions[b as usize],
            mesh.positions[c as usize],
        );
        let face = (pb - pa).cross(pc - pa);
        for index in triangle {
            accumulated[*index as usize] += face;
        }
    }
    let mut still_zero = 0usize;
    for (index, normal) in mesh.normals.iter_mut().enumerate() {
        if !has_normal.get(index).copied().unwrap_or(false) {
            *normal = accumulated[index].normalize_or_zero();
            if *normal == Vec3::ZERO {
                still_zero += 1;
            }
        }
    }
    if still_zero > 0 {
        warnings.warn(format!(
            "mesh {:?} has {still_zero} vertices with no usable normal (degenerate faces)",
            mesh.name
        ));
    }
}

impl GlbParser<'_> {
    fn parse_skins(&mut self, node_count: usize) -> Result<Vec<ImportedSkin>, ImportError> {
        let defs = array_field(self.root, "skins", "glTF")?;
        check_count("skins", defs.len(), self.limits.max_skins)?;
        let mut skins = Vec::with_capacity(defs.len());
        for (index, def) in defs.iter().enumerate() {
            let ctx = format!("skins[{index}]");
            let def = as_object(def, &ctx)?;
            let name = clean_name(
                string_field(def, "name"),
                &format!("Skin {}", index + 1),
                self.limits,
                &mut self.warnings,
            );
            let joint_defs = array_field(def, "joints", &ctx)?;
            if joint_defs.is_empty() {
                return Err(invalid(format!("{ctx} has no joints")));
            }
            check_count(
                "joints per skin",
                joint_defs.len(),
                self.limits.max_joints_per_skin,
            )?;
            let mut joints = Vec::with_capacity(joint_defs.len());
            for joint in joint_defs {
                let joint = usize_value(joint, &format!("{ctx}.joints"))?;
                if joint >= node_count {
                    return Err(invalid(format!(
                        "{ctx} joint {joint} is out of range for {node_count} nodes"
                    )));
                }
                joints.push(joint);
            }
            let skeleton_root = opt_usize_field(def, "skeleton", &ctx)?;
            if let Some(root) = skeleton_root {
                if root >= node_count {
                    return Err(invalid(format!("{ctx}.skeleton {root} is out of range")));
                }
            }
            let inverse_bind_matrices = match opt_usize_field(def, "inverseBindMatrices", &ctx)? {
                Some(accessor_index) => {
                    let meta = self.accessor(accessor_index, &ctx)?;
                    if meta.sparse {
                        self.warnings.warn(format!(
                                "skin {name:?} inverse bind matrices use a sparse accessor; identity matrices apply"
                            ));
                        vec![Mat4::IDENTITY; joints.len()]
                    } else {
                        if meta.count != joints.len() {
                            return Err(invalid(format!(
                                "{ctx} has {} inverse bind matrices for {} joints",
                                meta.count,
                                joints.len()
                            )));
                        }
                        let raw = self.read_f32s(
                            accessor_index,
                            16,
                            &format!("{ctx}.inverseBindMatrices"),
                        )?;
                        raw.as_chunks::<16>()
                            .0
                            .iter()
                            .map(|matrix| yup_matrix_to_zup(Mat4::from_cols_array(matrix)))
                            .collect()
                    }
                }
                None => vec![Mat4::IDENTITY; joints.len()],
            };
            skins.push(ImportedSkin {
                name,
                joints,
                skeleton_root,
                inverse_bind_matrices,
            });
        }
        Ok(skins)
    }

    fn parse_nodes(
        &mut self,
        mesh_count: usize,
        skin_count: usize,
    ) -> Result<Vec<ImportedNode>, ImportError> {
        let defs = array_field(self.root, "nodes", "glTF")?;
        check_count("nodes", defs.len(), self.limits.max_nodes)?;
        let mut nodes = Vec::with_capacity(defs.len());
        for (index, def) in defs.iter().enumerate() {
            let ctx = format!("nodes[{index}]");
            let def = as_object(def, &ctx)?;
            let name = clean_name(
                string_field(def, "name"),
                &format!("Node {}", index + 1),
                self.limits,
                &mut self.warnings,
            );
            // Transform: matrix wins over TRS when both appear
            // (glTF forbids both; warn and take the matrix).
            let (transform, local_matrix) = if let Some(matrix) =
                f32_array::<16>(def, "matrix", &ctx)?
            {
                if def.contains_key("translation")
                    || def.contains_key("rotation")
                    || def.contains_key("scale")
                {
                    self.warnings.warn(format!(
                        "node {name:?} has both a matrix and TRS; the matrix applies"
                    ));
                }
                let local = yup_matrix_to_zup(Mat4::from_cols_array(&matrix));
                if !local.is_finite() {
                    return Err(invalid(format!("{ctx} matrix is not finite")));
                }
                if matrix_has_shear(local) {
                    self.warnings.warn(format!(
                        "node {name:?} matrix has shear; its Euler transform drops the shear (local_matrix keeps it)"
                    ));
                }
                (Transform::from_matrix(local), local)
            } else {
                let translation = f32_array::<3>(def, "translation", &ctx)?
                    .map(Vec3::from_array)
                    .unwrap_or(Vec3::ZERO);
                let rotation = match f32_array::<4>(def, "rotation", &ctx)? {
                    Some([x, y, z, w]) => {
                        let quat = Quat::from_xyzw(x, y, z, w);
                        if quat.length_squared() < 1e-12 {
                            return Err(invalid(format!("{ctx} rotation quaternion is zero")));
                        }
                        yup_quat_to_zup(quat.normalize())
                    }
                    None => Quat::IDENTITY,
                };
                let scale = f32_array::<3>(def, "scale", &ctx)?
                    .map(Vec3::from_array)
                    .unwrap_or(Vec3::ONE);
                let transform = Transform {
                    location: yup_to_zup(translation),
                    rotation_deg: {
                        let (x, y, z) = rotation.to_euler(glam::EulerRot::XYZ);
                        Vec3::new(x, y, z) * (180.0 / std::f32::consts::PI)
                    },
                    scale: yup_scale_to_zup(scale),
                };
                let local = Mat4::from_scale_rotation_translation(
                    transform.scale,
                    rotation,
                    transform.location,
                );
                (transform, local)
            };
            if transform.scale.x <= 0.0 || transform.scale.y <= 0.0 || transform.scale.z <= 0.0 {
                self.warnings.warn(format!(
                    "node {name:?} has non-positive scale {:?}; AinForge objects cannot store that, so integration must bake or mirror it",
                    transform.scale
                ));
            }
            let mesh = match opt_usize_field(def, "mesh", &ctx)? {
                Some(mesh) if mesh < mesh_count => Some(mesh),
                Some(mesh) => {
                    return Err(invalid(format!("{ctx} references missing mesh {mesh}")));
                }
                None => None,
            };
            let skin = match opt_usize_field(def, "skin", &ctx)? {
                Some(skin) if skin < skin_count => Some(skin),
                Some(skin) => {
                    return Err(invalid(format!("{ctx} references missing skin {skin}")));
                }
                None => None,
            };
            if def.contains_key("camera") {
                self.warnings.warn(format!(
                    "node {name:?} is a camera; the node imports as an empty (cameras are not imported yet)"
                ));
            }
            if def
                .get("extensions")
                .and_then(Value::as_object)
                .is_some_and(|ext| ext.contains_key("KHR_lights_punctual"))
            {
                self.warnings.warn(format!(
                    "node {name:?} is a light; the node imports as an empty (lights are not imported yet)"
                ));
            }
            let children = array_field(def, "children", &ctx)?
                .iter()
                .map(|child| usize_value(child, &format!("{ctx}.children")))
                .collect::<Result<Vec<usize>, ImportError>>()?;
            let morph_weights = match def.get("weights") {
                Some(value) => {
                    let items = value
                        .as_array()
                        .ok_or_else(|| invalid(format!("{ctx}.weights is not an array")))?;
                    let mut weights = Vec::with_capacity(items.len());
                    for item in items {
                        weights.push(f32_value(item, &format!("{ctx}.weights"))?);
                    }
                    weights
                }
                None => Vec::new(),
            };
            nodes.push(ImportedNode {
                name,
                parent: None,
                children,
                transform,
                local_matrix,
                mesh,
                skin,
                morph_weights,
            });
        }
        Ok(nodes)
    }

    fn parse_animations(
        &mut self,
        nodes: &[ImportedNode],
        meshes: &[ImportedMesh],
    ) -> Result<Vec<ImportedAnimation>, ImportError> {
        let defs = array_field(self.root, "animations", "glTF")?;
        check_count("animations", defs.len(), self.limits.max_animations)?;
        let mut animations = Vec::with_capacity(defs.len());
        for (index, def) in defs.iter().enumerate() {
            let ctx = format!("animations[{index}]");
            let def = as_object(def, &ctx)?;
            let name = clean_name(
                string_field(def, "name"),
                &format!("Animation {}", index + 1),
                self.limits,
                &mut self.warnings,
            );
            let samplers = array_field(def, "samplers", &ctx)?;
            check_count(
                "animation samplers",
                samplers.len(),
                self.limits.max_animation_channels,
            )?;
            let channel_defs = array_field(def, "channels", &ctx)?;
            self.total_channels += channel_defs.len();
            check_count(
                "animation channels",
                self.total_channels,
                self.limits.max_animation_channels,
            )?;
            let mut channels = Vec::with_capacity(channel_defs.len());
            let mut duration = 0.0f32;
            for (channel_index, channel) in channel_defs.iter().enumerate() {
                let cctx = format!("{ctx}.channels[{channel_index}]");
                let channel = as_object(channel, &cctx)?;
                let sampler_index = req_usize_field(channel, "sampler", &cctx)?;
                let sampler = samplers.get(sampler_index).ok_or_else(|| {
                    invalid(format!("{cctx} references missing sampler {sampler_index}"))
                })?;
                let sampler = as_object(sampler, &format!("{ctx}.samplers[{sampler_index}]"))?;
                let target = channel
                    .get("target")
                    .ok_or_else(|| invalid(format!("{cctx} is missing its target")))?;
                let target = as_object(target, &format!("{cctx}.target"))?;
                let Some(node) = opt_usize_field(target, "node", &cctx)? else {
                    self.warnings.warn(format!(
                        "animation {name:?} channel {channel_index} has no target node and was skipped"
                    ));
                    continue;
                };
                if node >= nodes.len() {
                    return Err(invalid(format!("{cctx} targets missing node {node}")));
                }
                let path = match string_field(target, "path") {
                    Some("translation") => ImportedPath::Translation,
                    Some("rotation") => ImportedPath::Rotation,
                    Some("scale") => ImportedPath::Scale,
                    Some("weights") => ImportedPath::MorphWeights,
                    other => {
                        self.warnings.warn(format!(
                            "animation {name:?} channel {channel_index} path {other:?} is not imported"
                        ));
                        continue;
                    }
                };
                let interpolation = match string_field(sampler, "interpolation") {
                    None | Some("LINEAR") => ImportedInterpolation::Linear,
                    Some("STEP") => ImportedInterpolation::Step,
                    Some("CUBICSPLINE") => {
                        self.warnings.warn(format!(
                            "animation {name:?} uses CUBICSPLINE; tangents are kept in the values for integration to sample"
                        ));
                        ImportedInterpolation::CubicSpline
                    }
                    Some(other) => {
                        return Err(invalid(format!(
                            "{ctx} sampler has unknown interpolation {other:?}"
                        )));
                    }
                };
                let input = req_usize_field(sampler, "input", &cctx)?;
                let output = req_usize_field(sampler, "output", &cctx)?;
                for (accessor_index, what) in [(input, "input"), (output, "output")] {
                    if self.accessor(accessor_index, &cctx)?.sparse {
                        return Err(unsupported(format!(
                            "animation {name:?} {what} uses a sparse accessor, which is not decoded"
                        )));
                    }
                }
                let times = self.read_f32s(input, 1, &format!("{cctx}.input"))?;
                if times.is_empty() {
                    self.warnings.warn(format!(
                        "animation {name:?} channel {channel_index} has no keys and was skipped"
                    ));
                    continue;
                }
                check_count(
                    "keys per animation channel",
                    times.len(),
                    self.limits.max_animation_keys_per_channel,
                )?;
                self.total_keys += times.len();
                check_count(
                    "animation keys",
                    self.total_keys,
                    self.limits.max_animation_keys_total,
                )?;
                if times.iter().any(|&t| t < 0.0) {
                    self.warnings.warn(format!(
                        "animation {name:?} has negative key times, kept as authored"
                    ));
                }
                if times.windows(2).any(|pair| pair[1] < pair[0]) {
                    self.warnings.warn(format!(
                        "animation {name:?} key times are not in increasing order, kept as authored"
                    ));
                }
                duration = duration.max(times.iter().copied().fold(0.0f32, f32::max));
                let per_key = if interpolation == ImportedInterpolation::CubicSpline {
                    3
                } else {
                    1
                };
                let values = match path {
                    ImportedPath::Translation | ImportedPath::Scale => {
                        let raw = self.read_f32s(output, 3, &format!("{cctx}.output"))?;
                        let expected = times.len() * per_key;
                        if raw.len() / 3 != expected {
                            return Err(invalid(format!(
                                "{cctx} has {} values for {} keys",
                                raw.len() / 3,
                                times.len()
                            )));
                        }
                        let converted: Vec<Vec3> = raw
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .map(|v| {
                                let v = Vec3::from_array(*v);
                                if path == ImportedPath::Translation {
                                    yup_to_zup(v)
                                } else {
                                    yup_scale_to_zup(v)
                                }
                            })
                            .collect();
                        if path == ImportedPath::Translation {
                            ImportedValues::Translation(converted)
                        } else {
                            ImportedValues::Scale(converted)
                        }
                    }
                    ImportedPath::Rotation => {
                        let raw = self.read_f32s(output, 4, &format!("{cctx}.output"))?;
                        if raw.len() / 4 != times.len() * per_key {
                            return Err(invalid(format!(
                                "{cctx} has {} rotation values for {} keys",
                                raw.len() / 4,
                                times.len()
                            )));
                        }
                        let converted: Vec<Quat> = raw
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .enumerate()
                            .map(|(i, v)| {
                                let quat = Quat::from_xyzw(v[0], v[1], v[2], v[3]);
                                // Cubic tangents are derivatives,
                                // not unit quaternions; only the
                                // middle value of each triple is.
                                let is_value = interpolation != ImportedInterpolation::CubicSpline
                                    || i % 3 == 1;
                                if is_value && quat.length_squared() > 1e-12 {
                                    yup_quat_to_zup(quat.normalize())
                                } else {
                                    let c = zup_to_yup_quat();
                                    c.inverse() * quat * c
                                }
                            })
                            .collect();
                        ImportedValues::Rotation(converted)
                    }
                    ImportedPath::MorphWeights => {
                        let raw = self.read_f32s(output, 1, &format!("{cctx}.output"))?;
                        let target_count = nodes[node]
                            .mesh
                            .and_then(|mesh| meshes.get(mesh))
                            .map(|mesh| mesh.morph_targets.len())
                            .filter(|&count| count > 0);
                        let stride = match target_count {
                            Some(count) => count,
                            None => {
                                let denom = times.len() * per_key;
                                if denom == 0 || raw.len() % denom != 0 {
                                    return Err(invalid(format!(
                                        "{cctx} morph weight count {} does not divide by {} keys",
                                        raw.len(),
                                        times.len()
                                    )));
                                }
                                raw.len() / denom
                            }
                        };
                        if raw.len() != times.len() * per_key * stride {
                            return Err(invalid(format!(
                                "{cctx} has {} morph weights, expected {} keys x {stride} targets",
                                raw.len(),
                                times.len()
                            )));
                        }
                        ImportedValues::MorphWeights(
                            raw.chunks(stride).map(<[f32]>::to_vec).collect(),
                        )
                    }
                };
                channels.push(ImportedChannel {
                    node,
                    path,
                    interpolation,
                    times,
                    values,
                });
            }
            animations.push(ImportedAnimation {
                name,
                duration_secs: duration,
                channels,
            });
        }
        Ok(animations)
    }

    fn parse_scene(&mut self) -> Result<ImportedScene, ImportError> {
        let materials = self.parse_materials()?;
        let meshes = self.parse_meshes(materials.len())?;
        let node_defs = array_field(self.root, "nodes", "glTF")?;
        let skins = self.parse_skins(node_defs.len())?;
        let mut nodes = self.parse_nodes(meshes.len(), skins.len())?;

        // Hierarchy: parents from children lists, one parent per
        // node, no cycles, bounded depth.
        for parent in 0..nodes.len() {
            let children = nodes[parent].children.clone();
            let mut seen = HashSet::new();
            let mut kept = Vec::with_capacity(children.len());
            for child in children {
                if child >= nodes.len() {
                    return Err(invalid(format!(
                        "node {parent} lists missing child {child}"
                    )));
                }
                if child == parent {
                    return Err(invalid(format!("node {parent} is its own child")));
                }
                if !seen.insert(child) {
                    self.warnings
                        .warn(format!("node {parent} lists child {child} twice"));
                    continue;
                }
                if let Some(existing) = nodes[child].parent {
                    return Err(invalid(format!(
                        "node {child} has two parents ({existing} and {parent})"
                    )));
                }
                nodes[child].parent = Some(parent);
                kept.push(child);
            }
            nodes[parent].children = kept;
        }
        // Cycle/depth check by walking parents (node count is
        // capped, so the O(n^2) worst case stays small).
        for start in 0..nodes.len() {
            let mut depth = 0usize;
            let mut current = start;
            while let Some(parent) = nodes[current].parent {
                depth += 1;
                if depth > nodes.len() {
                    return Err(invalid("node hierarchy contains a cycle"));
                }
                current = parent;
            }
            if depth > 256 {
                return Err(invalid(format!(
                    "node hierarchy is {depth} levels deep, over the 256 cap"
                )));
            }
        }

        // Roots from the default scene.
        let scenes = array_field(self.root, "scenes", "glTF")?;
        check_count("scenes", scenes.len(), 64)?;
        let (scene_name, roots) = if scenes.is_empty() {
            (
                None,
                (0..nodes.len())
                    .filter(|&i| nodes[i].parent.is_none())
                    .collect::<Vec<usize>>(),
            )
        } else {
            let scene_index = opt_usize_field(self.root, "scene", "glTF")?.unwrap_or(0);
            let scene = scenes
                .get(scene_index)
                .ok_or_else(|| invalid(format!("default scene {scene_index} does not exist")))?;
            let scene = as_object(scene, &format!("scenes[{scene_index}]"))?;
            let name = string_field(scene, "name")
                .map(|name| clean_name(Some(name), "Scene", self.limits, &mut self.warnings));
            let mut roots = Vec::new();
            for root in array_field(scene, "nodes", "scene")? {
                let root = usize_value(root, "scene.nodes")?;
                if root >= nodes.len() {
                    return Err(invalid(format!("scene root {root} is out of range")));
                }
                if nodes[root].parent.is_some() {
                    self.warnings.warn(format!(
                        "scene root node {root} also has a parent; both are kept as authored"
                    ));
                }
                if !roots.contains(&root) {
                    roots.push(root);
                }
            }
            (name, roots)
        };
        // Reachability: nodes outside the default scene still
        // import (animation/skin targets may live there), but
        // the caller should know they are not under a root.
        let mut reachable = vec![false; nodes.len()];
        let mut stack = roots.clone();
        while let Some(node) = stack.pop() {
            if reachable[node] {
                continue;
            }
            reachable[node] = true;
            stack.extend(nodes[node].children.iter().copied());
        }
        let unreachable = reachable.iter().filter(|&&r| !r).count();
        if unreachable > 0 && !scenes.is_empty() {
            self.warnings.warn(format!(
                "{unreachable} node(s) are outside the default scene; they import but are not under any root"
            ));
        }

        // Cross-checks: morph weights fit their mesh, skin joint
        // indices fit their skin.
        for node in &mut nodes {
            if let Some(mesh_index) = node.mesh {
                let target_count = meshes[mesh_index].morph_targets.len();
                if target_count > 0 {
                    let weights = if node.morph_weights.is_empty() {
                        meshes[mesh_index].morph_weights.clone()
                    } else {
                        std::mem::take(&mut node.morph_weights)
                    };
                    node.morph_weights =
                        fit_morph_weights(weights, target_count, &node.name, &mut self.warnings);
                } else if !node.morph_weights.is_empty() {
                    self.warnings.warn(format!(
                        "node {:?} has morph weights but its mesh has no morph targets; weights dropped",
                        node.name
                    ));
                    node.morph_weights.clear();
                }
                if let Some(skin_index) = node.skin {
                    let joint_count = skins[skin_index].joints.len();
                    let mesh = &meshes[mesh_index];
                    if mesh
                        .joints
                        .iter()
                        .flatten()
                        .any(|&joint| joint as usize >= joint_count)
                    {
                        self.warnings.warn(format!(
                            "mesh {:?} references skin joints past the {} joints of skin {:?}; integration must clamp or drop those influences",
                            mesh.name, joint_count, skins[skin_index].name
                        ));
                    }
                    if mesh.joints.is_empty() {
                        self.warnings.warn(format!(
                            "node {:?} has a skin but mesh {:?} has no JOINTS_0/WEIGHTS_0; it will not deform",
                            node.name, mesh.name
                        ));
                    }
                }
            } else {
                if !node.morph_weights.is_empty() {
                    self.warnings.warn(format!(
                        "node {:?} has morph weights but no mesh; weights dropped",
                        node.name
                    ));
                    node.morph_weights.clear();
                }
                if node.skin.is_some() {
                    self.warnings.warn(format!(
                        "node {:?} has a skin but no mesh; the skin assignment is kept as authored",
                        node.name
                    ));
                }
            }
        }

        let animations = self.parse_animations(&nodes, &meshes)?;
        if nodes.is_empty() && meshes.is_empty() {
            return Err(invalid("GLB contains no nodes or meshes to import"));
        }
        Ok(ImportedScene {
            format: ImportFormat::Glb,
            name: scene_name,
            nodes,
            roots,
            meshes,
            materials,
            skins,
            animations,
            warnings: std::mem::take(&mut self.warnings.list),
        })
    }
}

/// True when the linear part shears (columns not orthogonal
/// after removing scale), which an Euler transform cannot hold.
fn matrix_has_shear(matrix: Mat4) -> bool {
    let columns = [
        matrix.x_axis.truncate(),
        matrix.y_axis.truncate(),
        matrix.z_axis.truncate(),
    ];
    let normalized: Vec<Vec3> = columns.iter().map(|c| c.normalize_or_zero()).collect();
    normalized[0].dot(normalized[1]).abs() > 1e-4
        || normalized[0].dot(normalized[2]).abs() > 1e-4
        || normalized[1].dot(normalized[2]).abs() > 1e-4
}

// ---- OBJ / MTL ------------------------------------------------------

fn srgb_to_linear(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn obj_text(bytes: &[u8], what: &str, warnings: &mut Warnings) -> String {
    match std::str::from_utf8(bytes) {
        Ok(text) => text.to_string(),
        Err(_) => {
            warnings.warn(format!("{what} is not valid UTF-8; names may be mangled"));
            String::from_utf8_lossy(bytes).into_owned()
        }
    }
}

/// Parse an MTL library. Colors in MTL are sRGB; they convert
/// to the linear values forge-core materials store. Texture
/// file references are reported, never fetched.
fn parse_mtl(
    bytes: &[u8],
    limits: &ImportLimits,
    warnings: &mut Warnings,
) -> Result<Vec<ImportedMaterial>, ImportError> {
    let text = obj_text(bytes, "MTL file", warnings);
    let mut materials: Vec<ImportedMaterial> = Vec::new();
    for (line_index, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let keyword = parts.next().unwrap_or("");
        let rest: Vec<&str> = parts.collect();
        let number = |index: usize| -> Result<f32, ImportError> {
            let token = rest.get(index).ok_or_else(|| {
                invalid(format!(
                    "MTL line {}: {keyword} is missing a value",
                    line_index + 1
                ))
            })?;
            let value: f32 = token.parse().map_err(|_| {
                invalid(format!(
                    "MTL line {}: {token:?} is not a number",
                    line_index + 1
                ))
            })?;
            if !value.is_finite() {
                return Err(invalid(format!(
                    "MTL line {}: value is not finite",
                    line_index + 1
                )));
            }
            Ok(value)
        };
        match keyword {
            "newmtl" => {
                check_count("materials", materials.len() + 1, limits.max_materials)?;
                let name = clean_name(
                    Some(line[keyword.len()..].trim()),
                    &format!("Material {}", materials.len() + 1),
                    limits,
                    warnings,
                );
                materials.push(ImportedMaterial {
                    name,
                    base_color: [0.8, 0.8, 0.8, 1.0],
                    metallic: 0.0,
                    roughness: 0.5,
                    emissive: [0.0, 0.0, 0.0],
                    emissive_strength: 1.0,
                    alpha_mode: ImportedAlphaMode::Opaque,
                    double_sided: false,
                    base_color_texture: None,
                    metallic_roughness_texture: None,
                    normal_texture: None,
                    emissive_texture: None,
                    occlusion_texture: None,
                });
            }
            "Kd" | "Ke" | "d" | "Tr" | "Ns" | "Pm" | "Pr" => {
                let Some(material) = materials.last_mut() else {
                    warnings.warn(format!(
                        "MTL line {}: {keyword} appears before any newmtl and was ignored",
                        line_index + 1
                    ));
                    continue;
                };
                match keyword {
                    "Kd" => {
                        for (channel, slot) in material.base_color.iter_mut().take(3).enumerate() {
                            *slot = srgb_to_linear(number(channel)?);
                        }
                    }
                    "Ke" => {
                        for (channel, slot) in material.emissive.iter_mut().enumerate() {
                            *slot = srgb_to_linear(number(channel)?);
                        }
                    }
                    "d" => {
                        material.base_color[3] = clamp_unit(number(0)?, "MTL alpha", warnings);
                    }
                    "Tr" => {
                        material.base_color[3] =
                            clamp_unit(1.0 - number(0)?, "MTL alpha", warnings);
                    }
                    // Phong shininess to GGX roughness, the usual
                    // approximation: r = sqrt(2 / (Ns + 2)).
                    "Ns" => {
                        let shininess = number(0)?.max(0.0);
                        material.roughness = (2.0 / (shininess + 2.0)).sqrt().clamp(0.0, 1.0);
                    }
                    "Pm" => {
                        material.metallic = clamp_unit(number(0)?, "MTL metallic", warnings);
                    }
                    _ => {
                        material.roughness = clamp_unit(number(0)?, "MTL roughness", warnings);
                    }
                }
                if material.base_color[3] < 1.0 {
                    material.alpha_mode = ImportedAlphaMode::Blend;
                }
            }
            _ if keyword.starts_with("map_") || keyword == "bump" || keyword == "disp" => {
                let file = rest.last().copied().unwrap_or("");
                warnings.warn(format!(
                    "MTL texture {file:?} ({keyword}) is an external file and was not fetched"
                ));
            }
            // Ka/Ks/illum/Ni/sharpness and friends have no PBR
            // home here; they are common enough to ignore quietly.
            _ => {}
        }
    }
    Ok(materials)
}

struct ObjObject {
    name: String,
    mesh: ImportedMesh,
    has_normal: Vec<bool>,
    /// (position, uv, normal) source indices -> merged vertex.
    vertex_map: HashMap<(u32, Option<u32>, Option<u32>), u32>,
    current_material: Option<usize>,
    any_color: bool,
}

impl ObjObject {
    fn new(name: String) -> Self {
        Self {
            mesh: ImportedMesh {
                name: name.clone(),
                ..ImportedMesh::default()
            },
            name,
            has_normal: Vec::new(),
            vertex_map: HashMap::new(),
            current_material: None,
            any_color: false,
        }
    }
}

fn parse_obj(
    obj_bytes: &[u8],
    mtl_bytes: Option<&[u8]>,
    limits: &ImportLimits,
) -> Result<ImportedScene, ImportError> {
    let mut warnings = Warnings::default();
    let mut materials = match mtl_bytes {
        Some(bytes) => parse_mtl(bytes, limits, &mut warnings)?,
        None => Vec::new(),
    };
    let text = obj_text(obj_bytes, "OBJ file", &mut warnings);

    // Source attribute pools, converted on the way in.
    let mut positions: Vec<Vec3> = Vec::new();
    let mut colors: Vec<Option<[f32; 4]>> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut normals: Vec<Vec3> = Vec::new();
    let mut objects: Vec<ObjObject> = vec![ObjObject::new("Object 1".to_string())];
    let mut total_vertices = 0usize;
    let mut total_indices = 0usize;
    let mut skipped_lines = 0usize;
    let mut degenerate_faces = 0usize;
    let mut mtllib_seen: Vec<String> = Vec::new();

    // Join backslash continuations before splitting statements.
    let joined = text.replace("\\\r\n", " ").replace("\\\n", " ");
    for (line_index, raw_line) in joined.lines().enumerate() {
        let line_number = line_index + 1;
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let keyword = parts.next().unwrap_or("");
        let rest: Vec<&str> = parts.collect();
        let number = |index: usize| -> Result<f32, ImportError> {
            let token = rest.get(index).ok_or_else(|| {
                invalid(format!(
                    "OBJ line {line_number}: {keyword} is missing a value"
                ))
            })?;
            let value: f32 = token.parse().map_err(|_| {
                invalid(format!("OBJ line {line_number}: {token:?} is not a number"))
            })?;
            if !value.is_finite() {
                return Err(invalid(format!(
                    "OBJ line {line_number}: value is not finite"
                )));
            }
            Ok(value)
        };
        match keyword {
            "v" => {
                check_count("OBJ vertices", positions.len() + 1, limits.max_vertices)?;
                let position = Vec3::new(number(0)?, number(1)?, number(2)?);
                positions.push(yup_to_zup(position));
                // Vertex-color extension: v x y z r g b.
                if rest.len() >= 6 {
                    colors.push(Some([
                        clamp_unit(number(3)?, "vertex color", &mut warnings),
                        clamp_unit(number(4)?, "vertex color", &mut warnings),
                        clamp_unit(number(5)?, "vertex color", &mut warnings),
                        1.0,
                    ]));
                } else {
                    colors.push(None);
                }
            }
            "vt" => {
                check_count("OBJ UVs", uvs.len() + 1, limits.max_vertices)?;
                // OBJ v origin is bottom-left; forge-core UVs
                // are glTF top-left, so flip (exporter inverse).
                uvs.push([number(0)?, 1.0 - number(1)?]);
            }
            "vn" => {
                check_count("OBJ normals", normals.len() + 1, limits.max_vertices)?;
                let normal = Vec3::new(number(0)?, number(1)?, number(2)?);
                normals.push(yup_to_zup(normal).normalize_or_zero());
            }
            "o" | "g" => {
                let name = clean_name(
                    Some(line[keyword.len()..].trim()),
                    &format!("Object {}", objects.len() + 1),
                    limits,
                    &mut warnings,
                );
                if objects
                    .last()
                    .expect("one object always")
                    .mesh
                    .indices
                    .is_empty()
                {
                    // No faces yet: this statement names the
                    // pending object instead of starting another.
                    let current = objects.last_mut().expect("one object always");
                    current.name = name.clone();
                    current.mesh.name = name;
                } else {
                    check_count("OBJ objects", objects.len() + 1, limits.max_nodes)?;
                    let material = objects.last().expect("one object always").current_material;
                    let mut object = ObjObject::new(name);
                    object.current_material = material;
                    objects.push(object);
                }
            }
            "mtllib" => {
                let library = line[keyword.len()..].trim().to_string();
                mtllib_seen.push(library);
            }
            "usemtl" => {
                let name = line[keyword.len()..].trim();
                let material = if name.is_empty() {
                    None
                } else {
                    match materials.iter().position(|m| m.name == name) {
                        Some(index) => Some(index),
                        None => {
                            check_count("materials", materials.len() + 1, limits.max_materials)?;
                            materials.push(ImportedMaterial {
                                name: clean_name(Some(name), "Material", limits, &mut warnings),
                                base_color: [0.8, 0.8, 0.8, 1.0],
                                metallic: 0.0,
                                roughness: 0.5,
                                emissive: [0.0, 0.0, 0.0],
                                emissive_strength: 1.0,
                                alpha_mode: ImportedAlphaMode::Opaque,
                                double_sided: false,
                                base_color_texture: None,
                                metallic_roughness_texture: None,
                                normal_texture: None,
                                emissive_texture: None,
                                occlusion_texture: None,
                            });
                            Some(materials.len() - 1)
                        }
                    }
                };
                objects
                    .last_mut()
                    .expect("one object always")
                    .current_material = material;
            }
            "f" => {
                if rest.len() < 3 {
                    return Err(invalid(format!(
                        "OBJ line {line_number}: face has fewer than 3 corners"
                    )));
                }
                check_count("OBJ face corners", rest.len(), 1024)?;
                let resolve = |token: &str,
                               pool_len: usize,
                               what: &str|
                 -> Result<Option<u32>, ImportError> {
                    if token.is_empty() {
                        return Ok(None);
                    }
                    let raw: i64 = token.parse().map_err(|_| {
                        invalid(format!(
                            "OBJ line {line_number}: {what} index {token:?} is not an integer"
                        ))
                    })?;
                    if raw == 0 {
                        return Err(invalid(format!(
                            "OBJ line {line_number}: {what} index 0 is invalid (OBJ indices are 1-based)"
                        )));
                    }
                    let index = if raw > 0 {
                        raw - 1
                    } else {
                        pool_len as i64 + raw
                    };
                    if index < 0 || index >= pool_len as i64 {
                        return Err(invalid(format!(
                            "OBJ line {line_number}: {what} index {raw} is out of range for {pool_len} entries"
                        )));
                    }
                    Ok(Some(index as u32))
                };
                let mut corners: Vec<u32> = Vec::with_capacity(rest.len());
                {
                    let object = objects.last_mut().expect("one object always");
                    for token in &rest {
                        let mut fields = token.split('/');
                        let position =
                            resolve(fields.next().unwrap_or(""), positions.len(), "vertex")?
                                .ok_or_else(|| {
                                    invalid(format!(
                                "OBJ line {line_number}: face corner {token:?} has no vertex index"
                            ))
                                })?;
                        let uv = resolve(fields.next().unwrap_or(""), uvs.len(), "UV")?;
                        let normal = resolve(fields.next().unwrap_or(""), normals.len(), "normal")?;
                        if fields.next().is_some() {
                            return Err(invalid(format!(
                                "OBJ line {line_number}: face corner {token:?} has too many fields"
                            )));
                        }
                        let key = (position, uv, normal);
                        let vertex = match object.vertex_map.get(&key) {
                            Some(&vertex) => vertex,
                            None => {
                                total_vertices += 1;
                                check_count("vertices", total_vertices, limits.max_vertices)?;
                                let vertex = u32::try_from(object.mesh.positions.len())
                                    .map_err(|_| invalid("OBJ vertex index exceeds u32"))?;
                                object.mesh.positions.push(positions[position as usize]);
                                match normal {
                                    Some(normal) => {
                                        let value = normals[normal as usize];
                                        object.mesh.normals.push(value);
                                        object.has_normal.push(value != Vec3::ZERO);
                                    }
                                    None => {
                                        object.mesh.normals.push(Vec3::ZERO);
                                        object.has_normal.push(false);
                                    }
                                }
                                object
                                    .mesh
                                    .uvs
                                    .push(uv.map(|uv| uvs[uv as usize]).unwrap_or([0.0, 0.0]));
                                if colors[position as usize].is_some() && !object.any_color {
                                    object.any_color = true;
                                    object
                                        .mesh
                                        .colors
                                        .resize(vertex as usize, [1.0, 1.0, 1.0, 1.0]);
                                }
                                if object.any_color {
                                    object.mesh.colors.push(
                                        colors[position as usize].unwrap_or([1.0, 1.0, 1.0, 1.0]),
                                    );
                                }
                                object.vertex_map.insert(key, vertex);
                                vertex
                            }
                        };
                        corners.push(vertex);
                    }
                }
                // Fan triangulation; degenerate corners (repeated
                // vertex) drop with a count, not a failure.
                let object = objects.last_mut().expect("one object always");
                let slot = match object
                    .mesh
                    .material_slots
                    .iter()
                    .position(|&s| s == object.current_material)
                {
                    Some(slot) => slot,
                    None => {
                        object.mesh.material_slots.push(object.current_material);
                        object.mesh.material_slots.len() - 1
                    }
                };
                let slot = u16::try_from(slot)
                    .map_err(|_| invalid("OBJ object has more than 65535 material slots"))?;
                for corner in 1..corners.len() - 1 {
                    let triangle = [corners[0], corners[corner], corners[corner + 1]];
                    if triangle[0] == triangle[1]
                        || triangle[1] == triangle[2]
                        || triangle[0] == triangle[2]
                    {
                        degenerate_faces += 1;
                        continue;
                    }
                    total_indices += 3;
                    check_count("indices", total_indices, limits.max_indices)?;
                    object.mesh.indices.extend_from_slice(&triangle);
                    object.mesh.triangle_materials.push(slot);
                }
            }
            // Smoothing groups do not change imported normals:
            // vn data (or computed smooth normals) already says
            // what the file means.
            "s" => {}
            "l" | "p" => {
                skipped_lines += 1;
            }
            _ => {
                warnings.warn(format!("OBJ statement {keyword:?} is not imported"));
            }
        }
    }
    if skipped_lines > 0 {
        warnings.warn(format!(
            "{skipped_lines} OBJ line/point element(s) were skipped (only faces import)"
        ));
    }
    if degenerate_faces > 0 {
        warnings.warn(format!(
            "{degenerate_faces} degenerate OBJ face(s) were skipped"
        ));
    }
    for library in &mtllib_seen {
        if mtl_bytes.is_none() {
            warnings.warn(format!(
                "OBJ references material library {library:?}, which was not fetched; materials import as plain gray placeholders"
            ));
        }
    }

    let mut nodes = Vec::new();
    let mut meshes = Vec::new();
    for mut object in objects {
        if object.mesh.indices.is_empty() {
            warnings.warn(format!(
                "OBJ object {:?} has no faces and was skipped",
                object.name
            ));
            continue;
        }
        if object.mesh.material_slots.is_empty() {
            object.mesh.material_slots.push(None);
        }
        if object.mesh.material_slots.len() > MAX_MATERIAL_SLOTS {
            warnings.warn(format!(
                "OBJ object {:?} uses {} materials, over the {MAX_MATERIAL_SLOTS} slot cap; integration must split it",
                object.name,
                object.mesh.material_slots.len()
            ));
        }
        compute_missing_normals(&mut object.mesh, &object.has_normal, &mut warnings);
        nodes.push(ImportedNode {
            name: object.name,
            parent: None,
            children: Vec::new(),
            transform: Transform::default(),
            local_matrix: Mat4::IDENTITY,
            mesh: Some(meshes.len()),
            skin: None,
            morph_weights: Vec::new(),
        });
        meshes.push(object.mesh);
    }
    if meshes.is_empty() {
        return Err(invalid("OBJ file contains no faces to import"));
    }
    // Materials named by usemtl but never defined stay as the
    // gray placeholders created above; MTL materials no face
    // uses still import so the library round-trips.
    let roots = (0..nodes.len()).collect();
    Ok(ImportedScene {
        format: ImportFormat::Obj,
        name: None,
        nodes,
        roots,
        meshes,
        materials,
        skins: Vec::new(),
        animations: Vec::new(),
        warnings: warnings.list,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < 1e-5
    }

    /// Builds BIN bytes plus matching bufferViews/accessors.
    #[derive(Default)]
    struct BinBuilder {
        bin: Vec<u8>,
        views: Vec<Value>,
        accessors: Vec<Value>,
    }

    impl BinBuilder {
        fn add_view(&mut self, bytes: &[u8]) -> usize {
            while !self.bin.len().is_multiple_of(4) {
                self.bin.push(0);
            }
            let offset = self.bin.len();
            self.bin.extend_from_slice(bytes);
            self.views.push(json!({
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": bytes.len(),
            }));
            self.views.len() - 1
        }

        fn add_accessor(
            &mut self,
            bytes: &[u8],
            component_type: u32,
            kind: &str,
            count: usize,
        ) -> usize {
            let view = self.add_view(bytes);
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": component_type,
                "type": kind,
                "count": count,
            }));
            self.accessors.len() - 1
        }

        fn f32_accessor(&mut self, values: &[f32], kind: &str, components: usize) -> usize {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.add_accessor(&bytes, 5126, kind, values.len() / components)
        }
    }

    fn make_glb(mut json: Value, bin: &[u8]) -> Vec<u8> {
        let mut json_bytes = serde_json::to_vec(&json).unwrap();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        let mut bin_bytes = bin.to_vec();
        while !bin_bytes.len().is_multiple_of(4) {
            bin_bytes.push(0);
        }
        // Keep the declared buffer length honest when present.
        if let Some(buffers) = json.get_mut("buffers").and_then(Value::as_array_mut) {
            if let Some(first) = buffers.first_mut().and_then(Value::as_object_mut) {
                first.insert("byteLength".into(), json!(bin.len()));
            }
            json_bytes = serde_json::to_vec(&json).unwrap();
            while !json_bytes.len().is_multiple_of(4) {
                json_bytes.push(b' ');
            }
        }
        let total = 12 + 8 + json_bytes.len() + 8 + bin_bytes.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bin_bytes);
        out
    }

    /// One skinned, morphing, animated triangle with a textured
    /// PBR material under a translated root.
    fn hero_glb() -> Vec<u8> {
        let mut bin = BinBuilder::default();
        // Y-up triangle: (0,0,0) (1,0,0) (0,1,0).
        let positions = bin.f32_accessor(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "VEC3", 3);
        let normals = bin.f32_accessor(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], "VEC3", 3);
        let uvs = bin.f32_accessor(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0], "VEC2", 2);
        let colors = bin.f32_accessor(
            &[
                1.0, 0.0, 0.0, 1.0, //
                0.0, 1.0, 0.0, 1.0, //
                0.0, 0.0, 1.0, 0.5,
            ],
            "VEC4",
            4,
        );
        let joints = bin.add_accessor(&[0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], 5121, "VEC4", 3);
        let weights = bin.f32_accessor(
            &[
                0.75, 0.25, 0.0, 0.0, //
                1.0, 0.0, 0.0, 0.0, //
                2.0, 2.0, 0.0, 0.0, // renormalizes to 0.5/0.5
            ],
            "VEC4",
            4,
        );
        let indices = bin.add_accessor(
            &[0u16, 1, 2]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
            5123,
            "SCALAR",
            3,
        );
        let morph_positions =
            bin.f32_accessor(&[0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.25], "VEC3", 3);
        // Inverse binds: identity, then Y-up translation y=1.
        let mut ibm = vec![0.0f32; 32];
        ibm[0] = 1.0;
        ibm[5] = 1.0;
        ibm[10] = 1.0;
        ibm[15] = 1.0;
        ibm[16] = 1.0;
        ibm[21] = 1.0;
        ibm[26] = 1.0;
        ibm[29] = 1.0; // translation column, y
        ibm[31] = 1.0;
        let ibm = bin.f32_accessor(&ibm, "MAT4", 16);
        let times = bin.f32_accessor(&[0.0, 1.0], "SCALAR", 1);
        let translations = bin.f32_accessor(&[0.0, 0.0, 0.0, 0.0, 3.0, 0.0], "VEC3", 3);
        // Y-up rotation about Y by 90 degrees.
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let rotations = bin.f32_accessor(&[0.0, 0.0, 0.0, 1.0, 0.0, s, 0.0, s], "VEC4", 4);
        let morph_keys = bin.f32_accessor(&[0.0, 1.0], "SCALAR", 1);
        let png = crate::material::encode_png(1, 1, &[255, 0, 0, 255]).unwrap();
        let image_view = bin.add_view(&png);

        let json = json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": ["KHR_materials_emissive_strength"],
            "scene": 0,
            "scenes": [{"name": "Hero Scene", "nodes": [0]}],
            "nodes": [
                {"name": "Root", "translation": [0.0, 2.0, 0.0], "children": [1, 2]},
                {"name": "Body", "mesh": 0, "skin": 0, "weights": [0.25]},
                {"name": "Hips", "translation": [0.0, 1.0, 0.0], "children": [3]},
                {"name": "Spine", "translation": [0.0, 1.0, 0.0]},
            ],
            "meshes": [{
                "name": "BodyMesh",
                "weights": [0.1],
                "extras": {"targetNames": ["Smile"]},
                "primitives": [{
                    "attributes": {
                        "POSITION": positions,
                        "NORMAL": normals,
                        "TEXCOORD_0": uvs,
                        "COLOR_0": colors,
                        "JOINTS_0": joints,
                        "WEIGHTS_0": weights,
                    },
                    "indices": indices,
                    "material": 0,
                    "targets": [{"POSITION": morph_positions}],
                }],
            }],
            "materials": [{
                "name": "Skin",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.8, 0.6, 0.5, 0.9],
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.4,
                    "baseColorTexture": {"index": 0},
                },
                "emissiveFactor": [0.1, 0.0, 0.0],
                "alphaMode": "BLEND",
                "doubleSided": true,
                "extensions": {
                    "KHR_materials_emissive_strength": {"emissiveStrength": 2.0}
                },
            }],
            "textures": [{"source": 0}],
            "images": [{"name": "red", "bufferView": image_view, "mimeType": "image/png"}],
            "skins": [{
                "name": "Rig",
                "joints": [2, 3],
                "skeleton": 2,
                "inverseBindMatrices": ibm,
            }],
            "animations": [{
                "name": "Bounce",
                "samplers": [
                    {"input": times, "output": translations, "interpolation": "LINEAR"},
                    {"input": times, "output": rotations},
                    {"input": times, "output": morph_keys},
                ],
                "channels": [
                    {"sampler": 0, "target": {"node": 1, "path": "translation"}},
                    {"sampler": 1, "target": {"node": 1, "path": "rotation"}},
                    {"sampler": 2, "target": {"node": 1, "path": "weights"}},
                ],
            }],
            "buffers": [{"byteLength": 0}],
            "bufferViews": bin.views,
            "accessors": bin.accessors,
        });
        make_glb(json, &bin.bin)
    }

    #[test]
    fn yup_conversion_is_export_inverse() {
        // Export: Z-up (1,2,3) -> Y-up (1,3,-2). Import undoes it.
        assert_eq!(
            yup_to_zup(Vec3::new(1.0, 3.0, -2.0)),
            Vec3::new(1.0, 2.0, 3.0)
        );
        assert_eq!(yup_to_zup(Vec3::Y), Vec3::Z); // up stays up
        assert_eq!(
            yup_scale_to_zup(Vec3::new(1.0, 2.0, 3.0)),
            Vec3::new(1.0, 3.0, 2.0)
        );
        // Rotation about Y-up Y becomes rotation about Z-up Z.
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let q = yup_quat_to_zup(Quat::from_xyzw(0.0, s, 0.0, s));
        assert!(close(q * Vec3::X, Vec3::Y), "got {:?}", q * Vec3::X);
    }

    #[test]
    fn glb_imports_hierarchy_mesh_material_skin_morph_animation() {
        let scene = import_glb(&hero_glb()).unwrap();
        assert_eq!(scene.format, ImportFormat::Glb);
        assert_eq!(scene.name.as_deref(), Some("Hero Scene"));
        assert_eq!(scene.roots, vec![0]);
        assert_eq!(scene.nodes.len(), 4);
        assert_eq!(scene.nodes[1].parent, Some(0));
        assert_eq!(scene.nodes[3].parent, Some(2));
        // Root Y-up translation (0,2,0) is Z-up height 2.
        assert!(close(
            scene.nodes[0].transform.location,
            Vec3::new(0.0, 0.0, 2.0)
        ));
        assert!(close(scene.nodes[2].transform.location, Vec3::Z));
        assert_eq!(scene.nodes[1].mesh, Some(0));
        assert_eq!(scene.nodes[1].skin, Some(0));
        assert_eq!(scene.nodes[1].morph_weights, vec![0.25]);

        let mesh = &scene.meshes[0];
        assert_eq!(mesh.positions.len(), 3);
        assert!(close(mesh.positions[1], Vec3::X));
        assert!(close(mesh.positions[2], Vec3::Z)); // was Y-up +Y
        assert!(close(mesh.normals[0], Vec3::NEG_Y)); // was Y-up +Z
        assert_eq!(mesh.uvs[2], [0.0, 1.0]);
        assert_eq!(mesh.colors[2], [0.0, 0.0, 1.0, 0.5]);
        assert_eq!(mesh.indices, vec![0, 1, 2]);
        assert_eq!(mesh.material_slots, vec![Some(0)]);
        assert_eq!(mesh.triangle_materials, vec![0]);
        assert_eq!(mesh.joints[0], [0, 1, 0, 0]);
        assert_eq!(mesh.weights[2], [0.5, 0.5, 0.0, 0.0]);
        assert_eq!(mesh.morph_targets.len(), 1);
        assert_eq!(mesh.morph_targets[0].name, "Smile");
        assert!(close(
            mesh.morph_targets[0].position_deltas[0],
            Vec3::new(0.0, 0.0, 0.5)
        ));
        assert!(close(
            mesh.morph_targets[0].position_deltas[2],
            Vec3::new(0.0, 0.25, 0.0)
        ));
        assert_eq!(mesh.morph_weights, vec![0.1]);
        // Integration helpers keep slots and geometry.
        assert_eq!(mesh.to_mesh_data().indices, vec![0, 1, 2]);
        assert_eq!(mesh.to_edit_mesh().faces, vec![vec![0, 1, 2]]);

        let material = &scene.materials[0];
        assert_eq!(material.name, "Skin");
        assert_eq!(material.base_color, [0.8, 0.6, 0.5, 0.9]);
        assert_eq!(material.metallic, 0.1);
        assert_eq!(material.roughness, 0.4);
        assert_eq!(material.emissive_strength, 2.0);
        assert_eq!(material.alpha_mode, ImportedAlphaMode::Blend);
        assert!(material.double_sided);
        let texture = material.base_color_texture.as_ref().unwrap();
        assert_eq!((texture.data.width, texture.data.height), (1, 1));
        assert_eq!(texture.data.rgba, vec![255, 0, 0, 255]);
        assert!(material.to_material(MaterialId(7)).texture.is_some());

        let skin = &scene.skins[0];
        assert_eq!(skin.joints, vec![2, 3]);
        assert_eq!(skin.skeleton_root, Some(2));
        assert_eq!(skin.inverse_bind_matrices[0], Mat4::IDENTITY);
        assert!(close(
            skin.inverse_bind_matrices[1].w_axis.truncate(),
            Vec3::Z
        ));

        let animation = &scene.animations[0];
        assert_eq!(animation.name, "Bounce");
        assert_eq!(animation.duration_secs, 1.0);
        assert_eq!(animation.channels.len(), 3);
        match &animation.channels[0].values {
            ImportedValues::Translation(values) => {
                assert!(close(values[1], Vec3::new(0.0, 0.0, 3.0)));
            }
            other => panic!("expected translation, got {other:?}"),
        }
        match &animation.channels[1].values {
            ImportedValues::Rotation(values) => {
                assert!(close(values[1] * Vec3::X, Vec3::Y));
            }
            other => panic!("expected rotation, got {other:?}"),
        }
        match &animation.channels[2].values {
            ImportedValues::MorphWeights(values) => {
                assert_eq!(values, &vec![vec![0.0], vec![1.0]]);
            }
            other => panic!("expected morph weights, got {other:?}"),
        }
        assert!(scene.warnings.is_empty(), "warnings: {:?}", scene.warnings);
    }

    #[test]
    fn obj_imports_groups_materials_and_flips_uv() {
        let obj = "\
# comment
mtllib hero.mtl
o Body
v 0 0 0 1 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 1
usemtl Red
f 1/1/1 2/2/1 3/3/1 4/4/1
g Hat
v 0 2 0
v 1 2 0
v 0 3 0
usemtl Blue
f -3 -2 -1
";
        let mtl = "\
newmtl Red
Kd 1 0 0
Ns 98
d 0.5
map_Kd red.png
newmtl Blue
Kd 0 0 1
Pm 0.9
Pr 0.2
";
        let scene = import_obj_with_mtl(obj.as_bytes(), Some(mtl.as_bytes())).unwrap();
        assert_eq!(scene.format, ImportFormat::Obj);
        assert_eq!(scene.nodes.len(), 2);
        assert_eq!(scene.roots, vec![0, 1]);
        assert_eq!(scene.nodes[0].name, "Body");
        assert_eq!(scene.nodes[1].name, "Hat");

        let body = &scene.meshes[0];
        assert_eq!(body.positions.len(), 4);
        assert!(close(body.positions[2], Vec3::new(1.0, 0.0, 1.0))); // Y-up y=1 -> z=1
        assert!(close(body.normals[0], Vec3::NEG_Y));
        assert_eq!(body.uvs[0], [0.0, 1.0]); // v flipped
        assert_eq!(body.indices.len(), 6); // quad fan = 2 triangles
        assert_eq!(body.colors[0], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(body.material_slots, vec![Some(0)]);

        let hat = &scene.meshes[1];
        assert_eq!(hat.indices.len(), 3);
        assert_eq!(hat.material_slots, vec![Some(1)]);
        // No vn on Hat faces: normals computed, facing -Y in
        // Z-up (the face plane is X/Z after conversion).
        assert!(close(hat.normals[0], Vec3::NEG_Y));

        let red = &scene.materials[0];
        assert_eq!(red.base_color, [1.0, 0.0, 0.0, 0.5]);
        assert_eq!(red.alpha_mode, ImportedAlphaMode::Blend);
        assert!((red.roughness - (2.0f32 / 100.0).sqrt()).abs() < 1e-6);
        let blue = &scene.materials[1];
        assert_eq!(blue.metallic, 0.9);
        assert_eq!(blue.roughness, 0.2);
        // map_Kd is reported, never fetched.
        assert!(
            scene.warnings.iter().any(|w| w.contains("red.png")),
            "warnings: {:?}",
            scene.warnings
        );
    }

    #[test]
    fn obj_without_mtl_warns_and_uses_placeholders() {
        let obj = "mtllib missing.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl Ghost\nf 1 2 3\n";
        let scene = import_obj(obj.as_bytes()).unwrap();
        assert_eq!(scene.materials.len(), 1);
        assert_eq!(scene.materials[0].name, "Ghost");
        assert!(scene
            .warnings
            .iter()
            .any(|w| w.contains("missing.mtl") && w.contains("not fetched")));
    }

    /// Minimal one-triangle GLB whose JSON the caller can bend.
    fn triangle_glb(mutate: impl FnOnce(&mut Value, &mut BinBuilder)) -> Vec<u8> {
        let mut bin = BinBuilder::default();
        let positions = bin.f32_accessor(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "VEC3", 3);
        let mut json = json!({
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "Tri", "mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": positions}}]}],
            "buffers": [{"byteLength": 0}],
        });
        mutate(&mut json, &mut bin);
        json["bufferViews"] = json!(bin.views);
        json["accessors"] = json!(bin.accessors);
        make_glb(json, &bin.bin)
    }

    #[test]
    fn malformed_glb_is_rejected() {
        assert!(import_glb(b"nope").is_err());
        let good = triangle_glb(|_, _| {});
        assert!(import_glb(&good[..good.len() - 5]).is_err());
        // Non-finite position.
        let mut bin = BinBuilder::default();
        let positions = bin.f32_accessor(
            &[f32::NAN, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "VEC3",
            3,
        );
        let json = json!({
            "asset": {"version": "2.0"},
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": positions}}]}],
            "buffers": [{"byteLength": 0}],
            "bufferViews": bin.views,
            "accessors": bin.accessors,
        });
        let error = import_glb(&make_glb(json, &bin.bin)).unwrap_err();
        assert!(error.to_string().contains("non-finite"), "{error}");
        // Accessor running past its buffer view.
        let oob = triangle_glb(|json, bin| {
            bin.views[0]["byteLength"] = json!(4);
            let _ = json;
        });
        assert!(import_glb(&oob).is_err());
        // Node cycle.
        let cycle = triangle_glb(|json, _| {
            json["nodes"] = json!([
                {"children": [1]},
                {"children": [0]},
            ]);
            json["scenes"] = json!([{"nodes": [0]}]);
        });
        let error = import_glb(&cycle).unwrap_err();
        assert!(error.to_string().contains("cycle"), "{error}");
        // Required compression extension.
        let draco = triangle_glb(|json, _| {
            json["extensionsRequired"] = json!(["KHR_draco_mesh_compression"]);
        });
        let error = import_glb(&draco).unwrap_err();
        assert!(matches!(error, ImportError::Unsupported(_)), "{error}");
    }

    #[test]
    fn sparse_and_external_parts_skip_with_warnings() {
        // Sparse NORMAL: skipped, normals computed instead.
        let sparse_normal = triangle_glb(|json, bin| {
            bin.accessors.push(json!({
                "componentType": 5126,
                "type": "VEC3",
                "count": 3,
                "sparse": {"count": 0, "indices": {"bufferView": 0, "componentType": 5121}, "values": {"bufferView": 0}},
            }));
            let sparse = bin.accessors.len() - 1;
            json["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = json!(sparse);
        });
        let scene = import_glb(&sparse_normal).unwrap();
        assert!(scene
            .warnings
            .iter()
            .any(|w| w.contains("sparse") && w.contains("NORMAL")));
        assert!(close(scene.meshes[0].normals[0], Vec3::NEG_Y));

        // External image: material imports, texture skipped.
        let external = triangle_glb(|json, _| {
            json["materials"] = json!([{
                "name": "Painted",
                "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
            }]);
            json["textures"] = json!([{"source": 0}]);
            json["images"] = json!([{"uri": "paint.png"}]);
            json["meshes"][0]["primitives"][0]["material"] = json!(0);
        });
        let scene = import_glb(&external).unwrap();
        assert!(scene.materials[0].base_color_texture.is_none());
        assert!(scene
            .warnings
            .iter()
            .any(|w| w.contains("paint.png") && w.contains("not fetched")));
    }

    #[test]
    fn caps_are_enforced() {
        let glb = hero_glb();
        let limits = ImportLimits {
            max_file_bytes: 16,
            ..ImportLimits::default()
        };
        assert!(matches!(
            import_glb_with_limits(&glb, &limits),
            Err(ImportError::TooLarge { .. })
        ));
        let limits = ImportLimits {
            max_vertices: 2,
            ..ImportLimits::default()
        };
        assert!(matches!(
            import_glb_with_limits(&glb, &limits),
            Err(ImportError::TooLarge {
                what: "vertices",
                ..
            })
        ));
        let limits = ImportLimits {
            max_nodes: 2,
            ..ImportLimits::default()
        };
        assert!(import_glb_with_limits(&glb, &limits).is_err());
        // OBJ caps and bad indices.
        let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
        let limits = ImportLimits {
            max_indices: 2,
            ..ImportLimits::default()
        };
        assert!(import_obj_with_limits(obj.as_bytes(), None, &limits).is_err());
        assert!(import_obj(b"v 0 0 0\nf 1 2 3\n").is_err());
        assert!(import_obj(b"# nothing here\n").is_err());
        assert!(import_obj(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf /1 /2 /3\n").is_err());
    }

    #[test]
    fn auto_sniffs_and_rejects_plain_gltf() {
        assert_eq!(import_auto(&hero_glb()).unwrap().format, ImportFormat::Glb);
        let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
        assert_eq!(
            import_auto(obj.as_bytes()).unwrap().format,
            ImportFormat::Obj
        );
        let gltf = br#"{"asset": {"version": "2.0"}, "buffers": [{"uri": "a.bin"}]}"#;
        let error = import_auto(gltf).unwrap_err();
        assert!(error.to_string().contains(".glb"), "{error}");
    }

    #[test]
    fn ainforge_exports_round_trip() {
        // The static GLB/OBJ exporters bake world transforms;
        // importing them must land the starter cube back on the
        // grid (Z 0..=2), proving the axis conversion is the
        // exporter's exact inverse on real exporter output.
        let scene = crate::scene::Scene::starter();
        for imported in [
            import_glb(&crate::export::export_glb(&scene)).unwrap(),
            import_obj(crate::export::export_obj(&scene).as_bytes()).unwrap(),
        ] {
            assert_eq!(imported.meshes.len(), 1);
            let mesh = &imported.meshes[0];
            assert!(!mesh.positions.is_empty());
            let min = mesh
                .positions
                .iter()
                .fold(Vec3::splat(f32::MAX), |acc, p| acc.min(*p));
            let max = mesh
                .positions
                .iter()
                .fold(Vec3::splat(f32::MIN), |acc, p| acc.max(*p));
            assert!(close(min, Vec3::new(-1.0, -1.0, 0.0)), "min {min:?}");
            assert!(close(max, Vec3::new(1.0, 1.0, 2.0)), "max {max:?}");
            assert_eq!(mesh.indices.len() % 3, 0);
        }
    }
}
