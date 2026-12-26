//! Scene objects: primitives, curves, text, lights, and
//! camera objects,
//! plus the scene-level material library and the keyframe
//! animation (see [`crate::animation`]).
//!
//! Z is up everywhere in forge-core. An object's `transform` is
//! local to its parent; world transforms compose up the parent
//! chain. Meshes, lights, and cameras can be parented under
//! meshes (a lamp or camera bolted to a moving object); only
//! geometry objects (meshes, curves, text) and armatures can
//! have children. A scene may hold several cameras
//! (or none — render then falls back to the viewport camera).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use glam::{EulerRot, Mat4, Quat, Vec3};

use crate::animation::Animation;
use crate::camera::{ray_aabb, CameraSettings, Ray};
use crate::constraints::{
    evaluate as evaluate_constraints, pose_degrees_for, solve_two_bone_ik, Constraint,
    ObjectConstraint, TwoBoneIk,
};
use crate::curve::CurveData;
use crate::edit_mesh::{EditError, EditMesh};
use crate::geometry_nodes::GeometryNodeGraph;
use crate::material::{
    Light, LightKind, Material, MaterialId, TextureData, MAX_PROJECT_TEXTURE_BYTES,
};
use crate::modifiers::{evaluate, Modifier};
use crate::paint::VertexColors;
use crate::rig::{
    normalize_all_weights, normalize_influences, Armature, ArmatureBinding, BoneId, ShapeKey,
    VertexGroup, MAX_DEFORM_VERTICES, MAX_SHAPE_KEYS, MAX_VERTEX_GROUPS,
};
use crate::text::TextData;
use crate::uv::{SeamEdges, UvMap};

/// Most material slots one object may hold. Face material
/// indices are `u16`, so this is a UI sanity cap, not a format
/// limit.
pub const MAX_MATERIAL_SLOTS: usize = 64;

/// Stable handle to a scene object. IDs are never reused within a
/// scene, so undo snapshots and save files can refer to them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObjectId(pub u32);

/// The built-in mesh shapes. Base size is 2 units (see
/// [`PrimitiveKind::half_extents`]); scale does the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrimitiveKind {
    Cube,
    Sphere,
    Cylinder,
    Cone,
    Plane,
    Torus,
}

impl PrimitiveKind {
    pub const ALL: [Self; 6] = [
        Self::Cube,
        Self::Sphere,
        Self::Cylinder,
        Self::Cone,
        Self::Plane,
        Self::Torus,
    ];

    /// Display/save name. Also the `kind` string in `.aforge` files.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Cube => "Cube",
            Self::Sphere => "Sphere",
            Self::Cylinder => "Cylinder",
            Self::Cone => "Cone",
            Self::Plane => "Plane",
            Self::Torus => "Torus",
        }
    }

    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.label() == label)
    }

    /// Half size of the unscaled mesh, used for resting placement
    /// and picking bounds. Plane and torus are thinner than 2 on Z.
    pub fn half_extents(&self) -> Vec3 {
        match self {
            Self::Plane => Vec3::new(1.0, 1.0, 0.01),
            Self::Torus => Vec3::new(1.0, 1.0, 0.25),
            _ => Vec3::ONE,
        }
    }
}

/// The curve shapes the Add menu offers (Phase 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurvePreset {
    Curve,
    Circle,
    Spiral,
}

impl CurvePreset {
    pub const ALL: [Self; 3] = [Self::Curve, Self::Circle, Self::Spiral];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Curve => "Curve",
            Self::Circle => "Circle Curve",
            Self::Spiral => "Spiral",
        }
    }

    pub fn data(&self) -> CurveData {
        match self {
            Self::Curve => CurveData::preset_curve(),
            Self::Circle => CurveData::preset_circle(),
            Self::Spiral => CurveData::preset_spiral(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectKind {
    Mesh(PrimitiveKind),
    Camera,
    Light(LightKind),
    Armature,
    /// Bezier curve; data in [`SceneObject::curve`].
    Curve,
    /// Stroke-font text; data in [`SceneObject::text`].
    Text,
    /// Grouping node with no geometry (Phase 7 import):
    /// carries transform/children/animation only.
    Empty,
}

/// Local transform. Rotation is Euler XYZ in degrees because that
/// is what the inspector edits; quaternions stay an internal detail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub location: Vec3,
    pub rotation_deg: Vec3,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            location: Vec3::ZERO,
            rotation_deg: Vec3::ZERO,
            scale: Vec3::ONE,
        }
    }
}

impl Transform {
    pub fn at(location: Vec3) -> Self {
        Self {
            location,
            ..Self::default()
        }
    }

    pub fn rotation_quat(&self) -> Quat {
        let r = self.rotation_deg * (std::f32::consts::PI / 180.0);
        Quat::from_euler(EulerRot::XYZ, r.x, r.y, r.z)
    }

    /// Scale, then rotate, then translate (column-vector order).
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation_quat(), self.location)
    }

    /// Decompose a matrix back into location/rotation/scale. Shear
    /// (from a non-uniformly scaled, rotated parent) cannot be
    /// represented and is dropped; that only shows up when
    /// reparenting under such a parent.
    pub fn from_matrix(matrix: Mat4) -> Self {
        let (scale, rotation, location) = matrix.to_scale_rotation_translation();
        let (x, y, z) = rotation.to_euler(EulerRot::XYZ);
        Self {
            location,
            rotation_deg: Vec3::new(x, y, z) * (180.0 / std::f32::consts::PI),
            scale,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SceneObject {
    pub id: ObjectId,
    pub name: String,
    pub kind: ObjectKind,
    pub transform: Transform,
    pub visible: bool,
    pub parent: Option<ObjectId>,
    /// Edit-mode geometry. `None` is a pristine primitive: the
    /// shape is fully described by `kind`, which is what keeps
    /// RBXMX native-Part export and shared render buffers
    /// possible. Entering edit mode converts the primitive into
    /// an [`EditMesh`] here (see `Scene::ensure_editable`).
    pub edited_mesh: Option<Arc<EditMesh>>,
    /// Non-destructive modifier stack, evaluated over the base
    /// mesh (edited mesh if present, else the primitive).
    pub modifiers: Vec<Modifier>,
    /// Material slots: indices into the scene material library.
    /// Geometry objects (mesh/curve/text) always hold at least
    /// one; edit-mesh faces name a slot by index. Empty for
    /// camera, lights and armatures.
    pub material_slots: Vec<MaterialId>,
    /// Light parameters, present exactly when `kind` is
    /// [`ObjectKind::Light`].
    pub light: Option<Light>,
    /// Lens settings, present exactly when `kind` is
    /// [`ObjectKind::Camera`].
    pub camera: Option<CameraSettings>,
    /// Bones, present exactly when `kind` is
    /// [`ObjectKind::Armature`] (Phase 5).
    pub armature: Option<Armature>,
    /// Shape keys (meshes only, Phase 5). Basis is the base
    /// mesh; each key stores deltas parallel to its vertices.
    pub shape_keys: Vec<ShapeKey>,
    /// Vertex groups (meshes only, Phase 5), weights parallel
    /// to base vertices.
    pub vertex_groups: Vec<VertexGroup>,
    /// Armature binding (meshes only, Phase 5).
    pub armature_binding: Option<ArmatureBinding>,
    /// Curve data, present exactly when `kind` is
    /// [`ObjectKind::Curve`] (Phase 6).
    pub curve: Option<CurveData>,
    /// Text data, present exactly when `kind` is
    /// [`ObjectKind::Text`] (Phase 6).
    pub text: Option<TextData>,
    /// Geometry node graph (Phase 7, geometry objects):
    /// evaluated over the base mesh before modifiers.
    pub geometry_nodes: Option<GeometryNodeGraph>,
    /// Authored UV map (Phase 7), parallel to base faces.
    /// `None` = box-projected UVs.
    pub uv_map: Option<Arc<UvMap>>,
    /// Authored UV seam edges (Phase 7), base-mesh vertex pairs.
    pub uv_seams: SeamEdges,
    /// Vertex colors (Phase 7), parallel to base vertices.
    /// `None` = unpainted (white).
    pub vertex_colors: Option<VertexColors>,
    /// Object constraints (Phase 7), applied in list order to
    /// the evaluated world transform.
    pub constraints: Vec<ObjectConstraint>,
}

impl SceneObject {
    pub fn is_mesh(&self) -> bool {
        matches!(self.kind, ObjectKind::Mesh(_))
    }

    pub fn is_camera(&self) -> bool {
        matches!(self.kind, ObjectKind::Camera)
    }

    pub fn is_light(&self) -> bool {
        matches!(self.kind, ObjectKind::Light(_))
    }

    pub fn is_armature(&self) -> bool {
        matches!(self.kind, ObjectKind::Armature)
    }

    pub fn is_curve(&self) -> bool {
        matches!(self.kind, ObjectKind::Curve)
    }

    pub fn is_text(&self) -> bool {
        matches!(self.kind, ObjectKind::Text)
    }

    pub fn is_empty(&self) -> bool {
        matches!(self.kind, ObjectKind::Empty)
    }

    /// True when the object draws real geometry with material
    /// slots: a mesh, a curve, or text. Fixtures (camera,
    /// light, armature) have none.
    pub fn has_geometry(&self) -> bool {
        self.is_mesh() || self.is_curve() || self.is_text()
    }

    /// True when shape keys or an armature binding can deform
    /// this mesh (viewport must evaluate, not share buffers).
    pub fn has_deformation(&self) -> bool {
        self.is_mesh() && (!self.shape_keys.is_empty() || self.armature_binding.is_some())
    }

    /// True when a geometry graph is attached (it may still
    /// evaluate to the base mesh unchanged).
    pub fn has_geometry_nodes(&self) -> bool {
        self.geometry_nodes.is_some()
    }

    /// True when vertex colors or an authored UV map ride on
    /// this object, so the pristine-primitive render path
    /// (shared buffers, box UVs, white) is not enough.
    pub fn has_paint_data(&self) -> bool {
        self.vertex_colors.is_some() || self.uv_map.is_some()
    }

    pub fn light_kind(&self) -> Option<LightKind> {
        match self.kind {
            ObjectKind::Light(kind) => Some(kind),
            _ => None,
        }
    }

    pub fn primitive(&self) -> Option<PrimitiveKind> {
        match self.kind {
            ObjectKind::Mesh(kind) => Some(kind),
            _ => None,
        }
    }

    /// True once edit mode has converted this object: its shape
    /// no longer matches the pristine primitive.
    pub fn is_edited(&self) -> bool {
        self.edited_mesh.is_some()
    }

    /// True when an enabled modifier changes the evaluated shape.
    pub fn has_active_modifiers(&self) -> bool {
        self.modifiers.iter().any(|m| m.enabled)
    }

    /// The mesh modifiers evaluate over: the edited mesh, the
    /// primitive converted, or the curve/text evaluation.
    /// This is the one evaluated-geometry path viewport,
    /// render, export, picking bounds and thumbnails share.
    /// `None` for fixtures.
    pub fn base_mesh(&self) -> Option<EditMesh> {
        let mut mesh = if let Some(curve) = &self.curve {
            curve.evaluate_mesh()
        } else if let Some(text) = &self.text {
            text.evaluate_mesh()
        } else {
            let kind = self.primitive()?;
            match &self.edited_mesh {
                Some(mesh) => EditMesh::clone(mesh),
                None => EditMesh::from_primitive(kind),
            }
        };
        // Phase 7 attributes ride on the evaluated mesh so
        // geometry nodes, modifiers, render and export all
        // carry them. A stale map (topology changed under it)
        // is dropped here rather than misapplied; the stored
        // data stays for the UV panel to report/repair.
        if let Some(colors) = &self.vertex_colors {
            if colors.colors.len() == mesh.vertices.len() {
                mesh.vertex_colors = colors.colors.clone();
            }
        }
        if let Some(uv) = &self.uv_map {
            if uv.validate(&mesh).is_ok() {
                mesh.uv_corners = uv.corners.clone();
            }
        }
        Some(mesh)
    }

    /// Evaluated mesh: base -> geometry nodes -> modifiers.
    /// (Shape keys / skinning run before this in
    /// [`Scene::deformed_mesh_at`]: their data is parallel to
    /// base vertices, so they cannot apply after a topology
    /// change; that is also the pre-Phase-7 order relative to
    /// modifiers.) `None` for fixtures; an error means a
    /// graph/modifier parameter is invalid or evaluation
    /// passed the vertex cap — the caller shows the base mesh
    /// and this message.
    pub fn evaluated_mesh(&self) -> Option<Result<EditMesh, EditError>> {
        let base = self.base_mesh()?;
        Some(self.evaluate_over(base))
    }

    /// Geometry nodes then modifiers over an already-deformed
    /// (or plain base) mesh. Shared by `evaluated_mesh` and
    /// `Scene::deformed_mesh_at` so there is one order.
    pub(crate) fn evaluate_over(&self, base: EditMesh) -> Result<EditMesh, EditError> {
        let mesh = match &self.geometry_nodes {
            Some(graph) => graph.evaluate(&base).map_err(EditError::Unsupported)?,
            None => base,
        };
        evaluate(&mesh, &self.modifiers)
    }

    /// Local `(center, half_extents)` for bounds and picking.
    /// Pristine primitives use their fixed half extents; edited
    /// or modified objects measure the evaluated mesh, so an
    /// extruded or arrayed object bounds where it actually is.
    /// Falls back to the primitive bounds if evaluation fails.
    pub fn local_bounds(&self) -> Option<(Vec3, Vec3)> {
        if !self.has_geometry() {
            return None;
        }
        if self.is_mesh()
            && !self.is_edited()
            && !self.has_active_modifiers()
            && !self.has_geometry_nodes()
        {
            // Pristine primitive: fixed bounds, no evaluation.
            let kind = self.primitive()?;
            return Some((Vec3::ZERO, kind.half_extents()));
        }
        if let Some(Ok(mesh)) = self.evaluated_mesh() {
            if let Some((center, half)) = mesh.center_half_extents() {
                // A flat edited plane (or flat text) still
                // needs pickable thickness.
                return Some((center, half.max(Vec3::splat(0.01))));
            }
        }
        // Empty geometry (blank text) or a failed modifier
        // stack: a small pickable box at the origin so the
        // object can still be selected and fixed.
        Some((Vec3::ZERO, Vec3::new(0.5, 0.5, 0.05)))
    }
}

/// World AABB of a box with local `half_extents` under `model`:
/// each world half extent is the sum of the absolute matrix
/// column contributions, which is exact for rotated and
/// non-uniformly scaled boxes (a scaled plank rotated 90 degrees
/// swaps its footprint axes instead of keeping a square).
pub fn world_aabb_from_model(model: Mat4, half_extents: Vec3) -> (Vec3, Vec3) {
    let center = model.transform_point3(Vec3::ZERO);
    let half = model.x_axis.truncate().abs() * half_extents.x
        + model.y_axis.truncate().abs() * half_extents.y
        + model.z_axis.truncate().abs() * half_extents.z;
    (center, half)
}

/// Whether a world matrix can be inverted without producing
/// NaN/inf or absurd local transforms. A zero (or near-zero) scale
/// axis anywhere in the parent chain makes the matrix singular:
/// glam's `inverse()` then yields inf/NaN entries, and writing the
/// decomposed result back would poison the object's transform.
///
/// The test is scale-invariant: each axis column (the world scale
/// along that axis) must be finite and longer than a hair, and the
/// determinant must not be tiny *relative* to the column lengths.
/// The relative term catches near-parallel axes (shear from a
/// rotated, non-uniformly scaled parent) that column lengths alone
/// miss, while a uniformly tiny-but-valid scale still inverts.
fn matrix_invertible(matrix: Mat4) -> bool {
    let columns = [
        matrix.x_axis.truncate(),
        matrix.y_axis.truncate(),
        matrix.z_axis.truncate(),
    ];
    let mut length_product = 1.0_f32;
    for column in columns {
        let length = column.length();
        if !length.is_finite() || length <= 1e-6 {
            return false;
        }
        length_product *= length;
    }
    let determinant = matrix.determinant();
    determinant.is_finite() && (determinant / length_product).abs() > 1e-6
}

fn transform_finite(transform: &Transform) -> bool {
    transform.location.is_finite()
        && transform.rotation_deg.is_finite()
        && transform.scale.is_finite()
}

#[derive(Clone, Debug)]
pub struct Scene {
    objects: Vec<SceneObject>,
    /// Scene-level material library. Never empty: the editor
    /// refuses to remove the last material, and project load
    /// migrates pre-material files by creating the default.
    materials: Vec<Material>,
    /// Keyframe animation: timeline range, fps, per-object
    /// tracks. Part of the scene so undo snapshots and project
    /// files carry it with everything else.
    pub animation: Animation,
    pub selected: Option<ObjectId>,
    next_id: u32,
    next_material_id: u32,
}

/// Transform for a sun at `location` shining from the direction
/// the pre-Phase-3 fixed sun used, so migrated and new projects
/// light the same way. A light points along its local -Z, so
/// the local +Z axis aims back toward the sun position
/// direction `normalize(0.45, -0.35, 0.82)`.
pub(crate) fn sun_transform(location: Vec3) -> Transform {
    let z_axis = Vec3::new(0.45, -0.35, 0.82).normalize();
    let x_axis = Vec3::Y.cross(z_axis).normalize();
    let y_axis = z_axis.cross(x_axis);
    let matrix = Mat4::from_cols(
        x_axis.extend(0.0),
        y_axis.extend(0.0),
        z_axis.extend(0.0),
        location.extend(1.0),
    );
    Transform::from_matrix(matrix)
}

/// Transform for a camera at `location` aimed at `target`,
/// local -Z forward and local +Y as close to world Z as the
/// aim allows (the desktop-editor camera convention). Used for
/// the starter camera, Add Camera, and migrating pre-Phase-4
/// projects whose camera rotation meant nothing.
pub fn camera_transform_at(location: Vec3, target: Vec3) -> Transform {
    let forward = (target - location).normalize_or_zero();
    let forward = if forward == Vec3::ZERO {
        Vec3::Y
    } else {
        forward
    };
    // Local axes: +X right, +Y up, +Z back toward the viewer.
    let z_axis = -forward;
    let x_axis = Vec3::Z.cross(z_axis).normalize_or_zero();
    let x_axis = if x_axis == Vec3::ZERO {
        Vec3::X
    } else {
        x_axis
    };
    let y_axis = z_axis.cross(x_axis);
    let matrix = Mat4::from_cols(
        x_axis.extend(0.0),
        y_axis.extend(0.0),
        z_axis.extend(0.0),
        location.extend(1.0),
    );
    Transform::from_matrix(matrix)
}

impl Default for Scene {
    fn default() -> Self {
        Self::starter()
    }
}

impl Scene {
    /// The scene a new project opens with: cube resting on the
    /// grid, one camera, one sun, one default material. Same
    /// starting point as the reference apps.
    pub fn starter() -> Self {
        let objects = vec![
            SceneObject {
                id: ObjectId(0),
                name: "Cube".to_string(),
                kind: ObjectKind::Mesh(PrimitiveKind::Cube),
                transform: Transform::at(Vec3::new(0.0, 0.0, 1.0)),
                visible: true,
                parent: None,
                edited_mesh: None,
                modifiers: Vec::new(),
                material_slots: vec![MaterialId(0)],
                light: None,
                camera: None,
                armature: None,
                shape_keys: Vec::new(),
                vertex_groups: Vec::new(),
                armature_binding: None,
                curve: None,
                text: None,
                geometry_nodes: None,
                uv_map: None,
                uv_seams: SeamEdges::new(),
                vertex_colors: None,
                constraints: Vec::new(),
            },
            SceneObject {
                id: ObjectId(1),
                name: "Camera".to_string(),
                kind: ObjectKind::Camera,
                transform: camera_transform_at(Vec3::new(7.0, -7.0, 5.0), Vec3::new(0.0, 0.0, 1.0)),
                visible: true,
                parent: None,
                edited_mesh: None,
                modifiers: Vec::new(),
                material_slots: Vec::new(),
                light: None,
                camera: Some(CameraSettings::default()),
                armature: None,
                shape_keys: Vec::new(),
                vertex_groups: Vec::new(),
                armature_binding: None,
                curve: None,
                text: None,
                geometry_nodes: None,
                uv_map: None,
                uv_seams: SeamEdges::new(),
                vertex_colors: None,
                constraints: Vec::new(),
            },
            SceneObject {
                id: ObjectId(2),
                name: "Sun Light".to_string(),
                kind: ObjectKind::Light(LightKind::Sun),
                transform: sun_transform(Vec3::new(4.0, -3.0, 8.0)),
                visible: true,
                parent: None,
                edited_mesh: None,
                modifiers: Vec::new(),
                material_slots: Vec::new(),
                light: Some(Light::default_for(LightKind::Sun)),
                camera: None,
                armature: None,
                shape_keys: Vec::new(),
                vertex_groups: Vec::new(),
                armature_binding: None,
                curve: None,
                text: None,
                geometry_nodes: None,
                uv_map: None,
                uv_seams: SeamEdges::new(),
                vertex_colors: None,
                constraints: Vec::new(),
            },
        ];
        Self {
            selected: Some(ObjectId(0)),
            animation: Animation::default(),
            objects,
            materials: vec![Material::default_gray(MaterialId(0))],
            next_id: 3,
            next_material_id: 1,
        }
    }

    /// Rebuild a scene from loaded parts (project files). `next_id`
    /// is raised past the largest existing ID if needed so new
    /// objects can never collide with loaded ones.
    pub fn from_parts(
        objects: Vec<SceneObject>,
        materials: Vec<Material>,
        animation: Animation,
        selected: Option<ObjectId>,
        next_id: u32,
        next_material_id: u32,
    ) -> Self {
        let floor = objects
            .iter()
            .map(|o| o.id.0.saturating_add(1))
            .max()
            .unwrap_or(0);
        let material_floor = materials
            .iter()
            .map(|m| m.id.0.saturating_add(1))
            .max()
            .unwrap_or(0);
        Self {
            objects,
            materials,
            animation,
            selected,
            next_id: next_id.max(floor),
            next_material_id: next_material_id.max(material_floor),
        }
    }

    pub fn materials(&self) -> &[Material] {
        &self.materials
    }

    pub fn material(&self, id: MaterialId) -> Option<&Material> {
        self.materials.iter().find(|m| m.id == id)
    }

    pub fn material_mut(&mut self, id: MaterialId) -> Option<&mut Material> {
        self.materials.iter_mut().find(|m| m.id == id)
    }

    /// The ID the next added material will get. Saved in
    /// project files so IDs stay unique across save/load.
    pub fn next_material_id(&self) -> u32 {
        self.next_material_id
    }

    /// Whether `texture` can go on `material` without pushing the
    /// project past its total texture budget (the same budget that
    /// save and load enforce).
    pub fn texture_fits(&self, material: MaterialId, texture: &TextureData) -> bool {
        let others: usize = self
            .materials
            .iter()
            .filter(|m| m.id != material)
            .filter_map(|m| m.texture.as_ref())
            .map(|t| t.rgba.len())
            .sum();
        others + texture.rgba.len() <= MAX_PROJECT_TEXTURE_BYTES
    }

    /// Add a default-gray material with a fresh ID and a unique
    /// name, returning the ID. The caller records history.
    pub fn add_material(&mut self) -> MaterialId {
        let id = MaterialId(self.next_material_id);
        self.next_material_id += 1;
        let mut material = Material::default_gray(id);
        material.name = self.unique_material_name("Material");
        self.materials.push(material);
        id
    }

    fn unique_material_name(&self, base: &str) -> String {
        if !self.materials.iter().any(|m| m.name == base) {
            return base.to_string();
        }
        let mut n = 2;
        loop {
            let candidate = format!("{base} {n}");
            if !self.materials.iter().any(|m| m.name == candidate) {
                return candidate;
            }
            n += 1;
        }
    }

    /// How many object slots reference a material.
    pub fn material_use_count(&self, id: MaterialId) -> usize {
        self.objects
            .iter()
            .flat_map(|o| o.material_slots.iter())
            .filter(|slot| **slot == id)
            .count()
    }

    /// Remove a material from the library. Refused (false) when
    /// it is the last material or any object slot still uses it:
    /// slots must never dangle.
    pub fn remove_material(&mut self, id: MaterialId) -> bool {
        if self.materials.len() <= 1 || self.material_use_count(id) > 0 {
            return false;
        }
        let before = self.materials.len();
        self.materials.retain(|m| m.id != id);
        self.materials.len() != before
    }

    /// Point one slot of a mesh at a library material.
    pub fn set_slot_material(
        &mut self,
        object: ObjectId,
        slot: usize,
        material: MaterialId,
    ) -> bool {
        if self.material(material).is_none() {
            return false;
        }
        match self.get_mut(object) {
            Some(object) if object.has_geometry() && slot < object.material_slots.len() => {
                object.material_slots[slot] = material;
                true
            }
            _ => false,
        }
    }

    /// Append a slot to a mesh, returning its index.
    pub fn add_material_slot(&mut self, object: ObjectId, material: MaterialId) -> Option<usize> {
        self.material(material)?;
        let object = self.get_mut(object)?;
        if !object.has_geometry() || object.material_slots.len() >= MAX_MATERIAL_SLOTS {
            return None;
        }
        object.material_slots.push(material);
        Some(object.material_slots.len() - 1)
    }

    /// Remove one slot from a mesh, remapping face material
    /// indices: faces on the removed slot fall back to slot 0,
    /// faces past it shift down. Refused for the last slot.
    pub fn remove_material_slot(&mut self, object: ObjectId, slot: usize) -> bool {
        let Some(object) = self.get_mut(object) else {
            return false;
        };
        if !object.has_geometry()
            || object.material_slots.len() <= 1
            || slot >= object.material_slots.len()
        {
            return false;
        }
        object.material_slots.remove(slot);
        if let Some(mesh) = object.edited_mesh.as_mut().map(Arc::make_mut) {
            for face_slot in &mut mesh.face_materials {
                let index = *face_slot as usize;
                *face_slot = if index == slot {
                    0
                } else if index > slot {
                    (index - 1) as u16
                } else {
                    *face_slot
                };
            }
            mesh.normalize_face_materials();
        }
        true
    }

    /// The ID the next added object will get. Saved in project
    /// files so IDs stay unique across save/load.
    pub fn next_id(&self) -> u32 {
        self.next_id
    }

    /// Replace this scene with an undo/redo snapshot without ever
    /// rewinding the ID counter. A snapshot taken before an "add"
    /// carries the older, smaller `next_id`; restoring it verbatim
    /// would hand the undone object's ID to the next added object,
    /// breaking the never-reuse rule undo snapshots and save files
    /// rely on. The counter therefore only moves forward: it keeps
    /// the larger of the live and snapshot values (and stays past
    /// every snapshot object ID).
    pub fn restore_snapshot(&mut self, snapshot: Scene) {
        let floor = snapshot
            .objects
            .iter()
            .map(|o| o.id.0.saturating_add(1))
            .max()
            .unwrap_or(0);
        let material_floor = snapshot
            .materials
            .iter()
            .map(|m| m.id.0.saturating_add(1))
            .max()
            .unwrap_or(0);
        let next_id = self.next_id.max(snapshot.next_id).max(floor);
        let next_material_id = self
            .next_material_id
            .max(snapshot.next_material_id)
            .max(material_floor);
        *self = snapshot;
        self.next_id = next_id;
        self.next_material_id = next_material_id;
    }

    pub fn objects(&self) -> &[SceneObject] {
        &self.objects
    }

    pub fn objects_mut(&mut self) -> &mut [SceneObject] {
        &mut self.objects
    }

    pub fn get(&self, id: ObjectId) -> Option<&SceneObject> {
        self.objects.iter().find(|o| o.id == id)
    }

    pub fn get_mut(&mut self, id: ObjectId) -> Option<&mut SceneObject> {
        self.objects.iter_mut().find(|o| o.id == id)
    }

    pub fn selected_object(&self) -> Option<&SceneObject> {
        self.selected.and_then(|id| self.get(id))
    }

    /// Every light object, in scene order. Visibility and the
    /// renderer's light cap are the caller's concern.
    pub fn lights(&self) -> impl Iterator<Item = &SceneObject> {
        self.objects.iter().filter(|o| o.is_light())
    }

    /// Every camera object, in scene order. The first visible
    /// one is the render camera when none is selected.
    pub fn cameras(&self) -> impl Iterator<Item = &SceneObject> {
        self.objects.iter().filter(|o| o.is_camera())
    }

    /// The camera a render should use: the selected camera if
    /// one is selected, else the first effectively-visible
    /// camera, else `None` (the caller uses the viewport
    /// camera). Selection wins even when hidden — the user
    /// pointed at that camera on purpose.
    pub fn render_camera(&self) -> Option<ObjectId> {
        if let Some(object) = self.selected_object() {
            if object.is_camera() {
                return Some(object.id);
            }
        }
        self.cameras()
            .find(|object| self.effectively_visible(object.id))
            .map(|object| object.id)
    }

    /// World rotation as a quaternion, composing the parent
    /// chain's rotations only (scales ignored, so a light under
    /// a scaled parent still points where its rotation says).
    pub fn world_rotation(&self, id: ObjectId) -> Quat {
        // From the constrained world matrix, so a Track To /
        // Copy Rotation light or camera points where it draws.
        let (_, rotation, _) = self.world_matrix(id).to_scale_rotation_translation();
        rotation
    }

    /// World position and shine direction of a light: the
    /// direction is local -Z rotated into world space, like
    /// desktop editors. `None` for non-lights and missing objects.
    pub fn light_world(&self, id: ObjectId) -> Option<(Vec3, Vec3)> {
        self.light_world_at(id, None)
    }

    /// [`Scene::light_world`] evaluated at an animation frame,
    /// so a keyed light actually moves its light in playback.
    pub fn light_world_at(&self, id: ObjectId, frame: Option<f32>) -> Option<(Vec3, Vec3)> {
        let object = self.get(id)?;
        if !object.is_light() {
            return None;
        }
        let (_, rotation, _) = self
            .world_matrix_at(id, frame)
            .to_scale_rotation_translation();
        let direction = (rotation * Vec3::NEG_Z).normalize_or_zero();
        Some((self.world_location_at(id, frame), direction))
    }

    fn fresh_id(&mut self) -> ObjectId {
        let id = ObjectId(self.next_id);
        self.next_id += 1;
        id
    }

    /// `base`, or `base 2`, `base 3`, ... until the name is free.
    fn unique_name(&self, base: &str) -> String {
        if !self.objects.iter().any(|o| o.name == base) {
            return base.to_string();
        }
        let mut n = 2;
        loop {
            let candidate = format!("{base} {n}");
            if !self.objects.iter().any(|o| o.name == candidate) {
                return candidate;
            }
            n += 1;
        }
    }

    /// Add a primitive resting on the grid at the origin, selected.
    pub fn add_primitive(&mut self, kind: PrimitiveKind) -> ObjectId {
        let id = self.fresh_id();
        let name = self.unique_name(kind.label());
        // New meshes start on the first library material.
        let material = self
            .materials
            .first()
            .map(|m| m.id)
            .unwrap_or(MaterialId(0));
        self.objects.push(SceneObject {
            id,
            name,
            kind: ObjectKind::Mesh(kind),
            transform: Transform::at(Vec3::new(0.0, 0.0, kind.half_extents().z)),
            visible: true,
            parent: None,
            edited_mesh: None,
            modifiers: Vec::new(),
            material_slots: vec![material],
            light: None,
            camera: None,
            armature: None,
            shape_keys: Vec::new(),
            vertex_groups: Vec::new(),
            armature_binding: None,
            curve: None,
            text: None,
            geometry_nodes: None,
            uv_map: None,
            uv_seams: SeamEdges::new(),
            vertex_colors: None,
            constraints: Vec::new(),
        });
        self.selected = Some(id);
        id
    }

    /// Add a light above the grid, selected. Sun gets the
    /// starter direction; spot points straight down (rotation
    /// zero aims local -Z at the floor); point direction does
    /// not matter until it is switched to spot/sun later.
    pub fn add_light(&mut self, kind: LightKind) -> ObjectId {
        let id = self.fresh_id();
        let name = self.unique_name(kind.label());
        let transform = match kind {
            LightKind::Sun => sun_transform(Vec3::new(4.0, -3.0, 8.0)),
            LightKind::Point | LightKind::Spot => Transform::at(Vec3::new(0.0, 0.0, 5.0)),
        };
        self.objects.push(SceneObject {
            id,
            name,
            kind: ObjectKind::Light(kind),
            transform,
            visible: true,
            parent: None,
            edited_mesh: None,
            modifiers: Vec::new(),
            material_slots: Vec::new(),
            light: Some(Light::default_for(kind)),
            camera: None,
            armature: None,
            shape_keys: Vec::new(),
            vertex_groups: Vec::new(),
            armature_binding: None,
            curve: None,
            text: None,
            geometry_nodes: None,
            uv_map: None,
            uv_seams: SeamEdges::new(),
            vertex_colors: None,
            constraints: Vec::new(),
        });
        self.selected = Some(id);
        id
    }

    /// Add a camera aimed at the grid center from the starter
    /// viewpoint, selected. Extra cameras step sideways so they
    /// do not stack invisibly inside the first one.
    pub fn add_camera(&mut self) -> ObjectId {
        let id = self.fresh_id();
        let name = self.unique_name("Camera");
        let step = self.cameras().count() as f32;
        let location = Vec3::new(7.0 + step * 1.5, -7.0, 5.0);
        self.objects.push(SceneObject {
            id,
            name,
            kind: ObjectKind::Camera,
            transform: camera_transform_at(location, Vec3::new(0.0, 0.0, 1.0)),
            visible: true,
            parent: None,
            edited_mesh: None,
            modifiers: Vec::new(),
            material_slots: Vec::new(),
            light: None,
            camera: Some(CameraSettings::default()),
            armature: None,
            shape_keys: Vec::new(),
            vertex_groups: Vec::new(),
            armature_binding: None,
            curve: None,
            text: None,
            geometry_nodes: None,
            uv_map: None,
            uv_seams: SeamEdges::new(),
            vertex_colors: None,
            constraints: Vec::new(),
        });
        self.selected = Some(id);
        id
    }

    /// Add an armature with one starter bone at the origin,
    /// selected. Rig mode edits its bones; a mesh binds to it
    /// from the Rig panel.
    pub fn add_armature(&mut self) -> ObjectId {
        let id = self.fresh_id();
        let name = self.unique_name("Armature");
        self.objects.push(SceneObject {
            id,
            name,
            kind: ObjectKind::Armature,
            transform: Transform::default(),
            visible: true,
            parent: None,
            edited_mesh: None,
            modifiers: Vec::new(),
            material_slots: Vec::new(),
            light: None,
            camera: None,
            armature: Some(Armature::starter()),
            shape_keys: Vec::new(),
            vertex_groups: Vec::new(),
            armature_binding: None,
            curve: None,
            text: None,
            geometry_nodes: None,
            uv_map: None,
            uv_seams: SeamEdges::new(),
            vertex_colors: None,
            constraints: Vec::new(),
        });
        self.selected = Some(id);
        id
    }

    pub fn armatures(&self) -> impl Iterator<Item = &SceneObject> {
        self.objects.iter().filter(|o| o.is_armature())
    }

    fn first_material(&self) -> MaterialId {
        self.materials
            .first()
            .map(|m| m.id)
            .unwrap_or(MaterialId(0))
    }

    /// Add a curve preset in the XY plane at z = 1, selected,
    /// on the first library material (slot 0).
    pub fn add_curve(&mut self, preset: CurvePreset) -> ObjectId {
        let id = self.fresh_id();
        let name = self.unique_name(preset.label());
        let material = self.first_material();
        self.objects.push(SceneObject {
            id,
            name,
            kind: ObjectKind::Curve,
            transform: Transform::at(Vec3::new(0.0, 0.0, 1.0)),
            visible: true,
            parent: None,
            edited_mesh: None,
            modifiers: Vec::new(),
            material_slots: vec![material],
            light: None,
            camera: None,
            armature: None,
            shape_keys: Vec::new(),
            vertex_groups: Vec::new(),
            armature_binding: None,
            curve: Some(preset.data()),
            text: None,
            geometry_nodes: None,
            uv_map: None,
            uv_seams: SeamEdges::new(),
            vertex_colors: None,
            constraints: Vec::new(),
        });
        self.selected = Some(id);
        id
    }

    /// Add a text object ("Text", stroke font), selected, on
    /// the first library material. The offset roughly centers
    /// the default word on the origin.
    pub fn add_text(&mut self) -> ObjectId {
        let id = self.fresh_id();
        let name = self.unique_name("Text");
        let material = self.first_material();
        self.objects.push(SceneObject {
            id,
            name,
            kind: ObjectKind::Text,
            transform: Transform::at(Vec3::new(-1.4, -0.5, 1.0)),
            visible: true,
            parent: None,
            edited_mesh: None,
            modifiers: Vec::new(),
            material_slots: vec![material],
            light: None,
            camera: None,
            armature: None,
            shape_keys: Vec::new(),
            vertex_groups: Vec::new(),
            armature_binding: None,
            curve: None,
            text: Some(TextData::default()),
            geometry_nodes: None,
            uv_map: None,
            uv_seams: SeamEdges::new(),
            vertex_colors: None,
            constraints: Vec::new(),
        });
        self.selected = Some(id);
        id
    }

    /// Convert a curve or text object to an editable mesh:
    /// the evaluated geometry becomes the edited mesh and the
    /// curve/text data goes away. The modifier stack stays and
    /// now evaluates over the baked mesh, exactly as it did
    /// over the curve/text evaluation, so the shape on screen
    /// does not change. The primitive kind becomes Cube as a
    /// placeholder (the edited mesh is the real shape; the
    /// kind only names the Roblox Part placeholder). Refused
    /// (false, unchanged) for non-curve/text objects and for
    /// empty geometry (blank text). The caller records undo.
    pub fn convert_to_mesh(&mut self, id: ObjectId) -> bool {
        let Some(object) = self.get(id) else {
            return false;
        };
        if !object.is_curve() && !object.is_text() {
            return false;
        }
        let Some(mesh) = object.base_mesh() else {
            return false;
        };
        if mesh.faces.is_empty() || mesh.validate().is_err() {
            return false;
        }
        let object = self.get_mut(id).expect("object still exists");
        object.kind = ObjectKind::Mesh(PrimitiveKind::Cube);
        if !mesh.vertex_colors.is_empty() && object.vertex_colors.is_none() {
            object.vertex_colors = Some(VertexColors {
                colors: mesh.vertex_colors.clone(),
            });
        }
        if !mesh.uv_corners.is_empty() && object.uv_map.is_none() {
            object.uv_map = Some(Arc::new(UvMap::new(mesh.uv_corners.clone())));
        }
        let mut mesh = mesh;
        mesh.vertex_colors.clear();
        mesh.uv_corners.clear();
        object.edited_mesh = Some(Arc::new(mesh));
        object.curve = None;
        object.text = None;
        true
    }

    /// Root first, then descendants in scene order (depth-first).
    /// Empty if `root` does not exist.
    pub fn subtree_ids(&self, root: ObjectId) -> Vec<ObjectId> {
        let mut out = Vec::new();
        if self.get(root).is_some() {
            self.collect_subtree(root, &mut out);
        }
        out
    }

    fn collect_subtree(&self, id: ObjectId, out: &mut Vec<ObjectId>) {
        if out.contains(&id) {
            return; // cycle guard for hand-edited project files
        }
        out.push(id);
        for child in self.objects.iter().filter(|o| o.parent == Some(id)) {
            self.collect_subtree(child.id, out);
        }
    }

    /// Ancestor count: 0 at the root. Used for outliner indent.
    pub fn depth(&self, id: ObjectId) -> usize {
        let mut depth = 0;
        let mut seen = HashSet::new();
        let mut current = self.get(id).and_then(|o| o.parent);
        while let Some(parent) = current {
            if !seen.insert(parent) {
                break;
            }
            depth += 1;
            current = self.get(parent).and_then(|o| o.parent);
        }
        depth
    }

    /// Copy an object and its whole subtree with fresh IDs.
    /// The copy keeps the original's parent and transforms, is
    /// named `"<name> copy"` (uniquified), and becomes the
    /// selection. Material slots copy by reference (shared
    /// library materials, like desktop editors), and animation
    /// tracks copy onto the fresh IDs so a duplicated bounce
    /// still bounces.
    pub fn duplicate(&mut self, id: ObjectId) -> Option<ObjectId> {
        let root_name = {
            let root = self.get(id)?;
            self.unique_name(&format!("{} copy", root.name))
        };
        let subtree = self.subtree_ids(id);
        // Snapshot sources first: pushing copies must not feed the
        // iteration, and children need their parent's new ID.
        let sources: Vec<SceneObject> = subtree
            .iter()
            .filter_map(|old| self.get(*old).cloned())
            .collect();
        let mut id_map: Vec<(ObjectId, ObjectId)> = Vec::new();
        let mut new_root = None;
        for mut copy in sources {
            let old_id = copy.id;
            copy.id = self.fresh_id();
            if old_id == id {
                copy.name = root_name.clone();
                new_root = Some(copy.id);
                // parent stays the original root's parent
            } else if let Some(old_parent) = copy.parent {
                copy.parent = id_map
                    .iter()
                    .find(|(old, _)| *old == old_parent)
                    .map(|(_, new)| *new)
                    .or(copy.parent);
            }
            id_map.push((old_id, copy.id));
            self.objects.push(copy);
        }
        // A bound mesh duplicated with its armature (same
        // subtree) binds to the copy; duplicated alone it
        // keeps binding to the original armature.
        for object in &mut self.objects {
            if let Some(binding) = &mut object.armature_binding {
                if let Some((_, new_armature)) =
                    id_map.iter().find(|(old, _)| *old == binding.armature)
                {
                    // Only remap copies, never the originals:
                    // originals are not in id_map's new side.
                    if id_map.iter().any(|(_, new)| *new == object.id) {
                        binding.armature = *new_armature;
                    }
                }
            }
        }
        // Constraint / IK targets inside the copied subtree
        // retarget to the copies; outside targets stay shared.
        let remap = |target: Option<ObjectId>| {
            target.map(|id| {
                id_map
                    .iter()
                    .find(|(old, _)| *old == id)
                    .map(|(_, new)| *new)
                    .unwrap_or(id)
            })
        };
        for object in &mut self.objects {
            if !id_map.iter().any(|(_, new)| *new == object.id) {
                continue;
            }
            for constraint in &mut object.constraints {
                constraint.target = remap(constraint.target);
            }
            if let Some(armature) = &mut object.armature {
                for bone in &mut armature.bones {
                    if let Some(ik) = &mut bone.ik {
                        ik.target = remap(ik.target);
                    }
                }
            }
        }
        for (old_id, new_id) in id_map {
            self.animation.copy_track(old_id, new_id);
        }
        self.selected = new_root;
        new_root
    }

    /// Delete an object and its subtree, with their animation
    /// tracks. Cameras and lights are ordinary objects: deleting
    /// the last camera is fine (render falls back to the
    /// viewport camera), and deleting every light leaves the
    /// ambient-plus-blob-shadow fallback.
    pub fn delete(&mut self, id: ObjectId) -> bool {
        if self.get(id).is_none() {
            return false;
        }
        let doomed: HashSet<ObjectId> = self.subtree_ids(id).into_iter().collect();
        self.objects.retain(|o| !doomed.contains(&o.id));
        // Bindings to a deleted armature clear; vertex groups
        // keep their weights for a future rebind.
        for object in &mut self.objects {
            if object
                .armature_binding
                .is_some_and(|binding| doomed.contains(&binding.armature))
            {
                object.armature_binding = None;
            }
        }
        for object in &mut self.objects {
            for constraint in &mut object.constraints {
                if constraint.target.is_some_and(|t| doomed.contains(&t)) {
                    constraint.target = None;
                }
            }
            if let Some(armature) = &mut object.armature {
                for bone in &mut armature.bones {
                    if let Some(ik) = &mut bone.ik {
                        if ik.target.is_some_and(|t| doomed.contains(&t)) {
                            ik.target = None;
                        }
                    }
                }
            }
        }
        let live: Vec<ObjectId> = self.objects.iter().map(|o| o.id).collect();
        self.animation.retain_objects(&live);
        if self.selected.is_some_and(|sel| doomed.contains(&sel)) {
            self.selected = None;
        }
        true
    }

    /// The object's local transform at an animation frame:
    /// keyed channels from its track, the rest authored.
    /// `None` frame is the authored (base) transform — what
    /// Edit and Sculpt always work on.
    pub fn transform_at(&self, id: ObjectId, frame: Option<f32>) -> Option<Transform> {
        let object = self.get(id)?;
        Some(match frame {
            Some(frame) => self.animation.evaluate(id, frame, object.transform),
            None => object.transform,
        })
    }

    pub fn world_matrix(&self, id: ObjectId) -> Mat4 {
        self.world_matrix_at(id, None)
    }

    /// World matrix with every ancestor evaluated at `frame`
    /// (a keyed parent carries its children, keyed or not).
    pub fn world_matrix_at(&self, id: ObjectId, frame: Option<f32>) -> Mat4 {
        self.world_matrix_depth(id, frame, 0)
    }

    /// World matrix with constraints: each object's local
    /// (animation-evaluated) transform composes onto its
    /// parent's constrained world, then its constraint stack
    /// applies in world space (target snapshots filled from
    /// the targets' constrained worlds). `depth` bounds
    /// constraint cycles (A tracks B, B tracks A): past the
    /// cap constraints stop applying instead of recursing
    /// forever, and a self-target never applies.
    fn world_matrix_depth(&self, id: ObjectId, frame: Option<f32>, depth: usize) -> Mat4 {
        let mut chain: Vec<&SceneObject> = Vec::new();
        let mut seen = HashSet::new();
        let mut current = Some(id);
        while let Some(current_id) = current {
            if !seen.insert(current_id) {
                break;
            }
            match self.get(current_id) {
                Some(object) => {
                    chain.push(object);
                    current = object.parent;
                }
                None => break,
            }
        }
        let mut world = Mat4::IDENTITY;
        for object in chain.iter().rev() {
            let local = match frame {
                Some(frame) => self.animation.evaluate(object.id, frame, object.transform),
                None => object.transform,
            };
            world *= local.matrix();
            if !object.constraints.is_empty() && depth < 8 {
                let mut stack: Vec<Constraint> = Vec::with_capacity(object.constraints.len());
                for stored in &object.constraints {
                    let constraint = match stored.target {
                        Some(target) if target != object.id && self.get(target).is_some() => {
                            let target_world = self.world_matrix_depth(target, frame, depth + 1);
                            stored.with_target_snapshot(Transform::from_matrix(target_world))
                        }
                        // Unassigned/missing/self target: copy and
                        // track constraints do nothing (their
                        // snapshot is stale); limits still apply.
                        _ if stored.needs_target() => continue,
                        _ => stored.constraint,
                    };
                    stack.push(constraint);
                }
                if !stack.is_empty() {
                    let evaluated = evaluate_constraints(&stack, Transform::from_matrix(world));
                    // Keep the composed scale: constraints move
                    // location/rotation only, and decomposing a
                    // sheared parent would lose shear silently.
                    // Rebuild from evaluated loc/rot + prior scale
                    // only when rotation/location actually changed
                    // is over-engineering; shear under a constrained
                    // object is documented as dropped.
                    world = evaluated.matrix();
                }
            }
        }
        world
    }

    pub fn world_location(&self, id: ObjectId) -> Vec3 {
        self.world_location_at(id, None)
    }

    pub fn world_location_at(&self, id: ObjectId, frame: Option<f32>) -> Vec3 {
        self.world_matrix_at(id, frame).transform_point3(Vec3::ZERO)
    }

    /// World axis-aligned bounds `(center, half_extents)` of a
    /// mesh object, correct under rotation and non-uniform scale.
    /// None for fixtures and missing objects.
    pub fn world_aabb(&self, id: ObjectId) -> Option<(Vec3, Vec3)> {
        let (center, half) = self.get(id)?.local_bounds()?;
        let model = self.world_matrix(id);
        let (_, world_half) = world_aabb_from_model(model, half);
        Some((model.transform_point3(center), world_half))
    }

    /// Convert a mesh object to an editable mesh (first entry
    /// into edit mode) and return it for editing. A pristine
    /// primitive becomes its [`EditMesh`] form; an already
    /// edited object returns its mesh unchanged. `None` for
    /// fixtures and missing objects. Converting is a scene
    /// change the caller records in history like any edit.
    pub fn ensure_editable(&mut self, id: ObjectId) -> Option<&mut EditMesh> {
        let object = self.get_mut(id)?;
        let kind = object.primitive()?;
        Some(Arc::make_mut(object.edited_mesh.get_or_insert_with(|| {
            Arc::new(EditMesh::from_primitive(kind))
        })))
    }

    /// Replace an object's edited mesh, validating it first. A
    /// rejected mesh leaves the object unchanged.
    pub fn set_edited_mesh(&mut self, id: ObjectId, mesh: EditMesh) -> Result<(), EditError> {
        mesh.validate()?;
        match self.get_mut(id) {
            Some(object) if object.is_mesh() => {
                let vertex_count = mesh.vertices.len();
                object.edited_mesh = Some(Arc::new(mesh));
                for key in &mut object.shape_keys {
                    key.resize(vertex_count);
                }
                for group in &mut object.vertex_groups {
                    group.resize(vertex_count);
                }
                Ok(())
            }
            _ => Err(EditError::Unsupported(
                "only mesh objects can hold an edited mesh".to_string(),
            )),
        }
    }

    /// Drop the edited mesh, returning the object to its pristine
    /// primitive. The modifier stack is kept and now evaluates
    /// over the primitive. False for fixtures/missing objects.
    pub fn clear_edited_mesh(&mut self, id: ObjectId) -> bool {
        match self.get_mut(id) {
            Some(object) if object.is_mesh() => {
                object.edited_mesh = None;
                true
            }
            _ => false,
        }
    }

    /// Bake the modifier stack into the edited mesh and clear
    /// the stack. Returns false when there was nothing to apply
    /// (no modifiers, fixture, missing object); an evaluation
    /// error leaves the object unchanged.
    pub fn apply_modifiers(&mut self, id: ObjectId) -> Result<bool, EditError> {
        let Some(object) = self.get(id) else {
            return Ok(false);
        };
        if !object.has_geometry() || object.modifiers.is_empty() {
            return Ok(false);
        }
        let evaluated = object
            .evaluated_mesh()
            .expect("geometry object has a base mesh")?;
        let vertex_count = evaluated.vertices.len();
        let object = self.get_mut(id).expect("object still exists");
        if object.is_curve() || object.is_text() {
            // Baking a curve/text stack converts it to a mesh,
            // same placeholder-kind rule as convert_to_mesh.
            object.kind = ObjectKind::Mesh(PrimitiveKind::Cube);
            object.curve = None;
            object.text = None;
        }
        object.edited_mesh = Some(Arc::new(evaluated));
        object.modifiers.clear();
        // Shape deltas and weights were parallel to the old
        // base; resize to the baked base (new vertices start
        // undeformed). The UI warns before applying.
        for key in &mut object.shape_keys {
            key.resize(vertex_count);
        }
        for group in &mut object.vertex_groups {
            group.resize(vertex_count);
        }
        Ok(true)
    }

    /// Visible and every ancestor visible. Hidden parents hide
    /// their whole subtree (rendering, picking and export).
    pub fn effectively_visible(&self, id: ObjectId) -> bool {
        let mut seen = HashSet::new();
        let mut current = Some(id);
        while let Some(current_id) = current {
            if !seen.insert(current_id) {
                return false;
            }
            match self.get(current_id) {
                Some(object) if object.visible => current = object.parent,
                _ => return false,
            }
        }
        true
    }

    /// Every effectively-visible geometry object (mesh, curve,
    /// text) with its world matrix, in
    /// one tree walk. The frame loop uses this instead of calling
    /// `effectively_visible` + `world_matrix` per object, which
    /// re-walked the parent chain (with fresh HashSet/Vec
    /// allocations) for every object every frame.
    pub fn visible_mesh_world_matrices(&self) -> Vec<(ObjectId, Option<PrimitiveKind>, Mat4)> {
        self.visible_mesh_world_matrices_at(None)
    }

    /// [`Scene::visible_mesh_world_matrices`] evaluated at an
    /// animation frame (the timeline preview / playback path).
    pub fn visible_mesh_world_matrices_at(
        &self,
        frame: Option<f32>,
    ) -> Vec<(ObjectId, Option<PrimitiveKind>, Mat4)> {
        let mut children: HashMap<Option<ObjectId>, Vec<&SceneObject>> = HashMap::new();
        for object in &self.objects {
            children.entry(object.parent).or_default().push(object);
        }
        let mut out = Vec::new();
        let mut visited: HashSet<ObjectId> = HashSet::new();
        // Stack of (object, parent world matrix, ancestors visible).
        let mut stack: Vec<(&SceneObject, Mat4, bool)> = children
            .get(&None)
            .map(|roots| {
                roots
                    .iter()
                    .rev()
                    .map(|o| (*o, Mat4::IDENTITY, true))
                    .collect()
            })
            .unwrap_or_default();
        while let Some((object, parent_world, ancestors_visible)) = stack.pop() {
            if !visited.insert(object.id) {
                continue;
            }
            let local = match frame {
                Some(frame) => self.animation.evaluate(object.id, frame, object.transform),
                None => object.transform,
            };
            let world = parent_world * local.matrix();
            let visible = ancestors_visible && object.visible;
            if visible && object.has_geometry() {
                // Kind is Some only for meshes; curve/text
                // always draw their evaluated mesh.
                out.push((object.id, object.primitive(), world));
            }
            if let Some(kids) = children.get(&Some(object.id)) {
                for kid in kids.iter().rev() {
                    stack.push((kid, world, visible));
                }
            }
        }
        out
    }

    /// Reparent (or unparent with `None`) keeping the world
    /// transform, so the object does not jump on screen. Only
    /// geometry objects and armatures can be parents; meshes,
    /// curves, text, lights, and cameras can
    /// all be children. Rejects self-parenting and cycles. Also
    /// rejects a parent whose world matrix is singular (a zero or
    /// near-zero scale axis in its chain): keeping the world
    /// transform would need its inverse, and a singular inverse
    /// would write NaN/inf into the child's local transform. A
    /// rejection changes nothing.
    pub fn set_parent(&mut self, id: ObjectId, parent: Option<ObjectId>) -> bool {
        if self.get(id).is_none() {
            return false;
        }
        if let Some(parent_id) = parent {
            match self.get(parent_id) {
                Some(object)
                    if object.has_geometry() || object.is_armature() || object.is_empty() => {}
                _ => return false,
            }
            if self.subtree_ids(id).contains(&parent_id) {
                return false; // self or cycle
            }
        }
        let world = self.world_matrix(id);
        let local = match parent {
            Some(parent_id) => {
                let parent_world = self.world_matrix(parent_id);
                if !matrix_invertible(parent_world) {
                    return false;
                }
                parent_world.inverse() * world
            }
            None => world,
        };
        let transform = Transform::from_matrix(local);
        if !transform_finite(&transform) {
            return false;
        }
        if let Some(object) = self.get_mut(id) {
            object.parent = parent;
            object.transform = transform;
        }
        true
    }

    /// Move an object to a world position, keeping rotation/scale
    /// and its parent. Dragging in the viewport uses this. A
    /// singular parent world matrix (zero scale in the chain) has
    /// no usable inverse, so the move is dropped instead of
    /// writing a NaN location.
    pub fn set_world_location(&mut self, id: ObjectId, location: Vec3) {
        self.set_world_location_at(id, location, None);
    }

    /// [`Scene::set_world_location`] against the parent's
    /// evaluated pose at `frame`: posing a child of a keyed
    /// parent in the timeline writes the local location that
    /// puts it where the finger dragged it *at that frame*.
    pub fn set_world_location_at(&mut self, id: ObjectId, location: Vec3, frame: Option<f32>) {
        if !location.is_finite() {
            return;
        }
        let parent = match self.get(id) {
            Some(object) => object.parent,
            None => return,
        };
        let local = match parent {
            Some(parent_id) => {
                let parent_world = self.world_matrix_at(parent_id, frame);
                if !matrix_invertible(parent_world) {
                    return;
                }
                parent_world.inverse().transform_point3(location)
            }
            None => location,
        };
        if !local.is_finite() {
            return;
        }
        if let Some(object) = self.get_mut(id) {
            object.transform.location = local;
        }
    }

    // -- rigging + shape keys (Phase 5) ------------------------

    /// Resize shape deltas and group weights to the current
    /// base vertex count after a topology edit. New vertices
    /// start undeformed/unweighted.
    pub fn sync_rig_vertex_counts(&mut self, id: ObjectId) {
        let Some(object) = self.get_mut(id) else {
            return;
        };
        let Some(base) = object.base_mesh() else {
            return;
        };
        let count = base.vertices.len();
        for key in &mut object.shape_keys {
            key.resize(count);
        }
        for group in &mut object.vertex_groups {
            group.resize(count);
        }
        if let Some(colors) = &mut object.vertex_colors {
            colors.resize(count, [1.0; 4]);
        }
        // Topology edits can renumber faces/vertices. Authored
        // UVs and seams are parallel to the old topology, so a
        // stale map must clear instead of making save fail or
        // silently applying to unrelated faces.
        let uv_stale = object
            .uv_map
            .as_ref()
            .is_some_and(|uv| uv.validate(&base).is_err());
        if uv_stale {
            object.uv_map = None;
        }
        if object.uv_seams.validate(&base).is_err() {
            object.uv_seams.clear();
        }
    }

    /// Bind a mesh to an armature: captures both world
    /// matrices and auto-creates one vertex group per bone
    /// (existing groups for a bone keep their weights).
    /// Rebinding recaptures the matrices. False when either
    /// object is the wrong kind.
    pub fn bind_mesh_to_armature(&mut self, mesh: ObjectId, armature: ObjectId) -> bool {
        let bones: Vec<(BoneId, String)> = match self.get(armature) {
            Some(object) if object.is_armature() => object
                .armature
                .as_ref()
                .map(|armature| {
                    armature
                        .bones
                        .iter()
                        .map(|bone| (bone.id, bone.name.clone()))
                        .collect()
                })
                .unwrap_or_default(),
            _ => return false,
        };
        if self.get(mesh).is_none_or(|object| !object.is_mesh()) {
            return false;
        }
        let bind_mesh_world = self.world_matrix(mesh);
        let bind_armature_world = self.world_matrix(armature);
        let vertex_count = self
            .get(mesh)
            .and_then(|object| object.base_mesh())
            .map(|base| base.vertices.len())
            .unwrap_or(0);
        let object = self.get_mut(mesh).expect("checked above");
        for (bone_id, bone_name) in bones {
            if let Some(group) = object
                .vertex_groups
                .iter_mut()
                .find(|group| group.bone == Some(bone_id))
            {
                group.name = bone_name;
                group.resize(vertex_count);
            } else if object.vertex_groups.len() < MAX_VERTEX_GROUPS {
                object
                    .vertex_groups
                    .push(VertexGroup::new(bone_name, Some(bone_id), vertex_count));
            }
        }
        object.armature_binding = Some(ArmatureBinding {
            armature,
            bind_mesh_world,
            bind_armature_world,
        });
        true
    }

    pub fn unbind_mesh(&mut self, mesh: ObjectId) -> bool {
        match self.get_mut(mesh) {
            Some(object) if object.armature_binding.is_some() => {
                object.armature_binding = None;
                true
            }
            _ => false,
        }
    }

    /// Add a shape key with zero deltas; returns its index.
    /// Names uniquify. `None` past the cap or for non-meshes.
    pub fn add_shape_key(&mut self, mesh: ObjectId, name: &str) -> Option<usize> {
        let object = self.get_mut(mesh)?;
        if !object.is_mesh() || object.shape_keys.len() >= MAX_SHAPE_KEYS {
            return None;
        }
        let vertex_count = object
            .base_mesh()
            .map(|base| base.vertices.len())
            .unwrap_or(0);
        let mut unique = name.trim().to_string();
        if unique.is_empty() {
            unique = "Key".to_string();
        }
        if object.shape_keys.iter().any(|key| key.name == unique) {
            let mut n = 2;
            loop {
                let candidate = format!("{unique} {n}");
                if !object.shape_keys.iter().any(|key| key.name == candidate) {
                    unique = candidate;
                    break;
                }
                n += 1;
            }
        }
        object.shape_keys.push(ShapeKey::new(unique, vertex_count));
        Some(object.shape_keys.len() - 1)
    }

    pub fn remove_shape_key(&mut self, mesh: ObjectId, index: usize) -> bool {
        let Some(object) = self.get_mut(mesh) else {
            return false;
        };
        if index >= object.shape_keys.len() {
            return false;
        }
        let removed = object.shape_keys.remove(index);
        self.animation
            .shape_tracks
            .retain(|track| !(track.object == mesh && track.key_name == removed.name));
        true
    }

    /// Rename a shape key, carrying its animation track.
    pub fn rename_shape_key(&mut self, mesh: ObjectId, index: usize, name: &str) -> bool {
        let name = name.trim();
        if name.is_empty() {
            return false;
        }
        let Some(object) = self.get_mut(mesh) else {
            return false;
        };
        if index >= object.shape_keys.len()
            || object
                .shape_keys
                .iter()
                .enumerate()
                .any(|(i, key)| i != index && key.name == name)
        {
            return false;
        }
        let old = std::mem::replace(&mut object.shape_keys[index].name, name.to_string());
        for track in &mut self.animation.shape_tracks {
            if track.object == mesh && track.key_name == old {
                track.key_name = name.to_string();
            }
        }
        true
    }

    /// Assign `weight` (0..=1) to `vertices` in the group for
    /// `bone`, creating the group when missing. This is the
    /// weight-paint-lite assign: exact selection, exact value,
    /// no brush falloff to guess at on a phone.
    pub fn assign_vertex_weights(
        &mut self,
        mesh: ObjectId,
        bone: BoneId,
        bone_name: &str,
        vertices: &[u32],
        weight: f32,
    ) -> bool {
        let Some(object) = self.get_mut(mesh) else {
            return false;
        };
        if !object.is_mesh() {
            return false;
        }
        let vertex_count = object
            .base_mesh()
            .map(|base| base.vertices.len())
            .unwrap_or(0);
        if !object
            .vertex_groups
            .iter()
            .any(|group| group.bone == Some(bone))
        {
            if object.vertex_groups.len() >= MAX_VERTEX_GROUPS {
                return false;
            }
            object.vertex_groups.push(VertexGroup::new(
                bone_name.to_string(),
                Some(bone),
                vertex_count,
            ));
        }
        let group = object
            .vertex_groups
            .iter_mut()
            .find(|group| group.bone == Some(bone))
            .expect("just ensured");
        group.resize(vertex_count);
        for &vertex in vertices {
            if let Some(slot) = group.weights.get_mut(vertex as usize) {
                *slot = weight.clamp(0.0, 1.0);
            }
        }
        true
    }

    /// Normalize every vertex's weights across groups to sum
    /// to 1 (unweighted vertices stay unweighted).
    pub fn normalize_vertex_weights(&mut self, mesh: ObjectId) -> bool {
        let Some(object) = self.get_mut(mesh) else {
            return false;
        };
        if !object.is_mesh() {
            return false;
        }
        let vertex_count = object
            .base_mesh()
            .map(|base| base.vertices.len())
            .unwrap_or(0);
        for group in &mut object.vertex_groups {
            group.resize(vertex_count);
        }
        normalize_all_weights(&mut object.vertex_groups, vertex_count);
        true
    }

    /// Bone pose rotation at `frame` (authored when `None` or
    /// unkeyed), with two-bone IK applied: a bone carrying IK
    /// settings and its parent form the chain, solved in
    /// armature-local space toward the target object's
    /// constrained world position. Influence blends from the
    /// authored/keyed pose. Ancestors above the chain use
    /// their authored/keyed pose (a second IK chain above is
    /// not composed — documented limit). Stretch only changes
    /// the solver's reach; pose is rotation-only, so bone
    /// lengths never scale.
    pub fn bone_pose_deg(&self, armature: ObjectId, bone: BoneId, frame: Option<f32>) -> Vec3 {
        let authored = self.authored_bone_pose_deg(armature, bone, frame);
        let Some(ik_deg) = self.ik_pose_deg(armature, bone, frame) else {
            return authored;
        };
        let influence = self
            .get(armature)
            .and_then(|o| o.armature.as_ref())
            .and_then(|a| a.bone(bone))
            .and_then(|b| b.ik)
            .map(|ik| ik.influence.clamp(0.0, 1.0))
            .unwrap_or(0.0);
        // Parent of an IK end bone is posed by the same solve;
        // its influence is the end bone's.
        let influence = if influence > 0.0 {
            influence
        } else {
            self.ik_influence_for_parent(armature, bone)
        };
        if influence <= 0.0 {
            return authored;
        }
        let blended = crate::rig::euler_deg_quat(authored)
            .slerp(crate::rig::euler_deg_quat(ik_deg), influence)
            .normalize();
        crate::rig::quat_euler_deg(blended)
    }

    fn authored_bone_pose_deg(&self, armature: ObjectId, bone: BoneId, frame: Option<f32>) -> Vec3 {
        let authored = self
            .get(armature)
            .and_then(|object| object.armature.as_ref())
            .and_then(|armature| armature.bone(bone))
            .map(|bone| bone.pose_rotation_deg)
            .unwrap_or(Vec3::ZERO);
        match frame {
            Some(frame) => self
                .animation
                .evaluate_bone(armature, bone, frame, authored),
            None => authored,
        }
    }

    fn ik_influence_for_parent(&self, armature: ObjectId, bone: BoneId) -> f32 {
        let Some(arm) = self.get(armature).and_then(|o| o.armature.as_ref()) else {
            return 0.0;
        };
        arm.bones
            .iter()
            .find(|b| b.parent == Some(bone) && b.ik.is_some_and(|ik| ik.target.is_some()))
            .and_then(|b| b.ik)
            .map(|ik| ik.influence.clamp(0.0, 1.0))
            .unwrap_or(0.0)
    }

    /// IK pose degrees for `bone` when it ends a chain (its
    /// own IK) or starts one (its child's IK). `None` when no
    /// solvable chain involves this bone.
    fn ik_pose_deg(&self, armature: ObjectId, bone: BoneId, frame: Option<f32>) -> Option<Vec3> {
        let arm = self.get(armature)?.armature.as_ref()?;
        // End bone: itself with IK, else a child with IK.
        let end = if arm.bone(bone).is_some_and(|b| b.ik.is_some()) {
            arm.bone(bone)?
        } else {
            arm.bones
                .iter()
                .find(|b| b.parent == Some(bone) && b.ik.is_some())?
        };
        let ik = end.ik?;
        let target_id = ik.target?;
        if target_id == armature {
            return None;
        }
        let upper = arm.bone(end.parent?)?;
        // Ancestor pose matrices (authored/keyed) place the
        // chain root; the chain bones themselves are solved.
        let pose = arm.pose_matrices(&|id| self.authored_bone_pose_deg(armature, id, frame));
        let index_of = |id: BoneId| arm.bones.iter().position(|b| b.id == id);
        let upper_index = index_of(upper.id)?;
        let root = pose[upper_index].transform_point3(Vec3::ZERO);
        // Target into armature-local space.
        let armature_world = self.world_matrix_at(armature, frame);
        if !matrix_invertible(armature_world) {
            return None;
        }
        let target_world = self.world_location_at(target_id, frame);
        let target = armature_world.inverse().transform_point3(target_world);
        // Pole: keep the authored joint side — the posed joint
        // position hints the bend direction.
        let joint_hint = pose[upper_index]
            .transform_point3(upper.rest_matrix().inverse().transform_point3(upper.tail));
        let solution = solve_two_bone_ik(TwoBoneIk {
            root,
            length_a: upper.length(),
            length_b: end.length(),
            target,
            pole: Some(joint_hint),
            stretch: ik.stretch,
        })?;
        // Parent-frame factor: orientation = parent_pose *
        // parent_rest^-1 * rest * pose (see rig pose matrices).
        let parent_factor = |bone_id: BoneId| -> Quat {
            let Some(b) = arm.bone(bone_id) else {
                return Quat::IDENTITY;
            };
            match b
                .parent
                .and_then(|parent| index_of(parent).map(|i| (parent, i)))
            {
                Some((parent, parent_index)) => {
                    let parent_pose_q = pose[parent_index].to_scale_rotation_translation().1;
                    let parent_rest_q = arm
                        .bone(parent)
                        .map(|p| p.rest_matrix().to_scale_rotation_translation().1)
                        .unwrap_or(Quat::IDENTITY);
                    parent_pose_q * parent_rest_q.inverse()
                }
                None => Quat::IDENTITY,
            }
        };
        if bone == end.id {
            // End bone's parent factor uses the solved upper
            // orientation instead of the authored one.
            let upper_rest_q = upper.rest_matrix().to_scale_rotation_translation().1;
            let factor = solution.root_quat * upper_rest_q.inverse();
            let rest_q = end.rest_matrix().to_scale_rotation_translation().1;
            Some(pose_degrees_for(solution.joint_quat, rest_q, factor))
        } else if bone == upper.id {
            let rest_q = upper.rest_matrix().to_scale_rotation_translation().1;
            Some(pose_degrees_for(
                solution.root_quat,
                rest_q,
                parent_factor(upper.id),
            ))
        } else {
            None
        }
    }

    /// Shape-key value at `frame` (authored when `None`).
    pub fn shape_value_at(&self, mesh: ObjectId, index: usize, frame: Option<f32>) -> f32 {
        let Some(key) = self
            .get(mesh)
            .and_then(|object| object.shape_keys.get(index))
        else {
            return 0.0;
        };
        match frame {
            Some(frame) => self
                .animation
                .evaluate_shape(mesh, &key.name, frame, key.value),
            None => key.value.clamp(0.0, 1.0),
        }
    }

    /// The mesh as it deforms at `frame`, in mesh-local space:
    /// basis + shape keys, then linear-blend skinning, then
    /// geometry nodes, then the modifier stack. Shape/skin
    /// data is parallel to base vertices, so it runs before
    /// any topology change (the pre-Phase-7 order relative to
    /// modifiers is preserved). `None` for fixtures. Past
    /// [`MAX_DEFORM_VERTICES`] base vertices deformation is
    /// skipped (modifiers still evaluate) rather than
    /// crawling — the Rig panel states the cap.
    pub fn deformed_mesh_at(
        &self,
        id: ObjectId,
        frame: Option<f32>,
    ) -> Option<Result<EditMesh, EditError>> {
        let object = self.get(id)?;
        let mut mesh = object.base_mesh()?;
        if object.has_deformation() && mesh.vertices.len() <= MAX_DEFORM_VERTICES {
            // Shape keys first, in mesh-local space.
            for (index, key) in object.shape_keys.iter().enumerate() {
                let value = self.shape_value_at(id, index, frame);
                if value.abs() < 1e-6 {
                    continue;
                }
                for (vertex, delta) in mesh.vertices.iter_mut().zip(&key.deltas) {
                    *vertex += *delta * value;
                }
            }
            // Skinning: world-space blend, converted back to
            // mesh-local so the object model matrix still
            // applies exactly once in the renderer/exporter.
            if let Some(binding) = object.armature_binding {
                if let Some(armature_object) = self
                    .get(binding.armature)
                    .filter(|object| object.is_armature())
                {
                    if let Some(armature) = &armature_object.armature {
                        let skin = armature.skin_matrices(&|bone| {
                            self.bone_pose_deg(binding.armature, bone, frame)
                        });
                        let mesh_now = self.world_matrix_at(id, frame);
                        let armature_now = self.world_matrix_at(binding.armature, frame);
                        if matrix_invertible(mesh_now)
                            && matrix_invertible(binding.bind_mesh_world)
                            && matrix_invertible(binding.bind_armature_world)
                        {
                            // Skin matrices live in armature-local
                            // space: bind point goes mesh-local ->
                            // bind world -> armature-local, blends
                            // there, then armature_now and the
                            // mesh's own move carry it to world.
                            let to_armature_local =
                                binding.bind_armature_world.inverse() * binding.bind_mesh_world;
                            let frame_matrix =
                                mesh_now * binding.bind_mesh_world.inverse() * armature_now;
                            let back_to_local = mesh_now.inverse();
                            // Group index -> skin matrix, once.
                            let group_skin: Vec<Option<Mat4>> = object
                                .vertex_groups
                                .iter()
                                .map(|group| {
                                    group.bone.and_then(|bone| {
                                        armature
                                            .bones
                                            .iter()
                                            .position(|candidate| candidate.id == bone)
                                            .map(|index| skin[index])
                                    })
                                })
                                .collect();
                            for (vertex_index, vertex) in mesh.vertices.iter_mut().enumerate() {
                                let mut influences: Vec<(usize, f32)> = object
                                    .vertex_groups
                                    .iter()
                                    .enumerate()
                                    .filter(|(group_index, _)| group_skin[*group_index].is_some())
                                    .filter_map(|(group_index, group)| {
                                        group
                                            .weights
                                            .get(vertex_index)
                                            .copied()
                                            .filter(|weight| *weight > 0.0)
                                            .map(|weight| (group_index, weight))
                                    })
                                    .collect();
                                if influences.is_empty() {
                                    continue;
                                }
                                normalize_influences(&mut influences);
                                let bind_world = to_armature_local.transform_point3(*vertex);
                                let mut blended = Vec3::ZERO;
                                for (group_index, weight) in influences {
                                    let skin_matrix =
                                        group_skin[group_index].expect("filtered above");
                                    blended += skin_matrix.transform_point3(bind_world) * weight;
                                }
                                *vertex = back_to_local
                                    .transform_point3(frame_matrix.transform_point3(blended));
                            }
                        }
                    }
                }
            }
        }
        Some(object.evaluate_over(mesh))
    }

    /// Nearest effectively-visible mesh whose bounds the ray hits.
    /// The ray is transformed into each object's local space, so
    /// rotated and non-uniformly scaled objects pick correctly
    /// against their unscaled half extents. The direction is left
    /// unnormalized after the transform, which keeps the hit
    /// parameter in world-ray units and comparable across objects.
    pub fn pick(&self, ray: Ray) -> Option<ObjectId> {
        self.pick_at(ray, None)
    }

    /// [`Scene::pick`] against the evaluated pose at `frame`,
    /// so tapping during playback/scrub hits what is on screen.
    pub fn pick_at(&self, ray: Ray, frame: Option<f32>) -> Option<ObjectId> {
        let mut best: Option<(f32, ObjectId)> = None;
        for object in &self.objects {
            let Some((center, half)) = object.local_bounds() else {
                continue;
            };
            if !self.effectively_visible(object.id) {
                continue;
            }
            let world = self.world_matrix_at(object.id, frame);
            if !matrix_invertible(world) {
                continue; // zero-scale objects have no pickable volume
            }
            let inverse = world.inverse();
            let local_ray = Ray {
                origin: inverse.transform_point3(ray.origin),
                dir: inverse.transform_vector3(ray.dir),
            };
            if let Some(t) = ray_aabb(local_ray, center, half) {
                if best.is_none_or(|(best_t, _)| t < best_t) {
                    best = Some((t, object.id));
                }
            }
        }
        best.map(|(_, id)| id)
    }
}

impl Scene {
    /// Fresh object ID (append/import allocation).
    pub(crate) fn alloc_object_id(&mut self) -> ObjectId {
        self.fresh_id()
    }

    /// Fresh material ID (append/import allocation).
    pub(crate) fn alloc_material_id(&mut self) -> MaterialId {
        let id = MaterialId(self.next_material_id);
        self.next_material_id += 1;
        id
    }

    pub(crate) fn push_material(&mut self, material: Material) {
        self.materials.push(material);
    }

    pub(crate) fn push_object(&mut self, object: SceneObject) {
        self.objects.push(object);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < 1e-4
    }

    #[test]
    fn starter_scene() {
        let scene = Scene::starter();
        assert_eq!(scene.objects().len(), 3);
        assert_eq!(scene.next_id(), 3);
        let cube = scene.selected_object().expect("cube selected");
        assert_eq!(cube.name, "Cube");
        assert_eq!(cube.primitive(), Some(PrimitiveKind::Cube));
        assert!(close(cube.transform.location, Vec3::new(0.0, 0.0, 1.0)));
        assert_eq!(scene.materials().len(), 1);
        assert_eq!(cube.material_slots, vec![MaterialId(0)]);
        // The starter sun shines from the old fixed direction:
        // toward-sun is normalize(0.45, -0.35, 0.82), so the
        // shine direction is its negation.
        let (_, direction) = scene.light_world(ObjectId(2)).expect("sun light");
        let toward_sun = Vec3::new(0.45, -0.35, 0.82).normalize();
        assert!(close(direction, -toward_sun), "sun dir {direction}");
        let mut ids: Vec<u32> = scene.objects().iter().map(|o| o.id.0).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 3);
    }

    #[test]
    fn primitive_labels_round_trip() {
        for kind in PrimitiveKind::ALL {
            assert_eq!(PrimitiveKind::from_label(kind.label()), Some(kind));
        }
        assert_eq!(PrimitiveKind::from_label("Camera"), None);
        assert_eq!(PrimitiveKind::Plane.half_extents().z, 0.01);
        assert_eq!(PrimitiveKind::Torus.half_extents().z, 0.25);
    }

    #[test]
    fn transform_matrix_round_trip() {
        let transform = Transform {
            location: Vec3::new(1.0, 2.0, 3.0),
            rotation_deg: Vec3::new(10.0, 20.0, 30.0),
            scale: Vec3::new(1.0, 2.0, 3.0),
        };
        let back = Transform::from_matrix(transform.matrix());
        assert!(close(back.location, transform.location));
        assert!(close(back.scale, transform.scale));
        assert!(close(back.rotation_deg, transform.rotation_deg));
    }

    #[test]
    fn add_primitive_rests_on_grid_with_unique_name() {
        let mut scene = Scene::starter();
        let second = scene.add_primitive(PrimitiveKind::Cube);
        let object = scene.get(second).expect("added");
        assert_eq!(object.name, "Cube 2");
        assert!(close(object.transform.location, Vec3::new(0.0, 0.0, 1.0)));
        assert_eq!(scene.selected, Some(second));

        let plane = scene.add_primitive(PrimitiveKind::Plane);
        assert_eq!(scene.get(plane).unwrap().name, "Plane");
        assert!((scene.get(plane).unwrap().transform.location.z - 0.01).abs() < 1e-6);

        let third = scene.add_primitive(PrimitiveKind::Cube);
        assert_eq!(scene.get(third).unwrap().name, "Cube 3");
    }

    #[test]
    fn parenting_keeps_world_and_child_follows() {
        let mut scene = Scene::starter();
        let parent = ObjectId(0);
        let child = scene.add_primitive(PrimitiveKind::Sphere);
        scene.set_world_location(child, Vec3::new(3.0, 0.0, 1.0));

        assert!(scene.set_parent(child, Some(parent)));
        assert_eq!(scene.depth(child), 1);
        assert!(close(scene.world_location(child), Vec3::new(3.0, 0.0, 1.0)));

        // Moving the parent carries the child by the same offset.
        scene.set_world_location(parent, Vec3::new(0.0, 5.0, 1.0));
        assert!(close(scene.world_location(child), Vec3::new(3.0, 5.0, 1.0)));

        // Unparenting keeps the world spot too.
        assert!(scene.set_parent(child, None));
        assert_eq!(scene.depth(child), 0);
        assert!(close(scene.world_location(child), Vec3::new(3.0, 5.0, 1.0)));
        assert!(close(
            scene.get(child).unwrap().transform.location,
            Vec3::new(3.0, 5.0, 1.0)
        ));
    }

    #[test]
    fn parenting_rejects_cycles_self_and_non_mesh_parents() {
        let mut scene = Scene::starter();
        let a = scene.add_primitive(PrimitiveKind::Cube);
        let b = scene.add_primitive(PrimitiveKind::Cube);
        assert!(scene.set_parent(b, Some(a)));
        assert!(!scene.set_parent(a, Some(b)), "cycle");
        assert!(!scene.set_parent(a, Some(a)), "self");
        assert!(!scene.set_parent(a, Some(ObjectId(1))), "camera parent");
        // A camera can ride under a mesh, though.
        assert!(scene.set_parent(ObjectId(1), Some(a)), "camera child");
        assert!(scene.set_parent(ObjectId(1), None));
        assert!(!scene.set_parent(a, Some(ObjectId(99))), "missing parent");
        assert_eq!(scene.get(a).unwrap().parent, None);
    }

    #[test]
    fn duplicate_copies_subtree_with_fresh_ids() {
        let mut scene = Scene::starter();
        let child = scene.add_primitive(PrimitiveKind::Sphere);
        assert!(scene.set_parent(child, Some(ObjectId(0))));

        let copy = scene.duplicate(ObjectId(0)).expect("mesh duplicates");
        assert_ne!(copy, ObjectId(0));
        assert_eq!(scene.get(copy).unwrap().name, "Cube copy");
        assert_eq!(scene.selected, Some(copy));

        let copied_subtree = scene.subtree_ids(copy);
        assert_eq!(copied_subtree.len(), 2);
        let copied_child = copied_subtree[1];
        assert_ne!(copied_child, child);
        assert_eq!(scene.get(copied_child).unwrap().parent, Some(copy));
        assert_eq!(
            scene.get(copied_child).unwrap().primitive(),
            Some(PrimitiveKind::Sphere)
        );

        let again = scene.duplicate(ObjectId(0)).expect("second copy");
        assert_eq!(scene.get(again).unwrap().name, "Cube copy 2");
        let camera_copy = scene.duplicate(ObjectId(1)).expect("camera duplicates");
        assert!(scene.get(camera_copy).unwrap().is_camera());
        assert_eq!(scene.duplicate(ObjectId(99)), None, "missing");
    }

    #[test]
    fn delete_removes_subtree_and_cameras_are_ordinary() {
        let mut scene = Scene::starter();
        let child = scene.add_primitive(PrimitiveKind::Sphere);
        assert!(scene.set_parent(child, Some(ObjectId(0))));
        scene.selected = Some(child);

        assert!(!scene.delete(ObjectId(99)), "missing");

        assert!(scene.delete(ObjectId(0)));
        assert!(scene.get(ObjectId(0)).is_none());
        assert!(scene.get(child).is_none(), "child went with parent");
        assert_eq!(scene.selected, None);
        assert_eq!(scene.objects().len(), 2);
        // Lights and cameras are ordinary objects too.
        assert!(scene.delete(ObjectId(2)), "sun light deletes");
        assert!(scene.delete(ObjectId(1)), "camera deletes");
        assert_eq!(scene.objects().len(), 0);
        assert_eq!(scene.render_camera(), None);
    }

    #[test]
    fn lights_add_duplicate_parent_and_point() {
        let mut scene = Scene::starter();
        let spot = scene.add_light(LightKind::Spot);
        let object = scene.get(spot).expect("spot added");
        assert_eq!(object.name, "Spot");
        assert!(object.light.is_some());
        assert_eq!(scene.selected, Some(spot));
        // Rotation zero aims a spot straight down (-Z).
        let (position, direction) = scene.light_world(spot).expect("spot world");
        assert!(close(position, Vec3::new(0.0, 0.0, 5.0)));
        assert!(close(direction, Vec3::NEG_Z), "spot dir {direction}");
        // Duplicate and parent under a mesh both work for lights.
        let copy = scene.duplicate(spot).expect("light duplicates");
        assert_eq!(scene.get(copy).unwrap().name, "Spot copy");
        assert!(scene.set_parent(spot, Some(ObjectId(0))));
        assert_eq!(scene.depth(spot), 1);
        assert_eq!(scene.lights().count(), 3);
    }

    #[test]
    fn cameras_add_aim_and_render_choice() {
        let mut scene = Scene::starter();
        // Starter camera aims at the cube: forward is -Z local.
        let starter = scene.get(ObjectId(1)).unwrap();
        assert!(starter.camera.is_some());
        let forward = starter.transform.rotation_quat() * Vec3::NEG_Z;
        let to_cube = (Vec3::new(0.0, 0.0, 1.0) - starter.transform.location).normalize();
        assert!(close(forward, to_cube), "starter aim {forward}");
        assert_eq!(scene.render_camera(), Some(ObjectId(1)));

        let second = scene.add_camera();
        assert_eq!(scene.get(second).unwrap().name, "Camera 2");
        assert_eq!(scene.selected, Some(second));
        // Selected camera wins the render choice; hiding the
        // first camera does not change that.
        assert_eq!(scene.render_camera(), Some(second));
        scene.selected = Some(ObjectId(0));
        assert_eq!(scene.render_camera(), Some(ObjectId(1)), "first visible");
        scene.get_mut(ObjectId(1)).unwrap().visible = false;
        assert_eq!(scene.render_camera(), Some(second), "next visible");
    }

    #[test]
    fn evaluated_pose_moves_children_and_pick() {
        use crate::animation::{Channel, Interpolation};
        let mut scene = Scene::starter();
        let child = scene.add_primitive(PrimitiveKind::Sphere);
        assert!(scene.set_parent(child, Some(ObjectId(0))));
        let base = scene.get(ObjectId(0)).unwrap().transform;
        scene
            .animation
            .insert_keys(ObjectId(0), 1, &base, &Channel::ALL, Interpolation::Linear);
        let mut lifted = base;
        lifted.location.z = 5.0;
        scene.animation.insert_keys(
            ObjectId(0),
            13,
            &lifted,
            &Channel::ALL,
            Interpolation::Linear,
        );
        // Base transform untouched; evaluated pose interpolates.
        assert_eq!(scene.get(ObjectId(0)).unwrap().transform.location.z, 1.0);
        assert_eq!(scene.world_location_at(ObjectId(0), Some(7.0)).z, 3.0);
        // The unkeyed child rides the keyed parent.
        let child_base = scene.world_location(child).z;
        assert!((scene.world_location_at(child, Some(13.0)).z - child_base - 4.0).abs() < 1e-4);
        // Picking at the evaluated pose hits where it is drawn.
        let ray = Ray {
            origin: Vec3::new(0.0, -10.0, 5.0),
            dir: Vec3::Y,
        };
        assert_eq!(scene.pick_at(ray, Some(13.0)), Some(ObjectId(0)));
        assert_eq!(scene.pick(ray), None, "base pose is lower");
        // Duplicate copies the track; delete drops it.
        let copy = scene.duplicate(ObjectId(0)).expect("duplicate");
        assert!(scene.animation.track(copy).is_some());
        assert!(scene.delete(copy));
        assert!(scene.animation.track(copy).is_none());
    }

    #[test]
    fn material_library_and_slots() {
        let mut scene = Scene::starter();
        let second = scene.add_material();
        assert_eq!(scene.material(second).unwrap().name, "Material 2");
        assert_eq!(scene.next_material_id(), 2);
        // In-use and last materials refuse removal.
        assert!(!scene.remove_material(MaterialId(0)), "in use by cube");
        // Slot add / assign / remove with face remap.
        let slot = scene.add_material_slot(ObjectId(0), second).expect("slot");
        assert_eq!(slot, 1);
        scene
            .ensure_editable(ObjectId(0))
            .unwrap()
            .assign_face_material(&[0, 1], 1)
            .expect("assign");
        assert!(!scene.remove_material(second), "now in use");
        assert!(scene.remove_material_slot(ObjectId(0), 1));
        let mesh = scene
            .get(ObjectId(0))
            .unwrap()
            .edited_mesh
            .as_ref()
            .unwrap();
        assert_eq!(mesh.face_material(0), 0, "removed slot falls back to 0");
        assert!(scene.remove_material(second), "unused now");
        assert!(!scene.remove_material(MaterialId(0)), "last material");
        // New primitives land on the first library material.
        let sphere = scene.add_primitive(PrimitiveKind::Sphere);
        assert_eq!(
            scene.get(sphere).unwrap().material_slots,
            vec![MaterialId(0)]
        );
    }

    #[test]
    fn hidden_parent_hides_subtree() {
        let mut scene = Scene::starter();
        let child = scene.add_primitive(PrimitiveKind::Sphere);
        assert!(scene.set_parent(child, Some(ObjectId(0))));
        assert!(scene.effectively_visible(child));

        scene.get_mut(ObjectId(0)).unwrap().visible = false;
        assert!(!scene.effectively_visible(ObjectId(0)));
        assert!(
            !scene.effectively_visible(child),
            "child still flagged visible"
        );
        assert!(!scene.effectively_visible(ObjectId(99)));
    }

    #[test]
    fn visible_mesh_world_matrices_matches_per_object_walk() {
        let mut scene = Scene::starter();
        let child = scene.add_primitive(PrimitiveKind::Sphere);
        assert!(scene.set_parent(child, Some(ObjectId(0))));
        scene.get_mut(child).unwrap().transform.location = Vec3::new(1.0, 0.0, 0.0);

        let draw = scene.visible_mesh_world_matrices();
        assert_eq!(draw.len(), 2);
        for (id, _, world) in &draw {
            assert_eq!(*world, scene.world_matrix(*id));
        }

        // Hidden parent removes the whole subtree in one walk.
        scene.get_mut(ObjectId(0)).unwrap().visible = false;
        assert!(scene.visible_mesh_world_matrices().is_empty());
    }

    #[test]
    fn world_aabb_tracks_rotation_and_scale() {
        // Plank: scale x=5, z=0.25 resting at z=0.25.
        let mut scene = Scene::starter();
        let id = scene.selected.expect("cube");
        if let Some(object) = scene.get_mut(id) {
            object.transform.location = Vec3::new(0.0, 0.0, 0.25);
            object.transform.scale = Vec3::new(5.0, 1.0, 0.25);
        }
        let (center, half) = scene.world_aabb(id).expect("mesh aabb");
        assert!(close(center, Vec3::new(0.0, 0.0, 0.25)));
        assert!(close(half, Vec3::new(5.0, 1.0, 0.25)), "half {half}");
        // Rotated 90 degrees about Z, the long axis moves to Y.
        if let Some(object) = scene.get_mut(id) {
            object.transform.rotation_deg = Vec3::new(0.0, 0.0, 90.0);
        }
        let (_, half) = scene.world_aabb(id).expect("mesh aabb");
        assert!(
            close(half, Vec3::new(1.0, 5.0, 0.25)),
            "rotated half {half}"
        );
        // Fixtures have no mesh bounds.
        let sun = scene
            .objects()
            .iter()
            .find(|o| o.is_light())
            .map(|o| o.id)
            .expect("sun");
        assert_eq!(scene.world_aabb(sun), None);
    }

    #[test]
    fn pick_hits_nearest_and_misses_empty_space() {
        let mut scene = Scene::starter();
        // Second cube in front of the starter cube (nearer +Y).
        let front = scene.add_primitive(PrimitiveKind::Cube);
        scene.set_world_location(front, Vec3::new(0.0, 4.0, 1.0));

        let ray = Ray {
            origin: Vec3::new(0.0, 10.0, 1.0),
            dir: Vec3::NEG_Y,
        };
        assert_eq!(scene.pick(ray), Some(front));

        let miss = Ray {
            origin: Vec3::new(10.0, 10.0, 10.0),
            dir: Vec3::NEG_Y,
        };
        assert_eq!(scene.pick(miss), None);
    }

    #[test]
    fn pick_skips_hidden_and_respects_rotation() {
        let mut scene = Scene::starter();
        let ray = Ray {
            origin: Vec3::new(0.0, -10.0, 1.0),
            dir: Vec3::Y,
        };
        assert_eq!(scene.pick(ray), Some(ObjectId(0)));
        scene.get_mut(ObjectId(0)).unwrap().visible = false;
        assert_eq!(scene.pick(ray), None, "hidden cube not picked");

        // Long thin box rotated 90 degrees about Z: a ray along X
        // at y=2 only hits because the long axis now points along Y.
        let bar = scene.add_primitive(PrimitiveKind::Cube);
        {
            let object = scene.get_mut(bar).unwrap();
            object.transform.location = Vec3::new(0.0, 0.0, 1.0);
            object.transform.scale = Vec3::new(3.0, 0.5, 0.5);
            object.transform.rotation_deg = Vec3::new(0.0, 0.0, 90.0);
        }
        let side_ray = Ray {
            origin: Vec3::new(-10.0, 2.0, 1.0),
            dir: Vec3::X,
        };
        assert_eq!(scene.pick(side_ray), Some(bar));
    }

    #[test]
    fn reparent_under_zero_scale_parent_rejected_without_nan() {
        let mut scene = Scene::starter();
        let child = scene.add_primitive(PrimitiveKind::Sphere);
        scene.set_world_location(child, Vec3::new(3.0, 0.0, 1.0));
        let before = scene.get(child).unwrap().transform;

        // Zero scale on the would-be parent: its world matrix is
        // singular, so keeping the child's world transform is
        // impossible. Reject and leave the child untouched.
        scene.get_mut(ObjectId(0)).unwrap().transform.scale = Vec3::new(0.0, 1.0, 1.0);
        assert!(!scene.set_parent(child, Some(ObjectId(0))));
        let after = scene.get(child).unwrap();
        assert_eq!(after.parent, None);
        assert_eq!(after.transform, before);
        assert!(after.transform.location.is_finite());
        assert!(after.transform.scale.is_finite());

        // Near-zero scale is rejected the same way.
        scene.get_mut(ObjectId(0)).unwrap().transform.scale = Vec3::splat(1e-9);
        assert!(!scene.set_parent(child, Some(ObjectId(0))));
        assert_eq!(scene.get(child).unwrap().parent, None);
        assert_eq!(scene.get(child).unwrap().transform, before);

        // A zero-scale grandparent poisons the chain too.
        scene.get_mut(ObjectId(0)).unwrap().transform.scale = Vec3::ONE;
        let middle = scene.add_primitive(PrimitiveKind::Cube);
        assert!(scene.set_parent(middle, Some(ObjectId(0))));
        scene.get_mut(ObjectId(0)).unwrap().transform.scale = Vec3::new(1.0, 0.0, 1.0);
        assert!(!scene.set_parent(child, Some(middle)));
        assert_eq!(scene.get(child).unwrap().transform, before);

        // Once the scale is sane again the same reparent works.
        scene.get_mut(ObjectId(0)).unwrap().transform.scale = Vec3::ONE;
        assert!(scene.set_parent(child, Some(middle)));
        assert!(close(scene.world_location(child), Vec3::new(3.0, 0.0, 1.0)));
    }

    #[test]
    fn zero_scale_parent_blocks_world_move_and_pick() {
        let mut scene = Scene::starter();
        let child = scene.add_primitive(PrimitiveKind::Sphere);
        assert!(scene.set_parent(child, Some(ObjectId(0))));
        let before = scene.get(child).unwrap().transform.location;
        scene.get_mut(ObjectId(0)).unwrap().transform.scale = Vec3::ZERO;

        scene.set_world_location(child, Vec3::new(9.0, 9.0, 9.0));
        let location = scene.get(child).unwrap().transform.location;
        assert_eq!(location, before);
        assert!(location.is_finite());

        let ray = Ray {
            origin: Vec3::new(0.0, -10.0, 1.0),
            dir: Vec3::Y,
        };
        assert_eq!(scene.pick(ray), None, "collapsed objects not picked");
    }

    #[test]
    fn restore_snapshot_never_rewinds_next_id() {
        let mut scene = Scene::starter();
        let snapshot = scene.clone();
        let added = scene.add_primitive(PrimitiveKind::Cube);
        assert_eq!(added, ObjectId(3));

        scene.restore_snapshot(snapshot);
        assert!(scene.get(added).is_none());
        let readded = scene.add_primitive(PrimitiveKind::Cone);
        assert_eq!(readded, ObjectId(4), "undone ID is not reused");
    }
    #[test]
    fn ensure_editable_converts_once_and_fixtures_refuse() {
        let mut scene = Scene::starter();
        assert!(!scene.get(ObjectId(0)).unwrap().is_edited());
        let mesh = scene.ensure_editable(ObjectId(0)).expect("cube editable");
        assert_eq!(mesh.vertices.len(), 8);
        assert_eq!(mesh.faces.len(), 6);
        mesh.extrude_faces(&[0], 1.0).expect("extrude");
        // Second entry returns the same edited mesh, not a fresh cube.
        let mesh = scene.ensure_editable(ObjectId(0)).expect("still editable");
        assert_eq!(mesh.faces.len(), 10);
        assert!(scene.get(ObjectId(0)).unwrap().is_edited());
        assert!(scene.ensure_editable(ObjectId(1)).is_none(), "camera");
        assert!(scene.ensure_editable(ObjectId(99)).is_none(), "missing");
    }

    #[test]
    fn apply_modifiers_bakes_and_clears_stack() {
        use crate::modifiers::{Axis, Modifier};
        let mut scene = Scene::starter();
        // Nothing to apply on a pristine object.
        assert_eq!(scene.apply_modifiers(ObjectId(0)), Ok(false));
        assert_eq!(scene.apply_modifiers(ObjectId(1)), Ok(false));

        scene
            .get_mut(ObjectId(0))
            .unwrap()
            .modifiers
            .push(Modifier::array(3, Vec3::new(2.5, 0.0, 0.0)));
        assert!(scene.get(ObjectId(0)).unwrap().has_active_modifiers());
        assert_eq!(scene.apply_modifiers(ObjectId(0)), Ok(true));
        let object = scene.get(ObjectId(0)).unwrap();
        assert!(object.modifiers.is_empty());
        let mesh = object.edited_mesh.as_ref().expect("baked mesh");
        assert_eq!(mesh.faces.len(), 18);

        // Invalid modifier: error, object unchanged.
        let mut scene = Scene::starter();
        scene
            .get_mut(ObjectId(0))
            .unwrap()
            .modifiers
            .push(Modifier::mirror(Axis::X));
        scene
            .get_mut(ObjectId(0))
            .unwrap()
            .modifiers
            .push(Modifier::subdivide(9));
        assert!(scene.apply_modifiers(ObjectId(0)).is_err());
        let object = scene.get(ObjectId(0)).unwrap();
        assert_eq!(object.modifiers.len(), 2);
        assert!(!object.is_edited());
    }

    #[test]
    fn duplicate_copies_edited_mesh_and_modifiers() {
        use crate::modifiers::Modifier;
        let mut scene = Scene::starter();
        scene
            .ensure_editable(ObjectId(0))
            .unwrap()
            .extrude_faces(&[0], 1.0)
            .expect("extrude");
        scene
            .get_mut(ObjectId(0))
            .unwrap()
            .modifiers
            .push(Modifier::solidify(0.1));
        let copy = scene.duplicate(ObjectId(0)).expect("duplicate");
        let copied = scene.get(copy).unwrap();
        assert_eq!(copied.edited_mesh.as_ref().unwrap().faces.len(), 10);
        assert_eq!(copied.modifiers.len(), 1);
        // Editing the copy does not touch the original.
        scene
            .ensure_editable(copy)
            .unwrap()
            .delete_faces(&[0])
            .expect("delete");
        assert_eq!(
            scene
                .get(ObjectId(0))
                .unwrap()
                .edited_mesh
                .as_ref()
                .unwrap()
                .faces
                .len(),
            10
        );
    }

    #[test]
    fn edited_bounds_drive_world_aabb_and_pick() {
        let mut scene = Scene::starter();
        scene
            .ensure_editable(ObjectId(0))
            .unwrap()
            .extrude_faces(&[0], 2.0)
            .expect("extrude up");
        // Local z now spans -1..3; cube sits at z=1.
        let (center, half) = scene.world_aabb(ObjectId(0)).expect("aabb");
        assert!(close(center, Vec3::new(0.0, 0.0, 2.0)), "center {center}");
        assert!(close(half, Vec3::new(1.0, 1.0, 2.0)), "half {half}");
        // A ray at z=3.5 misses the pristine cube (top at z=2)
        // but hits the extruded part.
        let ray = Ray {
            origin: Vec3::new(0.0, -10.0, 3.5),
            dir: Vec3::Y,
        };
        assert_eq!(scene.pick(ray), Some(ObjectId(0)));
        // Clearing the edit returns to the primitive bounds.
        assert!(scene.clear_edited_mesh(ObjectId(0)));
        assert_eq!(scene.pick(ray), None);
        assert!(!scene.clear_edited_mesh(ObjectId(1)), "fixture");
    }

    #[test]
    fn shape_key_evaluation_midpoint() {
        let mut scene = Scene::starter();
        let cube = ObjectId(0);
        let key = scene.add_shape_key(cube, "Stretch").expect("key");
        // Delta: +2 Z on every vertex; value 0.5 => +1 Z.
        let count = scene.get(cube).unwrap().base_mesh().unwrap().vertices.len();
        scene.get_mut(cube).unwrap().shape_keys[key].deltas = vec![Vec3::new(0.0, 0.0, 2.0); count];
        scene.get_mut(cube).unwrap().shape_keys[key].value = 0.5;
        let mesh = scene.deformed_mesh_at(cube, None).unwrap().unwrap();
        let base = EditMesh::from_primitive(PrimitiveKind::Cube);
        for (got, want) in mesh.vertices.iter().zip(&base.vertices) {
            assert!(close(*got, *want + Vec3::Z), "{got} vs {want}");
        }
    }

    #[test]
    fn pose_rotation_deforms_bound_vertex() {
        let mut scene = Scene::starter();
        let cube = ObjectId(0);
        // Cube at z=1; armature at origin with the starter
        // bone head (0,0,0) tail (0,0,1).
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
        let count = scene.get(cube).unwrap().base_mesh().unwrap().vertices.len();
        let all: Vec<u32> = (0..count as u32).collect();
        assert!(scene.assign_vertex_weights(cube, bone, "Bone", &all, 1.0));
        // Rest pose: identity, vertices unchanged.
        let rest = scene.deformed_mesh_at(cube, None).unwrap().unwrap();
        assert_eq!(
            rest.vertices,
            EditMesh::from_primitive(PrimitiveKind::Cube).vertices
        );
        // Pose 90 degrees about bone-frame X (= world X for a
        // vertical bone): world point (x,y,z) -> (x,-z,y)
        // around the armature origin. Cube local vertex
        // (1,1,1) is world (1,1,2) -> (1,-2,1) -> local
        // (1,-2,0) after removing the cube's z=1 offset.
        scene
            .get_mut(armature)
            .unwrap()
            .armature
            .as_mut()
            .unwrap()
            .bones[0]
            .pose_rotation_deg = Vec3::new(90.0, 0.0, 0.0);
        let posed = scene.deformed_mesh_at(cube, None).unwrap().unwrap();
        let base = EditMesh::from_primitive(PrimitiveKind::Cube);
        let index = base
            .vertices
            .iter()
            .position(|v| *v == Vec3::new(1.0, 1.0, 1.0))
            .expect("corner");
        assert!(
            close(posed.vertices[index], Vec3::new(1.0, -2.0, 0.0)),
            "{}",
            posed.vertices[index]
        );
        // Moving the armature after bind moves the mesh once:
        // rest pose + armature at x=3 shifts local x by +3
        // (mesh itself did not move).
        scene
            .get_mut(armature)
            .unwrap()
            .armature
            .as_mut()
            .unwrap()
            .bones[0]
            .pose_rotation_deg = Vec3::ZERO;
        scene.get_mut(armature).unwrap().transform.location = Vec3::new(3.0, 0.0, 0.0);
        let moved = scene.deformed_mesh_at(cube, None).unwrap().unwrap();
        assert!(close(moved.vertices[index], Vec3::new(4.0, 1.0, 1.0)));
    }
    #[test]
    fn curve_and_text_objects_evaluate_pick_and_convert() {
        let mut scene = Scene::starter();
        let curve = scene.add_curve(CurvePreset::Circle);
        let object = scene.get(curve).unwrap();
        assert!(object.is_curve() && object.has_geometry());
        assert_eq!(object.material_slots, vec![MaterialId(0)]);
        let mesh = object.evaluated_mesh().unwrap().unwrap();
        assert!(!mesh.faces.is_empty());
        assert!(object.local_bounds().is_some());
        // Visible list carries it with no primitive kind.
        assert!(scene
            .visible_mesh_world_matrices()
            .iter()
            .any(|(id, kind, _)| *id == curve && kind.is_none()));
        // Picking through the bounds finds it (starter cube
        // hidden so it does not win the ray).
        scene.get_mut(ObjectId(0)).unwrap().visible = false;
        let ray = Ray {
            origin: Vec3::new(1.0, 0.0, 6.0),
            dir: Vec3::new(0.0, 0.0, -1.0),
        };
        assert_eq!(scene.pick(ray), Some(curve));
        // Slots work on curve/text.
        let material = scene.add_material();
        assert!(scene.set_slot_material(curve, 0, material));
        // Convert keeps slots, drops curve data, keeps shape.
        let before_faces = mesh.faces.len();
        assert!(scene.convert_to_mesh(curve));
        let object = scene.get(curve).unwrap();
        assert!(object.is_mesh() && object.curve.is_none());
        assert_eq!(
            object.edited_mesh.as_ref().unwrap().faces.len(),
            before_faces
        );
        assert_eq!(object.material_slots, vec![material]);
        assert!(!scene.convert_to_mesh(curve), "already a mesh");

        let text = scene.add_text();
        let object = scene.get(text).unwrap();
        assert!(object.is_text());
        assert!(!object.base_mesh().unwrap().faces.is_empty());
        // Blank text refuses conversion (no geometry to bake)
        // but still has pickable bounds.
        scene.get_mut(text).unwrap().text.as_mut().unwrap().body = " ".to_string();
        assert!(scene.get(text).unwrap().local_bounds().is_some());
        assert!(!scene.convert_to_mesh(text));
        // Parenting under a curve works like under a mesh.
        let spiral = scene.add_curve(CurvePreset::Spiral);
        assert!(scene.set_parent(text, Some(spiral)));
    }
}
