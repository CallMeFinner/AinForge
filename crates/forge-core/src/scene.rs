//! Scene objects: primitives, lights, and the camera fixture,
//! plus the scene-level material library.
//!
//! Z is up everywhere in forge-core. An object's `transform` is
//! local to its parent; world transforms compose up the parent
//! chain. Meshes and lights can be parented under meshes (a
//! lamp bolted to a moving object); only meshes can have
//! children, and the camera fixture always sits at the root.

use std::collections::{HashMap, HashSet};

use glam::{EulerRot, Mat4, Quat, Vec3};

use crate::camera::{ray_aabb, Ray};
use crate::edit_mesh::{EditError, EditMesh};
use crate::material::{Light, LightKind, Material, MaterialId};
use crate::modifiers::{evaluate, Modifier};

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectKind {
    Mesh(PrimitiveKind),
    Camera,
    Light(LightKind),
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
    pub edited_mesh: Option<EditMesh>,
    /// Non-destructive modifier stack, evaluated over the base
    /// mesh (edited mesh if present, else the primitive).
    pub modifiers: Vec<Modifier>,
    /// Material slots: indices into the scene material library.
    /// Meshes always hold at least one; edit-mesh faces name a
    /// slot by index. Empty for camera and lights.
    pub material_slots: Vec<MaterialId>,
    /// Light parameters, present exactly when `kind` is
    /// [`ObjectKind::Light`].
    pub light: Option<Light>,
}

impl SceneObject {
    pub fn is_mesh(&self) -> bool {
        matches!(self.kind, ObjectKind::Mesh(_))
    }

    pub fn is_light(&self) -> bool {
        matches!(self.kind, ObjectKind::Light(_))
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

    /// The mesh modifiers evaluate over: the edited mesh, or the
    /// primitive converted. `None` for fixtures.
    pub fn base_mesh(&self) -> Option<EditMesh> {
        let kind = self.primitive()?;
        Some(match &self.edited_mesh {
            Some(mesh) => mesh.clone(),
            None => EditMesh::from_primitive(kind),
        })
    }

    /// Base mesh with the modifier stack evaluated. `None` for
    /// fixtures; an error means a modifier parameter is invalid
    /// or the stack evaluates past the vertex cap.
    pub fn evaluated_mesh(&self) -> Option<Result<EditMesh, EditError>> {
        let base = self.base_mesh()?;
        Some(evaluate(&base, &self.modifiers))
    }

    /// Local `(center, half_extents)` for bounds and picking.
    /// Pristine primitives use their fixed half extents; edited
    /// or modified objects measure the evaluated mesh, so an
    /// extruded or arrayed object bounds where it actually is.
    /// Falls back to the primitive bounds if evaluation fails.
    pub fn local_bounds(&self) -> Option<(Vec3, Vec3)> {
        let kind = self.primitive()?;
        if self.is_edited() || self.has_active_modifiers() {
            if let Some(Ok(mesh)) = self.evaluated_mesh() {
                if let Some((center, half)) = mesh.center_half_extents() {
                    // A flat edited plane still needs pickable
                    // thickness, same as the primitive bound.
                    return Some((center, half.max(Vec3::splat(0.01))));
                }
            }
        }
        Some((Vec3::ZERO, kind.half_extents()))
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
            },
            SceneObject {
                id: ObjectId(1),
                name: "Camera".to_string(),
                kind: ObjectKind::Camera,
                transform: Transform::at(Vec3::new(7.0, -7.0, 5.0)),
                visible: true,
                parent: None,
                edited_mesh: None,
                modifiers: Vec::new(),
                material_slots: Vec::new(),
                light: None,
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
            },
        ];
        Self {
            selected: Some(ObjectId(0)),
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
            Some(object) if object.is_mesh() && slot < object.material_slots.len() => {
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
        if !object.is_mesh() || object.material_slots.len() >= MAX_MATERIAL_SLOTS {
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
        if !object.is_mesh()
            || object.material_slots.len() <= 1
            || slot >= object.material_slots.len()
        {
            return false;
        }
        object.material_slots.remove(slot);
        if let Some(mesh) = &mut object.edited_mesh {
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

    /// World rotation as a quaternion, composing the parent
    /// chain's rotations only (scales ignored, so a light under
    /// a scaled parent still points where its rotation says).
    pub fn world_rotation(&self, id: ObjectId) -> Quat {
        let mut chain = Vec::new();
        let mut seen = HashSet::new();
        let mut current = Some(id);
        while let Some(current_id) = current {
            if !seen.insert(current_id) {
                break;
            }
            match self.get(current_id) {
                Some(object) => {
                    chain.push(object.transform.rotation_quat());
                    current = object.parent;
                }
                None => break,
            }
        }
        let mut rotation = Quat::IDENTITY;
        for quat in chain.iter().rev() {
            rotation *= *quat;
        }
        rotation
    }

    /// World position and shine direction of a light: the
    /// direction is local -Z rotated into world space, like
    /// desktop editors. `None` for non-lights and missing objects.
    pub fn light_world(&self, id: ObjectId) -> Option<(Vec3, Vec3)> {
        let object = self.get(id)?;
        if !object.is_light() {
            return None;
        }
        let direction = (self.world_rotation(id) * Vec3::NEG_Z).normalize_or_zero();
        Some((self.world_location(id), direction))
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
        });
        self.selected = Some(id);
        id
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

    /// Copy a mesh or light and its whole subtree with fresh
    /// IDs. The copy keeps the original's parent and transforms,
    /// is named `"<name> copy"` (uniquified), and becomes the
    /// selection. Material slots copy by reference (shared
    /// library materials, like desktop editors). The camera fixture
    /// cannot be duplicated.
    pub fn duplicate(&mut self, id: ObjectId) -> Option<ObjectId> {
        let root = self.get(id)?;
        if !(root.is_mesh() || root.is_light()) {
            return None;
        }
        let root_name = self.unique_name(&format!("{} copy", root.name));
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
        self.selected = new_root;
        new_root
    }

    /// Delete a mesh or light and its subtree. The camera
    /// fixture is refused so a scene always keeps it; lights
    /// are ordinary objects now and can all be deleted (the
    /// viewport falls back to ambient light plus blob shadows).
    pub fn delete(&mut self, id: ObjectId) -> bool {
        match self.get(id) {
            Some(object) if object.is_mesh() || object.is_light() => {}
            _ => return false,
        }
        let doomed: HashSet<ObjectId> = self.subtree_ids(id).into_iter().collect();
        self.objects.retain(|o| !doomed.contains(&o.id));
        if self.selected.is_some_and(|sel| doomed.contains(&sel)) {
            self.selected = None;
        }
        true
    }

    pub fn world_matrix(&self, id: ObjectId) -> Mat4 {
        let mut matrix = Mat4::IDENTITY;
        let mut chain = Vec::new();
        let mut seen = HashSet::new();
        let mut current = Some(id);
        while let Some(current_id) = current {
            if !seen.insert(current_id) {
                break;
            }
            match self.get(current_id) {
                Some(object) => {
                    chain.push(object.transform.matrix());
                    current = object.parent;
                }
                None => break,
            }
        }
        for local in chain.iter().rev() {
            matrix *= *local;
        }
        matrix
    }

    pub fn world_location(&self, id: ObjectId) -> Vec3 {
        self.world_matrix(id).transform_point3(Vec3::ZERO)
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
        Some(
            object
                .edited_mesh
                .get_or_insert_with(|| EditMesh::from_primitive(kind)),
        )
    }

    /// Replace an object's edited mesh, validating it first. A
    /// rejected mesh leaves the object unchanged.
    pub fn set_edited_mesh(&mut self, id: ObjectId, mesh: EditMesh) -> Result<(), EditError> {
        mesh.validate()?;
        match self.get_mut(id) {
            Some(object) if object.is_mesh() => {
                object.edited_mesh = Some(mesh);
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
        if !object.is_mesh() || object.modifiers.is_empty() {
            return Ok(false);
        }
        let evaluated = object
            .evaluated_mesh()
            .expect("mesh object has a base mesh")?;
        let object = self.get_mut(id).expect("object still exists");
        object.edited_mesh = Some(evaluated);
        object.modifiers.clear();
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

    /// Every effectively-visible mesh with its world matrix, in
    /// one tree walk. The frame loop uses this instead of calling
    /// `effectively_visible` + `world_matrix` per object, which
    /// re-walked the parent chain (with fresh HashSet/Vec
    /// allocations) for every object every frame.
    pub fn visible_mesh_world_matrices(&self) -> Vec<(ObjectId, PrimitiveKind, Mat4)> {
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
            let world = parent_world * object.transform.matrix();
            let visible = ancestors_visible && object.visible;
            if visible {
                if let Some(kind) = object.primitive() {
                    out.push((object.id, kind, world));
                }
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
    /// transform, so the object does not jump on screen. Rejects
    /// fixtures on either side, self-parenting, and cycles. Also
    /// rejects a parent whose world matrix is singular (a zero or
    /// near-zero scale axis in its chain): keeping the world
    /// transform would need its inverse, and a singular inverse
    /// would write NaN/inf into the child's local transform. A
    /// rejection changes nothing.
    pub fn set_parent(&mut self, id: ObjectId, parent: Option<ObjectId>) -> bool {
        match self.get(id) {
            Some(object) if object.is_mesh() || object.is_light() => {}
            _ => return false,
        }
        if let Some(parent_id) = parent {
            match self.get(parent_id) {
                Some(object) if object.is_mesh() => {}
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
        if !location.is_finite() {
            return;
        }
        let parent = match self.get(id) {
            Some(object) => object.parent,
            None => return,
        };
        let local = match parent {
            Some(parent_id) => {
                let parent_world = self.world_matrix(parent_id);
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

    /// Nearest effectively-visible mesh whose bounds the ray hits.
    /// The ray is transformed into each object's local space, so
    /// rotated and non-uniformly scaled objects pick correctly
    /// against their unscaled half extents. The direction is left
    /// unnormalized after the transform, which keeps the hit
    /// parameter in world-ray units and comparable across objects.
    pub fn pick(&self, ray: Ray) -> Option<ObjectId> {
        let mut best: Option<(f32, ObjectId)> = None;
        for object in &self.objects {
            let Some((center, half)) = object.local_bounds() else {
                continue;
            };
            if !self.effectively_visible(object.id) {
                continue;
            }
            let world = self.world_matrix(object.id);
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
    fn parenting_rejects_cycles_self_and_fixtures() {
        let mut scene = Scene::starter();
        let a = scene.add_primitive(PrimitiveKind::Cube);
        let b = scene.add_primitive(PrimitiveKind::Cube);
        assert!(scene.set_parent(b, Some(a)));
        assert!(!scene.set_parent(a, Some(b)), "cycle");
        assert!(!scene.set_parent(a, Some(a)), "self");
        assert!(!scene.set_parent(a, Some(ObjectId(1))), "camera parent");
        assert!(!scene.set_parent(ObjectId(1), Some(a)), "camera child");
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
        assert_eq!(scene.duplicate(ObjectId(1)), None, "fixture");
        assert_eq!(scene.duplicate(ObjectId(99)), None, "missing");
    }

    #[test]
    fn delete_removes_subtree_but_not_camera() {
        let mut scene = Scene::starter();
        let child = scene.add_primitive(PrimitiveKind::Sphere);
        assert!(scene.set_parent(child, Some(ObjectId(0))));
        scene.selected = Some(child);

        assert!(!scene.delete(ObjectId(1)), "camera fixture");
        assert!(!scene.delete(ObjectId(99)), "missing");

        assert!(scene.delete(ObjectId(0)));
        assert!(scene.get(ObjectId(0)).is_none());
        assert!(scene.get(child).is_none(), "child went with parent");
        assert_eq!(scene.selected, None);
        assert_eq!(scene.objects().len(), 2);
        // Lights are ordinary objects: the sun deletes too.
        assert!(scene.delete(ObjectId(2)), "sun light deletes");
        assert_eq!(scene.objects().len(), 1);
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
        // The camera still refuses both.
        assert_eq!(scene.duplicate(ObjectId(1)), None);
        assert!(!scene.set_parent(ObjectId(1), Some(ObjectId(0))));
        assert_eq!(scene.lights().count(), 3);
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
}
