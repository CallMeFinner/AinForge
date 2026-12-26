//! Rigging and shape keys (Phase 5).
//!
//! An armature object owns bones. A bone's rest shape is its
//! head and tail in armature-local space (Z up); its rest frame
//! has +Y along head->tail, like desktop editors. Pose is one
//! Euler rotation (degrees, XYZ) per bone, applied in the rest
//! frame about the head. Pose world matrices compose down the
//! parent chain: a child keeps its rest offset from its parent
//! and follows the parent's pose rigidly.
//!
//! A mesh binds to an armature through an armature binding
//! (modifier-like, not parenting): the bind captures both
//! objects' world matrices, and deformation is
//! `mesh_now * mesh_bind^-1 * armature_now * skin *
//! armature_bind^-1 * mesh_bind * v`, where `skin` is the
//! linear-blend matrix `sum(w_i * pose_i * rest_i^-1)` over at
//! most [`MAX_BONES_PER_VERTEX`] vertex groups. At rest pose
//! with nothing moved this is the identity, and moving either
//! object afterwards moves the deformed mesh once.
//!
//! Shape keys are per-mesh named deltas parallel to the base
//! vertices, value 0..=1 (chosen over Blender's wider range:
//! one thumb slider, no overshoot surprises). The evaluated
//! mesh is `basis + sum(value * delta)`, then skinning, then
//! the modifier stack — so mirror/array/subdivide carry the
//! deformed shape. Editing a key (Edit/Sculpt with the key
//! active) stores `edited - basis` as its delta; topology
//! changes while editing a key resize deltas with zeros for
//! new vertices, which the UI states.
//!
//! Caps are phone budgets, documented in the UI: at most
//! [`MAX_BONES`] bones per armature, [`MAX_SHAPE_KEYS`] keys
//! per mesh, and CPU deformation refuses past
//! [`MAX_DEFORM_VERTICES`] base vertices (the sculpt cap).

use glam::{EulerRot, Mat4, Quat, Vec3};

use crate::scene::ObjectId;

/// Bones per armature cap (glTF joints and CPU skinning budget).
pub const MAX_BONES: usize = 128;
/// Shape keys per mesh cap (glTF morph targets budget).
pub const MAX_SHAPE_KEYS: usize = 32;
/// Vertex groups per mesh cap.
pub const MAX_VERTEX_GROUPS: usize = 128;
/// Influences kept per vertex; extra groups are dropped by
/// weight (largest first) and the rest renormalized.
pub const MAX_BONES_PER_VERTEX: usize = 4;
/// Base vertices CPU deformation (shape + skin) will evaluate.
pub const MAX_DEFORM_VERTICES: usize = 50_000;

/// Stable bone handle inside one armature. Never reused there,
/// so vertex groups and bone keyframes survive renames.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BoneId(pub u32);

/// Two-bone IK settings on the end bone of a chain (Phase 7):
/// this bone and its parent are the two segments, `target` is
/// the object the chain reaches for. Evaluation lives in
/// `scene` (it needs world transforms); this is authored data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneIk {
    pub target: Option<ObjectId>,
    /// 0..=1 blend from the authored pose to the IK pose.
    pub influence: f32,
    /// Stretch segments when the target is out of reach.
    pub stretch: bool,
}

impl Default for BoneIk {
    fn default() -> Self {
        Self {
            target: None,
            influence: 1.0,
            stretch: false,
        }
    }
}

impl BoneIk {
    pub fn validate(&self) -> Result<(), String> {
        if !self.influence.is_finite() || !(0.0..=1.0).contains(&self.influence) {
            return Err("IK influence must be 0..=1".to_string());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bone {
    pub id: BoneId,
    pub name: String,
    /// Rest head/tail in armature-local space.
    pub head: Vec3,
    pub tail: Vec3,
    pub parent: Option<BoneId>,
    /// Authored pose rotation, Euler XYZ degrees in the rest
    /// frame. Keyframes override it at their frame.
    pub pose_rotation_deg: Vec3,
    /// IK settings when this bone ends a two-bone chain.
    pub ik: Option<BoneIk>,
}

impl Bone {
    pub fn length(&self) -> f32 {
        (self.tail - self.head).length()
    }

    /// Rest frame: origin at the head, +Y toward the tail.
    /// The other axes pick the world axis least parallel to
    /// the bone, so the frame is stable for vertical bones.
    pub fn rest_matrix(&self) -> Mat4 {
        let y = (self.tail - self.head).normalize_or_zero();
        let y = if y == Vec3::ZERO { Vec3::Z } else { y };
        // X is the world axis least parallel to the bone,
        // orthogonalized: a vertical (Z) bone gets frame X =
        // world X, so pose rotation X tips it toward -Y.
        let candidate = [Vec3::X, Vec3::Y, Vec3::Z]
            .into_iter()
            .min_by(|a, b| a.dot(y).abs().total_cmp(&b.dot(y).abs()))
            .expect("three candidates");
        let x = (candidate - y * candidate.dot(y)).normalize_or_zero();
        let x = if x == Vec3::ZERO { Vec3::X } else { x };
        let z = x.cross(y);
        Mat4::from_cols(
            x.extend(0.0),
            y.extend(0.0),
            z.extend(0.0),
            self.head.extend(1.0),
        )
    }

    pub fn pose_quat(&self) -> Quat {
        euler_deg_quat(self.pose_rotation_deg)
    }
}

pub fn euler_deg_quat(deg: Vec3) -> Quat {
    let r = deg * (std::f32::consts::PI / 180.0);
    Quat::from_euler(EulerRot::XYZ, r.x, r.y, r.z)
}

pub fn quat_euler_deg(quat: Quat) -> Vec3 {
    let (x, y, z) = quat.to_euler(EulerRot::XYZ);
    Vec3::new(x, y, z) * (180.0 / std::f32::consts::PI)
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Armature {
    pub bones: Vec<Bone>,
    pub next_bone_id: u32,
}

impl Armature {
    /// One starter bone standing on the grid, like desktop
    /// editors' Add Armature.
    pub fn starter() -> Self {
        let mut armature = Self::default();
        armature.add_bone("Bone", Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0), None);
        armature
    }

    pub fn bone(&self, id: BoneId) -> Option<&Bone> {
        self.bones.iter().find(|bone| bone.id == id)
    }

    pub fn bone_mut(&mut self, id: BoneId) -> Option<&mut Bone> {
        self.bones.iter_mut().find(|bone| bone.id == id)
    }

    fn unique_bone_name(&self, base: &str) -> String {
        if !self.bones.iter().any(|bone| bone.name == base) {
            return base.to_string();
        }
        let mut n = 2;
        loop {
            let candidate = format!("{base} {n}");
            if !self.bones.iter().any(|bone| bone.name == candidate) {
                return candidate;
            }
            n += 1;
        }
    }

    /// Add a bone; `None` past the cap. The name is uniquified.
    pub fn add_bone(
        &mut self,
        name: &str,
        head: Vec3,
        tail: Vec3,
        parent: Option<BoneId>,
    ) -> Option<BoneId> {
        if self.bones.len() >= MAX_BONES {
            return None;
        }
        let id = BoneId(self.next_bone_id);
        self.next_bone_id = self.next_bone_id.saturating_add(1);
        let name = self.unique_bone_name(name);
        let parent = parent.filter(|parent| self.bone(*parent).is_some());
        self.bones.push(Bone {
            id,
            name,
            head,
            tail,
            parent,
            pose_rotation_deg: Vec3::ZERO,
            ik: None,
        });
        Some(id)
    }

    /// Delete a bone; children reparent to its parent so the
    /// chain never dangles.
    pub fn delete_bone(&mut self, id: BoneId) -> bool {
        let Some(index) = self.bones.iter().position(|bone| bone.id == id) else {
            return false;
        };
        let parent = self.bones[index].parent;
        self.bones.remove(index);
        for bone in &mut self.bones {
            if bone.parent == Some(id) {
                bone.parent = parent;
            }
        }
        true
    }

    /// Rename, uniquified against the other bones.
    pub fn rename_bone(&mut self, id: BoneId, name: &str) -> bool {
        let name = name.trim();
        if name.is_empty() || self.bone(id).is_none() {
            return false;
        }
        let unique = if self
            .bones
            .iter()
            .any(|bone| bone.id != id && bone.name == name)
        {
            // Temporarily clear so unique_bone_name sees others.
            let old = self.bone_mut(id).expect("checked").name.clone();
            self.bone_mut(id).expect("checked").name = String::new();
            let unique = self.unique_bone_name(name);
            self.bone_mut(id).expect("checked").name = old;
            unique
        } else {
            name.to_string()
        };
        self.bone_mut(id).expect("checked").name = unique;
        true
    }

    /// Reparent; rejects self, missing bones, and cycles.
    pub fn set_bone_parent(&mut self, id: BoneId, parent: Option<BoneId>) -> bool {
        if self.bone(id).is_none() {
            return false;
        }
        if let Some(parent) = parent {
            if parent == id || self.bone(parent).is_none() {
                return false;
            }
            // Walk up from the new parent; meeting `id` is a cycle.
            let mut current = Some(parent);
            let mut seen = Vec::new();
            while let Some(current_id) = current {
                if current_id == id || seen.contains(&current_id) {
                    return false;
                }
                seen.push(current_id);
                current = self.bone(current_id).and_then(|bone| bone.parent);
            }
        }
        self.bone_mut(id).expect("checked").parent = parent;
        true
    }

    pub fn reset_pose(&mut self) {
        for bone in &mut self.bones {
            bone.pose_rotation_deg = Vec3::ZERO;
        }
    }

    /// Rest world (armature-local) matrix per bone, in bone
    /// order. Rest frames are authored directly in armature
    /// space, so this is each bone's rest frame.
    pub fn rest_matrices(&self) -> Vec<Mat4> {
        self.bones.iter().map(Bone::rest_matrix).collect()
    }

    /// Pose matrices (armature-local) in bone order.
    /// `pose_deg` supplies each bone's rotation (authored or
    /// keyframe-evaluated); missing entries read as zero.
    pub fn pose_matrices(&self, pose_deg: &dyn Fn(BoneId) -> Vec3) -> Vec<Mat4> {
        let rest = self.rest_matrices();
        let mut pose: Vec<Option<Mat4>> = vec![None; self.bones.len()];
        for index in 0..self.bones.len() {
            self.pose_matrix_at(index, &rest, pose_deg, &mut pose, 0);
        }
        pose.into_iter()
            .map(|matrix| matrix.unwrap_or(Mat4::IDENTITY))
            .collect()
    }

    fn pose_matrix_at(
        &self,
        index: usize,
        rest: &[Mat4],
        pose_deg: &dyn Fn(BoneId) -> Vec3,
        pose: &mut [Option<Mat4>],
        depth: usize,
    ) -> Mat4 {
        if let Some(matrix) = pose[index] {
            return matrix;
        }
        let bone = &self.bones[index];
        let local_pose = rest[index] * Mat4::from_quat(euler_deg_quat(pose_deg(bone.id)));
        let matrix = match bone.parent.and_then(|parent| {
            self.bones
                .iter()
                .position(|candidate| candidate.id == parent)
        }) {
            // Depth guard: a hand-edited cycle degrades to the
            // local pose instead of recursing forever.
            Some(parent_index) if depth < self.bones.len() => {
                let parent_pose =
                    self.pose_matrix_at(parent_index, rest, pose_deg, pose, depth + 1);
                parent_pose * rest[parent_index].inverse() * local_pose
            }
            _ => local_pose,
        };
        pose[index] = Some(matrix);
        matrix
    }

    /// Skin matrices `pose * rest^-1` in bone order: identity
    /// at rest pose.
    pub fn skin_matrices(&self, pose_deg: &dyn Fn(BoneId) -> Vec3) -> Vec<Mat4> {
        let rest = self.rest_matrices();
        self.pose_matrices(pose_deg)
            .iter()
            .zip(&rest)
            .map(|(pose, rest)| *pose * rest.inverse())
            .collect()
    }

    /// Posed head/tail in armature-local space, for display
    /// and picking.
    pub fn posed_head_tail(&self, pose_deg: &dyn Fn(BoneId) -> Vec3) -> Vec<(Vec3, Vec3)> {
        let rest = self.rest_matrices();
        self.pose_matrices(pose_deg)
            .iter()
            .zip(&self.bones)
            .zip(&rest)
            .map(|((pose, bone), rest)| {
                // Tail in the bone's rest frame, carried by pose.
                let tail_local = rest.inverse().transform_point3(bone.tail);
                (
                    pose.transform_point3(Vec3::ZERO),
                    pose.transform_point3(tail_local),
                )
            })
            .collect()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.bones.len() > MAX_BONES {
            return Err(format!("armature has over {MAX_BONES} bones"));
        }
        let mut seen = Vec::new();
        for bone in &self.bones {
            if seen.contains(&bone.id) {
                return Err(format!("duplicate bone id {}", bone.id.0));
            }
            seen.push(bone.id);
            if bone.id.0 == u32::MAX {
                return Err("bone id is too large".to_string());
            }
            if !bone.head.is_finite()
                || !bone.tail.is_finite()
                || !bone.pose_rotation_deg.is_finite()
            {
                return Err(format!("bone {:?} has non-finite values", bone.name));
            }
            if bone.length() < 1e-6 {
                return Err(format!("bone {:?} has zero length", bone.name));
            }
            if let Some(ik) = &bone.ik {
                ik.validate()
                    .map_err(|error| format!("bone {:?}: {error}", bone.name))?;
            }
            if let Some(parent) = bone.parent {
                if parent == bone.id || self.bone(parent).is_none() {
                    return Err(format!("bone {:?} parent does not exist", bone.name));
                }
            }
        }
        // Acyclic chains.
        for bone in &self.bones {
            let mut chain = vec![bone.id];
            let mut current = bone.parent;
            while let Some(parent) = current {
                if chain.contains(&parent) {
                    return Err(format!("bone {:?} has a cyclic parent chain", bone.name));
                }
                chain.push(parent);
                current = self.bone(parent).and_then(|b| b.parent);
            }
        }
        Ok(())
    }
}

/// One named weight set on a mesh, parallel to base vertices.
/// `bone` links it to the bound armature's bone; unlinked
/// groups (bone deleted, or authored before binding) keep
/// their weights but do not deform.
#[derive(Clone, Debug, PartialEq)]
pub struct VertexGroup {
    pub name: String,
    pub bone: Option<BoneId>,
    pub weights: Vec<f32>,
}

impl VertexGroup {
    pub fn new(name: String, bone: Option<BoneId>, vertex_count: usize) -> Self {
        Self {
            name,
            bone,
            weights: vec![0.0; vertex_count],
        }
    }

    /// Resize to a new base vertex count (topology edit):
    /// new vertices start at 0, removed ones drop.
    pub fn resize(&mut self, vertex_count: usize) {
        self.weights.resize(vertex_count, 0.0);
    }
}

/// Normalize one vertex's influences across groups: keep the
/// largest [`MAX_BONES_PER_VERTEX`], scale to sum 1. A vertex
/// with no weight stays empty (it keeps its shape-key position).
pub fn normalize_influences(influences: &mut Vec<(usize, f32)>) {
    influences.retain(|(_, weight)| *weight > 0.0 && weight.is_finite());
    influences.sort_by(|a, b| b.1.total_cmp(&a.1));
    influences.truncate(MAX_BONES_PER_VERTEX);
    let sum: f32 = influences.iter().map(|(_, weight)| *weight).sum();
    if sum > 0.0 {
        for (_, weight) in influences.iter_mut() {
            *weight /= sum;
        }
    }
}

/// Normalize every vertex across all groups in place: each
/// vertex's group weights sum to 1 (or stay 0 when unweighted).
pub fn normalize_all_weights(groups: &mut [VertexGroup], vertex_count: usize) {
    for vertex in 0..vertex_count {
        let mut influences: Vec<(usize, f32)> = groups
            .iter()
            .enumerate()
            .filter_map(|(index, group)| {
                group
                    .weights
                    .get(vertex)
                    .copied()
                    .filter(|weight| *weight > 0.0)
                    .map(|weight| (index, weight))
            })
            .collect();
        normalize_influences(&mut influences);
        for group in groups.iter_mut() {
            if let Some(weight) = group.weights.get_mut(vertex) {
                *weight = 0.0;
            }
        }
        for (index, weight) in influences {
            if let Some(slot) = groups[index].weights.get_mut(vertex) {
                *slot = weight;
            }
        }
    }
}

/// Modifier-like binding from a mesh to an armature. The bind
/// matrices are world matrices captured when the user binds;
/// see the module docs for the deformation formula.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmatureBinding {
    pub armature: ObjectId,
    pub bind_mesh_world: Mat4,
    pub bind_armature_world: Mat4,
}

/// One shape key: named deltas parallel to base vertices.
/// Basis is the base mesh itself and is not stored as a key.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeKey {
    pub name: String,
    /// Slider value 0..=1 (authored; keyframes override).
    pub value: f32,
    pub deltas: Vec<Vec3>,
}

impl ShapeKey {
    pub fn new(name: String, vertex_count: usize) -> Self {
        Self {
            name,
            value: 0.0,
            deltas: vec![Vec3::ZERO; vertex_count],
        }
    }

    pub fn resize(&mut self, vertex_count: usize) {
        self.deltas.resize(vertex_count, Vec3::ZERO);
    }
}

/// Weight-overlay color for one weight: blue (0) through
/// green/yellow to red (1), the desktop weight-paint ramp.
pub fn weight_color(weight: f32) -> [f32; 3] {
    let w = weight.clamp(0.0, 1.0);
    // Hue 240 -> 0 in four linear segments.
    let scaled = w * 4.0;
    let segment = scaled.floor().min(3.0) as usize;
    let t = scaled - segment as f32;
    match segment {
        0 => [0.0, t, 1.0],
        1 => [0.0, 1.0, 1.0 - t],
        2 => [t, 1.0, 0.0],
        _ => [1.0, 1.0 - t, 0.0],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < 1e-5
    }

    fn two_bone_armature() -> (Armature, BoneId, BoneId) {
        let mut armature = Armature::default();
        let root = armature
            .add_bone("Root", Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0), None)
            .unwrap();
        let child = armature
            .add_bone(
                "Child",
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(0.0, 0.0, 2.0),
                Some(root),
            )
            .unwrap();
        (armature, root, child)
    }

    #[test]
    fn parent_transform_chain_carries_child() {
        let (armature, root, child) = two_bone_armature();
        // Rotate the root 90 degrees about X (its rest frame X
        // is world X for a Z bone): the child head at z=1 must
        // swing to y=-1 (rotation about X: z -> -y for +90 in
        // right-handed XYZ Euler? verify numerically below by
        // the posed tail instead of assuming the sign).
        let pose = |id: BoneId| {
            if id == root {
                Vec3::new(90.0, 0.0, 0.0)
            } else {
                Vec3::ZERO
            }
        };
        let posed = armature.posed_head_tail(&pose);
        let (child_head, child_tail) = posed[1];
        assert!(close(child_head, Vec3::new(0.0, -1.0, 0.0)), "{child_head}");
        assert!(close(child_tail, Vec3::new(0.0, -2.0, 0.0)), "{child_tail}");
        // Child's own pose adds on top of the parent's.
        let pose_both = |id: BoneId| {
            if id == root || id == child {
                Vec3::new(90.0, 0.0, 0.0)
            } else {
                Vec3::ZERO
            }
        };
        let posed = armature.posed_head_tail(&pose_both);
        // Child now points along -Z from its head at y=-1.
        assert!(
            close(posed[1].1, Vec3::new(0.0, -1.0, -1.0)),
            "{:?}",
            posed[1]
        );
    }

    #[test]
    fn skinning_identity_at_rest_and_expected_deform() {
        let (armature, root, _child) = two_bone_armature();
        let identity = armature.skin_matrices(&|_| Vec3::ZERO);
        for matrix in &identity {
            assert!(close(
                matrix.transform_point3(Vec3::new(0.3, -0.2, 1.5)),
                Vec3::new(0.3, -0.2, 1.5)
            ));
        }
        // Root posed 90 about X: a vertex fully weighted to
        // the root at (0,0,2) lands at (0,-2,0).
        let skin = armature.skin_matrices(&|id| {
            if id == root {
                Vec3::new(90.0, 0.0, 0.0)
            } else {
                Vec3::ZERO
            }
        });
        assert!(close(
            skin[0].transform_point3(Vec3::new(0.0, 0.0, 2.0)),
            Vec3::new(0.0, -2.0, 0.0)
        ));
    }

    #[test]
    fn weight_normalize_keeps_top_four_summing_to_one() {
        let mut influences = vec![(0, 0.1), (1, 0.2), (2, 0.3), (3, 0.4), (4, 0.5), (5, 0.0)];
        normalize_influences(&mut influences);
        assert_eq!(influences.len(), MAX_BONES_PER_VERTEX);
        let sum: f32 = influences.iter().map(|(_, w)| *w).sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert_eq!(influences[0].0, 4, "largest first");
        // All-groups normalize: vertex 0 sums to 1, vertex 1
        // (unweighted) stays 0.
        let mut groups = vec![
            VertexGroup {
                name: "A".into(),
                bone: None,
                weights: vec![0.25, 0.0],
            },
            VertexGroup {
                name: "B".into(),
                bone: None,
                weights: vec![0.25, 0.0],
            },
        ];
        normalize_all_weights(&mut groups, 2);
        assert!((groups[0].weights[0] - 0.5).abs() < 1e-6);
        assert!((groups[1].weights[0] - 0.5).abs() < 1e-6);
        assert_eq!(groups[0].weights[1], 0.0);
    }

    #[test]
    fn bone_parent_cycle_and_delete_reparent() {
        let (mut armature, root, child) = two_bone_armature();
        assert!(!armature.set_bone_parent(root, Some(child)), "cycle");
        assert!(!armature.set_bone_parent(root, Some(root)), "self");
        assert!(armature.delete_bone(root));
        assert_eq!(armature.bone(child).unwrap().parent, None);
        assert!(armature.validate().is_ok());
    }

    #[test]
    fn weight_color_ramp_ends() {
        assert_eq!(weight_color(0.0), [0.0, 0.0, 1.0]);
        assert_eq!(weight_color(1.0), [1.0, 0.0, 0.0]);
        assert_eq!(weight_color(0.5), [0.0, 1.0, 0.0]);
    }
}
