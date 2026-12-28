//! Append into the current scene (Phase 7): a whole `.aforge`
//! scene (asset library character/prop, File > Append) or a
//! parsed GLB/OBJ ([`ImportedScene`]) merged into the open
//! scene with fresh IDs. The caller records one undo entry
//! around the call, so an append undoes in one step.
//!
//! Imported mapping, honestly:
//! - Nodes become objects (mesh nodes carry their edited
//!   mesh, grouping nodes become `Empty`, joint nodes become
//!   bones of a new armature per skin). Hierarchy and local
//!   transforms are kept; shear in a matrix node was already
//!   warned about by the importer.
//! - Materials become library materials (base-color texture
//!   only; extra texture slots and alpha-mask cutoffs are
//!   warned and dropped, alpha itself carries). Vertex
//!   colors and UVs ride on the object.
//! - Skins become an armature + binding + vertex groups.
//!   Rest pose is exact (deformation is identity at rest);
//!   inverse bind matrices are not stored — the bind pose is
//!   the imported node pose, which is what glTF skins mean.
//! - Morph targets become shape keys; node/mesh weights
//!   become key values (clamped to 0..=1 with a warning).
//! - Animations are *sampled at the scene fps* into
//!   keyframes (translation/rotation/scale, bone pose,
//!   shape values). Cubic-spline tangents and step holds
//!   become sampled linear keys — the motion matches at
//!   frame times, the curve between frames is linear.
//!   Only the first animation is appended when several
//!   exist (the timeline holds one); the rest are warned.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};

use crate::animation::{BoneTrack, Interpolation, Keyframe, ObjectAnimation, ShapeTrack};
use crate::import::{
    ImportedAlphaMode, ImportedInterpolation, ImportedPath, ImportedScene, ImportedValues,
};
use crate::material::{Material, MaterialId, MAX_PROJECT_TEXTURE_BYTES};
use crate::paint::VertexColors;
use crate::rig::{Armature, ArmatureBinding, Bone, BoneId, ShapeKey, VertexGroup, MAX_BONES};
use crate::scene::{ObjectId, ObjectKind, PrimitiveKind, Scene, SceneObject, Transform};
use crate::uv::{SeamEdges, UvMap};

/// What an append did, for the status line.
#[derive(Clone, Debug, Default)]
pub struct AppendReport {
    /// New object IDs, in append order.
    pub objects: Vec<ObjectId>,
    /// Materials added to the library.
    pub materials: usize,
    /// Everything dropped, clamped or approximated.
    pub warnings: Vec<String>,
}

impl AppendReport {
    /// One-line summary plus the first warnings, for status.
    pub fn summary(&self, what: &str) -> String {
        let mut text = format!(
            "Appended {what}: {} objects, {} materials",
            self.objects.len(),
            self.materials
        );
        if !self.warnings.is_empty() {
            text.push_str(&format!(" — {}", self.warnings.join("; ")));
        }
        text
    }
}

/// Decoded-texture budget across an append: seeded with the
/// textures already in the scene (shared `Arc`s counted once,
/// as in project validation), then each appended material's
/// texture is admitted only while the total stays within the
/// project cap. Past it the material appends without its
/// texture and a warning says so, instead of the whole scene
/// failing autosave later.
struct TextureBudget {
    kept_bytes: usize,
    seen: HashSet<*const crate::material::TextureData>,
}

impl TextureBudget {
    fn for_scene(scene: &Scene) -> Self {
        let mut budget = Self {
            kept_bytes: 0,
            seen: HashSet::new(),
        };
        for material in scene.materials() {
            if let Some(texture) = &material.texture {
                if budget.seen.insert(Arc::as_ptr(texture)) {
                    budget.kept_bytes += texture.rgba.len();
                }
            }
        }
        budget
    }

    fn admit(&mut self, material: &mut Material, report: &mut AppendReport) {
        let Some(texture) = &material.texture else {
            return;
        };
        if self.seen.contains(&Arc::as_ptr(texture)) {
            return;
        }
        if self
            .kept_bytes
            .checked_add(texture.rgba.len())
            .is_none_or(|total| total > MAX_PROJECT_TEXTURE_BYTES)
        {
            report.warnings.push(format!(
                "material {:?} texture dropped: decoded textures would pass the {} MiB project budget (autosave cap)",
                material.name,
                MAX_PROJECT_TEXTURE_BYTES / (1024 * 1024)
            ));
            material.texture = None;
        } else {
            self.seen.insert(Arc::as_ptr(texture));
            self.kept_bytes += texture.rgba.len();
        }
    }
}

fn blank_object(id: ObjectId, name: String, kind: ObjectKind, transform: Transform) -> SceneObject {
    SceneObject {
        id,
        name,
        kind,
        transform,
        visible: true,
        parent: None,
        edited_mesh: None,
        modifiers: Vec::new(),
        material_slots: Vec::new(),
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
    }
}

impl Scene {
    /// Append another scene (asset payload / `.aforge` file)
    /// with fresh object/material IDs. Parents, slots,
    /// bindings, constraint/IK targets and animation tracks
    /// remap inside the appended set; references pointing
    /// outside it clear with a warning. The timeline range
    /// grows to cover appended keys; fps stays the current
    /// scene's (warned when the source differed).
    pub fn append_scene(&mut self, other: Scene) -> AppendReport {
        let mut report = AppendReport::default();
        let mut texture_budget = TextureBudget::for_scene(self);
        let mut material_map: HashMap<MaterialId, MaterialId> = HashMap::new();
        for material in other.materials() {
            let id = self.alloc_material_id();
            let mut copy = material.clone();
            copy.id = id;
            texture_budget.admit(&mut copy, &mut report);
            material_map.insert(material.id, id);
            self.push_material(copy);
            report.materials += 1;
        }
        let fallback_material = self
            .materials()
            .first()
            .map(|m| m.id)
            .unwrap_or(MaterialId(0));
        let mut object_map: HashMap<ObjectId, ObjectId> = HashMap::new();
        for object in other.objects() {
            object_map.insert(object.id, self.alloc_object_id());
        }
        let remap = |id: ObjectId| object_map.get(&id).copied();
        for object in other.objects() {
            let mut copy = object.clone();
            copy.id = remap(object.id).expect("mapped above");
            copy.parent = match object.parent {
                Some(parent) => match remap(parent) {
                    Some(parent) => Some(parent),
                    None => {
                        report
                            .warnings
                            .push(format!("{} lost its parent (outside append)", object.name));
                        None
                    }
                },
                None => None,
            };
            copy.material_slots = object
                .material_slots
                .iter()
                .map(|slot| material_map.get(slot).copied().unwrap_or(fallback_material))
                .collect();
            if let Some(binding) = &mut copy.armature_binding {
                match remap(binding.armature) {
                    Some(armature) => binding.armature = armature,
                    None => {
                        report.warnings.push(format!(
                            "{} lost its armature binding (outside append)",
                            object.name
                        ));
                        copy.armature_binding = None;
                    }
                }
            }
            for constraint in &mut copy.constraints {
                if let Some(target) = constraint.target {
                    constraint.target = remap(target);
                    if constraint.target.is_none() {
                        report.warnings.push(format!(
                            "{} constraint target was outside the append and cleared",
                            object.name
                        ));
                    }
                }
            }
            if let Some(armature) = &mut copy.armature {
                for bone in &mut armature.bones {
                    if let Some(ik) = &mut bone.ik {
                        if let Some(target) = ik.target {
                            ik.target = remap(target);
                        }
                    }
                }
            }
            report.objects.push(copy.id);
            self.push_object(copy);
        }
        // Animation: tracks remap; range grows; fps stays.
        if other.animation.fps != self.animation.fps && other.animation.has_keys() {
            report.warnings.push(format!(
                "appended animation was {} fps, scene is {} fps; keys keep their frames",
                other.animation.fps, self.animation.fps
            ));
        }
        for track in &other.animation.tracks {
            if let Some(object) = remap(track.object) {
                let mut copy = track.clone();
                copy.object = object;
                self.animation.tracks.push(copy);
            }
        }
        for track in &other.animation.bone_tracks {
            if let Some(armature) = remap(track.armature) {
                let mut copy = track.clone();
                copy.armature = armature;
                self.animation.bone_tracks.push(copy);
            }
        }
        for track in &other.animation.shape_tracks {
            if let Some(object) = remap(track.object) {
                let mut copy = track.clone();
                copy.object = object;
                self.animation.shape_tracks.push(copy);
            }
        }
        if other.animation.has_keys() {
            self.animation.frame_start =
                self.animation.frame_start.min(other.animation.frame_start);
            self.animation.frame_end = self.animation.frame_end.max(other.animation.frame_end);
        }
        if let Some(first) = report.objects.first() {
            self.selected = Some(*first);
        }
        report
    }

    /// Keep one import together in the tree: when `ids` has
    /// several top-level objects, parent them under a new Empty
    /// called `name` and return it. A single root is already a
    /// tree, so nothing is added.
    pub fn group_roots(&mut self, ids: &[ObjectId], name: &str) -> Option<ObjectId> {
        let mut roots: Vec<ObjectId> = Vec::new();
        for &id in ids {
            if !roots.contains(&id) && self.get(id).is_some_and(|o| o.parent.is_none()) {
                roots.push(id);
            }
        }
        if roots.len() < 2 {
            return None;
        }
        let group = self.alloc_object_id();
        let name = if name.trim().is_empty() {
            "Imported model"
        } else {
            name
        };
        self.push_object(blank_object(
            group,
            name.to_string(),
            ObjectKind::Empty,
            Transform::default(),
        ));
        for root in roots {
            self.set_parent(root, Some(group));
        }
        Some(group)
    }

    /// Append a parsed GLB/OBJ. See module docs for the
    /// mapping and its honest limits. Errors only when there
    /// is nothing to append; partial data appends with
    /// warnings.
    pub fn append_imported(&mut self, imported: ImportedScene) -> Result<AppendReport, String> {
        if imported.nodes.is_empty() && imported.meshes.is_empty() {
            return Err("import contains no nodes or meshes".to_string());
        }
        let mut report = AppendReport {
            warnings: imported.warnings.clone(),
            ..AppendReport::default()
        };
        // Materials first so slots can point at them.
        let mut texture_budget = TextureBudget::for_scene(self);
        let mut material_ids: Vec<MaterialId> = Vec::new();
        for material in &imported.materials {
            let id = self.alloc_material_id();
            let mut copy = material.to_material(id);
            if copy.name.trim().is_empty() {
                copy.name = "Imported Material".to_string();
            }
            match material.alpha_mode {
                ImportedAlphaMode::Mask { cutoff } => report.warnings.push(format!(
                    "material {:?} alpha mask cutoff {cutoff:.2} dropped (alpha kept)",
                    material.name
                )),
                ImportedAlphaMode::Blend => {}
                ImportedAlphaMode::Opaque => {}
            }
            let extra = [
                ("metallic-roughness", &material.metallic_roughness_texture),
                ("normal", &material.normal_texture),
                ("emissive", &material.emissive_texture),
                ("occlusion", &material.occlusion_texture),
            ]
            .iter()
            .filter(|(_, texture)| texture.is_some())
            .map(|(name, _)| *name)
            .collect::<Vec<_>>();
            if !extra.is_empty() {
                report.warnings.push(format!(
                    "material {:?} {} texture(s) dropped (base color only)",
                    material.name,
                    extra.join("/")
                ));
            }
            texture_budget.admit(&mut copy, &mut report);
            self.push_material(copy);
            material_ids.push(id);
            report.materials += 1;
        }
        let default_material = {
            let id = self.alloc_material_id();
            let mut material = Material::default_gray(id);
            material.name = "Imported Default".to_string();
            self.push_material(material);
            report.materials += 1;
            id
        };

        // Joint nodes per skin; a node joint in several skins
        // belongs to the first (warned).
        let mut joint_skin: HashMap<usize, usize> = HashMap::new();
        for (skin_index, skin) in imported.skins.iter().enumerate() {
            for &joint in &skin.joints {
                if joint_skin.insert(joint, skin_index).is_some() {
                    report
                        .warnings
                        .push("a joint belongs to several skins; kept in the first".to_string());
                }
            }
        }
        // World matrices of imported nodes (rest pose).
        let world_of = |nodes: &[crate::import::ImportedNode], mut index: usize| -> Mat4 {
            let mut chain = Vec::new();
            let mut seen = HashSet::new();
            loop {
                if !seen.insert(index) || index >= nodes.len() {
                    break;
                }
                chain.push(nodes[index].local_matrix);
                match nodes[index].parent {
                    Some(parent) => index = parent,
                    None => break,
                }
            }
            chain.iter().rev().fold(Mat4::IDENTITY, |acc, m| acc * *m)
        };
        let node_world: Vec<Mat4> = (0..imported.nodes.len())
            .map(|index| world_of(&imported.nodes, index))
            .collect();

        // Armatures per skin, bones from joints.
        struct SkinInfo {
            armature_id: ObjectId,
            bone_of_joint: HashMap<usize, BoneId>,
        }
        let mut skins: Vec<Option<SkinInfo>> = Vec::new();
        for skin in &imported.skins {
            if skin.joints.is_empty() {
                skins.push(None);
                continue;
            }
            let armature_id = self.alloc_object_id();
            let mut armature = Armature::default();
            let mut bone_of_joint: HashMap<usize, BoneId> = HashMap::new();
            for (order, &joint) in skin.joints.iter().enumerate() {
                if order >= MAX_BONES {
                    report.warnings.push(format!(
                        "skin {:?} has over {MAX_BONES} joints; extras dropped",
                        skin.name
                    ));
                    break;
                }
                bone_of_joint.insert(joint, BoneId(order as u32));
            }
            for (&joint, &bone_id) in &bone_of_joint {
                let node = &imported.nodes[joint];
                let head = node_world[joint].transform_point3(Vec3::ZERO);
                // Tail toward the first child joint, else a
                // short +Z bone (leaf joints).
                let tail = node
                    .children
                    .iter()
                    .find(|child| bone_of_joint.contains_key(child))
                    .map(|child| node_world[*child].transform_point3(Vec3::ZERO))
                    .filter(|tail| (*tail - head).length() > 1e-6)
                    .unwrap_or(head + Vec3::Z * 0.25);
                // Parent bone: nearest ancestor joint in skin.
                let mut parent = None;
                let mut cursor = node.parent;
                let mut guard = 0;
                while let Some(index) = cursor {
                    guard += 1;
                    if guard > imported.nodes.len() {
                        break;
                    }
                    if let Some(&bone) = bone_of_joint.get(&index) {
                        parent = Some(bone);
                        break;
                    }
                    cursor = imported.nodes[index].parent;
                }
                armature.bones.push(Bone {
                    id: bone_id,
                    name: if node.name.trim().is_empty() {
                        format!("Bone {}", bone_id.0)
                    } else {
                        node.name.clone()
                    },
                    head,
                    tail,
                    parent,
                    pose_rotation_deg: Vec3::ZERO,
                    ik: None,
                });
            }
            armature.bones.sort_by_key(|bone| bone.id.0);
            armature.next_bone_id = armature.bones.len() as u32;
            let name = if skin.name.trim().is_empty() {
                "Imported Armature".to_string()
            } else {
                skin.name.clone()
            };
            let mut object = blank_object(
                armature_id,
                name,
                ObjectKind::Armature,
                Transform::default(),
            );
            object.armature = Some(armature);
            report.objects.push(armature_id);
            self.push_object(object);
            skins.push(Some(SkinInfo {
                armature_id,
                bone_of_joint,
            }));
        }

        // Node objects (non-joint), parents remapped to the
        // nearest non-joint ancestor (joint parents are bones,
        // not objects; their transform is baked into the
        // child's local transform via world composition).
        let mut node_object: HashMap<usize, ObjectId> = HashMap::new();
        for (index, node) in imported.nodes.iter().enumerate() {
            if joint_skin.contains_key(&index) && node.mesh.is_none() {
                continue;
            }
            node_object.insert(index, self.alloc_object_id());
        }
        for (index, node) in imported.nodes.iter().enumerate() {
            let Some(&object_id) = node_object.get(&index) else {
                continue;
            };
            // Parent object + local transform. When the parent
            // chain passes through joints, compose world and
            // re-localize under the nearest object ancestor.
            let mut ancestor = node.parent;
            let mut parent_object = None;
            let mut guard = 0;
            while let Some(parent_index) = ancestor {
                guard += 1;
                if guard > imported.nodes.len() {
                    break;
                }
                if let Some(&id) = node_object.get(&parent_index) {
                    parent_object = Some((parent_index, id));
                    break;
                }
                ancestor = imported.nodes[parent_index].parent;
            }
            let local_matrix = match parent_object {
                Some((parent_index, _)) if node.parent == Some(parent_index) => node.local_matrix,
                Some((parent_index, _)) => node_world[parent_index].inverse() * node_world[index],
                None => node_world[index],
            };
            let mut transform = Transform::from_matrix(local_matrix);
            if transform.scale.x <= 0.0 || transform.scale.y <= 0.0 || transform.scale.z <= 0.0 {
                report.warnings.push(format!(
                    "node {:?} has mirrored/zero scale; scale made positive (shape may mirror)",
                    node.name
                ));
                transform.scale = transform.scale.abs().max(Vec3::splat(1e-6));
            }
            let name = if node.name.trim().is_empty() {
                format!("Imported {}", index + 1)
            } else {
                node.name.clone()
            };
            let mut object = match node.mesh.and_then(|mesh| imported.meshes.get(mesh)) {
                Some(mesh) => {
                    let mut object = blank_object(
                        object_id,
                        name,
                        ObjectKind::Mesh(PrimitiveKind::Cube),
                        transform,
                    );
                    let mut edit = mesh.to_edit_mesh();
                    // to_edit_mesh carries slots; colors/UVs
                    // move to the object fields (single source).
                    edit.vertex_colors.clear();
                    edit.uv_corners.clear();
                    object.edited_mesh = Some(Arc::new(edit));
                    object.material_slots = if mesh.material_slots.is_empty() {
                        vec![default_material]
                    } else {
                        mesh.material_slots
                            .iter()
                            .map(|slot| {
                                slot.and_then(|slot| material_ids.get(slot).copied())
                                    .unwrap_or(default_material)
                            })
                            .collect()
                    };
                    if !mesh.colors.is_empty() && mesh.colors.len() == mesh.positions.len() {
                        object.vertex_colors = Some(VertexColors {
                            colors: mesh
                                .colors
                                .iter()
                                .map(|c| c.map(|v| v.clamp(0.0, 1.0)))
                                .collect(),
                        });
                    }
                    if !mesh.uvs.is_empty() && mesh.uvs.len() == mesh.positions.len() {
                        // Per-vertex UVs to per-corner UVs.
                        let corners = mesh
                            .indices
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .map(|triangle| {
                                triangle
                                    .iter()
                                    .map(|&v| mesh.uvs[v as usize])
                                    .collect::<Vec<_>>()
                            })
                            .collect();
                        object.uv_map = Some(Arc::new(UvMap::new(corners)));
                    }
                    // Morph targets -> shape keys.
                    let weights = if !node.morph_weights.is_empty() {
                        &node.morph_weights
                    } else {
                        &mesh.morph_weights
                    };
                    for (target_index, target) in mesh.morph_targets.iter().enumerate() {
                        let raw = weights.get(target_index).copied().unwrap_or(0.0);
                        if !(0.0..=1.0).contains(&raw) {
                            report.warnings.push(format!(
                                "morph {:?} weight {raw:.2} clamped to 0..=1",
                                target.name
                            ));
                        }
                        let mut deltas = target.position_deltas.clone();
                        deltas.resize(mesh.positions.len(), Vec3::ZERO);
                        object.shape_keys.push(ShapeKey {
                            name: if target.name.trim().is_empty() {
                                format!("Morph {}", target_index + 1)
                            } else {
                                target.name.clone()
                            },
                            value: raw.clamp(0.0, 1.0),
                            deltas,
                        });
                    }
                    // Skin binding + vertex groups.
                    if let Some(skin_index) = node.skin {
                        if let Some(Some(skin)) = skins.get(skin_index) {
                            object.armature_binding = Some(ArmatureBinding {
                                armature: skin.armature_id,
                                bind_mesh_world: node_world[index],
                                bind_armature_world: Mat4::IDENTITY,
                            });
                            if !mesh.joints.is_empty()
                                && mesh.joints.len() == mesh.positions.len()
                                && mesh.weights.len() == mesh.positions.len()
                            {
                                let skin_data = &imported.skins[skin_index];
                                for (joint_order, &joint_node) in
                                    skin_data.joints.iter().enumerate()
                                {
                                    let Some(&bone_id) = skin.bone_of_joint.get(&joint_node) else {
                                        continue;
                                    };
                                    let bone_name = imported.nodes[joint_node].name.clone();
                                    let weights: Vec<f32> = mesh
                                        .joints
                                        .iter()
                                        .zip(&mesh.weights)
                                        .map(|(joints, weights)| {
                                            joints
                                                .iter()
                                                .zip(weights)
                                                .filter(|(joint, _)| {
                                                    **joint as usize == joint_order
                                                })
                                                .map(|(_, weight)| *weight)
                                                .sum()
                                        })
                                        .collect();
                                    object.vertex_groups.push(VertexGroup {
                                        name: if bone_name.trim().is_empty() {
                                            format!("Bone {}", bone_id.0)
                                        } else {
                                            bone_name
                                        },
                                        bone: Some(bone_id),
                                        weights,
                                    });
                                }
                            } else if !mesh.joints.is_empty() {
                                report.warnings.push(
                                    "skin weights did not match vertices and were dropped"
                                        .to_string(),
                                );
                            }
                        }
                    }
                    object
                }
                None => blank_object(object_id, name, ObjectKind::Empty, transform),
            };
            object.parent = parent_object.map(|(_, id)| id);
            report.objects.push(object_id);
            self.push_object(object);
        }

        // Animation: sample the first clip at scene fps.
        if imported.animations.len() > 1 {
            report.warnings.push(format!(
                "{} animations in file; only the first ({:?}) appended (one timeline)",
                imported.animations.len(),
                imported.animations[0].name
            ));
        }
        if let Some(animation) = imported.animations.first() {
            self.sample_imported_animation(
                &imported,
                animation,
                &node_object,
                &joint_skin,
                &skins
                    .iter()
                    .map(|skin| {
                        skin.as_ref()
                            .map(|skin| (skin.armature_id, &skin.bone_of_joint))
                    })
                    .collect::<Vec<_>>(),
                &node_world,
                &mut report,
            );
        }
        if let Some(first) = report
            .objects
            .iter()
            .find(|id| self.get(**id).is_some_and(|o| o.has_geometry()))
            .or(report.objects.first())
        {
            self.selected = Some(*first);
        }
        Ok(report)
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_imported_animation(
        &mut self,
        imported: &ImportedScene,
        animation: &crate::import::ImportedAnimation,
        node_object: &HashMap<usize, ObjectId>,
        joint_skin: &HashMap<usize, usize>,
        skins: &[Option<(ObjectId, &HashMap<usize, BoneId>)>],
        node_world: &[Mat4],
        report: &mut AppendReport,
    ) {
        let fps = self.animation.fps.max(1) as f32;
        let duration = animation.duration_secs.max(0.0);
        let frames = ((duration * fps).round() as i32).max(0);
        let start = self.animation.frame_start;
        if animation
            .channels
            .iter()
            .any(|c| c.interpolation == ImportedInterpolation::CubicSpline)
        {
            report.warnings.push(
                "cubic-spline animation sampled at fps (tangents become linear keys)".to_string(),
            );
        }
        if animation
            .channels
            .iter()
            .any(|c| c.interpolation == ImportedInterpolation::Step)
        {
            report
                .warnings
                .push("step animation sampled at fps (holds become linear keys)".to_string());
        }
        // Channel lookup by (node, path).
        let channel = |node: usize, path: ImportedPath| {
            animation
                .channels
                .iter()
                .find(|c| c.node == node && c.path == path)
        };
        let sample_vec3 = |node: usize, path: ImportedPath, time: f32| -> Option<Vec3> {
            let channel = channel(node, path)?;
            let values = match &channel.values {
                ImportedValues::Translation(values) | ImportedValues::Scale(values)
                    if !values.is_empty() =>
                {
                    values
                }
                _ => return None,
            };
            Some(sample_series(&channel.times, values, time, |a, b, t| {
                a.lerp(*b, t)
            }))
        };
        let sample_quat = |node: usize, time: f32| -> Option<Quat> {
            let channel = channel(node, ImportedPath::Rotation)?;
            let ImportedValues::Rotation(values) = &channel.values else {
                return None;
            };
            if values.is_empty() {
                return None;
            }
            Some(sample_series(&channel.times, values, time, |a, b, t| {
                a.slerp(*b, t).normalize()
            }))
        };
        // Animated local matrix of a node at time t.
        let local_at = |index: usize, time: f32| -> Mat4 {
            let node = &imported.nodes[index];
            let rest = Transform::from_matrix(node.local_matrix);
            let location =
                sample_vec3(index, ImportedPath::Translation, time).unwrap_or(rest.location);
            let rotation = sample_quat(index, time).unwrap_or_else(|| rest.rotation_quat());
            let scale = sample_vec3(index, ImportedPath::Scale, time).unwrap_or(rest.scale);
            Mat4::from_scale_rotation_translation(scale, rotation, location)
        };
        let world_at = |index: usize, time: f32| -> Mat4 {
            let mut chain = Vec::new();
            let mut cursor = Some(index);
            let mut guard = 0;
            while let Some(i) = cursor {
                guard += 1;
                if guard > imported.nodes.len() {
                    break;
                }
                chain.push(local_at(i, time));
                cursor = imported.nodes[i].parent;
            }
            chain.iter().rev().fold(Mat4::IDENTITY, |acc, m| acc * *m)
        };

        // Object TRS tracks for animated non-joint nodes.
        let animated_nodes: HashSet<usize> = animation.channels.iter().map(|c| c.node).collect();
        for &index in &animated_nodes {
            if joint_skin.contains_key(&index) {
                continue;
            }
            let Some(&object_id) = node_object.get(&index) else {
                continue;
            };
            let has_trs = [
                ImportedPath::Translation,
                ImportedPath::Rotation,
                ImportedPath::Scale,
            ]
            .iter()
            .any(|path| channel(index, *path).is_some());
            if has_trs {
                let mut track = ObjectAnimation {
                    object: object_id,
                    location: Vec::new(),
                    rotation: Vec::new(),
                    scale: Vec::new(),
                };
                // Local transform as appended (parent may be a
                // joint chain: sample world, re-localize under
                // the appended parent's rest world).
                let parent_world_rest = self
                    .get(object_id)
                    .and_then(|o| o.parent)
                    .map(|parent| self.world_matrix(parent))
                    .unwrap_or(Mat4::IDENTITY);
                for frame in 0..=frames {
                    let time = frame as f32 / fps;
                    let local = if imported.nodes[index].parent.is_some()
                        && node_object.contains_key(&imported.nodes[index].parent.unwrap())
                    {
                        local_at(index, time)
                    } else {
                        parent_world_rest.inverse() * world_at(index, time)
                    };
                    let transform = Transform::from_matrix(local);
                    let key_frame = start + frame;
                    track.location.push(Keyframe {
                        frame: key_frame,
                        value: transform.location,
                        interpolation: Interpolation::Linear,
                    });
                    track.rotation.push(Keyframe {
                        frame: key_frame,
                        value: transform.rotation_deg,
                        interpolation: Interpolation::Linear,
                    });
                    track.scale.push(Keyframe {
                        frame: key_frame,
                        value: transform.scale.abs().max(Vec3::splat(1e-6)),
                        interpolation: Interpolation::Linear,
                    });
                }
                self.animation.tracks.push(track);
            }
            // Morph weight channels -> shape tracks.
            if let Some(channel) = channel(index, ImportedPath::MorphWeights) {
                if let ImportedValues::MorphWeights(rows) = &channel.values {
                    if rows.is_empty() {
                        continue;
                    }
                    let key_names: Vec<String> = self
                        .get(object_id)
                        .map(|o| o.shape_keys.iter().map(|k| k.name.clone()).collect())
                        .unwrap_or_default();
                    for (target, name) in key_names.iter().enumerate() {
                        let mut values = Vec::new();
                        for frame in 0..=frames {
                            let time = frame as f32 / fps;
                            let row = sample_series(&channel.times, rows, time, |a, b, t| {
                                a.iter()
                                    .zip(b)
                                    .map(|(x, y)| x + (y - x) * t)
                                    .collect::<Vec<_>>()
                            });
                            values.push(Keyframe {
                                frame: start + frame,
                                value: Vec3::new(
                                    row.get(target).copied().unwrap_or(0.0).clamp(0.0, 1.0),
                                    0.0,
                                    0.0,
                                ),
                                interpolation: Interpolation::Linear,
                            });
                        }
                        self.animation.shape_tracks.push(ShapeTrack {
                            object: object_id,
                            key_name: name.clone(),
                            values,
                        });
                    }
                }
            }
        }

        // Bone tracks: desired pose orientation from animated
        // joint world vs rest world (see module docs).
        for (skin_index, skin) in skins.iter().enumerate() {
            let Some((armature_id, bone_of_joint)) = skin else {
                continue;
            };
            let Some(armature) = self.get(*armature_id).and_then(|o| o.armature.clone()) else {
                continue;
            };
            // Joints in bone order (parents before children is
            // not guaranteed; iterate until resolved per frame).
            let joints: Vec<usize> = imported.skins[skin_index]
                .joints
                .iter()
                .copied()
                .filter(|joint| bone_of_joint.contains_key(joint))
                .collect();
            let mut tracks: HashMap<BoneId, Vec<Keyframe>> = HashMap::new();
            for frame in 0..=frames {
                let time = frame as f32 / fps;
                // Desired pose orientation per bone.
                let mut desired: HashMap<BoneId, Quat> = HashMap::new();
                for &joint in &joints {
                    let bone_id = bone_of_joint[&joint];
                    let bone = armature.bone(bone_id).expect("bone exists");
                    let rest_q = bone.rest_matrix().to_scale_rotation_translation().1;
                    let animated_world = world_at(joint, time);
                    let skin_matrix = animated_world * node_world[joint].inverse();
                    let skin_q = skin_matrix.to_scale_rotation_translation().1;
                    desired.insert(bone_id, (skin_q * rest_q).normalize());
                }
                for &joint in &joints {
                    let bone_id = bone_of_joint[&joint];
                    let bone = armature.bone(bone_id).expect("bone exists");
                    let rest_q = bone.rest_matrix().to_scale_rotation_translation().1;
                    let parent_factor = match bone.parent {
                        Some(parent) => {
                            let parent_bone = armature.bone(parent).expect("parent exists");
                            let parent_rest_q =
                                parent_bone.rest_matrix().to_scale_rotation_translation().1;
                            desired[&parent] * parent_rest_q.inverse()
                        }
                        None => Quat::IDENTITY,
                    };
                    let degrees = crate::constraints::pose_degrees_for(
                        desired[&bone_id],
                        rest_q,
                        parent_factor,
                    );
                    tracks.entry(bone_id).or_default().push(Keyframe {
                        frame: start + frame,
                        value: degrees,
                        interpolation: Interpolation::Linear,
                    });
                }
            }
            for (bone, rotation) in tracks {
                // Skip tracks that never move (rest pose).
                if rotation.iter().all(|key| key.value.length() < 1e-4) {
                    continue;
                }
                self.animation.bone_tracks.push(BoneTrack {
                    armature: *armature_id,
                    bone,
                    rotation,
                });
            }
        }
        if frames > 0 {
            self.animation.frame_end = self.animation.frame_end.max(start + frames);
            report.warnings.push(format!(
                "animation {:?} sampled at {} fps into {} frames",
                animation.name,
                self.animation.fps,
                frames + 1
            ));
        }
    }
}

/// Sample a key series at `time`, linear between keys, held
/// outside the range.
fn sample_series<T: Clone>(
    times: &[f32],
    values: &[T],
    time: f32,
    blend: impl Fn(&T, &T, f32) -> T,
) -> T {
    if values.is_empty() {
        panic!("sample_series needs values");
    }
    if times.is_empty() || time <= times[0] {
        return values[0].clone();
    }
    for i in 1..times.len().min(values.len()) {
        if time <= times[i] {
            let span = (times[i] - times[i - 1]).max(1e-9);
            let t = ((time - times[i - 1]) / span).clamp(0.0, 1.0);
            return blend(&values[i - 1], &values[i], t);
        }
    }
    values[values.len() - 1].clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::OrbitCamera;
    use crate::constraints::{AxisMask, Constraint, ObjectConstraint};
    use crate::export::{export_glb, export_obj};
    use crate::geometry_nodes::{GeometryNodeGraph, GeometryNodeKind};
    use crate::import::import_glb;
    use crate::paint::VertexColors;
    use crate::project::{load_json, save_json};
    use crate::rig::BoneIk;
    use crate::text::TextFont;
    use crate::uv::{smart_unwrap, SmartUnwrapSettings};

    fn phase7_scene() -> (Scene, ObjectId, ObjectId, ObjectId) {
        let mut scene = Scene::starter();
        let cube = ObjectId(0);
        let armature = scene.add_armature();
        let root_bone = scene
            .get(armature)
            .unwrap()
            .armature
            .as_ref()
            .unwrap()
            .bones[0]
            .id;
        let tip = scene
            .get_mut(armature)
            .unwrap()
            .armature
            .as_mut()
            .unwrap()
            .add_bone("Tip", Vec3::Z, Vec3::Z * 2.0, Some(root_bone))
            .unwrap();
        scene
            .get_mut(armature)
            .unwrap()
            .armature
            .as_mut()
            .unwrap()
            .bone_mut(tip)
            .unwrap()
            .ik = Some(BoneIk {
            target: Some(cube),
            influence: 0.75,
            stretch: true,
        });
        let text = scene.add_text();
        {
            let object = scene.get_mut(text).unwrap();
            object.parent = Some(cube);
            let data = object.text.as_mut().unwrap();
            data.body = "a".to_string();
            data.font = TextFont::DejaVu;
        }
        let base = scene.get(cube).unwrap().base_mesh().unwrap();
        let unwrap = smart_unwrap(&base, SmartUnwrapSettings::default()).unwrap();
        let seam = base.edges()[0];
        let mut graph = GeometryNodeGraph::new();
        graph.nodes.clear();
        graph.connections.clear();
        graph.next_id = 1;
        let input = graph.add_node(GeometryNodeKind::Input, [0.0, 0.0]).unwrap();
        let array = graph
            .add_node(
                GeometryNodeKind::ArrayTransform {
                    count: 2,
                    offset: [3.0, 0.0, 0.0],
                    rotation_deg: [0.0; 3],
                    scale: [1.0; 3],
                },
                [260.0, 0.0],
            )
            .unwrap();
        let realize = graph
            .add_node(GeometryNodeKind::Realize, [520.0, 0.0])
            .unwrap();
        let output = graph
            .add_node(GeometryNodeKind::Output, [780.0, 0.0])
            .unwrap();
        graph
            .add_connection(input, "geometry", array, "geometry")
            .unwrap();
        graph
            .add_connection(array, "instances", realize, "instances")
            .unwrap();
        graph
            .add_connection(realize, "geometry", output, "geometry")
            .unwrap();
        let object = scene.get_mut(cube).unwrap();
        object.geometry_nodes = Some(graph);
        object.uv_map = Some(Arc::new(unwrap.uv));
        object.uv_seams.mark(seam.0, seam.1);
        object.vertex_colors = Some(VertexColors::new(base.vertices.len(), [1.0, 0.0, 0.0, 1.0]));
        object.constraints.push(ObjectConstraint::new(
            Some(armature),
            Constraint::CopyLocation {
                target: Vec3::ZERO,
                offset: Vec3::new(0.0, 0.0, 1.0),
                axes: AxisMask::ALL,
                influence: 1.0,
            },
        ));
        (scene, cube, armature, text)
    }

    #[test]
    fn phase7_project_round_trip_and_append_remaps_references() {
        let (scene, cube, armature, text) = phase7_scene();
        let evaluated = scene.get(cube).unwrap().evaluated_mesh().unwrap().unwrap();
        assert_eq!(evaluated.vertices.len(), 16, "geometry array copies cube");
        assert_eq!(evaluated.vertex_colors.len(), 16);
        assert!(evaluated
            .vertex_colors
            .iter()
            .all(|color| *color == [1.0, 0.0, 0.0, 1.0]));
        assert!(!scene
            .get(text)
            .unwrap()
            .evaluated_mesh()
            .unwrap()
            .unwrap()
            .vertices
            .is_empty());

        let saved = save_json("Phase7", &scene, &OrbitCamera::starter()).unwrap();
        assert!(saved.contains(r#""version": 7"#), "{saved}");
        let old = saved.replace(r#""version": 7"#, r#""version": 6"#);
        assert!(load_json(&old).is_err(), "v7 fields rejected in v6 file");
        let (_name, loaded, _camera) = load_json(&saved).unwrap();
        let loaded_cube = loaded.get(cube).unwrap();
        assert!(loaded_cube.geometry_nodes.is_some());
        assert!(loaded_cube.uv_map.is_some());
        assert_eq!(loaded_cube.uv_seams.len(), 1);
        assert_eq!(loaded_cube.vertex_colors.as_ref().unwrap().colors.len(), 8);
        assert_eq!(loaded_cube.constraints[0].target, Some(armature));
        assert_eq!(
            loaded.get(text).unwrap().text.as_ref().unwrap().font,
            TextFont::DejaVu
        );
        assert!(loaded
            .get(armature)
            .unwrap()
            .armature
            .as_ref()
            .unwrap()
            .bones
            .iter()
            .any(|bone| bone.ik.as_ref().is_some_and(|ik| ik.target == Some(cube))));

        let mut host = Scene::starter();
        let report = host.append_scene(loaded);
        assert_eq!(report.objects.len(), scene.objects().len());
        let appended: HashSet<ObjectId> = report.objects.iter().copied().collect();
        let appended_cube = report
            .objects
            .iter()
            .copied()
            .find(|id| host.get(*id).is_some_and(|o| o.geometry_nodes.is_some()))
            .unwrap();
        assert!(appended.contains(
            &host.get(appended_cube).unwrap().constraints[0]
                .target
                .unwrap()
        ));
        let appended_text = report
            .objects
            .iter()
            .copied()
            .find(|id| host.get(*id).is_some_and(|o| o.is_text()))
            .unwrap();
        assert_eq!(host.get(appended_text).unwrap().parent, Some(appended_cube));
        assert!(report.objects.iter().any(|id| {
            host.get(*id)
                .and_then(|o| o.armature.as_ref())
                .is_some_and(|armature| {
                    armature.bones.iter().any(|bone| {
                        bone.ik
                            .as_ref()
                            .is_some_and(|ik| ik.target == Some(appended_cube))
                    })
                })
        }));
    }

    #[test]
    fn imported_glb_append_keeps_colors_skin_morph_and_sampled_animation() {
        let mut source = Scene::starter();
        let cube = ObjectId(0);
        let armature = source.add_armature();
        let root_bone = source
            .get(armature)
            .unwrap()
            .armature
            .as_ref()
            .unwrap()
            .bones[0]
            .id;
        source
            .get_mut(armature)
            .unwrap()
            .armature
            .as_mut()
            .unwrap()
            .add_bone("Tip", Vec3::Z, Vec3::Z * 2.0, Some(root_bone));
        assert!(source.bind_mesh_to_armature(cube, armature));
        let count = source
            .get(cube)
            .unwrap()
            .base_mesh()
            .unwrap()
            .vertices
            .len();
        let all: Vec<u32> = (0..count as u32).collect();
        source.assign_vertex_weights(cube, root_bone, "Bone", &all, 1.0);
        source.get_mut(cube).unwrap().vertex_colors =
            Some(VertexColors::new(count, [0.0, 1.0, 0.0, 1.0]));
        let key = source.add_shape_key(cube, "Stretch").unwrap();
        source.get_mut(cube).unwrap().shape_keys[key].value = 0.5;
        source.get_mut(cube).unwrap().shape_keys[key].deltas =
            vec![Vec3::new(0.0, 0.0, 0.5); count];
        source.animation.insert_bone_key(
            armature,
            root_bone,
            1,
            Vec3::ZERO,
            crate::animation::Interpolation::Linear,
        );
        source.animation.insert_bone_key(
            armature,
            root_bone,
            13,
            Vec3::new(45.0, 0.0, 0.0),
            crate::animation::Interpolation::Linear,
        );
        source.animation.insert_shape_key(
            cube,
            "Stretch",
            1,
            0.0,
            crate::animation::Interpolation::Linear,
        );
        source.animation.insert_shape_key(
            cube,
            "Stretch",
            13,
            1.0,
            crate::animation::Interpolation::Linear,
        );

        let glb = export_glb(&source);
        assert!(String::from_utf8_lossy(&glb).contains("COLOR_0"));
        let obj = export_obj(&source);
        assert!(
            obj.lines()
                .any(|line| line.starts_with("v ") && line.ends_with("0.000000 1.000000 0.000000")),
            "{obj}"
        );

        let imported = import_glb(&glb).unwrap();
        let mut host = Scene::starter();
        let report = host.append_imported(imported).unwrap();
        assert!(report.objects.len() >= 2, "{report:?}");
        let appended_cube = report
            .objects
            .iter()
            .copied()
            .find(|id| host.get(*id).is_some_and(|o| o.is_mesh()))
            .unwrap();
        let object = host.get(appended_cube).unwrap();
        assert!(object.armature_binding.is_some());
        assert!(!object.vertex_groups.is_empty());
        assert_eq!(object.shape_keys.len(), 1);
        assert!(object
            .vertex_colors
            .as_ref()
            .is_some_and(|colors| colors.colors.iter().all(|c| c[1] > 0.9)));
        assert!(!host.animation.bone_tracks.is_empty());
        assert!(!host.animation.shape_tracks.is_empty());
        assert!(report
            .warnings
            .iter()
            .any(|warning| warning.contains("sampled at")));
    }

    #[test]
    fn constraints_and_ik_drive_scene_evaluation() {
        let mut scene = Scene::starter();
        let cube = ObjectId(0);
        let target = scene.add_primitive(PrimitiveKind::Sphere);
        scene.get_mut(target).unwrap().transform.location = Vec3::new(4.0, 0.0, 1.0);
        scene
            .get_mut(cube)
            .unwrap()
            .constraints
            .push(ObjectConstraint::new(
                Some(target),
                Constraint::CopyLocation {
                    target: Vec3::ZERO,
                    offset: Vec3::ZERO,
                    axes: AxisMask::ALL,
                    influence: 1.0,
                },
            ));
        assert!(
            (scene.world_matrix(cube).transform_point3(Vec3::ZERO) - Vec3::new(4.0, 0.0, 1.0))
                .length()
                < 1e-5
        );

        let armature = scene.add_armature();
        let root = scene
            .get(armature)
            .unwrap()
            .armature
            .as_ref()
            .unwrap()
            .bones[0]
            .id;
        let tip = scene
            .get_mut(armature)
            .unwrap()
            .armature
            .as_mut()
            .unwrap()
            .add_bone("Tip", Vec3::Z, Vec3::Z * 2.0, Some(root))
            .unwrap();
        scene.get_mut(target).unwrap().transform.location = Vec3::new(1.0, 0.0, 1.0);
        scene
            .get_mut(armature)
            .unwrap()
            .armature
            .as_mut()
            .unwrap()
            .bone_mut(tip)
            .unwrap()
            .ik = Some(BoneIk {
            target: Some(target),
            influence: 1.0,
            stretch: false,
        });
        let root_pose = scene.bone_pose_deg(armature, root, None);
        let tip_pose = scene.bone_pose_deg(armature, tip, None);
        assert!(
            root_pose.length() + tip_pose.length() > 1.0,
            "{root_pose} {tip_pose}"
        );
    }

    #[test]
    fn several_roots_share_one_parent_and_one_root_is_left_alone() {
        let mut scene = Scene::starter();
        let a = scene.add_primitive(PrimitiveKind::Cube);
        let b = scene.add_primitive(PrimitiveKind::Cone);
        scene.get_mut(a).unwrap().transform.location = Vec3::new(1.0, 2.0, 3.0);
        let world_before = scene.world_matrix(a);
        // One root (even listed twice) is already a tree.
        assert!(scene.group_roots(&[a, a], "one").is_none());
        let group = scene.group_roots(&[a, b], "model").expect("group");
        assert_eq!(scene.get(a).and_then(|o| o.parent), Some(group));
        assert_eq!(scene.get(b).and_then(|o| o.parent), Some(group));
        assert_eq!(scene.get(group).map(|o| o.name.as_str()), Some("model"));
        // The identity group must not move the parts.
        assert_eq!(scene.world_matrix(a), world_before);
    }
}
