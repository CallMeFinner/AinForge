//! Export to OBJ, GLB (binary glTF) and RBXMX (Roblox model XML).
//!
//! Common rules: only effectively-visible meshes export, world
//! transforms are baked in, and forge-core's Z-up space converts
//! to the Y-up space all three formats expect via
//! `(x, y, z) -> (x, z, -y)` — a proper rotation (det +1), so
//! winding and handedness survive. A mirrored object (negative
//! determinant from its scale chain) flips triangle winding in
//! OBJ/GLB so front faces stay outward. Exporters never emit
//! NaN/inf or control characters: non-finite values sanitize to
//! 0 and control characters are stripped from names, because the
//! export APIs return bytes, not `Result`, and a corrupt file is
//! worse than a collapsed object.
//!
//! Animation (Phase 4): when the scene has keyframes, GLB
//! switches from world-baked
//! geometry to a node hierarchy: local geometry, one node per
//! visible object (meshes, cameras with a glTF perspective
//! camera, lights as plain nodes), children nested, and one
//! animation whose TRS channels are *sampled at every timeline
//! frame* at the project fps. Sampling is how easing survives:
//! glTF samplers here are LINEAR, and the eased curve is baked
//! into the per-frame values, so playback in any viewer matches
//! the viewport. Node TRS cannot carry shear (non-uniformly
//! scaled rotated parent); OBJ keeps the baked shear. OBJ and
//! RBXMX are static formats: they export the pose at the
//! editor's current frame (`export_obj_at` /
//! `export_rbxmx_at`), which the export menu states.
//!
//! Edited and modified objects export their evaluated mesh
//! (edited geometry with the modifier stack applied, flat-shaded)
//! to OBJ and GLB; pristine primitives keep their smooth
//! normals. Materials travel with the shape: OBJ writes
//! box-projected `vt` UVs and `usemtl` groups per slot (no
//! `.mtl` file — a comment block carries the PBR numbers, and
//! textures do not embed in OBJ), GLB writes full glTF PBR
//! materials with embedded textures, one primitive per used
//! slot. RBXMX carries slot 0's color and transparency on the
//! Part; per-face materials and textures do not survive there.
//! An object whose evaluated mesh has no faces (every face
//! deleted in edit mode) is skipped by GLB and writes only its
//! name line to OBJ. If modifier evaluation fails (invalid
//! parameters can only arrive by bypassing project validation),
//! export falls back to the unmodified base mesh rather than
//! failing, matching the sanitize-don't-fail rule above.
//!
//! Curve and text objects export their evaluated mesh to
//! OBJ/GLB like edited meshes; RBXMX gets a Block placeholder
//! sized to the evaluated bounds. Material node graphs are
//! AinForge-native: GLB/OBJ/RBXMX bake one CPU sample at UV
//! (0.5, 0.5) for base color/metallic/roughness/emissive/
//! alpha (the texture still embeds in GLB when the graph has
//! an image-texture node), so procedural patterns do not
//! survive export — the viewport and .aforge carry the graph.
//!
//! RBXMX approximations, also surfaced in the export UI: Roblox
//! has no cone or torus part, so Cone exports as a Cylinder with
//! the base diameter and Torus as a flat Block placeholder. Plane
//! exports as a Block with 0.2-stud thickness (Roblox parts cannot
//! be paper-thin). Sphere exports as a Ball with per-axis size;
//! Roblox may equalize the axes in Studio. Edited or modified
//! objects likewise export as the Part for their primitive kind:
//! edit-mode shape does not survive into RBXMX until a MeshPart
//! path exists, so an extruded cube still arrives as a Block of
//! the object's transform size. OBJ/GLB carry the real shape.

use std::collections::{HashMap, HashSet};

use glam::{Mat3, Mat4, Quat, Vec3};

use crate::animation::Channel;
use crate::edit_mesh::EditMesh;
use crate::material::{Material, MaterialId};
use crate::material_nodes::NodeKind;
use crate::mesh::primitive_mesh;
use crate::rig::{normalize_influences, BoneId};
use crate::scene::{ObjectId, PrimitiveKind, Scene, Transform};

#[derive(Clone)]
struct ExportObject {
    id: ObjectId,
    name: String,
    /// Primitive kind for meshes; `None` for curve/text,
    /// whose evaluated mesh is always present.
    kind: Option<PrimitiveKind>,
    parent: Option<ObjectId>,
    world: Mat4,
    /// Evaluated edit-mode mesh for edited/modified objects.
    /// `None` keeps the pristine primitive path (shared geometry,
    /// smooth normals, double-sided plane triangles in OBJ).
    evaluated: Option<EditMesh>,
    /// Material slots, copied from the object.
    slots: Vec<MaterialId>,
    /// Skin/morph attributes for the GLB hierarchy path.
    /// `None` bakes deformation into the geometry instead.
    deformation: Option<ExportDeformation>,
    /// Local evaluated bounds for curve/text (RBXMX Block
    /// placeholder size/offset). `None` for meshes.
    bounds: Option<(Vec3, Vec3)>,
}

/// Per-corner skin/morph attributes matching the triangulated
/// geometry `baked_geometry` produces for the same object.
#[derive(Clone)]
struct ExportDeformation {
    /// JOINTS_0 per geometry vertex (bone indices).
    joints: Vec<[u16; 4]>,
    /// WEIGHTS_0 per geometry vertex, normalized.
    weights: Vec<[f32; 4]>,
    /// Morph targets: (name, POSITION deltas per vertex, Y-up).
    morphs: Vec<(String, Vec<Vec3>)>,
    /// Current morph weights (mesh.weights / node.weights).
    morph_weights: Vec<f32>,
    skinned: bool,
}

fn exported_objects(scene: &Scene, frame: Option<f32>) -> Vec<ExportObject> {
    scene
        .objects()
        .iter()
        .filter_map(|object| {
            if !object.has_geometry() {
                return None;
            }
            let kind = object.primitive();
            if !scene.effectively_visible(object.id) {
                return None;
            }
            // Edited/modified objects bake their evaluated mesh;
            // evaluation failure falls back to the base mesh (see
            // module docs), never to a failed export.
            let evaluated = if object.is_edited()
                || object.is_curve()
                || object.is_text()
                || object.has_active_modifiers()
                || object.has_deformation()
                || object.has_geometry_nodes()
                || object.has_paint_data()
            {
                // Deformed (shape + skin + modifiers) at the
                // export frame; OBJ/RBXMX and static GLB bake
                // this. The GLB hierarchy path replaces it with
                // base geometry + skin/morph attributes.
                match scene.deformed_mesh_at(object.id, frame) {
                    Some(Ok(mesh)) => Some(mesh),
                    _ => object.base_mesh(),
                }
            } else {
                None
            };
            let bounds = if object.is_curve() || object.is_text() {
                object.local_bounds()
            } else {
                None
            };
            Some(ExportObject {
                id: object.id,
                name: object.name.clone(),
                kind,
                parent: object.parent,
                world: scene.world_matrix_at(object.id, frame),
                evaluated,
                slots: object.material_slots.clone(),
                deformation: None,
                bounds,
            })
        })
        .collect()
}

/// Z-up (forge-core) to Y-up (export formats).
fn zup_to_yup(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.z, -v.y)
}

fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn sanitize(v: Vec3) -> Vec3 {
    Vec3::new(
        finite_or_zero(v.x),
        finite_or_zero(v.y),
        finite_or_zero(v.z),
    )
}

/// Baked export geometry: positions, normals, UVs, indices,
/// per-triangle material slots (all Y-up, world space).
type BakedGeometry = (
    Vec<Vec3>,
    Vec<Vec3>,
    Vec<[f32; 2]>,
    Vec<u32>,
    Vec<u16>,
    Vec<[f32; 4]>,
);

/// World-space, Y-up positions, normals, UVs, indices, and the
/// material slot of each triangle for one object.
fn baked_geometry(object: &ExportObject) -> BakedGeometry {
    let mesh = match &object.evaluated {
        Some(evaluated) => evaluated.to_mesh_data(),
        None => primitive_mesh(object.kind.expect("pristine path is a mesh")),
    };
    let linear = Mat3::from_mat4(object.world);
    let determinant = linear.determinant();
    // Inverse-transpose keeps normals correct under non-uniform
    // scale. A zero scale axis makes it singular; fall back to the
    // plain linear part rather than emitting NaNs.
    let normal_matrix = if determinant.abs() > 1e-12 {
        linear.inverse().transpose()
    } else {
        linear
    };
    let positions = mesh
        .positions
        .iter()
        .map(|p| sanitize(zup_to_yup(object.world.transform_point3(*p))))
        .collect();
    let normals = mesh
        .normals
        .iter()
        .map(|n| sanitize(zup_to_yup((normal_matrix * *n).normalize_or_zero())))
        .collect();
    // A mirrored transform (negative determinant, e.g. scale
    // (-1, 1, 1) anywhere in the chain) reverses handedness:
    // without flipping each triangle's winding, front faces would
    // point inward and the mesh would render inside-out. The
    // inverse-transpose normals already point outward.
    let uvs = (0..mesh.positions.len())
        .map(|index| {
            let uv = mesh.uv(index);
            [finite_or_zero(uv[0]), finite_or_zero(uv[1])]
        })
        .collect();
    let triangle_slots = (0..mesh.indices.len() / 3)
        .map(|triangle| mesh.triangle_material(triangle))
        .collect();
    let mut indices = mesh.indices;
    if determinant < 0.0 {
        for triangle in indices.as_chunks_mut::<3>().0 {
            triangle.swap(1, 2);
        }
    }
    // Vertex colors (Phase 7), sanitized to 0..=1; empty when
    // the mesh is unpainted so exporters can omit COLOR_0.
    let colors = if mesh.colors.len() == mesh.positions.len() && !mesh.colors.is_empty() {
        mesh.colors
            .iter()
            .map(|color| color.map(|v| finite_or_zero(v).clamp(0.0, 1.0)))
            .collect()
    } else {
        Vec::new()
    };
    (positions, normals, uvs, indices, triangle_slots, colors)
}

/// Slot indices actually used by a triangle list, in order of
/// first appearance, so exporters emit stable groups.
fn used_slots(triangle_slots: &[u16]) -> Vec<u16> {
    let mut slots: Vec<u16> = Vec::new();
    for &slot in triangle_slots {
        if !slots.contains(&slot) {
            slots.push(slot);
        }
    }
    slots
}

/// The library material behind one slot of an object, falling
/// back to the first library material (then a gray) when the
/// slot dangles — export sanitizes instead of failing.
fn slot_material<'a>(scene: &'a Scene, object: &ExportObject, slot: u16) -> Option<&'a Material> {
    object
        .slots
        .get(slot as usize)
        .and_then(|id| scene.material(*id))
        .or_else(|| scene.materials().first())
}

/// Flat PBR values an exporter writes for one material. A
/// node graph bakes to one CPU sample at UV (0.5, 0.5),
/// view-facing (module docs); an invalid graph falls back to
/// the flat fields rather than failing the export.
struct BakedMaterial {
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
    emissive: [f32; 3],
    emissive_strength: f32,
}

fn baked_material(material: &Material) -> BakedMaterial {
    if let Some(graph) = &material.node_graph {
        if let Ok(sample) = graph.evaluate_cpu([0.5, 0.5], 1.0) {
            // glTF emissiveFactor components cap at 1; the
            // excess rides in emissive strength.
            let peak = sample.emissive.iter().copied().fold(0.0_f32, f32::max);
            let (emissive, emissive_strength) = if peak > 1.0 {
                (sample.emissive.map(|v| v / peak), peak.min(100.0))
            } else {
                (sample.emissive, 1.0)
            };
            return BakedMaterial {
                base_color: [
                    sample.base_color[0],
                    sample.base_color[1],
                    sample.base_color[2],
                    sample.alpha,
                ],
                metallic: sample.metallic,
                roughness: sample.roughness,
                emissive,
                emissive_strength,
            };
        }
    }
    BakedMaterial {
        base_color: material.base_color,
        metallic: material.metallic,
        roughness: material.roughness,
        emissive: material.emissive,
        emissive_strength: material.emissive_strength,
    }
}

/// Whether the material's texture ships in GLB: always for a
/// flat material, and for a node graph only when an
/// image-texture node actually reads it.
fn texture_kept(material: &Material) -> bool {
    if material.texture.is_none() {
        return false;
    }
    match &material.node_graph {
        None => true,
        Some(graph) => graph
            .nodes
            .iter()
            .any(|node| matches!(node.kind, NodeKind::ImageTexture)),
    }
}

fn clean_name(name: &str) -> String {
    name.chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect()
}

fn fmt_fixed(v: f32) -> String {
    // Fold -0.000000 so diffs of exported files stay clean, and
    // never write NaN/inf into a text export.
    let v = finite_or_zero(v);
    format!("{:.6}", if v == 0.0 { 0.0 } else { v })
}

pub fn export_obj(scene: &Scene) -> String {
    export_obj_at(scene, None)
}

/// OBJ of the pose at `frame` (the editor's current frame;
/// `None` is the authored pose). OBJ has no animation, so this
/// is a still of that moment.
pub fn export_obj_at(scene: &Scene, frame: Option<f32>) -> String {
    let mut out = String::from("# AinForge OBJ export (Y-up)\n");
    // No .mtl companion file: the PBR numbers ride in comments
    // so the information is not lost, and `usemtl` groups below
    // name the slot each face belongs to. Textures do not
    // embed in OBJ; GLB carries them.
    let mut listed: Vec<MaterialId> = Vec::new();
    for object in exported_objects(scene, frame) {
        for slot in 0..object.slots.len() {
            if let Some(material) = slot_material(scene, &object, slot as u16) {
                if !listed.contains(&material.id) {
                    listed.push(material.id);
                    let baked = baked_material(material);
                    out.push_str(&format!(
                        "# material {:?} baseColor [{:.4}, {:.4}, {:.4}, {:.4}] \
                         metallic {:.4} roughness {:.4} emissive [{:.4}, {:.4}, {:.4}] x{:.4}{}\n",
                        clean_name(&material.name),
                        baked.base_color[0],
                        baked.base_color[1],
                        baked.base_color[2],
                        baked.base_color[3],
                        material.metallic,
                        material.roughness,
                        baked.emissive[0],
                        baked.emissive[1],
                        baked.emissive[2],
                        material.emissive_strength,
                        if texture_kept(material) {
                            " (texture in GLB export only)"
                        } else if material.node_graph.is_some() {
                            " (node graph baked at UV center; graph stays in .aforge)"
                        } else {
                            ""
                        },
                    ));
                }
            }
        }
    }
    let mut offset: u32 = 1; // OBJ indices are 1-based and global
    for object in exported_objects(scene, frame) {
        let (positions, normals, uvs, indices, triangle_slots, colors) = baked_geometry(&object);
        // Control characters would break the line-based format
        // (a newline in a name injects whole OBJ statements).
        out.push_str(&format!("o {}\n", clean_name(&object.name)));
        for (index, p) in positions.iter().enumerate() {
            // Vertex colors ride as the common OBJ extension
            // `v x y z r g b` when painted (alpha has no OBJ
            // home and is dropped).
            if let Some(color) = colors.get(index) {
                out.push_str(&format!(
                    "v {} {} {} {} {} {}\n",
                    fmt_fixed(p.x),
                    fmt_fixed(p.y),
                    fmt_fixed(p.z),
                    fmt_fixed(color[0]),
                    fmt_fixed(color[1]),
                    fmt_fixed(color[2])
                ));
            } else {
                out.push_str(&format!(
                    "v {} {} {}\n",
                    fmt_fixed(p.x),
                    fmt_fixed(p.y),
                    fmt_fixed(p.z)
                ));
            }
        }
        for uv in &uvs {
            // OBJ vt origin is bottom-left; our UVs are glTF
            // top-left, so v flips here and only here.
            out.push_str(&format!(
                "vt {} {}\n",
                fmt_fixed(uv[0]),
                fmt_fixed(1.0 - uv[1])
            ));
        }
        for n in &normals {
            out.push_str(&format!(
                "vn {} {} {}\n",
                fmt_fixed(n.x),
                fmt_fixed(n.y),
                fmt_fixed(n.z)
            ));
        }
        for slot in used_slots(&triangle_slots) {
            if let Some(material) = slot_material(scene, &object, slot) {
                out.push_str(&format!("usemtl {}\n", clean_name(&material.name)));
            }
            for (triangle, indices) in indices.as_chunks::<3>().0.iter().enumerate() {
                if triangle_slots[triangle] != slot {
                    continue;
                }
                let (a, b, c) = (
                    indices[0] + offset,
                    indices[1] + offset,
                    indices[2] + offset,
                );
                out.push_str(&format!("f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n"));
                // Planes are double-sided in the renderer (culling
                // disabled), but OBJ here carries no material to say
                // so — emit the reverse winding too, or the plane
                // vanishes from below in other tools. GLB needs no
                // extra triangles: its material is doubleSided.
                // Only the pristine plane gets reverse triangles: an
                // edited plane exports its authored winding, like any
                // other edited mesh.
                if object.kind == Some(PrimitiveKind::Plane) && object.evaluated.is_none() {
                    out.push_str(&format!("f {a}/{a}/{a} {c}/{c}/{c} {b}/{b}/{b}\n"));
                }
            }
        }
        offset += positions.len() as u32;
    }
    out
}

/// Accumulates the GLB binary chunk and JSON tables. Shared by
/// the static (world-baked) and hierarchy (animated/camera)
/// export paths so materials, textures, and mesh primitives
/// are built exactly once, one way.
#[derive(Default)]
struct GlbBuilder {
    bin: Vec<u8>,
    buffer_views: Vec<serde_json::Value>,
    accessors: Vec<serde_json::Value>,
    meshes: Vec<serde_json::Value>,
    materials: Vec<serde_json::Value>,
    material_index: HashMap<MaterialId, usize>,
    textures: Vec<serde_json::Value>,
    images: Vec<serde_json::Value>,
    skins: Vec<serde_json::Value>,
    uses_emissive_strength: bool,
}

impl GlbBuilder {
    /// Append bytes to the BIN chunk as a new buffer view and
    /// return its index. Views stay 4-byte aligned.
    fn push_view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let view_index = self.buffer_views.len();
        let mut view = serde_json::json!({
            "buffer": 0,
            "byteOffset": self.bin.len(),
            "byteLength": bytes.len(),
        });
        // 34962 ARRAY_BUFFER / 34963 ELEMENT_ARRAY_BUFFER;
        // image and animation views carry no target.
        if let Some(target) = target {
            view["target"] = serde_json::json!(target);
        }
        self.buffer_views.push(view);
        self.bin.extend_from_slice(bytes);
        view_index
    }

    /// Append one float/int array and return its accessor
    /// index. `target` is the buffer-view target: vertex
    /// attributes and indices name theirs, animation sampler
    /// data must not (the validator rejects a target there).
    fn push_accessor(
        &mut self,
        bytes: &[u8],
        component_type: u32,
        count: usize,
        accessor_type: &str,
        min_max: Option<(Vec<f32>, Vec<f32>)>,
        target: Option<u32>,
    ) -> usize {
        let view_index = self.push_view(bytes, target);
        let mut accessor = serde_json::json!({
            "bufferView": view_index,
            "componentType": component_type,
            "count": count,
            "type": accessor_type,
        });
        if let Some((min, max)) = min_max {
            accessor["min"] = serde_json::json!(min);
            accessor["max"] = serde_json::json!(max);
        }
        self.accessors.push(accessor);
        self.accessors.len() - 1
    }

    /// Vertex attribute accessor (5126 float / 5125 uint).
    fn push_attribute(
        &mut self,
        bytes: &[u8],
        component_type: u32,
        count: usize,
        accessor_type: &str,
        min_max: Option<(Vec3, Vec3)>,
    ) -> usize {
        let target = if component_type == 5125 { 34963 } else { 34962 };
        self.push_accessor(
            bytes,
            component_type,
            count,
            accessor_type,
            min_max.map(|(min, max)| (min.to_array().to_vec(), max.to_array().to_vec())),
            Some(target),
        )
    }

    /// glTF material index for one slot, building the material
    /// (and its texture/image) on first use so unused library
    /// materials stay out of the file.
    fn material_for(&mut self, scene: &Scene, object: &ExportObject, slot: u16) -> Option<usize> {
        let material = slot_material(scene, object, slot)?;
        if let Some(&index) = self.material_index.get(&material.id) {
            return Some(index);
        }
        let index = self.materials.len();
        let baked = baked_material(material);
        let mut pbr = serde_json::json!({
            "baseColorFactor": baked.base_color,
            "metallicFactor": baked.metallic,
            "roughnessFactor": baked.roughness,
        });
        if let Some(texture) = material.texture.as_ref().filter(|_| texture_kept(material)) {
            let view = self.push_view(&texture.encoded, None);
            self.images.push(serde_json::json!({
                "bufferView": view,
                "mimeType": texture.format.mime(),
                "name": clean_name(&material.name),
            }));
            self.textures.push(serde_json::json!({
                "source": self.images.len() - 1,
                "sampler": 0,
            }));
            pbr["baseColorTexture"] = serde_json::json!({ "index": self.textures.len() - 1 });
        }
        let mut entry = serde_json::json!({
            "name": clean_name(&material.name),
            "pbrMetallicRoughness": pbr,
            "emissiveFactor": baked.emissive,
            "doubleSided": true,
        });
        if baked.base_color[3] < 0.999 {
            entry["alphaMode"] = serde_json::json!("BLEND");
        }
        if (baked.emissive_strength - 1.0).abs() > f32::EPSILON {
            entry["extensions"] = serde_json::json!({
                "KHR_materials_emissive_strength": {
                    "emissiveStrength": baked.emissive_strength,
                }
            });
            self.uses_emissive_strength = true;
        }
        self.materials.push(entry);
        self.material_index.insert(material.id, index);
        Some(index)
    }

    /// Build the glTF mesh for one object from its baked
    /// geometry (world-baked for static export, local for the
    /// hierarchy path — the caller sets `object.world`).
    /// `None` when the object has no faces: a zero-count
    /// accessor is invalid glTF.
    fn mesh_for(&mut self, scene: &Scene, object: &ExportObject) -> Option<usize> {
        self.mesh_from(scene, object, baked_geometry(object))
    }

    /// `mesh_for` over geometry the caller already baked.
    fn mesh_from(
        &mut self,
        scene: &Scene,
        object: &ExportObject,
        geometry: BakedGeometry,
    ) -> Option<usize> {
        let (positions, normals, uvs, indices, triangle_slots, colors) = geometry;
        if indices.is_empty() {
            return None;
        }
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for p in &positions {
            min = min.min(*p);
            max = max.max(*p);
        }
        let bytes_of =
            |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let position_bytes = bytes_of(
            &positions
                .iter()
                .flat_map(|p| p.to_array())
                .collect::<Vec<_>>(),
        );
        let normal_bytes = bytes_of(
            &normals
                .iter()
                .flat_map(|n| n.to_array())
                .collect::<Vec<_>>(),
        );
        let uv_bytes = bytes_of(&uvs.iter().flat_map(|uv| *uv).collect::<Vec<_>>());

        let position_accessor = self.push_attribute(
            &position_bytes,
            5126,
            positions.len(),
            "VEC3",
            Some((min, max)),
        );
        let normal_accessor = self.push_attribute(&normal_bytes, 5126, normals.len(), "VEC3", None);
        // COLOR_0 only when painted (Phase 7): glTF multiplies
        // it into base color, matching the viewport.
        let color_accessor = if colors.len() == positions.len() && !colors.is_empty() {
            let color_bytes = bytes_of(&colors.iter().flat_map(|color| *color).collect::<Vec<_>>());
            Some(self.push_attribute(&color_bytes, 5126, colors.len(), "VEC4", None))
        } else {
            None
        };
        // UVs only ship when a used slot material has a
        // texture; an unused TEXCOORD_0 is validator noise and
        // dead bytes in every untextured export.
        let object_textured = used_slots(&triangle_slots)
            .iter()
            .any(|&slot| slot_material(scene, object, slot).is_some_and(texture_kept));
        let uv_accessor = if object_textured {
            Some(self.push_attribute(&uv_bytes, 5126, uvs.len(), "VEC2", None))
        } else {
            None
        };

        // Skin/morph attributes (Phase 5), shared by every
        // primitive of this mesh like POSITION/NORMAL.
        let (joints_accessor, weights_accessor, morph_accessors) = match &object.deformation {
            Some(deformation) => {
                let joints = if deformation.skinned {
                    let bytes: Vec<u8> = deformation
                        .joints
                        .iter()
                        .flat_map(|joint| joint.iter().flat_map(|j| j.to_le_bytes()))
                        .collect();
                    Some(self.push_attribute(&bytes, 5123, deformation.joints.len(), "VEC4", None))
                } else {
                    None
                };
                let weights = if deformation.skinned {
                    let bytes: Vec<u8> = deformation
                        .weights
                        .iter()
                        .flat_map(|weight| weight.iter().flat_map(|w| w.to_le_bytes()))
                        .collect();
                    Some(self.push_attribute(&bytes, 5126, deformation.weights.len(), "VEC4", None))
                } else {
                    None
                };
                let mut morphs = Vec::new();
                for (_, deltas) in &deformation.morphs {
                    let mut min = Vec3::splat(f32::INFINITY);
                    let mut max = Vec3::splat(f32::NEG_INFINITY);
                    for delta in deltas {
                        min = min.min(*delta);
                        max = max.max(*delta);
                    }
                    if deltas.is_empty() {
                        min = Vec3::ZERO;
                        max = Vec3::ZERO;
                    }
                    let bytes: Vec<u8> = deltas
                        .iter()
                        .flat_map(|delta| delta.to_array())
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    morphs.push(self.push_attribute(
                        &bytes,
                        5126,
                        deltas.len(),
                        "VEC3",
                        Some((min, max)),
                    ));
                }
                (joints, weights, morphs)
            }
            None => (None, None, Vec::new()),
        };

        // One primitive per used material slot, sharing the
        // attribute accessors; each primitive gets its own
        // index accessor with just its triangles.
        let mut primitives = Vec::new();
        for slot in used_slots(&triangle_slots) {
            let group_indices: Vec<u32> = indices
                .as_chunks::<3>()
                .0
                .iter()
                .enumerate()
                .filter(|(triangle, _)| triangle_slots[*triangle] == slot)
                .flat_map(|(_, triangle)| *triangle)
                .collect();
            if group_indices.is_empty() {
                continue;
            }
            let index_bytes: Vec<u8> = group_indices.iter().flat_map(|i| i.to_le_bytes()).collect();
            let index_accessor =
                self.push_attribute(&index_bytes, 5125, group_indices.len(), "SCALAR", None);
            let slot_textured = slot_material(scene, object, slot).is_some_and(texture_kept);
            let mut attributes = serde_json::json!({
                "POSITION": position_accessor,
                "NORMAL": normal_accessor,
            });
            if slot_textured {
                if let Some(uv_accessor) = uv_accessor {
                    attributes["TEXCOORD_0"] = serde_json::json!(uv_accessor);
                }
            }
            if let Some(color_accessor) = color_accessor {
                attributes["COLOR_0"] = serde_json::json!(color_accessor);
            }
            if let Some(joints) = joints_accessor {
                attributes["JOINTS_0"] = serde_json::json!(joints);
            }
            if let Some(weights) = weights_accessor {
                attributes["WEIGHTS_0"] = serde_json::json!(weights);
            }
            let mut primitive = serde_json::json!({
                "attributes": attributes,
                "indices": index_accessor,
                "mode": 4,
            });
            if let Some(index) = self.material_for(scene, object, slot) {
                primitive["material"] = serde_json::json!(index);
            }
            if !morph_accessors.is_empty() {
                primitive["targets"] = serde_json::json!(morph_accessors
                    .iter()
                    .map(|accessor| serde_json::json!({ "POSITION": accessor }))
                    .collect::<Vec<_>>());
            }
            primitives.push(primitive);
        }
        let mut mesh = serde_json::json!({
            "name": clean_name(&object.name),
            "primitives": primitives,
        });
        if let Some(deformation) = &object.deformation {
            if !deformation.morphs.is_empty() {
                mesh["weights"] = serde_json::json!(deformation.morph_weights);
                mesh["extras"] = serde_json::json!({
                    "targetNames": deformation
                        .morphs
                        .iter()
                        .map(|(name, _)| clean_name(name))
                        .collect::<Vec<_>>(),
                });
            }
        }
        self.meshes.push(mesh);
        Some(self.meshes.len() - 1)
    }

    /// Assemble the final GLB bytes around the node/scene/
    /// camera/animation tables the caller built.
    fn finish(
        mut self,
        nodes: Vec<serde_json::Value>,
        roots: Vec<usize>,
        cameras: Vec<serde_json::Value>,
        animations: Vec<serde_json::Value>,
    ) -> Vec<u8> {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        // glTF arrays, when present, must be non-empty, and a
        // buffer's byteLength must be at least 1 — so an empty
        // scene omits nodes/meshes/accessors/bufferViews/
        // buffers/materials and the BIN chunk entirely instead
        // of emitting empty arrays a validator rejects.
        let mut gltf = serde_json::json!({
            "asset": { "version": "2.0", "generator": "AinForge" },
            "scene": 0,
            "scenes": [{}],
        });
        if !nodes.is_empty() {
            gltf["scenes"] = serde_json::json!([{ "nodes": roots }]);
            gltf["nodes"] = serde_json::json!(nodes);
            if !self.meshes.is_empty() {
                gltf["meshes"] = serde_json::json!(self.meshes);
            }
            if !cameras.is_empty() {
                gltf["cameras"] = serde_json::json!(cameras);
            }
            if !self.skins.is_empty() {
                gltf["skins"] = serde_json::json!(self.skins);
            }
            if !animations.is_empty() {
                gltf["animations"] = serde_json::json!(animations);
            }
            if !self.materials.is_empty() {
                gltf["materials"] = serde_json::json!(self.materials);
            }
            if !self.textures.is_empty() {
                gltf["textures"] = serde_json::json!(self.textures);
                gltf["images"] = serde_json::json!(self.images);
                // One shared sampler: linear filtering, repeat
                // wrap (box-projected UVs tile past 1).
                gltf["samplers"] = serde_json::json!([{
                    "magFilter": 9729,
                    "minFilter": 9987,
                    "wrapS": 10497,
                    "wrapT": 10497,
                }]);
            }
            if self.uses_emissive_strength {
                gltf["extensionsUsed"] = serde_json::json!(["KHR_materials_emissive_strength"]);
            }
            if !self.accessors.is_empty() {
                gltf["accessors"] = serde_json::json!(self.accessors);
                gltf["bufferViews"] = serde_json::json!(self.buffer_views);
                gltf["buffers"] = serde_json::json!([{ "byteLength": self.bin.len() }]);
            }
        }
        // Serializing this JSON value cannot fail (plain data,
        // finite floats after sanitizing); expect documents
        // that invariant instead of writing a placeholder.
        let mut json = serde_json::to_string(&gltf).expect("glTF JSON serializes");
        while !json.len().is_multiple_of(4) {
            json.push(' '); // JSON chunk pads with spaces
        }
        let bin_chunk_len = if self.bin.is_empty() {
            0
        } else {
            8 + self.bin.len()
        };
        let total_length = 12 + 8 + json.len() + bin_chunk_len;
        let mut out = Vec::with_capacity(total_length);
        out.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_length as u32).to_le_bytes());
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
        out.extend_from_slice(json.as_bytes());
        if !self.bin.is_empty() {
            out.extend_from_slice(&(self.bin.len() as u32).to_le_bytes());
            out.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
            out.extend_from_slice(&self.bin);
        }
        out
    }
}

/// Basis change Z-up -> Y-up as a rotation: (x, y, z) ->
/// (x, z, -y). Node transforms convert as C * M * C^-1.
fn zup_to_yup_rotation() -> Quat {
    Quat::from_mat3(&Mat3::from_cols(
        Vec3::X,
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::Y,
    ))
}

/// One transform as glTF node TRS values (Y-up): translation,
/// rotation quaternion (x, y, z, w), scale.
fn node_trs(transform: &Transform) -> ([f32; 3], [f32; 4], [f32; 3]) {
    let c = zup_to_yup_rotation();
    let rotation = c * transform.rotation_quat() * c.inverse();
    (
        sanitize(zup_to_yup(transform.location)).to_array(),
        [
            finite_or_zero(rotation.x),
            finite_or_zero(rotation.y),
            finite_or_zero(rotation.z),
            finite_or_zero(rotation.w),
        ],
        sanitize(Vec3::new(
            transform.scale.x,
            transform.scale.z,
            transform.scale.y,
        ))
        .to_array(),
    )
}

pub fn export_glb(scene: &Scene) -> Vec<u8> {
    // Keyframes, skins, and morphs need real nodes; without
    // them, world-baked geometry is smaller and keeps shear.
    // Camera objects still export as glTF cameras on the
    // static path.
    let needs_hierarchy = scene.animation.has_keys()
        || scene
            .objects()
            .iter()
            .any(|object| object.has_deformation() && scene.effectively_visible(object.id));
    if needs_hierarchy {
        export_glb_hierarchy(scene)
    } else {
        export_glb_static(scene)
    }
}

/// Y-up conjugation of a Z-up matrix: `C * M * C^-1`.
fn yup_matrix(matrix: Mat4) -> Mat4 {
    let c = Mat4::from_cols(
        Vec3::X.extend(0.0),
        Vec3::new(0.0, 0.0, -1.0).extend(0.0),
        Vec3::Y.extend(0.0),
        Vec3::ZERO.extend(1.0),
    );
    c * matrix * c.inverse()
}

/// Matrix as glTF node TRS (already Y-up).
fn matrix_trs(matrix: Mat4) -> ([f32; 3], [f32; 4], [f32; 3]) {
    let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
    (
        sanitize(translation).to_array(),
        [
            finite_or_zero(rotation.x),
            finite_or_zero(rotation.y),
            finite_or_zero(rotation.z),
            finite_or_zero(rotation.w),
        ],
        sanitize(scale).to_array(),
    )
}

/// One bound mesh's joint hierarchy in the export: a root node
/// carrying mesh+armature object motion, one node per bone.
struct ExportSkin {
    mesh: ObjectId,
    armature: ObjectId,
    root_node: usize,
    /// Bone node indices in armature bone order.
    joint_nodes: Vec<usize>,
    bone_ids: Vec<BoneId>,
}

/// Hierarchy GLB: one node per effectively-visible object
/// (mesh, camera, light, armature), local geometry, nested
/// children, glTF perspective cameras, skins and morph
/// targets, and — when keyframes exist — one animation with
/// channels sampled at every timeline frame at the project
/// fps (easing baked into the samples, LINEAR samplers).
///
/// Skinned meshes: geometry is the base mesh in bind-world
/// space, JOINTS_0/WEIGHTS_0 carry the top-4 normalized
/// influences (unweighted vertices fall back to joint 0 at
/// weight 1 — glTF has no unweighted state), morph deltas are
/// bind-world, and each bound mesh gets its own joint
/// hierarchy under a root node sampled from
/// `mesh_now * mesh_bind^-1 * armature_now`, so mesh and
/// armature object animation both survive. The armature
/// object node itself is skipped when a visible mesh binds to
/// it (the joint roots replace it); an unbound armature
/// exports its bone hierarchy under its object node.
/// A bound/shape mesh with active modifiers bakes its
/// deformed shape at the first frame instead: modifier
/// topology has no base-vertex correspondence to skin.
/// Local transform that reproduces the constrained world
/// matrix under the parent's constrained world (Phase 7:
/// constraints bake into node TRS / sampled channels, since
/// glTF has no constraint system). Shear drops, as node TRS
/// always did here.
fn constrained_local(
    scene: &Scene,
    object: &crate::scene::SceneObject,
    frame: Option<f32>,
) -> Transform {
    let world = scene.world_matrix_at(object.id, frame);
    let local = match object.parent {
        Some(parent) if scene.get(parent).is_some() => {
            let parent_world = scene.world_matrix_at(parent, frame);
            if parent_world.determinant().abs() > 1e-12 {
                parent_world.inverse() * world
            } else {
                world
            }
        }
        _ => world,
    };
    Transform::from_matrix(local)
}

fn export_glb_hierarchy(scene: &Scene) -> Vec<u8> {
    let animation = &scene.animation;
    let animated = animation.has_keys();
    let start_frame = animation.frame_start as f32;
    // Frame for static node poses: first frame when animated
    // (a viewer ignoring animation shows frame one), authored
    // pose otherwise.
    let pose_frame = if animated { Some(start_frame) } else { None };
    let mesh_objects: HashMap<ObjectId, ExportObject> = exported_objects(scene, pose_frame)
        .into_iter()
        .map(|object| (object.id, object))
        .collect();
    // Armatures replaced by joint roots.
    let bound_armatures: HashSet<ObjectId> = scene
        .objects()
        .iter()
        .filter(|object| {
            scene.effectively_visible(object.id)
                && !object.has_active_modifiers()
                && !object.has_geometry_nodes()
        })
        .filter_map(|object| object.armature_binding.map(|binding| binding.armature))
        .collect();
    let visible: Vec<&crate::scene::SceneObject> = scene
        .objects()
        .iter()
        .filter(|object| scene.effectively_visible(object.id))
        .filter(|object| !(object.is_armature() && bound_armatures.contains(&object.id)))
        .collect();
    let mut node_index: HashMap<ObjectId, usize> = HashMap::new();
    let mut builder = GlbBuilder::default();
    let mut cameras: Vec<serde_json::Value> = Vec::new();
    let mut nodes: Vec<serde_json::Value> = Vec::new();
    let mut skins: Vec<ExportSkin> = Vec::new();
    // Skinned mesh nodes carry no TRS (skin overrides it).
    let mut skinned_meshes: HashSet<ObjectId> = HashSet::new();

    for object in &visible {
        let pose = if object.constraints.is_empty() {
            match pose_frame {
                Some(frame) => animation.evaluate(object.id, frame, object.transform),
                None => object.transform,
            }
        } else {
            constrained_local(scene, object, pose_frame)
        };
        let (translation, rotation, scale) = node_trs(&pose);
        let mut node = serde_json::json!({
            "name": clean_name(&object.name),
            "translation": translation,
            "rotation": rotation,
            "scale": scale,
        });
        if let Some(record) = mesh_objects.get(&object.id) {
            let mut local = record.clone();
            local.world = Mat4::IDENTITY;
            // Skin/morph attributes when topology allows.
            let deformation = build_export_deformation(scene, object, pose_frame);
            if let Some((deformation, geometry_world, evaluated)) = deformation {
                local.world = geometry_world;
                local.evaluated = evaluated;
                if deformation.skinned {
                    skinned_meshes.insert(object.id);
                    node = serde_json::json!({ "name": clean_name(&object.name) });
                    // Morph weights live on the mesh; the
                    // animation channel targets node weights
                    // and overrides them while playing.
                }
                local.deformation = Some(deformation);
            } else if object.has_deformation() {
                // Active modifiers: baked deformed geometry in
                // mesh-local space (record already evaluated at
                // the pose frame).
                local.evaluated = record.evaluated.clone();
            }
            if let Some(mesh) = builder.mesh_for(scene, &local) {
                node["mesh"] = serde_json::json!(mesh);
            }
        }
        if let Some(settings) = object.camera {
            cameras.push(serde_json::json!({
                "name": clean_name(&object.name),
                "type": "perspective",
                "perspective": {
                    "yfov": settings.fov_deg.to_radians(),
                    "znear": settings.near,
                    "zfar": settings.far,
                },
            }));
            node["camera"] = serde_json::json!(cameras.len() - 1);
        }
        node_index.insert(object.id, nodes.len());
        nodes.push(node);
    }
    // Children among object nodes (skinned meshes keep their
    // parent link; skinning ignores the node transform, and
    // the joint root carries world motion).
    for object in &visible {
        let children: Vec<usize> = visible
            .iter()
            .filter(|child| child.parent == Some(object.id))
            .filter_map(|child| node_index.get(&child.id).copied())
            .collect();
        if !children.is_empty() {
            let index = node_index[&object.id];
            nodes[index]["children"] = serde_json::json!(children);
        }
    }
    let mut roots: Vec<usize> = visible
        .iter()
        .filter(|object| {
            object
                .parent
                .is_none_or(|parent| !node_index.contains_key(&parent))
        })
        .filter_map(|object| node_index.get(&object.id).copied())
        .collect();

    // Joint hierarchies: one per bound mesh, plus bone nodes
    // under unbound armature object nodes.
    for object in &visible {
        if object.is_armature() {
            // Unbound armature: bones under the object node.
            if let Some(armature) = &object.armature {
                let joint_nodes =
                    append_bone_nodes(scene, object.id, armature, pose_frame, &mut nodes);
                if !joint_nodes.is_empty() {
                    let armature_node = node_index[&object.id];
                    let bone_roots: Vec<usize> = armature
                        .bones
                        .iter()
                        .enumerate()
                        .filter(|(_, bone)| bone.parent.is_none())
                        .map(|(index, _)| joint_nodes[index])
                        .collect();
                    let mut children: Vec<usize> = nodes[armature_node]
                        .get("children")
                        .and_then(|value| value.as_array())
                        .map(|array| {
                            array
                                .iter()
                                .filter_map(|value| value.as_u64().map(|v| v as usize))
                                .collect()
                        })
                        .unwrap_or_default();
                    children.extend(bone_roots);
                    nodes[armature_node]["children"] = serde_json::json!(children);
                }
            }
            continue;
        }
        if !skinned_meshes.contains(&object.id) {
            continue;
        }
        let Some(binding) = object.armature_binding else {
            continue;
        };
        let Some(armature_object) = scene.get(binding.armature) else {
            continue;
        };
        let Some(armature) = &armature_object.armature else {
            continue;
        };
        // Root node: mesh_now * mesh_bind^-1 * armature_now.
        let root_matrix = |frame: Option<f32>| {
            yup_matrix(
                scene.world_matrix_at(object.id, frame)
                    * binding.bind_mesh_world.inverse()
                    * scene.world_matrix_at(binding.armature, frame),
            )
        };
        let (translation, rotation, scale) = matrix_trs(root_matrix(pose_frame));
        let root_node = nodes.len();
        nodes.push(serde_json::json!({
            "name": clean_name(&format!("{} Joints", armature_object.name)),
            "translation": translation,
            "rotation": rotation,
            "scale": scale,
        }));
        roots.push(root_node);
        let joint_nodes =
            append_bone_nodes(scene, binding.armature, armature, pose_frame, &mut nodes);
        let bone_roots: Vec<usize> = armature
            .bones
            .iter()
            .enumerate()
            .filter(|(_, bone)| {
                bone.parent
                    .is_none_or(|parent| armature.bone(parent).is_none())
            })
            .map(|(index, _)| joint_nodes[index])
            .collect();
        if !bone_roots.is_empty() {
            nodes[root_node]["children"] = serde_json::json!(bone_roots);
        }
        // Inverse bind matrices: inverse(bind_armature * rest).
        let ibm_bytes: Vec<u8> = armature
            .rest_matrices()
            .iter()
            .flat_map(|rest| {
                yup_matrix((binding.bind_armature_world * *rest).inverse()).to_cols_array()
            })
            .flat_map(|value| finite_or_zero(value).to_le_bytes())
            .collect();
        let ibm_accessor =
            builder.push_accessor(&ibm_bytes, 5126, armature.bones.len(), "MAT4", None, None);
        builder.skins.push(serde_json::json!({
            "name": clean_name(&armature_object.name),
            "joints": joint_nodes,
            "inverseBindMatrices": ibm_accessor,
            "skeleton": root_node,
        }));
        let mesh_node = node_index[&object.id];
        nodes[mesh_node]["skin"] = serde_json::json!(builder.skins.len() - 1);
        skins.push(ExportSkin {
            mesh: object.id,
            armature: binding.armature,
            root_node,
            joint_nodes,
            bone_ids: armature.bones.iter().map(|bone| bone.id).collect(),
        });
    }

    // Animation: sample every frame in the range.
    let mut animations = Vec::new();
    if animated {
        let frame_count = (animation.frame_end - animation.frame_start).max(0) as usize + 1;
        let fps = animation.fps.max(1) as f32;
        let times: Vec<f32> = (0..frame_count).map(|i| i as f32 / fps).collect();
        let time_bytes: Vec<u8> = times.iter().flat_map(|t| t.to_le_bytes()).collect();
        let duration = *times.last().unwrap_or(&0.0);
        let time_accessor = builder.push_accessor(
            &time_bytes,
            5126,
            times.len(),
            "SCALAR",
            Some((vec![0.0], vec![duration])),
            None,
        );
        let mut samplers = Vec::new();
        let mut channels = Vec::new();
        let add_channel = |builder: &mut GlbBuilder,
                           samplers: &mut Vec<serde_json::Value>,
                           channels: &mut Vec<serde_json::Value>,
                           node: usize,
                           path: &str,
                           accessor_type: &str,
                           values: Vec<f32>,
                           count: usize| {
            let value_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let output =
                builder.push_accessor(&value_bytes, 5126, count, accessor_type, None, None);
            samplers.push(serde_json::json!({
                "input": time_accessor,
                "output": output,
                "interpolation": "LINEAR",
            }));
            channels.push(serde_json::json!({
                "sampler": samplers.len() - 1,
                "target": { "node": node, "path": path },
            }));
        };
        // Constrained objects sample full TRS every frame
        // (their motion may come from a target's keys).
        for object in &visible {
            if object.constraints.is_empty() || skinned_meshes.contains(&object.id) {
                continue;
            }
            let Some(&node) = node_index.get(&object.id) else {
                continue;
            };
            for (path, accessor_type, pick) in [
                ("translation", "VEC3", 0usize),
                ("rotation", "VEC4", 1usize),
                ("scale", "VEC3", 2usize),
            ] {
                let mut values: Vec<f32> = Vec::with_capacity(frame_count * 4);
                for i in 0..frame_count {
                    let frame = animation.frame_start as f32 + i as f32;
                    let pose = constrained_local(scene, object, Some(frame));
                    let (translation, rotation, scale) = node_trs(&pose);
                    match pick {
                        0 => values.extend_from_slice(&translation),
                        1 => values.extend_from_slice(&rotation),
                        _ => values.extend_from_slice(&scale),
                    }
                }
                add_channel(
                    &mut builder,
                    &mut samplers,
                    &mut channels,
                    node,
                    path,
                    accessor_type,
                    values,
                    frame_count,
                );
            }
        }
        // Object TRS channels (skinned mesh nodes excluded:
        // their motion rides the joint root; constrained
        // objects already sampled above).
        for track in &animation.tracks {
            let (Some(&node), Some(object)) =
                (node_index.get(&track.object), scene.get(track.object))
            else {
                continue;
            };
            if skinned_meshes.contains(&track.object) || !object.constraints.is_empty() {
                continue;
            }
            for channel in Channel::ALL {
                if track.channel(channel).is_empty() {
                    continue;
                }
                let mut values: Vec<f32> = Vec::with_capacity(frame_count * 4);
                for i in 0..frame_count {
                    let frame = animation.frame_start as f32 + i as f32;
                    let pose = animation.evaluate(track.object, frame, object.transform);
                    let (translation, rotation, scale) = node_trs(&pose);
                    match channel {
                        Channel::Location => values.extend_from_slice(&translation),
                        Channel::Rotation => values.extend_from_slice(&rotation),
                        Channel::Scale => values.extend_from_slice(&scale),
                    }
                }
                let (accessor_type, path) = match channel {
                    Channel::Location => ("VEC3", "translation"),
                    Channel::Rotation => ("VEC4", "rotation"),
                    Channel::Scale => ("VEC3", "scale"),
                };
                add_channel(
                    &mut builder,
                    &mut samplers,
                    &mut channels,
                    node,
                    path,
                    accessor_type,
                    values,
                    frame_count,
                );
            }
        }
        // Joint roots + bone rotations + morph weights.
        for skin in &skins {
            let Some(mesh_object) = scene.get(skin.mesh) else {
                continue;
            };
            let Some(binding) = mesh_object.armature_binding else {
                continue;
            };
            // Root TRS sampled from mesh/armature world motion.
            for (path, accessor_type) in [
                ("translation", "VEC3"),
                ("rotation", "VEC4"),
                ("scale", "VEC3"),
            ] {
                let mut values = Vec::with_capacity(frame_count * 4);
                for i in 0..frame_count {
                    let frame = Some(animation.frame_start as f32 + i as f32);
                    let matrix = yup_matrix(
                        scene.world_matrix_at(skin.mesh, frame)
                            * binding.bind_mesh_world.inverse()
                            * scene.world_matrix_at(skin.armature, frame),
                    );
                    let (translation, rotation, scale) = matrix_trs(matrix);
                    match path {
                        "translation" => values.extend_from_slice(&translation),
                        "rotation" => values.extend_from_slice(&rotation),
                        _ => values.extend_from_slice(&scale),
                    }
                }
                add_channel(
                    &mut builder,
                    &mut samplers,
                    &mut channels,
                    skin.root_node,
                    path,
                    accessor_type,
                    values,
                    frame_count,
                );
            }
        }
        // Bone rotation channels: every joint node whose bone
        // is keyed (duplicated hierarchies each get channels).
        let mut bone_channel_targets: Vec<(ObjectId, BoneId, usize)> = Vec::new();
        for skin in &skins {
            for (index, bone) in skin.bone_ids.iter().enumerate() {
                bone_channel_targets.push((skin.armature, *bone, skin.joint_nodes[index]));
            }
        }
        for object in &visible {
            if object.is_armature() {
                if let Some(armature) = &object.armature {
                    // Unbound armature bone nodes were appended
                    // after object nodes; find them by name is
                    // fragile, so their channels ride the skin
                    // list only when bound. Unbound pose keys
                    // still show in the static node pose.
                    let _ = armature;
                }
            }
        }
        for (armature_id, bone_id, node) in bone_channel_targets {
            let ik_driven = scene
                .get(armature_id)
                .and_then(|o| o.armature.as_ref())
                .is_some_and(|armature| {
                    armature.bones.iter().any(|bone| {
                        bone.ik.is_some_and(|ik| ik.target.is_some())
                            && (bone.id == bone_id || bone.parent == Some(bone_id))
                    })
                });
            if animation.bone_track(armature_id, bone_id).is_none() && !ik_driven {
                continue;
            }
            let Some(armature) = scene
                .get(armature_id)
                .and_then(|object| object.armature.as_ref())
            else {
                continue;
            };
            let Some(bone) = armature.bone(bone_id) else {
                continue;
            };
            let rest_relative = bone_rest_relative(armature, bone_id);
            let mut values = Vec::with_capacity(frame_count * 4);
            for i in 0..frame_count {
                let frame = animation.frame_start as f32 + i as f32;
                let pose_deg = scene.bone_pose_deg(armature_id, bone_id, Some(frame));
                let local = rest_relative * Mat4::from_quat(crate::rig::euler_deg_quat(pose_deg));
                let (_, rotation, _) = matrix_trs(yup_matrix(local));
                values.extend_from_slice(&rotation);
                let _ = bone;
            }
            add_channel(
                &mut builder,
                &mut samplers,
                &mut channels,
                node,
                "rotation",
                "VEC4",
                values,
                frame_count,
            );
        }
        // Morph weight channels.
        for object in &visible {
            if object.shape_keys.is_empty()
                || object.has_active_modifiers()
                || object.has_geometry_nodes()
            {
                continue;
            }
            let keyed = object
                .shape_keys
                .iter()
                .any(|key| animation.shape_track(object.id, &key.name).is_some());
            if !keyed {
                continue;
            }
            let Some(&node) = node_index.get(&object.id) else {
                continue;
            };
            let mut values = Vec::with_capacity(frame_count * object.shape_keys.len());
            for i in 0..frame_count {
                let frame = animation.frame_start as f32 + i as f32;
                for index in 0..object.shape_keys.len() {
                    values.push(scene.shape_value_at(object.id, index, Some(frame)));
                }
            }
            add_channel(
                &mut builder,
                &mut samplers,
                &mut channels,
                node,
                "weights",
                "SCALAR",
                values,
                frame_count * object.shape_keys.len(),
            );
        }
        if !channels.is_empty() {
            animations.push(serde_json::json!({
                "name": "Animation",
                "samplers": samplers,
                "channels": channels,
            }));
        }
    }
    builder.finish(nodes, roots, cameras, animations)
}

/// Bone local matrix relative to its parent rest frame
/// (root bones: their rest frame). Pose rotation multiplies
/// on the right; translation is pose-invariant.
fn bone_rest_relative(armature: &crate::rig::Armature, bone: BoneId) -> Mat4 {
    let Some(bone) = armature.bone(bone) else {
        return Mat4::IDENTITY;
    };
    match bone.parent.and_then(|parent| armature.bone(parent)) {
        Some(parent) => parent.rest_matrix().inverse() * bone.rest_matrix(),
        None => bone.rest_matrix(),
    }
}

/// Append one node per bone (rest-relative translation,
/// rest-relative * pose rotation) with children wired.
/// Returns node indices in bone order.
fn append_bone_nodes(
    scene: &Scene,
    armature_id: ObjectId,
    armature: &crate::rig::Armature,
    pose_frame: Option<f32>,
    nodes: &mut Vec<serde_json::Value>,
) -> Vec<usize> {
    let mut joint_nodes = Vec::with_capacity(armature.bones.len());
    for bone in &armature.bones {
        let pose_deg = scene.bone_pose_deg(armature_id, bone.id, pose_frame);
        let local = bone_rest_relative(armature, bone.id)
            * Mat4::from_quat(crate::rig::euler_deg_quat(pose_deg));
        let (translation, rotation, scale) = matrix_trs(yup_matrix(local));
        joint_nodes.push(nodes.len());
        nodes.push(serde_json::json!({
            "name": clean_name(&bone.name),
            "translation": translation,
            "rotation": rotation,
            "scale": scale,
        }));
    }
    for (index, bone) in armature.bones.iter().enumerate() {
        let children: Vec<usize> = armature
            .bones
            .iter()
            .enumerate()
            .filter(|(_, child)| child.parent == Some(bone.id))
            .map(|(child_index, _)| joint_nodes[child_index])
            .collect();
        if !children.is_empty() {
            nodes[joint_nodes[index]]["children"] = serde_json::json!(children);
        }
    }
    joint_nodes
}

/// Skin/morph attributes for one mesh, plus the geometry
/// world matrix and evaluated mesh to bake positions from.
/// `None` when the mesh has no deformation or active
/// modifiers (caller bakes instead).
fn build_export_deformation(
    scene: &Scene,
    object: &crate::scene::SceneObject,
    pose_frame: Option<f32>,
) -> Option<(ExportDeformation, Mat4, Option<EditMesh>)> {
    if !object.has_deformation() || object.has_active_modifiers() || object.has_geometry_nodes() {
        return None;
    }
    let base = object.base_mesh()?;
    // Corner -> base vertex, matching EditMesh::to_mesh_data.
    let corners: Vec<u32> = base
        .faces
        .iter()
        .flat_map(|face| face.iter().copied())
        .collect();
    let binding = object.armature_binding;
    let armature = binding.and_then(|binding| {
        scene
            .get(binding.armature)
            .and_then(|object| object.armature.as_ref())
    });
    let skinned = binding.is_some() && armature.is_some();
    // Geometry space: bind world when skinned, mesh-local
    // otherwise. Morph deltas use the same linear part.
    let geometry_world = match (skinned, binding) {
        (true, Some(binding)) => binding.bind_mesh_world,
        _ => Mat4::IDENTITY,
    };
    let linear = Mat3::from_mat4(geometry_world);
    let mut joints = Vec::with_capacity(corners.len());
    let mut weights = Vec::with_capacity(corners.len());
    if skinned {
        let armature = armature.expect("skinned checked");
        for &corner in &corners {
            let mut influences: Vec<(usize, f32)> = object
                .vertex_groups
                .iter()
                .filter_map(|group| {
                    let bone = group.bone?;
                    let bone_index = armature
                        .bones
                        .iter()
                        .position(|candidate| candidate.id == bone)?;
                    group
                        .weights
                        .get(corner as usize)
                        .copied()
                        .filter(|weight| *weight > 0.0)
                        .map(|weight| (bone_index, weight))
                })
                .collect();
            normalize_influences(&mut influences);
            let mut joint = [0u16; 4];
            let mut weight = [0.0f32; 4];
            if influences.is_empty() {
                // glTF has no unweighted state; joint 0 at
                // weight 1 keeps the vertex rigid (documented).
                weight[0] = 1.0;
            }
            for (slot, (bone_index, value)) in influences.into_iter().enumerate() {
                joint[slot] = bone_index.min(u16::MAX as usize) as u16;
                weight[slot] = value;
            }
            joints.push(joint);
            weights.push(weight);
        }
    }
    let morphs: Vec<(String, Vec<Vec3>)> = object
        .shape_keys
        .iter()
        .map(|key| {
            let deltas = corners
                .iter()
                .map(|&corner| {
                    let delta = key
                        .deltas
                        .get(corner as usize)
                        .copied()
                        .unwrap_or(Vec3::ZERO);
                    sanitize(zup_to_yup(linear * delta))
                })
                .collect();
            (key.name.clone(), deltas)
        })
        .collect();
    let morph_weights: Vec<f32> = (0..object.shape_keys.len())
        .map(|index| scene.shape_value_at(object.id, index, pose_frame))
        .collect();
    Some((
        ExportDeformation {
            joints,
            weights,
            morphs,
            morph_weights,
            skinned,
        },
        geometry_world,
        Some(base),
    ))
}

/// Static GLB: world transforms baked into the geometry, flat
/// node list, plus one node per visible camera object carrying
/// a glTF perspective camera at its world pose.
fn export_glb_static(scene: &Scene) -> Vec<u8> {
    let objects = exported_objects(scene, None);
    let mut builder = GlbBuilder::default();
    let mut nodes = Vec::new();
    for object in &objects {
        if let Some(mesh) = builder.mesh_for(scene, object) {
            nodes.push(serde_json::json!({
                "name": clean_name(&object.name),
                "mesh": mesh,
            }));
        }
    }
    let mut cameras = Vec::new();
    for object in scene.cameras() {
        if !scene.effectively_visible(object.id) {
            continue;
        }
        let Some(settings) = object.camera else {
            continue;
        };
        // World pose as a transform (shear, if any, drops —
        // a camera has no geometry to shear).
        let pose = Transform::from_matrix(scene.world_matrix(object.id));
        let (translation, rotation, scale) = node_trs(&pose);
        cameras.push(serde_json::json!({
            "name": clean_name(&object.name),
            "type": "perspective",
            "perspective": {
                "yfov": settings.fov_deg.to_radians(),
                "znear": settings.near,
                "zfar": settings.far,
            },
        }));
        nodes.push(serde_json::json!({
            "name": clean_name(&object.name),
            "translation": translation,
            "rotation": rotation,
            "scale": scale,
            "camera": cameras.len() - 1,
        }));
    }
    let roots: Vec<usize> = (0..nodes.len()).collect();
    builder.finish(nodes, roots, cameras, Vec::new())
}

/// Roblox Studio's per-mesh triangle limit.
pub const ROBLOX_MAX_TRIANGLES: usize = 20_000;

/// Whether RBXMX Parts can carry every visible shape. RBXMX
/// cannot embed mesh geometry, so edited/imported meshes,
/// curves, text, cones and tori need `export_roblox_glb_at`.
pub fn rbxmx_keeps_shape(scene: &Scene) -> bool {
    exported_objects(scene, None).iter().all(|object| {
        object.evaluated.is_none()
            && match object.kind {
                Some(PrimitiveKind::Cube | PrimitiveKind::Plane) => true,
                // Studio draws a Ball at its smallest side and a
                // Cylinder at its smaller cross-section side, so
                // a stretched one needs the mesh export.
                Some(PrimitiveKind::Sphere) => round_across(object.world, &[0, 1, 2]),
                Some(PrimitiveKind::Cylinder) => round_across(object.world, &[0, 1]),
                _ => false,
            }
    })
}

/// Whether the world matrix scales the given local axes equally
/// and keeps them at right angles (no stretch or shear).
fn round_across(world: Mat4, axes: &[usize]) -> bool {
    const TOLERANCE: f32 = 1e-3;
    let columns = [
        world.x_axis.truncate(),
        world.y_axis.truncate(),
        world.z_axis.truncate(),
    ];
    let first = columns[axes[0]].length();
    axes.iter().enumerate().all(|(i, &a)| {
        (columns[a].length() - first).abs() <= TOLERANCE * first
            && axes[i + 1..]
                .iter()
                .all(|&b| columns[a].dot(columns[b]).abs() <= TOLERANCE * first * first)
    })
}

/// Split geometry into pieces of one material slot and at most
/// `max` triangles, each with only the vertices it uses.
fn split_geometry(geometry: &BakedGeometry, max: usize) -> Vec<BakedGeometry> {
    let (positions, normals, uvs, indices, triangle_slots, colors) = geometry;
    let mut pieces = Vec::new();
    for slot in used_slots(triangle_slots) {
        let triangles: Vec<[u32; 3]> = indices
            .as_chunks::<3>()
            .0
            .iter()
            .zip(triangle_slots)
            .filter(|(_, &s)| s == slot)
            .map(|(triangle, _)| *triangle)
            .collect();
        for chunk in triangles.chunks(max) {
            let mut piece = BakedGeometry::default();
            let mut remap: HashMap<u32, u32> = HashMap::new();
            for &old in chunk.iter().flatten() {
                let new = *remap.entry(old).or_insert_with(|| {
                    let i = old as usize;
                    piece.0.push(positions[i]);
                    piece.1.push(normals[i]);
                    piece.2.push(uvs[i]);
                    if !colors.is_empty() {
                        piece.5.push(colors[i]);
                    }
                    (piece.0.len() - 1) as u32
                });
                piece.3.push(new);
            }
            piece.4 = vec![slot; chunk.len()];
            pieces.push(piece);
        }
    }
    pieces
}

/// Static GLB for Roblox Studio's 3D Importer: the pose at
/// `frame`, one mesh per material, none over the triangle limit.
pub fn export_roblox_glb_at(scene: &Scene, frame: Option<f32>) -> Vec<u8> {
    let mut builder = GlbBuilder::default();
    let mut nodes = Vec::new();
    for object in &exported_objects(scene, frame) {
        let pieces = split_geometry(&baked_geometry(object), ROBLOX_MAX_TRIANGLES);
        let count = pieces.len();
        for (index, piece) in pieces.into_iter().enumerate() {
            let mut name = clean_name(&object.name);
            if count > 1 {
                name = format!("{name}_{}", index + 1);
            }
            if let Some(mesh) = builder.mesh_from(scene, object, piece) {
                builder.meshes[mesh]["name"] = serde_json::json!(name);
                nodes.push(serde_json::json!({ "name": name, "mesh": mesh }));
            }
        }
    }
    let roots: Vec<usize> = (0..nodes.len()).collect();
    builder.finish(nodes, roots, Vec::new(), Vec::new())
}

/// Roblox part data for one object: (position, rotation, size,
/// Shape token). PartType tokens: Ball=0, Block=1, Cylinder=2.
///
/// Approximation: this reads only the primitive kind and world
/// transform, so an edited or modified object exports as the
/// Part its primitive would have been — the edit-mode shape is
/// not represented. That keeps the model native and editable in
/// Studio without uploaded mesh assets; OBJ/GLB are the formats
/// that carry the real edited shape.
fn rbx_part(object: &ExportObject) -> (Vec3, Mat3, Vec3, u32) {
    let world = object.world;
    let columns = [
        world.x_axis.truncate(),
        world.y_axis.truncate(),
        world.z_axis.truncate(),
    ];
    let scale = sanitize(Vec3::new(
        columns[0].length(),
        columns[1].length(),
        columns[2].length(),
    ));
    // Rotation in Z-up space: normalized columns. A zero-scale axis
    // falls back to its basis vector; negative scale shows up as a
    // flipped column (reflection), which CFrame cannot represent —
    // accepted approximation, size stays positive.
    //
    // Shear is likewise dropped: under a rotated, non-uniformly
    // scaled parent the world columns are not orthogonal, but a
    // Roblox CFrame rotation must be orthonormal, so there is no
    // exact representation. Position and per-axis size stay exact;
    // orientation is the normalized-column approximation and
    // Studio orthonormalizes it on load, so a sheared part may sit
    // at a slightly different angle than in the editor. OBJ/GLB
    // bake the full matrix and keep the shear.
    let unit_or = |column: Vec3, fallback: Vec3| {
        if column.is_finite() && column.length_squared() > 1e-12 {
            column.normalize()
        } else {
            fallback
        }
    };
    let rotation_zup = Mat3::from_cols(
        unit_or(columns[0], Vec3::X),
        unit_or(columns[1], Vec3::Y),
        unit_or(columns[2], Vec3::Z),
    );
    // Basis change C maps (x,y,z) to (x,z,-y); rotations convert as
    // R_yup = C * R_zup * C^-1, and C^-1 = C^T (it is a rotation).
    let c = Mat3::from_cols(Vec3::X, Vec3::new(0.0, 0.0, -1.0), Vec3::Y);
    let rotation_yup = c * rotation_zup * c.transpose();
    let position = sanitize(zup_to_yup(world.transform_point3(Vec3::ZERO)));

    // Size axes in Y-up: X from scale.x, Y (up) from scale.z,
    // Z from scale.y. Base size is 2.
    let (sx, sy, sz) = (scale.x, scale.y, scale.z);
    match object.kind {
        Some(PrimitiveKind::Cube) => (
            position,
            rotation_yup,
            Vec3::new(2.0 * sx, 2.0 * sz, 2.0 * sy),
            1,
        ),
        Some(PrimitiveKind::Sphere) => (
            position,
            rotation_yup,
            Vec3::new(2.0 * sx, 2.0 * sz, 2.0 * sy),
            0,
        ),
        Some(PrimitiveKind::Plane) => (
            position,
            rotation_yup,
            Vec3::new(2.0 * sx, 0.2, 2.0 * sy),
            1,
        ),
        Some(PrimitiveKind::Torus) => {
            // Block placeholder: full width/depth, tube height.
            (
                position,
                rotation_yup,
                Vec3::new(2.0 * sx, 0.5 * sz, 2.0 * sy),
                1,
            )
        }
        Some(PrimitiveKind::Cylinder) | Some(PrimitiveKind::Cone) => {
            // Our cylinder/cone axis is Z-up Z, which becomes Y-up Y.
            // A Roblox cylinder's axis is its local X, so compose an
            // extra rotation Q (about Z by +90 degrees: local X -> Y,
            // local Y -> -X) inside the object rotation:
            // R_final * X = R_yup * (Q * X) = R_yup * Y, the axis.
            // Size.x is then the length (2*scale.z), Size.y the
            // diameter across object X (2*scale.x), Size.z the
            // diameter across object Z (2*scale.y). Cone keeps the
            // base diameter — documented approximation.
            let q = Mat3::from_cols(Vec3::Y, Vec3::NEG_X, Vec3::Z);
            (
                position,
                rotation_yup * q,
                Vec3::new(2.0 * sz, 2.0 * sx, 2.0 * sy),
                2,
            )
        }
        None => {
            // Curve/text: Block placeholder sized to the
            // evaluated bounds, centered where the geometry
            // actually is. The shape itself does not survive
            // into a Part (OBJ/GLB carry it).
            let (center, half) = object.bounds.unwrap_or((Vec3::ZERO, Vec3::splat(0.5)));
            let center_world = world.transform_point3(center);
            (
                sanitize(zup_to_yup(center_world)),
                rotation_yup,
                Vec3::new(
                    (2.0 * half.x * sx).max(0.05),
                    (2.0 * half.z * sz).max(0.05),
                    (2.0 * half.y * sy).max(0.05),
                ),
                1,
            )
        }
    }
}

fn xml_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            // XML 1.0 forbids most control characters outright
            // (even escaped); strip them so a name cannot make
            // the whole file unparseable.
            ch if ch.is_control() => {}
            _ => out.push(ch),
        }
    }
    out
}

/// Compact float for XML: up to 6 decimals, no trailing zeros.
fn fmt_xml(v: f32) -> String {
    let text = fmt_fixed(v);
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text == "-0" || text.is_empty() {
        "0".to_string()
    } else {
        text.to_string()
    }
}

pub fn export_rbxmx(scene: &Scene, model_name: &str) -> String {
    export_rbxmx_at(scene, model_name, None)
}

/// RBXMX of the pose at `frame`; Parts are static, so this is
/// a still of that moment, like OBJ.
pub fn export_rbxmx_at(scene: &Scene, model_name: &str, frame: Option<f32>) -> String {
    let objects = exported_objects(scene, frame);
    let exported_ids: HashSet<ObjectId> = objects.iter().map(|o| o.id).collect();
    // Referents must be unique across the file: Model is RBX0,
    // parts follow in scene order.
    let referents: HashMap<ObjectId, String> = objects
        .iter()
        .enumerate()
        .map(|(i, o)| (o.id, format!("RBX{}", i + 1)))
        .collect();
    let mut children: HashMap<ObjectId, Vec<&ExportObject>> = HashMap::new();
    let mut roots: Vec<&ExportObject> = Vec::new();
    for object in &objects {
        match object.parent {
            Some(parent) if exported_ids.contains(&parent) => {
                children.entry(parent).or_default().push(object);
            }
            _ => roots.push(object),
        }
    }

    let mut out = String::from(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n\
         <roblox xmlns:xmime=\"http://www.w3.org/2005/05/xmlmime\" \
         xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" \
         xsi:noNamespaceSchemaLocation=\"http://www.roblox.com/roblox.xsd\" version=\"4\">\n",
    );
    out.push_str("\t<Item class=\"Model\" referent=\"RBX0\">\n");
    out.push_str("\t\t<Properties>\n");
    out.push_str(&format!(
        "\t\t\t<string name=\"Name\">{}</string>\n",
        xml_escape(model_name)
    ));
    out.push_str("\t\t</Properties>\n");
    let mut visited = HashSet::new();
    for root in roots {
        write_rbx_item(
            scene,
            &mut out,
            root,
            &children,
            &referents,
            2,
            &mut visited,
        );
    }
    out.push_str("\t</Item>\n</roblox>\n");
    out
}

fn write_rbx_item(
    scene: &Scene,
    out: &mut String,
    object: &ExportObject,
    children: &HashMap<ObjectId, Vec<&ExportObject>>,
    referents: &HashMap<ObjectId, String>,
    depth: usize,
    visited: &mut HashSet<ObjectId>,
) {
    if !visited.insert(object.id) {
        return; // cycle guard for hand-edited project files
    }
    let indent = "\t".repeat(depth);
    let inner = "\t".repeat(depth + 1);
    let prop = "\t".repeat(depth + 2);
    let (position, rotation, size, shape) = rbx_part(object);
    // CFrame rotation elements are row-major R<row><col>; glam
    // stores columns, so R01 is the x of the Y column, etc.
    let r = [
        [rotation.x_axis.x, rotation.y_axis.x, rotation.z_axis.x],
        [rotation.x_axis.y, rotation.y_axis.y, rotation.z_axis.y],
        [rotation.x_axis.z, rotation.y_axis.z, rotation.z_axis.z],
    ];
    out.push_str(&format!(
        "{indent}<Item class=\"Part\" referent=\"{}\">\n",
        referents[&object.id]
    ));
    out.push_str(&format!("{inner}<Properties>\n"));
    out.push_str(&format!(
        "{prop}<string name=\"Name\">{}</string>\n",
        xml_escape(&object.name)
    ));
    out.push_str(&format!("{prop}<token name=\"Shape\">{shape}</token>\n"));
    out.push_str(&format!("{prop}<Vector3 name=\"Size\">\n"));
    out.push_str(&format!("{prop}\t<X>{}</X>\n", fmt_xml(size.x)));
    out.push_str(&format!("{prop}\t<Y>{}</Y>\n", fmt_xml(size.y)));
    out.push_str(&format!("{prop}\t<Z>{}</Z>\n", fmt_xml(size.z)));
    out.push_str(&format!("{prop}</Vector3>\n"));
    out.push_str(&format!("{prop}<CoordinateFrame name=\"CFrame\">\n"));
    out.push_str(&format!("{prop}\t<X>{}</X>\n", fmt_xml(position.x)));
    out.push_str(&format!("{prop}\t<Y>{}</Y>\n", fmt_xml(position.y)));
    out.push_str(&format!("{prop}\t<Z>{}</Z>\n", fmt_xml(position.z)));
    for (row, values) in r.iter().enumerate() {
        for (col, value) in values.iter().enumerate() {
            out.push_str(&format!(
                "{prop}\t<R{row}{col}>{}</R{row}{col}>\n",
                fmt_xml(*value)
            ));
        }
    }
    out.push_str(&format!("{prop}</CoordinateFrame>\n"));
    out.push_str(&format!("{prop}<bool name=\"Anchored\">true</bool>\n"));
    out.push_str(&format!("{prop}<bool name=\"CanCollide\">true</bool>\n"));
    // SmoothPlastic = 272. Color and transparency come from
    // material slot 0 (per-face slots do not survive into a
    // Part); BrickColor stays the neutral default because
    // Color3 is the authored color.
    out.push_str(&format!("{prop}<token name=\"Material\">272</token>\n"));
    out.push_str(&format!("{prop}<int name=\"BrickColor\">208</int>\n"));
    if let Some(material) = slot_material(scene, object, 0) {
        let baked = baked_material(material);
        let srgb = |linear: f32| {
            let c = linear.clamp(0.0, 1.0);
            if c <= 0.0031308 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            }
        };
        out.push_str(&format!("{prop}<Color3 name=\"Color\">\n"));
        out.push_str(&format!(
            "{prop}\t<R>{}</R>\n",
            fmt_xml(srgb(baked.base_color[0]))
        ));
        out.push_str(&format!(
            "{prop}\t<G>{}</G>\n",
            fmt_xml(srgb(baked.base_color[1]))
        ));
        out.push_str(&format!(
            "{prop}\t<B>{}</B>\n",
            fmt_xml(srgb(baked.base_color[2]))
        ));
        out.push_str(&format!("{prop}</Color3>\n"));
        let transparency = (1.0 - baked.base_color[3]).clamp(0.0, 1.0);
        if transparency > 0.0 {
            out.push_str(&format!(
                "{prop}<float name=\"Transparency\">{}</float>\n",
                fmt_xml(transparency)
            ));
        }
    }
    out.push_str(&format!("{inner}</Properties>\n"));
    if let Some(kids) = children.get(&object.id) {
        for kid in kids {
            write_rbx_item(scene, out, kid, children, referents, depth + 1, visited);
        }
    }
    out.push_str(&format!("{indent}</Item>\n"));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::ObjectId;

    #[test]
    fn obj_starter_counts() {
        let obj = export_obj(&Scene::starter());
        let count = |prefix: &str| obj.lines().filter(|line| line.starts_with(prefix)).count();
        assert!(obj.contains("o Cube"));
        assert_eq!(count("v "), 24);
        assert_eq!(count("vn "), 24);
        assert_eq!(count("f "), 12);
        assert!(!obj.contains("Camera"), "fixtures do not export");
        assert!(!obj.contains("Sun Light"));
    }

    #[test]
    fn obj_skips_hidden_and_offsets_indices() {
        let mut scene = Scene::starter();
        let second = scene.add_primitive(PrimitiveKind::Cube);
        let obj = export_obj(&scene);
        assert_eq!(obj.lines().filter(|l| l.starts_with("v ")).count(), 48);
        assert!(obj.contains("f 25/25/25"), "second cube indices offset");

        scene.get_mut(second).unwrap().visible = false;
        let obj = export_obj(&scene);
        assert_eq!(obj.lines().filter(|l| l.starts_with("v ")).count(), 24);
    }

    #[test]
    fn glb_header_and_json_chunk() {
        let glb = export_glb(&Scene::starter());
        let read_u32 = |at: usize| u32::from_le_bytes(glb[at..at + 4].try_into().unwrap());
        assert_eq!(read_u32(0), 0x4654_6C67, "glTF magic");
        assert_eq!(read_u32(4), 2, "version");
        assert_eq!(read_u32(8) as usize, glb.len(), "total length");

        let json_len = read_u32(12) as usize;
        assert!(json_len.is_multiple_of(4));
        assert_eq!(read_u32(16), 0x4E4F_534A, "JSON chunk type");
        let json: serde_json::Value =
            serde_json::from_slice(&glb[20..20 + json_len]).expect("JSON chunk parses");
        assert_eq!(json["asset"]["version"], "2.0");
        assert_eq!(json["meshes"].as_array().unwrap().len(), 1);
        assert_eq!(json["nodes"][0]["name"], "Cube");
        assert_eq!(json["materials"][0]["doubleSided"], true);

        let bin_at = 20 + json_len;
        let bin_len = read_u32(bin_at) as usize;
        assert_eq!(read_u32(bin_at + 4), 0x004E_4942, "BIN chunk type");
        assert_eq!(bin_at + 8 + bin_len, glb.len());
        assert_eq!(
            json["buffers"][0]["byteLength"].as_u64().unwrap() as usize,
            bin_len
        );
    }

    /// Minimal tag-balance check (no XML dependency in core).
    fn assert_tag_balanced(xml: &str) {
        let mut stack: Vec<&str> = Vec::new();
        let mut rest = xml;
        while let Some(start) = rest.find('<') {
            let end = rest[start..].find('>').expect("closed tag") + start;
            let tag = &rest[start + 1..end];
            rest = &rest[end + 1..];
            if tag.starts_with('?') || tag.ends_with('/') {
                continue;
            } else if let Some(name) = tag.strip_prefix('/') {
                assert_eq!(stack.pop(), Some(name.trim()), "mismatched </{name}>");
            } else {
                stack.push(tag.split_whitespace().next().unwrap());
            }
        }
        assert!(stack.is_empty(), "unclosed tags: {stack:?}");
    }

    #[test]
    fn rbxmx_starter_structure() {
        let xml = export_rbxmx(&Scene::starter(), "My Model");
        assert_tag_balanced(&xml);
        assert!(xml.contains("<roblox"));
        assert!(xml.contains("version=\"4\""));
        assert!(xml.contains("<Item class=\"Model\" referent=\"RBX0\">"));
        assert!(xml.contains("<string name=\"Name\">My Model</string>"));
        assert_eq!(xml.matches("class=\"Part\"").count(), 1);
        assert!(xml.contains("<token name=\"Shape\">1</token>"), "Block");
        assert!(xml.contains("<token name=\"Material\">272</token>"));
        assert!(xml.contains("<int name=\"BrickColor\">208</int>"));
        assert!(xml.contains("<bool name=\"Anchored\">true</bool>"));
    }

    #[test]
    fn rbxmx_known_transform() {
        let mut scene = Scene::starter();
        {
            let cube = scene.get_mut(ObjectId(0)).unwrap();
            cube.transform.location = Vec3::new(1.0, 2.0, 3.0);
            cube.transform.scale = Vec3::new(1.0, 2.0, 3.0);
        }
        let xml = export_rbxmx(&scene, "Model");
        // Position (1,2,3) Z-up -> (1,3,-2) Y-up.
        let cframe = xml.split("CoordinateFrame").nth(1).unwrap();
        assert!(cframe.contains("<X>1</X>"), "{cframe}");
        assert!(cframe.contains("<Y>3</Y>"));
        assert!(cframe.contains("<Z>-2</Z>"));
        assert!(cframe.contains("<R00>1</R00>"));
        assert!(cframe.contains("<R11>1</R11>"));
        assert!(cframe.contains("<R22>1</R22>"));
        // Size (2*sx, 2*sz, 2*sy) = (2, 6, 4).
        let size = xml.split("<Vector3 name=\"Size\">").nth(1).unwrap();
        assert!(size.contains("<X>2</X>"));
        assert!(size.contains("<Y>6</Y>"));
        assert!(size.contains("<Z>4</Z>"));
    }

    #[test]
    fn rbxmx_cylinder_axis_and_token() {
        let mut scene = Scene::starter();
        let cylinder = scene.add_primitive(PrimitiveKind::Cylinder);
        let xml = export_rbxmx(&scene, "Model");
        assert!(xml.contains("<token name=\"Shape\">2</token>"), "Cylinder");

        // Unrotated cylinder: local X must map to world Y (up),
        // i.e. rotation column X is (0,1,0) and Size.x is length.
        let object = exported_objects(&scene, None)
            .into_iter()
            .find(|o| o.id == cylinder)
            .unwrap();
        let (_, rotation, size, shape) = rbx_part(&object);
        assert_eq!(shape, 2);
        assert!((rotation.x_axis - Vec3::Y).length() < 1e-6);
        assert_eq!(size, Vec3::new(2.0, 2.0, 2.0));
    }

    #[test]
    fn rbxmx_nests_children_and_escapes_names() {
        let mut scene = Scene::starter();
        let child = scene.add_primitive(PrimitiveKind::Sphere);
        scene.get_mut(child).unwrap().name = "Ball <&> \"x\"".to_string();
        assert!(scene.set_parent(child, Some(ObjectId(0))));
        let xml = export_rbxmx(&scene, "M<&>");
        assert_tag_balanced(&xml);
        assert_eq!(xml.matches("class=\"Part\"").count(), 2);
        assert!(xml.contains("Ball &lt;&amp;&gt; &quot;x&quot;"));
        assert!(xml.contains("<string name=\"Name\">M&lt;&amp;&gt;</string>"));
        assert!(xml.contains("<token name=\"Shape\">0</token>"), "Ball");
        // Child item opens before the parent item closes: the last
        // </Item> belongs to the Model, second-to-last to the cube.
        let ball_at = xml.find("Ball").unwrap();
        let cube_close = xml.rfind("</Item>").unwrap();
        assert!(ball_at < cube_close);
    }

    /// Parse OBJ vertices/normals/faces and check every face's
    /// geometric normal agrees with its vertex normals (front
    /// faces point outward).
    fn assert_obj_faces_outward(obj: &str) {
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut faces = Vec::new();
        for line in obj.lines() {
            let mut parts = line.split_whitespace();
            match parts.next() {
                Some("v") => positions.push(Vec3::new(
                    parts.next().unwrap().parse().unwrap(),
                    parts.next().unwrap().parse().unwrap(),
                    parts.next().unwrap().parse().unwrap(),
                )),
                Some("vn") => normals.push(Vec3::new(
                    parts.next().unwrap().parse().unwrap(),
                    parts.next().unwrap().parse().unwrap(),
                    parts.next().unwrap().parse().unwrap(),
                )),
                Some("f") => {
                    let face: Vec<usize> = parts
                        .map(|corner| {
                            corner.split('/').next().unwrap().parse::<usize>().unwrap() - 1
                        })
                        .collect();
                    faces.push(face);
                }
                _ => {}
            }
        }
        assert!(!faces.is_empty());
        for face in faces {
            let [a, b, c] = [face[0], face[1], face[2]];
            let geometric = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
            if geometric.length_squared() < 1e-12 {
                continue;
            }
            let vertex = normals[a] + normals[b] + normals[c];
            assert!(geometric.dot(vertex) > 0.0, "face {face:?} points inward");
        }
    }

    #[test]
    fn mirrored_cube_winding_flips_in_obj_and_glb() {
        let plain = export_obj(&Scene::starter());
        assert!(plain.contains("f 1/1/1 2/2/2 3/3/3"), "plain first face");
        assert_obj_faces_outward(&plain);

        let mut scene = Scene::starter();
        scene.get_mut(ObjectId(0)).unwrap().transform.scale = Vec3::new(-1.0, 1.0, 1.0);
        let mirrored = export_obj(&scene);
        assert!(
            mirrored.contains("f 1/1/1 3/3/3 2/2/2"),
            "mirrored first face flips winding"
        );
        assert!(!mirrored.contains("f 1/1/1 2/2/2 3/3/3"));
        assert_obj_faces_outward(&mirrored);

        // Same flip in the GLB index buffer (accessor 2:
        // position, normal, then indices; UVs ship only with
        // a texture).
        let glb = export_glb(&scene);
        let read_u32 = |at: usize| u32::from_le_bytes(glb[at..at + 4].try_into().unwrap());
        let json_len = read_u32(12) as usize;
        let json: serde_json::Value =
            serde_json::from_slice(&glb[20..20 + json_len]).expect("JSON chunk parses");
        let bin_at = 20 + json_len + 8;
        let index_view = json["accessors"][2]["bufferView"].as_u64().unwrap() as usize;
        let index_offset = json["bufferViews"][index_view]["byteOffset"]
            .as_u64()
            .unwrap() as usize;
        let first_triangle: Vec<u32> = (0..3)
            .map(|i| read_u32(bin_at + index_offset + i * 4))
            .collect();
        assert_eq!(first_triangle, vec![0, 2, 1], "GLB winding flipped");

        // Mirroring through a parent flips the child too.
        let mut scene = Scene::starter();
        let child = scene.add_primitive(PrimitiveKind::Cube);
        assert!(scene.set_parent(child, Some(ObjectId(0))));
        scene.get_mut(ObjectId(0)).unwrap().transform.scale = Vec3::new(1.0, -2.0, 1.0);
        assert_obj_faces_outward(&export_obj(&scene));
    }

    #[test]
    fn plane_obj_is_double_sided() {
        let mut scene = Scene::starter();
        scene.get_mut(ObjectId(0)).unwrap().visible = false;
        scene.add_primitive(PrimitiveKind::Plane);
        let obj = export_obj(&scene);
        let faces: Vec<&str> = obj.lines().filter(|l| l.starts_with("f ")).collect();
        assert_eq!(faces.len(), 4, "2 triangles x 2 windings: {faces:?}");
        assert!(faces.contains(&"f 1/1/1 2/2/2 3/3/3"));
        assert!(faces.contains(&"f 1/1/1 3/3/3 2/2/2"), "reverse winding");
        assert!(faces.contains(&"f 1/1/1 3/3/3 4/4/4"));
        assert!(faces.contains(&"f 1/1/1 4/4/4 3/3/3"), "reverse winding");
    }

    #[test]
    fn empty_scene_glb_is_valid_empty_gltf() {
        let mut scene = Scene::starter();
        for object in scene.objects().to_vec() {
            scene.get_mut(object.id).unwrap().visible = false;
        }
        let glb = export_glb(&scene);
        let read_u32 = |at: usize| u32::from_le_bytes(glb[at..at + 4].try_into().unwrap());
        assert_eq!(read_u32(0), 0x4654_6C67, "glTF magic");
        assert_eq!(read_u32(4), 2, "version");
        assert_eq!(read_u32(8) as usize, glb.len(), "total length");
        let json_len = read_u32(12) as usize;
        assert!(json_len.is_multiple_of(4));
        assert_eq!(read_u32(16), 0x4E4F_534A, "JSON chunk type");
        assert_eq!(20 + json_len, glb.len(), "no BIN chunk for empty scene");
        let json: serde_json::Value =
            serde_json::from_slice(&glb[20..20 + json_len]).expect("JSON chunk parses");
        assert_eq!(json["asset"]["version"], "2.0");
        assert_eq!(json["scene"], 0);
        assert_eq!(json["scenes"].as_array().unwrap().len(), 1);
        // No empty arrays / zero-length buffers for a validator to
        // reject: the keys are absent entirely.
        for key in [
            "nodes",
            "meshes",
            "materials",
            "accessors",
            "bufferViews",
            "buffers",
        ] {
            assert!(json.get(key).is_none(), "{key} omitted when empty");
        }
        assert!(json["scenes"][0].get("nodes").is_none());
    }

    #[test]
    fn control_chars_stripped_from_obj_and_rbxmx_names() {
        let mut scene = Scene::starter();
        scene.get_mut(ObjectId(0)).unwrap().name = "Cu\u{1}be\u{7}\nInjected\rf 1 2 3".to_string();
        let obj = export_obj(&scene);
        assert!(!obj.chars().any(|ch| ch.is_control() && ch != '\n'));
        assert!(obj.contains("o Cu be  Injected f 1 2 3"), "{obj}");
        // The injected text stayed inside the name line.
        assert_eq!(obj.lines().filter(|l| l.starts_with("f ")).count(), 12);

        let xml = export_rbxmx(&scene, "Mo\u{2}del\u{b}");
        assert!(!xml
            .chars()
            .any(|ch| ch.is_control() && ch != '\n' && ch != '\t'));
        assert!(xml.contains("<string name=\"Name\">Model</string>"));
        assert!(xml.contains("CubeInjectedf 1 2 3"));
        assert_tag_balanced(&xml);
    }

    #[test]
    fn non_finite_values_sanitized_in_all_exports() {
        let mut scene = Scene::starter();
        {
            let cube = scene.get_mut(ObjectId(0)).unwrap();
            cube.transform.location = Vec3::new(f32::NAN, f32::INFINITY, 1.0);
            cube.transform.scale = Vec3::new(f32::INFINITY, 1.0, 1.0);
        }
        let obj = export_obj(&scene);
        assert!(!obj.contains("NaN") && !obj.contains("inf"), "{obj}");
        let xml = export_rbxmx(&scene, "Model");
        assert!(!xml.contains("NaN") && !xml.contains("inf"), "{xml}");
        assert_tag_balanced(&xml);

        // Every float in the GLB BIN chunk is finite, and the
        // position accessor min/max are finite numbers.
        let glb = export_glb(&scene);
        let read_u32 = |at: usize| u32::from_le_bytes(glb[at..at + 4].try_into().unwrap());
        let json_len = read_u32(12) as usize;
        let json: serde_json::Value =
            serde_json::from_slice(&glb[20..20 + json_len]).expect("JSON chunk parses");
        for bound in ["min", "max"] {
            for value in json["accessors"][0][bound].as_array().unwrap() {
                assert!(value.as_f64().is_some_and(|v| v.is_finite()));
            }
        }
        let bin_at = 20 + json_len + 8;
        let bin_len = read_u32(20 + json_len) as usize;
        for chunk in glb[bin_at..bin_at + bin_len].as_chunks::<4>().0 {
            let value = f32::from_le_bytes(*chunk);
            // Index data reinterpreted as float may be denormal
            // but never NaN/inf for small indices.
            assert!(value.is_finite(), "non-finite float in BIN chunk");
        }
    }
    #[test]
    fn edited_cube_exports_evaluated_geometry() {
        let mut scene = Scene::starter();
        scene
            .ensure_editable(ObjectId(0))
            .unwrap()
            .extrude_faces(&[0], 1.0)
            .expect("extrude");
        // 10 quad faces, flat-shaded: 40 vertices, 20 triangles.
        let obj = export_obj(&scene);
        assert_eq!(obj.lines().filter(|l| l.starts_with("v ")).count(), 40);
        assert_eq!(obj.lines().filter(|l| l.starts_with("f ")).count(), 20);
        assert_obj_faces_outward(&obj);
        // Extruded top reaches local z=2, cube at z=1: Y-up y=3.
        assert!(obj.contains("v -1.000000 3.000000 1.000000"), "{obj}");

        let glb = export_glb(&scene);
        let read_u32 = |at: usize| u32::from_le_bytes(glb[at..at + 4].try_into().unwrap());
        let json_len = read_u32(12) as usize;
        let json: serde_json::Value =
            serde_json::from_slice(&glb[20..20 + json_len]).expect("JSON chunk parses");
        assert_eq!(json["accessors"][0]["count"], 40, "position count");
        assert_eq!(json["accessors"][2]["count"], 60, "index count");
    }

    #[test]
    fn mirrored_object_exports_evaluated_geometry() {
        use crate::modifiers::{Axis, Modifier};
        let mut scene = Scene::starter();
        // Half cube against the YZ plane, mirrored on X.
        let mesh = scene.ensure_editable(ObjectId(0)).unwrap();
        let all: Vec<u32> = (0..mesh.vertices.len() as u32).collect();
        mesh.move_vertices(&all, Vec3::X).expect("shift half");
        scene
            .get_mut(ObjectId(0))
            .unwrap()
            .modifiers
            .push(Modifier::mirror(Axis::X));
        // Evaluated: 10 quad faces -> 40 flat vertices.
        let obj = export_obj(&scene);
        assert_eq!(obj.lines().filter(|l| l.starts_with("v ")).count(), 40);
        assert_obj_faces_outward(&obj);
        // Both halves present: x reaches -2 and +2.
        assert!(obj.contains("v -2.000000"), "{obj}");
        assert!(obj.contains("v 2.000000"), "{obj}");

        // Modifier on a pristine primitive evaluates too (no
        // edit-mode conversion needed first).
        let mut scene = Scene::starter();
        scene
            .get_mut(ObjectId(0))
            .unwrap()
            .modifiers
            .push(Modifier::array(3, Vec3::new(2.5, 0.0, 0.0)));
        let obj = export_obj(&scene);
        assert_eq!(
            obj.lines().filter(|l| l.starts_with("v ")).count(),
            72,
            "3 copies x 6 faces x 4 flat vertices"
        );
    }

    #[test]
    fn rbxmx_edited_object_keeps_part_placeholder() {
        let mut scene = Scene::starter();
        scene
            .ensure_editable(ObjectId(0))
            .unwrap()
            .extrude_faces(&[0], 3.0)
            .expect("extrude");
        // Documented approximation: still one Block Part sized by
        // the object transform, edit shape not represented.
        let xml = export_rbxmx(&scene, "Model");
        assert_tag_balanced(&xml);
        assert_eq!(xml.matches("class=\"Part\"").count(), 1);
        assert!(xml.contains("<token name=\"Shape\">1</token>"), "Block");
        let size = xml.split("<Vector3 name=\"Size\">").nth(1).unwrap();
        assert!(size.contains("<X>2</X>") && size.contains("<Y>2</Y>"));
    }

    #[test]
    fn roblox_glb_splits_oversized_meshes() {
        let quad: BakedGeometry = (
            vec![Vec3::ZERO; 4],
            vec![Vec3::Y; 4],
            vec![[0.0; 2]; 4],
            vec![0, 1, 2, 0, 2, 3],
            vec![0, 0],
            Vec::new(),
        );
        let pieces = split_geometry(&quad, 1);
        assert_eq!(pieces.len(), 2);
        assert!(pieces.iter().all(|p| p.0.len() == 3 && p.3 == [0, 1, 2]));

        // Slots never mix in one piece, and UVs/colors ride
        // along with the vertices they belong to.
        let two_slots: BakedGeometry = (
            vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z],
            vec![Vec3::Y; 4],
            vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            vec![0, 1, 2, 1, 3, 2],
            vec![0, 1],
            vec![[1.0, 0.0, 0.0, 1.0]; 4],
        );
        let pieces = split_geometry(&two_slots, ROBLOX_MAX_TRIANGLES);
        assert_eq!(pieces.len(), 2);
        assert_eq!(pieces[0].4, [0]);
        assert_eq!(pieces[1].4, [1]);
        assert!(pieces
            .iter()
            .all(|p| p.2.len() == p.0.len() && p.5.len() == p.0.len()));
        assert!(pieces.iter().all(|p| p.3.len() / 3 <= ROBLOX_MAX_TRIANGLES));
    }

    #[test]
    fn stretched_ball_and_cylinder_need_the_mesh_export() {
        let keeps = |kind, scale| {
            let mut scene = Scene::starter();
            scene.delete(ObjectId(0));
            let id = scene.add_primitive(kind);
            scene.get_mut(id).unwrap().transform.scale = scale;
            rbxmx_keeps_shape(&scene)
        };
        let (ball, cylinder) = (PrimitiveKind::Sphere, PrimitiveKind::Cylinder);
        assert!(keeps(ball, Vec3::splat(3.0)));
        assert!(!keeps(ball, Vec3::new(1.0, 1.0, 4.0)));
        assert!(keeps(cylinder, Vec3::new(2.0, 2.0, 5.0)), "length is free");
        assert!(!keeps(cylinder, Vec3::new(2.0, 1.0, 1.0)));
    }

    #[test]
    fn roblox_export_picks_glb_for_edited_meshes() {
        let mut scene = Scene::starter();
        assert!(rbxmx_keeps_shape(&scene));
        scene
            .ensure_editable(ObjectId(0))
            .unwrap()
            .extrude_faces(&[0], 3.0)
            .expect("extrude");
        assert!(!rbxmx_keeps_shape(&scene));
        let json = glb_json(&export_roblox_glb_at(&scene, None));
        assert_eq!(json["meshes"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn empty_edited_mesh_exports_safely() {
        let mut scene = Scene::starter();
        let mesh = scene.ensure_editable(ObjectId(0)).unwrap();
        let all: Vec<u32> = (0..mesh.faces.len() as u32).collect();
        mesh.delete_faces(&all).expect("delete every face");
        let obj = export_obj(&scene);
        assert!(obj.contains("o Cube"));
        assert_eq!(obj.lines().filter(|l| l.starts_with("v ")).count(), 0);
        // GLB skips the object: valid empty glTF, no zero-count
        // accessors.
        let glb = export_glb(&scene);
        let read_u32 = |at: usize| u32::from_le_bytes(glb[at..at + 4].try_into().unwrap());
        let json_len = read_u32(12) as usize;
        let json: serde_json::Value =
            serde_json::from_slice(&glb[20..20 + json_len]).expect("JSON chunk parses");
        assert!(json.get("meshes").is_none());
    }
    #[test]
    fn multi_material_textured_export() {
        use crate::material::{encode_png, TextureData, MATERIAL_PRESETS};
        let mut scene = Scene::starter();
        // Slot 0: textured default. Slot 1: glass (BLEND).
        // Slot 2: neon (emissive strength extension).
        let png = encode_png(2, 2, &[0, 255, 0, 255].repeat(4)).expect("png");
        scene.material_mut(crate::MaterialId(0)).unwrap().texture =
            Some(TextureData::import(&png).expect("texture"));
        for label in ["Glass", "Neon"] {
            let id = scene.add_material();
            let preset = MATERIAL_PRESETS.iter().find(|p| p.label == label).unwrap();
            let material = scene.material_mut(id).unwrap();
            material.name = label.to_string();
            material.apply_preset(preset);
            scene.add_material_slot(ObjectId(0), id).expect("slot");
        }
        scene
            .ensure_editable(ObjectId(0))
            .unwrap()
            .assign_face_material(&[0], 1)
            .expect("glass face");
        scene
            .ensure_editable(ObjectId(0))
            .unwrap()
            .assign_face_material(&[1], 2)
            .expect("neon face");

        // OBJ: vt lines and one usemtl group per used slot.
        let obj = export_obj(&scene);
        assert_eq!(obj.lines().filter(|l| l.starts_with("vt ")).count(), 24);
        assert!(obj.contains("usemtl Material"), "{obj}");
        assert!(obj.contains("usemtl Glass"));
        assert!(obj.contains("usemtl Neon"));
        assert!(obj.contains("texture in GLB export only"));

        // GLB: three materials, three primitives, embedded image.
        let glb = export_glb(&scene);
        let read_u32 = |at: usize| u32::from_le_bytes(glb[at..at + 4].try_into().unwrap());
        let json_len = read_u32(12) as usize;
        let json: serde_json::Value =
            serde_json::from_slice(&glb[20..20 + json_len]).expect("JSON chunk parses");
        assert_eq!(json["materials"].as_array().unwrap().len(), 3);
        assert_eq!(json["meshes"][0]["primitives"].as_array().unwrap().len(), 3);
        // Materials are ordered by first use (glass face first),
        // so look them up by name.
        let by_name = |name: &str| {
            json["materials"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["name"] == name)
                .unwrap_or_else(|| panic!("material {name} in {json}"))
                .clone()
        };
        assert_eq!(
            by_name("Material")["pbrMetallicRoughness"]["baseColorTexture"]["index"],
            0
        );
        assert_eq!(json["images"][0]["mimeType"], "image/png");
        assert_eq!(by_name("Glass")["alphaMode"], "BLEND");
        assert_eq!(json["extensionsUsed"][0], "KHR_materials_emissive_strength");
        assert_eq!(
            by_name("Neon")["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"],
            3.0
        );
        // TEXCOORD_0 only on the textured primitive.
        let textured = json["meshes"][0]["primitives"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["attributes"]["TEXCOORD_0"].is_number())
            .count();
        assert_eq!(textured, 1);

        // RBXMX: slot 0 color present, no transparency (opaque).
        let xml = export_rbxmx(&scene, "Model");
        assert!(xml.contains("<Color3 name=\"Color\">"), "{xml}");
        assert!(!xml.contains("Transparency"));
    }

    fn glb_json(glb: &[u8]) -> serde_json::Value {
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        serde_json::from_slice(&glb[20..20 + json_len]).expect("JSON chunk parses")
    }

    #[test]
    fn animated_glb_has_sampled_trs_channels_and_camera() {
        use crate::animation::{Channel, Interpolation};
        let mut scene = Scene::starter();
        scene.animation.fps = 24;
        scene.animation.frame_start = 1;
        scene.animation.frame_end = 25;
        let base = scene.get(ObjectId(0)).unwrap().transform;
        scene
            .animation
            .insert_keys(ObjectId(0), 1, &base, &Channel::ALL, Interpolation::EaseOut);
        let mut lifted = base;
        lifted.location.z = 5.0;
        scene.animation.insert_keys(
            ObjectId(0),
            25,
            &lifted,
            &Channel::ALL,
            Interpolation::Linear,
        );
        // Key the camera too: it must get channels like any node.
        let cam_base = scene.get(ObjectId(1)).unwrap().transform;
        scene.animation.insert_keys(
            ObjectId(1),
            1,
            &cam_base,
            &[Channel::Location],
            Interpolation::Linear,
        );
        let mut cam_moved = cam_base;
        cam_moved.location.x = 9.0;
        scene.animation.insert_keys(
            ObjectId(1),
            25,
            &cam_moved,
            &[Channel::Location],
            Interpolation::Linear,
        );

        let glb = export_glb(&scene);
        let json = glb_json(&glb);
        // Hierarchy: cube, camera, sun nodes; camera definition.
        assert_eq!(json["nodes"].as_array().unwrap().len(), 3);
        assert_eq!(json["cameras"].as_array().unwrap().len(), 1);
        assert_eq!(json["cameras"][0]["type"], "perspective");
        assert!(json["nodes"][1]["camera"].is_number());
        // One animation, 4 channels (cube TRS + camera T),
        // sampled every frame: 25 samples, times 0..=1s at 24fps.
        let animations = json["animations"].as_array().unwrap();
        assert_eq!(animations.len(), 1);
        let channels = animations[0]["channels"].as_array().unwrap();
        assert_eq!(channels.len(), 4);
        let paths: Vec<&str> = channels
            .iter()
            .map(|channel| channel["target"]["path"].as_str().unwrap())
            .collect();
        assert_eq!(paths, ["translation", "rotation", "scale", "translation"]);
        let samplers = animations[0]["samplers"].as_array().unwrap();
        for sampler in samplers {
            assert_eq!(sampler["interpolation"], "LINEAR");
            let input = sampler["input"].as_u64().unwrap() as usize;
            let accessor = &json["accessors"][input];
            assert_eq!(accessor["count"], 25, "one sample per frame");
            assert_eq!(accessor["min"][0], 0.0);
            assert_eq!(accessor["max"][0], 1.0, "24 frames at 24 fps");
            let output = sampler["output"].as_u64().unwrap() as usize;
            assert_eq!(json["accessors"][output]["count"], 25);
        }
        // Cube translation samples: Y-up, so Z-up height is +Y.
        // Ease-out means the midpoint sample is past halfway.
        let bin_at = 20 + u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let bin = &glb[bin_at + 8..];
        let read_accessor = |index: usize| -> Vec<f32> {
            let accessor = &json["accessors"][index];
            let view = &json["bufferViews"][accessor["bufferView"].as_u64().unwrap() as usize];
            let offset = view["byteOffset"].as_u64().unwrap() as usize;
            let count = accessor["count"].as_u64().unwrap() as usize;
            let components = match accessor["type"].as_str().unwrap() {
                "VEC3" => 3,
                "VEC4" => 4,
                _ => 1,
            };
            (0..count * components)
                .map(|i| {
                    let at = offset + i * 4;
                    f32::from_le_bytes(bin[at..at + 4].try_into().unwrap())
                })
                .collect()
        };
        let cube_t = read_accessor(samplers[0]["output"].as_u64().unwrap() as usize);
        assert!((cube_t[1] - 1.0).abs() < 1e-5, "starts at height 1");
        assert!((cube_t[24 * 3 + 1] - 5.0).abs() < 1e-5, "ends at height 5");
        assert!(
            cube_t[12 * 3 + 1] > 4.0,
            "ease-out midpoint {}",
            cube_t[12 * 3 + 1]
        );
        // Static node pose is frame one.
        assert_eq!(json["nodes"][0]["translation"][1], 1.0);
    }

    #[test]
    fn static_glb_exports_camera_without_animation() {
        let scene = Scene::starter();
        let json = glb_json(&export_glb(&scene));
        assert!(json.get("animations").is_none());
        assert_eq!(json["cameras"].as_array().unwrap().len(), 1);
        // Cube mesh node + camera node.
        assert_eq!(json["nodes"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn obj_and_rbxmx_export_the_current_frame_pose() {
        use crate::animation::{Channel, Interpolation};
        let mut scene = Scene::starter();
        let base = scene.get(ObjectId(0)).unwrap().transform;
        scene
            .animation
            .insert_keys(ObjectId(0), 1, &base, &Channel::ALL, Interpolation::Linear);
        let mut lifted = base;
        lifted.location.z = 5.0;
        scene.animation.insert_keys(
            ObjectId(0),
            25,
            &lifted,
            &Channel::ALL,
            Interpolation::Linear,
        );
        // At frame 25 the cube top sits at Y-up y = 6.
        let obj = export_obj_at(&scene, Some(25.0));
        assert!(obj.contains("v -1.000000 6.000000"), "lifted pose in OBJ");
        let obj_base = export_obj_at(&scene, None);
        assert!(obj_base.contains("v -1.000000 2.000000"), "authored pose");
        let xml = export_rbxmx_at(&scene, "M", Some(25.0));
        assert!(xml.contains("<Y>5</Y>"), "lifted Part position: {xml}");
    }

    #[test]
    fn glb_skin_and_morph_structure() {
        let mut scene = Scene::starter();
        let cube = ObjectId(0);
        let armature = scene.add_armature();
        // Second bone child of the starter bone.
        let root_bone = scene
            .get(armature)
            .unwrap()
            .armature
            .as_ref()
            .unwrap()
            .bones[0]
            .id;
        scene
            .get_mut(armature)
            .unwrap()
            .armature
            .as_mut()
            .unwrap()
            .add_bone(
                "Tip",
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(0.0, 0.0, 2.0),
                Some(root_bone),
            );
        assert!(scene.bind_mesh_to_armature(cube, armature));
        let count = scene.get(cube).unwrap().base_mesh().unwrap().vertices.len();
        let all: Vec<u32> = (0..count as u32).collect();
        scene.assign_vertex_weights(cube, root_bone, "Bone", &all, 1.0);
        let key = scene.add_shape_key(cube, "Stretch").unwrap();
        scene.get_mut(cube).unwrap().shape_keys[key].value = 0.5;
        scene.get_mut(cube).unwrap().shape_keys[key].deltas = vec![Vec3::new(0.0, 0.0, 0.5); count];
        scene.animation.insert_bone_key(
            armature,
            root_bone,
            1,
            Vec3::ZERO,
            crate::animation::Interpolation::Linear,
        );
        scene.animation.insert_bone_key(
            armature,
            root_bone,
            13,
            Vec3::new(45.0, 0.0, 0.0),
            crate::animation::Interpolation::Linear,
        );
        scene.animation.insert_shape_key(
            cube,
            "Stretch",
            1,
            0.0,
            crate::animation::Interpolation::Linear,
        );
        scene.animation.insert_shape_key(
            cube,
            "Stretch",
            13,
            1.0,
            crate::animation::Interpolation::Linear,
        );
        let glb = export_glb(&scene);
        let json = glb_json(&glb);
        let skins = json["skins"].as_array().expect("skins");
        assert_eq!(skins.len(), 1);
        assert_eq!(skins[0]["joints"].as_array().unwrap().len(), 2);
        assert!(skins[0]["inverseBindMatrices"].is_number());
        let mesh = json["meshes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|mesh| mesh["name"] == "Cube")
            .expect("cube mesh");
        let primitive = &mesh["primitives"][0];
        assert!(primitive["attributes"]["JOINTS_0"].is_number());
        assert!(primitive["attributes"]["WEIGHTS_0"].is_number());
        assert_eq!(primitive["targets"].as_array().unwrap().len(), 1);
        assert!(primitive["targets"][0]["POSITION"].is_number());
        assert_eq!(mesh["weights"][0].as_f64().unwrap(), 0.0, "frame 1 weight");
        assert_eq!(mesh["extras"]["targetNames"][0], "Stretch");
        let nodes = json["nodes"].as_array().unwrap();
        let cube_node = nodes.iter().find(|node| node["name"] == "Cube").unwrap();
        assert!(cube_node["skin"].is_number());
        // Bone rotation + morph weights channels exist.
        let channels = json["animations"][0]["channels"].as_array().unwrap();
        assert!(channels
            .iter()
            .any(|channel| channel["target"]["path"] == "weights"));
        assert!(channels
            .iter()
            .any(|channel| channel["target"]["path"] == "rotation"));
        // OBJ bakes the deformed pose at the frame instead.
        let obj = export_obj_at(&scene, Some(13.0));
        assert!(obj.contains("o Cube"));
    }
    #[test]
    fn curve_text_and_node_material_export() {
        use crate::material_nodes::NodeGraph;
        use crate::scene::CurvePreset;
        let mut scene = Scene::starter();
        scene.add_curve(CurvePreset::Circle);
        scene.add_text();
        scene.material_mut(MaterialId(0)).unwrap().node_graph =
            Some(NodeGraph::preset_checker_floor());
        let obj = export_obj(&scene);
        assert!(obj.contains("o Circle Curve"), "{obj:.200}");
        assert!(obj.contains("o Text"));
        assert!(obj.contains("node graph baked"), "bake is stated");
        let glb = export_glb(&scene);
        let json = glb_json(&glb);
        let names: Vec<&str> = json["meshes"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|mesh| mesh["name"].as_str())
            .collect();
        assert!(names.contains(&"Circle Curve"), "{names:?}");
        assert!(names.contains(&"Text"), "{names:?}");
        // Checker at UV center: cell (4,4) is color_a, rough 0.35.
        let material = &json["materials"][0]["pbrMetallicRoughness"];
        assert!((material["roughnessFactor"].as_f64().unwrap() - 0.35).abs() < 1e-6);
        let base = material["baseColorFactor"].as_array().unwrap();
        assert!((base[0].as_f64().unwrap() - 0.85).abs() < 1e-6, "{base:?}");
        let rbx = export_rbxmx(&scene, "P6");
        assert!(rbx.contains("Circle Curve"));
        assert!(rbx.contains("Text"));
    }
}
