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
//! Edited and modified objects export their evaluated mesh
//! (edited geometry with the modifier stack applied, flat-shaded)
//! to OBJ and GLB; pristine primitives export exactly as before.
//! An object whose evaluated mesh has no faces (every face
//! deleted in edit mode) is skipped by GLB and writes only its
//! name line to OBJ. If modifier evaluation fails (invalid
//! parameters can only arrive by bypassing project validation),
//! export falls back to the unmodified base mesh rather than
//! failing, matching the sanitize-don't-fail rule above.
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

use glam::{Mat3, Mat4, Vec3};

use crate::edit_mesh::EditMesh;
use crate::mesh::primitive_mesh;
use crate::scene::{ObjectId, PrimitiveKind, Scene};

struct ExportObject {
    id: ObjectId,
    name: String,
    kind: PrimitiveKind,
    parent: Option<ObjectId>,
    world: Mat4,
    /// Evaluated edit-mode mesh for edited/modified objects.
    /// `None` keeps the pristine primitive path (shared geometry,
    /// smooth normals, double-sided plane triangles in OBJ).
    evaluated: Option<EditMesh>,
}

fn exported_objects(scene: &Scene) -> Vec<ExportObject> {
    scene
        .objects()
        .iter()
        .filter_map(|object| {
            let kind = object.primitive()?;
            if !scene.effectively_visible(object.id) {
                return None;
            }
            // Edited/modified objects bake their evaluated mesh;
            // evaluation failure falls back to the base mesh (see
            // module docs), never to a failed export.
            let evaluated = if object.is_edited() || object.has_active_modifiers() {
                match object.evaluated_mesh() {
                    Some(Ok(mesh)) => Some(mesh),
                    _ => object.base_mesh(),
                }
            } else {
                None
            };
            Some(ExportObject {
                id: object.id,
                name: object.name.clone(),
                kind,
                parent: object.parent,
                world: scene.world_matrix(object.id),
                evaluated,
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

/// World-space, Y-up positions and normals for one object.
fn baked_geometry(object: &ExportObject) -> (Vec<Vec3>, Vec<Vec3>, Vec<u32>) {
    let mesh = match &object.evaluated {
        Some(evaluated) => evaluated.to_mesh_data(),
        None => primitive_mesh(object.kind),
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
    let mut indices = mesh.indices;
    if determinant < 0.0 {
        for triangle in indices.as_chunks_mut::<3>().0 {
            triangle.swap(1, 2);
        }
    }
    (positions, normals, indices)
}

fn fmt_fixed(v: f32) -> String {
    // Fold -0.000000 so diffs of exported files stay clean, and
    // never write NaN/inf into a text export.
    let v = finite_or_zero(v);
    format!("{:.6}", if v == 0.0 { 0.0 } else { v })
}

pub fn export_obj(scene: &Scene) -> String {
    let mut out = String::from("# AinForge OBJ export (Y-up)\n");
    let mut offset: u32 = 1; // OBJ indices are 1-based and global
    for object in exported_objects(scene) {
        let (positions, normals, indices) = baked_geometry(&object);
        // Control characters would break the line-based format
        // (a newline in a name injects whole OBJ statements).
        let name: String = object
            .name
            .chars()
            .map(|ch| if ch.is_control() { ' ' } else { ch })
            .collect();
        out.push_str(&format!("o {name}\n"));
        for p in &positions {
            out.push_str(&format!(
                "v {} {} {}\n",
                fmt_fixed(p.x),
                fmt_fixed(p.y),
                fmt_fixed(p.z)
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
        for triangle in indices.as_chunks::<3>().0 {
            let (a, b, c) = (
                triangle[0] + offset,
                triangle[1] + offset,
                triangle[2] + offset,
            );
            out.push_str(&format!("f {a}//{a} {b}//{b} {c}//{c}\n"));
            // Planes are double-sided in the renderer (culling
            // disabled), but OBJ here carries no material to say
            // so — emit the reverse winding too, or the plane
            // vanishes from below in other tools. GLB needs no
            // extra triangles: its material is doubleSided.
            // Only the pristine plane gets reverse triangles: an
            // edited plane exports its authored winding, like any
            // other edited mesh.
            if object.kind == PrimitiveKind::Plane && object.evaluated.is_none() {
                out.push_str(&format!("f {a}//{a} {c}//{c} {b}//{b}\n"));
            }
        }
        offset += positions.len() as u32;
    }
    out
}

pub fn export_glb(scene: &Scene) -> Vec<u8> {
    let objects = exported_objects(scene);
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut meshes = Vec::new();
    let mut nodes = Vec::new();

    // Append one attribute/index array to the BIN chunk and return
    // its accessor index. All element sizes are 4 bytes, so views
    // stay 4-byte aligned; pad anyway to keep the invariant local.
    let mut push_accessor = |bin: &mut Vec<u8>,
                             bytes: &[u8],
                             component_type: u32,
                             count: usize,
                             accessor_type: &str,
                             min_max: Option<(Vec3, Vec3)>|
     -> usize {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let view_index = buffer_views.len();
        buffer_views.push(serde_json::json!({
            "buffer": 0,
            "byteOffset": bin.len(),
            "byteLength": bytes.len(),
        }));
        bin.extend_from_slice(bytes);
        let mut accessor = serde_json::json!({
            "bufferView": view_index,
            "componentType": component_type,
            "count": count,
            "type": accessor_type,
        });
        if let Some((min, max)) = min_max {
            accessor["min"] = serde_json::json!(min.to_array());
            accessor["max"] = serde_json::json!(max.to_array());
        }
        accessors.push(accessor);
        accessors.len() - 1
    };

    for object in &objects {
        let (positions, normals, indices) = baked_geometry(object);
        if indices.is_empty() {
            // No faces (all deleted in edit mode): a zero-count
            // accessor is invalid glTF, so the object is skipped.
            continue;
        }
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for p in &positions {
            min = min.min(*p);
            max = max.max(*p);
        }
        let position_bytes: Vec<u8> = positions
            .iter()
            .flat_map(|p| p.to_array())
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let normal_bytes: Vec<u8> = normals
            .iter()
            .flat_map(|n| n.to_array())
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let index_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();

        // 5126 = float, 5125 = unsigned int.
        let position_accessor = push_accessor(
            &mut bin,
            &position_bytes,
            5126,
            positions.len(),
            "VEC3",
            Some((min, max)),
        );
        let normal_accessor =
            push_accessor(&mut bin, &normal_bytes, 5126, normals.len(), "VEC3", None);
        let index_accessor =
            push_accessor(&mut bin, &index_bytes, 5125, indices.len(), "SCALAR", None);

        meshes.push(serde_json::json!({
            "name": object.name,
            "primitives": [{
                "attributes": { "POSITION": position_accessor, "NORMAL": normal_accessor },
                "indices": index_accessor,
                "material": 0,
                "mode": 4,
            }],
        }));
        nodes.push(serde_json::json!({
            "name": object.name,
            "mesh": meshes.len() - 1,
        }));
    }

    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    // glTF arrays, when present, must be non-empty, and a buffer's
    // byteLength must be at least 1 — so an empty scene (all
    // meshes hidden/deleted) omits nodes/meshes/accessors/
    // bufferViews/buffers/materials and the BIN chunk entirely
    // instead of emitting empty arrays a validator rejects. The
    // result is a valid empty glTF: asset + one empty scene.
    let mut gltf = serde_json::json!({
        "asset": { "version": "2.0", "generator": "AinForge" },
        "scene": 0,
        "scenes": [{}],
    });
    if !nodes.is_empty() {
        let node_indices: Vec<usize> = (0..nodes.len()).collect();
        gltf["scenes"] = serde_json::json!([{ "nodes": node_indices }]);
        gltf["nodes"] = serde_json::json!(nodes);
        gltf["meshes"] = serde_json::json!(meshes);
        gltf["materials"] = serde_json::json!([{
            "name": "Default",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.8, 0.8, 0.8, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.5,
            },
            "doubleSided": true,
        }]);
        gltf["accessors"] = serde_json::json!(accessors);
        gltf["bufferViews"] = serde_json::json!(buffer_views);
        gltf["buffers"] = serde_json::json!([{ "byteLength": bin.len() }]);
    }
    // Serializing this JSON value cannot fail (plain data, finite
    // floats after sanitizing); expect documents that invariant
    // instead of silently writing a placeholder document.
    let mut json = serde_json::to_string(&gltf).expect("glTF JSON serializes");
    while !json.len().is_multiple_of(4) {
        json.push(' '); // JSON chunk pads with spaces
    }

    let bin_chunk_len = if bin.is_empty() { 0 } else { 8 + bin.len() };
    let total_length = 12 + 8 + json.len() + bin_chunk_len;
    let mut out = Vec::with_capacity(total_length);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_length as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(json.as_bytes());
    if !bin.is_empty() {
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
        out.extend_from_slice(&bin);
    }
    out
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
        PrimitiveKind::Cube => (
            position,
            rotation_yup,
            Vec3::new(2.0 * sx, 2.0 * sz, 2.0 * sy),
            1,
        ),
        PrimitiveKind::Sphere => (
            position,
            rotation_yup,
            Vec3::new(2.0 * sx, 2.0 * sz, 2.0 * sy),
            0,
        ),
        PrimitiveKind::Plane => (
            position,
            rotation_yup,
            Vec3::new(2.0 * sx, 0.2, 2.0 * sy),
            1,
        ),
        PrimitiveKind::Torus => {
            // Block placeholder: full width/depth, tube height.
            (
                position,
                rotation_yup,
                Vec3::new(2.0 * sx, 0.5 * sz, 2.0 * sy),
                1,
            )
        }
        PrimitiveKind::Cylinder | PrimitiveKind::Cone => {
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
    let objects = exported_objects(scene);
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
        write_rbx_item(&mut out, root, &children, &referents, 2, &mut visited);
    }
    out.push_str("\t</Item>\n</roblox>\n");
    out
}

fn write_rbx_item(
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
    // SmoothPlastic = 272, Light stone grey BrickColor = 208.
    out.push_str(&format!("{prop}<token name=\"Material\">272</token>\n"));
    out.push_str(&format!("{prop}<int name=\"BrickColor\">208</int>\n"));
    out.push_str(&format!("{inner}</Properties>\n"));
    if let Some(kids) = children.get(&object.id) {
        for kid in kids {
            write_rbx_item(out, kid, children, referents, depth + 1, visited);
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
        assert!(obj.contains("f 25//25"), "second cube indices offset");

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
        let object = exported_objects(&scene)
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
        assert!(plain.contains("f 1//1 2//2 3//3"), "plain first face");
        assert_obj_faces_outward(&plain);

        let mut scene = Scene::starter();
        scene.get_mut(ObjectId(0)).unwrap().transform.scale = Vec3::new(-1.0, 1.0, 1.0);
        let mirrored = export_obj(&scene);
        assert!(
            mirrored.contains("f 1//1 3//3 2//2"),
            "mirrored first face flips winding"
        );
        assert!(!mirrored.contains("f 1//1 2//2 3//3"));
        assert_obj_faces_outward(&mirrored);

        // Same flip in the GLB index buffer (accessor 2).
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
        assert!(faces.contains(&"f 1//1 2//2 3//3"));
        assert!(faces.contains(&"f 1//1 3//3 2//2"), "reverse winding");
        assert!(faces.contains(&"f 1//1 3//3 4//4"));
        assert!(faces.contains(&"f 1//1 4//4 3//3"), "reverse winding");
    }

    #[test]
    fn empty_scene_glb_is_valid_empty_gltf() {
        let mut scene = Scene::starter();
        scene.get_mut(ObjectId(0)).unwrap().visible = false;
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
}
