//! Non-destructive modifier stack, evaluated on a copy of the
//! base mesh. The stack lives on the scene object; applying it
//! bakes the evaluated mesh into the object's edited mesh and
//! clears the stack (see `Scene::apply_modifiers`).
//!
//! Evaluation is pure: `evaluate(base, stack)` folds each enabled
//! modifier over the mesh in stack order and never touches the
//! base. Disabled modifiers are skipped, as in the reference editor's
//! viewport toggle.

use std::collections::{HashMap, HashSet};

use glam::Vec3;

use crate::edit_mesh::{EditError, EditMesh, VertexWelder};

/// Mirror plane axis: mirroring on X reflects across the local
/// YZ plane (`x = 0`, the object origin), and so on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    pub fn label(&self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }

    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "X" => Some(Self::X),
            "Y" => Some(Self::Y),
            "Z" => Some(Self::Z),
            _ => None,
        }
    }

    fn component(&self, v: Vec3) -> f32 {
        match self {
            Self::X => v.x,
            Self::Y => v.y,
            Self::Z => v.z,
        }
    }

    fn reflected(&self, v: Vec3) -> Vec3 {
        match self {
            Self::X => Vec3::new(-v.x, v.y, v.z),
            Self::Y => Vec3::new(v.x, -v.y, v.z),
            Self::Z => Vec3::new(v.x, v.y, -v.z),
        }
    }

    fn clamped_to_positive(&self, v: Vec3) -> Vec3 {
        match self {
            Self::X => Vec3::new(v.x.max(0.0), v.y, v.z),
            Self::Y => Vec3::new(v.x, v.y.max(0.0), v.z),
            Self::Z => Vec3::new(v.x, v.y, v.z.max(0.0)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ModifierKind {
    /// Reflect across the local axis plane through the origin.
    /// `merge` welds coincident vertices (the seam on the plane)
    /// and drops faces lying flat in the mirror plane, so a half
    /// model closed at the plane mirrors into a watertight whole
    /// instead of keeping a doubled internal wall. `clip` clamps
    /// vertices to their own side of the plane so geometry cannot
    /// cross it; this flattens crossing parts against the plane
    /// rather than cutting new intersection vertices (documented
    /// approximation of the reference editor's bisect clip).
    Mirror { axis: Axis, merge: bool, clip: bool },
    /// `count` total copies including the original (the reference editor's
    /// count), each shifted by `offset` local units from the
    /// previous. The offset is absolute, not relative to bounds.
    Array { count: u32, offset: Vec3 },
    /// Catmull-Clark subdivision, 1 or 2 levels. See
    /// [`subdivide`] for the exact scheme.
    Subdivide { levels: u8 },
    /// Give the surface thickness by offsetting a copy along
    /// vertex normals. Positive is outward for a closed mesh,
    /// along the face normal for an open one.
    Solidify { thickness: f32 },
}

impl ModifierKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Mirror { .. } => "Mirror",
            Self::Array { .. } => "Array",
            Self::Subdivide { .. } => "Subdivide",
            Self::Solidify { .. } => "Solidify",
        }
    }

    /// Parameter sanity, shared by evaluation and project load.
    /// Caps are phone-sized on purpose: an array of 10,000 or a
    /// subdivision level of 6 would hang the viewport, so the
    /// format refuses them instead of trying.
    pub fn validate(&self) -> Result<(), EditError> {
        match *self {
            Self::Mirror { .. } => Ok(()),
            Self::Array { count, offset } => {
                if count == 0 || count > 128 {
                    return Err(EditError::InvalidParameter(
                        "array count must be between 1 and 128".to_string(),
                    ));
                }
                if !offset.is_finite() {
                    return Err(EditError::InvalidParameter(
                        "array offset must be finite".to_string(),
                    ));
                }
                Ok(())
            }
            Self::Subdivide { levels } => {
                if levels == 0 || levels > 2 {
                    return Err(EditError::InvalidParameter(
                        "subdivide levels must be 1 or 2".to_string(),
                    ));
                }
                Ok(())
            }
            Self::Solidify { thickness } => {
                if !thickness.is_finite() || thickness == 0.0 || thickness.abs() > 100.0 {
                    return Err(EditError::InvalidParameter(
                        "solidify thickness must be finite, non-zero, and at most 100".to_string(),
                    ));
                }
                Ok(())
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Modifier {
    pub enabled: bool,
    pub kind: ModifierKind,
}

impl Modifier {
    pub fn new(kind: ModifierKind) -> Self {
        Self {
            enabled: true,
            kind,
        }
    }

    pub fn mirror(axis: Axis) -> Self {
        Self::new(ModifierKind::Mirror {
            axis,
            merge: true,
            clip: false,
        })
    }

    pub fn array(count: u32, offset: Vec3) -> Self {
        Self::new(ModifierKind::Array { count, offset })
    }

    pub fn subdivide(levels: u8) -> Self {
        Self::new(ModifierKind::Subdivide { levels })
    }

    pub fn solidify(thickness: f32) -> Self {
        Self::new(ModifierKind::Solidify { thickness })
    }
}

/// Vertex cap for one evaluated mesh. Past this the viewport and
/// export would crawl on the test phone, so evaluation errors
/// honestly instead of producing a mesh nothing can draw.
pub const MAX_EVALUATED_VERTICES: usize = 200_000;

/// Evaluate a modifier stack over `base`. Disabled modifiers are
/// skipped. The base is never modified.
pub fn evaluate(base: &EditMesh, stack: &[Modifier]) -> Result<EditMesh, EditError> {
    base.validate()?;
    let mut mesh = base.clone();
    for modifier in stack {
        if !modifier.enabled {
            continue;
        }
        modifier.kind.validate()?;
        // Refuse BEFORE building: a stack of arrays would otherwise
        // allocate gigabytes only to be rejected afterwards.
        // Mirror and Solidify each build a second shell.
        if matches!(
            modifier.kind,
            ModifierKind::Mirror { .. } | ModifierKind::Solidify { .. }
        ) && (mesh.vertices.len() > MAX_EVALUATED_VERTICES / 2
            || mesh.faces.len() > MAX_EVALUATED_VERTICES / 2)
        {
            return Err(past_cap());
        }
        if let ModifierKind::Array { count, .. } = modifier.kind {
            let fits = |n: usize| {
                n.checked_mul(count as usize)
                    .is_some_and(|total| total <= MAX_EVALUATED_VERTICES)
            };
            if !fits(mesh.vertices.len()) || !fits(mesh.faces.len()) {
                return Err(past_cap());
            }
        }
        mesh = match modifier.kind {
            ModifierKind::Mirror { axis, merge, clip } => mirror(&mesh, axis, merge, clip),
            ModifierKind::Array { count, offset } => array(&mesh, count, offset),
            ModifierKind::Subdivide { levels } => {
                let mut result = mesh;
                for _ in 0..levels {
                    if subdivided_vertices(&result) > MAX_EVALUATED_VERTICES {
                        return Err(past_cap());
                    }
                    result = subdivide(&result);
                }
                result
            }
            ModifierKind::Solidify { thickness } => solidify(&mesh, thickness),
        };
        if mesh.vertices.len() > MAX_EVALUATED_VERTICES {
            return Err(EditError::Unsupported(format!(
                "modifier stack evaluates past {MAX_EVALUATED_VERTICES} vertices"
            )));
        }
        mesh.validate()?;
    }
    Ok(mesh)
}

fn past_cap() -> EditError {
    EditError::Unsupported(format!(
        "modifier stack evaluates past {MAX_EVALUATED_VERTICES} vertices"
    ))
}

/// Exact vertex count after one subdivision level.
fn subdivided_vertices(mesh: &EditMesh) -> usize {
    mesh.vertices.len() + mesh.edges().len() + mesh.faces.len()
}

fn mirror(mesh: &EditMesh, axis: Axis, merge: bool, clip: bool) -> EditMesh {
    let prepare = |v: Vec3| {
        if clip {
            axis.clamped_to_positive(v)
        } else {
            v
        }
    };
    let mut vertices: Vec<Vec3> = mesh.vertices.iter().map(|&v| prepare(v)).collect();
    let offset = vertices.len() as u32;
    vertices.extend(mesh.vertices.iter().map(|&v| axis.reflected(prepare(v))));
    let mut faces: Vec<Vec<u32>> = mesh.faces.clone();
    // Reflected faces wind the other way; reverse to stay outward.
    faces.extend(
        mesh.faces
            .iter()
            .map(|face| face.iter().rev().map(|&v| v + offset).collect()),
    );
    let mut result = EditMesh::new(vertices, faces);
    if !mesh.face_materials.is_empty() {
        // Mirrored copies keep the original face's slot.
        result.face_materials = mesh
            .face_materials
            .iter()
            .chain(mesh.face_materials.iter())
            .copied()
            .collect();
    }
    if !mesh.vertex_colors.is_empty() {
        result.vertex_colors = mesh
            .vertex_colors
            .iter()
            .chain(mesh.vertex_colors.iter())
            .copied()
            .collect();
    }
    if !mesh.uv_corners.is_empty() {
        // Reflected faces reverse corner order; UVs follow.
        result.uv_corners = mesh
            .uv_corners
            .iter()
            .cloned()
            .chain(
                mesh.uv_corners
                    .iter()
                    .map(|corners| corners.iter().rev().copied().collect::<Vec<_>>()),
            )
            .collect();
    }
    if merge {
        weld_coincident(&mut result);
        // Drop faces flat in the mirror plane (both copies): they
        // are the internal wall between the halves. Kept when
        // every face is in the plane, so mirroring a flat plane
        // object does not delete it.
        let vertices = &result.vertices;
        let in_plane = |face: &[u32]| {
            face.iter()
                .all(|&v| axis.component(vertices[v as usize]).abs() < 1e-6)
        };
        if result.faces.iter().any(|face| !in_plane(face)) {
            let mut kept_faces = Vec::new();
            let mut kept_materials = Vec::new();
            let mut kept_uvs = Vec::new();
            let materials: Vec<u16> = (0..result.faces.len())
                .map(|face| result.face_material(face))
                .collect();
            let uvs = std::mem::take(&mut result.uv_corners);
            for (index, face) in result.faces.drain(..).enumerate() {
                if !in_plane(&face) {
                    kept_materials.push(materials[index]);
                    if let Some(corners) = uvs.get(index) {
                        kept_uvs.push(corners.clone());
                    }
                    kept_faces.push(face);
                }
            }
            result.faces = kept_faces;
            if !result.face_materials.is_empty() {
                result.face_materials = kept_materials;
            }
            result.uv_corners = kept_uvs;
        }
    }
    result
}

/// Merge vertices at (nearly) the same position, dropping faces
/// that collapse. Used for the mirror seam.
fn weld_coincident(mesh: &mut EditMesh) {
    let mut welder = VertexWelder::default();
    let remap: Vec<u32> = mesh
        .vertices
        .iter()
        .map(|&vertex| welder.push(vertex))
        .collect();
    let vertices = welder.vertices;
    let mut colors = vec![[1.0; 4]; vertices.len()];
    if !mesh.vertex_colors.is_empty() {
        let mut seen = vec![false; vertices.len()];
        for (old, &new) in remap.iter().enumerate() {
            if !seen[new as usize] {
                seen[new as usize] = true;
                colors[new as usize] = mesh.vertex_color(old);
            }
        }
    }
    let mut faces = Vec::new();
    let mut materials = Vec::new();
    let mut uvs = Vec::new();
    for (index, face) in mesh.faces.iter().enumerate() {
        let mut mapped: Vec<u32> = face.iter().map(|&v| remap[v as usize]).collect();
        mapped.dedup();
        if mapped.len() > 1 && mapped.first() == mapped.last() {
            mapped.pop();
        }
        if mapped.len() >= 3 && mapped.iter().collect::<HashSet<_>>().len() == mapped.len() {
            // UV corners survive only when no corner welded away.
            if mapped.len() == face.len() {
                if let Some(corners) = mesh.uv_corners.get(index) {
                    uvs.push(corners.clone());
                }
            }
            faces.push(mapped);
            materials.push(mesh.face_material(index));
        }
    }
    mesh.vertices = vertices;
    mesh.faces = faces;
    if !mesh.vertex_colors.is_empty() {
        mesh.vertex_colors = colors;
    }
    if uvs.len() == mesh.faces.len() {
        mesh.uv_corners = uvs;
    } else {
        mesh.uv_corners.clear();
    }
    if !mesh.face_materials.is_empty() {
        mesh.face_materials = materials;
    }
}

fn array(mesh: &EditMesh, count: u32, offset: Vec3) -> EditMesh {
    let mut vertices = Vec::with_capacity(mesh.vertices.len() * count as usize);
    let mut faces = Vec::with_capacity(mesh.faces.len() * count as usize);
    for copy in 0..count {
        let base = vertices.len() as u32;
        let shift = offset * copy as f32;
        vertices.extend(mesh.vertices.iter().map(|&v| v + shift));
        faces.extend(
            mesh.faces
                .iter()
                .map(|face| face.iter().map(|&v| v + base).collect()),
        );
    }
    let mut result = EditMesh::new(vertices, faces);
    if !mesh.face_materials.is_empty() {
        result.face_materials = mesh
            .face_materials
            .iter()
            .cycle()
            .take(mesh.face_materials.len() * count as usize)
            .copied()
            .collect();
    }
    if !mesh.vertex_colors.is_empty() {
        result.vertex_colors = mesh
            .vertex_colors
            .iter()
            .cycle()
            .take(mesh.vertex_colors.len() * count as usize)
            .copied()
            .collect();
    }
    if !mesh.uv_corners.is_empty() {
        result.uv_corners = mesh
            .uv_corners
            .iter()
            .cycle()
            .take(mesh.uv_corners.len() * count as usize)
            .cloned()
            .collect();
    }
    result
}

/// One Catmull-Clark level. Face points are centroids, edge
/// points average the edge endpoints with the neighbouring face
/// points, vertex points use the classic
/// `(Q + 2R + (n-3)V) / n` rule (Q: average face point, R:
/// average edge midpoint, n: incident faces). Boundary edges
/// take midpoints and boundary vertices with exactly two boundary
/// edges use `(6V + b1 + b2) / 8`; other boundary vertices stay.
/// Every face becomes one quad per corner, so triangles and
/// n-gons subdivide too (a triangle becomes 3 quads). Like
/// the reference editor's, this smooths and slightly shrinks the shape; it is
/// not a shape-preserving split.
/// Shape-preserving simple subdivision: same quad-per-corner
/// topology as Catmull-Clark, but every new point lies exactly
/// on the original surface (original vertices stay, edge points
/// are midpoints, face points are centroids). A cube stays a
/// cube — bounds, volume, and face planarity are preserved and
/// sharp edges stay sharp — it only gains density. This is
/// what Make Sculptable bakes; the Subdivide modifier keeps
/// the smoothing Catmull-Clark scheme.
pub fn simple_subdivide(mesh: &EditMesh, levels: u8) -> Result<EditMesh, EditError> {
    mesh.validate()?;
    let mut result = mesh.clone();
    for _ in 0..levels {
        if subdivided_vertices(&result) > MAX_EVALUATED_VERTICES {
            return Err(EditError::Unsupported(format!(
                "simple subdivision past {MAX_EVALUATED_VERTICES} vertices"
            )));
        }
        result = subdivide_with(&result, false);
        if result.vertices.len() > MAX_EVALUATED_VERTICES {
            return Err(EditError::Unsupported(format!(
                "simple subdivision past {MAX_EVALUATED_VERTICES} vertices"
            )));
        }
        result.validate()?;
    }
    Ok(result)
}

fn subdivide(mesh: &EditMesh) -> EditMesh {
    subdivide_with(mesh, true)
}

/// `smooth` selects Catmull-Clark point placement; without it
/// points stay on the original surface (simple subdivision).
fn subdivide_with(mesh: &EditMesh, smooth: bool) -> EditMesh {
    let face_points: Vec<Vec3> = (0..mesh.faces.len())
        .map(|face| mesh.face_centroid(face))
        .collect();
    // Edge point per undirected edge, plus the faces around it.
    let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (index, face) in mesh.faces.iter().enumerate() {
        for i in 0..face.len() {
            let a = face[i];
            let b = face[(i + 1) % face.len()];
            edge_faces
                .entry((a.min(b), a.max(b)))
                .or_default()
                .push(index);
        }
    }
    let mut vertices: Vec<Vec3> = Vec::new();
    // Vertex points first, keeping original indices.
    let mut incident_faces: Vec<Vec<usize>> = vec![Vec::new(); mesh.vertices.len()];
    for (index, face) in mesh.faces.iter().enumerate() {
        for &vertex in face {
            incident_faces[vertex as usize].push(index);
        }
    }
    let mut boundary_neighbours: Vec<Vec<u32>> = vec![Vec::new(); mesh.vertices.len()];
    let mut edge_midpoints: Vec<Vec<Vec3>> = vec![Vec::new(); mesh.vertices.len()];
    for (&(a, b), faces) in &edge_faces {
        let midpoint = (mesh.vertices[a as usize] + mesh.vertices[b as usize]) * 0.5;
        edge_midpoints[a as usize].push(midpoint);
        edge_midpoints[b as usize].push(midpoint);
        if faces.len() == 1 {
            boundary_neighbours[a as usize].push(b);
            boundary_neighbours[b as usize].push(a);
        }
    }
    for (index, &vertex) in mesh.vertices.iter().enumerate() {
        let boundary = &boundary_neighbours[index];
        let point = if !smooth {
            vertex
        } else if boundary.len() == 2 {
            (vertex * 6.0
                + mesh.vertices[boundary[0] as usize]
                + mesh.vertices[boundary[1] as usize])
                / 8.0
        } else if !boundary.is_empty() || incident_faces[index].is_empty() {
            vertex
        } else {
            let faces = &incident_faces[index];
            let n = faces.len() as f32;
            let q = faces.iter().map(|&f| face_points[f]).sum::<Vec3>() / n;
            let midpoints = &edge_midpoints[index];
            let r = midpoints.iter().sum::<Vec3>() / midpoints.len() as f32;
            (q + r * 2.0 + vertex * (n - 3.0)) / n
        };
        vertices.push(point);
    }
    // Edge points, then face points.
    let mut edge_point: HashMap<(u32, u32), u32> = HashMap::new();
    for (&(a, b), faces) in &edge_faces {
        let point = if !smooth || faces.len() == 1 {
            (mesh.vertices[a as usize] + mesh.vertices[b as usize]) * 0.5
        } else {
            let mut sum = mesh.vertices[a as usize] + mesh.vertices[b as usize];
            for &face in faces {
                sum += face_points[face];
            }
            sum / (2 + faces.len()) as f32
        };
        edge_point.insert((a, b), vertices.len() as u32);
        vertices.push(point);
    }
    let face_point_base = vertices.len() as u32;
    vertices.extend(&face_points);
    // One quad per original corner: vertex point, next edge
    // point, face point, previous edge point.
    let mut faces = Vec::new();
    let mut materials = Vec::new();
    let mut uv_corners: Vec<Vec<[f32; 2]>> = Vec::new();
    for (index, face) in mesh.faces.iter().enumerate() {
        for i in 0..face.len() {
            let vertex = face[i];
            let next = face[(i + 1) % face.len()];
            let previous = face[(i + face.len() - 1) % face.len()];
            let key = |a: u32, b: u32| (a.min(b), a.max(b));
            faces.push(vec![
                vertex,
                edge_point[&key(vertex, next)],
                face_point_base + index as u32,
                edge_point[&key(previous, vertex)],
            ]);
            // Child quads inherit the parent face's slot.
            materials.push(mesh.face_material(index));
            if !mesh.uv_corners.is_empty() {
                // Corner UV, edge midpoints, face centroid:
                // the same averaging the points get.
                let corners = &mesh.uv_corners[index];
                let at = |i: usize| corners[i % face.len()];
                let mid = |a: [f32; 2], b: [f32; 2]| [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                let center = [
                    corners.iter().map(|c| c[0]).sum::<f32>() / corners.len() as f32,
                    corners.iter().map(|c| c[1]).sum::<f32>() / corners.len() as f32,
                ];
                uv_corners.push(vec![
                    at(i),
                    mid(at(i), at(i + 1)),
                    center,
                    mid(at(i + face.len() - 1), at(i)),
                ]);
            }
        }
    }
    let vertex_count = vertices.len();
    let mut result = EditMesh::new(vertices, faces);
    if !mesh.face_materials.is_empty() {
        result.face_materials = materials;
    }
    result.uv_corners = uv_corners;
    if !mesh.vertex_colors.is_empty() {
        // Originals keep theirs; edge/face points average.
        let mut colors = vec![[1.0; 4]; vertex_count];
        for (index, color) in mesh.vertex_colors.iter().enumerate() {
            colors[index] = *color;
        }
        let avg = |list: &[[f32; 4]]| {
            let mut out = [0.0; 4];
            for color in list {
                for c in 0..4 {
                    out[c] += color[c] / list.len() as f32;
                }
            }
            out
        };
        for &(a, b) in edge_faces.keys() {
            colors[edge_point[&(a, b)] as usize] =
                avg(&[mesh.vertex_color(a as usize), mesh.vertex_color(b as usize)]);
        }
        for (index, face) in mesh.faces.iter().enumerate() {
            let list: Vec<[f32; 4]> = face
                .iter()
                .map(|&v| mesh.vertex_color(v as usize))
                .collect();
            colors[face_point_base as usize + index] = avg(&list);
        }
        result.vertex_colors = colors;
    }
    result
}

fn solidify(mesh: &EditMesh, thickness: f32) -> EditMesh {
    let normals = mesh.vertex_normals();
    let mut vertices = mesh.vertices.clone();
    let offset = vertices.len() as u32;
    vertices.extend(
        mesh.vertices
            .iter()
            .zip(&normals)
            .map(|(&v, &n)| v + n * thickness),
    );
    let mut faces: Vec<Vec<u32>> = Vec::new();
    // Offset shell keeps the winding (it is the new outside for
    // positive thickness); the original shell reverses so it
    // faces inward/down. Boundary edges get side walls, closing
    // an open surface into a solid.
    faces.extend(
        mesh.faces
            .iter()
            .map(|face| face.iter().map(|&v| v + offset).collect()),
    );
    faces.extend(
        mesh.faces
            .iter()
            .map(|face| face.iter().rev().copied().collect()),
    );
    // Rim walls inherit the slot of the face owning the
    // boundary edge.
    let mut materials: Vec<u16> = (0..mesh.faces.len())
        .map(|face| mesh.face_material(face))
        .collect();
    materials.extend(materials.clone());
    for (a, b) in mesh.boundary_edges() {
        faces.push(vec![a, b, b + offset, a + offset]);
        let slot = mesh
            .faces
            .iter()
            .position(|face| {
                (0..face.len()).any(|i| face[i] == a && face[(i + 1) % face.len()] == b)
            })
            .map(|face| mesh.face_material(face))
            .unwrap_or(0);
        materials.push(slot);
    }
    let mut result = EditMesh::new(vertices, faces);
    if !mesh.face_materials.is_empty() {
        result.face_materials = materials;
    }
    if !mesh.vertex_colors.is_empty() {
        result.vertex_colors = mesh
            .vertex_colors
            .iter()
            .chain(mesh.vertex_colors.iter())
            .copied()
            .collect();
    }
    if !mesh.uv_corners.is_empty() {
        // Offset shell keeps corners; reversed shell flips
        // them; rim walls get a thin strip at the edge UVs.
        let mut uvs: Vec<Vec<[f32; 2]>> = mesh.uv_corners.clone();
        uvs.extend(
            mesh.uv_corners
                .iter()
                .map(|corners| corners.iter().rev().copied().collect::<Vec<_>>()),
        );
        for (a, b) in mesh.boundary_edges() {
            let find_uv = |vertex: u32| {
                mesh.faces
                    .iter()
                    .enumerate()
                    .find_map(|(face_index, face)| {
                        face.iter()
                            .position(|&v| v == vertex)
                            .map(|corner| mesh.uv_corners[face_index][corner])
                    })
                    .unwrap_or([0.0, 0.0])
            };
            uvs.push(vec![find_uv(a), find_uv(b), find_uv(b), find_uv(a)]);
        }
        result.uv_corners = uvs;
    }
    result
}

#[cfg(test)]
mod tests {
    #[test]
    fn huge_array_stack_is_refused_without_building_it() {
        let cube = EditMesh::from_primitive(crate::scene::PrimitiveKind::Cube);
        let array = Modifier::array(128, Vec3::new(3.0, 0.0, 0.0));
        // Four arrays would be billions of vertices if built.
        assert!(evaluate(&cube, &[array; 4]).is_err());
    }

    use super::*;
    use crate::scene::PrimitiveKind;

    fn cube() -> EditMesh {
        EditMesh::from_primitive(PrimitiveKind::Cube)
    }

    fn volume(mesh: &EditMesh) -> f32 {
        mesh.triangulate()
            .iter()
            .map(|&[a, b, c]| {
                mesh.vertices[a as usize]
                    .dot(mesh.vertices[b as usize].cross(mesh.vertices[c as usize]))
                    / 6.0
            })
            .sum()
    }

    #[test]
    fn mirror_half_cube_welds_seam() {
        // Half cube against the YZ plane: x in 0..2.
        let mut half = cube();
        half.move_vertices(&(0..8).collect::<Vec<_>>(), Vec3::X)
            .expect("shift");
        let result = evaluate(&half, &[Modifier::mirror(Axis::X)]).expect("mirror");
        assert_eq!(result.vertices.len(), 12, "4 seam vertices welded");
        assert_eq!(result.faces.len(), 10, "plane faces dropped");
        assert!(result.is_closed_manifold());
        assert!(result.degenerate_faces().is_empty());
        let (min, max) = result.bounds().unwrap();
        assert_eq!((min.x, max.x), (-2.0, 2.0));
        assert!((volume(&result) - 16.0).abs() < 1e-5);

        // Without merge the halves stay separate shells.
        let unmerged = evaluate(
            &half,
            &[Modifier::new(ModifierKind::Mirror {
                axis: Axis::X,
                merge: false,
                clip: false,
            })],
        )
        .expect("mirror unmerged");
        assert_eq!(unmerged.vertices.len(), 16);
        assert_eq!(unmerged.faces.len(), 12);
    }

    #[test]
    fn mirror_clip_keeps_geometry_on_its_side() {
        // Centered cube clipped at the plane becomes a box twice
        // as wide as the half that remained.
        let result = evaluate(
            &cube(),
            &[Modifier::new(ModifierKind::Mirror {
                axis: Axis::X,
                merge: true,
                clip: true,
            })],
        )
        .expect("mirror clip");
        assert_eq!(result.vertices.len(), 12);
        assert_eq!(result.faces.len(), 10);
        assert!(result.is_closed_manifold());
        assert!((volume(&result) - 8.0).abs() < 1e-5, "2x2x2 box");
    }

    #[test]
    fn array_multiplies_copies() {
        let result =
            evaluate(&cube(), &[Modifier::array(3, Vec3::new(2.5, 0.0, 0.0))]).expect("array");
        assert_eq!(result.vertices.len(), 24);
        assert_eq!(result.faces.len(), 18);
        assert_eq!(result.bounds().unwrap().1.x, 6.0);
        assert!(result.is_closed_manifold());

        let single = evaluate(&cube(), &[Modifier::array(1, Vec3::X)]).expect("array 1");
        assert_eq!(single, cube());
    }

    #[test]
    fn subdivide_cube_counts() {
        let level1 = evaluate(&cube(), &[Modifier::subdivide(1)]).expect("level 1");
        assert_eq!(
            level1.vertices.len(),
            26,
            "8 vertex + 12 edge + 6 face points"
        );
        assert_eq!(level1.faces.len(), 24);
        assert!(level1.faces.iter().all(|f| f.len() == 4));
        assert!(level1.is_closed_manifold());
        assert!(level1.degenerate_faces().is_empty());
        // Catmull-Clark pulls corners in: volume shrinks.
        assert!(volume(&level1) < 8.0 && volume(&level1) > 3.0);

        let level2 = evaluate(&cube(), &[Modifier::subdivide(2)]).expect("level 2");
        assert_eq!(level2.vertices.len(), 98);
        assert_eq!(level2.faces.len(), 96);
        assert!(level2.is_closed_manifold());
    }

    #[test]
    fn simple_subdivide_cube_keeps_shape() {
        // Make Sculptable density: 4 levels, cube stays a cube.
        let result = simple_subdivide(&cube(), 4).expect("simple subdivide");
        assert_eq!(result.vertices.len(), 1538);
        assert_eq!(result.faces.len(), 1536);
        assert!(result.is_closed_manifold());
        let (min, max) = result.bounds().unwrap();
        assert_eq!(min, Vec3::splat(-1.0), "bounds preserved");
        assert_eq!(max, Vec3::splat(1.0), "bounds preserved");
        // f64 accumulation: 1536 f32 face terms drift past 1e-4.
        let exact_volume: f64 = result
            .triangulate()
            .iter()
            .map(|&[a, b, c]| {
                let (a, b, c) = (
                    result.vertices[a as usize].as_dvec3(),
                    result.vertices[b as usize].as_dvec3(),
                    result.vertices[c as usize].as_dvec3(),
                );
                a.dot(b.cross(c)) / 6.0
            })
            .sum();
        assert!((exact_volume - 8.0).abs() < 1e-6, "volume {exact_volume}");
        // Every vertex on the original cube surface and every
        // face planar (all four corners share one axis plane).
        for vertex in &result.vertices {
            assert!(
                (vertex.abs().max_element() - 1.0).abs() < 1e-6,
                "vertex {vertex} off the cube surface"
            );
        }
        for face in &result.faces {
            let corners: Vec<Vec3> = face.iter().map(|&i| result.vertices[i as usize]).collect();
            let planar = (0..3).any(|axis| {
                corners
                    .iter()
                    .all(|c| (c[axis] - corners[0][axis]).abs() < 1e-6)
            });
            assert!(planar, "face {face:?} not planar");
        }
        // Material slots carry over like Catmull-Clark.
        let mut slotted = cube();
        slotted.face_materials = vec![0, 1, 0, 1, 0, 1];
        let result = simple_subdivide(&slotted, 1).expect("slotted");
        assert_eq!(result.face_materials.len(), result.faces.len());
        assert!(result.face_materials.contains(&1));
    }

    #[test]
    fn subdivide_plane_and_triangle_faces() {
        let plane = EditMesh::from_primitive(PrimitiveKind::Plane);
        let result = evaluate(&plane, &[Modifier::subdivide(1)]).expect("plane subdivide");
        assert_eq!(result.vertices.len(), 9);
        assert_eq!(result.faces.len(), 4);
        assert!(result.degenerate_faces().is_empty());

        // Cone triangles become quads too.
        let cone = EditMesh::from_primitive(PrimitiveKind::Cone);
        let result = evaluate(&cone, &[Modifier::subdivide(1)]).expect("cone subdivide");
        assert!(result.faces.iter().all(|f| f.len() == 4));
        assert!(result.is_closed_manifold());
    }

    #[test]
    fn solidify_plane_and_cube_are_closed() {
        let plane = EditMesh::from_primitive(PrimitiveKind::Plane);
        let result = evaluate(&plane, &[Modifier::solidify(0.5)]).expect("solidify plane");
        assert_eq!(result.vertices.len(), 8);
        assert_eq!(result.faces.len(), 6, "top, bottom, 4 walls");
        assert!(result.is_closed_manifold());
        assert!((volume(&result) - 2.0).abs() < 1e-5, "2x2x0.5 slab");
        assert_eq!(result.bounds().unwrap().1.z, 0.5);

        let result = evaluate(&cube(), &[Modifier::solidify(0.25)]).expect("solidify cube");
        assert_eq!(result.vertices.len(), 16);
        assert_eq!(result.faces.len(), 12, "outer and inner shells");
        assert!(result.is_closed_manifold());
        assert!(result.bounds().unwrap().1.x > 1.0);
    }

    #[test]
    fn stack_order_disabled_and_validation() {
        // Mirror then array: two mirrored boxes, arrayed twice.
        let mut half = cube();
        half.move_vertices(&(0..8).collect::<Vec<_>>(), Vec3::X)
            .expect("shift");
        let stack = [
            Modifier::mirror(Axis::X),
            Modifier::array(2, Vec3::new(0.0, 3.0, 0.0)),
        ];
        let result = evaluate(&half, &stack).expect("stack");
        assert_eq!(result.faces.len(), 20);

        // Disabled modifiers are skipped; base is untouched.
        let mut disabled = Modifier::array(5, Vec3::X);
        disabled.enabled = false;
        assert_eq!(evaluate(&cube(), &[disabled]).expect("disabled"), cube());

        // Invalid parameters error instead of evaluating.
        assert!(evaluate(&cube(), &[Modifier::array(0, Vec3::X)]).is_err());
        assert!(evaluate(&cube(), &[Modifier::array(129, Vec3::X)]).is_err());
        assert!(evaluate(&cube(), &[Modifier::subdivide(0)]).is_err());
        assert!(evaluate(&cube(), &[Modifier::subdivide(3)]).is_err());
        assert!(evaluate(&cube(), &[Modifier::solidify(0.0)]).is_err());
        assert!(evaluate(&cube(), &[Modifier::solidify(f32::NAN)]).is_err());
    }
    #[test]
    fn solidify_then_array_stack() {
        let plane = EditMesh::from_primitive(PrimitiveKind::Plane);
        let stack = [
            Modifier::solidify(0.25),
            Modifier::array(2, Vec3::new(0.0, 0.0, 1.0)),
        ];
        let result = evaluate(&plane, &stack).expect("stack");
        assert_eq!(result.faces.len(), 12);
        assert!(result.is_closed_manifold());
        assert_eq!(result.bounds().unwrap().1.z, 1.25);
    }
    #[test]
    fn modifiers_carry_face_materials() {
        let mut mesh = cube();
        mesh.assign_face_material(&[0, 1], 1).expect("assign");
        for modifier in [
            Modifier::mirror(Axis::X),
            Modifier::array(3, Vec3::new(2.5, 0.0, 0.0)),
            Modifier::subdivide(1),
            Modifier::solidify(0.1),
        ] {
            let result = evaluate(&mesh, &[modifier]).expect("evaluate");
            assert_eq!(
                result.face_materials.len(),
                result.faces.len(),
                "{} keeps slots aligned",
                modifier.kind.label()
            );
            assert!(
                result.face_materials.contains(&1),
                "{} keeps slot 1 faces",
                modifier.kind.label()
            );
            result.validate().expect("valid");
        }
    }
}
