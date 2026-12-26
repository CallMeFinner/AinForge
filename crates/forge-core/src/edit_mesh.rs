//! Editable mesh kernel for Phase 2 edit mode.
//!
//! An [`EditMesh`] is index-based: a vertex list plus n-gon faces
//! (each face is a loop of vertex indices, counter-clockwise seen
//! from outside). Triangles are made only when rendering or
//! exporting, by fan triangulation. There is no half-edge/BMesh
//! structure: operators rebuild the face list, which keeps undo
//! snapshots and the `.aforge` format simple. Scenes here are
//! phone-sized, so the O(faces) scans in operators are fine.
//!
//! Every operator works on a clone and only commits on success,
//! so a rejected edit (bad selection, width too large, non-quad
//! loop) leaves the mesh exactly as it was. Selections are plain
//! index slices: vertex/face indices, or undirected vertex pairs
//! for edges. Duplicate entries in a selection are ignored.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use glam::Vec3;

use crate::mesh::{box_uv, MeshData};
use crate::scene::PrimitiveKind;

/// Why an edit was rejected. The mesh is unchanged on error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EditError {
    EmptySelection,
    InvalidIndex(u32),
    InvalidParameter(String),
    Unsupported(String),
}

impl fmt::Display for EditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySelection => write!(f, "nothing is selected"),
            Self::InvalidIndex(index) => write!(f, "index {index} is out of range"),
            Self::InvalidParameter(message) => write!(f, "{message}"),
            Self::Unsupported(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for EditError {}

fn invalid(message: &str) -> EditError {
    EditError::InvalidParameter(message.to_string())
}

fn unsupported(message: &str) -> EditError {
    EditError::Unsupported(message.to_string())
}

/// How [`EditMesh::merge_vertices`] picks the merge target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MergeMode {
    /// All selected vertices collapse to their centroid.
    Center,
    /// Selected vertices within this distance of each other
    /// collapse to their cluster centroid. Unselected vertices
    /// never move.
    Distance(f32),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct EditMesh {
    pub vertices: Vec<Vec3>,
    pub faces: Vec<Vec<u32>>,
    /// Material slot index per face, parallel to `faces`.
    /// Empty means every face is slot 0 — the common case stays
    /// allocation-free and a pristine primitive compares equal
    /// to an untouched edit conversion. Operators carry the
    /// slot of the face they split or extend; new faces from
    /// fill/bevel inherit a neighbouring face's slot.
    pub face_materials: Vec<u16>,
    /// Linear RGBA vertex colors, parallel to `vertices`.
    /// Empty means unpainted (white). Operators that change
    /// topology resize this with white for new vertices (see
    /// `commit`), so painting never blocks an edit.
    pub vertex_colors: Vec<[f32; 4]>,
    /// Per-face-corner UVs, parallel to `faces`
    /// (`uv_corners[face][corner]`). Empty means box-projected
    /// UVs. A topology edit that does not carry corners clears
    /// this instead of leaving stale UVs on new faces.
    pub uv_corners: Vec<Vec<[f32; 2]>>,
}

impl EditMesh {
    pub fn new(vertices: Vec<Vec3>, faces: Vec<Vec<u32>>) -> Self {
        Self {
            vertices,
            faces,
            face_materials: Vec::new(),
            vertex_colors: Vec::new(),
            uv_corners: Vec::new(),
        }
    }

    /// Material slot of one face (0 when not recorded).
    pub fn face_material(&self, face: usize) -> u16 {
        self.face_materials.get(face).copied().unwrap_or(0)
    }

    /// Materialize the parallel slot list so individual faces
    /// can be assigned. No-op when already materialized.
    pub fn ensure_face_materials(&mut self) {
        if self.face_materials.is_empty() && !self.faces.is_empty() {
            self.face_materials = vec![0; self.faces.len()];
        }
    }

    /// Collapse an all-slot-0 list back to empty, keeping the
    /// pristine-comparison and save-size properties above.
    pub fn normalize_face_materials(&mut self) {
        if self.face_materials.iter().all(|&slot| slot == 0) {
            self.face_materials.clear();
        }
    }

    /// Color of one vertex, white when unpainted.
    pub fn vertex_color(&self, vertex: usize) -> [f32; 4] {
        self.vertex_colors.get(vertex).copied().unwrap_or([1.0; 4])
    }

    /// UV of one face corner, `None` when this mesh uses
    /// box-projected UVs (no authored map).
    pub fn uv_corner(&self, face: usize, corner: usize) -> Option<[f32; 2]> {
        self.uv_corners
            .get(face)
            .and_then(|corners| corners.get(corner))
            .copied()
    }

    /// Keep colors/UVs parallel after a topology change:
    /// colors resize (new vertices white), a UV map whose
    /// shape no longer matches the faces is dropped.
    pub fn normalize_attributes(&mut self) {
        if !self.vertex_colors.is_empty() {
            self.vertex_colors.resize(self.vertices.len(), [1.0; 4]);
            if self.vertex_colors.iter().all(|c| *c == [1.0; 4]) {
                self.vertex_colors.clear();
            }
        }
        let uv_matches = self.uv_corners.len() == self.faces.len()
            && self
                .uv_corners
                .iter()
                .zip(&self.faces)
                .all(|(corners, face)| corners.len() == face.len());
        if !uv_matches {
            self.uv_corners.clear();
        }
    }

    /// Assign a material slot to the selected faces (Mat panel
    /// "Assign"). The caller records history.
    pub fn assign_face_material(&mut self, selection: &[u32], slot: u16) -> Result<(), EditError> {
        let selected = self.check_faces(selection)?;
        self.ensure_face_materials();
        for face in selected {
            self.face_materials[face] = slot;
        }
        self.normalize_face_materials();
        Ok(())
    }

    /// Record a pushed face's slot, but only when the parallel
    /// list is materialized (empty stays empty = all slot 0).
    fn push_face_material(&mut self, slot: u16) {
        if !self.face_materials.is_empty() {
            self.face_materials.push(slot);
        }
    }

    /// Keep the faces `keep(index, face)` accepts, carrying
    /// their material slots along.
    fn retain_faces(&mut self, keep: impl Fn(usize, &[u32]) -> bool) {
        if self.face_materials.is_empty() && self.uv_corners.is_empty() {
            let mut index = 0;
            self.faces.retain(|face| {
                let kept = keep(index, face);
                index += 1;
                kept
            });
        } else {
            let mut kept_faces = Vec::with_capacity(self.faces.len());
            let mut kept_materials = Vec::with_capacity(self.faces.len());
            let mut kept_uvs = Vec::with_capacity(self.faces.len());
            let materials: Vec<u16> = (0..self.faces.len())
                .map(|face| self.face_material(face))
                .collect();
            let uvs = std::mem::take(&mut self.uv_corners);
            for (index, face) in self.faces.drain(..).enumerate() {
                if keep(index, &face) {
                    kept_materials.push(materials[index]);
                    if let Some(corners) = uvs.get(index) {
                        kept_uvs.push(corners.clone());
                    }
                    kept_faces.push(face);
                }
            }
            self.faces = kept_faces;
            if !self.face_materials.is_empty() {
                self.face_materials = kept_materials;
            }
            self.uv_corners = kept_uvs;
        }
    }

    /// Editable version of a primitive, with shared vertices so
    /// topology is connected (the render mesh duplicates vertices
    /// per face for flat normals; an edit mesh must not). Segment
    /// counts and sizes match [`crate::mesh::primitive_mesh`], but
    /// quads stay quads where the tessellation has them: cube
    /// 8v/6 quads, cylinder quad sides with n-gon caps, sphere
    /// quad bands with triangle fans at the poles, torus quads,
    /// cone triangles with an n-gon base, plane one quad.
    pub fn from_primitive(kind: PrimitiveKind) -> Self {
        match kind {
            PrimitiveKind::Cube => Self::cube(),
            PrimitiveKind::Plane => Self::new(
                vec![
                    Vec3::new(-1.0, -1.0, 0.0),
                    Vec3::new(1.0, -1.0, 0.0),
                    Vec3::new(1.0, 1.0, 0.0),
                    Vec3::new(-1.0, 1.0, 0.0),
                ],
                vec![vec![0, 1, 2, 3]],
            ),
            PrimitiveKind::Cylinder => Self::cylinder(),
            PrimitiveKind::Cone => Self::cone(),
            PrimitiveKind::Sphere => Self::sphere(),
            PrimitiveKind::Torus => Self::torus(),
        }
    }

    fn cube() -> Self {
        // Corners indexed by (x, y, z) sign bits; face loops are
        // counter-clockwise seen from outside.
        let vertices: Vec<Vec3> = (0..8)
            .map(|i| {
                Vec3::new(
                    if i & 1 == 0 { -1.0 } else { 1.0 },
                    if i & 2 == 0 { -1.0 } else { 1.0 },
                    if i & 4 == 0 { -1.0 } else { 1.0 },
                )
            })
            .collect();
        let faces = vec![
            vec![4, 5, 7, 6], // +Z
            vec![1, 0, 2, 3], // -Z
            vec![1, 3, 7, 5], // +X
            vec![2, 0, 4, 6], // -X
            vec![3, 2, 6, 7], // +Y
            vec![0, 1, 5, 4], // -Y
        ];
        Self::new(vertices, faces)
    }

    fn ring(radius: f32, z: f32, segments: usize) -> Vec<Vec3> {
        (0..segments)
            .map(|step| {
                let theta = std::f32::consts::TAU * step as f32 / segments as f32;
                let (sin, cos) = theta.sin_cos();
                Vec3::new(radius * cos, radius * sin, z)
            })
            .collect()
    }

    fn cylinder() -> Self {
        const SEGMENTS: usize = 24;
        let mut vertices = Self::ring(1.0, -1.0, SEGMENTS);
        vertices.extend(Self::ring(1.0, 1.0, SEGMENTS));
        let mut faces = Vec::new();
        for step in 0..SEGMENTS {
            let next = (step + 1) % SEGMENTS;
            faces.push(vec![
                step as u32,
                next as u32,
                (SEGMENTS + next) as u32,
                (SEGMENTS + step) as u32,
            ]);
        }
        // Top cap counter-clockwise from above, bottom reversed.
        faces.push((0..SEGMENTS).map(|s| (SEGMENTS + s) as u32).collect());
        faces.push((0..SEGMENTS).rev().map(|s| s as u32).collect());
        Self::new(vertices, faces)
    }

    fn cone() -> Self {
        const SEGMENTS: usize = 24;
        let mut vertices = Self::ring(1.0, -1.0, SEGMENTS);
        let apex = vertices.len() as u32;
        vertices.push(Vec3::Z);
        let mut faces = Vec::new();
        for step in 0..SEGMENTS {
            let next = (step + 1) % SEGMENTS;
            faces.push(vec![step as u32, next as u32, apex]);
        }
        faces.push((0..SEGMENTS).rev().map(|s| s as u32).collect());
        Self::new(vertices, faces)
    }

    fn sphere() -> Self {
        const AROUND: usize = 24;
        const RINGS: usize = 16;
        let mut vertices = vec![Vec3::Z];
        let mut ring_starts = Vec::new();
        for ring in 1..RINGS {
            let phi = std::f32::consts::PI * ring as f32 / RINGS as f32;
            let (sin_phi, cos_phi) = phi.sin_cos();
            ring_starts.push(vertices.len() as u32);
            for step in 0..AROUND {
                let theta = std::f32::consts::TAU * step as f32 / AROUND as f32;
                let (sin_theta, cos_theta) = theta.sin_cos();
                vertices.push(Vec3::new(sin_phi * cos_theta, sin_phi * sin_theta, cos_phi));
            }
        }
        let bottom = vertices.len() as u32;
        vertices.push(Vec3::NEG_Z);
        let at = |ring: usize, step: usize| ring_starts[ring] + (step % AROUND) as u32;
        let mut faces = Vec::new();
        for step in 0..AROUND {
            faces.push(vec![0, at(0, step), at(0, step + 1)]);
        }
        for ring in 0..ring_starts.len() - 1 {
            for step in 0..AROUND {
                faces.push(vec![
                    at(ring, step),
                    at(ring + 1, step),
                    at(ring + 1, step + 1),
                    at(ring, step + 1),
                ]);
            }
        }
        let last = ring_starts.len() - 1;
        for step in 0..AROUND {
            faces.push(vec![bottom, at(last, step + 1), at(last, step)]);
        }
        Self::new(vertices, faces)
    }

    fn torus() -> Self {
        const MAJOR_SEGMENTS: usize = 32;
        const MINOR_SEGMENTS: usize = 16;
        let mut vertices = Vec::new();
        for major_step in 0..MAJOR_SEGMENTS {
            let u = std::f32::consts::TAU * major_step as f32 / MAJOR_SEGMENTS as f32;
            let (sin_u, cos_u) = u.sin_cos();
            for minor_step in 0..MINOR_SEGMENTS {
                let v = std::f32::consts::TAU * minor_step as f32 / MINOR_SEGMENTS as f32;
                let (sin_v, cos_v) = v.sin_cos();
                let normal = Vec3::new(cos_v * cos_u, cos_v * sin_u, sin_v);
                let center = Vec3::new(0.75 * cos_u, 0.75 * sin_u, 0.0);
                vertices.push(center + normal * 0.25);
            }
        }
        let at = |major: usize, minor: usize| {
            ((major % MAJOR_SEGMENTS) * MINOR_SEGMENTS + (minor % MINOR_SEGMENTS)) as u32
        };
        let mut faces = Vec::new();
        for major_step in 0..MAJOR_SEGMENTS {
            for minor_step in 0..MINOR_SEGMENTS {
                faces.push(vec![
                    at(major_step, minor_step),
                    at(major_step + 1, minor_step),
                    at(major_step + 1, minor_step + 1),
                    at(major_step, minor_step + 1),
                ]);
            }
        }
        Self::new(vertices, faces)
    }

    /// Structural sanity: finite vertices, faces of at least 3
    /// distinct in-range indices. Zero-area faces are reported by
    /// [`Self::degenerate_faces`], not rejected here, because a
    /// user can legitimately pass through a flat state mid-edit.
    pub fn validate(&self) -> Result<(), EditError> {
        for vertex in &self.vertices {
            if !vertex.is_finite() {
                return Err(invalid("mesh has a non-finite vertex"));
            }
        }
        if !self.face_materials.is_empty() && self.face_materials.len() != self.faces.len() {
            return Err(invalid("mesh face material count does not match faces"));
        }
        if !self.vertex_colors.is_empty() && self.vertex_colors.len() != self.vertices.len() {
            return Err(invalid("mesh vertex color count does not match vertices"));
        }
        if self
            .vertex_colors
            .iter()
            .flatten()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err(invalid("mesh vertex colors must be within 0..=1"));
        }
        if !self.uv_corners.is_empty() {
            if self.uv_corners.len() != self.faces.len()
                || self
                    .uv_corners
                    .iter()
                    .zip(&self.faces)
                    .any(|(corners, face)| corners.len() != face.len())
            {
                return Err(invalid("mesh uv corners do not match faces"));
            }
            if self
                .uv_corners
                .iter()
                .flatten()
                .flatten()
                .any(|v| !v.is_finite())
            {
                return Err(invalid("mesh uv corners must be finite"));
            }
        }
        for face in &self.faces {
            if face.len() < 3 {
                return Err(invalid("mesh has a face with fewer than 3 vertices"));
            }
            let mut seen = HashSet::new();
            for &index in face {
                if index as usize >= self.vertices.len() {
                    return Err(EditError::InvalidIndex(index));
                }
                if !seen.insert(index) {
                    return Err(invalid("mesh has a face repeating a vertex"));
                }
            }
        }
        Ok(())
    }

    /// Unique undirected edges `(min, max)`, sorted.
    pub fn edges(&self) -> Vec<(u32, u32)> {
        let mut set = BTreeSet::new();
        for face in &self.faces {
            for i in 0..face.len() {
                let a = face[i];
                let b = face[(i + 1) % face.len()];
                set.insert((a.min(b), a.max(b)));
            }
        }
        set.into_iter().collect()
    }

    /// Directed edges with no matching reverse edge: the rim of
    /// an open mesh (a plane has 4, a closed cube has none).
    pub fn boundary_edges(&self) -> Vec<(u32, u32)> {
        let directed: HashSet<(u32, u32)> = self
            .faces
            .iter()
            .flat_map(|face| (0..face.len()).map(move |i| (face[i], face[(i + 1) % face.len()])))
            .collect();
        let mut out: Vec<(u32, u32)> = directed
            .iter()
            .filter(|&&(a, b)| !directed.contains(&(b, a)))
            .copied()
            .collect();
        out.sort_unstable();
        out
    }

    /// True when every edge is shared by exactly two faces with
    /// opposite winding and no face is degenerate: a watertight,
    /// consistently oriented surface.
    pub fn is_closed_manifold(&self) -> bool {
        if self.faces.is_empty() || !self.degenerate_faces().is_empty() {
            return false;
        }
        let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
        for face in &self.faces {
            for i in 0..face.len() {
                *directed
                    .entry((face[i], face[(i + 1) % face.len()]))
                    .or_default() += 1;
            }
        }
        directed
            .iter()
            .all(|(&(a, b), &count)| count == 1 && directed.get(&(b, a)) == Some(&1))
    }

    /// Indices of faces with (near) zero area.
    pub fn degenerate_faces(&self) -> Vec<usize> {
        (0..self.faces.len())
            .filter(|&i| self.face_area(i) < 1e-10)
            .collect()
    }

    /// Newell normal (not normalized; length is twice the area).
    /// Robust for n-gons where a single triangle cross product
    /// would depend on which corner is picked.
    fn newell(&self, face: &[u32]) -> Vec3 {
        let mut normal = Vec3::ZERO;
        for i in 0..face.len() {
            let p = self.vertices[face[i] as usize];
            let q = self.vertices[face[(i + 1) % face.len()] as usize];
            normal.x += (p.y - q.y) * (p.z + q.z);
            normal.y += (p.z - q.z) * (p.x + q.x);
            normal.z += (p.x - q.x) * (p.y + q.y);
        }
        normal
    }

    pub fn face_normal(&self, face: usize) -> Vec3 {
        self.newell(&self.faces[face]).normalize_or_zero()
    }

    pub fn face_area(&self, face: usize) -> f32 {
        self.newell(&self.faces[face]).length() * 0.5
    }

    /// Bounded self-intersection check: do any `focus` faces
    /// pass through non-adjacent faces? Used to warn after
    /// extrude/rotate/move (never to block). Skipped (false)
    /// above 5000 faces so a big mesh cannot stall the drag
    /// release; AABB rejection keeps the common case cheap.
    /// Faces sharing a vertex are adjacent and never counted:
    /// they meet at edges legitimately.
    pub fn faces_intersect(&self, focus: &[u32]) -> bool {
        if self.faces.len() > 5000 || focus.is_empty() {
            return false;
        }
        let tris: Vec<Vec<(u32, u32, u32)>> = self
            .faces
            .iter()
            .map(|face| {
                (1..face.len().saturating_sub(1))
                    .map(|i| (face[0], face[i], face[i + 1]))
                    .collect()
            })
            .collect();
        let bounds: Vec<(Vec3, Vec3)> = self
            .faces
            .iter()
            .map(|face| {
                let mut lo = Vec3::splat(f32::MAX);
                let mut hi = Vec3::splat(f32::MIN);
                for &v in face {
                    lo = lo.min(self.vertices[v as usize]);
                    hi = hi.max(self.vertices[v as usize]);
                }
                (lo, hi)
            })
            .collect();
        for &f in focus {
            let f = f as usize;
            if f >= self.faces.len() {
                continue;
            }
            for (g, face) in self.faces.iter().enumerate() {
                if g == f || face.iter().any(|v| self.faces[f].contains(v)) {
                    continue;
                }
                let (alo, ahi) = bounds[f];
                let (blo, bhi) = bounds[g];
                if alo.x > bhi.x
                    || blo.x > ahi.x
                    || alo.y > bhi.y
                    || blo.y > ahi.y
                    || alo.z > bhi.z
                    || blo.z > ahi.z
                {
                    continue;
                }
                for &ta in &tris[f] {
                    for &tb in &tris[g] {
                        if triangles_intersect(self, ta, tb) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    pub fn face_centroid(&self, face: usize) -> Vec3 {
        let face = &self.faces[face];
        face.iter()
            .map(|&i| self.vertices[i as usize])
            .sum::<Vec3>()
            / face.len() as f32
    }

    /// Area-weighted smooth vertex normals. A vertex in no face
    /// (or only degenerate faces) gets zero.
    pub fn vertex_normals(&self) -> Vec<Vec3> {
        let mut normals = vec![Vec3::ZERO; self.vertices.len()];
        for face in &self.faces {
            let normal = self.newell(face);
            for &index in face {
                normals[index as usize] += normal;
            }
        }
        normals.iter().map(|n| n.normalize_or_zero()).collect()
    }

    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let mut iter = self.vertices.iter();
        let first = *iter.next()?;
        let (mut min, mut max) = (first, first);
        for vertex in iter {
            min = min.min(*vertex);
            max = max.max(*vertex);
        }
        Some((min, max))
    }

    /// `(center, half_extents)` of the local bounds.
    pub fn center_half_extents(&self) -> Option<(Vec3, Vec3)> {
        let (min, max) = self.bounds()?;
        Some(((min + max) * 0.5, (max - min) * 0.5))
    }

    /// Fan triangulation: face `[0,1,2,3,4]` becomes triangles
    /// `(0,1,2) (0,2,3) (0,3,4)`. Correct for convex faces; a
    /// concave n-gon can fan outside itself (documented limit,
    /// same as the render path will have until ear clipping).
    pub fn triangulate(&self) -> Vec<[u32; 3]> {
        let mut out = Vec::new();
        for face in &self.faces {
            for i in 1..face.len() - 1 {
                out.push([face[0], face[i], face[i + 1]]);
            }
        }
        out
    }

    /// Flat-shaded render/export geometry: vertices duplicated
    /// per face so each face keeps its own normal. An edited
    /// sphere therefore shades faceted until smooth-by-angle
    /// shading lands in a later phase.
    pub fn to_mesh_data(&self) -> MeshData {
        let mut mesh = MeshData::default();
        for (index, face) in self.faces.iter().enumerate() {
            let normal = self.face_normal(index);
            let base = mesh.positions.len() as u32;
            for (corner, &vertex) in face.iter().enumerate() {
                let position = self.vertices[vertex as usize];
                mesh.positions.push(position);
                mesh.normals.push(normal);
                // Authored UV map when present, else per-face
                // box projection (face normal picks the plane).
                mesh.uvs.push(
                    self.uv_corner(index, corner)
                        .unwrap_or_else(|| box_uv(position, normal)),
                );
                if !self.vertex_colors.is_empty() {
                    mesh.colors.push(self.vertex_color(vertex as usize));
                }
            }
            for i in 1..face.len() as u32 - 1 {
                mesh.indices
                    .extend_from_slice(&[base, base + i, base + i + 1]);
                mesh.triangle_materials.push(self.face_material(index));
            }
        }
        mesh
    }

    /// Render geometry with smooth-by-angle normals: each
    /// face corner averages the normals of incident faces
    /// within `angle_degrees` of its own face. Coplanar and
    /// gently curved regions shade smooth (no triangulation
    /// diagonal seam across a quad, clay-like sculpt surface),
    /// while sharp edges (cube corners at 90°) stay crisp.
    /// Corner order matches [`Self::to_mesh_data`], so
    /// per-corner data (weight colors) lines up either way.
    /// Export keeps the flat version; this is viewport/render.
    pub fn to_mesh_data_smooth_by_angle(&self, angle_degrees: f32) -> MeshData {
        let face_normals: Vec<Vec3> = (0..self.faces.len()).map(|f| self.face_normal(f)).collect();
        // Incident faces are grouped by position, not vertex
        // index: imported meshes split vertices at UV seams,
        // and index-grouped normals shade those seams as dark
        // cracks. The angle limit still keeps sharp creases.
        let mut order: Vec<u32> = (0..self.vertices.len() as u32).collect();
        let key = |vertex: u32| {
            let p = self.vertices[vertex as usize];
            [
                (p.x + 0.0).to_bits(),
                (p.y + 0.0).to_bits(),
                (p.z + 0.0).to_bits(),
            ]
        };
        order.sort_unstable_by_key(|&vertex| key(vertex));
        let mut group_of = vec![0u32; self.vertices.len()];
        let mut groups = 0u32;
        for (i, &vertex) in order.iter().enumerate() {
            if i > 0 && key(vertex) != key(order[i - 1]) {
                groups += 1;
            }
            group_of[vertex as usize] = groups;
        }
        let mut incident: Vec<Vec<usize>> = vec![Vec::new(); groups as usize + 1];
        for (index, face) in self.faces.iter().enumerate() {
            for &vertex in face {
                incident[group_of[vertex as usize] as usize].push(index);
            }
        }
        let cos_limit = angle_degrees.to_radians().cos();
        let mut mesh = MeshData::default();
        for (index, face) in self.faces.iter().enumerate() {
            let face_normal = face_normals[index];
            let base = mesh.positions.len() as u32;
            for (corner, &vertex) in face.iter().enumerate() {
                let position = self.vertices[vertex as usize];
                let mut normal = Vec3::ZERO;
                for &other in &incident[group_of[vertex as usize] as usize] {
                    // A degenerate face has no normal of its own;
                    // borrow its neighbours' instead of emitting
                    // a zero normal (black in the shader).
                    if face_normal == Vec3::ZERO
                        || face_normals[other].dot(face_normal) >= cos_limit
                    {
                        normal += face_normals[other];
                    }
                }
                let normal = if normal.length_squared() > 1e-12 {
                    normal.normalize()
                } else if face_normal != Vec3::ZERO {
                    face_normal
                } else {
                    Vec3::Z
                };
                mesh.positions.push(position);
                mesh.normals.push(normal);
                mesh.uvs.push(
                    self.uv_corner(index, corner)
                        .unwrap_or_else(|| box_uv(position, face_normal)),
                );
                if !self.vertex_colors.is_empty() {
                    mesh.colors.push(self.vertex_color(vertex as usize));
                }
            }
            for i in 1..face.len() as u32 - 1 {
                mesh.indices
                    .extend_from_slice(&[base, base + i, base + i + 1]);
                mesh.triangle_materials.push(self.face_material(index));
            }
        }
        mesh
    }

    fn check_vertices(&self, selection: &[u32]) -> Result<BTreeSet<u32>, EditError> {
        if selection.is_empty() {
            return Err(EditError::EmptySelection);
        }
        let mut set = BTreeSet::new();
        for &index in selection {
            if index as usize >= self.vertices.len() {
                return Err(EditError::InvalidIndex(index));
            }
            set.insert(index);
        }
        Ok(set)
    }

    fn check_faces(&self, selection: &[u32]) -> Result<BTreeSet<usize>, EditError> {
        if selection.is_empty() {
            return Err(EditError::EmptySelection);
        }
        let mut set = BTreeSet::new();
        for &index in selection {
            if index as usize >= self.faces.len() {
                return Err(EditError::InvalidIndex(index));
            }
            set.insert(index as usize);
        }
        Ok(set)
    }

    fn check_edges(&self, selection: &[(u32, u32)]) -> Result<BTreeSet<(u32, u32)>, EditError> {
        if selection.is_empty() {
            return Err(EditError::EmptySelection);
        }
        let existing: HashSet<(u32, u32)> = self.edges().into_iter().collect();
        let mut set = BTreeSet::new();
        for &(a, b) in selection {
            if a as usize >= self.vertices.len() {
                return Err(EditError::InvalidIndex(a));
            }
            if b as usize >= self.vertices.len() {
                return Err(EditError::InvalidIndex(b));
            }
            let edge = (a.min(b), a.max(b));
            if !existing.contains(&edge) {
                return Err(unsupported(&format!("edge {a}-{b} is not in the mesh")));
            }
            set.insert(edge);
        }
        Ok(set)
    }

    /// Run `op` on a clone; commit only if it succeeds and the
    /// result is structurally valid.
    fn commit<T>(
        &mut self,
        op: impl FnOnce(&mut Self) -> Result<T, EditError>,
    ) -> Result<T, EditError> {
        let mut work = self.clone();
        let result = op(&mut work)?;
        work.normalize_face_materials();
        work.normalize_attributes();
        work.validate()?;
        *self = work;
        Ok(result)
    }

    /// Drop faces that repeat a vertex or fell below 3 corners,
    /// then remove vertices no face uses, renumbering the rest in
    /// their original order.
    fn compact(&mut self) {
        let keep = |face: &[u32]| {
            face.len() >= 3 && face.iter().collect::<HashSet<_>>().len() == face.len()
        };
        if self.face_materials.is_empty() && self.uv_corners.is_empty() {
            self.faces.retain(|face| keep(face));
        } else {
            let mut kept_faces = Vec::with_capacity(self.faces.len());
            let mut kept_materials = Vec::with_capacity(self.faces.len());
            let mut kept_uvs = Vec::with_capacity(self.faces.len());
            let materials: Vec<u16> = (0..self.faces.len())
                .map(|face| self.face_material(face))
                .collect();
            let uvs = std::mem::take(&mut self.uv_corners);
            for (index, face) in self.faces.drain(..).enumerate() {
                if keep(&face) {
                    kept_materials.push(materials[index]);
                    if let Some(corners) = uvs.get(index) {
                        kept_uvs.push(corners.clone());
                    }
                    kept_faces.push(face);
                }
            }
            self.faces = kept_faces;
            if !self.face_materials.is_empty() {
                self.face_materials = kept_materials;
            }
            self.uv_corners = kept_uvs;
        }
        // Preserve original vertex order for the survivors so
        // indices stay as stable as compaction allows.
        let mut order: Vec<u32> = self
            .faces
            .iter()
            .flat_map(|face| face.iter().copied())
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        order.sort_unstable();
        let mut ordered_remap: HashMap<u32, u32> = HashMap::new();
        let mut ordered_vertices = Vec::new();
        let mut ordered_colors = Vec::new();
        for old in order {
            ordered_remap.insert(old, ordered_vertices.len() as u32);
            ordered_vertices.push(self.vertices[old as usize]);
            if !self.vertex_colors.is_empty() {
                ordered_colors.push(self.vertex_color(old as usize));
            }
        }
        self.vertex_colors = ordered_colors;
        for face in &mut self.faces {
            for index in face.iter_mut() {
                *index = ordered_remap[index];
            }
        }
        self.vertices = ordered_vertices;
    }
}

/// Welds points that land on (nearly) the same spot into one
/// vertex. Distance-based with a grid lookup: quantizing to a
/// fixed grid misses coincident points that fall either side of
/// a cell boundary, which bevel corner points computed in
/// different face planes regularly do.
#[derive(Default)]
pub(crate) struct VertexWelder {
    pub vertices: Vec<Vec3>,
    buckets: HashMap<(i64, i64, i64), Vec<u32>>,
}

impl VertexWelder {
    const EPS: f32 = 1e-5;
    const CELL: f32 = 1e-4;

    pub fn push(&mut self, position: Vec3) -> u32 {
        let cell = (
            (position.x / Self::CELL).floor() as i64,
            (position.y / Self::CELL).floor() as i64,
            (position.z / Self::CELL).floor() as i64,
        );
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(indices) =
                        self.buckets.get(&(cell.0 + dx, cell.1 + dy, cell.2 + dz))
                    {
                        for &index in indices {
                            if (self.vertices[index as usize] - position).length() < Self::EPS {
                                return index;
                            }
                        }
                    }
                }
            }
        }
        let index = self.vertices.len() as u32;
        self.vertices.push(position);
        self.buckets.entry(cell).or_default().push(index);
        index
    }
}

/// 2D frame of a face plane, for inset/bevel offset math.
/// `u`/`v` span the plane, `origin` is the face centroid.
struct FaceFrame {
    origin: Vec3,
    u: Vec3,
    v: Vec3,
}

impl FaceFrame {
    fn of(mesh: &EditMesh, face: usize) -> Result<Self, EditError> {
        let normal = mesh.face_normal(face);
        if normal == Vec3::ZERO {
            return Err(unsupported("face has no area to offset within"));
        }
        // Any vector not parallel to the normal seeds `u`.
        let seed = if normal.x.abs() < 0.9 {
            Vec3::X
        } else {
            Vec3::Y
        };
        let u = (seed - normal * seed.dot(normal)).normalize();
        let v = normal.cross(u);
        Ok(Self {
            origin: mesh.face_centroid(face),
            u,
            v,
        })
    }

    fn project(&self, point: Vec3) -> [f32; 2] {
        let d = point - self.origin;
        [d.dot(self.u), d.dot(self.v)]
    }

    fn unproject(&self, point: [f32; 2]) -> Vec3 {
        self.origin + self.u * point[0] + self.v * point[1]
    }
}

/// Intersect the offset lines of a polygon's edges to get the
/// offset polygon corners. `offsets[i]` moves edge `i` (corner
/// `i` to `i+1`) inward by that amount; 0 leaves it in place.
/// Works for convex polygons; a self-intersecting result (offset
/// too large) is an error, judged by signed area flipping or an
/// edge collapsing.
fn offset_polygon(points: &[[f32; 2]], offsets: &[f32]) -> Result<Vec<[f32; 2]>, EditError> {
    let n = points.len();
    // Offset line per edge: dot(x, inward) = c.
    let mut lines = Vec::with_capacity(n);
    for i in 0..n {
        let p = points[i];
        let q = points[(i + 1) % n];
        let edge = [q[0] - p[0], q[1] - p[1]];
        let length = (edge[0] * edge[0] + edge[1] * edge[1]).sqrt();
        if length < 1e-9 {
            return Err(unsupported("face has a zero-length edge"));
        }
        // Left of the directed edge is the polygon interior for
        // counter-clockwise winding in the face frame.
        let inward = [-edge[1] / length, edge[0] / length];
        let c = p[0] * inward[0] + p[1] * inward[1] + offsets[i];
        lines.push((inward, c));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (n1, c1) = lines[(i + n - 1) % n];
        let (n2, c2) = lines[i];
        let det = n1[0] * n2[1] - n1[1] * n2[0];
        if det.abs() < 1e-9 {
            // Parallel neighbouring edges (straight or folded
            // corner): slide the corner along the offset of
            // whichever edge moved.
            let moved = if offsets[i].abs() > offsets[(i + n - 1) % n].abs() {
                (n2, offsets[i])
            } else {
                (n1, offsets[(i + n - 1) % n])
            };
            out.push([
                points[i][0] + moved.0[0] * moved.1,
                points[i][1] + moved.0[1] * moved.1,
            ]);
            continue;
        }
        out.push([
            (c1 * n2[1] - c2 * n1[1]) / det,
            (n1[0] * c2 - n2[0] * c1) / det,
        ]);
    }
    let signed_area = |poly: &[[f32; 2]]| {
        let mut area = 0.0;
        for i in 0..poly.len() {
            let p = poly[i];
            let q = poly[(i + 1) % poly.len()];
            area += p[0] * q[1] - q[0] * p[1];
        }
        area * 0.5
    };
    let before = signed_area(points);
    let after = signed_area(&out);
    if before.abs() < 1e-12 || after * before <= 1e-12 {
        return Err(invalid(
            "offset is too large for this face (it would flip inside out)",
        ));
    }
    for i in 0..n {
        let p = out[i];
        let q = out[(i + 1) % n];
        if (p[0] - q[0]).hypot(p[1] - q[1]) < 1e-7 {
            return Err(invalid(
                "offset is too large for this face (an edge collapses)",
            ));
        }
        // An offset edge that runs backwards against its
        // original means the offset crossed the face: the
        // polygon can still look valid (a flipped inset square
        // is a fine square) while the walls would bowtie.
        let original = [
            points[(i + 1) % n][0] - points[i][0],
            points[(i + 1) % n][1] - points[i][1],
        ];
        if (q[0] - p[0]) * original[0] + (q[1] - p[1]) * original[1] <= 0.0 {
            return Err(invalid(
                "offset is too large for this face (it crosses the face)",
            ));
        }
    }
    Ok(out)
}

impl EditMesh {
    /// Extrude selected faces as one region: the region's
    /// vertices are duplicated, moved along the region normal,
    /// the selected faces become the cap at the new position, and
    /// side walls close the boundary between old and new. Edges
    /// shared by two selected faces get no wall, so extruding two
    /// neighbouring cube faces makes one block, not two.
    ///
    /// The offset direction per vertex is the average normal of
    /// the selected faces touching it, so a non-planar region
    /// extrudes along its local normals. Negative distance
    /// extrudes inward; zero is allowed (walls are degenerate
    /// until the cap is moved, as in desktop editors). Returns the cap
    /// face indices, which keep the selected faces' indices.
    pub fn extrude_faces(
        &mut self,
        selection: &[u32],
        distance: f32,
    ) -> Result<Vec<u32>, EditError> {
        if !distance.is_finite() {
            return Err(invalid("extrude distance must be finite"));
        }
        let selected = self.check_faces(selection)?;
        self.commit(|mesh| {
            // Boundary: directed edges of selected faces whose
            // reverse is not also in a selected face.
            let mut directed: HashSet<(u32, u32)> = HashSet::new();
            for &face in &selected {
                let face = &mesh.faces[face];
                for i in 0..face.len() {
                    directed.insert((face[i], face[(i + 1) % face.len()]));
                }
            }
            // Boundary edges with the selected face that owns
            // each one, so side walls inherit its material slot.
            let mut boundary: Vec<(u32, u32, usize)> = Vec::new();
            for &face in &selected {
                let corners = &mesh.faces[face];
                for i in 0..corners.len() {
                    let (a, b) = (corners[i], corners[(i + 1) % corners.len()]);
                    if !directed.contains(&(b, a))
                        && !boundary.iter().any(|&(x, y, _)| x == a && y == b)
                    {
                        boundary.push((a, b, face));
                    }
                }
            }
            // Per-vertex averaged selected-face normal.
            let mut normals: HashMap<u32, Vec3> = HashMap::new();
            for &face in &selected {
                let normal = mesh.newell(&mesh.faces[face].clone());
                for &vertex in &mesh.faces[face] {
                    *normals.entry(vertex).or_default() += normal;
                }
            }
            let mut duplicates: HashMap<u32, u32> = HashMap::new();
            for (&vertex, normal) in &normals {
                let direction = normal.normalize_or_zero();
                if direction == Vec3::ZERO && distance != 0.0 {
                    return Err(unsupported("selected faces have no area to extrude along"));
                }
                let position = mesh.vertices[vertex as usize] + direction * distance;
                duplicates.insert(vertex, mesh.vertices.len() as u32);
                mesh.vertices.push(position);
            }
            for &face in &selected {
                for vertex in &mut mesh.faces[face] {
                    *vertex = duplicates[vertex];
                }
            }
            for (a, b, face) in boundary {
                let slot = mesh.face_material(face);
                mesh.faces.push(vec![a, b, duplicates[&b], duplicates[&a]]);
                mesh.push_face_material(slot);
            }
            Ok(selected.iter().map(|&f| f as u32).collect())
        })
    }

    /// Inset each selected face individually: a smaller copy of
    /// the face appears `thickness` inside it, joined by a ring
    /// of quads. Neighbouring selected faces inset separately
    /// (the reference editor's "individual" mode), so a shared edge gets two
    /// rings. Faces are treated as planar; a bent n-gon's inner
    /// face lies in its centroid plane. Returns the inner face
    /// indices (the selected faces' own indices).
    pub fn inset_faces(
        &mut self,
        selection: &[u32],
        thickness: f32,
    ) -> Result<Vec<u32>, EditError> {
        if !thickness.is_finite() || thickness <= 0.0 {
            return Err(invalid("inset thickness must be positive"));
        }
        let selected = self.check_faces(selection)?;
        self.commit(|mesh| {
            // Compute every inner polygon before mutating, so one
            // bad face rejects the whole inset.
            let mut inners: Vec<(usize, Vec<Vec3>)> = Vec::new();
            for &face in &selected {
                let frame = FaceFrame::of(mesh, face)?;
                let points: Vec<[f32; 2]> = mesh.faces[face]
                    .iter()
                    .map(|&v| frame.project(mesh.vertices[v as usize]))
                    .collect();
                let offsets = vec![thickness; points.len()];
                let inner = offset_polygon(&points, &offsets)
                    .map_err(|_| invalid("inset thickness is too large for a selected face"))?;
                inners.push((face, inner.iter().map(|&p| frame.unproject(p)).collect()));
            }
            let mut walls: Vec<(Vec<u32>, u16)> = Vec::new();
            for (face, positions) in inners {
                let original = mesh.faces[face].clone();
                let slot = mesh.face_material(face);
                let mut inner_indices = Vec::with_capacity(positions.len());
                for position in positions {
                    inner_indices.push(mesh.vertices.len() as u32);
                    mesh.vertices.push(position);
                }
                for i in 0..original.len() {
                    let next = (i + 1) % original.len();
                    walls.push((
                        vec![
                            original[i],
                            original[next],
                            inner_indices[next],
                            inner_indices[i],
                        ],
                        slot,
                    ));
                }
                mesh.faces[face] = inner_indices;
            }
            for (wall, slot) in walls {
                mesh.faces.push(wall);
                mesh.push_face_material(slot);
            }
            Ok(selected.iter().map(|&f| f as u32).collect())
        })
    }

    /// Bevel selected edges with one segment: each selected edge
    /// becomes a flat quad strip `width` into both neighbouring
    /// faces, and corners where bevels meet are filled with a
    /// polygon. Beveling every cube edge gives the truncated
    /// cube look (6 quads, 12 bevel quads, 8 corner triangles).
    ///
    /// Construction: every face is rebuilt with its selected
    /// edges offset inward by `width` (unselected edges stay),
    /// corner points that land on the same spot are welded, then
    /// bevel quads and corner polygons stitch the gaps, and
    /// T-junctions (a bevel endpoint lying along a neighbouring
    /// face's edge) are split so the result stays manifold.
    /// Selected edges must each border exactly two faces.
    /// Returns the bevel quad face indices.
    pub fn bevel_edges(
        &mut self,
        selection: &[(u32, u32)],
        width: f32,
    ) -> Result<Vec<u32>, EditError> {
        if !width.is_finite() || width <= 0.0 {
            return Err(invalid("bevel width must be positive"));
        }
        let selected = self.check_edges(selection)?;
        // Each selected edge needs exactly two incident faces.
        let mut incident: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (index, face) in self.faces.iter().enumerate() {
            for i in 0..face.len() {
                let a = face[i];
                let b = face[(i + 1) % face.len()];
                incident
                    .entry((a.min(b), a.max(b)))
                    .or_default()
                    .push(index);
            }
        }
        for edge in &selected {
            if incident[edge].len() != 2 {
                return Err(unsupported("bevel needs edges shared by exactly two faces"));
            }
        }
        self.commit(|mesh| {
            // Rebuild each face with selected edges offset, and
            // remember every face corner's new vertex.
            let mut welder = VertexWelder::default();
            // corner_of[face][corner] = new vertex index.
            let mut corner_of: Vec<Vec<u32>> = Vec::with_capacity(mesh.faces.len());
            let mut faces: Vec<Vec<u32>> = Vec::with_capacity(mesh.faces.len());
            // Rebuilt faces keep their slot; bevel quads and
            // corner fills inherit a neighbouring face's slot.
            let mut materials: Vec<u16> = (0..mesh.faces.len())
                .map(|face| mesh.face_material(face))
                .collect();
            for face_index in 0..mesh.faces.len() {
                let face = mesh.faces[face_index].clone();
                let offsets: Vec<f32> = (0..face.len())
                    .map(|i| {
                        let a = face[i];
                        let b = face[(i + 1) % face.len()];
                        if selected.contains(&(a.min(b), a.max(b))) {
                            width
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let corners: Vec<u32> = if offsets.iter().all(|&o| o == 0.0) {
                    face.iter()
                        .map(|&v| welder.push(mesh.vertices[v as usize]))
                        .collect()
                } else {
                    let frame = FaceFrame::of(mesh, face_index)?;
                    let points: Vec<[f32; 2]> = face
                        .iter()
                        .map(|&v| frame.project(mesh.vertices[v as usize]))
                        .collect();
                    let offset = offset_polygon(&points, &offsets)
                        .map_err(|_| invalid("bevel width is too large for a neighbouring face"))?;
                    offset
                        .iter()
                        .map(|&p| welder.push(frame.unproject(p)))
                        .collect()
                };
                // A rebuilt face that collapsed to a line or
                // repeated a corner means the width ate the face.
                let mut distinct = corners.clone();
                distinct.sort_unstable();
                distinct.dedup();
                if distinct.len() != corners.len() {
                    return Err(invalid("bevel width is too large for a neighbouring face"));
                }
                corner_of.push(corners.clone());
                faces.push(corners);
            }
            let vertices = welder.vertices;
            let corner_at = |face_index: usize, vertex: u32, mesh: &EditMesh| -> u32 {
                let position = mesh.faces[face_index]
                    .iter()
                    .position(|&v| v == vertex)
                    .expect("vertex is a corner of the face");
                corner_of[face_index][position]
            };
            // Bevel quads along selected edges.
            let mut bevel_faces = Vec::new();
            for &(a, b) in &selected {
                let [f, g] = [incident[&(a, b)][0], incident[&(a, b)][1]];
                // Orient by face f's directed traversal of the edge.
                let (start, end) = if mesh.faces[f].windows(2).any(|w| w == [a, b])
                    || (mesh.faces[f].last() == Some(&a) && mesh.faces[f].first() == Some(&b))
                {
                    (a, b)
                } else {
                    (b, a)
                };
                let quad = vec![
                    corner_at(f, start, mesh),
                    corner_at(g, start, mesh),
                    corner_at(g, end, mesh),
                    corner_at(f, end, mesh),
                ];
                let mut distinct = quad.clone();
                distinct.sort_unstable();
                distinct.dedup();
                if distinct.len() != 4 {
                    return Err(invalid("bevel width collapses an edge"));
                }
                bevel_faces.push(faces.len() as u32);
                faces.push(quad);
                materials.push(mesh.face_material(f));
            }
            // Corner fill where bevels meet at a vertex.
            let touched: BTreeSet<u32> = selected.iter().flat_map(|&(a, b)| [a, b]).collect();
            for vertex in touched {
                let center = mesh.vertices[vertex as usize];
                let mut points: Vec<u32> = Vec::new();
                let mut kept_faces: Vec<usize> = Vec::new();
                for (face_index, face) in mesh.faces.iter().enumerate() {
                    if face.contains(&vertex) {
                        let corner = corner_at(face_index, vertex, mesh);
                        if (vertices[corner as usize] - center).length() < 1e-6 {
                            kept_faces.push(face_index);
                        }
                        if !points.contains(&corner) {
                            points.push(corner);
                        }
                    }
                }
                if points.len() < 3 {
                    continue;
                }
                if kept_faces.len() == 1 && points.len() == 3 {
                    // One face kept the original corner and the
                    // other two points lie along its edges: the
                    // corner triangle is part of that face, so
                    // cut the corner off it instead of adding a
                    // coplanar duplicate face. The bevel quad's
                    // end edge then borders the cut directly.
                    let kept = kept_faces[0];
                    let corner = corner_at(kept, vertex, mesh);
                    let others: Vec<u32> =
                        points.iter().copied().filter(|&p| p != corner).collect();
                    let face = &mut faces[kept];
                    let at = face
                        .iter()
                        .position(|&v| v == corner)
                        .expect("kept face contains its corner");
                    let previous = vertices[face[(at + face.len() - 1) % face.len()] as usize];
                    // The point lying toward the previous corner
                    // comes first in the loop.
                    let (first, second) = if (vertices[others[0] as usize] - previous).length()
                        <= (vertices[others[1] as usize] - previous).length()
                    {
                        (others[0], others[1])
                    } else {
                        (others[1], others[0])
                    };
                    face.splice(at..=at, [first, second]);
                    continue;
                }
                // Order the points around the vertex normal.
                let axis = mesh
                    .vertex_normals()
                    .get(vertex as usize)
                    .copied()
                    .unwrap_or(Vec3::Z);
                let axis = if axis == Vec3::ZERO { Vec3::Z } else { axis };
                let seed = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
                let u = (seed - axis * seed.dot(axis)).normalize();
                let v = axis.cross(u);
                points.sort_by(|&p, &q| {
                    let angle = |index: u32| {
                        let d = vertices[index as usize] - center;
                        d.dot(v).atan2(d.dot(u))
                    };
                    angle(p).total_cmp(&angle(q))
                });
                // Orient by directed-edge consistency with the
                // faces already built (bevel quads especially):
                // the corner polygon must traverse shared edges
                // opposite to its neighbours. An axis-dot test
                // gets small corner triangles wrong.
                let directed: HashSet<(u32, u32)> = faces
                    .iter()
                    .flat_map(|face| {
                        (0..face.len()).map(move |i| (face[i], face[(i + 1) % face.len()]))
                    })
                    .collect();
                let same = (0..points.len())
                    .filter(|&i| directed.contains(&(points[i], points[(i + 1) % points.len()])))
                    .count();
                let reverse = (0..points.len())
                    .filter(|&i| directed.contains(&(points[(i + 1) % points.len()], points[i])))
                    .count();
                if same > reverse {
                    points.reverse();
                }
                faces.push(points);
                let slot = mesh
                    .faces
                    .iter()
                    .position(|face| face.contains(&vertex))
                    .map(|face| mesh.face_material(face))
                    .unwrap_or(0);
                materials.push(slot);
            }
            mesh.vertices = vertices;
            mesh.faces = faces;
            if !mesh.face_materials.is_empty() {
                mesh.face_materials = materials;
            }
            mesh.split_t_junctions();
            if !mesh.degenerate_faces().is_empty() {
                return Err(invalid("bevel width produces a degenerate face"));
            }
            Ok(bevel_faces)
        })
    }

    /// Insert vertices that lie along a face edge into that
    /// face's loop, so T-junctions become real shared edges.
    fn split_t_junctions(&mut self) {
        for face_index in 0..self.faces.len() {
            let face = self.faces[face_index].clone();
            let mut rebuilt = Vec::new();
            for i in 0..face.len() {
                let a = face[i];
                let b = face[(i + 1) % face.len()];
                rebuilt.push(a);
                let (pa, pb) = (self.vertices[a as usize], self.vertices[b as usize]);
                let edge = pb - pa;
                let length_squared = edge.length_squared();
                if length_squared < 1e-12 {
                    continue;
                }
                let mut on_edge: Vec<(f32, u32)> = Vec::new();
                for (index, point) in self.vertices.iter().enumerate() {
                    let index = index as u32;
                    if index == a || index == b || face.contains(&index) {
                        continue;
                    }
                    let t = (*point - pa).dot(edge) / length_squared;
                    if t <= 1e-6 || t >= 1.0 - 1e-6 {
                        continue;
                    }
                    if (*point - (pa + edge * t)).length() < 1e-5 {
                        on_edge.push((t, index));
                    }
                }
                on_edge.sort_by(|x, y| x.0.total_cmp(&y.0));
                rebuilt.extend(on_edge.iter().map(|&(_, index)| index));
            }
            self.faces[face_index] = rebuilt;
        }
    }
}

impl EditMesh {
    /// Loop cut through the quad ring containing `edge`: the cut
    /// crosses `edge` and every edge opposite it across the ring
    /// of quads, splitting each ring quad into strips. On a cube,
    /// cutting a top edge rings the four side faces.
    ///
    /// `cuts` is the number of new loops. One cut sits at
    /// `factor` along each crossed edge (measured from the first
    /// endpoint of `edge`, consistently around the ring); more
    /// cuts are spaced evenly and `factor` is ignored beyond
    /// validation. Every face in the ring must be a quad — a
    /// triangle or n-gon in the ring is an honest error, as in
    /// the reference editor where the loop simply stops. Returns the new
    /// vertex indices, ring edge by ring edge.
    pub fn loop_cut(
        &mut self,
        edge: (u32, u32),
        cuts: u32,
        factor: f32,
    ) -> Result<Vec<u32>, EditError> {
        if cuts == 0 || cuts > 64 {
            return Err(invalid("loop cut count must be between 1 and 64"));
        }
        if !factor.is_finite() || factor <= 0.0 || factor >= 1.0 {
            return Err(invalid("loop cut factor must be between 0 and 1"));
        }
        self.check_edges(&[edge])?;
        let positions: Vec<f32> = if cuts == 1 {
            vec![factor]
        } else {
            (1..=cuts).map(|k| k as f32 / (cuts + 1) as f32).collect()
        };
        self.commit(|mesh| {
            // Faces containing each undirected edge.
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
            let start = (edge.0.min(edge.1), edge.0.max(edge.1));
            let start_faces = edge_faces[&start].clone();
            if start_faces.len() > 2 {
                return Err(unsupported("loop cut edge borders more than two faces"));
            }
            // One ring quad: its face index and the crossed edges
            // in traversal order (entry, exit), each oriented
            // consistently around the ring.
            #[derive(Clone)]
            struct RingQuad {
                face: usize,
                entry: (u32, u32),
                exit: (u32, u32),
            }
            // Walk from `face` across the ring until the boundary
            // or back at the start edge. The first quad's entry
            // is the start edge oriented as given by the caller.
            let walk =
                |mesh: &EditMesh, first_face: usize| -> Result<(Vec<RingQuad>, bool), EditError> {
                    let mut quads = Vec::new();
                    let mut face = first_face;
                    let mut entry = edge;
                    loop {
                        let corners = &mesh.faces[face];
                        if corners.len() != 4 {
                            return Err(unsupported("loop cut only runs through quad faces"));
                        }
                        // The exit edge is opposite the entry edge;
                        // orient it the same way around the ring
                        // (entry a->b in quad [a,b,c,d] exits d->c).
                        let at = corners
                            .iter()
                            .position(|&v| v == entry.0)
                            .expect("entry vertex is in the face");
                        let exit = if corners[(at + 1) % 4] == entry.1 {
                            (corners[(at + 3) % 4], corners[(at + 2) % 4])
                        } else if corners[(at + 3) % 4] == entry.1 {
                            (corners[(at + 1) % 4], corners[(at + 2) % 4])
                        } else {
                            return Err(unsupported("loop cut edge is not a face edge"));
                        };
                        quads.push(RingQuad { face, entry, exit });
                        let exit_key = (exit.0.min(exit.1), exit.0.max(exit.1));
                        if exit_key == start {
                            return Ok((quads, true));
                        }
                        let neighbours = &edge_faces[&exit_key];
                        if neighbours.len() > 2 {
                            return Err(unsupported("loop cut ring crosses a non-manifold edge"));
                        }
                        match neighbours.iter().find(|&&f| f != face) {
                            Some(&next) => {
                                if quads.iter().any(|q| q.face == next) {
                                    return Err(unsupported("loop cut ring revisits a face"));
                                }
                                face = next;
                                entry = exit;
                            }
                            None => return Ok((quads, false)),
                        }
                    }
                };
            let (mut ring, closed) = walk(mesh, start_faces[0])?;
            if !closed && start_faces.len() == 2 {
                // Open strip: also walk the other way from the
                // start edge and join the two halves. The other
                // half's quads reverse, with entry/exit swapped
                // and reoriented, so the joined ring is one
                // consistent traversal.
                let (other, _) = walk(mesh, start_faces[1])?;
                // Entry/exit swap but keep their orientation:
                // both walks oriented crossed edges from the same
                // side of the strip, so `factor` measures from
                // the same side in both halves.
                let mut joined: Vec<RingQuad> = other
                    .into_iter()
                    .rev()
                    .map(|q| RingQuad {
                        face: q.face,
                        entry: q.exit,
                        exit: q.entry,
                    })
                    .collect();
                // The start edge is now the last quad's exit and
                // the first joined quad's... both halves crossed
                // it as entry; after joining it is crossed once,
                // between the halves.
                joined.extend(ring);
                ring = joined;
            }
            // Cut vertices on every crossed edge, keyed by the
            // undirected edge, listed from the oriented start.
            let mut cut_vertices: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
            let mut created = Vec::new();
            let mut crossed: Vec<(u32, u32)> = Vec::new();
            for quad in &ring {
                for oriented in [quad.entry, quad.exit] {
                    let key = (oriented.0.min(oriented.1), oriented.0.max(oriented.1));
                    if cut_vertices.contains_key(&key) {
                        continue;
                    }
                    let (pa, pb) = (
                        mesh.vertices[oriented.0 as usize],
                        mesh.vertices[oriented.1 as usize],
                    );
                    let mut ids = Vec::new();
                    for &t in &positions {
                        let id = mesh.vertices.len() as u32;
                        mesh.vertices.push(pa + (pb - pa) * t);
                        ids.push(id);
                        created.push(id);
                    }
                    cut_vertices.insert(key, ids);
                    crossed.push(oriented);
                }
            }
            let _ = crossed;
            // Split each ring quad into strips between its entry
            // and exit cut lines.
            let ring_faces: HashSet<usize> = ring.iter().map(|q| q.face).collect();
            let mut faces: Vec<Vec<u32>> = Vec::new();
            let mut materials: Vec<u16> = Vec::new();
            for (index, face) in mesh.faces.iter().enumerate() {
                if !ring_faces.contains(&index) {
                    faces.push(face.clone());
                    materials.push(mesh.face_material(index));
                }
            }
            for quad in &ring {
                let corners = mesh.faces[quad.face].clone();
                // Rotate so the quad reads [p, q, s, r] with the
                // entry edge p-q and exit edge r-s (p/r on one
                // side, q/s on the other).
                let at = corners
                    .iter()
                    .position(|&v| v == quad.entry.0)
                    .expect("entry vertex is in the face");
                let rotated: Vec<u32> = (0..4).map(|i| corners[(at + i) % 4]).collect();
                // Whether the entry edge runs with the face cycle
                // (p->q is a cycle step) or against it decides
                // the strip winding below.
                let with_cycle = rotated[1] == quad.entry.1;
                let (p, q, s, r) = if with_cycle {
                    (rotated[0], rotated[1], rotated[2], rotated[3])
                } else {
                    (rotated[0], rotated[3], rotated[2], rotated[1])
                };
                // Cut points in p->q order and r->s order. The
                // stored order follows the ring orientation,
                // which may run either way along the edge.
                let along = |from: u32, to: u32, oriented: (u32, u32)| -> Vec<u32> {
                    let key = (from.min(to), from.max(to));
                    let ids = &cut_vertices[&key];
                    if oriented.0 == from {
                        ids.clone()
                    } else {
                        ids.iter().rev().copied().collect()
                    }
                };
                let mut entry_line = vec![p];
                entry_line.extend(along(p, q, quad.entry));
                entry_line.push(q);
                let mut exit_line = vec![r];
                exit_line.extend(along(r, s, quad.exit));
                exit_line.push(s);
                for i in 0..entry_line.len() - 1 {
                    // Strip winding follows the original face
                    // cycle; when the entry edge runs against
                    // the cycle, the strip loop reverses.
                    if with_cycle {
                        faces.push(vec![
                            entry_line[i],
                            entry_line[i + 1],
                            exit_line[i + 1],
                            exit_line[i],
                        ]);
                    } else {
                        faces.push(vec![
                            entry_line[i],
                            exit_line[i],
                            exit_line[i + 1],
                            entry_line[i + 1],
                        ]);
                    }
                    materials.push(mesh.face_material(quad.face));
                }
            }
            mesh.faces = faces;
            if !mesh.face_materials.is_empty() {
                mesh.face_materials = materials;
            }
            Ok(created)
        })
    }

    /// Merge selected vertices. Faces that collapse below 3
    /// distinct corners are removed; if that would remove every
    /// face the merge is rejected. Returns how many vertices
    /// were merged away.
    pub fn merge_vertices(
        &mut self,
        selection: &[u32],
        mode: MergeMode,
    ) -> Result<usize, EditError> {
        let selected = self.check_vertices(selection)?;
        if selected.len() < 2 {
            return Err(invalid("merge needs at least two vertices"));
        }
        if let MergeMode::Distance(threshold) = mode {
            if !threshold.is_finite() || threshold <= 0.0 {
                return Err(invalid("merge distance must be positive"));
            }
        }
        self.commit(|mesh| {
            // Cluster the selection (one cluster for Center,
            // union-find by distance otherwise).
            let list: Vec<u32> = selected.iter().copied().collect();
            let mut parent: Vec<usize> = (0..list.len()).collect();
            fn find(parent: &mut [usize], mut x: usize) -> usize {
                while parent[x] != x {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                x
            }
            if mode == MergeMode::Center {
                for root in parent.iter_mut().skip(1) {
                    *root = 0;
                }
            }
            if let MergeMode::Distance(threshold) = mode {
                for i in 0..list.len() {
                    for j in i + 1..list.len() {
                        let a = mesh.vertices[list[i] as usize];
                        let b = mesh.vertices[list[j] as usize];
                        if (a - b).length() <= threshold {
                            let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                            if ri != rj {
                                parent[ri] = rj;
                            }
                        }
                    }
                }
            }
            let mut clusters: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
            for (i, &vertex) in list.iter().enumerate() {
                let root = find(&mut parent, i);
                clusters.entry(root).or_default().push(vertex);
            }
            let mut removed = 0;
            let mut remap: HashMap<u32, u32> = HashMap::new();
            for cluster in clusters.values() {
                if cluster.len() < 2 {
                    continue;
                }
                let survivor = *cluster.iter().min().expect("non-empty cluster");
                let centroid = cluster
                    .iter()
                    .map(|&v| mesh.vertices[v as usize])
                    .sum::<Vec3>()
                    / cluster.len() as f32;
                mesh.vertices[survivor as usize] = centroid;
                for &vertex in cluster {
                    if vertex != survivor {
                        remap.insert(vertex, survivor);
                        removed += 1;
                    }
                }
            }
            if removed == 0 {
                return Ok(0);
            }
            for face in &mut mesh.faces {
                for vertex in face.iter_mut() {
                    if let Some(&survivor) = remap.get(vertex) {
                        *vertex = survivor;
                    }
                }
                // Collapse consecutive duplicates the merge made.
                face.dedup();
                if face.len() > 1 && face.first() == face.last() {
                    face.pop();
                }
            }
            mesh.compact();
            if mesh.faces.is_empty() {
                return Err(invalid("merge would delete every face"));
            }
            Ok(removed)
        })
    }

    /// Fill a simple loop of selected edges with one n-gon face.
    /// Every vertex in the selection must touch exactly two
    /// selected edges and the edges must form a single cycle.
    /// When the loop rims existing faces (a hole), the new face
    /// is wound to match them; a free-standing loop keeps the
    /// traversal order. Returns the new face index.
    pub fn fill(&mut self, selection: &[(u32, u32)]) -> Result<u32, EditError> {
        let selected = self.check_edges(selection)?;
        if selected.len() < 3 {
            return Err(invalid("fill needs a loop of at least 3 edges"));
        }
        self.commit(|mesh| {
            let mut neighbours: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
            for &(a, b) in &selected {
                neighbours.entry(a).or_default().push(b);
                neighbours.entry(b).or_default().push(a);
            }
            if neighbours.values().any(|n| n.len() != 2) {
                return Err(unsupported(
                    "fill selection is not a simple loop (a vertex touches other than 2 edges)",
                ));
            }
            // Walk the cycle.
            let start = *neighbours.keys().next().expect("non-empty loop");
            let mut loop_vertices = vec![start];
            let mut previous = start;
            let mut current = neighbours[&start][0];
            while current != start {
                loop_vertices.push(current);
                let next = neighbours[&current]
                    .iter()
                    .copied()
                    .find(|&n| n != previous)
                    .expect("degree 2 vertex has a next");
                previous = current;
                current = next;
                if loop_vertices.len() > selected.len() {
                    return Err(unsupported("fill selection is not a simple loop"));
                }
            }
            if loop_vertices.len() != selected.len() {
                return Err(unsupported("fill selection is more than one loop"));
            }
            // Orient against existing faces: a hole's rim edges
            // run opposite to the face that closes it.
            let directed: HashSet<(u32, u32)> = mesh
                .faces
                .iter()
                .flat_map(|face| {
                    (0..face.len()).map(move |i| (face[i], face[(i + 1) % face.len()]))
                })
                .collect();
            let mut same = 0;
            let mut opposite = 0;
            for i in 0..loop_vertices.len() {
                let a = loop_vertices[i];
                let b = loop_vertices[(i + 1) % loop_vertices.len()];
                if directed.contains(&(a, b)) {
                    same += 1;
                }
                if directed.contains(&(b, a)) {
                    opposite += 1;
                }
            }
            if same > 0 && opposite > 0 {
                return Err(unsupported(
                    "fill loop borders faces with inconsistent winding",
                ));
            }
            if same > 0 {
                loop_vertices.reverse();
            }
            let wanted: HashSet<u32> = loop_vertices.iter().copied().collect();
            if mesh.faces.iter().any(|face| {
                face.len() == loop_vertices.len()
                    && face.iter().copied().collect::<HashSet<_>>() == wanted
            }) {
                return Err(unsupported("a face already fills this loop"));
            }
            // The filled face inherits the rim faces' slot when
            // they all agree, else slot 0.
            let mut rim_slots: Vec<u16> = Vec::new();
            for (index, face) in mesh.faces.iter().enumerate() {
                let touches_rim = (0..face.len()).any(|i| {
                    let edge = (face[i], face[(i + 1) % face.len()]);
                    selected.contains(&(edge.0.min(edge.1), edge.0.max(edge.1)))
                });
                if touches_rim {
                    rim_slots.push(mesh.face_material(index));
                }
            }
            let slot = match rim_slots.first() {
                Some(&first) if rim_slots.iter().all(|&s| s == first) => first,
                _ => 0,
            };
            mesh.faces.push(loop_vertices);
            mesh.push_face_material(slot);
            Ok(mesh.faces.len() as u32 - 1)
        })
    }

    /// Delete selected faces. Vertices stay (the reference editor's
    /// delete-faces), so the hole can be filled back.
    pub fn delete_faces(&mut self, selection: &[u32]) -> Result<(), EditError> {
        let selected = self.check_faces(selection)?;
        self.commit(|mesh| {
            mesh.retain_faces(|index, _| !selected.contains(&index));
            Ok(())
        })
    }

    /// Delete selected edges: every face using one goes too
    /// (the reference editor's delete-edges). Vertices stay.
    pub fn delete_edges(&mut self, selection: &[(u32, u32)]) -> Result<(), EditError> {
        let selected = self.check_edges(selection)?;
        self.commit(|mesh| {
            mesh.retain_faces(|_, face| {
                !(0..face.len()).any(|i| {
                    let a = face[i];
                    let b = face[(i + 1) % face.len()];
                    selected.contains(&(a.min(b), a.max(b)))
                })
            });
            Ok(())
        })
    }

    /// Delete selected vertices and every face touching one,
    /// then compact the vertex list.
    pub fn delete_vertices(&mut self, selection: &[u32]) -> Result<(), EditError> {
        let selected = self.check_vertices(selection)?;
        self.commit(|mesh| {
            mesh.retain_faces(|_, face| !face.iter().any(|v| selected.contains(v)));
            mesh.compact();
            Ok(())
        })
    }

    fn selection_centroid(&self, selected: &BTreeSet<u32>) -> Vec3 {
        selected
            .iter()
            .map(|&v| self.vertices[v as usize])
            .sum::<Vec3>()
            / selected.len() as f32
    }

    /// Move selected vertices by `delta` (edit-mode gizmo drag).
    pub fn move_vertices(&mut self, selection: &[u32], delta: Vec3) -> Result<(), EditError> {
        if !delta.is_finite() {
            return Err(invalid("move delta must be finite"));
        }
        let selected = self.check_vertices(selection)?;
        self.commit(|mesh| {
            for vertex in &selected {
                mesh.vertices[*vertex as usize] += delta;
            }
            Ok(())
        })
    }

    /// Rotate selected vertices around their centroid, around
    /// `axis` (need not be normalized) by `angle_deg` degrees.
    pub fn rotate_vertices(
        &mut self,
        selection: &[u32],
        axis: Vec3,
        angle_deg: f32,
    ) -> Result<(), EditError> {
        if !axis.is_finite() || axis.length_squared() < 1e-12 || !angle_deg.is_finite() {
            return Err(invalid(
                "rotation axis and angle must be finite and non-zero",
            ));
        }
        let selected = self.check_vertices(selection)?;
        self.commit(|mesh| {
            let centroid = mesh.selection_centroid(&selected);
            let rotation = glam::Quat::from_axis_angle(axis.normalize(), angle_deg.to_radians());
            for vertex in &selected {
                let point = &mut mesh.vertices[*vertex as usize];
                *point = centroid + rotation * (*point - centroid);
            }
            Ok(())
        })
    }

    /// Scale selected vertices around their centroid by per-axis
    /// `factors`. A zero factor would flatten the selection onto
    /// a plane through the centroid and is rejected; negative
    /// factors mirror it.
    pub fn scale_vertices(&mut self, selection: &[u32], factors: Vec3) -> Result<(), EditError> {
        if !factors.is_finite() || factors.x == 0.0 || factors.y == 0.0 || factors.z == 0.0 {
            return Err(invalid("scale factors must be finite and non-zero"));
        }
        let selected = self.check_vertices(selection)?;
        self.commit(|mesh| {
            let centroid = mesh.selection_centroid(&selected);
            for vertex in &selected {
                let point = &mut mesh.vertices[*vertex as usize];
                *point = centroid + (*point - centroid) * factors;
            }
            Ok(())
        })
    }
}

/// Triangle-triangle intersection via segment-triangle tests:
/// two triangles intersect only if an edge of one pierces the
/// other (coplanar overlap is ignored; the warning is a hint,
/// not a proof).
fn triangles_intersect(mesh: &EditMesh, a: (u32, u32, u32), b: (u32, u32, u32)) -> bool {
    let pa = [a.0, a.1, a.2].map(|v| mesh.vertices[v as usize]);
    let pb = [b.0, b.1, b.2].map(|v| mesh.vertices[v as usize]);
    let edges = [(0, 1), (1, 2), (2, 0)];
    edges
        .iter()
        .any(|&(i, j)| segment_triangle(pa[i], pa[j], pb))
        || edges
            .iter()
            .any(|&(i, j)| segment_triangle(pb[i], pb[j], pa))
}

/// Does segment p-q pierce triangle `tri` strictly between its
/// endpoints? Endpoint touches do not count.
fn segment_triangle(p: Vec3, q: Vec3, tri: [Vec3; 3]) -> bool {
    let e1 = tri[1] - tri[0];
    let e2 = tri[2] - tri[0];
    let dir = q - p;
    let h = dir.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-9 {
        return false;
    }
    let inv = 1.0 / det;
    let s = p - tri[0];
    let u = inv * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let r = s.cross(e1);
    let v = inv * dir.dot(r);
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    let t = inv * e2.dot(r);
    t > 1e-6 && t < 1.0 - 1e-6
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube() -> EditMesh {
        EditMesh::from_primitive(PrimitiveKind::Cube)
    }

    /// Signed volume: positive when winding faces outward.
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

    fn assert_sane(mesh: &EditMesh) {
        mesh.validate().expect("structurally valid");
        assert!(mesh.degenerate_faces().is_empty(), "degenerate faces");
    }

    #[test]
    fn primitive_counts_topology_and_winding() {
        let expected = [
            (PrimitiveKind::Cube, 8, 6),
            (PrimitiveKind::Plane, 4, 1),
            (PrimitiveKind::Cylinder, 48, 26),
            (PrimitiveKind::Cone, 25, 25),
            (PrimitiveKind::Sphere, 362, 384),
            (PrimitiveKind::Torus, 512, 512),
        ];
        for (kind, vertices, faces) in expected {
            let mesh = EditMesh::from_primitive(kind);
            assert_eq!(mesh.vertices.len(), vertices, "{kind:?} vertices");
            assert_eq!(mesh.faces.len(), faces, "{kind:?} faces");
            assert_sane(&mesh);
            if kind == PrimitiveKind::Plane {
                assert_eq!(mesh.boundary_edges().len(), 4);
                assert_eq!(mesh.face_normal(0), Vec3::Z);
            } else {
                assert!(mesh.is_closed_manifold(), "{kind:?} closed manifold");
                assert!(volume(&mesh) > 0.0, "{kind:?} outward winding");
                // Every face normal points away from the center
                // (except the torus inner surface, which faces
                // the axis by design).
                if kind == PrimitiveKind::Torus {
                    continue;
                }
                for face in 0..mesh.faces.len() {
                    assert!(
                        mesh.face_normal(face).dot(mesh.face_centroid(face)) > 0.0,
                        "{kind:?} face {face} faces inward"
                    );
                }
            }
        }
        // Cube is 8 shared vertices / 6 quads / 12 edges.
        let cube = cube();
        assert!(cube.faces.iter().all(|f| f.len() == 4));
        assert_eq!(cube.edges().len(), 12);
        assert!((volume(&cube) - 8.0).abs() < 1e-5);
    }

    #[test]
    fn extrude_single_face_and_region() {
        let mut mesh = cube();
        let cap = mesh.extrude_faces(&[0], 1.0).expect("extrude top");
        assert_eq!(cap, vec![0]);
        assert_eq!(mesh.vertices.len(), 12);
        assert_eq!(mesh.faces.len(), 10);
        assert_sane(&mesh);
        assert!(mesh.is_closed_manifold());
        assert_eq!(mesh.bounds().unwrap().1.z, 2.0);
        assert_eq!(mesh.face_centroid(0).z, 2.0);
        assert_eq!(mesh.face_normal(0), Vec3::Z);
        assert!((volume(&mesh) - 12.0).abs() < 1e-5, "2x2x3 box");

        // Two neighbouring faces extrude as one region: no wall
        // on the shared edge (6 boundary walls, not 8).
        let mut mesh = cube();
        mesh.extrude_faces(&[0, 5], 0.5).expect("extrude region");
        assert_eq!(mesh.vertices.len(), 14);
        assert_eq!(mesh.faces.len(), 12);
        assert_sane(&mesh);
        assert!(mesh.is_closed_manifold());
        assert!(volume(&mesh) > 8.0);
    }

    #[test]
    fn extrude_rejects_bad_selection_unchanged() {
        let mut mesh = cube();
        let before = mesh.clone();
        assert_eq!(mesh.extrude_faces(&[], 1.0), Err(EditError::EmptySelection));
        assert!(mesh.extrude_faces(&[99], 1.0).is_err());
        assert!(mesh.extrude_faces(&[0], f32::NAN).is_err());
        assert_eq!(mesh, before);
    }

    #[test]
    fn inset_face() {
        let mut mesh = cube();
        let inner = mesh.inset_faces(&[0], 0.25).expect("inset top");
        assert_eq!(inner, vec![0]);
        assert_eq!(mesh.vertices.len(), 12);
        assert_eq!(mesh.faces.len(), 10);
        assert_sane(&mesh);
        assert!(mesh.is_closed_manifold());
        for &vertex in &mesh.faces[0] {
            let p = mesh.vertices[vertex as usize];
            assert_eq!(p.x.abs(), 0.75);
            assert_eq!(p.y.abs(), 0.75);
            assert_eq!(p.z, 1.0);
        }
        assert_eq!(mesh.face_normal(0), Vec3::Z);
        assert!((volume(&mesh) - 8.0).abs() < 1e-5, "inset keeps volume");
    }

    #[test]
    fn inset_rejects_too_thick_unchanged() {
        let mut mesh = cube();
        let before = mesh.clone();
        assert!(mesh.inset_faces(&[0], 1.5).is_err());
        assert!(mesh.inset_faces(&[0], 0.0).is_err());
        assert!(mesh.inset_faces(&[0], -0.5).is_err());
        assert_eq!(mesh, before);
    }

    #[test]
    fn bevel_single_edge() {
        let mut mesh = cube();
        let bevel = mesh.bevel_edges(&[(4, 5)], 0.2).expect("bevel top-front");
        assert_eq!(bevel.len(), 1);
        assert_eq!(mesh.vertices.len(), 12);
        assert_eq!(
            mesh.faces.len(),
            7,
            "6 faces (side faces become pentagons) + bevel quad"
        );
        assert_sane(&mesh);
        assert!(mesh.is_closed_manifold());
        let normal = mesh.face_normal(bevel[0] as usize);
        assert!(
            normal.y < 0.0 && normal.z > 0.0,
            "bevel faces out: {normal}"
        );
        assert!(volume(&mesh) < 8.0 && volume(&mesh) > 7.0);
    }

    #[test]
    fn bevel_all_cube_edges() {
        let mut mesh = cube();
        let edges = mesh.edges();
        let bevel = mesh.bevel_edges(&edges, 0.2).expect("bevel all");
        assert_eq!(bevel.len(), 12);
        assert_eq!(mesh.vertices.len(), 24);
        assert_eq!(mesh.faces.len(), 26, "6 + 12 bevel quads + 8 corners");
        assert_eq!(mesh.faces.iter().filter(|f| f.len() == 3).count(), 8);
        assert_sane(&mesh);
        assert!(mesh.is_closed_manifold());
        let (min, max) = mesh.bounds().unwrap();
        assert_eq!((min, max), (Vec3::splat(-1.0), Vec3::splat(1.0)));
    }

    #[test]
    fn bevel_two_edges_sharing_a_corner() {
        let mut mesh = cube();
        mesh.bevel_edges(&[(4, 5), (4, 6)], 0.2)
            .expect("bevel corner pair");
        assert_sane(&mesh);
        assert!(mesh.is_closed_manifold());
    }

    #[test]
    fn bevel_round_primitive_edges_stays_manifold() {
        // Higher-valence vertices exercise the corner fill that
        // the cube's single kept face does not.
        for kind in [
            PrimitiveKind::Sphere,
            PrimitiveKind::Cylinder,
            PrimitiveKind::Torus,
            PrimitiveKind::Cone,
        ] {
            let mut mesh = EditMesh::from_primitive(kind);
            let edge = mesh.edges()[mesh.edges().len() / 3];
            mesh.bevel_edges(&[edge], 0.03)
                .unwrap_or_else(|e| panic!("{kind:?} bevel: {e}"));
            assert_sane(&mesh);
            assert!(mesh.is_closed_manifold(), "{kind:?} after bevel");
        }
    }

    #[test]
    fn bevel_rejects_boundary_and_too_wide_unchanged() {
        let mut plane = EditMesh::from_primitive(PrimitiveKind::Plane);
        let before = plane.clone();
        assert!(plane.bevel_edges(&[(0, 1)], 0.2).is_err(), "boundary edge");
        assert_eq!(plane, before);

        let mut mesh = cube();
        let before = mesh.clone();
        assert!(
            mesh.bevel_edges(&[(4, 5)], 2.5).is_err(),
            "width eats faces"
        );
        assert!(
            mesh.bevel_edges(&[(0, 7)], 0.2).is_err(),
            "diagonal is not an edge"
        );
        assert!(mesh.bevel_edges(&[(4, 5)], 0.0).is_err());
        assert_eq!(mesh, before);
    }

    #[test]
    fn loop_cut_cube() {
        let mut mesh = cube();
        let created = mesh.loop_cut((4, 5), 1, 0.5).expect("loop cut");
        assert_eq!(created.len(), 4);
        assert_eq!(mesh.vertices.len(), 12);
        assert_eq!(mesh.faces.len(), 10);
        assert_sane(&mesh);
        assert!(mesh.is_closed_manifold());
        for vertex in created {
            assert_eq!(mesh.vertices[vertex as usize].x, 0.0);
        }
        assert!((volume(&mesh) - 8.0).abs() < 1e-5);

        let mut mesh = cube();
        mesh.loop_cut((4, 5), 2, 0.5).expect("two cuts");
        assert_eq!(mesh.vertices.len(), 16);
        assert_eq!(mesh.faces.len(), 14);
        assert!(mesh.is_closed_manifold());

        // Reversed edge direction cuts the same ring.
        let mut mesh = cube();
        mesh.loop_cut((5, 4), 1, 0.5).expect("reversed loop cut");
        assert_eq!(mesh.faces.len(), 10);
        assert!(mesh.is_closed_manifold());

        // Factor measures from the first endpoint given.
        let mut mesh = cube();
        let created = mesh.loop_cut((4, 5), 1, 0.25).expect("offset cut");
        for vertex in created {
            assert_eq!(mesh.vertices[vertex as usize].x, -0.5);
        }
    }

    #[test]
    fn loop_cut_plane_and_open_strip() {
        let mut plane = EditMesh::from_primitive(PrimitiveKind::Plane);
        plane.loop_cut((0, 1), 1, 0.5).expect("plane cut");
        assert_eq!(plane.vertices.len(), 6);
        assert_eq!(plane.faces.len(), 2);
        assert_sane(&plane);

        // Two-quad strip cut through the shared edge: factor
        // measures from the same side in both quads.
        let mut strip = EditMesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(2.0, 1.0, 0.0),
            ],
            vec![vec![0, 1, 4, 3], vec![1, 2, 5, 4]],
        );
        let created = strip.loop_cut((1, 4), 1, 0.25).expect("strip cut");
        assert_eq!(created.len(), 3);
        for vertex in created {
            assert_eq!(strip.vertices[vertex as usize].y, 0.25);
        }
        assert_eq!(strip.faces.len(), 4);
        assert_sane(&strip);
    }

    #[test]
    fn loop_cut_rejects_non_quad_unchanged() {
        let mut cone = EditMesh::from_primitive(PrimitiveKind::Cone);
        let before = cone.clone();
        // Apex-to-base edge borders a triangle.
        assert!(cone.loop_cut((24, 0), 1, 0.5).is_err());
        assert_eq!(cone, before);

        let mut mesh = cube();
        let before = mesh.clone();
        assert!(mesh.loop_cut((4, 5), 0, 0.5).is_err());
        assert!(mesh.loop_cut((4, 5), 1, 0.0).is_err());
        assert!(mesh.loop_cut((4, 5), 1, 1.0).is_err());
        assert_eq!(mesh, before);
    }

    #[test]
    fn merge_center_and_distance() {
        let mut mesh = cube();
        let removed = mesh
            .merge_vertices(&[4, 5, 6, 7], MergeMode::Center)
            .expect("merge top");
        assert_eq!(removed, 3);
        assert_eq!(mesh.vertices.len(), 5);
        assert_eq!(mesh.faces.len(), 5, "pyramid top, quad bottom");
        assert_sane(&mesh);
        assert!(mesh.vertices.contains(&Vec3::new(0.0, 0.0, 1.0)));

        // Extrude by zero, then merge by distance undoes it.
        let mut mesh = cube();
        mesh.extrude_faces(&[0], 0.0).expect("zero extrude");
        let all: Vec<u32> = (0..mesh.vertices.len() as u32).collect();
        let removed = mesh
            .merge_vertices(&all, MergeMode::Distance(0.01))
            .expect("merge coincident");
        assert_eq!(removed, 4);
        assert_eq!(mesh.vertices.len(), 8);
        assert_eq!(mesh.faces.len(), 6);
        assert!(mesh.is_closed_manifold());

        // Nothing within distance: a no-op success.
        let mut mesh = cube();
        let before = mesh.clone();
        assert_eq!(
            mesh.merge_vertices(&[0, 1], MergeMode::Distance(0.1))
                .expect("no-op merge"),
            0
        );
        assert_eq!(mesh, before);
    }

    #[test]
    fn merge_rejects_collapsing_everything_unchanged() {
        let mut mesh = cube();
        let before = mesh.clone();
        let all: Vec<u32> = (0..8).collect();
        assert!(mesh.merge_vertices(&all, MergeMode::Center).is_err());
        assert!(mesh.merge_vertices(&[0], MergeMode::Center).is_err());
        assert!(mesh
            .merge_vertices(&[0, 1], MergeMode::Distance(0.0))
            .is_err());
        assert_eq!(mesh, before);
    }

    #[test]
    fn fill_hole_and_reject_non_loops() {
        let mut mesh = cube();
        mesh.delete_faces(&[0]).expect("delete top");
        assert_eq!(mesh.faces.len(), 5);
        assert_eq!(mesh.boundary_edges().len(), 4);
        let face = mesh
            .fill(&[(4, 5), (5, 7), (7, 6), (6, 4)])
            .expect("fill top");
        assert_eq!(mesh.faces.len(), 6);
        assert!(mesh.is_closed_manifold());
        assert_eq!(mesh.face_normal(face as usize), Vec3::Z);

        let before = mesh.clone();
        // The loop is already filled.
        assert!(mesh.fill(&[(4, 5), (5, 7), (7, 6), (6, 4)]).is_err());
        // Two edges are not a loop; a branch is not a loop.
        assert!(mesh.fill(&[(4, 5), (5, 7)]).is_err());
        assert!(mesh.fill(&[(4, 5), (5, 7), (7, 6), (5, 1)]).is_err());
        assert_eq!(mesh, before);
    }

    #[test]
    fn delete_variants() {
        let mut mesh = cube();
        mesh.delete_edges(&[(4, 5)]).expect("delete edge");
        assert_eq!(mesh.faces.len(), 4, "top and front faces go");
        assert_eq!(mesh.vertices.len(), 8, "vertices stay");

        let mut mesh = cube();
        mesh.delete_vertices(&[7]).expect("delete vertex");
        assert_eq!(mesh.vertices.len(), 7);
        assert_eq!(mesh.faces.len(), 3);
        assert_sane(&mesh);

        let mut mesh = cube();
        let before = mesh.clone();
        assert!(mesh.delete_faces(&[]).is_err());
        assert!(mesh.delete_vertices(&[99]).is_err());
        assert_eq!(mesh, before);
    }

    #[test]
    fn transform_selected_vertices() {
        let mut mesh = cube();
        mesh.move_vertices(&[4, 5, 6, 7], Vec3::new(0.0, 0.0, 1.0))
            .expect("move top");
        assert_eq!(mesh.bounds().unwrap().1.z, 2.0);

        let mut mesh = cube();
        mesh.rotate_vertices(&[4, 5, 6, 7], Vec3::Z, 90.0)
            .expect("rotate top");
        // Vertex 5 (1,-1,1) rotates to (1,1,1) around (0,0,1).
        assert!((mesh.vertices[5] - Vec3::new(1.0, 1.0, 1.0)).length() < 1e-5);

        let mut mesh = cube();
        mesh.scale_vertices(&[4, 5, 6, 7], Vec3::new(0.5, 0.5, 1.0))
            .expect("scale top");
        assert_eq!(mesh.vertices[7], Vec3::new(0.5, 0.5, 1.0));

        let before = mesh.clone();
        assert!(mesh.scale_vertices(&[7], Vec3::new(0.0, 1.0, 1.0)).is_err());
        assert!(mesh.rotate_vertices(&[7], Vec3::ZERO, 10.0).is_err());
        assert!(mesh
            .move_vertices(&[7], Vec3::splat(f32::INFINITY))
            .is_err());
        assert_eq!(mesh, before);
    }

    #[test]
    fn triangulate_and_flat_mesh_data() {
        let mesh = cube();
        assert_eq!(mesh.triangulate().len(), 12);
        let data = mesh.to_mesh_data();
        assert_eq!(data.positions.len(), 24);
        assert_eq!(data.indices.len(), 36);
        for triangle in data.indices.as_chunks::<3>().0 {
            let [a, b, c] = [
                data.positions[triangle[0] as usize],
                data.positions[triangle[1] as usize],
                data.positions[triangle[2] as usize],
            ];
            let geometric = (b - a).cross(c - a);
            assert!(geometric.dot(data.normals[triangle[0] as usize]) > 0.0);
        }
    }

    #[test]
    fn smooth_by_angle_keeps_cube_corners_crisp() {
        let data = cube().to_mesh_data_smooth_by_angle(50.0);
        assert_eq!(data.positions.len(), 24);
        // Every corner normal is exactly its face axis: the
        // 90-degree edges never blend, so no diagonal seam and
        // no rounded-cube shading.
        for normal in &data.normals {
            assert!(
                (normal.abs().element_sum() - 1.0).abs() < 1e-6,
                "corner normal {normal} blended across a sharp edge"
            );
        }
        // Two coplanar quads sharing an edge: the shared
        // corners get the identical smooth normal, so the
        // quad diagonal cannot shade as a seam.
        let plane = EditMesh::new(
            vec![
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(0.0, -1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(-1.0, 1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
            vec![vec![0, 1, 2, 3], vec![1, 4, 5, 2]],
        );
        let data = plane.to_mesh_data_smooth_by_angle(50.0);
        assert!(data.normals.iter().all(|n| *n == Vec3::Z));
    }

    #[test]
    fn smooth_normals_weld_split_seam_vertices() {
        // Two triangles at a shallow angle sharing an edge, but
        // with duplicated seam vertices like an imported GLB:
        // both sides of the seam must get the same normal.
        let a = Vec3::new(0.0, 0.0, 0.0);
        let b = Vec3::new(0.0, 1.0, 0.0);
        let mesh = EditMesh::new(
            vec![
                a,
                b,
                Vec3::new(-1.0, 0.5, 0.2),
                a,
                b,
                Vec3::new(1.0, 0.5, 0.2),
            ],
            vec![vec![0, 1, 2], vec![4, 3, 5]],
        );
        let data = mesh.to_mesh_data_smooth_by_angle(50.0);
        assert_eq!(data.normals[0], data.normals[4], "seam at a");
        assert_eq!(data.normals[1], data.normals[3], "seam at b");
        assert!(data.normals.iter().all(|n| n.length() > 0.99));
    }

    #[test]
    fn smooth_normals_never_zero_for_degenerate_face() {
        let mesh = EditMesh::new(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::ZERO],
            vec![vec![0, 1, 2], vec![0, 3, 1]],
        );
        let data = mesh.to_mesh_data_smooth_by_angle(50.0);
        assert!(
            data.normals.iter().all(|n| n.length() > 0.99),
            "no zero normals: {:?}",
            data.normals
        );
    }

    #[test]
    fn validate_rejects_damage() {
        assert!(EditMesh::new(vec![Vec3::ZERO], vec![vec![0, 1, 2]])
            .validate()
            .is_err());
        assert!(
            EditMesh::new(vec![Vec3::ZERO, Vec3::X, Vec3::Y], vec![vec![0, 1, 1]])
                .validate()
                .is_err()
        );
        assert!(EditMesh::new(
            vec![Vec3::splat(f32::NAN), Vec3::X, Vec3::Y],
            vec![vec![0, 1, 2]]
        )
        .validate()
        .is_err());
        assert!(
            EditMesh::new(vec![Vec3::ZERO, Vec3::X, Vec3::Y], vec![vec![0, 1]])
                .validate()
                .is_err()
        );
    }
    #[test]
    fn loop_cut_cylinder_ring_and_extrude_plane() {
        // Vertical side edge of the cylinder: the ring runs
        // around the 24 side quads.
        let mut cylinder = EditMesh::from_primitive(PrimitiveKind::Cylinder);
        cylinder
            .loop_cut((0, 24), 1, 0.5)
            .expect("cylinder loop cut");
        assert_eq!(cylinder.faces.len(), 26 + 24);
        assert_sane(&cylinder);
        assert!(cylinder.is_closed_manifold());

        // Extruding an open plane face makes an open box shell:
        // cap plus 4 walls, boundary along the original rim.
        let mut plane = EditMesh::from_primitive(PrimitiveKind::Plane);
        plane.extrude_faces(&[0], 0.5).expect("extrude plane");
        assert_eq!(plane.vertices.len(), 8);
        assert_eq!(plane.faces.len(), 5);
        assert_eq!(plane.boundary_edges().len(), 4);
        assert_sane(&plane);
    }

    #[test]
    fn faces_intersect_detects_piercing_only() {
        // Clean cube: no focus face intersects non-adjacent faces.
        let mesh = cube();
        assert!(!mesh.faces_intersect(&[0, 1, 2, 3, 4, 5]));
        // Two crossing quads with no shared vertices.
        let cross = EditMesh::new(
            vec![
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(-1.0, 1.0, 0.0),
                Vec3::new(0.0, -1.0, -1.0),
                Vec3::new(0.0, 1.0, -1.0),
                Vec3::new(0.0, 1.0, 1.0),
                Vec3::new(0.0, -1.0, 1.0),
            ],
            vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]],
        );
        assert!(cross.faces_intersect(&[0]));
        // Extruding a cube face inward through the cube warns.
        let mut inward = cube();
        let top = (0..inward.faces.len())
            .find(|&f| inward.face_centroid(f).z > 0.9)
            .expect("top face") as u32;
        inward.extrude_faces(&[top], -3.0).expect("extrude in");
        let all: Vec<u32> = (0..inward.faces.len() as u32).collect();
        assert!(inward.faces_intersect(&all));
    }
    #[test]
    fn face_materials_survive_operators() {
        // Assign slot 1 to the top face; every operator that
        // splits or extends faces keeps slots aligned.
        let mut mesh = cube();
        mesh.assign_face_material(&[0], 1).expect("assign");
        assert_eq!(mesh.face_materials.len(), 6);
        assert_eq!(mesh.face_material(0), 1);
        // Extrude: cap keeps slot 1, walls inherit it.
        mesh.extrude_faces(&[0], 0.5).expect("extrude");
        assert_eq!(mesh.face_materials.len(), mesh.faces.len());
        assert_eq!(mesh.face_material(0), 1);
        assert!(
            mesh.face_materials[6..].iter().all(|&slot| slot == 1),
            "walls inherit: {:?}",
            mesh.face_materials
        );
        // Inset, loop cut, bevel, delete keep the invariant.
        mesh.inset_faces(&[0], 0.1).expect("inset");
        assert_eq!(mesh.face_materials.len(), mesh.faces.len());
        let edge = mesh.edges()[0];
        let _ = mesh.loop_cut(edge, 1, 0.5);
        assert_eq!(mesh.face_materials.len(), mesh.faces.len());
        mesh.delete_faces(&[0]).expect("delete");
        assert_eq!(mesh.face_materials.len(), mesh.faces.len());
        mesh.validate().expect("still valid");
        // Assigning everything back to 0 collapses to empty.
        let all: Vec<u32> = (0..mesh.faces.len() as u32).collect();
        mesh.assign_face_material(&all, 0).expect("reset");
        assert!(mesh.face_materials.is_empty());
        // to_mesh_data carries per-triangle slots and UVs.
        mesh.assign_face_material(&[0], 2).expect("assign 2");
        let data = mesh.to_mesh_data();
        assert_eq!(data.uvs.len(), data.positions.len());
        assert_eq!(data.triangle_materials.len(), data.indices.len() / 3);
        assert_eq!(data.triangle_material(0), 2);
    }
}
