//! Sculpt brushes over an [`EditMesh`] base cage.
//!
//! Sculpting moves existing vertices only; it never adds or
//! removes topology. Density comes from the mesh the user
//! brings in — a subdivided primitive (Subdivide modifier,
//! applied) or an edited mesh — which is why the editor hints
//! at subdividing a coarse mesh instead of pretending an
//! 8-vertex cube can hold detail. There is no remesh yet: a
//! clean voxel remesh needs a watertight signed-distance field
//! and marching cubes, and a half version would eat thin parts
//! and open shells. That stays a later phase, documented in
//! ROADMAP/ARCHITECTURE, with no fake button in the UI.
//!
//! Brushes act on the base mesh, the same cage edit mode
//! shows. Modifiers evaluate over the sculpted cage and ghost
//! behind it in the viewport, exactly as in edit mode, so a
//! Mirror modifier mirrors the sculpt and a Subdivide modifier
//! smooths it — but the brush radius is in base-mesh units and
//! the ghost is not what the finger touches. Applying the
//! stack bakes the evaluated mesh, after which sculpting acts
//! on that denser mesh directly.
//!
//! A stroke is many dabs. [`SculptStroke`] is built once per
//! stroke: it holds a uniform spatial grid over the vertices
//! (cell = brush radius, so a dab only visits the 27 cells
//! around its center) plus vertex adjacency for the Smooth
//! brush and per-vertex normals. Topology never changes during
//! a stroke, so both stay valid while vertices move; the grid
//! is rebuilt only if the radius grows past the cell size.
//! Undo is the editor's job: snapshot the scene at stroke
//! start, record one history entry at stroke end.

use std::collections::{HashMap, HashSet};

use glam::Vec3;

use crate::edit_mesh::{EditError, EditMesh};

/// Most base-mesh vertices sculpt mode will touch. Sized for
/// the OPPO A3x (Adreno 610): the viewport draws edited meshes
/// flat-shaded with vertices duplicated per face, so a
/// 50,000-vertex quad mesh is roughly 100,000 triangles /
/// 200,000 render vertices before shadow maps, and every dab
/// rebuilds that buffer. Past this, sculpting would stutter
/// and each undo snapshot of the mesh would grow with it.
/// The editor refuses strokes past the cap instead of letting
/// the phone crawl; the evaluated-mesh cap for modifiers
/// (200,000) is separate and unchanged.
pub const MAX_SCULPT_VERTICES: usize = 50_000;

/// Warn in the UI from this many vertices up, so the cap is
/// never a surprise mid-character.
pub const SCULPT_WARN_VERTICES: usize = 40_000;

/// Below this many vertices a brush mostly moves whole faces;
/// the editor suggests subdividing first.
pub const SCULPT_COARSE_VERTICES: usize = 500;

/// The five Phase 4 brushes. Labels are the rail tile text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SculptBrush {
    /// Push vertices along the surface normal at the hit
    /// point (clay build-up; negative strength carves).
    Draw,
    /// Relax each vertex toward the average of its edge
    /// neighbours (Laplacian smoothing).
    Smooth,
    /// Push each vertex along its own vertex normal, so the
    /// region swells instead of translating.
    Inflate,
    /// Pull vertices toward the plane through the hit point
    /// with the hit normal.
    Flatten,
    /// Pull vertices toward the hit point, sharpening a
    /// ridge or closing a gap.
    Pinch,
}

impl SculptBrush {
    pub const ALL: [Self; 5] = [
        Self::Draw,
        Self::Smooth,
        Self::Inflate,
        Self::Flatten,
        Self::Pinch,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Draw => "Draw",
            Self::Smooth => "Smooth",
            Self::Inflate => "Inflate",
            Self::Flatten => "Flatten",
            Self::Pinch => "Pinch",
        }
    }
}

/// Mirror toggles for a dab, one per local axis. Symmetry is
/// in object-local space across the plane through the origin
/// (the same planes the Mirror modifier uses), so it follows
/// the object's transform and parenting. Every combination is
/// applied: X+Y mirrors a dab to four places, X+Y+Z to eight.
/// A vertex reached by two mirrored dabs moves once, by the
/// stronger falloff, never twice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SculptSymmetry {
    pub x: bool,
    pub y: bool,
    pub z: bool,
}

impl SculptSymmetry {
    pub fn any(self) -> bool {
        self.x || self.y || self.z
    }

    /// Every mirrored copy of a dab center/normal pair,
    /// including the original first.
    fn mirrored(self, center: Vec3, normal: Vec3) -> Vec<(Vec3, Vec3)> {
        let mut out = vec![(center, normal)];
        for (enabled, axis) in [(self.x, 0), (self.y, 1), (self.z, 2)] {
            if !enabled {
                continue;
            }
            let reflected: Vec<(Vec3, Vec3)> = out
                .iter()
                .map(|&(c, n)| (reflect(c, axis), reflect(n, axis)))
                .collect();
            out.extend(reflected);
        }
        out
    }
}

fn reflect(v: Vec3, axis: usize) -> Vec3 {
    match axis {
        0 => Vec3::new(-v.x, v.y, v.z),
        1 => Vec3::new(v.x, -v.y, v.z),
        _ => Vec3::new(v.x, v.y, -v.z),
    }
}

/// Smooth falloff weight for a vertex `distance` from the dab
/// center: 1 at the center, 0 at (and past) the radius, with
/// zero slope at both ends (smoothstep), so strokes have no
/// hard rim and overlapping dabs blend.
pub fn falloff(distance: f32, radius: f32) -> f32 {
    if radius <= 0.0 || distance >= radius {
        return 0.0;
    }
    let t = (1.0 - distance / radius).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Why a mesh cannot be sculpted, or `None` when it can. The
/// editor shows this text and refuses the stroke; the mesh is
/// never partially sculpted past the cap.
pub fn sculpt_refusal(vertex_count: usize) -> Option<String> {
    if vertex_count > MAX_SCULPT_VERTICES {
        Some(format!(
            "{vertex_count} vertices is past the {MAX_SCULPT_VERTICES} sculpt cap for phone GPUs — \
             sculpt a lower-density mesh (fewer Subdivide levels, applied) or split the model"
        ))
    } else {
        None
    }
}

/// Density hint for the sculpt strip: coarse meshes want a
/// subdivide first, near-cap meshes get a warning. `None` in
/// the comfortable middle.
pub fn sculpt_density_hint(vertex_count: usize) -> Option<String> {
    if vertex_count > MAX_SCULPT_VERTICES {
        sculpt_refusal(vertex_count)
    } else if vertex_count >= SCULPT_WARN_VERTICES {
        Some(format!(
            "{vertex_count} / {MAX_SCULPT_VERTICES} vertices — near the sculpt cap, strokes may slow down"
        ))
    } else if vertex_count < SCULPT_COARSE_VERTICES {
        Some(format!(
            "{vertex_count} vertices is coarse for sculpting — add a Subdivide modifier in Mods and Apply it for smoother clay"
        ))
    } else {
        None
    }
}

/// One ray hit on the sculpt cage, in mesh-local space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SculptHit {
    pub point: Vec3,
    /// Face normal at the hit (unit, outward for a correctly
    /// wound face). Draw/Flatten use it as the brush axis.
    pub normal: Vec3,
    pub face: u32,
    /// Distance along the ray direction (the direction need
    /// not be normalized; the editor passes a local-space ray
    /// whose length carries the object scale).
    pub distance: f32,
}

/// Nearest surface point under a local-space ray, fan
/// triangulated the same way the renderer draws the mesh.
/// Double-sided like edit-mode picking, so a plane sculpts
/// from behind too; the returned normal is the face's own
/// normal either way, so Draw on a back face pushes along
/// +normal (away from the viewer) — orbit to the front to
/// build outward. A spatial grid over faces would speed this
/// up on huge meshes; at the 50,000-vertex cap a linear scan
/// is one pass over ~50,000 faces per dab, which the editor
/// throttles by dab spacing, and it keeps the hit exact.
pub fn raycast_mesh(mesh: &EditMesh, origin: Vec3, dir: Vec3) -> Option<SculptHit> {
    let mut best: Option<(f32, u32)> = None;
    for (index, corners) in mesh.faces.iter().enumerate() {
        if corners.len() < 3 {
            continue;
        }
        for i in 1..corners.len() - 1 {
            let a = mesh.vertices[corners[0] as usize];
            let b = mesh.vertices[corners[i] as usize];
            let c = mesh.vertices[corners[i + 1] as usize];
            if let Some(t) = ray_triangle(origin, dir, a, b, c) {
                if best.is_none_or(|(best_t, _)| t < best_t) {
                    best = Some((t, index as u32));
                }
            }
        }
    }
    best.map(|(distance, face)| SculptHit {
        point: origin + dir * distance,
        normal: mesh.face_normal(face as usize),
        face,
        distance,
    })
}

/// Möller–Trumbore, double-sided. Returns the distance along
/// `dir`, which need not be normalized.
fn ray_triangle(origin: Vec3, dir: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let edge1 = b - a;
    let edge2 = c - a;
    let p = dir.cross(edge2);
    let determinant = edge1.dot(p);
    if determinant.abs() < 1e-9 {
        return None;
    }
    let inverse = 1.0 / determinant;
    let t_vec = origin - a;
    let u = t_vec.dot(p) * inverse;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = t_vec.cross(edge1);
    let v = dir.dot(q) * inverse;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = edge2.dot(q) * inverse;
    if t > 1e-6 {
        Some(t)
    } else {
        None
    }
}

/// Uniform grid over vertex positions for dab lookups. Cell
/// size equals the brush radius the stroke started with, so a
/// dab visits at most the 27 neighbouring cells. Positions
/// are read live from the mesh at query time (vertices move
/// during a stroke); a vertex that drifts across a cell
/// boundary mid-stroke can be missed by one dab and caught by
/// the next, which is invisible at dab spacing — rebuilding
/// the grid per dab would cost more than it saves.
struct SpatialGrid {
    cell_size: f32,
    cells: HashMap<(i32, i32, i32), Vec<u32>>,
}

impl SpatialGrid {
    fn build(vertices: &[Vec3], cell_size: f32) -> Self {
        let cell_size = cell_size.max(1e-4);
        let mut cells: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
        for (index, vertex) in vertices.iter().enumerate() {
            cells
                .entry(Self::cell_of(*vertex, cell_size))
                .or_default()
                .push(index as u32);
        }
        Self { cell_size, cells }
    }

    fn cell_of(point: Vec3, cell_size: f32) -> (i32, i32, i32) {
        (
            (point.x / cell_size).floor() as i32,
            (point.y / cell_size).floor() as i32,
            (point.z / cell_size).floor() as i32,
        )
    }

    /// Vertex indices within `radius` of `center` (exact
    /// distance check against live positions), each with its
    /// distance. Requires `radius <= cell_size` for the
    /// 27-cell neighbourhood to be complete; the caller
    /// rebuilds when the radius outgrows the cell.
    fn query(&self, vertices: &[Vec3], center: Vec3, radius: f32, out: &mut Vec<(u32, f32)>) {
        let (cx, cy, cz) = Self::cell_of(center, self.cell_size);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(indices) = self.cells.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &index in indices {
                            let distance = (vertices[index as usize] - center).length();
                            if distance < radius {
                                out.push((index, distance));
                            }
                        }
                    }
                }
            }
        }
    }
}

/// One dab: everything the editor's brush settings and the
/// ray hit decide, bundled so a stroke applies a plain value.
/// `radius` is in mesh-local units, `strength` in -1..=1
/// (the editor's slider is 0..=1; negative Draw / Inflate
/// carve inward, the other brushes clamp the sign away).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SculptDab {
    pub brush: SculptBrush,
    pub center: Vec3,
    /// Surface normal at the hit point (Draw/Flatten axis).
    pub normal: Vec3,
    pub radius: f32,
    pub strength: f32,
    pub symmetry: SculptSymmetry,
}

/// Per-stroke sculpt state: spatial grid plus adjacency,
/// built once when the finger lands. See the module docs.
pub struct SculptStroke {
    grid: SpatialGrid,
    /// Edge neighbours per vertex, for Smooth.
    neighbours: Vec<Vec<u32>>,
    /// Faces touching each vertex, for vertex normals.
    vertex_faces: Vec<Vec<u32>>,
    vertex_count: usize,
}

impl SculptStroke {
    /// Build the stroke state for `mesh` at brush `radius`.
    /// Refuses past [`MAX_SCULPT_VERTICES`] before allocating
    /// anything, so an over-cap mesh costs no memory.
    pub fn new(mesh: &EditMesh, radius: f32) -> Result<Self, EditError> {
        if let Some(refusal) = sculpt_refusal(mesh.vertices.len()) {
            return Err(EditError::Unsupported(refusal));
        }
        let mut neighbours: Vec<HashSet<u32>> = vec![HashSet::new(); mesh.vertices.len()];
        let mut vertex_faces: Vec<Vec<u32>> = vec![Vec::new(); mesh.vertices.len()];
        for (face_index, face) in mesh.faces.iter().enumerate() {
            for i in 0..face.len() {
                let a = face[i];
                let b = face[(i + 1) % face.len()];
                if (a as usize) < mesh.vertices.len() && (b as usize) < mesh.vertices.len() {
                    neighbours[a as usize].insert(b);
                    neighbours[b as usize].insert(a);
                }
            }
            for &vertex in face {
                if (vertex as usize) < mesh.vertices.len() {
                    vertex_faces[vertex as usize].push(face_index as u32);
                }
            }
        }
        Ok(Self {
            grid: SpatialGrid::build(&mesh.vertices, radius),
            neighbours: neighbours
                .into_iter()
                .map(|set| set.into_iter().collect())
                .collect(),
            vertex_faces,
            vertex_count: mesh.vertices.len(),
        })
    }

    /// Area-weighted normal of one vertex from its touching
    /// faces, read from live positions.
    fn vertex_normal(&self, mesh: &EditMesh, vertex: u32) -> Vec3 {
        let mut normal = Vec3::ZERO;
        for &face in &self.vertex_faces[vertex as usize] {
            let corners = &mesh.faces[face as usize];
            // Newell, same as EditMesh::face_normal but summed
            // un-normalized so big faces weigh more.
            for i in 0..corners.len() {
                let p = mesh.vertices[corners[i] as usize];
                let q = mesh.vertices[corners[(i + 1) % corners.len()] as usize];
                normal.x += (p.y - q.y) * (p.z + q.z);
                normal.y += (p.z - q.z) * (p.x + q.x);
                normal.z += (p.x - q.x) * (p.y + q.y);
            }
        }
        normal.normalize_or_zero()
    }

    /// Apply one dab. Returns how many vertices moved. All
    /// displacement is computed from positions at dab start
    /// and applied at once, so a dab never feeds on itself
    /// and symmetry copies cannot double-move a vertex: the
    /// strongest falloff wins.
    pub fn dab(&mut self, mesh: &mut EditMesh, dab: SculptDab) -> Result<usize, EditError> {
        let SculptDab {
            brush,
            center,
            normal,
            radius,
            strength,
            symmetry,
        } = dab;
        if mesh.vertices.len() != self.vertex_count {
            return Err(EditError::Unsupported(
                "sculpt stroke mesh changed size mid-stroke".to_string(),
            ));
        }
        if let Some(refusal) = sculpt_refusal(mesh.vertices.len()) {
            return Err(EditError::Unsupported(refusal));
        }
        if !center.is_finite() || !normal.is_finite() || !radius.is_finite() || radius <= 0.0 {
            return Err(EditError::InvalidParameter(
                "brush center, normal, and radius must be finite with radius above zero"
                    .to_string(),
            ));
        }
        if !strength.is_finite() || strength == 0.0 {
            return Ok(0);
        }
        let strength = strength.clamp(-1.0, 1.0);
        if radius > self.grid.cell_size {
            self.grid = SpatialGrid::build(&mesh.vertices, radius);
        }
        let normal = normal.normalize_or_zero();
        if normal == Vec3::ZERO && matches!(brush, SculptBrush::Draw | SculptBrush::Flatten) {
            return Ok(0);
        }

        // Gather affected vertices per mirrored dab center,
        // keeping the strongest (center, normal, weight) per
        // vertex so overlaps move a vertex once.
        let mut best: HashMap<u32, (Vec3, Vec3, f32)> = HashMap::new();
        let mut found: Vec<(u32, f32)> = Vec::new();
        for (dab_center, dab_normal) in symmetry.mirrored(center, normal) {
            found.clear();
            self.grid
                .query(&mesh.vertices, dab_center, radius, &mut found);
            for &(index, distance) in &found {
                let weight = falloff(distance, radius);
                if weight <= 0.0 {
                    continue;
                }
                let entry = best.entry(index).or_insert((dab_center, dab_normal, 0.0));
                if weight > entry.2 {
                    *entry = (dab_center, dab_normal, weight);
                }
            }
        }
        if best.is_empty() {
            return Ok(0);
        }

        // Compute every displacement from dab-start positions,
        // then apply at once: Smooth reads neighbour positions
        // and Inflate reads face normals, and neither may see
        // a half-moved dab. Only affected vertices and their
        // neighbours are snapshotted, not the whole mesh.
        let mut start: HashMap<u32, Vec3> = HashMap::new();
        for &index in best.keys() {
            start.insert(index, mesh.vertices[index as usize]);
            for &neighbour in &self.neighbours[index as usize] {
                start
                    .entry(neighbour)
                    .or_insert(mesh.vertices[neighbour as usize]);
            }
        }
        let mut displacements: Vec<(u32, Vec3)> = Vec::with_capacity(best.len());
        for (index, (dab_center, dab_normal, weight)) in best {
            let position = start[&index];
            let displacement = match brush {
                // Clay build-up per dab is a fraction of the
                // radius; dabs overlap along a stroke, so the
                // surface grows smoothly instead of stepping.
                SculptBrush::Draw => dab_normal * (strength * radius * 0.35 * weight),
                SculptBrush::Inflate => {
                    self.vertex_normal(mesh, index) * (strength * radius * 0.35 * weight)
                }
                SculptBrush::Smooth => {
                    let neighbours = &self.neighbours[index as usize];
                    if neighbours.is_empty() {
                        Vec3::ZERO
                    } else {
                        let average = neighbours.iter().map(|n| start[n]).sum::<Vec3>()
                            / neighbours.len() as f32;
                        (average - position) * (strength.abs() * weight * 0.5).min(1.0)
                    }
                }
                SculptBrush::Flatten => {
                    let plane_distance = (position - dab_center).dot(dab_normal);
                    dab_normal * (-plane_distance * (strength.abs() * weight).min(1.0))
                }
                SculptBrush::Pinch => {
                    (dab_center - position) * (strength.abs() * weight * 0.35).min(1.0)
                }
            };
            if displacement != Vec3::ZERO && displacement.is_finite() {
                displacements.push((index, displacement));
            }
        }
        let moved = displacements.len();
        for (index, displacement) in displacements {
            mesh.vertices[index as usize] += displacement;
        }
        Ok(moved)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::PrimitiveKind;

    /// Flat grid in the XY plane, `n` x `n` vertices spaced
    /// `spacing` apart, centred on the origin, facing +Z.
    fn grid_mesh(n: usize, spacing: f32) -> EditMesh {
        let mut vertices = Vec::new();
        for y in 0..n {
            for x in 0..n {
                vertices.push(Vec3::new(
                    (x as f32 - (n - 1) as f32 / 2.0) * spacing,
                    (y as f32 - (n - 1) as f32 / 2.0) * spacing,
                    0.0,
                ));
            }
        }
        let mut faces = Vec::new();
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let a = (y * n + x) as u32;
                faces.push(vec![a, a + 1, a + 1 + n as u32, a + n as u32]);
            }
        }
        EditMesh::new(vertices, faces)
    }

    fn dab(
        mesh: &mut EditMesh,
        brush: SculptBrush,
        center: Vec3,
        radius: f32,
        strength: f32,
    ) -> usize {
        let mut stroke = SculptStroke::new(mesh, radius).expect("stroke builds");
        stroke
            .dab(
                mesh,
                SculptDab {
                    brush,
                    center,
                    normal: Vec3::Z,
                    radius,
                    strength,
                    symmetry: SculptSymmetry::default(),
                },
            )
            .expect("dab applies")
    }

    #[test]
    fn falloff_is_smooth_and_bounded() {
        assert_eq!(falloff(0.0, 1.0), 1.0);
        assert_eq!(falloff(1.0, 1.0), 0.0);
        assert_eq!(falloff(2.0, 1.0), 0.0);
        let mid = falloff(0.5, 1.0);
        assert!((mid - 0.5).abs() < 1e-6, "smoothstep midpoint {mid}");
        // Monotonic, no rim step.
        let mut previous = 1.0;
        for step in 1..=10 {
            let weight = falloff(step as f32 / 10.0, 1.0);
            assert!(weight < previous, "falloff must decrease");
            previous = weight;
        }
    }

    #[test]
    fn draw_displaces_along_normal_with_falloff() {
        let mut mesh = grid_mesh(9, 0.25);
        let center_index = 4 * 9 + 4;
        let moved = dab(&mut mesh, SculptBrush::Draw, Vec3::ZERO, 0.6, 1.0);
        assert!(moved > 1, "dab moves a neighbourhood, got {moved}");
        let peak = mesh.vertices[center_index].z;
        assert!(peak > 0.15, "center rises along +Z, got {peak}");
        // Falloff: a vertex near the rim rises less, one
        // outside the radius does not move at all.
        let rim = mesh.vertices[4 * 9 + 6].z;
        assert!(rim > 0.0 && rim < peak, "rim {rim} below peak {peak}");
        assert_eq!(mesh.vertices[0].z, 0.0, "outside radius untouched");
        // Draw is along the normal only: no sideways drift.
        assert_eq!(mesh.vertices[center_index].x, 0.0);
        assert_eq!(mesh.vertices[center_index].y, 0.0);
    }

    #[test]
    fn draw_negative_strength_carves() {
        let mut mesh = grid_mesh(9, 0.25);
        dab(&mut mesh, SculptBrush::Draw, Vec3::ZERO, 0.6, -1.0);
        assert!(mesh.vertices[4 * 9 + 4].z < -0.15);
    }

    #[test]
    fn smooth_reduces_variance() {
        let mut mesh = grid_mesh(9, 0.25);
        // One spike in the middle.
        mesh.vertices[4 * 9 + 4].z = 1.0;
        // Roughness = squared height step across every edge.
        // (Plain height variance is the wrong metric here:
        // smoothing spreads the spike into its neighbours, so
        // more vertices sit above the mean even as the surface
        // gets visibly smoother.)
        let roughness = |mesh: &EditMesh| {
            mesh.edges()
                .iter()
                .map(|&(a, b)| (mesh.vertices[a as usize].z - mesh.vertices[b as usize].z).powi(2))
                .sum::<f32>()
        };
        let before = roughness(&mesh);
        for _ in 0..12 {
            dab(&mut mesh, SculptBrush::Smooth, Vec3::ZERO, 1.2, 1.0);
        }
        let after = roughness(&mesh);
        assert!(
            after < before * 0.25,
            "smooth cuts roughness {before} -> {after}"
        );
        assert!(mesh.vertices[4 * 9 + 4].z < 0.5, "spike relaxed");
    }

    #[test]
    fn inflate_expands_along_vertex_normals() {
        let mut mesh = EditMesh::from_primitive(PrimitiveKind::Sphere);
        let radius_before: Vec<f32> = mesh.vertices.iter().map(|v| v.length()).collect();
        // Dab on the +X surface; vertices there move outward
        // along their own normals, not all along +X.
        dab(&mut mesh, SculptBrush::Inflate, Vec3::X, 0.7, 1.0);
        let mut expanded = 0;
        for (vertex, before) in mesh.vertices.iter().zip(&radius_before) {
            if vertex.length() > before + 1e-4 {
                expanded += 1;
            }
            assert!(
                vertex.length() >= before - 1e-4,
                "inflate never pulls inward"
            );
        }
        assert!(expanded > 3, "a patch expands, got {expanded}");
    }

    #[test]
    fn flatten_makes_region_planar() {
        let mut mesh = grid_mesh(9, 0.25);
        // Bumpy surface.
        for (index, vertex) in mesh.vertices.iter_mut().enumerate() {
            vertex.z = ((index * 37) % 5) as f32 * 0.1;
        }
        for _ in 0..8 {
            dab(
                &mut mesh,
                SculptBrush::Flatten,
                Vec3::new(0.0, 0.0, 0.2),
                0.7,
                1.0,
            );
        }
        // Vertices well inside the radius sit on the z=0.2
        // plane; corners outside keep their bumps.
        for y in 3..=5 {
            for x in 3..=5 {
                let z = mesh.vertices[y * 9 + x].z;
                assert!((z - 0.2).abs() < 0.02, "flattened z {z} at {x},{y}");
            }
        }
    }

    #[test]
    fn pinch_contracts_toward_center() {
        let mut mesh = grid_mesh(9, 0.25);
        let before: Vec<f32> = mesh.vertices.iter().map(|v| v.length()).collect();
        dab(&mut mesh, SculptBrush::Pinch, Vec3::ZERO, 0.8, 1.0);
        let mut contracted = 0;
        for (vertex, before) in mesh.vertices.iter().zip(&before) {
            if *before > 0.1 && *before < 0.8 {
                assert!(
                    vertex.length() < *before,
                    "pinch pulls toward center: {} !< {before}",
                    vertex.length()
                );
                contracted += 1;
            }
        }
        assert!(contracted > 8, "a ring contracts, got {contracted}");
    }

    #[test]
    fn symmetry_mirrors_displacement() {
        let mut mesh = grid_mesh(11, 0.25);
        let mut stroke = SculptStroke::new(&mesh, 0.5).expect("stroke builds");
        stroke
            .dab(
                &mut mesh,
                SculptDab {
                    brush: SculptBrush::Draw,
                    center: Vec3::new(0.75, 0.0, 0.0),
                    normal: Vec3::Z,
                    radius: 0.5,
                    strength: 1.0,
                    symmetry: SculptSymmetry {
                        x: true,
                        y: false,
                        z: false,
                    },
                },
            )
            .expect("dab applies");
        // Mirror pairs across x=0 rise by the same amount.
        for y in 0..11 {
            for x in 0..11 {
                let a = mesh.vertices[y * 11 + x].z;
                let b = mesh.vertices[y * 11 + (10 - x)].z;
                assert!((a - b).abs() < 1e-6, "mirror pair {x},{y}: {a} vs {b}");
            }
        }
        assert!(mesh.vertices[5 * 11 + 8].z > 0.1, "dab side rose");
        assert!(mesh.vertices[5 * 11 + 2].z > 0.1, "mirrored side rose");
    }

    #[test]
    fn symmetry_overlap_moves_vertex_once() {
        // Dab centered on the mirror plane: the mirrored copy
        // is the same dab, so displacement equals the
        // no-symmetry displacement, never double.
        let mut plain = grid_mesh(9, 0.25);
        dab(&mut plain, SculptBrush::Draw, Vec3::ZERO, 0.6, 1.0);
        let mut mirrored = grid_mesh(9, 0.25);
        let mut stroke = SculptStroke::new(&mirrored, 0.6).expect("stroke builds");
        stroke
            .dab(
                &mut mirrored,
                SculptDab {
                    brush: SculptBrush::Draw,
                    center: Vec3::ZERO,
                    normal: Vec3::Z,
                    radius: 0.6,
                    strength: 1.0,
                    symmetry: SculptSymmetry {
                        x: true,
                        y: true,
                        z: true,
                    },
                },
            )
            .expect("dab applies");
        assert_eq!(plain.vertices, mirrored.vertices);
    }

    #[test]
    fn cap_refuses_past_limit_and_hints() {
        let over = EditMesh::new(vec![Vec3::ZERO; MAX_SCULPT_VERTICES + 1], Vec::new());
        let refusal = SculptStroke::new(&over, 0.5)
            .err()
            .expect("over cap refuses");
        assert!(refusal.to_string().contains("sculpt cap"), "{refusal}");
        assert!(
            sculpt_refusal(MAX_SCULPT_VERTICES).is_none(),
            "at cap is allowed"
        );
        assert!(sculpt_refusal(MAX_SCULPT_VERTICES + 1).is_some());
        // Hints: coarse suggests subdivide, near-cap warns,
        // comfortable middle is silent.
        let coarse = sculpt_density_hint(8).expect("cube is coarse");
        assert!(coarse.contains("Subdivide"), "{coarse}");
        let near = sculpt_density_hint(SCULPT_WARN_VERTICES).expect("near cap warns");
        assert!(near.contains("near the sculpt cap"), "{near}");
        assert!(sculpt_density_hint(5_000).is_none());
    }

    #[test]
    fn raycast_hits_surface_with_normal() {
        let mesh = EditMesh::from_primitive(PrimitiveKind::Cube);
        let hit = raycast_mesh(&mesh, Vec3::new(0.25, -0.25, 5.0), Vec3::NEG_Z)
            .expect("ray hits cube top");
        assert!((hit.point.z - 1.0).abs() < 1e-5, "hit on top face {hit:?}");
        assert!(hit.normal.z > 0.99, "top normal {hit:?}");
        assert!(
            raycast_mesh(&mesh, Vec3::new(5.0, 5.0, 5.0), Vec3::NEG_Z).is_none(),
            "ray beside the cube misses"
        );
    }

    #[test]
    fn sculpted_mesh_round_trips_through_aforge() {
        // Sculpting writes the edited-mesh path that already
        // exists: no sculpt fields of its own in the format.
        use crate::camera::OrbitCamera;
        use crate::project::{load_json, save_json};
        use crate::scene::{ObjectId, Scene};

        let mut scene = Scene::starter();
        // Sphere converted to an edited mesh, then sculpted.
        scene.get_mut(ObjectId(0)).unwrap().kind =
            crate::scene::ObjectKind::Mesh(PrimitiveKind::Sphere);
        let mesh = scene.ensure_editable(ObjectId(0)).expect("sphere editable");
        let mut stroke = SculptStroke::new(mesh, 0.6).expect("stroke builds");
        stroke
            .dab(
                mesh,
                SculptDab {
                    brush: SculptBrush::Draw,
                    center: Vec3::X,
                    normal: Vec3::X,
                    radius: 0.6,
                    strength: 1.0,
                    symmetry: SculptSymmetry {
                        x: true,
                        y: false,
                        z: false,
                    },
                },
            )
            .expect("dab applies");
        let want = scene.get(ObjectId(0)).unwrap().edited_mesh.clone();
        let text = save_json("Sculpted", &scene, &OrbitCamera::starter()).expect("saves");
        assert!(
            text.contains(r#""version": 6"#),
            "current version: {text:.80}"
        );
        let (_, loaded, _) = load_json(&text).expect("loads");
        assert_eq!(
            loaded.get(ObjectId(0)).unwrap().edited_mesh,
            want,
            "sculpted vertices survive save/load exactly"
        );
    }

    #[test]
    fn stroke_undo_restores_exact_mesh() {
        // The editor contract: snapshot at stroke start, one
        // history entry at stroke end, undo restores the exact
        // pre-stroke vertices (not an approximation).
        use crate::history::History;
        use crate::scene::{ObjectId, Scene};

        let mut scene = Scene::starter();
        scene.ensure_editable(ObjectId(0)).expect("cube editable");
        let before = scene.clone();
        let original = scene.get(ObjectId(0)).unwrap().edited_mesh.clone();
        let mesh = scene.ensure_editable(ObjectId(0)).expect("still editable");
        let mut stroke = SculptStroke::new(mesh, 1.5).expect("stroke builds");
        for step in 0..5 {
            stroke
                .dab(
                    mesh,
                    SculptDab {
                        brush: SculptBrush::Draw,
                        center: Vec3::new(0.2 * step as f32, 0.0, 1.0),
                        normal: Vec3::Z,
                        radius: 1.5,
                        strength: 1.0,
                        symmetry: SculptSymmetry::default(),
                    },
                )
                .expect("dab applies");
        }
        assert_ne!(
            scene.get(ObjectId(0)).unwrap().edited_mesh,
            original,
            "stroke changed the mesh"
        );
        let mut history = History::new();
        history.record("Sculpt Draw", before, scene.clone());
        let label = history.undo(&mut scene).expect("undo available");
        assert_eq!(label, "Sculpt Draw");
        assert_eq!(
            scene.get(ObjectId(0)).unwrap().edited_mesh,
            original,
            "undo restores the exact pre-stroke mesh"
        );
        history.redo(&mut scene).expect("redo available");
        assert_ne!(scene.get(ObjectId(0)).unwrap().edited_mesh, original);
    }

    #[test]
    fn stroke_grid_finds_vertices_at_radius() {
        // A dab whose radius grows past the stroke's starting
        // cell rebuilds the grid instead of missing vertices.
        let mut mesh = grid_mesh(21, 0.25);
        let mut stroke = SculptStroke::new(&mesh, 0.3).expect("stroke builds");
        let moved = stroke
            .dab(
                &mut mesh,
                SculptDab {
                    brush: SculptBrush::Draw,
                    center: Vec3::ZERO,
                    normal: Vec3::Z,
                    radius: 1.2,
                    strength: 1.0,
                    symmetry: SculptSymmetry::default(),
                },
            )
            .expect("dab applies");
        assert!(moved > 40, "wide dab moves a wide patch, got {moved}");
    }
}
