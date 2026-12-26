//! UV unwrapping (Phase 7 core): seam marking, smart
//! (angle-clustered) unwrap, and island packing into the
//! `0..1` square.
//!
//! UVs are stored per face corner ([`UvMap`]), parallel to
//! [`EditMesh::faces`]: corner `i` of face `f` is
//! `corners[f][i]`, the same order
//! [`EditMesh::to_mesh_data`] emits render vertices in, so
//! integration can hand the map straight to the renderer or
//! an exporter. Per-corner storage is what lets one mesh
//! vertex carry different UVs on different faces — the
//! whole point of a seam. (The Phase 3 box projection in
//! [`crate::mesh::box_uv`] stays as the no-authoring
//! fallback; this module is the authored unwrap.)
//!
//! Two ways to cut a mesh into islands:
//!
//! - [`smart_unwrap`]: faces whose normals meet at more
//!   than `angle_degrees` are split apart, and an island
//!   also stops growing once a face bends past the limit
//!   from the island's seed face (the reference editor's
//!   Smart UV Project idea). A cube at the default 66°
//!   becomes six islands; a cylinder's side band becomes a
//!   few arc islands and its caps split off. The growth
//!   limit matters: pairwise angles alone would keep a
//!   whole cylinder band as one island whose average
//!   normal is zero and which no plane can project.
//! - [`unwrap_with_seams`]: split only along author-marked
//!   [`SeamEdges`], however sharp the surface is.
//!
//! Each island is then projected flat along its average
//! normal and all islands are packed into `0..1` with one
//! shared scale, so texel density is uniform across the
//! mesh. Packing is shelf packing (islands sorted by
//! height, rows filled left to right) with a binary search
//! for the largest scale that fits; it is deterministic —
//! same mesh and settings, same layout, on every device.
//!
//! Honest limits: planar projection per island is not a
//! conformal unwrap (no LSCM/ABF). A curved island — a
//! sphere band kept whole by a wide angle — stretches
//! toward its rim, exactly like Smart UV Project does at
//! wide angles; the fix offered here is a smaller angle or
//! authored seams, not hidden math. Concave islands pack by
//! bounding box, so some UV space is wasted. UV space
//! follows the glTF convention already used by
//! [`crate::mesh::box_uv`]: `(0, 0)` is the image top-left
//! and `v` grows downward.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::edit_mesh::EditMesh;

/// Most faces one unwrap will process. Matches the geometry
/// graph's face cap: a mesh past it cannot be evaluated or
/// drawn on the phone anyway, and island adjacency is
/// O(faces) memory.
pub const MAX_UV_FACES: usize = 200_000;

/// Per-face-corner UVs, parallel to [`EditMesh::faces`]:
/// `corners[face][corner]` is the UV of that face's corner
/// vertex. Values are in `0..1` for maps this module
/// produces; hand-authored maps may tile outside it (the
/// sampler wraps), so [`UvMap::validate`] only checks shape
/// and finiteness.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UvMap {
    pub corners: Vec<Vec<[f32; 2]>>,
}

impl UvMap {
    pub fn new(corners: Vec<Vec<[f32; 2]>>) -> Self {
        Self { corners }
    }

    /// UV of one face corner, `(0, 0)` when out of range —
    /// the same missing-data convention as
    /// [`crate::mesh::MeshData::uv`].
    pub fn corner(&self, face: usize, corner: usize) -> [f32; 2] {
        self.corners
            .get(face)
            .and_then(|face| face.get(corner))
            .copied()
            .unwrap_or([0.0, 0.0])
    }

    /// Shape check against a mesh: one corner list per
    /// face, one UV per corner, all finite.
    pub fn validate(&self, mesh: &EditMesh) -> Result<(), String> {
        if self.corners.len() != mesh.faces.len() {
            return Err(format!(
                "uv map has {} faces, mesh has {}",
                self.corners.len(),
                mesh.faces.len()
            ));
        }
        for (face, (uvs, corners)) in self.corners.iter().zip(&mesh.faces).enumerate() {
            if uvs.len() != corners.len() {
                return Err(format!(
                    "uv map face {face} has {} corners, mesh face has {}",
                    uvs.len(),
                    corners.len()
                ));
            }
            if uvs.iter().flatten().any(|v| !v.is_finite()) {
                return Err(format!("uv map face {face} has a non-finite uv"));
            }
        }
        Ok(())
    }
}

/// Author-marked seam edges: undirected vertex pairs,
/// stored normalized (`min, max`) in a sorted set so the
/// data is deterministic and cheap to compare in undo
/// snapshots. Marking an edge tells
/// [`unwrap_with_seams`] to cut the surface there; the
/// editor draws them from [`SeamEdges::iter`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeamEdges {
    edges: BTreeSet<(u32, u32)>,
}

impl SeamEdges {
    pub fn new() -> Self {
        Self::default()
    }

    /// Build from pairs in any order; duplicates and
    /// reversed duplicates collapse. Self-pairs `(a, a)` are
    /// dropped — they are not edges.
    pub fn from_edges(edges: impl IntoIterator<Item = (u32, u32)>) -> Self {
        let mut seams = Self::new();
        for (a, b) in edges {
            seams.mark(a, b);
        }
        seams
    }

    fn normalized(a: u32, b: u32) -> (u32, u32) {
        (a.min(b), a.max(b))
    }

    /// Mark an edge as a seam. Returns true when it was not
    /// already marked. Marking does not check the edge
    /// exists in a mesh — [`SeamEdges::validate`] does that,
    /// so the editor can mark first and validate on unwrap.
    pub fn mark(&mut self, a: u32, b: u32) -> bool {
        if a == b {
            return false;
        }
        self.edges.insert(Self::normalized(a, b))
    }

    /// Unmark an edge. Returns true when it was marked.
    pub fn unmark(&mut self, a: u32, b: u32) -> bool {
        self.edges.remove(&Self::normalized(a, b))
    }

    /// Toggle an edge; returns its new marked state.
    pub fn toggle(&mut self, a: u32, b: u32) -> bool {
        if self.contains(a, b) {
            self.unmark(a, b);
            false
        } else {
            self.mark(a, b)
        }
    }

    pub fn contains(&self, a: u32, b: u32) -> bool {
        a != b && self.edges.contains(&Self::normalized(a, b))
    }

    pub fn len(&self) -> usize {
        self.edges.len()
    }

    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    pub fn clear(&mut self) {
        self.edges.clear();
    }

    /// Marked edges in sorted `(min, max)` order.
    pub fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.edges.iter().copied()
    }

    /// Every marked edge must exist in the mesh. A seam
    /// left over from a topology edit (vertices deleted or
    /// renumbered) fails here instead of silently cutting
    /// nothing.
    pub fn validate(&self, mesh: &EditMesh) -> Result<(), String> {
        let existing: BTreeSet<(u32, u32)> = mesh.edges().into_iter().collect();
        for &(a, b) in &self.edges {
            if !existing.contains(&(a, b)) {
                return Err(format!("seam edge {a}-{b} is not in the mesh"));
            }
        }
        Ok(())
    }
}

/// Every edge where the surface bends by more than
/// `angle_degrees` — the cut set [`smart_unwrap`] uses,
/// exposed so the editor can preview or adopt the seams.
/// Boundary edges (one face) are not seams; they are
/// already open.
pub fn seams_from_angle(mesh: &EditMesh, angle_degrees: f32) -> Result<SeamEdges, String> {
    check_angle(angle_degrees)?;
    mesh.validate()
        .map_err(|error| format!("mesh is invalid: {error}"))?;
    let cos_limit = angle_degrees.to_radians().cos();
    let normals: Vec<Vec3> = (0..mesh.faces.len()).map(|f| mesh.face_normal(f)).collect();
    let mut seams = SeamEdges::new();
    for ((a, b), faces) in edge_faces(mesh) {
        // Sharp when any pair of faces sharing the edge
        // bends past the limit. A degenerate face (zero
        // normal) counts as sharp against everything: it
        // cannot project with its neighbours.
        let sharp = faces.iter().enumerate().any(|(i, &f)| {
            faces[i + 1..].iter().any(|&g| {
                normals[f].length_squared() == 0.0
                    || normals[g].length_squared() == 0.0
                    || normals[f].dot(normals[g]) < cos_limit
            })
        });
        if sharp {
            seams.mark(a, b);
        }
    }
    Ok(seams)
}

/// Unwrap settings. `angle_degrees` is the smart-unwrap
/// bend limit (ignored by [`unwrap_with_seams`]); `margin`
/// is the UV-space gap kept between islands and around the
/// border, so texture filtering does not bleed across
/// islands.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmartUnwrapSettings {
    pub angle_degrees: f32,
    pub margin: f32,
}

impl Default for SmartUnwrapSettings {
    fn default() -> Self {
        // 66° is the reference editor's Smart UV Project
        // default; 0.001 of a 1024 texture is about a texel.
        Self {
            angle_degrees: 66.0,
            margin: 0.001,
        }
    }
}

impl SmartUnwrapSettings {
    pub fn validate(&self) -> Result<(), String> {
        check_angle(self.angle_degrees)?;
        if !self.margin.is_finite() || !(0.0..=0.25).contains(&self.margin) {
            return Err("uv margin must be between 0 and 0.25".to_string());
        }
        Ok(())
    }
}

fn check_angle(angle_degrees: f32) -> Result<(), String> {
    if angle_degrees.is_finite() && (0.0..=180.0).contains(&angle_degrees) {
        Ok(())
    } else {
        Err("uv angle must be between 0 and 180 degrees".to_string())
    }
}

/// One packed island: its faces and its bounds in final
/// `0..1` UV space (after margin). The editor uses this to
/// draw island outlines and to report island count.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UvIsland {
    pub faces: Vec<u32>,
    pub bounds_min: [f32; 2],
    pub bounds_max: [f32; 2],
}

/// The result of an unwrap: per-corner UVs, the islands
/// they were packed as, and the seam set that was cut
/// (authored seams echoed back, or the angle-derived set
/// for [`smart_unwrap`], so the editor can show what was
/// cut).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UvUnwrap {
    pub uv: UvMap,
    pub islands: Vec<UvIsland>,
    pub seams: SeamEdges,
}

/// Smart unwrap: cut where the surface bends past
/// `settings.angle_degrees`, project each island along its
/// average normal, pack into `0..1`. See the module docs
/// for the projection limits.
pub fn smart_unwrap(mesh: &EditMesh, settings: SmartUnwrapSettings) -> Result<UvUnwrap, String> {
    settings.validate()?;
    let seams = seams_from_angle(mesh, settings.angle_degrees)?;
    unwrap_cut(mesh, seams, settings.margin, Some(settings.angle_degrees))
}

/// Seam unwrap: cut only along `seams` (validated against
/// the mesh), project and pack like [`smart_unwrap`].
/// `settings.angle_degrees` is ignored; `settings.margin`
/// still applies.
pub fn unwrap_with_seams(
    mesh: &EditMesh,
    seams: &SeamEdges,
    settings: SmartUnwrapSettings,
) -> Result<UvUnwrap, String> {
    settings.validate()?;
    mesh.validate()
        .map_err(|error| format!("mesh is invalid: {error}"))?;
    seams.validate(mesh)?;
    unwrap_cut(mesh, seams.clone(), settings.margin, None)
}

/// Undirected edge -> faces using it, in sorted edge order.
fn edge_faces(mesh: &EditMesh) -> BTreeMap<(u32, u32), Vec<usize>> {
    let mut map: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for (index, face) in mesh.faces.iter().enumerate() {
        for i in 0..face.len() {
            let a = face[i];
            let b = face[(i + 1) % face.len()];
            map.entry((a.min(b), a.max(b))).or_default().push(index);
        }
    }
    map
}

/// Shared core: partition faces into islands across uncut
/// edges, project, pack. `smart_angle` additionally stops
/// an island growing past that bend from its seed face
/// (see module docs); seam mode passes `None`.
fn unwrap_cut(
    mesh: &EditMesh,
    seams: SeamEdges,
    margin: f32,
    smart_angle: Option<f32>,
) -> Result<UvUnwrap, String> {
    if mesh.faces.len() > MAX_UV_FACES {
        return Err(format!(
            "mesh has {} faces, over the {MAX_UV_FACES} unwrap cap",
            mesh.faces.len()
        ));
    }
    if mesh.faces.is_empty() {
        return Ok(UvUnwrap {
            uv: UvMap::default(),
            islands: Vec::new(),
            seams,
        });
    }

    // Face adjacency across uncut edges. Non-manifold edges
    // (3+ faces) connect every pair that is not cut, which
    // keeps the partition total instead of dropping faces.
    let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); mesh.faces.len()];
    for ((a, b), faces) in edge_faces(mesh) {
        if seams.contains(a, b) {
            continue;
        }
        for &f in &faces {
            for &g in &faces {
                if f != g {
                    neighbours[f].push(g);
                }
            }
        }
    }
    // Breadth-first islands in face order: deterministic.
    // In smart mode a neighbour joins only while it stays
    // within the angle limit of the seed face's normal, so
    // a gradually curving surface still splits into
    // projectable patches.
    let normals: Vec<Vec3> = (0..mesh.faces.len()).map(|f| mesh.face_normal(f)).collect();
    let cos_limit = smart_angle.map(|angle| angle.to_radians().cos());
    let mut island_of = vec![usize::MAX; mesh.faces.len()];
    let mut island_faces: Vec<Vec<u32>> = Vec::new();
    for start in 0..mesh.faces.len() {
        if island_of[start] != usize::MAX {
            continue;
        }
        let island = island_faces.len();
        let seed_normal = normals[start];
        let mut faces = Vec::new();
        let mut queue = VecDeque::from([start]);
        island_of[start] = island;
        while let Some(face) = queue.pop_front() {
            faces.push(face as u32);
            for &next in &neighbours[face] {
                if island_of[next] != usize::MAX {
                    continue;
                }
                if let Some(cos_limit) = cos_limit {
                    // A degenerate seed or neighbour has no
                    // direction to compare; the pairwise seam
                    // cut already isolated degenerate faces.
                    if seed_normal.length_squared() > 0.0
                        && normals[next].length_squared() > 0.0
                        && normals[next].dot(seed_normal) < cos_limit
                    {
                        continue;
                    }
                }
                island_of[next] = island;
                queue.push_back(next);
            }
        }
        faces.sort_unstable();
        island_faces.push(faces);
    }
    // In smart mode, report the effective cut set (every
    // edge between two islands), not just the pairwise
    // sharp edges: the growth limit cuts more than those,
    // and the editor should show what was actually cut.
    let seams = if smart_angle.is_some() {
        let mut effective = SeamEdges::new();
        for ((a, b), faces) in edge_faces(mesh) {
            if faces
                .iter()
                .any(|&f| faces.iter().any(|&g| island_of[f] != island_of[g]))
            {
                effective.mark(a, b);
            }
        }
        effective
    } else {
        seams
    };

    // Project each island along its area-weighted average
    // normal. Raw UVs are in mesh units; packing applies
    // the one shared scale afterwards.
    let mut raw: Vec<Vec<[f32; 2]>> = mesh
        .faces
        .iter()
        .map(|face| vec![[0.0; 2]; face.len()])
        .collect();
    let mut sizes: Vec<[f32; 2]> = Vec::with_capacity(island_faces.len());
    let mut origins: Vec<[f32; 2]> = Vec::with_capacity(island_faces.len());
    for faces in &island_faces {
        let mut normal = Vec3::ZERO;
        for &face in faces {
            // Newell direction scaled by area, via the
            // public normal/area pair.
            normal += mesh.face_normal(face as usize) * mesh.face_area(face as usize);
        }
        let normal = if normal.length_squared() > 1e-12 {
            normal.normalize()
        } else {
            // Degenerate island (all faces zero-area):
            // project along Z; the UVs collapse to a line or
            // point, which packing still places.
            Vec3::Z
        };
        let (tangent, bitangent) = tangent_basis(normal);
        let (mut min, mut max) = ([f32::MAX; 2], [f32::MIN; 2]);
        for &face in faces {
            for (corner, &vertex) in mesh.faces[face as usize].iter().enumerate() {
                let position = mesh.vertices[vertex as usize];
                // v grows downward (glTF): negate the
                // bitangent coordinate so the texture top
                // sits at the island's +bitangent side.
                let uv = [position.dot(tangent), -position.dot(bitangent)];
                raw[face as usize][corner] = uv;
                min = [min[0].min(uv[0]), min[1].min(uv[1])];
                max = [max[0].max(uv[0]), max[1].max(uv[1])];
            }
        }
        origins.push(min);
        sizes.push([max[0] - min[0], max[1] - min[1]]);
    }

    let (scale, offsets) = pack_islands(&sizes, margin);
    let mut corners = raw;
    let mut islands = Vec::with_capacity(island_faces.len());
    for (index, faces) in island_faces.into_iter().enumerate() {
        let offset = offsets[index];
        let origin = origins[index];
        for &face in &faces {
            for uv in &mut corners[face as usize] {
                *uv = [
                    offset[0] + (uv[0] - origin[0]) * scale,
                    offset[1] + (uv[1] - origin[1]) * scale,
                ];
            }
        }
        islands.push(UvIsland {
            faces,
            bounds_min: offset,
            bounds_max: [
                offset[0] + sizes[index][0] * scale,
                offset[1] + sizes[index][1] * scale,
            ],
        });
    }
    Ok(UvUnwrap {
        uv: UvMap::new(corners),
        islands,
        seams,
    })
}

/// Orthonormal tangent/bitangent for a unit normal, picking
/// the world axis least aligned with it so the basis never
/// degenerates. Deterministic in the normal.
fn tangent_basis(normal: Vec3) -> (Vec3, Vec3) {
    let axis = if normal.x.abs() <= normal.y.abs() && normal.x.abs() <= normal.z.abs() {
        Vec3::X
    } else if normal.y.abs() <= normal.z.abs() {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let tangent = axis.cross(normal).normalize();
    let bitangent = normal.cross(tangent);
    (tangent, bitangent)
}

/// Shelf-pack island bounding boxes into the unit square
/// with `margin` between islands and around the border.
/// Returns the shared scale and each island's offset (its
/// bounds minimum), in input order.
///
/// The scale is the largest that fits, found by binary
/// search over the shelf layout: packability is monotone
/// in scale, so 48 halvings pin it far past f32 precision.
/// Islands keep input order in the result; the shelf order
/// (height descending, index tiebreak) is internal and
/// deterministic.
fn pack_islands(sizes: &[[f32; 2]], margin: f32) -> (f32, Vec<[f32; 2]>) {
    if sizes.is_empty() {
        return (1.0, Vec::new());
    }
    // Shelf order: tallest first packs tightest; the index
    // tiebreak keeps equal islands deterministic.
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by(|&a, &b| sizes[b][1].total_cmp(&sizes[a][1]).then_with(|| a.cmp(&b)));

    // Try one scale; `Some(offsets)` when every shelf fits.
    let attempt = |scale: f32| -> Option<Vec<[f32; 2]>> {
        let mut offsets = vec![[0.0; 2]; sizes.len()];
        let (mut x, mut y, mut shelf_height) = (margin, margin, 0.0f32);
        for &index in &order {
            let w = sizes[index][0] * scale;
            let h = sizes[index][1] * scale;
            if w + 2.0 * margin > 1.0 || h + 2.0 * margin > 1.0 {
                return None;
            }
            if x + w + margin > 1.0 {
                // New shelf below the tallest island so far.
                x = margin;
                y += shelf_height + margin;
                shelf_height = 0.0;
            }
            if y + h + margin > 1.0 {
                return None;
            }
            offsets[index] = [x, y];
            x += w + margin;
            shelf_height = shelf_height.max(h);
        }
        Some(offsets)
    };

    // Upper bound: the largest island alone must fit.
    let max_size = sizes
        .iter()
        .flat_map(|size| [size[0], size[1]])
        .fold(0.0f32, f32::max);
    if max_size <= 0.0 {
        // Every island is a point/line: scale is arbitrary,
        // offsets still separate them by the margin.
        let offsets = attempt(1.0).unwrap_or_else(|| vec![[margin; 2]; sizes.len()]);
        return (1.0, offsets);
    }
    let mut lo = 0.0f32;
    let mut hi = (1.0 - 2.0 * margin) / max_size;
    let mut best = attempt(0.0).unwrap_or_else(|| vec![[margin; 2]; sizes.len()]);
    for _ in 0..48 {
        let mid = (lo + hi) * 0.5;
        match attempt(mid) {
            Some(offsets) => {
                lo = mid;
                best = offsets;
            }
            None => hi = mid,
        }
    }
    (lo, best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::PrimitiveKind;

    fn cube() -> EditMesh {
        EditMesh::from_primitive(PrimitiveKind::Cube)
    }

    /// Signed UV area of one face (shoelace).
    fn uv_area(uv: &UvMap, face: usize) -> f32 {
        let corners = &uv.corners[face];
        let mut sum = 0.0;
        for i in 0..corners.len() {
            let a = corners[i];
            let b = corners[(i + 1) % corners.len()];
            sum += a[0] * b[1] - b[0] * a[1];
        }
        sum * 0.5
    }

    #[test]
    fn cube_smart_unwrap_six_islands_in_range() {
        let mesh = cube();
        let result = smart_unwrap(&mesh, SmartUnwrapSettings::default()).unwrap();
        result.uv.validate(&mesh).unwrap();
        // 90° bends past the 66° limit: every face its own
        // island, every edge a seam.
        assert_eq!(result.islands.len(), 6);
        assert_eq!(result.seams.len(), 12);
        for (face, corners) in result.uv.corners.iter().enumerate() {
            for uv in corners {
                assert!((0.0..=1.0).contains(&uv[0]), "face {face} u {uv:?}");
                assert!((0.0..=1.0).contains(&uv[1]), "face {face} v {uv:?}");
            }
            // Non-degenerate: each face keeps real UV area.
            assert!(uv_area(&result.uv, face).abs() > 0.01, "face {face}");
        }
        // Island bounds stay inside the square and do not
        // overlap each other.
        for (i, a) in result.islands.iter().enumerate() {
            assert!(a.bounds_min[0] >= 0.0 && a.bounds_min[1] >= 0.0);
            assert!(a.bounds_max[0] <= 1.0 && a.bounds_max[1] <= 1.0);
            for b in &result.islands[i + 1..] {
                let overlap = a.bounds_min[0] < b.bounds_max[0]
                    && b.bounds_min[0] < a.bounds_max[0]
                    && a.bounds_min[1] < b.bounds_max[1]
                    && b.bounds_min[1] < a.bounds_max[1];
                assert!(!overlap, "islands overlap: {a:?} {b:?}");
            }
        }
        // Deterministic.
        let again = smart_unwrap(&mesh, SmartUnwrapSettings::default()).unwrap();
        assert_eq!(result, again);
    }

    #[test]
    fn plane_is_one_island_and_cylinder_splits_caps() {
        let plane = EditMesh::from_primitive(PrimitiveKind::Plane);
        let result = smart_unwrap(&plane, SmartUnwrapSettings::default()).unwrap();
        assert_eq!(result.islands.len(), 1);
        assert!(result.seams.is_empty());
        // One island fills the square (minus margin).
        let island = &result.islands[0];
        assert!(island.bounds_max[0] > 0.99);
        assert!(island.bounds_max[1] > 0.99);

        let cylinder = EditMesh::from_primitive(PrimitiveKind::Cylinder);
        let result = smart_unwrap(&cylinder, SmartUnwrapSettings::default()).unwrap();
        result.uv.validate(&cylinder).unwrap();
        // Side band splits into arc islands by the growth
        // limit (a whole band has no average normal to
        // project along); both caps cut off too.
        assert_eq!(result.islands.len(), 6);
        for corners in &result.uv.corners {
            for uv in corners {
                assert!((0.0..=1.0).contains(&uv[0]));
                assert!((0.0..=1.0).contains(&uv[1]));
            }
        }
    }

    #[test]
    fn seam_unwrap_cuts_only_where_marked() {
        let mesh = cube();
        // No seams: the whole cube is one island, however
        // sharp (projection overlaps — the documented cost
        // of not marking seams).
        let result =
            unwrap_with_seams(&mesh, &SeamEdges::new(), SmartUnwrapSettings::default()).unwrap();
        assert_eq!(result.islands.len(), 1);
        // All edges marked: six islands like smart unwrap.
        let seams = SeamEdges::from_edges(mesh.edges());
        let result = unwrap_with_seams(&mesh, &seams, SmartUnwrapSettings::default()).unwrap();
        assert_eq!(result.islands.len(), 6);
        // A seam that is not a mesh edge is refused.
        let bogus = SeamEdges::from_edges([(0, 7)]);
        assert!(unwrap_with_seams(&mesh, &bogus, SmartUnwrapSettings::default()).is_err());
    }

    #[test]
    fn seam_edges_mark_toggle_and_normalize() {
        let mut seams = SeamEdges::new();
        assert!(seams.mark(3, 1));
        assert!(!seams.mark(1, 3));
        assert!(seams.contains(1, 3));
        assert!(seams.contains(3, 1));
        assert_eq!(seams.iter().collect::<Vec<_>>(), vec![(1, 3)]);
        assert!(!seams.toggle(1, 3));
        assert!(seams.is_empty());
        assert!(seams.toggle(2, 5));
        assert!(seams.unmark(5, 2));
        // Self-pairs never mark.
        assert!(!seams.mark(4, 4));
        assert!(seams.is_empty());
    }

    #[test]
    fn uv_map_validation_and_settings() {
        let mesh = cube();
        let bad = UvMap::new(vec![vec![[0.0, 0.0]; 4]]);
        assert!(bad.validate(&mesh).is_err());
        let result = smart_unwrap(&mesh, SmartUnwrapSettings::default()).unwrap();
        assert_eq!(result.uv.corner(99, 0), [0.0, 0.0]);
        assert!(smart_unwrap(
            &mesh,
            SmartUnwrapSettings {
                angle_degrees: 181.0,
                margin: 0.0,
            }
        )
        .is_err());
        assert!(smart_unwrap(
            &mesh,
            SmartUnwrapSettings {
                angle_degrees: 66.0,
                margin: 0.5,
            }
        )
        .is_err());
        // Empty mesh unwraps empty.
        let empty = smart_unwrap(&EditMesh::default(), SmartUnwrapSettings::default()).unwrap();
        assert!(empty.islands.is_empty());
        assert!(empty.uv.corners.is_empty());
    }

    #[test]
    fn unwrap_round_trips_through_json() {
        let mesh = cube();
        let result = smart_unwrap(&mesh, SmartUnwrapSettings::default()).unwrap();
        let text = serde_json::to_string(&result).unwrap();
        let back: UvUnwrap = serde_json::from_str(&text).unwrap();
        assert_eq!(result, back);
    }
}
