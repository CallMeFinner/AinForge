//! Primitive mesh geometry.
//!
//! Z-up, base size 2 to match [`PrimitiveKind::half_extents`].
//! Winding is counter-clockwise seen from outside, so front faces
//! point outward with the usual right-handed convention. One
//! geometry per kind is shared by every object of that kind —
//! objects only carry transforms.

use std::f32::consts::TAU;

use glam::Vec3;

use crate::scene::PrimitiveKind;

#[derive(Clone, Debug, Default)]
pub struct MeshData {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Box-projected UVs (see [`box_uv`]), one per vertex.
    /// May be empty for overlay geometry that never samples a
    /// texture; readers treat missing UVs as `(0, 0)`.
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    /// Material slot per triangle (`indices.len() / 3` entries),
    /// or empty when every triangle is slot 0.
    pub triangle_materials: Vec<u16>,
    /// Linear RGBA vertex colors, parallel to `positions`, or
    /// empty when unpainted (readers treat missing as white,
    /// the neutral material multiplier).
    pub colors: Vec<[f32; 4]>,
}

impl MeshData {
    fn push_vertex(&mut self, position: Vec3, normal: Vec3) -> u32 {
        self.positions.push(position);
        self.normals.push(normal);
        self.uvs.push(box_uv(position, normal));
        (self.positions.len() - 1) as u32
    }

    fn push_triangle(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend_from_slice(&[a, b, c]);
        self.triangle_materials.push(0);
    }

    /// UV of one vertex, `(0, 0)` when this mesh carries none.
    pub fn uv(&self, index: usize) -> [f32; 2] {
        self.uvs.get(index).copied().unwrap_or([0.0, 0.0])
    }

    /// Material slot of one triangle, 0 when not recorded.
    /// Vertex color of one vertex, white when unpainted.
    pub fn color(&self, index: usize) -> [f32; 4] {
        self.colors.get(index).copied().unwrap_or([1.0; 4])
    }

    pub fn triangle_material(&self, triangle: usize) -> u16 {
        self.triangle_materials.get(triangle).copied().unwrap_or(0)
    }

    /// Quad a-b-c-d (in order around the face) as two triangles.
    fn push_quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.push_triangle(a, b, c);
        self.push_triangle(a, c, d);
    }
}

/// Box-projection UV for one point: project along the dominant
/// axis of `normal` onto that axis's plane. A 2-unit cube face
/// spans the full `0..1` texture; larger faces tile past 1 (the
/// sampler wraps), smaller faces show part of the texture.
/// This is the Phase 3 "cube projection" unwrap: no seams to
/// author, at the cost of stretching on faces diagonal to the
/// axes and seams where the dominant axis flips.
///
/// UV space follows glTF: `(0, 0)` is the image's top-left and
/// `v` grows downward, so `v` here is the flipped height
/// coordinate. The OBJ exporter flips `v` back for its
/// bottom-left convention.
pub fn box_uv(position: Vec3, normal: Vec3) -> [f32; 2] {
    let n = normal.abs();
    let (u, v) = if n.x >= n.y && n.x >= n.z {
        (normal.x.signum() * position.y, position.z)
    } else if n.y >= n.z {
        (-normal.y.signum() * position.x, position.z)
    } else {
        (normal.z.signum() * position.x, position.y)
    };
    [u * 0.5 + 0.5, 0.5 - v * 0.5]
}

pub fn primitive_mesh(kind: PrimitiveKind) -> MeshData {
    match kind {
        PrimitiveKind::Cube => cube(),
        PrimitiveKind::Sphere => sphere(),
        PrimitiveKind::Cylinder => cylinder(),
        PrimitiveKind::Cone => cone(),
        PrimitiveKind::Plane => plane(),
        PrimitiveKind::Torus => torus(),
    }
}

/// Feature edges for wireframe and selection outlines: the
/// edges a person would draw, never triangulation diagonals.
/// A cube is its 12 edges; round kinds get rims, seams, and
/// great circles so the outline reads without a triangle net.
pub fn wireframe_edges(kind: PrimitiveKind) -> Vec<(Vec3, Vec3)> {
    let mut edges = Vec::new();
    let circle = |edges: &mut Vec<(Vec3, Vec3)>, point: &dyn Fn(f32) -> Vec3| {
        const SEGMENTS: usize = 32;
        for step in 0..SEGMENTS {
            let a = TAU * step as f32 / SEGMENTS as f32;
            let b = TAU * (step + 1) as f32 / SEGMENTS as f32;
            edges.push((point(a), point(b)));
        }
    };
    match kind {
        PrimitiveKind::Cube => {
            let corners: Vec<Vec3> = [-1.0, 1.0]
                .into_iter()
                .flat_map(|x| {
                    [-1.0, 1.0]
                        .into_iter()
                        .flat_map(move |y| [-1.0, 1.0].into_iter().map(move |z| Vec3::new(x, y, z)))
                })
                .collect();
            for (i, a) in corners.iter().enumerate() {
                for b in &corners[i + 1..] {
                    // Neighbours differ on exactly one axis.
                    if (*a - *b).abs().element_sum() == 2.0 {
                        edges.push((*a, *b));
                    }
                }
            }
        }
        PrimitiveKind::Plane => {
            let corners = [
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(-1.0, 1.0, 0.0),
            ];
            for i in 0..4 {
                edges.push((corners[i], corners[(i + 1) % 4]));
            }
        }
        PrimitiveKind::Sphere => {
            circle(&mut edges, &|a| Vec3::new(a.cos(), a.sin(), 0.0));
            circle(&mut edges, &|a| Vec3::new(a.cos(), 0.0, a.sin()));
            circle(&mut edges, &|a| Vec3::new(0.0, a.cos(), a.sin()));
        }
        PrimitiveKind::Cylinder => {
            circle(&mut edges, &|a| Vec3::new(a.cos(), a.sin(), 1.0));
            circle(&mut edges, &|a| Vec3::new(a.cos(), a.sin(), -1.0));
            for step in 0..4 {
                let p = ring_point(step * ROUND_SEGMENTS / 4, 1.0, 0.0);
                edges.push((p.with_z(-1.0), p.with_z(1.0)));
            }
        }
        PrimitiveKind::Cone => {
            circle(&mut edges, &|a| Vec3::new(a.cos(), a.sin(), -1.0));
            for step in 0..4 {
                let p = ring_point(step * ROUND_SEGMENTS / 4, 1.0, -1.0);
                edges.push((p, Vec3::Z));
            }
        }
        PrimitiveKind::Torus => {
            // Outer, inner, top, and bottom equators.
            for (radius, z) in [(1.0, 0.0), (0.5, 0.0), (0.75, 0.25), (0.75, -0.25)] {
                circle(&mut edges, &move |a| {
                    Vec3::new(radius * a.cos(), radius * a.sin(), z)
                });
            }
        }
    }
    edges
}

/// Flat faces: 24 vertices so each face keeps its own normal.
fn cube() -> MeshData {
    // (normal, four corners counter-clockwise seen from outside)
    let faces: [(Vec3, [Vec3; 4]); 6] = [
        (
            Vec3::Z,
            [
                Vec3::new(-1.0, -1.0, 1.0),
                Vec3::new(1.0, -1.0, 1.0),
                Vec3::new(1.0, 1.0, 1.0),
                Vec3::new(-1.0, 1.0, 1.0),
            ],
        ),
        (
            Vec3::NEG_Z,
            [
                Vec3::new(1.0, -1.0, -1.0),
                Vec3::new(-1.0, -1.0, -1.0),
                Vec3::new(-1.0, 1.0, -1.0),
                Vec3::new(1.0, 1.0, -1.0),
            ],
        ),
        (
            Vec3::X,
            [
                Vec3::new(1.0, -1.0, -1.0),
                Vec3::new(1.0, 1.0, -1.0),
                Vec3::new(1.0, 1.0, 1.0),
                Vec3::new(1.0, -1.0, 1.0),
            ],
        ),
        (
            Vec3::NEG_X,
            [
                Vec3::new(-1.0, 1.0, -1.0),
                Vec3::new(-1.0, -1.0, -1.0),
                Vec3::new(-1.0, -1.0, 1.0),
                Vec3::new(-1.0, 1.0, 1.0),
            ],
        ),
        (
            Vec3::Y,
            [
                Vec3::new(1.0, 1.0, -1.0),
                Vec3::new(-1.0, 1.0, -1.0),
                Vec3::new(-1.0, 1.0, 1.0),
                Vec3::new(1.0, 1.0, 1.0),
            ],
        ),
        (
            Vec3::NEG_Y,
            [
                Vec3::new(-1.0, -1.0, -1.0),
                Vec3::new(1.0, -1.0, -1.0),
                Vec3::new(1.0, -1.0, 1.0),
                Vec3::new(-1.0, -1.0, 1.0),
            ],
        ),
    ];
    let mut mesh = MeshData::default();
    for (normal, corners) in faces {
        let base = mesh.positions.len() as u32;
        for corner in corners {
            mesh.push_vertex(corner, normal);
        }
        mesh.push_quad(base, base + 1, base + 2, base + 3);
    }
    mesh
}

/// Radius 1, 24 around x 16 pole-to-pole, smooth normals. Poles
/// are single vertices so there are no degenerate triangles.
fn sphere() -> MeshData {
    const AROUND: usize = 24;
    const RINGS: usize = 16; // latitude bands; rings sit between poles
    let mut mesh = MeshData::default();
    let top = mesh.push_vertex(Vec3::Z, Vec3::Z);
    let mut ring_starts = Vec::new();
    for ring in 1..RINGS {
        let phi = std::f32::consts::PI * ring as f32 / RINGS as f32;
        let (sin_phi, cos_phi) = phi.sin_cos();
        ring_starts.push(mesh.positions.len() as u32);
        for step in 0..AROUND {
            let theta = TAU * step as f32 / AROUND as f32;
            let (sin_theta, cos_theta) = theta.sin_cos();
            let point = Vec3::new(sin_phi * cos_theta, sin_phi * sin_theta, cos_phi);
            mesh.push_vertex(point, point.normalize());
        }
    }
    let bottom = mesh.push_vertex(Vec3::NEG_Z, Vec3::NEG_Z);
    let at = |ring: usize, step: usize| ring_starts[ring] + (step % AROUND) as u32;

    for step in 0..AROUND {
        mesh.push_triangle(top, at(0, step), at(0, step + 1));
    }
    for ring in 0..ring_starts.len() - 1 {
        for step in 0..AROUND {
            let a = at(ring, step);
            let b = at(ring, step + 1);
            let c = at(ring + 1, step + 1);
            let d = at(ring + 1, step);
            mesh.push_triangle(a, d, b);
            mesh.push_triangle(b, d, c);
        }
    }
    let last = ring_starts.len() - 1;
    for step in 0..AROUND {
        mesh.push_triangle(bottom, at(last, step + 1), at(last, step));
    }
    mesh
}

const ROUND_SEGMENTS: usize = 24;

fn ring_point(step: usize, radius: f32, z: f32) -> Vec3 {
    let theta = TAU * step as f32 / ROUND_SEGMENTS as f32;
    let (sin, cos) = theta.sin_cos();
    Vec3::new(radius * cos, radius * sin, z)
}

/// Radius 1, height 2 along Z, capped. Cap vertices are duplicated
/// so caps shade flat against the smooth side.
fn cylinder() -> MeshData {
    let mut mesh = MeshData::default();
    let mut bottom_ring = Vec::new();
    let mut top_ring = Vec::new();
    for step in 0..ROUND_SEGMENTS {
        let radial = ring_point(step, 1.0, 0.0);
        bottom_ring.push(mesh.push_vertex(ring_point(step, 1.0, -1.0), radial));
        top_ring.push(mesh.push_vertex(ring_point(step, 1.0, 1.0), radial));
    }
    for step in 0..ROUND_SEGMENTS {
        let next = (step + 1) % ROUND_SEGMENTS;
        mesh.push_quad(
            bottom_ring[step],
            bottom_ring[next],
            top_ring[next],
            top_ring[step],
        );
    }
    add_cap(&mut mesh, 1.0, true);
    add_cap(&mut mesh, -1.0, false);
    mesh
}

/// Flat disc cap at height `z`, radius 1. `up` picks the facing.
fn add_cap(mesh: &mut MeshData, z: f32, up: bool) {
    let normal = if up { Vec3::Z } else { Vec3::NEG_Z };
    let center = mesh.push_vertex(Vec3::new(0.0, 0.0, z), normal);
    let mut ring = Vec::new();
    for step in 0..ROUND_SEGMENTS {
        ring.push(mesh.push_vertex(ring_point(step, 1.0, z), normal));
    }
    for step in 0..ROUND_SEGMENTS {
        let next = (step + 1) % ROUND_SEGMENTS;
        if up {
            mesh.push_triangle(center, ring[step], ring[next]);
        } else {
            mesh.push_triangle(center, ring[next], ring[step]);
        }
    }
}

/// Radius 1 base at z=-1, apex at z=+1, capped base. The apex is
/// duplicated per segment with that segment's slant normal, which
/// keeps the tip shading smooth instead of pinched.
fn cone() -> MeshData {
    let mut mesh = MeshData::default();
    // Slant normal of a r=1, h=2 cone: gradient of 2r + z - 1.
    let slant = |step: usize| {
        let radial = ring_point(step, 1.0, 0.0);
        (radial * 2.0 + Vec3::Z).normalize()
    };
    let mut base_ring = Vec::new();
    for step in 0..ROUND_SEGMENTS {
        base_ring.push(mesh.push_vertex(ring_point(step, 1.0, -1.0), slant(step)));
    }
    for step in 0..ROUND_SEGMENTS {
        let next = (step + 1) % ROUND_SEGMENTS;
        // Mid-segment slant direction for this apex copy.
        let mid_theta = TAU * (step as f32 + 0.5) / ROUND_SEGMENTS as f32;
        let (sin, cos) = mid_theta.sin_cos();
        let apex_normal = (Vec3::new(cos, sin, 0.0) * 2.0 + Vec3::Z).normalize();
        let apex = mesh.push_vertex(Vec3::Z, apex_normal);
        mesh.push_triangle(base_ring[step], base_ring[next], apex);
    }
    add_cap(&mut mesh, -1.0, false);
    mesh
}

/// 2x2 at z=0 facing +Z. Single-sided geometry; the renderer
/// disables culling for planes so they show from below too.
fn plane() -> MeshData {
    let mut mesh = MeshData::default();
    for corner in [
        Vec3::new(-1.0, -1.0, 0.0),
        Vec3::new(1.0, -1.0, 0.0),
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(-1.0, 1.0, 0.0),
    ] {
        mesh.push_vertex(corner, Vec3::Z);
    }
    mesh.push_quad(0, 1, 2, 3);
    mesh
}

/// Major radius 0.75, minor 0.25, ring lying in the XY plane.
/// Vertices wrap with modulo indexing, so no seam duplicates.
fn torus() -> MeshData {
    const MAJOR_SEGMENTS: usize = 32;
    const MINOR_SEGMENTS: usize = 16;
    const MAJOR: f32 = 0.75;
    const MINOR: f32 = 0.25;
    let mut mesh = MeshData::default();
    for major_step in 0..MAJOR_SEGMENTS {
        let u = TAU * major_step as f32 / MAJOR_SEGMENTS as f32;
        let (sin_u, cos_u) = u.sin_cos();
        for minor_step in 0..MINOR_SEGMENTS {
            let v = TAU * minor_step as f32 / MINOR_SEGMENTS as f32;
            let (sin_v, cos_v) = v.sin_cos();
            let normal = Vec3::new(cos_v * cos_u, cos_v * sin_u, sin_v);
            let center = Vec3::new(MAJOR * cos_u, MAJOR * sin_u, 0.0);
            mesh.push_vertex(center + normal * MINOR, normal);
        }
    }
    let at = |major: usize, minor: usize| {
        ((major % MAJOR_SEGMENTS) * MINOR_SEGMENTS + (minor % MINOR_SEGMENTS)) as u32
    };
    for major_step in 0..MAJOR_SEGMENTS {
        for minor_step in 0..MINOR_SEGMENTS {
            let a = at(major_step, minor_step);
            let b = at(major_step + 1, minor_step);
            let c = at(major_step + 1, minor_step + 1);
            let d = at(major_step, minor_step + 1);
            mesh.push_triangle(a, b, d);
            mesh.push_triangle(b, c, d);
        }
    }
    mesh
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn all_primitives_are_sane() {
        for kind in PrimitiveKind::ALL {
            let mesh = primitive_mesh(kind);
            assert_eq!(mesh.positions.len(), mesh.normals.len(), "{kind:?}");
            assert!(!mesh.positions.is_empty(), "{kind:?}");
            assert!(mesh.indices.len().is_multiple_of(3), "{kind:?}");
            assert!(
                mesh.indices
                    .iter()
                    .all(|&i| (i as usize) < mesh.positions.len()),
                "{kind:?} index out of range"
            );
            for normal in &mesh.normals {
                assert!(
                    (normal.length() - 1.0).abs() < 1e-4,
                    "{kind:?} normal not unit: {normal}"
                );
            }
        }
    }

    #[test]
    fn bounds_match_half_extents() {
        for kind in PrimitiveKind::ALL {
            let mesh = primitive_mesh(kind);
            let mut max = Vec3::ZERO;
            for position in &mesh.positions {
                max = max.max(position.abs());
            }
            let half = kind.half_extents();
            // Plane geometry is exactly flat (z=0) while its picking
            // bound is 0.01, so allow that much slack.
            assert!(
                (max - half).abs().max_element() < 0.02,
                "{kind:?} bounds {max} vs half extents {half}"
            );
        }
    }

    #[test]
    fn winding_faces_outward() {
        for kind in PrimitiveKind::ALL {
            let mesh = primitive_mesh(kind);
            for triangle in mesh.indices.as_chunks::<3>().0 {
                let [a, b, c] = [
                    mesh.positions[triangle[0] as usize],
                    mesh.positions[triangle[1] as usize],
                    mesh.positions[triangle[2] as usize],
                ];
                let face_normal = (b - a).cross(c - a);
                if face_normal.length_squared() < 1e-12 {
                    continue;
                }
                let vertex_normal = mesh.normals[triangle[0] as usize]
                    + mesh.normals[triangle[1] as usize]
                    + mesh.normals[triangle[2] as usize];
                assert!(
                    face_normal.dot(vertex_normal) > 0.0,
                    "{kind:?} triangle {triangle:?} faces inward"
                );
            }
        }
    }

    #[test]
    fn primitives_carry_uvs_and_slot_zero() {
        for kind in PrimitiveKind::ALL {
            let mesh = primitive_mesh(kind);
            assert_eq!(mesh.uvs.len(), mesh.positions.len(), "{kind:?} uvs");
            assert_eq!(
                mesh.triangle_materials.len(),
                mesh.indices.len() / 3,
                "{kind:?} triangle materials"
            );
            assert!(mesh.triangle_materials.iter().all(|&slot| slot == 0));
            assert!(mesh.uvs.iter().all(|uv| uv
                .iter()
                .all(|c| c.is_finite() && (-0.01..=1.01).contains(c))));
        }
        // Cube top face (+Z) spans the full texture.
        let cube = primitive_mesh(PrimitiveKind::Cube);
        let top_uvs = &cube.uvs[..4];
        assert!(top_uvs.contains(&[0.0, 1.0]), "{top_uvs:?}");
        assert!(top_uvs.contains(&[1.0, 0.0]), "{top_uvs:?}");
        // Box projection picks the dominant axis plane.
        assert_eq!(box_uv(Vec3::new(1.0, 0.5, -0.5), Vec3::X), [0.75, 0.75]);
        assert_eq!(box_uv(Vec3::new(0.5, 1.0, 0.5), Vec3::Y), [0.25, 0.25]);
    }

    #[test]
    fn cube_and_plane_counts() {
        let cube = primitive_mesh(PrimitiveKind::Cube);
        assert_eq!(cube.positions.len(), 24);
        assert_eq!(cube.indices.len(), 36);
        let plane = primitive_mesh(PrimitiveKind::Plane);
        assert_eq!(plane.positions.len(), 4);
        assert_eq!(plane.indices.len(), 6);
        assert!(plane.positions.iter().all(|p| p.z == 0.0));
    }

    #[test]
    fn wireframe_edges_are_unique() {
        let edges = wireframe_edges(PrimitiveKind::Cube);
        // Exactly the 12 cube edges: no face diagonals, so the
        // selection outline never draws triangulation lines.
        assert_eq!(edges.len(), 12);
        assert_eq!(wireframe_edges(PrimitiveKind::Plane).len(), 4);
        // No zero-length or duplicated edges (either direction).
        assert!(edges.iter().all(|(a, b)| a != b));
        let key = |p: &Vec3| (p.x.to_bits(), p.y.to_bits(), p.z.to_bits());
        let mut seen = HashSet::new();
        for (a, b) in &edges {
            let (ka, kb) = (key(a), key(b));
            assert!(seen.insert((ka.min(kb), ka.max(kb))), "duplicate edge");
        }
        for kind in PrimitiveKind::ALL {
            assert!(!wireframe_edges(kind).is_empty(), "{kind:?}");
        }
    }
}
