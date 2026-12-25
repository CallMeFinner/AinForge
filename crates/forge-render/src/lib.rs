//! AinForge viewport renderer: grid floor, axis lines, scene
//! primitives in solid or wireframe shading, and orange selection
//! outlines.
//!
//! Deliberately small. One mesh and one edge buffer per primitive
//! kind are built once; a frame uploads only uniform blocks, so
//! the frame cost stays flat on the Adreno 610.

use bytemuck::{Pod, Zeroable};
use forge_core::mesh::{primitive_mesh, wireframe_edges};
use forge_core::{world_aabb_from_model, OrbitCamera};
use glam::{Mat4, Vec2, Vec3};

pub use forge_core::PrimitiveKind;

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Viewport background: near-black graphite, matching the UI theme.
pub const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.035,
    g: 0.039,
    b: 0.047,
    a: 1.0,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shading {
    Solid,
    Wireframe,
}

/// One object to draw this frame. The app builds the model matrix
/// from forge-core state; the renderer never reads the scene.
#[derive(Clone, Copy, Debug)]
pub struct DrawObject {
    pub kind: PrimitiveKind,
    pub model: Mat4,
    pub selected: bool,
}

/// What one frame needs to know about the scene.
#[derive(Clone, Debug)]
pub struct FrameScene {
    pub objects: Vec<DrawObject>,
    pub sun_visible: bool,
    pub shading: Shading,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
    /// Grid line kind in x (0 = not grid, 1 = minor, 2 = major,
    /// 3 = axis); y unused. The fragment shader fades minor
    /// lines first so the floor does not alias at the horizon.
    data: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    tint: [f32; 4],
    light: [f32; 4],
    camera: [f32; 4],
}

/// Uniform slots per frame, selected by dynamic offset: slot 0 is
/// the grid, then one slot per object, plus an extra slot right
/// after each selected object for its outline. Each slot is padded
/// to 256 bytes, the strictest dynamic-offset alignment.
///
/// The buffer holds `MAX_SLOTS` slots in total, preallocated
/// once (4096 slots x 256 bytes = 1 MiB, still cheap). Objects
/// that would need a slot past the cap are skipped for that
/// frame; the UI refuses to add past `MAX_RENDERABLE_OBJECTS`
/// so that skip is only reachable from a hand-edited or older
/// project file with more objects than the cap.
const SLOT: u64 = 256;
const MAX_SLOTS: usize = 4096;

/// Most meshes that can draw in one frame: every slot except
/// the grid (slot 0) and one selection-outline slot. This is
/// the shared object cap — the editor UI reads this constant
/// instead of keeping its own copy, so the two cannot drift.
pub const MAX_RENDERABLE_OBJECTS: usize = MAX_SLOTS - 2;

/// Solid face color: mid gray. The surface format is sRGB, so
/// shader values are linear and display brighter than written;
/// the old 0.68 face with a 0.81 peak shade displayed near-white
/// on the top face. These values keep the top face clearly gray.
const FACE_COLOR: [f32; 3] = [0.60, 0.62, 0.65];
const EDGE_COLOR: [f32; 3] = [0.62, 0.64, 0.67];

/// GPU buffers for one primitive kind, built once at startup.
struct PrimitiveBuffers {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    edge_vertices: wgpu::Buffer,
    edge_vertex_count: u32,
}

pub struct Renderer {
    solid_pipeline: wgpu::RenderPipeline,
    /// Solid without back-face culling, for the flat Plane kind,
    /// which must read from both sides.
    solid_double_sided_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    /// Selection outline: depth-tested (hidden edges stay hidden)
    /// but never writes depth, and the shader pulls it a hair
    /// toward the camera so it cannot z-fight the solid face.
    outline_pipeline: wgpu::RenderPipeline,
    /// Blob contact shadow: alpha-blended, depth-tested, never
    /// writes depth (it is a stain on the floor, not geometry).
    shadow_pipeline: wgpu::RenderPipeline,
    /// Reused per-frame staging so drawing allocates nothing.
    staging: Vec<u8>,
    assignments: Vec<(u32, u32, u32)>,
    bind_group: wgpu::BindGroup,
    uniforms: wgpu::Buffer,
    /// Indexed by `kind_index`: Cube, Sphere, Cylinder, Cone,
    /// Plane, Torus.
    primitives: [PrimitiveBuffers; 6],
    grid_vertices: wgpu::Buffer,
    grid_vertex_count: u32,
}

impl Renderer {
    pub fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ainforge viewport shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ainforge uniforms layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<Uniforms>() as u64),
                },
                count: None,
            }],
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ainforge uniforms"),
            size: SLOT * MAX_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ainforge uniforms bind group"),
            layout: &bind_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniforms,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<Uniforms>() as u64),
                }),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ainforge pipeline layout"),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });

        let vertex_layout = Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32x2
            ],
        });
        let make_pipeline = |topology: wgpu::PrimitiveTopology,
                             cull_back_faces: bool,
                             depth_write: bool,
                             depth_compare: wgpu::CompareFunction,
                             label: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: std::slice::from_ref(&vertex_layout),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    cull_mode: if cull_back_faces {
                        Some(wgpu::Face::Back)
                    } else {
                        None
                    },
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(depth_compare),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let primitives = PrimitiveKind::ALL.map(|kind| primitive_buffers(device, kind));

        let grid_verts = grid_lines();

        Self {
            solid_pipeline: make_pipeline(
                wgpu::PrimitiveTopology::TriangleList,
                true,
                true,
                wgpu::CompareFunction::Less,
                "ainforge solid",
            ),
            solid_double_sided_pipeline: make_pipeline(
                wgpu::PrimitiveTopology::TriangleList,
                false,
                true,
                wgpu::CompareFunction::Less,
                "ainforge solid double-sided",
            ),
            // Lines never write depth: grid and wireframe are
            // overlays, and a 1px line writing depth only causes
            // the next line along the same edge to fight it.
            line_pipeline: make_pipeline(
                wgpu::PrimitiveTopology::LineList,
                false,
                false,
                wgpu::CompareFunction::Less,
                "ainforge lines",
            ),
            outline_pipeline: make_pipeline(
                wgpu::PrimitiveTopology::LineList,
                false,
                false,
                wgpu::CompareFunction::LessEqual,
                "ainforge selection outline",
            ),
            shadow_pipeline: make_pipeline(
                wgpu::PrimitiveTopology::TriangleList,
                false,
                false,
                wgpu::CompareFunction::Less,
                "ainforge blob shadow",
            ),
            staging: Vec::with_capacity(4 * SLOT as usize),
            assignments: Vec::new(),
            bind_group,
            uniforms,
            primitives,
            grid_vertex_count: grid_verts.len() as u32,
            grid_vertices: vertex_buffer(device, &grid_verts, "ainforge grid"),
        }
    }

    /// Draws one frame into the pass. The caller sets viewport and
    /// scissor to the center rect first, so nothing draws under the
    /// panels.
    pub fn draw(
        &mut self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        camera: &OrbitCamera,
        aspect: f32,
        scene: &FrameScene,
    ) {
        let view_proj = camera.view_proj(aspect).to_cols_array_2d();
        let eye = camera.eye();
        // light.x is sun strength; a hidden sun flattens shading.
        let sun = if scene.sun_visible { 1.0 } else { 0.0 };
        // Stage every uniform slot, then upload once. Per-object
        // write_buffer calls were a measurable frame cost on the
        // phone; one batched upload of a few hundred bytes is not.
        let mut staging = std::mem::take(&mut self.staging);
        staging.clear();
        let push_slot = |staging: &mut Vec<u8>, model: Mat4, tint: [f32; 4], light: [f32; 4]| {
            let uniforms = Uniforms {
                view_proj,
                model: model.to_cols_array_2d(),
                tint,
                light,
                camera: [eye.x, eye.y, eye.z, 0.0],
            };
            staging.extend_from_slice(bytemuck::bytes_of(&uniforms));
            staging.resize(
                staging.len() + (SLOT as usize - std::mem::size_of::<Uniforms>()),
                0,
            );
        };

        // Slot 0: grid and axes, unlit with distance fade.
        push_slot(
            &mut staging,
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 0.85],
            [0.0, 1.0, 1.0, 0.0],
        );

        // Assign slots: object, optional outline, optional
        // contact shadow. Objects past the cap are skipped.
        // (object slot, outline slot, shadow slot); u32::MAX = none.
        let mut assignments = std::mem::take(&mut self.assignments);
        assignments.clear();
        let mut next_slot = 1usize;
        for object in &scene.objects {
            if next_slot >= MAX_SLOTS {
                break;
            }
            let slot = next_slot;
            next_slot += 1;
            let unlit = if scene.shading == Shading::Wireframe {
                1.0
            } else {
                0.0
            };
            push_slot(
                &mut staging,
                object.model,
                [1.0, 1.0, 1.0, 1.0],
                [sun, unlit, 0.0, 0.0],
            );

            let mut outline_slot = u32::MAX;
            if object.selected && next_slot < MAX_SLOTS {
                outline_slot = next_slot as u32;
                next_slot += 1;
                // Outline is the feature edges at the exact model
                // transform. The old 1.02 scale about the origin
                // offset thin or off-center shapes and still
                // z-fought at grazing angles, which read as dashed
                // orange. Mode 2 in light.w makes the shader pull
                // the line toward the camera instead (see
                // shader.wgsl), so visible edges stay solid while
                // hidden edges remain occluded. Forge orange.
                push_slot(
                    &mut staging,
                    object.model,
                    [1.0, 0.541, 0.239, 1.0],
                    [0.0, 1.0, 0.0, 2.0],
                );
            }

            // Blob contact shadow: soft radial stain on the floor
            // under the object, sized from its world AABB footprint
            // (see blob_shadow). Cheap grounding so objects do not
            // look like they float; real shadow maps arrive with
            // lights in Phase 3.
            let mut shadow_slot = u32::MAX;
            if scene.shading == Shading::Solid && next_slot < MAX_SLOTS {
                if let Some(blob) = blob_shadow(object.model, object.kind.half_extents()) {
                    shadow_slot = next_slot as u32;
                    next_slot += 1;
                    let shadow_model = Mat4::from_scale_rotation_translation(
                        Vec3::new(blob.half.x, blob.half.y, 1.0),
                        glam::Quat::IDENTITY,
                        blob.center,
                    );
                    // light.w = 1 selects the radial falloff in
                    // the fragment shader; no hard rectangle edge.
                    push_slot(
                        &mut staging,
                        shadow_model,
                        [0.0, 0.0, 0.0, blob.alpha],
                        [0.0, 1.0, 0.0, 1.0],
                    );
                }
            }
            assignments.push((slot as u32, outline_slot, shadow_slot));
        }
        queue.write_buffer(&self.uniforms, 0, &staging);

        // Grid first, then shadows, objects, outlines on top.
        pass.set_pipeline(&self.line_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[0]);
        pass.set_vertex_buffer(0, self.grid_vertices.slice(..));
        pass.draw(0..self.grid_vertex_count, 0..1);

        let plane = &self.primitives[kind_index(PrimitiveKind::Plane)];
        for &(_, _, shadow_slot) in &assignments {
            if shadow_slot != u32::MAX {
                pass.set_pipeline(&self.shadow_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[shadow_slot * SLOT as u32]);
                pass.set_vertex_buffer(0, plane.vertices.slice(..));
                pass.set_index_buffer(plane.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..plane.index_count, 0, 0..1);
            }
        }

        for (object, &(slot, outline_slot, _)) in scene.objects.iter().zip(&assignments) {
            let buffers = &self.primitives[kind_index(object.kind)];
            let offset = slot * SLOT as u32;
            match scene.shading {
                Shading::Solid => {
                    if matches!(object.kind, PrimitiveKind::Plane) {
                        pass.set_pipeline(&self.solid_double_sided_pipeline);
                    } else {
                        pass.set_pipeline(&self.solid_pipeline);
                    }
                    pass.set_bind_group(0, &self.bind_group, &[offset]);
                    pass.set_vertex_buffer(0, buffers.vertices.slice(..));
                    pass.set_index_buffer(buffers.indices.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..buffers.index_count, 0, 0..1);
                }
                Shading::Wireframe => {
                    pass.set_pipeline(&self.line_pipeline);
                    pass.set_bind_group(0, &self.bind_group, &[offset]);
                    pass.set_vertex_buffer(0, buffers.edge_vertices.slice(..));
                    pass.draw(0..buffers.edge_vertex_count, 0..1);
                }
            }
            if outline_slot != u32::MAX {
                pass.set_pipeline(&self.outline_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[outline_slot * SLOT as u32]);
                pass.set_vertex_buffer(0, buffers.edge_vertices.slice(..));
                pass.draw(0..buffers.edge_vertex_count, 0..1);
            }
        }
        self.staging = staging;
        self.assignments = assignments;
    }
}

/// One blob contact shadow: center on the floor, footprint half
/// extents, and peak alpha (the shader applies radial falloff).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlobShadow {
    pub center: Vec3,
    pub half: Vec2,
    pub alpha: f32,
}

/// Footprint cap per axis. A plank scaled to 20 units long gets
/// a capped, lighter stain instead of a giant dark plane; the
/// rectangular AABB footprint already keeps it plank-shaped.
const BLOB_MAX_HALF: f32 = 4.0;
const BLOB_PEAK_ALPHA: f32 = 0.38;

/// Blob shadow for an object, or None when it has lifted too far
/// for a contact stain to read. The footprint is the object's
/// world AABB projected on the floor, so rotated and
/// non-uniformly scaled objects shadow their real outline (the
/// old code used a square of the largest axis, which turned a
/// scaled plank into a huge dark square). Height above the floor
/// fades the stain and spreads it slightly, like a soft shadow.
pub fn blob_shadow(model: Mat4, half_extents: Vec3) -> Option<BlobShadow> {
    let (center, half_world) = world_aabb_from_model(model, half_extents);
    if !center.is_finite() || !half_world.is_finite() {
        return None;
    }
    let height = (center.z - half_world.z).max(0.0);
    let fade = (1.0 - height / 4.0).clamp(0.0, 1.0);
    if fade <= 0.0 {
        return None;
    }
    let spread = 1.0 + height * 0.10;
    let raw_half = Vec2::new(half_world.x, half_world.y) * (1.08 * spread) + Vec2::splat(0.06);
    let half = raw_half.min(Vec2::splat(BLOB_MAX_HALF));
    // Capping the size also caps the darkness: the missing area
    // comes out of the alpha instead of a hard clipped edge.
    let area_ratio = ((half.x * half.y) / (raw_half.x * raw_half.y).max(1e-6)).clamp(0.0, 1.0);
    let alpha = BLOB_PEAK_ALPHA * fade * area_ratio.sqrt();
    if alpha <= 0.02 {
        return None;
    }
    Some(BlobShadow {
        center: Vec3::new(center.x, center.y, 0.02),
        half,
        alpha,
    })
}

/// Slot in `Renderer::primitives` for each kind. Must stay in the
/// same order as `PrimitiveKind::ALL`.
fn kind_index(kind: PrimitiveKind) -> usize {
    match kind {
        PrimitiveKind::Cube => 0,
        PrimitiveKind::Sphere => 1,
        PrimitiveKind::Cylinder => 2,
        PrimitiveKind::Cone => 3,
        PrimitiveKind::Plane => 4,
        PrimitiveKind::Torus => 5,
    }
}

/// Builds the solid mesh and edge lines for one primitive kind from
/// forge-core's CPU geometry.
fn primitive_buffers(device: &wgpu::Device, kind: PrimitiveKind) -> PrimitiveBuffers {
    let mesh = primitive_mesh(kind);
    let verts: Vec<Vertex> = mesh
        .positions
        .iter()
        .zip(&mesh.normals)
        .map(|(position, normal)| Vertex {
            position: position.to_array(),
            normal: normal.to_array(),
            color: FACE_COLOR,
            data: [0.0, 0.0],
        })
        .collect();

    let mut edge_verts = Vec::new();
    for (a, b) in wireframe_edges(kind) {
        for p in [a, b] {
            edge_verts.push(Vertex {
                position: p.to_array(),
                normal: [0.0, 0.0, 1.0],
                color: EDGE_COLOR,
                data: [0.0, 0.0],
            });
        }
    }

    PrimitiveBuffers {
        index_count: mesh.indices.len() as u32,
        vertices: vertex_buffer(device, &verts, "ainforge primitive vertices"),
        indices: index_buffer(device, &mesh.indices),
        edge_vertex_count: edge_verts.len() as u32,
        edge_vertices: vertex_buffer(device, &edge_verts, "ainforge primitive edges"),
    }
}

fn vertex_buffer(device: &wgpu::Device, verts: &[Vertex], label: &str) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    // wgpu rejects zero-sized buffers; a kind with no geometry
    // gets one dummy vertex and a draw count of zero.
    let dummy = [Vertex::zeroed()];
    let contents = if verts.is_empty() { &dummy } else { verts };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(contents),
        usage: wgpu::BufferUsages::VERTEX,
    })
}

fn index_buffer(device: &wgpu::Device, indices: &[u32]) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    let dummy = [0u32];
    let contents = if indices.is_empty() { &dummy } else { indices };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ainforge primitive indices"),
        contents: bytemuck::cast_slice(contents),
        usage: wgpu::BufferUsages::INDEX,
    })
}

/// Grid floor on Z=0, 20x20 units, with the X axis red and Y axis
/// green so orientation is readable at a glance.
fn grid_lines() -> Vec<Vertex> {
    const HALF: i32 = 10;
    // Minor lines every unit, major lines every 5 brighter, axes
    // colored. The kind rides in vertex data so the fragment
    // shader can fade minor lines by distance and screen density
    // before they alias, while major lines and axes stay longer.
    let minor = [0.10, 0.11, 0.13];
    let major = [0.20, 0.22, 0.26];
    let mut verts = Vec::new();
    let mut push = |a: Vec3, b: Vec3, color: [f32; 3], kind: f32| {
        for p in [a, b] {
            verts.push(Vertex {
                position: p.to_array(),
                normal: [0.0, 0.0, 1.0],
                color,
                data: [kind, 0.0],
            });
        }
    };
    for i in -HALF..=HALF {
        let f = i as f32;
        let (base, kind) = if i == 0 {
            (minor, 3.0)
        } else if i % 5 == 0 {
            (major, 2.0)
        } else {
            (minor, 1.0)
        };
        let x_color = if i == 0 { [0.28, 0.60, 0.28] } else { base };
        let y_color = if i == 0 { [0.68, 0.26, 0.26] } else { base };
        // Line along Y at x=i (the i=0 line is the Y axis, green).
        push(
            Vec3::new(f, -HALF as f32, 0.0),
            Vec3::new(f, HALF as f32, 0.0),
            x_color,
            kind,
        );
        // Line along X at y=i (the i=0 line is the X axis, red).
        push(
            Vec3::new(-HALF as f32, f, 0.0),
            Vec3::new(HALF as f32, f, 0.0),
            y_color,
            kind,
        );
    }
    verts
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    fn model(location: Vec3, rotation_deg: Vec3, scale: Vec3) -> Mat4 {
        let r = rotation_deg * (std::f32::consts::PI / 180.0);
        Mat4::from_scale_rotation_translation(
            scale,
            Quat::from_euler(glam::EulerRot::XYZ, r.x, r.y, r.z),
            location,
        )
    }

    #[test]
    fn blob_footprint_matches_resting_cube() {
        let blob = blob_shadow(
            model(Vec3::new(0.0, 0.0, 1.0), Vec3::ZERO, Vec3::ONE),
            Vec3::ONE,
        )
        .expect("resting cube shadows");
        assert!((blob.half.x - 1.14).abs() < 1e-5, "half {:?}", blob.half);
        assert!((blob.half.y - 1.14).abs() < 1e-5);
        assert!((blob.alpha - BLOB_PEAK_ALPHA).abs() < 1e-6);
        assert_eq!(blob.center.z, 0.02);
    }

    #[test]
    fn blob_footprint_is_rectangular_for_a_plank() {
        // Plank scale x=5: footprint is long in X, narrow in Y,
        // not the old square of the largest axis.
        let blob = blob_shadow(
            model(
                Vec3::new(0.0, 0.0, 0.25),
                Vec3::ZERO,
                Vec3::new(5.0, 1.0, 0.25),
            ),
            Vec3::ONE,
        )
        .expect("plank shadows");
        assert!(blob.half.x > 3.0 * blob.half.y, "half {:?}", blob.half);
        // Rotated 90 degrees the long axis moves to Y.
        let blob = blob_shadow(
            model(
                Vec3::new(0.0, 0.0, 0.25),
                Vec3::new(0.0, 0.0, 90.0),
                Vec3::new(5.0, 1.0, 0.25),
            ),
            Vec3::ONE,
        )
        .expect("rotated plank shadows");
        assert!(blob.half.y > 3.0 * blob.half.x, "half {:?}", blob.half);
    }

    #[test]
    fn blob_caps_size_and_alpha_for_huge_objects() {
        let blob = blob_shadow(
            model(
                Vec3::new(0.0, 0.0, 0.25),
                Vec3::ZERO,
                Vec3::new(20.0, 20.0, 0.25),
            ),
            Vec3::ONE,
        )
        .expect("huge slab still shadows, capped");
        assert_eq!(blob.half, Vec2::splat(BLOB_MAX_HALF));
        assert!(blob.alpha < BLOB_PEAK_ALPHA * 0.5, "alpha {}", blob.alpha);
    }

    #[test]
    fn blob_fades_and_spreads_with_height() {
        let resting = blob_shadow(
            model(Vec3::new(0.0, 0.0, 1.0), Vec3::ZERO, Vec3::ONE),
            Vec3::ONE,
        )
        .unwrap();
        let lifted = blob_shadow(
            model(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::ONE),
            Vec3::ONE,
        )
        .unwrap();
        assert!(lifted.alpha < resting.alpha);
        assert!(lifted.half.x > resting.half.x);
        // Bottom 4+ above the floor: no stain at all.
        assert_eq!(
            blob_shadow(
                model(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::ONE),
                Vec3::ONE
            ),
            None
        );
    }
}
