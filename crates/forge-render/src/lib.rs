//! AinForge viewport renderer: grid floor, axis lines, scene
//! primitives in solid or wireframe shading, and orange selection
//! outlines.
//!
//! Deliberately small. One mesh and one edge buffer per primitive
//! kind are built once; a frame uploads only uniform blocks, so
//! the frame cost stays flat on the Adreno 610.

use bytemuck::{Pod, Zeroable};
use forge_core::mesh::{primitive_mesh, wireframe_edges};
use forge_core::OrbitCamera;
use glam::{Mat4, Vec3};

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

/// Solid face color: light gray, so the black theme reads from the
/// objects themselves. Edge lines are a touch brighter.
const FACE_COLOR: [f32; 3] = [0.68, 0.70, 0.73];
const EDGE_COLOR: [f32; 3] = [0.78, 0.80, 0.83];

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
                visibility: wgpu::ShaderStages::VERTEX,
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
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3],
        });
        let make_pipeline =
            |topology: wgpu::PrimitiveTopology, cull_back_faces: bool, label: &str| {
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
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::Less),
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
                "ainforge solid",
            ),
            solid_double_sided_pipeline: make_pipeline(
                wgpu::PrimitiveTopology::TriangleList,
                false,
                "ainforge solid double-sided",
            ),
            line_pipeline: make_pipeline(
                wgpu::PrimitiveTopology::LineList,
                false,
                "ainforge lines",
            ),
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
        &self,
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
        let mut staging: Vec<u8> = Vec::with_capacity(4 * SLOT as usize);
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
        let mut assignments: Vec<(u32, u32, u32)> = Vec::with_capacity(scene.objects.len());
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
                // Outline is the feature edges scaled a hair about
                // the object origin. Forge orange #FF8A3D.
                let outline_model = object.model * Mat4::from_scale(Vec3::splat(1.02));
                push_slot(
                    &mut staging,
                    outline_model,
                    [1.0, 0.541, 0.239, 1.0],
                    [0.0, 1.0, 0.0, 0.0],
                );
            }

            // Blob contact shadow: a dark quad on the floor under
            // the object, fading as it lifts. Cheap grounding so
            // objects do not look like they float; real shadow
            // maps arrive with lights in Phase 3.
            let mut shadow_slot = u32::MAX;
            if scene.shading == Shading::Solid && next_slot < MAX_SLOTS {
                let center = object.model.transform_point3(Vec3::ZERO);
                let half_z = object.model.transform_vector3(Vec3::Z).length();
                let bottom = center.z - half_z;
                let alpha = 0.42 * (1.0 - bottom / 4.0).clamp(0.0, 1.0);
                if alpha > 0.02 {
                    let radius = object
                        .model
                        .transform_vector3(Vec3::X)
                        .length()
                        .max(object.model.transform_vector3(Vec3::Y).length())
                        * 1.25;
                    shadow_slot = next_slot as u32;
                    next_slot += 1;
                    let shadow_model = Mat4::from_scale_rotation_translation(
                        Vec3::new(radius, radius, 1.0),
                        glam::Quat::IDENTITY,
                        Vec3::new(center.x, center.y, 0.02),
                    );
                    push_slot(
                        &mut staging,
                        shadow_model,
                        [0.0, 0.0, 0.0, alpha],
                        [0.0, 1.0, 0.0, 0.0],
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
                pass.set_pipeline(&self.solid_double_sided_pipeline);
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
                pass.set_pipeline(&self.line_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[outline_slot * SLOT as u32]);
                pass.set_vertex_buffer(0, buffers.edge_vertices.slice(..));
                pass.draw(0..buffers.edge_vertex_count, 0..1);
            }
        }
    }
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
        })
        .collect();

    let mut edge_verts = Vec::new();
    for (a, b) in wireframe_edges(kind) {
        for p in [a, b] {
            edge_verts.push(Vertex {
                position: p.to_array(),
                normal: [0.0, 0.0, 1.0],
                color: EDGE_COLOR,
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
    let gray = [0.15, 0.17, 0.20];
    let mut verts = Vec::new();
    let mut push = |a: Vec3, b: Vec3, color: [f32; 3]| {
        for p in [a, b] {
            verts.push(Vertex {
                position: p.to_array(),
                normal: [0.0, 0.0, 1.0],
                color,
            });
        }
    };
    for i in -HALF..=HALF {
        let f = i as f32;
        let x_color = if i == 0 { [0.28, 0.60, 0.28] } else { gray };
        let y_color = if i == 0 { [0.68, 0.26, 0.26] } else { gray };
        // Line along Y at x=i (the i=0 line is the Y axis, green).
        push(
            Vec3::new(f, -HALF as f32, 0.0),
            Vec3::new(f, HALF as f32, 0.0),
            x_color,
        );
        // Line along X at y=i (the i=0 line is the X axis, red).
        push(
            Vec3::new(-HALF as f32, f, 0.0),
            Vec3::new(HALF as f32, f, 0.0),
            y_color,
        );
    }
    verts
}
