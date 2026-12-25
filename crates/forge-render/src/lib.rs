//! AinForge viewport renderer: grid floor, axis lines, the cube in
//! solid or wireframe shading, and an orange selection outline.
//!
//! Deliberately small. Meshes are built once; orbiting uploads only
//! a few uniform blocks, so the frame cost stays flat on the
//! Adreno 610.

use bytemuck::{Pod, Zeroable};
use forge_core::OrbitCamera;
use glam::{Mat4, Vec3};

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

/// What one frame needs to know about the scene. The app fills this
/// from forge-core state; the renderer never reads the scene itself.
#[derive(Clone, Copy)]
pub struct FrameScene {
    pub cube_location: Vec3,
    pub cube_visible: bool,
    pub cube_selected: bool,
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
}

/// Uniform slots per frame: grid, cube, outline. Each slot is
/// padded to 256 bytes, the strictest dynamic-offset alignment.
const SLOT: u64 = 256;
const SLOTS: u64 = 3;

pub struct Renderer {
    solid_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    uniforms: wgpu::Buffer,
    cube_vertices: wgpu::Buffer,
    cube_indices: wgpu::Buffer,
    cube_index_count: u32,
    edge_vertices: wgpu::Buffer,
    edge_vertex_count: u32,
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
            size: SLOT * SLOTS,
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
        let make_pipeline = |topology: wgpu::PrimitiveTopology, label: &str| {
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
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    cull_mode: if topology == wgpu::PrimitiveTopology::TriangleList {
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

        let (cube_verts, cube_idx) = cube_mesh();
        let edge_verts = cube_edges();
        let grid_verts = grid_lines();

        Self {
            solid_pipeline: make_pipeline(wgpu::PrimitiveTopology::TriangleList, "ainforge solid"),
            line_pipeline: make_pipeline(wgpu::PrimitiveTopology::LineList, "ainforge lines"),
            bind_group,
            uniforms,
            cube_index_count: cube_idx.len() as u32,
            cube_vertices: vertex_buffer(device, &cube_verts, "ainforge cube vertices"),
            cube_indices: index_buffer(device, &cube_idx),
            edge_vertex_count: edge_verts.len() as u32,
            edge_vertices: vertex_buffer(device, &edge_verts, "ainforge cube edges"),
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
        scene: FrameScene,
    ) {
        let view_proj = camera.view_proj(aspect);
        let light = if scene.sun_visible { 1.0 } else { 0.0 };
        let cube_model = Mat4::from_translation(scene.cube_location);
        // Outline is the same edges scaled a hair, so it reads as a
        // selection shell instead of z-fighting the faces.
        let outline_model = Mat4::from_scale_rotation_translation(
            Vec3::splat(1.015),
            glam::Quat::IDENTITY,
            scene.cube_location,
        );

        let slots = [
            // Grid and axes: unlit flag set, full vertex color.
            Uniforms {
                view_proj: view_proj.to_cols_array_2d(),
                model: Mat4::IDENTITY.to_cols_array_2d(),
                tint: [1.0, 1.0, 1.0, 1.0],
                light: [0.0, 1.0, 0.0, 0.0],
            },
            Uniforms {
                view_proj: view_proj.to_cols_array_2d(),
                model: cube_model.to_cols_array_2d(),
                tint: [1.0, 1.0, 1.0, 1.0],
                // Solid faces take sun shading; wireframe edges
                // are unlit so they read at full gray.
                light: [
                    light,
                    if scene.shading == Shading::Wireframe {
                        1.0
                    } else {
                        0.0
                    },
                    0.0,
                    0.0,
                ],
            },
            Uniforms {
                view_proj: view_proj.to_cols_array_2d(),
                model: outline_model.to_cols_array_2d(),
                // Forge orange #FF8A3D, selection only.
                tint: [1.0, 0.541, 0.239, 1.0],
                light: [0.0, 1.0, 0.0, 0.0],
            },
        ];
        for (i, slot) in slots.iter().enumerate() {
            queue.write_buffer(&self.uniforms, i as u64 * SLOT, bytemuck::bytes_of(slot));
        }

        // Grid first, then cube, then outline on top.
        pass.set_pipeline(&self.line_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[0]);
        pass.set_vertex_buffer(0, self.grid_vertices.slice(..));
        pass.draw(0..self.grid_vertex_count, 0..1);

        if scene.cube_visible {
            match scene.shading {
                Shading::Solid => {
                    pass.set_pipeline(&self.solid_pipeline);
                    pass.set_bind_group(0, &self.bind_group, &[SLOT as u32]);
                    pass.set_vertex_buffer(0, self.cube_vertices.slice(..));
                    pass.set_index_buffer(self.cube_indices.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..self.cube_index_count, 0, 0..1);
                }
                Shading::Wireframe => {
                    pass.set_pipeline(&self.line_pipeline);
                    pass.set_bind_group(0, &self.bind_group, &[SLOT as u32]);
                    pass.set_vertex_buffer(0, self.edge_vertices.slice(..));
                    pass.draw(0..self.edge_vertex_count, 0..1);
                }
            }
            if scene.cube_selected {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[(2 * SLOT) as u32]);
                pass.set_vertex_buffer(0, self.edge_vertices.slice(..));
                pass.draw(0..self.edge_vertex_count, 0..1);
            }
        }
    }
}

fn vertex_buffer(device: &wgpu::Device, verts: &[Vertex], label: &str) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(verts),
        usage: wgpu::BufferUsages::VERTEX,
    })
}

fn index_buffer(device: &wgpu::Device, indices: &[u16]) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ainforge cube indices"),
        contents: bytemuck::cast_slice(indices),
        usage: wgpu::BufferUsages::INDEX,
    })
}

/// Unit cube centered on the origin (half extent 1), one normal per
/// face. Light gray, so the black theme reads from the cube itself.
fn cube_mesh() -> (Vec<Vertex>, Vec<u16>) {
    let faces: [(Vec3, [Vec3; 4]); 6] = [
        // +X, -X, +Y, -Y, +Z, -Z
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
                Vec3::new(-1.0, 1.0, -1.0),
                Vec3::new(1.0, 1.0, -1.0),
                Vec3::new(1.0, -1.0, -1.0),
                Vec3::new(-1.0, -1.0, -1.0),
            ],
        ),
    ];
    let color = [0.78, 0.80, 0.83];
    let mut verts = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (normal, corners) in faces {
        let base = verts.len() as u16;
        for corner in corners {
            verts.push(Vertex {
                position: corner.to_array(),
                normal: normal.to_array(),
                color,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (verts, indices)
}

/// The 12 cube edges as line segments, light gray. Tint turns them
/// orange for the selection outline.
fn cube_edges() -> Vec<Vertex> {
    let c = [
        Vec3::new(-1.0, -1.0, -1.0),
        Vec3::new(1.0, -1.0, -1.0),
        Vec3::new(1.0, 1.0, -1.0),
        Vec3::new(-1.0, 1.0, -1.0),
        Vec3::new(-1.0, -1.0, 1.0),
        Vec3::new(1.0, -1.0, 1.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(-1.0, 1.0, 1.0),
    ];
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    let mut verts = Vec::with_capacity(24);
    for (a, b) in edges {
        for p in [c[a], c[b]] {
            verts.push(Vertex {
                position: p.to_array(),
                normal: [0.0, 0.0, 1.0],
                color: [0.85, 0.87, 0.90],
            });
        }
    }
    verts
}

/// Grid floor on Z=0, 20x20 units, with the X axis red and Y axis
/// green so orientation is readable at a glance.
fn grid_lines() -> Vec<Vertex> {
    const HALF: i32 = 10;
    let gray = [0.30, 0.32, 0.36];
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
        let x_color = if i == 0 { [0.35, 0.75, 0.35] } else { gray };
        let y_color = if i == 0 { [0.85, 0.32, 0.32] } else { gray };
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
