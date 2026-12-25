//! AinForge viewport renderer: grid floor, axis lines, scene
//! primitives in solid or wireframe shading, orange selection
//! outlines, and edit-mode meshes with selection overlays.
//!
//! Deliberately small. One mesh and one edge buffer per primitive
//! kind are built once; edited or modified objects carry a
//! [`DynamicMesh`] whose GPU buffers are cached by a caller-owned
//! version key and rebuilt only when that key changes, so a frame
//! with no mesh edits uploads only uniform blocks and the frame
//! cost stays flat on the Adreno 610.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use forge_core::mesh::{primitive_mesh, wireframe_edges, MeshData};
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

/// Geometry for an edited or modified object: flat-shaded
/// triangles plus the mesh's true edges (never triangulation
/// diagonals) for wireframe shading and the selection outline.
///
/// `key` is the caller's version stamp for this exact geometry.
/// The renderer caches GPU buffers by key and rebuilds only when
/// a key it has not seen arrives, so the app must hand out a
/// fresh key whenever the geometry changes and reuse the key
/// while it does not. Keys must not collide between objects.
#[derive(Clone, Debug)]
pub struct DynamicMesh {
    pub key: u64,
    pub data: Arc<MeshData>,
    pub edges: Arc<Vec<(Vec3, Vec3)>>,
}

/// Edit-mode selection overlay for the object being edited:
/// selected faces (orange tint), selected edges (orange lines),
/// and selected vertices (orange billboard quads, expanded in
/// the shader so they keep a constant screen size). The true
/// edges of the whole mesh draw as a gray wireframe under the
/// selection, taken from the object's [`DynamicMesh`] edges.
/// `key` follows the same version-stamp rule as
/// [`DynamicMesh::key`].
#[derive(Clone, Debug)]
pub struct EditOverlay {
    pub key: u64,
    pub faces: Arc<MeshData>,
    pub edges: Arc<Vec<(Vec3, Vec3)>>,
    pub vertices: Arc<Vec<Vec3>>,
}

/// One object to draw this frame. The app builds the model matrix
/// from forge-core state; the renderer never reads the scene.
///
/// `mesh` is `None` for a pristine primitive, which draws from
/// the shared per-kind buffers exactly as before edit mode
/// existed. `local_center` / `half_extents` describe the drawn
/// geometry's local bounds for the blob contact shadow: the
/// primitive half extents around the origin for pristine
/// objects, the evaluated mesh bounds for edited ones.
#[derive(Clone, Debug)]
pub struct DrawObject {
    pub kind: PrimitiveKind,
    pub model: Mat4,
    pub selected: bool,
    pub mesh: Option<DynamicMesh>,
    pub local_center: Vec3,
    pub half_extents: Vec3,
    pub overlay: Option<EditOverlay>,
    /// Modifier-evaluated edges ghosted behind the edit cage
    /// (edit mode only); only `edges` are drawn.
    pub ghost: Option<DynamicMesh>,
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
    /// Camera right in xyz; w is the edit-mode vertex point
    /// half-size in world units (0 for every other draw).
    right: [f32; 4],
    /// Camera up in xyz; w unused.
    up: [f32; 4],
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
/// The same shape serves a cached [`DynamicMesh`].
struct PrimitiveBuffers {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    edge_vertices: wgpu::Buffer,
    edge_vertex_count: u32,
}

/// GPU buffers for one cached [`EditOverlay`].
struct OverlayBuffers {
    face_vertices: wgpu::Buffer,
    face_indices: wgpu::Buffer,
    face_index_count: u32,
    edge_vertices: wgpu::Buffer,
    edge_vertex_count: u32,
    point_vertices: wgpu::Buffer,
    point_vertex_count: u32,
}

/// Uniform slots assigned to one object this frame; `u32::MAX`
/// means the draw does not happen.
#[derive(Clone, Copy)]
struct Slots {
    object: u32,
    outline: u32,
    shadow: u32,
    /// Edit-mode true-edge wireframe over the solid.
    wire: u32,
    faces: u32,
    edges: u32,
    points: u32,
    ghost: u32,
}

pub struct Renderer {
    /// Kept so dynamic mesh buffers can be built when a new
    /// version key arrives mid-session. `wgpu::Device` is a
    /// cheap handle clone.
    device: wgpu::Device,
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
    /// Edit-mode selected-face tint and vertex points: triangles
    /// without culling (a selected plane face tints from both
    /// sides), depth-tested with the outline's camera pull,
    /// never writing depth.
    overlay_pipeline: wgpu::RenderPipeline,
    /// Reused per-frame staging so drawing allocates nothing.
    staging: Vec<u8>,
    assignments: Vec<Slots>,
    bind_group: wgpu::BindGroup,
    uniforms: wgpu::Buffer,
    /// Indexed by `kind_index`: Cube, Sphere, Cylinder, Cone,
    /// Plane, Torus.
    primitives: [PrimitiveBuffers; 6],
    /// Dynamic mesh buffers by caller version key. Entries not
    /// drawn in a frame are dropped, so hiding or deleting an
    /// edited object frees its buffers and showing it again
    /// rebuilds once.
    dynamic: HashMap<u64, PrimitiveBuffers>,
    overlays: HashMap<u64, OverlayBuffers>,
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
            device: device.clone(),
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
            overlay_pipeline: make_pipeline(
                wgpu::PrimitiveTopology::TriangleList,
                false,
                false,
                wgpu::CompareFunction::LessEqual,
                "ainforge edit overlay",
            ),
            staging: Vec::with_capacity(4 * SLOT as usize),
            assignments: Vec::new(),
            bind_group,
            uniforms,
            primitives,
            dynamic: HashMap::new(),
            overlays: HashMap::new(),
            grid_vertex_count: grid_verts.len() as u32,
            grid_vertices: vertex_buffer(device, &grid_verts, "ainforge grid"),
        }
    }

    /// Builds GPU buffers for dynamic meshes / overlays whose
    /// version key is new, and drops buffers not drawn this
    /// frame. This is the only place mesh geometry uploads: an
    /// unchanged key costs one hash lookup per object.
    fn sync_dynamic(&mut self, scene: &FrameScene) {
        let mut seen_meshes = HashSet::new();
        let mut seen_overlays = HashSet::new();
        for object in &scene.objects {
            if let Some(mesh) = &object.mesh {
                seen_meshes.insert(mesh.key);
                if !self.dynamic.contains_key(&mesh.key) {
                    let buffers = mesh_buffers(&self.device, &mesh.data, &mesh.edges);
                    self.dynamic.insert(mesh.key, buffers);
                }
            }
            if let Some(ghost) = &object.ghost {
                seen_meshes.insert(ghost.key);
                if !self.dynamic.contains_key(&ghost.key) {
                    let buffers = mesh_buffers(&self.device, &ghost.data, &ghost.edges);
                    self.dynamic.insert(ghost.key, buffers);
                }
            }
            if let Some(overlay) = &object.overlay {
                seen_overlays.insert(overlay.key);
                if !self.overlays.contains_key(&overlay.key) {
                    let buffers = overlay_buffers(&self.device, overlay);
                    self.overlays.insert(overlay.key, buffers);
                }
            }
        }
        self.dynamic.retain(|key, _| seen_meshes.contains(key));
        self.overlays.retain(|key, _| seen_overlays.contains(key));
    }

    /// Draws one frame into the pass. The caller sets viewport and
    /// scissor to the center rect first, so nothing draws under the
    /// panels. `viewport_height_px` is the render-target height
    /// of that rect, used to size edit-mode vertex points in
    /// screen pixels whatever the quality tier.
    pub fn draw(
        &mut self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        camera: &OrbitCamera,
        aspect: f32,
        viewport_height_px: f32,
        scene: &FrameScene,
    ) {
        self.sync_dynamic(scene);
        let view_proj = camera.view_proj(aspect).to_cols_array_2d();
        let eye = camera.eye();
        let (right, up, _) = camera.basis();
        // light.x is sun strength; a hidden sun flattens shading.
        let sun = if scene.sun_visible { 1.0 } else { 0.0 };
        // Stage every uniform slot, then upload once. Per-object
        // write_buffer calls were a measurable frame cost on the
        // phone; one batched upload of a few hundred bytes is not.
        let mut staging = std::mem::take(&mut self.staging);
        staging.clear();
        let push_slot = |staging: &mut Vec<u8>,
                         model: Mat4,
                         tint: [f32; 4],
                         light: [f32; 4],
                         point_half_size: f32| {
            let uniforms = Uniforms {
                view_proj,
                model: model.to_cols_array_2d(),
                tint,
                light,
                camera: [eye.x, eye.y, eye.z, 0.0],
                right: [right.x, right.y, right.z, point_half_size],
                up: [up.x, up.y, up.z, 0.0],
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
            0.0,
        );

        // Assign slots: object, optional outline, optional
        // contact shadow, optional edit overlay draws. Objects
        // past the cap are skipped; the overlay belongs to the
        // one object being edited, so it adds at most four slots
        // and the object cap behavior is unchanged.
        let mut assignments = std::mem::take(&mut self.assignments);
        assignments.clear();
        let mut next_slot = 1usize;
        // Takes the next slot and stages its uniforms, or
        // u32::MAX when the slot buffer is full.
        macro_rules! take_slot {
            ($model:expr, $tint:expr, $light:expr, $point:expr) => {
                if next_slot < MAX_SLOTS {
                    let slot = next_slot as u32;
                    next_slot += 1;
                    push_slot(&mut staging, $model, $tint, $light, $point);
                    slot
                } else {
                    u32::MAX
                }
            };
        }
        for object in &scene.objects {
            if next_slot >= MAX_SLOTS {
                break;
            }
            let unlit = if scene.shading == Shading::Wireframe {
                1.0
            } else {
                0.0
            };
            // Mode 4 = edit cage: fragment shader tints
            // backfaces so an open shell's inside reads apart
            // from its outside.
            let object_mode = if object.overlay.is_some() { 4.0 } else { 0.0 };
            let mut slots = Slots {
                object: take_slot!(
                    object.model,
                    [1.0, 1.0, 1.0, 1.0],
                    [sun, unlit, 0.0, object_mode],
                    0.0
                ),
                outline: u32::MAX,
                shadow: u32::MAX,
                wire: u32::MAX,
                faces: u32::MAX,
                edges: u32::MAX,
                points: u32::MAX,
                ghost: u32::MAX,
            };

            // Outline is the feature edges (true edges for a
            // dynamic mesh) at the exact model transform. The old
            // 1.02 scale about the origin offset thin or
            // off-center shapes and still z-fought at grazing
            // angles, which read as dashed orange. Mode 2 in
            // light.w makes the shader pull the line toward the
            // camera instead (see shader.wgsl), so visible edges
            // stay solid while hidden edges remain occluded.
            // Forge orange. In edit mode the overlay replaces the
            // outline: the whole cage is already outlined gray.
            if object.selected && object.overlay.is_none() {
                slots.outline = take_slot!(
                    object.model,
                    [1.0, 0.541, 0.239, 1.0],
                    [0.0, 1.0, 0.0, 2.0],
                    0.0
                );
            }

            // Blob contact shadow: soft radial stain on the floor
            // under the object, sized from its world AABB footprint
            // (see blob_shadow). Cheap grounding so objects do not
            // look like they float; real shadow maps arrive with
            // lights in Phase 3. The footprint centers on the
            // drawn geometry's local bounds, so an extruded shape
            // shadows where it actually is.
            if scene.shading == Shading::Solid {
                let bounds_model = object.model * Mat4::from_translation(object.local_center);
                if let Some(blob) = blob_shadow(bounds_model, object.half_extents) {
                    let shadow_model = Mat4::from_scale_rotation_translation(
                        Vec3::new(blob.half.x, blob.half.y, 1.0),
                        glam::Quat::IDENTITY,
                        blob.center,
                    );
                    // light.w = 1 selects the radial falloff in
                    // the fragment shader; no hard rectangle edge.
                    slots.shadow = take_slot!(
                        shadow_model,
                        [0.0, 0.0, 0.0, blob.alpha],
                        [0.0, 1.0, 0.0, 1.0],
                        0.0
                    );
                }
            }

            if let Some(overlay) = &object.overlay {
                // True-edge wireframe over the solid. In wireframe
                // shading the main draw is already those edges.
                if scene.shading == Shading::Solid {
                    slots.wire = take_slot!(
                        object.model,
                        [0.42, 0.44, 0.48, 0.9],
                        [0.0, 1.0, 0.0, 2.0],
                        0.0
                    );
                }
                if !overlay.faces.indices.is_empty() {
                    // Selected faces: translucent forge orange,
                    // pulled toward the camera like the outline
                    // so the tint sits on the face it marks.
                    slots.faces = take_slot!(
                        object.model,
                        [1.0, 0.45, 0.15, 0.55],
                        [0.0, 1.0, 0.0, 2.0],
                        0.0
                    );
                }
                if !overlay.edges.is_empty() {
                    slots.edges = take_slot!(
                        object.model,
                        [1.0, 0.75, 0.2, 1.0],
                        [0.0, 1.0, 0.0, 2.0],
                        0.0
                    );
                }
                if !overlay.vertices.is_empty() {
                    // Vertex points: billboard quads expanded in
                    // the shader (mode 3). Half-size in world
                    // units for a ~12px point at the object's
                    // depth, so points stay visible at any
                    // zoom and quality tier.
                    let center = object.model.transform_point3(object.local_center);
                    let distance = (center - eye).length().max(0.1);
                    let half_size = distance * (0.4_f32).tan() * 6.0 / viewport_height_px.max(1.0);
                    slots.points = take_slot!(
                        object.model,
                        [1.0, 0.541, 0.239, 1.0],
                        [0.0, 1.0, 0.0, 3.0],
                        half_size
                    );
                }
            }
            if object.ghost.is_some() {
                slots.ghost = take_slot!(
                    object.model,
                    [0.25, 0.85, 0.8, 0.4],
                    [0.0, 1.0, 0.0, 2.0],
                    0.0
                );
            }
            assignments.push(slots);
        }
        queue.write_buffer(&self.uniforms, 0, &staging);

        // Grid first, then shadows, objects, outlines and the
        // edit overlay on top.
        pass.set_pipeline(&self.line_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[0]);
        pass.set_vertex_buffer(0, self.grid_vertices.slice(..));
        pass.draw(0..self.grid_vertex_count, 0..1);

        let plane = &self.primitives[kind_index(PrimitiveKind::Plane)];
        for slots in &assignments {
            if slots.shadow != u32::MAX {
                pass.set_pipeline(&self.shadow_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[slots.shadow * SLOT as u32]);
                pass.set_vertex_buffer(0, plane.vertices.slice(..));
                pass.set_index_buffer(plane.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..plane.index_count, 0, 0..1);
            }
        }

        for (object, slots) in scene.objects.iter().zip(&assignments) {
            // Dynamic buffers for edited/modified objects, the
            // shared primitive buffers otherwise. sync_dynamic
            // built every key in this frame, so the lookup holds.
            let buffers = match &object.mesh {
                Some(mesh) => &self.dynamic[&mesh.key],
                None => &self.primitives[kind_index(object.kind)],
            };
            let offset = slots.object * SLOT as u32;
            match scene.shading {
                Shading::Solid => {
                    if matches!(object.kind, PrimitiveKind::Plane) || object.overlay.is_some() {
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
            if slots.outline != u32::MAX {
                pass.set_pipeline(&self.outline_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[slots.outline * SLOT as u32]);
                pass.set_vertex_buffer(0, buffers.edge_vertices.slice(..));
                pass.draw(0..buffers.edge_vertex_count, 0..1);
            }
            if slots.wire != u32::MAX {
                pass.set_pipeline(&self.outline_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[slots.wire * SLOT as u32]);
                pass.set_vertex_buffer(0, buffers.edge_vertices.slice(..));
                pass.draw(0..buffers.edge_vertex_count, 0..1);
            }
            if slots.ghost != u32::MAX {
                if let Some(ghost) = &object.ghost {
                    let ghost_buffers = &self.dynamic[&ghost.key];
                    pass.set_pipeline(&self.outline_pipeline);
                    pass.set_bind_group(0, &self.bind_group, &[slots.ghost * SLOT as u32]);
                    pass.set_vertex_buffer(0, ghost_buffers.edge_vertices.slice(..));
                    pass.draw(0..ghost_buffers.edge_vertex_count, 0..1);
                }
            }
            if let Some(overlay) = &object.overlay {
                let overlay_buffers = &self.overlays[&overlay.key];
                if slots.faces != u32::MAX {
                    pass.set_pipeline(&self.overlay_pipeline);
                    pass.set_bind_group(0, &self.bind_group, &[slots.faces * SLOT as u32]);
                    pass.set_vertex_buffer(0, overlay_buffers.face_vertices.slice(..));
                    pass.set_index_buffer(
                        overlay_buffers.face_indices.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    pass.draw_indexed(0..overlay_buffers.face_index_count, 0, 0..1);
                }
                if slots.edges != u32::MAX {
                    pass.set_pipeline(&self.outline_pipeline);
                    pass.set_bind_group(0, &self.bind_group, &[slots.edges * SLOT as u32]);
                    pass.set_vertex_buffer(0, overlay_buffers.edge_vertices.slice(..));
                    pass.draw(0..overlay_buffers.edge_vertex_count, 0..1);
                }
                if slots.points != u32::MAX {
                    pass.set_pipeline(&self.overlay_pipeline);
                    pass.set_bind_group(0, &self.bind_group, &[slots.points * SLOT as u32]);
                    pass.set_vertex_buffer(0, overlay_buffers.point_vertices.slice(..));
                    pass.draw(0..overlay_buffers.point_vertex_count, 0..1);
                }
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

/// Solid-mesh vertices in one flat color. Normals ride along
/// for the sun shading; overlay tints ignore them (unlit).
fn mesh_vertices(mesh: &MeshData, color: [f32; 3]) -> Vec<Vertex> {
    mesh.positions
        .iter()
        .zip(&mesh.normals)
        .map(|(position, normal)| Vertex {
            position: position.to_array(),
            normal: normal.to_array(),
            color,
            data: [0.0, 0.0],
        })
        .collect()
}

/// Line-list vertices for a set of edges in one flat color.
fn edge_vertices(edges: &[(Vec3, Vec3)], color: [f32; 3]) -> Vec<Vertex> {
    let mut verts = Vec::with_capacity(edges.len() * 2);
    for (a, b) in edges {
        for p in [a, b] {
            verts.push(Vertex {
                position: p.to_array(),
                normal: [0.0, 0.0, 1.0],
                color,
                data: [0.0, 0.0],
            });
        }
    }
    verts
}

/// Two triangles per selected vertex, centered on the vertex.
/// The corner signs ride in `data`; the shader expands them
/// along the camera right/up axes (mode 3), because wgpu point
/// size is one pixel on the phone drivers and a 1px vertex is
/// not a thumb target. Color is white: the orange comes from
/// the uniform tint.
fn point_quad_vertices(points: &[Vec3]) -> Vec<Vertex> {
    const CORNERS: [[f32; 2]; 6] = [
        [-1.0, -1.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [-1.0, -1.0],
        [1.0, 1.0],
        [-1.0, 1.0],
    ];
    let mut verts = Vec::with_capacity(points.len() * CORNERS.len());
    for point in points {
        for corner in CORNERS {
            verts.push(Vertex {
                position: point.to_array(),
                normal: [0.0, 0.0, 1.0],
                color: [1.0, 1.0, 1.0],
                data: corner,
            });
        }
    }
    verts
}

/// Builds the solid mesh and edge lines for one primitive kind from
/// forge-core's CPU geometry.
fn primitive_buffers(device: &wgpu::Device, kind: PrimitiveKind) -> PrimitiveBuffers {
    mesh_buffers(device, &primitive_mesh(kind), &wireframe_edges(kind))
}

/// Builds GPU buffers for one dynamic (edited/modified) mesh.
/// Runs only when the mesh's version key changes.
fn mesh_buffers(
    device: &wgpu::Device,
    mesh: &MeshData,
    edges: &[(Vec3, Vec3)],
) -> PrimitiveBuffers {
    let verts = mesh_vertices(mesh, FACE_COLOR);
    let edge_verts = edge_vertices(edges, EDGE_COLOR);
    PrimitiveBuffers {
        index_count: mesh.indices.len() as u32,
        vertices: vertex_buffer(device, &verts, "ainforge mesh vertices"),
        indices: index_buffer(device, &mesh.indices),
        edge_vertex_count: edge_verts.len() as u32,
        edge_vertices: vertex_buffer(device, &edge_verts, "ainforge mesh edges"),
    }
}

/// Builds GPU buffers for one edit-mode selection overlay.
/// Face and edge colors are white; the orange and its alpha
/// come from the uniform tint, so one buffer set serves every
/// selection state.
fn overlay_buffers(device: &wgpu::Device, overlay: &EditOverlay) -> OverlayBuffers {
    let face_verts = mesh_vertices(&overlay.faces, [1.0, 1.0, 1.0]);
    let edge_verts = edge_vertices(&overlay.edges, [1.0, 1.0, 1.0]);
    let point_verts = point_quad_vertices(&overlay.vertices);
    OverlayBuffers {
        face_index_count: overlay.faces.indices.len() as u32,
        face_vertices: vertex_buffer(device, &face_verts, "ainforge overlay faces"),
        face_indices: index_buffer(device, &overlay.faces.indices),
        edge_vertex_count: edge_verts.len() as u32,
        edge_vertices: vertex_buffer(device, &edge_verts, "ainforge overlay edges"),
        point_vertex_count: point_verts.len() as u32,
        point_vertices: vertex_buffer(device, &point_verts, "ainforge overlay points"),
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

    #[test]
    fn dynamic_vertex_builders_keep_counts_and_colors() {
        // Edited cube through the real core path: flat-shaded
        // triangles plus the 12 true edges, no diagonals.
        let mesh = forge_core::EditMesh::from_primitive(PrimitiveKind::Cube);
        let data = mesh.to_mesh_data();
        let verts = mesh_vertices(&data, FACE_COLOR);
        assert_eq!(verts.len(), data.positions.len());
        assert!(verts.iter().all(|v| v.color == FACE_COLOR));
        let edges = edge_vertices(
            &mesh
                .edges()
                .iter()
                .map(|&(a, b)| (mesh.vertices[a as usize], mesh.vertices[b as usize]))
                .collect::<Vec<_>>(),
            EDGE_COLOR,
        );
        assert_eq!(edges.len(), 24);
    }

    #[test]
    fn point_quads_carry_corner_signs() {
        let verts = point_quad_vertices(&[Vec3::new(1.0, 2.0, 3.0), Vec3::ZERO]);
        assert_eq!(verts.len(), 12);
        // Every vertex sits on its point; expansion is the
        // shader's job, driven by the corner signs in data.
        assert!(verts[..6].iter().all(|v| v.position == [1.0, 2.0, 3.0]));
        let signs: Vec<[f32; 2]> = verts[..6].iter().map(|v| v.data).collect();
        assert!(signs.contains(&[-1.0, -1.0]));
        assert!(signs.contains(&[1.0, 1.0]));
        assert!(point_quad_vertices(&[]).is_empty());
    }

    #[test]
    fn uniforms_fit_the_slot() {
        // The dynamic-offset slot is 256 bytes; the uniform
        // block (with camera right/up for vertex points) must
        // stay inside it.
        assert!(std::mem::size_of::<Uniforms>() <= SLOT as usize);
    }
}
