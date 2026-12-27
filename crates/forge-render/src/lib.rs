//! AinForge viewport renderer: grid floor, axis lines, scene
//! primitives in solid or wireframe shading, orange selection
//! outlines, and edit-mode meshes with selection overlays.
//!
//! Solid shading is PBR-ish (GGX-lite specular, fresnel,
//! hemisphere ambient) with per-object material slots, image
//! textures, up to [`MAX_LIGHTS`] lights and [`MAX_SHADOW_LIGHTS`]
//! shadow maps. The blob contact shadow only draws when no
//! shadow-casting light is rendered. [`Renderer::render_png`]
//! renders the same scene offscreen for the Render button and
//! gallery thumbnails.
//!
//! Deliberately small. One mesh and one edge buffer per primitive
//! kind are built once; edited or modified objects carry a
//! [`DynamicMesh`] whose GPU buffers are cached by a caller-owned
//! version key and rebuilt only when that key changes, so a frame
//! with no mesh edits uploads only uniform blocks and the frame
//! cost stays flat on the Adreno 610. Shadow maps are cached the
//! same way: a map re-renders only when its light, the scene
//! bounds, or a caster's transform/geometry changes, so orbiting
//! the camera (the shadow camera is scene-fitted, not
//! camera-fitted) never re-renders a shadow pass. Call order
//! per frame:
//! [`Renderer::prepare`] (uniforms, textures, shadow passes into
//! the encoder), then [`Renderer::draw`] inside the main pass.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use forge_core::mesh::{primitive_mesh, wireframe_edges, MeshData};
use forge_core::{
    encode_png, world_aabb_from_model, LightKind, Material, MaterialId, NodeGraph, NodeKind,
    TextureData, ViewCamera,
};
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
    /// Per-vertex colors parallel to `data.positions`
    /// (weight-paint overlay). When present and length-matched
    /// the object draws unlit vertex colors (shader mode 6)
    /// instead of its material.
    pub colors: Option<Arc<Vec<[f32; 3]>>>,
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
    /// Primitive kind for meshes; `None` for curve/text,
    /// which always carry a dynamic evaluated mesh.
    pub kind: Option<PrimitiveKind>,
    pub model: Mat4,
    pub selected: bool,
    /// Draw the orange edge outline. Separate from `selected`:
    /// a solid sculpt cage is selected but draws no outline.
    pub outline: bool,
    pub mesh: Option<DynamicMesh>,
    pub local_center: Vec3,
    pub half_extents: Vec3,
    pub overlay: Option<EditOverlay>,
    /// Modifier-evaluated edges ghosted behind the edit cage
    /// (edit mode only); only `edges` are drawn.
    pub ghost: Option<DynamicMesh>,
    /// Material library ids for this object's slots, in slot
    /// order. Face slot indices in the mesh pick from this list;
    /// empty (hand-built scenes) falls back to the first library
    /// material, then to the default gray.
    pub material_slots: Vec<MaterialId>,
}

/// One library material as the renderer needs it. Texture pixels
/// ride behind the shared `Arc`, so cloning the library into a
/// frame is cheap and the GPU upload cache keys on the `Arc`.
#[derive(Clone, Debug)]
pub struct RenderMaterial {
    pub id: MaterialId,
    /// Linear RGBA; alpha below 1 draws in the transparent pass.
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// Linear RGB emissive color.
    pub emissive: [f32; 3],
    pub emissive_strength: f32,
    pub texture: Option<Arc<TextureData>>,
    /// Material node graph (Phase 6); `None` shades flat.
    /// Behind an `Arc` so cloning the library into a frame
    /// stays cheap.
    pub node_graph: Option<Arc<NodeGraph>>,
}

impl From<&Material> for RenderMaterial {
    fn from(material: &Material) -> Self {
        Self {
            id: material.id,
            base_color: material.base_color,
            metallic: material.metallic,
            roughness: material.roughness,
            emissive: material.emissive,
            emissive_strength: material.emissive_strength,
            texture: material.texture.clone(),
            node_graph: material.node_graph.clone().map(Arc::new),
        }
    }
}

impl RenderMaterial {
    /// Fallback when a slot points at a missing library entry.
    fn default_gray() -> Self {
        Self {
            id: MaterialId(u32::MAX),
            base_color: [0.55, 0.57, 0.60, 1.0],
            metallic: 0.0,
            roughness: 0.55,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 1.0,
            texture: None,
            node_graph: None,
        }
    }

    fn is_transparent(&self) -> bool {
        if self.base_color[3] < 0.999 {
            return true;
        }
        // Same UV sampling rule as forge-core Material.
        match &self.node_graph {
            Some(graph) => [[0.5, 0.5], [0.25, 0.25], [0.75, 0.75], [0.25, 0.75]]
                .iter()
                .any(|uv| {
                    graph
                        .evaluate_cpu(*uv, 1.0)
                        .is_ok_and(|sample| sample.alpha < 0.999)
                }),
            None => false,
        }
    }
}

/// One light to shade with, already in world space. The app
/// passes effectively-visible lights in scene order; the
/// renderer shades with the first [`MAX_LIGHTS`] and gives
/// shadow maps to the first [`MAX_SHADOW_LIGHTS`] sun/spot
/// lights with `cast_shadow` set. Point lights never cast
/// (a cube shadow map is six scene renders; not on this GPU).
#[derive(Clone, Copy, Debug)]
pub struct RenderLight {
    pub kind: LightKind,
    pub position: Vec3,
    /// Shine direction (sun/spot), normalized.
    pub direction: Vec3,
    /// Linear RGB.
    pub color: [f32; 3],
    pub strength: f32,
    /// Point/spot falloff range in world units.
    pub radius: f32,
    /// Spot outer cone half-angle in degrees.
    pub cone_deg: f32,
    pub cast_shadow: bool,
}

/// Lights shaded per frame. Fragment cost grows with each one,
/// so the cap is a phone-budget choice, not a format limit.
pub const MAX_LIGHTS: usize = 8;
/// Shadow maps rendered per frame (sun/spot only).
pub const MAX_SHADOW_LIGHTS: usize = 2;

/// What one frame needs to know about the scene.
#[derive(Clone, Debug)]
pub struct FrameScene {
    pub objects: Vec<DrawObject>,
    pub materials: Vec<RenderMaterial>,
    pub lights: Vec<RenderLight>,
    /// Solid draws the ground plane, shadow maps (or the blob
    /// contact shadow when no light casts), and lit materials.
    /// Wireframe draws none of those. This is the only switch
    /// for ground/contact shading: edit/sculpt mode reaches the
    /// renderer only as overlay/cage geometry plus
    /// `interaction_drag`, so it keeps full shadow/contact
    /// shading as long as the caller passes Solid.
    pub shading: Shading,
    /// Shadow map edge size from the quality tier
    /// (512 / 1024 / 2048).
    pub shadow_map_size: u32,
    /// Grid + axes. Off for render PNGs.
    pub show_grid: bool,
    /// A gizmo/sculpt/edit drag is under the finger. Shadow
    /// maps throttle to [`SHADOW_DRAG_INTERVAL`] while it is
    /// set (the drag invalidates the cache every frame, and
    /// re-rendering 1024px depth maps per frame was the
    /// 21-35 FPS drag cost on the test phone); the first
    /// frame after release renders immediately.
    pub interaction_drag: bool,
}

/// Minimum interval between shadow-map re-renders during an
/// interaction drag (10 Hz). Shadows lag the drag by at most
/// this long and catch up on release.
pub const SHADOW_DRAG_INTERVAL: Duration = Duration::from_millis(100);

/// Pure throttle decision, unit-tested: render when not
/// dragging, when no map exists yet, or when the interval
/// has elapsed since the last shadow render.
pub fn shadow_render_due(dragging: bool, has_map: bool, since_last: Option<Duration>) -> bool {
    if !dragging || !has_map {
        return true;
    }
    since_last.is_none_or(|elapsed| elapsed >= SHADOW_DRAG_INTERVAL)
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
    /// Box-projected UV from forge-core; (0, 0) for lines.
    uv: [f32; 2],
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
    /// Material base color, linear RGBA.
    material: [f32; 4],
    /// Metallic, roughness, emissive strength, unused.
    material_params: [f32; 4],
    /// Emissive color, linear RGB; w unused.
    emissive: [f32; 4],
}

/// One light in the group-1 uniform; layout mirrors
/// `shader.wgsl` exactly (four vec4s).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LightUniform {
    position_type: [f32; 4],
    direction_range: [f32; 4],
    color_strength: [f32; 4],
    spot_shadow: [f32; 4],
}

/// Group-1 uniform: lights, shadow view-projections, params.
/// Layout mirrors `shader.wgsl` exactly.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LightsUniform {
    lights: [LightUniform; MAX_LIGHTS],
    shadow_view_proj: [[[f32; 4]; 4]; MAX_SHADOW_LIGHTS],
    /// Light count, shadow count, ambient strength, shadow
    /// map size in texels.
    params: [f32; 4],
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
/// Forge orange (#FF8A3D) in linear space, for the sRGB target.
const OUTLINE_COLOR: [f32; 4] = [1.0, 0.254, 0.047, 1.0];
/// Screen directions the mesh is shifted in to form its outline.
const SILHOUETTE_SHIFTS: [(f32, f32); 8] = [
    (1.0, 0.0),
    (-1.0, 0.0),
    (0.0, 1.0),
    (0.0, -1.0),
    (0.707, 0.707),
    (-0.707, 0.707),
    (0.707, -0.707),
    (-0.707, -0.707),
];
const SILHOUETTE_SLOTS: u32 = SILHOUETTE_SHIFTS.len() as u32 + 1;
const MAX_SLOTS: usize = 4096;

/// Most meshes that can draw in one frame: every slot except
/// the grid/ground slots and a margin for outlines, overlays
/// and extra material groups (a multi-slot object uses one
/// slot per used material group). This is the shared object
/// cap — the editor UI reads this constant instead of keeping
/// its own copy, so the two cannot drift. A hand-edited scene
/// past the slot budget skips the draws that do not fit rather
/// than failing the frame.
pub const MAX_RENDERABLE_OBJECTS: usize = MAX_SLOTS - 64;

/// Solid face color: mid gray. The surface format is sRGB, so
/// shader values are linear and display brighter than written;
/// the old 0.68 face with a 0.81 peak shade displayed near-white
/// on the top face. These values keep the top face clearly gray.
const FACE_COLOR: [f32; 3] = [0.60, 0.62, 0.65];
const EDGE_COLOR: [f32; 3] = [0.62, 0.64, 0.67];

/// Flat-material stub spliced into the shader when a material
/// has no node graph: the pre-Phase-6 shading values, so flat
/// materials render exactly as before.
const FLAT_NODE_WGSL: &str = "\
struct NodeMaterial {\n    \
    base_color: vec4<f32>,\n    \
    metallic: f32,\n    \
    roughness: f32,\n    \
    emissive: vec3<f32>,\n    \
    alpha: f32,\n    \
    bump: f32,\n\
}\n\
fn ainforge_node_material(\n    \
    uv: vec2<f32>,\n    \
    view_dot: f32,\n    \
    tex_color: vec4<f32>,\n\
) -> NodeMaterial {\n    \
    var m: NodeMaterial;\n    \
    let base = u.material * tex_color;\n    \
    m.base_color = base;\n    \
    m.metallic = u.material_params.x;\n    \
    m.roughness = u.material_params.y;\n    \
    m.emissive = u.emissive.rgb * u.material_params.z;\n    \
    m.alpha = base.a;\n    \
    m.bump = 0.0;\n    \
    return m;\n\
}\n";

const NODE_GRAPH_MARKER: &str = "// __AINFORGE_NODE_GRAPH__";

/// Full viewport shader source for one material: the base
/// shader with the flat stub (`None`) or the graph's
/// generated WGSL spliced at the marker. Validated with Naga
/// so a bad graph is a clean error here, never a driver
/// validation failure mid-frame.
pub fn node_shader_source(graph: Option<&NodeGraph>) -> Result<String, String> {
    let snippet = match graph {
        Some(graph) => graph.to_wgsl()?,
        None => FLAT_NODE_WGSL.to_string(),
    };
    let source = include_str!("shader.wgsl").replace(NODE_GRAPH_MARKER, &snippet);
    let module = naga::front::wgsl::parse_str(&source)
        .map_err(|error| format!("node shader does not parse: {error}"))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| format!("node shader does not validate: {error}"))?;
    Ok(source)
}

/// Stable hash of everything in a graph that changes its
/// WGSL: node ids, kinds and parameters, and connections.
/// Canvas positions and names are layout only and excluded,
/// so dragging a node never recompiles a pipeline.
pub fn node_graph_hash(graph: &NodeGraph) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for node in &graph.nodes {
        node.id.0.hash(&mut hasher);
        match node.kind {
            NodeKind::Output => 0u8.hash(&mut hasher),
            NodeKind::Color { rgba } => {
                1u8.hash(&mut hasher);
                rgba.map(f32::to_bits).hash(&mut hasher);
            }
            NodeKind::Value { value } => {
                2u8.hash(&mut hasher);
                value.to_bits().hash(&mut hasher);
            }
            NodeKind::MixColor { factor } => {
                3u8.hash(&mut hasher);
                factor.to_bits().hash(&mut hasher);
            }
            NodeKind::Noise { scale, detail } => {
                4u8.hash(&mut hasher);
                scale.to_bits().hash(&mut hasher);
                detail.to_bits().hash(&mut hasher);
            }
            NodeKind::Gradient => 5u8.hash(&mut hasher),
            NodeKind::Checker {
                scale,
                color_a,
                color_b,
            } => {
                6u8.hash(&mut hasher);
                scale.to_bits().hash(&mut hasher);
                color_a.map(f32::to_bits).hash(&mut hasher);
                color_b.map(f32::to_bits).hash(&mut hasher);
            }
            NodeKind::ImageTexture => 7u8.hash(&mut hasher),
            NodeKind::Bump { strength } => {
                8u8.hash(&mut hasher);
                strength.to_bits().hash(&mut hasher);
            }
            NodeKind::Math { op } => {
                9u8.hash(&mut hasher);
                op.label().hash(&mut hasher);
            }
            NodeKind::Fresnel { power } => {
                10u8.hash(&mut hasher);
                power.to_bits().hash(&mut hasher);
            }
        }
    }
    for connection in &graph.connections {
        connection.from_node.0.hash(&mut hasher);
        connection.from_socket.hash(&mut hasher);
        connection.to_node.0.hash(&mut hasher);
        connection.to_socket.hash(&mut hasher);
    }
    hasher.finish()
}

/// Most distinct node-graph pipeline sets kept. Each set is
/// four pipelines (solid/transparent x culled/double-sided);
/// past the cap the least recently used set that is not in
/// the current frame is evicted, and a frame with more
/// distinct graphs than the cap draws the extras flat (with a
/// status message) instead of thrashing compiles.
pub const MAX_NODE_PIPELINE_SETS: usize = 16;

struct NodePipelines {
    solid: wgpu::RenderPipeline,
    solid_double_sided: wgpu::RenderPipeline,
    transparent: wgpu::RenderPipeline,
    transparent_double_sided: wgpu::RenderPipeline,
}

/// The varying half of a viewport pipeline; everything else
/// (vertex layout, blending, depth format) is shared.
struct PipelineSpec<'a> {
    topology: wgpu::PrimitiveTopology,
    cull_back_faces: bool,
    depth_write: bool,
    depth_compare: wgpu::CompareFunction,
    color_write: wgpu::ColorWrites,
    label: &'a str,
    bias: wgpu::DepthBiasState,
}

fn build_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    surface_format: wgpu::TextureFormat,
    spec: PipelineSpec<'_>,
) -> wgpu::RenderPipeline {
    let PipelineSpec {
        topology,
        cull_back_faces,
        depth_write,
        depth_compare,
        label,
        color_write,
        bias,
    } = spec;
    let vertex_layout = Some(wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32x2,
            4 => Float32x2
        ],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: std::slice::from_ref(&vertex_layout),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: surface_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: color_write,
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
            bias,
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// GPU buffers for one primitive kind, built once at startup.
/// The same shape serves a cached [`DynamicMesh`].
/// One material-slot run inside a sorted index buffer.
#[derive(Clone, Copy)]
struct IndexGroup {
    slot: u16,
    start: u32,
    count: u32,
}

struct PrimitiveBuffers {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    /// Index runs grouped by material slot, sorted so each
    /// group draws with one material uniform. The full buffer
    /// still draws in one call for shadow/wireframe paths.
    groups: Vec<IndexGroup>,
    /// Line-list indices into `vertices`: 8 bytes per edge, so
    /// wireframe and outlines need no second vertex copy.
    edge_indices: wgpu::Buffer,
    edge_index_count: u32,
    /// Set when the mesh did not fit the GPU buffer limit and
    /// was left empty.
    too_large: bool,
    /// The surface has a hole or border, so its inside can be
    /// seen and back faces must draw.
    open: bool,
    /// Material slots whose triangle order was kept as
    /// authored (transparent groups: blending depends on it).
    /// A slot turning transparent later rebuilds the buffer.
    preserved_slots: Vec<u16>,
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

/// One material group draw assigned this frame.
#[derive(Clone, Copy)]
struct GroupDraw {
    /// Uniform slot for this group; `u32::MAX` = skipped.
    uniform_slot: u32,
    /// Index into the object's buffer groups.
    group_index: usize,
    material: MaterialId,
    /// Node-graph pipeline set for this group, when the
    /// material has a graph that compiled. `None` = flat.
    node_hash: Option<u64>,
    transparent: bool,
    /// Camera distance for transparent sorting.
    distance: f32,
}

/// Uniform slots assigned to one object this frame; `u32::MAX`
/// means the draw does not happen.
#[derive(Clone, Default)]
struct Assignment {
    /// Outside the view: its surface draws are skipped.
    culled: bool,
    /// Wireframe-shading slot (solid uses `groups`).
    object: u32,
    groups: Vec<GroupDraw>,
    /// First of [`SILHOUETTE_SLOTS`] slots: mask, then shifts.
    silhouette: u32,
    shadow: u32,
    /// Edit-mode true-edge wireframe over the solid.
    wire: u32,
    faces: u32,
    edges: u32,
    points: u32,
    ghost: u32,
}

/// State [`Renderer::prepare`] hands to [`Renderer::draw`].
#[derive(Default)]
struct Prepared {
    assignments: Vec<Assignment>,
    /// Ground plane uniform slot; `u32::MAX` in wireframe.
    ground_slot: u32,
}

/// One shadow map target, recreated when the tier size changes.
struct ShadowTarget {
    view: wgpu::TextureView,
    _texture: wgpu::Texture,
}

/// GPU texture + bind group for one material's image.
struct MaterialTexture {
    source: Arc<TextureData>,
    bind_group: wgpu::BindGroup,
    _texture: wgpu::Texture,
}

pub struct Renderer {
    /// Kept so dynamic mesh buffers can be built when a new
    /// version key arrives mid-session. `wgpu::Device` is a
    /// cheap handle clone.
    device: wgpu::Device,
    /// Format every pipeline targets; offscreen renders use it
    /// too and swizzle on readback when it is BGRA.
    surface_format: wgpu::TextureFormat,
    solid_pipeline: wgpu::RenderPipeline,
    /// Solid without back-face culling, for the flat Plane kind,
    /// which must read from both sides.
    solid_double_sided_pipeline: wgpu::RenderPipeline,
    /// Transparent material groups: alpha blend, depth test,
    /// no depth write, drawn back-to-front after opaque.
    transparent_pipeline: wgpu::RenderPipeline,
    transparent_double_sided_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    /// Selection outline: depth-tested (hidden edges stay hidden)
    /// but never writes depth, and the shader pulls it a hair
    /// toward the camera so it cannot z-fight the solid face.
    outline_pipeline: wgpu::RenderPipeline,
    silhouette_mask_pipeline: wgpu::RenderPipeline,
    silhouette_pipeline: wgpu::RenderPipeline,
    silhouette_line_pipeline: wgpu::RenderPipeline,
    /// Blob contact shadow: alpha-blended, depth-tested, never
    /// writes depth (it is a stain on the floor, not geometry).
    shadow_pipeline: wgpu::RenderPipeline,
    /// Edit-mode selected-face tint and vertex points: triangles
    /// without culling (a selected plane face tints from both
    /// sides), depth-tested with the outline's camera pull,
    /// never writing depth.
    overlay_pipeline: wgpu::RenderPipeline,
    /// Depth-only shadow pass pipeline (shadow.wgsl).
    shadow_depth_pipeline: wgpu::RenderPipeline,
    wire_depth_pipeline: wgpu::RenderPipeline,
    /// Reused per-frame staging so drawing allocates nothing.
    staging: Vec<u8>,
    shadow_staging: Vec<u8>,
    prepared: Prepared,
    bind_group: wgpu::BindGroup,
    uniforms: wgpu::Buffer,
    /// Shadow-pass uniforms: same layout, view_proj = shadow
    /// light view-projection, one slot per object per light.
    shadow_bind_group: wgpu::BindGroup,
    shadow_uniforms: wgpu::Buffer,
    lights_layout: wgpu::BindGroupLayout,
    lights_buffer: wgpu::Buffer,
    /// Recreated when shadow targets change size.
    lights_bind_group: Option<wgpu::BindGroup>,
    shadow_sampler: wgpu::Sampler,
    shadow_targets: [Option<ShadowTarget>; MAX_SHADOW_LIGHTS],
    shadow_size: u32,
    /// Cache key of the shadow map currently in each target, or
    /// `None` when the target holds nothing valid (fresh or
    /// resized). A frame whose key matches skips that light's
    /// shadow pass entirely; see [`shadow_cache_key`].
    shadow_cache: [Option<u64>; MAX_SHADOW_LIGHTS],
    /// View-projection the cached map was rendered with, per
    /// light. While a drag throttles re-renders the shader
    /// must keep sampling with this matrix, not the new
    /// bounds fit, or the shadow swims against its map.
    shadow_view_proj_cache: [Option<Mat4>; MAX_SHADOW_LIGHTS],
    /// When a shadow pass last rendered (throttle clock).
    last_shadow_render: Option<Instant>,
    /// Reused scratch sets/vecs so a steady-state frame
    /// allocates nothing on the CPU either.
    seen_meshes: HashSet<u64>,
    seen_overlays: HashSet<u64>,
    seen_materials: HashSet<MaterialId>,
    transparent_scratch: Vec<(usize, GroupDraw)>,
    opaque_scratch: Vec<(usize, GroupDraw)>,
    pipeline_layout: wgpu::PipelineLayout,
    /// Node-graph pipeline sets by graph hash, LRU-capped at
    /// [`MAX_NODE_PIPELINE_SETS`]; `node_order` is the LRU
    /// queue (front = least recently used).
    node_pipelines: HashMap<u64, NodePipelines>,
    node_order: VecDeque<u64>,
    /// Graphs that failed WGSL generation/validation, by
    /// hash, so a broken graph draws flat without retrying
    /// (or re-reporting) every frame.
    node_failed: HashMap<u64, String>,
    node_failed_order: VecDeque<u64>,
    /// Last node-graph problem for the app status line;
    /// drained by [`Renderer::take_node_error`].
    node_error: Option<String>,
    material_layout: wgpu::BindGroupLayout,
    texture_sampler: wgpu::Sampler,
    /// 1x1 white texture for untextured draws.
    dummy_material_bind_group: wgpu::BindGroup,
    /// Uploaded material textures by material id; entries not
    /// in the frame's library are dropped.
    material_textures: HashMap<MaterialId, MaterialTexture>,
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
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
    ) -> Self {
        // Flat shader: base + flat stub. The stub is valid by
        // construction (unit-tested through node_shader_source);
        // if it ever failed, fall back to the raw base shader
        // rather than panicking at startup — that would not
        // compile either, so the expect documents the invariant.
        let flat_source = node_shader_source(None).expect("flat node stub validates");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ainforge viewport shader"),
            source: wgpu::ShaderSource::Wgsl(flat_source.into()),
        });
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ainforge shadow shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shadow.wgsl").into()),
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
        let make_uniform_buffer = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: SLOT * MAX_SLOTS as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let uniforms = make_uniform_buffer("ainforge uniforms");
        let shadow_uniforms = make_uniform_buffer("ainforge shadow uniforms");
        let make_bind_group = |label: &str, buffer: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bind_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<Uniforms>() as u64),
                    }),
                }],
            })
        };
        let bind_group = make_bind_group("ainforge uniforms bind group", &uniforms);
        let shadow_bind_group =
            make_bind_group("ainforge shadow uniforms bind group", &shadow_uniforms);

        // Group 1: lights uniform + two shadow maps + comparison
        // sampler. The bind group itself is built in prepare,
        // once shadow targets exist at the tier size.
        let lights_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ainforge lights layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<LightsUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let lights_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ainforge lights uniform"),
            size: std::mem::size_of::<LightsUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ainforge shadow sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        // Group 2: material texture + sampler. Repeat wrap so
        // box-projected UVs tile on large faces.
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ainforge material layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let texture_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ainforge material sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let dummy_material_bind_group = {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("ainforge dummy material texture"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &[255, 255, 255, 255],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ainforge dummy material bind group"),
                layout: &material_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&texture_sampler),
                    },
                ],
            });
            // The bind group holds the texture; dropping our
            // handle does not free it.
            drop(texture);
            bind_group
        };

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ainforge pipeline layout"),
            bind_group_layouts: &[
                Some(&bind_layout),
                Some(&lights_layout),
                Some(&material_layout),
            ],
            immediate_size: 0,
        });
        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("ainforge shadow pipeline layout"),
                bind_group_layouts: &[Some(&bind_layout)],
                immediate_size: 0,
            });

        let vertex_layout = Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32x2,
                4 => Float32x2
            ],
        });
        let make_pipeline = |topology: wgpu::PrimitiveTopology,
                             cull_back_faces: bool,
                             depth_write: bool,
                             depth_compare: wgpu::CompareFunction,
                             label: &str| {
            build_pipeline(
                device,
                &pipeline_layout,
                &shader,
                surface_format,
                PipelineSpec {
                    topology,
                    cull_back_faces,
                    depth_write,
                    depth_compare,
                    color_write: wgpu::ColorWrites::ALL,
                    label,
                    bias: Default::default(),
                },
            )
        };
        // Silhouette outline, no stencil needed: the mask pass
        // stamps depth 0 over the object (no color), then the
        // shifted copies draw just behind depth 0, so they land
        // everywhere except on the object itself.
        let silhouette = |topology, color_write, depth_write, depth_compare, label| {
            build_pipeline(
                device,
                &pipeline_layout,
                &shader,
                surface_format,
                PipelineSpec {
                    topology,
                    cull_back_faces: false,
                    depth_write,
                    depth_compare,
                    color_write,
                    label,
                    bias: Default::default(),
                },
            )
        };
        // Wireframe hidden-line fill: depth only, pushed slightly
        // back so the lines on the surface still pass.
        let wire_depth_pipeline = build_pipeline(
            device,
            &pipeline_layout,
            &shader,
            surface_format,
            PipelineSpec {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_back_faces: false,
                depth_write: true,
                depth_compare: wgpu::CompareFunction::Less,
                color_write: wgpu::ColorWrites::empty(),
                label: "ainforge wire depth",
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 1.5,
                    clamp: 0.0,
                },
            },
        );
        let shadow_depth_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("ainforge shadow depth"),
                layout: Some(&shadow_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shadow_shader,
                    entry_point: Some("vs_shadow"),
                    compilation_options: Default::default(),
                    buffers: std::slice::from_ref(&vertex_layout),
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    // No culling: open shells and planes cast too.
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    // Hardware bias under the shader's normal
                    // offset: slope-scaled so grazing sun angles
                    // on the ground do not acne, small enough
                    // not to detach contact shadows.
                    bias: wgpu::DepthBiasState {
                        constant: 2,
                        slope_scale: 1.5,
                        clamp: 0.0,
                    },
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });

        let primitives = PrimitiveKind::ALL.map(|kind| primitive_buffers(device, kind));

        let grid_verts = grid_lines();

        Self {
            device: device.clone(),
            surface_format,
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
            transparent_pipeline: make_pipeline(
                wgpu::PrimitiveTopology::TriangleList,
                true,
                false,
                wgpu::CompareFunction::Less,
                "ainforge transparent",
            ),
            transparent_double_sided_pipeline: make_pipeline(
                wgpu::PrimitiveTopology::TriangleList,
                false,
                false,
                wgpu::CompareFunction::Less,
                "ainforge transparent double-sided",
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
            silhouette_mask_pipeline: silhouette(
                wgpu::PrimitiveTopology::TriangleList,
                wgpu::ColorWrites::empty(),
                true,
                wgpu::CompareFunction::Always,
                "ainforge silhouette mask",
            ),
            // Depth write on: overlapping copies blend once.
            silhouette_pipeline: silhouette(
                wgpu::PrimitiveTopology::TriangleList,
                wgpu::ColorWrites::ALL,
                true,
                wgpu::CompareFunction::Less,
                "ainforge silhouette",
            ),
            // Feature edges, shifted too: keeps a flat mesh seen
            // edge-on (zero triangle area) outlined.
            silhouette_line_pipeline: silhouette(
                wgpu::PrimitiveTopology::LineList,
                wgpu::ColorWrites::ALL,
                true,
                wgpu::CompareFunction::Less,
                "ainforge silhouette edges",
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
            shadow_depth_pipeline,
            wire_depth_pipeline,
            staging: Vec::with_capacity(4 * SLOT as usize),
            shadow_staging: Vec::new(),
            prepared: Prepared::default(),
            bind_group,
            uniforms,
            shadow_bind_group,
            shadow_uniforms,
            lights_layout,
            lights_buffer,
            lights_bind_group: None,
            shadow_sampler,
            shadow_targets: [None, None],
            shadow_size: 0,
            shadow_cache: [None, None],
            shadow_view_proj_cache: [None, None],
            last_shadow_render: None,
            seen_meshes: HashSet::new(),
            seen_overlays: HashSet::new(),
            seen_materials: HashSet::new(),
            transparent_scratch: Vec::new(),
            opaque_scratch: Vec::new(),
            pipeline_layout,
            node_pipelines: HashMap::new(),
            node_order: VecDeque::new(),
            node_failed: HashMap::new(),
            node_failed_order: VecDeque::new(),
            node_error: None,
            material_layout,
            texture_sampler,
            dummy_material_bind_group,
            material_textures: HashMap::new(),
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
        // Transparent groups keep authored triangle order
        // (blending depends on it), so buffer builds need to
        // know which slots are transparent for each mesh key:
        // explicit slot indices, plus whether an unmapped slot
        // falls back to a transparent first material. Only
        // computed when the library has a transparent material
        // at all; opaque scenes pay one scan of the library.
        let mut transparent_slots: HashMap<u64, (Vec<u16>, bool, usize)> = HashMap::new();
        if scene
            .materials
            .iter()
            .any(|material| material.is_transparent())
        {
            let material_of = |id: MaterialId| {
                scene
                    .materials
                    .iter()
                    .find(|material| material.id == id)
                    .or_else(|| scene.materials.first())
            };
            for object in &scene.objects {
                let Some(mesh) = &object.mesh else { continue };
                let entry = transparent_slots
                    .entry(mesh.key)
                    .or_insert_with(|| (Vec::new(), false, usize::MAX));
                entry.2 = entry.2.min(object.material_slots.len());
                if object
                    .material_slots
                    .first()
                    .and_then(|id| material_of(*id))
                    .is_some_and(|material| material.is_transparent())
                {
                    entry.1 = true;
                }
                for (slot, id) in object.material_slots.iter().enumerate() {
                    if material_of(*id).is_some_and(|material| material.is_transparent()) {
                        let slot = slot as u16;
                        if !entry.0.contains(&slot) {
                            entry.0.push(slot);
                        }
                    }
                }
            }
        }
        let preserve_for = |key: u64| {
            let (slots, first_transparent, min_slots) =
                transparent_slots.get(&key).cloned().unwrap_or_default();
            move |slot: u16| {
                slots.contains(&slot) || (first_transparent && slot as usize >= min_slots)
            }
        };
        let mut seen_meshes = std::mem::take(&mut self.seen_meshes);
        let mut seen_overlays = std::mem::take(&mut self.seen_overlays);
        seen_meshes.clear();
        seen_overlays.clear();
        for object in &scene.objects {
            if let Some(mesh) = &object.mesh {
                seen_meshes.insert(mesh.key);
                let preserve = preserve_for(mesh.key);
                // A slot that turned transparent after the build
                // may have reordered triangles; rebuild once so
                // its authored order comes back.
                let stale = self.dynamic.get(&mesh.key).is_some_and(|buffers| {
                    buffers.groups.iter().any(|group| {
                        group.count >= CACHE_OPTIMIZE_MIN_INDICES
                            && preserve(group.slot)
                            && !buffers.preserved_slots.contains(&group.slot)
                    })
                });
                if stale || !self.dynamic.contains_key(&mesh.key) {
                    let buffers = mesh_buffers(
                        &self.device,
                        &mesh.data,
                        &mesh.edges,
                        mesh.colors.as_deref(),
                        &preserve,
                    );
                    if buffers.too_large {
                        self.node_error = Some(
                            "Mesh too large for this GPU, not shown. Import a lighter model."
                                .to_string(),
                        );
                    }
                    self.dynamic.insert(mesh.key, buffers);
                }
            }
            if let Some(ghost) = &object.ghost {
                seen_meshes.insert(ghost.key);
                if !self.dynamic.contains_key(&ghost.key) {
                    let buffers =
                        mesh_buffers(&self.device, &ghost.data, &ghost.edges, None, &|_| false);
                    if buffers.too_large {
                        self.node_error = Some(
                            "Mesh too large for this GPU, not shown. Import a lighter model."
                                .to_string(),
                        );
                    }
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
        self.seen_meshes = seen_meshes;
        self.seen_overlays = seen_overlays;
    }

    /// Uploads material textures whose `Arc` changed and drops
    /// textures for materials no longer in the library. Runs in
    /// prepare; an unchanged texture costs one hash lookup.
    fn sync_materials(&mut self, queue: &wgpu::Queue, scene: &FrameScene) {
        let mut seen = std::mem::take(&mut self.seen_materials);
        seen.clear();
        for material in &scene.materials {
            let Some(texture) = &material.texture else {
                continue;
            };
            seen.insert(material.id);
            let current = self
                .material_textures
                .get(&material.id)
                .is_some_and(|entry| Arc::ptr_eq(&entry.source, texture));
            if !current {
                let entry = upload_material_texture(
                    &self.device,
                    queue,
                    &self.material_layout,
                    &self.texture_sampler,
                    texture,
                );
                self.material_textures.insert(material.id, entry);
            }
        }
        self.material_textures.retain(|id, _| seen.contains(id));
        self.seen_materials = seen;
    }

    /// Creates shadow targets at the tier size when needed and
    /// rebuilds the lights bind group around them.
    fn ensure_shadow_targets(&mut self, size: u32) {
        let size = size.clamp(64, 4096);
        if self.shadow_size == size && self.lights_bind_group.is_some() {
            return;
        }
        self.shadow_size = size;
        // Fresh targets hold no valid shadow map.
        self.shadow_cache = [None, None];
        self.shadow_view_proj_cache = [None, None];
        self.last_shadow_render = None;
        for target in &mut self.shadow_targets {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("ainforge shadow map"),
                size: wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            *target = Some(ShadowTarget {
                view,
                _texture: texture,
            });
        }
        let views: Vec<&wgpu::TextureView> = self
            .shadow_targets
            .iter()
            .map(|target| &target.as_ref().expect("just created").view)
            .collect();
        self.lights_bind_group = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ainforge lights bind group"),
            layout: &self.lights_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.lights_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(views[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                },
            ],
        }));
    }

    /// Prepares one frame: syncs dynamic meshes and material
    /// textures, stages and uploads uniforms, renders shadow
    /// maps into `encoder`, and records draw assignments for
    /// [`Renderer::draw`]. Must run before the main pass begins
    /// (shadow passes cannot nest inside it), with the same
    /// camera/aspect the main pass will use.
    /// Drain the last node-graph problem (compile failure or
    /// cache overflow) for the app status line. Each distinct
    /// failure is reported once; the material keeps drawing
    /// flat until its graph changes.
    pub fn take_node_error(&mut self) -> Option<String> {
        self.node_error.take()
    }

    /// Compile pipeline sets for node-graph materials in this
    /// frame that are not cached yet. Runs in `prepare`, so
    /// the first frame a graph appears pays the compile and
    /// later frames are hash lookups. A graph that fails
    /// generation or Naga validation is remembered by hash
    /// and draws flat; the error surfaces once via
    /// [`Renderer::take_node_error`].
    fn sync_node_pipelines(&mut self, scene: &FrameScene) {
        let mut used: HashSet<u64> = HashSet::new();
        for material in &scene.materials {
            let Some(graph) = &material.node_graph else {
                continue;
            };
            let hash = node_graph_hash(graph);
            used.insert(hash);
            if self.node_pipelines.contains_key(&hash) {
                // Touch LRU.
                if let Some(at) = self.node_order.iter().position(|h| *h == hash) {
                    self.node_order.remove(at);
                    self.node_order.push_back(hash);
                }
                continue;
            }
            if self.node_failed.contains_key(&hash) {
                continue;
            }
            if self.node_pipelines.len() >= MAX_NODE_PIPELINE_SETS {
                // Evict the least recently used set that this
                // frame does not need.
                let evict = self
                    .node_order
                    .iter()
                    .copied()
                    .find(|candidate| !used.contains(candidate));
                match evict {
                    Some(old) => {
                        self.node_pipelines.remove(&old);
                        self.node_order.retain(|h| *h != old);
                    }
                    None => {
                        let message = format!(
                            "Node materials: {MAX_NODE_PIPELINE_SETS} graphs already \
                             compiled this frame — extra node materials draw flat"
                        );
                        if self.node_error.as_deref() != Some(message.as_str()) {
                            self.node_error = Some(message);
                        }
                        continue;
                    }
                }
            }
            match node_shader_source(Some(graph)) {
                Ok(source) => {
                    let shader = self
                        .device
                        .create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some("ainforge node material shader"),
                            source: wgpu::ShaderSource::Wgsl(source.into()),
                        });
                    let set = NodePipelines {
                        solid: build_pipeline(
                            &self.device,
                            &self.pipeline_layout,
                            &shader,
                            self.surface_format,
                            PipelineSpec {
                                topology: wgpu::PrimitiveTopology::TriangleList,
                                cull_back_faces: true,
                                depth_write: true,
                                depth_compare: wgpu::CompareFunction::Less,
                                color_write: wgpu::ColorWrites::ALL,
                                label: "node solid",
                                bias: Default::default(),
                            },
                        ),
                        solid_double_sided: build_pipeline(
                            &self.device,
                            &self.pipeline_layout,
                            &shader,
                            self.surface_format,
                            PipelineSpec {
                                topology: wgpu::PrimitiveTopology::TriangleList,
                                cull_back_faces: false,
                                depth_write: true,
                                depth_compare: wgpu::CompareFunction::Less,
                                color_write: wgpu::ColorWrites::ALL,
                                label: "node solid double-sided",
                                bias: Default::default(),
                            },
                        ),
                        transparent: build_pipeline(
                            &self.device,
                            &self.pipeline_layout,
                            &shader,
                            self.surface_format,
                            PipelineSpec {
                                topology: wgpu::PrimitiveTopology::TriangleList,
                                cull_back_faces: true,
                                depth_write: false,
                                depth_compare: wgpu::CompareFunction::LessEqual,
                                color_write: wgpu::ColorWrites::ALL,
                                label: "node transparent",
                                bias: Default::default(),
                            },
                        ),
                        transparent_double_sided: build_pipeline(
                            &self.device,
                            &self.pipeline_layout,
                            &shader,
                            self.surface_format,
                            PipelineSpec {
                                topology: wgpu::PrimitiveTopology::TriangleList,
                                cull_back_faces: false,
                                depth_write: false,
                                depth_compare: wgpu::CompareFunction::LessEqual,
                                color_write: wgpu::ColorWrites::ALL,
                                label: "node transparent double-sided",
                                bias: Default::default(),
                            },
                        ),
                    };
                    self.node_pipelines.insert(hash, set);
                    self.node_order.push_back(hash);
                }
                Err(error) => {
                    let message = format!("Node material draws flat: {error}");
                    self.node_error = Some(message.clone());
                    self.node_failed.insert(hash, message);
                    self.node_failed_order.push_back(hash);
                    while self.node_failed.len() > MAX_NODE_PIPELINE_SETS {
                        if let Some(old) = self.node_failed_order.pop_front() {
                            self.node_failed.remove(&old);
                        }
                    }
                }
            }
        }
    }

    pub fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &ViewCamera,
        aspect: f32,
        viewport_height_px: f32,
        scene: &FrameScene,
    ) {
        self.sync_dynamic(scene);
        self.sync_materials(queue, scene);
        self.sync_node_pipelines(scene);
        self.ensure_shadow_targets(scene.shadow_map_size);

        let view_proj = camera.view_proj(aspect);
        let eye = camera.eye;
        let (right, up, _) = camera.basis();
        let solid = scene.shading == Shading::Solid;

        // Pick rendered lights and shadow casters: first
        // MAX_LIGHTS in scene order shade; the first
        // MAX_SHADOW_LIGHTS sun/spot casters among them get maps.
        // Fixed arrays on the stack: no per-frame allocation.
        let rendered = &scene.lights[..scene.lights.len().min(MAX_LIGHTS)];
        let mut shadow_index_of = [-1i32; MAX_LIGHTS];
        let mut shadow_lights: [Option<&RenderLight>; MAX_SHADOW_LIGHTS] =
            [None; MAX_SHADOW_LIGHTS];
        let mut shadow_count = 0usize;
        if solid {
            for (i, light) in rendered.iter().enumerate() {
                if shadow_count >= MAX_SHADOW_LIGHTS {
                    break;
                }
                if light.cast_shadow && light.kind != LightKind::Point {
                    shadow_index_of[i] = shadow_count as i32;
                    shadow_lights[shadow_count] = Some(light);
                    shadow_count += 1;
                }
            }
        }
        let (bounds_center, bounds_radius) = scene_bounds(&scene.objects);

        // Shadow dirty/throttle decision, made before the
        // lights uniform so a throttled frame samples the
        // cached map with the matrix it was rendered with.
        // During a drag every frame changes a caster transform
        // or geometry key, so without the throttle each drag
        // frame re-rendered the shadow maps (the 21-35 FPS
        // drag cost); now they re-render at most every
        // SHADOW_DRAG_INTERVAL and immediately on release.
        let mut shadow_keys = [0u64; MAX_SHADOW_LIGHTS];
        let mut shadow_dirty = [false; MAX_SHADOW_LIGHTS];
        if solid && shadow_count > 0 {
            let objects_hash = shadow_objects_hash(&scene.objects);
            for i in 0..shadow_count {
                let light = shadow_lights[i].expect("filled up to shadow_count");
                shadow_keys[i] = shadow_cache_key(
                    light,
                    bounds_center,
                    bounds_radius,
                    self.shadow_size,
                    objects_hash,
                );
                shadow_dirty[i] = self.shadow_cache[i] != Some(shadow_keys[i]);
            }
        }
        let shadow_due = shadow_render_due(
            scene.interaction_drag,
            self.shadow_cache.iter().any(|cache| cache.is_some()),
            self.last_shadow_render.map(|last| last.elapsed()),
        );
        let shadow_render = shadow_due && shadow_dirty.iter().any(|dirty| *dirty);

        // Lights uniform.
        let mut lights_uniform = LightsUniform::zeroed();
        for (i, light) in rendered.iter().enumerate() {
            let kind = match light.kind {
                LightKind::Sun => 0.0,
                LightKind::Point => 1.0,
                LightKind::Spot => 2.0,
            };
            let cone = light.cone_deg.to_radians().clamp(0.01, 1.55);
            let texel_world = if shadow_index_of[i] >= 0 {
                shadow_texel_world(light, bounds_radius, self.shadow_size)
            } else {
                0.0
            };
            lights_uniform.lights[i] = LightUniform {
                position_type: [light.position.x, light.position.y, light.position.z, kind],
                direction_range: [
                    light.direction.x,
                    light.direction.y,
                    light.direction.z,
                    light.radius,
                ],
                color_strength: [
                    light.color[0],
                    light.color[1],
                    light.color[2],
                    light.strength,
                ],
                spot_shadow: [
                    (cone * 0.8).cos(),
                    cone.cos(),
                    shadow_index_of[i] as f32,
                    texel_world,
                ],
            };
        }
        for (i, light) in shadow_lights[..shadow_count].iter().enumerate() {
            let light = light.expect("filled up to shadow_count");
            let fresh = shadow_view_proj(light, bounds_center, bounds_radius);
            // Throttled dirty frame: keep the cached matrix so
            // the old map still lines up with the ground.
            let effective = if shadow_dirty[i] && !shadow_render {
                self.shadow_view_proj_cache[i].unwrap_or(fresh)
            } else {
                fresh
            };
            lights_uniform.shadow_view_proj[i] = effective.to_cols_array_2d();
        }
        lights_uniform.params = [
            rendered.len() as f32,
            shadow_count as f32,
            AMBIENT_STRENGTH,
            self.shadow_size as f32,
        ];
        queue.write_buffer(&self.lights_buffer, 0, bytemuck::bytes_of(&lights_uniform));

        // Stage main uniform slots. Slot 0 grid, slot 1 ground,
        // then per-object groups and extras.
        let mut staging = std::mem::take(&mut self.staging);
        staging.clear();
        let mut next_slot = 0usize;
        let mut push_slot = |staging: &mut Vec<u8>,
                             model: Mat4,
                             tint: [f32; 4],
                             light: [f32; 4],
                             point_half_size: f32,
                             material: Option<&RenderMaterial>|
         -> u32 {
            if next_slot >= MAX_SLOTS {
                return u32::MAX;
            }
            let slot = next_slot as u32;
            next_slot += 1;
            let (base, params, emissive) = match material {
                Some(material) => (
                    material.base_color,
                    [
                        material.metallic,
                        material.roughness,
                        material.emissive_strength,
                        0.0,
                    ],
                    [
                        material.emissive[0],
                        material.emissive[1],
                        material.emissive[2],
                        0.0,
                    ],
                ),
                None => ([1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0], [0.0; 4]),
            };
            let uniforms = Uniforms {
                view_proj: view_proj.to_cols_array_2d(),
                model: model.to_cols_array_2d(),
                tint,
                light,
                camera: [eye.x, eye.y, eye.z, 0.0],
                right: [right.x, right.y, right.z, point_half_size],
                up: [up.x, up.y, up.z, 0.0],
                material: base,
                material_params: params,
                emissive,
            };
            staging.extend_from_slice(bytemuck::bytes_of(&uniforms));
            staging.resize(
                staging.len() + (SLOT as usize - std::mem::size_of::<Uniforms>()),
                0,
            );
            slot
        };

        // Slot 0: grid and axes, unlit with distance fade.
        push_slot(
            &mut staging,
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 0.85],
            [0.0, 1.0, 1.0, 0.0],
            0.0,
            None,
        );
        // Slot 1: ground plane (solid only). A near-black studio
        // floor at z=-0.01 so real shadows land on something and
        // grid lines at z=0 stay visible above it. Mode 5 shades
        // it diffuse-only and fades it to the background color
        // before the plane edge, so no gray slab or diagonal
        // horizon line shows against the black theme. The base
        // color is dark enough that even fully sunlit it stays
        // graphite, not gray.
        let ground_material = RenderMaterial {
            id: MaterialId(u32::MAX),
            base_color: [0.030, 0.033, 0.040, 1.0],
            metallic: 0.0,
            roughness: 0.95,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            texture: None,
            node_graph: None,
        };
        let ground_slot = if solid {
            push_slot(
                &mut staging,
                Mat4::from_scale_rotation_translation(
                    Vec3::new(20.0, 20.0, 1.0),
                    glam::Quat::IDENTITY,
                    Vec3::new(0.0, 0.0, -0.01),
                ),
                [1.0; 4],
                [0.0, 0.0, 0.0, 5.0],
                0.0,
                Some(&ground_material),
            )
        } else {
            // Keep slot numbering stable across shading modes.
            push_slot(
                &mut staging,
                Mat4::IDENTITY,
                [1.0; 4],
                [0.0, 1.0, 0.0, 0.0],
                0.0,
                None,
            );
            u32::MAX
        };

        // By reference: cloning a material per group per frame
        // was pure allocation churn.
        let default_material = RenderMaterial::default_gray();
        let material_of = |id: MaterialId| -> &RenderMaterial {
            scene
                .materials
                .iter()
                .find(|material| material.id == id)
                .or_else(|| scene.materials.first())
                .unwrap_or(&default_material)
        };

        // Reuse last frame's assignments (and each groups vec):
        // prepare runs every frame and must not allocate.
        let mut assignments = std::mem::take(&mut self.prepared.assignments);
        for (object_index, object) in scene.objects.iter().enumerate() {
            let mut groups = if object_index < assignments.len() {
                std::mem::take(&mut assignments[object_index].groups)
            } else {
                Vec::new()
            };
            groups.clear();
            let mut assignment = Assignment {
                culled: false,
                object: u32::MAX,
                silhouette: u32::MAX,
                shadow: u32::MAX,
                wire: u32::MAX,
                faces: u32::MAX,
                edges: u32::MAX,
                points: u32::MAX,
                ghost: u32::MAX,
                groups,
            };
            if staging.len() / SLOT as usize >= MAX_SLOTS {
                if object_index < assignments.len() {
                    assignments[object_index] = assignment;
                } else {
                    assignments.push(assignment);
                }
                continue;
            }
            // Mode 4 = edit cage: fragment shader tints
            // backfaces so an open shell's inside reads apart
            // from its outside.
            let object_mode = if object
                .mesh
                .as_ref()
                .is_some_and(|mesh| mesh.colors.is_some())
            {
                // Weight-paint overlay: unlit vertex colors.
                6.0
            } else if object.overlay.is_some() {
                4.0
            } else {
                0.0
            };
            assignment.culled = object.overlay.is_none()
                && object.ghost.is_none()
                && outside_view(
                    view_proj * object.model,
                    object.local_center,
                    object.half_extents,
                );
            if solid {
                // One slot per used material group.
                let group_count = self.object_buffers(object).groups.len();
                let center = object.model.transform_point3(object.local_center);
                let distance = (center - eye).length();
                for group_index in 0..group_count {
                    let group = self.object_buffers(object).groups[group_index];
                    let material_id = object
                        .material_slots
                        .get(group.slot as usize)
                        .copied()
                        .unwrap_or_else(|| {
                            object
                                .material_slots
                                .first()
                                .copied()
                                .unwrap_or(MaterialId(0))
                        });
                    let material = material_of(material_id);
                    let uniform_slot = push_slot(
                        &mut staging,
                        object.model,
                        [1.0; 4],
                        [0.0, 0.0, 0.0, object_mode],
                        0.0,
                        Some(material),
                    );
                    assignment.groups.push(GroupDraw {
                        uniform_slot,
                        group_index,
                        material: material.id,
                        node_hash: material.node_graph.as_ref().and_then(|graph| {
                            let hash = node_graph_hash(graph);
                            self.node_pipelines.contains_key(&hash).then_some(hash)
                        }),
                        transparent: material.is_transparent(),
                        distance,
                    });
                }
            } else {
                assignment.object = push_slot(
                    &mut staging,
                    object.model,
                    // Wireframe flat face color (vertex colors
                    // multiply it, so paint still reads).
                    line_tint([FACE_COLOR[0], FACE_COLOR[1], FACE_COLOR[2], 0.7]),
                    [0.0, 1.0, 0.0, object_mode],
                    0.0,
                    None,
                );
            }

            // Selection outline: the exact on-screen silhouette
            // of the drawn mesh, in Forge orange. In edit mode
            // the overlay replaces it.
            if object.outline && object.overlay.is_none() {
                let width = (viewport_height_px / 360.0).clamp(2.0, 4.0);
                let px = [
                    width * 2.0 / (viewport_height_px * aspect),
                    width * 2.0 / viewport_height_px,
                ];
                let mask = push_slot(
                    &mut staging,
                    object.model,
                    OUTLINE_COLOR,
                    [0.0, 1.0, 0.0, 7.0],
                    0.0,
                    None,
                );
                let mut last = mask;
                for (x, y) in SILHOUETTE_SHIFTS {
                    last = push_slot(
                        &mut staging,
                        object.model,
                        OUTLINE_COLOR,
                        [x * px[0], 1.0, y * px[1], 8.0],
                        0.0,
                        None,
                    );
                }
                if last != u32::MAX {
                    assignment.silhouette = mask;
                }
            }

            // Blob contact shadow grounds the object even
            // when the real shadow falls elsewhere (sun angle,
            // floating pose): full strength with no shadow
            // maps, a subtle contact stain under them so the
            // floor under the model never reads as black void.
            if solid {
                let bounds_model = object.model * Mat4::from_translation(object.local_center);
                if let Some(blob) = blob_shadow(bounds_model, object.half_extents) {
                    let shadow_model = Mat4::from_scale_rotation_translation(
                        Vec3::new(blob.half.x, blob.half.y, 1.0),
                        glam::Quat::IDENTITY,
                        blob.center,
                    );
                    assignment.shadow = push_slot(
                        &mut staging,
                        shadow_model,
                        [
                            0.0,
                            0.0,
                            0.0,
                            if shadow_count == 0 {
                                blob.alpha
                            } else {
                                blob.alpha * 0.45
                            },
                        ],
                        [0.0, 1.0, 0.0, 1.0],
                        0.0,
                        None,
                    );
                }
            }

            if let Some(overlay) = &object.overlay {
                if solid {
                    assignment.wire = push_slot(
                        &mut staging,
                        object.model,
                        line_tint([0.42, 0.44, 0.48, 0.9]),
                        [0.0, 1.0, 0.0, 2.0],
                        0.0,
                        None,
                    );
                }
                if !overlay.faces.indices.is_empty() {
                    // Alpha 0.22 with a brighter orange: at
                    // 0.35 over a shaded face the tint read as
                    // opaque brown on the phone and hid the
                    // shading/material under it. The orange
                    // edges + vertices carry the selection;
                    // the face wash only marks the area.
                    assignment.faces = push_slot(
                        &mut staging,
                        object.model,
                        [1.0, 0.55, 0.18, 0.22],
                        [0.0, 1.0, 0.0, 2.0],
                        0.0,
                        None,
                    );
                }
                if !overlay.edges.is_empty() {
                    assignment.edges = push_slot(
                        &mut staging,
                        object.model,
                        [1.0, 0.75, 0.2, 1.0],
                        [0.0, 1.0, 0.0, 2.0],
                        0.0,
                        None,
                    );
                }
                if !overlay.vertices.is_empty() {
                    let center = object.model.transform_point3(object.local_center);
                    let distance = (center - eye).length().max(0.1);
                    let half_size = distance * (0.4_f32).tan() * 6.0 / viewport_height_px.max(1.0);
                    assignment.points = push_slot(
                        &mut staging,
                        object.model,
                        [1.0, 0.541, 0.239, 1.0],
                        [0.0, 1.0, 0.0, 3.0],
                        half_size,
                        None,
                    );
                }
            }
            if object.ghost.is_some() {
                assignment.ghost = push_slot(
                    &mut staging,
                    object.model,
                    line_tint([0.25, 0.85, 0.8, 0.4]),
                    [0.0, 1.0, 0.0, 2.0],
                    0.0,
                    None,
                );
            }
            if object_index < assignments.len() {
                assignments[object_index] = assignment;
            } else {
                assignments.push(assignment);
            }
        }
        assignments.truncate(scene.objects.len());
        queue.write_buffer(&self.uniforms, 0, &staging);
        self.staging = staging;

        // Shadow passes: depth-only, one per shadow light,
        // reusing the same vertex/index buffers. Transparent
        // objects cast solid shadows (no alpha-tested shadow
        // path on this budget); the ground never casts.
        //
        // A map re-renders only when its cache key changes: the
        // light's shadow-relevant fields, the scene bounds, the
        // map size, or a caster's transform/geometry. Camera
        // orbit changes none of those (the shadow camera is
        // scene-fitted), so orbiting a static scene pays no
        // shadow pass at all — previously every frame cleared
        // and re-drew a 1024 depth map on Balanced. The key is
        // recorded when the pass is encoded; the caller submits
        // this encoder the same frame (gpu::draw, render_png),
        // which is the prepare contract.
        if solid && shadow_count > 0 && shadow_render {
            let objects_per_light = scene.objects.len().min(MAX_SLOTS);
            let mut slot_base = [0usize; MAX_SHADOW_LIGHTS];
            let mut shadow_staging = std::mem::take(&mut self.shadow_staging);
            shadow_staging.clear();
            for i in 0..shadow_count {
                if !shadow_dirty[i] {
                    continue;
                }
                let light = shadow_lights[i].expect("filled up to shadow_count");
                let shadow_vp =
                    shadow_view_proj(light, bounds_center, bounds_radius).to_cols_array_2d();
                slot_base[i] = shadow_staging.len() / SLOT as usize;
                for object in scene.objects.iter().take(objects_per_light) {
                    if shadow_staging.len() / SLOT as usize >= MAX_SLOTS {
                        break;
                    }
                    let uniforms = Uniforms {
                        view_proj: shadow_vp,
                        model: object.model.to_cols_array_2d(),
                        tint: [1.0; 4],
                        light: [0.0; 4],
                        camera: [0.0; 4],
                        right: [0.0; 4],
                        up: [0.0; 4],
                        material: [1.0; 4],
                        material_params: [0.0; 4],
                        emissive: [0.0; 4],
                    };
                    shadow_staging.extend_from_slice(bytemuck::bytes_of(&uniforms));
                    shadow_staging.resize(
                        shadow_staging.len() + (SLOT as usize - std::mem::size_of::<Uniforms>()),
                        0,
                    );
                }
            }
            queue.write_buffer(&self.shadow_uniforms, 0, &shadow_staging);
            for i in 0..shadow_count {
                if !shadow_dirty[i] {
                    continue;
                }
                let target = self.shadow_targets[i]
                    .as_ref()
                    .expect("shadow target created in ensure");
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ainforge shadow pass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &target.view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            // Stored: sampled by the main pass
                            // and reused by later frames while
                            // the cache key holds.
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.shadow_depth_pipeline);
                for (object_index, object) in
                    scene.objects.iter().take(objects_per_light).enumerate()
                {
                    let buffers = self.object_buffers(object);
                    if buffers.index_count == 0 {
                        continue;
                    }
                    let slot = (slot_base[i] + object_index) as u32;
                    if slot as usize >= MAX_SLOTS {
                        break;
                    }
                    pass.set_bind_group(0, &self.shadow_bind_group, &[slot * SLOT as u32]);
                    pass.set_vertex_buffer(0, buffers.vertices.slice(..));
                    pass.set_index_buffer(buffers.indices.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..buffers.index_count, 0, 0..1);
                }
                drop(pass);
                self.shadow_cache[i] = Some(shadow_keys[i]);
                let light = shadow_lights[i].expect("filled up to shadow_count");
                self.shadow_view_proj_cache[i] =
                    Some(shadow_view_proj(light, bounds_center, bounds_radius));
            }
            self.shadow_staging = shadow_staging;
            self.last_shadow_render = Some(Instant::now());
        }

        self.prepared = Prepared {
            assignments,
            ground_slot,
        };
    }

    fn object_buffers(&self, object: &DrawObject) -> &PrimitiveBuffers {
        match &object.mesh {
            Some(mesh) => &self.dynamic[&mesh.key],
            None => {
                &self.primitives[kind_index(object.kind.expect("pristine draw object is a mesh"))]
            }
        }
    }

    fn material_bind_group(&self, material: MaterialId) -> &wgpu::BindGroup {
        match self.material_textures.get(&material) {
            Some(entry) => &entry.bind_group,
            None => &self.dummy_material_bind_group,
        }
    }

    /// Draws the prepared frame into the pass. The caller sets
    /// viewport and scissor to the center rect first, so nothing
    /// draws under the panels, and calls [`Renderer::prepare`]
    /// with the same scene before beginning the pass.
    pub fn draw(&mut self, pass: &mut wgpu::RenderPass<'_>, scene: &FrameScene) {
        let lights_bind_group = self
            .lights_bind_group
            .as_ref()
            .expect("prepare creates the lights bind group");
        pass.set_bind_group(1, lights_bind_group, &[]);
        pass.set_bind_group(2, &self.dummy_material_bind_group, &[]);

        let assignments = std::mem::take(&mut self.prepared.assignments);
        let ground_slot = self.prepared.ground_slot;

        // Ground first, grid over it. The old order drew the grid
        // first and the opaque ground after: lines write no
        // depth, so the ground passed the depth test everywhere
        // and painted over the whole grid — the invisible-grid /
        // gray-slab frame. Grid lines sit at z=0 above the
        // ground's z=-0.01, so drawn second they pass depth and
        // read on the dark floor.
        if ground_slot != u32::MAX {
            let plane = &self.primitives[kind_index(PrimitiveKind::Plane)];
            pass.set_pipeline(&self.solid_double_sided_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[ground_slot * SLOT as u32]);
            pass.set_vertex_buffer(0, plane.vertices.slice(..));
            pass.set_index_buffer(plane.indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..plane.index_count, 0, 0..1);
        }
        if scene.show_grid {
            pass.set_pipeline(&self.line_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[0]);
            pass.set_vertex_buffer(0, self.grid_vertices.slice(..));
            pass.draw(0..self.grid_vertex_count, 0..1);
        }

        // Blob contact shadows over ground + grid.
        let plane = &self.primitives[kind_index(PrimitiveKind::Plane)];
        for assignment in &assignments {
            if assignment.shadow != u32::MAX {
                pass.set_pipeline(&self.shadow_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[assignment.shadow * SLOT as u32]);
                pass.set_vertex_buffer(0, plane.vertices.slice(..));
                pass.set_index_buffer(plane.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..plane.index_count, 0, 0..1);
            }
        }

        match scene.shading {
            Shading::Solid => {
                // Opaque groups first, then transparent groups
                // back-to-front. Sorting is per group by object
                // center distance: overlapping transparent faces
                // inside one object can still order wrong, the
                // usual single-pass limit.
                let mut transparent = std::mem::take(&mut self.transparent_scratch);
                transparent.clear();
                let mut opaque = std::mem::take(&mut self.opaque_scratch);
                opaque.clear();
                for (object_index, (_, assignment)) in
                    scene.objects.iter().zip(&assignments).enumerate()
                {
                    if assignment.culled {
                        continue;
                    }
                    for group in &assignment.groups {
                        if group.transparent {
                            transparent.push((object_index, *group));
                        } else {
                            opaque.push((object_index, *group));
                        }
                    }
                }
                // Near to far: hidden pixels fail the depth test
                // before the expensive material shader runs.
                opaque.sort_by(|a, b| a.1.distance.total_cmp(&b.1.distance));
                for (object_index, group) in &opaque {
                    self.draw_group(pass, &scene.objects[*object_index], group);
                }
                transparent.sort_by(|a, b| {
                    b.1.distance
                        .partial_cmp(&a.1.distance)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                for (object_index, group) in &transparent {
                    self.draw_group(pass, &scene.objects[*object_index], group);
                }
                self.transparent_scratch = transparent;
                self.opaque_scratch = opaque;
                pass.set_bind_group(2, &self.dummy_material_bind_group, &[]);
            }
            Shading::Wireframe => {
                let visible = || {
                    scene
                        .objects
                        .iter()
                        .zip(&assignments)
                        .filter(|(_, a)| a.object != u32::MAX && !a.culled)
                };
                // Depth of every surface first, so lines behind
                // them are hidden.
                pass.set_pipeline(&self.wire_depth_pipeline);
                for (object, assignment) in visible() {
                    let buffers = self.object_buffers(object);
                    pass.set_bind_group(0, &self.bind_group, &[assignment.object * SLOT as u32]);
                    pass.set_vertex_buffer(0, buffers.vertices.slice(..));
                    pass.set_index_buffer(buffers.indices.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..buffers.index_count, 0, 0..1);
                }
                for (object, assignment) in visible() {
                    let buffers = self.object_buffers(object);
                    pass.set_pipeline(&self.line_pipeline);
                    pass.set_bind_group(0, &self.bind_group, &[assignment.object * SLOT as u32]);
                    pass.set_vertex_buffer(0, buffers.vertices.slice(..));
                    pass.set_index_buffer(
                        buffers.edge_indices.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    pass.draw_indexed(0..buffers.edge_index_count, 0, 0..1);
                }
            }
        }

        // Outlines and edit overlay on top.
        for (object, assignment) in scene.objects.iter().zip(&assignments) {
            let buffers = self.object_buffers(object);
            if assignment.wire != u32::MAX {
                pass.set_pipeline(&self.outline_pipeline);
                pass.set_bind_group(0, &self.bind_group, &[assignment.wire * SLOT as u32]);
                pass.set_vertex_buffer(0, buffers.vertices.slice(..));
                pass.set_index_buffer(buffers.edge_indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..buffers.edge_index_count, 0, 0..1);
            }
            if assignment.ghost != u32::MAX {
                if let Some(ghost) = &object.ghost {
                    let ghost_buffers = &self.dynamic[&ghost.key];
                    pass.set_pipeline(&self.outline_pipeline);
                    pass.set_bind_group(0, &self.bind_group, &[assignment.ghost * SLOT as u32]);
                    pass.set_vertex_buffer(0, ghost_buffers.vertices.slice(..));
                    pass.set_index_buffer(
                        ghost_buffers.edge_indices.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    pass.draw_indexed(0..ghost_buffers.edge_index_count, 0, 0..1);
                }
            }
            if let Some(overlay) = &object.overlay {
                let overlay_buffers = &self.overlays[&overlay.key];
                if assignment.faces != u32::MAX {
                    pass.set_pipeline(&self.overlay_pipeline);
                    pass.set_bind_group(0, &self.bind_group, &[assignment.faces * SLOT as u32]);
                    pass.set_vertex_buffer(0, overlay_buffers.face_vertices.slice(..));
                    pass.set_index_buffer(
                        overlay_buffers.face_indices.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    pass.draw_indexed(0..overlay_buffers.face_index_count, 0, 0..1);
                }
                if assignment.edges != u32::MAX {
                    pass.set_pipeline(&self.outline_pipeline);
                    pass.set_bind_group(0, &self.bind_group, &[assignment.edges * SLOT as u32]);
                    pass.set_vertex_buffer(0, overlay_buffers.edge_vertices.slice(..));
                    pass.draw(0..overlay_buffers.edge_vertex_count, 0..1);
                }
                if assignment.points != u32::MAX {
                    pass.set_pipeline(&self.overlay_pipeline);
                    pass.set_bind_group(0, &self.bind_group, &[assignment.points * SLOT as u32]);
                    pass.set_vertex_buffer(0, overlay_buffers.point_vertices.slice(..));
                    pass.draw(0..overlay_buffers.point_vertex_count, 0..1);
                }
            }
        }
        // Silhouette last: its mask overwrites depth, so nothing
        // that depends on scene depth may draw after it.
        for (object, assignment) in scene.objects.iter().zip(&assignments) {
            // Culled: the mask/shift copies would rasterize a
            // heavy off-screen mesh for a few shifted pixels.
            if assignment.silhouette == u32::MAX || assignment.culled {
                continue;
            }
            let buffers = self.object_buffers(object);
            if buffers.index_count == 0 {
                continue;
            }
            pass.set_vertex_buffer(0, buffers.vertices.slice(..));
            pass.set_index_buffer(buffers.indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.set_pipeline(&self.silhouette_mask_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[assignment.silhouette * SLOT as u32]);
            pass.draw_indexed(0..buffers.index_count, 0, 0..1);
            // Heavy sculpt meshes: 4 cardinal shifts instead of
            // 8, and no edge pass, so a selected 50k-vert mesh
            // does not rasterize 17 copies per frame.
            let shift_count = if buffers.index_count > 60_000 {
                4
            } else {
                SILHOUETTE_SLOTS - 1
            };
            let shifted = assignment.silhouette + 1..assignment.silhouette + 1 + shift_count;
            pass.set_pipeline(&self.silhouette_pipeline);
            for slot in shifted.clone() {
                pass.set_bind_group(0, &self.bind_group, &[slot * SLOT as u32]);
                pass.draw_indexed(0..buffers.index_count, 0, 0..1);
            }
            if buffers.edge_index_count <= 60_000 {
                pass.set_pipeline(&self.silhouette_line_pipeline);
                pass.set_index_buffer(buffers.edge_indices.slice(..), wgpu::IndexFormat::Uint32);
                for slot in shifted {
                    pass.set_bind_group(0, &self.bind_group, &[slot * SLOT as u32]);
                    pass.draw_indexed(0..buffers.edge_index_count, 0, 0..1);
                }
            }
        }
        self.prepared.assignments = assignments;
    }

    fn draw_group(&self, pass: &mut wgpu::RenderPass<'_>, object: &DrawObject, group: &GroupDraw) {
        if group.uniform_slot == u32::MAX {
            return;
        }
        let buffers = self.object_buffers(object);
        let Some(index_group) = buffers.groups.get(group.group_index) else {
            return;
        };
        // Back-face culling stays on for closed meshes; open ones
        // would look invisible from inside through the hole.
        let double_sided = buffers.open || object.overlay.is_some();
        let node_set = group
            .node_hash
            .and_then(|hash| self.node_pipelines.get(&hash));
        let pipeline = match (node_set, group.transparent, double_sided) {
            (Some(set), false, false) => &set.solid,
            (Some(set), false, true) => &set.solid_double_sided,
            (Some(set), true, false) => &set.transparent,
            (Some(set), true, true) => &set.transparent_double_sided,
            (None, false, false) => &self.solid_pipeline,
            (None, false, true) => &self.solid_double_sided_pipeline,
            (None, true, false) => &self.transparent_pipeline,
            (None, true, true) => &self.transparent_double_sided_pipeline,
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bind_group, &[group.uniform_slot * SLOT as u32]);
        pass.set_bind_group(2, self.material_bind_group(group.material), &[]);
        pass.set_vertex_buffer(0, buffers.vertices.slice(..));
        pass.set_index_buffer(buffers.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(
            index_group.start..index_group.start + index_group.count,
            0,
            0..1,
        );
    }

    /// Renders the scene offscreen at `width` x `height` and
    /// returns PNG bytes. Same shading, materials, lights and
    /// shadow maps as the viewport; the caller passes a scene
    /// with grid/overlay stripped (see `show_grid`). Blocks
    /// until the GPU finishes and the pixels are read back —
    /// a single frame, so there is no mid-render cancel; the
    /// UI reports status before and after.
    pub fn render_png(
        &mut self,
        queue: &wgpu::Queue,
        camera: &ViewCamera,
        scene: &FrameScene,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        let width = width.clamp(16, 4096);
        let height = height.clamp(16, 4096);
        let color = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ainforge render target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.surface_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ainforge render depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());

        // Readback rows pad to 256 bytes (wgpu copy rule).
        let padded_row = (width * 4).div_ceil(256) * 256;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ainforge render readback"),
            size: padded_row as u64 * height as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ainforge render encoder"),
            });
        let aspect = width as f32 / height as f32;
        self.prepare(queue, &mut encoder, camera, aspect, height as f32, scene);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ainforge render pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.draw(&mut pass, scene);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .map_err(|error| format!("render wait failed: {error:?}"))?;
        receiver
            .recv()
            .map_err(|_| "render readback channel closed".to_string())?
            .map_err(|error| format!("render readback failed: {error:?}"))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| format!("render readback range failed: {error:?}"))?;
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        let bgra = matches!(
            self.surface_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        for row in 0..height {
            let start = (row * padded_row) as usize;
            let row_bytes = &mapped[start..start + (width * 4) as usize];
            if bgra {
                for pixel in row_bytes.as_chunks::<4>().0 {
                    rgba.extend_from_slice(&[pixel[2], pixel[1], pixel[0], pixel[3]]);
                }
            } else {
                rgba.extend_from_slice(row_bytes);
            }
        }
        drop(mapped);
        readback.unmap();
        encode_png(width, height, &rgba)
    }

    /// Square 512x512 thumbnail PNG, reusable for gallery
    /// publish. Same scene/camera rules as [`Renderer::render_png`].
    pub fn render_thumbnail_png(
        &mut self,
        queue: &wgpu::Queue,
        camera: &ViewCamera,
        scene: &FrameScene,
    ) -> Result<Vec<u8>, String> {
        self.render_png(queue, camera, scene, 512, 512)
    }
}

/// Hemisphere ambient strength. With the shader's 0.16..0.40
/// hemisphere this keeps a light-less scene readable gray and
/// stops shadowed sides going pure black.
const AMBIENT_STRENGTH: f32 = 0.5;

/// World bounds of the drawn objects for shadow cameras: center
/// and radius fitted to the casters/receivers themselves, with a
/// margin for the shadow's throw across the floor. The old fit
/// always included the origin and clamped the radius to at
/// least 4 (an 8x8 ortho box for one cube), wasting texels and
/// letting the frustum edge cut a giant straight slab across
/// the ground. Radius still clamps so one huge object cannot
/// make every shadow texel enormous; shadows past the fitted
/// box fade out at the map edge in the shader instead of
/// ending hard.
fn scene_bounds(objects: &[DrawObject]) -> (Vec3, f32) {
    let mut min: Option<Vec3> = None;
    let mut max: Option<Vec3> = None;
    for object in objects {
        let bounds_model = object.model * Mat4::from_translation(object.local_center);
        let (center, half) = world_aabb_from_model(bounds_model, object.half_extents);
        if center.is_finite() && half.is_finite() {
            min = Some(min.map_or(center - half, |m: Vec3| m.min(center - half)));
            max = Some(max.map_or(center + half, |m: Vec3| m.max(center + half)));
        }
    }
    let (Some(min), Some(max)) = (min, max) else {
        return (Vec3::ZERO, 3.0);
    };
    let center = (min + max) * 0.5;
    // Wider margin (was 1.15x + 1.25): a low sun throws the
    // shadow well past the casters, and a throw that runs off
    // the fitted box ended as a visible slab edge at the side
    // of the ground. The shader edge fade (below) dissolves
    // what still reaches the border.
    let radius = (((max - min) * 0.5).length() * 1.35 + 2.0).clamp(3.5, 32.0);
    (center, radius)
}

/// FNV-1a over the exact bits that decide a shadow map's
/// contents. Cheap (a few dozen words per object) and stable
/// across frames, unlike a randomized hasher.
fn shadow_hash_write(hash: &mut u64, value: u64) {
    for byte in value.to_le_bytes() {
        *hash ^= byte as u64;
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn shadow_hash_f32(hash: &mut u64, value: f32) {
    shadow_hash_write(hash, value.to_bits() as u64);
}

fn shadow_hash_vec3(hash: &mut u64, value: Vec3) {
    shadow_hash_f32(hash, value.x);
    shadow_hash_f32(hash, value.y);
    shadow_hash_f32(hash, value.z);
}

/// Hash of every caster: kind, dynamic-mesh version key (the
/// caller bumps it on any geometry change), and model matrix.
/// Selection, materials, and overlay state do not cast, so they
/// are excluded — selecting an object must not re-render maps.
fn shadow_objects_hash(objects: &[DrawObject]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    shadow_hash_write(&mut hash, objects.len() as u64);
    for object in objects {
        shadow_hash_write(&mut hash, object.kind.map_or(99, kind_index) as u64);
        shadow_hash_write(
            &mut hash,
            object.mesh.as_ref().map_or(u64::MAX, |mesh| mesh.key),
        );
        for column in object.model.to_cols_array() {
            shadow_hash_f32(&mut hash, column);
        }
    }
    hash
}

/// Cache key for one shadow map. Color and strength are
/// excluded on purpose: they shade the main pass but cannot
/// change depth, so dragging a strength slider reuses the map.
/// The camera is excluded too — the shadow camera is fitted to
/// the scene bounds, so orbiting cannot change the map.
fn shadow_cache_key(
    light: &RenderLight,
    bounds_center: Vec3,
    bounds_radius: f32,
    shadow_size: u32,
    objects_hash: u64,
) -> u64 {
    let mut hash = objects_hash;
    shadow_hash_write(&mut hash, shadow_size as u64);
    shadow_hash_write(
        &mut hash,
        match light.kind {
            LightKind::Sun => 0,
            LightKind::Point => 1,
            LightKind::Spot => 2,
        },
    );
    shadow_hash_vec3(&mut hash, light.position);
    shadow_hash_vec3(&mut hash, light.direction);
    shadow_hash_f32(&mut hash, light.radius);
    shadow_hash_f32(&mut hash, light.cone_deg);
    shadow_hash_vec3(&mut hash, bounds_center);
    shadow_hash_f32(&mut hash, bounds_radius);
    hash
}

/// Shadow camera for one light. Sun: orthographic box over the
/// scene bounds. Spot: perspective from the light along its
/// shine direction, far plane at its falloff radius.
fn shadow_view_proj(light: &RenderLight, center: Vec3, radius: f32) -> Mat4 {
    let direction = light.direction.normalize_or_zero();
    let direction = if direction == Vec3::ZERO {
        Vec3::new(0.0, 0.0, -1.0)
    } else {
        direction
    };
    // Up must not be parallel to the shine direction.
    let up = if direction.z.abs() > 0.9 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    match light.kind {
        LightKind::Spot => {
            let fov = (light.cone_deg.to_radians() * 2.0).clamp(0.05, 3.0);
            let proj =
                glam::camera::rh::proj::directx::perspective(fov, 1.0, 0.05, light.radius.max(0.1));
            let view = glam::camera::rh::view::look_at_mat4(
                light.position,
                light.position + direction,
                up,
            );
            proj * view
        }
        _ => {
            let eye = center - direction * (radius + 10.0);
            let proj = glam::camera::rh::proj::directx::orthographic(
                -radius,
                radius,
                -radius,
                radius,
                0.1,
                radius * 2.0 + 20.0,
            );
            let view = glam::camera::rh::view::look_at_mat4(eye, center, up);
            proj * view
        }
    }
}

/// Approximate world size of one shadow texel, for the shader's
/// normal-offset bias.
fn shadow_texel_world(light: &RenderLight, radius: f32, map_size: u32) -> f32 {
    let width = match light.kind {
        LightKind::Spot => 2.0 * (light.cone_deg.to_radians().tan()) * light.radius.max(0.1),
        _ => radius * 2.0,
    };
    // Capped tighter than before: at 0.5 the shader's normal
    // offset reached over a world unit and detached shadows.
    (width / map_size.max(1) as f32).clamp(0.001, 0.25)
}

/// Uploads one material texture with a CPU-built mip chain
/// (box downscale per level). One-time cost per texture change;
/// mipmaps keep minified textures from shimmering on the phone.
fn upload_material_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    source: &Arc<TextureData>,
) -> MaterialTexture {
    let width = source.width.max(1);
    let height = source.height.max(1);
    let mip_levels = (32 - width.max(height).leading_zeros()).max(1);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ainforge material texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: mip_levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut level_rgba: Vec<u8> = source.rgba.clone();
    let (mut level_width, mut level_height) = (width, height);
    for level in 0..mip_levels {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &level_rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(level_width * 4),
                rows_per_image: Some(level_height),
            },
            wgpu::Extent3d {
                width: level_width,
                height: level_height,
                depth_or_array_layers: 1,
            },
        );
        if level + 1 < mip_levels {
            let next = downscale_half(&level_rgba, level_width, level_height);
            level_width = (level_width / 2).max(1);
            level_height = (level_height / 2).max(1);
            level_rgba = next;
        }
    }
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ainforge material bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    MaterialTexture {
        source: source.clone(),
        bind_group,
        _texture: texture,
    }
}

/// 2x2 box downscale for mip generation; odd edges clamp.
fn downscale_half(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    let next_width = (width / 2).max(1);
    let next_height = (height / 2).max(1);
    let mut out = Vec::with_capacity((next_width * next_height * 4) as usize);
    let pixel = |x: u32, y: u32| -> [u32; 4] {
        let x = x.min(width - 1);
        let y = y.min(height - 1);
        let at = ((y * width + x) * 4) as usize;
        [
            rgba[at] as u32,
            rgba[at + 1] as u32,
            rgba[at + 2] as u32,
            rgba[at + 3] as u32,
        ]
    };
    for y in 0..next_height {
        for x in 0..next_width {
            let mut sum = [0u32; 4];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let p = pixel(x * 2 + dx, y * 2 + dy);
                for channel in 0..4 {
                    sum[channel] += p[channel];
                }
            }
            for total in sum {
                out.push((total / 4) as u8);
            }
        }
    }
    out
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

/// Solid-mesh vertices. The color attribute is the vertex
/// color multiplier (Phase 7): painted colors from the mesh,
/// white when unpainted, so the shader can multiply the
/// material base by it. `color` is the flat color for
/// overlay geometry that passes an explicit tint base
/// (white there); mesh buffers pass white and let painted
/// colors show. Normals ride along for the sun shading.
fn mesh_vertices(mesh: &MeshData, color: [f32; 3]) -> Vec<Vertex> {
    mesh.positions
        .iter()
        .zip(&mesh.normals)
        .enumerate()
        .map(|(index, (position, normal))| Vertex {
            position: position.to_array(),
            normal: normal.to_array(),
            color: if mesh.colors.len() == mesh.positions.len() && !mesh.colors.is_empty() {
                let painted = mesh.color(index);
                [
                    color[0] * painted[0],
                    color[1] * painted[1],
                    color[2] * painted[2],
                ]
            } else {
                color
            },
            data: [0.0, 0.0],
            uv: mesh.uv(index),
        })
        .collect()
}

/// Mesh edge lines share the white mesh vertices, so the line
/// gray is applied through the uniform tint.
fn line_tint([r, g, b, a]: [f32; 4]) -> [f32; 4] {
    [r * EDGE_COLOR[0], g * EDGE_COLOR[1], b * EDGE_COLOR[2], a]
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
                uv: [0.0, 0.0],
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
                uv: [0.0, 0.0],
            });
        }
    }
    verts
}

/// Builds the solid mesh and edge lines for one primitive kind from
/// forge-core's CPU geometry.
fn primitive_buffers(device: &wgpu::Device, kind: PrimitiveKind) -> PrimitiveBuffers {
    mesh_buffers(
        device,
        &primitive_mesh(kind),
        &wireframe_edges(kind),
        None,
        &|_| false,
    )
}

/// Builds GPU buffers for one dynamic (edited/modified) mesh.
/// Runs only when the mesh's version key changes.
/// Tipsify (Sander et al. 2007): reorders triangles for the
/// post-transform vertex cache in linear time. Same triangles,
/// same winding, so the image is unchanged.
fn optimize_vertex_cache(indices: &mut [u32], vertex_count: usize) {
    const CACHE: u32 = 16;
    let mut live = vec![0u32; vertex_count];
    for &v in indices.iter() {
        live[v as usize] += 1;
    }
    let mut start = vec![0usize; vertex_count + 1];
    for v in 0..vertex_count {
        start[v + 1] = start[v] + live[v] as usize;
    }
    let mut fill = start.clone();
    let mut adjacent = vec![0u32; indices.len()];
    for (i, &v) in indices.iter().enumerate() {
        adjacent[fill[v as usize]] = (i / 3) as u32;
        fill[v as usize] += 1;
    }
    let source = indices.to_vec();
    let mut emitted = vec![false; source.len() / 3];
    let mut stamp = vec![0u32; vertex_count];
    let mut time = CACHE + 1;
    let mut dead_end: Vec<u32> = Vec::new();
    let mut ring: Vec<u32> = Vec::new();
    let (mut out, mut cursor) = (0, 0);
    let mut fan = source.first().copied();
    while let Some(center) = fan {
        ring.clear();
        for &t in &adjacent[start[center as usize]..start[center as usize + 1]] {
            let t = t as usize;
            if std::mem::replace(&mut emitted[t], true) {
                continue;
            }
            for &v in &source[t * 3..t * 3 + 3] {
                indices[out] = v;
                out += 1;
                dead_end.push(v);
                ring.push(v);
                live[v as usize] -= 1;
                if time - stamp[v as usize] > CACHE {
                    stamp[v as usize] = time;
                    time += 1;
                }
            }
        }
        // Next fan: a neighbor still cached after its own fan.
        fan = ring
            .iter()
            .copied()
            .filter(|&v| live[v as usize] > 0)
            .max_by_key(|&v| {
                let age = time - stamp[v as usize];
                if age + 2 * live[v as usize] <= CACHE {
                    age
                } else {
                    0
                }
            });
        while fan.is_none() {
            let Some(v) = dead_end.pop() else { break };
            fan = (live[v as usize] > 0).then_some(v);
        }
        while fan.is_none() && cursor < source.len() {
            let v = source[cursor];
            fan = (live[v as usize] > 0).then_some(v);
            cursor += 1;
        }
    }
}

/// Whether a local box lies wholly outside one clip plane.
fn outside_view(clip_from_local: Mat4, center: Vec3, half: Vec3) -> bool {
    let mut outside = [true; 6];
    for corner in 0..8 {
        let sign = |bit: u32| if corner & bit == 0 { -1.0 } else { 1.0 };
        let point = center + half * Vec3::new(sign(1), sign(2), sign(4));
        let c = clip_from_local * point.extend(1.0);
        let inside = [
            c.x >= -c.w,
            c.x <= c.w,
            c.y >= -c.w,
            c.y <= c.w,
            c.z >= 0.0,
            c.z <= c.w,
        ];
        for (plane, inside) in outside.iter_mut().zip(inside) {
            *plane &= !inside;
        }
    }
    outside.contains(&true)
}

/// Smallest material group (in indices) worth reordering for
/// the vertex cache. Below this the reorder's scratch arrays
/// (sized by the whole vertex count, per group) cost more
/// than the cache misses they save, and primitive kinds stay
/// in authored order even under a transparent material.
const CACHE_OPTIMIZE_MIN_INDICES: u32 = 8192 * 3;

fn mesh_buffers(
    device: &wgpu::Device,
    mesh: &MeshData,
    edges: &[(Vec3, Vec3)],
    colors: Option<&Vec<[f32; 3]>>,
    preserve_slot: &dyn Fn(u16) -> bool,
) -> PrimitiveBuffers {
    // Scanned first so its scratch memory is freed before the
    // vertex copy below is allocated.
    let open = is_open(mesh);
    // White base: vertex colors (or white) are the multiplier;
    // wireframe shading tints the lines.
    // Edge lines reuse mesh vertices, whose color multiplies
    // the line tint: a black-painted or weight-overlay mesh
    // would hide its own wireframe. Those get neutral white
    // edge endpoints instead (see `edge_index_list`).
    let neutral_edges = colors.is_some_and(|colors| colors.len() == mesh.positions.len())
        || mesh
            .colors
            .iter()
            .any(|color| color[..3] != [1.0, 1.0, 1.0]);
    let mut verts = mesh_vertices(mesh, [1.0, 1.0, 1.0]);
    if let Some(colors) = colors.filter(|colors| colors.len() == verts.len()) {
        for (vertex, color) in verts.iter_mut().zip(colors) {
            vertex.color = *color;
        }
    }
    let remap = weld_vertices(&mut verts);
    let (mut indices, mut groups) = grouped_indices(mesh);
    for index in &mut indices {
        *index = remap[*index as usize];
    }
    drop(remap);
    // Imported triangle order is often random; reorder each
    // large opaque material run so the GPU reuses transformed
    // vertices. Transparent runs keep authored order.
    let mut preserved_slots = Vec::new();
    for group in &groups {
        if group.count < CACHE_OPTIMIZE_MIN_INDICES {
            continue;
        }
        if preserve_slot(group.slot) {
            preserved_slots.push(group.slot);
            continue;
        }
        let range = group.start as usize..(group.start + group.count) as usize;
        optimize_vertex_cache(&mut indices[range], verts.len());
    }
    let mut edge_ids = edge_index_list(&mut verts, edges, neutral_edges);
    // A buffer past the device limit is a validation error, and
    // drawing from it kills the frame: leave the mesh out and
    // report it instead.
    let limit = device.limits().max_buffer_size;
    let bytes = |len: usize, size: usize| len as u64 * size as u64;
    let too_large = bytes(verts.len(), std::mem::size_of::<Vertex>()) > limit
        || bytes(indices.len(), 4) > limit
        || bytes(edge_ids.len(), 4) > limit;
    if too_large {
        verts = Vec::new();
        indices = Vec::new();
        edge_ids = Vec::new();
        groups = Vec::new();
        preserved_slots.clear();
    }
    PrimitiveBuffers {
        index_count: indices.len() as u32,
        vertices: vertex_buffer(device, &verts, "ainforge mesh vertices"),
        indices: index_buffer(device, &indices),
        groups,
        open,
        preserved_slots,
        edge_index_count: edge_ids.len() as u32,
        edge_indices: index_buffer(device, &edge_ids),
        too_large,
    }
}

/// Fast non-cryptographic hasher for buffer-build maps. The
/// default SipHash costs real milliseconds over a heavy
/// import's million face corners, and these keys are our own
/// vertex bytes, not attacker input.
#[derive(Default)]
struct FastHasher(u64);

impl std::hash::Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    fn write_u64(&mut self, value: u64) {
        // FxHash-style rotate-multiply-xor.
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }

    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
}

type FastMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<FastHasher>>;

/// Merges bit-identical vertices in place and returns the old to
/// new index map. Render meshes carry one vertex per face corner,
/// so a smooth surface repeats each vertex about six times.
fn weld_vertices(verts: &mut Vec<Vertex>) -> Vec<u32> {
    let mut remap = Vec::with_capacity(verts.len());
    // Hash to first index. A hash collision only costs one
    // missed merge, because the bytes are compared.
    let mut seen: FastMap<u64, u32> =
        FastMap::with_capacity_and_hasher(verts.len() / 3, Default::default());
    let mut kept = 0usize;
    for read in 0..verts.len() {
        let vertex = verts[read];
        let mut hasher = FastHasher::default();
        std::hash::Hasher::write(&mut hasher, bytemuck::bytes_of(&vertex));
        let next = kept as u32;
        let found = *seen
            .entry(std::hash::Hasher::finish(&hasher))
            .or_insert(next);
        if found != next
            && bytemuck::bytes_of(&verts[found as usize]) == bytemuck::bytes_of(&vertex)
        {
            remap.push(found);
        } else {
            verts[kept] = vertex;
            remap.push(next);
            kept += 1;
        }
    }
    verts.truncate(kept);
    verts.shrink_to_fit();
    remap
}

/// Line-list indices for `edges`, matched to mesh vertices by
/// position. Edges shared through split seam vertices draw once.
/// An endpoint with no mesh vertex (ghost previews carry no
/// mesh) is appended. With `neutral` the endpoints are always
/// appended white, so painted/weight vertex colors cannot
/// tint or hide the lines.
fn edge_index_list(verts: &mut Vec<Vertex>, edges: &[(Vec3, Vec3)], neutral: bool) -> Vec<u32> {
    if edges.is_empty() {
        return Vec::new();
    }
    // Adding 0.0 turns -0.0 into 0.0 so both compare equal.
    let key = |p: [f32; 3]| p.map(|v| (v + 0.0).to_bits());
    let mut by_position: FastMap<[u32; 3], u32> = FastMap::default();
    if !neutral {
        by_position.reserve(verts.len());
        for (index, vertex) in verts.iter().enumerate() {
            by_position
                .entry(key(vertex.position))
                .or_insert(index as u32);
        }
    }
    let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(edges.len());
    for (a, b) in edges {
        let [a, b] = [a, b].map(|p| {
            *by_position.entry(key(p.to_array())).or_insert_with(|| {
                verts.push(Vertex {
                    position: p.to_array(),
                    normal: [0.0, 0.0, 1.0],
                    color: [1.0, 1.0, 1.0],
                    data: [0.0, 0.0],
                    uv: [0.0, 0.0],
                });
                verts.len() as u32 - 1
            })
        });
        pairs.push((a.min(b), a.max(b)));
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs.into_iter().flat_map(|(a, b)| [a, b]).collect()
}

/// Whether any triangle edge lacks an opposite partner. Matches
/// corners by position, because render meshes duplicate vertices
/// per face. A flipped face also reads as open, which is the
/// safe fallback: it draws double-sided instead of vanishing
/// from one side. Runs once per buffer build (cached by mesh
/// key), but sculpt strokes rebuild often, so it sorts one
/// edge list instead of hashing every edge.
fn is_open(mesh: &MeshData) -> bool {
    // Adding 0.0 turns -0.0 into 0.0 so both compare equal.
    let key = |index: u32| {
        mesh.positions[index as usize]
            .to_array()
            .map(|v| (v + 0.0).to_bits())
    };
    let mut edges: Vec<([u32; 3], [u32; 3], i32)> = Vec::with_capacity(mesh.indices.len());
    for triangle in mesh.indices.as_chunks::<3>().0 {
        for i in 0..3 {
            let (a, b) = (key(triangle[i]), key(triangle[(i + 1) % 3]));
            if a == b {
                // Degenerate corner: no surface, no border.
                continue;
            }
            if a < b {
                edges.push((a, b, 1));
            } else {
                edges.push((b, a, -1));
            }
        }
    }
    edges.sort_unstable();
    let mut run = 0_i32;
    for (index, edge) in edges.iter().enumerate() {
        run += edge.2;
        let next_differs = edges
            .get(index + 1)
            .is_none_or(|next| (next.0, next.1) != (edge.0, edge.1));
        if next_differs {
            if run != 0 {
                return true;
            }
            run = 0;
        }
    }
    false
}

/// Triangle indices sorted by material slot with the group
/// runs, so each slot draws in one call with its material.
/// Triangle order inside a group is preserved.
fn grouped_indices(mesh: &MeshData) -> (Vec<u32>, Vec<IndexGroup>) {
    let triangles = mesh.indices.len() / 3;
    let mut order: Vec<usize> = (0..triangles).collect();
    order.sort_by_key(|&triangle| mesh.triangle_material(triangle));
    let mut indices = Vec::with_capacity(mesh.indices.len());
    let mut groups: Vec<IndexGroup> = Vec::new();
    for triangle in order {
        let slot = mesh.triangle_material(triangle);
        match groups.last_mut() {
            Some(group) if group.slot == slot => group.count += 3,
            _ => groups.push(IndexGroup {
                slot,
                start: indices.len() as u32,
                count: 3,
            }),
        }
        indices.extend_from_slice(&mesh.indices[triangle * 3..triangle * 3 + 3]);
    }
    if groups.is_empty() {
        groups.push(IndexGroup {
            slot: 0,
            start: 0,
            count: 0,
        });
    }
    (indices, groups)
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
    // Dim on purpose: the grid is a reference under the model,
    // not a pattern competing with it. The shader fades minor
    // lines further with distance/screen density and caps
    // their alpha at half (see shader.wgsl grid fade).
    let minor = [0.038, 0.042, 0.052];
    let major = [0.10, 0.11, 0.135];
    let mut verts = Vec::new();
    let mut push = |a: Vec3, b: Vec3, color: [f32; 3], kind: f32| {
        for p in [a, b] {
            verts.push(Vertex {
                position: p.to_array(),
                normal: [0.0, 0.0, 1.0],
                color,
                data: [kind, 0.0],
                uv: [0.0, 0.0],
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
        let x_color = if i == 0 { [0.22, 0.46, 0.22] } else { base };
        let y_color = if i == 0 { [0.52, 0.20, 0.20] } else { base };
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

    #[test]
    fn vertex_cache_order_keeps_triangles_and_reduces_misses() {
        // 40x40 quad grid with its triangles scattered.
        let mut triangles = Vec::new();
        for y in 0..40u32 {
            for x in 0..40u32 {
                let a = y * 41 + x;
                triangles.push([a, a + 1, a + 41]);
                triangles.push([a + 1, a + 42, a + 41]);
            }
        }
        let count = triangles.len();
        let mut indices: Vec<u32> = (0..count)
            .flat_map(|i| triangles[i * 1201 % count])
            .collect();
        let misses = |indices: &[u32]| {
            let mut cache = std::collections::VecDeque::new();
            let mut misses = 0;
            for &v in indices {
                if !cache.contains(&v) {
                    misses += 1;
                    cache.push_back(v);
                    if cache.len() > 16 {
                        cache.pop_front();
                    }
                }
            }
            misses
        };
        let sorted = |indices: &[u32]| {
            let mut t = indices.as_chunks::<3>().0.to_vec();
            t.sort();
            t
        };
        let (before, expected) = (misses(&indices), sorted(&indices));
        optimize_vertex_cache(&mut indices, 41 * 41);
        assert_eq!(sorted(&indices), expected);
        println!("cache misses {before} -> {}", misses(&indices));
        assert!(misses(&indices) * 2 < before);
    }

    #[test]
    fn view_culling_only_drops_fully_outside_boxes() {
        let half = Vec3::splat(0.1);
        assert!(!outside_view(
            Mat4::IDENTITY,
            Vec3::new(0.0, 0.0, 0.5),
            half
        ));
        assert!(!outside_view(
            Mat4::IDENTITY,
            Vec3::new(1.05, 0.0, 0.5),
            half
        ));
        assert!(outside_view(Mat4::IDENTITY, Vec3::new(1.2, 0.0, 0.5), half));
        // Fully behind the near plane.
        assert!(outside_view(
            Mat4::IDENTITY,
            Vec3::new(0.0, 0.0, -0.5),
            half
        ));
        // Crossing the near plane, and a box enclosing the
        // camera: never culled.
        assert!(!outside_view(
            Mat4::IDENTITY,
            Vec3::new(0.0, 0.0, 0.0),
            half
        ));
        assert!(!outside_view(
            Mat4::IDENTITY,
            Vec3::new(0.0, 0.0, 0.5),
            Vec3::splat(10.0)
        ));
    }

    #[test]
    fn vertex_cache_order_handles_empty_and_degenerate() {
        let mut empty: Vec<u32> = Vec::new();
        optimize_vertex_cache(&mut empty, 0);
        assert!(empty.is_empty());
        let mut indices = vec![0, 0, 0, 0, 1, 2, 2, 2, 1];
        let mut expected = indices.clone();
        expected.sort_unstable();
        optimize_vertex_cache(&mut indices, 3);
        let mut sorted = indices.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, expected);
    }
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
    fn grid_minor_lines_are_dimmer_than_major_and_axes() {
        // The floor must read as a reference, not a mesh: minor
        // lines stay well under major lines, which stay under
        // the axes. (Distance/density fade and the minor alpha
        // cap live in shader.wgsl; this pins the base colors.)
        let verts = grid_lines();
        let peak = |kind: f32| {
            verts
                .iter()
                .filter(|v| v.data[0] == kind)
                .flat_map(|v| v.color)
                .fold(0.0_f32, f32::max)
        };
        assert!(peak(1.0) < 0.08, "minor peak {}", peak(1.0));
        assert!(peak(1.0) < peak(2.0), "minor vs major");
        assert!(peak(2.0) < peak(3.0), "major vs axis");
        // Every kind is present: 21 lines per direction.
        assert_eq!(verts.len(), 21 * 2 * 2);
    }

    #[test]
    fn dynamic_vertex_builders_keep_counts_and_colors() {
        // Edited cube through the real core path: flat-shaded
        // triangles plus the 12 true edges, no diagonals.
        let mesh = forge_core::EditMesh::from_primitive(PrimitiveKind::Cube);
        let data = mesh.to_mesh_data();
        let verts = mesh_vertices(&data, [1.0, 1.0, 1.0]);
        assert_eq!(verts.len(), data.positions.len());
        // Unpainted: white multiplier.
        assert!(verts.iter().all(|v| v.color == [1.0, 1.0, 1.0]));
        // Painted: colors ride the attribute.
        let mut painted = data.clone();
        painted.colors = vec![[1.0, 0.0, 0.0, 1.0]; painted.positions.len()];
        let verts = mesh_vertices(&painted, [1.0, 1.0, 1.0]);
        assert!(verts.iter().all(|v| v.color == [1.0, 0.0, 0.0]));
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
    #[test]
    fn welding_and_edge_indices_share_vertices() {
        let mesh = primitive_mesh(PrimitiveKind::Cube);
        let mut verts = mesh_vertices(&mesh, [1.0; 3]);
        let doubled: Vec<Vertex> = verts.iter().chain(verts.iter()).copied().collect();
        let count = verts.len();
        verts = doubled;
        let remap = weld_vertices(&mut verts);
        assert_eq!(verts.len(), count);
        assert_eq!(remap[0], remap[count]);
        let edges = wireframe_edges(PrimitiveKind::Cube);
        let indices = edge_index_list(&mut verts, &edges, false);
        assert_eq!(indices.len(), 24, "12 cube edges");
        assert_eq!(verts.len(), count, "no extra vertices needed");
        // A ghost preview has edges and no mesh.
        let mut empty = Vec::new();
        assert_eq!(edge_index_list(&mut empty, &edges, false).len(), 24);
        assert_eq!(empty.len(), 8);
    }

    #[test]
    fn weld_keeps_uv_seams_and_hard_normals_split() {
        // Same position, different UV or normal: shading and
        // texture seams must survive welding bit-exactly.
        let base = Vertex {
            position: [1.0, 2.0, 3.0],
            normal: [0.0, 0.0, 1.0],
            color: [1.0; 3],
            data: [0.0; 2],
            uv: [0.25, 0.5],
        };
        let mut seam = base;
        seam.uv = [0.75, 0.5];
        let mut hard = base;
        hard.normal = [1.0, 0.0, 0.0];
        let mut verts = vec![base, seam, hard, base];
        let remap = weld_vertices(&mut verts);
        assert_eq!(verts.len(), 3);
        assert_eq!(remap, vec![0, 1, 2, 0]);
    }

    #[test]
    fn neutral_edges_stay_visible_on_black_paint() {
        let mesh = primitive_mesh(PrimitiveKind::Cube);
        let mut verts = mesh_vertices(&mesh, [1.0; 3]);
        for vertex in &mut verts {
            vertex.color = [0.0; 3];
        }
        let count = verts.len();
        let edges = wireframe_edges(PrimitiveKind::Cube);
        let indices = edge_index_list(&mut verts, &edges, true);
        assert_eq!(indices.len(), 24);
        assert!(indices.iter().all(|&index| index as usize >= count));
        assert!(verts[count..].iter().all(|vertex| vertex.color == [1.0; 3]));
    }

    #[test]
    fn heavy_grid_welds_to_shared_vertices() {
        // 200x200 quads as face corners: 240k corners weld to
        // the 201x201 grid, edges dedupe to the grid lines.
        let n = 200usize;
        let corner = |x: usize, y: usize| Vertex {
            position: [x as f32, y as f32, 0.0],
            normal: [0.0, 0.0, 1.0],
            color: [1.0; 3],
            data: [0.0; 2],
            uv: [x as f32 / n as f32, y as f32 / n as f32],
        };
        let mut verts = Vec::with_capacity(n * n * 6);
        let mut edges = Vec::new();
        for y in 0..n {
            for x in 0..n {
                for (cx, cy) in [
                    (x, y),
                    (x + 1, y),
                    (x + 1, y + 1),
                    (x, y),
                    (x + 1, y + 1),
                    (x, y + 1),
                ] {
                    verts.push(corner(cx, cy));
                }
                edges.push((
                    Vec3::new(x as f32, y as f32, 0.0),
                    Vec3::new(x as f32 + 1.0, y as f32, 0.0),
                ));
                edges.push((
                    Vec3::new(x as f32, y as f32, 0.0),
                    Vec3::new(x as f32, y as f32 + 1.0, 0.0),
                ));
            }
        }
        let started = std::time::Instant::now();
        let remap = weld_vertices(&mut verts);
        assert_eq!(verts.len(), (n + 1) * (n + 1));
        assert_eq!(remap.len(), n * n * 6);
        let indices = edge_index_list(&mut verts, &edges, false);
        // Bottom + left edge per cell, deduped: 2 per cell.
        assert_eq!(indices.len(), 4 * n * n);
        eprintln!("heavy weld+edges: {:?}", started.elapsed());
    }

    #[test]
    fn only_meshes_with_holes_are_open() {
        let mut mesh = forge_core::EditMesh::from_primitive(PrimitiveKind::Sphere);
        assert!(!is_open(&mesh.to_mesh_data()));
        assert!(!is_open(&mesh.to_mesh_data_smooth_by_angle(50.0)));
        mesh.delete_faces(&[30]).expect("delete");
        assert!(is_open(&mesh.to_mesh_data_smooth_by_angle(50.0)));
        for kind in PrimitiveKind::ALL {
            assert_eq!(
                is_open(&primitive_mesh(kind)),
                kind == PrimitiveKind::Plane,
                "{kind:?}"
            );
        }
        // One flipped face in a closed mesh reads as open, so it
        // draws double-sided instead of vanishing from one side.
        let mut flipped = primitive_mesh(PrimitiveKind::Cube);
        flipped.indices.swap(1, 2);
        assert!(is_open(&flipped));
        // A degenerate triangle adds no border.
        let mut degenerate = primitive_mesh(PrimitiveKind::Cube);
        degenerate.indices.extend_from_slice(&[0, 0, 1]);
        assert!(!is_open(&degenerate));
    }

    #[test]
    fn grouped_indices_sort_by_slot() {
        let mut mesh = forge_core::EditMesh::from_primitive(PrimitiveKind::Cube);
        mesh.assign_face_material(&[0], 1).expect("assign");
        let data = mesh.to_mesh_data();
        let (indices, groups) = grouped_indices(&data);
        assert_eq!(indices.len(), data.indices.len());
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].slot, 0);
        assert_eq!(groups[0].count, 30);
        assert_eq!(groups[1].slot, 1);
        assert_eq!(groups[1].start, 30);
        assert_eq!(groups[1].count, 6);
        // Pristine primitive: one group.
        let (_, groups) = grouped_indices(&primitive_mesh(PrimitiveKind::Sphere));
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].slot, 0);
    }

    #[test]
    fn shadow_cameras_cover_the_scene() {
        let sun = RenderLight {
            kind: LightKind::Sun,
            position: Vec3::new(4.0, -3.0, 8.0),
            direction: Vec3::new(-0.45, 0.35, -0.82).normalize(),
            color: [1.0; 3],
            strength: 1.0,
            radius: 30.0,
            cone_deg: 45.0,
            cast_shadow: true,
        };
        let vp = shadow_view_proj(&sun, Vec3::ZERO, 6.0);
        for point in [
            Vec3::ZERO,
            Vec3::new(2.0, 0.0, 1.0),
            Vec3::new(-2.0, 1.0, 0.0),
        ] {
            let clip = vp * point.extend(1.0);
            let ndc = clip.truncate() / clip.w;
            assert!(
                ndc.x.abs() <= 1.0 && ndc.y.abs() <= 1.0 && (0.0..=1.0).contains(&ndc.z),
                "sun shadow frustum contains {point:?}: {ndc:?}"
            );
        }
        // Spot straight down at the origin covers the floor point.
        let spot = RenderLight {
            kind: LightKind::Spot,
            position: Vec3::new(0.0, 0.0, 5.0),
            direction: Vec3::new(0.0, 0.0, -1.0),
            cone_deg: 35.0,
            radius: 18.0,
            ..sun
        };
        let vp = shadow_view_proj(&spot, Vec3::ZERO, 6.0);
        let clip = vp * Vec3::ZERO.extend(1.0);
        let ndc = clip.truncate() / clip.w;
        assert!(ndc.x.abs() < 0.01 && ndc.y.abs() < 0.01);
        assert!((0.0..=1.0).contains(&ndc.z), "spot depth {ndc:?}");
        assert!(shadow_texel_world(&sun, 6.0, 1024) > 0.0);
    }

    fn draw_object(model: Mat4) -> DrawObject {
        DrawObject {
            kind: Some(PrimitiveKind::Cube),
            model,
            selected: false,
            outline: false,
            mesh: None,
            local_center: Vec3::ZERO,
            half_extents: Vec3::ONE,
            overlay: None,
            ghost: None,
            material_slots: Vec::new(),
        }
    }

    fn sun_light() -> RenderLight {
        RenderLight {
            kind: LightKind::Sun,
            position: Vec3::new(4.0, -3.0, 8.0),
            direction: Vec3::new(-0.45, 0.35, -0.82).normalize(),
            color: [1.0; 3],
            strength: 1.15,
            radius: 30.0,
            cone_deg: 45.0,
            cast_shadow: true,
        }
    }

    #[test]
    fn shadow_cache_key_tracks_only_depth_inputs() {
        let objects = vec![draw_object(Mat4::from_translation(Vec3::new(
            0.0, 0.0, 1.0,
        )))];
        let (center, radius) = scene_bounds(&objects);
        let key = |light: &RenderLight, objects: &[DrawObject]| {
            shadow_cache_key(light, center, radius, 1024, shadow_objects_hash(objects))
        };
        let base = key(&sun_light(), &objects);
        // Identical frame (camera orbit changes nothing here):
        // same key, shadow pass skipped.
        assert_eq!(base, key(&sun_light(), &objects));
        // Color/strength shade only; they must not dirty depth.
        let mut recolored = sun_light();
        recolored.color = [1.0, 0.2, 0.2];
        recolored.strength = 3.0;
        assert_eq!(base, key(&recolored, &objects));
        // Selection does not cast.
        let mut selected = objects.clone();
        selected[0].selected = true;
        assert_eq!(base, key(&sun_light(), &selected));
        // Moving a caster, re-aiming the sun, or resizing the
        // map each dirty the map.
        let moved = vec![draw_object(Mat4::from_translation(Vec3::new(
            1.0, 0.0, 1.0,
        )))];
        assert_ne!(base, key(&sun_light(), &moved));
        let mut reaimed = sun_light();
        reaimed.direction = Vec3::new(0.0, 0.0, -1.0);
        assert_ne!(base, key(&reaimed, &objects));
        assert_ne!(
            base,
            shadow_cache_key(
                &sun_light(),
                center,
                radius,
                2048,
                shadow_objects_hash(&objects)
            )
        );
    }

    #[test]
    fn scene_bounds_fit_the_casters_not_the_origin() {
        // One resting cube: center on the cube, radius well
        // under the old origin-anchored 4.0 minimum.
        let objects = vec![draw_object(Mat4::from_translation(Vec3::new(
            0.0, 0.0, 1.0,
        )))];
        let (center, radius) = scene_bounds(&objects);
        assert_eq!(center, Vec3::new(0.0, 0.0, 1.0));
        assert!(radius > 3.5 && radius < 4.5, "radius {radius}");
        // A cube far from the origin fits around itself instead
        // of stretching the frustum back to the grid center.
        let far = vec![draw_object(Mat4::from_translation(Vec3::new(
            20.0, 0.0, 1.0,
        )))];
        let (center, radius) = scene_bounds(&far);
        assert_eq!(center, Vec3::new(20.0, 0.0, 1.0));
        assert!(radius < 4.5, "radius {radius}");
        // Empty scene: a sane default, never NaN or zero.
        let (center, radius) = scene_bounds(&[]);
        assert_eq!(center, Vec3::ZERO);
        assert_eq!(radius, 3.0);
    }

    #[test]
    fn downscale_half_averages() {
        let rgba: Vec<u8> = (0..16).flat_map(|i| [i * 16, 0, 0, 255]).collect();
        let out = downscale_half(&rgba, 4, 4);
        assert_eq!(out.len(), 2 * 2 * 4);
        // First output averages pixels 0,1,4,5 reds 0,16,64,80.
        assert_eq!(out[0], 40);
        assert_eq!(downscale_half(&[9, 9, 9, 255], 1, 1), vec![9, 9, 9, 255]);
    }

    #[test]
    fn uniform_layouts_match_the_shader() {
        // Per-draw block fills the 256-byte dynamic-offset slot
        // exactly now that material fields ride along.
        assert_eq!(std::mem::size_of::<Uniforms>(), SLOT as usize);
        // Lights block: 8 lights x 64 + 2 matrices x 64 + params.
        assert_eq!(std::mem::size_of::<LightsUniform>(), 8 * 64 + 2 * 64 + 16);
        assert_eq!(std::mem::size_of::<Vertex>(), 13 * 4);
    }

    #[test]
    fn shadow_throttle_during_drag() {
        // Not dragging: always due (release catches up).
        assert!(shadow_render_due(false, true, Some(Duration::ZERO)));
        // Dragging with no map yet: render once.
        assert!(shadow_render_due(true, false, Some(Duration::ZERO)));
        // Dragging inside the interval: throttled.
        assert!(!shadow_render_due(
            true,
            true,
            Some(Duration::from_millis(50))
        ));
        // Dragging past the interval: due (10 Hz cap).
        assert!(shadow_render_due(true, true, Some(SHADOW_DRAG_INTERVAL)));
        assert!(shadow_render_due(true, true, None));
    }
    #[test]
    fn node_shaders_validate_with_naga() {
        let flat = node_shader_source(None).unwrap();
        assert!(!flat.contains(NODE_GRAPH_MARKER));
        assert!(flat.contains("ainforge_node_material"));
        for graph in [
            NodeGraph::preset_marble(),
            NodeGraph::preset_checker_floor(),
            NodeGraph::preset_gradient(),
            forge_core::default_graph_for_material(&Material::default_gray(MaterialId(0))),
        ] {
            let source = node_shader_source(Some(&graph)).unwrap();
            assert!(!source.contains(NODE_GRAPH_MARKER));
            assert!(source.contains("fn ainforge_node_material"));
        }
    }

    #[test]
    fn node_graph_hash_ignores_layout_tracks_params() {
        let mut graph = NodeGraph::preset_marble();
        let before = node_graph_hash(&graph);
        graph.nodes[1].pos = [999.0, -50.0];
        graph.nodes[1].name = "Renamed".to_string();
        assert_eq!(node_graph_hash(&graph), before, "layout only");
        if let NodeKind::Noise { scale, .. } = &mut graph.nodes[1].kind {
            *scale += 1.0;
        }
        assert_ne!(node_graph_hash(&graph), before, "param change");
    }

    #[test]
    fn node_material_transparency_samples_graph() {
        let mut material = RenderMaterial::default_gray();
        assert!(!material.is_transparent());
        let mut graph =
            forge_core::default_graph_for_material(&Material::default_gray(MaterialId(0)));
        // Wire a 0.5 value into alpha.
        let value = graph
            .add_node(NodeKind::Value { value: 0.5 }, [0.0, 0.0])
            .unwrap();
        let output = graph.output_node().unwrap().id;
        graph
            .add_connection(value, "value", output, "alpha")
            .unwrap();
        material.node_graph = Some(Arc::new(graph));
        assert!(material.is_transparent());
    }
}
