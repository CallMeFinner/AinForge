//! Thumb Forge editor shell: one fixed landscape layout where only
//! the tools change with the mode. Object mode fills the slots
//! with object tools (add, gizmo transform, outliner, properties,
//! modifiers, projects, export); edit mode swaps in mesh tools
//! (selection, extrude/inset/bevel/loop cut/merge/fill/delete,
//! vertex gizmo) and sculpt mode swaps in brushes, in the same
//! slots, never a new layout.
//!
//! Theme: navy studio. Amber marks the active tool
//! and selection only. Flat fills, no blur, cheap on phone GPUs.
//! Every interactive target is at least 48 design points and every button does
//! something real; unavailable actions render dimmed instead of
//! pretending to work.

mod header;
mod import_ui;
mod left;
mod node_editor;
mod overlay;
mod phase6_ui;
mod phase7_ui;
mod ribbon;
mod rig_ui;
mod timeline;

use import_ui::import_panel;
use node_editor::node_editor_overlay;
use phase6_ui::{curve_props, curve_strip, draw_curve_overlay, text_dialog, text_props};
use phase7_ui::{
    assets_panel, constraints_section, draw_paint_cursor, geometry_editor_overlay, paint_rail,
    paint_strip, uv_panel, GalleryDownloadIntent, ImportMode,
};
use rig_ui::{draw_bones, rig_panel};
use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use timeline::{timeline_strip, TimelineState};

use egui::{pos2, vec2, Align2, Color32, FontId, Frame, Pos2, Rect, Sense, Stroke, StrokeKind};
use forge_core::history::History;
use forge_core::mesh::MeshData;
use forge_core::{
    sculpt_density_hint, sculpt_refusal, weight_color, Axis, BoneId, Channel, CurvePreset,
    EditMesh, Interpolation, LightKind, MaterialId, MergeMode, Modifier, ModifierKind, ObjectId,
    ObjectKind, OrbitCamera, PrimitiveKind, Scene, SceneObject, SculptBrush, SculptDab,
    SculptStroke, SculptSymmetry, TextureData, Transform, ViewCamera, ANIMATION_FPS_CHOICES,
    MATERIAL_PRESETS, MAX_BONES, MAX_DEFORM_VERTICES, MAX_SCULPT_VERTICES, MAX_SHAPE_KEYS,
};
use forge_render::{
    DrawObject, DynamicMesh, EditOverlay, FrameScene, RenderLight, RenderMaterial, Shading,
    MAX_LIGHTS, MAX_SHADOW_LIGHTS,
};
use glam::{EulerRot, Vec3};

use crate::avatar::avatar_key;
use crate::cloud::{
    AdminReport, CloudError, CloudEvent, CloudProject, CloudService, DownloadedProject,
    GalleryDownload, GalleryItem, ProjectVersion, Session, MAX_CLOUD_PROJECTS,
    MAX_CLOUD_PROJECT_BYTES, MAX_GALLERY_ITEMS_PER_USER, MAX_GALLERY_PAYLOAD_BYTES,
    MAX_GALLERY_PUBLISHES_PER_DAY, MAX_GALLERY_THUMBNAIL_BYTES,
};
use crate::quality::Quality;

pub const BG: Color32 = Color32::from_rgb(0x17, 0x1C, 0x28);
pub const PANEL: Color32 = Color32::from_rgb(0x1B, 0x21, 0x2E);
pub const LINE: Color32 = Color32::from_rgb(0x2C, 0x34, 0x46);
pub const TEXT: Color32 = Color32::from_rgb(0xF1, 0xF4, 0xFA);
pub const MUTED: Color32 = Color32::from_rgb(0x93, 0xA0, 0xB8);
pub const ORANGE: Color32 = Color32::from_rgb(0xFF, 0xB0, 0x2E);
/// Raised fill for the active tile/row (orange edge marks it).
const PANEL_2: Color32 = Color32::from_rgb(0x23, 0x2B, 0x3D);
/// Hover fill for tiles, rows, and buttons.
const HOVER: Color32 = Color32::from_rgb(0x26, 0x2E, 0x3F);
/// Pressed fill, one step lighter than hover.
const ACTIVE_BG: Color32 = Color32::from_rgb(0x3A, 0x33, 0x29);

// Fixed Thumb Forge slots. These never change with mode or
// panel, so the viewport only resizes when a right panel opens
// or closes, never while switching tools, modes, or panels.
// Desktop-style frame: menu bar, toolbar, tool column, docked
// sidebar (outliner over properties) and a bottom strip.
const MENU_BAR_H: f32 = 48.0;
const TOOLBAR_H: f32 = 58.0;
const BOTTOM_STRIP_H: f32 = 64.0;
/// Timeline panel height: two 48-point control rows plus
/// padding. The bottom slot grows only when the timeline
/// opens/closes — never while scrubbing or playing.
const TIMELINE_H: f32 = 264.0;
const LEFT_RAIL_W: f32 = 92.0;
const LEFT_RAIL_MAX_W: f32 = 200.0;
/// Every right panel shares this slot width and padding.
const DOCK_W: f32 = 320.0;
const DOCK_MIN_W: f32 = 290.0;
const DOCK_MAX_W: f32 = 520.0;
/// Touch reach of a side panel's drag-to-resize edge.
const RESIZE_GRAB: f32 = 16.0;
/// Seconds for hover, press and selection transitions.
const ANIM_S: f32 = 0.16;
const PANEL_PAD: f32 = 14.0;
/// Menu-bar dropdown content width.
const MENU_W: f32 = 260.0;
/// One corner radius for floating panels, one for controls.
const RADIUS_PANEL: u8 = 14;
const RADIUS_CONTROL: u8 = 10;
const AXIS_COLORS: [Color32; 3] = [
    Color32::from_rgb(0xE0, 0x52, 0x52),
    Color32::from_rgb(0x60, 0xC4, 0x60),
    Color32::from_rgb(0x56, 0x8C, 0xF0),
];
const AXIS_NAMES: [&str; 3] = ["X", "Y", "Z"];
/// Gizmo axes are drawn this long on screen regardless of zoom, so
/// they stay thumb-sized at any camera distance.
const GIZMO_LEN_PT: f32 = 104.0;
/// A press this close (points) to a gizmo axis grabs it.
const GIZMO_PICK_PT: f32 = 32.0;
/// An axis pointing near the camera projects shorter than this; it
/// cannot be dragged sensibly, so it is not pickable until the
/// user orbits a little.
const GIZMO_MIN_SCREEN_PT: f32 = 18.0;
/// Above this many edited faces, autosave runs off the UI thread.
const BACKGROUND_AUTOSAVE_FACES: usize = 20_000;
const AUTOSAVE_RETRY: Duration = Duration::from_secs(30);
const AUTOSAVE_DEBOUNCE: Duration = Duration::from_millis(1000);
/// Warn in the UI when this many object slots remain under
/// `forge_render::MAX_RENDERABLE_OBJECTS` (the shared cap).
const CAP_WARN_REMAINING: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Select,
    Move,
    Rotate,
    Scale,
    Orbit,
    Pan,
}

impl Tool {
    fn is_transform(self) -> bool {
        matches!(self, Tool::Move | Tool::Rotate | Tool::Scale)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RightPanel {
    Props,
    Mods,
    Mat,
    Rig,
    UV,
    Assets,
    Files,
    Gallery,
}

/// One pending Render-button job for the app loop, which owns
/// the GPU. The editor builds the scene; the app renders and
/// hands the PNG (or error) back to `finish_render`.
#[derive(Clone, Copy, Debug)]
pub struct RenderRequest {
    pub width: u32,
    pub height: u32,
    pub quality: Quality,
}

/// Editor mode, switched from the top-bar pill. Edit and
/// Sculpt both work on the selected mesh object's base mesh
/// (the cage); modifiers ghost behind the cage in both, and
/// preview as the real surface in Object mode. Camera and
/// light objects have no mesh, so Edit/Sculpt explain that
/// instead of sitting dimmed and dead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Object,
    Edit,
    Sculpt,
    /// Paint (Phase 7): vertex colors, texture canvas, or
    /// bone weights on the selected mesh cage.
    Paint,
    /// Rigging (Phase 5): Edit Bones / Pose sub-modes on the
    /// selected armature, toggled in the bottom strip. Bones
    /// edits rest head/tail/parent; Pose rotates bones and
    /// keys them. Weights and shape keys live in the Rig
    /// panel and work from Edit mode too.
    Rig,
}

/// Rig sub-mode: rest-bone editing vs posing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RigSubMode {
    Bones,
    Pose,
}

/// One in-progress sculpt stroke: the finger is down and
/// dabs are landing. The scene snapshot from stroke start
/// becomes the single history entry at stroke end, so a whole
/// stroke undoes in one step however many dabs it took.
struct SculptDrag {
    id: ObjectId,
    brush: SculptBrush,
    stroke: SculptStroke,
    start_scene: Scene,
    /// Last dab center (mesh-local) and the damped finger
    /// target it chases. Dabs are spaced along the segment
    /// between them, so fast strokes stay continuous and
    /// slow strokes do not pile strength in one spot.
    last_dab: Vec3,
    damped: Vec3,
    /// Damped surface normal, so Draw/Flatten direction does
    /// not jump face-to-face on a faceted mesh mid-stroke.
    damped_normal: Vec3,
    /// The finger has touched the surface at least once this
    /// stroke, so `last_dab`/`damped` are real points.
    started: bool,
    /// Any dab actually moved vertices (a stroke over empty
    /// space or past the cap records no history).
    changed: bool,
}

/// Brush cursor for the viewport overlay: screen center plus
/// projected radius in points, refreshed on hover/press/drag
/// in sculpt mode. `on_surface` is false when the ray misses
/// the mesh; the circle then shows where the brush would land
/// at the orbit-target depth, dimmed.
#[derive(Clone, Copy)]
struct SculptCursor {
    center: Pos2,
    radius_pt: f32,
    on_surface: bool,
    /// Hit point in mesh-local space, for drawing the
    /// symmetry mirror circles. None on a miss.
    local_point: Option<Vec3>,
    /// Cache stamp: recompute only when the finger, the mesh
    /// (revision), the brush radius, or the camera actually
    /// changed, so an idle sculpt viewport never raycasts
    /// per frame but wheel-zoom still rescales the circle.
    stamp: (Pos2, u64, f32, f32, f32, f32),
}

/// Persistent edit-mode tools. The mesh operators (extrude,
/// inset, ...) are momentary actions on the rail, not tools:
/// tapping one runs it with a default value and the redo panel
/// adjusts the number, which is the desktop-editor workflow sized for
/// thumbs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EditTool {
    Select,
    Move,
    Rotate,
    Scale,
}

impl EditTool {
    fn to_tool(self) -> Tool {
        match self {
            EditTool::Select => Tool::Select,
            EditTool::Move => Tool::Move,
            EditTool::Rotate => Tool::Rotate,
            EditTool::Scale => Tool::Scale,
        }
    }
}

/// Which mesh element tap/box selection and the operators act on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SelectMode {
    Vertex,
    Edge,
    Face,
}

impl SelectMode {
    fn label(self) -> &'static str {
        match self {
            SelectMode::Vertex => "vertices",
            SelectMode::Edge => "edges",
            SelectMode::Face => "faces",
        }
    }
}

/// Edit-mode selection, one set per element kind. Only the set
/// for the active [`SelectMode`] is live; switching modes
/// converts it (face corners become the vertex selection, and
/// so on) instead of keeping three stale selections.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct EditSelection {
    vertices: BTreeSet<u32>,
    edges: BTreeSet<(u32, u32)>,
    faces: BTreeSet<u32>,
}

impl EditSelection {
    fn clear(&mut self) {
        self.vertices.clear();
        self.edges.clear();
        self.faces.clear();
    }

    fn count(&self, mode: SelectMode) -> usize {
        match mode {
            SelectMode::Vertex => self.vertices.len(),
            SelectMode::Edge => self.edges.len(),
            SelectMode::Face => self.faces.len(),
        }
    }
}

/// Mesh operators on the edit rail. The first four carry a
/// numeric parameter the redo panel can amend after the fact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpKind {
    Extrude,
    Inset,
    Bevel,
    LoopCut,
    Merge,
    Fill,
    Delete,
}

impl OpKind {
    fn label(self) -> &'static str {
        match self {
            OpKind::Extrude => "Extrude",
            OpKind::Inset => "Inset",
            OpKind::Bevel => "Bevel",
            OpKind::LoopCut => "Loop Cut",
            OpKind::Merge => "Merge",
            OpKind::Fill => "Fill",
            OpKind::Delete => "Delete",
        }
    }

    /// Parameter a tap on the rail runs with; the redo panel
    /// adjusts from there.
    fn default_value(self) -> f32 {
        match self {
            OpKind::Extrude => 0.5,
            OpKind::Inset => 0.15,
            OpKind::Bevel => 0.1,
            OpKind::LoopCut => 0.5,
            _ => 0.0,
        }
    }

    fn redoable(self) -> bool {
        matches!(
            self,
            OpKind::Extrude | OpKind::Inset | OpKind::Bevel | OpKind::LoopCut
        )
    }
}

/// Redo panel state for a mesh operator: re-running the operator
/// from the pre-op scene snapshot with a new number amends the
/// history entry the operator recorded, exactly like the gizmo
/// redo panel. `last_good_*` is the newest parameter set that
/// actually applied, so a rejected amend (bevel too wide)
/// leaves both the mesh and the panel at the last good value.
struct OpRedo {
    id: ObjectId,
    kind: OpKind,
    value: f32,
    cuts: u32,
    last_good_value: f32,
    last_good_cuts: u32,
    base_scene: Scene,
    selection: EditSelection,
    select_mode: SelectMode,
}

/// Cached evaluated geometry for one object, keyed by the
/// editor's scene revision. Rebuilt only when the revision (or
/// the edit-cage flag) changes, so an unchanged scene never
/// re-evaluates modifiers or rebuilds GPU buffers per frame.
type EdgeLines = (Arc<Vec<(u32, u32)>>, Vec<(Vec3, Vec3)>);

/// The object fields an evaluated mesh is built from, for
/// objects without deformation.
struct GeometrySource {
    object: SceneObject,
}

impl GeometrySource {
    fn of(object: &SceneObject) -> Self {
        Self {
            object: object.clone(),
        }
    }

    fn matches(&self, now: &SceneObject) -> bool {
        fn same<T>(a: &Option<Arc<T>>, b: &Option<Arc<T>>) -> bool {
            match (a, b) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
        }
        let then = &self.object;
        !now.has_deformation()
            && then.kind == now.kind
            && same(&then.edited_mesh, &now.edited_mesh)
            && same(&then.uv_map, &now.uv_map)
            && then.modifiers == now.modifiers
            && then.vertex_colors == now.vertex_colors
            && then.geometry_nodes == now.geometry_nodes
            && then.curve == now.curve
            && then.text == now.text
    }
}

struct CachedMesh {
    /// None for cages and deformed objects: never reused.
    source: Option<GeometrySource>,
    revision: u64,
    /// True when this is the base mesh shown in edit mode
    /// rather than the modifier-evaluated mesh.
    edit_cage: bool,
    /// Version key handed to the renderer for its buffer cache.
    key: u64,
    data: Arc<MeshData>,
    edges: Arc<Vec<(Vec3, Vec3)>>,
    /// Edge index pairs plus a hash of the face topology
    /// they came from. Sculpt dabs and gizmo drags move
    /// vertices without changing topology, so the next
    /// rebuild reuses the indices (positions re-read) instead
    /// of re-running the BTreeSet edge scan per dab; the hash
    /// keeps a same-count topology change from reusing stale
    /// indices.
    edge_indices: Arc<Vec<(u32, u32)>>,
    topology_hash: u64,
    center: Vec3,
    half: Vec3,
    vertex_count: usize,
    face_count: usize,
    /// Modifier evaluation error, when the stack does not
    /// evaluate. The viewport then shows the base mesh (or the
    /// pristine primitive) and the Mods/Props panels say why.
    error: Option<String>,
    /// False only for a pristine object whose modifiers fail:
    /// it keeps drawing from the shared primitive buffers.
    dynamic: bool,
    /// Evaluated-mesh edges for the edit-mode ghost preview;
    /// empty outside edit mode or with no active modifiers.
    ghost_edges: Arc<Vec<(Vec3, Vec3)>>,
    ghost_key: u64,
    /// Preview frame bits this geometry deformed at; playback
    /// rebuilds deformed meshes per frame, static ones never.
    frame_bits: Option<u32>,
    /// Weight-overlay stamp (active bone + toggle).
    overlay_stamp: u64,
    /// Whether edge lines were built (selected outline or
    /// wireframe shading). Unselected Solid objects skip the
    /// edge scan + line buffer, a real cost on evaluated
    /// modifier stacks.
    edges_wanted: bool,
    /// Weight-overlay vertex colors, when the overlay is on
    /// for this object.
    colors: Option<Arc<Vec<[f32; 3]>>>,
}

/// Cached edit-mode selection overlay, rebuilt when the scene
/// revision, selection version, select mode, or edited object
/// changes.
struct CachedOverlay {
    stamp: (u64, u64, SelectMode, ObjectId),
    overlay: EditOverlay,
}

/// An in-progress gizmo drag. The transform is always recomputed
/// from the drag-start snapshot, so wiggling the finger back to
/// the start point restores the exact original transform.
struct GizmoDrag {
    id: ObjectId,
    tool: Tool,
    axis: usize,
    /// Scene before the drag; becomes the history "before".
    start_scene: Scene,
    start_pos: Pos2,
    center: Pos2,
    /// Unit screen direction of the axis (points, y down).
    axis_screen_dir: egui::Vec2,
    /// World units per screen point at the object's depth.
    world_per_pt: f32,
    /// Projected length (points) of the grabbed axis. A
    /// foreshortened axis projects shorter than `GIZMO_LEN_PT`;
    /// Move/Scale divide by this so the handle tracks the
    /// finger instead of lagging behind it.
    axis_screen_len: f32,
    /// +1 when the axis points toward the camera, -1 away; decides
    /// which screen rotation direction is a positive angle.
    rotate_sign: f32,
    /// Move: world offset. Rotate: degrees. Scale: factor.
    value: f32,
    /// Scale component at drag start, so the drag factor can be
    /// clamped to an actual scale range (0.05..=20). 1.0 in
    /// edit mode, where the factor scales vertices directly.
    start_scale: f32,
    /// World direction of the grabbed axis at drag start
    /// (edit-mode Move converts it back to local space).
    axis_world: Vec3,
    /// Edit-mode vertex selection being dragged; empty in
    /// Object mode, where the whole object transforms.
    edit_vertices: Vec<u32>,
    /// Bone being dragged in Rig mode (armature is `id`).
    bone: Option<BoneId>,
    /// Curve point/handle being dragged in curve Edit mode:
    /// (point index, handle side — None = the point itself).
    curve_target: Option<(usize, Option<bool>)>,
}

/// editor-style redo panel shown after a gizmo drag. Adjusting the
/// value recomputes the transform from the pre-drag snapshot and
/// amends the history entry the drag just recorded.
struct RedoPanel {
    id: ObjectId,
    tool: Tool,
    axis: usize,
    value: f32,
    base_scene: Scene,
}

/// A destructive-ish action waiting on the user's confirmation:
/// discarding unsaved work (New/Open) or overwriting a saved
/// project file that is not the one currently open.
enum ConfirmAction {
    NewProject,
    OpenProject(PathBuf),
    SaveOverwrite {
        name: String,
        file_name: String,
    },
    /// Downloaded cloud project waiting on discarding unsaved
    /// work (kept in `Editor::pending_cloud_open`).
    OpenCloudProject {
        name: String,
    },
    DeleteCloudProject {
        id: String,
        name: String,
    },
    RestoreCloudVersion {
        id: String,
        name: String,
        version: u64,
    },
    /// Downloaded gallery copy waiting on discarding unsaved
    /// work (kept in `Editor::pending_gallery_open`).
    OpenGalleryCopy {
        name: String,
    },
    DeleteGalleryItem {
        id: String,
        name: String,
    },
    BlockCreator {
        user_id: String,
        username: String,
    },
    /// Moderator remove is terminal (payload cleared).
    AdminRemoveItem {
        item_id: String,
        name: String,
    },
}

pub struct Editor {
    pub scene: Scene,
    pub camera: OrbitCamera,
    pub tool: Tool,
    pub mode: Mode,
    pub shading: Shading,
    /// Viewport render-resolution tier (menu > Quality). The
    /// egui shell always renders native; see quality.rs.
    pub quality: Quality,
    pub panel: Option<RightPanel>,
    /// Center viewport in egui points; the app converts to pixels
    /// for the wgpu viewport and scissor.
    pub viewport_rect: Rect,
    /// Left tool column visibility (its X button hides it).
    show_tools: bool,
    history: History,
    project_name: String,
    status: String,
    data_dir: Option<PathBuf>,
    show_about: bool,
    show_add: bool,
    save_as_name: String,
    project_files: Vec<PathBuf>,
    gizmo_drag: Option<GizmoDrag>,
    redo_panel: Option<RedoPanel>,
    // -- edit mode (Phase 2) ---------------------------------------
    edit_tool: EditTool,
    select_mode: SelectMode,
    edit_selection: EditSelection,
    /// Bumped on every selection change; part of the overlay
    /// cache stamp.
    selection_version: u64,
    /// Box-select toggle in the edit bottom strip. While on,
    /// a viewport drag draws a rectangle instead of orbiting.
    box_select: bool,
    /// Ghost wireframe of the modifier-evaluated mesh behind
    /// the edit cage (Mods panel toggle, default on).
    preview_modifiers_edit: bool,
    /// In-progress box drag corners in egui points.
    box_drag: Option<(Pos2, Pos2)>,
    op_redo: Option<OpRedo>,
    // -- sculpt mode (Phase 4) -------------------------------------
    sculpt_brush: SculptBrush,
    /// Brush radius in mesh-local units (slider 0.05..=2.0).
    sculpt_radius: f32,
    /// Brush strength 0..=1 (slider).
    sculpt_strength: f32,
    sculpt_symmetry: SculptSymmetry,
    sculpt_drag: Option<SculptDrag>,
    sculpt_cursor: Option<SculptCursor>,
    // -- rigging + shape keys (Phase 5) ----------------------------
    rig_submode: RigSubMode,
    rig_tool: Tool,
    selected_bone: Option<BoneId>,
    /// Weight slider value for Assign (0..=1).
    weight_value: f32,
    weight_overlay: bool,
    /// Shape key open in the Rig panel (index on selected mesh).
    active_shape_key: Option<usize>,
    /// Shape-key edit session: (mesh, key index, basis
    /// vertices). While set, the edited mesh holds basis+delta
    /// and exiting Edit/Sculpt commits delta = edited - basis.
    shape_editing: Option<(ObjectId, usize, Vec<Vec3>)>,
    bone_name_edit: String,
    bone_name_for: Option<BoneId>,
    shape_name_edit: String,
    shape_name_for: Option<usize>,
    // -- animation + camera objects (Phase 4) ----------------------
    /// Timeline panel open (bottom slot). While open in Object
    /// mode the viewport shows the evaluated pose at
    /// `current_frame`; closing it returns to the authored
    /// pose. Pause stays at the frame, like Blender.
    show_timeline: bool,
    playing: bool,
    current_frame: f32,
    /// Transform edits while the timeline is open also key the
    /// edited channel at the current frame (Blender autokey).
    /// On by default so a posed bounce sticks; the toggle in
    /// the timeline turns it off for pose-then-Insert-Key.
    autokey: bool,
    /// View state of the dope sheet and graph.
    timeline: TimelineState,
    /// Easing for the next inserted key, and for keys at the
    /// current frame when the toggle is tapped on them.
    key_interpolation: Interpolation,
    /// Object posed by a transform edit while autokey was
    /// off: Insert Key captures its authored pose instead of
    /// the evaluated one still on screen.
    posed_unkeyed: Option<ObjectId>,
    /// Camera object the viewport looks through, if any.
    /// Orbiting exits look-through (like Blender camera view).
    look_through: Option<ObjectId>,
    /// Camera frustum gizmo lines on/off (Props toggle).
    show_frustum: bool,
    /// Scene revision: bumped by every scene mutation (record,
    /// undo/redo, live gizmo/parameter drags, mode switches).
    /// The evaluated-mesh cache keys on it, so unchanged objects
    /// are never re-evaluated per frame. Selection and camera
    /// moves do not bump it.
    revision: u64,
    eval_cache: HashMap<ObjectId, CachedMesh>,
    overlay_cache: Option<CachedOverlay>,
    /// Fresh version keys for renderer buffer caches.
    next_buffer_key: u64,
    /// Snapshot taken when a Properties transform edit starts;
    /// recorded as one history entry when the edit ends.
    pending_edit: Option<Scene>,
    pending_edit_changed: bool,
    /// History label for the pending edit ("Edit transform",
    /// "Edit modifier").
    pending_label: String,
    /// Object the pending transform edit belongs to, so a
    /// selection change commits it instead of merging edits to
    /// two objects into one history entry.
    pending_edit_for: Option<ObjectId>,
    name_edit: String,
    name_edit_for: Option<ObjectId>,
    parent_picker_open: bool,
    dirty_since: Option<Instant>,
    autosave_job: Option<std::thread::JoinHandle<Result<(), AutosaveError>>>,
    /// Scene differs from the last explicit project Save (or was
    /// restored from autosave). Autosaving does not clear this;
    /// New/Open ask for confirmation while it is set.
    unsaved: bool,
    /// File name of the project last saved/opened this session.
    /// Saving over that same file needs no confirmation;
    /// saving over any other existing file does.
    saved_file: Option<String>,
    confirm: Option<ConfirmAction>,
    /// Export file names used this session. The Downloads
    /// folder cannot be listed from here, so uniquifying
    /// checks this list plus the internal exports folder; a
    /// name used in a previous session on Android can still
    /// collide there (the downloads layer decides whether
    /// that overwrites or renames).
    exported_names: Vec<String>,
    /// Screen rects of floating panels from last frame, so the app
    /// never starts a viewport gesture on top of them.
    floating_rects: Vec<Rect>,
    /// The studio overlay chips (with the clickable view cube)
    /// are showing this frame, so the plain axis viewcube stays
    /// off instead of doubling it.
    studio_overlay: bool,
    /// The surface is wide enough for the left Environment
    /// column this frame.
    scene_column: bool,
    /// The Environment column is open. Closed by default so
    /// the viewport keeps the width; while it is closed the
    /// bottom strip carries Add/Duplicate/Delete instead.
    environment_open: bool,
    /// Folded parents in the left scene tree. Cleared when the
    /// scene is replaced, so ids from the old project cannot
    /// fold unrelated parents in the new one.
    scene_folded: BTreeSet<ObjectId>,
    // -- cloud (Phase 1B) ------------------------------------------
    /// Background network service; results arrive via
    /// `poll_cloud` once per frame. Idle while signed out.
    cloud: CloudService,
    /// Signed-in session, restored from `session.json` on launch
    /// and validated in the background. None = guest local mode,
    /// which is fully functional.
    session: Option<Session>,
    show_account: bool,
    /// Last account-panel message (sign-in errors, offline, …).
    account_status: String,
    /// A sign-in attempt is waiting on the browser/poll loop.
    login_waiting: bool,
    login_generation: u64,
    login_url: Option<String>,
    login_deadline: Option<Instant>,
    cloud_projects: Vec<CloudProject>,
    /// The cloud list has been fetched at least once this
    /// sign-in, so "no projects" is a fact, not a guess.
    cloud_loaded: bool,
    /// A cloud project operation is in flight; cloud buttons
    /// dim until its result lands.
    cloud_busy: bool,
    cloud_status: String,
    /// Cloud project the open scene came from / was saved to.
    /// "Save to cloud" updates it; None creates a new one.
    current_cloud_id: Option<String>,
    /// Server version the open scene is based on.
    current_cloud_version: Option<u64>,
    /// Bumped whenever the scene is replaced (New/Open).
    scene_generation: u64,
    /// (generation, revision, name) of the upload in flight.
    pending_save: Option<(u64, u64, String)>,
    login_user_code: String,
    /// True only when the autosave on disk loaded into the scene.
    autosave_restored: bool,
    pending_cloud_open: Option<DownloadedProject>,
    /// Cloud project whose version list is expanded in the
    /// Projects panel, and the versions fetched for it.
    versions_for: Option<String>,
    cloud_versions: Vec<ProjectVersion>,
    /// The expanded version list actually loaded (vs. failed),
    /// so an empty list is never misreported.
    versions_loaded: bool,
    /// A cloud list fetch was attempted this sign-in. Stops
    /// the panel auto-fetching every frame after a failure;
    /// manual Refresh still retries.
    cloud_fetch_attempted: bool,
    /// Decoded Discord avatar texture and the avatar key it
    /// belongs to. Both cleared the moment the account/avatar
    /// changes, so a previous account's face can never render.
    avatar_texture: Option<egui::TextureHandle>,
    avatar_key: Option<String>,
    /// Avatar key a load was already started for (pending or
    /// finished, success or failure), so `ensure_avatar` spawns
    /// at most one load per avatar instead of one per frame.
    avatar_attempted: Option<String>,
    // -- materials / lights / render (Phase 3A) --------------------
    /// Active material slot index on the selected mesh.
    active_slot: usize,
    /// Material open in the Mat panel editor. Falls back to the
    /// first library material when stale.
    active_material: Option<MaterialId>,
    material_name_edit: String,
    material_name_for: Option<MaterialId>,
    /// Image files found in the texture folders (see
    /// `refresh_texture_files`); tap one to import.
    texture_files: Vec<PathBuf>,
    texture_path_edit: String,
    show_render: bool,
    /// Index into RENDER_RESOLUTIONS.
    render_resolution: usize,
    render_quality: Quality,
    render_request: Option<RenderRequest>,
    // -- gallery (Phase 3B) ----------------------------------------
    /// Public models loaded so far (newest first). Browsing
    /// works signed out; liked/following flags need a session.
    gallery_items: Vec<GalleryItem>,
    gallery_total: u64,
    gallery_loaded: bool,
    gallery_busy: bool,
    /// A like/follow/report/block/delete/download is in flight.
    gallery_action_busy: bool,
    gallery_status: String,
    /// A list fetch was attempted for this account state;
    /// stops the panel refetching every frame after a failure.
    gallery_fetch_attempted: bool,
    /// Item open in the detail view, by id.
    gallery_selected: Option<String>,
    /// Decoded thumbnail textures by item id, capped in
    /// `upload_gallery_thumbnail`.
    gallery_textures: HashMap<String, egui::TextureHandle>,
    gallery_report_open: bool,
    gallery_report_reason: String,
    /// Gallery copy waiting on the unsaved-work confirmation:
    /// (title, .aforge JSON).
    pending_gallery_open: Option<(String, String)>,
    show_publish: bool,
    publish_title: String,
    publish_description: String,
    publish_busy: bool,
    publish_status: String,
    /// App loop: render the 512px thumbnail, then
    /// `finish_publish_thumbnail` uploads.
    publish_thumbnail_request: bool,
    /// Payload captured at Publish tap, so edits during the
    /// thumbnail render/upload cannot change what publishes.
    pending_publish_payload: Option<String>,
    // -- moderation (admin only; section shows only on a 200
    // from the queue probe, 403 hides it) ----------------------
    admin_reports: Vec<AdminReport>,
    admin_visible: bool,
    admin_checked: bool,
    admin_busy: bool,
    admin_status: String,
    // -- curves / text / material nodes (Phase 6) ------------------
    /// Selected curve control point in curve Edit mode.
    curve_point: Option<usize>,
    /// Selected handle of that point: None = point itself,
    /// Some(false) = left, Some(true) = right.
    curve_handle: Option<bool>,
    /// Text object whose body dialog is open, and its buffer.
    text_edit_for: Option<ObjectId>,
    text_edit_body: String,
    /// Full-screen material node editor session, when open.
    node_editor: Option<node_editor::NodeEditorState>,
    /// Phase 7 import/assets/geometry/UV/paint/constraints/IK state.
    phase7: phase7_ui::Phase7State,
}

/// Render dialog resolutions (16:9).
const RENDER_RESOLUTIONS: [(&str, u32, u32); 3] = [
    ("720p", 1280, 720),
    ("1080p", 1920, 1080),
    ("1440p", 2560, 1440),
];

impl Default for Editor {
    fn default() -> Self {
        Self::new(None)
    }
}

impl Editor {
    /// Opens the editor, restoring the autosave when one exists so
    /// closing the app never loses work. `data_dir` is the app's
    /// private storage (Android internal data path, desktop cwd);
    /// projects and exports live in subfolders of it.
    pub fn new(data_dir: Option<PathBuf>) -> Self {
        let mut editor = Self {
            scene: Scene::starter(),
            camera: OrbitCamera::starter(),
            tool: Tool::Select,
            mode: Mode::Object,
            shading: Shading::Solid,
            quality: Quality::platform_default(),
            panel: None,
            viewport_rect: Rect::NOTHING,
            show_tools: true,
            history: History::new(),
            project_name: "Untitled".to_string(),
            status: "Drag to orbit · two fingers pan and pinch · tap to select".to_string(),
            data_dir,
            show_about: false,
            show_add: false,
            save_as_name: "Untitled".to_string(),
            project_files: Vec::new(),
            gizmo_drag: None,
            redo_panel: None,
            edit_tool: EditTool::Select,
            select_mode: SelectMode::Face,
            edit_selection: EditSelection::default(),
            selection_version: 0,
            box_select: false,
            preview_modifiers_edit: true,
            box_drag: None,
            op_redo: None,
            sculpt_brush: SculptBrush::Draw,
            sculpt_radius: 0.55,
            sculpt_strength: 0.35,
            sculpt_symmetry: SculptSymmetry::default(),
            sculpt_drag: None,
            sculpt_cursor: None,
            rig_submode: RigSubMode::Bones,
            rig_tool: Tool::Rotate,
            selected_bone: None,
            weight_value: 1.0,
            weight_overlay: false,
            active_shape_key: None,
            shape_editing: None,
            bone_name_edit: String::new(),
            bone_name_for: None,
            shape_name_edit: String::new(),
            shape_name_for: None,
            show_timeline: false,
            playing: false,
            current_frame: 1.0,
            autokey: true,
            timeline: TimelineState::default(),
            key_interpolation: Interpolation::EaseInOut,
            posed_unkeyed: None,
            look_through: None,
            show_frustum: true,
            revision: 0,
            eval_cache: HashMap::new(),
            overlay_cache: None,
            next_buffer_key: 1,
            pending_edit: None,
            pending_edit_changed: false,
            pending_label: "Edit transform".to_string(),
            pending_edit_for: None,
            name_edit: String::new(),
            name_edit_for: None,
            parent_picker_open: false,
            dirty_since: None,
            autosave_job: None,
            unsaved: false,
            saved_file: None,
            confirm: None,
            exported_names: Vec::new(),
            floating_rects: Vec::new(),
            studio_overlay: false,
            scene_column: false,
            environment_open: false,
            scene_folded: BTreeSet::new(),
            cloud: CloudService::new(),
            session: None,
            show_account: false,
            account_status: String::new(),
            login_waiting: false,
            login_generation: 0,
            login_url: None,
            login_deadline: None,
            cloud_projects: Vec::new(),
            cloud_loaded: false,
            cloud_busy: false,
            cloud_status: String::new(),
            current_cloud_id: None,
            current_cloud_version: None,
            scene_generation: 0,
            pending_save: None,
            login_user_code: String::new(),
            autosave_restored: false,
            pending_cloud_open: None,
            versions_for: None,
            cloud_versions: Vec::new(),
            versions_loaded: false,
            cloud_fetch_attempted: false,
            avatar_texture: None,
            avatar_key: None,
            avatar_attempted: None,
            active_slot: 0,
            active_material: None,
            material_name_edit: String::new(),
            material_name_for: None,
            texture_files: Vec::new(),
            texture_path_edit: String::new(),
            show_render: false,
            render_resolution: 1,
            render_quality: Quality::platform_default(),
            render_request: None,
            gallery_items: Vec::new(),
            gallery_total: 0,
            gallery_loaded: false,
            gallery_busy: false,
            gallery_action_busy: false,
            gallery_status: String::new(),
            gallery_fetch_attempted: false,
            gallery_selected: None,
            gallery_textures: HashMap::new(),
            gallery_report_open: false,
            gallery_report_reason: String::new(),
            pending_gallery_open: None,
            show_publish: false,
            publish_title: String::new(),
            publish_description: String::new(),
            publish_busy: false,
            publish_status: String::new(),
            publish_thumbnail_request: false,
            pending_publish_payload: None,
            admin_reports: Vec::new(),
            admin_visible: false,
            admin_checked: false,
            admin_busy: false,
            admin_status: String::new(),
            curve_point: None,
            curve_handle: None,
            text_edit_for: None,
            text_edit_body: String::new(),
            node_editor: None,
            phase7: phase7_ui::Phase7State::default(),
        };
        if let Some(dir) = editor.projects_dir() {
            let _ = std::fs::create_dir_all(&dir);
            let autosave = dir.join("autosave.aforge");
            if let Ok(text) = std::fs::read_to_string(&autosave) {
                match forge_core::project::load_json(&text) {
                    Ok((name, scene, camera)) => {
                        editor.project_name = name;
                        editor.scene = scene;
                        editor.camera = camera;
                        editor.status = "Restored autosave".to_string();
                        // Restored work is not in any saved
                        // project file yet, so New/Open must ask
                        // before discarding it.
                        editor.unsaved = true;
                        editor.autosave_restored = true;
                        if editor.geometry_count() > forge_render::MAX_RENDERABLE_OBJECTS {
                            editor.status = format!(
                                "Restored autosave — {} objects over the {} render limit, extras will not draw",
                                editor.geometry_count(),
                                forge_render::MAX_RENDERABLE_OBJECTS
                            );
                        }
                    }
                    Err(error) if error.contains("total cap") => {
                        // Over the texture budget is not damage:
                        // restore the scene, drop excess textures,
                        // keep the original file as a backup copy.
                        match forge_core::project::load_json_recovering_textures(&text) {
                            Ok((name, scene, camera, dropped)) => {
                                let stamp =
                                    std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_secs());
                                let backup = format!("autosave.full-textures-{stamp}.bak");
                                let kept = std::fs::copy(&autosave, dir.join(&backup)).is_ok();
                                editor.project_name = name;
                                editor.scene = scene;
                                editor.camera = camera;
                                editor.unsaved = true;
                                editor.autosave_restored = true;
                                editor.status = if kept {
                                    format!(
                                        "Restored autosave without {dropped} textures (over budget), original kept as {backup}"
                                    )
                                } else {
                                    format!(
                                        "Restored autosave without {dropped} textures (over budget)"
                                    )
                                };
                            }
                            Err(_) => {
                                editor.status =
                                    "Autosave textures over budget and could not recover"
                                        .to_string();
                            }
                        }
                    }
                    Err(_) => {
                        // Move it aside so the next autosave cannot
                        // overwrite the only copy of the work.
                        let _ = std::fs::remove_file(dir.join(CLOUD_LINK_FILE));
                        let stamp = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_secs());
                        let backup = format!("autosave.damaged-{stamp}.bak");
                        editor.status = match std::fs::rename(&autosave, dir.join(&backup)) {
                            Ok(()) => format!("Autosave was damaged, kept as {backup}"),
                            Err(error) => format!("Autosave was damaged: {error}"),
                        };
                    }
                }
            }
        }
        if let Some(dir) = editor.exports_dir() {
            let _ = std::fs::create_dir_all(&dir);
        }
        editor.quality = crate::quality::load_quality(editor.data_dir.as_deref());
        editor.load_asset_library();
        editor.save_as_name = editor.project_name.clone();
        // Restore a previous sign-in, if any, and validate it in
        // the background. Guest mode (no session file) starts
        // exactly as before; a dead token signs out with a
        // status, an offline check keeps the session and says so.
        if let Some(path) = editor.session_file() {
            // Missing vs corrupt vs expired each say why, so a
            // wiped install (signing-key change) never looks
            // like a silent logout bug.
            let load = crate::cloud::load_session_detailed(&path);
            if let Some(message) = load.status_message() {
                editor.account_status = message;
            }
            match load {
                crate::cloud::SessionLoad::Loaded(session) => {
                    editor.account_status =
                        format!("Signed in as {} — checking session…", session.user.username);
                    editor.cloud.validate_session(session.token.clone());
                    editor.session = Some(session);
                    editor.restore_cloud_link();
                }
                crate::cloud::SessionLoad::Corrupt | crate::cloud::SessionLoad::Expired { .. } => {
                    crate::cloud::clear_session(&path);
                }
                _ => {}
            }
        }
        editor
    }

    // -- history ---------------------------------------------------

    /// Records one undo step. Every scene mutation goes through
    /// here (or `mutate`) so undo, autosave, and the redo panel
    /// stay consistent.
    fn record(&mut self, label: &str, before: Scene) {
        // Topology edits resize shape deltas / weights to the
        // new base count (new vertices undeformed).
        let rig_meshes: Vec<ObjectId> = self
            .scene
            .objects()
            .iter()
            .filter(|o| {
                o.has_geometry()
                    && (!o.shape_keys.is_empty()
                        || !o.vertex_groups.is_empty()
                        || o.vertex_colors.is_some()
                        || o.uv_map.is_some()
                        || !o.uv_seams.is_empty())
            })
            // Same mesh as before the edit (a move, say): there
            // is nothing to resize, and checking copies the mesh.
            .filter(|o| !before.get(o.id).is_some_and(|old| same_topology(old, o)))
            .map(|o| o.id)
            .collect();
        for id in rig_meshes {
            self.scene.sync_rig_vertex_counts(id);
        }
        let after = self.scene.clone();
        self.history.record(label, before, after);
        self.redo_panel = None;
        self.op_redo = None;
        self.revision += 1;
        self.unsaved = true;
        self.mark_dirty();
    }

    /// Commits any in-progress Properties edit (typed rename,
    /// transform DragValues) as its own history entry. Called
    /// before anything that would replace the scene, record
    /// another entry, or close Properties, so a half-finished
    /// edit is never silently dropped or merged into the next
    /// action's undo step. The one exception is the redo panel,
    /// which folds the pending edit into its amended entry
    /// instead (see `apply_redo_value`).
    fn commit_pending_edits(&mut self) {
        if let Some(id) = self.name_edit_for {
            commit_name(self, id);
            self.name_edit = self
                .scene
                .get(id)
                .map(|o| o.name.clone())
                .unwrap_or_default();
        }
        if let Some(before) = self.pending_edit.take() {
            if self.pending_edit_changed {
                let label = self.pending_label.clone();
                self.record(&label, before);
            }
        }
        self.pending_edit_changed = false;
        self.pending_edit_for = None;
    }

    /// True when New/Open would discard work: unsaved changes
    /// or a Properties edit still in progress.
    fn has_unsaved_work(&self) -> bool {
        if self.unsaved || self.pending_edit_changed {
            return true;
        }
        // A typed-but-uncommitted rename counts too.
        match self.name_edit_for {
            Some(id) => self
                .scene
                .get(id)
                .is_some_and(|o| o.name != self.name_edit.trim()),
            None => false,
        }
    }

    fn timeline_open(&self) -> bool {
        self.show_timeline && matches!(self.mode, Mode::Object | Mode::Rig)
    }

    fn toggle_render(&mut self) {
        self.show_render = !self.show_render;
        self.show_add = false;
        self.render_quality = self.quality;
    }

    fn toggle_timeline(&mut self) {
        self.show_timeline = !self.show_timeline;
        if !self.show_timeline {
            self.playing = false;
            self.status = "Authored pose".to_string();
            return;
        }
        if self.scene.animation.tracks.is_empty() {
            self.autokey = true;
        }
        self.show_add = false;
        self.show_render = false;
        if !matches!(self.mode, Mode::Object | Mode::Rig) {
            self.set_mode(Mode::Object);
        }
        self.status = format!(
            "Timeline — frame {} of {}–{} at {} fps",
            self.key_frame(),
            self.scene.animation.frame_start,
            self.scene.animation.frame_end,
            self.scene.animation.fps
        );
    }

    /// Switches the right panel, committing Properties edits
    /// when leaving Props so closing the panel never loses a
    /// rename or transform edit in progress.
    fn set_panel(&mut self, panel: Option<RightPanel>) {
        // Leaving Props or Mods commits a parameter edit in
        // progress instead of dropping or merging it.
        let leaving_editor_panel = matches!(
            self.panel,
            Some(
                RightPanel::Props
                    | RightPanel::Mods
                    | RightPanel::Mat
                    | RightPanel::Rig
                    | RightPanel::UV
                    | RightPanel::Assets
            )
        ) && panel != self.panel;
        if leaving_editor_panel {
            self.commit_pending_edits();
        }
        if matches!(
            panel,
            Some(
                RightPanel::Props
                    | RightPanel::Mods
                    | RightPanel::Mat
                    | RightPanel::Rig
                    | RightPanel::UV
                    | RightPanel::Assets
            )
        ) {
            self.op_redo = None;
        }
        self.panel = panel;
    }

    fn mesh_count(&self) -> usize {
        self.scene.objects().iter().filter(|o| o.is_mesh()).count()
    }

    /// Renderable geometry objects (mesh + curve + text);
    /// the render cap counts all of them.
    fn geometry_count(&self) -> usize {
        self.scene
            .objects()
            .iter()
            .filter(|o| o.has_geometry())
            .count()
    }

    /// App loop: surface a renderer problem (node graph
    /// compile fallback) on the status line.
    pub fn set_status(&mut self, status: String) {
        self.status = status;
    }

    fn mutate(&mut self, label: &str, change: impl FnOnce(&mut Scene)) {
        let before = self.scene.clone();
        change(&mut self.scene);
        self.record(label, before);
    }

    fn undo(&mut self) {
        self.close_geometry_editor();
        self.paint_cancel();
        // A stroke still under the finger is abandoned first,
        // so undo steps over the last finished entry, never a
        // half-applied stroke.
        self.sculpt_cancel();
        // An in-progress Props edit becomes an entry first, so
        // this undo steps back over exactly that edit.
        self.commit_pending_edits();
        if let Some(label) = self.history.undo(&mut self.scene) {
            self.status = format!("Undo {label}");
            self.after_history_jump();
        }
    }

    fn redo(&mut self) {
        self.close_geometry_editor();
        self.paint_cancel();
        self.sculpt_cancel();
        self.commit_pending_edits();
        if let Some(label) = self.history.redo(&mut self.scene) {
            self.status = format!("Redo {label}");
            self.after_history_jump();
        }
    }

    /// Shared undo/redo landing: caches invalidate through the
    /// revision, redo panels close, and an edit-mode selection
    /// is clamped to the mesh that actually came back (or edit
    /// mode exits when the edited object is gone).
    fn after_history_jump(&mut self) {
        self.redo_panel = None;
        self.op_redo = None;
        self.revision += 1;
        self.unsaved = true;
        self.mark_dirty();
        if self.mode == Mode::Edit && self.selected_curve().is_none() {
            match self.selected_mesh().and_then(|id| self.scene.get(id)) {
                Some(object) if object.edited_mesh.is_some() => {
                    let mesh = object.edited_mesh.clone().expect("checked above");
                    self.edit_selection
                        .vertices
                        .retain(|v| (*v as usize) < mesh.vertices.len());
                    self.edit_selection
                        .faces
                        .retain(|f| (*f as usize) < mesh.faces.len());
                    let live_edges: BTreeSet<(u32, u32)> = mesh.edges().into_iter().collect();
                    self.edit_selection.edges.retain(|e| live_edges.contains(e));
                    self.selection_version += 1;
                }
                _ => {
                    self.mode = Mode::Object;
                    self.edit_selection.clear();
                    self.selection_version += 1;
                    self.box_select = false;
                    self.box_drag = None;
                }
            }
        }
        // Undoing past a shape-key session restores the basis
        // mesh; the session must not then commit delta = 0.
        if let Some((mesh, _, basis)) = &self.shape_editing {
            let restored = self
                .scene
                .get(*mesh)
                .and_then(|o| o.edited_mesh.as_ref())
                .is_some_and(|edited| edited.vertices == *basis);
            if restored {
                self.shape_editing = None;
            }
        }
        if self.mode == Mode::Edit && self.selected_curve().is_some() {
            // Clamp the point selection to the curve that came
            // back; undoing past its creation exits below via
            // the mesh branch only when no curve is selected.
            let count = self
                .selected_curve()
                .and_then(|id| self.scene.get(id))
                .and_then(|o| o.curve.as_ref())
                .map(|curve| curve.points.len())
                .unwrap_or(0);
            if count == 0 {
                self.mode = Mode::Object;
                self.curve_point = None;
                self.curve_handle = None;
            } else if self.curve_point.is_some_and(|point| point >= count) {
                self.curve_point = Some(count - 1);
                self.curve_handle = None;
            }
        }
        if self.mode == Mode::Rig && self.selected_armature().is_none() {
            self.mode = Mode::Object;
            self.selected_bone = None;
        }
        if self.mode == Mode::Paint {
            self.phase7.paint_cursor = None;
            let live = self.selected_mesh().is_some();
            if !live {
                self.mode = Mode::Object;
            }
        }
        if self.mode == Mode::Sculpt {
            // Stay in sculpt while the sculpted object is
            // still selected with its mesh; undoing past its
            // creation (or to a pristine primitive with no
            // edited mesh) leaves to Object mode instead of
            // sculpting a ghost.
            self.sculpt_cursor = None;
            let live = self
                .selected_mesh()
                .and_then(|id| self.scene.get(id))
                .is_some_and(|object| object.edited_mesh.is_some());
            if !live {
                self.mode = Mode::Object;
            }
        }
    }

    // -- files -----------------------------------------------------

    fn projects_dir(&self) -> Option<PathBuf> {
        self.data_dir.as_ref().map(|d| d.join("projects"))
    }

    fn exports_dir(&self) -> Option<PathBuf> {
        self.data_dir.as_ref().map(|d| d.join("exports"))
    }

    fn mark_dirty(&mut self) {
        self.dirty_since = Some(Instant::now());
    }

    /// Called every frame by the app; writes the autosave once the
    /// scene has been quiet for the debounce interval. Skipped
    /// mid-gizmo-drag: the drag is not a recorded edit yet, and
    /// autosaving its half-way transform would resurrect it
    /// after a cancel. The dirty flag stays set, so the write
    /// happens on the first frame after release/cancel.
    pub fn tick_autosave(&mut self) {
        if self.gizmo_drag.is_some()
            || self.sculpt_drag.is_some()
            || self.paint_active()
            || self.shape_editing.is_some()
        {
            // Shape-key session: the edited mesh holds
            // basis+delta; autosaving it would double-apply.
            return;
        }
        if let Some(job) = &self.autosave_job {
            // One writer at a time; newer edits stay dirty.
            if !job.is_finished() {
                return;
            }
            self.finish_autosave_job(true);
        }
        if let Some(since) = self.dirty_since {
            if since.elapsed() >= AUTOSAVE_DEBOUNCE {
                if scene_face_count(&self.scene) > BACKGROUND_AUTOSAVE_FACES {
                    self.start_autosave_job();
                } else {
                    self.write_autosave(true);
                }
            }
        }
    }

    /// Writes a pending autosave immediately (app suspending, new
    /// or opened project replacing the scene). A gizmo drag in
    /// progress is cancelled first and pending Properties edits
    /// committed, so what lands on disk is always a recorded
    /// state, never a half-dragged one.
    pub fn flush_autosave(&mut self) {
        self.gizmo_cancel();
        // A stroke interrupted by suspend/close commits, so
        // the autosave holds the sculpted mesh, not the
        // pre-stroke one.
        self.sculpt_release();
        self.paint_release();
        self.close_geometry_editor();
        self.box_cancel();
        self.commit_pending_edits();
        self.commit_shape_edit();
        // Suspend and project switches need the file on disk
        // before they continue.
        self.finish_autosave_job(false);
        if self.dirty_since.is_some() {
            self.write_autosave(false);
        }
    }

    fn write_autosave(&mut self, announce: bool) {
        let Some(dir) = self.projects_dir() else {
            // No storage: keep the dirty flag (the work is not
            // saved) but there is nothing to retry against.
            return;
        };
        let link = match (&self.current_cloud_id, &self.session) {
            (Some(id), Some(session)) => Some(serde_json::json!({
                "user": session.user.id,
                "id": id,
                "version": self.current_cloud_version,
            })),
            _ => None,
        };
        let result =
            write_autosave_files(&dir, &self.project_name, &self.scene, &self.camera, link);
        // Cleared here; a failure below marks the work dirty again.
        self.dirty_since = None;
        self.apply_autosave_result(result, announce);
    }

    /// Large scenes take long enough to serialize that doing it
    /// on the UI thread would freeze the app after every edit.
    fn start_autosave_job(&mut self) {
        let Some(dir) = self.projects_dir() else {
            return;
        };
        let link = match (&self.current_cloud_id, &self.session) {
            (Some(id), Some(session)) => Some(serde_json::json!({
                "user": session.user.id,
                "id": id,
                "version": self.current_cloud_version,
            })),
            _ => None,
        };
        // Cheap: mesh and UV data are shared, not copied.
        let (name, scene, camera) = (self.project_name.clone(), self.scene.clone(), self.camera);
        let job = std::thread::Builder::new()
            .name("ainforge-autosave".into())
            .spawn(move || write_autosave_files(&dir, &name, &scene, &camera, link));
        match job {
            Ok(job) => {
                self.autosave_job = Some(job);
                self.dirty_since = None;
            }
            Err(_) => self.write_autosave(true),
        }
    }

    /// Waits for a background autosave, if one is running.
    fn finish_autosave_job(&mut self, announce: bool) {
        if let Some(job) = self.autosave_job.take() {
            let result = job
                .join()
                .unwrap_or_else(|_| Err(AutosaveError::Write("the save thread stopped".into())));
            self.apply_autosave_result(result, announce);
        }
    }

    fn apply_autosave_result(&mut self, result: Result<(), AutosaveError>, announce: bool) {
        // Edits made while a background job ran are not in the
        // file it wrote: they stay dirty on their own timestamp,
        // and its result must not claim they are saved or push
        // their retry out.
        let newer_edits = self.dirty_since.is_some();
        match result {
            Ok(()) => {
                if announce && !newer_edits {
                    self.status = "Autosaved".to_string();
                }
            }
            Err(AutosaveError::Scene(error) | AutosaveError::Write(error)) => {
                self.status = format!("Autosave failed: {error}");
                if !newer_edits {
                    // Retrying at once would re-serialize a heavy
                    // scene in a loop; wait, unless a new edit or
                    // a suspend flush asks sooner.
                    self.dirty_since = Some(Instant::now() + AUTOSAVE_RETRY);
                }
            }
        }
    }

    /// Reattaches the restored autosave to its cloud project, for
    /// the same account only.
    fn restore_cloud_link(&mut self) {
        // Only the restored autosave scene may inherit the link; a
        // fresh scene must never overwrite the linked cloud project.
        if !self.autosave_restored || self.current_cloud_id.is_some() {
            return;
        }
        let (Some(dir), Some(session)) = (self.projects_dir(), &self.session) else {
            return;
        };
        let Some(link) = std::fs::read_to_string(dir.join(CLOUD_LINK_FILE))
            .ok()
            .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        else {
            return;
        };
        if link["user"] == serde_json::json!(session.user.id) {
            self.current_cloud_id = link["id"].as_str().map(str::to_string);
            self.current_cloud_version = link["version"].as_u64();
        }
    }

    /// Save entry point (menu Save, Files Save Project). Saving
    /// over an existing file that is not the project currently
    /// open asks first; overwriting your own open project is
    /// the normal Save and goes straight through.
    fn request_save(&mut self, name: String) {
        self.paint_release();
        self.close_geometry_editor();
        self.commit_pending_edits();
        self.commit_shape_edit();
        let file_name = format!("{}.aforge", file_stem(&name));
        let overwrites_other = self.saved_file.as_deref() != Some(file_name.as_str())
            && self
                .projects_dir()
                .is_some_and(|dir| dir.join(&file_name).exists());
        if overwrites_other {
            self.confirm = Some(ConfirmAction::SaveOverwrite { name, file_name });
        } else {
            self.save_project(name);
        }
    }

    fn save_project(&mut self, name: String) {
        let Some(dir) = self.projects_dir() else {
            self.status = "No storage folder available".to_string();
            return;
        };
        let file_name = format!("{}.aforge", file_stem(&name));
        let text = match forge_core::project::save_json(&name, &self.scene, &self.camera) {
            Ok(text) => text,
            Err(error) => {
                self.status = format!("Save failed: {error}");
                return;
            }
        };
        self.project_name = name;
        let result = std::fs::create_dir_all(&dir)
            .and_then(|()| write_atomic(&dir.join(&file_name), text.as_bytes()));
        match result {
            Ok(()) => {
                self.saved_file = Some(file_name.clone());
                self.unsaved = false;
                self.status = format!("Saved {file_name} in projects/");
                self.refresh_files();
                // Keep the autosave's project name in sync too.
                self.mark_dirty();
                self.flush_autosave();
            }
            Err(error) => self.status = format!("Save failed: {error}"),
        }
    }

    fn export(&mut self, kind: ExportKind) {
        self.paint_release();
        self.close_geometry_editor();
        self.commit_pending_edits();
        self.commit_shape_edit();
        let stem = file_stem(&self.project_name);
        // RBXMX cannot hold mesh geometry: Roblox export falls
        // back to a GLB for Studio's 3D Importer.
        let roblox_glb = matches!(kind, ExportKind::Rbxmx)
            && !forge_core::export::rbxmx_keeps_shape(&self.scene);
        let stem = if roblox_glb {
            format!("{stem}-roblox")
        } else {
            stem
        };
        let (ext, mime, bytes) = match kind {
            ExportKind::Obj => (
                "obj",
                "text/plain",
                forge_core::export::export_obj_at(&self.scene, Some(self.current_frame))
                    .into_bytes(),
            ),
            ExportKind::Glb => (
                "glb",
                "model/gltf-binary",
                forge_core::export::export_glb(&self.scene),
            ),
            ExportKind::Rbxmx if roblox_glb => (
                "glb",
                "model/gltf-binary",
                forge_core::export::export_roblox_glb_at(&self.scene, Some(self.current_frame)),
            ),
            ExportKind::Rbxmx => (
                "rbxmx",
                "application/octet-stream",
                forge_core::export::export_rbxmx_at(
                    &self.scene,
                    &self.project_name,
                    Some(self.current_frame),
                )
                .into_bytes(),
            ),
        };
        let file_name = self.unique_export_name(&stem, ext);
        // The downloads layer owns the destination (Android
        // Downloads, desktop ./exports) and reports where the
        // file landed; that location is what the user sees.
        match crate::downloads::save_export(&file_name, &bytes, mime) {
            Ok(location) => {
                self.exported_names.push(file_name);
                self.status = if roblox_glb {
                    format!("Exported to {location}. In Roblox Studio use Import 3D")
                } else {
                    format!("Exported to {location}")
                };
            }
            Err(error) => self.status = format!("Export failed: {error}"),
        }
    }

    /// `stem.ext`, or `stem-2.ext`, `stem-3.ext`, ... until the
    /// name is free in this session's exports and in the
    /// internal exports folder. Limitation: the Android
    /// Downloads folder cannot be listed from here, so a name
    /// exported in a previous session can still collide there.
    fn unique_export_name(&self, stem: &str, ext: &str) -> String {
        let taken = |name: &str| {
            self.exported_names.iter().any(|n| n == name)
                || self
                    .exports_dir()
                    .is_some_and(|dir| dir.join(name).exists())
        };
        let first = format!("{stem}.{ext}");
        if !taken(&first) {
            return first;
        }
        let mut n = 2;
        loop {
            let candidate = format!("{stem}-{n}.{ext}");
            if !taken(&candidate) {
                return candidate;
            }
            n += 1;
        }
    }

    /// New/Open entry points: with unsaved work they ask first
    /// instead of discarding it silently.
    fn request_new_project(&mut self) {
        if self.has_unsaved_work() {
            self.confirm = Some(ConfirmAction::NewProject);
        } else {
            self.new_project();
        }
    }

    fn request_open_project(&mut self, path: PathBuf) {
        if self.has_unsaved_work() {
            self.confirm = Some(ConfirmAction::OpenProject(path));
        } else {
            self.open_project(&path);
        }
    }

    fn new_project(&mut self) {
        self.paint_cancel();
        self.reset_phase7_transient();
        self.scene = Scene::starter();
        self.camera = OrbitCamera::starter();
        self.project_name = "Untitled".to_string();
        self.save_as_name = self.project_name.clone();
        self.history.clear();
        self.redo_panel = None;
        self.reset_edit_state();
        self.pending_edit = None;
        self.pending_edit_changed = false;
        self.pending_edit_for = None;
        self.name_edit_for = None;
        self.saved_file = None;
        self.current_cloud_id = None;
        self.current_cloud_version = None;
        self.scene_generation += 1;
        self.autosave_restored = false;
        self.unsaved = false;
        self.status = "New project".to_string();
        self.mark_dirty();
        self.flush_autosave();
    }

    fn open_project(&mut self, path: &PathBuf) {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(error) => {
                self.status = format!("Open failed: {error}");
                return;
            }
        };
        match forge_core::project::load_json(&text) {
            Ok((name, scene, camera)) => {
                let saved_file = path.file_name().map(|n| n.to_string_lossy().into_owned());
                self.apply_loaded_project(name, scene, camera, saved_file, None);
            }
            Err(error) => self.status = format!("Open failed: {error}"),
        }
    }

    /// Replaces the editor scene with an already-validated
    /// project (local file or cloud download — both arrive here
    /// through `forge_core::project::load_json`). Exactly one of
    /// `saved_file` / `cloud_id` names where it came from.
    fn apply_loaded_project(
        &mut self,
        name: String,
        scene: Scene,
        camera: OrbitCamera,
        saved_file: Option<String>,
        cloud_id: Option<String>,
    ) {
        self.paint_cancel();
        self.reset_phase7_transient();
        self.project_name = name;
        self.save_as_name = self.project_name.clone();
        self.scene = scene;
        self.camera = camera;
        self.history.clear();
        self.redo_panel = None;
        self.reset_edit_state();
        self.pending_edit = None;
        self.pending_edit_changed = false;
        self.pending_edit_for = None;
        self.name_edit_for = None;
        self.saved_file = saved_file;
        self.current_cloud_id = cloud_id;
        self.current_cloud_version = None;
        self.scene_generation += 1;
        self.autosave_restored = false;
        self.unsaved = false;
        self.status = format!("Opened {}", self.project_name);
        if self.mesh_count() > forge_render::MAX_RENDERABLE_OBJECTS {
            self.status = format!(
                "Opened {} — {} objects over the {} render limit, extras will not draw",
                self.project_name,
                self.mesh_count(),
                forge_render::MAX_RENDERABLE_OBJECTS
            );
        }
        self.mark_dirty();
        self.flush_autosave();
    }

    fn refresh_files(&mut self) {
        self.project_files.clear();
        if let Some(dir) = self.projects_dir() {
            if let Ok(entries) = std::fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    let is_project = path.extension().is_some_and(|e| e == "aforge");
                    let is_autosave = path.file_name().is_some_and(|n| n == "autosave.aforge");
                    if is_project && !is_autosave {
                        self.project_files.push(path);
                    }
                }
            }
        }
        self.project_files.sort();
    }

    // -- cloud ------------------------------------------------------

    fn session_file(&self) -> Option<PathBuf> {
        self.data_dir
            .as_ref()
            .map(|dir| crate::cloud::session_path(dir))
    }

    fn persist_session(&mut self) {
        let (Some(path), Some(session)) = (self.session_file(), self.session.clone()) else {
            if self.session.is_some() {
                self.account_status =
                    "Signed in for this run only — no app storage to remember it.".to_string();
            }
            return;
        };
        if let Err(error) = crate::cloud::save_session(&path, &session) {
            // Signed in for this run, but say plainly that it
            // will not survive a restart.
            self.account_status = format!("{error} Sign-in will not be remembered.");
        }
    }

    /// Drops the local session and everything tied to it. Local
    /// projects, autosave, and the open scene are untouched —
    /// guest mode is the same editor.
    fn sign_out_locally(&mut self, message: String) {
        self.session = None;
        self.clear_avatar();
        // Any cloud result still in flight belongs to the old
        // account; drop it when it lands.
        self.cloud.invalidate_pending();
        self.cloud_fetch_attempted = false;
        if let Some(path) = self.session_file() {
            crate::cloud::clear_session(&path);
        }
        self.cloud_projects.clear();
        self.cloud_loaded = false;
        self.cloud_busy = false;
        self.current_cloud_id = None;
        self.pending_cloud_open = None;
        self.versions_for = None;
        self.cloud_versions.clear();
        self.reset_gallery_account_state();
        self.account_status = message;
    }

    /// Account changed (sign-in/out): gallery results spawned
    /// under the old epoch are dropped by the service, so
    /// clear the busy flags they would have cleared, forget
    /// admin state, and let the panel refetch with the new
    /// account's liked/following/block state. Loaded public
    /// items stay on screen until the refresh lands.
    fn reset_gallery_account_state(&mut self) {
        self.gallery_busy = false;
        self.gallery_action_busy = false;
        self.gallery_fetch_attempted = false;
        self.publish_busy = false;
        self.publish_thumbnail_request = false;
        self.pending_publish_payload = None;
        self.admin_reports.clear();
        self.admin_visible = false;
        self.admin_checked = false;
        self.admin_busy = false;
        self.admin_status.clear();
    }

    /// A 401 from any cloud call means the stored token is dead:
    /// sign out locally and say so, instead of failing forever.
    fn handle_cloud_error(&mut self, error: &CloudError) {
        if error.is_unauthorized() {
            let message = error.to_string();
            self.sign_out_locally(message.clone());
            self.status = message;
            self.cloud_status = String::new();
        } else {
            self.cloud_status = error.to_string();
            self.status = error.to_string();
        }
    }

    fn start_sign_in(&mut self) {
        if self.login_waiting || self.session.is_some() {
            return;
        }
        self.login_generation = self.cloud.start_login();
        self.login_waiting = true;
        self.login_url = None;
        self.login_deadline = None;
        self.account_status = "Contacting the AinForge server…".to_string();
    }

    fn cancel_sign_in(&mut self) {
        self.cloud.cancel_login();
        self.login_waiting = false;
        self.login_url = None;
        self.login_deadline = None;
        self.account_status = "Sign-in cancelled.".to_string();
    }

    fn sign_out(&mut self) {
        if let Some(session) = self.session.take() {
            // Best effort server-side; local sign-out happens now
            // regardless of connection.
            self.cloud.logout(session.token);
        }
        self.sign_out_locally("Signed out on this device.".to_string());
        self.status = "Signed out — local projects still work".to_string();
    }

    fn refresh_cloud_projects(&mut self) {
        let Some(session) = &self.session else {
            return;
        };
        if self.cloud_busy {
            return;
        }
        self.cloud_busy = true;
        self.cloud_fetch_attempted = true;
        self.cloud_status = "Loading cloud projects…".to_string();
        self.cloud.refresh_projects(session.token.clone());
    }

    fn request_open_cloud_project(&mut self, id: String) {
        let Some(session) = &self.session else {
            return;
        };
        if self.cloud_busy {
            return;
        }
        self.cloud_busy = true;
        self.cloud_status = "Downloading from cloud…".to_string();
        self.cloud.open_project(session.token.clone(), id);
    }

    /// Downloaded project arrived: validate through the same
    /// loader as local files, and confirm first if opening it
    /// would discard unsaved work (checked now, not at click
    /// time, so edits made during the download are protected).
    fn receive_cloud_project(&mut self, downloaded: DownloadedProject) {
        if self.has_unsaved_work() {
            self.confirm = Some(ConfirmAction::OpenCloudProject {
                name: downloaded.name.clone(),
            });
            self.pending_cloud_open = Some(downloaded);
        } else {
            self.open_cloud_project(downloaded);
        }
    }

    fn open_cloud_project(&mut self, downloaded: DownloadedProject) {
        match forge_core::project::load_json(&downloaded.data) {
            Ok((name, scene, camera)) => {
                // The cloud name is what the user tapped; the
                // file's inner name should match, but trust the
                // listing when they disagree.
                let name = if downloaded.name.trim().is_empty() {
                    name
                } else {
                    downloaded.name.clone()
                };
                self.apply_loaded_project(name, scene, camera, None, Some(downloaded.id));
                self.current_cloud_version = downloaded.version;
                self.mark_dirty();
                self.flush_autosave();
                self.cloud_status = format!("Opened {} from cloud", self.project_name);
            }
            Err(error) => {
                self.cloud_status = format!("Cloud project is damaged: {error}");
                self.status = self.cloud_status.clone();
            }
        }
    }

    fn save_to_cloud(&mut self) {
        let Some(token) = self.session.as_ref().map(|session| session.token.clone()) else {
            return;
        };
        if self.cloud_busy {
            return;
        }
        self.commit_pending_edits();
        let name = {
            let typed = self.save_as_name.trim();
            if typed.is_empty() {
                self.project_name.clone()
            } else {
                typed.to_string()
            }
        };
        if name.chars().count() > 80 {
            self.cloud_status =
                "Project name is over 80 characters — shorten it to save to cloud.".to_string();
            self.status = self.cloud_status.clone();
            return;
        }
        let data = match forge_core::project::save_json(&name, &self.scene, &self.camera) {
            Ok(data) => data,
            Err(error) => {
                self.cloud_status = format!("Save to cloud failed: {error}");
                return;
            }
        };
        if data.len() > MAX_CLOUD_PROJECT_BYTES {
            // Textures embed as base64, so they are usually why
            // a project crosses the limit; say so plainly.
            let texture_note = if self
                .scene
                .materials()
                .iter()
                .any(|material| material.texture.is_some())
            {
                " Embedded textures count toward the limit."
            } else {
                ""
            };
            self.cloud_status = format!(
                "Project is {:.1} MiB — over the {} MiB cloud limit. It is still saved locally.{texture_note}",
                data.len() as f32 / (1024.0 * 1024.0),
                MAX_CLOUD_PROJECT_BYTES / (1024 * 1024)
            );
            self.status = self.cloud_status.clone();
            return;
        }
        self.cloud_busy = true;
        self.cloud_status = if self.current_cloud_id.is_some() {
            "Updating cloud project…".to_string()
        } else {
            "Saving to cloud…".to_string()
        };
        self.pending_save = Some((
            self.scene_generation,
            self.revision,
            self.project_name.clone(),
        ));
        self.cloud.save_project(
            token,
            self.current_cloud_id.clone(),
            self.current_cloud_version,
            name,
            data,
        );
    }

    fn request_delete_cloud_project(&mut self, id: String, name: String) {
        self.confirm = Some(ConfirmAction::DeleteCloudProject { id, name });
    }

    fn delete_cloud_project(&mut self, id: String) {
        let Some(session) = &self.session else {
            return;
        };
        if self.cloud_busy {
            return;
        }
        self.cloud_busy = true;
        self.cloud_status = "Deleting cloud project…".to_string();
        self.cloud.delete_project(session.token.clone(), id);
    }

    /// Expands/collapses a project's version list, fetching it
    /// on expand. The server keeps the last 5 versions.
    fn toggle_cloud_versions(&mut self, id: String) {
        if self.versions_for.as_deref() == Some(id.as_str()) {
            self.versions_for = None;
            self.cloud_versions.clear();
            return;
        }
        let Some(session) = &self.session else {
            return;
        };
        if self.cloud_busy {
            return;
        }
        self.versions_for = Some(id.clone());
        self.cloud_versions.clear();
        self.versions_loaded = false;
        self.cloud_busy = true;
        self.cloud_status = "Loading versions…".to_string();
        self.cloud.list_versions(session.token.clone(), id);
    }

    fn restore_cloud_version(&mut self, id: String, version: u64) {
        let Some(session) = &self.session else {
            return;
        };
        if self.cloud_busy {
            return;
        }
        self.cloud_busy = true;
        self.cloud_status = format!("Restoring version {version}…");
        self.cloud
            .restore_version(session.token.clone(), id, version);
    }

    /// Drops the avatar texture and load state. The cached
    /// file stays on disk (keyed by user id + hash, so it can
    /// only ever be shown for that same avatar again).
    fn clear_avatar(&mut self) {
        self.avatar_texture = None;
        self.avatar_key = None;
        self.avatar_attempted = None;
    }

    /// Starts loading the signed-in user's Discord avatar when
    /// it is not already loaded/loading. Called every frame
    /// after `poll_cloud`, which makes every entry path work
    /// the same: relaunch with a restored session (cache hit,
    /// no download), fresh sign-in, and a changed avatar hash
    /// arriving via `/api/me`. A changed key clears the old
    /// texture first — the initial circle shows while the new
    /// image loads, never the previous account's face.
    fn ensure_avatar(&mut self) {
        let Some(desired) = self
            .session
            .as_ref()
            .and_then(|session| avatar_key(&session.user))
        else {
            self.clear_avatar();
            return;
        };
        if self.avatar_attempted.as_deref() == Some(desired.as_str()) {
            return;
        }
        self.avatar_texture = None;
        self.avatar_key = None;
        self.avatar_attempted = Some(desired);
        if let Some(session) = &self.session {
            self.cloud
                .fetch_avatar(session.user.clone(), self.data_dir.clone());
        }
    }

    // -- gallery (Phase 3B) --------------------------------------
    // Browse/download work signed out. Publish, like, follow,
    // report, block, and delete need a session; the buttons say
    // so and open the account panel instead of failing quietly.
    // There are no direct messages anywhere in this panel.

    fn gallery_token(&self) -> Option<String> {
        self.session.as_ref().map(|session| session.token.clone())
    }

    /// True when signed in; otherwise explains and opens the
    /// account panel.
    fn require_sign_in(&mut self, action: &str) -> bool {
        if self.session.is_some() {
            return true;
        }
        self.gallery_status =
            format!("Sign in with Discord to {action}. Browsing works signed out.");
        self.status = self.gallery_status.clone();
        self.show_account = true;
        false
    }

    fn refresh_gallery(&mut self, append: bool) {
        if self.gallery_busy {
            return;
        }
        self.gallery_busy = true;
        self.gallery_fetch_attempted = true;
        self.gallery_status = if append {
            "Loading more models…".to_string()
        } else {
            "Loading gallery…".to_string()
        };
        let offset = if append { self.gallery_items.len() } else { 0 };
        self.cloud
            .gallery_list(self.gallery_token(), offset, append);
    }

    fn open_gallery_detail(&mut self, id: String) {
        self.gallery_selected = Some(id.clone());
        self.gallery_report_open = false;
        self.gallery_report_reason.clear();
        // Fresh like/follow state for the detail view; the list
        // copy stays on screen until it lands.
        self.cloud.gallery_detail(self.gallery_token(), id);
    }

    fn selected_gallery_item(&self) -> Option<&GalleryItem> {
        let id = self.gallery_selected.as_ref()?;
        self.gallery_items.iter().find(|item| &item.id == id)
    }

    fn upload_gallery_thumbnail(&mut self, ctx: &egui::Context, item: &GalleryItem) {
        let Some(image) = &item.thumbnail else {
            return;
        };
        // Cap cached textures: past 80, keep only textures for
        // items still in the list.
        if self.gallery_textures.len() >= 80 && !self.gallery_textures.contains_key(&item.id) {
            let keep: Vec<String> = self.gallery_items.iter().map(|i| i.id.clone()).collect();
            self.gallery_textures.retain(|id, _| keep.contains(id));
        }
        self.gallery_textures.insert(
            item.id.clone(),
            ctx.load_texture(
                format!("gallery-{}", item.id),
                egui::ColorImage::from_rgba_unmultiplied(
                    [image.width as usize, image.height as usize],
                    &image.rgba,
                ),
                egui::TextureOptions::LINEAR,
            ),
        );
    }

    fn gallery_action(&mut self, status: &str) -> Option<String> {
        if self.gallery_action_busy {
            return None;
        }
        let token = self.gallery_token()?;
        self.gallery_action_busy = true;
        self.gallery_status = status.to_string();
        Some(token)
    }

    fn toggle_gallery_like(&mut self, item: &GalleryItem) {
        if !self.require_sign_in("like models") {
            return;
        }
        let Some(token) = self.gallery_action("Updating like…") else {
            return;
        };
        self.cloud
            .gallery_like(token, item.id.clone(), !item.liked_by_me);
    }

    fn toggle_gallery_follow(&mut self, item: &GalleryItem) {
        if !self.require_sign_in("follow creators") {
            return;
        }
        let Some(token) = self.gallery_action("Updating follow…") else {
            return;
        };
        self.cloud
            .user_follow(token, item.creator.id.clone(), !item.following_creator);
    }

    fn send_gallery_report(&mut self, item: &GalleryItem) {
        if !self.require_sign_in("report models") {
            return;
        }
        let reason = self.gallery_report_reason.trim().to_string();
        if reason.is_empty() || reason.chars().count() > 500 {
            self.gallery_status = "Report reason must be 1-500 characters.".to_string();
            return;
        }
        let Some(token) = self.gallery_action("Sending report…") else {
            return;
        };
        self.cloud.gallery_report(token, item.id.clone(), reason);
    }

    fn block_gallery_creator(&mut self, user_id: String) {
        if !self.require_sign_in("block creators") {
            return;
        }
        let Some(token) = self.gallery_action("Blocking creator…") else {
            return;
        };
        self.cloud.user_block(token, user_id, true);
    }

    fn delete_gallery_item(&mut self, id: String) {
        if !self.require_sign_in("delete your models") {
            return;
        }
        let Some(token) = self.gallery_action("Deleting model…") else {
            return;
        };
        self.cloud.gallery_delete(token, id);
    }

    fn download_gallery_item(&mut self, item: &GalleryItem, intent: GalleryDownloadIntent) {
        if self.gallery_action_busy {
            return;
        }
        self.phase7.gallery_intent = intent;
        self.gallery_action_busy = true;
        self.gallery_status = format!("Downloading {}…", item.title);
        self.cloud
            .gallery_download(self.gallery_token(), item.id.clone(), item.title.clone());
    }

    /// Downloaded payload arrived. `.aforge` opens as a copy
    /// or appends into the current scene; GLB imports directly
    /// or saves to Downloads, per the detail button chosen.
    fn receive_gallery_download(&mut self, title: String, download: GalleryDownload) {
        let intent = self.phase7.gallery_intent;
        self.phase7.gallery_intent = GalleryDownloadIntent::OpenOrImport;
        match download.format.as_str() {
            "aforge" => {
                let Some(payload) = download.payload else {
                    self.gallery_status = "The downloaded model was damaged.".to_string();
                    return;
                };
                if intent == GalleryDownloadIntent::Append {
                    self.append_gallery_aforge(&title, &payload);
                } else if self.has_unsaved_work() {
                    self.pending_gallery_open = Some((title.clone(), payload));
                    self.confirm = Some(ConfirmAction::OpenGalleryCopy { name: title });
                } else {
                    self.open_gallery_copy(title, payload);
                }
            }
            "glb" => {
                let Some(bytes) = download.glb_bytes else {
                    self.gallery_status = "The downloaded model was damaged.".to_string();
                    return;
                };
                if intent == GalleryDownloadIntent::SaveOnly {
                    let file_name = self.unique_export_name(&file_stem(&title), "glb");
                    match crate::downloads::save_export(&file_name, &bytes, "model/gltf-binary") {
                        Ok(location) => {
                            self.exported_names.push(file_name);
                            self.gallery_status = format!("Saved GLB to {location}.");
                        }
                        Err(error) => {
                            self.gallery_status = format!("GLB download save failed: {error}");
                        }
                    }
                    self.status = self.gallery_status.clone();
                } else {
                    self.import_gallery_glb(&title, &bytes);
                }
            }
            other => {
                self.gallery_status = format!("Gallery format {other} is not supported yet.");
            }
        }
    }

    fn open_gallery_copy(&mut self, title: String, payload: String) {
        match forge_core::project::load_json(&payload) {
            Ok((name, scene, camera)) => {
                let name = if title.trim().is_empty() { name } else { title };
                self.apply_loaded_project(name, scene, camera, None, None);
                // A copy, not a saved file of yours yet.
                self.unsaved = true;
                self.gallery_status = format!(
                    "Opened a copy of {}. Save Project to keep it as your own file.",
                    self.project_name
                );
                self.status = self.gallery_status.clone();
            }
            Err(error) => {
                self.gallery_status = format!("Gallery model is damaged: {error}");
                self.status = self.gallery_status.clone();
            }
        }
    }

    // -- publish --------------------------------------------------

    fn open_publish_dialog(&mut self) {
        if self.publish_title.trim().is_empty() {
            self.publish_title = self.project_name.clone();
        }
        self.publish_status.clear();
        self.show_publish = true;
    }

    /// Validate locally (title, description, payload cap) so
    /// the common failures never need a round trip, then ask
    /// the app loop for the 512px thumbnail render.
    fn start_publish(&mut self) {
        if self.publish_busy {
            return;
        }
        if !self.require_sign_in("publish models") {
            self.publish_status = self.gallery_status.clone();
            return;
        }
        let title = self.publish_title.trim().to_string();
        if title.is_empty() || title.chars().count() > 80 {
            self.publish_status = "Title must be 1-80 characters.".to_string();
            return;
        }
        if self.publish_description.trim().chars().count() > 500 {
            self.publish_status = "Description must be 500 characters or less.".to_string();
            return;
        }
        self.paint_release();
        self.close_geometry_editor();
        self.commit_pending_edits();
        let payload = match forge_core::project::save_json(&title, &self.scene, &self.camera) {
            Ok(payload) => payload,
            Err(error) => {
                self.publish_status = format!("Publish failed: {error}");
                return;
            }
        };
        if payload.len() > MAX_GALLERY_PAYLOAD_BYTES {
            let texture_note = if self
                .scene
                .materials()
                .iter()
                .any(|material| material.texture.is_some())
            {
                " Embedded textures are usually why — a texture project can \
                 pass the 1 MiB cloud limit and still be too large to publish."
            } else {
                ""
            };
            self.publish_status = format!(
                "Project is {} KiB — over the {} KiB gallery limit, so it cannot \
                 be published yet.{texture_note}",
                payload.len() / 1024,
                MAX_GALLERY_PAYLOAD_BYTES / 1024
            );
            return;
        }
        self.pending_publish_payload = Some(payload);
        self.publish_busy = true;
        self.publish_status = "Rendering thumbnail…".to_string();
        self.publish_thumbnail_request = true;
    }

    /// App loop: take a pending publish-thumbnail job, if any.
    pub fn take_publish_thumbnail_request(&mut self) -> bool {
        std::mem::take(&mut self.publish_thumbnail_request)
    }

    /// App loop: hand back the rendered 512px thumbnail (or
    /// error). Checks the thumbnail cap, then uploads on a
    /// background thread.
    pub fn finish_publish_thumbnail(&mut self, result: Result<Vec<u8>, String>) {
        let Some(payload) = self.pending_publish_payload.take() else {
            self.publish_busy = false;
            return;
        };
        let png = match result {
            Ok(png) => png,
            Err(error) => {
                self.publish_busy = false;
                self.publish_status = format!("Thumbnail render failed: {error}");
                return;
            }
        };
        if png.len() > MAX_GALLERY_THUMBNAIL_BYTES {
            self.publish_busy = false;
            self.publish_status = format!(
                "Thumbnail is {} KiB — over the {} KiB gallery limit, so publish \
                 stopped before upload.",
                png.len() / 1024,
                MAX_GALLERY_THUMBNAIL_BYTES / 1024
            );
            return;
        }
        let Some(token) = self.gallery_token() else {
            self.publish_busy = false;
            self.publish_status = "Sign in with Discord to publish models.".to_string();
            return;
        };
        self.publish_status = "Uploading to gallery…".to_string();
        self.cloud.gallery_publish(
            token,
            self.publish_title.trim().to_string(),
            self.publish_description.trim().to_string(),
            png,
            payload,
        );
    }

    // -- moderation ------------------------------------------------

    /// Probe the admin queue once per sign-in. The app cannot
    /// know the server's ADMIN_DISCORD_ID, so a 200 shows the
    /// section and a 403 hides it — no client-side guessing.
    fn fetch_admin_reports(&mut self) {
        let Some(token) = self.gallery_token() else {
            return;
        };
        if self.admin_busy {
            return;
        }
        self.admin_busy = true;
        self.admin_checked = true;
        self.cloud.admin_reports(token);
    }

    fn admin_moderate(&mut self, item_id: String, action: &str) {
        let Some(token) = self.gallery_token() else {
            return;
        };
        if self.admin_busy {
            return;
        }
        self.admin_busy = true;
        self.admin_status = format!("Sending {action}…");
        self.cloud
            .admin_moderate(token, item_id, action.to_string());
    }

    fn admin_dismiss(&mut self, report_id: String) {
        let Some(token) = self.gallery_token() else {
            return;
        };
        if self.admin_busy {
            return;
        }
        self.admin_busy = true;
        self.admin_status = "Dismissing report…".to_string();
        self.cloud.admin_dismiss(token, report_id);
    }

    /// Gallery/admin failures land in the gallery status; a
    /// 401 means the session died and signs out locally.
    fn handle_gallery_error(&mut self, error: &CloudError) {
        if error.is_unauthorized() {
            let message = error.to_string();
            self.sign_out_locally(message.clone());
            self.gallery_status = message.clone();
            self.status = message;
        } else {
            self.gallery_status = error.to_string();
            self.status = error.to_string();
        }
    }

    /// Drains finished background cloud work. Called once per
    /// frame from `show`; every branch updates honest status
    /// text, nothing blocks. `ctx` is for uploading the avatar
    /// texture the moment its pixels arrive.
    fn poll_cloud(&mut self, ctx: &egui::Context) {
        while let Some(event) = self.cloud.poll_event() {
            match event {
                CloudEvent::LoginUrl {
                    generation,
                    user_code,
                    url,
                    expires_in,
                } => {
                    if generation != self.login_generation || !self.login_waiting {
                        continue;
                    }
                    self.login_deadline = Some(Instant::now() + Duration::from_secs(expires_in));
                    match crate::browser::open_url(&url) {
                        Ok(()) => {
                            self.account_status =
                                "Finish signing in in your browser, then come back here."
                                    .to_string();
                        }
                        Err(error) => {
                            // Polling continues; the panel shows
                            // the link so sign-in can still finish.
                            self.account_status = error;
                        }
                    }
                    self.login_url = Some(url);
                    self.login_user_code = user_code;
                }
                CloudEvent::LoginDone { generation, result } => {
                    if generation != self.login_generation || !self.login_waiting {
                        continue;
                    }
                    self.login_waiting = false;
                    self.login_url = None;
                    self.login_deadline = None;
                    match result {
                        Ok(session) => {
                            self.account_status = format!("Signed in as {}", session.user.username);
                            self.status = format!("Signed in as {}", session.user.username);
                            self.session = Some(session);
                            // Drop anything spawned as guest /
                            // previous account, then fetch fresh.
                            self.cloud.invalidate_pending();
                            self.cloud_fetch_attempted = false;
                            self.reset_gallery_account_state();
                            self.persist_session();
                            self.restore_cloud_link();
                            self.refresh_cloud_projects();
                        }
                        Err(error) => {
                            self.account_status = error.to_string();
                            self.status = error.to_string();
                        }
                    }
                }
                CloudEvent::Me(result) => match result {
                    Ok(user) => {
                        if let Some(session) = &mut self.session {
                            session.user = user;
                            self.account_status = format!("Signed in as {}", session.user.username);
                            self.persist_session();
                        }
                    }
                    Err(error) if error.is_unauthorized() => {
                        let message = error.to_string();
                        self.sign_out_locally(message.clone());
                        self.status = message;
                    }
                    Err(error) => {
                        // Offline at launch: keep the session,
                        // say it could not be verified.
                        if self.session.is_some() {
                            self.account_status = format!(
                                "Could not verify your session ({error}) \
                                 You stay signed in on this device."
                            );
                        }
                    }
                },
                CloudEvent::Projects(result) => {
                    self.cloud_busy = false;
                    if self.session.is_none() {
                        continue;
                    }
                    match result {
                        Ok(projects) => {
                            self.cloud_projects = projects;
                            self.cloud_loaded = true;
                            self.cloud_status = format!(
                                "{} cloud project{}",
                                self.cloud_projects.len(),
                                if self.cloud_projects.len() == 1 {
                                    ""
                                } else {
                                    "s"
                                }
                            );
                        }
                        Err(error) => self.handle_cloud_error(&error),
                    }
                }
                CloudEvent::Opened(result) => {
                    self.cloud_busy = false;
                    if self.session.is_none() {
                        continue;
                    }
                    match result {
                        Ok(downloaded) => self.receive_cloud_project(downloaded),
                        Err(error) => {
                            let not_found = error.is_not_found();
                            self.handle_cloud_error(&error);
                            if not_found {
                                self.refresh_cloud_projects();
                            }
                        }
                    }
                }
                CloudEvent::Saved(result) => {
                    self.cloud_busy = false;
                    if self.session.is_none() {
                        continue;
                    }
                    // New/Open may have replaced the scene while the
                    // upload ran; then the reply says nothing about
                    // what is on screen now.
                    let pending = self.pending_save.take();
                    let same_scene = pending
                        .as_ref()
                        .is_some_and(|(generation, ..)| *generation == self.scene_generation);
                    match result {
                        Ok(saved) => {
                            if let Some((_, revision, old_name)) =
                                pending.as_ref().filter(|_| same_scene)
                            {
                                self.current_cloud_id = Some(saved.id.clone());
                                self.current_cloud_version = saved.version;
                                if self.project_name == *old_name {
                                    self.project_name = saved.name.clone();
                                    self.save_as_name = saved.name.clone();
                                }
                                // Edits made during the upload are
                                // still unsaved.
                                if self.revision == *revision && !self.pending_edit_changed {
                                    self.unsaved = false;
                                }
                            }
                            self.cloud_status = if saved.created {
                                format!("Saved {} to cloud", saved.name)
                            } else {
                                format!("Updated {} in cloud", saved.name)
                            };
                            self.status = self.cloud_status.clone();
                            // Reflect it in the list locally; a
                            // manual Refresh re-reads the server.
                            match self.cloud_projects.iter_mut().find(|p| p.id == saved.id) {
                                Some(entry) => {
                                    entry.name = saved.name.clone();
                                    entry.size = saved.size;
                                    entry.updated_at = "just now".to_string();
                                }
                                None => self.cloud_projects.insert(
                                    0,
                                    CloudProject {
                                        id: saved.id.clone(),
                                        name: saved.name.clone(),
                                        size: saved.size,
                                        updated_at: "just now".to_string(),
                                    },
                                ),
                            }
                            self.cloud_loaded = true;
                            if same_scene {
                                self.mark_dirty();
                                self.flush_autosave();
                            }
                        }
                        Err(error) => {
                            if !same_scene {
                                self.handle_cloud_error(&error);
                            } else if error.is_conflict() {
                                // Never overwrite the newer copy.
                                self.current_cloud_id = None;
                                self.current_cloud_version = None;
                                self.cloud_status = "This project changed in the cloud. \
                                     Save to cloud again to keep yours as a new copy."
                                    .to_string();
                                self.status = self.cloud_status.clone();
                                self.mark_dirty();
                            } else if error.is_not_found() {
                                // Linked project was deleted
                                // elsewhere; next save creates a
                                // fresh one instead of failing
                                // forever.
                                self.current_cloud_id = None;
                                self.handle_cloud_error(&error);
                                self.cloud_status = format!(
                                    "{} Save to cloud again to create it as new.",
                                    self.cloud_status
                                );
                            } else {
                                self.handle_cloud_error(&error);
                            }
                        }
                    }
                }
                CloudEvent::Deleted { id, result } => {
                    self.cloud_busy = false;
                    if self.session.is_none() {
                        continue;
                    }
                    match result {
                        Ok(()) => {
                            self.cloud_projects.retain(|p| p.id != id);
                            if self.versions_for.as_deref() == Some(id.as_str()) {
                                self.versions_for = None;
                                self.cloud_versions.clear();
                            }
                            if self.current_cloud_id.as_deref() == Some(id.as_str()) {
                                self.current_cloud_id = None;
                            }
                            self.cloud_status = "Cloud project deleted".to_string();
                            self.status = self.cloud_status.clone();
                        }
                        Err(error) if error.is_not_found() => {
                            self.cloud_projects.retain(|p| p.id != id);
                            if self.current_cloud_id.as_deref() == Some(id.as_str()) {
                                self.current_cloud_id = None;
                            }
                            self.cloud_status =
                                "That cloud project was already deleted.".to_string();
                        }
                        Err(error) => self.handle_cloud_error(&error),
                    }
                }
                CloudEvent::Versions { id, result } => {
                    self.cloud_busy = false;
                    if self.session.is_none() || self.versions_for.as_deref() != Some(&id) {
                        continue;
                    }
                    match result {
                        Ok(versions) => {
                            self.cloud_versions = versions;
                            self.versions_loaded = true;
                            self.cloud_status = format!(
                                "{} version{} kept (last 5)",
                                self.cloud_versions.len(),
                                if self.cloud_versions.len() == 1 {
                                    ""
                                } else {
                                    "s"
                                }
                            );
                        }
                        Err(error) => self.handle_cloud_error(&error),
                    }
                }
                CloudEvent::Restored { id, result } => {
                    self.cloud_busy = false;
                    if self.session.is_none() {
                        continue;
                    }
                    match result {
                        Ok(restored) => {
                            self.cloud_status =
                                "Version restored as the current cloud version".to_string();
                            self.status = self.cloud_status.clone();
                            // The version list changed (restore
                            // is a new version); collapse it so
                            // stale numbers are never shown.
                            self.versions_for = None;
                            self.cloud_versions.clear();
                            if let Some(downloaded) = restored {
                                if self.current_cloud_id.as_deref() == Some(&id) {
                                    self.receive_cloud_project(downloaded);
                                }
                            }
                            self.refresh_cloud_projects();
                        }
                        Err(error) => self.handle_cloud_error(&error),
                    }
                }
                CloudEvent::GalleryPage { append, result } => {
                    self.gallery_busy = false;
                    match result {
                        Ok(page) => {
                            self.gallery_total = page.total;
                            self.gallery_loaded = true;
                            if append {
                                for item in page.items {
                                    if !self.gallery_items.iter().any(|i| i.id == item.id) {
                                        self.upload_gallery_thumbnail(ctx, &item);
                                        self.gallery_items.push(item);
                                    }
                                }
                            } else {
                                self.gallery_items = page.items;
                                for item in self.gallery_items.clone() {
                                    self.upload_gallery_thumbnail(ctx, &item);
                                }
                                let keep: Vec<String> =
                                    self.gallery_items.iter().map(|i| i.id.clone()).collect();
                                self.gallery_textures.retain(|id, _| keep.contains(id));
                                if let Some(selected) = &self.gallery_selected {
                                    if !keep.contains(selected) {
                                        self.gallery_selected = None;
                                    }
                                }
                            }
                            self.gallery_status = format!(
                                "{} of {} published model{}",
                                self.gallery_items.len(),
                                self.gallery_total,
                                if self.gallery_total == 1 { "" } else { "s" }
                            );
                        }
                        Err(error) => self.handle_gallery_error(&error),
                    }
                }
                CloudEvent::GalleryDetail(result) => match result {
                    Ok(item) => {
                        let item = *item;
                        self.upload_gallery_thumbnail(ctx, &item);
                        match self.gallery_items.iter_mut().find(|i| i.id == item.id) {
                            Some(slot) => *slot = item,
                            None => self.gallery_items.insert(0, item),
                        }
                    }
                    Err(error) => {
                        // Gone (removed/blocked): drop it locally
                        // instead of showing a dead detail page.
                        if error.is_not_found() {
                            if let Some(selected) = self.gallery_selected.take() {
                                self.gallery_items.retain(|i| i.id != selected);
                                self.gallery_textures.remove(&selected);
                            }
                        }
                        self.handle_gallery_error(&error);
                    }
                },
                CloudEvent::GalleryPublished(result) => {
                    self.publish_busy = false;
                    match result {
                        Ok(item) => {
                            let item = *item;
                            self.upload_gallery_thumbnail(ctx, &item);
                            if !self.gallery_items.iter().any(|i| i.id == item.id) {
                                self.gallery_items.insert(0, item.clone());
                                self.gallery_total += 1;
                            }
                            self.gallery_loaded = true;
                            self.gallery_selected = Some(item.id.clone());
                            self.show_publish = false;
                            self.publish_description.clear();
                            self.set_panel(Some(RightPanel::Gallery));
                            self.gallery_status =
                                format!("Published {} to the gallery", item.title);
                            self.status = self.gallery_status.clone();
                        }
                        Err(error) => {
                            self.publish_status = error.to_string();
                            self.handle_gallery_error(&error);
                        }
                    }
                }
                CloudEvent::GalleryDownloaded { title, result } => {
                    self.gallery_action_busy = false;
                    match result {
                        Ok(download) => self.receive_gallery_download(title, *download),
                        Err(error) => self.handle_gallery_error(&error),
                    }
                }
                CloudEvent::GalleryDeleted { id, result } => {
                    self.gallery_action_busy = false;
                    match result {
                        Ok(()) => {
                            self.gallery_items.retain(|i| i.id != id);
                            self.gallery_textures.remove(&id);
                            self.gallery_total = self.gallery_total.saturating_sub(1);
                            if self.gallery_selected.as_deref() == Some(id.as_str()) {
                                self.gallery_selected = None;
                            }
                            self.gallery_status = "Model deleted from the gallery".to_string();
                            self.status = self.gallery_status.clone();
                        }
                        Err(error) => self.handle_gallery_error(&error),
                    }
                }
                CloudEvent::GalleryLiked { id, result } => {
                    self.gallery_action_busy = false;
                    match result {
                        Ok((liked, like_count)) => {
                            if let Some(item) = self.gallery_items.iter_mut().find(|i| i.id == id) {
                                item.liked_by_me = liked;
                                item.like_count = like_count;
                            }
                            self.gallery_status = if liked {
                                "Liked".to_string()
                            } else {
                                "Like removed".to_string()
                            };
                        }
                        Err(error) => self.handle_gallery_error(&error),
                    }
                }
                CloudEvent::GalleryReported(result) => {
                    self.gallery_action_busy = false;
                    match result {
                        Ok(()) => {
                            self.gallery_report_open = false;
                            self.gallery_report_reason.clear();
                            self.gallery_status =
                                "Report sent to moderation. Thank you — blocking the \
                                 creator also hides their models from you."
                                    .to_string();
                            self.status = self.gallery_status.clone();
                        }
                        Err(error) => self.handle_gallery_error(&error),
                    }
                }
                CloudEvent::UserFollowed { user_id, result } => {
                    self.gallery_action_busy = false;
                    match result {
                        Ok((following, follower_count)) => {
                            let mut username = String::new();
                            for item in self
                                .gallery_items
                                .iter_mut()
                                .filter(|i| i.creator.id == user_id)
                            {
                                item.following_creator = following;
                                username = item.creator.username.clone();
                            }
                            self.gallery_status = if following {
                                format!("Following {username} · {follower_count} follower(s)")
                            } else {
                                format!("Unfollowed {username}")
                            };
                        }
                        Err(error) => self.handle_gallery_error(&error),
                    }
                }
                CloudEvent::UserBlocked { user_id, result } => {
                    self.gallery_action_busy = false;
                    match result {
                        Ok(true) => {
                            let username = self
                                .gallery_items
                                .iter()
                                .find(|i| i.creator.id == user_id)
                                .map(|i| i.creator.username.clone())
                                .unwrap_or_default();
                            self.gallery_items.retain(|i| i.creator.id != user_id);
                            self.gallery_selected = None;
                            self.gallery_status = format!(
                                "Blocked {username}. Their models are hidden from you. \
                                 AinForge has no direct messages."
                            );
                            self.status = self.gallery_status.clone();
                        }
                        Ok(false) => {
                            self.gallery_status = "Creator unblocked".to_string();
                        }
                        Err(error) => self.handle_gallery_error(&error),
                    }
                }
                CloudEvent::AdminReports(result) => {
                    self.admin_busy = false;
                    match result {
                        Ok(reports) => {
                            self.admin_visible = true;
                            self.admin_reports = reports;
                            self.admin_status = format!(
                                "{} open report{}",
                                self.admin_reports.len(),
                                if self.admin_reports.len() == 1 {
                                    ""
                                } else {
                                    "s"
                                }
                            );
                        }
                        Err(error) if error.is_unauthorized() => {
                            self.handle_gallery_error(&error);
                        }
                        Err(_) => {
                            // 403 (not admin), 404 (gallery not
                            // deployed), offline: no section.
                            // The gallery list error already
                            // explains server problems.
                            self.admin_visible = false;
                            self.admin_reports.clear();
                        }
                    }
                }
                CloudEvent::AdminModerated {
                    item_id,
                    action,
                    result,
                } => {
                    self.admin_busy = false;
                    match result {
                        Ok(status) => {
                            // Hide/remove action the item's open
                            // reports server-side; mirror that.
                            if action == "hide" || action == "remove" {
                                self.admin_reports.retain(|r| r.item_id != item_id);
                                self.gallery_items.retain(|i| i.id != item_id);
                                self.gallery_textures.remove(&item_id);
                                if self.gallery_selected.as_deref() == Some(item_id.as_str()) {
                                    self.gallery_selected = None;
                                }
                            }
                            self.admin_status = format!("Model {status}");
                            self.status = self.admin_status.clone();
                        }
                        Err(error) => {
                            self.admin_status = error.to_string();
                            if error.is_unauthorized() {
                                self.handle_gallery_error(&error);
                            }
                        }
                    }
                }
                CloudEvent::AdminDismissed { report_id, result } => {
                    self.admin_busy = false;
                    match result {
                        Ok(()) => {
                            self.admin_reports.retain(|r| r.id != report_id);
                            self.admin_status = "Report dismissed".to_string();
                        }
                        Err(error) => {
                            self.admin_status = error.to_string();
                            if error.is_unauthorized() {
                                self.handle_gallery_error(&error);
                            }
                        }
                    }
                }
                CloudEvent::Avatar { key, image } => {
                    // Only the avatar the current session wants
                    // may land; a download for a previous
                    // account/hash is dropped here (the epoch
                    // guard in CloudService already drops the
                    // sign-out case). Failure keeps the initial
                    // circle and `avatar_attempted` stops retries
                    // until the account/avatar changes.
                    let wanted = self
                        .session
                        .as_ref()
                        .and_then(|session| avatar_key(&session.user));
                    if wanted.as_deref() == Some(key.as_str()) {
                        if let Some(image) = image {
                            self.avatar_texture = Some(ctx.load_texture(
                                "discord-avatar",
                                egui::ColorImage::from_rgba_unmultiplied(
                                    [image.width as usize, image.height as usize],
                                    &image.rgba,
                                ),
                                egui::TextureOptions::LINEAR,
                            ));
                            self.avatar_key = Some(key);
                        }
                    }
                }
            }
        }
    }

    // -- object actions ---------------------------------------------

    fn selected_mesh(&self) -> Option<ObjectId> {
        let id = self.scene.selected?;
        self.scene.get(id).filter(|o| o.is_mesh()).map(|o| o.id)
    }

    fn selected_light(&self) -> Option<ObjectId> {
        let id = self.scene.selected?;
        self.scene.get(id).filter(|o| o.is_light()).map(|o| o.id)
    }

    fn selected_armature(&self) -> Option<ObjectId> {
        let id = self.scene.selected?;
        self.scene.get(id).filter(|o| o.is_armature()).map(|o| o.id)
    }

    fn selected_camera(&self) -> Option<ObjectId> {
        let id = self.scene.selected?;
        self.scene.get(id).filter(|o| o.is_camera()).map(|o| o.id)
    }

    /// Material open in the Mat panel: the chosen one while it
    /// exists, else the first library material.
    fn active_material_id(&self) -> Option<MaterialId> {
        match self.active_material {
            Some(id) if self.scene.material(id).is_some() => Some(id),
            _ => self.scene.materials().first().map(|m| m.id),
        }
    }

    // -- edit mode -------------------------------------------------

    /// Clears every piece of edit-mode state (new/open project).
    fn reset_edit_state(&mut self) {
        self.mode = Mode::Object;
        self.edit_tool = EditTool::Select;
        self.edit_selection.clear();
        self.selection_version += 1;
        self.box_select = false;
        self.box_drag = None;
        self.op_redo = None;
        self.sculpt_drag = None;
        self.sculpt_cursor = None;
        self.selected_bone = None;
        self.active_shape_key = None;
        self.shape_editing = None;
        self.weight_overlay = false;
        self.playing = false;
        self.current_frame = self.scene.animation.frame_start as f32;
        self.posed_unkeyed = None;
        self.look_through = None;
        self.curve_point = None;
        self.curve_handle = None;
        self.text_edit_for = None;
        self.node_editor = None;
        self.reset_phase7_transient();
        self.eval_cache.clear();
        self.overlay_cache = None;
        self.revision += 1;
    }

    fn touch_selection(&mut self) {
        self.selection_version += 1;
    }

    fn selection_status(&self) -> String {
        let count = self.edit_selection.count(self.select_mode);
        format!("{count} {} selected", self.select_mode.label())
    }

    /// Top-bar mode pill. Edit and Sculpt need a selected
    /// mesh; Camera and lights explain themselves instead of
    /// sitting dimmed and dead.
    fn set_mode(&mut self, mode: Mode) {
        match mode {
            Mode::Edit => self.enter_edit(),
            Mode::Sculpt => self.enter_sculpt(),
            Mode::Paint => self.enter_paint(),
            Mode::Rig => self.enter_rig(),
            Mode::Object => self.exit_edit(),
        }
    }

    /// Shared cage-mode entry check: the selected mesh, or a
    /// status explaining why this object cannot be edited or
    /// sculpted. Returns the object id and name.
    fn cage_target(&mut self, verb: &str) -> Option<(ObjectId, String)> {
        self.commit_pending_edits();
        let Some(id) = self.selected_mesh() else {
            let name = self
                .scene
                .selected_object()
                .map(|o| o.name.clone())
                .unwrap_or_else(|| "Nothing".to_string());
            self.status = format!("{name} has no mesh to {verb} — select a mesh object first");
            return None;
        };
        let name = self
            .scene
            .get(id)
            .map(|o| o.name.clone())
            .unwrap_or_default();
        Some((id, name))
    }

    fn enter_edit(&mut self) {
        if self.mode == Mode::Edit {
            return;
        }
        // Coming from Sculpt: the cage is already converted;
        // commit any stroke under the finger and swap tools.
        self.gizmo_cancel();
        self.sculpt_release();
        self.paint_release();
        self.phase7.paint_cursor = None;
        self.sculpt_cursor = None;
        // Curve Edit: points/handles, no cage conversion.
        self.commit_pending_edits();
        if let Some(id) = self.selected_curve() {
            let name = self
                .scene
                .get(id)
                .map(|o| o.name.clone())
                .unwrap_or_default();
            self.enter_curve_edit(id, &name);
            return;
        }
        if self.selected_text().is_some() {
            let name = self
                .scene
                .selected_object()
                .map(|o| o.name.clone())
                .unwrap_or_default();
            self.status =
                format!("{name} is text — edit its words in Props, or Convert to Mesh first");
            return;
        }
        let Some((id, name)) = self.cage_target("edit") else {
            return;
        };
        let has_modifiers = self.scene.get(id).is_some_and(|o| o.has_active_modifiers());
        // Converting a pristine primitive is not a history entry
        // (mode switches are not undoable and the shape
        // does not change); leaving edit mode with an untouched
        // mesh restores the pristine primitive, so a look inside
        // edit mode never changes save/export behavior.
        self.scene.ensure_editable(id);
        self.show_add = false;
        self.mode = Mode::Edit;
        self.edit_tool = EditTool::Select;
        self.edit_selection.clear();
        self.touch_selection();
        self.box_select = false;
        self.box_drag = None;
        self.redo_panel = None;
        self.op_redo = None;
        self.revision += 1;
        self.status = if has_modifiers {
            format!(
                "Edit {name} — base mesh shown, modifiers ghost in teal. \
                 Tap {} to select, tap again to deselect",
                self.select_mode.label()
            )
        } else {
            format!(
                "Edit {name} — tap {} to select, tap again to deselect",
                self.select_mode.label()
            )
        };
    }

    /// Leave Edit or Sculpt for Object mode. (The name predates
    /// sculpt; both cage modes exit through here so the
    /// pristine-restore rule below applies to both.)
    fn exit_edit(&mut self) {
        if self.mode == Mode::Object {
            return;
        }
        self.gizmo_cancel();
        self.sculpt_release();
        self.paint_release();
        self.phase7.paint_cursor = None;
        self.sculpt_cursor = None;
        self.commit_pending_edits();
        self.commit_shape_edit();
        // An untouched conversion goes back to a pristine
        // primitive (shared buffers, native Roblox Part, smaller
        // project file). A mesh that was edited and undone back
        // to the exact primitive counts as untouched.
        if let Some(id) = self.selected_mesh() {
            let pristine = self.scene.get(id).is_some_and(|object| {
                match (object.primitive(), &object.edited_mesh) {
                    (Some(kind), Some(mesh)) => **mesh == EditMesh::from_primitive(kind),
                    _ => false,
                }
            });
            if pristine {
                self.scene.clear_edited_mesh(id);
            }
        }
        self.mode = Mode::Object;
        self.tool = Tool::Select;
        self.edit_selection.clear();
        self.touch_selection();
        self.box_select = false;
        self.box_drag = None;
        self.op_redo = None;
        self.curve_point = None;
        self.curve_handle = None;
        self.revision += 1;
        self.status = "Object Mode".to_string();
    }

    // -- sculpt mode (Phase 4) -------------------------------------

    fn enter_sculpt(&mut self) {
        if self.mode == Mode::Sculpt {
            return;
        }
        self.paint_release();
        self.phase7.paint_cursor = None;
        self.gizmo_cancel();
        self.box_select = false;
        self.box_drag = None;
        let Some((id, name)) = self.cage_target("sculpt") else {
            return;
        };
        let has_modifiers = self.scene.get(id).is_some_and(|o| o.has_active_modifiers());
        // Same conversion as edit mode: a pristine primitive
        // becomes its editable cage, untouched exit restores
        // it, and a sculpted mesh saves through the existing
        // edited-mesh path (no .aforge format change).
        self.scene.ensure_editable(id);
        self.show_add = false;
        self.mode = Mode::Sculpt;
        self.edit_selection.clear();
        self.touch_selection();
        self.redo_panel = None;
        self.op_redo = None;
        self.sculpt_cursor = None;
        self.revision += 1;
        let count = self.sculpt_vertex_count().unwrap_or(0);
        self.status = if let Some(hint) = sculpt_density_hint(count) {
            hint
        } else if has_modifiers {
            format!(
                "Sculpt {name} — base mesh shown, modifiers ghost in teal. \
                 Drag on the mesh; two fingers orbit and pinch"
            )
        } else {
            format!("Sculpt {name} — drag on the mesh; two fingers orbit and pinch")
        };
    }

    /// One tap from coarse cage to sculptable mesh: bake
    /// shape-preserving simple subdivision into the base mesh
    /// (undoable) until it holds at least 500 verts. Simple
    /// subdivision keeps every point on the original surface,
    /// so a cube stays a cube instead of Catmull-Clark
    /// shrinking it toward a sphere.
    /// Refuses when shape keys/weights would be orphaned by
    /// the topology change, saying why instead of dropping them.
    fn make_sculptable(&mut self) {
        let Some(id) = self.selected_mesh() else {
            return;
        };
        let before_count = self.sculpt_vertex_count().unwrap_or(0);
        if before_count >= 500 {
            self.status = format!("Already sculptable — {before_count} verts");
            return;
        }
        let blocked = self.scene.get(id).is_some_and(|o| {
            !o.shape_keys.is_empty() || !o.vertex_groups.is_empty() || o.armature_binding.is_some()
        });
        if blocked {
            self.status =
                "Make Sculptable blocked — shape keys/weights use this topology".to_string();
            return;
        }
        self.commit_pending_edits();
        let before = self.scene.clone();
        self.scene.ensure_editable(id);
        let result = self
            .scene
            .get(id)
            .and_then(|o| o.edited_mesh.clone())
            .map(|base| {
                let mut mesh = Arc::unwrap_or_clone(base);
                let mut levels = 0;
                while mesh.vertices.len() < 500 && levels < 4 {
                    mesh = forge_core::simple_subdivide(&mesh, 1)?;
                    levels += 1;
                }
                Ok::<_, forge_core::EditError>(mesh)
            });
        match result {
            Some(Ok(mesh)) => {
                let after = mesh.vertices.len();
                if let Some(object) = self.scene.get_mut(id) {
                    object.edited_mesh = Some(Arc::new(mesh));
                }
                self.record("Make sculptable", before);
                self.revision += 1;
                self.status = format!(
                    "Sculptable — {before_count} → {after} verts, shape kept. Drag to sculpt"
                );
            }
            Some(Err(error)) => {
                self.scene = before;
                self.status = format!("Make Sculptable failed: {error}");
            }
            None => self.status = "Select a mesh first".to_string(),
        }
    }

    /// Add-menu preset: dense sphere, renamed, straight into
    /// Sculpt so the first stroke visibly deforms.
    fn add_sculpt_sphere(&mut self) {
        self.add_primitive(PrimitiveKind::Sphere);
        if let Some(id) = self.scene.selected {
            if let Some(object) = self.scene.get_mut(id) {
                object.name = "Sculpt Sphere".to_string();
            }
        }
        self.make_sculptable();
        self.set_mode(Mode::Sculpt);
    }

    /// Base-cage vertex count of the sculpt target, for the
    /// bottom strip and the cap check.
    fn sculpt_vertex_count(&self) -> Option<usize> {
        let id = self.selected_mesh()?;
        let object = self.scene.get(id)?;
        Some(match &object.edited_mesh {
            Some(mesh) => mesh.vertices.len(),
            None => object.base_mesh()?.vertices.len(),
        })
    }

    /// Local-space ray through a viewport point for object
    /// `id`, plus its world matrix. The direction is not
    /// normalized (it carries the object scale), which the
    /// core raycast accepts.
    fn sculpt_ray(&self, id: ObjectId, pos: Pos2) -> Option<(Vec3, Vec3, glam::Mat4)> {
        let rect = self.viewport_rect;
        if rect.width() < 1.0 || rect.height() < 1.0 {
            return None;
        }
        let model = self.scene.world_matrix(id);
        let ndc_x = (pos.x - rect.left()) / rect.width() * 2.0 - 1.0;
        let ndc_y = 1.0 - (pos.y - rect.top()) / rect.height() * 2.0;
        let ray = self
            .view_camera()
            .ray(ndc_x, ndc_y, rect.width() / rect.height());
        let inverse = model.inverse();
        Some((
            inverse.transform_point3(ray.origin),
            inverse.transform_vector3(ray.dir),
            model,
        ))
    }

    /// Surface hit under a viewport point on the sculpt cage,
    /// or None when the ray misses (or the cage is not
    /// converted, which sculpt entry guarantees against).
    fn sculpt_hit_at(&self, id: ObjectId, pos: Pos2) -> Option<forge_core::SculptHit> {
        let (origin, dir, _) = self.sculpt_ray(id, pos)?;
        let mesh = self.scene.get(id)?.edited_mesh.as_ref()?;
        forge_core::raycast_mesh(mesh, origin, dir)
    }

    /// One-finger press in sculpt mode. Always owns the press
    /// (returns true) while sculpt mode is live, even on a
    /// miss or past the vertex cap: the drag must never turn
    /// into an accidental orbit mid-stroke. Orbit/pan/pinch
    /// are the two-finger gesture here. A stroke that starts
    /// off the mesh starts dabbing when the finger reaches
    /// the surface.
    pub fn sculpt_press(&mut self, pos: Pos2) -> bool {
        if self.mode != Mode::Sculpt {
            return false;
        }
        let Some(id) = self.selected_mesh() else {
            return false;
        };
        if !self.scene.effectively_visible(id) {
            self.status = "Object is hidden — show it to sculpt its mesh".to_string();
            return true;
        }
        self.commit_pending_edits();
        let count = self.sculpt_vertex_count().unwrap_or(0);
        if let Some(refusal) = sculpt_refusal(count) {
            self.status = refusal;
            return true;
        }
        if count < 500 {
            self.status = format!("Coarse mesh ({count} verts) — tap Make Sculptable below");
        }
        self.scene.ensure_editable(id);
        let stroke = match self
            .scene
            .get(id)
            .and_then(|o| o.edited_mesh.as_ref())
            .map(|mesh| SculptStroke::new(mesh, self.sculpt_radius))
        {
            Some(Ok(stroke)) => stroke,
            Some(Err(error)) => {
                self.status = error.to_string();
                return true;
            }
            None => return true,
        };
        let hit = self.sculpt_hit_at(id, pos);
        let mut drag = SculptDrag {
            id,
            brush: self.sculpt_brush,
            stroke,
            start_scene: self.scene.clone(),
            last_dab: Vec3::ZERO,
            damped: Vec3::ZERO,
            damped_normal: Vec3::Z,
            started: false,
            changed: false,
        };
        if let Some(hit) = hit {
            drag.last_dab = hit.point;
            drag.damped = hit.point;
            drag.damped_normal = hit.normal;
            drag.started = true;
            self.sculpt_drag = Some(drag);
            self.sculpt_dab(hit.point, hit.normal);
        } else {
            self.sculpt_drag = Some(drag);
        }
        true
    }

    /// Apply one dab of the live stroke at a local point.
    /// Bumps the revision (dynamic buffer rebuild) only when
    /// vertices actually moved.
    fn sculpt_dab(&mut self, center: Vec3, normal: Vec3) {
        let Some(mut drag) = self.sculpt_drag.take() else {
            return;
        };
        let (radius, strength, symmetry) = (
            self.sculpt_radius,
            self.sculpt_strength,
            self.sculpt_symmetry,
        );
        let result = match self.scene.ensure_editable(drag.id) {
            Some(mesh) => drag.stroke.dab(
                mesh,
                SculptDab {
                    brush: drag.brush,
                    center,
                    normal,
                    radius,
                    strength,
                    symmetry,
                },
            ),
            None => Ok(0),
        };
        match result {
            Ok(moved) if moved > 0 => {
                drag.changed = true;
                self.revision += 1;
            }
            Ok(_) => {}
            Err(error) => self.status = error.to_string(),
        }
        self.sculpt_drag = Some(drag);
    }

    /// Finger move during a stroke. The dab center chases the
    /// ray hit with damping (the brush lags the finger a
    /// little, which smooths hand jitter), and dabs are laid
    /// every 0.15-radius along the chased path, so stroke
    /// strength depends on distance travelled, not on how
    /// many touch events the phone sent.
    pub fn sculpt_drag_to(&mut self, pos: Pos2) {
        let Some(id) = self.sculpt_drag.as_ref().map(|drag| drag.id) else {
            return;
        };
        let Some(hit) = self.sculpt_hit_at(id, pos) else {
            // Off the surface: keep the stroke, dab nothing,
            // and re-anchor on re-entry so the brush does not
            // streak across the gap.
            if let Some(drag) = &mut self.sculpt_drag {
                drag.started = false;
            }
            return;
        };
        let spacing = (self.sculpt_radius * 0.15).max(0.01);
        let (centers, normal) = {
            let Some(drag) = &mut self.sculpt_drag else {
                return;
            };
            if !drag.started {
                drag.last_dab = hit.point;
                drag.damped = hit.point;
                drag.damped_normal = hit.normal;
                drag.started = true;
                (vec![hit.point], hit.normal)
            } else {
                drag.damped += (hit.point - drag.damped) * 0.35;
                let blended = drag.damped_normal + (hit.normal - drag.damped_normal) * 0.35;
                if blended.length() > 1e-4 {
                    drag.damped_normal = blended.normalize();
                }
                let segment = drag.damped - drag.last_dab;
                // Cap dabs per move event; past the cap the
                // spacing grows instead of leaving a gap.
                let steps = ((segment.length() / spacing).floor() as usize).min(64);
                let mut centers = Vec::new();
                for step in 1..=steps {
                    centers.push(drag.last_dab + segment * (step as f32 / steps as f32));
                }
                if steps > 0 {
                    drag.last_dab = drag.damped;
                }
                (centers, drag.damped_normal)
            }
        };
        for center in centers {
            self.sculpt_dab(center, normal);
        }
    }

    /// Finger lift (or a second finger joining to orbit, or a
    /// mode switch): the whole stroke becomes one history
    /// entry. A stroke that moved nothing records nothing.
    pub fn sculpt_release(&mut self) {
        let Some(drag) = self.sculpt_drag.take() else {
            return;
        };
        if !drag.changed {
            return;
        }
        let label = format!("Sculpt {}", drag.brush.label());
        self.record(&label, drag.start_scene);
        let count = self.sculpt_vertex_count().unwrap_or(0);
        self.status = match sculpt_density_hint(count) {
            Some(hint) => hint,
            None => format!("{label} · {count} verts"),
        };
    }

    /// Abandon the live stroke and restore the exact
    /// pre-stroke scene (cancelled touch, undo mid-stroke).
    pub fn sculpt_cancel(&mut self) {
        if let Some(drag) = self.sculpt_drag.take() {
            if drag.changed {
                self.scene = drag.start_scene;
                self.revision += 1;
            }
        }
    }

    /// Refresh the brush cursor for a viewport point. Called
    /// from the viewport draw with the pointer position; the
    /// stamp cache keeps idle frames raycast-free.
    fn update_sculpt_cursor(&mut self, pos: Pos2) {
        if self.mode != Mode::Sculpt {
            self.sculpt_cursor = None;
            return;
        }
        let stamp = (
            pos,
            self.revision,
            self.sculpt_radius,
            self.camera.yaw,
            self.camera.pitch,
            self.camera.distance,
        );
        if self.sculpt_cursor.is_some_and(|cursor| {
            cursor.stamp.1 == stamp.1
                && cursor.stamp.2 == stamp.2
                && cursor.stamp.3 == stamp.3
                && cursor.stamp.4 == stamp.4
                && cursor.stamp.5 == stamp.5
                && (cursor.stamp.0 - stamp.0).length() < 0.5
        }) {
            return;
        }
        let Some(id) = self.selected_mesh() else {
            self.sculpt_cursor = None;
            return;
        };
        let model = self.scene.world_matrix(id);
        // Mean world scale of the cage: the projected circle
        // is exact for uniform scale and a close average for
        // non-uniform (the brush itself is a local sphere).
        let mean_scale = (model.x_axis.truncate().length()
            + model.y_axis.truncate().length()
            + model.z_axis.truncate().length())
            / 3.0;
        let world_radius = self.sculpt_radius * mean_scale.max(1e-4);
        let (right, _, _) = self.view_camera().basis();
        let hit = self.sculpt_hit_at(id, pos);
        let (center, anchor_world, on_surface, local_point) = match hit {
            Some(hit) => (
                pos,
                model.transform_point3(hit.point),
                true,
                Some(hit.point),
            ),
            None => (pos, self.camera.target, false, None), // orbit target depth
        };
        // Projected radius: screen distance from the anchor
        // to a point one world-radius to the camera's right
        // of it, at the anchor's depth.
        let radius_pt = match (
            self.project_to_screen(anchor_world),
            self.project_to_screen(anchor_world + right * world_radius),
        ) {
            (Some(a), Some(b)) => (b - a).length().max(6.0),
            _ => 24.0,
        };
        self.sculpt_cursor = Some(SculptCursor {
            center,
            radius_pt,
            on_surface,
            local_point,
            stamp,
        });
    }

    /// The base mesh of the object being edited, if edit mode is
    /// live on a mesh. Selection indices mean this mesh.
    fn edit_mesh(&self) -> Option<(ObjectId, EditMesh)> {
        if self.mode != Mode::Edit {
            return None;
        }
        let id = self.selected_mesh()?;
        let object = self.scene.get(id)?;
        Some((id, object.base_mesh()?))
    }

    fn set_select_mode(&mut self, mode: SelectMode) {
        if mode == self.select_mode {
            return;
        }
        if let Some((_, mesh)) = self.edit_mesh() {
            self.edit_selection =
                convert_selection(&mesh, &self.edit_selection, self.select_mode, mode);
        }
        self.select_mode = mode;
        self.touch_selection();
        self.status = format!(
            "{} — tap to select, tap again to deselect",
            self.selection_status()
        );
    }

    fn select_all_elements(&mut self) {
        let Some((_, mesh)) = self.edit_mesh() else {
            return;
        };
        self.edit_selection.clear();
        match self.select_mode {
            SelectMode::Vertex => {
                self.edit_selection.vertices = (0..mesh.vertices.len() as u32).collect();
            }
            SelectMode::Edge => {
                self.edit_selection.edges = mesh.edges().into_iter().collect();
            }
            SelectMode::Face => {
                self.edit_selection.faces = (0..mesh.faces.len() as u32).collect();
            }
        }
        self.touch_selection();
        self.status = self.selection_status();
    }

    fn select_no_elements(&mut self) {
        self.edit_selection.clear();
        self.touch_selection();
        self.status = self.selection_status();
    }

    /// True when a clean viewport tap should pick: object tools
    /// that select, and every edit tool (operators are rail
    /// actions, so a tap always means selection in edit mode).
    /// Sculpt taps are dabs, never picks.
    pub fn tap_picks(&self) -> bool {
        match self.mode {
            Mode::Object => matches!(
                self.tool,
                Tool::Select | Tool::Move | Tool::Rotate | Tool::Scale
            ),
            Mode::Edit => true,
            Mode::Sculpt => false,
            Mode::Paint => false,
            Mode::Rig => true,
        }
    }

    /// Tap selection in edit mode: nearest element of the active
    /// kind within a thumb threshold toggles in or out of the
    /// selection. Faces pick by ray-triangle against the base
    /// mesh; vertices and edges by screen distance, occluded by
    /// the face under the tap so back-side elements do not win
    /// over the surface in front of them. An empty tap changes
    /// nothing (None in the bottom strip clears).
    pub fn edit_tap(&mut self, pos: Pos2) {
        if self.curve_edit_active() {
            self.curve_tap(pos);
            return;
        }
        let Some((id, mesh)) = self.edit_mesh() else {
            return;
        };
        if !self.scene.effectively_visible(id) {
            self.status = "Object is hidden — show it to select its mesh".to_string();
            return;
        }
        let rect = self.viewport_rect;
        if rect.width() < 1.0 || rect.height() < 1.0 {
            return;
        }
        let model = self.scene.world_matrix(id);
        let ndc_x = (pos.x - rect.left()) / rect.width() * 2.0 - 1.0;
        let ndc_y = 1.0 - (pos.y - rect.top()) / rect.height() * 2.0;
        let ray = self
            .view_camera()
            .ray(ndc_x, ndc_y, rect.width() / rect.height());
        let inverse = model.inverse();
        let local_origin = inverse.transform_point3(ray.origin);
        let local_dir = inverse.transform_vector3(ray.dir);
        let face_hit = pick_face(&mesh, local_origin, local_dir);
        // Eye distance of the surface under the tap, for
        // occluding vertex/edge candidates behind it.
        let eye = self.view_camera().eye;
        let hit_eye_distance =
            face_hit.map(|(_, point)| (model.transform_point3(point) - eye).length());
        let occluded = |world: Vec3, belongs_to_hit: bool| -> bool {
            match hit_eye_distance {
                Some(hit) => !belongs_to_hit && (world - eye).length() > hit + 0.05,
                None => false,
            }
        };

        match self.select_mode {
            SelectMode::Face => {
                if let Some((face, _)) = face_hit {
                    toggle(&mut self.edit_selection.faces, face);
                    self.touch_selection();
                    self.status = self.selection_status();
                }
            }
            SelectMode::Vertex => {
                let hit_face: BTreeSet<u32> = face_hit
                    .map(|(face, _)| mesh.faces[face as usize].iter().copied().collect())
                    .unwrap_or_default();
                let mut candidates: Vec<(u32, Pos2)> = Vec::new();
                for (index, vertex) in mesh.vertices.iter().enumerate() {
                    let world = model.transform_point3(*vertex);
                    if occluded(world, hit_face.contains(&(index as u32))) {
                        continue;
                    }
                    if let Some(screen) = self.project_to_screen(world) {
                        candidates.push((index as u32, screen));
                    }
                }
                if let Some(vertex) = nearest_candidate(&candidates, pos, 36.0) {
                    toggle(&mut self.edit_selection.vertices, vertex);
                    self.touch_selection();
                    self.status = self.selection_status();
                }
            }
            SelectMode::Edge => {
                let hit_edges: BTreeSet<(u32, u32)> = face_hit
                    .map(|(face, _)| {
                        let corners = &mesh.faces[face as usize];
                        (0..corners.len())
                            .map(|i| {
                                let a = corners[i];
                                let b = corners[(i + 1) % corners.len()];
                                (a.min(b), a.max(b))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let mut candidates: Vec<((u32, u32), Pos2, Pos2)> = Vec::new();
                for edge in mesh.edges() {
                    let a = model.transform_point3(mesh.vertices[edge.0 as usize]);
                    let b = model.transform_point3(mesh.vertices[edge.1 as usize]);
                    if occluded((a + b) * 0.5, hit_edges.contains(&edge)) {
                        continue;
                    }
                    if let (Some(screen_a), Some(screen_b)) =
                        (self.project_to_screen(a), self.project_to_screen(b))
                    {
                        candidates.push((edge, screen_a, screen_b));
                    }
                }
                if let Some(edge) = nearest_edge_candidate(&candidates, pos, 32.0) {
                    toggle(&mut self.edit_selection.edges, edge);
                    self.touch_selection();
                    self.status = self.selection_status();
                }
            }
        }
    }

    /// Box select is live while its toggle is on in edit mode
    /// with the Select tool; the app routes drags here instead
    /// of orbiting.
    pub fn box_select_active(&self) -> bool {
        self.mode == Mode::Edit
            && !self.curve_edit_active()
            && self.box_select
            && self.edit_tool == EditTool::Select
    }

    pub fn box_begin(&mut self, pos: Pos2) {
        self.box_drag = Some((pos, pos));
    }

    pub fn box_drag_to(&mut self, pos: Pos2) {
        if let Some((_, current)) = &mut self.box_drag {
            *current = pos;
        }
    }

    pub fn box_cancel(&mut self) {
        self.box_drag = None;
    }

    /// Ends a box drag: elements whose projection falls inside
    /// the rectangle become the selection (replacing it; box
    /// select sees through the mesh, unlike tap). Vertices
    /// project directly, edges by midpoint, faces by centroid.
    pub fn box_end(&mut self, pos: Pos2) {
        let Some((start, _)) = self.box_drag.take() else {
            return;
        };
        let rect = Rect::from_two_pos(start, pos);
        let Some((id, mesh)) = self.edit_mesh() else {
            return;
        };
        if !self.scene.effectively_visible(id) {
            self.status = "Object is hidden — show it to select its mesh".to_string();
            return;
        }
        let model = self.scene.world_matrix(id);
        let inside = |local: Vec3| -> bool {
            self.project_to_screen(model.transform_point3(local))
                .is_some_and(|screen| rect.contains(screen))
        };
        // Collect first: the projection closure borrows self.
        let mut picked = EditSelection::default();
        match self.select_mode {
            SelectMode::Vertex => {
                for (index, vertex) in mesh.vertices.iter().enumerate() {
                    if inside(*vertex) {
                        picked.vertices.insert(index as u32);
                    }
                }
            }
            SelectMode::Edge => {
                for edge in mesh.edges() {
                    let mid =
                        (mesh.vertices[edge.0 as usize] + mesh.vertices[edge.1 as usize]) * 0.5;
                    if inside(mid) {
                        picked.edges.insert(edge);
                    }
                }
            }
            SelectMode::Face => {
                for face in 0..mesh.faces.len() {
                    if inside(mesh.face_centroid(face)) {
                        picked.faces.insert(face as u32);
                    }
                }
            }
        }
        self.edit_selection = picked;
        self.touch_selection();
        self.status = self.selection_status();
    }

    /// Runs a mesh operator from the rail with its default
    /// parameter. One history entry; a rejected operator leaves
    /// the mesh untouched and says why in the status line. The
    /// redoable operators open the redo panel for the number.
    fn run_op(&mut self, kind: OpKind) {
        self.commit_pending_edits();
        let Some((id, mesh)) = self.edit_mesh() else {
            return;
        };
        // Honest pre-checks with a hint, before touching history.
        let hint = match kind {
            OpKind::Extrude | OpKind::Inset => {
                if derived_faces(&mesh, &self.edit_selection, self.select_mode).is_empty() {
                    Some("Select faces first (Face mode, or every corner of a face)")
                } else {
                    None
                }
            }
            OpKind::Bevel => {
                if derived_edges(&mesh, &self.edit_selection, self.select_mode).is_empty() {
                    Some("Select edges first (Edge mode)")
                } else {
                    None
                }
            }
            OpKind::LoopCut => {
                if derived_edges(&mesh, &self.edit_selection, self.select_mode).len() != 1 {
                    Some("Loop Cut needs exactly one selected edge (Edge mode)")
                } else {
                    None
                }
            }
            OpKind::Merge => {
                if derived_vertices(&mesh, &self.edit_selection, self.select_mode).len() < 2 {
                    Some("Merge needs at least two selected vertices")
                } else {
                    None
                }
            }
            OpKind::Fill => {
                if fill_edges(&mesh, &self.edit_selection, self.select_mode).len() < 3 {
                    Some("Fill needs a selected edge loop (Edge mode)")
                } else {
                    None
                }
            }
            OpKind::Delete => {
                if self.edit_selection.count(self.select_mode) == 0 {
                    Some("Nothing selected to delete")
                } else {
                    None
                }
            }
        };
        if let Some(hint) = hint {
            self.status = hint.to_string();
            return;
        }
        let before = self.scene.clone();
        let selection_before = self.edit_selection.clone();
        let mode_before = self.select_mode;
        let value = kind.default_value();
        let cuts = 1;
        let result = {
            let Some(mesh) = self.scene.ensure_editable(id) else {
                return;
            };
            run_op_on_mesh(mesh, kind, value, cuts, &selection_before, mode_before)
        };
        match result {
            Err(error) => {
                self.status = format!("{} failed: {error}", kind.label());
            }
            Ok(outcome) => {
                let label = match kind {
                    OpKind::Delete => {
                        format!("Delete {}", mode_before.label())
                    }
                    OpKind::Merge => "Merge at center".to_string(),
                    _ => kind.label().to_string(),
                };
                self.record(&label, before.clone());
                let outcome_note = outcome.describe(kind);
                self.apply_op_outcome(outcome);
                let intersect = self.intersection_warning(id, kind);
                if kind.redoable() {
                    self.op_redo = Some(OpRedo {
                        id,
                        kind,
                        value,
                        cuts,
                        last_good_value: value,
                        last_good_cuts: cuts,
                        base_scene: before,
                        selection: selection_before,
                        select_mode: mode_before,
                    });
                    self.status = format!("{outcome_note} — adjust the number in the redo panel");
                } else {
                    self.status = outcome_note;
                }
                if let Some(warning) = intersect {
                    self.status = format!("{} · {warning}", self.status);
                }
            }
        }
    }

    /// Bounded self-intersection check after operators that
    /// move geometry. Warns, never blocks (desktop editors do not
    /// block either); the check itself skips large meshes.
    fn intersection_warning(&self, id: ObjectId, kind: OpKind) -> Option<&'static str> {
        if !matches!(kind, OpKind::Extrude | OpKind::Inset | OpKind::Bevel) {
            return None;
        }
        let mesh = self.scene.get(id)?.base_mesh()?;
        // All faces: extrude walls pierce, not the cap itself.
        let focus: Vec<u32> = (0..mesh.faces.len() as u32).collect();
        if mesh.faces_intersect(&focus) {
            Some("Faces intersect — undo if unintended")
        } else {
            None
        }
    }

    fn apply_op_outcome(&mut self, outcome: OpOutcome) {
        self.edit_selection.clear();
        match outcome {
            OpOutcome::Faces(faces) => {
                self.select_mode = SelectMode::Face;
                self.edit_selection.faces = faces.into_iter().collect();
            }
            OpOutcome::Vertices(vertices) => {
                self.select_mode = SelectMode::Vertex;
                self.edit_selection.vertices = vertices.into_iter().collect();
            }
            OpOutcome::Cleared => {}
        }
        self.touch_selection();
    }

    /// Amends the last operator with the redo panel's number:
    /// re-runs it from the pre-op snapshot and rewrites the
    /// history entry's after-state, so one undo still leaves
    /// the whole operator. A rejected number restores the last
    /// good mesh and panel value and says why.
    fn apply_op_redo(&mut self) {
        let Some(panel) = &self.op_redo else {
            return;
        };
        let (id, kind, value, cuts) = (panel.id, panel.kind, panel.value, panel.cuts);
        let base = panel.base_scene.clone();
        let selection = panel.selection.clone();
        let select_mode = panel.select_mode;
        let good_scene = self.scene.clone();
        let good_selection = self.edit_selection.clone();
        let good_mode = self.select_mode;
        self.scene = base;
        let result = {
            let Some(mesh) = self.scene.ensure_editable(id) else {
                self.scene = good_scene;
                return;
            };
            run_op_on_mesh(mesh, kind, value, cuts, &selection, select_mode)
        };
        match result {
            Err(error) => {
                self.scene = good_scene;
                self.edit_selection = good_selection;
                self.select_mode = good_mode;
                if let Some(panel) = &mut self.op_redo {
                    panel.value = panel.last_good_value;
                    panel.cuts = panel.last_good_cuts;
                }
                self.status = format!("{} failed: {error}", kind.label());
            }
            Ok(outcome) => {
                let after = self.scene.clone();
                self.history.amend_last_after(after);
                self.revision += 1;
                self.unsaved = true;
                self.mark_dirty();
                self.apply_op_outcome(outcome);
                if let Some(panel) = &mut self.op_redo {
                    panel.last_good_value = value;
                    panel.last_good_cuts = cuts;
                }
            }
        }
    }

    // -- modifiers -------------------------------------------------

    fn add_modifier(&mut self, modifier: Modifier) {
        self.commit_pending_edits();
        let Some(id) = self.selected_geometry() else {
            self.status = "Select a mesh object to add a modifier".to_string();
            return;
        };
        let count = self.scene.get(id).map(|o| o.modifiers.len()).unwrap_or(0);
        if count >= 16 {
            self.status = "Modifier limit reached (16 per object)".to_string();
            return;
        }
        let label = format!("Add {} modifier", modifier.kind.label());
        self.mutate(&label, |scene| {
            if let Some(object) = scene.get_mut(id) {
                object.modifiers.push(modifier);
            }
        });
        self.status = self.modifier_status(id, &label);
    }

    /// Status after a modifier change: the action, or the
    /// evaluation error when the stack does not evaluate (the
    /// viewport shows the base mesh until it does).
    fn modifier_status(&self, id: ObjectId, action: &str) -> String {
        // Never evaluate here: this runs on every modifier
        // slider frame, and frame_scene evaluates the stack
        // again for the viewport — evaluating twice per frame
        // halved FPS on heavy stacks (6-7 FPS in kaizen's
        // screenshots). The Mods panel reads the error from
        // the evaluated cache after the next frame builds it.
        match self.eval_cache.get(&id).and_then(|c| c.error.as_deref()) {
            Some(error)
                if self
                    .eval_cache
                    .get(&id)
                    .is_some_and(|c| c.revision == self.revision) =>
            {
                format!("{action} — does not evaluate: {error}")
            }
            _ => format!("{action} done"),
        }
    }

    fn remove_modifier(&mut self, index: usize) {
        self.commit_pending_edits();
        let Some(id) = self.selected_geometry() else {
            return;
        };
        let Some(label) = self
            .scene
            .get(id)
            .and_then(|o| o.modifiers.get(index))
            .map(|m| format!("Remove {} modifier", m.kind.label()))
        else {
            return;
        };
        self.mutate(&label, |scene| {
            if let Some(object) = scene.get_mut(id) {
                if index < object.modifiers.len() {
                    object.modifiers.remove(index);
                }
            }
        });
        self.status = self.modifier_status(id, &label);
    }

    fn move_modifier(&mut self, index: usize, delta: isize) {
        self.commit_pending_edits();
        let Some(id) = self.selected_geometry() else {
            return;
        };
        let len = self.scene.get(id).map(|o| o.modifiers.len()).unwrap_or(0);
        let target = index as isize + delta;
        if target < 0 || target as usize >= len {
            return;
        }
        let target = target as usize;
        self.mutate("Reorder modifiers", |scene| {
            if let Some(object) = scene.get_mut(id) {
                object.modifiers.swap(index, target);
            }
        });
        self.status = self.modifier_status(id, "Reorder modifiers");
    }

    fn toggle_modifier(&mut self, index: usize) {
        self.commit_pending_edits();
        let Some(id) = self.selected_geometry() else {
            return;
        };
        let Some((label, enabled)) = self
            .scene
            .get(id)
            .and_then(|o| o.modifiers.get(index))
            .map(|m| (m.kind.label(), m.enabled))
        else {
            return;
        };
        let action = format!(
            "{} {label} modifier",
            if enabled { "Disable" } else { "Enable" }
        );
        self.mutate(&action, |scene| {
            if let Some(modifier) = scene.get_mut(id).and_then(|o| o.modifiers.get_mut(index)) {
                modifier.enabled = !modifier.enabled;
            }
        });
        self.status = self.modifier_status(id, &action);
    }

    /// Bakes the whole stack into the edited mesh, undoable.
    fn apply_modifiers(&mut self) {
        self.commit_pending_edits();
        let Some(id) = self.selected_geometry() else {
            return;
        };
        if self.scene.get(id).is_none_or(|o| o.modifiers.is_empty()) {
            self.status = "No modifiers to apply".to_string();
            return;
        }
        let was_curve_or_text = self
            .scene
            .get(id)
            .is_some_and(|o| o.is_curve() || o.is_text());
        let before = self.scene.clone();
        match self.scene.apply_modifiers(id) {
            Ok(true) => {
                self.record("Apply modifiers", before);
                if was_curve_or_text {
                    self.curve_point = None;
                    self.curve_handle = None;
                    if self.mode == Mode::Edit {
                        self.mode = Mode::Object;
                        self.tool = Tool::Select;
                    }
                }
                if self.mode == Mode::Edit {
                    // Baked indices are new; the old selection
                    // would point at unrelated elements.
                    self.edit_selection.clear();
                    self.touch_selection();
                }
                self.status = if was_curve_or_text {
                    "Modifiers applied — converted to mesh".to_string()
                } else {
                    "Modifiers applied — baked into the mesh".to_string()
                };
                if self.mode == Mode::Sculpt {
                    // The baked mesh is what sculpting touches
                    // now; its density may have crossed the
                    // coarse hint or the cap either way.
                    if let Some(hint) = sculpt_density_hint(self.sculpt_vertex_count().unwrap_or(0))
                    {
                        self.status = hint;
                    }
                }
            }
            Ok(false) => self.status = "No modifiers to apply".to_string(),
            Err(error) => {
                self.status = format!("Apply failed: {error}");
            }
        }
    }

    // -- frame scene / evaluated cache -----------------------------

    fn fresh_buffer_key(&mut self) -> u64 {
        let key = self.next_buffer_key;
        self.next_buffer_key += 1;
        key
    }

    /// Builds this frame's draw list. Pristine primitives draw
    /// from shared buffers; edited/modified objects draw their
    /// evaluated mesh from the revision-keyed cache (the base
    /// cage for the object being edited, with its selection
    /// overlay). Unchanged objects are never re-evaluated.
    pub fn frame_scene(&mut self) -> FrameScene {
        self.frame_scene_at(self.preview_frame())
    }

    fn frame_scene_at(&mut self, frame: Option<f32>) -> FrameScene {
        // Edit and Sculpt both draw the base cage (what the
        // tools touch) with the modifier result ghosting
        // behind it; only Edit adds the selection overlay.
        // Object mode with the timeline open draws the
        // evaluated pose at the current frame.
        let edit_id = if matches!(self.mode, Mode::Edit | Mode::Sculpt | Mode::Paint) {
            self.selected_mesh()
        } else {
            None
        };
        let visible = self.scene.visible_mesh_world_matrices_at(frame);
        let live: BTreeSet<ObjectId> = self.scene.objects().iter().map(|o| o.id).collect();
        self.eval_cache.retain(|id, _| live.contains(id));
        let mut objects = Vec::with_capacity(visible.len());
        for (id, kind, model) in visible {
            let Some(object) = self.scene.get(id) else {
                continue;
            };
            let cage = edit_id == Some(id);
            let material_slots = object.material_slots.clone();
            let overlay_stamp = if self.weight_overlay
                && self.scene.selected == Some(id)
                && self.selected_bone.is_some()
                && !object.has_active_modifiers()
                && !object.has_geometry_nodes()
            {
                self.selected_bone
                    .map(|bone| bone.0 as u64 + 1)
                    .unwrap_or(0)
            } else {
                0
            };
            let frame_bits = if !cage && object.has_deformation() {
                frame.map(|frame| frame.to_bits())
            } else {
                None
            };
            let needs_dynamic = cage
                || kind.is_none()
                || object.is_edited()
                || object.has_active_modifiers()
                || object.has_geometry_nodes()
                || object.has_paint_data()
                || object.has_deformation()
                || overlay_stamp != 0;
            if !needs_dynamic {
                self.eval_cache.remove(&id);
                objects.push(DrawObject {
                    kind,
                    model,
                    selected: self.scene.selected == Some(id),
                    outline: self.scene.selected == Some(id),
                    mesh: None,
                    local_center: Vec3::ZERO,
                    half_extents: kind
                        .map(|kind| kind.half_extents())
                        .unwrap_or(Vec3::splat(0.5)),
                    overlay: None,
                    ghost: None,
                    material_slots,
                });
                continue;
            }
            let edges_wanted =
                self.scene.selected == Some(id) || self.shading == Shading::Wireframe;
            self.reuse_unchanged_mesh(id, cage, overlay_stamp);
            let stale = self.eval_cache.get(&id).is_none_or(|cached| {
                cached.revision != self.revision
                    || cached.edit_cage != cage
                    || cached.frame_bits != frame_bits
                    || cached.overlay_stamp != overlay_stamp
                    // Built edges stay on deselect: dropping
                    // them would rebuild the whole mesh.
                    || (edges_wanted && !cached.edges_wanted)
            });
            if stale {
                let entry =
                    self.build_cached_mesh(id, kind, cage, frame, overlay_stamp, edges_wanted);
                self.eval_cache.insert(id, entry);
            }
            let cached = self.eval_cache.get(&id).expect("just built");
            let mesh = if cached.dynamic {
                Some(DynamicMesh {
                    key: cached.key,
                    data: cached.data.clone(),
                    edges: cached.edges.clone(),
                    colors: cached.colors.clone(),
                })
            } else {
                None
            };
            let (local_center, half_extents) = (cached.center, cached.half);
            let ghost_data = (cached.ghost_key, cached.ghost_edges.clone());
            let overlay = if cage && self.mode == Mode::Edit {
                Some(self.edit_overlay(id))
            } else {
                None
            };
            let ghost = if cage && !ghost_data.1.is_empty() {
                Some(DynamicMesh {
                    key: ghost_data.0,
                    data: Arc::new(MeshData::default()),
                    edges: ghost_data.1,
                    colors: None,
                })
            } else {
                None
            };
            objects.push(DrawObject {
                kind,
                model,
                selected: self.scene.selected == Some(id),
                // Solid sculpt cage reads as clean clay, with
                // no outline. Wire looks the same in every mode.
                outline: self.scene.selected == Some(id)
                    && !(cage
                        && matches!(self.mode, Mode::Sculpt | Mode::Paint)
                        && self.shading == Shading::Solid),
                mesh,
                local_center,
                half_extents,
                overlay,
                ghost,
                material_slots,
            });
        }
        FrameScene {
            objects,
            materials: self
                .scene
                .materials()
                .iter()
                .map(RenderMaterial::from)
                .collect(),
            lights: self.render_lights_at(frame),
            shading: self.shading,
            shadow_map_size: self.quality.shadow_map_size(),
            show_grid: true,
            interaction_drag: self.gizmo_drag.is_some()
                || self.sculpt_drag.is_some()
                || self.paint_active(),
        }
    }

    /// Effectively-visible lights in scene order, world space.
    /// The renderer shades with the first MAX_LIGHTS and gives
    /// shadow maps to the first MAX_SHADOW_LIGHTS casters.
    fn render_lights_at(&self, frame: Option<f32>) -> Vec<RenderLight> {
        let mut lights = Vec::new();
        for object in self.scene.objects() {
            let (Some(kind), Some(light)) = (object.light_kind(), object.light) else {
                continue;
            };
            if !self.scene.effectively_visible(object.id) {
                continue;
            }
            let Some((position, direction)) = self.scene.light_world_at(object.id, frame) else {
                continue;
            };
            lights.push(RenderLight {
                kind,
                position,
                direction,
                color: light.color,
                strength: light.strength,
                radius: light.radius,
                cone_deg: light.cone_deg,
                cast_shadow: light.cast_shadow,
            });
        }
        lights
    }

    /// Scene for a Render PNG / thumbnail: same materials and
    /// lights, solid shading, no grid, selection, overlay or
    /// ghost, posed at the current timeline frame. The camera
    /// is `render_view_camera` (selected/first camera object,
    /// else viewport); the app loop pairs the two.
    pub fn render_frame_scene(&mut self, quality: Quality) -> FrameScene {
        let frame = if matches!(self.mode, Mode::Object | Mode::Rig) {
            Some(self.current_frame)
        } else {
            None
        };
        let mut scene = self.frame_scene_at(frame);
        scene.interaction_drag = false;
        scene.shading = Shading::Solid;
        scene.show_grid = false;
        scene.shadow_map_size = quality.shadow_map_size();
        for object in &mut scene.objects {
            object.selected = false;
            // Editor highlights must not bake into the image.
            object.outline = false;
            object.overlay = None;
            object.ghost = None;
        }
        scene
    }

    /// App loop: take a pending render job, if any.
    pub fn take_render_request(&mut self) -> Option<RenderRequest> {
        self.render_request.take()
    }

    /// App loop: hand back the rendered PNG (or error). Saves
    /// through the same Downloads route as exports.
    pub fn finish_render(&mut self, result: Result<Vec<u8>, String>) {
        match result {
            Ok(png) => {
                let stem = format!("{}-render", file_stem(&self.project_name));
                let file_name = self.unique_export_name(&stem, "png");
                match crate::downloads::save_export(&file_name, &png, "image/png") {
                    Ok(location) => {
                        self.exported_names.push(file_name);
                        self.status = format!("Rendered to {location}");
                    }
                    Err(error) => self.status = format!("Render save failed: {error}"),
                }
            }
            Err(error) => self.status = format!("Render failed: {error}"),
        }
    }

    /// A revision bump only says that something in the scene
    /// changed. When this object's geometry inputs did not (a
    /// move, a light edit, another object), keep its buffers
    /// instead of rebuilding them.
    fn reuse_unchanged_mesh(&mut self, id: ObjectId, cage: bool, overlay_stamp: u64) {
        let (Some(object), Some(cached)) = (self.scene.get(id), self.eval_cache.get_mut(&id))
        else {
            return;
        };
        if !cage
            && !cached.edit_cage
            && overlay_stamp == 0
            && cached.revision != self.revision
            && cached
                .source
                .as_ref()
                .is_some_and(|source| source.matches(object))
        {
            cached.revision = self.revision;
        }
    }

    fn build_cached_mesh(
        &mut self,
        id: ObjectId,
        kind: Option<PrimitiveKind>,
        cage: bool,
        frame: Option<f32>,
        overlay_stamp: u64,
        edges_wanted: bool,
    ) -> CachedMesh {
        let buffer_key = self.fresh_buffer_key();
        let ghost_buffer_key = self.fresh_buffer_key();
        let object = self.scene.get(id).expect("visible mesh exists");
        let (mesh, error, dynamic) = if cage {
            // Edit mode draws the base cage selection indices
            // refer to; modifiers ghost behind it (see below).
            (
                object
                    .base_mesh()
                    .unwrap_or_else(|| kind.map(EditMesh::from_primitive).unwrap_or_default()),
                None,
                true,
            )
        } else {
            // Deformation order (core): shape keys, skinning,
            // then modifiers. Non-deformed meshes keep the
            // plain evaluated path.
            let evaluated = if object.has_deformation() {
                self.scene.deformed_mesh_at(id, frame)
            } else {
                object.evaluated_mesh()
            };
            match evaluated {
                Some(Ok(mesh)) => (mesh, None, true),
                Some(Err(error)) => {
                    if object.is_edited()
                        || kind.is_none()
                        || object.has_geometry_nodes()
                        || object.has_paint_data()
                    {
                        (
                            object.base_mesh().unwrap_or_default(),
                            Some(error.to_string()),
                            true,
                        )
                    } else {
                        // Pristine + broken stack: keep the smooth
                        // shared primitive, report in the panels.
                        (EditMesh::default(), Some(error.to_string()), false)
                    }
                }
                None => (EditMesh::default(), None, false),
            }
        };
        let (center, half) = mesh
            .center_half_extents()
            .map(|(center, half)| (center, half.max(Vec3::splat(0.01))))
            .unwrap_or((
                Vec3::ZERO,
                kind.map(|kind| kind.half_extents())
                    .unwrap_or(Vec3::splat(0.5)),
            ));
        let topology_hash = topology_hash(&mesh);
        let (edge_indices, edges): EdgeLines = if edges_wanted {
            let indices: Arc<Vec<(u32, u32)>> = match self.eval_cache.get(&id) {
                Some(previous)
                    if previous.edit_cage == cage
                        && previous.topology_hash == topology_hash
                        && !previous.edge_indices.is_empty() =>
                {
                    previous.edge_indices.clone()
                }
                _ => Arc::new(mesh.edges()),
            };
            let lines = indices
                .iter()
                .map(|&(a, b)| (mesh.vertices[a as usize], mesh.vertices[b as usize]))
                .collect();
            (indices, lines)
        } else {
            (Arc::new(Vec::new()), Vec::new())
        };
        // Ghost preview: evaluated edges behind the cage, built
        // once per revision with the cage, never per frame.
        let ghost_edges: Vec<(Vec3, Vec3)> = if cage
            && self.preview_modifiers_edit
            && (object.has_active_modifiers()
                || object.has_geometry_nodes()
                || object.has_deformation())
        {
            match self.scene.deformed_mesh_at(id, None) {
                Some(Ok(evaluated)) => evaluated
                    .edges()
                    .iter()
                    .map(|&(a, b)| {
                        (
                            evaluated.vertices[a as usize],
                            evaluated.vertices[b as usize],
                        )
                    })
                    .collect(),
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };
        CachedMesh {
            source: (!cage && !object.has_deformation()).then(|| GeometrySource::of(object)),
            revision: self.revision,
            edit_cage: cage,
            key: buffer_key,
            data: Arc::new(mesh.to_mesh_data_smooth_by_angle(50.0)),
            edges: Arc::new(edges),
            edge_indices,
            topology_hash,
            center,
            half,
            vertex_count: mesh.vertices.len(),
            face_count: mesh.faces.len(),
            error,
            dynamic,
            ghost_edges: Arc::new(ghost_edges),
            ghost_key: ghost_buffer_key,
            frame_bits: if !cage && object.has_deformation() {
                frame.map(|frame| frame.to_bits())
            } else {
                None
            },
            overlay_stamp,
            edges_wanted,
            colors: self.weight_overlay_colors(id, &mesh, overlay_stamp),
        }
    }

    /// Per-corner weight colors for the overlay, in the same
    /// face-corner order `to_mesh_data` emits. Only for the
    /// base topology (no active modifiers); the panel says so.
    fn weight_overlay_colors(
        &self,
        id: ObjectId,
        mesh: &EditMesh,
        overlay_stamp: u64,
    ) -> Option<Arc<Vec<[f32; 3]>>> {
        if overlay_stamp == 0 {
            return None;
        }
        let bone = self.selected_bone?;
        let object = self.scene.get(id)?;
        let group = object
            .vertex_groups
            .iter()
            .find(|group| group.bone == Some(bone))?;
        let mut colors = Vec::new();
        for face in &mesh.faces {
            for &vertex in face {
                let weight = group.weights.get(vertex as usize).copied().unwrap_or(0.0);
                colors.push(weight_color(weight));
            }
        }
        Some(Arc::new(colors))
    }

    /// Selection overlay for the edited object, cached by
    /// (revision, selection version, select mode, object).
    fn edit_overlay(&mut self, id: ObjectId) -> EditOverlay {
        let stamp = (self.revision, self.selection_version, self.select_mode, id);
        if let Some(cached) = &self.overlay_cache {
            if cached.stamp == stamp {
                return cached.overlay.clone();
            }
        }
        let mesh = self
            .scene
            .get(id)
            .and_then(|o| o.base_mesh())
            .unwrap_or_default();
        let key = self.fresh_buffer_key();
        let overlay = build_overlay(&mesh, &self.edit_selection, self.select_mode, key);
        self.overlay_cache = Some(CachedOverlay {
            stamp,
            overlay: overlay.clone(),
        });
        overlay
    }

    /// Modifier evaluation error for the panels, from the cache
    /// the frame loop maintains. None until the first frame
    /// after a change builds the entry.
    fn evaluated_error(&self, id: ObjectId) -> Option<&str> {
        self.eval_cache.get(&id).and_then(|c| c.error.as_deref())
    }

    /// Closest pinch/wheel zoom may bring the eye to the orbit
    /// target: outside the selected object's bounding sphere
    /// (world AABB diagonal) plus a margin, so zooming in never
    /// enters the selected object. Nothing selected keeps the
    /// camera's global 1.2 floor.
    pub fn min_camera_distance(&self) -> f32 {
        let Some(id) = self.scene.selected else {
            return forge_core::min_distance_outside(self.camera.target, self.camera.target, 0.0);
        };
        // Runs every frame. `world_aabb` re-evaluates an edited
        // mesh (a full copy of it), so use the bounds the frame
        // cache already holds.
        let bounds = match self.eval_cache.get(&id) {
            Some(cached) if cached.dynamic => {
                let model = self.scene.world_matrix(id);
                let (_, half) = forge_core::scene::world_aabb_from_model(model, cached.half);
                Some((model.transform_point3(cached.center), half))
            }
            _ => self.scene.world_aabb(id),
        };
        match bounds {
            Some((center, half)) => {
                forge_core::min_distance_outside(self.camera.target, center, half.length())
            }
            None => forge_core::min_distance_outside(self.camera.target, self.camera.target, 0.0),
        }
    }

    /// Sets the viewport quality tier and persists it in app
    /// storage. A failed write still applies for this run and
    /// says so in the status line.
    fn set_quality(&mut self, quality: Quality) {
        self.quality = quality;
        match &self.data_dir {
            Some(dir) => match crate::quality::save_quality(dir, quality) {
                Ok(()) => self.status = format!("Viewport quality: {}", quality.label()),
                Err(_) => {
                    self.status = format!(
                        "Viewport quality: {} (not saved, resets on restart)",
                        quality.label()
                    )
                }
            },
            None => self.status = format!("Viewport quality: {}", quality.label()),
        }
    }

    // -- materials / textures --------------------------------------

    /// Pending-snapshot bookkeeping shared by the Mat and light
    /// editors: `frame_before` is cloned before widgets mutate
    /// locals; the first change captures it, and the panel
    /// commits once the pointer/focus interaction ends.
    fn note_pending_change(&mut self, label: &str, frame_before: &Option<Scene>) {
        if self.pending_edit.is_none() {
            self.pending_edit = frame_before.clone();
            self.pending_label = label.to_string();
        }
        self.pending_edit_changed = true;
        self.revision += 1;
    }

    /// Commits a material/light pending edit when the user is
    /// no longer interacting. Called at the top of those
    /// editors each frame.
    fn commit_pending_when_idle(&mut self, interacting: bool) {
        if !interacting
            && self.pending_edit.is_some()
            && matches!(
                self.pending_label.as_str(),
                "Edit material"
                    | "Edit light"
                    | "Edit bone"
                    | "Pose bone"
                    | "Shape value"
                    | "Edit curve"
                    | "Edit text"
                    | "Edit constraint"
                    | "Edit IK"
            )
        {
            self.commit_pending_edits();
        }
    }

    fn new_material(&mut self) {
        self.commit_pending_edits();
        if self.scene.materials().len() >= 256 {
            self.status = "Material limit reached (256)".to_string();
            return;
        }
        let mut id = None;
        self.mutate("Add material", |scene| {
            id = Some(scene.add_material());
        });
        self.active_material = id;
        self.status = "Material added — pick a preset or color".to_string();
    }

    fn delete_active_material(&mut self) {
        self.commit_pending_edits();
        let Some(id) = self.active_material_id() else {
            return;
        };
        let name = self
            .scene
            .material(id)
            .map(|m| m.name.clone())
            .unwrap_or_default();
        if self.scene.materials().len() <= 1 {
            self.status = "The last material cannot be deleted".to_string();
            return;
        }
        let uses = self.scene.material_use_count(id);
        if uses > 0 {
            self.status = format!(
                "{name} is used by {uses} slot{} — reassign those slots first",
                if uses == 1 { "" } else { "s" }
            );
            return;
        }
        self.mutate(&format!("Delete material {name}"), |scene| {
            scene.remove_material(id);
        });
        self.active_material = None;
        self.status = format!("Deleted material {name}");
    }

    fn add_slot(&mut self) {
        self.commit_pending_edits();
        let Some(mesh_id) = self.selected_geometry() else {
            self.status = "Select a mesh, curve or text first, then add a slot".to_string();
            return;
        };
        let Some(material_id) = self.active_material_id() else {
            return;
        };
        let slots = self
            .scene
            .get(mesh_id)
            .map(|o| o.material_slots.len())
            .unwrap_or(0);
        if slots >= forge_core::MAX_MATERIAL_SLOTS {
            self.status = format!("Slot limit reached ({})", forge_core::MAX_MATERIAL_SLOTS);
            return;
        }
        let mut added = false;
        self.mutate("Add material slot", |scene| {
            added = scene.add_material_slot(mesh_id, material_id).is_some();
        });
        if added {
            self.active_slot = slots;
            self.status = format!("Slot {} added", slots + 1);
        }
    }

    fn remove_active_slot(&mut self) {
        self.commit_pending_edits();
        let Some(mesh_id) = self.selected_geometry() else {
            self.status = "Select a mesh, curve or text first".to_string();
            return;
        };
        let slots = self
            .scene
            .get(mesh_id)
            .map(|o| o.material_slots.len())
            .unwrap_or(0);
        if slots <= 1 {
            self.status = "An object keeps at least one material slot".to_string();
            return;
        }
        let slot = self.active_slot.min(slots - 1);
        let mut removed = false;
        self.mutate("Remove material slot", |scene| {
            removed = scene.remove_material_slot(mesh_id, slot);
        });
        if removed {
            self.active_slot = slot.saturating_sub(1);
            self.status = format!("Slot {} removed — its faces moved to slot 1", slot + 1);
        }
    }

    fn use_material_in_active_slot(&mut self) {
        self.commit_pending_edits();
        let Some(mesh_id) = self.selected_geometry() else {
            self.status =
                "Select a mesh, curve or text first, then use the material in its slot".to_string();
            return;
        };
        let Some(material_id) = self.active_material_id() else {
            return;
        };
        let slots = self
            .scene
            .get(mesh_id)
            .map(|o| o.material_slots.len())
            .unwrap_or(0);
        if slots == 0 {
            return;
        }
        let slot = self.active_slot.min(slots - 1);
        self.mutate("Set slot material", |scene| {
            scene.set_slot_material(mesh_id, slot, material_id);
        });
        let name = self
            .scene
            .material(material_id)
            .map(|m| m.name.clone())
            .unwrap_or_default();
        self.status = format!("Slot {} is now {name}", slot + 1);
    }

    /// Assigns the active slot to the faces the edit selection
    /// touches (derived faces, so Vertex/Edge selections assign
    /// their containing faces and the status says how many).
    fn assign_slot_to_selection(&mut self) {
        self.commit_pending_edits();
        if self.mode != Mode::Edit {
            self.status = "Enter Edit mode and select faces, then assign the slot".to_string();
            return;
        }
        let Some((mesh_id, mesh)) = self.edit_mesh() else {
            self.status = "Select a mesh to edit first".to_string();
            return;
        };
        let faces: Vec<u32> = derived_faces(&mesh, &self.edit_selection, self.select_mode)
            .into_iter()
            .collect();
        if faces.is_empty() {
            self.status = format!(
                "Select {} first, then assign the slot",
                self.select_mode.label()
            );
            return;
        }
        let slots = self
            .scene
            .get(mesh_id)
            .map(|o| o.material_slots.len())
            .unwrap_or(0);
        if slots == 0 {
            return;
        }
        let slot = self.active_slot.min(slots - 1);
        let count = faces.len();
        let mut assigned = false;
        self.mutate("Assign face material", |scene| {
            if let Some(edit_mesh) = scene.ensure_editable(mesh_id) {
                assigned = edit_mesh.assign_face_material(&faces, slot as u16).is_ok();
            }
        });
        if assigned {
            self.status = format!(
                "Slot {} assigned to {count} face{}",
                slot + 1,
                if count == 1 { "" } else { "s" }
            );
        } else {
            self.status = "Assign failed — selection no longer matches the mesh".to_string();
        }
    }

    /// Folders the texture list reads (fallback route; the
    /// main route is the system picker, see picker.rs — scoped
    /// storage denies public Download paths). The app-specific
    /// external folder is reachable from a file manager without
    /// permissions.
    fn texture_dirs(&self) -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = Vec::new();
        if let Some(dir) = &self.data_dir {
            dirs.push(dir.join("textures"));
        }
        dirs.push(PathBuf::from("textures"));
        #[cfg(target_os = "android")]
        {
            dirs.push(PathBuf::from(
                "/storage/emulated/0/Android/data/com.ainsoft.forge/files/Download/AinForge/textures",
            ));
        }
        dirs.dedup();
        dirs
    }

    fn refresh_texture_files(&mut self, announce: bool) {
        // Create the folders we own so there is somewhere to
        // copy images into from a file manager.
        for dir in self.texture_dirs() {
            let _ = std::fs::create_dir_all(&dir);
        }
        let mut files: Vec<PathBuf> = Vec::new();
        for dir in self.texture_dirs() {
            if let Ok(entries) = std::fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    let is_image =
                        path.extension()
                            .and_then(|ext| ext.to_str())
                            .is_some_and(|ext| {
                                matches!(ext.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg")
                            });
                    if is_image && !files.contains(&path) {
                        files.push(path);
                    }
                }
            }
        }
        files.sort();
        self.texture_files = files;
        if announce {
            self.status = if self.texture_files.is_empty() {
                "No images in the app folder — tap Choose image to pick one".to_string()
            } else {
                format!(
                    "{} image{} found — tap one to use it",
                    self.texture_files.len(),
                    if self.texture_files.len() == 1 {
                        ""
                    } else {
                        "s"
                    }
                )
            };
        }
    }

    pub(crate) fn import_texture(&mut self, path: PathBuf) {
        self.commit_pending_edits();
        let Some(material_id) = self.active_material_id() else {
            return;
        };
        // Bound the read before allocating: import caps the
        // source at 32 MiB, so a bigger file is refused here
        // with the same message shape.
        match std::fs::metadata(&path) {
            Ok(meta) if meta.len() > 32 * 1024 * 1024 => {
                self.status = "Image is over 32 MiB — pick a smaller file".to_string();
                return;
            }
            Ok(_) => {}
            Err(error) => {
                self.status = format!("Cannot read {}: {error}", path.display());
                return;
            }
        }
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) => {
                self.status = format!("Cannot read {}: {error}", path.display());
                return;
            }
        };
        self.status = "Importing texture…".to_string();
        match TextureData::import(&bytes) {
            Ok(texture) => {
                if !self.scene.texture_fits(material_id, &texture) {
                    self.status =
                        "Texture budget full. Remove a texture from another material first"
                            .to_string();
                    return;
                }
                let (width, height, format, size) = (
                    texture.width,
                    texture.height,
                    texture.format.label(),
                    texture.encoded.len(),
                );
                self.mutate("Set texture", |scene| {
                    if let Some(material) = scene.material_mut(material_id) {
                        material.texture = Some(texture);
                    }
                });
                let exif_note = if format == "jpeg" {
                    " JPEG rotation (EXIF) is not applied."
                } else {
                    ""
                };
                self.status = format!(
                    "Texture {width}x{height} {format}, {} KiB embedded.{exif_note}",
                    size / 1024
                );
            }
            Err(error) => self.status = format!("Texture import failed: {error}"),
        }
    }

    fn clear_texture(&mut self) {
        self.commit_pending_edits();
        let Some(material_id) = self.active_material_id() else {
            return;
        };
        self.mutate("Clear texture", |scene| {
            if let Some(material) = scene.material_mut(material_id) {
                material.texture = None;
            }
        });
        self.status = "Texture cleared".to_string();
    }

    /// Tap pick for light icons (screen space, thumb radius).
    /// Checked before mesh picking in the app loop; the gizmo
    /// press still wins because it runs on press, not tap.
    pub fn pick_light_icon(&self, pos: Pos2) -> Option<ObjectId> {
        if self.mode != Mode::Object {
            return None;
        }
        let frame = self.preview_frame();
        let mut best: Option<(ObjectId, f32)> = None;
        for object in self.scene.objects() {
            if !object.is_light() || !self.scene.effectively_visible(object.id) {
                continue;
            }
            let Some(screen) =
                self.project_to_screen(self.scene.world_location_at(object.id, frame))
            else {
                continue;
            };
            if !self.viewport_rect.contains(screen) {
                continue;
            }
            let distance = (screen - pos).length();
            if distance <= 36.0 && best.is_none_or(|(_, d)| distance < d) {
                best = Some((object.id, distance));
            }
        }
        best.map(|(id, _)| id)
    }

    /// Status suffix when the scene is near the renderable
    /// object cap, so the limit is visible before it bites.
    fn cap_warning(&self) -> Option<String> {
        let count = self.geometry_count();
        let cap = forge_render::MAX_RENDERABLE_OBJECTS;
        if count >= cap {
            Some(format!("Object limit reached ({count}/{cap})"))
        } else if cap - count <= CAP_WARN_REMAINING {
            Some(format!("{count}/{cap} objects — near the limit"))
        } else {
            None
        }
    }

    /// True, with the reason on the status line, when applying
    /// `change` would leave a scene that cannot be saved.
    fn save_limit_blocks(&mut self, change: impl FnOnce(&mut Scene)) -> bool {
        let mut trial = self.scene.clone();
        change(&mut trial);
        match forge_core::project::check_save_limits(&trial) {
            Ok(()) => false,
            Err(limit) => {
                self.status = format!("{limit} — delete some first");
                true
            }
        }
    }

    fn add_primitive(&mut self, kind: PrimitiveKind) {
        // Object actions leave edit/sculpt mode first: the
        // selection indices and brush belong to the object
        // being edited.
        if self.mode != Mode::Object {
            self.exit_edit();
        }
        self.commit_pending_edits();
        if self.geometry_count() >= forge_render::MAX_RENDERABLE_OBJECTS {
            self.status = format!(
                "Object limit reached ({}/{}) — delete something first",
                self.geometry_count(),
                forge_render::MAX_RENDERABLE_OBJECTS
            );
            return;
        }
        let label = format!("Add {}", kind.label());
        self.mutate(&label, |scene| {
            let id = scene.add_primitive(kind);
            // Spawn stepped away from the origin stack so the
            // new object is visible instead of hidden inside
            // whatever already sits there. Z is up, so the
            // offset is in X/Y and it still rests on the grid.
            let resting = scene.world_location(id);
            let spot = free_spawn_spot(scene, resting, id);
            scene.set_world_location(id, spot);
            scene.selected = Some(id);
        });
        self.show_add = false;
        if let Some(warning) = self.cap_warning() {
            self.status = warning;
        }
    }

    fn add_light(&mut self, kind: LightKind) {
        if self.mode != Mode::Object {
            self.exit_edit();
        }
        self.commit_pending_edits();
        if self.scene.lights().count() >= 64 {
            self.status = "Light limit reached (64) — delete a light first".to_string();
            return;
        }
        self.mutate(&format!("Add {} Light", kind.label()), |scene| {
            let id = scene.add_light(kind);
            scene.selected = Some(id);
        });
        self.show_add = false;
        self.status = match kind {
            LightKind::Point => "Point light added — point lights do not cast shadows".to_string(),
            LightKind::Sun => "Sun light added — rotate it to aim the shadows".to_string(),
            LightKind::Spot => "Spot light added — rotate it to aim the cone".to_string(),
        };
    }

    /// Frame the viewport evaluates at, or `None` for the
    /// authored pose. Only Object mode with the timeline open
    /// previews animation; Edit and Sculpt always work on the
    /// base transform, so a keyed object edits where it was
    /// authored, not where playback left it.
    pub fn preview_frame(&self) -> Option<f32> {
        if matches!(self.mode, Mode::Object | Mode::Rig) && self.show_timeline {
            Some(self.current_frame)
        } else {
            None
        }
    }

    /// Current frame as the integer key operations use.
    fn key_frame(&self) -> i32 {
        self.current_frame.round() as i32
    }

    /// Advance playback by `dt` seconds, looping the range.
    /// Called from the UI pass so the egui clock drives it and
    /// a repaint is requested only while playing.
    fn tick_animation(&mut self, dt: f32) {
        if !self.playing {
            return;
        }
        let animation = &self.scene.animation;
        let (start, end) = (animation.frame_start as f32, animation.frame_end as f32);
        if end <= start {
            self.current_frame = start;
            return;
        }
        self.current_frame += dt.max(0.0) * animation.fps as f32;
        if self.current_frame > end && self.timeline.play_once {
            self.current_frame = end;
            self.playing = false;
        } else if self.current_frame > end {
            // Loop: frame end+1 is frame start again.
            let span = end - start + 1.0;
            self.current_frame = start + (self.current_frame - start) % span;
        }
    }

    fn set_playing(&mut self, playing: bool) {
        self.playing = playing;
        if playing {
            // Restart from the range start when parked at the
            // end, so Play always plays something.
            let animation = &self.scene.animation;
            if self.current_frame >= animation.frame_end as f32 {
                self.current_frame = animation.frame_start as f32;
            }
            self.status = format!(
                "Playing {}–{} at {} fps",
                animation.frame_start, animation.frame_end, animation.fps
            );
        } else {
            self.status = format!("Paused at frame {}", self.key_frame());
        }
    }

    /// Insert Key: keys the whole pose (location, rotation,
    /// scale) of the selected object at the current frame —
    /// one tap, no channel menu on a thumb UI. The pose keyed
    /// is the one on screen (evaluated), and it becomes the
    /// authored transform too, so base and pose agree at the
    /// key. One undo entry.
    fn insert_key(&mut self) {
        self.commit_pending_edits();
        // Always works: with nothing selected, key the first
        // real object instead of a greyed-out dead end.
        let id = match self
            .scene
            .selected
            .filter(|id| self.scene.get(*id).is_some())
        {
            Some(id) => id,
            None => match self
                .scene
                .objects()
                .iter()
                .find(|o| !o.is_light())
                .map(|o| o.id)
            {
                Some(id) => {
                    self.scene.selected = Some(id);
                    id
                }
                None => {
                    self.status = "Add an object first, then Insert Key".to_string();
                    return;
                }
            },
        };
        let frame = self.key_frame();
        let interpolation = self.key_interpolation;
        let name = self
            .scene
            .get(id)
            .map(|o| o.name.clone())
            .unwrap_or_default();
        let posed = self.posed_unkeyed == Some(id);
        self.posed_unkeyed = None;
        self.mutate(&format!("Insert key {name}"), |scene| {
            let pose = if posed {
                scene.get(id).expect("selected exists").transform
            } else {
                scene
                    .transform_at(id, Some(frame as f32))
                    .expect("selected exists")
            };
            if let Some(object) = scene.get_mut(id) {
                object.transform = pose;
            }
            scene
                .animation
                .insert_keys(id, frame, &pose, &Channel::ALL, interpolation);
            // Shape values key with the object pose; an
            // armature keys every bone's authored pose.
            let shape_keys: Vec<(String, f32)> = scene
                .get(id)
                .map(|o| {
                    o.shape_keys
                        .iter()
                        .map(|key| (key.name.clone(), key.value))
                        .collect()
                })
                .unwrap_or_default();
            for (name, value) in shape_keys {
                scene
                    .animation
                    .insert_shape_key(id, &name, frame, value, interpolation);
            }
            let bones: Vec<(BoneId, Vec3)> = scene
                .get(id)
                .and_then(|o| o.armature.as_ref())
                .map(|armature| {
                    armature
                        .bones
                        .iter()
                        .map(|bone| (bone.id, bone.pose_rotation_deg))
                        .collect()
                })
                .unwrap_or_default();
            for (bone, rotation) in bones {
                scene
                    .animation
                    .insert_bone_key(id, bone, frame, rotation, interpolation);
            }
        });
        self.status = format!("Keyed {name} at frame {frame} ({})", interpolation.label());
    }

    fn delete_key(&mut self) {
        self.commit_pending_edits();
        let Some(id) = self
            .scene
            .selected
            .filter(|id| self.scene.get(*id).is_some())
        else {
            self.status = "Select an object first".to_string();
            return;
        };
        let frame = self.key_frame();
        let name = self
            .scene
            .get(id)
            .map(|o| o.name.clone())
            .unwrap_or_default();
        let mut removed = 0;
        self.mutate(&format!("Delete key {name}"), |scene| {
            removed = scene.animation.delete_keys_at(id, frame)
                + scene.animation.delete_bone_keys_at(id, frame)
                + scene.animation.delete_shape_keys_at(id, frame);
        });
        self.status = if removed > 0 {
            format!("Deleted {name} key at frame {frame}")
        } else {
            format!("{name} has no key at frame {frame}")
        };
    }

    /// Easing toggle: sets the easing for the next insert, and
    /// rewrites keys at the current frame in the same tap
    /// (undoable) when the selected object has any there.
    fn set_key_interpolation(&mut self, interpolation: Interpolation) {
        self.key_interpolation = interpolation;
        let Some(id) = self.scene.selected else {
            return;
        };
        let frame = self.key_frame();
        if self
            .scene
            .animation
            .track(id)
            .is_some_and(|track| track.has_key_at(frame))
            || self.scene.animation.rig_key_frames(id).contains(&frame)
        {
            self.commit_pending_edits();
            self.mutate("Key easing", |scene| {
                scene
                    .animation
                    .set_interpolation_at(id, frame, interpolation);
                for track in &mut scene.animation.bone_tracks {
                    if track.armature == id {
                        for key in &mut track.rotation {
                            if key.frame == frame {
                                key.interpolation = interpolation;
                            }
                        }
                    }
                }
                for track in &mut scene.animation.shape_tracks {
                    if track.object == id {
                        for key in &mut track.values {
                            if key.frame == frame {
                                key.interpolation = interpolation;
                            }
                        }
                    }
                }
            });
            self.status = format!("Frame {frame} easing: {}", interpolation.label());
        }
    }

    /// Timeline range/fps edits are scene data: undoable and
    /// saved in the project, like keys.
    fn set_animation_fps(&mut self, fps: u32) {
        if self.scene.animation.fps == fps {
            return;
        }
        self.commit_pending_edits();
        self.mutate("Animation fps", |scene| {
            scene.animation.fps = fps;
        });
        self.status = format!("Timeline {fps} fps");
    }

    fn set_frame_range(&mut self, start: i32, end: i32) {
        let animation = &self.scene.animation;
        if animation.frame_start == start && animation.frame_end == end {
            return;
        }
        self.commit_pending_edits();
        self.mutate("Frame range", |scene| {
            scene.animation.frame_start = start;
            scene.animation.frame_end = end;
        });
        self.current_frame = self.current_frame.clamp(start as f32, end as f32);
    }

    /// Autokey after a transform edit: key the edited channel
    /// at the current frame from the object's (just posed)
    /// authored transform. Called inside the edit's own
    /// history entry, never as a separate one.
    fn autokey_channel(&mut self, id: ObjectId, channel: Channel) {
        if !(self.show_timeline && self.autokey && self.mode == Mode::Object) {
            return;
        }
        let frame = self.key_frame();
        let interpolation = self.key_interpolation;
        if let Some(object) = self.scene.get(id) {
            let pose = object.transform;
            self.scene
                .animation
                .insert_keys(id, frame, &pose, &[channel], interpolation);
        }
    }

    fn add_camera(&mut self) {
        if self.mode != Mode::Object {
            self.exit_edit();
        }
        self.commit_pending_edits();
        if self.scene.cameras().count() >= 64 {
            self.status = "Camera limit reached (64) — delete a camera first".to_string();
            return;
        }
        self.mutate("Add Camera", |scene| {
            let id = scene.add_camera();
            scene.selected = Some(id);
        });
        self.show_add = false;
        self.status = "Camera added — Props sets lens and look-through; Render uses it".to_string();
    }

    /// The frame camera for the viewport: the look-through
    /// camera object when one is active (evaluated at the
    /// timeline frame while the timeline is open), else the
    /// orbit camera.
    pub fn view_camera(&self) -> ViewCamera {
        if let Some(id) = self.look_through {
            if let Some(object) = self.scene.get(id) {
                if let Some(settings) = object.camera {
                    let frame = if self.show_timeline {
                        Some(self.current_frame)
                    } else {
                        None
                    };
                    return settings.view_camera(self.scene.world_matrix_at(id, frame));
                }
            }
        }
        self.camera.view_camera()
    }

    /// Camera for Render PNG / gallery thumbnail: the selected
    /// camera, else the first visible camera, else the
    /// viewport camera — evaluated at the current frame so a
    /// keyed camera renders where the timeline left it.
    /// Returns the camera and the object name for the dialog.
    pub fn render_view_camera(&self) -> (ViewCamera, Option<String>) {
        if let Some(id) = self.scene.render_camera() {
            if let Some(object) = self.scene.get(id) {
                if let Some(settings) = object.camera {
                    let view = settings
                        .view_camera(self.scene.world_matrix_at(id, Some(self.current_frame)));
                    return (view, Some(object.name.clone()));
                }
            }
        }
        (self.camera.view_camera(), None)
    }

    fn toggle_look_through(&mut self, id: ObjectId) {
        if self.look_through == Some(id) {
            self.look_through = None;
            self.status = "Viewport camera".to_string();
        } else {
            self.look_through = Some(id);
            let name = self
                .scene
                .get(id)
                .map(|o| o.name.clone())
                .unwrap_or_default();
            self.status = format!("Looking through {name} — orbit to exit");
        }
    }

    /// Orbit/pan/zoom gestures exit look-through instead of
    /// fighting the camera object (Blender camera-view rule).
    pub fn exit_look_through(&mut self) {
        if self.look_through.take().is_some() {
            self.status = "Viewport camera".to_string();
        }
    }

    /// Tap pick for camera frustum icons, like light icons.
    pub fn pick_camera_icon(&self, pos: Pos2) -> Option<ObjectId> {
        if self.mode != Mode::Object {
            return None;
        }
        let frame = self.preview_frame();
        let mut best: Option<(ObjectId, f32)> = None;
        for object in self.scene.cameras() {
            if !self.scene.effectively_visible(object.id) || self.look_through == Some(object.id) {
                continue;
            }
            let Some(screen) =
                self.project_to_screen(self.scene.world_location_at(object.id, frame))
            else {
                continue;
            };
            if !self.viewport_rect.contains(screen) {
                continue;
            }
            let distance = (screen - pos).length();
            if distance <= 36.0 && best.is_none_or(|(_, d)| distance < d) {
                best = Some((object.id, distance));
            }
        }
        best.map(|(id, _)| id)
    }

    fn duplicate_selected(&mut self) {
        // Object actions leave edit/sculpt mode first: the
        // selection indices and brush belong to the object
        // being edited.
        if self.mode != Mode::Object {
            self.exit_edit();
        }
        self.commit_pending_edits();
        let Some(id) = self
            .selected_geometry()
            .or_else(|| self.selected_light())
            .or_else(|| self.selected_camera())
            .or_else(|| self.selected_armature())
            .or(self.scene.selected)
        else {
            return;
        };
        let subtree_meshes = self
            .scene
            .subtree_ids(id)
            .iter()
            .filter(|&&child| self.scene.get(child).is_some_and(|o| o.has_geometry()))
            .count();
        if self.geometry_count() + subtree_meshes > forge_render::MAX_RENDERABLE_OBJECTS {
            self.status = format!(
                "Object limit reached ({}/{}) — duplicate would not fit",
                self.geometry_count(),
                forge_render::MAX_RENDERABLE_OBJECTS
            );
            return;
        }
        let name = self
            .scene
            .get(id)
            .map(|o| o.name.clone())
            .unwrap_or_default();
        // Trial run on a clone (mesh data is shared): a copy
        // past a save cap would stop every later save.
        if self.save_limit_blocks(|scene| {
            scene.duplicate(id);
        }) {
            return;
        }
        self.mutate(&format!("Duplicate {name}"), |scene| {
            if let Some(new_id) = scene.duplicate(id) {
                // Offset the copy from the original (and from
                // earlier copies) so it does not hide inside it.
                let origin = scene.world_location(new_id);
                let spot = free_spawn_spot(scene, origin + Vec3::new(0.5, 0.5, 0.0), new_id);
                scene.set_world_location(new_id, spot);
                scene.selected = Some(new_id);
            }
        });
        if let Some(warning) = self.cap_warning() {
            self.status = warning;
        }
    }

    fn delete_selected(&mut self) {
        // Object actions leave edit/sculpt mode first: the
        // selection indices and brush belong to the object
        // being edited.
        if self.mode != Mode::Object {
            self.exit_edit();
        }
        self.commit_pending_edits();
        let Some(id) = self
            .selected_geometry()
            .or_else(|| self.selected_light())
            .or_else(|| self.selected_camera())
            .or_else(|| self.selected_armature())
            .or(self.scene.selected)
        else {
            return;
        };
        let name = self
            .scene
            .get(id)
            .map(|o| o.name.clone())
            .unwrap_or_default();
        self.mutate(&format!("Delete {name}"), |scene| {
            scene.delete(id);
        });
        if self.look_through == Some(id) {
            self.look_through = None;
        }
        // Selection must never point at a deleted object.
        if let Some(selected) = self.scene.selected {
            if self.scene.get(selected).is_none() {
                self.scene.selected = None;
            }
        }
    }

    fn toggle_visible(&mut self, id: ObjectId) {
        self.commit_pending_edits();
        let Some(object) = self.scene.get(id) else {
            return;
        };
        let verb = if object.visible { "Hide" } else { "Show" };
        let label = format!("{verb} {}", object.name);
        self.mutate(&label, |scene| {
            if let Some(object) = scene.get_mut(id) {
                object.visible = !object.visible;
            }
        });
    }

    /// True when a press at this point (egui points) lands on a
    /// floating panel rather than the viewport.
    pub fn over_floating_panel(&self, pos: Pos2) -> bool {
        self.floating_rects.iter().any(|rect| rect.contains(pos))
    }
}

#[derive(Clone, Copy)]
enum ExportKind {
    Obj,
    Glb,
    Rbxmx,
}

/// First spot at or after `base`, stepping +0.5 in X/Y, that
/// no other mesh already occupies (within 0.4 units). Keeps
/// repeated adds/duplicates from stacking invisibly in one
/// place; gives up after 16 steps and uses the last spot.
fn free_spawn_spot(scene: &Scene, base: Vec3, ignore: ObjectId) -> Vec3 {
    let mut spot = base;
    for _ in 0..16 {
        let occupied = scene.objects().iter().any(|o| {
            o.has_geometry() && o.id != ignore && (scene.world_location(o.id) - spot).length() < 0.4
        });
        if !occupied {
            return spot;
        }
        spot += Vec3::new(0.5, 0.5, 0.0);
    }
    spot
}

/// Crash-safe file write: write a temp file in the same folder,
/// flush it to storage, then rename over the target. A crash
/// or power loss mid-write leaves the old file intact instead
/// of a truncated one.
const CLOUD_LINK_FILE: &str = "autosave.cloud.json";

enum AutosaveError {
    /// The scene itself cannot be saved.
    Scene(String),
    /// Storage failed.
    Write(String),
}

fn scene_face_count(scene: &Scene) -> usize {
    scene
        .objects()
        .iter()
        .filter_map(|object| object.edited_mesh.as_ref())
        .map(|mesh| mesh.faces.len())
        .sum()
}

/// Whether an imported or edited mesh and the data parallel to
/// it are untouched between two snapshots.
fn same_topology(old: &SceneObject, new: &SceneObject) -> bool {
    let shared = match (&old.edited_mesh, &new.edited_mesh) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    };
    let same_uv = match (&old.uv_map, &new.uv_map) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    };
    // Lengths, not contents: sync only resizes parallel data
    // to the base count, so a repaint or a weight edit with
    // the same lengths needs no sync, and comparing a heavy
    // mesh's whole color array on every record would give
    // back the copy this check exists to avoid. Seams still
    // compare in full: sync validates them against the mesh,
    // so a changed seam set must re-run it.
    let same_color_len = match (&old.vertex_colors, &new.vertex_colors) {
        (Some(a), Some(b)) => a.colors.len() == b.colors.len(),
        (None, None) => true,
        _ => false,
    };
    shared
        && same_uv
        && old.uv_seams == new.uv_seams
        && same_color_len
        && old.shape_keys.len() == new.shape_keys.len()
        && old
            .shape_keys
            .iter()
            .zip(&new.shape_keys)
            .all(|(a, b)| a.deltas.len() == b.deltas.len())
        && old.vertex_groups.len() == new.vertex_groups.len()
        && old
            .vertex_groups
            .iter()
            .zip(&new.vertex_groups)
            .all(|(a, b)| a.weights.len() == b.weights.len())
}

fn write_autosave_files(
    dir: &std::path::Path,
    name: &str,
    scene: &Scene,
    camera: &OrbitCamera,
    link_value: Option<serde_json::Value>,
) -> Result<(), AutosaveError> {
    std::fs::create_dir_all(dir).map_err(|error| AutosaveError::Write(error.to_string()))?;
    let link = dir.join(CLOUD_LINK_FILE);
    // Streamed to disk: building the file as one string first
    // is a large memory spike with several heavy meshes. The
    // cloud link is removed only once the new file is fully
    // written, just before it replaces the old autosave: a
    // scene that fails validation keeps its old autosave and
    // link, while a crash after removal loses the link rather
    // than attaching it to a different scene.
    let mut scene_error = None;
    write_atomic_with_before_rename(
        &dir.join("autosave.aforge"),
        |file| {
            let mut out = std::io::BufWriter::with_capacity(256 * 1024, file);
            forge_core::project::save_to_writer(&mut out, name, scene, camera).map_err(
                |error| {
                    scene_error = Some(error.clone());
                    std::io::Error::other(error)
                },
            )?;
            std::io::Write::flush(&mut out)
        },
        || {
            let _ = std::fs::remove_file(&link);
        },
    )
    .map_err(|error| match scene_error.take() {
        Some(scene) => AutosaveError::Scene(scene),
        None => AutosaveError::Write(error.to_string()),
    })?;
    if let Some(value) = link_value {
        let _ = write_atomic(&link, value.to_string().as_bytes());
    }
    Ok(())
}

fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    write_atomic_with(path, |file| std::io::Write::write_all(file, bytes))
}

fn write_atomic_with(
    path: &std::path::Path,
    write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
) -> std::io::Result<()> {
    write_atomic_with_before_rename(path, write, || {})
}

/// Like `write_atomic_with`, plus a hook that runs after the
/// temp file is complete and synced, just before the rename
/// replaces the target.
fn write_atomic_with_before_rename(
    path: &std::path::Path,
    write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
    before_rename: impl FnOnce(),
) -> std::io::Result<()> {
    let tmp = path.with_file_name(format!(
        "{}.tmp",
        path.file_name().unwrap_or_default().to_string_lossy()
    ));
    let result = (|| {
        let mut file = std::fs::File::create(&tmp)?;
        write(&mut file)?;
        file.sync_all()?;
        drop(file);
        before_rename();
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// File-name-safe version of a project name. "autosave" is
/// reserved for the restore file.
fn file_stem(name: &str) -> String {
    let mut stem: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == ' ' || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    stem = stem.trim().trim_matches('-').trim().to_string();
    if stem.is_empty() {
        stem = "Untitled".to_string();
    }
    if stem.eq_ignore_ascii_case("autosave") {
        stem.push_str("-1");
    }
    stem
}

fn truncate(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let kept: String = text.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{kept}…")
}

// -- gizmo -----------------------------------------------------------
//
// The gizmo is drawn in the egui overlay, projected from world
// space each frame. Move uses world axes (the reference editor's global
// orientation) through set_world_location, exact under
// parenting. Rotate and Scale use the object's local axes —
// the directions its rotation_deg / scale components actually
// act along — so the drawn handle and the applied transform
// agree for parented and already-rotated objects alike:
//   Rotate axis = parent world rotation * own rotation * unit
//   Scale axis  = world matrix * unit (includes parent scale
//                 shear, which is where the scaled edge goes)
// Rotate applies as a rotation about that local axis (composed
// into the local quaternion, then stored back as Euler), Scale
// multiplies the local scale component.

// -- edit-mode selection and operator helpers --------------------
//
// Pure functions over an EditMesh, shared by tap/box selection,
// the operators, the redo panel, and the overlay builder, and
// unit-tested directly.

fn toggle<T: Ord>(set: &mut BTreeSet<T>, value: T) {
    if !set.remove(&value) {
        set.insert(value);
    }
}

/// Vertices the selection means: the vertex set itself, edge
/// endpoints, or face corners.
fn derived_vertices(mesh: &EditMesh, selection: &EditSelection, mode: SelectMode) -> BTreeSet<u32> {
    match mode {
        SelectMode::Vertex => selection.vertices.clone(),
        SelectMode::Edge => selection.edges.iter().flat_map(|&(a, b)| [a, b]).collect(),
        SelectMode::Face => selection
            .faces
            .iter()
            .filter_map(|&face| mesh.faces.get(face as usize))
            .flat_map(|corners| corners.iter().copied())
            .collect(),
    }
}

/// Edges the selection means: the edge set itself, edges with
/// both endpoints selected, or selected faces' boundary edges.
fn derived_edges(
    mesh: &EditMesh,
    selection: &EditSelection,
    mode: SelectMode,
) -> BTreeSet<(u32, u32)> {
    match mode {
        SelectMode::Vertex => mesh
            .edges()
            .into_iter()
            .filter(|&(a, b)| selection.vertices.contains(&a) && selection.vertices.contains(&b))
            .collect(),
        SelectMode::Edge => selection.edges.clone(),
        SelectMode::Face => selection
            .faces
            .iter()
            .filter_map(|&face| mesh.faces.get(face as usize))
            .flat_map(|corners| {
                (0..corners.len()).map(move |i| {
                    let a = corners[i];
                    let b = corners[(i + 1) % corners.len()];
                    (a.min(b), a.max(b))
                })
            })
            .collect(),
    }
}

/// Faces the selection means: the face set itself, faces whose
/// every corner is selected, or faces whose every boundary
/// edge is selected.
fn derived_faces(mesh: &EditMesh, selection: &EditSelection, mode: SelectMode) -> BTreeSet<u32> {
    match mode {
        SelectMode::Face => selection.faces.clone(),
        SelectMode::Vertex => mesh
            .faces
            .iter()
            .enumerate()
            .filter(|(_, corners)| corners.iter().all(|v| selection.vertices.contains(v)))
            .map(|(index, _)| index as u32)
            .collect(),
        SelectMode::Edge => mesh
            .faces
            .iter()
            .enumerate()
            .filter(|(_, corners)| {
                (0..corners.len()).all(|i| {
                    let a = corners[i];
                    let b = corners[(i + 1) % corners.len()];
                    selection.edges.contains(&(a.min(b), a.max(b)))
                })
            })
            .map(|(index, _)| index as u32)
            .collect(),
    }
}

/// Converts the live selection set when the select mode
/// switches, so the same region stays selected in the new
/// element kind.
fn convert_selection(
    mesh: &EditMesh,
    selection: &EditSelection,
    from: SelectMode,
    to: SelectMode,
) -> EditSelection {
    let mut converted = EditSelection::default();
    match to {
        SelectMode::Vertex => converted.vertices = derived_vertices(mesh, selection, from),
        SelectMode::Edge => converted.edges = derived_edges(mesh, selection, from),
        SelectMode::Face => converted.faces = derived_faces(mesh, selection, from),
    }
    converted
}

/// Edges Fill acts on: the selected edges, or existing mesh
/// edges among the derived vertices (so selecting a hole's rim
/// vertices in Vertex mode can fill it).
fn fill_edges(
    mesh: &EditMesh,
    selection: &EditSelection,
    mode: SelectMode,
) -> BTreeSet<(u32, u32)> {
    if mode == SelectMode::Edge {
        return selection.edges.clone();
    }
    let vertices = derived_vertices(mesh, selection, mode);
    mesh.edges()
        .into_iter()
        .filter(|&(a, b)| vertices.contains(&a) && vertices.contains(&b))
        .collect()
}

/// What an operator leaves selected.
enum OpOutcome {
    Faces(Vec<u32>),
    Vertices(Vec<u32>),
    Cleared,
}

impl OpOutcome {
    /// Status line naming what is selected now, so an operator
    /// never silently swaps the selection (bevel from a face
    /// selection selects the new bevel faces, editor-style).
    fn describe(&self, kind: OpKind) -> String {
        match (kind, self) {
            (OpKind::Bevel, OpOutcome::Faces(faces)) => {
                format!("Bevel: {} new bevel faces selected", faces.len())
            }
            (OpKind::Extrude, OpOutcome::Faces(faces)) => {
                format!("Extrude: {} cap faces selected", faces.len())
            }
            (OpKind::Inset, OpOutcome::Faces(faces)) => {
                format!("Inset: {} inner faces selected", faces.len())
            }
            (OpKind::LoopCut, OpOutcome::Vertices(vertices)) => {
                format!("Loop Cut: {} new vertices selected", vertices.len())
            }
            (OpKind::Fill, OpOutcome::Faces(_)) => "Fill: new face selected".to_string(),
            (OpKind::Merge, _) => "Merge at center done".to_string(),
            (OpKind::Delete, _) => "Delete done".to_string(),
            _ => format!("{} done", kind.label()),
        }
    }
}

/// Runs one operator on `mesh` (core clone-commit: unchanged on
/// error) and reports the resulting selection. Shared by the
/// rail action and the redo panel amend, so both apply the
/// identical operation to the identical selection.
fn run_op_on_mesh(
    mesh: &mut EditMesh,
    kind: OpKind,
    value: f32,
    cuts: u32,
    selection: &EditSelection,
    mode: SelectMode,
) -> Result<OpOutcome, forge_core::EditError> {
    match kind {
        OpKind::Extrude => {
            let faces: Vec<u32> = derived_faces(mesh, selection, mode).into_iter().collect();
            mesh.extrude_faces(&faces, value).map(OpOutcome::Faces)
        }
        OpKind::Inset => {
            let faces: Vec<u32> = derived_faces(mesh, selection, mode).into_iter().collect();
            mesh.inset_faces(&faces, value).map(OpOutcome::Faces)
        }
        OpKind::Bevel => {
            let edges: Vec<(u32, u32)> = derived_edges(mesh, selection, mode).into_iter().collect();
            mesh.bevel_edges(&edges, value).map(OpOutcome::Faces)
        }
        OpKind::LoopCut => {
            let edges = derived_edges(mesh, selection, mode);
            let edge = edges
                .iter()
                .next()
                .copied()
                .ok_or(forge_core::EditError::Unsupported(
                    "loop cut needs exactly one selected edge".to_string(),
                ))?;
            if edges.len() != 1 {
                return Err(forge_core::EditError::Unsupported(
                    "loop cut needs exactly one selected edge".to_string(),
                ));
            }
            mesh.loop_cut(edge, cuts, value).map(OpOutcome::Vertices)
        }
        OpKind::Merge => {
            let vertices: Vec<u32> = derived_vertices(mesh, selection, mode)
                .into_iter()
                .collect();
            mesh.merge_vertices(&vertices, MergeMode::Center)?;
            // Merge compacts indices; the old selection would
            // point at unrelated vertices.
            Ok(OpOutcome::Cleared)
        }
        OpKind::Fill => {
            let edges: Vec<(u32, u32)> = fill_edges(mesh, selection, mode).into_iter().collect();
            mesh.fill(&edges).map(|face| OpOutcome::Faces(vec![face]))
        }
        OpKind::Delete => {
            match mode {
                SelectMode::Vertex => {
                    let vertices: Vec<u32> = selection.vertices.iter().copied().collect();
                    mesh.delete_vertices(&vertices)?;
                }
                SelectMode::Edge => {
                    let edges: Vec<(u32, u32)> = selection.edges.iter().copied().collect();
                    mesh.delete_edges(&edges)?;
                }
                SelectMode::Face => {
                    let faces: Vec<u32> = selection.faces.iter().copied().collect();
                    mesh.delete_faces(&faces)?;
                }
            }
            Ok(OpOutcome::Cleared)
        }
    }
}

/// Nearest projected candidate within `threshold` points of the
/// tap, if any.
fn nearest_candidate(candidates: &[(u32, Pos2)], tap: Pos2, threshold: f32) -> Option<u32> {
    candidates
        .iter()
        .map(|&(index, screen)| (index, (screen - tap).length()))
        .filter(|&(_, distance)| distance <= threshold)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(index, _)| index)
}

/// Nearest projected edge segment within `threshold` points.
fn nearest_edge_candidate(
    candidates: &[((u32, u32), Pos2, Pos2)],
    tap: Pos2,
    threshold: f32,
) -> Option<(u32, u32)> {
    candidates
        .iter()
        .map(|&(edge, a, b)| (edge, segment_distance(a, b, tap)))
        .filter(|&(_, distance)| distance <= threshold)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(edge, _)| edge)
}

/// FNV-1a hash of a mesh's face topology (face lengths and
/// corner indices, not positions). Two meshes with the same
/// hash share edge indices; sculpting and vertex drags keep
/// the hash, operators change it.
fn topology_hash(mesh: &EditMesh) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |value: u64| {
        hash ^= value;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(mesh.vertices.len() as u64);
    mix(mesh.faces.len() as u64);
    for face in &mesh.faces {
        mix(face.len() as u64);
        for &corner in face {
            mix(corner as u64);
        }
    }
    hash
}

/// Ray-triangle intersection (Möller–Trumbore, double-sided so
/// a plane picks from behind too). Returns the distance along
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

/// Nearest face under a local-space ray, fan-triangulated the
/// same way the renderer draws it, with the local hit point.
fn pick_face(mesh: &EditMesh, origin: Vec3, dir: Vec3) -> Option<(u32, Vec3)> {
    let mut best: Option<(f32, u32)> = None;
    for (index, corners) in mesh.faces.iter().enumerate() {
        for i in 1..corners.len().saturating_sub(1) {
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
    best.map(|(t, face)| (face, origin + dir * t))
}

/// Renderer overlay geometry for a selection: selected faces
/// tinted (Face mode), selected edges orange (derived in the
/// other modes so the region boundary reads), selected
/// vertices as points (derived likewise).
fn build_overlay(
    mesh: &EditMesh,
    selection: &EditSelection,
    mode: SelectMode,
    key: u64,
) -> EditOverlay {
    let mut faces = MeshData::default();
    if mode == SelectMode::Face {
        for &face in &selection.faces {
            let Some(corners) = mesh.faces.get(face as usize) else {
                continue;
            };
            let normal = mesh.face_normal(face as usize);
            let base = faces.positions.len() as u32;
            for &vertex in corners {
                faces.positions.push(mesh.vertices[vertex as usize]);
                faces.normals.push(normal);
            }
            for i in 1..corners.len() as u32 - 1 {
                faces
                    .indices
                    .extend_from_slice(&[base, base + i, base + i + 1]);
            }
        }
    }
    let edges: Vec<(Vec3, Vec3)> = derived_edges(mesh, selection, mode)
        .iter()
        .filter(|&&(a, b)| (a as usize) < mesh.vertices.len() && (b as usize) < mesh.vertices.len())
        .map(|&(a, b)| (mesh.vertices[a as usize], mesh.vertices[b as usize]))
        .collect();
    let vertices: Vec<Vec3> = derived_vertices(mesh, selection, mode)
        .iter()
        .filter(|&&v| (v as usize) < mesh.vertices.len())
        .map(|&v| mesh.vertices[v as usize])
        .collect();
    EditOverlay {
        key,
        faces: Arc::new(faces),
        edges: Arc::new(edges),
        vertices: Arc::new(vertices),
    }
}

struct GizmoGeom {
    id: ObjectId,
    center: Pos2,
    ends: [Pos2; 3],
    axis_world: [Vec3; 3],
    axis_len_world: f32,
    rings: [Vec<Pos2>; 3],
    /// Per ring point: on the camera side of the object center.
    /// Back halves draw dimmer so the ring reads as 3D.
    ring_front: [Vec<bool>; 3],
}

impl Editor {
    fn project_to_screen(&self, point: Vec3) -> Option<Pos2> {
        let rect = self.viewport_rect;
        if rect.width() < 1.0 || rect.height() < 1.0 {
            return None;
        }
        let (ndc_x, ndc_y, _) = self
            .view_camera()
            .project(point, rect.width() / rect.height())?;
        Some(pos2(
            rect.left() + (ndc_x + 1.0) * 0.5 * rect.width(),
            rect.top() + (1.0 - ndc_y) * 0.5 * rect.height(),
        ))
    }

    /// The transform tool the gizmo serves in the current mode.
    fn active_tool(&self) -> Tool {
        match self.mode {
            Mode::Object => self.tool,
            Mode::Edit => self.edit_tool.to_tool(),
            // No gizmo in sculpt mode; the brush owns drags.
            Mode::Sculpt => Tool::Select,
            Mode::Paint => Tool::Select,
            Mode::Rig => self.rig_tool,
        }
    }

    /// World-space direction of each gizmo axis for the active
    /// tool (see the module comment above for the formulas).
    /// Edit-mode Rotate/Scale axes are the mesh's local axes in
    /// world space, because the core operators rotate/scale
    /// vertices around a local axis; Move stays world-aligned
    /// and converts the delta back to local space on drag.
    fn gizmo_axis_world(&self, id: ObjectId) -> [Vec3; 3] {
        if self.mode == Mode::Rig {
            if let Some(bone) = self.selected_bone {
                return self.bone_gizmo_axes(id, bone);
            }
        }
        let unit = [Vec3::X, Vec3::Y, Vec3::Z];
        match self.active_tool() {
            Tool::Scale => {
                let world = self.scene.world_matrix_at(id, self.preview_frame());
                unit.map(|axis| {
                    let dir = world.transform_vector3(axis);
                    if dir.length() > 1e-6 {
                        dir.normalize()
                    } else {
                        axis
                    }
                })
            }
            Tool::Rotate if self.mode == Mode::Edit => {
                let world = self.scene.world_matrix(id);
                unit.map(|axis| {
                    let dir = world.transform_vector3(axis);
                    if dir.length() > 1e-6 {
                        dir.normalize()
                    } else {
                        axis
                    }
                })
            }
            Tool::Rotate => {
                // Parent world rotation * own rotation, scales
                // ignored: a rotation axis must stay a pure
                // rotation direction even under a scaled parent.
                let mut chain = Vec::new();
                let mut current = Some(id);
                while let Some(current_id) = current {
                    match self.scene.get(current_id) {
                        Some(object) => {
                            let pose = match self.preview_frame() {
                                Some(frame) => self.scene.animation.evaluate(
                                    current_id,
                                    frame,
                                    object.transform,
                                ),
                                None => object.transform,
                            };
                            chain.push(pose.rotation_quat());
                            current = object.parent;
                        }
                        None => break,
                    }
                }
                let mut rotation = glam::Quat::IDENTITY;
                for quat in chain.iter().rev() {
                    rotation *= *quat;
                }
                unit.map(|axis| rotation * axis)
            }
            _ => unit,
        }
    }

    /// Screen geometry of the gizmo for the selected mesh, or None
    /// when no transform tool is active / no mesh is selected /
    /// the object is hidden / behind the camera. A hidden
    /// selected object gets no gizmo: dragging an invisible
    /// object is never what the user meant.
    fn gizmo_geom(&self) -> Option<GizmoGeom> {
        if !self.active_tool().is_transform() {
            return None;
        }
        // Object mode gizmos serve meshes, lights, and cameras
        // (move/rotate aim them). Scale does nothing to a light
        // or camera, so it gets no gizmo; the rail tap explains.
        let id = if self.mode == Mode::Rig {
            if self.rig_tool == Tool::Scale {
                return None;
            }
            self.selected_armature()?
        } else if self.mode == Mode::Edit {
            if self.curve_edit_active() {
                // Points/handles move only; Rotate/Scale get
                // no gizmo (the rail tap explains).
                if self.active_tool() != Tool::Move {
                    return None;
                }
                self.selected_curve()?
            } else {
                self.selected_mesh()?
            }
        } else {
            let id = self
                .selected_geometry()
                .or_else(|| self.selected_light())
                .or_else(|| self.selected_camera())
                .or_else(|| self.selected_armature())
                .or(self.scene.selected)?;
            if self.active_tool() == Tool::Scale
                && self.selected_geometry() != Some(id)
                && self.selected_armature() != Some(id)
                && !self.scene.get(id).is_some_and(|o| o.is_empty())
            {
                return None;
            }
            id
        };
        if !self.scene.effectively_visible(id) {
            return None;
        }
        // Object mode: the object origin. Edit mode: the
        // selection centroid, and no gizmo without a selection
        // (dragging nothing is never what the user meant).
        let origin = if self.mode == Mode::Rig {
            self.bone_gizmo_origin(id, self.selected_bone?)?
        } else if self.mode == Mode::Edit && self.curve_edit_active() {
            let curve = self.scene.get(id).and_then(|o| o.curve.as_ref())?;
            let point = curve.points.get(self.curve_point?)?;
            let local = match self.curve_handle {
                Some(true) => point.handle_right,
                Some(false) => point.handle_left,
                None => point.co,
            };
            self.scene.world_matrix(id).transform_point3(local)
        } else if self.mode == Mode::Edit {
            let (_, mesh) = self.edit_mesh()?;
            let vertices = derived_vertices(&mesh, &self.edit_selection, self.select_mode);
            if vertices.is_empty() {
                return None;
            }
            let centroid = vertices
                .iter()
                .filter(|&&v| (v as usize) < mesh.vertices.len())
                .map(|&v| mesh.vertices[v as usize])
                .sum::<Vec3>()
                / vertices.len() as f32;
            self.scene.world_matrix(id).transform_point3(centroid)
        } else {
            self.scene.world_location_at(id, self.preview_frame())
        };
        let center = self.project_to_screen(origin)?;
        // Points per world unit at this depth, measured along the
        // camera-right direction (perpendicular to the view, so it
        // never foreshortens). Axis length follows from it, which
        // keeps the gizmo a constant screen size at any zoom.
        let (right, _, _) = self.view_camera().basis();
        let right_end = self.project_to_screen(origin + right)?;
        let pts_per_unit = (right_end - center).length();
        if pts_per_unit < 0.01 {
            return None;
        }
        let axis_len_world = GIZMO_LEN_PT / pts_per_unit;
        let axis_world = self.gizmo_axis_world(id);
        let mut ends = [center; 3];
        for axis in 0..3 {
            ends[axis] = self
                .project_to_screen(origin + axis_world[axis] * axis_len_world)
                .unwrap_or(center);
        }
        let mut rings: [Vec<Pos2>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut ring_front: [Vec<bool>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        if self.active_tool() == Tool::Rotate {
            let (_, _, forward) = self.view_camera().basis();
            for axis in 0..3 {
                let a = axis_world[axis];
                let helper = if a.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
                let u = a.cross(helper).normalize();
                let v = a.cross(u);
                for step in 0..=48 {
                    let angle = step as f32 / 48.0 * std::f32::consts::TAU;
                    let offset = (u * angle.cos() + v * angle.sin()) * axis_len_world;
                    if let Some(screen) = self.project_to_screen(origin + offset) {
                        rings[axis].push(screen);
                        // Toward the eye is opposite camera forward.
                        ring_front[axis].push(offset.dot(forward) < 0.0);
                    }
                }
            }
        }
        Some(GizmoGeom {
            id,
            center,
            ends,
            axis_world,
            axis_len_world,
            rings,
            ring_front,
        })
    }

    pub fn gizmo_active(&self) -> bool {
        self.gizmo_drag.is_some()
    }

    /// True while something on screen moves every frame
    /// (playback, a drag, the import spinner), so the app
    /// loop paces to 90 FPS instead of the 60 FPS idle cap.
    pub fn wants_fast_frames(&self) -> bool {
        self.playing
            || self.gizmo_drag.is_some()
            || self.sculpt_drag.is_some()
            || self.paint_active()
            || self.phase7.import_job.is_some()
            || self.phase7.picker_waiting.is_some()
    }

    /// A viewport press (egui points) tries to grab a gizmo axis.
    /// Returns true when the press belongs to the gizmo.
    pub fn gizmo_press(&mut self, pos: Pos2) -> bool {
        let Some(geom) = self.gizmo_geom() else {
            return false;
        };
        let mut best: Option<(usize, f32)> = None;
        for axis in 0..3 {
            let distance = if self.active_tool() == Tool::Rotate {
                ring_distance(&geom.rings[axis], pos)
            } else {
                let screen_len = (geom.ends[axis] - geom.center).length();
                if screen_len < GIZMO_MIN_SCREEN_PT {
                    continue;
                }
                segment_distance(geom.center, geom.ends[axis], pos)
            };
            if distance <= GIZMO_PICK_PT && best.is_none_or(|(_, d)| distance < d) {
                best = Some((axis, distance));
            }
        }
        let Some((axis, _)) = best else {
            return false;
        };
        // A Props edit in progress becomes its own entry before
        // the drag snapshot, so undo steps stay separate.
        self.commit_pending_edits();
        let axis_screen = geom.ends[axis] - geom.center;
        let axis_screen_dir = if axis_screen.length() > 0.01 {
            axis_screen.normalized()
        } else {
            vec2(1.0, 0.0)
        };
        let (_, _, forward) = self.view_camera().basis();
        let edit_vertices = if self.mode == Mode::Edit && !self.curve_edit_active() {
            match self.edit_mesh() {
                Some((_, mesh)) => derived_vertices(&mesh, &self.edit_selection, self.select_mode)
                    .into_iter()
                    .collect(),
                None => Vec::new(),
            }
        } else {
            Vec::new()
        };
        self.gizmo_drag = Some(GizmoDrag {
            id: geom.id,
            tool: self.active_tool(),
            axis,
            start_scene: self.scene.clone(),
            start_pos: pos,
            center: geom.center,
            axis_screen_dir,
            world_per_pt: geom.axis_len_world / GIZMO_LEN_PT,
            axis_screen_len: (geom.ends[axis] - geom.center).length().max(1.0),
            rotate_sign: if geom.axis_world[axis].dot(forward) < 0.0 {
                1.0
            } else {
                -1.0
            },
            value: if self.active_tool() == Tool::Scale {
                1.0
            } else {
                0.0
            },
            start_scale: if self.mode == Mode::Edit {
                1.0
            } else {
                self.scene
                    .transform_at(geom.id, self.preview_frame())
                    .map(|pose| pose.scale[axis])
                    .unwrap_or(1.0)
            },
            axis_world: geom.axis_world[axis],
            edit_vertices,
            bone: if self.mode == Mode::Rig {
                self.selected_bone
            } else {
                None
            },
            curve_target: if self.curve_edit_active() {
                self.curve_point.map(|point| (point, self.curve_handle))
            } else {
                None
            },
        });
        // A new drag replaces any stale redo panel.
        self.redo_panel = None;
        self.op_redo = None;
        true
    }

    pub fn gizmo_drag_to(&mut self, pos: Pos2) {
        let Some(drag) = &mut self.gizmo_drag else {
            return;
        };
        let delta = pos - drag.start_pos;
        // Foreshortening glue: the projected axis is
        // `axis_screen_len` points long, not GIZMO_LEN_PT, when
        // it points partly at the camera. Dividing by the
        // projected length makes the handle move exactly with
        // the finger along the axis instead of lagging by the
        // foreshortening factor.
        let foreshorten = drag.axis_screen_len / GIZMO_LEN_PT;
        drag.value = match drag.tool {
            Tool::Move => delta.dot(drag.axis_screen_dir) * drag.world_per_pt / foreshorten,
            Tool::Scale => scale_drag_factor(
                delta.dot(drag.axis_screen_dir),
                drag.axis_screen_len,
                drag.start_scale,
            ),
            Tool::Rotate => rotate_drag_degrees(
                drag.start_pos,
                pos,
                drag.center,
                GIZMO_LEN_PT,
                drag.rotate_sign,
            ),
            _ => drag.value,
        };
        let (id, tool, axis, value) = (drag.id, drag.tool, drag.axis, drag.value);
        // Live readout so the amount is visible while dragging,
        // not only in the redo panel after release.
        self.status = match tool {
            Tool::Rotate => format!("Rotate {} {value:.1}°", AXIS_NAMES[axis]),
            Tool::Move => format!("Move {} {value:.2}", AXIS_NAMES[axis]),
            Tool::Scale => format!("Scale {} {value:.2}x", AXIS_NAMES[axis]),
            _ => self.status.clone(),
        };
        let axis_world = drag.axis_world;
        let edit_vertices = drag.edit_vertices.clone();
        let bone = drag.bone;
        let curve_target = drag.curve_target;
        let curve_start = curve_target.and_then(|(point, handle)| {
            drag.start_scene
                .get(id)
                .and_then(|o| o.curve.as_ref())
                .and_then(|curve| curve.points.get(point))
                .map(|point| match handle {
                    Some(true) => point.handle_right,
                    Some(false) => point.handle_left,
                    None => point.co,
                })
        });
        // Pre-read start values from the snapshot, then one
        // scene clone per drag frame (was two).
        let frame = if matches!(self.mode, Mode::Object | Mode::Rig) && self.show_timeline {
            Some(self.current_frame)
        } else {
            None
        };
        let start_location = drag.start_scene.world_location_at(id, frame);
        let start_transform = drag.start_scene.transform_at(id, frame);
        let start_bone = bone.and_then(|bone| {
            drag.start_scene
                .get(id)
                .and_then(|o| o.armature.as_ref())
                .and_then(|armature| armature.bone(bone))
                .cloned()
        });
        let start_pose = bone
            .map(|bone| drag.start_scene.bone_pose_deg(id, bone, frame))
            .unwrap_or(Vec3::ZERO);
        let edit_restore = if edit_vertices.is_empty() {
            None
        } else {
            Some(drag.start_scene.clone())
        };
        self.scene = drag.start_scene.clone();
        if let (Some((point, handle)), Some(start)) = (curve_target, curve_start) {
            // Curve point/handle drag: world delta along the
            // axis, converted to curve-local space, applied
            // from the drag-start position each frame.
            let inverse = self.scene.world_matrix(id).inverse();
            let local_delta = inverse.transform_vector3(axis_world * value);
            if local_delta.is_finite() {
                if let Some(curve) = self.scene.get_mut(id).and_then(|o| o.curve.as_mut()) {
                    match handle {
                        Some(right) => {
                            let _ = curve.move_handle(point, right, start + local_delta);
                        }
                        None => {
                            let _ = curve.move_point(point, start + local_delta);
                        }
                    }
                }
            }
            self.revision += 1;
        } else if let (Some(bone), Some(start_bone)) = (bone, start_bone) {
            rig_ui::apply_bone_drag(self, (&start_bone, start_pose), id, bone, tool, axis, value);
        } else if edit_vertices.is_empty() {
            apply_gizmo_value_from(
                &mut self.scene,
                id,
                tool,
                axis,
                value,
                frame,
                (start_location, start_transform),
            );
            // Deformed meshes depend on mesh/armature world
            // matrices, so an object drag must re-evaluate them.
            if self
                .scene
                .objects()
                .iter()
                .any(|o| o.armature_binding.is_some())
            {
                self.revision += 1;
            }
            // Live autokey: the evaluated pose at this frame
            // follows the finger instead of snapping back.
            if let Some(channel) = tool_channel(tool) {
                self.autokey_channel(id, channel);
            }
        } else {
            // Edit mode: the same drag value drives the core
            // vertex operators on the base mesh, recomputed from
            // the drag-start snapshot so wiggling back restores
            // the exact original vertices.
            let unit = [Vec3::X, Vec3::Y, Vec3::Z][axis];
            let inverse = self.scene.world_matrix(id).inverse();
            let applied = (|| -> Option<()> {
                let mesh = self.scene.ensure_editable(id)?;
                let result = match tool {
                    Tool::Move => {
                        let world_delta = axis_world * value;
                        let local_delta = inverse.transform_vector3(world_delta);
                        if !local_delta.is_finite() {
                            return None;
                        }
                        mesh.move_vertices(&edit_vertices, local_delta)
                    }
                    Tool::Rotate => mesh.rotate_vertices(&edit_vertices, unit, value),
                    Tool::Scale => {
                        let mut factors = Vec3::ONE;
                        factors[axis] = value;
                        mesh.scale_vertices(&edit_vertices, factors)
                    }
                    _ => return None,
                };
                result.ok()
            })();
            if applied.is_none() {
                if let Some(restore) = edit_restore {
                    self.scene = restore;
                }
            }
            // Live vertex movement rebuilds the dynamic buffer
            // each drag frame; unchanged frames never do.
            self.revision += 1;
        }
    }

    /// Ends a gizmo drag: one history entry plus the redo panel,
    /// or nothing when the drag did not actually change anything.
    pub fn gizmo_release(&mut self) {
        let Some(drag) = self.gizmo_drag.take() else {
            return;
        };
        let changed = match drag.tool {
            Tool::Scale => (drag.value - 1.0).abs() > 0.001,
            _ => drag.value.abs() > 0.001,
        };
        if !changed {
            self.scene = drag.start_scene;
            self.revision += 1;
            return;
        }
        let name = self
            .scene
            .get(drag.id)
            .map(|o| o.name.clone())
            .unwrap_or_default();
        let verb = match drag.tool {
            Tool::Move => "Move",
            Tool::Rotate => "Rotate",
            Tool::Scale => "Scale",
            _ => "Transform",
        };
        if drag.bone.is_some() {
            let bone_name = drag
                .bone
                .map(|bone| {
                    self.scene
                        .get(drag.id)
                        .and_then(|o| o.armature.as_ref())
                        .and_then(|armature| armature.bone(bone))
                        .map(|bone| bone.name.clone())
                        .unwrap_or_else(|| "Bone".to_string())
                })
                .unwrap_or_default();
            self.record(&format!("{verb} bone {bone_name}"), drag.start_scene);
            self.status =
                if self.rig_submode == RigSubMode::Pose && self.show_timeline && !self.autokey {
                    format!(
                        "Posed {bone_name} — Key Bone keeps it at frame {}",
                        self.key_frame()
                    )
                } else {
                    format!("{verb} bone {bone_name} done")
                };
        } else if let Some((point, handle)) = drag.curve_target {
            self.record(
                &format!(
                    "Move {} on {name}",
                    match handle {
                        Some(_) => "handle",
                        None => "point",
                    }
                ),
                drag.start_scene,
            );
            self.status = format!(
                "Point {} {} moved",
                point + 1,
                if handle.is_some() { "handle" } else { "" }
            );
        } else if drag.edit_vertices.is_empty() {
            if let Some(channel) = tool_channel(drag.tool) {
                self.autokey_channel(drag.id, channel);
                if self.show_timeline && !self.autokey {
                    self.posed_unkeyed = Some(drag.id);
                    self.status = format!(
                        "{verb} {name} — Key Bone keeps this pose at frame {}",
                        self.key_frame()
                    );
                }
            }
            self.record(&format!("{verb} {name}"), drag.start_scene.clone());
            // record() clears the redo panel; set this drag's after it.
            self.redo_panel = Some(RedoPanel {
                id: drag.id,
                tool: drag.tool,
                axis: drag.axis,
                value: drag.value,
                base_scene: drag.start_scene,
            });
        } else {
            // Vertex drags record like operators; the numeric
            // redo panel is for object transforms and operators.
            self.record(
                &format!("{verb} {} on {name}", self.select_mode.label()),
                drag.start_scene,
            );
            self.status = format!("{verb} {} done", self.select_mode.label());
            if matches!(drag.tool, Tool::Rotate | Tool::Move | Tool::Scale) {
                if let Some(mesh) = self.scene.get(drag.id).and_then(|o| o.base_mesh()) {
                    let focus: Vec<u32> = (0..mesh.faces.len() as u32).collect();
                    if mesh.faces_intersect(&focus) {
                        self.status =
                            format!("{} · Faces intersect — undo if unintended", self.status);
                    }
                }
            }
        }
    }

    /// A second finger or a cancelled touch abandons the drag and
    /// restores the pre-drag scene; no history entry.
    pub fn gizmo_cancel(&mut self) {
        if let Some(drag) = self.gizmo_drag.take() {
            self.scene = drag.start_scene;
            self.revision += 1;
        }
    }

    fn apply_redo_value(&mut self) {
        let Some(panel) = &self.redo_panel else {
            return;
        };
        let (id, tool, axis, value) = (panel.id, panel.tool, panel.axis, panel.value);
        let base = panel.base_scene.clone();
        let frame = self.preview_frame();
        if self.pending_edit_changed {
            // A Properties edit is in progress on top of the
            // drag. Resetting to the pre-drag snapshot would
            // wipe it, and recording it first would make the
            // amend land on the wrong history entry. Instead
            // apply the redo value onto the current scene
            // (only the dragged component is recomputed from
            // the snapshot; every other Props change stays)
            // and fold the pending edit into the amended
            // entry: one undo steps over drag + Props edit.
            apply_gizmo_value(&mut self.scene, &base, id, tool, axis, value, frame);
            self.pending_edit = None;
            self.pending_edit_changed = false;
            self.pending_edit_for = None;
        } else {
            self.pending_edit = None;
            self.pending_edit_for = None;
            self.scene = base.clone();
            apply_gizmo_value(&mut self.scene, &base, id, tool, axis, value, frame);
        }
        if let Some(channel) = tool_channel(tool) {
            self.autokey_channel(id, channel);
        }
        let after = self.scene.clone();
        self.history.amend_last_after(after);
        self.revision += 1;
        self.unsaved = true;
        self.mark_dirty();
    }
}

fn tool_channel(tool: Tool) -> Option<Channel> {
    match tool {
        Tool::Move => Some(Channel::Location),
        Tool::Rotate => Some(Channel::Rotation),
        Tool::Scale => Some(Channel::Scale),
        _ => None,
    }
}

/// Applies one gizmo value to `scene`, reading start values
/// from `base` (the pre-drag snapshot) evaluated at `frame`
/// when the timeline preview is on, so posing starts from the
/// pose on screen. Shared by live dragging and the redo panel.
fn apply_gizmo_value(
    scene: &mut Scene,
    base: &Scene,
    id: ObjectId,
    tool: Tool,
    axis: usize,
    value: f32,
    frame: Option<f32>,
) {
    apply_gizmo_value_from(
        scene,
        id,
        tool,
        axis,
        value,
        frame,
        (
            base.world_location_at(id, frame),
            base.transform_at(id, frame),
        ),
    );
}

/// Same, with start values pre-read from the drag snapshot so
/// a live drag needs only one scene clone per frame.
fn apply_gizmo_value_from(
    scene: &mut Scene,
    id: ObjectId,
    tool: Tool,
    axis: usize,
    value: f32,
    frame: Option<f32>,
    (start_location, start_transform): (Vec3, Option<Transform>),
) {
    match tool {
        Tool::Move => {
            let axis_world = [Vec3::X, Vec3::Y, Vec3::Z][axis];
            scene.set_world_location_at(id, start_location + axis_world * value, frame);
        }
        Tool::Rotate => {
            if let (Some(start), Some(object)) = (start_transform, scene.get_mut(id)) {
                let unit = [Vec3::X, Vec3::Y, Vec3::Z][axis];
                let rotated =
                    start.rotation_quat() * glam::Quat::from_axis_angle(unit, value.to_radians());
                let (x, y, z) = rotated.to_euler(EulerRot::XYZ);
                object.transform.rotation_deg = Vec3::new(x, y, z) * (180.0 / std::f32::consts::PI);
            }
        }
        Tool::Scale => {
            if let (Some(start), Some(object)) = (start_transform, scene.get_mut(id)) {
                object.transform.scale[axis] = (start.scale[axis] * value).clamp(0.05, 20.0);
            }
        }
        _ => {}
    }
}

/// Scale drag mapping: multiplicative and gentle. Dragging one
/// full gizmo-axis length scales by e^0.4 ≈ 1.49x (the old
/// linear mapping doubled, and dragging back one axis length
/// hit zero — the 0.01 sliver in kaizen's phone video). The
/// factor is clamped so the resulting scale stays in
/// 0.05..=20 whatever the start scale was.
fn scale_drag_factor(delta_along_axis_pt: f32, axis_screen_len_pt: f32, start_scale: f32) -> f32 {
    let ratio = delta_along_axis_pt / axis_screen_len_pt.max(1.0);
    let factor = (0.4 * ratio).exp();
    let start = start_scale.abs().max(0.05);
    factor.clamp(0.05 / start, 20.0 / start)
}

/// Rotate drag mapping: tangential finger travel divided by
/// the ring radius, in degrees. The old atan2-around-center
/// mapping spun wildly when the finger drifted near the gizmo
/// center (a few points of movement became 180 degrees and
/// twisted the selection into a spike in kaizen's video).
/// Tangential travel is linear and bounded: one full ring
/// circumference of travel is 360 degrees wherever the finger
/// is. Snaps to 15-degree steps within 3 degrees so common
/// angles land exactly without a modifier key on touch.
fn rotate_drag_degrees(
    start: Pos2,
    now: Pos2,
    center: Pos2,
    ring_radius_pt: f32,
    sign: f32,
) -> f32 {
    let radial = start - center;
    let radius = radial.length();
    if radius < 1.0 {
        return 0.0;
    }
    // Tangent at the grab point, counter-clockwise in math
    // orientation (screen y is down, so flip y first).
    let tangent = egui::vec2(radial.y, -radial.x) / radius;
    let travel = (now - start).dot(tangent);
    let degrees = travel / ring_radius_pt.max(1.0) * 180.0 / std::f32::consts::PI * sign;
    snap_degrees(degrees)
}

/// Snaps to the nearest 15-degree step when within 3 degrees.
fn snap_degrees(degrees: f32) -> f32 {
    let step = (degrees / 15.0).round() * 15.0;
    if (degrees - step).abs() <= 3.0 {
        step
    } else {
        degrees
    }
}

/// Word-wraps a status message to at most two lines of
/// `max_chars`; a longer message ellipsizes the second line
/// rather than running off the strip.
fn wrap_status(status: &str, max_chars: usize) -> Vec<String> {
    if status.chars().count() <= max_chars {
        return vec![status.to_string()];
    }
    let mut first = String::new();
    let mut rest = String::new();
    for word in status.split_whitespace() {
        let joined = first.chars().count() + word.chars().count() + usize::from(!first.is_empty());
        if rest.is_empty() && joined <= max_chars {
            if !first.is_empty() {
                first.push(' ');
            }
            first.push_str(word);
        } else {
            if !rest.is_empty() {
                rest.push(' ');
            }
            rest.push_str(word);
        }
    }
    if first.is_empty() {
        return vec![truncate(status, max_chars)];
    }
    vec![first, truncate(&rest, max_chars)]
}

fn segment_distance(a: Pos2, b: Pos2, p: Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq < 0.01 {
        return (p - a).length();
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    (p - (a + ab * t)).length()
}

fn ring_distance(points: &[Pos2], p: Pos2) -> f32 {
    let mut best = f32::MAX;
    for pair in points.windows(2) {
        best = best.min(segment_distance(pair[0], pair[1], p));
    }
    best
}

// -- layout ----------------------------------------------------------

fn apply_theme(ctx: &egui::Context) {
    // Once per egui context: cloning the style and re-setting it
    // every frame cost real frame time on the phone. The flag
    // lives in context data, so the fresh context created after
    // Android suspend re-applies automatically.
    let key = egui::Id::unique("ainforge_theme_applied");
    if ctx.data(|data| data.get_temp::<bool>(key).unwrap_or(false)) {
        return;
    }
    ctx.data_mut(|data| data.insert_temp(key, true));
    let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();
    style.visuals.dark_mode = true;
    style.visuals.panel_fill = BG;
    style.visuals.window_fill = PANEL;
    style.visuals.extreme_bg_color = BG;
    style.visuals.widgets.noninteractive.bg_fill = PANEL;
    style.visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);
    // Slider rail color. This was PANEL, the same as the panel
    // fill, so the redo slider track was invisible on the phone.
    style.visuals.widgets.inactive.bg_fill = Color32::from_rgb(0x3A, 0x41, 0x50);
    style.visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    style.visuals.slider_trailing_fill = true;
    style.visuals.widgets.hovered.bg_fill = HOVER;
    style.visuals.widgets.active.bg_fill = ACTIVE_BG;
    style.visuals.selection.bg_fill = ORANGE;
    style.visuals.selection.stroke = Stroke::new(1.0, Color32::BLACK);
    style.spacing.item_spacing = vec2(8.0, 8.0);
    // Thumb Forge rule: every interactive target at least 48 design points,
    // including built-in widgets (checkbox, DragValue, slider).
    style.spacing.interact_size = vec2(48.0, 48.0);
    style.spacing.slider_rail_height = 8.0;
    style.interaction.resize_grab_radius_side = RESIZE_GRAB;
    // Scrollbars must read at rest: egui's floating default is
    // fully transparent until hover, which on a phone (no
    // hover) made scrollable rails and panels look fixed.
    style.spacing.scroll.floating_width = 4.0;
    style.spacing.scroll.foreground_color = true;
    style.spacing.scroll.dormant_handle_opacity = 0.55;
    style.spacing.scroll.active_handle_opacity = 0.85;
    style.spacing.scroll.dormant_background_opacity = 0.25;
    ctx.set_style_of(egui::Theme::Dark, style);
}

/// Studio header/left column, on landscape phones too: the
/// header replaces the old toolbar and the overlay chips take
/// over its Solid/Wire/FPS readouts. `logical_size` is the
/// surface in density-independent points (physical px / native
/// scale), NOT the egui content rect: the layout is zoom-fitted
/// to a fixed 1604x720 design space, so a content-rect
/// breakpoint could not tell a phone from a tablet. A landscape
/// phone is roughly 800x360 logical points and gets the full
/// studio layout; only genuinely small surfaces keep the old
/// toolbar.
fn studio_chrome(logical_size: egui::Vec2) -> bool {
    logical_size.y >= 300.0
}

/// The left scene column additionally needs real width, or it
/// steals 236 design points from an already narrow viewport.
fn studio_left_column(logical_size: egui::Vec2) -> bool {
    studio_chrome(logical_size) && logical_size.x >= 700.0
}

/// Object mode tools live in the ribbon; other modes keep
/// their rail (Edit mesh ops, Sculpt brushes, Paint, Rig).
fn object_rail(ui: &mut egui::Ui, editor: &mut Editor) {
    if editor.mode != Mode::Object {
        tool_rail(ui, editor);
    }
}

pub fn show(ctx: &egui::Context, editor: &mut Editor, fps: f32, logical_size: egui::Vec2) {
    apply_theme(ctx);
    // Playback advances on the egui clock; repaint only while
    // playing so an idle editor still sleeps between frames.
    if editor.playing {
        let dt = ctx.input(|input| input.stable_dt);
        editor.tick_animation(dt);
        ctx.request_repaint();
    }
    // Finished background cloud work lands before layout, so
    // panels never draw one frame of stale account state.
    editor.poll_cloud(ctx);
    editor.poll_system_picker(ctx);
    editor.poll_import_job(ctx);
    editor.ensure_avatar();
    editor.floating_rects.clear();
    editor.studio_overlay = studio_chrome(logical_size);
    editor.scene_column = studio_left_column(logical_size);
    ctx.root_ui(|ui| {
        if studio_chrome(logical_size) {
            header::show(ui, editor);
        }
        // The studio header replaces the old menu bar and toolbar;
        // their menus live in the File panel.
        if !studio_chrome(logical_size) {
            menu_bar(ui, editor);
            toolbar(ui, editor, fps);
        }
        ribbon::show(ui, editor);
        // With the timeline open the sidebar takes its full
        // height first, so outliner and properties stay usable.
        if editor.timeline_open() {
            dock(ui, editor);
            bottom_strip(ui, editor);
            object_rail(ui, editor);
        } else {
            bottom_strip(ui, editor);
            object_rail(ui, editor);
            dock(ui, editor);
        }
        if studio_left_column(logical_size) {
            left::show(ui, editor);
        }
        viewport(ui, editor);
    });
    if studio_chrome(logical_size) {
        overlay::show(ctx, editor, fps);
    }
    // Floating panels after the layout, back to front.
    redo_panel(ctx, editor);
    op_redo_panel(ctx, editor);
    if editor.show_add {
        add_panel(ctx, editor);
    }
    if editor.show_render {
        render_dialog(ctx, editor);
    }
    if editor.show_publish {
        publish_dialog(ctx, editor);
    }
    if editor.show_account {
        account_panel(ctx, editor);
    }
    if editor.show_about {
        about_window(ctx, editor);
    }
    if editor.confirm.is_some() {
        confirm_dialog(ctx, editor);
    }
    text_dialog(ctx, editor);
    import_panel(ctx, editor);
    geometry_editor_overlay(ctx, editor);
    node_editor_overlay(ctx, editor);
    // An open dropdown owns the whole screen, so the tap that
    // dismisses it never also orbits or sculpts the 3D view.
    if egui::Popup::is_any_open(ctx) {
        editor.floating_rects.push(ctx.content_rect());
    }
}

fn menu_bar(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::Panel::top("ainforge_menu_bar")
        .exact_size(MENU_BAR_H)
        .resizable(false)
        .frame(Frame::new().fill(PANEL))
        .show(ui, |ui| {
            let rect = ui.max_rect();
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing = vec2(4.0, 0.0);
                ui.spacing_mut().interact_size.y = 48.0;
                ui.add_space(14.0);
                ui.label(
                    egui::RichText::new("AinForge")
                        .size(17.0)
                        .strong()
                        .color(ORANGE),
                );
                ui.add_space(14.0);
                egui::MenuBar::new().ui(ui, |ui| {
                    ui.spacing_mut().button_padding = vec2(12.0, 8.0);
                    ui.spacing_mut().item_spacing = vec2(4.0, 0.0);
                    file_menu(ui, editor);
                    quality_menu(ui, editor);
                    help_menu(ui, editor);
                });
                ui.painter().text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    truncate(&editor.project_name, 24),
                    FontId::proportional(14.0),
                    MUTED,
                );
                account_button(ui, editor, rect.right() - 8.0, rect.center().y);
            });
        });
}

/// One top-level dropdown with touch-sized rows.
fn menu(ui: &mut egui::Ui, title: &str, contents: impl FnOnce(&mut egui::Ui)) {
    ui.menu_button(egui::RichText::new(title).size(14.5), |ui| {
        ui.set_width(MENU_W);
        ui.spacing_mut().item_spacing = vec2(0.0, 2.0);
        contents(ui);
    });
}

/// One dropdown row; a tap closes the menu.
fn menu_item(ui: &mut egui::Ui, label: &str) -> bool {
    let clicked = menu_button(ui, label).clicked();
    if clicked {
        ui.close();
    }
    clicked
}

fn file_menu(ui: &mut egui::Ui, editor: &mut Editor) {
    menu(ui, "File", |ui| {
        if menu_item(ui, "New Project") {
            editor.request_new_project();
        }
        if menu_item(ui, "Save") {
            let name = editor.project_name.clone();
            editor.request_save(name);
        }
        if menu_item(ui, "Publish to Gallery...") {
            editor.open_publish_dialog();
        }
        ui.separator();
        if menu_item(ui, "Import GLB/OBJ...") {
            editor.open_import_panel(ImportMode::Import);
        }
        if menu_item(ui, "Append...") {
            editor.open_import_panel(ImportMode::Append);
        }
        ui.separator();
        if menu_item(ui, "Export OBJ") {
            editor.export(ExportKind::Obj);
        }
        if menu_item(ui, "Export GLB") {
            editor.export(ExportKind::Glb);
        }
        if menu_item(ui, "Export for Roblox") {
            editor.export(ExportKind::Rbxmx);
        }
        ui.label(
            egui::RichText::new(format!(
                "Import/Append GLB, OBJ, or .aforge into this scene. \
                 GLB keeps shape, PBR, textures, vertex colors and animation; \
                 OBJ/Roblox export the pose at frame {} (static).",
                editor.key_frame()
            ))
            .size(12.5)
            .color(MUTED),
        );
    });
}

fn quality_menu(ui: &mut egui::Ui, editor: &mut Editor) {
    menu(ui, "Quality", |ui| {
        panel_title(ui, &format!("Now: {}", editor.quality.label()));
        for quality in Quality::ALL {
            if menu_item(ui, quality.short_label()) {
                editor.set_quality(quality);
            }
        }
    });
}

fn help_menu(ui: &mut egui::Ui, editor: &mut Editor) {
    menu(ui, "Help", |ui| {
        if menu_item(ui, "About AinForge") {
            editor.show_about = true;
        }
    });
}

/// Segmented control whose orange highlight slides to the
/// selected segment. Returns the tapped index.
fn segmented(
    ui: &mut egui::Ui,
    id: &str,
    segments: &[(&str, bool)],
    selected: usize,
    segment_w: f32,
) -> Option<usize> {
    let size = vec2(segment_w * segments.len() as f32 + 6.0, 48.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter()
        .rect_filled(rect, egui::CornerRadius::same(12), BG);
    let x =
        ui.ctx()
            .animate_value_with_time(egui::Id::unique(id), selected as f32 * segment_w, ANIM_S);
    let segment = |offset: f32| {
        Rect::from_min_size(
            pos2(rect.left() + 3.0 + offset, rect.top() + 3.0),
            vec2(segment_w, 42.0),
        )
    };
    ui.painter()
        .rect_filled(segment(x), egui::CornerRadius::same(9), ORANGE);
    let mut tapped = None;
    for (i, (label, enabled)) in segments.iter().enumerate() {
        let area = segment(i as f32 * segment_w);
        let response = ui.interact(area, ui.scope_id().with((id, i)), Sense::click());
        ui.painter().text(
            area.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(14.0),
            if i == selected {
                Color32::from_rgb(0x1C, 0x12, 0x06)
            } else if *enabled {
                TEXT
            } else {
                MUTED
            },
        );
        if response.clicked() {
            tapped = Some(i);
        }
    }
    tapped
}

fn toolbar(ui: &mut egui::Ui, editor: &mut Editor, fps: f32) {
    egui::Panel::top("ainforge_toolbar")
        .exact_size(TOOLBAR_H)
        .resizable(false)
        .frame(Frame::new().fill(BG))
        .show(ui, |ui| {
            let rect = ui.max_rect();
            ui.painter()
                .hline(rect.x_range(), rect.bottom(), Stroke::new(1.0, LINE));
            ui.horizontal_centered(|ui| {
                ui.add_space(10.0);
                // Edit and Sculpt dim when no mesh is selected
                // but still answer with why, never a dead button.
                let mesh_selected =
                    editor.selected_mesh().is_some() || editor.selected_curve().is_some();
                let paint_selected = editor.selected_mesh().is_some();
                let modes = [
                    Mode::Object,
                    Mode::Edit,
                    Mode::Sculpt,
                    Mode::Paint,
                    Mode::Rig,
                ];
                let segments = [
                    ("Object", true),
                    ("Edit", mesh_selected),
                    ("Sculpt", mesh_selected),
                    ("Paint", paint_selected),
                    ("Rig", true),
                ];
                let selected = modes.iter().position(|m| *m == editor.mode).unwrap_or(0);
                if let Some(i) = segmented(ui, "ainforge_modes", &segments, selected, 76.0) {
                    editor.set_mode(modes[i]);
                }
                ui.add_space(12.0);
                tray(ui, |ui| {
                    let can_undo = editor.history.can_undo();
                    if icon_button(ui, Icon::Undo, !can_undo).clicked() && can_undo {
                        editor.undo();
                    }
                    let can_redo = editor.history.can_redo();
                    if icon_button(ui, Icon::Redo, !can_redo).clicked() && can_redo {
                        editor.redo();
                    }
                });
                ui.add_space(12.0);
                tray(ui, |ui| {
                    let open = editor.show_render;
                    if action(ui, Icon::Render, "Render", 112.0, true, open).clicked() {
                        editor.toggle_render();
                    }
                    let open = editor.show_timeline;
                    if action(ui, Icon::Anim, "Animate", 116.0, true, open).clicked() {
                        editor.toggle_timeline();
                    }
                });

                let right = rect.right() - 14.0;
                ui.painter().text(
                    pos2(right, rect.center().y),
                    Align2::RIGHT_CENTER,
                    format!("{fps:.0} FPS"),
                    FontId::proportional(13.5),
                    MUTED,
                );
                let toggle = Rect::from_min_size(
                    pos2(right - 74.0 - 166.0, rect.center().y - 24.0),
                    vec2(166.0, 48.0),
                );
                ui.scope_builder(egui::UiBuilder::new().max_rect(toggle), |ui| {
                    let shadings = [Shading::Solid, Shading::Wireframe];
                    // One view setting for every mode, so the
                    // highlight always matches the viewport.
                    let selected = usize::from(editor.shading == Shading::Wireframe);
                    let segments = [("Solid", true), ("Wire", true)];
                    if let Some(i) = segmented(ui, "ainforge_shading", &segments, selected, 80.0) {
                        editor.shading = shadings[i];
                    }
                });
            });
        });
}

/// Top-bar account entry, right-aligned ending at `right_edge`:
/// the Discord avatar (initial circle while it loads or if it
/// fails) + username when signed in, a plain "Sign in" button
/// as guest. Either way it opens the account panel; 48 tall
/// like every other target.
/// Avatar circle at `center`: the Discord image clipped to a
/// circle when its texture has landed for the *current*
/// session's avatar key, otherwise the orange initial circle.
/// The key re-check here is the last line of defence against
/// showing another account's face.
fn draw_avatar(
    ui: &egui::Ui,
    editor: &Editor,
    center: Pos2,
    radius: f32,
    initial: &str,
    font_size: f32,
) {
    let current_key = editor
        .session
        .as_ref()
        .and_then(|session| avatar_key(&session.user));
    if let (Some(texture), Some(key)) = (&editor.avatar_texture, &editor.avatar_key) {
        if current_key.as_deref() == Some(key.as_str()) {
            // Triangle fan with UVs on the inscribed circle:
            // a true circular clip, no square corners.
            const SEGMENTS: usize = 40;
            let mut mesh = egui::Mesh::with_texture(texture.id());
            mesh.vertices.push(egui::epaint::Vertex {
                pos: center,
                uv: pos2(0.5, 0.5),
                color: Color32::WHITE,
            });
            for i in 0..=SEGMENTS {
                let angle = i as f32 / SEGMENTS as f32 * std::f32::consts::TAU;
                let (sin, cos) = angle.sin_cos();
                mesh.vertices.push(egui::epaint::Vertex {
                    pos: pos2(center.x + radius * cos, center.y + radius * sin),
                    uv: pos2(0.5 + 0.5 * cos, 0.5 + 0.5 * sin),
                    color: Color32::WHITE,
                });
                if i > 0 {
                    mesh.indices.extend_from_slice(&[0, i as u32, i as u32 + 1]);
                }
            }
            ui.painter().add(egui::Shape::mesh(mesh));
            ui.painter()
                .circle_stroke(center, radius, Stroke::new(1.0, LINE));
            return;
        }
    }
    ui.painter().circle_filled(center, radius, ORANGE);
    ui.painter().text(
        center,
        Align2::CENTER_CENTER,
        initial,
        FontId::proportional(font_size),
        Color32::from_rgb(0x1C, 0x12, 0x06),
    );
}

/// Width `account_button` will take, so a bar can leave room
/// beside it. Label at 14pt (~7.5pt/char) plus padding; the
/// avatar circle takes its own space when signed in.
fn account_button_width(editor: &Editor) -> f32 {
    match &editor.session {
        Some(session) => truncate(&session.user.username, 14).chars().count() as f32 * 7.5 + 72.0,
        None => "Sign in".len() as f32 * 7.5 + 36.0,
    }
}

fn account_button(ui: &mut egui::Ui, editor: &mut Editor, right_edge: f32, center_y: f32) {
    let (label, initial) = match &editor.session {
        Some(session) => (
            truncate(&session.user.username, 14),
            Some(session.user.initial()),
        ),
        None => ("Sign in".to_string(), None),
    };
    let width = account_button_width(editor);
    // 48 tall like every other touch target; both bars that
    // host it (menu bar 48, studio header 60) fit it.
    let rect = Rect::from_min_size(pos2(right_edge - width, center_y - 24.0), vec2(width, 48.0));
    let response = ui.interact(rect, ui.scope_id().with("account"), Sense::click());
    ui.painter().rect_filled(
        rect,
        egui::CornerRadius::same(RADIUS_CONTROL),
        if response.is_pointer_button_down_on() {
            ACTIVE_BG
        } else if response.hovered() {
            HOVER
        } else {
            PANEL
        },
    );
    ui.painter().rect_stroke(
        rect,
        egui::CornerRadius::same(RADIUS_CONTROL),
        Stroke::new(
            if editor.show_account { 1.2 } else { 1.0 },
            if editor.show_account { ORANGE } else { LINE },
        ),
        StrokeKind::Inside,
    );
    let text_x = match &initial {
        Some(initial) => {
            let center = pos2(rect.left() + 28.0, rect.center().y);
            draw_avatar(ui, editor, center, 15.0, initial, 15.0);
            rect.left() + 54.0
        }
        None => rect.left() + 18.0,
    };
    ui.painter().text(
        pos2(text_x, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(14.0),
        TEXT,
    );
    if response.clicked() {
        editor.show_account = !editor.show_account;
    }
}

fn bottom_strip(ui: &mut egui::Ui, editor: &mut Editor) {
    let timeline_open = editor.timeline_open();
    egui::Panel::bottom("ainforge_bottom")
        .exact_size(if timeline_open {
            TIMELINE_H
        } else {
            BOTTOM_STRIP_H
        })
        .resizable(false)
        .frame(Frame::new().fill(BG))
        .show(ui, |ui| {
            let rect = ui.max_rect();
            ui.painter()
                .hline(rect.x_range(), rect.top(), Stroke::new(1.0, LINE));
            if timeline_open {
                timeline_strip(ui, editor);
                return;
            }
            ui.horizontal_centered(|ui| {
                ui.add_space(12.0);
                if editor.mode == Mode::Rig {
                    for (label, submode) in
                        [("Bones", RigSubMode::Bones), ("Pose", RigSubMode::Pose)]
                    {
                        if button(ui, label, 88.0, true, editor.rig_submode == submode).clicked() {
                            editor.rig_submode = submode;
                            editor.rig_tool = match submode {
                                RigSubMode::Bones => Tool::Move,
                                RigSubMode::Pose => Tool::Rotate,
                            };
                            editor.status = match submode {
                                RigSubMode::Bones => "Bones — edit rest head/tail/parent",
                                RigSubMode::Pose => "Pose — rotate bones, Key Bone keys them",
                            }
                            .to_string();
                        }
                        ui.add_space(2.0);
                    }
                    tray(ui, |ui| {
                        if action(ui, Icon::Add, "Bone", 96.0, true, false).clicked() {
                            editor.add_bone_action();
                        }
                        let picked = editor.selected_bone.is_some();
                        if action(ui, Icon::Delete, "Bone", 96.0, picked, false).clicked() && picked
                        {
                            editor.delete_bone_action();
                        }
                    });
                    ui.add_space(8.0);
                    tray(ui, |ui| {
                        let pose = editor.rig_submode == RigSubMode::Pose;
                        if button(ui, "Key Bone", 108.0, pose, false).clicked() {
                            if pose {
                                editor.key_bone_action(false);
                            } else {
                                editor.status = "Switch to Pose to key bones".to_string();
                            }
                        }
                        if button(ui, "Reset Pose", 112.0, true, false).clicked() {
                            editor.reset_pose_action();
                        }
                    });
                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(8.0);
                    let bone_name = editor
                        .selected_armature()
                        .zip(editor.selected_bone)
                        .and_then(|(armature, bone)| {
                            editor
                                .scene
                                .get(armature)
                                .and_then(|o| o.armature.as_ref())
                                .and_then(|a| a.bone(bone))
                                .map(|bone| bone.name.clone())
                        })
                        .unwrap_or_else(|| "No bone".to_string());
                    ui.label(
                        egui::RichText::new(truncate(&bone_name, 18))
                            .size(14.5)
                            .strong()
                            .color(TEXT),
                    );
                    return;
                }
                if editor.mode == Mode::Paint {
                    paint_strip(ui, editor);
                    return;
                }
                if editor.mode == Mode::Sculpt {
                    // Sculpt context strip, same fixed slot:
                    // brush size/strength sliders, symmetry
                    // toggles, and the live vertex count against
                    // the cap. Sliders are 48 tall like every
                    // other target in the strip.
                    ui.label(
                        egui::RichText::new(editor.sculpt_brush.label())
                            .size(14.5)
                            .strong()
                            .color(TEXT),
                    );
                    ui.add_space(10.0);
                    ui.label(egui::RichText::new("Size").size(13.5).color(MUTED));
                    ui.add_sized(
                        [150.0, 48.0],
                        egui::Slider::new(&mut editor.sculpt_radius, 0.05..=2.0).show_value(false),
                    );
                    ui.label(
                        egui::RichText::new(format!("{:.2}", editor.sculpt_radius))
                            .size(13.5)
                            .color(TEXT),
                    );
                    ui.add_space(8.0);
                    ui.label(egui::RichText::new("Strength").size(13.5).color(MUTED));
                    ui.add_sized(
                        [150.0, 48.0],
                        egui::Slider::new(&mut editor.sculpt_strength, 0.0..=1.0).show_value(false),
                    );
                    ui.label(
                        egui::RichText::new(format!("{:.2}", editor.sculpt_strength))
                            .size(13.5)
                            .color(TEXT),
                    );
                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(8.0);
                    ui.label(egui::RichText::new("Sym").size(13.5).color(MUTED));
                    ui.add_space(4.0);
                    for (axis, label) in ["X", "Y", "Z"].into_iter().enumerate() {
                        let active = [
                            editor.sculpt_symmetry.x,
                            editor.sculpt_symmetry.y,
                            editor.sculpt_symmetry.z,
                        ][axis];
                        if button(ui, label, 52.0, true, active).clicked() {
                            match axis {
                                0 => editor.sculpt_symmetry.x = !active,
                                1 => editor.sculpt_symmetry.y = !active,
                                _ => editor.sculpt_symmetry.z = !active,
                            }
                            editor.status = if editor.sculpt_symmetry.any() {
                                "Symmetry on — dabs mirror across the object origin".to_string()
                            } else {
                                "Symmetry off".to_string()
                            };
                        }
                        ui.add_space(2.0);
                    }
                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(8.0);
                    let count = editor.sculpt_vertex_count().unwrap_or(0);
                    if count < 500 {
                        // Pulse so the fix for invisible strokes
                        // is the first thing the thumb sees.
                        let pulse = (ui.input(|i| i.time) * 2.5).sin() > 0.0;
                        if button(ui, "Make Sculptable", 176.0, true, pulse).clicked() {
                            editor.make_sculptable();
                        }
                        ui.add_space(8.0);
                    }
                    let near_cap = count >= forge_core::SCULPT_WARN_VERTICES;
                    ui.label(
                        egui::RichText::new(format!("{count} / {MAX_SCULPT_VERTICES} verts"))
                            .size(14.5)
                            .strong()
                            .color(if near_cap { ORANGE } else { TEXT }),
                    );
                    return;
                }
                if editor.curve_edit_active() {
                    curve_strip(ui, editor);
                    return;
                }
                if editor.mode == Mode::Edit {
                    // Edit context strip, same fixed slot:
                    // element kind, select all/none, box toggle.
                    for (label, mode) in [
                        ("Vertex", SelectMode::Vertex),
                        ("Edge", SelectMode::Edge),
                        ("Face", SelectMode::Face),
                    ] {
                        if button(ui, label, 88.0, true, editor.select_mode == mode).clicked() {
                            editor.set_select_mode(mode);
                        }
                        ui.add_space(2.0);
                    }
                    if button(ui, "All", 72.0, true, false).clicked() {
                        editor.select_all_elements();
                    }
                    ui.add_space(2.0);
                    if button(ui, "None", 76.0, true, false).clicked() {
                        editor.select_no_elements();
                    }
                    ui.add_space(2.0);
                    if button(ui, "Box", 76.0, true, editor.box_select).clicked() {
                        editor.box_select = !editor.box_select;
                        editor.box_cancel();
                        editor.status = if editor.box_select {
                            "Box select on — drag a rectangle (selects through the mesh)"
                                .to_string()
                        } else {
                            "Box select off — drag orbits".to_string()
                        };
                    }
                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(8.0);
                    let name = editor
                        .scene
                        .selected_object()
                        .map(|o| o.name.clone())
                        .unwrap_or_default();
                    ui.label(
                        egui::RichText::new(format!(
                            "{} · {}",
                            truncate(&name, 16),
                            editor.selection_status()
                        ))
                        .size(14.5)
                        .strong()
                        .color(TEXT),
                    );
                    return;
                }
                // With the Environment column open, these live
                // at the top of that panel instead. Closed (the
                // default) or too narrow for the column, they
                // stay here so they are always reachable.
                if !(editor.scene_column && editor.environment_open) {
                    if primary_action(ui, Icon::Add, "Add", 104.0).clicked() {
                        editor.show_add = !editor.show_add;
                    }
                    ui.add_space(8.0);
                    let usable = editor.scene.selected.is_some();
                    tray(ui, |ui| {
                        if action(ui, Icon::Duplicate, "Duplicate", 132.0, usable, false).clicked()
                        {
                            if usable {
                                editor.duplicate_selected();
                            } else {
                                editor.status = "Select an object to duplicate".to_string();
                            }
                        }
                        if action(ui, Icon::Delete, "Delete", 112.0, usable, false).clicked() {
                            if usable {
                                editor.delete_selected();
                            } else {
                                editor.status = "Select an object to delete".to_string();
                            }
                        }
                    });
                    ui.add_space(8.0);
                }
                tray(ui, |ui| {
                    if action(ui, Icon::Reset, "Reset View", 140.0, true, false).clicked() {
                        editor.camera.reset();
                    }
                });
                ui.add_space(8.0);
                ui.separator();
                ui.add_space(8.0);
                let selected = editor
                    .scene
                    .selected_object()
                    .map(|o| o.name.clone())
                    .unwrap_or_else(|| "Nothing selected".to_string());
                ui.label(
                    egui::RichText::new(truncate(&selected, 22))
                        .size(14.5)
                        .strong()
                        .color(TEXT),
                );
            });
            // Status: last save / export / autosave message,
            // right-aligned and truncated to the space left.
            // Status wraps to two right-aligned lines instead of
            // truncating mid-word at the edge; it stays until the
            // next action replaces it.
            // Sculpt's strip is wider (sliders + symmetry +
            // vertex count), so the status gets less room
            // there instead of painting over the controls.
            let reserve = if matches!(editor.mode, Mode::Sculpt | Mode::Paint | Mode::Rig) {
                1180.0
            } else {
                720.0
            };
            let available = (rect.width() - reserve).max(120.0);
            let max_chars = ((available / 7.5) as usize).max(16);
            let lines = wrap_status(&editor.status, max_chars);
            let line_height = 17.0;
            let top = rect.center().y - line_height * (lines.len() as f32 - 1.0) / 2.0;
            for (index, line) in lines.iter().enumerate() {
                ui.painter().text(
                    pos2(rect.right() - 14.0, top + index as f32 * line_height),
                    Align2::RIGHT_CENTER,
                    line,
                    FontId::proportional(14.5),
                    TEXT,
                );
            }
        });
}

fn tool_rail(ui: &mut egui::Ui, editor: &mut Editor) {
    if !editor.show_tools {
        return;
    }
    let shown = egui::Panel::left("ainforge_tools")
        .default_size(LEFT_RAIL_W)
        .size_range(LEFT_RAIL_W..=LEFT_RAIL_MAX_W)
        .resizable(true)
        .frame(Frame::new().fill(BG))
        .show(ui, |ui| {
            let rect = ui.max_rect();
            ui.painter()
                .vline(rect.right(), rect.y_range(), Stroke::new(1.0, LINE));
            // The rail always scrolls vertically, in both modes:
            // edit mode has eleven tiles and short landscape
            // screens cannot fit even the six object tiles at
            // thumb size. Dragging a tile scrolls (ScrollSource
            // ::ALL forces drag-to-scroll on, touch or not); a
            // tap still clicks, egui separates the two by drag
            // distance. The press starts outside the viewport
            // rect, so the app never turns it into an orbit.
            // Each mode keeps its own scroll offset.
            let header = Rect::from_min_size(rect.min, vec2(rect.width(), 40.0));
            let close = Rect::from_center_size(header.center(), vec2(40.0, 36.0));
            if close_button(ui, close, "ainforge_close_tools") {
                editor.show_tools = false;
            }
            ui.allocate_rect(header, Sense::hover());
            egui::ScrollArea::vertical()
                .id_salt(match editor.mode {
                    Mode::Object => "ainforge_tools_object",
                    Mode::Edit => "ainforge_tools_edit",
                    Mode::Sculpt => "ainforge_tools_sculpt",
                    Mode::Paint => "ainforge_tools_paint",
                    Mode::Rig => "ainforge_tools_rig",
                })
                .auto_shrink([false, false])
                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible)
                .scroll_source(egui::scroll_area::ScrollSource::ALL)
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.spacing_mut().item_spacing = vec2(0.0, 0.0);
                    ui.add_space(2.0);
                    if editor.mode == Mode::Paint {
                        paint_rail(ui, editor);
                        return;
                    }
                    if editor.mode == Mode::Sculpt {
                        // Brushes in the same 76x64 tiles; size,
                        // strength, and symmetry live in the
                        // bottom strip. No remesh tile: remesh
                        // is not built, and a dead button would
                        // pretend otherwise (see ROADMAP).
                        rail_section(ui, "Brushes");
                        ui.add_space(8.0);
                        for (brush, icon) in [
                            (SculptBrush::Draw, Icon::BrushDraw),
                            (SculptBrush::Smooth, Icon::BrushSmooth),
                            (SculptBrush::Inflate, Icon::BrushInflate),
                            (SculptBrush::Flatten, Icon::BrushFlatten),
                            (SculptBrush::Pinch, Icon::BrushPinch),
                        ] {
                            if rail_tile_row(ui, brush.label(), icon, editor.sculpt_brush == brush)
                                .clicked()
                            {
                                editor.sculpt_brush = brush;
                                editor.status = match brush {
                                    SculptBrush::Draw => {
                                        "Draw — drag to build clay up along the surface"
                                    }
                                    SculptBrush::Smooth => {
                                        "Smooth — drag to relax bumps and spikes"
                                    }
                                    SculptBrush::Inflate => {
                                        "Inflate — drag to swell the surface outward"
                                    }
                                    SculptBrush::Flatten => {
                                        "Flatten — drag to level the surface to the touch plane"
                                    }
                                    SculptBrush::Pinch => {
                                        "Pinch — drag to pull vertices together and sharpen"
                                    }
                                }
                                .to_string();
                            }
                            ui.add_space(8.0);
                        }
                        ui.add_space(4.0);
                        return;
                    }
                    rail_section(ui, "Tools");
                    ui.add_space(8.0);
                    if editor.mode == Mode::Rig {
                        for (tool, label, icon) in [
                            (Tool::Select, "Select", Icon::Cursor),
                            (Tool::Move, "Move", Icon::Move),
                            (Tool::Rotate, "Rotate", Icon::Rotate),
                        ] {
                            if rail_tile_row(ui, label, icon, editor.rig_tool == tool).clicked() {
                                if tool == Tool::Move && editor.rig_submode == RigSubMode::Pose {
                                    editor.status =
                                        "Pose rotates bones — Move edits rest bones in Bones"
                                            .to_string();
                                } else {
                                    editor.rig_tool = tool;
                                }
                            }
                            ui.add_space(8.0);
                        }
                        ui.add_space(4.0);
                        return;
                    }
                    if editor.mode == Mode::Edit {
                        // Persistent tools first, mesh operators
                        // under their own heading. Same 76x64
                        // tile as object mode, so switching
                        // modes never moves the slot.
                        for (tool, label, icon) in [
                            (EditTool::Select, "Select", Icon::Cursor),
                            (EditTool::Move, "Move", Icon::Move),
                            (EditTool::Rotate, "Rotate", Icon::Rotate),
                            (EditTool::Scale, "Scale", Icon::Scale),
                        ] {
                            if rail_tile_row(ui, label, icon, editor.edit_tool == tool).clicked() {
                                editor.edit_tool = tool;
                                if tool != EditTool::Select {
                                    // Box select only owns drags in
                                    // Select; never leave it armed
                                    // behind a gizmo tool.
                                    editor.box_select = false;
                                    editor.box_cancel();
                                }
                                if editor.curve_edit_active()
                                    && matches!(tool, EditTool::Rotate | EditTool::Scale)
                                {
                                    editor.status =
                                        "Curve points move only — use Move, or Convert to Mesh for vertex tools"
                                            .to_string();
                                } else if tool != EditTool::Select
                                    && !editor.curve_edit_active()
                                    && editor.edit_selection.count(editor.select_mode) == 0
                                {
                                    editor.status = format!(
                                        "Select {} first, then drag the gizmo",
                                        editor.select_mode.label()
                                    );
                                }
                            }
                            ui.add_space(8.0);
                        }
                        if editor.curve_edit_active() {
                            return;
                        }
                        ui.add_space(8.0);
                        rail_section(ui, "Mesh");
                        ui.add_space(8.0);
                        for (op, label, icon) in [
                            (OpKind::Extrude, "Extrude", Icon::Extrude),
                            (OpKind::Inset, "Inset", Icon::Inset),
                            (OpKind::Bevel, "Bevel", Icon::Bevel),
                            (OpKind::LoopCut, "Loop Cut", Icon::LoopCut),
                            (OpKind::Merge, "Merge", Icon::Merge),
                            (OpKind::Fill, "Fill", Icon::Fill),
                            (OpKind::Delete, "Delete", Icon::Delete),
                        ] {
                            if rail_tile_row(ui, label, icon, false).clicked() {
                                editor.run_op(op);
                            }
                            ui.add_space(8.0);
                        }
                        ui.add_space(4.0);
                        return;
                    }
                    for (tool, label, icon) in [
                        (Tool::Select, "Select", Icon::Cursor),
                        (Tool::Move, "Move", Icon::Move),
                        (Tool::Rotate, "Rotate", Icon::Rotate),
                        (Tool::Scale, "Scale", Icon::Scale),
                        (Tool::Orbit, "Orbit", Icon::Orbit),
                        (Tool::Pan, "Pan", Icon::Pan),
                    ] {
                        if rail_tile_row(ui, label, icon, editor.tool == tool).clicked() {
                            if editor.tool != tool {
                                // The redo panel belongs to the old
                                // tool's drag; never leave it stale.
                                editor.redo_panel = None;
                            }
                            editor.tool = tool;
                            if tool == Tool::Scale && editor.selected_light().is_some() {
                                editor.status =
                                    "Lights have no scale — Move and Rotate work on them"
                                        .to_string();
                            }
                            if tool == Tool::Scale && editor.selected_camera().is_some() {
                                editor.status =
                                    "Cameras have no scale — Move and Rotate aim them".to_string();
                            }
                        }
                        ui.add_space(8.0);
                    }
                    ui.add_space(4.0);
                });
        });
    // The drag edge reaches into the 3D view; keep that strip
    // from also orbiting.
    let edge = shown.response.rect;
    editor.floating_rects.push(Rect::from_x_y_ranges(
        edge.right()..=edge.right() + RESIZE_GRAB,
        edge.y_range(),
    ));
}

/// Small centered group heading inside the left rail.
fn rail_section(ui: &mut egui::Ui, label: &str) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 20.0), Sense::hover());
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        label.to_uppercase(),
        FontId::proportional(11.0),
        MUTED,
    );
}

/// One left-rail tile, centered in the fixed rail width.
fn rail_tile_row(ui: &mut egui::Ui, label: &str, icon: Icon, active: bool) -> egui::Response {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = vec2(0.0, 0.0);
        ui.add_space(8.0);
        // Tiles stretch with the column as it is dragged wider.
        let width = (ui.available_width() - 8.0).max(76.0);
        tile(ui, vec2(width, 64.0), label, icon, active)
    })
    .inner
}

/// Docked sidebar: closed by default so the viewport keeps
/// the width. On studio screens the scene tree lives in the
/// Environment column, so the dock is just the panel tabs;
/// on surfaces too narrow for that column the outliner tree
/// stays on top of the dock or there would be no tree at all.
fn dock(ui: &mut egui::Ui, editor: &mut Editor) {
    if editor.panel.is_none() {
        return;
    }
    let shown = egui::Panel::right("ainforge_dock")
        .default_size(DOCK_W)
        .size_range(DOCK_MIN_W..=DOCK_MAX_W)
        .resizable(true)
        .frame(Frame::new().fill(BG))
        .show(ui, |ui| {
            let rect = ui.max_rect();
            ui.painter()
                .vline(rect.left(), rect.y_range(), Stroke::new(1.0, LINE));
            if editor.scene_column {
                egui::Panel::top("ainforge_dock_head")
                    .exact_size(48.0)
                    .resizable(false)
                    .frame(Frame::new().fill(BG).inner_margin(PANEL_PAD))
                    .show(ui, |ui| {
                        panel_title(ui, "Outliner");
                        let close = Rect::from_min_size(
                            pos2(rect.right() - 48.0, rect.top()),
                            vec2(48.0, 48.0),
                        );
                        if close_button(ui, close, "ainforge_close_sidebar") {
                            editor.set_panel(None);
                        }
                    });
            } else {
                let outliner_h = (rect.height() * 0.45).clamp(140.0, 260.0);
                egui::Panel::top("ainforge_outliner")
                    .exact_size(outliner_h)
                    .resizable(false)
                    .frame(Frame::new().fill(BG))
                    .show(ui, |ui| {
                        tree_panel(ui, editor);
                        // Drawn last so it stays above the outliner.
                        let close = Rect::from_min_size(
                            pos2(rect.right() - 48.0, rect.top()),
                            vec2(48.0, 48.0),
                        );
                        if close_button(ui, close, "ainforge_close_sidebar") {
                            editor.set_panel(None);
                        }
                    });
            }
            egui::Panel::top("ainforge_tabs")
                .exact_size(124.0)
                .resizable(false)
                .frame(Frame::new().fill(PANEL))
                .show(ui, |ui| dock_tabs(ui, editor));
            egui::CentralPanel::default()
                .frame(Frame::new().fill(BG))
                .show(ui, |ui| {
                    let Some(panel) = editor.panel else {
                        return;
                    };
                    // New tab content fades in.
                    let shown = ui.ctx().animate_bool_with_time(
                        egui::Id::unique(("ainforge_tab_content", panel as u8)),
                        true,
                        ANIM_S,
                    );
                    for other in DOCK_TABS {
                        if other.0 != panel {
                            ui.ctx().animate_bool_with_time(
                                egui::Id::unique(("ainforge_tab_content", other.0 as u8)),
                                false,
                                0.0,
                            );
                        }
                    }
                    ui.multiply_opacity(0.25 + 0.75 * shown);
                    match panel {
                        RightPanel::Props => props_panel(ui, editor),
                        RightPanel::Mods => mods_panel(ui, editor),
                        RightPanel::Mat => mat_panel(ui, editor),
                        RightPanel::Rig => rig_panel(ui, editor),
                        RightPanel::UV => uv_panel(ui, editor),
                        RightPanel::Assets => assets_panel(ui, editor),
                        RightPanel::Files => files_panel(ui, editor),
                        RightPanel::Gallery => gallery_panel(ui, editor),
                    }
                });
        });
    let edge = shown.response.rect;
    editor.floating_rects.push(Rect::from_x_y_ranges(
        edge.left() - RESIZE_GRAB..=edge.left(),
        edge.y_range(),
    ));
}

/// X button that hides a side panel.
fn close_button(ui: &mut egui::Ui, rect: Rect, id: &str) -> bool {
    let response = ui.interact(rect, egui::Id::unique(id), Sense::click());
    card(ui, rect, &response, true, false);
    let c = rect.center();
    let stroke = Stroke::new(2.0, TEXT);
    ui.painter()
        .line_segment([c + vec2(-6.0, -6.0), c + vec2(6.0, 6.0)], stroke);
    ui.painter()
        .line_segment([c + vec2(-6.0, 6.0), c + vec2(6.0, -6.0)], stroke);
    response.clicked()
}

/// Edge tabs on the 3D view that bring hidden side panels back.
fn reopen_tabs(ui: &mut egui::Ui, editor: &mut Editor) {
    let view = editor.viewport_rect;
    let size = vec2(34.0, 84.0);
    let y = view.center().y - size.y / 2.0;
    let tab = |ui: &mut egui::Ui, editor: &mut Editor, x: f32, label: &str, id: &str| {
        let rect = Rect::from_min_size(pos2(x, y), size);
        let response = ui.interact(rect, egui::Id::unique(id), Sense::click());
        card(ui, rect, &response, true, false);
        ui.painter().text(
            rect.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(20.0),
            ORANGE,
        );
        editor.floating_rects.push(rect);
        response.clicked()
    };
    if editor.mode != Mode::Object
        && !editor.show_tools
        && tab(ui, editor, view.left() + 4.0, ">", "ainforge_open_tools")
    {
        editor.show_tools = true;
    }
    if editor.panel.is_none() {
        // Vertical tab on the mid-right edge, clear of the view
        // cube above and the Reset View chip below. It keeps
        // the full 48-point touch width while taking far less
        // viewport width than the old horizontal button.
        let size = vec2(48.0, 120.0);
        let min = pos2(view.right() - size.x - 8.0, view.center().y - size.y / 2.0);
        let rect = Rect::from_min_size(min, size);
        let response = ui.interact(
            rect,
            egui::Id::unique("ainforge_open_sidebar"),
            Sense::click(),
        );
        card(ui, rect, &response, true, false);
        let galley =
            ui.painter()
                .layout_no_wrap("Outliner".to_string(), FontId::proportional(15.0), ORANGE);
        // Rotating -90 degrees around the galley's top-left
        // pivot makes the text read bottom-to-top; offset the
        // pivot so the rotated bounds stay centered in the tab.
        let text_size = galley.size();
        let pivot = rect.center() + vec2(-text_size.y / 2.0, text_size.x / 2.0);
        ui.painter().add(egui::Shape::Text(
            egui::epaint::TextShape::new(pivot, galley, ORANGE)
                .with_angle(-std::f32::consts::FRAC_PI_2),
        ));
        editor.floating_rects.push(rect);
        if response.clicked() {
            editor.set_panel(Some(RightPanel::Props));
        }
    }
}

const DOCK_TABS: [(RightPanel, &str, Icon); 8] = [
    (RightPanel::Props, "Object", Icon::Props),
    (RightPanel::Mods, "Mods", Icon::Mods),
    (RightPanel::Mat, "Mat", Icon::Mat),
    (RightPanel::Rig, "Rig", Icon::Bone),
    (RightPanel::UV, "UV", Icon::Props),
    (RightPanel::Assets, "Assets", Icon::Files),
    (RightPanel::Files, "Files", Icon::Files),
    (RightPanel::Gallery, "Gallery", Icon::Gallery),
];

fn dock_tabs(ui: &mut egui::Ui, editor: &mut Editor) {
    // Eight tabs in two rows of four: every tile stays at
    // least 48 points wide even at the minimum dock width.
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
        ui.add_space(4.0);
        for row in DOCK_TABS.chunks(4) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = vec2(4.0, 0.0);
                ui.add_space(6.0);
                let width = ((ui.available_width() - 18.0) / 4.0).max(48.0);
                for (panel, label, icon) in row {
                    let active = editor.panel == Some(*panel);
                    if tile(ui, vec2(width, 54.0), label, *icon, active).clicked() && !active {
                        editor.set_panel(Some(*panel));
                        if *panel == RightPanel::Files {
                            editor.refresh_files();
                            editor.save_as_name = editor.project_name.clone();
                        }
                        if *panel == RightPanel::Mat {
                            editor.refresh_texture_files(false);
                        }
                    }
                }
            });
        }
    });
}

fn tree_panel(ui: &mut egui::Ui, editor: &mut Editor) {
    right_panel_slot(ui, "ainforge_tree", |ui| {
        panel_title(ui, "Outliner");
        match editor.cap_warning() {
            Some(warning) => {
                ui.label(egui::RichText::new(warning).size(13.0).color(ORANGE));
                ui.add_space(6.0);
            }
            None => {
                ui.label(
                    egui::RichText::new(format!(
                        "{} meshes · {} curves · {} texts · {} empties · {} lights · {} cameras · {} armatures",
                        editor.mesh_count(),
                        editor
                            .scene
                            .objects()
                            .iter()
                            .filter(|o| o.is_curve())
                            .count(),
                        editor
                            .scene
                            .objects()
                            .iter()
                            .filter(|o| o.is_text())
                            .count(),
                        editor
                            .scene
                            .objects()
                            .iter()
                            .filter(|o| o.is_empty())
                            .count(),
                        editor.scene.lights().count(),
                        editor.scene.cameras().count(),
                        editor.scene.armatures().count()
                    ))
                    .size(13.0)
                    .color(MUTED),
                );
                ui.add_space(6.0);
            }
        }
        // Display order: depth-first from the roots, so
        // children sit under their parent whatever order the
        // scene stores them in.
        let mut rows: Vec<(ObjectId, usize)> = Vec::new();
        let mut visited: Vec<ObjectId> = Vec::new();
        let roots: Vec<ObjectId> = editor
            .scene
            .objects()
            .iter()
            .filter(|o| o.parent.is_none_or(|p| editor.scene.get(p).is_none()))
            .map(|o| o.id)
            .collect();
        for root in roots {
            collect_tree_rows(editor, root, 0, &mut rows, &mut visited);
        }
        // Anything unreachable (should not happen) still shows.
        for object in editor.scene.objects() {
            if !visited.contains(&object.id) {
                rows.push((object.id, 0));
            }
        }
        egui::ScrollArea::vertical().show(ui, |ui| {
            for (id, depth) in rows {
                let Some(object) = editor.scene.get(id) else {
                    continue;
                };
                let (name, kind, visible) = (object.name.clone(), object.kind, object.visible);
                let selected = editor.scene.selected == Some(id);
                let indent = (depth as f32 * 16.0).min(64.0);
                ui.horizontal(|ui| {
                    ui.add_space(indent);
                    // Every object has an eye now: hiding a
                    // camera removes its frustum and takes it
                    // out of the render-camera choice.
                    let has_eye = true;
                    let _ = kind;
                    let width = if has_eye {
                        ui.available_width() - 56.0
                    } else {
                        ui.available_width()
                    };
                    let (rect, response) =
                        ui.allocate_exact_size(vec2(width.max(48.0), 48.0), Sense::click());
                    if selected {
                        ui.painter().rect_filled(
                            rect,
                            egui::CornerRadius::same(RADIUS_CONTROL),
                            PANEL_2,
                        );
                        ui.painter().rect_stroke(
                            rect,
                            egui::CornerRadius::same(RADIUS_CONTROL),
                            Stroke::new(1.0, ORANGE),
                            StrokeKind::Inside,
                        );
                    }
                    let clip =
                        Rect::from_min_max(rect.min, pos2(rect.right() - 6.0, rect.bottom()));
                    ui.painter().with_clip_rect(clip).text(
                        pos2(rect.left() + 12.0, rect.center().y),
                        Align2::LEFT_CENTER,
                        match kind {
                            ObjectKind::Armature => format!("{name} · Armature"),
                            ObjectKind::Curve => format!("{name} · Curve"),
                            ObjectKind::Text => format!("{name} · Text"),
                            ObjectKind::Empty => format!("{name} · Empty"),
                            _ => name.clone(),
                        },
                        FontId::proportional(14.5),
                        if selected {
                            TEXT
                        } else if visible {
                            MUTED
                        } else {
                            LINE
                        },
                    );
                    if response.clicked() {
                        editor.commit_pending_edits();
                        if editor.mode != Mode::Object && editor.scene.selected != Some(id) {
                            // One object edits/sculpts at a time;
                            // picking another leaves the cage mode.
                            // Rig mode stays when picking another
                            // armature.
                            let keep_rig = editor.mode == Mode::Rig
                                && editor.scene.get(id).is_some_and(|o| o.is_armature());
                            if !keep_rig {
                                editor.exit_edit();
                            }
                        }
                        editor.scene.selected = Some(id);
                    }
                    if has_eye {
                        let icon = if visible { Icon::Eye } else { Icon::EyeOff };
                        if icon_button(ui, icon, !visible).clicked() {
                            editor.toggle_visible(id);
                        }
                    }
                });
            }
        });
    });
}

fn collect_tree_rows(
    editor: &Editor,
    id: ObjectId,
    depth: usize,
    rows: &mut Vec<(ObjectId, usize)>,
    visited: &mut Vec<ObjectId>,
) {
    if visited.contains(&id) {
        return;
    }
    visited.push(id);
    rows.push((id, depth));
    let children: Vec<ObjectId> = editor
        .scene
        .objects()
        .iter()
        .filter(|o| o.parent == Some(id))
        .map(|o| o.id)
        .collect();
    for child in children {
        collect_tree_rows(editor, child, depth + 1, rows, visited);
    }
}

fn props_panel(ui: &mut egui::Ui, editor: &mut Editor) {
    right_panel_slot(ui, "ainforge_props", |ui| {
        panel_title(ui, "Properties");
        egui::ScrollArea::vertical().show(ui, |ui| {
                let Some(id) = editor.scene.selected else {
                    ui.label(egui::RichText::new("Nothing selected").color(MUTED));
                    return;
                };
                let Some(object) = editor.scene.get(id) else {
                    return;
                };
                let kind = object.kind;
                match kind {
                    ObjectKind::Mesh(primitive) => {
                        ui.label(
                            egui::RichText::new(format!("Mesh · {}", primitive.label()))
                                .size(12.5)
                                .color(MUTED),
                        );
                        // Edit-mode state, honest about what
                        // export carries: OBJ/GLB the real shape,
                        // Roblox the primitive Part placeholder.
                        let object = editor.scene.get(id).expect("selected exists");
                        if let Some(mesh) = &object.edited_mesh {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Edited mesh · {} verts · {} faces",
                                    mesh.vertices.len(),
                                    mesh.faces.len()
                                ))
                                .size(12.5)
                                .color(MUTED),
                            );
                        }
                        if !object.modifiers.is_empty() {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} modifier{} (Mods panel)",
                                    object.modifiers.len(),
                                    if object.modifiers.len() == 1 { "" } else { "s" }
                                ))
                                .size(12.5)
                                .color(MUTED),
                            );
                        }
                        if object.is_edited() || object.has_active_modifiers() {
                            ui.label(
                                egui::RichText::new(
                                    "Roblox export keeps the Part placeholder; \
                                     OBJ/GLB carry the real shape.",
                                )
                                .size(12.0)
                                .color(MUTED),
                            );
                        }
                        if let Some(error) = editor.evaluated_error(id) {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Modifiers do not evaluate: {error}"
                                ))
                                .size(12.5)
                                .color(ORANGE),
                            );
                        }
                        ui.add_space(6.0);
                        name_editor(ui, editor, id);
                        ui.add_space(10.0);
                        transform_editor(ui, editor, id, true);
                        ui.separator();
                        ui.push_id("stacked_material", |ui| mat_body(ui, editor));
                        ui.separator();
                        ui.push_id("stacked_modifiers", |ui| mods_body(ui, editor));
                        ui.separator();
                        ui.add_space(10.0);
                        visible_checkbox(ui, editor, id);
                        ui.add_space(10.0);
                        parent_picker(ui, editor, id);
                    }
                    ObjectKind::Light(light_kind) => {
                        ui.label(
                            egui::RichText::new(format!("{} Light", light_kind.label()))
                                .size(12.5)
                                .color(MUTED),
                        );
                        ui.add_space(6.0);
                        name_editor(ui, editor, id);
                        ui.add_space(10.0);
                        transform_editor(ui, editor, id, false);
                        ui.label(
                            egui::RichText::new(
                                "Rotation aims sun/spot (shines along -Z).                                  Scale does not affect lights.",
                            )
                            .size(12.0)
                            .color(MUTED),
                        );
                        ui.add_space(10.0);
                        light_editor(ui, editor, id);
                        ui.add_space(10.0);
                        visible_checkbox(ui, editor, id);
                        ui.add_space(10.0);
                        parent_picker(ui, editor, id);
                    }
                    ObjectKind::Camera => {
                        ui.label(
                            egui::RichText::new("Camera")
                                .size(12.5)
                                .color(MUTED),
                        );
                        ui.label(
                            egui::RichText::new(
                                "Looks along -Z. Render uses the selected camera,                                  else the first visible one, at the current frame.",
                            )
                            .size(12.0)
                            .color(MUTED),
                        );
                        ui.add_space(6.0);
                        name_editor(ui, editor, id);
                        ui.add_space(10.0);
                        transform_editor(ui, editor, id, false);
                        ui.add_space(10.0);
                        camera_editor(ui, editor, id);
                        ui.add_space(10.0);
                        visible_checkbox(ui, editor, id);
                        ui.add_space(10.0);
                        parent_picker(ui, editor, id);
                    }
                    ObjectKind::Curve => curve_props(ui, editor, id),
                    ObjectKind::Text => text_props(ui, editor, id),
                    ObjectKind::Empty => {
                        ui.label(
                            egui::RichText::new("Empty · group / target")
                                .size(12.5)
                                .color(MUTED),
                        );
                        ui.label(
                            egui::RichText::new(
                                "No geometry and no export mesh. Parent objects to it, or use it as a constraint / IK target.",
                            )
                            .size(12.0)
                            .color(MUTED),
                        );
                        ui.add_space(6.0);
                        name_editor(ui, editor, id);
                        ui.add_space(10.0);
                        transform_editor(ui, editor, id, true);
                        ui.add_space(10.0);
                        visible_checkbox(ui, editor, id);
                        ui.add_space(10.0);
                        parent_picker(ui, editor, id);
                    }
                    ObjectKind::Armature => {
                        let bone_count = editor
                            .scene
                            .get(id)
                            .and_then(|o| o.armature.as_ref())
                            .map(|armature| armature.bones.len())
                            .unwrap_or(0);
                        ui.label(
                            egui::RichText::new(format!("Armature · {bone_count} bones"))
                                .size(12.5)
                                .color(MUTED),
                        );
                        ui.label(
                            egui::RichText::new(
                                "Rig mode edits/poses bones. Bound meshes follow                                  through the Rig panel binding, not parenting.                                  Scale scales the whole rig.",
                            )
                            .size(12.0)
                            .color(MUTED),
                        );
                        ui.add_space(6.0);
                        name_editor(ui, editor, id);
                        ui.add_space(10.0);
                        transform_editor(ui, editor, id, true);
                        ui.add_space(10.0);
                        if button(ui, "Open Rig Mode", 196.0, true, editor.mode == Mode::Rig)
                            .clicked()
                        {
                            editor.enter_rig();
                        }
                        ui.add_space(10.0);
                        visible_checkbox(ui, editor, id);
                        ui.add_space(10.0);
                        parent_picker(ui, editor, id);
                    }
                }
                constraints_section(ui, editor, id);
            });
    });
}

/// Modifier stack panel (right rail Mods): add, reorder,
/// enable, remove, edit parameters, apply. Every change is one
/// undo entry; parameter drags use the same pending-snapshot
/// pattern as Properties transforms, and the viewport updates
/// live through the revision-keyed evaluated cache.
fn mods_panel(ui: &mut egui::Ui, editor: &mut Editor) {
    right_panel_slot(ui, "ainforge_mods", |ui| mods_body(ui, editor));
}

fn mods_body(ui: &mut egui::Ui, editor: &mut Editor) {
    panel_title(ui, "Modifiers");
    let Some(id) = editor.selected_geometry() else {
        ui.label(
            egui::RichText::new(
                "Select a mesh, curve or text object to add modifiers. \\
                         Camera and Sun have none.",
            )
            .color(MUTED),
        );
        return;
    };
    if editor.pending_edit_for.is_some_and(|other| other != id) {
        editor.commit_pending_edits();
    }
    let name = editor
        .scene
        .get(id)
        .map(|o| o.name.clone())
        .unwrap_or_default();
    ui.label(
        egui::RichText::new(truncate(&name, 26))
            .size(15.0)
            .strong()
            .color(TEXT),
    );
    if editor.mode != Mode::Object {
        ui.label(
                egui::RichText::new(
                    "Edit/Sculpt/Paint work on the base mesh; geometry nodes then modifiers ghost behind it in teal. Apply bakes modifiers only.",
                )
                .size(13.0)
                .color(MUTED),
            );
        if button(
            ui,
            if editor.preview_modifiers_edit {
                "Ghost preview: On"
            } else {
                "Ghost preview: Off"
            },
            176.0,
            true,
            editor.preview_modifiers_edit,
        )
        .clicked()
        {
            editor.preview_modifiers_edit = !editor.preview_modifiers_edit;
            editor.revision += 1;
        }
    }
    if let Some(error) = editor.evaluated_error(id) {
        ui.label(
            egui::RichText::new(format!("Does not evaluate: {error}"))
                .size(12.5)
                .color(ORANGE),
        );
    } else if let Some(cached) = editor.eval_cache.get(&id) {
        if !cached.edit_cage && cached.dynamic {
            ui.label(
                egui::RichText::new(format!(
                    "Evaluated: {} verts · {} faces",
                    cached.vertex_count, cached.face_count
                ))
                .size(12.5)
                .color(MUTED),
            );
        }
    }
    ui.add_space(10.0);
    let geometry_nodes = editor
        .scene
        .get(id)
        .and_then(|object| object.geometry_nodes.as_ref())
        .map(|graph| graph.nodes.len());
    if button(
        ui,
        &match geometry_nodes {
            Some(count) => format!("Geometry Nodes · {count} nodes"),
            None => "Geometry Nodes".to_string(),
        },
        ui.available_width(),
        true,
        geometry_nodes.is_some(),
    )
    .clicked()
    {
        editor.open_geometry_editor();
        return;
    }
    ui.label(
        egui::RichText::new("Order: base → shape keys → skinning → geometry nodes → modifiers.")
            .size(12.0)
            .color(MUTED),
    );
    ui.add_space(10.0);

    // Deferred actions: buttons inside the scroll area
    // record intent, applied after it so parameter
    // widgets and stack mutations never borrow-fight.
    enum ModAction {
        Add(Modifier),
        Remove(usize),
        Move(usize, isize),
        Toggle(usize),
        CycleAxis(usize),
        ToggleMerge(usize),
        ToggleClip(usize),
        CycleLevels(usize),
        Apply,
    }
    let mut action: Option<ModAction> = None;

    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.label(egui::RichText::new("Add modifier").color(MUTED).size(13.0));
        ui.add_space(4.0);
        let at_cap = editor
            .scene
            .get(id)
            .is_some_and(|o| o.modifiers.len() >= 16);
        for row in [
            [
                ("Mirror", Modifier::mirror(Axis::X)),
                ("Array", Modifier::array(3, Vec3::new(2.2, 0.0, 0.0))),
            ],
            [
                ("Subdivide", Modifier::subdivide(1)),
                ("Solidify", Modifier::solidify(0.1)),
            ],
        ] {
            ui.horizontal(|ui| {
                for (label, modifier) in row {
                    if button(ui, label, 94.0, !at_cap, false).clicked() && !at_cap {
                        action = Some(ModAction::Add(modifier));
                    }
                }
            });
            ui.add_space(4.0);
        }
        if at_cap {
            ui.label(
                egui::RichText::new("Modifier limit reached (16 per object)")
                    .size(12.5)
                    .color(ORANGE),
            );
        }
        ui.add_space(8.0);
        ui.separator();
        ui.add_space(8.0);

        let stack: Vec<Modifier> = editor
            .scene
            .get(id)
            .map(|o| o.modifiers.clone())
            .unwrap_or_default();
        if stack.is_empty() {
            ui.label(
                egui::RichText::new(
                    "No modifiers yet. The base mesh stays \\
                             untouched until you apply the stack.",
                )
                .color(MUTED),
            );
        }

        // Snapshot before any parameter widget can mutate
        // the scene, only while interacting (same rule
        // as the Properties transform editor).
        let interacting = ui.input(|input| input.pointer.any_down())
            || ui.ctx().memory(|memory| memory.focused().is_some());
        // Clone only to start a pending edit; cloning the
        // whole scene every frame while the finger is down
        // cost real FPS on heavy meshes.
        let frame_before = if interacting && editor.pending_edit.is_none() {
            Some(editor.scene.clone())
        } else {
            None
        };
        let mut edit_started = false;
        let mut edit_changed = false;
        let mut edit_ended = false;

        for (index, modifier) in stack.iter().enumerate() {
            // Header: kind label + viewport enable toggle.
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(vec2(116.0, 48.0), Sense::hover());
                ui.painter().text(
                    pos2(rect.left() + 2.0, rect.center().y),
                    Align2::LEFT_CENTER,
                    format!("{}. {}", index + 1, modifier.kind.label()),
                    FontId::proportional(15.0),
                    if modifier.enabled { TEXT } else { MUTED },
                );
                if button(
                    ui,
                    if modifier.enabled { "On" } else { "Off" },
                    76.0,
                    true,
                    modifier.enabled,
                )
                .clicked()
                {
                    action = Some(ModAction::Toggle(index));
                }
            });

            // Parameters. Cycle/toggle buttons defer to
            // recorded actions; numeric DragValues mutate
            // live under the pending snapshot.
            match modifier.kind {
                ModifierKind::Mirror { axis, merge, clip } => {
                    ui.horizontal(|ui| {
                        if button(ui, &format!("Axis: {}", axis.label()), 94.0, true, false)
                            .clicked()
                        {
                            action = Some(ModAction::CycleAxis(index));
                        }
                        if button(ui, "Merge", 94.0, true, merge).clicked() {
                            action = Some(ModAction::ToggleMerge(index));
                        }
                    });
                    ui.add_space(4.0);
                    if button(ui, "Clip", 94.0, true, clip).clicked() {
                        action = Some(ModAction::ToggleClip(index));
                    }
                }
                ModifierKind::Array { .. } | ModifierKind::Solidify { .. } => {
                    if let Some(object) = editor.scene.get_mut(id) {
                        if let Some(live) = object.modifiers.get_mut(index) {
                            match &mut live.kind {
                                ModifierKind::Array { count, offset } => {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new("Count").color(MUTED).size(13.0),
                                        );
                                        let mut shown = *count as i64;
                                        let response = ui.add_sized(
                                            [132.0, 48.0],
                                            egui::DragValue::new(&mut shown)
                                                .speed(0.1)
                                                .range(1..=128),
                                        );
                                        if response.changed() {
                                            *count = shown.clamp(1, 128) as u32;
                                        }
                                        edit_started |= response.drag_started();
                                        edit_changed |= response.changed();
                                        edit_ended |=
                                            response.drag_stopped() || response.lost_focus();
                                    });
                                    for axis in 0..3 {
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                egui::RichText::new(AXIS_NAMES[axis])
                                                    .strong()
                                                    .color(AXIS_COLORS[axis]),
                                            );
                                            let range = wide_range(offset[axis], 100.0);
                                            let response = ui.add_sized(
                                                [140.0, 48.0],
                                                egui::DragValue::new(&mut offset[axis])
                                                    .speed(0.05)
                                                    .fixed_decimals(2)
                                                    .range(range),
                                            );
                                            edit_started |= response.drag_started();
                                            edit_changed |= response.changed();
                                            edit_ended |=
                                                response.drag_stopped() || response.lost_focus();
                                        });
                                    }
                                }
                                ModifierKind::Solidify { thickness } => {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new("Thick").color(MUTED).size(13.0),
                                        );
                                        let range = wide_range(*thickness, 2.0);
                                        let response = ui.add_sized(
                                            [132.0, 48.0],
                                            egui::DragValue::new(thickness)
                                                .speed(0.01)
                                                .fixed_decimals(2)
                                                .range(range),
                                        );
                                        if response.changed() && *thickness == 0.0 {
                                            // Zero thickness does
                                            // not evaluate; nudge
                                            // to the smallest step.
                                            *thickness = 0.01;
                                        }
                                        edit_started |= response.drag_started();
                                        edit_changed |= response.changed();
                                        edit_ended |=
                                            response.drag_stopped() || response.lost_focus();
                                    });
                                }
                                _ => {}
                            }
                        }
                    }
                }
                ModifierKind::Subdivide { levels } => {
                    if button(ui, &format!("Levels: {levels}"), 140.0, true, false).clicked() {
                        action = Some(ModAction::CycleLevels(index));
                    }
                    ui.label(
                        egui::RichText::new("Catmull-Clark, 1 or 2 levels")
                            .size(12.0)
                            .color(MUTED),
                    );
                }
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let can_up = index > 0;
                let can_down = index + 1 < stack.len();
                if button(ui, "Up", 56.0, can_up, false).clicked() && can_up {
                    action = Some(ModAction::Move(index, -1));
                }
                if button(ui, "Down", 64.0, can_down, false).clicked() && can_down {
                    action = Some(ModAction::Move(index, 1));
                }
                if button(ui, "Remove", 72.0, true, false).clicked() {
                    action = Some(ModAction::Remove(index));
                }
            });
            ui.add_space(10.0);
            ui.separator();
            ui.add_space(10.0);
        }

        if (edit_started || edit_changed) && editor.pending_edit.is_none() {
            editor.pending_edit = frame_before;
            editor.pending_edit_for = Some(id);
            editor.pending_label = "Edit modifier".to_string();
        }
        if edit_changed {
            editor.pending_edit_changed = true;
            // Live viewport update through the cache.
            editor.revision += 1;
            editor.status = editor.modifier_status(id, "Edit modifier");
        }
        if edit_ended {
            if let Some(before) = editor.pending_edit.take() {
                if editor.pending_edit_changed {
                    let label = editor.pending_label.clone();
                    editor.record(&label, before);
                }
            }
            editor.pending_edit_changed = false;
            editor.pending_edit_for = None;
        }

        let has_stack = !stack.is_empty();
        if button(ui, "Apply all modifiers", 176.0, has_stack, false).clicked() && has_stack {
            action = Some(ModAction::Apply);
        }
        if has_stack {
            ui.label(
                egui::RichText::new(
                    "Apply bakes the stack into the mesh. \\
                             Undo brings the stack back.",
                )
                .size(12.0)
                .color(MUTED),
            );
        }
    });

    match action {
        Some(ModAction::Add(modifier)) => editor.add_modifier(modifier),
        Some(ModAction::Remove(index)) => editor.remove_modifier(index),
        Some(ModAction::Move(index, delta)) => editor.move_modifier(index, delta),
        Some(ModAction::Toggle(index)) => editor.toggle_modifier(index),
        Some(ModAction::Apply) => editor.apply_modifiers(),
        Some(ModAction::CycleAxis(index)) => {
            editor.commit_pending_edits();
            editor.mutate("Edit modifier", |scene| {
                if let Some(ModifierKind::Mirror { axis, .. }) = scene
                    .get_mut(id)
                    .and_then(|o| o.modifiers.get_mut(index))
                    .map(|m| &mut m.kind)
                {
                    *axis = match axis {
                        Axis::X => Axis::Y,
                        Axis::Y => Axis::Z,
                        Axis::Z => Axis::X,
                    };
                }
            });
            editor.status = editor.modifier_status(id, "Edit modifier");
        }
        Some(ModAction::ToggleMerge(index)) => {
            editor.commit_pending_edits();
            editor.mutate("Edit modifier", |scene| {
                if let Some(ModifierKind::Mirror { merge, .. }) = scene
                    .get_mut(id)
                    .and_then(|o| o.modifiers.get_mut(index))
                    .map(|m| &mut m.kind)
                {
                    *merge = !*merge;
                }
            });
            editor.status = editor.modifier_status(id, "Edit modifier");
        }
        Some(ModAction::ToggleClip(index)) => {
            editor.commit_pending_edits();
            editor.mutate("Edit modifier", |scene| {
                if let Some(ModifierKind::Mirror { clip, .. }) = scene
                    .get_mut(id)
                    .and_then(|o| o.modifiers.get_mut(index))
                    .map(|m| &mut m.kind)
                {
                    *clip = !*clip;
                }
            });
            editor.status = editor.modifier_status(id, "Edit modifier");
        }
        Some(ModAction::CycleLevels(index)) => {
            editor.commit_pending_edits();
            editor.mutate("Edit modifier", |scene| {
                if let Some(ModifierKind::Subdivide { levels }) = scene
                    .get_mut(id)
                    .and_then(|o| o.modifiers.get_mut(index))
                    .map(|m| &mut m.kind)
                {
                    *levels = if *levels >= 2 { 1 } else { 2 };
                }
            });
            editor.status = editor.modifier_status(id, "Edit modifier");
        }
        None => {}
    }
}

/// Linear RGBA to a display swatch color.
fn swatch_color(rgba: [f32; 4]) -> Color32 {
    let [r, g, b, a] = egui::Rgba::from_rgba_unmultiplied(rgba[0], rgba[1], rgba[2], rgba[3])
        .to_srgba_unmultiplied();
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

/// One 48-tall slider row with its label above. Returns changed.
fn labeled_slider(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
) -> bool {
    ui.label(egui::RichText::new(label).color(MUTED).size(13.0));
    ui.add_sized(
        [ui.available_width(), 48.0],
        egui::Slider::new(value, range).fixed_decimals(2),
    )
    .changed()
}

/// Material panel (right rail Mat): slots on the selected mesh,
/// the scene material library, PBR fields, presets, texture.
/// Every change is one undo entry; sliders/colors use the
/// pending-snapshot pattern and commit when interaction ends.
fn mat_panel(ui: &mut egui::Ui, editor: &mut Editor) {
    right_panel_slot(ui, "ainforge_mat", |ui| mat_body(ui, editor));
}

fn mat_body(ui: &mut egui::Ui, editor: &mut Editor) {
    panel_title(ui, "Materials");
    egui::ScrollArea::vertical().show(ui, |ui| {
            let interacting = ui.input(|input| input.pointer.any_down())
                || ui.ctx().memory(|memory| memory.focused().is_some());
            editor.commit_pending_when_idle(interacting);
            let frame_before = if interacting || editor.pending_edit.is_some() {
                Some(editor.scene.clone())
            } else {
                None
            };

            // -- slots on the selected geometry --
            match editor.selected_geometry() {
                Some(mesh_id) => {
                    let (name, slots) = editor
                        .scene
                        .get(mesh_id)
                        .map(|o| (o.name.clone(), o.material_slots.clone()))
                        .unwrap_or_default();
                    ui.label(
                        egui::RichText::new(format!("Slots · {}", truncate(&name, 18)))
                            .size(13.0)
                            .color(MUTED),
                    );
                    ui.add_space(4.0);
                    for (index, material_id) in slots.iter().enumerate() {
                        let material = editor.scene.material(*material_id);
                        let (label, color) = match material {
                            Some(material) => (
                                format!("{} · {}", index + 1, truncate(&material.name, 16)),
                                swatch_color(material.base_color),
                            ),
                            None => (format!("{} · missing", index + 1), LINE),
                        };
                        let active = editor.active_slot == index;
                        let (rect, response) = ui
                            .allocate_exact_size(vec2(ui.available_width(), 48.0), Sense::click());
                        ui.painter().rect_filled(
                            rect,
                            egui::CornerRadius::same(RADIUS_CONTROL),
                            PANEL,
                        );
                        if active {
                            ui.painter().rect_stroke(
                                rect,
                                egui::CornerRadius::same(RADIUS_CONTROL),
                                Stroke::new(1.2, ORANGE),
                                StrokeKind::Inside,
                            );
                        }
                        let swatch = Rect::from_min_size(
                            pos2(rect.left() + 8.0, rect.center().y - 11.0),
                            vec2(22.0, 22.0),
                        );
                        ui.painter()
                            .rect_filled(swatch, egui::CornerRadius::same(5), color);
                        ui.painter().text(
                            pos2(rect.left() + 40.0, rect.center().y),
                            Align2::LEFT_CENTER,
                            label,
                            FontId::proportional(14.0),
                            if active { TEXT } else { MUTED },
                        );
                        if response.clicked() {
                            editor.active_slot = index;
                            editor.active_material = Some(*material_id);
                        }
                        ui.add_space(4.0);
                    }
                    ui.horizontal(|ui| {
                        if button(ui, "+ Slot", 94.0, true, false).clicked() {
                            editor.add_slot();
                        }
                        if button(ui, "Remove", 94.0, slots.len() > 1, false).clicked() {
                            editor.remove_active_slot();
                        }
                    });
                    ui.add_space(4.0);
                    if button(
                        ui,
                        "Assign slot to selected faces",
                        ui.available_width(),
                        editor.mode == Mode::Edit && editor.selected_mesh().is_some(),
                        false,
                    )
                    .clicked()
                    {
                        editor.assign_slot_to_selection();
                    }
                    ui.label(
                        egui::RichText::new(
                            "Edit mode: select faces, tap Assign. \
                                 UVs are box-projected.",
                        )
                        .size(12.0)
                        .color(MUTED),
                    );
                }
                None => {
                    ui.label(
                        egui::RichText::new(
                            "Select a mesh, curve or text to see its material slots. \
                                 The library below still edits.",
                        )
                        .size(12.5)
                        .color(MUTED),
                    );
                }
            }

            ui.add_space(12.0);
            ui.label(egui::RichText::new("Library").size(13.0).color(MUTED));
            ui.add_space(4.0);
            let active_id = editor.active_material_id();
            let materials: Vec<(MaterialId, String, [f32; 4], bool, usize)> = editor
                .scene
                .materials()
                .iter()
                .map(|material| {
                    (
                        material.id,
                        material.name.clone(),
                        material.base_color,
                        material.texture.is_some(),
                        editor.scene.material_use_count(material.id),
                    )
                })
                .collect();
            for (id, name, base_color, has_texture, uses) in materials {
                let active = active_id == Some(id);
                let (rect, response) =
                    ui.allocate_exact_size(vec2(ui.available_width(), 48.0), Sense::click());
                ui.painter()
                    .rect_filled(rect, egui::CornerRadius::same(RADIUS_CONTROL), PANEL);
                if active {
                    ui.painter().rect_stroke(
                        rect,
                        egui::CornerRadius::same(RADIUS_CONTROL),
                        Stroke::new(1.2, ORANGE),
                        StrokeKind::Inside,
                    );
                }
                let swatch = Rect::from_min_size(
                    pos2(rect.left() + 8.0, rect.center().y - 11.0),
                    vec2(22.0, 22.0),
                );
                ui.painter().rect_filled(
                    swatch,
                    egui::CornerRadius::same(5),
                    swatch_color(base_color),
                );
                ui.painter().text(
                    pos2(rect.left() + 40.0, rect.center().y),
                    Align2::LEFT_CENTER,
                    format!(
                        "{}{} · {uses} slot{}",
                        truncate(&name, 13),
                        if has_texture { " (tex)" } else { "" },
                        if uses == 1 { "" } else { "s" }
                    ),
                    FontId::proportional(13.5),
                    if active { TEXT } else { MUTED },
                );
                if response.clicked() {
                    editor.commit_pending_edits();
                    editor.active_material = Some(id);
                }
                ui.add_space(4.0);
            }
            ui.horizontal(|ui| {
                if button(ui, "+ New", 94.0, true, false).clicked() {
                    editor.new_material();
                }
                if button(ui, "Delete", 94.0, true, false).clicked() {
                    editor.delete_active_material();
                }
            });
            ui.add_space(4.0);
            if button(
                ui,
                "Use in active slot",
                ui.available_width(),
                editor.selected_geometry().is_some(),
                false,
            )
            .clicked()
            {
                editor.use_material_in_active_slot();
            }

            // -- active material fields --
            let Some(material_id) = editor.active_material_id() else {
                return;
            };
            let Some(material) = editor.scene.material(material_id).cloned() else {
                return;
            };
            ui.add_space(12.0);
            // Name (same commit pattern as object rename).
            if editor.material_name_for != Some(material_id) {
                editor.material_name_edit = material.name.clone();
                editor.material_name_for = Some(material_id);
            }
            ui.label(egui::RichText::new("Name").color(MUTED).size(13.0));
            let name_response = ui.add_sized(
                [ui.available_width(), 48.0],
                egui::TextEdit::singleline(&mut editor.material_name_edit),
            );
            if name_response.lost_focus() {
                let new_name = editor.material_name_edit.trim().to_string();
                if new_name.is_empty() {
                    editor.status = "Material name cannot be empty".to_string();
                } else if new_name != material.name {
                    editor.commit_pending_edits();
                    editor.mutate("Rename material", |scene| {
                        if let Some(material) = scene.material_mut(material_id) {
                            material.name = new_name;
                        }
                    });
                }
                editor.material_name_edit = editor
                    .scene
                    .material(material_id)
                    .map(|m| m.name.clone())
                    .unwrap_or_default();
            }

            // Node graph entry: full-screen canvas. When a
            // graph is on, it drives shading and the flat
            // fields below are the fallback / bake source.
            ui.add_space(8.0);
            let nodes_on = material.node_graph.is_some();
            if button(
                ui,
                if nodes_on {
                    "Nodes: On — Edit"
                } else {
                    "Nodes: Off — Create"
                },
                ui.available_width(),
                true,
                nodes_on,
            )
            .clicked()
            {
                editor.open_node_editor(material_id);
                return;
            }
            if nodes_on {
                ui.label(
                    egui::RichText::new(
                        "Node graph drives shading. Flat fields below are the fallback if the graph breaks; GLB/OBJ bake a sample of the graph.",
                    )
                    .size(12.0)
                    .color(MUTED),
                );
            }

            // Local copies; write back on change so the
            // pending snapshot stays the pre-edit scene.
            let mut base_color = material.base_color;
            let mut metallic = material.metallic;
            let mut roughness = material.roughness;
            let mut emissive = [
                material.emissive[0],
                material.emissive[1],
                material.emissive[2],
                1.0,
            ];
            let mut emissive_strength = material.emissive_strength;
            let mut changed = false;
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Base color").color(MUTED).size(13.0));
                changed |= ui
                    .color_edit_button_rgba_unmultiplied(&mut base_color)
                    .changed();
            });
            changed |= labeled_slider(ui, "Metallic", &mut metallic, 0.0..=1.0);
            changed |= labeled_slider(ui, "Roughness", &mut roughness, 0.0..=1.0);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Emissive").color(MUTED).size(13.0));
                changed |= ui
                    .color_edit_button_rgba_unmultiplied(&mut emissive)
                    .changed();
            });
            let strength_max = emissive_strength.max(10.0);
            changed |= labeled_slider(
                ui,
                "Emissive strength",
                &mut emissive_strength,
                0.0..=strength_max,
            );
            if changed {
                if let Some(material) = editor.scene.material_mut(material_id) {
                    material.base_color = base_color.map(|v| v.clamp(0.0, 1.0));
                    material.metallic = metallic.clamp(0.0, 1.0);
                    material.roughness = roughness.clamp(0.0, 1.0);
                    material.emissive = [
                        emissive[0].clamp(0.0, 1.0),
                        emissive[1].clamp(0.0, 1.0),
                        emissive[2].clamp(0.0, 1.0),
                    ];
                    material.emissive_strength = emissive_strength.clamp(0.0, 100.0);
                }
                editor.note_pending_change("Edit material", &frame_before);
            }

            ui.add_space(10.0);
            ui.label(egui::RichText::new("Presets").color(MUTED).size(13.0));
            ui.add_space(4.0);
            let short_labels = ["Plastic", "Metal", "Gold", "Glass", "Neon", "Clay"];
            for (row, presets) in MATERIAL_PRESETS.chunks(2).enumerate() {
                ui.horizontal(|ui| {
                    for (column, preset) in presets.iter().enumerate() {
                        if button(ui, short_labels[row * 2 + column], 94.0, true, false).clicked() {
                            editor.commit_pending_edits();
                            let preset = *preset;
                            editor.mutate(&format!("Preset {}", preset.label), |scene| {
                                if let Some(material) = scene.material_mut(material_id) {
                                    material.apply_preset(&preset);
                                }
                            });
                            editor.status = if preset.label == "Glass" {
                                "Glass preset — transparent blend, no refraction".to_string()
                            } else {
                                format!("{} preset applied", preset.label)
                            };
                        }
                    }
                });
                ui.add_space(4.0);
            }

            // -- texture --
            ui.add_space(8.0);
            ui.label(egui::RichText::new("Texture").color(MUTED).size(13.0));
            match &material.texture {
                Some(texture) => {
                    ui.label(
                        egui::RichText::new(format!(
                            "{}x{} {} · {} KiB embedded",
                            texture.width,
                            texture.height,
                            texture.format.label(),
                            texture.encoded.len() / 1024
                        ))
                        .size(12.5)
                        .color(TEXT),
                    );
                    if button(ui, "Clear texture", ui.available_width(), true, false).clicked() {
                        editor.clear_texture();
                    }
                }
                None => {
                    ui.label(
                        egui::RichText::new(
                            "No texture. Tap Choose image and pick a PNG/JPG. \
                                 Max 1024px, 1 MiB embedded.",
                        )
                        .size(12.0)
                        .color(MUTED),
                    );
                }
            }
            ui.add_space(4.0);
            if button(
                ui,
                "Choose image…",
                ui.available_width(),
                editor.phase7.picker_waiting.is_none(),
                true,
            )
            .clicked()
            {
                editor.open_system_picker(crate::picker::PickerKind::Texture);
            }
            ui.add_space(4.0);
            if button(ui, "Refresh image list", ui.available_width(), true, false).clicked() {
                editor.refresh_texture_files(true);
            }
            let files = editor.texture_files.clone();
            for path in files {
                let label = path
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                if button(ui, &truncate(&label, 26), ui.available_width(), true, false).clicked() {
                    editor.import_texture(path);
                }
                ui.add_space(4.0);
            }
            ui.label(
                egui::RichText::new("Or type a file path")
                    .size(12.5)
                    .color(MUTED),
            );
            ui.add_sized(
                [ui.available_width(), 48.0],
                egui::TextEdit::singleline(&mut editor.texture_path_edit)
                    .hint_text("/path/to/image.png"),
            );
            if button(ui, "Load path", ui.available_width(), true, false).clicked() {
                let typed = editor.texture_path_edit.trim().to_string();
                if typed.is_empty() {
                    editor.status = "Type an image path first".to_string();
                } else {
                    editor.import_texture(PathBuf::from(typed));
                }
            }
        });
}

/// Camera lens editor (Props): FOV/near/far sliders with the
/// same pending-snapshot undo pattern as lights, plus the
/// look-through toggle.
fn camera_editor(ui: &mut egui::Ui, editor: &mut Editor, id: ObjectId) {
    let interacting = ui.input(|input| input.pointer.any_down())
        || ui.ctx().memory(|memory| memory.focused().is_some());
    editor.commit_pending_when_idle(interacting);
    let frame_before = if interacting || editor.pending_edit.is_some() {
        Some(editor.scene.clone())
    } else {
        None
    };
    let Some(settings) = editor.scene.get(id).and_then(|o| o.camera) else {
        return;
    };
    let (mut fov_deg, mut near, mut far) = (settings.fov_deg, settings.near, settings.far);
    let mut changed = false;
    changed |= labeled_slider(ui, "FOV (deg)", &mut fov_deg, 10.0..=120.0);
    changed |= labeled_slider(ui, "Near", &mut near, 0.01..=10.0);
    let far_max = far.max(200.0);
    changed |= labeled_slider(ui, "Far", &mut far, 0.1..=far_max);
    if changed {
        if let Some(object) = editor.scene.get_mut(id) {
            if let Some(settings) = &mut object.camera {
                settings.fov_deg = fov_deg.clamp(10.0, 120.0);
                settings.near = near.clamp(0.01, 10.0);
                // Far stays past near whatever the sliders did.
                settings.far = far.clamp(settings.near + 0.01, 1000.0);
            }
        }
        editor.note_pending_change("Edit camera", &frame_before);
    }
    ui.add_space(6.0);
    let looking = editor.look_through == Some(id);
    if button(
        ui,
        if looking {
            "Look Through: On"
        } else {
            "Look Through Camera"
        },
        ui.available_width(),
        true,
        looking,
    )
    .clicked()
    {
        editor.toggle_look_through(id);
    }
    ui.add_space(6.0);
    if button(
        ui,
        if editor.show_frustum {
            "Frustum: On"
        } else {
            "Frustum: Off"
        },
        ui.available_width(),
        true,
        editor.show_frustum,
    )
    .clicked()
    {
        editor.show_frustum = !editor.show_frustum;
    }
}

/// Light parameter editor for Props. Same pending-snapshot
/// pattern as the Mat panel; one undo entry per drag.
fn light_editor(ui: &mut egui::Ui, editor: &mut Editor, id: ObjectId) {
    let interacting = ui.input(|input| input.pointer.any_down())
        || ui.ctx().memory(|memory| memory.focused().is_some());
    editor.commit_pending_when_idle(interacting);
    let frame_before = if interacting || editor.pending_edit.is_some() {
        Some(editor.scene.clone())
    } else {
        None
    };
    let Some(object) = editor.scene.get(id) else {
        return;
    };
    let (Some(kind), Some(light)) = (object.light_kind(), object.light) else {
        return;
    };
    let mut color = [light.color[0], light.color[1], light.color[2], 1.0];
    let mut strength = light.strength;
    let mut radius = light.radius;
    let mut cone_deg = light.cone_deg;
    let mut cast_shadow = light.cast_shadow;
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("Color").color(MUTED).size(13.0));
        changed |= ui.color_edit_button_rgba_unmultiplied(&mut color).changed();
    });
    let strength_max = strength.max(5.0);
    changed |= labeled_slider(ui, "Strength", &mut strength, 0.0..=strength_max);
    if kind != LightKind::Sun {
        let radius_max = radius.max(50.0);
        changed |= labeled_slider(ui, "Radius", &mut radius, 0.5..=radius_max);
    }
    if kind == LightKind::Spot {
        changed |= labeled_slider(ui, "Cone (deg)", &mut cone_deg, 1.0..=89.0);
    }
    if kind == LightKind::Point {
        ui.label(
            egui::RichText::new(
                "Point lights do not cast shadows (cube shadow maps cost six renders).",
            )
            .size(12.0)
            .color(MUTED),
        );
    } else if ui.checkbox(&mut cast_shadow, "Cast shadow").changed() {
        changed = true;
    }
    if changed {
        if let Some(object) = editor.scene.get_mut(id) {
            if let Some(light) = &mut object.light {
                light.color = [
                    color[0].clamp(0.0, 1.0),
                    color[1].clamp(0.0, 1.0),
                    color[2].clamp(0.0, 1.0),
                ];
                light.strength = strength.clamp(0.0, 1000.0);
                light.radius = radius.clamp(0.1, 1000.0);
                light.cone_deg = cone_deg.clamp(1.0, 89.0);
                light.cast_shadow = cast_shadow;
            }
        }
        editor.note_pending_change("Edit light", &frame_before);
    }
    // Honest render rank: past the caps this light does not
    // shade / cast until an earlier one hides or deletes.
    let visible: Vec<ObjectId> = editor
        .scene
        .objects()
        .iter()
        .filter(|o| o.is_light() && editor.scene.effectively_visible(o.id))
        .map(|o| o.id)
        .collect();
    if let Some(rank) = visible.iter().position(|&light_id| light_id == id) {
        if rank >= MAX_LIGHTS {
            ui.label(
                egui::RichText::new(format!(
                    "Light {} of {} visible — only the first {MAX_LIGHTS} shade.",
                    rank + 1,
                    visible.len()
                ))
                .size(12.0)
                .color(ORANGE),
            );
        } else if cast_shadow && kind != LightKind::Point {
            let casters: Vec<ObjectId> = visible
                .iter()
                .take(MAX_LIGHTS)
                .copied()
                .filter(|&light_id| {
                    editor.scene.get(light_id).is_some_and(|o| {
                        o.light_kind() != Some(LightKind::Point)
                            && o.light.is_some_and(|light| light.cast_shadow)
                    })
                })
                .collect();
            if let Some(caster_rank) = casters.iter().position(|&light_id| light_id == id) {
                if caster_rank >= MAX_SHADOW_LIGHTS {
                    ui.label(
                        egui::RichText::new(format!(
                            "Shadow caster {} — only the first {MAX_SHADOW_LIGHTS} cast.",
                            caster_rank + 1
                        ))
                        .size(12.0)
                        .color(ORANGE),
                    );
                }
            }
        }
    }
}

/// Render dialog: resolution + quality, then one offscreen
/// frame saved to Downloads/AinForge. Single-frame GPU render,
/// so status is before/after; there is no mid-render cancel.
fn render_dialog(ctx: &egui::Context, editor: &mut Editor) {
    let response = egui::Area::new(egui::Id::unique("ainforge_render"))
        .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            floating_frame().show(ui, |ui| {
                ui.set_width(340.0);
                panel_title(ui, "Render PNG");
                ui.label(egui::RichText::new("Resolution").size(13.0).color(MUTED));
                ui.horizontal(|ui| {
                    for (index, (label, _, _)) in RENDER_RESOLUTIONS.iter().enumerate() {
                        if button(ui, label, 104.0, true, editor.render_resolution == index)
                            .clicked()
                        {
                            editor.render_resolution = index;
                        }
                    }
                });
                ui.add_space(8.0);
                ui.label(
                    egui::RichText::new("Quality (shadow map size)")
                        .size(13.0)
                        .color(MUTED),
                );
                ui.horizontal(|ui| {
                    for quality in Quality::ALL {
                        if button(
                            ui,
                            quality.short_label(),
                            104.0,
                            true,
                            editor.render_quality == quality,
                        )
                        .clicked()
                        {
                            editor.render_quality = quality;
                        }
                    }
                });
                ui.label(
                    egui::RichText::new(format!(
                        "{} · shadow {}px",
                        editor.render_quality.label(),
                        editor.render_quality.shadow_map_size()
                    ))
                    .size(12.5)
                    .color(MUTED),
                );
                ui.add_space(6.0);
                let (_, render_camera_name) = editor.render_view_camera();
                ui.label(
                    egui::RichText::new(match &render_camera_name {
                        Some(name) => format!(
                            "Renders through {name} at frame {}. Saves to Downloads/AinForge.",
                            editor.key_frame()
                        ),
                        None => "No camera object — renders the viewport camera. \
                                 Saves to Downloads/AinForge."
                            .to_string(),
                    })
                    .size(12.5)
                    .color(MUTED),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if button(ui, "Render", 164.0, true, false).clicked() {
                        let (_, width, height) = RENDER_RESOLUTIONS[editor.render_resolution];
                        editor.commit_pending_edits();
                        editor.render_request = Some(RenderRequest {
                            width,
                            height,
                            quality: editor.render_quality,
                        });
                        editor.show_render = false;
                        editor.status = format!("Rendering {width}x{height}…");
                    }
                    if button(ui, "Close", 164.0, true, false).clicked() {
                        editor.show_render = false;
                    }
                });
            });
        });
    editor.floating_rects.push(response.response.rect);
}

/// How far in front of the eye the camera gizmo is drawn.
const CAMERA_GIZMO_DEPTH: f32 = 1.2;

/// Camera frustum gizmos: near/far rectangles and connectors
/// from the real lens (depth capped so it stays
/// small), orange when selected, name under the eye. The
/// camera being looked through does not draw its own frustum.
fn draw_camera_frustums(ui: &egui::Ui, editor: &Editor) {
    if editor.mode != Mode::Object || !editor.show_frustum {
        return;
    }
    let painter = ui.painter().with_clip_rect(editor.viewport_rect);
    let frame = editor.preview_frame();
    let aspect = if editor.viewport_rect.height() > 1.0 {
        editor.viewport_rect.width() / editor.viewport_rect.height()
    } else {
        16.0 / 9.0
    };
    for object in editor.scene.cameras() {
        if !editor.scene.effectively_visible(object.id) || editor.look_through == Some(object.id) {
            continue;
        }
        let Some(settings) = object.camera else {
            continue;
        };
        let world = editor.scene.world_matrix_at(object.id, frame);
        let corners = settings.frustum_corners(world, aspect, settings.far.min(CAMERA_GIZMO_DEPTH));
        let selected = editor.scene.selected == Some(object.id);
        let color = if selected { ORANGE } else { MUTED };
        let stroke = Stroke::new(if selected { 1.6 } else { 1.1 }, color.gamma_multiply(0.75));
        let screen: Vec<Option<Pos2>> = corners
            .iter()
            .map(|corner| editor.project_to_screen(*corner))
            .collect();
        // Near rectangle, far rectangle, four connectors.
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
        for (a, b) in edges {
            if let (Some(a), Some(b)) = (screen[a], screen[b]) {
                painter.line_segment([a, b], stroke);
            }
        }
        if let Some(eye) = editor.project_to_screen(world.transform_point3(Vec3::ZERO)) {
            painter.circle_filled(eye, 3.0, color);
            painter.text(
                eye + vec2(0.0, 24.0),
                Align2::CENTER_CENTER,
                &object.name,
                FontId::proportional(13.0),
                if selected { ORANGE } else { MUTED },
            );
        }
    }
}

/// Light icons in the viewport: sun rays, point ring, spot
/// cone, plus a direction tick for sun/spot. Selected is
/// orange; hidden lights do not draw (the Tree eye shows them).
fn draw_light_icons(ui: &egui::Ui, editor: &Editor) {
    if editor.mode != Mode::Object {
        return;
    }
    let painter = ui.painter().with_clip_rect(editor.viewport_rect);
    let frame = editor.preview_frame();
    for object in editor.scene.objects() {
        let Some(kind) = object.light_kind() else {
            continue;
        };
        if !editor.scene.effectively_visible(object.id) {
            continue;
        }
        let position = editor.scene.world_location_at(object.id, frame);
        let Some(center) = editor.project_to_screen(position) else {
            continue;
        };
        if !editor.viewport_rect.contains(center) {
            continue;
        }
        let selected = editor.scene.selected == Some(object.id);
        let color = if selected { ORANGE } else { TEXT };
        let stroke = Stroke::new(if selected { 2.5 } else { 2.0 }, color);
        // Direction tick for sun/spot.
        if kind != LightKind::Point {
            if let Some((_, direction)) = editor.scene.light_world_at(object.id, frame) {
                if let Some(end) = editor.project_to_screen(position + direction * 1.6) {
                    painter.line_segment([center, end], stroke);
                    painter.circle_filled(end, 3.0, color);
                }
            }
        }
        match kind {
            LightKind::Sun => {
                painter.circle_stroke(center, 8.0, stroke);
                for step in 0..8 {
                    let angle = step as f32 / 8.0 * std::f32::consts::TAU;
                    let dir = vec2(angle.cos(), angle.sin());
                    painter.line_segment([center + dir * 11.0, center + dir * 16.0], stroke);
                }
            }
            LightKind::Point => {
                painter.circle_stroke(center, 10.0, stroke);
                painter.circle_filled(center, 3.5, color);
            }
            LightKind::Spot => {
                painter.circle_stroke(center, 7.0, stroke);
                painter.line_segment(
                    [center + vec2(-12.0, 14.0), center + vec2(0.0, 4.0)],
                    stroke,
                );
                painter.line_segment([center + vec2(12.0, 14.0), center + vec2(0.0, 4.0)], stroke);
                painter.line_segment(
                    [center + vec2(-12.0, 14.0), center + vec2(12.0, 14.0)],
                    stroke,
                );
            }
        }
        painter.text(
            center + vec2(0.0, 26.0),
            Align2::CENTER_CENTER,
            kind.label(),
            FontId::proportional(11.5),
            if selected { ORANGE } else { MUTED },
        );
    }
}

/// Name field: commits on Enter or losing focus, one history
/// entry. An empty name is rejected and the field reverts.
fn name_editor(ui: &mut egui::Ui, editor: &mut Editor, id: ObjectId) {
    // Selection changed with an uncommitted rename pending:
    // commit it for the old object instead of dropping it.
    if let Some(old) = editor.name_edit_for {
        if old != id {
            commit_name(editor, old);
            editor.name_edit_for = None;
        }
    }
    if editor.name_edit_for != Some(id) {
        editor.name_edit = editor
            .scene
            .get(id)
            .map(|o| o.name.clone())
            .unwrap_or_default();
        editor.name_edit_for = Some(id);
    }
    ui.label(egui::RichText::new("Name").color(MUTED).size(13.0));
    let response = ui.add_sized(
        [ui.available_width(), 48.0],
        egui::TextEdit::singleline(&mut editor.name_edit),
    );
    if response.lost_focus() {
        commit_name(editor, id);
        // Show the stored name (rejected edits revert visibly).
        editor.name_edit = editor
            .scene
            .get(id)
            .map(|o| o.name.clone())
            .unwrap_or_default();
    }
}

fn commit_name(editor: &mut Editor, id: ObjectId) {
    let new_name = editor.name_edit.trim().to_string();
    let Some(current) = editor.scene.get(id).map(|o| o.name.clone()) else {
        return;
    };
    if new_name == current {
        return;
    }
    if new_name.is_empty() {
        editor.status = "Name cannot be empty".to_string();
        return;
    }
    editor.mutate("Rename", |scene| {
        if let Some(object) = scene.get_mut(id) {
            object.name = new_name;
        }
    });
}

/// DragValue/Slider ranges must always contain the current
/// value: egui clamps a value to its widget range when drawn,
/// so a narrow range silently rewrites the scene just by
/// opening Properties or the redo panel (snap-back, plus a
/// phantom history/autosave change). These ranges are wide by
/// default and grow to cover whatever value is already there;
/// clamping then only happens on an explicit edit past them.
fn wide_range(value: f32, base_bound: f32) -> std::ops::RangeInclusive<f32> {
    let bound = base_bound.max(value.abs() * 1.25 + 1.0);
    -bound..=bound
}

fn scale_range(value: f32) -> std::ops::RangeInclusive<f32> {
    // Normal floor is 0.05; a smaller (or negative, from a
    // hand-edited file) existing scale keeps a floor at/below
    // itself so opening the panel never rewrites it.
    let lo = if value < 0.05 {
        if value > 0.0 {
            value * 0.5
        } else {
            value
        }
    } else {
        0.05
    };
    let hi = if value > 100.0 { value * 1.25 } else { 100.0 };
    lo..=hi
}

/// Location / Rotation / Scale DragValues. The first change of an
/// edit captures a snapshot; releasing the drag (or finishing
/// typed entry) records it as one "Edit transform" entry.
fn transform_editor(ui: &mut egui::Ui, editor: &mut Editor, id: ObjectId, show_scale: bool) {
    // Selection moved mid-edit: commit the old object's edit
    // instead of merging two objects into one history entry.
    if editor.pending_edit_for.is_some_and(|other| other != id) {
        editor.commit_pending_edits();
    }
    // Snapshot before any widget this frame can mutate the
    // scene, but only while the user is actually interacting:
    // cloning the scene every frame Props sits open was pure
    // waste. A DragValue can only change while the pointer is
    // down or the field has keyboard focus.
    let interacting = ui.input(|input| input.pointer.any_down())
        || ui.ctx().memory(|memory| memory.focused().is_some());
    let frame_before = if interacting || editor.pending_edit.is_some() {
        Some(editor.scene.clone())
    } else {
        None
    };
    let mut edit_started = false;
    let mut edit_changed = false;
    let mut edit_ended = false;
    // With the timeline open, Props shows and edits the pose
    // at the current frame; edits land in the authored
    // transform (and autokey, when on). Edit/Sculpt show the
    // base transform, like everything else there.
    let mut shown = match editor.scene.transform_at(id, editor.preview_frame()) {
        Some(pose) => pose,
        None => return,
    };
    {
        // Wide ranges (location ±1000, rotation ±3600, scale
        // 0.05..100), each grown to include the current value
        // so merely opening Props cannot clamp anything.
        type RangeFn = fn(f32) -> std::ops::RangeInclusive<f32>;
        let mut sections: Vec<(&str, &mut Vec3, f32, RangeFn)> = vec![
            ("Location", &mut shown.location, 0.05, |v| {
                wide_range(v, 1000.0)
            }),
            ("Rotation (deg)", &mut shown.rotation_deg, 0.5, |v| {
                wide_range(v, 3600.0)
            }),
        ];
        if show_scale {
            sections.push(("Scale", &mut shown.scale, 0.02, scale_range));
        }
        // One row per section (Loc/Rot/Scale), axis letter as
        // the field prefix, so Props stays short enough to
        // reach material/modifier tabs without long scrolling.
        // Rows keep the 48-point touch height.
        let field = ((ui.available_width() - 62.0) / 3.0).max(44.0);
        for (title, values, speed, range_of) in sections {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let title = match title {
                    "Location" => "Loc",
                    "Scale" => "Scale",
                    _ => "Rot",
                };
                ui.add_sized(
                    [42.0, 48.0],
                    egui::Label::new(egui::RichText::new(title).color(MUTED)),
                );
                for axis in 0..3 {
                    let range = range_of(values[axis]);
                    let response = ui
                        .scope(|ui| {
                            ui.visuals_mut().override_text_color = Some(AXIS_COLORS[axis]);
                            ui.add_sized(
                                [field, 48.0],
                                egui::DragValue::new(&mut values[axis])
                                    .prefix(format!("{} ", AXIS_NAMES[axis]))
                                    .speed(speed)
                                    .fixed_decimals(2)
                                    .range(range),
                            )
                        })
                        .inner;
                    edit_started |= response.drag_started();
                    edit_changed |= response.changed();
                    edit_ended |= response.drag_stopped() || response.lost_focus();
                }
            });
            ui.add_space(4.0);
        }
    }
    if button(ui, "Reset transform", ui.available_width(), true, false).clicked() {
        editor.commit_pending_edits();
        editor.mutate("Reset transform", |scene| {
            if let Some(object) = scene.get_mut(id) {
                object.transform = Transform::default();
            }
        });
        return;
    }
    if (edit_started || edit_changed) && editor.pending_edit.is_none() {
        editor.pending_edit = frame_before;
        editor.pending_edit_for = Some(id);
        editor.pending_label = "Edit transform".to_string();
    }
    if edit_changed {
        if let Some(object) = editor.scene.get_mut(id) {
            object.transform = shown;
        }
        if editor.show_timeline && editor.mode == Mode::Object {
            if editor.autokey {
                for channel in Channel::ALL {
                    editor.autokey_channel(id, channel);
                }
            } else {
                editor.posed_unkeyed = Some(id);
            }
        }
        editor.pending_edit_changed = true;
        editor.revision += 1;
    }
    if edit_ended {
        if let Some(before) = editor.pending_edit.take() {
            if editor.pending_edit_changed {
                let label = editor.pending_label.clone();
                editor.record(&label, before);
            }
        }
        editor.pending_edit_changed = false;
        editor.pending_edit_for = None;
    }
}

fn visible_checkbox(ui: &mut egui::Ui, editor: &mut Editor, id: ObjectId) {
    let Some(mut visible) = editor.scene.get(id).map(|o| o.visible) else {
        return;
    };
    if ui.checkbox(&mut visible, "Visible").changed() {
        editor.toggle_visible(id);
    }
}

/// Parent picker: a button opening an inline list of 48 design points rows
/// (a ComboBox popup would give sub-48 design points rows). Options are None
/// plus every mesh except the object and its descendants, so a
/// cycle cannot even be offered.
fn parent_picker(ui: &mut egui::Ui, editor: &mut Editor, id: ObjectId) {
    let Some(object) = editor.scene.get(id) else {
        return;
    };
    let current = object.parent;
    let current_name = current
        .and_then(|p| editor.scene.get(p))
        .map(|o| o.name.clone())
        .unwrap_or_else(|| "None".to_string());
    ui.label(egui::RichText::new("Parent").color(MUTED).size(13.0));
    if button(
        ui,
        &format!("Parent: {}", truncate(&current_name, 18)),
        ui.available_width(),
        true,
        editor.parent_picker_open,
    )
    .clicked()
    {
        editor.parent_picker_open = !editor.parent_picker_open;
    }
    if !editor.parent_picker_open {
        return;
    }
    let excluded = editor.scene.subtree_ids(id);
    let mut options: Vec<(Option<ObjectId>, String)> = vec![(None, "None".to_string())];
    for candidate in editor.scene.objects() {
        if (candidate.has_geometry() || candidate.is_armature() || candidate.is_empty())
            && !excluded.contains(&candidate.id)
        {
            options.push((Some(candidate.id), candidate.name.clone()));
        }
    }
    for (value, label) in options {
        let is_current = value == current;
        if button(
            ui,
            &truncate(&label, 24),
            ui.available_width(),
            true,
            is_current,
        )
        .clicked()
        {
            editor.parent_picker_open = false;
            if value != current {
                let name = editor
                    .scene
                    .get(id)
                    .map(|o| o.name.clone())
                    .unwrap_or_default();
                let mut accepted = false;
                editor.commit_pending_edits();
                editor.mutate(&format!("Parent {name}"), |scene| {
                    accepted = scene.set_parent(id, value);
                });
                if !accepted {
                    editor.status = "Cannot parent there".to_string();
                }
            }
        }
    }
}

fn files_panel(ui: &mut egui::Ui, editor: &mut Editor) {
    right_panel_slot(ui, "ainforge_files", |ui| {
        panel_title(ui, "Projects");
        // One scroll area for local + cloud: both lists can
        // grow past the panel height.
        egui::ScrollArea::vertical().show(ui, |ui| {
            // Studio chrome has no menu bar, so its menus live
            // here; small screens keep the menu bar and would
            // only duplicate them. The account button is pinned
            // in the studio header, so it is not repeated here.
            if editor.studio_overlay {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().interact_size.y = 48.0;
                    ui.spacing_mut().button_padding = vec2(12.0, 8.0);
                    file_menu(ui, editor);
                    quality_menu(ui, editor);
                    help_menu(ui, editor);
                });
                ui.add_space(8.0);
            }
            ui.label(egui::RichText::new("Save as").color(MUTED).size(13.0));
            ui.add_sized(
                [ui.available_width(), 48.0],
                egui::TextEdit::singleline(&mut editor.save_as_name).hint_text("Project name"),
            );
            if button(ui, "Save As", ui.available_width(), true, false).clicked() {
                let name = editor.save_as_name.trim().to_string();
                if name.is_empty() {
                    editor.status = "Project name cannot be empty".to_string();
                } else {
                    editor.request_save(name);
                }
            }
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new("Projects save in projects/ · exports go to Downloads")
                    .size(12.0)
                    .color(MUTED),
            );
            ui.add_space(12.0);
            ui.label(
                egui::RichText::new("Saved projects")
                    .color(MUTED)
                    .size(13.0),
            );
            if editor.project_files.is_empty() {
                ui.label(egui::RichText::new("No saved projects yet").color(MUTED));
            }
            let files = editor.project_files.clone();
            for path in &files {
                let label = path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                ui.horizontal(|ui| {
                    let width = ui.available_width() - 92.0;
                    let (rect, _) =
                        ui.allocate_exact_size(vec2(width.max(48.0), 48.0), Sense::hover());
                    let clip =
                        Rect::from_min_max(rect.min, pos2(rect.right() - 6.0, rect.bottom()));
                    ui.painter().with_clip_rect(clip).text(
                        pos2(rect.left() + 4.0, rect.center().y),
                        Align2::LEFT_CENTER,
                        &label,
                        FontId::proportional(14.5),
                        TEXT,
                    );
                    if button(ui, "Open", 84.0, true, false).clicked() {
                        editor.request_open_project(path.clone());
                    }
                });
            }
            ui.add_space(14.0);
            ui.separator();
            ui.add_space(10.0);
            cloud_section(ui, editor);
        });
    });
}

/// Cloud projects under the local list. Signed out it is a
/// sign-in prompt (guest local work needs no account); signed
/// in it lists the account's projects with Open/Delete, plus
/// Save to cloud for the open scene.
fn cloud_section(ui: &mut egui::Ui, editor: &mut Editor) {
    ui.label(
        egui::RichText::new("CLOUD PROJECTS")
            .size(12.5)
            .strong()
            .color(MUTED),
    );
    ui.add_space(8.0);
    if editor.session.is_none() {
        ui.label(
            egui::RichText::new(
                "Sign in with Discord to save projects to your account. \
                 Local projects work without an account.",
            )
            .size(13.0)
            .color(MUTED),
        );
        ui.add_space(8.0);
        if button(ui, "Sign in", ui.available_width(), true, false).clicked() {
            editor.show_account = true;
        }
        return;
    }
    // First open of the panel after sign-in fetches the list;
    // after that Refresh is manual, so the panel never hammers
    // the server just by being drawn.
    if !editor.cloud_loaded && !editor.cloud_fetch_attempted && !editor.cloud_busy {
        editor.refresh_cloud_projects();
    }
    let busy = editor.cloud_busy;
    let save_label = if editor.current_cloud_id.is_some() {
        "Save to cloud (update)"
    } else {
        "Save to cloud (new)"
    };
    if button(ui, save_label, ui.available_width(), !busy, false).clicked() && !busy {
        editor.save_to_cloud();
    }
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        let half = (ui.available_width() - 8.0) / 2.0;
        if button(ui, "Refresh", half, !busy, false).clicked() && !busy {
            editor.refresh_cloud_projects();
        }
        ui.add_space(0.0);
        ui.label(
            egui::RichText::new(format!(
                "{}/{MAX_CLOUD_PROJECTS} projects",
                editor.cloud_projects.len()
            ))
            .size(13.0)
            .color(MUTED),
        );
    });
    ui.add_space(6.0);
    ui.label(
        egui::RichText::new(format!(
            "Max {MAX_CLOUD_PROJECTS} projects · {} MiB each. \
             Edited meshes make projects larger; over the limit \
             a project stays local and Save to cloud says so.",
            MAX_CLOUD_PROJECT_BYTES / (1024 * 1024)
        ))
        .size(12.0)
        .color(MUTED),
    );
    if !editor.cloud_status.is_empty() {
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(&editor.cloud_status)
                .size(13.0)
                .color(TEXT),
        );
    }
    ui.add_space(10.0);
    if editor.cloud_loaded && editor.cloud_projects.is_empty() {
        ui.label(egui::RichText::new("No cloud projects yet").color(MUTED));
    }
    let projects = editor.cloud_projects.clone();
    for project in &projects {
        let is_current = editor.current_cloud_id.as_deref() == Some(project.id.as_str());
        ui.label(
            egui::RichText::new(truncate(&project.name, 30))
                .size(14.5)
                .strong()
                .color(if is_current { ORANGE } else { TEXT }),
        );
        let meta = if project.updated_at.is_empty() {
            format_size(project.size)
        } else {
            format!(
                "{} · {}",
                format_size(project.size),
                format_updated_at(&project.updated_at)
            )
        };
        ui.label(
            egui::RichText::new(truncate(&meta, 34))
                .size(12.0)
                .color(MUTED),
        );
        ui.horizontal(|ui| {
            let half = (ui.available_width() - 8.0) / 2.0;
            if button(ui, "Open", half, !busy, is_current).clicked() && !busy {
                editor.request_open_cloud_project(project.id.clone());
            }
            if button(ui, "Delete", half, !busy, false).clicked() && !busy {
                editor.request_delete_cloud_project(project.id.clone(), project.name.clone());
            }
        });
        let versions_open = editor.versions_for.as_deref() == Some(project.id.as_str());
        if button(
            ui,
            if versions_open {
                "Hide versions"
            } else {
                "Versions"
            },
            ui.available_width(),
            !busy || versions_open,
            versions_open,
        )
        .clicked()
            && (!busy || versions_open)
        {
            editor.toggle_cloud_versions(project.id.clone());
        }
        if versions_open {
            if editor.cloud_versions.is_empty() && !busy {
                ui.label(
                    egui::RichText::new(if editor.versions_loaded {
                        "No versions kept yet"
                    } else {
                        "Versions did not load — see the message above."
                    })
                    .color(MUTED),
                );
            }
            let versions = editor.cloud_versions.clone();
            for version in &versions {
                ui.horizontal(|ui| {
                    let width = ui.available_width() - 116.0;
                    let (rect, _) =
                        ui.allocate_exact_size(vec2(width.max(48.0), 48.0), Sense::hover());
                    let label = format!(
                        "v{} · {} · {}",
                        version.version,
                        format_size(version.size),
                        format_updated_at(&version.updated_at)
                    );
                    let clip =
                        Rect::from_min_max(rect.min, pos2(rect.right() - 6.0, rect.bottom()));
                    ui.painter().with_clip_rect(clip).text(
                        pos2(rect.left() + 4.0, rect.center().y),
                        Align2::LEFT_CENTER,
                        truncate(&label, 26),
                        FontId::proportional(13.5),
                        TEXT,
                    );
                    if button(ui, "Restore", 108.0, !busy, false).clicked() && !busy {
                        editor.confirm = Some(ConfirmAction::RestoreCloudVersion {
                            id: project.id.clone(),
                            name: project.name.clone(),
                            version: version.version,
                        });
                    }
                });
            }
        }
        ui.add_space(8.0);
    }
}

/// Cloud timestamps arrive as epoch seconds; show a readable
/// UTC date. Anything non-numeric ("just now", an ISO string)
/// passes through unchanged.
fn format_updated_at(value: &str) -> String {
    let Ok(epoch) = value.trim().parse::<i64>() else {
        return value.to_string();
    };
    if epoch <= 0 {
        return value.to_string();
    }
    let days = epoch.div_euclid(86_400);
    let secs = epoch.rem_euclid(86_400);
    // Civil-from-days (Howard Hinnant's algorithm), no date
    // crate needed for one label.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { year + 1 } else { year };
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02} UTC",
        secs / 3600,
        (secs % 3600) / 60
    )
}

/// Human size for cloud rows: `812 B`, `46 KiB`, `1.0 MiB`.
fn format_size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{} KiB", bytes / 1024)
    } else {
        format!("{:.1} MiB", bytes as f32 / (1024.0 * 1024.0))
    }
}

/// Public gallery (Phase 3B): browse works signed out,
/// publish/like/follow/report/block need Discord sign-in.
/// No direct messages — report and block are the safety
/// tools, and the panel says so where people can see it.
fn gallery_panel(ui: &mut egui::Ui, editor: &mut Editor) {
    // First open for this account state fetches the list;
    // after a failure Refresh is manual, so a dead server is
    // never hammered just by drawing the panel.
    if !editor.gallery_fetch_attempted && !editor.gallery_busy {
        editor.refresh_gallery(false);
    }
    if editor.session.is_some() && !editor.admin_checked && !editor.admin_busy {
        editor.fetch_admin_reports();
    }
    right_panel_slot(ui, "ainforge_gallery", |ui| {
        panel_title(ui, "Gallery");
        egui::ScrollArea::vertical().show(ui, |ui| {
            if editor.selected_gallery_item().is_some() {
                gallery_detail(ui, editor);
                return;
            }
            ui.label(
                egui::RichText::new(
                    "Public models by other creators. No direct messages. \
                         Report or block from a model's page.",
                )
                .size(12.5)
                .color(MUTED),
            );
            ui.add_space(8.0);
            if button(
                ui,
                "Publish current project",
                ui.available_width(),
                true,
                false,
            )
            .clicked()
            {
                editor.open_publish_dialog();
            }
            ui.add_space(6.0);
            let busy = editor.gallery_busy;
            if button(ui, "Refresh", ui.available_width(), !busy, false).clicked() && !busy {
                editor.refresh_gallery(false);
                if editor.session.is_some() {
                    editor.admin_checked = false;
                }
            }
            if editor.session.is_none() {
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(
                        "Browsing and downloading work signed out. Sign in to \
                             publish, like, follow, report, or block.",
                    )
                    .size(12.5)
                    .color(MUTED),
                );
            }
            if !editor.gallery_status.is_empty() {
                ui.add_space(8.0);
                ui.label(
                    egui::RichText::new(&editor.gallery_status)
                        .size(13.0)
                        .color(TEXT),
                );
            }
            ui.add_space(10.0);
            if editor.gallery_loaded && editor.gallery_items.is_empty() {
                ui.label(
                    egui::RichText::new(
                        "No models published yet. Be the first — Publish \
                             current project.",
                    )
                    .color(MUTED),
                );
            }
            let items = editor.gallery_items.clone();
            for item in &items {
                gallery_card(ui, editor, item);
                ui.add_space(12.0);
            }
            if (editor.gallery_items.len() as u64) < editor.gallery_total {
                if button(ui, "Load more", ui.available_width(), !busy, false).clicked() && !busy {
                    editor.refresh_gallery(true);
                }
                ui.add_space(8.0);
            }
            if editor.admin_visible {
                ui.separator();
                ui.add_space(10.0);
                admin_section(ui, editor);
            }
        });
    });
}

/// Square thumbnail, or an honest placeholder when the image
/// was missing/damaged. Returns true when tapped.
fn gallery_thumbnail(ui: &mut egui::Ui, editor: &Editor, item: &GalleryItem, size: f32) -> bool {
    let (rect, response) = ui.allocate_exact_size(vec2(size, size), Sense::click());
    match editor.gallery_textures.get(&item.id) {
        Some(texture) => {
            ui.painter().image(
                texture.id(),
                rect,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        None => {
            ui.painter()
                .rect_filled(rect, egui::CornerRadius::same(RADIUS_CONTROL), PANEL);
            ui.painter().text(
                rect.center(),
                Align2::CENTER_CENTER,
                "No thumbnail",
                FontId::proportional(13.0),
                MUTED,
            );
        }
    }
    ui.painter().rect_stroke(
        rect,
        egui::CornerRadius::same(RADIUS_CONTROL),
        Stroke::new(1.0, LINE),
        StrokeKind::Inside,
    );
    response.clicked()
}

fn gallery_card(ui: &mut egui::Ui, editor: &mut Editor, item: &GalleryItem) {
    let width = ui.available_width();
    if gallery_thumbnail(ui, editor, item, width) {
        editor.open_gallery_detail(item.id.clone());
        return;
    }
    ui.add_space(6.0);
    ui.label(
        egui::RichText::new(truncate(&item.title, 28))
            .size(15.0)
            .strong()
            .color(TEXT),
    );
    ui.label(
        egui::RichText::new(format!(
            "by {} · {} like{}",
            truncate(&item.creator.username, 18),
            item.like_count,
            if item.like_count == 1 { "" } else { "s" }
        ))
        .size(12.5)
        .color(MUTED),
    );
    ui.add_space(4.0);
    if button(ui, "View model", ui.available_width(), true, false).clicked() {
        editor.open_gallery_detail(item.id.clone());
    }
}

fn gallery_detail(ui: &mut egui::Ui, editor: &mut Editor) {
    let Some(item) = editor.selected_gallery_item().cloned() else {
        editor.gallery_selected = None;
        return;
    };
    if button(ui, "Back to gallery", ui.available_width(), true, false).clicked() {
        editor.gallery_selected = None;
        editor.gallery_report_open = false;
        return;
    }
    ui.add_space(10.0);
    let width = ui.available_width();
    gallery_thumbnail(ui, editor, &item, width);
    ui.add_space(8.0);
    ui.label(
        egui::RichText::new(&item.title)
            .size(17.0)
            .strong()
            .color(TEXT),
    );
    ui.label(
        egui::RichText::new(format!(
            "by {} · {} like{}",
            item.creator.username,
            item.like_count,
            if item.like_count == 1 { "" } else { "s" }
        ))
        .size(13.0)
        .color(MUTED),
    );
    let meta = format!(
        "{} · {} · {}",
        item.format.to_uppercase(),
        format_size(item.payload_size),
        format_updated_at(&item.created_at)
    );
    ui.label(egui::RichText::new(meta).size(12.0).color(MUTED));
    if item.status != "visible" && !item.status.is_empty() {
        ui.label(
            egui::RichText::new(format!(
                "Status: {} (only you / moderation see this)",
                item.status
            ))
            .size(12.5)
            .color(ORANGE),
        );
    }
    ui.add_space(6.0);
    ui.label(
        egui::RichText::new(if item.description.trim().is_empty() {
            "No description.".to_string()
        } else {
            item.description.clone()
        })
        .size(13.5)
        .color(TEXT),
    );
    if !editor.gallery_status.is_empty() {
        ui.add_space(8.0);
        ui.label(
            egui::RichText::new(&editor.gallery_status)
                .size(13.0)
                .color(TEXT),
        );
    }
    ui.add_space(10.0);
    let busy = editor.gallery_action_busy;
    let own = editor
        .session
        .as_ref()
        .is_some_and(|session| session.user.id == item.creator.id);
    if item.format == "glb" {
        if button(ui, "Import into Scene", ui.available_width(), !busy, true).clicked() && !busy {
            editor.download_gallery_item(&item, GalleryDownloadIntent::OpenOrImport);
        }
        ui.add_space(6.0);
        if button(
            ui,
            "Save GLB to Downloads",
            ui.available_width(),
            !busy,
            false,
        )
        .clicked()
            && !busy
        {
            editor.download_gallery_item(&item, GalleryDownloadIntent::SaveOnly);
        }
        ui.label(
            egui::RichText::new("Import appends nodes, materials, skins, morphs, and sampled animation into this scene.")
                .size(12.0)
                .color(MUTED),
        );
    } else {
        if button(
            ui,
            "Download / Open copy",
            ui.available_width(),
            !busy,
            true,
        )
        .clicked()
            && !busy
        {
            editor.download_gallery_item(&item, GalleryDownloadIntent::OpenOrImport);
        }
        ui.add_space(6.0);
        if button(ui, "Append into Scene", ui.available_width(), !busy, false).clicked() && !busy {
            editor.download_gallery_item(&item, GalleryDownloadIntent::Append);
        }
    }
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        let half = (ui.available_width() - 8.0) / 2.0;
        let like_label = if item.liked_by_me { "Unlike" } else { "Like" };
        if button(ui, like_label, half, !busy, item.liked_by_me).clicked() && !busy {
            editor.toggle_gallery_like(&item);
        }
        if own {
            if button(ui, "Delete mine", half, !busy, false).clicked() && !busy {
                editor.confirm = Some(ConfirmAction::DeleteGalleryItem {
                    id: item.id.clone(),
                    name: item.title.clone(),
                });
            }
        } else {
            let follow_label = if item.following_creator {
                "Unfollow"
            } else {
                "Follow"
            };
            if button(ui, follow_label, half, !busy, item.following_creator).clicked() && !busy {
                editor.toggle_gallery_follow(&item);
            }
        }
    });
    if !own {
        ui.add_space(12.0);
        ui.separator();
        ui.add_space(10.0);
        ui.label(
            egui::RichText::new("SAFETY")
                .size(12.5)
                .strong()
                .color(MUTED),
        );
        ui.label(
            egui::RichText::new(
                "No direct messages in AinForge. Report sends this model to \
                 moderation; block hides this creator from you.",
            )
            .size(12.5)
            .color(MUTED),
        );
        ui.add_space(8.0);
        if button(
            ui,
            if editor.gallery_report_open {
                "Hide report form"
            } else {
                "Report this model"
            },
            ui.available_width(),
            true,
            editor.gallery_report_open,
        )
        .clicked()
        {
            editor.gallery_report_open = !editor.gallery_report_open;
        }
        if editor.gallery_report_open {
            ui.add_space(6.0);
            ui.add_sized(
                [ui.available_width(), 96.0],
                egui::TextEdit::multiline(&mut editor.gallery_report_reason)
                    .hint_text("Why are you reporting this? (1-500 characters)"),
            );
            ui.add_space(6.0);
            if button(ui, "Send report", ui.available_width(), !busy, false).clicked() && !busy {
                editor.send_gallery_report(&item);
            }
        }
        ui.add_space(6.0);
        if button(ui, "Block creator", ui.available_width(), !busy, false).clicked()
            && !busy
            && editor.require_sign_in("block creators")
        {
            editor.confirm = Some(ConfirmAction::BlockCreator {
                user_id: item.creator.id.clone(),
                username: item.creator.username.clone(),
            });
        }
    }
    if editor.admin_visible {
        ui.add_space(12.0);
        ui.separator();
        ui.add_space(10.0);
        admin_section(ui, editor);
    }
}

/// Moderation queue. Only drawn after the server answered
/// 200 for this account; everyone else never sees it.
fn admin_section(ui: &mut egui::Ui, editor: &mut Editor) {
    ui.label(
        egui::RichText::new("MODERATION")
            .size(12.5)
            .strong()
            .color(ORANGE),
    );
    ui.add_space(6.0);
    if !editor.admin_status.is_empty() {
        ui.label(
            egui::RichText::new(&editor.admin_status)
                .size(13.0)
                .color(TEXT),
        );
        ui.add_space(6.0);
    }
    let busy = editor.admin_busy;
    if button(ui, "Refresh reports", ui.available_width(), !busy, false).clicked() && !busy {
        editor.fetch_admin_reports();
    }
    ui.add_space(8.0);
    if editor.admin_reports.is_empty() && !busy {
        ui.label(egui::RichText::new("No open reports.").color(MUTED));
    }
    let reports = editor.admin_reports.clone();
    for report in &reports {
        ui.label(
            egui::RichText::new(truncate(&report.item_title, 28))
                .size(14.5)
                .strong()
                .color(TEXT),
        );
        ui.label(
            egui::RichText::new(format!(
                "by {} · reported by {} · {}",
                truncate(&report.creator.username, 16),
                truncate(&report.reporter.username, 16),
                report.item_status
            ))
            .size(12.0)
            .color(MUTED),
        );
        ui.label(
            egui::RichText::new(truncate(&report.reason, 160))
                .size(13.0)
                .color(TEXT),
        );
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let third = (ui.available_width() - 16.0) / 3.0;
            if button(ui, "Hide", third, !busy, false).clicked() && !busy {
                editor.admin_moderate(report.item_id.clone(), "hide");
            }
            if button(ui, "Remove", third, !busy, false).clicked() && !busy {
                editor.confirm = Some(ConfirmAction::AdminRemoveItem {
                    item_id: report.item_id.clone(),
                    name: report.item_title.clone(),
                });
            }
            if button(ui, "Dismiss", third, !busy, false).clicked() && !busy {
                editor.admin_dismiss(report.id.clone());
            }
        });
        ui.add_space(10.0);
    }
}

/// Publish dialog: title/description, the public-content
/// warning in plain words, real caps, honest status.
fn publish_dialog(ctx: &egui::Context, editor: &mut Editor) {
    let response = egui::Area::new(egui::Id::unique("ainforge_publish"))
        .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            floating_frame().show(ui, |ui| {
                ui.set_width(380.0);
                panel_title(ui, "Publish to Gallery");
                ui.label(
                    egui::RichText::new(
                        "Anyone can see and download this. Username only, no email.",
                    )
                    .size(14.0)
                    .strong()
                    .color(ORANGE),
                );
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(format!(
                        "Publishes the current project as .aforge with a 512px \
                         thumbnail. Max {MAX_GALLERY_ITEMS_PER_USER} models per \
                         account, {MAX_GALLERY_PUBLISHES_PER_DAY} publishes per day, \
                         {} KiB project, {} KiB thumbnail. Embedded textures count \
                         toward the project limit.",
                        MAX_GALLERY_PAYLOAD_BYTES / 1024,
                        MAX_GALLERY_THUMBNAIL_BYTES / 1024
                    ))
                    .size(12.5)
                    .color(MUTED),
                );
                ui.add_space(10.0);
                if editor.session.is_none() {
                    ui.label(
                        egui::RichText::new(
                            "Sign in with Discord to publish. Browsing the gallery \
                             works signed out.",
                        )
                        .size(13.5)
                        .color(MUTED),
                    );
                    ui.add_space(10.0);
                    if button(ui, "Sign in", ui.available_width(), true, true).clicked() {
                        editor.show_account = true;
                    }
                } else {
                    ui.label(egui::RichText::new("Title").size(13.0).color(MUTED));
                    ui.add_sized(
                        [ui.available_width(), 48.0],
                        egui::TextEdit::singleline(&mut editor.publish_title)
                            .hint_text("Model title (1-80 characters)"),
                    );
                    ui.add_space(8.0);
                    ui.label(
                        egui::RichText::new("Description (optional)")
                            .size(13.0)
                            .color(MUTED),
                    );
                    ui.add_sized(
                        [ui.available_width(), 96.0],
                        egui::TextEdit::multiline(&mut editor.publish_description)
                            .hint_text("What is it? (500 characters max)"),
                    );
                }
                if !editor.publish_status.is_empty() {
                    ui.add_space(8.0);
                    ui.label(
                        egui::RichText::new(&editor.publish_status)
                            .size(13.0)
                            .color(TEXT),
                    );
                }
                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    let busy = editor.publish_busy;
                    if button(ui, "Cancel", 150.0, !busy, false).clicked() && !busy {
                        editor.show_publish = false;
                    }
                    ui.add_space(8.0);
                    let label = if busy { "Publishing…" } else { "Publish" };
                    if button(ui, label, 222.0, !busy, true).clicked() && !busy {
                        editor.start_publish();
                    }
                });
            });
        });
    editor.floating_rects.push(response.response.rect);
}

fn viewport(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::CentralPanel::default()
        .frame(Frame::new())
        .show(ui, |ui| {
            editor.viewport_rect = ui.max_rect();
            // Box-select rectangle over the 3D view, clipped to
            // the viewport like the gizmo.
            if let Some((start, current)) = editor.box_drag {
                let rect = Rect::from_two_pos(start, current);
                let painter = ui.painter().with_clip_rect(editor.viewport_rect);
                painter.rect_filled(rect, egui::CornerRadius::ZERO, ORANGE.gamma_multiply(0.15));
                painter.rect_stroke(
                    rect,
                    egui::CornerRadius::ZERO,
                    Stroke::new(1.5, ORANGE),
                    StrokeKind::Inside,
                );
            }
            // Brush cursor follows the pointer in sculpt mode
            // (hover with a mouse, finger position on touch).
            // Outside the viewport or over a floating panel it
            // hides instead of pointing at UI.
            if editor.mode == Mode::Sculpt {
                let pointer = ui.input(|input| input.pointer.latest_pos());
                match pointer {
                    Some(pos)
                        if editor.viewport_rect.contains(pos)
                            && !editor.over_floating_panel(pos) =>
                    {
                        editor.update_sculpt_cursor(pos);
                    }
                    _ => editor.sculpt_cursor = None,
                }
            }
            draw_light_icons(ui, editor);
            draw_camera_frustums(ui, editor);
            draw_bones(ui, editor);
            draw_curve_overlay(ui, editor);
            draw_gizmo(ui, editor);
            draw_sculpt_cursor(ui, editor);
            draw_paint_cursor(ui, editor);
            if !editor.studio_overlay {
                draw_viewcube(ui, editor);
            }
            reopen_tabs(ui, editor);
        });
}

fn draw_gizmo(ui: &egui::Ui, editor: &Editor) {
    let Some(geom) = editor.gizmo_geom() else {
        return;
    };
    // Clip to the viewport: gizmo lines never paint over panels.
    let painter = ui.painter().with_clip_rect(editor.viewport_rect);
    let active_axis = editor.gizmo_drag.as_ref().map(|drag| drag.axis);
    for axis in 0..3 {
        let active = active_axis == Some(axis);
        // Rotate rings: only the grabbed ring is bright; the
        // other two dim so three full ellipses do not clutter.
        let color = if active {
            ORANGE
        } else if editor.active_tool() == Tool::Rotate && active_axis.is_some() {
            AXIS_COLORS[axis].gamma_multiply(0.22)
        } else if editor.active_tool() == Tool::Rotate {
            AXIS_COLORS[axis].gamma_multiply(0.55)
        } else {
            AXIS_COLORS[axis]
        };
        let width = if active {
            5.5
        } else if editor.active_tool() == Tool::Rotate {
            2.5
        } else {
            3.5
        };
        match editor.active_tool() {
            Tool::Rotate => {
                if geom.rings[axis].len() > 1 {
                    // Segment by segment: the back half of each
                    // ring dims so front/back reads at a glance.
                    for (i, pair) in geom.rings[axis].windows(2).enumerate() {
                        let front = geom.ring_front[axis].get(i).copied().unwrap_or(true)
                            && geom.ring_front[axis].get(i + 1).copied().unwrap_or(true);
                        let segment_color = if front {
                            color
                        } else {
                            color.gamma_multiply(0.32)
                        };
                        painter.line_segment([pair[0], pair[1]], Stroke::new(width, segment_color));
                    }
                    // Label at the ring's highest screen point.
                    if let Some(top) = geom.rings[axis].iter().min_by(|a, b| a.y.total_cmp(&b.y)) {
                        painter.text(
                            *top + vec2(0.0, -16.0),
                            Align2::CENTER_CENTER,
                            AXIS_NAMES[axis],
                            FontId::proportional(17.0),
                            color,
                        );
                    }
                }
            }
            Tool::Move | Tool::Scale => {
                let end = geom.ends[axis];
                painter.line_segment([geom.center, end], Stroke::new(width, color));
                if editor.active_tool() == Tool::Move {
                    // Arrowhead: triangle pointing along the axis.
                    let dir = (end - geom.center).normalized();
                    let side = vec2(-dir.y, dir.x);
                    let tip = end + dir * 21.0;
                    let base = end - dir * 2.0;
                    painter.add(egui::Shape::convex_polygon(
                        vec![tip, base + side * 11.0, base - side * 11.0],
                        color,
                        Stroke::NONE,
                    ));
                } else {
                    let handle = Rect::from_center_size(end, vec2(23.0, 23.0));
                    painter.rect_filled(handle, egui::CornerRadius::same(3), color);
                    if active {
                        painter.rect_stroke(
                            handle,
                            egui::CornerRadius::same(3),
                            Stroke::new(2.0, Color32::WHITE),
                            StrokeKind::Inside,
                        );
                    }
                }
                painter.text(
                    end + vec2(0.0, -23.0),
                    Align2::CENTER_CENTER,
                    AXIS_NAMES[axis],
                    FontId::proportional(17.0),
                    color,
                );
            }
            _ => {}
        }
    }
    painter.circle_filled(geom.center, 6.0, Color32::WHITE);
    painter.circle_stroke(geom.center, 6.0, Stroke::new(1.5, BG));
}

/// Brush circle in the viewport, sized to the projected
/// brush radius at the surface depth under the finger.
/// Orange on the surface, dimmed gray on a miss (the brush
/// would land at orbit-target depth). Symmetry mirrors draw
/// their own circles at the mirrored surface points, so the
/// user sees every place a dab will land before touching.
fn draw_sculpt_cursor(ui: &egui::Ui, editor: &Editor) {
    if editor.mode != Mode::Sculpt {
        return;
    }
    let Some(cursor) = editor.sculpt_cursor else {
        return;
    };
    let painter = ui.painter().with_clip_rect(editor.viewport_rect);
    let color = if cursor.on_surface {
        ORANGE
    } else {
        MUTED.gamma_multiply(0.6)
    };
    painter.circle_stroke(cursor.center, cursor.radius_pt, Stroke::new(1.8, color));
    painter.circle_filled(cursor.center, 2.5, color);
    // Inner ring at half radius: where the smooth falloff is
    // still strong, so the soft edge reads honestly.
    painter.circle_stroke(
        cursor.center,
        cursor.radius_pt * 0.5,
        Stroke::new(1.0, color.gamma_multiply(0.45)),
    );
    if let (Some(local), Some(id)) = (cursor.local_point, editor.selected_mesh()) {
        if editor.sculpt_symmetry.any() {
            let model = editor.scene.world_matrix(id);
            let mut points = vec![local];
            for (enabled, axis) in [
                (editor.sculpt_symmetry.x, 0),
                (editor.sculpt_symmetry.y, 1),
                (editor.sculpt_symmetry.z, 2),
            ] {
                if enabled {
                    let reflected: Vec<Vec3> = points
                        .iter()
                        .map(|point| {
                            let mut point = *point;
                            point[axis] = -point[axis];
                            point
                        })
                        .collect();
                    points.extend(reflected);
                }
            }
            for point in points.into_iter().skip(1) {
                if let Some(screen) = editor.project_to_screen(model.transform_point3(point)) {
                    painter.circle_stroke(
                        screen,
                        cursor.radius_pt,
                        Stroke::new(1.4, ORANGE.gamma_multiply(0.65)),
                    );
                    painter.circle_filled(screen, 2.0, ORANGE.gamma_multiply(0.65));
                }
            }
        }
    }
}

/// Small orientation cube in the viewport corner. Axis directions
/// come from the real camera basis, so it turns as you orbit.
fn draw_viewcube(ui: &egui::Ui, editor: &Editor) {
    let rect = editor.viewport_rect;
    let center = pos2(rect.right() - 64.0, rect.top() + 64.0);
    let (right, up, _) = editor.view_camera().basis();
    let painter = ui.painter().with_clip_rect(rect);
    let axes = [
        (Vec3::X, AXIS_COLORS[0], "X"),
        (Vec3::Y, AXIS_COLORS[1], "Y"),
        (Vec3::Z, AXIS_COLORS[2], "Z"),
    ];
    for (axis, color, label) in axes {
        let end = center + vec2(axis.dot(right), -axis.dot(up)) * 38.0;
        painter.line_segment([center, end], Stroke::new(3.0, color));
        painter.circle_filled(end, 4.5, color);
        painter.text(
            end + vec2(0.0, -14.0),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(14.0),
            color,
        );
    }
    painter.text(
        center + vec2(0.0, 56.0),
        Align2::CENTER_CENTER,
        if editor.look_through.is_some() {
            "Camera"
        } else {
            "Persp"
        },
        FontId::proportional(14.0),
        if editor.look_through.is_some() {
            ORANGE
        } else {
            TEXT
        },
    );
}

// -- floating panels ---------------------------------------------------

fn floating_frame() -> Frame {
    Frame::new()
        .fill(PANEL)
        .stroke(Stroke::new(1.0, LINE))
        .corner_radius(egui::CornerRadius::same(RADIUS_PANEL))
        .inner_margin(PANEL_PAD)
}

/// Hamburger dropdown: a compact card anchored under the
/// top-left button, never a full-height sheet. Width is capped
/// at MENU_W, height hugs the grouped rows and scrolls inside
/// when the screen is short. An invisible backdrop under it
/// (Middle order, below the Foreground card) eats the outside
/// tap that closes it, so that tap cannot also press a rail
/// tile, a top-bar button, or start an orbit; the full-screen
/// rect in `floating_rects` tells the app the same. Every row
/// action closes the menu.
fn menu_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    // Compact rows: 48 tall for thumbs, label left-aligned at
    // readable size, no giant empty button bodies.
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 48.0), Sense::click());
    let fill = if response.is_pointer_button_down_on() {
        Some(ACTIVE_BG)
    } else if response.hovered() {
        Some(HOVER)
    } else {
        None
    };
    if let Some(fill) = fill {
        ui.painter()
            .rect_filled(rect, egui::CornerRadius::same(RADIUS_CONTROL), fill);
    }
    ui.painter().text(
        pos2(rect.left() + 14.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(15.0),
        TEXT,
    );
    response
}

/// Account panel from the top-bar button. Three states:
/// signed out (sign-in offer, guest note), waiting on the
/// browser (countdown, link, cancel), signed in (who + sign
/// out). Errors/offline land in `account_status`, in plain
/// words, never as a dead button.
fn account_panel(ctx: &egui::Context, editor: &mut Editor) {
    let response = egui::Area::new(egui::Id::unique("ainforge_account"))
        .anchor(Align2::RIGHT_TOP, vec2(-14.0, MENU_BAR_H + 8.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            floating_frame().show(ui, |ui| {
                ui.set_width(360.0);
                panel_title(ui, "Account");
                if let Some(session) = editor.session.clone() {
                    ui.horizontal(|ui| {
                        let (rect, _) = ui.allocate_exact_size(vec2(48.0, 48.0), Sense::hover());
                        draw_avatar(
                            ui,
                            editor,
                            rect.center(),
                            22.0,
                            &session.user.initial(),
                            20.0,
                        );
                        ui.vertical(|ui| {
                            ui.label(
                                egui::RichText::new(truncate(&session.user.username, 28))
                                    .size(17.0)
                                    .strong()
                                    .color(TEXT),
                            );
                            ui.label(
                                egui::RichText::new("Discord account")
                                    .size(13.0)
                                    .color(MUTED),
                            );
                        });
                    });
                    ui.add_space(10.0);
                    ui.label(
                        egui::RichText::new(format!(
                            "Cloud projects: max {MAX_CLOUD_PROJECTS}, {} MiB each. \
                             Find them in Projects (Files).",
                            MAX_CLOUD_PROJECT_BYTES / (1024 * 1024)
                        ))
                        .size(13.0)
                        .color(MUTED),
                    );
                    if !editor.account_status.is_empty() {
                        ui.add_space(8.0);
                        ui.label(
                            egui::RichText::new(&editor.account_status)
                                .size(13.0)
                                .color(TEXT),
                        );
                    }
                    ui.add_space(12.0);
                    ui.horizontal(|ui| {
                        if button(ui, "Sign out", 170.0, true, false).clicked() {
                            editor.sign_out();
                        }
                        if button(ui, "Close", 170.0, true, false).clicked() {
                            editor.show_account = false;
                        }
                    });
                } else if editor.login_waiting {
                    ui.label(
                        egui::RichText::new("Waiting for Discord sign-in…")
                            .size(16.0)
                            .strong()
                            .color(TEXT),
                    );
                    ui.add_space(8.0);
                    if !editor.account_status.is_empty() {
                        ui.label(
                            egui::RichText::new(&editor.account_status)
                                .size(13.0)
                                .color(TEXT),
                        );
                        ui.add_space(8.0);
                    }
                    if editor.login_url.is_some() && !editor.login_user_code.is_empty() {
                        ui.label(
                            egui::RichText::new(format!(
                                "Enter this code in the browser: {}",
                                editor.login_user_code
                            ))
                            .size(18.0)
                            .color(TEXT),
                        );
                        ui.add_space(8.0);
                    }
                    if let Some(url) = &editor.login_url {
                        // Shown even when the browser opened, so
                        // a browser that did not appear is never
                        // a dead end.
                        ui.label(egui::RichText::new(url).size(12.0).color(MUTED));
                        ui.add_space(8.0);
                    }
                    if let Some(deadline) = editor.login_deadline {
                        let left = deadline.saturating_duration_since(Instant::now()).as_secs();
                        ui.label(
                            egui::RichText::new(format!(
                                "Link expires in {}:{:02}",
                                left / 60,
                                left % 60
                            ))
                            .size(13.0)
                            .color(MUTED),
                        );
                        ui.add_space(8.0);
                    }
                    if let Some(url) = editor.login_url.clone() {
                        // Fallback if no browser appeared (seen on
                        // the A3x): retry the intent, or copy the
                        // link to paste into any browser.
                        ui.horizontal(|ui| {
                            if button(ui, "Open browser", 170.0, true, true).clicked() {
                                match crate::browser::open_url(&url) {
                                    Ok(()) => {
                                        editor.account_status =
                                            "Finish signing in in your browser, then come back here."
                                                .to_string();
                                    }
                                    Err(error) => editor.account_status = error,
                                }
                            }
                            if button(ui, "Copy link", 170.0, true, false).clicked() {
                                ui.ctx().copy_text(url.clone());
                                editor.account_status =
                                    "Link copied. Paste it in your browser.".to_string();
                            }
                        });
                        ui.add_space(8.0);
                    }
                    ui.horizontal(|ui| {
                        if button(ui, "Cancel", 170.0, true, false).clicked() {
                            editor.cancel_sign_in();
                        }
                        if button(ui, "Close", 170.0, true, false).clicked() {
                            // Closing hides the panel; polling
                            // continues and sign-in still lands.
                            editor.show_account = false;
                        }
                    });
                } else {
                    ui.label(
                        egui::RichText::new(
                            "Sign in to save projects to your account and open \
                             them on any device. Everything local — editing, \
                             autosave, projects, export — works without an account.",
                        )
                        .size(13.5)
                        .color(MUTED),
                    );
                    if !editor.account_status.is_empty() {
                        ui.add_space(8.0);
                        ui.label(
                            egui::RichText::new(&editor.account_status)
                                .size(13.0)
                                .color(ORANGE),
                        );
                    }
                    ui.add_space(12.0);
                    if button(ui, "Sign in with Discord", ui.available_width(), true, true)
                        .clicked()
                    {
                        editor.start_sign_in();
                    }
                    ui.add_space(8.0);
                    if button(ui, "Close", ui.available_width(), true, false).clicked() {
                        editor.show_account = false;
                    }
                }
            });
        });
    editor.floating_rects.push(response.response.rect);
}

fn add_panel(ctx: &egui::Context, editor: &mut Editor) {
    let response = egui::Area::new(egui::Id::unique("ainforge_add"))
        .anchor(Align2::LEFT_BOTTOM, vec2(104.0, -76.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            floating_frame().show(ui, |ui| {
                // The Add list grew past the screen top on
                // short landscape phones; cap + scroll it.
                let max_h = (editor.viewport_rect.height() - 24.0).max(240.0);
                egui::ScrollArea::vertical()
                    .max_height(max_h)
                    .show(ui, |ui| {
                panel_title(ui, "Add Object");
                let at_cap =
                    editor.geometry_count() >= forge_render::MAX_RENDERABLE_OBJECTS;
                for row in PrimitiveKind::ALL.chunks(3) {
                    ui.horizontal(|ui| {
                        for kind in row {
                            if button(ui, kind.label(), 118.0, !at_cap, false).clicked() {
                                editor.add_primitive(*kind);
                            }
                        }
                    });
                }
                if let Some(warning) = editor.cap_warning() {
                    ui.add_space(6.0);
                    ui.label(egui::RichText::new(warning).size(13.0).color(ORANGE));
                }
                ui.add_space(6.0);
                if button(ui, "Sculpt Sphere (dense)", 244.0, !at_cap, false).clicked() {
                    editor.add_sculpt_sphere();
                }
                ui.add_space(10.0);
                panel_title(ui, "Curve & Text");
                ui.horizontal(|ui| {
                    for preset in CurvePreset::ALL {
                        if button(ui, preset.label(), 118.0, !at_cap, false).clicked() {
                            editor.add_curve_action(preset);
                        }
                    }
                });
                ui.horizontal(|ui| {
                    if button(ui, "Text", 118.0, !at_cap, false).clicked() {
                        editor.add_text_action();
                    }
                });
                ui.label(
                    egui::RichText::new(
                        "Curves edit points in Edit mode; text uses a stroke font (lowercase shows as uppercase).",
                    )
                    .size(12.5)
                    .color(MUTED),
                );
                ui.add_space(10.0);
                panel_title(ui, "Lights");
                ui.horizontal(|ui| {
                    for kind in LightKind::ALL {
                        if button(
                            ui,
                            &format!("{} Light", kind.label()),
                            118.0,
                            true,
                            false,
                        )
                        .clicked()
                        {
                            editor.add_light(kind);
                        }
                    }
                });
                ui.label(
                    egui::RichText::new(
                        "First 8 visible lights shade; first 2 sun/spot cast shadows.                          Point lights never cast.",
                    )
                    .size(12.5)
                    .color(MUTED),
                );
                ui.add_space(10.0);
                panel_title(ui, "Rigging");
                if button(ui, "Armature", 118.0, true, false).clicked() {
                    editor.add_armature_action();
                }
                ui.label(
                    egui::RichText::new(
                        "Bones for posing and skinning. Rig mode edits bones;                          bind a mesh in the Rig panel.",
                    )
                    .size(12.5)
                    .color(MUTED),
                );
                ui.add_space(10.0);
                panel_title(ui, "Camera");
                if button(ui, "Camera", 118.0, true, false).clicked() {
                    editor.add_camera();
                }
                ui.label(
                    egui::RichText::new(
                        "Render uses the selected camera, else the first visible one.                          Props sets lens and look-through.",
                    )
                    .size(12.5)
                    .color(MUTED),
                );
                    });
            });
        });
    editor.floating_rects.push(response.response.rect);
}

/// Redo panel after a gizmo drag: exact value entry for the drag
/// just made. Closing it keeps the value; it also closes itself
/// when the selection moves to another object.
fn redo_panel(ctx: &egui::Context, editor: &mut Editor) {
    let Some(panel) = &editor.redo_panel else {
        return;
    };
    if editor.scene.selected != Some(panel.id) || editor.gizmo_active() {
        editor.redo_panel = None;
        return;
    }
    let (tool, axis, value) = (panel.tool, panel.axis, panel.value);
    // Scale panel shows the object's actual scale, not the drag
    // factor: the factor (0.01 in kaizen's video) read as if the
    // object had shrunk to 0.01 while the clamp held it at 0.05.
    let start_scale = panel
        .base_scene
        .transform_at(panel.id, editor.preview_frame())
        .map(|pose| pose.scale[axis])
        .unwrap_or(1.0);
    let display_value = if tool == Tool::Scale {
        (start_scale * value).clamp(0.05, 20.0)
    } else {
        value
    };
    let verb = match tool {
        Tool::Move => "Move",
        Tool::Rotate => "Rotate",
        Tool::Scale => "Scale",
        _ => "Transform",
    };
    // Wide ranges grown to cover the full drag value, so the
    // panel opening never clamps the drag it is adjusting:
    // Move at least ±100, Rotate ±3600, Scale actual 0.05..20.
    let (range, speed, decimals) = match tool {
        Tool::Move => (wide_range(value, 100.0), 0.05, 2),
        Tool::Rotate => (wide_range(value, 3600.0), 0.5, 1),
        Tool::Scale => (0.05..=20.0, 0.01, 2),
        _ => (-1.0..=1.0, 0.01, 2),
    };
    let mut shown = display_value;
    let mut changed = false;
    let mut close = false;
    // Compact: the panel hugs its content (title row + value and
    // slider row), no empty box. The slider track reads because
    // the theme rail color contrasts with the panel and trailing
    // fill is on (see apply_theme); the value field is dark with
    // light text at readable size.
    let response = egui::Area::new(egui::Id::unique("ainforge_redo"))
        .anchor(Align2::LEFT_BOTTOM, vec2(104.0, -76.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            floating_frame().show(ui, |ui| {
                ui.set_width(340.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!("{verb} {}", AXIS_NAMES[axis]))
                            .size(15.0)
                            .strong()
                            .color(AXIS_COLORS[axis]),
                    );
                    let spacer = (ui.available_width() - 72.0).max(0.0);
                    ui.add_space(spacer);
                    if button(ui, "Close", 72.0, true, false).clicked() {
                        close = true;
                    }
                });
                ui.horizontal(|ui| {
                    // Readable value at arm's length on the phone.
                    ui.style_mut().override_font_id = Some(FontId::proportional(16.0));
                    let value_response = ui.add_sized(
                        [96.0, 48.0],
                        egui::DragValue::new(&mut shown)
                            .speed(speed)
                            .fixed_decimals(decimals)
                            .range(range.clone()),
                    );
                    let slider_response = ui.add_sized(
                        [236.0, 48.0],
                        egui::Slider::new(&mut shown, range).show_value(false),
                    );
                    changed = value_response.changed() || slider_response.changed();
                });
            });
        });
    editor.floating_rects.push(response.response.rect);
    if close {
        editor.redo_panel = None;
    } else if changed {
        if let Some(panel) = &mut editor.redo_panel {
            // Convert the shown actual scale back to a drag
            // factor for apply_redo_value.
            panel.value = if tool == Tool::Scale {
                shown / start_scale.abs().max(0.05)
            } else {
                shown
            };
        }
        editor.apply_redo_value();
    }
}

/// Redo panel after a mesh operator: exact number entry for
/// the extrude/inset/bevel/loop cut just made. Adjusting
/// re-runs the operator from the pre-op snapshot and amends
/// its history entry. Closing keeps the value.
fn op_redo_panel(ctx: &egui::Context, editor: &mut Editor) {
    let Some(panel) = &editor.op_redo else {
        return;
    };
    if editor.mode != Mode::Edit || editor.scene.selected != Some(panel.id) || editor.gizmo_active()
    {
        editor.op_redo = None;
        return;
    }
    let (kind, value, cuts) = (panel.kind, panel.value, panel.cuts);
    let (param, range, speed, decimals) = match kind {
        OpKind::Extrude => ("Distance", wide_range(value, 2.0), 0.02, 2),
        OpKind::Inset => ("Thickness", 0.01..=value.max(1.0), 0.01, 2),
        OpKind::Bevel => ("Width", 0.01..=value.max(1.0), 0.01, 2),
        OpKind::LoopCut => ("Factor", 0.02..=0.98, 0.01, 2),
        _ => return,
    };
    let mut shown = value;
    let mut shown_cuts = cuts as i64;
    let mut changed = false;
    let mut close = false;
    let response = egui::Area::new(egui::Id::unique("ainforge_op_redo"))
        .anchor(Align2::LEFT_BOTTOM, vec2(104.0, -76.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            floating_frame().show(ui, |ui| {
                ui.set_width(340.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!("{} · {param}", kind.label()))
                            .size(15.0)
                            .strong()
                            .color(ORANGE),
                    );
                    let spacer = (ui.available_width() - 72.0).max(0.0);
                    ui.add_space(spacer);
                    if button(ui, "Close", 72.0, true, false).clicked() {
                        close = true;
                    }
                });
                ui.horizontal(|ui| {
                    // Readable value at arm's length on the phone.
                    ui.style_mut().override_font_id = Some(FontId::proportional(16.0));
                    let value_response = ui.add_sized(
                        [96.0, 48.0],
                        egui::DragValue::new(&mut shown)
                            .speed(speed)
                            .fixed_decimals(decimals)
                            .range(range.clone()),
                    );
                    let slider_response = ui.add_sized(
                        [236.0, 48.0],
                        egui::Slider::new(&mut shown, range).show_value(false),
                    );
                    changed = value_response.changed() || slider_response.changed();
                });
                if kind == OpKind::LoopCut {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Cuts").color(MUTED).size(13.0));
                        let cuts_response = ui.add_sized(
                            [92.0, 48.0],
                            egui::DragValue::new(&mut shown_cuts)
                                .speed(0.1)
                                .range(1..=8),
                        );
                        changed |= cuts_response.changed();
                        ui.label(
                            egui::RichText::new("Factor places a single cut")
                                .size(12.0)
                                .color(MUTED),
                        );
                    });
                }
            });
        });
    editor.floating_rects.push(response.response.rect);
    if close {
        editor.op_redo = None;
    } else if changed {
        if let Some(panel) = &mut editor.op_redo {
            panel.value = shown;
            panel.cuts = shown_cuts.clamp(1, 8) as u32;
        }
        editor.apply_op_redo();
    }
}

/// Confirmation for New/Open with unsaved work and for saving
/// over another project's file. Cancel keeps everything as is.
fn confirm_dialog(ctx: &egui::Context, editor: &mut Editor) {
    let (title, body, confirm_label) = match &editor.confirm {
        Some(ConfirmAction::NewProject) => (
            "Start a new project?",
            format!(
                "{} has unsaved changes. Starting a new project discards them.",
                editor.project_name
            ),
            "Discard and start new",
        ),
        Some(ConfirmAction::OpenProject(path)) => {
            let name = path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            (
                "Open another project?",
                format!(
                    "{} has unsaved changes. Opening {name} discards them from the editor.",
                    editor.project_name
                ),
                "Discard and open",
            )
        }
        Some(ConfirmAction::SaveOverwrite { file_name, .. }) => (
            "Overwrite saved project?",
            format!("{file_name} already exists in projects/. Saving replaces it."),
            "Overwrite",
        ),
        Some(ConfirmAction::OpenCloudProject { name }) => (
            "Open cloud project?",
            format!(
                "{} has unsaved changes. Opening {name} from cloud discards them from the editor.",
                editor.project_name
            ),
            "Discard and open",
        ),
        Some(ConfirmAction::RestoreCloudVersion { name, version, .. }) => (
            "Restore this version?",
            format!(
                "Version {version} of {name} becomes the current cloud version. \
                 The version it replaces stays in the list, so this can be undone."
            ),
            "Restore version",
        ),
        Some(ConfirmAction::DeleteCloudProject { name, .. }) => (
            "Delete cloud project?",
            format!("{name} will be deleted from your account. Local copies are not touched."),
            "Delete from cloud",
        ),
        Some(ConfirmAction::OpenGalleryCopy { name }) => (
            "Open gallery copy?",
            format!(
                "{} has unsaved changes. Opening a copy of {name} discards them \
                 from the editor.",
                editor.project_name
            ),
            "Discard and open copy",
        ),
        Some(ConfirmAction::DeleteGalleryItem { name, .. }) => (
            "Delete published model?",
            format!(
                "{name} will be removed from the public gallery for everyone. \
                 Your local project is not touched."
            ),
            "Delete from gallery",
        ),
        Some(ConfirmAction::BlockCreator { username, .. }) => (
            "Block this creator?",
            format!(
                "{username}'s models will be hidden from you, and you will stop \
                 following them. AinForge has no direct messages."
            ),
            "Block creator",
        ),
        Some(ConfirmAction::AdminRemoveItem { name, .. }) => (
            "Remove model (moderation)?",
            format!(
                "{name} will be removed permanently and its stored file cleared. \
                 This cannot be undone."
            ),
            "Remove permanently",
        ),
        None => return,
    };
    let mut confirmed = false;
    let mut cancelled = false;
    let response = egui::Area::new(egui::Id::unique("ainforge_confirm"))
        .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            floating_frame().show(ui, |ui| {
                ui.set_width(380.0);
                ui.label(egui::RichText::new(title).size(17.0).strong().color(TEXT));
                ui.add_space(6.0);
                ui.label(egui::RichText::new(body).color(MUTED));
                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    if button(ui, "Cancel", 150.0, true, false).clicked() {
                        cancelled = true;
                    }
                    ui.add_space(8.0);
                    if button(ui, confirm_label, 222.0, true, true).clicked() {
                        confirmed = true;
                    }
                });
            });
        });
    editor.floating_rects.push(response.response.rect);
    if cancelled {
        if matches!(editor.confirm, Some(ConfirmAction::OpenCloudProject { .. })) {
            editor.pending_cloud_open = None;
            editor.cloud_status = "Open cancelled — your unsaved work is still here.".to_string();
        }
        if matches!(editor.confirm, Some(ConfirmAction::OpenGalleryCopy { .. })) {
            editor.pending_gallery_open = None;
            editor.gallery_status = "Open cancelled — your unsaved work is still here.".to_string();
        }
        editor.confirm = None;
    } else if confirmed {
        match editor.confirm.take() {
            Some(ConfirmAction::NewProject) => editor.new_project(),
            Some(ConfirmAction::OpenProject(path)) => editor.open_project(&path),
            Some(ConfirmAction::SaveOverwrite { name, .. }) => editor.save_project(name),
            Some(ConfirmAction::OpenCloudProject { .. }) => {
                if let Some(downloaded) = editor.pending_cloud_open.take() {
                    editor.open_cloud_project(downloaded);
                }
            }
            Some(ConfirmAction::DeleteCloudProject { id, .. }) => editor.delete_cloud_project(id),
            Some(ConfirmAction::RestoreCloudVersion { id, version, .. }) => {
                editor.restore_cloud_version(id, version)
            }
            Some(ConfirmAction::OpenGalleryCopy { .. }) => {
                if let Some((title, payload)) = editor.pending_gallery_open.take() {
                    editor.open_gallery_copy(title, payload);
                }
            }
            Some(ConfirmAction::DeleteGalleryItem { id, .. }) => editor.delete_gallery_item(id),
            Some(ConfirmAction::BlockCreator { user_id, .. }) => {
                editor.block_gallery_creator(user_id)
            }
            Some(ConfirmAction::AdminRemoveItem { item_id, .. }) => {
                editor.admin_moderate(item_id, "remove")
            }
            None => {}
        }
    }
}

fn about_window(ctx: &egui::Context, editor: &mut Editor) {
    let response = egui::Window::new("About AinForge")
        .collapsible(false)
        .resizable(false)
        .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
        .show(ctx, |ui| {
            ui.label("Model, sculpt, and animate in 3D — right on your phone.");
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new(
                    "Object tools: add primitives, move / rotate / scale with the \
                     gizmo, parent objects, modifiers, undo, save projects, export \
                     OBJ / GLB / Roblox. Edit mode (top bar): select vertices, edges, \
                     and faces, extrude, inset, bevel, loop cut, merge, fill, delete. \
                     Sculpt mode: Draw, Smooth, Inflate, Flatten, and Pinch brushes \
                     with symmetry — drag on the mesh, two fingers orbit. Sign in \
                     with Discord (top bar) to sync projects and use the gallery; \
                     local editing works without an account. Animation lands in a \
                     later phase.",
                )
                .color(MUTED),
            );
            ui.add_space(10.0);
            if button(ui, "Close", 132.0, true, false).clicked() {
                editor.show_about = false;
            }
        });
    if let Some(response) = response {
        editor.floating_rects.push(response.response.rect);
    }
}

/// Group heading shared by right panels, floating cards, and
/// the hamburger dropdown: muted caps, same size everywhere.
fn panel_title(ui: &mut egui::Ui, title: &str) {
    ui.label(
        egui::RichText::new(title.to_uppercase())
            .size(12.5)
            .strong()
            .color(MUTED),
    );
    ui.add_space(6.0);
}

/// Shared body of every sidebar section: same padding, so
/// switching tabs never restyles the column.
fn right_panel_slot(ui: &mut egui::Ui, id: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    Frame::new().inner_margin(PANEL_PAD).show(ui, |ui| {
        ui.set_min_size(ui.available_size());
        ui.push_id(id, add_contents);
    });
}

/// Rounded tray that groups related buttons.
fn tray(ui: &mut egui::Ui, contents: impl FnOnce(&mut egui::Ui)) {
    Frame::new()
        .fill(PANEL)
        .corner_radius(RADIUS_PANEL)
        .inner_margin(2)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = vec2(2.0, 0.0);
                contents(ui);
            });
        });
}

/// Icon and label side by side.
fn action(
    ui: &mut egui::Ui,
    icon: Icon,
    label: &str,
    width: f32,
    enabled: bool,
    active: bool,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(width, 46.0), Sense::click());
    card(ui, rect, &response, enabled, active);
    let color = if enabled { TEXT } else { LINE };
    action_content(ui, rect, icon, label, color);
    response
}

/// The one filled orange button of a strip.
fn primary_action(ui: &mut egui::Ui, icon: Icon, label: &str, width: f32) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(width, 50.0), Sense::click());
    let press = ui.ctx().animate_bool_with_time(
        response.id.with("press"),
        response.is_pointer_button_down_on(),
        ANIM_S * 0.5,
    );
    ui.painter().rect_filled(
        rect.shrink(2.0 * press),
        egui::CornerRadius::same(RADIUS_PANEL),
        ORANGE,
    );
    action_content(ui, rect, icon, label, Color32::from_rgb(0x1C, 0x12, 0x06));
    response
}

fn action_content(ui: &egui::Ui, rect: Rect, icon: Icon, label: &str, color: Color32) {
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), FontId::proportional(14.0), color);
    // 22 for the icon and 8 between it and the text.
    let left = rect.center().x - (30.0 + galley.size().x) / 2.0;
    draw_icon(
        ui.painter(),
        icon,
        pos2(left + 11.0, rect.center().y),
        color,
    );
    let text = pos2(left + 30.0, rect.center().y - galley.size().y / 2.0);
    ui.painter().galley(text, galley, color);
}

/// Card behind every button and tile. Hover and selection ease
/// in, and a press shrinks the card a little.
fn card(ui: &egui::Ui, rect: Rect, response: &egui::Response, enabled: bool, active: bool) {
    let ctx = ui.ctx();
    let id = response.id;
    let hover = ctx.animate_bool_with_time(id.with("hover"), enabled && response.hovered(), ANIM_S);
    let press = ctx.animate_bool_with_time(
        id.with("press"),
        enabled && response.is_pointer_button_down_on(),
        ANIM_S * 0.5,
    );
    let on = ctx.animate_bool_with_time(id.with("on"), active, ANIM_S);
    let fill = PANEL
        .lerp_to_gamma(HOVER, hover)
        .lerp_to_gamma(ORANGE, 0.2 * on)
        .lerp_to_gamma(ACTIVE_BG, press);
    let card = rect.shrink(2.0 * press);
    ui.painter()
        .rect_filled(card, egui::CornerRadius::same(RADIUS_CONTROL), fill);
    if on > 0.0 {
        ui.painter().rect_stroke(
            card,
            egui::CornerRadius::same(RADIUS_CONTROL),
            Stroke::new(1.2, ORANGE.gamma_multiply(on)),
            StrokeKind::Inside,
        );
    }
}

/// Flat text button, 48 design points tall. Disabled buttons render dimmed and
/// ignore taps; active buttons get the orange edge.
fn button(
    ui: &mut egui::Ui,
    label: &str,
    width: f32,
    enabled: bool,
    active: bool,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(width, 48.0), Sense::click());
    card(ui, rect, &response, enabled, active);
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(14.0),
        if enabled { TEXT } else { LINE },
    );
    response
}

/// Icon over label, well above the 48 design point minimum so
/// thumbs hit it without looking.
fn tile(
    ui: &mut egui::Ui,
    size: egui::Vec2,
    label: &str,
    icon: Icon,
    active: bool,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    card(ui, rect, &response, true, active);
    let icon_center = pos2(rect.center().x, rect.top() + 24.0);
    draw_icon(
        ui.painter(),
        icon,
        icon_center,
        if active { ORANGE } else { MUTED },
    );
    ui.painter().text(
        pos2(rect.center().x, rect.bottom() - 13.0),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(12.5),
        if active { TEXT } else { MUTED },
    );
    response
}

fn icon_button(ui: &mut egui::Ui, icon: Icon, dimmed: bool) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(48.0, 48.0), Sense::click());
    card(ui, rect, &response, !dimmed, false);
    draw_icon(
        ui.painter(),
        icon,
        rect.center(),
        if dimmed { LINE } else { TEXT },
    );
    response
}

#[derive(Clone, Copy)]
enum Icon {
    Add,
    Duplicate,
    Reset,
    Render,
    Anim,
    Cursor,
    Move,
    Rotate,
    Scale,
    Orbit,
    Pan,
    Props,
    Mods,
    Mat,
    Bone,
    Files,
    Gallery,
    Extrude,
    Inset,
    Bevel,
    LoopCut,
    Merge,
    Fill,
    Delete,
    Eye,
    EyeOff,
    Undo,
    Redo,
    BrushDraw,
    BrushSmooth,
    BrushInflate,
    BrushFlatten,
    BrushPinch,
    Cube,
    Sphere,
    Plane,
    Mirror,
    Import,
    Export,
    Camera,
    Text,
    Curve,
}

/// Icons are drawn, not font glyphs: the default egui font has no
/// icon set, and drawn shapes stay crisp at any density.
fn draw_icon(painter: &egui::Painter, icon: Icon, center: Pos2, color: Color32) {
    let stroke = Stroke::new(2.0, color);
    match icon {
        Icon::Add => {
            painter.line_segment([center + vec2(-8.0, 0.0), center + vec2(8.0, 0.0)], stroke);
            painter.line_segment([center + vec2(0.0, -8.0), center + vec2(0.0, 8.0)], stroke);
        }
        Icon::Cube => {
            // Isometric cube: hexagon outline + Y junction.
            let top = center + vec2(0.0, -11.0);
            let upper_right = center + vec2(10.0, -5.0);
            let lower_right = center + vec2(10.0, 6.0);
            let bottom = center + vec2(0.0, 11.0);
            let lower_left = center + vec2(-10.0, 6.0);
            let upper_left = center + vec2(-10.0, -5.0);
            let middle = center + vec2(0.0, 1.0);
            painter.add(egui::Shape::closed_line(
                vec![
                    top,
                    upper_right,
                    lower_right,
                    bottom,
                    lower_left,
                    upper_left,
                ],
                stroke,
            ));
            for corner in [top, lower_left, lower_right] {
                painter.line_segment([middle, corner], stroke);
            }
        }
        Icon::Sphere => {
            // Ball: outline + latitude/longitude arcs.
            painter.circle_stroke(center, 11.0, stroke);
            let mut latitude = Vec::new();
            let mut longitude = Vec::new();
            for step in 0..=24 {
                let angle = step as f32 / 24.0 * std::f32::consts::TAU;
                latitude.push(center + vec2(angle.cos() * 11.0, angle.sin() * 4.0));
                longitude.push(center + vec2(angle.cos() * 4.5, angle.sin() * 11.0));
            }
            painter.add(egui::Shape::closed_line(latitude, stroke));
            painter.add(egui::Shape::closed_line(longitude, stroke));
        }
        Icon::Plane => {
            // Flat ground plane in perspective, with a grid cross.
            let back_left = center + vec2(-6.0, -7.0);
            let back_right = center + vec2(12.0, -7.0);
            let front_right = center + vec2(6.0, 8.0);
            let front_left = center + vec2(-12.0, 8.0);
            painter.add(egui::Shape::closed_line(
                vec![back_left, back_right, front_right, front_left],
                stroke,
            ));
            painter.line_segment([center + vec2(3.0, -7.0), center + vec2(-3.0, 8.0)], stroke);
            painter.line_segment([center + vec2(-9.0, 0.5), center + vec2(9.0, 0.5)], stroke);
        }
        Icon::Mirror => {
            // Two triangles facing across a center mirror line.
            painter.line_segment(
                [center + vec2(0.0, -11.0), center + vec2(0.0, 11.0)],
                stroke,
            );
            for sign in [-1.0_f32, 1.0] {
                painter.add(egui::Shape::closed_line(
                    vec![
                        center + vec2(sign * 3.0, -7.0),
                        center + vec2(sign * 11.0, 0.0),
                        center + vec2(sign * 3.0, 7.0),
                    ],
                    stroke,
                ));
            }
        }
        Icon::Import | Icon::Export => {
            // Tray with an arrow pointing in (import) or out (export).
            let tray = vec![
                center + vec2(-11.0, 2.0),
                center + vec2(-11.0, 10.0),
                center + vec2(11.0, 10.0),
                center + vec2(11.0, 2.0),
            ];
            painter.add(egui::Shape::line(tray, stroke));
            let (tail, tip) = if matches!(icon, Icon::Import) {
                (center + vec2(0.0, -11.0), center + vec2(0.0, 4.0))
            } else {
                (center + vec2(0.0, 4.0), center + vec2(0.0, -11.0))
            };
            let dir = if matches!(icon, Icon::Import) {
                1.0
            } else {
                -1.0
            };
            painter.line_segment([tail, tip], stroke);
            painter.line_segment([tip, tip + vec2(-5.0, -dir * 5.0)], stroke);
            painter.line_segment([tip, tip + vec2(5.0, -dir * 5.0)], stroke);
        }
        Icon::Camera => {
            // Camera body + lens + top bump, distinct from Render.
            painter.rect_stroke(
                Rect::from_center_size(center + vec2(0.0, 2.0), vec2(22.0, 15.0)),
                egui::CornerRadius::same(3),
                stroke,
                StrokeKind::Middle,
            );
            painter.line_segment(
                [center + vec2(-5.0, -5.5), center + vec2(-3.0, -10.0)],
                stroke,
            );
            painter.line_segment(
                [center + vec2(-3.0, -10.0), center + vec2(4.0, -10.0)],
                stroke,
            );
            painter.line_segment(
                [center + vec2(4.0, -10.0), center + vec2(6.0, -5.5)],
                stroke,
            );
            painter.circle_stroke(center + vec2(0.0, 2.0), 4.5, stroke);
            painter.circle_filled(center + vec2(0.0, 2.0), 1.8, color);
        }
        Icon::Text => {
            painter.line_segment(
                [center + vec2(-8.0, -9.0), center + vec2(8.0, -9.0)],
                stroke,
            );
            painter.line_segment([center + vec2(0.0, -9.0), center + vec2(0.0, 9.0)], stroke);
        }
        Icon::Curve => {
            let points = (0..=16)
                .map(|i| {
                    let t = i as f32 / 16.0;
                    center + vec2(t * 22.0 - 11.0, (t * std::f32::consts::TAU).sin() * 7.0)
                })
                .collect();
            painter.add(egui::Shape::line(points, stroke));
        }
        Icon::Duplicate => {
            for offset in [vec2(-3.0, -3.0), vec2(3.0, 3.0)] {
                painter.rect_stroke(
                    Rect::from_center_size(center + offset, vec2(12.0, 12.0)),
                    egui::CornerRadius::same(2),
                    stroke,
                    StrokeKind::Middle,
                );
            }
        }
        Icon::Reset => {
            painter.circle_stroke(center, 8.0, stroke);
            painter.circle_filled(center, 2.5, color);
        }
        Icon::Render => {
            painter.rect_stroke(
                Rect::from_center_size(center, vec2(20.0, 15.0)),
                egui::CornerRadius::same(3),
                stroke,
                StrokeKind::Middle,
            );
            painter.circle_stroke(center, 3.5, stroke);
        }
        Icon::Anim => {
            painter.add(egui::Shape::convex_polygon(
                vec![
                    center + vec2(-6.0, -8.0),
                    center + vec2(8.0, 0.0),
                    center + vec2(-6.0, 8.0),
                ],
                color,
                Stroke::NONE,
            ));
        }
        Icon::Cursor => {
            let points = vec![
                center + vec2(-7.0, -11.0),
                center + vec2(9.0, 4.0),
                center + vec2(1.0, 5.0),
                center + vec2(5.0, 12.0),
                center + vec2(1.0, 13.5),
                center + vec2(-3.0, 6.0),
                center + vec2(-7.0, 10.0),
            ];
            painter.add(egui::Shape::closed_line(points, stroke));
        }
        Icon::Gallery => {
            // Picture frame: sun dot + mountain line.
            painter.rect_stroke(
                Rect::from_center_size(center, vec2(22.0, 18.0)),
                egui::CornerRadius::same(2),
                stroke,
                StrokeKind::Inside,
            );
            painter.circle_stroke(center + vec2(-5.0, -3.0), 2.5, stroke);
            painter.line_segment([center + vec2(-9.0, 7.0), center + vec2(-2.0, 0.0)], stroke);
            painter.line_segment([center + vec2(-2.0, 0.0), center + vec2(3.0, 4.0)], stroke);
            painter.line_segment([center + vec2(3.0, 4.0), center + vec2(9.0, 7.0)], stroke);
        }
        Icon::Move => {
            // Four arrows from a center dot.
            for dir in [
                vec2(0.0, -1.0),
                vec2(0.0, 1.0),
                vec2(-1.0, 0.0),
                vec2(1.0, 0.0),
            ] {
                let tip = center + dir * 12.0;
                let side = vec2(-dir.y, dir.x);
                painter.line_segment([center, tip], stroke);
                painter.line_segment([tip, tip - dir * 5.0 + side * 4.0], stroke);
                painter.line_segment([tip, tip - dir * 5.0 - side * 4.0], stroke);
            }
            painter.circle_filled(center, 2.5, color);
        }
        Icon::Rotate => {
            // Circular arrow: arc plus arrowhead at the gap.
            let mut points = Vec::new();
            for step in 0..=24 {
                let angle = -0.6 + step as f32 / 24.0 * 4.6;
                points.push(center + vec2(angle.cos(), angle.sin()) * 10.0);
            }
            painter.add(egui::Shape::line(points, stroke));
            let tip = center + vec2((-0.6_f32).cos(), (-0.6_f32).sin()) * 10.0;
            painter.line_segment([tip, tip + vec2(1.0, -6.0)], stroke);
            painter.line_segment([tip, tip + vec2(6.0, 1.0)], stroke);
        }
        Icon::Scale => {
            // Square with a diagonal arrow growing out of it.
            let rect = Rect::from_center_size(center + vec2(-2.0, 2.0), vec2(15.0, 15.0));
            painter.rect_stroke(
                rect,
                egui::CornerRadius::same(2),
                stroke,
                StrokeKind::Inside,
            );
            let tip = center + vec2(12.0, -12.0);
            painter.line_segment([center + vec2(2.0, -2.0), tip], stroke);
            painter.line_segment([tip, tip + vec2(-6.0, 0.5)], stroke);
            painter.line_segment([tip, tip + vec2(-0.5, 6.0)], stroke);
        }
        Icon::Orbit => {
            painter.circle_stroke(center, 10.0, stroke);
            painter.circle_filled(center + vec2(10.0, -4.0), 3.0, color);
            painter.circle_filled(center, 2.5, color);
        }
        Icon::Pan => {
            for dir in [
                vec2(0.0, -1.0),
                vec2(0.0, 1.0),
                vec2(-1.0, 0.0),
                vec2(1.0, 0.0),
            ] {
                painter.line_segment([center, center + dir * 11.0], stroke);
                painter.circle_filled(center + dir * 11.0, 2.8, color);
            }
        }
        Icon::Props => {
            for (dy, knob_x) in [(-6.0, 4.0), (6.0, -4.0)] {
                painter.line_segment([center + vec2(-10.0, dy), center + vec2(10.0, dy)], stroke);
                painter.circle_filled(center + vec2(knob_x, dy), 3.2, color);
            }
        }
        Icon::Files => {
            // Folder outline with a tab.
            let points = vec![
                center + vec2(-11.0, 9.0),
                center + vec2(-11.0, -8.0),
                center + vec2(-4.0, -8.0),
                center + vec2(-1.0, -4.0),
                center + vec2(11.0, -4.0),
                center + vec2(11.0, 9.0),
            ];
            painter.add(egui::Shape::closed_line(points, stroke));
        }
        Icon::Eye | Icon::EyeOff => {
            painter.circle_stroke(center, 5.0, stroke);
            painter.circle_filled(center, 2.2, color);
            painter.line_segment(
                [center + vec2(-11.0, 0.0), center + vec2(-6.0, -4.0)],
                stroke,
            );
            painter.line_segment([center + vec2(11.0, 0.0), center + vec2(6.0, -4.0)], stroke);
            painter.line_segment(
                [center + vec2(-11.0, 0.0), center + vec2(-6.0, 4.0)],
                stroke,
            );
            painter.line_segment([center + vec2(11.0, 0.0), center + vec2(6.0, 4.0)], stroke);
            if matches!(icon, Icon::EyeOff) {
                painter.line_segment([center + vec2(-9.0, 9.0), center + vec2(9.0, -9.0)], stroke);
            }
        }
        Icon::Mods => {
            // Stacked layers: the modifier stack.
            for dy in [-8.0, 0.0, 8.0] {
                let points = vec![
                    center + vec2(-11.0, dy),
                    center + vec2(0.0, dy - 5.0),
                    center + vec2(11.0, dy),
                    center + vec2(0.0, dy + 5.0),
                ];
                painter.add(egui::Shape::closed_line(points, stroke));
            }
        }
        Icon::Mat => {
            // Material sphere: circle with a highlight arc.
            painter.circle_stroke(center, 11.0, stroke);
            painter.circle_filled(center + vec2(-4.0, -4.0), 2.5, color);
            painter.line_segment(
                [center + vec2(-11.0, 3.0), center + vec2(11.0, 3.0)],
                stroke,
            );
        }
        Icon::Bone => {
            // Diagonal bone: shaft with knobs at both ends.
            painter.line_segment([center + vec2(-7.0, 7.0), center + vec2(7.0, -7.0)], stroke);
            for offset in [
                vec2(-9.0, 5.0),
                vec2(-5.0, 9.0),
                vec2(5.0, -9.0),
                vec2(9.0, -5.0),
            ] {
                painter.circle_stroke(center + offset, 3.5, stroke);
            }
        }
        Icon::Extrude => {
            // Face square with an arrow pulling it up.
            let rect = Rect::from_center_size(center + vec2(0.0, 6.0), vec2(16.0, 12.0));
            painter.rect_stroke(
                rect,
                egui::CornerRadius::same(2),
                stroke,
                StrokeKind::Inside,
            );
            painter.line_segment([center + vec2(0.0, 0.0), center + vec2(0.0, -11.0)], stroke);
            painter.line_segment(
                [center + vec2(0.0, -12.0), center + vec2(-5.0, -6.0)],
                stroke,
            );
            painter.line_segment(
                [center + vec2(0.0, -12.0), center + vec2(5.0, -6.0)],
                stroke,
            );
        }
        Icon::Inset => {
            // Nested squares: a face inside a face.
            for size in [22.0, 12.0] {
                let rect = Rect::from_center_size(center, vec2(size, size));
                painter.rect_stroke(
                    rect,
                    egui::CornerRadius::same(2),
                    stroke,
                    StrokeKind::Inside,
                );
            }
        }
        Icon::Bevel => {
            // Square with one corner cut flat.
            let points = vec![
                center + vec2(-10.0, -10.0),
                center + vec2(4.0, -10.0),
                center + vec2(10.0, -4.0),
                center + vec2(10.0, 10.0),
                center + vec2(-10.0, 10.0),
            ];
            painter.add(egui::Shape::closed_line(points, stroke));
        }
        Icon::LoopCut => {
            // Square with a cut line across it.
            let rect = Rect::from_center_size(center, vec2(22.0, 22.0));
            painter.rect_stroke(
                rect,
                egui::CornerRadius::same(2),
                stroke,
                StrokeKind::Inside,
            );
            painter.line_segment(
                [center + vec2(-3.0, -11.0), center + vec2(-3.0, 11.0)],
                stroke,
            );
        }
        Icon::Merge => {
            // Two vertices collapsing into one.
            painter.circle_stroke(center + vec2(-8.0, -8.0), 4.0, stroke);
            painter.circle_stroke(center + vec2(8.0, -8.0), 4.0, stroke);
            painter.line_segment(
                [center + vec2(-6.0, -4.0), center + vec2(-2.0, 6.0)],
                stroke,
            );
            painter.line_segment([center + vec2(6.0, -4.0), center + vec2(2.0, 6.0)], stroke);
            painter.circle_filled(center + vec2(0.0, 9.0), 3.5, color);
        }
        Icon::Fill => {
            // Loop outline with a filled center.
            let rect = Rect::from_center_size(center, vec2(22.0, 22.0));
            painter.rect_stroke(
                rect,
                egui::CornerRadius::same(2),
                stroke,
                StrokeKind::Inside,
            );
            let inner = Rect::from_center_size(center, vec2(12.0, 12.0));
            painter.rect_filled(inner, egui::CornerRadius::same(2), color);
        }
        Icon::Delete => {
            // X over a face square.
            let rect = Rect::from_center_size(center, vec2(22.0, 22.0));
            painter.rect_stroke(
                rect,
                egui::CornerRadius::same(2),
                stroke,
                StrokeKind::Inside,
            );
            painter.line_segment([center + vec2(-6.0, -6.0), center + vec2(6.0, 6.0)], stroke);
            painter.line_segment([center + vec2(6.0, -6.0), center + vec2(-6.0, 6.0)], stroke);
        }
        Icon::BrushDraw => {
            // Clay mound rising off a ground line.
            painter.line_segment(
                [center + vec2(-11.0, 9.0), center + vec2(11.0, 9.0)],
                stroke,
            );
            let mut points = Vec::new();
            for step in 0..=16 {
                let angle = std::f32::consts::PI * step as f32 / 16.0;
                points.push(center + vec2(-angle.cos() * 9.0, 9.0 - angle.sin() * 13.0));
            }
            painter.add(egui::Shape::line(points, stroke));
            painter.circle_filled(center + vec2(0.0, -8.0), 2.2, color);
        }
        Icon::BrushSmooth => {
            // A bump settling into a gentle wave.
            let mut points = Vec::new();
            for step in 0..=24 {
                let x = -11.0 + 22.0 * step as f32 / 24.0;
                let y = (x * 0.45).sin() * 4.5;
                points.push(center + vec2(x, y));
            }
            painter.add(egui::Shape::line(points, stroke));
            painter.line_segment(
                [center + vec2(-11.0, 10.0), center + vec2(11.0, 10.0)],
                stroke,
            );
        }
        Icon::BrushInflate => {
            // Circle with arrows pushing outward.
            painter.circle_stroke(center, 7.0, stroke);
            for dir in [
                vec2(0.0, -1.0),
                vec2(0.0, 1.0),
                vec2(-1.0, 0.0),
                vec2(1.0, 0.0),
            ] {
                let tip = center + dir * 12.5;
                let side = vec2(-dir.y, dir.x);
                painter.line_segment([center + dir * 8.5, tip], stroke);
                painter.line_segment([tip, tip - dir * 4.0 + side * 3.5], stroke);
                painter.line_segment([tip, tip - dir * 4.0 - side * 3.5], stroke);
            }
        }
        Icon::BrushFlatten => {
            // Flat bar pressing a bump down to a line.
            painter.line_segment(
                [center + vec2(-11.0, -8.0), center + vec2(11.0, -8.0)],
                stroke,
            );
            painter.line_segment([center + vec2(0.0, -8.0), center + vec2(0.0, 0.0)], stroke);
            painter.line_segment([center + vec2(0.0, 1.0), center + vec2(-4.0, -4.0)], stroke);
            painter.line_segment([center + vec2(0.0, 1.0), center + vec2(4.0, -4.0)], stroke);
            painter.line_segment(
                [center + vec2(-11.0, 9.0), center + vec2(11.0, 9.0)],
                stroke,
            );
        }
        Icon::BrushPinch => {
            // Arrows pulling in toward a center point.
            painter.circle_filled(center, 2.5, color);
            for dir in [
                vec2(0.0, -1.0),
                vec2(0.0, 1.0),
                vec2(-1.0, 0.0),
                vec2(1.0, 0.0),
            ] {
                let tail = center + dir * 12.5;
                let tip = center + dir * 5.0;
                let side = vec2(-dir.y, dir.x);
                painter.line_segment([tail, tip], stroke);
                painter.line_segment([tip, tip + dir * 4.0 + side * 3.5], stroke);
                painter.line_segment([tip, tip + dir * 4.0 - side * 3.5], stroke);
            }
        }
        Icon::Undo | Icon::Redo => {
            // Curved arrow; redo mirrors undo.
            let sign = if matches!(icon, Icon::Undo) {
                -1.0
            } else {
                1.0
            };
            let mut points = Vec::new();
            for step in 0..=16 {
                let angle = std::f32::consts::FRAC_PI_2
                    + sign * (step as f32 / 16.0) * std::f32::consts::PI * 1.15;
                points.push(center + vec2(angle.cos() * 9.0, -angle.sin() * 9.0 + 2.0));
            }
            painter.add(egui::Shape::line(points, stroke));
            let tip = center + vec2(0.0, -7.0);
            painter.line_segment([tip, tip + vec2(sign * 6.0, -1.0)], stroke);
            painter.line_segment([tip, tip + vec2(sign * 1.0, 6.0)], stroke);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::{format_size, format_updated_at, scale_drag_factor};

    fn cube_mesh() -> EditMesh {
        EditMesh::from_primitive(PrimitiveKind::Cube)
    }

    #[test]
    fn studio_chrome_hidden_on_phone_shown_on_larger_screens() {
        // Landscape phones get the studio layout too, left
        // column included. The design-space content rect
        // (1604x720) must not decide this.
        assert!(studio_chrome(vec2(800.0, 360.0)));
        assert!(studio_left_column(vec2(800.0, 360.0)));
        assert!(studio_chrome(vec2(915.0, 412.0)));
        assert!(studio_left_column(vec2(915.0, 412.0)));
        // Genuinely small surface: old toolbar, no studio chrome.
        assert!(!studio_chrome(vec2(500.0, 280.0)));
        assert!(!studio_left_column(vec2(500.0, 280.0)));
        // Tall enough for the header but too narrow for the
        // left column.
        assert!(studio_chrome(vec2(600.0, 360.0)));
        assert!(!studio_left_column(vec2(600.0, 360.0)));
        // Tablet / desktop: full studio chrome.
        assert!(studio_chrome(vec2(1280.0, 800.0)));
        assert!(studio_left_column(vec2(1280.0, 800.0)));
    }

    #[test]
    fn selection_converts_between_modes() {
        let mesh = cube_mesh();
        // Top face (+Z, index 0) to vertices to edges to faces.
        let mut selection = EditSelection::default();
        selection.faces.insert(0);
        let vertices = convert_selection(&mesh, &selection, SelectMode::Face, SelectMode::Vertex);
        assert_eq!(vertices.vertices.len(), 4);
        let edges = convert_selection(&mesh, &vertices, SelectMode::Vertex, SelectMode::Edge);
        assert_eq!(edges.edges.len(), 4);
        let faces = convert_selection(&mesh, &edges, SelectMode::Edge, SelectMode::Face);
        assert_eq!(faces.faces, BTreeSet::from([0]));
        // Derived faces from a partial vertex selection: three
        // corners select no face.
        let partial = EditSelection {
            vertices: BTreeSet::from([4, 5, 7]),
            ..Default::default()
        };
        assert!(derived_faces(&mesh, &partial, SelectMode::Vertex).is_empty());
    }

    #[test]
    fn nearest_candidate_respects_threshold() {
        let candidates = vec![
            (1, pos2(100.0, 100.0)),
            (2, pos2(130.0, 100.0)),
            (3, pos2(400.0, 400.0)),
        ];
        assert_eq!(
            nearest_candidate(&candidates, pos2(112.0, 100.0), 36.0),
            Some(1)
        );
        assert_eq!(
            nearest_candidate(&candidates, pos2(124.0, 100.0), 36.0),
            Some(2)
        );
        // Nothing within a thumb of the tap: no selection.
        assert_eq!(
            nearest_candidate(&candidates, pos2(200.0, 200.0), 36.0),
            None
        );
        let edges = vec![((4, 5), pos2(0.0, 0.0), pos2(100.0, 0.0))];
        assert_eq!(
            nearest_edge_candidate(&edges, pos2(50.0, 20.0), 32.0),
            Some((4, 5))
        );
        assert_eq!(nearest_edge_candidate(&edges, pos2(50.0, 40.0), 32.0), None);
    }

    #[test]
    fn pick_face_hits_front_face_only() {
        let mesh = cube_mesh();
        // Ray down onto the top face.
        let (face, point) =
            pick_face(&mesh, Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z).expect("top hit");
        assert_eq!(face, 0);
        assert!((point.z - 1.0).abs() < 1e-6);
        // Ray that misses the cube entirely.
        assert!(pick_face(&mesh, Vec3::new(5.0, 0.0, 5.0), Vec3::NEG_Z).is_none());
        // From below, the bottom face (index 1) wins, not the top.
        let (face, _) = pick_face(&mesh, Vec3::new(0.0, 0.0, -5.0), Vec3::Z).expect("bottom hit");
        assert_eq!(face, 1);
    }

    fn edit_editor() -> Editor {
        let mut editor = Editor::new(None);
        editor.viewport_rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(1200.0, 594.0));
        editor.enter_edit();
        assert_eq!(editor.mode, Mode::Edit);
        editor
    }

    #[test]
    fn enter_exit_edit_restores_pristine() {
        let mut editor = Editor::new(None);
        let id = editor.selected_mesh().expect("cube selected");
        assert!(!editor.scene.get(id).unwrap().is_edited());
        editor.enter_edit();
        assert!(editor.scene.get(id).unwrap().is_edited());
        editor.exit_edit();
        // Untouched conversion: back to pristine, no history.
        assert!(!editor.scene.get(id).unwrap().is_edited());
        assert!(!editor.history.can_undo());
        // Camera cannot enter edit mode, and says why.
        let camera = editor
            .scene
            .objects()
            .iter()
            .find(|o| o.kind == ObjectKind::Camera)
            .map(|o| o.id)
            .unwrap();
        editor.scene.selected = Some(camera);
        editor.enter_edit();
        assert_eq!(editor.mode, Mode::Object);
        assert!(editor.status.contains("no mesh to edit"));
    }

    fn sculpt_editor() -> Editor {
        let mut editor = Editor::new(None);
        editor.viewport_rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(1200.0, 594.0));
        editor.enter_sculpt();
        assert_eq!(editor.mode, Mode::Sculpt);
        editor
    }

    #[test]
    fn enter_exit_sculpt_restores_pristine_and_refuses_fixtures() {
        let mut editor = Editor::new(None);
        let id = editor.selected_mesh().expect("cube selected");
        editor.enter_sculpt();
        assert!(editor.scene.get(id).unwrap().is_edited());
        // An 8-vertex cube is coarse clay: the hint says so
        // and points at Subdivide + Apply.
        assert!(editor.status.contains("Subdivide"), "{}", editor.status);
        editor.exit_edit();
        assert!(!editor.scene.get(id).unwrap().is_edited());
        assert!(!editor.history.can_undo());
        // Camera and light have no mesh to sculpt, and say why.
        for kind in [ObjectKind::Camera, ObjectKind::Light(LightKind::Sun)] {
            let fixture = editor
                .scene
                .objects()
                .iter()
                .find(|o| o.kind == kind)
                .map(|o| o.id)
                .unwrap();
            editor.scene.selected = Some(fixture);
            editor.enter_sculpt();
            assert_eq!(editor.mode, Mode::Object);
            assert!(
                editor.status.contains("no mesh to sculpt"),
                "{}",
                editor.status
            );
        }
    }

    #[test]
    fn make_sculptable_subdivides_and_draw_displaces() {
        let mut editor = sculpt_editor();
        let id = editor.selected_mesh().unwrap();
        assert_eq!(editor.sculpt_vertex_count(), Some(8));
        editor.make_sculptable();
        let count = editor.sculpt_vertex_count().unwrap();
        assert!(count > 50, "subdivided count {count}");
        assert!(editor.status.contains("8 →"), "{}", editor.status);
        // Draw dab visibly moves vertices off the cage.
        let before = editor.scene.get(id).unwrap().edited_mesh.clone().unwrap();
        let mesh = editor.scene.ensure_editable(id).unwrap();
        let mut stroke = SculptStroke::new(mesh, 0.8).unwrap();
        let moved = stroke
            .dab(
                mesh,
                SculptDab {
                    brush: SculptBrush::Draw,
                    center: Vec3::new(0.0, 0.0, 1.0),
                    normal: Vec3::Z,
                    radius: 0.8,
                    strength: 1.0,
                    symmetry: SculptSymmetry::default(),
                },
            )
            .unwrap();
        assert!(moved > 0);
        let after = editor.scene.get(id).unwrap().edited_mesh.clone().unwrap();
        let max_delta = before
            .vertices
            .iter()
            .zip(&after.vertices)
            .map(|(a, b)| (*b - *a).length())
            .fold(0.0f32, f32::max);
        assert!(max_delta > 0.05, "visible displacement {max_delta}");
        // Undo returns the coarse cube.
        editor.undo();
        assert_eq!(editor.sculpt_vertex_count(), Some(8));
    }

    #[test]
    fn insert_key_without_selection_keys_first_object() {
        let mut editor = Editor::new(None);
        assert!(editor.autokey, "Auto Key on by default");
        editor.scene.selected = None;
        editor.show_timeline = true;
        editor.insert_key();
        let id = editor.scene.selected.expect("fallback selection");
        assert!(editor
            .scene
            .animation
            .track(id)
            .is_some_and(|track| track.has_key_at(editor.key_frame())));
    }

    #[test]
    fn sculpt_stroke_is_one_undo_entry_exact_restore() {
        let mut editor = sculpt_editor();
        editor.sculpt_radius = 1.5;
        editor.sculpt_strength = 1.0;
        let id = editor.selected_mesh().unwrap();
        let original = editor.scene.get(id).unwrap().edited_mesh.clone().unwrap();
        // Press on the cube's top face (world z=2), drag across it.
        let start = editor
            .project_to_screen(Vec3::new(0.0, 0.0, 2.0))
            .expect("top face on screen");
        assert!(editor.sculpt_press(start), "sculpt press owns the drag");
        editor.sculpt_drag_to(start + vec2(50.0, 10.0));
        editor.sculpt_drag_to(start + vec2(110.0, 25.0));
        editor.sculpt_release();
        let sculpted = editor.scene.get(id).unwrap().edited_mesh.clone().unwrap();
        assert_ne!(sculpted, original, "stroke moved vertices");
        // One undo for the whole stroke, exact restore; redo
        // brings the sculpt back.
        editor.undo();
        assert_eq!(
            editor.scene.get(id).unwrap().edited_mesh.as_ref(),
            Some(&original),
            "undo restores the exact pre-stroke mesh"
        );
        assert!(!editor.history.can_undo(), "one entry for the whole stroke");
        assert_eq!(editor.mode, Mode::Sculpt, "undo stays in sculpt mode");
        editor.redo();
        assert_eq!(
            editor.scene.get(id).unwrap().edited_mesh.as_ref(),
            Some(&sculpted)
        );
    }

    #[test]
    fn sculpt_press_on_miss_owns_drag_without_history() {
        let mut editor = sculpt_editor();
        let id = editor.selected_mesh().unwrap();
        let original = editor.scene.get(id).unwrap().edited_mesh.clone().unwrap();
        // Corner of the viewport: ray misses the cube. The
        // press is still owned (no accidental orbit), but no
        // dab lands and no history is recorded.
        assert!(editor.sculpt_press(pos2(6.0, 6.0)));
        editor.sculpt_drag_to(pos2(40.0, 20.0));
        editor.sculpt_release();
        assert_eq!(
            editor.scene.get(id).unwrap().edited_mesh.as_ref(),
            Some(&original)
        );
        assert!(!editor.history.can_undo());
        // Cancel mid-stroke restores the pre-stroke mesh.
        editor.sculpt_radius = 1.5;
        editor.sculpt_strength = 1.0;
        let start = editor.project_to_screen(Vec3::new(0.0, 0.0, 2.0)).unwrap();
        assert!(editor.sculpt_press(start));
        editor.sculpt_cancel();
        assert_eq!(
            editor.scene.get(id).unwrap().edited_mesh.as_ref(),
            Some(&original)
        );
        assert!(!editor.history.can_undo());
    }

    #[test]
    fn sculpt_cap_refuses_stroke_with_count() {
        let mut editor = Editor::new(None);
        editor.viewport_rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(1200.0, 594.0));
        let id = editor.selected_mesh().unwrap();
        editor.scene.get_mut(id).unwrap().edited_mesh = Some(std::sync::Arc::new(EditMesh::new(
            vec![Vec3::ZERO; MAX_SCULPT_VERTICES + 1],
            Vec::new(),
        )));
        editor.enter_sculpt();
        assert_eq!(editor.mode, Mode::Sculpt);
        assert!(editor.status.contains("sculpt cap"), "{}", editor.status);
        assert!(editor.sculpt_press(pos2(600.0, 297.0)), "press still owned");
        editor.sculpt_release();
        assert!(!editor.history.can_undo(), "refused stroke records nothing");
    }

    #[test]
    fn wire_view_carries_into_sculpt_and_back() {
        let mut editor = Editor::new(None);
        editor.viewport_rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(1200.0, 594.0));
        editor.shading = Shading::Wireframe;
        editor.set_mode(Mode::Sculpt);
        let frame = editor.frame_scene();
        assert_eq!(frame.shading, Shading::Wireframe);
        assert!(frame.objects[0].outline);

        // Solid picked inside Sculpt really is solid, and stays
        // that way after leaving.
        editor.shading = Shading::Solid;
        let frame = editor.frame_scene();
        assert_eq!(frame.shading, Shading::Solid);
        assert!(!frame.objects[0].outline);
        editor.set_mode(Mode::Object);
        assert_eq!(editor.frame_scene().shading, Shading::Solid);
    }

    #[test]
    fn sculpt_ghosts_modifiers_without_overlay() {
        let mut editor = Editor::new(None);
        editor.viewport_rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(1200.0, 594.0));
        editor.add_modifier(Modifier::subdivide(1));
        editor.enter_sculpt();
        let frame = editor.frame_scene();
        let cube = &frame.objects[0];
        assert!(cube.mesh.is_some(), "base cage draws dynamic");
        assert!(cube.overlay.is_none(), "no selection overlay in sculpt");
        assert!(!cube.outline, "clay shading: no dense edge net in sculpt");
        editor.shading = Shading::Wireframe;
        let frame = editor.frame_scene();
        assert!(frame.objects[0].outline, "wire view keeps the outline");
        editor.shading = Shading::Solid;
        let ghost = cube.ghost.as_ref().expect("modifier ghost behind cage");
        assert!(!ghost.edges.is_empty(), "ghost has evaluated edges");
        // Edit <-> Sculpt keeps the converted cage.
        editor.set_mode(Mode::Edit);
        assert_eq!(editor.mode, Mode::Edit);
        editor.set_mode(Mode::Sculpt);
        assert_eq!(editor.mode, Mode::Sculpt);
        assert!(editor
            .scene
            .get(editor.selected_mesh().unwrap())
            .unwrap()
            .is_edited());
    }

    #[test]
    fn box_select_picks_projected_elements() {
        let mut editor = edit_editor();
        // Whole-viewport box: every face centroid is inside.
        editor.box_begin(pos2(0.0, 0.0));
        editor.box_end(pos2(1200.0, 594.0));
        assert_eq!(editor.edit_selection.faces.len(), 6);
        editor.set_select_mode(SelectMode::Vertex);
        editor.box_begin(pos2(0.0, 0.0));
        editor.box_end(pos2(1200.0, 594.0));
        assert_eq!(editor.edit_selection.vertices.len(), 8);
        // A tiny box in a corner selects nothing and replaces.
        editor.box_begin(pos2(0.0, 0.0));
        editor.box_end(pos2(4.0, 4.0));
        assert!(editor.edit_selection.vertices.is_empty());
    }

    #[test]
    fn tap_toggles_face_selection() {
        let mut editor = edit_editor();
        // Tap the projected centroid of the top face.
        let id = editor.selected_mesh().unwrap();
        let model = editor.scene.world_matrix(id);
        let (_, mesh) = editor.edit_mesh().unwrap();
        let centroid = model.transform_point3(mesh.face_centroid(0));
        let screen = editor.project_to_screen(centroid).expect("on screen");
        editor.edit_tap(screen);
        assert_eq!(editor.edit_selection.faces.len(), 1);
        let picked = *editor.edit_selection.faces.iter().next().unwrap();
        editor.edit_tap(screen);
        assert!(
            editor.edit_selection.faces.is_empty(),
            "tap again deselects"
        );
        // The picked face is the one facing the camera at that
        // point, and re-tapping re-selects the same face.
        editor.edit_tap(screen);
        assert_eq!(editor.edit_selection.faces, BTreeSet::from([picked]));
    }

    #[test]
    fn extrude_redo_amends_one_history_entry() {
        let mut editor = edit_editor();
        editor.edit_selection.faces.insert(0);
        editor.run_op(OpKind::Extrude);
        let id = editor.selected_mesh().unwrap();
        let mesh = editor.scene.get(id).unwrap().edited_mesh.clone().unwrap();
        assert_eq!(mesh.faces.len(), 10);
        let top = mesh.vertices.iter().map(|v| v.z).fold(f32::MIN, f32::max);
        assert!((top - 1.5).abs() < 1e-6, "default extrude 0.5, top {top}");
        // Amend the distance: re-applied from the pre-op mesh,
        // still one undo step back to the plain cube.
        editor.op_redo.as_mut().unwrap().value = 1.25;
        editor.apply_op_redo();
        let mesh = editor.scene.get(id).unwrap().edited_mesh.clone().unwrap();
        let top = mesh.vertices.iter().map(|v| v.z).fold(f32::MIN, f32::max);
        assert!((top - 2.25).abs() < 1e-6, "amended extrude, top {top}");
        assert_eq!(mesh.faces.len(), 10);
        editor.undo();
        let mesh = editor.scene.get(id).unwrap().edited_mesh.clone().unwrap();
        assert_eq!(mesh.faces.len(), 6);
        assert!(!editor.history.can_undo(), "one entry for the whole op");
        editor.redo();
        let mesh = editor.scene.get(id).unwrap().edited_mesh.clone().unwrap();
        let top = mesh.vertices.iter().map(|v| v.z).fold(f32::MIN, f32::max);
        assert!((top - 2.25).abs() < 1e-6, "redo keeps amended value");
    }

    #[test]
    fn rotate_drag_is_tangential_and_bounded() {
        // Grab at ring right (center + x), drag up 62pt (half
        // the 124pt ring radius): ~28.6 degrees, snapped to 30.
        // The old atan2 mapping gave wild angles near center.
        let center = pos2(400.0, 300.0);
        let start = pos2(524.0, 300.0);
        let deg = rotate_drag_degrees(start, pos2(524.0, 238.0), center, 124.0, 1.0);
        assert!((deg - 30.0).abs() < 0.01, "got {deg}");
        // Finger drifting across the center cannot spin: travel
        // is linear, so 248pt of tangential travel is ~114deg
        // max, never a 180 flip from a few points of movement.
        let near = rotate_drag_degrees(pos2(410.0, 300.0), pos2(390.0, 290.0), center, 124.0, 1.0);
        assert!(near.abs() < 10.0, "near-center drag spun: {near}");
        // Sign flips direction; snap only within 3 degrees.
        assert_eq!(snap_degrees(44.0), 45.0);
        assert_eq!(snap_degrees(40.0), 40.0);
        assert_eq!(snap_degrees(-88.0), -90.0);
    }

    #[test]
    fn wrap_status_two_lines() {
        assert_eq!(wrap_status("Saved", 20), vec!["Saved"]);
        let lines = wrap_status("Faces intersect — undo if unintended now", 16);
        assert_eq!(lines.len(), 2);
        assert!(lines.iter().all(|l| l.chars().count() < 18));
    }

    #[test]
    fn bevel_redo_rejection_keeps_last_good() {
        let mut editor = edit_editor();
        editor.set_select_mode(SelectMode::Edge);
        editor.select_all_elements();
        editor.run_op(OpKind::Bevel);
        let id = editor.selected_mesh().unwrap();
        let good = editor.scene.get(id).unwrap().edited_mesh.clone().unwrap();
        assert_eq!(good.faces.len(), 26);
        // Width far too large: rejected, mesh and panel value
        // stay at the last good state.
        editor.op_redo.as_mut().unwrap().value = 5.0;
        editor.apply_op_redo();
        let mesh = editor.scene.get(id).unwrap().edited_mesh.clone().unwrap();
        assert_eq!(mesh, good);
        assert!((editor.op_redo.as_ref().unwrap().value - 0.1).abs() < 1e-6);
        assert!(editor.status.contains("Bevel failed"));
    }

    #[test]
    fn operator_without_selection_is_a_hint_not_history() {
        let mut editor = edit_editor();
        editor.run_op(OpKind::Extrude);
        assert!(editor.status.contains("Select faces first"));
        assert!(!editor.history.can_undo());
        editor.run_op(OpKind::LoopCut);
        assert!(editor.status.contains("exactly one selected edge"));
        assert!(!editor.history.can_undo());
    }

    #[test]
    fn modifiers_add_apply_undo() {
        let mut editor = Editor::new(None);
        let id = editor.selected_mesh().unwrap();
        editor.add_modifier(Modifier::array(3, Vec3::new(2.2, 0.0, 0.0)));
        // Evaluated cache: 3 cubes, key stable across frames
        // with no scene change, fresh after a change.
        let frame = editor.frame_scene();
        let key = frame.objects[0].mesh.as_ref().expect("dynamic").key;
        assert_eq!(editor.eval_cache[&id].vertex_count, 24);
        let frame = editor.frame_scene();
        assert_eq!(frame.objects[0].mesh.as_ref().unwrap().key, key);
        editor.toggle_modifier(0);
        // Disabled stack on a pristine object: back to the
        // shared primitive buffers.
        let frame = editor.frame_scene();
        assert!(frame.objects[0].mesh.is_none());
        editor.toggle_modifier(0);
        let frame = editor.frame_scene();
        assert_ne!(
            frame.objects[0].mesh.as_ref().unwrap().key,
            key,
            "scene change rebuilds with a fresh key"
        );
        assert_eq!(editor.eval_cache[&id].vertex_count, 24);
        editor.apply_modifiers();
        let object = editor.scene.get(id).unwrap();
        assert!(object.modifiers.is_empty());
        assert_eq!(object.edited_mesh.as_ref().unwrap().vertices.len(), 24);
        editor.undo();
        let object = editor.scene.get(id).unwrap();
        assert_eq!(object.modifiers.len(), 1, "undo brings the stack back");
    }

    #[test]
    fn frame_scene_pristine_stays_shared() {
        let mut editor = Editor::new(None);
        let frame = editor.frame_scene();
        assert_eq!(frame.objects.len(), 1);
        assert!(frame.objects[0].mesh.is_none(), "pristine primitive path");
        assert!(frame.objects[0].overlay.is_none());
        // In edit mode the same object draws its cage + overlay.
        editor.enter_edit();
        editor.edit_selection.faces.insert(0);
        editor.touch_selection();
        let frame = editor.frame_scene();
        assert!(frame.objects[0].mesh.is_some());
        let overlay = frame.objects[0].overlay.as_ref().expect("overlay");
        assert_eq!(overlay.faces.indices.len(), 6);
        assert_eq!(overlay.edges.len(), 4);
        assert_eq!(overlay.vertices.len(), 4);
    }

    #[test]
    fn cloud_labels_format() {
        assert_eq!(format_size(812), "812 B");
        assert_eq!(format_size(46 * 1024), "46 KiB");
        assert_eq!(format_size(1024 * 1024), "1.0 MiB");
        // 2026-12-26T00:00:00Z
        assert_eq!(format_updated_at("1798243200"), "2026-12-26 00:00 UTC");
        assert_eq!(format_updated_at("1798246861"), "2026-12-26 01:01 UTC");
        assert_eq!(format_updated_at("just now"), "just now");
        assert_eq!(format_updated_at(""), "");
    }

    #[test]
    fn scale_drag_is_gentle_and_multiplicative() {
        // No drag, no change. One axis-length drag: ~1.73x, not
        // the old linear 2x; back one axis length: ~0.58x, never
        // the zero/0.01 sliver from the phone video.
        assert!((scale_drag_factor(0.0, 110.0, 1.0) - 1.0).abs() < 1e-6);
        assert!((scale_drag_factor(110.0, 110.0, 1.0) - 1.492).abs() < 0.01);
        assert!((scale_drag_factor(-110.0, 110.0, 1.0) - 0.670).abs() < 0.01);
        // Symmetric: out then back by the same amount inverts.
        let out = scale_drag_factor(55.0, 110.0, 1.0);
        let back = scale_drag_factor(-55.0, 110.0, 1.0);
        assert!((out * back - 1.0).abs() < 1e-6);
    }

    #[test]
    fn scale_drag_clamps_actual_scale() {
        // Huge drags clamp the resulting scale to 0.05..=20
        // whatever the start scale was.
        assert!((2.0 * scale_drag_factor(100_000.0, 110.0, 2.0) - 20.0).abs() < 1e-4);
        assert!((2.0 * scale_drag_factor(-100_000.0, 110.0, 2.0) - 0.05).abs() < 1e-4);
        assert!((0.1 * scale_drag_factor(-100_000.0, 110.0, 0.1) - 0.05).abs() < 1e-4);
    }
    #[test]
    fn materials_slots_and_lights_are_undoable() {
        let mut editor = Editor::new(None);
        // Starter: one material, cube slot 0, one sun light.
        assert_eq!(editor.scene.materials().len(), 1);
        let frame = editor.frame_scene();
        assert_eq!(frame.materials.len(), 1);
        assert_eq!(frame.lights.len(), 1);
        assert_eq!(frame.lights[0].kind, LightKind::Sun);
        assert!(frame.show_grid);

        // New material + slot, then undo both steps.
        editor.new_material();
        assert_eq!(editor.scene.materials().len(), 2);
        editor.add_slot();
        let cube = editor.selected_mesh().expect("cube selected");
        assert_eq!(editor.scene.get(cube).unwrap().material_slots.len(), 2);
        editor.undo();
        assert_eq!(editor.scene.get(cube).unwrap().material_slots.len(), 1);
        editor.undo();
        assert_eq!(editor.scene.materials().len(), 1);
        editor.redo();
        editor.redo();
        assert_eq!(editor.scene.materials().len(), 2);

        // Deleting a used material is refused with a status.
        editor.active_material = Some(editor.scene.materials()[0].id);
        editor.delete_active_material();
        assert_eq!(editor.scene.materials().len(), 2);
        assert!(editor.status.contains("used by"), "{}", editor.status);

        // Add a spot light, duplicate it, delete both, undo.
        editor.add_light(LightKind::Spot);
        assert_eq!(editor.scene.lights().count(), 2);
        assert!(editor.selected_light().is_some());
        editor.duplicate_selected();
        assert_eq!(editor.scene.lights().count(), 3);
        editor.delete_selected();
        assert_eq!(editor.scene.lights().count(), 2);
        editor.undo();
        assert_eq!(editor.scene.lights().count(), 3);

        // Render scene strips grid/selection and forces solid.
        editor.shading = Shading::Wireframe;
        let render = editor.render_frame_scene(Quality::Performance);
        assert!(!render.show_grid);
        assert_eq!(render.shading, Shading::Solid);
        assert_eq!(render.shadow_map_size, 512);
        assert!(render
            .objects
            .iter()
            .all(|o| !o.selected && o.overlay.is_none()));
        assert_eq!(render.lights.len(), 3);
    }

    #[test]
    fn assign_slot_to_selected_faces() {
        let mut editor = Editor::new(None);
        editor.new_material();
        editor.add_slot();
        assert_eq!(editor.active_slot, 1);
        editor.set_mode(Mode::Edit);
        assert_eq!(editor.mode, Mode::Edit);
        editor.edit_selection.faces.insert(0);
        editor.assign_slot_to_selection();
        let cube = editor.selected_mesh().expect("cube");
        let mesh = editor
            .scene
            .get(cube)
            .and_then(|o| o.edited_mesh.clone())
            .expect("edited");
        assert_eq!(mesh.face_material(0), 1);
        editor.undo();
        let mesh = editor
            .scene
            .get(cube)
            .and_then(|o| o.edited_mesh.clone())
            .expect("still edited after undo");
        assert_eq!(mesh.face_material(0), 0);
    }

    #[test]
    fn timeline_keys_playback_and_undo() {
        let mut editor = Editor::new(None);
        editor.viewport_rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(1200.0, 594.0));
        let cube = editor.selected_mesh().expect("cube");
        editor.show_timeline = true;
        editor.current_frame = 1.0;
        editor.insert_key();
        assert_eq!(editor.scene.animation.key_count(), 3, "whole pose keyed");
        // Pose at frame 25 and key it.
        editor.current_frame = 25.0;
        editor.scene.get_mut(cube).unwrap().transform.location.z = 5.0;
        editor.posed_unkeyed = Some(cube);
        editor.insert_key();
        assert_eq!(editor.scene.animation.key_count(), 6);
        // Scrub to the middle: frame scene model is evaluated.
        editor.current_frame = 13.0;
        let frame = editor.frame_scene();
        let model_z = frame.objects[0].model.transform_point3(Vec3::ZERO).z;
        assert!(model_z > 1.0 && model_z < 5.0, "scrub pose z {model_z}");
        // Edit mode ignores the evaluated pose (base transform).
        editor.set_mode(Mode::Edit);
        assert_eq!(editor.preview_frame(), None);
        editor.set_mode(Mode::Object);
        // Playback advances and loops the 1..60 range.
        editor.current_frame = 59.0;
        editor.playing = true;
        editor.tick_animation(0.25); // 6 frames at 24 fps
        assert!(
            editor.current_frame < 10.0,
            "looped to {}",
            editor.current_frame
        );
        editor.playing = false;
        // Delete key + undo/redo through history.
        editor.current_frame = 25.0;
        editor.delete_key();
        assert_eq!(editor.scene.animation.key_count(), 3);
        editor.undo();
        assert_eq!(editor.scene.animation.key_count(), 6, "undo restores key");
        editor.redo();
        assert_eq!(editor.scene.animation.key_count(), 3);
        // FPS choice is scene data (saved in the project).
        editor.set_animation_fps(30);
        assert_eq!(editor.scene.animation.fps, 30);
        editor.undo();
        assert_eq!(editor.scene.animation.fps, 24);
    }

    #[test]
    fn render_scene_has_no_selection_outline() {
        let mut editor = Editor::new(None);
        assert!(editor.scene.selected.is_some(), "starter cube selected");
        let scene = editor.render_frame_scene(Quality::High);
        assert!(scene.objects.iter().all(|o| !o.outline));
    }

    #[test]
    fn camera_add_look_through_and_render_choice() {
        let mut editor = Editor::new(None);
        // Starter camera is the render camera by default.
        let (_, name) = editor.render_view_camera();
        assert_eq!(name.as_deref(), Some("Camera"));
        editor.add_camera();
        let second = editor.selected_camera().expect("camera selected");
        assert_eq!(editor.scene.cameras().count(), 2);
        // Selected camera wins render; look-through resolves
        // through its lens, orbit exit clears it.
        let (_, name) = editor.render_view_camera();
        assert_eq!(name.as_deref(), Some("Camera 2"));
        editor.toggle_look_through(second);
        let view = editor.view_camera();
        let eye = editor.scene.world_location(second);
        assert!((view.eye - eye).length() < 1e-5);
        editor.exit_look_through();
        assert!(editor.look_through.is_none());
        // Duplicate + delete are ordinary undoable actions.
        editor.duplicate_selected();
        assert_eq!(editor.scene.cameras().count(), 3);
        editor.delete_selected();
        assert_eq!(editor.scene.cameras().count(), 2);
        editor.undo();
        assert_eq!(editor.scene.cameras().count(), 3);
    }
    #[test]
    fn curve_text_add_edit_convert_and_undo() {
        let mut editor = Editor::new(None);
        editor.add_curve_action(CurvePreset::Circle);
        let curve = editor.selected_curve().expect("curve selected");
        assert_eq!(editor.geometry_count(), 2);
        // Frame scene carries it as dynamic geometry.
        let frame = editor.frame_scene();
        assert!(frame
            .objects
            .iter()
            .any(|object| object.kind.is_none() && object.mesh.is_some()));
        editor.set_mode(Mode::Edit);
        assert!(editor.curve_edit_active());
        assert_eq!(editor.curve_point, Some(0));
        editor.curve_add_point();
        let points = editor
            .scene
            .get(curve)
            .and_then(|o| o.curve.as_ref())
            .map(|c| c.points.len())
            .unwrap();
        assert_eq!(points, 5);
        editor.curve_delete_point();
        editor.curve_cycle_handle();
        editor.curve_toggle_cyclic();
        assert!(
            !editor
                .scene
                .get(curve)
                .and_then(|o| o.curve.as_ref())
                .unwrap()
                .cyclic
        );
        editor.convert_selected_to_mesh();
        assert!(editor.scene.get(curve).unwrap().is_mesh());
        assert_eq!(editor.mode, Mode::Object);
        editor.undo();
        assert!(editor.scene.get(curve).unwrap().is_curve());

        editor.add_text_action();
        let text = editor.selected_text().expect("text selected");
        editor.open_text_dialog(text);
        editor.text_edit_body = "Hi".to_string();
        editor.apply_text_dialog();
        assert_eq!(
            editor
                .scene
                .get(text)
                .and_then(|o| o.text.as_ref())
                .unwrap()
                .body,
            "Hi"
        );
        // Edit mode on text explains instead of entering.
        editor.set_mode(Mode::Edit);
        assert_eq!(editor.mode, Mode::Object);
        editor.convert_selected_to_mesh();
        assert!(editor.scene.get(text).unwrap().is_mesh());
    }

    #[test]
    fn node_editor_session_is_one_undo_entry() {
        let mut editor = Editor::new(None);
        let material = editor.active_material_id().unwrap();
        editor.open_node_editor(material);
        assert!(editor
            .scene
            .material(material)
            .unwrap()
            .node_graph
            .is_some());
        // Edit inside the session, then close: one entry.
        if let Some(graph) = editor.node_graph_mut() {
            let _ = graph.add_node(
                forge_core::NodeKind::Noise {
                    scale: 2.0,
                    detail: 2.0,
                },
                [0.0, 0.0],
            );
        }
        editor.node_graph_changed();
        editor.close_node_editor();
        assert!(editor.history.can_undo());
        editor.undo();
        assert!(
            editor
                .scene
                .material(material)
                .unwrap()
                .node_graph
                .is_none(),
            "one undo removes the whole session"
        );
        editor.redo();
        assert!(editor
            .scene
            .material(material)
            .unwrap()
            .node_graph
            .is_some());
    }

    #[test]
    fn dragging_a_dope_sheet_key_moves_only_that_row() {
        use forge_core::animation::KeyGroup;
        let ctx = egui::Context::default();
        let mut editor = Editor::new(None);
        let cube = editor.selected_mesh().expect("cube");
        editor.show_timeline = true;
        editor.current_frame = 20.0;
        editor.insert_key();
        let run = |editor: &mut Editor, events: Vec<egui::Event>| {
            ctx.begin_pass(egui::RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(1540.0, 720.0))),
                events,
                ..Default::default()
            });
            // Phone logical size: compact ribbon, no studio chrome.
            show(&ctx, editor, 60.0, vec2(800.0, 360.0));
            ctx.end_pass().textures_delta.clear();
        };
        let press = |pos: Pos2, pressed: bool| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        // Track geometry at 1540x720, with the sidebar closed:
        // frames 1..60 span x 104..1528 and the Location row is
        // centred near y 619.
        let x = |frame: i32| 104.0 + (frame - 1) as f32 * (1424.0 / 59.0);
        let (from, to) = (pos2(x(20), 619.0), pos2(x(30), 619.0));
        run(&mut editor, vec![]);
        run(&mut editor, vec![egui::Event::PointerMoved(from)]);
        run(&mut editor, vec![press(from, true)]);
        run(&mut editor, vec![egui::Event::PointerMoved(to)]);
        run(&mut editor, vec![press(to, false)]);
        let location = KeyGroup::Channel(Channel::Location);
        let animation = &editor.scene.animation;
        assert_eq!(animation.group_frames(cube, location), vec![30]);
        assert_eq!(animation.group_frames(cube, KeyGroup::All), vec![20, 30]);
        editor.undo();
        assert_eq!(
            editor.scene.animation.group_frames(cube, location),
            vec![20]
        );
    }
    #[test]
    fn phase7_paint_import_geometry_and_asset_actions_are_undoable() {
        let mut editor = Editor::new(None);
        editor.viewport_rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(1200.0, 594.0));
        let cube = editor.selected_mesh().expect("cube");
        editor.enter_paint();
        assert_eq!(editor.mode, Mode::Paint);
        assert!(editor.paint_press(pos2(600.0, 297.0)));
        editor.paint_release();
        assert!(editor
            .scene
            .get(cube)
            .and_then(|object| object.vertex_colors.as_ref())
            .is_some_and(|colors| colors.colors.iter().any(|color| color[0] > color[1])));
        assert!(editor.history.can_undo());
        editor.undo();
        assert!(editor
            .scene
            .get(cube)
            .is_some_and(|object| object.vertex_colors.is_none()));

        editor.set_mode(Mode::Object);
        let before = editor.scene.objects().len();
        let glb = forge_core::export::export_glb(&Scene::starter());
        editor.import_bytes_undoable(&glb, "Starter", false, None);
        assert!(editor.scene.objects().len() > before, "{}", editor.status);
        editor.undo();
        assert_eq!(editor.scene.objects().len(), before);

        editor.scene.selected = Some(cube);
        editor.open_geometry_editor();
        editor.apply_geometry_preset("array");
        editor.close_geometry_editor();
        assert!(editor
            .scene
            .get(cube)
            .and_then(|object| object.evaluated_mesh())
            .and_then(Result::ok)
            .is_some_and(|mesh| mesh.vertices.len() == 40));
        editor.undo();
        assert!(editor
            .scene
            .get(cube)
            .is_some_and(|object| object.geometry_nodes.is_none()));
    }

    #[test]
    fn phase7_asset_library_persists_and_inserts() {
        let dir =
            std::env::temp_dir().join(format!("ainforge-phase7-assets-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut editor = Editor::new(Some(dir.clone()));
        editor.phase7.asset_name = "Hero Cube".to_string();
        editor.phase7.asset_tags = "hero, prop".to_string();
        editor.save_selected_asset(forge_core::assets::AssetKind::Prop);
        assert_eq!(
            editor.phase7.asset_library.len(),
            1,
            "{}",
            editor.phase7.asset_status
        );
        let id = editor.phase7.asset_library.entries[0].id;

        let mut reopened = Editor::new(Some(dir.clone()));
        assert_eq!(reopened.phase7.asset_library.len(), 1);
        assert_eq!(reopened.phase7.asset_library.search("hero", None).len(), 1);
        let before = reopened.scene.objects().len();
        reopened.insert_asset(id);
        assert_eq!(
            reopened.scene.objects().len(),
            before + 1,
            "{}",
            reopened.status
        );
        reopened.undo();
        assert_eq!(reopened.scene.objects().len(), before);
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[cfg(test)]
mod import_tests {
    use super::*;

    /// A grid with more faces than the old 100k project cap,
    /// standing half below the floor.
    fn dense_obj() -> Vec<u8> {
        let side = 240;
        let mut obj = String::new();
        for y in 0..=side {
            for x in 0..=side {
                obj += &format!(
                    "v {} {} 0\n",
                    x as f32 / 120.0 - 1.0,
                    y as f32 / 120.0 - 1.0
                );
            }
        }
        for y in 0..side {
            for x in 0..side {
                let a = y * (side + 1) + x + 1;
                let b = a + side + 1;
                obj += &format!("f {a} {} {}\nf {a} {} {b}\n", a + 1, b + 1, b + 1);
            }
        }
        obj.into_bytes()
    }

    #[test]
    fn failed_autosave_keeps_old_file_and_cloud_link() {
        let dir =
            std::env::temp_dir().join(format!("ainforge-autosave-keep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("autosave.aforge"), "old scene").unwrap();
        std::fs::write(dir.join(CLOUD_LINK_FILE), "old link").unwrap();

        let mut scene = Scene::starter();
        scene.get_mut(ObjectId(0)).unwrap().transform.location = Vec3::splat(f32::NAN);
        let result = write_autosave_files(
            &dir,
            "Bad",
            &scene,
            &OrbitCamera::starter(),
            Some(serde_json::json!({"id": "new"})),
        );
        assert!(matches!(result, Err(AutosaveError::Scene(_))));
        assert_eq!(
            std::fs::read_to_string(dir.join("autosave.aforge")).unwrap(),
            "old scene",
            "old autosave untouched"
        );
        assert_eq!(
            std::fs::read_to_string(dir.join(CLOUD_LINK_FILE)).unwrap(),
            "old link",
            "cloud link survives a validation failure"
        );
        assert!(
            !dir.join("autosave.aforge.tmp").exists(),
            "temp file cleaned up"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn dense_import_stands_on_floor_autosaves_and_keeps_buffers_on_move() {
        let dir = std::env::temp_dir().join(format!("ainforge-dense-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut editor = Editor::new(Some(dir.clone()));
        editor.import_bytes_undoable(&dense_obj(), "Dense", true, None);
        let id = editor.scene.selected.expect("selected import");
        let (center, half) = editor.scene.get(id).unwrap().local_bounds().unwrap();
        let world = editor.scene.world_matrix(id);
        let low = world.transform_point3(center - half).z;
        let high = world.transform_point3(center + half).z;
        assert!(low.min(high) > -1e-3, "rests on the floor: {low} {high}");

        let key = |frame: FrameScene| {
            frame
                .objects
                .iter()
                .filter_map(|object| object.mesh.as_ref())
                .map(|mesh| mesh.key)
                .collect::<Vec<_>>()
        };
        let before_move = key(editor.frame_scene());
        let before = editor.scene.clone();
        editor.scene.get_mut(id).unwrap().transform.location.x += 1.0;
        editor.record("Move", before);
        editor.revision += 1;
        assert_eq!(
            key(editor.frame_scene()),
            before_move,
            "a move rebuilds nothing"
        );

        // The background path the frame loop takes.
        editor.dirty_since = Instant::now().checked_sub(AUTOSAVE_DEBOUNCE);
        editor.tick_autosave();
        assert!(editor.autosave_job.is_some(), "{}", editor.status);
        editor.flush_autosave();
        assert!(editor.dirty_since.is_none(), "{}", editor.status);
        let restored = Editor::new(Some(dir.clone()));
        assert_eq!(restored.scene.objects().len(), editor.scene.objects().len());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod save_limit_tests {
    use super::*;

    fn saves(editor: &Editor) -> bool {
        forge_core::project::save_json("p", &editor.scene, &editor.camera).is_ok()
    }

    #[test]
    fn duplicate_and_add_stop_at_the_save_caps() {
        for kind in ["camera", "light", "text", "curve"] {
            let mut editor = Editor::new(None);
            let add = |editor: &mut Editor| match kind {
                "camera" => editor.add_camera(),
                "light" => editor.add_light(LightKind::Point),
                "text" => editor.add_text_action(),
                _ => editor.add_curve_action(forge_core::CurvePreset::Circle),
            };
            add(&mut editor);
            for _ in 0..80 {
                editor.duplicate_selected();
            }
            assert!(saves(&editor), "{kind} duplicate");
            for _ in 0..80 {
                add(&mut editor);
            }
            assert!(saves(&editor), "{kind} add");
            assert!(editor.status.contains("64"), "{}", editor.status);
        }
    }

    #[test]
    fn append_past_a_cap_changes_nothing() {
        let mut editor = Editor::new(None);
        while editor.append_scene_undoable(Scene::starter(), "Starter") {
            assert!(editor.scene.objects().len() < 1000, "never refused");
        }
        let (objects, materials) = (editor.scene.objects().len(), editor.scene.materials().len());
        assert!(!editor.append_scene_undoable(Scene::starter(), "Starter"));
        assert_eq!(editor.scene.objects().len(), objects);
        assert_eq!(editor.scene.materials().len(), materials);
        assert!(saves(&editor), "{}", editor.status);
    }
}
