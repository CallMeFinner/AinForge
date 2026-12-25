//! Thumb Forge editor shell: one fixed landscape layout where only
//! the tools change with the mode. Phase 1A fills the slots with
//! object tools (add, gizmo transform, outliner, properties,
//! projects, export); later phases swap tool sets, never the layout.
//!
//! Theme: black and light gray. Forge orange marks the active tool
//! and selection only. Flat fills, no blur, cheap on phone GPUs.
//! Every interactive target is at least 48 design points and every button does
//! something real; unavailable actions render dimmed instead of
//! pretending to work.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use egui::{pos2, vec2, Align2, Color32, FontId, Frame, Pos2, Rect, Sense, Stroke, StrokeKind};
use forge_core::history::History;
use forge_core::{ObjectId, ObjectKind, OrbitCamera, PrimitiveKind, Scene};
use forge_render::Shading;
use glam::{EulerRot, Vec3};

pub const BG: Color32 = Color32::from_rgb(0x16, 0x18, 0x1D);
pub const PANEL: Color32 = Color32::from_rgb(0x22, 0x26, 0x2E);
pub const LINE: Color32 = Color32::from_rgb(0x34, 0x39, 0x45);
pub const TEXT: Color32 = Color32::from_rgb(0xE5, 0xE7, 0xEB);
pub const MUTED: Color32 = Color32::from_rgb(0x9C, 0xA3, 0xAF);
pub const ORANGE: Color32 = Color32::from_rgb(0xFF, 0x8A, 0x3D);
const AXIS_COLORS: [Color32; 3] = [
    Color32::from_rgb(0xE0, 0x52, 0x52),
    Color32::from_rgb(0x60, 0xC4, 0x60),
    Color32::from_rgb(0x56, 0x8C, 0xF0),
];
const AXIS_NAMES: [&str; 3] = ["X", "Y", "Z"];
/// Gizmo axes are drawn this long on screen regardless of zoom, so
/// they stay thumb-sized at any camera distance.
const GIZMO_LEN_PT: f32 = 110.0;
/// A press this close (points) to a gizmo axis grabs it.
const GIZMO_PICK_PT: f32 = 28.0;
/// An axis pointing near the camera projects shorter than this; it
/// cannot be dragged sensibly, so it is not pickable until the
/// user orbits a little.
const GIZMO_MIN_SCREEN_PT: f32 = 18.0;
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
    Tree,
    Props,
    Files,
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
    /// clamped to an actual scale range (0.05..=20).
    start_scale: f32,
}

/// Blender-style redo panel shown after a gizmo drag. Adjusting the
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
    SaveOverwrite { name: String, file_name: String },
}

pub struct Editor {
    pub scene: Scene,
    pub camera: OrbitCamera,
    pub tool: Tool,
    pub shading: Shading,
    pub panel: Option<RightPanel>,
    /// Center viewport in egui points; the app converts to pixels
    /// for the wgpu viewport and scissor.
    pub viewport_rect: Rect,
    history: History,
    project_name: String,
    status: String,
    data_dir: Option<PathBuf>,
    show_menu: bool,
    show_about: bool,
    show_add: bool,
    save_as_name: String,
    project_files: Vec<PathBuf>,
    gizmo_drag: Option<GizmoDrag>,
    redo_panel: Option<RedoPanel>,
    /// Snapshot taken when a Properties transform edit starts;
    /// recorded as one history entry when the edit ends.
    pending_edit: Option<Scene>,
    pending_edit_changed: bool,
    /// Object the pending transform edit belongs to, so a
    /// selection change commits it instead of merging edits to
    /// two objects into one history entry.
    pending_edit_for: Option<ObjectId>,
    name_edit: String,
    name_edit_for: Option<ObjectId>,
    parent_picker_open: bool,
    dirty_since: Option<Instant>,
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
}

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
            shading: Shading::Solid,
            panel: None,
            viewport_rect: Rect::NOTHING,
            history: History::new(),
            project_name: "Untitled".to_string(),
            status: "Drag to orbit · two fingers pan and pinch · tap to select".to_string(),
            data_dir,
            show_menu: false,
            show_about: false,
            show_add: false,
            save_as_name: "Untitled".to_string(),
            project_files: Vec::new(),
            gizmo_drag: None,
            redo_panel: None,
            pending_edit: None,
            pending_edit_changed: false,
            pending_edit_for: None,
            name_edit: String::new(),
            name_edit_for: None,
            parent_picker_open: false,
            dirty_since: None,
            unsaved: false,
            saved_file: None,
            confirm: None,
            exported_names: Vec::new(),
            floating_rects: Vec::new(),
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
                        if editor.mesh_count() > forge_render::MAX_RENDERABLE_OBJECTS {
                            editor.status = format!(
                                "Restored autosave — {} objects over the {} render limit, extras will not draw",
                                editor.mesh_count(),
                                forge_render::MAX_RENDERABLE_OBJECTS
                            );
                        }
                    }
                    Err(_) => {
                        editor.status = "Autosave was damaged, started fresh".to_string();
                    }
                }
            }
        }
        if let Some(dir) = editor.exports_dir() {
            let _ = std::fs::create_dir_all(&dir);
        }
        editor.save_as_name = editor.project_name.clone();
        editor
    }

    // -- history ---------------------------------------------------

    /// Records one undo step. Every scene mutation goes through
    /// here (or `mutate`) so undo, autosave, and the redo panel
    /// stay consistent.
    fn record(&mut self, label: &str, before: Scene) {
        let after = self.scene.clone();
        self.history.record(label, before, after);
        self.redo_panel = None;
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
                self.record("Edit transform", before);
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

    /// Switches the right panel, committing Properties edits
    /// when leaving Props so closing the panel never loses a
    /// rename or transform edit in progress.
    fn set_panel(&mut self, panel: Option<RightPanel>) {
        if self.panel == Some(RightPanel::Props) && panel != Some(RightPanel::Props) {
            self.commit_pending_edits();
        }
        self.panel = panel;
    }

    fn mesh_count(&self) -> usize {
        self.scene.objects().iter().filter(|o| o.is_mesh()).count()
    }

    fn mutate(&mut self, label: &str, change: impl FnOnce(&mut Scene)) {
        let before = self.scene.clone();
        change(&mut self.scene);
        self.record(label, before);
    }

    fn undo(&mut self) {
        // An in-progress Props edit becomes an entry first, so
        // this undo steps back over exactly that edit.
        self.commit_pending_edits();
        if let Some(label) = self.history.undo(&mut self.scene) {
            self.status = format!("Undo {label}");
            self.redo_panel = None;
            self.unsaved = true;
            self.mark_dirty();
        }
    }

    fn redo(&mut self) {
        self.commit_pending_edits();
        if let Some(label) = self.history.redo(&mut self.scene) {
            self.status = format!("Redo {label}");
            self.redo_panel = None;
            self.unsaved = true;
            self.mark_dirty();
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
        if self.gizmo_drag.is_some() {
            return;
        }
        if let Some(since) = self.dirty_since {
            if since.elapsed() >= AUTOSAVE_DEBOUNCE {
                self.write_autosave(true);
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
        self.commit_pending_edits();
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
        let text =
            match forge_core::project::save_json(&self.project_name, &self.scene, &self.camera) {
                Ok(text) => text,
                Err(error) => {
                    self.status = format!("Autosave failed: {error}");
                    self.dirty_since = Instant::now().checked_sub(AUTOSAVE_DEBOUNCE);
                    return;
                }
            };
        let result = std::fs::create_dir_all(&dir)
            .and_then(|()| write_atomic(&dir.join("autosave.aforge"), text.as_bytes()));
        match result {
            Ok(()) => {
                // Cleared only on success; a failed write keeps
                // the work marked dirty for a retry.
                self.dirty_since = None;
                if announce {
                    self.status = "Autosaved".to_string();
                }
            }
            Err(error) => {
                self.status = format!("Autosave failed: {error}");
                // Backdate so the next frame retries instead of
                // waiting out another debounce interval.
                self.dirty_since = Instant::now().checked_sub(AUTOSAVE_DEBOUNCE);
            }
        }
    }

    /// Save entry point (menu Save, Files Save Project). Saving
    /// over an existing file that is not the project currently
    /// open asks first; overwriting your own open project is
    /// the normal Save and goes straight through.
    fn request_save(&mut self, name: String) {
        self.commit_pending_edits();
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
        self.commit_pending_edits();
        let stem = file_stem(&self.project_name);
        let (ext, mime, bytes) = match kind {
            ExportKind::Obj => (
                "obj",
                "text/plain",
                forge_core::export::export_obj(&self.scene).into_bytes(),
            ),
            ExportKind::Glb => (
                "glb",
                "model/gltf-binary",
                forge_core::export::export_glb(&self.scene),
            ),
            ExportKind::Rbxmx => (
                "rbxmx",
                "application/octet-stream",
                forge_core::export::export_rbxmx(&self.scene, &self.project_name).into_bytes(),
            ),
        };
        let file_name = self.unique_export_name(&stem, ext);
        // The downloads layer owns the destination (Android
        // Downloads, desktop ./exports) and reports where the
        // file landed; that location is what the user sees.
        match crate::downloads::save_export(&file_name, &bytes, mime) {
            Ok(location) => {
                self.exported_names.push(file_name);
                self.status = format!("Exported to {location}");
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
        self.scene = Scene::starter();
        self.camera = OrbitCamera::starter();
        self.project_name = "Untitled".to_string();
        self.save_as_name = self.project_name.clone();
        self.history.clear();
        self.redo_panel = None;
        self.pending_edit = None;
        self.pending_edit_changed = false;
        self.pending_edit_for = None;
        self.name_edit_for = None;
        self.saved_file = None;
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
                self.project_name = name;
                self.save_as_name = self.project_name.clone();
                self.scene = scene;
                self.camera = camera;
                self.history.clear();
                self.redo_panel = None;
                self.pending_edit = None;
                self.pending_edit_changed = false;
                self.pending_edit_for = None;
                self.name_edit_for = None;
                self.saved_file = path.file_name().map(|n| n.to_string_lossy().into_owned());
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
            Err(error) => self.status = format!("Open failed: {error}"),
        }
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

    // -- object actions ---------------------------------------------

    fn selected_mesh(&self) -> Option<ObjectId> {
        let id = self.scene.selected?;
        self.scene.get(id).filter(|o| o.is_mesh()).map(|o| o.id)
    }

    /// Status suffix when the scene is near the renderable
    /// object cap, so the limit is visible before it bites.
    fn cap_warning(&self) -> Option<String> {
        let count = self.mesh_count();
        let cap = forge_render::MAX_RENDERABLE_OBJECTS;
        if count >= cap {
            Some(format!("Object limit reached ({count}/{cap})"))
        } else if cap - count <= CAP_WARN_REMAINING {
            Some(format!("{count}/{cap} objects — near the limit"))
        } else {
            None
        }
    }

    fn add_primitive(&mut self, kind: PrimitiveKind) {
        self.commit_pending_edits();
        if self.mesh_count() >= forge_render::MAX_RENDERABLE_OBJECTS {
            self.status = format!(
                "Object limit reached ({}/{}) — delete something first",
                self.mesh_count(),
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

    fn duplicate_selected(&mut self) {
        self.commit_pending_edits();
        let Some(id) = self.selected_mesh() else {
            return;
        };
        let subtree = self.scene.subtree_ids(id).len();
        if self.mesh_count() + subtree > forge_render::MAX_RENDERABLE_OBJECTS {
            self.status = format!(
                "Object limit reached ({}/{}) — duplicate would not fit",
                self.mesh_count(),
                forge_render::MAX_RENDERABLE_OBJECTS
            );
            return;
        }
        let name = self
            .scene
            .get(id)
            .map(|o| o.name.clone())
            .unwrap_or_default();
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
        self.commit_pending_edits();
        let Some(id) = self.selected_mesh() else {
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
            o.is_mesh() && o.id != ignore && (scene.world_location(o.id) - spot).length() < 0.4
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
fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let tmp = path.with_file_name(format!(
        "{}.tmp",
        path.file_name().unwrap_or_default().to_string_lossy()
    ));
    let result = (|| {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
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
// space each frame. Move uses world axes (Blender's global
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

struct GizmoGeom {
    id: ObjectId,
    center: Pos2,
    ends: [Pos2; 3],
    axis_world: [Vec3; 3],
    axis_len_world: f32,
    rings: [Vec<Pos2>; 3],
}

impl Editor {
    fn project_to_screen(&self, point: Vec3) -> Option<Pos2> {
        let rect = self.viewport_rect;
        if rect.width() < 1.0 || rect.height() < 1.0 {
            return None;
        }
        let (ndc_x, ndc_y, _) = self.camera.project(point, rect.width() / rect.height())?;
        Some(pos2(
            rect.left() + (ndc_x + 1.0) * 0.5 * rect.width(),
            rect.top() + (1.0 - ndc_y) * 0.5 * rect.height(),
        ))
    }

    /// World-space direction of each gizmo axis for the active
    /// tool (see the module comment above for the formulas).
    fn gizmo_axis_world(&self, id: ObjectId) -> [Vec3; 3] {
        let unit = [Vec3::X, Vec3::Y, Vec3::Z];
        match self.tool {
            Tool::Scale => {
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
                            chain.push(object.transform.rotation_quat());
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
        if !self.tool.is_transform() {
            return None;
        }
        let id = self.selected_mesh()?;
        if !self.scene.effectively_visible(id) {
            return None;
        }
        let origin = self.scene.world_location(id);
        let center = self.project_to_screen(origin)?;
        // Points per world unit at this depth, measured along the
        // camera-right direction (perpendicular to the view, so it
        // never foreshortens). Axis length follows from it, which
        // keeps the gizmo a constant screen size at any zoom.
        let (right, _, _) = self.camera.basis();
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
        if self.tool == Tool::Rotate {
            for axis in 0..3 {
                let a = axis_world[axis];
                let helper = if a.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
                let u = a.cross(helper).normalize();
                let v = a.cross(u);
                for step in 0..=48 {
                    let angle = step as f32 / 48.0 * std::f32::consts::TAU;
                    let point = origin + (u * angle.cos() + v * angle.sin()) * axis_len_world;
                    if let Some(screen) = self.project_to_screen(point) {
                        rings[axis].push(screen);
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
        })
    }

    pub fn gizmo_active(&self) -> bool {
        self.gizmo_drag.is_some()
    }

    /// A viewport press (egui points) tries to grab a gizmo axis.
    /// Returns true when the press belongs to the gizmo.
    pub fn gizmo_press(&mut self, pos: Pos2) -> bool {
        let Some(geom) = self.gizmo_geom() else {
            return false;
        };
        let mut best: Option<(usize, f32)> = None;
        for axis in 0..3 {
            let distance = if self.tool == Tool::Rotate {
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
        let (_, _, forward) = self.camera.basis();
        self.gizmo_drag = Some(GizmoDrag {
            id: geom.id,
            tool: self.tool,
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
            value: if self.tool == Tool::Scale { 1.0 } else { 0.0 },
            start_scale: self
                .scene
                .get(geom.id)
                .map(|o| o.transform.scale[axis])
                .unwrap_or(1.0),
        });
        // A new drag replaces any stale redo panel.
        self.redo_panel = None;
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
            Tool::Rotate => {
                let start = drag.start_pos - drag.center;
                let now = pos - drag.center;
                // Math orientation (y up) so counter-clockwise on
                // screen is a positive angle.
                let a0 = (-start.y).atan2(start.x);
                let a1 = (-now.y).atan2(now.x);
                let mut diff = (a1 - a0).to_degrees();
                while diff > 180.0 {
                    diff -= 360.0;
                }
                while diff < -180.0 {
                    diff += 360.0;
                }
                diff * drag.rotate_sign
            }
            _ => drag.value,
        };
        let (id, tool, axis, value) = (drag.id, drag.tool, drag.axis, drag.value);
        let base = drag.start_scene.clone();
        self.scene = base.clone();
        apply_gizmo_value(&mut self.scene, &base, id, tool, axis, value);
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
        self.record(&format!("{verb} {name}"), drag.start_scene.clone());
        // record() clears the redo panel; set this drag's after it.
        self.redo_panel = Some(RedoPanel {
            id: drag.id,
            tool: drag.tool,
            axis: drag.axis,
            value: drag.value,
            base_scene: drag.start_scene,
        });
    }

    /// A second finger or a cancelled touch abandons the drag and
    /// restores the pre-drag scene; no history entry.
    pub fn gizmo_cancel(&mut self) {
        if let Some(drag) = self.gizmo_drag.take() {
            self.scene = drag.start_scene;
        }
    }

    fn apply_redo_value(&mut self) {
        let Some(panel) = &self.redo_panel else {
            return;
        };
        let (id, tool, axis, value) = (panel.id, panel.tool, panel.axis, panel.value);
        let base = panel.base_scene.clone();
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
            apply_gizmo_value(&mut self.scene, &base, id, tool, axis, value);
            self.pending_edit = None;
            self.pending_edit_changed = false;
            self.pending_edit_for = None;
        } else {
            self.pending_edit = None;
            self.pending_edit_for = None;
            self.scene = base.clone();
            apply_gizmo_value(&mut self.scene, &base, id, tool, axis, value);
        }
        let after = self.scene.clone();
        self.history.amend_last_after(after);
        self.unsaved = true;
        self.mark_dirty();
    }
}

/// Applies one gizmo value to `scene`, reading start values from
/// `base` (the pre-drag snapshot). Shared by live dragging and the
/// redo panel so both compute the identical transform.
fn apply_gizmo_value(
    scene: &mut Scene,
    base: &Scene,
    id: ObjectId,
    tool: Tool,
    axis: usize,
    value: f32,
) {
    match tool {
        Tool::Move => {
            let start = base.world_location(id);
            let axis_world = [Vec3::X, Vec3::Y, Vec3::Z][axis];
            scene.set_world_location(id, start + axis_world * value);
        }
        Tool::Rotate => {
            // Rotate about the object's local axis: post-multiply
            // the local quaternion by the axis rotation, then
            // store back as Euler degrees. Recomputed from the
            // snapshot every time, so no drift accumulates; the
            // Euler triple may change shape (equivalent
            // orientation) when the axis is not an Euler axis.
            if let (Some(start), Some(object)) = (base.get(id), scene.get_mut(id)) {
                let unit = [Vec3::X, Vec3::Y, Vec3::Z][axis];
                let rotated = start.transform.rotation_quat()
                    * glam::Quat::from_axis_angle(unit, value.to_radians());
                let (x, y, z) = rotated.to_euler(EulerRot::XYZ);
                object.transform.rotation_deg = Vec3::new(x, y, z) * (180.0 / std::f32::consts::PI);
            }
        }
        Tool::Scale => {
            if let (Some(start), Some(object)) = (base.get(id), scene.get_mut(id)) {
                object.transform.scale[axis] =
                    (start.transform.scale[axis] * value).clamp(0.05, 20.0);
            }
        }
        _ => {}
    }
}

/// Scale drag mapping: multiplicative and gentle. Dragging one
/// full gizmo-axis length scales by e^0.55 ≈ 1.73x (the old
/// linear mapping doubled, and dragging back one axis length
/// hit zero — the 0.01 sliver in kaizen's phone video). The
/// factor is clamped so the resulting scale stays in
/// 0.05..=20 whatever the start scale was.
fn scale_drag_factor(delta_along_axis_pt: f32, axis_screen_len_pt: f32, start_scale: f32) -> f32 {
    let ratio = delta_along_axis_pt / axis_screen_len_pt.max(1.0);
    let factor = (0.55 * ratio).exp();
    let start = start_scale.abs().max(0.05);
    factor.clamp(0.05 / start, 20.0 / start)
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
    style.visuals.widgets.inactive.bg_fill = PANEL;
    style.visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    style.visuals.widgets.hovered.bg_fill = Color32::from_rgb(0x2B, 0x30, 0x3B);
    style.visuals.widgets.active.bg_fill = Color32::from_rgb(0x33, 0x39, 0x46);
    style.visuals.selection.bg_fill = ORANGE;
    style.visuals.selection.stroke = Stroke::new(1.0, Color32::BLACK);
    style.spacing.item_spacing = vec2(8.0, 8.0);
    // Thumb Forge rule: every interactive target at least 48 design points,
    // including built-in widgets (checkbox, DragValue, slider).
    style.spacing.interact_size = vec2(48.0, 48.0);
    ctx.set_style_of(egui::Theme::Dark, style);
}

pub fn show(ctx: &egui::Context, editor: &mut Editor, fps: f32) {
    apply_theme(ctx);
    editor.floating_rects.clear();
    ctx.root_ui(|ui| {
        top_bar(ui, editor, fps);
        bottom_strip(ui, editor);
        tool_rail(ui, editor);
        right_rail(ui, editor);
        if let Some(panel) = editor.panel {
            match panel {
                RightPanel::Tree => tree_panel(ui, editor),
                RightPanel::Props => props_panel(ui, editor),
                RightPanel::Files => files_panel(ui, editor),
            }
        }
        viewport(ui, editor);
    });
    // Floating panels after the layout, back to front.
    redo_panel(ctx, editor);
    if editor.show_add {
        add_panel(ctx, editor);
    }
    if editor.show_menu {
        menu_panel(ctx, editor);
    }
    if editor.show_about {
        about_window(ctx, editor);
    }
    if editor.confirm.is_some() {
        confirm_dialog(ctx, editor);
    }
}

fn top_bar(ui: &mut egui::Ui, editor: &mut Editor, fps: f32) {
    egui::Panel::top("ainforge_top")
        .exact_size(62.0)
        .resizable(false)
        .frame(Frame::new().fill(BG))
        .show(ui, |ui| {
            let rect = ui.max_rect();
            ui.painter()
                .hline(rect.x_range(), rect.bottom(), Stroke::new(1.0, LINE));
            ui.horizontal_centered(|ui| {
                ui.add_space(10.0);
                if icon_button(ui, Icon::Menu, false).clicked() {
                    editor.show_menu = !editor.show_menu;
                }
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(truncate(&editor.project_name, 24))
                        .size(17.0)
                        .strong()
                        .color(TEXT),
                );
                ui.add_space(10.0);
                // Mode label. Only Object mode exists in Phase 1A,
                // so this is text, not a dead dropdown.
                let (mode_rect, _) = ui.allocate_exact_size(vec2(132.0, 38.0), Sense::hover());
                ui.painter()
                    .rect_filled(mode_rect, egui::CornerRadius::same(9), PANEL);
                ui.painter().rect_stroke(
                    mode_rect,
                    egui::CornerRadius::same(9),
                    Stroke::new(1.0, LINE),
                    StrokeKind::Inside,
                );
                ui.painter().circle_filled(
                    pos2(mode_rect.left() + 16.0, mode_rect.center().y),
                    4.5,
                    ORANGE,
                );
                ui.painter().text(
                    pos2(mode_rect.left() + 30.0, mode_rect.center().y),
                    Align2::LEFT_CENTER,
                    "Object Mode",
                    FontId::proportional(14.5),
                    TEXT,
                );
                ui.add_space(12.0);
                // Undo/redo dim honestly when there is nothing to
                // undo or redo; the tap then does nothing.
                let can_undo = editor.history.can_undo();
                if icon_button(ui, Icon::Undo, !can_undo).clicked() && can_undo {
                    editor.undo();
                }
                ui.add_space(2.0);
                let can_redo = editor.history.can_redo();
                if icon_button(ui, Icon::Redo, !can_redo).clicked() && can_redo {
                    editor.redo();
                }

                // Right side: shading toggle and FPS.
                let right = rect.right() - 14.0;
                let fps_text = format!("{fps:.0} FPS");
                ui.painter().text(
                    pos2(right, rect.center().y),
                    Align2::RIGHT_CENTER,
                    fps_text,
                    FontId::proportional(15.5),
                    TEXT,
                );
                let toggle_w = 166.0;
                let toggle_rect = Rect::from_min_size(
                    pos2(right - 74.0 - toggle_w, rect.center().y - 27.0),
                    vec2(toggle_w, 54.0),
                );
                shading_toggle(ui, toggle_rect, editor);
            });
        });
}

fn shading_toggle(ui: &mut egui::Ui, rect: Rect, editor: &mut Editor) {
    ui.painter()
        .rect_filled(rect, egui::CornerRadius::same(9), PANEL);
    ui.painter().rect_stroke(
        rect,
        egui::CornerRadius::same(9),
        Stroke::new(1.0, LINE),
        StrokeKind::Inside,
    );
    for (i, (label, shading)) in [("Solid", Shading::Solid), ("Wire", Shading::Wireframe)]
        .into_iter()
        .enumerate()
    {
        let half = Rect::from_min_size(
            pos2(rect.left() + 3.0 + i as f32 * 81.0, rect.top() + 3.0),
            vec2(79.0, 48.0),
        );
        let response = ui.interact(half, ui.scope_id().with(label), Sense::click());
        let active = editor.shading == shading;
        if active {
            ui.painter()
                .rect_filled(half, egui::CornerRadius::same(7), ORANGE);
        }
        ui.painter().text(
            half.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(14.0),
            if active {
                Color32::from_rgb(0x1C, 0x12, 0x06)
            } else {
                MUTED
            },
        );
        if response.clicked() {
            editor.shading = shading;
        }
    }
}

fn bottom_strip(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::Panel::bottom("ainforge_bottom")
        .exact_size(64.0)
        .resizable(false)
        .frame(Frame::new().fill(BG))
        .show(ui, |ui| {
            let rect = ui.max_rect();
            ui.painter()
                .hline(rect.x_range(), rect.top(), Stroke::new(1.0, LINE));
            let mesh_selected = editor.selected_mesh().is_some();
            ui.horizontal_centered(|ui| {
                ui.add_space(12.0);
                if button(ui, "+ Add", 96.0, true, editor.show_add).clicked() {
                    editor.show_add = !editor.show_add;
                }
                ui.add_space(2.0);
                if button(ui, "Duplicate", 132.0, mesh_selected, false).clicked() && mesh_selected {
                    editor.duplicate_selected();
                }
                ui.add_space(2.0);
                if button(ui, "Delete", 108.0, mesh_selected, false).clicked() && mesh_selected {
                    editor.delete_selected();
                }
                ui.add_space(2.0);
                if button(ui, "Reset View", 132.0, true, false).clicked() {
                    editor.camera.reset();
                }
                ui.add_space(12.0);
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
            let available = (rect.width() - 760.0).max(80.0);
            let max_chars = (available / 7.0) as usize;
            ui.painter().text(
                pos2(rect.right() - 14.0, rect.center().y),
                Align2::RIGHT_CENTER,
                truncate(&editor.status, max_chars.max(10)),
                FontId::proportional(14.0),
                TEXT,
            );
        });
}

fn tool_rail(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::Panel::left("ainforge_tools")
        .exact_size(92.0)
        .resizable(false)
        .frame(Frame::new().fill(BG))
        .show(ui, |ui| {
            let rect = ui.max_rect();
            ui.painter()
                .vline(rect.right(), rect.y_range(), Stroke::new(1.0, LINE));
            // Six 76x72 tiles with 8pt gaps: 472pt, inside the
            // 594pt center height of the design space.
            ui.add_space(12.0);
            for (tool, label, icon) in [
                (Tool::Select, "Select", Icon::Cursor),
                (Tool::Move, "Move", Icon::Move),
                (Tool::Rotate, "Rotate", Icon::Rotate),
                (Tool::Scale, "Scale", Icon::Scale),
                (Tool::Orbit, "Orbit", Icon::Orbit),
                (Tool::Pan, "Pan", Icon::Pan),
            ] {
                ui.horizontal(|ui| {
                    ui.add_space(8.0);
                    if tool_tile(ui, label, icon, editor.tool == tool).clicked() {
                        if editor.tool != tool {
                            // The redo panel belongs to the old
                            // tool's drag; never leave it stale.
                            editor.redo_panel = None;
                        }
                        editor.tool = tool;
                    }
                });
                ui.add_space(8.0);
            }
        });
}

fn right_rail(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::Panel::right("ainforge_right_rail")
        .exact_size(68.0)
        .resizable(false)
        .frame(Frame::new().fill(BG))
        .show(ui, |ui| {
            let rect = ui.max_rect();
            ui.painter()
                .vline(rect.left(), rect.y_range(), Stroke::new(1.0, LINE));
            ui.add_space(12.0);
            for (panel, label, icon) in [
                (RightPanel::Tree, "Tree", Icon::Tree),
                (RightPanel::Props, "Props", Icon::Props),
                (RightPanel::Files, "Files", Icon::Files),
            ] {
                let active = editor.panel == Some(panel);
                ui.horizontal(|ui| {
                    ui.add_space(8.0);
                    if rail_tile(ui, label, icon, active).clicked() {
                        // Tap again to collapse; viewport gets the space.
                        editor.set_panel(if active { None } else { Some(panel) });
                        if editor.panel == Some(RightPanel::Files) {
                            editor.refresh_files();
                            editor.save_as_name = editor.project_name.clone();
                        }
                    }
                });
                ui.add_space(8.0);
            }
        });
}

fn tree_panel(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::Panel::right("ainforge_tree")
        .exact_size(252.0)
        .resizable(false)
        .frame(Frame::new().fill(BG).inner_margin(14.0))
        .show(ui, |ui| {
            panel_title(ui, "Outliner");
            match editor.cap_warning() {
                Some(warning) => {
                    ui.label(egui::RichText::new(warning).size(13.0).color(ORANGE));
                    ui.add_space(6.0);
                }
                None => {
                    ui.label(
                        egui::RichText::new(format!("{} objects", editor.mesh_count()))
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
                        // The camera has no eye: hiding it would
                        // change nothing yet, and dead controls are
                        // worse than absent ones. Mesh and sun eyes
                        // are real.
                        let has_eye = !matches!(kind, ObjectKind::Camera);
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
                                egui::CornerRadius::same(9),
                                Color32::from_rgb(0x26, 0x2A, 0x33),
                            );
                            ui.painter().rect_stroke(
                                rect,
                                egui::CornerRadius::same(9),
                                Stroke::new(1.0, ORANGE),
                                StrokeKind::Inside,
                            );
                        }
                        let clip =
                            Rect::from_min_max(rect.min, pos2(rect.right() - 6.0, rect.bottom()));
                        ui.painter().with_clip_rect(clip).text(
                            pos2(rect.left() + 12.0, rect.center().y),
                            Align2::LEFT_CENTER,
                            &name,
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
    egui::Panel::right("ainforge_props")
        .exact_size(252.0)
        .resizable(false)
        .frame(Frame::new().fill(BG).inner_margin(14.0))
        .show(ui, |ui| {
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
                        ui.add_space(6.0);
                        name_editor(ui, editor, id);
                        ui.add_space(10.0);
                        transform_editor(ui, editor, id);
                        ui.add_space(10.0);
                        visible_checkbox(ui, editor, id);
                        ui.add_space(10.0);
                        parent_picker(ui, editor, id);
                    }
                    ObjectKind::SunLight => {
                        ui.label(
                            egui::RichText::new(object.name.clone())
                                .size(18.0)
                                .strong()
                                .color(ORANGE),
                        );
                        ui.add_space(10.0);
                        visible_checkbox(ui, editor, id);
                        ui.add_space(8.0);
                        ui.label(
                            egui::RichText::new(
                                "Sun direction and strength become editable in Phase 3 (lights).",
                            )
                            .color(MUTED),
                        );
                    }
                    ObjectKind::Camera => {
                        ui.label(
                            egui::RichText::new(object.name.clone())
                                .size(18.0)
                                .strong()
                                .color(ORANGE),
                        );
                        ui.add_space(8.0);
                        ui.label(
                            egui::RichText::new(
                                "Camera position and lens become editable in Phase 3 (lights and render).",
                            )
                            .color(MUTED),
                        );
                    }
                }
            });
        });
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
fn transform_editor(ui: &mut egui::Ui, editor: &mut Editor, id: ObjectId) {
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
    {
        let Some(object) = editor.scene.get_mut(id) else {
            return;
        };
        // Wide ranges (location ±1000, rotation ±3600, scale
        // 0.05..100), each grown to include the current value
        // so merely opening Props cannot clamp anything.
        type RangeFn = fn(f32) -> std::ops::RangeInclusive<f32>;
        let sections: [(&str, &mut Vec3, f32, RangeFn); 3] = [
            ("Location", &mut object.transform.location, 0.05, |v| {
                wide_range(v, 1000.0)
            }),
            (
                "Rotation (deg)",
                &mut object.transform.rotation_deg,
                0.5,
                |v| wide_range(v, 3600.0),
            ),
            ("Scale", &mut object.transform.scale, 0.02, scale_range),
        ];
        for (title, values, speed, range_of) in sections {
            ui.label(egui::RichText::new(title).color(MUTED).size(13.0));
            for axis in 0..3 {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(AXIS_NAMES[axis])
                            .strong()
                            .color(AXIS_COLORS[axis]),
                    );
                    let range = range_of(values[axis]);
                    let response = ui.add_sized(
                        [168.0, 48.0],
                        egui::DragValue::new(&mut values[axis])
                            .speed(speed)
                            .fixed_decimals(2)
                            .range(range),
                    );
                    edit_started |= response.drag_started();
                    edit_changed |= response.changed();
                    edit_ended |= response.drag_stopped() || response.lost_focus();
                });
            }
            ui.add_space(6.0);
        }
    }
    if (edit_started || edit_changed) && editor.pending_edit.is_none() {
        editor.pending_edit = frame_before;
        editor.pending_edit_for = Some(id);
    }
    if edit_changed {
        editor.pending_edit_changed = true;
    }
    if edit_ended {
        if let Some(before) = editor.pending_edit.take() {
            if editor.pending_edit_changed {
                editor.record("Edit transform", before);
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
        if candidate.is_mesh() && !excluded.contains(&candidate.id) {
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
    egui::Panel::right("ainforge_files")
        .exact_size(252.0)
        .resizable(false)
        .frame(Frame::new().fill(BG).inner_margin(14.0))
        .show(ui, |ui| {
            panel_title(ui, "Projects");
            ui.label(egui::RichText::new("Save as").color(MUTED).size(13.0));
            ui.add_sized(
                [ui.available_width(), 48.0],
                egui::TextEdit::singleline(&mut editor.save_as_name).hint_text("Project name"),
            );
            if button(ui, "Save Project", ui.available_width(), true, false).clicked() {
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
            egui::ScrollArea::vertical().show(ui, |ui| {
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
            });
        });
}

fn viewport(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::CentralPanel::default()
        .frame(Frame::new())
        .show(ui, |ui| {
            editor.viewport_rect = ui.max_rect();
            draw_gizmo(ui, editor);
            draw_viewcube(ui, editor);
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
        } else if editor.tool == Tool::Rotate && active_axis.is_some() {
            AXIS_COLORS[axis].gamma_multiply(0.35)
        } else if editor.tool == Tool::Rotate {
            AXIS_COLORS[axis].gamma_multiply(0.65)
        } else {
            AXIS_COLORS[axis]
        };
        let width = if active { 5.0 } else { 3.0 };
        match editor.tool {
            Tool::Rotate => {
                if geom.rings[axis].len() > 1 {
                    painter.add(egui::Shape::line(
                        geom.rings[axis].clone(),
                        Stroke::new(width, color),
                    ));
                    // Label at the ring's highest screen point.
                    if let Some(top) = geom.rings[axis].iter().min_by(|a, b| a.y.total_cmp(&b.y)) {
                        painter.text(
                            *top + vec2(0.0, -14.0),
                            Align2::CENTER_CENTER,
                            AXIS_NAMES[axis],
                            FontId::proportional(15.0),
                            color,
                        );
                    }
                }
            }
            Tool::Move | Tool::Scale => {
                let end = geom.ends[axis];
                painter.line_segment([geom.center, end], Stroke::new(width, color));
                if editor.tool == Tool::Move {
                    // Arrowhead: triangle pointing along the axis.
                    let dir = (end - geom.center).normalized();
                    let side = vec2(-dir.y, dir.x);
                    let tip = end + dir * 18.0;
                    let base = end - dir * 2.0;
                    painter.add(egui::Shape::convex_polygon(
                        vec![tip, base + side * 9.0, base - side * 9.0],
                        color,
                        Stroke::NONE,
                    ));
                } else {
                    let handle = Rect::from_center_size(end, vec2(19.0, 19.0));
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
                    end + vec2(0.0, -20.0),
                    Align2::CENTER_CENTER,
                    AXIS_NAMES[axis],
                    FontId::proportional(15.0),
                    color,
                );
            }
            _ => {}
        }
    }
    painter.circle_filled(geom.center, 5.0, Color32::WHITE);
    painter.circle_stroke(geom.center, 5.0, Stroke::new(1.5, BG));
}

/// Small orientation cube in the viewport corner. Axis directions
/// come from the real camera basis, so it turns as you orbit.
fn draw_viewcube(ui: &egui::Ui, editor: &Editor) {
    let rect = editor.viewport_rect;
    let center = pos2(rect.right() - 64.0, rect.top() + 64.0);
    let (right, up, _) = editor.camera.basis();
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
        "Persp",
        FontId::proportional(14.0),
        TEXT,
    );
}

// -- floating panels ---------------------------------------------------

fn floating_frame() -> Frame {
    Frame::new()
        .fill(PANEL)
        .stroke(Stroke::new(1.0, LINE))
        .corner_radius(egui::CornerRadius::same(12))
        .inner_margin(14.0)
}

fn menu_panel(ctx: &egui::Context, editor: &mut Editor) {
    let response = egui::Area::new(egui::Id::unique("ainforge_menu"))
        .fixed_pos(pos2(10.0, 70.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            floating_frame().show(ui, |ui| {
                ui.set_width(248.0);
                if menu_button(ui, "New Project").clicked() {
                    editor.request_new_project();
                    editor.show_menu = false;
                }
                if menu_button(ui, "Save").clicked() {
                    let name = editor.project_name.clone();
                    editor.request_save(name);
                    editor.show_menu = false;
                }
                if menu_button(ui, "Projects...").clicked() {
                    editor.set_panel(Some(RightPanel::Files));
                    editor.refresh_files();
                    editor.save_as_name = editor.project_name.clone();
                    editor.show_menu = false;
                }
                ui.add_space(6.0);
                ui.separator();
                ui.add_space(6.0);
                if menu_button(ui, "Export OBJ").clicked() {
                    editor.export(ExportKind::Obj);
                    editor.show_menu = false;
                }
                if menu_button(ui, "Export GLB").clicked() {
                    editor.export(ExportKind::Glb);
                    editor.show_menu = false;
                }
                if menu_button(ui, "Export Roblox (.rbxmx)").clicked() {
                    editor.export(ExportKind::Rbxmx);
                    editor.show_menu = false;
                }
                ui.label(
                    egui::RichText::new("Cone exports as cylinder, torus as block in Roblox")
                        .size(13.0)
                        .color(MUTED),
                );
                ui.add_space(6.0);
                ui.separator();
                ui.add_space(6.0);
                if menu_button(ui, "About").clicked() {
                    editor.show_about = true;
                    editor.show_menu = false;
                }
                if menu_button(ui, "Close").clicked() {
                    editor.show_menu = false;
                }
            });
        });
    editor.floating_rects.push(response.response.rect);
}

fn menu_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    // Compact rows: 48 tall for thumbs, label left-aligned at
    // readable size, no giant empty button bodies.
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 48.0), Sense::click());
    if response.hovered() || response.is_pointer_button_down_on() {
        ui.painter().rect_filled(
            rect,
            egui::CornerRadius::same(9),
            Color32::from_rgb(0x2B, 0x30, 0x3B),
        );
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

fn add_panel(ctx: &egui::Context, editor: &mut Editor) {
    let response = egui::Area::new(egui::Id::unique("ainforge_add"))
        .anchor(Align2::LEFT_BOTTOM, vec2(104.0, -76.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            floating_frame().show(ui, |ui| {
                panel_title(ui, "Add Object");
                let at_cap = editor.mesh_count() >= forge_render::MAX_RENDERABLE_OBJECTS;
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
        .get(panel.id)
        .map(|o| o.transform.scale[axis])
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
                    let spacer = (ui.available_width() - 96.0).max(0.0);
                    ui.add_space(spacer);
                    if button(ui, "Close", 96.0, true, false).clicked() {
                        close = true;
                    }
                });
                ui.horizontal(|ui| {
                    let value_response = ui.add_sized(
                        [110.0, 48.0],
                        egui::DragValue::new(&mut shown)
                            .speed(speed)
                            .fixed_decimals(decimals)
                            .range(range.clone()),
                    );
                    let slider_response = ui.add_sized(
                        [214.0, 48.0],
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
        editor.confirm = None;
    } else if confirmed {
        match editor.confirm.take() {
            Some(ConfirmAction::NewProject) => editor.new_project(),
            Some(ConfirmAction::OpenProject(path)) => editor.open_project(&path),
            Some(ConfirmAction::SaveOverwrite { name, .. }) => editor.save_project(name),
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
                    "Phase 1A: object tools. Add primitives, move / rotate / scale with the \
                     gizmo, parent objects, undo, save projects, export OBJ / GLB / Roblox. \
                     Edit mode, materials, and animation land in later phases.",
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

fn panel_title(ui: &mut egui::Ui, title: &str) {
    ui.label(
        egui::RichText::new(title.to_uppercase())
            .size(12.5)
            .strong()
            .color(MUTED),
    );
    ui.add_space(10.0);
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
    let fill = if enabled && (response.hovered() || response.is_pointer_button_down_on()) {
        Color32::from_rgb(0x2B, 0x30, 0x3B)
    } else {
        PANEL
    };
    ui.painter()
        .rect_filled(rect, egui::CornerRadius::same(9), fill);
    ui.painter().rect_stroke(
        rect,
        egui::CornerRadius::same(9),
        Stroke::new(
            if active { 1.2 } else { 1.0 },
            if active { ORANGE } else { LINE },
        ),
        StrokeKind::Inside,
    );
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(14.0),
        if enabled { TEXT } else { LINE },
    );
    response
}

/// Left-rail tool tile: icon over label, well above the 48 design points
/// minimum so thumbs hit it without looking.
fn tool_tile(ui: &mut egui::Ui, label: &str, icon: Icon, active: bool) -> egui::Response {
    tile(ui, vec2(76.0, 72.0), label, icon, active)
}

fn rail_tile(ui: &mut egui::Ui, label: &str, icon: Icon, active: bool) -> egui::Response {
    tile(ui, vec2(52.0, 64.0), label, icon, active)
}

fn tile(
    ui: &mut egui::Ui,
    size: egui::Vec2,
    label: &str,
    icon: Icon,
    active: bool,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    if active {
        ui.painter().rect_filled(
            rect,
            egui::CornerRadius::same(12),
            Color32::from_rgb(0x26, 0x2A, 0x33),
        );
        ui.painter().rect_stroke(
            rect,
            egui::CornerRadius::same(12),
            Stroke::new(1.2, ORANGE),
            StrokeKind::Inside,
        );
    }
    let icon_center = pos2(rect.center().x, rect.top() + 26.0);
    draw_icon(
        ui.painter(),
        icon,
        icon_center,
        if active { ORANGE } else { MUTED },
    );
    ui.painter().text(
        pos2(rect.center().x, rect.bottom() - 14.0),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(12.5),
        if active { TEXT } else { MUTED },
    );
    response
}

fn icon_button(ui: &mut egui::Ui, icon: Icon, dimmed: bool) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(48.0, 48.0), Sense::click());
    ui.painter().rect_filled(
        rect,
        egui::CornerRadius::same(10),
        if response.hovered() {
            Color32::from_rgb(0x2B, 0x30, 0x3B)
        } else {
            PANEL
        },
    );
    ui.painter().rect_stroke(
        rect,
        egui::CornerRadius::same(10),
        Stroke::new(1.0, LINE),
        StrokeKind::Inside,
    );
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
    Menu,
    Cursor,
    Move,
    Rotate,
    Scale,
    Orbit,
    Pan,
    Tree,
    Props,
    Files,
    Eye,
    EyeOff,
    Undo,
    Redo,
}

/// Icons are drawn, not font glyphs: the default egui font has no
/// icon set, and drawn shapes stay crisp at any density.
fn draw_icon(painter: &egui::Painter, icon: Icon, center: Pos2, color: Color32) {
    let stroke = Stroke::new(2.0, color);
    match icon {
        Icon::Menu => {
            for dy in [-7.0, 0.0, 7.0] {
                painter.line_segment([center + vec2(-9.0, dy), center + vec2(9.0, dy)], stroke);
            }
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
        Icon::Tree => {
            for (i, width) in [18.0, 12.0, 15.0].into_iter().enumerate() {
                let y = center.y - 8.0 + i as f32 * 8.0;
                painter.line_segment(
                    [pos2(center.x - 9.0, y), pos2(center.x - 9.0 + width, y)],
                    stroke,
                );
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
    use super::scale_drag_factor;

    #[test]
    fn scale_drag_is_gentle_and_multiplicative() {
        // No drag, no change. One axis-length drag: ~1.73x, not
        // the old linear 2x; back one axis length: ~0.58x, never
        // the zero/0.01 sliver from the phone video.
        assert!((scale_drag_factor(0.0, 110.0, 1.0) - 1.0).abs() < 1e-6);
        assert!((scale_drag_factor(110.0, 110.0, 1.0) - 1.733).abs() < 0.01);
        assert!((scale_drag_factor(-110.0, 110.0, 1.0) - 0.577).abs() < 0.01);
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
}
