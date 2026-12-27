//! Phase 7 editor UI: import/append, asset library, geometry
//! nodes, UV tools, paint mode, constraints, and bone IK.
//!
//! The layout stays in the existing Thumb Forge slots: dock
//! tabs for Assets/UV, a full-screen geometry canvas using the
//! material-node interaction pattern, a Paint mode in the top
//! pill, and constraint/IK controls inside Props/Rig. Every
//! control is at least 48 design points tall.

use super::*;
use forge_core::{
    import_glb, import_obj_with_mtl, smart_unwrap, unwrap_with_seams, vertex_paint_dab,
    weight_paint_dab, AssetId, AssetKind, AssetLibrary, AssetMaterial, AssetPayload, AxisMask,
    BoneIk, Constraint, GeometryNodeGraph, GeometryNodeId, GeometryNodeKind, GeometrySocketType,
    Material, ObjectConstraint, PaintBrush, PaintFalloff, SmartUnwrapSettings, TextureCanvas,
    TrackAxis, VertexColors, WeightPaintBrush, WeightPaintMode, MAX_CONSTRAINTS,
    MAX_GEOMETRY_CONNECTIONS, MAX_GEOMETRY_NODES,
};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImportMode {
    Import,
    Append,
}

impl ImportMode {
    fn label(self) -> &'static str {
        match self {
            Self::Import => "Import",
            Self::Append => "Append",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GalleryDownloadIntent {
    OpenOrImport,
    Append,
    SaveOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PaintKind {
    Vertex,
    Texture,
    Weight,
}

impl PaintKind {
    fn label(self) -> &'static str {
        match self {
            Self::Vertex => "Vertex",
            Self::Texture => "Texture",
            Self::Weight => "Weight",
        }
    }
}

pub(crate) struct GeometryEditorState {
    pub(crate) object: ObjectId,
    pub(crate) snapshot: Scene,
    pub(crate) pan: egui::Vec2,
    pub(crate) zoom: f32,
    pub(crate) pending: Option<(GeometryNodeId, String)>,
    pub(crate) drag_node: Option<(GeometryNodeId, egui::Vec2)>,
    pub(crate) drag_pan: Option<Pos2>,
    pub(crate) show_add: bool,
    pub(crate) show_presets: bool,
    pub(crate) error: Option<String>,
}

pub(crate) struct PaintDrag {
    id: ObjectId,
    kind: PaintKind,
    start_scene: Scene,
    last_dab: Vec3,
    last_pos: Option<Pos2>,
    started: bool,
    changed: bool,
    material: Option<MaterialId>,
    canvas: Option<TextureCanvas>,
    bone: Option<BoneId>,
}

pub(crate) struct Phase7State {
    pub(crate) import_open: bool,
    pub(crate) import_mode: ImportMode,
    pub(crate) import_files: Vec<PathBuf>,
    pub(crate) import_path: String,
    pub(crate) asset_library: AssetLibrary,
    pub(crate) asset_status: String,
    pub(crate) asset_search: String,
    pub(crate) asset_kind_filter: Option<AssetKind>,
    pub(crate) asset_name: String,
    pub(crate) asset_tags: String,
    pub(crate) asset_description: String,
    pub(crate) asset_selected: Option<AssetId>,
    pub(crate) geometry_editor: Option<GeometryEditorState>,
    pub(crate) uv_angle: f32,
    pub(crate) uv_overlay: bool,
    pub(crate) uv_status: String,
    pub(crate) paint_kind: PaintKind,
    pub(crate) paint_radius: f32,
    pub(crate) paint_strength: f32,
    pub(crate) paint_color: [f32; 4],
    pub(crate) paint_falloff: PaintFalloff,
    pub(crate) weight_mode: WeightPaintMode,
    pub(crate) paint_drag: Option<PaintDrag>,
    pub(crate) paint_cursor: Option<SculptCursor>,
    pub(crate) constraint_picker: Option<(ObjectId, usize)>,
    pub(crate) ik_picker_open: bool,
    pub(crate) gallery_intent: GalleryDownloadIntent,
    /// A system file picker is open; polled once per frame.
    pub(crate) picker_waiting: Option<crate::picker::PickerKind>,
}

impl Default for Phase7State {
    fn default() -> Self {
        Self {
            import_open: false,
            import_mode: ImportMode::Import,
            import_files: Vec::new(),
            import_path: String::new(),
            asset_library: AssetLibrary::new(),
            asset_status: String::new(),
            asset_search: String::new(),
            asset_kind_filter: None,
            asset_name: String::new(),
            asset_tags: String::new(),
            asset_description: String::new(),
            asset_selected: None,
            geometry_editor: None,
            uv_angle: 66.0,
            uv_overlay: true,
            uv_status: String::new(),
            paint_kind: PaintKind::Vertex,
            paint_radius: 0.55,
            paint_strength: 0.65,
            paint_color: [0.85, 0.18, 0.12, 1.0],
            paint_falloff: PaintFalloff::Smooth,
            weight_mode: WeightPaintMode::Add,
            paint_drag: None,
            paint_cursor: None,
            constraint_picker: None,
            ik_picker_open: false,
            gallery_intent: GalleryDownloadIntent::OpenOrImport,
            picker_waiting: None,
        }
    }
}

impl Editor {
    // -- import / append ----------------------------------------

    fn import_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if let Some(dir) = &self.data_dir {
            dirs.push(dir.join("imports"));
            dirs.push(dir.join("projects"));
            dirs.push(dir.clone());
        }
        dirs.push(PathBuf::from("imports"));
        #[cfg(target_os = "android")]
        {
            dirs.push(PathBuf::from(
                "/storage/emulated/0/Android/data/com.ainsoft.forge/files/Download/AinForge",
            ));
        }
        dirs.dedup();
        dirs
    }

    pub(crate) fn open_import_panel(&mut self, mode: ImportMode) {
        self.close_geometry_editor();
        self.node_editor = None;
        self.commit_pending_edits();
        self.phase7.import_mode = mode;
        self.phase7.import_open = true;
        self.show_add = false;
        self.show_render = false;
        self.refresh_import_files(false);
        self.status = match mode {
            ImportMode::Import => "Import GLB/OBJ into the current scene — tap Choose file".into(),
            ImportMode::Append => {
                "Append .aforge, GLB, or OBJ into the current scene (one undo step)".into()
            }
        };
    }

    /// Open the Android system file picker (SAF). Scoped
    /// storage denies typed public paths, so this is the main
    /// import route on the phone; the folder list and typed
    /// path remain as desktop/app-folder fallbacks.
    pub(crate) fn open_system_picker(&mut self, kind: crate::picker::PickerKind) {
        match crate::picker::open_picker(kind) {
            Ok(()) => {
                self.phase7.picker_waiting = Some(kind);
                self.status = "Choose a file in the system picker".into();
            }
            Err(error) => self.status = error,
        }
    }

    /// Land a finished picker result. Called once per frame
    /// from `show`; a no-op while nothing is waiting.
    pub(crate) fn poll_system_picker(&mut self, ctx: &egui::Context) {
        let Some(kind) = self.phase7.picker_waiting else {
            return;
        };
        // The copy runs on a Java worker thread after the
        // picker closes; keep frames coming until it lands.
        ctx.request_repaint_after(std::time::Duration::from_millis(200));
        match crate::picker::poll_picker() {
            crate::picker::PickerOutcome::Waiting => {}
            crate::picker::PickerOutcome::Cancelled => {
                self.phase7.picker_waiting = None;
                self.status = "File pick cancelled".into();
            }
            crate::picker::PickerOutcome::Failed(error) => {
                self.phase7.picker_waiting = None;
                self.status = format!("Import failed: {error}");
            }
            crate::picker::PickerOutcome::Picked(file) => {
                self.phase7.picker_waiting = None;
                match kind {
                    crate::picker::PickerKind::Model => {
                        self.import_file_path(file.path);
                    }
                    crate::picker::PickerKind::Texture => {
                        self.import_texture(file.path);
                    }
                }
            }
        }
    }

    pub(crate) fn reset_phase7_transient(&mut self) {
        self.phase7.import_open = false;
        self.phase7.geometry_editor = None;
        self.phase7.paint_drag = None;
        self.phase7.paint_cursor = None;
        self.phase7.constraint_picker = None;
        self.phase7.ik_picker_open = false;
        self.phase7.gallery_intent = GalleryDownloadIntent::OpenOrImport;
    }

    pub(crate) fn paint_active(&self) -> bool {
        self.phase7.paint_drag.is_some()
    }

    fn import_extension_ok(&self, path: &std::path::Path) -> bool {
        let ext = path
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        match self.phase7.import_mode {
            ImportMode::Import => matches!(ext.as_str(), "glb" | "obj"),
            ImportMode::Append => matches!(ext.as_str(), "aforge" | "glb" | "obj"),
        }
    }

    fn refresh_import_files(&mut self, announce: bool) {
        for dir in self.import_dirs() {
            let _ = std::fs::create_dir_all(&dir);
        }
        let mut files = Vec::new();
        for dir in self.import_dirs() {
            if let Ok(entries) = std::fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_file() && self.import_extension_ok(&path) && !files.contains(&path) {
                        files.push(path);
                    }
                }
            }
        }
        files.sort();
        self.phase7.import_files = files;
        if announce {
            self.status = if self.phase7.import_files.is_empty() {
                "No import files in the app folder — tap Choose file to pick one".into()
            } else {
                format!(
                    "{} file{} found — tap one to {}",
                    self.phase7.import_files.len(),
                    if self.phase7.import_files.len() == 1 {
                        ""
                    } else {
                        "s"
                    },
                    self.phase7.import_mode.label().to_ascii_lowercase()
                )
            };
        }
    }

    fn append_scene_undoable(&mut self, scene: Scene, what: &str) {
        self.close_geometry_editor();
        self.commit_pending_edits();
        self.paint_release();
        let before = self.scene.clone();
        let report = self.scene.append_scene(scene);
        if report.objects.is_empty() {
            self.scene = before;
            self.status = format!("{what} contained no objects to append");
            return;
        }
        self.record(&format!("Append {what}"), before);
        self.status = report.summary(what);
        if let Some(warning) = self.cap_warning() {
            self.status = format!("{} · {warning}", self.status);
        }
    }

    pub(crate) fn import_bytes_undoable(
        &mut self,
        bytes: &[u8],
        name: &str,
        obj: bool,
        mtl: Option<&[u8]>,
    ) {
        self.close_geometry_editor();
        self.commit_pending_edits();
        self.paint_release();
        let imported = if obj {
            import_obj_with_mtl(bytes, mtl)
        } else {
            import_glb(bytes)
        };
        let imported = match imported {
            Ok(imported) => imported,
            Err(error) => {
                self.status = format!("Import failed: {error}");
                return;
            }
        };
        let before = self.scene.clone();
        match self.scene.append_imported(imported) {
            Ok(report) => {
                if report.objects.is_empty() {
                    self.scene = before;
                    self.status = format!("{name} contained no objects to import");
                    return;
                }
                let hint = self.place_imported(&report.objects);
                self.record(&format!("Import {name}"), before);
                self.status = report.summary(name);
                if let Some(hint) = hint {
                    self.status = format!("{} · {hint}", self.status);
                }
                if let Some(warning) = self.cap_warning() {
                    self.status = format!("{} · {warning}", self.status);
                }
            }
            Err(error) => {
                self.scene = before;
                self.status = format!("Import failed: {error}");
            }
        }
    }

    /// Stand a static import on the floor, and when it arrives
    /// as several mesh parts under one root, select that root so
    /// a move carries the whole model. Rigged or animated imports
    /// keep their authored placement: their bind matrices and
    /// keys refer to it.
    fn place_imported(&mut self, ids: &[ObjectId]) -> Option<&'static str> {
        let roots: Vec<ObjectId> = ids
            .iter()
            .copied()
            .filter(|&id| self.scene.get(id).is_some_and(|o| o.parent.is_none()))
            .collect();
        let posed = ids.iter().any(|&id| {
            self.scene
                .get(id)
                .is_some_and(|o| o.armature.is_some() || o.armature_binding.is_some())
                || self.scene.animation.tracks.iter().any(|t| t.object == id)
        });
        let mut lowest = f32::INFINITY;
        let mut parts = 0;
        for &id in ids {
            let Some((center, half)) = self.scene.get(id).and_then(|o| o.local_bounds()) else {
                continue;
            };
            parts += 1;
            let world = self.scene.world_matrix(id);
            for corner in 0..8 {
                let sign = Vec3::new(
                    if corner & 1 == 0 { -1.0 } else { 1.0 },
                    if corner & 2 == 0 { -1.0 } else { 1.0 },
                    if corner & 4 == 0 { -1.0 } else { 1.0 },
                );
                lowest = lowest.min(world.transform_point3(center + half * sign).z);
            }
        }
        if !posed && lowest.is_finite() && lowest < -1e-3 {
            for &id in &roots {
                if let Some(object) = self.scene.get_mut(id) {
                    object.transform.location.z -= lowest;
                }
            }
        }
        if roots.len() == 1 && parts > 1 {
            self.scene.selected = Some(roots[0]);
            return Some("whole model selected");
        }
        None
    }

    pub(crate) fn import_gallery_glb(&mut self, title: &str, bytes: &[u8]) {
        self.import_bytes_undoable(bytes, title, false, None);
        self.gallery_status = self.status.clone();
    }

    pub(crate) fn append_gallery_aforge(&mut self, title: &str, payload: &str) {
        match forge_core::project::load_json(payload) {
            Ok((name, scene, _camera)) => {
                let what = if title.trim().is_empty() {
                    name
                } else {
                    title.to_string()
                };
                self.append_scene_undoable(scene, &what);
            }
            Err(error) => self.status = format!("Gallery model is damaged: {error}"),
        }
        self.gallery_status = self.status.clone();
    }

    fn import_file_path(&mut self, path: PathBuf) {
        let ext = path
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if !matches!(ext.as_str(), "glb" | "obj" | "aforge") {
            self.status = "Choose a .glb, .obj, or .aforge file".into();
            return;
        }
        if self.phase7.import_mode == ImportMode::Import && ext == "aforge" {
            self.status = "Use File > Append for .aforge projects".into();
            return;
        }
        match std::fs::metadata(&path) {
            Ok(meta) if meta.len() > 64 * 1024 * 1024 => {
                self.status = "File is over the 64 MiB import cap".into();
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
        let name = path
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .filter(|name| !name.trim().is_empty())
            .unwrap_or_else(|| "Imported".into());
        match ext.as_str() {
            "aforge" => {
                let text = match String::from_utf8(bytes) {
                    Ok(text) => text,
                    Err(_) => {
                        self.status = ".aforge file is not UTF-8 JSON".into();
                        return;
                    }
                };
                match forge_core::project::load_json(&text) {
                    Ok((project_name, scene, _camera)) => {
                        let what = if project_name.trim().is_empty() {
                            name
                        } else {
                            project_name
                        };
                        self.append_scene_undoable(scene, &what);
                        self.phase7.import_open = false;
                    }
                    Err(error) => self.status = format!("Append failed: {error}"),
                }
            }
            "obj" => {
                let mtl_path = path.with_extension("mtl");
                let mtl = std::fs::metadata(&mtl_path)
                    .ok()
                    .filter(|meta| meta.len() <= 16 * 1024 * 1024)
                    .and_then(|_| std::fs::read(&mtl_path).ok());
                self.import_bytes_undoable(&bytes, &name, true, mtl.as_deref());
                if self.status.starts_with("Appended") {
                    self.phase7.import_open = false;
                }
            }
            _ => {
                self.import_bytes_undoable(&bytes, &name, false, None);
                if self.status.starts_with("Appended") {
                    self.phase7.import_open = false;
                }
            }
        }
    }

    // -- asset library ------------------------------------------

    fn asset_library_path(&self) -> Option<PathBuf> {
        self.data_dir
            .as_ref()
            .map(|dir| dir.join("asset_library.json"))
    }

    pub(crate) fn load_asset_library(&mut self) {
        let Some(path) = self.asset_library_path() else {
            self.phase7.asset_status = "No app storage folder — assets cannot persist".into();
            return;
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => match AssetLibrary::from_json(&text) {
                Ok(library) => {
                    self.phase7.asset_status = format!("{} assets loaded", library.len());
                    self.phase7.asset_library = library;
                }
                Err(error) => {
                    self.phase7.asset_library = AssetLibrary::new();
                    let stamp = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_secs());
                    let backup = path.with_file_name(format!("asset_library.damaged-{stamp}.bak"));
                    self.phase7.asset_status = match std::fs::rename(&path, &backup) {
                        Ok(()) => format!(
                            "Asset library was damaged ({error}); kept as {}",
                            backup.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
                        ),
                        Err(rename_error) => format!(
                            "Asset library is damaged and was not loaded: {error}; backup failed: {rename_error}"
                        ),
                    };
                }
            },
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                self.phase7.asset_status = "Asset library is empty".into();
            }
            Err(error) => {
                self.phase7.asset_status = format!("Asset library could not be read: {error}");
            }
        }
    }

    fn save_asset_library(&mut self) -> bool {
        let Some(path) = self.asset_library_path() else {
            self.phase7.asset_status = "No app storage folder — asset was not saved".into();
            return false;
        };
        let json = match self.phase7.asset_library.to_json() {
            Ok(json) => json,
            Err(error) => {
                self.phase7.asset_status = error;
                return false;
            }
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match write_atomic(&path, json.as_bytes()) {
            Ok(()) => true,
            Err(error) => {
                self.phase7.asset_status = format!("Asset library save failed: {error}");
                false
            }
        }
    }

    fn asset_tags_from_field(&self) -> Vec<String> {
        self.phase7
            .asset_tags
            .split(',')
            .map(|tag| tag.trim().to_string())
            .filter(|tag| !tag.is_empty())
            .collect()
    }

    fn extract_subtree_scene(&self, root: ObjectId) -> Result<(Scene, Vec<String>), String> {
        let mut included: BTreeSet<ObjectId> = self.scene.subtree_ids(root).into_iter().collect();
        if included.is_empty() {
            return Err("selected object no longer exists".into());
        }
        // A character is usually mesh + armature as siblings.
        // Pull the other half in so the asset still deforms.
        let mut extra_roots = Vec::new();
        for id in included.iter().copied().collect::<Vec<_>>() {
            let Some(object) = self.scene.get(id) else {
                continue;
            };
            if let Some(binding) = object.armature_binding {
                if !included.contains(&binding.armature) {
                    extra_roots.push(binding.armature);
                }
            }
            if object.is_armature() {
                for mesh in self.scene.objects() {
                    if mesh
                        .armature_binding
                        .is_some_and(|binding| binding.armature == id)
                        && !included.contains(&mesh.id)
                    {
                        extra_roots.push(mesh.id);
                    }
                }
            }
        }
        for extra in extra_roots {
            included.extend(self.scene.subtree_ids(extra));
        }

        let mut warnings = Vec::new();
        let mut objects = Vec::new();
        let mut material_ids: BTreeSet<MaterialId> = BTreeSet::new();
        for object in self.scene.objects() {
            if !included.contains(&object.id) {
                continue;
            }
            let mut copy = object.clone();
            if copy
                .parent
                .is_some_and(|parent| !included.contains(&parent))
            {
                copy.parent = None;
                warnings.push(format!("{} parent was outside the asset", copy.name));
            }
            if copy
                .armature_binding
                .is_some_and(|binding| !included.contains(&binding.armature))
            {
                copy.armature_binding = None;
                warnings.push(format!("{} armature was outside the asset", copy.name));
            }
            for constraint in &mut copy.constraints {
                if constraint
                    .target
                    .is_some_and(|target| !included.contains(&target))
                {
                    constraint.target = None;
                    warnings.push(format!(
                        "{} constraint target was outside the asset",
                        copy.name
                    ));
                }
            }
            if let Some(armature) = &mut copy.armature {
                for bone in &mut armature.bones {
                    if let Some(ik) = &mut bone.ik {
                        if ik.target.is_some_and(|target| !included.contains(&target)) {
                            ik.target = None;
                            warnings.push(format!("{} IK target was outside the asset", copy.name));
                        }
                    }
                }
            }
            material_ids.extend(copy.material_slots.iter().copied());
            objects.push(copy);
        }
        let mut materials: Vec<Material> = self
            .scene
            .materials()
            .iter()
            .filter(|material| material_ids.contains(&material.id))
            .cloned()
            .collect();
        if materials.is_empty() {
            if let Some(material) = self.scene.materials().first() {
                materials.push(material.clone());
            } else {
                materials.push(Material::default_gray(MaterialId(0)));
            }
        }
        let mut animation = self.scene.animation.clone();
        animation
            .tracks
            .retain(|track| included.contains(&track.object));
        animation
            .bone_tracks
            .retain(|track| included.contains(&track.armature));
        animation
            .shape_tracks
            .retain(|track| included.contains(&track.object));
        let next_id = objects
            .iter()
            .map(|object| object.id.0 + 1)
            .max()
            .unwrap_or(1);
        let next_material_id = materials
            .iter()
            .map(|material| material.id.0 + 1)
            .max()
            .unwrap_or(1);
        Ok((
            Scene::from_parts(
                objects,
                materials,
                animation,
                Some(root),
                next_id,
                next_material_id,
            ),
            warnings,
        ))
    }

    pub(crate) fn save_selected_asset(&mut self, kind: AssetKind) {
        self.commit_pending_edits();
        let Some(root) = self.scene.selected else {
            self.phase7.asset_status = "Select an object first".into();
            return;
        };
        let selected_name = self
            .scene
            .get(root)
            .map(|object| object.name.clone())
            .unwrap_or_default();
        let name = if self.phase7.asset_name.trim().is_empty() {
            selected_name
        } else {
            self.phase7.asset_name.trim().to_string()
        };
        let (scene, warnings) = match self.extract_subtree_scene(root) {
            Ok(result) => result,
            Err(error) => {
                self.phase7.asset_status = error;
                return;
            }
        };
        let payload = match forge_core::project::save_json(&name, &scene, &self.camera) {
            Ok(json) => AssetPayload::Project(json),
            Err(error) => {
                self.phase7.asset_status = format!("Asset save failed: {error}");
                return;
            }
        };
        let tags = self.asset_tags_from_field();
        let description = self.phase7.asset_description.clone();
        let library_before = self.phase7.asset_library.clone();
        match self
            .phase7
            .asset_library
            .add(&name, kind, &description, &tags, payload)
        {
            Ok(id) => {
                self.phase7.asset_selected = Some(id);
                if !self.save_asset_library() {
                    self.phase7.asset_library = library_before;
                    self.phase7.asset_selected = None;
                } else {
                    self.phase7.asset_status = if warnings.is_empty() {
                        format!("Saved {} asset {name}", kind.label())
                    } else {
                        format!(
                            "Saved {} asset {name} — {}",
                            kind.label(),
                            warnings.join("; ")
                        )
                    };
                }
            }
            Err(error) => self.phase7.asset_status = format!("Asset save failed: {error}"),
        }
    }

    fn save_material_asset(&mut self) {
        self.commit_pending_edits();
        let Some(material_id) = self.active_material_id() else {
            self.phase7.asset_status = "No material to save".into();
            return;
        };
        let Some(material) = self.scene.material(material_id).cloned() else {
            return;
        };
        let name = if self.phase7.asset_name.trim().is_empty() {
            material.name.clone()
        } else {
            self.phase7.asset_name.trim().to_string()
        };
        let mut asset_material = AssetMaterial::from_material(&material);
        asset_material.name = name.clone();
        let tags = self.asset_tags_from_field();
        let description = self.phase7.asset_description.clone();
        let library_before = self.phase7.asset_library.clone();
        match self.phase7.asset_library.add(
            &name,
            AssetKind::Material,
            &description,
            &tags,
            AssetPayload::Material(asset_material),
        ) {
            Ok(id) => {
                self.phase7.asset_selected = Some(id);
                if !self.save_asset_library() {
                    self.phase7.asset_library = library_before;
                    self.phase7.asset_selected = None;
                } else {
                    self.phase7.asset_status = format!(
                        "Saved material asset {name} (flat fields only; texture/nodes stay in projects)"
                    );
                }
            }
            Err(error) => self.phase7.asset_status = format!("Asset save failed: {error}"),
        }
    }

    pub(crate) fn insert_asset(&mut self, id: AssetId) {
        let Some(entry) = self.phase7.asset_library.get(id).cloned() else {
            return;
        };
        match entry.payload {
            AssetPayload::Project(json) => match forge_core::project::load_json(&json) {
                Ok((_name, scene, _camera)) => {
                    self.append_scene_undoable(scene, &entry.name);
                    self.phase7.asset_status = self.status.clone();
                }
                Err(error) => {
                    self.phase7.asset_status = format!("Asset insert failed: {error}");
                }
            },
            AssetPayload::Material(material) => {
                self.commit_pending_edits();
                if self.scene.materials().len() >= 256 {
                    self.phase7.asset_status = "Material limit reached (256)".into();
                    return;
                }
                let before = self.scene.clone();
                let material_id = self.scene.add_material();
                if let Some(slot) = self.scene.material_mut(material_id) {
                    *slot = material.to_material(material_id);
                }
                let mut assigned = false;
                if let Some(object) = self.selected_geometry() {
                    let slot = self
                        .scene
                        .get(object)
                        .map(|object| {
                            self.active_slot
                                .min(object.material_slots.len().saturating_sub(1))
                        })
                        .unwrap_or(0);
                    assigned = self.scene.set_slot_material(object, slot, material_id);
                }
                self.active_material = Some(material_id);
                self.record(&format!("Insert material {}", entry.name), before);
                self.phase7.asset_status = if assigned {
                    format!("Inserted material {} on the selected object", entry.name)
                } else {
                    format!("Inserted material {} into the material library", entry.name)
                };
                self.status = self.phase7.asset_status.clone();
            }
        }
    }
}

impl Editor {
    // -- geometry nodes -----------------------------------------

    pub(crate) fn open_geometry_editor(&mut self) {
        self.phase7.import_open = false;
        self.commit_pending_edits();
        self.paint_release();
        let Some(id) = self.selected_geometry() else {
            self.status = "Select a mesh, curve, or text object for Geometry Nodes".into();
            return;
        };
        let snapshot = self.scene.clone();
        let had_graph = self
            .scene
            .get(id)
            .is_some_and(|object| object.geometry_nodes.is_some());
        if !had_graph {
            if let Some(object) = self.scene.get_mut(id) {
                object.geometry_nodes = Some(GeometryNodeGraph::new());
            }
            self.revision += 1;
            self.mark_dirty();
        }
        self.phase7.geometry_editor = Some(GeometryEditorState {
            object: id,
            snapshot,
            pan: vec2(40.0, 40.0),
            zoom: 1.0,
            pending: None,
            drag_node: None,
            drag_pan: None,
            show_add: false,
            show_presets: false,
            error: None,
        });
        self.node_editor = None;
        self.show_add = false;
        let name = self
            .scene
            .get(id)
            .map(|object| object.name.clone())
            .unwrap_or_default();
        self.status =
            format!("Geometry Nodes · {name} — tap an output socket, then an input socket");
    }

    pub(crate) fn close_geometry_editor(&mut self) {
        let Some(state) = self.phase7.geometry_editor.take() else {
            return;
        };
        let current = self
            .scene
            .get(state.object)
            .and_then(|object| object.geometry_nodes.clone());
        let snapshot_graph = state
            .snapshot
            .get(state.object)
            .and_then(|object| object.geometry_nodes.clone());
        if current != snapshot_graph {
            let name = self
                .scene
                .get(state.object)
                .map(|object| object.name.clone())
                .unwrap_or_default();
            let label = if current.is_none() {
                format!("Remove geometry nodes from {name}")
            } else if snapshot_graph.is_none() {
                format!("Add geometry nodes to {name}")
            } else {
                format!("Edit geometry nodes on {name}")
            };
            self.record(&label, state.snapshot);
            self.status = match &current {
                Some(graph) => {
                    match graph.validate() {
                        Ok(()) => format!("Geometry nodes saved on {name}"),
                        Err(error) => {
                            format!("Geometry nodes saved on {name} but invalid — base mesh shows: {error}")
                        }
                    }
                }
                None => format!("Geometry nodes removed from {name}"),
            };
        } else {
            self.status = "Geometry node editor closed — no changes".into();
        }
    }

    fn geometry_graph_changed(&mut self) {
        self.revision += 1;
        self.unsaved = true;
        self.mark_dirty();
        if let Some(state) = &mut self.phase7.geometry_editor {
            let object = state.object;
            state.error = self
                .scene
                .get(object)
                .and_then(|object| object.geometry_nodes.as_ref())
                .and_then(|graph| graph.validate().err());
        }
    }

    fn geometry_graph_mut(&mut self) -> Option<&mut GeometryNodeGraph> {
        let object = self.phase7.geometry_editor.as_ref()?.object;
        self.scene
            .get_mut(object)
            .and_then(|object| object.geometry_nodes.as_mut())
    }

    pub(crate) fn apply_geometry_preset(&mut self, preset: &str) {
        let mut graph = GeometryNodeGraph::new();
        // Start from an empty canvas except Output, then wire a
        // known-good preset. Input id is recreated so positions
        // read left-to-right.
        graph.nodes.clear();
        graph.connections.clear();
        graph.next_id = 1;
        let result = (|| -> Result<(), String> {
            let input = graph.add_node(GeometryNodeKind::Input, [0.0, 120.0])?;
            let output = graph.add_node(GeometryNodeKind::Output, [980.0, 120.0])?;
            match preset {
                "scatter" => {
                    let scatter = graph.add_node(
                        GeometryNodeKind::ScatterSurface {
                            count: 24,
                            seed: 7,
                            scale: 0.35,
                        },
                        [260.0, 40.0],
                    )?;
                    let instance =
                        graph.add_node(GeometryNodeKind::InstanceOnPoints, [520.0, 40.0])?;
                    let realize = graph.add_node(GeometryNodeKind::Realize, [760.0, 40.0])?;
                    let join = graph.add_node(GeometryNodeKind::Join, [760.0, 260.0])?;
                    graph.add_connection(input, "geometry", scatter, "geometry")?;
                    graph.add_connection(scatter, "points", instance, "points")?;
                    graph.add_connection(input, "geometry", instance, "instance")?;
                    graph.add_connection(instance, "instances", realize, "instances")?;
                    graph.add_connection(input, "geometry", join, "a")?;
                    graph.add_connection(realize, "geometry", join, "b")?;
                    graph.add_connection(join, "geometry", output, "geometry")?;
                }
                _ => {
                    let array = graph.add_node(
                        GeometryNodeKind::ArrayTransform {
                            count: 5,
                            offset: [2.2, 0.0, 0.0],
                            rotation_deg: [0.0, 0.0, 0.0],
                            scale: [1.0, 1.0, 1.0],
                        },
                        [300.0, 120.0],
                    )?;
                    let realize = graph.add_node(GeometryNodeKind::Realize, [620.0, 120.0])?;
                    graph.add_connection(input, "geometry", array, "geometry")?;
                    graph.add_connection(array, "instances", realize, "instances")?;
                    graph.add_connection(realize, "geometry", output, "geometry")?;
                }
            }
            graph.validate()
        })();
        match result {
            Ok(()) => {
                if let Some(slot) = self.geometry_graph_mut() {
                    *slot = graph;
                }
                if let Some(state) = &mut self.phase7.geometry_editor {
                    state.show_presets = false;
                    state.pending = None;
                    state.error = None;
                }
                self.geometry_graph_changed();
                self.status = if preset == "scatter" {
                    "Scatter Trees preset — scattered copies of this object's own mesh".into()
                } else {
                    "Array preset — five copies in a row".into()
                };
            }
            Err(error) => {
                if let Some(state) = &mut self.phase7.geometry_editor {
                    state.error = Some(error);
                }
            }
        }
    }

    // -- UV ------------------------------------------------------

    fn uv_target(&mut self) -> Option<(ObjectId, EditMesh, String)> {
        let Some(id) = self.selected_geometry() else {
            self.phase7.uv_status = "Select a mesh, curve, or text object first".into();
            return None;
        };
        let object = self.scene.get(id)?;
        let mesh = object.base_mesh()?;
        Some((id, mesh, object.name.clone()))
    }

    fn uv_smart_unwrap(&mut self) {
        self.commit_pending_edits();
        let Some((id, mesh, name)) = self.uv_target() else {
            return;
        };
        let settings = SmartUnwrapSettings {
            angle_degrees: self.phase7.uv_angle,
            margin: 0.001,
        };
        match smart_unwrap(&mesh, settings) {
            Ok(result) => {
                let islands = result.islands.len();
                let seams = result.seams.len();
                self.mutate("Smart UV unwrap", |scene| {
                    if let Some(object) = scene.get_mut(id) {
                        object.uv_map = Some(std::sync::Arc::new(result.uv));
                        object.uv_seams = result.seams;
                    }
                });
                self.phase7.uv_status = format!("{name}: {islands} UV islands, {seams} seam edges");
                self.status = self.phase7.uv_status.clone();
            }
            Err(error) => self.phase7.uv_status = format!("Smart unwrap failed: {error}"),
        }
    }

    fn uv_unwrap_seams(&mut self) {
        self.commit_pending_edits();
        let Some((id, mesh, name)) = self.uv_target() else {
            return;
        };
        let seams = self
            .scene
            .get(id)
            .map(|object| object.uv_seams.clone())
            .unwrap_or_default();
        let settings = SmartUnwrapSettings {
            angle_degrees: self.phase7.uv_angle,
            margin: 0.001,
        };
        match unwrap_with_seams(&mesh, &seams, settings) {
            Ok(result) => {
                let islands = result.islands.len();
                self.mutate("UV unwrap with seams", |scene| {
                    if let Some(object) = scene.get_mut(id) {
                        object.uv_map = Some(std::sync::Arc::new(result.uv));
                        object.uv_seams = result.seams;
                    }
                });
                self.phase7.uv_status = format!("{name}: unwrapped into {islands} UV islands");
                self.status = self.phase7.uv_status.clone();
            }
            Err(error) => self.phase7.uv_status = format!("Seam unwrap failed: {error}"),
        }
    }

    fn uv_mark_selected_seams(&mut self, mark: bool) {
        self.commit_pending_edits();
        let Some(id) = self.selected_mesh() else {
            self.phase7.uv_status = "Select a mesh and pick edges in Edit mode first".into();
            return;
        };
        if self.mode != Mode::Edit || self.select_mode != SelectMode::Edge {
            self.phase7.uv_status =
                "Switch to Edit mode, choose Edge, tap edges, then mark seams".into();
            return;
        }
        let edges: Vec<(u32, u32)> = self.edit_selection.edges.iter().copied().collect();
        if edges.is_empty() {
            self.phase7.uv_status = "No edges selected".into();
            return;
        }
        self.mutate(
            if mark {
                "Mark UV seams"
            } else {
                "Clear UV seams"
            },
            |scene| {
                if let Some(object) = scene.get_mut(id) {
                    for (a, b) in edges {
                        if mark {
                            object.uv_seams.mark(a, b);
                        } else {
                            object.uv_seams.unmark(a, b);
                        }
                    }
                }
            },
        );
        let count = self
            .scene
            .get(id)
            .map(|object| object.uv_seams.len())
            .unwrap_or(0);
        self.phase7.uv_status = format!("{count} seam edges marked");
        self.status = self.phase7.uv_status.clone();
    }

    // -- paint ---------------------------------------------------

    pub(crate) fn enter_paint(&mut self) {
        if self.mode == Mode::Paint {
            return;
        }
        self.gizmo_cancel();
        self.sculpt_release();
        self.sculpt_cursor = None;
        self.commit_pending_edits();
        self.commit_shape_edit();
        let Some((id, name)) = self.cage_target("paint") else {
            return;
        };
        self.scene.ensure_editable(id);
        self.show_add = false;
        self.mode = Mode::Paint;
        self.edit_selection.clear();
        self.touch_selection();
        self.box_select = false;
        self.box_drag = None;
        self.redo_panel = None;
        self.op_redo = None;
        self.phase7.paint_cursor = None;
        if self.phase7.paint_kind == PaintKind::Weight {
            self.weight_overlay = true;
        }
        self.revision += 1;
        self.status = format!(
            "Paint {name} · {} — drag on the mesh; two fingers orbit and pinch",
            self.phase7.paint_kind.label()
        );
    }

    pub(crate) fn enter_weight_paint(&mut self, mesh: ObjectId, bone: BoneId) {
        self.paint_release();
        self.scene.selected = Some(mesh);
        self.selected_bone = Some(bone);
        self.phase7.paint_kind = PaintKind::Weight;
        self.weight_overlay = true;
        if self.mode == Mode::Paint {
            self.revision += 1;
            self.status = "Weight paint — drag on the bound mesh".into();
        } else {
            self.enter_paint();
        }
    }

    fn paint_hit_at(&self, id: ObjectId, pos: Pos2) -> Option<forge_core::SculptHit> {
        let (origin, dir, _) = self.sculpt_ray(id, pos)?;
        let mesh = self.scene.get(id)?.base_mesh()?;
        forge_core::raycast_mesh(&mesh, origin, dir)
    }

    fn paint_material_id(&self, id: ObjectId) -> Option<MaterialId> {
        let object = self.scene.get(id)?;
        if object.material_slots.is_empty() {
            return self.active_material_id();
        }
        let slot = self.active_slot.min(object.material_slots.len() - 1);
        Some(object.material_slots[slot])
    }

    fn paint_material_for_hit(
        &self,
        id: ObjectId,
        hit: Option<forge_core::SculptHit>,
    ) -> Option<MaterialId> {
        let object = self.scene.get(id)?;
        if let Some(hit) = hit {
            if let Some(mesh) = object.base_mesh() {
                let slot = mesh.face_material(hit.face as usize);
                if let Some(material) = object.material_slots.get(slot as usize) {
                    return Some(*material);
                }
            }
        }
        self.paint_material_id(id)
    }

    pub fn paint_press(&mut self, pos: Pos2) -> bool {
        if self.mode != Mode::Paint {
            return false;
        }
        let Some(id) = self.selected_mesh() else {
            return false;
        };
        if !self.scene.effectively_visible(id) {
            self.status = "Object is hidden — show it to paint its mesh".into();
            return true;
        }
        self.commit_pending_edits();
        self.scene.ensure_editable(id);
        let kind = self.phase7.paint_kind;
        let mut material = None;
        let mut canvas = None;
        let mut bone = None;
        match kind {
            PaintKind::Texture => {}
            PaintKind::Weight => {
                bone = self.selected_bone;
                let ready = bone.is_some_and(|bone| {
                    self.scene.get(id).is_some_and(|object| {
                        object.armature_binding.is_some()
                            && object
                                .vertex_groups
                                .iter()
                                .any(|group| group.bone == Some(bone))
                    })
                });
                if !ready {
                    self.status =
                        "Weight paint needs a bound mesh and a selected bone group (Rig panel)"
                            .into();
                    return true;
                }
                self.weight_overlay = true;
            }
            PaintKind::Vertex => {}
        }
        let hit = self.paint_hit_at(id, pos);
        if kind == PaintKind::Texture {
            material = self.paint_material_for_hit(id, hit);
            let Some(material_id) = material else {
                self.status = "No material slot to texture-paint".into();
                return true;
            };
            let existing = self
                .scene
                .material(material_id)
                .and_then(|m| m.texture.clone());
            canvas = Some(match existing {
                Some(texture) => match TextureCanvas::from_rgba(
                    texture.width,
                    texture.height,
                    texture.rgba.clone(),
                ) {
                    Ok(canvas) => canvas,
                    Err(error) => {
                        self.status = format!("Texture paint unavailable: {error}");
                        return true;
                    }
                },
                None => match TextureCanvas::new(512, 512, [255, 255, 255, 255]) {
                    Ok(canvas) => canvas,
                    Err(error) => {
                        self.status = format!("Texture paint unavailable: {error}");
                        return true;
                    }
                },
            });
        }
        let mut drag = PaintDrag {
            id,
            kind,
            start_scene: self.scene.clone(),
            last_dab: Vec3::ZERO,
            last_pos: None,
            started: false,
            changed: false,
            material,
            canvas,
            bone,
        };
        if let Some(hit) = hit {
            drag.last_dab = hit.point;
            drag.last_pos = Some(pos);
            drag.started = true;
            self.phase7.paint_drag = Some(drag);
            self.paint_dab(hit);
        } else {
            self.phase7.paint_drag = Some(drag);
        }
        true
    }

    fn paint_dab(&mut self, hit: forge_core::SculptHit) {
        let Some(mut drag) = self.phase7.paint_drag.take() else {
            return;
        };
        let radius = self.phase7.paint_radius;
        let strength = self.phase7.paint_strength;
        let falloff = self.phase7.paint_falloff;
        let symmetry = self.sculpt_symmetry;
        let result: Result<usize, String> = (|| {
            let mesh = self
                .scene
                .get(drag.id)
                .and_then(|object| object.base_mesh())
                .ok_or_else(|| "paint target has no mesh".to_string())?;
            match drag.kind {
                PaintKind::Vertex => {
                    let brush = PaintBrush {
                        radius,
                        strength,
                        color: self.phase7.paint_color,
                        falloff,
                    };
                    let object = self
                        .scene
                        .get_mut(drag.id)
                        .ok_or_else(|| "paint target is gone".to_string())?;
                    let colors = object
                        .vertex_colors
                        .get_or_insert_with(|| VertexColors::new(mesh.vertices.len(), [1.0; 4]));
                    if colors.colors.len() != mesh.vertices.len() {
                        colors.resize(mesh.vertices.len(), [1.0; 4]);
                    }
                    vertex_paint_dab(&mesh, colors, hit.point, &brush, symmetry)
                }
                PaintKind::Weight => {
                    let bone = drag.bone.ok_or_else(|| "no bone selected".to_string())?;
                    let brush = WeightPaintBrush {
                        radius,
                        strength,
                        mode: self.phase7.weight_mode,
                        falloff,
                    };
                    let object = self
                        .scene
                        .get_mut(drag.id)
                        .ok_or_else(|| "paint target is gone".to_string())?;
                    let group = object
                        .vertex_groups
                        .iter_mut()
                        .find(|group| group.bone == Some(bone))
                        .ok_or_else(|| "selected bone has no vertex group".to_string())?;
                    if group.weights.len() != mesh.vertices.len() {
                        group.resize(mesh.vertices.len());
                    }
                    weight_paint_dab(&mesh, &mut group.weights, hit.point, &brush, symmetry)
                }
                PaintKind::Texture => {
                    let uv = hit_uv(&mesh, &hit);
                    let canvas = drag
                        .canvas
                        .as_mut()
                        .ok_or_else(|| "texture canvas is missing".to_string())?;
                    // Brush radius is mesh-local for vertex/weight;
                    // texture dabs use a UV radius scaled from it.
                    let linear = self.phase7.paint_color;
                    let srgb = [
                        linear[0].clamp(0.0, 1.0).powf(1.0 / 2.2),
                        linear[1].clamp(0.0, 1.0).powf(1.0 / 2.2),
                        linear[2].clamp(0.0, 1.0).powf(1.0 / 2.2),
                        linear[3].clamp(0.0, 1.0),
                    ];
                    let brush = PaintBrush {
                        radius: (radius * 0.18).clamp(0.005, 0.5),
                        strength,
                        color: srgb,
                        falloff,
                    };
                    canvas.dab_uv(uv, &brush)
                }
            }
        })();
        match result {
            Ok(affected) if affected > 0 => {
                drag.changed = true;
                if drag.kind != PaintKind::Texture {
                    self.revision += 1;
                    self.unsaved = true;
                    self.mark_dirty();
                }
            }
            Ok(_) => {}
            Err(error) => self.status = format!("Paint failed: {error}"),
        }
        self.phase7.paint_drag = Some(drag);
    }

    pub fn paint_drag_to(&mut self, pos: Pos2) {
        let Some(id) = self.phase7.paint_drag.as_ref().map(|drag| drag.id) else {
            return;
        };
        let Some(hit) = self.paint_hit_at(id, pos) else {
            if let Some(drag) = &mut self.phase7.paint_drag {
                drag.started = false;
                drag.last_pos = Some(pos);
            }
            return;
        };
        let spacing = (self.phase7.paint_radius * 0.15).max(0.01);
        let (started, last_dab, last_pos) = match &self.phase7.paint_drag {
            Some(drag) => (drag.started, drag.last_dab, drag.last_pos),
            None => return,
        };
        if !started {
            if let Some(drag) = &mut self.phase7.paint_drag {
                drag.last_dab = hit.point;
                drag.last_pos = Some(pos);
                drag.started = true;
            }
            self.paint_dab(hit);
            return;
        }
        let steps = (((hit.point - last_dab).length() / spacing).floor() as usize).min(64);
        if steps == 0 {
            return;
        }
        let from = last_pos.unwrap_or(pos);
        for step in 1..=steps {
            let t = step as f32 / steps as f32;
            let sample_pos = from.lerp(pos, t);
            if let Some(sample_hit) = self.paint_hit_at(id, sample_pos) {
                if let Some(drag) = &mut self.phase7.paint_drag {
                    drag.last_dab = sample_hit.point;
                    drag.last_pos = Some(sample_pos);
                }
                self.paint_dab(sample_hit);
            }
        }
    }

    pub fn paint_release(&mut self) {
        let Some(mut drag) = self.phase7.paint_drag.take() else {
            return;
        };
        if drag.kind == PaintKind::Texture && drag.changed {
            if let (Some(material_id), Some(canvas)) = (drag.material, drag.canvas.take()) {
                let encoded = forge_core::encode_png(canvas.width, canvas.height, &canvas.rgba)
                    .and_then(TextureData::from_encoded);
                match encoded {
                    Ok(texture) => {
                        if self.scene.texture_fits(material_id, &texture) {
                            if let Some(material) = self.scene.material_mut(material_id) {
                                material.texture = Some(texture);
                            }
                            self.revision += 1;
                            self.unsaved = true;
                            self.mark_dirty();
                        } else {
                            self.scene = drag.start_scene.clone();
                            self.status =
                                "Texture budget full — paint stroke was not applied".into();
                            return;
                        }
                    }
                    Err(error) => {
                        self.scene = drag.start_scene.clone();
                        self.status = format!("Texture paint failed: {error}");
                        return;
                    }
                }
            }
        }
        if !drag.changed {
            return;
        }
        let label = match drag.kind {
            PaintKind::Vertex => "Vertex paint",
            PaintKind::Texture => "Texture paint",
            PaintKind::Weight => "Weight paint",
        };
        self.record(label, drag.start_scene);
        self.status = format!("{label} stroke saved — one undo step");
    }

    pub fn paint_cancel(&mut self) {
        if let Some(drag) = self.phase7.paint_drag.take() {
            if drag.changed && drag.kind != PaintKind::Texture {
                self.scene = drag.start_scene;
                self.revision += 1;
            }
        }
    }

    fn update_paint_cursor(&mut self, pos: Pos2) {
        if self.mode != Mode::Paint {
            self.phase7.paint_cursor = None;
            return;
        }
        let stamp = (
            pos,
            self.revision,
            self.phase7.paint_radius,
            self.camera.yaw,
            self.camera.pitch,
            self.camera.distance,
        );
        if self.phase7.paint_cursor.is_some_and(|cursor| {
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
            self.phase7.paint_cursor = None;
            return;
        };
        let model = self.scene.world_matrix(id);
        let mean_scale = (model.x_axis.truncate().length()
            + model.y_axis.truncate().length()
            + model.z_axis.truncate().length())
            / 3.0;
        let world_radius = self.phase7.paint_radius * mean_scale.max(1e-4);
        let (right, _, _) = self.view_camera().basis();
        let hit = self.paint_hit_at(id, pos);
        let (anchor_world, on_surface, local_point) = match hit {
            Some(hit) => (model.transform_point3(hit.point), true, Some(hit.point)),
            None => (self.camera.target, false, None),
        };
        let radius_pt = match (
            self.project_to_screen(anchor_world),
            self.project_to_screen(anchor_world + right * world_radius),
        ) {
            (Some(a), Some(b)) => (b - a).length().max(6.0),
            _ => 24.0,
        };
        self.phase7.paint_cursor = Some(SculptCursor {
            center: pos,
            radius_pt,
            on_surface,
            local_point,
            stamp,
        });
    }
}

/// UV at a ray hit: authored corner UVs when present, else the
/// same box projection the renderer/exporter fall back to.
fn hit_uv(mesh: &EditMesh, hit: &forge_core::SculptHit) -> [f32; 2] {
    let Some(face) = mesh.faces.get(hit.face as usize) else {
        return [0.5, 0.5];
    };
    if face.len() < 3 {
        return [0.5, 0.5];
    }
    // Fan triangle containing the hit, barycentric weights.
    for i in 1..face.len() - 1 {
        let indices = [face[0], face[i], face[i + 1]];
        let points = indices.map(|index| mesh.vertices[index as usize]);
        let Some(weights) = barycentric(hit.point, points) else {
            continue;
        };
        if weights.iter().all(|weight| *weight >= -0.001) {
            let corners = [0, i, i + 1];
            let mut uv = [0.0, 0.0];
            for (corner, weight) in corners.into_iter().zip(weights) {
                let corner_uv = if mesh.uv_corners.is_empty() {
                    forge_core::box_uv(mesh.vertices[face[corner] as usize], hit.normal)
                } else {
                    mesh.uv_corner(hit.face as usize, corner)
                        .unwrap_or_else(|| {
                            forge_core::box_uv(mesh.vertices[face[corner] as usize], hit.normal)
                        })
                };
                uv[0] += corner_uv[0] * weight;
                uv[1] += corner_uv[1] * weight;
            }
            return uv;
        }
    }
    forge_core::box_uv(hit.point, hit.normal)
}

fn barycentric(point: Vec3, triangle: [Vec3; 3]) -> Option<[f32; 3]> {
    let [a, b, c] = triangle;
    let v0 = b - a;
    let v1 = c - a;
    let v2 = point - a;
    let d00 = v0.dot(v0);
    let d01 = v0.dot(v1);
    let d11 = v1.dot(v1);
    let d20 = v2.dot(v0);
    let d21 = v2.dot(v1);
    let denominator = d00 * d11 - d01 * d01;
    if denominator.abs() < 1e-12 {
        return None;
    }
    let v = (d11 * d20 - d01 * d21) / denominator;
    let w = (d00 * d21 - d01 * d20) / denominator;
    Some([1.0 - v - w, v, w])
}

// -- import panel ------------------------------------------------

pub(crate) fn import_panel(ctx: &egui::Context, editor: &mut Editor) {
    if !editor.phase7.import_open {
        return;
    }
    let screen = ctx.content_rect();
    let response = egui::Area::new(egui::Id::unique("ainforge_import"))
        .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            floating_frame().show(ui, |ui| {
                ui.set_width(540.0);
                panel_title(
                    ui,
                    match editor.phase7.import_mode {
                        ImportMode::Import => "Import into Scene",
                        ImportMode::Append => "Append into Scene",
                    },
                );
                ui.horizontal(|ui| {
                    let half = (ui.available_width() - 8.0) / 2.0;
                    for mode in [ImportMode::Import, ImportMode::Append] {
                        if button(
                            ui,
                            mode.label(),
                            half,
                            true,
                            editor.phase7.import_mode == mode,
                        )
                        .clicked()
                            && editor.phase7.import_mode != mode
                        {
                            editor.phase7.import_mode = mode;
                            editor.refresh_import_files(false);
                        }
                    }
                });
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(match editor.phase7.import_mode {
                        ImportMode::Import => {
                            "GLB/OBJ nodes, materials, skins, morphs, and sampled animation append into this scene. OBJ uses a same-name .mtl beside it when present."
                        }
                        ImportMode::Append => {
                            ".aforge, GLB, and OBJ append into this scene with fresh IDs. One undo step removes the whole append."
                        }
                    })
                    .size(12.5)
                    .color(MUTED),
                );
                ui.add_space(8.0);
                if button(
                    ui,
                    "Choose file…",
                    ui.available_width(),
                    editor.phase7.picker_waiting.is_none(),
                    true,
                )
                .clicked()
                {
                    editor.open_system_picker(crate::picker::PickerKind::Model);
                }
                ui.add_space(6.0);
                if button(ui, "Refresh file list", ui.available_width(), true, false).clicked() {
                    editor.refresh_import_files(true);
                }
                ui.add_space(6.0);
                let files = editor.phase7.import_files.clone();
                egui::ScrollArea::vertical()
                    .max_height(280.0)
                    .show(ui, |ui| {
                        if files.is_empty() {
                            ui.label(
                                egui::RichText::new(
                                    "No files in the app folder. Tap Choose file above to pick from Downloads or anywhere.",
                                )
                                .color(MUTED),
                            );
                        }
                        for path in &files {
                            let label = match (path.parent().and_then(|p| p.file_name()), path.file_name()) {
                                (Some(parent), Some(name)) => format!(
                                    "{}/{}",
                                    parent.to_string_lossy(),
                                    name.to_string_lossy()
                                ),
                                _ => path.display().to_string(),
                            };
                            if button(
                                ui,
                                &truncate(&label, 52),
                                ui.available_width(),
                                true,
                                false,
                            )
                            .clicked()
                            {
                                editor.import_file_path(path.clone());
                            }
                            ui.add_space(4.0);
                        }
                    });
                ui.add_space(8.0);
                ui.label(egui::RichText::new("Typed path").color(MUTED).size(13.0));
                ui.add_sized(
                    [ui.available_width(), 48.0],
                    egui::TextEdit::singleline(&mut editor.phase7.import_path)
                        .hint_text("Desktop/app-folder path, e.g. imports/model.glb"),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let half = (ui.available_width() - 8.0) / 2.0;
                    if button(ui, "Close", half, true, false).clicked() {
                        editor.phase7.import_open = false;
                    }
                    if button(
                        ui,
                        match editor.phase7.import_mode {
                            ImportMode::Import => "Import path",
                            ImportMode::Append => "Append path",
                        },
                        half,
                        true,
                        true,
                    )
                    .clicked()
                    {
                        let path = editor.phase7.import_path.trim().to_string();
                        if path.is_empty() {
                            editor.status = "Type a file path first".into();
                        } else {
                            editor.import_file_path(PathBuf::from(path));
                        }
                    }
                });
            });
        });
    editor.floating_rects.push(screen);
    editor.floating_rects.push(response.response.rect);
}

// -- asset / UV dock panels --------------------------------------

pub(crate) fn assets_panel(ui: &mut egui::Ui, editor: &mut Editor) {
    right_panel_slot(ui, "ainforge_assets", |ui| {
        panel_title(ui, "Asset Library");
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.label(
                egui::RichText::new(
                    "Local library in app storage. Character/Prop saves the selected subtree (plus its bound armature/meshes). Material saves flat fields only.",
                )
                .size(12.5)
                .color(MUTED),
            );
            ui.add_space(6.0);
            if button(ui, "Reload Library", ui.available_width(), true, false).clicked() {
                editor.load_asset_library();
            }
            if !editor.phase7.asset_status.is_empty() {
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(&editor.phase7.asset_status)
                        .size(13.0)
                        .color(TEXT),
                );
            }
            ui.add_space(10.0);
            ui.label(egui::RichText::new("Asset name").color(MUTED).size(13.0));
            ui.add_sized(
                [ui.available_width(), 48.0],
                egui::TextEdit::singleline(&mut editor.phase7.asset_name)
                    .hint_text("Blank = selected object / material name"),
            );
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new("Tags (comma separated)")
                    .color(MUTED)
                    .size(13.0),
            );
            ui.add_sized(
                [ui.available_width(), 48.0],
                egui::TextEdit::singleline(&mut editor.phase7.asset_tags)
                    .hint_text("hero, medieval"),
            );
            ui.add_space(6.0);
            ui.label(egui::RichText::new("Description").color(MUTED).size(13.0));
            ui.add_sized(
                [ui.available_width(), 72.0],
                egui::TextEdit::multiline(&mut editor.phase7.asset_description),
            );
            ui.add_space(8.0);
            let selected = editor.scene.selected.is_some();
            ui.horizontal(|ui| {
                let third = (ui.available_width() - 16.0) / 3.0;
                if button(ui, "Character", third, selected, false).clicked() {
                    if selected {
                        editor.save_selected_asset(AssetKind::Character);
                    } else {
                        editor.phase7.asset_status = "Select an object first".into();
                    }
                }
                if button(ui, "Prop", third, selected, false).clicked() {
                    if selected {
                        editor.save_selected_asset(AssetKind::Prop);
                    } else {
                        editor.phase7.asset_status = "Select an object first".into();
                    }
                }
                if button(ui, "Material", third, true, false).clicked() {
                    editor.save_material_asset();
                }
            });
            ui.add_space(12.0);
            ui.separator();
            ui.add_space(10.0);
            ui.label(egui::RichText::new("Search").color(MUTED).size(13.0));
            ui.add_sized(
                [ui.available_width(), 48.0],
                egui::TextEdit::singleline(&mut editor.phase7.asset_search)
                    .hint_text("Name, tag, or description"),
            );
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let quarter = (ui.available_width() - 24.0) / 4.0;
                if button(
                    ui,
                    "All",
                    quarter,
                    true,
                    editor.phase7.asset_kind_filter.is_none(),
                )
                .clicked()
                {
                    editor.phase7.asset_kind_filter = None;
                }
                for kind in AssetKind::ALL {
                    if button(
                        ui,
                        kind.label(),
                        quarter,
                        true,
                        editor.phase7.asset_kind_filter == Some(kind),
                    )
                    .clicked()
                    {
                        editor.phase7.asset_kind_filter = Some(kind);
                    }
                }
            });
            ui.add_space(10.0);
            let entries: Vec<_> = editor
                .phase7
                .asset_library
                .search(
                    &editor.phase7.asset_search.clone(),
                    editor.phase7.asset_kind_filter,
                )
                .into_iter()
                .cloned()
                .collect();
            if entries.is_empty() {
                ui.label(egui::RichText::new("No assets match").color(MUTED));
            }
            for entry in entries {
                let active = editor.phase7.asset_selected == Some(entry.id);
                if button(
                    ui,
                    &format!("{} · {}", truncate(&entry.name, 22), entry.kind.label()),
                    ui.available_width(),
                    true,
                    active,
                )
                .clicked()
                {
                    editor.phase7.asset_selected = Some(entry.id);
                    editor.phase7.asset_name = entry.name.clone();
                    editor.phase7.asset_tags = entry.tags.join(", ");
                    editor.phase7.asset_description = entry.description.clone();
                }
                if !entry.tags.is_empty() {
                    ui.label(
                        egui::RichText::new(entry.tags.join(" · "))
                            .size(12.0)
                            .color(MUTED),
                    );
                }
                if !entry.description.trim().is_empty() {
                    ui.label(
                        egui::RichText::new(truncate(&entry.description, 90))
                            .size(12.5)
                            .color(MUTED),
                    );
                }
                ui.horizontal(|ui| {
                    let half = (ui.available_width() - 8.0) / 2.0;
                    if button(ui, "Insert", half, true, false).clicked() {
                        editor.insert_asset(entry.id);
                    }
                    if button(ui, "Delete", half, true, false).clicked() {
                        let library_before = editor.phase7.asset_library.clone();
                        if editor.phase7.asset_library.remove(entry.id) {
                            if editor.phase7.asset_selected == Some(entry.id) {
                                editor.phase7.asset_selected = None;
                            }
                            if editor.save_asset_library() {
                                editor.phase7.asset_status =
                                    format!("Deleted asset {}", entry.name);
                            } else {
                                editor.phase7.asset_library = library_before;
                            }
                        }
                    }
                });
                ui.add_space(10.0);
            }
            if let Some(id) = editor.phase7.asset_selected {
                if editor.phase7.asset_library.get(id).is_some()
                    && button(ui, "Save name / tags / description", ui.available_width(), true, false)
                        .clicked()
                {
                    let name = editor.phase7.asset_name.clone();
                    let tags = editor.asset_tags_from_field();
                    let description = editor.phase7.asset_description.clone();
                    let library_before = editor.phase7.asset_library.clone();
                    let result = editor
                        .phase7
                        .asset_library
                        .rename(id, &name)
                        .and_then(|()| editor.phase7.asset_library.set_tags(id, &tags))
                        .and_then(|()| {
                            if description.chars().count() > 512 {
                                Err("asset description exceeds 512 characters".to_string())
                            } else if let Some(entry) = editor
                                .phase7
                                .asset_library
                                .entries
                                .iter_mut()
                                .find(|entry| entry.id == id)
                            {
                                entry.description = description.trim().to_string();
                                Ok(())
                            } else {
                                Err("no such asset".to_string())
                            }
                        });
                    match result {
                        Ok(()) => {
                            if editor.save_asset_library() {
                                editor.phase7.asset_status = "Asset info saved".into();
                            } else {
                                editor.phase7.asset_library = library_before;
                            }
                        }
                        Err(error) => {
                            editor.phase7.asset_library = library_before;
                            editor.phase7.asset_status = error;
                        }
                    }
                }
            }
        });
    });
}

pub(crate) fn uv_panel(ui: &mut egui::Ui, editor: &mut Editor) {
    right_panel_slot(ui, "ainforge_uv", |ui| {
        panel_title(ui, "UV");
        egui::ScrollArea::vertical().show(ui, |ui| {
            let Some(id) = editor.selected_geometry() else {
                ui.label(
                    egui::RichText::new("Select a mesh, curve, or text object to unwrap.")
                        .color(MUTED),
                );
                return;
            };
            let (name, has_uv, seams, faces) = editor
                .scene
                .get(id)
                .map(|object| {
                    (
                        object.name.clone(),
                        object.uv_map.is_some(),
                        object.uv_seams.len(),
                        // Read in place: this runs every frame, and
                        // `base_mesh` copies the whole mesh.
                        object.edited_mesh.as_ref().map_or_else(
                            || object.base_mesh().map_or(0, |mesh| mesh.faces.len()),
                            |mesh| mesh.faces.len(),
                        ),
                    )
                })
                .unwrap_or_default();
            ui.label(
                egui::RichText::new(format!("{} · {faces} faces", truncate(&name, 24)))
                    .size(15.0)
                    .strong()
                    .color(TEXT),
            );
            ui.label(
                egui::RichText::new(if has_uv {
                    format!("Authored UV map · {seams} seam edges")
                } else {
                    format!("Box-projected UVs · {seams} seam edges")
                })
                .size(12.5)
                .color(MUTED),
            );
            if !editor.phase7.uv_status.is_empty() {
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(&editor.phase7.uv_status)
                        .size(13.0)
                        .color(TEXT),
                );
            }
            ui.add_space(10.0);
            let mut angle = editor.phase7.uv_angle;
            if labeled_slider(ui, "Smart angle (degrees)", &mut angle, 1.0..=180.0) {
                editor.phase7.uv_angle = angle;
            }
            ui.add_space(6.0);
            if button(ui, "Smart Unwrap", ui.available_width(), true, false).clicked() {
                editor.uv_smart_unwrap();
            }
            ui.add_space(6.0);
            if button(ui, "Unwrap with Seams", ui.available_width(), true, false).clicked() {
                editor.uv_unwrap_seams();
            }
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let half = (ui.available_width() - 8.0) / 2.0;
                if button(ui, "Mark Seams", half, true, false).clicked() {
                    editor.uv_mark_selected_seams(true);
                }
                if button(ui, "Unmark Seams", half, true, false).clicked() {
                    editor.uv_mark_selected_seams(false);
                }
            });
            ui.label(
                egui::RichText::new("Mark/unmark uses Edit mode Edge selection.")
                    .size(12.0)
                    .color(MUTED),
            );
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let half = (ui.available_width() - 8.0) / 2.0;
                if button(ui, "Clear Seams", half, seams > 0, false).clicked() && seams > 0 {
                    editor.commit_pending_edits();
                    editor.mutate("Clear UV seams", |scene| {
                        if let Some(object) = scene.get_mut(id) {
                            object.uv_seams.clear();
                        }
                    });
                    editor.phase7.uv_status = "Seams cleared".into();
                }
                if button(ui, "Clear UV Map", half, has_uv, false).clicked() && has_uv {
                    editor.commit_pending_edits();
                    editor.mutate("Clear UV map", |scene| {
                        if let Some(object) = scene.get_mut(id) {
                            object.uv_map = None;
                        }
                    });
                    editor.phase7.uv_status = "UV map cleared — box projection again".into();
                }
            });
            ui.add_space(6.0);
            if button(
                ui,
                if editor.phase7.uv_overlay {
                    "UV view: On"
                } else {
                    "UV view: Off"
                },
                ui.available_width(),
                true,
                editor.phase7.uv_overlay,
            )
            .clicked()
            {
                editor.phase7.uv_overlay = !editor.phase7.uv_overlay;
            }
            if editor.phase7.uv_overlay {
                ui.add_space(10.0);
                draw_uv_view(ui, editor, id);
            }
        });
    });
}

fn draw_uv_view(ui: &mut egui::Ui, editor: &Editor, id: ObjectId) {
    let side = ui.available_width().min(320.0);
    let (rect, _) = ui.allocate_exact_size(vec2(side, side), Sense::hover());
    let painter = ui.painter().with_clip_rect(rect);
    painter.rect_filled(rect, egui::CornerRadius::same(RADIUS_CONTROL), PANEL);
    painter.rect_stroke(
        rect,
        egui::CornerRadius::same(RADIUS_CONTROL),
        Stroke::new(1.0, LINE),
        StrokeKind::Inside,
    );
    for step in 1..4 {
        let t = step as f32 / 4.0;
        painter.line_segment(
            [
                pos2(rect.left() + rect.width() * t, rect.top()),
                pos2(rect.left() + rect.width() * t, rect.bottom()),
            ],
            Stroke::new(1.0, LINE.gamma_multiply(0.55)),
        );
        painter.line_segment(
            [
                pos2(rect.left(), rect.top() + rect.height() * t),
                pos2(rect.right(), rect.top() + rect.height() * t),
            ],
            Stroke::new(1.0, LINE.gamma_multiply(0.55)),
        );
    }
    let Some(object) = editor.scene.get(id) else {
        return;
    };
    let Some(mesh) = object.base_mesh() else {
        return;
    };
    let map = |uv: [f32; 2]| {
        pos2(
            rect.left() + uv[0].clamp(0.0, 1.0) * rect.width(),
            rect.top() + uv[1].clamp(0.0, 1.0) * rect.height(),
        )
    };
    if let Some(uv_map) = &object.uv_map {
        for face in &uv_map.corners {
            for i in 0..face.len() {
                painter.line_segment(
                    [map(face[i]), map(face[(i + 1) % face.len()])],
                    Stroke::new(1.2, ORANGE.gamma_multiply(0.85)),
                );
            }
        }
    } else {
        for (face_index, face) in mesh.faces.iter().enumerate() {
            let normal = mesh.face_normal(face_index);
            let uvs: Vec<[f32; 2]> = face
                .iter()
                .map(|vertex| forge_core::box_uv(mesh.vertices[*vertex as usize], normal))
                .collect();
            for i in 0..uvs.len() {
                painter.line_segment(
                    [map(uvs[i]), map(uvs[(i + 1) % uvs.len()])],
                    Stroke::new(1.0, MUTED.gamma_multiply(0.7)),
                );
            }
        }
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "Box UVs — Smart Unwrap to author a map",
            FontId::proportional(13.0),
            MUTED,
        );
    }
}

// -- paint strip / rail / cursor ---------------------------------

pub(crate) fn paint_strip(ui: &mut egui::Ui, editor: &mut Editor) {
    ui.label(
        egui::RichText::new(editor.phase7.paint_kind.label())
            .size(14.5)
            .strong()
            .color(TEXT),
    );
    ui.add_space(8.0);
    ui.label(egui::RichText::new("Size").size(13.5).color(MUTED));
    ui.add_sized(
        [132.0, 48.0],
        egui::Slider::new(&mut editor.phase7.paint_radius, 0.05..=2.0).show_value(false),
    );
    ui.label(
        egui::RichText::new(format!("{:.2}", editor.phase7.paint_radius))
            .size(13.5)
            .color(TEXT),
    );
    ui.add_space(6.0);
    ui.label(egui::RichText::new("Strength").size(13.5).color(MUTED));
    ui.add_sized(
        [132.0, 48.0],
        egui::Slider::new(&mut editor.phase7.paint_strength, 0.01..=1.0).show_value(false),
    );
    ui.label(
        egui::RichText::new(format!("{:.2}", editor.phase7.paint_strength))
            .size(13.5)
            .color(TEXT),
    );
    ui.add_space(8.0);
    if editor.phase7.paint_kind == PaintKind::Weight {
        for mode in WeightPaintMode::ALL {
            if button(
                ui,
                mode.label(),
                88.0,
                true,
                editor.phase7.weight_mode == mode,
            )
            .clicked()
            {
                editor.phase7.weight_mode = mode;
                editor.status = format!("Weight paint: {}", mode.label());
            }
            ui.add_space(2.0);
        }
    } else {
        ui.label(egui::RichText::new("Color").size(13.5).color(MUTED));
        ui.color_edit_button_rgba_unmultiplied(&mut editor.phase7.paint_color);
        ui.add_space(6.0);
        for falloff in PaintFalloff::ALL {
            if button(
                ui,
                falloff.label(),
                92.0,
                true,
                editor.phase7.paint_falloff == falloff,
            )
            .clicked()
            {
                editor.phase7.paint_falloff = falloff;
            }
            ui.add_space(2.0);
        }
    }
    ui.add_space(6.0);
    ui.separator();
    ui.add_space(6.0);
    ui.label(egui::RichText::new("Sym").size(13.5).color(MUTED));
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
        }
        ui.add_space(2.0);
    }
}

pub(crate) fn paint_rail(ui: &mut egui::Ui, editor: &mut Editor) {
    rail_section(ui, "Paint");
    ui.add_space(8.0);
    for (kind, icon) in [
        (PaintKind::Vertex, Icon::BrushDraw),
        (PaintKind::Texture, Icon::Mat),
        (PaintKind::Weight, Icon::Bone),
    ] {
        if rail_tile_row(ui, kind.label(), icon, editor.phase7.paint_kind == kind).clicked() {
            editor.paint_release();
            editor.phase7.paint_kind = kind;
            if kind == PaintKind::Weight {
                editor.weight_overlay = true;
                editor.revision += 1;
                editor.status =
                    "Weight paint — bound mesh + selected bone group; blue 0, red 1".into();
            } else if kind == PaintKind::Texture {
                editor.status =
                    "Texture paint — hit face material; stroke stays on it, dabs clip at UV/canvas edges".into();
            } else {
                editor.status = "Vertex paint — colors multiply the material base".into();
            }
        }
        ui.add_space(8.0);
    }
    ui.add_space(4.0);
}

pub(crate) fn draw_paint_cursor(ui: &egui::Ui, editor: &mut Editor) {
    if editor.mode != Mode::Paint {
        return;
    }
    if let Some(pos) = ui.input(|input| input.pointer.hover_pos()) {
        if editor.viewport_rect.contains(pos) && !editor.over_floating_panel(pos) {
            editor.update_paint_cursor(pos);
        }
    }
    let Some(cursor) = editor.phase7.paint_cursor else {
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
    painter.circle_stroke(
        cursor.center,
        cursor.radius_pt * 0.5,
        Stroke::new(1.0, color.gamma_multiply(0.45)),
    );
}

// -- constraints (Props) -----------------------------------------

fn default_constraint(kind: &str) -> ObjectConstraint {
    let constraint = match kind {
        "Copy Location" => Constraint::CopyLocation {
            target: Vec3::ZERO,
            offset: Vec3::ZERO,
            axes: AxisMask::ALL,
            influence: 1.0,
        },
        "Copy Rotation" => Constraint::CopyRotation {
            target_deg: Vec3::ZERO,
            axes: AxisMask::ALL,
            influence: 1.0,
        },
        "Limit Location" => Constraint::LimitLocation {
            min: Vec3::splat(-2.0),
            max: Vec3::splat(2.0),
            axes: AxisMask::ALL,
            influence: 1.0,
        },
        "Limit Rotation" => Constraint::LimitRotation {
            min_deg: Vec3::splat(-45.0),
            max_deg: Vec3::splat(45.0),
            axes: AxisMask::ALL,
            influence: 1.0,
        },
        _ => Constraint::TrackTo {
            target: Vec3::ZERO,
            track: TrackAxis::NegZ,
            up: TrackAxis::Z,
            influence: 1.0,
        },
    };
    ObjectConstraint::new(None, constraint)
}

fn constraint_axes(constraint: &Constraint) -> Option<AxisMask> {
    match constraint {
        Constraint::CopyLocation { axes, .. }
        | Constraint::CopyRotation { axes, .. }
        | Constraint::LimitLocation { axes, .. }
        | Constraint::LimitRotation { axes, .. } => Some(*axes),
        Constraint::TrackTo { .. } => None,
    }
}

fn set_constraint_axes(constraint: &mut Constraint, axes: AxisMask) {
    match constraint {
        Constraint::CopyLocation { axes: slot, .. }
        | Constraint::CopyRotation { axes: slot, .. }
        | Constraint::LimitLocation { axes: slot, .. }
        | Constraint::LimitRotation { axes: slot, .. } => *slot = axes,
        Constraint::TrackTo { .. } => {}
    }
}

fn set_constraint_influence(constraint: &mut Constraint, influence: f32) {
    match constraint {
        Constraint::CopyLocation {
            influence: slot, ..
        }
        | Constraint::CopyRotation {
            influence: slot, ..
        }
        | Constraint::LimitLocation {
            influence: slot, ..
        }
        | Constraint::LimitRotation {
            influence: slot, ..
        }
        | Constraint::TrackTo {
            influence: slot, ..
        } => *slot = influence.clamp(0.0, 1.0),
    }
}

pub(crate) fn constraints_section(ui: &mut egui::Ui, editor: &mut Editor, id: ObjectId) {
    ui.add_space(12.0);
    ui.separator();
    ui.add_space(10.0);
    panel_title(ui, "Constraints");
    let constraints = editor
        .scene
        .get(id)
        .map(|object| object.constraints.clone())
        .unwrap_or_default();
    ui.label(
        egui::RichText::new(format!(
            "{} / {MAX_CONSTRAINTS} · applied in order in world space; shear is dropped",
            constraints.len()
        ))
        .size(12.0)
        .color(MUTED),
    );
    ui.add_space(6.0);
    let kinds = [
        "Copy Location",
        "Copy Rotation",
        "Limit Location",
        "Limit Rotation",
        "Track To",
    ];
    for row in kinds.chunks(2) {
        ui.horizontal(|ui| {
            let width = (ui.available_width() - 8.0) / 2.0;
            for kind in row {
                let enabled = constraints.len() < MAX_CONSTRAINTS;
                if button(ui, &format!("+ {kind}"), width, enabled, false).clicked() && enabled {
                    editor.commit_pending_edits();
                    editor.mutate(&format!("Add {kind} constraint"), |scene| {
                        if let Some(object) = scene.get_mut(id) {
                            object.constraints.push(default_constraint(kind));
                        }
                    });
                    editor.status = format!("{kind} constraint added");
                }
            }
        });
        ui.add_space(4.0);
    }

    let interacting = ui.input(|input| input.pointer.any_down())
        || ui.ctx().memory(|memory| memory.focused().is_some());
    editor.commit_pending_when_idle(interacting);
    let frame_before = if interacting || editor.pending_edit.is_some() {
        Some(editor.scene.clone())
    } else {
        None
    };
    for (index, entry) in constraints.iter().enumerate() {
        ui.add_space(8.0);
        ui.label(
            egui::RichText::new(format!("{}. {}", index + 1, entry.label()))
                .size(14.5)
                .strong()
                .color(TEXT),
        );
        if entry.needs_target() {
            let target_name = entry
                .target
                .and_then(|target| editor.scene.get(target))
                .map(|object| object.name.clone())
                .unwrap_or_else(|| "None".into());
            let picker_open = editor.phase7.constraint_picker == Some((id, index));
            if button(
                ui,
                &format!("Target: {}", truncate(&target_name, 18)),
                ui.available_width(),
                true,
                picker_open,
            )
            .clicked()
            {
                editor.phase7.constraint_picker =
                    if picker_open { None } else { Some((id, index)) };
            }
            if picker_open {
                let mut options: Vec<(Option<ObjectId>, String)> = vec![(None, "None".into())];
                for candidate in editor.scene.objects() {
                    if candidate.id != id {
                        options.push((Some(candidate.id), candidate.name.clone()));
                    }
                }
                for (value, label) in options {
                    if button(
                        ui,
                        &truncate(&label, 24),
                        ui.available_width(),
                        true,
                        value == entry.target,
                    )
                    .clicked()
                    {
                        editor.phase7.constraint_picker = None;
                        editor.commit_pending_edits();
                        editor.mutate("Constraint target", |scene| {
                            if let Some(constraint) = scene
                                .get_mut(id)
                                .and_then(|object| object.constraints.get_mut(index))
                            {
                                constraint.target = value;
                            }
                        });
                    }
                    ui.add_space(2.0);
                }
            }
        }
        // Influence + axes use the pending snapshot pattern.
        let mut influence = entry.constraint.influence();
        if labeled_slider(ui, "Influence", &mut influence, 0.0..=1.0) {
            if let Some(constraint) = editor
                .scene
                .get_mut(id)
                .and_then(|object| object.constraints.get_mut(index))
            {
                set_constraint_influence(&mut constraint.constraint, influence);
            }
            editor.note_pending_change("Edit constraint", &frame_before);
        }
        if let Some(mut axes) = constraint_axes(&entry.constraint) {
            ui.horizontal(|ui| {
                let third = (ui.available_width() - 16.0) / 3.0;
                for (axis, label) in ["X", "Y", "Z"].into_iter().enumerate() {
                    let active = axes.get(axis);
                    if button(ui, label, third, true, active).clicked() {
                        match axis {
                            0 => axes.x = !active,
                            1 => axes.y = !active,
                            _ => axes.z = !active,
                        }
                        editor.commit_pending_edits();
                        editor.mutate("Constraint axes", |scene| {
                            if let Some(constraint) = scene
                                .get_mut(id)
                                .and_then(|object| object.constraints.get_mut(index))
                            {
                                set_constraint_axes(&mut constraint.constraint, axes);
                            }
                        });
                    }
                }
            });
        }
        // Numeric fields per kind.
        match entry.constraint {
            Constraint::CopyLocation { offset, .. } => {
                let mut shown = offset;
                if vec3_drag_row(ui, "Offset", &mut shown, 0.05) {
                    if let Some(Constraint::CopyLocation { offset: slot, .. }) = editor
                        .scene
                        .get_mut(id)
                        .and_then(|object| object.constraints.get_mut(index))
                        .map(|entry| &mut entry.constraint)
                    {
                        *slot = shown;
                    }
                    editor.note_pending_change("Edit constraint", &frame_before);
                }
            }
            Constraint::LimitLocation { min, max, .. } => {
                let (mut shown_min, mut shown_max) = (min, max);
                let changed = vec3_drag_row(ui, "Min", &mut shown_min, 0.05)
                    | vec3_drag_row(ui, "Max", &mut shown_max, 0.05);
                if changed {
                    if shown_min.x <= shown_max.x
                        && shown_min.y <= shown_max.y
                        && shown_min.z <= shown_max.z
                    {
                        if let Some(Constraint::LimitLocation {
                            min: min_slot,
                            max: max_slot,
                            ..
                        }) = editor
                            .scene
                            .get_mut(id)
                            .and_then(|object| object.constraints.get_mut(index))
                            .map(|entry| &mut entry.constraint)
                        {
                            *min_slot = shown_min;
                            *max_slot = shown_max;
                        }
                        editor.note_pending_change("Edit constraint", &frame_before);
                    } else {
                        editor.status = "Limit min must stay below max on every axis".into();
                    }
                }
            }
            Constraint::LimitRotation {
                min_deg, max_deg, ..
            } => {
                let (mut shown_min, mut shown_max) = (min_deg, max_deg);
                let changed = vec3_drag_row(ui, "Min°", &mut shown_min, 0.5)
                    | vec3_drag_row(ui, "Max°", &mut shown_max, 0.5);
                if changed {
                    let valid = (0..3).all(|axis| {
                        shown_min[axis] >= -180.0
                            && shown_max[axis] <= 180.0
                            && shown_min[axis] <= shown_max[axis]
                    });
                    if valid {
                        if let Some(Constraint::LimitRotation {
                            min_deg: min_slot,
                            max_deg: max_slot,
                            ..
                        }) = editor
                            .scene
                            .get_mut(id)
                            .and_then(|object| object.constraints.get_mut(index))
                            .map(|entry| &mut entry.constraint)
                        {
                            *min_slot = shown_min;
                            *max_slot = shown_max;
                        }
                        editor.note_pending_change("Edit constraint", &frame_before);
                    } else {
                        editor.status =
                            "Limit rotation bounds must stay within -180..180 and min below max"
                                .into();
                    }
                }
            }
            Constraint::TrackTo { track, up, .. } => {
                ui.horizontal(|ui| {
                    let half = (ui.available_width() - 8.0) / 2.0;
                    if button(ui, &format!("Track: {}", track.label()), half, true, false).clicked()
                    {
                        let next = next_track_axis(track, up);
                        editor.commit_pending_edits();
                        editor.mutate("Constraint track axis", |scene| {
                            if let Some(Constraint::TrackTo { track: slot, .. }) = scene
                                .get_mut(id)
                                .and_then(|object| object.constraints.get_mut(index))
                                .map(|entry| &mut entry.constraint)
                            {
                                *slot = next;
                            }
                        });
                    }
                    if button(ui, &format!("Up: {}", up.label()), half, true, false).clicked() {
                        let next = next_track_axis(up, track);
                        editor.commit_pending_edits();
                        editor.mutate("Constraint up axis", |scene| {
                            if let Some(Constraint::TrackTo { up: slot, .. }) = scene
                                .get_mut(id)
                                .and_then(|object| object.constraints.get_mut(index))
                                .map(|entry| &mut entry.constraint)
                            {
                                *slot = next;
                            }
                        });
                    }
                });
            }
            Constraint::CopyRotation { .. } => {}
        }
        ui.horizontal(|ui| {
            let third = (ui.available_width() - 16.0) / 3.0;
            if button(ui, "Up", third, index > 0, false).clicked() && index > 0 {
                editor.commit_pending_edits();
                editor.mutate("Move constraint", |scene| {
                    if let Some(object) = scene.get_mut(id) {
                        object.constraints.swap(index, index - 1);
                    }
                });
            }
            if button(ui, "Down", third, index + 1 < constraints.len(), false).clicked()
                && index + 1 < constraints.len()
            {
                editor.commit_pending_edits();
                editor.mutate("Move constraint", |scene| {
                    if let Some(object) = scene.get_mut(id) {
                        object.constraints.swap(index, index + 1);
                    }
                });
            }
            if button(ui, "Remove", third, true, false).clicked() {
                editor.commit_pending_edits();
                editor.phase7.constraint_picker = None;
                editor.mutate("Remove constraint", |scene| {
                    if let Some(object) = scene.get_mut(id) {
                        if index < object.constraints.len() {
                            object.constraints.remove(index);
                        }
                    }
                });
            }
        });
    }
}

fn next_track_axis(current: TrackAxis, other: TrackAxis) -> TrackAxis {
    let index = TrackAxis::ALL
        .iter()
        .position(|axis| *axis == current)
        .unwrap_or(0);
    for step in 1..=TrackAxis::ALL.len() {
        let candidate = TrackAxis::ALL[(index + step) % TrackAxis::ALL.len()];
        if candidate.index() != other.index() {
            return candidate;
        }
    }
    current
}

fn vec3_drag_row(ui: &mut egui::Ui, label: &str, values: &mut Vec3, speed: f32) -> bool {
    let mut changed = false;
    ui.label(egui::RichText::new(label).color(MUTED).size(13.0));
    for axis in 0..3 {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(AXIS_NAMES[axis])
                    .strong()
                    .color(AXIS_COLORS[axis]),
            );
            let range = wide_range(values[axis], 1000.0);
            changed |= ui
                .add_sized(
                    [168.0, 48.0],
                    egui::DragValue::new(&mut values[axis])
                        .speed(speed)
                        .fixed_decimals(2)
                        .range(range),
                )
                .changed();
        });
    }
    changed
}

// -- bone IK (Rig panel) -----------------------------------------

pub(crate) fn ik_section(
    ui: &mut egui::Ui,
    editor: &mut Editor,
    armature_id: ObjectId,
    bone_id: BoneId,
    frame_before: &Option<Scene>,
) {
    let Some(bone) = editor
        .scene
        .get(armature_id)
        .and_then(|object| object.armature.as_ref())
        .and_then(|armature| armature.bone(bone_id))
        .cloned()
    else {
        return;
    };
    ui.add_space(10.0);
    panel_title(ui, "Two-Bone IK");
    if bone.parent.is_none() {
        ui.label(
            egui::RichText::new(
                "IK needs a parent bone: this bone and its parent are the two segments.",
            )
            .size(12.5)
            .color(MUTED),
        );
        return;
    }
    let enabled = bone.ik.is_some();
    if button(
        ui,
        if enabled { "IK: On" } else { "IK: Off" },
        ui.available_width(),
        true,
        enabled,
    )
    .clicked()
    {
        editor.commit_pending_edits();
        editor.mutate(if enabled { "Disable IK" } else { "Enable IK" }, |scene| {
            if let Some(bone) = scene
                .get_mut(armature_id)
                .and_then(|object| object.armature.as_mut())
                .and_then(|armature| armature.bone_mut(bone_id))
            {
                bone.ik = if enabled {
                    None
                } else {
                    Some(BoneIk::default())
                };
            }
        });
        editor.phase7.ik_picker_open = false;
        return;
    }
    let Some(ik) = bone.ik else {
        return;
    };
    let target_name = ik
        .target
        .and_then(|target| editor.scene.get(target))
        .map(|object| object.name.clone())
        .unwrap_or_else(|| "None".into());
    if button(
        ui,
        &format!("IK Target: {}", truncate(&target_name, 18)),
        ui.available_width(),
        true,
        editor.phase7.ik_picker_open,
    )
    .clicked()
    {
        editor.phase7.ik_picker_open = !editor.phase7.ik_picker_open;
    }
    if editor.phase7.ik_picker_open {
        let mut options: Vec<(Option<ObjectId>, String)> = vec![(None, "None".into())];
        for candidate in editor.scene.objects() {
            if candidate.id != armature_id {
                options.push((Some(candidate.id), candidate.name.clone()));
            }
        }
        for (value, label) in options {
            if button(
                ui,
                &truncate(&label, 24),
                ui.available_width(),
                true,
                value == ik.target,
            )
            .clicked()
            {
                editor.phase7.ik_picker_open = false;
                editor.commit_pending_edits();
                editor.mutate("IK target", |scene| {
                    if let Some(ik) = scene
                        .get_mut(armature_id)
                        .and_then(|object| object.armature.as_mut())
                        .and_then(|armature| armature.bone_mut(bone_id))
                        .and_then(|bone| bone.ik.as_mut())
                    {
                        ik.target = value;
                    }
                });
            }
            ui.add_space(2.0);
        }
    }
    let mut influence = ik.influence;
    if labeled_slider(ui, "IK influence", &mut influence, 0.0..=1.0) {
        if let Some(ik) = editor
            .scene
            .get_mut(armature_id)
            .and_then(|object| object.armature.as_mut())
            .and_then(|armature| armature.bone_mut(bone_id))
            .and_then(|bone| bone.ik.as_mut())
        {
            ik.influence = influence.clamp(0.0, 1.0);
        }
        editor.note_pending_change("Edit IK", frame_before);
    }
    if button(
        ui,
        if ik.stretch {
            "Stretch reach: On"
        } else {
            "Stretch reach: Off"
        },
        ui.available_width(),
        true,
        ik.stretch,
    )
    .clicked()
    {
        editor.commit_pending_edits();
        editor.mutate("IK stretch", |scene| {
            if let Some(ik) = scene
                .get_mut(armature_id)
                .and_then(|object| object.armature.as_mut())
                .and_then(|armature| armature.bone_mut(bone_id))
                .and_then(|bone| bone.ik.as_mut())
            {
                ik.stretch = !ik.stretch;
            }
        });
    }
    ui.label(
        egui::RichText::new(
            "Stretch only extends solver reach; pose is rotation-only, so bone lengths do not scale. Stacked IK chains are not composed.",
        )
        .size(12.0)
        .color(MUTED),
    );
}

// -- geometry node canvas ----------------------------------------
// Same interaction pattern as the material node editor: drag
// background to pan, header to move, tap output then input to
// connect, tap wire/input to disconnect, tap x to delete.

const GEO_NODE_W: f32 = 232.0;
const GEO_HEADER_H: f32 = 48.0;
const GEO_ROW_H: f32 = 48.0;
const GEO_ZOOM_MIN: f32 = 0.4;
const GEO_ZOOM_MAX: f32 = 2.0;

fn geo_param_rows(kind: &GeometryNodeKind) -> usize {
    match kind {
        GeometryNodeKind::ScatterSurface { .. } => 3,
        GeometryNodeKind::ArrayTransform { .. } => 10,
        GeometryNodeKind::Randomize { .. } => 5,
        _ => 0,
    }
}

fn geo_node_height(kind: &GeometryNodeKind) -> f32 {
    let rows = kind.inputs().len().max(kind.outputs().len());
    GEO_HEADER_H + (rows + geo_param_rows(kind)) as f32 * GEO_ROW_H + 8.0
}

fn geo_node_rect(
    pan: egui::Vec2,
    zoom: f32,
    canvas: Rect,
    pos: [f32; 2],
    kind: &GeometryNodeKind,
) -> Rect {
    let min = canvas.min + pan + vec2(pos[0], pos[1]) * zoom;
    Rect::from_min_size(min, vec2(GEO_NODE_W * zoom, geo_node_height(kind) * zoom))
}

fn geo_socket_pos(
    pan: egui::Vec2,
    zoom: f32,
    canvas: Rect,
    node_pos: [f32; 2],
    kind: &GeometryNodeKind,
    input: bool,
    index: usize,
) -> Pos2 {
    let rect = geo_node_rect(pan, zoom, canvas, node_pos, kind);
    let y = rect.top() + (GEO_HEADER_H + index as f32 * GEO_ROW_H + GEO_ROW_H * 0.5) * zoom;
    pos2(if input { rect.left() } else { rect.right() }, y)
}

fn geo_wire_points(from: Pos2, to: Pos2) -> Vec<Pos2> {
    let bend = ((to.x - from.x).abs() * 0.5).max(40.0);
    let c1 = pos2(from.x + bend, from.y);
    let c2 = pos2(to.x - bend, to.y);
    (0..=24)
        .map(|i| {
            let t = i as f32 / 24.0;
            let a = from.lerp(c1, t);
            let b = c1.lerp(c2, t);
            let c = c2.lerp(to, t);
            a.lerp(b, t).lerp(b.lerp(c, t), t)
        })
        .collect()
}

fn geo_point_segment_distance(point: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq < 0.01 {
        return (point - a).length();
    }
    let t = ((point - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    (point - (a + ab * t)).length()
}

fn geo_socket_color(socket_type: GeometrySocketType) -> Color32 {
    match socket_type {
        GeometrySocketType::Geometry => Color32::from_rgb(0x8A, 0xC8, 0xE8),
        GeometrySocketType::Points => Color32::from_rgb(0xE8, 0xC8, 0x6A),
        GeometrySocketType::Instances => Color32::from_rgb(0x9A, 0xE8, 0x8A),
    }
}

pub(crate) fn geometry_editor_overlay(ctx: &egui::Context, editor: &mut Editor) {
    if editor.phase7.geometry_editor.is_none() {
        return;
    }
    let screen = ctx.content_rect();
    editor.floating_rects.push(screen);
    let mut close = false;
    egui::Area::new(egui::Id::unique("ainforge_geometry_nodes"))
        .fixed_pos(screen.min)
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            let (full, _) = ui.allocate_exact_size(screen.size(), Sense::hover());
            let painter = ui.painter().with_clip_rect(full);
            painter.rect_filled(full, egui::CornerRadius::ZERO, BG);
            let top = Rect::from_min_size(full.min, vec2(full.width(), 64.0));
            painter.rect_filled(top, egui::CornerRadius::ZERO, PANEL);
            painter.hline(top.x_range(), top.bottom(), Stroke::new(1.0, LINE));
            let object_name = editor
                .phase7
                .geometry_editor
                .as_ref()
                .and_then(|state| editor.scene.get(state.object))
                .map(|object| object.name.clone())
                .unwrap_or_default();
            painter.text(
                pos2(top.left() + 16.0, top.center().y),
                Align2::LEFT_CENTER,
                format!("Geometry Nodes · {}", truncate(&object_name, 24)),
                FontId::proportional(17.0),
                TEXT,
            );
            let top_button = |ui: &mut egui::Ui, label: &str, right: f32, width: f32, active: bool| {
                let rect = Rect::from_min_size(
                    pos2(right - width, top.center().y - 24.0),
                    vec2(width, 48.0),
                );
                let response = ui.interact(
                    rect,
                    ui.scope_id().with(("geo_top", label)),
                    Sense::click(),
                );
                ui.painter().rect_filled(
                    rect,
                    egui::CornerRadius::same(RADIUS_CONTROL),
                    if response.is_pointer_button_down_on() {
                        ACTIVE_BG
                    } else if response.hovered() {
                        HOVER
                    } else {
                        PANEL_2
                    },
                );
                ui.painter().rect_stroke(
                    rect,
                    egui::CornerRadius::same(RADIUS_CONTROL),
                    Stroke::new(1.0, if active { ORANGE } else { LINE }),
                    StrokeKind::Inside,
                );
                ui.painter().text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    label,
                    FontId::proportional(14.5),
                    TEXT,
                );
                (rect, response)
            };
            let (_close_rect, close_response) =
                top_button(ui, "Close", top.right() - 12.0, 96.0, false);
            if close_response.clicked() {
                close = true;
            }
            let zoom = editor
                .phase7
                .geometry_editor
                .as_ref()
                .map(|state| state.zoom)
                .unwrap_or(1.0);
            let zoom_rect = Rect::from_min_size(
                pos2(top.right() - 96.0 - 12.0 - 168.0, top.center().y - 24.0),
                vec2(168.0, 48.0),
            );
            let zoom_label = format!("{}%", (zoom * 100.0).round() as i32);
            for (index, label) in ["−", zoom_label.as_str(), "+"].into_iter().enumerate() {
                let rect = Rect::from_min_size(
                    pos2(zoom_rect.left() + index as f32 * 56.0, zoom_rect.top()),
                    vec2(52.0, 48.0),
                );
                let response = ui.interact(
                    rect,
                    ui.scope_id().with(("geo_zoom", index)),
                    Sense::click(),
                );
                ui.painter().rect_filled(
                    rect,
                    egui::CornerRadius::same(RADIUS_CONTROL),
                    PANEL_2,
                );
                ui.painter().rect_stroke(
                    rect,
                    egui::CornerRadius::same(RADIUS_CONTROL),
                    Stroke::new(1.0, LINE),
                    StrokeKind::Inside,
                );
                ui.painter().text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    label,
                    FontId::proportional(15.0),
                    TEXT,
                );
                if response.clicked() && index != 1 {
                    if let Some(state) = &mut editor.phase7.geometry_editor {
                        let factor = if index == 0 { 0.8 } else { 1.25 };
                        state.zoom = (state.zoom * factor).clamp(GEO_ZOOM_MIN, GEO_ZOOM_MAX);
                    }
                }
            }
            let (show_add, show_presets) = editor
                .phase7
                .geometry_editor
                .as_ref()
                .map(|state| (state.show_add, state.show_presets))
                .unwrap_or((false, false));
            let (presets_rect, presets_response) =
                top_button(ui, "Presets", zoom_rect.left() - 8.0, 128.0, show_presets);
            if presets_response.clicked() {
                if let Some(state) = &mut editor.phase7.geometry_editor {
                    state.show_presets = !state.show_presets;
                    state.show_add = false;
                }
            }
            let (add_rect, add_response) =
                top_button(ui, "+ Add Node", presets_rect.left() - 8.0, 128.0, show_add);
            if add_response.clicked() {
                if let Some(state) = &mut editor.phase7.geometry_editor {
                    state.show_add = !state.show_add;
                    state.show_presets = false;
                }
            }
            let canvas = Rect::from_min_max(pos2(full.left(), top.bottom()), full.max);
            let error = editor
                .phase7
                .geometry_editor
                .as_ref()
                .and_then(|state| state.error.clone());
            let pending = editor
                .phase7
                .geometry_editor
                .as_ref()
                .and_then(|state| state.pending.clone());
            let hint = match (&error, &pending) {
                (Some(error), _) => {
                    format!("Invalid graph — base mesh shows: {error}")
                }
                (None, Some((_, socket))) => {
                    format!("Connecting from {socket} — tap an input socket (tap canvas to cancel)")
                }
                (None, None) => format!(
                    "Drag background to pan · header to move · tap wire to delete · caps {MAX_GEOMETRY_NODES} nodes / {MAX_GEOMETRY_CONNECTIONS} wires"
                ),
            };
            painter.text(
                pos2(canvas.left() + 16.0, canvas.top() + 18.0),
                Align2::LEFT_CENTER,
                truncate(&hint, 118),
                FontId::proportional(13.5),
                if error.is_some() { ORANGE } else { MUTED },
            );
            let graph = geo_canvas_draw(ui, editor, canvas);
            let menu_was_open = editor
                .phase7
                .geometry_editor
                .as_ref()
                .is_some_and(|state| state.show_add || state.show_presets);
            if editor
                .phase7
                .geometry_editor
                .as_ref()
                .is_some_and(|state| state.show_add)
            {
                geo_add_menu(ui, editor, canvas, add_rect);
            }
            if editor
                .phase7
                .geometry_editor
                .as_ref()
                .is_some_and(|state| state.show_presets)
            {
                geo_presets_menu(ui, editor, canvas, presets_rect);
            }
            if let Some(graph) = graph {
                geo_canvas_input(ui, editor, canvas, &graph, menu_was_open);
            }
        });
    if close {
        editor.close_geometry_editor();
    }
}

fn geo_menu_card(ui: &mut egui::Ui, anchor: Rect, canvas: Rect, rows: usize) -> Rect {
    let width = 268.0;
    let height = rows as f32 * 48.0 + 16.0;
    let rect = Rect::from_min_size(
        pos2(
            (anchor.right() - width).clamp(canvas.left() + 8.0, canvas.right() - width - 8.0),
            canvas.top() + 8.0,
        ),
        vec2(width, height),
    );
    ui.painter()
        .rect_filled(rect, egui::CornerRadius::same(RADIUS_PANEL), PANEL);
    ui.painter().rect_stroke(
        rect,
        egui::CornerRadius::same(RADIUS_PANEL),
        Stroke::new(1.0, LINE),
        StrokeKind::Inside,
    );
    rect
}

fn geo_menu_row(ui: &mut egui::Ui, card: Rect, index: usize, label: &str) -> bool {
    let rect = Rect::from_min_size(
        pos2(card.left() + 8.0, card.top() + 8.0 + index as f32 * 48.0),
        vec2(card.width() - 16.0, 48.0),
    );
    let response = ui.interact(
        rect,
        ui.scope_id().with(("geo_menu_row", label)),
        Sense::click(),
    );
    if response.hovered() || response.is_pointer_button_down_on() {
        ui.painter().rect_filled(
            rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            if response.is_pointer_button_down_on() {
                ACTIVE_BG
            } else {
                HOVER
            },
        );
    }
    ui.painter().text(
        pos2(rect.left() + 14.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(15.0),
        TEXT,
    );
    response.clicked()
}

fn geo_add_menu(ui: &mut egui::Ui, editor: &mut Editor, canvas: Rect, anchor: Rect) {
    let kinds: [(&str, GeometryNodeKind); 7] = [
        ("Input", GeometryNodeKind::Input),
        (
            "Scatter Surface",
            GeometryNodeKind::ScatterSurface {
                count: 24,
                seed: 7,
                scale: 0.35,
            },
        ),
        ("Instance on Points", GeometryNodeKind::InstanceOnPoints),
        (
            "Array Transform",
            GeometryNodeKind::ArrayTransform {
                count: 5,
                offset: [2.2, 0.0, 0.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
        ),
        (
            "Randomize",
            GeometryNodeKind::Randomize {
                seed: 11,
                position_jitter: 0.15,
                rotation_jitter_deg: 12.0,
                scale_min: 0.8,
                scale_max: 1.2,
            },
        ),
        ("Join", GeometryNodeKind::Join),
        ("Realize", GeometryNodeKind::Realize),
    ];
    let card = geo_menu_card(ui, anchor, canvas, kinds.len());
    for (index, (label, kind)) in kinds.into_iter().enumerate() {
        if geo_menu_row(ui, card, index, label) {
            let (pan, zoom) = editor
                .phase7
                .geometry_editor
                .as_ref()
                .map(|state| (state.pan, state.zoom))
                .unwrap_or((vec2(0.0, 0.0), 1.0));
            let center = (canvas.center() - canvas.min - pan) / zoom;
            let cascade = editor
                .geometry_graph_mut()
                .map(|graph| (graph.nodes.len() % 5) as f32 * 28.0)
                .unwrap_or(0.0);
            let pos = [
                center.x - GEO_NODE_W * 0.5 + cascade,
                center.y - 80.0 + cascade,
            ];
            let result = editor
                .geometry_graph_mut()
                .map(|graph| graph.add_node(kind, pos));
            if let Some(state) = &mut editor.phase7.geometry_editor {
                state.show_add = false;
                state.error = match result {
                    Some(Ok(_)) => None,
                    Some(Err(error)) => Some(error),
                    None => Some("object has no geometry graph".into()),
                };
            }
            editor.geometry_graph_changed();
        }
    }
}

fn geo_presets_menu(ui: &mut egui::Ui, editor: &mut Editor, canvas: Rect, anchor: Rect) {
    let labels = [
        "Scatter Trees (own mesh copies)",
        "Array",
        "Reset Input → Output",
        "Remove Geometry Nodes",
    ];
    let card = geo_menu_card(ui, anchor, canvas, labels.len());
    for (index, label) in labels.into_iter().enumerate() {
        if !geo_menu_row(ui, card, index, label) {
            continue;
        }
        match index {
            0 => editor.apply_geometry_preset("scatter"),
            1 => editor.apply_geometry_preset("array"),
            2 => {
                if let Some(graph) = editor.geometry_graph_mut() {
                    *graph = GeometryNodeGraph::new();
                }
                if let Some(state) = &mut editor.phase7.geometry_editor {
                    state.show_presets = false;
                    state.pending = None;
                    state.error = None;
                }
                editor.geometry_graph_changed();
            }
            _ => {
                let object = editor
                    .phase7
                    .geometry_editor
                    .as_ref()
                    .map(|state| state.object);
                if let Some(object) = object {
                    if let Some(object) = editor.scene.get_mut(object) {
                        object.geometry_nodes = None;
                    }
                }
                editor.close_geometry_editor();
                return;
            }
        }
    }
}

fn geo_canvas_draw(
    ui: &mut egui::Ui,
    editor: &mut Editor,
    canvas: Rect,
) -> Option<GeometryNodeGraph> {
    let object = editor.phase7.geometry_editor.as_ref()?.object;
    let graph = editor
        .scene
        .get(object)
        .and_then(|object| object.geometry_nodes.clone())?;
    let (pan, zoom) = editor
        .phase7
        .geometry_editor
        .as_ref()
        .map(|state| (state.pan, state.zoom))
        .unwrap_or((vec2(0.0, 0.0), 1.0));
    let painter = ui.painter().with_clip_rect(canvas);
    let step = 48.0 * zoom;
    if step > 12.0 {
        let start_x = canvas.left() + pan.x.rem_euclid(step);
        let start_y = canvas.top() + pan.y.rem_euclid(step);
        let mut x = start_x;
        while x < canvas.right() {
            let mut y = start_y;
            while y < canvas.bottom() {
                painter.circle_filled(pos2(x, y), 1.6, LINE);
                y += step;
            }
            x += step;
        }
    }
    for connection in &graph.connections {
        let (Some(from), Some(to)) = (
            graph.node(connection.from_node),
            graph.node(connection.to_node),
        ) else {
            continue;
        };
        let from_index = from
            .kind
            .outputs()
            .iter()
            .position(|spec| spec.name == connection.from_socket);
        let to_index = to
            .kind
            .inputs()
            .iter()
            .position(|spec| spec.name == connection.to_socket);
        let (Some(from_index), Some(to_index)) = (from_index, to_index) else {
            continue;
        };
        let a = geo_socket_pos(pan, zoom, canvas, from.pos, &from.kind, false, from_index);
        let b = geo_socket_pos(pan, zoom, canvas, to.pos, &to.kind, true, to_index);
        for pair in geo_wire_points(a, b).windows(2) {
            painter.line_segment([pair[0], pair[1]], Stroke::new(2.5, MUTED));
        }
    }
    let mut param_changed = false;
    for node in &graph.nodes {
        let rect = geo_node_rect(pan, zoom, canvas, node.pos, &node.kind);
        if !rect.intersects(canvas) {
            continue;
        }
        painter.rect_filled(rect, egui::CornerRadius::same(RADIUS_CONTROL), PANEL);
        painter.rect_stroke(
            rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            Stroke::new(1.0, LINE),
            StrokeKind::Inside,
        );
        let header = Rect::from_min_size(rect.min, vec2(rect.width(), GEO_HEADER_H * zoom));
        painter.rect_filled(
            header,
            egui::CornerRadius {
                nw: RADIUS_CONTROL,
                ne: RADIUS_CONTROL,
                sw: 0,
                se: 0,
            },
            PANEL_2,
        );
        painter.text(
            pos2(header.left() + 14.0 * zoom, header.center().y),
            Align2::LEFT_CENTER,
            truncate(&node.name, 20),
            FontId::proportional(15.0 * zoom.max(0.75)),
            TEXT,
        );
        if !matches!(node.kind, GeometryNodeKind::Output) {
            let delete = Rect::from_min_size(
                pos2(rect.right() - 48.0, rect.top()),
                vec2(48.0, GEO_HEADER_H * zoom),
            );
            painter.text(
                delete.center(),
                Align2::CENTER_CENTER,
                "×",
                FontId::proportional(22.0),
                MUTED,
            );
        }
        for (index, spec) in node.kind.inputs().iter().enumerate() {
            let pos = geo_socket_pos(pan, zoom, canvas, node.pos, &node.kind, true, index);
            let connected = graph
                .connections
                .iter()
                .any(|c| c.to_node == node.id && c.to_socket == spec.name);
            painter.circle_filled(pos, 8.0, geo_socket_color(spec.socket_type));
            painter.circle_stroke(
                pos,
                8.0,
                Stroke::new(2.0, if connected { ORANGE } else { BG }),
            );
            painter.text(
                pos2(pos.x + 16.0, pos.y),
                Align2::LEFT_CENTER,
                spec.name,
                FontId::proportional(13.5 * zoom.max(0.75)),
                MUTED,
            );
        }
        for (index, spec) in node.kind.outputs().iter().enumerate() {
            let pos = geo_socket_pos(pan, zoom, canvas, node.pos, &node.kind, false, index);
            let pending = editor
                .phase7
                .geometry_editor
                .as_ref()
                .and_then(|state| state.pending.clone())
                .is_some_and(|(id, socket)| id == node.id && socket == spec.name);
            painter.circle_filled(
                pos,
                if pending { 11.0 } else { 8.0 },
                if pending {
                    ORANGE
                } else {
                    geo_socket_color(spec.socket_type)
                },
            );
            painter.circle_stroke(pos, if pending { 11.0 } else { 8.0 }, Stroke::new(2.0, BG));
            painter.text(
                pos2(pos.x - 16.0, pos.y),
                Align2::RIGHT_CENTER,
                spec.name,
                FontId::proportional(13.5 * zoom.max(0.75)),
                if pending { ORANGE } else { MUTED },
            );
        }
        let rows = node.kind.inputs().len().max(node.kind.outputs().len());
        let param_top = rect.top() + (GEO_HEADER_H + rows as f32 * GEO_ROW_H) * zoom;
        param_changed |= geo_node_params(ui, editor, node.id, node.kind, rect, param_top, zoom);
    }
    if param_changed {
        editor.geometry_graph_changed();
    }
    Some(graph)
}

fn geo_node_params(
    ui: &mut egui::Ui,
    editor: &mut Editor,
    node_id: GeometryNodeId,
    kind: GeometryNodeKind,
    rect: Rect,
    top: f32,
    zoom: f32,
) -> bool {
    let row = |index: usize| {
        Rect::from_min_size(
            pos2(rect.left() + 12.0, top + index as f32 * GEO_ROW_H * zoom),
            vec2(rect.width() - 24.0, GEO_ROW_H * zoom),
        )
    };
    let mut changed = false;
    let mut slider = |ui: &mut egui::Ui,
                      index: usize,
                      label: &str,
                      value: &mut f32,
                      range: std::ops::RangeInclusive<f32>| {
        let area = row(index);
        ui.painter().text(
            pos2(area.left(), area.top() + 10.0),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(12.5),
            MUTED,
        );
        let slider_rect = Rect::from_min_size(
            pos2(area.left(), area.top() + 18.0),
            vec2(area.width(), 30.0),
        );
        changed |= ui
            .put(
                slider_rect,
                egui::Slider::new(value, range).show_value(true),
            )
            .changed();
    };
    let set_kind = |editor: &mut Editor, kind: GeometryNodeKind| {
        if let Some(graph) = editor.geometry_graph_mut() {
            if let Some(node) = graph.node_mut(node_id) {
                node.kind = kind;
            }
        }
    };
    match kind {
        GeometryNodeKind::ScatterSurface { count, seed, scale } => {
            let (mut count_f, mut seed_f, mut scale_f) = (count as f32, seed as f32, scale);
            slider(ui, 0, "Count", &mut count_f, 0.0..=500.0);
            slider(ui, 1, "Seed", &mut seed_f, 0.0..=999.0);
            slider(ui, 2, "Scale", &mut scale_f, 0.01..=3.0);
            if changed {
                set_kind(
                    editor,
                    GeometryNodeKind::ScatterSurface {
                        count: count_f.round().clamp(0.0, 10_000.0) as u32,
                        seed: seed_f.round().clamp(0.0, 999_999.0) as u64,
                        scale: scale_f.clamp(0.01, 100.0),
                    },
                );
            }
        }
        GeometryNodeKind::ArrayTransform {
            count,
            offset,
            rotation_deg,
            scale,
        } => {
            let mut count_f = count as f32;
            let (mut offset_x, mut offset_y, mut offset_z) = (offset[0], offset[1], offset[2]);
            let (mut rotation_x, mut rotation_y, mut rotation_z) =
                (rotation_deg[0], rotation_deg[1], rotation_deg[2]);
            let (mut scale_x, mut scale_y, mut scale_z) = (scale[0], scale[1], scale[2]);
            slider(ui, 0, "Count", &mut count_f, 1.0..=64.0);
            slider(ui, 1, "Offset X", &mut offset_x, -10.0..=10.0);
            slider(ui, 2, "Offset Y", &mut offset_y, -10.0..=10.0);
            slider(ui, 3, "Offset Z", &mut offset_z, -10.0..=10.0);
            slider(ui, 4, "Rotation X°", &mut rotation_x, -180.0..=180.0);
            slider(ui, 5, "Rotation Y°", &mut rotation_y, -180.0..=180.0);
            slider(ui, 6, "Rotation Z°", &mut rotation_z, -180.0..=180.0);
            slider(ui, 7, "Scale X", &mut scale_x, 0.01..=3.0);
            slider(ui, 8, "Scale Y", &mut scale_y, 0.01..=3.0);
            slider(ui, 9, "Scale Z", &mut scale_z, 0.01..=3.0);
            if changed {
                set_kind(
                    editor,
                    GeometryNodeKind::ArrayTransform {
                        count: count_f.round().clamp(1.0, 10_000.0) as u32,
                        offset: [offset_x, offset_y, offset_z],
                        rotation_deg: [rotation_x, rotation_y, rotation_z],
                        scale: [
                            scale_x.clamp(0.01, 100.0),
                            scale_y.clamp(0.01, 100.0),
                            scale_z.clamp(0.01, 100.0),
                        ],
                    },
                );
            }
        }
        GeometryNodeKind::Randomize {
            seed,
            position_jitter,
            rotation_jitter_deg,
            scale_min,
            scale_max,
        } => {
            let (mut seed_f, mut jitter, mut rotation, mut min, mut max) = (
                seed as f32,
                position_jitter,
                rotation_jitter_deg,
                scale_min,
                scale_max,
            );
            slider(ui, 0, "Seed", &mut seed_f, 0.0..=999.0);
            slider(ui, 1, "Position jitter", &mut jitter, 0.0..=2.0);
            slider(ui, 2, "Rotation jitter°", &mut rotation, 0.0..=180.0);
            slider(ui, 3, "Scale min", &mut min, 0.01..=3.0);
            slider(ui, 4, "Scale max", &mut max, 0.01..=3.0);
            if changed {
                let min = min.clamp(0.01, 100.0);
                set_kind(
                    editor,
                    GeometryNodeKind::Randomize {
                        seed: seed_f.round().clamp(0.0, 999_999.0) as u64,
                        position_jitter: jitter.clamp(0.0, 100.0),
                        rotation_jitter_deg: rotation.clamp(0.0, 360.0),
                        scale_min: min,
                        scale_max: max.clamp(min, 100.0),
                    },
                );
            }
        }
        _ => {}
    }
    changed
}

fn geo_canvas_input(
    ui: &mut egui::Ui,
    editor: &mut Editor,
    canvas: Rect,
    graph: &GeometryNodeGraph,
    menu_was_open: bool,
) {
    let (pointer_pos, pressed, released, down) = ui.input(|input| {
        (
            input.pointer.latest_pos(),
            input.pointer.primary_pressed(),
            input.pointer.primary_released(),
            input.pointer.primary_down(),
        )
    });
    let zoom_delta = ui.input(|input| input.zoom_delta());
    if (zoom_delta - 1.0).abs() > f32::EPSILON {
        if let Some(state) = &mut editor.phase7.geometry_editor {
            state.zoom = (state.zoom * zoom_delta).clamp(GEO_ZOOM_MIN, GEO_ZOOM_MAX);
        }
    }
    let Some(pos) = pointer_pos else {
        return;
    };
    if !canvas.contains(pos)
        && editor
            .phase7
            .geometry_editor
            .as_ref()
            .is_some_and(|state| state.drag_node.is_none() && state.drag_pan.is_none())
    {
        return;
    }
    let (pan, zoom) = editor
        .phase7
        .geometry_editor
        .as_ref()
        .map(|state| (state.pan, state.zoom))
        .unwrap_or((vec2(0.0, 0.0), 1.0));
    if down && !pressed {
        if let Some((node_id, grab_offset)) = editor
            .phase7
            .geometry_editor
            .as_ref()
            .and_then(|state| state.drag_node)
        {
            let graph_pos = (pos - canvas.min - pan) / zoom - grab_offset;
            if let Some(graph) = editor.geometry_graph_mut() {
                if let Some(node) = graph.node_mut(node_id) {
                    node.pos = [graph_pos.x, graph_pos.y];
                }
            }
            editor.revision += 1;
            editor.mark_dirty();
            return;
        }
        if let Some(last) = editor
            .phase7
            .geometry_editor
            .as_ref()
            .and_then(|state| state.drag_pan)
        {
            if let Some(state) = &mut editor.phase7.geometry_editor {
                state.pan += pos - last;
                state.drag_pan = Some(pos);
            }
            return;
        }
    }
    if released {
        if let Some(state) = &mut editor.phase7.geometry_editor {
            state.drag_node = None;
            state.drag_pan = None;
        }
        return;
    }
    if !pressed {
        return;
    }
    if menu_was_open {
        if let Some(state) = &mut editor.phase7.geometry_editor {
            state.show_add = false;
            state.show_presets = false;
        }
        return;
    }
    for node in graph.nodes.iter().rev() {
        for (index, spec) in node.kind.outputs().iter().enumerate() {
            let socket = geo_socket_pos(pan, zoom, canvas, node.pos, &node.kind, false, index);
            if (pos - socket).length() <= 24.0 {
                if let Some(state) = &mut editor.phase7.geometry_editor {
                    let same = state
                        .pending
                        .as_ref()
                        .is_some_and(|(id, name)| *id == node.id && name == spec.name);
                    state.pending = if same {
                        None
                    } else {
                        Some((node.id, spec.name.to_string()))
                    };
                    state.error = None;
                }
                return;
            }
        }
        for (index, spec) in node.kind.inputs().iter().enumerate() {
            let socket = geo_socket_pos(pan, zoom, canvas, node.pos, &node.kind, true, index);
            if (pos - socket).length() <= 24.0 {
                let pending = editor
                    .phase7
                    .geometry_editor
                    .as_ref()
                    .and_then(|state| state.pending.clone());
                if let Some((from_node, from_socket)) = pending {
                    let result = editor.geometry_graph_mut().map(|graph| {
                        graph.add_connection(from_node, &from_socket, node.id, spec.name)
                    });
                    if let Some(state) = &mut editor.phase7.geometry_editor {
                        state.pending = None;
                        state.error = match result {
                            Some(Ok(())) => None,
                            Some(Err(error)) => Some(error),
                            None => Some("object has no geometry graph".into()),
                        };
                    }
                    editor.geometry_graph_changed();
                } else {
                    let connected = graph
                        .connections
                        .iter()
                        .any(|c| c.to_node == node.id && c.to_socket == spec.name);
                    if connected {
                        if let Some(graph) = editor.geometry_graph_mut() {
                            graph
                                .connections
                                .retain(|c| !(c.to_node == node.id && c.to_socket == spec.name));
                        }
                        editor.geometry_graph_changed();
                    }
                }
                return;
            }
        }
    }
    for node in graph.nodes.iter().rev() {
        let rect = geo_node_rect(pan, zoom, canvas, node.pos, &node.kind);
        if !rect.contains(pos) {
            continue;
        }
        let header = Rect::from_min_size(rect.min, vec2(rect.width(), GEO_HEADER_H * zoom));
        if header.contains(pos) {
            let delete = Rect::from_min_size(
                pos2(rect.right() - 48.0, rect.top()),
                vec2(48.0, GEO_HEADER_H * zoom),
            );
            if delete.contains(pos) && !matches!(node.kind, GeometryNodeKind::Output) {
                let result = editor
                    .geometry_graph_mut()
                    .map(|graph| graph.remove_node(node.id));
                if let Some(state) = &mut editor.phase7.geometry_editor {
                    state.pending = None;
                    state.error = match result {
                        Some(Ok(())) => None,
                        Some(Err(error)) => Some(error),
                        None => Some("object has no geometry graph".into()),
                    };
                }
                editor.geometry_graph_changed();
                return;
            }
            let graph_pos = (pos - canvas.min - pan) / zoom;
            if let Some(state) = &mut editor.phase7.geometry_editor {
                state.drag_node = Some((node.id, graph_pos - vec2(node.pos[0], node.pos[1])));
            }
            return;
        }
        return;
    }
    for connection in &graph.connections {
        let (Some(from), Some(to)) = (
            graph.node(connection.from_node),
            graph.node(connection.to_node),
        ) else {
            continue;
        };
        let from_index = from
            .kind
            .outputs()
            .iter()
            .position(|spec| spec.name == connection.from_socket);
        let to_index = to
            .kind
            .inputs()
            .iter()
            .position(|spec| spec.name == connection.to_socket);
        let (Some(from_index), Some(to_index)) = (from_index, to_index) else {
            continue;
        };
        let a = geo_socket_pos(pan, zoom, canvas, from.pos, &from.kind, false, from_index);
        let b = geo_socket_pos(pan, zoom, canvas, to.pos, &to.kind, true, to_index);
        let near = geo_wire_points(a, b)
            .windows(2)
            .any(|pair| geo_point_segment_distance(pos, pair[0], pair[1]) <= 20.0);
        if near {
            let connection = connection.clone();
            if let Some(graph) = editor.geometry_graph_mut() {
                graph.connections.retain(|c| c != &connection);
            }
            editor.geometry_graph_changed();
            return;
        }
    }
    if let Some(state) = &mut editor.phase7.geometry_editor {
        state.pending = None;
        state.drag_pan = Some(pos);
    }
}
