//! Import panel: pick, review, then load.
//!
//! Choosing a file only *stages* it: the panel comes back with
//! the file shown and nothing is read yet. Import then reads and
//! parses on a worker thread, so the editor keeps drawing while a
//! loading card is up, and the finished model is added to the
//! scene in one undo step. Cancel works at every step before
//! that final one.

use std::sync::mpsc::{Receiver, TryRecvError};

use forge_core::{ImportError, ImportedScene};

use super::phase7_ui::ImportMode;
use super::*;

/// Matches the picker cap in `MainActivity`.
const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_MTL_BYTES: u64 = 16 * 1024 * 1024;
const PANEL_W: f32 = 520.0;
/// Label color on the filled orange button.
const ON_ORANGE: Color32 = Color32::from_rgb(0x1C, 0x12, 0x06);

/// A file waiting for the Import tap.
#[derive(Clone, Debug)]
pub(crate) struct StagedFile {
    pub(crate) path: PathBuf,
    pub(crate) name: String,
    pub(crate) size: u64,
    /// Lowercase: `glb`, `obj` or `aforge`.
    pub(crate) ext: String,
}

/// What the worker thread hands back.
enum Parsed {
    Model(Result<ImportedScene, ImportError>),
    Project(Box<Scene>, String),
}

/// A load in flight. Dropping it cancels: the worker finishes on
/// its own and its result goes nowhere.
pub(crate) struct ImportJob {
    rx: Receiver<Result<Parsed, String>>,
    file: StagedFile,
    started: Instant,
    /// Parsed, waiting one frame so "Adding to scene" is on
    /// screen before the main thread does that work.
    ready: Option<Parsed>,
}

fn file_name(path: &std::path::Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

fn stem(name: &str) -> String {
    let stem = name.rsplit_once('.').map_or(name, |(stem, _)| stem);
    if stem.trim().is_empty() {
        "Imported".into()
    } else {
        stem.to_string()
    }
}

/// Delete the cache copy the system picker made. Files the user
/// put in the app folders are never touched.
fn discard_cached(path: &std::path::Path) {
    let cached = path
        .parent()
        .and_then(|dir| dir.file_name())
        .is_some_and(|dir| dir == "picked-imports");
    if cached {
        let _ = std::fs::remove_file(path);
        // The picker stores an OBJ's material library beside it.
        if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("obj"))
        {
            let _ = std::fs::remove_file(path.with_extension("mtl"));
        }
    }
}

/// Runs on the worker thread: no editor access.
fn load(file: &StagedFile) -> Result<Parsed, String> {
    // Re-check: the staged file could have grown since staging.
    let meta =
        std::fs::metadata(&file.path).map_err(|error| format!("Cannot read file: {error}"))?;
    if meta.len() > MAX_FILE_BYTES {
        return Err("File is over the 64 MiB import cap".into());
    }
    let bytes = std::fs::read(&file.path).map_err(|error| format!("Cannot read file: {error}"))?;
    Ok(match file.ext.as_str() {
        "aforge" => {
            let text = String::from_utf8(bytes)
                .map_err(|_| ".aforge file is not UTF-8 JSON".to_string())?;
            let (name, scene, _camera) =
                forge_core::project::load_json(&text).map_err(|error| error.to_string())?;
            let name = if name.trim().is_empty() {
                stem(&file.name)
            } else {
                name
            };
            Parsed::Project(Box::new(scene), name)
        }
        "obj" => {
            let mtl_path = file.path.with_extension("mtl");
            let mtl = std::fs::metadata(&mtl_path)
                .ok()
                .filter(|meta| meta.len() <= MAX_MTL_BYTES)
                .and_then(|_| std::fs::read(&mtl_path).ok());
            Parsed::Model(forge_core::import_obj_with_mtl(&bytes, mtl.as_deref()))
        }
        _ => Parsed::Model(forge_core::import_glb(&bytes)),
    })
}

impl Editor {
    /// Put a file in the panel without reading it.
    pub(crate) fn stage_import(&mut self, path: PathBuf, display_name: Option<String>) {
        if self.phase7.import_job.is_some() {
            // A load is in flight; its result owns the panel.
            discard_cached(&path);
            return;
        }
        let name = display_name.unwrap_or_else(|| file_name(&path));
        let ext = path
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        self.phase7.import_open = true;
        self.phase7.import_error = None;
        let refused = if !matches!(ext.as_str(), "glb" | "obj" | "aforge") {
            Some("Choose a .glb, .obj, or .aforge file".to_string())
        } else {
            match std::fs::metadata(&path) {
                Ok(meta) if meta.len() > MAX_FILE_BYTES => {
                    Some("File is over the 64 MiB import cap".to_string())
                }
                Ok(meta) => {
                    self.clear_staged(Some(&path));
                    self.status = format!("{name} is ready — tap Import");
                    self.phase7.staged = Some(StagedFile {
                        path: path.clone(),
                        name,
                        size: meta.len(),
                        ext,
                    });
                    None
                }
                Err(error) => Some(format!("Cannot read {name}: {error}")),
            }
        };
        if let Some(message) = refused {
            discard_cached(&path);
            self.import_failed(message);
        }
    }

    fn import_failed(&mut self, message: String) {
        self.status = message.clone();
        self.phase7.import_error = Some(message);
    }

    /// Drop the staged file, keeping its cache copy when the
    /// replacement is that same path.
    fn clear_staged(&mut self, keep: Option<&std::path::Path>) {
        if let Some(old) = self.phase7.staged.take() {
            if keep != Some(old.path.as_path()) {
                discard_cached(&old.path);
            }
        }
    }

    /// Cancel a load and forget the staged file.
    pub(crate) fn cancel_import(&mut self) {
        if let Some(job) = self.phase7.import_job.take() {
            discard_cached(&job.file.path);
        }
        self.clear_staged(None);
        self.phase7.import_error = None;
        self.status = "Import cancelled".into();
    }

    pub(crate) fn close_import_panel(&mut self) {
        if self.phase7.staged.is_some() || self.phase7.import_job.is_some() {
            self.cancel_import();
        }
        self.phase7.import_error = None;
        self.phase7.import_open = false;
    }

    /// Whether the current mode accepts this file.
    fn staged_fits_mode(&self, file: &StagedFile) -> bool {
        !(self.phase7.import_mode == ImportMode::Import && file.ext == "aforge")
    }

    /// The Import tap: move the staged file onto a worker.
    pub(crate) fn start_import(&mut self) {
        if self.phase7.import_job.is_some() {
            return;
        }
        let Some(file) = self.phase7.staged.clone() else {
            return;
        };
        if !self.staged_fits_mode(&file) {
            return;
        }
        self.phase7.import_error = None;
        let (tx, rx) = std::sync::mpsc::channel();
        let worker_file = file.clone();
        let spawned = std::thread::Builder::new()
            .name("ainforge-import".into())
            .spawn(move || {
                // A closed channel means the user cancelled.
                let _ = tx.send(load(&worker_file));
            });
        match spawned {
            Ok(_) => {
                self.status = format!("Loading {}…", file.name);
                self.phase7.import_job = Some(ImportJob {
                    rx,
                    file,
                    started: Instant::now(),
                    ready: None,
                });
            }
            Err(error) => self.import_failed(format!("Could not start loading: {error}")),
        }
    }

    /// Called once per frame from `show`.
    pub(crate) fn poll_import_job(&mut self, ctx: &egui::Context) {
        let Some(job) = self.phase7.import_job.as_mut() else {
            return;
        };
        ctx.request_repaint();
        if job.ready.is_none() {
            match job.rx.try_recv() {
                Ok(Ok(parsed)) => job.ready = Some(parsed),
                Ok(Err(message)) => {
                    self.phase7.import_job = None;
                    self.import_failed(format!("Import failed: {message}"));
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    self.phase7.import_job = None;
                    self.import_failed("Import failed: the loader stopped".into());
                }
            }
            return;
        }
        let Some(ImportJob {
            file,
            ready: Some(parsed),
            ..
        }) = self.phase7.import_job.take()
        else {
            return;
        };
        let done = match parsed {
            Parsed::Model(result) => self.land_imported(result, &stem(&file.name)),
            Parsed::Project(scene, name) => self.append_scene_undoable(*scene, &name),
        };
        if done {
            discard_cached(&file.path);
            self.phase7.staged = None;
            self.phase7.import_open = false;
        } else {
            // Keep the file staged and say why on the panel.
            self.import_failed(self.status.clone());
        }
    }
}

fn format_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{} KB", bytes.div_ceil(1024))
    }
}

fn primary_button(ui: &mut egui::Ui, label: &str, width: f32, enabled: bool) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(width, 50.0), Sense::click());
    let fill = match (enabled, response.is_pointer_button_down_on()) {
        (false, _) => PANEL_2,
        (true, true) => ORANGE.gamma_multiply(0.8),
        (true, false) => ORANGE,
    };
    ui.painter()
        .rect_filled(rect, egui::CornerRadius::same(RADIUS_CONTROL), fill);
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(15.0),
        if enabled { ON_ORANGE } else { MUTED },
    );
    response
}

/// Segmented Import / Append switch.
fn mode_switch(ui: &mut egui::Ui, editor: &mut Editor) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 48.0), Sense::hover());
    ui.painter()
        .rect_filled(rect, egui::CornerRadius::same(RADIUS_CONTROL), BG);
    let half = rect.width() / 2.0;
    for (index, (mode, label)) in [
        (ImportMode::Import, "Import"),
        (ImportMode::Append, "Append"),
    ]
    .into_iter()
    .enumerate()
    {
        let slot = Rect::from_min_size(
            rect.min + vec2(half * index as f32, 0.0),
            vec2(half, rect.height()),
        );
        let response = ui.interact(
            slot,
            ui.scope_id().with(("import_mode", index)),
            Sense::click(),
        );
        let active = editor.phase7.import_mode == mode;
        if active {
            ui.painter().rect_filled(
                slot.shrink(4.0),
                egui::CornerRadius::same(RADIUS_CONTROL - 2),
                ACTIVE_BG,
            );
        }
        ui.painter().text(
            slot.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(14.0),
            if active { TEXT } else { MUTED },
        );
        if response.clicked() && !active {
            editor.phase7.import_mode = mode;
            editor.phase7.import_error = None;
            editor.refresh_import_files(false);
        }
    }
}

/// The big "choose a file" target.
fn choose_card(ui: &mut egui::Ui, editor: &mut Editor) {
    let waiting = editor.phase7.picker_waiting.is_some();
    let (rect, response) =
        ui.allocate_exact_size(vec2(ui.available_width(), 132.0), Sense::click());
    let hot = !waiting && (response.hovered() || response.is_pointer_button_down_on());
    ui.painter().rect_filled(
        rect,
        egui::CornerRadius::same(RADIUS_PANEL),
        if hot { HOVER } else { BG },
    );
    ui.painter().rect_stroke(
        rect,
        egui::CornerRadius::same(RADIUS_PANEL),
        Stroke::new(1.0, if hot { ORANGE } else { LINE }),
        StrokeKind::Inside,
    );
    let badge = pos2(rect.center().x, rect.top() + 42.0);
    ui.painter()
        .circle_filled(badge, 22.0, ORANGE.gamma_multiply(0.18));
    draw_icon(ui.painter(), Icon::Add, badge, ORANGE);
    ui.painter().text(
        pos2(rect.center().x, rect.top() + 84.0),
        Align2::CENTER_CENTER,
        if waiting {
            "Getting your file…"
        } else {
            "Choose a file"
        },
        FontId::proportional(16.0),
        TEXT,
    );
    ui.painter().text(
        pos2(rect.center().x, rect.top() + 108.0),
        Align2::CENTER_CENTER,
        match editor.phase7.import_mode {
            ImportMode::Import => "GLB or OBJ (+ MTL)  ·  up to 64 MB",
            ImportMode::Append => "AFORGE, GLB or OBJ (+ MTL)  ·  up to 64 MB",
        },
        FontId::proportional(12.5),
        MUTED,
    );
    if response.clicked() && !waiting {
        editor.open_system_picker(crate::picker::PickerKind::Model);
    }
}

/// One file: type badge, name, and a second line.
fn file_row(ui: &mut egui::Ui, name: &str, ext: &str, detail: &str) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 64.0), Sense::click());
    ui.painter()
        .rect_filled(rect, egui::CornerRadius::same(RADIUS_CONTROL), BG);
    let badge = Rect::from_min_size(rect.min + vec2(10.0, 10.0), vec2(56.0, 44.0));
    ui.painter().rect_filled(
        badge,
        egui::CornerRadius::same(8),
        ORANGE.gamma_multiply(0.18),
    );
    ui.painter().text(
        badge.center(),
        Align2::CENTER_CENTER,
        ext.to_uppercase(),
        FontId::proportional(if ext.len() > 3 { 11.0 } else { 13.0 }),
        ORANGE,
    );
    ui.painter().text(
        pos2(badge.right() + 14.0, rect.top() + 22.0),
        Align2::LEFT_CENTER,
        truncate(name, 44),
        FontId::proportional(14.5),
        TEXT,
    );
    ui.painter().text(
        pos2(badge.right() + 14.0, rect.top() + 43.0),
        Align2::LEFT_CENTER,
        detail,
        FontId::proportional(12.0),
        MUTED,
    );
    response
}

fn note(ui: &mut egui::Ui, text: &str, color: Color32) {
    ui.label(egui::RichText::new(text).size(12.5).color(color));
}

/// Pick a file: the big card, plus anything in the app folders.
fn pick_view(ui: &mut egui::Ui, editor: &mut Editor) {
    choose_card(ui, editor);
    let files = editor.phase7.import_files.clone();
    if !files.is_empty() {
        ui.add_space(10.0);
        note(ui, "In the app folder", MUTED);
        egui::ScrollArea::vertical()
            .max_height(144.0)
            .show(ui, |ui| {
                for path in &files {
                    let ext = path
                        .extension()
                        .map(|ext| ext.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let folder = path.parent().map(file_name).unwrap_or_default();
                    if file_row(ui, &file_name(path), &ext, &folder).clicked() {
                        editor.stage_import(path.clone(), None);
                    }
                }
            });
    }
    // Android denies typed public paths, so this is desktop only.
    if cfg!(not(target_os = "android")) {
        ui.add_space(10.0);
        let typed = ui.add_sized(
            [ui.available_width(), 40.0],
            egui::TextEdit::singleline(&mut editor.phase7.import_path)
                .hint_text("Or type a path, then press Enter"),
        );
        if typed.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter)) {
            let path = editor.phase7.import_path.trim().to_string();
            if !path.is_empty() {
                editor.stage_import(PathBuf::from(path), None);
            }
        }
    }
}

/// Review the staged file, then Import or Cancel.
fn staged_view(ui: &mut egui::Ui, editor: &mut Editor, file: &StagedFile) {
    file_row(
        ui,
        &file.name,
        &file.ext,
        &format!("{}  ·  ready to import", format_bytes(file.size)),
    );
    ui.add_space(8.0);
    let fits = editor.staged_fits_mode(file);
    if fits {
        note(
            ui,
            "Nothing is added to your scene until you tap Import.",
            MUTED,
        );
    } else {
        note(ui, "AFORGE projects need Append. Switch above.", ORANGE);
    }
    ui.add_space(12.0);
    ui.horizontal(|ui| {
        let half = (ui.available_width() - ui.spacing().item_spacing.x) / 2.0;
        if button(ui, "Cancel import", half, true, false).clicked() {
            editor.cancel_import();
        }
        let label = match editor.phase7.import_mode {
            ImportMode::Import => "Import",
            ImportMode::Append => "Append",
        };
        if primary_button(ui, label, half, fits).clicked() && fits {
            editor.start_import();
        }
    });
}

fn loading_view(ui: &mut egui::Ui, editor: &mut Editor) {
    let Some(job) = &editor.phase7.import_job else {
        return;
    };
    let adding = job.ready.is_some();
    let name = truncate(&job.file.name, 44);
    let seconds = job.started.elapsed().as_secs();
    ui.vertical_centered(|ui| {
        ui.add_space(8.0);
        ui.add(egui::Spinner::new().size(44.0).color(ORANGE));
        ui.add_space(12.0);
        ui.label(
            egui::RichText::new(if adding {
                "Adding to scene…"
            } else {
                "Loading model…"
            })
            .size(17.0)
            .color(TEXT),
        );
        note(ui, &format!("{name}  ·  {seconds}s"), MUTED);
    });
    ui.add_space(14.0);
    // Indeterminate: the parser reports no percentage.
    let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width(), 6.0), Sense::hover());
    ui.painter()
        .rect_filled(bar, egui::CornerRadius::same(3), BG);
    let phase = (ui.input(|input| input.time) * 0.8).fract() as f32;
    let width = bar.width() * 0.3;
    let left = bar.left() - width + (bar.width() + width) * phase;
    let fill = Rect::from_min_size(pos2(left, bar.top()), vec2(width, bar.height()));
    ui.painter()
        .rect_filled(fill.intersect(bar), egui::CornerRadius::same(3), ORANGE);
    ui.add_space(14.0);
    if button(ui, "Cancel import", ui.available_width(), !adding, false).clicked() && !adding {
        editor.cancel_import();
    }
}

pub(crate) fn import_panel(ctx: &egui::Context, editor: &mut Editor) {
    if !editor.phase7.import_open {
        return;
    }
    let screen = ctx.content_rect();
    // Dim the editor and swallow taps meant for what is behind.
    egui::Area::new(egui::Id::unique("ainforge_import_backdrop"))
        .order(egui::Order::Middle)
        .fixed_pos(screen.min)
        .show(ctx, |ui| {
            ui.allocate_exact_size(screen.size(), Sense::click_and_drag());
            ui.painter()
                .rect_filled(screen, 0.0, Color32::from_black_alpha(150));
        });
    egui::Area::new(egui::Id::unique("ainforge_import"))
        .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            floating_frame().inner_margin(18.0).show(ui, |ui| {
                ui.set_width(PANEL_W.min(screen.width() - 48.0));
                if editor.phase7.import_job.is_some() {
                    loading_view(ui, editor);
                    return;
                }
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Import into scene")
                            .size(18.0)
                            .strong()
                            .color(TEXT),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (rect, close) =
                            ui.allocate_exact_size(vec2(48.0, 48.0), Sense::click());
                        card(ui, rect, &close, true, false);
                        // Drawn: the default font has no cross glyph.
                        for (dx, dy) in [(7.0, 7.0), (7.0, -7.0)] {
                            ui.painter().line_segment(
                                [rect.center() - vec2(dx, dy), rect.center() + vec2(dx, dy)],
                                Stroke::new(1.8, TEXT),
                            );
                        }
                        if close.clicked() {
                            editor.close_import_panel();
                        }
                    });
                });
                ui.add_space(8.0);
                mode_switch(ui, editor);
                ui.add_space(12.0);
                if let Some(error) = editor.phase7.import_error.clone() {
                    note(ui, &truncate(&error, 160), ORANGE);
                    ui.add_space(8.0);
                }
                match editor.phase7.staged.clone() {
                    Some(file) => staged_view(ui, editor, &file),
                    None => pick_view(ui, editor),
                }
            });
        });
    editor.floating_rects.push(screen);
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRIANGLE: &str = "o Tri\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";

    fn temp_file(name: &str, contents: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("aforge-import-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, contents).unwrap();
        path
    }

    fn finish(editor: &mut Editor) {
        let ctx = egui::Context::default();
        let deadline = Instant::now() + Duration::from_secs(10);
        while editor.phase7.import_job.is_some() {
            assert!(Instant::now() < deadline, "import never finished");
            editor.poll_import_job(&ctx);
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn staging_adds_nothing_until_import() {
        let mut editor = Editor::new(None);
        let before = editor.scene.objects().len();
        editor.stage_import(temp_file("stage.obj", TRIANGLE), None);
        assert!(editor.phase7.import_open);
        assert!(editor.phase7.staged.is_some());
        assert_eq!(editor.scene.objects().len(), before);

        editor.start_import();
        assert_eq!(editor.scene.objects().len(), before, "parse is off thread");
        finish(&mut editor);
        assert!(editor.scene.objects().len() > before);
        assert!(!editor.phase7.import_open);
        assert!(editor.phase7.staged.is_none());
    }

    #[test]
    fn cancel_leaves_the_scene_alone() {
        let mut editor = Editor::new(None);
        let before = editor.scene.objects().len();
        let path = temp_file("cancel.obj", TRIANGLE);
        editor.stage_import(path.clone(), None);
        editor.start_import();
        editor.cancel_import();
        finish(&mut editor);
        assert_eq!(editor.scene.objects().len(), before);
        assert!(editor.phase7.staged.is_none());
        assert!(path.exists(), "only picker cache copies are deleted");
    }

    #[test]
    fn a_damaged_file_stays_staged_with_the_reason() {
        let mut editor = Editor::new(None);
        let before = editor.scene.objects().len();
        editor.stage_import(temp_file("broken.glb", "not a model"), None);
        editor.start_import();
        finish(&mut editor);
        assert_eq!(editor.scene.objects().len(), before);
        assert!(editor.phase7.import_open);
        assert!(editor.phase7.staged.is_some());
        assert!(editor.phase7.import_error.is_some());
    }

    #[test]
    fn unknown_extensions_are_refused() {
        let mut editor = Editor::new(None);
        editor.stage_import(temp_file("notes.txt", "hello"), None);
        assert!(editor.phase7.staged.is_none());
        assert!(editor.phase7.import_error.is_some());
    }
}
