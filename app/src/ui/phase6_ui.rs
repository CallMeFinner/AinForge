//! Phase 6 curve/text UI: Add actions, curve Edit mode
//! (control points + handles overlay, tap select, point
//! actions), curve/text Properties editors, the text body
//! dialog, and Convert to Mesh. Kept out of `ui.rs` proper;
//! the hooks there are one-line calls, like `rig_ui`.
//!
//! Curve Edit reuses Mode::Edit with the curve as target:
//! the evaluated tube/ribbon draws as the surface, points
//! and handles draw as an egui overlay, and the Move gizmo
//! drags the selected point or handle (see `gizmo_geom`).

use super::*;
use forge_core::{CurvePreset, TextAlign, TextFont};

impl Editor {
    pub(crate) fn selected_geometry(&self) -> Option<ObjectId> {
        let id = self.scene.selected?;
        self.scene
            .get(id)
            .filter(|o| o.has_geometry())
            .map(|o| o.id)
    }

    pub(crate) fn selected_curve(&self) -> Option<ObjectId> {
        let id = self.scene.selected?;
        self.scene.get(id).filter(|o| o.is_curve()).map(|o| o.id)
    }

    pub(crate) fn selected_text(&self) -> Option<ObjectId> {
        let id = self.scene.selected?;
        self.scene.get(id).filter(|o| o.is_text()).map(|o| o.id)
    }

    /// True while Edit mode is editing curve points (not mesh
    /// elements). Bottom strip / tool rail swap their slots.
    pub(crate) fn curve_edit_active(&self) -> bool {
        self.mode == Mode::Edit && self.selected_curve().is_some()
    }

    fn geometry_cap_reached(&mut self) -> bool {
        if self.geometry_count() >= forge_render::MAX_RENDERABLE_OBJECTS {
            self.status = format!(
                "Object limit reached ({}/{}) — delete something first",
                self.geometry_count(),
                forge_render::MAX_RENDERABLE_OBJECTS
            );
            true
        } else {
            false
        }
    }

    pub(crate) fn add_curve_action(&mut self, preset: CurvePreset) {
        if self.mode != Mode::Object {
            self.exit_edit();
        }
        self.commit_pending_edits();
        if self.geometry_cap_reached() {
            return;
        }
        if self.save_limit_blocks(|scene| {
            scene.add_curve(preset);
        }) {
            return;
        }
        self.mutate(&format!("Add {}", preset.label()), |scene| {
            let id = scene.add_curve(preset);
            let resting = scene.world_location(id);
            let spot = free_spawn_spot(scene, resting, id);
            scene.set_world_location(id, spot);
            scene.selected = Some(id);
        });
        self.show_add = false;
        self.status = format!(
            "{} added — Edit mode moves its points, Props sets bevel",
            preset.label()
        );
        if let Some(warning) = self.cap_warning() {
            self.status = warning;
        }
    }

    pub(crate) fn add_text_action(&mut self) {
        if self.mode != Mode::Object {
            self.exit_edit();
        }
        self.commit_pending_edits();
        if self.geometry_cap_reached() {
            return;
        }
        if self.save_limit_blocks(|scene| {
            scene.add_text();
        }) {
            return;
        }
        self.mutate("Add Text", |scene| {
            let id = scene.add_text();
            let resting = scene.world_location(id);
            let spot = free_spawn_spot(scene, resting, id);
            scene.set_world_location(id, spot);
            scene.selected = Some(id);
        });
        self.show_add = false;
        self.status = "Text added — Props edits the words and depth".to_string();
        if let Some(warning) = self.cap_warning() {
            self.status = warning;
        }
    }

    /// Convert to Mesh (Props + menu): bake the evaluated
    /// curve/text shape into an edited mesh, one undo entry.
    /// Blank text has no geometry and refuses with a reason.
    pub(crate) fn convert_selected_to_mesh(&mut self) {
        self.commit_pending_edits();
        let Some(id) = self.selected_curve().or_else(|| self.selected_text()) else {
            self.status = "Select a curve or text object to convert".to_string();
            return;
        };
        let name = self
            .scene
            .get(id)
            .map(|o| o.name.clone())
            .unwrap_or_default();
        let was_curve_edit = self.curve_edit_active();
        let before = self.scene.clone();
        if self.scene.convert_to_mesh(id) {
            self.record(&format!("Convert {name} to mesh"), before);
            self.curve_point = None;
            self.curve_handle = None;
            if was_curve_edit {
                // Point editing is over; land in Object mode
                // with the mesh selected (Edit now edits
                // vertices, one tap away).
                self.mode = Mode::Object;
                self.tool = Tool::Select;
                self.edit_selection.clear();
                self.touch_selection();
                self.box_select = false;
                self.box_drag = None;
                self.revision += 1;
            }
            self.status = format!("{name} converted to mesh — Edit mode now edits vertices");
        } else {
            self.scene = before;
            self.status = format!("{name} has no geometry to convert — add text first");
        }
    }

    /// Enter Edit mode on a curve: points/handles overlay,
    /// first point selected so the Move gizmo has a target.
    pub(crate) fn enter_curve_edit(&mut self, _id: ObjectId, name: &str) {
        self.show_add = false;
        self.mode = Mode::Edit;
        self.edit_tool = EditTool::Move;
        self.edit_selection.clear();
        self.touch_selection();
        self.box_select = false;
        self.box_drag = None;
        self.redo_panel = None;
        self.op_redo = None;
        self.curve_point = Some(0);
        self.curve_handle = None;
        self.revision += 1;
        self.status = format!(
            "Edit {name} — tap a point or handle, drag the Move gizmo. \
             Bottom strip adds/deletes points"
        );
    }

    /// Tap select in curve Edit: nearest control point or
    /// handle within a thumb threshold. Handles of the
    /// selected point win ties (they sit near their point).
    pub(crate) fn curve_tap(&mut self, pos: Pos2) {
        let Some(id) = self.selected_curve() else {
            return;
        };
        if !self.scene.effectively_visible(id) {
            self.status = "Object is hidden — show it to edit its points".to_string();
            return;
        }
        let Some(curve) = self.scene.get(id).and_then(|o| o.curve.clone()) else {
            return;
        };
        let model = self.scene.world_matrix(id);
        // (distance, point, handle) — handle None = the point.
        let mut best: Option<(f32, usize, Option<bool>)> = None;
        let mut consider = |world: Vec3, point: usize, handle: Option<bool>, bias: f32| {
            if let Some(screen) = self.project_to_screen(model.transform_point3(world)) {
                let distance = (screen - pos).length() + bias;
                if distance <= 40.0 && best.is_none_or(|(d, _, _)| distance < d) {
                    best = Some((distance, point, handle));
                }
            }
        };
        for (index, point) in curve.points.iter().enumerate() {
            let selected = self.curve_point == Some(index);
            consider(point.co, index, None, 0.0);
            // Only the selected point's handles are targets;
            // every handle at once would steal point taps.
            if selected {
                consider(point.handle_left, index, Some(false), -6.0);
                consider(point.handle_right, index, Some(true), -6.0);
            }
        }
        if let Some((_, point, handle)) = best {
            self.curve_point = Some(point);
            self.curve_handle = handle;
            self.status = match handle {
                Some(true) => format!("Point {} right handle — drag Move gizmo", point + 1),
                Some(false) => format!("Point {} left handle — drag Move gizmo", point + 1),
                None => format!(
                    "Point {} of {} ({}) — drag Move gizmo, tap again for handles",
                    point + 1,
                    curve.points.len(),
                    curve.points[point].handle_type.label()
                ),
            };
        }
    }

    pub(crate) fn curve_add_point(&mut self) {
        let Some(id) = self.selected_curve() else {
            return;
        };
        self.commit_pending_edits();
        let before = self.scene.clone();
        let mut result = Err("no curve".to_string());
        if let Some(curve) = self.scene.get_mut(id).and_then(|o| o.curve.as_mut()) {
            // Extend past the last point along its outgoing
            // direction, so the new point continues the shape
            // instead of landing on top of the end.
            let last = curve.points[curve.points.len() - 1].co;
            let previous = curve.points[curve.points.len() - 2].co;
            let direction = last - previous;
            let step = if direction.length() > 0.05 {
                direction
            } else {
                Vec3::X
            };
            result = curve.add_point(last + step);
        }
        match result {
            Ok(index) => {
                self.record("Add curve point", before);
                self.curve_point = Some(index);
                self.curve_handle = None;
                self.status = format!("Point {} added — drag the Move gizmo", index + 1);
            }
            Err(error) => {
                self.scene = before;
                self.status = format!("Add point failed: {error}");
            }
        }
    }

    pub(crate) fn curve_delete_point(&mut self) {
        let (Some(id), Some(point)) = (self.selected_curve(), self.curve_point) else {
            self.status = "Tap a point first, then Delete Point".to_string();
            return;
        };
        self.commit_pending_edits();
        let before = self.scene.clone();
        let mut result = Err("no curve".to_string());
        if let Some(curve) = self.scene.get_mut(id).and_then(|o| o.curve.as_mut()) {
            result = curve.delete_point(point);
        }
        match result {
            Ok(_) => {
                self.record("Delete curve point", before);
                let count = self
                    .scene
                    .get(id)
                    .and_then(|o| o.curve.as_ref())
                    .map(|curve| curve.points.len())
                    .unwrap_or(0);
                self.curve_point = Some(point.min(count.saturating_sub(1)));
                self.curve_handle = None;
                self.status = format!("Point deleted — {count} points left");
            }
            Err(error) => {
                self.scene = before;
                self.status = format!("Delete point failed: {error}");
            }
        }
    }

    pub(crate) fn curve_cycle_handle(&mut self) {
        let (Some(id), Some(point)) = (self.selected_curve(), self.curve_point) else {
            self.status = "Tap a point first, then cycle its handle type".to_string();
            return;
        };
        self.commit_pending_edits();
        let next = self
            .scene
            .get(id)
            .and_then(|o| o.curve.as_ref())
            .and_then(|curve| curve.points.get(point))
            .map(|point| point.handle_type.next());
        let Some(next) = next else {
            return;
        };
        self.mutate("Curve handle type", |scene| {
            if let Some(curve) = scene.get_mut(id).and_then(|o| o.curve.as_mut()) {
                let _ = curve.set_handle_type(point, next);
            }
        });
        self.status = format!("Point {} handles: {}", point + 1, next.label());
    }

    pub(crate) fn curve_toggle_cyclic(&mut self) {
        let Some(id) = self.selected_curve() else {
            return;
        };
        self.commit_pending_edits();
        let mut cyclic = false;
        self.mutate("Curve cyclic", |scene| {
            if let Some(curve) = scene.get_mut(id).and_then(|o| o.curve.as_mut()) {
                curve.cyclic = !curve.cyclic;
                curve.refresh_auto_handles();
                cyclic = curve.cyclic;
            }
        });
        self.status = if cyclic {
            "Cyclic on — the curve closes into a loop".to_string()
        } else {
            "Cyclic off — open curve with two ends".to_string()
        };
    }

    pub(crate) fn open_text_dialog(&mut self, id: ObjectId) {
        self.commit_pending_edits();
        self.text_edit_body = self
            .scene
            .get(id)
            .and_then(|o| o.text.as_ref())
            .map(|text| text.body.clone())
            .unwrap_or_default();
        self.text_edit_for = Some(id);
    }

    pub(crate) fn apply_text_dialog(&mut self) {
        let Some(id) = self.text_edit_for.take() else {
            return;
        };
        let body = self.text_edit_body.clone();
        let current = self
            .scene
            .get(id)
            .and_then(|o| o.text.as_ref())
            .map(|text| text.body.clone());
        if current.as_deref() == Some(body.as_str()) {
            return;
        }
        // Validate a copy first so an over-cap body explains
        // itself instead of landing in the scene.
        let mut probe = self
            .scene
            .get(id)
            .and_then(|o| o.text.clone())
            .unwrap_or_default();
        probe.body = body.clone();
        if let Err(error) = probe.validate() {
            self.status = format!("Text not applied: {error}");
            self.text_edit_for = Some(id);
            return;
        }
        self.mutate("Edit text", |scene| {
            if let Some(text) = scene.get_mut(id).and_then(|o| o.text.as_mut()) {
                text.body = body;
            }
        });
        self.status = "Text updated".to_string();
    }
}

/// Curve Edit bottom strip, same fixed slot as mesh Edit:
/// point actions instead of element kinds.
pub(crate) fn curve_strip(ui: &mut egui::Ui, editor: &mut Editor) {
    if button(ui, "+ Point", 104.0, true, false).clicked() {
        editor.curve_add_point();
    }
    ui.add_space(2.0);
    if button(ui, "Delete Point", 132.0, true, false).clicked() {
        editor.curve_delete_point();
    }
    ui.add_space(2.0);
    let handle_label = editor
        .selected_curve()
        .and_then(|id| editor.scene.get(id))
        .and_then(|o| o.curve.as_ref())
        .and_then(|curve| editor.curve_point.and_then(|p| curve.points.get(p)))
        .map(|point| point.handle_type.label())
        .unwrap_or("Auto");
    if button(ui, &format!("Handle: {handle_label}"), 152.0, true, false).clicked() {
        editor.curve_cycle_handle();
    }
    ui.add_space(2.0);
    let cyclic = editor
        .selected_curve()
        .and_then(|id| editor.scene.get(id))
        .and_then(|o| o.curve.as_ref())
        .is_some_and(|curve| curve.cyclic);
    if button(ui, "Cyclic", 96.0, true, cyclic).clicked() {
        editor.curve_toggle_cyclic();
    }
    ui.add_space(8.0);
    ui.separator();
    ui.add_space(8.0);
    let (name, points) = editor
        .scene
        .selected_object()
        .map(|o| {
            (
                o.name.clone(),
                o.curve.as_ref().map(|c| c.points.len()).unwrap_or(0),
            )
        })
        .unwrap_or_default();
    ui.label(
        egui::RichText::new(format!(
            "{} · {points} points{}",
            truncate(&name, 16),
            match editor.curve_point {
                Some(point) => format!(" · point {}", point + 1),
                None => String::new(),
            }
        ))
        .size(14.5)
        .strong()
        .color(TEXT),
    );
}

/// Viewport overlay for curve Edit: evaluated spine, handle
/// lines, control points (orange), selected point ringed,
/// its handles as smaller circles. Drawn in egui over the
/// 3D view, clipped to the viewport like the gizmo.
pub(crate) fn draw_curve_overlay(ui: &egui::Ui, editor: &Editor) {
    if !editor.curve_edit_active() {
        return;
    }
    let Some(id) = editor.selected_curve() else {
        return;
    };
    let Some(curve) = editor.scene.get(id).and_then(|o| o.curve.as_ref()) else {
        return;
    };
    let model = editor.scene.world_matrix(id);
    let painter = ui.painter().with_clip_rect(editor.viewport_rect);
    let project = |local: Vec3| editor.project_to_screen(model.transform_point3(local));
    // Spine polyline through the evaluated curve.
    let spine: Vec<Pos2> = curve
        .evaluate_points()
        .into_iter()
        .filter_map(project)
        .collect();
    for pair in spine.windows(2) {
        painter.line_segment(
            [pair[0], pair[1]],
            Stroke::new(2.0, ORANGE.gamma_multiply(0.75)),
        );
    }
    if curve.cyclic && spine.len() > 2 {
        painter.line_segment(
            [spine[spine.len() - 1], spine[0]],
            Stroke::new(2.0, ORANGE.gamma_multiply(0.75)),
        );
    }
    for (index, point) in curve.points.iter().enumerate() {
        let Some(center) = project(point.co) else {
            continue;
        };
        let selected = editor.curve_point == Some(index);
        if selected {
            for (handle, right) in [(point.handle_left, false), (point.handle_right, true)] {
                if let Some(handle_pos) = project(handle) {
                    painter.line_segment(
                        [center, handle_pos],
                        Stroke::new(1.5, TEXT.gamma_multiply(0.8)),
                    );
                    let active = editor.curve_handle == Some(right);
                    painter.circle_filled(
                        handle_pos,
                        if active { 9.0 } else { 7.0 },
                        if active { ORANGE } else { TEXT },
                    );
                    painter.circle_stroke(
                        handle_pos,
                        if active { 9.0 } else { 7.0 },
                        Stroke::new(1.5, BG),
                    );
                }
            }
        }
        painter.circle_filled(center, if selected { 10.0 } else { 8.0 }, ORANGE);
        painter.circle_stroke(
            center,
            if selected { 10.0 } else { 8.0 },
            Stroke::new(if selected { 2.5 } else { 1.5 }, Color32::WHITE),
        );
    }
}

/// Curve parameters in Props: resolution / bevel / extrude /
/// taper sliders with the pending-snapshot undo pattern,
/// cyclic toggle, Edit Points and Convert to Mesh.
pub(crate) fn curve_props(ui: &mut egui::Ui, editor: &mut Editor, id: ObjectId) {
    let Some(curve) = editor.scene.get(id).and_then(|o| o.curve.clone()) else {
        return;
    };
    ui.label(
        egui::RichText::new(format!(
            "Curve · {} points{}",
            curve.points.len(),
            if curve.cyclic { " · cyclic" } else { "" }
        ))
        .size(12.5)
        .color(MUTED),
    );
    ui.label(
        egui::RichText::new(
            "Bevel depth is the tube radius (0 = flat ribbon, \
             Extrude gives it depth). Roblox export keeps a \
             Block placeholder; OBJ/GLB carry the real shape.",
        )
        .size(12.0)
        .color(MUTED),
    );
    ui.add_space(6.0);
    name_editor(ui, editor, id);
    ui.add_space(10.0);
    transform_editor(ui, editor, id, true);
    ui.add_space(10.0);

    let interacting = ui.input(|input| input.pointer.any_down())
        || ui.ctx().memory(|memory| memory.focused().is_some());
    editor.commit_pending_when_idle(interacting);
    let frame_before = if interacting || editor.pending_edit.is_some() {
        Some(editor.scene.clone())
    } else {
        None
    };
    let mut resolution = curve.resolution as f32;
    let mut bevel_depth = curve.bevel_depth;
    let mut bevel_resolution = curve.bevel_resolution as f32;
    let mut extrude = curve.extrude;
    let mut taper = curve.taper;
    let mut changed = false;
    changed |= labeled_slider(ui, "Resolution", &mut resolution, 1.0..=32.0);
    changed |= labeled_slider(ui, "Bevel depth (radius)", &mut bevel_depth, 0.0..=2.0);
    changed |= labeled_slider(ui, "Bevel resolution", &mut bevel_resolution, 0.0..=8.0);
    changed |= labeled_slider(ui, "Extrude (ribbon)", &mut extrude, 0.0..=2.0);
    changed |= labeled_slider(ui, "Taper", &mut taper, 0.0..=1.0);
    if changed {
        if let Some(curve) = editor.scene.get_mut(id).and_then(|o| o.curve.as_mut()) {
            curve.resolution = resolution.round().clamp(1.0, 32.0) as u32;
            curve.bevel_depth = bevel_depth.clamp(0.0, 2.0);
            curve.bevel_resolution = bevel_resolution.round().clamp(0.0, 8.0) as u32;
            curve.extrude = extrude.clamp(0.0, 2.0);
            curve.taper = taper.clamp(0.0, 1.0);
        }
        editor.note_pending_change("Edit curve", &frame_before);
    }
    ui.add_space(6.0);
    if button(
        ui,
        if curve.cyclic {
            "Cyclic: On"
        } else {
            "Cyclic: Off"
        },
        ui.available_width(),
        true,
        curve.cyclic,
    )
    .clicked()
    {
        editor.curve_toggle_cyclic();
    }
    ui.add_space(6.0);
    if button(
        ui,
        "Edit Points",
        ui.available_width(),
        true,
        editor.curve_edit_active(),
    )
    .clicked()
    {
        editor.set_mode(Mode::Edit);
    }
    ui.add_space(6.0);
    if button(ui, "Convert to Mesh", ui.available_width(), true, false).clicked() {
        editor.convert_selected_to_mesh();
    }
    ui.add_space(10.0);
    visible_checkbox(ui, editor, id);
    ui.add_space(10.0);
    parent_picker(ui, editor, id);
}

/// Text parameters in Props: body dialog entry, size /
/// extrude / bevel / line-spacing sliders, align segmented
/// buttons, Convert to Mesh. The stroke-font limit is
/// stated where the user reads it.
pub(crate) fn text_props(ui: &mut egui::Ui, editor: &mut Editor, id: ObjectId) {
    let Some(text) = editor.scene.get(id).and_then(|o| o.text.clone()) else {
        return;
    };
    ui.label(
        egui::RichText::new(match text.font {
            TextFont::Stroke => "Text · Stroke font",
            TextFont::DejaVu => "Text · DejaVu Sans (TTF)",
        })
        .size(12.5)
        .color(MUTED),
    );
    ui.label(
        egui::RichText::new(match text.font {
            TextFont::Stroke => {
                "AinForge's own stroke font: lowercase shows as uppercase, unsupported characters are spaces. Roblox export keeps a Block placeholder; OBJ/GLB carry the real shape."
            }
            TextFont::DejaVu => {
                "Bundled DejaVu Sans outlines extruded to real geometry; lowercase works. Bevel is ignored for TTF text. Roblox export keeps a Block placeholder; OBJ/GLB carry the real shape."
            }
        })
        .size(12.0)
        .color(MUTED),
    );
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        let half = (ui.available_width() - 8.0) / 2.0;
        for (font, label) in [
            (TextFont::Stroke, "Stroke"),
            (TextFont::DejaVu, "DejaVu Sans"),
        ] {
            if button(ui, label, half, true, text.font == font).clicked() && text.font != font {
                editor.commit_pending_edits();
                editor.mutate("Text font", |scene| {
                    if let Some(text) = scene.get_mut(id).and_then(|o| o.text.as_mut()) {
                        text.font = font;
                    }
                });
                editor.status = match font {
                    TextFont::Stroke => "Stroke font — lowercase shows as uppercase".to_string(),
                    TextFont::DejaVu => "DejaVu Sans — TTF outlines, bevel ignored".to_string(),
                };
            }
        }
    });
    ui.add_space(6.0);
    name_editor(ui, editor, id);
    ui.add_space(10.0);
    transform_editor(ui, editor, id, true);
    ui.add_space(10.0);
    ui.label(egui::RichText::new("Body").color(MUTED).size(13.0));
    ui.label(
        egui::RichText::new(if text.body.trim().is_empty() {
            "(empty)".to_string()
        } else {
            truncate(&text.body.replace('\n', " / "), 40)
        })
        .size(14.5)
        .color(TEXT),
    );
    ui.add_space(4.0);
    if button(ui, "Edit Text…", ui.available_width(), true, false).clicked() {
        editor.open_text_dialog(id);
    }
    ui.add_space(6.0);

    let interacting = ui.input(|input| input.pointer.any_down())
        || ui.ctx().memory(|memory| memory.focused().is_some());
    editor.commit_pending_when_idle(interacting);
    let frame_before = if interacting || editor.pending_edit.is_some() {
        Some(editor.scene.clone())
    } else {
        None
    };
    let mut size = text.size;
    let mut extrude = text.extrude;
    let mut bevel = text.bevel;
    let mut line_spacing = text.line_spacing;
    let mut changed = false;
    changed |= labeled_slider(ui, "Size", &mut size, 0.1..=10.0);
    changed |= labeled_slider(ui, "Extrude (depth)", &mut extrude, 0.0..=5.0);
    changed |= labeled_slider(
        ui,
        if text.font == TextFont::DejaVu {
            "Bevel (Stroke only)"
        } else {
            "Bevel"
        },
        &mut bevel,
        0.0..=1.0,
    );
    changed |= labeled_slider(ui, "Line spacing", &mut line_spacing, 0.5..=3.0);
    if changed {
        if let Some(text) = editor.scene.get_mut(id).and_then(|o| o.text.as_mut()) {
            text.size = size.clamp(0.05, 10.0);
            text.extrude = extrude.clamp(0.0, 5.0);
            text.bevel = bevel.clamp(0.0, 1.0);
            text.line_spacing = line_spacing.clamp(0.5, 3.0);
        }
        editor.note_pending_change("Edit text", &frame_before);
    }
    ui.add_space(6.0);
    ui.label(egui::RichText::new("Align").color(MUTED).size(13.0));
    ui.horizontal(|ui| {
        let width = (ui.available_width() - 16.0) / 3.0;
        for align in [TextAlign::Left, TextAlign::Center, TextAlign::Right] {
            if button(ui, align.label(), width, true, text.align == align).clicked()
                && text.align != align
            {
                editor.commit_pending_edits();
                editor.mutate("Text align", |scene| {
                    if let Some(text) = scene.get_mut(id).and_then(|o| o.text.as_mut()) {
                        text.align = align;
                    }
                });
            }
        }
    });
    ui.add_space(6.0);
    if button(ui, "Convert to Mesh", ui.available_width(), true, false).clicked() {
        editor.convert_selected_to_mesh();
    }
    ui.add_space(10.0);
    visible_checkbox(ui, editor, id);
    ui.add_space(10.0);
    parent_picker(ui, editor, id);
}

/// Text body dialog: the one place the keyboard opens for
/// text objects. Multiline, capped by core validation on
/// Apply; Cancel discards. Full-screen floating rect blocks
/// viewport gestures behind it.
pub(crate) fn text_dialog(ctx: &egui::Context, editor: &mut Editor) {
    if editor.text_edit_for.is_none() {
        return;
    }
    let screen = ctx.content_rect();
    let response = egui::Area::new(egui::Id::unique("ainforge_text_dialog"))
        .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            floating_frame().show(ui, |ui| {
                ui.set_width(420.0);
                panel_title(ui, "Edit Text");
                let dejavu = editor
                    .text_edit_for
                    .and_then(|id| editor.scene.get(id))
                    .and_then(|object| object.text.as_ref())
                    .is_some_and(|text| text.font == TextFont::DejaVu);
                ui.label(
                    egui::RichText::new(if dejavu {
                        "DejaVu Sans: lowercase works. Max 128 characters."
                    } else {
                        "Lowercase shows as uppercase (stroke font). Max 128 characters."
                    })
                    .size(12.5)
                    .color(MUTED),
                );
                ui.add_space(6.0);
                let edit = ui.add_sized(
                    [ui.available_width(), 120.0],
                    egui::TextEdit::multiline(&mut editor.text_edit_body).hint_text("Type text…"),
                );
                // Keyboard only here: focus on open so the
                // phone keyboard rises with the dialog.
                if !edit.has_focus() {
                    edit.request_focus();
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if button(ui, "Cancel", 150.0, true, false).clicked() {
                        editor.text_edit_for = None;
                    }
                    if button(ui, "Apply", 150.0, true, true).clicked() {
                        editor.apply_text_dialog();
                    }
                });
            });
        });
    editor.floating_rects.push(screen);
    editor.floating_rects.push(response.response.rect);
}
