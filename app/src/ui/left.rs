//! Left studio column: the scene list and quick-add assets.
use super::*;
use forge_core::PrimitiveKind as P;

const ASSETS: [(&str, P); 6] = [
    ("Cube", P::Cube),
    ("Sphere", P::Sphere),
    ("Cylinder", P::Cylinder),
    ("Cone", P::Cone),
    ("Plane", P::Plane),
    ("Torus", P::Torus),
];

pub(super) fn show(ui: &mut egui::Ui, editor: &mut Editor) {
    // Caller gates this on the real logical screen size; the
    // egui content rect is design-space on every device.
    egui::Panel::left("ainforge_scene_left")
        .exact_size(236.0)
        .resizable(false)
        .frame(Frame::new().fill(PANEL).inner_margin(8.0))
        .show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                heading(ui, "SCENE");
                scene_list(ui, editor);
                ui.separator();
                heading(ui, "ASSETS");
                let library = egui::Button::new("Library").min_size(vec2(220.0, 48.0));
                if ui.add(library).clicked() {
                    editor.set_panel(Some(RightPanel::Assets));
                }
                egui::Grid::new("ainforge_quick_assets").show(ui, |ui| {
                    for (index, (name, kind)) in ASSETS.into_iter().enumerate() {
                        let button = egui::Button::new(name)
                            .fill(BG)
                            .stroke(egui::Stroke::new(1.0, LINE))
                            .corner_radius(10.0)
                            .min_size(vec2(104.0, 60.0));
                        if ui.add(button).clicked() {
                            editor.add_primitive(kind);
                        }
                        if index % 2 == 1 {
                            ui.end_row();
                        }
                    }
                });
            });
        });
}

fn heading(ui: &mut egui::Ui, text: &str) {
    ui.label(egui::RichText::new(text).size(12.0).strong().color(MUTED));
}

fn scene_list(ui: &mut egui::Ui, editor: &mut Editor) {
    let rows: Vec<_> = editor
        .scene
        .objects()
        .iter()
        .map(|o| (o.id, o.name.clone(), o.parent.is_some(), o.visible))
        .collect();
    for (index, (id, name, child, visible)) in rows.into_iter().enumerate() {
        let size = vec2(ui.available_width(), 48.0);
        let (rect, row) = ui.allocate_exact_size(size, Sense::click());
        let eye_rect =
            Rect::from_center_size(pos2(rect.right() - 24.0, rect.center().y), vec2(48.0, 48.0));
        let eye = ui.interact(
            eye_rect,
            ui.scope_id().with(("scene_eye", index)),
            Sense::click(),
        );
        let selected = editor.scene.selected == Some(id);
        if selected || row.is_pointer_button_down_on() || eye.is_pointer_button_down_on() {
            ui.painter().rect_filled(rect, 8.0, ACTIVE_BG);
        } else if row.hovered() || eye.hovered() {
            ui.painter().rect_filled(rect, 8.0, HOVER);
        }
        let indent = if child { 28.0 } else { 10.0 };
        ui.painter().text(
            pos2(rect.left() + indent, rect.center().y),
            Align2::LEFT_CENTER,
            truncate(&name, 18),
            FontId::proportional(15.0),
            if selected { ORANGE } else { TEXT },
        );
        // Filled dot = visible, ring = hidden.
        if visible {
            ui.painter().circle_filled(eye_rect.center(), 5.0, MUTED);
        } else {
            let ring = egui::Stroke::new(1.5, MUTED);
            ui.painter().circle_stroke(eye_rect.center(), 5.0, ring);
        }
        if eye.clicked() {
            editor.toggle_visible(id);
        } else if row.clicked() {
            editor.commit_pending_edits();
            editor.scene.selected = Some(id);
            editor.revision += 1;
        }
    }
}
