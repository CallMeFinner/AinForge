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
        .exact_size(190.0)
        .resizable(false)
        .frame(Frame::new().fill(BG).inner_margin(8.0))
        .show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                heading(ui, "SCENE");
                scene_list(ui, editor);
                ui.separator();
                heading(ui, "ASSETS");
                let library = egui::Button::new("Library").min_size(vec2(174.0, 48.0));
                if ui.add(library).clicked() {
                    editor.set_panel(Some(RightPanel::Assets));
                }
                egui::Grid::new("ainforge_quick_assets").show(ui, |ui| {
                    for (index, (name, kind)) in ASSETS.into_iter().enumerate() {
                        let button = egui::Button::new(name)
                            .fill(PANEL)
                            .corner_radius(8.0)
                            .min_size(vec2(80.0, 52.0));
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
    for (id, name, child, visible) in rows {
        ui.horizontal(|ui| {
            if child {
                ui.add_space(14.0);
            }
            let selected = editor.scene.selected == Some(id);
            let color = if selected { ORANGE } else { TEXT };
            let label = egui::RichText::new(name).color(color);
            ui.set_min_height(48.0);
            if ui.selectable_label(selected, label).clicked() {
                editor.commit_pending_edits();
                editor.scene.selected = Some(id);
                editor.revision += 1;
            }
            let eye = if visible { "Hide" } else { "Show" };
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let eye_button = egui::Button::new(eye).min_size(vec2(48.0, 48.0));
                if ui.add(eye_button).clicked() {
                    editor.toggle_visible(id);
                }
            });
        });
    }
}
