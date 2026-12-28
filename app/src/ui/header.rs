//! Studio header: brand, workspace tabs, project name and history.
use super::*;

// Paint stays a tab: the header replaces the old toolbar, whose
// mode segmented control included it.
const TABS: [&str; 9] = [
    "File", "Model", "Edit", "Sculpt", "Paint", "Rig", "Animate", "Nodes", "Render",
];

pub(super) fn show(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::Panel::top("ainforge_header")
        .exact_size(60.0)
        .resizable(false)
        .frame(Frame::new().fill(BG).inner_margin(4.0))
        .show(ui, |ui| {
            egui::ScrollArea::horizontal().show(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    let text = |s: &str| egui::RichText::new(s.to_owned()).strong();
                    let (logo, _) = ui.allocate_exact_size(vec2(32.0, 32.0), Sense::hover());
                    ui.painter().rect_filled(logo, 8.0, ORANGE);
                    ui.painter().text(
                        logo.center(),
                        Align2::CENTER_CENTER,
                        "A",
                        FontId::proportional(20.0),
                        BG,
                    );
                    ui.label(text("AinForge").size(18.0).color(TEXT));
                    Frame::new()
                        .stroke(egui::Stroke::new(1.0, ORANGE))
                        .corner_radius(5.0)
                        .inner_margin(3.0)
                        .show(ui, |ui| {
                            ui.label(text("STUDIO").size(10.0).color(ORANGE));
                        });
                    ui.add_space(8.0);
                    Frame::new()
                        .fill(PANEL)
                        .stroke(egui::Stroke::new(1.0, LINE))
                        .corner_radius(10.0)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                for name in TABS {
                                    tab(ui, editor, name);
                                }
                            });
                        });
                    ui.add_space(24.0);
                    ui.label(text(&truncate(&editor.project_name, 24)).color(TEXT));
                    let can_undo = editor.history.can_undo();
                    let undo = egui::Button::new("Undo").min_size(vec2(56.0, 48.0));
                    if ui.add_enabled(can_undo, undo).clicked() {
                        editor.undo();
                    }
                    let can_redo = editor.history.can_redo();
                    let redo = egui::Button::new("Redo").min_size(vec2(56.0, 48.0));
                    if ui.add_enabled(can_redo, redo).clicked() {
                        editor.redo();
                    }
                });
            });
        });
}

fn tab(ui: &mut egui::Ui, editor: &mut Editor, name: &str) {
    let active = match name {
        "File" => editor.panel == Some(RightPanel::Files),
        "Model" => editor.mode == Mode::Object,
        "Edit" => editor.mode == Mode::Edit,
        "Sculpt" => editor.mode == Mode::Sculpt,
        "Paint" => editor.mode == Mode::Paint,
        "Rig" => editor.mode == Mode::Rig,
        "Animate" => editor.timeline_open(),
        "Nodes" => editor.phase7.geometry_editor.is_some(),
        "Render" => editor.show_render,
        _ => false,
    };
    let color = if active { BG } else { MUTED };
    let fill = if active { ORANGE } else { PANEL };
    let button = egui::Button::new(egui::RichText::new(name).strong().color(color))
        .fill(fill)
        .corner_radius(8.0)
        .min_size(vec2(60.0, 48.0));
    if !ui.add(button).clicked() {
        return;
    }
    match name {
        "File" => editor.set_panel(Some(RightPanel::Files)),
        "Model" => editor.set_mode(Mode::Object),
        "Edit" => editor.set_mode(Mode::Edit),
        "Sculpt" => editor.set_mode(Mode::Sculpt),
        "Paint" => editor.set_mode(Mode::Paint),
        "Rig" => editor.set_mode(Mode::Rig),
        "Animate" => editor.toggle_timeline(),
        "Nodes" => editor.open_geometry_editor(),
        "Render" => editor.toggle_render(),
        _ => {}
    }
}
