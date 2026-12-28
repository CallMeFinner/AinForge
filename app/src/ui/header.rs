//! Studio header: brand, workspace tabs, project name and history.
use super::*;

const TABS: [&str; 8] = [
    "File",
    "Model",
    "Edit",
    "Sculpt",
    "Rig",
    "Animate",
    "Materials",
    "Render",
];

pub(super) fn show(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::Panel::top("ainforge_header")
        .exact_size(56.0)
        .resizable(false)
        .frame(Frame::new().fill(BG).inner_margin(4.0))
        .show(ui, |ui| {
            egui::ScrollArea::horizontal().show(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    let text = |s: &str| egui::RichText::new(s.to_owned()).strong();
                    ui.label(text(" A ").size(20.0).color(BG).background_color(ORANGE));
                    ui.label(text("AinForge").size(17.0).color(TEXT));
                    ui.label(text("STUDIO").size(10.0).color(ORANGE));
                    ui.add_space(8.0);
                    for name in TABS {
                        tab(ui, editor, name);
                    }
                    ui.add_space(16.0);
                    ui.label(text(&editor.project_name).color(TEXT));
                    let undo = egui::Button::new("Undo").min_size(vec2(48.0, 48.0));
                    if ui.add(undo).clicked() {
                        editor.undo();
                    }
                    let redo = egui::Button::new("Redo").min_size(vec2(48.0, 48.0));
                    if ui.add(redo).clicked() {
                        editor.redo();
                    }
                });
            });
        });
}

fn tab(ui: &mut egui::Ui, editor: &mut Editor, name: &str) {
    let active = match name {
        "Model" => editor.mode == Mode::Object,
        "Edit" => editor.mode == Mode::Edit,
        "Sculpt" => editor.mode == Mode::Sculpt,
        "Rig" => editor.mode == Mode::Rig,
        "Animate" => editor.timeline_open(),
        _ => false,
    };
    let color = if active { BG } else { MUTED };
    let fill = if active { ORANGE } else { PANEL };
    let button = egui::Button::new(egui::RichText::new(name).strong().color(color))
        .fill(fill)
        .corner_radius(8.0)
        .min_size(vec2(56.0, 48.0));
    if !ui.add(button).clicked() {
        return;
    }
    match name {
        "File" => editor.set_panel(Some(RightPanel::Files)),
        "Model" => editor.set_mode(Mode::Object),
        "Edit" => editor.set_mode(Mode::Edit),
        "Sculpt" => editor.set_mode(Mode::Sculpt),
        "Rig" => editor.set_mode(Mode::Rig),
        "Animate" => editor.toggle_timeline(),
        "Materials" => editor.set_panel(Some(RightPanel::Mat)),
        "Render" => editor.toggle_render(),
        _ => {}
    }
}
