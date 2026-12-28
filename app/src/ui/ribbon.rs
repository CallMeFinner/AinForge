//! Grouped tool ribbon under the toolbar. Every button calls an
//! existing editor action.
use super::*;
use forge_core::PrimitiveKind as P;

const GROUPS: [(&str, &[(&str, &str)]); 5] = [
    ("CREATE", &[("▣", "Cube"), ("●", "Sphere"), ("▭", "Plane")]),
    (
        "TRANSFORM",
        &[
            ("↔", "Move"),
            ("⟳", "Rotate"),
            ("⤢", "Scale"),
            ("◎", "Orbit"),
        ],
    ),
    (
        "MESH",
        &[
            ("⬆", "Extrude"),
            ("▦", "Inset"),
            ("⬡", "Bevel"),
            ("✂", "Loop Cut"),
            ("◐", "Mirror"),
        ],
    ),
    (
        "SCULPT / RIG",
        &[
            ("✏", "Draw"),
            ("≈", "Smooth"),
            ("◍", "Inflate"),
            ("◐", "Paint"),
            ("◈", "Bones"),
            ("◆", "Keyframe"),
            ("◉", "Camera"),
        ],
    ),
    (
        "OUTPUT",
        &[
            ("⬇", "Import"),
            ("⬆", "Export"),
            ("▶", "Render"),
            ("☁", "Gallery"),
        ],
    ),
];

pub(super) fn show(ui: &mut egui::Ui, editor: &mut Editor, compact: bool) {
    egui::Panel::top("ainforge_ribbon")
        .exact_size(if compact { 56.0 } else { 76.0 })
        .resizable(false)
        .frame(Frame::new().fill(PANEL))
        .show(ui, |ui| {
            egui::ScrollArea::horizontal().show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    for (title, items) in GROUPS {
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing = vec2(2.0, 2.0);
                            ui.horizontal(|ui| {
                                for (icon, name) in items {
                                    button(ui, editor, icon, name);
                                }
                            });
                            if !compact {
                                ui.label(
                                    egui::RichText::new(title).size(10.0).strong().color(MUTED),
                                );
                            }
                        });
                        ui.separator();
                    }
                });
            });
        });
}

fn button(ui: &mut egui::Ui, editor: &mut Editor, icon: &str, name: &str) {
    let tool = match name {
        "Move" => Some(Tool::Move),
        "Rotate" => Some(Tool::Rotate),
        "Scale" => Some(Tool::Scale),
        "Orbit" => Some(Tool::Orbit),
        _ => None,
    };
    let active = editor.mode == Mode::Object && tool.is_some_and(|t| editor.active_tool() == t);
    let color = if active { ORANGE } else { TEXT };
    let text = egui::RichText::new(format!("{icon}\n{name}"))
        .size(12.0)
        .color(color);
    let fill = if active { ACTIVE_BG } else { PANEL };
    let widget = egui::Button::new(text)
        .fill(fill)
        .corner_radius(8.0)
        .min_size(vec2(56.0, 52.0));
    if !ui.add(widget).clicked() {
        return;
    }
    let op = match name {
        "Extrude" => Some(OpKind::Extrude),
        "Inset" => Some(OpKind::Inset),
        "Bevel" => Some(OpKind::Bevel),
        "Loop Cut" => Some(OpKind::LoopCut),
        _ => None,
    };
    if let Some(op) = op {
        // Enter Edit first when needed, then run: run_op gives
        // the honest "select faces/edges first" hint instead of
        // the button silently only switching mode.
        if editor.mode != Mode::Edit {
            editor.set_mode(Mode::Edit);
        }
        if editor.mode == Mode::Edit {
            editor.run_op(op);
        }
        return;
    }
    if let Some(t) = tool {
        editor.set_mode(Mode::Object);
        editor.tool = t;
        return;
    }
    match name {
        "Mirror" => editor.add_modifier(forge_core::Modifier::mirror(forge_core::Axis::X)),
        "Cube" => editor.add_primitive(P::Cube),
        "Sphere" => editor.add_primitive(P::Sphere),
        "Plane" => editor.add_primitive(P::Plane),
        "Draw" | "Smooth" | "Inflate" => {
            editor.set_mode(Mode::Sculpt);
            editor.sculpt_brush = match name {
                "Smooth" => forge_core::SculptBrush::Smooth,
                "Inflate" => forge_core::SculptBrush::Inflate,
                _ => forge_core::SculptBrush::Draw,
            };
        }
        "Paint" => editor.set_mode(Mode::Paint),
        "Bones" => editor.set_mode(Mode::Rig),
        "Keyframe" => editor.insert_key(),
        "Camera" => editor.add_camera(),
        "Import" => editor.open_import_panel(ImportMode::Import),
        // GLB is the interchange default; OBJ/Roblox stay in
        // the File menu where the format choice is explicit.
        "Export" => editor.export(ExportKind::Glb),
        "Gallery" => editor.set_panel(Some(RightPanel::Gallery)),
        "Render" => editor.toggle_render(),
        _ => {}
    }
}
