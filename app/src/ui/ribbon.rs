//! Grouped tool ribbon under the toolbar. Every button calls an
//! existing editor action.
use super::*;
use forge_core::PrimitiveKind as P;

const GROUPS: [(&str, &[&str]); 6] = [
    ("CREATE", &["Cube", "Sphere", "Plane", "Text", "Curve"]),
    (
        "TRANSFORM",
        &["Select", "Move", "Rotate", "Scale", "Orbit", "Pan"],
    ),
    ("MESH", &["Extrude", "Inset", "Bevel", "Loop Cut", "Mirror"]),
    (
        "SCULPT / PAINT",
        &[
            "Draw", "Smooth", "Inflate", "Flatten", "Pinch", "Vertex", "Texture", "Weight",
        ],
    ),
    ("RIG / ANIM", &["Bones", "Keyframe", "Camera"]),
    // No Render here: it lives on the studio header, or the
    // toolbar on screens too small for the header.
    ("OUTPUT", &["Import", "Export", "Gallery"]),
];

pub(super) fn show(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::Panel::top("ainforge_ribbon")
        // 60-point tiles (icon over label needs the height or the
        // label overlaps the glyph), the 14-point group title,
        // and clearance for the floating scrollbar. Taller only
        // steals viewport height on a phone.
        .exact_size(84.0)
        .resizable(false)
        .frame(Frame::new().fill(PANEL))
        .show(ui, |ui| {
            egui::ScrollArea::horizontal().show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    for (title, items) in GROUPS {
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing = vec2(2.0, 1.0);
                            let row = ui.horizontal(|ui| {
                                for name in items {
                                    button(ui, editor, name);
                                }
                            });
                            let width = row.response.rect.width();
                            let (rect, _) =
                                ui.allocate_exact_size(vec2(width, 14.0), Sense::hover());
                            ui.painter().text(
                                rect.center(),
                                Align2::CENTER_CENTER,
                                title,
                                FontId::proportional(10.0),
                                MUTED,
                            );
                        });
                        ui.separator();
                    }
                });
            });
        });
}

fn button(ui: &mut egui::Ui, editor: &mut Editor, name: &str) {
    let tool = match name {
        "Select" => Some(Tool::Select),
        "Pan" => Some(Tool::Pan),
        "Move" => Some(Tool::Move),
        "Rotate" => Some(Tool::Rotate),
        "Scale" => Some(Tool::Scale),
        "Orbit" => Some(Tool::Orbit),
        _ => None,
    };
    let active = (editor.mode == Mode::Object && tool.is_some_and(|t| editor.active_tool() == t))
        || (editor.mode == Mode::Sculpt
            && matches!(name, "Draw" | "Smooth" | "Inflate" | "Flatten" | "Pinch")
            && editor.sculpt_brush.label() == name)
        || (editor.mode == Mode::Paint
            && matches!(name, "Vertex" | "Texture" | "Weight")
            && editor.phase7.paint_kind.label() == name);
    let glyph = match name {
        "Select" => Icon::Cursor,
        "Pan" => Icon::Pan,
        "Move" => Icon::Move,
        "Rotate" => Icon::Rotate,
        "Scale" => Icon::Scale,
        "Orbit" => Icon::Orbit,
        "Extrude" => Icon::Extrude,
        "Inset" => Icon::Inset,
        "Bevel" => Icon::Bevel,
        "Loop Cut" => Icon::LoopCut,
        "Mirror" => Icon::Mirror,
        "Draw" => Icon::BrushDraw,
        "Smooth" => Icon::BrushSmooth,
        "Inflate" => Icon::BrushInflate,
        "Flatten" => Icon::BrushFlatten,
        "Pinch" => Icon::BrushPinch,
        "Vertex" => Icon::BrushDraw,
        "Texture" => Icon::Mat,
        "Weight" => Icon::Bone,
        "Bones" => Icon::Bone,
        "Keyframe" => Icon::Anim,
        "Camera" => Icon::Camera,
        "Import" => Icon::Import,
        "Export" => Icon::Export,
        "Gallery" => Icon::Gallery,
        "Cube" => Icon::Cube,
        "Sphere" => Icon::Sphere,
        "Plane" => Icon::Plane,
        "Text" => Icon::Text,
        "Curve" => Icon::Curve,
        _ => Icon::Add,
    };
    if !tile(ui, vec2(62.0, 60.0), name, glyph, active).clicked() {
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
        if editor.tool != t {
            // The redo panel belongs to the old tool's drag.
            editor.redo_panel = None;
        }
        editor.tool = t;
        if t == Tool::Scale && editor.selected_light().is_some() {
            editor.status = "Lights have no scale — Move and Rotate work on them".to_string();
        }
        if t == Tool::Scale && editor.selected_camera().is_some() {
            editor.status = "Cameras have no scale — Move and Rotate aim them".to_string();
        }
        return;
    }
    match name {
        "Mirror" => editor.add_modifier(forge_core::Modifier::mirror(forge_core::Axis::X)),
        "Cube" => editor.add_primitive(P::Cube),
        "Sphere" => editor.add_primitive(P::Sphere),
        "Plane" => editor.add_primitive(P::Plane),
        "Text" => editor.add_text_action(),
        "Curve" => editor.add_curve_action(forge_core::CurvePreset::Curve),
        "Draw" | "Smooth" | "Inflate" | "Flatten" | "Pinch" => {
            editor.set_mode(Mode::Sculpt);
            if editor.mode == Mode::Sculpt {
                editor.sculpt_brush = match name {
                    "Smooth" => forge_core::SculptBrush::Smooth,
                    "Inflate" => forge_core::SculptBrush::Inflate,
                    "Flatten" => forge_core::SculptBrush::Flatten,
                    "Pinch" => forge_core::SculptBrush::Pinch,
                    _ => forge_core::SculptBrush::Draw,
                };
                editor.status = match editor.sculpt_brush {
                    forge_core::SculptBrush::Draw => {
                        "Draw — drag to build clay up along the surface"
                    }
                    forge_core::SculptBrush::Smooth => "Smooth — drag to relax bumps and spikes",
                    forge_core::SculptBrush::Inflate => {
                        "Inflate — drag to swell the surface outward"
                    }
                    forge_core::SculptBrush::Flatten => {
                        "Flatten — drag to level the surface to the touch plane"
                    }
                    forge_core::SculptBrush::Pinch => {
                        "Pinch — drag to pull vertices together and sharpen"
                    }
                }
                .to_string();
            }
        }
        // Paint kinds enter Paint mode directly; there is no
        // separate Paint button or rail anymore.
        "Vertex" | "Texture" | "Weight" => {
            editor.set_mode(Mode::Paint);
            if editor.mode == Mode::Paint {
                set_paint_kind(
                    editor,
                    match name {
                        "Texture" => PaintKind::Texture,
                        "Weight" => PaintKind::Weight,
                        _ => PaintKind::Vertex,
                    },
                );
            }
        }
        "Bones" => editor.set_mode(Mode::Rig),
        "Keyframe" => editor.insert_key(),
        "Camera" => editor.add_camera(),
        "Import" => editor.open_import_panel(ImportMode::Import),
        // GLB is the interchange default; OBJ/Roblox stay in
        // the File menu where the format choice is explicit.
        "Export" => editor.export(ExportKind::Glb),
        "Gallery" => editor.set_panel(Some(RightPanel::Gallery)),
        _ => {}
    }
}
