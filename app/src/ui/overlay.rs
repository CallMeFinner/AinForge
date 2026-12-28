//! Floating viewport chips from the studio mockup. The name,
//! mode, and FPS chips are read-only labels, not buttons; the
//! actions are Solid/Wire (the toolbar that held them is
//! replaced by the studio header), the vertical Environment
//! tab when that dock is closed, and Reset View in Edit/Rig
//! or while the timeline is open (the bottom strip carries
//! it in Object, Sculpt, and Paint). Render stays on the
//! header, so it is not repeated here. The top-right
//! view cube is clickable: tap a face to look straight at it.
use super::*;
use glam::Vec3;

pub(super) fn show(ctx: &egui::Context, editor: &mut Editor, fps: f32) {
    let view = editor.viewport_rect.shrink(10.0);
    let name = editor
        .scene
        .selected
        .and_then(|id| editor.scene.get(id))
        .map(|o| truncate(&o.name, 18))
        .unwrap_or_else(|| "Nothing selected".to_string());
    let mode = match editor.mode {
        Mode::Object => "Object Mode",
        Mode::Edit => "Edit Mode",
        Mode::Sculpt => "Sculpt Mode",
        Mode::Paint => "Paint Mode",
        Mode::Rig => "Rig Mode",
    };
    chips(
        ctx,
        editor,
        "name",
        view.left_top(),
        Align2::LEFT_TOP,
        |ui, _| {
            info_chip(ui, egui::RichText::new(name).strong().color(ORANGE));
            info_chip(ui, egui::RichText::new(mode).color(TEXT));
        },
    );
    if editor.scene_column && !editor.environment_open {
        // Mirrors the Outliner tab on the left edge, stepping
        // past the tool rail's ">" tab when that is showing.
        // Only Edit/Rig have that tab; Object, Sculpt, and
        // Paint carry their tools in the ribbon.
        let rail_tab = matches!(editor.mode, Mode::Edit | Mode::Rig) && !editor.show_tools;
        let x = view.left() + if rail_tab { 36.0 } else { 0.0 };
        chips(
            ctx,
            editor,
            "environment",
            pos2(x, editor.viewport_rect.center().y),
            Align2::LEFT_CENTER,
            environment_tab,
        );
    }
    chips(
        ctx,
        editor,
        "cube",
        view.right_top(),
        Align2::RIGHT_TOP,
        view_cube,
    );
    // The shading pill sits left of the 112-point view cube.
    let beside_cube = view.right_top() - vec2(128.0, 0.0);
    chips(
        ctx,
        editor,
        "shade",
        beside_cube,
        Align2::RIGHT_TOP,
        |ui, editor| {
            for (label, shading) in [("Solid", Shading::Solid), ("Wire", Shading::Wireframe)] {
                let on = editor.shading == shading;
                let text = egui::RichText::new(label).color(if on { BG } else { TEXT });
                let fill = if on { ORANGE } else { PANEL };
                let button = egui::Button::new(text)
                    .fill(fill)
                    .min_size(vec2(64.0, 48.0));
                if ui.add(button).clicked() {
                    editor.shading = shading;
                }
            }
        },
    );
    chips(
        ctx,
        editor,
        "fps",
        view.left_bottom(),
        Align2::LEFT_BOTTOM,
        |ui, _| {
            info_chip(
                ui,
                egui::RichText::new(format!("{fps:.0} FPS")).color(MUTED),
            );
        },
    );
    // Object, Sculpt, and Paint carry Reset View in the
    // bottom strip; Edit/Rig strips have no room for it, and
    // the open timeline replaces the strip in every mode.
    if matches!(editor.mode, Mode::Edit | Mode::Rig) || editor.timeline_open() {
        chips(
            ctx,
            editor,
            "home",
            view.right_bottom(),
            Align2::RIGHT_BOTTOM,
            |ui, editor| {
                let button = egui::Button::new("Reset View").min_size(vec2(110.0, 48.0));
                if ui.add(button).clicked() {
                    editor.camera.reset();
                }
            },
        );
    }
}

/// Vertical tab that reopens the Environment dock, styled
/// like the Outliner tab with its label reading bottom-to-top.
fn environment_tab(ui: &mut egui::Ui, editor: &mut Editor) {
    let (rect, response) = ui.allocate_exact_size(vec2(48.0, 120.0), Sense::click());
    card(ui, rect, &response, true, false);
    let galley = ui.painter().layout_no_wrap(
        "Environment".to_string(),
        FontId::proportional(15.0),
        ORANGE,
    );
    // Offset the rotation pivot so the label stays centred.
    let size = galley.size();
    let pivot = rect.center() + vec2(-size.y / 2.0, size.x / 2.0);
    ui.painter().add(egui::Shape::Text(
        egui::epaint::TextShape::new(pivot, galley, ORANGE)
            .with_angle(-std::f32::consts::FRAC_PI_2),
    ));
    if response.clicked() {
        editor.environment_open = true;
    }
}

/// A read-only chip the same height as the action chips, so the
/// corner rows line up without pretending to be tappable.
fn info_chip(ui: &mut egui::Ui, text: egui::RichText) {
    Frame::new()
        .fill(PANEL)
        .stroke(egui::Stroke::new(1.0, LINE))
        .corner_radius(8.0)
        .inner_margin(egui::Margin::symmetric(12, 15))
        .show(ui, |ui| {
            ui.label(text.size(14.0));
        });
}

/// One floating row. Its rect is registered so taps on it never
/// orbit or sculpt the 3D view underneath.
fn chips(
    ctx: &egui::Context,
    editor: &mut Editor,
    id: &str,
    at: Pos2,
    pivot: Align2,
    add: impl FnOnce(&mut egui::Ui, &mut Editor),
) {
    let area = egui::Area::new(egui::Id::unique(("ainforge_overlay", id)))
        .order(egui::Order::Middle)
        .pivot(pivot)
        .fixed_pos(at)
        .show(ctx, |ui| {
            ui.spacing_mut().interact_size.y = 48.0;
            ui.horizontal(|ui| add(ui, editor));
        });
    editor.floating_rects.push(area.response.rect);
}

/// Clickable view cube: tap a face to look straight at it.
fn view_cube(ui: &mut egui::Ui, editor: &mut Editor) {
    use std::f32::consts::{FRAC_PI_2, PI};
    let (area, response) = ui.allocate_exact_size(vec2(112.0, 112.0), Sense::click());
    let (right, up, forward) = editor.view_camera().basis();
    let project = |v: Vec3| area.center() + vec2(v.dot(right), -v.dot(up)) * 32.0;
    // Normal, label, fill, and yaw for side faces (None = top/bottom).
    let faces = [
        (Vec3::Z, "TOP", TEXT, None),
        (Vec3::NEG_Z, "BOT", MUTED, None),
        (Vec3::NEG_Y, "FRONT", MUTED, Some(0.0)),
        (Vec3::Y, "BACK", MUTED, Some(PI)),
        (Vec3::X, "RIGHT", ORANGE, Some(FRAC_PI_2)),
        (Vec3::NEG_X, "LEFT", ORANGE, Some(-FRAC_PI_2)),
    ];
    for (normal, label, fill, yaw) in faces {
        if normal.dot(forward) >= -0.01 {
            continue;
        }
        let a = if normal.z == 0.0 { Vec3::Z } else { Vec3::Y };
        let b = normal.cross(a);
        let corners: Vec<Pos2> = [a + b, a - b, -a - b, -a + b]
            .into_iter()
            .map(|c| project(normal + c))
            .collect();
        ui.painter().add(egui::Shape::convex_polygon(
            corners.clone(),
            fill,
            Stroke::new(1.5, BG),
        ));
        ui.painter().text(
            project(normal),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(11.0),
            BG,
        );
        let Some(tap) = response.interact_pointer_pos() else {
            continue;
        };
        // Inside a convex quad: the same side of all four edges.
        let sides: Vec<bool> = (0..4)
            .map(|i| {
                let edge = corners[(i + 1) % 4] - corners[i];
                let to = tap - corners[i];
                edge.x * to.y - edge.y * to.x > 0.0
            })
            .collect();
        if response.clicked() && sides.iter().all(|s| *s == sides[0]) {
            editor.look_through = None;
            match yaw {
                Some(yaw) => {
                    editor.camera.yaw = yaw;
                    editor.camera.pitch = 0.0;
                }
                // orbit() clamps to the pitch limit.
                None => editor.camera.orbit(0.0, normal.z * 1000.0),
            }
        }
    }
}
