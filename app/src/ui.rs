//! Thumb Forge editor shell: one fixed landscape layout where only
//! the tools change with the mode. Phase 0 fills the slots with the
//! viewport tools; later phases swap tool sets, never the layout.
//!
//! Theme: black and light gray. Forge orange marks the active tool
//! and selection only. Flat fills, no blur, cheap on phone GPUs.

use egui::{pos2, vec2, Align2, Color32, FontId, Frame, Rect, Sense, Stroke, StrokeKind};
use forge_core::{ObjectKind, OrbitCamera, Scene};
use forge_render::Shading;

pub const BG: Color32 = Color32::from_rgb(0x16, 0x18, 0x1D);
pub const PANEL: Color32 = Color32::from_rgb(0x22, 0x26, 0x2E);
pub const LINE: Color32 = Color32::from_rgb(0x34, 0x39, 0x45);
pub const TEXT: Color32 = Color32::from_rgb(0xE5, 0xE7, 0xEB);
pub const MUTED: Color32 = Color32::from_rgb(0x9C, 0xA3, 0xAF);
pub const ORANGE: Color32 = Color32::from_rgb(0xFF, 0x8A, 0x3D);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Select,
    Orbit,
    Pan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RightPanel {
    Tree,
    Props,
}

pub struct Editor {
    pub scene: Scene,
    pub camera: OrbitCamera,
    pub tool: Tool,
    pub shading: Shading,
    pub panel: Option<RightPanel>,
    pub show_about: bool,
    /// Center viewport in egui points; the app converts to pixels
    /// for the wgpu viewport and scissor.
    pub viewport_rect: Rect,
}

impl Default for Editor {
    fn default() -> Self {
        Self {
            scene: Scene::starter(),
            camera: OrbitCamera::starter(),
            tool: Tool::Select,
            shading: Shading::Solid,
            panel: None,
            show_about: false,
            viewport_rect: Rect::NOTHING,
        }
    }
}

fn apply_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();
    style.visuals.dark_mode = true;
    style.visuals.panel_fill = BG;
    style.visuals.window_fill = PANEL;
    style.visuals.extreme_bg_color = BG;
    style.visuals.widgets.noninteractive.bg_fill = PANEL;
    style.visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);
    style.visuals.widgets.inactive.bg_fill = PANEL;
    style.visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    style.visuals.widgets.hovered.bg_fill = Color32::from_rgb(0x2B, 0x30, 0x3B);
    style.visuals.widgets.active.bg_fill = Color32::from_rgb(0x33, 0x39, 0x46);
    style.visuals.selection.bg_fill = ORANGE;
    style.visuals.selection.stroke = Stroke::new(1.0, Color32::BLACK);
    style.spacing.item_spacing = vec2(8.0, 8.0);
    // Thumb Forge rule: every interactive target at least 48dp,
    // including built-in widgets (checkbox, DragValue).
    style.spacing.interact_size = vec2(48.0, 48.0);
    ctx.set_style_of(egui::Theme::Dark, style);
}

pub fn show(ctx: &egui::Context, editor: &mut Editor, fps: f32) {
    apply_theme(ctx);
    ctx.root_ui(|ui| {
        top_bar(ui, editor, fps);
        bottom_strip(ui, editor);
        tool_rail(ui, editor);
        right_rail(ui, editor);
        if let Some(panel) = editor.panel {
            match panel {
                RightPanel::Tree => tree_panel(ui, editor),
                RightPanel::Props => props_panel(ui, editor),
            }
        }
        viewport(ui, editor);
    });
    if editor.show_about {
        about_window(ctx, editor);
    }
}

fn top_bar(ui: &mut egui::Ui, editor: &mut Editor, fps: f32) {
    egui::Panel::top("ainforge_top")
        .exact_size(62.0)
        .resizable(false)
        .frame(Frame::new().fill(BG))
        .show(ui, |ui| {
            let rect = ui.max_rect();
            ui.painter()
                .hline(rect.x_range(), rect.bottom(), Stroke::new(1.0, LINE));
            ui.horizontal_centered(|ui| {
                ui.add_space(10.0);
                if icon_button(ui, Icon::Menu, false).clicked() {
                    editor.show_about = !editor.show_about;
                }
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new("AinForge")
                        .size(17.0)
                        .strong()
                        .color(TEXT),
                );
                ui.add_space(10.0);
                // Mode label. Only Object mode exists in Phase 0, so
                // this is text, not a dead dropdown.
                let (mode_rect, _) = ui.allocate_exact_size(vec2(132.0, 38.0), Sense::hover());
                ui.painter()
                    .rect_filled(mode_rect, egui::CornerRadius::same(9), PANEL);
                ui.painter().rect_stroke(
                    mode_rect,
                    egui::CornerRadius::same(9),
                    Stroke::new(1.0, LINE),
                    StrokeKind::Inside,
                );
                ui.painter().circle_filled(
                    pos2(mode_rect.left() + 16.0, mode_rect.center().y),
                    4.5,
                    ORANGE,
                );
                ui.painter().text(
                    pos2(mode_rect.left() + 30.0, mode_rect.center().y),
                    Align2::LEFT_CENTER,
                    "Object Mode",
                    FontId::proportional(14.5),
                    TEXT,
                );

                // Right side: shading toggle and FPS.
                let right = rect.right() - 14.0;
                let fps_text = format!("{fps:.0} FPS");
                ui.painter().text(
                    pos2(right, rect.center().y),
                    Align2::RIGHT_CENTER,
                    fps_text,
                    FontId::proportional(13.5),
                    MUTED,
                );
                let toggle_w = 166.0;
                let toggle_rect = Rect::from_min_size(
                    pos2(right - 74.0 - toggle_w, rect.center().y - 27.0),
                    vec2(toggle_w, 54.0),
                );
                shading_toggle(ui, toggle_rect, editor);
            });
        });
}

fn shading_toggle(ui: &mut egui::Ui, rect: Rect, editor: &mut Editor) {
    ui.painter()
        .rect_filled(rect, egui::CornerRadius::same(9), PANEL);
    ui.painter().rect_stroke(
        rect,
        egui::CornerRadius::same(9),
        Stroke::new(1.0, LINE),
        StrokeKind::Inside,
    );
    for (i, (label, shading)) in [("Solid", Shading::Solid), ("Wire", Shading::Wireframe)]
        .into_iter()
        .enumerate()
    {
        let half = Rect::from_min_size(
            pos2(rect.left() + 3.0 + i as f32 * 81.0, rect.top() + 3.0),
            vec2(79.0, 48.0),
        );
        let response = ui.interact(half, ui.scope_id().with(label), Sense::click());
        let active = editor.shading == shading;
        if active {
            ui.painter()
                .rect_filled(half, egui::CornerRadius::same(7), ORANGE);
        }
        ui.painter().text(
            half.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(14.0),
            if active {
                Color32::from_rgb(0x1C, 0x12, 0x06)
            } else {
                MUTED
            },
        );
        if response.clicked() {
            editor.shading = shading;
        }
    }
}

fn bottom_strip(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::Panel::bottom("ainforge_bottom")
        .exact_size(64.0)
        .resizable(false)
        .frame(Frame::new().fill(BG))
        .show(ui, |ui| {
            let rect = ui.max_rect();
            ui.painter()
                .hline(rect.x_range(), rect.top(), Stroke::new(1.0, LINE));
            ui.horizontal_centered(|ui| {
                ui.add_space(12.0);
                if text_button(ui, "Reset View").clicked() {
                    editor.camera.reset();
                }
                ui.add_space(8.0);
                let selected = editor
                    .scene
                    .selected_object()
                    .map(|o| o.name.clone())
                    .unwrap_or_else(|| "Nothing selected".to_string());
                ui.label(
                    egui::RichText::new(selected)
                        .size(14.5)
                        .strong()
                        .color(TEXT),
                );
                ui.add_space(12.0);
                ui.label(
                    egui::RichText::new(
                        "Drag to orbit · two fingers pan and pinch · tap cube to select",
                    )
                    .size(13.0)
                    .color(MUTED),
                );
            });
        });
}

fn tool_rail(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::Panel::left("ainforge_tools")
        .exact_size(92.0)
        .resizable(false)
        .frame(Frame::new().fill(BG))
        .show(ui, |ui| {
            let rect = ui.max_rect();
            ui.painter()
                .vline(rect.right(), rect.y_range(), Stroke::new(1.0, LINE));
            ui.add_space(10.0);
            for (tool, label, icon) in [
                (Tool::Select, "Select", Icon::Cursor),
                (Tool::Orbit, "Orbit", Icon::Orbit),
                (Tool::Pan, "Pan", Icon::Pan),
            ] {
                if tool_tile(ui, label, icon, editor.tool == tool).clicked() {
                    editor.tool = tool;
                }
                ui.add_space(6.0);
            }
        });
}

fn right_rail(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::Panel::right("ainforge_right_rail")
        .exact_size(68.0)
        .resizable(false)
        .frame(Frame::new().fill(BG))
        .show(ui, |ui| {
            let rect = ui.max_rect();
            ui.painter()
                .vline(rect.left(), rect.y_range(), Stroke::new(1.0, LINE));
            ui.add_space(10.0);
            for (panel, label, icon) in [
                (RightPanel::Tree, "Tree", Icon::Tree),
                (RightPanel::Props, "Props", Icon::Props),
            ] {
                let active = editor.panel == Some(panel);
                if rail_tile(ui, label, icon, active).clicked() {
                    // Tap again to collapse; viewport gets the space.
                    editor.panel = if active { None } else { Some(panel) };
                }
                ui.add_space(6.0);
            }
        });
}

fn tree_panel(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::Panel::right("ainforge_tree")
        .exact_size(252.0)
        .resizable(false)
        .frame(Frame::new().fill(BG).inner_margin(14.0))
        .show(ui, |ui| {
            panel_title(ui, "Outliner");
            // Collect first: rows mutate selection and visibility.
            let rows: Vec<_> = editor
                .scene
                .objects()
                .iter()
                .map(|o| (o.id, o.name.clone(), o.kind, o.visible))
                .collect();
            egui::ScrollArea::vertical().show(ui, |ui| {
                for (id, name, kind, visible) in rows {
                    let selected = editor.scene.selected == Some(id);
                    ui.horizontal(|ui| {
                        // Custom row: selectable_label is shorter
                        // than the 48dp touch minimum.
                        let width = if kind == ObjectKind::Camera {
                            ui.available_width()
                        } else {
                            ui.available_width() - 56.0
                        };
                        let (rect, response) =
                            ui.allocate_exact_size(vec2(width, 48.0), Sense::click());
                        if selected {
                            ui.painter().rect_filled(
                                rect,
                                egui::CornerRadius::same(9),
                                Color32::from_rgb(0x26, 0x2A, 0x33),
                            );
                            ui.painter().rect_stroke(
                                rect,
                                egui::CornerRadius::same(9),
                                Stroke::new(1.0, ORANGE),
                                StrokeKind::Inside,
                            );
                        }
                        ui.painter().text(
                            pos2(rect.left() + 12.0, rect.center().y),
                            Align2::LEFT_CENTER,
                            &name,
                            FontId::proportional(14.5),
                            if selected { TEXT } else { MUTED },
                        );
                        if response.clicked() {
                            editor.scene.selected = Some(id);
                        }
                        // Every eye does something real: the cube
                        // hides, the sun stops lighting the scene.
                        // The camera has no eye in Phase 0 because
                        // hiding it would change nothing yet.
                        if kind != ObjectKind::Camera
                            && icon_button(ui, Icon::Eye, !visible).clicked()
                        {
                            if let Some(object) = editor.scene.get_mut(id) {
                                object.visible = !object.visible;
                            }
                        }
                    });
                }
            });
        });
}

fn props_panel(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::Panel::right("ainforge_props")
        .exact_size(252.0)
        .resizable(false)
        .frame(Frame::new().fill(BG).inner_margin(14.0))
        .show(ui, |ui| {
            panel_title(ui, "Properties");
            egui::ScrollArea::vertical().show(ui, |ui| {
                let Some(id) = editor.scene.selected else {
                    ui.label(egui::RichText::new("Nothing selected").color(MUTED));
                    return;
                };
                let Some(object) = editor.scene.get_mut(id) else {
                    return;
                };
                ui.label(
                    egui::RichText::new(object.name.clone())
                        .size(18.0)
                        .strong()
                        .color(ORANGE),
                );
                ui.add_space(10.0);
                // Only controls that do something are shown. Camera
                // and light editing arrive with Phase 3; showing
                // fields that change nothing would be dead UI.
                match object.kind {
                    ObjectKind::Cube => {
                        ui.label(egui::RichText::new("Location").color(MUTED).size(13.0));
                        // DragValue: drag sideways to change.
                        for (axis, value, color) in [
                            (
                                "X",
                                &mut object.location.x,
                                Color32::from_rgb(0xE0, 0x52, 0x52),
                            ),
                            (
                                "Y",
                                &mut object.location.y,
                                Color32::from_rgb(0x60, 0xC4, 0x60),
                            ),
                            (
                                "Z",
                                &mut object.location.z,
                                Color32::from_rgb(0x56, 0x8C, 0xF0),
                            ),
                        ] {
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new(axis).strong().color(color));
                                ui.add(
                                    egui::DragValue::new(value)
                                        .speed(0.05)
                                        .fixed_decimals(2)
                                        .range(-50.0..=50.0),
                                );
                            });
                        }
                        ui.add_space(8.0);
                        ui.checkbox(&mut object.visible, "Visible");
                    }
                    ObjectKind::SunLight => {
                        ui.checkbox(&mut object.visible, "Visible");
                        ui.add_space(8.0);
                        ui.label(
                            egui::RichText::new(
                                "Sun direction and strength become editable in Phase 3 (lights).",
                            )
                            .color(MUTED),
                        );
                    }
                    ObjectKind::Camera => {
                        ui.label(
                            egui::RichText::new(
                                "Camera position and lens become editable in Phase 3 (lights and render).",
                            )
                            .color(MUTED),
                        );
                    }
                }
            });
        });
}

fn viewport(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::CentralPanel::default()
        .frame(Frame::new())
        .show(ui, |ui| {
            editor.viewport_rect = ui.max_rect();
            draw_viewcube(ui, editor);
        });
}

/// Small orientation cube in the viewport corner. Axis directions
/// come from the real camera basis, so it turns as you orbit.
fn draw_viewcube(ui: &egui::Ui, editor: &Editor) {
    let rect = editor.viewport_rect;
    let center = pos2(rect.right() - 52.0, rect.top() + 52.0);
    let (right, up, _) = editor.camera.basis();
    let painter = ui.painter();
    // World axes projected onto the camera's right/up plane.
    let axes = [
        (glam::Vec3::X, Color32::from_rgb(0xE0, 0x52, 0x52), "X"),
        (glam::Vec3::Y, Color32::from_rgb(0x60, 0xC4, 0x60), "Y"),
        (glam::Vec3::Z, Color32::from_rgb(0x56, 0x8C, 0xF0), "Z"),
    ];
    for (axis, color, label) in axes {
        let end = center + vec2(axis.dot(right), -axis.dot(up)) * 30.0;
        painter.line_segment([center, end], Stroke::new(2.5, color));
        painter.circle_filled(end, 3.5, color);
        painter.text(
            end + vec2(0.0, -11.0),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(12.0),
            color,
        );
    }
    painter.text(
        center + vec2(0.0, 46.0),
        Align2::CENTER_CENTER,
        "Persp",
        FontId::proportional(12.5),
        MUTED,
    );
}

fn about_window(ctx: &egui::Context, editor: &mut Editor) {
    egui::Window::new("About AinForge")
        .collapsible(false)
        .resizable(false)
        .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
        .show(ctx, |ui| {
            ui.label("Model, sculpt, and animate in 3D — right on your phone.");
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new(
                    "Phase 0: viewport proof. Orbit, pan, pinch zoom, tap to select. \
                     Object tools, edit mode, materials, and animation land in later phases.",
                )
                .color(MUTED),
            );
            ui.add_space(10.0);
            if text_button(ui, "Close").clicked() {
                editor.show_about = false;
            }
        });
}

fn panel_title(ui: &mut egui::Ui, title: &str) {
    ui.label(
        egui::RichText::new(title.to_uppercase())
            .size(12.5)
            .strong()
            .color(MUTED),
    );
    ui.add_space(10.0);
}

fn text_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(132.0, 48.0), Sense::click());
    ui.painter().rect_filled(
        rect,
        egui::CornerRadius::same(9),
        if response.hovered() || response.is_pointer_button_down_on() {
            Color32::from_rgb(0x2B, 0x30, 0x3B)
        } else {
            PANEL
        },
    );
    ui.painter().rect_stroke(
        rect,
        egui::CornerRadius::same(9),
        Stroke::new(1.0, LINE),
        StrokeKind::Inside,
    );
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(14.0),
        TEXT,
    );
    response
}

/// Left-rail tool tile: icon over label, well above the 48dp
/// minimum so thumbs hit it without looking.
fn tool_tile(ui: &mut egui::Ui, label: &str, icon: Icon, active: bool) -> egui::Response {
    tile(ui, vec2(76.0, 72.0), label, icon, active)
}

fn rail_tile(ui: &mut egui::Ui, label: &str, icon: Icon, active: bool) -> egui::Response {
    tile(ui, vec2(52.0, 64.0), label, icon, active)
}

fn tile(
    ui: &mut egui::Ui,
    size: egui::Vec2,
    label: &str,
    icon: Icon,
    active: bool,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    if active {
        ui.painter().rect_filled(
            rect,
            egui::CornerRadius::same(12),
            Color32::from_rgb(0x26, 0x2A, 0x33),
        );
        ui.painter().rect_stroke(
            rect,
            egui::CornerRadius::same(12),
            Stroke::new(1.2, ORANGE),
            StrokeKind::Inside,
        );
    }
    let icon_center = pos2(rect.center().x, rect.top() + 26.0);
    draw_icon(
        ui.painter(),
        icon,
        icon_center,
        if active { ORANGE } else { MUTED },
    );
    ui.painter().text(
        pos2(rect.center().x, rect.bottom() - 14.0),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(12.5),
        if active { TEXT } else { MUTED },
    );
    response
}

fn icon_button(ui: &mut egui::Ui, icon: Icon, dimmed: bool) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(48.0, 48.0), Sense::click());
    ui.painter().rect_filled(
        rect,
        egui::CornerRadius::same(10),
        if response.hovered() {
            Color32::from_rgb(0x2B, 0x30, 0x3B)
        } else {
            PANEL
        },
    );
    ui.painter().rect_stroke(
        rect,
        egui::CornerRadius::same(10),
        Stroke::new(1.0, LINE),
        StrokeKind::Inside,
    );
    draw_icon(
        ui.painter(),
        icon,
        rect.center(),
        if dimmed { LINE } else { TEXT },
    );
    response
}

#[derive(Clone, Copy)]
enum Icon {
    Menu,
    Cursor,
    Orbit,
    Pan,
    Tree,
    Props,
    Eye,
}

/// Icons are drawn, not font glyphs: the default egui font has no
/// icon set, and drawn shapes stay crisp at any density.
fn draw_icon(painter: &egui::Painter, icon: Icon, center: egui::Pos2, color: Color32) {
    let stroke = Stroke::new(2.0, color);
    match icon {
        Icon::Menu => {
            for dy in [-7.0, 0.0, 7.0] {
                painter.line_segment([center + vec2(-9.0, dy), center + vec2(9.0, dy)], stroke);
            }
        }
        Icon::Cursor => {
            let points = vec![
                center + vec2(-7.0, -11.0),
                center + vec2(9.0, 4.0),
                center + vec2(1.0, 5.0),
                center + vec2(5.0, 12.0),
                center + vec2(1.0, 13.5),
                center + vec2(-3.0, 6.0),
                center + vec2(-7.0, 10.0),
            ];
            painter.add(egui::Shape::closed_line(points, stroke));
        }
        Icon::Orbit => {
            painter.circle_stroke(center, 10.0, stroke);
            painter.circle_filled(center + vec2(10.0, -4.0), 3.0, color);
            painter.circle_filled(center, 2.5, color);
        }
        Icon::Pan => {
            for dir in [
                vec2(0.0, -1.0),
                vec2(0.0, 1.0),
                vec2(-1.0, 0.0),
                vec2(1.0, 0.0),
            ] {
                painter.line_segment([center, center + dir * 11.0], stroke);
                painter.circle_filled(center + dir * 11.0, 2.8, color);
            }
        }
        Icon::Tree => {
            for (i, width) in [18.0, 12.0, 15.0].into_iter().enumerate() {
                let y = center.y - 8.0 + i as f32 * 8.0;
                painter.line_segment(
                    [pos2(center.x - 9.0, y), pos2(center.x - 9.0 + width, y)],
                    stroke,
                );
            }
        }
        Icon::Props => {
            for (dy, knob_x) in [(-6.0, 4.0), (6.0, -4.0)] {
                painter.line_segment([center + vec2(-10.0, dy), center + vec2(10.0, dy)], stroke);
                painter.circle_filled(center + vec2(knob_x, dy), 3.2, color);
            }
        }
        Icon::Eye => {
            painter.circle_stroke(center, 5.0, stroke);
            painter.circle_filled(center, 2.2, color);
            painter.line_segment(
                [center + vec2(-11.0, 0.0), center + vec2(-6.0, -4.0)],
                stroke,
            );
            painter.line_segment([center + vec2(11.0, 0.0), center + vec2(6.0, -4.0)], stroke);
            painter.line_segment(
                [center + vec2(-11.0, 0.0), center + vec2(-6.0, 4.0)],
                stroke,
            );
            painter.line_segment([center + vec2(11.0, 0.0), center + vec2(6.0, 4.0)], stroke);
        }
    }
}
